/*
 * SPDX-License-Identifier: MIT
 *
 * Shadows Before Glass: a copy of the lit image right before the game's transparency pass; see glass_copy.hpp.
 */

#include "glass_copy.hpp"

#include <Windows.h>

#include <include/reshade.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <format>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "contact_state.hpp"
#include "test_tools.hpp"
#include "gpu_crash.hpp"  // GPU crash reporter marks (Dec 5 2026, test build only)

namespace renodx::games::detroitbecomehuman::dlss::glass_copy {
namespace {

constexpr std::uint64_t kSummaryMs = 10000u;
constexpr std::uint32_t kTraceLines = 80u;  // per traced frame
// Non-skin G-buffer begins (frames) whose render passes are traced: two in a row ~10 s in, then ~1 and ~4 minutes in.
constexpr std::array<std::uint64_t, 4u> kTraceFrames = {300u, 301u, 1800u, 7200u};

void Log(const std::string& text) {
  reshade::log::message(reshade::log::level::info, ("Detroit glass copy: " + text).c_str());
}

[[nodiscard]] std::uint64_t NowMs() {
  return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
                                        std::chrono::steady_clock::now().time_since_epoch())
                                        .count());
}

template <typename T>
[[nodiscard]] std::uint64_t Opaque(T handle) {
  return reinterpret_cast<std::uint64_t>(handle);
}

[[nodiscard]] float ReadPreset(const char* key, float fallback) {
  float value = fallback;
  (void)reshade::get_config_value(nullptr, "renodx-preset1", key, value);
  return value;
}

[[nodiscard]] std::string FormatText(VkFormat format) {
  switch (format) {
    case VK_FORMAT_R8_UNORM: return "R8";
    case VK_FORMAT_R8G8_UNORM: return "RG8";
    case VK_FORMAT_R8G8B8A8_UNORM: return "RGBA8";
    case VK_FORMAT_R8G8B8A8_SRGB: return "RGBA8_SRGB";
    case VK_FORMAT_B8G8R8A8_UNORM: return "BGRA8";
    case VK_FORMAT_B8G8R8A8_SRGB: return "BGRA8_SRGB";
    case VK_FORMAT_A2B10G10R10_UNORM_PACK32: return "RGB10A2";
    case VK_FORMAT_R16_SFLOAT: return "R16F";
    case VK_FORMAT_R16G16_SFLOAT: return "RG16F";
    case VK_FORMAT_R16G16B16A16_SFLOAT: return "RGBA16F";
    case VK_FORMAT_R32_UINT: return "R32U";
    case VK_FORMAT_R32_SFLOAT: return "R32F";
    case VK_FORMAT_R32G32_SFLOAT: return "RG32F";
    case VK_FORMAT_B10G11R11_UFLOAT_PACK32: return "R11G11B10F";
    case VK_FORMAT_E5B9G9R9_UFLOAT_PACK32: return "RGB9E5";
    case VK_FORMAT_D16_UNORM: return "D16";
    case VK_FORMAT_D32_SFLOAT: return "D32";
    case VK_FORMAT_D24_UNORM_S8_UINT: return "D24S8";
    case VK_FORMAT_D32_SFLOAT_S8_UINT: return "D32S8";
    default: return std::format("fmt{}", static_cast<int>(format));
  }
}

[[nodiscard]] const char* LoadText(VkAttachmentLoadOp op) {
  switch (op) {
    case VK_ATTACHMENT_LOAD_OP_LOAD: return "load";
    case VK_ATTACHMENT_LOAD_OP_CLEAR: return "clear";
    case VK_ATTACHMENT_LOAD_OP_DONT_CARE: return "dc";
    default: return "none";
  }
}

struct Next {
  PFN_vkCmdPipelineBarrier cmd_pipeline_barrier = nullptr;
  PFN_vkCmdCopyImage cmd_copy_image = nullptr;
  PFN_vkCreateImage create_image = nullptr;
  PFN_vkGetImageMemoryRequirements image_requirements = nullptr;
  PFN_vkAllocateMemory allocate_memory = nullptr;
  PFN_vkBindImageMemory bind_image_memory = nullptr;
  PFN_vkCreateImageView create_image_view = nullptr;
  PFN_vkDestroyImage destroy_image = nullptr;  // only to free a half-made image (Dec 5 2026 code review)
  PFN_vkDestroyImageView destroy_image_view = nullptr;  // Dec 10 2026 review: images of an old size are freed
  PFN_vkFreeMemory free_memory = nullptr;
};
Next g_next;
VkDevice g_device = VK_NULL_HANDLE;
VkPhysicalDeviceMemoryProperties g_memory = {};
std::atomic<bool> g_ready = false;
std::uint32_t g_forced_ordinal = 0u;  // ContactBeforeGlassPass (0 = the rule)

struct Attachment {
  VkFormat format = VK_FORMAT_UNDEFINED;
  VkAttachmentLoadOp load = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
  VkAttachmentStoreOp store = VK_ATTACHMENT_STORE_OP_DONT_CARE;
  VkImageLayout initial = VK_IMAGE_LAYOUT_UNDEFINED;
  VkImageLayout final_layout = VK_IMAGE_LAYOUT_UNDEFINED;
};
struct PassDesc {
  std::vector<Attachment> attachments;
  std::vector<std::uint32_t> colours;  // subpass 0's colour attachments (VK_ATTACHMENT_UNUSED kept)
  std::uint32_t depth = VK_ATTACHMENT_UNUSED;
  std::uint32_t subpasses = 0u;
};
struct FramebufferDesc {
  std::vector<std::uint64_t> views;
  std::uint32_t width = 0u;
  std::uint32_t height = 0u;
  bool imageless = false;
};
struct ViewDesc {
  VkImage image = VK_NULL_HANDLE;
  VkFormat format = VK_FORMAT_UNDEFINED;
  VkImageSubresourceRange range = {};
};

struct OpaqueImage {
  VkImage image = VK_NULL_HANDLE;
  VkDeviceMemory memory = VK_NULL_HANDLE;
  VkImageView view = VK_NULL_HANDLE;
  std::uint32_t width = 0u;
  std::uint32_t height = 0u;
  std::uint64_t last_used_frame = 0u;  // g_frame.number when last handed out (Dec 10 2026 review)
};

// This frame: from a non-skin G-buffer begin to the next one.
struct Frame {
  bool open = false;
  std::uint64_t number = 0u;  // non-skin G-buffer begins
  VkImage lit = VK_NULL_HANDLE;
  VkImageSubresourceRange lit_range = {};
  VkFormat lit_format = VK_FORMAT_UNDEFINED;
  VkImage depth = VK_NULL_HANDLE;
  std::uint32_t width = 0u;
  std::uint32_t height = 0u;
  std::uint64_t gbuffer_cb = 0u;
  std::uint32_t begins = 0u;      // render passes begun since the G-buffer pass
  std::uint32_t lit_passes = 0u;  // ... with the lit image as a colour target
  bool copied = false;
  bool transparency_seen = false;  // the transparency pass began (no more copies this frame)
  bool upscaler_seen = false;
  bool tracing = false;
  std::uint32_t trace_lines = 0u;
  // The transparency pass's own RGBA16F layer (rgb = light the see-through things add, a = how much of what is behind
  // shows through; the game's composite 0x20593E9D: out = layer.rgb + lit x layer.a). Dec 5 2026 glass fix.
  VkImage layer = VK_NULL_HANDLE;
  bool layer_copied = false;
  std::uint32_t layer_passes = 0u;  // passes into the layer so far this frame
  bool layer_clear_copied = false;  // copied right before the game's reset pass (Dec 9 2026; see BeforeBegin)
};

// A render pass with the lit image whose end the copy follows (per command buffer, from its begin to its end).
struct PendingEnd {
  VkImage image = VK_NULL_HANDLE;
  VkImageSubresourceRange range = {};
  VkImageLayout final_layout = VK_IMAGE_LAYOUT_UNDEFINED;
  std::uint32_t ordinal = 0u;
  std::uint64_t frame = 0u;
  bool layer = false;  // the glass layer (not the lit image)
};

struct Copy {
  std::size_t image = ~std::size_t{0};
  std::uint64_t serial = 0u;  // counts copies
  std::uint64_t command_buffer = 0u;
};

// 10-second window.
struct Stats {
  std::uint64_t start_ms = 0u;
  std::uint32_t frames = 0u;
  std::uint32_t copies = 0u;
  std::uint32_t copy_in_gbuffer_cb = 0u;
  std::uint32_t frames_without = 0u;
  std::uint32_t lit_passes = 0u;
  std::uint32_t begins = 0u;
  std::uint32_t last_ordinal = 0u;
  std::uint32_t last_begin = 0u;
  std::uint32_t upscaler = 0u;
  std::uint32_t upscaler_input_lit = 0u;
  std::uint32_t upscaler_cb_copy = 0u;
  std::uint32_t copy_after_upscaler = 0u;
  std::uint32_t taken = 0u;
  std::uint32_t stale = 0u;
  std::uint32_t size_mismatch = 0u;
  std::uint32_t skipped_format = 0u;
  std::uint32_t skipped_image = 0u;
  std::uint32_t off_live = 0u;
  std::uint32_t no_copy_before = 0u;  // the transparency pass began with no copy yet this frame
  std::uint32_t late_ends = 0u;       // a lit-image pass ended after the transparency pass began (copied anyway)
};

std::mutex g_mutex;
std::unordered_map<std::uint64_t, PassDesc> g_passes;
std::unordered_map<std::uint64_t, FramebufferDesc> g_framebuffers;
std::unordered_map<std::uint64_t, ViewDesc> g_views;
std::vector<OpaqueImage> g_images;  // one per size, kept for the session
Frame g_frame;
Copy g_copy;
std::uint64_t g_taken_serial = 0u;
// The glass layer's copy (Dec 5 2026): its own images, taken by both the GI composite and the contact pass.
std::vector<OpaqueImage> g_layer_images;
Copy g_layer_copy;
std::uint64_t g_layer_copy_frame = 0u;  // g_frame.number when g_layer_copy was recorded (TakeLayerShared's age check)
std::uint64_t g_layer_shared_reads = 0u;  // TakeLayerShared reads of a copy another reader took (10-s summary)
std::uint64_t g_layer_shared_old = 0u;    // ... refused: the copy is from before the last frame
// Dec 12 2026 (band-aid item 4): how many frames old each copy was when GI / contact used it (0-4; [5] a copy
// numbered after the reader's frame: frames are numbered at record time and the game records on several threads).
std::array<std::uint64_t, 6> g_layer_age = {};
std::uint64_t g_layer_taken_serial = 0u;
std::uint32_t g_layer_copies = 0u;  // (10-s summary)
std::uint32_t g_layer_taken = 0u;
std::uint32_t g_layer_stale = 0u;
bool g_first_layer_logged = false;
// How many passes drew into the layer last frame (0 = not known: copy after each). The game draws into it 6-8 times a
// frame (Dec 5 2026 log: ~300 copies a second), so only the passes from that count on are copied (usually one).
std::uint32_t g_last_layer_count = 0u;
// Dec 9 2026 (the author: "still flickers, whole screen sometimes goes white" in the GI Glass Show-Through view): the
// "from last frame's count on" rule made no copy in frames with fewer glass passes than the last (Hostage log: 2-82
// frames per 10 s without a copy; after 2 such frames GI had no layer at all: the whole screen white). The layer is
// now copied once per frame right BEFORE the game's reset pass (the layer as its only target, no depth: the next
// frame's clear, Dec 8), where it holds all of this frame's glass. The per-pass copies are kept only as a fallback
// for a frame after one that had glass but no reset pass.
bool g_last_frame_clear_copied = false;  // the last frame with a glass layer was copied at its reset pass
std::uint32_t g_layer_clear_copies = 0u;    // (10-s summary)
std::uint32_t g_layer_fallback_copies = 0u;  // per-pass copies (fallback) (10-s summary)
std::uint32_t g_layer_frames_no_reset = 0u;  // frames with the layer but no reset pass seen (10-s summary)
Stats g_stats;
bool g_first_copy_logged = false;
std::uint64_t g_last_source = 0u;    // the image the last copy came from
std::uint64_t g_last_upscaler = 0u;  // the upscaler's last colour input
std::unordered_map<std::uint64_t, PendingEnd> g_pending;  // command buffer -> the lit-image pass it is inside
// How many lit-image passes came before the transparency pass last frame (0 = not known yet: copy after each).
std::uint32_t g_last_lit_count = 0u;

// Under g_mutex.
const ViewDesc* ViewOf(const FramebufferDesc& framebuffer, std::uint32_t attachment) {
  if (attachment == VK_ATTACHMENT_UNUSED || attachment >= framebuffer.views.size()) return nullptr;
  const auto found = g_views.find(framebuffer.views[attachment]);
  return found != g_views.end() ? &found->second : nullptr;
}

// Dec 10 2026 review: an image of another size not handed out for this many frames is freed (before, every DLSS mode
// or window size change left one more full-size RGBA16F copy in video memory for the session). Its slot stays in the
// list (indices are kept elsewhere) and is reused by the next new size.
constexpr std::uint64_t kUnusedImageFrames = 1000u;
void FreeUnusedImages(std::vector<OpaqueImage>& images, std::size_t keep) {
  if (g_next.destroy_image == nullptr || g_next.destroy_image_view == nullptr || g_next.free_memory == nullptr) return;
  for (std::size_t i = 0u; i < images.size(); ++i) {
    OpaqueImage& o = images[i];
    if (i == keep || o.image == VK_NULL_HANDLE || g_frame.number < o.last_used_frame + kUnusedImageFrames) continue;
    Log(std::format("freed our unused copy image {}x{} (image 0x{:X})", o.width, o.height, Opaque(o.image)));
    g_next.destroy_image_view(g_device, o.view, nullptr);
    g_next.destroy_image(g_device, o.image, nullptr);
    g_next.free_memory(g_device, o.memory, nullptr);
    o = {};  // width 0: never matches a size; reused below
  }
}

// Our copy target for a size (made on first use). Under g_mutex.
std::size_t ImageFor(std::vector<OpaqueImage>& images, std::uint32_t width, std::uint32_t height) {
  for (std::size_t i = 0u; i < images.size(); ++i) {
    if (images[i].width == width && images[i].height == height && images[i].image != VK_NULL_HANDLE) {
      images[i].last_used_frame = g_frame.number;
      if (images.size() > 1u && (g_frame.number & 255u) == 0u) FreeUnusedImages(images, i);
      return i;
    }
  }
  OpaqueImage o;
  o.last_used_frame = g_frame.number;
  o.width = width;
  o.height = height;
  VkImageCreateInfo image_info = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
  image_info.imageType = VK_IMAGE_TYPE_2D;
  image_info.format = VK_FORMAT_R16G16B16A16_SFLOAT;
  image_info.extent = {width, height, 1u};
  image_info.mipLevels = 1u;
  image_info.arrayLayers = 1u;
  image_info.samples = VK_SAMPLE_COUNT_1_BIT;
  image_info.tiling = VK_IMAGE_TILING_OPTIMAL;
  image_info.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
  image_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  image_info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
  if (g_next.create_image(g_device, &image_info, nullptr, &o.image) != VK_SUCCESS) return ~std::size_t{0};
  VkMemoryRequirements requirements = {};
  g_next.image_requirements(g_device, o.image, &requirements);
  std::uint32_t type = ~0u;
  for (std::uint32_t t = 0u; t < g_memory.memoryTypeCount; ++t) {
    if ((requirements.memoryTypeBits & (1u << t)) != 0u
        && (g_memory.memoryTypes[t].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0u) {
      type = t;
      break;
    }
  }
  const VkMemoryAllocateInfo allocate = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, requirements.size, type};
  // On a failure the half-made image is freed (it used to stay; Dec 5 2026 code review, only on out-of-memory).
  const auto fail = [&]() {
    if (g_next.destroy_image != nullptr) g_next.destroy_image(g_device, o.image, nullptr);
    if (o.memory != VK_NULL_HANDLE && g_next.free_memory != nullptr) g_next.free_memory(g_device, o.memory, nullptr);
    return ~std::size_t{0};
  };
  if (type == ~0u || g_next.allocate_memory(g_device, &allocate, nullptr, &o.memory) != VK_SUCCESS) {
    o.memory = VK_NULL_HANDLE;
    return fail();
  }
  if (g_next.bind_image_memory(g_device, o.image, o.memory, 0u) != VK_SUCCESS) {
    return fail();
  }
  VkImageViewCreateInfo view_info = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
  view_info.image = o.image;
  view_info.viewType = VK_IMAGE_VIEW_TYPE_2D;
  view_info.format = VK_FORMAT_R16G16B16A16_SFLOAT;
  view_info.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
  if (g_next.create_image_view(g_device, &view_info, nullptr, &o.view) != VK_SUCCESS) return fail();
  for (std::size_t i = 0u; i < images.size(); ++i) {
    if (images[i].image == VK_NULL_HANDLE) {  // a freed slot (Dec 10 2026 review)
      images[i] = o;
      Log(std::format("made our {} copy image {}x{} RGBA16F (image 0x{:X}, {:.1f} MB)",
                      &images == &g_layer_images ? "glass layer" : "lit", width, height, Opaque(o.image),
                      static_cast<double>(requirements.size) / 1048576.0));
      return i;
    }
  }
  images.push_back(o);
  Log(std::format("made our {} copy image {}x{} RGBA16F (image 0x{:X}, {:.1f} MB)",
                  &images == &g_layer_images ? "glass layer" : "lit", width, height, Opaque(o.image),
                  static_cast<double>(requirements.size) / 1048576.0));
  return images.size() - 1u;
}

// The copy of `source` (an RGBA16F of the frame's size), before the game's begin of `command_buffer`'s next render pass
// (outside any render pass). `initial` = its layout there (the pass's initialLayout for it). Under g_mutex.
void CopyInto(VkCommandBuffer command_buffer, VkImage source, VkImageSubresourceRange range, VkImageLayout initial,
              const OpaqueImage& target) {
  VkImageSubresourceRange source_range = range;
  source_range.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
  source_range.levelCount = 1u;
  source_range.layerCount = 1u;
  const VkImageLayout source_layout =
      initial == VK_IMAGE_LAYOUT_GENERAL ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
  // Everything before (colour attachment, compute and transfer writes of the skin, fog and sky passes) -> our read;
  // the last frame's reads of our image (the contact pass) -> our write.
  // Dec 10 2026 (sync checker, first Detroit run: WRITE_AFTER_WRITE in "DGI glass copy"): the target's source access
  // was 0, so when the copy runs again in the same frame (a later copy replaces an earlier one) this layout change raced
  // the earlier vkCmdCopyImage's write into the same image. TRANSFER_WRITE makes that write finish first; the stage
  // (ALL_COMMANDS) already covered the reads.
  const std::array<VkImageMemoryBarrier, 2u> before = {{
      {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
       initial, source_layout, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, source, source_range},
      {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
       VK_IMAGE_LAYOUT_UNDEFINED,
       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, target.image,
       {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u}},
  }};
  g_next.cmd_pipeline_barrier(command_buffer, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0u,
                              0u, nullptr, 0u, nullptr, static_cast<std::uint32_t>(before.size()), before.data());
  VkImageCopy region = {};
  region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, source_range.baseMipLevel, source_range.baseArrayLayer, 1u};
  region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
  region.extent = {g_frame.width, g_frame.height, 1u};
  g_next.cmd_copy_image(command_buffer, source, source_layout, target.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1u,
                        &region);
  // Back to the layout the game's pass expects; its loads wait for the copy's read.
  const VkImageMemoryBarrier after = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                                      nullptr,
                                      0u,
                                      VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
                                      source_layout,
                                      initial,
                                      VK_QUEUE_FAMILY_IGNORED,
                                      VK_QUEUE_FAMILY_IGNORED,
                                      source,
                                      source_range};
  g_next.cmd_pipeline_barrier(command_buffer, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0u,
                              0u, nullptr, 0u, nullptr, 1u, &after);
}

bool RecordCopy(VkCommandBuffer command_buffer, VkImage source, VkImageSubresourceRange range, VkImageLayout initial) {
  const gpu_crash::Scope crash_mark(command_buffer, gpu_crash::Pass::kGlassCopy);
  if (source == VK_NULL_HANDLE) {
    ++g_stats.skipped_format;
    return false;
  }
  const std::size_t index = ImageFor(g_images, g_frame.width, g_frame.height);
  if (index == ~std::size_t{0}) {
    ++g_stats.skipped_image;
    return false;
  }
  CopyInto(command_buffer, source, range, initial, g_images[index]);
  g_copy.image = index;
  g_copy.serial += 1u;
  g_copy.command_buffer = Opaque(command_buffer);
  g_frame.copied = true;
  ++g_stats.copies;
  if (Opaque(command_buffer) == g_frame.gbuffer_cb) ++g_stats.copy_in_gbuffer_cb;
  if (g_frame.upscaler_seen) ++g_stats.copy_after_upscaler;
  g_stats.last_ordinal = g_frame.lit_passes;
  g_stats.last_begin = g_frame.begins;
  g_last_source = Opaque(source);
  if (!g_first_copy_logged) {
    g_first_copy_logged = true;
    Log(std::format("first copy: {}x{} from image 0x{:X} (layout {}; the lit image is 0x{:X}) in command buffer 0x{:X} "
                    "({} the G-buffer pass's), before render pass {} since the G-buffer pass ({} so far with the lit "
                    "image)",
                    g_frame.width, g_frame.height, Opaque(source), static_cast<int>(initial), Opaque(g_frame.lit),
                    Opaque(command_buffer), Opaque(command_buffer) == g_frame.gbuffer_cb ? "the same as" : "not",
                    g_frame.begins, g_frame.lit_passes));
  }
  return true;
}

// The glass layer at the end of a pass that drew into it (a later one replaces an earlier one). Under g_mutex.
bool RecordLayerCopy(VkCommandBuffer command_buffer, VkImage source, VkImageSubresourceRange range,
                     VkImageLayout final_layout) {
  const gpu_crash::Scope crash_mark(command_buffer, gpu_crash::Pass::kGlassCopy);
  if (source == VK_NULL_HANDLE) return false;
  const std::size_t index = ImageFor(g_layer_images, g_frame.width, g_frame.height);
  if (index == ~std::size_t{0}) {
    ++g_stats.skipped_image;
    return false;
  }
  CopyInto(command_buffer, source, range, final_layout, g_layer_images[index]);
  g_layer_copy.image = index;
  g_layer_copy.serial += 1u;
  g_layer_copy.command_buffer = Opaque(command_buffer);
  g_layer_copy_frame = g_frame.number;
  g_frame.layer_copied = true;
  ++g_layer_copies;
  if (!g_first_layer_logged) {
    g_first_layer_logged = true;
    Log(std::format("first glass layer copy: {}x{} from image 0x{:X} (layout {}) in command buffer 0x{:X}; GI and the "
                    "contact pass now leave what is seen through glass to the glass",
                    g_frame.width, g_frame.height, Opaque(source), static_cast<int>(final_layout),
                    Opaque(command_buffer)));
  }
  return true;
}

// Under g_mutex.
void MaybeSummary() {
  if constexpr (!kTestLogs) return;  // the 10-s summary: test build only (Dec 3 2026)
  const std::uint64_t now = NowMs();
  if (g_stats.start_ms == 0u) g_stats.start_ms = now;
  if (now < g_stats.start_ms + kSummaryMs) return;
  const Stats s = g_stats;
  g_stats = {};
  g_stats.start_ms = now;
  if (s.frames == 0u && s.upscaler == 0u) return;
  Log(std::format(
      "{} frames (G-buffer passes): copies {} (in the G-buffer pass's command buffer {}, recorded after the upscaler {}), "
      "frames without one {}; render passes after the G-buffer pass per frame {:.1f}, with the lit image {:.1f} (last copy "
      "before #{} of them, begin {}) | upscaler {}: its colour input is the lit image {}, in the copy's command buffer {} "
      "| contact pass: copies used {}, none new {}, other size {} | skipped: format {}, no image {}, switched off {} | "
      "transparency pass began before any copy {}, lit-image pass ends after it {} | last copy from image 0x{:X}, the "
      "lit image 0x{:X}, the upscaler's input 0x{:X}; copying after lit-image pass {}{}",
      s.frames, s.copies, s.copy_in_gbuffer_cb, s.copy_after_upscaler, s.frames_without,
      s.frames != 0u ? static_cast<double>(s.begins) / s.frames : 0.0,
      s.frames != 0u ? static_cast<double>(s.lit_passes) / s.frames : 0.0, s.last_ordinal, s.last_begin, s.upscaler,
      s.upscaler_input_lit, s.upscaler_cb_copy, s.taken, s.stale, s.size_mismatch, s.skipped_format, s.skipped_image,
      s.off_live, s.no_copy_before, s.late_ends, g_last_source, Opaque(g_frame.lit), g_last_upscaler,
      g_forced_ordinal != 0u ? g_forced_ordinal : g_last_lit_count,
      g_forced_ordinal != 0u ? std::format(" (ContactBeforeGlassPass = {})", g_forced_ordinal) : ""));
  Log(std::format("glass layer: copies {} (before the reset pass {}, per-pass fallback {}; frames with the layer but no "
                  "reset pass {}), taken {}, none new {}; shared reads of a taken copy {} (refused as too old {}); "
                  "copy age when used, frames 0 / 1 / 2 / 3 / 4 / numbered after the reader: {} / {} / {} / {} / {} / {}",
                  g_layer_copies, g_layer_clear_copies, g_layer_fallback_copies, g_layer_frames_no_reset,
                  g_layer_taken, g_layer_stale, g_layer_shared_reads, g_layer_shared_old, g_layer_age[0], g_layer_age[1],
                  g_layer_age[2], g_layer_age[3], g_layer_age[4], g_layer_age[5]));
  g_layer_age = {};
  g_layer_clear_copies = 0u;
  g_layer_fallback_copies = 0u;
  g_layer_frames_no_reset = 0u;
  g_layer_copies = 0u;
  g_layer_taken = 0u;
  g_layer_stale = 0u;
  g_layer_shared_reads = 0u;
  g_layer_shared_old = 0u;
}

template <typename CreateInfo>
void NotePass(VkRenderPass pass, const CreateInfo& info) {
  if (!g_ready.load(std::memory_order_acquire) || pass == VK_NULL_HANDLE) return;
  PassDesc d;
  d.subpasses = info.subpassCount;
  for (std::uint32_t a = 0u; a < info.attachmentCount && info.pAttachments != nullptr; ++a) {
    const auto& src = info.pAttachments[a];
    d.attachments.push_back({src.format, src.loadOp, src.storeOp, src.initialLayout, src.finalLayout});
  }
  if (info.subpassCount != 0u && info.pSubpasses != nullptr) {
    const auto& sub = info.pSubpasses[0];
    for (std::uint32_t c = 0u; c < sub.colorAttachmentCount && sub.pColorAttachments != nullptr; ++c) {
      d.colours.push_back(sub.pColorAttachments[c].attachment);
    }
    if (sub.pDepthStencilAttachment != nullptr) d.depth = sub.pDepthStencilAttachment->attachment;
  }
  const std::lock_guard lock(g_mutex);
  g_passes[Opaque(pass)] = std::move(d);
}

}  // namespace

// The lit-image copy (Shadows Before Glass): on by default and hidden since the Dec 5 2026 menu cleanup; only with
// Contact Shadows on at start.
[[nodiscard]] bool LitWanted() {
  static const bool on = ReadPreset("ContactShadowsBeforeGlass", 1.f) >= 0.5f && ReadPreset("ContactShadows", 0.f) >= 0.5f;
  return on;
}

bool Wanted() {
  // The glass layer copy (Dec 5 2026, the author: "RT GI is rendering through glass") serves GI and the contact pass, so the
  // hooks are set up when any of them was on at start (all Off by default).
  static const bool on = []() {
    bool any = LitWanted() || ReadPreset("ContactShadows", 0.f) >= 0.5f || ReadPreset("SSGIEnabled", 0.f) >= 0.5f
               || ReadPreset("AOColorBounce", 0.f) >= 0.5f;
#ifdef DETROIT_RT_POC
    any = any || (ReadPreset("RayTracing", 0.f) >= 0.5f && ReadPreset("RtPocGi", 0.f) >= 0.5f);
    // RT reflections on glass (Dec 8 2026): its composite adds only where the layer shows glass. Test builds only
    // Dec 12-13 2026; every ray-tracing build since Dec 13 (rt_poc.hpp kGlassReflectionsAllowed).
    any = any || (ReadPreset("RayTracing", 0.f) >= 0.5f && ReadPreset("RtPocGlass", 0.f) >= 0.5f);
#endif
    return any;
  }();
  return on;
}

bool Ready() { return g_ready.load(std::memory_order_acquire); }

void OnDeviceCreated(VkDevice device, PFN_vkGetDeviceProcAddr get_device_proc_addr,
                     const VkPhysicalDeviceMemoryProperties& memory_properties) {
  if (!Wanted() || device == VK_NULL_HANDLE || get_device_proc_addr == nullptr) return;
  const auto load = [&](const char* name) { return get_device_proc_addr(device, name); };
  g_next.cmd_pipeline_barrier = reinterpret_cast<PFN_vkCmdPipelineBarrier>(load("vkCmdPipelineBarrier"));
  g_next.cmd_copy_image = reinterpret_cast<PFN_vkCmdCopyImage>(load("vkCmdCopyImage"));
  g_next.create_image = reinterpret_cast<PFN_vkCreateImage>(load("vkCreateImage"));
  g_next.image_requirements = reinterpret_cast<PFN_vkGetImageMemoryRequirements>(load("vkGetImageMemoryRequirements"));
  g_next.allocate_memory = reinterpret_cast<PFN_vkAllocateMemory>(load("vkAllocateMemory"));
  g_next.bind_image_memory = reinterpret_cast<PFN_vkBindImageMemory>(load("vkBindImageMemory"));
  g_next.create_image_view = reinterpret_cast<PFN_vkCreateImageView>(load("vkCreateImageView"));
  g_next.destroy_image = reinterpret_cast<PFN_vkDestroyImage>(load("vkDestroyImage"));
  g_next.destroy_image_view = reinterpret_cast<PFN_vkDestroyImageView>(load("vkDestroyImageView"));
  g_next.free_memory = reinterpret_cast<PFN_vkFreeMemory>(load("vkFreeMemory"));
  g_device = device;
  g_memory = memory_properties;
  g_forced_ordinal = static_cast<std::uint32_t>(std::clamp(ReadPreset("ContactBeforeGlassPass", 0.f), 0.f, 64.f) + 0.5f);
  const bool ready = g_next.cmd_pipeline_barrier != nullptr && g_next.cmd_copy_image != nullptr
                     && g_next.create_image != nullptr && g_next.image_requirements != nullptr
                     && g_next.allocate_memory != nullptr && g_next.bind_image_memory != nullptr
                     && g_next.create_image_view != nullptr && g_memory.memoryTypeCount != 0u;
  g_ready.store(ready, std::memory_order_release);
  Log(ready ? std::format("on: the glass layer is copied after the game's transparency pass (GI and contact shadows "
                          "follow the glass){}{}",
                          LitWanted() ? "; the lit image is copied right before it (Shadows Before Glass)" : "",
                          g_forced_ordinal != 0u
                              ? std::format(" (copy before the lit image's render pass #{} after the G-buffer pass: "
                                            "ContactBeforeGlassPass)",
                                            g_forced_ordinal)
                              : std::string())
            : std::string("NOT ready (a function or the memory types were missing): off"));
}

bool WantsCopySource(const VkImageCreateInfo& info) {
  return Ready() && info.imageType == VK_IMAGE_TYPE_2D && info.format == VK_FORMAT_R16G16B16A16_SFLOAT
         && info.samples == VK_SAMPLE_COUNT_1_BIT && (info.usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) != 0u
         && (info.usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) == 0u;
}

void NoteCopySourceAdded(const VkImageCreateInfo& info) {
  static std::atomic<std::uint32_t> count{0u};
  const std::uint32_t n = count.fetch_add(1u, std::memory_order_relaxed) + 1u;
  if (n <= 4u) {
    Log(std::format("added copy-source use to the game's RGBA16F target {}x{} (it had none; the copy needs it){}",
                    info.extent.width, info.extent.height, n == 4u ? "; no more lines" : ""));
  }
}

void NoteRenderPass(VkRenderPass pass, const VkRenderPassCreateInfo& info) { NotePass(pass, info); }
void NoteRenderPass2(VkRenderPass pass, const VkRenderPassCreateInfo2& info) { NotePass(pass, info); }

void ForgetRenderPass(VkRenderPass pass) {
  if (!Ready() || pass == VK_NULL_HANDLE) return;
  const std::lock_guard lock(g_mutex);
  g_passes.erase(Opaque(pass));
}

void NoteFramebuffer(VkFramebuffer framebuffer, const VkFramebufferCreateInfo& info) {
  if (!Ready() || framebuffer == VK_NULL_HANDLE) return;
  FramebufferDesc d;
  d.width = info.width;
  d.height = info.height;
  d.imageless = (info.flags & VK_FRAMEBUFFER_CREATE_IMAGELESS_BIT) != 0u;
  if (!d.imageless) {
    for (std::uint32_t a = 0u; a < info.attachmentCount && info.pAttachments != nullptr; ++a) {
      d.views.push_back(Opaque(info.pAttachments[a]));
    }
  }
  const std::lock_guard lock(g_mutex);
  g_framebuffers[Opaque(framebuffer)] = std::move(d);
}

void ForgetFramebuffer(VkFramebuffer framebuffer) {
  if (!Ready() || framebuffer == VK_NULL_HANDLE) return;
  const std::lock_guard lock(g_mutex);
  g_framebuffers.erase(Opaque(framebuffer));
}

void NoteImageView(VkImageView view, const VkImageViewCreateInfo& info) {
  if (!Ready() || view == VK_NULL_HANDLE) return;
  const std::lock_guard lock(g_mutex);
  g_views[Opaque(view)] = {info.image, info.format, info.subresourceRange};
}

void ForgetImageView(VkImageView view) {
  if (!Ready() || view == VK_NULL_HANDLE) return;
  const std::lock_guard lock(g_mutex);
  g_views.erase(Opaque(view));
}

void BeforeBegin(VkCommandBuffer command_buffer, const VkRenderPassBeginInfo* info, bool secondary_contents) {
  if (!Ready() || info == nullptr) return;
  const std::lock_guard lock(g_mutex);
  const auto pass_found = g_passes.find(Opaque(info->renderPass));
  const auto framebuffer_found = g_framebuffers.find(Opaque(info->framebuffer));
  const bool known = pass_found != g_passes.end() && framebuffer_found != g_framebuffers.end()
                     && !framebuffer_found->second.imageless;
  const auto trace = [&](const std::string& text) {
    if (!g_frame.tracing || g_frame.trace_lines >= kTraceLines) return;
    ++g_frame.trace_lines;
    Log(std::format("trace frame {} begin {}: {}", g_frame.number, g_frame.begins, text));
  };
  if (!known) {
    if (g_frame.open) {
      ++g_frame.begins;
      trace(std::format("command buffer 0x{:X}, render pass 0x{:X} or its framebuffer not known{}",
                        Opaque(command_buffer), Opaque(info->renderPass),
                        framebuffer_found != g_framebuffers.end() && framebuffer_found->second.imageless
                            ? " (imageless framebuffer)"
                            : ""));
    }
    return;
  }
  const PassDesc& pass = pass_found->second;
  const FramebufferDesc& framebuffer = framebuffer_found->second;
  const auto format_of = [&](std::uint32_t attachment) {
    return attachment < pass.attachments.size() ? pass.attachments[attachment].format : VK_FORMAT_UNDEFINED;
  };
  // A G-buffer pass: colour 0 the lit image (RGBA16F), colour 1 the packed normal (R32_UINT), 5+ colour targets; the
  // skin one has an RGBA16F at colour 3 (the diffuse light for the skin scattering).
  const bool gbuffer = pass.colours.size() >= 5u && format_of(pass.colours[0]) == VK_FORMAT_R16G16B16A16_SFLOAT
                       && format_of(pass.colours[1]) == VK_FORMAT_R32_UINT;
  const bool skin = gbuffer && format_of(pass.colours[3]) == VK_FORMAT_R16G16B16A16_SFLOAT;
  if (gbuffer && !skin) {
    if (g_frame.open && !g_frame.copied) ++g_stats.frames_without;
    if (g_frame.tracing) {
      Log(std::format("trace frame {} end: {} render passes, {} with the lit image, copy {}", g_frame.number,
                      g_frame.begins, g_frame.lit_passes, g_frame.copied ? "made" : "NOT made"));
    }
    const ViewDesc* lit = ViewOf(framebuffer, pass.colours[0]);
    const ViewDesc* depth = ViewOf(framebuffer, pass.depth);
    const std::uint64_t number = g_frame.number + 1u;
    if (g_frame.open && g_frame.layer != VK_NULL_HANDLE) {
      g_last_layer_count = g_frame.layer_passes;
      g_last_frame_clear_copied = g_frame.layer_clear_copied;
      if (!g_frame.layer_clear_copied) ++g_layer_frames_no_reset;
    }
    g_frame = {};
    g_frame.number = number;
    g_frame.open = lit != nullptr;
    if (lit != nullptr) {
      g_frame.lit = lit->image;
      g_frame.lit_range = lit->range;
      g_frame.lit_format = lit->format;
    }
    g_frame.depth = depth != nullptr ? depth->image : VK_NULL_HANDLE;
    g_frame.width = framebuffer.width;
    g_frame.height = framebuffer.height;
    g_frame.gbuffer_cb = Opaque(command_buffer);
    // (And every 6000th frame up to 60000, so a level loaded later is traced too.)
    g_frame.tracing = kTestLogs  // test build only (Dec 3 2026)
                      && (std::find(kTraceFrames.begin(), kTraceFrames.end(), number) != kTraceFrames.end()
                          || (number % 6000u == 0u && number <= 60000u));
    ++g_stats.frames;
    if (g_frame.tracing) {
      Log(std::format("trace frame {} start: G-buffer pass 0x{:X} in command buffer 0x{:X} (thread {}), framebuffer "
                      "{}x{}, area {}x{} at {},{}, lit image 0x{:X} ({}, mip {} layer {}), depth image 0x{:X}, contents "
                      "{}",
                      number, Opaque(info->renderPass), Opaque(command_buffer), GetCurrentThreadId(), framebuffer.width,
                      framebuffer.height, info->renderArea.extent.width, info->renderArea.extent.height,
                      info->renderArea.offset.x, info->renderArea.offset.y, Opaque(g_frame.lit),
                      FormatText(g_frame.lit_format), g_frame.lit_range.baseMipLevel, g_frame.lit_range.baseArrayLayer,
                      Opaque(g_frame.depth), secondary_contents ? "secondary" : "inline"));
    }
    MaybeSummary();
    return;
  }
  if (!g_frame.open) return;
  ++g_frame.begins;
  ++g_stats.begins;
  std::uint32_t lit_attachment = VK_ATTACHMENT_UNUSED;
  for (const std::uint32_t c : pass.colours) {
    const ViewDesc* view = ViewOf(framebuffer, c);
    if (view != nullptr && view->image == g_frame.lit) {
      lit_attachment = c;
      break;
    }
  }
  // Dec 3 2026 tests (main menu traces). After its G-buffer passes the game draws into the lit image: emissive
  // (secondary), then, after the cubemap specular (R32U) and the skin scattering's own pass, the skin scattering's
  // composite (inline). Then the transparency pass: secondary command buffers, the G-buffer depth, and a separate RGBA16F
  // layer of its own (the second test copied it: zero everywhere, i.e. only the see-through things), blended over the
  // lit image later, in compute, with the game's reflections, into the upscaler's input (a third image). The lit image
  // is not drawn into again before the upscaler. So the copy is taken right after the END of the last pass that draws
  // into the lit image before the transparency pass (its layout there is that pass's final layout, so no guess): the
  // solid surfaces with skin scattering, nothing see-through. Which pass that is: last frame's count of lit-image passes
  // before the transparency pass (until it is known: after each of them; a later copy overwrites an earlier one).
  // ContactBeforeGlassPass = N: after lit-image pass N (counting the skin G-buffer pass as 1; tests).
  bool copy_at_end = false;
  if (lit_attachment != VK_ATTACHMENT_UNUSED) {
    ++g_frame.lit_passes;
    ++g_stats.lit_passes;
    const Attachment& a = pass.attachments[lit_attachment];
    const ViewDesc* view = ViewOf(framebuffer, lit_attachment);
    const std::uint32_t wanted = g_forced_ordinal != 0u ? g_forced_ordinal : g_last_lit_count;
    copy_at_end = LitWanted() && !g_frame.transparency_seen && (wanted == 0u || g_frame.lit_passes == wanted)
                  && a.store == VK_ATTACHMENT_STORE_OP_STORE && a.final_layout != VK_IMAGE_LAYOUT_UNDEFINED
                  && a.final_layout != VK_IMAGE_LAYOUT_PRESENT_SRC_KHR && view != nullptr
                  && view->format == VK_FORMAT_R16G16B16A16_SFLOAT && pass.subpasses == 1u;
    if (copy_at_end) {
      g_pending[Opaque(command_buffer)] = {view->image, view->range, a.final_layout, g_frame.lit_passes,
                                           g_frame.number};
    }
  }
  // The transparency pass: recorded in secondary command buffers, with the G-buffer depth and a loaded RGBA16F colour
  // target of the frame's size other than the lit image.
  bool transparency = false;
  if (!g_frame.transparency_seen && !gbuffer && secondary_contents && framebuffer.width == g_frame.width
      && framebuffer.height == g_frame.height) {
    const ViewDesc* depth = ViewOf(framebuffer, pass.depth);
    if (depth != nullptr && depth->image == g_frame.depth) {
      for (const std::uint32_t c : pass.colours) {
        if (c == VK_ATTACHMENT_UNUSED || c >= pass.attachments.size()) continue;
        const ViewDesc* view = ViewOf(framebuffer, c);
        if (view != nullptr && view->format == VK_FORMAT_R16G16B16A16_SFLOAT && view->image != g_frame.lit
            && pass.attachments[c].load == VK_ATTACHMENT_LOAD_OP_LOAD) {
          transparency = true;
          g_frame.layer = view->image;
          break;
        }
      }
    }
  }
  if (transparency) {
    g_frame.transparency_seen = true;
    g_last_lit_count = g_frame.lit_passes;  // (next frame copies after this many)
    if (!g_frame.copied && LitWanted()) ++g_stats.no_copy_before;
  }
  // The glass layer: copied at the end of each pass from the transparency pass on that draws into it (the last one
  // wins), so the copy holds all the glass the game blends over the lit image.
  // Dec 8 2026 (the author: "fix contact shadows glass handling"; Eden Club trace, frame 12000): after the game's transparency
  // passes (the layer + its R8 flags target, with or without the depth) comes, before the next G-buffer pass, a pass
  // with the layer as its ONLY target and no depth: the next frame's clear. It was counted too, so the "copy from last
  // frame's count on" rule (Dec 5) copied the cleared layer: GI, the contact pass and the RT glass composite all read
  // an empty layer (a = 1 everywhere). Only passes with a depth target or a second colour target count now.
  std::uint32_t used_colours = 0u;
  for (const std::uint32_t c : pass.colours) {
    if (c != VK_ATTACHMENT_UNUSED && c < pass.attachments.size()) ++used_colours;
  }
  const bool layer_sequence_pass = pass.depth != VK_ATTACHMENT_UNUSED || used_colours >= 2u;
  // The reset pass (Dec 9 2026): copy the finished layer before it begins (outside any render pass; the layer's layout
  // there is the pass's initialLayout for it, so no guess). Once per frame.
  if (g_frame.layer != VK_NULL_HANDLE && !copy_at_end && !layer_sequence_pass && used_colours == 1u
      && !g_frame.layer_clear_copied) {
    for (const std::uint32_t c : pass.colours) {
      if (c == VK_ATTACHMENT_UNUSED || c >= pass.attachments.size()) continue;
      const ViewDesc* view = ViewOf(framebuffer, c);
      const Attachment& a = pass.attachments[c];
      if (view != nullptr && view->image == g_frame.layer && view->format == VK_FORMAT_R16G16B16A16_SFLOAT
          && a.load == VK_ATTACHMENT_LOAD_OP_LOAD && a.initial != VK_IMAGE_LAYOUT_UNDEFINED
          && a.initial != VK_IMAGE_LAYOUT_PRESENT_SRC_KHR) {
        if (RecordLayerCopy(command_buffer, view->image, view->range, a.initial)) {
          g_frame.layer_clear_copied = true;
          ++g_layer_clear_copies;
        }
      }
      break;
    }
  }
  if (g_frame.layer != VK_NULL_HANDLE && !copy_at_end && layer_sequence_pass && !g_last_frame_clear_copied) {
    for (const std::uint32_t c : pass.colours) {
      if (c == VK_ATTACHMENT_UNUSED || c >= pass.attachments.size()) continue;
      const ViewDesc* view = ViewOf(framebuffer, c);
      if (view == nullptr || view->image != g_frame.layer) continue;
      ++g_frame.layer_passes;
      const Attachment& a = pass.attachments[c];
      if (g_frame.layer_passes >= std::max(g_last_layer_count, 1u) && a.store == VK_ATTACHMENT_STORE_OP_STORE && a.final_layout != VK_IMAGE_LAYOUT_UNDEFINED
          && a.final_layout != VK_IMAGE_LAYOUT_PRESENT_SRC_KHR && view->format == VK_FORMAT_R16G16B16A16_SFLOAT) {
        PendingEnd p = {view->image, view->range, a.final_layout, 0u, g_frame.number};
        p.layer = true;
        g_pending[Opaque(command_buffer)] = p;
      }
      break;
    }
  }
  const bool candidate = transparency;
  const bool copied = copy_at_end;  // (recorded at the end: trace text)
  const std::uint32_t target_attachment = lit_attachment;
  if (g_frame.tracing && g_frame.trace_lines < kTraceLines) {
    std::string text = std::format("command buffer 0x{:X}{} thread {}, render pass 0x{:X}, {}, area {}x{}, [",
                                   Opaque(command_buffer),
                                   Opaque(command_buffer) == g_frame.gbuffer_cb ? " (the G-buffer pass's)" : "",
                                   GetCurrentThreadId(), Opaque(info->renderPass),
                                   secondary_contents ? "secondary" : "inline", info->renderArea.extent.width,
                                   info->renderArea.extent.height);
    for (std::uint32_t a = 0u; a < pass.attachments.size(); ++a) {
      const Attachment& d = pass.attachments[a];
      const ViewDesc* view = ViewOf(framebuffer, a);
      std::string role;
      if (view != nullptr && view->image == g_frame.lit) {
        role = " LIT";
      } else if (view != nullptr && view->image == g_frame.depth) {
        role = " DEPTH";
      } else if (view != nullptr) {
        role = std::format(" 0x{:X}", Opaque(view->image));
      }
      text += std::format("{}{}: {} {} {}->{}{}", a != 0u ? "; " : "", a, FormatText(d.format), LoadText(d.load),
                          static_cast<int>(d.initial), static_cast<int>(d.final_layout), role);
    }
    text += std::format("], colours {}, depth {}{}{}{}", pass.colours.size(),
                        pass.depth == VK_ATTACHMENT_UNUSED ? std::string("none") : std::to_string(pass.depth),
                        lit_attachment != VK_ATTACHMENT_UNUSED ? std::format(", lit-image pass #{}", g_frame.lit_passes)
                                                               : std::string(),
                        candidate ? std::string(", THE TRANSPARENCY PASS") : std::string(),
                        copied ? std::format(", copy after its end (attachment {})", target_attachment)
                               : std::string());
    trace(text);
  }
}

void AfterEnd(VkCommandBuffer command_buffer) {
  if (!Ready()) return;
  const std::lock_guard lock(g_mutex);
  if (g_pending.empty()) return;
  const auto found = g_pending.find(Opaque(command_buffer));
  if (found == g_pending.end()) return;
  const PendingEnd pending = found->second;
  g_pending.erase(found);
  if (pending.frame != g_frame.number || !g_frame.open) return;  // (another frame's pass)
  if (pending.layer) {
    // (A reset-pass copy of this frame already holds all its glass: a later per-pass one would be the next frame's.)
    if (!g_frame.layer_clear_copied && RecordLayerCopy(command_buffer, pending.image, pending.range, pending.final_layout)) {
      ++g_layer_fallback_copies;
    }
    return;
  }
  if (!contact::g_before_glass.load(std::memory_order_relaxed)) {
    ++g_stats.off_live;
    return;
  }
  if (g_frame.transparency_seen) ++g_stats.late_ends;  // (recorded on another thread after it: still before it on the GPU)
  if (RecordCopy(command_buffer, pending.image, pending.range, pending.final_layout)) {
    g_stats.last_ordinal = pending.ordinal;
    if (g_frame.tracing && g_frame.trace_lines < kTraceLines) {
      ++g_frame.trace_lines;
      Log(std::format("trace frame {} after begin {}: COPIED the lit image at the end of lit-image pass #{} (command "
                      "buffer 0x{:X}, layout {})",
                      g_frame.number, g_frame.begins, pending.ordinal, Opaque(command_buffer),
                      static_cast<int>(pending.final_layout)));
    }
  }
}

void NoteUpscaler(VkCommandBuffer command_buffer, std::uint64_t color_image) {
  if (!Ready()) return;
  const std::lock_guard lock(g_mutex);
  ++g_stats.upscaler;
  g_last_upscaler = color_image;
  if (g_frame.open && !g_frame.upscaler_seen) {
    g_frame.upscaler_seen = true;
    if (color_image != 0u && color_image == Opaque(g_frame.lit)) ++g_stats.upscaler_input_lit;
    if (g_frame.copied && g_copy.command_buffer == Opaque(command_buffer)) ++g_stats.upscaler_cb_copy;
    if (g_frame.tracing && g_frame.trace_lines < kTraceLines) {
      ++g_frame.trace_lines;
      Log(std::format("trace frame {} after begin {}: THE UPSCALER in command buffer 0x{:X}{} thread {}; its colour "
                      "input 0x{:X} {} the lit image; copy {}",
                      g_frame.number, g_frame.begins, Opaque(command_buffer),
                      Opaque(command_buffer) == g_frame.gbuffer_cb ? " (the G-buffer pass's)" : "", GetCurrentThreadId(),
                      color_image, color_image == Opaque(g_frame.lit) ? "IS" : "is NOT",
                      g_frame.copied ? "made" : "not made yet"));
    }
  }
  MaybeSummary();
}

bool TakeOpaque(VkCommandBuffer command_buffer, std::uint32_t width, std::uint32_t height, FrameOpaque* out) {
  if (!Ready() || out == nullptr || command_buffer == VK_NULL_HANDLE) return false;
  const std::lock_guard lock(g_mutex);
  if (g_copy.serial == 0u || g_copy.serial == g_taken_serial || g_copy.image >= g_images.size()) {
    ++g_stats.stale;
    return false;
  }
  const OpaqueImage& image = g_images[g_copy.image];
  if (image.width != width || image.height != height) {
    ++g_stats.size_mismatch;
    return false;
  }
  const VkImageMemoryBarrier barrier = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                                        nullptr,
                                        VK_ACCESS_TRANSFER_WRITE_BIT,
                                        VK_ACCESS_SHADER_READ_BIT,
                                        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                        VK_IMAGE_LAYOUT_GENERAL,
                                        VK_QUEUE_FAMILY_IGNORED,
                                        VK_QUEUE_FAMILY_IGNORED,
                                        image.image,
                                        {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u}};
  g_next.cmd_pipeline_barrier(command_buffer, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0u,
                              0u, nullptr, 0u, nullptr, 1u, &barrier);
  g_taken_serial = g_copy.serial;
  ++g_stats.taken;
  out->image = image.image;
  out->view = image.view;
  out->width = image.width;
  out->height = image.height;
  return true;
}

bool TakeLayer(VkCommandBuffer command_buffer, std::uint32_t width, std::uint32_t height, FrameOpaque* out) {
  if (!Ready() || out == nullptr || command_buffer == VK_NULL_HANDLE) return false;
  const std::lock_guard lock(g_mutex);
  if (g_layer_copy.serial == 0u || g_layer_copy.image >= g_layer_images.size()) {
    ++g_layer_stale;
    return false;
  }
  const OpaqueImage& image = g_layer_images[g_layer_copy.image];
  if (image.width != width || image.height != height) return false;
  if (g_layer_copy.serial == g_layer_taken_serial) {
    // Already taken (GENERAL): a second reader of this frame's copy (GI, then the contact pass). A copy left from an
    // earlier frame (none this frame) is not used.
    if (!g_frame.layer_copied) {
      ++g_layer_stale;
      return false;
    }
  } else {
    const VkImageMemoryBarrier barrier = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                                          nullptr,
                                          VK_ACCESS_TRANSFER_WRITE_BIT,
                                          VK_ACCESS_SHADER_READ_BIT,
                                          VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                          VK_IMAGE_LAYOUT_GENERAL,
                                          VK_QUEUE_FAMILY_IGNORED,
                                          VK_QUEUE_FAMILY_IGNORED,
                                          image.image,
                                          {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u}};
    g_next.cmd_pipeline_barrier(command_buffer, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                0u, 0u, nullptr, 0u, nullptr, 1u, &barrier);
    g_layer_taken_serial = g_layer_copy.serial;
  }
  ++g_layer_taken;
  out->image = image.image;
  out->view = image.view;
  out->width = image.width;
  out->height = image.height;
  return true;
}

bool TakeLayerShared(VkCommandBuffer command_buffer, std::uint32_t width, std::uint32_t height, FrameOpaque* out) {
  if (!Ready() || out == nullptr || command_buffer == VK_NULL_HANDLE) return false;
  const std::lock_guard lock(g_mutex);
  if (g_layer_copy.serial == 0u || g_layer_copy.image >= g_layer_images.size()) return false;
  const OpaqueImage& image = g_layer_images[g_layer_copy.image];
  if (image.width != width || image.height != height) return false;
  // A copy from the last few frames (the game often begins its next G-buffer pass before this frame's prepare; Dec 9
  // 2026: a frame or two without a copy made the whole GI glass view flash white); an older one (no copy lately:
  // menus, loading) is not used.
  if (g_frame.number > g_layer_copy_frame + 4u) {
    ++g_layer_shared_old;
    return false;
  }
  ++g_layer_age[g_layer_copy_frame > g_frame.number
                     ? 5u
                     : static_cast<std::size_t>(std::min<std::uint64_t>(g_frame.number - g_layer_copy_frame, 4u))];
  if (g_layer_copy.serial == g_layer_taken_serial) ++g_layer_shared_reads;
  if (g_layer_copy.serial != g_layer_taken_serial) {
    // Not taken yet: this reader moves it to GENERAL (as TakeLayer's first reader).
    const VkImageMemoryBarrier barrier = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                                          nullptr,
                                          VK_ACCESS_TRANSFER_WRITE_BIT,
                                          VK_ACCESS_SHADER_READ_BIT,
                                          VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                          VK_IMAGE_LAYOUT_GENERAL,
                                          VK_QUEUE_FAMILY_IGNORED,
                                          VK_QUEUE_FAMILY_IGNORED,
                                          image.image,
                                          {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u}};
    g_next.cmd_pipeline_barrier(command_buffer, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                0u, 0u, nullptr, 0u, nullptr, 1u, &barrier);
    g_layer_taken_serial = g_layer_copy.serial;
  }
  out->image = image.image;
  out->view = image.view;
  out->width = image.width;
  out->height = image.height;
  return true;
}

}  // namespace renodx::games::detroitbecomehuman::dlss::glass_copy
