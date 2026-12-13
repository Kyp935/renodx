/*
 * SPDX-License-Identifier: MIT
 *
 * Albedo probe (log only) and albedo output; see albedo_probe.hpp. All builds since the Dec 2 2026 merge.
 */

#include "albedo_probe.hpp"

#include <Windows.h>

#include <include/reshade.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "../../../utils/hash.hpp"
#include "albedo_spirv.hpp"
// Shadows Before Glass (Dec 3 2026): shares these hooks (render passes, framebuffers, begins), plus image views and
// framebuffer destroys of its own; nothing of it runs unless ContactShadowsBeforeGlass=1 at start.
#include "glass_copy.hpp"
#include "test_tools.hpp"  // kTestLogs (Dec 3 2026)

namespace renodx::games::detroitbecomehuman::dlss::albedo_probe {
namespace {

namespace spv = ::renodx::games::detroitbecomehuman::dlss::albedo_spirv;

constexpr std::size_t kKinds = static_cast<std::size_t>(spv::Kind::kCount) + 1u;  // + "no pixel shader known"
constexpr std::size_t kUnknownKind = kKinds - 1u;
constexpr std::uint64_t kSummaryMs = 10000u;
constexpr std::uint32_t kDetailBegins = 2u;      // begins per subpass logged with their images
constexpr std::uint32_t kFramebufferLines = 12u;
constexpr std::size_t kUnfoundHashes = 24u;

void Log(const std::string& text) {
  reshade::log::message(reshade::log::level::info, ("Detroit albedo probe: " + text).c_str());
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

// Dec 7 2026 (precompile work): RenoDX's CRC-32 (same values), now eight bytes at a time (fsr-patch/src/utils/hash.hpp).
[[nodiscard]] std::uint32_t Crc32(const void* data, std::size_t size) {
  return renodx::utils::hash::ComputeCRC32(static_cast<const std::uint8_t*>(data), size);
}

[[nodiscard]] std::string FormatText(VkFormat format) {
  switch (format) {
    case VK_FORMAT_R8_UNORM: return "R8_UNORM";
    case VK_FORMAT_R8G8_UNORM: return "R8G8_UNORM";
    case VK_FORMAT_R8G8B8A8_UNORM: return "R8G8B8A8_UNORM";
    case VK_FORMAT_R8G8B8A8_SRGB: return "R8G8B8A8_SRGB";
    case VK_FORMAT_B8G8R8A8_UNORM: return "B8G8R8A8_UNORM";
    case VK_FORMAT_B8G8R8A8_SRGB: return "B8G8R8A8_SRGB";
    case VK_FORMAT_A2B10G10R10_UNORM_PACK32: return "A2B10G10R10_UNORM";
    case VK_FORMAT_R16_SFLOAT: return "R16_SFLOAT";
    case VK_FORMAT_R16G16_SFLOAT: return "R16G16_SFLOAT";
    case VK_FORMAT_R16G16B16A16_SFLOAT: return "R16G16B16A16_SFLOAT";
    case VK_FORMAT_R16G16B16A16_UNORM: return "R16G16B16A16_UNORM";
    case VK_FORMAT_R32_UINT: return "R32_UINT";
    case VK_FORMAT_R32_SFLOAT: return "R32_SFLOAT";
    case VK_FORMAT_R32G32_SFLOAT: return "R32G32_SFLOAT";
    case VK_FORMAT_B10G11R11_UFLOAT_PACK32: return "B10G11R11_UFLOAT";
    case VK_FORMAT_D16_UNORM: return "D16_UNORM";
    case VK_FORMAT_D32_SFLOAT: return "D32_SFLOAT";
    case VK_FORMAT_D24_UNORM_S8_UINT: return "D24_UNORM_S8_UINT";
    case VK_FORMAT_D32_SFLOAT_S8_UINT: return "D32_SFLOAT_S8_UINT";
    default: return std::format("format {}", static_cast<int>(format));
  }
}

[[nodiscard]] const char* LoadText(VkAttachmentLoadOp op) {
  switch (op) {
    case VK_ATTACHMENT_LOAD_OP_LOAD: return "load";
    case VK_ATTACHMENT_LOAD_OP_CLEAR: return "clear";
    case VK_ATTACHMENT_LOAD_OP_DONT_CARE: return "dont-care";
    default: return "none";
  }
}

[[nodiscard]] const char* StoreText(VkAttachmentStoreOp op) {
  switch (op) {
    case VK_ATTACHMENT_STORE_OP_STORE: return "store";
    case VK_ATTACHMENT_STORE_OP_DONT_CARE: return "dont-care";
    default: return "none";
  }
}

[[nodiscard]] std::string SubpassText(std::uint32_t subpass) {
  return subpass == VK_SUBPASS_EXTERNAL ? std::string("ext") : std::to_string(subpass);
}

struct Next {
  PFN_vkCreateShaderModule create_shader_module = nullptr;
  PFN_vkDestroyShaderModule destroy_shader_module = nullptr;
  PFN_vkCreateRenderPass create_render_pass = nullptr;
  PFN_vkCreateRenderPass2 create_render_pass2 = nullptr;
  PFN_vkCreateRenderPass2 create_render_pass2_khr = nullptr;
  PFN_vkDestroyRenderPass destroy_render_pass = nullptr;
  PFN_vkCreateFramebuffer create_framebuffer = nullptr;
  PFN_vkCreateGraphicsPipelines create_graphics_pipelines = nullptr;
  PFN_vkCmdBeginRenderPass cmd_begin = nullptr;
  PFN_vkCmdBeginRenderPass2 cmd_begin2 = nullptr;
  PFN_vkCmdBeginRenderPass2 cmd_begin2_khr = nullptr;
  PFN_vkCmdNextSubpass cmd_next = nullptr;
  PFN_vkCmdNextSubpass2 cmd_next2 = nullptr;
  PFN_vkCmdNextSubpass2 cmd_next2_khr = nullptr;
  PFN_vkCmdEndRenderPass cmd_end = nullptr;
  PFN_vkCmdEndRenderPass2 cmd_end2 = nullptr;
  PFN_vkCmdEndRenderPass2 cmd_end2_khr = nullptr;
  // Albedo output (RtPocAlbedo=1): our image per framebuffer size.
  PFN_vkCreateImage create_image = nullptr;
  PFN_vkGetImageMemoryRequirements image_requirements = nullptr;
  PFN_vkAllocateMemory allocate_memory = nullptr;
  PFN_vkBindImageMemory bind_image_memory = nullptr;
  PFN_vkCreateImageView create_image_view = nullptr;
  PFN_vkDestroyImage destroy_image = nullptr;  // only to free a half-made image set (Dec 5 2026 code review)
  PFN_vkFreeMemory free_memory = nullptr;
  // Shadows Before Glass (glass_copy.cpp): its own hooks' next functions.
  PFN_vkDestroyImageView destroy_image_view = nullptr;
  PFN_vkDestroyFramebuffer destroy_framebuffer = nullptr;
};
Next g_next;
std::atomic<bool> g_ready = false;
std::uint64_t g_start_ms = 0u;
VkPhysicalDeviceMemoryProperties g_memory_properties = {};

// ---- Albedo output (step 2 of option 1; RtPocAlbedo=1) ------------------------------------------
// The non-skin G-buffer render passes (5 colour targets) and the skin / SSS ones (6) get one more colour
// target: our R8G8B8A8_SRGB image (location 5 / 6). Non-skin passes clear it (loadOp CLEAR from UNDEFINED);
// skin passes load it (they run after, in the same frame). Pipelines made for those passes get one more blend
// target and the patched pixel shader (albedo_spirv.hpp PatchModule), or write mask 0 when there is none.
constexpr VkFormat kAlbedoFormat = VK_FORMAT_R8G8B8A8_SRGB;
// The lighting split (Dec 2 2026 evening; albedo_spirv.hpp FindLighting): a second target right after the albedo
// one (location 6 / skin 7): rgb = the game's indirect (probe GI x albedo, after AO), a = the luminance of its
// direct light (after AO), in Location 0's units; cleared to -1 = unknown.
constexpr VkFormat kLightingFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
// The material info (Dec 2 2026 evening, item 5; albedo_spirv.hpp PatchModule info_location): a third target after the
// lighting split, non-skin passes only (location 7: the skin passes already use all 8 colour targets a GPU must
// support): r = the game's flags byte (bits 0-3 TAA value, 5 display flag, 6 skin, 7 opaque), g = its scene zone;
// Dec 3 2026: b / a = the AO factors the game applied to its indirect / direct light (where the split is found).
// Cleared to 0 = unknown. (R8G8_UNORM until Dec 3.)
constexpr VkFormat kInfoFormat = VK_FORMAT_R8G8B8A8_UNORM;

struct ExtendedPass {
  bool skin = false;
  std::uint32_t attachment = 0u;  // index of our albedo attachment (the lighting one follows it, then the info one)
  std::uint32_t count = 0u;       // attachments with ours
  std::uint32_t extras = 2u;      // our attachments: albedo + lighting (skin), + info (non-skin)
};

struct PatchedModule {
  VkShaderModule module = VK_NULL_HANDLE;
  bool skin = false;
};

struct AlbedoImage {
  VkImage image = VK_NULL_HANDLE;
  VkDeviceMemory memory = VK_NULL_HANDLE;
  VkImageView view = VK_NULL_HANDLE;
  VkImage lighting_image = VK_NULL_HANDLE;  // the lighting split's target of the same size
  VkDeviceMemory lighting_memory = VK_NULL_HANDLE;
  VkImageView lighting_view = VK_NULL_HANDLE;
  VkImage info_image = VK_NULL_HANDLE;  // the material info (flags, zone) of the same size
  VkDeviceMemory info_memory = VK_NULL_HANDLE;
  VkImageView info_view = VK_NULL_HANDLE;
  std::uint32_t width = 0u;
  std::uint32_t height = 0u;
};

std::unordered_map<std::uint64_t, ExtendedPass> g_extended;             // render pass -> extension
std::unordered_map<std::uint64_t, PatchedModule> g_patched_modules;     // original module -> patched
std::vector<AlbedoImage> g_images;                                      // one per framebuffer size
std::unordered_map<std::uint64_t, std::size_t> g_framebuffer_images;    // framebuffer -> image index
VkDevice g_images_device = VK_NULL_HANDLE;  // the device our images belong to (Dec 10 2026 review). Under g_mutex.
std::atomic<std::uint64_t> g_albedo_serial = 0u;                        // non-skin G-buffer begins
std::atomic<std::uint64_t> g_albedo_current = ~0ull;                    // image index of the last begin
std::atomic<std::uint64_t> g_albedo_reads = 0u;                         // consumer reads (window)
struct OutputStats {
  std::uint32_t passes_extended = 0u;
  std::uint32_t passes_failed = 0u;
  std::uint32_t framebuffers_extended = 0u;
  std::uint32_t framebuffers_imageless = 0u;
  std::uint32_t images = 0u;
  std::uint32_t modules_found = 0u;
  std::uint32_t modules_no_diffuse = 0u;
  std::uint32_t modules_skin = 0u;
  std::uint32_t modules_unpatched = 0u;
  std::uint32_t modules_failed = 0u;
  std::uint32_t pipelines_patched = 0u;
  std::uint32_t pipelines_masked = 0u;
  std::uint32_t pipelines_fallback_masked = 0u;
  std::uint32_t pipelines_fallback_original = 0u;
  std::uint32_t pipelines_failed = 0u;
  std::uint64_t begins = 0u;  // window
  std::uint64_t unextended_begins = 0u;  // extended passes begun with a framebuffer we did not extend (Dec 3)
};
OutputStats g_output;

[[nodiscard]] bool Active() { return Enabled() || OutputEnabled(); }

struct PassInfo {
  std::uint32_t number = 0u;
  bool gbuffer = false;
};

// Per (pass number, subpass): pipelines made for it, and the current 10-s window's use.
struct SubpassStats {
  std::uint32_t colours = 0u;
  bool gbuffer = false;
  std::uint32_t pipelines = 0u;
  std::array<std::uint32_t, kKinds> kinds = {};
  std::map<std::uint32_t, std::uint32_t> blend_counts;  // colour blend attachments -> pipelines
  std::uint32_t with_cache = 0u;
  std::uint32_t derivatives = 0u;
  std::uint32_t with_extensions = 0u;
  std::uint32_t module_in_chain = 0u;
  std::uint32_t flags_or = 0u;
  std::set<std::uint32_t> extension_types;
  std::set<std::uint32_t> dynamic_states;
  std::uint64_t first_ms = 0u;
  std::uint64_t last_ms = 0u;
  bool first_logged = false;
  std::uint32_t details_logged = 0u;
  // window
  std::uint64_t begins = 0u;
  std::uint64_t secondary = 0u;
  std::uint64_t steps = 0u;
  std::uint64_t draws = 0u;
  std::uint64_t binds = 0u;
  std::unordered_set<std::uint64_t> bound;
};

struct PipeInfo {
  std::uint32_t pass = 0u;
  std::uint32_t subpass = 0u;
  std::size_t kind = kUnknownKind;
};

struct ModuleInfo {
  std::uint32_t hash = 0u;
  spv::Kind kind = spv::Kind::kNotSpirv;
  std::uint32_t outputs = 0u;
};

struct CbState {
  std::uint32_t pass = 0u;
  std::uint32_t subpass = 0u;
};

std::mutex g_mutex;
std::unordered_map<std::uint64_t, PassInfo> g_passes;  // render passes with a subpass of 4+ colour targets
std::map<std::pair<std::uint32_t, std::uint32_t>, SubpassStats> g_subpasses;
std::unordered_map<std::uint64_t, std::uint32_t> g_framebuffers;  // framebuffer -> pass number
std::unordered_map<std::uint64_t, ModuleInfo> g_modules;          // pixel shader modules only
std::unordered_map<std::uint64_t, PipeInfo> g_pipes;              // pipelines made for tracked passes
std::unordered_map<std::uint64_t, CbState> g_cbs;                 // command buffers inside a tracked pass
std::atomic<std::uint32_t> g_active_cbs = 0u;
std::uint32_t g_pass_total = 0u;
std::uint32_t g_pass_v2 = 0u;
std::uint32_t g_pass_numbers = 0u;
std::uint32_t g_framebuffer_lines = 0u;
std::uint32_t g_framebuffer_total = 0u;
std::array<std::uint32_t, kKinds> g_module_kinds = {};
std::uint64_t g_frames = 0u;
std::uint64_t g_window_frames = 0u;
std::uint64_t g_last_summary_ms = 0u;
std::vector<std::uint32_t> g_unfound;  // G-buffer pipelines' pixel shaders without an albedo (hashes)

struct Detail {
  std::uint32_t pass = 0u;
  std::uint32_t subpass = 0u;
  bool log = false;
};
thread_local Detail t_detail;

// ---- Render passes ---------------------------------------------------------------------------
// VkRenderPassCreateInfo and VkRenderPassCreateInfo2 share the field names used here.
template <typename Info>
void NoteRenderPass(VkRenderPass pass, const Info& info, bool v2) {
  const std::lock_guard lock(g_mutex);
  ++g_pass_total;
  if (v2) ++g_pass_v2;
  std::uint32_t widest = 0u;
  for (std::uint32_t s = 0u; s < info.subpassCount && info.pSubpasses != nullptr; ++s) {
    widest = std::max(widest, info.pSubpasses[s].colorAttachmentCount);
  }
  if (widest < 4u) return;
  PassInfo p;
  p.number = ++g_pass_numbers;
  for (std::uint32_t s = 0u; s < info.subpassCount; ++s) {
    const auto& sub = info.pSubpasses[s];
    const std::uint32_t n = sub.colorAttachmentCount;
    bool gbuffer = false;
    if (n >= 5u && n <= 7u && sub.pColorAttachments != nullptr) {  // 6 / 7 with our albedo target
      const std::uint32_t a = sub.pColorAttachments[1].attachment;
      gbuffer = a < info.attachmentCount && info.pAttachments != nullptr
                && info.pAttachments[a].format == VK_FORMAT_R32_UINT;
    }
    p.gbuffer = p.gbuffer || gbuffer;
    auto& st = g_subpasses[{p.number, s}];
    st.colours = n;
    st.gbuffer = gbuffer;
  }
  std::string text = std::format("render pass #{}{} ({}, handle 0x{:X}): {} attachments [", p.number,
                                 p.gbuffer ? " G-BUFFER" : "", v2 ? "v2" : "v1", Opaque(pass), info.attachmentCount);
  for (std::uint32_t a = 0u; a < info.attachmentCount && info.pAttachments != nullptr; ++a) {
    const auto& d = info.pAttachments[a];
    text += std::format("{}{}: {} x{} {}/{} stencil {}/{} layout {}->{}", a != 0u ? "; " : "", a, FormatText(d.format),
                        static_cast<int>(d.samples), LoadText(d.loadOp), StoreText(d.storeOp),
                        LoadText(d.stencilLoadOp), StoreText(d.stencilStoreOp), static_cast<int>(d.initialLayout),
                        static_cast<int>(d.finalLayout));
  }
  text += std::format("]; {} subpasses [", info.subpassCount);
  for (std::uint32_t s = 0u; s < info.subpassCount; ++s) {
    const auto& sub = info.pSubpasses[s];
    text += std::format("{}{}: colour", s != 0u ? "; " : "", s);
    for (std::uint32_t c = 0u; c < sub.colorAttachmentCount && sub.pColorAttachments != nullptr; ++c) {
      const auto& r = sub.pColorAttachments[c];
      if (r.attachment == VK_ATTACHMENT_UNUSED) {
        text += " unused";
      } else {
        text += std::format(" {}@{}", r.attachment, static_cast<int>(r.layout));
      }
    }
    if (sub.pDepthStencilAttachment != nullptr && sub.pDepthStencilAttachment->attachment != VK_ATTACHMENT_UNUSED) {
      text += std::format(", depth {}@{}", sub.pDepthStencilAttachment->attachment,
                          static_cast<int>(sub.pDepthStencilAttachment->layout));
    }
    if (sub.inputAttachmentCount != 0u) {
      text += ", input";
      for (std::uint32_t c = 0u; c < sub.inputAttachmentCount && sub.pInputAttachments != nullptr; ++c) {
        text += std::format(" {}", sub.pInputAttachments[c].attachment);
      }
    }
    if (sub.preserveAttachmentCount != 0u) {
      text += ", preserve";
      for (std::uint32_t c = 0u; c < sub.preserveAttachmentCount && sub.pPreserveAttachments != nullptr; ++c) {
        text += std::format(" {}", sub.pPreserveAttachments[c]);
      }
    }
    if (sub.pResolveAttachments != nullptr) text += ", resolve";
  }
  text += std::format("]; {} dependencies [", info.dependencyCount);
  for (std::uint32_t d = 0u; d < info.dependencyCount && info.pDependencies != nullptr; ++d) {
    const auto& dep = info.pDependencies[d];
    text += std::format("{}{}->{} stages 0x{:X}->0x{:X} access 0x{:X}->0x{:X} flags {}", d != 0u ? "; " : "",
                        SubpassText(dep.srcSubpass), SubpassText(dep.dstSubpass),
                        static_cast<std::uint64_t>(dep.srcStageMask), static_cast<std::uint64_t>(dep.dstStageMask),
                        static_cast<std::uint64_t>(dep.srcAccessMask), static_cast<std::uint64_t>(dep.dstAccessMask),
                        static_cast<std::uint32_t>(dep.dependencyFlags));
  }
  text += std::format("]; made {:.1f} s after the device", static_cast<double>(NowMs() - g_start_ms) / 1000.0);
  g_passes[Opaque(pass)] = p;
  Log(text);
}

// 0 = not a G-buffer pass, 1 = non-skin (5 colour targets), 2 = skin / SSS (6).
[[nodiscard]] int GbufferKind(const VkRenderPassCreateInfo& info) {
  if (info.subpassCount != 1u || info.pSubpasses == nullptr || info.pAttachments == nullptr) return 0;
  const auto& sub = info.pSubpasses[0];
  if (sub.pColorAttachments == nullptr || sub.pResolveAttachments != nullptr || sub.inputAttachmentCount != 0u) {
    return 0;
  }
  static constexpr std::array<VkFormat, 5> kNonSkin = {VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R32_UINT,
                                                       VK_FORMAT_B8G8R8A8_SRGB, VK_FORMAT_R8_UNORM,
                                                       VK_FORMAT_R8_UNORM};
  static constexpr std::array<VkFormat, 6> kSkin = {VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R32_UINT,
                                                    VK_FORMAT_B8G8R8A8_SRGB, VK_FORMAT_R16G16B16A16_SFLOAT,
                                                    VK_FORMAT_R8_UNORM, VK_FORMAT_R8_UNORM};
  const auto matches = [&](const auto& formats) {
    if (sub.colorAttachmentCount != formats.size()) return false;
    for (std::uint32_t c = 0u; c < sub.colorAttachmentCount; ++c) {
      const std::uint32_t a = sub.pColorAttachments[c].attachment;
      if (a >= info.attachmentCount || info.pAttachments[a].format != formats[c]
          || info.pAttachments[a].samples != VK_SAMPLE_COUNT_1_BIT) {
        return false;
      }
    }
    return true;
  };
  if (matches(kNonSkin)) return 1;
  if (matches(kSkin)) return 2;
  return 0;
}

VKAPI_ATTR VkResult VKAPI_CALL HookCreateRenderPass(VkDevice device, const VkRenderPassCreateInfo* info,
                                                    const VkAllocationCallbacks* allocator, VkRenderPass* pass) {
  int kind = 0;
  if (OutputEnabled() && info != nullptr) {
    try {
      kind = GbufferKind(*info);
    } catch (...) {
      kind = 0;
    }
  }
  if (kind != 0) {
    // One more colour target: ours.
    const bool skin = kind == 2;
    std::vector<VkAttachmentDescription> attachments(info->pAttachments, info->pAttachments + info->attachmentCount);
    VkAttachmentDescription ours = {};
    ours.format = kAlbedoFormat;
    ours.samples = VK_SAMPLE_COUNT_1_BIT;
    ours.loadOp = skin ? VK_ATTACHMENT_LOAD_OP_LOAD : VK_ATTACHMENT_LOAD_OP_CLEAR;
    ours.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    ours.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    ours.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    ours.initialLayout = skin ? VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED;
    ours.finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    const std::uint32_t index = info->attachmentCount;
    attachments.push_back(ours);
    VkAttachmentDescription lighting = ours;  // the lighting split, right after (same load / store / layouts)
    lighting.format = kLightingFormat;
    attachments.push_back(lighting);
    const std::uint32_t extras = skin ? 2u : 3u;
    if (!skin) {
      VkAttachmentDescription material_info = ours;  // the material info, non-skin passes only (cleared)
      material_info.format = kInfoFormat;
      attachments.push_back(material_info);
    }
    const auto& sub = info->pSubpasses[0];
    std::vector<VkAttachmentReference> colours(sub.pColorAttachments, sub.pColorAttachments + sub.colorAttachmentCount);
    for (std::uint32_t extra = 0u; extra < extras; ++extra) {
      colours.push_back({index + extra, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL});
    }
    VkSubpassDescription extended_sub = sub;
    extended_sub.colorAttachmentCount = static_cast<std::uint32_t>(colours.size());
    extended_sub.pColorAttachments = colours.data();
    VkRenderPassCreateInfo extended = *info;
    extended.attachmentCount = static_cast<std::uint32_t>(attachments.size());
    extended.pAttachments = attachments.data();
    extended.pSubpasses = &extended_sub;
    const VkResult result = g_next.create_render_pass(device, &extended, allocator, pass);
    if (result == VK_SUCCESS && pass != nullptr && *pass != VK_NULL_HANDLE) {
      try {
        glass_copy::NoteRenderPass(*pass, extended);
        {
          const std::lock_guard lock(g_mutex);
          g_extended[Opaque(*pass)] = {skin, index, extended.attachmentCount, extras};
          ++g_output.passes_extended;
        }
        NoteRenderPass(*pass, extended, false);
        Log(std::format("albedo output: {} G-buffer render pass 0x{:X} now has our albedo target (attachment {}, "
                        "location {}), the lighting split's (attachment {}, location {}){}",
                        skin ? "skin" : "non-skin", Opaque(*pass), index, extended_sub.colorAttachmentCount - extras,
                        index + 1u, extended_sub.colorAttachmentCount - extras + 1u,
                        skin ? std::string()
                             : std::format(" and the material info's (attachment {}, location {})", index + 2u,
                                           extended_sub.colorAttachmentCount - 1u)));
      } catch (...) {
      }
      return result;
    }
    {
      const std::lock_guard lock(g_mutex);
      ++g_output.passes_failed;
    }
    Log(std::format("albedo output: extending a G-buffer render pass FAILED ({}); the game's own pass is used",
                    static_cast<int>(result)));
  }
  const VkResult result = g_next.create_render_pass(device, info, allocator, pass);
  if (result == VK_SUCCESS && info != nullptr && pass != nullptr && *pass != VK_NULL_HANDLE) {
    try {
      glass_copy::NoteRenderPass(*pass, *info);
      if (Active()) NoteRenderPass(*pass, *info, false);
    } catch (...) {
    }
  }
  return result;
}

VkResult CreateRenderPass2(PFN_vkCreateRenderPass2 next, VkDevice device, const VkRenderPassCreateInfo2* info,
                           const VkAllocationCallbacks* allocator, VkRenderPass* pass) {
  const VkResult result = next(device, info, allocator, pass);
  if (result == VK_SUCCESS && info != nullptr && pass != nullptr && *pass != VK_NULL_HANDLE) {
    try {
      glass_copy::NoteRenderPass2(*pass, *info);
      if (Active()) NoteRenderPass(*pass, *info, true);
    } catch (...) {
    }
  }
  return result;
}

VKAPI_ATTR VkResult VKAPI_CALL HookCreateRenderPass2(VkDevice device, const VkRenderPassCreateInfo2* info,
                                                     const VkAllocationCallbacks* allocator, VkRenderPass* pass) {
  return CreateRenderPass2(g_next.create_render_pass2, device, info, allocator, pass);
}

VKAPI_ATTR VkResult VKAPI_CALL HookCreateRenderPass2Khr(VkDevice device, const VkRenderPassCreateInfo2* info,
                                                        const VkAllocationCallbacks* allocator, VkRenderPass* pass) {
  return CreateRenderPass2(g_next.create_render_pass2_khr, device, info, allocator, pass);
}

VKAPI_ATTR void VKAPI_CALL HookDestroyRenderPass(VkDevice device, VkRenderPass pass,
                                                 const VkAllocationCallbacks* allocator) {
  if (pass != VK_NULL_HANDLE) {
    {
      const std::lock_guard lock(g_mutex);
      g_passes.erase(Opaque(pass));
      g_extended.erase(Opaque(pass));
    }
    try {
      glass_copy::ForgetRenderPass(pass);
    } catch (...) {
    }
  }
  g_next.destroy_render_pass(device, pass, allocator);
}

// ---- Framebuffers ----------------------------------------------------------------------------
// Dec 10 2026 review: our images for a size the game no longer draws at are freed once the last game framebuffer that
// holds them is destroyed (the game destroys a framebuffer only after the GPU is done with it) and they are not the
// latest G-buffer's (what LatestAlbedo hands out). Before, every DLSS mode or window size change left ~16 bytes per
// pixel behind for the session. The slot stays (indices are kept) and is reused by the next new size. Under g_mutex.
void FreeAlbedoImageIfUnused(VkDevice device, std::size_t index) {
  if (index >= g_images.size() || g_images[index].image == VK_NULL_HANDLE) return;
  if (index == g_albedo_current.load(std::memory_order_acquire)) return;
  for (const auto& [framebuffer, used] : g_framebuffer_images) {
    if (used == index) return;
  }
  if (g_next.destroy_image == nullptr || g_next.destroy_image_view == nullptr || g_next.free_memory == nullptr) return;
  AlbedoImage& a = g_images[index];
  Log(std::format("freed our Material Colors images {}x{} (no framebuffer uses them any more)", a.width, a.height));
  const auto drop = [&](VkImage image, VkDeviceMemory memory, VkImageView view) {
    if (view != VK_NULL_HANDLE) g_next.destroy_image_view(device, view, nullptr);
    if (image != VK_NULL_HANDLE) g_next.destroy_image(device, image, nullptr);
    if (memory != VK_NULL_HANDLE) g_next.free_memory(device, memory, nullptr);
  };
  drop(a.image, a.memory, a.view);
  drop(a.lighting_image, a.lighting_memory, a.lighting_view);
  drop(a.info_image, a.info_memory, a.info_view);
  a = {};  // width 0: never matches; reused by AlbedoImageFor
}

// Our albedo image for a framebuffer size (made on first use). Under g_mutex.
[[nodiscard]] std::size_t AlbedoImageFor(VkDevice device, std::uint32_t width, std::uint32_t height) {
  g_images_device = device;
  for (std::size_t i = 0u; i < g_images.size(); ++i) {
    if (g_images[i].width == width && g_images[i].height == height && g_images[i].image != VK_NULL_HANDLE) return i;
  }
  if (g_next.create_image == nullptr || g_next.image_requirements == nullptr || g_next.allocate_memory == nullptr
      || g_next.bind_image_memory == nullptr || g_next.create_image_view == nullptr) {
    return ~std::size_t{0};
  }
  // One colour target (image, memory, view) of a format; false on any failure.
  const auto make = [&](VkFormat format, VkImage* image, VkDeviceMemory* memory, VkImageView* view,
                        VkDeviceSize* bytes) {
    VkImageCreateInfo image_info = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    image_info.imageType = VK_IMAGE_TYPE_2D;
    image_info.format = format;
    image_info.extent = {width, height, 1u};
    image_info.mipLevels = 1u;
    image_info.arrayLayers = 1u;
    image_info.samples = VK_SAMPLE_COUNT_1_BIT;
    image_info.tiling = VK_IMAGE_TILING_OPTIMAL;
    image_info.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT
                       | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    image_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    image_info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (g_next.create_image(device, &image_info, nullptr, image) != VK_SUCCESS) {
      *image = VK_NULL_HANDLE;
      return false;
    }
    VkMemoryRequirements requirements = {};
    g_next.image_requirements(device, *image, &requirements);
    std::uint32_t type = ~0u;
    for (std::uint32_t t = 0u; t < g_memory_properties.memoryTypeCount; ++t) {
      if ((requirements.memoryTypeBits & (1u << t)) != 0u
          && (g_memory_properties.memoryTypes[t].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0u) {
        type = t;
        break;
      }
    }
    if (type == ~0u) return false;
    const VkMemoryAllocateInfo allocate = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, requirements.size, type};
    if (g_next.allocate_memory(device, &allocate, nullptr, memory) != VK_SUCCESS) {
      *memory = VK_NULL_HANDLE;
      return false;
    }
    if (g_next.bind_image_memory(device, *image, *memory, 0u) != VK_SUCCESS) return false;
    VkImageViewCreateInfo view_info = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    view_info.image = *image;
    view_info.viewType = VK_IMAGE_VIEW_TYPE_2D;
    view_info.format = format;
    view_info.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
    if (g_next.create_image_view(device, &view_info, nullptr, view) != VK_SUCCESS) {
      *view = VK_NULL_HANDLE;
      return false;
    }
    *bytes = requirements.size;
    return true;
  };
  AlbedoImage a;
  a.width = width;
  a.height = height;
  VkDeviceSize albedo_bytes = 0u;
  VkDeviceSize lighting_bytes = 0u;
  VkDeviceSize info_bytes = 0u;
  // On a failure, whatever was already made is freed (it used to stay, and the next framebuffer made it again;
  // Dec 5 2026 code review, only on out-of-memory).
  const auto drop = [&](VkImage* image, VkDeviceMemory* memory, VkImageView* view) {
    if (*view != VK_NULL_HANDLE && g_next.destroy_image_view != nullptr) g_next.destroy_image_view(device, *view, nullptr);
    if (*image != VK_NULL_HANDLE && g_next.destroy_image != nullptr) g_next.destroy_image(device, *image, nullptr);
    if (*memory != VK_NULL_HANDLE && g_next.free_memory != nullptr) g_next.free_memory(device, *memory, nullptr);
    *view = VK_NULL_HANDLE;
    *image = VK_NULL_HANDLE;
    *memory = VK_NULL_HANDLE;
  };
  const auto fail = [&]() {
    drop(&a.image, &a.memory, &a.view);
    drop(&a.lighting_image, &a.lighting_memory, &a.lighting_view);
    drop(&a.info_image, &a.info_memory, &a.info_view);
    return ~std::size_t{0};
  };
  if (!make(kAlbedoFormat, &a.image, &a.memory, &a.view, &albedo_bytes)) return fail();
  if (!make(kLightingFormat, &a.lighting_image, &a.lighting_memory, &a.lighting_view, &lighting_bytes)) {
    return fail();
  }
  if (!make(kInfoFormat, &a.info_image, &a.info_memory, &a.info_view, &info_bytes)) return fail();
  std::size_t slot = g_images.size();
  for (std::size_t i = 0u; i < g_images.size(); ++i) {
    if (g_images[i].image == VK_NULL_HANDLE) {  // a freed slot (Dec 10 2026 review)
      slot = i;
      break;
    }
  }
  if (slot == g_images.size()) {
    g_images.push_back(a);
  } else {
    g_images[slot] = a;
  }
  ++g_output.images;
  Log(std::format("albedo output: made our albedo image {}x{} (image 0x{:X}, {:.1f} MB), lighting image "
                  "(0x{:X}, {:.1f} MB) and material info image (0x{:X}, {:.1f} MB)",
                  width, height, Opaque(a.image), static_cast<double>(albedo_bytes) / 1048576.0,
                  Opaque(a.lighting_image), static_cast<double>(lighting_bytes) / 1048576.0, Opaque(a.info_image),
                  static_cast<double>(info_bytes) / 1048576.0));
  return slot;
}

VKAPI_ATTR VkResult VKAPI_CALL HookCreateFramebuffer(VkDevice device, const VkFramebufferCreateInfo* info,
                                                     const VkAllocationCallbacks* allocator,
                                                     VkFramebuffer* framebuffer) {
  if (OutputEnabled() && info != nullptr && framebuffer != nullptr) {
    std::size_t image = ~std::size_t{0};
    bool extend = false;
    std::uint32_t expected = 0u;
    try {
      const std::lock_guard lock(g_mutex);
      const auto pass = g_extended.find(Opaque(info->renderPass));
      if (pass != g_extended.end()) {
        if ((info->flags & VK_FRAMEBUFFER_CREATE_IMAGELESS_BIT) != 0u) {
          ++g_output.framebuffers_imageless;
          Log("albedo output: an IMAGELESS framebuffer for an extended G-buffer pass: not handled");
        } else if (info->attachmentCount + pass->second.extras == pass->second.count && info->layers == 1u) {
          image = AlbedoImageFor(device, info->width, info->height);
          extend = image != ~std::size_t{0};
          expected = pass->second.count;
          if (!extend) Log("albedo output: could not make our albedo image");
        }
      }
    } catch (...) {
      extend = false;
    }
    if (extend) {
      std::vector<VkImageView> views(info->pAttachments, info->pAttachments + info->attachmentCount);
      {
        const std::lock_guard lock(g_mutex);
        views.push_back(g_images[image].view);
        views.push_back(g_images[image].lighting_view);
        if (views.size() < expected) views.push_back(g_images[image].info_view);  // non-skin passes
      }
      VkFramebufferCreateInfo extended = *info;
      extended.attachmentCount = expected;
      extended.pAttachments = views.data();
      const VkResult result = g_next.create_framebuffer(device, &extended, allocator, framebuffer);
      if (result == VK_SUCCESS && *framebuffer != VK_NULL_HANDLE) {
        try {
          glass_copy::NoteFramebuffer(*framebuffer, *info);  // (the game's own attachments are the first ones)
          const std::lock_guard lock(g_mutex);
          g_framebuffer_images[Opaque(*framebuffer)] = image;
          ++g_output.framebuffers_extended;
          g_framebuffers[Opaque(*framebuffer)] = g_passes.count(Opaque(info->renderPass)) != 0u
                                                     ? g_passes[Opaque(info->renderPass)].number
                                                     : 0u;
          ++g_framebuffer_total;
        } catch (...) {
        }
      }
      return result;
    }
  }
  const VkResult result = g_next.create_framebuffer(device, info, allocator, framebuffer);
  if (result != VK_SUCCESS || info == nullptr || framebuffer == nullptr || *framebuffer == VK_NULL_HANDLE) {
    return result;
  }
  try {
    glass_copy::NoteFramebuffer(*framebuffer, *info);
  } catch (...) {
  }
  if (!Active()) return result;
  try {
    const std::lock_guard lock(g_mutex);
    const auto found = g_passes.find(Opaque(info->renderPass));
    if (found != g_passes.end()) {
      g_framebuffers[Opaque(*framebuffer)] = found->second.number;
      ++g_framebuffer_total;
      if (g_framebuffer_lines < kFramebufferLines) {
        ++g_framebuffer_lines;
        Log(std::format("framebuffer 0x{:X} for pass #{}: {}x{}x{}, {} attachments{}, made {:.1f} s after the device",
                        Opaque(*framebuffer), found->second.number, info->width, info->height, info->layers,
                        info->attachmentCount,
                        (info->flags & VK_FRAMEBUFFER_CREATE_IMAGELESS_BIT) != 0u ? " (imageless)" : "",
                        static_cast<double>(NowMs() - g_start_ms) / 1000.0));
      }
    }
  } catch (...) {
  }
  return result;
}

// Shadows Before Glass (glass_copy.cpp; only hooked while it is Ready()): the views behind each framebuffer.
VKAPI_ATTR void VKAPI_CALL HookDestroyFramebuffer(VkDevice device, VkFramebuffer framebuffer,
                                                  const VkAllocationCallbacks* allocator) {
  try {
    glass_copy::ForgetFramebuffer(framebuffer);
    // Material Colors' own records (Dec 5 2026 code review): they used to only grow, so a handle the driver reused
    // could find an old framebuffer's entry.
    if (framebuffer != VK_NULL_HANDLE) {
      const std::lock_guard lock(g_mutex);
      g_framebuffers.erase(Opaque(framebuffer));
      const auto used = g_framebuffer_images.find(Opaque(framebuffer));
      if (used != g_framebuffer_images.end()) {
        const std::size_t index = used->second;
        g_framebuffer_images.erase(used);
        FreeAlbedoImageIfUnused(device, index);
      }
    }
  } catch (...) {
  }
  g_next.destroy_framebuffer(device, framebuffer, allocator);
}

// Shadows Before Glass only (Dec 5 2026 code review): see glass_copy::WantsCopySource.
VKAPI_ATTR VkResult VKAPI_CALL HookCreateImage(VkDevice device, const VkImageCreateInfo* info,
                                               const VkAllocationCallbacks* allocator, VkImage* image) {
  bool add = false;
  try {
    add = info != nullptr && glass_copy::WantsCopySource(*info);
  } catch (...) {
  }
  if (!add) return g_next.create_image(device, info, allocator, image);
  VkImageCreateInfo patched = *info;
  patched.usage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
  const VkResult result = g_next.create_image(device, &patched, allocator, image);
  if (result == VK_SUCCESS) {
    try {
      glass_copy::NoteCopySourceAdded(*info);
    } catch (...) {
    }
  }
  return result;
}

VKAPI_ATTR VkResult VKAPI_CALL HookCreateImageView(VkDevice device, const VkImageViewCreateInfo* info,
                                                   const VkAllocationCallbacks* allocator, VkImageView* view) {
  const VkResult result = g_next.create_image_view(device, info, allocator, view);
  if (result == VK_SUCCESS && info != nullptr && view != nullptr && *view != VK_NULL_HANDLE) {
    try {
      glass_copy::NoteImageView(*view, *info);
    } catch (...) {
    }
  }
  return result;
}

VKAPI_ATTR void VKAPI_CALL HookDestroyImageView(VkDevice device, VkImageView view,
                                                const VkAllocationCallbacks* allocator) {
  try {
    glass_copy::ForgetImageView(view);
  } catch (...) {
  }
  g_next.destroy_image_view(device, view, allocator);
}

// ---- Shader modules and pipelines --------------------------------------------------------------
void NoteModule(VkDevice device, VkShaderModule module, const std::uint32_t* code, std::size_t size) {
  if (code == nullptr || size < 20u) return;
  const auto r = spv::FindAlbedo(code, size / 4u);
  if (r.kind == spv::Kind::kNotSpirv || r.kind == spv::Kind::kNotFragment) return;
  const std::uint32_t hash = Crc32(code, size);
  // Albedo output: a patched copy of every G-buffer pixel shader (5 outputs: non-skin, Location 5; 6: skin /
  // SSS, Location 6), used in place of the original in pipelines made for the extended passes.
  PatchedModule patched;
  bool tried = false;
  const char* why = "";
  if (OutputEnabled() && (r.outputs == 5u || r.outputs == 6u)) {
    tried = true;
    const bool skin = r.outputs == 6u;
    // Albedo at Location 5 / skin 6, the lighting split right after (6 / skin 7; skin shaders store "unknown"), the
    // material info at 7 (non-skin only: the skin passes have no room for a ninth colour target).
    const auto p = spv::PatchModule(code, size / 4u, skin ? 6u : 5u, skin, skin ? 7u : 6u, skin ? 0u : 7u);
    if (p.ok) {
      const VkShaderModuleCreateInfo patched_info = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0u,
                                                     p.words.size() * 4u, p.words.data()};
      if (g_next.create_shader_module(device, &patched_info, nullptr, &patched.module) == VK_SUCCESS) {
        patched.skin = skin;
      } else {
        patched.module = VK_NULL_HANDLE;
        why = "vkCreateShaderModule failed";
      }
    } else {
      why = p.why;
    }
  }
  const std::lock_guard lock(g_mutex);
  g_modules[Opaque(module)] = {hash, r.kind, r.outputs};
  ++g_module_kinds[static_cast<std::size_t>(r.kind)];
  if (!tried) return;
  if (patched.module != VK_NULL_HANDLE) {
    g_patched_modules[Opaque(module)] = patched;
    if (patched.skin) {
      ++g_output.modules_skin;
    } else if (r.kind == spv::Kind::kNoGi) {
      ++g_output.modules_no_diffuse;
    } else {
      ++g_output.modules_found;
    }
  } else if (std::strcmp(why, "vkCreateShaderModule failed") == 0) {
    ++g_output.modules_failed;
  } else {
    ++g_output.modules_unpatched;
  }
}

VKAPI_ATTR VkResult VKAPI_CALL HookCreateShaderModule(VkDevice device, const VkShaderModuleCreateInfo* info,
                                                      const VkAllocationCallbacks* allocator, VkShaderModule* module) {
  const VkResult result = g_next.create_shader_module(device, info, allocator, module);
  if (Active() && result == VK_SUCCESS && info != nullptr && module != nullptr && *module != VK_NULL_HANDLE) {
    try {
      NoteModule(device, *module, info->pCode, info->codeSize);
    } catch (...) {
    }
  }
  return result;
}

VKAPI_ATTR void VKAPI_CALL HookDestroyShaderModule(VkDevice device, VkShaderModule module,
                                                   const VkAllocationCallbacks* allocator) {
  VkShaderModule patched = VK_NULL_HANDLE;
  if (module != VK_NULL_HANDLE) {
    const std::lock_guard lock(g_mutex);
    g_modules.erase(Opaque(module));
    const auto found = g_patched_modules.find(Opaque(module));
    if (found != g_patched_modules.end()) {
      patched = found->second.module;
      g_patched_modules.erase(found);
    }
  }
  g_next.destroy_shader_module(device, module, allocator);
  if (patched != VK_NULL_HANDLE) g_next.destroy_shader_module(device, patched, nullptr);
}

void NotePipelines(VkPipelineCache cache, std::uint32_t count, const VkGraphicsPipelineCreateInfo* infos,
                   const VkPipeline* pipelines) {
  const std::lock_guard lock(g_mutex);
  const std::uint64_t now = NowMs() - g_start_ms;
  for (std::uint32_t i = 0u; i < count; ++i) {
    const auto& info = infos[i];
    if (pipelines[i] == VK_NULL_HANDLE) continue;
    const auto pass = g_passes.find(Opaque(info.renderPass));
    if (pass == g_passes.end()) continue;
    auto& st = g_subpasses[{pass->second.number, info.subpass}];
    if (st.pipelines == 0u) st.first_ms = now;
    st.last_ms = now;
    ++st.pipelines;
    std::size_t kind = kUnknownKind;
    std::uint32_t hash = 0u;
    for (std::uint32_t k = 0u; k < info.stageCount && info.pStages != nullptr; ++k) {
      const auto& stage = info.pStages[k];
      if (stage.stage != VK_SHADER_STAGE_FRAGMENT_BIT) continue;
      if (stage.module != VK_NULL_HANDLE) {
        const auto m = g_modules.find(Opaque(stage.module));
        if (m != g_modules.end()) {
          kind = static_cast<std::size_t>(m->second.kind);
          hash = m->second.hash;
        }
      } else {
        for (auto* p = static_cast<const VkBaseInStructure*>(stage.pNext); p != nullptr; p = p->pNext) {
          if (p->sType != VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO) continue;
          const auto* module_info = reinterpret_cast<const VkShaderModuleCreateInfo*>(p);
          const auto r = spv::FindAlbedo(module_info->pCode, module_info->codeSize / 4u);
          kind = static_cast<std::size_t>(r.kind);
          hash = Crc32(module_info->pCode, module_info->codeSize);
          ++st.module_in_chain;
        }
      }
    }
    ++st.kinds[kind];
    const std::uint32_t blend =
        info.pColorBlendState != nullptr ? info.pColorBlendState->attachmentCount : 0u;
    ++st.blend_counts[blend];
    if (cache != VK_NULL_HANDLE) ++st.with_cache;
    st.flags_or |= static_cast<std::uint32_t>(info.flags);
    if ((info.flags & VK_PIPELINE_CREATE_DERIVATIVE_BIT) != 0u) ++st.derivatives;
    if (info.pNext != nullptr) ++st.with_extensions;
    for (auto* p = static_cast<const VkBaseInStructure*>(info.pNext); p != nullptr; p = p->pNext) {
      st.extension_types.insert(static_cast<std::uint32_t>(p->sType));
    }
    if (info.pDynamicState != nullptr) {
      for (std::uint32_t d = 0u; d < info.pDynamicState->dynamicStateCount; ++d) {
        st.dynamic_states.insert(static_cast<std::uint32_t>(info.pDynamicState->pDynamicStates[d]));
      }
    }
    g_pipes[Opaque(pipelines[i])] = {pass->second.number, info.subpass, kind};
    if (st.gbuffer && kind != kUnknownKind && !spv::IsFound(static_cast<spv::Kind>(kind))
        && static_cast<spv::Kind>(kind) != spv::Kind::kNoGi && g_unfound.size() < kUnfoundHashes
        && std::find(g_unfound.begin(), g_unfound.end(), hash) == g_unfound.end()) {
      g_unfound.push_back(hash);
    }
    if (!st.first_logged) {
      st.first_logged = true;
      std::string blend_text;
      for (std::uint32_t a = 0u; a < blend && info.pColorBlendState->pAttachments != nullptr; ++a) {
        const auto& b = info.pColorBlendState->pAttachments[a];
        blend_text += std::format("{}{}:{}{}", a != 0u ? " " : "", a, b.blendEnable ? "blend/" : "",
                                  static_cast<std::uint32_t>(b.colorWriteMask));
      }
      Log(std::format("first pipeline for pass #{} subpass {}: pixel shader 0x{:08X} ({}), flags 0x{:X}, {} stages, "
                      "blend targets [{}], layout 0x{:X}, cache {}, base pipeline {}, extension structures {}",
                      pass->second.number, info.subpass, hash,
                      kind == kUnknownKind ? "module not seen" : spv::KindName(static_cast<spv::Kind>(kind)),
                      static_cast<std::uint32_t>(info.flags), info.stageCount, blend_text, Opaque(info.layout),
                      cache != VK_NULL_HANDLE ? "yes" : "no", info.basePipelineHandle != VK_NULL_HANDLE ? "yes" : "no",
                      info.pNext != nullptr ? "yes" : "none"));
    }
  }
}

// Albedo output: a pipeline for an extended pass gets one more blend target and, when its pixel shader was
// patched, the patched module (write mask on); otherwise write mask 0 on our target. Fallbacks: masked with
// the original shader, then the game's own create info.
VkResult CreateExtendedPipeline(VkDevice device, VkPipelineCache cache, const VkGraphicsPipelineCreateInfo& info,
                                const ExtendedPass& pass, VkShaderModule patched,
                                const VkAllocationCallbacks* allocator, VkPipeline* pipeline) {
  const auto count_outcome = [](std::uint32_t OutputStats::*member) {
    const std::lock_guard lock(g_mutex);
    ++(g_output.*member);
  };
  const auto* blend = info.pColorBlendState;
  // The game's 5 / 6, our albedo and the lighting split, and (non-skin) the material info: 8 either way.
  const std::uint32_t colours = (pass.skin ? 6u : 5u) + pass.extras;
  if (blend == nullptr || blend->pAttachments == nullptr || blend->attachmentCount + pass.extras != colours) {
    const VkResult result = g_next.create_graphics_pipelines(device, cache, 1u, &info, allocator, pipeline);
    count_outcome(result >= VK_SUCCESS ? &OutputStats::pipelines_fallback_original : &OutputStats::pipelines_failed);
    return result;
  }
  std::vector<VkPipelineColorBlendAttachmentState> attachments(blend->pAttachments,
                                                               blend->pAttachments + blend->attachmentCount);
  VkPipelineColorBlendAttachmentState ours = {};
  ours.blendEnable = VK_FALSE;
  ours.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
  ours.dstColorBlendFactor = VK_BLEND_FACTOR_ZERO;
  ours.colorBlendOp = VK_BLEND_OP_ADD;
  ours.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
  ours.dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
  ours.alphaBlendOp = VK_BLEND_OP_ADD;
  ours.colorWriteMask = 0u;
  for (std::uint32_t extra = 0u; extra < pass.extras; ++extra) {
    attachments.push_back(ours);  // the albedo, the lighting split, (non-skin) the material info
  }
  constexpr VkColorComponentFlags kAll =
      VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
  const auto set_masks = [&](VkColorComponentFlags mask) {
    for (std::uint32_t extra = 0u; extra < pass.extras; ++extra) {
      // (The material info image is R8G8B8A8 since Dec 3 2026: all four channels, like the others.)
      attachments[attachments.size() - pass.extras + extra].colorWriteMask = mask;
    }
  };
  VkPipelineColorBlendStateCreateInfo extended_blend = *blend;
  extended_blend.attachmentCount = static_cast<std::uint32_t>(attachments.size());
  extended_blend.pAttachments = attachments.data();
  VkGraphicsPipelineCreateInfo extended = info;
  extended.pColorBlendState = &extended_blend;
  if (patched != VK_NULL_HANDLE) {
    std::vector<VkPipelineShaderStageCreateInfo> stages(info.pStages, info.pStages + info.stageCount);
    for (auto& stage : stages) {
      if (stage.stage == VK_SHADER_STAGE_FRAGMENT_BIT) stage.module = patched;
    }
    extended.pStages = stages.data();
    // Where the game blends (decals, glass), our targets keep what the surface underneath wrote: a full write
    // would replace its albedo and lighting with the decal's.
    bool game_blends = false;
    for (std::uint32_t a = 0u; a < blend->attachmentCount; ++a) {
      const auto& b = blend->pAttachments[a];
      // Blending switched on with ONE / ZERO is still a plain write.
      game_blends |= b.blendEnable != VK_FALSE && b.colorWriteMask != 0u
                     && !(b.srcColorBlendFactor == VK_BLEND_FACTOR_ONE && b.dstColorBlendFactor == VK_BLEND_FACTOR_ZERO);
    }
    set_masks(game_blends ? 0u : kAll);
    if (game_blends) {
      static std::atomic<int> logged{0};
      if (logged.fetch_add(1) < 3) Log("albedo output: a blended pipeline keeps the surface's albedo (write mask 0)");
    }
    const VkResult result = g_next.create_graphics_pipelines(device, cache, 1u, &extended, allocator, pipeline);
    if (result >= VK_SUCCESS) {
      count_outcome(&OutputStats::pipelines_patched);
      return result;
    }
    Log(std::format("albedo output: a pipeline with the patched pixel shader FAILED ({}); trying without it",
                    static_cast<int>(result)));
    extended.pStages = info.pStages;
    set_masks(0u);
  }
  VkResult result = g_next.create_graphics_pipelines(device, cache, 1u, &extended, allocator, pipeline);
  if (result >= VK_SUCCESS) {
    count_outcome(patched != VK_NULL_HANDLE ? &OutputStats::pipelines_fallback_masked
                                            : &OutputStats::pipelines_masked);
    return result;
  }
  result = g_next.create_graphics_pipelines(device, cache, 1u, &info, allocator, pipeline);
  count_outcome(result >= VK_SUCCESS ? &OutputStats::pipelines_fallback_original : &OutputStats::pipelines_failed);
  return result;
}

VKAPI_ATTR VkResult VKAPI_CALL HookCreateGraphicsPipelines(VkDevice device, VkPipelineCache cache,
                                                           std::uint32_t count,
                                                           const VkGraphicsPipelineCreateInfo* infos,
                                                           const VkAllocationCallbacks* allocator,
                                                           VkPipeline* pipelines) {
  std::vector<int> extended;  // per create info: -1 = not extended, else index into passes
  std::vector<ExtendedPass> passes;
  std::vector<VkShaderModule> patched;
  if (OutputEnabled() && infos != nullptr && pipelines != nullptr && count != 0u) {
    try {
      const std::lock_guard lock(g_mutex);
      if (!g_extended.empty()) {
        extended.assign(count, -1);
        patched.assign(count, VK_NULL_HANDLE);
        for (std::uint32_t i = 0u; i < count; ++i) {
          const auto pass = g_extended.find(Opaque(infos[i].renderPass));
          if (pass == g_extended.end()) continue;
          extended[i] = static_cast<int>(passes.size());
          passes.push_back(pass->second);
          for (std::uint32_t k = 0u; k < infos[i].stageCount && infos[i].pStages != nullptr; ++k) {
            const auto& stage = infos[i].pStages[k];
            if (stage.stage != VK_SHADER_STAGE_FRAGMENT_BIT || stage.module == VK_NULL_HANDLE) continue;
            const auto m = g_patched_modules.find(Opaque(stage.module));
            if (m != g_patched_modules.end() && m->second.skin == pass->second.skin) patched[i] = m->second.module;
          }
        }
        if (passes.empty()) extended.clear();
      }
    } catch (...) {
      extended.clear();
    }
  }
  VkResult result = VK_SUCCESS;
  if (extended.empty()) {
    result = g_next.create_graphics_pipelines(device, cache, count, infos, allocator, pipelines);
  } else {
    // One pipeline at a time, so a failed one can be retried alone.
    for (std::uint32_t i = 0u; i < count; ++i) {
      const VkResult one =
          extended[i] < 0
              ? g_next.create_graphics_pipelines(device, cache, 1u, &infos[i], allocator, &pipelines[i])
              : CreateExtendedPipeline(device, cache, infos[i], passes[static_cast<std::size_t>(extended[i])],
                                       patched[i], allocator, &pipelines[i]);
      if (one < VK_SUCCESS && result >= VK_SUCCESS) result = one;
    }
  }
  if (Enabled() && infos != nullptr && pipelines != nullptr && result >= VK_SUCCESS) {
    try {
      NotePipelines(cache, count, infos, pipelines);
    } catch (...) {
    }
  }
  return result;
}

// ---- Recording ---------------------------------------------------------------------------------
// Before the next layer's begin: marks the command buffer and, for the first begins of each subpass,
// asks ReShade's begin_render_pass callback (same thread, inside the next call) to log the images.
void BeforeBegin(VkCommandBuffer command_buffer, const VkRenderPassBeginInfo* info, bool secondary) {
  t_detail.log = false;
  if (info == nullptr) return;
  const std::lock_guard lock(g_mutex);
  const auto pass = g_passes.find(Opaque(info->renderPass));
  if (pass == g_passes.end()) {
    if (g_cbs.erase(Opaque(command_buffer)) != 0u) g_active_cbs.store(static_cast<std::uint32_t>(g_cbs.size()));
    return;
  }
  const std::uint32_t number = pass->second.number;
  g_cbs[Opaque(command_buffer)] = {number, 0u};
  g_active_cbs.store(static_cast<std::uint32_t>(g_cbs.size()));
  auto& st = g_subpasses[{number, 0u}];
  ++st.begins;
  if (secondary) ++st.secondary;
  if (st.details_logged < kDetailBegins) {
    ++st.details_logged;
    std::string clears;
    for (std::uint32_t c = 0u; c < info->clearValueCount && c < 8u && info->pClearValues != nullptr; ++c) {
      const auto& v = info->pClearValues[c];
      clears += std::format("{}({:.3g} {:.3g} {:.3g} {:.3g} / u{})", c != 0u ? " " : "", v.color.float32[0],
                            v.color.float32[1], v.color.float32[2], v.color.float32[3], v.color.uint32[0]);
    }
    const auto fb = g_framebuffers.find(Opaque(info->framebuffer));
    Log(std::format("pass #{} begin: framebuffer 0x{:X} ({}), area {}x{} at {},{}, contents {}, {} clear values {}",
                    number, Opaque(info->framebuffer), fb != g_framebuffers.end() ? "seen" : "not seen",
                    info->renderArea.extent.width, info->renderArea.extent.height, info->renderArea.offset.x,
                    info->renderArea.offset.y, secondary ? "secondary command buffers" : "inline",
                    info->clearValueCount, clears));
    t_detail = {number, 0u, true};
  }
}

void BeforeNextSubpass(VkCommandBuffer command_buffer, bool secondary) {
  t_detail.log = false;
  if (g_active_cbs.load(std::memory_order_relaxed) == 0u) return;
  const std::lock_guard lock(g_mutex);
  const auto found = g_cbs.find(Opaque(command_buffer));
  if (found == g_cbs.end()) return;
  ++g_subpasses[{found->second.pass, found->second.subpass}].steps;
  ++found->second.subpass;
  auto& st = g_subpasses[{found->second.pass, found->second.subpass}];
  ++st.begins;
  if (secondary) ++st.secondary;
  if (st.details_logged < kDetailBegins) {
    ++st.details_logged;
    t_detail = {found->second.pass, found->second.subpass, true};
  }
}

void AtEnd(VkCommandBuffer command_buffer) {
  t_detail.log = false;
  if (g_active_cbs.load(std::memory_order_relaxed) == 0u) return;
  const std::lock_guard lock(g_mutex);
  if (g_cbs.erase(Opaque(command_buffer)) != 0u) g_active_cbs.store(static_cast<std::uint32_t>(g_cbs.size()));
}

// Albedo output: a begin of an extended non-skin pass marks which image this frame writes and supplies the
// clear value of our target (the game passes none). Returns the begin info to use.
const VkRenderPassBeginInfo* ExtendBegin(const VkRenderPassBeginInfo* info, VkRenderPassBeginInfo* extended,
                                         std::vector<VkClearValue>* clears) {
  if (!OutputEnabled() || info == nullptr) return info;
  try {
    const std::lock_guard lock(g_mutex);
    const auto pass = g_extended.find(Opaque(info->renderPass));
    if (pass == g_extended.end()) return info;
    const auto image = g_framebuffer_images.find(Opaque(info->framebuffer));
    if (image == g_framebuffer_images.end()) {
      // GPU crash hunt (Dec 3 2026: two "render target width overrun" GPU faults on the way to the main menu,
      // both with Material Colors on). A pass with our extra targets begun with a framebuffer DGI did not
      // extend would have them missing. Logged in every build (a problem line); the first 3 and every 1000th.
      ++g_output.unextended_begins;
      if (g_output.unextended_begins <= 3u || g_output.unextended_begins % 1000u == 0u) {
        reshade::log::message(
            reshade::log::level::warning,
            std::format("Detroit albedo probe: albedo output: a {} G-buffer pass (0x{:X}) began with a framebuffer "
                        "(0x{:X}) DGI did not give its extra targets ({} times so far): a possible GPU crash",
                        pass->second.skin ? "skin" : "non-skin", Opaque(info->renderPass),
                        Opaque(info->framebuffer), g_output.unextended_begins)
                .c_str());
      }
    }
    if (pass->second.skin) return info;
    if (image != g_framebuffer_images.end()) {
      const std::uint64_t previous = g_albedo_current.exchange(image->second, std::memory_order_acq_rel);
      // A size change: the previous size's images go once no framebuffer holds them (Dec 10 2026 review).
      if (previous != image->second && previous != ~0ull) {
        FreeAlbedoImageIfUnused(g_images_device, static_cast<std::size_t>(previous));
      }
      g_albedo_serial.fetch_add(1u, std::memory_order_acq_rel);
      ++g_output.begins;
    }
    clears->assign(pass->second.count, VkClearValue{});
    for (std::uint32_t c = 0u; c < info->clearValueCount && c < pass->second.count && info->pClearValues != nullptr;
         ++c) {
      (*clears)[c] = info->pClearValues[c];
    }
    // The lighting split starts as "unknown" (-1) where no patched shader draws.
    if (pass->second.attachment + 1u < pass->second.count) {
      VkClearValue unknown = {};
      unknown.color.float32[0] = unknown.color.float32[1] = unknown.color.float32[2] = unknown.color.float32[3] =
          -1.f;
      (*clears)[pass->second.attachment + 1u] = unknown;
    }
    *extended = *info;
    extended->clearValueCount = pass->second.count;
    extended->pClearValues = clears->data();
    return extended;
  } catch (...) {
    return info;
  }
}

VKAPI_ATTR void VKAPI_CALL HookCmdBeginRenderPass(VkCommandBuffer command_buffer, const VkRenderPassBeginInfo* info,
                                                  VkSubpassContents contents) {
  const bool secondary = contents == VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS;
  try {
    // Shadows Before Glass: may record its copy here, before the game's begin (outside any render pass).
    glass_copy::BeforeBegin(command_buffer, info, secondary);
  } catch (...) {
  }
  try {
    if (Active()) BeforeBegin(command_buffer, info, secondary);
  } catch (...) {
  }
  VkRenderPassBeginInfo extended = {};
  std::vector<VkClearValue> clears;
  g_next.cmd_begin(command_buffer, ExtendBegin(info, &extended, &clears), contents);
  t_detail.log = false;
}

void Begin2(PFN_vkCmdBeginRenderPass2 next, VkCommandBuffer command_buffer, const VkRenderPassBeginInfo* info,
            const VkSubpassBeginInfo* subpass_info) {
  const bool secondary =
      subpass_info != nullptr && subpass_info->contents == VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS;
  try {
    glass_copy::BeforeBegin(command_buffer, info, secondary);
  } catch (...) {
  }
  try {
    if (Active()) BeforeBegin(command_buffer, info, secondary);
  } catch (...) {
  }
  VkRenderPassBeginInfo extended = {};
  std::vector<VkClearValue> clears;
  next(command_buffer, ExtendBegin(info, &extended, &clears), subpass_info);
  t_detail.log = false;
}

VKAPI_ATTR void VKAPI_CALL HookCmdBeginRenderPass2(VkCommandBuffer command_buffer, const VkRenderPassBeginInfo* info,
                                                   const VkSubpassBeginInfo* subpass_info) {
  Begin2(g_next.cmd_begin2, command_buffer, info, subpass_info);
}

VKAPI_ATTR void VKAPI_CALL HookCmdBeginRenderPass2Khr(VkCommandBuffer command_buffer,
                                                      const VkRenderPassBeginInfo* info,
                                                      const VkSubpassBeginInfo* subpass_info) {
  Begin2(g_next.cmd_begin2_khr, command_buffer, info, subpass_info);
}

VKAPI_ATTR void VKAPI_CALL HookCmdNextSubpass(VkCommandBuffer command_buffer, VkSubpassContents contents) {
  try {
    BeforeNextSubpass(command_buffer, contents == VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS);
  } catch (...) {
  }
  g_next.cmd_next(command_buffer, contents);
  t_detail.log = false;
}

void Next2(PFN_vkCmdNextSubpass2 next, VkCommandBuffer command_buffer, const VkSubpassBeginInfo* begin_info,
           const VkSubpassEndInfo* end_info) {
  try {
    BeforeNextSubpass(command_buffer,
                      begin_info != nullptr && begin_info->contents == VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS);
  } catch (...) {
  }
  next(command_buffer, begin_info, end_info);
  t_detail.log = false;
}

VKAPI_ATTR void VKAPI_CALL HookCmdNextSubpass2(VkCommandBuffer command_buffer, const VkSubpassBeginInfo* begin_info,
                                               const VkSubpassEndInfo* end_info) {
  Next2(g_next.cmd_next2, command_buffer, begin_info, end_info);
}

VKAPI_ATTR void VKAPI_CALL HookCmdNextSubpass2Khr(VkCommandBuffer command_buffer,
                                                  const VkSubpassBeginInfo* begin_info,
                                                  const VkSubpassEndInfo* end_info) {
  Next2(g_next.cmd_next2_khr, command_buffer, begin_info, end_info);
}

// (Shadows Before Glass: after the game's end, outside the render pass, it may record its copy.)
void AfterEndForGlass(VkCommandBuffer command_buffer) {
  try {
    glass_copy::AfterEnd(command_buffer);
  } catch (...) {
  }
}

VKAPI_ATTR void VKAPI_CALL HookCmdEndRenderPass(VkCommandBuffer command_buffer) {
  try {
    AtEnd(command_buffer);
  } catch (...) {
  }
  g_next.cmd_end(command_buffer);
  AfterEndForGlass(command_buffer);
}

VKAPI_ATTR void VKAPI_CALL HookCmdEndRenderPass2(VkCommandBuffer command_buffer, const VkSubpassEndInfo* end_info) {
  try {
    AtEnd(command_buffer);
  } catch (...) {
  }
  g_next.cmd_end2(command_buffer, end_info);
  AfterEndForGlass(command_buffer);
}

VKAPI_ATTR void VKAPI_CALL HookCmdEndRenderPass2Khr(VkCommandBuffer command_buffer,
                                                    const VkSubpassEndInfo* end_info) {
  try {
    AtEnd(command_buffer);
  } catch (...) {
  }
  g_next.cmd_end2_khr(command_buffer, end_info);
  AfterEndForGlass(command_buffer);
}

// ---- ReShade events ----------------------------------------------------------------------------
void OnBeginRenderPass(reshade::api::command_list* cmd_list, std::uint32_t count,
                       const reshade::api::render_pass_render_target_desc* rts,
                       const reshade::api::render_pass_depth_stencil_desc* ds) {
  if (!t_detail.log) return;
  t_detail.log = false;
  try {
    auto* device = cmd_list->get_device();
    if (device == nullptr) return;
    std::string text = std::format("pass #{} subpass {}: ReShade sees {} colour targets [", t_detail.pass,
                                   t_detail.subpass, count);
    for (std::uint32_t i = 0u; i < count && rts != nullptr; ++i) {
      const auto resource = device->get_resource_from_view(rts[i].view);
      const auto desc = device->get_resource_desc(resource);
      const auto view_desc = device->get_resource_view_desc(rts[i].view);
      text += std::format("{}{}: image 0x{:X} {}x{} format {} (view {}), usage 0x{:X}, load {} store {}",
                          i != 0u ? "; " : "", i, resource.handle, desc.texture.width, desc.texture.height,
                          static_cast<std::uint32_t>(desc.texture.format), static_cast<std::uint32_t>(view_desc.format),
                          static_cast<std::uint32_t>(desc.usage), static_cast<std::uint32_t>(rts[i].load_op),
                          static_cast<std::uint32_t>(rts[i].store_op));
    }
    text += "]";
    if (ds != nullptr && ds->view.handle != 0u) {
      const auto resource = device->get_resource_from_view(ds->view);
      const auto desc = device->get_resource_desc(resource);
      text += std::format("; depth image 0x{:X} {}x{} format {}, depth load {} store {}", resource.handle,
                          desc.texture.width, desc.texture.height, static_cast<std::uint32_t>(desc.texture.format),
                          static_cast<std::uint32_t>(ds->depth_load_op), static_cast<std::uint32_t>(ds->depth_store_op));
    }
    Log(text);
  } catch (...) {
  }
}

SubpassStats* CurrentStats(reshade::api::command_list* cmd_list) {
  const auto found = g_cbs.find(cmd_list->get_native());
  if (found == g_cbs.end()) return nullptr;
  return &g_subpasses[{found->second.pass, found->second.subpass}];
}

void OnBindPipeline(reshade::api::command_list* cmd_list, reshade::api::pipeline_stage stages,
                    reshade::api::pipeline pipeline) {
  if (g_active_cbs.load(std::memory_order_relaxed) == 0u) return;
  if (static_cast<std::uint32_t>(stages & reshade::api::pipeline_stage::all_graphics) == 0u) return;
  const std::lock_guard lock(g_mutex);
  auto* st = CurrentStats(cmd_list);
  if (st == nullptr) return;
  ++st->binds;
  st->bound.insert(pipeline.handle);
}

void CountDraw(reshade::api::command_list* cmd_list, std::uint64_t draws) {
  if (g_active_cbs.load(std::memory_order_relaxed) == 0u) return;
  const std::lock_guard lock(g_mutex);
  auto* st = CurrentStats(cmd_list);
  if (st != nullptr) st->draws += draws;
}

bool OnDraw(reshade::api::command_list* cmd_list, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t) {
  CountDraw(cmd_list, 1u);
  return false;
}

bool OnDrawIndexed(reshade::api::command_list* cmd_list, std::uint32_t, std::uint32_t, std::uint32_t, std::int32_t,
                   std::uint32_t) {
  CountDraw(cmd_list, 1u);
  return false;
}

bool OnDrawIndirect(reshade::api::command_list* cmd_list, reshade::api::indirect_command type,
                    reshade::api::resource, std::uint64_t, std::uint32_t draw_count, std::uint32_t) {
  if (type == reshade::api::indirect_command::dispatch) return false;
  CountDraw(cmd_list, draw_count);
  return false;
}

void Summary() {
  if constexpr (!renodx::games::detroitbecomehuman::kTestLogs) return;  // the 10-s summary: test build only (Dec 3)
  const std::lock_guard lock(g_mutex);
  const std::uint64_t now = NowMs();
  if (g_last_summary_ms == 0u) g_last_summary_ms = now;
  if (now - g_last_summary_ms < kSummaryMs) return;
  const double seconds = static_cast<double>(now - g_last_summary_ms) / 1000.0;
  const double frames = static_cast<double>(std::max<std::uint64_t>(g_window_frames, 1u));
  g_last_summary_ms = now;
  const auto kind_count = [](const std::array<std::uint32_t, kKinds>& k, spv::Kind kind) {
    return k[static_cast<std::size_t>(kind)];
  };
  if (OutputEnabled()) {
    const auto& o = g_output;
    Log(std::format("albedo output: passes extended {} (failed {}), framebuffers extended {} (imageless {}), our images "
                    "{}; pixel shaders patched: albedo {}, no diffuse {}, skin {} (not patched {}, module failed {}); "
                    "pipelines: patched {}, masked {}, patched shader refused -> masked {}, game's own {}, failed {}; "
                    "this window: non-skin G-buffer begins {:.2f}/frame, albedo reads by the GI composite {:.2f}/frame; "
                    "game albedo in use: {}",
                    o.passes_extended, o.passes_failed, o.framebuffers_extended, o.framebuffers_imageless, o.images,
                    o.modules_found, o.modules_no_diffuse, o.modules_skin, o.modules_unpatched, o.modules_failed,
                    o.pipelines_patched, o.pipelines_masked, o.pipelines_fallback_masked, o.pipelines_fallback_original,
                    o.pipelines_failed, static_cast<double>(o.begins) / frames,
                    static_cast<double>(g_albedo_reads.exchange(0u, std::memory_order_relaxed)) / frames,
                    UseGameAlbedo() ? "yes" : "no (estimate)"));
    g_output.begins = 0u;
  }
  if (!Enabled()) {
    g_window_frames = 0u;
    return;
  }
  std::uint32_t gbuffer_passes = 0u;
  for (const auto& [handle, p] : g_passes) gbuffer_passes += p.gbuffer ? 1u : 0u;
  Log(std::format("summary ({:.0f} s, {} frames, {} in all): render passes made {} ({} v2), live with 4+ colour targets "
                  "{} (G-buffer {}); framebuffers for them {}; pixel shader modules seen {} (albedo found {}, vector "
                  "factor {}, no Fresnel {}, no GI {}, GI without the multiply {}, not vec3 {})",
                  seconds, g_window_frames, g_frames, g_pass_total, g_pass_v2, g_passes.size(), gbuffer_passes,
                  g_framebuffer_total, g_modules.size(), kind_count(g_module_kinds, spv::Kind::kFoundScalar),
                  kind_count(g_module_kinds, spv::Kind::kFoundVector), kind_count(g_module_kinds, spv::Kind::kFoundPlain),
                  kind_count(g_module_kinds, spv::Kind::kNoGi), kind_count(g_module_kinds, spv::Kind::kNoChain),
                  kind_count(g_module_kinds, spv::Kind::kBadType)));
  // Dec 7 2026 (review leftover "pipeline list never shrinks"): sizes of the lists, to see whether they level off.
  Log(std::format("tracked lists: pipelines {}, framebuffers {}, command buffers in a pass {}, extended passes {}, "
                  "patched modules {}, framebuffer images {}",
                  g_pipes.size(), g_framebuffers.size(), g_cbs.size(), g_extended.size(), g_patched_modules.size(),
                  g_framebuffer_images.size()));
  for (auto& [key, st] : g_subpasses) {
    if (st.pipelines == 0u && st.begins == 0u) continue;
    std::string blend_text;
    for (const auto& [n, c] : st.blend_counts) blend_text += std::format("{}{}x{}", blend_text.empty() ? "" : " ", c, n);
    std::string ext_text;
    for (const auto t : st.extension_types) ext_text += std::format("{}{}", ext_text.empty() ? "" : " ", t);
    std::string dyn_text;
    for (const auto d : st.dynamic_states) dyn_text += std::format("{}{}", dyn_text.empty() ? "" : " ", d);
    std::uint32_t bound_found = 0u, bound_no_gi = 0u, bound_other = 0u, bound_foreign = 0u;
    for (const auto handle : st.bound) {
      const auto p = g_pipes.find(handle);
      if (p == g_pipes.end() || p->second.pass != key.first || p->second.subpass != key.second) {
        ++bound_foreign;
      } else if (p->second.kind != kUnknownKind && spv::IsFound(static_cast<spv::Kind>(p->second.kind))) {
        ++bound_found;
      } else if (p->second.kind == static_cast<std::size_t>(spv::Kind::kNoGi)) {
        ++bound_no_gi;
      } else {
        ++bound_other;
      }
    }
    const std::uint32_t found = kind_count(st.kinds, spv::Kind::kFoundScalar)
                                + kind_count(st.kinds, spv::Kind::kFoundVector)
                                + kind_count(st.kinds, spv::Kind::kFoundPlain);
    Log(std::format("pass #{} subpass {} ({} colour targets{}): pipelines made {} (albedo found {}, no GI {}, GI without "
                    "the multiply {}, shader not seen {}, other {}; blend targets {}; with a cache {}; derivatives {}; "
                    "flags 0x{:X}; extension structures {} [{}]; shader in the create info {}; dynamic states [{}]; made "
                    "{:.1f}-{:.1f} s after the device); this window: begins {:.2f}/frame (secondary contents {}), "
                    "next-subpass steps {}, draws {:.0f}/frame, binds {:.0f}/frame, pipelines bound {} (made for it: "
                    "albedo found {}, no GI {}, other {}; not made for this subpass {})",
                    key.first, key.second, st.colours, st.gbuffer ? ", G-buffer" : "", st.pipelines, found,
                    kind_count(st.kinds, spv::Kind::kNoGi), kind_count(st.kinds, spv::Kind::kNoChain),
                    st.kinds[kUnknownKind],
                    st.pipelines - found - kind_count(st.kinds, spv::Kind::kNoGi)
                        - kind_count(st.kinds, spv::Kind::kNoChain) - st.kinds[kUnknownKind],
                    blend_text, st.with_cache, st.derivatives, st.flags_or, st.with_extensions, ext_text,
                    st.module_in_chain, dyn_text, static_cast<double>(st.first_ms) / 1000.0,
                    static_cast<double>(st.last_ms) / 1000.0, static_cast<double>(st.begins) / frames, st.secondary,
                    st.steps, static_cast<double>(st.draws) / frames, static_cast<double>(st.binds) / frames,
                    st.bound.size(), bound_found, bound_no_gi, bound_other, bound_foreign));
    st.begins = st.secondary = st.steps = st.draws = st.binds = 0u;
    st.bound.clear();
  }
  if (!g_unfound.empty()) {
    std::string text;
    for (const auto h : g_unfound) text += std::format("{}0x{:08X}", text.empty() ? "" : " ", h);
    Log(std::format("G-buffer pixel shaders with a GI term but no albedo found (first {}): {}", g_unfound.size(), text));
  }
  g_window_frames = 0u;
}

void OnPresent(reshade::api::command_queue*, reshade::api::swapchain*, const reshade::api::rect*,
               const reshade::api::rect*, std::uint32_t, const reshade::api::rect*) {
  {
    const std::lock_guard lock(g_mutex);
    ++g_frames;
    ++g_window_frames;
  }
  try {
    Summary();
  } catch (...) {
  }
}

}  // namespace

bool Enabled() {
#if defined(DETROIT_RT_POC) && defined(DETROIT_TEST_TOOLS)  // test build only (Dec 3 2026)
  static const bool on = [] {
    float value = 0.f;
    (void)reshade::get_config_value(nullptr, "renodx-preset1", "RtPocAlbedoProbe", value);
    return value >= 0.5f;
  }();
  return on;
#else
  return false;  // the log-only probe is test-build only (release: Material Colors alone)
#endif
}

bool OutputEnabled() {
  // Material Colors. Since the Dec 5 2026 menu cleanup it has no switch (the author: part of the intended look): it is on
  // whenever a feature that uses it is on at start (Global Illumination, Contact Shadows, Coloured Bounce; in RT
  // builds also ray tracing with RT GI). SSGIGameAlbedo and RtPocAlbedo are no longer read. Read once: the hooks are
  // chosen when the device is made (restart to apply; the menu says so).
  static const bool on = [] {
    const auto read = [](const char* key) {
      float value = 0.f;
      (void)reshade::get_config_value(nullptr, "renodx-preset1", key, value);
      return value >= 0.5f;
    };
    bool wanted = read("SSGIEnabled") || read("ContactShadows") || read("AOColorBounce");
#ifdef DETROIT_RT_POC
    wanted = wanted || (read("RayTracing") && read("RtPocGi"));
#endif
    return wanted;
  }();
  return on;
}

namespace {
std::atomic<int> g_use_live = -1;
}  // namespace

bool UseGameAlbedo() {
  if (!OutputEnabled()) return false;
  const int live = g_use_live.load(std::memory_order_relaxed);
  if (live >= 0) return live != 0;
#ifdef DETROIT_RT_POC
  // The research key counts in research builds only (Dec 2 2026 review: a release uses the game's albedo whenever
  // Material Colors is on).
  static const bool configured = [] {
    float value = 1.f;
    (void)reshade::get_config_value(nullptr, "renodx-preset1", "RtPocAlbedoUse", value);
    return value >= 0.5f;
  }();
  return configured;
#else
  return true;
#endif
}

void SetUseGameAlbedoLive(int value) { g_use_live.store(value < 0 ? -1 : (value != 0 ? 1 : 0)); }

bool LatestAlbedo(FrameAlbedo* out) {
  if (out == nullptr || !OutputEnabled()) return false;
  const std::uint64_t index = g_albedo_current.load(std::memory_order_acquire);
  if (index == ~0ull) return false;
  const std::lock_guard lock(g_mutex);
  if (index >= g_images.size()) return false;
  out->image = g_images[index].image;
  out->view = g_images[index].view;
  out->lighting_image = g_images[index].lighting_image;
  out->lighting_view = g_images[index].lighting_view;
  out->info_image = g_images[index].info_image;
  out->info_view = g_images[index].info_view;
  out->width = g_images[index].width;
  out->height = g_images[index].height;
  out->serial = g_albedo_serial.load(std::memory_order_acquire);
  return true;
}

void NoteAlbedoRead() { g_albedo_reads.fetch_add(1u, std::memory_order_relaxed); }

void OnDeviceCreated(VkInstance instance, VkPhysicalDevice physical_device,
                     PFN_vkGetInstanceProcAddr get_instance_proc_addr, VkDevice device,
                     PFN_vkGetDeviceProcAddr get_device_proc_addr) {
  // (Shadows Before Glass uses these hooks too, also without the albedo output.)
  if (!(Active() || glass_copy::Wanted()) || device == VK_NULL_HANDLE || get_device_proc_addr == nullptr) return;
  if (get_instance_proc_addr != nullptr && physical_device != VK_NULL_HANDLE) {
    const auto memory = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(
        get_instance_proc_addr(instance, "vkGetPhysicalDeviceMemoryProperties"));
    if (memory != nullptr) memory(physical_device, &g_memory_properties);
  }
  const auto load = [&](const char* name) { return get_device_proc_addr(device, name); };
#define ALBEDO_PROBE_LOAD(member, type, name) g_next.member = reinterpret_cast<type>(load(name))
  ALBEDO_PROBE_LOAD(create_shader_module, PFN_vkCreateShaderModule, "vkCreateShaderModule");
  ALBEDO_PROBE_LOAD(destroy_shader_module, PFN_vkDestroyShaderModule, "vkDestroyShaderModule");
  ALBEDO_PROBE_LOAD(create_render_pass, PFN_vkCreateRenderPass, "vkCreateRenderPass");
  ALBEDO_PROBE_LOAD(create_render_pass2, PFN_vkCreateRenderPass2, "vkCreateRenderPass2");
  ALBEDO_PROBE_LOAD(create_render_pass2_khr, PFN_vkCreateRenderPass2, "vkCreateRenderPass2KHR");
  ALBEDO_PROBE_LOAD(destroy_render_pass, PFN_vkDestroyRenderPass, "vkDestroyRenderPass");
  ALBEDO_PROBE_LOAD(create_framebuffer, PFN_vkCreateFramebuffer, "vkCreateFramebuffer");
  ALBEDO_PROBE_LOAD(create_graphics_pipelines, PFN_vkCreateGraphicsPipelines, "vkCreateGraphicsPipelines");
  ALBEDO_PROBE_LOAD(cmd_begin, PFN_vkCmdBeginRenderPass, "vkCmdBeginRenderPass");
  ALBEDO_PROBE_LOAD(cmd_begin2, PFN_vkCmdBeginRenderPass2, "vkCmdBeginRenderPass2");
  ALBEDO_PROBE_LOAD(cmd_begin2_khr, PFN_vkCmdBeginRenderPass2, "vkCmdBeginRenderPass2KHR");
  ALBEDO_PROBE_LOAD(cmd_next, PFN_vkCmdNextSubpass, "vkCmdNextSubpass");
  ALBEDO_PROBE_LOAD(cmd_next2, PFN_vkCmdNextSubpass2, "vkCmdNextSubpass2");
  ALBEDO_PROBE_LOAD(cmd_next2_khr, PFN_vkCmdNextSubpass2, "vkCmdNextSubpass2KHR");
  ALBEDO_PROBE_LOAD(cmd_end, PFN_vkCmdEndRenderPass, "vkCmdEndRenderPass");
  ALBEDO_PROBE_LOAD(cmd_end2, PFN_vkCmdEndRenderPass2, "vkCmdEndRenderPass2");
  ALBEDO_PROBE_LOAD(cmd_end2_khr, PFN_vkCmdEndRenderPass2, "vkCmdEndRenderPass2KHR");
  ALBEDO_PROBE_LOAD(create_image, PFN_vkCreateImage, "vkCreateImage");
  ALBEDO_PROBE_LOAD(image_requirements, PFN_vkGetImageMemoryRequirements, "vkGetImageMemoryRequirements");
  ALBEDO_PROBE_LOAD(allocate_memory, PFN_vkAllocateMemory, "vkAllocateMemory");
  ALBEDO_PROBE_LOAD(bind_image_memory, PFN_vkBindImageMemory, "vkBindImageMemory");
  ALBEDO_PROBE_LOAD(create_image_view, PFN_vkCreateImageView, "vkCreateImageView");
  ALBEDO_PROBE_LOAD(destroy_image, PFN_vkDestroyImage, "vkDestroyImage");
  ALBEDO_PROBE_LOAD(free_memory, PFN_vkFreeMemory, "vkFreeMemory");
  ALBEDO_PROBE_LOAD(destroy_image_view, PFN_vkDestroyImageView, "vkDestroyImageView");
  ALBEDO_PROBE_LOAD(destroy_framebuffer, PFN_vkDestroyFramebuffer, "vkDestroyFramebuffer");
#undef ALBEDO_PROBE_LOAD
  g_start_ms = NowMs();
  const bool ready = g_next.create_shader_module != nullptr && g_next.destroy_shader_module != nullptr
                     && g_next.create_render_pass != nullptr && g_next.destroy_render_pass != nullptr
                     && g_next.create_framebuffer != nullptr && g_next.create_graphics_pipelines != nullptr
                     && g_next.cmd_begin != nullptr && g_next.cmd_next != nullptr && g_next.cmd_end != nullptr
                     && (!OutputEnabled() || (g_next.create_image != nullptr && g_next.image_requirements != nullptr
                                              && g_next.allocate_memory != nullptr
                                              && g_next.bind_image_memory != nullptr
                                              && g_next.create_image_view != nullptr
                                              && g_memory_properties.memoryTypeCount != 0u));
  g_ready.store(ready, std::memory_order_release);
  // Shadows Before Glass: its own next functions (it needs ours above: the render pass, framebuffer and begin hooks).
  if (ready && glass_copy::Wanted() && g_next.create_image_view != nullptr && g_next.destroy_image_view != nullptr
      && g_next.destroy_framebuffer != nullptr) {
    glass_copy::OnDeviceCreated(device, get_device_proc_addr, g_memory_properties);
  }
  Log(std::format("device hooks {} (probe log {}, albedo output {}, Shadows Before Glass {})",
                  ready ? "ready" : "NOT ready (a function was missing): off", Enabled() ? "on" : "off",
                  OutputEnabled() ? "on" : "off", glass_copy::Ready() ? "on" : "off"));
}

PFN_vkVoidFunction FindDeviceFunction(const char* name) {
  if (name == nullptr || !g_ready.load(std::memory_order_acquire)) return nullptr;
  struct Entry {
    const char* name;
    PFN_vkVoidFunction hook;
    bool available;
  };
  // The albedo output's own hooks only while it (or the probe log) is on; Shadows Before Glass needs the render pass,
  // framebuffer and begin hooks, and its image view / framebuffer destroy hooks.
  const bool albedo = Active();
  const bool glass = glass_copy::Ready();
  const Entry entries[] = {
      {"vkCreateShaderModule", reinterpret_cast<PFN_vkVoidFunction>(&HookCreateShaderModule), albedo},
      {"vkDestroyShaderModule", reinterpret_cast<PFN_vkVoidFunction>(&HookDestroyShaderModule), albedo},
      {"vkCreateGraphicsPipelines", reinterpret_cast<PFN_vkVoidFunction>(&HookCreateGraphicsPipelines), albedo},
      {"vkCreateImageView", reinterpret_cast<PFN_vkVoidFunction>(&HookCreateImageView), glass},
      {"vkCreateImage", reinterpret_cast<PFN_vkVoidFunction>(&HookCreateImage), glass && g_next.create_image != nullptr},
      {"vkDestroyImageView", reinterpret_cast<PFN_vkVoidFunction>(&HookDestroyImageView),
       glass && g_next.destroy_image_view != nullptr},
      {"vkDestroyFramebuffer", reinterpret_cast<PFN_vkVoidFunction>(&HookDestroyFramebuffer),
       (glass || albedo) && g_next.destroy_framebuffer != nullptr},
      {"vkCreateRenderPass", reinterpret_cast<PFN_vkVoidFunction>(&HookCreateRenderPass), true},
      {"vkCreateRenderPass2", reinterpret_cast<PFN_vkVoidFunction>(&HookCreateRenderPass2),
       g_next.create_render_pass2 != nullptr},
      {"vkCreateRenderPass2KHR", reinterpret_cast<PFN_vkVoidFunction>(&HookCreateRenderPass2Khr),
       g_next.create_render_pass2_khr != nullptr},
      {"vkDestroyRenderPass", reinterpret_cast<PFN_vkVoidFunction>(&HookDestroyRenderPass), true},
      {"vkCreateFramebuffer", reinterpret_cast<PFN_vkVoidFunction>(&HookCreateFramebuffer), true},
      {"vkCmdBeginRenderPass", reinterpret_cast<PFN_vkVoidFunction>(&HookCmdBeginRenderPass), true},
      {"vkCmdBeginRenderPass2", reinterpret_cast<PFN_vkVoidFunction>(&HookCmdBeginRenderPass2),
       g_next.cmd_begin2 != nullptr},
      {"vkCmdBeginRenderPass2KHR", reinterpret_cast<PFN_vkVoidFunction>(&HookCmdBeginRenderPass2Khr),
       g_next.cmd_begin2_khr != nullptr},
      {"vkCmdNextSubpass", reinterpret_cast<PFN_vkVoidFunction>(&HookCmdNextSubpass), true},
      {"vkCmdNextSubpass2", reinterpret_cast<PFN_vkVoidFunction>(&HookCmdNextSubpass2), g_next.cmd_next2 != nullptr},
      {"vkCmdNextSubpass2KHR", reinterpret_cast<PFN_vkVoidFunction>(&HookCmdNextSubpass2Khr),
       g_next.cmd_next2_khr != nullptr},
      {"vkCmdEndRenderPass", reinterpret_cast<PFN_vkVoidFunction>(&HookCmdEndRenderPass), true},
      {"vkCmdEndRenderPass2", reinterpret_cast<PFN_vkVoidFunction>(&HookCmdEndRenderPass2), g_next.cmd_end2 != nullptr},
      {"vkCmdEndRenderPass2KHR", reinterpret_cast<PFN_vkVoidFunction>(&HookCmdEndRenderPass2Khr),
       g_next.cmd_end2_khr != nullptr},
  };
  for (const auto& e : entries) {
    if (e.available && std::strcmp(name, e.name) == 0) return e.hook;
  }
  return nullptr;
}

void Use() {
  if (!Active()) return;
  if (Enabled()) {
    reshade::register_event<reshade::addon_event::begin_render_pass>(OnBeginRenderPass);
    reshade::register_event<reshade::addon_event::bind_pipeline>(OnBindPipeline);
    reshade::register_event<reshade::addon_event::draw>(OnDraw);
    reshade::register_event<reshade::addon_event::draw_indexed>(OnDrawIndexed);
    reshade::register_event<reshade::addon_event::draw_or_dispatch_indirect>(OnDrawIndirect);
  }
  reshade::register_event<reshade::addon_event::present>(OnPresent);
  if (Enabled()) {
    Log("on (RtPocAlbedoProbe=1, log only): render passes with 4+ colour targets, their framebuffers and pipelines, "
        "the albedo finder on every pixel shader; a summary every 10 s");
  }
  if (OutputEnabled()) {
    Log("albedo output on (Material Colors / SSGIGameAlbedo=1 or RtPocAlbedo=1): the game's material passes also "
        "write their albedo into our image; the GI composite uses it while RtPocAlbedoUse=1 (the default)");
  }
}

}  // namespace renodx::games::detroitbecomehuman::dlss::albedo_probe
