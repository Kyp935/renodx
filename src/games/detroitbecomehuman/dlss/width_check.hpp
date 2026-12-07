/*
 * SPDX-License-Identifier: MIT
 *
 * Width check (TEST BUILD ONLY, Dec 3 2026: GPU crash hunt). Log only: changes nothing the game draws.
 *
 * the author's GPU crash (NVIDIA "Graphics Exception: WIDTH CT Violation", then device lost) happens when the game
 * switches between the main menu and a chapter, and only with Ultrawide on (AspectRatioMode=1): the plain game,
 * and DGI at Vanilla 16:9, went through the same switches without it. The game sizes its render targets from the
 * aspect ratio DGI changes (1707x960 at 16:9, 2294x960 at 43:18), so the guess is a pass whose frame buffer or
 * drawing area is wider than one of the images it writes. Vulkan forbids a frame buffer larger than its images
 * (VkFramebufferCreateInfo) and a render area outside the frame buffer (VkRenderPassBeginInfo).
 *
 * This header wraps the game's calls in DGI's Vulkan layer (game -> our layer -> ReShade) and logs:
 *  - a frame buffer made wider or taller than one of its images (with every image's size, mip, format, usage and
 *    when it was made);
 *  - a render pass begun with a render area outside its frame buffer, or on a frame buffer flagged above;
 *  - viewports / scissors set inside a render pass (primary command buffers) that reach more than 2 pixels past
 *    the smallest image of the pass (the game's main pass is 1 pixel wider than its images in every build).
 * Log lines start with "Detroit width check:". Never in a release (DETROIT_TEST_TOOLS only).
 */

#pragma once

#ifdef DETROIT_TEST_TOOLS

#include <vulkan/vulkan.h>

#include <include/reshade.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <format>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace renodx::games::detroitbecomehuman::dlss::width_check {

template <typename T>
inline std::uint64_t Key(T handle) {
  return static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(handle));
}

inline std::uint64_t NowMs() {
  return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
                                        std::chrono::steady_clock::now().time_since_epoch())
                                        .count());
}

inline void Log(const std::string& text) {
  reshade::log::message(reshade::log::level::warning, ("Detroit width check: " + text).c_str());
}

// The game's call sites (exe-relative addresses) on this thread's stack, nearest first; frames in other modules are
// shown as "." (our layer, ReShade, the driver). For comparing where a good and a bad image are made.
inline std::string GameStack() {
  void* frames[32] = {};
  const USHORT count = RtlCaptureStackBackTrace(1u, 32u, frames, nullptr);
  const auto game = reinterpret_cast<std::uintptr_t>(GetModuleHandleW(nullptr));
  std::string out = " | stack:";
  std::uint32_t shown = 0u;
  for (USHORT i = 0u; i < count && shown < 14u; ++i) {
    HMODULE module = nullptr;
    if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                           static_cast<LPCWSTR>(frames[i]), &module)
        && reinterpret_cast<std::uintptr_t>(module) == game) {
      out += std::format(" exe+0x{:X}", reinterpret_cast<std::uintptr_t>(frames[i]) - game);
      ++shown;
    } else if (shown == 0u) {
      out += " .";
    }
  }
  return out;
}

struct Image {
  std::uint32_t width = 0u;
  std::uint32_t height = 0u;
  std::uint32_t mips = 0u;
  VkFormat format = VK_FORMAT_UNDEFINED;
  VkImageUsageFlags usage = 0u;
  VkImageCreateFlags flags = 0u;
  std::uint32_t depth = 1u;
  std::uint64_t made_ms = 0u;
  std::uint64_t destroyed_ms = 0u;  // 0 = alive
  // The image the driver had at this handle before (handles are reused after vkDestroyImage).
  std::uint32_t prev_width = 0u;
  std::uint32_t prev_height = 0u;
  VkFormat prev_format = VK_FORMAT_UNDEFINED;
  VkImageUsageFlags prev_usage = 0u;
  std::uint64_t prev_made_ms = 0u;
  std::uint64_t prev_destroyed_ms = 0u;
  // Memory (vkGetImageMemoryRequirements* / vkBindImageMemory*), for seeing which images share memory.
  std::uint64_t size = 0u;
  std::uint64_t memory = 0u;
  std::uint64_t offset = 0u;
  bool bound = false;
  std::uint32_t views = 0u;  // views the game made of it
};

// Images worth a line: 3D grids (not the many small probe volumes), aliased images, and screen-size images.
inline bool Watched(const Image& im) {
  return (im.depth > 1u && im.width >= 128u) || (im.flags & VK_IMAGE_CREATE_ALIAS_BIT) != 0u || im.width >= 3000u;
}

struct View {
  std::uint64_t image = 0u;
  std::uint32_t mip = 0u;
  VkFormat format = VK_FORMAT_UNDEFINED;
  VkImageViewType type = VK_IMAGE_VIEW_TYPE_2D;
  std::uint32_t layer = 0u;
  std::uint64_t made_ms = 0u;
  std::uint64_t destroyed_ms = 0u;
  // The image as it was when the view was made.
  std::uint32_t image_width = 0u;
  std::uint32_t image_height = 0u;
  std::uint64_t image_made_ms = 0u;
  bool image_known = false;
  // The view the driver had at this handle before (view handles are reused after vkDestroyImageView).
  std::uint64_t prev_image = 0u;
  std::uint32_t prev_image_width = 0u;
  std::uint32_t prev_image_height = 0u;
  std::uint64_t prev_made_ms = 0u;
  std::uint64_t prev_destroyed_ms = 0u;
};

struct Framebuffer {
  std::uint32_t width = 0u;
  std::uint32_t height = 0u;
  std::uint32_t min_width = 0u;   // smallest known image (0 = none known)
  std::uint32_t min_height = 0u;
  bool bad = false;
  std::uint64_t made_ms = 0u;
  std::uint64_t pass = 0u;
  std::uint32_t attachments = 0u;
};

struct Next {
  PFN_vkCreateImage create_image = nullptr;
  PFN_vkDestroyImage destroy_image = nullptr;
  PFN_vkGetImageMemoryRequirements requirements = nullptr;
  PFN_vkGetImageMemoryRequirements2 requirements2 = nullptr;
  PFN_vkGetImageMemoryRequirements2 requirements2_khr = nullptr;
  PFN_vkAllocateMemory allocate = nullptr;
  PFN_vkFreeMemory free_memory = nullptr;
  PFN_vkBindImageMemory bind = nullptr;
  PFN_vkBindImageMemory2 bind2 = nullptr;
  PFN_vkBindImageMemory2 bind2_khr = nullptr;
  PFN_vkCreateImageView create_image_view = nullptr;
  PFN_vkDestroyImageView destroy_image_view = nullptr;
  PFN_vkCreateFramebuffer create_framebuffer = nullptr;
  PFN_vkCmdBeginRenderPass begin = nullptr;
  PFN_vkCmdBeginRenderPass2 begin2 = nullptr;
  PFN_vkCmdBeginRenderPass2 begin2_khr = nullptr;
  PFN_vkCmdEndRenderPass end = nullptr;
  PFN_vkCmdEndRenderPass2 end2 = nullptr;
  PFN_vkCmdEndRenderPass2 end2_khr = nullptr;
  PFN_vkCmdSetViewport set_viewport = nullptr;
  PFN_vkCmdSetScissor set_scissor = nullptr;
};

inline Next g_next;
inline std::mutex g_mutex;
inline std::unordered_map<std::uint64_t, Image> g_images;
inline std::unordered_map<std::uint64_t, View> g_views;
inline std::unordered_map<std::uint64_t, Framebuffer> g_framebuffers;
inline std::unordered_set<std::uint64_t> g_seen_viewports;  // distinct (image size, reach) pairs logged
inline const std::uint64_t g_start_ms = NowMs();
inline std::atomic<std::uint32_t> g_framebuffer_lines{0u};
inline std::atomic<std::uint32_t> g_begin_lines{0u};
inline std::atomic<std::uint64_t> g_bad_begins{0u};
inline std::atomic<std::uint32_t> g_viewport_lines{0u};
inline std::atomic<bool> g_announced{false};

inline std::atomic<std::uint32_t> g_all_lines{0u};
inline std::atomic<std::uint32_t> g_image_lines{0u};
inline std::atomic<std::uint32_t> g_memory_lines{0u};
constexpr std::uint32_t kAllLines = 150u;
constexpr std::uint32_t kImageLines = 400u;
constexpr std::uint32_t kMemoryLines = 600u;  // destroys and memory binds of watched images
constexpr std::uint32_t kFramebufferLines = 60u;
constexpr std::uint32_t kBeginLines = 40u;
constexpr std::uint32_t kViewportLines = 40u;

// The render pass being recorded on this thread (primary command buffers; secondaries inherit it elsewhere).
struct Current {
  VkCommandBuffer command_buffer = VK_NULL_HANDLE;
  std::uint64_t framebuffer = 0u;
  std::uint32_t width = 0u;
  std::uint32_t height = 0u;
  std::uint32_t min_width = 0u;
  std::uint32_t min_height = 0u;
};
inline thread_local Current t_current;

inline double Seconds(std::uint64_t ms) { return static_cast<double>(ms - g_start_ms) / 1000.0; }

inline VKAPI_ATTR VkResult VKAPI_CALL HookCreateImage(VkDevice device, const VkImageCreateInfo* info,
                                                      const VkAllocationCallbacks* allocator, VkImage* image) {
  const VkResult result = g_next.create_image(device, info, allocator, image);
  if (result != VK_SUCCESS && info != nullptr) {
    Log(std::format("vkCreateImage FAILED ({}) for {}x{}x{} format {} usage 0x{:X} flags 0x{:X}",
                    static_cast<int>(result), info->extent.width, info->extent.height, info->extent.depth,
                    static_cast<int>(info->format), info->usage, info->flags));
  }
  if (result == VK_SUCCESS && info != nullptr && image != nullptr && *image != VK_NULL_HANDLE) {
    try {
      const std::lock_guard lock(g_mutex);
      Image next;
      next.width = info->extent.width;
      next.height = info->extent.height;
      next.mips = info->mipLevels;
      next.format = info->format;
      next.usage = info->usage;
      next.flags = info->flags;
      next.depth = info->extent.depth;
      next.made_ms = NowMs();
      if (const auto old = g_images.find(Key(*image)); old != g_images.end()) {
        next.prev_width = old->second.width;
        next.prev_height = old->second.height;
        next.prev_format = old->second.format;
        next.prev_usage = old->second.usage;
        next.prev_made_ms = old->second.made_ms;
        next.prev_destroyed_ms = old->second.destroyed_ms;
      }
      g_images[Key(*image)] = next;
    } catch (...) {
    }
    // The volumetric fog grid (3D) and 2D aliases (the bad image is a 2D alias of it), and screen-size images (the
    // UI's own target), for comparing 16:9 with ultrawide. Not the many small 3D probe volumes.
    Image shape;
    shape.width = info->extent.width;
    shape.depth = info->extent.depth;
    shape.flags = info->flags;
    if (Watched(shape) && g_image_lines.fetch_add(1u) < kImageLines) {
      // Where the game makes it: the fog grid's 2D alias (tall), the RGBA16F fog grid, and screen-size images.
      const bool with_stack = ((info->flags & VK_IMAGE_CREATE_ALIAS_BIT) != 0u && info->extent.height >= 4000u)
                              || (info->extent.depth > 1u && info->format == VK_FORMAT_R16G16B16A16_SFLOAT)
                              || info->extent.width >= 3000u;
      Log(std::format("(all) image 0x{:X} {}x{}x{} {} mips {} layers, format {}, usage 0x{:X}, flags 0x{:X}, type {}{}",
                      Key(*image), info->extent.width, info->extent.height, info->extent.depth, info->mipLevels,
                      info->arrayLayers, static_cast<int>(info->format), info->usage, info->flags,
                      static_cast<int>(info->imageType), with_stack ? GameStack() : std::string()));
    }
  }
  return result;
}

inline std::string Describe(std::uint64_t handle, const Image& im) {
  return std::format("image 0x{:X} {}x{}x{} format {} usage 0x{:X} flags 0x{:X} (made {:.1f} s)", handle, im.width,
                     im.height, im.depth, static_cast<int>(im.format), im.usage, im.flags, Seconds(im.made_ms));
}

inline VKAPI_ATTR void VKAPI_CALL HookDestroyImage(VkDevice device, VkImage image,
                                                   const VkAllocationCallbacks* allocator) {
  if (image != VK_NULL_HANDLE) {
    try {
      std::string line;
      {
        const std::lock_guard lock(g_mutex);
        if (const auto found = g_images.find(Key(image)); found != g_images.end()) {
          found->second.destroyed_ms = NowMs();
          if (Watched(found->second)) line = "(all) destroyed " + Describe(Key(image), found->second);
        }
      }
      if (!line.empty() && g_memory_lines.fetch_add(1u) < kMemoryLines) Log(line);
    } catch (...) {
    }
  }
  g_next.destroy_image(device, image, allocator);
}

inline void NoteSize(VkImage image, VkDeviceSize size) {
  try {
    const std::lock_guard lock(g_mutex);
    if (const auto found = g_images.find(Key(image)); found != g_images.end()) found->second.size = size;
  } catch (...) {
  }
}

inline VKAPI_ATTR void VKAPI_CALL HookGetImageMemoryRequirements(VkDevice device, VkImage image,
                                                                 VkMemoryRequirements* requirements) {
  g_next.requirements(device, image, requirements);
  if (requirements != nullptr) NoteSize(image, requirements->size);
}

inline VKAPI_ATTR void VKAPI_CALL HookGetImageMemoryRequirements2(VkDevice device,
                                                                  const VkImageMemoryRequirementsInfo2* info,
                                                                  VkMemoryRequirements2* requirements) {
  g_next.requirements2(device, info, requirements);
  if (info != nullptr && requirements != nullptr) NoteSize(info->image, requirements->memoryRequirements.size);
}

inline VKAPI_ATTR void VKAPI_CALL HookGetImageMemoryRequirements2Khr(VkDevice device,
                                                                     const VkImageMemoryRequirementsInfo2* info,
                                                                     VkMemoryRequirements2* requirements) {
  g_next.requirements2_khr(device, info, requirements);
  if (info != nullptr && requirements != nullptr) NoteSize(info->image, requirements->memoryRequirements.size);
}

// One line per watched image bound to memory: where it went and which live images share that memory range.
inline void NoteBind(VkImage image, VkDeviceMemory memory, VkDeviceSize offset) {
  try {
    std::string line;
    {
      const std::lock_guard lock(g_mutex);
      const auto found = g_images.find(Key(image));
      if (found == g_images.end()) return;
      auto& im = found->second;
      im.memory = Key(memory);
      im.offset = offset;
      im.bound = true;
      if (!Watched(im)) return;
      line = std::format("(all) bound {} to memory 0x{:X} at 0x{:X}..0x{:X} ({:.1f} MB)", Describe(Key(image), im),
                         im.memory, offset, offset + im.size, static_cast<double>(im.size) / 1048576.0);
      std::uint32_t shared = 0u;
      for (const auto& [handle, other] : g_images) {
        if (handle == Key(image) || !other.bound || other.destroyed_ms != 0u || other.memory != im.memory) continue;
        const std::uint64_t other_end = other.offset + std::max<std::uint64_t>(other.size, 1u);
        const std::uint64_t end = offset + std::max<std::uint64_t>(im.size, 1u);
        if (other.offset >= end || other_end <= offset) continue;
        if (++shared > 12u) {
          line += "; ...";
          break;
        }
        line += std::format("; overlaps live {} at 0x{:X}", Describe(handle, other), other.offset);
      }
    }
    if (g_memory_lines.fetch_add(1u) < kMemoryLines) Log(line);
  } catch (...) {
  }
}

inline VKAPI_ATTR VkResult VKAPI_CALL HookBindImageMemory(VkDevice device, VkImage image, VkDeviceMemory memory,
                                                          VkDeviceSize offset) {
  const VkResult result = g_next.bind(device, image, memory, offset);
  if (result == VK_SUCCESS) NoteBind(image, memory, offset);
  if (result != VK_SUCCESS) Log(std::format("vkBindImageMemory FAILED ({})", static_cast<int>(result)));
  return result;
}

// The game's memory allocations: every failure, and a running total of what the game holds (logged every 256 MB).
inline std::atomic<std::int64_t> g_allocated{0};
inline std::atomic<std::int64_t> g_allocated_logged{0};
inline std::unordered_map<std::uint64_t, std::uint64_t> g_allocations;  // memory -> size (under g_mutex)

inline VKAPI_ATTR VkResult VKAPI_CALL HookAllocateMemory(VkDevice device, const VkMemoryAllocateInfo* info,
                                                         const VkAllocationCallbacks* allocator,
                                                         VkDeviceMemory* memory) {
  const VkResult result = g_next.allocate(device, info, allocator, memory);
  if (info == nullptr) return result;
  if (result != VK_SUCCESS) {
    Log(std::format("vkAllocateMemory FAILED ({}) for {:.1f} MB (memory type {}); the game holds {:.0f} MB",
                    static_cast<int>(result), static_cast<double>(info->allocationSize) / 1048576.0,
                    info->memoryTypeIndex, static_cast<double>(g_allocated.load()) / 1048576.0));
    return result;
  }
  if (memory == nullptr || *memory == VK_NULL_HANDLE) return result;
  try {
    const std::lock_guard lock(g_mutex);
    g_allocations[Key(*memory)] = info->allocationSize;
  } catch (...) {
  }
  const auto total = g_allocated.fetch_add(static_cast<std::int64_t>(info->allocationSize))
                     + static_cast<std::int64_t>(info->allocationSize);
  const auto logged = g_allocated_logged.load();
  if (total >= logged + (256ll << 20) || total + (256ll << 20) <= logged) {
    g_allocated_logged.store(total);
    Log(std::format("(all) the game holds {:.0f} MB of Vulkan memory (after a {:.1f} MB allocation, type {})",
                    static_cast<double>(total) / 1048576.0, static_cast<double>(info->allocationSize) / 1048576.0,
                    info->memoryTypeIndex));
  }
  return result;
}

inline VKAPI_ATTR void VKAPI_CALL HookFreeMemory(VkDevice device, VkDeviceMemory memory,
                                                 const VkAllocationCallbacks* allocator) {
  if (memory != VK_NULL_HANDLE) {
    std::uint64_t size = 0u;
    try {
      const std::lock_guard lock(g_mutex);
      if (const auto found = g_allocations.find(Key(memory)); found != g_allocations.end()) {
        size = found->second;
        g_allocations.erase(found);
      }
    } catch (...) {
    }
    if (size != 0u) {
      const auto total = g_allocated.fetch_sub(static_cast<std::int64_t>(size)) - static_cast<std::int64_t>(size);
      const auto logged = g_allocated_logged.load();
      if (total + (256ll << 20) <= logged) {
        g_allocated_logged.store(total);
        Log(std::format("(all) the game holds {:.0f} MB of Vulkan memory (after freeing {:.1f} MB)",
                        static_cast<double>(total) / 1048576.0, static_cast<double>(size) / 1048576.0));
      }
    }
  }
  g_next.free_memory(device, memory, allocator);
}

inline VKAPI_ATTR VkResult VKAPI_CALL HookBindImageMemory2(VkDevice device, std::uint32_t count,
                                                           const VkBindImageMemoryInfo* infos) {
  const VkResult result = g_next.bind2(device, count, infos);
  if (result == VK_SUCCESS && infos != nullptr) {
    for (std::uint32_t i = 0u; i < count; ++i) NoteBind(infos[i].image, infos[i].memory, infos[i].memoryOffset);
  }
  return result;
}

inline VKAPI_ATTR VkResult VKAPI_CALL HookBindImageMemory2Khr(VkDevice device, std::uint32_t count,
                                                              const VkBindImageMemoryInfo* infos) {
  const VkResult result = g_next.bind2_khr(device, count, infos);
  if (result == VK_SUCCESS && infos != nullptr) {
    for (std::uint32_t i = 0u; i < count; ++i) NoteBind(infos[i].image, infos[i].memory, infos[i].memoryOffset);
  }
  return result;
}

inline VKAPI_ATTR VkResult VKAPI_CALL HookCreateImageView(VkDevice device, const VkImageViewCreateInfo* info,
                                                          const VkAllocationCallbacks* allocator, VkImageView* view) {
  const VkResult result = g_next.create_image_view(device, info, allocator, view);
  if (result == VK_SUCCESS && info != nullptr && view != nullptr && *view != VK_NULL_HANDLE) {
    try {
      const std::lock_guard lock(g_mutex);
      if (const auto image = g_images.find(Key(info->image)); image != g_images.end()) {
        ++image->second.views;
        // Views of a tall aliased image (the fog grid's 2D alias, 230x7744): when the game makes them (the first
        // one with where in the game it comes from).
        if ((image->second.flags & VK_IMAGE_CREATE_ALIAS_BIT) != 0u && image->second.height >= 4000u
            && g_memory_lines.fetch_add(1u) < kMemoryLines) {
          Log(std::format("(all) view 0x{:X} (type {}, format {}, mip {}, layers {}+{}) #{} of {}{}", Key(*view),
                          static_cast<int>(info->viewType), static_cast<int>(info->format),
                          info->subresourceRange.baseMipLevel, info->subresourceRange.baseArrayLayer,
                          info->subresourceRange.layerCount, image->second.views,
                          Describe(Key(info->image), image->second),
                          image->second.views <= 2u ? GameStack() : std::string()));
        }
      }
      View v;
      v.image = Key(info->image);
      v.mip = info->subresourceRange.baseMipLevel;
      v.format = info->format;
      v.type = info->viewType;
      v.layer = info->subresourceRange.baseArrayLayer;
      v.made_ms = NowMs();
      if (const auto image = g_images.find(v.image); image != g_images.end()) {
        v.image_width = image->second.width;
        v.image_height = image->second.height;
        v.image_made_ms = image->second.made_ms;
        v.image_known = true;
      }
      if (const auto old = g_views.find(Key(*view)); old != g_views.end()) {
        v.prev_image = old->second.image;
        v.prev_image_width = old->second.image_width;
        v.prev_image_height = old->second.image_height;
        v.prev_made_ms = old->second.made_ms;
        v.prev_destroyed_ms = old->second.destroyed_ms;
      }
      g_views[Key(*view)] = v;
    } catch (...) {
    }
  }
  return result;
}

inline VKAPI_ATTR void VKAPI_CALL HookDestroyImageView(VkDevice device, VkImageView view,
                                                       const VkAllocationCallbacks* allocator) {
  if (view != VK_NULL_HANDLE) {
    try {
      const std::lock_guard lock(g_mutex);
      if (const auto found = g_views.find(Key(view)); found != g_views.end()) found->second.destroyed_ms = NowMs();
    } catch (...) {
    }
  }
  g_next.destroy_image_view(device, view, allocator);
}

inline VKAPI_ATTR VkResult VKAPI_CALL HookCreateFramebuffer(VkDevice device, const VkFramebufferCreateInfo* info,
                                                            const VkAllocationCallbacks* allocator,
                                                            VkFramebuffer* framebuffer) {
  const VkResult result = g_next.create_framebuffer(device, info, allocator, framebuffer);
  if (result != VK_SUCCESS || info == nullptr || framebuffer == nullptr || *framebuffer == VK_NULL_HANDLE) {
    return result;
  }
  try {
    Framebuffer fb;
    fb.width = info->width;
    fb.height = info->height;
    fb.made_ms = NowMs();
    fb.pass = Key(info->renderPass);
    fb.attachments = info->attachmentCount;
    std::string details;
    bool on_tall_alias = false;  // an attachment is the fog grid's 2D alias (aliased, 4000+ tall)
    const bool imageless = (info->flags & VK_FRAMEBUFFER_CREATE_IMAGELESS_BIT) != 0u;
    {
      const std::lock_guard lock(g_mutex);
      if (!imageless && info->pAttachments != nullptr) {
        for (std::uint32_t i = 0u; i < info->attachmentCount; ++i) {
          const auto view = g_views.find(Key(info->pAttachments[i]));
          if (view == g_views.end()) {
            details += std::format("; #{} view 0x{:X} unknown", i, Key(info->pAttachments[i]));
            continue;
          }
          const auto image = g_images.find(view->second.image);
          if (image == g_images.end()) {
            details += std::format("; #{} image 0x{:X} unknown (swapchain?)", i, view->second.image);
            continue;
          }
          const auto& im = image->second;
          const auto& v = view->second;
          if (im.destroyed_ms != 0u && v.made_ms >= im.destroyed_ms) {
            // Dec 5 2026: the image was destroyed before this view was made, so its handle now belongs to an image
            // the check never saw made (the swapchain's, say): its old size would raise a false "wider" warning.
            details += std::format("; #{} image 0x{:X} unknown (handle reused after it was destroyed; swapchain?)", i,
                                   v.image);
            continue;
          }
          if ((im.flags & VK_IMAGE_CREATE_ALIAS_BIT) != 0u && im.height >= 4000u) on_tall_alias = true;
          const std::uint32_t w = std::max(1u, im.width >> v.mip);
          const std::uint32_t h = std::max(1u, im.height >> v.mip);
          fb.min_width = fb.min_width == 0u ? w : std::min(fb.min_width, w);
          fb.min_height = fb.min_height == 0u ? h : std::min(fb.min_height, h);
          details += std::format("; #{} image 0x{:X} {}x{} (mip {} of {}x{}x{}, {} mips), format {}, usage 0x{:X}, flags 0x{:X}, made {:.1f} s, {} views",
                                 i, v.image, w, h, v.mip, im.width, im.height, im.depth, im.mips,
                                 static_cast<int>(im.format), im.usage, im.flags, Seconds(im.made_ms), im.views);
          if (im.destroyed_ms != 0u) details += std::format(", DESTROYED {:.1f} s", Seconds(im.destroyed_ms));
          details += std::format(" | view 0x{:X} made {:.1f} s (format {}, type {}, layer {}){}",
                                 Key(info->pAttachments[i]), Seconds(v.made_ms), static_cast<int>(v.format),
                                 static_cast<int>(v.type), v.layer,
                                 v.destroyed_ms != 0u ? std::format(", VIEW DESTROYED {:.1f} s", Seconds(v.destroyed_ms))
                                                      : std::string());
          if (v.image_known && (v.image_made_ms != im.made_ms || v.image_width != im.width
                                || v.image_height != im.height)) {
            details += std::format(", STALE VIEW: made for the image then at this handle, {}x{} made {:.1f} s",
                                   v.image_width, v.image_height, Seconds(v.image_made_ms));
          }
          if (v.prev_made_ms != 0u) {
            details += std::format(" | before at this VIEW handle: a view of image 0x{:X} ({}x{}), made {:.1f} s, destroyed {}",
                                   v.prev_image, v.prev_image_width, v.prev_image_height, Seconds(v.prev_made_ms),
                                   v.prev_destroyed_ms != 0u ? std::format("{:.1f} s", Seconds(v.prev_destroyed_ms))
                                                             : std::string("never seen"));
          }
          if (im.prev_made_ms != 0u) {
            details += std::format(" | before at this handle: {}x{} format {} usage 0x{:X}, made {:.1f} s, destroyed {}",
                                   im.prev_width, im.prev_height, static_cast<int>(im.prev_format), im.prev_usage,
                                   Seconds(im.prev_made_ms),
                                   im.prev_destroyed_ms != 0u ? std::format("{:.1f} s", Seconds(im.prev_destroyed_ms))
                                                              : std::string("never seen"));
          }
        }
      }
      fb.bad = fb.min_width != 0u && (fb.width > fb.min_width || fb.height > fb.min_height);
      g_framebuffers[Key(*framebuffer)] = fb;
    }
    // Every screen-size frame buffer (the UI's; 3000+ wide), for comparing 16:9 with ultrawide.
    // Frame buffers on the tall alias are always logged (the guard in front has already cut the bad ones to fit).
    if (!fb.bad && !imageless
        && ((on_tall_alias && g_memory_lines.fetch_add(1u) < kMemoryLines)
            || (!on_tall_alias && fb.width >= 3000u && g_all_lines.fetch_add(1u) < kAllLines))) {
      Log(std::format("(all) frame buffer 0x{:X} {}x{} (render pass 0x{:X}, {} attachments, made {:.1f} s){}{}",
                      Key(*framebuffer), fb.width, fb.height, fb.pass, fb.attachments, Seconds(fb.made_ms), details,
                      GameStack()));
    }
    if (fb.bad && g_framebuffer_lines.fetch_add(1u) < kFramebufferLines) {
      Log(std::format("frame buffer 0x{:X} is {}x{} but its smallest image is {}x{} (render pass 0x{:X}, {} "
                      "attachments, made {:.1f} s after start){}{}",
                      Key(*framebuffer), fb.width, fb.height, fb.min_width, fb.min_height, fb.pass, fb.attachments,
                      Seconds(fb.made_ms), details, GameStack()));
    } else if (imageless && g_framebuffer_lines.fetch_add(1u) < kFramebufferLines) {
      Log(std::format("frame buffer 0x{:X} {}x{} is IMAGELESS: its images are not checked", Key(*framebuffer),
                      fb.width, fb.height));
    }
  } catch (...) {
  }
  return result;
}

inline void CheckBegin(VkCommandBuffer command_buffer, const VkRenderPassBeginInfo* info) {
  if (info == nullptr) return;
  Framebuffer fb;
  bool known = false;
  {
    const std::lock_guard lock(g_mutex);
    const auto found = g_framebuffers.find(Key(info->framebuffer));
    if (found != g_framebuffers.end()) {
      fb = found->second;
      known = true;
    }
  }
  t_current = {};
  if (!known) return;
  t_current = {command_buffer, Key(info->framebuffer), fb.width, fb.height, fb.min_width, fb.min_height};
  const auto& area = info->renderArea;
  const std::int64_t right = static_cast<std::int64_t>(area.offset.x) + area.extent.width;
  const std::int64_t bottom = static_cast<std::int64_t>(area.offset.y) + area.extent.height;
  const bool area_bad = area.offset.x < 0 || area.offset.y < 0 || right > fb.width || bottom > fb.height;
  const bool area_past_images = fb.min_width != 0u && (right > fb.min_width || bottom > fb.min_height);
  if (!area_bad && !fb.bad && !area_past_images) return;
  const auto count = g_bad_begins.fetch_add(1u) + 1u;
  if (g_begin_lines.load() < kBeginLines || count % 500u == 0u) {
    g_begin_lines.fetch_add(1u);
    Log(std::format("render pass begun ({} so far) on frame buffer 0x{:X} {}x{} (smallest image {}x{}{}), render "
                    "area {}x{} at {},{}{}{}",
                    count, Key(info->framebuffer), fb.width, fb.height, fb.min_width, fb.min_height,
                    fb.bad ? ", FRAME BUFFER WIDER THAN AN IMAGE" : "", area.extent.width, area.extent.height,
                    area.offset.x, area.offset.y, area_bad ? ", AREA OUTSIDE THE FRAME BUFFER" : "",
                    area_past_images ? ", AREA PAST AN IMAGE" : ""));
  }
}

inline VKAPI_ATTR void VKAPI_CALL HookCmdBeginRenderPass(VkCommandBuffer command_buffer,
                                                         const VkRenderPassBeginInfo* info, VkSubpassContents contents) {
  try {
    CheckBegin(command_buffer, info);
  } catch (...) {
  }
  g_next.begin(command_buffer, info, contents);
}

inline VKAPI_ATTR void VKAPI_CALL HookCmdBeginRenderPass2(VkCommandBuffer command_buffer,
                                                          const VkRenderPassBeginInfo* info,
                                                          const VkSubpassBeginInfo* subpass) {
  try {
    CheckBegin(command_buffer, info);
  } catch (...) {
  }
  g_next.begin2(command_buffer, info, subpass);
}

inline VKAPI_ATTR void VKAPI_CALL HookCmdBeginRenderPass2Khr(VkCommandBuffer command_buffer,
                                                             const VkRenderPassBeginInfo* info,
                                                             const VkSubpassBeginInfo* subpass) {
  try {
    CheckBegin(command_buffer, info);
  } catch (...) {
  }
  g_next.begin2_khr(command_buffer, info, subpass);
}

inline VKAPI_ATTR void VKAPI_CALL HookCmdEndRenderPass(VkCommandBuffer command_buffer) {
  if (t_current.command_buffer == command_buffer) t_current = {};
  g_next.end(command_buffer);
}

inline VKAPI_ATTR void VKAPI_CALL HookCmdEndRenderPass2(VkCommandBuffer command_buffer, const VkSubpassEndInfo* info) {
  if (t_current.command_buffer == command_buffer) t_current = {};
  g_next.end2(command_buffer, info);
}

inline VKAPI_ATTR void VKAPI_CALL HookCmdEndRenderPass2Khr(VkCommandBuffer command_buffer,
                                                           const VkSubpassEndInfo* info) {
  if (t_current.command_buffer == command_buffer) t_current = {};
  g_next.end2_khr(command_buffer, info);
}

// Logs each distinct (smallest image, reach) pair once, up to kViewportLines.
inline void NoteReach(const char* what, std::int64_t right, std::int64_t bottom, std::int64_t x, std::int64_t y) {
  const auto& c = t_current;
  if (c.min_width == 0u) return;
  if (right <= static_cast<std::int64_t>(c.min_width) + 2 && bottom <= static_cast<std::int64_t>(c.min_height) + 2) {
    return;
  }
  const std::uint64_t key = (static_cast<std::uint64_t>(c.min_width) << 48u)
                            ^ (static_cast<std::uint64_t>(c.min_height) << 32u)
                            ^ (static_cast<std::uint64_t>(right & 0xFFFF) << 16u)
                            ^ static_cast<std::uint64_t>(bottom & 0xFFFF) ^ (what[0] == 's' ? 1ull << 63u : 0ull);
  {
    const std::lock_guard lock(g_mutex);
    if (!g_seen_viewports.insert(key).second) return;
  }
  if (g_viewport_lines.fetch_add(1u) >= kViewportLines) return;
  Log(std::format("{} reaches {},{} (from {},{}) inside a render pass whose smallest image is {}x{} (frame buffer "
                  "0x{:X} {}x{})",
                  what, right, bottom, x, y, c.min_width, c.min_height, c.framebuffer, c.width, c.height));
}

inline VKAPI_ATTR void VKAPI_CALL HookCmdSetViewport(VkCommandBuffer command_buffer, std::uint32_t first,
                                                     std::uint32_t count, const VkViewport* viewports) {
  if (t_current.command_buffer == command_buffer && viewports != nullptr) {
    try {
      for (std::uint32_t i = 0u; i < count; ++i) {
        const auto& v = viewports[i];
        const float right = std::max(v.x, v.x + v.width);
        const float bottom = std::max(v.y, v.y + v.height);
        NoteReach("viewport", static_cast<std::int64_t>(right + 0.999f), static_cast<std::int64_t>(bottom + 0.999f),
                  static_cast<std::int64_t>(v.x), static_cast<std::int64_t>(v.y));
      }
    } catch (...) {
    }
  }
  g_next.set_viewport(command_buffer, first, count, viewports);
}

inline VKAPI_ATTR void VKAPI_CALL HookCmdSetScissor(VkCommandBuffer command_buffer, std::uint32_t first,
                                                    std::uint32_t count, const VkRect2D* scissors) {
  if (t_current.command_buffer == command_buffer && scissors != nullptr) {
    try {
      for (std::uint32_t i = 0u; i < count; ++i) {
        const auto& s = scissors[i];
        NoteReach("scissor", static_cast<std::int64_t>(s.offset.x) + s.extent.width,
                  static_cast<std::int64_t>(s.offset.y) + s.extent.height, s.offset.x, s.offset.y);
      }
    } catch (...) {
    }
  }
  g_next.set_scissor(command_buffer, first, count, scissors);
}

// Called by the layer's vkGetDeviceProcAddr with the function it would hand out (ours or ReShade's). Returns the
// check's own hook (which then calls `chosen`), or nullptr for functions it does not watch.
inline PFN_vkVoidFunction Wrap(const char* name, PFN_vkVoidFunction chosen) {
  if (name == nullptr || chosen == nullptr) return nullptr;
#define DETROIT_WIDTH_CHECK_WRAP(text, member, type, hook)       \
  if (std::strcmp(name, text) == 0) {                            \
    g_next.member = reinterpret_cast<type>(chosen);              \
    if (!g_announced.exchange(true)) {                           \
      Log("on (test build): frame buffers, render areas and viewports are checked against their images");      \
    }                                                            \
    return reinterpret_cast<PFN_vkVoidFunction>(&hook);          \
  }
  DETROIT_WIDTH_CHECK_WRAP("vkCreateImage", create_image, PFN_vkCreateImage, HookCreateImage)
  DETROIT_WIDTH_CHECK_WRAP("vkDestroyImage", destroy_image, PFN_vkDestroyImage, HookDestroyImage)
  DETROIT_WIDTH_CHECK_WRAP("vkGetImageMemoryRequirements", requirements, PFN_vkGetImageMemoryRequirements,
                           HookGetImageMemoryRequirements)
  DETROIT_WIDTH_CHECK_WRAP("vkGetImageMemoryRequirements2", requirements2, PFN_vkGetImageMemoryRequirements2,
                           HookGetImageMemoryRequirements2)
  DETROIT_WIDTH_CHECK_WRAP("vkGetImageMemoryRequirements2KHR", requirements2_khr, PFN_vkGetImageMemoryRequirements2,
                           HookGetImageMemoryRequirements2Khr)
  DETROIT_WIDTH_CHECK_WRAP("vkAllocateMemory", allocate, PFN_vkAllocateMemory, HookAllocateMemory)
  DETROIT_WIDTH_CHECK_WRAP("vkFreeMemory", free_memory, PFN_vkFreeMemory, HookFreeMemory)
  DETROIT_WIDTH_CHECK_WRAP("vkBindImageMemory", bind, PFN_vkBindImageMemory, HookBindImageMemory)
  DETROIT_WIDTH_CHECK_WRAP("vkBindImageMemory2", bind2, PFN_vkBindImageMemory2, HookBindImageMemory2)
  DETROIT_WIDTH_CHECK_WRAP("vkBindImageMemory2KHR", bind2_khr, PFN_vkBindImageMemory2, HookBindImageMemory2Khr)
  DETROIT_WIDTH_CHECK_WRAP("vkCreateImageView", create_image_view, PFN_vkCreateImageView, HookCreateImageView)
  DETROIT_WIDTH_CHECK_WRAP("vkDestroyImageView", destroy_image_view, PFN_vkDestroyImageView, HookDestroyImageView)
  DETROIT_WIDTH_CHECK_WRAP("vkCreateFramebuffer", create_framebuffer, PFN_vkCreateFramebuffer, HookCreateFramebuffer)
  DETROIT_WIDTH_CHECK_WRAP("vkCmdBeginRenderPass", begin, PFN_vkCmdBeginRenderPass, HookCmdBeginRenderPass)
  DETROIT_WIDTH_CHECK_WRAP("vkCmdBeginRenderPass2", begin2, PFN_vkCmdBeginRenderPass2, HookCmdBeginRenderPass2)
  DETROIT_WIDTH_CHECK_WRAP("vkCmdBeginRenderPass2KHR", begin2_khr, PFN_vkCmdBeginRenderPass2,
                           HookCmdBeginRenderPass2Khr)
  DETROIT_WIDTH_CHECK_WRAP("vkCmdEndRenderPass", end, PFN_vkCmdEndRenderPass, HookCmdEndRenderPass)
  DETROIT_WIDTH_CHECK_WRAP("vkCmdEndRenderPass2", end2, PFN_vkCmdEndRenderPass2, HookCmdEndRenderPass2)
  DETROIT_WIDTH_CHECK_WRAP("vkCmdEndRenderPass2KHR", end2_khr, PFN_vkCmdEndRenderPass2, HookCmdEndRenderPass2Khr)
  DETROIT_WIDTH_CHECK_WRAP("vkCmdSetViewport", set_viewport, PFN_vkCmdSetViewport, HookCmdSetViewport)
  DETROIT_WIDTH_CHECK_WRAP("vkCmdSetScissor", set_scissor, PFN_vkCmdSetScissor, HookCmdSetScissor)
#undef DETROIT_WIDTH_CHECK_WRAP
  return nullptr;
}

}  // namespace renodx::games::detroitbecomehuman::dlss::width_check

#endif  // DETROIT_TEST_TOOLS
