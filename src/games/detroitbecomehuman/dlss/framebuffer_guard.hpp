/*
 * SPDX-License-Identifier: MIT
 *
 * Frame buffer guard (Dec 3 2026): stops a GPU crash ("Graphics Exception: WIDTH CT Violation", then device lost)
 * when going between the main menu and a chapter with Ultrawide on.
 *
 * What the game does (found with the test build's width check, dlss\width_check.hpp): at the loading screen it
 * sometimes re-makes its volumetric fog grid and, in the same frame, builds four 3440x1440 screen-size frame buffers
 * on a brand-new view of the grid's 2D alias (a 230x7744 RGBA16F image) instead of on its 3440x1440 screen image.
 * Vulkan forbids a frame buffer larger than its images; the GPU writes past the image's width and NVIDIA's driver
 * resets the device. It happened in most menu switches with Ultrawide on, and never in 12 switches at 16:9 or
 * without DGI.
 *
 * The guard, in DGI's Vulkan layer (game -> our layer -> ReShade): it notes each image's size and each view's image
 * (vkCreateImage / vkCreateImageView). When the game makes a frame buffer larger than one of its images, the frame
 * buffer is made at the size that fits (the smallest image), and render passes begun on it get their render area
 * cut to that size. Those passes then draw into the image the game gave them (as the game asked), only no longer
 * past its edge. Every other frame buffer and render pass is passed on unchanged; render pass begins only look the
 * frame buffer up while a cut one exists. One log line per cut frame buffer (the first 20).
 */

#pragma once

#include <vulkan/vulkan.h>

#include <include/reshade.hpp>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <format>
#include <mutex>
#include <string>
#include <unordered_map>

namespace renodx::games::detroitbecomehuman::dlss::framebuffer_guard {

template <typename T>
inline std::uint64_t GuardKey(T handle) {
  return static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(handle));
}

struct ImageSize {
  std::uint32_t width = 0u;
  std::uint32_t height = 0u;
};

struct ViewOf {
  std::uint64_t image = 0u;
  std::uint32_t mip = 0u;
};

struct Next {
  PFN_vkCreateImage create_image = nullptr;
  PFN_vkDestroyImage destroy_image = nullptr;
  PFN_vkCreateImageView create_image_view = nullptr;
  PFN_vkDestroyImageView destroy_image_view = nullptr;
  PFN_vkCreateFramebuffer create_framebuffer = nullptr;
  PFN_vkDestroyFramebuffer destroy_framebuffer = nullptr;
  PFN_vkCmdBeginRenderPass begin = nullptr;
  PFN_vkCmdBeginRenderPass2 begin2 = nullptr;
  PFN_vkCmdBeginRenderPass2 begin2_khr = nullptr;
};

inline Next g_next;
inline std::mutex g_mutex;
inline std::unordered_map<std::uint64_t, ImageSize> g_images;
inline std::unordered_map<std::uint64_t, ViewOf> g_views;
inline std::unordered_map<std::uint64_t, ImageSize> g_cut;  // cut frame buffers -> the size they were made at
inline std::atomic<std::uint32_t> g_cut_count{0u};          // g_cut.size(), read without the lock
inline std::atomic<std::uint32_t> g_lines{0u};
constexpr std::uint32_t kLines = 20u;

inline VKAPI_ATTR VkResult VKAPI_CALL GuardCreateImage(VkDevice device, const VkImageCreateInfo* info,
                                                       const VkAllocationCallbacks* allocator, VkImage* image) {
  const VkResult result = g_next.create_image(device, info, allocator, image);
  if (result == VK_SUCCESS && info != nullptr && image != nullptr && *image != VK_NULL_HANDLE) {
    try {
      const std::lock_guard lock(g_mutex);
      g_images[GuardKey(*image)] = {info->extent.width, info->extent.height};
    } catch (...) {
    }
  }
  return result;
}

// Destroyed images and views are forgotten, so a later handle at the same address (a swapchain image, say, which
// DGI never sees made) cannot pick up an old size.
inline VKAPI_ATTR void VKAPI_CALL GuardDestroyImage(VkDevice device, VkImage image,
                                                    const VkAllocationCallbacks* allocator) {
  if (image != VK_NULL_HANDLE) {
    try {
      const std::lock_guard lock(g_mutex);
      g_images.erase(GuardKey(image));
    } catch (...) {
    }
  }
  g_next.destroy_image(device, image, allocator);
}

inline VKAPI_ATTR void VKAPI_CALL GuardDestroyImageView(VkDevice device, VkImageView view,
                                                        const VkAllocationCallbacks* allocator) {
  if (view != VK_NULL_HANDLE) {
    try {
      const std::lock_guard lock(g_mutex);
      g_views.erase(GuardKey(view));
    } catch (...) {
    }
  }
  g_next.destroy_image_view(device, view, allocator);
}

inline VKAPI_ATTR VkResult VKAPI_CALL GuardCreateImageView(VkDevice device, const VkImageViewCreateInfo* info,
                                                           const VkAllocationCallbacks* allocator, VkImageView* view) {
  const VkResult result = g_next.create_image_view(device, info, allocator, view);
  if (result == VK_SUCCESS && info != nullptr && view != nullptr && *view != VK_NULL_HANDLE) {
    try {
      const std::lock_guard lock(g_mutex);
      g_views[GuardKey(*view)] = {GuardKey(info->image), info->subresourceRange.baseMipLevel};
    } catch (...) {
    }
  }
  return result;
}

inline VKAPI_ATTR VkResult VKAPI_CALL GuardCreateFramebuffer(VkDevice device, const VkFramebufferCreateInfo* info,
                                                             const VkAllocationCallbacks* allocator,
                                                             VkFramebuffer* framebuffer) {
  if (info == nullptr || framebuffer == nullptr || (info->flags & VK_FRAMEBUFFER_CREATE_IMAGELESS_BIT) != 0u
      || info->pAttachments == nullptr || info->attachmentCount == 0u) {
    return g_next.create_framebuffer(device, info, allocator, framebuffer);
  }
  // The smallest image (images DGI did not see, e.g. the swapchain's, are left out).
  std::uint32_t min_width = 0u;
  std::uint32_t min_height = 0u;
  try {
    const std::lock_guard lock(g_mutex);
    for (std::uint32_t i = 0u; i < info->attachmentCount; ++i) {
      const auto view = g_views.find(GuardKey(info->pAttachments[i]));
      if (view == g_views.end()) continue;
      const auto image = g_images.find(view->second.image);
      if (image == g_images.end()) continue;
      const std::uint32_t w = std::max(1u, image->second.width >> view->second.mip);
      const std::uint32_t h = std::max(1u, image->second.height >> view->second.mip);
      min_width = min_width == 0u ? w : std::min(min_width, w);
      min_height = min_height == 0u ? h : std::min(min_height, h);
    }
  } catch (...) {
    min_width = 0u;
  }
  if (min_width == 0u || (info->width <= min_width && info->height <= min_height)) {
    const VkResult result = g_next.create_framebuffer(device, info, allocator, framebuffer);
    if (result == VK_SUCCESS && *framebuffer != VK_NULL_HANDLE && g_cut_count.load(std::memory_order_acquire) != 0u) {
      // A new frame buffer at a handle a cut one had: no longer cut.
      try {
        const std::lock_guard lock(g_mutex);
        if (g_cut.erase(GuardKey(*framebuffer)) != 0u) {
          g_cut_count.store(static_cast<std::uint32_t>(g_cut.size()), std::memory_order_release);
        }
      } catch (...) {
      }
    }
    return result;
  }
  VkFramebufferCreateInfo fitted = *info;
  fitted.width = std::min(info->width, min_width);
  fitted.height = std::min(info->height, min_height);
  const VkResult result = g_next.create_framebuffer(device, &fitted, allocator, framebuffer);
  if (result != VK_SUCCESS || *framebuffer == VK_NULL_HANDLE) return result;
  try {
    const std::lock_guard lock(g_mutex);
    g_cut[GuardKey(*framebuffer)] = {fitted.width, fitted.height};
    g_cut_count.store(static_cast<std::uint32_t>(g_cut.size()), std::memory_order_release);
  } catch (...) {
  }
  if (g_lines.fetch_add(1u) < kLines) {
    reshade::log::message(
        reshade::log::level::warning,
        std::format("Detroit frame buffer guard: the game made a {}x{} frame buffer for a {}x{} image (render pass "
                    "0x{:X}); made it {}x{} so the GPU cannot write past the image (the Ultrawide menu crash)",
                    info->width, info->height, min_width, min_height, GuardKey(info->renderPass), fitted.width,
                    fitted.height)
            .c_str());
  }
  return result;
}

inline VKAPI_ATTR void VKAPI_CALL GuardDestroyFramebuffer(VkDevice device, VkFramebuffer framebuffer,
                                                          const VkAllocationCallbacks* allocator) {
  if (framebuffer != VK_NULL_HANDLE && g_cut_count.load(std::memory_order_acquire) != 0u) {
    try {
      const std::lock_guard lock(g_mutex);
      if (g_cut.erase(GuardKey(framebuffer)) != 0u) {
        g_cut_count.store(static_cast<std::uint32_t>(g_cut.size()), std::memory_order_release);
      }
    } catch (...) {
    }
  }
  g_next.destroy_framebuffer(device, framebuffer, allocator);
}

// Returns true (and fills `fitted`) when the begin is on a cut frame buffer and its render area had to be cut.
inline bool FitBegin(const VkRenderPassBeginInfo* info, VkRenderPassBeginInfo* fitted) {
  if (info == nullptr || g_cut_count.load(std::memory_order_acquire) == 0u) return false;
  ImageSize size;
  try {
    const std::lock_guard lock(g_mutex);
    const auto found = g_cut.find(GuardKey(info->framebuffer));
    if (found == g_cut.end()) return false;
    size = found->second;
  } catch (...) {
    return false;
  }
  *fitted = *info;
  auto& area = fitted->renderArea;
  area.offset.x = std::clamp(area.offset.x, 0, static_cast<std::int32_t>(size.width) - 1);
  area.offset.y = std::clamp(area.offset.y, 0, static_cast<std::int32_t>(size.height) - 1);
  area.extent.width = std::min(area.extent.width, size.width - static_cast<std::uint32_t>(area.offset.x));
  area.extent.height = std::min(area.extent.height, size.height - static_cast<std::uint32_t>(area.offset.y));
  return true;
}

inline VKAPI_ATTR void VKAPI_CALL GuardCmdBeginRenderPass(VkCommandBuffer command_buffer,
                                                          const VkRenderPassBeginInfo* info, VkSubpassContents contents) {
  VkRenderPassBeginInfo fitted;
  if (FitBegin(info, &fitted)) {
    g_next.begin(command_buffer, &fitted, contents);
    return;
  }
  g_next.begin(command_buffer, info, contents);
}

inline VKAPI_ATTR void VKAPI_CALL GuardCmdBeginRenderPass2(VkCommandBuffer command_buffer,
                                                           const VkRenderPassBeginInfo* info,
                                                           const VkSubpassBeginInfo* subpass) {
  VkRenderPassBeginInfo fitted;
  if (FitBegin(info, &fitted)) {
    g_next.begin2(command_buffer, &fitted, subpass);
    return;
  }
  g_next.begin2(command_buffer, info, subpass);
}

inline VKAPI_ATTR void VKAPI_CALL GuardCmdBeginRenderPass2Khr(VkCommandBuffer command_buffer,
                                                              const VkRenderPassBeginInfo* info,
                                                              const VkSubpassBeginInfo* subpass) {
  VkRenderPassBeginInfo fitted;
  if (FitBegin(info, &fitted)) {
    g_next.begin2_khr(command_buffer, &fitted, subpass);
    return;
  }
  g_next.begin2_khr(command_buffer, info, subpass);
}

// Called by the layer's vkGetDeviceProcAddr with the function it would hand out (ours or ReShade's). Returns the
// guard's own function (which then calls `chosen`), or nullptr for functions it does not watch.
inline PFN_vkVoidFunction Wrap(const char* name, PFN_vkVoidFunction chosen) {
  if (name == nullptr || chosen == nullptr) return nullptr;
#define DETROIT_FRAMEBUFFER_GUARD_WRAP(text, member, type, hook) \
  if (std::strcmp(name, text) == 0) {                            \
    g_next.member = reinterpret_cast<type>(chosen);              \
    return reinterpret_cast<PFN_vkVoidFunction>(&hook);          \
  }
  DETROIT_FRAMEBUFFER_GUARD_WRAP("vkCreateImage", create_image, PFN_vkCreateImage, GuardCreateImage)
  DETROIT_FRAMEBUFFER_GUARD_WRAP("vkDestroyImage", destroy_image, PFN_vkDestroyImage, GuardDestroyImage)
  DETROIT_FRAMEBUFFER_GUARD_WRAP("vkCreateImageView", create_image_view, PFN_vkCreateImageView, GuardCreateImageView)
  DETROIT_FRAMEBUFFER_GUARD_WRAP("vkDestroyImageView", destroy_image_view, PFN_vkDestroyImageView,
                                 GuardDestroyImageView)
  DETROIT_FRAMEBUFFER_GUARD_WRAP("vkCreateFramebuffer", create_framebuffer, PFN_vkCreateFramebuffer,
                                 GuardCreateFramebuffer)
  DETROIT_FRAMEBUFFER_GUARD_WRAP("vkDestroyFramebuffer", destroy_framebuffer, PFN_vkDestroyFramebuffer,
                                 GuardDestroyFramebuffer)
  DETROIT_FRAMEBUFFER_GUARD_WRAP("vkCmdBeginRenderPass", begin, PFN_vkCmdBeginRenderPass, GuardCmdBeginRenderPass)
  DETROIT_FRAMEBUFFER_GUARD_WRAP("vkCmdBeginRenderPass2", begin2, PFN_vkCmdBeginRenderPass2, GuardCmdBeginRenderPass2)
  DETROIT_FRAMEBUFFER_GUARD_WRAP("vkCmdBeginRenderPass2KHR", begin2_khr, PFN_vkCmdBeginRenderPass2,
                                 GuardCmdBeginRenderPass2Khr)
#undef DETROIT_FRAMEBUFFER_GUARD_WRAP
  return nullptr;
}

}  // namespace renodx::games::detroitbecomehuman::dlss::framebuffer_guard
