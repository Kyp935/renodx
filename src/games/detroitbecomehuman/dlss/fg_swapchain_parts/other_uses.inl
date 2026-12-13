// Other uses of the handle, the lower entry table.
// Part of fg_swapchain.cpp: included at its original place inside it (rebuild Phase 2, Dec 11 2026: the code
// was moved unchanged, in the same order; not a standalone header).

// ---- Other uses of the handle ------------------------------------------------------------
// Functions outside the swapchain extension that take a swapchain handle, or any object
// handle with its type. For AMD's swapchains they are answered here (see PrivateData).

std::atomic<bool> g_logged_private_data{false};
std::atomic<bool> g_logged_debug_name{false};
std::atomic<bool> g_logged_full_screen{false};

template <Next kWhich>
VKAPI_ATTR VkResult VKAPI_CALL LowerSetPrivateData(
    VkDevice device, VkObjectType type, std::uint64_t object, VkPrivateDataSlot slot, std::uint64_t value) {
  if (type == VK_OBJECT_TYPE_SWAPCHAIN_KHR && object != 0u
      && (g_handle_count.load(std::memory_order_acquire) != 0u
          || g_sl_proxy_count.load(std::memory_order_acquire) != 0u)) {
    const std::lock_guard lock(g_proxy_mutex);
    if (IsFrameGenerationHandleLocked(object) || IsStreamlineProxyHandle(object)) {
      const auto key = reinterpret_cast<std::uint64_t>(slot);
      const auto it = std::find_if(g_private_data.begin(), g_private_data.end(), [&](const PrivateData& entry) {
        return entry.object == object && entry.slot == key;
      });
      if (it != g_private_data.end()) {
        it->value = value;
      } else {
        g_private_data.push_back({object, key, value});
      }
      LogOnce(g_logged_private_data,
              reshade::log::level::info,
              "ReShade's data for the frame generation swapchain (Vulkan private data) is kept here, "
              "not in the driver.");
      return VK_SUCCESS;
    }
  }
  const auto next = NextFunction<PFN_vkSetPrivateData>(kWhich);
  return next != nullptr ? next(device, type, object, slot, value) : VK_ERROR_OUT_OF_HOST_MEMORY;
}

template <Next kWhich>
VKAPI_ATTR void VKAPI_CALL LowerGetPrivateData(
    VkDevice device, VkObjectType type, std::uint64_t object, VkPrivateDataSlot slot, std::uint64_t* value) {
  if (type == VK_OBJECT_TYPE_SWAPCHAIN_KHR && object != 0u
      && (g_handle_count.load(std::memory_order_acquire) != 0u
          || g_sl_proxy_count.load(std::memory_order_acquire) != 0u)) {
    const std::lock_guard lock(g_proxy_mutex);
    if (IsFrameGenerationHandleLocked(object) || IsStreamlineProxyHandle(object)) {
      const auto key = reinterpret_cast<std::uint64_t>(slot);
      std::uint64_t found = 0u;
      for (const auto& entry : g_private_data) {
        if (entry.object == object && entry.slot == key) found = entry.value;
      }
      if (value != nullptr) *value = found;
      return;
    }
  }
  const auto next = NextFunction<PFN_vkGetPrivateData>(kWhich);
  if (next != nullptr) {
    next(device, type, object, slot, value);
  } else if (value != nullptr) {
    *value = 0u;
  }
}

void LogDebugNameSkipped() {
  LogOnce(g_logged_debug_name,
          reshade::log::level::info,
          "a debug name or tag for the frame generation swapchain was not passed to the driver.");
}

VKAPI_ATTR VkResult VKAPI_CALL LowerSetDebugUtilsObjectNameEXT(
    VkDevice device, const VkDebugUtilsObjectNameInfoEXT* name_info) {
  if (name_info != nullptr && name_info->objectType == VK_OBJECT_TYPE_SWAPCHAIN_KHR
      && IsFrameGenerationHandle(name_info->objectHandle)) {
    LogDebugNameSkipped();
    return VK_SUCCESS;
  }
  const auto next = NextFunction<PFN_vkSetDebugUtilsObjectNameEXT>(Next::kSetDebugUtilsObjectName);
  return next != nullptr ? next(device, name_info) : VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL LowerSetDebugUtilsObjectTagEXT(
    VkDevice device, const VkDebugUtilsObjectTagInfoEXT* tag_info) {
  if (tag_info != nullptr && tag_info->objectType == VK_OBJECT_TYPE_SWAPCHAIN_KHR
      && IsFrameGenerationHandle(tag_info->objectHandle)) {
    LogDebugNameSkipped();
    return VK_SUCCESS;
  }
  const auto next = NextFunction<PFN_vkSetDebugUtilsObjectTagEXT>(Next::kSetDebugUtilsObjectTag);
  return next != nullptr ? next(device, tag_info) : VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL LowerDebugMarkerSetObjectNameEXT(
    VkDevice device, const VkDebugMarkerObjectNameInfoEXT* name_info) {
  if (name_info != nullptr && name_info->objectType == VK_DEBUG_REPORT_OBJECT_TYPE_SWAPCHAIN_KHR_EXT
      && IsFrameGenerationHandle(name_info->object)) {
    LogDebugNameSkipped();
    return VK_SUCCESS;
  }
  const auto next = NextFunction<PFN_vkDebugMarkerSetObjectNameEXT>(Next::kDebugMarkerSetObjectName);
  return next != nullptr ? next(device, name_info) : VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL LowerDebugMarkerSetObjectTagEXT(
    VkDevice device, const VkDebugMarkerObjectTagInfoEXT* tag_info) {
  if (tag_info != nullptr && tag_info->objectType == VK_DEBUG_REPORT_OBJECT_TYPE_SWAPCHAIN_KHR_EXT
      && IsFrameGenerationHandle(tag_info->object)) {
    LogDebugNameSkipped();
    return VK_SUCCESS;
  }
  const auto next = NextFunction<PFN_vkDebugMarkerSetObjectTagEXT>(Next::kDebugMarkerSetObjectTag);
  return next != nullptr ? next(device, tag_info) : VK_SUCCESS;
}

// VK_EXT_full_screen_exclusive (declared here so vulkan_win32.h is not needed).
using PfnFullScreenExclusive = VkResult(VKAPI_PTR*)(VkDevice, VkSwapchainKHR);

template <Next kWhich>
VKAPI_ATTR VkResult VKAPI_CALL LowerFullScreenExclusiveModeEXT(VkDevice device, VkSwapchainKHR swapchain) {
  if (IsFrameGenerationHandle(HandleValue(swapchain))) {
    LogOnce(g_logged_full_screen,
            reshade::log::level::warning,
            "exclusive full-screen requests for the frame generation swapchain are answered here and "
            "not passed to the driver.");
    return VK_SUCCESS;
  }
  const auto next = NextFunction<PfnFullScreenExclusive>(kWhich);
  return next != nullptr ? next(device, swapchain) : VK_ERROR_INITIALIZATION_FAILED;
}

// The game's (and ReShade's, and the add-ons') calls on a queue: on AMD's present or image
// acquire queue they wait their turn (see "Shared queues").
void NoteGameQueueUse(VkQueue queue, const char* call) {
  if (queue != VK_NULL_HANDLE && g_setup.streamline) {
    for (std::size_t i = 0u; i < g_setup.streamline_queues.size(); ++i) {
      if (queue != g_setup.streamline_queues[i]) continue;
      if (g_game_streamline_queue_uses[i].fetch_add(1u, std::memory_order_relaxed) < 3u) {
        LogInfo(std::format(
            "the game used one of Streamline's queues ({}, {}, thread {}); they take turns on it.",
            DescribeQueue(queue),
            call,
            GetCurrentThreadId()));
      }
      return;
    }
  }
  if (queue == VK_NULL_HANDLE || queue != g_setup.present_queue) return;
  g_game_present_queue_window.fetch_add(1u, std::memory_order_relaxed);
  const std::uint32_t uses = g_game_present_queue_uses.fetch_add(1u, std::memory_order_relaxed);
  if (uses < 5u) {
    LogInfo(std::format(
        "the game used AMD's present queue ({}, thread {}); the game and AMD take turns on it.",
        call,
        GetCurrentThreadId()));
  }
}

VKAPI_ATTR VkResult VKAPI_CALL LowerQueueSubmit(
    VkQueue queue, std::uint32_t count, const VkSubmitInfo* submits, VkFence fence) {
  const auto next = NextFunction<PFN_vkQueueSubmit>(Next::kQueueSubmit);
  if (next == nullptr) return VK_ERROR_INITIALIZATION_FAILED;
  const QueueGuard guard(queue);
  if (guard.locked()) NoteGameQueueUse(queue, "vkQueueSubmit");
  return next(queue, count, submits, fence);
}

template <Next kWhich>
VKAPI_ATTR VkResult VKAPI_CALL LowerQueueSubmit2(
    VkQueue queue, std::uint32_t count, const VkSubmitInfo2* submits, VkFence fence) {
  const auto next = NextFunction<PFN_vkQueueSubmit2>(kWhich);
  if (next == nullptr) return VK_ERROR_INITIALIZATION_FAILED;
  const QueueGuard guard(queue);
  if (guard.locked()) NoteGameQueueUse(queue, "vkQueueSubmit2");
  return next(queue, count, submits, fence);
}

VKAPI_ATTR VkResult VKAPI_CALL LowerQueueBindSparse(
    VkQueue queue, std::uint32_t count, const VkBindSparseInfo* binds, VkFence fence) {
  const auto next = NextFunction<PFN_vkQueueBindSparse>(Next::kQueueBindSparse);
  if (next == nullptr) return VK_ERROR_INITIALIZATION_FAILED;
  const QueueGuard guard(queue);
  if (guard.locked()) NoteGameQueueUse(queue, "vkQueueBindSparse");
  return next(queue, count, binds, fence);
}

VKAPI_ATTR VkResult VKAPI_CALL LowerQueueWaitIdle(VkQueue queue) {
  const auto next = NextFunction<PFN_vkQueueWaitIdle>(Next::kQueueWaitIdle);
  if (next == nullptr) return VK_ERROR_INITIALIZATION_FAILED;
  if (const auto waited = WaitQueueWithFence(queue)) {  // NVIDIA DLSS (see the function)
    NoteGameQueueUse(queue, "vkQueueWaitIdle");
    return *waited;
  }
  const QueueGuard guard(queue);
  if (guard.locked()) NoteGameQueueUse(queue, "vkQueueWaitIdle");
  return next(queue);
}

// The game's whole-device wait would need every queue to itself, including the one AMD's
// presenter thread is using; instead each queue is waited for in turn, under its lock.
std::atomic<bool> g_logged_game_device_wait{false};

VKAPI_ATTR VkResult VKAPI_CALL LowerDeviceWaitIdle(VkDevice device) {
  const auto next = NextFunction<PFN_vkDeviceWaitIdle>(Next::kDeviceWaitIdle);
  if (next == nullptr) return VK_ERROR_INITIALIZATION_FAILED;
  if (!g_device_ready.load(std::memory_order_acquire) || device != g_setup.device
      || g_next_get_device_proc_addr == nullptr) {
    return next(device);
  }
  // NVIDIA DLSS: Streamline's own device wait first (its swapchain work is flushed, then
  // its queues and the game's main queue are waited for, under their locks).
  if (g_sl_swapchain_count.load(std::memory_order_acquire) != 0u) {
    fg_streamline::SwapchainFunctions streamline;
    if (fg_streamline::GetSwapchainFunctions(&streamline)) (void)streamline.device_wait_idle(device);
  }
  const auto wait_queue =
      reinterpret_cast<PFN_vkQueueWaitIdle>(g_next_get_device_proc_addr(device, "vkQueueWaitIdle"));
  if (wait_queue == nullptr) return next(device);
  std::vector<VkQueue> queues;
  {
    const std::lock_guard lock(g_queue_mutex);
    for (const auto& known : g_known_queues) queues.push_back(known.queue);
  }
  // Without the game's queue list, the driver's own whole-device wait is all there is.
  if (queues.empty()) return next(device);
  for (const VkQueue queue : {g_setup.game_queue, g_setup.present_queue, g_setup.acquire_queue}) {
    if (queue != VK_NULL_HANDLE && std::find(queues.begin(), queues.end(), queue) == queues.end()) {
      queues.push_back(queue);
    }
  }
  VkResult combined = VK_SUCCESS;
  for (const VkQueue queue : queues) {
    VkResult result = VK_SUCCESS;
    if (const auto waited = WaitQueueWithFence(queue)) {  // NVIDIA DLSS (see the function)
      result = *waited;
    } else {
      const QueueGuard guard(queue);
      result = wait_queue(queue);
    }
    if (result == VK_ERROR_DEVICE_LOST) ReportGpuCrash("the game's device wait (" + DescribeQueue(queue) + ")");
    if (result != VK_SUCCESS && combined == VK_SUCCESS) combined = result;
  }
  LogOnce(g_logged_game_device_wait,
          reshade::log::level::info,
          std::format(
              "the game's whole-device waits wait for its {} queues one at a time (AMD's present thread "
              "shares one of them).",
              queues.size()));
  return combined;
}

// Pipeline timing (Dec 7 2026, test builds only; bug_watch.hpp): the driver's time per pipeline-creation call.
VKAPI_ATTR VkResult VKAPI_CALL LowerCreateGraphicsPipelines(
    VkDevice device, VkPipelineCache cache, std::uint32_t count, const VkGraphicsPipelineCreateInfo* infos,
    const VkAllocationCallbacks* allocator, VkPipeline* pipelines) {
  const auto next = NextFunction<PFN_vkCreateGraphicsPipelines>(Next::kCreateGraphicsPipelines);
  const std::uint64_t start = bug_watch::NowUs();
  const VkResult result = next(device, cache, count, infos, allocator, pipelines);
  bug_watch::NoteDriverPipelines(count, bug_watch::NowUs() - start, cache != VK_NULL_HANDLE);
  return result;
}

VKAPI_ATTR VkResult VKAPI_CALL LowerCreateComputePipelines(
    VkDevice device, VkPipelineCache cache, std::uint32_t count, const VkComputePipelineCreateInfo* infos,
    const VkAllocationCallbacks* allocator, VkPipeline* pipelines) {
  const auto next = NextFunction<PFN_vkCreateComputePipelines>(Next::kCreateComputePipelines);
  const std::uint64_t start = bug_watch::NowUs();
  const VkResult result = next(device, cache, count, infos, allocator, pipelines);
  bug_watch::NoteDriverPipelines(count, bug_watch::NowUs() - start, cache != VK_NULL_HANDLE);
  return result;
}

struct LowerEntry {
  const char* name;
  Next which;
  PFN_vkVoidFunction hook;
};

const std::array kLowerEntries = {
#ifdef DETROIT_TEST_TOOLS
    LowerEntry{"vkCreateGraphicsPipelines", Next::kCreateGraphicsPipelines,
               reinterpret_cast<PFN_vkVoidFunction>(&LowerCreateGraphicsPipelines)},
    LowerEntry{"vkCreateComputePipelines", Next::kCreateComputePipelines,
               reinterpret_cast<PFN_vkVoidFunction>(&LowerCreateComputePipelines)},
#endif
    LowerEntry{"vkCreateSwapchainKHR", Next::kCreateSwapchain,
               reinterpret_cast<PFN_vkVoidFunction>(&LowerCreateSwapchainKHR)},
    LowerEntry{"vkDestroySwapchainKHR", Next::kDestroySwapchain,
               reinterpret_cast<PFN_vkVoidFunction>(&LowerDestroySwapchainKHR)},
    LowerEntry{"vkGetSwapchainImagesKHR", Next::kGetSwapchainImages,
               reinterpret_cast<PFN_vkVoidFunction>(&LowerGetSwapchainImagesKHR)},
    LowerEntry{"vkAcquireNextImageKHR", Next::kAcquireNextImage,
               reinterpret_cast<PFN_vkVoidFunction>(&LowerAcquireNextImageKHR)},
    LowerEntry{"vkAcquireNextImage2KHR", Next::kAcquireNextImage2,
               reinterpret_cast<PFN_vkVoidFunction>(&LowerAcquireNextImage2KHR)},
    LowerEntry{"vkQueuePresentKHR", Next::kQueuePresent,
               reinterpret_cast<PFN_vkVoidFunction>(&LowerQueuePresentKHR)},
    LowerEntry{"vkSetHdrMetadataEXT", Next::kSetHdrMetadata,
               reinterpret_cast<PFN_vkVoidFunction>(&LowerSetHdrMetadataEXT)},
    LowerEntry{"vkGetSwapchainStatusKHR", Next::kGetSwapchainStatus,
               reinterpret_cast<PFN_vkVoidFunction>(&LowerGetSwapchainStatusKHR)},
#ifdef VK_EXT_swapchain_maintenance1
    LowerEntry{"vkReleaseSwapchainImagesEXT", Next::kReleaseSwapchainImages,
               reinterpret_cast<PFN_vkVoidFunction>(&LowerReleaseSwapchainImagesEXT)},
#endif
#ifdef VK_KHR_present_wait
    LowerEntry{"vkWaitForPresentKHR", Next::kWaitForPresent,
               reinterpret_cast<PFN_vkVoidFunction>(&LowerWaitForPresentKHR)},
#endif
    LowerEntry{"vkSetPrivateData", Next::kSetPrivateData,
               reinterpret_cast<PFN_vkVoidFunction>(&LowerSetPrivateData<Next::kSetPrivateData>)},
    LowerEntry{"vkSetPrivateDataEXT", Next::kSetPrivateDataExt,
               reinterpret_cast<PFN_vkVoidFunction>(&LowerSetPrivateData<Next::kSetPrivateDataExt>)},
    LowerEntry{"vkGetPrivateData", Next::kGetPrivateData,
               reinterpret_cast<PFN_vkVoidFunction>(&LowerGetPrivateData<Next::kGetPrivateData>)},
    LowerEntry{"vkGetPrivateDataEXT", Next::kGetPrivateDataExt,
               reinterpret_cast<PFN_vkVoidFunction>(&LowerGetPrivateData<Next::kGetPrivateDataExt>)},
    LowerEntry{"vkSetDebugUtilsObjectNameEXT", Next::kSetDebugUtilsObjectName,
               reinterpret_cast<PFN_vkVoidFunction>(&LowerSetDebugUtilsObjectNameEXT)},
    LowerEntry{"vkSetDebugUtilsObjectTagEXT", Next::kSetDebugUtilsObjectTag,
               reinterpret_cast<PFN_vkVoidFunction>(&LowerSetDebugUtilsObjectTagEXT)},
    LowerEntry{"vkDebugMarkerSetObjectNameEXT", Next::kDebugMarkerSetObjectName,
               reinterpret_cast<PFN_vkVoidFunction>(&LowerDebugMarkerSetObjectNameEXT)},
    LowerEntry{"vkDebugMarkerSetObjectTagEXT", Next::kDebugMarkerSetObjectTag,
               reinterpret_cast<PFN_vkVoidFunction>(&LowerDebugMarkerSetObjectTagEXT)},
    LowerEntry{"vkAcquireFullScreenExclusiveModeEXT", Next::kAcquireFullScreenExclusive,
               reinterpret_cast<PFN_vkVoidFunction>(
                   &LowerFullScreenExclusiveModeEXT<Next::kAcquireFullScreenExclusive>)},
    LowerEntry{"vkReleaseFullScreenExclusiveModeEXT", Next::kReleaseFullScreenExclusive,
               reinterpret_cast<PFN_vkVoidFunction>(
                   &LowerFullScreenExclusiveModeEXT<Next::kReleaseFullScreenExclusive>)},
    LowerEntry{"vkAllocateMemory", Next::kAllocateMemory,
               reinterpret_cast<PFN_vkVoidFunction>(&LowerAllocateMemory)},
    LowerEntry{"vkBeginCommandBuffer", Next::kBeginCommandBuffer,
               reinterpret_cast<PFN_vkVoidFunction>(&LowerBeginCommandBuffer)},
    LowerEntry{"vkEndCommandBuffer", Next::kEndCommandBuffer,
               reinterpret_cast<PFN_vkVoidFunction>(&LowerEndCommandBuffer)},
    LowerEntry{"vkGetDeviceQueue", Next::kGetDeviceQueue,
               reinterpret_cast<PFN_vkVoidFunction>(&LowerGetDeviceQueue)},
    LowerEntry{"vkGetDeviceQueue2", Next::kGetDeviceQueue2,
               reinterpret_cast<PFN_vkVoidFunction>(&LowerGetDeviceQueue2)},
    LowerEntry{"vkQueueSubmit", Next::kQueueSubmit,
               reinterpret_cast<PFN_vkVoidFunction>(&LowerQueueSubmit)},
    LowerEntry{"vkQueueSubmit2", Next::kQueueSubmit2,
               reinterpret_cast<PFN_vkVoidFunction>(&LowerQueueSubmit2<Next::kQueueSubmit2>)},
    LowerEntry{"vkQueueSubmit2KHR", Next::kQueueSubmit2Khr,
               reinterpret_cast<PFN_vkVoidFunction>(&LowerQueueSubmit2<Next::kQueueSubmit2Khr>)},
    LowerEntry{"vkQueueBindSparse", Next::kQueueBindSparse,
               reinterpret_cast<PFN_vkVoidFunction>(&LowerQueueBindSparse)},
    LowerEntry{"vkQueueWaitIdle", Next::kQueueWaitIdle,
               reinterpret_cast<PFN_vkVoidFunction>(&LowerQueueWaitIdle)},
    LowerEntry{"vkDeviceWaitIdle", Next::kDeviceWaitIdle,
               reinterpret_cast<PFN_vkVoidFunction>(&LowerDeviceWaitIdle)},
    LowerEntry{"vkCreateImageView", Next::kCreateImageView,
               reinterpret_cast<PFN_vkVoidFunction>(&LowerCreateImageView)},
    LowerEntry{"vkDestroyImageView", Next::kDestroyImageView,
               reinterpret_cast<PFN_vkVoidFunction>(&LowerDestroyImageView)},
    LowerEntry{"vkCreateFramebuffer", Next::kCreateFramebuffer,
               reinterpret_cast<PFN_vkVoidFunction>(&LowerCreateFramebuffer)},
    LowerEntry{"vkDestroyFramebuffer", Next::kDestroyFramebuffer,
               reinterpret_cast<PFN_vkVoidFunction>(&LowerDestroyFramebuffer)},
    LowerEntry{"vkCreateRenderPass", Next::kCreateRenderPass,
               reinterpret_cast<PFN_vkVoidFunction>(&LowerCreateRenderPass)},
    LowerEntry{"vkDestroyRenderPass", Next::kDestroyRenderPass,
               reinterpret_cast<PFN_vkVoidFunction>(&LowerDestroyRenderPass)},
    LowerEntry{"vkCmdBeginRenderPass", Next::kCmdBeginRenderPass,
               reinterpret_cast<PFN_vkVoidFunction>(&LowerCmdBeginRenderPass)},
    LowerEntry{"vkCmdEndRenderPass", Next::kCmdEndRenderPass,
               reinterpret_cast<PFN_vkVoidFunction>(&LowerCmdEndRenderPass)},
    LowerEntry{"vkCmdPipelineBarrier", Next::kCmdPipelineBarrier,
               reinterpret_cast<PFN_vkVoidFunction>(&LowerCmdPipelineBarrier)},
};

VKAPI_ATTR VkResult VKAPI_CALL LowerBeginCommandBuffer(
    VkCommandBuffer command_buffer, const VkCommandBufferBeginInfo* info) {
  const auto next = NextFunction<PFN_vkBeginCommandBuffer>(Next::kBeginCommandBuffer);
  if (next == nullptr) return VK_ERROR_INITIALIZATION_FAILED;
  const VkResult result = next(command_buffer, info);
  if (result == VK_SUCCESS) HudCommandBufferBegun(command_buffer);
  if (result == VK_SUCCESS && g_breadcrumbs.load(std::memory_order_acquire)) {
    CommandBufferMark(command_buffer, Mark::kCommandBufferBegin, BeginSerial(command_buffer));
  }
  return result;
}

VKAPI_ATTR VkResult VKAPI_CALL LowerEndCommandBuffer(VkCommandBuffer command_buffer) {
  const auto next = NextFunction<PFN_vkEndCommandBuffer>(Next::kEndCommandBuffer);
  if (next == nullptr) return VK_ERROR_INITIALIZATION_FAILED;
  if (g_breadcrumbs.load(std::memory_order_acquire)) {
    CommandBufferMark(command_buffer, Mark::kCommandBufferEnd, FindSerial(command_buffer));
  }
  return next(command_buffer);
}

VKAPI_ATTR void VKAPI_CALL LowerGetDeviceQueue(
    VkDevice device, std::uint32_t family, std::uint32_t index, VkQueue* queue) {
  const auto next = NextFunction<PFN_vkGetDeviceQueue>(Next::kGetDeviceQueue);
  if (next == nullptr) {
    if (queue != nullptr) *queue = VK_NULL_HANDLE;
    return;
  }
  next(device, family, index, queue);
  if (queue != nullptr) RememberQueue(*queue, family, index);
}

VKAPI_ATTR void VKAPI_CALL LowerGetDeviceQueue2(VkDevice device, const VkDeviceQueueInfo2* info, VkQueue* queue) {
  const auto next = NextFunction<PFN_vkGetDeviceQueue2>(Next::kGetDeviceQueue2);
  if (next == nullptr) {
    if (queue != nullptr) *queue = VK_NULL_HANDLE;
    return;
  }
  next(device, info, queue);
  if (queue != nullptr && info != nullptr) RememberQueue(*queue, info->queueFamilyIndex, info->queueIndex);
}

// What ReShade gets as its next layer's vkGetDeviceProcAddr.
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL LowerGetDeviceProcAddr(VkDevice device, const char* name) {
  if (name == nullptr || g_next_get_device_proc_addr == nullptr) return nullptr;
  if (std::strcmp(name, "vkGetDeviceProcAddr") == 0) {
    return reinterpret_cast<PFN_vkVoidFunction>(&LowerGetDeviceProcAddr);
  }
  const PFN_vkVoidFunction next = g_next_get_device_proc_addr(device, name);
  if (next == nullptr) return nullptr;
  for (const auto& entry : kLowerEntries) {
    if (std::strcmp(name, entry.name) != 0) continue;
    g_next[static_cast<std::size_t>(entry.which)].store(next, std::memory_order_release);
    return entry.hook;
  }
  return next;
}
