// Swapchain entry points below ReShade.
// Part of fg_swapchain.cpp: included at its original place inside it (rebuild Phase 2, Dec 11 2026: the code
// was moved unchanged, in the same order; not a standalone header).

// ---- Swapchain entry points below ReShade -------------------------------------------------

VKAPI_ATTR VkResult VKAPI_CALL LowerCreateSwapchainKHR(
    VkDevice device,
    const VkSwapchainCreateInfoKHR* create_info,
    const VkAllocationCallbacks* allocator,
    VkSwapchainKHR* swapchain) {
  const auto next = NextFunction<PFN_vkCreateSwapchainKHR>(Next::kCreateSwapchain);
  if (next == nullptr) return VK_ERROR_INITIALIZATION_FAILED;
  // NVIDIA DLSS: the device goes to Streamline at the first swapchain (the device is fully
  // set up by now; see fg_streamline::ConnectDevice).
  if (g_setup.streamline && g_device_ready.load(std::memory_order_acquire) && device == g_setup.device
      && g_setup.streamline_connect != nullptr
      && !g_streamline_connect_called.exchange(true, std::memory_order_acq_rel)) {
    g_setup.streamline_connect();
  }
  // NVIDIA DLSS: the game's HDR swapchain through Streamline's.
  if (g_setup.streamline && g_device_ready.load(std::memory_order_acquire) && device == g_setup.device
      && create_info != nullptr && swapchain != nullptr) {
    return CreateThroughStreamline(next, device, create_info, allocator, swapchain);
  }
  if (!g_device_ready.load(std::memory_order_acquire) || device != g_setup.device
      || create_info == nullptr || swapchain == nullptr || g_setup.streamline) {
    return next(device, create_info, allocator, swapchain);
  }
  auto& runtime = GetRuntime();
  const std::lock_guard lock(runtime.mutex);
  if (!runtime.load_attempted) {
    runtime.load_attempted = true;
    runtime.available = LoadRuntimeLocked(&runtime);
    LogInfo(runtime.available ? "AMD runtime loaded." : "AMD runtime not available.");
  }
  // A frame generation swapchain being replaced (oldSwapchain) is retired first, whatever
  // becomes of the new one: the driver must never get AMD's handle as oldSwapchain. From
  // here on, every path creates from `info`.
  VkSwapchainCreateInfoKHR info = *create_info;
  bool replaces_normal = false;
  if (info.oldSwapchain != VK_NULL_HANDLE) {
    Proxy old;
    if (TakeProxy(info.oldSwapchain, &old)) {
      // AMD would destroy the old swapchain as a real one, so retire it here instead;
      // the game's later vkDestroySwapchainKHR on it becomes a no-op.
      DestroyProxyLocked(&runtime, &old, allocator);
      {
        const std::lock_guard proxy_lock(g_proxy_mutex);
        g_retired.push_back(old.handle);  // its private data stays until it is destroyed
        UpdateCountsLocked();
      }
      info.oldSwapchain = VK_NULL_HANDLE;
      LogInfo("the old frame generation swapchain was retired early (replaced via oldSwapchain).");
    } else {
      replaces_normal = true;
    }
  }
  if (!runtime.available || runtime.disabled) {
    SetIdleReason("Not available (see ReShade.log)");
    return next(device, &info, allocator, swapchain);
  }
  if (replaces_normal) {
    LogOnce(g_logged_old_swapchain,
            reshade::log::level::info,
            "a swapchain that replaces a normal swapchain stays normal.");
    SetIdleReason("Not running for this window (restart the game; see ReShade.log)");
    return next(device, &info, allocator, swapchain);
  }

  // SDR: a mutable-format swapchain. AMD's images get the flag and the game's view formats
  // while AMD's swapchain is created (AmdCreateImage).
  const bool mutable_format = (info.flags & VK_SWAPCHAIN_CREATE_MUTABLE_FORMAT_BIT_KHR) != 0u;
  std::vector<VkFormat> view_formats;
  if (mutable_format) {
    for (const auto* item = static_cast<const VkBaseInStructure*>(info.pNext); item != nullptr; item = item->pNext) {
      if (item->sType != VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO) continue;
      const auto* list = reinterpret_cast<const VkImageFormatListCreateInfo*>(item);
      if (list->pViewFormats != nullptr) {
        view_formats.assign(list->pViewFormats, list->pViewFormats + list->viewFormatCount);
      }
    }
    if (!view_formats.empty()
        && std::find(view_formats.begin(), view_formats.end(), info.imageFormat) == view_formats.end()) {
      view_formats.push_back(info.imageFormat);
    }
  }

  ffxCreateContextDescFrameGenerationSwapChainVersionVK version = {};
  version.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_FRAMEGENERATIONSWAPCHAIN_VERSION_VK;
  version.version = FFX_FRAMEGENERATION_SWAPCHAIN_VK_VERSION;
  VkSwapchainKHR created = VK_NULL_HANDLE;
  ffxCreateContextDescFrameGenerationSwapChainVK desc = {};
  desc.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_FGSWAPCHAIN_VK;
  desc.header.pNext = &version.header;
  desc.physicalDevice = runtime.app_physical_device;
  desc.device = device;
  desc.swapchain = &created;
  desc.allocator = const_cast<VkAllocationCallbacks*>(allocator);
  desc.createInfo = info;
  desc.gameQueue = {g_setup.game_queue, g_setup.game_family, nullptr};
  desc.asyncComputeQueue = {VK_NULL_HANDLE, 0u, nullptr};
  desc.presentQueue = {g_setup.present_queue, g_setup.present_family, nullptr};
  desc.imageAcquireQueue = {g_setup.acquire_queue, g_setup.acquire_family, nullptr};

  ffxContext context = nullptr;
  DWORD fault = 0u;
  const MemoryUse memory_before = QueryMemoryUse();
  g_mutable_images = MutableImageRequest{};
  if (mutable_format) {
    g_mutable_images.active = true;
    g_mutable_images.format = info.imageFormat;
    g_mutable_images.extent = info.imageExtent;
    g_mutable_images.view_formats = view_formats;
  }
  const auto created_result = GuardedCreate(runtime.create, &context, &desc.header, &fault);
  const MutableImageRequest mutable_images = g_mutable_images;
  g_mutable_images = MutableImageRequest{};
  if (created_result != FFX_API_RETURN_OK || created == VK_NULL_HANDLE || context == nullptr) {
    LogError("could not create the frame generation swapchain (" + DescribeResult(created_result, fault)
             + "); using a normal swapchain.");
    if (created_result == kSehFault) runtime.disabled = true;
    SetIdleReason("Not available (see ReShade.log)");
    return next(device, &info, allocator, swapchain);
  }

  Proxy proxy;
  proxy.handle = created;
  proxy.device = device;
  proxy.context = context;
  proxy.extent = info.imageExtent;
  proxy.format = info.imageFormat;
  proxy.color_space = info.imageColorSpace;
  if (mutable_format) {
    // AMD's stand-in images are made with transfer, sampled, storage and colour use.
    constexpr VkImageUsageFlags kStandInUsage =
        VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT
        | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    proxy.view_usage = info.imageUsage & kStandInUsage;
  }
  proxy.functions.header.type = FFX_API_QUERY_DESC_TYPE_FGSWAPCHAIN_FUNCTIONS_VK;
  const auto queried = GuardedQuery(runtime.query, &proxy.context, &proxy.functions.header, &fault);
  const auto& f = proxy.functions;
  if (queried != FFX_API_RETURN_OK || f.pOutDestroySwapchainFFXAPI == nullptr
      || f.pOutGetSwapchainImagesKHR == nullptr || f.pOutAcquireNextImageKHR == nullptr
      || f.pOutQueuePresentKHR == nullptr) {
    LogError("the frame generation swapchain did not provide its functions ("
             + DescribeResult(queried, fault) + "); frame generation is off for this session.");
    DestroyProxyLocked(&runtime, &proxy, allocator);
    runtime.disabled = true;
    SetIdleReason("Not available (see ReShade.log)");
    return next(device, &info, allocator, swapchain);
  }

  // The swapchain must come from the DLL whose imports were routed below ReShade; a
  // driver-provided one would send its Vulkan calls through ReShade.
  HMODULE provider = nullptr;
  (void)GetModuleHandleExW(
      GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
      reinterpret_cast<LPCWSTR>(f.pOutQueuePresentKHR),
      &provider);
  if (provider != runtime.frame_generation) {
    LogError("the frame generation swapchain came from " + ModuleName(provider)
             + " instead of amd_fidelityfx_framegeneration_vk.dll; frame generation is off for this "
               "session.");
    DestroyProxyLocked(&runtime, &proxy, allocator);
    runtime.disabled = true;
    SetIdleReason("Not available (see ReShade.log)");
    return next(device, &info, allocator, swapchain);
  }

  // SDR: every stand-in image the game gets must allow the game's view formats; if AMD's
  // images were not seen being created, the swapchain stays normal.
  if (mutable_format) {
    std::string formats;
    for (const VkFormat format : view_formats) {
      formats += formats.empty() ? "" : ", ";
      formats += std::to_string(static_cast<std::uint32_t>(format));
    }
    if (mutable_images.patched < info.minImageCount) {
      LogError(std::format(
          "SDR swapchain {}x{} (format {}): only {} of AMD's images could be made mutable-format; "
          "using a normal swapchain.",
          info.imageExtent.width, info.imageExtent.height, static_cast<std::uint32_t>(info.imageFormat),
          mutable_images.patched));
      DestroyProxyLocked(&runtime, &proxy, allocator);
      SetIdleReason("Not running on SDR (see ReShade.log)");
      return next(device, &info, allocator, swapchain);
    }
    LogInfo(std::format(
        "SDR swapchain {}x{} (format {}, usage 0x{:X}): {} of AMD's images made mutable-format (view "
        "formats {}{}); the game's views of them get usage 0x{:X}.",
        info.imageExtent.width, info.imageExtent.height, static_cast<std::uint32_t>(info.imageFormat),
        static_cast<std::uint32_t>(info.imageUsage), mutable_images.patched,
        formats.empty() ? "any compatible" : formats,
        mutable_images.without_list > 0u ? std::format("; {} without the list", mutable_images.without_list) : "",
        static_cast<std::uint32_t>(proxy.view_usage)));
  }

  ffxQueryGetProviderVersion provider_version = {};
  provider_version.header.type = FFX_API_QUERY_DESC_TYPE_GET_PROVIDER_VERSION;
  const bool have_version =
      GuardedQuery(runtime.query, &proxy.context, &provider_version.header, &fault) == FFX_API_RETURN_OK
      && provider_version.versionName != nullptr;

  {
    const std::lock_guard proxy_lock(g_proxy_mutex);
    g_proxies.push_back(proxy);
    UpdateCountsLocked();
  }
  *swapchain = created;
  std::string chain;
  for (auto* next_info = static_cast<const VkBaseInStructure*>(create_info->pNext); next_info != nullptr;
       next_info = next_info->pNext) {
    chain += chain.empty() ? "" : ", ";
    chain += std::to_string(static_cast<std::uint32_t>(next_info->sType));
    // VkSurfaceFullScreenExclusiveInfoEXT (vulkan_win32.h): sType, pNext, fullScreenExclusive.
    if (static_cast<std::uint32_t>(next_info->sType) == 1000255000u) {
      struct FullScreenExclusiveInfo {
        VkStructureType sType;
        const void* pNext;
        std::int32_t mode;
      };
      static constexpr std::array<const char*, 4u> kModes = {
          "default", "allowed", "disallowed", "application-controlled"};
      const std::int32_t mode = reinterpret_cast<const FullScreenExclusiveInfo*>(next_info)->mode;
      chain += std::format(
          " (full-screen exclusive: {})",
          mode >= 0 && mode < 4 ? kModes[static_cast<std::size_t>(mode)] : "?");
    }
  }
  LogInfo(std::format(
      "frame generation swapchain created: {}x{} format {} color space {}, {} images, present "
      "mode {}, version {}, create extensions: {}; video memory in use {} before, {} after; {}.",
      info.imageExtent.width,
      info.imageExtent.height,
      static_cast<std::uint32_t>(info.imageFormat),
      static_cast<std::uint32_t>(info.imageColorSpace),
      info.minImageCount,
      static_cast<std::uint32_t>(info.presentMode),
      have_version ? provider_version.versionName : "unknown",
      chain.empty() ? "none" : chain,
      DescribeUsed(memory_before),
      DescribeUsed(QueryMemoryUse()),
      DescribeMemoryUse(QueryMemoryUse())));
  // AMD's first calls and the game's first presents and acquires on each new swapchain go
  // to the log.
  g_count_create_semaphore.Reset();
  g_count_get_counter.Reset();
  g_count_wait_semaphores.Reset();
  g_count_queue_submit.Reset();
  g_present_log_budget.store(kLoggedSwapchainCalls, std::memory_order_relaxed);
  g_acquire_log_budget.store(kLoggedSwapchainCalls, std::memory_order_relaxed);
  SetIdleReason({});
  CreateGenerationLocked(&runtime, proxy);
  return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL LowerDestroySwapchainKHR(
    VkDevice device, VkSwapchainKHR swapchain, const VkAllocationCallbacks* allocator) {
  const auto next = NextFunction<PFN_vkDestroySwapchainKHR>(Next::kDestroySwapchain);
  if (FindStreamlineSwapchain(swapchain, nullptr)) {
    fg_streamline::SwapchainFunctions streamline;
    {
      const std::lock_guard lock(g_sl_swapchain_mutex);
      std::erase_if(g_sl_swapchains, [swapchain](const StreamlineSwapchain& entry) { return entry.handle == swapchain; });
      UpdateStreamlineCountsLocked();
    }
    {
      const std::lock_guard proxy_lock(g_proxy_mutex);
      ErasePrivateDataLocked(swapchain);
    }
    ForgetBackBuffers(swapchain);
    if (fg_streamline::GetSwapchainFunctions(&streamline)) {
      fg_streamline::BeforeSwapchainChange();  // generation off first
      streamline.destroy(device, swapchain, allocator);
    }
    LogInfo(std::format("Streamline swapchain 0x{:X} destroyed.", reinterpret_cast<std::uintptr_t>(swapchain)));
    return;
  }
  if (swapchain != VK_NULL_HANDLE && g_device_ready.load(std::memory_order_acquire)) {
    auto& runtime = GetRuntime();
    const std::lock_guard lock(runtime.mutex);
    {
      const std::lock_guard proxy_lock(g_proxy_mutex);
      const auto retired = std::find(g_retired.begin(), g_retired.end(), swapchain);
      if (retired != g_retired.end()) {
        g_retired.erase(retired);
        ErasePrivateDataLocked(swapchain);
        UpdateCountsLocked();
        return;
      }
    }
    Proxy proxy;
    if (TakeProxy(swapchain, &proxy)) {
      DestroyProxyLocked(&runtime, &proxy, allocator);
      {
        const std::lock_guard proxy_lock(g_proxy_mutex);
        ErasePrivateDataLocked(swapchain);
      }
      LogInfo("frame generation swapchain destroyed.");
      return;
    }
  }
  if (next != nullptr) next(device, swapchain, allocator);
}

VKAPI_ATTR VkResult VKAPI_CALL LowerGetSwapchainImagesKHR(
    VkDevice device, VkSwapchainKHR swapchain, std::uint32_t* count, VkImage* images) {
  StreamlineSwapchain entry;
  if (FindStreamlineSwapchain(swapchain, &entry)) {
    fg_streamline::SwapchainFunctions streamline;
    if (!fg_streamline::GetSwapchainFunctions(&streamline)) return VK_ERROR_INITIALIZATION_FAILED;
    const VkResult result = streamline.get_images(device, swapchain, count, images);
    if (images != nullptr && count != nullptr && result >= 0) {
      RememberStreamlineBackBuffers(swapchain, images, *count, entry.format, entry.extent);  // HUD-less copy
    }
    if (images != nullptr && count != nullptr) {
      static std::atomic<std::uint32_t> logged{0u};
      if (logged.fetch_add(1u, std::memory_order_relaxed) < 3u) {
        LogInfo(std::format(
            "Streamline swapchain 0x{:X}: {} image(s) for the game (result {}).",
            reinterpret_cast<std::uintptr_t>(swapchain),
            *count,
            static_cast<int>(result)));
      }
    }
    return result;
  }
  Proxy proxy;
  if (FindProxy(swapchain, &proxy)) {
    const VkResult result = proxy.functions.pOutGetSwapchainImagesKHR(device, swapchain, count, images);
    if ((result == VK_SUCCESS || result == VK_INCOMPLETE) && images != nullptr && count != nullptr) {
      RememberBackBuffers(proxy, images, *count);  // for the HUD-less copy
    }
    return result;
  }
  if (IsRetiredHandle(swapchain)) return VK_ERROR_OUT_OF_DATE_KHR;
  const auto next = NextFunction<PFN_vkGetSwapchainImagesKHR>(Next::kGetSwapchainImages);
  return next != nullptr ? next(device, swapchain, count, images) : VK_ERROR_INITIALIZATION_FAILED;
}

VKAPI_ATTR VkResult VKAPI_CALL LowerAcquireNextImageKHR(
    VkDevice device,
    VkSwapchainKHR swapchain,
    std::uint64_t timeout,
    VkSemaphore semaphore,
    VkFence fence,
    std::uint32_t* image_index) {
  if (FindStreamlineSwapchain(swapchain, nullptr)) {
    fg_streamline::SwapchainFunctions streamline;
    if (!fg_streamline::GetSwapchainFunctions(&streamline)) return VK_ERROR_INITIALIZATION_FAILED;
    return streamline.acquire(device, swapchain, timeout, semaphore, fence, image_index);
  }
  Proxy proxy;
  if (FindProxy(swapchain, &proxy)) {
    const bool logged = g_acquire_log_budget.fetch_sub(1, std::memory_order_relaxed) > 0;
    if (logged) {
      LogInfo(std::format(
          "game acquire on the frame generation swapchain: semaphore 0x{:X}, fence 0x{:X}, thread {} ...",
          reinterpret_cast<std::uintptr_t>(semaphore),
          reinterpret_cast<std::uintptr_t>(fence),
          GetCurrentThreadId()));
    }
    const VkResult result = proxy.functions.pOutAcquireNextImageKHR(
        device, swapchain, timeout, semaphore, fence, image_index);
    if (logged) {
      LogInfo(std::format(
          "... acquire returned {}, image {}.",
          static_cast<std::int32_t>(result),
          image_index != nullptr ? *image_index : UINT32_MAX));
    }
    return result;
  }
  if (IsRetiredHandle(swapchain)) return VK_ERROR_OUT_OF_DATE_KHR;
  const auto next = NextFunction<PFN_vkAcquireNextImageKHR>(Next::kAcquireNextImage);
  return next != nullptr ? next(device, swapchain, timeout, semaphore, fence, image_index)
                         : VK_ERROR_INITIALIZATION_FAILED;
}

VKAPI_ATTR VkResult VKAPI_CALL LowerAcquireNextImage2KHR(
    VkDevice device, const VkAcquireNextImageInfoKHR* acquire_info, std::uint32_t* image_index) {
  // Streamline has no vkAcquireNextImage2KHR: its vkAcquireNextImageKHR takes the same.
  if (acquire_info != nullptr && FindStreamlineSwapchain(acquire_info->swapchain, nullptr)) {
    fg_streamline::SwapchainFunctions streamline;
    if (!fg_streamline::GetSwapchainFunctions(&streamline)) return VK_ERROR_INITIALIZATION_FAILED;
    return streamline.acquire(
        device,
        acquire_info->swapchain,
        acquire_info->timeout,
        acquire_info->semaphore,
        acquire_info->fence,
        image_index);
  }
  Proxy proxy;
  if (acquire_info != nullptr && FindProxy(acquire_info->swapchain, &proxy)) {
    return proxy.functions.pOutAcquireNextImageKHR(
        device,
        acquire_info->swapchain,
        acquire_info->timeout,
        acquire_info->semaphore,
        acquire_info->fence,
        image_index);
  }
  if (acquire_info != nullptr && IsRetiredHandle(acquire_info->swapchain)) return VK_ERROR_OUT_OF_DATE_KHR;
  const auto next = NextFunction<PFN_vkAcquireNextImage2KHR>(Next::kAcquireNextImage2);
  return next != nullptr ? next(device, acquire_info, image_index) : VK_ERROR_INITIALIZATION_FAILED;
}

std::atomic<bool> g_logged_present_next{false};
std::atomic<bool> g_logged_present_queue{false};
std::atomic<bool> g_logged_present_split{false};

// Presents one swapchain of `present_info` (index `index`) through AMD's swapchain.
VkResult PresentOne(
    VkQueue queue, const VkPresentInfoKHR& present_info, std::uint32_t index, bool wait, const Proxy& proxy) {
  VkPresentInfoKHR single = {};
  single.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
  single.pNext = nullptr;  // AMD's swapchain does not take present extensions
  single.waitSemaphoreCount = wait ? present_info.waitSemaphoreCount : 0u;
  single.pWaitSemaphores = wait ? present_info.pWaitSemaphores : nullptr;
  single.swapchainCount = 1u;
  single.pSwapchains = &present_info.pSwapchains[index];
  single.pImageIndices = &present_info.pImageIndices[index];
  single.pResults = nullptr;
  return proxy.functions.pOutQueuePresentKHR(queue, &single);
}

VKAPI_ATTR VkResult VKAPI_CALL LowerQueuePresentKHR(VkQueue queue, const VkPresentInfoKHR* present_info) {
  const auto next = NextFunction<PFN_vkQueuePresentKHR>(Next::kQueuePresent);
  // NVIDIA DLSS: a present that includes one of Streamline's swapchains goes to Streamline
  // whole (it passes any other swapchain on to the driver itself).
  if (present_info != nullptr && g_sl_swapchain_count.load(std::memory_order_acquire) != 0u) {
    bool streamline_swapchain = false;
    for (std::uint32_t i = 0u; i < present_info->swapchainCount && !streamline_swapchain; ++i) {
      streamline_swapchain = FindStreamlineSwapchain(present_info->pSwapchains[i], nullptr);
    }
    fg_streamline::SwapchainFunctions streamline;
    if (streamline_swapchain && fg_streamline::GetSwapchainFunctions(&streamline)) {
      // The frame this present shows, and its PC Latency markers (step 4).
      const bool inputs = StreamlineInputsReady();
      std::uint64_t frame_id = 0u;
      if (inputs) {
        const StreamlinePick pick = PickStreamlineFrame();
        frame_id = pick.id;
        // The frame without the UI (step 4c): DLSS-G interpolates that and keeps the UI sharp.
        if (pick.fresh) {
          StreamlineSwapchain entry;
          bool found = false;
          for (std::uint32_t i = 0u; i < present_info->swapchainCount && !found; ++i) {
            found = FindStreamlineSwapchain(present_info->pSwapchains[i], &entry);
          }
          fg_streamline::TagImage hud_less;
          const bool have = found && StreamlineHudLessForPresent(pick.id, entry.format, entry.extent, &hud_less);
          // The picture's area when it does not fill the screen (Dec 6 2026; Vanilla 16:9 on 21:9).
          fg_streamline::PictureArea area;
          const bool part = found && PictureAreaFor(entry.extent, &area);
          fg_streamline::SetHudLessTag(pick.id, have ? &hud_less : nullptr, part ? &area : nullptr);
        }
        // Generation on or off for this present (step 4b).
        fg_streamline::BeforePresent(pick.id, pick.fresh, pick.reset, pick.render_width, pick.render_height);
        fg_streamline::SetMarker(fg_streamline::Marker::kRenderSubmitEnd, frame_id);
        fg_streamline::SetMarker(fg_streamline::Marker::kPresentStart, frame_id);
      }
      const VkResult result = streamline.present(queue, present_info);
      if (inputs) {
        fg_streamline::SetMarker(fg_streamline::Marker::kPresentEnd, frame_id);
        const std::uint64_t next_id = PeekStreamlineNextId();
        g_sl_simulation_id.store(next_id, std::memory_order_release);
        g_sl_frame_started.store(true, std::memory_order_release);
        fg_streamline::AfterPresent(next_id, result);
        LogStreamlineFrames();
      }
      static std::atomic<std::uint32_t> logged{0u};
      static std::atomic<std::uint32_t> failures{0u};
      if (logged.fetch_add(1u, std::memory_order_relaxed) < 3u
          || (result < 0 && failures.fetch_add(1u, std::memory_order_relaxed) < 10u)) {
        LogInfo(std::format(
            "present through Streamline: result {} (thread {}, {}).",
            static_cast<int>(result),
            GetCurrentThreadId(),
            DescribeQueue(queue)));
      }
      return result;
    }
  }
  if (present_info != nullptr && present_info->pSwapchains != nullptr) {
    for (std::uint32_t i = 0u; i < present_info->swapchainCount; ++i) {
      if (IsRetiredHandle(present_info->pSwapchains[i])) return VK_ERROR_OUT_OF_DATE_KHR;
    }
  }
  if (present_info == nullptr || g_proxy_count.load(std::memory_order_acquire) == 0u) {
    return next != nullptr ? next(queue, present_info) : VK_ERROR_INITIALIZATION_FAILED;
  }
  std::uint32_t proxies = 0u;
  for (std::uint32_t i = 0u; i < present_info->swapchainCount; ++i) {
    if (FindProxy(present_info->pSwapchains[i], nullptr)) ++proxies;
  }
  if (proxies == 0u) return next != nullptr ? next(queue, present_info) : VK_ERROR_INITIALIZATION_FAILED;
  RefreshAmdHdrPeak(*present_info);  // Peak Brightness changed in the overlay (Dec 5 2026 code review)

  if (present_info->pNext != nullptr) {
    std::string types;
    for (auto* chained = static_cast<const VkBaseInStructure*>(present_info->pNext); chained != nullptr;
         chained = chained->pNext) {
      if (!types.empty()) types += ", ";
      types += std::to_string(static_cast<std::uint32_t>(chained->sType));
    }
    LogOnce(g_logged_present_next,
            reshade::log::level::warning,
            "present extensions are not passed to the frame generation swapchain (structure types "
                + types + ").");
  }
  if (queue != g_setup.game_queue) {
    LogOnce(g_logged_present_queue,
            reshade::log::level::warning,
            "the game presented from a queue other than the one the frame generation swapchain was "
            "set up with.");
  }

  // A present fence (VK_EXT_swapchain_maintenance1) is signalled by an empty submit on
  // the same queue after the present, as AMD's swapchain does not take it.
  const VkFence* present_fences = nullptr;
#ifdef VK_EXT_swapchain_maintenance1
  for (auto* chained = static_cast<const VkBaseInStructure*>(present_info->pNext); chained != nullptr;
       chained = chained->pNext) {
    if (chained->sType == VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_FENCE_INFO_EXT) {
      present_fences = reinterpret_cast<const VkSwapchainPresentFenceInfoEXT*>(chained)->pFences;
    }
  }
#endif

  VkResult combined = VK_SUCCESS;
  bool waited = false;
  for (std::uint32_t i = 0u; i < present_info->swapchainCount; ++i) {
    VkResult result = VK_SUCCESS;
    Proxy proxy;
    if (FindProxy(present_info->pSwapchains[i], &proxy)) {
      // Frame generation: choose this present's frame and configure AMD's swapchain, then
      // present under the same lock (AMD records the in-between frame inside the present).
      std::unique_lock generation_lock(g_generation_mutex, std::defer_lock);
      if (g_generation_ready.load(std::memory_order_acquire)) {
        generation_lock.lock();
        if (g_generation.context != nullptr && g_generation.swapchain == proxy.handle) {
          ConfigureForPresentLocked(&g_generation);
        } else {
          generation_lock.unlock();
        }
      }
      const bool logged = g_present_log_budget.fetch_sub(1, std::memory_order_relaxed) > 0;
      if (logged) {
        LogInfo(std::format(
            "game present on the frame generation swapchain: image {}, waits {} ({}), {}, frame "
            "generation {}, thread {} ...",
            present_info->pImageIndices != nullptr ? present_info->pImageIndices[i] : UINT32_MAX,
            !waited ? present_info->waitSemaphoreCount : 0u,
            !waited ? DescribeHandles(present_info->pWaitSemaphores, present_info->waitSemaphoreCount)
                    : std::string("none"),
            DescribeQueue(queue),
            generation_lock.owns_lock() ? (g_generation.enabled ? "on" : "off") : "not attached",
            GetCurrentThreadId()));
      }
      result = PresentOne(queue, *present_info, i, !waited, proxy);
      if (logged) LogInfo(std::format("... present returned {}.", static_cast<std::int32_t>(result)));
      if (result == VK_ERROR_DEVICE_LOST) ReportGpuCrash("the game's present");
      if (generation_lock.owns_lock()) {
        UpdateWindowsLocked(&g_generation);
        generation_lock.unlock();
      }
      if (MarkFirstPresent(proxy.handle)) {
        LogInfo(std::format(
            "first present through the frame generation swapchain (result {}).",
            static_cast<std::int32_t>(result)));
      }
    } else if (next != nullptr) {
      if (present_info->swapchainCount > 1u) {
        LogOnce(g_logged_present_split,
                reshade::log::level::warning,
                "a present of several swapchains was split between frame generation and normal "
                "swapchains.");
      }
      VkPresentInfoKHR single = *present_info;
      single.pNext = nullptr;
      single.waitSemaphoreCount = waited ? 0u : present_info->waitSemaphoreCount;
      single.pWaitSemaphores = waited ? nullptr : present_info->pWaitSemaphores;
      single.swapchainCount = 1u;
      single.pSwapchains = &present_info->pSwapchains[i];
      single.pImageIndices = &present_info->pImageIndices[i];
      single.pResults = nullptr;
      result = next(queue, &single);
    }
    waited = true;
    if (present_fences != nullptr && present_fences[i] != VK_NULL_HANDLE && g_next_queue_submit != nullptr) {
      (void)g_next_queue_submit(queue, 0u, nullptr, present_fences[i]);
    }
    if (present_info->pResults != nullptr) present_info->pResults[i] = result;
    if (result != VK_SUCCESS && combined == VK_SUCCESS) combined = result;
  }
  return combined;
}

std::atomic<bool> g_logged_hdr{false};

VKAPI_ATTR void VKAPI_CALL LowerSetHdrMetadataEXT(
    VkDevice device,
    std::uint32_t count,
    const VkSwapchainKHR* swapchains,
    const VkHdrMetadataEXT* metadata) {
  const auto next = NextFunction<PFN_vkSetHdrMetadataEXT>(Next::kSetHdrMetadata);
  for (std::uint32_t i = 0u; i < count && swapchains != nullptr && metadata != nullptr; ++i) {
    if (IsStreamlineProxyHandle(reinterpret_cast<std::uint64_t>(swapchains[i]))) {
      LogOnce(g_logged_hdr,
              reshade::log::level::warning,
              "HDR metadata for Streamline's swapchain handle is not passed to the driver.");
      continue;
    }
    Proxy proxy;
    if (FindProxy(swapchains[i], &proxy)) {
      g_game_sent_hdr_metadata.store(true, std::memory_order_relaxed);  // the game's own range from now on
      if (!g_logged_hdr.exchange(true, std::memory_order_relaxed)) {
        LogInfo(std::format(
            "HDR metadata passed to the frame generation swapchain: max luminance {:.0f} nits, max "
            "content light {:.0f} nits.",
            metadata[i].maxLuminance,
            metadata[i].maxContentLightLevel));
      }
      if (proxy.functions.pOutSetHdrMetadataEXT != nullptr) {
        proxy.functions.pOutSetHdrMetadataEXT(device, 1u, &swapchains[i], &metadata[i]);
      }
    } else if (next != nullptr) {
      next(device, 1u, &swapchains[i], &metadata[i]);
    }
  }
}

VKAPI_ATTR VkResult VKAPI_CALL LowerGetSwapchainStatusKHR(VkDevice device, VkSwapchainKHR swapchain) {
  if (FindProxy(swapchain, nullptr) || IsStreamlineProxyHandle(reinterpret_cast<std::uint64_t>(swapchain))) {
    return VK_SUCCESS;
  }
  const auto next = NextFunction<PFN_vkGetSwapchainStatusKHR>(Next::kGetSwapchainStatus);
  return next != nullptr ? next(device, swapchain) : VK_SUCCESS;
}

#ifdef VK_EXT_swapchain_maintenance1
std::atomic<bool> g_logged_release{false};
VKAPI_ATTR VkResult VKAPI_CALL LowerReleaseSwapchainImagesEXT(
    VkDevice device, const VkReleaseSwapchainImagesInfoEXT* release_info) {
  if (release_info != nullptr
      && (FindProxy(release_info->swapchain, nullptr)
          || IsStreamlineProxyHandle(reinterpret_cast<std::uint64_t>(release_info->swapchain)))) {
    LogOnce(g_logged_release,
            reshade::log::level::warning,
            "vkReleaseSwapchainImagesEXT on the frame generation swapchain was ignored.");
    return VK_SUCCESS;
  }
  const auto next = NextFunction<PFN_vkReleaseSwapchainImagesEXT>(Next::kReleaseSwapchainImages);
  return next != nullptr ? next(device, release_info) : VK_SUCCESS;
}
#endif

#ifdef VK_KHR_present_wait
std::atomic<bool> g_logged_wait{false};
VKAPI_ATTR VkResult VKAPI_CALL LowerWaitForPresentKHR(
    VkDevice device, VkSwapchainKHR swapchain, std::uint64_t present_id, std::uint64_t timeout) {
  if (FindProxy(swapchain, nullptr) || IsStreamlineProxyHandle(reinterpret_cast<std::uint64_t>(swapchain))) {
    LogOnce(g_logged_wait,
            reshade::log::level::warning,
            "vkWaitForPresentKHR on the frame generation swapchain returns at once.");
    return VK_SUCCESS;
  }
  const auto next = NextFunction<PFN_vkWaitForPresentKHR>(Next::kWaitForPresent);
  return next != nullptr ? next(device, swapchain, present_id, timeout) : VK_SUCCESS;
}
#endif

