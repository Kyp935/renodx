// SDR swapchains and the game's swapchains through Streamline.
// Part of fg_swapchain.cpp: included at its original place inside it (rebuild Phase 2, Dec 11 2026: the code
// was moved unchanged, in the same order; not a standalone header).

// ---- SDR (mutable-format) swapchains ----
// Detroit's SDR swapchain is B8G8R8A8_UNORM created with
// VK_SWAPCHAIN_CREATE_MUTABLE_FORMAT_BIT_KHR and a list of view formats, so the game and
// ReShade may view its images in another format (sRGB). AMD makes its stand-in images (and
// the images it generates into) without that flag. While AMD's swapchain is created for such
// a swapchain (LowerCreateSwapchainKHR, same thread), AMD's images of the swapchain's size
// and format get the flag and the game's view formats here. AMD itself keeps using them in
// their own format.
struct MutableImageRequest {
  bool active = false;
  VkFormat format = VK_FORMAT_UNDEFINED;
  VkExtent2D extent = {};
  std::vector<VkFormat> view_formats;  // from the game's swapchain; empty = any compatible format
  std::uint32_t patched = 0u;          // images created with the flag
  std::uint32_t without_list = 0u;     // of those, created without the format list (retry)
};
thread_local MutableImageRequest g_mutable_images;
PFN_vkCreateImage g_real_create_image_amd = nullptr;

bool HasStructure(const void* chain, VkStructureType type) {
  for (const auto* item = static_cast<const VkBaseInStructure*>(chain); item != nullptr; item = item->pNext) {
    if (item->sType == type) return true;
  }
  return false;
}

VKAPI_ATTR VkResult VKAPI_CALL AmdCreateImage(
    VkDevice device, const VkImageCreateInfo* info, const VkAllocationCallbacks* allocator, VkImage* image) {
  if (g_real_create_image_amd == nullptr) return VK_ERROR_INITIALIZATION_FAILED;
  auto& request = g_mutable_images;
  if (!request.active || info == nullptr || info->imageType != VK_IMAGE_TYPE_2D
      || info->format != request.format || info->extent.width != request.extent.width
      || info->extent.height != request.extent.height
      || (info->flags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT) != 0u) {
    return g_real_create_image_amd(device, info, allocator, image);
  }
  VkImageCreateInfo patched = *info;
  patched.flags |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
  VkImageFormatListCreateInfo list = {};
  if (!request.view_formats.empty() && !HasStructure(info->pNext, VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO)) {
    list.sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO;
    list.pNext = info->pNext;
    list.viewFormatCount = static_cast<std::uint32_t>(request.view_formats.size());
    list.pViewFormats = request.view_formats.data();
    patched.pNext = &list;
  }
  VkResult result = g_real_create_image_amd(device, &patched, allocator, image);
  if (result != VK_SUCCESS && patched.pNext == &list) {
    // A driver may refuse a listed view format together with AMD's storage use: the flag
    // alone still allows every compatible format.
    patched.pNext = info->pNext;
    result = g_real_create_image_amd(device, &patched, allocator, image);
    if (result == VK_SUCCESS) ++request.without_list;
  }
  if (result == VK_SUCCESS) ++request.patched;
  return result;
}

// Puts the logging wrappers above between AMD's DLL and those calls.
PFN_vkVoidFunction WithDiagnostics(std::string_view name, PFN_vkVoidFunction real) {
  if (name == "vkCreateImage") {
    g_real_create_image_amd = reinterpret_cast<PFN_vkCreateImage>(real);
    return reinterpret_cast<PFN_vkVoidFunction>(&AmdCreateImage);
  }
  if (name == "vkAllocateCommandBuffers") {
    g_real_allocate_command_buffers = reinterpret_cast<PFN_vkAllocateCommandBuffers>(real);
    return reinterpret_cast<PFN_vkVoidFunction>(&AmdAllocateCommandBuffers);
  }
  if (name == "vkDeviceWaitIdle") return DeviceWaitIdleReplacement();
  if (name == "vkQueueWaitIdle") {
    if (g_real_queue_wait_idle == nullptr) g_real_queue_wait_idle = reinterpret_cast<PFN_vkQueueWaitIdle>(real);
    return reinterpret_cast<PFN_vkVoidFunction>(&AmdQueueWaitIdle);
  }
  if (name == "vkAllocateMemory") {
    g_real_allocate_memory_amd = reinterpret_cast<PFN_vkAllocateMemory>(real);
    return reinterpret_cast<PFN_vkVoidFunction>(&AmdAllocateMemory);
  }
  if (name == "vkBeginCommandBuffer") {
    g_real_begin_amd = reinterpret_cast<PFN_vkBeginCommandBuffer>(real);
    return reinterpret_cast<PFN_vkVoidFunction>(&AmdBeginCommandBuffer);
  }
  if (name == "vkEndCommandBuffer") {
    g_real_end_amd = reinterpret_cast<PFN_vkEndCommandBuffer>(real);
    return reinterpret_cast<PFN_vkVoidFunction>(&AmdEndCommandBuffer);
  }
  if (name == "vkAcquireNextImageKHR") {
    g_real_acquire_amd = reinterpret_cast<PFN_vkAcquireNextImageKHR>(real);
    return reinterpret_cast<PFN_vkVoidFunction>(&AmdAcquireNextImageKHR);
  }
  if (name == "vkQueuePresentKHR") {
    g_real_present_amd = reinterpret_cast<PFN_vkQueuePresentKHR>(real);
    return reinterpret_cast<PFN_vkVoidFunction>(&AmdQueuePresentKHR);
  }
  if (name == "vkCreateSemaphore") {
    g_real_create_semaphore = reinterpret_cast<PFN_vkCreateSemaphore>(real);
    return reinterpret_cast<PFN_vkVoidFunction>(&DiagCreateSemaphore);
  }
  if (name == "vkGetSemaphoreCounterValue") {
    g_real_get_counter = reinterpret_cast<PFN_vkGetSemaphoreCounterValue>(real);
    return reinterpret_cast<PFN_vkVoidFunction>(&DiagGetSemaphoreCounterValue);
  }
  if (name == "vkWaitSemaphores") {
    g_real_wait_semaphores = reinterpret_cast<PFN_vkWaitSemaphores>(real);
    return reinterpret_cast<PFN_vkVoidFunction>(&DiagWaitSemaphores);
  }
  if (name == "vkQueueSubmit") {
    g_real_queue_submit = reinterpret_cast<PFN_vkQueueSubmit>(real);
    return reinterpret_cast<PFN_vkVoidFunction>(&DiagQueueSubmit);
  }
  return real;
}

// Debug-utils labels on command buffers and queues are handled by a Vulkan loader
// function that reads the loader's own data from the command buffer or queue handle.
// The loader writes that data only when a command buffer is allocated through its
// entry point at the top of the layer chain. AMD's command buffers are allocated below
// it, so the handle still holds the loader's 0x01CDC0DE marker, and the first label on
// a generated frame crashed inside vulkan-1.dll. AMD's code skips labels when the
// functions are missing, so they are not handed out.
constexpr std::array<std::string_view, 6u> kHiddenFunctions = {
    "vkCmdBeginDebugUtilsLabelEXT",   "vkCmdEndDebugUtilsLabelEXT",
    "vkCmdInsertDebugUtilsLabelEXT",  "vkQueueBeginDebugUtilsLabelEXT",
    "vkQueueEndDebugUtilsLabelEXT",   "vkQueueInsertDebugUtilsLabelEXT",
};
std::atomic<bool> g_logged_hidden{false};

// AMD's swapchain passes HDR metadata on to the real swapchain (the display). Detroit
// never sends any, but AMD's frame generation needs a brightness range to read the PQ
// back buffer (it divides by the maximum luminance), so the add-on gives it one; while
// that call runs, the metadata stays with AMD and is not passed to the display.
PFN_vkSetHdrMetadataEXT g_real_set_hdr_metadata = nullptr;
thread_local bool g_hdr_metadata_for_amd_only = false;

VKAPI_ATTR void VKAPI_CALL AmdSetHdrMetadataEXT(
    VkDevice device, std::uint32_t count, const VkSwapchainKHR* swapchains, const VkHdrMetadataEXT* metadata) {
  if (g_hdr_metadata_for_amd_only) return;
  if (g_real_set_hdr_metadata != nullptr) g_real_set_hdr_metadata(device, count, swapchains, metadata);
}

// What AMD's DLL gets for vkGetDeviceProcAddr: the layer below ReShade.
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL RuntimeGetDeviceProcAddr(VkDevice device, const char* name) {
  if (name == nullptr) return nullptr;
  if (std::strcmp(name, "vkGetDeviceProcAddr") == 0) {
    return reinterpret_cast<PFN_vkVoidFunction>(&RuntimeGetDeviceProcAddr);
  }
  if (std::strcmp(name, "vkSetHdrMetadataEXT") == 0) {
    const auto real = NextDeviceFunction(device, name);
    if (real == nullptr) return nullptr;
    g_real_set_hdr_metadata = reinterpret_cast<PFN_vkSetHdrMetadataEXT>(real);
    return reinterpret_cast<PFN_vkVoidFunction>(&AmdSetHdrMetadataEXT);
  }
  if (std::strcmp(name, "vkAllocateCommandBuffers") == 0) {
    const auto real = NextDeviceFunction(device, name);
    if (real == nullptr) return nullptr;
    g_real_allocate_command_buffers = reinterpret_cast<PFN_vkAllocateCommandBuffers>(real);
    return reinterpret_cast<PFN_vkVoidFunction>(&AmdAllocateCommandBuffers);
  }
  if (std::strcmp(name, "vkCreateImage") == 0) {
    const auto real = NextDeviceFunction(device, name);
    if (real == nullptr) return nullptr;
    g_real_create_image_amd = reinterpret_cast<PFN_vkCreateImage>(real);
    return reinterpret_cast<PFN_vkVoidFunction>(&AmdCreateImage);
  }
  if (std::strcmp(name, "vkDeviceWaitIdle") == 0) return DeviceWaitIdleReplacement();
  if (std::strcmp(name, "vkQueueWaitIdle") == 0) {
    const auto real = NextDeviceFunction(device, name);
    if (real == nullptr) return nullptr;
    if (g_real_queue_wait_idle == nullptr) g_real_queue_wait_idle = reinterpret_cast<PFN_vkQueueWaitIdle>(real);
    return reinterpret_cast<PFN_vkVoidFunction>(&AmdQueueWaitIdle);
  }
  if (std::strcmp(name, "vkQueueSubmit") == 0) {
    const auto real = NextDeviceFunction(device, name);
    if (real == nullptr) return nullptr;
    if (g_real_queue_submit == nullptr) g_real_queue_submit = reinterpret_cast<PFN_vkQueueSubmit>(real);
    return reinterpret_cast<PFN_vkVoidFunction>(&DiagQueueSubmit);
  }
  if (std::strcmp(name, "vkAllocateMemory") == 0) {
    const auto real = NextDeviceFunction(device, name);
    if (real == nullptr) return nullptr;
    g_real_allocate_memory_amd = reinterpret_cast<PFN_vkAllocateMemory>(real);
    return reinterpret_cast<PFN_vkVoidFunction>(&AmdAllocateMemory);
  }
  if (std::strcmp(name, "vkBeginCommandBuffer") == 0) {
    const auto real = NextDeviceFunction(device, name);
    if (real == nullptr) return nullptr;
    g_real_begin_amd = reinterpret_cast<PFN_vkBeginCommandBuffer>(real);
    return reinterpret_cast<PFN_vkVoidFunction>(&AmdBeginCommandBuffer);
  }
  if (std::strcmp(name, "vkEndCommandBuffer") == 0) {
    const auto real = NextDeviceFunction(device, name);
    if (real == nullptr) return nullptr;
    g_real_end_amd = reinterpret_cast<PFN_vkEndCommandBuffer>(real);
    return reinterpret_cast<PFN_vkVoidFunction>(&AmdEndCommandBuffer);
  }
  for (const auto hidden : kHiddenFunctions) {
    if (hidden != name) continue;
    LogOnce(g_logged_hidden,
            reshade::log::level::info,
            "debug labels are not passed to the AMD runtime (they need the Vulkan loader's data on "
            "AMD's own command buffers).");
    return nullptr;
  }
  return NextDeviceFunction(device, name);
}

// ---- The game's swapchains through Streamline (NVIDIA DLSS frame generation) ----------
// With NVIDIA DLSS, the game's HDR10 swapchain is made, used and destroyed through
// Streamline's interposer (fg_streamline::GetSwapchainFunctions); ReShade sees the handle
// and images Streamline returns. Whether that handle is the driver's own swapchain is
// checked (Streamline makes its real swapchain through SlGetDeviceProcAddr below): if it
// is not, the other uses of the handle are answered here, as for AMD's swapchains.
struct StreamlineSwapchain {
  VkSwapchainKHR handle = VK_NULL_HANDLE;  // what the game and ReShade got
  bool driver_handle = false;              // the driver's own swapchain handle
  VkFormat format = VK_FORMAT_UNDEFINED;   // for the HUD-less copy (step 4c)
  VkExtent2D extent = {};
};
std::mutex g_sl_swapchain_mutex;
std::vector<StreamlineSwapchain> g_sl_swapchains;
std::vector<VkSwapchainKHR> g_sl_driver_swapchains;  // the driver's, made for Streamline
std::atomic<std::uint32_t> g_sl_swapchain_count{0u};
std::atomic<std::uint32_t> g_sl_proxy_count{0u};  // ...of which not driver handles

bool FindStreamlineSwapchain(VkSwapchainKHR handle, StreamlineSwapchain* out) {
  if (handle == VK_NULL_HANDLE || g_sl_swapchain_count.load(std::memory_order_acquire) == 0u) return false;
  const std::lock_guard lock(g_sl_swapchain_mutex);
  for (const auto& entry : g_sl_swapchains) {
    if (entry.handle != handle) continue;
    if (out != nullptr) *out = entry;
    return true;
  }
  return false;
}

// A Streamline swapchain handle the driver does not know (answered here, like AMD's).
bool IsStreamlineProxyHandle(std::uint64_t handle) {
  if (handle == 0u || g_sl_proxy_count.load(std::memory_order_acquire) == 0u) return false;
  const std::lock_guard lock(g_sl_swapchain_mutex);
  for (const auto& entry : g_sl_swapchains) {
    if (!entry.driver_handle && reinterpret_cast<std::uint64_t>(entry.handle) == handle) return true;
  }
  return false;
}

void UpdateStreamlineCountsLocked() {
  std::uint32_t proxies = 0u;
  for (const auto& entry : g_sl_swapchains) {
    if (!entry.driver_handle) ++proxies;
  }
  g_sl_swapchain_count.store(static_cast<std::uint32_t>(g_sl_swapchains.size()), std::memory_order_release);
  g_sl_proxy_count.store(proxies, std::memory_order_release);
}

std::atomic<std::uint32_t> g_sl_swapchain_logs{0u};

void OnStreamlineSwapchainCreated(const fg_streamline::SwapchainInfo& info);  // "per-frame inputs" below

// DLSS Frame Generation on Vulkan cannot work with VSync: it shows two frames per present
// from its own thread, and a FIFO swapchain would hold each of them for a refresh. So the
// swapchain made through Streamline asks for IMMEDIATE instead of FIFO when the window
// supports it (with G-Sync / VRR the display still follows the frames, without tearing
// below its refresh rate). The game's choice otherwise.
VkPresentModeKHR StreamlinePresentMode(const VkSwapchainCreateInfoKHR& info) {
  if (info.presentMode != VK_PRESENT_MODE_FIFO_KHR && info.presentMode != VK_PRESENT_MODE_FIFO_RELAXED_KHR) {
    return info.presentMode;
  }
  if (g_setup.get_instance_proc_addr == nullptr || g_setup.instance == VK_NULL_HANDLE
      || g_setup.physical_device == VK_NULL_HANDLE) {
    return info.presentMode;
  }
  const auto get_modes = reinterpret_cast<PFN_vkGetPhysicalDeviceSurfacePresentModesKHR>(
      g_setup.get_instance_proc_addr(g_setup.instance, "vkGetPhysicalDeviceSurfacePresentModesKHR"));
  if (get_modes == nullptr) return info.presentMode;
  std::uint32_t count = 0u;
  if (get_modes(g_setup.physical_device, info.surface, &count, nullptr) != VK_SUCCESS || count == 0u) {
    return info.presentMode;
  }
  std::vector<VkPresentModeKHR> modes(count);
  if (get_modes(g_setup.physical_device, info.surface, &count, modes.data()) < VK_SUCCESS) return info.presentMode;
  modes.resize(count);
  return std::find(modes.begin(), modes.end(), VK_PRESENT_MODE_IMMEDIATE_KHR) != modes.end()
             ? VK_PRESENT_MODE_IMMEDIATE_KHR
             : info.presentMode;
}

// The game's vkCreateSwapchainKHR with NVIDIA DLSS. Its HDR10 swapchain, on a window
// surface made through Streamline, goes to Streamline; the others (the SDR swapchains
// Detroit makes at startup, whose sRGB views need images Streamline may not make
// mutable-format) stay normal. A swapchain replacing one of Streamline's always goes to
// Streamline, which owns the old one.
VkResult CreateThroughStreamline(
    PFN_vkCreateSwapchainKHR next,
    VkDevice device,
    const VkSwapchainCreateInfoKHR* create_info,
    const VkAllocationCallbacks* allocator,
    VkSwapchainKHR* swapchain) {
  fg_streamline::SwapchainFunctions streamline;
  const bool connected = fg_streamline::GetSwapchainFunctions(&streamline);
  const bool replaces_streamline = FindStreamlineSwapchain(create_info->oldSwapchain, nullptr);
  const bool hdr10 = create_info->imageFormat == VK_FORMAT_A2B10G10R10_UNORM_PACK32
                     && create_info->imageColorSpace == VK_COLOR_SPACE_HDR10_ST2084_EXT;
  const bool mutable_format = (create_info->flags & VK_SWAPCHAIN_CREATE_MUTABLE_FORMAT_BIT_KHR) != 0u;
  const bool known_surface = fg_streamline::IsStreamlineSurface(create_info->surface);
  const char* reason = !connected                ? "Streamline is not connected"
                       : !known_surface          ? "its window surface was made before Streamline was connected"
                       : !hdr10 || mutable_format ? "it is not the HDR10 swapchain (SDR stays normal for now)"
                                                  : nullptr;
  const bool logged = g_sl_swapchain_logs.fetch_add(1u, std::memory_order_relaxed) < 12u;
  if (reason != nullptr && !(connected && replaces_streamline)) {
    if (logged) {
      LogInfo(std::format(
          "swapchain {}x{} (format {}, color space {}) stays normal: {}.",
          create_info->imageExtent.width,
          create_info->imageExtent.height,
          static_cast<int>(create_info->imageFormat),
          static_cast<int>(create_info->imageColorSpace),
          reason));
    }
    return next(device, create_info, allocator, swapchain);
  }
  // Generation off before the swapchain changes; then without VSync (see above).
  fg_streamline::BeforeSwapchainChange();
  VkSwapchainCreateInfoKHR changed = *create_info;
  changed.presentMode = StreamlinePresentMode(*create_info);
  if (changed.presentMode != create_info->presentMode) {
    LogInfo(std::format(
        "the swapchain made through Streamline uses present mode {} (no VSync) instead of the game's {}, as DLSS "
        "Frame Generation needs.",
        static_cast<int>(changed.presentMode),
        static_cast<int>(create_info->presentMode)));
  }
  const VkResult result = streamline.create(device, &changed, allocator, swapchain);
  if (result != VK_SUCCESS || *swapchain == VK_NULL_HANDLE) {
    LogWarning(std::format(
        "Streamline could not make the {}x{} swapchain (result {}){}.",
        create_info->imageExtent.width,
        create_info->imageExtent.height,
        static_cast<int>(result),
        replaces_streamline ? "" : "; making a normal one instead"));
    if (replaces_streamline) return result;
    return next(device, create_info, allocator, swapchain);
  }
  bool driver_handle = false;
  std::size_t alive = 0u;
  {
    const std::lock_guard lock(g_sl_swapchain_mutex);
    driver_handle = std::find(g_sl_driver_swapchains.begin(), g_sl_driver_swapchains.end(), *swapchain)
                    != g_sl_driver_swapchains.end();
    g_sl_swapchains.push_back({*swapchain, driver_handle, create_info->imageFormat, create_info->imageExtent});
    UpdateStreamlineCountsLocked();
    alive = g_sl_swapchains.size();
  }
  LogInfo(std::format(
      "swapchain {}x{} (format {}, color space {}, {} images, present mode {}) made through Streamline: handle "
      "0x{:X} ({}); {} Streamline swapchain(s) alive.",
      create_info->imageExtent.width,
      create_info->imageExtent.height,
      static_cast<int>(create_info->imageFormat),
      static_cast<int>(create_info->imageColorSpace),
      create_info->minImageCount,
      static_cast<int>(create_info->presentMode),
      reinterpret_cast<std::uintptr_t>(*swapchain),
      driver_handle ? "the driver's own swapchain" : "Streamline's own handle; its other uses are answered here",
      alive));
  fg_streamline::SwapchainInfo info;
  info.width = create_info->imageExtent.width;
  info.height = create_info->imageExtent.height;
  info.format = create_info->imageFormat;
  info.image_count = create_info->minImageCount;
  if (streamline.get_images != nullptr) {
    std::uint32_t count = 0u;
    if (streamline.get_images(device, *swapchain, &count, nullptr) == VK_SUCCESS && count != 0u) {
      info.image_count = count;
    }
  }
  OnStreamlineSwapchainCreated(info);
  return result;
}

// ---- Streamline's Vulkan calls (NVIDIA DLSS frame generation) -------------------------
// Streamline gets its vkGetDeviceProcAddr from vulkan-1.dll; fg_streamline.cpp points that
// lookup here. So, as with AMD's calls, Streamline's own swapchain, presents and command
// buffers go to the layer below ReShade and never pass through ReShade or the entries
// above. Its queues are borrowed from the game's: every call on them takes the queue's
// lock (as the game's do, below ReShade). Queues and command buffers made down here get
// the loader's data, and the debug-utils functions are hidden (they need that data, and
// Streamline only uses them for names and markers).

PFN_vkAllocateCommandBuffers g_sl_allocate_command_buffers = nullptr;
PFN_vkGetDeviceQueue g_sl_get_device_queue = nullptr;
PFN_vkGetDeviceQueue2 g_sl_get_device_queue2 = nullptr;
PFN_vkQueueSubmit g_sl_queue_submit = nullptr;
PFN_vkQueueSubmit2 g_sl_queue_submit2 = nullptr;
PFN_vkQueueSubmit2 g_sl_queue_submit2_khr = nullptr;
PFN_vkQueueBindSparse g_sl_queue_bind_sparse = nullptr;
PFN_vkQueueWaitIdle g_sl_queue_wait_idle = nullptr;
PFN_vkQueuePresentKHR g_sl_queue_present = nullptr;
PFN_vkCreateSwapchainKHR g_sl_create_swapchain = nullptr;
PFN_vkDestroySwapchainKHR g_sl_destroy_swapchain = nullptr;
std::atomic<bool> g_logged_sl_loader_data{false};

// The driver swapchains Streamline makes (to tell whether the handle it returns is one).
VKAPI_ATTR VkResult VKAPI_CALL SlCreateSwapchainKHR(
    VkDevice device,
    const VkSwapchainCreateInfoKHR* info,
    const VkAllocationCallbacks* allocator,
    VkSwapchainKHR* swapchain) {
  const VkResult result = g_sl_create_swapchain(device, info, allocator, swapchain);
  if (result == VK_SUCCESS && swapchain != nullptr && *swapchain != VK_NULL_HANDLE) {
    const std::lock_guard lock(g_sl_swapchain_mutex);
    g_sl_driver_swapchains.push_back(*swapchain);
  }
  if (info != nullptr) {
    LogInfo(std::format(
        "Streamline made its driver swapchain 0x{:X}: {}x{}, format {}, color space {}, {} images, usage 0x{:X}, "
        "present mode {}, result {}.",
        swapchain != nullptr ? reinterpret_cast<std::uintptr_t>(*swapchain) : 0u,
        info->imageExtent.width,
        info->imageExtent.height,
        static_cast<int>(info->imageFormat),
        static_cast<int>(info->imageColorSpace),
        info->minImageCount,
        static_cast<std::uint32_t>(info->imageUsage),
        static_cast<int>(info->presentMode),
        static_cast<int>(result)));
  }
  return result;
}

VKAPI_ATTR void VKAPI_CALL SlDestroySwapchainKHR(
    VkDevice device, VkSwapchainKHR swapchain, const VkAllocationCallbacks* allocator) {
  {
    const std::lock_guard lock(g_sl_swapchain_mutex);
    std::erase(g_sl_driver_swapchains, swapchain);
  }
  g_sl_destroy_swapchain(device, swapchain, allocator);
}
std::atomic<bool> g_logged_sl_hidden{false};
std::atomic<bool> g_logged_sl_device_wait{false};

constexpr std::array<std::string_view, 8u> kStreamlineHiddenFunctions = {
    "vkCmdBeginDebugUtilsLabelEXT",   "vkCmdEndDebugUtilsLabelEXT",
    "vkCmdInsertDebugUtilsLabelEXT",  "vkQueueBeginDebugUtilsLabelEXT",
    "vkQueueEndDebugUtilsLabelEXT",   "vkQueueInsertDebugUtilsLabelEXT",
    "vkSetDebugUtilsObjectNameEXT",   "vkSetDebugUtilsObjectTagEXT",
};

VKAPI_ATTR VkResult VKAPI_CALL SlAllocateCommandBuffers(
    VkDevice device, const VkCommandBufferAllocateInfo* info, VkCommandBuffer* command_buffers) {
  const VkResult result = g_sl_allocate_command_buffers(device, info, command_buffers);
  if (result == VK_SUCCESS && g_set_loader_data != nullptr && info != nullptr && command_buffers != nullptr) {
    for (std::uint32_t i = 0u; i < info->commandBufferCount; ++i) {
      if (command_buffers[i] != VK_NULL_HANDLE) (void)g_set_loader_data(device, command_buffers[i]);
    }
    LogOnce(g_logged_sl_loader_data,
            reshade::log::level::info,
            "the Vulkan loader's data is written into Streamline's queues and command buffers.");
  }
  return result;
}

VKAPI_ATTR void VKAPI_CALL SlGetDeviceQueue(
    VkDevice device, std::uint32_t family, std::uint32_t index, VkQueue* queue) {
  g_sl_get_device_queue(device, family, index, queue);
  if (queue != nullptr && *queue != VK_NULL_HANDLE && g_set_loader_data != nullptr) {
    (void)g_set_loader_data(device, *queue);
  }
}

VKAPI_ATTR void VKAPI_CALL SlGetDeviceQueue2(VkDevice device, const VkDeviceQueueInfo2* info, VkQueue* queue) {
  g_sl_get_device_queue2(device, info, queue);
  if (queue != nullptr && *queue != VK_NULL_HANDLE && g_set_loader_data != nullptr) {
    (void)g_set_loader_data(device, *queue);
  }
}

VKAPI_ATTR VkResult VKAPI_CALL SlQueueSubmit(
    VkQueue queue, std::uint32_t count, const VkSubmitInfo* submits, VkFence fence) {
  const QueueGuard guard(queue);
  const VkResult result = g_sl_queue_submit(queue, count, submits, fence);
  if (result == VK_ERROR_DEVICE_LOST) ReportGpuCrash("Streamline's submit on the " + DescribeQueue(queue));
  return result;
}

VKAPI_ATTR VkResult VKAPI_CALL SlQueueSubmit2(
    VkQueue queue, std::uint32_t count, const VkSubmitInfo2* submits, VkFence fence) {
  const QueueGuard guard(queue);
  const VkResult result = g_sl_queue_submit2(queue, count, submits, fence);
  if (result == VK_ERROR_DEVICE_LOST) ReportGpuCrash("Streamline's submit on the " + DescribeQueue(queue));
  return result;
}

VKAPI_ATTR VkResult VKAPI_CALL SlQueueSubmit2Khr(
    VkQueue queue, std::uint32_t count, const VkSubmitInfo2* submits, VkFence fence) {
  const QueueGuard guard(queue);
  const VkResult result = g_sl_queue_submit2_khr(queue, count, submits, fence);
  if (result == VK_ERROR_DEVICE_LOST) ReportGpuCrash("Streamline's submit on the " + DescribeQueue(queue));
  return result;
}

VKAPI_ATTR VkResult VKAPI_CALL SlQueueBindSparse(
    VkQueue queue, std::uint32_t count, const VkBindSparseInfo* binds, VkFence fence) {
  const QueueGuard guard(queue);
  return g_sl_queue_bind_sparse(queue, count, binds, fence);
}

VKAPI_ATTR VkResult VKAPI_CALL SlQueueWaitIdle(VkQueue queue) {
  VkResult result = VK_SUCCESS;
  if (const auto waited = WaitQueueWithFence(queue)) {
    result = *waited;
  } else {
    const QueueGuard guard(queue);
    result = g_sl_queue_wait_idle(queue);
  }
  if (result == VK_ERROR_DEVICE_LOST) ReportGpuCrash("Streamline's queue wait (" + DescribeQueue(queue) + ")");
  return result;
}

VKAPI_ATTR VkResult VKAPI_CALL SlQueuePresentKHR(VkQueue queue, const VkPresentInfoKHR* present_info) {
  VkResult result = VK_SUCCESS;
  {
    const QueueGuard guard(queue);
    result = g_sl_queue_present(queue, present_info);
  }
  if (result == VK_ERROR_DEVICE_LOST) ReportGpuCrash("Streamline's present on the " + DescribeQueue(queue));
  return result;
}

// Streamline's whole-device waits: as AMD's, only the queues it uses and the game's main
// queue, one at a time under their locks (the game keeps other queues busy from other
// threads, and a whole-device wait needs every queue to itself).
VKAPI_ATTR VkResult VKAPI_CALL SlDeviceWaitIdle(VkDevice) {
  if (g_sl_queue_wait_idle == nullptr) return VK_SUCCESS;
  VkResult combined = VK_SUCCESS;
  std::vector<VkQueue> queues = {g_setup.game_queue};
  for (const VkQueue queue : g_setup.streamline_queues) {
    if (queue != VK_NULL_HANDLE && std::find(queues.begin(), queues.end(), queue) == queues.end()) {
      queues.push_back(queue);
    }
  }
  for (const VkQueue queue : queues) {
    if (queue == VK_NULL_HANDLE) continue;
    VkResult result = VK_SUCCESS;
    if (const auto waited = WaitQueueWithFence(queue)) {
      result = *waited;
    } else {
      const QueueGuard guard(queue);
      result = g_sl_queue_wait_idle(queue);
    }
    if (result == VK_ERROR_DEVICE_LOST) ReportGpuCrash("Streamline's device wait (" + DescribeQueue(queue) + ")");
    if (result != VK_SUCCESS && combined == VK_SUCCESS) combined = result;
  }
  LogOnce(g_logged_sl_device_wait,
          reshade::log::level::info,
          "Streamline's whole-device waits wait for its own queues and the game's main queue, one at a time.");
  return combined;
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL SlGetDeviceProcAddr(VkDevice device, const char* name) {
  if (name == nullptr) return nullptr;
  const std::string_view wanted(name);
  if (wanted == "vkGetDeviceProcAddr") return reinterpret_cast<PFN_vkVoidFunction>(&SlGetDeviceProcAddr);
  for (const auto hidden : kStreamlineHiddenFunctions) {
    if (hidden != wanted) continue;
    LogOnce(g_logged_sl_hidden,
            reshade::log::level::info,
            "debug names and labels are not passed to Streamline (they need the Vulkan loader's data "
            "on its own command buffers).");
    return nullptr;
  }
  if (wanted == "vkDeviceWaitIdle") {
    if (g_sl_queue_wait_idle == nullptr) {
      g_sl_queue_wait_idle =
          reinterpret_cast<PFN_vkQueueWaitIdle>(NextDeviceFunction(device, "vkQueueWaitIdle"));
    }
    return reinterpret_cast<PFN_vkVoidFunction>(&SlDeviceWaitIdle);
  }
  const PFN_vkVoidFunction real = NextDeviceFunction(device, name);
  if (real == nullptr) return nullptr;
  if (wanted == "vkAllocateCommandBuffers") {
    g_sl_allocate_command_buffers = reinterpret_cast<PFN_vkAllocateCommandBuffers>(real);
    return reinterpret_cast<PFN_vkVoidFunction>(&SlAllocateCommandBuffers);
  }
  if (wanted == "vkGetDeviceQueue") {
    g_sl_get_device_queue = reinterpret_cast<PFN_vkGetDeviceQueue>(real);
    return reinterpret_cast<PFN_vkVoidFunction>(&SlGetDeviceQueue);
  }
  if (wanted == "vkGetDeviceQueue2") {
    g_sl_get_device_queue2 = reinterpret_cast<PFN_vkGetDeviceQueue2>(real);
    return reinterpret_cast<PFN_vkVoidFunction>(&SlGetDeviceQueue2);
  }
  if (wanted == "vkQueueSubmit") {
    g_sl_queue_submit = reinterpret_cast<PFN_vkQueueSubmit>(real);
    return reinterpret_cast<PFN_vkVoidFunction>(&SlQueueSubmit);
  }
  if (wanted == "vkQueueSubmit2") {
    g_sl_queue_submit2 = reinterpret_cast<PFN_vkQueueSubmit2>(real);
    return reinterpret_cast<PFN_vkVoidFunction>(&SlQueueSubmit2);
  }
  if (wanted == "vkQueueSubmit2KHR") {
    g_sl_queue_submit2_khr = reinterpret_cast<PFN_vkQueueSubmit2>(real);
    return reinterpret_cast<PFN_vkVoidFunction>(&SlQueueSubmit2Khr);
  }
  if (wanted == "vkQueueBindSparse") {
    g_sl_queue_bind_sparse = reinterpret_cast<PFN_vkQueueBindSparse>(real);
    return reinterpret_cast<PFN_vkVoidFunction>(&SlQueueBindSparse);
  }
  if (wanted == "vkQueueWaitIdle") {
    g_sl_queue_wait_idle = reinterpret_cast<PFN_vkQueueWaitIdle>(real);
    return reinterpret_cast<PFN_vkVoidFunction>(&SlQueueWaitIdle);
  }
  if (wanted == "vkQueuePresentKHR") {
    g_sl_queue_present = reinterpret_cast<PFN_vkQueuePresentKHR>(real);
    return reinterpret_cast<PFN_vkVoidFunction>(&SlQueuePresentKHR);
  }
  if (wanted == "vkCreateSwapchainKHR") {
    g_sl_create_swapchain = reinterpret_cast<PFN_vkCreateSwapchainKHR>(real);
    return reinterpret_cast<PFN_vkVoidFunction>(&SlCreateSwapchainKHR);
  }
  if (wanted == "vkDestroySwapchainKHR") {
    g_sl_destroy_swapchain = reinterpret_cast<PFN_vkDestroySwapchainKHR>(real);
    return reinterpret_cast<PFN_vkVoidFunction>(&SlDestroySwapchainKHR);
  }
  return real;
}

bool IsInstanceLevel(std::string_view name) {
  return name.starts_with("vkGetPhysicalDevice") || name.starts_with("vkEnumerate")
         || name == "vkCreateInstance" || name == "vkDestroyInstance"
         || name == "vkGetInstanceProcAddr" || name.starts_with("vkCreateWin32Surface")
         || name == "vkDestroySurfaceKHR";
}

// Points the device-level vulkan-1.dll imports of `module` at the layer below ReShade.
// Instance-level imports (physical-device queries) are left as they are.
bool RouteImportsBelowReShade(HMODULE module, VkDevice device, std::string* report) {
  auto* const base = reinterpret_cast<std::uint8_t*>(module);
  const auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
  if (dos->e_magic != IMAGE_DOS_SIGNATURE) return false;
  const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(base + dos->e_lfanew);
  if (nt->Signature != IMAGE_NT_SIGNATURE
      || nt->OptionalHeader.Magic != IMAGE_NT_OPTIONAL_HDR64_MAGIC) {
    return false;
  }
  const auto& directory = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_IMPORT];
  if (directory.VirtualAddress == 0u) return false;

  std::uint32_t routed = 0u;
  std::uint32_t kept = 0u;
  std::string missing;
  bool found_vulkan = false;
  for (auto* descriptor = reinterpret_cast<IMAGE_IMPORT_DESCRIPTOR*>(base + directory.VirtualAddress);
       descriptor->Name != 0u;
       ++descriptor) {
    const char* dll = reinterpret_cast<const char*>(base + descriptor->Name);
    if (_stricmp(dll, "vulkan-1.dll") != 0) continue;
    found_vulkan = true;
    if (descriptor->OriginalFirstThunk == 0u) return false;  // names not available
    auto* names = reinterpret_cast<IMAGE_THUNK_DATA64*>(base + descriptor->OriginalFirstThunk);
    auto* addresses = reinterpret_cast<IMAGE_THUNK_DATA64*>(base + descriptor->FirstThunk);
    for (; names->u1.AddressOfData != 0u; ++names, ++addresses) {
      if (IMAGE_SNAP_BY_ORDINAL64(names->u1.Ordinal)) continue;
      const auto* by_name =
          reinterpret_cast<const IMAGE_IMPORT_BY_NAME*>(base + names->u1.AddressOfData);
      const char* name = reinterpret_cast<const char*>(by_name->Name);
      if (IsInstanceLevel(name)) {
        ++kept;
        continue;
      }
      PFN_vkVoidFunction replacement =
          std::strcmp(name, "vkGetDeviceProcAddr") == 0
              ? reinterpret_cast<PFN_vkVoidFunction>(&RuntimeGetDeviceProcAddr)
              : NextDeviceFunction(device, name);
      if (replacement == nullptr) {
        if (!missing.empty()) missing += ", ";
        missing += name;
        continue;
      }
      replacement = WithDiagnostics(name, replacement);
      DWORD old_protection = 0u;
      if (VirtualProtect(&addresses->u1.Function, sizeof(addresses->u1.Function), PAGE_READWRITE,
                         &old_protection)
          == FALSE) {
        return false;
      }
      addresses->u1.Function = reinterpret_cast<ULONGLONG>(replacement);
      (void)VirtualProtect(&addresses->u1.Function, sizeof(addresses->u1.Function), old_protection,
                           &old_protection);
      ++routed;
    }
  }
  if (!found_vulkan) return false;
  *report = std::format(
      "{} device-level Vulkan import(s) routed below ReShade, {} physical-device import(s) left as "
      "they are{}",
      routed,
      kept,
      missing.empty() ? std::string() : std::format("; not available on this device: {}", missing));
  return true;
}

// Inside the layer chain, VkPhysicalDevice handles are the loader's unwrapped objects.
// AMD's DLL calls physical-device functions through vulkan-1.dll, and the loader aborts
// the game when it sees an unwrapped handle there, so AMD gets the application-level
// handle of the same GPU (the same approach as the FSR upscaler backend).
VkPhysicalDevice ResolveApplicationPhysicalDevice() {
  HMODULE loader = GetModuleHandleW(L"vulkan-1.dll");
  if (loader == nullptr || g_setup.instance == VK_NULL_HANDLE) return VK_NULL_HANDLE;
  const auto enumerate = reinterpret_cast<PFN_vkEnumeratePhysicalDevices>(
      reinterpret_cast<void*>(GetProcAddress(loader, "vkEnumeratePhysicalDevices")));
  const auto app_properties = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(
      reinterpret_cast<void*>(GetProcAddress(loader, "vkGetPhysicalDeviceProperties")));
  if (enumerate == nullptr || app_properties == nullptr) return VK_NULL_HANDLE;

  VkPhysicalDeviceProperties wanted = {};
  bool have_wanted = false;
  if (g_setup.get_instance_proc_addr != nullptr) {
    const auto layer_properties = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(
        g_setup.get_instance_proc_addr(g_setup.instance, "vkGetPhysicalDeviceProperties"));
    if (layer_properties != nullptr) {
      layer_properties(g_setup.physical_device, &wanted);
      have_wanted = true;
    }
  }

  std::uint32_t count = 0u;
  if (enumerate(g_setup.instance, &count, nullptr) != VK_SUCCESS || count == 0u) return VK_NULL_HANDLE;
  std::vector<VkPhysicalDevice> devices(count, VK_NULL_HANDLE);
  if (enumerate(g_setup.instance, &count, devices.data()) < VK_SUCCESS) return VK_NULL_HANDLE;
  devices.resize(count);
  VkPhysicalDevice match = VK_NULL_HANDLE;
  for (const auto candidate : devices) {
    if (candidate == g_setup.physical_device) return candidate;
    VkPhysicalDeviceProperties properties = {};
    app_properties(candidate, &properties);
    if (have_wanted && properties.vendorID == wanted.vendorID
        && properties.deviceID == wanted.deviceID
        && std::memcmp(properties.pipelineCacheUUID, wanted.pipelineCacheUUID, VK_UUID_SIZE) == 0
        && match == VK_NULL_HANDLE) {
      match = candidate;
    }
  }
  if (match == VK_NULL_HANDLE && devices.size() == 1u) match = devices[0];
  return match;
}

// Loads the AMD runtime, at the first swapchain creation. Caller holds the runtime mutex.
bool LoadRuntimeLocked(Runtime* runtime) {
  runtime->app_physical_device = ResolveApplicationPhysicalDevice();
  if (runtime->app_physical_device == VK_NULL_HANDLE) {
    LogError("could not find the application-level handle of the GPU; frame generation is off.");
    return false;
  }

  std::vector<std::filesystem::path> directories;
  if (auto directory = GetThisModuleDirectory(); !directory.empty()) directories.push_back(directory);
  if (auto directory = GetExecutableDirectory(); !directory.empty()
      && std::find(directories.begin(), directories.end(), directory) == directories.end()) {
    directories.push_back(directory);
  }
  std::filesystem::path folder;
  for (const auto& directory : directories) {
    std::error_code error;
    if (std::filesystem::is_regular_file(directory / kFrameGenerationName, error)
        && std::filesystem::is_regular_file(directory / kLoaderName, error)) {
      folder = directory;
      break;
    }
  }
  if (folder.empty()) {
    LogError(
        "amd_fidelityfx_framegeneration_vk.dll or amd_fidelityfx_loader_vk.dll is missing next to "
        "DetroitBecomeHuman.exe; frame generation is off.");
    return false;
  }

  // The frame generation DLL first, so its imports are routed before AMD's loader uses it
  // (the loader then finds it already loaded).
  const auto frame_generation_path = folder / kFrameGenerationName;
  runtime->frame_generation =
      LoadLibraryExW(frame_generation_path.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
  if (runtime->frame_generation == nullptr) {
    LogError(std::format(
        "could not load {} (Windows error {}); frame generation is off.",
        Narrow(frame_generation_path.wstring()),
        GetLastError()));
    return false;
  }
  std::string report;
  if (!RouteImportsBelowReShade(runtime->frame_generation, g_setup.device, &report)) {
    LogError(
        "could not route amd_fidelityfx_framegeneration_vk.dll's Vulkan imports below ReShade; "
        "frame generation is off.");
    return false;
  }
  LogInfo(report);
  {
    // Where the Vulkan 1.2 names and the KHR names lead in the driver (diagnostics).
    std::string text;
    for (const auto& [core, khr] : kKhrNames) {
      if (!text.empty()) text += "; ";
      text += std::format(
          "{} {}, {} {}",
          core,
          DescribeFunction(g_amd_get_device_proc_addr(g_setup.device, std::string(core).c_str())),
          khr,
          DescribeFunction(g_amd_get_device_proc_addr(g_setup.device, khr)));
    }
    LogInfo("timeline semaphore functions below ReShade: " + text);
  }

  const auto loader_path = folder / kLoaderName;
  runtime->loader = LoadLibraryExW(loader_path.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
  if (runtime->loader == nullptr) {
    LogError(std::format(
        "could not load {} (Windows error {}); frame generation is off.",
        Narrow(loader_path.wstring()),
        GetLastError()));
    return false;
  }
  runtime->create =
      reinterpret_cast<PfnFfxCreateContext>(GetProcAddress(runtime->loader, "ffxCreateContext"));
  runtime->destroy =
      reinterpret_cast<PfnFfxDestroyContext>(GetProcAddress(runtime->loader, "ffxDestroyContext"));
  runtime->query = reinterpret_cast<PfnFfxQuery>(GetProcAddress(runtime->loader, "ffxQuery"));
  runtime->dispatch =
      reinterpret_cast<PfnFfxDispatch>(GetProcAddress(runtime->loader, "ffxDispatch"));
  runtime->configure =
      reinterpret_cast<PfnFfxConfigure>(GetProcAddress(runtime->loader, "ffxConfigure"));
  if (runtime->create == nullptr || runtime->destroy == nullptr || runtime->query == nullptr
      || runtime->dispatch == nullptr || runtime->configure == nullptr) {
    LogError("amd_fidelityfx_loader_vk.dll does not export the FidelityFX API; frame generation is off.");
    return false;
  }

  // Which frame generation swapchain versions the loader offers on this GPU.
  VkDeviceContext device_context = {
      g_setup.device, runtime->app_physical_device, &RuntimeGetDeviceProcAddr};
  std::uint64_t count = 0u;
  ffxQueryDescGetVersions versions = {};
  versions.header.type = FFX_API_QUERY_DESC_TYPE_GET_VERSIONS;
  versions.createDescType = FFX_API_CREATE_CONTEXT_DESC_TYPE_FGSWAPCHAIN_VK;
  versions.device = &device_context;
  versions.outputCount = &count;
  DWORD fault = 0u;
  if (GuardedQuery(runtime->query, nullptr, &versions.header, &fault) == FFX_API_RETURN_OK
      && count > 0u && count < 16u) {
    std::vector<std::uint64_t> ids(count);
    std::vector<const char*> names(count, nullptr);
    versions.versionIds = ids.data();
    versions.versionNames = names.data();
    if (GuardedQuery(runtime->query, nullptr, &versions.header, &fault) == FFX_API_RETURN_OK) {
      std::string text;
      for (std::uint64_t i = 0u; i < count; ++i) {
        if (!text.empty()) text += ", ";
        text += names[i] != nullptr ? names[i] : "?";
      }
      LogInfo("frame generation swapchain versions offered: " + text);
    }
  }
  return true;
}

