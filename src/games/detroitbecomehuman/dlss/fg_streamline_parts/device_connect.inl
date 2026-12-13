// fg_streamline.cpp part: device preparation, hand-over, surfaces. Included at its original place in fg_streamline.cpp (rebuild Phase 5,
// Dec 13 2026: moved unchanged, in the same order; not a standalone header).

bool PrepareDevice(const ProbeContext& context, DeviceNeeds* needs) {
  *needs = {};
  if (g_probed.exchange(true, std::memory_order_acq_rel)) return false;
  if (context.instance == VK_NULL_HANDLE || context.physical_device == VK_NULL_HANDLE
      || context.get_instance_proc_addr == nullptr) {
    LogError("got no GPU to check; NVIDIA DLSS stays off.");
    SetStatus("NVIDIA DLSS: could not check this PC (see ReShade.log)");
    return false;
  }
  LogInfo(
      "chosen at startup ([renodx-preset1] FrameGeneration=2). Streamline is connected to the "
      "game's Vulkan device, and DLSS Frame Generation runs in gameplay (off in menus, pause and loading).");

  // NVIDIA's files, in the game folder.
  const std::filesystem::path folder = GameFolder();
  std::string missing;
  for (const wchar_t* name : kNvidiaFiles) {
    std::error_code error;
    if (!std::filesystem::is_regular_file(folder / name, error)) {
      if (!missing.empty()) missing += ", ";
      missing += Narrow(name);
    }
  }
  if (!missing.empty()) {
    LogError(std::format(
        "missing in the game folder ({}): {}. Copy them from bin\\x64 of NVIDIA's Streamline SDK "
        "(not the development folder). NVIDIA DLSS stays off.",
        Narrow(folder.wstring()),
        missing));
    SetStatus("NVIDIA DLSS: files missing in the game folder: " + missing);
    return false;
  }

  // NVIDIA's signatures (Streamline's check: signed, and also signed by NVIDIA).
  const auto signature_start = std::chrono::steady_clock::now();
  std::string signatures;
  bool interposer_signed = false;
  for (std::size_t i = 0u; i < kNvidiaFiles.size(); ++i) {
    const std::filesystem::path path = folder / kNvidiaFiles[i];
    const bool streamline = i < kStreamlineFileCount;
    const bool valid = streamline ? sl::security::verifyEmbeddedSignature(path.c_str())
                                  : HasValidSignature(path);
    if (i == 0u) interposer_signed = valid;
    if (!signatures.empty()) signatures += ", ";
    signatures += std::format("{} {}", Narrow(kNvidiaFiles[i]), valid ? "yes" : "NO");
  }
  const auto signature_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                std::chrono::steady_clock::now() - signature_start)
                                .count();
  LogInfo(std::format("signed by NVIDIA: {} (checked in {} ms)", signatures, signature_ms));
  if (!interposer_signed) {
    LogError("sl.interposer.dll is not correctly signed by NVIDIA, so it was not loaded. NVIDIA DLSS stays off.");
    SetStatus("NVIDIA DLSS: sl.interposer.dll is not signed by NVIDIA, so it was not loaded");
    return false;
  }

  // MFG Unlocker (Dec 13 2026, mfg.inl; [renodx-preset1] MfgUnlocker, off by default): before the interposer, so its
  // hooks see Streamline and NVIDIA's DLSS-G files load.
  LoadMfgUnlocker(folder);

  // Streamline's interposer, then its API.
  const std::filesystem::path interposer_path = folder / kNvidiaFiles[0];
  g_interposer = LoadLibraryExW(interposer_path.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
  if (g_interposer == nullptr) {
    LogError(std::format("could not load sl.interposer.dll (Windows error {}). NVIDIA DLSS stays off.", GetLastError()));
    SetStatus("NVIDIA DLSS: sl.interposer.dll could not be loaded (see ReShade.log)");
    return false;
  }
  Api& api = g_api;
  api.init = reinterpret_cast<PFun_slInit*>(GetProcAddress(g_interposer, "slInit"));
  api.shutdown = reinterpret_cast<PFun_slShutdown*>(GetProcAddress(g_interposer, "slShutdown"));
  api.is_supported =
      reinterpret_cast<PFun_slIsFeatureSupported*>(GetProcAddress(g_interposer, "slIsFeatureSupported"));
  api.requirements = reinterpret_cast<PFun_slGetFeatureRequirements*>(
      GetProcAddress(g_interposer, "slGetFeatureRequirements"));
  api.version =
      reinterpret_cast<PFun_slGetFeatureVersion*>(GetProcAddress(g_interposer, "slGetFeatureVersion"));
  api.set_vulkan_info =
      reinterpret_cast<PFun_slSetVulkanInfo*>(GetProcAddress(g_interposer, "slSetVulkanInfo"));
  api.is_loaded = reinterpret_cast<PFun_slIsFeatureLoaded*>(GetProcAddress(g_interposer, "slIsFeatureLoaded"));
  api.feature_function =
      reinterpret_cast<PFun_slGetFeatureFunction*>(GetProcAddress(g_interposer, "slGetFeatureFunction"));
  if (api.init == nullptr || api.shutdown == nullptr || api.is_supported == nullptr
      || api.requirements == nullptr || api.version == nullptr || api.set_vulkan_info == nullptr
      || api.is_loaded == nullptr || api.feature_function == nullptr) {
    LogError("sl.interposer.dll lacks Streamline's functions (wrong file?). NVIDIA DLSS stays off.");
    SetStatus("NVIDIA DLSS: sl.interposer.dll is not the expected Streamline file");
    return false;
  }

  // Manual hooking: Streamline hooks nothing by itself; the add-on decides what goes
  // through it. No over-the-air downloads.
  const std::wstring plugin_folder = folder.wstring();
  const wchar_t* plugin_paths[] = {plugin_folder.c_str()};
  const sl::Feature features[] = {sl::kFeatureDLSS_G, sl::kFeatureReflex, sl::kFeaturePCL};
  sl::Preferences preferences;
  preferences.showConsole = false;
  preferences.logLevel = sl::LogLevel::eDefault;
  preferences.pathsToPlugins = plugin_paths;
  preferences.numPathsToPlugins = 1u;
  preferences.pathToLogsAndData = nullptr;
  preferences.logMessageCallback = &OnStreamlineLog;
  preferences.flags = sl::PreferenceFlags::eDisableCLStateTracking | sl::PreferenceFlags::eUseManualHooking
                      | sl::PreferenceFlags::eUseFrameBasedResourceTagging;
  preferences.featuresToLoad = features;
  preferences.numFeaturesToLoad = static_cast<std::uint32_t>(std::size(features));
  preferences.applicationId = 0u;
  preferences.engine = sl::EngineType::eCustom;
  preferences.engineVersion = kEngineVersion;
  preferences.projectId = kProjectId;
  preferences.renderAPI = sl::RenderAPI::eVulkan;

  const auto init_start = std::chrono::steady_clock::now();
  DWORD fault = 0u;
  const sl::Result init = GuardedInit(api.init, preferences, &fault);
  const auto init_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                           std::chrono::steady_clock::now() - init_start)
                           .count();
  LogInfo(std::format("Streamline started: {} ({} ms){}", ResultName(init), init_ms, FaultText(fault)));
  if (init != sl::Result::eOk) {
    SetStatus(std::format("NVIDIA DLSS: Streamline did not start ({}; see ReShade.log)", ResultName(init)));
    return false;
  }
  g_shutdown = api.shutdown;
  g_initialized.store(true, std::memory_order_release);

  // The GPU and the game's device request.
  const GpuInfo gpu = ReadGpu(context);
  LogInfo(std::format(
      "GPU {} (driver {}), LUID {}", gpu.name.empty() ? std::string("unknown") : gpu.name,
      DriverText(gpu), gpu.luid_valid ? "valid" : "not reported"));
  LogInfo("queue families: " + QueueText(context));
  const std::vector<std::string> requested = RequestedDeviceExtensions(context.create_info);
  const std::vector<std::string> supported = SupportedDeviceExtensions(context);
  const std::vector<std::string> instance_extensions = SplitWords(context.instance_extensions);
  LogInfo(std::format(
      "the game's device request: {} extensions ({} available on the GPU); its instance: {} "
      "extensions",
      requested.size(),
      supported.size(),
      instance_extensions.empty() ? std::string("unknown") : std::to_string(instance_extensions.size())));

  sl::AdapterInfo adapter;
  std::array<std::uint8_t, VK_LUID_SIZE> luid = gpu.luid;
  if (gpu.luid_valid) {
    adapter.deviceLUID = luid.data();
    adapter.deviceLUIDSizeInBytes = static_cast<std::uint32_t>(luid.size());
  }
  std::string unhandled;
  std::string unsupported;
  const sl::Result frame_generation = ReportFeature(
      api, sl::kFeatureDLSS_G, "DLSS Frame Generation", adapter, requested, supported, instance_extensions,
      needs, &unhandled, &unsupported);
  const sl::Result reflex = ReportFeature(
      api, sl::kFeatureReflex, "Reflex", adapter, requested, supported, instance_extensions, needs, &unhandled,
      &unsupported);
  (void)ReportFeature(
      api, sl::kFeaturePCL, "PC Latency", adapter, requested, supported, instance_extensions, needs, &unhandled,
      &unsupported);

  // Streamline's own baseline (what its vkCreateDevice adds for every integration):
  // timeline semaphores, descriptor indexing, buffer device address, push descriptors,
  // and synchronization2 when optical flow runs natively.
  needs->timeline_semaphore = true;
  needs->descriptor_indexing = true;
  needs->buffer_device_address = true;
  AddExtension(&needs->device_extensions, VK_KHR_TIMELINE_SEMAPHORE_EXTENSION_NAME);
  AddExtension(&needs->device_extensions, VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME);
  if (needs->optical_flow) needs->synchronization2 = true;

  std::string refusal;
  if (frame_generation != sl::Result::eOk) {
    refusal = SupportStatus(frame_generation);
  } else if (reflex != sl::Result::eOk) {
    refusal = std::format("NVIDIA DLSS needs NVIDIA Reflex, which is not available here ({})", ResultName(reflex));
  } else if (!unsupported.empty()) {
    refusal = "NVIDIA DLSS needs device extensions this GPU lacks: " + unsupported;
  } else if (!unhandled.empty()) {
    refusal = "NVIDIA DLSS needs Vulkan features the mod cannot switch on yet: " + unhandled;
  } else if (context.instance_api_version < VK_API_VERSION_1_3) {
    refusal = "NVIDIA DLSS needs the game's Vulkan instance at version 1.3, and it could not be raised";
  }
  if (!refusal.empty()) {
    LogWarning(refusal + "; NVIDIA DLSS stays off.");
    SetStatus(refusal);
    *needs = {};
    return false;
  }
  needs->attach = true;
  std::string extensions;
  for (const auto& extension : needs->device_extensions) {
    if (!extensions.empty()) extensions += ", ";
    extensions += extension;
  }
  LogInfo(std::format(
      "the device gets: extensions {}; features: timeline semaphores, descriptor indexing, buffer device "
      "address{}{}; queues: graphics {}, compute {}, optical flow {}.",
      extensions,
      needs->synchronization2 ? ", synchronization2" : "",
      needs->optical_flow ? ", optical flow" : "",
      needs->graphics_queues,
      needs->compute_queues,
      needs->optical_flow_queues));
  SetStatus("NVIDIA DLSS: connecting to the game's device");
  return true;
}

// The device is handed over at the game's first swapchain, not inside vkCreateDevice:
// until vkCreateDevice has returned to the game, the Vulkan loader has not finished its
// own setup of the device, and NVIDIA's NGX (started by Streamline) looks up every
// device function through the loader, getting none (it then crashed inside Streamline).
// Streamline's own vkCreateDevice also hands the device over only after it was created.
namespace {

std::mutex g_attach_mutex;
AttachInfo g_attach = {};
bool g_attach_pending = false;

// After the device is connected: Streamline's swapchain and surface entries (its
// interposer's exports), written before g_connected is set.
std::atomic<bool> g_connected{false};
SwapchainFunctions g_swapchain_functions = {};
PfnCreateWin32Surface g_streamline_create_surface = nullptr;
PfnDestroySurface g_streamline_destroy_surface = nullptr;

// Per-frame functions (step 4), written before g_connected is set. The feature ones come
// from slGetFeatureFunction (the headers' inline helpers would need sl.interposer.lib).
struct FrameApi {
  PFun_slGetNewFrameToken* new_frame_token = nullptr;
  PFun_slSetConstants* set_constants = nullptr;
  PFun_slSetTagForFrame* set_tag_for_frame = nullptr;
  PFun_slDLSSGSetOptions* dlssg_set_options = nullptr;
  PFun_slDLSSGGetState* dlssg_get_state = nullptr;
  PFun_slReflexSetOptions* reflex_set_options = nullptr;
  PFun_slReflexSleep* reflex_sleep = nullptr;
  PFun_slPCLSetMarker* pcl_set_marker = nullptr;
};
FrameApi g_frame_api;

// Surfaces made through Streamline (it knows their window).
std::mutex g_surface_mutex;
std::vector<VkSurfaceKHR> g_streamline_surfaces;
thread_local bool g_in_surface_call = false;  // Streamline calling back into the hooks
std::atomic<std::uintptr_t> g_window{0u};     // the game's window (its last surface's)

void RememberWindow(const void* create_info) {
  const auto* info = static_cast<const VkWin32SurfaceCreateInfoKHR*>(create_info);
  if (info != nullptr && info->sType == VK_STRUCTURE_TYPE_WIN32_SURFACE_CREATE_INFO_KHR && info->hwnd != nullptr) {
    g_window.store(reinterpret_cast<std::uintptr_t>(info->hwnd), std::memory_order_release);
  }
}

void ConnectLocked(const AttachInfo& info);

}  // namespace

void AttachDevice(const AttachInfo& info) {
  if (!g_initialized.load(std::memory_order_acquire) || g_api.set_vulkan_info == nullptr) return;
  {
    const std::lock_guard lock(g_attach_mutex);
    g_attach = info;
    g_attach_pending = true;
  }
  LogInfo("the device is handed to Streamline at the game's first swapchain (after the Vulkan loader has set it up).");
  SetStatus("NVIDIA DLSS: waiting for the game's first swapchain");
}

void ConnectDevice() {
  const std::lock_guard lock(g_attach_mutex);
  if (!g_attach_pending) return;
  g_attach_pending = false;
  ConnectLocked(g_attach);
}

namespace {

void ConnectLocked(const AttachInfo& info) {
  if (!g_initialized.load(std::memory_order_acquire)) return;
  if (info.device == VK_NULL_HANDLE || info.app_physical_device == VK_NULL_HANDLE
      || info.get_device_proc_addr == nullptr) {
    LogError(std::format(
        "could not hand the device to Streamline (device {}, GPU handle {}, routed functions {}); NVIDIA DLSS stays off.",
        info.device != VK_NULL_HANDLE ? "ok" : "missing",
        info.app_physical_device != VK_NULL_HANDLE ? "ok" : "missing",
        info.get_device_proc_addr != nullptr ? "ok" : "missing"));
    SetStatus("NVIDIA DLSS: could not connect to the game's device (see ReShade.log)");
    return;
  }

  // Streamline's vulkan-1.dll lookups, routed below ReShade (see above).
  g_vulkan_loader = GetModuleHandleW(L"vulkan-1.dll");
  g_routed_device_proc_addr = info.get_device_proc_addr;
  g_loader_get_instance_proc_addr =
      g_vulkan_loader != nullptr
          ? reinterpret_cast<PFN_vkGetInstanceProcAddr>(
                reinterpret_cast<void*>(GetProcAddress(g_vulkan_loader, "vkGetInstanceProcAddr")))
          : nullptr;
  g_reshade_create_surface = info.reshade_create_surface;
  g_reshade_destroy_surface = info.reshade_destroy_surface;
  std::string routes;
  for (std::size_t i = 0u; i < kStreamlineFileCount; ++i) {
    const HMODULE module = i == 0u ? g_interposer : GetModuleHandleW(kNvidiaFiles[i]);
    if (module == nullptr) continue;
    const std::uint32_t patched = RouteGetProcAddress(module);
    if (!routes.empty()) routes += ", ";
    routes += std::format("{} {}", Narrow(kNvidiaFiles[i]), patched);
  }
  LogInfo(std::format(
      "Streamline's GetProcAddress imports pointed at the add-on (in memory only): {}.", routes));

  sl::VulkanInfo vulkan;
  vulkan.device = info.device;
  vulkan.instance = info.instance;
  vulkan.physicalDevice = info.app_physical_device;
  vulkan.graphicsQueueFamily = info.graphics_family;
  vulkan.graphicsQueueIndex = info.graphics_index;
  vulkan.graphicsQueueCreateFlags = info.graphics_flags;
  vulkan.computeQueueFamily = info.compute_family;
  vulkan.computeQueueIndex = info.compute_index;
  vulkan.computeQueueCreateFlags = info.compute_flags;
  vulkan.opticalFlowQueueFamily = info.optical_flow_family;
  vulkan.opticalFlowQueueIndex = info.optical_flow_index;
  vulkan.opticalFlowQueueCreateFlags = info.optical_flow_flags;
  vulkan.useNativeOpticalFlowMode = info.native_optical_flow;

  const auto start = std::chrono::steady_clock::now();
  DWORD fault = 0u;
  const sl::Result result = GuardedSetVulkanInfo(g_api.set_vulkan_info, vulkan, &fault);
  const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                              std::chrono::steady_clock::now() - start)
                              .count();
  LogInfo(std::format(
      "device handed to Streamline: {} ({} ms){}; queues graphics f{}i{}, compute f{}i{}+, optical flow f{}i{} "
      "({}); Streamline asked for vkGetDeviceProcAddr through the add-on {} time(s).",
      ResultName(result),
      elapsed_ms,
      FaultText(fault),
      info.graphics_family,
      info.graphics_index,
      info.compute_family,
      info.compute_index,
      info.optical_flow_family,
      info.optical_flow_index,
      info.native_optical_flow ? "native" : "interop",
      g_routed_lookups.load(std::memory_order_relaxed)));
  if (result != sl::Result::eOk) {
    SetStatus(std::format("NVIDIA DLSS: Streamline refused the game's device ({}; see ReShade.log)", ResultName(result)));
    return;
  }

  // What is ready now that the device is set.
  std::string loaded_text;
  for (const auto& [feature, name] : {std::pair{sl::kFeatureDLSS_G, "DLSS Frame Generation"},
                                      std::pair{sl::kFeatureReflex, "Reflex"},
                                      std::pair{sl::kFeaturePCL, "PC Latency"}}) {
    bool loaded = false;
    fault = 0u;
    const sl::Result read = GuardedIsLoaded(g_api.is_loaded, feature, &loaded, &fault);
    if (!loaded_text.empty()) loaded_text += ", ";
    loaded_text += std::format(
        "{} {}", name, read == sl::Result::eOk ? (loaded ? "loaded" : "not loaded") : ResultName(read));
  }
  void* get_state = nullptr;
  fault = 0u;
  const sl::Result function =
      GuardedFeatureFunction(g_api.feature_function, sl::kFeatureDLSS_G, "slDLSSGGetState", &get_state, &fault);
  sl::FeatureVersion version;
  fault = 0u;
  const bool have_version =
      GuardedVersion(g_api.version, sl::kFeatureDLSS_G, &version, &fault) == sl::Result::eOk;
  LogInfo(std::format(
      "after attaching: {}; DLSS-G functions {}; NGX {}.",
      loaded_text,
      function == sl::Result::eOk && get_state != nullptr ? "available" : ResultName(function),
      have_version ? VersionText(version.versionNGX) : std::string("unknown")));

  // Streamline's swapchain and surface entries, for the game's next surfaces and its
  // HDR swapchain.
  const auto entry = [](const char* name) { return reinterpret_cast<void*>(GetProcAddress(g_interposer, name)); };
  g_swapchain_functions.create = reinterpret_cast<PFN_vkCreateSwapchainKHR>(entry("vkCreateSwapchainKHR"));
  g_swapchain_functions.destroy = reinterpret_cast<PFN_vkDestroySwapchainKHR>(entry("vkDestroySwapchainKHR"));
  g_swapchain_functions.get_images = reinterpret_cast<PFN_vkGetSwapchainImagesKHR>(entry("vkGetSwapchainImagesKHR"));
  g_swapchain_functions.acquire = reinterpret_cast<PFN_vkAcquireNextImageKHR>(entry("vkAcquireNextImageKHR"));
  g_swapchain_functions.present = reinterpret_cast<PFN_vkQueuePresentKHR>(entry("vkQueuePresentKHR"));
  g_swapchain_functions.device_wait_idle = reinterpret_cast<PFN_vkDeviceWaitIdle>(entry("vkDeviceWaitIdle"));
  g_streamline_create_surface = reinterpret_cast<PfnCreateWin32Surface>(entry("vkCreateWin32SurfaceKHR"));
  g_streamline_destroy_surface = reinterpret_cast<PfnDestroySurface>(entry("vkDestroySurfaceKHR"));
  const bool complete = g_swapchain_functions.create != nullptr && g_swapchain_functions.destroy != nullptr
                        && g_swapchain_functions.get_images != nullptr && g_swapchain_functions.acquire != nullptr
                        && g_swapchain_functions.present != nullptr
                        && g_swapchain_functions.device_wait_idle != nullptr
                        && g_streamline_create_surface != nullptr && g_streamline_destroy_surface != nullptr
                        && g_reshade_create_surface != nullptr && g_reshade_destroy_surface != nullptr;
  if (!complete) {
    LogError(std::format(
        "Streamline's swapchain or surface functions are missing (ReShade's surface functions {}); the game's "
        "swapchains stay normal.",
        g_reshade_create_surface != nullptr && g_reshade_destroy_surface != nullptr ? "found" : "missing"));
    SetStatus("NVIDIA DLSS: connected, but Streamline's swapchain functions are missing (see ReShade.log)");
    return;
  }

  // Per-frame functions: frame tokens, constants and tags (the interposer's exports),
  // then DLSS-G, Reflex and PC Latency (each plugin's, through slGetFeatureFunction).
  g_frame_api.new_frame_token = reinterpret_cast<PFun_slGetNewFrameToken*>(entry("slGetNewFrameToken"));
  g_frame_api.set_constants = reinterpret_cast<PFun_slSetConstants*>(entry("slSetConstants"));
  g_frame_api.set_tag_for_frame = reinterpret_cast<PFun_slSetTagForFrame*>(entry("slSetTagForFrame"));
  const auto feature_function = [](sl::Feature feature, const char* name) {
    void* function = nullptr;
    DWORD feature_fault = 0u;
    const sl::Result read = GuardedFeatureFunction(g_api.feature_function, feature, name, &function, &feature_fault);
    if (read != sl::Result::eOk || function == nullptr) {
      LogWarning(std::format("{} is not available: {}{}", name, ResultName(read), FaultText(feature_fault)));
      return static_cast<void*>(nullptr);
    }
    return function;
  };
  g_frame_api.dlssg_set_options =
      reinterpret_cast<PFun_slDLSSGSetOptions*>(feature_function(sl::kFeatureDLSS_G, "slDLSSGSetOptions"));
  g_frame_api.dlssg_get_state =
      reinterpret_cast<PFun_slDLSSGGetState*>(feature_function(sl::kFeatureDLSS_G, "slDLSSGGetState"));
  g_frame_api.reflex_set_options =
      reinterpret_cast<PFun_slReflexSetOptions*>(feature_function(sl::kFeatureReflex, "slReflexSetOptions"));
  g_frame_api.reflex_sleep = reinterpret_cast<PFun_slReflexSleep*>(feature_function(sl::kFeatureReflex, "slReflexSleep"));
  g_frame_api.pcl_set_marker = reinterpret_cast<PFun_slPCLSetMarker*>(feature_function(sl::kFeaturePCL, "slPCLSetMarker"));
  LogInfo(std::format(
      "per-frame functions: frame tokens {}, constants {}, tags {}, DLSS-G options {} / state {}, Reflex options {} / "
      "sleep {}, PC Latency markers {}.",
      g_frame_api.new_frame_token != nullptr ? "yes" : "NO",
      g_frame_api.set_constants != nullptr ? "yes" : "NO",
      g_frame_api.set_tag_for_frame != nullptr ? "yes" : "NO",
      g_frame_api.dlssg_set_options != nullptr ? "yes" : "NO",
      g_frame_api.dlssg_get_state != nullptr ? "yes" : "NO",
      g_frame_api.reflex_set_options != nullptr ? "yes" : "NO",
      g_frame_api.reflex_sleep != nullptr ? "yes" : "NO",
      g_frame_api.pcl_set_marker != nullptr ? "yes" : "NO"));
  g_connected.store(true, std::memory_order_release);
  LogInfo(
      "connected. From now on the game's window surfaces are made through Streamline, and its HDR swapchain "
      "goes through Streamline's; DLSS Frame Generation switches on in gameplay.");
  SetStatus("NVIDIA DLSS is connected; it starts in gameplay");
}

}  // namespace

void CancelDevice(const std::string& reason) {
  LogWarning(reason + "; NVIDIA DLSS stays off.");
  SetStatus("NVIDIA DLSS: " + reason);
}

VkResult CreateWin32Surface(
    VkInstance instance,
    const void* create_info,
    const VkAllocationCallbacks* allocator,
    VkSurfaceKHR* surface,
    PfnCreateWin32Surface reshade_function) {
  if (!g_in_surface_call) RememberWindow(create_info);
  if (g_in_surface_call || !g_connected.load(std::memory_order_acquire) || g_streamline_create_surface == nullptr) {
    return reshade_function != nullptr ? reshade_function(instance, create_info, allocator, surface)
                                       : VK_ERROR_INITIALIZATION_FAILED;
  }
  g_in_surface_call = true;
  const VkResult result = g_streamline_create_surface(instance, create_info, allocator, surface);
  g_in_surface_call = false;
  if (result == VK_SUCCESS && surface != nullptr && *surface != VK_NULL_HANDLE) {
    std::size_t count = 0u;
    {
      const std::lock_guard lock(g_surface_mutex);
      g_streamline_surfaces.push_back(*surface);
      count = g_streamline_surfaces.size();
    }
    static std::atomic<std::uint32_t> logged{0u};
    if (logged.fetch_add(1u, std::memory_order_relaxed) < 4u) {
      LogInfo(std::format(
          "window surface 0x{:X} made through Streamline, which records its window ({} such surface(s) alive).",
          reinterpret_cast<std::uintptr_t>(*surface),
          count));
    }
  } else if (result != VK_SUCCESS) {
    LogWarning(std::format("Streamline could not make a window surface (result {}).", static_cast<int>(result)));
  }
  return result;
}

void DestroySurface(
    VkInstance instance, VkSurfaceKHR surface, const VkAllocationCallbacks* allocator, PfnDestroySurface reshade_function) {
  bool known = false;
  if (surface != VK_NULL_HANDLE) {
    const std::lock_guard lock(g_surface_mutex);
    const auto found = std::find(g_streamline_surfaces.begin(), g_streamline_surfaces.end(), surface);
    if (found != g_streamline_surfaces.end()) {
      g_streamline_surfaces.erase(found);
      known = true;
    }
  }
  if (known && !g_in_surface_call && g_streamline_destroy_surface != nullptr) {
    g_in_surface_call = true;
    g_streamline_destroy_surface(instance, surface, allocator);
    g_in_surface_call = false;
    return;
  }
  if (reshade_function != nullptr) reshade_function(instance, surface, allocator);
}

bool IsStreamlineSurface(VkSurfaceKHR surface) {
  if (surface == VK_NULL_HANDLE || !g_connected.load(std::memory_order_acquire)) return false;
  const std::lock_guard lock(g_surface_mutex);
  return std::find(g_streamline_surfaces.begin(), g_streamline_surfaces.end(), surface) != g_streamline_surfaces.end();
}

bool GetSwapchainFunctions(SwapchainFunctions* out) {
  if (!g_connected.load(std::memory_order_acquire)) return false;
  if (out != nullptr) *out = g_swapchain_functions;
  return true;
}

