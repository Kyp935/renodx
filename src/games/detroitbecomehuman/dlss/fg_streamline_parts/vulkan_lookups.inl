// fg_streamline.cpp part: Streamline's Vulkan lookups. Included at its original place in fg_streamline.cpp (rebuild Phase 5,
// Dec 13 2026: moved unchanged, in the same order; not a standalone header).
// ---- Streamline's Vulkan lookups -----------------------------------------------------------
// Streamline loads vulkan-1.dll and asks it for vkGetDeviceProcAddr; everything it calls
// on the device comes from there. That would enter the layer chain at the top (ReShade,
// then the add-on's own entries below it, which hand the game's swapchain to Streamline:
// a loop). So Streamline's GetProcAddress import is pointed here, in memory only, and its
// vkGetDeviceProcAddr is the layer below ReShade (fg_swapchain::StreamlineDeviceProcAddr).

HMODULE g_vulkan_loader = nullptr;
PFN_vkGetDeviceProcAddr g_routed_device_proc_addr = nullptr;  // set before the patch
std::atomic<std::uint32_t> g_routed_lookups{0u};

// Streamline's instance-level lookups stay on vulkan-1.dll (the application-level
// handles it is given need the loader), except the two window surface functions: the
// game's surface calls come to Streamline from the add-on's own hooks above ReShade
// (vulkan_layer.cpp), so Streamline must pass them on to ReShade's functions, not to the
// loader's (which would come back to those hooks).
PFN_vkGetInstanceProcAddr g_loader_get_instance_proc_addr = nullptr;
PFN_vkVoidFunction g_reshade_create_surface = nullptr;
PFN_vkVoidFunction g_reshade_destroy_surface = nullptr;
std::atomic<std::uint32_t> g_routed_instance_lookups{0u};

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL SlGetInstanceProcAddr(VkInstance instance, const char* name) {
  if (name == nullptr) return nullptr;
  if (std::strcmp(name, "vkGetInstanceProcAddr") == 0) {
    return reinterpret_cast<PFN_vkVoidFunction>(&SlGetInstanceProcAddr);
  }
  if (std::strcmp(name, "vkCreateWin32SurfaceKHR") == 0 && g_reshade_create_surface != nullptr) {
    g_routed_instance_lookups.fetch_add(1u, std::memory_order_relaxed);
    return g_reshade_create_surface;
  }
  if (std::strcmp(name, "vkDestroySurfaceKHR") == 0 && g_reshade_destroy_surface != nullptr) {
    g_routed_instance_lookups.fetch_add(1u, std::memory_order_relaxed);
    return g_reshade_destroy_surface;
  }
  return g_loader_get_instance_proc_addr != nullptr ? g_loader_get_instance_proc_addr(instance, name) : nullptr;
}

FARPROC WINAPI StreamlineGetProcAddress(HMODULE module, LPCSTR name) {
  if (module != nullptr && module == g_vulkan_loader && name != nullptr
      && (reinterpret_cast<std::uintptr_t>(name) >> 16u) != 0u) {
    if (g_routed_device_proc_addr != nullptr && std::strcmp(name, "vkGetDeviceProcAddr") == 0) {
      g_routed_lookups.fetch_add(1u, std::memory_order_relaxed);
      return reinterpret_cast<FARPROC>(reinterpret_cast<void*>(g_routed_device_proc_addr));
    }
    if (g_loader_get_instance_proc_addr != nullptr && std::strcmp(name, "vkGetInstanceProcAddr") == 0) {
      return reinterpret_cast<FARPROC>(reinterpret_cast<void*>(&SlGetInstanceProcAddr));
    }
  }
  return GetProcAddress(module, name);
}

// Points `module`'s GetProcAddress imports at StreamlineGetProcAddress. Returns how many.
std::uint32_t RouteGetProcAddress(HMODULE module) {
  if (module == nullptr) return 0u;
  auto* const base = reinterpret_cast<std::uint8_t*>(module);
  const auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
  if (dos->e_magic != IMAGE_DOS_SIGNATURE) return 0u;
  const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(base + dos->e_lfanew);
  if (nt->Signature != IMAGE_NT_SIGNATURE || nt->OptionalHeader.Magic != IMAGE_NT_OPTIONAL_HDR64_MAGIC) {
    return 0u;
  }
  const auto& directory = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_IMPORT];
  if (directory.VirtualAddress == 0u) return 0u;
  std::uint32_t patched = 0u;
  for (auto* descriptor = reinterpret_cast<IMAGE_IMPORT_DESCRIPTOR*>(base + directory.VirtualAddress);
       descriptor->Name != 0u;
       ++descriptor) {
    if (descriptor->OriginalFirstThunk == 0u) continue;  // names not available
    auto* names = reinterpret_cast<IMAGE_THUNK_DATA64*>(base + descriptor->OriginalFirstThunk);
    auto* addresses = reinterpret_cast<IMAGE_THUNK_DATA64*>(base + descriptor->FirstThunk);
    for (; names->u1.AddressOfData != 0u; ++names, ++addresses) {
      if (IMAGE_SNAP_BY_ORDINAL64(names->u1.Ordinal)) continue;
      const auto* by_name = reinterpret_cast<const IMAGE_IMPORT_BY_NAME*>(base + names->u1.AddressOfData);
      if (std::strcmp(reinterpret_cast<const char*>(by_name->Name), "GetProcAddress") != 0) continue;
      DWORD old_protection = 0u;
      if (VirtualProtect(&addresses->u1.Function, sizeof(addresses->u1.Function), PAGE_READWRITE, &old_protection)
          == FALSE) {
        continue;
      }
      addresses->u1.Function = reinterpret_cast<ULONGLONG>(&StreamlineGetProcAddress);
      (void)VirtualProtect(&addresses->u1.Function, sizeof(addresses->u1.Function), old_protection, &old_protection);
      ++patched;
    }
  }
  return patched;
}

std::filesystem::path GameFolder() {
  std::vector<wchar_t> buffer(1024u);
  const DWORD length = GetModuleFileNameW(nullptr, buffer.data(), static_cast<DWORD>(buffer.size()));
  if (length == 0u || length >= buffer.size() - 1u) return {};
  return std::filesystem::path(std::wstring(buffer.data(), length)).parent_path();
}

std::string JoinNames(const char* const* names, std::uint32_t count) {
  if (names == nullptr || count == 0u) return "none";
  std::string text;
  for (std::uint32_t i = 0u; i < count; ++i) {
    if (names[i] == nullptr) continue;
    if (!text.empty()) text += ", ";
    text += names[i];
  }
  return text.empty() ? std::string("none") : text;
}

std::string VersionText(const sl::Version& version) {
  return version ? version.toStr() : std::string("unknown");
}

std::string FlagsText(sl::FeatureRequirementFlags flags) {
  const auto bits = static_cast<std::uint32_t>(flags);
  const auto has = [bits](sl::FeatureRequirementFlags flag) {
    return (bits & static_cast<std::uint32_t>(flag)) != 0u;
  };
  return std::format(
      "Vulkan {}, D3D12 {}, needs hardware-accelerated GPU scheduling {}, needs VSync off {}",
      has(sl::FeatureRequirementFlags::eVulkanSupported) ? "yes" : "no",
      has(sl::FeatureRequirementFlags::eD3D12Supported) ? "yes" : "no",
      has(sl::FeatureRequirementFlags::eHardwareSchedulingRequired) ? "yes" : "no",
      has(sl::FeatureRequirementFlags::eVSyncOffRequired) ? "yes" : "no");
}

std::vector<std::string> SplitWords(const std::string* text) {
  std::vector<std::string> words;
  if (text == nullptr) return words;
  std::size_t start = 0u;
  while (start < text->size()) {
    const std::size_t end = text->find(' ', start);
    const std::size_t stop = end == std::string::npos ? text->size() : end;
    if (stop > start) words.emplace_back(text->substr(start, stop - start));
    start = stop + 1u;
  }
  return words;
}

bool Contains(const std::vector<std::string>& list, const char* name) {
  return name != nullptr && std::find(list.begin(), list.end(), std::string(name)) != list.end();
}

std::string QueueFlagsText(VkQueueFlags flags) {
  std::string text;
  const auto add = [&text](const char* name) {
    if (!text.empty()) text += "+";
    text += name;
  };
  if ((flags & VK_QUEUE_GRAPHICS_BIT) != 0u) add("graphics");
  if ((flags & VK_QUEUE_COMPUTE_BIT) != 0u) add("compute");
  if ((flags & VK_QUEUE_TRANSFER_BIT) != 0u) add("transfer");
  if ((flags & VK_QUEUE_VIDEO_DECODE_BIT_KHR) != 0u) add("video decode");
  if ((flags & VK_QUEUE_VIDEO_ENCODE_BIT_KHR) != 0u) add("video encode");
  if ((flags & VK_QUEUE_OPTICAL_FLOW_BIT_NV) != 0u) add("optical flow");
  return text.empty() ? std::string("none") : text;
}

// The GPU's name, driver and LUID (Streamline identifies the GPU by its LUID).
struct GpuInfo {
  bool luid_valid = false;
  std::array<std::uint8_t, VK_LUID_SIZE> luid = {};
  std::string name;
  std::uint32_t vendor = 0u;
  std::uint32_t driver_version = 0u;
};

GpuInfo ReadGpu(const ProbeContext& context) {
  GpuInfo gpu;
  auto get_properties2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
      context.get_instance_proc_addr(context.instance, "vkGetPhysicalDeviceProperties2"));
  if (get_properties2 == nullptr) {
    get_properties2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
        context.get_instance_proc_addr(context.instance, "vkGetPhysicalDeviceProperties2KHR"));
  }
  if (get_properties2 == nullptr) return gpu;
  VkPhysicalDeviceIDProperties id = {};
  id.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES;
  VkPhysicalDeviceProperties2 properties = {};
  properties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
  properties.pNext = &id;
  get_properties2(context.physical_device, &properties);
  gpu.name = properties.properties.deviceName;
  gpu.vendor = properties.properties.vendorID;
  gpu.driver_version = properties.properties.driverVersion;
  gpu.luid_valid = id.deviceLUIDValid != VK_FALSE;
  std::memcpy(gpu.luid.data(), id.deviceLUID, gpu.luid.size());
  return gpu;
}

std::string DriverText(const GpuInfo& gpu) {
  if (gpu.vendor == 0x10DEu) {  // NVIDIA's encoding: 10 bits major, 8 bits minor
    return std::format("{}.{:02}", gpu.driver_version >> 22u, (gpu.driver_version >> 14u) & 0xFFu);
  }
  return std::format("0x{:08X}", gpu.driver_version);
}

std::vector<std::string> SupportedDeviceExtensions(const ProbeContext& context) {
  std::vector<std::string> names;
  const auto enumerate = reinterpret_cast<PFN_vkEnumerateDeviceExtensionProperties>(
      context.get_instance_proc_addr(context.instance, "vkEnumerateDeviceExtensionProperties"));
  if (enumerate == nullptr) return names;
  std::uint32_t count = 0u;
  if (enumerate(context.physical_device, nullptr, &count, nullptr) != VK_SUCCESS || count == 0u) {
    return names;
  }
  std::vector<VkExtensionProperties> properties(count);
  if (enumerate(context.physical_device, nullptr, &count, properties.data()) < 0) return names;
  properties.resize(count);
  for (const auto& property : properties) names.emplace_back(property.extensionName);
  return names;
}

std::vector<std::string> RequestedDeviceExtensions(const VkDeviceCreateInfo* info) {
  std::vector<std::string> names;
  if (info == nullptr || info->ppEnabledExtensionNames == nullptr) return names;
  for (std::uint32_t i = 0u; i < info->enabledExtensionCount; ++i) {
    if (info->ppEnabledExtensionNames[i] != nullptr) names.emplace_back(info->ppEnabledExtensionNames[i]);
  }
  return names;
}

// "f0 graphics+compute+transfer: the game asks for 16 of 16; ..."
std::string QueueText(const ProbeContext& context) {
  const auto get_families = reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(
      context.get_instance_proc_addr(context.instance, "vkGetPhysicalDeviceQueueFamilyProperties"));
  if (get_families == nullptr) return "unknown";
  std::uint32_t count = 0u;
  get_families(context.physical_device, &count, nullptr);
  std::vector<VkQueueFamilyProperties> families(count);
  get_families(context.physical_device, &count, families.data());
  families.resize(count);
  std::vector<std::uint32_t> asked(families.size(), 0u);
  if (context.create_info != nullptr && context.create_info->pQueueCreateInfos != nullptr) {
    for (std::uint32_t i = 0u; i < context.create_info->queueCreateInfoCount; ++i) {
      const auto& info = context.create_info->pQueueCreateInfos[i];
      if (info.queueFamilyIndex < asked.size()) asked[info.queueFamilyIndex] += info.queueCount;
    }
  }
  std::string text;
  for (std::size_t family = 0u; family < families.size(); ++family) {
    if (!text.empty()) text += "; ";
    text += std::format(
        "f{} {}: the game asks for {} of {}",
        family,
        QueueFlagsText(families[family].queueFlags),
        asked[family],
        families[family].queueCount);
  }
  return text.empty() ? std::string("none") : text;
}

// What the overlay says for the support check's result.
std::string SupportStatus(sl::Result result) {
  switch (result) {
    case sl::Result::eOk:
      return "NVIDIA DLSS can run on this PC";
    case sl::Result::eErrorOSDisabledHWS:
      return "NVIDIA DLSS needs Hardware-accelerated GPU scheduling on (Windows Settings > "
             "System > Display > Graphics), then a PC restart";
    case sl::Result::eErrorDriverOutOfDate:
      return "NVIDIA DLSS needs a newer NVIDIA driver";
    case sl::Result::eErrorOSOutOfDate:
      return "NVIDIA DLSS needs a newer Windows (10 version 2004 or later)";
    case sl::Result::eErrorNoSupportedAdapterFound:
    case sl::Result::eErrorAdapterNotSupported:
      return "NVIDIA DLSS frame generation needs an RTX 40 or 50 series GPU";
    default:
      return std::format("NVIDIA DLSS is not available ({}; see ReShade.log)", ResultName(result));
  }
}

struct Api {
  PFun_slInit* init = nullptr;
  PFun_slShutdown* shutdown = nullptr;
  PFun_slIsFeatureSupported* is_supported = nullptr;
  PFun_slGetFeatureRequirements* requirements = nullptr;
  PFun_slGetFeatureVersion* version = nullptr;
  PFun_slSetVulkanInfo* set_vulkan_info = nullptr;
  PFun_slIsFeatureLoaded* is_loaded = nullptr;
  PFun_slGetFeatureFunction* feature_function = nullptr;
};
Api g_api;  // written in PrepareDevice, before the device exists

void AddExtension(std::vector<std::string>* list, const char* name) {
  if (name == nullptr || *name == '\0') return;
  if (std::find(list->begin(), list->end(), std::string(name)) == list->end()) list->emplace_back(name);
}

// Streamline's Vulkan 1.2 / 1.3 feature names that the add-on can switch on. Others are
// collected in `unhandled`.
void AddFeatureNames(const char* const* names, std::uint32_t count, DeviceNeeds* needs, std::string* unhandled) {
  if (names == nullptr) return;
  for (std::uint32_t i = 0u; i < count; ++i) {
    const char* name = names[i];
    if (name == nullptr) continue;
    const std::string_view feature(name);
    if (feature == "timelineSemaphore") {
      needs->timeline_semaphore = true;
    } else if (feature == "descriptorIndexing") {
      needs->descriptor_indexing = true;
    } else if (feature == "bufferDeviceAddress") {
      needs->buffer_device_address = true;
    } else if (feature == "synchronization2") {
      needs->synchronization2 = true;
    } else {
      if (!unhandled->empty()) *unhandled += ", ";
      *unhandled += name;
    }
  }
}

// Support, requirements and version of one feature, logged, and its needs added to
// `needs`. Returns the support result.
sl::Result ReportFeature(
    const Api& api,
    sl::Feature feature,
    const char* name,
    const sl::AdapterInfo& adapter,
    const std::vector<std::string>& requested_extensions,
    const std::vector<std::string>& supported_extensions,
    const std::vector<std::string>& instance_extensions,
    DeviceNeeds* needs,
    std::string* unhandled,
    std::string* unsupported_extensions) {
  DWORD fault = 0u;
  const sl::Result supported = GuardedIsSupported(api.is_supported, feature, adapter, &fault);
  LogInfo(std::format("{}: supported on this GPU: {}{}", name, ResultName(supported), FaultText(fault)));

  sl::FeatureRequirements requirements;
  fault = 0u;
  const sl::Result read = GuardedRequirements(api.requirements, feature, &requirements, &fault);
  if (read != sl::Result::eOk) {
    LogWarning(std::format("{}: requirements not available: {}{}", name, ResultName(read), FaultText(fault)));
  } else {
    LogInfo(std::format(
        "{}: {}; Windows {} (needs {}), driver {} (needs {}); queues it needs: graphics {}, "
        "compute {}, optical flow {}; viewports up to {}; CPU threads {}; resources to tag: {}",
        name,
        FlagsText(requirements.flags),
        VersionText(requirements.osVersionDetected),
        VersionText(requirements.osVersionRequired),
        VersionText(requirements.driverVersionDetected),
        VersionText(requirements.driverVersionRequired),
        requirements.vkNumGraphicsQueuesRequired,
        requirements.vkNumComputeQueuesRequired,
        requirements.vkNumOpticalFlowQueuesRequired,
        requirements.maxNumViewports,
        requirements.maxNumCPUThreads,
        requirements.numRequiredTags));
    // Device extensions against the game's request and the GPU.
    std::string device_text;
    for (std::uint32_t i = 0u; i < requirements.vkNumDeviceExtensions; ++i) {
      const char* extension =
          requirements.vkDeviceExtensions != nullptr ? requirements.vkDeviceExtensions[i] : nullptr;
      if (extension == nullptr) continue;
      if (!device_text.empty()) device_text += ", ";
      device_text += extension;
      device_text += Contains(requested_extensions, extension)   ? " (the game asks for it)"
                     : Contains(supported_extensions, extension) ? " (to add; the GPU has it)"
                                                                 : " (MISSING on this GPU)";
    }
    std::string instance_text;
    for (std::uint32_t i = 0u; i < requirements.vkNumInstanceExtensions; ++i) {
      const char* extension =
          requirements.vkInstanceExtensions != nullptr ? requirements.vkInstanceExtensions[i] : nullptr;
      if (extension == nullptr) continue;
      if (!instance_text.empty()) instance_text += ", ";
      instance_text += extension;
      if (!instance_extensions.empty()) {
        instance_text += Contains(instance_extensions, extension) ? " (the game's instance has it)"
                                                                  : " (NOT on the game's instance)";
      }
    }
    LogInfo(std::format(
        "{}: device extensions: {}; instance extensions: {}; Vulkan 1.2 features: {}; Vulkan 1.3 "
        "features: {}",
        name,
        device_text.empty() ? std::string("none") : device_text,
        instance_text.empty() ? std::string("none") : instance_text,
        JoinNames(requirements.vkFeatures12, requirements.vkNumFeatures12),
        JoinNames(requirements.vkFeatures13, requirements.vkNumFeatures13)));
    // What the device must get.
    for (std::uint32_t i = 0u; i < requirements.vkNumDeviceExtensions; ++i) {
      const char* extension =
          requirements.vkDeviceExtensions != nullptr ? requirements.vkDeviceExtensions[i] : nullptr;
      if (extension == nullptr) continue;
      if (!Contains(supported_extensions, extension)) {
        if (!unsupported_extensions->empty()) *unsupported_extensions += ", ";
        *unsupported_extensions += extension;
        continue;
      }
      AddExtension(&needs->device_extensions, extension);
      if (std::strcmp(extension, VK_NV_OPTICAL_FLOW_EXTENSION_NAME) == 0) needs->optical_flow = true;
    }
    AddFeatureNames(requirements.vkFeatures12, requirements.vkNumFeatures12, needs, unhandled);
    AddFeatureNames(requirements.vkFeatures13, requirements.vkNumFeatures13, needs, unhandled);
    needs->graphics_queues += requirements.vkNumGraphicsQueuesRequired;
    needs->compute_queues += requirements.vkNumComputeQueuesRequired;
    needs->optical_flow_queues += requirements.vkNumOpticalFlowQueuesRequired;
    if (requirements.vkNumOpticalFlowQueuesRequired > 0u) needs->optical_flow = true;
  }

  sl::FeatureVersion version;
  fault = 0u;
  if (GuardedVersion(api.version, feature, &version, &fault) == sl::Result::eOk) {
    LogInfo(std::format(
        "{}: Streamline plugin {}, NGX {}", name, VersionText(version.versionSL), VersionText(version.versionNGX)));
  }
  return supported;
}

