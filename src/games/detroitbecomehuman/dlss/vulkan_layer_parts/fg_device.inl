// Frame generation: queues, FSR FG and Streamline device requests.
// Part of vulkan_layer.cpp: included at its original place inside it (rebuild Phase 2, Dec 11 2026: the code
// was moved unchanged, in the same order; not a standalone header).

// ---- Frame generation queues (phase 2) ------------------------------------------
// AMD FSR Frame Generation's swapchain presents from a queue of its own and acquires
// images on another, next to the game's queue. With FrameGeneration on at startup
// ([renodx-preset1] FrameGeneration=1) both are chosen here, before the device exists:
// a spare queue of a fitting family is added to the game's request; when the GPU has
// none left (on NVIDIA Detroit asks for every graphics and compute queue), one the game
// creates is borrowed, the highest index, as the game submits to the lowest ones. With
// FrameGeneration off nothing here runs and the game's request is passed on unchanged.
struct FrameGenerationQueueChoice {
  bool valid = false;
  std::uint32_t family = 0u;
  std::uint32_t index = 0u;
  bool added = false;  // false: borrowed from the game's own queues
};

struct FrameGenerationQueuePlan {
  FrameGenerationQueueChoice present;
  FrameGenerationQueueChoice acquire;
  bool added_any = false;
};

// [renodx-preset1] FrameGeneration, read once: 0 off, 1 AMD FSR, 2 NVIDIA DLSS
// (fg_streamline.hpp). addon.cpp reads the same key the same way for its overlay.
int FrameGenerationChoiceAtStartup() {
  static const int choice = [] {
    float value = 0.f;
    (void)reshade::get_config_value(nullptr, "renodx-preset1", "FrameGeneration", value);
    return value >= 1.5f ? kFrameGenerationNvidia : value >= 0.5f ? kFrameGenerationAmd : 0;
  }();
  return choice;
}

// AMD FSR frame generation (everything in this section and fg_swapchain.hpp).
bool FrameGenerationRequestedAtStartup() {
  return FrameGenerationChoiceAtStartup() == kFrameGenerationAmd;
}

std::string DescribeFrameGenerationQueue(const char* role, const FrameGenerationQueueChoice& choice) {
  if (!choice.valid) return std::format("{} none found", role);
  return std::format(
      "{} f{}i{} ({})",
      role,
      choice.family,
      choice.index,
      choice.added ? "added" : "borrowed from the game's queues");
}

// Fills `queue_infos` (and `priority_storage`, which they point into) with the game's
// queue requests plus any added queue. Returns the chosen queues.
FrameGenerationQueuePlan PlanFrameGenerationQueues(
    VkInstance instance,
    VkPhysicalDevice physical_device,
    const VkDeviceCreateInfo& create_info,
    std::vector<VkDeviceQueueCreateInfo>* queue_infos,
    std::vector<std::vector<float>>* priority_storage) {
  FrameGenerationQueuePlan plan;
  if (reshade_get_instance_proc_addr == nullptr || create_info.pQueueCreateInfos == nullptr) {
    return plan;
  }
  using GetWin32PresentationSupport = VkBool32(VKAPI_PTR*)(VkPhysicalDevice, std::uint32_t);
  const auto get_families = reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(
      reshade_get_instance_proc_addr(instance, "vkGetPhysicalDeviceQueueFamilyProperties"));
  const auto get_present_support = reinterpret_cast<GetWin32PresentationSupport>(
      reshade_get_instance_proc_addr(instance, "vkGetPhysicalDeviceWin32PresentationSupportKHR"));
  if (get_families == nullptr || get_present_support == nullptr) return plan;

  std::uint32_t family_count = 0u;
  get_families(physical_device, &family_count, nullptr);
  std::vector<VkQueueFamilyProperties> families(family_count);
  get_families(physical_device, &family_count, families.data());
  families.resize(family_count);
  if (families.empty()) return plan;

  // The game's request, copied so queues can be appended.
  queue_infos->assign(
      create_info.pQueueCreateInfos, create_info.pQueueCreateInfos + create_info.queueCreateInfoCount);
  priority_storage->assign(queue_infos->size(), {});
  std::vector<std::uint32_t> used(family_count, 0u);      // queues the game asks for
  std::vector<std::int32_t> plain_info(family_count, -1);  // its unflagged request per family
  for (std::size_t i = 0u; i < queue_infos->size(); ++i) {
    const auto& info = (*queue_infos)[i];
    if (info.queueFamilyIndex >= family_count) continue;
    used[info.queueFamilyIndex] += info.queueCount;
    if (info.flags == 0u && plain_info[info.queueFamilyIndex] < 0) {
      plain_info[info.queueFamilyIndex] = static_cast<std::int32_t>(i);
    }
  }

  const auto flags_of = [&families](std::uint32_t family) { return families[family].queueFlags; };
  const auto can_present = [&](std::uint32_t family) {
    return get_present_support(physical_device, family) != VK_FALSE;
  };
  const auto spare = [&](std::uint32_t family) {
    return families[family].queueCount > used[family] ? families[family].queueCount - used[family]
                                                       : 0u;
  };
  const auto add_queue = [&](std::uint32_t family) -> FrameGenerationQueueChoice {
    std::uint32_t index = 0u;
    if (plain_info[family] >= 0) {
      auto& info = (*queue_infos)[static_cast<std::size_t>(plain_info[family])];
      auto& priorities = (*priority_storage)[static_cast<std::size_t>(plain_info[family])];
      if (priorities.empty()) {
        priorities.assign(info.pQueuePriorities, info.pQueuePriorities + info.queueCount);
      }
      index = info.queueCount;
      priorities.push_back(1.f);
      ++info.queueCount;
    } else {
      VkDeviceQueueCreateInfo info = {};
      info.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
      info.queueFamilyIndex = family;
      info.queueCount = 1u;
      plain_info[family] = static_cast<std::int32_t>(queue_infos->size());
      queue_infos->push_back(info);
      priority_storage->push_back({1.f});
    }
    ++used[family];
    plan.added_any = true;
    return {.valid = true, .family = family, .index = index, .added = true};
  };
  // Borrow the game's highest unflagged queue of `family`, keeping `avoid` free.
  const auto borrow_queue = [&](std::uint32_t family,
                                const FrameGenerationQueueChoice& avoid) -> FrameGenerationQueueChoice {
    if (plain_info[family] < 0) return {};
    const auto count = (*queue_infos)[static_cast<std::size_t>(plain_info[family])].queueCount;
    // Never the game's first queue of a family, which is the one it submits to.
    for (std::uint32_t index = count; index-- > 1u;) {
      if (avoid.valid && avoid.family == family && avoid.index == index) continue;
      return {.valid = true, .family = family, .index = index, .added = false};
    }
    return {};
  };
  const auto has = [](VkQueueFlags flags, VkQueueFlags bits) { return (flags & bits) == bits; };
  constexpr VkQueueFlags kGraphicsCompute = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT;

  // Present queue: a graphics family that can present, else a compute family; added
  // when there is a spare queue, otherwise borrowed.
  for (int pass = 0; pass < 4 && !plan.present.valid; ++pass) {
    for (std::uint32_t family = 0u; family < family_count && !plan.present.valid; ++family) {
      const VkQueueFlags flags = flags_of(family);
      const bool graphics = has(flags, kGraphicsCompute);
      const bool compute = !graphics && has(flags, VK_QUEUE_COMPUTE_BIT);
      if (!(pass % 2 == 0 ? graphics : compute) || !can_present(family)) continue;
      if (pass < 2) {
        if (spare(family) > 0u) plan.present = add_queue(family);
      } else {
        plan.present = borrow_queue(family, {});
      }
    }
  }

  // Image acquire queue: no capability needed. A plain transfer family first (no video
  // or optical-flow bits), then any family without graphics or compute, then any.
  const auto plain_transfer = [&](std::uint32_t family) {
    const VkQueueFlags flags = flags_of(family);
    return (flags & ~(VK_QUEUE_TRANSFER_BIT | VK_QUEUE_SPARSE_BINDING_BIT)) == 0u
           && has(flags, VK_QUEUE_TRANSFER_BIT);
  };
  const auto no_graphics_or_compute = [&](std::uint32_t family) {
    return (flags_of(family) & kGraphicsCompute) == 0u;
  };
  for (int pass = 0; pass < 6 && !plan.acquire.valid; ++pass) {
    for (std::uint32_t family = 0u; family < family_count && !plan.acquire.valid; ++family) {
      const bool kind = pass % 3 == 0 ? plain_transfer(family)
                        : pass % 3 == 1 ? no_graphics_or_compute(family)
                                        : true;
      if (!kind) continue;
      if (pass < 3) {
        if (spare(family) > 0u) plan.acquire = add_queue(family);
      } else {
        plan.acquire = borrow_queue(family, plan.present);
      }
    }
  }

  for (std::size_t i = 0u; i < queue_infos->size(); ++i) {
    if (!(*priority_storage)[i].empty()) {
      (*queue_infos)[i].pQueuePriorities = (*priority_storage)[i].data();
    }
  }
  return plan;
}

// AMD's frame generation swapchain uses timeline semaphores. With frame generation on,
// the device gets VK_KHR_timeline_semaphore and the timelineSemaphore feature (in the
// game's own Vulkan 1.2 / timeline features struct when it has one, which is restored
// after vkCreateDevice; otherwise in a struct put in front of its chain).
struct TimelineSemaphoreAmendment {
  std::vector<const char*> extensions;
  VkPhysicalDeviceTimelineSemaphoreFeatures added_feature = {};
  VkBool32* patched_feature = nullptr;
  VkBool32 patched_original = VK_FALSE;
  void Restore() {
    if (patched_feature != nullptr) {
      *patched_feature = patched_original;
      patched_feature = nullptr;
    }
  }
};

bool AmendForTimelineSemaphores(
    VkInstance instance,
    VkPhysicalDevice physical_device,
    VkDeviceCreateInfo* info,
    TimelineSemaphoreAmendment* amendment) {
  if (reshade_get_instance_proc_addr == nullptr) return false;
  auto get_features = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(
      reshade_get_instance_proc_addr(instance, "vkGetPhysicalDeviceFeatures2"));
  if (get_features == nullptr) {
    get_features = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(
        reshade_get_instance_proc_addr(instance, "vkGetPhysicalDeviceFeatures2KHR"));
  }
  if (get_features == nullptr) return false;
  VkPhysicalDeviceTimelineSemaphoreFeatures supported = {};
  supported.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES;
  VkPhysicalDeviceFeatures2 features = {};
  features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
  features.pNext = &supported;
  get_features(physical_device, &features);
  if (supported.timelineSemaphore == VK_FALSE
      || !PhysicalDeviceSupportsRequiredExtensions(
          reshade_get_instance_proc_addr,
          instance,
          physical_device,
          {VK_KHR_TIMELINE_SEMAPHORE_EXTENSION_NAME})) {
    return false;
  }

  amendment->extensions.assign(
      info->ppEnabledExtensionNames, info->ppEnabledExtensionNames + info->enabledExtensionCount);
  const bool has_extension = std::any_of(
      amendment->extensions.begin(), amendment->extensions.end(), [](const char* name) {
        return name != nullptr && std::strcmp(name, VK_KHR_TIMELINE_SEMAPHORE_EXTENSION_NAME) == 0;
      });
  if (!has_extension) amendment->extensions.push_back(VK_KHR_TIMELINE_SEMAPHORE_EXTENSION_NAME);
  info->enabledExtensionCount = static_cast<std::uint32_t>(amendment->extensions.size());
  info->ppEnabledExtensionNames = amendment->extensions.data();

  for (auto* next = static_cast<const VkBaseInStructure*>(info->pNext); next != nullptr;
       next = next->pNext) {
    VkBool32* feature = nullptr;
    if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES) {
      feature = &reinterpret_cast<VkPhysicalDeviceVulkan12Features*>(
                     const_cast<VkBaseInStructure*>(next))->timelineSemaphore;
    } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES) {
      feature = &reinterpret_cast<VkPhysicalDeviceTimelineSemaphoreFeatures*>(
                     const_cast<VkBaseInStructure*>(next))->timelineSemaphore;
    }
    if (feature == nullptr) continue;
    if (*feature == VK_FALSE) {
      amendment->patched_feature = feature;
      amendment->patched_original = *feature;
      *feature = VK_TRUE;
    }
    return true;
  }
  amendment->added_feature.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES;
  amendment->added_feature.pNext = const_cast<void*>(info->pNext);
  amendment->added_feature.timelineSemaphore = VK_TRUE;
  info->pNext = &amendment->added_feature;
  return true;
}

// Frame generation diagnostics (FrameGeneration on only): NVIDIA's GPU checkpoints and
// the device fault report, so a GPU crash ("device lost") can say which step the GPU was
// in. Each is added only when the GPU supports it. `amendment->extensions` is the list
// `info` already points at (AmendForTimelineSemaphores); `diagnostics` must outlive the
// vkCreateDevice call.
struct FrameGenerationDiagnostics {
  VkPhysicalDeviceFaultFeaturesEXT fault = {};
  bool checkpoints = false;
  bool device_fault = false;
  // Test build only (Dec 13 2026, gpu_crash.hpp): the driver's crash data and its address binding report.
  VkPhysicalDeviceAddressBindingReportFeaturesEXT binding = {};
  bool vendor_binary = false;
  bool binding_report = false;
};

void AmendForFrameGenerationDiagnostics(
    VkInstance instance,
    VkPhysicalDevice physical_device,
    VkDeviceCreateInfo* info,
    TimelineSemaphoreAmendment* amendment,
    FrameGenerationDiagnostics* diagnostics) {
  if (reshade_get_instance_proc_addr == nullptr) return;
  const auto add = [amendment](const char* name) {
    const bool present = std::any_of(
        amendment->extensions.begin(), amendment->extensions.end(), [name](const char* entry) {
          return entry != nullptr && std::strcmp(entry, name) == 0;
        });
    if (!present) amendment->extensions.push_back(name);
  };
  if (PhysicalDeviceSupportsRequiredExtensions(
          reshade_get_instance_proc_addr,
          instance,
          physical_device,
          {VK_NV_DEVICE_DIAGNOSTIC_CHECKPOINTS_EXTENSION_NAME})) {
    add(VK_NV_DEVICE_DIAGNOSTIC_CHECKPOINTS_EXTENSION_NAME);
    diagnostics->checkpoints = true;
  }
  auto get_features = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(
      reshade_get_instance_proc_addr(instance, "vkGetPhysicalDeviceFeatures2"));
  if (get_features == nullptr) {
    get_features = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(
        reshade_get_instance_proc_addr(instance, "vkGetPhysicalDeviceFeatures2KHR"));
  }
  bool fault_chained = false;
  for (auto* next = static_cast<const VkBaseInStructure*>(info->pNext); next != nullptr; next = next->pNext) {
    if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_EXT) fault_chained = true;
  }
  if (get_features != nullptr && !fault_chained
      && PhysicalDeviceSupportsRequiredExtensions(
          reshade_get_instance_proc_addr, instance, physical_device, {VK_EXT_DEVICE_FAULT_EXTENSION_NAME})) {
    VkPhysicalDeviceFaultFeaturesEXT supported = {};
    supported.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_EXT;
    VkPhysicalDeviceFeatures2 features = {};
    features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    features.pNext = &supported;
    get_features(physical_device, &features);
    if (supported.deviceFault == VK_TRUE) {
      add(VK_EXT_DEVICE_FAULT_EXTENSION_NAME);
      diagnostics->fault.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_EXT;
      diagnostics->fault.pNext = const_cast<void*>(info->pNext);
      diagnostics->fault.deviceFault = VK_TRUE;
      diagnostics->fault.deviceFaultVendorBinary = VK_FALSE;
#ifdef DETROIT_TEST_TOOLS
      // Test build only: the driver's own crash data (saved to a file by gpu_crash.hpp). Costs nothing until a crash.
      if (supported.deviceFaultVendorBinary == VK_TRUE) {
        diagnostics->fault.deviceFaultVendorBinary = VK_TRUE;
        diagnostics->vendor_binary = true;
      }
#endif
      info->pNext = &diagnostics->fault;
      diagnostics->device_fault = true;
    }
  }
#ifdef DETROIT_TEST_TOOLS
  // Test build only (Dec 13 2026): VK_EXT_device_address_binding_report, so the crash report can name the image (or
  // any other object) a fault address belongs to, live or recently unmapped. Its messages reach gpu_crash.hpp's debug
  // messenger. Skipped when the game already chains the feature.
  bool binding_chained = false;
  for (auto* next = static_cast<const VkBaseInStructure*>(info->pNext); next != nullptr; next = next->pNext) {
    if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ADDRESS_BINDING_REPORT_FEATURES_EXT) binding_chained = true;
  }
  if (get_features != nullptr && !binding_chained
      && PhysicalDeviceSupportsRequiredExtensions(
          reshade_get_instance_proc_addr, instance, physical_device,
          {VK_EXT_DEVICE_ADDRESS_BINDING_REPORT_EXTENSION_NAME})) {
    VkPhysicalDeviceAddressBindingReportFeaturesEXT supported = {};
    supported.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ADDRESS_BINDING_REPORT_FEATURES_EXT;
    VkPhysicalDeviceFeatures2 features = {};
    features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    features.pNext = &supported;
    get_features(physical_device, &features);
    if (supported.reportAddressBinding == VK_TRUE) {
      add(VK_EXT_DEVICE_ADDRESS_BINDING_REPORT_EXTENSION_NAME);
      diagnostics->binding.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ADDRESS_BINDING_REPORT_FEATURES_EXT;
      diagnostics->binding.pNext = const_cast<void*>(info->pNext);
      diagnostics->binding.reportAddressBinding = VK_TRUE;
      info->pNext = &diagnostics->binding;
      diagnostics->binding_report = true;
    }
  }
#endif
  info->enabledExtensionCount = static_cast<std::uint32_t>(amendment->extensions.size());
  info->ppEnabledExtensionNames = amendment->extensions.data();
}

// The loader's link to the next layer, which each layer advances in place while creating
// the device. Restored before a retry.
VkLayerDeviceCreateInfo* FindDeviceLayerLink(const VkDeviceCreateInfo& create_info) {
  for (auto* next = static_cast<const VkBaseInStructure*>(create_info.pNext); next != nullptr;
       next = next->pNext) {
    if (next->sType != VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO) continue;
    auto* link = reinterpret_cast<VkLayerDeviceCreateInfo*>(const_cast<VkBaseInStructure*>(next));
    if (link->function == VK_LAYER_LINK_INFO) return link;
  }
  return nullptr;
}

// The loader's callback that writes its own data into a dispatchable handle (queue,
// command buffer) that a layer obtained below the loader's entry points. Layers below
// (and the loader's own functions) read that data; without it they see the driver's
// 0x01CDC0DE marker instead.
PFN_vkSetDeviceLoaderData FindDeviceLoaderDataCallback(const VkDeviceCreateInfo& create_info) {
  for (auto* next = static_cast<const VkBaseInStructure*>(create_info.pNext); next != nullptr;
       next = next->pNext) {
    if (next->sType != VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO) continue;
    const auto* info = reinterpret_cast<const VkLayerDeviceCreateInfo*>(next);
    if (info->function == VK_LOADER_DATA_CALLBACK) return info->u.pfnSetDeviceLoaderData;
  }
  return nullptr;
}

// Frame generation groundwork, phase 1 (log only, see fg_probe.hpp): the GPU, its
// queue families and which of them can present, and the queues the game created.
// Queries only; logged by the effects add-on at the next present.
void RecordFrameGenerationDeviceProbe(
    VkInstance instance,
    VkPhysicalDevice physical_device,
    VkDevice device,
    const VkDeviceCreateInfo* create_info,
    VkQueue graphics_queue,
    std::string_view frame_generation_text) {
  namespace fg_probe = renodx::games::detroitbecomehuman::dlss::fg_probe;
  if constexpr (!fg_probe::kEnabled) return;
  if (reshade_get_instance_proc_addr == nullptr || reshade_get_device_proc_addr == nullptr
      || create_info == nullptr) {
    return;
  }
  using GetWin32PresentationSupport = VkBool32(VKAPI_PTR*)(VkPhysicalDevice, std::uint32_t);
  const auto get_properties = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(
      reshade_get_instance_proc_addr(instance, "vkGetPhysicalDeviceProperties"));
  const auto get_families = reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(
      reshade_get_instance_proc_addr(instance, "vkGetPhysicalDeviceQueueFamilyProperties"));
  const auto get_present_support = reinterpret_cast<GetWin32PresentationSupport>(
      reshade_get_instance_proc_addr(instance, "vkGetPhysicalDeviceWin32PresentationSupportKHR"));
  const auto get_device_queue = reinterpret_cast<PFN_vkGetDeviceQueue>(
      reshade_get_device_proc_addr(device, "vkGetDeviceQueue"));

  std::string text = "Detroit FG probe: GPU ";
  if (get_properties != nullptr) {
    VkPhysicalDeviceProperties properties = {};
    get_properties(physical_device, &properties);
    properties.deviceName[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE - 1u] = '\0';
    text += std::format(
        "{} (vendor 0x{:04X}, driver 0x{:08X}, Vulkan {}.{}.{})",
        properties.deviceName,
        properties.vendorID,
        properties.driverVersion,
        VK_API_VERSION_MAJOR(properties.apiVersion),
        VK_API_VERSION_MINOR(properties.apiVersion),
        VK_API_VERSION_PATCH(properties.apiVersion));
  } else {
    text += "(properties unavailable)";
  }

  text += "; queue families:";
  if (get_families != nullptr) {
    std::uint32_t family_count = 0u;
    get_families(physical_device, &family_count, nullptr);
    std::vector<VkQueueFamilyProperties> families(family_count);
    get_families(physical_device, &family_count, families.data());
    families.resize(family_count);
    for (std::uint32_t family = 0u; family < family_count; ++family) {
      const VkQueueFlags flags = families[family].queueFlags;
      std::string kinds;
      const auto add_kind = [&kinds](const char* kind) {
        if (!kinds.empty()) kinds += "+";
        kinds += kind;
      };
      if ((flags & VK_QUEUE_GRAPHICS_BIT) != 0u) add_kind("graphics");
      if ((flags & VK_QUEUE_COMPUTE_BIT) != 0u) add_kind("compute");
      if ((flags & VK_QUEUE_TRANSFER_BIT) != 0u) add_kind("transfer");
      if ((flags & VK_QUEUE_SPARSE_BINDING_BIT) != 0u) add_kind("sparse");
      if (kinds.empty()) kinds = "other";
      const char* present = "unknown";
      if (get_present_support != nullptr) {
        present = get_present_support(physical_device, family) != VK_FALSE ? "yes" : "no";
      }
      text += std::format(
          " [{}] {} (flags 0x{:X}) x{} present={};",
          family,
          kinds,
          static_cast<std::uint32_t>(flags),
          families[family].queueCount,
          present);
    }
  } else {
    text += " (unavailable);";
  }

  text += " the game creates:";
  std::array<fg_probe::QueueEntry, fg_probe::kMaxQueues> entries = {};
  std::size_t entry_count = 0u;
  for (std::uint32_t info = 0u; info < create_info->queueCreateInfoCount; ++info) {
    const auto& queue_info = create_info->pQueueCreateInfos[info];
    text += std::format(
        " family {} x{}{};",
        queue_info.queueFamilyIndex,
        queue_info.queueCount,
        queue_info.flags != 0u ? std::format(" (flags 0x{:X})", queue_info.flags) : "");
    // Protected queues need vkGetDeviceQueue2; Detroit is not expected to use them.
    if (get_device_queue == nullptr || queue_info.flags != 0u) continue;
    for (std::uint32_t index = 0u;
         index < queue_info.queueCount && entry_count < entries.size();
         ++index) {
      VkQueue queue = VK_NULL_HANDLE;
      get_device_queue(device, queue_info.queueFamilyIndex, index, &queue);
      if (queue == VK_NULL_HANDLE) continue;
      entries[entry_count++] = {
          .queue = reinterpret_cast<std::uint64_t>(queue),
          .family = queue_info.queueFamilyIndex,
          .index = index,
      };
    }
  }
  std::string extension_names;
  for (std::uint32_t i = 0u; i < create_info->enabledExtensionCount; ++i) {
    if (create_info->ppEnabledExtensionNames == nullptr
        || create_info->ppEnabledExtensionNames[i] == nullptr) {
      continue;
    }
    if (!extension_names.empty()) extension_names += " ";
    extension_names += create_info->ppEnabledExtensionNames[i];
  }
  text += std::format(
      " {} extension(s) enabled ({}); frame generation: {}",
      create_info->enabledExtensionCount,
      extension_names,
      frame_generation_text);
  fg_probe::SetDeviceInfo(
      std::move(text), entries.data(), entry_count, reinterpret_cast<std::uint64_t>(graphics_queue));
}

// ---- NVIDIA DLSS frame generation (Streamline): the device request ---------------
// Streamline's extensions, features and queues are added the way Streamline's own
// vkCreateDevice adds them (ReShade, below, follows the same rule): features go into the
// game's Vulkan 1.2 / 1.3 feature structs when it has them; one by one when the game
// names features one by one; otherwise into new Vulkan 1.2 / 1.3 structs. The game's own
// structs that are changed are put back after vkCreateDevice.
// Queues: Detroit asks for every graphics and compute queue there is, so Streamline's are
// borrowed (the highest indexes, as AMD's present queue), and native optical flow needs
// index 0 of the optical flow family, which Detroit also creates and uses. All of them are
// shared, and locked per call below ReShade (fg_swapchain.cpp, "Shared queues").
struct StreamlineQueue {
  bool valid = false;
  std::uint32_t family = 0u;
  std::uint32_t index = 0u;
  std::uint32_t flags = 0u;
  bool added = false;  // false: borrowed from the game's own queues
};

struct StreamlineDeviceAmendment {
  std::vector<std::string> extension_names;
  std::vector<const char*> extensions;
  std::vector<VkDeviceQueueCreateInfo> queue_infos;
  std::vector<std::vector<float>> priorities;
  VkPhysicalDeviceVulkan12Features vulkan12 = {};
  VkPhysicalDeviceVulkan13Features vulkan13 = {};
  VkPhysicalDeviceTimelineSemaphoreFeatures timeline = {};
  VkPhysicalDeviceBufferDeviceAddressFeatures buffer_device_address = {};
  VkPhysicalDeviceSynchronization2Features synchronization2 = {};
  VkPhysicalDeviceOpticalFlowFeaturesNV optical_flow = {};
  std::vector<std::pair<VkBool32*, VkBool32>> patched;  // the game's structs, put back after
  StreamlineQueue graphics;
  StreamlineQueue compute;
  StreamlineQueue optical_flow_queue;
  bool native_optical_flow = false;
  std::string text;  // for the log
  void Restore() {
    for (auto& [feature, original] : patched) *feature = original;
    patched.clear();
  }
};

std::string StreamlineQueueText(const char* role, const StreamlineQueue& queue) {
  if (!queue.valid) return std::format("{} none", role);
  return std::format("{} f{}i{} ({})", role, queue.family, queue.index, queue.added ? "added" : "shared with the game");
}

// Applies `needs` to `info` (whose extension list and queue list are replaced by ones in
// `amendment`). False, with `info` unchanged, when something cannot be met.
bool AmendForStreamline(
    VkInstance instance,
    VkPhysicalDevice physical_device,
    const fg_streamline::DeviceNeeds& needs,
    VkDeviceCreateInfo* info,
    StreamlineDeviceAmendment* amendment,
    std::string* why_not) {
  if (reshade_get_instance_proc_addr == nullptr) {
    *why_not = "the Vulkan functions to check the GPU are missing";
    return false;
  }
  const auto get_features = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(
      reshade_get_instance_proc_addr(instance, "vkGetPhysicalDeviceFeatures2"));
  const auto get_families = reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(
      reshade_get_instance_proc_addr(instance, "vkGetPhysicalDeviceQueueFamilyProperties"));
  if (get_features == nullptr || get_families == nullptr) {
    *why_not = "the Vulkan functions to check the GPU are missing";
    return false;
  }

  // What the GPU supports.
  VkPhysicalDeviceOpticalFlowFeaturesNV supported_optical_flow = {};
  supported_optical_flow.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_OPTICAL_FLOW_FEATURES_NV;
  VkPhysicalDeviceVulkan13Features supported13 = {};
  supported13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
  supported13.pNext = &supported_optical_flow;
  VkPhysicalDeviceVulkan12Features supported12 = {};
  supported12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
  supported12.pNext = &supported13;
  VkPhysicalDeviceFeatures2 supported = {};
  supported.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
  supported.pNext = &supported12;
  get_features(physical_device, &supported);
  std::string missing;
  const auto require = [&missing](bool wanted, VkBool32 available, const char* name) {
    if (!wanted || available != VK_FALSE) return;
    if (!missing.empty()) missing += ", ";
    missing += name;
  };
  require(needs.timeline_semaphore, supported12.timelineSemaphore, "timelineSemaphore");
  require(needs.descriptor_indexing, supported12.descriptorIndexing, "descriptorIndexing");
  require(needs.buffer_device_address, supported12.bufferDeviceAddress, "bufferDeviceAddress");
  require(needs.synchronization2, supported13.synchronization2, "synchronization2");
  if (!missing.empty()) {
    *why_not = "the GPU lacks the Vulkan features " + missing;
    return false;
  }

  // Queue families.
  std::uint32_t family_count = 0u;
  get_families(physical_device, &family_count, nullptr);
  std::vector<VkQueueFamilyProperties> families(family_count);
  get_families(physical_device, &family_count, families.data());
  families.resize(family_count);
  std::uint32_t optical_flow_family = UINT32_MAX;
  for (std::uint32_t family = 0u; family < family_count; ++family) {
    if ((families[family].queueFlags & VK_QUEUE_OPTICAL_FLOW_BIT_NV) != 0u) {
      optical_flow_family = family;
      break;
    }
  }
  amendment->native_optical_flow =
      needs.optical_flow && optical_flow_family != UINT32_MAX && supported_optical_flow.opticalFlow != VK_FALSE;
  std::uint32_t graphics_family = UINT32_MAX;
  std::uint32_t compute_family = UINT32_MAX;
  for (std::uint32_t family = 0u; family < family_count; ++family) {
    if (amendment->native_optical_flow && family == optical_flow_family) continue;
    const VkQueueFlags flags = families[family].queueFlags;
    if ((flags & VK_QUEUE_GRAPHICS_BIT) != 0u) {
      if (graphics_family == UINT32_MAX) graphics_family = family;
    } else if ((flags & VK_QUEUE_COMPUTE_BIT) != 0u) {
      if (compute_family == UINT32_MAX) compute_family = family;
    }
  }
  if (graphics_family == UINT32_MAX || (needs.compute_queues > 0u && compute_family == UINT32_MAX)) {
    *why_not = "the GPU has no fitting graphics or compute queue family";
    return false;
  }

  // The game's queue request, copied so queues can be added.
  amendment->queue_infos.assign(info->pQueueCreateInfos, info->pQueueCreateInfos + info->queueCreateInfoCount);
  amendment->priorities.assign(amendment->queue_infos.size(), {});
  const auto find_info = [amendment](std::uint32_t family) -> std::int32_t {
    for (std::size_t i = 0u; i < amendment->queue_infos.size(); ++i) {
      if (amendment->queue_infos[i].queueFamilyIndex == family) return static_cast<std::int32_t>(i);
    }
    return -1;
  };
  // `count` queues of `family` for Streamline: added when the family has spare queues,
  // otherwise the game's highest ones (never its first, which it submits to), leaving
  // `reserve_top` free at the top (the graphics family's last queue is the one ReShade
  // submits to and waits on at every present; Streamline's presenting thread keeps away).
  const auto plan = [&](std::uint32_t family, std::uint32_t count, std::uint32_t reserve_top) -> StreamlineQueue {
    StreamlineQueue queue;
    if (count == 0u || family >= family_count) return queue;
    const std::int32_t existing = find_info(family);
    const std::uint32_t used =
        existing >= 0 ? amendment->queue_infos[static_cast<std::size_t>(existing)].queueCount : 0u;
    const std::uint32_t capacity = families[family].queueCount;
    queue.family = family;
    queue.flags = existing >= 0 ? amendment->queue_infos[static_cast<std::size_t>(existing)].flags : 0u;
    if (capacity >= used + count) {
      if (existing >= 0) {
        auto& queue_info = amendment->queue_infos[static_cast<std::size_t>(existing)];
        auto& priorities = amendment->priorities[static_cast<std::size_t>(existing)];
        priorities.assign(queue_info.pQueuePriorities, queue_info.pQueuePriorities + queue_info.queueCount);
        for (std::uint32_t i = 0u; i < count; ++i) priorities.push_back(1.f);
        queue_info.queueCount += count;
      } else {
        VkDeviceQueueCreateInfo queue_info = {};
        queue_info.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        queue_info.queueFamilyIndex = family;
        queue_info.queueCount = count;
        amendment->queue_infos.push_back(queue_info);
        amendment->priorities.emplace_back(count, 1.f);
      }
      queue.valid = true;
      queue.index = used;
      queue.added = true;
      return queue;
    }
    if (used < count + 1u + reserve_top) return queue;  // nothing to borrow without the game's first queue
    queue.valid = true;
    queue.index = used - count - reserve_top;
    return queue;
  };
  amendment->graphics = plan(graphics_family, std::max(needs.graphics_queues, 1u), 1u);
  amendment->compute = plan(compute_family, needs.compute_queues, 0u);
  if (amendment->native_optical_flow) {
    // Native optical flow runs on queue 0 of the first optical flow family.
    const std::int32_t existing = find_info(optical_flow_family);
    amendment->optical_flow_queue.valid = true;
    amendment->optical_flow_queue.family = optical_flow_family;
    amendment->optical_flow_queue.index = 0u;
    if (existing >= 0) {
      amendment->optical_flow_queue.flags = amendment->queue_infos[static_cast<std::size_t>(existing)].flags;
    } else {
      VkDeviceQueueCreateInfo queue_info = {};
      queue_info.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
      queue_info.queueFamilyIndex = optical_flow_family;
      queue_info.queueCount = 1u;
      amendment->queue_infos.push_back(queue_info);
      amendment->priorities.push_back({1.f});
      amendment->optical_flow_queue.added = true;
    }
  }
  if (!amendment->graphics.valid || (needs.compute_queues > 0u && !amendment->compute.valid)) {
    *why_not = "no graphics or compute queue could be found for Streamline";
    return false;
  }

  // From here on `info` changes.
  for (std::size_t i = 0u; i < amendment->queue_infos.size(); ++i) {
    if (!amendment->priorities[i].empty()) amendment->queue_infos[i].pQueuePriorities = amendment->priorities[i].data();
  }
  info->queueCreateInfoCount = static_cast<std::uint32_t>(amendment->queue_infos.size());
  info->pQueueCreateInfos = amendment->queue_infos.data();

  // The game's feature structs.
  VkPhysicalDeviceVulkan12Features* game12 = nullptr;
  VkPhysicalDeviceVulkan13Features* game13 = nullptr;
  VkPhysicalDeviceTimelineSemaphoreFeatures* game_timeline = nullptr;
  VkPhysicalDeviceBufferDeviceAddressFeatures* game_buffer_device_address = nullptr;
  VkPhysicalDeviceSynchronization2Features* game_synchronization2 = nullptr;
  VkPhysicalDeviceOpticalFlowFeaturesNV* game_optical_flow = nullptr;
  bool individual12 = false;
  bool individual13 = false;
  std::string chain;
  for (auto* next = static_cast<const VkBaseInStructure*>(info->pNext); next != nullptr; next = next->pNext) {
    auto* writable = const_cast<VkBaseInStructure*>(next);
    if (!chain.empty()) chain += ' ';
    chain += std::to_string(static_cast<std::uint32_t>(next->sType));
    switch (next->sType) {
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES:
        game12 = reinterpret_cast<VkPhysicalDeviceVulkan12Features*>(writable);
        break;
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES:
        game13 = reinterpret_cast<VkPhysicalDeviceVulkan13Features*>(writable);
        break;
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES:
        game_timeline = reinterpret_cast<VkPhysicalDeviceTimelineSemaphoreFeatures*>(writable);
        individual12 = true;
        break;
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES:
        game_buffer_device_address = reinterpret_cast<VkPhysicalDeviceBufferDeviceAddressFeatures*>(writable);
        individual12 = true;
        break;
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES:
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_INT64_FEATURES:
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES:
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES:
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SCALAR_BLOCK_LAYOUT_FEATURES:
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGELESS_FRAMEBUFFER_FEATURES:
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_UNIFORM_BUFFER_STANDARD_LAYOUT_FEATURES:
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_EXTENDED_TYPES_FEATURES:
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SEPARATE_DEPTH_STENCIL_LAYOUTS_FEATURES:
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_QUERY_RESET_FEATURES:
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES:
        individual12 = true;
        break;
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES:
        game_synchronization2 = reinterpret_cast<VkPhysicalDeviceSynchronization2Features*>(writable);
        individual13 = true;
        break;
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES:
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_ROBUSTNESS_FEATURES:
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INLINE_UNIFORM_BLOCK_FEATURES:
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_FEATURES:
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_CREATION_CACHE_CONTROL_FEATURES:
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIVATE_DATA_FEATURES:
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_DEMOTE_TO_HELPER_INVOCATION_FEATURES:
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES:
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_TERMINATE_INVOCATION_FEATURES:
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES:
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TEXTURE_COMPRESSION_ASTC_HDR_FEATURES:
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ZERO_INITIALIZE_WORKGROUP_MEMORY_FEATURES:
        individual13 = true;
        break;
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_OPTICAL_FLOW_FEATURES_NV:
        game_optical_flow = reinterpret_cast<VkPhysicalDeviceOpticalFlowFeaturesNV*>(writable);
        break;
      default:
        break;
    }
  }
  const auto enable = [amendment](VkBool32* feature) {
    if (*feature != VK_FALSE) return;
    amendment->patched.emplace_back(feature, *feature);
    *feature = VK_TRUE;
  };
  const auto prepend = [info](void* structure) {
    auto* base = static_cast<VkBaseOutStructure*>(structure);
    base->pNext = static_cast<VkBaseOutStructure*>(const_cast<void*>(info->pNext));
    info->pNext = structure;
  };
  std::vector<std::string> wanted_extensions = needs.device_extensions;
  const auto want = [&wanted_extensions](const char* name) {
    if (std::find(wanted_extensions.begin(), wanted_extensions.end(), std::string(name)) == wanted_extensions.end()) {
      wanted_extensions.emplace_back(name);
    }
  };
  std::string how12;
  std::string how13;
  if (game12 != nullptr) {
    if (needs.timeline_semaphore) enable(&game12->timelineSemaphore);
    if (needs.descriptor_indexing) enable(&game12->descriptorIndexing);
    if (needs.buffer_device_address) enable(&game12->bufferDeviceAddress);
    how12 = "in the game's Vulkan 1.2 features";
  } else if (individual12) {
    if (needs.timeline_semaphore) {
      if (game_timeline != nullptr) {
        enable(&game_timeline->timelineSemaphore);
      } else {
        amendment->timeline.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES;
        amendment->timeline.timelineSemaphore = VK_TRUE;
        prepend(&amendment->timeline);
      }
      want(VK_KHR_TIMELINE_SEMAPHORE_EXTENSION_NAME);
    }
    if (needs.buffer_device_address) {
      if (game_buffer_device_address != nullptr) {
        enable(&game_buffer_device_address->bufferDeviceAddress);
      } else {
        amendment->buffer_device_address.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES;
        amendment->buffer_device_address.bufferDeviceAddress = VK_TRUE;
        prepend(&amendment->buffer_device_address);
      }
      want(VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME);
    }
    if (needs.descriptor_indexing) want(VK_EXT_DESCRIPTOR_INDEXING_EXTENSION_NAME);
    how12 = "one by one, as the game names them";
  } else {
    amendment->vulkan12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    amendment->vulkan12.timelineSemaphore = needs.timeline_semaphore ? VK_TRUE : VK_FALSE;
    amendment->vulkan12.descriptorIndexing = needs.descriptor_indexing ? VK_TRUE : VK_FALSE;
    amendment->vulkan12.bufferDeviceAddress = needs.buffer_device_address ? VK_TRUE : VK_FALSE;
    prepend(&amendment->vulkan12);
    how12 = "in a new Vulkan 1.2 features struct";
  }
  if (needs.synchronization2) {
    if (game13 != nullptr) {
      enable(&game13->synchronization2);
      how13 = "in the game's Vulkan 1.3 features";
    } else if (individual13) {
      if (game_synchronization2 != nullptr) {
        enable(&game_synchronization2->synchronization2);
      } else {
        amendment->synchronization2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES;
        amendment->synchronization2.synchronization2 = VK_TRUE;
        prepend(&amendment->synchronization2);
      }
      want(VK_KHR_SYNCHRONIZATION_2_EXTENSION_NAME);
      how13 = "one by one, as the game names them";
    } else {
      amendment->vulkan13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
      amendment->vulkan13.synchronization2 = VK_TRUE;
      prepend(&amendment->vulkan13);
      how13 = "in a new Vulkan 1.3 features struct";
    }
  }
  if (amendment->native_optical_flow) {
    if (game_optical_flow != nullptr) {
      enable(&game_optical_flow->opticalFlow);
    } else {
      amendment->optical_flow.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_OPTICAL_FLOW_FEATURES_NV;
      amendment->optical_flow.opticalFlow = VK_TRUE;
      prepend(&amendment->optical_flow);
    }
    want(VK_NV_OPTICAL_FLOW_EXTENSION_NAME);
  }

  // Extensions: the game's, plus Streamline's.
  amendment->extensions.assign(info->ppEnabledExtensionNames, info->ppEnabledExtensionNames + info->enabledExtensionCount);
  std::string added;
  for (const auto& name : wanted_extensions) {
    const bool present = std::any_of(
        amendment->extensions.begin(), amendment->extensions.end(), [&name](const char* existing) {
          return existing != nullptr && name == existing;
        });
    if (present) continue;
    amendment->extensions.push_back(name.c_str());
    if (!added.empty()) added += ", ";
    added += name;
  }
  // `wanted_extensions` ends here, so every name is copied into the amendment (all of them
  // first, then the pointers, which a growing vector of strings would invalidate).
  amendment->extension_names.clear();
  for (const char* name : amendment->extensions) amendment->extension_names.emplace_back(name != nullptr ? name : "");
  amendment->extensions.clear();
  for (const auto& name : amendment->extension_names) amendment->extensions.push_back(name.c_str());
  info->enabledExtensionCount = static_cast<std::uint32_t>(amendment->extensions.size());
  info->ppEnabledExtensionNames = amendment->extensions.data();

  amendment->text = std::format(
      "extensions added: {}; Vulkan 1.2 features {}{}; queues: {}, {}, {}; the game's feature chain: {}",
      added.empty() ? std::string("none") : added,
      how12,
      how13.empty() ? std::string() : "; synchronization2 " + how13,
      StreamlineQueueText("graphics", amendment->graphics),
      StreamlineQueueText("compute", amendment->compute),
      amendment->native_optical_flow ? StreamlineQueueText("optical flow", amendment->optical_flow_queue)
                                     : std::string("optical flow through interop (no native queue)"),
      chain.empty() ? std::string("empty") : chain);
  return true;
}

