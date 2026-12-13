// Ray-tracing device features and vkCreateDevice.
// Part of vulkan_layer.cpp: included at its original place inside it (rebuild Phase 2, Dec 11 2026: the code
// was moved unchanged, in the same order; not a standalone header).

#ifdef DETROIT_RT_POC
// Ray-tracing proof of concept (rt_poc.hpp): acceleration structures, ray queries and
// buffer device addresses on the game's device. Only with [renodx-preset1] RtPoc=1 in a
// DETROIT_RT_POC build. Same approach as AmendForStreamline: the game's own feature structs
// are switched on where they exist (and put back after), otherwise new ones are prepended.
struct RayTracingDeviceAmendment {
  std::vector<std::string> extension_names;
  std::vector<const char*> extensions;
  VkPhysicalDeviceAccelerationStructureFeaturesKHR acceleration = {};
  VkPhysicalDeviceRayQueryFeaturesKHR ray_query = {};
  VkPhysicalDeviceBufferDeviceAddressFeatures buffer_device_address = {};
  VkPhysicalDeviceVulkan12Features vulkan12 = {};
  VkPhysicalDeviceFeatures core = {};  // shaderInt64 when the request had no core features (Dec 9 2026)
  std::vector<std::pair<VkBool32*, VkBool32>> patched;
  std::string text;
  void Restore() {
    for (auto& [feature, original] : patched) *feature = original;
    patched.clear();
  }
};

bool AmendForRayTracing(
    VkInstance instance,
    VkPhysicalDevice physical_device,
    std::uint32_t instance_api_version,
    VkDeviceCreateInfo* info,
    RayTracingDeviceAmendment* amendment,
    std::string* why_not) {
  if (reshade_get_instance_proc_addr == nullptr) {
    *why_not = "the Vulkan functions to check the GPU are missing";
    return false;
  }
  auto get_features = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(
      reshade_get_instance_proc_addr(instance, "vkGetPhysicalDeviceFeatures2"));
  if (get_features == nullptr) {
    get_features = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(
        reshade_get_instance_proc_addr(instance, "vkGetPhysicalDeviceFeatures2KHR"));
  }
  if (get_features == nullptr) {
    *why_not = "vkGetPhysicalDeviceFeatures2 is missing";
    return false;
  }
  const bool core12 = instance_api_version >= VK_API_VERSION_1_2;
  std::vector<std::string> required = {
      VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
      VK_KHR_RAY_QUERY_EXTENSION_NAME,
      VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME,
  };
  if (!core12) {
    required.emplace_back(VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME);
    required.emplace_back(VK_EXT_DESCRIPTOR_INDEXING_EXTENSION_NAME);
    required.emplace_back(VK_KHR_SPIRV_1_4_EXTENSION_NAME);
    required.emplace_back(VK_KHR_SHADER_FLOAT_CONTROLS_EXTENSION_NAME);
  }
  if (!PhysicalDeviceSupportsRequiredExtensions(
          reshade_get_instance_proc_addr, instance, physical_device, required)) {
    *why_not = "the GPU lacks a ray-tracing extension";
    return false;
  }
  VkPhysicalDeviceBufferDeviceAddressFeatures supported_address = {};
  supported_address.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES;
  VkPhysicalDeviceRayQueryFeaturesKHR supported_query = {};
  supported_query.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR;
  supported_query.pNext = &supported_address;
  VkPhysicalDeviceAccelerationStructureFeaturesKHR supported_acceleration = {};
  supported_acceleration.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR;
  supported_acceleration.pNext = &supported_query;
  VkPhysicalDeviceFeatures2 supported = {};
  supported.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
  supported.pNext = &supported_acceleration;
  get_features(physical_device, &supported);
  if (supported_acceleration.accelerationStructure == VK_FALSE || supported_query.rayQuery == VK_FALSE
      || supported_address.bufferDeviceAddress == VK_FALSE) {
    *why_not = "the GPU lacks accelerationStructure, rayQuery or bufferDeviceAddress";
    return false;
  }

  // The request's feature structs (the game's, NGX's or Streamline's).
  VkPhysicalDeviceVulkan12Features* request12 = nullptr;
  VkPhysicalDeviceBufferDeviceAddressFeatures* request_address = nullptr;
  VkPhysicalDeviceAccelerationStructureFeaturesKHR* request_acceleration = nullptr;
  VkPhysicalDeviceRayQueryFeaturesKHR* request_query = nullptr;
  bool individual12 = false;
  for (auto* next = static_cast<const VkBaseInStructure*>(info->pNext); next != nullptr; next = next->pNext) {
    auto* writable = const_cast<VkBaseInStructure*>(next);
    switch (next->sType) {
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES:
        request12 = reinterpret_cast<VkPhysicalDeviceVulkan12Features*>(writable);
        break;
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES:
        request_address = reinterpret_cast<VkPhysicalDeviceBufferDeviceAddressFeatures*>(writable);
        individual12 = true;
        break;
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR:
        request_acceleration = reinterpret_cast<VkPhysicalDeviceAccelerationStructureFeaturesKHR*>(writable);
        break;
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR:
        request_query = reinterpret_cast<VkPhysicalDeviceRayQueryFeaturesKHR*>(writable);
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
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES:
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES:
        individual12 = true;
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
  std::string how_address;
  if (request12 != nullptr) {
    enable(&request12->bufferDeviceAddress);
    how_address = "in the request's Vulkan 1.2 features";
  } else if (request_address != nullptr) {
    enable(&request_address->bufferDeviceAddress);
    how_address = "in the request's buffer-device-address struct";
  } else if (core12 && !individual12) {
    amendment->vulkan12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    amendment->vulkan12.bufferDeviceAddress = VK_TRUE;
    prepend(&amendment->vulkan12);
    how_address = "in a new Vulkan 1.2 features struct";
  } else {
    amendment->buffer_device_address.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES;
    amendment->buffer_device_address.bufferDeviceAddress = VK_TRUE;
    prepend(&amendment->buffer_device_address);
    how_address = "in a new buffer-device-address struct";
  }
  if (request_acceleration != nullptr) {
    enable(&request_acceleration->accelerationStructure);
  } else {
    amendment->acceleration.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR;
    amendment->acceleration.accelerationStructure = VK_TRUE;
    prepend(&amendment->acceleration);
  }
  if (request_query != nullptr) {
    enable(&request_query->rayQuery);
  } else {
    amendment->ray_query.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR;
    amendment->ray_query.rayQuery = VK_TRUE;
    prepend(&amendment->ray_query);
  }
  // Dec 9 2026 (bug skim item 6): the RT shaders use 64-bit integers (uint64_t addresses), which need shaderInt64; it was
  // never requested (both drivers accepted it, the spec does not). In the request's core features (pEnabledFeatures or a
  // VkPhysicalDeviceFeatures2 in the chain), else our own copy of the core features; only when the GPU supports it.
  std::string how_int64 = "not supported";
  if (supported.features.shaderInt64 != VK_FALSE) {
    VkPhysicalDeviceFeatures2* request_core2 = nullptr;
    for (auto* next = static_cast<const VkBaseInStructure*>(info->pNext); next != nullptr; next = next->pNext) {
      if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2) {
        request_core2 = reinterpret_cast<VkPhysicalDeviceFeatures2*>(const_cast<VkBaseInStructure*>(next));
      }
    }
    if (info->pEnabledFeatures != nullptr) {
      enable(&const_cast<VkPhysicalDeviceFeatures*>(info->pEnabledFeatures)->shaderInt64);
      how_int64 = "in the request's core features";
    } else if (request_core2 != nullptr) {
      enable(&request_core2->features.shaderInt64);
      how_int64 = "in the request's features2";
    } else {
      amendment->core = {};
      amendment->core.shaderInt64 = VK_TRUE;
      info->pEnabledFeatures = &amendment->core;
      how_int64 = "in our own core features";
    }
  }

  // Dec 12 2026 (glass match check, test builds): the game's patched glass pixel shaders mark where they drew
  // (rt_poc_parts/glass_in_shader.inl), which needs fragmentStoresAndAtomics; enabled like shaderInt64, only when the GPU
  // supports it (the core features now in force: the request's, its features2, or our own copy).
  std::string how_fragment_stores = "not requested (RtPocGlassCheck=0)";
  if (!rt_poc::GlassCheckRequested()) {
    // Dec 12 2026: only for the match check (three crashes at the menu with it on and the check off: being bisected).
  } else if (supported.features.fragmentStoresAndAtomics == VK_FALSE) {
    how_fragment_stores = "not supported";
  } else {
    VkPhysicalDeviceFeatures2* request_core2 = nullptr;
    for (auto* next = static_cast<const VkBaseInStructure*>(info->pNext); next != nullptr; next = next->pNext) {
      if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2) {
        request_core2 = reinterpret_cast<VkPhysicalDeviceFeatures2*>(const_cast<VkBaseInStructure*>(next));
      }
    }
    if (info->pEnabledFeatures != nullptr) {
      enable(&const_cast<VkPhysicalDeviceFeatures*>(info->pEnabledFeatures)->fragmentStoresAndAtomics);
      how_fragment_stores = "on";
    } else if (request_core2 != nullptr) {
      enable(&request_core2->features.fragmentStoresAndAtomics);
      how_fragment_stores = "on (features2)";
    } else {
      amendment->core = {};
      amendment->core.fragmentStoresAndAtomics = VK_TRUE;
      info->pEnabledFeatures = &amendment->core;
      how_fragment_stores = "on (our own core features)";
    }
    rt_poc::NoteFragmentStores(true);
  }

  // Extensions: the request's, plus the ray-tracing ones.
  amendment->extensions.assign(info->ppEnabledExtensionNames, info->ppEnabledExtensionNames + info->enabledExtensionCount);
  std::string added;
  for (const auto& name : required) {
    const bool present = std::any_of(
        amendment->extensions.begin(), amendment->extensions.end(),
        [&name](const char* existing) { return existing != nullptr && name == existing; });
    if (present) continue;
    amendment->extensions.push_back(name.c_str());
    if (!added.empty()) added += ", ";
    added += name;
  }
  amendment->extension_names.clear();
  for (const char* name : amendment->extensions) amendment->extension_names.emplace_back(name != nullptr ? name : "");
  amendment->extensions.clear();
  for (const auto& name : amendment->extension_names) amendment->extensions.push_back(name.c_str());
  info->enabledExtensionCount = static_cast<std::uint32_t>(amendment->extensions.size());
  info->ppEnabledExtensionNames = amendment->extensions.data();
  amendment->text = std::format(
      "Vulkan {}.{} instance; extensions added: {}; bufferDeviceAddress {}; shaderInt64 {}; fragmentStoresAndAtomics {}",
      VK_API_VERSION_MAJOR(instance_api_version), VK_API_VERSION_MINOR(instance_api_version),
      added.empty() ? std::string("none") : added, how_address, how_int64, how_fragment_stores);
  return true;
}
#endif

VKAPI_ATTR VkResult VKAPI_CALL HookCreateDevice(
    VkPhysicalDevice physical_device,
    const VkDeviceCreateInfo* create_info,
    const VkAllocationCallbacks* allocator,
    VkDevice* device) {
  Trace("HookCreateDevice: enter");
  if (create_info == nullptr || device == nullptr) return VK_ERROR_INITIALIZATION_FAILED;
  const auto instance_state = FindInstance(physical_device);
  if (instance_state == nullptr || reshade_create_device == nullptr
      || reshade_get_instance_proc_addr == nullptr || reshade_get_device_proc_addr == nullptr) {
    Trace("HookCreateDevice: bootstrap state unavailable");
    return reshade_create_device != nullptr
               ? reshade_create_device(physical_device, create_info, allocator, device)
               : VK_ERROR_INITIALIZATION_FAILED;
  }

  bool ngx_extensions_enabled = false;
  std::vector<std::string> extension_storage;
  std::vector<const char*> enabled_extensions;
  VkDeviceCreateInfo amended_create_info = *create_info;
  if (instance_state->ngx_extensions_enabled) {
    std::vector<std::string> required;
    ngx_extensions_enabled = ReadCachedNgxExtensions(false, &required)
                             && PhysicalDeviceSupportsRequiredExtensions(
                                 reshade_get_instance_proc_addr,
                                 instance_state->instance,
                                 physical_device,
                                 required)
                             && BuildCachedExtensionList(
                                 create_info->enabledExtensionCount,
                                 create_info->ppEnabledExtensionNames,
                                 required,
                                 &extension_storage,
                                 &enabled_extensions);
    if (ngx_extensions_enabled) {
      amended_create_info.enabledExtensionCount =
          static_cast<std::uint32_t>(enabled_extensions.size());
      amended_create_info.ppEnabledExtensionNames = enabled_extensions.data();
    }
    Trace(ngx_extensions_enabled
              ? "vkCreateDevice: NGX device extensions appended"
              : "vkCreateDevice: NGX device extensions unavailable; native fallback");
  }

  // NVIDIA DLSS frame generation: Streamline starts and says what the device needs (only
  // with NVIDIA DLSS chosen; the request is changed further down).
  fg_streamline::DeviceNeeds streamline_needs;
  if (FrameGenerationChoiceAtStartup() == kFrameGenerationNvidia) {
    Trace("vkCreateDevice: NVIDIA DLSS frame generation setup");
    (void)fg_streamline::PrepareDevice(
        {
            .instance = instance_state->instance,
            .physical_device = physical_device,
            .get_instance_proc_addr = reshade_get_instance_proc_addr,
            .create_info = &amended_create_info,
            .instance_extensions = &instance_state->enabled_extensions,
            .instance_api_version = instance_state->api_version,
        },
        &streamline_needs);
  }

  // Frame generation queues (phase 2): only with AMD FSR frame generation at startup.
  const bool frame_generation_requested = FrameGenerationRequestedAtStartup();
  std::vector<VkDeviceQueueCreateInfo> frame_generation_queue_infos;
  std::vector<std::vector<float>> frame_generation_priorities;
  FrameGenerationQueuePlan frame_generation_plan;
  if (frame_generation_requested) {
    Trace("vkCreateDevice: plan frame generation queues");
    frame_generation_plan = PlanFrameGenerationQueues(
        instance_state->instance,
        physical_device,
        *create_info,
        &frame_generation_queue_infos,
        &frame_generation_priorities);
  }
  VkDeviceCreateInfo device_create_info = amended_create_info;
  if (frame_generation_plan.added_any) {
    device_create_info.queueCreateInfoCount =
        static_cast<std::uint32_t>(frame_generation_queue_infos.size());
    device_create_info.pQueueCreateInfos = frame_generation_queue_infos.data();
  }
  VkLayerDeviceCreateInfo* const layer_link = FindDeviceLayerLink(*create_info);
  VkLayerDeviceLink* const saved_layer_info =
      layer_link != nullptr ? layer_link->u.pLayerInfo : nullptr;
  const PFN_vkSetDeviceLoaderData set_loader_data = FindDeviceLoaderDataCallback(*create_info);

  // Frame generation swapchain (phase 3): timeline semaphores, then the add-on below
  // ReShade. Both only with the frame generation queues chosen.
  TimelineSemaphoreAmendment timeline_amendment;
  FrameGenerationDiagnostics frame_generation_diagnostics;
  bool frame_generation_timeline = false;
  bool frame_generation_below_reshade = false;
  if (frame_generation_requested && frame_generation_plan.present.valid
      && frame_generation_plan.acquire.valid && layer_link != nullptr) {
    Trace("vkCreateDevice: frame generation timeline semaphores and layer link");
    frame_generation_timeline = AmendForTimelineSemaphores(
        instance_state->instance, physical_device, &device_create_info, &timeline_amendment);
    if (frame_generation_timeline) {
      AmendForFrameGenerationDiagnostics(
          instance_state->instance,
          physical_device,
          &device_create_info,
          &timeline_amendment,
          &frame_generation_diagnostics);
      frame_generation_below_reshade = fg_swapchain::InstallBelowReShade(layer_link);
    }
  }

  // NVIDIA DLSS frame generation: Streamline's extensions, features and queues, then the
  // add-on below ReShade (fg_swapchain.hpp in its NVIDIA mode).
  StreamlineDeviceAmendment streamline_amendment;
  bool streamline_amended = false;
  bool streamline_below_reshade = false;
  if (streamline_needs.attach) {
    std::string why_not;
    if (layer_link == nullptr) {
      fg_streamline::CancelDevice("the Vulkan loader gave no layer link to go below ReShade");
    } else {
      Trace("vkCreateDevice: NVIDIA DLSS device changes and layer link");
      VkDeviceCreateInfo streamline_create_info = device_create_info;
      if (!AmendForStreamline(
              instance_state->instance,
              physical_device,
              streamline_needs,
              &streamline_create_info,
              &streamline_amendment,
              &why_not)) {
        fg_streamline::CancelDevice(why_not);
      } else {
        streamline_below_reshade = fg_swapchain::InstallBelowReShade(layer_link);
        if (streamline_below_reshade) {
          device_create_info = streamline_create_info;
          streamline_amended = true;
          reshade::log::message(
              reshade::log::level::info,
              ("Detroit FG: NVIDIA DLSS: device request: " + streamline_amendment.text + ".").c_str());
        } else {
          streamline_amendment.Restore();
          fg_streamline::CancelDevice("the add-on could not go below ReShade");
        }
      }
    }
  }

#ifdef DETROIT_RT_POC
  // Ray-tracing proof of concept: last, so it sees Streamline's and NGX's changes.
  RayTracingDeviceAmendment ray_tracing_amendment;
  bool ray_tracing_amended = false;
  std::string ray_tracing_text = "not requested";
  if (rt_poc::DeviceFeaturesWanted()) {
    VkDeviceCreateInfo ray_tracing_info = device_create_info;
    std::string why_not;
    if (AmendForRayTracing(
            instance_state->instance, physical_device, instance_state->api_version, &ray_tracing_info,
            &ray_tracing_amendment, &why_not)) {
      device_create_info = ray_tracing_info;
      ray_tracing_amended = true;
      ray_tracing_text = ray_tracing_amendment.text;
    } else {
      ray_tracing_text = why_not;
    }
  }
#else
  constexpr bool ray_tracing_amended = false;
#endif
  // GPU crash reporter (test build only, gpu_crash.hpp): NVIDIA's GPU checkpoints and the driver's fault report for
  // every run, not only with AMD frame generation (which already asked for both above).
  TimelineSemaphoreAmendment crash_amendment;
  FrameGenerationDiagnostics crash_diagnostics;
  bool crash_amended = false;
#ifdef DETROIT_TEST_TOOLS
  if (!frame_generation_diagnostics.checkpoints && !frame_generation_diagnostics.device_fault) {
    VkDeviceCreateInfo crash_info = device_create_info;
    crash_amendment.extensions.assign(
        crash_info.ppEnabledExtensionNames,
        crash_info.ppEnabledExtensionNames + crash_info.enabledExtensionCount);
    AmendForFrameGenerationDiagnostics(
        instance_state->instance, physical_device, &crash_info, &crash_amendment, &crash_diagnostics);
    if (crash_diagnostics.checkpoints || crash_diagnostics.device_fault || crash_diagnostics.binding_report) {
      device_create_info = crash_info;
      crash_amended = true;
    }
  }
#endif
  VkResult result =
      reshade_create_device(physical_device, &device_create_info, allocator, device);
  timeline_amendment.Restore();
  streamline_amendment.Restore();
#ifdef DETROIT_RT_POC
  ray_tracing_amendment.Restore();
  const bool ray_tracing_on = ray_tracing_amended && result == VK_SUCCESS;
  if (result != VK_SUCCESS && ray_tracing_amended) {
    ray_tracing_text = std::format(
        "the driver refused the device with ray tracing (result {}); the game's own request was used",
        static_cast<int>(result));
  }
#endif
  bool frame_generation_queues_rejected = false;
  if (result != VK_SUCCESS && layer_link != nullptr
      && (frame_generation_plan.added_any || frame_generation_timeline
          || frame_generation_below_reshade || streamline_amended || streamline_below_reshade
          || ray_tracing_amended || crash_amended)) {
    // Never let frame generation stop the game from starting: retry with the game's own
    // request, the loader's link put back first.
    Trace("vkCreateDevice: failed with frame generation changes; retrying without them");
    if (streamline_amended || streamline_below_reshade) {
      fg_streamline::CancelDevice(std::format(
          "the driver refused the device with Streamline's changes (result {}); the game's own request "
          "was used",
          static_cast<int>(result)));
    }
    frame_generation_queues_rejected = true;
    frame_generation_plan = {};
    if (frame_generation_below_reshade || streamline_below_reshade) fg_swapchain::CancelInstall();
    frame_generation_timeline = false;
    frame_generation_below_reshade = false;
    streamline_amended = false;
    streamline_below_reshade = false;
    layer_link->u.pLayerInfo = saved_layer_info;
    crash_amended = false;
    result = reshade_create_device(physical_device, &amended_create_info, allocator, device);
  }
  // Dec 10 2026 review: the retry above still carries the DLSS (NGX) device extensions. If the driver refused those, the
  // game could not start at all; as a last try use the game's own request unchanged (DLSS then falls back to native).
  if (result != VK_SUCCESS && ngx_extensions_enabled && layer_link != nullptr) {
    Trace("vkCreateDevice: failed with the NGX device extensions; retrying with the game's own request");
    layer_link->u.pLayerInfo = saved_layer_info;
    ngx_extensions_enabled = false;
    result = reshade_create_device(physical_device, create_info, allocator, device);
  }
  if (result != VK_SUCCESS) return result;
  {
    // Which diagnostics the device really got (the frame generation request, or the reporter's own).
    const bool fg_diagnostics = frame_generation_timeline;
    gpu_crash::OnDeviceCreated(
        *device, reshade_get_device_proc_addr,
        (fg_diagnostics && frame_generation_diagnostics.checkpoints) || (crash_amended && crash_diagnostics.checkpoints),
        (fg_diagnostics && frame_generation_diagnostics.device_fault)
            || (crash_amended && crash_diagnostics.device_fault));
    gpu_crash::SetExtras(
        (fg_diagnostics && frame_generation_diagnostics.vendor_binary) || (crash_amended && crash_diagnostics.vendor_binary),
        (fg_diagnostics && frame_generation_diagnostics.binding_report)
            || (crash_amended && crash_diagnostics.binding_report));
  }
#ifdef DETROIT_RT_POC
  rt_poc::OnDeviceCreated(
      instance_state->instance, physical_device, reshade_get_instance_proc_addr, *device,
      reshade_get_device_proc_addr, set_loader_data, &device_create_info, ray_tracing_on, ray_tracing_text);
#else
  // The albedo output (Material Colors, all builds since the Dec 2 2026 merge): keeps the next functions. Nothing
  // happens while it is off.
  albedo_probe::OnDeviceCreated(instance_state->instance, physical_device, reshade_get_instance_proc_addr, *device,
                                reshade_get_device_proc_addr);
#endif

  auto state = std::make_shared<DeviceState>();
  state->instance = instance_state->instance;
  state->physical_device = physical_device;
  state->device = *device;
  state->next_get_instance_proc_addr = reshade_get_instance_proc_addr;
  state->next_get_device_proc_addr = reshade_get_device_proc_addr;
  state->next_update_descriptor_sets =
      reinterpret_cast<PFN_vkUpdateDescriptorSets>(
          reshade_get_device_proc_addr(*device, "vkUpdateDescriptorSets"));
  state->next_create_descriptor_update_template =
      reinterpret_cast<PFN_vkCreateDescriptorUpdateTemplate>(
          reshade_get_device_proc_addr(
              *device, "vkCreateDescriptorUpdateTemplate"));
  if (state->next_create_descriptor_update_template == nullptr) {
    state->next_create_descriptor_update_template =
        reinterpret_cast<PFN_vkCreateDescriptorUpdateTemplate>(
            reshade_get_device_proc_addr(
                *device, "vkCreateDescriptorUpdateTemplateKHR"));
  }
  state->next_destroy_descriptor_update_template =
      reinterpret_cast<PFN_vkDestroyDescriptorUpdateTemplate>(
          reshade_get_device_proc_addr(
              *device, "vkDestroyDescriptorUpdateTemplate"));
  if (state->next_destroy_descriptor_update_template == nullptr) {
    state->next_destroy_descriptor_update_template =
        reinterpret_cast<PFN_vkDestroyDescriptorUpdateTemplate>(
            reshade_get_device_proc_addr(
                *device, "vkDestroyDescriptorUpdateTemplateKHR"));
  }
  state->next_update_descriptor_set_with_template =
      reinterpret_cast<PFN_vkUpdateDescriptorSetWithTemplate>(
          reshade_get_device_proc_addr(
              *device, "vkUpdateDescriptorSetWithTemplate"));
  if (state->next_update_descriptor_set_with_template == nullptr) {
    state->next_update_descriptor_set_with_template =
        reinterpret_cast<PFN_vkUpdateDescriptorSetWithTemplate>(
            reshade_get_device_proc_addr(
                *device, "vkUpdateDescriptorSetWithTemplateKHR"));
  }
  state->next_bind_buffer_memory = reinterpret_cast<PFN_vkBindBufferMemory>(
      reshade_get_device_proc_addr(*device, "vkBindBufferMemory"));
  state->next_get_buffer_memory_requirements = reinterpret_cast<PFN_vkGetBufferMemoryRequirements>(
      reshade_get_device_proc_addr(*device, "vkGetBufferMemoryRequirements"));
  state->next_bind_buffer_memory2 = reinterpret_cast<PFN_vkBindBufferMemory2>(
      reshade_get_device_proc_addr(*device, "vkBindBufferMemory2"));
  if (state->next_bind_buffer_memory2 == nullptr) {
    state->next_bind_buffer_memory2 =
        reinterpret_cast<PFN_vkBindBufferMemory2>(
            reshade_get_device_proc_addr(*device, "vkBindBufferMemory2KHR"));
  }
  state->next_destroy_buffer = reinterpret_cast<PFN_vkDestroyBuffer>(
      reshade_get_device_proc_addr(*device, "vkDestroyBuffer"));
  state->next_free_memory = reinterpret_cast<PFN_vkFreeMemory>(
      reshade_get_device_proc_addr(*device, "vkFreeMemory"));
  state->next_map_memory = reinterpret_cast<PFN_vkMapMemory>(
      reshade_get_device_proc_addr(*device, "vkMapMemory"));
  state->next_unmap_memory = reinterpret_cast<PFN_vkUnmapMemory>(
      reshade_get_device_proc_addr(*device, "vkUnmapMemory"));
  state->next_begin_command_buffer =
      reinterpret_cast<PFN_vkBeginCommandBuffer>(
          reshade_get_device_proc_addr(*device, "vkBeginCommandBuffer"));
  state->next_end_command_buffer = reinterpret_cast<PFN_vkEndCommandBuffer>(
      reshade_get_device_proc_addr(*device, "vkEndCommandBuffer"));
  state->next_queue_submit = reinterpret_cast<PFN_vkQueueSubmit>(
      reshade_get_device_proc_addr(*device, "vkQueueSubmit"));
  state->next_wait_for_fences = reinterpret_cast<PFN_vkWaitForFences>(
      reshade_get_device_proc_addr(*device, "vkWaitForFences"));
  state->next_create_fence = reinterpret_cast<PFN_vkCreateFence>(
      reshade_get_device_proc_addr(*device, "vkCreateFence"));
  state->next_destroy_fence = reinterpret_cast<PFN_vkDestroyFence>(
      reshade_get_device_proc_addr(*device, "vkDestroyFence"));
  state->next_cmd_pipeline_barrier = reinterpret_cast<PFN_vkCmdPipelineBarrier>(
      reshade_get_device_proc_addr(*device, "vkCmdPipelineBarrier"));
  state->next_create_command_pool = reinterpret_cast<PFN_vkCreateCommandPool>(
      reshade_get_device_proc_addr(*device, "vkCreateCommandPool"));
  state->next_allocate_command_buffers =
      reinterpret_cast<PFN_vkAllocateCommandBuffers>(
          reshade_get_device_proc_addr(*device, "vkAllocateCommandBuffers"));
  state->next_free_command_buffers =
      reinterpret_cast<PFN_vkFreeCommandBuffers>(
          reshade_get_device_proc_addr(*device, "vkFreeCommandBuffers"));
  state->next_destroy_command_pool =
      reinterpret_cast<PFN_vkDestroyCommandPool>(
          reshade_get_device_proc_addr(*device, "vkDestroyCommandPool"));
  state->next_cmd_bind_pipeline = reinterpret_cast<PFN_vkCmdBindPipeline>(
      reshade_get_device_proc_addr(*device, "vkCmdBindPipeline"));
  state->next_cmd_bind_descriptor_sets =
      reinterpret_cast<PFN_vkCmdBindDescriptorSets>(
          reshade_get_device_proc_addr(*device, "vkCmdBindDescriptorSets"));
  state->next_cmd_push_constants = reinterpret_cast<PFN_vkCmdPushConstants>(
      reshade_get_device_proc_addr(*device, "vkCmdPushConstants"));
  state->next_create_pipeline_layout = reinterpret_cast<PFN_vkCreatePipelineLayout>(
      reshade_get_device_proc_addr(*device, "vkCreatePipelineLayout"));
  state->next_destroy_pipeline_layout = reinterpret_cast<PFN_vkDestroyPipelineLayout>(
      reshade_get_device_proc_addr(*device, "vkDestroyPipelineLayout"));
  state->supported_executable = executable_verified.load(std::memory_order_acquire);
  state->ngx_extensions_enabled = ngx_extensions_enabled;
  state->identity = next_device_identity.fetch_add(1u, std::memory_order_relaxed);

  const auto get_memory_properties =
      reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(
          reshade_get_instance_proc_addr(
              instance_state->instance, "vkGetPhysicalDeviceMemoryProperties"));
  if (get_memory_properties != nullptr) {
    Trace("vkCreateDevice: query memory properties");
    get_memory_properties(physical_device, &state->memory_properties);
  }

  const auto get_physical_device_properties =
      reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(
          reshade_get_instance_proc_addr(
              instance_state->instance, "vkGetPhysicalDeviceProperties"));
  if (get_physical_device_properties != nullptr) {
    VkPhysicalDeviceProperties properties = {};
    get_physical_device_properties(physical_device, &properties);
    state->min_uniform_buffer_offset_alignment = std::max<VkDeviceSize>(
        properties.limits.minUniformBufferOffsetAlignment, 1u);
  }

  const auto get_queue_family_properties =
      reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(
          reshade_get_instance_proc_addr(
              instance_state->instance, "vkGetPhysicalDeviceQueueFamilyProperties"));
  if (get_queue_family_properties != nullptr) {
    Trace("vkCreateDevice: query queue families");
    std::uint32_t family_count = 0u;
    get_queue_family_properties(physical_device, &family_count, nullptr);
    std::vector<VkQueueFamilyProperties> families(family_count);
    get_queue_family_properties(physical_device, &family_count, families.data());
    for (std::uint32_t index = 0u; index < create_info->queueCreateInfoCount; ++index) {
      const auto& queue = create_info->pQueueCreateInfos[index];
      if (queue.queueCount != 0u && queue.queueFamilyIndex < families.size()
          && (families[queue.queueFamilyIndex].queueFlags & VK_QUEUE_GRAPHICS_BIT) != 0u) {
        state->graphics_queue_family = queue.queueFamilyIndex;
        break;
      }
    }
  }

  if (state->graphics_queue_family != std::numeric_limits<std::uint32_t>::max()) {
    Trace("vkCreateDevice: resolve graphics queue");
    const auto get_device_queue = reinterpret_cast<PFN_vkGetDeviceQueue>(
        reshade_get_device_proc_addr(*device, "vkGetDeviceQueue"));
    if (get_device_queue != nullptr) {
      get_device_queue(
          *device,
          state->graphics_queue_family,
          state->graphics_queue_index,
          &state->graphics_queue);
    }
  }

  state->frame_generation_requested = frame_generation_requested;
  std::string frame_generation_text = "off at startup, no queues changed";
  if (frame_generation_requested) {
    if (frame_generation_queues_rejected) {
      frame_generation_text =
          "on, but the device refused the frame generation changes; created without them";
    } else {
      frame_generation_text =
          "on; queues " + DescribeFrameGenerationQueue("present", frame_generation_plan.present)
          + ", " + DescribeFrameGenerationQueue("image acquire", frame_generation_plan.acquire)
          + (frame_generation_below_reshade ? "; timeline semaphores on; below ReShade"
             : frame_generation_plan.present.valid && frame_generation_plan.acquire.valid
                 ? (frame_generation_timeline ? "; could not get below ReShade"
                                              : "; timeline semaphores not available")
                 : "; frame generation swapchain off");
      const auto get_device_queue = reinterpret_cast<PFN_vkGetDeviceQueue>(
          reshade_get_device_proc_addr(*device, "vkGetDeviceQueue"));
      if (get_device_queue != nullptr) {
        if (frame_generation_plan.present.valid) {
          get_device_queue(
              *device,
              frame_generation_plan.present.family,
              frame_generation_plan.present.index,
              &state->frame_generation_present_queue);
          state->frame_generation_present_family = frame_generation_plan.present.family;
          state->frame_generation_present_borrowed = !frame_generation_plan.present.added;
        }
        if (frame_generation_plan.acquire.valid) {
          get_device_queue(
              *device,
              frame_generation_plan.acquire.family,
              frame_generation_plan.acquire.index,
              &state->frame_generation_acquire_queue);
          state->frame_generation_acquire_family = frame_generation_plan.acquire.family;
          state->frame_generation_acquire_borrowed = !frame_generation_plan.acquire.added;
        }
        // These queues were fetched below the loader's entry point, so the loader's data
        // is written into them here, as a layer must (the game's own queues have it).
        if (frame_generation_below_reshade && set_loader_data != nullptr) {
          if (state->frame_generation_present_queue != VK_NULL_HANDLE) {
            (void)set_loader_data(*device, state->frame_generation_present_queue);
          }
          if (state->frame_generation_acquire_queue != VK_NULL_HANDLE) {
            (void)set_loader_data(*device, state->frame_generation_acquire_queue);
          }
        }
      }
    }
  }

  if (frame_generation_below_reshade) {
    Trace("vkCreateDevice: frame generation swapchain setup");
    fg_swapchain::OnDeviceCreated({
        .instance = state->instance,
        .physical_device = physical_device,
        .get_instance_proc_addr = reshade_get_instance_proc_addr,
        .device = *device,
        .game_queue = state->graphics_queue,
        .game_family = state->graphics_queue_family,
        .present_queue = state->frame_generation_present_queue,
        .present_family = state->frame_generation_present_family,
        .acquire_queue = state->frame_generation_acquire_queue,
        .acquire_family = state->frame_generation_acquire_family,
        .gpu_checkpoints = frame_generation_diagnostics.checkpoints,
        .device_fault = frame_generation_diagnostics.device_fault,
        .set_loader_data = set_loader_data,
        // The HUD-less copy's compute passes put the game's compute bindings back.
        .replay_compute_bindings = &RestoreGameComputeBindings,
    });
  }

  // NVIDIA DLSS frame generation: Streamline's queues (fetched through ReShade, so the
  // lower layer records them; the loader's data is written into them as for AMD's), the
  // lower layer in its NVIDIA mode, then the device handed to Streamline.
  if (streamline_below_reshade) {
    Trace("vkCreateDevice: NVIDIA DLSS attach");
    std::array<VkQueue, 4> streamline_queues = {};
    const auto get_device_queue = reinterpret_cast<PFN_vkGetDeviceQueue>(
        reshade_get_device_proc_addr(*device, "vkGetDeviceQueue"));
    const auto fetch = [&](const StreamlineQueue& queue, std::uint32_t offset, std::size_t slot) {
      if (!queue.valid || get_device_queue == nullptr || slot >= streamline_queues.size()) return;
      get_device_queue(*device, queue.family, queue.index + offset, &streamline_queues[slot]);
      if (streamline_queues[slot] != VK_NULL_HANDLE && set_loader_data != nullptr) {
        (void)set_loader_data(*device, streamline_queues[slot]);
      }
    };
    fetch(streamline_amendment.graphics, 0u, 0u);
    for (std::uint32_t i = 0u; i < streamline_needs.compute_queues && i < 2u; ++i) {
      fetch(streamline_amendment.compute, i, 1u + i);
    }
    if (streamline_amendment.native_optical_flow) fetch(streamline_amendment.optical_flow_queue, 0u, 3u);
    fg_swapchain::OnDeviceCreated({
        .instance = state->instance,
        .physical_device = physical_device,
        .get_instance_proc_addr = reshade_get_instance_proc_addr,
        .device = *device,
        .game_queue = state->graphics_queue,
        .game_family = state->graphics_queue_family,
        .set_loader_data = set_loader_data,
        .replay_compute_bindings = &RestoreGameComputeBindings,
        .streamline = true,
        .streamline_queues = streamline_queues,
        .streamline_connect = &fg_streamline::ConnectDevice,
    });
    fg_streamline::AttachDevice({
        .instance = state->instance,
        .app_physical_device = fg_swapchain::ApplicationPhysicalDevice(),
        .device = *device,
        .get_device_proc_addr = fg_swapchain::StreamlineDeviceProcAddr(),
        .graphics_family = streamline_amendment.graphics.family,
        .graphics_index = streamline_amendment.graphics.index,
        .graphics_flags = streamline_amendment.graphics.flags,
        .compute_family = streamline_amendment.compute.family,
        .compute_index = streamline_amendment.compute.index,
        .compute_flags = streamline_amendment.compute.flags,
        .optical_flow_family = streamline_amendment.optical_flow_queue.family,
        .optical_flow_index = streamline_amendment.optical_flow_queue.index,
        .optical_flow_flags = streamline_amendment.optical_flow_queue.flags,
        .native_optical_flow = streamline_amendment.native_optical_flow,
        .reshade_create_surface = reinterpret_cast<PFN_vkVoidFunction>(reshade_create_win32_surface),
        .reshade_destroy_surface = reinterpret_cast<PFN_vkVoidFunction>(reshade_destroy_surface),
    });
  }

  Trace("vkCreateDevice: frame generation probe");
  RecordFrameGenerationDeviceProbe(
      state->instance,
      physical_device,
      *device,
      create_info,
      state->graphics_queue,
      frame_generation_text);

  const auto adapter_result = state->adapter_runtime.Initialize({
      .instance = state->instance,
      .physical_device = state->physical_device,
      .device = state->device,
      .get_instance_proc_addr = state->next_get_instance_proc_addr,
      .get_device_proc_addr = state->next_get_device_proc_addr,
      .memory_properties = state->memory_properties,
      .maximum_scratch_bundles = static_cast<std::uint32_t>(
          kMaximumAdapterScratchBundles),
  });
  state->adapter_available = adapter_result.Succeeded();
  Trace(state->adapter_available
            ? "vkCreateDevice: DLSS format adapter initialized"
            : "vkCreateDevice: DLSS format adapter unavailable; native fallback");

  state->sssr_available = state->sssr_runtime.Initialize({
      .instance = state->instance,
      .physical_device = state->physical_device,
      .device = state->device,
      .get_instance_proc_addr = state->next_get_instance_proc_addr,
      .get_device_proc_addr = state->next_get_device_proc_addr,
      .memory_properties = state->memory_properties,
  });
  Trace(state->sssr_available
            ? "vkCreateDevice: SSSR runtime initialized"
            : std::string("vkCreateDevice: SSSR runtime unavailable: ")
                  + state->sssr_runtime.LastError());

  state->xegtao_available = state->xegtao_runtime.Initialize({
      .instance = state->instance,
      .physical_device = state->physical_device,
      .device = state->device,
      .get_instance_proc_addr = state->next_get_instance_proc_addr,
      .get_device_proc_addr = state->next_get_device_proc_addr,
      .memory_properties = state->memory_properties,
  });
  Trace(state->xegtao_available
            ? "vkCreateDevice: XeGTAO runtime initialized"
            : std::string("vkCreateDevice: XeGTAO runtime unavailable: ")
                  + state->xegtao_runtime.LastError());

  bool installed_as_fast_device = false;
  const auto device_dispatch_key = DispatchKey(*device);
  {
    const std::lock_guard lock(state_mutex);
    devices[device_dispatch_key] = state;
    if (state->graphics_queue != VK_NULL_HANDLE && active_device.expired()) {
      active_device = state;
      active_device_identity.store(state->identity, std::memory_order_release);
      installed_as_fast_device = true;
    }
    device_registry_generation.fetch_add(1u, std::memory_order_release);
  }
  if (installed_as_fast_device) {
    fast_begin_command_buffer.store(
        state->next_begin_command_buffer, std::memory_order_relaxed);
    fast_update_descriptor_sets.store(
        state->next_update_descriptor_sets, std::memory_order_relaxed);
    fast_cmd_bind_descriptor_sets.store(
        state->next_cmd_bind_descriptor_sets, std::memory_order_relaxed);
    fast_command_dispatch_key.store(
        device_dispatch_key, std::memory_order_release);
  }
  Trace("vkCreateDevice: state installed; return success");
  return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL HookDestroyDevice(
    VkDevice device,
    const VkAllocationCallbacks* allocator) {
  Trace("vkDestroyDevice: enter");
#ifdef DETROIT_RT_POC
  rt_poc::OnDeviceDestroyed(device);
#endif
  const auto state = FindDevice(device);
  PFN_vkDestroyDevice trampoline = nullptr;
  if (state != nullptr && state->next_get_device_proc_addr != nullptr) {
    trampoline = reinterpret_cast<PFN_vkDestroyDevice>(
        state->next_get_device_proc_addr(device, "vkDestroyDevice"));
  }
  if (trampoline == nullptr && reshade_get_device_proc_addr != nullptr) {
    trampoline = reinterpret_cast<PFN_vkDestroyDevice>(
        reshade_get_device_proc_addr(device, "vkDestroyDevice"));
  }
  if (state == nullptr) {
    if (trampoline != nullptr
        && trampoline != reinterpret_cast<PFN_vkDestroyDevice>(
                             &HookDestroyDevice)) {
      trampoline(device, allocator);
      Trace("vkDestroyDevice: untracked device forwarded");
    } else {
      Trace("vkDestroyDevice: untracked device downstream unavailable");
    }
    return;
  }
  if (trampoline == nullptr
      || trampoline
          == reinterpret_cast<PFN_vkDestroyDevice>(&HookDestroyDevice)) {
    Trace("vkDestroyDevice: downstream destroy unavailable; cleanup skipped");
    return;
  }
  state->destroying.store(true, std::memory_order_release);
  fg_swapchain::OnDeviceDestroyed(device);
  fg_streamline::OnDeviceDestroyed();
  const auto device_dispatch_key = DispatchKey(device);
  auto expected_fast_key = device_dispatch_key;
  if (fast_command_dispatch_key.compare_exchange_strong(
          expected_fast_key,
          0u,
          std::memory_order_acq_rel,
          std::memory_order_acquire)) {
    fast_begin_command_buffer.store(nullptr, std::memory_order_relaxed);
    fast_update_descriptor_sets.store(nullptr, std::memory_order_relaxed);
    fast_cmd_bind_descriptor_sets.store(nullptr, std::memory_order_relaxed);
  }
  {
    const std::lock_guard lock(state_mutex);
    if (active_device.lock() == state) {
      active_device.reset();
      active_device_identity.store(0u, std::memory_order_release);
    }
    devices.erase(DispatchKey(device));
    device_registry_generation.fetch_add(1u, std::memory_order_release);
  }
  // Vulkan requires the application to finish every submitted command before
  // vkDestroyDevice. Do not add a second device-idle wait at this terminal
  // boundary: it is redundant for a valid application and was able to strand
  // Detroit's shutdown thread inside the NVIDIA driver after Alt+F4.
  Trace("vkDestroyDevice: NGX cleanup begin");
  ForceShutdownNgxForDeviceDestroy(state.get());
  Trace("vkDestroyDevice: NGX cleanup complete");
  Trace("vkDestroyDevice: adapter cleanup begin");
  state->adapter_runtime.Shutdown(false);
  Trace("vkDestroyDevice: adapter cleanup complete");
  state->sssr_runtime.Shutdown();
  state->sssr_available = false;
  state->xegtao_runtime.Shutdown();
  state->xegtao_available = false;
  state->adapter_available = false;
  Trace("vkDestroyDevice: forwarding terminal destroy");
  trampoline(device, allocator);
  Trace("vkDestroyDevice: complete");
  CloseTraceFile();
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL HookGetDeviceProcAddr(
    VkDevice device, const char* name) {
  if (name == nullptr) return nullptr;
  if (std::strcmp(name, "vkGetDeviceProcAddr") == 0) {
    return reinterpret_cast<PFN_vkVoidFunction>(&HookGetDeviceProcAddr);
  }
  if (reshade_get_device_proc_addr == nullptr) return nullptr;
  const auto downstream = reshade_get_device_proc_addr(device, name);
  if (device == VK_NULL_HANDLE) return downstream;
  const auto state = FindDevice(device);
  if (state == nullptr) return downstream;
  if (downstream == nullptr) return nullptr;
  if (std::strcmp(name, "vkDestroyDevice") == 0) {
    return reinterpret_cast<PFN_vkVoidFunction>(&HookDestroyDevice);
  }
  const auto tracked = FindTrackedDeviceFunction(name);
  auto chosen = tracked != nullptr ? tracked : downstream;
#ifdef DETROIT_TEST_TOOLS
  // GPU crash hunt (test build only): the width check sits between the frame buffer guard and what the game would
  // get, so it sees the frame buffers and render passes as the guard passes them on.
  // GPU crash reporter (test build only): watches submit / present / wait results for a lost device.
  if (const auto watched = gpu_crash::Wrap(name, chosen); watched != nullptr) chosen = watched;
  if (const auto checked = width_check::Wrap(name, chosen); checked != nullptr) chosen = checked;
  // Ultrawide menu crash (test build only): the frame buffer guard sits in front (a few create/destroy calls and
  // render pass begins; everything else is handed out unchanged).
  if (const auto guarded = framebuffer_guard::Wrap(name, chosen); guarded != nullptr) return guarded;
#endif
  return chosen;
}

// NVIDIA DLSS frame generation: the game's window surfaces go through Streamline once it
// is connected (it records each surface's window, which DLSS Frame Generation needs).
// Only with NVIDIA DLSS chosen at startup; ReShade's own functions are kept for it
// (reshade_create_win32_surface / reshade_destroy_surface, near the top).
VKAPI_ATTR VkResult VKAPI_CALL HookCreateWin32Surface(
    VkInstance instance,
    const void* create_info,
    const VkAllocationCallbacks* allocator,
    VkSurfaceKHR* surface) {
  return fg_streamline::CreateWin32Surface(instance, create_info, allocator, surface, reshade_create_win32_surface);
}

VKAPI_ATTR void VKAPI_CALL HookDestroySurface(
    VkInstance instance, VkSurfaceKHR surface, const VkAllocationCallbacks* allocator) {
  fg_streamline::DestroySurface(instance, surface, allocator, reshade_destroy_surface);
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL HookGetInstanceProcAddr(
    VkInstance instance, const char* name) {
  if (name == nullptr) return nullptr;
  if (std::strcmp(name, "vkGetInstanceProcAddr") == 0) {
    return reinterpret_cast<PFN_vkVoidFunction>(&HookGetInstanceProcAddr);
  }
  if (std::strcmp(name, "vkGetDeviceProcAddr") == 0) {
    return reinterpret_cast<PFN_vkVoidFunction>(&HookGetDeviceProcAddr);
  }
  if (std::strcmp(name, "vkCreateInstance") == 0) {
    return reinterpret_cast<PFN_vkVoidFunction>(&HookCreateInstance);
  }
  if (reshade_get_instance_proc_addr == nullptr) return nullptr;
  const auto downstream = reshade_get_instance_proc_addr(instance, name);
  if (downstream != nullptr && FrameGenerationChoiceAtStartup() == kFrameGenerationNvidia) {
    if (std::strcmp(name, "vkCreateWin32SurfaceKHR") == 0) {
      reshade_create_win32_surface = reinterpret_cast<fg_streamline::PfnCreateWin32Surface>(downstream);
      return reinterpret_cast<PFN_vkVoidFunction>(&HookCreateWin32Surface);
    }
    if (std::strcmp(name, "vkDestroySurfaceKHR") == 0) {
      reshade_destroy_surface = reinterpret_cast<fg_streamline::PfnDestroySurface>(downstream);
      return reinterpret_cast<PFN_vkVoidFunction>(&HookDestroySurface);
    }
  }
  if (std::strcmp(name, "vkCreateDevice") == 0 && downstream != nullptr) {
    reshade_create_device = reinterpret_cast<PFN_vkCreateDevice>(downstream);
    (void)EnsureInstanceState(instance);
    return reinterpret_cast<PFN_vkVoidFunction>(&HookCreateDevice);
  }
  if (instance == VK_NULL_HANDLE) return downstream;
  const auto state = EnsureInstanceState(instance);
  if (state == nullptr) return downstream;
  if (downstream == nullptr) return nullptr;
  if (std::strcmp(name, "vkDestroyInstance") == 0) {
    return reinterpret_cast<PFN_vkVoidFunction>(&HookDestroyInstance);
  }
  if (std::strcmp(name, "vkDestroyDevice") == 0) {
    return reinterpret_cast<PFN_vkVoidFunction>(&HookDestroyDevice);
  }
  if (const auto tracked = FindTrackedDeviceFunction(name); tracked != nullptr) return tracked;
  return downstream;
}

