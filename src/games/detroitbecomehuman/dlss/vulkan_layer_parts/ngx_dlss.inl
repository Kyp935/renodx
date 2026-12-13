// NVIDIA NGX / DLSS: features, evaluation, command buffers.
// Part of vulkan_layer.cpp: included at its original place inside it (rebuild Phase 2, Dec 11 2026: the code
// was moved unchanged, in the same order; not a standalone header).

NVSDK_NGX_PerfQuality_Value ToNgxQuality() {
  return NVSDK_NGX_PerfQuality_Value_DLAA;
}

std::uint32_t ToNgxCreateFlags(DetroitDlssCreateFlags flags) {
  std::uint32_t ngx_flags = NVSDK_NGX_DLSS_Feature_Flags_None;
  if ((flags & DETROIT_DLSS_CREATE_HDR) != 0u) {
    ngx_flags |= NVSDK_NGX_DLSS_Feature_Flags_IsHDR;
  }
  if ((flags & DETROIT_DLSS_CREATE_MOTION_VECTORS_LOW_RESOLUTION) != 0u) {
    ngx_flags |= NVSDK_NGX_DLSS_Feature_Flags_MVLowRes;
  }
  if ((flags & DETROIT_DLSS_CREATE_DEPTH_INVERTED) != 0u) {
    ngx_flags |= NVSDK_NGX_DLSS_Feature_Flags_DepthInverted;
  }
  if ((flags & DETROIT_DLSS_CREATE_MOTION_VECTORS_JITTERED) != 0u
      && renodx::games::detroitbecomehuman::dlss::g_dlss_mv_jittered.load(std::memory_order_relaxed)) {
    ngx_flags |= NVSDK_NGX_DLSS_Feature_Flags_MVJittered;
  }
  if ((flags & DETROIT_DLSS_CREATE_AUTO_EXPOSURE) != 0u) {
    ngx_flags |= NVSDK_NGX_DLSS_Feature_Flags_AutoExposure;
  }
  return ngx_flags;
}

std::uint64_t CommandBufferBloomBit(std::uint64_t command_buffer) {
  command_buffer ^= command_buffer >> 33u;
  command_buffer *= UINT64_C(0xff51afd7ed558ccd);
  command_buffer ^= command_buffer >> 33u;
  return UINT64_C(1) << (command_buffer & 63u);
}


bool PublishThreadCommandRecordingLocked(
    DeviceState* state,
    std::uint64_t command_buffer,
    ThreadComputeCommandState* local) {
  if (state == nullptr || command_buffer == 0u || local == nullptr
      || !local->recording_active) {
    return false;
  }

  const auto published_generation =
      state->command_buffer_recording_generations.find(command_buffer);
  if (local->recording_generation == 0u) {
    if (published_generation
        != state->command_buffer_recording_generations.end()) {
      return false;
    }
    auto generation = state->next_recording_generation++;
    if (generation == 0u) {
      generation = state->next_recording_generation++;
    }
    local->recording_generation = generation;
  } else if (
      published_generation
          == state->command_buffer_recording_generations.end()
      || published_generation->second != local->recording_generation) {
    // A begin/reset on another recording thread invalidated this TLS entry.
    return false;
  }

  state->command_buffer_recording_generations[command_buffer] =
      local->recording_generation;
  return true;
}

void MarkFeatureRecordingCandidateLocked(
    DeviceState* state, VkCommandBuffer command_buffer) {
  const auto handle = ToOpaque(command_buffer);
  (void)state->feature_recording_candidates.Insert(handle);
  // Overflow intentionally falls back to Bloom-only matching, so even the
  // candidate that exhausted the exact registry must publish its bit.
  state->feature_command_buffer_bloom.fetch_or(
      CommandBufferBloomBit(handle), std::memory_order_release);
}

bool MayBeFeatureRecordingCandidate(
    const DeviceState& state, VkCommandBuffer command_buffer) {
  if (command_buffer == VK_NULL_HANDLE
      || !state.feature_lifecycle_tracking_active.load(
          std::memory_order_acquire)) {
    return false;
  }
  const auto bloom = state.feature_command_buffer_bloom.load(
      std::memory_order_acquire);
  const auto handle = ToOpaque(command_buffer);
  if ((bloom & CommandBufferBloomBit(handle)) == 0u) return false;
  return state.feature_recording_candidates.Overflowed()
         || state.feature_recording_candidates.Contains(handle);
}

void UnmarkFeatureRecordingCandidateLocked(
    DeviceState* state, std::uint64_t command_buffer) {
  if (state == nullptr || command_buffer == 0u) return;
  (void)state->feature_recording_candidates.Erase(command_buffer);
  if (!state->feature_recording_candidates.Overflowed()
      && state->feature_recording_candidates.Empty()) {
    state->feature_command_buffer_bloom.store(0u, std::memory_order_release);
  }
}

// NGX's Vulkan route (Dec 13 2026; notes\Features\Frame generation.md "Open", Gemini review 10 "(a2)").
// DGI runs NGX from inside the layer chain, where a VkPhysicalDevice is the loader's unwrapped object. Anything that
// hands NGX Init's physical device to vulkan-1.dll then makes the loader abort the game: MFG Unlocker's NGX Init hook
// does exactly that (vkGetPhysicalDeviceProperties2 for the LUID; 0xC0000409 at the first DLSS frame, two dumps).
// So NGX now gets what an application would give it for instance / physical-device calls: the application-level
// VkPhysicalDevice and the loader's vkGetInstanceProcAddr. Every device-level function still comes from the layer
// below ReShade, as before (the vkGetDeviceProcAddr given to Init, and device commands asked for through
// vkGetInstanceProcAddr): NGX's GPU work does not pass through ReShade or DGI's own hooks. The same route Streamline has
// used since Dec 5 (fg_streamline_parts\vulkan_lookups.inl). If the application-level GPU cannot be found, NGX gets
// the layer-level handles as before.
VkDevice g_ngx_route_device = VK_NULL_HANDLE;
PFN_vkGetDeviceProcAddr g_ngx_route_device_proc_addr = nullptr;  // the layer below ReShade
PFN_vkGetInstanceProcAddr g_ngx_route_loader_instance_proc_addr = nullptr;  // vulkan-1.dll
std::atomic<std::uint32_t> g_ngx_route_device_lookups{0u};
std::atomic<std::uint32_t> g_ngx_route_loader_lookups{0u};

// Instance-level and physical-device commands (they take the application-level handles through the loader).
bool IsInstanceLevelCommand(std::string_view name) {
  return name.starts_with("vkGetPhysicalDevice") || name.starts_with("vkEnumerate") || name == "vkCreateDevice"
         || name == "vkCreateInstance" || name == "vkDestroyInstance" || name.find("Surface") != std::string_view::npos
         || name.find("DebugUtilsMessenger") != std::string_view::npos
         || name.find("DebugReportCallback") != std::string_view::npos || name == "vkSubmitDebugUtilsMessageEXT"
         || name == "vkGetDeviceProcAddr" || name == "vkGetInstanceProcAddr";
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL NgxGetInstanceProcAddr(VkInstance instance, const char* name) {
  if (name == nullptr) return nullptr;
  const std::string_view command(name);
  if (command == "vkGetInstanceProcAddr") return reinterpret_cast<PFN_vkVoidFunction>(&NgxGetInstanceProcAddr);
  if (command == "vkGetDeviceProcAddr" && g_ngx_route_device_proc_addr != nullptr) {
    g_ngx_route_device_lookups.fetch_add(1u, std::memory_order_relaxed);
    return reinterpret_cast<PFN_vkVoidFunction>(g_ngx_route_device_proc_addr);
  }
  if (!IsInstanceLevelCommand(command) && g_ngx_route_device_proc_addr != nullptr
      && g_ngx_route_device != VK_NULL_HANDLE) {
    if (const PFN_vkVoidFunction function = g_ngx_route_device_proc_addr(g_ngx_route_device, name);
        function != nullptr) {
      g_ngx_route_device_lookups.fetch_add(1u, std::memory_order_relaxed);
      return function;
    }
  }
  g_ngx_route_loader_lookups.fetch_add(1u, std::memory_order_relaxed);
  return g_ngx_route_loader_instance_proc_addr != nullptr ? g_ngx_route_loader_instance_proc_addr(instance, name)
                                                          : nullptr;
}

// The application-level VkPhysicalDevice of the GPU NGX runs on, or VK_NULL_HANDLE. Dec 13 2026 (Gemini's review before
// 1.0.3): matched by the GPU's own deviceUUID (VkPhysicalDeviceIDProperties, Vulkan 1.1), plus its LUID when both
// report one. The old key (vendor, device, pipeline cache UUID, as fsr_backend.cpp and fg_swapchain use) is the same
// for two identical cards on one driver (the pipeline cache UUID belongs to the driver and architecture), so it picked
// the first such card. Now: the UUID decides; the old key alone only when exactly one GPU has it (it cannot be the wrong
// one); several such GPUs without a UUID match = not found (NGX keeps the layer-level handles, as before the route).
// `how` says which way matched (the route log line).
VkPhysicalDevice FindApplicationPhysicalDevice(
    VkInstance instance, VkPhysicalDevice layer_physical_device, PFN_vkGetInstanceProcAddr layer_get_instance_proc_addr,
    PFN_vkGetInstanceProcAddr loader_get_instance_proc_addr, std::string* how) {
  if (how != nullptr) *how = "no match";
  if (instance == VK_NULL_HANDLE || layer_get_instance_proc_addr == nullptr || loader_get_instance_proc_addr == nullptr) {
    return VK_NULL_HANDLE;
  }
  const auto layer_properties = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(
      layer_get_instance_proc_addr(instance, "vkGetPhysicalDeviceProperties"));
  const auto layer_properties2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
      layer_get_instance_proc_addr(instance, "vkGetPhysicalDeviceProperties2"));
  const auto enumerate = reinterpret_cast<PFN_vkEnumeratePhysicalDevices>(
      loader_get_instance_proc_addr(instance, "vkEnumeratePhysicalDevices"));
  const auto app_properties = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(
      loader_get_instance_proc_addr(instance, "vkGetPhysicalDeviceProperties"));
  const auto app_properties2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
      loader_get_instance_proc_addr(instance, "vkGetPhysicalDeviceProperties2"));
  if (layer_properties == nullptr || enumerate == nullptr || app_properties == nullptr) return VK_NULL_HANDLE;
  // The IDs of a GPU (UUID, and LUID when valid) through vkGetPhysicalDeviceProperties2; false when it is missing or the
  // device is older than Vulkan 1.1.
  struct Ids {
    std::uint8_t uuid[VK_UUID_SIZE] = {};
    std::uint8_t luid[VK_LUID_SIZE] = {};
    bool luid_valid = false;
  };
  const auto read_ids = [](PFN_vkGetPhysicalDeviceProperties2 properties2, VkPhysicalDevice gpu, std::uint32_t api,
                           Ids* ids) {
    if (properties2 == nullptr || gpu == VK_NULL_HANDLE || api < VK_API_VERSION_1_1) return false;
    VkPhysicalDeviceIDProperties id = {};
    id.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES;
    VkPhysicalDeviceProperties2 properties = {};
    properties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    properties.pNext = &id;
    properties2(gpu, &properties);
    std::memcpy(ids->uuid, id.deviceUUID, VK_UUID_SIZE);
    std::memcpy(ids->luid, id.deviceLUID, VK_LUID_SIZE);
    ids->luid_valid = id.deviceLUIDValid == VK_TRUE;
    return true;
  };
  VkPhysicalDeviceProperties wanted = {};
  layer_properties(layer_physical_device, &wanted);
  Ids wanted_ids;
  const bool wanted_has_ids = read_ids(layer_properties2, layer_physical_device, wanted.apiVersion, &wanted_ids);
  std::uint32_t count = 0u;
  if (enumerate(instance, &count, nullptr) != VK_SUCCESS || count == 0u) return VK_NULL_HANDLE;
  std::vector<VkPhysicalDevice> devices(count, VK_NULL_HANDLE);
  if (enumerate(instance, &count, devices.data()) < VK_SUCCESS) return VK_NULL_HANDLE;
  devices.resize(count);
  VkPhysicalDevice by_ids = VK_NULL_HANDLE, by_old_key = VK_NULL_HANDLE;
  std::uint32_t old_key_matches = 0u;
  for (const VkPhysicalDevice candidate : devices) {
    VkPhysicalDeviceProperties properties = {};
    app_properties(candidate, &properties);
    if (properties.vendorID != wanted.vendorID || properties.deviceID != wanted.deviceID
        || std::memcmp(properties.pipelineCacheUUID, wanted.pipelineCacheUUID, VK_UUID_SIZE) != 0) {
      continue;
    }
    ++old_key_matches;
    by_old_key = candidate;
    Ids ids;
    if (wanted_has_ids && read_ids(app_properties2, candidate, properties.apiVersion, &ids)
        && std::memcmp(ids.uuid, wanted_ids.uuid, VK_UUID_SIZE) == 0
        && (!ids.luid_valid || !wanted_ids.luid_valid || std::memcmp(ids.luid, wanted_ids.luid, VK_LUID_SIZE) == 0)) {
      by_ids = candidate;
    }
  }
  if (by_ids != VK_NULL_HANDLE) {
    if (how != nullptr) {
      *how = std::format("{} matched by its device UUID{} ({} GPU(s) with the same model and driver)",
                         wanted.deviceName, wanted_ids.luid_valid ? " and LUID" : "", old_key_matches);
    }
    return by_ids;
  }
  if (old_key_matches == 1u) {  // one such GPU: it cannot be the wrong one (single-GPU PCs behave exactly as before)
    if (how != nullptr) {
      *how = std::format("{} matched by model and driver (the only such GPU; device UUID {})", wanted.deviceName,
                         wanted_has_ids ? "did not compare" : "not available");
    }
    return by_old_key;
  }
  if (how != nullptr) {
    *how = old_key_matches > 1u ? std::format("{} not matched: {} GPUs share its model and driver and the device UUID "
                                              "did not decide", wanted.deviceName, old_key_matches)
                                : std::format("{} not found among the application's GPUs", wanted.deviceName);
  }
  return VK_NULL_HANDLE;
}

NVSDK_NGX_Result CoreInitializeProject(
    void*,
    const char* project_id,
    NVSDK_NGX_EngineType engine_type,
    const char* engine_version,
    const wchar_t* application_data_path,
    VkInstance instance,
    VkPhysicalDevice physical_device,
    VkDevice device,
    PFN_vkGetInstanceProcAddr get_instance_proc_addr,
    PFN_vkGetDeviceProcAddr get_device_proc_addr,
    const NVSDK_NGX_FeatureCommonInfo* feature_info,
    NVSDK_NGX_Version sdk_version) {
  // NGX's Vulkan route (see above).
  VkPhysicalDevice ngx_physical_device = physical_device;
  PFN_vkGetInstanceProcAddr ngx_get_instance_proc_addr = get_instance_proc_addr;
  const HMODULE loader = GetModuleHandleW(L"vulkan-1.dll");
  const auto loader_get_instance_proc_addr =
      loader != nullptr ? reinterpret_cast<PFN_vkGetInstanceProcAddr>(
                              reinterpret_cast<void*>(GetProcAddress(loader, "vkGetInstanceProcAddr")))
                        : nullptr;
  std::string match_how;
  const VkPhysicalDevice app_physical_device = FindApplicationPhysicalDevice(
      instance, physical_device, get_instance_proc_addr, loader_get_instance_proc_addr, &match_how);
  if (app_physical_device != VK_NULL_HANDLE && get_device_proc_addr != nullptr && device != VK_NULL_HANDLE) {
    g_ngx_route_device = device;
    g_ngx_route_device_proc_addr = get_device_proc_addr;
    g_ngx_route_loader_instance_proc_addr = loader_get_instance_proc_addr;
    ngx_physical_device = app_physical_device;
    ngx_get_instance_proc_addr = &NgxGetInstanceProcAddr;
  }
  reshade::log::message(
      ngx_physical_device != physical_device ? reshade::log::level::info : reshade::log::level::warning,
      std::format(
          "Detroit DLSS: NGX route: {} (GPU handle layer 0x{:X}, application 0x{:X}; {}).",
          ngx_physical_device != physical_device
              ? "application-level GPU handle, instance and GPU queries through vulkan-1.dll, device functions below "
                "ReShade"
              : "layer-level handles (the application-level GPU was not found)",
          reinterpret_cast<std::uintptr_t>(physical_device),
          reinterpret_cast<std::uintptr_t>(app_physical_device), match_how)
          .c_str());
  const NVSDK_NGX_Result result = NVSDK_NGX_VULKAN_Init_with_ProjectID(
      project_id,
      engine_type,
      engine_version,
      application_data_path,
      instance,
      ngx_physical_device,
      device,
      ngx_get_instance_proc_addr,
      get_device_proc_addr,
      feature_info,
      sdk_version);
  reshade::log::message(
      reshade::log::level::info,
      std::format(
          "Detroit DLSS: NGX initialized: 0x{:X}; its lookups so far: {} device function(s) below ReShade, {} through "
          "vulkan-1.dll.",
          static_cast<std::uint32_t>(result),
          g_ngx_route_device_lookups.load(std::memory_order_relaxed),
          g_ngx_route_loader_lookups.load(std::memory_order_relaxed))
          .c_str());
  return result;
}

NVSDK_NGX_Result CoreGetCapabilityParameters(
    void*, NVSDK_NGX_Parameter** parameters) {
  return NVSDK_NGX_VULKAN_GetCapabilityParameters(parameters);
}

NVSDK_NGX_Result CoreGetParameterI(
    void*, NVSDK_NGX_Parameter* parameters, const char* name, int* value) {
  return NVSDK_NGX_Parameter_GetI(parameters, name, value);
}

NVSDK_NGX_Result CoreQueryMode(
    void*,
    NVSDK_NGX_Parameter* parameters,
    const renodx::utils::dlss::vulkan::ModeQuery* query,
    renodx::utils::dlss::vulkan::ModeSettings* settings) {
  return NGX_DLSS_GET_OPTIMAL_SETTINGS(
      parameters,
      query->output_width,
      query->output_height,
      query->mode,
      &settings->optimal_width,
      &settings->optimal_height,
      &settings->maximum_width,
      &settings->maximum_height,
      &settings->minimum_width,
      &settings->minimum_height,
      &settings->sharpness);
}

NVSDK_NGX_Result CoreAllocateParameters(
    void*, NVSDK_NGX_Parameter** parameters) {
  return NVSDK_NGX_VULKAN_AllocateParameters(parameters);
}

NVSDK_NGX_Result CoreDestroyParameters(
    void*, NVSDK_NGX_Parameter* parameters) {
  return NVSDK_NGX_VULKAN_DestroyParameters(parameters);
}

NVSDK_NGX_Result CoreCreateFeature(
    void*,
    VkDevice device,
    VkCommandBuffer command_buffer,
    NVSDK_NGX_Handle** feature,
    NVSDK_NGX_Parameter* parameters,
    const renodx::utils::dlss::vulkan::FeatureConfig* config) {
  NVSDK_NGX_DLSS_Create_Params create_parameters = {};
  create_parameters.Feature.InWidth = config->render_width;
  create_parameters.Feature.InHeight = config->render_height;
  create_parameters.Feature.InTargetWidth = config->output_width;
  create_parameters.Feature.InTargetHeight = config->output_height;
  create_parameters.Feature.InPerfQualityValue =
      (config->render_width != config->output_width || config->render_height != config->output_height)
          ? NVSDK_NGX_PerfQuality_Value_MaxQuality
          : static_cast<NVSDK_NGX_PerfQuality_Value>(config->mode);
  create_parameters.InFeatureCreateFlags = static_cast<int>(config->create_flags);
  // DLSSPreset in [renodx-preset1]: 0 = the driver's default, 1.. = preset A, B, ...
  // The choice is applied to every quality mode. Takes effect when the feature is created.
  {
    float preset_choice = 0.f;
    (void)reshade::get_config_value(nullptr, "renodx-preset1", "DLSSPreset", preset_choice);
    constexpr unsigned kPresetValues[] = {0u, 1u, 2u, 3u, 4u, 5u, 6u, 10u, 11u, 12u, 13u};
    const int preset_index = static_cast<int>(preset_choice + 0.5f);
    if (parameters != nullptr && preset_index > 0
        && preset_index < static_cast<int>(std::size(kPresetValues))) {
      const unsigned preset = kPresetValues[preset_index];
      for (const char* name : {"DLSS.Hint.Render.Preset.DLAA", "DLSS.Hint.Render.Preset.Quality",
                               "DLSS.Hint.Render.Preset.Balanced", "DLSS.Hint.Render.Preset.Performance",
                               "DLSS.Hint.Render.Preset.UltraPerformance", "DLSS.Hint.Render.Preset.UltraQuality"}) {
        NVSDK_NGX_Parameter_SetUI(parameters, name, preset);
      }
      reshade::log::message(reshade::log::level::info,
                            std::format("Detroit DLSS: render preset {} requested.", preset).c_str());
    }
  }
  return NGX_VULKAN_CREATE_DLSS_EXT1(
      device,
      command_buffer,
      1u,
      1u,
      feature,
      parameters,
      &create_parameters);
}

NVSDK_NGX_Result CoreEvaluateFeature(
    void*,
    VkCommandBuffer command_buffer,
    NVSDK_NGX_Handle* feature,
    NVSDK_NGX_Parameter* parameters,
    const renodx::utils::dlss::vulkan::EvaluateInfo* info) {
  auto* color = const_cast<NVSDK_NGX_Resource_VK*>(&info->color->ngx);
  auto* depth = const_cast<NVSDK_NGX_Resource_VK*>(&info->depth->ngx);
  auto* motion_vectors =
      const_cast<NVSDK_NGX_Resource_VK*>(&info->motion_vectors->ngx);
  auto* output = const_cast<NVSDK_NGX_Resource_VK*>(&info->output->ngx);
  auto* exposure = info->exposure == nullptr
                       ? nullptr
                       : const_cast<NVSDK_NGX_Resource_VK*>(&info->exposure->ngx);
  NVSDK_NGX_VK_DLSS_Eval_Params evaluation = {};
  evaluation.Feature.pInColor = color;
  evaluation.Feature.pInOutput = output;
  evaluation.pInDepth = depth;
  evaluation.pInMotionVectors = motion_vectors;
  evaluation.pInExposureTexture = exposure;
  const int jitter_choice = renodx::games::detroitbecomehuman::dlss::g_dlss_jitter_mode.load(std::memory_order_relaxed);
  evaluation.InJitterOffsetX = (jitter_choice == 1 || jitter_choice == 3) ? -info->jitter_x : info->jitter_x;
  evaluation.InJitterOffsetY = (jitter_choice == 2 || jitter_choice == 3) ? -info->jitter_y : info->jitter_y;
  evaluation.InRenderSubrectDimensions = {
      info->render_width, info->render_height};
  evaluation.InReset = info->reset;
  evaluation.InMVScaleX = info->motion_vector_scale_x;
  evaluation.InMVScaleY = info->motion_vector_scale_y;
  evaluation.InPreExposure = info->pre_exposure;
  evaluation.InExposureScale = info->exposure_scale;
  // Wet Surface Mask (Dec 2 2026 evening, item 5): this frame's mask from the GI composite (same thread, same command
  // buffer, written and made visible before this), as DLSS's bias-current-colour mask.
  NVSDK_NGX_Resource_VK wet_mask = {};
  const auto& wet = renodx::games::detroitbecomehuman::dlss::ssgi::t_wet_mask;
  if (wet.view != 0u && wet.image != 0u && wet.width == info->render_width && wet.height == info->render_height) {
    wet_mask = NVSDK_NGX_Create_ImageView_Resource_VK(
        FromOpaque<VkImageView>(wet.view), FromOpaque<VkImage>(wet.image), {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u},
        VK_FORMAT_R32_SFLOAT, wet.width, wet.height, false);
    evaluation.pInBiasCurrentColorMask = &wet_mask;
  }
  return NGX_VULKAN_EVALUATE_DLSS_EXT(
      command_buffer, feature, parameters, &evaluation);
}

NVSDK_NGX_Result CoreReleaseFeature(void*, NVSDK_NGX_Handle* feature) {
  return NVSDK_NGX_VULKAN_ReleaseFeature(feature);
}

NVSDK_NGX_Result CoreShutdown(void*, VkDevice device) {
  return NVSDK_NGX_VULKAN_Shutdown1(device);
}

VkResult CoreCreateCommandPool(
    void* context,
    VkDevice device,
    const VkCommandPoolCreateInfo* create_info,
    const VkAllocationCallbacks* allocator,
    VkCommandPool* command_pool) {
  auto* state = static_cast<DeviceState*>(context);
  return state->next_create_command_pool(
      device, create_info, allocator, command_pool);
}

void CoreDestroyCommandPool(
    void* context,
    VkDevice device,
    VkCommandPool command_pool,
    const VkAllocationCallbacks* allocator) {
  static_cast<DeviceState*>(context)->next_destroy_command_pool(
      device, command_pool, allocator);
}

VkResult CoreAllocateCommandBuffers(
    void* context,
    VkDevice device,
    const VkCommandBufferAllocateInfo* allocate_info,
    VkCommandBuffer* command_buffers) {
  auto* const state = static_cast<DeviceState*>(context);
  const VkResult result = state->next_allocate_command_buffers(
      device, allocate_info, command_buffers);
  if (result != VK_SUCCESS || allocate_info == nullptr
      || command_buffers == nullptr) {
    return result;
  }

  // This callback invokes ReShade's layer trampoline internally rather than
  // returning through the Vulkan loader. ReShade registers each command buffer
  // during allocation, but the loader therefore never replaces the downstream
  // dispatch pointer with ReShade's device dispatch pointer. Without this fix,
  // ReShade's vkBeginCommandBuffer cannot resolve its device and dereferences a
  // null device_impl before NGX feature creation reaches Evaluate.
  for (std::uint32_t index = 0u; index < allocate_info->commandBufferCount;
       ++index) {
    if (!RestoreVulkanLayerDispatchPointer(device, command_buffers[index])) {
      return VK_ERROR_INITIALIZATION_FAILED;
    }
  }
  return result;
}

void CoreFreeCommandBuffers(
    void* context,
    VkDevice device,
    VkCommandPool command_pool,
    std::uint32_t command_buffer_count,
    const VkCommandBuffer* command_buffers) {
  static_cast<DeviceState*>(context)->next_free_command_buffers(
      device, command_pool, command_buffer_count, command_buffers);
}

VkResult CoreBeginCommandBuffer(
    void* context,
    VkCommandBuffer command_buffer,
    const VkCommandBufferBeginInfo* begin_info) {
  return static_cast<DeviceState*>(context)->next_begin_command_buffer(
      command_buffer, begin_info);
}

VkResult CoreEndCommandBuffer(void* context, VkCommandBuffer command_buffer) {
  return static_cast<DeviceState*>(context)->next_end_command_buffer(
      command_buffer);
}

VkResult CoreCreateFence(
    void* context,
    VkDevice device,
    const VkFenceCreateInfo* create_info,
    const VkAllocationCallbacks* allocator,
    VkFence* fence) {
  return static_cast<DeviceState*>(context)->next_create_fence(
      device, create_info, allocator, fence);
}

void CoreDestroyFence(
    void* context,
    VkDevice device,
    VkFence fence,
    const VkAllocationCallbacks* allocator) {
  static_cast<DeviceState*>(context)->next_destroy_fence(
      device, fence, allocator);
}

VkResult CoreWaitForFences(
    void* context,
    VkDevice device,
    std::uint32_t fence_count,
    const VkFence* fences,
    VkBool32 wait_all,
    std::uint64_t timeout) {
  return static_cast<DeviceState*>(context)->next_wait_for_fences(
      device, fence_count, fences, wait_all, timeout);
}

VkResult CoreSubmit(
    void* context,
    VkQueue queue,
    std::uint32_t submit_count,
    const VkSubmitInfo* submits,
    VkFence fence) {
  auto* state = static_cast<DeviceState*>(context);
  return state->next_queue_submit(queue, submit_count, submits, fence);
}

void UpdateFeatureTrackingStateLocked(DeviceState* state) {
  const bool has_features =
      state->ngx_context != nullptr && state->ngx_context->HasFeatures();
  const bool has_lifecycle_candidates =
      has_features
      || state->feature_recording_candidates.HasLifecycleCandidates();
  state->feature_lifecycle_tracking_active.store(
      has_lifecycle_candidates, std::memory_order_release);
  if (state->ngx_shutdown_requested && !has_features
      && state->ngx_context != nullptr) {
    state->ngx_context->Shutdown();
    state->ngx_context.reset();
    state->ngx_discovery.reset();
    state->ngx_shutdown_requested = false;
  }
}

bool EnsureNgxInitialized(DeviceState* state) {
  if (state == nullptr || state->destroying.load(std::memory_order_acquire)) {
    return false;
  }
  if (state->ngx_context != nullptr) {
    state->last_ngx_initialization = {
        .stage = renodx::utils::dlss::vulkan::OperationStage::kInitialize,
        .ngx_result = state->ngx_context->IsAvailable()
                          ? NVSDK_NGX_Result_Success
                          : NVSDK_NGX_Result_FAIL_NotInitialized,
    };
    return state->ngx_context->IsAvailable();
  }
  if (!state->supported_executable || !state->ngx_extensions_enabled
      || state->graphics_queue == VK_NULL_HANDLE
      || state->graphics_queue_family == std::numeric_limits<std::uint32_t>::max()
      || state->next_queue_submit == nullptr
      || state->next_create_command_pool == nullptr
      || state->next_destroy_command_pool == nullptr
      || state->next_allocate_command_buffers == nullptr
      || state->next_free_command_buffers == nullptr
      || state->next_begin_command_buffer == nullptr
      || state->next_end_command_buffer == nullptr
      || state->next_create_fence == nullptr
      || state->next_destroy_fence == nullptr
      || state->next_wait_for_fences == nullptr) {
    state->last_ngx_initialization = {
        .stage = renodx::utils::dlss::vulkan::OperationStage::kInitialize,
        .ngx_result = NVSDK_NGX_Result_FAIL_InvalidParameter,
    };
    return false;
  }

  state->ngx_discovery = std::make_unique<NgxDiscovery>();
  state->ngx_shutdown_requested = false;
#ifdef DETROIT_UPSCALER_FSR
  const bool use_fsr_backend = fsr::IsActive();
#endif
  renodx::utils::dlss::vulkan::DeviceCreateInfo create_info = {
      .instance = state->instance,
      .physical_device = state->physical_device,
      .device = state->device,
      .graphics_queue = state->graphics_queue,
      .graphics_queue_family = state->graphics_queue_family,
      .get_instance_proc_addr = state->next_get_instance_proc_addr,
      .get_device_proc_addr = state->next_get_device_proc_addr,
      .project_id = kProjectId,
      .engine_version = kEngineVersion,
      .application_data_path = state->ngx_discovery->data_path,
      .feature_info = &state->ngx_discovery->feature_info,
      .sdk_version = NVSDK_NGX_Version_API,
      .ngx = {
          .context = state,
#ifdef DETROIT_UPSCALER_FSR
          .initialize_project = use_fsr_backend ? &fsr::InitializeProject : &CoreInitializeProject,
          .get_capability_parameters = use_fsr_backend ? &fsr::GetCapabilityParameters : &CoreGetCapabilityParameters,
          .get_parameter_i = use_fsr_backend ? &fsr::GetParameterI : &CoreGetParameterI,
          .query_mode = use_fsr_backend ? &fsr::QueryMode : &CoreQueryMode,
          .allocate_parameters = use_fsr_backend ? &fsr::AllocateParameters : &CoreAllocateParameters,
          .destroy_parameters = use_fsr_backend ? &fsr::DestroyParameters : &CoreDestroyParameters,
          .create_feature = use_fsr_backend ? &fsr::CreateFeature : &CoreCreateFeature,
          .evaluate_feature = use_fsr_backend ? &fsr::EvaluateFeature : &CoreEvaluateFeature,
          .release_feature = use_fsr_backend ? &fsr::ReleaseFeature : &CoreReleaseFeature,
          .shutdown = use_fsr_backend ? &fsr::Shutdown : &CoreShutdown,
#else
          .initialize_project = &CoreInitializeProject,
          .get_capability_parameters = &CoreGetCapabilityParameters,
          .get_parameter_i = &CoreGetParameterI,
          .query_mode = &CoreQueryMode,
          .allocate_parameters = &CoreAllocateParameters,
          .destroy_parameters = &CoreDestroyParameters,
          .create_feature = &CoreCreateFeature,
          .evaluate_feature = &CoreEvaluateFeature,
          .release_feature = &CoreReleaseFeature,
          .shutdown = &CoreShutdown,
#endif
      },
      .vulkan = {
          .context = state,
          .create_command_pool = &CoreCreateCommandPool,
          .destroy_command_pool = &CoreDestroyCommandPool,
          .allocate_command_buffers = &CoreAllocateCommandBuffers,
          .free_command_buffers = &CoreFreeCommandBuffers,
          .begin_command_buffer = &CoreBeginCommandBuffer,
          .end_command_buffer = &CoreEndCommandBuffer,
          .create_fence = &CoreCreateFence,
          .destroy_fence = &CoreDestroyFence,
          .wait_for_fences = &CoreWaitForFences,
      },
      .submit_context = state,
      .submit = &CoreSubmit,
  };
  state->ngx_context =
      std::make_unique<renodx::utils::dlss::vulkan::NgxContext>(
          std::move(create_info));
  const auto result = state->ngx_context->Initialize();
  state->last_ngx_initialization = result;
  if (!result.Succeeded()) {
    TraceNgxFailureOnce(state, 0u, "initialization", result.ngx_result);
    state->ngx_context.reset();
    state->ngx_discovery.reset();
    return false;
  }
  return true;
}

void RetireActiveFeatureLocked(DeviceState* state) {
  if (state->ngx_context != nullptr) {
    state->ngx_context->RetireActive();
  }
  UpdateFeatureTrackingStateLocked(state);
}

void RequestNgxShutdown(DeviceState* state) {
  const std::lock_guard lock(state->mutex);
  state->ngx_shutdown_requested = true;
  RetireActiveFeatureLocked(state);
  state->configured = false;
  state->context_identity = 0u;
  state->configured_identity = 0u;
}

void ForceShutdownNgxForDeviceDestroy(DeviceState* state) {
  const std::lock_guard lock(state->mutex);
  if (state->ngx_context != nullptr) {
    state->ngx_context->DiscardAllRecordings();
    state->ngx_context->Shutdown();
    state->ngx_context.reset();
  }
  state->ngx_discovery.reset();
  state->ngx_shutdown_requested = false;
  state->feature_lifecycle_tracking_active.store(false, std::memory_order_release);
  state->feature_recording_candidates.Clear();
  state->feature_command_buffer_bloom.store(0u, std::memory_order_release);
  state->configured = false;
  state->context_identity = 0u;
  state->configured_identity = 0u;
}


bool IsValidResource(const DetroitDlssResource& resource, std::uint32_t width, std::uint32_t height) {
  return resource.image != 0u && resource.image_view != 0u
         && resource.format != VK_FORMAT_UNDEFINED
         && resource.layout != VK_IMAGE_LAYOUT_UNDEFINED && resource.width >= width
         && resource.height >= height;
}

NVSDK_NGX_Resource_VK MakeNgxResource(
    const DetroitDlssResource& resource,
    VkImageAspectFlags aspect,
    bool read_write) {
  const VkImageSubresourceRange range = {
      aspect,
      resource.mip_level,
      1u,
      resource.array_layer,
      1u,
  };
  return NVSDK_NGX_Create_ImageView_Resource_VK(
      FromOpaque<VkImageView>(resource.image_view),
      FromOpaque<VkImage>(resource.image),
      range,
      static_cast<VkFormat>(resource.format),
      resource.width,
      resource.height,
      read_write);
}

renodx::utils::dlss::vulkan::ImageResource MakeCoreImageResource(
    const DetroitDlssResource& resource,
    VkImageAspectFlags aspect,
    bool read_write,
    VkImageUsageFlags usage,
    VkAccessFlags access) {
  return {
      .ngx = MakeNgxResource(resource, aspect, read_write),
      .state = {
          .image = FromOpaque<VkImage>(resource.image),
          .image_view = FromOpaque<VkImageView>(resource.image_view),
          .range = {
              .aspectMask = aspect,
              .baseMipLevel = resource.mip_level,
              .levelCount = 1u,
              .baseArrayLayer = resource.array_layer,
              .layerCount = 1u,
          },
          .format = static_cast<VkFormat>(resource.format),
          .usage = usage,
          .layout = static_cast<VkImageLayout>(resource.layout),
          .stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
          .access = access,
          .queue_family = VK_QUEUE_FAMILY_IGNORED,
          .contents_valid = true,
      },
      .width = resource.width,
      .height = resource.height,
  };
}

std::optional<renodx::utils::dlss::vulkan::TrackedImageState>
CaptureNativeOutputTrackedState(const DetroitDlssResource& resource) {
  if (resource.image == 0u || resource.image_view == 0u
      || resource.format != VK_FORMAT_R32_UINT
      || resource.layout != VK_IMAGE_LAYOUT_GENERAL
      || resource.width == 0u || resource.height == 0u) {
    return std::nullopt;
  }
  return renodx::utils::dlss::vulkan::TrackedImageState{
      .image = FromOpaque<VkImage>(resource.image),
      .image_view = FromOpaque<VkImageView>(resource.image_view),
      .range = {
          .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
          .baseMipLevel = resource.mip_level,
          .levelCount = 1u,
          .baseArrayLayer = resource.array_layer,
          .layerCount = 1u,
      },
      .format = static_cast<VkFormat>(resource.format),
      .usage = VK_IMAGE_USAGE_STORAGE_BIT,
      .layout = VK_IMAGE_LAYOUT_GENERAL,
      .stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
      .access = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
      .queue_family = VK_QUEUE_FAMILY_IGNORED,
      .contents_valid = true,
  };
}


void SetEvaluationResult(
    DetroitDlssEvaluateResult* result,
    DetroitDlssResultCode status,
    BridgeDetail detail,
    std::uint64_t frame_id,
    DetroitDlssEvaluateFlags flags = 0u) {
  if (result == nullptr || result->struct_size < sizeof(*result)
      || result->abi_version != DETROIT_DLSS_ABI_VERSION) {
    return;
  }
  const auto caller_struct_size = result->struct_size;
  *result = {};
  result->struct_size = caller_struct_size;
  result->abi_version = DETROIT_DLSS_ABI_VERSION;
  result->status = status;
  result->detail_code = static_cast<std::uint32_t>(detail);
  result->frame_id = frame_id;
  result->flags = flags;
}

bool AddWithoutOverflow(
    std::uint64_t left, std::uint64_t right, std::uint64_t* result) {
  if (result == nullptr || left > std::numeric_limits<std::uint64_t>::max() - right) {
    return false;
  }
  *result = left + right;
  return true;
}


DetroitDlssResultCode DETROIT_DLSS_CALL BridgeGetContext(DetroitDlssBootstrapContext* context) {
  if (context == nullptr || context->struct_size < sizeof(*context)
      || context->abi_version != DETROIT_DLSS_ABI_VERSION) {
    return DETROIT_DLSS_RESULT_ERROR;
  }

  const auto state = GetActiveDevice();
  if (state == nullptr || state->destroying.load(std::memory_order_acquire)) {
    return DETROIT_DLSS_RESULT_FALLBACK;
  }

  const std::lock_guard lock(state->mutex);
  if (state->destroying.load(std::memory_order_acquire)) {
    return DETROIT_DLSS_RESULT_FALLBACK;
  }
  const bool ngx_available = EnsureNgxInitialized(state.get());
#ifdef DETROIT_UPSCALER_FSR
  if (fsr::IsActive()) {
    const std::string fsr_status = fsr::GetStatusText();
    SetBootstrapStatus(
        ngx_available ? BootstrapStatus::kDlaaReady : BootstrapStatus::kNativeFallback,
        fsr_status.c_str());
  } else {
    SetBootstrapStatus(
        ngx_available ? BootstrapStatus::kDlaaReady : BootstrapStatus::kNativeFallback,
        ngx_available ? "DLSS active" : "DLSS initialization or capability check failed");
  }
#else
  SetBootstrapStatus(
      ngx_available ? BootstrapStatus::kDlaaReady : BootstrapStatus::kNativeFallback,
      ngx_available ? "DLAA ready" : "NGX initialization or capability check failed");
#endif

  const auto struct_size = context->struct_size;
  *context = {};
  context->struct_size = struct_size;
  context->abi_version = DETROIT_DLSS_ABI_VERSION;
  context->vk_instance = ToOpaque(state->instance);
  context->vk_physical_device = ToOpaque(state->physical_device);
  context->vk_device = ToOpaque(state->device);
  context->vk_graphics_queue = ToOpaque(state->graphics_queue);
  context->vk_get_instance_proc_addr = ToOpaque(state->next_get_instance_proc_addr);
  context->vk_get_device_proc_addr = ToOpaque(state->next_get_device_proc_addr);
  context->graphics_queue_family_index = state->graphics_queue_family;
  context->graphics_queue_index = state->graphics_queue_index;
  if (state->supported_executable) {
    context->capability_flags |= DETROIT_DLSS_CAPABILITY_SUPPORTED_EXECUTABLE;
  }
  if (ngx_available && state->adapter_available
      && renodx::games::detroitbecomehuman::supported_build::
          kTemporalInputsEmpiricallyVerified) {
    context->capability_flags |= DETROIT_DLSS_CAPABILITY_DLAA
                                 | DETROIT_DLSS_CAPABILITY_AUTO_EXPOSURE
                                 | DETROIT_DLSS_CAPABILITY_TEMPORAL_INPUTS_VERIFIED;
  }
  if (state->ngx_extensions_enabled) {
    context->enabled_extension_flags =
        kInstanceExtensionsEnabled | kDeviceExtensionsEnabled;
  }
  state->context_identity = state->identity;
  return ngx_available ? DETROIT_DLSS_RESULT_SUCCESS : DETROIT_DLSS_RESULT_FALLBACK;
}

DetroitDlssResultCode FillTemporalConstantsForBindingLocked(
    const DeviceState& state,
    std::uint64_t command_buffer,
    std::uint32_t descriptor_set_index,
    std::uint32_t binding,
    std::uint64_t descriptor_set_handle,
    std::uint64_t pipeline_layout_handle,
    VkDeviceSize dynamic_offset,
    bool dynamic_offset_valid,
    DetroitDlssTemporalConstantsSnapshot* snapshot,
    DetroitDlssTemporalConstantsDiagnostics* diagnostics) {
  const auto set_detail = [&](DetroitDlssTemporalConstantsDetail detail) {
    if (diagnostics != nullptr && diagnostics->detail_code == DETROIT_DLSS_CONSTANTS_DETAIL_NONE) {
      diagnostics->detail_code = detail;
    }
  };

  snapshot->descriptor_set = descriptor_set_handle;
  snapshot->pipeline_layout = pipeline_layout_handle;
  snapshot->dynamic_offset = dynamic_offset;
  if (!dynamic_offset_valid) {
    set_detail(DETROIT_DLSS_CONSTANTS_DETAIL_DYNAMIC_OFFSET_INVALID);
    return DETROIT_DLSS_RESULT_FALLBACK;
  }

  const auto descriptor_set = state.descriptor_sets.find(snapshot->descriptor_set);
  if (descriptor_set == state.descriptor_sets.end()) {
    set_detail(DETROIT_DLSS_CONSTANTS_DETAIL_DESCRIPTOR_SET_UNTRACKED);
    return DETROIT_DLSS_RESULT_FALLBACK;
  }
  const auto descriptor =
      descriptor_set->second.buffer_descriptors.find(DescriptorSlotKey(binding, 0u));
  if (descriptor == descriptor_set->second.buffer_descriptors.end()
      || !IsBufferDescriptorType(descriptor->second.descriptor_type)
      || descriptor->second.buffer == VK_NULL_HANDLE) {
    set_detail(DETROIT_DLSS_CONSTANTS_DETAIL_DESCRIPTOR_MISSING);
    return DETROIT_DLSS_RESULT_FALLBACK;
  }

  snapshot->buffer = ToOpaque(descriptor->second.buffer);
  snapshot->descriptor_offset = descriptor->second.offset;
  snapshot->descriptor_type = static_cast<std::uint32_t>(descriptor->second.descriptor_type);
  snapshot->valid_flags = DETROIT_DLSS_CONSTANTS_DESCRIPTOR_VALID
                          | DETROIT_DLSS_CONSTANTS_DYNAMIC_OFFSET_VALID;
  if (diagnostics != nullptr) {
    diagnostics->descriptor_source_flags = descriptor->second.source_flags;
    diagnostics->descriptor_update_serial = descriptor->second.update_serial;
  }

  std::uint64_t effective_offset = 0u;
  if (!AddWithoutOverflow(
          snapshot->descriptor_offset, snapshot->dynamic_offset, &effective_offset)) {
    set_detail(DETROIT_DLSS_CONSTANTS_DETAIL_OFFSET_OVERFLOW);
    return DETROIT_DLSS_RESULT_FALLBACK;
  }
  snapshot->effective_offset = effective_offset;
  snapshot->valid_flags |= DETROIT_DLSS_CONSTANTS_EFFECTIVE_OFFSET_VALID;

  const auto buffer = state.buffers.find(snapshot->buffer);
  if (buffer == state.buffers.end() || effective_offset > buffer->second.size
      || buffer->second.memory == VK_NULL_HANDLE) {
    set_detail(DETROIT_DLSS_CONSTANTS_DETAIL_BUFFER_UNTRACKED);
    return DETROIT_DLSS_RESULT_FALLBACK;
  }
  if (diagnostics != nullptr) {
    diagnostics->buffer_size = buffer->second.size;
    diagnostics->buffer_usage = buffer->second.usage;
    diagnostics->buffer_memory_offset = buffer->second.memory_offset;
  }

  const std::uint64_t available_buffer_bytes = buffer->second.size - effective_offset;
  const std::uint64_t resolved_range = descriptor->second.range == VK_WHOLE_SIZE
                                           ? available_buffer_bytes
                                           : descriptor->second.range;
  if (resolved_range == 0u || resolved_range > available_buffer_bytes) {
    set_detail(DETROIT_DLSS_CONSTANTS_DETAIL_RANGE_INVALID);
    return DETROIT_DLSS_RESULT_FALLBACK;
  }
  snapshot->descriptor_range = resolved_range;
  snapshot->valid_flags |= DETROIT_DLSS_CONSTANTS_RANGE_VALID;

  const bool supported_temporal_binding =
      descriptor_set_index == DETROIT_DLSS_TAA_DESCRIPTOR_SET
      && binding == DETROIT_DLSS_TAA_CONSTANT_BINDING_52;
  if (supported_temporal_binding && resolved_range < kReflectedTemporalConstantsSize) {
    set_detail(DETROIT_DLSS_CONSTANTS_DETAIL_RANGE_TOO_SMALL);
    return DETROIT_DLSS_RESULT_FALLBACK;
  }
  const std::uint64_t bytes_to_copy = supported_temporal_binding
                                          ? kReflectedTemporalConstantsSize
                                          : std::min<std::uint64_t>(
                                                resolved_range,
                                                DETROIT_DLSS_TEMPORAL_CONSTANTS_CAPACITY);
  if (diagnostics != nullptr) diagnostics->required_payload_size = bytes_to_copy;

  const auto memory = state.memories.find(ToOpaque(buffer->second.memory));
  if (memory == state.memories.end()) {
    set_detail(DETROIT_DLSS_CONSTANTS_DETAIL_MEMORY_UNTRACKED);
    return DETROIT_DLSS_RESULT_FALLBACK;
  }
  if (diagnostics != nullptr) {
    diagnostics->allocation_size = memory->second.allocation_size;
    diagnostics->memory_property_flags = memory->second.property_flags;
    diagnostics->mapped_offset = memory->second.mapped_offset;
    diagnostics->mapped_size = memory->second.mapped_size;
  }
  if ((memory->second.property_flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) == 0u) {
    set_detail(DETROIT_DLSS_CONSTANTS_DETAIL_MEMORY_NOT_HOST_VISIBLE);
    return DETROIT_DLSS_RESULT_FALLBACK;
  }

  std::uint64_t memory_absolute_offset = 0u;
  if (!AddWithoutOverflow(
          buffer->second.memory_offset, effective_offset, &memory_absolute_offset)) {
    set_detail(DETROIT_DLSS_CONSTANTS_DETAIL_OFFSET_OVERFLOW);
    return DETROIT_DLSS_RESULT_FALLBACK;
  }
  if (memory_absolute_offset > memory->second.allocation_size
      || bytes_to_copy > memory->second.allocation_size - memory_absolute_offset) {
    set_detail(DETROIT_DLSS_CONSTANTS_DETAIL_MAPPED_RANGE_MISS);
    return DETROIT_DLSS_RESULT_FALLBACK;
  }

  if (memory->second.mapped_pointer != nullptr) {
    if (memory_absolute_offset < memory->second.mapped_offset) {
      set_detail(DETROIT_DLSS_CONSTANTS_DETAIL_MAPPED_RANGE_MISS);
      return DETROIT_DLSS_RESULT_FALLBACK;
    }
    const std::uint64_t mapped_relative_offset =
        memory_absolute_offset - memory->second.mapped_offset;
    if (mapped_relative_offset > memory->second.mapped_size
        || bytes_to_copy > memory->second.mapped_size - mapped_relative_offset) {
      set_detail(DETROIT_DLSS_CONSTANTS_DETAIL_MAPPED_RANGE_MISS);
      return DETROIT_DLSS_RESULT_FALLBACK;
    }
    std::memcpy(
        snapshot->constants,
        static_cast<const std::uint8_t*>(memory->second.mapped_pointer)
            + mapped_relative_offset,
        static_cast<std::size_t>(bytes_to_copy));
    snapshot->source_flags = DETROIT_DLSS_CONSTANTS_SOURCE_MAPPED_MEMORY;
  } else {
    const auto shadow_offset = static_cast<std::size_t>(effective_offset);
    const auto shadow_size = static_cast<std::size_t>(bytes_to_copy);
    if (shadow_offset > buffer->second.shadow_bytes.size()
        || shadow_size > buffer->second.shadow_bytes.size() - shadow_offset
        || buffer->second.shadow_valid_bytes.size()
               != buffer->second.shadow_bytes.size()
        || !std::all_of(
            buffer->second.shadow_valid_bytes.begin() + shadow_offset,
            buffer->second.shadow_valid_bytes.begin() + shadow_offset + shadow_size,
            [](std::uint8_t value) { return value != 0u; })) {
      set_detail(DETROIT_DLSS_CONSTANTS_DETAIL_MEMORY_NOT_MAPPED);
      return DETROIT_DLSS_RESULT_FALLBACK;
    }
    std::memcpy(
        snapshot->constants,
        buffer->second.shadow_bytes.data() + shadow_offset,
        shadow_size);
    snapshot->source_flags = DETROIT_DLSS_CONSTANTS_SOURCE_SHADOW_COPY;
  }
  snapshot->bytes_written = static_cast<std::uint32_t>(bytes_to_copy);
  snapshot->valid_flags |= DETROIT_DLSS_CONSTANTS_PAYLOAD_VALID;
  return DETROIT_DLSS_RESULT_SUCCESS;
}

DetroitDlssResultCode FillTemporalConstantsLocked(
    const DeviceState& state,
    std::uint64_t command_buffer,
    std::uint32_t descriptor_set_index,
    std::uint32_t binding,
    DetroitDlssTemporalConstantsSnapshot* snapshot,
    DetroitDlssTemporalConstantsDiagnostics* diagnostics) {
  const auto command = state.command_buffer_descriptors.find(command_buffer);
  if (command == state.command_buffer_descriptors.end()) {
    if (diagnostics != nullptr) {
      diagnostics->detail_code = DETROIT_DLSS_CONSTANTS_DETAIL_BINDING_UNTRACKED;
    }
    return DETROIT_DLSS_RESULT_FALLBACK;
  }
  const auto bound = command->second.find(CommandDescriptorKey(descriptor_set_index, binding));
  if (bound == command->second.end()) {
    if (diagnostics != nullptr) {
      diagnostics->detail_code = DETROIT_DLSS_CONSTANTS_DETAIL_BINDING_UNTRACKED;
    }
    return DETROIT_DLSS_RESULT_FALLBACK;
  }
  return FillTemporalConstantsForBindingLocked(
      state,
      command_buffer,
      descriptor_set_index,
      binding,
      ToOpaque(bound->second.descriptor_set),
      ToOpaque(bound->second.pipeline_layout),
      bound->second.dynamic_offset,
      bound->second.dynamic_offset_valid,
      snapshot,
      diagnostics);
}

DetroitDlssResultCode DETROIT_DLSS_CALL BridgeGetTemporalConstants(
    std::uint64_t command_buffer,
    std::uint32_t descriptor_set_index,
    std::uint32_t binding,
    DetroitDlssTemporalConstantsSnapshot* snapshot) {
  if (snapshot == nullptr || snapshot->struct_size < sizeof(*snapshot)
      || snapshot->abi_version != DETROIT_DLSS_ABI_VERSION || command_buffer == 0u) {
    return DETROIT_DLSS_RESULT_ERROR;
  }

  const auto struct_size = snapshot->struct_size;
  *snapshot = {};
  snapshot->struct_size = struct_size;
  snapshot->abi_version = DETROIT_DLSS_ABI_VERSION;
  snapshot->descriptor_set_index = descriptor_set_index;
  snapshot->binding = binding;
  snapshot->command_buffer = command_buffer;

  const auto state =
      FindDeviceSharedFast(FromOpaque<VkCommandBuffer>(command_buffer));
  if (state == nullptr || !state->supported_executable
      || state->destroying.load(std::memory_order_acquire)) {
    return DETROIT_DLSS_RESULT_FALLBACK;
  }
  const std::lock_guard lock(state->tracking_mutex);
  return FillTemporalConstantsLocked(
      *state, command_buffer, descriptor_set_index, binding, snapshot, nullptr);
}

bool FillImageBindingLocked(
    const DeviceState& state,
    const DescriptorSetState& descriptor_set,
    VkDescriptorSet descriptor_set_handle,
    std::uint32_t binding,
    DetroitDlssImageBindingSnapshot* snapshot) {
  snapshot->struct_size = sizeof(*snapshot);
  snapshot->binding = binding;
  snapshot->descriptor_set = ToOpaque(descriptor_set_handle);

  const auto descriptor =
      descriptor_set.image_descriptors.find(DescriptorSlotKey(binding, 0u));
  if (descriptor == descriptor_set.image_descriptors.end()
      || !IsImageDescriptorType(descriptor->second.descriptor_type)) {
    return false;
  }

  snapshot->descriptor_type = static_cast<std::uint32_t>(descriptor->second.descriptor_type);
  snapshot->sampler = ToOpaque(descriptor->second.sampler);
  snapshot->resource.image_view = ToOpaque(descriptor->second.image_view);
  snapshot->resource.layout = static_cast<std::uint32_t>(descriptor->second.image_layout);
  snapshot->source_flags = descriptor->second.source_flags;
  snapshot->update_serial = descriptor->second.update_serial;
  snapshot->valid_flags |= DETROIT_DLSS_IMAGE_DESCRIPTOR_VALID;
  if (descriptor->second.image_layout != VK_IMAGE_LAYOUT_UNDEFINED) {
    snapshot->valid_flags |= DETROIT_DLSS_IMAGE_DESCRIPTOR_LAYOUT_VALID;
  }

  const auto image_view = state.image_views.find(snapshot->resource.image_view);
  if (image_view == state.image_views.end()
      || image_view->second.image == VK_NULL_HANDLE) {
    return false;
  }
  snapshot->resource.image = ToOpaque(image_view->second.image);
  snapshot->resource.format = static_cast<std::uint32_t>(image_view->second.format);
  snapshot->resource.mip_level = image_view->second.subresource_range.baseMipLevel;
  snapshot->resource.array_layer = image_view->second.subresource_range.baseArrayLayer;
  snapshot->view_type = static_cast<std::uint32_t>(image_view->second.type);
  snapshot->aspect_mask = image_view->second.subresource_range.aspectMask;
  snapshot->valid_flags |= DETROIT_DLSS_IMAGE_VIEW_VALID;
  if (image_view->second.format != VK_FORMAT_UNDEFINED) {
    snapshot->valid_flags |= DETROIT_DLSS_IMAGE_FORMAT_VALID;
  }

  const auto image = state.images.find(snapshot->resource.image);
  if (image == state.images.end()) return false;
  snapshot->image_format = static_cast<std::uint32_t>(image->second.format);
  snapshot->image_type = static_cast<std::uint32_t>(image->second.type);
  snapshot->image_mip_levels = image->second.mip_levels;
  snapshot->image_array_layers = image->second.array_layers;
  snapshot->image_width = image->second.extent.width;
  snapshot->image_height = image->second.extent.height;
  snapshot->image_depth = image->second.extent.depth;
  snapshot->sample_count = static_cast<std::uint32_t>(image->second.samples);
  snapshot->image_usage = image->second.usage;
  snapshot->image_create_flags = image->second.flags;
  snapshot->valid_flags |= DETROIT_DLSS_IMAGE_VALID;

  const auto& range = image_view->second.subresource_range;
  if (range.baseMipLevel < image->second.mip_levels
      && range.baseArrayLayer < image->second.array_layers) {
    const std::uint32_t available_levels =
        image->second.mip_levels - range.baseMipLevel;
    const std::uint32_t available_layers =
        image->second.array_layers - range.baseArrayLayer;
    snapshot->level_count = range.levelCount == VK_REMAINING_MIP_LEVELS
                                ? available_levels
                                : range.levelCount;
    snapshot->layer_count = range.layerCount == VK_REMAINING_ARRAY_LAYERS
                                ? available_layers
                                : range.layerCount;
    if (snapshot->level_count != 0u && snapshot->level_count <= available_levels
        && snapshot->layer_count != 0u && snapshot->layer_count <= available_layers) {
      snapshot->valid_flags |= DETROIT_DLSS_IMAGE_SUBRESOURCE_VALID;
    }
  }

  snapshot->resource.width = MipExtent(image->second.extent.width, range.baseMipLevel);
  snapshot->resource.height = MipExtent(image->second.extent.height, range.baseMipLevel);
  if (snapshot->resource.width != 0u && snapshot->resource.height != 0u
      && image->second.extent.depth != 0u) {
    snapshot->valid_flags |= DETROIT_DLSS_IMAGE_EXTENT_VALID;
  }
  return (snapshot->valid_flags & DETROIT_DLSS_IMAGE_MANDATORY_MASK)
         == DETROIT_DLSS_IMAGE_MANDATORY_MASK;
}

