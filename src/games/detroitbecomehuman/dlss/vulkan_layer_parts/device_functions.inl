// Buffer memory, tracked device functions, bootstrap status.
// Part of vulkan_layer.cpp: included at its original place inside it (rebuild Phase 2, Dec 11 2026: the code
// was moved unchanged, in the same order; not a standalone header).

VkDeviceSize BufferMemorySize(const State& state, VkDevice device, VkBuffer buffer) {
  if (state.next_get_buffer_memory_requirements == nullptr || buffer == VK_NULL_HANDLE) return 0u;
  VkMemoryRequirements requirements = {};
  state.next_get_buffer_memory_requirements(device, buffer, &requirements);
  return requirements.size;
}

VKAPI_ATTR VkResult VKAPI_CALL LayerObserveBindBufferMemory(
    VkDevice device,
    VkBuffer buffer,
    VkDeviceMemory memory,
    VkDeviceSize memory_offset) {
  auto* state = FindDeviceFast(device);
  if (state == nullptr || state->next_bind_buffer_memory == nullptr) {
    return VK_ERROR_INITIALIZATION_FAILED;
  }
  const VkResult result =
      state->next_bind_buffer_memory(device, buffer, memory, memory_offset);
  if (result == VK_SUCCESS) {
    const VkDeviceSize size = BufferMemorySize(*state, device, buffer);
    const std::unique_lock lock(state->mapped_buffer_mutex);
    state->narrow_buffer_bindings[ToOpaque(buffer)] = {
        .memory = memory,
        .offset = memory_offset,
        .size = size,
    };
  }
  return result;
}

VKAPI_ATTR VkResult VKAPI_CALL LayerObserveBindBufferMemory2(
    VkDevice device,
    std::uint32_t bind_info_count,
    const VkBindBufferMemoryInfo* bind_infos) {
  auto* state = FindDeviceFast(device);
  if (state == nullptr || state->next_bind_buffer_memory2 == nullptr) {
    return VK_ERROR_EXTENSION_NOT_PRESENT;
  }
  const VkResult result =
      state->next_bind_buffer_memory2(device, bind_info_count, bind_infos);
  if (result == VK_SUCCESS && bind_infos != nullptr) {
    for (std::uint32_t index = 0u; index < bind_info_count; ++index) {
      const VkDeviceSize size = BufferMemorySize(*state, device, bind_infos[index].buffer);
      const std::unique_lock lock(state->mapped_buffer_mutex);
      state->narrow_buffer_bindings[ToOpaque(bind_infos[index].buffer)] = {
          .memory = bind_infos[index].memory,
          .offset = bind_infos[index].memoryOffset,
          .size = size,
      };
    }
  }
  return result;
}

VKAPI_ATTR VkResult VKAPI_CALL LayerObserveMapMemory(
    VkDevice device,
    VkDeviceMemory memory,
    VkDeviceSize offset,
    VkDeviceSize size,
    VkMemoryMapFlags flags,
    void** data) {
  auto* state = FindDeviceFast(device);
  if (state == nullptr || state->next_map_memory == nullptr) {
    return VK_ERROR_INITIALIZATION_FAILED;
  }
  const VkResult result =
      state->next_map_memory(device, memory, offset, size, flags, data);
  if (result == VK_SUCCESS && data != nullptr && *data != nullptr) {
    const std::unique_lock lock(state->mapped_buffer_mutex);
    state->narrow_mapped_memories[ToOpaque(memory)] = {
        .pointer = *data,
        .offset = offset,
        .size = size,
    };
  }
  return result;
}

VKAPI_ATTR void VKAPI_CALL LayerObserveUnmapMemory(
    VkDevice device, VkDeviceMemory memory) {
  auto* state = FindDeviceFast(device);
  if (state == nullptr) return;
  {
    const std::unique_lock lock(state->mapped_buffer_mutex);
    const auto mapped = state->narrow_mapped_memories.find(ToOpaque(memory));
    if (mapped != state->narrow_mapped_memories.end()) {
      mapped->second.pointer = nullptr;
    }
  }
  if (state->next_unmap_memory != nullptr) {
    state->next_unmap_memory(device, memory);
  }
}

VKAPI_ATTR void VKAPI_CALL LayerObserveDestroyBuffer(
    VkDevice device,
    VkBuffer buffer,
    const VkAllocationCallbacks* allocator) {
  auto* state = FindDeviceFast(device);
  if (state == nullptr) return;
#ifdef DETROIT_RT_POC
  rt_poc::NoteBufferDestroyed(ToOpaque(buffer));  // research builds: the RT scene's buffer map
#endif
  ForgetLightBuffer(buffer);  // Dec 3 2026 review: the game's light / cluster buffers
  // Dec 10 2026 review: forget the binding BEFORE the driver frees the handle. Vulkan reuses handles, so erasing after
  // the call could delete the record of a new buffer another thread created and bound with the same handle in between
  // (ReadGameBuffer would then think the game holds no mapping and map the memory itself).
  {
    const std::unique_lock lock(state->mapped_buffer_mutex);
    state->narrow_buffer_bindings.erase(ToOpaque(buffer));
  }
  if (state->next_destroy_buffer != nullptr) {
    state->next_destroy_buffer(device, buffer, allocator);
  }
}

VKAPI_ATTR VkResult VKAPI_CALL LayerObserveCreatePipelineLayout(
    VkDevice device,
    const VkPipelineLayoutCreateInfo* create_info,
    const VkAllocationCallbacks* allocator,
    VkPipelineLayout* pipeline_layout) {
  auto* state = FindDeviceFast(device);
  if (state == nullptr || state->next_create_pipeline_layout == nullptr) {
    return VK_ERROR_INITIALIZATION_FAILED;
  }
  const VkResult result =
      state->next_create_pipeline_layout(device, create_info, allocator, pipeline_layout);
  if (result == VK_SUCCESS && create_info != nullptr && pipeline_layout != nullptr
      && *pipeline_layout != VK_NULL_HANDLE) {
    PipelineLayoutState layout = {};
    if (create_info->pSetLayouts != nullptr) {
      layout.set_layouts.assign(
          create_info->pSetLayouts, create_info->pSetLayouts + create_info->setLayoutCount);
    }
    if (create_info->pPushConstantRanges != nullptr) {
      layout.push_constant_ranges.assign(
          create_info->pPushConstantRanges,
          create_info->pPushConstantRanges + create_info->pushConstantRangeCount);
    }
    const std::lock_guard lock(state->tracking_mutex);
    state->sssr_layouts[ToOpaque(*pipeline_layout)] = std::move(layout);
  }
#ifdef DETROIT_RT_POC
  if (result == VK_SUCCESS && pipeline_layout != nullptr) rt_poc::OnPipelineLayoutCreated(*pipeline_layout, create_info);
#endif
  return result;
}

VKAPI_ATTR void VKAPI_CALL LayerObserveDestroyPipelineLayout(
    VkDevice device,
    VkPipelineLayout pipeline_layout,
    const VkAllocationCallbacks* allocator) {
  auto* state = FindDeviceFast(device);
  if (state == nullptr) return;
  {
    const std::lock_guard lock(state->tracking_mutex);
    state->sssr_layouts.erase(ToOpaque(pipeline_layout));
  }
  if (state->next_destroy_pipeline_layout != nullptr) {
    state->next_destroy_pipeline_layout(device, pipeline_layout, allocator);
  }
}

VKAPI_ATTR void VKAPI_CALL LayerObserveFreeMemory(
    VkDevice device,
    VkDeviceMemory memory,
    const VkAllocationCallbacks* allocator) {
  auto* state = FindDeviceFast(device);
  if (state == nullptr) return;
  {
    const std::unique_lock lock(state->mapped_buffer_mutex);
    state->narrow_mapped_memories.erase(ToOpaque(memory));
  }
  if (state->next_free_memory != nullptr) {
    state->next_free_memory(device, memory, allocator);
  }
}

VKAPI_ATTR void VKAPI_CALL LayerUpdateDynamicConstantBufferDescriptorSets(
    VkDevice device,
    std::uint32_t descriptor_write_count,
    const VkWriteDescriptorSet* descriptor_writes,
    std::uint32_t descriptor_copy_count,
    const VkCopyDescriptorSet* descriptor_copies) {
  PFN_vkUpdateDescriptorSets trampoline = nullptr;
  if (fast_command_dispatch_key.load(std::memory_order_acquire)
      == DispatchKey(device)) {
    trampoline = fast_update_descriptor_sets.load(std::memory_order_relaxed);
  }
  if (trampoline == nullptr) {
    auto* state = FindDeviceFast(device);
    if (state != nullptr) trampoline = state->next_update_descriptor_sets;
  }
  if (trampoline == nullptr) return;

#ifdef DETROIT_TEST_TOOLS
  CensusDescriptorUpdates(descriptor_write_count, descriptor_writes, descriptor_copy_count, descriptor_copies);
#endif
  ObservePassDescriptorWrites(descriptor_write_count, descriptor_writes);
  ObserveShadowDescriptorCopies(descriptor_copy_count, descriptor_copies);
#ifdef DETROIT_RT_POC
  rt_poc::OnDescriptorWrites(descriptor_write_count, descriptor_writes, descriptor_copy_count, descriptor_copies);
  // The RT sun shadow takeover test (Dec 8 2026, off by default): the sun shadow maps' sampler becomes ours.
  std::vector<VkWriteDescriptorSet> takeover_writes;
  std::vector<VkDescriptorImageInfo> takeover_images;
  if (rt_poc::SunTakeoverWanted()) {
    descriptor_writes = TakeoverShadowWrites(descriptor_write_count, descriptor_writes, takeover_writes, takeover_images);
  }
#endif

  auto& current = GetCurrentDynamicDescriptorUpdateScope();
  const auto previous = current;
  current = {
      .device = device,
      .write_count = descriptor_write_count,
      .writes = descriptor_writes,
  };
  trampoline(
      device,
      descriptor_write_count,
      descriptor_writes,
      descriptor_copy_count,
      descriptor_copies);
  current = previous;
}

VKAPI_ATTR VkResult VKAPI_CALL LayerBeginCommandBuffer(
    VkCommandBuffer command_buffer, const VkCommandBufferBeginInfo* begin_info) {
  PFN_vkBeginCommandBuffer trampoline = nullptr;
  if (fast_command_dispatch_key.load(std::memory_order_acquire)
      == DispatchKey(command_buffer)) {
    trampoline = fast_begin_command_buffer.load(std::memory_order_relaxed);
  }
  if (trampoline == nullptr) {
    auto* state = FindDeviceFast(command_buffer);
    if (state != nullptr) trampoline = state->next_begin_command_buffer;
  }
  if (trampoline == nullptr) return VK_ERROR_INITIALIZATION_FAILED;
  const VkResult result = trampoline(command_buffer, begin_info);
  if (result == VK_SUCCESS) {
    // ReShade emits reset_command_list before its downstream begin call. Only
    // recycle NGX/scratch state after the driver accepted the new recording.
    renodx::games::detroitbecomehuman::dlss::embedded::
        RecycleFeatureCommandBuffer(ToOpaque(command_buffer));
    ResetComputeBindHistory(command_buffer);
    if (t_graphics_set_one.command_buffer == command_buffer) t_graphics_set_one = {};
    if (t_shadow_set_one.command_buffer == command_buffer) t_shadow_set_one = {};
    if (t_pending_contact_sun.command_buffer == command_buffer) {
      // A deferred capture whose command buffer never bound the maps: not published (contact::g_shadow_defer).
      t_pending_contact_sun = {};
#ifdef DETROIT_TEST_TOOLS
      GetDescriptorCensus().pending_dropped.fetch_add(1u, std::memory_order_relaxed);
#endif
    }
    auto& local = GetCurrentThreadComputeCommandState();
    auto next_generation = local.recording_generation + 1u;
    if (next_generation == 0u) next_generation = 1u;
    local = {
        .command_buffer = ToOpaque(command_buffer),
        .begin_flags = begin_info != nullptr ? begin_info->flags : 0u,
        .recording_generation = next_generation,
        .recording_active = true,
    };
  }
  return result;
}

VKAPI_ATTR void VKAPI_CALL LayerCmdBindDescriptorSets(
    VkCommandBuffer command_buffer,
    VkPipelineBindPoint pipeline_bind_point,
    VkPipelineLayout layout,
    std::uint32_t first_set,
    std::uint32_t descriptor_set_count,
    const VkDescriptorSet* descriptor_sets,
    std::uint32_t dynamic_offset_count,
    const std::uint32_t* dynamic_offsets) {
  PFN_vkCmdBindDescriptorSets trampoline = nullptr;
  if (fast_command_dispatch_key.load(std::memory_order_acquire)
      == DispatchKey(command_buffer)) {
    trampoline =
        fast_cmd_bind_descriptor_sets.load(std::memory_order_relaxed);
  }
  if (trampoline == nullptr) {
    auto* state = FindDeviceFast(command_buffer);
    if (state != nullptr) trampoline = state->next_cmd_bind_descriptor_sets;
  }
  if (trampoline == nullptr) return;
  trampoline(
      command_buffer,
      pipeline_bind_point,
      layout,
      first_set,
      descriptor_set_count,
      descriptor_sets,
      dynamic_offset_count,
      dynamic_offsets);

  if (pipeline_bind_point == VK_PIPELINE_BIND_POINT_COMPUTE) {
    RecordComputeBind(
        command_buffer, layout, first_set, descriptor_set_count, descriptor_sets,
        dynamic_offset_count, dynamic_offsets);
  }

  if (pipeline_bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS
      && descriptor_set_count != 0u && descriptor_sets != nullptr) {
    // Remember the bindless set 1 for the game's shadow maps (see PublishContactSun).
    if (first_set <= kShadowTexturesSet
        && kShadowTexturesSet - first_set < descriptor_set_count) {
      NoteGraphicsSetOne(command_buffer, descriptor_sets[kShadowTexturesSet - first_set], layout);
    }
#ifdef DETROIT_RT_POC
    rt_poc::OnGraphicsBind(
        command_buffer, layout, first_set, descriptor_set_count, descriptor_sets, dynamic_offset_count,
        dynamic_offsets);
#endif
    ProbePassConstants(
        command_buffer, descriptor_set_count, descriptor_sets,
        dynamic_offset_count, dynamic_offsets);
#ifdef DETROIT_UPSCALER_FSR
    // Frame generation (AMD FSR or NVIDIA DLSS): the main camera's matrices for every frame (step 4d).
    if (CameraSnapshotsWanted()) {
      ProbeCameraSnapshot(
          command_buffer, descriptor_set_count, descriptor_sets, dynamic_offset_count, dynamic_offsets);
    }
#endif
  }

  if (!runtime_command_tracking_enabled.load(std::memory_order_acquire)) return;

  if (pipeline_bind_point != VK_PIPELINE_BIND_POINT_COMPUTE
      || first_set != DETROIT_DLSS_TAA_DESCRIPTOR_SET
      || descriptor_set_count == 0u || descriptor_sets == nullptr
      || dynamic_offset_count != 1u || dynamic_offsets == nullptr) {
    return;
  }
  auto& local = GetCurrentThreadComputeCommandState();
  if (!local.recording_active
      || local.command_buffer != ToOpaque(command_buffer)) {
    return;
  }
  local.descriptor_layout = layout;
  local.descriptor_set = descriptor_sets[0u];
  local.constants_dynamic_offset = dynamic_offsets[0u];
  local.descriptor_bound_after_begin = true;
  local.evaluation_claimed = false;
}


PFN_vkVoidFunction FindTrackedDeviceFunction(const char* name) {
#ifdef DETROIT_RT_POC
  // Ray-tracing proof of concept: descriptor set layouts (only with RtPoc=1). It asks the albedo output first.
  if (const auto poc = rt_poc::FindDeviceFunction(name); poc != nullptr) return poc;
#else
  // The albedo output (Material Colors): its pipeline, render pass and framebuffer hooks, only while it is on.
  if (const auto albedo = albedo_probe::FindDeviceFunction(name); albedo != nullptr) return albedo;
#endif
  // Layout tracking must be live before the game creates its layouts, so these
  // two are not gated on native_command_hooks_installed.
  if (std::strcmp(name, "vkCreatePipelineLayout") == 0) {
    return reinterpret_cast<PFN_vkVoidFunction>(&LayerObserveCreatePipelineLayout);
  }
  if (std::strcmp(name, "vkDestroyPipelineLayout") == 0) {
    return reinterpret_cast<PFN_vkVoidFunction>(&LayerObserveDestroyPipelineLayout);
  }
  if (!native_command_hooks_installed.load(std::memory_order_acquire)) {
    return nullptr;
  }
  if (std::strcmp(name, "vkBeginCommandBuffer") == 0) {
    return reinterpret_cast<PFN_vkVoidFunction>(&LayerBeginCommandBuffer);
  }
  if (std::strcmp(name, "vkCmdBindDescriptorSets") == 0) {
    return reinterpret_cast<PFN_vkVoidFunction>(&LayerCmdBindDescriptorSets);
  }
  if (std::strcmp(name, "vkUpdateDescriptorSets") == 0) {
    return reinterpret_cast<PFN_vkVoidFunction>(
        &LayerUpdateDynamicConstantBufferDescriptorSets);
  }
  if (std::strcmp(name, "vkCreateDescriptorUpdateTemplate") == 0
      || std::strcmp(name, "vkCreateDescriptorUpdateTemplateKHR") == 0) {
    return reinterpret_cast<PFN_vkVoidFunction>(
        &LayerCreateDynamicDescriptorUpdateTemplate);
  }
  if (std::strcmp(name, "vkDestroyDescriptorUpdateTemplate") == 0
      || std::strcmp(name, "vkDestroyDescriptorUpdateTemplateKHR") == 0) {
    return reinterpret_cast<PFN_vkVoidFunction>(
        &LayerDestroyDynamicDescriptorUpdateTemplate);
  }
  if (std::strcmp(name, "vkUpdateDescriptorSetWithTemplate") == 0
      || std::strcmp(name, "vkUpdateDescriptorSetWithTemplateKHR") == 0) {
    return reinterpret_cast<PFN_vkVoidFunction>(
        &LayerUpdateDynamicDescriptorSetWithTemplate);
  }
  if (std::strcmp(name, "vkBindBufferMemory") == 0) {
    return reinterpret_cast<PFN_vkVoidFunction>(&LayerObserveBindBufferMemory);
  }
  if (std::strcmp(name, "vkBindBufferMemory2") == 0
      || std::strcmp(name, "vkBindBufferMemory2KHR") == 0) {
    return reinterpret_cast<PFN_vkVoidFunction>(&LayerObserveBindBufferMemory2);
  }
  if (std::strcmp(name, "vkMapMemory") == 0) {
    return reinterpret_cast<PFN_vkVoidFunction>(&LayerObserveMapMemory);
  }
  if (std::strcmp(name, "vkUnmapMemory") == 0) {
    return reinterpret_cast<PFN_vkVoidFunction>(&LayerObserveUnmapMemory);
  }
  if (std::strcmp(name, "vkDestroyBuffer") == 0) {
    return reinterpret_cast<PFN_vkVoidFunction>(&LayerObserveDestroyBuffer);
  }
  if (std::strcmp(name, "vkFreeMemory") == 0) {
    return reinterpret_cast<PFN_vkVoidFunction>(&LayerObserveFreeMemory);
  }
  return nullptr;
}

void DETROIT_DLSS_CALL BridgeShutdown() {
  const auto state = GetActiveDevice();
  if (state != nullptr) RequestNgxShutdown(state.get());
}

std::mutex bootstrap_detail_mutex;
std::string bootstrap_detail = "First-run setup";

void SetBootstrapStatus(BootstrapStatus status, std::string detail) {
  const std::lock_guard lock(bootstrap_detail_mutex);
  if (bootstrap_status.load(std::memory_order_relaxed) == status
      && bootstrap_detail == detail) {
    return;
  }
  bootstrap_detail = std::move(detail);
  bootstrap_status.store(status, std::memory_order_release);
  bootstrap_status_revision.fetch_add(1u, std::memory_order_release);
}

std::shared_ptr<InstanceState> EnsureInstanceState(VkInstance instance) {
  if (instance == VK_NULL_HANDLE || reshade_get_instance_proc_addr == nullptr) return nullptr;
  if (const auto existing = FindInstance(instance); existing != nullptr) return existing;
  auto state = std::make_shared<InstanceState>();
  state->instance = instance;
  state->next_get_instance_proc_addr = reshade_get_instance_proc_addr;
  state->ngx_extensions_enabled = false;
  const std::lock_guard lock(state_mutex);
  const auto [iterator, inserted] = instances.emplace(DispatchKey(instance), state);
  return inserted ? state : iterator->second;
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL HookGetDeviceProcAddr(
    VkDevice device, const char* name);
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL HookGetInstanceProcAddr(
    VkInstance instance, const char* name);

// [renodx-preset1] FrameGeneration at startup (defined with the frame generation queues).
int FrameGenerationChoiceAtStartup();
constexpr int kFrameGenerationAmd = 1;
constexpr int kFrameGenerationNvidia = 2;

VKAPI_ATTR VkResult VKAPI_CALL HookCreateInstance(
    const VkInstanceCreateInfo* create_info,
    const VkAllocationCallbacks* allocator,
    VkInstance* instance) {
  Trace("HookCreateInstance: enter");
  if (create_info == nullptr || instance == nullptr) return VK_ERROR_INITIALIZATION_FAILED;
  if (reshade_create_instance == nullptr) return VK_ERROR_INITIALIZATION_FAILED;

  bool ngx_extensions_enabled = false;
  std::vector<std::string> extension_storage;
  std::vector<const char*> enabled_extensions;
  VkInstanceCreateInfo amended_create_info = *create_info;
  if (cached_extensions_ready.load(std::memory_order_acquire)) {
    std::vector<std::string> required;
    ngx_extensions_enabled = ReadCachedNgxExtensions(true, &required)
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
    Trace(ngx_extensions_enabled ? "HookCreateInstance: NGX extensions appended"
                                 : "HookCreateInstance: invalid cache; native fallback");
  }

  // NVIDIA DLSS frame generation (Streamline): the instance asks for Vulkan 1.3 and the
  // external memory / semaphore capability extensions, as Streamline's own vkCreateInstance
  // does (its code uses Vulkan 1.3 function names). If the driver refuses, the game's own
  // request is used and NVIDIA DLSS stays off.
  const std::uint32_t requested_api_version =
      create_info->pApplicationInfo != nullptr && create_info->pApplicationInfo->apiVersion != 0u
          ? create_info->pApplicationInfo->apiVersion
          : VK_API_VERSION_1_0;
  std::uint32_t api_version = requested_api_version;
  const VkInstanceCreateInfo fallback_create_info = amended_create_info;
  VkApplicationInfo streamline_application_info = {};
  std::vector<const char*> streamline_extensions;
  bool streamline_changes = false;
  if (FrameGenerationChoiceAtStartup() == kFrameGenerationNvidia) {
    if (requested_api_version < VK_API_VERSION_1_3) {
      if (create_info->pApplicationInfo != nullptr) {
        streamline_application_info = *create_info->pApplicationInfo;
      } else {
        streamline_application_info.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
      }
      streamline_application_info.apiVersion = VK_API_VERSION_1_3;
      amended_create_info.pApplicationInfo = &streamline_application_info;
      api_version = VK_API_VERSION_1_3;
      streamline_changes = true;
    }
    if (amended_create_info.ppEnabledExtensionNames != nullptr) {
      streamline_extensions.assign(
          amended_create_info.ppEnabledExtensionNames,
          amended_create_info.ppEnabledExtensionNames + amended_create_info.enabledExtensionCount);
    }
    for (const char* wanted :
         {VK_KHR_EXTERNAL_MEMORY_CAPABILITIES_EXTENSION_NAME, VK_KHR_EXTERNAL_SEMAPHORE_CAPABILITIES_EXTENSION_NAME}) {
      const bool present = std::any_of(
          streamline_extensions.begin(), streamline_extensions.end(), [wanted](const char* name) {
            return name != nullptr && std::strcmp(name, wanted) == 0;
          });
      if (!present) {
        streamline_extensions.push_back(wanted);
        streamline_changes = true;
      }
    }
    amended_create_info.enabledExtensionCount = static_cast<std::uint32_t>(streamline_extensions.size());
    amended_create_info.ppEnabledExtensionNames = streamline_extensions.data();
  }

#ifdef DETROIT_TEST_TOOLS
  // Test build only (Dec 10 2026, the author: "name the passes"): VK_EXT_debug_utils, so DGI's passes carry debug labels and
  // its buffers names (gpu_crash.hpp Mark / NameObject) in RenderDoc, Nsight and the sync checker. The loader itself
  // provides the extension; appended last so a refusal can drop it again below.
  std::vector<const char*> debug_utils_extensions;
  bool debug_utils_added = false;
  bool debug_utils_requested = false;  // the game asked for it itself
  {
    const char* const* names = amended_create_info.ppEnabledExtensionNames;
    const std::uint32_t count = names != nullptr ? amended_create_info.enabledExtensionCount : 0u;
    const bool present = std::any_of(names, names + count, [](const char* name) {
      return name != nullptr && std::strcmp(name, VK_EXT_DEBUG_UTILS_EXTENSION_NAME) == 0;
    });
    debug_utils_requested = present;
    if (!present) {
      if (count > 0u) debug_utils_extensions.assign(names, names + count);
      debug_utils_extensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
      amended_create_info.enabledExtensionCount = static_cast<std::uint32_t>(debug_utils_extensions.size());
      amended_create_info.ppEnabledExtensionNames = debug_utils_extensions.data();
      debug_utils_added = true;
    }
  }
#endif

  loaded_early.store(true, std::memory_order_release);
  VkResult result = reshade_create_instance(&amended_create_info, allocator, instance);
#ifdef DETROIT_TEST_TOOLS
  if (result != VK_SUCCESS && debug_utils_added) {
    reshade::log::message(
        reshade::log::level::warning,
        std::format("Detroit GPU crash: the instance was refused with VK_EXT_debug_utils (result {}); retrying without "
                    "it, so DGI's pass labels stay off.",
                    static_cast<int>(result))
            .c_str());
    amended_create_info.enabledExtensionCount -= 1u;  // drop the appended VK_EXT_debug_utils
    debug_utils_added = false;
    result = reshade_create_instance(&amended_create_info, allocator, instance);
  }
#endif
  if (result != VK_SUCCESS && streamline_changes) {
    reshade::log::message(
        reshade::log::level::warning,
        std::format(
            "Detroit FG: NVIDIA DLSS: the driver refused the Vulkan 1.3 instance (result {}); using the "
            "game's own request, so NVIDIA DLSS stays off.",
            static_cast<int>(result))
            .c_str());
    amended_create_info = fallback_create_info;
    api_version = requested_api_version;
    streamline_changes = false;
    result = reshade_create_instance(&amended_create_info, allocator, instance);
  }
  if (result == VK_SUCCESS) {
    auto state = std::make_shared<InstanceState>();
    state->instance = *instance;
    state->next_get_instance_proc_addr = reshade_get_instance_proc_addr;
    state->ngx_extensions_enabled = ngx_extensions_enabled;
    state->api_version = api_version;
    if (FrameGenerationChoiceAtStartup() == kFrameGenerationNvidia
        && amended_create_info.ppEnabledExtensionNames != nullptr) {
      for (std::uint32_t i = 0u; i < amended_create_info.enabledExtensionCount; ++i) {
        const char* name = amended_create_info.ppEnabledExtensionNames[i];
        if (name == nullptr) continue;
        if (!state->enabled_extensions.empty()) state->enabled_extensions += ' ';
        state->enabled_extensions += name;
      }
      if (streamline_changes) {
        reshade::log::message(
            reshade::log::level::info,
            std::format(
                "Detroit FG: NVIDIA DLSS: Vulkan instance created for version {}.{} (the game asks for {}.{}), "
                "with {} extensions: {}.",
                VK_API_VERSION_MAJOR(api_version),
                VK_API_VERSION_MINOR(api_version),
                VK_API_VERSION_MAJOR(requested_api_version),
                VK_API_VERSION_MINOR(requested_api_version),
                amended_create_info.enabledExtensionCount,
                state->enabled_extensions)
                .c_str());
      }
    }
    const std::lock_guard lock(state_mutex);
    instances[DispatchKey(*instance)] = std::move(state);
#ifdef DETROIT_TEST_TOOLS
    // The GPU crash reporter's debug messenger (the driver's address binding reports; gpu_crash.hpp).
    if (debug_utils_added || debug_utils_requested) gpu_crash::OnInstanceCreated(*instance, reshade_get_instance_proc_addr);
#endif
  }
  return result;
}

VKAPI_ATTR void VKAPI_CALL HookDestroyInstance(
    VkInstance instance,
    const VkAllocationCallbacks* allocator) {
  const auto state = FindInstance(instance);
  if (state == nullptr) return;
  const auto trampoline = reinterpret_cast<PFN_vkDestroyInstance>(
      state->next_get_instance_proc_addr(instance, "vkDestroyInstance"));
  gpu_crash::OnInstanceDestroyed(instance);
  {
    const std::lock_guard lock(state_mutex);
    instances.erase(DispatchKey(instance));
  }
  if (trampoline != nullptr) trampoline(instance, allocator);
}

