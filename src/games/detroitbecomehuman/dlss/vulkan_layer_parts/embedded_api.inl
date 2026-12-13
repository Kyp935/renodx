// The embedded API: command tracking, DLSS feature calls, executable check.
// Part of vulkan_layer.cpp: included at its original place inside it (rebuild Phase 2, Dec 11 2026: the code
// was moved unchanged, in the same order; not a standalone header).

void SetRuntimeCommandTracking(bool enabled) {
  runtime_command_tracking_enabled.store(enabled, std::memory_order_release);
}

bool GetCommandRecordingMetadata(
    std::uint64_t command_buffer,
    CommandRecordingMetadata* metadata) {
  return ReadCommandRecordingMetadata(
      command_buffer,
      0u,
      0u,
      false,
      metadata);
}

bool GetCurrentDynamicConstantBufferBinding(
    std::uint64_t device,
    std::uint64_t descriptor_set,
    DynamicConstantBufferBinding* binding) {
  if (binding == nullptr) return false;
  *binding = {};
  const auto& current = GetCurrentDynamicDescriptorUpdateScope();
  if (device == 0u || descriptor_set == 0u
      || ToOpaque(current.device) != device) {
    return false;
  }

  bool found = false;
  if (current.writes != nullptr) {
    for (std::uint32_t index = 0u; index < current.write_count; ++index) {
      const auto& write = current.writes[index];
      if (ToOpaque(write.dstSet) != descriptor_set
          || write.dstBinding != DETROIT_DLSS_TAA_CONSTANT_BINDING_52
          || write.dstArrayElement != 0u || write.descriptorCount != 1u
          || write.descriptorType != VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC
          || write.pBufferInfo == nullptr
          || write.pBufferInfo[0u].buffer == VK_NULL_HANDLE) {
        continue;
      }
      *binding = {
          .buffer = ToOpaque(write.pBufferInfo[0u].buffer),
          .offset = write.pBufferInfo[0u].offset,
          .range = write.pBufferInfo[0u].range,
          .descriptor_type = static_cast<std::uint32_t>(write.descriptorType),
      };
      found = true;
    }
  }
  if (current.template_data != nullptr
      && current.descriptor_update_template != VK_NULL_HANDLE
      && ToOpaque(current.template_descriptor_set) == descriptor_set) {
    const auto state = FindDeviceSharedFast(current.device);
    if (state != nullptr) {
      const std::shared_lock lock(state->descriptor_template_mutex);
      const auto entry = state->dynamic_descriptor_templates.find(
          ToOpaque(current.descriptor_update_template));
      if (entry != state->dynamic_descriptor_templates.end()) {
        VkDescriptorBufferInfo buffer_info = {};
        std::memcpy(
            &buffer_info,
            static_cast<const std::uint8_t*>(current.template_data)
                + entry->second.offset,
            sizeof(buffer_info));
        if (buffer_info.buffer != VK_NULL_HANDLE) {
          *binding = {
              .buffer = ToOpaque(buffer_info.buffer),
              .offset = buffer_info.offset,
              .range = buffer_info.range,
              .descriptor_type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
          };
          found = true;
        }
      }
    }
  }
  return found;
}

bool ReadPersistentlyMappedBufferRange(
    std::uint64_t device,
    std::uint64_t buffer,
    std::uint64_t offset,
    std::uint64_t size,
    void* destination,
    MappedBufferReadDiagnostics* diagnostics) {
  if (diagnostics != nullptr) *diagnostics = {};
  const auto fail = [diagnostics](MappedBufferReadDetail detail) {
    if (diagnostics != nullptr) diagnostics->detail = detail;
    return false;
  };
  if (device == 0u || buffer == 0u || size == 0u || destination == nullptr) {
    return fail(MappedBufferReadDetail::kInvalidArgument);
  }
  const auto state = FindDeviceSharedFast(FromOpaque<VkDevice>(device));
  if (state == nullptr || state->destroying.load(std::memory_order_acquire)) {
    return fail(MappedBufferReadDetail::kDeviceUnavailable);
  }

  const std::shared_lock lock(state->mapped_buffer_mutex);
  if (diagnostics != nullptr) {
    diagnostics->tracked_buffer_count = state->narrow_buffer_bindings.size();
    diagnostics->tracked_memory_count = state->narrow_mapped_memories.size();
  }
  const auto binding = state->narrow_buffer_bindings.find(buffer);
  if (binding == state->narrow_buffer_bindings.end()
      || binding->second.memory == VK_NULL_HANDLE) {
    return fail(MappedBufferReadDetail::kBufferBindingMissing);
  }
  if (diagnostics != nullptr) {
    diagnostics->memory = ToOpaque(binding->second.memory);
    diagnostics->binding_offset = binding->second.offset;
  }
  const auto mapped = state->narrow_mapped_memories.find(
      ToOpaque(binding->second.memory));
  if (mapped == state->narrow_mapped_memories.end()) {
    return fail(MappedBufferReadDetail::kMappedMemoryMissing);
  }
  if (diagnostics != nullptr) {
    diagnostics->mapped_offset = mapped->second.offset;
    diagnostics->mapped_size = mapped->second.size;
  }
  if (mapped->second.pointer == nullptr) {
    return fail(MappedBufferReadDetail::kMappedPointerMissing);
  }

  std::uint64_t absolute_offset = 0u;
  if (!AddWithoutOverflow(binding->second.offset, offset, &absolute_offset)) {
    return fail(MappedBufferReadDetail::kOffsetOverflow);
  }
  if (diagnostics != nullptr) diagnostics->absolute_offset = absolute_offset;
  if (absolute_offset < mapped->second.offset) {
    return fail(MappedBufferReadDetail::kBeforeMappedRange);
  }
  const std::uint64_t relative_offset =
      absolute_offset - mapped->second.offset;
  if (diagnostics != nullptr) diagnostics->relative_offset = relative_offset;
  if (mapped->second.size != VK_WHOLE_SIZE
      && (relative_offset > mapped->second.size
          || size > mapped->second.size - relative_offset)) {
    return fail(MappedBufferReadDetail::kMappedRangeExceeded);
  }
  // Dec 10 2026 review: the game maps whole allocations (VK_WHOLE_SIZE), so the check above never ran for them and a
  // large probe offset could read past the allocation's end. Stay inside the buffer itself when its size is known.
  if (binding->second.size != 0u
      && (offset > binding->second.size || size > binding->second.size - offset)) {
    return fail(MappedBufferReadDetail::kMappedRangeExceeded);
  }
  if (relative_offset > std::numeric_limits<std::size_t>::max()
      || size > std::numeric_limits<std::size_t>::max()) {
    return fail(MappedBufferReadDetail::kAddressRangeUnsupported);
  }
  std::memcpy(
      destination,
      static_cast<const std::uint8_t*>(mapped->second.pointer)
          + static_cast<std::size_t>(relative_offset),
      static_cast<std::size_t>(size));
  if (diagnostics != nullptr) {
    diagnostics->detail = MappedBufferReadDetail::kSuccess;
  }
  return true;
}

#ifdef DETROIT_RT_POC
// Ray-traced reflections (research builds): the CPU address of a persistently mapped buffer's
// start and how many bytes from there are mapped, so the PoC reads per-draw data without a lookup
// per draw. Same checks as ReadPersistentlyMappedBufferRange.
bool RtPocMappedBufferPointer(std::uint64_t device, std::uint64_t buffer, const std::uint8_t** pointer,
                              std::uint64_t* size) {
  if (device == 0u || buffer == 0u || pointer == nullptr || size == nullptr) return false;
  const auto state = FindDeviceSharedFast(FromOpaque<VkDevice>(device));
  if (state == nullptr || state->destroying.load(std::memory_order_acquire)) return false;
  const std::shared_lock lock(state->mapped_buffer_mutex);
  const auto binding = state->narrow_buffer_bindings.find(buffer);
  if (binding == state->narrow_buffer_bindings.end() || binding->second.memory == VK_NULL_HANDLE) return false;
  const auto mapped = state->narrow_mapped_memories.find(ToOpaque(binding->second.memory));
  if (mapped == state->narrow_mapped_memories.end() || mapped->second.pointer == nullptr) return false;
  if (binding->second.offset < mapped->second.offset) return false;
  const std::uint64_t relative = binding->second.offset - mapped->second.offset;
  if (mapped->second.size == VK_WHOLE_SIZE) return false;  // unknown extent: use the checked read
  if (relative >= mapped->second.size) return false;
  *pointer = static_cast<const std::uint8_t*>(mapped->second.pointer) + static_cast<std::size_t>(relative);
  *size = mapped->second.size - relative;
  return true;
}

// Dec 8 2026 (speed): as RtPocMappedBufferPointer, but also for memory mapped whole (VK_WHOLE_SIZE), where the mapped
// extent is not known here: *size is then UINT64_MAX and the caller bounds it by the buffer's own size (the whole
// mapping runs to the end of the allocation, which holds the bound buffer).
bool RtPocMappedBufferBase(std::uint64_t device, std::uint64_t buffer, const std::uint8_t** pointer,
                           std::uint64_t* size) {
  if (device == 0u || buffer == 0u || pointer == nullptr || size == nullptr) return false;
  const auto state = FindDeviceSharedFast(FromOpaque<VkDevice>(device));
  if (state == nullptr || state->destroying.load(std::memory_order_acquire)) return false;
  const std::shared_lock lock(state->mapped_buffer_mutex);
  const auto binding = state->narrow_buffer_bindings.find(buffer);
  if (binding == state->narrow_buffer_bindings.end() || binding->second.memory == VK_NULL_HANDLE) return false;
  const auto mapped = state->narrow_mapped_memories.find(ToOpaque(binding->second.memory));
  if (mapped == state->narrow_mapped_memories.end() || mapped->second.pointer == nullptr) return false;
  if (binding->second.offset < mapped->second.offset) return false;
  const std::uint64_t relative = binding->second.offset - mapped->second.offset;
  if (mapped->second.size != VK_WHOLE_SIZE && relative >= mapped->second.size) return false;
  *pointer = static_cast<const std::uint8_t*>(mapped->second.pointer) + static_cast<std::size_t>(relative);
  *size = mapped->second.size == VK_WHOLE_SIZE ? ~0ull : mapped->second.size - relative;
  return true;
}
#endif

bool ClaimCommandRecordingEvaluation(
    std::uint64_t command_buffer,
    std::uint64_t pipeline_layout,
    std::uint64_t descriptor_set,
    CommandRecordingMetadata* metadata) {
  return ReadCommandRecordingMetadata(
      command_buffer,
      pipeline_layout,
      descriptor_set,
      true,
      metadata);
}

void RecycleFeatureCommandBuffer(std::uint64_t command_buffer) {
  if (command_buffer == 0u) return;
  const auto native = FromOpaque<VkCommandBuffer>(command_buffer);
  auto* state = FindDeviceFast(native);
  if (state == nullptr || !MayBeFeatureRecordingCandidate(*state, native)) {
    return;
  }
  const std::lock_guard lock(state->mutex);
  state->adapter_runtime.RecycleCommandBuffer(native);
  if (state->ngx_context != nullptr) {
    state->ngx_context->DiscardRecording(command_buffer);
  }
  UnmarkFeatureRecordingCandidateLocked(state, command_buffer);
  UpdateFeatureTrackingStateLocked(state);
}

void RetireFeatureCommandBuffer(std::uint64_t command_buffer) {
  if (command_buffer == 0u) return;
  const auto native = FromOpaque<VkCommandBuffer>(command_buffer);
  auto* state = FindDeviceFast(native);
  if (state == nullptr || !MayBeFeatureRecordingCandidate(*state, native)) {
    return;
  }
  const std::lock_guard lock(state->mutex);
  (void)state->adapter_runtime.RetireCommandBuffer(native);
  if (state->ngx_context != nullptr) {
    state->ngx_context->DiscardRecording(command_buffer);
  }
  UnmarkFeatureRecordingCandidateLocked(state, command_buffer);
  UpdateFeatureTrackingStateLocked(state);
}

bool AttachEarlyHooks(
    HMODULE addon_module,
    const ExtensionCache& cache,
    bool install_native_command_hooks) {
  layer_module = addon_module;
  // Frame generation test switch (FrameGeneration on and ReShade.ini [RENODX_DETROIT_FG]
  // HideCaptureLayer=1): TikTok LIVE Studio's Vulkan capture layer is left out of this
  // game only, through the switch in its own layer manifest. Set here, before the game
  // creates its Vulkan instance, which is when the loader reads it.
  if (FrameGenerationRequestedAtStartup()) {
    static std::atomic<bool> capture_layer_checked{false};
    if (!capture_layer_checked.exchange(true, std::memory_order_acq_rel)) {
      int hide = 0;
      if (!reshade::get_config_value(nullptr, "RENODX_DETROIT_FG", "HideCaptureLayer", hide)) {
        reshade::set_config_value(nullptr, "RENODX_DETROIT_FG", "HideCaptureLayer", 0);
        hide = 0;
      }
      if (hide != 0) {
        (void)SetEnvironmentVariableW(L"DISABLE_VK_LAYER_MEDIASDK_HOOK_1", L"1");
        reshade::log::message(
            reshade::log::level::warning,
            "Detroit FG: TikTok LIVE Studio's Vulkan capture layer is hidden from this game "
            "(ReShade.ini [RENODX_DETROIT_FG] HideCaptureLayer=1).");
      }
    }
  }
  const bool runtime_hooks_enabled = install_native_command_hooks;
  native_command_hooks_installed.store(
      runtime_hooks_enabled, std::memory_order_release);
  Trace(runtime_hooks_enabled
            ? "DLAA-only Vulkan begin/b52 hooks installed"
            : "Targeted Vulkan command hooks disabled");
  if (hooks_attached.load(std::memory_order_acquire)) return true;
  const bool cache_valid = CanAttachEarlyHooks(cache);
  {
    const std::lock_guard lock(bootstrap_mutex);
    cached_extensions_ready.store(cache_valid, std::memory_order_release);
    cached_instance_extensions = cache_valid ? cache.instance_extensions : std::string();
    cached_device_extensions = cache_valid ? cache.device_extensions : std::string();
  }
  if (!cache_valid) {
    SetBootstrapStatus(BootstrapStatus::kFirstRunSetup, "First-run setup");
    return false;
  }

  const HMODULE reshade = GetModuleHandleW(L"ReShade64.dll");
  if (reshade == nullptr) {
    SetBootstrapStatus(BootstrapStatus::kNativeFallback, "ReShade64.dll is not loaded");
    return false;
  }
  reshade_create_instance = reinterpret_cast<PFN_vkCreateInstance>(
      GetProcAddress(reshade, "vkCreateInstance"));
  reshade_get_instance_proc_addr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(
      GetProcAddress(reshade, "vkGetInstanceProcAddr"));
  reshade_get_device_proc_addr = reinterpret_cast<PFN_vkGetDeviceProcAddr>(
      GetProcAddress(reshade, "vkGetDeviceProcAddr"));
  if (reshade_create_instance == nullptr || reshade_get_instance_proc_addr == nullptr
      || reshade_get_device_proc_addr == nullptr) {
    SetBootstrapStatus(BootstrapStatus::kNativeFallback, "ReShade Vulkan exports are missing");
    return false;
  }

  if (DetourTransactionBegin() != NO_ERROR
      || DetourUpdateThread(GetCurrentThread()) != NO_ERROR
      || DetourAttach(
             reinterpret_cast<PVOID*>(&reshade_create_instance),
             reinterpret_cast<PVOID>(&HookCreateInstance))
             != NO_ERROR
      || DetourAttach(
             reinterpret_cast<PVOID*>(&reshade_get_instance_proc_addr),
             reinterpret_cast<PVOID>(&HookGetInstanceProcAddr))
             != NO_ERROR
      || DetourAttach(
             reinterpret_cast<PVOID*>(&reshade_get_device_proc_addr),
             reinterpret_cast<PVOID>(&HookGetDeviceProcAddr))
             != NO_ERROR
      || DetourTransactionCommit() != NO_ERROR) {
    (void)DetourTransactionAbort();
    SetBootstrapStatus(BootstrapStatus::kNativeFallback, "Failed to attach ReShade Vulkan hooks");
    return false;
  }
  hooks_attached.store(true, std::memory_order_release);
  // The shadow-map guard (Dec 3 2026 review, item 7): its two ReShade events, here before the game makes its device,
  // only with the descriptor tracking on and a feature that binds the game's shadow maps on at start.
  if (runtime_hooks_enabled) UseShadowMapGuard();
  // GPU crash reporter (test build only; empty otherwise): which of the game's inputs it destroyed.
  if (runtime_hooks_enabled) gpu_crash::RegisterEvents();
  SetBootstrapStatus(
      cache_valid ? BootstrapStatus::kEarlyHookActive : BootstrapStatus::kFirstRunSetup,
      cache_valid ? "Early hook active" : "First-run setup");
  return true;
}


bool VerifySupportedExecutable() {
  const bool supported = IsSupportedHostExecutable();
  executable_verified.store(supported, std::memory_order_release);
  {
    const std::lock_guard lock(state_mutex);
    for (const auto& [_, state] : devices) state->supported_executable = supported;
  }
  if (!supported) {
    SetBootstrapStatus(BootstrapStatus::kNativeFallback, "Unsupported Detroit executable");
  }
  return supported;
}


void RefreshDeferredStatus() {
  if (!VerifySupportedExecutable()) return;
  const auto state = GetActiveDevice();
  if (state == nullptr) {
    SetBootstrapStatus(BootstrapStatus::kFirstRunSetup, "Waiting for Vulkan device");
  } else if (!loaded_early.load(std::memory_order_acquire)) {
    SetBootstrapStatus(BootstrapStatus::kRestartRequired, "Restart required");
  } else if (!state->ngx_extensions_enabled) {
    SetBootstrapStatus(BootstrapStatus::kNativeFallback, "NGX extension cache was not applied");
  } else {
#ifdef DETROIT_UPSCALER_FSR
    SetBootstrapStatus(
        BootstrapStatus::kEarlyHookActive,
        fsr::IsActive() ? "Early hook active; starting FSR" : "Early hook active; starting DLSS");
#else
    SetBootstrapStatus(BootstrapStatus::kEarlyHookActive, "Early hook active; checking NGX");
#endif
  }
}

void SetNativeFallback(const char* reason) {
  SetBootstrapStatus(
      BootstrapStatus::kNativeFallback,
      reason != nullptr && reason[0] != '\0' ? reason : "Native TAA fallback");
}

void SetRestartRequired() {
  SetBootstrapStatus(BootstrapStatus::kRestartRequired, "Restart required");
}


std::uint64_t GetStatusRevision() {
  return bootstrap_status_revision.load(std::memory_order_acquire);
}

const char* GetStatusText() {
  thread_local std::string copy;
  const std::lock_guard lock(bootstrap_detail_mutex);
  copy = bootstrap_detail;
  return copy.c_str();
}

bool WasLoadedEarly() { return loaded_early.load(std::memory_order_acquire); }


bool CanInsertComputeWriteBarrier(std::uint64_t command_buffer) {
  if (command_buffer == 0u) return false;
  const auto state =
      FindDeviceSharedFast(FromOpaque<VkCommandBuffer>(command_buffer));
  return state != nullptr
         && !state->destroying.load(std::memory_order_acquire)
         && state->next_cmd_pipeline_barrier != nullptr;
}

bool CaptureDofCompositeImageSnapshot(
    std::uint64_t command_buffer,
    DofCompositeImageSnapshot* snapshot,
    DofCompositeCaptureDetail* detail) {
  if (detail != nullptr) {
    *detail = DofCompositeCaptureDetail::kNotAttempted;
  }
  const auto fail = [detail](DofCompositeCaptureDetail failure) {
    if (detail != nullptr) *detail = failure;
    return false;
  };
  if (snapshot == nullptr || command_buffer == 0u) {
    return fail(DofCompositeCaptureDetail::kInvalidArgument);
  }
  *snapshot = {};
  const auto state =
      FindDeviceSharedFast(FromOpaque<VkCommandBuffer>(command_buffer));
  if (state == nullptr) {
    return fail(DofCompositeCaptureDetail::kDeviceStateUnavailable);
  }
  if (!state->supported_executable) {
    return fail(DofCompositeCaptureDetail::kUnsupportedExecutable);
  }
  if (state->destroying.load(std::memory_order_acquire)) {
    return fail(DofCompositeCaptureDetail::kDeviceDestroying);
  }
  if (state->next_cmd_push_constants == nullptr) {
    return fail(DofCompositeCaptureDetail::kPushConstantsUnavailable);
  }

  const std::lock_guard lock(state->tracking_mutex);
  const auto command =
      state->command_buffer_dof_composite_states.find(command_buffer);
  if (command == state->command_buffer_dof_composite_states.end()) {
    return fail(DofCompositeCaptureDetail::kCommandStateMissing);
  }
  if (command->second.pipeline == VK_NULL_HANDLE
      || command->second.pipeline_layout == VK_NULL_HANDLE
      || command->second.descriptor_set == VK_NULL_HANDLE
      || !command->second.dynamic_offset_valid) {
    return fail(DofCompositeCaptureDetail::kCommandStateIncomplete);
  }
  const auto descriptor_set =
      state->descriptor_sets.find(ToOpaque(command->second.descriptor_set));
  if (descriptor_set == state->descriptor_sets.end()) {
    return fail(DofCompositeCaptureDetail::kDescriptorSetMissing);
  }
  const auto descriptor_layout = state->descriptor_set_layouts.find(
      ToOpaque(descriptor_set->second.layout));
  if (descriptor_layout == state->descriptor_set_layouts.end()) {
    return fail(DofCompositeCaptureDetail::kDescriptorSetLayoutMissing);
  }
  if (!descriptor_layout->second.dof_composite_candidate) {
    return fail(DofCompositeCaptureDetail::kDescriptorSetLayoutMismatch);
  }
  const auto pipeline_layout = state->pipeline_layouts.find(
      ToOpaque(command->second.pipeline_layout));
  if (pipeline_layout == state->pipeline_layouts.end()) {
    return fail(DofCompositeCaptureDetail::kPipelineLayoutMissing);
  }
  if (pipeline_layout->second.set_layouts.size() != 1u
      || pipeline_layout->second.set_layouts[0u] != descriptor_set->second.layout
      || !HasDofCompositePushConstantRange(pipeline_layout->second)) {
    return fail(DofCompositeCaptureDetail::kPipelineLayoutMismatch);
  }
  const auto& push_constant_range =
      pipeline_layout->second.push_constant_ranges[0u];

  DofCompositeImageSnapshot candidate = {
      .command_buffer = command_buffer,
      .descriptor_set = ToOpaque(command->second.descriptor_set),
      .pipeline_layout = ToOpaque(command->second.pipeline_layout),
      .compute_pipeline = ToOpaque(command->second.pipeline),
      .descriptor_set_index = 0u,
      .binding = 16u,
      .dynamic_offset_count = 1u,
      .dynamic_offset = command->second.dynamic_offset,
      .push_constant_stage_flags = push_constant_range.stageFlags,
      .push_constant_offset = push_constant_range.offset,
      .push_constant_size = push_constant_range.size,
  };
  if (!FillImageBindingLocked(
          *state,
          descriptor_set->second,
           command->second.descriptor_set,
           candidate.binding,
           &candidate.image)) {
    return fail(DofCompositeCaptureDetail::kOutputBindingUnavailable);
  }
  if (!FillImageBindingLocked(
          *state,
          descriptor_set->second,
           command->second.descriptor_set,
           3u,
           &candidate.depth)) {
    return fail(DofCompositeCaptureDetail::kDepthBindingUnavailable);
  }
  if (candidate.image.descriptor_type
      != static_cast<std::uint32_t>(VK_DESCRIPTOR_TYPE_STORAGE_IMAGE)) {
    return fail(DofCompositeCaptureDetail::kOutputDescriptorTypeMismatch);
  }
  if (candidate.image.resource.layout != VK_IMAGE_LAYOUT_GENERAL) {
    return fail(DofCompositeCaptureDetail::kOutputLayoutMismatch);
  }
  if (candidate.depth.descriptor_type
      != static_cast<std::uint32_t>(
          VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)) {
    return fail(DofCompositeCaptureDetail::kDepthDescriptorTypeMismatch);
  }
  *snapshot = candidate;
  // Freeze the verified game state while the add-on records its private
  // pipelines. If ReShade happens to route those binds through this embedded
  // layer, they must not overwrite the restore snapshot. Native restore thaws
  // tracking after rebinding Detroit's original state.
  GetThreadComputeCommandStates()[command_buffer]
      .dof_composite_descriptor_set_bound = false;
  if (detail != nullptr) *detail = DofCompositeCaptureDetail::kSuccess;
  return true;
}

bool ReleaseDofCompositeImageSnapshot(
    const DofCompositeImageSnapshot& snapshot) {
  if (snapshot.command_buffer == 0u || snapshot.descriptor_set == 0u
      || snapshot.pipeline_layout == 0u || snapshot.compute_pipeline == 0u
      || snapshot.descriptor_set_index != 0u
      || snapshot.dynamic_offset_count != 1u) {
    return false;
  }
  const auto state = FindDeviceSharedFast(
      FromOpaque<VkCommandBuffer>(snapshot.command_buffer));
  if (state == nullptr || state->destroying.load(std::memory_order_acquire)) {
    return false;
  }
  {
    const std::lock_guard lock(state->tracking_mutex);
    const auto command = state->command_buffer_dof_composite_states.find(
        snapshot.command_buffer);
    if (command == state->command_buffer_dof_composite_states.end()
        || !command->second.dynamic_offset_valid
        || ToOpaque(command->second.pipeline) != snapshot.compute_pipeline
        || ToOpaque(command->second.pipeline_layout) != snapshot.pipeline_layout
        || ToOpaque(command->second.descriptor_set) != snapshot.descriptor_set
        || command->second.dynamic_offset != snapshot.dynamic_offset) {
      return false;
    }
    const auto layout = state->pipeline_layouts.find(
        ToOpaque(command->second.pipeline_layout));
    if (layout == state->pipeline_layouts.end()
        || !HasDofCompositePushConstantRange(layout->second)) {
      return false;
    }
  }
  auto& local = GetThreadComputeCommandStates()[snapshot.command_buffer];
  local.pipeline = FromOpaque<VkPipeline>(snapshot.compute_pipeline);
  local.dof_composite_descriptor_set_bound = true;
  return true;
}

bool RestoreDofCompositeComputeState(
    const DofCompositeImageSnapshot& snapshot,
    const void* push_constant_data,
    std::uint32_t push_constant_size) {
  if (snapshot.command_buffer == 0u || snapshot.descriptor_set == 0u
      || snapshot.pipeline_layout == 0u || snapshot.compute_pipeline == 0u
      || snapshot.descriptor_set_index != 0u
      || snapshot.dynamic_offset_count != 1u
      || snapshot.push_constant_stage_flags == 0u
      || snapshot.push_constant_offset != 0u
      || snapshot.push_constant_size != 112u
      || push_constant_data == nullptr
      || push_constant_size != snapshot.push_constant_size) {
    return false;
  }
  const auto command_buffer =
      FromOpaque<VkCommandBuffer>(snapshot.command_buffer);
  const auto state = FindDeviceSharedFast(command_buffer);
  if (state == nullptr || state->destroying.load(std::memory_order_acquire)
      || state->next_cmd_bind_pipeline == nullptr
      || state->next_cmd_bind_descriptor_sets == nullptr
      || state->next_cmd_push_constants == nullptr) {
    return false;
  }

  VkPipeline pipeline = VK_NULL_HANDLE;
  VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
  VkDescriptorSet descriptor_set = VK_NULL_HANDLE;
  std::uint32_t dynamic_offset = 0u;
  {
    const std::lock_guard lock(state->tracking_mutex);
    const auto command = state->command_buffer_dof_composite_states.find(
        snapshot.command_buffer);
    if (command == state->command_buffer_dof_composite_states.end()
        || !command->second.dynamic_offset_valid
        || ToOpaque(command->second.pipeline) != snapshot.compute_pipeline
        || ToOpaque(command->second.pipeline_layout) != snapshot.pipeline_layout
        || ToOpaque(command->second.descriptor_set) != snapshot.descriptor_set
        || command->second.dynamic_offset != snapshot.dynamic_offset) {
      return false;
    }
    const auto layout = state->pipeline_layouts.find(
        ToOpaque(command->second.pipeline_layout));
    if (layout == state->pipeline_layouts.end()
        || !HasDofCompositePushConstantRange(layout->second)) {
      return false;
    }
    const auto& push_constant_range = layout->second.push_constant_ranges[0u];
    if (push_constant_range.stageFlags != snapshot.push_constant_stage_flags
        || push_constant_range.offset != snapshot.push_constant_offset
        || push_constant_range.size != snapshot.push_constant_size) {
      return false;
    }
    pipeline = command->second.pipeline;
    pipeline_layout = command->second.pipeline_layout;
    descriptor_set = command->second.descriptor_set;
    dynamic_offset = command->second.dynamic_offset;
  }

  state->next_cmd_bind_pipeline(
      command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
  state->next_cmd_bind_descriptor_sets(
      command_buffer,
      VK_PIPELINE_BIND_POINT_COMPUTE,
      pipeline_layout,
      snapshot.descriptor_set_index,
      1u,
      &descriptor_set,
      1u,
      &dynamic_offset);
  state->next_cmd_push_constants(
      command_buffer,
      pipeline_layout,
      static_cast<VkShaderStageFlags>(snapshot.push_constant_stage_flags),
      snapshot.push_constant_offset,
      snapshot.push_constant_size,
      push_constant_data);
  auto& local = GetThreadComputeCommandStates()[snapshot.command_buffer];
  local.pipeline = pipeline;
  local.dof_composite_descriptor_set_bound = true;
  {
    const std::lock_guard lock(state->tracking_mutex);
    state->command_buffer_dof_composite_states[snapshot.command_buffer] = {
        .pipeline = pipeline,
        .pipeline_layout = pipeline_layout,
        .descriptor_set = descriptor_set,
        .dynamic_offset = dynamic_offset,
        .dynamic_offset_valid = true,
    };
  }
  return true;
}

