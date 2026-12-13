// The game's temporal (TAA) pass: descriptors, the upscaler point, camera-cut checks.
// Part of vulkan_layer.cpp: included at its original place inside it (rebuild Phase 2, Dec 11 2026: the code
// was moved unchanged, in the same order; not a standalone header).

bool HasRequiredTemporalDescriptors(const DescriptorSetState& descriptor_set) {
  for (const std::uint32_t binding : kTemporalImageBindings) {
    if ((BindingMask(binding) & DETROIT_DLSS_TAA_REQUIRED_IMAGE_MASK) == 0u) {
      continue;
    }
    const auto image = descriptor_set.image_descriptors.find(
        DescriptorSlotKey(binding, 0u));
    if (image == descriptor_set.image_descriptors.end()
        || !IsImageDescriptorType(image->second.descriptor_type)
        || image->second.image_view == VK_NULL_HANDLE) {
      return false;
    }
  }
  const auto constants = descriptor_set.buffer_descriptors.find(
      DescriptorSlotKey(DETROIT_DLSS_TAA_CONSTANT_BINDING_52, 0u));
  return constants != descriptor_set.buffer_descriptors.end()
         && IsDynamicBufferDescriptorType(constants->second.descriptor_type)
         && constants->second.buffer != VK_NULL_HANDLE;
}

std::optional<std::pair<VkDescriptorSet, DescriptorSetState*>>
ResolveExpectedTemporalDescriptorSetLocked(
    DeviceState* state,
    std::uint32_t descriptor_set_index,
    VkDescriptorSet expected_descriptor_set,
    VkPipelineLayout expected_pipeline_layout) {
  if (expected_descriptor_set == VK_NULL_HANDLE) return std::nullopt;
  const auto pipeline_layout =
      state->pipeline_layouts.find(ToOpaque(expected_pipeline_layout));
  if (pipeline_layout == state->pipeline_layouts.end()
      || descriptor_set_index >= pipeline_layout->second.set_layouts.size()) {
    return std::nullopt;
  }
  const auto descriptor_set =
      state->descriptor_sets.find(ToOpaque(expected_descriptor_set));
  if (descriptor_set == state->descriptor_sets.end()
      || descriptor_set->second.layout
             != pipeline_layout->second.set_layouts[descriptor_set_index]
      || !HasRequiredTemporalDescriptors(descriptor_set->second)) {
    return std::nullopt;
  }
  return std::pair{expected_descriptor_set, &descriptor_set->second};
}

std::uint64_t HashTemporalConstants(std::span<const std::uint8_t> bytes) {
  std::uint64_t hash = UINT64_C(14695981039346656037);
  for (const std::uint8_t byte : bytes) {
    hash ^= byte;
    hash *= UINT64_C(1099511628211);
  }
  return hash;
}

bool ReadTemporalConstantsBytesLocked(
    const DeviceState& state,
    const BufferState& buffer,
    VkDeviceSize effective_offset,
    std::array<std::uint8_t, kReflectedTemporalConstantsSize>* bytes) {
  if (bytes == nullptr || buffer.memory == VK_NULL_HANDLE
      || effective_offset > buffer.size
      || kReflectedTemporalConstantsSize > buffer.size - effective_offset) {
    return false;
  }
  const auto memory = state.memories.find(ToOpaque(buffer.memory));
  if (memory == state.memories.end()) return false;
  std::uint64_t absolute_offset = 0u;
  if (!AddWithoutOverflow(
          buffer.memory_offset, effective_offset, &absolute_offset)) {
    return false;
  }
  if (memory->second.mapped_pointer != nullptr) {
    if (absolute_offset < memory->second.mapped_offset) return false;
    const std::uint64_t relative =
        absolute_offset - memory->second.mapped_offset;
    if (relative > memory->second.mapped_size
        || kReflectedTemporalConstantsSize
               > memory->second.mapped_size - relative) {
      return false;
    }
    std::memcpy(
        bytes->data(),
        static_cast<const std::uint8_t*>(memory->second.mapped_pointer)
            + relative,
        bytes->size());
    return true;
  }
  const auto offset = static_cast<std::size_t>(effective_offset);
  if (offset > buffer.shadow_bytes.size()
      || bytes->size() > buffer.shadow_bytes.size() - offset
      || buffer.shadow_valid_bytes.size() != buffer.shadow_bytes.size()
      || !std::all_of(
          buffer.shadow_valid_bytes.begin() + offset,
          buffer.shadow_valid_bytes.begin() + offset + bytes->size(),
          [](std::uint8_t valid) { return valid != 0u; })) {
    return false;
  }
  std::memcpy(bytes->data(), buffer.shadow_bytes.data() + offset, bytes->size());
  return true;
}

std::optional<VkDeviceSize> ResolveChangedTemporalConstantsSlotLocked(
    DeviceState* state,
    DescriptorSetState* descriptor_set,
    const DetroitDlssTemporalDescriptorSnapshot& snapshot) {
  const auto descriptor = descriptor_set->buffer_descriptors.find(
      DescriptorSlotKey(DETROIT_DLSS_TAA_CONSTANT_BINDING_52, 0u));
  if (descriptor == descriptor_set->buffer_descriptors.end()
      || !IsDynamicBufferDescriptorType(descriptor->second.descriptor_type)) {
    return std::nullopt;
  }
  const auto tracked_buffer =
      state->buffers.find(ToOpaque(descriptor->second.buffer));
  if (tracked_buffer == state->buffers.end()) return std::nullopt;
  auto& buffer = tracked_buffer->second;
  const VkDeviceSize alignment =
      std::max<VkDeviceSize>(state->min_uniform_buffer_offset_alignment, 1u);
  if (alignment > std::numeric_limits<VkDeviceSize>::max()
                      - (kReflectedTemporalConstantsSize - 1u)) {
    return std::nullopt;
  }
  const VkDeviceSize stride =
      ((kReflectedTemporalConstantsSize + alignment - 1u) / alignment)
      * alignment;
  if (stride == 0u || descriptor->second.offset > buffer.size) {
    return std::nullopt;
  }

  auto& offsets = buffer.temporal_slot_scratch_offsets;
  auto& hashes = buffer.temporal_slot_scratch_hashes;
  offsets.clear();
  hashes.clear();
  offsets.reserve(buffer.temporal_slot_offsets.size());
  hashes.reserve(buffer.temporal_slot_hashes.size());
  bool topology_changed = !buffer.temporal_slot_hashes_primed;
  std::optional<VkDeviceSize> changed_slot;
  bool ambiguous = false;
  const std::uint32_t render_width = snapshot.images[1u].resource.width;
  const std::uint32_t render_height = snapshot.images[1u].resource.height;
  const std::uint32_t output_width = snapshot.images[9u].resource.width;
  const std::uint32_t output_height = snapshot.images[9u].resource.height;
  for (VkDeviceSize dynamic_offset = 0u;;) {
    std::uint64_t effective_offset = 0u;
    if (!AddWithoutOverflow(
            descriptor->second.offset, dynamic_offset, &effective_offset)
        || effective_offset > buffer.size
        || kReflectedTemporalConstantsSize > buffer.size - effective_offset) {
      break;
    }
    std::array<std::uint8_t, kReflectedTemporalConstantsSize> bytes = {};
    if (!ReadTemporalConstantsBytesLocked(
            *state, buffer, effective_offset, &bytes)) {
      return std::nullopt;
    }
    const std::size_t slot_index = offsets.size();
    const std::uint64_t hash = HashTemporalConstants(bytes);
    offsets.push_back(dynamic_offset);
    hashes.push_back(hash);
    if (!topology_changed) {
      if (slot_index >= buffer.temporal_slot_offsets.size()
          || slot_index >= buffer.temporal_slot_hashes.size()
          || buffer.temporal_slot_offsets[slot_index] != dynamic_offset) {
        topology_changed = true;
      } else if (hash != buffer.temporal_slot_hashes[slot_index]) {
        const auto decoded =
            renodx::games::detroitbecomehuman::taa_contract::DecodeConstants(
                std::as_bytes(std::span(bytes)));
        const bool frame_valid =
            decoded.has_value()
            && renodx::games::detroitbecomehuman::taa_contract::
                   BuildNgxFrameParameters(
                       decoded->raw,
                       render_width,
                       render_height,
                       output_width,
                       output_height)
                       .IsValid();
        if (!frame_valid || changed_slot.has_value()) {
          ambiguous = true;
        } else {
          changed_slot = dynamic_offset;
        }
      }
    }
    if (dynamic_offset > std::numeric_limits<VkDeviceSize>::max() - stride) {
      break;
    }
    dynamic_offset += stride;
  }
  if (offsets.empty()) return std::nullopt;

  topology_changed |= buffer.temporal_slot_offsets.size() != offsets.size()
                      || buffer.temporal_slot_hashes.size() != hashes.size();
  buffer.temporal_slot_offsets.swap(offsets);
  buffer.temporal_slot_hashes.swap(hashes);
  buffer.temporal_slot_hashes_primed = true;
  if (topology_changed) return std::nullopt;
  return !ambiguous ? changed_slot : std::nullopt;
}

DetroitDlssResultCode DETROIT_DLSS_CALL BridgeGetTemporalSnapshot(
    std::uint64_t command_buffer,
    std::uint32_t descriptor_set_index,
    std::uint64_t expected_descriptor_set,
    std::uint64_t expected_pipeline_layout,
    DetroitDlssTemporalDescriptorSnapshot* snapshot) {
  if (snapshot == nullptr || snapshot->struct_size < sizeof(*snapshot)
      || snapshot->abi_version != DETROIT_DLSS_ABI_VERSION || command_buffer == 0u) {
    return DETROIT_DLSS_RESULT_ERROR;
  }

  const auto struct_size = snapshot->struct_size;
  *snapshot = {};
  snapshot->struct_size = struct_size;
  snapshot->abi_version = DETROIT_DLSS_ABI_VERSION;
  snapshot->descriptor_set_index = descriptor_set_index;
  snapshot->image_binding_count = DETROIT_DLSS_TAA_IMAGE_BINDING_COUNT;
  snapshot->command_buffer = command_buffer;
  snapshot->required_image_mask = DETROIT_DLSS_TAA_REQUIRED_IMAGE_MASK;
  snapshot->constants = {
      .struct_size = sizeof(DetroitDlssTemporalConstantsSnapshot),
      .abi_version = DETROIT_DLSS_ABI_VERSION,
      .descriptor_set_index = descriptor_set_index,
      .binding = DETROIT_DLSS_TAA_CONSTANT_BINDING_52,
      .command_buffer = command_buffer,
  };
  snapshot->constants_diagnostics.struct_size =
      sizeof(DetroitDlssTemporalConstantsDiagnostics);

  const auto set_detail = [&](DetroitDlssTemporalSnapshotDetail detail) {
    if (snapshot->detail_code == DETROIT_DLSS_SNAPSHOT_DETAIL_NONE) {
      snapshot->detail_code = detail;
    }
  };
  const auto state =
      FindDeviceSharedFast(FromOpaque<VkCommandBuffer>(command_buffer));
  if (state == nullptr || !state->supported_executable
      || state->destroying.load(std::memory_order_acquire)) {
    set_detail(DETROIT_DLSS_SNAPSHOT_DETAIL_DEVICE_UNAVAILABLE);
    return DETROIT_DLSS_RESULT_FALLBACK;
  }

  auto* local_recording =
      GetThreadComputeCommandStates().Find(command_buffer);
  if (local_recording == nullptr || !local_recording->recording_active) {
    set_detail(DETROIT_DLSS_SNAPSHOT_DETAIL_COMMAND_UNTRACKED);
    return DETROIT_DLSS_RESULT_FALLBACK;
  }

  const std::lock_guard lock(state->tracking_mutex);
  VkDescriptorSet resolved_descriptor_set = VK_NULL_HANDLE;
  DescriptorSetState* resolved_descriptor_state = nullptr;
  bool targeted_update_resolved = false;
  std::optional<VkDeviceSize> targeted_constants_dynamic_offset;
  const auto command = state->command_buffer_descriptors.find(command_buffer);
  if (command != state->command_buffer_descriptors.end()) {
    snapshot->snapshot_flags |= DETROIT_DLSS_SNAPSHOT_COMMAND_TRACKED;
    const auto anchor_bound = command->second.find(CommandDescriptorKey(
        descriptor_set_index, DETROIT_DLSS_TAA_SAMPLED_BINDING_1));
    if (anchor_bound == command->second.end()) {
      set_detail(DETROIT_DLSS_SNAPSHOT_DETAIL_SET_UNBOUND);
      return DETROIT_DLSS_RESULT_FALLBACK;
    }
    snapshot->snapshot_flags |= DETROIT_DLSS_SNAPSHOT_SET_BOUND;
    resolved_descriptor_set = anchor_bound->second.descriptor_set;
    snapshot->pipeline_layout = ToOpaque(anchor_bound->second.pipeline_layout);
    const auto restore = state->command_buffer_restore_states.find(command_buffer);
    if (restore != state->command_buffer_restore_states.end()) {
      snapshot->compute_pipeline = ToOpaque(restore->second.pipeline);
    }
  } else {
    if (expected_descriptor_set == 0u || expected_pipeline_layout == 0u) {
      set_detail(DETROIT_DLSS_SNAPSHOT_DETAIL_COMMAND_UNTRACKED);
      return DETROIT_DLSS_RESULT_FALLBACK;
    }
    const auto targeted = ResolveExpectedTemporalDescriptorSetLocked(
        state.get(),
        descriptor_set_index,
        FromOpaque<VkDescriptorSet>(expected_descriptor_set),
        FromOpaque<VkPipelineLayout>(expected_pipeline_layout));
    if (!targeted.has_value()) {
      set_detail(DETROIT_DLSS_SNAPSHOT_DETAIL_TARGETED_SET_UNAVAILABLE);
      return DETROIT_DLSS_RESULT_FALLBACK;
    }
    resolved_descriptor_set = targeted->first;
    resolved_descriptor_state = targeted->second;
    snapshot->pipeline_layout = expected_pipeline_layout;
    snapshot->snapshot_flags |=
        DETROIT_DLSS_SNAPSHOT_TARGETED_UPDATE_RESOLVED;
    targeted_update_resolved = true;
  }
  snapshot->descriptor_set = ToOpaque(resolved_descriptor_set);

  if (expected_descriptor_set == 0u || snapshot->descriptor_set == expected_descriptor_set) {
    snapshot->snapshot_flags |= DETROIT_DLSS_SNAPSHOT_EXPECTED_SET_MATCH;
  } else {
    set_detail(DETROIT_DLSS_SNAPSHOT_DETAIL_DESCRIPTOR_SET_MISMATCH);
  }
  if (expected_pipeline_layout == 0u
      || snapshot->pipeline_layout == expected_pipeline_layout) {
    snapshot->snapshot_flags |=
        DETROIT_DLSS_SNAPSHOT_EXPECTED_PIPELINE_LAYOUT_MATCH;
  } else {
    set_detail(DETROIT_DLSS_SNAPSHOT_DETAIL_PIPELINE_LAYOUT_MISMATCH);
  }

  const auto descriptor_set = state->descriptor_sets.find(snapshot->descriptor_set);
  if (descriptor_set == state->descriptor_sets.end()) {
    set_detail(DETROIT_DLSS_SNAPSHOT_DETAIL_DESCRIPTOR_SET_UNTRACKED);
    return DETROIT_DLSS_RESULT_FALLBACK;
  }
  resolved_descriptor_state = &descriptor_set->second;
  snapshot->snapshot_flags |= DETROIT_DLSS_SNAPSHOT_DESCRIPTOR_SET_TRACKED;

  const auto pipeline_layout = state->pipeline_layouts.find(snapshot->pipeline_layout);
  if (pipeline_layout != state->pipeline_layouts.end()
      && descriptor_set_index < pipeline_layout->second.set_layouts.size()
      && pipeline_layout->second.set_layouts[descriptor_set_index]
             == descriptor_set->second.layout) {
    snapshot->snapshot_flags |= DETROIT_DLSS_SNAPSHOT_PIPELINE_LAYOUT_TRACKED;
  } else {
    set_detail(DETROIT_DLSS_SNAPSHOT_DETAIL_PIPELINE_LAYOUT_UNTRACKED);
  }

  for (std::size_t index = 0u; index < kTemporalImageBindings.size(); ++index) {
    const std::uint32_t binding = kTemporalImageBindings[index];
    const bool required =
        (BindingMask(binding) & DETROIT_DLSS_TAA_REQUIRED_IMAGE_MASK) != 0u;
    auto& image_snapshot = snapshot->images[index];
    const bool complete = FillImageBindingLocked(
        *state,
         *resolved_descriptor_state,
         resolved_descriptor_set,
        binding,
        &image_snapshot);
    if ((image_snapshot.valid_flags & DETROIT_DLSS_IMAGE_DESCRIPTOR_VALID) != 0u) {
      snapshot->present_image_mask |= BindingMask(binding);
    } else if (required) {
      set_detail(DETROIT_DLSS_SNAPSHOT_DETAIL_IMAGE_DESCRIPTOR_MISSING);
    }
    if (complete) {
      snapshot->complete_image_mask |= BindingMask(binding);
    } else if (required) {
      if ((image_snapshot.valid_flags & DETROIT_DLSS_IMAGE_VIEW_VALID) == 0u
          && (image_snapshot.valid_flags & DETROIT_DLSS_IMAGE_DESCRIPTOR_VALID) != 0u) {
        set_detail(DETROIT_DLSS_SNAPSHOT_DETAIL_IMAGE_VIEW_UNTRACKED);
      } else if ((image_snapshot.valid_flags & DETROIT_DLSS_IMAGE_VALID) == 0u
                 && (image_snapshot.valid_flags & DETROIT_DLSS_IMAGE_VIEW_VALID) != 0u) {
        set_detail(DETROIT_DLSS_SNAPSHOT_DETAIL_IMAGE_UNTRACKED);
      } else {
        set_detail(DETROIT_DLSS_SNAPSHOT_DETAIL_IMAGE_METADATA_INCOMPLETE);
      }
    }
  }
  if ((snapshot->complete_image_mask & snapshot->required_image_mask)
      == snapshot->required_image_mask) {
    snapshot->snapshot_flags |= DETROIT_DLSS_SNAPSHOT_REQUIRED_IMAGES_COMPLETE;
  } else {
    set_detail(DETROIT_DLSS_SNAPSHOT_DETAIL_REQUIRED_IMAGES_INCOMPLETE);
  }

  if (targeted_update_resolved) {
    targeted_constants_dynamic_offset = ResolveChangedTemporalConstantsSlotLocked(
        state.get(), resolved_descriptor_state, *snapshot);
    if (!targeted_constants_dynamic_offset.has_value()) {
      set_detail(DETROIT_DLSS_SNAPSHOT_DETAIL_CONSTANTS_SLOT_AMBIGUOUS);
      return DETROIT_DLSS_RESULT_FALLBACK;
    }
  }

  const auto constants_status = targeted_update_resolved
      ? FillTemporalConstantsForBindingLocked(
            *state,
            command_buffer,
            descriptor_set_index,
            DETROIT_DLSS_TAA_CONSTANT_BINDING_52,
            snapshot->descriptor_set,
            snapshot->pipeline_layout,
            *targeted_constants_dynamic_offset,
            true,
            &snapshot->constants,
            &snapshot->constants_diagnostics)
      : FillTemporalConstantsLocked(
            *state,
            command_buffer,
            descriptor_set_index,
            DETROIT_DLSS_TAA_CONSTANT_BINDING_52,
            &snapshot->constants,
            &snapshot->constants_diagnostics);
  if ((snapshot->constants.valid_flags & DETROIT_DLSS_CONSTANTS_DESCRIPTOR_VALID) != 0u) {
    snapshot->snapshot_flags |= DETROIT_DLSS_SNAPSHOT_CONSTANTS_DESCRIPTOR_VALID;
  }
  if (constants_status == DETROIT_DLSS_RESULT_SUCCESS
      && (snapshot->constants.valid_flags & DETROIT_DLSS_CONSTANTS_PAYLOAD_VALID) != 0u) {
    snapshot->snapshot_flags |= DETROIT_DLSS_SNAPSHOT_CONSTANTS_PAYLOAD_VALID;
  } else {
    set_detail(DETROIT_DLSS_SNAPSHOT_DETAIL_CONSTANTS_UNAVAILABLE);
  }

  const bool command_acquired =
      (snapshot->snapshot_flags
       & DETROIT_DLSS_SNAPSHOT_COMMAND_ACQUISITION_MASK)
          == DETROIT_DLSS_SNAPSHOT_COMMAND_ACQUISITION_MASK
      || (snapshot->snapshot_flags
          & DETROIT_DLSS_SNAPSHOT_TARGETED_UPDATE_RESOLVED)
             != 0u;
  const bool snapshot_complete =
      snapshot->detail_code == DETROIT_DLSS_SNAPSHOT_DETAIL_NONE
      && command_acquired
      && (snapshot->snapshot_flags
          & DETROIT_DLSS_SNAPSHOT_COMMON_MANDATORY_MASK)
             == DETROIT_DLSS_SNAPSHOT_COMMON_MANDATORY_MASK;
  if (!snapshot_complete) return DETROIT_DLSS_RESULT_FALLBACK;
  if (!PublishThreadCommandRecordingLocked(
          state.get(), command_buffer, local_recording)) {
    set_detail(DETROIT_DLSS_SNAPSHOT_DETAIL_COMMAND_UNTRACKED);
    return DETROIT_DLSS_RESULT_FALLBACK;
  }
  return DETROIT_DLSS_RESULT_SUCCESS;
}

DetroitDlssResultCode DETROIT_DLSS_CALL BridgeQueryMode(
    DetroitDlssMode mode,
    std::uint32_t output_width,
    std::uint32_t output_height,
    DetroitDlssModeSettings* settings) {
  if (settings == nullptr || settings->struct_size < sizeof(*settings)
      || settings->abi_version != DETROIT_DLSS_ABI_VERSION || output_width == 0u
      || output_height == 0u) {
    return DETROIT_DLSS_RESULT_ERROR;
  }
  TraceEvaluationMessage(std::format(
      "DLSS event=query_mode_begin mode={} output={}x{}",
      static_cast<std::uint32_t>(mode),
      output_width,
      output_height));

  const auto struct_size = settings->struct_size;
  *settings = {};
  settings->struct_size = struct_size;
  settings->abi_version = DETROIT_DLSS_ABI_VERSION;
  settings->mode = mode;
  settings->output_width = output_width;
  settings->output_height = output_height;
  if (mode != DETROIT_DLSS_MODE_NATIVE
      && mode != DETROIT_DLSS_MODE_DLAA) {
    return DETROIT_DLSS_RESULT_FALLBACK;
  }
  if (mode == DETROIT_DLSS_MODE_NATIVE) {
    settings->render_width = output_width;
    settings->render_height = output_height;
    settings->min_render_width = output_width;
    settings->min_render_height = output_height;
    settings->max_render_width = output_width;
    settings->max_render_height = output_height;
    return DETROIT_DLSS_RESULT_SUCCESS;
  }

  // The exact native TAA computes history UV as current_uv - MotionVectorTex
  // and never applies its b52 jitter coordinates to that lookup. Therefore b4
  // already includes the inter-frame jitter displacement; tell NGX explicitly
  // so it does not apply a second jitter correction to those motion vectors.
  settings->create_flags = DETROIT_DLSS_CREATE_HDR
                           | DETROIT_DLSS_CREATE_MOTION_VECTORS_LOW_RESOLUTION
                           | DETROIT_DLSS_CREATE_DEPTH_INVERTED
                           | DETROIT_DLSS_CREATE_MOTION_VECTORS_JITTERED
                           | DETROIT_DLSS_CREATE_AUTO_EXPOSURE;

  const auto state = GetActiveDevice();
  if (state == nullptr || state->destroying.load(std::memory_order_acquire)) {
    return DETROIT_DLSS_RESULT_FALLBACK;
  }
  const std::lock_guard lock(state->mutex);
  if (state->destroying.load(std::memory_order_acquire)) {
    return DETROIT_DLSS_RESULT_FALLBACK;
  }
  if (!EnsureNgxInitialized(state.get())) return DETROIT_DLSS_RESULT_FALLBACK;

  renodx::utils::dlss::vulkan::ModeSettings queried = {};
  const auto query_result = state->ngx_context->QueryMode(
      {
          .mode = ToNgxQuality(),
          .output_width = output_width,
          .output_height = output_height,
      },
      &queried);
  if (!query_result.Succeeded()
      || queried.optimal_width == 0u || queried.optimal_height == 0u
      || queried.optimal_width != output_width
      || queried.optimal_height != output_height) {
    return DETROIT_DLSS_RESULT_FALLBACK;
  }
  // This Detroit integration is DLAA-only. Query NGX to prove support, but
  // never publish a reduced internal render extent.
  settings->render_width = output_width;
  settings->render_height = output_height;
  settings->max_render_width = output_width;
  settings->max_render_height = output_height;
  settings->min_render_width = output_width;
  settings->min_render_height = output_height;
#ifdef DETROIT_UPSCALER_FSR
  // FSR upscales whatever extent the game's Resolution Scaling renders at.
  settings->min_render_width = std::max(1u, (output_width + 2u) / 3u);
  settings->min_render_height = std::max(1u, (output_height + 2u) / 3u);
#endif
  TraceEvaluationMessage(std::format(
      "DLSS event=query_mode_end status=success mode={} create_flags=0x{:X} render={}x{} output={}x{}",
      static_cast<std::uint32_t>(mode),
      settings->create_flags,
      settings->render_width,
      settings->render_height,
      settings->output_width,
      settings->output_height));
  return DETROIT_DLSS_RESULT_SUCCESS;
}

DetroitDlssResultCode DETROIT_DLSS_CALL BridgeConfigure(
    const DetroitDlssModeSettings* settings) {
  if (settings == nullptr || settings->struct_size < sizeof(*settings)
      || settings->abi_version != DETROIT_DLSS_ABI_VERSION
      || (settings->create_flags & ~DETROIT_DLSS_CREATE_KNOWN_MASK) != 0u
      || settings->output_width == 0u || settings->output_height == 0u
      || settings->render_width == 0u || settings->render_height == 0u) {
    return DETROIT_DLSS_RESULT_ERROR;
  }
  TraceEvaluationMessage(std::format(
      "DLSS event=configure_begin mode={} create_flags=0x{:X} render={}x{} output={}x{}",
      static_cast<std::uint32_t>(settings->mode),
      settings->create_flags,
      settings->render_width,
      settings->render_height,
      settings->output_width,
      settings->output_height));

  const auto state = GetActiveDevice();
  if (state == nullptr || state->destroying.load(std::memory_order_acquire)) {
    return DETROIT_DLSS_RESULT_FALLBACK;
  }
  const std::lock_guard lock(state->mutex);
  if (state->destroying.load(std::memory_order_acquire)
      || state->context_identity != state->identity) {
    return DETROIT_DLSS_RESULT_FALLBACK;
  }
  if (settings->mode != DETROIT_DLSS_MODE_NATIVE
      && settings->mode != DETROIT_DLSS_MODE_DLAA) {
    RetireActiveFeatureLocked(state.get());
    state->configured = false;
    return DETROIT_DLSS_RESULT_FALLBACK;
  }
  const bool fixed_native_extent =
      settings->render_width == settings->output_width
      && settings->render_height == settings->output_height
      && settings->min_render_width == settings->output_width
      && settings->min_render_height == settings->output_height
      && settings->max_render_width == settings->output_width
      && settings->max_render_height == settings->output_height;
#ifdef DETROIT_UPSCALER_FSR
  const bool usable_extent =
      fixed_native_extent
      || (settings->mode != DETROIT_DLSS_MODE_NATIVE
          && settings->min_render_width != 0u && settings->min_render_height != 0u
          && settings->max_render_width == settings->output_width
          && settings->max_render_height == settings->output_height
          && settings->min_render_width <= settings->render_width
          && settings->min_render_height <= settings->render_height
          && settings->render_width <= settings->output_width
          && settings->render_height <= settings->output_height);
#else
  const bool usable_extent = fixed_native_extent;
#endif
  if (!usable_extent) {
    RetireActiveFeatureLocked(state.get());
    state->configured = false;
    return DETROIT_DLSS_RESULT_FALLBACK;
  }
  if (settings->mode != DETROIT_DLSS_MODE_NATIVE
      && !EnsureNgxInitialized(state.get())) {
    return DETROIT_DLSS_RESULT_FALLBACK;
  }

  const bool settings_changed =
      !state->configured
      || std::memcmp(&state->settings, settings, sizeof(*settings)) != 0;
  if (state->configured && settings_changed) {
    RetireActiveFeatureLocked(state.get());
  }
  if (settings->mode == DETROIT_DLSS_MODE_NATIVE) {
    RetireActiveFeatureLocked(state.get());
  }
  if (settings_changed && GetEvaluationTraceConfiguration().first_three) {
    // A process-wide counter can be exhausted while the user is still in a
    // different AA mode. Start a fresh bounded window on the actual non-native
    // configuration transition.
    if (settings->mode != DETROIT_DLSS_MODE_NATIVE) {
      const auto trace_window = state->evaluation_trace_window.Arm();
      try {
        TraceEvaluationMessage(std::format(
            "DLSS trace_window={} event=armed mode={} render={}x{} output={}x{}",
            trace_window,
            static_cast<std::uint32_t>(settings->mode),
            settings->render_width,
            settings->render_height,
            settings->output_width,
            settings->output_height));
      } catch (...) {
        // Diagnostic formatting must not affect a mode transition.
      }
    }
  }
  state->settings = *settings;
  state->configured = true;
  state->configured_identity = state->context_identity;
  TraceEvaluationMessage(std::format(
      "DLSS event=configure_end status=success mode={} settings_changed={} identity={}",
      static_cast<std::uint32_t>(settings->mode),
      settings_changed,
      state->configured_identity));
  return DETROIT_DLSS_RESULT_SUCCESS;
}


bool CaptureComputeRestoreState(
    DeviceState* state,
    const DetroitDlssTemporalFrameInputs& inputs,
    ComputeCommandRestoreState* restore) {
  if (state == nullptr || restore == nullptr || inputs.compute_pipeline == 0u
      || inputs.pipeline_layout == 0u || inputs.descriptor_set == 0u
      || inputs.descriptor_set_index != DETROIT_DLSS_TAA_DESCRIPTOR_SET
      || inputs.constants_dynamic_offset
             > std::numeric_limits<std::uint32_t>::max()) {
    return false;
  }

  renodx::games::detroitbecomehuman::dlss::embedded::
      CommandRecordingMetadata metadata = {};
  if (!renodx::games::detroitbecomehuman::dlss::embedded::
          ClaimCommandRecordingEvaluation(
              inputs.command_buffer,
              inputs.pipeline_layout,
              inputs.descriptor_set,
              &metadata)
      || metadata.constants_dynamic_offset
             != inputs.constants_dynamic_offset) {
    return false;
  }

  restore->pipeline = FromOpaque<VkPipeline>(inputs.compute_pipeline);
  restore->descriptor_layout =
      FromOpaque<VkPipelineLayout>(inputs.pipeline_layout);
  restore->first_set = inputs.descriptor_set_index;
  restore->descriptor_sets.assign(
      1u, FromOpaque<VkDescriptorSet>(inputs.descriptor_set));
  restore->dynamic_offsets.assign(1u, metadata.constants_dynamic_offset);
  restore->recording_generation = metadata.recording_generation;
  restore->one_time_submit =
      (metadata.begin_flags & VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT)
      != 0u;
  return true;
}

bool RestoreComputeCommandState(
    DeviceState* state,
    VkCommandBuffer command_buffer,
    const ComputeCommandRestoreState& restore) {
  const auto bind_pipeline = state->next_cmd_bind_pipeline;
  const auto bind_descriptor_sets = state->next_cmd_bind_descriptor_sets;
  if (bind_pipeline == nullptr || bind_descriptor_sets == nullptr
      || restore.pipeline == VK_NULL_HANDLE || restore.descriptor_layout == VK_NULL_HANDLE
      || restore.descriptor_sets.empty()) {
    return false;
  }
  bind_pipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, restore.pipeline);
  bind_descriptor_sets(
      command_buffer,
      VK_PIPELINE_BIND_POINT_COMPUTE,
      restore.descriptor_layout,
      restore.first_set,
      static_cast<std::uint32_t>(restore.descriptor_sets.size()),
      restore.descriptor_sets.data(),
      static_cast<std::uint32_t>(restore.dynamic_offsets.size()),
      restore.dynamic_offsets.empty() ? nullptr : restore.dynamic_offsets.data());
  return true;
}

bool CanRestoreComputeCommandState(
    const DeviceState* state,
    const ComputeCommandRestoreState& restore) {
  return state != nullptr && state->next_cmd_bind_pipeline != nullptr
         && state->next_cmd_bind_descriptor_sets != nullptr
         && restore.pipeline != VK_NULL_HANDLE
         && restore.descriptor_layout != VK_NULL_HANDLE
         && !restore.descriptor_sets.empty();
}

#ifdef DETROIT_UPSCALER_FSR
// Frame generation's camera (step 4d; defined with the S_PASS capture, before
// ProbePassConstants): whether camera snapshots are kept (AMD FSR or NVIDIA DLSS chosen),
// and the game's camera matrices for the TAA frame being recorded, by its jitter (render
// pixels).
int FrameGenerationChoiceAtStartup();
bool CameraSnapshotsWanted();
// sun_out (optional): the matched snapshot's sun constants (active = false when it has none).
bool FindCameraSnapshot(
    float jitter_x, float jitter_y, std::uint32_t render_width, std::uint32_t render_height,
    fg_streamline::CameraMatrices* out, contact::Sun* sun_out = nullptr);
#endif

// Frame generation (FrameGeneration on): hands one upscaled frame to AMD's frame
// generation. Records AMD's prepare step on the game's command buffer, right after the
// upscaler, with depth and motion vectors in the layouts the upscaler read them in and
// the same jitter and motion-vector conventions as the FSR upscaler. Does nothing unless
// a frame generation swapchain is live.
void RecordFrameGenerationPrepare(
    VkCommandBuffer command_buffer,
    const DetroitDlssTemporalFrameInputs& inputs,
    const renodx::utils::dlss::vulkan::ImageResource& depth,
    const renodx::utils::dlss::vulkan::ImageResource& motion_vectors,
    bool reset,
    const fg_streamline::CameraMatrices* found_camera = nullptr) {
#ifdef DETROIT_UPSCALER_FSR
  if (!fg_swapchain::FrameGenerationReady()) return;
  const auto to_image = [](const renodx::utils::dlss::vulkan::ImageResource& resource) {
    return fg_swapchain::FrameImage{
        .image = resource.state.image,
        .view = resource.state.image_view,
        .format = resource.state.format,
        .layout = resource.state.layout,
        .range = resource.state.range,
        .width = resource.width,
        .height = resource.height,
    };
  };
  const auto convention = fsr::ToFfxConvention(
      inputs.jitter_x,
      inputs.jitter_y,
      inputs.motion_vector_scale_x,
      inputs.motion_vector_scale_y);
  // The game's own vertical field of view when the camera capture is fresh.
  float fov_vertical = convention.camera_fov_vertical;
  const float tan_half_fov = std::fabs(ssgi::g_tan_half_fov_y.load(std::memory_order_relaxed));
  const std::uint64_t camera_tick = ssgi::g_camera_tick_ms.load(std::memory_order_acquire);
  const bool camera_fresh = camera_tick != 0u && ssgi::NowMs() - camera_tick <= ssgi::kCameraMaxAgeMs
                            && std::isfinite(tan_half_fov) && tan_half_fov > 0.01f && tan_half_fov < 100.f;
  if (camera_fresh) fov_vertical = 2.f * std::atan(tan_half_fov);
  // The rest of the projection, for NVIDIA DLSS (0 when not fresh).
  const float tan_half_fov_x = std::fabs(ssgi::g_tan_half_fov_x.load(std::memory_order_relaxed));
  const float depth_c = ssgi::g_depth_c.load(std::memory_order_relaxed);
  const bool projection_fresh = camera_fresh && std::isfinite(tan_half_fov_x) && tan_half_fov_x > 0.01f
                                && tan_half_fov_x < 100.f && std::isfinite(depth_c) && depth_c > 0.f;
  // The game's camera matrices for this frame (step 4d; both frame generation methods).
  // Research builds look it up once per frame before the adapter's passes (BridgeEvaluate) and hand it in here, so the
  // frame chain counts each frame once.
  fg_streamline::CameraMatrices camera_matrices;
  if (found_camera != nullptr) {
    camera_matrices = *found_camera;
  } else if (CameraSnapshotsWanted()) {
    (void)FindCameraSnapshot(
        inputs.jitter_x, inputs.jitter_y, inputs.render_width, inputs.render_height, &camera_matrices);
  }
  fg_swapchain::RecordFrame({
      .command_buffer = command_buffer,
      .depth = to_image(depth),
      .motion_vectors = to_image(motion_vectors),
      .render_width = inputs.render_width,
      .render_height = inputs.render_height,
      .output_width = inputs.output_width,
      .output_height = inputs.output_height,
      .jitter_x = convention.jitter_x,
      .jitter_y = convention.jitter_y,
      .motion_vector_scale_x = convention.motion_vector_scale_x,
      .motion_vector_scale_y = convention.motion_vector_scale_y,
      .camera_near = convention.camera_near,
      .camera_far = convention.camera_far,
      .fov_vertical = fov_vertical,
      .reset = reset,  // the upscaler's reset this frame (BridgeEvaluate)
      .tan_half_fov_x = projection_fresh ? tan_half_fov_x : 0.f,
      .tan_half_fov_y = projection_fresh ? tan_half_fov : 0.f,
      .depth_c = projection_fresh ? depth_c : 0.f,
      .motion_vectors_jittered =
          renodx::games::detroitbecomehuman::dlss::g_dlss_mv_jittered.load(std::memory_order_relaxed),
      .camera = camera_matrices,
  });
#else
  (void)command_buffer;
  (void)inputs;
  (void)depth;
  (void)motion_vectors;
  (void)reset;
#endif
}

// Camera-cut check (log only; nothing rendered changes). Cuts are noted by the SSSR pass's camera
// chain (sssr_state.hpp: more than 2 m or about 40 degrees in one frame, from the game's own
// view -> previous view transform) and by the game's SSR temporal filter dropping its history.
// Here, at every DLSS / FSR evaluation: once a cut is 0.3 s old, log whether the upscaler got a
// history reset from the game within 0.3 s of it (since Dec 12 2026 the game's own reset is the only one: "Reset
// History at Camera Cuts" was removed). A cut without one shows ghosts of the previous shot for a few frames. Needs
// the SSSR reflections or the reflection denoiser on.
void CheckCameraCutReset(bool game_reset) {
  if constexpr (!renodx::games::detroitbecomehuman::kTestLogs) return;  // log only: test build only (Dec 3 2026)
  namespace sssr = renodx::games::detroitbecomehuman::dlss::sssr;
  constexpr std::uint64_t kWindowMs = 300u;
  constexpr std::uint32_t kMaxLogs = 60u;
  static std::uint64_t last_game_reset_ms = 0u;
  static std::uint64_t checked_cut_ms = 0u;
  static std::uint32_t cuts = 0u;
  static std::uint32_t missed = 0u;
  static std::uint32_t logged = 0u;
  static std::mutex mutex;
  const std::lock_guard lock(mutex);
  const std::uint64_t now = sssr::SteadyNowMs();
  if (game_reset) last_game_reset_ms = now;
  const std::uint64_t cut = sssr::g_cut_seen_ms.load(std::memory_order_acquire);
  if (cut == 0u || cut == checked_cut_ms || now < cut + kWindowMs) return;
  checked_cut_ms = cut;
  const auto near_cut = [cut](std::uint64_t reset_ms) {
    return reset_ms != 0u && reset_ms + kWindowMs >= cut && reset_ms <= cut + kWindowMs;
  };
  const bool by_game = near_cut(last_game_reset_ms);
  ++cuts;
  if (!by_game) ++missed;
  if (logged >= kMaxLogs) return;
  ++logged;
  const double move_m = sssr::g_cut_move_cm.load(std::memory_order_relaxed) / 100.0;
  const double turn_deg = sssr::g_cut_turn_deg10.load(std::memory_order_relaxed) / 10.0;
  const std::string seen =
      sssr::g_cut_source.load(std::memory_order_relaxed) == 1u
          ? std::string("seen by the game (it dropped its reflection history)")
          : std::format("moved {:.2f} m, turned {:.1f} degrees", move_m, turn_deg);
  reshade::log::message(
      by_game ? reshade::log::level::info : reshade::log::level::warning,
      std::format("Detroit cut check: camera cut ({}): {}; {} of {} cuts so far "
                  "had no reset from the game; GI history dropped at {} reset(s), reflection history at {}.{}",
                  seen,
                  by_game ? "the game reset the upscaler's history with it" : "NO upscaler history reset within 0.3 s",
                  missed,
                  cuts,
                  renodx::games::detroitbecomehuman::dlss::ssgi::g_history_resets.load(std::memory_order_relaxed),
                  sssr::g_game_reflection_resets.load(std::memory_order_relaxed),
                  logged == kMaxLogs ? " (last cut check line this session)" : "")
          .c_str());
}

#if defined(DETROIT_UPSCALER_FSR) && defined(DETROIT_TEST_TOOLS)
// "stillkeep=1" (test builds, Dec 4 2026 night; sssr_state.hpp g_keep_still_reset; Off by default). the author: "false
// camera cuts while just walking", the angle unchanged. The cut pictures (cut_pictures.hpp) showed the game resetting
// the upscaler's history with the camera still (cut-20, aquarium hallway) and the frame after it smeared. Here, at a
// reset (reset is true), this frame's own camera (matched by its jitter) is compared with the last evaluated frame's:
// under the RT jump limits (0.5 m, 20 degrees) and with the same lens (projection within 5%), the reset is dropped, so
// the upscaler, GI and frame generation keep their history. Every evaluation stores its camera. Self-check: a kept
// reset that the RT camera check then confirms as a jump (within 150 ms) is counted and logged as a wrong keep.
[[nodiscard]] bool KeepHistoryAtStillReset(bool reset, const fg_streamline::CameraMatrices& camera) {
  namespace sssr = renodx::games::detroitbecomehuman::dlss::sssr;
  constexpr double kJumpMetres = 0.5;
  constexpr double kJumpDegrees = 20.0;
  constexpr std::uint64_t kSelfCheckMs = 150u;
  constexpr std::uint32_t kMaxLogs = 60u;
  static std::mutex mutex;
  static bool have_last = false;
  static std::array<float, 16> last_inv_view{};
  static std::array<float, 16> last_projection{};
  static std::uint64_t kept_ms = 0u;
  static std::uint64_t jump_at_keep = 0u;
  static std::uint32_t kept = 0u;
  static std::uint32_t wrong = 0u;
  static std::uint32_t logged = 0u;
  const std::lock_guard lock(mutex);
  const std::uint64_t now = sssr::SteadyNowMs();
  if (kept_ms != 0u) {
    const std::uint64_t jump = sssr::g_jump_confirmed_ms.load(std::memory_order_acquire);
    if (jump != jump_at_keep && jump >= kept_ms) {
      ++wrong;
      const std::uint64_t delay_ms = jump - kept_ms;
      kept_ms = 0u;
      reshade::log::message(reshade::log::level::warning,
                            std::format("Detroit cut check: a kept upscaler history was WRONG: the RT camera check "
                                        "confirmed a camera jump {} ms after it ({} of {} kept resets so far).",
                                        delay_ms, wrong, kept)
                                .c_str());
    } else if (now > kept_ms + kSelfCheckMs) {
      kept_ms = 0u;
    }
  }
  bool keep = false;
  double moved = 0.0;
  double turned = 0.0;
  const std::array<float, 16>& inv_view = camera.inv_view;
  const std::array<float, 16>& projection = camera.projection;
  if (reset && camera.valid && have_last && sssr::g_keep_still_reset.load(std::memory_order_relaxed)) {
    const double dx = static_cast<double>(inv_view[12]) - last_inv_view[12];
    const double dy = static_cast<double>(inv_view[13]) - last_inv_view[13];
    const double dz = static_cast<double>(inv_view[14]) - last_inv_view[14];
    moved = std::sqrt(dx * dx + dy * dy + dz * dz);
    // trace(R_last^T R_now): the dot products of the three axis columns.
    double trace = 0.0;
    for (int column = 0; column < 3; ++column) {
      for (int row = 0; row < 3; ++row) {
        trace += static_cast<double>(inv_view[column * 4 + row]) * last_inv_view[column * 4 + row];
      }
    }
    turned = std::acos(std::clamp((trace - 1.0) * 0.5, -1.0, 1.0)) * 57.29577951308232;
    const auto same = [](float now_value, float last_value) {
      return std::abs(static_cast<double>(now_value) - last_value) <= 0.05 * std::abs(static_cast<double>(last_value));
    };
    keep = std::isfinite(moved) && std::isfinite(turned) && moved < kJumpMetres && turned < kJumpDegrees
           && same(projection[0], last_projection[0]) && same(projection[5], last_projection[5]);
  }
  if (camera.valid) {
    last_inv_view = inv_view;
    last_projection = projection;
    have_last = true;
  }
  if (!keep) return false;
  ++kept;
  kept_ms = now;
  jump_at_keep = sssr::g_jump_confirmed_ms.load(std::memory_order_acquire);
  if (logged < kMaxLogs) {
    ++logged;
    reshade::log::message(reshade::log::level::info,
                          std::format("Detroit cut check: the game reset the upscaler's history, but this frame's "
                                      "camera moved {:.1f} cm and turned {:.2f} deg: history kept (stillkeep=1; {} "
                                      "kept so far, {} of them wrong).{}",
                                      moved * 100.0, turned, kept, wrong,
                                      logged == kMaxLogs ? " (last such line this session)" : "")
                              .c_str());
  }
  return true;
}
#endif

#ifdef DETROIT_UPSCALER_FSR
// The camera cut check (Dec 5 2026; since Dec 12 2026 a measurement only). Every DLSS / FSR evaluation compares this
// frame's own camera (matched by its jitter) with the last evaluated frame's and publishes, for the reflection
// denoisers (ssr_capture.hpp), when the last evaluation ran and when the game last reset its TAA (sssr_state.hpp
// g_frame_camera_ms / g_frame_game_reset_ms). Nothing is decided here any more: DLSS / FSR, GI, contact shadows and
// frame generation reset exactly when the game resets its TAA (root cause B, notes\Features\Camera cuts.md: in 228
// session logs every game TAA reset during play was a real camera jump; the old 0.5 m / 20 degree check only ever
// dropped resets at level loads or under the capture tool's frozen camera). Test builds log each reset with the camera
// motion, so the final test can confirm that, and jumps with no reset from the game.
void CameraCutCheck(bool game_reset, bool scene_loaded, const fg_streamline::CameraMatrices& camera) {
  namespace sssr_state = renodx::games::detroitbecomehuman::dlss::sssr;
  constexpr double kJumpMetres = 0.5;    // for the log's words only
  constexpr double kJumpDegrees = 20.0;  // for the log's words only
  constexpr std::uint32_t kMaxLogs = 80u;
  static std::mutex mutex;
  static bool have_last = false;
  static std::array<float, 16> last_inv_view{};
  static std::array<float, 16> last_projection{};
  static std::uint32_t jumped = 0u;   // game resets at a camera jump
  static std::uint32_t still = 0u;    // game resets with the camera still
  static std::uint32_t unknown = 0u;  // game resets with the camera unknown
  static std::uint32_t logged = 0u;
  const std::lock_guard lock(mutex);
  const std::uint64_t now_ms = sssr_state::SteadyNowMs();
  bool measured = false;
  bool is_still = false;
  double moved = 0.0;
  double turned = 0.0;
  if (camera.valid && have_last) {
    const double dx = static_cast<double>(camera.inv_view[12]) - last_inv_view[12];
    const double dy = static_cast<double>(camera.inv_view[13]) - last_inv_view[13];
    const double dz = static_cast<double>(camera.inv_view[14]) - last_inv_view[14];
    moved = std::sqrt(dx * dx + dy * dy + dz * dz);
    // trace(R_last^T R_now): the dot products of the three axis columns.
    double trace = 0.0;
    for (int column = 0; column < 3; ++column) {
      for (int row = 0; row < 3; ++row) {
        trace += static_cast<double>(camera.inv_view[column * 4 + row]) * last_inv_view[column * 4 + row];
      }
    }
    turned = std::acos(std::clamp((trace - 1.0) * 0.5, -1.0, 1.0)) * 57.29577951308232;
    const auto same = [](float now_value, float last_value) {
      return std::abs(static_cast<double>(now_value) - last_value) <= 0.05 * std::abs(static_cast<double>(last_value));
    };
    measured = std::isfinite(moved) && std::isfinite(turned);
    is_still = measured && moved < kJumpMetres && turned < kJumpDegrees
               && same(camera.projection[0], last_projection[0]) && same(camera.projection[5], last_projection[5]);
  }
  sssr_state::g_frame_camera_ms.store(now_ms, std::memory_order_release);
  if (game_reset || scene_loaded) sssr_state::g_frame_game_reset_ms.store(now_ms, std::memory_order_release);
  if (camera.valid) {
    last_inv_view = camera.inv_view;
    last_projection = camera.projection;
    have_last = true;
  } else {
    have_last = false;
  }
  if constexpr (renodx::games::detroitbecomehuman::kTestLogs) {
    const char* verdict = nullptr;
    if (game_reset && !scene_loaded) {
      if (!measured) {
        ++unknown;
        verdict = "camera unknown";
      } else if (is_still) {
        ++still;
        verdict = "NO camera jump (reset anyway: the game's call)";
      } else {
        ++jumped;
        verdict = "a camera jump";
      }
    } else if (measured && !is_still && !scene_loaded) {
      // A jump the game did not reset for (at most 20 lines; a very fast turn at a low frame rate can pass the limits).
      static std::uint32_t unasked = 0u;
      ++unasked;
      if (unasked <= 20u) {
        reshade::log::message(reshade::log::level::info,
                              std::format("Detroit camera cut check: the camera jumped (moved {:.1f} cm, turned {:.2f} "
                                          "deg) without a reset from the game: nothing reset ({} so far).{}",
                                          moved * 100.0, turned, unasked,
                                          unasked == 20u ? " (last such line this session)" : "")
                                  .c_str());
      }
    }
    if (verdict != nullptr && logged < kMaxLogs) {
      ++logged;
      reshade::log::message(
          reshade::log::level::info,
          std::format("Detroit camera cut check: the game reset its TAA; camera {}: {}; followed (so far: {} at a jump, "
                      "{} still, {} unknown){}",
                      measured ? std::format("moved {:.1f} cm, turned {:.2f} deg", moved * 100.0, turned)
                               : std::string("unknown"),
                      verdict, jumped, still, unknown, logged == kMaxLogs ? " (last such line this session)" : "")
              .c_str());
    }
  }
}
#endif

DetroitDlssResultCode DETROIT_DLSS_CALL BridgeEvaluate(
    const DetroitDlssTemporalFrameInputs* inputs,
    DetroitDlssEvaluateResult* result) {
  if (result == nullptr || result->struct_size < sizeof(*result)
      || result->abi_version != DETROIT_DLSS_ABI_VERSION) {
    return DETROIT_DLSS_RESULT_ERROR;
  }
  if (inputs == nullptr || inputs->struct_size < sizeof(*inputs)
      || inputs->abi_version != DETROIT_DLSS_ABI_VERSION) {
    SetEvaluationResult(result, DETROIT_DLSS_RESULT_ERROR, BridgeDetail::kInvalidAbi, 0u);
    return DETROIT_DLSS_RESULT_ERROR;
  }
  const std::uint64_t frame_id = inputs->frame_id;

  if ((inputs->verification_flags & DETROIT_DLSS_VERIFY_MANDATORY_MASK)
      != DETROIT_DLSS_VERIFY_MANDATORY_MASK) {
    SetEvaluationResult(
        result,
        DETROIT_DLSS_RESULT_FALLBACK,
        BridgeDetail::kTemporalContractUnverified,
        frame_id);
    return DETROIT_DLSS_RESULT_FALLBACK;
  }

  const auto command_buffer = FromOpaque<VkCommandBuffer>(inputs->command_buffer);
  const auto state = inputs->command_buffer == 0u
                         ? nullptr
                         : FindDeviceSharedFast(command_buffer);
  if (state == nullptr) {
    SetEvaluationResult(
        result, DETROIT_DLSS_RESULT_FALLBACK, BridgeDetail::kNoActiveDevice, frame_id);
    return DETROIT_DLSS_RESULT_FALLBACK;
  }
  if (!IsActiveDevice(state)) {
    SetEvaluationResult(
        result,
        DETROIT_DLSS_RESULT_FALLBACK,
        BridgeDetail::kDeviceIdentityMismatch,
        frame_id);
    return DETROIT_DLSS_RESULT_FALLBACK;
  }

  std::array<VkCommandBuffer, kMaximumAdapterScratchBundles>
      completed_one_time_command_buffers = {};
  const auto completed_one_time_count =
      state->adapter_runtime.PollCompletedOneTimeCommandBuffers(
          completed_one_time_command_buffers);

  const std::lock_guard lock(state->mutex);
  EvaluationTraceRecord trace_record = {
      .frame = frame_id,
      .mode = state->settings.mode,
      .command_buffer = inputs->command_buffer,
      .consumer_image = inputs->output.image,
      .consumer_view = inputs->output.image_view,
  };
  if (GetEvaluationTraceConfiguration().first_three) {
    const auto attempt = state->evaluation_trace_window.Begin();
    if (attempt.has_value()) {
      trace_record.trace_window = attempt->window;
      trace_record.attempt = attempt->attempt;
      TraceEvaluationInputs(trace_record, *inputs);
    }
  }
  if (state->destroying.load(std::memory_order_acquire)
      || state->context_identity != state->identity) {
    TraceEvaluationTerminal(
        trace_record,
        renodx::games::detroitbecomehuman::dlss::EvaluationTerminal::
            kDeviceIdentityMismatch);
    SetEvaluationResult(
        result,
        DETROIT_DLSS_RESULT_FALLBACK,
        BridgeDetail::kDeviceIdentityMismatch,
        frame_id);
    return DETROIT_DLSS_RESULT_FALLBACK;
  }
  for (std::size_t index = 0u; index < completed_one_time_count; ++index) {
    const auto completed = ToOpaque(completed_one_time_command_buffers[index]);
    if (state->ngx_context != nullptr) {
      state->ngx_context->DiscardRecording(completed);
    }
    UnmarkFeatureRecordingCandidateLocked(state.get(), completed);
  }
  if (completed_one_time_count != 0u) {
    UpdateFeatureTrackingStateLocked(state.get());
  }
  if (!state->configured) {
    TraceEvaluationTerminal(
        trace_record,
        renodx::games::detroitbecomehuman::dlss::EvaluationTerminal::
            kNotConfigured);
    SetEvaluationResult(
        result, DETROIT_DLSS_RESULT_FALLBACK, BridgeDetail::kNotConfigured, frame_id);
    return DETROIT_DLSS_RESULT_FALLBACK;
  }
  if (state->configured_identity != state->identity) {
    TraceEvaluationTerminal(
        trace_record,
        renodx::games::detroitbecomehuman::dlss::EvaluationTerminal::
            kDeviceIdentityMismatch);
    SetEvaluationResult(
        result,
        DETROIT_DLSS_RESULT_FALLBACK,
        BridgeDetail::kDeviceIdentityMismatch,
        frame_id);
    return DETROIT_DLSS_RESULT_FALLBACK;
  }
  if (state->settings.mode != DETROIT_DLSS_MODE_DLAA) {
    TraceEvaluationTerminal(
        trace_record,
        renodx::games::detroitbecomehuman::dlss::EvaluationTerminal::
            kNativeMode);
    SetEvaluationResult(
        result, DETROIT_DLSS_RESULT_FALLBACK, BridgeDetail::kNativeMode, frame_id);
    return DETROIT_DLSS_RESULT_FALLBACK;
  }
  if (!state->adapter_available) {
    TraceEvaluationTerminal(
        trace_record,
        renodx::games::detroitbecomehuman::dlss::EvaluationTerminal::
            kAdapterUnavailable);
    SetEvaluationResult(
        result,
        DETROIT_DLSS_RESULT_FALLBACK,
        BridgeDetail::kAdapterUnavailable,
        frame_id);
    return DETROIT_DLSS_RESULT_FALLBACK;
  }

  const bool auto_exposure =
      (state->settings.create_flags & DETROIT_DLSS_CREATE_AUTO_EXPOSURE) != 0u;
  const bool valid_frame =
      inputs->shader_crc == DETROIT_DLSS_TEMPORAL_AA_SHADER_CRC
      && inputs->descriptor_set_index == DETROIT_DLSS_TAA_DESCRIPTOR_SET
      && inputs->command_buffer != 0u && inputs->descriptor_set != 0u
      && inputs->pipeline_layout != 0u && inputs->compute_pipeline != 0u
      && inputs->constants_buffer != 0u
      && inputs->constants_size != 0u
      && (inputs->flags & DETROIT_DLSS_FRAME_TEMPORAL_INPUTS_READY) != 0u
      && inputs->render_width == state->settings.render_width
      && inputs->render_height == state->settings.render_height
      && inputs->output_width == state->settings.output_width
      && inputs->output_height == state->settings.output_height
      && IsValidResource(inputs->current_color, inputs->render_width, inputs->render_height)
      && IsValidResource(inputs->depth, inputs->render_width, inputs->render_height)
      && IsValidResource(inputs->motion_vectors, inputs->render_width, inputs->render_height)
      && IsValidResource(inputs->output, inputs->output_width, inputs->output_height)
      && (auto_exposure
              ? (inputs->flags & DETROIT_DLSS_FRAME_ALLOW_AUTO_EXPOSURE) != 0u
              : IsValidResource(inputs->exposure, 1u, 1u))
      && std::isfinite(inputs->jitter_x) && std::isfinite(inputs->jitter_y)
      && std::isfinite(inputs->motion_vector_scale_x)
      && std::isfinite(inputs->motion_vector_scale_y) && std::isfinite(inputs->pre_exposure)
      && inputs->pre_exposure > 0.f;
  if (!valid_frame) {
    if (trace_record.attempt != 0u) {
      std::uint64_t failed = 0u;
      const auto mark = [&failed](std::uint32_t bit, bool condition) {
        if (!condition) failed |= UINT64_C(1) << bit;
      };
      mark(0u, inputs->shader_crc == DETROIT_DLSS_TEMPORAL_AA_SHADER_CRC);
      mark(1u, inputs->descriptor_set_index == DETROIT_DLSS_TAA_DESCRIPTOR_SET);
      mark(2u, inputs->command_buffer != 0u);
      mark(3u, inputs->descriptor_set != 0u);
      mark(4u, inputs->pipeline_layout != 0u);
      mark(5u, inputs->compute_pipeline != 0u);
      mark(6u, inputs->constants_buffer != 0u && inputs->constants_size != 0u);
      mark(
          7u,
          (inputs->flags & DETROIT_DLSS_FRAME_TEMPORAL_INPUTS_READY) != 0u);
      mark(
          8u,
          inputs->render_width == state->settings.render_width
              && inputs->render_height == state->settings.render_height);
      mark(
          9u,
          inputs->output_width == state->settings.output_width
              && inputs->output_height == state->settings.output_height);
      mark(
          10u,
          IsValidResource(
              inputs->current_color,
              inputs->render_width,
              inputs->render_height));
      mark(
          11u,
          IsValidResource(
              inputs->depth, inputs->render_width, inputs->render_height));
      mark(
          12u,
          IsValidResource(
              inputs->motion_vectors,
              inputs->render_width,
              inputs->render_height));
      mark(
          13u,
          IsValidResource(
              inputs->output, inputs->output_width, inputs->output_height));
      mark(
          14u,
          auto_exposure
              ? (inputs->flags & DETROIT_DLSS_FRAME_ALLOW_AUTO_EXPOSURE) != 0u
              : IsValidResource(inputs->exposure, 1u, 1u));
      mark(15u, std::isfinite(inputs->jitter_x));
      mark(16u, std::isfinite(inputs->jitter_y));
      mark(17u, std::isfinite(inputs->motion_vector_scale_x));
      mark(18u, std::isfinite(inputs->motion_vector_scale_y));
      mark(
          19u,
          std::isfinite(inputs->pre_exposure) && inputs->pre_exposure > 0.f);
      TraceEvaluationMessage(
          std::format(
              "DLSS trace_window={} attempt={} event=invalid_frame failed_mask=0x{:X} labels=shader,set,command,descriptor,layout,pipeline,constants,ready,render_extent,output_extent,color,depth,mv,output,exposure,jitter_x,jitter_y,mv_scale_x,mv_scale_y,pre_exposure",
              trace_record.trace_window,
              trace_record.attempt,
              failed),
          reshade::log::level::warning);
    }
    TraceEvaluationTerminal(
        trace_record,
        renodx::games::detroitbecomehuman::dlss::EvaluationTerminal::
            kInvalidFrame);
    SetEvaluationResult(
        result, DETROIT_DLSS_RESULT_FALLBACK, BridgeDetail::kInvalidFrame, frame_id);
    return DETROIT_DLSS_RESULT_FALLBACK;
  }

  auto& restore_state = state->evaluation_restore_state;
  TraceEvaluationPhase(trace_record, "capture_restore_state");
  if (!CaptureComputeRestoreState(state.get(), *inputs, &restore_state)
      || !CanRestoreComputeCommandState(state.get(), restore_state)) {
    TraceEvaluationTerminal(
        trace_record,
        renodx::games::detroitbecomehuman::dlss::EvaluationTerminal::
            kCommandStateUnrestorable);
    SetEvaluationResult(
        result,
        DETROIT_DLSS_RESULT_FALLBACK,
        BridgeDetail::kCommandStateUnrestorable,
        frame_id);
    return DETROIT_DLSS_RESULT_FALLBACK;
  }
  trace_record.recording_generation = restore_state.recording_generation;
  TraceEvaluationPhase(trace_record, "capture_restore_state", "end");

  TraceEvaluationPhase(trace_record, "native_output_state");
  const auto native_output_state =
      CaptureNativeOutputTrackedState(inputs->output);
  if (!native_output_state.has_value()) {
    TraceEvaluationTerminal(
        trace_record,
        renodx::games::detroitbecomehuman::dlss::EvaluationTerminal::
            kResourceRejected);
    SetEvaluationResult(
        result,
        DETROIT_DLSS_RESULT_FALLBACK,
        BridgeDetail::kInvalidFrame,
        frame_id);
    return DETROIT_DLSS_RESULT_FALLBACK;
  }
  TraceEvaluationPhase(trace_record, "native_output_state", "end");

  const bool initializes_ngx = state->ngx_context == nullptr;
  TraceEvaluationPhase(trace_record, "ensure_ngx_initialized");
  if (!EnsureNgxInitialized(state.get())) {
    trace_record.ngx_call = TraceNgxCall::kInitialize;
    trace_record.ngx_called = initializes_ngx;
    trace_record.ngx_result = state->last_ngx_initialization.ngx_result;
    trace_record.vk_result = state->last_ngx_initialization.vk_result;
    TraceEvaluationTerminal(
        trace_record,
        renodx::games::detroitbecomehuman::dlss::EvaluationTerminal::
            kNgxInitializationFailed);
    SetEvaluationResult(
        result,
        DETROIT_DLSS_RESULT_FALLBACK,
        BridgeDetail::kNgxInitializationFailed,
        frame_id);
    return DETROIT_DLSS_RESULT_FALLBACK;
  }
  TraceEvaluationPhase(trace_record, "ensure_ngx_initialized", "end");

  const std::uint32_t create_flags = ToNgxCreateFlags(state->settings.create_flags);
  TraceEvaluationPhase(trace_record, "configure_feature");
  const auto configure_result = state->ngx_context->ConfigureFeature({
      .mode = ToNgxQuality(),
      .render_width = state->settings.render_width,
      .render_height = state->settings.render_height,
      .output_width = state->settings.output_width,
      .output_height = state->settings.output_height,
      .create_flags = create_flags,
  });
  TraceEvaluationPhase(trace_record, "configure_feature", "end");
  UpdateFeatureTrackingStateLocked(state.get());
  trace_record.feature_generation = configure_result.feature_generation;
  trace_record.ngx_result = configure_result.ngx_result;
  trace_record.vk_result = configure_result.vk_result;
  const auto configure_stage = configure_result.stage;
  const bool create_called =
      configure_result.feature_created
      || configure_stage
             == renodx::utils::dlss::vulkan::OperationStage::kCreateFeature
      || configure_stage
             == renodx::utils::dlss::vulkan::OperationStage::kEndCommandBuffer
      || configure_stage
             == renodx::utils::dlss::vulkan::OperationStage::kCreateFence
      || configure_stage
             == renodx::utils::dlss::vulkan::OperationStage::kSubmitFeature
      || configure_stage
             == renodx::utils::dlss::vulkan::OperationStage::kWaitFeature;
  if (create_called) {
    trace_record.ngx_call = TraceNgxCall::kCreate;
    trace_record.ngx_called = true;
  }
  if (!configure_result.Succeeded()) {
    TraceNgxFailureOnce(
        state.get(),
        1u,
        "feature creation",
        configure_result.ngx_result);
    TraceEvaluationTerminal(
        trace_record,
        renodx::games::detroitbecomehuman::dlss::EvaluationTerminal::
            kFeatureCreationFailed);
    SetEvaluationResult(
        result,
        DETROIT_DLSS_RESULT_FALLBACK,
        BridgeDetail::kFeatureCreationFailed,
        frame_id);
    return DETROIT_DLSS_RESULT_FALLBACK;
  }
  // NVIDIA's Vulkan create call records GPU work. The reusable core records
  // it on a private primary command buffer, submits it with a private fence,
  // and waits for that fence. This first Detroit frame still replays native
  // TAA; NGX Evaluate starts on the next frame with reset forced by the core.
  if (configure_result.feature_created) {
    TraceEvaluationTerminal(
        trace_record,
        renodx::games::detroitbecomehuman::dlss::EvaluationTerminal::
            kFeatureCreationPending);
    SetEvaluationResult(
        result,
        DETROIT_DLSS_RESULT_FALLBACK,
        BridgeDetail::kFeatureCreationPending,
        frame_id);
    return DETROIT_DLSS_RESULT_FALLBACK;
  }

  state->ngx_context->BeginRecording(
      inputs->command_buffer, restore_state.one_time_submit);

  using renodx::games::detroitbecomehuman::dlss::AdapterPreparedFrame;
  using renodx::games::detroitbecomehuman::dlss::AdapterPrepareInfo;
  // The reset DLSS / FSR get this frame (also given to GI through the prepare info and to frame
  // generation): exactly the game's own (its TAA reset, a camera cut or a scene load; Dec 12 2026, root cause B).
  const bool game_reset =
      inputs->reset != 0u
      || (inputs->flags & (DETROIT_DLSS_FRAME_CAMERA_CUT | DETROIT_DLSS_FRAME_SCENE_LOADED)) != 0u;
  bool upscaler_reset = game_reset;
  AdapterPreparedFrame prepared_frame = {};
#ifdef DETROIT_UPSCALER_FSR
  // The frame's own camera (Dec 2 2026 code review): the snapshot matched by this frame's jitter, looked up before the
  // adapter records SSGI and the contact / RT shadow passes, which read it on this thread (contact::t_frame_camera)
  // instead of the last "main camera" capture, which is sometimes another view of the same size. Frame generation
  // gets the same lookup below.
  fg_streamline::CameraMatrices frame_camera_matrices;
  const bool frame_camera_looked_up = CameraSnapshotsWanted();
  contact::t_frame_camera = {};
  if (frame_camera_looked_up) {
    (void)FindCameraSnapshot(inputs->jitter_x, inputs->jitter_y, inputs->render_width, inputs->render_height,
                             &frame_camera_matrices, &contact::t_frame_camera.sun);
    if (frame_camera_matrices.valid) {
      auto& frame_camera = contact::t_frame_camera;
      std::copy(frame_camera_matrices.view.begin(), frame_camera_matrices.view.end(), frame_camera.view);
      std::copy(frame_camera_matrices.inv_view.begin(), frame_camera_matrices.inv_view.end(), frame_camera.inv_view);
      std::copy(frame_camera_matrices.projection.begin(), frame_camera_matrices.projection.end(),
                frame_camera.projection);
      frame_camera.valid = true;
#ifdef DETROIT_TEST_TOOLS
      // Aim test 3 (Dec 6 2026, test build only): this frame's render camera for addon.cpp's "Get screen position" log.
      renodx::games::detroitbecomehuman::dlss::aim_probe::Publish(
          frame_camera_matrices.projection, frame_camera_matrices.view, static_cast<float>(inputs->jitter_x),
          static_cast<float>(inputs->jitter_y), static_cast<std::uint32_t>(inputs->render_width),
          static_cast<std::uint32_t>(inputs->render_height));
#endif
    }
    // The camera cut check (CameraCutCheck): a measurement for the log and the reflection denoisers' reset; it no
    // longer changes the reset (Dec 12 2026).
    const bool scene_loaded = (inputs->flags & DETROIT_DLSS_FRAME_SCENE_LOADED) != 0u;
    CameraCutCheck(game_reset && !scene_loaded, scene_loaded, frame_camera_matrices);
  }
#ifdef DETROIT_TEST_TOOLS
  // Frame context step 1 (Dec 11 2026, rebuild Phase 2; notes\Reference\Frame context.md): this frame's snapshot is
  // committed and compared with the old shared values (the projection atomics: D1 / D9; the published sun: D3).
  // Compare only: nothing reads the snapshot yet.
  if (frame_camera_looked_up) {
    namespace frame_context = renodx::games::detroitbecomehuman::dlss::frame_context;
    frame_context::g_compare.frames.fetch_add(1u, std::memory_order_relaxed);
    if (frame_camera_matrices.valid) {
      frame_context::FrameSnapshot snapshot;
      snapshot.camera_valid = true;
      std::copy(frame_camera_matrices.view.begin(), frame_camera_matrices.view.end(), snapshot.view.begin());
      std::copy(frame_camera_matrices.inv_view.begin(), frame_camera_matrices.inv_view.end(), snapshot.inv_view.begin());
      std::copy(frame_camera_matrices.projection.begin(), frame_camera_matrices.projection.end(),
                snapshot.projection.begin());
      const auto& p = snapshot.projection;
      snapshot.tan_half_fov_x = p[0] != 0.f ? 1.f / p[0] : 0.f;
      snapshot.tan_half_fov_y = p[5] != 0.f ? 1.f / p[5] : 0.f;
      snapshot.near_plane = p[14];
      snapshot.depth_c = p[10];
      const auto& frame_sun = contact::t_frame_camera.sun;
      snapshot.sun_active = frame_sun.active;
      for (int i = 0; i < 3; ++i) snapshot.sun_direction[i] = frame_sun.direction[i];
      for (int i = 0; i < 16; ++i) snapshot.sun_cascade0[i] = frame_sun.cascade_matrices[0][i];
      (void)frame_context::Commit(snapshot);
      frame_context::g_compare.committed.fetch_add(1u, std::memory_order_relaxed);
      (void)frame_context::CompareProjection(snapshot, ssgi::g_tan_half_fov_x.load(std::memory_order_relaxed),
                                             ssgi::g_tan_half_fov_y.load(std::memory_order_relaxed),
                                             ssgi::g_near.load(std::memory_order_relaxed),
                                             ssgi::g_depth_c.load(std::memory_order_relaxed));
      {
        bool published_active = false;
        float published_direction[3] = {};
        float published_cascade0[16] = {};
        {
          const std::lock_guard sun_lock(contact::g_sun_mutex);
          published_active = contact::g_sun.active;
          for (int i = 0; i < 3; ++i) published_direction[i] = contact::g_sun.direction[i];
          for (int i = 0; i < 16; ++i) published_cascade0[i] = contact::g_sun.cascade_matrices[0][i];
        }
        frame_context::CompareSun(snapshot, published_active, published_direction, published_cascade0);
      }
    }
    if (const std::string text = frame_context::CompareText(ssgi::NowMs()); !text.empty()) {
      reshade::log::message(reshade::log::level::info, ("Detroit frame context: " + text).c_str());
    }
  }
#endif
#ifdef DETROIT_TEST_TOOLS
  // "stillkeep=1" (test builds, Off by default): a reset without a camera jump is dropped (never at a scene load).
  if (KeepHistoryAtStillReset(
          upscaler_reset && (inputs->flags & DETROIT_DLSS_FRAME_SCENE_LOADED) == 0u, frame_camera_matrices)) {
    upscaler_reset = false;
  }
#endif
#endif
  // Wet Surface Mask (item 5): only a mask the GI composite writes during this Prepare reaches this frame's evaluate.
  ssgi::t_wet_mask = {};
  // Shadows Before Glass (a no-op while it is off): the upscaler's place in the frame, for its trace and counters.
  glass_copy::NoteUpscaler(command_buffer, inputs->current_color.image);
  TraceEvaluationPhase(trace_record, "adapter_prepare");
  const auto prepare_result = state->adapter_runtime.Prepare(
      AdapterPrepareInfo{
          .command_buffer = command_buffer,
          .current_color = inputs->current_color,
          .depth = inputs->depth,
          .motion_vectors = inputs->motion_vectors,
          .output_color_pass = inputs->output,
          .output_color_pass_state = *native_output_state,
          .render_width = inputs->render_width,
          .render_height = inputs->render_height,
          .output_width = inputs->output_width,
          .output_height = inputs->output_height,
          .dlaa_sharpening = inputs->dlaa_sharpening,
          .dlaa_sharpening_normalization =
              inputs->dlaa_sharpening_normalization,
          .one_time_submit = restore_state.one_time_submit,
          .history_reset = upscaler_reset,
      },
      &prepared_frame);
#ifdef DETROIT_UPSCALER_FSR
  contact::t_frame_camera = {};  // only for this frame's Prepare
#endif
  TraceEvaluationPhase(trace_record, "adapter_prepare", "end");
  trace_record.prepare_called = true;
  trace_record.prepare = prepare_result;
  if (!prepare_result.Succeeded()) {
    TraceAdapterFailureOnce(state.get(), true, prepare_result);
    // The complete restore contract was validated before Prepare. Both Vulkan
    // bind commands are void, so recording this restoration cannot fail after
    // the adapter has changed command state.
    TraceEvaluationPhase(trace_record, "restore_compute_state");
    (void)RestoreComputeCommandState(state.get(), command_buffer, restore_state);
    TraceEvaluationPhase(trace_record, "restore_compute_state", "end");
    TraceEvaluationTerminal(
        trace_record,
        renodx::games::detroitbecomehuman::dlss::EvaluationTerminal::
            kPrepareFailed);
    SetEvaluationResult(
        result,
        DETROIT_DLSS_RESULT_FALLBACK,
        MakeAdapterBridgeDetail(true, prepare_result.detail),
        frame_id);
    return DETROIT_DLSS_RESULT_FALLBACK;
  }

  auto color = MakeCoreImageResource(
      prepared_frame.color,
      VK_IMAGE_ASPECT_COLOR_BIT,
      false,
      VK_IMAGE_USAGE_SAMPLED_BIT,
      VK_ACCESS_SHADER_READ_BIT);
  color.state = prepared_frame.color_state;
  auto depth = MakeCoreImageResource(
      prepared_frame.depth,
      VK_IMAGE_ASPECT_DEPTH_BIT,
      false,
      VK_IMAGE_USAGE_SAMPLED_BIT,
      VK_ACCESS_SHADER_READ_BIT);
  auto motion_vectors = MakeCoreImageResource(
      prepared_frame.motion_vectors,
      VK_IMAGE_ASPECT_COLOR_BIT,
      false,
      VK_IMAGE_USAGE_SAMPLED_BIT,
      VK_ACCESS_SHADER_READ_BIT);
  auto output = MakeCoreImageResource(
      prepared_frame.output,
      VK_IMAGE_ASPECT_COLOR_BIT,
      true,
      VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
      VK_ACCESS_SHADER_WRITE_BIT);
  output.state = prepared_frame.output_state;
  auto exposure = MakeCoreImageResource(
      inputs->exposure,
      VK_IMAGE_ASPECT_COLOR_BIT,
      false,
      VK_IMAGE_USAGE_SAMPLED_BIT,
      VK_ACCESS_SHADER_READ_BIT);

  CheckCameraCutReset(game_reset && upscaler_reset);
  {
    // The game's jitter pattern (Dec 3 2026, log only; the author's FSR Ultra Performance shimmer): the jitter of 160 frames
    // in a row, once per session, and how many distinct positions they hold. AMD (FSR 3.1 docs, "Camera jitter") and
    // NVIDIA (DLSS guide 3.7.1.1) both ask for 8 x scale^2 positions: 72 at Ultra Performance (Jitter Pattern setting).
    static std::mutex jitter_mutex;
    static std::vector<std::pair<float, float>> jitter_seen;
    static bool jitter_logged = false;
    const std::lock_guard jitter_lock(jitter_mutex);
    if (!jitter_logged) {
      jitter_seen.emplace_back(inputs->jitter_x, inputs->jitter_y);
      if (jitter_seen.size() >= 160u) {
        jitter_logged = true;
        std::vector<std::pair<float, float>> distinct;
        std::string list;
        for (const auto& item : jitter_seen) {
          if (std::find(distinct.begin(), distinct.end(), item) == distinct.end()) distinct.push_back(item);
          list += std::format("({:.4f},{:.4f}) ", item.first, item.second);
        }
        std::size_t period = 0u;  // the shortest repeat that explains all 160
        for (std::size_t p = 1u; p <= 128u && period == 0u; ++p) {
          bool repeats = true;
          for (std::size_t i = p; i < jitter_seen.size() && repeats; ++i) repeats = jitter_seen[i] == jitter_seen[i - p];
          if (repeats) period = p;
        }
        reshade::log::message(
            reshade::log::level::info,
            std::format("Detroit jitter pattern: {} distinct positions in 160 frames, repeats every {} frames "
                        "(0 = no repeat within 128); render {}x{}: {}",
                        distinct.size(), period, inputs->render_width, inputs->render_height, list)
                .c_str());
      }
    }
  }
#ifdef DETROIT_UPSCALER_FSR
  // The FSR upscaler's camera (Dec 3 2026, review-2026-12-02 "Worth doing" 4): this frame's own field of view, near and
  // far, from the snapshot matched above, for the FSR dispatch inside the evaluate below (same thread; fsr_backend.cpp
  // EvaluateFeature). Without a match FSR takes the last main-camera capture, then the old fixed 60 degrees. Cleared
  // right after the evaluate, like the wet mask. NVIDIA DLSS sessions never read it.
  fsr::t_upscaler_camera = {};
  if (frame_camera_matrices.valid) {
    const auto& projection = frame_camera_matrices.projection;  // _mNoJitterProjection[0], column-major
    if (std::isfinite(projection[5]) && projection[5] > 0.f) {
      (void)fsr::UpscalerCameraFromProjection(
          1.f / projection[5], projection[14], projection[10], &fsr::t_upscaler_camera);
    }
  }
#endif
  TraceEvaluationPhase(trace_record, "ngx_evaluate");
  const auto evaluate_result = state->ngx_context->Evaluate({
      .recording_key = ToOpaque(command_buffer),
      .command_buffer = command_buffer,
      .color = &color,
      .depth = &depth,
      .motion_vectors = &motion_vectors,
      .output = &output,
      .exposure = auto_exposure ? nullptr : &exposure,
      .jitter_x = inputs->jitter_x,
      .jitter_y = inputs->jitter_y,
      .motion_vector_scale_x = inputs->motion_vector_scale_x,
      .motion_vector_scale_y = inputs->motion_vector_scale_y,
      .pre_exposure = inputs->pre_exposure,
      .exposure_scale = 1.f,
      .render_width = inputs->render_width,
      .render_height = inputs->render_height,
      .one_time_submit = restore_state.one_time_submit,
      .reset = upscaler_reset,
  });
  ssgi::t_wet_mask = {};  // (item 5: used by this evaluate only)
#ifdef DETROIT_UPSCALER_FSR
  fsr::t_upscaler_camera = {};  // (Dec 3 2026: used by this evaluate only)
#endif
  TraceEvaluationPhase(trace_record, "ngx_evaluate", "end");
  MarkFeatureRecordingCandidateLocked(
      state.get(), command_buffer);
  UpdateFeatureTrackingStateLocked(state.get());
  trace_record.ngx_call = TraceNgxCall::kEvaluate;
  trace_record.ngx_called = true;
  trace_record.ngx_result = evaluate_result.ngx_result;
  trace_record.vk_result = evaluate_result.vk_result;
  trace_record.feature_generation = evaluate_result.feature_generation;
  const bool ngx_succeeded = evaluate_result.Succeeded()
                              && evaluate_result.output_valid;
  TraceEvaluationPhase(trace_record, "adapter_commit");
  const auto commit_result =
      state->adapter_runtime.CommitAfterNgx(prepared_frame, ngx_succeeded);
  TraceEvaluationPhase(trace_record, "adapter_commit", "end");
  trace_record.commit_called = true;
  trace_record.commit = commit_result;
  // Frame generation (FrameGeneration on only): AMD's prepare step for this frame. It
  // binds AMD's compute pipeline; the restore below rebinds the game's.
  if (ngx_succeeded && commit_result.Succeeded()) {
#ifdef DETROIT_UPSCALER_FSR
    RecordFrameGenerationPrepare(command_buffer, *inputs, depth, motion_vectors, upscaler_reset,
                                 frame_camera_looked_up ? &frame_camera_matrices : nullptr);
#else
    RecordFrameGenerationPrepare(command_buffer, *inputs, depth, motion_vectors, upscaler_reset);
#endif
  }
  // Commit may write b16, so no fallible decision is allowed after this point.
  // The restore contract was proved before any adapter/NGX commands were
  // recorded and these Vulkan bind calls have no failure return.
  TraceEvaluationPhase(trace_record, "restore_compute_state");
  (void)RestoreComputeCommandState(state.get(), command_buffer, restore_state);
  TraceEvaluationPhase(trace_record, "restore_compute_state", "end");
  if (!evaluate_result.Succeeded()) {
    TraceNgxFailureOnce(
        state.get(), 2u, "evaluation", evaluate_result.ngx_result);
    TraceEvaluationTerminal(
        trace_record,
        renodx::games::detroitbecomehuman::dlss::EvaluationTerminal::
            kEvaluateFailed);
    SetEvaluationResult(
        result, DETROIT_DLSS_RESULT_FALLBACK, BridgeDetail::kEvaluationFailed, frame_id);
    return DETROIT_DLSS_RESULT_FALLBACK;
  }
  if (!commit_result.Succeeded()) {
    TraceAdapterFailureOnce(state.get(), false, commit_result);
    TraceEvaluationTerminal(
        trace_record,
        renodx::games::detroitbecomehuman::dlss::EvaluationTerminal::
            kCommitFailed);
    SetEvaluationResult(
        result,
        DETROIT_DLSS_RESULT_FALLBACK,
        MakeAdapterBridgeDetail(false, commit_result.detail),
        frame_id);
    return DETROIT_DLSS_RESULT_FALLBACK;
  }

  TraceEvaluationTerminal(
      trace_record,
      renodx::games::detroitbecomehuman::dlss::EvaluationTerminal::kSuccess);
  SetEvaluationResult(
      result,
      DETROIT_DLSS_RESULT_SUCCESS,
      BridgeDetail::kNone,
      frame_id,
      DETROIT_DLSS_EVALUATE_OUTPUT_VALID
          | (auto_exposure ? DETROIT_DLSS_EVALUATE_USED_AUTO_EXPOSURE : 0u));
  return DETROIT_DLSS_RESULT_SUCCESS;
}

