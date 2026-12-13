// temporal_capture.hpp part: AfterNativeTemporalDispatch. Included at its original place in temporal_capture.hpp (rebuild
// Phase 5, Dec 13 2026: moved unchanged, in the same order; not a standalone header).
inline void AfterNativeTemporalDispatch(
    renodx::utils::command_action::CommandContext<
        renodx::utils::command_action::DispatchArguments>& context,
    const void*) {
  if (context.cmd_list == nullptr) return;
  const bool auxiliary_replacement_used =
      auxiliary_temporal_replacement_requested;
  const auto replacement_generation =
      auxiliary_temporal_replacement_generation;
  auxiliary_temporal_replacement_requested = false;
  auxiliary_temporal_replacement_generation = 0u;
  const auto temporal_pipeline = native_temporal_pipeline;
  const auto temporal_pipeline_layout = native_temporal_pipeline_layout;
  native_temporal_pipeline = {0u};
  native_temporal_pipeline_layout = {0u};
  const auto dispatch_serial = NextTemporalDispatchSerial();
  ObserveTemporalCommandList(
      context.cmd_list->get_native(), dispatch_serial);
  if (temporal_mode_state::CanUseNativePostDispatchFastPath(
          mode_state.GetMode(), auxiliary_replacement_used)) {
    return;
  }
  std::scoped_lock transition_lock(mode_transition_mutex);
  const auto mode_snapshot = mode_state.GetSnapshot();
  NativeTemporalFallbackGuard native_fallback(
      context,
      temporal_pipeline,
      auxiliary_replacement_used,
      mode_snapshot);
  // A later temporal dispatch in the same presented frame supersedes an
  // earlier result. Re-arm CAS until this dispatch independently succeeds.
  (void)mode_state.Record(
      context.cmd_list->get_native(), mode_snapshot, false);
  if (auxiliary_replacement_used
      && replacement_generation != mode_snapshot.generation) {
    runtime_status.store(
        mode_snapshot.mode == DETROIT_DLSS_MODE_NATIVE
            ? RuntimeStatus::kNative
            : RuntimeStatus::kWaitingForDispatch,
        std::memory_order_relaxed);
    return;
  }
  if (mode_snapshot.mode == DETROIT_DLSS_MODE_NATIVE) {
    runtime_status.store(RuntimeStatus::kNative, std::memory_order_relaxed);
    return;
  }
  const auto native_command_list = context.cmd_list->get_native();
  // Resolve the rotating b52 constants slot only for a command list already
  // proven to feed the later scene composite. An auxiliary TAA callback must
  // not consume the one changed ring-buffer slot before the main-view callback.
  if (!IsMainTemporalCommandList(native_command_list)
      && !LearnMainTemporalCommandListByOutput(context.cmd_list, native_command_list, temporal_pipeline_layout)) {
    if (runtime_status.load(std::memory_order_relaxed)
        != RuntimeStatus::kDlssActive) {
      runtime_status.store(
          RuntimeStatus::kWaitingForDispatch,
          std::memory_order_relaxed);
    }
    return;
  }
  auto* device = context.cmd_list->get_device();
  if (device == nullptr || device->get_api() != reshade::api::device_api::vulkan) {
    return;
  }

  dlss::embedded::CommandRecordingMetadata recording = {};
  const bool recording_metadata_available =
      dlss::embedded::GetCommandRecordingMetadata(
          native_command_list, &recording);
  const reshade::api::pipeline_layout pipeline_layout = {
      recording.pipeline_layout};
  const reshade::api::descriptor_table descriptor_set = {
      recording.descriptor_set};
  ResolvedBindings bindings = {};
  std::uint64_t descriptor_epoch = 0u;
  const bool has_pipeline_layout = pipeline_layout.handle != 0u;
  const bool has_descriptor_set = descriptor_set.handle != 0u;
  const bool pipeline_layout_matches =
      temporal_pipeline_layout.handle == 0u
      || temporal_pipeline_layout == pipeline_layout;
  const bool sparse_bindings_complete =
      recording_metadata_available && has_pipeline_layout && has_descriptor_set
      && pipeline_layout_matches
      && ResolveSparseBindings(
          device, descriptor_set, &bindings, &descriptor_epoch);
  bool snapshot_complete = sparse_bindings_complete;
  std::array<CapturedImage, kSampledBindings.size()> sampled = {};
  std::array<CapturedImage, kStorageBindings.size()> storage = {};
  DetroitDlssTemporalConstantsSnapshot constants_snapshot = {};
  TemporalConstantsCaptureDiagnostics constants_diagnostics = {};
  bool constants_captured = false;
  if (snapshot_complete) {
    sampled[1u] = CaptureImage(
        device, bindings.sampled[1u], kVkImageLayoutShaderReadOnly);
    sampled[3u] = CaptureImage(
        device, bindings.sampled[3u], kVkImageLayoutShaderReadOnly);
    sampled[4u] = CaptureImage(
        device, bindings.sampled[4u], kVkImageLayoutShaderReadOnly);
    sampled[5u] = CaptureImage(
        device, bindings.sampled[5u], kVkImageLayoutShaderReadOnly);
    sampled[7u] = CaptureImage(
        device, bindings.sampled[7u], kVkImageLayoutShaderReadOnly);
    storage[0u] = CaptureImage(
        device, bindings.storage[0u], kVkImageLayoutGeneral);
    // b5 exposure and b7 native history are optional with NGX auto-exposure.
    // A missing b7 requests a DLSS history reset below; it must not block the
    // first valid evaluation after scene/resource recreation.
    const bool required_images_complete =
        sampled[1u].valid && sampled[3u].valid && sampled[4u].valid
        && storage[0u].valid;
    constants_captured =
        required_images_complete
        && CaptureTemporalConstants(
            device,
            bindings.constants,
            recording,
            &constants_snapshot,
            &constants_diagnostics);
    snapshot_complete = required_images_complete && constants_captured;
    if (storage[0u].valid) RememberMainTemporalOutput(storage[0u].image);
  }

  const auto slot_mask =
      (bindings.sampled[1u].found ? 1u << 0u : 0u)
      | (bindings.sampled[3u].found ? 1u << 1u : 0u)
      | (bindings.sampled[4u].found ? 1u << 2u : 0u)
      | (bindings.sampled[5u].found ? 1u << 3u : 0u)
      | (bindings.sampled[7u].found ? 1u << 4u : 0u)
      | (bindings.storage[0u].found ? 1u << 5u : 0u)
      | (bindings.constants.found ? 1u << 6u : 0u);
  const auto image_mask =
      (sampled[1u].valid ? 1u << 0u : 0u)
      | (sampled[3u].valid ? 1u << 1u : 0u)
      | (sampled[4u].valid ? 1u << 2u : 0u)
      | (sampled[5u].valid ? 1u << 3u : 0u)
      | (sampled[7u].valid ? 1u << 4u : 0u)
      | (storage[0u].valid ? 1u << 5u : 0u);
  const auto snapshot_diagnostic_key = MakeTelemetryKey(
      has_pipeline_layout,
      has_descriptor_set,
      pipeline_layout_matches,
      sparse_bindings_complete,
      recording_metadata_available,
      slot_mask,
      image_mask,
      constants_captured);
  if (last_logged_snapshot_diagnostic_key.exchange(
          snapshot_diagnostic_key,
          std::memory_order_relaxed)
      != snapshot_diagnostic_key) {
    const auto log_index =
        snapshot_diagnostic_log_count.fetch_add(1u, std::memory_order_relaxed);
    if (log_index < kMaximumSnapshotDiagnosticLogs) {
      Log(
          snapshot_complete ? reshade::log::level::info
                            : reshade::log::level::warning,
          std::format(
              "TAA snapshot state {}: layout={}, set0={}, layout_match={}, sparse={}, recording={}, slots=0x{:02X} [b1,b3,b4,b5,b7,b16,b52], images=0x{:02X} [b1,b3,b4,b5,b7,b16], b52_payload={}, epoch={}, command=0x{:X}, layout_handle=0x{:X}, set0_handle=0x{:X}, recording_gen={}, dynamic_offset={}; complete={}.",
              log_index + 1u,
              has_pipeline_layout,
              has_descriptor_set,
              pipeline_layout_matches,
              sparse_bindings_complete,
              recording_metadata_available,
              slot_mask,
              image_mask,
              constants_captured,
              descriptor_epoch,
              native_command_list,
              pipeline_layout.handle,
              descriptor_set.handle,
              recording.recording_generation,
              recording.constants_dynamic_offset,
              snapshot_complete));
      Log(
          constants_captured ? reshade::log::level::info
                             : reshade::log::level::warning,
          std::format(
              "TAA b52 capture {}: detail={}, slot={}, descriptor_type={}, buffer=0x{:X}, resource_type={}, resource_size={}, heap=0x{:X}, usage=0x{:X}, descriptor_offset={}, dynamic_offset={}, effective_offset={}, descriptor_range={}, persistent_detail={}, memory=0x{:X}, binding_offset={}, mapped_offset={}, mapped_size={}, absolute_offset={}, relative_offset={}, tracked_buffers={}, tracked_memories={}, remap_attempted={}, remap_succeeded={}, remap_pointer={}; payload={}.",
              log_index + 1u,
              constants_diagnostics.detail,
              constants_diagnostics.slot_found,
              constants_diagnostics.descriptor_type,
              constants_diagnostics.buffer,
              constants_diagnostics.resource_type,
              constants_diagnostics.resource_size,
              constants_diagnostics.heap,
              constants_diagnostics.usage,
              constants_diagnostics.descriptor_offset,
              constants_diagnostics.dynamic_offset,
              constants_diagnostics.effective_offset,
              constants_diagnostics.descriptor_range,
              dlss::embedded::MappedBufferReadDetailName(
                  constants_diagnostics.persistent_read.detail),
              constants_diagnostics.persistent_read.memory,
              constants_diagnostics.persistent_read.binding_offset,
              constants_diagnostics.persistent_read.mapped_offset,
              constants_diagnostics.persistent_read.mapped_size,
              constants_diagnostics.persistent_read.absolute_offset,
              constants_diagnostics.persistent_read.relative_offset,
              constants_diagnostics.persistent_read.tracked_buffer_count,
              constants_diagnostics.persistent_read.tracked_memory_count,
              constants_diagnostics.remap_attempted,
              constants_diagnostics.remap_succeeded,
              constants_diagnostics.remap_pointer_valid,
              constants_captured));
    }
  }
  if (!snapshot_complete) {
    runtime_status.store(
        RuntimeStatus::kDescriptorContractIncomplete,
        std::memory_order_relaxed);
    return;
  }
  const auto constants_size = constants_snapshot.descriptor_range;
  const auto constants_descriptor_type = constants_snapshot.descriptor_type;

  ContractShape shape = {
      .pipeline_layout = pipeline_layout.handle,
      .constants_size = constants_size,
      .constants_descriptor_type = constants_descriptor_type,
  };
  for (std::size_t index = 0u; index < sampled.size(); ++index) {
    shape.sampled[index] = GetShape(sampled[index]);
  }
  for (std::size_t index = 0u; index < storage.size(); ++index) {
    shape.storage[index] = GetShape(storage[index]);
  }

  {
    std::scoped_lock lock(contract_mutex);
    if (!has_logged_contract || shape != last_contract_shape) {
      LogContract(
          context.arguments,
          pipeline_layout.handle,
          descriptor_set.handle,
          sampled,
          storage,
          &constants_snapshot,
          nullptr,
          constants_descriptor_type);
      last_contract_shape = shape;
      has_logged_contract = true;
    }
  }

  const auto mode = mode_snapshot.mode;
  std::optional<taa_contract::DecodedConstants> decoded_constants;
  if ((constants_snapshot.valid_flags & DETROIT_DLSS_CONSTANTS_PAYLOAD_VALID) != 0u
      && constants_snapshot.bytes_written >= taa_contract::kConstantsSize) {
    const auto bytes = std::as_bytes(std::span(constants_snapshot.constants))
                           .first(taa_contract::kConstantsSize);
    decoded_constants = taa_contract::DecodeConstants(bytes);
  }

  const bool exact_resource_formats =
      sampled[1u].format == kVkFormatRgb9e5
      && sampled[3u].format == kVkFormatD32FloatS8Uint
      && sampled[4u].format == kVkFormatRg16Float
      && storage[0u].format == kVkFormatR32Uint;
  const bool exact_descriptor_layouts =
      sampled[1u].layout == kVkImageLayoutShaderReadOnly
      && sampled[3u].layout == kVkImageLayoutShaderReadOnly
      && sampled[4u].layout == kVkImageLayoutShaderReadOnly
      && storage[0u].layout == kVkImageLayoutGeneral;
  const bool exact_resource_extents =
      sampled[1u].width != 0u && sampled[1u].height != 0u
      && sampled[3u].width == sampled[1u].width
      && sampled[3u].height == sampled[1u].height
      && sampled[4u].width == sampled[1u].width
      && sampled[4u].height == sampled[1u].height
      && storage[0u].width != 0u && storage[0u].height != 0u;

  taa_contract::NgxFrameParameters frame_parameters = {};
  if (decoded_constants.has_value()) {
    frame_parameters = taa_contract::BuildNgxFrameParameters(
        decoded_constants->raw,
        sampled[1u].width,
        sampled[1u].height,
        storage[0u].width,
        storage[0u].height);
  }

  DetroitDlssVerificationFlags verification_flags = 0u;
  if (exact_resource_formats
      && supported_build::kTemporalInputsEmpiricallyVerified) {
    // The exact shader consumes the MV for previous-UV lookup, including
    // camera motion, before the later scene/HDR and UI passes execute.
    verification_flags |= kStaticTemporalSemantics;
  }
  if (exact_descriptor_layouts) {
    verification_flags |= DETROIT_DLSS_VERIFY_DESCRIPTOR_SET_AND_LAYOUTS;
  }
  if (decoded_constants.has_value() && frame_parameters.constants_valid) {
    verification_flags |= DETROIT_DLSS_VERIFY_CONSTANTS_DECODED;
  }
  if (frame_parameters.jitter_valid) {
    verification_flags |= DETROIT_DLSS_VERIFY_JITTER_DECODED;
  }
  if (exact_resource_formats) {
    // Detroit stores exposure in channel G, whereas NGX samples channel R.
    // NGX auto exposure is explicit, so b5 is diagnostic rather than a
    // required input and may have incomplete native descriptor metadata.
    verification_flags |= DETROIT_DLSS_VERIFY_EXPOSURE;
  }
  if (exact_resource_extents && frame_parameters.dimensions_valid
      && frame_parameters.viewport_valid && frame_parameters.scale_valid) {
    verification_flags |= DETROIT_DLSS_VERIFY_DIMENSIONS;
  }
  if (frame_parameters.history_valid) {
    verification_flags |= DETROIT_DLSS_VERIFY_HISTORY;
  }

  const bool native_history_resources_available = sampled[7u].valid;
  DetroitDlssTemporalFrameInputs inputs = {
      .struct_size = sizeof(DetroitDlssTemporalFrameInputs),
      .abi_version = DETROIT_DLSS_ABI_VERSION,
      .shader_crc = supported_build::kTemporalAaShaderCrc,
      .descriptor_set_index = DETROIT_DLSS_TAA_DESCRIPTOR_SET,
      .command_buffer = context.cmd_list->get_native(),
      .descriptor_set = descriptor_set.handle,
      .pipeline_layout = pipeline_layout.handle,
      .compute_pipeline = temporal_pipeline.handle,
      .constants_buffer = constants_snapshot.buffer,
      .constants_offset = constants_snapshot.effective_offset,
      .constants_size = constants_snapshot.descriptor_range,
      .constants_dynamic_offset = constants_snapshot.dynamic_offset,
      .current_color = ToResource(sampled[1u]),
      .depth = ToResource(sampled[3u]),
      .motion_vectors = ToResource(sampled[4u]),
      .exposure = ToResource(sampled[5u]),
      .output = ToResource(storage[0u]),
      .render_width = sampled[1u].width,
      .render_height = sampled[1u].height,
      .output_width = storage[0u].width,
      .output_height = storage[0u].height,
      .jitter_x = frame_parameters.jitter_x,
      .jitter_y = frame_parameters.jitter_y,
      .motion_vector_scale_x = frame_parameters.motion_vector_scale.x,
      .motion_vector_scale_y = frame_parameters.motion_vector_scale.y,
      .pre_exposure = frame_parameters.pre_exposure,
      // NGX owns an independent temporal history. Native b7 is optional and
      // may be absent on every frame, so only decoded frame state may reset it.
      .reset = frame_parameters.reset,
      .frame_id = frame_counter.fetch_add(1u, std::memory_order_relaxed) + 1u,
      .flags = DETROIT_DLSS_FRAME_TEMPORAL_INPUTS_READY
               | DETROIT_DLSS_FRAME_ALLOW_AUTO_EXPOSURE
               | (auxiliary_replacement_used
                      ? 0u
                      : DETROIT_DLSS_FRAME_NATIVE_TAA_COMPLETED),
      .verification_flags = verification_flags,
      .dlaa_sharpening = mode == DETROIT_DLSS_MODE_DLAA
                             ? dlaa_sharpening.load(std::memory_order_acquire)
                             : 0.f,
      .dlaa_sharpening_normalization =
          dlaa_sharpening_normalization.load(std::memory_order_acquire),
  };

  const auto bridge_diagnostic_attempt =
      bridge_diagnostic_attempt_count.fetch_add(1u, std::memory_order_relaxed)
      + 1u;
  const bool trace_bridge_attempt =
      bridge_diagnostic_attempt <= kMaximumBridgeDiagnosticAttempts;
  if (trace_bridge_attempt) {
    Log(
        reshade::log::level::info,
        std::format(
            "DLSS client trace attempt={} event=input frame={} mode={} mode_generation={} auxiliary={} shader=0x{:08X} flags=0x{:X} verification=0x{:X} verification_missing=0x{:X} command=0x{:X} recording_generation={} begin_flags=0x{:X} pipeline=0x{:X} layout=0x{:X} set0=0x{:X} dispatch={}x{}x{} render={}x{} output={}x{} reset={} jitter=({}, {}) mv_scale=({}, {}) pre_exposure={} sharpening={} normalization={}.",
            bridge_diagnostic_attempt,
            inputs.frame_id,
            mode,
            mode_snapshot.generation,
            auxiliary_replacement_used,
            inputs.shader_crc,
            inputs.flags,
            inputs.verification_flags,
            DETROIT_DLSS_VERIFY_MANDATORY_MASK
                & ~inputs.verification_flags,
            inputs.command_buffer,
            recording.recording_generation,
            recording.begin_flags,
            inputs.compute_pipeline,
            inputs.pipeline_layout,
            inputs.descriptor_set,
            context.arguments.group_count_x,
            context.arguments.group_count_y,
            context.arguments.group_count_z,
            inputs.render_width,
            inputs.render_height,
            inputs.output_width,
            inputs.output_height,
            inputs.reset,
            inputs.jitter_x,
            inputs.jitter_y,
            inputs.motion_vector_scale_x,
            inputs.motion_vector_scale_y,
            inputs.pre_exposure,
            inputs.dlaa_sharpening,
            inputs.dlaa_sharpening_normalization));
    const auto log_resource = [&](std::string_view role,
                                  const DetroitDlssResource& resource) {
      Log(
          reshade::log::level::info,
          std::format(
              "DLSS client trace attempt={} event=resource role={} image=0x{:X} view=0x{:X} format={} layout={} extent={}x{} mip={} layer={} flags=0x{:X}.",
              bridge_diagnostic_attempt,
              role,
              resource.image,
              resource.image_view,
              resource.format,
              resource.layout,
              resource.width,
              resource.height,
              resource.mip_level,
              resource.array_layer,
              resource.flags));
    };
    log_resource("current_color_b1", inputs.current_color);
    log_resource("depth_b3", inputs.depth);
    log_resource("motion_vectors_b4", inputs.motion_vectors);
    log_resource("exposure_b5", inputs.exposure);
    log_resource("native_output_b16", inputs.output);
    Log(
        reshade::log::level::info,
        std::format(
            "DLSS client trace attempt={} event=constants buffer=0x{:X} descriptor_offset={} dynamic_offset={} effective_offset={} range={} bytes={} descriptor_type={} valid_flags=0x{:X} source_flags=0x{:X} descriptor_epoch={} history_available={}.",
            bridge_diagnostic_attempt,
            constants_snapshot.buffer,
            constants_snapshot.descriptor_offset,
            constants_snapshot.dynamic_offset,
            constants_snapshot.effective_offset,
            constants_snapshot.descriptor_range,
            constants_snapshot.bytes_written,
            constants_snapshot.descriptor_type,
            constants_snapshot.valid_flags,
            constants_snapshot.source_flags,
            descriptor_epoch,
            native_history_resources_available));
    // SSGI groundwork: dump the raw projection-related constants once so the
    // real camera projection can be decoded offline (the capture path does not
    // otherwise expose it). Logged on the first three attempts only.
    if (decoded_constants.has_value()) {
      const auto& raw = decoded_constants->raw;
      std::string matrix_text;
      for (std::size_t m = 0u; m < raw.matrices.size(); ++m) {
        matrix_text += std::format(" m{}=[", m);
        for (std::size_t i = 0u; i < raw.matrices[m].size(); ++i) {
          matrix_text += std::format(
              "{}{:.6g}", i == 0u ? "" : ",",
              std::bit_cast<float>(raw.matrices[m][i]));
        }
        matrix_text += "]";
      }
      Log(
          reshade::log::level::info,
          std::format(
              "SSGI probe attempt={} proj_setup=({:.6g},{:.6g},{:.6g},{:.6g}) dejitter0=({:.6g},{:.6g},{:.6g},{:.6g}) dejitter1=({:.6g},{:.6g},{:.6g},{:.6g}) pixel_to_clip=({:.6g},{:.6g},{:.6g},{:.6g}) contour_depth={:.6g} min_exposure={:.6g} render={}x{} output={}x{}{}",
              bridge_diagnostic_attempt,
              raw.proj_setup.x, raw.proj_setup.y, raw.proj_setup.z, raw.proj_setup.w,
              raw.dejitter0.x, raw.dejitter0.y, raw.dejitter0.z, raw.dejitter0.w,
              raw.dejitter1.x, raw.dejitter1.y, raw.dejitter1.z, raw.dejitter1.w,
              raw.pixel_to_clip.x, raw.pixel_to_clip.y, raw.pixel_to_clip.z, raw.pixel_to_clip.w,
              raw.contour_depth,
              raw.min_exposure,
              inputs.render_width, inputs.render_height,
              inputs.output_width, inputs.output_height,
              matrix_text));
    }
  }

  if constexpr (kStopBeforeBridgeEvaluateForDiagnostic) {
    bridge_input_ready_diagnostic_reached.store(true, std::memory_order_relaxed);
    if (!has_logged_bridge_input_ready.exchange(true, std::memory_order_relaxed)) {
      Log(
          reshade::log::level::info,
          std::format(
              "bridge boundary reached before Configure/Evaluate (frame {}, epoch {}, command 0x{:X}, recording_gen {}, verification 0x{:X}, render {}x{}, output {}x{}); diagnostic Native TAA fallback remains active.",
              inputs.frame_id,
              descriptor_epoch,
              inputs.command_buffer,
              recording.recording_generation,
              inputs.verification_flags,
              inputs.render_width,
              inputs.render_height,
              inputs.output_width,
              inputs.output_height));
    }
    runtime_status.store(
        RuntimeStatus::kBridgeInputReadyDiagnostic,
        std::memory_order_relaxed);
    return;
  }

  std::optional<dlss_bridge_client::EvaluationDiagnostics>
      evaluation_diagnostics;
  if (trace_bridge_attempt) evaluation_diagnostics.emplace();
  const auto evaluation = dlss_bridge_client::client.Evaluate(
      mode,
      inputs,
      evaluation_diagnostics ? &*evaluation_diagnostics : nullptr);
  // Every reset DLSS / FSR made on its own (Dec 5 2026, the author: "what are the required resets and how can we stop them
  // from happening in the middle of play"): logged with its reason, at most 30 lines per session, so one in the middle
  // of play can be found. Not in menus (no DLSS frame there).
  if (evaluation.output_valid && evaluation.required_reset != 0u) {
    static std::atomic_uint32_t required_logged = 0u;
    static std::atomic_uint32_t required_count = 0u;
    const std::uint32_t count = required_count.fetch_add(1u, std::memory_order_relaxed) + 1u;
    if (required_logged.fetch_add(1u, std::memory_order_relaxed) < 30u) {
      const std::string why =
          evaluation.required_reset == 1u   ? std::string("it started (first frame)")
          : evaluation.required_reset == 2u ? std::string("its settings changed (rebuilt)")
                                            : std::format("the frame(s) before could not use it ({})",
                                                          dlss_policy::FallbackReasonName(evaluation.skipped_reason));
      Log(evaluation.required_reset == 1u ? reshade::log::level::info : reshade::log::level::warning,
          std::format("required reset #{}: the upscaler reset its own history because {} (render {}x{}, output {}x{}).",
                      count, why, inputs.render_width, inputs.render_height, inputs.output_width,
                      inputs.output_height));
    }
  }
  if (evaluation_diagnostics) {
    const auto& diagnostics = *evaluation_diagnostics;
    Log(
        evaluation.output_valid ? reshade::log::level::info
                                : reshade::log::level::warning,
        std::format(
            "DLSS client trace attempt={} event=result frame={} stage={} status={} reason={} reason_raw={} bridge_detail=0x{:X} output_valid={} suppress_final_cas={} effective_reset={} connected={} context_refreshed={} capabilities=0x{:X} bridge_abi={} cache_reused={} query_called={} query_status={} configure_called={} configure_status={} feature_reconfigured={} evaluate_called={} evaluate_status={} result_size={} result_abi={} result_status={} result_detail=0x{:X} result_frame={} result_flags=0x{:X} eligibility={} eligibility_reason={} outcome={} outcome_reason={} settings_mode={} create_flags=0x{:X} settings_render={}x{} settings_output={}x{}.",
            bridge_diagnostic_attempt,
            inputs.frame_id,
            dlss_bridge_client::EvaluationStageName(
                diagnostics.stage),
            evaluation.status,
            dlss_policy::FallbackReasonName(evaluation.reason),
            static_cast<std::uint32_t>(evaluation.reason),
            evaluation.bridge_detail,
            evaluation.output_valid,
            evaluation.suppress_final_cas,
            evaluation.effective_reset,
            diagnostics.connected,
            diagnostics.context_refreshed,
            diagnostics.capability_flags,
            diagnostics.bridge_abi_version,
            diagnostics.settings_cache_reused,
            diagnostics.query_called,
            diagnostics.query_status,
            diagnostics.configure_called,
            diagnostics.configure_status,
            diagnostics.feature_reconfigured,
            diagnostics.evaluate_called,
            diagnostics.evaluate_status,
            diagnostics.result_struct_size,
            diagnostics.result_abi_version,
            diagnostics.result_status,
            diagnostics.result_detail,
            diagnostics.result_frame_id,
            diagnostics.result_flags,
            diagnostics.eligibility.evaluate_dlss,
            dlss_policy::FallbackReasonName(
                diagnostics.eligibility.reason),
            diagnostics.outcome.use_dlss_output,
            dlss_policy::FallbackReasonName(
                diagnostics.outcome.reason),
            diagnostics.settings.mode,
            diagnostics.settings.create_flags,
            diagnostics.settings.render_width,
            diagnostics.settings.render_height,
            diagnostics.settings.output_width,
            diagnostics.settings.output_height));
  }
  // The final CAS gate follows the latest temporal dispatch in this frame.
  // Never retain a successful earlier dispatch if a later one fell back to
  // Detroit's native b16 output.
  const bool output_authorized = mode_state.Record(
      inputs.command_buffer,
      mode_snapshot,
      evaluation.output_valid && evaluation.suppress_final_cas);
  if (evaluation.output_valid && evaluation.suppress_final_cas
      && output_authorized) {
    native_fallback.Disarm();
    if (auxiliary_replacement_used
        && !has_logged_auxiliary_active.exchange(true, std::memory_order_acq_rel)) {
      Log(
          reshade::log::level::info,
          "DLAA auxiliary history pass active; NGX owns b16 while Detroit retains b17-b19.");
    }
    runtime_status.store(RuntimeStatus::kDlssActive, std::memory_order_relaxed);
    const auto success_key = MakeTelemetryKey(
        0x53554343455353ull,
        mode,
        inputs.render_width,
        inputs.render_height,
        inputs.output_width,
        inputs.output_height);
    if (last_logged_dlss_success_key.exchange(
            success_key,
            std::memory_order_acq_rel)
        != success_key) {
      Log(
          reshade::log::level::info,
          std::format(
              "DLSS produced a valid b16 replacement (mode {}, render {}x{}, output {}x{}, frame {}).",
              mode,
              inputs.render_width,
              inputs.render_height,
              inputs.output_width,
              inputs.output_height,
              inputs.frame_id));
    }
  } else if (evaluation.output_valid && evaluation.suppress_final_cas) {
    const auto current_mode = mode_state.GetMode();
    runtime_status.store(
        current_mode == DETROIT_DLSS_MODE_NATIVE
            ? RuntimeStatus::kNative
            : RuntimeStatus::kWaitingForDispatch,
        std::memory_order_relaxed);
  } else if (mode == DETROIT_DLSS_MODE_NATIVE) {
    runtime_status.store(RuntimeStatus::kNative, std::memory_order_relaxed);
  } else if (evaluation.reason
             == dlss_policy::FallbackReason::kVerificationIncomplete) {
    runtime_status.store(
        RuntimeStatus::kTemporalContractUnverified,
        std::memory_order_relaxed);
  } else {
    runtime_status.store(RuntimeStatus::kBridgeFallback, std::memory_order_relaxed);
  }
  if (mode != DETROIT_DLSS_MODE_NATIVE && !evaluation.output_valid) {
    const auto reason = static_cast<std::uint32_t>(evaluation.reason);
    const auto evaluation_key = MakeTelemetryKey(
        0x52454A454354ull,
        mode,
        reason,
        evaluation.bridge_detail,
        verification_flags,
        inputs.render_width,
        inputs.render_height,
        inputs.output_width,
        inputs.output_height);
    if (last_logged_evaluation_key.exchange(
            evaluation_key,
            std::memory_order_acq_rel)
        != evaluation_key) {
      Log(
          reshade::log::level::warning,
          std::format(
              "DLSS frame rejected safely (mode {}, reason {}, bridge detail 0x{:X}, verification 0x{:X}, render {}x{}, output {}x{}); native TAA b16 remains active.",
              mode,
              reason,
              evaluation.bridge_detail,
              verification_flags,
              inputs.render_width,
              inputs.render_height,
              inputs.output_width,
              inputs.output_height));
    }
  }
}
