// temporal_capture.hpp part: the contract log, the fallback guard, learning the main view's command list. Included at its original place in temporal_capture.hpp (rebuild
// Phase 5, Dec 13 2026: moved unchanged, in the same order; not a standalone header).
inline void LogContract(
    const renodx::utils::command_action::DispatchArguments& dispatch,
    std::uint64_t pipeline_layout,
    std::uint64_t descriptor_set,
    const std::array<CapturedImage, kSampledBindings.size()>& sampled,
    const std::array<CapturedImage, kStorageBindings.size()>& storage,
    const DetroitDlssTemporalConstantsSnapshot* constants,
    const DetroitDlssTemporalConstantsDiagnostics* constants_diagnostics,
    std::uint32_t observed_constants_descriptor_type) {
  Log(
      reshade::log::level::info,
      std::format(
          "TAA 0x{:08X}: dispatch {}x{}x{}, VkPipelineLayout=0x{:X}, set0=0x{:X}.",
          supported_build::kTemporalAaShaderCrc,
          dispatch.group_count_x,
          dispatch.group_count_y,
          dispatch.group_count_z,
          pipeline_layout,
          descriptor_set));

  std::string sampled_text = "sampled";
  for (std::size_t index = 0u; index < sampled.size(); ++index) {
    sampled_text += std::format(
        " b{} {}=[img 0x{:X}, view 0x{:X}, VkFormat {}, {}x{}, mip {}, layout {}]",
        kSampledBindings[index],
        kSampledLabels[index],
        sampled[index].image,
        sampled[index].image_view,
        sampled[index].format,
        sampled[index].width,
        sampled[index].height,
        sampled[index].mip_level,
        sampled[index].layout);
  }
  Log(reshade::log::level::info, sampled_text + ".");

  std::string storage_text = "storage";
  for (std::size_t index = 0u; index < storage.size(); ++index) {
    storage_text += std::format(
        " b{} {}=[img 0x{:X}, view 0x{:X}, VkFormat {}, {}x{}, mip {}, layout {}]",
        kStorageBindings[index],
        kStorageLabels[index],
        storage[index].image,
        storage[index].image_view,
        storage[index].format,
        storage[index].width,
        storage[index].height,
        storage[index].mip_level,
        storage[index].layout);
  }
  if (constants == nullptr) {
    storage_text += std::format(
        " b52=[layer snapshot unavailable, layout descriptor type {}].",
        observed_constants_descriptor_type);
  } else {
    std::uint64_t payload_hash = UINT64_C(14695981039346656037);
    for (std::uint32_t index = 0u; index < constants->bytes_written; ++index) {
      payload_hash ^= constants->constants[index];
      payload_hash *= UINT64_C(1099511628211);
    }
    storage_text += std::format(
        " b52=[buffer 0x{:X}, descriptor offset {}, dynamic offset {}, effective offset {}, range {}, payload {}, reflected size {}, FNV1a 0x{:X}, descriptor type {}, valid 0x{:X}, source 0x{:X}].",
        constants->buffer,
        constants->descriptor_offset,
        constants->dynamic_offset,
        constants->effective_offset,
        constants->descriptor_range,
        constants->bytes_written,
        kReflectedTemporalConstantsSize,
        payload_hash,
        constants->descriptor_type,
        constants->valid_flags,
        constants->source_flags);
    if (constants_diagnostics != nullptr) {
      storage_text += std::format(
          " diagnostics=[detail {}, buffer size {}, usage 0x{:X}, allocation {}, memory flags 0x{:X}, mapped {}+{}, required {}, descriptor source 0x{:X}, update {}].",
          constants_diagnostics->detail_code,
          constants_diagnostics->buffer_size,
          constants_diagnostics->buffer_usage,
          constants_diagnostics->allocation_size,
          constants_diagnostics->memory_property_flags,
          constants_diagnostics->mapped_offset,
          constants_diagnostics->mapped_size,
          constants_diagnostics->required_payload_size,
          constants_diagnostics->descriptor_source_flags,
          constants_diagnostics->descriptor_update_serial);
    }

    if (constants->bytes_written >= taa_contract::kConstantsSize) {
      const auto bytes = std::as_bytes(std::span(constants->constants))
                             .first(taa_contract::kConstantsSize);
      const auto decoded = taa_contract::DecodeConstants(bytes);
      if (decoded.has_value()) {
        const auto& taa = decoded->raw;
        storage_text += std::format(
            " decoded=[renderTarget {:.3f}x{:.3f} inv {:.9f},{:.9f}; "
            "src {:.3f}x{:.3f} inv {:.9f},{:.9f}; viewport origin {},{} "
            "size {}x{}; jitter {:.9f},{:.9f}; upsample {:.6f} inv {:.6f} "
            "prev {:.6f}; exposure min {:.9f} prevComp {:.9f}; history "
            "{:.6f}; reset/debug frame {}; plausible finite={} size={} scale={}].",
            taa.render_target_size_inv.x,
            taa.render_target_size_inv.y,
            taa.render_target_size_inv.z,
            taa.render_target_size_inv.w,
            taa.src_texture_size_inv.x,
            taa.src_texture_size_inv.y,
            taa.src_texture_size_inv.z,
            taa.src_texture_size_inv.w,
            taa.viewport_origin_size.x,
            taa.viewport_origin_size.y,
            taa.viewport_origin_size.z,
            taa.viewport_origin_size.w,
            taa.jitter_x,
            taa.jitter_y,
            taa.upsampling,
            taa.inv_upsampling,
            taa.prev_upsampling,
            taa.min_exposure,
            taa.prev_exposure_comp,
            taa.history,
            taa.debug_frame,
            decoded->plausibility.all_float_candidates_finite,
            decoded->plausibility.size_candidates_positive,
            decoded->plausibility.scale_candidates_positive);
      }
    }
  }
  Log(reshade::log::level::info, storage_text);
  Log(
      reshade::log::level::info,
      "the transitional DLAA pass preserves Detroit's b17-b19 history outputs while NGX owns b16; later failures replay the original pipeline.");
}

struct NativeTemporalFallbackGuard {
  using Context = renodx::utils::command_action::CommandContext<
      renodx::utils::command_action::DispatchArguments>;

  Context* context = nullptr;
  reshade::api::pipeline native_pipeline = {0u};
  temporal_mode_state::Snapshot mode_snapshot = {};
  bool armed = false;

  NativeTemporalFallbackGuard(
      Context& dispatch_context,
      reshade::api::pipeline pipeline,
      bool auxiliary_replacement_used,
      temporal_mode_state::Snapshot snapshot)
      : context(&dispatch_context),
        native_pipeline(pipeline),
        mode_snapshot(snapshot),
        armed(auxiliary_replacement_used && pipeline.handle != 0u) {}

  NativeTemporalFallbackGuard(const NativeTemporalFallbackGuard&) = delete;
  NativeTemporalFallbackGuard& operator=(const NativeTemporalFallbackGuard&) = delete;

  ~NativeTemporalFallbackGuard() {
    if (!armed || context == nullptr || context->cmd_list == nullptr) return;
    if (!dlss::embedded::InsertComputeWriteBarrier(
            context->cmd_list->get_native())) {
      Log(
          reshade::log::level::error,
          "DLAA auxiliary fallback barrier was unavailable; original TAA replay was suppressed to avoid a Vulkan WAW hazard.");
      return;
    }
    context->cmd_list->bind_pipeline(
        reshade::api::pipeline_stage::all_compute,
        native_pipeline);
    context->cmd_list->dispatch(
        context->arguments.group_count_x,
        context->arguments.group_count_y,
        context->arguments.group_count_z);
    (void)mode_state.Record(
        context->cmd_list->get_native(), mode_snapshot, false);
    if (!has_logged_auxiliary_fallback_replay.exchange(
            true, std::memory_order_acq_rel)) {
      Log(
          reshade::log::level::warning,
          "DLAA auxiliary pass fell back safely by replaying the original TAA pipeline.");
    }
  }

  void Disarm() noexcept { armed = false; }
};

inline void RememberMainTemporalOutput(std::uint64_t image) noexcept {
  if (image == 0u) return;
  for (const auto& known : main_temporal_output_images) {
    if (known.load(std::memory_order_relaxed) == image) return;
  }
  const auto slot = main_temporal_output_next.fetch_add(1u, std::memory_order_relaxed)
                    % static_cast<std::uint32_t>(main_temporal_output_images.size());
  main_temporal_output_images[slot].store(image, std::memory_order_relaxed);
}

// A command buffer not learned yet whose TAA writes a known main-view output image: learned now. Reads the descriptor
// set only (no b52 constants slot is consumed).
[[nodiscard]] inline bool LearnMainTemporalCommandListByOutput(
    reshade::api::command_list* cmd_list,
    std::uint64_t native_command_list,
    reshade::api::pipeline_layout temporal_pipeline_layout) {
  if (cmd_list == nullptr || native_command_list == 0u) return false;
  auto* device = cmd_list->get_device();
  if (device == nullptr || device->get_api() != reshade::api::device_api::vulkan) return false;
  dlss::embedded::CommandRecordingMetadata recording = {};
  if (!dlss::embedded::GetCommandRecordingMetadata(native_command_list, &recording)) return false;
  if (recording.pipeline_layout == 0u || recording.descriptor_set == 0u) return false;
  if (temporal_pipeline_layout.handle != 0u && temporal_pipeline_layout.handle != recording.pipeline_layout) {
    return false;
  }
  ResolvedBindings bindings = {};
  if (!ResolveSparseBindings(device, reshade::api::descriptor_table{recording.descriptor_set}, &bindings)) {
    return false;
  }
  const CapturedImage output = CaptureImage(device, bindings.storage[0u], kVkImageLayoutGeneral);
  if (!output.valid || output.image == 0u) return false;
  bool known = false;
  for (const auto& image : main_temporal_output_images) {
    if (image.load(std::memory_order_relaxed) == output.image) known = true;
  }
  if (!known) return false;
  bool inserted = false;
  std::size_t learned_count = 0u;
  {
    std::unique_lock lock(main_temporal_command_list_mutex);
    inserted = main_temporal_command_lists.insert(native_command_list).second;
    learned_count = main_temporal_command_lists.size();
  }
  if (inserted) {
    main_temporal_learned_by_output.fetch_add(1u, std::memory_order_relaxed);
    Log(
        reshade::log::level::info,
        std::format(
            "learned main-view temporal command list 0x{:X} ({} total) from its output image 0x{:X} (this frame keeps "
            "DLSS and the effects).",
            native_command_list,
            learned_count,
            output.image));
  }
  return true;
}
