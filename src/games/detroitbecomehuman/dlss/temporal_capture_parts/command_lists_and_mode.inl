// temporal_capture.hpp part: logging, the TAA command lists, the DLSS mode. Included at its original place in temporal_capture.hpp (rebuild
// Phase 5, Dec 13 2026: moved unchanged, in the same order; not a standalone header).
inline void Log(reshade::log::level level, const std::string& message) {
  reshade::log::message(level, ("Detroit DLSS capture: " + message).c_str());
}

inline void ClearObservedTemporalCommandList(
    std::uint64_t command_list) noexcept {
  if (latest_temporal_command_list != command_list) return;
  latest_temporal_command_list = 0u;
  latest_temporal_dispatch_serial = 0u;
}

inline void OnDestroyTemporalCommandList(reshade::api::command_list* cmd_list) {
  if (cmd_list == nullptr) return;
  const auto command_list = cmd_list->get_native();
  ClearObservedTemporalCommandList(command_list);
  dlss::embedded::RetireFeatureCommandBuffer(command_list);
  if (!temporal_mode_state::CanUseNativeModeFastPath(mode_state.GetMode())) {
    mode_state.DiscardCommandList(command_list);
  }

  std::size_t remaining = 0u;
  bool erased = false;
  {
    std::unique_lock lock(main_temporal_command_list_mutex);
    erased = main_temporal_command_lists.erase(command_list) != 0u;
    remaining = main_temporal_command_lists.size();
  }
  if (erased) {
    Log(
        reshade::log::level::info,
        std::format(
            "retired main-view temporal command list 0x{:X} ({} remain).",
            command_list,
            remaining));
  }
}

inline void OnResetTemporalCommandList(reshade::api::command_list* cmd_list) {
  if (cmd_list == nullptr) return;
  const auto command_list = cmd_list->get_native();
  ClearObservedTemporalCommandList(command_list);
  if (temporal_mode_state::CanUseNativeModeFastPath(mode_state.GetMode())) {
    return;
  }
  mode_state.BeginRecording(command_list);
}

[[nodiscard]] inline std::uint64_t MixTelemetryKey(
    std::uint64_t key,
    std::uint64_t value) {
  // FNV-1a over fixed-width runtime values is sufficient for log deduplication;
  // it is deliberately unrelated to any render-path or ABI decision.
  constexpr std::uint64_t kFnvPrime = 1099511628211ull;
  for (std::uint32_t byte = 0u; byte < sizeof(value); ++byte) {
    key ^= value & 0xFFu;
    key *= kFnvPrime;
    value >>= 8u;
  }
  return key;
}

template <typename... Values>
[[nodiscard]] inline std::uint64_t MakeTelemetryKey(Values... values) {
  std::uint64_t key = 14695981039346656037ull;
  ((key = MixTelemetryKey(key, static_cast<std::uint64_t>(values))), ...);
  return key == kUnloggedTelemetryKey ? key - 1u : key;
}

inline void ObserveTemporalCommandList(
    std::uint64_t command_list, std::uint64_t dispatch_serial) noexcept {
  latest_temporal_command_list = command_list;
  latest_temporal_dispatch_serial = dispatch_serial;
}

inline void MarkMainTemporalCommandList(std::uint64_t command_list) {
  if (command_list == 0u || latest_temporal_command_list != command_list
      || latest_temporal_dispatch_serial == 0u) {
    return;
  }
  latest_temporal_command_list = 0u;
  latest_temporal_dispatch_serial = 0u;
  if (temporal_mode_state::CanUseNativeModeFastPath(mode_state.GetMode())) {
    return;
  }

  bool inserted = false;
  std::size_t learned_count = 0u;
  {
    std::unique_lock lock(main_temporal_command_list_mutex);
    inserted = main_temporal_command_lists.insert(command_list).second;
    learned_count = main_temporal_command_lists.size();
  }
  if (inserted) {
    Log(
        reshade::log::level::info,
        std::format(
            "learned main-view temporal command list 0x{:X} ({} total); auxiliary TAA command lists remain native.",
            command_list,
            learned_count));
  }
}

[[nodiscard]] inline bool IsMainTemporalCommandList(
    std::uint64_t command_list) {
  if (command_list == 0u) return false;
  std::shared_lock lock(main_temporal_command_list_mutex);
  return main_temporal_command_lists.contains(command_list);
}

[[nodiscard]] inline RuntimeStatus GetStatus() {
  if constexpr (kStopBeforeBridgeEvaluateForDiagnostic) {
    if (bridge_input_ready_diagnostic_reached.load(std::memory_order_relaxed)) {
      return RuntimeStatus::kBridgeInputReadyDiagnostic;
    }
  }
  return runtime_status.load(std::memory_order_relaxed);
}

[[nodiscard]] inline DetroitDlssMode GetMode() {
  return mode_state.GetMode();
}

[[nodiscard]] inline std::uint64_t GetEvaluationSerial() {
  return evaluation_serial.load(std::memory_order_acquire);
}

inline void SetEvaluationSerialTracking(bool enabled) noexcept {
  evaluation_serial_tracking_enabled.store(enabled, std::memory_order_release);
}

[[nodiscard]] inline std::uint64_t NextTemporalDispatchSerial() noexcept {
  if (!evaluation_serial_tracking_enabled.load(std::memory_order_acquire)) {
    return 1u;
  }
  return evaluation_serial.fetch_add(1u, std::memory_order_acq_rel) + 1u;
}

inline void SetDlaaSharpening(
    float strength,
    float normalization) noexcept {
  if (!std::isfinite(strength)) strength = 0.f;
  if (!std::isfinite(normalization)) normalization = 1.f;
  dlaa_sharpening.store(
      std::clamp(strength, 0.f, 1.f),
      std::memory_order_release);
  dlaa_sharpening_normalization.store(
      std::max(normalization, 1.f),
      std::memory_order_release);
}

inline void SetMode(DetroitDlssMode mode) {
  mode = dlss_policy::NormalizeDlssMode(mode);
  std::scoped_lock transition_lock(mode_transition_mutex);
  const auto transition = mode_state.SetMode(mode);
  const auto current = transition.current;
  const auto previous = transition.previous;
  if (transition.changed) {
    bridge_input_ready_diagnostic_reached.store(false, std::memory_order_relaxed);
    last_logged_snapshot_diagnostic_key.store(
        kUnloggedTelemetryKey,
        std::memory_order_relaxed);
    snapshot_diagnostic_log_count.store(0u, std::memory_order_relaxed);
    bridge_diagnostic_attempt_count.store(0u, std::memory_order_relaxed);
    has_logged_bridge_input_ready.store(false, std::memory_order_relaxed);
  }
  if (current.mode == DETROIT_DLSS_MODE_NATIVE
      && transition.changed && previous != DETROIT_DLSS_MODE_NATIVE) {
    (void)dlss_bridge_client::client.TransitionToNative();
  }
  if (current.mode == DETROIT_DLSS_MODE_NATIVE) {
    runtime_status.store(RuntimeStatus::kNative, std::memory_order_relaxed);
  } else {
    runtime_status.store(RuntimeStatus::kWaitingForDispatch, std::memory_order_relaxed);
  }
}

[[nodiscard]] inline bool RecordDlssOutputForCommandList(
    std::uint64_t command_list,
    const temporal_mode_state::Snapshot& mode_snapshot,
    bool output_valid) {
  return mode_state.Record(command_list, mode_snapshot, output_valid);
}

[[nodiscard]] inline bool QueryDlssOutputForCommandList(
    std::uint64_t command_list) {
  return mode_state.QueryAuthorization(command_list).authorized;
}

[[nodiscard]] inline temporal_mode_state::Authorization
QueryDlssOutputAuthorizationForCommandList(std::uint64_t command_list) {
  return mode_state.QueryAuthorization(command_list);
}

[[nodiscard]] inline bool RequestAuxiliaryTemporalReplacement(
    reshade::api::command_list* command_list) {
  auxiliary_temporal_replacement_requested = false;
  auxiliary_temporal_replacement_generation = 0u;
  if (temporal_mode_state::CanUseNativeModeFastPath(mode_state.GetMode())) {
    return false;
  }
  if (command_list == nullptr
      || command_list->get_device() == nullptr
      || command_list->get_device()->get_api()
             != reshade::api::device_api::vulkan) {
    return false;
  }

  const auto native_command_list = command_list->get_native();
  const auto authorization =
      mode_state.QueryAuthorization(native_command_list);
  if (authorization.snapshot.mode == DETROIT_DLSS_MODE_NATIVE) return false;
  // Require a successful evaluation on this exact reusable command buffer
  // before replacing its native b16 output. The first eligible recording stays
  // native and proves the complete NGX path. Any later failure is replayed with
  // the original pipeline by NativeTemporalFallbackGuard below.
  auxiliary_temporal_replacement_requested =
      native_temporal_pipeline.handle != 0u
      && dlss::embedded::CanInsertComputeWriteBarrier(native_command_list)
      && IsMainTemporalCommandList(native_command_list)
      && authorization.replacement_eligible;
  if (auxiliary_temporal_replacement_requested) {
    auxiliary_temporal_replacement_generation =
        authorization.snapshot.generation;
  }
  return auxiliary_temporal_replacement_requested;
}

[[nodiscard]] inline bool ConsumeDlssOutputForCommandList(
    std::uint64_t command_list) {
  // A frame may execute more than one final-CAS dispatch on the same command
  // buffer. Keep the successful state until the next TAA dispatch explicitly
  // clears it through RecordDlssOutputForCommandList(..., false).
  return QueryDlssOutputForCommandList(command_list);
}

[[nodiscard]] inline std::optional<std::size_t> GetSparseBindingIndex(
    std::uint32_t binding) {
  const auto found = std::find(
      kSparseBindings.begin(), kSparseBindings.end(), binding);
  if (found == kSparseBindings.end()) return std::nullopt;
  return static_cast<std::size_t>(found - kSparseBindings.begin());
}

[[nodiscard]] inline SparseDescriptorSlot ReadSparseDescriptor(
    reshade::api::device* device,
    const reshade::api::descriptor_table_update& update) {
  if (update.array_offset != 0u) {
    return {};
  }

  SparseDescriptorSlot slot = {.type = update.type};
  if (update.count == 0u || update.descriptors == nullptr) {
    dlss::embedded::DynamicConstantBufferBinding binding = {};
    if (device != nullptr
        && update.binding == DETROIT_DLSS_TAA_CONSTANT_BINDING_52
        && static_cast<std::uint32_t>(update.type) == 8u
        && dlss::embedded::GetCurrentDynamicConstantBufferBinding(
            device->get_native(), update.table.handle, &binding)) {
      slot.buffer = {
          .buffer = reshade::api::resource{binding.buffer},
          .offset = binding.offset,
          .size = binding.range,
      };
      slot.valid = binding.buffer != 0u;
    }
    return slot;
  }
  switch (update.type) {
    case reshade::api::descriptor_type::sampler_with_resource_view:
      slot.view = static_cast<const reshade::api::sampler_with_resource_view*>(
                      update.descriptors)[0u]
                      .view;
      slot.valid = slot.view.handle != 0u;
      break;
    case reshade::api::descriptor_type::shader_resource_view:
    case reshade::api::descriptor_type::unordered_access_view:
    case reshade::api::descriptor_type::buffer_shader_resource_view:
    case reshade::api::descriptor_type::buffer_unordered_access_view:
      slot.view = static_cast<const reshade::api::resource_view*>(
          update.descriptors)[0u];
      slot.valid = slot.view.handle != 0u;
      break;
    case reshade::api::descriptor_type::constant_buffer:
      slot.buffer = static_cast<const reshade::api::buffer_range*>(
          update.descriptors)[0u];
      slot.valid = slot.buffer.buffer.handle != 0u;
      break;
    default:
      // ReShade API 20 represents Vulkan dynamic constant buffers as type 8.
      if (static_cast<std::uint32_t>(update.type) == 8u) {
        slot.buffer = static_cast<const reshade::api::buffer_range*>(
            update.descriptors)[0u];
        slot.valid = slot.buffer.buffer.handle != 0u;
      }
      break;
  }
  return slot;
}
