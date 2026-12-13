// Per-feature hooks: depth of field, HDR / peak brightness, shader replacements.
// Part of addon.cpp: included at its original place inside addon.cpp's anonymous namespace (rebuild
// Phase 2, Dec 11 2026: the code was moved unchanged, in the same order; not a standalone header).

void SetRuntimeFlag(
    ShaderInjectData& injection,
    std::uint32_t flag,
    bool enabled) {
  auto raw = GetRuntimeRaw(injection);
  raw = enabled ? (raw | flag) : (raw & ~flag);
  injection.runtime_flags = static_cast<float>(raw);
}

void SetRuntimeFlag(std::uint32_t flag, bool enabled) {
  SetRuntimeFlag(shader_injection, flag, enabled);
}

void OnExperimentalMotionBlurSettingsChanged() {
  SetRuntimeFlag(
      RUNTIME_FLAG_EXPERIMENTAL_MOTION_BLUR,
      experimental_motion_blur >= 0.5f);
}

// `injection` is the core add-on's settings (the effects add-on asks with the core's copy,
// for the frame generation HUD-less copy).
bool ShouldWritePsychoVBt2020Intermediate(const ShaderInjectData& injection) {
  const bool psychov_active = injection.tone_map_type == 2.f
                              || injection.tone_map_type == 3.f
                              || injection.tone_map_type == 4.f;
  return injection.output_is_hdr >= 0.5f
         && injection.output_mode != OUTPUT_MODE_SDR
         && psychov_active
         && std::bit_cast<std::uint32_t>(
                injection.scene_path_active)
                == 0u;
}

bool ShouldWritePsychoVBt2020Intermediate() {
  return ShouldWritePsychoVBt2020Intermediate(shader_injection);
}

bool IsSharedHdrIntermediateTarget(
    reshade::api::command_list* command_list) {
  if (command_list == nullptr) return false;
  const auto& render_targets =
      renodx::utils::swapchain::GetRenderTargets(command_list);
  if (render_targets.empty() || render_targets.front().handle == 0u) {
    return false;
  }

  auto* device = command_list->get_device();
  const auto resource =
      device->get_resource_from_view(render_targets.front());
  if (resource.handle == 0u) return false;
  const auto description = device->get_resource_desc(resource);
  if (description.type != reshade::api::resource_type::texture_2d
      || description.texture.format
             != reshade::api::format::r16g16b16a16_float) {
    return false;
  }

  const auto expected_width =
      output_width.load(std::memory_order_relaxed);
  const auto expected_height =
      output_height.load(std::memory_order_relaxed);
  return (expected_width == 0u
          || description.texture.width == expected_width)
         && (expected_height == 0u
             || description.texture.height == expected_height);
}

bool OnSharedHdrUiReplace(reshade::api::command_list* command_list) {
  // Several Scaleform CRCs are also used for small RGBA8 offscreen textures.
  // Keep those draws native; the final compositor performs the single UI
  // brightness/primaries transform when it writes the shared HDR target.
  const bool replace = IsSharedHdrIntermediateTarget(command_list);
  if (replace) ui_path_seen.store(true, std::memory_order_relaxed);
  return replace;
}

std::string_view GetDofStatusText(dof::RuntimeStatus status) {
  switch (status) {
    case dof::RuntimeStatus::kVanilla:
      return "Vanilla";
    case dof::RuntimeStatus::kWaitingForChain:
      return "waiting for complete chain";
    case dof::RuntimeStatus::kIncompleteChain:
      return "incomplete chain fallback";
    case dof::RuntimeStatus::kActiveCleanBalanced:
      return "Clean Balanced";
    case dof::RuntimeStatus::kActiveCleanHigh:
      return "Clean High";
    case dof::RuntimeStatus::kActiveCinematicBalanced:
      return "Cinematic Balanced";
    case dof::RuntimeStatus::kActiveCinematicHigh:
      return "Cinematic High";
    case dof::RuntimeStatus::kActiveRetinalBalanced:
      return "Retinal Balanced";
    case dof::RuntimeStatus::kActiveRetinalHigh:
      return "Retinal High";
    case dof::RuntimeStatus::kUnsupportedBuild:
      return "unsupported build fallback";
  }
  return "unknown";
}

retinal::RunResult GetRetinalRunResult() noexcept {
  return retinal_run_result_state.Get();
}

retinal_observability::CaptureDiagnostic GetRetinalCaptureDiagnostic() noexcept {
  return retinal_capture_diagnostic_state.Get();
}

reshade::log::level GetRetinalLogLevel(
    retinal_observability::LogClass log_class) noexcept {
  switch (log_class) {
    case retinal_observability::LogClass::kInfo:
      return reshade::log::level::info;
    case retinal_observability::LogClass::kWarning:
      return reshade::log::level::warning;
    case retinal_observability::LogClass::kError:
      return reshade::log::level::error;
  }
  return reshade::log::level::warning;
}

void SetRetinalRunResult(retinal::RunResult result) {
  const auto transition = retinal_run_result_state.Update(result);
  if (!transition.changed) return;

  reshade::log::message(
      GetRetinalLogLevel(retinal_observability::GetLogClass(result)),
      std::format(
          "Detroit Retinal DOF: RunResult {} -> {}.",
          retinal_observability::GetRunResultText(transition.previous),
          retinal_observability::GetRunResultText(transition.current))
          .c_str());
}

void SetRetinalCaptureDiagnostic(
    retinal_observability::CaptureDiagnostic diagnostic) {
  const auto transition = retinal_capture_diagnostic_state.Update(diagnostic);
  if (!transition.changed) return;

  reshade::log::message(
      GetRetinalLogLevel(
          retinal_observability::GetLogClass(diagnostic.result)),
      std::format(
          "Detroit Retinal DOF: CaptureResult {} / {} -> {} / {}.",
          retinal_observability::GetCaptureResultText(
              transition.previous.result),
          retinal_observability::GetEmbeddedCaptureDetailText(
              transition.previous.embedded_detail),
          retinal_observability::GetCaptureResultText(
              transition.current.result),
          retinal_observability::GetEmbeddedCaptureDetailText(
              transition.current.embedded_detail))
          .c_str());
}

void LogDofStatus(const dof::FrameResult& result) {
  const auto log_key =
      (static_cast<std::uint64_t>(result.status) << 32u)
      | static_cast<std::uint64_t>(result.mode);
  if (last_dof_log_key.load(std::memory_order_relaxed) == log_key) return;
  if (last_dof_log_key.exchange(log_key, std::memory_order_acq_rel)
      == log_key) {
    return;
  }
  reshade::log::message(
      result.status == dof::RuntimeStatus::kIncompleteChain
              || result.status == dof::RuntimeStatus::kUnsupportedBuild
          ? reshade::log::level::warning
          : reshade::log::level::info,
      std::format(
          "Detroit DOF: {}, effective mode {}, observed pass mask 0x{:02X}.",
          GetDofStatusText(result.status),
          static_cast<std::uint32_t>(result.mode),
          result.observed_pass_mask)
          .c_str());
}

bool IsDofSupportedBuild() {
  std::call_once(dof_build_verification_once, []() {
    dof_supported_executable.store(
        embedded_dlss::VerifySupportedExecutable(),
        std::memory_order_release);
  });
  return dof_supported_executable.load(std::memory_order_acquire)
         && supported_build::kDofInputsEmpiricallyVerified;
}

void SetDofTrackingEnabled(bool enabled) {
  if (dof_tracking_enabled.load(std::memory_order_acquire) == enabled) return;
  dof_tracking_enabled.store(false, std::memory_order_release);
  dof_runtime_controller.Reset();
  dof_pass_seen_since_update.store(false, std::memory_order_release);
  dof_last_update_had_passes = false;
  dof_tracking_enabled.store(enabled, std::memory_order_release);
}

void UpdateDofRuntimeMode() {
  if (!dof_tracking_enabled.load(std::memory_order_acquire)) return;
  const bool passes_since_last_update =
      dof_pass_seen_since_update.exchange(false, std::memory_order_acq_rel);
  if (!passes_since_last_update && dof_last_update_had_passes) {
    // Duplicate present inside the same frame: no draws happened since the
    // update that saw the chain, so keep that result.
    dof_last_update_had_passes = false;
    return;
  }
  dof_last_update_had_passes = passes_since_last_update;
  // Vanilla (Mod / Vanilla switch or key, Preset Off) shows the game's own depth of field (Dec 3 2026).
  const auto requested_style = !ModEffectsOn() ? dof::RuntimeStyle::kVanilla
                               : dof_mode >= 2.5f
                                   ? dof::RuntimeStyle::kRetinal
                               : dof_mode >= 1.5f
                                   ? dof::RuntimeStyle::kCinematic
                               : dof_mode >= 0.5f
                                   ? dof::RuntimeStyle::kClean
                                   : dof::RuntimeStyle::kVanilla;
  const auto result = dof_runtime_controller.FinishFrame(
      requested_style,
      dof_quality >= 0.5f,
      IsDofSupportedBuild());
  shader_injection.dof_runtime_mode = dof::PackRuntimePayload(
      result.mode,
      {
          .focus_distance_percent = dof_focus_distance,
          .blur_radius_percent = dof_blur_radius,
          .far_strength_percent = dof_far_strength,
          .vanilla_transition_percent = dof_vanilla_transition,
          .fill_edge_aware_coc = dof_fill_coc_reconstruction >= 0.5f,
          .fill_adaptive_transition = dof_fill_transition >= 0.5f,
          .fill_dense_rgb = dof_fill_rgb_reconstruction >= 0.5f,
      });
  LogDofStatus(result);
}

void OnDofSettingsChanged() {
  if (dof_mode >= 2.5f) {
    dof_mode = 2.f;
    retinal_mode_downgraded.store(true, std::memory_order_release);
    reshade::log::message(
        reshade::log::level::warning,
        "Detroit Retinal DOF: temporarily unavailable without global Vulkan interposition; using Cinematic.");
  }
  RefreshEmbeddedCommandTracking();
  const bool tracking_enabled = dof_mode >= 0.5f;
  SetDofTrackingEnabled(tracking_enabled);
  if (tracking_enabled) return;
  shader_injection.dof_runtime_mode =
      static_cast<float>(dof::RuntimeMode::kVanilla);
  LogDofStatus({});
}

render_debug::Source GetRenderDebugSource(float value) {
  const auto source = static_cast<std::uint32_t>(std::clamp(
      std::lround(value),
      0l,
      static_cast<long>(
          render_debug::Source::kDofVanillaTransitionContribution)));
  return static_cast<render_debug::Source>(source);
}

render_debug::Config GetRenderDebugConfig() {
  return {
      .mode = static_cast<render_debug::OverlayMode>(std::clamp(
          std::lround(render_debug_mode), 0l, 2l)),
      .dashboard = static_cast<render_debug::DashboardPreset>(std::clamp(
          std::lround(render_debug_dashboard), 0l, 6l)),
      .single_source = GetRenderDebugSource(render_debug_single_source),
      .custom_slots = {
          GetRenderDebugSource(render_debug_custom_slot_1),
          GetRenderDebugSource(render_debug_custom_slot_2),
          GetRenderDebugSource(render_debug_custom_slot_3),
      },
      .channel = static_cast<render_debug::Channel>(std::clamp(std::lround(render_debug_channel), 0l, 7l)),
      .mapping = static_cast<render_debug::Mapping>(std::clamp(std::lround(render_debug_mapping), 0l, 3l)),
      .opacity = std::clamp(render_debug_opacity * 0.01f, 0.f, 1.f),
      .temporal_source_unavailable = temporal_capture::GetMode() != DETROIT_DLSS_MODE_NATIVE,
  };
}

void OnRenderDebugSettingsChanged() {
  const auto config = GetRenderDebugConfig();
  render_debug_runtime_controller.SetConfig(config);
  render_debug_runtime_controller.ResetDevice();
  if (config.mode != render_debug::OverlayMode::kOff) return;
  render_debug_temporal_replacement_active.store(
      false, std::memory_order_release);
  shader_injection.scene_path_active = 0.f;
}

void UpdateRenderDebugRuntime() {
  if (render_debug_mode < 0.5f) return;
  render_debug_runtime_controller.SetConfig(GetRenderDebugConfig());
  const auto result = render_debug_runtime_controller.FinishFrame(
      IsDofSupportedBuild());
  shader_injection.scene_path_active = result.payload;
  render_debug_temporal_replacement_active.store(
      std::bit_cast<std::uint32_t>(result.payload) != 0u
          && (result.required_pass_mask
              & static_cast<std::uint32_t>(
                  render_debug::ProducerPass::kTemporal))
                 != 0u,
      std::memory_order_release);
}

bool RenderDebugSelectionUnavailable() {
  return render_debug::HasUnavailableSource(
      render_debug::Resolve(GetRenderDebugConfig()));
}

void ObserveDofPass(dof::Pass pass) {
  if (!dof_tracking_enabled.load(std::memory_order_acquire)) return;
  dof_pass_seen_since_update.store(true, std::memory_order_release);
  dof_runtime_controller.Observe(pass);
}

bool OnDofSplitDraw(reshade::api::command_list*) {
  ObserveDofPass(dof::Pass::kSplit);
  return true;
}

bool OnDofGatherDraw(reshade::api::command_list*) {
  ObserveDofPass(dof::Pass::kGather);
  return true;
}

bool OnDofFillDraw(reshade::api::command_list*) {
  ObserveDofPass(dof::Pass::kFill);
  return true;
}

[[maybe_unused]] void ApplyRetinalDofFilter(
    reshade::api::command_list* command_list) {
  const auto effective_mode = dof_runtime_controller.GetMode();
  if (!dof::IsRetinalMode(effective_mode)) {
    SetRetinalCaptureDiagnostic({});
    SetRetinalRunResult(retinal::RunResult::kNotRetinalMode);
    return;
  }
  if (std::bit_cast<std::uint32_t>(shader_injection.scene_path_active) != 0u) {
    // Diagnostics must show the producer data itself, not a subsequently
    // blurred visualization of it.
    SetRetinalCaptureDiagnostic({});
    SetRetinalRunResult(retinal::RunResult::kDebugOverlayActive);
    return;
  }
  const float retinal_effect_strength =
      std::isfinite(retinal_strength)
          ? std::clamp(retinal_strength * 0.01f, 0.f, 1.f)
          : 0.f;
  const float retinal_sigma =
      std::isfinite(retinal_maximum_sigma)
          ? std::clamp(
                retinal_maximum_sigma, 0.f, retinal::kMaximumSigmaPixels)
          : 0.f;
  if (retinal_effect_strength <= 0.f || retinal_sigma <= 0.f) {
    // A disabled retinal filter must be genuinely free: do not capture the
    // composite state, create resources, emit barriers or dispatch either
    // separable pass.
    SetRetinalCaptureDiagnostic({});
    SetRetinalRunResult(retinal::RunResult::kBypassedZeroEffect);
    return;
  }
  if (command_list == nullptr
      || retinal_force_disabled.load(std::memory_order_acquire)
      || !embedded_dlss::CanInsertComputeWriteBarrier(
          command_list->get_native())) {
    SetRetinalCaptureDiagnostic({});
    SetRetinalRunResult(retinal::RunResult::kBarrierUnavailable);
    return;
  }

  const auto capture = retinal_capture::CaptureCompositeOutput(command_list);
  SetRetinalCaptureDiagnostic({
      .result = capture.result,
      .embedded_detail = capture.embedded_detail,
  });
  if (!capture.IsValid()) {
    if (capture.result
        == retinal_capture::CaptureResult::kSnapshotReleaseFailed) {
      retinal_force_disabled.store(true, std::memory_order_release);
      if (!retinal_restore_failure_logged.exchange(
              true, std::memory_order_acq_rel)) {
        reshade::log::message(
            reshade::log::level::error,
            "Detroit Retinal DOF: Vulkan snapshot release failed; the post-filter is disabled until device recreation.");
      }
      SetRetinalRunResult(retinal::RunResult::kStateRestoreFailed);
      return;
    }
    SetRetinalRunResult(retinal::RunResult::kMissingCompositeCapture);
    return;
  }

  auto result = retinal_runtime.Run(
      command_list,
      {
          .output = capture.output,
          .effective_mode = effective_mode,
          .fixation_uv = {
              std::clamp(retinal_fixation_x * 0.01f, 0.f, 1.f),
              std::clamp(retinal_fixation_y * 0.01f, 0.f, 1.f),
          },
          .fixation_blend = retinal_effect_strength,
          .horizontal_screen_angle_degrees = retinal_horizontal_fov,
          .maximum_sigma_pixels = retinal_sigma,
      });
  bool barrier_restored = true;
  if (result == retinal::RunResult::kDispatched) {
    barrier_restored = embedded_dlss::InsertComputeWriteBarrier(
        command_list->get_native());
    if (!barrier_restored) {
      result = retinal::RunResult::kBarrierUnavailable;
    }
  }
  const bool state_restored = result == retinal::RunResult::kDispatched
                                      || result == retinal::RunResult::kBarrierUnavailable
                                  ? retinal_capture::RestoreCompositeState(
                                        capture, &shader_injection, sizeof(shader_injection))
                                  : retinal_capture::ReleaseCompositeState(capture);
  if (!state_restored) {
    result = retinal::RunResult::kStateRestoreFailed;
  }
  if (!barrier_restored || !state_restored) {
    retinal_force_disabled.store(true, std::memory_order_release);
    if (!retinal_restore_failure_logged.exchange(
            true, std::memory_order_acq_rel)) {
      reshade::log::message(
          reshade::log::level::error,
          "Detroit Retinal DOF: Vulkan barrier/state restore failed; the post-filter is disabled until device recreation.");
    }
  }
  SetRetinalRunResult(result);
}

void OnDofCompositeDrawn(reshade::api::command_list*) {
  ObserveDofPass(dof::Pass::kComposite);
  if (render_debug_mode >= 0.5f) {
    render_debug_runtime_controller.Observe(
        render_debug::ProducerPass::kDofComposite);
  }
}

struct DlaaSharpeningGate {
  DetroitDlssMode mode = DETROIT_DLSS_MODE_NATIVE;
  bool active = false;
  bool exact_command_list_match = false;
  float strength = 0.f;
};

struct EffectsApi {
  void (*sync_shader_injection)(
      std::uint64_t command_list,
      bool scene_composite,
      ShaderInjectData* destination);
  void (*sync_dlaa_sharpening)();
};

DlaaSharpeningGate GetDlaaSharpeningGate(std::uint64_t command_list) {
  const auto mode = temporal_capture::GetMode();
  if (renodx::games::detroitbecomehuman::temporal_mode_state::
          CanUseNativeModeFastPath(mode)) {
    return {.mode = mode};
  }
  const auto authorization =
      temporal_capture::QueryDlssOutputAuthorizationForCommandList(
          command_list);
  const bool exact_command_list_match = authorization.authorized;
  // Suppress native CAS only when this exact command list owns a valid output
  // from the current DLAA generation. A selected UI mode can still fall back to
  // native TAA while feature creation or adapter scratch is unavailable.
  const bool active =
      authorization.snapshot.mode == DETROIT_DLSS_MODE_DLAA
      && exact_command_list_match;
  return {
      .mode = authorization.snapshot.mode,
      .active = active,
      .exact_command_list_match = exact_command_list_match,
      .strength = active ? std::clamp(dlaa_sharpening, 0.f, 1.f) : 0.f,
  };
}

void SyncDlaaSharpening() {
  if constexpr (!kEffectsAddon) {
    if (addon_shared.data == nullptr) return;
    const float normalization = std::max(
        shader_injection.peak_white_nits
            / std::max(shader_injection.diffuse_white_nits, 1.f),
        1.f);
    addon_shared.data->hdr_sharpening_normalization.store(
        std::bit_cast<std::uint32_t>(normalization),
        std::memory_order_release);
    if (const auto* api = addon_shared.data->effects_api.load(
            std::memory_order_acquire);
        api != nullptr) {
      api->sync_dlaa_sharpening();
    }
    return;
  }

  const float normalization = addon_shared.data == nullptr
                                  ? 1.f
                                  : std::bit_cast<float>(
                                        addon_shared.data
                                            ->hdr_sharpening_normalization.load(
                                                std::memory_order_acquire));
  // Vanilla (Mod / Vanilla switch or key) turns DGI's sharpening off too (Dec 3 2026); SyncModEffects calls this.
  temporal_capture::SetDlaaSharpening(
      ModEffectsOn() ? std::clamp(dlaa_sharpening, 0.f, 1.f) : 0.f,
      std::max(normalization, 1.f));
}

#ifdef DETROIT_EFFECTS_ADDON
void ApplyDlssOutputMarker(
    std::uint64_t command_list,
    std::string_view pass_name,
    bool log_gate,
    ShaderInjectData* destination) {
  const auto gate = GetDlaaSharpeningGate(command_list);
  // The late scene/OETF shaders only need a boolean marker to suppress
  // Detroit's optional native CAS. Sharpening strength is transferred through
  // TemporalFrameInputs and consumed by the pre-DOF adapter pack instead.
  SetRuntimeFlag(RUNTIME_FLAG_DLSS_OUTPUT, gate.active);
  if (destination != nullptr && destination != &shader_injection) {
    SetRuntimeFlag(*destination, RUNTIME_FLAG_DLSS_OUTPUT, gate.active);
  }

  if (!log_gate) return;
  const auto strength_percent = static_cast<std::uint32_t>(
      std::lround(gate.strength * 100.f));
  // Dragging an ImGui slider can otherwise emit one line per rendered frame.
  // Endpoint telemetry is enough to prove both passthrough and full RCAS.
  if (gate.active && strength_percent != 0u && strength_percent != 100u) {
    return;
  }
  // The temporal pass can legitimately report fallback and success for
  // different command lists recorded in the same frame. Neither that runtime
  // status nor the exact-list diagnostic changes the configured strength. Keep
  // them out of the deduplication key so the render thread cannot turn an
  // expected 5 <-> 6 transition into synchronous per-frame log I/O.
  const auto log_key = temporal_capture::MakeTelemetryKey(
      static_cast<std::uint32_t>(gate.mode),
      gate.active,
      strength_percent);
  if (last_dlaa_sharpening_log_key.load(std::memory_order_relaxed) == log_key) {
    return;
  }
  if (last_dlaa_sharpening_log_key.exchange(
          log_key,
          std::memory_order_acq_rel)
      == log_key) {
    return;
  }
  if constexpr (!renodx::games::detroitbecomehuman::kTestLogs) return;  // the status line: test build only (Dec 3)
  reshade::log::message(
      reshade::log::level::info,
      std::format(
          "Detroit DLAA sharpening: pre-DOF adapter RCAS configured at {}%, {} marker {}, exact command-list match {}, runtime status {}.",
          strength_percent,
          pass_name,
          gate.active ? "active" : "inactive",
          gate.exact_command_list_match ? "yes" : "no",
          static_cast<std::uint32_t>(temporal_capture::GetStatus()))
          .c_str());
}

void SyncEffectsForHdr(
    std::uint64_t command_list,
    bool scene_composite,
    ShaderInjectData* destination) {
  if (destination == nullptr) return;
  if (scene_composite) {
    if (command_list != 0u) {
      temporal_capture::MarkMainTemporalCommandList(command_list);
    }
    if (render_debug_mode >= 0.5f) {
      render_debug_runtime_controller.Observe(
          render_debug::ProducerPass::kSceneComposite);
    }
    destination->scene_path_active = shader_injection.scene_path_active;
  }
  ApplyDlssOutputMarker(
      command_list,
      scene_composite ? "scene composite" : "native CAS suppression",
      scene_composite,
      destination);
#ifdef DETROIT_UPSCALER_FSR
  // Frame generation only (nothing happens with it off): the scene pass tells the HUD-less
  // copy that Detroit's UI comes next, and both passes carry the settings the final pass
  // encodes the screen image with (see dlss/fg_swapchain.cpp, "HUD-less copy").
  namespace fg_swapchain = renodx::games::detroitbecomehuman::dlss::fg_swapchain;
  if (fg_swapchain::FrameGenerationReady()) {
    // Film grain while frames are generated (Dec 7 2026, mark 12, the author: "film grain seems to be smoothed by frame
    // gen"): the grain is drawn into the scene before generation, so every generated frame blends two grain patterns.
    // NVIDIA's guide wants the HUD-less image to carry the same post effects as the back buffer, so the grain cannot
    // be left out of it alone; until grain is added after generation, the scene draws none while generating.
    if (scene_composite && fg_swapchain::GeneratingNow()) {
      const std::uint32_t raw = GetRuntimeRaw(*destination) & ~RUNTIME_GRAIN_FIELD_MASK;
      destination->runtime_flags = static_cast<float>(raw | (1u << RUNTIME_GRAIN_SHIFT));
    }
    const fg_swapchain::HudLessEncoding encoding = {
        .limiter = destination->output_is_hdr >= 0.5f
                   && destination->output_mode != 1.f
                   && destination->tone_map_type != 0.f,
        .peak_display = std::max(destination->peak_white_nits, 0.f) / 300.f,
        // The core clears its PsychoV BT.2020 bit at every present and sets it again
        // right after this call (OnSceneDraw), so at the scene pass it is worked out
        // the same way the core is about to; at the CAS pass the bit is current.
        .to_bt2020 =
            scene_composite
                ? !ShouldWritePsychoVBt2020Intermediate(*destination)
                : (GetRuntimeRaw(*destination) & RUNTIME_FLAG_PSYCHOV_BT2020) == 0u,
    };
    fg_swapchain::OnHdrPass(
        reinterpret_cast<VkCommandBuffer>(command_list),
        scene_composite,
        encoding);
  }
#endif
}

const EffectsApi effects_api = {
    .sync_shader_injection = &SyncEffectsForHdr,
    .sync_dlaa_sharpening = &SyncDlaaSharpening,
};

#else
void SyncHdrShaderInjection(
    reshade::api::command_list* command_list,
    bool scene_composite) {
  const auto native = command_list != nullptr ? command_list->get_native() : 0u;
  if (addon_shared.data != nullptr) {
    if (const auto* api = addon_shared.data->effects_api.load(
            std::memory_order_acquire);
        api != nullptr) {
      api->sync_shader_injection(native, scene_composite, &shader_injection);
      return;
    }
  }
  SetRuntimeFlag(RUNTIME_FLAG_DLSS_OUTPUT, false);
  if (scene_composite) shader_injection.scene_path_active = 0.f;
}

bool OnSceneDraw(reshade::api::command_list* command_list) {
  SyncHdrShaderInjection(command_list, true);
  SetRuntimeFlag(
      RUNTIME_FLAG_PSYCHOV_BT2020,
      ShouldWritePsychoVBt2020Intermediate());
  return true;
}

bool OnFinalCasDraw(reshade::api::command_list* command_list) {
  // The adapter pack owns DLAA sharpening. This optional native CAS variant
  // only needs the same mode marker so its own late lobe can be disabled.
  SyncHdrShaderInjection(command_list, false);
  return true;
}
#endif

bool OnTemporalAuxiliaryReplace(reshade::api::command_list* command_list) {
  if (render_debug_mode >= 0.5f) {
    render_debug_runtime_controller.Observe(
        render_debug::ProducerPass::kTemporal);
  }
  if (temporal_capture::RequestAuxiliaryTemporalReplacement(command_list)) {
    return true;
  }
  return command_list != nullptr
         && temporal_capture::GetMode() == DETROIT_DLSS_MODE_NATIVE
         && render_debug_temporal_replacement_active.load(
             std::memory_order_acquire);
}

#ifdef DETROIT_EFFECTS_ADDON
// Cubemap pass 0x32EC9A05: use our version only while Cubemap Occlusion or Contact
// Hardening is on, so with both off the game's own shader runs exactly as before.
std::atomic_bool cubemap_occlusion_logged = false;
bool OnCubemapOcclusionReplace(reshade::api::command_list* /*command_list*/) {
  if (!cubemap_occlusion_replace.load(std::memory_order_relaxed)) return false;
  cubemap_occlusion_last_replace_ms.store(
      renodx::games::detroitbecomehuman::dlss::sssr::SteadyNowMs(), std::memory_order_relaxed);
  if (!cubemap_occlusion_logged.exchange(true, std::memory_order_relaxed)) {
    reshade::log::message(
        reshade::log::level::info,
        "Detroit cubemap reflections (occlusion / contact hardening): replacing the cubemap pass 0x32EC9A05.");
  }
  return true;
}
// Skin scattering passes 0xA1794E98 / 0x64C6F05C: our versions only while a skin
// setting differs from the game's look.
std::atomic_bool skin_logged = false;
bool OnSkinReplace(reshade::api::command_list* /*command_list*/) {
  if (!skin_replace.load(std::memory_order_relaxed)) return false;
  skin_last_replace_ms.store(
      renodx::games::detroitbecomehuman::dlss::sssr::SteadyNowMs(), std::memory_order_relaxed);
  if (!skin_logged.exchange(true, std::memory_order_relaxed)) {
    reshade::log::message(
        reshade::log::level::info,
        "Detroit skin controls: replacing the skin scattering passes 0xA1794E98 / 0x64C6F05C.");
  }
  return true;
}
#endif

bool IsHdrOutputColorSpace(reshade::api::color_space color_space) {
  return color_space == reshade::api::color_space::hdr10_st2084
         || color_space == reshade::api::color_space::hdr10_hlg
         || color_space == reshade::api::color_space::extended_srgb_linear;
}

std::string WideStringToUtf8(const wchar_t* value) {
  if (value == nullptr || *value == L'\0') return {};
  const int required_size = WideCharToMultiByte(
      CP_UTF8, 0, value, -1, nullptr, 0, nullptr, nullptr);
  if (required_size <= 1) return {};

  std::string result(static_cast<std::size_t>(required_size), '\0');
  if (WideCharToMultiByte(
          CP_UTF8,
          0,
          value,
          -1,
          result.data(),
          required_size,
          nullptr,
          nullptr)
      <= 0) {
    return {};
  }
  result.pop_back();
  return result;
}

std::string GetDisplayName(const DXGI_OUTPUT_DESC1& output_desc) {
  DISPLAY_DEVICEW display_device = {};
  display_device.cb = sizeof(display_device);
  if (EnumDisplayDevicesW(
          output_desc.DeviceName, 0u, &display_device, 0u)) {
    if (auto name = WideStringToUtf8(display_device.DeviceString);
        !name.empty()) {
      return name;
    }
  }
  if (auto name = WideStringToUtf8(output_desc.DeviceName); !name.empty()) {
    return name;
  }
  return "unknown display";
}

void SetPeakBrightnessStatus(
    std::string status_text,
    reshade::log::level log_level,
    bool log_change) {
  const bool changed = status_text != peak_brightness_status;
  peak_brightness_status = std::move(status_text);
  if (auto* status =
          renodx::utils::settings::FindSetting("PeakBrightnessStatus");
      status != nullptr) {
    status->label = peak_brightness_status;
  }
  if (changed && log_change) {
    reshade::log::message(log_level, peak_brightness_status.c_str());
  }
}

void ApplyPeakBrightness(
    const peak_brightness::Resolution& resolution,
    std::string status_text,
    reshade::log::level log_level,
    bool log_change) {
  if (shader_injection.peak_white_nits
      != resolution.effective_peak_nits) {
    shader_injection.peak_white_nits = resolution.effective_peak_nits;
    SyncDlaaSharpening();
  }
#ifndef DETROIT_EFFECTS_ADDON
  // Dec 10 2026 review: AMD frame generation (effects add-on) decodes the HDR10 back buffer with the peak this tone
  // mapper really uses (Auto or Manual); before, it read only the Manual key.
  SendPeakToEffectsAddon(resolution.effective_peak_nits);
#endif
  SetPeakBrightnessStatus(
      std::move(status_text), log_level, log_change);
}

void UpdatePeakBrightness(
    reshade::api::swapchain* swapchain,
    bool force_refresh) {
  const auto source =
      peak_brightness::ParseSource(peak_brightness_source);
  if (source == peak_brightness::Source::kManual) {
    const auto resolution = peak_brightness::Resolve(
        source, manual_peak_nits, detected_peak_nits);
    ApplyPeakBrightness(
        resolution,
        std::format(
            "Manual: {:.0f} nits effective (saved ToneMapPeakNits; DXGI polling is disabled).",
            resolution.effective_peak_nits),
        reshade::log::level::info,
        false);
    return;
  }

  if (swapchain == nullptr) {
    detected_output_desc.reset();
    detected_peak_nits.reset();
    const auto resolution = peak_brightness::Resolve(
        source, manual_peak_nits, detected_peak_nits);
    ApplyPeakBrightness(
        resolution,
        "Auto: waiting for the Vulkan swapchain; effective peak is 1000 nits fallback.",
        reshade::log::level::info,
        false);
    return;
  }

  const auto window = static_cast<HWND>(swapchain->get_hwnd());
  const HMONITOR monitor = window == nullptr
                               ? nullptr
                               : MonitorFromWindow(window, MONITOR_DEFAULTTONEAREST);
  const bool output_is_hdr =
      IsHdrOutputColorSpace(swapchain->get_color_space());
  const bool refresh_requested =
      peak_brightness_refresh_requested.exchange(
          false, std::memory_order_acq_rel);
  if (!peak_brightness_refresh.ShouldRefresh(
          source,
          reinterpret_cast<std::uintptr_t>(monitor),
          output_is_hdr,
          peak_brightness::RefreshController::Clock::now(),
          force_refresh || refresh_requested)) {
    return;
  }

  detected_output_desc =
      renodx::utils::swapchain::GetDirectXOutputDesc1(window);
  detected_peak_nits = detected_output_desc.has_value()
                           ? renodx::utils::swapchain::GetPeakNits(*detected_output_desc)
                           : std::nullopt;
  const auto resolution = peak_brightness::Resolve(
      source, manual_peak_nits, detected_peak_nits);

  if (!detected_output_desc.has_value()) {
    ApplyPeakBrightness(
        resolution,
        "Auto detection failed: no DXGI output matched the Vulkan HWND/HMONITOR; effective peak is 1000 nits fallback.",
        reshade::log::level::warning,
        true);
    return;
  }

  const auto& output_desc = *detected_output_desc;
  const auto display_name = GetDisplayName(output_desc);
  if (!detected_peak_nits.has_value()) {
    ApplyPeakBrightness(
        resolution,
        std::format(
            "Auto detection failed on {}: DXGI MaxLuminance {:.2f} nits, color space {}; effective peak is 1000 nits fallback.",
            display_name,
            output_desc.MaxLuminance,
            static_cast<int>(output_desc.ColorSpace)),
        reshade::log::level::warning,
        true);
    return;
  }

  ApplyPeakBrightness(
      resolution,
      std::format(
          "Auto: {:.0f} nits effective from DXGI MaxLuminance on {} (min {:.4f}, full-frame {:.0f} nits).",
          resolution.effective_peak_nits,
          display_name,
          output_desc.MinLuminance,
          output_desc.MaxFullFrameLuminance),
      reshade::log::level::info,
      true);
}

void OnPeakBrightnessSettingsChanged() {
  peak_brightness_refresh_requested.store(true, std::memory_order_release);
  const auto source =
      peak_brightness::ParseSource(peak_brightness_source);
  if (source == peak_brightness::Source::kManual) {
    UpdatePeakBrightness(nullptr, false);
    return;
  }

  const auto resolution = peak_brightness::Resolve(
      source, manual_peak_nits, detected_peak_nits);
  ApplyPeakBrightness(
      resolution,
      std::format(
          "Auto: refreshing DXGI display metadata; current effective peak is {:.0f} nits{}.",
          resolution.effective_peak_nits,
          resolution.used_fallback ? " fallback" : ""),
      reshade::log::level::info,
      false);
}

#ifdef DETROIT_EFFECTS_ADDON
renodx::mods::shader::CustomShaders effect_shaders = {
    {supported_build::kMotionBlurShaderCrc, {
                                                .crc32 = supported_build::kMotionBlurShaderCrc,
                                                .code = __0xC03380A0,
                                            }},
    {supported_build::kMotionBlurPrepareShaderCrc, {
                                                       .crc32 = supported_build::kMotionBlurPrepareShaderCrc,
                                                       .code = __0x1AD796FE,
                                                   }},
    {supported_build::kMotionBlurTilesShaderCrc, {
                                                     .crc32 = supported_build::kMotionBlurTilesShaderCrc,
                                                     .code = __0x72A4817A,
                                                 }},
    {supported_build::kDofSplitShaderCrc, {
                                              .crc32 = supported_build::kDofSplitShaderCrc,
                                              .code = __0xE9907978,
                                              .on_draw = &OnDofSplitDraw,
                                          }},
    {supported_build::kDofGatherShaderCrc, {
                                               .crc32 = supported_build::kDofGatherShaderCrc,
                                               .code = __0x747E19D2,
                                               .on_draw = &OnDofGatherDraw,
                                           }},
    {supported_build::kDofFillShaderCrc, {
                                             .crc32 = supported_build::kDofFillShaderCrc,
                                             .code = __0x508514FB,
                                             .on_draw = &OnDofFillDraw,
                                         }},
    {supported_build::kDofCompositeShaderCrc, {
                                                  .crc32 = supported_build::kDofCompositeShaderCrc,
                                                  .code = __0xAC7A8193,
                                                  .on_drawn = &OnDofCompositeDrawn,
                                              }},
    {supported_build::kTemporalAaShaderCrc, {
                                                .crc32 = supported_build::kTemporalAaShaderCrc,
                                                .code = __temporal_aux,
                                                .on_replace = &OnTemporalAuxiliaryReplace,
                                            }},
    // Cubemap / IBL specular pass, replaced only while Cubemap Occlusion is on.
    {renodx::games::detroitbecomehuman::game_shaders::kCubemapPass, {
                     .crc32 = renodx::games::detroitbecomehuman::game_shaders::kCubemapPass,
                     .code = __0x32EC9A05,
                     .on_replace = &OnCubemapOcclusionReplace,
                 }},
    // Skin scattering, both halves, replaced only while a skin setting is changed.
    {renodx::games::detroitbecomehuman::game_shaders::kSkinFirstPass, {
                     .crc32 = renodx::games::detroitbecomehuman::game_shaders::kSkinFirstPass,
                     .code = __0xA1794E98,
                     .on_replace = &OnSkinReplace,
                 }},
    {renodx::games::detroitbecomehuman::game_shaders::kSkinPass, {
                     .crc32 = renodx::games::detroitbecomehuman::game_shaders::kSkinPass,
                     .code = __0x64C6F05C,
                     .on_replace = &OnSkinReplace,
                 }},
};
#else
renodx::mods::shader::CustomShaders hdr_shaders = {
    {0xEBFBDDB1, {
                     .crc32 = 0xEBFBDDB1,
                     .code = __0xEBFBDDB1,
                     .on_draw = &OnSceneDraw,
                 }},
    // Bloom: bright pass (threshold), summed-area-table blur (size), composite (strength).
    {0x8C49B2A8, {
                     .crc32 = 0x8C49B2A8,
                     .code = __0x8C49B2A8,
                 }},
    {0x6DB9EAAB, {
                     .crc32 = 0x6DB9EAAB,
                     .code = __0x6DB9EAAB,
                 }},
    {0xF9FAD74F, {
                     .crc32 = 0xF9FAD74F,
                     .code = __0xF9FAD74F,
                 }},
    {0x2892BFCA, {
                     .crc32 = 0x2892BFCA,
                     .code = __0x2892BFCA,
                     .on_replace = &OnSharedHdrUiReplace,
                 }},
    {0x8808E4CC, {
                     .crc32 = 0x8808E4CC,
                     .code = __0x8808E4CC,
                     .on_replace = &OnSharedHdrUiReplace,
                 }},
    {0x9827B559, {
                     .crc32 = 0x9827B559,
                     .code = __0x9827B559,
                     .on_replace = &OnSharedHdrUiReplace,
                 }},
    {0x11C1C2C5, {
                     .crc32 = 0x11C1C2C5,
                     .code = __0x11C1C2C5,
                     .on_replace = &OnSharedHdrUiReplace,
                 }},
    {0x97874322, {
                     .crc32 = 0x97874322,
                     .code = __0x97874322,
                     .on_replace = &OnSharedHdrUiReplace,
                 }},
    {0xC5B9F7FA, {
                     .crc32 = 0xC5B9F7FA,
                     .code = __0xC5B9F7FA,
                     .on_replace = &OnSharedHdrUiReplace,
                 }},
    {0xEF606BCD, {
                     .crc32 = 0xEF606BCD,
                     .code = __0xEF606BCD,
                     .on_replace = &OnSharedHdrUiReplace,
                 }},
    {0x94F97DCF, {
                     .crc32 = 0x94F97DCF,
                     .code = __0x94F97DCF,
                     .on_draw = &OnFinalCasDraw,
                 }},
    {0xF478AFEF, {
                     .crc32 = 0xF478AFEF,
                     .code = __0xF478AFEF,
                 }},
};
#endif

constexpr int MigrateLegacyToneMapType(int legacy_value) {
  switch (legacy_value) {
    case 0:  // Vanilla
      return 0;
    case 1:  // Removed Reinhard
    case 2:  // RenoDRT
      return 1;
    case 3:  // PsychoV-17
      return 2;
    case 4:  // PsychoV-22
      return 3;
    case 5:  // PsychoV-24
      return 4;
    default:
      return 1;
  }
}

void MigrateToneMapTypeSettings() {
  for (const char* section : {
           "renodx-preset1",
           "renodx-preset2",
           "renodx-preset3",
       }) {
    int current_value = 0;
    if (reshade::get_config_value(
            nullptr, section, "ToneMapTypeV2", current_value)) {
      continue;
    }

    int legacy_value = 0;
    if (!reshade::get_config_value(
            nullptr, section, "ToneMapType", legacy_value)) {
      continue;
    }
    reshade::set_config_value(
        nullptr,
        section,
        "ToneMapTypeV2",
        MigrateLegacyToneMapType(legacy_value));
  }
}

// Menu cleanup (Dec 5 2026, the author: show players only what they would want to change). Fixed defaults keep their ini
// key and value but are hidden; the test build shows them again with "Show Tuning Settings" (Test Build section).
float tuning_shown = 0.f;  // ShowTuning (test build only)
[[nodiscard]] bool TuningShown() {
#ifdef DETROIT_TEST_TOOLS
  return tuning_shown >= 0.5f;
#else
  return false;
#endif
}

#ifdef DETROIT_RT_POC
bool UpdateRtStatusLabel() {
  namespace rt = renodx::games::detroitbecomehuman::dlss::rt_poc;
  auto* setting = renodx::utils::settings::FindSetting("RayTracingStatus");
  if (setting == nullptr) return true;
  const bool chosen = rt_enabled >= 0.5f;
  const bool running = rt::ReflectionsWanted();
  std::string text;
  if (!running) {
    text = chosen ? "Restart the game to turn ray tracing on." : "Off.";
  } else if (!rt::ReflectionDeviceReady()) {
    text = "Not running: this GPU or driver did not give the game ray tracing.";
  } else if (!chosen && !rt::ReflectionsStartedByTestKey()) {
    text = "Running. Restart the game to turn ray tracing off.";
  } else if (!ModEffectsOn()) {
    text = "On, but Compare is set to Vanilla: the game's own reflections are shown.";
  } else if (rt::ReflectionViewMode() == 0) {
    text = rt::RtSupportPassWanted()
               ? "Running: Reflections Shown is set to Game's Own, so only RT GI, RT AO and RT shadows are ray traced."
               : "On, but Reflections Shown is set to Game's Own and no other RT effect is on: ray tracing is idle.";
  } else {
    const auto live = rt::LiveTrace();
    text = std::format("Running{}: the reflection trace takes {:.1f} ms per frame (peak {:.1f}).",
                       rt::ReflectionsStartedByTestKey() && !chosen ? " (switched on by a test install)" : "",
                       live.average_ms, live.peak_ms);
  }
  if (setting->label != text) setting->label = std::move(text);
  return true;
}
#endif

