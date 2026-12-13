// Swapchain events, toggle keys, compare shots and the overlay.
// Part of addon.cpp: included at its original place inside addon.cpp's anonymous namespace (rebuild
// Phase 2, Dec 11 2026: the code was moved unchanged, in the same order; not a standalone header).

void OnPresetOff() {
#ifdef DETROIT_EFFECTS_ADDON
  const bool dof_was_enhanced = dof_mode >= 0.5f;
  renodx::utils::settings::UpdateSettings({
      {"DepthOfFieldMode", 0.f},
      {"DepthOfFieldQuality", 1.f},
      {"DepthOfFieldFocusDistance", 100.f},
      {"DepthOfFieldBlurRadius", 100.f},
      {"DepthOfFieldFarStrength", 100.f},
      {"DepthOfFieldVanillaTransition", 100.f},
      {"EvenMotionBlur", 0.f},
      {"MotionBlurShutter", 0.f},
      {"MotionBlurQuality", 0.f},
      {"RenderDebugMode", 0.f},
      {"RenderDebugDashboard", 0.f},
      {"RenderDebugSource", static_cast<float>(
                                render_debug::Source::kDofFullResolutionCoc)},
      {"RenderDebugCustomSlot1", static_cast<float>(
                                     render_debug::Source::kDofFullResolutionCoc)},
      {"RenderDebugCustomSlot2", static_cast<float>(
                                     render_debug::Source::kTemporalDepth)},
      {"RenderDebugCustomSlot3", static_cast<float>(
                                     render_debug::Source::kSceneBeforeGrade)},
      {"RenderDebugChannel", 0.f},
      {"RenderDebugMapping", 0.f},
      {"RenderDebugOpacity", 100.f},
      {"DLSSMode", static_cast<float>(DETROIT_DLSS_MODE_NATIVE)},
      {"DLAASharpening", 0.f},
  });
  OnDofSettingsChanged();
  OnExperimentalMotionBlurSettingsChanged();
  OnRenderDebugSettingsChanged();
  if (dof_was_enhanced) {
    reshade::log::message(
        reshade::log::level::warning,
        "Detroit DOF: Preset Off forced the Vanilla fallback.");
  }
  OnAspectRatioModeChanged();
#else
  renodx::utils::settings::UpdateSettings({
      {"OutputMode", OUTPUT_MODE_AUTO},
      {"ToneMapTypeV2", 0.f},
      {"PeakBrightnessSource", 0.f},
      {"ToneMapPeakNits", 1000.f},
      {"ToneMapGameNits", 203.f},
      {"ToneMapUINits", 300.f},
      {"ColorGradeConeResponse", 50.f},
      {"ToneMapPsychoVExposureMatch", 1.f},
      {"ToneMapPsychoVVanillaHDRSlope", 100.f},
      {"ColorGradeExposure", 1.f},
      {"ColorGradeHighlights", 50.f},
      {"ColorGradeShadows", 50.f},
      {"ColorGradeContrast", 50.f},
      {"ColorGradeSaturation", 50.f},
      {"ColorGradeHighlightSaturation", 50.f},
      {"ColorGradeBlowout", 0.f},
      {"ColorGradeFlare", 0.f},
      {"SceneGradeStrength", 100.f},
      {"CASMode", CAS_MODE_VANILLA},
      {"CASStrength", 100.f},
      {"LookFilmPrint", 0.f},
      {"LookNatural", 0.f},
      {"LookNightVision", 0.f},
      {"LookHalation", 0.f},
      {"LookLightLevelView", 0.f},
  });
  OnPeakBrightnessSettingsChanged();
#endif
}

bool TryTrackGameSwapchain(reshade::api::swapchain* swapchain) {
  if (swapchain == nullptr) return false;
  if (auto* tracked = tracked_swapchain.load(std::memory_order_acquire);
      tracked != nullptr) {
    return tracked == swapchain;
  }
  if (auto* window = static_cast<HWND>(swapchain->get_hwnd()); window != nullptr) {
    DWORD process_id = 0u;
    GetWindowThreadProcessId(window, &process_id);
    if (process_id != GetCurrentProcessId()) return false;
  }

  auto* expected = static_cast<reshade::api::swapchain*>(nullptr);
  return tracked_swapchain.compare_exchange_strong(
             expected, swapchain, std::memory_order_acq_rel)
         || expected == swapchain;
}

bool UpdateUltrawideFromSwapchain(
    reshade::api::swapchain* swapchain,
    bool force_refresh) {
  if (swapchain == nullptr) return false;
  if (!force_refresh
      && tracked_swapchain.load(std::memory_order_acquire) == swapchain
      && output_width.load(std::memory_order_relaxed) != 0u
      && output_height.load(std::memory_order_relaxed) != 0u) {
    return true;
  }
  if (swapchain->get_back_buffer_count() == 0u) return false;

  auto* device = swapchain->get_device();
  const auto back_buffer = swapchain->get_back_buffer(0u);
  const auto description = device->get_resource_desc(back_buffer);
  if (description.type != reshade::api::resource_type::texture_2d
      || description.texture.width == 0u
      || description.texture.height == 0u) {
    return false;
  }

  const auto width = static_cast<std::uint32_t>(description.texture.width);
  const auto height = static_cast<std::uint32_t>(description.texture.height);
  const auto previous_width = output_width.exchange(width, std::memory_order_relaxed);
  const auto previous_height = output_height.exchange(height, std::memory_order_relaxed);
  if (width == previous_width && height == previous_height) return true;
  if constexpr (!kEffectsAddon) return true;

  RefreshUltrawideValues();
  if (ultrawide_installed.load(std::memory_order_acquire)) {
    const auto values = ultrawide::CalculateActiveValues(
        width,
        height,
        aspect_ratio_enabled.load(std::memory_order_relaxed));
    LogUltrawide(
        reshade::log::level::info,
        std::format(
            "swapchain {}x{} detected (scene aspect {:.6f}; Scaleform half-extent {:.6f}).",
            width,
            height,
            values.aspect_ratio,
            values.ui_half_extent));
  }
  return true;
}

void OnInitSwapchain(reshade::api::swapchain* swapchain, bool) {
  if (!TryTrackGameSwapchain(swapchain)) return;
  if constexpr (!kEffectsAddon) {
    shader_injection.output_is_hdr =
        IsHdrOutputColorSpace(swapchain->get_color_space()) ? 1.f : 0.f;
    UpdatePeakBrightness(swapchain, true);
  }
  if (!UpdateUltrawideFromSwapchain(swapchain, true)) return;
  if constexpr (!kEffectsAddon) return;
  if (!ultrawide_install_attempted.exchange(true, std::memory_order_acq_rel)) {
    InstallUltrawidePatch();
  }
}

void OnInitEffectRuntime(reshade::api::effect_runtime* runtime) {
  if (runtime == nullptr) return;
  if (auto* window = static_cast<HWND>(runtime->get_hwnd()); window != nullptr) {
    DWORD process_id = 0u;
    GetWindowThreadProcessId(window, &process_id);
    if (process_id != GetCurrentProcessId()) return;
  }

  (void)InitializeReShadeCaptureRequest();
  auto* expected = static_cast<reshade::api::effect_runtime*>(nullptr);
  (void)tracked_effect_runtime.compare_exchange_strong(
      expected, runtime, std::memory_order_acq_rel);
}

void OnDestroyEffectRuntime(reshade::api::effect_runtime* runtime) {
  auto* expected = runtime;
  tracked_effect_runtime.compare_exchange_strong(
      expected, nullptr, std::memory_order_acq_rel);
}

void TrySaveRequestedReShadeScreenshot(reshade::api::swapchain* swapchain) {
  auto* runtime = tracked_effect_runtime.load(std::memory_order_acquire);
  if (runtime == nullptr || swapchain == nullptr
      || runtime->get_device() != swapchain->get_device()) {
    return;
  }
  if (runtime->get_hwnd() != nullptr && swapchain->get_hwnd() != nullptr
      && runtime->get_hwnd() != swapchain->get_hwnd()) {
    return;
  }

  std::string postfix;
  {
    std::scoped_lock lock(reshade_capture_mutex);
    if (!reshade_capture.enabled || reshade_capture.captured) return;

    const auto mode = temporal_capture::GetMode();
    const auto status = temporal_capture::GetStatus();
    const auto evaluation_serial = temporal_capture::GetEvaluationSerial();
    const bool valid_output =
        mode == DETROIT_DLSS_MODE_NATIVE
            ? status == temporal_capture::RuntimeStatus::kNative
            : status == temporal_capture::RuntimeStatus::kDlssActive;
    if (!valid_output || evaluation_serial == 0u) {
      reshade_capture.observed_mode = mode;
      reshade_capture.last_evaluation_serial = evaluation_serial;
      reshade_capture.stable_frames = 0u;
      reshade_capture.stable_since_valid = false;
      return;
    }
    if (mode != reshade_capture.observed_mode) {
      reshade_capture.observed_mode = mode;
      reshade_capture.last_evaluation_serial = evaluation_serial;
      reshade_capture.stable_frames = 0u;
      reshade_capture.stable_since_valid = false;
      return;
    }
    if (evaluation_serial == reshade_capture.last_evaluation_serial) return;

    reshade_capture.last_evaluation_serial = evaluation_serial;
    const auto now = std::chrono::steady_clock::now();
    if (!reshade_capture.stable_since_valid) {
      reshade_capture.stable_since = now;
      reshade_capture.stable_since_valid = true;
    }
    ++reshade_capture.stable_frames;
    if (reshade_capture.stable_frames < RESHADE_CAPTURE_STABLE_FRAMES) return;
    if (now - reshade_capture.stable_since
        < std::chrono::seconds(reshade_capture.delay_seconds)) {
      return;
    }

    postfix = reshade_capture.automatic_postfix
                  ? GetDlssModePostfix(mode)
                  : reshade_capture.postfix;
    reshade_capture.captured = true;
  }

  // The generic present event runs immediately before ReShade's own present
  // processing. Calling the public runtime API here captures the game buffer
  // without the ReShade overlay or any Windows desktop composition.
  runtime->save_screenshot(postfix.c_str());
  LogReShadeCapture(
      reshade::log::level::info,
      std::format("saved internal screenshot with postfix '{}'.", postfix));
}

[[nodiscard]] std::uint32_t CompareShotKeycode() {
  switch (static_cast<int>(compare_shot_key + 0.5f)) {
    case 1: return VK_F9;
    case 2: return VK_F11;
    case 3: return VK_F12;
    default: return 0u;
  }
}

void SetCompareShotStatus(const std::string& text) {
  if (auto* setting = renodx::utils::settings::FindSetting("CompareShotStatus");
      setting != nullptr) {
    setting->label = text;
  }
}

// One key press saves the current frame, flips the Compare toggle, waits for
// the image to settle, saves the second frame, then restores the toggle.
// Both files get the same pair number: "Compare-03-Mod" / "Compare-03-Vanilla".
// The Mod / Vanilla key and the RT key (Dec 2 pm): live switches, the saved settings stay as they are.
// Dec 10 2026 review: whether ReShade's overlay is open (reshade_open_overlay). While it is, the text-editing keys a
// player can pick for the Mod / Vanilla key (End, Delete, Insert) edit text in the overlay's fields, so they don't
// toggle DGI then.
std::atomic<bool> g_overlay_open{false};
bool OnOverlayOpen(reshade::api::effect_runtime*, bool open, reshade::api::input_source) {
  g_overlay_open.store(open, std::memory_order_relaxed);
  return false;  // never block the overlay
}
[[nodiscard]] bool IsTextEditingKey(std::uint32_t keycode) {
  return keycode == VK_END || keycode == VK_DELETE || keycode == VK_INSERT;
}

void UpdateToggleKeys(reshade::api::swapchain* swapchain) {
  auto* runtime = tracked_effect_runtime.load(std::memory_order_acquire);
  if (runtime == nullptr || swapchain == nullptr || runtime->get_device() != swapchain->get_device()) return;
  if (runtime->get_hwnd() != nullptr && swapchain->get_hwnd() != nullptr
      && runtime->get_hwnd() != swapchain->get_hwnd()) {
    return;
  }
  const auto mod_key = ToggleKeycode(mod_toggle_key);
  if (mod_key != 0u && mod_key != CompareShotKeycode()
      && !(IsTextEditingKey(mod_key) && g_overlay_open.load(std::memory_order_relaxed))
      && runtime->is_key_pressed(mod_key)) {
    // Only the session flag changes (the saved switch and the menu stay as set). With the menu's own switch on
    // Vanilla, the key cannot turn the effects on.
    mod_key_vanilla = !mod_key_vanilla;
    SyncModEffects();
    reshade::log::message(reshade::log::level::info,
                          ModEffectsOn()      ? "Detroit hotkey: Mod (DGI's effects on)."
                          : mod_key_vanilla   ? "Detroit hotkey: Vanilla (DGI's effects off)."
                                              : "Detroit hotkey: the menu's Mod / Vanilla switch is on Vanilla.");
  }
#ifdef DETROIT_RT_POC
  const auto rt_key = ToggleKeycode(rt_toggle_key);
  if (rt_key != 0u && rt_key != mod_key && rt_key != CompareShotKeycode() && runtime->is_key_pressed(rt_key)) {
    rt_suspended = !rt_suspended;
    SyncSssrSettings();
    SyncRtSettings();
    reshade::log::message(reshade::log::level::info,
                          rt_suspended ? "Detroit hotkey: RT effects paused." : "Detroit hotkey: RT effects back on.");
  }
#endif
}

void UpdateCompareShot(reshade::api::swapchain* swapchain) {
  auto* runtime = tracked_effect_runtime.load(std::memory_order_acquire);
  if (runtime == nullptr || swapchain == nullptr
      || runtime->get_device() != swapchain->get_device()) {
    return;
  }
  if (runtime->get_hwnd() != nullptr && swapchain->get_hwnd() != nullptr
      && runtime->get_hwnd() != swapchain->get_hwnd()) {
    return;
  }
  const auto label = [](bool mod_on) { return mod_on ? "Mod" : "Vanilla"; };

  if (compare_shot.phase == 0) {
#ifdef DETROIT_RT_POC
    // Not while an F7 set runs (its views and the why map's settings would be switched under it),
    // nor until the cache is cleared after its why map.
    if (rt_compare.phase != 0 || rt_compare.reset_frames_left > 0u) return;
#endif
    const auto keycode = CompareShotKeycode();
    if (keycode == 0u || !runtime->is_key_pressed(keycode)) return;
#ifdef DETROIT_TEST_TOOLS
    // Shift + the same key is the effect sweep (UpdateCompareSweep, effects add-on, test build).
    if (runtime->is_key_down(VK_SHIFT)) return;
#endif
    ++compare_shot.pair_index;
    compare_shot.original_mod_effects = mod_effects;
    compare_shot.original_key_vanilla = mod_key_vanilla;
    const bool first_mod = ModEffectsOn();
    compare_shot.first_mod = first_mod;
    runtime->save_screenshot(
        std::format("Compare-{:02}-{}", compare_shot.pair_index, label(first_mod)).c_str());
    // Dec 10 2026 review: with the Mod / Vanilla key on Vanilla, setting mod_effects alone changed nothing and both
    // shots were "Vanilla". The key's session flag is switched too (and put back after the second shot).
    if (first_mod) {
      mod_effects = 0.f;
    } else {
      mod_effects = 1.f;
      mod_key_vanilla = false;
    }
    SyncModEffects();
    compare_shot.frames_waited = 0u;
    compare_shot.phase = 1;
    SetCompareShotStatus(std::format("Capturing pair {:02}... hold still.", compare_shot.pair_index));
    return;
  }

  if (++compare_shot.frames_waited < kCompareShotSettleFrames) return;
  const bool second_mod = ModEffectsOn();
  runtime->save_screenshot(
      std::format("Compare-{:02}-{}", compare_shot.pair_index, label(second_mod)).c_str());
  mod_effects = compare_shot.original_mod_effects;
  mod_key_vanilla = compare_shot.original_key_vanilla;
  SyncModEffects();
  compare_shot.phase = 0;
  SetCompareShotStatus(
      second_mod != compare_shot.first_mod
          ? std::format("Saved pair {:02} (Mod + Vanilla) to the ReShade screenshot folder.", compare_shot.pair_index)
          : std::format("Saved pair {:02}, but both are {} (Preset Off keeps DGI's effects off).",
                        compare_shot.pair_index, label(second_mod)));
  reshade::log::message(
      reshade::log::level::info,
      std::format("Detroit compare screenshot: saved pair {:02}.", compare_shot.pair_index).c_str());
}

#if defined(DETROIT_EFFECTS_ADDON) && defined(DETROIT_RT_POC) && defined(DETROIT_TEST_TOOLS)
// Effect sweep (test build, Dec 5 2026; the author: "freeze at one spot, and flip through each effect then one final
// composite of all effects together"). Shift + the compare key (F9), or writing dgi-compare-test.txt in the game folder:
// the camera and the game's time are frozen (Camera Freeze), then one ReShade screenshot per step, each after
// kCompareSweepSettleFrames so the temporal history (GI, reflections, AO, the upscaler) settles:
//   Vanilla (all of DGI off, the core add-on's looks too), DGI's look only (no effects), then every effect that is on
//   in the current settings shown alone, then everything as set. Files "Sweep-03-01-Vanilla" ... "Sweep-03-12-All".
// Everything is put back at the end. Nothing is saved. The upscaler and frame generation stay as set.
constexpr std::uint32_t kCompareSweepSettleFrames = 96u;
struct CompareSweepBaseline {
  bool vanilla, rt_paused;
  int view;
  float rt_gi, rt_ao, rt_shadows, ssgi, sssr, ao_source, cubemap, hardening, bounce, contact, dof;
  float skin_detail, skin_softness, skin_shine, skin_quality, skin_bleed;
};
enum class SweepEffect : int {
  kVanilla, kLookOnly, kSsgi, kSssr, kAo, kCubemap, kBounce, kContact, kSkin, kDof,
  kRtReflections, kRtGi, kRtAo, kRtShadows, kAll,
};
struct CompareSweepState {
  int phase = 0;  // 0 idle, 1 running
  std::uint32_t set_index = 0u;
  std::vector<std::pair<SweepEffect, const char*>> steps;
  std::size_t step = 0u;
  std::uint32_t frames_waited = 0u;
  CompareSweepBaseline base = {};
  bool froze = false;
};
CompareSweepState compare_sweep;

void RestoreCompareSweepBaseline() {
  const auto& b = compare_sweep.base;
  mod_key_vanilla = b.vanilla;
  rt_suspended = b.rt_paused;
  renodx::games::detroitbecomehuman::dlss::rt_poc::SetReflectionViewMode(b.view);
  rt_gi = b.rt_gi;
  rt_ao = b.rt_ao;
  rt_shadows = b.rt_shadows;
  ssgi_enabled = b.ssgi;
  sssr_enabled = b.sssr;
  ao_source = b.ao_source;
  cubemap_occlusion = b.cubemap;
  cubemap_contact_hardening = b.hardening;
  ao_color_bounce = b.bounce;
  contact_shadows = b.contact;
  dof_mode = b.dof;
  skin_detail = b.skin_detail;
  skin_softness = b.skin_softness;
  skin_shine = b.skin_shine;
  skin_quality = b.skin_quality;
  skin_color_bleed = b.skin_bleed;
}

void SyncAfterCompareSweepChange() {
  SyncModEffects();  // SSGI, SSSR, AO, RT
  SyncContactShadowSettings();  // contact shadows, coloured bounce
  OnDofSettingsChanged();
}

// Everything off but DGI's look, then the one effect back as set.
void ApplyCompareSweepStep(SweepEffect effect) {
  RestoreCompareSweepBaseline();
  if (effect == SweepEffect::kAll) {
    SyncAfterCompareSweepChange();
    return;
  }
  if (effect == SweepEffect::kVanilla) {
    mod_key_vanilla = true;
    rt_suspended = true;
    SyncAfterCompareSweepChange();
    return;
  }
  const auto& b = compare_sweep.base;
  mod_key_vanilla = false;
  rt_suspended = true;
  renodx::games::detroitbecomehuman::dlss::rt_poc::SetReflectionViewMode(0);
  rt_gi = 0.f;
  rt_ao = 0.f;
  rt_shadows = 0.f;
  ssgi_enabled = 0.f;
  sssr_enabled = 0.f;
  ao_source = 0.f;
  cubemap_occlusion = 0.f;
  cubemap_contact_hardening = 0.f;
  ao_color_bounce = 0.f;
  contact_shadows = 0.f;
  dof_mode = 0.f;
  skin_detail = 0.f;
  skin_softness = 100.f;
  skin_shine = 100.f;
  skin_quality = 0.f;
  skin_color_bleed = 0.f;
  switch (effect) {
    case SweepEffect::kSsgi:     ssgi_enabled = b.ssgi; break;
    case SweepEffect::kSssr:     sssr_enabled = b.sssr; break;
    case SweepEffect::kAo:       ao_source = b.ao_source; break;
    case SweepEffect::kCubemap:  cubemap_occlusion = b.cubemap; cubemap_contact_hardening = b.hardening; break;
    case SweepEffect::kBounce:   ao_color_bounce = b.bounce; break;
    case SweepEffect::kContact:  contact_shadows = b.contact; break;
    case SweepEffect::kDof:      dof_mode = b.dof; break;
    case SweepEffect::kSkin:
      skin_detail = b.skin_detail;
      skin_softness = b.skin_softness;
      skin_shine = b.skin_shine;
      skin_quality = b.skin_quality;
      skin_color_bleed = b.skin_bleed;
      break;
    case SweepEffect::kRtReflections:
      rt_suspended = false;
      renodx::games::detroitbecomehuman::dlss::rt_poc::SetReflectionViewMode(b.view);
      break;
    case SweepEffect::kRtGi:      rt_suspended = false; rt_gi = b.rt_gi; break;
    case SweepEffect::kRtAo:      rt_suspended = false; rt_ao = b.rt_ao; break;
    case SweepEffect::kRtShadows: rt_suspended = false; rt_shadows = b.rt_shadows; break;
    default: break;  // kLookOnly
  }
  SyncAfterCompareSweepChange();
}

[[nodiscard]] bool CompareSweepFileChanged() {
  static std::uint64_t next_check_ms = 0u;
  static FILETIME last_write = {};
  static bool seen = false;
  const std::uint64_t now = GetTickCount64();
  if (now < next_check_ms) return false;
  next_check_ms = now + 500u;
  const auto path = GetModulePath(nullptr).parent_path() / L"dgi-compare-test.txt";
  WIN32_FILE_ATTRIBUTE_DATA attributes = {};
  const bool exists = GetFileAttributesExW(path.c_str(), GetFileExInfoStandard, &attributes) != FALSE;
  if (!seen) {
    // The file as it was at start does not start a sweep; writing or creating it later does.
    seen = true;
    if (exists) last_write = attributes.ftLastWriteTime;
    return false;
  }
  if (!exists || CompareFileTime(&attributes.ftLastWriteTime, &last_write) == 0) return false;
  last_write = attributes.ftLastWriteTime;
  return true;
}

void UpdateCompareSweep(reshade::api::swapchain* swapchain) {
  auto* runtime = tracked_effect_runtime.load(std::memory_order_acquire);
  if (runtime == nullptr || swapchain == nullptr || runtime->get_device() != swapchain->get_device()) return;
  if (runtime->get_hwnd() != nullptr && swapchain->get_hwnd() != nullptr
      && runtime->get_hwnd() != swapchain->get_hwnd()) {
    return;
  }
  namespace rt = renodx::games::detroitbecomehuman::dlss::rt_poc;
  namespace freeze = renodx::games::detroitbecomehuman::dlss::camera_freeze;

  if (compare_sweep.phase == 0) {
    const auto keycode = CompareShotKeycode();
    const bool key = keycode != 0u && runtime->is_key_down(VK_SHIFT) && runtime->is_key_pressed(keycode);
    const bool file = CompareSweepFileChanged();
    if (!key && !file) return;
    if (compare_shot.phase != 0 || rt_compare.phase != 0 || perf_sweep.running) {
      reshade::log::message(reshade::log::level::warning,
                            "Detroit compare sweep: not started, another capture or sweep is running.");
      return;
    }
    compare_sweep.base = CompareSweepBaseline{
        .vanilla = mod_key_vanilla,
        .rt_paused = rt_suspended,
        .view = rt::ReflectionViewMode(),
        .rt_gi = rt_gi,
        .rt_ao = rt_ao,
        .rt_shadows = rt_shadows,
        .ssgi = ssgi_enabled,
        .sssr = sssr_enabled,
        .ao_source = ao_source,
        .cubemap = cubemap_occlusion,
        .hardening = cubemap_contact_hardening,
        .bounce = ao_color_bounce,
        .contact = contact_shadows,
        .dof = dof_mode,
        .skin_detail = skin_detail,
        .skin_softness = skin_softness,
        .skin_shine = skin_shine,
        .skin_quality = skin_quality,
        .skin_bleed = skin_color_bleed,
    };
    const auto& b = compare_sweep.base;
    auto& steps = compare_sweep.steps;
    steps.clear();
    steps.emplace_back(SweepEffect::kVanilla, "Vanilla");
    steps.emplace_back(SweepEffect::kLookOnly, "DGI-look-no-effects");
    if (b.ssgi >= 0.5f) steps.emplace_back(SweepEffect::kSsgi, "SSGI");
    if (b.sssr >= 0.5f) steps.emplace_back(SweepEffect::kSssr, "SSSR-reflections");
    if (b.ao_source >= 0.5f) steps.emplace_back(SweepEffect::kAo, "DGI-AO");
    if (b.cubemap >= 0.5f || b.hardening >= 0.5f) steps.emplace_back(SweepEffect::kCubemap, "Cubemap-occlusion");
    if (b.bounce >= 0.5f) steps.emplace_back(SweepEffect::kBounce, "Coloured-bounce");
    if (b.contact >= 0.5f) steps.emplace_back(SweepEffect::kContact, "Contact-shadows");
    if (SkinFeaturesOn()) steps.emplace_back(SweepEffect::kSkin, "Skin");
    if (b.dof >= 0.5f) steps.emplace_back(SweepEffect::kDof, "Depth-of-field");
    if (rt_enabled >= 0.5f && !b.rt_paused) {
      if (b.view != 0) steps.emplace_back(SweepEffect::kRtReflections, "RT-reflections");
      if (b.rt_gi >= 0.5f) steps.emplace_back(SweepEffect::kRtGi, "RT-GI");
      if (b.rt_ao >= 0.5f) steps.emplace_back(SweepEffect::kRtAo, "RT-AO");
      if (b.rt_shadows >= 0.5f) steps.emplace_back(SweepEffect::kRtShadows, "RT-sun-shadows");
    }
    steps.emplace_back(SweepEffect::kAll, "All-effects");
    ++compare_sweep.set_index;
    compare_sweep.step = 0u;
    compare_sweep.frames_waited = 0u;
    compare_sweep.froze = false;
    if (freeze::g_installed.load(std::memory_order_acquire) && !freeze::g_key_freeze.load(std::memory_order_acquire)
        && !freeze::g_capture_freeze.load(std::memory_order_acquire)) {
      // The camera and (with Pause Time on, as set) the game's time: characters stay where they are.
      freeze::g_capture_freeze.store(true, std::memory_order_release);
      compare_sweep.froze = true;
    }
    ApplyCompareSweepStep(steps[0].first);
    compare_sweep.phase = 1;
    SetCompareShotStatus(std::format("Effect sweep {:02}: {} pictures... hold still.", compare_sweep.set_index,
                                     steps.size()));
    reshade::log::message(
        reshade::log::level::info,
        std::format("Detroit compare sweep: set {:02} started ({}, {} steps, camera {}).", compare_sweep.set_index,
                    key ? "key" : "dgi-compare-test.txt", steps.size(),
                    compare_sweep.froze ? "frozen" : "NOT frozen by the sweep (Camera Freeze missing or already held)")
            .c_str());
    return;
  }

  if (++compare_sweep.frames_waited < kCompareSweepSettleFrames) return;
  const auto file_name = std::format("Sweep-{:02}-{:02}-{}", compare_sweep.set_index, compare_sweep.step + 1u,
                                     compare_sweep.steps[compare_sweep.step].second);
  runtime->save_screenshot(file_name.c_str());
  reshade::log::message(reshade::log::level::info,
                        std::format("Detroit compare sweep: saved {} ({} of {}).", file_name, compare_sweep.step + 1u,
                                    compare_sweep.steps.size())
                            .c_str());
  ++compare_sweep.step;
  compare_sweep.frames_waited = 0u;
  if (compare_sweep.step < compare_sweep.steps.size()) {
    ApplyCompareSweepStep(compare_sweep.steps[compare_sweep.step].first);
    return;
  }
  RestoreCompareSweepBaseline();
  SyncAfterCompareSweepChange();
  if (compare_sweep.froze) freeze::g_capture_freeze.store(false, std::memory_order_release);
  compare_sweep.phase = 0;
  SetCompareShotStatus(std::format("Effect sweep {:02} saved ({} pictures) to the ReShade screenshot folder.",
                                   compare_sweep.set_index, compare_sweep.steps.size()));
  reshade::log::message(
      reshade::log::level::info,
      std::format("Detroit compare sweep: set {:02} done, settings back as set.", compare_sweep.set_index).c_str());
}
#endif

#ifdef DETROIT_RT_POC
// One F7 press takes every picture needed to compare (hold still ~5 s): ray traced with everything
// on, then with one part off at a time (the aimed cubemap, the colour memory, the ghost scenery),
// then screen-space, then the why map; each after kRtCompareSettleFrames. Afterwards the view and
// the live switches go back to what they were. Files end "RT-03-1-RayTraced", "-2-RayTracedNoAim",
// "-3-RayTracedNoMemory", "-4-RayTracedNoGhosts", "-5-ScreenSpace", "-6-WhyMap" (same set number).
// The why map is the RT reflection pass's own debug view 3 in the ray-traced view, with its
// denoiser off so neighbouring outcomes are not blended. It is last so the denoiser's restart and
// the debug colours do not touch the comparison shots. The RT pass's colour memory is not filled
// during a set and for kRtCompareCacheResetDelay presents after it (it keeps what it had: several
// sets can be taken in a row); DGI's reflection cache (SSSR, when on) is cleared after a why map.
struct RtCompareShot {
  int view;  // rt_poc view: 0 screen-space (SSSR, or the game's when SSSR is off), 1 split, 2 ray traced
  bool why;  // the RT pass's why map, its denoiser off
  bool aim;     // cubemap aiming (RtPocAim=1)
  bool memory;  // colour memory lookups (RtPocMemory=1)
  bool ghosts;  // ghost scenery (RtPocGhosts=1)
  bool unflagged;  // surfaces the game does not mark for reflections (the menu's "Reflect on All Shiny
                   // Surfaces", RtPocUnflagged; false = off for this shot)
  bool sharp;      // sharp colour memory lookups (RtPocMemorySharp; false = the order before Dec 1 test 2)
  bool through;    // look past characters the trace cannot colour (RtPocSeeThrough; false = as before)
  bool old_cells;  // colour memory at the cell size before Dec 1 (3 cm x 2^level instead of 1.5 cm)
  bool objects;    // object colours where the memory has none (RtPocObjectColour; false = as before)
  bool holes;      // step through see-through hits (RtPocHoleHops; false = solid, as before)
  bool cap;        // highlight cap on rough surfaces (RtPocHighlightCap; false = none, as before)
  bool budget;     // ghost budget by importance (RtPocGhostBudget; false = every ghost, as before)
  bool near_rule;  // ignore hits within 5 cm of a ray's start (RtPocNearIgnoreCm; false = as before)
  bool surface;    // surface colours per triangle group (RtPocSurfaceColour; false = as before)
  bool distance_map;  // sky and distance map for rays that hit nothing (RtPocDistanceMap; false = as before)
  bool long_rays;     // rays reach 2.5 x as far (a test only; false = as always)
  bool keep_copies;   // keep same-spot copies (RtPocGhostCopies=0 for this shot; false = the ini's choice)
  const char* name;
  bool no_brdf = false;  // Dec 10 2026: hits without the game's BRDF (brdf=0 for this shot; false = the ini's choice)
};
// Dec 1 test 2: the "no aim" shot gave way to the old memory / old characters shots (aiming is off at
// startup by default, RtPocAim=0, so that shot equalled the first one). Dec 1 test 4: "old memory"
// (no visible difference) became "old cells", "no unflagged" (no difference) became "no object colours".
// Source check (Dec 1): "old cells" (small gain only) and "old characters" (looking past characters
// works) gave way to "no see-through" and "no highlight cap", the two new trace rules. Source-check test
// (no visible difference from those two, the per-shot GPU times put ~5.3 ms on the remembered scenery):
// "no ghost budget" (what the budget saves) and "near hits" (URTI's 5 cm rule off). Budget test (it saved
// nothing; off by default now): "no ghost budget" gave way to "no surface colours" (off-screen work).
// Off-screen work 2: "near hits" (no visible change) and "no object colours" (now after the surface
// colours) gave way to "long rays" (range x 2.5, a test) and "no distance map". Cost-limit test (the limit
// is off by default now, so "no ghost budget" equals the first shot): it gave way to "no same-spot copies".
// Copies-by-box test (copies are left out by default now): it became "with same-spot copies".
constexpr std::array<RtCompareShot, kRtCompareShots> kRtCompareShotList = {{
    {2, false, true, true, true, true, true, true, false, true, true, true, true, true, true, true, false, false,
     "RayTraced"},
    {2, false, true, true, true, true, true, true, false, true, true, true, true, true, false, true, false, false,
     "RayTracedNoSurfaceColours"},
    // Dec 10 2026: "with same-spot copies" (settled: copies stay out) gave way to "no BRDF" (RtPocBrdf's A/B).
    {2, false, true, true, true, true, true, true, false, true, true, true, true, true, true, true, false, false,
     "RayTracedNoBrdf", true},
    {2, false, true, true, true, true, true, true, false, true, true, true, true, true, true, false, false, false,
     "RayTracedNoDistanceMap"},
    {2, false, true, false, true, true, true, true, false, true, true, true, true, true, true, true, false, false,
     "RayTracedNoMemory"},
    {2, false, true, true, false, true, true, true, false, true, true, true, true, true, true, true, false, false,
     "RayTracedNoGhosts"},
    {0, false, true, true, true, true, true, true, false, true, true, true, true, true, true, true, false, false,
     "ScreenSpace"},
    {2, true, true, true, true, true, true, true, false, true, true, true, true, true, true, true, false, false,
     "WhyMap"},
}};

void ApplyRtCompareShot(const RtCompareShot& shot) {
  namespace rt = renodx::games::detroitbecomehuman::dlss::rt_poc;
  rt::SetReflectionViewMode(shot.view);
  rt::SetReflectionAim(shot.aim);
  rt::SetReflectionMemoryLive(shot.memory);
  rt::SetReflectionGhostsLive(shot.ghosts);
  rt::SetReflectionOption(rt::ReflectionOption::kUnflagged, shot.unflagged ? rt_unflagged : 0.f);
  rt::SetReflectionMemorySharpLive(shot.sharp);
  rt::SetReflectionSeeThroughLive(shot.through);
  rt::SetReflectionOldCellsLive(shot.old_cells);
  rt::SetReflectionObjectColoursLive(shot.objects);
  rt::SetReflectionHolesLive(shot.holes);
  rt::SetReflectionCapLive(shot.cap);
  rt::SetReflectionGhostBudgetLive(shot.budget);
  rt::SetReflectionNearIgnoreLive(shot.near_rule);
  rt::SetReflectionSurfaceColoursLive(shot.surface);
  rt::SetReflectionDistanceMapLive(shot.distance_map);
  rt::SetReflectionLongRaysLive(shot.long_rays);
  rt::SetReflectionGhostCopiesKeepLive(shot.keep_copies);
  rt::SetReflectionDebugView(shot.why ? 3 : 0);
  rt::SetReflectionDenoiseLive(!shot.why);
  rt::SetReflectionBrdfLive(shot.no_brdf ? 0 : -1, 0);
}

// Ends a set (finished or cancelled): the RT pass's settings come back; the colour memory's fill
// resumes kRtCompareCacheResetDelay presents later (and after a why map DGI's reflection cache is
// cleared then).
void EndRtCompareSet(bool why_was_on) {
  namespace rt = renodx::games::detroitbecomehuman::dlss::rt_poc;
  rt::SetReflectionBrdfLive(-1, 0);
  rt::SetReflectionAim(true);
  rt::SetReflectionMemoryLive(true);
  rt::SetReflectionGhostsLive(true);
  rt::SetReflectionMemorySharpLive(true);
  rt::SetReflectionSeeThroughLive(true);
  rt::SetReflectionOldCellsLive(false);
  rt::SetReflectionObjectColoursLive(true);
  rt::SetReflectionHolesLive(true);
  rt::SetReflectionCapLive(true);
  rt::SetReflectionGhostBudgetLive(true);
  rt::SetReflectionNearIgnoreLive(true);
  rt::SetReflectionSurfaceColoursLive(true);
  rt::SetReflectionDistanceMapLive(true);
  rt::SetReflectionLongRaysLive(false);
  rt::SetReflectionGhostCopiesKeepLive(false);
  rt::SetReflectionDebugView(0);
  rt::SetReflectionDenoiseLive(true);
  rt::SetShotTimingLabel(0);
  SyncSssrSettings();
  SyncRtSettings();  // the menu's values again (the "no unflagged" shot changed one)
  rt_compare.phase = 0;
  rt_compare.frames_waited = 0u;
  rt_compare.reset_frames_left = kRtCompareCacheResetDelay;
  rt_compare.reset_sssr_cache = why_was_on;
}

void UpdateRtCompareShot(reshade::api::swapchain* swapchain) {
  namespace rt = renodx::games::detroitbecomehuman::dlss::rt_poc;
  namespace sssr = renodx::games::detroitbecomehuman::dlss::sssr;
  if (!rt::ReflectionsWanted()) return;
  if (rt_compare.reset_frames_left > 0u && --rt_compare.reset_frames_left == 0u) {
    rt::SetReflectionMemoryFillLive(true);
    if (rt_compare.reset_sssr_cache) sssr::g_cache_reset_request.store(true, std::memory_order_release);
    rt_compare.reset_sssr_cache = false;
    reshade::log::message(reshade::log::level::info,
                          "Detroit RT compare: the colour memory is filled again (it was kept during the set).");
  }
  auto* runtime = tracked_effect_runtime.load(std::memory_order_acquire);
  if (runtime == nullptr || swapchain == nullptr
      || runtime->get_device() != swapchain->get_device()) {
    return;
  }
  if (runtime->get_hwnd() != nullptr && swapchain->get_hwnd() != nullptr
      && runtime->get_hwnd() != swapchain->get_hwnd()) {
    return;
  }
  if (rt_compare.phase == 0) {
    // Not during F9's pair, nor in the few frames after a set (the memory fill is still held).
    if (compare_shot.phase != 0 || ao_compare.phase != 0 || shadow_compare.phase != 0 || rt_compare.reset_frames_left > 0u
        || rt_label < 0.5f || !runtime->is_key_pressed(VK_F7)) {
      return;
    }
    ++rt_compare.set_index;
    rt_compare.cancelled = false;
    rt_compare.original_view = rt::ReflectionViewMode();
    rt::SetReflectionMemoryFillLive(false);  // until a few frames after the set
    ApplyRtCompareShot(kRtCompareShotList[0]);
    rt::SetShotTimingLabel(1);  // GPU time per shot, logged with the set
    rt_compare.frames_waited = 0u;
    rt_compare.phase = 1;
    reshade::log::message(
        reshade::log::level::info,
        std::format("Detroit RT compare: set {:02} started (F7).", rt_compare.set_index).c_str());
    return;
  }
  const auto shot = static_cast<std::size_t>(std::clamp(rt_compare.phase, 1, kRtCompareShots) - 1);
  // F8 changed the view during the shot: stop the set (no file under a wrong name) and keep the
  // view chosen with F8.
  if (rt::ReflectionViewMode() != kRtCompareShotList[shot].view) {
    EndRtCompareSet(kRtCompareShotList[shot].why);
    rt_compare.cancelled = true;
    rt_compare.saved_at = std::chrono::steady_clock::now();
    reshade::log::message(
        reshade::log::level::info,
        std::format("Detroit RT compare: set {:02} cancelled at shot {} (the view was changed with F8).",
                    rt_compare.set_index, shot + 1u)
            .c_str());
    return;
  }
  if (++rt_compare.frames_waited < kRtCompareSettleFrames) return;
  runtime->save_screenshot(std::format("RT-{:02}-{}-{}", rt_compare.set_index, shot + 1u,
                                       kRtCompareShotList[shot].name)
                               .c_str());
  rt_compare.frames_waited = 0u;
  if (shot + 1u < kRtCompareShotList.size()) {
    ApplyRtCompareShot(kRtCompareShotList[shot + 1u]);
    rt::SetShotTimingLabel(static_cast<int>(shot) + 2);
    ++rt_compare.phase;
    return;
  }
  rt::SetReflectionViewMode(rt_compare.original_view);
  EndRtCompareSet(kRtCompareShotList[shot].why);
  rt_compare.saved_at = std::chrono::steady_clock::now();
  reshade::log::message(
      reshade::log::level::info,
      std::format("Detroit RT compare: saved set {:02} (ray traced, no surface colours, no BRDF, no distance map, no memory, no ghosts, "
                  "screen-space, why map).",
                  rt_compare.set_index).c_str());
  // What each part costs: the reflection pass's GPU time (scene update + trace; the colour memory is
  // not filled during a set) per shot. Screen-space: DGI's SSSR trace when it is on, none for the game's.
  std::array<double, kRtCompareShots> shot_ms = {};
  std::array<std::uint32_t, kRtCompareShots> shot_samples = {};
  rt::TakeShotTimings(shot_ms.data(), shot_samples.data(), kRtCompareShots);
  std::string timings;
  for (int i = 0; i < kRtCompareShots; ++i) {
    timings += std::format("{}{} ", i == 0 ? "" : ", ", kRtCompareShotList[static_cast<std::size_t>(i)].name);
    timings += shot_samples[static_cast<std::size_t>(i)] == 0u
                   ? std::string("-")
                   : std::format("{:.2f} ms ({} frames)", shot_ms[static_cast<std::size_t>(i)],
                                 shot_samples[static_cast<std::size_t>(i)]);
  }
  reshade::log::message(
      reshade::log::level::info,
      std::format("Detroit RT compare: set {:02} GPU time per shot: {}.", rt_compare.set_index, timings).c_str());
}

void ApplyAoCompareShot(const AoCompareShot& shot) {
  namespace xegtao = renodx::games::detroitbecomehuman::dlss::xegtao;
  xegtao::g_enabled.store(shot.enabled && ModEffectsOn(), std::memory_order_relaxed);
  xegtao::g_method.store(shot.method, std::memory_order_relaxed);
  xegtao::g_debug_view.store(shot.debug_view, std::memory_order_relaxed);
  xegtao::g_rtao_test_mask.store(shot.test_mask, std::memory_order_relaxed);
  xegtao::g_rtao_rays_live.store(shot.rays, std::memory_order_relaxed);
  xegtao::g_rtao_history_live.store(shot.history, std::memory_order_relaxed);
  renodx::games::detroitbecomehuman::dlss::rt_poc::SetReflectionGhostsLive(shot.ghosts);
  xegtao::g_gpu_time_ms.store(0.f, std::memory_order_relaxed);  // this shot's own smoothed time
  ao_compare.frame_sum_ms = 0.0;
  ao_compare.frame_samples = 0u;
}

void ApplyShadowCompareShot(const ShadowCompareShot& shot) {
  namespace contact = renodx::games::detroitbecomehuman::dlss::contact;
  renodx::games::detroitbecomehuman::dlss::rt_poc::SetShadowsLive(shot.rt);
  renodx::games::detroitbecomehuman::dlss::rt_poc::SetGameNormalsLive(shot.normals);
  contact::g_enabled.store(shot.bend && ModEffectsOn(), std::memory_order_relaxed);
  contact::g_debug_view.store(shot.debug, std::memory_order_relaxed);
  shadow_compare.frame_sum_ms = 0.0;
  shadow_compare.frame_samples = 0u;
}

void UpdateShadowCompareShot(reshade::api::swapchain* swapchain) {
  namespace rt = renodx::games::detroitbecomehuman::dlss::rt_poc;
  if (!rt::ReflectionsWanted()) return;
  auto* runtime = tracked_effect_runtime.load(std::memory_order_acquire);
  if (runtime == nullptr || swapchain == nullptr || runtime->get_device() != swapchain->get_device()) return;
  if (runtime->get_hwnd() != nullptr && swapchain->get_hwnd() != nullptr
      && runtime->get_hwnd() != swapchain->get_hwnd()) {
    return;
  }
  if (shadow_compare.phase == 0) {
    if (compare_shot.phase != 0 || rt_compare.phase != 0 || ao_compare.phase != 0 || gi_compare.phase != 0
        || rt_label < 0.5f || !runtime->is_key_pressed(VK_F4)) {
      return;
    }
    ++shadow_compare.set_index;
    shadow_compare.frame_ms = {};
    ApplyShadowCompareShot(kShadowCompareShotList[0]);
    shadow_compare.frames_waited = 0u;
    shadow_compare.phase = 1;
    reshade::log::message(
        reshade::log::level::info,
        std::format("Detroit RT shadow compare: set {:02} started (F4).", shadow_compare.set_index).c_str());
    return;
  }
  const auto shot = static_cast<std::size_t>(
      std::clamp(shadow_compare.phase, 1, static_cast<int>(kShadowCompareShotList.size())) - 1);
  {
    const auto now = std::chrono::steady_clock::now();
    if (shadow_compare.frames_waited + 12u >= kRtCompareSettleFrames && shadow_compare.frames_waited > 0u) {
      shadow_compare.frame_sum_ms +=
          std::chrono::duration<double, std::milli>(now - shadow_compare.last_present).count();
      ++shadow_compare.frame_samples;
    }
    shadow_compare.last_present = now;
  }
  if (++shadow_compare.frames_waited < kRtCompareSettleFrames) return;
  shadow_compare.frame_ms[shot] =
      shadow_compare.frame_samples != 0u
          ? static_cast<float>(shadow_compare.frame_sum_ms / shadow_compare.frame_samples)
          : 0.f;
  runtime->save_screenshot(
      std::format("SH-{:02}-{}-{}", shadow_compare.set_index, shot + 1u, kShadowCompareShotList[shot].name).c_str());
  shadow_compare.frames_waited = 0u;
  if (shot + 1u < kShadowCompareShotList.size()) {
    ApplyShadowCompareShot(kShadowCompareShotList[shot + 1u]);
    ++shadow_compare.phase;
    return;
  }
  rt::SetShadowsLive(-1);
  rt::SetGameNormalsLive(-1);  // before the Sync, which sets the window's value (code review, Dec 2)
  SyncRtSettings();  // the RT test switches (Dec 2 pm)
  SyncContactShadowSettings();  // the menu's contact-shadow settings again
  shadow_compare.phase = 0;
  std::string timings;
  for (std::size_t i = 0u; i < kShadowCompareShotList.size(); ++i) {
    timings += std::format("{}{} {:.1f} ms", i == 0u ? "" : ", ", kShadowCompareShotList[i].name,
                           shadow_compare.frame_ms[i]);
  }
  reshade::log::message(
      reshade::log::level::info,
      std::format("Detroit RT shadow compare: saved set {:02} ({} shots); frame time per shot: {}.",
                  shadow_compare.set_index, kShadowCompareShotList.size(), timings)
          .c_str());
}

void ApplyGiCompareShot(const GiCompareShot& shot) {
  namespace ssgi = renodx::games::detroitbecomehuman::dlss::ssgi;
  renodx::games::detroitbecomehuman::dlss::rt_poc::SetGiLive(shot.rt);
  renodx::games::detroitbecomehuman::dlss::rt_poc::SetGameNormalsLive(shot.normals);
  renodx::games::detroitbecomehuman::dlss::albedo_probe::SetUseGameAlbedoLive(shot.albedo);
  renodx::games::detroitbecomehuman::dlss::rt_poc::SetGiDenoiseLive(shot.denoise);
  if (shot.svgf >= 0) ssgi::g_svgf.store(shot.svgf != 0, std::memory_order_relaxed);
  renodx::games::detroitbecomehuman::dlss::rt_poc::SetGiSvgfLive(shot.svgf >= 0 ? shot.svgf : (rt_gi_svgf >= 0.5f ? 1 : 0));
  // RT GI has its own view now (RT settings window): bounce light only / albedo / albedo source.
  renodx::games::detroitbecomehuman::dlss::rt_poc::SetGiComposite(
      rt_gi_intensity * 0.01f, rt_gi_fade, rt_gi_bounce_limit * 0.01f,
      shot.debug == 1 ? 1 : (shot.debug == 6 ? 2 : (shot.debug == 7 ? 3 : 0)));
  ssgi::g_enabled.store(shot.ssgi && ModEffectsOn(), std::memory_order_relaxed);
  ssgi::g_debug_view.store(shot.debug, std::memory_order_relaxed);
  gi_compare.frame_sum_ms = 0.0;
  gi_compare.frame_samples = 0u;
}

void UpdateGiCompareShot(reshade::api::swapchain* swapchain) {
  namespace rt = renodx::games::detroitbecomehuman::dlss::rt_poc;
  if (!rt::ReflectionsWanted() || !rt::GiAvailable()) return;
  auto* runtime = tracked_effect_runtime.load(std::memory_order_acquire);
  if (runtime == nullptr || swapchain == nullptr || runtime->get_device() != swapchain->get_device()) return;
  if (runtime->get_hwnd() != nullptr && swapchain->get_hwnd() != nullptr
      && runtime->get_hwnd() != swapchain->get_hwnd()) {
    return;
  }
  if (gi_compare.phase == 0) {
    if (compare_shot.phase != 0 || rt_compare.phase != 0 || ao_compare.phase != 0 || shadow_compare.phase != 0
        || specocc_compare.phase != 0 || rt_label < 0.5f || !runtime->is_key_pressed(VK_F2)) {
      return;
    }
    ++gi_compare.set_index;
    gi_compare.frame_ms = {};
    ApplyGiCompareShot(kGiCompareShotList[0]);
    gi_compare.frames_waited = 0u;
    gi_compare.phase = 1;
    reshade::log::message(
        reshade::log::level::info,
        std::format("Detroit RT GI compare: set {:02} started (F2).", gi_compare.set_index).c_str());
    return;
  }
  const auto shot = static_cast<std::size_t>(
      std::clamp(gi_compare.phase, 1, static_cast<int>(kGiCompareShotList.size())) - 1);
  {
    const auto now = std::chrono::steady_clock::now();
    if (gi_compare.frames_waited + 12u >= kGiCompareSettleFrames && gi_compare.frames_waited > 0u) {
      gi_compare.frame_sum_ms += std::chrono::duration<double, std::milli>(now - gi_compare.last_present).count();
      ++gi_compare.frame_samples;
    }
    gi_compare.last_present = now;
  }
  if (++gi_compare.frames_waited < kGiCompareSettleFrames) return;
  gi_compare.frame_ms[shot] =
      gi_compare.frame_samples != 0u ? static_cast<float>(gi_compare.frame_sum_ms / gi_compare.frame_samples) : 0.f;
  runtime->save_screenshot(
      std::format("GI-{:02}-{}-{}", gi_compare.set_index, shot + 1u, kGiCompareShotList[shot].name).c_str());
  gi_compare.frames_waited = 0u;
  if (shot + 1u < kGiCompareShotList.size()) {
    ApplyGiCompareShot(kGiCompareShotList[shot + 1u]);
    ++gi_compare.phase;
    return;
  }
  rt::SetGiLive(-1);
  rt::SetGameNormalsLive(-1);
  renodx::games::detroitbecomehuman::dlss::albedo_probe::SetUseGameAlbedoLive(-1);
  rt::SetGiDenoiseLive(-1);
  rt::SetGiSvgfLive(-1);
  SyncSsgiSettings();  // the menu's SSGI settings again (SVGF too)
  SyncRtSettings();    // and the RT test switches
  gi_compare.phase = 0;
  std::string timings;
  for (std::size_t i = 0u; i < kGiCompareShotList.size(); ++i) {
    timings += std::format("{}{} {:.1f} ms", i == 0u ? "" : ", ", kGiCompareShotList[i].name, gi_compare.frame_ms[i]);
  }
  reshade::log::message(
      reshade::log::level::info,
      std::format("Detroit RT GI compare: saved set {:02} ({} shots); frame time per shot: {}.", gi_compare.set_index,
                  kGiCompareShotList.size(), timings)
          .c_str());
}

void UpdateSpecOccCompareShot(reshade::api::swapchain* swapchain) {
  namespace rt = renodx::games::detroitbecomehuman::dlss::rt_poc;
  if (!rt::ReflectionsWanted()) return;
  auto* runtime = tracked_effect_runtime.load(std::memory_order_acquire);
  if (runtime == nullptr || swapchain == nullptr || runtime->get_device() != swapchain->get_device()) return;
  if (runtime->get_hwnd() != nullptr && swapchain->get_hwnd() != nullptr
      && runtime->get_hwnd() != swapchain->get_hwnd()) {
    return;
  }
  if (specocc_compare.phase == 0) {
    if (compare_shot.phase != 0 || rt_compare.phase != 0 || ao_compare.phase != 0 || shadow_compare.phase != 0
        || gi_compare.phase != 0 || rt_label < 0.5f || !runtime->is_key_pressed(VK_F3)) {
      return;
    }
    ++specocc_compare.set_index;
    rt::SetSpecularOcclusionLive(kSpecOccShotList[0].mode);
    specocc_compare.frames_waited = 0u;
    specocc_compare.phase = 1;
    reshade::log::message(
        reshade::log::level::info,
        std::format("Detroit RT specular occlusion compare: set {:02} started (F3).", specocc_compare.set_index)
            .c_str());
    return;
  }
  const auto shot = static_cast<std::size_t>(
      std::clamp(specocc_compare.phase, 1, static_cast<int>(kSpecOccShotList.size())) - 1);
  if (++specocc_compare.frames_waited < kRtCompareSettleFrames) return;
  runtime->save_screenshot(
      std::format("SO-{:02}-{}-{}", specocc_compare.set_index, shot + 1u, kSpecOccShotList[shot].name).c_str());
  specocc_compare.frames_waited = 0u;
  if (shot + 1u < kSpecOccShotList.size()) {
    rt::SetSpecularOcclusionLive(kSpecOccShotList[shot + 1u].mode);
    ++specocc_compare.phase;
    return;
  }
  rt::SetSpecularOcclusionLive(-1);
  SyncRtSettings();  // the RT settings window's values again (Dec 2 pm)
  specocc_compare.phase = 0;
  reshade::log::message(
      reshade::log::level::info,
      std::format("Detroit RT specular occlusion compare: saved set {:02}.", specocc_compare.set_index).c_str());
}

void UpdateAoCompareShot(reshade::api::swapchain* swapchain) {
  namespace rt = renodx::games::detroitbecomehuman::dlss::rt_poc;
  namespace xegtao = renodx::games::detroitbecomehuman::dlss::xegtao;
  if (!rt::ReflectionsWanted()) return;
  auto* runtime = tracked_effect_runtime.load(std::memory_order_acquire);
  if (runtime == nullptr || swapchain == nullptr || runtime->get_device() != swapchain->get_device()) return;
  if (runtime->get_hwnd() != nullptr && swapchain->get_hwnd() != nullptr
      && runtime->get_hwnd() != swapchain->get_hwnd()) {
    return;
  }
  if (ao_compare.phase == 0) {
    if (compare_shot.phase != 0 || rt_compare.phase != 0 || shadow_compare.phase != 0
        || rt_label < 0.5f || !runtime->is_key_pressed(VK_F5)) {
      return;
    }
    ++ao_compare.set_index;
    ao_compare.gpu_ms = {};
    ApplyAoCompareShot(kAoCompareShotList[0]);
    ao_compare.frames_waited = 0u;
    ao_compare.phase = 1;
    reshade::log::message(reshade::log::level::info,
                          std::format("Detroit RTAO compare: set {:02} started (F5).", ao_compare.set_index).c_str());
    return;
  }
  const auto shot = static_cast<std::size_t>(
      std::clamp(ao_compare.phase, 1, static_cast<int>(kAoCompareShotList.size())) - 1);
  {
    // The frame time over the shot's last 12 frames (the history has settled by then).
    const auto now = std::chrono::steady_clock::now();
    if (ao_compare.frames_waited + 12u >= kRtCompareSettleFrames && ao_compare.frames_waited > 0u) {
      ao_compare.frame_sum_ms += std::chrono::duration<double, std::milli>(now - ao_compare.last_present).count();
      ++ao_compare.frame_samples;
    }
    ao_compare.last_present = now;
  }
  if (++ao_compare.frames_waited < kRtCompareSettleFrames) return;
  ao_compare.gpu_ms[shot] = xegtao::g_gpu_time_ms.load(std::memory_order_relaxed);
  ao_compare.frame_ms[shot] = ao_compare.frame_samples != 0u
                                  ? static_cast<float>(ao_compare.frame_sum_ms / ao_compare.frame_samples)
                                  : 0.f;
  runtime->save_screenshot(
      std::format("AO-{:02}-{}-{}", ao_compare.set_index, shot + 1u, kAoCompareShotList[shot].name).c_str());
  ao_compare.frames_waited = 0u;
  if (shot + 1u < kAoCompareShotList.size()) {
    ApplyAoCompareShot(kAoCompareShotList[shot + 1u]);
    ++ao_compare.phase;
    return;
  }
  // The test's live values go back first, then the menu's and the RT window's values are pushed (code review,
  // Dec 2: the resets ran after the Sync and undid the RT window's RTAO history choice).
  xegtao::g_rtao_test_mask.store(0, std::memory_order_relaxed);
  xegtao::g_rtao_rays_live.store(0, std::memory_order_relaxed);
  xegtao::g_rtao_history_live.store(-1, std::memory_order_relaxed);
  rt::SetReflectionGhostsLive(true);
  SyncXegtaoSettings();  // the menu's AO settings again
  ao_compare.phase = 0;
  std::string timings;
  for (std::size_t i = 0u; i < kAoCompareShotList.size(); ++i) {
    timings += std::format("{}{} {:.2f} ms (frame {:.1f} ms)", i == 0u ? "" : ", ", kAoCompareShotList[i].name,
                           ao_compare.gpu_ms[i], ao_compare.frame_ms[i]);
  }
  reshade::log::message(
      reshade::log::level::info,
      std::format("Detroit RTAO compare: saved set {:02} ({} shots); AO pass GPU time per shot (trace + history + "
                  "denoise, smoothed; 0 = the game's) and frame time: {}.",
                  ao_compare.set_index, kAoCompareShotList.size(), timings)
          .c_str());
}

// A small label at the top left, drawn every frame (not in screenshots): the view, the keys
// and the live trace time.
void OnRtPocOverlay(reshade::api::effect_runtime* runtime) {
  namespace rt = renodx::games::detroitbecomehuman::dlss::rt_poc;
  if (!rt::ReflectionsWanted() || !rt::ReflectionLabel()) return;
  auto* tracked = tracked_effect_runtime.load(std::memory_order_acquire);
  if (tracked != nullptr && runtime != tracked) return;
  const int view = rt::ReflectionViewMode();
  // The screen-space side is DGI's SSSR when it is on, else the game's own reflections.
  const bool sssr_on = renodx::games::detroitbecomehuman::dlss::sssr::g_replace.load(std::memory_order_relaxed);
  const char* view_text = view == 0   ? (sssr_on ? "screen-space everywhere: DGI SSSR (ray tracing off)"
                                                 : "screen-space everywhere: the game's (ray tracing off)")
                          : view == 2 ? "ray traced everywhere"
                                      : (sssr_on ? "split: left DGI SSSR | right ray traced"
                                                 : "split: left the game's | right ray traced");
  const std::uint32_t mask = rt::ReflectionRayMask();
  const char* mask_text = mask == 0xFFu   ? "everything"
                          : mask == 0x01u ? "static meshes only"
                          : mask == 0x02u ? "moving meshes only"
                                          : "nothing";
  const auto live = rt::LiveTrace();
  std::string shots;
  if (rt_compare.phase != 0) {
    shots = std::format("F7 PICTURES {:02}: {} of {} ... HOLD STILL", rt_compare.set_index, rt_compare.phase,
                        kRtCompareShots);
  } else if (rt_compare.set_index != 0u
             && std::chrono::steady_clock::now() - rt_compare.saved_at < std::chrono::seconds(4)) {
    shots = rt_compare.cancelled
                ? std::format("F7 comparison set {:02} stopped (F8 pressed)", rt_compare.set_index)
                : std::format("F7 pictures {:02} SAVED - you can move again", rt_compare.set_index);
  } else {
    shots = "F7 = take comparison pictures here (stand still about 8 s)";
  }
  constexpr ImGuiWindowFlags kFlags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize
                                      | ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoFocusOnAppearing
                                      | ImGuiWindowFlags_NoNav | ImGuiWindowFlags_NoInputs;
  ImGui::SetNextWindowPos(ImVec2(12.f, 12.f), ImGuiCond_Always, ImVec2(0.f, 0.f));
  ImGui::SetNextWindowBgAlpha(0.6f);
  if (ImGui::Begin("##DGIRtTest", nullptr, kFlags)) {
    ImGui::Text("RT test   F8 view: %s", view_text);
    ImGui::Text("F10 test step %d of %d: %s", rt::ReflectionTestStep() + 1, rt::kReflectionTestSteps,
                rt::ReflectionTestStepText(rt::ReflectionTestStep()));
    ImGui::Text("Reflection trace %.1f ms (peak %.1f)   slow frames since the view changed: %llu",
                live.average_ms, live.peak_ms, static_cast<unsigned long long>(live.slow_frames));
    ImGui::Text("%s   F6 rays hit: %s   Cubemap aiming: %s   Colour memory: %s", shots.c_str(), mask_text,
                rt::ReflectionAimEnabled() ? "on" : "off",
                !rt::ReflectionMemoryEnabled() ? "off (RtPocMemory=0)"
                : rt::ReflectionMemoryLookups() ? "on" : "not used (F7 shot)");
    ImGui::Text("RT pass (own settings): %d rays, intensity %.0f%%, unflagged surfaces %s, denoiser %s   "
                "DGI SSSR: %s%s",
                rt::ReflectionRays(), rt::ReflectionIntensity() * 100.f, rt::ReflectionUnflagged() ? "on" : "off",
                rt::ReflectionDenoise() ? "on" : "off", sssr_on ? "on" : "off",
                ModEffectsOn() ? "" : "   (mod effects off: no RT pass)");
    {
      // RTAO test (Dec 2): the AO in use and the F5 set.
      namespace xegtao = renodx::games::detroitbecomehuman::dlss::xegtao;
      constexpr std::array<const char*, 4> kAoNames = {"XeGTAO", "CORTAO", "GT-VBAO", "RTAO"};
      const int method = std::clamp(xegtao::g_method.load(std::memory_order_relaxed), 0, 3);
      const bool ao_on = xegtao::g_enabled.load(std::memory_order_relaxed);
      std::string ao_shots = ao_compare.phase != 0
                                 ? std::format("F5 AO PICTURES {:02}: {} of {} ... HOLD STILL", ao_compare.set_index,
                                               ao_compare.phase, kAoCompareShotList.size())
                                 : shadow_compare.phase != 0
                                     ? std::format("F4 SHADOW PICTURES {:02}: {} of {} ... HOLD STILL",
                                                   shadow_compare.set_index, shadow_compare.phase,
                                                   kShadowCompareShotList.size())
                                     : gi_compare.phase != 0
                                         ? std::format("F2 GI PICTURES {:02}: {} of {} ... HOLD STILL",
                                                       gi_compare.set_index, gi_compare.phase,
                                                       kGiCompareShotList.size())
                                         : std::string("F5 = AO, F4 = RT shadows, F3 = specular occlusion, F2 = RT GI "
                                                       "pictures (stand still ~10 s)");
      // RTAO history (Dec 2): on = 1 ray per pixel + a history over frames.
      const int history_live = xegtao::g_rtao_history_live.load(std::memory_order_relaxed);
      const bool history_on = history_live >= 0 ? history_live == 1 : rt::AoHistoryEnabled();
      const char* history_text = !ao_on || method != 3 ? "" : history_on ? " + history" : " (no history)";
      ImGui::Text("AO: %s%s (%s, %.1f ms)   %s",
                  ao_on ? kAoNames[static_cast<std::size_t>(method)] : "the game's HBAO", history_text,
                  xegtao::StatusText(static_cast<xegtao::Status>(xegtao::g_status.load(std::memory_order_relaxed)),
                                     static_cast<xegtao::FallbackReason>(
                                         xegtao::g_fallback_reason.load(std::memory_order_relaxed))),
                  xegtao::g_gpu_time_ms.load(std::memory_order_relaxed), ao_shots.c_str());
    }
  }
  ImGui::End();
}
#endif

void OnDestroySwapchain(reshade::api::swapchain* swapchain, bool resize) {
  auto* expected = swapchain;
  if (!tracked_swapchain.compare_exchange_strong(
          expected, nullptr, std::memory_order_acq_rel)) {
    return;
  }
  output_width.store(0u, std::memory_order_relaxed);
  output_height.store(0u, std::memory_order_relaxed);

  if constexpr (!kEffectsAddon) {
    peak_brightness_refresh.Reset();
    detected_output_desc.reset();
    detected_peak_nits.reset();
    peak_brightness_refresh_requested.store(true, std::memory_order_release);
    UpdatePeakBrightness(nullptr, false);
  } else if (!resize) {
    RestoreUltrawidePatch();
    ultrawide_install_attempted.store(false, std::memory_order_release);
  }
}

void OnDestroyDevice(reshade::api::device* device) {
#ifdef DETROIT_EFFECTS_ADDON
  // Save the mod's pipeline cache while the device still lives (Dec 7 2026).
  renodx::games::detroitbecomehuman::dlss::pipeline_disk_cache::Forget(
      reinterpret_cast<VkDevice>(device->get_native()));
#endif
  if (auto* swapchain = tracked_swapchain.load(std::memory_order_acquire);
      swapchain != nullptr && swapchain->get_device() != device) {
    return;
  }
  dof_runtime_controller.Reset();
  shader_injection.dof_runtime_mode =
      static_cast<float>(dof::RuntimeMode::kVanilla);
  render_debug_runtime_controller.ResetDevice();
  render_debug_temporal_replacement_active.store(
      false, std::memory_order_release);
  shader_injection.scene_path_active = 0.f;
  retinal_runtime.Destroy(device);
  SetRetinalCaptureDiagnostic({});
  SetRetinalRunResult(retinal::RunResult::kNotRetinalMode);
  retinal_force_disabled.store(false, std::memory_order_release);
  retinal_restore_failure_logged.store(false, std::memory_order_release);
  if (!dof_device_reset_logged.exchange(true, std::memory_order_acq_rel)) {
    reshade::log::message(
        reshade::log::level::warning,
        "Detroit DOF: Vulkan device recreation forced the Vanilla fallback.");
  }
}

void MigrateDlssModeSettings() {
  for (const char* section : {
           "renodx-preset1",
           "renodx-preset2",
           "renodx-preset3",
       }) {
    float persisted = 0.f;
    if (!reshade::get_config_value(
            nullptr, section, "DLSSMode", persisted)) {
      continue;
    }
    const auto canonical =
        renodx::games::detroitbecomehuman::dlss_policy::ParsePersistedDlssMode(
            persisted);
    if (persisted == static_cast<float>(canonical)) continue;
    reshade::set_config_value(
        nullptr, section, "DLSSMode", static_cast<int>(canonical));
  }
}

void MigrateRetinalDofSettings() {
  bool migrated = false;
  for (const char* section : {
           "renodx-preset1",
           "renodx-preset2",
           "renodx-preset3",
       }) {
    float persisted = 0.f;
    if (!reshade::get_config_value(
            nullptr, section, "DepthOfFieldMode", persisted)
        || persisted < 2.5f) {
      continue;
    }
    reshade::set_config_value(nullptr, section, "DepthOfFieldMode", 2);
    migrated = true;
  }
  if (!migrated) return;
  retinal_mode_downgraded.store(true, std::memory_order_release);
  reshade::log::message(
      reshade::log::level::warning,
      "Detroit Retinal DOF: temporarily unavailable without global Vulkan interposition; using Cinematic.");
}

#ifdef DETROIT_EFFECTS_ADDON
// Frame generation: counts submitted command buffers per queue (log only, see
// dlss/fg_probe.hpp) and, while a frame generation swapchain is live, tells it which
// prepared frames the game has submitted (dlss/fg_swapchain.hpp; nothing with
// FrameGeneration off). Registered by the effects add-on only.
void OnFrameGenerationProbeSubmit(
    reshade::api::command_queue* queue, reshade::api::command_list* cmd_list) {
  renodx::games::detroitbecomehuman::dlss::fg_probe::OnSubmit(queue);
#ifdef DETROIT_UPSCALER_FSR
  if (cmd_list != nullptr) {
    renodx::games::detroitbecomehuman::dlss::fg_swapchain::OnGameSubmit(
        reinterpret_cast<VkCommandBuffer>(cmd_list->get_native()));
  }
#else
  (void)cmd_list;
#endif
}
#endif

#ifdef DETROIT_UPSCALER_FSR
// True when `window` (or its top-level window) is the foreground window.
bool IsForegroundWindowOf(void* window) {
  const auto hwnd = static_cast<HWND>(window);
  if (hwnd == nullptr || IsWindow(hwnd) == FALSE) return true;  // unknown: treat as in front
  const HWND foreground = GetForegroundWindow();
  if (foreground == nullptr) return false;
  const HWND root = GetAncestor(hwnd, GA_ROOT);
  return foreground == hwnd || GetAncestor(foreground, GA_ROOT) == (root != nullptr ? root : hwnd);
}

// Frame limit (frame_limiter.hpp): after each of the game's presents, wait until its next
// frame may start. The target is the frame limit, or the background cap while the game window is
// not in front. In NVIDIA DLSS mode fg_streamline waits instead, before Reflex's sleep, and this
// only publishes the target. With everything off this only notes that it is off.
void OnFinishPresent(reshade::api::command_queue*, reshade::api::swapchain* swapchain) {
  namespace frame_limiter = renodx::games::detroitbecomehuman::frame_limiter;
  const bool background = frame_limit_background >= 1.f && swapchain != nullptr
                          && !IsForegroundWindowOf(swapchain->get_hwnd());
  float target = 0.f;
  if (background) {
    target = std::round(frame_limit_background);
  } else if (frame_limit >= 0.5f) {
    target = std::round(frame_limit_fps);
  }
  frame_limiter::g_target_fps.store(target, std::memory_order_release);
  if (frame_limiter::StreamlineOwnsWait()) return;
  // Dec 10 2026 review: the background cap counts frames on screen too. NVIDIA's generation stops in the background
  // (GeneratingNow() is then false); AMD's keeps running, and passing `false` here let twice the cap reach the screen.
  frame_limiter::AfterGamePresent(
      target,
      target > 0.f && renodx::games::detroitbecomehuman::dlss::fg_swapchain::GeneratingNow());
}
#endif

