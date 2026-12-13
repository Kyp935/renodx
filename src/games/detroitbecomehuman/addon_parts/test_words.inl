// Test-word files (looks, motion blur, perf sweep, GI and RT test words) and runtime flags.
// Part of addon.cpp: included at its original place inside addon.cpp's anonymous namespace (rebuild
// Phase 2, Dec 11 2026: the code was moved unchanged, in the same order; not a standalone header).

#ifndef DETROIT_EFFECTS_ADDON
// Bloom controls (core add-on only). No core shader reads the DOF field of the push
// constants (DOF runs in the effects add-on), so here it carries an integer value,
// exact in a float below 2^24: bits 0..8 strength (0-500%), 9..15 threshold (0-100%),
// 16..23 size (75-200%). Each field is 0 = unset (the game's own value), otherwise
// percent + 1.
std::uint32_t BloomPercentCode(float percent, float min_percent, float max_percent) {
  const long rounded = std::lround(std::clamp(percent, min_percent, max_percent));
  if (rounded == 100l) return 0u;
  return static_cast<std::uint32_t>(rounded) + 1u;
}

std::uint32_t BloomRuntimeCode() {
  if (!ModEffectsOn()) return 0u;  // Vanilla: the game's own bloom (Dec 3 2026)
  return BloomPercentCode(bloom_strength, 0.f, 500.f)
         | (BloomPercentCode(bloom_threshold, 0.f, 100.f) << 9u)
         | (BloomPercentCode(bloom_size, 75.f, 200.f) << 16u);
}

// Core add-on only: bit 3 of runtime_flags asks the bloom composite to show only the
// bloom (8x brighter). Bits 0..2 are the shared flags, bits 4..11 film grain.
constexpr std::uint32_t RUNTIME_FLAG_BLOOM_DEBUG = 1u << 3u;

std::uint32_t BloomDebugBits() {
  return bloom_debug_view >= 0.5f ? RUNTIME_FLAG_BLOOM_DEBUG : 0u;
}

// Colour looks for hdr/dgi_looks.h, carried in the PsychoV-17 fields (no core shader reads them):
// psychov17_bleaching bits 0..6 Film Print %, 7..13 Natural %; psychov17_hue_restore bits 0..6 Night Vision %,
// bit 7 light-level view, 8..14 Halation %. 0 when the mod is switched off (Mod / Vanilla key, Preset Off).
std::uint32_t LookPercent(float value) {
  return static_cast<std::uint32_t>(std::clamp(std::lround(value), 0l, 100l));
}

std::uint32_t SceneLookCode() {
  if (!ModEffectsOn()) return 0u;
  return LookPercent(look_film_print) | (LookPercent(look_natural) << 7u);
}

std::uint32_t LightLookCode() {
  if (!ModEffectsOn()) return 0u;
  const std::uint32_t view = look_night_view >= 0.5f ? 1u : 0u;
  return LookPercent(look_night_vision) | (view << 7u) | (LookPercent(look_halation) << 8u);
}

#ifdef DETROIT_TEST_TOOLS  // test build only (Dec 3 2026)
// Test hook for the looks (Dec 3 2026, like the frame-capture request file): whenever the game folder's
// dgi-looks-test.txt changes, its words "film=N natural=N night=N halation=N view=0|1" set those sliders for this
// session only (nothing is saved; the menu shows the values). Lets one game run compare all four looks. Checked
// twice a second; nothing happens while the file does not exist.
void PollLookTestFile() {
  static std::uint64_t next_check_ms = 0u;
  static FILETIME last_write = {};
  const std::uint64_t now = GetTickCount64();
  if (now < next_check_ms) return;
  next_check_ms = now + 500u;
  const auto path = GetModulePath(nullptr).parent_path() / L"dgi-looks-test.txt";
  WIN32_FILE_ATTRIBUTE_DATA attributes = {};
  if (GetFileAttributesExW(path.c_str(), GetFileExInfoStandard, &attributes) == FALSE) return;
  if (CompareFileTime(&attributes.ftLastWriteTime, &last_write) == 0) return;
  last_write = attributes.ftLastWriteTime;
  const HANDLE input = CreateFileW(
      path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
      FILE_ATTRIBUTE_NORMAL, nullptr);
  if (input == INVALID_HANDLE_VALUE) return;
  std::string text(1024u, '\0');
  DWORD read = 0u;
  if (ReadFile(input, text.data(), static_cast<DWORD>(text.size()), &read, nullptr) == FALSE) read = 0u;
  CloseHandle(input);
  text.resize(read);
  const auto value_of = [&text](std::string_view key, float* out) {
    const std::string pattern = std::string(key) + "=";
    const auto position = text.find(pattern);
    if (position == std::string::npos) return;
    const char* begin = text.c_str() + position + pattern.size();
    char* end = nullptr;
    const float value = std::strtof(begin, &end);
    if (end != begin && std::isfinite(value)) *out = std::clamp(value, 0.f, 100.f);
  };
  value_of("film", &look_film_print);
  value_of("natural", &look_natural);
  value_of("night", &look_night_vision);
  value_of("halation", &look_halation);
  value_of("view", &look_night_view);
  reshade::log::message(
      reshade::log::level::info,
      std::format("Detroit looks test: Film Print {:.0f}%, Natural {:.0f}%, Night Vision {:.0f}%, Halation {:.0f}%, "
                  "light-level view {} (this session only).",
                  look_film_print, look_natural, look_night_vision, look_halation,
                  look_night_view >= 0.5f ? "on" : "off")
          .c_str());
}
#endif  // DETROIT_TEST_TOOLS

// Night Vision works from real light levels. The game's lighting buffers hold real light (cd/m^2) times its scene
// exposure (S_PASS _fLocalSceneExposure: materials multiply their emissive light by it), which the effects add-on
// reads with its camera capture and exports as DgiSceneExposure(). Carried to the bloom composite in
// psychov22_compression (no core shader reads it). 0 = unknown (no effects add-on, or no camera in the last 2 s):
// the shader then leaves Night Vision off. Only looked up while Night Vision or its light-level view is on.
float SceneExposureForLooks() {
  if (!ModEffectsOn() || (look_night_vision < 0.5f && look_night_view < 0.5f)) return 0.f;
  using Getter = float (*)();
  static Getter getter = nullptr;
  static Getter frame_getter = nullptr;  // DgiSceneExposureFrame (Dec 12 2026); missing in older effects add-ons
  static std::uint64_t next_lookup_ms = 0u;
  static bool missing_logged = false;
  if (getter == nullptr) {
    const std::uint64_t now = GetTickCount64();
    if (now < next_lookup_ms) return 0.f;
    next_lookup_ms = now + 2000u;
    if (const HMODULE effects = GetModuleHandleW(L"renodx-detroitbecomehuman-effects.addon64"); effects != nullptr) {
      getter = reinterpret_cast<Getter>(GetProcAddress(effects, "DgiSceneExposure"));
      frame_getter = reinterpret_cast<Getter>(GetProcAddress(effects, "DgiSceneExposureFrame"));
    }
    if (getter == nullptr) {
      if (!missing_logged) {
        missing_logged = true;
        reshade::log::message(
            reshade::log::level::warning,
            "Detroit looks: Night Vision needs the effects add-on (it reads the game's brightness scale); "
            "it stays off until that add-on is loaded.");
      }
      return 0.f;
    }
    reshade::log::message(reshade::log::level::info,
                          "Detroit looks: Night Vision reads the game's brightness scale from the effects add-on.");
  }
  // Dec 12 2026 (band-aid items 11-12): the exposure of the frame DLSS / FSR matched (its own S_PASS) is followed at
  // once. The cause of the single-frame 27x read was the fallback below: the last S_PASS any thread bound, which can
  // be another of the ~4 views the game renders a frame, in another scene zone.
  static float accepted = 0.f;
  static int candidate_presents = 0;
  if (frame_getter != nullptr) {
    const float frame_exposure = frame_getter();
    if (std::isfinite(frame_exposure) && frame_exposure > 0.f) {
      accepted = frame_exposure;
      candidate_presents = 0;
      return frame_exposure;
    }
  }
  const float exposure = getter();
  // Without a matched frame (no DLSS / FSR, or an older effects add-on): a jump is followed only once it holds for 3
  // presents, because this value may come from another view (the cause above; a workaround for this path only).
  static float candidate = 0.f;
  if (!std::isfinite(exposure) || exposure <= 0.f) {
    accepted = 0.f;
    candidate_presents = 0;
    return 0.f;
  }
  const auto stops_apart = [](float a, float b) { return std::abs(std::log2(a / b)); };
  if (accepted <= 0.f || stops_apart(exposure, accepted) < 0.1f) {
    accepted = exposure;
    candidate_presents = 0;
  } else if (candidate_presents > 0 && stops_apart(exposure, candidate) < 0.1f) {
    candidate = exposure;
    if (++candidate_presents >= 3) {
      accepted = exposure;
      candidate_presents = 0;
    }
  } else {
    candidate = exposure;
    candidate_presents = 1;
  }
  return accepted;
}
#endif

#ifdef DETROIT_EFFECTS_ADDON
// Even Motion Blur: the main camera's tan(half vertical FOV) (the SSGI projection capture, which runs for every
// main-camera pass) packed for the motion-blur shaders; 0 when the setting is off, the mod is off or no camera yet.
std::uint32_t EvenMotionBlurBits() {
  if (even_motion_blur < 0.5f || !ModEffectsOn()) return 0u;
  const float tan_half_y = std::fabs(
      renodx::games::detroitbecomehuman::dlss::ssgi::g_tan_half_fov_y.load(std::memory_order_relaxed));
  if (!std::isfinite(tan_half_y) || tan_half_y < 0.01f || tan_half_y > 1.99f) return 0u;
  const auto code = static_cast<std::uint32_t>(std::lround(tan_half_y * 2048.f));
  return std::clamp(code, 1u, 0xFFFu) << RUNTIME_EVEN_BLUR_SHIFT;
}

// Motion Blur Shutter / Quality (Dec 3 2026) for effects/motion_blur_shutter.h, carried in THIS add-on's
// ShaderInjectData::psychov17_bleaching. The two add-ons have separate push constants, and no effects-add-on shader
// reads the PsychoV fields (the core add-on's own copy carries its colour looks in this one; the effects add-on uses
// psychov22_compression / psychov17_hue_restore for the cubemap pass and psychov_cone_response /
// psychov_exposure_match for skin; psychov_vanilla_slope and psychov_gamut_mode stay free). An integer below 2^24,
// exact in a float:
//   bits 0..12  the shutter: the part of one rendered frame's motion a streak covers, x 1024 (0 = the game's length)
//   bit  13     Motion Blur Quality Improved (the reconstruction filter in the final pass)
//   bits 14..23 unused (0)
// 0 = the game's motion blur, bit for bit (both settings at Game, or the mod switched off).
// The game's streak is 0.5 x _vfMbParams.y x one rendered frame's motion (a 180-degree shutter times the game's own
// strength y; the derivation is in motion_blur_shutter.h). Camera = 0.5 (half of each frame, a 180-degree shutter at
// the frame rate played); Film 24 fps = 1/48 s of motion = (1/48 s) / (one rendered frame's time).
constexpr std::uint32_t kMotionBlurShutterMask = 0x1FFFu;
constexpr std::uint32_t kMotionBlurImprovedBit = 1u << 13u;

// The time between the game's presents, smoothed over about 20 frames: the rendered frame rate, frame limit
// included. Frame generation (AMD or NVIDIA) adds its frames below ReShade, so they never reach this add-on. Gaps
// outside 0.5..250 ms (loading, alt-tab, a long hitch) are skipped, and the average follows the median of the last
// three frames (review, Dec 3 2026): a single hitch, or a single quick frame after it, does not move it at all, while
// a real change of frame rate (after a loading screen, say) comes through from its second frame on.
// Written on the game swapchain's present thread only; read at every present, so atomic.
std::atomic<double> motion_blur_frame_seconds = 0.0;

void MeasureMotionBlurFrameTime() {
  static std::chrono::steady_clock::time_point last_present = {};
  static std::array<double, 3> recent = {};
  static std::size_t recent_next = 0u;
  static std::size_t recent_filled = 0u;
  const auto now = std::chrono::steady_clock::now();
  if (last_present != std::chrono::steady_clock::time_point{}) {
    const double seconds = std::chrono::duration<double>(now - last_present).count();
    if (seconds > 0.0005 && seconds < 0.25) {
      recent[recent_next] = seconds;
      recent_next = (recent_next + 1u) % recent.size();
      recent_filled = std::min(recent_filled + 1u, recent.size());
      const double sample =
          recent_filled < recent.size()
              ? seconds
              : std::max(std::min(recent[0], recent[1]), std::min(std::max(recent[0], recent[1]), recent[2]));
      const double average = motion_blur_frame_seconds.load(std::memory_order_relaxed);
      motion_blur_frame_seconds.store(average > 0.0 ? average + (sample - average) * 0.05 : sample,
                                      std::memory_order_relaxed);
    }
  }
  last_present = now;
}

// Test-only: the final pass shows the velocities it can read (motion_blur_shutter.h DgiMotionBlurDebug, bit 14).
float motion_blur_debug_view = 0.f;
// Test-only (Dec 5 2026, the walking "cuts"): "alternate=1" in dgi-motion-blur-test.txt switches all motion blur off for
// 30 s, on for 30 s, and so on (UpdateMotionBlurCode), each switch logged, so cut pictures with and without the blur
// come from one walk.
float motion_blur_alternate = 0.f;

#ifdef DETROIT_TEST_TOOLS  // test build only (Dec 3 2026)
// Test hook for the Motion Blur settings (Dec 3 2026, like the looks' dgi-looks-test.txt): whenever the game folder's
// dgi-motion-blur-test.txt changes, its words "shutter=0|1|2 quality=0|1" set those two settings for this session only
// (nothing is saved). Lets one game run compare them. Checked twice a second; nothing happens without the file.
void PollMotionBlurTestFile() {
  static std::uint64_t next_check_ms = 0u;
  static FILETIME last_write = {};
  const std::uint64_t now = GetTickCount64();
  if (now < next_check_ms) return;
  next_check_ms = now + 500u;
  const auto path = GetModulePath(nullptr).parent_path() / L"dgi-motion-blur-test.txt";
  WIN32_FILE_ATTRIBUTE_DATA attributes = {};
  if (GetFileAttributesExW(path.c_str(), GetFileExInfoStandard, &attributes) == FALSE) return;
  if (CompareFileTime(&attributes.ftLastWriteTime, &last_write) == 0) return;
  last_write = attributes.ftLastWriteTime;
  const HANDLE input = CreateFileW(
      path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
      FILE_ATTRIBUTE_NORMAL, nullptr);
  if (input == INVALID_HANDLE_VALUE) return;
  std::string text(256u, '\0');
  DWORD read = 0u;
  if (ReadFile(input, text.data(), static_cast<DWORD>(text.size()), &read, nullptr) == FALSE) read = 0u;
  CloseHandle(input);
  text.resize(read);
  const auto value_of = [&text](std::string_view key, float maximum, float* out) {
    const std::string pattern = std::string(key) + "=";
    const auto position = text.find(pattern);
    if (position == std::string::npos) return;
    const char* begin = text.c_str() + position + pattern.size();
    char* end = nullptr;
    const float value = std::strtof(begin, &end);
    if (end != begin && std::isfinite(value)) *out = std::clamp(std::round(value), 0.f, maximum);
  };
  value_of("shutter", 2.f, &motion_blur_shutter);
  value_of("quality", 1.f, &motion_blur_quality);
  value_of("debug", 2.f, &motion_blur_debug_view);
  value_of("alternate", 1.f, &motion_blur_alternate);
  reshade::log::message(
      reshade::log::level::info,
      std::format("Detroit motion blur test: shutter {:.0f}, quality {:.0f}, debug view {:.0f}, alternate {:.0f} (this "
                  "session only).",
                  motion_blur_shutter, motion_blur_quality, motion_blur_debug_view, motion_blur_alternate)
          .c_str());
}
#ifdef DETROIT_RT_POC
// Performance sweep (test build, Dec 5 2026; the author: "I want to optimize as much as possible while also leaving higher
// quality options available"). Whenever the game folder's dgi-perf-test.txt changes, the camera is frozen (when Camera
// Freeze is installed) and the features are switched off one at a time, 8 s each (2 s to settle, 6 s measured): as
// set, no RT GI, no RTAO, no RT reflections (Game's Own; the RT pass still runs for GI / AO), RT reflections only, RT
// paused, Vanilla (all of DGI off), as set again. Each step logs the game's real frame time (present to present:
// average, median, slowest 5 %) and the frame rate. Everything is put back at the end. Nothing is saved.
// The settings a sweep changes, as set when it starts (put back at the end and before every step).
struct PerfSweepBaseline {
  float gi, ao;
  int view;
  bool rt_paused, vanilla;
  float ssgi_enabled, ssgi_quality, ssgi_half, sssr_enabled, sssr_cache, sssr_cache_quality, ao_source, ao_quality,
      cubemap_occlusion, cubemap_hardening, color_bounce, mb_quality, dof_mode, skin_quality, wet_mask;
};
struct PerfSweepStep {
  void (*apply)();  // changes from the baseline (nullptr = the baseline itself)
  const char* name;
};
// "set=rt" in the file: the RT features (Dec 5 08:56). Otherwise the effects without RT (Dec 5 09:00): the 08:56 sweep
// put 10.5 ms of the 20.4 ms frame on DGI's effects without RT (Vanilla 9.9 ms) and only ~3 ms on RT.
constexpr std::array<PerfSweepStep, 8> kPerfSweepRtSteps = {{
    {nullptr, "as set"},
    {[] { rt_gi = 0.f; }, "no RT GI"},
    {[] { rt_ao = 0.f; }, "no RTAO"},
    {[] { renodx::games::detroitbecomehuman::dlss::rt_poc::SetReflectionViewMode(0); },
     "no RT reflections (Game's Own, RT pass kept for GI / AO)"},
    {[] { rt_gi = 0.f; rt_ao = 0.f; }, "RT reflections only (no RT GI, no RTAO)"},
    {[] { rt_suspended = true; }, "RT paused (DGI without RT)"},
    {[] { rt_suspended = true; mod_key_vanilla = true; }, "Vanilla (DGI's effects off)"},
    {nullptr, "as set (again)"},
}};
constexpr std::array<PerfSweepStep, 17> kPerfSweepEffectSteps = {{
    {[] { rt_suspended = true; }, "DGI without RT"},
    {[] { rt_suspended = true; ssgi_enabled = 0.f; }, "- SSGI off"},
    {[] { rt_suspended = true; ssgi_quality = 2.f; }, "- SSGI quality High"},
    {[] { rt_suspended = true; ssgi_half_resolution = 1.f; }, "- SSGI half resolution"},
    {[] { rt_suspended = true; sssr_enabled = 0.f; }, "- SSSR off (game's SSR)"},
    {[] { rt_suspended = true; sssr_cache = 0.f; }, "- SSSR cache off"},
    {[] { rt_suspended = true; sssr_cache_quality = 0.f; }, "- SSSR cache Performance"},
    {[] { rt_suspended = true; ao_source = 0.f; }, "- AO: game HBAO"},
    {[] { rt_suspended = true; ao_quality = 2.f; }, "- AO quality High"},
    {[] { rt_suspended = true; cubemap_occlusion = 0.f; cubemap_contact_hardening = 0.f; },
     "- cubemap occlusion and hardening off"},
    {[] { rt_suspended = true; ao_color_bounce = 0.f; }, "- Coloured Bounce off"},
    {[] { rt_suspended = true; motion_blur_quality = 0.f; }, "- motion blur quality Game"},
    {[] { rt_suspended = true; dof_mode = 0.f; }, "- depth of field Vanilla"},
    {[] { rt_suspended = true; skin_quality = 0.f; }, "- skin quality Game"},
    {[] { rt_suspended = true; wet_surface_mask = 0.f; }, "- Wet Surface Mask off"},
    {[] { rt_suspended = true; mod_key_vanilla = true; }, "Vanilla (DGI's effects off)"},
    {[] { rt_suspended = true; }, "DGI without RT (again)"},
}};
void OnDofSettingsChanged();  // below
struct PerfSweepState {
  bool running = false;
  bool rt_set = false;
  std::size_t step = 0u;
  std::chrono::steady_clock::time_point step_start = {};
  std::chrono::steady_clock::time_point last_present = {};
  std::vector<double> samples;
  PerfSweepBaseline base = {};
  bool froze = false;
  bool pause_time = true;  // Camera Freeze's "pause time" as set (the sweep freezes without it)
  std::string table;
};
PerfSweepState perf_sweep;

[[nodiscard]] std::size_t PerfSweepStepCount() {
  return perf_sweep.rt_set ? kPerfSweepRtSteps.size() : kPerfSweepEffectSteps.size();
}
[[nodiscard]] const PerfSweepStep& PerfSweepStepAt(std::size_t i) {
  return perf_sweep.rt_set ? kPerfSweepRtSteps[i] : kPerfSweepEffectSteps[i];
}

void RestorePerfSweepBaseline() {
  const auto& b = perf_sweep.base;
  rt_gi = b.gi;
  rt_ao = b.ao;
  renodx::games::detroitbecomehuman::dlss::rt_poc::SetReflectionViewMode(b.view);
  rt_suspended = b.rt_paused;
  mod_key_vanilla = b.vanilla;
  ssgi_enabled = b.ssgi_enabled;
  ssgi_quality = b.ssgi_quality;
  ssgi_half_resolution = b.ssgi_half;
  sssr_enabled = b.sssr_enabled;
  sssr_cache = b.sssr_cache;
  sssr_cache_quality = b.sssr_cache_quality;
  ao_source = b.ao_source;
  ao_quality = b.ao_quality;
  cubemap_occlusion = b.cubemap_occlusion;
  cubemap_contact_hardening = b.cubemap_hardening;
  ao_color_bounce = b.color_bounce;
  motion_blur_quality = b.mb_quality;
  dof_mode = b.dof_mode;
  skin_quality = b.skin_quality;
  wet_surface_mask = b.wet_mask;
}

void SyncAfterPerfSweepChange() {
  SyncModEffects();  // SSGI, SSSR, AO, RT, sharpening
  SyncContactShadowSettings();
  OnDofSettingsChanged();
}

void ApplyPerfSweepStep(const PerfSweepStep& s) {
  RestorePerfSweepBaseline();
  if (s.apply != nullptr) s.apply();
  SyncAfterPerfSweepChange();
}

void PollPerfSweepFile() {
  static std::uint64_t next_check_ms = 0u;
  static FILETIME last_write = {};
  static bool seen = false;
  const std::uint64_t now = GetTickCount64();
  if (now < next_check_ms || perf_sweep.running) return;
  next_check_ms = now + 500u;
  const auto path = GetModulePath(nullptr).parent_path() / L"dgi-perf-test.txt";
  WIN32_FILE_ATTRIBUTE_DATA attributes = {};
  const bool exists = GetFileAttributesExW(path.c_str(), GetFileExInfoStandard, &attributes) != FALSE;
  if (!seen) {
    // The file as it was at start (or its absence) does not start a sweep; writing or creating it later does.
    seen = true;
    if (exists) last_write = attributes.ftLastWriteTime;
    return;
  }
  if (!exists) return;
  if (CompareFileTime(&attributes.ftLastWriteTime, &last_write) == 0) return;
  last_write = attributes.ftLastWriteTime;
  namespace rt = renodx::games::detroitbecomehuman::dlss::rt_poc;
  namespace freeze = renodx::games::detroitbecomehuman::dlss::camera_freeze;
  std::string text;
  {
    const HANDLE input = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                     nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (input != INVALID_HANDLE_VALUE) {
      text.resize(256u);
      DWORD read = 0u;
      if (ReadFile(input, text.data(), static_cast<DWORD>(text.size()), &read, nullptr) == FALSE) read = 0u;
      CloseHandle(input);
      text.resize(read);
    }
  }
  perf_sweep = {};
  perf_sweep.running = true;
  perf_sweep.rt_set = text.find("set=rt") != std::string::npos;
  perf_sweep.base = PerfSweepBaseline{
      .gi = rt_gi,
      .ao = rt_ao,
      .view = rt::ReflectionViewMode(),
      .rt_paused = rt_suspended,
      .vanilla = mod_key_vanilla,
      .ssgi_enabled = ssgi_enabled,
      .ssgi_quality = ssgi_quality,
      .ssgi_half = ssgi_half_resolution,
      .sssr_enabled = sssr_enabled,
      .sssr_cache = sssr_cache,
      .sssr_cache_quality = sssr_cache_quality,
      .ao_source = ao_source,
      .ao_quality = ao_quality,
      .cubemap_occlusion = cubemap_occlusion,
      .cubemap_hardening = cubemap_contact_hardening,
      .color_bounce = ao_color_bounce,
      .mb_quality = motion_blur_quality,
      .dof_mode = dof_mode,
      .skin_quality = skin_quality,
      .wet_mask = wet_surface_mask,
  };
  if (freeze::g_installed.load(std::memory_order_acquire) && !freeze::g_key_freeze.load(std::memory_order_acquire)) {
    // The camera only: with the game's time paused the game ran at ~26 fps whatever was on (08:47 sweep; 78 fps
    // just before), so time keeps running.
    perf_sweep.pause_time = freeze::g_pause_time.load(std::memory_order_acquire);
    freeze::g_pause_time.store(false, std::memory_order_release);
    freeze::g_capture_freeze.store(true, std::memory_order_release);
    perf_sweep.froze = true;
  }
  perf_sweep.step_start = std::chrono::steady_clock::now();
  ApplyPerfSweepStep(PerfSweepStepAt(0u));
  reshade::log::message(
      reshade::log::level::info,
      std::format("Detroit perf sweep: started ({}: {} steps of 8 s; camera {}).",
                  perf_sweep.rt_set ? "RT features" : "effects without RT", PerfSweepStepCount(),
                  perf_sweep.froze ? "frozen" : "NOT frozen (Camera Freeze not installed or already held)")
          .c_str());
}

// At every game present (the game's own frames; frame generation's are added below ReShade).
void PerfSweepOnPresent() {
  if (!perf_sweep.running) return;
  const auto now = std::chrono::steady_clock::now();
  const double in_step = std::chrono::duration<double>(now - perf_sweep.step_start).count();
  if (perf_sweep.last_present != std::chrono::steady_clock::time_point{} && in_step >= 2.0) {
    const double ms = std::chrono::duration<double, std::milli>(now - perf_sweep.last_present).count();
    if (ms > 0.5 && ms < 500.0) perf_sweep.samples.push_back(ms);
  }
  perf_sweep.last_present = now;
  if (in_step < 8.0) return;
  const auto& step = PerfSweepStepAt(perf_sweep.step);
  auto samples = perf_sweep.samples;
  std::string line;
  if (samples.empty()) {
    line = std::format("{}: no frames", step.name);
  } else {
    std::sort(samples.begin(), samples.end());
    double sum = 0.0;
    for (const double v : samples) sum += v;
    const double average = sum / static_cast<double>(samples.size());
    const double median = samples[samples.size() / 2u];
    const double slow = samples[std::min(samples.size() - 1u, samples.size() * 95u / 100u)];
    line = std::format("{}: {:.2f} ms average ({:.1f} fps), median {:.2f} ms, slowest 5 % {:.2f} ms, {} frames",
                       step.name, average, 1000.0 / average, median, slow, samples.size());
  }
  reshade::log::message(reshade::log::level::info, std::format("Detroit perf sweep: step {} of {}: {}.",
                                                               perf_sweep.step + 1u, PerfSweepStepCount(), line)
                                                       .c_str());
  perf_sweep.table += (perf_sweep.table.empty() ? "" : " | ") + line;
  perf_sweep.samples.clear();
  ++perf_sweep.step;
  perf_sweep.step_start = now;
  if (perf_sweep.step < PerfSweepStepCount()) {
    ApplyPerfSweepStep(PerfSweepStepAt(perf_sweep.step));
    return;
  }
  // Done: everything back as it was.
  RestorePerfSweepBaseline();
  SyncAfterPerfSweepChange();
  if (perf_sweep.froze) {
    namespace freeze = renodx::games::detroitbecomehuman::dlss::camera_freeze;
    freeze::g_capture_freeze.store(false, std::memory_order_release);
    freeze::g_pause_time.store(perf_sweep.pause_time, std::memory_order_release);
  }
  perf_sweep.running = false;
  reshade::log::message(reshade::log::level::info,
                        std::format("Detroit perf sweep: done, settings back as set. {}", perf_sweep.table).c_str());
}

// Test hook for RT GI (Dec 3 2026, the GI noise work; as dgi-motion-blur-test.txt): whenever the game folder's
// dgi-gi-test.txt changes, its words "spike=0|1 prefilter=0|1 radius=R fix=F cut=C svgf=0|1 frames=N view=0-3 denoise=0|1" set those RT GI
// values for this session only (nothing is saved; a word left out keeps its value). Checked twice a second.
void PollGiTestFile() {
  namespace rt = renodx::games::detroitbecomehuman::dlss::rt_poc;
  static std::uint64_t next_check_ms = 0u;
  static FILETIME last_write = {};
  const std::uint64_t now = GetTickCount64();
  if (now < next_check_ms) return;
  next_check_ms = now + 500u;
  const auto path = GetModulePath(nullptr).parent_path() / L"dgi-gi-test.txt";
  WIN32_FILE_ATTRIBUTE_DATA attributes = {};
  if (GetFileAttributesExW(path.c_str(), GetFileExInfoStandard, &attributes) == FALSE) return;
  if (CompareFileTime(&attributes.ftLastWriteTime, &last_write) == 0) return;
  last_write = attributes.ftLastWriteTime;
  const HANDLE input = CreateFileW(
      path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
      FILE_ATTRIBUTE_NORMAL, nullptr);
  if (input == INVALID_HANDLE_VALUE) return;
  std::string text(512u, '\0');
  DWORD read = 0u;
  if (ReadFile(input, text.data(), static_cast<DWORD>(text.size()), &read, nullptr) == FALSE) read = 0u;
  CloseHandle(input);
  text.resize(read);
  const auto value_of = [&text](std::string_view key, float minimum, float maximum, float* out) {
    const std::string pattern = std::string(key) + "=";
    const auto position = text.find(pattern);
    if (position == std::string::npos) return false;
    const char* begin = text.c_str() + position + pattern.size();
    char* end = nullptr;
    const float value = std::strtof(begin, &end);
    if (end == begin || !std::isfinite(value)) return false;
    *out = std::clamp(value, minimum, maximum);
    return true;
  };
  float prefilter = rt::GiPrefilterEnabled() ? 1.f : 0.f;
  if (value_of("prefilter", 0.f, 1.f, &prefilter)) rt::SetGiPrefilterLive(prefilter >= 0.5f ? 1 : 0);
  float radius = rt::GiPrefilterRadius();
  if (value_of("radius", 0.5f, 8.f, &radius)) rt::SetGiPrefilterRadius(radius);
  float spikes = rt::GiSpikeFilterEnabled() ? 1.f : 0.f;
  if (value_of("spike", 0.f, 1.f, &spikes)) rt::SetGiSpikeFilterLive(spikes >= 0.5f ? 1 : 0);
  float fix_frames = rt::GiPrefilterFixFrames();
  if (value_of("fix", 1.f, 64.f, &fix_frames)) rt::SetGiPrefilterFixFrames(fix_frames);
  float cut = static_cast<float>(rt::GiCutEvery());
  if (value_of("cut", 0.f, 1000.f, &cut)) rt::SetGiCutEvery(static_cast<int>(cut + 0.5f));
  // "unknown=0|1" (Dec 4 2026): pixels without any known colour keep their history (1, the default) or take black.
  float unknown = rt::GiKeepUnknown() ? 1.f : 0.f;
  if (value_of("unknown", 0.f, 1.f, &unknown)) rt::SetGiKeepUnknownLive(unknown >= 0.5f);
  value_of("svgf", 0.f, 1.f, &rt_gi_svgf);
  // "passes=1-4" (Dec 5 2026): how many SVGF passes RT GI runs (4 = all, as before).
  float svgf_passes = static_cast<float>(
      renodx::games::detroitbecomehuman::dlss::ssgi::g_rt_gi_svgf_passes.load(std::memory_order_relaxed));
  if (value_of("passes", 1.f, 4.f, &svgf_passes)) {
    renodx::games::detroitbecomehuman::dlss::ssgi::g_rt_gi_svgf_passes.store(
        static_cast<int>(std::round(svgf_passes)), std::memory_order_relaxed);
  }
  // "ssgipasses=1-4" (Dec 10 2026, Rebuild plan Phase 1): SSGI's SVGF passes (4 = all, as before).
  float ssgi_passes = 4.f;
  if (value_of("ssgipasses", 1.f, 4.f, &ssgi_passes)) {
    renodx::games::detroitbecomehuman::dlss::ssgi::g_ssgi_svgf_passes.store(
        static_cast<int>(std::round(ssgi_passes)), std::memory_order_relaxed);
  }
  // "feedback=0|1", "gamma=G", "drop=D" (Dec 5 2026, RT GI grain; notes\RT GI noise.md): the first SVGF pass becomes the
  // history (SVGF paper, ReBLUR), and the New noise filter's clamp width and history drop (0.6 / 4 as before).
  {
    namespace ssgi_ns = renodx::games::detroitbecomehuman::dlss::ssgi;
    float feedback = static_cast<float>(ssgi_ns::g_rt_gi_feedback.load(std::memory_order_relaxed));
    if (value_of("feedback", 0.f, 1.f, &feedback)) {
      ssgi_ns::g_rt_gi_feedback.store(feedback >= 0.5f ? 1 : 0, std::memory_order_relaxed);
    }
    float gamma = ssgi_ns::g_rt_gi_clamp_gamma.load(std::memory_order_relaxed);
    if (value_of("gamma", 0.1f, 8.f, &gamma)) ssgi_ns::g_rt_gi_clamp_gamma.store(gamma, std::memory_order_relaxed);
    float drop = ssgi_ns::g_rt_gi_clamp_drop.load(std::memory_order_relaxed);
    if (value_of("drop", 0.f, 16.f, &drop)) ssgi_ns::g_rt_gi_clamp_drop.store(drop, std::memory_order_relaxed);
    float luma_sigma = ssgi_ns::g_rt_gi_luma_sigma.load(std::memory_order_relaxed);
    if (value_of("lumasigma", 0.f, 100000.f, &luma_sigma)) {
      ssgi_ns::g_rt_gi_luma_sigma.store(luma_sigma, std::memory_order_relaxed);
    }
    float gather = rt::GiGatherEnabled() ? 1.f : 0.f;
    if (value_of("gather", 0.f, 1.f, &gather)) rt::SetGiGatherLive(gather >= 0.5f);
    reshade::log::message(
        reshade::log::level::info,
        std::format("Detroit RT GI test: history feedback {}, New filter clamp {:.2f} std dev, history drop {:.2f}, "
                    "SVGF brightness sigma {:.1f} (0 = SSGI's), seamless gather {} (radius {:.1f} RT samples).",
                    ssgi_ns::g_rt_gi_feedback.load(std::memory_order_relaxed) != 0 ? "on" : "off",
                    ssgi_ns::g_rt_gi_clamp_gamma.load(std::memory_order_relaxed),
                    ssgi_ns::g_rt_gi_clamp_drop.load(std::memory_order_relaxed),
                    ssgi_ns::g_rt_gi_luma_sigma.load(std::memory_order_relaxed),
                    rt::GiGatherEnabled() ? "on" : "off", rt::GiGatherRadius())
            .c_str());
  }
  value_of("frames", 4.f, 255.f, &rt_gi_frames);
  value_of("view", 0.f, 4.f, &rt_gi_view);
  value_of("denoise", 0.f, 1.f, &rt_gi_denoise);
  rt_gi_svgf = std::round(rt_gi_svgf);
  rt_gi_frames = std::round(rt_gi_frames);
  rt_gi_view = std::round(rt_gi_view);
  rt_gi_denoise = std::round(rt_gi_denoise);
  SyncRtSettings();
  reshade::log::message(
      reshade::log::level::info,
      std::format("Detroit RT GI test: spike filter {}, pre-blur {} (radius {:.1f} RT samples, gone at {:.0f} frames), SVGF {:.0f} "
                  "({} passes), most "
                  "frames {:.0f}, view {:.0f}, noise filter {:.0f}, fake camera cut every {} frames (0 = off), unknown "
                  "light kept {} (this session only).",
                  rt::GiSpikeFilterEnabled() ? "on" : "off", rt::GiPrefilterEnabled() ? "on" : "off",
                  rt::GiPrefilterRadius(), rt::GiPrefilterFixFrames(),
                  rt_gi_svgf,
                  renodx::games::detroitbecomehuman::dlss::ssgi::g_rt_gi_svgf_passes.load(std::memory_order_relaxed),
                  rt_gi_frames, rt_gi_view, rt_gi_denoise, rt::GiCutEvery(),
                  rt::GiKeepUnknown() ? "on" : "off")
          .c_str());
}

// Test hook for RT reflections (Dec 4 2026, the author: floor reflections "moving even while still, it kinda looks like
// smoke"; as dgi-gi-test.txt): whenever the game folder's dgi-refl-test.txt changes, its words "denoise=0|1 memory=0|1
// ghosts=0|1 rays=2-16" set those RT reflection settings for this session only (a word left out keeps its value; the
// ReShade.ini is restored after tests). Checked twice a second.
void PollReflTestFile() {
  static std::uint64_t next_check_ms = 0u;
  static FILETIME last_write = {};
  const std::uint64_t now = GetTickCount64();
  if (now < next_check_ms) return;
  next_check_ms = now + 500u;
  const auto path = GetModulePath(nullptr).parent_path() / L"dgi-refl-test.txt";
  WIN32_FILE_ATTRIBUTE_DATA attributes = {};
  if (GetFileAttributesExW(path.c_str(), GetFileExInfoStandard, &attributes) == FALSE) return;
  if (CompareFileTime(&attributes.ftLastWriteTime, &last_write) == 0) return;
  last_write = attributes.ftLastWriteTime;
  const HANDLE input = CreateFileW(
      path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
      FILE_ATTRIBUTE_NORMAL, nullptr);
  if (input == INVALID_HANDLE_VALUE) return;
  std::string text(512u, '\0');
  DWORD read = 0u;
  if (ReadFile(input, text.data(), static_cast<DWORD>(text.size()), &read, nullptr) == FALSE) read = 0u;
  CloseHandle(input);
  text.resize(read);
  // Where the value of "key=" starts: whole words only (Dec 4 2026 night: "aomask=" would otherwise read as "mask=").
  const auto find_word = [&text](std::string_view key) {
    const std::string pattern = std::string(key) + "=";
    for (auto at = text.find(pattern); at != std::string::npos; at = text.find(pattern, at + 1u)) {
      if (at == 0u || std::isspace(static_cast<unsigned char>(text[at - 1u])) != 0) return at + pattern.size();
    }
    return std::string::npos;
  };
  const auto value_of = [&text, &find_word](std::string_view key, float minimum, float maximum, float* out) {
    const auto position = find_word(key);
    if (position == std::string::npos) return false;
    const char* begin = text.c_str() + position;
    char* end = nullptr;
    const float value = std::strtof(begin, &end);
    if (end == begin || !std::isfinite(value)) return false;
    *out = std::round(std::clamp(value, minimum, maximum));
    return true;
  };
  value_of("denoise", 0.f, 1.f, &rt_denoise);
  value_of("memory", 0.f, 1.f, &rt_memory);
  value_of("ghosts", 0.f, 1.f, &rt_ghosts);
  value_of("smap", 0.f, 1.f, &rt_shadow_map);
  value_of("mat", 0.f, 1.f, &rt_materials);  // Dec 8 2026: materials at reflection hits  // Dec 8 2026: off-screen objects from the shadow map
  value_of("glass", 0.f, 1.f, &rt_glass);    // Dec 8 2026: RT reflections on glass (RtPocGlass)
  value_of("rays", 2.f, 16.f, &rt_rays);
  // "topfade=0|1": on-screen hits fade towards the screen top (1, as before) or keep their weight (0).
  // "jitter=0|1": the colour memory's lookup jitter (RtPocMemoryJitter otherwise).
  namespace rt = renodx::games::detroitbecomehuman::dlss::rt_poc;
  float top_fade = rt::ReflectionScreenTopFade() ? 1.f : 0.f;
  if (value_of("topfade", 0.f, 1.f, &top_fade)) rt::SetReflectionScreenTopFadeLive(top_fade >= 0.5f);
  float jitter = rt::ReflectionMemoryJitter() ? 1.f : 0.f;
  if (value_of("jitter", 0.f, 1.f, &jitter)) rt::SetReflectionMemoryJitterLive(jitter >= 0.5f ? 1 : 0);
  // "lamps=0|1" (Dec 9 2026): Off-Screen Objects also from the game's lamp shadow cameras (RtPocLampViews otherwise).
  float lamps = rt::ReflectionLampViews() ? 1.f : 0.f;
  if (value_of("lamps", 0.f, 1.f, &lamps)) rt::SetReflectionLampViewsLive(lamps >= 0.5f ? 1 : 0);
  // "lamphits=0|1" (Dec 10 2026): the game's lamps light RT material hits (RtPocLampHits otherwise).
  float lamp_hits = -1.f;
  if (value_of("lamphits", 0.f, 1.f, &lamp_hits)) rt::SetReflectionLampHitsLive(lamp_hits >= 0.5f ? 1 : 0);
  // "brdf=0|1" (Dec 10 2026): hits shaded with the game's BRDF (roughness / metal; RtPocBrdf otherwise);
  // "brdfview=1|2": the roughness / metal read as grey at hits (0 = shaded).
  float brdf = -1.f;
  float brdf_view = 0.f;
  value_of("brdf", 0.f, 1.f, &brdf);
  value_of("brdfview", 0.f, 2.f, &brdf_view);
  rt::SetReflectionBrdfLive(brdf < 0.f ? -1 : (brdf >= 0.5f ? 1 : 0), static_cast<int>(brdf_view + 0.5f));
  // "rtview=0..2" (Dec 10 2026): the reflection view live (0 game's own, 1 split, 2 ray traced), for auto-test A/B
  // runs of RT against the game's reflections; without the word the menu's RtPocView applies again.
  {
    static bool rt_view_set = false;
    float view = -1.f;
    value_of("rtview", 0.f, 2.f, &view);
    if (view >= 0.f) {
      rt::SetReflectionViewMode(static_cast<int>(view + 0.5f));
      rt_view_set = true;
    } else if (rt_view_set) {
      rt::SetReflectionViewMode(static_cast<int>(rt_view + 0.5f));
      rt_view_set = false;
    }
  }
  float lamp_gain = 1.f;
  value_of("lampgain", 0.f, 100.f, &lamp_gain);
  rt::SetReflectionLampGainLive(lamp_gain);
  float mat_part = 0.f;  // "matpart=0-3" (Dec 10 2026): leave one part of the material shading out (flicker hunt)
  value_of("matpart", 0.f, 5.f, &mat_part);
  rt::SetMaterialPartLive(static_cast<int>(mat_part + 0.5f));
  {
    // "probebox=x0,y0,x1,y1" (Dec 10 2026, the author's outlined areas): the flicker probe counts only inside this screen box
    // (output pixels); without the word, the whole screen.
    unsigned x0 = 0u, y0 = 0u, x1 = 0u, y1 = 0u;
    const auto at = find_word("probebox");
    if (at == std::string::npos || std::sscanf(text.c_str() + at, "%u,%u,%u,%u", &x0, &y0, &x1, &y1) != 4) {
      x0 = y0 = x1 = y1 = 0u;
    }
    rt::SetFlickerProbeBox(x0, y0, x1, y1);
  }
  float screen_mip = 1.5f;  // "screenmip=0-4" (Dec 10 2026): read the screen's colour at RT hits this blurred at least (1.5 default: flicker probe, Eden band 5.2 % -> 2.0 % jumps)
  value_of("screenmip", 0.f, 4.f, &screen_mip);
  rt::SetScreenMipLive(screen_mip);
  float sun_mask = 1.f;  // "sunmask=0" (Dec 10 2026): the sun ray at material hits as before (no shadow-map objects)
  value_of("sunmask", 0.f, 1.f, &sun_mask);
  rt::SetSunMaskOldLive(sun_mask < 0.5f);
  float prev_set = 0.f;  // "prevset=0|1" (Dec 11 2026): bind the previous present's set always (1; kills every material entry) or as before (0)
  value_of("prevset", 0.f, 1.f, &prev_set);
  rt::SetPrevSetLive(prev_set >= 0.5f);
  float mat_lum = 0.f;  // "matlum=1" (Dec 10 2026): material hits take the colour memory's brightness (off since Dec 12, item 24)
  value_of("matlum", 0.f, 1.f, &mat_lum);
  rt::SetMatLumOffLive(mat_lum < 0.5f);
  float hit_ibl = -1.f;  // not given: the ini's RtPocHitIbl  // "hitibl=0|1|2" (Dec 11 2026, rebuild Phase 3): the game's cubemaps as material hits' shiny ambient (2 = alone)
  value_of("hitibl", 0.f, 2.f, &hit_ibl);
  rt::SetHitIblLive(hit_ibl < 0.f ? -1 : static_cast<int>(hit_ibl + 0.5f));
  float mat_share = 0.f;  // "matshare=N" (Dec 11 2026): the material's share next to the colour memory, percent (0 = 100 since Dec 12; 75 = the old)
  value_of("matshare", 0.f, 100.f, &mat_share);
  rt::SetMatShareLive(static_cast<int>(mat_share));
  float mem_learn = 0.f;  // "memlearn=0|1" (Dec 11 2026): material-shaded hits teach the colour memory (SHaRC-style)
  value_of("memlearn", 0.f, 1.f, &mem_learn);
  rt::SetMemLearnLive(mem_learn >= 0.5f);
  float own_tex = 0.f;  // "owntex=0|1" (Dec 11 2026, S2): reused material numbers take DGI's cached texture number
  value_of("owntex", 0.f, 1.f, &own_tex);
  rt::SetOwnTexLive(own_tex >= 0.5f);
  float same_serial = 0.f;  // "sameserial=0|1" (Dec 11 2026): the mesh's same-set material also needs the set's allocation serial
  value_of("sameserial", 0.f, 1.f, &same_serial);
  rt::SetSameSerialLive(same_serial >= 0.5f);
  float trust_guard = 1.f;  // "trustguard=0|1" (Dec 11 2026): materials trusted across sets only on fills whose set a draw used
  value_of("trustguard", 0.f, 1.f, &trust_guard);
  rt::SetTrustGuardLive(trust_guard >= 0.5f);
  float prev_alt = 1.f;  // "prevalt=0|1" (Dec 13 2026): a fill binding the last present's set uses its previous fill's alt material (0 = old)
  value_of("prevalt", 0.f, 1.f, &prev_alt);
  rt::SetPrevAltLive(prev_alt >= 0.5f);
  float mirror_direct = 0.f;  // "mirrordirect=0|1" (Dec 13 2026): same-set / alt materials read from the bound set (0 = only through the mesh's cache)
  value_of("mirrordirect", 0.f, 1.f, &mirror_direct);
  rt::SetMirrorDirectLive(mirror_direct >= 0.5f);
  float mat_prime = 1.f;  // "matprime=0|1" (Dec 13 2026): every fresh instance's material stored before the trace (0 = only when a ray hits it)
  value_of("matprime", 0.f, 1.f, &mat_prime);
  rt::SetMatPrimeLive(mat_prime >= 0.5f);
  float tex_slots = 1.f;  // "texslots=0|1" (Dec 13 2026): one DGI texture slot per view + sampler (0 = per view, re-assigned on a sampler change)
  value_of("texslots", 0.f, 1.f, &tex_slots);
  rt::SetTexSlotsLive(tex_slots >= 0.5f);
  float ray_cone = 1.f;  // "raycone=0|1" (Dec 13 2026, 1 default): material hits' texture level from the full ray cone (0 = the fixed 2 mm texel)
  value_of("raycone", 0.f, 1.f, &ray_cone);
  rt::SetRayConeLive(ray_cone >= 0.5f);
  float ghost_cam = 1.f;  // "ghostcam=0|1" (Dec 12 2026, root cause C): remembered objects with the game's exact camera (1) or the chained one (0)
  value_of("ghostcam", 0.f, 1.f, &ghost_cam);
  rt::SetGhostExactCameraLive(ghost_cam >= 0.5f);
  float shine_caps = 0.f;  // "shinecaps=0|1" (Dec 12 2026, item 36): Material Shine's old highlight floor and 4x cap
  value_of("shinecaps", 0.f, 1.f, &shine_caps);
  rt::SetShineCapsLive(shine_caps >= 0.5f);
  float ghost_rules = 1.f;  // "ghostrules=0|1" (Dec 12 2026, items 27, 28, 32): root C's workarounds only without the exact view (1) or always (0)
  value_of("ghostrules", 0.f, 1.f, &ghost_rules);
  rt::SetGhostRulesLive(ghost_rules >= 0.5f);
  float tex_mirror = 1.f;  // "texmirror=0|1" (Dec 12 2026, item 23): DGI's own texture array for remembered materials (1) or the old cached numbers (0)
  value_of("texmirror", 0.f, 1.f, &tex_mirror);
  rt::SetTexMirrorLive(tex_mirror >= 0.5f);
  float sun_scene = 1.f;  // "sunscene=0|1" (Dec 12 2026, root cause D): RT sun shadows trace this frame's scene (1) or the last (0)
  value_of("sunscene", 0.f, 1.f, &sun_scene);
  rt::SetSunThisFrameLive(sun_scene >= 0.5f);
  float sun_model = 1.f;  // "sunmodel=0|1" (Dec 12 2026, item 26): material hits lit by the game's sun term (1) or the fitted scale (0)
  value_of("sunmodel", 0.f, 1.f, &sun_model);
  rt::SetSunGameModelLive(sun_model >= 0.5f);
  float ao_scene = 0.f;  // "aoscene=0|1" (Dec 12 2026): RT AO traces this frame's scene (1) or the last finished (0, default)
  value_of("aoscene", 0.f, 1.f, &ao_scene);
  rt::SetAoThisFrameLive(ao_scene >= 0.5f);
  float sun_soft = -1.f;  // not given: the ini's RtPocSunSoft  // "sunsoft=0|1" (Dec 11 2026, rebuild Phase 3): the game's sun shadow filter width at material hits
  // Only while given (the window's Soft Sun Shadows owns the value otherwise).
  if (value_of("sunsoft", 0.f, 1.f, &sun_soft)) rt::SetSunSoftLive(sun_soft >= 0.5f ? 1 : 0);
  float lamp_check = 0.f;  // "lampcheck=1": placement proof (lamp-view copies of on-screen objects placed too)
  value_of("lampcheck", 0.f, 1.f, &lamp_check);
  rt::SetReflectionLampCheckLive(lamp_check >= 0.5f);
  // Culling probe (Dec 9 2026, test builds; dlss/cull_probe.hpp): "camscan=N" scans memory for the main camera,
  // "watch=N addr=0x... rw=1|3 len=1|2|4|8" watches an address with a debug register for 3 s (addr 0 = the main
  // camera's mapped _mView). A new N runs it again.
  if constexpr (renodx::games::detroitbecomehuman::kTestLogs) {
    namespace cull = renodx::games::detroitbecomehuman::dlss::cull_probe;
    static float last_scan = 0.f, last_watch = 0.f;
    float scan = last_scan, watch = last_watch;
    if (value_of("camscan", 0.f, 1000.f, &scan) && scan != last_scan) {
      last_scan = scan;
      if (scan > 0.f) cull::RequestScan();
    }
    if (value_of("watch", 0.f, 1000.f, &watch) && watch != last_watch) {
      last_watch = watch;
      std::uintptr_t address = 0u;
      if (const auto at = find_word("addr"); at != std::string::npos) {
        address = static_cast<std::uintptr_t>(std::strtoull(text.c_str() + at, nullptr, 16));
      }
      float rw = 1.f, len = 4.f;
      value_of("rw", 1.f, 3.f, &rw);
      value_of("len", 1.f, 8.f, &len);
      if (watch > 0.f) cull::RequestWatch(address, static_cast<int>(rw), static_cast<int>(len));
    }
    // "widen=R" (metres, 0-100): Wider Culling's distance for this session (needs the hook: the setting on at start).
    float widen = rt_widen_test;
    if (value_of("widen", 0.f, 100.f, &widen)) rt_widen_test = widen;  // (above 30 m: broke rigging in the park)
    // Dec 9 2026 ~19:30: "widenmode=0|1" (0 = the first version: the game's own planes moved; 1 = only the box test
    // sees the wider planes, default) and "widensites=0x1FFF" (hex: which of the box test's call sites get the wider
    // box; bit 12 = any other caller).
    namespace cull_widen_test = renodx::games::detroitbecomehuman::dlss::cull_widen;
    // "widennear=R" / "widenside=R" (Dec 9 2026 evening): near plane / side planes on their own (left out: the metres).
    float widen_near = -1.f, widen_side = -1.f;
    (void)value_of("widennear", 0.f, 100.f, &widen_near);
    (void)value_of("widenside", 0.f, 100.f, &widen_side);
    cull_widen_test::SetNearSideTest(widen_near, widen_side);
    // "widennearcallers=0x.." (hex; bit i = main-camera builder i in the log's order): which builders' frustums get
    // the near plane moved (with "widennear=R"); left out = all.
    const auto near_callers_at = find_word("widennearcallers");
    cull_widen_test::SetNearCallers(near_callers_at != std::string::npos
                                        ? static_cast<std::uint32_t>(std::strtoul(text.c_str() + near_callers_at, nullptr, 16))
                                        : 0xFFu);
    float widen_mode = 0.f;  // (a word left out = its default)
    (void)value_of("widenmode", 0.f, 1.f, &widen_mode);
    cull_widen_test::SetMode(static_cast<int>(widen_mode + 0.5f));
    const auto sites_at = find_word("widensites");
    cull_widen_test::SetSites(sites_at != std::string::npos
                                  ? static_cast<std::uint32_t>(std::strtoul(text.c_str() + sites_at, nullptr, 16))
                                  : cull_widen_test::kDefaultSites);
  }
  // "glassview=0-2" (Dec 8 2026, RT glass): the glass composite's debug view (1 tints the changed pixels, 2 the change).
  float glass_view = 0.f;
  // 3 (Dec 12 2026): the glass match check (RtPocGlassCheck=1): matched green, other depth yellow, phantom red, missed blue.
  if (value_of("glassview", 0.f, 3.f, &glass_view)) rt::SetGlassDebugView(static_cast<int>(glass_view));
  // "glasshist=0|1" (Dec 9 2026 evening): the glass history (steadies RT glass reflections), on unless 0.
  float glass_history = 1.f;
  (void)value_of("glasshist", 0.f, 1.f, &glass_history);
  rt::SetGlassHistoryLive(glass_history >= 0.5f);
  // "glassall=0|1": every static see-through object on screen counts as glass (which surfaces the glass rule misses).
  float glass_all = 0.f;
  if (value_of("glassall", 0.f, 1.f, &glass_all)) rt::SetGlassTestAll(glass_all >= 0.5f);
  // "glassmove=0|1|2": moving glass none / not on characters (default) / all (Dec 8 2026, hair showed as glass).
  float glass_move = 1.f;
  if (value_of("glassmove", 0.f, 2.f, &glass_move)) rt::SetGlassMovingRule(static_cast<int>(glass_move));
  // "glassfog=0|1" the game's fog on the glass change; "glassconst=0|1" the glass shaders' own F0 / roughness.
  float glass_fog = 1.f, glass_const = 1.f;
  if (value_of("glassfog", 0.f, 1.f, &glass_fog)) rt::SetGlassFog(glass_fog >= 0.5f);
  if (value_of("glassconst", 0.f, 1.f, &glass_const)) rt::SetGlassShaderConstants(glass_const >= 0.5f);
  // "setforget=0|1" (Dec 9 2026, speed A/B of RT review fix 2): allocations forget the sets' slot maps or not.
  float set_forget = 1.f;
  if (value_of("setforget", 0.f, 1.f, &set_forget)) rt::SetSetForget(set_forget >= 0.5f);
  // "deferslot=0|1" (Dec 9 2026, speed A/B): draw records get their position slot at submit (1) or when recorded (0).
  float defer_slot = 1.f;
  if (value_of("deferslot", 0.f, 1.f, &defer_slot)) rt::SetDeferSlots(defer_slot >= 0.5f);
  float glass_coarse = 0.f;  // "glasscoarse=0|1|2": coarse colours on glass: none (default since Dec 10), capped, in full
  if (value_of("glasscoarse", 0.f, 2.f, &glass_coarse)) rt::SetGlassCoarse(static_cast<int>(glass_coarse + 0.5f));
  float glass_virtual = 1.f;  // "glassvirtual=0|1" (Dec 10 2026): glass history follows the reflection (1) or the pane (0)
  value_of("glassvirtual", 0.f, 1.f, &glass_virtual);
  rt::SetGlassVirtual(glass_virtual >= 0.5f);
  float glass_small = 0.f;  // "glasssmall=0|1" (Dec 11 2026): small glass (every triangle side < 10 cm: shards) left out (0) or kept (1)
  value_of("glasssmall", 0.f, 1.f, &glass_small);
  rt::SetGlassSmall(glass_small >= 0.5f);
  float glass_corner = 1.f;  // "glasscorner=1" (Dec 12 2026): glass camera rays through the pixel corner, as before
  value_of("glasscorner", 0.f, 1.f, &glass_corner);
  rt::SetGlassCorner(glass_corner >= 0.5f);
  float glass_depth = 0.f;  // "glassdepth=0" (Dec 12 2026): count the raster check but keep unconfirmed glass pixels
  value_of("glassdepth", 0.f, 1.f, &glass_depth);
  rt::SetGlassDepthCheck(glass_depth >= 0.5f);
  float glass_jit = 0.f;  // "glassjit=0|1|2" (Dec 12 2026): glass camera rays without / with / with the negated frame jitter
  value_of("glassjit", 0.f, 2.f, &glass_jit);
  rt::SetGlassJitterMode(static_cast<int>(glass_jit + 0.5f));
  float sssr_early = 0.f;  // "sssrearly=0|1" (Dec 11 2026): SSSR stops a wave's search when <= 4 rough rays are left (AMD FidelityFX SSSR)
  // Only when the word is present (the Reflections setting "Early Exit" decides otherwise).
  if (value_of("sssrearly", 0.f, 1.f, &sssr_early)) {
    renodx::games::detroitbecomehuman::dlss::sssr::g_early_exit.store(sssr_early >= 0.5f, std::memory_order_relaxed);
  }
  float cache_layers = 0.f;  // "cachelayers=1|2" (Dec 12 2026, band-aid item 13): the reflection cache's layers (0 = 1)
  value_of("cachelayers", 0.f, 2.f, &cache_layers);
  renodx::games::detroitbecomehuman::dlss::sssr::g_cache_layers_test.store(static_cast<std::uint32_t>(cache_layers + 0.5f),
                                                                         std::memory_order_relaxed);
  float frame_match = 1.f;  // "framematch=0|1" (Dec 12 2026, item 22): the reflection cache's camera by the game frame number (1) or by motion tolerances (0)
  value_of("framematch", 0.f, 1.f, &frame_match);
  renodx::games::detroitbecomehuman::dlss::sssr::g_frame_match.store(frame_match >= 0.5f, std::memory_order_relaxed);
  float cache_fill = 1.f;  // "cachefill=0|1" (Dec 12 2026, item 13): 0 skips the cache's hole-filling pass
  value_of("cachefill", 0.f, 1.f, &cache_fill);
  renodx::games::detroitbecomehuman::dlss::sssr::g_cache_fill_test.store(cache_fill < 0.5f ? 1u : 0u,
                                                                       std::memory_order_relaxed);
  float glass_strong = 0.f;  // "glassstrong=1": strong glass's ray-traced part in full
  if (value_of("glassstrong", 0.f, 1.f, &glass_strong)) rt::SetGlassStrong(glass_strong >= 0.5f);
  // "reproj=0-5": the noise filter's history reprojection (0 AMD's, 1 surface motion only, 2 by roughness,
  // 3 AMD's with the hit motion averaged over 5x5 pixels, 4 rule 3's only as far as the camera moves, 5 rule 4 above
  // a motion range, 6 rule 1 keeping a failed history for at most 4 frames instead of dropping it).
  float rule = static_cast<float>(rt::ReflectionDenoiseRule());
  if (value_of("reproj", 0.f, 6.f, &rule)) rt::SetReflectionDenoiseRuleLive(static_cast<int>(rule));
  // Rule 5 (Dec 4 2026): rule 1 under "movefrom=" pixels of motion per frame (SSR pass pixels), rule 4's hit motion
  // fully from "movefull=" (defaults 1 and 3; the "motion of static surfaces" line shows what the camera does).
  // Not rounded to whole numbers (quarter pixels count).
  const auto pixels_of = [&text, &find_word](std::string_view key, float* out) {
    const auto position = find_word(key);
    if (position == std::string::npos) return false;
    const char* begin = text.c_str() + position;
    char* end = nullptr;
    const float value = std::strtof(begin, &end);
    if (end == begin || !std::isfinite(value)) return false;
    *out = std::clamp(value, 0.f, 15.75f);
    return true;
  };
  std::pair<float, float> move = rt::ReflectionDenoiseMotionRange();
  const bool move_from = pixels_of("movefrom", &move.first);
  const bool move_full = pixels_of("movefull", &move.second);
  if (move_from || move_full) rt::SetReflectionDenoiseMotionRangeLive(move.first, move.second);
  // "shiny=0-100" (Dec 4 2026, the elevator's milky mirror walls): pixels whose specular weight times the reflection
  // intensity is over this percent teach the colour memory nothing (0 = off, as before).
  // A change clears the colour memory and the surface / object colours (SetReflectionShinySkipLive).
  float shiny = static_cast<float>(rt::ReflectionShinySkip());
  if (value_of("shiny", 0.f, 100.f, &shiny)) rt::SetReflectionShinySkipLive(static_cast<int>(shiny));
  // "shinyrough=0-15" (Dec 5 2026, the LED-wall corridor): only pixels smoother than that many 0.05 steps of roughness
  // count as mostly reflection (2 = real mirrors only, the default; 0 = the Dec 4 rule). Clears the memory as "shiny=".
  float shiny_rough = static_cast<float>(rt::ReflectionShinyRough());
  if (value_of("shinyrough", 0.f, 15.f, &shiny_rough)) {
    rt::SetReflectionShinyRoughLive(static_cast<int>(shiny_rough + 0.5f));
  }
  // "subtract=0|1" (Dec 5 2026, the proper mirror fix): the memory learns the screen colour minus our last
  // reflection there; the rule above then only decides while the denoiser has no history. Clears the memory.
  float subtract = rt::ReflectionMirrorSubtract() ? 1.f : 0.f;
  if (value_of("subtract", 0.f, 1.f, &subtract)) rt::SetReflectionMirrorSubtractLive(subtract >= 0.5f ? 1 : 0);
  // "budgetmb=N" (Dec 5 2026): pretend the video-memory budget is N MB for the RT pools (0 = the real one).
  float budget_mb = 0.f;
  if (value_of("budgetmb", 0.f, 65536.f, &budget_mb)) {
    rt::SetPoolBudgetTestMb(static_cast<std::uint32_t>(budget_mb + 0.5f));
    reshade::log::message(reshade::log::level::info,
                          std::format("Detroit RT reflections test: video-memory budget for the RT pools {} MB (0 = "
                                      "the real one).", static_cast<std::uint32_t>(budget_mb + 0.5f)).c_str());
  }
  // Dec 4 2026 (the white sheet over the Hostage hallway's ceiling, colour memory on only): the colour memory's parts
  // one by one, and the trace's debug view. "cells=0|1" the memory cells, "surface=0|1" the triangle groups' surface
  // colours, "objects=0|1" the objects' average colours, "distmap=0|1" the sky and distance map, "pastchars=0|1"
  // tracing again past characters, "holes=0|1" stepping through see-through hits, "cap=0|1" the highlight cap,
  // "view=0-4" the trace's debug view (3 = the why map: each pixel's first-ray source in its colour).
  float part = rt::ReflectionMemoryCells() ? 1.f : 0.f;
  if (value_of("cells", 0.f, 1.f, &part)) rt::SetReflectionMemoryCellsLive(part >= 0.5f);
  part = 1.f;
  if (value_of("surface", 0.f, 1.f, &part)) rt::SetReflectionSurfaceColoursLive(part >= 0.5f);
  part = 1.f;
  if (value_of("objects", 0.f, 1.f, &part)) rt::SetReflectionObjectColoursLive(part >= 0.5f);
  part = 1.f;
  if (value_of("distmap", 0.f, 1.f, &part)) rt::SetReflectionDistanceMapLive(part >= 0.5f);
  part = 1.f;
  if (value_of("pastchars", 0.f, 1.f, &part)) rt::SetReflectionSeeThroughLive(part >= 0.5f);
  part = 1.f;
  if (value_of("holes", 0.f, 1.f, &part)) rt::SetReflectionHolesLive(part >= 0.5f);
  part = 1.f;
  if (value_of("cap", 0.f, 1.f, &part)) rt::SetReflectionCapLive(part >= 0.5f);
  part = 0.f;
  if (value_of("view", 0.f, 4.f, &part)) rt::SetReflectionDebugView(static_cast<int>(part));
  // "cavg=0|1" (Dec 4 2026): the object and surface colours average each frame's samples (1, the default) or take
  // them one by one, the last writer of a frame winning (0, the rule before).
  part = 1.f;
  if (value_of("cavg", 0.f, 1.f, &part)) rt::SetReflectionColourAverageLive(part >= 0.5f);
  // Dec 4 2026 night (the one-frame pops by Connor): "stability=N" the noise filter's temporal stability in percent
  // (70 = as before; higher holds the last frames more firmly against a one-frame change, and lags more), "copies=0|1"
  // same-spot copies of remembered objects kept (0) or left out (1, the default; Unreal's ray-tracing culling of
  // instances is a known source of such flicker).
  float stability = rt::ReflectionDenoiseStability(0.7f) * 100.f;
  if (value_of("stability", 0.f, 1000.f, &stability)) rt::SetReflectionDenoiseStabilityLive(stability * 0.01f);
  float copies = rt::ReflectionGhostCopiesOut() ? 1.f : 0.f;
  if (value_of("copies", 0.f, 1.f, &copies)) rt::SetReflectionGhostCopiesTestLive(copies >= 0.5f ? 1 : 0);
  // Later that night (every fourth frame while walking, a moving mesh's share of a tile jumped for one frame): "mask=N"
  // what the rays may hit (255 everything, 1 static meshes only, 2 moving only, 0 nothing; the F6 probe), "movers=N"
  // moving instances left out by what this frame did to their structure (bits: 1 first built, 2 another object's
  // positions, 4 left with earlier positions; 0 none, the default).
  float mask = static_cast<float>(rt::ReflectionRayMask());
  if (value_of("mask", 0.f, 255.f, &mask)) rt::SetReflectionRayMaskLive(static_cast<std::uint32_t>(std::lround(mask)));
  float movers = static_cast<float>(rt::ReflectionMoversTest());
  if (value_of("movers", 0.f, 7.f, &movers)) rt::SetReflectionMoversTestLive(static_cast<std::uint32_t>(std::lround(movers)));
  // "cutlate=0|1": at a camera cut the game confirms one frame late, the RT denoiser drops its history then (1, the
  // default) or keeps it (0, the rule before: the old view faded out for about a second).
  float cut_late = rt::ReflectionLateCutReset() ? 1.f : 0.f;
  if (value_of("cutlate", 0.f, 1.f, &cut_late)) rt::SetReflectionLateCutResetLive(cut_late >= 0.5f);
  // "aocut=0|1" (RTAO at camera cuts): no AO trace with a held jump's camera and a history restart at the confirmed
  // jump (1, the default) or the rule before (0: those frames traced several metres off, kept about a second).
  float ao_cut = rt::AoCutSkip() ? 1.f : 0.f;
  if (value_of("aocut", 0.f, 1.f, &ao_cut)) rt::SetAoCutSkipLive(ao_cut >= 0.5f);
  // "cutboost=0|1": after a camera switch the next fills may build 5x the new meshes (1, the default) or 50 (0).
  float cut_boost = rt::ReflectionCutBoost() ? 1.f : 0.f;
  if (value_of("cutboost", 0.f, 1.f, &cut_boost)) rt::SetReflectionCutBoostLive(cut_boost >= 0.5f);
  // "gicut=0|1": RT GI drops its history again at the confirmed camera jump (1, the default) or keeps the held
  // frame's samples (0, the rule before).
  float gi_cut = rt::GiCutLate() ? 1.f : 0.f;
  if (value_of("gicut", 0.f, 1.f, &gi_cut)) rt::SetGiCutLateLive(gi_cut >= 0.5f);
  // "wide=0|1" (Dec 4 2026 night, the author's AO "big shadow going right through it vertically"): the remembered objects'
  // wide check (a copy stored a few cm off an object on screen is that object) on (1, the default) or off (0).
  float wide = rt::ReflectionGhostWide() ? 1.f : 0.f;
  if (value_of("wide", 0.f, 1.f, &wide)) rt::SetReflectionGhostWideLive(wide >= 0.5f);
  // Dec 4 2026 night (the dark strip over the bedroom's framed picture): "aomask=0|1|2" what RTAO's rays may hit (0
  // everything, 1 static scenery only, 2 moving objects only; the F5 set's test mask), "aoprobe=x,y" the AO ray probe
  // at that screen spot (fractions of the width and height; "aoprobe=0" off): 64 extra rays per frame from there and
  // a 5-s "AO probe:" line naming each object they hit.
  // "shadowset=0|1" (Dec 12 2026, root cause A): the contact capture takes the game's shadow maps from the command
  // buffer's last set-1 bind holding them (1, the default) or from the last set-1 bind of any draw (0, the old rule).
  {
    namespace contact_ns = renodx::games::detroitbecomehuman::dlss::contact;
    float shadow_set = contact_ns::g_shadow_set_any_bind.load(std::memory_order_relaxed) ? 0.f : 1.f;
    if (value_of("shadowset", 0.f, 1.f, &shadow_set)) {
      contact_ns::g_shadow_set_any_bind.store(shadow_set < 0.5f, std::memory_order_relaxed);
    }
    // "shadowdefer=0|1" (Dec 12 2026): a capture made before its command buffer bound the maps waits for that bind (1,
    // the default) or takes the last-known maps at once (0, the old rule).
    float shadow_defer = contact_ns::g_shadow_defer.load(std::memory_order_relaxed) ? 1.f : 0.f;
    if (value_of("shadowdefer", 0.f, 1.f, &shadow_defer)) {
      contact_ns::g_shadow_defer.store(shadow_defer >= 0.5f, std::memory_order_relaxed);
    }
    // "framerule=0|1" (Dec 12 2026, items 15, 18, 20): the game's resources in a capture used only in its frame and the
    // next (1, the default; the destroy rule) or the old time windows (0).
    float frame_rule = contact_ns::g_frame_rule.load(std::memory_order_relaxed) ? 1.f : 0.f;
    if (value_of("framerule", 0.f, 1.f, &frame_rule)) {
      contact_ns::g_frame_rule.store(frame_rule >= 0.5f, std::memory_order_relaxed);
    }
  }
  namespace xegtao = renodx::games::detroitbecomehuman::dlss::xegtao;
  float ao_mask = static_cast<float>(xegtao::g_rtao_test_mask.load(std::memory_order_relaxed));
  if (value_of("aomask", 0.f, 3.f, &ao_mask)) xegtao::g_rtao_test_mask.store(static_cast<int>(ao_mask), std::memory_order_relaxed);
  // "aoback=0|1" (Dec 5 2026): RTAO rays skip back-facing triangles (xegtao_state.hpp g_rtao_back_faces).
  float ao_back = static_cast<float>(xegtao::g_rtao_back_faces.load(std::memory_order_relaxed));
  if (value_of("aoback", 0.f, 1.f, &ao_back)) {
    xegtao::g_rtao_back_faces.store(ao_back >= 0.5f ? 1 : 0, std::memory_order_relaxed);
  }
  // "aoghosts=0|1" (Dec 5 2026): RTAO rays leave out remembered objects (0, the default) or hit them (1, as before).
  float ao_ghosts = static_cast<float>(xegtao::g_rtao_ghosts.load(std::memory_order_relaxed));
  if (value_of("aoghosts", 0.f, 1.f, &ao_ghosts)) {
    xegtao::g_rtao_ghosts.store(ao_ghosts >= 0.5f ? 1 : 0, std::memory_order_relaxed);
  }
  reshade::log::message(reshade::log::level::info,
                        xegtao::g_rtao_ghosts.load(std::memory_order_relaxed) == 1
                            ? "Detroit RT AO test: AO rays hit remembered objects (as before)."
                            : "Detroit RT AO test: AO rays leave out remembered objects.");
  // "aoscreen=0|1" (Dec 5 2026): RTAO skips static hits in front of the visible depth (1, the default) or not (0).
  float ao_screen = static_cast<float>(xegtao::g_rtao_screen_check.load(std::memory_order_relaxed));
  if (value_of("aoscreen", 0.f, 1.f, &ao_screen)) {
    xegtao::g_rtao_screen_check.store(ao_screen >= 0.5f ? 1 : 0, std::memory_order_relaxed);
  }
  reshade::log::message(reshade::log::level::info,
                        xegtao::g_rtao_screen_check.load(std::memory_order_relaxed) == 1
                            ? "Detroit RT AO test: hidden-hit check on."
                            : "Detroit RT AO test: hidden-hit check off.");
  if (const auto at = find_word("aoprobe"); at != std::string::npos) {
    const char* begin = text.c_str() + at;
    char* end = nullptr;
    const float x = std::strtof(begin, &end);
    float y = -1.f;
    if (end != begin && *end == ',') {
      const char* y_begin = end + 1;
      char* y_end = nullptr;
      y = std::strtof(y_begin, &y_end);
      if (y_end == y_begin) y = -1.f;
    }
    const bool on = std::isfinite(x) && std::isfinite(y) && x > 0.f && x < 1.f && y > 0.f && y < 1.f;
    xegtao::g_rtao_probe_x.store(on ? x : -1.f, std::memory_order_relaxed);
    xegtao::g_rtao_probe_y.store(on ? y : -1.f, std::memory_order_relaxed);
  }
  // "cutpics=0|1" (Dec 4 2026 night; the author: "false camera cuts while just walking"): the cut pictures tool
  // (dlss/cut_pictures.hpp: at each cut the game or the camera check sees, 5 frames around it side by side).
  namespace cut_pictures = renodx::games::detroitbecomehuman::dlss::cut_pictures;
  float cut_pics = cut_pictures::g_enabled.load(std::memory_order_relaxed) ? 1.f : 0.f;
  if (value_of("cutpics", 0.f, 1.f, &cut_pics)) cut_pictures::g_enabled.store(cut_pics >= 0.5f, std::memory_order_relaxed);
  // "stillkeep=0|1" (Dec 4 2026 night): keep the upscaler's history at a game reset without a camera jump
  // (sssr_state.hpp g_keep_still_reset).
  namespace sssr_keep = renodx::games::detroitbecomehuman::dlss::sssr;
  float still_keep = sssr_keep::g_keep_still_reset.load(std::memory_order_relaxed) ? 1.f : 0.f;
  if (value_of("stillkeep", 0.f, 1.f, &still_keep)) {
    sssr_keep::g_keep_still_reset.store(still_keep >= 0.5f, std::memory_order_relaxed);
  }
  SyncRtSettings();
  reshade::log::message(
      reshade::log::level::info,
      std::format("Detroit RT reflections test: noise filter {:.0f}, colour memory {:.0f}, ghosts {:.0f}, rays {:.0f}, "
                  "screen-top fade {}, memory jitter {}, filter reprojection rule {}, mostly-reflection skip {}% (0 = "
                  "off), memory cells {}, surface colours {}, object colours {}, distance map {}, past characters {}, "
                  "see-through hits {}, highlight cap {}, debug view {}, colour averaging {}, noise filter stability "
                  "{:.0f}%, same-spot copies of remembered objects {}, ray mask {}, moving meshes left out {}, late cut "
                  "restart {}, AO at camera cuts {}, build boost at camera switches {}, GI at camera cuts {}, wide check "
                  "of remembered objects {}, AO rays hit {} ({}), AO probe {}, cut pictures {}, upscaler history kept at "
                  "game resets without a camera jump {} (this session only).",
                  rt_denoise, rt_memory, rt_ghosts, rt_rays, rt::ReflectionScreenTopFade() ? "on" : "off",
                  rt::ReflectionMemoryJitter() ? "on" : "off", rt::ReflectionDenoiseRule(), rt::ReflectionShinySkip(),
                  rt::ReflectionMemoryCells() ? "on" : "off", rt::ReflectionSurfaceColours() ? "on" : "off",
                  rt::ReflectionObjectColours() ? "on" : "off", rt::ReflectionDistanceMap() ? "on" : "off",
                  rt::ReflectionSeeThrough() ? "on" : "off", rt::ReflectionHoleHops() > 0 ? "on" : "off",
                  rt::ReflectionHighlightCap() > 0.f ? "on" : "off", rt::ReflectionDebugView(),
                  rt::ReflectionColourAverage() ? "on" : "off", rt::ReflectionDenoiseStability(0.7f) * 100.f,
                  rt::ReflectionGhostCopiesOut() ? "left out" : "kept", rt::ReflectionRayMask(),
                  rt::ReflectionMoversTest(), rt::ReflectionLateCutReset() ? "on" : "off",
                  rt::AoCutSkip() ? "on" : "off", rt::ReflectionCutBoost() ? "on" : "off",
                  rt::GiCutLate() ? "on" : "off", rt::ReflectionGhostWide() ? "on" : "off",
                  xegtao::g_rtao_test_mask.load(std::memory_order_relaxed) == 1
                      ? "static only"
                      : (xegtao::g_rtao_test_mask.load(std::memory_order_relaxed) == 2   ? "moving only"
                         : xegtao::g_rtao_test_mask.load(std::memory_order_relaxed) == 3 ? "not alpha-tested only"
                                                                                          : "everything"),
                  xegtao::g_rtao_back_faces.load(std::memory_order_relaxed) == 1 ? "front faces only"
                                                                                  : "front and back faces",
                  xegtao::g_rtao_probe_x.load(std::memory_order_relaxed) >= 0.f
                      ? std::format("at ({:.3f}, {:.3f})", xegtao::g_rtao_probe_x.load(std::memory_order_relaxed),
                                    xegtao::g_rtao_probe_y.load(std::memory_order_relaxed))
                      : std::string("off"),
                  cut_pictures::g_enabled.load(std::memory_order_relaxed) ? "on" : "off",
                  sssr_keep::g_keep_still_reset.load(std::memory_order_relaxed) ? "on" : "off")
          .c_str());
}
#endif  // DETROIT_RT_POC
#endif  // DETROIT_TEST_TOOLS

// The code for the shaders, once per present. Logs one "Detroit motion blur:" line when the choice changes, then
// every 30 s while a DGI shutter is on (the rendered frame rate and the streak length it gives).
std::uint32_t UpdateMotionBlurCode() {
  const bool on = ModEffectsOn();
  const int shutter = on ? std::clamp(static_cast<int>(std::lround(motion_blur_shutter)), 0, 2) : 0;
  const bool improved = on && motion_blur_quality >= 0.5f;
  bool generating = false;
#ifdef DETROIT_UPSCALER_FSR
  if (shutter == 1) generating = renodx::games::detroitbecomehuman::dlss::fg_swapchain::GeneratingNow();
#endif
  const double measured_seconds = motion_blur_frame_seconds.load(std::memory_order_relaxed);
  const double frame_seconds = measured_seconds > 0.0 ? measured_seconds : 1.0 / 60.0;
  double fraction = 0.0;  // 0 = the game's own length
  if (shutter == 1) {
    // Camera: a 180-degree shutter, half of each frame. With frame generation on (one generated frame per game
    // present), the frame rate played is the rate on screen, twice the rendered one. Every frame shown, real or
    // generated, carries the blur of the rendered frame it comes from, so half of a rendered frame would look like a
    // 360-degree shutter on screen: a quarter is 180 degrees at the rate on screen. The shorter blur also leaves the
    // generated frames cleaner edges to work from.
    fraction = generating ? 0.25 : 0.5;
  } else if (shutter == 2) {
    // Film: a 24 fps camera with a 180-degree shutter exposes 1/48 s, whatever the frame rate played. Frame
    // generation does not change it: the motion vectors, and so the streaks, are per rendered frame.
    fraction = (1.0 / 48.0) / frame_seconds;
  }
  std::uint32_t code = 0u;
  if (shutter != 0) {
    // Up to 8 frames' worth (Film above ~384 fps): the game's clamps already hold every streak at its longest there.
    code = static_cast<std::uint32_t>(std::clamp(
        std::llround(fraction * 1024.0), 1ll, static_cast<long long>(kMotionBlurShutterMask)));
  }
  if (improved) code |= kMotionBlurImprovedBit;
  // Test-only views: 1 = the velocities the final pass can read, 2 = Improved's own values.
  if (on && motion_blur_debug_view >= 1.5f) code |= 1u << 15u;
  else if (on && motion_blur_debug_view >= 0.5f) code |= 1u << 14u;
#ifdef DETROIT_TEST_TOOLS
  // "alternate=1" (test build): blur on for 30 s, off for 30 s, and so on. Off = a shutter of 1/1024 of a frame (the
  // shortest DGI shutter: no visible streak; a frame the game itself leaves unblurred stays so).
  {
    static std::uint64_t alternate_start_ms = 0u;
    static bool alternate_off = false;
    if (on && motion_blur_alternate >= 0.5f) {
      const std::uint64_t now_alt = GetTickCount64();
      if (alternate_start_ms == 0u) alternate_start_ms = now_alt;
      const bool off = ((now_alt - alternate_start_ms) / 30000u) % 2u == 1u;
      if (off) code = 1u;
      if (off != alternate_off) {
        alternate_off = off;
        reshade::log::message(reshade::log::level::info,
                              std::format("Detroit motion blur test: alternate: motion blur {} now.",
                                          off ? "OFF" : "ON")
                                  .c_str());
      }
    } else {
      alternate_start_ms = 0u;
      alternate_off = false;
    }
  }
#endif

  static int logged_key = 1;  // Game / Game: nothing is logged until a setting changes
  static std::uint64_t next_log_ms = 0u;
  const int key = 1 + shutter + (improved ? 4 : 0) + (generating ? 8 : 0);
  const std::uint64_t now_ms = GetTickCount64();
  // Test build only (Dec 3 2026): the change line and the 30-s repeat.
  if (renodx::games::detroitbecomehuman::kTestLogs
      && (key != logged_key || (shutter != 0 && now_ms >= next_log_ms))) {
    logged_key = key;
    next_log_ms = now_ms + 30000u;
    static constexpr const char* kShutterNames[] = {"Game", "Camera", "Film 24 fps"};
    const std::string length =
        shutter == 0 ? std::string("the game's own length (0.5x one frame's motion x the game's strength)")
                     : std::format("{:.2f}x one rendered frame's motion", (code & kMotionBlurShutterMask) / 1024.0);
    reshade::log::message(
        reshade::log::level::info,
        std::format("Detroit motion blur: shutter {}, quality {}{}; game {:.1f} fps{}; streaks {}.",
                    kShutterNames[shutter], improved ? "Improved" : "Game", on ? "" : " (mod effects off)",
                    1.0 / frame_seconds, generating ? " (frame generation on)" : "", length)
            .c_str());
  }
  return code;
}
#endif

std::uint32_t GetRuntimeFlags() { return GetRuntimeFlags(shader_injection); }

