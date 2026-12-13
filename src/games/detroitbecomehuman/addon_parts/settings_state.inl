// Settings values (the [renodx-preset1] globals) and their Sync functions.
// Part of addon.cpp: included at its original place inside addon.cpp's anonymous namespace (rebuild
// Phase 2, Dec 11 2026: the code was moved unchanged, in the same order; not a standalone header).


#ifdef DETROIT_EFFECTS_ADDON
constexpr bool kEffectsAddon = true;
#else
constexpr bool kEffectsAddon = false;
#endif

constexpr float OUTPUT_MODE_AUTO = 0.f;
constexpr float OUTPUT_MODE_SDR = 1.f;
constexpr float OUTPUT_MODE_HDR10 = 2.f;

constexpr float CAS_MODE_VANILLA = 0.f;
constexpr float CAS_MODE_OFF = 1.f;
constexpr float CAS_MODE_RENODX = 2.f;

constexpr char RESHADE_CAPTURE_ENVIRONMENT[] =
    "RENODX_DETROIT_RESHADE_CAPTURE";
constexpr char RESHADE_CAPTURE_DELAY_ENVIRONMENT[] =
    "RENODX_DETROIT_RESHADE_CAPTURE_DELAY_SECONDS";
constexpr std::uint32_t RESHADE_CAPTURE_STABLE_FRAMES = 90u;
constexpr std::uint32_t RESHADE_CAPTURE_DEFAULT_DELAY_SECONDS = 30u;
constexpr std::uint32_t RESHADE_CAPTURE_MAX_DELAY_SECONDS = 600u;

namespace ultrawide = renodx::games::detroitbecomehuman::ultrawide;
namespace ssr_capture = renodx::games::detroitbecomehuman::ssr_capture;
namespace ao_capture = renodx::games::detroitbecomehuman::ao_capture;
namespace temporal_capture =
    renodx::games::detroitbecomehuman::temporal_capture;
namespace supported_build =
    renodx::games::detroitbecomehuman::supported_build;
namespace embedded_dlss =
    renodx::games::detroitbecomehuman::dlss::embedded;
namespace dof = renodx::games::detroitbecomehuman::dof;
namespace peak_brightness =
    renodx::games::detroitbecomehuman::peak_brightness;
namespace render_debug =
    renodx::games::detroitbecomehuman::render_debug;
namespace retinal = renodx::games::detroitbecomehuman::retinal;
namespace retinal_capture =
    renodx::games::detroitbecomehuman::retinal_capture;
namespace retinal_observability =
    renodx::games::detroitbecomehuman::retinal_observability;

struct EffectsApi;

struct __declspec(uuid("d920d9be-4d54-4d28-90ec-e306386a7b52")) AddonSharedState {
  std::atomic<const EffectsApi*> effects_api = nullptr;
  std::atomic_uint32_t hdr_sharpening_normalization =
      std::bit_cast<std::uint32_t>(1.f);
};

renodx::utils::cross_addon::Shared<AddonSharedState> addon_shared;

struct alignas(16) UltrawideRuntimeData {
  volatile LONG aspect_ratio_bits;
  volatile LONG ui_half_extent_bits;
};

struct UltrawidePatchState {
  std::array<std::uint8_t*, ultrawide::kRuntimePatchPlan.size()> displacement_addresses = {};
  std::array<std::int32_t, ultrawide::kRuntimePatchPlan.size()> original_displacements = {};
  std::array<std::int32_t, ultrawide::kRuntimePatchPlan.size()> redirected_displacements = {};
  std::array<DWORD, ultrawide::kRuntimePatchPlan.size()> original_protections = {};
  std::array<bool, ultrawide::kRuntimePatchPlan.size()> active_patches = {};
  UltrawideRuntimeData* runtime_data = nullptr;
};

UltrawidePatchState ultrawide_patch;
std::mutex ultrawide_patch_mutex;
std::atomic<UltrawideRuntimeData*> ultrawide_runtime_data = nullptr;
std::atomic_bool ultrawide_installed = false;
std::atomic_bool ultrawide_install_attempted = false;
std::atomic_bool ultrawide_force_vanilla = false;
std::atomic<reshade::api::swapchain*> tracked_swapchain = nullptr;
std::atomic<reshade::api::effect_runtime*> tracked_effect_runtime = nullptr;
float peak_brightness_source =
    static_cast<float>(peak_brightness::Source::kAutomatic);
float manual_peak_nits = peak_brightness::kFallbackPeakNits;
peak_brightness::RefreshController peak_brightness_refresh;
std::optional<DXGI_OUTPUT_DESC1> detected_output_desc = std::nullopt;
std::optional<float> detected_peak_nits = std::nullopt;
std::atomic_bool peak_brightness_refresh_requested = true;
std::string peak_brightness_status =
    "Auto: waiting for the Vulkan swapchain; effective peak is 1000 nits fallback.";
float aspect_ratio_mode = 1.f;
float dlss_mode = static_cast<float>(DETROIT_DLSS_MODE_NATIVE);
float dlaa_sharpening = 0.f;
// Compare toggle: 0 = Vanilla (SSGI and SSSR off without
// changing their saved settings), 1 = Mod. Upscaling is not affected.
float mod_effects = 1.f;
// The Mod / Vanilla key's state this session (never saved). Until the Dec 2 2026 code review the key flipped
// mod_effects itself, so the menu slider still read "Mod" while the effects were off.
bool mod_key_vanilla = false;
// Preset "Off" counts as vanilla too (Dec 2 2026 code review: Off reset only DOF, debug views
// and the upscaler, so reflections, AO, contact shadows, GI, cubemap occlusion and skin kept
// running with their switches greyed out). SyncModEffects runs at every preset change.
#ifndef DETROIT_EFFECTS_ADDON
// The core add-on follows the effects add-on's Mod / Vanilla switch and key (Dec 3 2026, the author: "make sure that the
// vanilla switch actually turns off all DGI effects"): Vanilla also turns off the looks and the bloom and film grain
// changes. The effects add-on exports DgiModEffectsOn(); looked up every 2 s until found. True without that add-on.
[[nodiscard]] bool EffectsAddonModOn() {
  using Getter = bool (*)();
  static std::atomic<Getter> getter = nullptr;
  static std::atomic<std::uint64_t> next_lookup_ms = 0u;
  Getter found = getter.load(std::memory_order_acquire);
  if (found == nullptr) {
    const std::uint64_t now = GetTickCount64();
    if (now < next_lookup_ms.load(std::memory_order_relaxed)) return true;
    next_lookup_ms.store(now + 2000u, std::memory_order_relaxed);
    if (const HMODULE effects = GetModuleHandleW(L"renodx-detroitbecomehuman-effects.addon64"); effects != nullptr) {
      found = reinterpret_cast<Getter>(GetProcAddress(effects, "DgiModEffectsOn"));
    }
    if (found == nullptr) return true;
    getter.store(found, std::memory_order_release);
  }
  return found();
}
#endif
#ifndef DETROIT_EFFECTS_ADDON
// Dec 10 2026 review: hands the tone mapper's effective peak to the effects add-on's AMD frame generation
// (DgiSetEffectivePeakNits; looked up every 2 s until found; nothing happens without that add-on).
void SendPeakToEffectsAddon(float nits) {
  using Setter = void (*)(float);
  static std::atomic<Setter> setter = nullptr;
  static std::atomic<std::uint64_t> next_lookup_ms = 0u;
  Setter found = setter.load(std::memory_order_acquire);
  if (found == nullptr) {
    const std::uint64_t now = GetTickCount64();
    if (now < next_lookup_ms.load(std::memory_order_relaxed)) return;
    next_lookup_ms.store(now + 2000u, std::memory_order_relaxed);
    if (const HMODULE effects = GetModuleHandleW(L"renodx-detroitbecomehuman-effects.addon64"); effects != nullptr) {
      found = reinterpret_cast<Setter>(GetProcAddress(effects, "DgiSetEffectivePeakNits"));
    }
    if (found == nullptr) return;
    setter.store(found, std::memory_order_release);
  }
  found(nits);
}
#endif
[[nodiscard]] bool ModEffectsOn() {
#ifndef DETROIT_EFFECTS_ADDON
  if (!EffectsAddonModOn()) return false;
#endif
  return mod_effects >= 0.5f && !mod_key_vanilla && renodx::utils::settings::preset_index != 0;
}
// Comparison screenshot hotkey: 0 = Off, 1 = F9, 2 = F11, 3 = F12.
float compare_shot_key = 1.f;
// Mod / Vanilla hotkey (Dec 2 pm): switches DGI's effects off and on live (not saved). 0 Off, 1 F9, 2 F11, 3 F12,
// 4 End, 5 Delete, 6 Insert. Off by default in every build, as new features ship Off (code review, Dec 2). The RT
// build defaulted to F11 (the author's test key) until Dec 3, when it started shipping to players through the launcher's
// Ray Tracing switch; the launcher sets the key (Tools > Compare).
constexpr float kModToggleKeyDefault = 0.f;
float mod_toggle_key = kModToggleKeyDefault;
[[nodiscard]] std::uint32_t ToggleKeycode(float choice) {
  switch (static_cast<int>(choice + 0.5f)) {
    case 1: return VK_F9;
    case 2: return VK_F11;
    case 3: return VK_F12;
    case 4: return VK_END;
    case 5: return VK_DELETE;
    case 6: return VK_INSERT;
    default: return 0u;
  }
}
// Frames to wait after switching Mod/Vanilla before the second shot, so the
// game's and the upscaler's temporal history settle on the new lighting.
constexpr std::uint32_t kCompareShotSettleFrames = 45u;
struct CompareShotState {
  int phase = 0;  // 0 idle, 1 waiting to take the second shot
  std::uint32_t frames_waited = 0u;
  float original_mod_effects = 1.f;
  bool original_key_vanilla = false;  // Dec 10 2026 review
  bool first_mod = true;              // what the first shot showed
  std::uint32_t pair_index = 0u;
};
CompareShotState compare_shot;
#ifdef DETROIT_RT_POC
// RT test (RtPoc=4): one F7 press saves the same moment ray traced, screen-space, split and as a
// "why" map (Pixel Stage in the ray-traced view).
// Frames to wait after each view switch, so the reflections' and the upscaler's history settle.
constexpr std::uint32_t kRtCompareSettleFrames = 24u;
// The F2 GI set (Dec 2 pm): longer, so the RT GI history (up to 32 frames) refills after a switch.
constexpr std::uint32_t kGiCompareSettleFrames = 48u;
constexpr int kRtCompareShots = 8;
// After a set, this many presents pass before the RT colour memory is filled from the screen again
// (it reads the screen, earlier frames' reflections included, and the game's and DLSS's history can
// still carry the test variants and the why map's colours a few frames after the last shot). DGI's
// own reflection cache (SSSR, when on) is cleared then, as before.
constexpr std::uint32_t kRtCompareCacheResetDelay = 16u;
struct RtCompareState {
  int phase = 0;  // 0 idle, 1-4 waiting to take shot 1-4
  std::uint32_t frames_waited = 0u;
  int original_view = 1;
  std::uint32_t set_index = 0u;
  std::chrono::steady_clock::time_point saved_at = {};
  std::uint32_t reset_frames_left = 0u;  // > 0: presents until the memory fill resumes
  bool reset_sssr_cache = false;         // ... and DGI's reflection cache is cleared then (after a why map)
  bool cancelled = false;                // the last set stopped early (F8 changed the view)
};
RtCompareState rt_compare;
// RTAO test (Dec 2): one F5 press saves the same moment with RTAO, GT-VBAO and the game's HBAO, then RTAO
// and GT-VBAO with the AO Debug View "Exaggerated AO" (files "AO-NN-k-Name"), each after
// kRtCompareSettleFrames; the AO pass's GPU time (trace + denoise, smoothed) per shot goes to the log.
// Afterwards the menu's AO settings come back.
struct AoCompareShot {
  bool enabled;    // DGI's AO on (off = the game's HBAO)
  int method;      // xegtao::g_method: 2 GT-VBAO, 3 RTAO
  int debug_view;  // xegtao::g_debug_view: 0 off, 2 exaggerated
  int test_mask;   // xegtao::g_rtao_test_mask: 0 everything, 1 static scenery only, 2 moving objects only
  int rays;        // xegtao::g_rtao_rays_live: 0 = by the AO quality
  int history;     // xegtao::g_rtao_history_live (Dec 2): -1 = by RtPocAoHistory, 0 off, 1 on
  bool ghosts;     // remembered objects in the scene (off = rt_poc's live switch, as the F7 "no ghosts" shot)
  const char* name;
};
// RTAO tests 2-6 (Dec 2): shots showing what the rays and the remembered objects cost; each shot also logs the
// frame time (present to present), the real cost (the AO's GPU timestamps run on the async compute queue,
// stretched by the graphics work beside them). RTAO history test (Dec 2): RTAO as set (1 ray + history), then
// exaggerated: the old default (4 rays, no history), 2 rays + history, 1 ray without history.
constexpr std::array<AoCompareShot, 9> kAoCompareShotList = {{
    {true, 3, 0, 0, 0, -1, true, "Rtao"},
    {true, 2, 0, 0, 0, -1, true, "GtVbao"},
    {false, 2, 0, 0, 0, -1, true, "GameHbao"},
    {true, 3, 2, 0, 0, -1, true, "RtaoExaggerated"},
    {true, 2, 2, 0, 0, -1, true, "GtVbaoExaggerated"},
    {true, 3, 2, 0, 4, 0, true, "Rtao4RaysNoHistoryExaggerated"},
    {true, 3, 2, 0, 2, 1, true, "Rtao2RaysHistoryExaggerated"},
    {true, 3, 2, 0, 1, 0, true, "Rtao1RayNoHistoryExaggerated"},
    {true, 3, 0, 0, 0, -1, false, "RtaoNoGhosts"},
}};
struct AoCompareState {
  int phase = 0;  // 0 idle, k waiting to take shot k
  std::uint32_t frames_waited = 0u;
  std::uint32_t set_index = 0u;
  std::array<float, kAoCompareShotList.size()> gpu_ms = {};
  std::array<float, kAoCompareShotList.size()> frame_ms = {};  // mean present to present, last 12 frames
  std::chrono::steady_clock::time_point last_present = {};
  double frame_sum_ms = 0.0;
  std::uint32_t frame_samples = 0u;
};
AoCompareState ao_compare;
// RT sun shadows test (Dec 2): one F4 press saves the same moment with RT sun shadows, the game's shadows alone,
// DGI's contact shadows (Bend, screen space) for comparison, then RT with the contact-shadow debug views
// Darkening, Shadow Mask and Sun Visibility (the game's own shadow map); files "SH-NN-k-Name". Each shot logs its
// frame time; the contact-shadow settings come back afterwards.
struct ShadowCompareShot {
  int rt;       // rt_poc::SetShadowsLive: 1 on, 0 off
  bool bend;    // contact::g_enabled (Bend's screen-space contact shadows)
  int debug;    // contact::g_debug_view: 0 off, 1 Shadow Mask, 2 Darkening, 5 Sun Visibility
  int normals;  // rt_poc::SetGameNormalsLive: 1 the game's normals, 0 depth-built only (before Dec 2)
  const char* name;
};
constexpr std::array<ShadowCompareShot, 9> kShadowCompareShotList = {{
    {1, false, 0, 1, "RtShadows"},
    {1, false, 0, 0, "RtShadowsDepthNormals"},
    {0, false, 0, 1, "GameShadowsOnly"},
    {0, true, 0, 1, "BendContactShadows"},
    {1, false, 2, 1, "RtShadowsDarkening"},
    {1, false, 2, 0, "RtShadowsDarkeningDepthNormals"},
    {1, false, 1, 1, "RtShadowMask"},
    {1, false, 1, 0, "RtShadowMaskDepthNormals"},
    {1, false, 5, 1, "GameSunShadowMap"},
}};
struct ShadowCompareState {
  int phase = 0;  // 0 idle, k waiting to take shot k
  std::uint32_t frames_waited = 0u;
  std::uint32_t set_index = 0u;
  std::array<float, kShadowCompareShotList.size()> frame_ms = {};
  std::chrono::steady_clock::time_point last_present = {};
  double frame_sum_ms = 0.0;
  std::uint32_t frame_samples = 0u;
};
ShadowCompareState shadow_compare;
// RT GI test (Dec 2): one F2 press saves RT GI, no GI, DGI's screen-space GI (SSGI, with its menu settings) for
// comparison, then the bounce light alone (SSGI's debug view "bounce only") for RT GI and for SSGI; files
// "GI-NN-k-Name". Each shot logs its frame time; the SSGI settings come back afterwards.
// Dec 2 (albedo output): the game's albedo (albedo_probe, RtPocAlbedo=1) against the old estimate, and the
// albedo debug views (6 = the albedo the bounce uses, 7 = where it comes from). The depth-normal shots are gone.
// Dec 2 pm (GI noise): the RT GI denoise (rt_poc::SetGiDenoiseLive: R2 rays + Microsoft-style temporal) against the
// earlier white-noise rays + SSGI blend, each with and without SVGF; bounce-only shots twice in a row for the noise
// between frames. Albedo comparison shots dropped (the game's albedo stays on).
struct GiCompareShot {
  int rt;       // rt_poc::SetGiLive: 1 on, 0 off
  bool ssgi;    // ssgi::g_enabled (DGI's screen-space GI)
  int debug;    // ssgi::g_debug_view: 0 off, 1 bounce light only, 6 albedo, 7 albedo source
  int normals;  // rt_poc::SetGameNormalsLive: 1 the game's normals, 0 depth-built where unflagged (before Dec 2)
  int albedo;   // albedo_probe::SetUseGameAlbedoLive: 1 the game's albedo, 0 the estimate
  int denoise;  // rt_poc::SetGiDenoiseLive: 1 the Dec 2 pm RT GI denoise, 0 before
  int svgf;     // ssgi::g_svgf: 1 SVGF, 0 standard, -1 the menu's
  const char* name;
};
// (second build: SVGF is on for RT GI by default, RtPocGiSvgf; "New" = the default.)
constexpr std::array<GiCompareShot, 7> kGiCompareShotList = {{
    {1, false, 1, 1, 1, 1, 1, "BounceNew"},
    {1, false, 1, 1, 1, 1, 0, "BounceNewNoSvgf"},
    {1, false, 1, 1, 1, 0, 0, "BounceOld"},
    {1, false, 1, 1, 1, 1, 1, "BounceNewAgain"},
    {1, false, 0, 1, 1, 1, 1, "RtGiNew"},
    {1, false, 0, 1, 1, 0, 0, "RtGiOld"},
    {0, false, 0, 1, 1, 1, -1, "NoGi"},
}};
struct GiCompareState {
  int phase = 0;  // 0 idle, k waiting to take shot k
  std::uint32_t frames_waited = 0u;
  std::uint32_t set_index = 0u;
  std::array<float, kGiCompareShotList.size()> frame_ms = {};
  std::chrono::steady_clock::time_point last_present = {};
  double frame_sum_ms = 0.0;
  std::uint32_t frame_samples = 0u;
};
GiCompareState gi_compare;
// RT specular occlusion test (Dec 2): one F3 press saves RT reflections with the specular occlusion, without it,
// and its view (magenta = how much of the reflection lobe it took); files "SO-NN-k-Name".
struct SpecOccCompareShot {
  int mode;  // rt_poc::SetSpecularOcclusionLive: 0 off, 1 on, 2 on + view
  const char* name;
};
constexpr std::array<SpecOccCompareShot, 3> kSpecOccShotList = {{
    {1, "SpecularOcclusion"},
    {0, "NoSpecularOcclusion"},
    {2, "SpecularOcclusionView"},
}};
struct SpecOccCompareState {
  int phase = 0;
  std::uint32_t frames_waited = 0u;
  std::uint32_t set_index = 0u;
};
SpecOccCompareState specocc_compare;
#endif
// Ambient occlusion source: 0 = the game's HBAO, 1 = XeGTAO in its place,
// 2 = CORTAO in its place (both written into the game's AO texture, so its
// lighting applies them to ambient light only). Independent of the upscaler and
// of the GI.
float ao_source = 0.f;
float ao_skip_game_passes = 1.f;  // Skip Game AO Passes (Dec 3 2026; hidden and On since the Dec 5 menu cleanup)
float ao_quality = 2.f;     // 0 Low, 1 Medium, 2 High, 3 Ultra (XeGTAO presets)
float ao_radius = 0.6f;     // metres
float ao_strength = 100.f;  // percent of XeGTAO's final power
float ao_debug_view = 0.f;  // 0 Off, 1 Raw AO (denoise skipped)
float ao_temporal_filter = 1.f;  // Temporal Filter (Dec 2 2026 evening; xegtao::g_history): Off by default
float denoise_mode = 0.f;   // 0 Full, 1 Light, 2 Off: GI spatial filter and AO blur (the upscaler's own cleanup stays)
[[nodiscard]] bool XegtaoOn() { return ao_source >= 0.5f && ModEffectsOn(); }
#ifdef DETROIT_UPSCALER_FSR
float upscaler_backend = 0.f;  // 0 = Auto, 1 = FSR, 2 = DLSS
float uncap_fps = 0.f;
float frame_limit = 0.f;        // 0 = Off, 1 = On (frame_limiter.hpp, OnFinishPresent)
float frame_limit_fps = 60.f;   // frames per second on screen
float frame_limit_background = 0.f;  // fps while the game window is not in front; 0 = Off
float resolution_scale_override = 0.f;
float fsr_jitter_mode = 3.f;
float fsr_jitter_cancel = 0.f;
// FSR stability tuning (Dec 3 2026; 0 = AMD's defaults): FSRBrightPixelStability, FSRThinObjectStability.
float fsr_bright_stability = 0.f;
float fsr_thin_stability = 0.f;
// Texture Sharpness (Dec 3 2026; TextureSharpness, read at start): 0 Off, 1 Recommended (AMD / NVIDIA:
// log2(render / screen) - 1), 2 Half Step (log2(render / screen) - 0.5); only on the samplers the game corrects itself.
float texture_sharpness = 0.f;
// Jitter Pattern (Dec 3 2026; JitterPattern, read at start): 0 the game's 8 positions, 1 AMD's / NVIDIA's Halton(2,3)
// with ceil(8 x (screen / render)^2) positions (72 at Ultra Performance). dlss/jitter_patch.hpp.
float jitter_pattern = 0.f;
// Frame Capture (Dec 3 2026; dlss/frame_capture.hpp): FrameCaptureKey 0 Off, 1 F8, 2 F10; FrameCaptureFrames.
float frame_capture_key = 0.f;
float frame_capture_frames = 60.f;
// Camera Freeze (Dec 3 2026; dlss/camera_freeze.hpp): CameraFreeze (read at start: installs the hook), CameraFreezeKey
// 0 Off, 1 F6, 2 F7.
float camera_freeze_enabled = 0.f;
float camera_freeze_key = 0.f;
float camera_freeze_pause = 1.f;   // CameraFreezePause: also pause game time while frozen
float camera_fly_speed = 2.f;      // CameraFlySpeed: free camera speed, metres per second
float fsr_version = 0.f;   // 0 = Auto (3.x), 1 = FSR 4.x
float dlss_preset = 0.f;   // 0 = Default, then presets A-F, J-M
float dlss_mv_jittered = 0.f;  // 0 = Off (Detroit MVs do not include jitter), 1 = On
float dlss_jitter_mode = 3.f;  // 0 = Normal, 1 = Flip X, 2 = Flip Y, 3 = Flip X+Y
// Frame generation (experimental, FSR builds, effects add-on): the overlay choice
// ([renodx-preset1] FrameGeneration: 0 Off, 1 AMD FSR, 2 NVIDIA DLSS; read by the Vulkan
// layer once at startup) and the choice in effect for this session (read at DLL attach,
// before the overlay can change it).
float frame_generation = 0.f;
int frame_generation_at_startup = 0;
int FrameGenerationChoice(float value) { return value >= 1.5f ? 2 : value >= 0.5f ? 1 : 0; }
const char* FrameGenerationChoiceName(int choice) {
  return choice == 2 ? "NVIDIA DLSS" : choice == 1 ? "AMD FSR" : "Off";
}
// Multi frame generation (Dec 13 2026, NVIDIA DLSS only; dlss/fg_streamline_parts/mfg.inl):
// [renodx-preset1] FrameGenerationMultiplier 0 = 2x (default, the old behaviour) .. 4 = 6x, applied live; and
// MfgUnlocker (0 off, 1 load MFGUnlocker.dll from the game folder; read when DLSS-G starts, restart to apply).
float frame_generation_multiplier = 0.f;
float mfg_unlocker = 0.f;
std::uint32_t FrameGenerationMultiplier(float value) {
  return static_cast<std::uint32_t>(std::clamp(static_cast<int>(value + 0.5f), 0, 4)) + 2u;
}
// The overlay's frame generation status line shows only while there is something to say:
// a frame generation swapchain is live, it reports why it is not running, or the switch
// was changed and needs a restart.
bool frame_generation_status_visible = false;
float ssgi_enabled = 0.f;
float ssgi_intensity = 115.f;
float ssgi_radius = 1.5f;
float ssgi_thickness = 0.3f;
float ssgi_ao_strength = 0.f;
float ssgi_quality = 2.f;
float ssgi_gi_method = 2.f;
float ssgi_game_normals = 1.f;
float ssgi_game_albedo = 0.f;  // Material Colors (restart; albedo_probe reads SSGIGameAlbedo at start)
float wet_surface_mask = 1.f;  // Upscaling "Wet Surface Mask" (Dec 2 2026 evening, item 5; ssgi::g_wet_mask): Off
float ssgi_half_resolution = 0.f;
float ssgi_second_bounce = 100.f;
float ssgi_debug_view = 0.f;
float ssgi_temporal_smoothing = 95.f;
float ssgi_denoiser = 1.f;  // 0 Standard, 1 SVGF (variance-guided a-trous, experimental)
float ssgi_fade_distance = 300.f;
float ssgi_bounce_limit = 1000.f;
// Contact shadows (Bend Studio's screen-space shadows, sun only). Off by default.
float contact_shadows = 0.f;
float contact_strength = 100.f;  // percent
float contact_length = 1.f;      // 0 Short, 1 Medium, 2 Long
// 0 Off, 1 Shadow Mask, 2 Darkening, 3 Edge Mask, 4 Wave Index, 5 Sun Visibility, 6 Lamp Shadows, 7 AO Bounce (Dec 3
// 2026)
float contact_debug_view = 0.f;
// Flicker Filter (Dec 2 2026 merge, from the RT build): Off by default (a new feature).
float contact_filter = 1.f;
// Dec 3 2026 (the author: "1 2 and 3"), both Off by default and both need Material Colors; they run in the contact pass
// (contact_state.hpp): Lamp Shadows (Contact Shadows menu) and Coloured Bounce (Ambient Occlusion menu). (Micro-Shadows
// was the third; removed after its test, see the Ambient Occlusion menu.)
float contact_lamps = 0.f;
float ao_color_bounce = 0.f;
// Shadows Before Glass (Dec 3 2026, the author: "Shadows before glass"; glass_copy.hpp): Off by default. Its hooks are chosen
// at start (glass_copy reads ContactShadowsBeforeGlass then); this live value only stops the copy and its use.
float contact_before_glass = 1.f;
void SyncContactShadowSettings() {
  namespace contact = renodx::games::detroitbecomehuman::dlss::contact;
  contact::g_enabled.store(contact_shadows >= 0.5f && ModEffectsOn(), std::memory_order_relaxed);
  contact::g_before_glass.store(contact_before_glass >= 0.5f && ModEffectsOn(), std::memory_order_relaxed);
  contact::g_filter.store(contact_filter >= 0.5f, std::memory_order_relaxed);
  contact::g_lamps.store(contact_lamps >= 0.5f && ModEffectsOn(), std::memory_order_relaxed);
  // (Micro-Shadows: not in the menu since its Dec 3 test; always off.)
  contact::g_micro_shadows.store(false, std::memory_order_relaxed);
  contact::g_ao_bounce.store(ao_color_bounce >= 0.5f && ModEffectsOn(), std::memory_order_relaxed);
  contact::g_strength.store(std::clamp(contact_strength * 0.01f, 0.f, 1.f), std::memory_order_relaxed);
  contact::g_length.store(std::clamp(static_cast<int>(contact_length + 0.5f), 0, 2), std::memory_order_relaxed);
  contact::g_debug_view.store(std::clamp(static_cast<int>(contact_debug_view + 0.5f), 0, contact::kDebugViewCount - 1), std::memory_order_relaxed);
}
void SyncSsgiSettings() {
  namespace ssgi = renodx::games::detroitbecomehuman::dlss::ssgi;
  ssgi::g_enabled.store(ssgi_enabled >= 0.5f && ModEffectsOn(), std::memory_order_relaxed);
  ssgi::g_intensity.store(ssgi_intensity * 0.01f, std::memory_order_relaxed);
  ssgi::g_radius.store(ssgi_radius, std::memory_order_relaxed);
  ssgi::g_thickness.store(ssgi_thickness, std::memory_order_relaxed);
  // With XeGTAO feeding the game's own AO, the GI composite adds none (it
  // would darken creases twice, and direct light with them).
  ssgi::g_ao_strength.store(XegtaoOn() ? 0.f : ssgi_ao_strength * 0.01f, std::memory_order_relaxed);
  ssgi::g_quality.store(static_cast<int>(ssgi_quality + 0.5f), std::memory_order_relaxed);
  ssgi::g_gi_method.store(static_cast<int>(ssgi_gi_method + 0.5f), std::memory_order_relaxed);
  ssgi::g_use_game_normals.store(ssgi_game_normals >= 0.5f, std::memory_order_relaxed);
  ssgi::g_half_resolution.store(ssgi_half_resolution >= 0.5f, std::memory_order_relaxed);
  ssgi::g_second_bounce.store(ssgi_second_bounce * 0.01f, std::memory_order_relaxed);
  ssgi::g_debug_view.store(static_cast<int>(ssgi_debug_view + 0.5f), std::memory_order_relaxed);
  ssgi::g_temporal_smoothing.store(ssgi_temporal_smoothing * 0.01f, std::memory_order_relaxed);
  ssgi::g_fade_distance.store(ssgi_fade_distance, std::memory_order_relaxed);
  ssgi::g_bounce_limit.store(ssgi_bounce_limit * 0.01f, std::memory_order_relaxed);
  ssgi::g_denoise_mode.store(std::clamp(static_cast<int>(denoise_mode + 0.5f), 0, 2), std::memory_order_relaxed);
  ssgi::g_svgf.store(ssgi_denoiser >= 0.5f, std::memory_order_relaxed);
  ssgi::g_wet_mask.store(wet_surface_mask >= 0.5f && ModEffectsOn(), std::memory_order_relaxed);  // (needs the GI running, item 5)
  // Contact shadows run in the same pre-upscaler pass and follow the same
  // global switches (mod effects, presets, startup).
  SyncContactShadowSettings();
}
void SyncFsrTuning() {
  renodx::games::detroitbecomehuman::dlss::g_dlss_mv_jittered.store(
      dlss_mv_jittered >= 0.5f, std::memory_order_relaxed);
  renodx::games::detroitbecomehuman::dlss::g_dlss_jitter_mode.store(
      std::clamp(static_cast<int>(dlss_jitter_mode + 0.5f), 0, 3), std::memory_order_relaxed);
  renodx::games::detroitbecomehuman::dlss::fsr::SetTuning(
      static_cast<int>(fsr_jitter_mode + 0.5f), fsr_jitter_cancel >= 0.5f);
  renodx::games::detroitbecomehuman::dlss::fsr::SetStability(
      fsr_bright_stability * 0.01f, fsr_thin_stability * 0.01f);
  {
    const int key_choice = static_cast<int>(frame_capture_key + 0.5f);
    renodx::games::detroitbecomehuman::dlss::frame_capture::g_hotkey.store(
        key_choice == 1 ? VK_F8 : (key_choice == 2 ? VK_F10 : 0), std::memory_order_relaxed);
    renodx::games::detroitbecomehuman::dlss::frame_capture::g_frames.store(
        static_cast<std::uint32_t>(std::clamp(frame_capture_frames, 8.f, 240.f) + 0.5f), std::memory_order_relaxed);
    const int freeze_choice = static_cast<int>(camera_freeze_key + 0.5f);
    renodx::games::detroitbecomehuman::dlss::camera_freeze::g_hotkey.store(
        freeze_choice == 1 ? VK_F6 : (freeze_choice == 2 ? VK_F7 : 0), std::memory_order_relaxed);
    renodx::games::detroitbecomehuman::dlss::camera_freeze::g_pause_time.store(camera_freeze_pause >= 0.5f,
                                                                              std::memory_order_relaxed);
    renodx::games::detroitbecomehuman::dlss::camera_freeze::g_speed.store(std::clamp(camera_fly_speed, 0.1f, 20.f),
                                                                         std::memory_order_relaxed);
  }
}
#endif
#ifdef DETROIT_RT_POC
// "Ray Tracing (Experimental)" (the menu's first section; test copy only). The switch is read once
// at startup (dlss/rt_poc.cpp ModeAtStartup); the options apply while playing (SyncRtSettings).
float rt_enabled = 0.f;      // RayTracing: 0 Off, 1 On (the next start)
float rt_view = 2.f;         // RtPocView: 0 the game's own, 1 split, 2 ray traced
float rt_rays = 2.f;         // RtPocRays: 2-16
float rt_intensity = 100.f;  // RtPocIntensity: percent
float rt_denoise = 1.f;      // RtPocDenoise
float rt_memory = 1.f;       // RtPocMemory
float rt_ghosts = 1.f;       // RtPocGhosts
float rt_shadow_map = 1.f;   // RtPocShadowMap (Dec 8 2026: off-screen objects from the sun shadow map)
float rt_materials = 1.f;    // RtPocMaterialsLive (Dec 8 2026: hits shaded with their own texture)
float rt_glass = 0.f;        // RtPocGlass (Dec 8 2026: ray-traced reflections on the game's glass; Off by default)
float rt_lamp_views = 0.f;   // RtPocLampViews (Dec 9 2026: off-screen objects from the lamp shadow views; Off by default)
float rt_shine = 0.f;     // RtPocShine (Dec 11 2026): the game's BRDF and cubemap light at RT hits, 0 Off
float rt_sun_soft = 0.f;  // RtPocSunSoft (Dec 11 2026): the game's soft sun shadow edges in RT reflections, 0 Off
float rt_wider_culling = 0.f;  // RtPocWiderCulling (Dec 9 2026): 0 Off, 1 15 m, 2 30 m (3, the removed 60 m: 30 m)
float rt_widen_test = -1.f;  // test builds' dgi-refl-test.txt "widen=R" (metres; -1 = the setting)
float rt_aim = 0.f;          // RtPocAim (read at startup)
float rt_unflagged = 1.f;    // RtPocUnflagged
float rt_label = 0.f;        // RtPocLabel: the test label AND the test keys (F2-F8, F10); Hidden by default (Dec 3)
// The RT settings window (Dec 2 pm; the author: "all RT options to have their own settings window, and for all of them to
// be independent of other DGI features, so that they can be enabled by themselves"). Each RT effect has its own switch
// and values here; none reads a non-RT menu value. Same ini keys as before where they existed.
float rt_spec_occ = 1.f;            // RtPocSpecOcc
float rt_spec_occ_radius = 1.5f;    // RtPocSpecOccRadius (m)
float rt_shadows = 0.f;             // RtPocShadows
float rt_shadow_strength = 100.f;   // RtPocShadowStrength (%)
float rt_shadow_filter = 1.f;       // RtPocShadowFilter: the flicker filter (detroit_contact_history)
float rt_shadow_view = 0.f;         // RtPocShadowView: 0 off, 1 mask, 2 darkening, 3 sun visibility
float rt_ao = 0.f;                  // RtPocAo: RTAO takes the game's AO slot whatever the AO menu says
float rt_ao_strength = 100.f;       // RtPocAoStrength (%)
float rt_ao_radius = 0.6f;          // RtPocAoRadius (m)
float rt_ao_history = 1.f;          // RtPocAoHistory
float rt_ao_view = 0.f;             // RtPocAoView: 0 off, 1 raw, 2 exaggerated
float rt_gi = 0.f;                  // RtPocGi
float rt_gi_intensity = 100.f;      // RtPocGiIntensity (%)
float rt_gi_rays = 2.f;             // RtPocGiRays (read at startup)
float rt_gi_divisor = 2.f;          // RtPocGiDivisor (read at startup)
float rt_gi_denoise = 0.f;          // RtPocGiDenoise: the Dec 2 pm noise filter (default Old since Dec 5)
float rt_gi_svgf = 1.f;             // RtPocGiSvgf
float rt_gi_frames = 64.f;          // RtPocGiFrames
float rt_gi_fade = 80.f;            // RtPocGiFade (m, 0 = off)
float rt_gi_bounce_limit = 200.f;   // RtPocGiBounceLimit (% of the pixel's luminance, 0 = off)
float rt_gi_view = 0.f;             // RtPocGiView: 0 off, 1 bounce light only, 2 albedo, 3 albedo source, 4 glass
float rt_game_normals = 1.f;        // RtPocGameNormals
float rt_albedo = 0.f;              // RtPocAlbedo: material albedo capture (read at startup)
float rt_albedo_use = 1.f;          // RtPocAlbedoUse
// Hotkeys (Dec 2 pm, the author: "a hot key toggle that returns everything to vanilla/mod and one that toggles rt
// effects"). Key choices: 0 Off, 1 F9, 2 F11, 3 F12, 4 End, 5 Delete, 6 Insert.
float rt_toggle_key = 3.f;          // RtToggleKey (default F12): every RT effect paused / back, settings untouched
bool rt_suspended = false;          // the RT key's state this session (not saved)
[[nodiscard]] bool ModEffectsOn();  // above
[[nodiscard]] bool RtEffectsOn() { return !rt_suspended && ModEffectsOn(); }
void SyncXegtaoSettings();  // below (RTAO takes the AO slot from there)
void SyncRtSettings() {
  namespace rt = renodx::games::detroitbecomehuman::dlss::rt_poc;
  const bool rt_on = RtEffectsOn();
  rt::SetReflectionOption(rt::ReflectionOption::kRays, rt_rays);
  rt::SetReflectionOption(rt::ReflectionOption::kIntensity, rt_intensity);
  rt::SetReflectionOption(rt::ReflectionOption::kUnflagged, rt_unflagged);
  rt::SetReflectionOption(rt::ReflectionOption::kDenoise, rt_denoise);
  rt::SetReflectionOption(rt::ReflectionOption::kMemory, rt_memory);
  rt::SetReflectionOption(rt::ReflectionOption::kGhosts, rt_ghosts);
  rt::SetReflectionOption(rt::ReflectionOption::kShadowMap, rt_shadow_map);
  rt::SetReflectionOption(rt::ReflectionOption::kMaterials, rt_materials);
  rt::SetReflectionOption(rt::ReflectionOption::kGlass, rt_glass);
  rt::SetReflectionOption(rt::ReflectionOption::kLampViews, rt_lamp_views);
  {
    // Wider Culling: only while RT runs (F12 or the mod switch off: the game's own culling). Hooked at startup only.
    namespace cull_widen = renodx::games::detroitbecomehuman::dlss::cull_widen;
    const float metres = rt_widen_test >= 0.f ? rt_widen_test : cull_widen::ChoiceMetres(rt_wider_culling);
    cull_widen::SetWiden(rt_on && rt::ReflectionsWanted() && rt::ReflectionDeviceReady() ? metres : 0.f);
  }
  rt::SetReflectionLabel(rt_label >= 0.5f);
  rt::SetSpecularOcclusionLive(rt_on && rt_spec_occ >= 0.5f ? 1 : 0);
  rt::SetSunSoftLive(rt_sun_soft >= 0.5f ? 1 : 0);
  rt::SetShineLive(rt_shine >= 0.5f);  // Dec 11 2026 (the window's "Material Shine")  // Dec 11 2026 (the window's "Soft Sun Shadows")
  rt::SetSpecularOcclusionRadius(rt_spec_occ_radius);
  rt::SetShadowsLive(rt_on && rt_shadows >= 0.5f ? 1 : 0);
  rt::SetShadowOptions(rt_shadow_strength * 0.01f, static_cast<int>(rt_shadow_view + 0.5f), rt_shadow_filter >= 0.5f);
  rt::SetGiLive(rt_on && rt_gi >= 0.5f ? 1 : 0);
  rt::SetEffectsOn(rt_on);  // the RT reflection pass (and the RT GI / specular occlusion inside it)
  rt::SetGiDenoiseLive(rt_gi_denoise >= 0.5f ? 1 : 0);
  rt::SetGiSvgfLive(rt_gi_svgf >= 0.5f ? 1 : 0);
  rt::SetGiMaxFrames(static_cast<std::uint32_t>(rt_gi_frames + 0.5f));
  rt::SetGiComposite(rt_gi_intensity * 0.01f, rt_gi_fade, rt_gi_bounce_limit * 0.01f,
                     static_cast<int>(rt_gi_view + 0.5f));
  rt::SetGameNormalsLive(rt_game_normals >= 0.5f ? 1 : 0);
  renodx::games::detroitbecomehuman::dlss::albedo_probe::SetUseGameAlbedoLive(rt_albedo_use >= 0.5f ? 1 : 0);
  SyncXegtaoSettings();  // RTAO
}
bool RtOptionsVisible() {
  return rt_enabled >= 0.5f || renodx::games::detroitbecomehuman::dlss::rt_poc::ReflectionsWanted();
}
// What ray tracing replaces while it runs (Dec 3 2026, the author: "effects that are overwritten ... should be greyed
// out"; the launcher's pages do the same). Ray-traced reflections shown in full replace the SSR trace and use none of
// SSSR's settings (Split keeps SSSR on the left half). RT GI takes SSGI's place in the GI composite whatever
// Reflections Shown says (adapter_runtime.cpp; Game's Own runs the RT pass as the support pass). RTAO takes the AO slot whatever AOSource says (SyncXegtaoSettings).
// Contact shadows, cubemap reflections, Material Colors, Coloured Bounce and Skip Game AO keep working with it.
[[nodiscard]] bool RtRunning() {
  namespace rt = renodx::games::detroitbecomehuman::dlss::rt_poc;
  return rt::ReflectionsWanted() && rt::ReflectionDeviceReady() && RtEffectsOn();
}
[[nodiscard]] bool RtReplacesSssr() {
  return RtRunning() && renodx::games::detroitbecomehuman::dlss::rt_poc::ReflectionViewMode() == 2;
}
[[nodiscard]] bool RtReplacesSsgi() {
  namespace rt = renodx::games::detroitbecomehuman::dlss::rt_poc;
  // Any Reflections Shown choice (Dec 4 2026, the author: "all features need to run independent of each other"): with
  // Game's Own the RT pass runs as the support pass (rt_poc RtSupportPassWanted) and RT GI still replaces SSGI.
  return RtRunning() && rt::GiEnabled();
}
[[nodiscard]] bool RtReplacesAo() { return RtRunning() && rt_ao >= 0.5f; }
// The status line under the switch; refreshed whenever the menu draws it. Always shown.
bool UpdateRtStatusLabel();
#endif
// FidelityFX SSSR replacement for the game's SSR. Independent of the upscaler.
float sssr_enabled = 0.f;
float sssr_rays = 1.f;          // rays per pixel - 1
float sssr_early_exit = 0.f;  // Dec 11 2026: 0 Off, 1 On: AMD FidelityFX SSSR's low-occupancy exit (trace ~1.5 ms faster at the Eden Club)
float sssr_roughness_shortcuts = 1.f;  // 0 Off, 1 On: cheaper tracing where roughness allows it
float sssr_thickness = 4.f;    // percent of view depth
float sssr_iterations = 128.f;
float sssr_intensity = 100.f;   // percent
float sssr_debug_view = 0.f;
float sssr_split = 0.f;         // Compare Split: 0 = off; otherwise % of the width kept as the game's own look (all effects)
float sssr_cache = 0.f;         // reflection cache for rays leaving the screen
float sssr_unflagged = 1.f;     // experimental: also trace pixels the game does not flag for SSR
float sssr_unflagged_rays = 0.f;  // 0 = one ray on unflagged pixels, 1 = same as Rays Per Pixel
float sssr_cache_quality = 1.f; // 0 Performance, 1 Quality
float sssr_cache_intensity = 100.f;  // percent
float sssr_cache_max_age = 300.f;    // frames
float sssr_cache_lifetime = 0.f;     // 0 Limited (Cache Memory), 1 Until Overwritten
float sssr_cache_layers = 0.f;       // 0 = 1 layer, 1 = 2 layers
float sssr_cache_sharp = 1.f;        // 0 = smooth (bilinear) cache read, 1 = sharp (nearest texel)
float sssr_cache_unflagged = 1.f;    // 0 = cache skips unflagged surfaces, 1 = cache fills them too
float sssr_cache_lookups = 1.f;      // 0 = every ray looks the cache up, 1 = once per pixel
float sssr_denoiser = 1.f;           // 0 = the game's SSR filters, 1 = AMD FidelityFX Reflection Denoiser
float sssr_denoise_stability = 100.f; // percent (AMD's temporal stability)
float sssr_denoise_debug = 0.f;      // 0 Off, 1 history samples, 2 variance
float sssr_denoise_sharpness = 100.f;  // percent: less blur on smooth surfaces, sharper history reuse
#ifdef DETROIT_EFFECTS_ADDON
// Cubemap specular occlusion (effects add-on): while on, the game's cubemap / IBL specular
// pass 0x32EC9A05 is replaced by effects/cubemap_occlusion_0x32EC9A05.frag.vk.glsl, which
// darkens the baked cubemap reflection where nearby geometry blocks the reflected
// direction. Off = the game's own shader runs unchanged.
float cubemap_occlusion = 0.f;
float cubemap_occlusion_strength = 100.f;  // percent
float cubemap_occlusion_radius = 1.f;      // metres
// Shared by both cubemap features: 0 Off, 1 Removed Light (x8, occlusion),
// 2 Sharpened Areas (contact hardening).
float cubemap_occlusion_debug = 0.f;
// Cubemap contact hardening (same replacement shader): picks a sharper cubemap mip where a
// surface is close to the wall it reflects (distance-based roughness, our own version of
// the idea in "Moving Frostbite to PBR", Lagarde & de Rousiers 2014).
float cubemap_contact_hardening = 0.f;
float cubemap_contact_hardening_strength = 100.f;  // percent
std::atomic_bool cubemap_occlusion_replace = false;
std::atomic_uint64_t cubemap_occlusion_last_replace_ms = 0u;
bool CubemapFeaturesOn() {
  return cubemap_occlusion >= 0.5f || cubemap_contact_hardening >= 0.5f;
}
// The settings as two integers (exact in a float) for the shader's push constants. The
// effects add-on carries them in ShaderInjectData::psychov22_compression and
// ::psychov17_hue_restore: no effects-add-on shader reads the PsychoV fields (they belong
// to the core add-on's tone mapper).
// psychov22_compression: bits 0..6 occlusion strength % (0 while occlusion is off), 7..13
// radius in 0.05 m steps, 14 removed-light debug view, 15..21 Compare Split %.
// 0 = both features off.
std::uint32_t CubemapOcclusionCode() {
  if (!CubemapFeaturesOn() || !ModEffectsOn()) return 0u;
  const bool occlusion = cubemap_occlusion >= 0.5f;
  const auto strength = occlusion ? static_cast<std::uint32_t>(std::clamp(
                                        std::lround(cubemap_occlusion_strength), 0l, 100l))
                                  : 0u;
  const auto radius = static_cast<std::uint32_t>(
      std::clamp(std::lround(cubemap_occlusion_radius / 0.05f), 1l, 100l));
  const std::uint32_t debug =
      (occlusion && cubemap_occlusion_debug >= 0.5f && cubemap_occlusion_debug < 1.5f) ? 1u : 0u;
  const auto split = static_cast<std::uint32_t>(std::clamp(std::lround(sssr_split), 0l, 95l));
  return strength | (radius << 7u) | (debug << 14u) | (split << 15u);
}
// psychov17_hue_restore: bits 0..6 contact hardening strength % (0 = off), bit 7
// sharpened-areas debug view.
std::uint32_t CubemapHardeningCode() {
  if (cubemap_contact_hardening < 0.5f || !ModEffectsOn()) return 0u;
  const auto strength = static_cast<std::uint32_t>(
      std::clamp(std::lround(cubemap_contact_hardening_strength), 0l, 100l));
  const std::uint32_t debug = cubemap_occlusion_debug >= 1.5f ? 1u : 0u;
  return strength | (debug << 7u);
}
// Skin controls (effects add-on): while any differs from the game's look, the game's two
// skin scattering passes (0xA1794E98 and 0x64C6F05C) are replaced by
// effects/skin_sss_first_0xA1794E98.frag.vk.glsl and skin_sss_second_0x64C6F05C.frag.vk.glsl
// (the game's shaders plus a DGI block). All at their defaults = the game's shaders run.
float skin_detail = 0.f;       // percent of the unblurred light brought back (see the shader)
float skin_softness = 100.f;   // percent of the game's blur width
float skin_shine = 100.f;      // percent of the game's skin highlights
float skin_quality = 0.f;      // 0 = the game's 7 samples per pass, 1 = High (13)
float skin_color_bleed = 0.f;  // percent of the pre-/post-scatter colour split (see the shader)
std::atomic_bool skin_replace = false;
std::atomic_uint64_t skin_last_replace_ms = 0u;
bool SkinFeaturesOn() {
  return std::lround(skin_detail) != 0l || std::lround(skin_softness) != 100l
         || std::lround(skin_shine) != 100l || skin_quality >= 0.5f
         || std::lround(skin_color_bleed) != 0l;
}
// psychov_cone_response: bits 0..6 Skin Detail %, 7..14 Skin Softness %, 15..21 Compare
// Split %, bit 22 = in use. 0 = the game's look (exact in a float: below 2^24).
std::uint32_t SkinCode() {
  if (!SkinFeaturesOn() || !ModEffectsOn()) return 0u;
  const auto detail = static_cast<std::uint32_t>(std::clamp(std::lround(skin_detail), 0l, 100l));
  const auto softness =
      static_cast<std::uint32_t>(std::clamp(std::lround(skin_softness), 25l, 200l));
  const auto split = static_cast<std::uint32_t>(std::clamp(std::lround(sssr_split), 0l, 95l));
  return detail | (softness << 7u) | (split << 15u) | (1u << 22u);
}
// Beyond-Ultra game settings (quality_table.hpp): raise the game's own Ultra values. All 0 =
// the game's values; nothing is searched or written then.
float ultra_shadows = 0.f;     // 0 Game, 1 = 1.5x, 2 = 2x shadow map size
float ultra_model = 0.f;       // 0 Game, 1 = 1.5x, 2 = 2x model detail (LOD) distance
float ultra_texture = 0.f;     // 0 Game (2.5 GB), 1 = 3 GB, 2 = 4 GB, 3 = 6 GB texture memory
float ultra_volumetric = 0.f;  // 0 Game, 1 = finer, 2 = finest volumetric lighting grid
void SyncQualityTable() {
  namespace quality_table = renodx::games::detroitbecomehuman::quality_table;
  quality_table::g_shadow.store(std::clamp(static_cast<int>(ultra_shadows + 0.5f), 0, 2), std::memory_order_relaxed);
  quality_table::g_model.store(std::clamp(static_cast<int>(ultra_model + 0.5f), 0, 2), std::memory_order_relaxed);
  quality_table::g_texture.store(std::clamp(static_cast<int>(ultra_texture + 0.5f), 0, 3), std::memory_order_relaxed);
  quality_table::g_volumetric.store(std::clamp(static_cast<int>(ultra_volumetric + 0.5f), 0, 2),
                                    std::memory_order_relaxed);
  quality_table::OnSettingsChanged();
}
// psychov_exposure_match: bits 0..7 Skin Shine %, bit 8 Skin Quality High, bits 9..15 Skin
// Color Bleed %.
std::uint32_t SkinShineCode() {
  const auto shine = static_cast<std::uint32_t>(std::clamp(std::lround(skin_shine), 0l, 200l));
  const std::uint32_t quality = skin_quality >= 0.5f ? 1u : 0u;
  const auto bleed = static_cast<std::uint32_t>(std::clamp(std::lround(skin_color_bleed), 0l, 100l));
  return shine | (quality << 8u) | (bleed << 9u);
}
#endif
// One Compare Split for every effect: the same percentage of the screen width goes to
// Reflections (SSSR), GI (SSGI) and AO (XeGTAO / CORTAO / GT-VBAO); each converts it to
// pixels of its own buffer. DOF is not covered (its passes cannot be split per pixel).
void SyncSplit() {
  const int percent = std::clamp(static_cast<int>(sssr_split + 0.5f), 0, 95);
  renodx::games::detroitbecomehuman::dlss::sssr::g_split_percent.store(percent, std::memory_order_relaxed);
  renodx::games::detroitbecomehuman::dlss::xegtao::g_split_percent.store(percent, std::memory_order_relaxed);
#ifdef DETROIT_UPSCALER_FSR
  renodx::games::detroitbecomehuman::dlss::ssgi::g_split_percent.store(percent, std::memory_order_relaxed);
#endif
}
void SyncSssrSettings() {
  namespace sssr = renodx::games::detroitbecomehuman::dlss::sssr;
  sssr::g_replace.store(sssr_enabled >= 0.5f && ModEffectsOn(), std::memory_order_relaxed);
  sssr::g_rays_per_pixel.store(static_cast<int>(sssr_rays + 0.5f) + 1, std::memory_order_relaxed);
  sssr::g_roughness_shortcuts.store(sssr_roughness_shortcuts >= 0.5f, std::memory_order_relaxed);
  sssr::g_early_exit.store(sssr_early_exit >= 0.5f, std::memory_order_relaxed);
  sssr::g_thickness.store(sssr_thickness * 0.01f, std::memory_order_relaxed);
  sssr::g_max_iterations.store(static_cast<int>(sssr_iterations + 0.5f), std::memory_order_relaxed);
  sssr::g_intensity.store(sssr_intensity * 0.01f, std::memory_order_relaxed);
  sssr::g_debug_view.store(static_cast<int>(sssr_debug_view + 0.5f), std::memory_order_relaxed);
  SyncSplit();
  sssr::g_cache_enabled.store(sssr_cache >= 0.5f, std::memory_order_relaxed);
  sssr::g_reflect_unflagged.store(sssr_unflagged >= 0.5f, std::memory_order_relaxed);
  sssr::g_cache_on_unflagged.store(sssr_cache_unflagged >= 0.5f, std::memory_order_relaxed);
  sssr::g_unflagged_full_rays.store(sssr_unflagged_rays >= 0.5f, std::memory_order_relaxed);
  sssr::g_cache_quality.store(static_cast<int>(sssr_cache_quality + 0.5f), std::memory_order_relaxed);
  sssr::g_cache_intensity.store(sssr_cache_intensity * 0.01f, std::memory_order_relaxed);
  sssr::g_cache_max_age.store(static_cast<int>(sssr_cache_max_age + 0.5f), std::memory_order_relaxed);
  sssr::g_cache_unlimited.store(sssr_cache_lifetime >= 0.5f, std::memory_order_relaxed);
  sssr::g_cache_sharp.store(sssr_cache_sharp >= 0.5f, std::memory_order_relaxed);
  sssr::g_cache_layers.store(sssr_cache_layers >= 0.5f ? 2 : 1, std::memory_order_relaxed);
  sssr::g_cache_once_per_pixel.store(sssr_cache_lookups >= 0.5f, std::memory_order_relaxed);
  sssr::g_denoiser.store(sssr_denoiser >= 0.5f ? 1 : 0, std::memory_order_relaxed);
  sssr::g_denoise_stability.store(
      std::clamp(sssr_denoise_stability * 0.01f, 0.f, 1.f), std::memory_order_relaxed);
  sssr::g_denoise_debug.store(
      std::clamp(static_cast<int>(sssr_denoise_debug + 0.5f), 0, 2), std::memory_order_relaxed);
  sssr::g_denoise_sharpness.store(
      std::clamp(sssr_denoise_sharpness * 0.01f, 0.f, 1.f), std::memory_order_relaxed);
#ifdef DETROIT_RT_POC
  // The RT reflection pass follows the mod effects switch only (not SSSREnabled).
  renodx::games::detroitbecomehuman::dlss::rt_poc::SetEffectsOn(RtEffectsOn());  // + the RT key (Dec 2 pm)
#endif
}
void SyncXegtaoSettings() {
  namespace xegtao = renodx::games::detroitbecomehuman::dlss::xegtao;
  xegtao::g_enabled.store(XegtaoOn(), std::memory_order_relaxed);
  // 0 XeGTAO, 1 CORTAO, 2 GT-VBAO, 3 RTAO (research builds only: the menu has no fifth entry otherwise).
  xegtao::g_method.store(ao_source >= 3.5f ? 3 : (ao_source >= 2.5f ? 2 : (ao_source >= 1.5f ? 1 : 0)),
                         std::memory_order_relaxed);
  xegtao::g_quality.store(std::clamp(static_cast<int>(ao_quality + 0.5f), 0, 3), std::memory_order_relaxed);
  xegtao::g_radius.store(ao_radius, std::memory_order_relaxed);
  xegtao::g_strength.store(ao_strength * 0.01f, std::memory_order_relaxed);
  xegtao::g_debug_view.store(static_cast<int>(ao_debug_view + 0.5f), std::memory_order_relaxed);
  xegtao::g_denoise_mode.store(std::clamp(static_cast<int>(denoise_mode + 0.5f), 0, 2), std::memory_order_relaxed);
  xegtao::g_history.store(ao_temporal_filter >= 0.5f, std::memory_order_relaxed);
  xegtao::g_skip_game_ao.store(ao_skip_game_passes >= 0.5f, std::memory_order_relaxed);
#ifdef DETROIT_RT_POC
  // RTAO (RT settings window, Dec 2 pm): its own switch and values. While on it takes the game's AO slot whatever
  // the Ambient Occlusion menu says (one AO feeds the game); off, the menu decides as before.
  if (rt_ao >= 0.5f && RtEffectsOn() && renodx::games::detroitbecomehuman::dlss::rt_poc::ReflectionsWanted()) {
    xegtao::g_enabled.store(ModEffectsOn(), std::memory_order_relaxed);
    xegtao::g_method.store(3, std::memory_order_relaxed);
    xegtao::g_quality.store(2, std::memory_order_relaxed);
    xegtao::g_radius.store(std::max(rt_ao_radius, 0.05f), std::memory_order_relaxed);
    xegtao::g_strength.store(rt_ao_strength * 0.01f, std::memory_order_relaxed);
    // 3 = Black and White AO (Dec 5 2026): shown by the contact apply pass; the AO itself runs as with 0.
    xegtao::g_debug_view.store(std::clamp(static_cast<int>(rt_ao_view + 0.5f), 0, 3), std::memory_order_relaxed);
    renodx::games::detroitbecomehuman::dlss::contact::g_rt_ao_bw_view.store(static_cast<int>(rt_ao_view + 0.5f) == 3, std::memory_order_relaxed);
    xegtao::g_denoise_mode.store(0, std::memory_order_relaxed);
    xegtao::g_rtao_history_live.store(rt_ao_history >= 0.5f ? 1 : 0, std::memory_order_relaxed);
  } else {
    xegtao::g_rtao_history_live.store(-1, std::memory_order_relaxed);
    renodx::games::detroitbecomehuman::dlss::contact::g_rt_ao_bw_view.store(false, std::memory_order_relaxed);
  }
#endif
#ifdef DETROIT_UPSCALER_FSR
  SyncSsgiSettings();  // the GI composite's own AO depends on the source
#endif
}
void SyncModEffects() {
#ifdef DETROIT_UPSCALER_FSR
  SyncSsgiSettings();
#endif
  SyncSssrSettings();
  SyncXegtaoSettings();
#ifdef DETROIT_RT_POC
  SyncRtSettings();  // RT sun shadows follow the Mod / Vanilla switch too (Dec 2 pm)
#endif
#ifdef DETROIT_EFFECTS_ADDON
  void SyncDlaaSharpening();  // below
  SyncDlaaSharpening();  // DGI's DLSS / FSR sharpening follows it too (Dec 3 2026)
#endif
}
float dof_mode = 2.f;
std::atomic_bool retinal_mode_downgraded = false;
float dof_quality = 1.f;
float dof_focus_distance = 100.f;
float dof_blur_radius = 100.f;
float dof_far_strength = 100.f;
float dof_vanilla_transition = 100.f;
float dof_fill_coc_reconstruction = 0.f;
float dof_fill_transition = 0.f;
float dof_fill_rgb_reconstruction = 0.f;
float experimental_motion_blur = 0.f;
// Even Motion Blur (Dec 3 2026, the author's ultrawide report): the game's motion blur counts on-screen pixels, so on a
// wide screen the sides (stretched by the flat projection) blur first and longer when the camera turns. On divides
// that stretch back out in the three motion-blur passes (effects/motion_blur_even.h). 1 = On (a correction).
float even_motion_blur = 1.f;
#ifdef DETROIT_EFFECTS_ADDON
// Motion Blur section (Dec 3 2026, the author: "better motion blur"). Both 0 = the game's blur, bit for bit
// (effects/motion_blur_shutter.h; UpdateMotionBlurCode() below).
float motion_blur_shutter = 0.f;  // 0 Game, 1 Camera (180-degree shutter), 2 Film 24 fps (1/48 s)
float motion_blur_quality = 0.f;  // 0 Game, 1 Improved (reconstruction filter in the final pass)
#endif
float film_grain = 100.f;  // percent of the game's own grain; 100 = unchanged
#ifndef DETROIT_EFFECTS_ADDON
float bloom_strength = 100.f;   // percent of the game's bloom added to the scene
float bloom_threshold = 100.f;  // percent of the game's bright-pass threshold
float bloom_size = 100.f;       // percent of the game's bloom blur radius
float bloom_debug_view = 0.f;   // 0 Off, 1 Bloom only (x8)
// Colour looks (Dec 3 2026, the author: "All four"): strengths in percent, 0 = off (the game's look). Shaders:
// hdr/dgi_looks.h (Film Print, Natural in the scene pass) and hdr/bloom_composite (Night Vision, Halation).
float look_film_print = 0.f;
float look_natural = 0.f;
float look_night_vision = 0.f;
float look_night_view = 0.f;  // 1 = light-level view (cd/m^2 bands) instead of the picture
float look_halation = 0.f;
#endif
dof::RuntimeController dof_runtime_controller;
std::atomic_bool dof_tracking_enabled = false;
// Set by every observed DOF pass and cleared by each per-present update. Some
// setups deliver two present events per frame; the second one sees no passes
// and would otherwise drop the enhanced mode straight back to Vanilla before
// the next frame's draws.
std::atomic_bool dof_pass_seen_since_update = false;
bool dof_last_update_had_passes = false;
float retinal_fixation_x = 50.f;
float retinal_fixation_y = 50.f;
float retinal_strength = 100.f;
float retinal_horizontal_fov =
    retinal::kDefaultHorizontalScreenAngleDegrees;
float retinal_maximum_sigma = retinal::kMaximumSigmaPixels;
retinal::Runtime retinal_runtime;
retinal_observability::RunResultState retinal_run_result_state(
    retinal::RunResult::kNotRetinalMode);
retinal_observability::CaptureDiagnosticState retinal_capture_diagnostic_state;
std::atomic_bool retinal_force_disabled = false;
std::atomic_bool retinal_restore_failure_logged = false;
float render_debug_mode = 0.f;
float render_debug_dashboard = 0.f;
float render_debug_single_source =
    static_cast<float>(render_debug::Source::kDofFullResolutionCoc);
float render_debug_custom_slot_1 =
    static_cast<float>(render_debug::Source::kDofFullResolutionCoc);
float render_debug_custom_slot_2 =
    static_cast<float>(render_debug::Source::kTemporalDepth);
float render_debug_custom_slot_3 =
    static_cast<float>(render_debug::Source::kSceneBeforeGrade);
float render_debug_channel = 0.f;
float render_debug_mapping = 0.f;
float render_debug_opacity = 100.f;
render_debug::RuntimeController render_debug_runtime_controller;
std::atomic_bool render_debug_temporal_replacement_active = false;
const std::vector<std::string> render_debug_source_labels = {
    "None",
    "DOF Coarse CoC",
    "DOF Full-resolution CoC",
    "DOF Near Alpha",
    "DOF Far Alpha",
    "DOF Gather/Fill Near + Far",
    "TAA Depth",
    "TAA Motion Vectors",
    "TAA History",
    "Scene Before Grade",
    "Scene After Grade",
    "Scene Luminance",
    "GTAO (Unavailable)",
    "Diffuse Lighting (Unavailable)",
    "Specular Lighting (Unavailable)",
    "Retinal Fixation (Unavailable)",
    "Retinal Eccentricity (Unavailable)",
    "Retinal Nyquist (Unavailable)",
    "Retinal Radius (Unavailable)",
    "DOF Vanilla Transition Control",
    "DOF Final Vanilla Transition",
};
std::once_flag dof_build_verification_once;
std::atomic_bool dof_supported_executable = false;
std::atomic_bool dof_device_reset_logged = false;
std::atomic_bool aspect_ratio_enabled = true;
std::atomic_uint32_t output_width = 0u;
std::atomic_uint32_t output_height = 0u;
HMODULE addon_module = nullptr;
std::atomic_bool addon_attached = false;
std::atomic_bool bootstrap_setup_attempted = false;
bool embedded_hooks_requested_at_startup = false;
std::atomic_bool embedded_hooks_active = false;
embedded_dlss::ExtensionCache initial_extension_cache;
