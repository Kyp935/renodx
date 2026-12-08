/*
 * SPDX-License-Identifier: MIT
 */

#define ImTextureID ImU64
#define DEBUG_LEVEL_0

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <limits>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include <Windows.h>

#ifdef DETROIT_EFFECTS_ADDON
#include <detours.h>  // aim pick fix (Dec 6 2026)
#endif

#ifdef DETROIT_UPSCALER_FSR
#define DETROIT_UPSCALER_NAME "DLSS/FSR"
#else
#define DETROIT_UPSCALER_NAME "DLAA"
#endif

#include <deps/imgui/imgui.h>
#include <embed/shaders.h>
// The fork references a temporal_aux_exact shader that was never committed;
// build the committed temporal_aux.comp.vk.glsl instead.
#include <embed/temporal_aux.h>
#include <include/reshade.hpp>

#include "../../mods/shader.hpp"
#include "../../templates/settings.hpp"
#include "../../utils/cross_addon.hpp"
#include "../../utils/date.hpp"
#include "../../utils/settings.hpp"
#include "../../utils/swapchain.hpp"
#include "./dlss/embedded_bootstrap.hpp"
#include "./debug/render_debug.hpp"
#include "./effects/dof_runtime.hpp"
#include "./effects/retinal_capture.hpp"
#include "./effects/retinal_observability.hpp"
#include "./hdr/peak_brightness.hpp"
#include "./shared.h"
#include "./dlss/temporal_capture.hpp"
#include "./dlss/sssr_state.hpp"
#ifdef DETROIT_TEST_TOOLS
#include "./dlss/aim_probe.hpp"  // aim test 3 (Dec 6 2026; test build only since 1.0.1)
#endif
#include "./dlss/ssr_capture.hpp"
#include "./dlss/cubemap_probe.hpp"
#include "./dlss/surface_capture.hpp"
#include "./dlss/xegtao_state.hpp"
#include "./dlss/ao_capture.hpp"
#include "./dlss/ssgi_state.hpp"
#include "./dlss/contact_state.hpp"
#include "./dlss/fg_probe.hpp"
#ifdef DETROIT_UPSCALER_FSR
#include "./dlss/fg_streamline.hpp"
#include "./dlss/fg_swapchain.hpp"
#include "./dlss/texture_bias.hpp"  // Texture Sharpness (Dec 3 2026)
#include "./dlss/jitter_patch.hpp"  // Jitter Pattern (Dec 3 2026)
#include "./dlss/frame_capture.hpp"  // Frame Capture test tool (Dec 3 2026)
#ifdef DETROIT_TEST_TOOLS
#include "./dlss/cut_pictures.hpp"  // Cut Pictures test tool (Dec 4 2026 night)
#include "./dlss/bug_watch.hpp"  // Caps Lock bug marker, hitches, crash trace (Dec 7 2026)
#endif
#include "./dlss/test_tools.hpp"  // kTestLogs: test-build-only log lines (Dec 3 2026)
#endif
#ifdef DETROIT_RT_POC
#include "./dlss/rt_poc.hpp"
#endif
#ifdef DETROIT_EFFECTS_ADDON
#include "./dlss/albedo_probe.hpp"  // Material Colors (all builds since the Dec 2 2026 merge)
#include "./dlss/defrag_alias_fix.hpp"  // Ultrawide menu crash fix (Dec 3 2026, all builds)
#include "./dlss/pipeline_disk_cache.hpp"  // saved cache for our own pipelines (Dec 7 2026, all builds)
#endif
#include "./ultrawide.hpp"
#include "./frame_limiter.hpp"
#include "./quality_table.hpp"

#ifndef DETROIT_EFFECTS_ADDON
namespace renodx::games::detroitbecomehuman::dlss::embedded {

void SetRuntimeCommandTracking(bool) {}
bool CanInsertComputeWriteBarrier(std::uint64_t) { return false; }
bool InsertComputeWriteBarrier(std::uint64_t) { return false; }

bool CaptureDofCompositeImageSnapshot(
    std::uint64_t,
    DofCompositeImageSnapshot* snapshot,
    DofCompositeCaptureDetail* detail) {
  if (snapshot != nullptr) *snapshot = {};
  if (detail != nullptr) *detail = DofCompositeCaptureDetail::kNotAttempted;
  return false;
}

bool ReleaseDofCompositeImageSnapshot(const DofCompositeImageSnapshot&) {
  return false;
}

bool RestoreDofCompositeComputeState(
    const DofCompositeImageSnapshot&,
    const void*,
    std::uint32_t) {
  return false;
}

}  // namespace renodx::games::detroitbecomehuman::dlss::embedded

#endif

#ifdef DETROIT_UPSCALER_FSR
namespace renodx::games::detroitbecomehuman::dlss::fsr {
void SetTuning(int jitter_mode, bool jitter_cancellation);
void SetStability(float bright_pixels, float thin_objects);
void SetActive(bool active);
bool IsActive();
}  // namespace renodx::games::detroitbecomehuman::dlss::fsr

namespace renodx::games::detroitbecomehuman::dlss {
extern std::atomic<int> g_dlss_jitter_mode;
extern std::atomic<bool> g_dlss_mv_jittered;
}
#endif

namespace {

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
float upscaler_cut_reset = 1.f;  // 1 = also reset DLSS / FSR, GI and FG at cuts the game's TAA misses (default, the author 2026-11-30)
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
  rt::SetReflectionLabel(rt_label >= 0.5f);
  rt::SetSpecularOcclusionLive(rt_on && rt_spec_occ >= 0.5f ? 1 : 0);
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
  // Not a reflection setting, but read at the game's SSR temporal pass (ssr_capture.hpp).
  sssr::g_upscaler_cut_reset.store(upscaler_cut_reset >= 0.5f, std::memory_order_relaxed);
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

std::filesystem::path GetModulePath(HMODULE module) {
  std::vector<wchar_t> path(1024u);
  for (;;) {
    const DWORD length = GetModuleFileNameW(
        module, path.data(), static_cast<DWORD>(path.size()));
    if (length == 0u) return {};
    if (length < path.size() - 1u) {
      return std::filesystem::path(std::wstring(path.data(), length));
    }
    path.resize(path.size() * 2u);
  }
}

std::string ReadConfigString(const char* section, const char* key) {
  std::size_t size = 0u;
  if (!reshade::get_config_value(nullptr, section, key, nullptr, &size) || size == 0u) {
    return {};
  }
  std::string value(size, '\0');
  if (!reshade::get_config_value(nullptr, section, key, value.data(), &size)) return {};
  value.resize(std::min(size, value.size()));
  while (!value.empty() && value.back() == '\0') value.pop_back();
  return value;
}

std::vector<std::string> ReadConfigArray(const char* section, const char* key) {
  std::size_t size = 0u;
  if (!reshade::get_config_value(nullptr, section, key, nullptr, &size) || size == 0u) {
    return {};
  }
  std::string raw(size, '\0');
  if (!reshade::get_config_value(nullptr, section, key, raw.data(), &size)) return {};
  std::vector<std::string> values;
  for (std::size_t offset = 0u; offset < raw.size();) {
    const std::size_t length = std::strlen(raw.c_str() + offset);
    if (length == 0u) break;
    values.emplace_back(raw.c_str() + offset, length);
    offset += length + 1u;
  }
  return values;
}

bool EnsureLoadFromDllMainEntry() {
  const auto filename = GetModulePath(addon_module).filename().string();
  if (filename.empty()) return false;
  auto values = ReadConfigArray("ADDON", "LoadFromDllMain");
  if (!embedded_dlss::MergeLoadFromDllMainEntry(&values, filename)) return true;
  std::string serialized;
  for (const auto& value : values) {
    serialized.append(value);
    serialized.push_back('\0');
  }
  reshade::set_config_value(
      nullptr, "ADDON", "LoadFromDllMain", serialized.data(), serialized.size());
  reshade::log::message(
      reshade::log::level::warning,
      "Detroit DLSS: added addon to ADDON.LoadFromDllMain; restart required.");
  return true;
}

#ifdef DETROIT_EFFECTS_ADDON
// Replaces the numeric value of one key in the game's GraphicOptions.JSON. The
// game reads that file at startup and rewrites it when its graphics options are
// saved, so callers re-apply their choice on every launch.
void SetGraphicsOptionNumber(const char* key_name, const char* value) {
  const auto path = GetModulePath(nullptr).parent_path() / L"GraphicOptions.JSON";
  const HANDLE input = CreateFileW(
      path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
      OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (input == INVALID_HANDLE_VALUE) {
    reshade::log::message(
        reshade::log::level::warning,
        "Detroit graphics options: GraphicOptions.JSON not found; nothing changed.");
    return;
  }
  LARGE_INTEGER size = {};
  std::string text;
  if (GetFileSizeEx(input, &size) != FALSE && size.QuadPart > 0
      && size.QuadPart < (1 << 20)) {
    text.resize(static_cast<std::size_t>(size.QuadPart));
    DWORD read = 0u;
    if (ReadFile(input, text.data(), static_cast<DWORD>(text.size()), &read, nullptr)
        == FALSE) {
      read = 0u;
    }
    text.resize(read);
  }
  CloseHandle(input);
  const std::string key = std::string("\"") + key_name + "\"";
  const auto key_position = text.find(key);
  if (key_position == std::string::npos) return;
  const auto colon = text.find(':', key_position + key.size());
  if (colon == std::string::npos) return;
  auto start = colon + 1u;
  while (start < text.size() && (text[start] == ' ' || text[start] == '\t')) ++start;
  auto end = start;
  while (end < text.size()
         && ((text[end] >= '0' && text[end] <= '9') || text[end] == '.'
             || text[end] == '-' || text[end] == '+' || text[end] == 'e'
             || text[end] == 'E')) {
    ++end;
  }
  if (end == start) return;
  if (text.compare(start, end - start, value) == 0) return;
  text.replace(start, end - start, value);
  // Written to a temporary file next to it, checked, then swapped in (Dec 2 2026 code review:
  // it was rewritten in place, so a failed write could leave the game's options cut off).
  std::filesystem::path temp_path = path;
  temp_path += L".dgi-tmp";
  const HANDLE output = CreateFileW(
      temp_path.c_str(), GENERIC_WRITE, 0u, nullptr, CREATE_ALWAYS,
      FILE_ATTRIBUTE_NORMAL, nullptr);
  if (output == INVALID_HANDLE_VALUE) {
    reshade::log::message(
        reshade::log::level::warning,
        "Detroit graphics options: could not write GraphicOptions.JSON.");
    return;
  }
  DWORD written = 0u;
  BOOL ok = WriteFile(
      output, text.data(), static_cast<DWORD>(text.size()), &written, nullptr);
  if (ok != FALSE && written != static_cast<DWORD>(text.size())) ok = FALSE;
  if (ok != FALSE) ok = FlushFileBuffers(output);
  CloseHandle(output);
  if (ok != FALSE) {
    ok = MoveFileExW(
        temp_path.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH);
  }
  if (ok == FALSE) DeleteFileW(temp_path.c_str());
  const std::string message = std::string("Detroit graphics options: ")
                              + (ok != FALSE ? "set " : "failed to set (the file is unchanged) ")
                              + key_name + " to " + value + ".";
  reshade::log::message(
      ok != FALSE ? reshade::log::level::info : reshade::log::level::warning,
      message.c_str());
}

void ApplyUncapFps() { SetGraphicsOptionNumber("FRAME_RATE_LIMIT", "4"); }

// Reads one numeric key of the game's GraphicOptions.JSON (Dec 3 2026: Texture Sharpness needs the render scale).
bool ReadGraphicsOptionNumber(const char* key_name, float* out) {
  const auto path = GetModulePath(nullptr).parent_path() / L"GraphicOptions.JSON";
  const HANDLE input = CreateFileW(
      path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
      OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (input == INVALID_HANDLE_VALUE) return false;
  LARGE_INTEGER size = {};
  std::string text;
  if (GetFileSizeEx(input, &size) != FALSE && size.QuadPart > 0 && size.QuadPart < (1 << 20)) {
    text.resize(static_cast<std::size_t>(size.QuadPart));
    DWORD read = 0u;
    if (ReadFile(input, text.data(), static_cast<DWORD>(text.size()), &read, nullptr) == FALSE) read = 0u;
    text.resize(read);
  }
  CloseHandle(input);
  const std::string key = std::string("\"") + key_name + "\"";
  const auto key_position = text.find(key);
  if (key_position == std::string::npos) return false;
  const auto colon = text.find(':', key_position + key.size());
  if (colon == std::string::npos) return false;
  const char* begin = text.c_str() + colon + 1u;
  char* end = nullptr;
  const float value = std::strtof(begin, &end);
  if (end == begin || !std::isfinite(value)) return false;
  *out = value;
  return true;
}

// Index 0 leaves the game's own setting alone. Values below 0.7 need the
// in-memory minimum patch (UnlockLowResolutionScale, defined further down).
// AMD FSR presets: Native AA, Quality (1.5x), Balanced (1.7x), Performance (2x),
// Ultra Performance (3x). Ultra Performance uses 0.334 so the render size stays
// at or above one third of the output.
constexpr const char* kResolutionScaleValues[] = {
    nullptr, "1.0", "0.667", "0.588", "0.5", "0.334"};
constexpr int kFirstLowResolutionScaleIndex = 2;

void UnlockLowResolutionScale();

void ApplyResolutionScaleOverride(int index) {
  constexpr int count = static_cast<int>(std::size(kResolutionScaleValues));
  if (index <= 0 || index >= count) return;
  if (index >= kFirstLowResolutionScaleIndex) UnlockLowResolutionScale();
  SetGraphicsOptionNumber("RESOLUTION_SCALING", kResolutionScaleValues[index]);
}
#endif

embedded_dlss::ExtensionCache ReadExtensionCache() {
  embedded_dlss::ExtensionCache cache;
#ifdef DETROIT_UPSCALER_FSR
  {
    // Pick the upscaler once per launch: DLSS needs an NVIDIA driver and
    // nvngx_dlss.dll next to the add-on; otherwise FSR is used.
    float choice = 0.f;  // 0 = Auto, 1 = FSR, 2 = DLSS
    (void)reshade::get_config_value(nullptr, "renodx-preset1", "UpscalerBackend", choice);
    std::array<wchar_t, MAX_PATH + 1u> system_directory = {};
    const UINT system_length = GetSystemDirectoryW(
        system_directory.data(), static_cast<UINT>(system_directory.size()));
    const bool nvidia_driver =
        system_length != 0u && system_length < system_directory.size()
        && std::filesystem::exists(
            std::filesystem::path(system_directory.data()) / L"nvapi64.dll");
    const bool ngx_present = std::filesystem::is_regular_file(
        GetModulePath(addon_module).parent_path() / L"nvngx_dlss.dll");
    const bool dlss_possible = nvidia_driver && ngx_present;
    const bool use_dlss = choice >= 1.5f ? dlss_possible : (choice < 0.5f && dlss_possible);
    renodx::games::detroitbecomehuman::dlss::fsr::SetActive(!use_dlss);
    reshade::log::message(
        reshade::log::level::info,
        use_dlss ? "Detroit upscaler: DLSS selected."
                 : (choice >= 1.5f
                        ? "Detroit upscaler: DLSS requested but unavailable (needs NVIDIA driver and nvngx_dlss.dll); using FSR."
                        : "Detroit upscaler: FSR selected."));
    if (!use_dlss) {
      // FSR needs no NGX-specific Vulkan extensions, so there is nothing to
      // probe. Hand the layer a valid empty cache so its early hooks attach on
      // any DetroitBecomeHuman.exe (Steam or Epic).
      cache.schema_version = embedded_dlss::kCacheSchemaVersion;
      cache.ready = true;
      cache.executable_sha256 = std::string(embedded_dlss::kSupportedExecutableSha256);
      return cache;
    }
  }
#endif
  int schema = 0;
  bool ready = false;
  (void)reshade::get_config_value(
      nullptr, "RENODX_DETROIT_DLSS", "BootstrapVersion", schema);
  (void)reshade::get_config_value(
      nullptr, "RENODX_DETROIT_DLSS", "BootstrapReady", ready);
  cache.schema_version = schema > 0 ? static_cast<std::uint32_t>(schema) : 0u;
  cache.ready = ready;
  cache.executable_sha256 =
      ReadConfigString("RENODX_DETROIT_DLSS", "ExecutableSha256");
  cache.instance_extensions =
      ReadConfigString("RENODX_DETROIT_DLSS", "InstanceExtensions");
  cache.device_extensions =
      ReadConfigString("RENODX_DETROIT_DLSS", "DeviceExtensions");
  return cache;
}

bool ReadStartupEmbeddedHookRequest() {
  float startup_dof_mode = 0.f;
  (void)reshade::get_config_value(
      nullptr, "renodx-preset1", "DepthOfFieldMode", startup_dof_mode);
  return embedded_dlss::NeedsEmbeddedBridge(
      DETROIT_DLSS_MODE_NATIVE,
      startup_dof_mode >= 2.5f);
}

void WriteExtensionCache(const embedded_dlss::ExtensionCache& cache) {
  reshade::set_config_value(
      nullptr, "RENODX_DETROIT_DLSS", "BootstrapReady", false);
  reshade::set_config_value(
      nullptr,
      "RENODX_DETROIT_DLSS",
      "BootstrapVersion",
      static_cast<int>(cache.schema_version));
  reshade::set_config_value(
      nullptr, "RENODX_DETROIT_DLSS", "ExecutableSha256", cache.executable_sha256.c_str());
  reshade::set_config_value(
      nullptr, "RENODX_DETROIT_DLSS", "InstanceExtensions", cache.instance_extensions.c_str());
  reshade::set_config_value(
      nullptr, "RENODX_DETROIT_DLSS", "DeviceExtensions", cache.device_extensions.c_str());
  reshade::set_config_value(
      nullptr, "RENODX_DETROIT_DLSS", "BootstrapReady", cache.ready);
}

struct ReShadeCaptureState {
  bool initialized = false;
  bool enabled = false;
  bool captured = false;
  bool automatic_postfix = true;
  DetroitDlssMode observed_mode = DETROIT_DLSS_MODE_NATIVE;
  std::uint64_t last_evaluation_serial = 0u;
  std::uint32_t stable_frames = 0u;
  std::uint32_t delay_seconds = RESHADE_CAPTURE_DEFAULT_DELAY_SECONDS;
  std::chrono::steady_clock::time_point stable_since;
  bool stable_since_valid = false;
  std::string postfix;
};

std::mutex reshade_capture_mutex;
ReShadeCaptureState reshade_capture;

void LogUltrawide(reshade::log::level level, const std::string& message) {
  reshade::log::message(level, ("Detroit ultrawide: " + message).c_str());
}

void LogReShadeCapture(reshade::log::level level, const std::string& message) {
  reshade::log::message(level, ("Detroit ReShade capture: " + message).c_str());
}

std::string GetDlssModePostfix(DetroitDlssMode mode) {
  switch (mode) {
    case DETROIT_DLSS_MODE_NATIVE:
      return "Native-TAA";
    case DETROIT_DLSS_MODE_DLAA:
      return "DLAA";
    default:
      return "Unknown-Mode";
  }
}

bool InitializeReShadeCaptureRequest() {
  std::scoped_lock lock(reshade_capture_mutex);
  if (reshade_capture.initialized) return reshade_capture.enabled;
  reshade_capture.initialized = true;

  std::array<char, 96u> value = {};
  const DWORD length = GetEnvironmentVariableA(
      RESHADE_CAPTURE_ENVIRONMENT,
      value.data(),
      static_cast<DWORD>(value.size()));
  if (length == 0u || length >= value.size()) return false;

  const std::string_view requested(value.data(), length);
  reshade_capture.enabled = true;
  reshade_capture.automatic_postfix = requested == "1" || requested == "auto";
  if (!reshade_capture.automatic_postfix) {
    reshade_capture.postfix.reserve(requested.size());
    for (const unsigned char character : requested) {
      const bool allowed = (character >= 'a' && character <= 'z')
                           || (character >= 'A' && character <= 'Z')
                           || (character >= '0' && character <= '9')
                           || character == '-' || character == '_';
      reshade_capture.postfix.push_back(allowed ? static_cast<char>(character)
                                                : '-');
    }
    if (reshade_capture.postfix.empty()) {
      reshade_capture.automatic_postfix = true;
    }
  }

  std::array<char, 16u> delay_value = {};
  const DWORD delay_length = GetEnvironmentVariableA(
      RESHADE_CAPTURE_DELAY_ENVIRONMENT,
      delay_value.data(),
      static_cast<DWORD>(delay_value.size()));
  if (delay_length != 0u && delay_length < delay_value.size()) {
    std::uint32_t requested_delay = 0u;
    const auto* begin = delay_value.data();
    const auto* end = begin + delay_length;
    const auto parse_result = std::from_chars(begin, end, requested_delay);
    if (parse_result.ec == std::errc{} && parse_result.ptr == end
        && requested_delay <= RESHADE_CAPTURE_MAX_DELAY_SECONDS) {
      reshade_capture.delay_seconds = requested_delay;
    } else {
      LogReShadeCapture(
          reshade::log::level::warning,
          std::format(
              "ignored invalid {} value '{}'; expected 0-{} seconds.",
              RESHADE_CAPTURE_DELAY_ENVIRONMENT,
              std::string_view(begin, delay_length),
              RESHADE_CAPTURE_MAX_DELAY_SECONDS));
    }
  }

  LogReShadeCapture(
      reshade::log::level::info,
      std::format(
          "one clean internal screenshot requested after {} stable frames and "
          "{} stable seconds.",
          RESHADE_CAPTURE_STABLE_FRAMES,
          reshade_capture.delay_seconds));
  temporal_capture::SetEvaluationSerialTracking(true);
  return true;
}


void StoreRuntimeFloat(volatile LONG* destination, float value) {
  const auto bits = std::bit_cast<std::uint32_t>(value);
  InterlockedExchange(destination, static_cast<LONG>(bits));
}

void RefreshUltrawideValues() {
  auto values = ultrawide::CalculateActiveValues(
      output_width.load(std::memory_order_relaxed),
      output_height.load(std::memory_order_relaxed),
      aspect_ratio_enabled.load(std::memory_order_relaxed)
          && !ultrawide_force_vanilla.load(std::memory_order_relaxed));
#ifdef DETROIT_TEST_TOOLS  // test build only (Dec 3 2026): Ultrawide menu crash hunt
  // TestUltrawideParts=1: only the 3D scene is widened (the UI keeps 16:9); 2: only the UI (Scaleform) is widened.
  int parts = 0;
  (void)reshade::get_config_value(nullptr, "renodx-preset1", "TestUltrawideParts", parts);
  if (parts == 1) values.ui_half_extent = ultrawide::kNativeUiHalfExtent;
  if (parts == 2) values.aspect_ratio = ultrawide::kVanillaAspect;
  if (parts != 0) {
    reshade::log::message(
        reshade::log::level::warning,
        std::format("Detroit ultrawide: TEST TestUltrawideParts={} (scene aspect {:.6f}, Scaleform half-extent {:.6f})",
                    parts, values.aspect_ratio, values.ui_half_extent)
            .c_str());
  }
#endif

  if (auto* runtime_data = ultrawide_runtime_data.load(std::memory_order_acquire);
      runtime_data != nullptr) {
    StoreRuntimeFloat(&runtime_data->aspect_ratio_bits, values.aspect_ratio);
    StoreRuntimeFloat(&runtime_data->ui_half_extent_bits, values.ui_half_extent);
  }
}

void ForceUltrawideRuntimeVanilla() {
  ultrawide_force_vanilla.store(true, std::memory_order_release);
  if (auto* runtime_data = ultrawide_runtime_data.load(std::memory_order_acquire);
      runtime_data != nullptr) {
    StoreRuntimeFloat(&runtime_data->aspect_ratio_bits, ultrawide::kVanillaAspect);
    StoreRuntimeFloat(
        &runtime_data->ui_half_extent_bits, ultrawide::kNativeUiHalfExtent);
  }
}

void ApplyAspectRatioMode(float selected_mode) {
  const bool enabled = selected_mode >= 0.5f;
  aspect_ratio_mode = enabled ? 1.f : 0.f;
  aspect_ratio_enabled.store(enabled, std::memory_order_relaxed);
  RefreshUltrawideValues();

  if (ultrawide_installed.load(std::memory_order_acquire)) {
    const auto width = output_width.load(std::memory_order_relaxed);
    const auto height = output_height.load(std::memory_order_relaxed);
    const auto values = ultrawide::CalculateActiveValues(
        width,
        height,
        enabled && !ultrawide_force_vanilla.load(std::memory_order_relaxed));
    LogUltrawide(
        reshade::log::level::info,
        std::format(
            "aspect mode changed: swapchain {}x{}, scene aspect {:.6f}, Scaleform half-extent {:.6f}, mode {}.",
            width,
            height,
            values.aspect_ratio,
            values.ui_half_extent,
            enabled ? "Auto" : "Vanilla 16:9"));
  }
}

void OnAspectRatioModeChanged() {
  ApplyAspectRatioMode(aspect_ratio_mode);
}

void RefreshEmbeddedCommandTracking() {
  const bool requested = embedded_dlss::NeedsRuntimeCommandTracking(
      temporal_capture::GetMode(), dof_mode >= 2.5f);
  embedded_dlss::SetRuntimeCommandTracking(
      requested && embedded_hooks_active.load(std::memory_order_acquire));
}

void ApplyDlssMode(float selected_mode) {
  auto next_mode =
      renodx::games::detroitbecomehuman::dlss_policy::ParsePersistedDlssMode(
          selected_mode);
  if (!embedded_dlss::kDlssRuntimeEnabled) {
    next_mode = DETROIT_DLSS_MODE_NATIVE;
  }
  dlss_mode = static_cast<float>(next_mode);
  temporal_capture::SetMode(next_mode);
  RefreshEmbeddedCommandTracking();
}

void OnDlssModeChanged() {
  ApplyDlssMode(dlss_mode);
}

ultrawide::PatchOperationResult AtomicWriteRipDisplacement(
    std::uint8_t* destination,
    std::int32_t expected,
    std::int32_t replacement,
    DWORD& original_protection) {
  constexpr std::uintptr_t kAtomicWordSize = sizeof(LONG64);
  const auto destination_address = reinterpret_cast<std::uintptr_t>(destination);
  const auto atomic_address = destination_address & ~(kAtomicWordSize - 1u);
  const auto displacement_offset = destination_address - atomic_address;
  if (displacement_offset + sizeof(std::int32_t) > kAtomicWordSize) {
    LogUltrawide(
        reshade::log::level::error,
        "RIP displacement crosses an atomic 64-bit word boundary.");
    return {};
  }

  auto* atomic_word = reinterpret_cast<volatile LONG64*>(atomic_address);
  DWORD old_protection = 0;
  if (VirtualProtect(
          reinterpret_cast<void*>(atomic_address),
          kAtomicWordSize,
          PAGE_EXECUTE_READWRITE,
          &old_protection)
      == FALSE) {
    LogUltrawide(
        reshade::log::level::error,
        std::format("VirtualProtect failed before write (error {}).", GetLastError()));
    return {};
  }
  if (original_protection == 0u) original_protection = old_protection;

  ultrawide::PatchOperationResult result;
  const LONG64 observed = InterlockedCompareExchange64(atomic_word, 0, 0);
  std::int32_t observed_displacement = 0;
  std::memcpy(
      &observed_displacement,
      reinterpret_cast<const std::uint8_t*>(&observed) + displacement_offset,
      sizeof(observed_displacement));

  switch (ultrawide::DecideDisplacementWrite(
      observed_displacement, expected, replacement)) {
    case ultrawide::DisplacementWriteAction::kAlreadyReplaced:
      result.bytes_written = true;
      break;
    case ultrawide::DisplacementWriteAction::kWriteReplacement: {
      LONG64 desired = observed;
      std::memcpy(
          reinterpret_cast<std::uint8_t*>(&desired) + displacement_offset,
          &replacement,
          sizeof(replacement));
      result.bytes_written =
          InterlockedCompareExchange64(atomic_word, desired, observed) == observed;
      if (result.bytes_written) {
        FlushInstructionCache(
            GetCurrentProcess(),
            reinterpret_cast<const void*>(atomic_address),
            kAtomicWordSize);
      } else {
        LogUltrawide(
            reshade::log::level::error,
            "RIP displacement changed concurrently; atomic patch was refused.");
      }
      break;
    }
    case ultrawide::DisplacementWriteAction::kRefuse:
      LogUltrawide(
          reshade::log::level::error,
          "RIP displacement no longer has the expected value; atomic patch was refused.");
      break;
  }

  const DWORD final_protection = original_protection;
  DWORD ignored_protection = 0;
  result.final_protection_restored = VirtualProtect(
                                         reinterpret_cast<void*>(atomic_address),
                                         kAtomicWordSize,
                                         final_protection,
                                         &ignored_protection)
                                     != FALSE;
  if (!result.final_protection_restored) {
    LogUltrawide(
        reshade::log::level::error,
        std::format("VirtualProtect failed while restoring protection (error {}).", GetLastError()));
  }
  return result;
}

#ifdef DETROIT_EFFECTS_ADDON
// Resolution scales below the game's own 70% minimum need the game's minimum
// changed before the game starts (it builds its setting limits before this
// add-on loads), so that is done on the exe itself by "Patch Detroit exe.cmd".
// This only checks whether the running exe carries that change and says so in
// the log; it never modifies the game.
void UnlockLowResolutionScale() {
  constexpr std::uint32_t kEpicTimestamp = 0x64DD157Eu;
  constexpr std::uint32_t kEpicImageSize = 0x0388F000u;
  constexpr std::size_t kLoadRva = 0x15D076u;
  constexpr std::array<std::uint8_t, 4> kLoadOpcode = {0xF3, 0x0F, 0x10, 0x05};
  constexpr std::int32_t kOriginalDisplacement = 0x01D40DCE;  // -> 0.7f
  constexpr std::int32_t kLowDisplacement = 0x01777C02;       // -> 0.1f

  static std::atomic_bool reported = false;
  if (reported.exchange(true, std::memory_order_acq_rel)) return;

  const auto* module_base =
      reinterpret_cast<const std::uint8_t*>(GetModuleHandleW(nullptr));
  if (module_base == nullptr) return;
  const auto* dos_header = reinterpret_cast<const IMAGE_DOS_HEADER*>(module_base);
  if (dos_header->e_magic != IMAGE_DOS_SIGNATURE) return;
  const auto* nt_headers = reinterpret_cast<const IMAGE_NT_HEADERS64*>(
      module_base + dos_header->e_lfanew);
  if (nt_headers->Signature != IMAGE_NT_SIGNATURE
      || nt_headers->FileHeader.TimeDateStamp != kEpicTimestamp
      || nt_headers->OptionalHeader.SizeOfImage != kEpicImageSize
      || std::memcmp(module_base + kLoadRva, kLoadOpcode.data(), kLoadOpcode.size()) != 0) {
    reshade::log::message(
        reshade::log::level::warning,
        "Detroit resolution scale: scales below 70% are only supported on the Epic build of the game.");
    return;
  }
  std::int32_t displacement = 0;
  std::memcpy(&displacement, module_base + kLoadRva + kLoadOpcode.size(), sizeof(displacement));
  if (displacement == kLowDisplacement) {
    reshade::log::message(
        reshade::log::level::info,
        "Detroit resolution scale: the exe's 70% minimum is already lowered; scales below 70% are available.");
  } else if (displacement == kOriginalDisplacement) {
    reshade::log::message(
        reshade::log::level::warning,
        "Detroit resolution scale: the game's exe still has its 70% minimum, so the game will use 70% instead. Run \"Patch Detroit exe.cmd\" once to allow lower scales.");
  }
}
#endif

struct MainModuleText {
  std::uint8_t* module_base;
  std::span<const std::uint8_t> text;
  const ultrawide::BuildSpec* build;
};

std::optional<MainModuleText> GetSupportedMainModuleText() {
  auto* module_base = reinterpret_cast<std::uint8_t*>(GetModuleHandleW(nullptr));
  if (module_base == nullptr) return std::nullopt;

  const auto* dos_header = reinterpret_cast<const IMAGE_DOS_HEADER*>(module_base);
  if (dos_header->e_magic != IMAGE_DOS_SIGNATURE) return std::nullopt;

  const auto* nt_headers = reinterpret_cast<const IMAGE_NT_HEADERS64*>(
      module_base + dos_header->e_lfanew);
  if (nt_headers->Signature != IMAGE_NT_SIGNATURE
      || nt_headers->FileHeader.Machine != IMAGE_FILE_MACHINE_AMD64
      || nt_headers->OptionalHeader.Magic != IMAGE_NT_OPTIONAL_HDR64_MAGIC) {
    return std::nullopt;
  }

  const ultrawide::BuildSpec* build = nullptr;
  for (const auto& candidate_build : ultrawide::kSupportedBuilds) {
    if (nt_headers->FileHeader.TimeDateStamp == candidate_build.timestamp
        && nt_headers->OptionalHeader.SizeOfImage == candidate_build.image_size) {
      build = &candidate_build;
      break;
    }
  }
  if (build == nullptr) {
    LogUltrawide(
        reshade::log::level::error,
        std::format(
            "unsupported DetroitBecomeHuman.exe (timestamp 0x{:08X}, image size 0x{:08X}).",
            nt_headers->FileHeader.TimeDateStamp,
            nt_headers->OptionalHeader.SizeOfImage));
    return std::nullopt;
  }

  const auto* section = IMAGE_FIRST_SECTION(nt_headers);
  for (std::uint16_t index = 0; index < nt_headers->FileHeader.NumberOfSections; ++index) {
    if (std::memcmp(section[index].Name, ".text", 5u) != 0) continue;
    return MainModuleText{
        .module_base = module_base,
        .text = std::span<const std::uint8_t>(
            module_base + section[index].VirtualAddress,
            section[index].Misc.VirtualSize),
        .build = build,
    };
  }
  return std::nullopt;
}

std::uint8_t* FindUniquePattern(
    const MainModuleText& module,
    std::span<const ultrawide::PatternByte> pattern,
    const char* label) {
  const auto matches = ultrawide::FindPatternMatches(module.text, pattern);
  if (matches.size() != 1u) {
    LogUltrawide(
        reshade::log::level::error,
        std::format("{} signature matched {} times; aspect fix was not installed.", label, matches.size()));
    return nullptr;
  }
  return const_cast<std::uint8_t*>(module.text.data()) + matches.front();
}

void* AllocateNearPatchData(
    const MainModuleText& module,
    std::uintptr_t aspect_next_instruction,
    std::uintptr_t ui_next_instruction) {
  SYSTEM_INFO system_info = {};
  GetSystemInfo(&system_info);
  const auto allocation_granularity =
      static_cast<std::uintptr_t>(system_info.dwAllocationGranularity);
  const auto page_size = static_cast<std::size_t>(system_info.dwPageSize);
  const auto align_up = [allocation_granularity](std::uintptr_t value) {
    return (value + allocation_granularity - 1u) & ~(allocation_granularity - 1u);
  };

  auto cursor = align_up(
      reinterpret_cast<std::uintptr_t>(module.module_base) + module.build->image_size);
  const auto upper_bound =
      reinterpret_cast<std::uintptr_t>(module.module_base) + 0x70000000u;

  while (cursor < upper_bound) {
    MEMORY_BASIC_INFORMATION memory_info = {};
    if (VirtualQuery(
            reinterpret_cast<const void*>(cursor),
            &memory_info,
            sizeof(memory_info))
        == 0u) {
      break;
    }

    const auto region_base = reinterpret_cast<std::uintptr_t>(memory_info.BaseAddress);
    const auto region_end = region_base + memory_info.RegionSize;
    if (memory_info.State == MEM_FREE) {
      const auto candidate = align_up(region_base);
      if (candidate + page_size <= region_end
          && ultrawide::CalculateRipDisplacement(
                 aspect_next_instruction, candidate)
                 .has_value()
          && ultrawide::CalculateRipDisplacement(
                 ui_next_instruction, candidate + sizeof(LONG))
                 .has_value()) {
        if (auto* allocation = VirtualAlloc(
                reinterpret_cast<void*>(candidate),
                page_size,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE);
            allocation != nullptr) {
          return allocation;
        }
      }
    }

    if (region_end <= cursor) break;
    cursor = region_end;
  }
  return nullptr;
}

// ---- Ultrawide HUD layout fix (Dec 6 2026; see ultrawide.hpp "HUD layout fix") ----
// While the ultrawide patch is installed, one pointer in the game's vtable for its HUD piece class points to
// HudLayoutHook; no game code bytes change. For each piece the game lays out, the hook moves the piece by the
// difference between the game's alignment at the widened half-extent and the 16:9 one, through the piece's own
// offset fields, calls the game, and puts the offsets back. Inactive when the half-extent is 0.5 (16:9 screens,
// Aspect Ratio = Vanilla 16:9). Build 1 (19:30) skipped pieces attached to 3D objects and moved nothing in the TV
// scene; build 2 moves them too and logs the first 16 pieces and a summary.
constexpr std::size_t kHudPieceAttachment = 0xC8u;    // non-null: attached to a 3D object (the game adds the
                                                      // alignment to that object's matrix; same alignment terms)
constexpr std::size_t kHudPieceScaleX = 0xD0u;
constexpr std::size_t kHudPieceScaleY = 0xD4u;
constexpr std::size_t kHudPieceOffsetX = 0xD8u;
constexpr std::size_t kHudPieceOffsetY = 0xDCu;
constexpr std::size_t kHudPieceVisibility = 0xE0u;    // layout only when > 0
constexpr std::size_t kHudPieceFlags = 0xE8u;         // bit 3: the layout is worked out this call
constexpr std::size_t kHudPieceKind = 0xECu;          // layout only when 3
constexpr std::size_t kHudPieceAlignment = 0xEDu;
constexpr std::size_t kHudPieceMovie = 0x1B0u;
constexpr std::size_t kHudPieceName = 0x1D8u;
constexpr std::size_t kHudPieceStageWidth = 0x228u;
constexpr std::size_t kHudPieceStageHeight = 0x22Cu;
constexpr std::size_t kHudContextSizeSelect = 0x1208u;
constexpr std::size_t kHudContextSizeFirst = 0x119Cu;   // width, height
constexpr std::size_t kHudContextSizeSecond = 0x11ACu;  // width, height
constexpr std::size_t kHudMovieFrameRectSlot = 0x98u / sizeof(void*);
// 3x4 matrix at +0x180 (rows of 4 floats); for attached pieces the game adds the layout X / Y to its translation.
constexpr std::size_t kHudPieceMatrix = 0x180u;
constexpr std::size_t kHudPieceMatrixX = 0x18Cu;
constexpr std::size_t kHudPieceMatrixY = 0x19Cu;
constexpr std::size_t kHudPieceMatrixZ = 0x1ACu;
// Log (aim test, Dec 6 20:15; test build only since 1.0.1): up to kHudLayoutLogLimit lines; each distinct piece name once (up to
// kHudLayoutLogNames), attached pieces again whenever their anchor moved by kHudAnchorRelogDistance stage units.
// Full-screen pieces with no offset of their own that the fix did not move are not logged.
constexpr std::uint32_t kHudLayoutLogLimit = 250u;
constexpr std::size_t kHudLayoutLogNames = 64u;
constexpr float kHudAnchorRelogDistance = 40.f;

using HudLayoutFn = void (*)(std::uint8_t* piece, std::uint8_t* context, float delta);
using HudMovieFrameRectFn = float* (*)(void* movie, float* rect);

// Why a piece the game lays out was left alone (first entry: it was moved).
enum class HudLayoutSkip : std::uint8_t {
  kNone,
  kKind,
  kVisibility,
  kAlignment,
  kNoMovie,
  kNoSize,
  kAspect,
  kMath,
  kCount,
};
constexpr std::array<const char*, static_cast<std::size_t>(HudLayoutSkip::kCount)> kHudLayoutSkipNames = {
    "moved", "kind is not 3", "not visible", "alignment above 8", "no Scaleform movie", "no HUD size",
    "HUD aspect differs", "no valid result"};

struct HudLayoutProbe {
  HudLayoutSkip skip = HudLayoutSkip::kNone;
  bool attached = false;
  bool second_size = false;
  std::uint8_t kind = 0u;
  std::uint32_t flags = 0u;
  std::uint32_t hud_width = 0u;
  std::uint32_t hud_height = 0u;
  float visibility = 0.f;
  float half_extent = 0.f;
  float hud_aspect = 0.f;
  float offset_x = 0.f;
  float offset_y = 0.f;
  std::array<float, 4> rect = {};
  ultrawide::HudLayoutInputs inputs = {};
  ultrawide::HudOffsetCorrection correction = {};
};

struct HudLayoutHookState {
  void** slot = nullptr;
  void* original = nullptr;
};

HudLayoutHookState hud_layout_hook;  // guarded by ultrawide_patch_mutex
std::atomic<void*> hud_layout_original = nullptr;
std::atomic_uint64_t hud_layout_calls = 0u;
std::atomic_uint64_t hud_layout_worked_out = 0u;
std::array<std::atomic_uint64_t, static_cast<std::size_t>(HudLayoutSkip::kCount)> hud_layout_results = {};
std::atomic_uint32_t hud_layout_pieces_logged = 0u;  // lines written
std::mutex hud_layout_log_mutex;
struct HudLoggedPiece {
  std::string name;
  float anchor_x = 0.f;
  float anchor_y = 0.f;
};
std::vector<HudLoggedPiece> hud_layout_logged_pieces;  // guarded by hud_layout_log_mutex

// The attached piece's matrix before the game's layout call (diagonal and translation) and the translation after.
struct HudAnchor {
  std::array<float, 3> diagonal = {};
  std::array<float, 3> before = {};
  std::array<float, 2> after = {};
};

template <typename T>
T ReadHudField(const std::uint8_t* base, std::size_t offset) {
  T value;
  std::memcpy(&value, base + offset, sizeof(T));
  return value;
}

template <typename T>
void WriteHudField(std::uint8_t* base, std::size_t offset, T value) {
  std::memcpy(base + offset, &value, sizeof(T));
}

std::string ReadHudPieceName(const std::uint8_t* piece) {
  const auto* name = ReadHudField<const char*>(piece, kHudPieceName);
  if (name == nullptr) return "?";
  std::array<char, 96> buffer = {};
  SIZE_T read = 0;
  if (ReadProcessMemory(GetCurrentProcess(), name, buffer.data(), buffer.size() - 1u, &read) == FALSE
      && read == 0) {
    return "?";
  }
  std::string result;
  for (std::size_t index = 0; index < read && buffer[index] != '\0'; ++index) {
    const char character = buffer[index];
    result.push_back(character >= 0x20 && character < 0x7F ? character : '?');
  }
  return result.empty() ? "?" : result;
}

// What a piece the game lays out while the HUD is widened is, and whether the fix moved it (see kHudLayoutLogLimit).
void LogHudLayoutPiece(const std::uint8_t* piece, const HudLayoutProbe& probe, const HudAnchor& anchor) {
  if (hud_layout_pieces_logged.load(std::memory_order_relaxed) >= kHudLayoutLogLimit) return;
  // Full-screen pieces with no offset of their own that the fix left in place say nothing new.
  if (!probe.attached && probe.skip == HudLayoutSkip::kNone && std::abs(probe.correction.shift_x) < 0.5f
      && std::abs(probe.correction.shift_y) < 0.5f && probe.offset_x == 0.f && probe.offset_y == 0.f) {
    return;
  }
  // Logged again when it moved: attached pieces by their anchor, others by their own offset (x 1000).
  const float key_x = probe.attached ? anchor.before[0] : probe.offset_x * 1000.f;
  const float key_y = probe.attached ? anchor.before[1] : probe.offset_y * 1000.f;
  auto name = ReadHudPieceName(piece);
  std::scoped_lock lock(hud_layout_log_mutex);
  if (hud_layout_pieces_logged.load(std::memory_order_relaxed) >= kHudLayoutLogLimit) return;
  auto entry = std::find_if(hud_layout_logged_pieces.begin(), hud_layout_logged_pieces.end(),
                            [&name](const HudLoggedPiece& logged) { return logged.name == name; });
  if (entry != hud_layout_logged_pieces.end()) {
    if (std::hypot(key_x - entry->anchor_x, key_y - entry->anchor_y) < kHudAnchorRelogDistance) return;
    entry->anchor_x = key_x;
    entry->anchor_y = key_y;
  } else {
    if (hud_layout_logged_pieces.size() >= kHudLayoutLogNames) return;
    hud_layout_logged_pieces.push_back({.name = name, .anchor_x = key_x, .anchor_y = key_y});
  }
  hud_layout_pieces_logged.fetch_add(1u, std::memory_order_relaxed);

  const auto result =
      probe.skip == HudLayoutSkip::kNone
          ? std::format("moved {:.1f}, {:.1f} stage units", probe.correction.shift_x, probe.correction.shift_y)
          : std::format("left alone ({})", kHudLayoutSkipNames[static_cast<std::size_t>(probe.skip)]);
  const auto anchor_text =
      probe.attached
          ? std::format(", matrix diagonal {:.3f} {:.3f} {:.3f}, anchor {:.1f} {:.1f} {:.1f} -> {:.1f} {:.1f}",
                        anchor.diagonal[0], anchor.diagonal[1], anchor.diagonal[2], anchor.before[0],
                        anchor.before[1], anchor.before[2], anchor.after[0], anchor.after[1])
          : std::string();
  LogUltrawide(
      reshade::log::level::info,
      std::format(
          "HUD piece \"{}\": kind {}, flags 0x{:X}, visible {:.2f}, attached {}, alignment {}, scale {:.3f} {:.3f}, "
          "offset {:.4f} {:.4f}, stage {:.0f}x{:.0f}, frame rect {:.1f} {:.1f} {:.1f} {:.1f}, HUD size {}x{} "
          "(pair {}), half-extent {:.4f}{}: {}.",
          name,
          probe.kind,
          probe.flags,
          probe.visibility,
          probe.attached ? "yes" : "no",
          probe.inputs.alignment,
          probe.inputs.scale_x,
          probe.inputs.scale_y,
          probe.offset_x,
          probe.offset_y,
          probe.inputs.stage_width,
          probe.inputs.stage_height,
          probe.rect[0],
          probe.rect[1],
          probe.rect[2],
          probe.rect[3],
          probe.hud_width,
          probe.hud_height,
          probe.second_size ? 2 : 1,
          probe.half_extent,
          anchor_text,
          result));
}

// Returns false when the fix is off (half-extent 0.5) or the game works out no layout in this call. Otherwise fills
// the probe; probe.skip says whether the piece can be moved.
bool ProbeHudLayout(std::uint8_t* piece, std::uint8_t* context, HudLayoutProbe& probe) {
  auto* runtime_data = ultrawide_runtime_data.load(std::memory_order_acquire);
  if (runtime_data == nullptr || piece == nullptr || context == nullptr) return false;
  probe.half_extent = std::bit_cast<float>(
      static_cast<std::uint32_t>(runtime_data->ui_half_extent_bits));
  if (!(probe.half_extent > ultrawide::kNativeUiHalfExtent + 1e-4f)) return false;
  probe.flags = ReadHudField<std::uint32_t>(piece, kHudPieceFlags);
  if ((probe.flags & 0x8u) == 0u) return false;

  probe.attached = ReadHudField<const void*>(piece, kHudPieceAttachment) != nullptr;
  probe.kind = ReadHudField<std::uint8_t>(piece, kHudPieceKind);
  probe.visibility = ReadHudField<float>(piece, kHudPieceVisibility);
  probe.offset_x = ReadHudField<float>(piece, kHudPieceOffsetX);
  probe.offset_y = ReadHudField<float>(piece, kHudPieceOffsetY);
  probe.inputs.scale_x = ReadHudField<float>(piece, kHudPieceScaleX);
  probe.inputs.scale_y = ReadHudField<float>(piece, kHudPieceScaleY);
  probe.inputs.stage_width = ReadHudField<float>(piece, kHudPieceStageWidth);
  probe.inputs.stage_height = ReadHudField<float>(piece, kHudPieceStageHeight);
  probe.inputs.alignment = ReadHudField<std::uint8_t>(piece, kHudPieceAlignment);
  probe.second_size = ReadHudField<std::int32_t>(context, kHudContextSizeSelect) != 0;
  const auto size_offset = probe.second_size ? kHudContextSizeSecond : kHudContextSizeFirst;
  probe.hud_width = ReadHudField<std::uint32_t>(context, size_offset);
  probe.hud_height = ReadHudField<std::uint32_t>(context, size_offset + sizeof(std::uint32_t));

  // The game itself lays out only kind-3 pieces with visibility above 0 (0x140BC1E07-0x140BC1F32).
  if (probe.kind != 3u) {
    probe.skip = HudLayoutSkip::kKind;
    return true;
  }
  if (!(probe.visibility > 0.f)) {
    probe.skip = HudLayoutSkip::kVisibility;
    return true;
  }
  if (probe.inputs.alignment > 8u) {
    probe.skip = HudLayoutSkip::kAlignment;
    return true;
  }
  auto* movie = ReadHudField<void*>(piece, kHudPieceMovie);
  if (movie == nullptr) {
    probe.skip = HudLayoutSkip::kNoMovie;
    return true;
  }
  if (probe.hud_width == 0u || probe.hud_height == 0u) {
    probe.skip = HudLayoutSkip::kNoSize;
    return true;
  }
  probe.hud_aspect = static_cast<float>(probe.hud_width) / static_cast<float>(probe.hud_height);
  // The half-extent was made for the swapchain's aspect; leave the HUD alone while its own size disagrees.
  const float expected_aspect =
      probe.half_extent * ultrawide::kVanillaAspect / ultrawide::kNativeUiHalfExtent;
  if (std::abs(probe.hud_aspect - expected_aspect) > 0.01f * expected_aspect) {
    probe.skip = HudLayoutSkip::kAspect;
    return true;
  }

  // The same frame rect the game reads a moment later (movie vtable +0x98, RectF returned through rdx).
  auto** movie_vtable = *reinterpret_cast<void***>(movie);
  const auto get_frame_rect =
      reinterpret_cast<HudMovieFrameRectFn>(movie_vtable[kHudMovieFrameRectSlot]);
  get_frame_rect(movie, probe.rect.data());
  probe.inputs.rect_left = probe.rect[0];
  probe.inputs.rect_right = probe.rect[2];
  probe.inputs.rect_bottom = probe.rect[3];

  const auto correction = ultrawide::CalculateHudOffsetCorrection(
      probe.inputs, probe.offset_y, probe.half_extent, probe.hud_aspect);
  if (!correction.has_value()) {
    probe.skip = HudLayoutSkip::kMath;
    return true;
  }
  probe.correction = correction.value();
  return true;
}

void HudLayoutHook(std::uint8_t* piece, std::uint8_t* context, float delta) {
  const auto original = reinterpret_cast<HudLayoutFn>(
      hud_layout_original.load(std::memory_order_acquire));
  hud_layout_calls.fetch_add(1u, std::memory_order_relaxed);
  HudLayoutProbe probe;
  const bool worked_out = ProbeHudLayout(piece, context, probe);
  const bool move = worked_out && probe.skip == HudLayoutSkip::kNone;
  const float adjusted_x = probe.offset_x + probe.correction.offset_x_delta;
  const float adjusted_y = probe.offset_y + probe.correction.offset_y_delta;
  if (move) {
    WriteHudField(piece, kHudPieceOffsetX, adjusted_x);
    WriteHudField(piece, kHudPieceOffsetY, adjusted_y);
  }
  HudAnchor anchor;
  if (worked_out && probe.attached) {
    anchor.diagonal = {ReadHudField<float>(piece, kHudPieceMatrix), ReadHudField<float>(piece, kHudPieceMatrix + 0x14u),
                       ReadHudField<float>(piece, kHudPieceMatrix + 0x28u)};
    anchor.before = {ReadHudField<float>(piece, kHudPieceMatrixX), ReadHudField<float>(piece, kHudPieceMatrixY),
                     ReadHudField<float>(piece, kHudPieceMatrixZ)};
  }

  original(piece, context, delta);

  if (!worked_out) return;
  if (probe.attached) {
    anchor.after = {ReadHudField<float>(piece, kHudPieceMatrixX), ReadHudField<float>(piece, kHudPieceMatrixY)};
  }
  if (move) {
    // Put the game's own offsets back, unless a script changed them in the meantime.
    if (std::bit_cast<std::uint32_t>(ReadHudField<float>(piece, kHudPieceOffsetX))
        == std::bit_cast<std::uint32_t>(adjusted_x)) {
      WriteHudField(piece, kHudPieceOffsetX, probe.offset_x);
    }
    if (std::bit_cast<std::uint32_t>(ReadHudField<float>(piece, kHudPieceOffsetY))
        == std::bit_cast<std::uint32_t>(adjusted_y)) {
      WriteHudField(piece, kHudPieceOffsetY, probe.offset_y);
    }
  }
  hud_layout_worked_out.fetch_add(1u, std::memory_order_relaxed);
  hud_layout_results[static_cast<std::size_t>(probe.skip)].fetch_add(1u, std::memory_order_relaxed);
  // The per-piece lines are an aim-test tool (Dec 6 2026): test build only since 1.0.1; the summary is always logged.
  if constexpr (renodx::games::detroitbecomehuman::kTestLogs) LogHudLayoutPiece(piece, probe, anchor);
}

void LogHudLayoutSummary() {
  std::string left_alone;
  for (std::size_t index = 1; index < hud_layout_results.size(); ++index) {
    const auto count = hud_layout_results[index].load(std::memory_order_relaxed);
    if (count == 0u) continue;
    left_alone += std::format("{}{} {}", left_alone.empty() ? "" : ", ", count, kHudLayoutSkipNames[index]);
  }
  LogUltrawide(
      reshade::log::level::info,
      std::format(
          "HUD layout fix summary: {} layout calls, {} worked out while widened, {} moved{}{}.",
          hud_layout_calls.load(std::memory_order_relaxed),
          hud_layout_worked_out.load(std::memory_order_relaxed),
          hud_layout_results[0].load(std::memory_order_relaxed),
          left_alone.empty() ? "" : "; left alone: ",
          left_alone));
}

bool IsInsideText(const MainModuleText& module, const std::uint8_t* address, std::size_t size) {
  const auto* begin = module.text.data();
  const auto* end = begin + module.text.size();
  return address >= begin && address <= end && size <= static_cast<std::size_t>(end - address);
}

bool WriteVtableSlot(void** slot, void* expected, void* replacement) {
  DWORD old_protection = 0;
  if (VirtualProtect(slot, sizeof(void*), PAGE_READWRITE, &old_protection) == FALSE) return false;
  const bool swapped =
      InterlockedCompareExchangePointer(slot, replacement, expected) == expected;
  DWORD restored = 0;
  (void)VirtualProtect(slot, sizeof(void*), old_protection, &restored);
  return swapped;
}

// Caller holds ultrawide_patch_mutex. A failure only leaves the HUD as it was before the fix.
void InstallHudLayoutHook(const MainModuleText& module, std::uint8_t* ui_half_extent_load) {
  if (hud_layout_hook.slot != nullptr) return;
  const auto refuse = [](const std::string& reason) {
    LogUltrawide(reshade::log::level::warning, "HUD layout fix not installed: " + reason);
  };

  auto* function = ui_half_extent_load - ultrawide::kHudLayoutLoadOffset;
  if (!IsInsideText(module, function, ultrawide::kHudLayoutCodeEnd)) {
    refuse("the layout function is outside the game's code.");
    return;
  }
  if (const auto hash = ultrawide::HashHudLayoutCode(function); hash != ultrawide::kHudLayoutCodeHash) {
    refuse(std::format("the layout code differs from the known build (hash 0x{:016X}).", hash));
    return;
  }
  const auto jump_table_rva = ReadHudField<std::int32_t>(
      function, ultrawide::kHudLayoutJumpTableDisplacement);
  for (std::size_t index = 0; index < ultrawide::kHudLayoutCaseOffsets.size(); ++index) {
    const auto* entry = module.module_base + jump_table_rva + index * sizeof(std::uint32_t);
    if (jump_table_rva <= 0
        || static_cast<std::uint32_t>(jump_table_rva) + (index + 1u) * sizeof(std::uint32_t)
               > module.build->image_size
        || module.module_base + ReadHudField<std::uint32_t>(entry, 0u)
               != function + ultrawide::kHudLayoutCaseOffsets[index]) {
      refuse("the alignment cases differ from the known build.");
      return;
    }
  }

  // Find the one vtable slot that holds the function, in the read-only data sections.
  const auto* dos_header = reinterpret_cast<const IMAGE_DOS_HEADER*>(module.module_base);
  const auto* nt_headers = reinterpret_cast<const IMAGE_NT_HEADERS64*>(
      module.module_base + dos_header->e_lfanew);
  const auto* section = IMAGE_FIRST_SECTION(nt_headers);
  void** slot = nullptr;
  std::size_t slot_count = 0;
  for (std::uint16_t index = 0; index < nt_headers->FileHeader.NumberOfSections; ++index) {
    const auto characteristics = section[index].Characteristics;
    if ((characteristics & IMAGE_SCN_MEM_READ) == 0u
        || (characteristics & (IMAGE_SCN_MEM_EXECUTE | IMAGE_SCN_MEM_WRITE)) != 0u) {
      continue;
    }
    auto* begin = module.module_base + section[index].VirtualAddress;
    const auto size = static_cast<std::size_t>(section[index].Misc.VirtualSize);
    for (std::size_t offset = 0; offset + sizeof(void*) <= size; offset += sizeof(void*)) {
      if (ReadHudField<const void*>(begin, offset) != function) continue;
      slot = reinterpret_cast<void**>(begin + offset);
      ++slot_count;
    }
  }
  if (slot_count != 1u) {
    refuse(std::format("the layout function is in {} vtable slots, expected 1.", slot_count));
    return;
  }
  const auto getter_matches = [&module](const void* getter, std::span<const std::uint8_t> bytes) {
    const auto* code = static_cast<const std::uint8_t*>(getter);
    return IsInsideText(module, code, bytes.size())
           && std::memcmp(code, bytes.data(), bytes.size()) == 0;
  };
  void** vtable = slot - ultrawide::kHudLayoutVtableIndex;
  if (!getter_matches(vtable[1], ultrawide::kHudStageWidthGetter)
      || !getter_matches(vtable[2], ultrawide::kHudStageHeightGetter)) {
    refuse("the HUD piece class differs from the known build.");
    return;
  }

  hud_layout_original.store(function, std::memory_order_release);
  if (!WriteVtableSlot(slot, function, reinterpret_cast<void*>(&HudLayoutHook))) {
    refuse("the vtable slot could not be written.");
    return;
  }
  hud_layout_hook = {.slot = slot, .original = function};
  LogUltrawide(
      reshade::log::level::info,
      std::format(
          "HUD layout fix installed (layout function RVA 0x{:X}, vtable slot RVA 0x{:X}).",
          static_cast<std::uintptr_t>(function - module.module_base),
          static_cast<std::uintptr_t>(reinterpret_cast<std::uint8_t*>(slot) - module.module_base)));
}

// Caller holds ultrawide_patch_mutex.
void RestoreHudLayoutHook() {
  if (hud_layout_hook.slot == nullptr) return;
  LogHudLayoutSummary();
  if (!WriteVtableSlot(
          hud_layout_hook.slot, reinterpret_cast<void*>(&HudLayoutHook), hud_layout_hook.original)) {
    // The hook stays in place; it is harmless (the add-on is pinned and it does nothing at half-extent 0.5).
    LogUltrawide(reshade::log::level::error, "HUD layout fix could not be removed from the vtable.");
    return;
  }
  hud_layout_hook = {};
}

#ifdef DETROIT_EFFECTS_ADDON
// ---- Ultrawide reticle fix (Dec 6 2026; Benik3's report, the author: "hud is still offset when aiming") ----
// The clue scan's amber reticle and the lock frames on the clues are drawn by the HUD's Flash movie. The function
// found below (RVA 0xB4CC00 in the Epic build) hands the movie's ActionScript "QDF_update" the lock zone's centre
// (+0x84 / +0x88) and up to 16 clue points (entry +0x8 / +0xC), all in NDC (x right, y up, -1..1). The movie turns
// them into 16:9 stage units (640 + x * 640, 360 - y * 360), but our widened stage is half-extent / 0.5 times larger
// in both directions and starts at the top of the screen, so on ultrawide the points land pulled toward the centre in
// x and squashed toward the top in y (3440x1440: the reticle at y 575 instead of 778 at Vanilla 16:9, where it lines
// up). For that one call the hook hands the movie x * s and 1 - (1 - y) * s (s = half-extent / 0.5) and then puts the
// game's values back. The game's own lock test runs before this call on its own values and is not changed. Inactive
// at half-extent 0.5 (16:9 screens, Aspect Ratio = Vanilla 16:9). Found by its code bytes (exactly one match, call
// targets left open), so it also installs on the Steam build if that function is the same; checked on Epic only.
namespace reticle_fix {
constexpr std::size_t kZoneX = 0x84u;
constexpr std::size_t kZoneY = 0x88u;
constexpr std::size_t kEntries = 0x90u;     // pointer to an array of entry pointers
constexpr std::size_t kEntryCount = 0x98u;  // count * 2 (the low bit is a flag)
constexpr std::uint32_t kMaxEntries = 16u;  // the game hands the movie at most 16
constexpr std::size_t kEntryX = 0x8u;
constexpr std::size_t kEntryY = 0xCu;
// The game sends the values only when both are set (the movie is set up and shown); otherwise it starts the movie.
constexpr std::size_t kMovieReady = 0x240u;
constexpr std::size_t kMovieShown = 0x241u;
constexpr std::uint32_t kLogLimit = 12u;
constexpr std::uint32_t kEntriesLogged = 4u;
// The function's first 470 bytes (to the end of its clue loop); ?? = call targets, which differ between builds.
constexpr std::string_view kPattern =
    "40 53 57 48 83 EC 28 80 B9 A0 00 00 00 00 48 8B F9 74 30 48 83 B9 00 02 00 00 00 75 0C 48 81 C1 "
    "20 01 00 00 E8 ?? ?? ?? ?? 48 8B 87 00 02 00 00 48 85 C0 0F 84 08 02 00 00 48 83 B8 88 00 00 00 "
    "00 EB 08 48 83 B9 08 02 00 00 00 0F 84 F0 01 00 00 0F B6 87 40 02 00 00 84 C0 0F 84 A1 01 00 00 "
    "80 BF 41 02 00 00 00 0F 84 90 01 00 00 F3 0F 10 97 84 00 00 00 48 8B 97 10 02 00 00 48 89 74 24 "
    "48 48 8D B7 20 02 00 00 48 8B CE 4C 89 74 24 50 4C 89 7C 24 20 E8 ?? ?? ?? ?? 48 8B 97 10 02 00 "
    "00 48 8B CE F3 0F 10 97 88 00 00 00 48 83 C2 50 E8 ?? ?? ?? ?? 48 8B 97 10 02 00 00 45 33 F6 45 "
    "8B C6 48 8B CE 44 38 87 8C 00 00 00 41 0F 95 C0 48 81 C2 A0 00 00 00 E8 ?? ?? ?? ?? 8B 8F 98 00 "
    "00 00 B8 10 00 00 00 48 8B 97 10 02 00 00 D1 E9 3B C8 0F 42 C1 48 81 C2 F0 00 00 00 44 8B C0 44 "
    "8B F8 48 8B CE E8 ?? ?? ?? ?? 4D 85 FF 0F 84 C3 00 00 00 48 89 6C 24 40 BD 05 00 00 00 0F 1F 00 "
    "48 8B 87 90 00 00 00 48 8B CE 4A 8B 1C F0 8D 45 FF 48 8D 14 80 48 C1 E2 04 48 03 97 10 02 00 00 "
    "44 8B 03 E8 ?? ?? ?? ?? F3 0F 10 53 08 48 8B CE 8B C5 48 8D 14 80 48 C1 E2 04 48 03 97 10 02 00 "
    "00 E8 ?? ?? ?? ?? F3 0F 10 53 0C 8D 45 01 48 8B CE 48 8D 14 80 48 C1 E2 04 48 03 97 10 02 00 00 "
    "E8 ?? ?? ?? ?? F3 0F 10 53 10 8D 45 02 48 8B CE 48 8D 14 80 48 C1 E2 04 48 03 97 10 02 00 00 E8 "
    "?? ?? ?? ?? 44 8B 43 04 8D 45 03 48 8B CE 48 8D 14 80 48 C1 E2 04 48 03 97 10 02 00 00 E8 ?? ?? "
    "?? ?? 83 C5 05 49 FF C6 4D 3B F7 0F 8C 4F FF FF FF 48 8B 6C 24 40";
constexpr std::size_t kPatternSize = 470u;

// The game passes only the HUD object (rcx); the other registers and the return value are passed through untouched.
using UpdateFn = std::uintptr_t (*)(std::uint8_t* hud, void* arg2, void* arg3, void* arg4);
UpdateFn original_update = nullptr;
std::atomic_uint32_t lines_logged = 0u;
std::atomic_uint32_t logged_scale_bits = 0u;  // the scale of the last "lock zone" line
std::atomic_bool logged_entries = false;

std::vector<ultrawide::PatternByte> ParsePattern(std::string_view text) {
  const auto nibble = [](char c) -> int {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
  };
  std::vector<ultrawide::PatternByte> bytes;
  for (std::size_t index = 0; index + 1u < text.size();) {
    if (text[index] == ' ') {
      ++index;
      continue;
    }
    if (text[index] == '?' && text[index + 1u] == '?') {
      bytes.push_back({.value = 0u, .wildcard = true});
    } else {
      const int high = nibble(text[index]);
      const int low = nibble(text[index + 1u]);
      if (high < 0 || low < 0) return {};
      bytes.push_back({.value = static_cast<std::uint8_t>(high * 16 + low)});
    }
    index += 2u;
  }
  return bytes;
}

// half-extent / 0.5 while the ultrawide HUD widening is on, otherwise 1.
float Scale() {
  auto* runtime_data = ultrawide_runtime_data.load(std::memory_order_acquire);
  if (runtime_data == nullptr) return 1.f;
  const float half_extent =
      std::bit_cast<float>(static_cast<std::uint32_t>(runtime_data->ui_half_extent_bits));
  if (!(half_extent > ultrawide::kNativeUiHalfExtent + 1e-4f) || !(half_extent < 4.f)) return 1.f;
  return half_extent / ultrawide::kNativeUiHalfExtent;
}

void Log(reshade::log::level level, const std::string& text) {
  reshade::log::message(level, ("Detroit reticle fix: " + text).c_str());
}

struct SavedValue {
  float* field = nullptr;
  std::uint32_t original_bits = 0u;
  std::uint32_t written_bits = 0u;
};

std::uintptr_t UpdateHook(std::uint8_t* hud, void* arg2, void* arg3, void* arg4) {
  const float scale = Scale();
  if (hud == nullptr || !(scale > 1.0001f) || hud[kMovieReady] == 0u || hud[kMovieShown] == 0u) {
    return original_update(hud, arg2, arg3, arg4);
  }

  std::array<SavedValue, 2u * (kMaxEntries + 1u)> saved = {};
  std::size_t saved_count = 0u;
  const auto change = [&saved, &saved_count](float* field, float value) {
    saved[saved_count++] = {
        .field = field,
        .original_bits = std::bit_cast<std::uint32_t>(*field),
        .written_bits = std::bit_cast<std::uint32_t>(value),
    };
    *field = value;
  };
  // Returns false when the point is not a finite pair (then it is left alone).
  const auto scale_point = [&change, scale](std::uint8_t* base, std::size_t x_offset, std::size_t y_offset) {
    auto* x = reinterpret_cast<float*>(base + x_offset);
    auto* y = reinterpret_cast<float*>(base + y_offset);
    const float old_x = *x;
    const float old_y = *y;
    if (!std::isfinite(old_x) || !std::isfinite(old_y)) return false;
    change(x, old_x * scale);
    change(y, 1.f - (1.f - old_y) * scale);
    return true;
  };

  const float zone_x = *reinterpret_cast<const float*>(hud + kZoneX);
  const float zone_y = *reinterpret_cast<const float*>(hud + kZoneY);
  (void)scale_point(hud, kZoneX, kZoneY);

  struct LoggedEntry {
    std::int32_t id = 0;
    std::int32_t state = 0;
    float x = 0.f;
    float y = 0.f;
  };
  std::array<LoggedEntry, kEntriesLogged> logged = {};
  std::uint32_t logged_count = 0u;
  auto* const* entries = *reinterpret_cast<std::uint8_t* const* const*>(hud + kEntries);
  const std::uint32_t count =
      std::min(*reinterpret_cast<const std::uint32_t*>(hud + kEntryCount) >> 1u, kMaxEntries);
  if (entries != nullptr) {
    for (std::uint32_t index = 0; index < count; ++index) {
      auto* entry = entries[index];
      if (entry == nullptr || std::find(entries, entries + index, entry) != entries + index) continue;
      const LoggedEntry before = {
          .id = *reinterpret_cast<const std::int32_t*>(entry),
          .state = *reinterpret_cast<const std::int32_t*>(entry + 4u),
          .x = *reinterpret_cast<const float*>(entry + kEntryX),
          .y = *reinterpret_cast<const float*>(entry + kEntryY),
      };
      if (scale_point(entry, kEntryX, kEntryY) && logged_count < kEntriesLogged) logged[logged_count++] = before;
    }
  }

  // Log: the lock zone each time the scale changes, and the first clue points once.
  const auto scale_bits = std::bit_cast<std::uint32_t>(scale);
  if (logged_scale_bits.load(std::memory_order_relaxed) != scale_bits
      && lines_logged.load(std::memory_order_relaxed) < kLogLimit) {
    logged_scale_bits.store(scale_bits, std::memory_order_relaxed);
    lines_logged.fetch_add(1u, std::memory_order_relaxed);
    Log(reshade::log::level::info,
        std::format("active, scale {:.4f}: the movie gets the lock zone centre ({:.4f}, {:.4f}) as ({:.4f}, {:.4f}) "
                    "(on a 1440-high screen the reticle should sit at y {:.0f}); {} clue points this frame.",
                    scale, zone_x, zone_y, zone_x * scale, 1.f - (1.f - zone_y) * scale,
                    (0.5f - zone_y * 0.5f) * 1440.f, count));
  }
  if (logged_count > 0u && !logged_entries.exchange(true, std::memory_order_relaxed)) {
    std::string text = std::format("first clue points (scale {:.4f}):", scale);
    for (std::uint32_t index = 0; index < logged_count; ++index) {
      const auto& entry = logged[index];
      text += std::format(" [id {} state {}: ({:.4f}, {:.4f}) as ({:.4f}, {:.4f})]", entry.id, entry.state,
                          entry.x, entry.y, entry.x * scale, 1.f - (1.f - entry.y) * scale);
    }
    Log(reshade::log::level::info, text);
  }

  const auto result = original_update(hud, arg2, arg3, arg4);
  // Put the game's values back, unless something wrote a new one meanwhile.
  for (std::size_t index = saved_count; index-- > 0u;) {
    if (std::bit_cast<std::uint32_t>(*saved[index].field) == saved[index].written_bits) {
      *saved[index].field = std::bit_cast<float>(saved[index].original_bits);
    }
  }
  return result;
}

// Once, at start, before the game draws. A refusal leaves the HUD as it was.
void Install() {
  if (original_update != nullptr) return;
  const auto refuse = [](const std::string& reason) { Log(reshade::log::level::warning, "not installed: " + reason); };
  auto* base = reinterpret_cast<std::uint8_t*>(GetModuleHandleW(nullptr));
  if (base == nullptr) return;
  const auto* dos_header = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
  if (dos_header->e_magic != IMAGE_DOS_SIGNATURE) return;
  const auto* nt_headers = reinterpret_cast<const IMAGE_NT_HEADERS64*>(base + dos_header->e_lfanew);
  if (nt_headers->Signature != IMAGE_NT_SIGNATURE
      || nt_headers->OptionalHeader.Magic != IMAGE_NT_OPTIONAL_HDR64_MAGIC) {
    return;
  }
  std::span<const std::uint8_t> text;
  const auto* section = IMAGE_FIRST_SECTION(nt_headers);
  for (std::uint16_t index = 0; index < nt_headers->FileHeader.NumberOfSections; ++index) {
    if (std::memcmp(section[index].Name, ".text", 5u) != 0) continue;
    text = std::span<const std::uint8_t>(base + section[index].VirtualAddress, section[index].Misc.VirtualSize);
    break;
  }
  if (text.empty()) {
    refuse("the game's code section was not found.");
    return;
  }
  const auto pattern = ParsePattern(kPattern);
  if (pattern.size() != kPatternSize) {
    refuse("the code signature is malformed.");
    return;
  }
  const auto matches = ultrawide::FindPatternMatches(text, pattern);
  if (matches.size() != 1u) {
    refuse(std::format("the HUD movie call matched {} times in the game's code, expected 1.", matches.size()));
    return;
  }
  auto* function = const_cast<std::uint8_t*>(text.data()) + matches.front();
  original_update = reinterpret_cast<UpdateFn>(function);
  if (DetourTransactionBegin() != NO_ERROR) {
    original_update = nullptr;
    refuse("the hook could not be placed.");
    return;
  }
  const bool ok =
      DetourUpdateThread(GetCurrentThread()) == NO_ERROR
      && DetourAttach(reinterpret_cast<PVOID*>(&original_update), reinterpret_cast<PVOID>(&UpdateHook)) == NO_ERROR;
  if (!ok || DetourTransactionCommit() != NO_ERROR) {
    if (!ok) (void)DetourTransactionAbort();
    original_update = nullptr;
    refuse("the hook could not be placed.");
    return;
  }
  Log(reshade::log::level::info,
      std::format("installed (HUD movie call at RVA 0x{:X}; acts only while the ultrawide HUD is widened).",
                  static_cast<std::uintptr_t>(function - base)));
}
}  // namespace reticle_fix
#endif

#if defined(DETROIT_EFFECTS_ADDON) && defined(DETROIT_TEST_TOOLS)
// ---- Aim test 3 (Dec 6 2026; TEST BUILD ONLY since 1.0.1; the author: "the lower the resolution scale, the less the
// HUD matches where you need to aim") ----
// Test 2 showed the aim is always the plain screen centre, and that the lock frame and clue markers are not HUD layout
// pieces. The game places them from "Get screen position" (script command VceGetScreenPosition, and HUD code): the
// function at RVA 0x85C390 takes a world point through the camera's view (camera object +0x80) and the projection rows
// at camera +0x300..+0x33C, divides by w and returns NDC x, y, z and an on-screen flag. The camera comes from RVA
// 0x9CB690, which it calls; a second hook notes that result on the same thread only. Per caller, this logs the NDC the
// game got, the projection it used, and the same world point projected with the render camera of the last upscaled
// frame (dlss/aim_probe.hpp). If the two NDCs differ, the HUD uses a camera the picture was not drawn with. Logs only;
// changes nothing. Epic build only (hash of both functions).
namespace screen_probe {
constexpr std::uint32_t kEpicTimestamp = 0x64DD157Eu;
constexpr std::uint32_t kEpicImageSize = 0x0388F000u;
constexpr std::size_t kProjectRva = 0x85C390u;
constexpr std::size_t kProjectSize = 0x2E7u;  // through its last ret (RVA 0x85C676)
constexpr std::uint64_t kProjectHash = 0x378D28C485E09CA8ull;
constexpr std::size_t kCameraRva = 0x9CB690u;
constexpr std::size_t kCameraSize = 0x5Fu;  // through its last ret (RVA 0x9CB6EE)
constexpr std::uint64_t kCameraHash = 0x3F82EDD42D1FDF4Dull;
// Four rows of four floats: clip = (view.x, view.y, view.z, 1) times these rows (row vector on the left).
constexpr std::size_t kCameraProjection = 0x300u;
// Log: each caller's first call, then again when its projection moved by kProjectionChange in any element or
// kCallerRelogMs passed, up to kLogLimit lines and kMaxCallers callers.
constexpr std::uint32_t kLogLimit = 200u;
constexpr std::size_t kMaxCallers = 24u;
constexpr std::uint64_t kCallerRelogMs = 3000u;
constexpr float kProjectionChange = 0.01f;

using ProjectFn = bool (*)(void* object, std::int32_t index, const float* world, float* out, std::uint8_t* on_screen);
using CameraFn = std::uint8_t* (*)(void* object);
ProjectFn original_project = nullptr;
CameraFn original_camera = nullptr;
std::uintptr_t module_base = 0u;
thread_local bool t_inside = false;
thread_local std::uint8_t* t_camera = nullptr;

struct CallerState {
  std::uintptr_t rva = 0u;
  std::uint64_t calls = 0u;
  std::uint64_t last_log_ms = 0u;
  std::array<float, 16> last_projection = {};
};
std::mutex mutex;
std::vector<CallerState> callers;  // guarded by mutex
std::uint32_t lines_logged = 0u;   // guarded by mutex
std::atomic_bool log_full = false;  // kLogLimit reached: later calls skip the lock

std::uint64_t Hash(const std::uint8_t* bytes, std::size_t size) {
  std::uint64_t hash = 0xCBF29CE484222325ull;
  for (std::size_t index = 0; index < size; ++index) {
    hash ^= bytes[index];
    hash *= 0x100000001B3ull;
  }
  return hash;
}

// Column-major matrix for column vectors: element (row, column) = m[column * 4 + row].
std::array<float, 4> Transform(const std::array<float, 16>& m, const std::array<float, 4>& v) {
  std::array<float, 4> result = {};
  for (std::size_t row = 0; row < 4u; ++row) {
    result[row] = m[row] * v[0] + m[4u + row] * v[1] + m[8u + row] * v[2] + m[12u + row] * v[3];
  }
  return result;
}

std::string Floats(const float* values, std::size_t count) {
  std::string text;
  for (std::size_t index = 0; index < count; ++index) {
    text += std::format("{}{:.4f}", index == 0u ? "" : " ", values[index]);
  }
  return text;
}

void Note(std::uintptr_t return_address, const float* world, const float* out, const std::uint8_t* on_screen,
          bool result, const std::uint8_t* camera) {
  if (!result || world == nullptr || out == nullptr || camera == nullptr) return;
  if (log_full.load(std::memory_order_relaxed)) return;
  std::array<float, 16> projection = {};
  std::memcpy(projection.data(), camera + kCameraProjection, sizeof(projection));
  const std::uintptr_t rva = return_address - module_base;
  const std::uint64_t now = GetTickCount64();

  std::scoped_lock lock(mutex);
  if (lines_logged >= kLogLimit) {
    log_full.store(true, std::memory_order_relaxed);
    return;
  }
  auto caller = std::find_if(callers.begin(), callers.end(),
                             [rva](const CallerState& state) { return state.rva == rva; });
  const char* why = "first call";
  if (caller == callers.end()) {
    if (callers.size() >= kMaxCallers) return;
    callers.push_back({.rva = rva});
    caller = callers.end() - 1;
  } else {
    float largest = 0.f;
    for (std::size_t index = 0; index < projection.size(); ++index) {
      largest = (std::max)(largest, std::abs(projection[index] - caller->last_projection[index]));
    }
    ++caller->calls;
    if (largest >= kProjectionChange) {
      why = "projection changed";
    } else if (now - caller->last_log_ms >= kCallerRelogMs) {
      why = "periodic";
    } else {
      return;
    }
  }
  if (caller->calls == 0u) caller->calls = 1u;
  caller->last_log_ms = now;
  caller->last_projection = projection;
  ++lines_logged;

  std::string render_text = "render camera: none yet";
  const auto render = renodx::games::detroitbecomehuman::dlss::aim_probe::Copy();
  if (render.valid) {
    const auto view_point = Transform(render.view, {world[0], world[1], world[2], 1.f});
    const auto clip = Transform(render.projection, view_point);
    const std::string ndc_text =
        std::abs(clip[3]) > 1e-6f
            ? std::format("{:.4f} {:.4f} {:.4f}", clip[0] / clip[3], clip[1] / clip[3], clip[2] / clip[3])
            : std::string("w 0");
    render_text = std::format(
        "render camera (frame {}, {}x{}, jitter {:.3f} {:.3f}): same point NDC {}, view {}, projection columns {}",
        render.count, render.render_width, render.render_height, render.jitter_x, render.jitter_y, ndc_text,
        Floats(view_point.data(), 3u), Floats(render.projection.data(), 16u));
  }
  reshade::log::message(
      reshade::log::level::info,
      std::format(
          "Detroit aim probe: screen position for caller RVA 0x{:X} ({}, call {}): world {} -> NDC {} (on screen {}); "
          "game camera projection rows {}; {}.",
          rva, why, caller->calls, Floats(world, 3u), Floats(out, 3u),
          on_screen != nullptr ? (*on_screen != 0u ? "yes" : "no") : "not asked", Floats(projection.data(), 16u),
          render_text)
          .c_str());
}

// ---- Aim test 4 (Dec 6 2026; TEST ONLY, remove before release; the author: "add the test 4 build for the hud") ----
// Test 3 showed the game's NDC is right and the offset comes from how the HUD maps NDC onto our widened stage. Every
// successful call is kept in a ring (caller, world point, NDC, on-screen flag, time). When ReShade saves a screenshot
// (Print Screen), the points of the last kShotWindowMs are logged once per caller and world point, with the pixel
// each would land on if drawn straight from NDC (x right, y up). Matching the markers in the PNG to those lines gives
// the HUD's real mapping in x and y.
constexpr std::size_t kShotRing = 2048u;
constexpr std::uint64_t kShotWindowMs = 250u;
constexpr std::size_t kShotLines = 150u;
constexpr std::uint32_t kShotLimit = 5u;

struct Shot {
  std::uintptr_t rva = 0u;
  std::uint64_t tick_ms = 0u;
  std::array<float, 3> world = {};
  std::array<float, 3> ndc = {};
  std::int32_t on_screen = -1;  // -1 = not asked
};
std::mutex shot_mutex;
std::array<Shot, kShotRing> shots = {};  // guarded by shot_mutex
std::size_t shot_next = 0u;              // guarded by shot_mutex
std::size_t shot_count = 0u;             // guarded by shot_mutex
std::atomic<std::uint32_t> screenshots_logged{0u};

void Remember(std::uintptr_t return_address, const float* world, const float* out, const std::uint8_t* on_screen,
              bool result) {
  if (!result || world == nullptr || out == nullptr) return;
  if (screenshots_logged.load(std::memory_order_relaxed) >= kShotLimit) return;
  Shot shot;
  shot.rva = return_address - module_base;
  shot.tick_ms = GetTickCount64();
  shot.world = {world[0], world[1], world[2]};
  shot.ndc = {out[0], out[1], out[2]};
  shot.on_screen = on_screen != nullptr ? (*on_screen != 0u ? 1 : 0) : -1;
  std::scoped_lock lock(shot_mutex);
  shots[shot_next] = shot;
  shot_next = (shot_next + 1u) % kShotRing;
  shot_count = (std::min)(shot_count + 1u, kShotRing);
}

// ReShade saved a screenshot (its present thread).
void OnScreenshot(reshade::api::effect_runtime* runtime, const char* path) {
  const std::uint32_t number = screenshots_logged.fetch_add(1u, std::memory_order_relaxed) + 1u;
  if (number > kShotLimit) return;
  std::uint32_t width = 0u;
  std::uint32_t height = 0u;
  if (runtime != nullptr) runtime->get_screenshot_width_and_height(&width, &height);
  std::vector<Shot> window;
  {
    std::scoped_lock lock(shot_mutex);
    const std::uint64_t now = GetTickCount64();
    window.reserve(shot_count);
    for (std::size_t age = 0u; age < shot_count; ++age) {  // newest first
      const Shot& shot = shots[(shot_next + kShotRing - 1u - age) % kShotRing];
      if (shot.tick_ms + kShotWindowMs < now) break;
      window.push_back(shot);
    }
  }
  std::vector<Shot> points;  // the newest call per caller and world point
  for (const Shot& shot : window) {
    const bool seen = std::any_of(points.begin(), points.end(), [&shot](const Shot& kept) {
      return kept.rva == shot.rva && kept.world == shot.world;
    });
    if (!seen) points.push_back(shot);
  }
  std::sort(points.begin(), points.end(), [](const Shot& a, const Shot& b) {
    if (a.rva != b.rva) return a.rva < b.rva;
    if (a.ndc[1] != b.ndc[1]) return a.ndc[1] > b.ndc[1];
    return a.ndc[0] < b.ndc[0];
  });
  std::string callers_text;
  for (const Shot& point : points) {
    const std::string name = std::format("0x{:X}", point.rva);
    if (callers_text.find(name) == std::string::npos) callers_text += (callers_text.empty() ? "" : " ") + name;
  }
  reshade::log::message(
      reshade::log::level::info,
      std::format("Detroit aim test 4: screenshot {} ({}), {}x{}: {} points projected in the last {} ms ({} calls), "
                  "callers {}.",
                  number, path != nullptr ? path : "no path", width, height, points.size(), kShotWindowMs,
                  window.size(), callers_text.empty() ? "none" : callers_text)
          .c_str());
  const std::size_t shown = (std::min)(points.size(), kShotLines);
  for (std::size_t index = 0u; index < shown; ++index) {
    const Shot& point = points[index];
    const float pixel_x = (point.ndc[0] * 0.5f + 0.5f) * static_cast<float>(width);
    const float pixel_y = (0.5f - point.ndc[1] * 0.5f) * static_cast<float>(height);
    reshade::log::message(
        reshade::log::level::info,
        std::format("Detroit aim test 4: screenshot {} point {}: caller RVA 0x{:X}, world {} -> NDC {} (on screen {}), "
                    "{} ms before; straight from NDC at pixel ({:.0f}, {:.0f}).",
                    number, index + 1u, point.rva, Floats(point.world.data(), 3u), Floats(point.ndc.data(), 3u),
                    point.on_screen < 0 ? "not asked" : (point.on_screen != 0 ? "yes" : "no"),
                    GetTickCount64() - point.tick_ms, pixel_x, pixel_y)
            .c_str());
  }
  if (points.size() > shown) {
    reshade::log::message(reshade::log::level::info,
                          std::format("Detroit aim test 4: screenshot {}: {} more points not logged.", number,
                                      points.size() - shown)
                              .c_str());
  }
}

std::uint8_t* CameraHook(void* object) {
  auto* camera = original_camera(object);
  if (t_inside) t_camera = camera;
  return camera;
}

bool ProjectHook(void* object, std::int32_t index, const float* world, float* out, std::uint8_t* on_screen) {
  const auto return_address = reinterpret_cast<std::uintptr_t>(__builtin_return_address(0));
  t_inside = true;
  t_camera = nullptr;
  const bool result = original_project(object, index, world, out, on_screen);
  t_inside = false;
  Remember(return_address, world, out, on_screen, result);  // test 4
  Note(return_address, world, out, on_screen, result, t_camera);
  return result;
}

// Once, at start, before the game draws. A refusal leaves the game as it is.
void Install() {
  if (original_project != nullptr) return;
  const auto refuse = [](const char* reason) {
    reshade::log::message(reshade::log::level::warning,
                          (std::string("Detroit aim probe: not installed: ") + reason).c_str());
  };
  auto* base = reinterpret_cast<std::uint8_t*>(GetModuleHandleW(nullptr));
  if (base == nullptr) return;
  const auto* dos_header = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
  if (dos_header->e_magic != IMAGE_DOS_SIGNATURE) return;
  const auto* nt_headers = reinterpret_cast<const IMAGE_NT_HEADERS64*>(base + dos_header->e_lfanew);
  if (nt_headers->Signature != IMAGE_NT_SIGNATURE || nt_headers->FileHeader.TimeDateStamp != kEpicTimestamp
      || nt_headers->OptionalHeader.SizeOfImage != kEpicImageSize) {
    refuse("only the Epic build of the game is known.");
    return;
  }
  if (Hash(base + kProjectRva, kProjectSize) != kProjectHash || Hash(base + kCameraRva, kCameraSize) != kCameraHash) {
    refuse("the game's screen position code differs from the known build.");
    return;
  }
  module_base = reinterpret_cast<std::uintptr_t>(base);
  original_project = reinterpret_cast<ProjectFn>(base + kProjectRva);
  original_camera = reinterpret_cast<CameraFn>(base + kCameraRva);
  if (DetourTransactionBegin() != NO_ERROR) {
    original_project = nullptr;
    original_camera = nullptr;
    refuse("the hook could not be placed.");
    return;
  }
  const bool ok =
      DetourUpdateThread(GetCurrentThread()) == NO_ERROR
      && DetourAttach(reinterpret_cast<PVOID*>(&original_camera), reinterpret_cast<PVOID>(&CameraHook)) == NO_ERROR
      && DetourAttach(reinterpret_cast<PVOID*>(&original_project), reinterpret_cast<PVOID>(&ProjectHook)) == NO_ERROR;
  if (!ok || DetourTransactionCommit() != NO_ERROR) {
    if (!ok) (void)DetourTransactionAbort();
    original_project = nullptr;
    original_camera = nullptr;
    refuse("the hook could not be placed.");
    return;
  }
  renodx::games::detroitbecomehuman::dlss::aim_probe::g_wanted.store(true, std::memory_order_relaxed);
  reshade::register_event<reshade::addon_event::reshade_screenshot>(OnScreenshot);  // test 4
  reshade::log::message(reshade::log::level::info,
                        "Detroit aim probe: installed (screen position function RVA 0x85C390, camera RVA 0x9CB690); "
                        "test 4: a ReShade screenshot logs the points of the last 250 ms.");
}
}  // namespace screen_probe
#endif

bool InstallUltrawidePatch() {
  std::scoped_lock lock(ultrawide_patch_mutex);
  if (ultrawide_installed.load(std::memory_order_acquire)) return true;
  if (ultrawide_patch.active_patches[ultrawide::kAspectPatchIndex]
      || ultrawide_patch.active_patches[ultrawide::kUiPatchIndex]) {
    LogUltrawide(
        reshade::log::level::error,
        "a previous partial patch is still active; refusing another installation attempt.");
    return false;
  }

  const auto module = GetSupportedMainModuleText();
  if (!module.has_value()) {
    LogUltrawide(reshade::log::level::error, "supported main-module layout was not found.");
    return false;
  }

  const auto& aspect_spec = *module->build->aspect;
  const auto& ui_spec = *module->build->ui;
  auto* aspect_pattern = FindUniquePattern(
      module.value(), aspect_spec.pattern, "aspect getter");
  auto* ui_pattern = FindUniquePattern(
      module.value(), ui_spec.pattern, "UI half-extent");
  if (aspect_pattern == nullptr || ui_pattern == nullptr) return false;

  auto* aspect_getter =
      aspect_pattern + aspect_spec.instruction_offset;
  auto* ui_half_extent_load =
      ui_pattern + ui_spec.instruction_offset;
  if (std::memcmp(
          aspect_getter,
          aspect_spec.instruction.data(),
          aspect_spec.instruction.size())
          != 0
      || std::memcmp(
             ui_half_extent_load,
             ui_spec.instruction.data(),
             ui_spec.instruction.size())
             != 0) {
    LogUltrawide(reshade::log::level::error, "instruction validation failed.");
    return false;
  }

  UltrawidePatchState candidate;
  candidate.displacement_addresses[ultrawide::kAspectPatchIndex] =
      aspect_getter + aspect_spec.displacement_offset;
  candidate.displacement_addresses[ultrawide::kUiPatchIndex] =
      ui_half_extent_load + ui_spec.displacement_offset;
  std::memcpy(
      &candidate.original_displacements[ultrawide::kAspectPatchIndex],
      candidate.displacement_addresses[ultrawide::kAspectPatchIndex],
      sizeof(std::int32_t));
  std::memcpy(
      &candidate.original_displacements[ultrawide::kUiPatchIndex],
      candidate.displacement_addresses[ultrawide::kUiPatchIndex],
      sizeof(std::int32_t));
  const auto aspect_original_target = reinterpret_cast<std::uintptr_t>(
                                          aspect_getter
                                          + aspect_spec.instruction.size())
                                      + candidate.original_displacements[ultrawide::kAspectPatchIndex];
  const auto ui_original_target = reinterpret_cast<std::uintptr_t>(
                                      ui_half_extent_load
                                      + ui_spec.instruction.size())
                                  + candidate.original_displacements[ultrawide::kUiPatchIndex];
  if (aspect_original_target
          != reinterpret_cast<std::uintptr_t>(module->module_base)
                 + aspect_spec.expected_original_target_rva
      || ui_original_target
             != reinterpret_cast<std::uintptr_t>(module->module_base)
                    + ui_spec.expected_original_target_rva) {
    LogUltrawide(
        reshade::log::level::error,
        std::format("original RIP targets do not match {}; aspect fix was refused.", module->build->name));
    return false;
  }

  auto* runtime_data = static_cast<UltrawideRuntimeData*>(AllocateNearPatchData(
      module.value(),
      reinterpret_cast<std::uintptr_t>(
          aspect_getter + aspect_spec.instruction.size()),
      reinterpret_cast<std::uintptr_t>(
          ui_half_extent_load + ui_spec.instruction.size())));
  if (runtime_data == nullptr) {
    LogUltrawide(reshade::log::level::error, "could not allocate RIP-relative runtime data.");
    return false;
  }

  candidate.runtime_data = runtime_data;
  ultrawide_runtime_data.store(runtime_data, std::memory_order_release);
  RefreshUltrawideValues();

  const auto aspect_displacement = ultrawide::CalculateRipDisplacement(
      reinterpret_cast<std::uintptr_t>(
          aspect_getter + aspect_spec.instruction.size()),
      reinterpret_cast<std::uintptr_t>(&runtime_data->aspect_ratio_bits));
  const auto ui_displacement = ultrawide::CalculateRipDisplacement(
      reinterpret_cast<std::uintptr_t>(
          ui_half_extent_load + ui_spec.instruction.size()),
      reinterpret_cast<std::uintptr_t>(&runtime_data->ui_half_extent_bits));
  if (!aspect_displacement.has_value() || !ui_displacement.has_value()) {
    ultrawide_runtime_data.store(nullptr, std::memory_order_release);
    LogUltrawide(reshade::log::level::error, "allocated data is outside RIP-relative range.");
    return false;
  }

  candidate.redirected_displacements[ultrawide::kAspectPatchIndex] =
      aspect_displacement.value();
  candidate.redirected_displacements[ultrawide::kUiPatchIndex] =
      ui_displacement.value();

  const auto apply = [&candidate](std::size_t index) {
    return AtomicWriteRipDisplacement(
        candidate.displacement_addresses[index],
        candidate.original_displacements[index],
        candidate.redirected_displacements[index],
        candidate.original_protections[index]);
  };
  const auto restore = [&candidate](std::size_t index) {
    return AtomicWriteRipDisplacement(
        candidate.displacement_addresses[index],
        candidate.redirected_displacements[index],
        candidate.original_displacements[index],
        candidate.original_protections[index]);
  };

  if (!ultrawide::ApplyPatchTransaction(apply, restore, candidate.active_patches)) {
    const bool rollback_complete =
        !candidate.active_patches[ultrawide::kAspectPatchIndex]
        && !candidate.active_patches[ultrawide::kUiPatchIndex];
    if (rollback_complete) {
      ultrawide_runtime_data.store(nullptr, std::memory_order_release);
    } else {
      ForceUltrawideRuntimeVanilla();
      ultrawide_patch = candidate;
      LogUltrawide(
          reshade::log::level::error,
          "installation rollback was incomplete; remaining redirect points to safe vanilla values.");
    }
    return false;
  }

  ultrawide_patch = candidate;
  ultrawide_force_vanilla.store(false, std::memory_order_release);
  RefreshUltrawideValues();
  ultrawide_installed.store(true, std::memory_order_release);
  const auto width = output_width.load(std::memory_order_relaxed);
  const auto height = output_height.load(std::memory_order_relaxed);
  const auto values = ultrawide::CalculateActiveValues(
      width,
      height,
      aspect_ratio_enabled.load(std::memory_order_relaxed));
  LogUltrawide(
      reshade::log::level::info,
      std::format(
          "automatic override installed for {}: swapchain {}x{}, scene aspect {:.6f}, Scaleform half-extent {:.6f}, mode {}.",
          module->build->name,
          width,
          height,
          values.aspect_ratio,
          values.ui_half_extent,
          aspect_ratio_enabled.load(std::memory_order_relaxed) ? "Auto" : "Vanilla 16:9"));
  InstallHudLayoutHook(module.value(), ui_half_extent_load);
  return true;
}

void RestoreUltrawidePatch() {
  std::scoped_lock lock(ultrawide_patch_mutex);
  RestoreHudLayoutHook();
  if (!ultrawide_patch.active_patches[ultrawide::kAspectPatchIndex]
      && !ultrawide_patch.active_patches[ultrawide::kUiPatchIndex]) {
    return;
  }

  ForceUltrawideRuntimeVanilla();

  const auto restore = [](std::size_t index) {
    return AtomicWriteRipDisplacement(
        ultrawide_patch.displacement_addresses[index],
        ultrawide_patch.redirected_displacements[index],
        ultrawide_patch.original_displacements[index],
        ultrawide_patch.original_protections[index]);
  };
  const bool restored = ultrawide::RestorePatchTransaction(
      restore, ultrawide_patch.active_patches);
  ultrawide_installed.store(false, std::memory_order_release);
  if (!restored) {
    LogUltrawide(
        reshade::log::level::error,
        "one or more original displacements could not be restored; safe vanilla data remains allocated.");
    return;
  }

  ultrawide_runtime_data.store(nullptr, std::memory_order_release);
  ultrawide_force_vanilla.store(false, std::memory_order_release);
  ultrawide_patch = {};
  LogUltrawide(
      reshade::log::level::info,
      "original scene aspect and Scaleform projection instructions restored.");
}

ShaderInjectData shader_injection;
std::atomic_bool ui_path_seen = false;
std::atomic_uint64_t last_dlaa_sharpening_log_key =
    std::numeric_limits<std::uint64_t>::max();
std::atomic_uint64_t last_dof_log_key =
    std::numeric_limits<std::uint64_t>::max();

constexpr std::uint32_t RUNTIME_FLAG_DLSS_OUTPUT = 1u << 0u;
constexpr std::uint32_t RUNTIME_FLAG_PSYCHOV_BT2020 = 1u << 1u;
constexpr std::uint32_t RUNTIME_FLAG_EXPERIMENTAL_MOTION_BLUR = 1u << 2u;
constexpr std::uint32_t RUNTIME_FLAG_MASK =
    RUNTIME_FLAG_DLSS_OUTPUT | RUNTIME_FLAG_PSYCHOV_BT2020
    | RUNTIME_FLAG_EXPERIMENTAL_MOTION_BLUR;

// Film grain scale rides in bits 4..11 of runtime_flags (the flag bits stay in 0..2).
// Field 0 means "unset" and the shader keeps the game's grain; otherwise the field is
// percent + 1, so 1 = 0% (no grain) and 101 = 100% (the game's own grain).
constexpr std::uint32_t RUNTIME_GRAIN_SHIFT = 4u;
constexpr std::uint32_t RUNTIME_GRAIN_FIELD_MASK = 0xFFu << RUNTIME_GRAIN_SHIFT;

// Effects add-on only: bits 12..23 carry Even Motion Blur's tan(half vertical FOV) x 2048 (0 = off). A float holds
// every integer below 2^24 exactly, so the whole 24-bit word survives the push constant.
constexpr std::uint32_t RUNTIME_EVEN_BLUR_SHIFT = 12u;
constexpr long RUNTIME_RAW_MAX = 0xFFFFFFl;

std::uint32_t GetRuntimeRaw(const ShaderInjectData& injection) {
  if (!std::isfinite(injection.runtime_flags)) return 0u;
  return static_cast<std::uint32_t>(
      std::clamp(std::lround(injection.runtime_flags), 0l, RUNTIME_RAW_MAX));
}

std::uint32_t GetRuntimeFlags(const ShaderInjectData& injection) {
  return GetRuntimeRaw(injection) & RUNTIME_FLAG_MASK;
}

std::uint32_t GrainRuntimeBits() {
  if (!ModEffectsOn()) return 0u;  // Vanilla: the game's own grain (Dec 3 2026)
  const float percent = std::clamp(film_grain, 0.f, 200.f);
  if (percent == 100.f) return 0u;
  return (static_cast<std::uint32_t>(std::lround(percent)) + 1u)
         << RUNTIME_GRAIN_SHIFT;
}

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
  static std::uint64_t next_lookup_ms = 0u;
  static bool missing_logged = false;
  if (getter == nullptr) {
    const std::uint64_t now = GetTickCount64();
    if (now < next_lookup_ms) return 0.f;
    next_lookup_ms = now + 2000u;
    if (const HMODULE effects = GetModuleHandleW(L"renodx-detroitbecomehuman-effects.addon64"); effects != nullptr) {
      getter = reinterpret_cast<Getter>(GetProcAddress(effects, "DgiSceneExposure"));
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
  const float exposure = getter();
  // A jump is followed only once it holds for 3 presents: one test run read a 27x different value for a single
  // frame while the camera was being moved, which would flash Night Vision. Small changes pass at once.
  static float accepted = 0.f;
  static float candidate = 0.f;
  static int candidate_presents = 0;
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
  value_of("rays", 2.f, 16.f, &rt_rays);
  // "topfade=0|1": on-screen hits fade towards the screen top (1, as before) or keep their weight (0).
  // "jitter=0|1": the colour memory's lookup jitter (RtPocMemoryJitter otherwise).
  namespace rt = renodx::games::detroitbecomehuman::dlss::rt_poc;
  float top_fade = rt::ReflectionScreenTopFade() ? 1.f : 0.f;
  if (value_of("topfade", 0.f, 1.f, &top_fade)) rt::SetReflectionScreenTopFadeLive(top_fade >= 0.5f);
  float jitter = rt::ReflectionMemoryJitter() ? 1.f : 0.f;
  if (value_of("jitter", 0.f, 1.f, &jitter)) rt::SetReflectionMemoryJitterLive(jitter >= 0.5f ? 1 : 0);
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
    {0x32EC9A05, {
                     .crc32 = 0x32EC9A05,
                     .code = __0x32EC9A05,
                     .on_replace = &OnCubemapOcclusionReplace,
                 }},
    // Skin scattering, both halves, replaced only while a skin setting is changed.
    {0xA1794E98, {
                     .crc32 = 0xA1794E98,
                     .code = __0xA1794E98,
                     .on_replace = &OnSkinReplace,
                 }},
    {0x64C6F05C, {
                     .crc32 = 0x64C6F05C,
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

renodx::utils::settings::Settings settings =
    renodx::templates::settings::JoinSettings({
#ifndef DETROIT_EFFECTS_ADDON
        []() {
          auto default_settings =
              renodx::templates::settings::CreateDefaultSettings({
                  {"ToneMapType",
                   {
                       .key = "ToneMapTypeV2",
                       .binding = &shader_injection.tone_map_type,
                       .default_value = 1.f,
                       .labels = {"Vanilla", "RenoDRT", "PsychoV-17", "PsychoV-22", "PsychoV-24"},
                       .parse = [](float value) { return value; },
                   }},
                  {"ToneMapPeakNits",
                   {
                       .binding = &manual_peak_nits,
                       .default_value = 1000.f,
                       .can_reset = false,
                       .label = "Manual Peak Brightness",
                       .tooltip = "Your display's peak brightness in nits, used when Peak Brightness Source is Manual.",
                       .is_enabled = []() { return peak_brightness::ParseSource(
                                                       peak_brightness_source)
                                                   == peak_brightness::Source::kManual; },
                       .on_change_value = [](float, float) { OnPeakBrightnessSettingsChanged(); },
                   }},
                  {"ToneMapGameNits",
                   {
                       .binding = &shader_injection.diffuse_white_nits,
                       .default_value = 203.f,
                       .on_change_value = [](float, float) { SyncDlaaSharpening(); },
                   }},
                  {"ToneMapUINits",
                   {
                       .binding = &shader_injection.graphics_white_nits,
                       .default_value = 203.f,
                       .is_visible = []() {
                         return shader_injection.ui_path_active != 0.f;
                       },
                   }},
                  {"ColorGradeExposure", {.binding = &shader_injection.tone_map_exposure}},
                  {"ColorGradeHighlights", {.binding = &shader_injection.tone_map_highlights}},
                  {"ColorGradeShadows", {.binding = &shader_injection.tone_map_shadows}},
                  {"ColorGradeContrast", {.binding = &shader_injection.tone_map_contrast}},
                  {"ColorGradeSaturation", {.binding = &shader_injection.tone_map_saturation}},
                  {"ColorGradeHighlightSaturation", {
                                                        .binding = &shader_injection.tone_map_highlight_saturation,
                                                        .is_visible = []() {
                                                          return renodx::templates::settings::current_settings_mode >= 1.f
                                                                 && shader_injection.tone_map_type < 2.f;
                                                        },
                                                    }},
                  {"ColorGradeBlowout", {
                                            .binding = &shader_injection.tone_map_blowout,
                                            .is_visible = []() {
                                              return renodx::templates::settings::current_settings_mode >= 1.f
                                                     && shader_injection.tone_map_type < 2.f;
                                            },
                                        }},
                  {"ColorGradeFlare", {
                                          .binding = &shader_injection.tone_map_flare,
                                          .is_visible = []() {
                                            return renodx::templates::settings::current_settings_mode >= 1.f
                                                   && shader_injection.tone_map_type < 2.f;
                                          },
                                      }},
                  {"SceneGradeStrength", {
                                             .binding = &shader_injection.color_grade_strength,
                                             .default_value = 100.f,
                                             .label = "Scene Grading",
                                             .section = "Color Grading",
                                             .tooltip = "Strength of Detroit's original scene color grading.",
                                             .parse = [](float value) { return value * 0.01f; },
                                         }},
              });
          default_settings.insert(
              default_settings.begin() + 2,
              renodx::templates::settings::CreateSetting({
                  .key = "PeakBrightnessSource",
                  .binding = &peak_brightness_source,
                  .value_type =
                      renodx::utils::settings::SettingValueType::INTEGER,
                  .default_value = 0.f,
                  .can_reset = true,
                  .label = "Peak Brightness Source",
                  .section = "Tone Mapping",
                  .tooltip = "Auto reads your display's peak brightness from Windows. Manual uses the Manual Peak Brightness value below.",
                  .labels = {"Auto", "Manual"},
                  .on_change_value = [](float, float) {
                    OnPeakBrightnessSettingsChanged();
                  },
              }));
          default_settings.insert(
              default_settings.begin() + 4,
              renodx::templates::settings::CreateSetting({
                  .key = "PeakBrightnessStatus",
                  .value_type =
                      renodx::utils::settings::SettingValueType::TEXT,
                  .can_reset = false,
                  .label = peak_brightness_status,
                  .section = "Tone Mapping",
              }));
          return default_settings;
        }(),
        renodx::templates::settings::CreateSettings({
            {{
                .key = "ColorGradeConeResponse",
                .binding = &shader_injection.psychov_cone_response,
                .default_value = 50.f,
                .label = "Cone Response",
                .section = "Color Grading",
                .tooltip = "Controls the PsychoV cone response shaping.",
                .min = 0.f,
                .max = 100.f,
                .parse = [](float value) { return value * 0.02f; },
                .is_visible = []() { return TuningShown() && ([]() { return shader_injection.tone_map_type >= 2.f; })(); },
            }},
            {{
                .key = "ToneMapPsychoVExposureMatch",
                .binding = &shader_injection.psychov_exposure_match,
                .value_type = renodx::utils::settings::SettingValueType::BOOLEAN,
                .default_value = 1.f,
                .label = "Exposure Match",
                .section = "Color Grading",
                .tooltip = "Matches PsychoV's 18% gray anchor to Detroit's neutral scene-grading output.",
                .is_visible = []() { return TuningShown() && ([]() {
                  return shader_injection.tone_map_type >= 2.f;
                })(); },
            }},
            {{
                .key = "ToneMapPsychoVVanillaHDRSlope",
                .binding = &shader_injection.psychov_vanilla_slope,
                .default_value = 100.f,
                .label = "Vanilla HDR Slope",
                .section = "Color Grading",
                .tooltip = "Blends PsychoV cone response from native to Detroit's neutral scene-grading slope.",
                .min = 0.f,
                .max = 100.f,
                .parse = [](float value) { return value * 0.01f; },
                .is_visible = []() { return TuningShown() && ([]() { return shader_injection.tone_map_type >= 2.f; })(); },
            }},
        }),
#endif
        renodx::templates::settings::CreateSettings({
#ifndef DETROIT_EFFECTS_ADDON
            {{
                .key = "FilmGrain",
                .binding = &film_grain,
                .default_value = 100.f,
                .can_reset = true,
                .label = "Film Grain",
                .section = "Color Grading",
                .tooltip = "Strength of the game's film grain in the main scene composite. 100% is the game's own look, 0% removes the grain, 200% doubles it. Off while frame generation runs: generated frames would blur it.",
                .min = 0.f,
                .max = 200.f,
                .format = "%.0f%%",
            }},
            {{
                .key = "BloomStrength",
                .binding = &bloom_strength,
                .default_value = 100.f,
                .can_reset = true,
                .label = "Bloom Strength",
                .section = "Bloom",
                .tooltip = "How strongly bright lights glow. 100% is the game's own look, 0% turns bloom off, 500% is five times the game's glow. The game's own bloom is faint, so lowering Bloom Threshold usually makes a bigger difference.",
                .min = 0.f,
                .max = 500.f,
                .format = "%.0f%%",
            }},
            {{
                .key = "BloomThreshold",
                .binding = &bloom_threshold,
                .default_value = 100.f,
                .can_reset = true,
                .label = "Bloom Threshold",
                .section = "Bloom",
                .tooltip = "How bright something must be before it glows. 100% is the game's own value, where only the brightest lights glow. Lower lets more of the image glow, for a stronger and softer look; near 0% almost everything glows.",
                .min = 0.f,
                .max = 100.f,
                .format = "%.0f%%",
                .is_enabled = []() { return bloom_strength > 0.f; },
            }},
            {{
                .key = "BloomSize",
                .binding = &bloom_size,
                .default_value = 100.f,
                .can_reset = true,
                .label = "Bloom Size",
                .section = "Bloom",
                .tooltip = "How far the glow spreads around a light. 100% is the game's own size. Smaller keeps the glow tighter around the light; larger makes it wider and softer. It stops at 75% because smaller sizes turn the glow blocky.",
                .min = 75.f,
                .max = 200.f,
                .format = "%.0f%%",
                .is_enabled = []() { return bloom_strength > 0.f; },
            }},
#ifdef DETROIT_TEST_TOOLS  // test build only (Dec 3 2026, the author: testing tools out of the release)
            {{
                .key = "BloomDebugView",
                .binding = &bloom_debug_view,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 0.f,
                .can_reset = true,
                .label = "Bloom Debug View",
                .section = "Bloom",
                .tooltip = "Bloom Only replaces the picture with just the game's bloom, 8x brighter, after the three sliders above. Black means there is no bloom in this view. Leave Off for normal play.",
                .labels = {"Off", "Bloom Only (x8)"},
            }},
#endif  // DETROIT_TEST_TOOLS
            {{
                .key = "LookFilmPrint",
                .binding = &look_film_print,
                .default_value = 0.f,
                .can_reset = true,
                .label = "Film Print",
                .section = "Looks",
                .tooltip = "Cinematic. Gives the picture the response of cinema print film: deeper shadows that lean slightly cool, warm creamy highlights, rich colours that get darker rather than neon, and greens that lean olive. The middle brightness stays the game's. 0% is off. Needs HDR and a Tone Mapper other than Vanilla.",
                .min = 0.f,
                .max = 100.f,
                .format = "%.0f%%",
            }},
            {{
                .key = "LookNatural",
                .binding = &look_natural,
                .default_value = 0.f,
                .can_reset = true,
                .label = "Natural",
                .section = "Looks",
                .tooltip = "Lifelike. Very bright coloured lights (neon, lamps, signs) fade towards white as they get brighter, as on a real camera or to your eye, instead of staying neon. The deepest shadows lose a little colour. Skin and mid-tones are untouched. 0% is off. Needs HDR and a Tone Mapper other than Vanilla.",
                .min = 0.f,
                .max = 100.f,
                .format = "%.0f%%",
            }},
            {{
                .key = "LookNightVision",
                .binding = &look_night_vision,
                .default_value = 0.f,
                .can_reset = true,
                .label = "Night Vision",
                .section = "Looks",
                .tooltip = "Lifelike. In real darkness your eyes lose colour and what is left looks blue-grey; reds go dark first. This follows the game's own light level for every pixel, so it only shows in dark places: a lit lamp keeps its colour while the shadows around it lose theirs. Daylight scenes are not changed. 0% is off. Needs the effects add-on (it reads the game's brightness scale).",
                .min = 0.f,
                .max = 100.f,
                .format = "%.0f%%",
            }},
            {{
                .key = "LookHalation",
                .binding = &look_halation,
                .default_value = 0.f,
                .can_reset = true,
                .label = "Halation",
                .section = "Looks",
                .tooltip = "Cinematic. A thin warm red-orange glow around bright edges (lamps, neon, bright windows, white things in sunlight), as real film produces. It is tighter and warmer than bloom and only appears around the brightest parts. 0% is off.",
                .min = 0.f,
                .max = 100.f,
                .format = "%.0f%%",
            }},
#ifdef DETROIT_TEST_TOOLS  // test build only (Dec 3 2026, the author: testing tools out of the release)
            {{
                .key = "LookLightLevelView",
                .binding = &look_night_view,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 0.f,
                .can_reset = true,
                .label = "Light Level View",
                .section = "Looks",
                .tooltip = "A test view for Night Vision: replaces the picture with the game's light level in colour bands (purple below 0.001, magenta, blue, cyan, green 1-10, yellow, orange, red 1000-10000 cd/m2, white above). The top-left square shows the level the game's exposure is adapted to. Plain grey means the effects add-on is missing. Leave Off for normal play.",
                .labels = {"Off", "On"},
            }},
#endif  // DETROIT_TEST_TOOLS
#endif
#ifdef DETROIT_EFFECTS_ADDON
            {{
                .key = "ModEffects",
                .binding = &mod_effects,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 1.f,
                .can_reset = true,
                .label = "DGI Effects",
                .section = "Compare",
                .tooltip = "Vanilla switches off all of DGI's effects at once, without changing their settings, to compare against the game's own look: GI, reflections, AO, contact shadows, skin, cubemap reflections, depth of field, motion blur, sharpening, ray tracing, and the looks, bloom and film grain changes. What stays: HDR output and its tone mapping, DLSS / FSR upscaling, frame generation, ultrawide, and the options that only apply at game start (Texture Sharpness, Jitter Pattern, Beyond Ultra). Mod turns everything back on.",
                .labels = {"Vanilla", "Mod"},
                .on_change_value = [](float, float) { SyncModEffects(); },
            }},
            {{
                .value_type = renodx::utils::settings::SettingValueType::TEXT,
                .label = "Vanilla: the game's own look (DGI's effects off). Switch back to Mod when done.",
                .section = "Compare",
                .is_visible = []() { return !ModEffectsOn() && !mod_key_vanilla; },
            }},
            {{
                .value_type = renodx::utils::settings::SettingValueType::TEXT,
                .label = "Vanilla (Mod / Vanilla key): press the key again for Mod. Your settings are unchanged.",
                .section = "Compare",
                .is_visible = []() { return mod_key_vanilla; },
            }},
            {{
                .key = "SSSRSplit",
                .binding = &sssr_split,
                .default_value = 0.f,
                .can_reset = true,
                .label = "Compare Split",
                .section = "Compare",
                .tooltip = "0 = off. Otherwise the game's own look is kept left of this position (percent of the screen width) and the mod's effects are shown to the right, in the same frame, for an A/B comparison. Covers Global Illumination, Reflections and Ambient Occlusion. Depth of Field is not split: switch its mode to compare it.",
                .min = 0.f,
                .max = 95.f,
                .format = "%.0f%%",
                .on_change_value = [](float, float) { SyncSplit(); },
                .is_visible = []() { return ModEffectsOn(); },
            }},
            {{
                .key = "CompareShotKey",
                .binding = &compare_shot_key,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 1.f,
                .can_reset = true,
                .label = "Comparison Screenshot Key",
                .section = "Compare",
                .tooltip = "Press once to save a Mod and a Vanilla screenshot of the same spot, about half a second apart. Stand still or pause camera movement while it captures. Files go to ReShade's screenshot folder as Compare-01-Mod and Compare-01-Vanilla.",
                .labels = {"Off", "F9", "F11", "F12"},
            }},
            {{
                .key = "ModToggleKey",
                .binding = &mod_toggle_key,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = kModToggleKeyDefault,
                .can_reset = true,
                .label = "Mod / Vanilla Key",
                .section = "Compare",
#ifdef DETROIT_RT_POC
                .tooltip = "Press to switch all of DGI's effects off (Vanilla) and on again (Mod) while playing, the ray-traced ones too, as the DGI Effects switch above does. What stays: HDR output and its tone mapping, DLSS / FSR upscaling, frame generation, ultrawide, and the options that only apply at game start (Texture Sharpness, Jitter Pattern, Beyond Ultra). Does not change your saved settings. Ignored if it is the same key as the Comparison Screenshot Key.",
#else
                .tooltip = "Press to switch all of DGI's effects off (Vanilla) and on again (Mod) while playing, as the DGI Effects switch above does. What stays: HDR output and its tone mapping, DLSS / FSR upscaling, frame generation, ultrawide, and the options that only apply at game start (Texture Sharpness, Jitter Pattern, Beyond Ultra). Does not change your saved settings. Ignored if it is the same key as the Comparison Screenshot Key.",
#endif
                .labels = {"Off", "F9", "F11", "F12", "End", "Delete", "Insert"},
            }},
            {{
                .key = "CompareShotStatus",
                .value_type = renodx::utils::settings::SettingValueType::TEXT,
                .label = "Press the key to save a Mod + Vanilla pair.",
                .section = "Compare",
                .is_visible = []() { return compare_shot_key >= 0.5f; },
            }},
            {{
                .key = "DenoiseMode",
                .binding = &denoise_mode,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 0.f,
                .can_reset = true,
                .label = "Denoise Mode",
                .section = "Compare",
                .tooltip = "How much the mod's own spatial filters clean up GI and AO before the upscaler sees them. Full is the normal, tuned look. Light uses smaller filters; Off skips them (GI keeps its temporal smoothing, AO is shown raw). With DLSS on, the upscaler also cleans up noise, so Light or Off can look the same and cost less. Judge it in motion, not in still screenshots: noise shows up as boiling. Does not change the game's own reflection denoising.",
                .labels = {"Full", "Light", "Off"},
                .on_change_value = [](float, float) { SyncModEffects(); },
                .is_visible = []() { return TuningShown() && ([]() { return ModEffectsOn(); })(); },
            }},
            {{
                .key = "CostStatus",
                .value_type = renodx::utils::settings::SettingValueType::TEXT,
                .label = "Mod effects cost: measuring...",
                .section = "Compare",
                .is_visible = []() { return ModEffectsOn(); },
            }},
            {{
                .key = "DLSSMode",
                .binding = &dlss_mode,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
#ifdef DETROIT_UPSCALER_FSR
                .default_value = static_cast<float>(DETROIT_DLSS_MODE_DLAA),
#else
                .default_value = static_cast<float>(DETROIT_DLSS_MODE_NATIVE),
#endif
                .can_reset = true,
                .label = "Temporal Anti-Aliasing",
                .section = "Upscaling",
#ifdef DETROIT_UPSCALER_FSR
                .tooltip = "DLSS or FSR (see Upscaler below) replaces Detroit's native TAA. At 100% Resolution Scaling it works as anti-aliasing only; lower the game's Resolution Scaling and it upscales to your output resolution.",
#else
                .tooltip = DETROIT_UPSCALER_NAME " replaces Detroit's native TAA at output resolution. The game Resolution Scaling setting must be 100%; reduced render extents fail closed to Native TAA. DLSS Super Resolution is not included.",
#endif
                .labels = {"Native TAA", DETROIT_UPSCALER_NAME},
                .is_enabled = []() { return embedded_dlss::kDlssRuntimeEnabled; },
                .on_change_value = [](float, float current) { ApplyDlssMode(current); },
            }},
            {{
                .key = "DLAASharpening",
                .binding = &dlaa_sharpening,
                .default_value = 0.f,
                .can_reset = true,
                .label = DETROIT_UPSCALER_NAME " Sharpening",
                .section = "Upscaling",
                .tooltip = "Sharpens the picture after DLSS / FSR. 0 = no extra sharpening.",
                .min = 0.f,
                .max = 100.f,
                .is_enabled = []() { return embedded_dlss::kDlssRuntimeEnabled
                                            && temporal_capture::GetMode()
                                                   == DETROIT_DLSS_MODE_DLAA; },
                .parse = [](float value) { return value * 0.01f; },
                .on_change_value = [](float, float) { SyncDlaaSharpening(); },
            }},
            {{
                // Read at the game's SSR temporal pass (ssr_capture.hpp), applied in BridgeEvaluate.
                .key = "UpscalerCutReset",
                .binding = &upscaler_cut_reset,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 1.f,
                .can_reset = true,
                .label = "Reset History at Camera Cuts",
                .section = "Upscaling",
                .tooltip = "At some camera switches the game keeps its anti-aliasing history, so " DETROIT_UPSCALER_NAME ", the GI and frame generation can show a faint ghost of the previous shot for a few frames. Every Cut also clears their history when the game's own reflections notice a cut. Game keeps only the game's own resets. Needs the game's Screen Space Reflection setting on. Default Every Cut.",
                .labels = {"Game", "Every Cut"},
                .is_enabled = []() { return embedded_dlss::kDlssRuntimeEnabled; },
                .on_change_value = [](float, float) { SyncSssrSettings(); },
                .is_visible = []() { return TuningShown(); },
            }},
#ifdef DETROIT_UPSCALER_FSR
            {{
                .key = "UpscalerBackend",
                .binding = &upscaler_backend,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 0.f,
                .can_reset = true,
                .label = "Upscaler (restart game to apply)",
                .section = "Upscaling",
                .tooltip = "Auto uses DLSS when an NVIDIA driver is present and nvngx_dlss.dll is in the game folder, otherwise FSR. Restart the game after changing this. The first DLSS launch needs one extra restart.",
                .labels = {"Auto", "FSR", "DLSS"},
            }},
            {{
                .key = "ResolutionScalePreset",
                .binding = &resolution_scale_override,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 0.f,
                .can_reset = true,
                .label = "Resolution Scale (restart game to apply)",
                .section = "Upscaling",
                .tooltip = "Sets the game's Resolution Scaling in GraphicOptions.JSON each time the game starts, using AMD's FSR presets (Quality 1.5x, Balanced 1.7x, Performance 2x, Ultra Performance 3x). Everything below Native AA is under the game's own 70% minimum, so it also needs the one-time exe patch (Patch Detroit exe.cmd or the launcher); without it the game uses 70%. Game setting leaves the game's menu in control. Takes effect on the next launch.",
                .labels = {"Game setting", "Native AA (100%)", "Quality (67%)", "Balanced (59%)", "Performance (50%)", "Ultra Performance (33%)"},
                // Applied at the next launch only (see the startup call below).
                // Writing GraphicOptions.JSON while the game runs let the game
                // pick up a new render size on its next scene change, which
                // crashed it (VK_ERROR_DEVICE_LOST) after a quick slider sweep.
                .on_change_value = [](float, float) {
                  reshade::log::message(
                      reshade::log::level::info,
                      "Detroit resolution scale: saved; it applies the next time the game starts.");
                },
            }},
            {{
                .key = "FSRVersion",
                .binding = &fsr_version,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 0.f,
                .can_reset = true,
                .label = "FSR Version (restart game to apply)",
                .section = "Upscaling",
                .tooltip = "Auto uses the newest FSR 3.x. FSR 4 is only offered when the AMD graphics driver provides it (some Radeon cards); otherwise the newest 3.x is used. FSR 4 can be much slower on cards without dedicated hardware for it. Takes effect the next time FSR starts.",
                .labels = {"Auto (FSR 3.x)", "FSR 4 (AMD driver)"},
                .is_visible = []() { return renodx::games::detroitbecomehuman::dlss::fsr::IsActive(); },
            }},
            {{
                .key = "FSRBrightPixelStability",
                .binding = &fsr_bright_stability,
                .default_value = 0.f,
                .can_reset = true,
                .label = "FSR Bright Pixel Stability",
                .section = "Upscaling",
                .tooltip = "Steadier bright highlights (less sparkle on shiny edges and lights). 0% = AMD's default. AMD's FSR setting fVelocityFactor: at 100% bright moving things can trail a little more. Takes effect immediately.",
                .min = 0.f,
                .max = 100.f,
                .format = "%.0f%%",
                .on_change_value = [](float, float) { SyncFsrTuning(); },
                .is_visible = []() { return TuningShown() && ([]() { return renodx::games::detroitbecomehuman::dlss::fsr::IsActive(); })(); },
            }},
            {{
                .key = "FSRThinObjectStability",
                .binding = &fsr_thin_stability,
                .default_value = 0.f,
                .can_reset = true,
                .label = "FSR Thin Object Stability",
                .section = "Upscaling",
                .tooltip = "Less flicker on thin swaying things (leaves, hair, wires) as they cross each other. 0% = AMD's default. AMD's FSR setting fMinDisocclusionAccumulation: too high can leave faint trails. Takes effect immediately.",
                .min = 0.f,
                .max = 100.f,
                .format = "%.0f%%",
                .on_change_value = [](float, float) { SyncFsrTuning(); },
                .is_visible = []() { return TuningShown() && ([]() { return renodx::games::detroitbecomehuman::dlss::fsr::IsActive(); })(); },
            }},
            {{
                .key = "JitterPattern",
                .binding = &jitter_pattern,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 0.f,
                .can_reset = true,
                .label = "Jitter Pattern (restart game to apply)",
                .section = "Upscaling",
                .tooltip = "The tiny camera shifts DLSS and FSR use to rebuild detail. The game uses only 8 positions; AMD and NVIDIA ask for 8 x (screen / render)^2 (72 at Ultra Performance, 32 at Performance), in a Halton pattern. With too few, edges and fine detail shimmer at low Resolution Scale. Only with DLSS or FSR as Temporal Anti-Aliasing. Takes effect the next time the game starts, and so does a Resolution Scale change in the game's menu (read once at start).",
                .labels = {"Game (8 positions)", "AMD / NVIDIA (Halton)"},
            }},
#ifdef DETROIT_TEST_TOOLS  // test build only (Dec 3 2026, the author: testing tools out of the release)
            {{
                .key = "FrameCaptureKey",
                .binding = &frame_capture_key,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 0.f,
                .can_reset = true,
                .label = "Frame Capture Key",
                .section = "Frame Capture",
                .tooltip = "A test tool. Press the key to record the next frames (see Frames) and save pictures and a report to the game folder's dgi-captures folder: where the image flickers, single-pixel sparks and black specks, and sudden brightness jumps. Stand still for the clearest result. The game slows down while it records. A file named dgi-capture-request.txt in the game folder starts one too.",
                .labels = {"Off", "F8", "F10"},
                .on_change_value = [](float, float) { SyncFsrTuning(); },
            }},
            {{
                .key = "CameraFreeze",
                .binding = &camera_freeze_enabled,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 0.f,
                .can_reset = true,
                .label = "Camera Freeze (restart game to apply)",
                .section = "Frame Capture",
                .tooltip = "A test tool: the key below holds the camera exactly where it is (the game's own developer free camera) and pauses the game's time, so comparisons show the same picture. While frozen: Numpad 8/2/4/6 move, 9/3 up and down, 7/1 turn, + and - tilt, Shift = faster. Ctrl+1/2/3 saves the camera position, 1/2/3 goes back to it (also after a restart, in the same place in the game). Frame captures freeze by themselves. Epic build only. Takes effect the next time the game starts.",
                .labels = {"Off", "On"},
            }},
            {{
                .key = "CameraFreezeKey",
                .binding = &camera_freeze_key,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 0.f,
                .can_reset = true,
                .label = "Camera Freeze Key",
                .section = "Frame Capture",
                .tooltip = "Press once to hold the camera where it is (and fly it with the numpad), again to let it go. Needs Camera Freeze On.",
                .labels = {"Off", "F6", "F7"},
                .on_change_value = [](float, float) { SyncFsrTuning(); },
            }},
            {{
                .key = "CameraFreezePause",
                .binding = &camera_freeze_pause,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 1.f,
                .can_reset = true,
                .label = "Pause Time While Frozen",
                .section = "Frame Capture",
                .tooltip = "Also stops the game's time (people, wind, animations) while the camera is frozen, so only the image itself can change between frames.",
                .labels = {"Off", "On"},
                .on_change_value = [](float, float) { SyncFsrTuning(); },
            }},
            {{
                .key = "CameraFlySpeed",
                .binding = &camera_fly_speed,
                .default_value = 2.f,
                .can_reset = true,
                .label = "Free Camera Speed",
                .section = "Frame Capture",
                .tooltip = "How fast the numpad moves the frozen camera, in metres per second (Shift = 4x).",
                .min = 0.1f,
                .max = 20.f,
                .format = "%.1f m/s",
                .on_change_value = [](float, float) { SyncFsrTuning(); },
            }},
            {{
                .key = "FrameCaptureFrames",
                .binding = &frame_capture_frames,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 60.f,
                .can_reset = true,
                .label = "Frames",
                .section = "Frame Capture",
                .tooltip = "How many frames in a row one capture records (more = a surer flicker count, longer slowdown).",
                .min = 8.f,
                .max = 240.f,
                .on_change_value = [](float, float) { SyncFsrTuning(); },
            }},
#endif  // DETROIT_TEST_TOOLS
            {{
                .key = "TextureSharpness",
                .binding = &texture_sharpness,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 0.f,
                .can_reset = true,
                .label = "Texture Sharpness (restart game to apply)",
                .section = "Upscaling",
                .tooltip = "Sharper textures below 100% Resolution Scale. The game already sharpens its main textures for the render scale (a texture LOD bias of log2(render / screen)); this adds AMD's and NVIDIA's extra step (-1, Recommended) or half of it (Half Step). Only the textures the game itself sharpens are changed. Can make fine metal and patterns sparkle while the game's jitter has only 8 positions. Only with DLSS or FSR as Temporal Anti-Aliasing. Takes effect the next time the game starts, and so does a Resolution Scale change in the game's menu (read once at start).",
                .labels = {"Off", "Recommended", "Half Step"},
            }},
            {{
                .key = "DLSSPreset",
                .binding = &dlss_preset,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 0.f,
                .can_reset = true,
                .label = "DLSS Preset (restart game to apply)",
                .section = "Upscaling",
                .tooltip = "Chooses NVIDIA's DLSS render preset for every quality level. Default lets the driver choose. Newer DLSS versions use J, K, L and M; an unsupported preset falls back to the default. Takes effect the next time DLSS starts.",
                .labels = {"Default", "A", "B", "C", "D", "E", "F", "J", "K", "L", "M"},
                .is_visible = []() { return !renodx::games::detroitbecomehuman::dlss::fsr::IsActive(); },
            }},
            {{
                // Dec 2 2026 evening (item 5; the author: "Both"): ssgi::g_wet_mask, written by the GI composite.
                .key = "WetSurfaceMask",
                .binding = &wet_surface_mask,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 1.f,
                .can_reset = true,
                .label = "Wet Surface Mask",
                .section = "Upscaling",
                .tooltip = "Experimental. Gives DLSS / FSR the game's own per-pixel hint of where to keep less of the previous frames: the game lowers it on wet surfaces and puddles in rain, where its own anti-aliasing did the same. Rain and wet reflections then smear less while moving.\nNeeds Global Illumination on with Material Colors on (the hint comes from the game's material shaders). Off by default.",
                .labels = {"Off", "On"},
                .on_change_value = [](float, float) { SyncSsgiSettings(); },
                .is_visible = []() { return TuningShown() && ([]() { return ssgi_enabled >= 0.5f && renodx::games::detroitbecomehuman::dlss::albedo_probe::OutputEnabled(); })(); },
            }},
            {{
                .key = "UncapFps",
                .binding = &uncap_fps,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 0.f,
                .can_reset = true,
                .label = "Uncap FPS (restart game to apply)",
                .section = "Frame Rate",
                .tooltip = "Sets the game's frame rate limit to Off in GraphicOptions.JSON each time the game starts, even if the game's own options re-enable the cap. Takes effect on the next launch.",
                .labels = {"Off", "On"},
                // Applied at the next start only, as the label says (Dec 2 2026 code review: it
                // also wrote GraphicOptions.JSON at once, while the game runs and may save it).
            }},
            {{
                // Applied after each of the game's presents (OnFinishPresent, frame_limiter.hpp).
                .key = "FrameLimit",
                .binding = &frame_limit,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 0.f,
                .can_reset = true,
                .label = "Frame Limit",
                .section = "Frame Rate",
                .tooltip = "Caps how many frames per second reach the screen. While frame generation runs, the game renders half of that and frame generation adds the rest; in menus, pause and loading screens the whole limit applies. To go above the game's own 30 or 60 fps limit, Uncap FPS must be on. With G-Sync or FreeSync, set it a few fps under the refresh rate (about 189 at 200 Hz, 58 at 60 Hz). Takes effect immediately. Default Off.",
                .labels = {"Off", "On"},
            }},
            {{
                .key = "FrameLimitFps",
                .binding = &frame_limit_fps,
                .default_value = 60.f,
                .can_reset = true,
                .label = "Frame Limit (fps on screen)",
                .section = "Frame Rate",
                .tooltip = "Frames per second on screen. With frame generation running, the game itself is held to half of this. Default 60.",
                .min = 30.f,
                .max = 360.f,
                .format = "%.0f",
                .is_visible = []() { return frame_limit >= 0.5f; },
            }},
            {{
                // Applied in OnFinishPresent when the game window is not in front.
                .key = "FrameLimitBackground",
                .binding = &frame_limit_background,
                .default_value = 0.f,
                .can_reset = true,
                .label = "Frame Limit When Alt-Tabbed (fps)",
                .section = "Frame Rate",
                .tooltip = "Caps the frame rate while the game window is not in front (alt-tabbed or behind another window), to save power and heat. Works with or without the frame limit above. 0 = Off. Default Off.",
                .min = 0.f,
                .max = 120.f,
                .format = "%.0f",
            }},
            {{
                // Read once at startup by the Vulkan layer (dlss/vulkan_layer.cpp,
                // FrameGenerationChoiceAtStartup); changing it here only saves it.
                .key = "FrameGeneration",
                .binding = &frame_generation,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 0.f,
                .can_reset = true,
                .label = "Frame Generation (restart game to apply)",
                .section = "Frame Rate",
                .tooltip = "Experimental. Adds a generated frame after every rendered frame, so about twice as many frames are shown. AMD FSR works on any GPU. NVIDIA DLSS needs an RTX 40 or 50 series GPU and NVIDIA's Streamline files in the game folder (not included with the mod). Needs Temporal Anti-Aliasing set to DLSS/FSR. Works best from about 60 fps rendered; below that, fast motion can ghost. Turn NVIDIA Smooth Motion off while using it. Takes effect the next time the game starts.",
                .labels = {"Off", "AMD FSR", "NVIDIA DLSS"},
                .on_change_value = [](float, float current) {
                  reshade::log::message(
                      reshade::log::level::info,
                      std::format(
                          "Detroit FG: Frame Generation set to {} in the overlay; it applies the next time the game starts.",
                          FrameGenerationChoiceName(FrameGenerationChoice(current)))
                          .c_str());
                },
            }},
            {{
                // Rendered and shown frame rates, why frame generation is not running, or
                // that a restart is needed (updated in OnPresent).
                .key = "FrameGenerationStatus",
                .value_type = renodx::utils::settings::SettingValueType::TEXT,
                .label = "",
                .section = "Frame Rate",
                .is_visible = []() { return frame_generation_status_visible; },
            }},
            {{
                .key = "SSGIEnabled",
                .binding = &ssgi_enabled,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 0.f,
                .can_reset = true,
                .label = "Screen-Space GI",
                .section = "Global Illumination",
                .tooltip = "Adds one bounce of indirect light (colour bleeding) and optional ambient occlusion from what is on screen. Runs before DLSS/FSR, so it needs Temporal Anti-Aliasing set to DLSS/FSR. Costs GPU time: try Low quality on slower cards.",
                .labels = {"Off", "On"},
                .on_change_value = [](float, float) { SyncSsgiSettings(); },
            }},
            {{
                .key = "SSGIStatus",
                .value_type = renodx::utils::settings::SettingValueType::TEXT,
                .label = "Off",
                .section = "Global Illumination",
                .is_visible = []() { return ssgi_enabled >= 0.5f; },
            }},
            {{
                // Material Colors has no switch since the Dec 5 2026 menu cleanup: it is on when a feature that uses it
                // was on at start (albedo_probe::OutputEnabled). This line asks for the one restart it needs.
                .value_type = renodx::utils::settings::SettingValueType::TEXT,
                .label = "Restart the game once so GI can use the game's material colours.",
                .section = "Global Illumination",
                .is_visible = []() { return ssgi_enabled >= 0.5f && !renodx::games::detroitbecomehuman::dlss::albedo_probe::OutputEnabled(); },
            }},
#ifdef DETROIT_RT_POC
            {{
                .key = "SSGIRtNote",
                .value_type = renodx::utils::settings::SettingValueType::TEXT,
                .label = "Ray-traced GI is on (DGI Ray Tracing window) and takes Screen-Space GI's place, so these are greyed out. Your settings here are kept and count again when it is off.",
                .section = "Global Illumination",
                .is_visible = []() { return RtReplacesSsgi(); },
            }},
#endif
            {{
                .key = "SSGIQuality",
                .binding = &ssgi_quality,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 2.f,
                .can_reset = true,
                .label = "GI Quality",
                .section = "Global Illumination",
                .tooltip = "More directions and samples per pixel: smoother and more accurate, but slower.\nCORTAO (GI Method): Low 6, Medium 10, High 16, Ultra 24 samples per pixel at native render scale. Below native it takes more on its own, where its noise shows most: twice as many at 50%, at most 32.",
                .labels = {"Low", "Medium", "High", "Ultra"},
                .on_change_value = [](float, float) { SyncSsgiSettings(); },
                .is_visible = []() { return ssgi_enabled >= 0.5f; },
            }},
            {{
                .key = "SSGIMethod",
                .binding = &ssgi_gi_method,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 2.f,
                .can_reset = true,
                .label = "GI Method",
                .section = "Global Illumination",
                .tooltip = "Visibility Bitmask: the original tracer.\nGT-VBGI: cosine-weighted sectors, slices aimed along the surface normal and per-object thickness guessed automatically (Object Thickness is then its upper limit; try 1-2 m).\nCORTAO: traces 16 cosine-weighted rays per pixel from CORTAO's occluder table, using the surface normals of what it samples. Object Thickness is not used. Switches live.",
                .labels = {"Visibility Bitmask", "GT-VBGI", "CORTAO"},
                .on_change_value = [](float, float) { SyncSsgiSettings(); },
                .is_visible = []() { return TuningShown() && ([]() { return ssgi_enabled >= 0.5f; })(); },
            }},
            {{
                .key = "SSGINormals",
                .binding = &ssgi_game_normals,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 1.f,
                .can_reset = true,
                .label = "Surface Normals",
                .section = "Global Illumination",
                .tooltip = "Game Normals: uses the game's own surface normals (captured at its reflection pass) where it has them, and normals rebuilt from depth elsewhere. With GT-VBGI they also stop surfaces facing away from a pixel from lighting it.\nNeeds Replace Game SSR (Reflections) on; otherwise depth-rebuilt normals are used.",
                .labels = {"Rebuilt From Depth", "Game Normals"},
                .on_change_value = [](float, float) { SyncSsgiSettings(); },
                .is_visible = []() { return TuningShown() && ([]() { return ssgi_enabled >= 0.5f; })(); },
            }},
            {{
                // Dec 2 2026 merge (from the RT build): read once at start by albedo_probe::OutputEnabled.
                .key = "SSGIGameAlbedo",
                .binding = &ssgi_game_albedo,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 0.f,
                .can_reset = true,
                .label = "Material Colors (restart game to apply)",
                .section = "Global Illumination",
                .tooltip = "On: the game's material shaders also write each surface's real colour (its albedo), and bounce light takes that colour instead of a guess from the lit image, so dark materials no longer glow and coloured walls tint their surroundings correctly. Surfaces drawn later (hair, glass) keep the guess, held to at most half their own brightness.\nThe shaders also write how much of each pixel's light is direct (sun and lamps) and how much is bounce light, and how much the game's AO dimmed each; contact shadows then darken only the direct part, and Coloured Bounce (Ambient Occlusion) uses the game's own AO.\nAdds work while the game builds its shaders (first loads may take a little longer) and three extra images (16 bytes per rendered pixel: about 26 MB at 1440p with DLSS Quality, 80 MB at 3440x1440 full resolution). Off by default.",
                .labels = {"Off", "On"},
                // Shown while any user is on (GI or contact shadows; Dec 2 2026 review; Dec 3: Coloured Bounce).
                .is_visible = []() { return false; },
            }},
            {{
                .key = "SSGIResolution",
                .binding = &ssgi_half_resolution,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 0.f,
                .can_reset = true,
                .label = "GI Resolution",
                .section = "Global Illumination",
                .tooltip = "Half traces the bounce light at half the render resolution and upscales it with depth awareness.\nAbout a quarter of the tracing cost, for weaker GPUs; bounce light is softer and, with CORTAO at low render scales, visibly blotchier. Full is the default.",
                .labels = {"Full", "Half"},
                .on_change_value = [](float, float) { SyncSsgiSettings(); },
                .is_visible = []() { return ssgi_enabled >= 0.5f; },
            }},
            {{
                .key = "SSGIIntensity",
                .binding = &ssgi_intensity,
                .default_value = 115.f,
                .can_reset = true,
                .label = "Bounce Intensity",
                .section = "Global Illumination",
                .tooltip = "Strength of the bounced light. Detroit already has baked ambient lighting, so values above 100% can look washed out.",
                .min = 0.f,
                .max = 400.f,
                .format = "%.0f%%",
                .on_change_value = [](float, float) { SyncSsgiSettings(); },
                .is_visible = []() { return ssgi_enabled >= 0.5f; },
            }},
            {{
                .key = "SSGISecondBounce",
                .binding = &ssgi_second_bounce,
                .default_value = 100.f,
                .can_reset = true,
                .label = "Second Bounce",
                .section = "Global Illumination",
                .tooltip = "Lets bounce light bounce again (lit floor -> wall -> ceiling), filling corners and indirectly lit rooms more naturally. Almost free.",
                .min = 0.f,
                .max = 100.f,
                .format = "%.0f%%",
                .on_change_value = [](float, float) { SyncSsgiSettings(); },
                .is_visible = []() { return TuningShown() && ([]() { return ssgi_enabled >= 0.5f; })(); },
            }},
            {{
                .key = "SSGIFadeDistance",
                .binding = &ssgi_fade_distance,
                .default_value = 300.f,
                .can_reset = true,
                .label = "Distance Fade",
                .section = "Global Illumination",
                .tooltip = "Fades the bounce light out with distance: full strength up to half of this value, none at it. Far surfaces are only a few pixels wide, so their GI looks like a glow around lights; lower this if distant dark scenes look hazy. 0 = no fade.",
                .min = 0.f,
                .max = 300.f,
                .format = "%.0f m",
                .on_change_value = [](float, float) { SyncSsgiSettings(); },
                .is_visible = []() { return TuningShown() && ([]() { return ssgi_enabled >= 0.5f; })(); },
            }},
            {{
                .key = "SSGIBounceLimit",
                .binding = &ssgi_bounce_limit,
                .default_value = 1000.f,
                .can_reset = true,
                .label = "Bounce Limit",
                .section = "Global Illumination",
                .tooltip = "Caps the added bounce light at this percentage of the pixel's own brightness, so dark areas are not lifted by bright lamps or rain highlights nearby. Lower is stricter. 0 = no limit.",
                .min = 0.f,
                .max = 1000.f,
                .format = "%.0f%%",
                .on_change_value = [](float, float) { SyncSsgiSettings(); },
                .is_visible = []() { return TuningShown() && ([]() { return ssgi_enabled >= 0.5f; })(); },
            }},
            {{
                .key = "SSGIRadius",
                .binding = &ssgi_radius,
                .default_value = 1.5f,
                .can_reset = true,
                .label = "Radius",
                .section = "Global Illumination",
                .tooltip = "How far light can travel between surfaces, in metres. Larger reaches further but is noisier.",
                .min = 0.25f,
                .max = 5.f,
                .format = "%.2f m",
                .on_change_value = [](float, float) { SyncSsgiSettings(); },
                .is_visible = []() { return TuningShown() && ([]() { return ssgi_enabled >= 0.5f; })(); },
            }},
            {{
                .key = "SSGIThickness",
                .binding = &ssgi_thickness,
                .default_value = 0.3f,
                .can_reset = true,
                .label = "Object Thickness",
                .section = "Global Illumination",
                .tooltip = "How thick objects are assumed to be behind what the camera sees. Lower lets light pass behind thin objects such as chair legs and hair.\nWith GI Method GT-VBGI, thickness is guessed per object and this is only its upper limit. GI Method CORTAO does not use it.",
                .min = 0.05f,
                .max = 4.f,
                .format = "%.2f m",
                .on_change_value = [](float, float) { SyncSsgiSettings(); },
                .is_visible = []() { return TuningShown() && ([]() { return ssgi_enabled >= 0.5f; })(); },
            }},
            {{
                .key = "SSGIAmbientOcclusion",
                .binding = &ssgi_ao_strength,
                .default_value = 0.f,
                .can_reset = true,
                .label = "Ambient Occlusion",
                .section = "Global Illumination",
                .tooltip = "Darkens creases and contact areas on top of the game's own AO. It also dims direct light, so keep it low.\nWith Material Colors on, it darkens only the game's ambient (bounce) light, never sunlight, lamps or reflections.\nHidden while Ambient Occlusion is set to XeGTAO, which replaces the game's AO instead.",
                .min = 0.f,
                .max = 100.f,
                .format = "%.0f%%",
                .on_change_value = [](float, float) { SyncSsgiSettings(); },
                .is_visible = []() { return TuningShown() && ([]() { return ssgi_enabled >= 0.5f && ao_source < 0.5f; })(); },
            }},
            {{
                .key = "SSGITemporalSmoothing",
                .binding = &ssgi_temporal_smoothing,
                .default_value = 95.f,
                .can_reset = true,
                .label = "Temporal Smoothing",
                .section = "Global Illumination",
                .tooltip = "How much of the previous frames is kept. Higher is calmer (less shimmer) but can leave faint trails behind fast-moving objects; lower reacts faster but shimmers more.",
                .min = 0.f,
                .max = 95.f,
                .format = "%.0f%%",
                .on_change_value = [](float, float) { SyncSsgiSettings(); },
                .is_visible = []() { return TuningShown() && ([]() { return ssgi_enabled >= 0.5f; })(); },
            }},
            {{
                .key = "SSGIDenoiser",
                .binding = &ssgi_denoiser,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 1.f,
                .can_reset = true,
                .label = "GI Denoiser",
                .section = "Global Illumination",
                .tooltip = "Experimental. Standard: the temporal smoothing plus the spatial filter set by Denoise Mode. SVGF: a variance-guided filter (after Schied et al., 2017) that measures how noisy each pixel's GI still is and blurs only as much as needed, along surfaces and never across edges: calmer GI in dark rooms and at night, with contact detail kept where the GI is already clean. Costs a little more. Toggle or use Compare Split to compare; judge it in motion.",
                .labels = {"Standard", "SVGF"},
                .on_change_value = [](float, float) { SyncSsgiSettings(); },
                .is_visible = []() { return TuningShown() && ([]() { return ssgi_enabled >= 0.5f; })(); },
            }},
#ifdef DETROIT_TEST_TOOLS  // test build only (Dec 3 2026, the author: testing tools out of the release)
            {{
                .key = "SSGIDebugView",
                .binding = &ssgi_debug_view,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 0.f,
                .can_reset = true,
                .label = "Debug View",
                .section = "Global Illumination",
                .tooltip = "Shows only the bounce light or only the occlusion term, for tuning. Leave Off for normal play.\nGame Normals / Rebuilt Normals show the surface normals the GI uses (black = no game normal at that pixel).\nMaterial Colors shows the colour the bounce light uses; Material Color Source shows where it came from: green = the game's own (Material Colors on), blue = metal or unlit (no bounce), red = a guess from the lit image.\nGame Lighting Check (Material Colors on): green = the game's own light split matches the screen's brightness; red = brighter, blue = darker (dim = close); grey = unknown there.\nMaterial Flags (Material Colors on): the game's own per-pixel material flags. Green = ordinary surface (darker = wet in rain), red added = the object's display flag, blue = no opaque flag, magenta = skin, grey = none.\nScene Zones (Material Colors on): one colour per scene zone the game uses for its baked lighting.",
                .labels = {"Off", "Bounce Light Only", "Occlusion Only", "Game Normals", "Rebuilt Normals", "Normal Check",
                           "Material Colors", "Material Color Source", "Game Lighting Check", "Material Flags",
                           "Scene Zones", "Glass Show-Through"},
                .on_change_value = [](float, float) { SyncSsgiSettings(); },
                .is_visible = []() { return ssgi_enabled >= 0.5f; },
            }},
#endif  // DETROIT_TEST_TOOLS
            {{
                .key = "ContactShadows",
                .binding = &contact_shadows,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 0.f,
                .can_reset = true,
                .label = "Contact Shadows",
                .section = "Shadows and AO",
                .tooltip = "Experimental. Adds fine sun shadows where the game's shadow maps are too coarse: under shoes, between fingers, in folds of clothing, behind small objects. Bend Studio's screen-space shadows (Days Gone), traced toward the sun through the depth buffer.\nWorks only outdoors where the game has sun shadows. Runs before DLSS/FSR, so it needs Temporal Anti-Aliasing set to DLSS/FSR.",
                .labels = {"Off", "On"},
                .on_change_value = [](float, float) { SyncContactShadowSettings(); },
            }},
            {{
                .key = "ContactShadowsStatus",
                .value_type = renodx::utils::settings::SettingValueType::TEXT,
                .label = "Off",
                .section = "Shadows and AO",
                .is_visible = []() { return contact_shadows >= 0.5f; },
            }},
            {{
                .key = "ContactShadowsStrength",
                .binding = &contact_strength,
                .default_value = 100.f,
                .can_reset = true,
                .label = "Contact Shadow Strength",
                .section = "Shadows and AO",
                .tooltip = "How much of its sunlight a pixel in contact shadow loses (100% = all of it; the sky and bounce light stay). Only where the game's own shadow map lets the sun in, and less on surfaces turned away from the sun.",
                .min = 0.f,
                .max = 100.f,
                .format = "%.0f%%",
                .on_change_value = [](float, float) { SyncContactShadowSettings(); },
                .is_visible = []() { return contact_shadows >= 0.5f; },
            }},
            {{
                .key = "ContactShadowsLength",
                .binding = &contact_length,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 1.f,
                .can_reset = true,
                .label = "Contact Shadow Length",
                .section = "Shadows and AO",
                .tooltip = "How far each pixel looks toward the sun for something blocking it: Short 30, Medium 60, Long 120 pixels at render resolution. Longer reaches further and costs more.",
                .labels = {"Short", "Medium", "Long"},
                .on_change_value = [](float, float) { SyncContactShadowSettings(); },
                .is_visible = []() { return contact_shadows >= 0.5f; },
            }},
            {{
                .key = "ContactShadowsFlickerFilter",
                .binding = &contact_filter,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 1.f,
                .can_reset = true,
                .label = "Flicker Filter",
                .section = "Shadows and AO",
                .tooltip = "Smooths the contact shadows over a few frames, so their edges do not flicker from frame to frame and a shadow cannot pop in or out in a single frame. Costs a little GPU time.",
                .labels = {"Off", "On"},
                .on_change_value = [](float, float) { SyncContactShadowSettings(); },
                .is_visible = []() { return TuningShown() && ([]() { return contact_shadows >= 0.5f; })(); },
            }},
            {{
                // Dec 3 2026 (the author: "1 2 and 3"): contact_state.hpp g_lamps; Off by default.
                .key = "ContactShadowsLamps",
                .binding = &contact_lamps,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 0.f,
                .can_reset = true,
                .label = "Lamp Shadows",
                .section = "Shadows and AO",
                .tooltip = "Experimental. Contact shadows for the game's own lamps too (ceiling lights, street lights, spotlights, signs), indoors and at night as well, not just the sun. Each pixel looks up the lamps that light it in the game's own light list, the way the game's materials do, and splits the game's own direct light among them by their real colour, brightness, distance and angle. A short ray toward each of the two brightest then takes that lamp's share away where something blocks it (under a cup on a lit table, a hand near a lamp-lit wall). Lamps the game already shadows itself, and faces and hands (they have the game's own character shadows), are left to the game.\nNeeds Material Colors on (Global Illumination menu). Uses the Strength above, and the Length above up to 48 pixels (lamp contact shadows stay short). Off by default.",
                .labels = {"Off", "On"},
                .on_change_value = [](float, float) { SyncContactShadowSettings(); },
                .is_visible = []() { return contact_shadows >= 0.5f; },
            }},
            {{
                // Dec 3 2026 (the author: "Shadows before glass"): glass_copy.hpp; Off by default; turning it on needs a
                // restart (the copy's hooks are chosen at start).
                .key = "ContactShadowsBeforeGlass",
                .binding = &contact_before_glass,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 1.f,
                .can_reset = true,
                .label = "Shadows Before Glass",
                .section = "Shadows and AO",
                .tooltip = "Experimental. Keeps the contact shadows (and Lamp Shadows) off glass, holograms, smoke, sparks and the game's own reflections. The mod keeps a copy of the picture from just before the game draws its see-through things, and darkens only what the solid surfaces put in each pixel. Light that glass and the rest add on top stays as bright as the game made it. Costs one picture copy per frame.\nTurning it on needs a game restart. Off by default.",
                .labels = {"Off", "On"},
                .on_change_value = [](float, float) { SyncContactShadowSettings(); },
                .is_visible = []() { return TuningShown() && ([]() { return contact_shadows >= 0.5f; })(); },
            }},
#ifdef DETROIT_TEST_TOOLS  // test build only (Dec 3 2026, the author: testing tools out of the release)
            {{
                .key = "ContactShadowsDebugView",
                .binding = &contact_debug_view,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 0.f,
                .can_reset = true,
                .label = "Debug View",
                .section = "Shadows and AO",
                .tooltip = "Shadow Mask: the contact shadow (white = lit, black = shadowed).\nDarkening: what is actually applied, after Strength, the sun-facing test and the game's shadow map.\nEdge Mask and Wave Index: Bend's tuning views. Wave Index draws rings around the sun's position on screen.\nSun Visibility: the game's own sun shadow map (white = the sun reaches it, black = the game's shadow). With Material Colors on: green tint = the game's scene-zone data says the sun lights that area; dark red = it does not, so no contact shadow is drawn there.\nLamp Shadows: the scene in grey, tinted orange where the game's lamps light it (stronger = more of its light) and blue where a lamp contact shadow takes that light away.\nAO Bounce: the scene in grey, green where Coloured Bounce (Ambient Occlusion menu) adds light.\nGlass Layer (Shadows Before Glass): the scene in grey, cyan where glass, holograms, smoke or the game's reflections add light that the shadows now leave alone, amber where they dim the picture, green where a shadow is now kept off that light. All red-grey: no copy this frame.\nLeave Off for normal play.",
                .labels = {"Off", "Shadow Mask", "Darkening", "Edge Mask", "Wave Index", "Sun Visibility", "Lamp Shadows",
                           "AO Bounce", "Glass Layer"},
                .on_change_value = [](float, float) { SyncContactShadowSettings(); },
                .is_visible = []() { return contact_shadows >= 0.5f; },
            }},
#endif  // DETROIT_TEST_TOOLS
#endif
            {{
                .key = "AOSource",
                .binding = &ao_source,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 0.f,
                .can_reset = true,
                .label = "Ambient Occlusion",
                .section = "Shadows and AO",
                // Dec 3 2026 (review Worth 23): the old text said the handed-over AO "darkens only ambient light". It does
                // not: the game's materials apply its AO image in full to their ambient light and, scaled by S_PASS
                // _fAmbiantOcclusionDirectIntensity (0.33 in every scene probed, Nov 29), to sunlight and lamps too
                // (decompiled 0xD5A99586: mix(0, DIRECT, 1 - AO x 0.33) + mix(0, INDIRECT, 1 - AO x 1.0)). Text only.
                .tooltip = "Game HBAO: the game's own ambient occlusion.\nXeGTAO: Intel's ground-truth AO computed in its place and handed to the game's lighting, which uses it exactly like its own: in full on ambient light, and a third as strongly on sunlight and lamps (the game's own setting).\nCORTAO: a newer, physically based AO that traces 16 rays per pixel against circular occluders built from the depth buffer. It is handed to the game the same way.\nGT-VBAO: ground-truth visibility-bitmask AO with automatic occluder thickness (the same method as GI Method 1, occlusion only). Thin objects stay thin and there are no dark halos behind them, so it usually looks cleaner than XeGTAO; it costs a little more. Handed to the game the same way.\nToggle between them to compare. If something is not supported the game's AO is used and the status line says why.",
                // (RTAO moved to the "DGI Ray Tracing" window, Dec 2 pm.)
                .labels = {"Game HBAO", "XeGTAO", "CORTAO", "GT-VBAO"},
                .on_change_value = [](float, float) { SyncXegtaoSettings(); },
            }},
            {{
                .key = "AOStatus",
                .value_type = renodx::utils::settings::SettingValueType::TEXT,
                .label = "Off",
                .section = "Shadows and AO",
                .is_visible = []() { return ao_source >= 0.5f; },
            }},
#ifdef DETROIT_RT_POC
            {{
                .key = "AORtNote",
                .value_type = renodx::utils::settings::SettingValueType::TEXT,
                .label = "Ray-traced AO is on (DGI Ray Tracing window) and takes this AO's place, so these are greyed out. Your settings here are kept and count again when it is off.",
                .section = "Shadows and AO",
                .is_visible = []() { return RtReplacesAo(); },
            }},
#endif
            {{
                .key = "AOQuality",
                .binding = &ao_quality,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 2.f,
                .can_reset = true,
                .label = "AO Quality",
                .section = "Shadows and AO",
                .tooltip = "XeGTAO and GT-VBAO: directions and steps per pixel (Low 1x2, Medium 2x2, High 3x3, Ultra 9x3; GT-VBAO takes one extra step per side).\nCORTAO: depth samples per pixel (Low 4, Medium 8, High 12, Ultra 24) at native render scale. Below native it takes more on its own, where its noise shows most: twice as many at 50%, at most 32.\nHigher is less noisy before DLSS/FSR smooths it, and costs more.",
                .labels = {"Low", "Medium", "High", "Ultra"},
                .on_change_value = [](float, float) { SyncXegtaoSettings(); },
                .is_visible = []() { return ao_source >= 0.5f; },
            }},
            {{
                .key = "AORadius",
                .binding = &ao_radius,
                .default_value = 0.6f,
                .can_reset = true,
                .label = "AO Radius",
                .section = "Shadows and AO",
                .tooltip = "How far around each point occluders are searched, in metres. Larger gives broader, softer shading in corners; smaller keeps it to contact areas.",
                .min = 0.1f,
                .max = 3.f,
                .format = "%.2f m",
                .on_change_value = [](float, float) { SyncXegtaoSettings(); },
                .is_visible = []() { return ao_source >= 0.5f; },
            }},
            {{
                .key = "AOStrength",
                .binding = &ao_strength,
                .default_value = 100.f,
                .can_reset = true,
                .label = "AO Strength",
                .section = "Shadows and AO",
                .tooltip = "How dark occluded areas get. 100% is XeGTAO's default. For CORTAO, 100% is the physically based result with no extra darkening; raise it for a stronger look.",
                .min = 0.f,
                .max = 300.f,
                .format = "%.0f%%",
                .on_change_value = [](float, float) { SyncXegtaoSettings(); },
                .is_visible = []() { return ao_source >= 0.5f; },
            }},
            {{
                // Dec 2 2026 evening (the author: item 4; all features use the game's own data): detroit_ao_history.
                .key = "AOTemporalFilter",
                .binding = &ao_temporal_filter,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 1.f,
                .can_reset = true,
                .label = "Temporal Filter",
                .section = "Shadows and AO",
                .tooltip = "Experimental. Keeps each pixel's AO from the last few frames and blends it with this frame's, so the AO's noise and shimmer settle, especially while moving. Earlier frames are lined up using the game's own camera data (this frame's view and the previous one), so the AO stays put on surfaces as the camera moves; moving characters and camera cuts start fresh. May let a lower Quality look as smooth as a higher one. Off by default.",
                .labels = {"Off", "On"},
                .on_change_value = [](float, float) { SyncXegtaoSettings(); },
                .is_visible = []() { return TuningShown() && ([]() { return ao_source >= 0.5f; })(); },
            }},
#ifdef DETROIT_UPSCALER_FSR
            // (Micro-Shadows, Dec 3 2026: removed from the menu after its test. With the game's screen-space AO, which
            // does not say from which side a crease is closed, it took the light pools off the floor in front of the
            // Hostage hallway's wall-mounted floor lights. The game already shadows lights directionally itself on its
            // materials with baked self-occlusion (interp_vfSelfOcclusion0/1, 183 of 1,548 G-buffer shaders). The shader
            // code stays behind contact::g_micro_shadows, which is never set.)
            {{
                // Dec 3 2026 (Jimenez et al. 2016, GTAO multi-bounce): contact_state.hpp g_ao_bounce; Off by default.
                .key = "AOColorBounce",
                .binding = &ao_color_bounce,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 0.f,
                .can_reset = true,
                .label = "Coloured Bounce",
                .section = "Shadows and AO",
                .tooltip = "Experimental. In real life, light bounces around inside a crease before it escapes, so creases in light-coloured surfaces stay brighter than plain AO makes them, and the light that comes back takes the surface's colour (warm in a wooden corner, reddish in a brick joint). This adds that back to the game's own ambient light, using each surface's real colour and the AO the game applied there (the GTAO multi-bounce model). Dark surfaces are almost unchanged.\nNeeds Material Colors on (Global Illumination menu). Off by default.",
                .labels = {"Off", "On"},
                .on_change_value = [](float, float) { SyncContactShadowSettings(); },
            }},
#endif
            {{
                // Dec 3 2026 (the author: "Skip game's AO"; review Worth 17): xegtao_state.hpp g_skip_game_ao; Off by default;
                // turning it on needs a restart (its tile hook is chosen at start).
                .key = "AOSkipGamePasses",
                .binding = &ao_skip_game_passes,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 1.f,
                .can_reset = true,
                .label = "Skip Game AO Passes",
                .section = "Shadows and AO",
                .tooltip = "Saves GPU time. While the mod's AO replaces the game's, the game still computes its own HBAO first and throws it away. With this on, the game's HBAO and its tile pass are skipped and the mod's AO is computed in their place. Nothing else in the game reads them (checked in game). Compare Split still runs the game's AO so both halves can be shown. If the mod's AO cannot run, the game's runs as before.\nTurning it on needs a game restart. Off by default.",
                .labels = {"Off", "On"},
                .on_change_value = [](float, float) { SyncXegtaoSettings(); },
                .is_visible = []() { return TuningShown() && ([]() { return ao_source >= 0.5f; })(); },
            }},
            {{
                // Material Colors has no switch since the Dec 5 2026 menu cleanup: it is on when a feature that uses it
                // was on at start (albedo_probe::OutputEnabled). This line asks for the one restart it needs.
                .value_type = renodx::utils::settings::SettingValueType::TEXT,
                .label = "Restart the game once so Contact Shadows and Coloured Bounce can use the game's material colours.",
                .section = "Shadows and AO",
                .is_visible = []() { return (contact_shadows >= 0.5f || ao_color_bounce >= 0.5f) && !renodx::games::detroitbecomehuman::dlss::albedo_probe::OutputEnabled(); },
            }},
#ifdef DETROIT_TEST_TOOLS  // test build only (Dec 3 2026, the author: testing tools out of the release)
            {{
                .key = "AODebugView",
                .binding = &ao_debug_view,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 0.f,
                .can_reset = true,
                .label = "Debug View",
                .section = "Shadows and AO",
                .tooltip = "Raw AO skips the edge-aware denoise, so you see the noise the AO pass leaves behind in the lit scene; switch back and forth to judge what the denoise does. It does not change what the AO traces. Exaggerated AO keeps the denoise but raises the occlusion to a high power, so even faint AO darkens ambient light strongly and is easy to see; it is a diagnostic look, not a setting to play with. Leave Off for normal play.",
                .labels = {"Off", "Raw AO (no denoise)", "Exaggerated AO"},
                .on_change_value = [](float, float) { SyncXegtaoSettings(); },
                .is_visible = []() { return ao_source >= 0.5f; },
            }},
#endif  // DETROIT_TEST_TOOLS
            {{
                .key = "SSSREnabled",
                .binding = &sssr_enabled,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 0.f,
                .can_reset = true,
                .label = "FidelityFX Reflections (SSSR)",
                .section = "Reflections",
                .tooltip = "Experimental. Replaces the game's screen-space reflection ray march with AMD FidelityFX hierarchical tracing. Toggle to compare. If something is not supported the game's own reflections are used and the status line says why.",
                .labels = {"Off", "On"},
                .on_change_value = [](float, float) { SyncSssrSettings(); },
            }},
            {{
                .key = "SSSRStatus",
                .value_type = renodx::utils::settings::SettingValueType::TEXT,
                .label = "Off",
                .section = "Reflections",
                .is_visible = []() { return sssr_enabled >= 0.5f; },
            }},
#ifdef DETROIT_RT_POC
            {{
                .key = "SSSRRtNote",
                .value_type = renodx::utils::settings::SettingValueType::TEXT,
                .label = "Ray tracing is on (DGI Ray Tracing window) and its reflections replace these, so they are greyed out. Your settings here are kept and count again when it is off.",
                .section = "Reflections",
                .is_visible = []() { return RtReplacesSssr(); },
            }},
#endif
            {{
                .key = "SSSRRays",
                .binding = &sssr_rays,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 1.f,
                .can_reset = true,
                .label = "Rays Per Pixel",
                .section = "Reflections",
                .tooltip = "More rays average out the noise on rough surfaces but cost more. Pixels on reflection edges automatically get extra rays on top of this. Values above 4 are for experiments and can be slow.",
                .labels = {"1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "13", "14", "15", "16"},
                .on_change_value = [](float, float) { SyncSssrSettings(); },
                .is_visible = []() { return sssr_enabled >= 0.5f; },
            }},
            {{
                .key = "SSSRRoughnessShortcuts",
                .binding = &sssr_roughness_shortcuts,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 1.f,
                .can_reset = true,
                .label = "Roughness Shortcuts",
                .section = "Reflections",
                .tooltip = "Experimental, for more fps. Uses each surface's roughness to skip work that does not show: rough surfaces (blurry reflections) search with fewer steps and get no extra edge rays, and mirror-like surfaces trace one ray instead of two where both would land on the same pixel. Should look the same; toggle to compare the trace time in the status line. Only with Rays Per Pixel 2 for the one-ray part.",
                .labels = {"Off", "On"},
                .on_change_value = [](float, float) { SyncSssrSettings(); },
                .is_visible = []() { return TuningShown() && ([]() { return sssr_enabled >= 0.5f; })(); },
            }},
            {{
                .key = "SSSRThickness",
                .binding = &sssr_thickness,
                .default_value = 4.f,
                .can_reset = true,
                .label = "Surface Thickness",
                .section = "Reflections",
                .tooltip = "How far behind a surface a ray may pass and still count as a hit, relative to its distance. Too low leaves holes; too high smears reflections of thin objects.",
                .min = 1.f,
                .max = 100.f,
                .format = "%.0f%%",
                .on_change_value = [](float, float) { SyncSssrSettings(); },
                .is_visible = []() { return TuningShown() && ([]() { return sssr_enabled >= 0.5f; })(); },
            }},
            {{
                .key = "SSSRIterations",
                .binding = &sssr_iterations,
                .default_value = 128.f,
                .can_reset = true,
                .label = "Max Trace Steps",
                .section = "Reflections",
                .tooltip = "Upper bound on hierarchical steps per ray.",
                .min = 16.f,
                .max = 256.f,
                .format = "%.0f",
                .on_change_value = [](float, float) { SyncSssrSettings(); },
                .is_visible = []() { return TuningShown() && ([]() { return sssr_enabled >= 0.5f; })(); },
            }},
            {{
                .key = "SSSRIntensity",
                .binding = &sssr_intensity,
                .default_value = 100.f,
                .can_reset = true,
                .label = "Reflection Intensity",
                .section = "Reflections",
                .min = 0.f,
                .max = 200.f,
                .format = "%.0f%%",
                .on_change_value = [](float, float) { SyncSssrSettings(); },
                .is_visible = []() { return sssr_enabled >= 0.5f; },
            }},
            {{
                .key = "SSSRReflectUnflagged",
                .binding = &sssr_unflagged,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 1.f,
                .can_reset = true,
                .label = "Reflect Unflagged Surfaces",
                .section = "Reflections",
                .tooltip = "Experimental. Also traces reflections on surfaces the game does not mark for screen-space reflections (for example wet container roofs, which normally only get its baked cubemap). Uses a normal rebuilt from depth and an assumed smooth surface where the game gave no roughness. Toggle to compare; may add reflections where the game has none.",
                .labels = {"Off", "On"},
                .on_change_value = [](float, float) { SyncSssrSettings(); },
                .is_visible = []() { return TuningShown() && ([]() { return sssr_enabled >= 0.5f; })(); },
            }},
            {{
                .key = "SSSRUnflaggedRays",
                .binding = &sssr_unflagged_rays,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 0.f,
                .can_reset = true,
                .label = "Unflagged Rays",
                .section = "Reflections",
                .tooltip = "How many rays the surfaces from Reflect Unflagged Surfaces get. 1 traces a single ray there and counts it twice: about half the cost of those surfaces (with Cache On Unflagged Surfaces, half the cache lookups too), a little more noise that the denoiser and DLSS smooth over frames. Same as Rays Per Pixel uses your Rays Per Pixel setting there as well. The surfaces the game marks for reflections always use Rays Per Pixel.",
                .labels = {"1", "Same as Rays Per Pixel"},
                .on_change_value = [](float, float) { SyncSssrSettings(); },
                .is_visible = []() { return TuningShown() && ([]() { return sssr_enabled >= 0.5f && sssr_unflagged >= 0.5f; })(); },
            }},
            {{
                .key = "SSSRDenoiser",
                .binding = &sssr_denoiser,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 1.f,
                .can_reset = true,
                .label = "Reflection Denoiser",
                .section = "Reflections",
                .tooltip = "Experimental. Game keeps the game's own reflection filters. FidelityFX replaces the game's temporal reflection filter with the AMD FidelityFX Reflection Denoiser (reprojection, edge-aware blur and history clamping), for cleaner, steadier reflections on rough and glossy surfaces. Toggle to compare. While Compare Split is on, the game's filters are used.",
                .labels = {"Game", "FidelityFX"},
                .on_change_value = [](float, float) { SyncSssrSettings(); },
                .is_visible = []() { return TuningShown() && ([]() { return sssr_enabled >= 0.5f; })(); },
            }},
            {{
                .key = "SSSRDenoiseStatus",
                .value_type = renodx::utils::settings::SettingValueType::TEXT,
                .label = "Denoiser: game filters",
                .section = "Reflections",
                .is_visible = []() { return TuningShown() && ([]() { return sssr_enabled >= 0.5f && sssr_denoiser >= 0.5f; })(); },
            }},
            {{
                .key = "SSSRDenoiseStability",
                .binding = &sssr_denoise_stability,
                .default_value = 100.f,
                .can_reset = true,
                .label = "Denoiser Stability",
                .section = "Reflections",
                .tooltip = "How much last frame's reflection is trusted. Higher is smoother and steadier but can leave faint trails behind moving reflections; lower reacts faster but shows more noise. AMD's default is 70%.",
                .min = 0.f,
                .max = 100.f,
                .format = "%.0f%%",
                .on_change_value = [](float, float) { SyncSssrSettings(); },
                .is_visible = []() { return TuningShown() && ([]() { return sssr_enabled >= 0.5f && sssr_denoiser >= 0.5f; })(); },
            }},
            {{
                .key = "SSSRDenoiseSharpness",
                .binding = &sssr_denoise_sharpness,
                .default_value = 100.f,
                .can_reset = true,
                .label = "Denoiser Sharpness",
                .section = "Reflections",
                .tooltip = "Keeps reflections sharper: smooth, mirror-like surfaces (puddles, wet streets, polished floors) get less blur, and last frame's reflection is reused with a sharper filter everywhere. Rough surfaces keep the full denoise. 0% is AMD's filter unchanged; higher values can bring back some noise on smooth surfaces.",
                .min = 0.f,
                .max = 100.f,
                .format = "%.0f%%",
                .on_change_value = [](float, float) { SyncSssrSettings(); },
                .is_visible = []() { return TuningShown() && ([]() { return sssr_enabled >= 0.5f && sssr_denoiser >= 0.5f; })(); },
            }},
#ifdef DETROIT_TEST_TOOLS  // test build only (Dec 3 2026, the author: testing tools out of the release)
            {{
                .key = "SSSRDenoiseDebug",
                .binding = &sssr_denoise_debug,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 0.f,
                .can_reset = true,
                .label = "Denoiser Debug View",
                .section = "Reflections",
                .tooltip = "History Samples shows how many past frames each reflection is built from: black = fresh (just uncovered or rejected), white = the full history. Variance shows how noisy the denoiser thinks each pixel is. Only reflective surfaces show it. Leave Off for normal play.",
                .labels = {"Off", "History Samples", "Variance"},
                .on_change_value = [](float, float) { SyncSssrSettings(); },
                .is_visible = []() { return sssr_enabled >= 0.5f && sssr_denoiser >= 0.5f; },
            }},
            {{
                .key = "SSSRDebugView",
                .binding = &sssr_debug_view,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 0.f,
                .can_reset = true,
                .label = "Debug View",
                .section = "Reflections",
                .tooltip = "Shows hit confidence or traversal cost instead of colour. Pixel Stage shows cache fills from earlier frames in blue and from the current frame in black. Cache Only shows reflections from the reflection cache alone. Leave Off for normal play.",
                .labels = {"Off", "Hit Confidence", "Traversal Cost", "Pixel Stage", "Hit Position", "Cache Only"},
                .on_change_value = [](float, float) { SyncSssrSettings(); },
                .is_visible = []() { return sssr_enabled >= 0.5f; },
            }},
#endif  // DETROIT_TEST_TOOLS
            {{
                .value_type = renodx::utils::settings::SettingValueType::TEXT,
                .label = "Experimental: the reflection cache can cost a lot of GPU time. Turn it off first if performance drops.",
                .section = "Reflections",
                .is_visible = []() { return sssr_enabled >= 0.5f; },
            }},
            {{
                .key = "SSSRCache",
                .binding = &sssr_cache,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 0.f,
                .can_reset = true,
                .label = "Reflection Cache",
                .section = "Reflections",
                .tooltip = "Experimental. Remembers what earlier frames showed (including characters) so reflections that leave the screen or point back towards the camera still show the scene instead of the game's blurry baked cubemap. Toggle to compare.",
                .labels = {"Off", "On"},
                .on_change_value = [](float, float) { SyncSssrSettings(); },
                .is_visible = []() { return sssr_enabled >= 0.5f; },
            }},
            {{
                .key = "SSSRCacheUnflagged",
                .binding = &sssr_cache_unflagged,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 1.f,
                .can_reset = true,
                .label = "Cache On Unflagged Surfaces",
                .section = "Reflections",
                .tooltip = "Off: surfaces traced through Reflect Unflagged Surfaces keep the game's baked cubemap wherever the screen trace misses, so distant reflections such as a lit container stack on a wet roof stay. On: the reflection cache also fills those misses, which can replace the cubemap with a darker or less accurate colour.",
                .labels = {"Off", "On"},
                .on_change_value = [](float, float) { SyncSssrSettings(); },
                .is_visible = []() { return TuningShown() && ([]() { return sssr_enabled >= 0.5f && sssr_unflagged >= 0.5f && sssr_cache >= 0.5f; })(); },
            }},
            {{
                .key = "SSSRCacheStatus",
                .value_type = renodx::utils::settings::SettingValueType::TEXT,
                .label = "Cache: off",
                .section = "Reflections",
                .is_visible = []() { return sssr_enabled >= 0.5f && sssr_cache >= 0.5f; },
            }},
            {{
                .key = "SSSRCacheQuality",
                .binding = &sssr_cache_quality,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 1.f,
                .can_reset = true,
                .label = "Cache Quality",
                .section = "Reflections",
                .tooltip = "Performance: 512x512 cache, softest.\nQuality: 1024x1024 cache.\nUltra: 2048x2048 cache, sharpest; costs the most GPU time.\nVideo memory: Performance 13 MB, Quality 52 MB, Ultra 208 MB.",
                .labels = {"Performance", "Quality", "Ultra"},
                .on_change_value = [](float, float) { SyncSssrSettings(); },
                .is_visible = []() { return sssr_enabled >= 0.5f && sssr_cache >= 0.5f; },
            }},
            {{
                .key = "SSSRCacheIntensity",
                .binding = &sssr_cache_intensity,
                .default_value = 100.f,
                .can_reset = true,
                .label = "Cache Strength",
                .section = "Reflections",
                .tooltip = "How strongly cached reflections replace the game's cubemap.",
                .min = 0.f,
                .max = 100.f,
                .format = "%.0f%%",
                .on_change_value = [](float, float) { SyncSssrSettings(); },
                .is_visible = []() { return TuningShown() && ([]() { return sssr_enabled >= 0.5f && sssr_cache >= 0.5f; })(); },
            }},
            {{
                .key = "SSSRCacheSharp",
                .binding = &sssr_cache_sharp,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 1.f,
                .can_reset = true,
                .label = "Cache Filtering",
                .section = "Reflections",
                .tooltip = "Smooth: blends neighbouring cache texels (soft, hides gaps).\nSharp: reads the single nearest texel, so cached reflections are crisper but can look blocky or have small holes.",
                .labels = {"Smooth", "Sharp"},
                .on_change_value = [](float, float) { SyncSssrSettings(); },
                .is_visible = []() { return TuningShown() && ([]() { return sssr_enabled >= 0.5f && sssr_cache >= 0.5f; })(); },
            }},
            {{
                .key = "SSSRCacheLookups",
                .binding = &sssr_cache_lookups,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 1.f,
                .can_reset = true,
                .label = "Cache Lookups",
                .section = "Reflections",
                .tooltip = "Experimental, for more fps. Every Ray: each ray the screen trace cannot finish looks the cache up along its own direction. Once Per Pixel: only a pixel's first such ray looks it up and its other rays reuse that result. Looking the cache up is the most expensive part of a ray, so this can save a lot of the trace time with Rays Per Pixel 2 or more; rough cached reflections get a little less blur. Compare the trace time in the status line.",
                .labels = {"Every Ray", "Once Per Pixel"},
                .on_change_value = [](float, float) { SyncSssrSettings(); },
                .is_visible = []() { return TuningShown() && ([]() { return sssr_enabled >= 0.5f && sssr_cache >= 0.5f; })(); },
            }},
            {{
                .key = "SSSRCacheLifetime",
                .binding = &sssr_cache_lifetime,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 0.f,
                .can_reset = true,
                .label = "Cache Lifetime",
                .section = "Reflections",
                .tooltip = "Limited: what went off screen is forgotten after Cache Memory frames.\nUntil Overwritten: it is kept until that spot is seen again showing something else. Keeps the most of a room, but someone who walked away while off screen can stay in reflections until you look there again.",
                .labels = {"Limited", "Until Overwritten"},
                .on_change_value = [](float, float) { SyncSssrSettings(); },
                .is_visible = []() { return TuningShown() && ([]() { return sssr_enabled >= 0.5f && sssr_cache >= 0.5f; })(); },
            }},
            {{
                .key = "SSSRCacheMaxAge",
                .binding = &sssr_cache_max_age,
                .default_value = 300.f,
                .can_reset = true,
                .label = "Cache Memory",
                .section = "Reflections",
                .tooltip = "How many frames something that went off screen stays in the cache. Longer keeps more of the room, but moving people can leave stale reflections.",
                .min = 30.f,
                .max = 1800.f,
                .format = "%.0f frames",
                .on_change_value = [](float, float) { SyncSssrSettings(); },
                .is_visible = []() { return TuningShown() && ([]() {
                  return sssr_enabled >= 0.5f && sssr_cache >= 0.5f && sssr_cache_lifetime < 0.5f;
                })(); },
            }},
            {{
                .key = "CubemapOcclusion",
                .binding = &cubemap_occlusion,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 0.f,
                .can_reset = true,
                .label = "Cubemap Occlusion",
                .section = "Reflections",
                .tooltip = "Experimental. Where screen-space reflections find nothing, Detroit shows a baked cubemap: a picture of the surroundings taken without people, furniture or small objects. So reflections can glow where something nearby should block them: under cars, around feet, in corners and folds. On darkens the cubemap reflection there, using a short check of the depth buffer in the reflected direction. Works with or without Replace Game SSR. Toggle to compare.",
                .labels = {"Off", "On"},
            }},
            {{
                .key = "CubemapOcclusionStatus",
                .value_type = renodx::utils::settings::SettingValueType::TEXT,
                .label = "Waiting for the cubemap pass",
                .section = "Reflections",
                .is_visible = []() { return CubemapFeaturesOn(); },
            }},
            {{
                .key = "CubemapOcclusionStrength",
                .binding = &cubemap_occlusion_strength,
                .default_value = 100.f,
                .can_reset = true,
                .label = "Strength",
                .section = "Reflections",
                .tooltip = "How much of the blocked cubemap reflection is removed. 100% removes all of it.",
                .min = 0.f,
                .max = 100.f,
                .format = "%.0f%%",
                .is_visible = []() { return TuningShown() && ([]() { return cubemap_occlusion >= 0.5f; })(); },
            }},
            {{
                .key = "CubemapOcclusionRadius",
                .binding = &cubemap_occlusion_radius,
                .default_value = 1.f,
                .can_reset = true,
                .label = "Radius",
                .section = "Reflections",
                .tooltip = "How far from a surface something can be and still block its cubemap reflection, in metres. Larger also darkens reflections next to walls and big objects; smaller keeps it to contact areas. Things farther away are left to the cubemap, which already shows the room around it.",
                .min = 0.25f,
                .max = 3.f,
                .format = "%.2f m",
                .is_visible = []() { return TuningShown() && ([]() { return cubemap_occlusion >= 0.5f; })(); },
            }},
            {{
                .key = "CubemapContactHardening",
                .binding = &cubemap_contact_hardening,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 0.f,
                .can_reset = true,
                .label = "Cubemap Contact Hardening",
                .section = "Reflections",
                .tooltip = "Experimental. Detroit blurs a cubemap reflection by roughness as if every surface were standing where the cubemap was taken, usually the middle of the room. In reality a reflection gets sharper where a surface comes close to what it reflects, like a polished floor next to a wall. On picks a sharper cubemap blur level the closer a surface is to the wall it reflects, compared with the cubemap's own position. Only semi-glossy surfaces change (where the game fits the cubemap to the room); mirror-like and rough surfaces stay as they are. Toggle to compare, or use Compare Split.",
                .labels = {"Off", "On"},
            }},
            {{
                .key = "CubemapContactHardeningStrength",
                .binding = &cubemap_contact_hardening_strength,
                .default_value = 100.f,
                .can_reset = true,
                .label = "Hardening Strength",
                .section = "Reflections",
                .tooltip = "100% sharpens by the full amount the distances call for. Lower blends back toward the game's own blur.",
                .min = 0.f,
                .max = 100.f,
                .format = "%.0f%%",
                .is_visible = []() { return TuningShown() && ([]() { return cubemap_contact_hardening >= 0.5f; })(); },
            }},
#ifdef DETROIT_TEST_TOOLS  // test build only (Dec 3 2026, the author: testing tools out of the release)
            {{
                .key = "CubemapOcclusionDebugView",
                .binding = &cubemap_occlusion_debug,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 0.f,
                .can_reset = true,
                .label = "Debug View",
                .section = "Reflections",
                .tooltip = "Shows one cubemap feature at work instead of the normal cubemap reflection. Removed Light (needs Cubemap Occlusion): only the cubemap reflection that occlusion takes away, 8x brighter; black means nothing is removed. Sharpened Areas (needs Contact Hardening): the cubemap reflection in green, 8x brighter, the more the sharper it was made (full at 2 blur levels); black means unchanged. Leave Off for normal play.",
                .labels = {"Off", "Removed Light (x8)", "Sharpened Areas"},
                .is_visible = []() { return CubemapFeaturesOn(); },
            }},
#endif  // DETROIT_TEST_TOOLS
            {{
                .key = "SkinDetail",
                .binding = &skin_detail,
                .default_value = 0.f,
                .can_reset = true,
                .label = "Skin Detail",
                .section = "Skin",
                .tooltip = "Experimental. Detroit softens skin by blurring the light on it (subsurface scattering), which also blurs away pores, wrinkles and fine bumps and can look waxy. Skin Detail brings back part of the unblurred light, more in green and blue than in red, as in measured real skin, where red light spreads the furthest. 0% is the game's look. Toggle or use Compare Split to compare.",
                .min = 0.f,
                .max = 100.f,
                .format = "%.0f%%",
            }},
            {{
                .key = "SkinSoftness",
                .binding = &skin_softness,
                .default_value = 100.f,
                .can_reset = true,
                .label = "Skin Softness",
                .section = "Skin",
                .tooltip = "Experimental. How far light spreads under the skin: the width of the game's skin blur. 100% is the game's. Lower keeps faces crisper but harder; higher looks softer and more translucent.",
                .min = 25.f,
                .max = 200.f,
                .format = "%.0f%%",
            }},
            {{
                .key = "SkinShine",
                .binding = &skin_shine,
                .default_value = 100.f,
                .can_reset = true,
                .label = "Skin Shine",
                .section = "Skin",
                .tooltip = "Experimental. Strength of the highlights on skin (the light reflected by its surface). 100% is the game's. Lower for drier, matte skin; higher for oily or wet skin.",
                .min = 0.f,
                .max = 200.f,
                .format = "%.0f%%",
            }},
            {{
                .key = "SkinQuality",
                .binding = &skin_quality,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 0.f,
                .can_reset = true,
                .label = "Skin Quality",
                .section = "Skin",
                .tooltip = "Experimental. High takes twice as many samples when the game softens skin (13 instead of 7 per pass, same softness), for smoother faces with less grain and no faint double edges, most visible at low render scales. Costs a little GPU time on skin only. Default Game.",
                .labels = {"Game", "High"},
            }},
            {{
                .key = "SkinColorBleed",
                .binding = &skin_color_bleed,
                .default_value = 0.f,
                .can_reset = true,
                .label = "Skin Color Bleed",
                .section = "Skin",
                .tooltip = "Experimental. Lets part of the skin's own color spread under the surface with the light, as in real skin: lips, freckles, stubble and blush blend slightly softer and warmer at their edges. 0% is the game's look (all color stays sharp on top); 100% splits it evenly before and after the scattering. Default 0%.",
                .min = 0.f,
                .max = 100.f,
                .format = "%.0f%%",
            }},
            {{
                .key = "SkinStatus",
                .value_type = renodx::utils::settings::SettingValueType::TEXT,
                .label = "Waiting for the skin pass",
                .section = "Skin",
                .is_visible = []() { return SkinFeaturesOn(); },
            }},
            {{
                // quality_table.hpp: changes the game's own Ultra values (only Ultra).
                .key = "UltraShadows",
                .binding = &ultra_shadows,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 0.f,
                .can_reset = true,
                .label = "Shadow Resolution",
                .section = "Beyond Ultra",
                .tooltip = "Experimental. Larger shadow maps than the game's Ultra, for sharper, steadier shadows, most of all outdoors and in sunlight. Uses a lot of video memory: about +0.7 GB at 1.5x and +1.5 GB at 2x. Only with the game's Shadow Quality on Ultra. Takes effect the next time the game loads (go to the main menu, then Continue). Default Game.",
                .labels = {"Game", "1.5x", "2x"},
                .on_change_value = [](float, float) { SyncQualityTable(); },
            }},
            {{
                .key = "UltraModelDetail",
                .binding = &ultra_model,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 0.f,
                .can_reset = true,
                .label = "Model Detail Distance",
                .section = "Beyond Ultra",
                .tooltip = "Experimental. Keeps detailed models further away than the game's Ultra before it switches to simpler ones: less pop-in in streets and large rooms. Costs some GPU time in big scenes. Only with the game's Model Quality on Ultra. Takes effect the next time the game loads (go to the main menu, then Continue). Default Game.",
                .labels = {"Game", "1.5x", "2x"},
                .on_change_value = [](float, float) { SyncQualityTable(); },
            }},
            {{
                .key = "UltraTextureMemory",
                .binding = &ultra_texture,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 0.f,
                .can_reset = true,
                .label = "Texture Streaming Memory",
                .section = "Beyond Ultra",
                .tooltip = "Experimental. Video memory the game may fill with textures (its Ultra uses 2.5 GB). More keeps sharp textures loaded instead of blurry ones in big scenes. Pick at most about half of your card's memory (4 GB on an 8 GB card). Only with the game's Texture Quality on Ultra. Takes effect the next time the game loads (go to the main menu, then Continue). Default Game.",
                .labels = {"Game", "3 GB", "4 GB", "6 GB"},
                .on_change_value = [](float, float) { SyncQualityTable(); },
            }},
            {{
                .key = "UltraVolumetrics",
                .binding = &ultra_volumetric,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 0.f,
                .can_reset = true,
                .label = "Volumetric Lighting Detail",
                .section = "Beyond Ultra",
                .tooltip = "Experimental. A finer grid for light shafts and fog than the game's Ultra (cells of 6 or 4 pixels instead of 8): crisper light beams with less blockiness. Costs some GPU time and about 0.1 GB at Finest. Only with the game's Volumetric Lighting on Ultra. Takes effect the next time the game loads (go to the main menu, then Continue). Default Game.",
                .labels = {"Game", "Finer", "Finest"},
                .on_change_value = [](float, float) { SyncQualityTable(); },
            }},
            {{
                .key = "BeyondUltraStatus",
                .value_type = renodx::utils::settings::SettingValueType::TEXT,
                .label = "Off",
                .section = "Beyond Ultra",
                .is_visible = []() {
                  return ultra_shadows >= 0.5f || ultra_model >= 0.5f || ultra_texture >= 0.5f
                         || ultra_volumetric >= 0.5f;
                },
            }},
            {{
                .key = "DLSSBootstrapStatus",
                .value_type = renodx::utils::settings::SettingValueType::TEXT,
                .label = "First-run setup",
                .section = "Upscaling",
            }},
            {{
                .value_type = renodx::utils::settings::SettingValueType::TEXT,
                .label = "The targeted " DETROIT_UPSCALER_NAME " Vulkan backend is unavailable; Native TAA remains active.",
                .section = "Upscaling",
                .is_visible = []() {
                  return temporal_capture::GetStatus()
                             == temporal_capture::RuntimeStatus::kNative
                         && !embedded_hooks_active.load(std::memory_order_acquire);
                },
            }},
            {{
                .value_type = renodx::utils::settings::SettingValueType::TEXT,
                .label = "Native TAA is active. The two targeted Vulkan command hooks use direct lock-free trampolines.",
                .section = "Upscaling",
                .is_visible = []() {
                  return temporal_capture::GetStatus()
                             == temporal_capture::RuntimeStatus::kNative
                         && embedded_hooks_active.load(std::memory_order_acquire);
                },
            }},
            {{
                .value_type = renodx::utils::settings::SettingValueType::TEXT,
                .label = DETROIT_UPSCALER_NAME " is selected; waiting for a complete verified TAA dispatch. Native TAA fallback is active.",
                .section = "Upscaling",
                .is_visible = []() {
                  return temporal_capture::GetStatus()
                         == temporal_capture::RuntimeStatus::kWaitingForDispatch;
                },
            }},
            {{
                .value_type = renodx::utils::settings::SettingValueType::TEXT,
                .label = "The TAA descriptor snapshot is incomplete. Native TAA fallback is active.",
                .section = "Upscaling",
                .is_visible = []() {
                  return temporal_capture::GetStatus()
                         == temporal_capture::RuntimeStatus::kDescriptorContractIncomplete;
                },
            }},
            {{
                .value_type = renodx::utils::settings::SettingValueType::TEXT,
                .label = "Diagnostic: a complete DLSS frame reached the bridge boundary. Bridge Configure/Evaluate are intentionally disabled.",
                .section = "Upscaling",
                .is_visible = []() {
                  return temporal_capture::GetStatus()
                         == temporal_capture::RuntimeStatus::kBridgeInputReadyDiagnostic;
                },
            }},
            {{
                .value_type = renodx::utils::settings::SettingValueType::TEXT,
                .label = "TAA resources were captured, but current-frame b52/jitter, depth, motion-vector, exposure, history and UI-free-color proofs are incomplete. NGX is fail-closed and Native TAA remains active.",
                .section = "Upscaling",
                .is_visible = []() {
                  return temporal_capture::GetStatus()
                         == temporal_capture::RuntimeStatus::kTemporalContractUnverified;
                },
            }},
            {{
                .value_type = renodx::utils::settings::SettingValueType::TEXT,
                .label = "The local DLSS bridge is unavailable or rejected this frame. Native TAA fallback is active.",
                .section = "Upscaling",
                .is_visible = []() {
                  return temporal_capture::GetStatus()
                         == temporal_capture::RuntimeStatus::kBridgeFallback;
                },
            }},
            {{
                .value_type = renodx::utils::settings::SettingValueType::TEXT,
                .label = DETROIT_UPSCALER_NAME " produced a valid result for this frame.",
                .section = "Upscaling",
                .is_visible = []() {
                  return temporal_capture::GetStatus()
                         == temporal_capture::RuntimeStatus::kDlssActive;
                },
            }},
            {{
                .key = "DepthOfFieldMode",
                .binding = &dof_mode,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 2.f,
                .can_reset = true,
                .label = "Depth of Field",
                .section = "Depth of Field",
                .tooltip = "How the background and foreground blur in cutscenes looks. Vanilla: the game's own. Clean: sharper edges around people and objects. Cinematic: Clean plus fuller background blur, closer to a film camera.",
                .labels = {"Vanilla", "Clean", "Cinematic"},
                .on_change_value = [](float, float current) {
                  dof_mode = current;
                  OnDofSettingsChanged();
                },
            }},
            {{
                .value_type = renodx::utils::settings::SettingValueType::TEXT,
                .label = "Saved Retinal DOF was changed to Cinematic. Retinal remains preserved for a later targeted redesign.",
                .section = "Depth of Field",
                .is_visible = []() {
                  return retinal_mode_downgraded.load(std::memory_order_acquire);
                },
            }},
            {{
                .key = "DepthOfFieldQuality",
                .binding = &dof_quality,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 1.f,
                .can_reset = true,
                .label = "DOF Quality",
                .section = "Depth of Field",
                .tooltip = "High: smoother, cleaner blur on small out-of-focus areas, for a little more GPU time. Balanced: the game's own resolution.",
                .labels = {"Balanced", "High"},
                .is_enabled = []() { return dof_mode >= 0.5f; },
                .on_change_value = [](float, float current) { dof_quality = current; },
            }},
            {{
                .key = "DepthOfFieldFocusDistance",
                .binding = &dof_focus_distance,
                .default_value = 100.f,
                .can_reset = true,
                .label = "Focus Distance",
                .section = "Depth of Field",
                .tooltip = "Moves the focus nearer (lower) or further away (higher) than the game sets it. Not used with Vanilla.",
                .min = 0.f,
                .max = 200.f,
                .format = "%.0f%%",
                .is_enabled = []() { return dof_mode >= 0.5f; },
            }},
            {{
                .key = "DepthOfFieldBlurRadius",
                .binding = &dof_blur_radius,
                .default_value = 100.f,
                .can_reset = true,
                .label = "Blur Radius",
                .section = "Depth of Field",
                .tooltip = "How strongly out-of-focus things are blurred. 100% is the game's amount. Not used with Vanilla.",
                .min = 0.f,
                .max = 200.f,
                .format = "%.0f%%",
                .is_enabled = []() { return dof_mode >= 0.5f; },
            }},
            {{
                .key = "DepthOfFieldFarStrength",
                .binding = &dof_far_strength,
                .default_value = 100.f,
                .can_reset = true,
                .label = "Background Bokeh",
                .section = "Depth of Field",
                .tooltip = "How much of the background is blurred. 100% is the game's amount. Not used with Vanilla.",
                .min = 0.f,
                .max = 200.f,
                .format = "%.0f%%",
                .is_enabled = []() { return dof_mode >= 0.5f; },
            }},
            {{
                .key = "DepthOfFieldVanillaTransition",
                .binding = &dof_vanilla_transition,
                .default_value = 100.f,
                .can_reset = true,
                .label = "Vanilla Transition Blend",
                .section = "Depth of Field",
                .tooltip = "Blends from Clean's precise full-resolution visibility to Detroit's authored Gather coverage. The fractional R8 alpha preserved by Fill is used without spatial blur; High separately uses a full-resolution 3x3 color bridge for small CoC, while full-resolution CoC keeps focused foreground pixels outside the far layer. Clean and Vanilla ignore it.",
                .min = 0.f,
                .max = 100.f,
                .format = "%.0f%%",
                .is_enabled = []() { return dof_mode >= 1.5f; },
                .is_visible = []() { return TuningShown(); },
            }},
            {{
                .value_type = renodx::utils::settings::SettingValueType::TEXT,
                .label = "Vanilla DOF is active.",
                .section = "Depth of Field",
                .is_visible = []() { return dof_mode < 0.5f; },
            }},
            {{
                .value_type = renodx::utils::settings::SettingValueType::TEXT,
                .label = "The selected DOF style is waiting for all four supported passes. Vanilla fallback is active.",
                .section = "Depth of Field",
                .is_visible = []() {
                  const auto status = dof_runtime_controller.GetStatus();
                  return dof_mode >= 0.5f
                         && (status == dof::RuntimeStatus::kWaitingForChain
                             || status == dof::RuntimeStatus::kIncompleteChain);
                },
            }},
            {{
                .value_type = renodx::utils::settings::SettingValueType::TEXT,
                .label = "Clean Balanced is active on the complete supported DOF chain.",
                .section = "Depth of Field",
                .is_visible = []() {
                  return dof_mode >= 0.5f
                         && dof_runtime_controller.GetStatus()
                                == dof::RuntimeStatus::kActiveCleanBalanced;
                },
            }},
            {{
                .value_type = renodx::utils::settings::SettingValueType::TEXT,
                .label = "Clean High is active with the full-resolution small-CoC bridge on the complete supported DOF chain.",
                .section = "Depth of Field",
                .is_visible = []() {
                  return dof_mode >= 0.5f
                         && dof_runtime_controller.GetStatus()
                                == dof::RuntimeStatus::kActiveCleanHigh;
                },
            }},
            {{
                .value_type = renodx::utils::settings::SettingValueType::TEXT,
                .label = "Cinematic Balanced is active with authored Gather/Fill coverage and foreground bokeh at Vanilla strength.",
                .section = "Depth of Field",
                .is_visible = []() {
                  return dof_mode >= 0.5f
                         && dof_runtime_controller.GetStatus()
                                == dof::RuntimeStatus::kActiveCinematicBalanced;
                },
            }},
            {{
                .value_type = renodx::utils::settings::SettingValueType::TEXT,
                .label = "Cinematic High is active with the full-resolution small-CoC bridge, authored Gather/Fill coverage, and foreground bokeh at Vanilla strength.",
                .section = "Depth of Field",
                .is_visible = []() {
                  return dof_mode >= 0.5f
                         && dof_runtime_controller.GetStatus()
                                == dof::RuntimeStatus::kActiveCinematicHigh;
                },
            }},
            {{
                .value_type = renodx::utils::settings::SettingValueType::TEXT,
                .label = "Retinal DOF is active: Cinematic depth plus the full-resolution Watson acuity filter.",
                .section = "Depth of Field",
                .is_visible = []() {
                  const auto status = dof_runtime_controller.GetStatus();
                  return (status == dof::RuntimeStatus::kActiveRetinalBalanced
                          || status == dof::RuntimeStatus::kActiveRetinalHigh)
                         && GetRetinalRunResult()
                                == retinal::RunResult::kDispatched;
                },
            }},
            {{
                .value_type = renodx::utils::settings::SettingValueType::TEXT,
                .label = "Retinal post-filter is suspended while Render Debug is visible; Cinematic depth remains active.",
                .section = "Depth of Field",
                .is_visible = []() {
                  return dof_mode >= 2.5f
                         && GetRetinalRunResult()
                                == retinal::RunResult::kDebugOverlayActive;
                },
            }},
            {{
                .value_type = renodx::utils::settings::SettingValueType::TEXT,
                .label = "Retinal post-filter is bypassed at zero strength or sigma; Cinematic depth remains active.",
                .section = "Depth of Field",
                .is_visible = []() {
                  return dof_mode >= 2.5f
                         && GetRetinalRunResult()
                                == retinal::RunResult::kBypassedZeroEffect;
                },
            }},
            {{
                .value_type = renodx::utils::settings::SettingValueType::TEXT,
                .label = "Retinal post-filter could not validate its Vulkan composite contract; Cinematic depth remains active.",
                .section = "Depth of Field",
                .is_visible = []() {
                  const auto status = dof_runtime_controller.GetStatus();
                  const auto result = GetRetinalRunResult();
                  return (status == dof::RuntimeStatus::kActiveRetinalBalanced
                          || status == dof::RuntimeStatus::kActiveRetinalHigh)
                         && result != retinal::RunResult::kDispatched
                         && result != retinal::RunResult::kDebugOverlayActive
                         && result != retinal::RunResult::kBypassedZeroEffect;
                },
            }},
            {{
                .value_type = renodx::utils::settings::SettingValueType::CUSTOM,
                .label = "Retinal Runtime Result",
                .section = "Depth of Field",
                .on_draw = []() {
                  const auto run_text = retinal_observability::GetRunResultText(
                      GetRetinalRunResult());
                  const auto capture = GetRetinalCaptureDiagnostic();
                  const auto capture_text =
                      retinal_observability::GetCaptureResultText(
                          capture.result);
                  const auto embedded_text =
                      retinal_observability::GetEmbeddedCaptureDetailText(
                          capture.embedded_detail);
                  ImGui::TextWrapped(
                      "Retinal RunResult: %.*s",
                      static_cast<int>(run_text.size()),
                      run_text.data());
                  ImGui::TextWrapped(
                      "Retinal CaptureResult: %.*s / %.*s",
                      static_cast<int>(capture_text.size()),
                      capture_text.data(),
                      static_cast<int>(embedded_text.size()),
                      embedded_text.data());
                  return false; },
                .is_visible = []() { return dof_mode >= 2.5f; },
            }},
            {{
                .value_type = renodx::utils::settings::SettingValueType::TEXT,
                .label = "This executable or DOF shader revision is unsupported. Vanilla fallback is active.",
                .section = "Depth of Field",
                .is_visible = []() {
                  return dof_mode >= 0.5f
                         && dof_runtime_controller.GetStatus()
                                == dof::RuntimeStatus::kUnsupportedBuild;
                },
            }},
            // Motion Blur section (Dec 3 2026): effects/motion_blur_shutter.h, UpdateMotionBlurCode().
            {{
                .key = "MotionBlurShutter",
                .binding = &motion_blur_shutter,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 0.f,
                .can_reset = true,
                .label = "Motion Blur Shutter",
                .section = "Motion Blur",
                .tooltip = "How long the motion blur streaks are. Game: the game's own blur. Camera: like a real camera at the frame rate you play at. Each streak covers half of a frame's motion, so higher frame rates blur less (with frame generation on, it follows the frame rate you see). Film 24 fps: the longer blur of a cinema camera (1/48 of a second of motion), the same at any frame rate. Needs the game's Motion Blur option on. Default Game.",
                .labels = {"Game", "Camera", "Film 24 fps"},
            }},
            {{
                .key = "MotionBlurQuality",
                .binding = &motion_blur_quality,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 0.f,
                .can_reset = true,
                .label = "Motion Blur Quality",
                .section = "Motion Blur",
                .tooltip = "How the blur is made. Game: the game's own blur, made at half resolution. Improved: made at full resolution with more samples, for smoother streaks and clean edges around moving people: the background does not smear over them and no sharp outline stays around them. Costs a little more GPU time while the picture moves. Needs the game's Motion Blur option on. Default Game.",
                .labels = {"Game", "Improved"},
            }},
            {{
                .value_type = renodx::utils::settings::SettingValueType::TEXT,
                .label = "Experimental features are optional, disabled by default, and may vary by scene.",
                .section = "Experimental",
                .is_visible = []() { return false; },
            }},
#ifdef DETROIT_TEST_TOOLS  // test build only (Dec 3 2026, the author: testing tools out of the release)
            {{
                .key = "RenderDebugMode",
                .binding = &render_debug_mode,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 0.f,
                .can_reset = true,
                .label = "Render Debug Inspector",
                .section = "Render Debug",
                .tooltip = "Inline false-color inspection of verified Detroit render inputs. Off is a literal zero payload and adds no dispatches.",
                .labels = {"Off", "Single", "Dashboard"},
                .on_change_value = [](float, float current) {
                  render_debug_mode = current;
                  OnRenderDebugSettingsChanged();
                },
                .is_visible = []() { return false; },
            }},
            {{
                .key = "RenderDebugDashboard",
                .binding = &render_debug_dashboard,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 0.f,
                .can_reset = true,
                .label = "Dashboard",
                .section = "Render Debug",
                .tooltip = "Depth of Field shows the established CoC/layer diagnostic. DOF Vanilla Transition shows full-resolution CoC, the decoded blend strength, and the final authored Gather-coverage contribution.",
                .labels = {
                    "Depth of Field",
                    "Temporal AA",
                    "Scene",
                    "Lighting (Unavailable)",
                    "Retinal (Unavailable)",
                    "Custom",
                    "DOF Vanilla Transition",
                },
                .is_visible = []() { return false; },
            }},
            {{
                .key = "RenderDebugSource",
                .binding = &render_debug_single_source,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = static_cast<float>(render_debug::Source::kDofFullResolutionCoc),
                .can_reset = true,
                .label = "Source",
                .section = "Render Debug",
                .labels = render_debug_source_labels,
                .is_visible = []() { return false; },
            }},
            {{
                .key = "RenderDebugCustomSlot1",
                .binding = &render_debug_custom_slot_1,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = static_cast<float>(render_debug::Source::kDofFullResolutionCoc),
                .can_reset = true,
                .label = "Custom Left",
                .section = "Render Debug",
                .labels = render_debug_source_labels,
                .is_visible = []() { return false; },
            }},
            {{
                .key = "RenderDebugCustomSlot2",
                .binding = &render_debug_custom_slot_2,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = static_cast<float>(render_debug::Source::kTemporalDepth),
                .can_reset = true,
                .label = "Custom Center",
                .section = "Render Debug",
                .labels = render_debug_source_labels,
                .is_visible = []() { return false; },
            }},
            {{
                .key = "RenderDebugCustomSlot3",
                .binding = &render_debug_custom_slot_3,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = static_cast<float>(render_debug::Source::kSceneBeforeGrade),
                .can_reset = true,
                .label = "Custom Right",
                .section = "Render Debug",
                .labels = render_debug_source_labels,
                .is_visible = []() { return false; },
            }},
            {{
                .key = "RenderDebugChannel",
                .binding = &render_debug_channel,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 0.f,
                .can_reset = true,
                .label = "Channel",
                .section = "Render Debug",
                .labels = {"Auto", "RGB", "R", "G", "B", "Alpha", "Luminance", "Vector"},
                .is_enabled = []() { return render_debug_mode >= 0.5f; },
                .is_visible = []() { return false; },
            }},
            {{
                .key = "RenderDebugMapping",
                .binding = &render_debug_mapping,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 0.f,
                .can_reset = true,
                .label = "False-color Mapping",
                .section = "Render Debug",
                .labels = {"Auto", "Linear", "Signed", "Log2"},
                .is_enabled = []() { return render_debug_mode >= 0.5f; },
                .is_visible = []() { return false; },
            }},
            {{
                .key = "RenderDebugOpacity",
                .binding = &render_debug_opacity,
                .default_value = 100.f,
                .can_reset = true,
                .label = "Opacity",
                .section = "Render Debug",
                .min = 0.f,
                .max = 100.f,
                .format = "%.0f%%",
                .is_enabled = []() { return render_debug_mode >= 0.5f; },
                .is_visible = []() { return false; },
            }},
            {{
                .value_type = renodx::utils::settings::SettingValueType::TEXT,
                .label = "Waiting for every required inline producer in one frame; the normal image remains active.",
                .section = "Render Debug",
                .is_visible = []() { return false; },
            }},
            {{
                .value_type = renodx::utils::settings::SettingValueType::TEXT,
                .label = "The selected source is not verified for this path. Magenta checkerboard marks it as unavailable.",
                .section = "Render Debug",
                .is_visible = []() { return false; },
            }},
            {{
                .value_type = renodx::utils::settings::SettingValueType::TEXT,
                .label = "This executable revision is unsupported; Render Debug remains Off.",
                .section = "Render Debug",
                .is_visible = []() { return false; },
            }},
#endif  // DETROIT_TEST_TOOLS
            {{
                .key = "AspectRatioMode",
                .binding = &aspect_ratio_mode,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 1.f,
                .can_reset = true,
                .label = "Aspect Ratio",
                .section = "Ultrawide",
                .tooltip = "Auto (Ultrawide) fills a wide screen with the game picture and keeps menus and subtitles at their normal 16:9 size. Vanilla 16:9 keeps the black bars.",
                .labels = {"Vanilla 16:9", "Auto (Ultrawide)"},
                .on_change_value = [](float, float current) {
                  ApplyAspectRatioMode(current);
                },
            }},
            {{
                .key = "EvenMotionBlur",
                .binding = &even_motion_blur,
                .value_type = renodx::utils::settings::SettingValueType::BOOLEAN,
                .default_value = 1.f,
                .can_reset = true,
                .label = "Even Motion Blur",
                .section = "Ultrawide",
                .tooltip = "The game's motion blur counts how far things move on screen. The sides of the picture are stretched, so when the camera turns they move faster and blur first (up to about 1.4x on 21:9, 1.25x on 16:9). On measures the motion the same way across the whole screen, so the blur is even. Works at any screen shape; the middle of the screen is unchanged. Needs the game's Motion Blur option on.",
                .is_visible = []() { return TuningShown(); },
            }},
            {{
                .value_type = renodx::utils::settings::SettingValueType::TEXT,
                .label = "Ultrawide is signature-gated to the Steam (Build 12158144) and Epic Games Store builds. At 3440x1440 Auto uses a 43:18 scene and a centered 16:9-size UI.",
                .section = "Ultrawide",
            }},
#ifdef DETROIT_TEST_TOOLS  // test build only (Dec 5 2026 menu cleanup)
            {{
                .key = "ShowTuning",
                .binding = &tuning_shown,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 0.f,
                .can_reset = true,
                .label = "Show Tuning Settings",
                .section = "Test Build",
                .tooltip = "Test build only. Shows the settings the release menu hides (fixed defaults), in their usual sections.",
                .labels = {"Off", "On"},
            }},
#endif
#else
            {{
                .key = "OutputMode",
                .binding = &shader_injection.output_mode,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = OUTPUT_MODE_AUTO,
                .can_reset = true,
                .label = "Output Mode",
                .section = "Display Output",
                .tooltip = "Auto follows Detroit's native Vulkan swapchain. SDR and HDR10 select the matching shader path but do not switch Windows HDR.",
                .labels = {"Auto", "SDR", "HDR10"},
                .is_visible = []() { return TuningShown(); },
            }},
            {{
                .key = "CASMode",
                .binding = &shader_injection.cas_mode,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = CAS_MODE_RENODX,
                .can_reset = true,
                .label = "CAS",
                .section = "Sharpening",
                .tooltip = "The game's own sharpening. Vanilla: the original (it limits HDR highlights). Off: no sharpening. RenoDX Strength: HDR-safe, with the strength below.",
                .labels = {"Vanilla", "Off", "RenoDX Strength"},
                .is_visible = []() {
                  return renodx::templates::settings::current_settings_mode >= 1.f;
                },
            }},
            {{
                .key = "CASStrength",
                .binding = &shader_injection.cas_strength,
                .default_value = 100.f,
                .can_reset = true,
                .label = "CAS Strength",
                .section = "Sharpening",
                .tooltip = "How strong the game's sharpening is (with CAS set to RenoDX Strength).",
                .min = 0.f,
                .max = 100.f,
                .is_enabled = []() { return shader_injection.cas_mode == CAS_MODE_RENODX; },
                .parse = [](float value) { return value * 0.01f; },
                .is_visible = []() { return renodx::templates::settings::current_settings_mode >= 1.f; },
            }},
            {{
                .value_type = renodx::utils::settings::SettingValueType::TEXT,
                .label = "Output Mode cannot enable Windows HDR. Use SDR with Windows HDR off, or HDR10 with Windows HDR on and Auto HDR / RTX HDR off.",
                .section = "Display Output",
                .is_visible = []() {
                  return TuningShown() && renodx::templates::settings::current_settings_mode >= 1.f;
                },
            }},
#ifdef DETROIT_TEST_TOOLS  // test build only (Dec 5 2026 menu cleanup)
            {{
                .key = "ShowTuning",
                .binding = &tuning_shown,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 0.f,
                .can_reset = true,
                .label = "Show Tuning Settings",
                .section = "Test Build",
                .tooltip = "Test build only. Shows the settings the release menu hides (fixed defaults), in their usual sections.",
                .labels = {"Off", "On"},
            }},
#endif
            {{
                .value_type = renodx::utils::settings::SettingValueType::TEXT,
                .label = "Experimental HDR core for Steam Build 12158144 (Vulkan x64). Optional DLSS, DOF, motion blur, debug, and ultrawide logic lives in RenoDX Detroit Effects.",
                .section = "About",
            }},
            {{
                .value_type = renodx::utils::settings::SettingValueType::TEXT,
                .label = std::string("Build: ") + renodx::utils::date::ISO_DATE_TIME,
                .section = "About",
            }},
#endif
        }),
    });

#if defined(DETROIT_EFFECTS_ADDON) && defined(DETROIT_RT_POC)
// The RT settings window ("DGI Ray Tracing", Dec 2 pm): every RT option, in a window of its own (the author: "all RT
// options to have their own settings window"). Drawn by DrawRtSettingsWindow with RenoDX's settings code; saved
// to the same [renodx-preset1] keys.
renodx::utils::settings::Settings rt_settings =
    renodx::templates::settings::CreateSettings({
            {{
                // Read once at startup (dlss/rt_poc.cpp ModeAtStartup): ray tracing needs device
                // features that are asked for when the game creates its device. Changing it here
                // only saves it.
                .key = "RayTracing",
                .binding = &rt_enabled,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 0.f,
                .can_reset = true,
                .label = "Ray Tracing (restart game to apply)",
                .section = "Ray Tracing",
                .tooltip = "Experimental. Turns on ray tracing when the game starts: ray-traced reflections, so shiny floors and walls can show what is beside, above or behind the camera, not just what is on screen. The other ray-traced effects below (sun shadows, ambient occlusion, global illumination) can then be switched on one by one. Needs a GPU with ray tracing (RTX 20 series or newer, RX 6000 or newer); only tried on an RTX 4060 so far. Costs a lot: roughly 5 to 15 ms of GPU time per frame, CPU time, and up to about 1 GB of video memory. Known problems: an occasional flicker when scenery comes into view, blocky colours on things that are off screen, smeared streaks on curved glossy walls. Easiest to switch in the DGI launcher (Ray Tracing page), which also puts the ray-tracing version of the mod in place. Takes effect the next time the game starts. Off by default.",
                .labels = {"Off", "On"},
            }},
            {{
                .key = "RayTracingStatus",
                .value_type = renodx::utils::settings::SettingValueType::TEXT,
                .label = "Off.",
                .section = "Ray Tracing",
                .is_visible = []() { return UpdateRtStatusLabel(); },
            }},
#ifdef DETROIT_TEST_TOOLS  // test build only (Dec 3 2026, the author: testing tools out of the release)
            {{
                .key = "RtPocLabel",
                .binding = &rt_label,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 0.f,
                .can_reset = true,
                .label = "Test Label and Keys",
                .section = "Ray Tracing",
                .tooltip = "For testing. Shown: a small label at the top left with the trace time, and the test keys work: F7 takes a set of comparison pictures from where you stand (hold still about 5 seconds; F2 GI, F3 specular occlusion, F4 sun shadows and F5 AO take smaller sets), F8 cycles the reflections shown, F10 switches single parts off to find a problem, F6 limits what the rays can hit. Hidden: no label, and those keys do nothing. Default Hidden.",
                .labels = {"Hidden", "Shown"},
                .on_change_value = [](float, float) { SyncRtSettings(); },
                .is_visible = []() { return RtOptionsVisible(); },
            }},
#endif  // DETROIT_TEST_TOOLS
            {{
                .key = "RtToggleKey",
                .binding = &rt_toggle_key,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 3.f,
                .can_reset = true,
                .label = "RT On / Off Key",
                .section = "Ray Tracing",
                .tooltip = "Press to pause all ray-traced effects while playing and press again to bring them back, to compare. The settings below stay as they are. With RTAO paused, the Ambient Occlusion choice of the main window takes over. Ignored if it is the same key as the Mod / Vanilla Key or the Comparison Screenshot Key.",
                .labels = {"Off", "F9", "F11", "F12", "End", "Delete", "Insert"},
                .is_visible = []() { return RtOptionsVisible(); },
            }},
            {{
                .key = "RtPocView",
                .binding = &rt_view,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 2.f,
                .can_reset = true,
                .label = "Reflections Shown",
                .section = "Reflections",
                .tooltip = "Ray Traced is the normal choice. Game's Own shows the game's screen-space reflections (or FidelityFX SSSR when that is on) instead of ray-traced ones; RT GI, RT AO and RT shadows keep working. Split shows the game's on the left half and ray traced on the right half in the same frame. F8 cycles through the three while playing.",
                .labels = {"Game's Own", "Split (left game's, right ray traced)", "Ray Traced"},
                .on_change_value = [](float, float current) {
                  renodx::games::detroitbecomehuman::dlss::rt_poc::SetReflectionViewMode(static_cast<int>(current + 0.5f));
                },
                .is_visible = []() { return RtOptionsVisible(); },
            }},
            {{
                .key = "RtPocRays",
                .binding = &rt_rays,
                .default_value = 2.f,
                .can_reset = true,
                .label = "Rays per Pixel",
                .section = "Reflections",
                .tooltip = "How many rays are traced for each reflective pixel. More rays give cleaner, steadier reflections on rough surfaces and cost more GPU time, roughly in step with the number. Default 2.",
                .min = 2.f,
                .max = 16.f,
                .format = "%.0f",
                .on_change_value = [](float, float) { SyncRtSettings(); },
                .is_visible = []() { return RtOptionsVisible(); },
            }},
            {{
                .key = "RtPocIntensity",
                .binding = &rt_intensity,
                .default_value = 100.f,
                .can_reset = true,
                .label = "Reflection Strength",
                .section = "Reflections",
                .tooltip = "Brightness of the ray-traced reflections. 100% is the game's own level.",
                .min = 0.f,
                .max = 200.f,
                .format = "%.0f%%",
                .on_change_value = [](float, float) { SyncRtSettings(); },
                .is_visible = []() { return RtOptionsVisible(); },
            }},
            {{
                .key = "RtPocDenoise",
                .binding = &rt_denoise,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 1.f,
                .can_reset = true,
                .label = "Denoiser",
                .section = "Reflections",
                .tooltip = "Smooths the grain that a few rays per pixel leave (AMD FidelityFX reflection denoiser). Off shows the raw result through the game's own filter: grainier, a little sharper. Default On.",
                .labels = {"Off", "On"},
                .on_change_value = [](float, float) { SyncRtSettings(); },
                .is_visible = []() { return TuningShown() && ([]() { return RtOptionsVisible(); })(); },
            }},
            {{
                .key = "RtPocGhosts",
                .binding = &rt_ghosts,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 1.f,
                .can_reset = true,
                .label = "Remembered Scenery",
                .section = "Reflections",
                .tooltip = "The game only draws what the camera sees. On keeps scenery in the ray-traced scene for about 10 minutes after it leaves the view, so a floor can still reflect the ceiling while you look down. Off: only what is on screen right now can be reflected. Default On.",
                .labels = {"Off", "On"},
                .on_change_value = [](float, float) { SyncRtSettings(); },
                .is_visible = []() { return TuningShown() && ([]() { return RtOptionsVisible(); })(); },
            }},
            {{
                .key = "RtPocMemory",
                .binding = &rt_memory,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 1.f,
                .can_reset = true,
                .label = "Colour Memory",
                .section = "Reflections",
                .tooltip = "Remembers the colours surfaces had while they were on screen and uses them when a ray hits something hidden or off screen. Without it those hits have no colour and the game's own reflection shows there. The remembered colours are coarse (blocky up close) and fade after one to two minutes. Default On.",
                .labels = {"Off", "On"},
                .on_change_value = [](float, float) { SyncRtSettings(); },
                .is_visible = []() { return TuningShown() && ([]() { return RtOptionsVisible(); })(); },
            }},
            {{
                .key = "RtPocUnflagged",
                .binding = &rt_unflagged,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 1.f,
                .can_reset = true,
                .label = "Reflect on All Shiny Surfaces",
                .section = "Reflections",
                .tooltip = "On also traces reflections for smooth surfaces the game did not mark as reflective. Off keeps to the surfaces the game itself gives reflections. Default On.",
                .labels = {"Off", "On"},
                .on_change_value = [](float, float) { SyncRtSettings(); },
                .is_visible = []() { return TuningShown() && ([]() { return RtOptionsVisible(); })(); },
            }},
            {{
                // Read once at startup (dlss/rt_poc.cpp AimAtStartup: it decides a pipeline layout).
                .key = "RtPocAim",
                .binding = &rt_aim,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 0.f,
                .can_reset = true,
                .label = "Baked Reflection Images (restart game to apply)",
                .section = "Reflections",
                .tooltip = "Where a ray hits scenery that has no remembered colour, On fills in the game's own baked reflection images, aimed at the hit. They are low detail and often do not line up (dark blocks, stretched shapes), so this is Off by default: the game's normal reflection shows there instead. Takes effect the next time the game starts.",
                .labels = {"Off", "On"},
                .is_visible = []() { return TuningShown() && ([]() { return RtOptionsVisible(); })(); },
            }},
            {{
                .key = "RtPocSpecOcc",
                .binding = &rt_spec_occ,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 1.f,
                .can_reset = true,
                .label = "Specular Occlusion",
                .section = "Reflections",
                .tooltip = "Dims the game's own reflection cubemaps where a reflection ray hits something close by without a colour (a ray-traced test of what blocks the reflection). Part of the ray-traced reflection pass: needs Reflections Shown on Split or Ray Traced. Switches live.",
                .labels = {"Off", "On"},
                .on_change_value = [](float, float) { SyncRtSettings(); },
                .is_visible = []() { return TuningShown() && ([]() { return RtOptionsVisible(); })(); },
            }},
            {{
                .key = "RtPocSpecOccRadius",
                .binding = &rt_spec_occ_radius,
                .default_value = 1.5f,
                .can_reset = true,
                .label = "Specular Occlusion Range",
                .section = "Reflections",
                .tooltip = "How far (metres) a blocker may be from the surface to dim its cubemap reflection. Switches live.",
                .min = 0.2f,
                .max = 5.f,
                .format = "%.1f m",
                .is_enabled = []() { return rt_spec_occ >= 0.5f; },
                .on_change_value = [](float, float) { SyncRtSettings(); },
                .is_visible = []() { return TuningShown() && ([]() { return RtOptionsVisible(); })(); },
            }},
            {{
                .key = "RtPocShadows",
                .binding = &rt_shadows,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 0.f,
                .can_reset = true,
                .label = "Ray-Traced Sun Shadows",
                .section = "Sun Shadows",
                .tooltip = "Traces a ray toward the sun for each pixel and darkens what the game's shadow map misses (contact areas, small objects). Works on its own: Contact Shadows in the main window may stay off. Switches live.",
                .labels = {"Off", "On"},
                .on_change_value = [](float, float) { SyncRtSettings(); },
                .is_visible = []() { return RtOptionsVisible(); },
            }},
            {{
                .key = "RtPocShadowStrength",
                .binding = &rt_shadow_strength,
                .default_value = 100.f,
                .can_reset = true,
                .label = "Strength",
                .section = "Sun Shadows",
                .tooltip = "How much of the sun's light the ray-traced shadows take away. 100% is full.",
                .min = 0.f,
                .max = 100.f,
                .format = "%.0f%%",
                .is_enabled = []() { return rt_shadows >= 0.5f; },
                .on_change_value = [](float, float) { SyncRtSettings(); },
                .is_visible = []() { return RtOptionsVisible(); },
            }},
            {{
                .key = "RtPocShadowFilter",
                .binding = &rt_shadow_filter,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 1.f,
                .can_reset = true,
                .label = "Flicker Filter",
                .section = "Sun Shadows",
                .tooltip = "Keeps each pixel's shadow over the last frames (following movement with the game's motion vectors) so shadow edges stop flickering. Also smooths DGI's Contact Shadows while it is on. Off shows the raw shadow of each frame. Switches live.",
                .labels = {"Off", "On"},
                .on_change_value = [](float, float) { SyncRtSettings(); },
                .is_visible = []() { return TuningShown() && ([]() { return RtOptionsVisible(); })(); },
            }},
#ifdef DETROIT_TEST_TOOLS  // test build only (Dec 3 2026, the author: testing tools out of the release)
            {{
                .key = "RtPocShadowView",
                .binding = &rt_shadow_view,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 0.f,
                .can_reset = true,
                .label = "Debug View",
                .section = "Sun Shadows",
                .tooltip = "Shadow Mask: white = lit, black = ray-traced shadow. Darkening: how much each pixel is darkened. Sun Visibility: where the game's own shadow map lets the sun in. Leave Off for normal play.",
                .labels = {"Off", "Shadow Mask", "Darkening", "Sun Visibility"},
                .is_enabled = []() { return rt_shadows >= 0.5f; },
                .on_change_value = [](float, float) { SyncRtSettings(); },
                .is_visible = []() { return RtOptionsVisible(); },
            }},
#endif  // DETROIT_TEST_TOOLS
            {{
                .key = "RtPocAo",
                .binding = &rt_ao,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 0.f,
                .can_reset = true,
                .label = "Ray-Traced Ambient Occlusion",
                .section = "Ambient Occlusion",
                .tooltip = "Traces short rays into the ray-traced scene for ambient occlusion and hands it to the game's lighting in place of its own AO. While on it replaces whatever the Ambient Occlusion menu in the main window chose; turn it off to go back to that. Switches live.",
                .labels = {"Off", "On"},
                .on_change_value = [](float, float) { SyncRtSettings(); },
                .is_visible = []() { return RtOptionsVisible(); },
            }},
            {{
                .key = "RtPocAoStrength",
                .binding = &rt_ao_strength,
                .default_value = 100.f,
                .can_reset = true,
                .label = "Strength",
                .section = "Ambient Occlusion",
                .tooltip = "How dark occluded areas get.",
                .min = 0.f,
                .max = 200.f,
                .format = "%.0f%%",
                .is_enabled = []() { return rt_ao >= 0.5f; },
                .on_change_value = [](float, float) { SyncRtSettings(); },
                .is_visible = []() { return RtOptionsVisible(); },
            }},
            {{
                .key = "RtPocAoRadius",
                .binding = &rt_ao_radius,
                .default_value = 0.6f,
                .can_reset = true,
                .label = "Radius",
                .section = "Ambient Occlusion",
                .tooltip = "How far (metres) the AO rays look for something that blocks ambient light.",
                .min = 0.1f,
                .max = 3.f,
                .format = "%.2f m",
                .is_enabled = []() { return rt_ao >= 0.5f; },
                .on_change_value = [](float, float) { SyncRtSettings(); },
                .is_visible = []() { return RtOptionsVisible(); },
            }},
            {{
                .key = "RtPocAoHistory",
                .binding = &rt_ao_history,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 1.f,
                .can_reset = true,
                .label = "History",
                .section = "Ambient Occlusion",
                .tooltip = "On: one ray per pixel, averaged over the last frames (cheaper and calm). Off: several rays every frame, no history.",
                .labels = {"Off", "On"},
                .is_enabled = []() { return rt_ao >= 0.5f; },
                .on_change_value = [](float, float) { SyncRtSettings(); },
                .is_visible = []() { return TuningShown() && ([]() { return RtOptionsVisible(); })(); },
            }},
#ifdef DETROIT_TEST_TOOLS  // test build only (Dec 3 2026, the author: testing tools out of the release)
            {{
                .key = "RtPocAoView",
                .binding = &rt_ao_view,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 0.f,
                .can_reset = true,
                .label = "Debug View",
                .section = "Ambient Occlusion",
                .tooltip = "Raw AO skips the edge-aware smoothing; Exaggerated makes the AO easy to see; Black and White shows only the occlusion (white = open, black = blocked; needs Material Colors). Leave Off for normal play.",
                .labels = {"Off", "Raw AO", "Exaggerated AO", "Black and White AO"},
                .is_enabled = []() { return rt_ao >= 0.5f; },
                .on_change_value = [](float, float) { SyncRtSettings(); },
                .is_visible = []() { return RtOptionsVisible(); },
            }},
#endif  // DETROIT_TEST_TOOLS
            {{
                .key = "RtPocGi",
                .binding = &rt_gi,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 0.f,
                .can_reset = true,
                .label = "Ray-Traced Global Illumination",
                .section = "Global Illumination",
                .tooltip = "Bounce light from rays into the ray-traced scene. Works on its own: Global Illumination in the main window may stay off (if it is on, the ray-traced GI takes its place and uses the values below). Works with any Reflections Shown choice, Game's Own included. Switches live.",
                .labels = {"Off", "On"},
                .on_change_value = [](float, float) { SyncRtSettings(); },
                .is_visible = []() { return RtOptionsVisible(); },
            }},
            {{
                // Material Colors has no switch since the Dec 5 2026 menu cleanup: it is on when a feature that uses it
                // was on at start (albedo_probe::OutputEnabled). This line asks for the one restart it needs.
                .value_type = renodx::utils::settings::SettingValueType::TEXT,
                .label = "Restart the game once so RT GI can use the game's material colours.",
                .section = "Global Illumination",
                .is_visible = []() { return RtOptionsVisible() && rt_gi >= 0.5f && !renodx::games::detroitbecomehuman::dlss::albedo_probe::OutputEnabled(); },
            }},
            {{
                .key = "RtPocGiIntensity",
                .binding = &rt_gi_intensity,
                .default_value = 100.f,
                .can_reset = true,
                .label = "Intensity",
                .section = "Global Illumination",
                .tooltip = "How strong the bounce light is.",
                .min = 0.f,
                .max = 300.f,
                .format = "%.0f%%",
                .is_enabled = []() { return rt_gi >= 0.5f; },
                .on_change_value = [](float, float) { SyncRtSettings(); },
                .is_visible = []() { return RtOptionsVisible(); },
            }},
            {{
                .key = "RtPocGiRays",
                .binding = &rt_gi_rays,
                .default_value = 2.f,
                .can_reset = true,
                .label = "Rays per Sample (restart)",
                .section = "Global Illumination",
                .tooltip = "Rays traced for each GI sample (one sample per 2x2 pixels). More is cleaner and costs more (1 ray: about 1-2 ms on an RTX 4060). Takes effect the next time the game starts.",
                .min = 1.f,
                .max = 8.f,
                .format = "%.0f",
                .is_enabled = []() { return rt_gi >= 0.5f; },
                .on_change_value = [](float, float) { SyncRtSettings(); },
                .is_visible = []() { return RtOptionsVisible(); },
            }},
            {{
                .key = "RtPocGiDenoise",
                .binding = &rt_gi_denoise,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 0.f,
                .can_reset = true,
                .label = "Noise Filter",
                .section = "Global Illumination",
                .tooltip = "Old: the default; with the smoothing gather it gives the cleanest result. New: each pixel's history over up to the History Frames below, with evenly spread rays. Default Old. Switches live.",
                .labels = {"Old", "New"},
                .is_enabled = []() { return rt_gi >= 0.5f; },
                .on_change_value = [](float, float) { SyncRtSettings(); },
                .is_visible = []() { return TuningShown() && ([]() { return RtOptionsVisible(); })(); },
            }},
            {{
                .key = "RtPocGiFrames",
                .binding = &rt_gi_frames,
                .default_value = 64.f,
                .can_reset = true,
                .label = "History Frames",
                .section = "Global Illumination",
                .tooltip = "How many frames the noise filter averages at most. More is calmer; fewer reacts faster to moving lights.",
                .min = 4.f,
                .max = 64.f,
                .format = "%.0f",
                .is_enabled = []() { return rt_gi >= 0.5f && rt_gi_denoise >= 0.5f; },
                .on_change_value = [](float, float) { SyncRtSettings(); },
                .is_visible = []() { return TuningShown() && ([]() { return RtOptionsVisible(); })(); },
            }},
            {{
                .key = "RtPocGiSvgf",
                .binding = &rt_gi_svgf,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 1.f,
                .can_reset = true,
                .label = "SVGF Smoothing",
                .section = "Global Illumination",
                .tooltip = "A variance-guided spatial filter after the history (removes the last specks; about 0.6 ms). Switches live.",
                .labels = {"Off", "On"},
                .is_enabled = []() { return rt_gi >= 0.5f && rt_gi_denoise >= 0.5f; },
                .on_change_value = [](float, float) { SyncRtSettings(); },
                .is_visible = []() { return TuningShown() && ([]() { return RtOptionsVisible(); })(); },
            }},
            {{
                .key = "RtPocGiFade",
                .binding = &rt_gi_fade,
                .default_value = 80.f,
                .can_reset = true,
                .label = "Fade Distance",
                .section = "Global Illumination",
                .tooltip = "Bounce light fades out from half this distance (metres) to this distance. 0 = no fade.",
                .min = 0.f,
                .max = 200.f,
                .format = "%.0f m",
                .is_enabled = []() { return rt_gi >= 0.5f; },
                .on_change_value = [](float, float) { SyncRtSettings(); },
                .is_visible = []() { return TuningShown() && ([]() { return RtOptionsVisible(); })(); },
            }},
            {{
                .key = "RtPocGiBounceLimit",
                .binding = &rt_gi_bounce_limit,
                .default_value = 200.f,
                .can_reset = true,
                .label = "Bounce Limit",
                .section = "Global Illumination",
                .tooltip = "The bounce light added to a pixel may not exceed this share of the pixel's own brightness (keeps dark corners from glowing). 0 = no limit.",
                .min = 0.f,
                .max = 1000.f,
                .format = "%.0f%%",
                .is_enabled = []() { return rt_gi >= 0.5f; },
                .on_change_value = [](float, float) { SyncRtSettings(); },
                .is_visible = []() { return TuningShown() && ([]() { return RtOptionsVisible(); })(); },
            }},
            {{
                .key = "RtPocGameNormals",
                .binding = &rt_game_normals,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 1.f,
                .can_reset = true,
                .label = "Use Game Normals",
                .section = "Global Illumination",
                .tooltip = "Aims the GI rays and the sun-shadow rays with the game's own surface normals (normal maps included), with normals rebuilt from depth only where the game has none. Switches live.",
                .labels = {"Off", "On"},
                .on_change_value = [](float, float) { SyncRtSettings(); },
                .is_visible = []() { return TuningShown() && ([]() { return RtOptionsVisible(); })(); },
            }},
#ifdef DETROIT_TEST_TOOLS  // test build only (Dec 3 2026, the author: testing tools out of the release)
            {{
                .key = "RtPocGiView",
                .binding = &rt_gi_view,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 0.f,
                .can_reset = true,
                .label = "Debug View",
                .section = "Global Illumination",
                .tooltip = "Bounce Light Only: just the light the GI adds. Albedo: the surface colour the bounce uses. Albedo Source: green = the game's material colour, blue = metal (no diffuse bounce), red = an estimate. Leave Off for normal play.",
                .labels = {"Off", "Bounce Light Only", "Albedo", "Albedo Source", "Glass Show-Through"},
                .is_enabled = []() { return rt_gi >= 0.5f; },
                .on_change_value = [](float, float) { SyncRtSettings(); },
                .is_visible = []() { return RtOptionsVisible(); },
            }},
#endif  // DETROIT_TEST_TOOLS
            {{
                .key = "RtPocAlbedo",
                .binding = &rt_albedo,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 0.f,
                .can_reset = true,
                .label = "Capture Material Colours (restart)",
                .section = "Material Albedo",
                .tooltip = "Makes the game's material shaders also write each surface's own colour (albedo) into an image for the ray-traced GI, so dark materials stay dark. The first start after turning it on is slower (the game rebuilds its material shaders once). Takes effect the next time the game starts.",
                .labels = {"Off", "On"},
                .is_visible = []() { return false; },
            }},
            {{
                .key = "RtPocAlbedoUse",
                .binding = &rt_albedo_use,
                .value_type = renodx::utils::settings::SettingValueType::INTEGER,
                .default_value = 1.f,
                .can_reset = true,
                .label = "Use Material Colours",
                .section = "Material Albedo",
                .tooltip = "On: the GI uses the captured colours. Off: the older estimate from the lit image, to compare. Switches live.",
                .labels = {"Off", "On"},
                .is_enabled = []() { return rt_albedo >= 0.5f; },
                .on_change_value = [](float, float) { SyncRtSettings(); },
                .is_visible = []() { return TuningShown() && ([]() { return RtOptionsVisible(); })(); },
            }},
    });

// Draws the RT settings window with RenoDX's own settings drawing: the list pointer is pointed at the RT list for
// the call (overlays are drawn one after another on ReShade's thread), without the preset slider.
// The window always works on [renodx-preset1], where UseRtSettingsWindow loads it from (code review, Dec 2: with the
// main window on Preset #2 or #3 its changes were saved there and seemed lost after a restart; on Off the whole window
// was greyed out while RT kept running).
void DrawRtSettingsWindow(reshade::api::effect_runtime* runtime) {
  auto* main_settings = renodx::utils::settings::settings;
  const bool main_presets = renodx::utils::settings::use_presets;
  const int main_preset = renodx::utils::settings::preset_index;
  renodx::utils::settings::settings = &rt_settings;
  renodx::utils::settings::use_presets = false;
  renodx::utils::settings::preset_index = 1;
  renodx::utils::settings::OnRegisterOverlay(runtime);
  renodx::utils::settings::settings = main_settings;
  renodx::utils::settings::use_presets = main_presets;
  renodx::utils::settings::preset_index = main_preset;
  // A change made above was pushed while the preset read as #1; with the main preset on Off, RT stays off.
  if (main_preset == 0) SyncRtSettings();
}

// Loads the RT list's values from [renodx-preset1] (the main list was loaded by renodx::utils::settings::Use) and
// adds the window to ReShade's overlay.
void UseRtSettingsWindow() {
  auto* main_settings = renodx::utils::settings::settings;
  renodx::utils::settings::settings = &rt_settings;
  renodx::utils::settings::LoadSettings(renodx::utils::settings::global_name + "-preset1");
  renodx::utils::settings::settings = main_settings;
  reshade::register_overlay("DGI Ray Tracing", &DrawRtSettingsWindow);
}
#endif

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
void UpdateToggleKeys(reshade::api::swapchain* swapchain) {
  auto* runtime = tracked_effect_runtime.load(std::memory_order_acquire);
  if (runtime == nullptr || swapchain == nullptr || runtime->get_device() != swapchain->get_device()) return;
  if (runtime->get_hwnd() != nullptr && swapchain->get_hwnd() != nullptr
      && runtime->get_hwnd() != swapchain->get_hwnd()) {
    return;
  }
  const auto mod_key = ToggleKeycode(mod_toggle_key);
  if (mod_key != 0u && mod_key != CompareShotKeycode() && runtime->is_key_pressed(mod_key)) {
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
    const bool first_mod = ModEffectsOn();
    runtime->save_screenshot(
        std::format("Compare-{:02}-{}", compare_shot.pair_index, label(first_mod)).c_str());
    mod_effects = first_mod ? 0.f : 1.f;
    SyncModEffects();
    compare_shot.frames_waited = 0u;
    compare_shot.phase = 1;
    SetCompareShotStatus(std::format("Capturing pair {:02}... hold still.", compare_shot.pair_index));
    return;
  }

  if (++compare_shot.frames_waited < kCompareShotSettleFrames) return;
  runtime->save_screenshot(
      std::format("Compare-{:02}-{}", compare_shot.pair_index, label(ModEffectsOn())).c_str());
  mod_effects = compare_shot.original_mod_effects;
  SyncModEffects();
  compare_shot.phase = 0;
  SetCompareShotStatus(std::format(
      "Saved pair {:02} (Mod + Vanilla) to the ReShade screenshot folder.",
      compare_shot.pair_index));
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
    {2, false, true, true, true, true, true, true, false, true, true, true, true, true, true, true, false, true,
     "RayTracedWithCopies"},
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
}

// Ends a set (finished or cancelled): the RT pass's settings come back; the colour memory's fill
// resumes kRtCompareCacheResetDelay presents later (and after a why map DGI's reflection cache is
// cleared then).
void EndRtCompareSet(bool why_was_on) {
  namespace rt = renodx::games::detroitbecomehuman::dlss::rt_poc;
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
      std::format("Detroit RT compare: saved set {:02} (ray traced, no surface colours, with same-spot copies, no distance map, no memory, no ghosts, "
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
  frame_limiter::AfterGamePresent(
      target,
      target > 0.f && !background
          && renodx::games::detroitbecomehuman::dlss::fg_swapchain::GeneratingNow());
}
#endif

void OnPresent(
    [[maybe_unused]] reshade::api::command_queue* queue,
    reshade::api::swapchain* swapchain,
    const reshade::api::rect*,
    const reshade::api::rect*,
    uint32_t,
    const reshade::api::rect*) {
  if constexpr (kEffectsAddon) {
    // Frame generation groundwork (log only, see dlss/fg_probe.hpp).
    renodx::games::detroitbecomehuman::dlss::fg_probe::OnPresent(queue, swapchain);
#ifdef DETROIT_EFFECTS_ADDON
    renodx::games::detroitbecomehuman::dlss::defrag_alias_fix::Report();
    renodx::games::detroitbecomehuman::dlss::pipeline_disk_cache::SaveIfIdle();  // Dec 7 2026
#endif
    if (embedded_hooks_requested_at_startup
        && !bootstrap_setup_attempted.load(std::memory_order_acquire)
        && !bootstrap_setup_attempted.exchange(true, std::memory_order_acq_rel)) {
      (void)EnsureLoadFromDllMainEntry();
      embedded_dlss::RefreshDeferredStatus();
      const bool cache_valid =
          embedded_dlss::IsValidCache(initial_extension_cache);
#ifdef DETROIT_UPSCALER_FSR
      const bool fsr_selected = renodx::games::detroitbecomehuman::dlss::fsr::IsActive();
      if (fsr_selected && !embedded_dlss::WasLoadedEarly()) {
        embedded_dlss::SetRestartRequired();
        reshade::log::message(
            reshade::log::level::warning,
            "Detroit FSR: first run - restart the game once so the addon loads early.");
      }
      if (!fsr_selected && (!cache_valid || !embedded_dlss::WasLoadedEarly())) {
#else
      if (!cache_valid || !embedded_dlss::WasLoadedEarly()) {
#endif
        const auto ngx_path =
            GetModulePath(addon_module).parent_path() / L"nvngx_dlss.dll";
        if (std::filesystem::is_regular_file(ngx_path)) {
          embedded_dlss::ExtensionCache refreshed;
          if (embedded_dlss::QueryRequiredExtensionsIsolated(addon_module, &refreshed)) {
            WriteExtensionCache(refreshed);
            initial_extension_cache = std::move(refreshed);
            embedded_dlss::SetRestartRequired();
          }
        } else {
          embedded_dlss::SetNativeFallback("nvngx_dlss.dll is missing");
          reshade::log::message(
              reshade::log::level::error,
              "Detroit DLSS: nvngx_dlss.dll is missing; Native TAA fallback is active.");
        }
      }
    }
#ifdef DETROIT_UPSCALER_FSR
    {
      // Frame generation status, refreshed at most 4x a second. With FrameGeneration off
      // at startup the frame generation code reports nothing, so only a changed switch
      // ("restart") can show here.
      static thread_local std::uint64_t fg_label_tick_ms = 0u;
      const auto fg_now_ms = renodx::games::detroitbecomehuman::dlss::ssgi::NowMs();
      if (fg_now_ms - fg_label_tick_ms >= 250u) {
        fg_label_tick_ms = fg_now_ms;
        std::string label;
        const int fg_chosen = FrameGenerationChoice(frame_generation);
        // RenoDX's "Off" preset shows defaults without changing the saved setting.
        if (renodx::utils::settings::preset_index != 0
            && fg_chosen != frame_generation_at_startup) {
          label = fg_chosen == 0 ? std::string("Restart the game to turn frame generation off.")
                                 : std::format(
                                       "Restart the game to use {} frame generation.",
                                       FrameGenerationChoiceName(fg_chosen));
        } else {
          // NVIDIA DLSS (dlss/fg_streamline.hpp) or AMD FSR (dlss/fg_swapchain.hpp).
          const std::string fg_text =
              frame_generation_at_startup == 2
                  ? renodx::games::detroitbecomehuman::dlss::fg_streamline::StatusText()
                  : renodx::games::detroitbecomehuman::dlss::fg_swapchain::StatusText();
          if (!fg_text.empty()) label = "Frame generation: " + fg_text;
        }
        frame_generation_status_visible = !label.empty();
        if (auto* setting = renodx::utils::settings::FindSetting("FrameGenerationStatus");
            setting != nullptr) {
          if (setting->label != label) setting->label = std::move(label);
        }
      }
    }
    {
      namespace ssgi = renodx::games::detroitbecomehuman::dlss::ssgi;
      auto status = static_cast<ssgi::Status>(ssgi::g_status.load(std::memory_order_relaxed));
      if (ssgi_enabled >= 0.5f && temporal_capture::GetMode() == DETROIT_DLSS_MODE_NATIVE) {
        status = ssgi::Status::kWaitingForUpscaler;
      }
      // The GPU time is shown in 0.1 ms steps, refreshed at most 4x a second.
      static thread_local std::uint32_t displayed_ssgi_status = UINT32_MAX;
      static thread_local int displayed_ssgi_tenths = -1;
      static thread_local std::uint64_t ssgi_label_tick_ms = 0u;
      const auto now_ms = ssgi::NowMs();
      const float gpu_ms = ssgi::g_gpu_time_ms.load(std::memory_order_relaxed);
      const int tenths = status == ssgi::Status::kActive && gpu_ms > 0.f
                             ? static_cast<int>(gpu_ms * 10.f + 0.5f)
                             : -1;
      // CORTAO's samples per pixel (raised below native render scale); 0 = other method.
      static thread_local std::uint32_t displayed_ssgi_samples = 0u;
      const std::uint32_t gi_samples = status == ssgi::Status::kActive
                                           ? ssgi::g_cortao_samples.load(std::memory_order_relaxed)
                                           : 0u;
      const bool status_changed = displayed_ssgi_status != static_cast<std::uint32_t>(status)
                                  || gi_samples != displayed_ssgi_samples;
      if (status_changed
          || (tenths != displayed_ssgi_tenths && now_ms - ssgi_label_tick_ms >= 250u)) {
        if (auto* setting = renodx::utils::settings::FindSetting("SSGIStatus");
            setting != nullptr) {
          setting->label = tenths >= 0
                               ? std::format("{} - GPU {}.{} ms{}{}", ssgi::StatusText(status),
                                             tenths / 10, tenths % 10,
                                             ssgi::g_game_normals_active.load(std::memory_order_relaxed)
                                                 ? " - game normals"
                                                 : "",
                                             gi_samples > 0u
                                                 ? std::format(" - {} samples", gi_samples)
                                                 : std::string())
                               : std::string(ssgi::StatusText(status));
          displayed_ssgi_status = static_cast<std::uint32_t>(status);
          displayed_ssgi_samples = gi_samples;
          displayed_ssgi_tenths = tenths;
          ssgi_label_tick_ms = now_ms;
        }
      }
    }
    {
      namespace contact = renodx::games::detroitbecomehuman::dlss::contact;
      auto contact_status =
          static_cast<contact::Status>(contact::g_status.load(std::memory_order_relaxed));
      if (contact_shadows >= 0.5f && temporal_capture::GetMode() == DETROIT_DLSS_MODE_NATIVE) {
        contact_status = contact::Status::kWaitingForUpscaler;
      }
      // The GPU time is shown in 0.1 ms steps, refreshed at most 4x a second.
      static thread_local std::uint32_t displayed_contact_status = UINT32_MAX;
      static thread_local int displayed_contact_tenths = -1;
      static thread_local int displayed_contact_shadow_map = -1;
      static thread_local std::uint64_t contact_label_tick_ms = 0u;
      const auto contact_now_ms = renodx::games::detroitbecomehuman::dlss::ssgi::NowMs();
      const float contact_gpu_ms = contact::g_gpu_time_ms.load(std::memory_order_relaxed);
      const int contact_tenths =
          (contact_status == contact::Status::kActive || contact_status == contact::Status::kActiveNoSun)
                  && contact_gpu_ms > 0.f
              ? static_cast<int>(contact_gpu_ms * 10.f + 0.5f)
              : -1;
      // Whether the game's sun shadow map is in use (only shown while active).
      const int contact_shadow_map =
          contact_status == contact::Status::kActive
              ? (contact::g_shadow_map_used.load(std::memory_order_relaxed) ? 1 : 0)
              : -1;
      if (displayed_contact_status != static_cast<std::uint32_t>(contact_status)
          || contact_shadow_map != displayed_contact_shadow_map
          || (contact_tenths != displayed_contact_tenths
              && contact_now_ms - contact_label_tick_ms >= 250u)) {
        if (auto* setting = renodx::utils::settings::FindSetting("ContactShadowsStatus");
            setting != nullptr) {
          std::string text = contact::StatusText(contact_status);
          if (contact_shadow_map == 1) text += " (game shadow map in use)";
          if (contact_shadow_map == 0) text += " (game shadow map not found)";
          setting->label = contact_tenths >= 0
                               ? std::format("{} - GPU {}.{} ms", text, contact_tenths / 10,
                                             contact_tenths % 10)
                               : text;
          displayed_contact_status = static_cast<std::uint32_t>(contact_status);
          displayed_contact_tenths = contact_tenths;
          displayed_contact_shadow_map = contact_shadow_map;
          contact_label_tick_ms = contact_now_ms;
        }
      }
    }
#endif
    {
      namespace sssr = renodx::games::detroitbecomehuman::dlss::sssr;
      static thread_local std::uint64_t displayed_sssr_key = UINT64_MAX;
      const auto sssr_status = sssr::g_status.load(std::memory_order_relaxed);
      const auto sssr_reason = sssr::g_fallback_reason.load(std::memory_order_relaxed);
      const std::uint64_t key = (static_cast<std::uint64_t>(sssr_status) << 32) | sssr_reason;
      // The GPU time is shown in 0.1 ms steps, refreshed at most 4x a second.
      static thread_local int displayed_sssr_tenths = -1;
      static thread_local std::uint64_t sssr_label_tick_ms = 0u;
      const auto sssr_now_ms = renodx::games::detroitbecomehuman::dlss::ssgi::NowMs();
      const float sssr_gpu_ms = sssr::g_gpu_time_ms.load(std::memory_order_relaxed);
      const int sssr_tenths =
          sssr_status == static_cast<std::uint32_t>(sssr::Status::kActive) && sssr_gpu_ms > 0.f
              ? static_cast<int>(sssr_gpu_ms * 10.f + 0.5f)
              : -1;
      if (key != displayed_sssr_key
          || (sssr_tenths != displayed_sssr_tenths && sssr_now_ms - sssr_label_tick_ms >= 250u)) {
        if (auto* setting = renodx::utils::settings::FindSetting("SSSRStatus");
            setting != nullptr) {
          std::string text(sssr::StatusText(
              static_cast<sssr::Status>(sssr_status),
              static_cast<sssr::FallbackReason>(sssr_reason)));
          if (sssr_tenths >= 0) {
            text += std::format(" - GPU {}.{} ms", sssr_tenths / 10, sssr_tenths % 10);
            const float cache_ms = sssr::g_gpu_cache_ms.load(std::memory_order_relaxed);
            const float pyramid_ms = sssr::g_gpu_pyramid_ms.load(std::memory_order_relaxed);
            const float trace_ms = sssr::g_gpu_trace_ms.load(std::memory_order_relaxed);
            const float denoise_ms = sssr::g_gpu_denoise_ms.load(std::memory_order_relaxed);
            if (trace_ms > 0.f && denoise_ms > 0.f) {
              text += std::format(
                  " (cache {:.1f}, depth {:.1f}, trace {:.1f}, denoise {:.1f})", cache_ms,
                  pyramid_ms, trace_ms, denoise_ms);
            } else if (trace_ms > 0.f) {
              text += std::format(
                  " (cache {:.1f}, depth {:.1f}, trace {:.1f})", cache_ms, pyramid_ms, trace_ms);
            }
          }
          setting->label = std::move(text);
          displayed_sssr_key = key;
          displayed_sssr_tenths = sssr_tenths;
          sssr_label_tick_ms = sssr_now_ms;
        }
      }
      // Reflection cache: size in use, or why it is not running.
      static thread_local std::string displayed_cache_text;
      const auto cache_resolution = sssr::g_cache_active_resolution.load(std::memory_order_relaxed);
      const auto cache_layers = sssr::g_cache_active_layers.load(std::memory_order_relaxed);
      const char* cache_error = sssr::g_cache_error.load(std::memory_order_relaxed);
      std::string cache_text;
      if (sssr_status != static_cast<std::uint32_t>(sssr::Status::kActive)) {
        cache_text = "Cache: off (needs the SSSR replacement active)";
      } else if (cache_resolution == 0u) {
        cache_text = cache_error != nullptr
                         ? std::string("Cache: could not be created (") + cache_error + ")"
                         : "Cache: waiting for the camera";
      } else {
        cache_text = std::format("Cache: {}x{}, {} layer{}", cache_resolution, cache_resolution,
                                 cache_layers, cache_layers == 1u ? "" : "s");
        if (cache_error != nullptr) cache_text += " (reduced: the requested size failed)";
      }
      if (cache_text != displayed_cache_text) {
        if (auto* setting = renodx::utils::settings::FindSetting("SSSRCacheStatus");
            setting != nullptr) {
          setting->label = cache_text;
          displayed_cache_text = cache_text;
        }
      }
      // Reflection denoiser: active, or why the game's filters are in use.
      static thread_local std::uint32_t displayed_denoise_state = UINT32_MAX;
      const auto denoise_state = sssr_status == static_cast<std::uint32_t>(sssr::Status::kActive)
                                     ? sssr::g_denoise_state.load(std::memory_order_relaxed)
                                     : static_cast<std::uint32_t>(sssr::DenoiseState::kNoTrace);
      if (denoise_state != displayed_denoise_state) {
        if (auto* setting = renodx::utils::settings::FindSetting("SSSRDenoiseStatus");
            setting != nullptr) {
          setting->label = sssr::DenoiseStateText(static_cast<sssr::DenoiseState>(denoise_state));
          displayed_denoise_state = denoise_state;
        }
      }
    }
    {
      namespace xegtao = renodx::games::detroitbecomehuman::dlss::xegtao;
      static thread_local std::uint64_t displayed_ao_key = UINT64_MAX;
      auto ao_status = xegtao::g_status.load(std::memory_order_relaxed);
      const auto ao_reason = xegtao::g_fallback_reason.load(std::memory_order_relaxed);
      // No AO pass for a while (menus, loading screens): don't keep showing "Active".
      if (ao_status == static_cast<std::uint32_t>(xegtao::Status::kActive)) {
        const auto tick = xegtao::g_active_tick_ms.load(std::memory_order_relaxed);
        const auto now = renodx::games::detroitbecomehuman::dlss::ssgi::NowMs();
        if (tick == 0u || now < tick || now - tick > 500u) {
          ao_status = static_cast<std::uint32_t>(xegtao::Status::kWaitingForHbao);
        }
      } else if (ao_status == static_cast<std::uint32_t>(xegtao::Status::kOff)
                 && XegtaoOn()) {
        ao_status = static_cast<std::uint32_t>(xegtao::Status::kWaitingForHbao);
      }
      const std::uint64_t key = (static_cast<std::uint64_t>(ao_status) << 32)
                                | ao_reason;
      // The GPU time is shown in 0.1 ms steps, refreshed at most 4x a second.
      static thread_local int displayed_ao_tenths = -1;
      static thread_local std::uint64_t ao_label_tick_ms = 0u;
      const auto ao_now_ms = renodx::games::detroitbecomehuman::dlss::ssgi::NowMs();
      const float ao_gpu_ms = xegtao::g_gpu_time_ms.load(std::memory_order_relaxed);
      const int ao_tenths =
          ao_status == static_cast<std::uint32_t>(xegtao::Status::kActive) && ao_gpu_ms > 0.f
              ? static_cast<int>(ao_gpu_ms * 10.f + 0.5f)
              : -1;
      // CORTAO's samples per pixel (raised below native render scale); 0 = other method.
      static thread_local std::uint32_t displayed_ao_samples = 0u;
      const std::uint32_t ao_samples =
          ao_status == static_cast<std::uint32_t>(xegtao::Status::kActive)
              ? xegtao::g_cortao_samples.load(std::memory_order_relaxed)
              : 0u;
      if (key != displayed_ao_key || ao_samples != displayed_ao_samples
          || (ao_tenths != displayed_ao_tenths && ao_now_ms - ao_label_tick_ms >= 250u)) {
        if (auto* setting = renodx::utils::settings::FindSetting("AOStatus");
            setting != nullptr) {
          std::string text(xegtao::StatusText(
              static_cast<xegtao::Status>(ao_status),
              static_cast<xegtao::FallbackReason>(ao_reason)));
          if (ao_tenths >= 0) {
            text += std::format(" - GPU {}.{} ms", ao_tenths / 10, ao_tenths % 10);
          }
          if (ao_samples > 0u) text += std::format(" - {} samples", ao_samples);
          setting->label = std::move(text);
          displayed_ao_key = key;
          displayed_ao_samples = ao_samples;
          displayed_ao_tenths = ao_tenths;
          ao_label_tick_ms = ao_now_ms;
        }
      }
      // Total of the three effects that are running, in the Compare section.
      {
        namespace ssgi_total = renodx::games::detroitbecomehuman::dlss::ssgi;
        namespace sssr_total = renodx::games::detroitbecomehuman::dlss::sssr;
        static thread_local std::string displayed_cost_text;
        static thread_local std::uint64_t cost_label_tick_ms = 0u;
        float total_ms = 0.f;
        std::string parts;
        const auto add_part = [&](const char* name, float ms) {
          if (ms <= 0.f) return;
          total_ms += ms;
          parts += std::format("{}{} {:.1f}", parts.empty() ? "" : " + ", name, ms);
        };
        if (ssgi_total::g_status.load(std::memory_order_relaxed)
            == static_cast<std::uint32_t>(ssgi_total::Status::kActive)) {
          add_part("GI", ssgi_total::g_gpu_time_ms.load(std::memory_order_relaxed));
        }
        if (sssr_total::g_status.load(std::memory_order_relaxed)
            == static_cast<std::uint32_t>(sssr_total::Status::kActive)) {
          add_part("Reflections", sssr_total::g_gpu_time_ms.load(std::memory_order_relaxed));
        }
        if (ao_status == static_cast<std::uint32_t>(xegtao::Status::kActive)) {
          add_part("AO", ao_gpu_ms);
        }
        const std::string cost_text =
            parts.empty() ? std::string("Mod effects cost: no effect is running")
                          : std::format("Mod effects cost: {:.1f} ms ({})", total_ms, parts);
        if (cost_text != displayed_cost_text && ao_now_ms - cost_label_tick_ms >= 250u) {
          if (auto* setting = renodx::utils::settings::FindSetting("CostStatus");
              setting != nullptr) {
            setting->label = cost_text;
            displayed_cost_text = cost_text;
            cost_label_tick_ms = ao_now_ms;
          }
        }
      }
    }
    static thread_local std::uint64_t displayed_bootstrap_revision = 0u;
    const auto bootstrap_revision = embedded_dlss::GetStatusRevision();
    if (displayed_bootstrap_revision != bootstrap_revision) {
      if (auto* status =
              renodx::utils::settings::FindSetting("DLSSBootstrapStatus");
          status != nullptr) {
        status->label = embedded_hooks_requested_at_startup
                            ? embedded_dlss::GetStatusText()
                            : "Native TAA fallback: targeted " DETROIT_UPSCALER_NAME " backend not loaded.";
      }
      displayed_bootstrap_revision = bootstrap_revision;
    }
    if (!ultrawide_install_attempted.load(std::memory_order_acquire)
        && TryTrackGameSwapchain(swapchain)
        && UpdateUltrawideFromSwapchain(swapchain, false)
        && !ultrawide_install_attempted.exchange(
            true, std::memory_order_acq_rel)) {
      InstallUltrawidePatch();
    }
    UpdateRenderDebugRuntime();
    UpdateDofRuntimeMode();
    TrySaveRequestedReShadeScreenshot(swapchain);
#if defined(DETROIT_UPSCALER_FSR) && defined(DETROIT_TEST_TOOLS)
    // Frame Capture (Dec 3 2026; dlss/frame_capture.hpp): nothing runs until its key or request file asks.
    // Test build only (Dec 3 2026, the author: testing tools out of the release).
    if (auto* capture_runtime = tracked_effect_runtime.load(std::memory_order_acquire);
        capture_runtime != nullptr && swapchain != nullptr
        && capture_runtime->get_device() == swapchain->get_device()) {
      renodx::games::detroitbecomehuman::dlss::frame_capture::OnPresent(capture_runtime, swapchain);
      renodx::games::detroitbecomehuman::dlss::camera_freeze::OnPresent(capture_runtime->get_hwnd());
      // Bug watch (Dec 7 2026; dlss/bug_watch.hpp): Caps Lock marks a moment (log block + screenshot), hitches and
      // frame pacing, crash trace. Test build only.
      if (const auto mark = renodx::games::detroitbecomehuman::dlss::bug_watch::OnPresent(
              static_cast<HWND>(capture_runtime->get_hwnd()));
          mark != 0u) {
        static constexpr const char* kMarkKeys[] = {
            "FrameGeneration", "FrameLimit", "FrameLimitFps", "DLSSMode", "ResolutionScalePreset", "AspectRatioMode",
            "SSGIEnabled", "SSGIQuality", "AOSource", "SSSREnabled", "SSSRCache", "CubemapOcclusion", "ContactShadows",
            "ContactShadowsLamps", "ContactShadowsLength", "ContactShadowsStrength", "ContactShadowsFlickerFilter",
            "ContactShadowsBeforeGlass", "ContactShadowsDebugView", "SkinDetail", "DepthOfFieldMode", "RayTracing",
            "RtPocShadows", "RtPocShadowStrength", "RtPocShadowFilter", "RtPocShadowView", "RtPocAo", "RtPocGi",
            "RtPocSpecOcc", "RtPocMemory", "UltraShadows", "TextureSharpness"};
        std::string settings;
        for (const char* key : kMarkKeys) {
          char value[64] = {};
          std::size_t size = sizeof(value);
          if (reshade::get_config_value(nullptr, "renodx-preset1", key, value, &size)) {
            settings += std::format("{}{}={}", settings.empty() ? "" : " ", key, value);
          }
        }
        reshade::log::message(reshade::log::level::info,
                              std::format("Detroit bug watch: MARK {}: settings: {}", mark, settings).c_str());
        reshade::log::message(
            reshade::log::level::info,
            std::format("Detroit bug watch: MARK {}: video memory {}", mark,
                        renodx::games::detroitbecomehuman::dlss::fg_swapchain::VideoMemoryText())
                .c_str());
        capture_runtime->save_screenshot(std::format("MARK-{:02}", mark).c_str());
      }
    }
    // Cut Pictures (Dec 4 2026 night; dlss/cut_pictures.hpp): off unless dgi-refl-test.txt says "cutpics=1".
    renodx::games::detroitbecomehuman::dlss::cut_pictures::OnPresent(queue, swapchain);
    // While a recording runs the game slows to ~4 frames a second: the GI / reflection / camera "too old" limits
    // stretch 8x meanwhile, so the recording sees the effects as they play (sssr_state.hpp GapLimitMs).
    renodx::games::detroitbecomehuman::dlss::sssr::g_slow_capture.store(
        renodx::games::detroitbecomehuman::dlss::frame_capture::g_state.load(std::memory_order_relaxed) != 0,
        std::memory_order_relaxed);
#endif
    UpdateToggleKeys(swapchain);
    UpdateCompareShot(swapchain);
#if defined(DETROIT_EFFECTS_ADDON) && defined(DETROIT_RT_POC) && defined(DETROIT_TEST_TOOLS)
    UpdateCompareSweep(swapchain);  // Shift + F9 / dgi-compare-test.txt (test build)
#endif
#ifdef DETROIT_RT_POC
    UpdateRtCompareShot(swapchain);
    UpdateAoCompareShot(swapchain);
    UpdateShadowCompareShot(swapchain);
    UpdateSpecOccCompareShot(swapchain);
    UpdateGiCompareShot(swapchain);
#endif
  } else {
    if (TryTrackGameSwapchain(swapchain)) {
      (void)UpdateUltrawideFromSwapchain(swapchain, false);
    }
    const auto color_space = swapchain->get_color_space();
    shader_injection.output_is_hdr =
        IsHdrOutputColorSpace(color_space) ? 1.f : 0.f;
    if (peak_brightness::ParseSource(peak_brightness_source)
        != peak_brightness::Source::kManual) {
      UpdatePeakBrightness(swapchain, false);
    }
    shader_injection.ui_path_active =
        ui_path_seen.load(std::memory_order_relaxed) ? 1.f : 0.f;
  }
  // The carrier bit describes the frame that just finished. Clear all
  // transient flags so a video/loading frame without the scene composite
  // falls back to Detroit's native BT.709 intermediate.
  shader_injection.runtime_flags = static_cast<float>(GrainRuntimeBits());
#ifndef DETROIT_EFFECTS_ADDON
  shader_injection.runtime_flags =
      static_cast<float>(GrainRuntimeBits() | BloomDebugBits());
  shader_injection.dof_runtime_mode = static_cast<float>(BloomRuntimeCode());
#ifdef DETROIT_TEST_TOOLS
  PollLookTestFile();
#endif
  shader_injection.psychov17_bleaching = static_cast<float>(SceneLookCode());
  shader_injection.psychov17_hue_restore = static_cast<float>(LightLookCode());
  shader_injection.psychov22_compression = SceneExposureForLooks();
#else
  shader_injection.runtime_flags =
      static_cast<float>(GrainRuntimeBits() | EvenMotionBlurBits());
  // Motion Blur Shutter / Quality (Dec 3 2026): the rendered frame time, then the code in psychov17_bleaching
  // (the packing is above UpdateMotionBlurCode). 0 with both settings at Game.
  const bool game_present = TryTrackGameSwapchain(swapchain);
  if (game_present) MeasureMotionBlurFrameTime();
#ifdef DETROIT_TEST_TOOLS
  PollMotionBlurTestFile();
#ifdef DETROIT_RT_POC
  PollGiTestFile();
  PollReflTestFile();
  PollPerfSweepFile();
  if (game_present) PerfSweepOnPresent();
#endif
#endif
  shader_injection.psychov17_bleaching = static_cast<float>(UpdateMotionBlurCode());
  {
    const std::uint32_t code = CubemapOcclusionCode();
    const std::uint32_t hardening_code = CubemapHardeningCode();
    shader_injection.psychov22_compression = static_cast<float>(code);
    shader_injection.psychov17_hue_restore = static_cast<float>(hardening_code);
    cubemap_occlusion_replace.store(code != 0u, std::memory_order_relaxed);
    static thread_local int displayed_cubemap_state = -1;
    int state = 0;  // 0 waiting, 1 active, 2 vanilla compare
    if (!ModEffectsOn()) {
      state = 2;
    } else if (code != 0u) {
      const auto last = cubemap_occlusion_last_replace_ms.load(std::memory_order_relaxed);
      const auto now = renodx::games::detroitbecomehuman::dlss::sssr::SteadyNowMs();
      state = (last != 0u && now >= last && now - last <= 1000u) ? 1 : 0;
    }
    if (CubemapFeaturesOn() && state != displayed_cubemap_state) {
      if (auto* setting = renodx::utils::settings::FindSetting("CubemapOcclusionStatus");
          setting != nullptr) {
        setting->label = state == 1   ? "Active"
                         : state == 2 ? "Off while DGI Effects is set to Vanilla"
                                      : "Waiting for the cubemap pass (it runs where the game shows cubemap reflections)";
        displayed_cubemap_state = state;
      }
    }
  }
  {
    const std::uint32_t skin_code = SkinCode();
    shader_injection.psychov_cone_response = static_cast<float>(skin_code);
    shader_injection.psychov_exposure_match = static_cast<float>(SkinShineCode());
    skin_replace.store(skin_code != 0u, std::memory_order_relaxed);
    static thread_local int displayed_skin_state = -1;
    int state = 0;  // 0 waiting, 1 active, 2 vanilla compare
    if (!ModEffectsOn()) {
      state = 2;
    } else if (skin_code != 0u) {
      const auto last = skin_last_replace_ms.load(std::memory_order_relaxed);
      const auto now = renodx::games::detroitbecomehuman::dlss::sssr::SteadyNowMs();
      state = (last != 0u && now >= last && now - last <= 1000u) ? 1 : 0;
    }
    if (SkinFeaturesOn() && state != displayed_skin_state) {
      if (auto* setting = renodx::utils::settings::FindSetting("SkinStatus");
          setting != nullptr) {
        setting->label = state == 1   ? "Active"
                         : state == 2 ? "Off while DGI Effects is set to Vanilla"
                                      : "Waiting for the skin pass (it runs while a face or hands are on screen)";
        displayed_skin_state = state;
      }
    }
  }
  {
    // Beyond Ultra status (quality_table.hpp), refreshed about twice a second.
    static thread_local std::uint64_t next_status_ms = 0u;
    const auto now = renodx::games::detroitbecomehuman::dlss::sssr::SteadyNowMs();
    if (now >= next_status_ms) {
      next_status_ms = now + 500u;
      if (auto* setting = renodx::utils::settings::FindSetting("BeyondUltraStatus"); setting != nullptr) {
        auto text = renodx::games::detroitbecomehuman::quality_table::StatusText();
        if (setting->label != text) setting->label = std::move(text);
      }
    }
  }
#endif
}

}  // namespace

#ifdef DETROIT_EFFECTS_ADDON
extern "C" __declspec(dllexport) constexpr const char* NAME =
    "RenoDX Detroit Effects";
extern "C" __declspec(dllexport) constexpr const char* DESCRIPTION =
    "Optional non-HDR effects for RenoDX Detroit (Vulkan, experimental)";
// For the core add-on's Night Vision look (Dec 3 2026): the game's scene exposure from this
// add-on's camera capture, or 0 when it has not been read in the last 2 s (loading, menus).
extern "C" __declspec(dllexport) float DgiSceneExposure() {
  namespace ssgi = renodx::games::detroitbecomehuman::dlss::ssgi;
  const std::uint64_t tick = ssgi::g_camera_tick_ms.load(std::memory_order_acquire);
  const std::uint64_t now = ssgi::NowMs();
  if (tick == 0u || now < tick || now - tick > ssgi::kCameraMaxAgeMs) return 0.f;
  return ssgi::g_scene_exposure.load(std::memory_order_relaxed);
}
// For the core add-on (Dec 3 2026): whether DGI's effects are on (Mod) or off (Vanilla: the Mod / Vanilla switch or
// key, Preset Off), so its looks, bloom and film grain follow the same switch.
extern "C" __declspec(dllexport) bool DgiModEffectsOn() { return ModEffectsOn(); }
#else
extern "C" __declspec(dllexport) constexpr const char* NAME = "RenoDX";
extern "C" __declspec(dllexport) constexpr const char* DESCRIPTION =
    "RenoDX HDR for Detroit: Become Human (Vulkan, experimental)";
#endif

#ifdef DETROIT_RT_POC
// Greys the main window's settings that ray tracing replaces while it runs (RtReplacesSssr and the others above).
// Their values stay as set and count again when ray tracing is off. Material Colors (SSGIGameAlbedo), Coloured
// Bounce and Skip Game AO keep working with it, so they are left alone.
void GreyOutWhatRtReplaces() {
  for (auto* setting : settings) {
    if (setting == nullptr) continue;
    if (setting->value_type == renodx::utils::settings::SettingValueType::TEXT) continue;
    const std::string& key = setting->key;
    bool (*replaced)() = nullptr;
    if (key.starts_with("SSSR")) {
      replaced = &RtReplacesSssr;
    } else if (key.starts_with("SSGI") && key != "SSGIGameAlbedo") {
      replaced = &RtReplacesSsgi;
    } else if (key == "AOSource" || key == "AOQuality" || key == "AORadius" || key == "AOStrength"
               || key == "AOTemporalFilter") {
      replaced = &RtReplacesAo;
    }
    if (replaced == nullptr) continue;
    auto previous = setting->is_enabled;
    setting->is_enabled = [previous, replaced]() { return !replaced() && (previous == nullptr || previous()); };
  }
}
#endif

bool AttachAddon(HMODULE h_module) {
  // Both modules publish callback addresses that remain valid until process
  // teardown. Pin before registering either add-on with ReShade.
  HMODULE pinned_module = nullptr;
  if (!GetModuleHandleExW(
          GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS
              | GET_MODULE_HANDLE_EX_FLAG_PIN,
          reinterpret_cast<LPCWSTR>(&AttachAddon),
          &pinned_module)) {
    return false;
  }
  if (addon_attached.exchange(true, std::memory_order_acq_rel)) return true;
  addon_module = h_module;
  DisableThreadLibraryCalls(h_module);
  if (!reshade::register_addon(h_module)) {
    addon_attached.store(false, std::memory_order_release);
    return false;
  }
  // register_addon initializes ReShade's cached handle for this module. No
  // other ReShade API (including config access) is valid before this point.
  (void)addon_shared.RegisterModule();
  if (addon_shared.data == nullptr) {
    addon_attached.store(false, std::memory_order_release);
    return false;
  }
  renodx::mods::shader::allow_multiple_push_constants = true;
  renodx::mods::shader::force_pipeline_cloning = true;
#ifdef DETROIT_EFFECTS_ADDON
  // The contact pass's 10-second check line (adapter_runtime.cpp has no ReShade log of its own; Dec 2 2026).
  renodx::games::detroitbecomehuman::dlss::contact::g_log_hook = [](const char* text) {
    reshade::log::message(reshade::log::level::info, text);
  };
#endif

#ifdef DETROIT_EFFECTS_ADDON
  // Ultrawide menu crash fix (Dec 3 2026, all builds): the game's memory tidy-up leaves its shared render targets in
  // place (dlss/defrag_alias_fix.hpp). Patched here, before the game draws its first frame.
  (void)renodx::games::detroitbecomehuman::dlss::defrag_alias_fix::Install();
  // Ultrawide reticle fix (Dec 6 2026, all builds): the clue scan reticle and lock frames follow the widened HUD.
  reticle_fix::Install();
#ifdef DETROIT_TEST_TOOLS
  // Aim tests 3 and 4 (Dec 6 2026, Epic build, test build only): log the game's "Get screen position" against the
  // render camera, and its points at each ReShade screenshot.
  screen_probe::Install();
#endif
  {
    float uncap = 0.f;
    (void)reshade::get_config_value(nullptr, "renodx-preset1", "UncapFps", uncap);
    if (uncap >= 0.5f) ApplyUncapFps();
    float scale_choice = 0.f;
    (void)reshade::get_config_value(
        nullptr, "renodx-preset1", "ResolutionScalePreset", scale_choice);
    ApplyResolutionScaleOverride(static_cast<int>(scale_choice + 0.5f));
#ifdef DETROIT_UPSCALER_FSR
    // The same key and test as the Vulkan layer's startup read, so the overlay can tell
    // when the switch was changed this session (a restart applies it).
    float frame_generation_choice = 0.f;
    (void)reshade::get_config_value(
        nullptr, "renodx-preset1", "FrameGeneration", frame_generation_choice);
    frame_generation_at_startup = FrameGenerationChoice(frame_generation_choice);
    // Texture Sharpness (Dec 3 2026): only with DLSS / FSR as the anti-aliasing at start; the render scale is the
    // game's RESOLUTION_SCALING as it starts with it (after the override above).
    {
      float sharpness = 0.f;
      float aa_choice = static_cast<float>(DETROIT_DLSS_MODE_DLAA);
      (void)reshade::get_config_value(nullptr, "renodx-preset1", "TextureSharpness", sharpness);
      (void)reshade::get_config_value(nullptr, "renodx-preset1", "DLSSMode", aa_choice);
      const int sharpness_mode = std::clamp(static_cast<int>(sharpness + 0.5f), 0, 2);
      // Camera Freeze (Dec 3 2026; test tool): its hook only when switched on at start. Test build only.
#ifdef DETROIT_TEST_TOOLS
      {
        float freeze = 0.f;
        (void)reshade::get_config_value(nullptr, "renodx-preset1", "CameraFreeze", freeze);
        if (freeze >= 0.5f) (void)renodx::games::detroitbecomehuman::dlss::camera_freeze::Install();
      }
#endif
      // Jitter Pattern (Dec 3 2026): the same conditions; patched before the game draws its first frame.
      float pattern = 0.f;
      (void)reshade::get_config_value(nullptr, "renodx-preset1", "JitterPattern", pattern);
      if (pattern >= 0.5f && aa_choice >= 0.5f) {
        float render_scale = 1.f;
        if (!ReadGraphicsOptionNumber("RESOLUTION_SCALING", &render_scale)) render_scale = 1.f;
        (void)renodx::games::detroitbecomehuman::dlss::jitter_patch::Install(render_scale);
      }
      if (sharpness_mode != 0 && aa_choice >= 0.5f) {
        float render_scale = 0.f;
        if (ReadGraphicsOptionNumber("RESOLUTION_SCALING", &render_scale)) {
          renodx::games::detroitbecomehuman::dlss::texture_bias::Use(
              renodx::games::detroitbecomehuman::dlss::texture_bias::BiasFor(render_scale, sharpness_mode),
              render_scale, sharpness_mode);
        } else {
          reshade::log::message(reshade::log::level::warning,
                                "Detroit texture sharpness: the game's RESOLUTION_SCALING could not be read; off.");
        }
      }
    }
#endif
  }
  initial_extension_cache = ReadExtensionCache();
  embedded_hooks_requested_at_startup = ReadStartupEmbeddedHookRequest();
  if (embedded_hooks_requested_at_startup) {
    embedded_hooks_active.store(
        embedded_dlss::AttachEarlyHooks(
            h_module,
            initial_extension_cache,
            true),
        std::memory_order_release);
  } else {
    reshade::log::message(
        reshade::log::level::info,
        "Detroit DLAA/Retinal: lightweight Vulkan backend is not loaded; Native TAA remains active.");
  }
  renodx::games::detroitbecomehuman::dlss_bridge_client::client.SetApiProvider(
      &embedded_dlss::GetApi);
  renodx::utils::settings::on_preset_changed_callbacks.emplace_back(
      &OnAspectRatioModeChanged);
  renodx::utils::settings::on_preset_changed_callbacks.emplace_back(
      &OnDlssModeChanged);
  renodx::utils::settings::on_preset_changed_callbacks.emplace_back(
      &OnDofSettingsChanged);
  renodx::utils::settings::on_preset_changed_callbacks.emplace_back(
      &OnExperimentalMotionBlurSettingsChanged);
  renodx::utils::settings::on_preset_changed_callbacks.emplace_back(
      &OnRenderDebugSettingsChanged);
  renodx::utils::settings::on_preset_changed_callbacks.emplace_back(
      &SyncDlaaSharpening);
#ifdef DETROIT_UPSCALER_FSR
  renodx::utils::settings::on_preset_changed_callbacks.emplace_back(&SyncFsrTuning);
#endif
  renodx::utils::settings::on_preset_changed_callbacks.emplace_back(&SyncModEffects);
  reshade::register_event<reshade::addon_event::init_swapchain>(OnInitSwapchain);
  reshade::register_event<reshade::addon_event::destroy_swapchain>(OnDestroySwapchain);
  reshade::register_event<reshade::addon_event::init_effect_runtime>(OnInitEffectRuntime);
  reshade::register_event<reshade::addon_event::destroy_effect_runtime>(OnDestroyEffectRuntime);
  reshade::register_event<reshade::addon_event::destroy_device>(OnDestroyDevice);
  reshade::register_event<reshade::addon_event::present>(OnPresent);
#ifdef DETROIT_UPSCALER_FSR
  reshade::register_event<reshade::addon_event::finish_present>(OnFinishPresent);
#endif
#ifdef DETROIT_UPSCALER_FSR
  // Only with frame generation chosen at startup (Dec 2 2026 code review: it was registered
  // with FrameGeneration off too; the release rule is that nothing new is hooked then). The
  // log-only fg_probe it also feeds is off for release.
  if (frame_generation_at_startup != 0) {
    reshade::register_event<reshade::addon_event::execute_command_list>(
        OnFrameGenerationProbeSubmit);
  }
#endif
  MigrateDlssModeSettings();
  MigrateRetinalDofSettings();
#ifdef DETROIT_RT_POC
  GreyOutWhatRtReplaces();
#endif
  renodx::utils::settings::Use(
      DLL_PROCESS_ATTACH, &settings, &OnPresetOff);
  temporal_capture::Use(DLL_PROCESS_ATTACH);
#ifdef DETROIT_EFFECTS_ADDON
  ssr_capture::Use(DLL_PROCESS_ATTACH);
  ao_capture::Use(DLL_PROCESS_ATTACH);
#ifdef DETROIT_TEST_TOOLS
  // Test build only (Dec 3 2026): the cubemap probe (its log is off; it still watched every resource) and the
  // surface capture (inactive unless DGI-surface-capture.enable sits next to the game exe).
  renodx::games::detroitbecomehuman::cubemap_probe::Use(DLL_PROCESS_ATTACH);
  renodx::games::detroitbecomehuman::surface_capture::Use(DLL_PROCESS_ATTACH);
#endif
#ifdef DETROIT_RT_POC
  // Ray-tracing proof of concept (research build only; needs RtPoc=1).
#if defined(DETROIT_UPSCALER_FSR) && defined(DETROIT_TEST_TOOLS)
  // Pipeline timing (Dec 7 2026, test builds; dlss/bug_watch.hpp): the game's pipeline calls through ReShade.
  reshade::register_event<reshade::addon_event::create_pipeline>(
      [](reshade::api::device*, reshade::api::pipeline_layout, uint32_t, const reshade::api::pipeline_subobject*) {
        renodx::games::detroitbecomehuman::dlss::bug_watch::NotePipelineCreateEvent();
        return false;
      });
  reshade::register_event<reshade::addon_event::init_pipeline>(
      [](reshade::api::device*, reshade::api::pipeline_layout, uint32_t, const reshade::api::pipeline_subobject*,
         reshade::api::pipeline) { renodx::games::detroitbecomehuman::dlss::bug_watch::NotePipelineInitEvent(); });
#endif
  renodx::games::detroitbecomehuman::dlss::rt_poc::Use();
  UseRtSettingsWindow();  // the "DGI Ray Tracing" window (Dec 2 pm)
  // RtPoc=4 only (the callback returns at once otherwise): the RT test label.
  reshade::register_event<reshade::addon_event::reshade_overlay>(OnRtPocOverlay);
#else
  // Material Colors (the albedo output; rt_poc::Use does this in research builds): its events, only while it is on.
  renodx::games::detroitbecomehuman::dlss::albedo_probe::Use();
#endif
#endif
  renodx::mods::shader::use_shared_pipeline_injection = true;
  renodx::mods::shader::Use(
      DLL_PROCESS_ATTACH, effect_shaders, &shader_injection);
  OnAspectRatioModeChanged();
  OnDlssModeChanged();
  OnDofSettingsChanged();
  OnExperimentalMotionBlurSettingsChanged();
  OnRenderDebugSettingsChanged();
  addon_shared.data->effects_api.store(&effects_api, std::memory_order_release);
  SyncDlaaSharpening();
#ifdef DETROIT_UPSCALER_FSR
  SyncFsrTuning();
  SyncSsgiSettings();
#endif
  SyncSssrSettings();
  SyncXegtaoSettings();
#ifdef DETROIT_RT_POC
  SyncRtSettings();  // the menu's values (the same ini keys rt_poc.cpp reads at its first use)
#endif
  // Beyond Ultra: does nothing while every setting is "Game".
  renodx::utils::settings::on_preset_changed_callbacks.emplace_back(&SyncQualityTable);
  SyncQualityTable();
#else
  renodx::utils::settings::on_preset_changed_callbacks.emplace_back(
      &OnPeakBrightnessSettingsChanged);
  renodx::utils::settings::on_preset_changed_callbacks.emplace_back(
      &SyncDlaaSharpening);
  reshade::register_event<reshade::addon_event::init_swapchain>(OnInitSwapchain);
  reshade::register_event<reshade::addon_event::destroy_swapchain>(OnDestroySwapchain);
  reshade::register_event<reshade::addon_event::present>(OnPresent);
  MigrateToneMapTypeSettings();
  renodx::utils::settings::Use(
      DLL_PROCESS_ATTACH, &settings, &OnPresetOff);
  // HDR UI replacement queries the active render targets.
  renodx::utils::swapchain::Use(DLL_PROCESS_ATTACH);
  renodx::mods::shader::Use(
      DLL_PROCESS_ATTACH, hdr_shaders, &shader_injection);
  OnPeakBrightnessSettingsChanged();
  SyncDlaaSharpening();
#endif
  return true;
}

void DetachAddon(HMODULE h_module, bool process_terminating) {
  (void)h_module;
  (void)process_terminating;
  // AttachAddon guarantees that the module is pinned before any registration.
  // DllMain therefore only records terminal state. Vulkan/ReShade/settings and
  // Detours teardown must never run while the Windows loader lock is held.
  addon_attached.store(false, std::memory_order_release);
}

BOOL APIENTRY DllMain(HMODULE h_module, DWORD reason, LPVOID reserved) {
  if (reason == DLL_PROCESS_ATTACH) {
#ifdef DETROIT_EFFECTS_ADDON
    if (embedded_dlss::IsExtensionProbeHost()) {
      DisableThreadLibraryCalls(h_module);
      return TRUE;
    }
#endif
    return AttachAddon(h_module) ? TRUE : FALSE;
  }
  if (reason == DLL_PROCESS_DETACH) DetachAddon(h_module, reserved != nullptr);
  return TRUE;
}
