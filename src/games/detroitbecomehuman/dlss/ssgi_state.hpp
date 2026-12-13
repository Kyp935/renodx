/*
 * SPDX-License-Identifier: MIT
 *
 * Detroit SSGI: state shared between the settings overlay (addon.cpp), the
 * Vulkan layer (camera capture, vulkan_layer.cpp) and the adapter that records
 * the SSGI passes before FSR/DLSS (adapter_runtime.cpp). Everything is a
 * lock-free atomic; each value is read once per frame.
 */

#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace renodx::games::detroitbecomehuman::dlss::ssgi {

// Uniform-buffer payload shared by the SSGI shaders (std140, 160 bytes).
// Shaders declare only the leading part they use; `svgf` is read by the temporal
// pass and the SVGF GI denoiser (detroit_ssgi_svgf).
struct Constants {
  float viewport[4];     // width, height, 1/width, 1/height
  float ndc_to_view[4];  // mul.x, mul.y, add.x, add.y
  float camera[4];       // depth_mul, depth_add, sky_view_z, noise_index
  float gi[4];           // radius, thickness, slice_count, steps_per_slice
  float composite[4];    // intensity, ao_strength, debug_view, depth_mip_offset
  float temporal[4];     // history_valid, current_weight, depth_tolerance, color_mip_offset
  float resolution[4];   // gi_width, gi_height, gi_lod (0 full, 1 half), second_bounce_gain
  float method[4];       // gi_method (0 bitmask, 1 GT-VBGI), profile, game_normals (0/1), denoise mode (0 Full, 1 Light, 2 Off)
  float limits[4];       // fade_distance (m, 0 = off), bounce_limit (x pixel luma, 0 = off), limit_floor, compare split x (render pixels, 0 = off)
  float svgf[4];         // SVGF GI denoiser: on (0/1), luminance sigma, normal power, depth sigma
  // RT research builds (Dec 2): x = the game's albedo is bound at GameAlbedo (1/0; albedo_probe.hpp), y-w unused.
  float extra[4];
  // Item 5 (Dec 2 2026 evening): x = the composite writes the wet-surface mask (WetMaskOut) this frame.
  // Dec 3-4: y = RT GI import bits (detroit_rt_gi_import: 1 pre-blur / history fix, 2 spike filter), z = the
  // pre-blur's radius in RT samples, w = the
  // history length (frames) at which it has faded out.
  float extra2[4];
  // Dec 5 2026 (RT GI grain): x = the New noise filter's history clamp in standard deviations (Microsoft's
  // StdDevGamma, 0.6), y = how fast a clamp shortens the history (ClampDifferenceToTsppScale, 4). Only
  // detroit_ssgi_temporal's RtGiTemporal reads it.
  // z = the game's glass layer is bound (detroit_ssgi_denoise's GlassLayer, Dec 5 2026 glass fix).
  float extra3[4];
};
static_assert(sizeof(Constants) == 208u);

// Wet Surface Mask (Dec 2 2026 evening, item 5; Upscaling, Off by default; needs GI with Material Colors): the game's
// own per-pixel TAA value (its flags byte, bits 0-3: 15 normally, lower on wet surfaces and puddles in rain, where its
// TAA kept less history) turned into a mask, (15 - value) / 15, written by the GI composite and given to DLSS as its
// bias-current-colour mask or to FSR as its reactive mask.
inline std::atomic<bool> g_wet_mask{false};
// This frame's mask, handed from the adapter's Prepare to the upscaler evaluate on the same thread (vulkan_layer.cpp
// BridgeEvaluate clears it before Prepare and after the evaluate). R32_SFLOAT, GENERAL, written by compute.
struct WetMask {
  std::uint64_t image = 0u;  // VkImage
  std::uint64_t view = 0u;   // VkImageView
  std::uint32_t width = 0u;
  std::uint32_t height = 0u;
};
inline thread_local WetMask t_wet_mask = {};

// SVGF GI denoiser tuning (Schied et al. 2017 use 4 / 128 / 1).
inline constexpr float kSvgfLumaSigma = 4.f;
inline constexpr float kSvgfNormalPower = 128.f;
inline constexpr float kSvgfDepthSigma = 1.f;
inline constexpr std::uint32_t kSvgfIterations = 4u;

// Relative view-depth difference above which reprojected history is rejected.
inline constexpr float kTemporalDepthTolerance = 0.03f;
// GI samples further than 2^offset pixels read prefiltered (coarser) color.
// 1.5 starts filtering at ~3 px, which keeps brightly lit, flat surfaces (walls
// under spotlights) from picking up per-pixel grain from their own neighbours,
// while the shader's level cap (3) keeps bright lights from turning blocky.
inline constexpr float kColorMipOffset = 1.5f;
// History older than this (SSGI was off, loading screen) is discarded.
inline constexpr std::uint64_t kHistoryMaxGapMs = 250u;

// ---- Settings (written by the overlay) -------------------------------------
inline std::atomic<bool> g_enabled{false};
inline std::atomic<float> g_intensity{1.15f};
inline std::atomic<float> g_radius{1.5f};       // viewspace units (Detroit: meters)
inline std::atomic<float> g_thickness{0.3f};    // assumed occluder thickness
inline std::atomic<float> g_ao_strength{0.f};   // 0 = GI only, 1 = full ambient visibility
inline std::atomic<int> g_quality{2};           // 0 Low, 1 Medium, 2 High, 3 Ultra
// GI tracer: 0 = visibility bitmask on XeGTAO slices, 1 = GT-VBGI (cosine
// sectors, importance-sampled slices, auto thickness capped by g_thickness),
// 2 = CORTAO (16 cosine-distributed hemisphere rays per pixel from CORTAO's
// occluder table; ignores g_thickness).
inline std::atomic<int> g_gi_method{0};
// Cost-profiling switch for development builds (no overlay setting; stays 0):
// 1 no facing test, 2 no emitter test, 3 neither, 4 trace only (no sample colour).
inline std::atomic<int> g_profile{0};
// Use the game's normals (captured at its SSR pass) where they exist; pixels
// without one keep the normal rebuilt from depth. Needs Replace Game SSR on.
inline std::atomic<bool> g_use_game_normals{true};
// Whether this frame actually had fresh game normals (for the overlay).
inline std::atomic<bool> g_game_normals_active{false};
// Trace GI at half resolution (each axis) and upsample with depth awareness:
// roughly a quarter of the gather cost, for weaker GPUs.
inline std::atomic<bool> g_half_resolution{true};
// Share of last frame's bounce light fed back in as light (multi-bounce).
// The loop gain stays below 0.5 (gain <= 1, albedo <= 0.5), so it converges.
inline std::atomic<float> g_second_bounce{0.5f};

// Composite limits for the bounce light (applied in the denoise/composite pass):
// Distance fade: bounce is full strength up to half of this distance (metres) and
// fades to zero at it; 0 = off.
inline std::atomic<float> g_fade_distance{80.f};
// Bounce limit: the added bounce may not exceed this multiple of the pixel's own
// luminance (plus a small floor), so dark pixels are not lifted by bright
// neighbours; 0 = off.
inline std::atomic<float> g_bounce_limit{2.f};
// Absolute allowance (linear scene units) added to the bounce limit, so a nearly
// black pixel can still receive a little fill light.
inline constexpr float kBounceLimitFloor = 0.004f;

// Compare split (percent of the screen width, 0 = off): the GI composite leaves the
// game's own image untouched left of this position. Written by the overlay.
inline std::atomic<int> g_split_percent{0};

// RT GI's SVGF passes (Dec 5 2026, test word "passes=1-4" in dgi-gi-test.txt; the author saw blotches on walls with SVGF):
// how many of the four a-trous passes run while RT GI feeds the GI. Default 2 since Dec 5 (the author's pick with the
// seamless gather; was 4).
inline std::atomic<int> g_rt_gi_svgf_passes{2};
// SSGI's SVGF passes (Dec 10 2026, Rebuild plan Phase 1: SVGF is 4.3 of 7.5 ms; fewer passes = a look change for the author
// to judge): test builds' dgi-gi-test.txt "ssgipasses=1-4". Default 2 since Dec 10 (the author said yes to testing 2 in
// play; auto tests showed no visible change and GI 5.1 -> 3.6 ms; was 4).
inline std::atomic<int> g_ssgi_svgf_passes{2};
// RT GI grain (Dec 5 2026, test words in dgi-gi-test.txt; research in notes\RT GI noise.md):
// "feedback=1": the first SVGF pass's output becomes the history (SVGF paper, Schied 2017; NRD ReBLUR is recurrent
// the same way), so the blur builds up over frames. Default on since Dec 5 (the author's pick; 0 = before).
inline std::atomic<int> g_rt_gi_feedback{1};
// "gamma=G" / "drop=D": the New noise filter's history clamp (mean +- G standard deviations) and how fast a clamp
// shortens the history. 0.6 / 4 = as before (Microsoft's RTAO sample values).
inline std::atomic<float> g_rt_gi_clamp_gamma{0.6f};
inline std::atomic<float> g_rt_gi_clamp_drop{4.f};
// "lumasigma=S": SVGF's brightness edge-stop for RT GI (0 = SSGI's own, kSvgfLumaSigma). A large value (e.g. 1000)
// leaves only the depth and normal weights, as NRD does for diffuse at low ray counts; the brightness weight keeps
// clumps of noise together as blotches. Default 1000 since Dec 5 (the author's pick; 0 = before).
inline std::atomic<float> g_rt_gi_luma_sigma{1000.f};

// Smoothed GPU time of all SSGI passes in milliseconds (0 = not measured).
inline std::atomic<float> g_gpu_time_ms{0.f};
inline std::atomic<int> g_debug_view{0};        // 0 Off, 1 GI only, 2 visibility only
// Share of the previous frames kept each frame (higher = calmer, more trailing).
inline std::atomic<float> g_temporal_smoothing{0.85f};
// GI frames whose history was dropped because the game reset its TAA (camera cuts); for the log.
inline std::atomic<std::uint32_t> g_history_resets{0u};
// Frame capture test only ("cutto=N", Dec 4 2026): GI frames left whose history is dropped, as at the game's own camera
// cuts, when a recording jumps the frozen camera (the jump reaches the GPU a frame or two after it is asked). 0 otherwise.
inline std::atomic<std::uint32_t> g_capture_cut_frames{0u};
// Denoise Mode of the spatial filter in the composite pass: 0 Full (default), 1 Light, 2 Off.
inline std::atomic<int> g_denoise_mode{0};
// GI Denoiser: false = Standard (the temporal pass + the composite's spatial filter
// set by Denoise Mode), true = SVGF (variance-guided a-trous filter after the temporal
// pass, see detroit_ssgi_svgf; the composite then only upsamples).
inline std::atomic<bool> g_svgf{false};

struct QualityPreset {
  float slice_count;
  float steps_per_slice;
};

[[nodiscard]] inline QualityPreset GetQualityPreset(int quality) noexcept {
  switch (std::clamp(quality, 0, 3)) {
    case 0: return {1.f, 6.f};
    case 2: return {3.f, 8.f};
    case 3: return {4.f, 12.f};
    default: return {2.f, 6.f};
  }
}

// CORTAO GI (method 2) depth + colour samples per pixel for the quality presets
// (Low..Ultra). It always resolves 16 hemisphere rays; the count here is how many
// screen samples feed them. Higher than CORTAO AO's, since each sample also
// fetches colour.
[[nodiscard]] inline std::uint32_t GetCortaoSampleCount(int quality) noexcept {
  switch (std::clamp(quality, 0, 3)) {
    case 0: return 6u;
    case 2: return 16u;
    case 3: return 24u;
    default: return 10u;
  }
}

// ---- Main-camera projection (written by the layer's S_PASS capture) --------
// Detroit's unjittered reverse-Z projection: view_z = near / (depth + depth_c).
inline std::atomic<float> g_tan_half_fov_x{0.f};
inline std::atomic<float> g_tan_half_fov_y{0.f};
inline std::atomic<float> g_near{0.f};
inline std::atomic<float> g_depth_c{0.f};
inline std::atomic<std::uint64_t> g_camera_tick_ms{0u};  // 0 = never captured
// The game's scene exposure (S_PASS _fLocalSceneExposure, Dec 3 2026). Its lighting buffers hold
// real-world light (cd/m^2) times this value: materials multiply their emissive light by it.
// Read with the camera above; 0 = never read. The core add-on's Night Vision look gets it
// through the effects add-on's exported DgiSceneExposure().
inline std::atomic<float> g_scene_exposure{0.f};
// Dec 12 2026 (band-aid items 11-12, notes\Workflow\Band-aids.md): g_scene_exposure is the last S_PASS any thread
// bound that looked like the main camera, and the game renders ~4 views a frame, each scene zone with its own
// exposure: one present read 27x (another view's). This is the exposure of the frame DLSS / FSR matched by its jitter
// (the same S_PASS as that frame's camera snapshot, vulkan_layer camera_snapshots.inl FindCameraSnapshot), with the
// time it was matched; 0 = none. Exported as DgiSceneExposureFrame().
inline std::atomic<float> g_frame_exposure{0.f};
inline std::atomic<std::uint64_t> g_frame_exposure_ms{0u};

[[nodiscard]] inline std::uint64_t NowMs() noexcept {
  return static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::milliseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
}

// A capture older than this is treated as stale (e.g. loading screens).
inline constexpr std::uint64_t kCameraMaxAgeMs = 2000u;

// ---- Render scale, for CORTAO's sample count (AO and GI Method 2) ------------
// Output pixels per render pixel of the last DLSS / FSR frame (1 = native), written
// by the upscaler's prepare every frame it runs, with the time it was written.
inline std::atomic<float> g_upscale_pixel_ratio{1.f};
inline std::atomic<std::uint64_t> g_upscale_ratio_tick_ms{0u};  // 0 = never written
// Upscaled frames so far (+1 per DLSS / FSR frame), read by the frame generation probe.
inline std::atomic<std::uint32_t> g_upscaled_frame_count{0u};

// The ratio while the upscaler is running; 1 once it has stopped (Native TAA).
[[nodiscard]] inline float FreshUpscalePixelRatio() noexcept {
  const auto tick = g_upscale_ratio_tick_ms.load(std::memory_order_relaxed);
  const auto now = NowMs();
  if (tick == 0u || now < tick || now - tick > kCameraMaxAgeMs) return 1.f;
  const float ratio = g_upscale_pixel_ratio.load(std::memory_order_relaxed);
  return (ratio > 1.f && std::isfinite(ratio)) ? ratio : 1.f;
}

// CORTAO's noise per traced pixel depends on its sample count, and at a lower render
// scale each traced pixel covers more of the screen while DLSS / FSR gathers fewer
// samples per output pixel, so the same quality level looks noisier. The count is
// raised by the square root of the pixel ratio (output pixels per traced pixel):
// twice the samples at 50% render scale, 1.5x at 67%. It stays even and is capped at
// 32, CORTAO's recommended maximum; the GPU cost stays below that of the same quality
// level at native resolution (half of it at 50%).
inline constexpr std::uint32_t kCortaoMaxSamples = 32u;
inline constexpr std::size_t kCortaoSampleSlots = kCortaoMaxSamples + 1u;  // pipelines by count
[[nodiscard]] inline std::uint32_t CortaoScaledSampleCount(std::uint32_t base,
                                                           float pixel_ratio) noexcept {
  base = std::clamp(base, 1u, kCortaoMaxSamples);
  if (!(pixel_ratio > 1.f) || !std::isfinite(pixel_ratio)) return base;
  const float boost = std::min(std::sqrt(pixel_ratio), 4.f);
  const auto scaled =
      static_cast<std::uint32_t>(std::lround(static_cast<float>(base) * boost * 0.5f)) * 2u;
  return std::clamp(scaled, base, kCortaoMaxSamples);
}

// Samples per pixel CORTAO GI traced in its last frame (0 = not running), for the overlay.
inline std::atomic<std::uint32_t> g_cortao_samples{0u};

// ---- Status for the overlay ------------------------------------------------
enum class Status : std::uint32_t {
  kOff = 0u,
  kWaitingForCamera = 1u,
  kActive = 2u,
  kUnavailable = 3u,  // pipeline or resource creation failed
  kWaitingForUpscaler = 4u,
  kCortaoFallback = 5u,  // GI Method 2 selected, but its resources could not be created
};
inline std::atomic<std::uint32_t> g_status{0u};
inline std::atomic<std::uint32_t> g_frame_index{0u};

[[nodiscard]] inline const char* StatusText(Status status) noexcept {
  switch (status) {
    case Status::kWaitingForCamera: return "Waiting for the game camera (load into gameplay)";
    case Status::kActive: return "Active";
    case Status::kUnavailable: return "Unavailable: GPU resources could not be created (see ReShade.log)";
    case Status::kWaitingForUpscaler: return "Needs Temporal Anti-Aliasing set to DLSS/FSR";
    case Status::kCortaoFallback:
      return "Active, but CORTAO could not be set up: using Visibility Bitmask";
    default: return "Off";
  }
}

}  // namespace renodx::games::detroitbecomehuman::dlss::ssgi
