/*
 * SPDX-License-Identifier: MIT
 *
 * Detroit XeGTAO: settings and status shared between the settings overlay
 * (addon.cpp), the HBAO dispatch hooks (ao_capture.hpp) and the Vulkan runtime
 * that records the XeGTAO passes (xegtao_runtime.cpp). Everything is a
 * lock-free atomic; each value is read once per dispatch.
 */

#pragma once

#include <array>
#include <atomic>
#include <cstdint>

namespace renodx::games::detroitbecomehuman::dlss::xegtao {

// Uniform-buffer payload of the AO shaders (std140, 112 bytes). Only the denoise
// pass declares the last member; the other shaders declare the first 96 bytes.
// Must match AoConstants in detroit_ao_*.comp.vk.glsl.
struct Constants {
  float ao_viewport[4];  // AO width, height, 1/width, 1/height (= the game's AO output)
  float depth_size[4];   // depth width, height, 1/width, 1/height
  float projection[4];   // HBAO _vfProjSetup.x, _vfProjSetup.y, _vfProjCoef.z, sky view Z
  float ndc_to_view[4];  // mul.x, mul.y, add.x, add.y (x right, y up)
  float gtao[4];         // effect radius (m), falloff range, final power, denoise blur beta
  float quality[4];      // slice count, steps per slice, depth mip offset, frame index
  float split[4];        // compare split x in AO pixels (0 = off), exaggerate AO (0/1), unused
};
static_assert(sizeof(Constants) == 112u);
static_assert(sizeof(Constants) <= 256u, "CortaoConstants live at offset 256 of the parameter buffer");

// Extra uniform payload of the CORTAO passes (std140, 80 bytes), binding 19 of
// set 1. Must match CortaoConstants in detroit_cortao_*.comp.vk.glsl. Derived
// from Constants by the runtime (CORTAO's view space is ours with Z negated).
struct CortaoConstants {
  std::uint32_t ids[4];  // packed resolution (w | h << 16), random seed, mip count
  float radii[4];        // normal bias, world radius, max apparent circle radius coefficient, mip bias
  float unproject[4];    // CORTAO unprojectParams
  float project[4];      // CORTAO projectionParams
  float tuning[4];       // inverse max slope compensation, backface threshold, backface boost, final power
};
static_assert(sizeof(CortaoConstants) == 80u);

// CORTAO samples per pixel for the quality presets (Low..Ultra) at native render
// scale. The main pass runs 16 rays per pixel at every level; this is the number of
// depth samples. Below native the runtime raises it (ssgi::CortaoScaledSampleCount).
[[nodiscard]] inline std::uint32_t GetCortaoSampleCount(int quality) noexcept {
  switch (quality) {
    case 0: return 4u;
    case 1: return 8u;
    case 3: return 24u;
    default: return 12u;
  }
}

// XeGTAO quality presets: slices x steps per slice (XeGTAO's Low..Ultra).
struct QualityPreset {
  float slice_count;
  float steps_per_slice;
};
[[nodiscard]] inline QualityPreset GetQualityPreset(int quality) noexcept {
  switch (quality) {
    case 0: return {1.f, 2.f};
    case 1: return {2.f, 2.f};
    case 3: return {9.f, 3.f};
    default: return {3.f, 3.f};
  }
}

// XeGTAO defaults.
inline constexpr float kFalloffRange = 0.615f;
inline constexpr float kFinalValuePower = 2.2f;
inline constexpr float kDenoiseBlurBeta = 1.2f;
// Denoise Mode Light: the centre pixel keeps much more of its own value (less blur).
inline constexpr float kDenoiseBlurBetaLight = 4.0f;
// Depth beyond this (metres) counts as sky / unoccluded.
inline constexpr float kSkyViewZ = 5000.f;

// CORTAO reference defaults (CORTAOConfigurationParameters). It is physically
// based, so its final power is 1 at Strength 100%.
inline constexpr float kCortaoFinalPower = 1.0f;
inline constexpr float kCortaoMaxScreenspaceRadiusHeightRatio = 0.2f;
inline constexpr float kCortaoMipBias = -4.0f;
inline constexpr float kCortaoMaxSlopeCompensation = 4.0f;
inline constexpr float kCortaoBackfaceThreshold = 0.5f;
inline constexpr float kCortaoBackfaceBoost = 0.0f;

// ---- Settings (written by the overlay) -------------------------------------
// false = the game's own HBAO runs untouched (A/B toggle).
inline std::atomic<bool> g_enabled{false};
// Skip Game AO Passes (Dec 3 2026; review Worth 17; the author: "Skip game's AO"; Off by default): while DGI's AO feeds the
// game (and Compare Split is off), the game's HBAO dispatch (0x2D2071B2) and the AO chain's tile dilation (0x94C0FAD2
// between the HBAO and the blur) are skipped; DGI's AO is then recorded before the HBAO's place. Their outputs are read
// only by the blur DGI replaces (AO reader probe, Dec 3: the HBAO's packed depth+AO and tile mask; the tile image is
// later rewritten by the TAA's own tile pass 0x20593E9D before the TAA reads it). g_skip_game_ao_ready: its tile hook
// was registered at start ([renodx-preset1] AOSkipGamePasses read then; restart to turn it on).
inline std::atomic<bool> g_skip_game_ao{false};
inline std::atomic<bool> g_skip_game_ao_ready{false};
inline std::atomic<std::uint32_t> g_skipped_hbao{0u};  // counters for the 10 s log line
inline std::atomic<std::uint32_t> g_skipped_tiles{0u};
// Dec 5 2026 code review: DGI's AO failed at the blur after the game's HBAO had already been skipped (the game's blur
// then reads AO nothing wrote this frame). From then on the HBAO is no longer skipped this session, so a failure that
// repeats shows the game's AO instead of a stale picture every frame (ao_capture.hpp NoteSkipFailed).
inline std::atomic<bool> g_skip_game_ao_failed{false};
inline std::atomic<int> g_method{0};           // 0 = XeGTAO, 1 = CORTAO, 2 = GT-VBAO; same hand-off to the game
inline std::atomic<int> g_quality{2};          // 0 Low, 1 Medium, 2 High, 3 Ultra
inline std::atomic<float> g_radius{0.6f};      // world-space radius, metres
inline std::atomic<float> g_strength{1.0f};    // multiplies the final power (1 = XeGTAO's 2.2)
inline std::atomic<int> g_debug_view{0};       // 0 Off, 1 Raw AO (the edge-aware denoise is skipped), 2 Exaggerated AO
// Denoise Mode (A/B against the upscaler's own cleanup): 0 Full (default), 1 Light, 2 Off (raw AO).
inline std::atomic<int> g_denoise_mode{0};
// Compare split (percent of the screen width, 0 = off): the game's own blur runs and our
// denoise only writes the AO right of this position.
inline std::atomic<int> g_split_percent{0};
#ifdef DETROIT_RT_POC
// RTAO test mask (research builds; the F5 set's diagnostics): 0 everything, 1 static scenery only, 2 moving
// objects only.
inline std::atomic<int> g_rtao_test_mask{0};
// RTAO rays per pixel for the F5 set's shots (0 = by the AO quality / RtPocAoRays).
inline std::atomic<int> g_rtao_rays_live{0};
// RTAO history for the F5 set's shots (Dec 2): -1 = by RtPocAoHistory, 0 off, 1 on.
inline std::atomic<int> g_rtao_history_live{-1};
// RTAO ray probe (test builds, Dec 4 2026 night: the dark strip over the bedroom's framed picture): the screen
// spot (fractions of the width and height; negative = off) where the trace sends kRtaoProbeRays extra rays each
// frame and records what they hit (dgi-refl-test.txt "aoprobe=x,y"; rt_poc NoteAoProbe logs it).
inline std::atomic<float> g_rtao_probe_x{-1.f};
inline std::atomic<float> g_rtao_probe_y{-1.f};
inline constexpr std::uint32_t kRtaoProbeRays = 64u;
inline constexpr std::uint32_t kRtaoProbeHeaderWords = 16u;
inline constexpr std::uint32_t kRtaoProbeRayWords = 8u;
inline constexpr std::uint32_t kRtaoProbeWords = kRtaoProbeHeaderWords + kRtaoProbeRays * kRtaoProbeRayWords;
// RTAO back faces (Dec 5 2026): 1 = back-facing triangles are skipped, as the game's back-face culling hides them
// (the DEFAULT since Dec 5, the author: "Yes, make it default"); 0 = a hit on either side occludes (the rule before; test
// builds: dgi-refl-test.txt "aoback=0"). The probe found the bedroom strip's rays hitting the back of a wall mesh
// (mesh 4416) 8-13 cm in front of the visible wall; with 1 the strip is gone (+0.07 ms).
inline std::atomic<int> g_rtao_back_faces{1};
// RTAO and the remembered objects (Dec 5 2026; the author, bedroom: "Looks like noghosts fixed it"): 0 (the default) = AO rays
// leave out remembered objects (instance mask 0x40 = placed this frame, rt_poc.cpp kMaskPlacedStatic); 1 = they hit
// them as before. Reflections and GI keep them. Test builds: dgi-refl-test.txt "aoghosts=0|1".
inline std::atomic<int> g_rtao_ghosts{0};
// RTAO hidden-hit check (Dec 5 2026; the author, bedroom back wall): 1 (the default) = a static hit clearly in front of the
// visible depth at its screen spot is skipped (the ray goes on). Test builds: dgi-refl-test.txt "aoscreen=0|1".
inline std::atomic<int> g_rtao_screen_check{1};
#endif
// AO history counters (RTAO's since Dec 2; all builds since the Dec 2 2026 evening AO Temporal Filter), summed by
// the runtime (8 records after each frame) and read + cleared by a log line (RTAO: rt_poc LogAoStats; the
// screen-space methods: vulkan_layer.cpp RecordXegtaoTrace): 0 surface pixels, 1 pixels whose history was usable,
// 2 frames accumulated (sum), 3 pixels with few frames (RTAO < 4, screen-space < 3), 4 pixels whose history the
// clamp pulled by over 0.05, 5 (RTAO) pixels that showed the history in a frame without a finished scene, 6 (RTAO)
// pixels whose history was found through last frame's motion vectors; 7 frames counted.
inline std::array<std::atomic<std::uint64_t>, 8> g_rtao_history_stats{};
// Ambient Occlusion "Temporal Filter" (Dec 2 2026 evening, all builds, Off by default; the author: item 4): XeGTAO /
// CORTAO / GT-VBAO keep a per-pixel history over frames (detroit_ao_history), reprojected with the game's own camera
// step (its S_PASS view and previous-frame view, vulkan_layer.cpp RecordXegtaoTrace).
inline std::atomic<bool> g_history{false};
inline constexpr std::uint32_t kHistoryMaxFrames = 8u;  // GTAO (Jimenez et al. 2016): 6 frames of reprojection
// Why the filter could not run this frame (a static string; null = no failure), for the log line.
inline std::atomic<const char*> g_history_error{nullptr};
// Frames whose filter pass ran with a usable camera step / with none (the history started again), for the log line.
inline std::atomic<std::uint32_t> g_history_runs{0u};
inline std::atomic<std::uint32_t> g_history_restarts{0u};

// ---- Status for the overlay ------------------------------------------------
enum class Status : std::uint32_t {
  kOff = 0u,
  kWaitingForHbao = 1u,  // enabled, but the game has not run its HBAO yet
  kActive = 2u,
  kGameFallback = 3u,    // the game's HBAO ran because a precondition failed
};
// Smoothed GPU time of the AO passes (trace + resolve) in milliseconds (0 = not measured).
inline std::atomic<float> g_gpu_time_ms{0.f};
// CORTAO samples per pixel in the last traced frame (0 = another method), for the overlay.
inline std::atomic<std::uint32_t> g_cortao_samples{0u};
inline std::atomic<std::uint32_t> g_status{0u};
inline std::atomic<std::uint32_t> g_fallback_reason{0u};
inline std::atomic<std::uint64_t> g_active_tick_ms{0u};  // last frame XeGTAO fed the game

enum class FallbackReason : std::uint32_t {
  kNone = 0u,
  kNoMetadata = 1u,         // no command-recording metadata for a dispatch
  kBindingsMissing = 2u,    // an HBAO descriptor set was not fully tracked
  kConstantsUnreadable = 3u,
  kSizeMismatch = 4u,       // AO output, packed AO or depth sizes do not line up
  kRuntimeRefused = 5u,     // the Vulkan runtime declined (layout unknown, resources)
  kNoTrace = 6u,            // the blur ran without this frame's XeGTAO trace
};

[[nodiscard]] inline const char* StatusText(Status status, FallbackReason reason) noexcept {
  switch (status) {
    case Status::kWaitingForHbao: return "Waiting for the game's AO pass (load into gameplay)";
    case Status::kActive: return "Active";
    case Status::kGameFallback:
      switch (reason) {
        case FallbackReason::kNoMetadata: return "Game HBAO in use: dispatch state not tracked";
        case FallbackReason::kBindingsMissing: return "Game HBAO in use: AO inputs not tracked";
        case FallbackReason::kConstantsUnreadable: return "Game HBAO in use: AO constants unreadable";
        case FallbackReason::kSizeMismatch: return "Game HBAO in use: unsupported AO resolution setup";
        case FallbackReason::kRuntimeRefused: return "Game HBAO in use: runtime declined (see ReShade.log)";
        case FallbackReason::kNoTrace: return "Game HBAO in use: XeGTAO trace missing this frame";
        default: return "Game HBAO in use";
      }
    default: return "Off";
  }
}

}  // namespace renodx::games::detroitbecomehuman::dlss::xegtao
