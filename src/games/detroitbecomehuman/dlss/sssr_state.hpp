/*
 * SPDX-License-Identifier: MIT
 *
 * Detroit SSSR: settings and status shared between the settings overlay
 * (addon.cpp), the SSR dispatch hook (ssr_capture.hpp) and the Vulkan runtime
 * that records the hi-Z / trace passes (sssr_runtime.cpp). Everything is a
 * lock-free atomic; each value is read once per dispatch.
 */

#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>

namespace renodx::games::detroitbecomehuman::dlss::sssr {

// Uniform-buffer payload of the trace, cache and denoiser shaders (std140, 240 bytes).
// Must match SssrParams in detroit_sssr_trace.comp.vk.glsl, the cache shaders and
// detroit_sssr_denoise.comp.vk.glsl.
struct Constants {
  float trace[4];  // relative thickness, max traversal iterations, rays per pixel, debug view
  float extra[4];  // top hi-Z level index, reflection intensity, split x, reflect unflagged (0/1)
  // Filled by the runtime (sssr_runtime.cpp) from the S_PASS camera capture.
  float inv_view[16];  // view space -> world space (column-major, game's _mInvView)
  float view[16];      // world space -> view space (game's _mView)
  float cache[4];      // enabled (0/1), cache intensity, max age in frames, reset (0/1)
  // cache resolution, layers, sharp read (0/1), trace flags (bit 0 roughness shortcuts,
  // bit 1 one cache lookup per pixel; stored as a small whole number).
  float cache2[4];
  // xyz: last frame's camera position in cache space (cache passes); w: trace only -
  // unflagged pixels trace one ray (1) or the full Rays Per Pixel (0).
  float prev_centre[4];
  // Reflection denoiser: write the guide (0/1), history valid (0/1), temporal stability, debug view.
  float denoise[4];
  // Guide normals in cache space (1) or view space (0), max history samples, roughness limit, sharpness.
  float denoise2[4];
};
static_assert(sizeof(Constants) == 240u);

// ---- Settings (written by the overlay) -------------------------------------
// false = the game's own SSR runs untouched (A/B toggle).
inline std::atomic<bool> g_replace{false};
// Hits whose ray is further than this fraction of the surface distance behind
// the surface fade out (thin occluders are not hit "through").
inline std::atomic<float> g_thickness{0.15f};
inline std::atomic<int> g_max_iterations{96};
inline std::atomic<int> g_rays_per_pixel{2};
// Roughness Shortcuts: fewer steps on rough surfaces, no extra edge rays on blurred
// reflections, and one ray instead of two on near-mirrors when both would land on the
// same pixel. Off = the trace as before.
inline std::atomic<bool> g_roughness_shortcuts{false};
inline std::atomic<float> g_intensity{1.0f};
inline std::atomic<int> g_debug_view{0};  // 0 Off, 1 hit confidence, 2 traversal cost, 3 pixel stage, 4 hit position, 5 cache only
// Smoothed GPU time of all SSSR passes (incl. the cache) in milliseconds (0 = not measured).
inline std::atomic<float> g_gpu_time_ms{0.f};
// Smoothed per-sub-pass GPU times in ms: reflection cache update, depth pyramid, trace (0 = not measured).
inline std::atomic<float> g_gpu_cache_ms{0.f};
inline std::atomic<float> g_gpu_pyramid_ms{0.f};
inline std::atomic<float> g_gpu_trace_ms{0.f};
// Compare mode: 0 = replace everywhere; 1-95 = game SSR left of this % of the width, SSSR right.
inline std::atomic<int> g_split_percent{0};
// Experimental: also trace pixels the game does not flag for SSR (no normal in its
// SSR normal image), using a normal rebuilt from depth. Off = only flagged pixels.
inline std::atomic<bool> g_reflect_unflagged{false};
inline std::atomic<bool> g_cache_on_unflagged{false};  // let the cache fill unflagged surfaces too
// Unflagged pixels trace the full Rays Per Pixel (true) or one ray counted twice (false).
inline std::atomic<bool> g_unflagged_full_rays{false};
// Reflection cache lookups: false = every ray looks the cache up where the screen trace
// falls short; true = one lookup per pixel (its first ray), shared by its other rays.
inline std::atomic<bool> g_cache_once_per_pixel{false};

// ---- Reflection denoiser (replaces the game's SSR temporal filter) ----------
// 0 = the game's own SSR filters, 1 = AMD FidelityFX Reflection Denoiser
// (needs the SSSR replacement; recorded at the game's temporal pass 0x293BCBD8).
inline std::atomic<int> g_denoiser{0};
// AMD's "temporal stability": how far last frame's result may differ from this
// frame's neighbourhood before it is clipped. Higher = smoother, more ghosting.
inline std::atomic<float> g_denoise_stability{0.7f};
inline std::atomic<int> g_denoise_debug{0};  // 0 Off, 1 history samples, 2 variance
// 0..1: less spatial blur on smooth surfaces and a sharper (Catmull-Rom) history
// read (0 = AMD's filter unchanged). Default 1: closest to the game's own SSR look.
inline std::atomic<float> g_denoise_sharpness{1.f};
inline std::atomic<float> g_gpu_denoise_ms{0.f};  // smoothed GPU time of the denoiser passes

enum class DenoiseState : std::uint32_t {
  kOff = 0u,          // Game selected (or SSSR off)
  kActive = 1u,
  kNoTrace = 2u,      // the SSSR trace did not run (or not with the guide) for this frame
  kSplit = 3u,        // Compare Split is on: the game's filters keep both halves comparable
  kUnsupported = 4u,  // checkerboarded / unexpected SSR setup
  kRefused = 5u,      // the Vulkan runtime declined (see ReShade.log)
};
inline std::atomic<std::uint32_t> g_denoise_state{0u};

[[nodiscard]] inline const char* DenoiseStateText(DenoiseState state) noexcept {
  switch (state) {
    case DenoiseState::kActive: return "Denoiser: FidelityFX active";
    case DenoiseState::kNoTrace: return "Denoiser: game filters in use (the SSSR trace is not running)";
    case DenoiseState::kSplit: return "Denoiser: game filters in use while Compare Split is on";
    case DenoiseState::kUnsupported: return "Denoiser: game filters in use (unsupported SSR setup)";
    case DenoiseState::kRefused: return "Denoiser: game filters in use (runtime declined, see ReShade.log)";
    default: return "Denoiser: game filters";
  }
}

// ---- Reflection cache (off-screen fallback before the game's cubemaps) ------
// A world-space octahedral map around the camera: every frame the visible
// scene is splatted into it and texels that went off screen are kept (by
// their stored world position), so rays leaving the screen can still find
// what earlier frames showed.
// Band-aid item 13 (Dec 12 2026, test builds): "cachelayers=2" runs the reflection cache with its second layer again
// (2 layers turned the main menu white, "cause not found"; forced to 1 since), "cachefill=0" skips the hole-filling pass,
// so one auto test at the main menu can show which pass brings the white. 0 = the defaults (1 layer, fill on).
inline std::atomic<std::uint32_t> g_cache_layers_test{0u};
inline std::atomic<std::uint32_t> g_cache_fill_test{0u};  // 0 default (on), 1 = off
// Band-aid item 22 (Dec 12 2026): the reflection cache takes the game's camera snapshot recorded in the same game frame
// as the SSR pass (game_frame.hpp; the frame number is exact during recording, verified Dec 12) instead of choosing one by
// motion tolerances. Test builds' "framematch=0" goes back to the tolerance matching for an A/B.
inline std::atomic<bool> g_frame_match{true};
inline std::atomic<bool> g_early_exit{false};  // test builds' "sssrearly=1" (Dec 11 2026): AMD FidelityFX SSSR's low-occupancy exit (rough rays)
inline std::atomic<bool> g_cache_sharp{false};  // read the nearest cache texel instead of a bilinear blend
inline std::atomic<bool> g_cache_enabled{false};
inline std::atomic<int> g_cache_quality{1};         // 0 Performance (512^2), 1 Quality (1024^2), 2 Ultra (2048^2)
inline std::atomic<float> g_cache_intensity{1.0f};
inline std::atomic<int> g_cache_max_age{300};        // frames an off-screen texel is kept
// true = texels never expire; they are only replaced or carved away when that
// spot is seen again showing something else.
inline std::atomic<bool> g_cache_unlimited{false};
// 1 = nearest surface per direction, 2 = also the nearest one clearly behind it.
inline std::atomic<int> g_cache_layers{1};

// ---- Reflection cache status (written by the runtime, shown by the overlay) --
// Size actually in use (0 = not running), and the last creation failure
// (a static string, nullptr = none) if the requested size could not be made.
inline std::atomic<std::uint32_t> g_cache_active_resolution{0u};
inline std::atomic<std::uint32_t> g_cache_active_layers{0u};
inline std::atomic<const char*> g_cache_error{nullptr};

[[nodiscard]] inline std::uint32_t CacheResolution(int quality) noexcept {
  return quality <= 0 ? 512u : (quality == 1 ? 1024u : 2048u);
}

// ---- Cache-space camera (built at the SSR dispatch, ssr_capture.hpp) --------
// Detroit shades in view space (its own view matrix is the identity), so the
// cache lives in a "cache space": the view space of the frame the cache was
// last reset in. Each frame the SSR constants' _mVsPosToPrevVsPos (this
// frame's view space -> last frame's) is chained onto the running transform.
struct CameraMatrices {
  float view[16] = {};      // cache space -> view space (column-major)
  float inv_view[16] = {};  // view space -> cache space
};
inline std::mutex g_camera_mutex;
inline CameraMatrices g_camera = {};
inline std::atomic<std::uint64_t> g_camera_tick_ms{0u};  // 0 = never published
// Test build only (Dec 3 2026, the GI noise work): the Frame Capture tool analyses each frame on the present thread,
// which slows the game to ~4 frames a second, right at the 250 ms "too old" limits below and in the GI passes. Frames
// over the limit dropped the GI history, or showed SSGI instead of RT GI for a frame, so the recordings measured that
// and not the effect. While a recording runs (frame_capture.hpp, set in addon.cpp) these limits are 8x longer.
// Never set in the release build, where every limit stays as it is.
inline std::atomic<bool> g_slow_capture{false};
[[nodiscard]] inline std::uint64_t GapLimitMs(std::uint64_t limit_ms) {
  return g_slow_capture.load(std::memory_order_relaxed) ? limit_ms * 8u : limit_ms;
}
// Matrices older than this are not used (loading screens, SSSR off).
inline constexpr std::uint64_t kCameraMaxAgeMs = 250u;
// A longer pause than this between SSR frames restarts the chain (and the
// cache). Short stalls (hitches, alt-tab, screenshots) barely move the camera.
inline constexpr std::uint64_t kChainMaxGapMs = 1500u;
// Set when the chain restarts (camera cut, gap, bad matrix): the runtime then
// discards the cache instead of reprojecting it.
inline std::atomic<bool> g_cache_reset_request{false};

// Camera-cut check (log only, nothing rendered changes): the chain notes each camera cut it
// sees (more than 2 m or about 40 degrees in one frame, from the game's own view -> previous
// view transform). The upscaler path (vulkan_layer.cpp, CheckCameraCutReset) then logs whether
// DLSS / FSR got a history reset with that cut.
inline std::atomic<std::uint64_t> g_cut_seen_ms{0u};     // SteadyNowMs() of the last cut; 0 = none
inline std::atomic<std::uint32_t> g_cut_move_cm{0u};     // that cut's move, centimetres
inline std::atomic<std::uint32_t> g_cut_turn_deg10{0u};  // that cut's turn, tenths of a degree
// Who saw the last cut: 0 = the camera chain (a big jump), 1 = the game itself (it dropped its
// reflection history; at hard cuts it reports no camera motion, so the chain can't see them).
inline std::atomic<std::uint32_t> g_cut_source{0u};
// The RT camera check's last confirmed jump (ssr_capture.hpp, RT builds: the frame after the cut), SteadyNowMs(); 0 =
// none. Read only by the test build's cut pictures (cut_pictures.hpp, Dec 4 2026 night).
inline std::atomic<std::uint64_t> g_jump_confirmed_ms{0u};
// The DLSS / FSR evaluations (vulkan_layer.cpp CameraCutCheck), for the reflection denoisers' reset (ssr_capture.hpp):
// SteadyNowMs() of the last evaluation, and of the last one at which the game reset its TAA (its own cut signal, or a
// scene load). 0 = never. The evaluation of a frame runs after that frame's SSR pass, so the SSR pass sees last
// frame's. Dec 12 2026 (root cause B, notes\Features\Camera cuts.md; 228 session logs): during play every game TAA
// reset was a real camera jump, and the game's reflection-only history drops (34) never were, so the denoisers restart
// when the game's TAA reset follows its reflection drop, not at a camera move over 0.5 m / 20 deg (that check is gone).
inline std::atomic<std::uint64_t> g_frame_camera_ms{0u};
inline std::atomic<std::uint64_t> g_frame_game_reset_ms{0u};
// "stillkeep=1" (test builds, Dec 4 2026 night; Off by default): the upscaler keeps its history when the game resets it
// but the frame's own camera did not jump (vulkan_layer.cpp BridgeEvaluate). Cut pictures showed such a reset while
// walking (no camera change) followed by one smeared frame.
inline std::atomic<bool> g_keep_still_reset{false};

// The game's own reflection reset. Its SSR temporal filter (0x293BCBD8), which our denoiser
// replaces, keeps _fHistoryBlendFactor of last frame's reflection; it falls to 0 when the game
// drops that history (camera cuts). ssr_capture.hpp reads it at that pass and sets this just
// before recording our denoiser; SssrRuntime::RecordDenoise consumes it, drops the denoiser's
// history for this frame and restarts the reflection cache on the next.
inline std::atomic<bool> g_game_reflection_reset_pending{false};
inline std::atomic<std::uint32_t> g_game_reflection_resets{0u};  // for the log

// "Reset History at Camera Cuts" (UpscalerCutReset) was removed Dec 12 2026: it reset DLSS / FSR, GI and frame
// generation when the game dropped its reflection history, on the Nov 30 belief that the game's TAA keeps its history
// through some cuts. No log since shows that: during play all 34 reflection-only drops came with no camera jump, and
// every real cut came with the game's own TAA reset (notes\Features\Camera cuts.md "Root cause B").

[[nodiscard]] inline std::uint64_t SteadyNowMs() noexcept {
  return static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::milliseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
}

inline void PublishCamera(const float* view, const float* inv_view, std::uint64_t now_ms) {
  {
    const std::lock_guard lock(g_camera_mutex);
    std::memcpy(g_camera.view, view, sizeof(g_camera.view));
    std::memcpy(g_camera.inv_view, inv_view, sizeof(g_camera.inv_view));
  }
  g_camera_tick_ms.store(now_ms, std::memory_order_release);
}

// Running view -> cache-space transform. Rigid (rotation + translation), kept
// in double and re-orthonormalised every frame so it does not drift.
class CameraChain {
 public:
  enum class Reset : std::uint32_t { kNone = 0u, kFirst, kGap, kInvalid, kCut };

  // to_prev: _mVsPosToPrevVsPos[eye] as stored in the constant buffer
  // (column-major, maps a point in this frame's view space to last frame's).
  Reset Update(const float* to_prev, std::uint64_t now_ms) {
    Reset reset = Reset::kNone;
    if (!started_) {
      reset = Reset::kFirst;
    } else if (now_ms > last_ms_ && now_ms - last_ms_ > kChainMaxGapMs) {
      reset = Reset::kGap;
    }
    last_ms_ = now_ms;

    double a[16];
    bool valid = true;
    for (int i = 0; i < 16; ++i) {
      a[i] = static_cast<double>(to_prev[i]);
      valid &= std::isfinite(a[i]);
    }
    // Rigid: bottom row (0,0,0,1), unit-length orthogonal axes.
    valid = valid && std::abs(a[3]) < 1e-4 && std::abs(a[7]) < 1e-4 && std::abs(a[11]) < 1e-4
            && std::abs(a[15] - 1.0) < 1e-4;
    if (valid) {
      for (int c = 0; c < 3; ++c) {
        const double len = std::sqrt(a[c * 4] * a[c * 4] + a[c * 4 + 1] * a[c * 4 + 1]
                                     + a[c * 4 + 2] * a[c * 4 + 2]);
        valid &= std::abs(len - 1.0) < 1e-2;
      }
    }
    if (!valid && reset == Reset::kNone) reset = Reset::kInvalid;
    if (valid) {
      last_move_ = std::sqrt(a[12] * a[12] + a[13] * a[13] + a[14] * a[14]);
      last_angle_deg_ = AngleDegrees(a);
    }
    if (valid && reset == Reset::kNone) {
      // Camera cut: more than 2 m or about 40 degrees in one frame.
      if (last_move_ > 2.0 || last_angle_deg_ > 40.0) reset = Reset::kCut;
    }

    if (reset != Reset::kNone) {
      SetIdentity(m_);
      started_ = true;
    } else {
      double r[16];
      Multiply(m_, a, r);  // view_t -> view_{t-1} -> cache
      std::memcpy(m_, r, sizeof(m_));
      Orthonormalise(m_);
    }
    ++frames_;
    return reset;
  }

  // inv_view = view -> cache, view = cache -> view (column-major floats).
  void Get(float* view, float* inv_view) const {
    double inverse[16];
    RigidInverse(m_, inverse);
    for (int i = 0; i < 16; ++i) {
      inv_view[i] = static_cast<float>(m_[i]);
      view[i] = static_cast<float>(inverse[i]);
    }
  }

  [[nodiscard]] const double* Matrix() const { return m_; }
  // Diagnostics: last frame's camera motion, and the total since the last reset.
  [[nodiscard]] double LastMove() const { return last_move_; }
  [[nodiscard]] double LastAngleDegrees() const { return last_angle_deg_; }
  [[nodiscard]] double TotalAngleDegrees() const { return AngleDegrees(m_); }

  // Rigid-matrix helpers (column-major doubles), also used by WorldAnchor.
  static double AngleDegrees(const double* m) {
    const double c = std::clamp((m[0] + m[5] + m[10] - 1.0) * 0.5, -1.0, 1.0);
    return std::acos(c) * 57.29577951308232;
  }
  static void SetIdentity(double* m) {
    for (int i = 0; i < 16; ++i) m[i] = (i % 5 == 0) ? 1.0 : 0.0;
  }
  // Column-major: out = x * y.
  static void Multiply(const double* x, const double* y, double* out) {
    for (int c = 0; c < 4; ++c) {
      for (int r = 0; r < 4; ++r) {
        double sum = 0.0;
        for (int k = 0; k < 4; ++k) sum += x[k * 4 + r] * y[c * 4 + k];
        out[c * 4 + r] = sum;
      }
    }
  }
  static void Orthonormalise(double* m) {
    double* x = m;
    double* y = m + 4;
    double* z = m + 8;
    const auto normalise = [](double* v) {
      const double len = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
      if (len > 0.0) { v[0] /= len; v[1] /= len; v[2] /= len; }
    };
    normalise(x);
    const double d = x[0] * y[0] + x[1] * y[1] + x[2] * y[2];
    for (int i = 0; i < 3; ++i) y[i] -= d * x[i];
    normalise(y);
    // z = x cross y, keeping the original handedness.
    double cz[3] = {x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0]};
    const double hand = cz[0] * z[0] + cz[1] * z[1] + cz[2] * z[2];
    for (int i = 0; i < 3; ++i) z[i] = hand < 0.0 ? -cz[i] : cz[i];
    m[3] = m[7] = m[11] = 0.0;
    m[15] = 1.0;
  }
  static void RigidInverse(const double* m, double* out) {
    // Transpose the 3x3, translation = -R^T t.
    for (int c = 0; c < 3; ++c) {
      for (int r = 0; r < 3; ++r) out[c * 4 + r] = m[r * 4 + c];
      out[c * 4 + 3] = 0.0;
    }
    for (int r = 0; r < 3; ++r) {
      out[12 + r] = -(out[0 * 4 + r] * m[12] + out[1 * 4 + r] * m[13] + out[2 * 4 + r] * m[14]);
    }
    out[15] = 1.0;
  }

 private:
  double m_[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
  bool started_ = false;
  std::uint64_t last_ms_ = 0u;
  std::uint64_t frames_ = 0u;
  double last_move_ = 0.0;
  double last_angle_deg_ = 0.0;
};

// The reflection cache in the game's own world space (Nov 30). The cache space is the game's
// exact view -> world matrix (S_PASS snapshot, embedded::GameCameraForSsrFrame) on every frame
// whose snapshot matches the SSR constants' view -> previous view transform, and chained from the
// last exact one on frames without a match. So the cache doesn't drift, and it survives rotation
// cuts: a dialogue's reverse shot finds what was behind the camera already cached. The cache
// restarts only when anchoring starts or ends, after a gap, or on a teleport (more than
// kTeleportMetres in one frame). Without matches the camera chain's own space is used as before.
class WorldAnchor {
 public:
  static constexpr double kTeleportMetres = 3.0;

  struct Result {
    bool active = false;       // this frame's cache space is world space (Get)
    bool space_reset = false;  // the cache must restart (space changed, gap or teleport)
    bool exact = false;        // from the game's exact camera (not chained)
  };

  // `exact_inv_view`: the game's view -> world for this frame (column-major), or nullptr.
  // `view_to_prev`: the SSR constants' this-view -> last-view. `chain_reset`: the camera chain's
  // verdict for this frame.
  Result Update(const float* exact_inv_view, const float* view_to_prev, CameraChain::Reset chain_reset,
                std::uint64_t now_ms) {
    Result result;
    const bool gap = !active_ || chain_reset == CameraChain::Reset::kFirst
                     || chain_reset == CameraChain::Reset::kGap
                     || (now_ms > last_ms_ && now_ms - last_ms_ > kChainMaxGapMs);
    double next[16];
    if (exact_inv_view != nullptr) {
      for (int i = 0; i < 16; ++i) next[i] = static_cast<double>(exact_inv_view[i]);
      result.exact = true;
      ++exact_frames_;
    } else if (!gap && chain_reset != CameraChain::Reset::kInvalid && view_to_prev != nullptr) {
      double a[16];
      for (int i = 0; i < 16; ++i) a[i] = static_cast<double>(view_to_prev[i]);
      CameraChain::Multiply(m_, a, next);  // view_t -> view_{t-1} -> world
      CameraChain::Orthonormalise(next);
      ++chained_frames_;
    } else {
      result.space_reset = active_;  // leaving world space: the cache restarts in chain space
      active_ = false;
      ++unanchored_frames_;
      return result;
    }
    const double dx = next[12] - m_[12];
    const double dy = next[13] - m_[13];
    const double dz = next[14] - m_[14];
    result.space_reset = gap || std::sqrt(dx * dx + dy * dy + dz * dz) > kTeleportMetres;
    std::memcpy(m_, next, sizeof(m_));
    active_ = true;
    last_ms_ = now_ms;
    result.active = true;
    return result;
  }

  // The camera this frame's own motion predicts: last frame's camera x (this view -> last view),
  // view -> world, column-major. False without a camera from the last frame (research builds: the
  // check of the matched camera, ssr_capture.hpp UpdateCacheCamera).
  [[nodiscard]] bool Predict(const float* view_to_prev, double* predicted) const {
    if (!active_ || view_to_prev == nullptr) return false;
    double a[16];
    for (int i = 0; i < 16; ++i) a[i] = static_cast<double>(view_to_prev[i]);
    CameraChain::Multiply(m_, a, predicted);
    return true;
  }

  // inv_view = view -> world, view = world -> view (column-major floats).
  void Get(float* view, float* inv_view) const {
    double inverse[16];
    CameraChain::RigidInverse(m_, inverse);
    for (int i = 0; i < 16; ++i) {
      inv_view[i] = static_cast<float>(m_[i]);
      view[i] = static_cast<float>(inverse[i]);
    }
  }

  // For the log: frames since the last call, then the counters restart.
  void TakeCounts(std::uint32_t* exact, std::uint32_t* chained, std::uint32_t* unanchored) {
    *exact = exact_frames_;
    *chained = chained_frames_;
    *unanchored = unanchored_frames_;
    exact_frames_ = chained_frames_ = unanchored_frames_ = 0u;
  }

 private:
  double m_[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
  bool active_ = false;
  std::uint64_t last_ms_ = 0u;
  std::uint32_t exact_frames_ = 0u;
  std::uint32_t chained_frames_ = 0u;
  std::uint32_t unanchored_frames_ = 0u;
};

// Set by the SSR capture each frame: true while the reflection cache lives in world space
// (WorldAnchor). Then the game's own reflection reset (a camera cut) restarts only the
// denoiser, not the cache.
inline std::atomic<bool> g_cache_world_anchored{false};
// The denoiser's history restarts (camera cuts, gaps), separate from the cache's own restart
// (g_cache_reset_request) so the world-space cache can outlive a cut.
inline std::atomic<bool> g_denoise_reset_request{false};

// False if no fresh capture exists.
[[nodiscard]] inline bool CopyCamera(CameraMatrices* out, std::uint64_t now_ms) {
  const auto tick = g_camera_tick_ms.load(std::memory_order_acquire);
  if (tick == 0u || (now_ms > tick && now_ms - tick > GapLimitMs(kCameraMaxAgeMs))) return false;
  const std::lock_guard lock(g_camera_mutex);
  *out = g_camera;
  return true;
}

// ---- Captured game normals (written at the SSR dispatch, read by SSGI) -----
// The SSR pass's normal target (R32_UINT: 30-bit stereographic normal + 2 flag
// bits) is copied into a private image each time SSSR records. A replaced
// image is destroyed only after many records, so a view published here stays
// valid for any frame that picks it up.
inline std::atomic<std::uint64_t> g_normal_view{0u};   // VkImageView, GENERAL layout
inline std::atomic<std::uint32_t> g_normal_width{0u};
inline std::atomic<std::uint32_t> g_normal_height{0u};
inline std::atomic<std::uint64_t> g_normal_tick_ms{0u};  // steady-clock ms of the last copy
// RT GI (research builds, Dec 2): the RT reflection pass's GI image of this frame (VkImageView, GENERAL;
// detroit_rt_gi) and when it was recorded (steady-clock ms). Read by the SSGI chain (adapter_runtime).
// The image belongs to an RT slot, destroyed only many records after it is replaced.
inline std::atomic<std::uint64_t> g_rt_gi_view{0u};
inline std::atomic<std::uint64_t> g_rt_gi_tick_ms{0u};

// ---- Status for the overlay ------------------------------------------------
enum class Status : std::uint32_t {
  kOff = 0u,
  kWaitingForSsr = 1u,  // enabled, but the game has not run its SSR pass yet
  kActive = 2u,
  kGameFallback = 3u,   // the game's SSR ran because a precondition failed
  kUnavailable = 4u,    // pipelines or resources could not be created
};
inline std::atomic<std::uint32_t> g_status{0u};
// Why the game's SSR was kept; see FallbackReason below.
inline std::atomic<std::uint32_t> g_fallback_reason{0u};

enum class FallbackReason : std::uint32_t {
  kNone = 0u,
  kNoMetadata = 1u,       // no command-recording metadata for this dispatch
  kBindingsMissing = 2u,  // the SSR descriptor set was not fully tracked
  kConstantsUnreadable = 3u,
  kViewportMismatch = 4u, // the SSR output size, depth size or input viewport differ
  kRuntimeRefused = 5u,   // the Vulkan runtime declined (layout unknown, resources)
};

[[nodiscard]] inline const char* StatusText(Status status, FallbackReason reason) noexcept {
  switch (status) {
    case Status::kWaitingForSsr: return "Waiting for the game's SSR pass";
    case Status::kActive: return "Active";
    case Status::kUnavailable: return "Unavailable: GPU resources could not be created (see ReShade.log)";
    case Status::kGameFallback:
      switch (reason) {
        case FallbackReason::kNoMetadata: return "Game SSR in use: dispatch state not tracked";
        case FallbackReason::kBindingsMissing: return "Game SSR in use: SSR inputs not tracked";
        case FallbackReason::kConstantsUnreadable: return "Game SSR in use: SSR constants unreadable";
        case FallbackReason::kViewportMismatch: return "Game SSR in use: unsupported SSR viewport setup";
        case FallbackReason::kRuntimeRefused: return "Game SSR in use: runtime declined (see ReShade.log)";
        default: return "Game SSR in use";
      }
    default: return "Off";
  }
}

}  // namespace renodx::games::detroitbecomehuman::dlss::sssr
