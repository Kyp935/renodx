// Shared per-frame data ("frame context"; rebuild Phase 2, Dec 11 2026; design: notes\Reference\Frame context.md).
//
// One snapshot per game frame (the TAA frame whose camera the jitter matched in BridgeEvaluate): the camera matrices
// and the projection values derived from them, and that frame's sun. Step 1 (test builds only): the snapshot is
// committed and compared with the old shared values many features read (the projection atomics in ssgi_state.hpp: D1,
// also frame generation's tan / depth_c: D9; the published sun contact::g_sun: D3), and the differences are counted
// and logged every 10 s ("Detroit frame context:"). Nothing reads the snapshot yet; release builds do not include it.
// Step 2 switches readers to it one by one, Step 3 removes the old copies.

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <format>
#include <mutex>
#include <string>

namespace renodx::games::detroitbecomehuman::dlss::frame_context {

struct FrameSnapshot {
  std::uint64_t frame = 0u;  // commit number (one per TAA frame with a matched camera)
  bool camera_valid = false;
  std::array<float, 16u> view = {};
  std::array<float, 16u> inv_view = {};
  std::array<float, 16u> projection = {};  // _mNoJitterProjection, column-major
  float tan_half_fov_x = 0.f;              // 1 / p[0]
  float tan_half_fov_y = 0.f;              // 1 / p[5]
  float near_plane = 0.f;                  // p[14] ("near" is a Windows macro)
  float depth_c = 0.f;                     // p[10]
  bool sun_active = false;
  std::array<float, 3u> sun_direction = {};
  std::array<float, 16u> sun_cascade0 = {};
};

struct Store {
  std::mutex mutex;
  std::array<FrameSnapshot, 4u> ring = {};
  std::uint64_t commits = 0u;
};
inline Store g_store;

// Commits this frame's snapshot (the caller fills everything but the number). Returns its number.
inline std::uint64_t Commit(FrameSnapshot snapshot) {
  const std::lock_guard lock(g_store.mutex);
  snapshot.frame = ++g_store.commits;
  g_store.ring[snapshot.frame % g_store.ring.size()] = snapshot;
  return snapshot.frame;
}

// The newest committed snapshot (false: none yet).
[[nodiscard]] inline bool Last(FrameSnapshot* out) {
  const std::lock_guard lock(g_store.mutex);
  if (g_store.commits == 0u || out == nullptr) return false;
  *out = g_store.ring[g_store.commits % g_store.ring.size()];
  return true;
}

// ---- Step 1 compare (test builds) ------------------------------------------------------------------------------------
struct CompareCounts {
  std::atomic<std::uint64_t> frames{0u};          // TAA frames that asked for a camera
  std::atomic<std::uint64_t> committed{0u};       // ... with a matched camera (a snapshot)
  std::atomic<std::uint64_t> projection_diff{0u};  // D1 / D9: the projection atomics are another camera's
  std::atomic<std::uint64_t> projection_unset{0u};
  std::atomic<std::uint32_t> worst_rel_ppm{0u};    // largest relative difference seen (parts per million)
  std::atomic<std::uint64_t> sun_compared{0u};
  std::atomic<std::uint64_t> sun_diff{0u};         // D3: the published sun is another capture's
  std::atomic<std::uint64_t> sun_missing{0u};      // this frame has a sun, nothing published (or the reverse)
  std::atomic<std::uint64_t> last_log_ms{0u};
};
inline CompareCounts g_compare;

[[nodiscard]] inline float RelativeDiff(float a, float b) {
  const float scale = std::max(std::abs(a), std::abs(b));
  return scale > 1.0e-12f ? std::abs(a - b) / scale : 0.f;
}

// Compares the old projection atomics with this frame's (D1 / D9). True: they differ (more than 1e-4 relative).
inline bool CompareProjection(const FrameSnapshot& s, float old_tan_x, float old_tan_y, float old_near,
                              float old_depth_c) {
  if (old_tan_x == 0.f && old_tan_y == 0.f) {
    g_compare.projection_unset.fetch_add(1u, std::memory_order_relaxed);
    return false;
  }
  const float worst = std::max(std::max(RelativeDiff(s.tan_half_fov_x, old_tan_x), RelativeDiff(s.tan_half_fov_y, old_tan_y)),
                               std::max(RelativeDiff(s.near_plane, old_near), RelativeDiff(s.depth_c, old_depth_c)));
  const auto ppm = static_cast<std::uint32_t>(std::min(worst * 1.0e6f, 4.0e9f));
  std::uint32_t seen = g_compare.worst_rel_ppm.load(std::memory_order_relaxed);
  while (ppm > seen && !g_compare.worst_rel_ppm.compare_exchange_weak(seen, ppm, std::memory_order_relaxed)) {
  }
  if (worst > 1.0e-4f) {
    g_compare.projection_diff.fetch_add(1u, std::memory_order_relaxed);
    return true;
  }
  return false;
}

// Compares the published sun (contact::g_sun, copied by the caller) with this frame's (D3).
inline void CompareSun(const FrameSnapshot& s, bool published_active, const float* published_direction,
                       const float* published_cascade0) {
  if (!s.sun_active && !published_active) return;
  g_compare.sun_compared.fetch_add(1u, std::memory_order_relaxed);
  if (s.sun_active != published_active) {
    g_compare.sun_missing.fetch_add(1u, std::memory_order_relaxed);
    return;
  }
  float worst = 0.f;
  for (int i = 0; i < 3; ++i) worst = std::max(worst, std::abs(s.sun_direction[i] - published_direction[i]));
  for (int i = 0; i < 16; ++i) worst = std::max(worst, RelativeDiff(s.sun_cascade0[i], published_cascade0[i]));
  if (worst > 1.0e-4f) g_compare.sun_diff.fetch_add(1u, std::memory_order_relaxed);
}

// The 10 s line (empty when it is not time yet).
[[nodiscard]] inline std::string CompareText(std::uint64_t now_ms) {
  std::uint64_t last = g_compare.last_log_ms.load(std::memory_order_relaxed);
  if (last != 0u && now_ms - last < 10000u) return {};
  const std::uint64_t window_start = last;
  if (!g_compare.last_log_ms.compare_exchange_strong(last, now_ms)) return {};
  last = window_start;
  if (last == 0u) return {};  // first call: start the window
  return std::format(
      "10 s check (step 1, compare only): TAA frames {}, with this frame's camera {}; the shared projection values "
      "(SSGI / contact / FSR / frame generation read them) were another camera's on {} (unset {}; largest relative "
      "difference {:.4f} %); the published sun compared on {}: another capture's {}, present on one side only {}",
      g_compare.frames.exchange(0u), g_compare.committed.exchange(0u), g_compare.projection_diff.exchange(0u),
      g_compare.projection_unset.exchange(0u), g_compare.worst_rel_ppm.exchange(0u) / 1.0e4,
      g_compare.sun_compared.exchange(0u), g_compare.sun_diff.exchange(0u), g_compare.sun_missing.exchange(0u));
}

}  // namespace renodx::games::detroitbecomehuman::dlss::frame_context
