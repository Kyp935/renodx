/*
 * SPDX-License-Identifier: MIT
 *
 * Aim test 3 (Dec 6 2026, the author's aim offset at low resolution scale; TEST ONLY, remove before release):
 * the render camera of the last upscaled frame. vulkan_layer.cpp publishes it from the S_PASS snapshot it
 * matched for the upscaler; addon.cpp's "Get screen position" log (namespace screen_probe) projects the
 * same world point with it, to compare with what the game's scripts get.
 */

#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <mutex>

namespace renodx::games::detroitbecomehuman::dlss::aim_probe {

struct RenderCamera {
  bool valid = false;
  std::array<float, 16> projection = {};  // _mNoJitterProjection[0], column-major for column vectors
  std::array<float, 16> view = {};        // world to view
  float jitter_x = 0.f;                   // render pixels
  float jitter_y = 0.f;
  std::uint32_t render_width = 0u;
  std::uint32_t render_height = 0u;
  std::uint64_t count = 0u;  // frames published so far
};

inline std::mutex g_mutex;
inline RenderCamera g_camera = {};
// Set by addon.cpp once its hook is in; until then nothing is published.
inline std::atomic_bool g_wanted{false};

inline void Publish(const std::array<float, 16>& projection, const std::array<float, 16>& view, float jitter_x,
                    float jitter_y, std::uint32_t render_width, std::uint32_t render_height) {
  if (!g_wanted.load(std::memory_order_relaxed)) return;
  const std::lock_guard lock(g_mutex);
  g_camera.valid = true;
  g_camera.projection = projection;
  g_camera.view = view;
  g_camera.jitter_x = jitter_x;
  g_camera.jitter_y = jitter_y;
  g_camera.render_width = render_width;
  g_camera.render_height = render_height;
  ++g_camera.count;
}

[[nodiscard]] inline RenderCamera Copy() {
  const std::lock_guard lock(g_mutex);
  return g_camera;
}

}  // namespace renodx::games::detroitbecomehuman::dlss::aim_probe
