/*
 * Contact shadows for DGI: CPU-side dispatch planning for Bend Studio's
 * screen-space shadows (BuildDispatchList from bend_sss_cpu.h), plus the folding
 * of its dispatches into the single dispatch that
 * detroit_contact_shadows.comp.vk.glsl decodes.
 *
 * Copyright 2023 Sony Interactive Entertainment.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * Modified for DGI (2026): moved into the DGI namespace, std::min/max instead
 * of Bend's helpers, const-correct parameters, and FoldDispatchList added.
 * BuildDispatchList's logic is unchanged.
 */

#pragma once

#include <algorithm>
#include <array>
#include <cstdint>

namespace renodx::games::detroitbecomehuman::dlss::contact {

inline constexpr int kWaveSize = 64;

struct DispatchData {
  int wave_count[3] = {};   // vkCmdDispatch group counts X/Y/Z (X is always kWaveSize)
  int wave_offset[2] = {};  // passed to the shader; differs per dispatch
};

struct DispatchList {
  float light_coordinate[4] = {};  // passed to the shader; the same for all dispatches
  std::array<DispatchData, 8u> dispatch = {};
  int dispatch_count = 0;
};

// light_projection: homogeneous clip-space light, {light} * ViewProjection without
// the w divide; {light} = (normalised direction to the light, 0) for a directional
// light, (position, 1) for a point or spot light.
// viewport_size: render target width / height.
// min_bounds / max_bounds: inclusive screen bounds of the light ((0,0) and
// (width, height) for full screen).
// expanded_z_range: true when clip z/w is in [-1, 1] (not Vulkan).
[[nodiscard]] inline DispatchList BuildDispatchList(
    const float light_projection[4], const int viewport_size[2], const int min_bounds[2],
    const int max_bounds[2], bool expanded_z_range = false, int wave_size = kWaveSize) {
  DispatchList result = {};

  // Floating-point division in the shader has a practical precision limit when the
  // light is *very* far off screen (~1M pixels+), so the light XY uses an adjusted w
  float xy_light_w = light_projection[3];
  const float fp_limit = 0.000002f * static_cast<float>(wave_size);

  if (xy_light_w >= 0 && xy_light_w < fp_limit) {
    xy_light_w = fp_limit;
  } else if (xy_light_w < 0 && xy_light_w > -fp_limit) {
    xy_light_w = -fp_limit;
  }

  // Precise XY pixel coordinates of the light
  result.light_coordinate[0] = ((light_projection[0] / xy_light_w) * +0.5f + 0.5f)
                               * static_cast<float>(viewport_size[0]);
  result.light_coordinate[1] = ((light_projection[1] / xy_light_w) * -0.5f + 0.5f)
                               * static_cast<float>(viewport_size[1]);
  result.light_coordinate[2] =
      light_projection[3] == 0 ? 0 : (light_projection[2] / light_projection[3]);
  result.light_coordinate[3] = light_projection[3] > 0 ? 1 : -1;

  if (expanded_z_range) {
    result.light_coordinate[2] = result.light_coordinate[2] * 0.5f + 0.5f;
  }

  const int light_xy[2] = {static_cast<int>(result.light_coordinate[0] + 0.5f),
                           static_cast<int>(result.light_coordinate[1] + 0.5f)};

  // Make the bounds inclusive, relative to the light
  const int biased_bounds[4] = {
      min_bounds[0] - light_xy[0],
      -(max_bounds[1] - light_xy[1]),
      max_bounds[0] - light_xy[0],
      -(min_bounds[1] - light_xy[1]),
  };

  // Process 4 quadrants around the light centre. Each forms a rectangle with one
  // corner on the light XY coordinate; a non-square rectangle is broken in two on
  // the larger axis. 0 = bottom left, 1 = bottom right, 2 = top left, 3 = top right
  for (int q = 0; q < 4; q++) {
    // Quads 0 and 3 need to be +1 vertically, 1 and 2 need to be +1 horizontally
    const bool vertical = q == 0 || q == 3;

    // Bounds relative to the quadrant
    const int bounds[4] = {
        std::max(0, ((q & 1) ? biased_bounds[0] : -biased_bounds[2])) / wave_size,
        std::max(0, ((q & 2) ? biased_bounds[1] : -biased_bounds[3])) / wave_size,
        std::max(0, (((q & 1) ? biased_bounds[2] : -biased_bounds[0])
                     + wave_size * (vertical ? 1 : 2) - 1))
            / wave_size,
        std::max(0, (((q & 2) ? biased_bounds[3] : -biased_bounds[1])
                     + wave_size * (vertical ? 2 : 1) - 1))
            / wave_size,
    };

    if ((bounds[2] - bounds[0]) > 0 && (bounds[3] - bounds[1]) > 0) {
      const int bias_x = (q == 2 || q == 3) ? 1 : 0;
      const int bias_y = (q == 1 || q == 3) ? 1 : 0;

      DispatchData& disp = result.dispatch[result.dispatch_count++];

      disp.wave_count[0] = wave_size;
      disp.wave_count[1] = bounds[2] - bounds[0];
      disp.wave_count[2] = bounds[3] - bounds[1];
      disp.wave_offset[0] = ((q & 1) ? bounds[0] : -bounds[2]) + bias_x;
      disp.wave_offset[1] = ((q & 2) ? -bounds[3] : bounds[1]) + bias_y;

      // The far corner of this quadrant relative to the light: where the diagonal
      // light ray intersects the edge of the bounds
      int axis_delta = +biased_bounds[0] - biased_bounds[1];
      if (q == 1) axis_delta = +biased_bounds[2] + biased_bounds[1];
      if (q == 2) axis_delta = -biased_bounds[0] - biased_bounds[3];
      if (q == 3) axis_delta = -biased_bounds[2] + biased_bounds[3];

      axis_delta = (axis_delta + wave_size - 1) / wave_size;

      if (axis_delta > 0) {
        DispatchData& disp2 = result.dispatch[result.dispatch_count++];

        // Take a copy of the current volume
        disp2 = disp;

        if (q == 0) {
          // Split on Y, split becomes -1 larger on x
          disp2.wave_count[2] = std::min(disp.wave_count[2], axis_delta);
          disp.wave_count[2] -= disp2.wave_count[2];
          disp2.wave_offset[1] = disp.wave_offset[1] + disp.wave_count[2];
          disp2.wave_offset[0]--;
          disp2.wave_count[1]++;
        }
        if (q == 1) {
          // Split on X, split becomes +1 larger on y
          disp2.wave_count[1] = std::min(disp.wave_count[1], axis_delta);
          disp.wave_count[1] -= disp2.wave_count[1];
          disp2.wave_offset[0] = disp.wave_offset[0] + disp.wave_count[1];
          disp2.wave_count[2]++;
        }
        if (q == 2) {
          // Split on X, split becomes -1 larger on y
          disp2.wave_count[1] = std::min(disp.wave_count[1], axis_delta);
          disp.wave_count[1] -= disp2.wave_count[1];
          disp.wave_offset[0] += disp2.wave_count[1];
          disp2.wave_count[2]++;
          disp2.wave_offset[1]--;
        }
        if (q == 3) {
          // Split on Y, split becomes +1 larger on x
          disp2.wave_count[2] = std::min(disp.wave_count[2], axis_delta);
          disp.wave_count[2] -= disp2.wave_count[2];
          disp.wave_offset[1] += disp2.wave_count[2];
          disp2.wave_count[1]++;
        }

        // Remove if too small
        if (disp2.wave_count[1] <= 0 || disp2.wave_count[2] <= 0) {
          disp2 = result.dispatch[--result.dispatch_count];
        }
        if (disp.wave_count[1] <= 0 || disp.wave_count[2] <= 0) {
          disp = result.dispatch[--result.dispatch_count];
        }
      }
    }
  }

  return result;
}

// The folded form the shader reads: one vkCmdDispatch(kWaveSize, total_groups, 1);
// entry k = (wave offset x, y in pixels, group count y, first flat group index).
// BuildDispatchList returns the wave offset in units of kWaveSize pixels, while
// the shader adds it to a pixel position (group * kWaveSize + offset), so it is
// scaled here. Checked by a CPU simulation of the shader's pixel mapping: scaled,
// every screen pixel is written (bar the one under an on-screen light) for lights
// on, off and behind the screen; unscaled, most of the screen was never written.
// Rays converging toward the light write some pixels more than once (Bend's design).
struct FoldedDispatch {
  std::array<std::array<std::int32_t, 4u>, 8u> entries = {};
  std::int32_t count = 0;
  std::uint32_t total_groups = 0u;  // sum of group count y * group count z
};

[[nodiscard]] inline FoldedDispatch FoldDispatchList(const DispatchList& list) {
  FoldedDispatch folded = {};
  std::int64_t first = 0;
  for (int k = 0; k < list.dispatch_count && k < 8; ++k) {
    const auto& d = list.dispatch[static_cast<std::size_t>(k)];
    if (d.wave_count[1] <= 0 || d.wave_count[2] <= 0) continue;
    auto& entry = folded.entries[static_cast<std::size_t>(folded.count++)];
    entry = {d.wave_offset[0] * kWaveSize, d.wave_offset[1] * kWaveSize, d.wave_count[1],
             static_cast<std::int32_t>(first)};
    first += static_cast<std::int64_t>(d.wave_count[1]) * d.wave_count[2];
  }
  folded.total_groups = static_cast<std::uint32_t>(std::min<std::int64_t>(first, 65535));
  return folded;
}

}  // namespace renodx::games::detroitbecomehuman::dlss::contact
