/*
 * SPDX-License-Identifier: MIT
 *
 * Narrow, Vulkan-free entry points from the HBAO dispatch hooks
 * (ao_capture.hpp) into the Vulkan layer, which owns the device state the
 * XeGTAO passes need.
 */

#pragma once

#include <cstdint>

#include "xegtao_state.hpp"

namespace renodx::games::detroitbecomehuman::dlss::embedded {

// Recorded right after the game's HBAO dispatch (its set 0 still bound:
// binding 0 = full-resolution depth).
struct XegtaoTraceInfo {
  std::uint64_t command_buffer = 0u;
  std::uint64_t game_pipeline_layout = 0u;  // the HBAO dispatch's layout
  std::uint32_t depth_width = 0u;
  std::uint32_t depth_height = 0u;
  std::uint32_t ao_width = 0u;   // the game's AO output size (== packed depth+AO)
  std::uint32_t ao_height = 0u;
  xegtao::Constants constants = {};
};

// Recorded in place of the game's HBAO blur (its set 0 still bound:
// binding 16 = OutOcclusion).
struct XegtaoResolveInfo {
  std::uint64_t command_buffer = 0u;
  std::uint64_t game_pipeline_layout = 0u;  // the blur dispatch's layout
  std::uint32_t ao_width = 0u;
  std::uint32_t ao_height = 0u;
};

// Records the depth prefilter and the XeGTAO main pass. False = nothing was
// recorded (the game's HBAO result stays in use).
[[nodiscard]] bool RecordXegtaoTrace(const XegtaoTraceInfo& info);

// Records the denoise into the game's OutOcclusion. Succeeds only when this
// command buffer recorded a matching trace earlier; false = nothing recorded
// and the caller must let the game's blur run.
[[nodiscard]] bool RecordXegtaoResolve(const XegtaoResolveInfo& info);

}  // namespace renodx::games::detroitbecomehuman::dlss::embedded
