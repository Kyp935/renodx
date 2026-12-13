/*
 * SPDX-License-Identifier: MIT
 *
 * Narrow, Vulkan-free entry point from the SSR dispatch hook (ssr_capture.hpp)
 * into the Vulkan layer, which owns the device state the SSSR passes need.
 */

#pragma once

#include <cstdint>

#include "sssr_state.hpp"

namespace renodx::games::detroitbecomehuman::dlss::embedded {

struct SssrDispatchInfo {
  std::uint64_t command_buffer = 0u;
  // The pipeline layout the game bound its SSR descriptor set 0 with.
  std::uint64_t game_pipeline_layout = 0u;
  // Size of the game's depth image == SSR output size (checked by the caller).
  std::uint32_t width = 0u;
  std::uint32_t height = 0u;
  // The game's own dispatch dimensions (8x8 groups).
  std::uint32_t groups_x = 0u;
  std::uint32_t groups_y = 0u;
  // Size of the game's SSR normal target (binding 1); 0 = do not capture it.
  std::uint32_t normal_width = 0u;
  std::uint32_t normal_height = 0u;
  // true = also write the reflection denoiser's guide (RecordSssrDenoise follows).
  bool denoise = false;
  sssr::Constants constants = {};
  // Research builds (DETROIT_RT_POC): the RT reflection pass instead of SSSR (see SssrRecordInfo).
  std::uint32_t rt_mode = 0u;
};

// The game's SSR temporal filter dispatch (0x293BCBD8), its set 0 still bound.
struct SssrDenoiseDispatchInfo {
  std::uint64_t command_buffer = 0u;
  std::uint64_t game_pipeline_layout = 0u;  // the temporal dispatch's layout
  // Size of the game's filtered output (binding 16) == the traced size.
  std::uint32_t width = 0u;
  std::uint32_t height = 0u;
};

// Records the hi-Z pyramid build and the SSSR trace into `command_buffer` at
// the current position. Succeeds only if everything needed exists; on false
// nothing was recorded and the caller must let the game's dispatch run.
// Never touches descriptor set 0 or push constants: the private pipeline layout
// is compatible with the game's, so the game's bindings stay valid.
[[nodiscard]] bool RecordSssr(const SssrDispatchInfo& info);

// Records the reflection denoiser in place of the game's SSR temporal filter.
// Succeeds only when this command buffer recorded a trace with the guide
// earlier; false = nothing recorded and the caller must let the game's filter run.
[[nodiscard]] bool RecordSssrDenoise(const SssrDenoiseDispatchInfo& info);

// The game's exact camera for the frame whose SSR pass is running: a recent S_PASS camera
// snapshot (vulkan_layer.cpp CaptureCameraSnapshot) whose previous view x inverse view equals
// `view_to_prev`, the SSR constants' _mVsPosToPrevVsPos for this frame (column-major). On true,
// `view` = world -> view space and `inv_view` = view -> world space (column-major, the game's
// _mView / _mInvView). False when no snapshot matches (none are kept unless the reflection cache
// or frame generation is on).
// `prefer_inv_view` (view -> world, column-major doubles; nullptr = the newest match as before): when
// several snapshots match, the one within 0.3 mm / 0.002 deg of this camera wins. With a still camera
// the game's other views that hold still match too (Dec 4 2026, RT builds: a third of the frames at
// the author's glass wall took another view's camera, and the off-screen reflections dropped out).
// `game_frame` (Dec 12 2026, band-aid item 22; nullptr = unknown, as before): the game frame the SSR pass is recorded in
// (game_frame::Read). Then only snapshots last seen in that frame count (no age limit), and `frame_matched` (optional)
// says the result is that frame's own camera.
[[nodiscard]] bool GameCameraForSsrFrame(const float* view_to_prev, float* view, float* inv_view,
                                         const double* prefer_inv_view = nullptr,
                                         const std::uint32_t* game_frame = nullptr, bool* frame_matched = nullptr);

// RT builds' camera check (Dec 4 2026 night; the author's frozen camera showed "jumps" of 15.87 m / 81 deg every 25-45 s
// while frame generation's camera chain never broke): is a snapshot far from the followed camera another view the game
// draws beside it, not a cut? True when the candidate camera (`candidate_inv_view`, within 10 cm / 2 deg) was already
// kept before the followed camera's latest snapshot (within `followed_move` metres / `followed_turn` degrees of
// `followed_inv_view`): the game still drew the followed camera after it. At a real cut the new camera appears only
// after the old one's last snapshot. `followed_since` (a capture order, 0 = none): the followed camera must also have
// been seen after it (a second far frame in a row: the followed camera was drawn again since the first; after a switch
// to a view the game already drew beside it, such as the camera it holds while frozen, it is not). Snapshots of the
// last 400 ms. `check` (optional) gets the details for the log and `captures_now` for the next frame's call.
struct OtherViewCheck {
  std::uint64_t captures_now = 0u;           // the capture order at this check
  std::uint32_t followed_snapshots = 0u;     // ring entries of the followed camera
  std::uint32_t candidate_snapshots = 0u;    // ring entries of the candidate camera
  std::uint32_t followed_captures_ago = 0u;  // captures since the followed camera was last seen
  std::uint32_t candidate_lead = 0u;         // captures between the candidate's first and the followed camera's last
  std::uint32_t followed_age_ms = 0u;
  std::uint32_t candidate_age_ms = 0u;
};
[[nodiscard]] bool CameraIsOtherView(const double* followed_inv_view, double followed_move, double followed_turn,
                                     const float* candidate_inv_view, std::uint64_t followed_since,
                                     OtherViewCheck* check = nullptr);

}  // namespace renodx::games::detroitbecomehuman::dlss::embedded
