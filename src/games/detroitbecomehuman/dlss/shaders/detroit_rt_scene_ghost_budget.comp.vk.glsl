#version 460
#extension GL_GOOGLE_include_directive : require

// Detroit ray-traced reflections (research only; DETROIT_RT_POC builds, RtPoc=4): ghost scenery budget.
// After URTI's geometry budget (Skynizz/URTI docs/JOURNAL.md v37: "only the most important (apparent
// size) enter the RT scene, with a 30 % bonus for those already in (no back and forth)"; v67: apparent
// size = box / distance). Dec 1 source-check test: the remembered scenery cost ~5.3 of ~9.5 ms with
// 3,800-4,500 ghosts. URTI counts its budget in vertices; ours counts ghosts (instances in the top
// level), which is what the measured cost followed.
// One workgroup, after the ghost clear and before the ghost append: from LAST frame's histogram of
// ghosts by importance (the append fills it, the 30 % bonus included) the lowest bucket that still
// fits the budget is chosen; the append leaves out ghosts below it. This fill's histogram is cleared.
// A histogram without counts (a fill skipped, the table just cleared) keeps the last threshold.
//
// SPDX-License-Identifier: MIT

layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

#include "detroit_rt_scene_ghosts.glsli"

void main() {
  const uint lane = gl_LocalInvocationID.x;
  // Same-spot copies (Dec 1; rt_poc.cpp dispatches 32 workgroups): every workgroup clears part of the
  // placed spots of the next fill's parity (this fill's instance pass writes the other half) and of this
  // fill's remembered spots (its append pass, after the barrier, writes them; the last fill's stay to be
  // read). Only while the spots are kept (bit 5).
  if ((rt_frame.ghosts_on & 32u) != 0u) {
    const uint thread = gl_WorkGroupID.x * gl_WorkGroupSize.x + lane;
    const uint threads = gl_NumWorkGroups.x * gl_WorkGroupSize.x;
    const uint placed_base = ((rt_frame.fill & 1u) ^ 1u) * kSpotPlacedCells;
    for (uint i = thread; i < kSpotPlacedCells; i += threads) rt_ghost_state.spot_placed[placed_base + i] = 0u;
    const uint ghost_base = (rt_frame.fill & 1u) * kSpotGhostCells;
    for (uint i = thread; i < kSpotGhostCells; i += threads) {
      rt_ghost_state.spot_ghost[ghost_base + i].key = 0u;
      rt_ghost_state.spot_ghost[ghost_base + i].newest = 0u;
    }
  }
  if (gl_WorkGroupID.x != 0u) return;  // the budget: workgroup 0
  const uint current = (rt_frame.fill & 1u) * kGhostBuckets;
  const uint previous = ((rt_frame.fill & 1u) ^ 1u) * kGhostBuckets;
  if (lane == 0u) {
    uint total = 0u;
    for (uint b = 0u; b < kGhostBuckets; ++b) total += rt_ghost_state.ghost_hist[previous + b];
    if (total != 0u) {
      uint threshold = 0u;
      const uint budget = rt_frame.ghost_budget;
      if (budget != 0u && total > budget) {
        // From the most important bucket down: every bucket that still fits is kept.
        uint kept = 0u;
        int b = int(kGhostBuckets) - 1;
        for (; b >= 0; --b) {
          const uint n = rt_ghost_state.ghost_hist[previous + uint(b)];
          if (kept + n > budget) break;
          kept += n;
        }
        threshold = uint(b + 1);
      }
      rt_ghost_state.ghost_budget_threshold = threshold;
      rt_ghost_state.ghost_budget_total = total;
    }
  }
  // This fill's counts start at 0 (the other half, read above, stays for a skipped fill).
  rt_ghost_state.ghost_hist[current + lane] = 0u;
}
