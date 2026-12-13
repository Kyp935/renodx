#version 460
#extension GL_GOOGLE_include_directive : require

// Detroit ray-traced reflections (research only; DETROIT_RT_POC builds, RtPoc=4): ghost scenery,
// pass 2. One thread per ghost entry: a static object not placed this frame, seen at that spot in at
// least min_stable fills and placed within the last `lifetime` fills, whose mesh is still alive with
// the same generation, goes into the next free instance slot with this frame's view (view * world).
// Mask 0x01 (static), back faces not culled, as the CPU's static instances.
//
// SPDX-License-Identifier: MIT

layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

struct JobLite {  // detroit_rt_scene_instances' Job (the 64-bit matrix address as two words)
  uint matrix_lo;
  uint matrix_hi;
  uint instance;
  uint flags;  // bit 31: a static mesh; bits 0-23: its mesh id
};
layout(set = 2, binding = 1, std430) readonly buffer Jobs {
  uint job_count;
  uint capacity;
  uint pad1;
  uint pad2;
  JobLite jobs[];
};

struct Instance {  // VkAccelerationStructureInstanceKHR
  vec4 row0;
  vec4 row1;
  vec4 row2;
  uint custom_index_and_mask;
  uint sbt_offset_and_flags;
  uint reference_low;
  uint reference_high;
};
layout(set = 2, binding = 2, std430) buffer Instances {
  Instance instances[];
};

#include "detroit_rt_scene_ghosts.glsli"

// The trace's frame counters (detroit_rt_common.glsli): word kRtFrameStats + 47 = ghosts the budget
// left out this frame (copied and cleared at each SSR pass before these passes run).
layout(set = 2, binding = 4, std430) buffer RtMemoryStats { uint rt_memory_stats[]; };
const uint kRtFrameStatsBase = 8u;  // detroit_rt_common.glsli kRtFrameStats

// Same-spot copies (Dec 1): is a placed static object noted at this spot (this fill's half)?
bool PlacedSpotAt(vec3 origin, vec3 centre, int size_step) {
  const uint h = SpotHash(origin, centre, size_step, 1u);
  const uint key = SpotKey(h);
  const uint base = (rt_frame.fill & 1u) * kSpotPlacedCells;
  for (uint probe = 0u; probe < kSpotProbes; ++probe) {
    const uint stored = rt_ghost_state.spot_placed[base + ((h + probe) & (kSpotPlacedCells - 1u))];
    if (stored == key) return true;
    if (stored == 0u) return false;
  }
  return false;
}

// Notes this remembered object's spot and its last fill in this fill's half (the next fill reads it).
void NoteGhostSpot(vec3 origin, vec3 centre, int size_step, uint last_fill) {
  const uint h = SpotHash(origin, centre, size_step, 2u);
  const uint key = SpotKey(h);
  const uint base = (rt_frame.fill & 1u) * kSpotGhostCells;
  for (uint probe = 0u; probe < kSpotProbes; ++probe) {
    const uint s = base + ((h + probe) & (kSpotGhostCells - 1u));
    const uint previous = atomicCompSwap(rt_ghost_state.spot_ghost[s].key, 0u, key);
    if (previous == 0u || previous == key) {
      atomicMax(rt_ghost_state.spot_ghost[s].newest, last_fill);
      return;
    }
  }
}

// The newest fill that placed a remembered object at this spot, as noted by the last fill (0: none).
uint NewestGhostAt(vec3 origin, vec3 centre, int size_step) {
  const uint h = SpotHash(origin, centre, size_step, 2u);
  const uint key = SpotKey(h);
  const uint base = ((rt_frame.fill & 1u) ^ 1u) * kSpotGhostCells;
  for (uint probe = 0u; probe < kSpotProbes; ++probe) {
    const RtSpot stored = rt_ghost_state.spot_ghost[base + ((h + probe) & (kSpotGhostCells - 1u))];
    if (stored.key == key) return stored.newest;
    if (stored.key == 0u) return 0u;
  }
  return 0u;
}

void main() {
  const uint index = gl_GlobalInvocationID.x;
  if (index >= kGhostCells || (rt_frame.ghosts_on & 1u) == 0u) return;
  // Appended in the last frame? (URTI's 30 % bonus.) Cleared now; set again below when appended.
  const uint budget_word = index >> 5u;
  const uint budget_bit = 1u << (index & 31u);
  const bool was_in = (rt_ghost_state.ghost_in_budget[budget_word] & budget_bit) != 0u;
  if (was_in) atomicAnd(rt_ghost_state.ghost_in_budget[budget_word], ~budget_bit);
  if (rt_frame.placeholder_lo == 0u && rt_frame.placeholder_hi == 0u) return;
  const RtGhost g = rt_ghost_state.ghosts[index];
  if (g.key == 0u) return;
  const uint age = rt_frame.fill - g.last_fill;
  if (age == 0u || age > rt_frame.lifetime) return;  // placed this frame (under this key), or too old
  const uint id = g.id_stable & 0xFFFFFFu;
  if (id == 0u || id >= kGhostIds || id >= uint(rt_alive.length())) return;
  const uvec4 alive = rt_alive[id];
  if ((alive.w & 1u) == 0u || alive.z != g.gen || (alive.x == 0u && alive.y == 0u)) {
    // A remembered object whose mesh was dropped (mesh store full) or rebuilt: a hole in the
    // off-screen scenery (counted when it would have been a ghost).
    if ((g.id_stable >> 24u) >= rt_frame.min_stable) atomicAdd(rt_ghost_state.ghost_lost, 1u);
    return;
  }
  // The address must fit its check (rt_poc.cpp AliveEntry): a torn read while the CPU moves a mesh
  // (compaction) is skipped for this frame instead of placing a half-old, half-new address.
  if ((alive.w >> 8u) != ((alive.x ^ alive.y) & 0xFFFFFFu)) return;
  const mat4 world = mat4(vec4(g.row0.x, g.row1.x, g.row2.x, 0.0), vec4(g.row0.y, g.row1.y, g.row2.y, 0.0),
                          vec4(g.row0.z, g.row1.z, g.row2.z, 0.0), vec4(g.row0.w, g.row1.w, g.row2.w, 1.0));
  const mat4 view_space = rt_frame.ghost_view * world;
  // Placed wins (Dec 1 flicker hunt). An entry is tied to its object only by its key (mesh, generation,
  // origin on a 2 cm grid). A tiny camera error moves the origin of an object with a far pivot into
  // another cell: the object then stores under a new key, and this entry would be appended as a
  // second copy of an object that is on screen, displaced by the error (a copy of the floor above the
  // ray starts makes the floor reflect itself). So: if this mesh is placed in this fill, look for a
  // placed instance of it at this entry's place (both in this frame's view space, so cell borders
  // and the pivot's distance do not matter). If there is one, this entry is not a ghost: it ends
  // (its cell is free again) and hands its "seen" count to the object's current entry.
  bool near_copy = false;  // a placed object of this mesh, turned the same way, within 50 cm: counted if appended
  if ((rt_frame.ghosts_on & 4u) == 0u && rt_ghost_state.placed_fill[id] == rt_frame.fill) {
    const vec3 q = view_space[3].xyz;
    const vec3 b0 = vec3(view_space[0][0], view_space[1][0], view_space[2][0]);
    const vec3 b1 = vec3(view_space[0][1], view_space[1][1], view_space[2][1]);
    const vec3 b2 = vec3(view_space[0][2], view_space[1][2], view_space[2][2]);
    const float nb = dot(b0, b0) + dot(b1, b1) + dot(b2, b2);
    // A frame whose camera disagreed with the game's (bit 3, Dec 1 test 6): this entry's place in view
    // space may be off by that much, while the placed copy's is exact: widen the check by it.
    const bool uncertain = (rt_frame.ghosts_on & 8u) != 0u;
    const float extra_move = uncertain ? clamp(rt_frame.camera_off_move, 0.0, 1.0) : 0.0;
    const float extra_turn = uncertain ? clamp(rt_frame.camera_off_turn, 0.0, 0.5) : 0.0;
    const uint n_jobs = min(job_count, capacity);
    // The CPU writes the jobs sorted by flags (rt_poc.cpp FillScene), so this mesh's placed instances
    // are one run: find its start by binary search instead of scanning every job (until Dec 1 each
    // entry of an on-screen mesh, e.g. every remembered copy of a lamp or tile, scanned all ~2,000).
    const uint target = 0x80000000u | id;
    uint lo = 0u;
    uint hi = n_jobs;
    while (lo < hi) {
      const uint mid = (lo + hi) >> 1u;
      if (jobs[mid].flags < target) {
        lo = mid + 1u;
      } else {
        hi = mid;
      }
    }
    // Wide check (Dec 4 2026 night; the author: "a big shadow going right through it vertically"): RTAO's exaggerated
    // view darkened a strip of wall from the ceiling to the floor, and it went away with the remembered objects off.
    // While walking, the camera a fill places objects with can be a few cm off (stored origins moved up to 20 mm
    // between fills), so a static object stored then sits a few cm from where it is drawn; past the 2 cm check
    // above it was appended as a second copy of an object on screen (a wall a few cm in front of the real one, hit
    // at once by every AO ray from it). With bit 6, the nearest placed instance of this mesh turned the same way,
    // within a quarter of the object's size (box half diagonal x scale; at most 25 cm, + the 0.17 deg and the
    // uncertain camera terms), is this entry's object too. Two real objects of one mesh turned the same way lie
    // that close only when stacked (plates, thin slats); their remembered copies may then merge into one.
    // Frame words 325-327 count it (rt_poc.cpp: "wide check").
    const bool wide = (rt_frame.ghosts_on & 64u) != 0u;
    const vec4 wide_box = rt_ghost_state.ghost_box[id];
    const float wide_scale = max(length(world[0].xyz), max(length(world[1].xyz), length(world[2].xyz)));
    const float wide_reach = wide_box.w > 0.0 ? min(0.25, 0.25 * wide_box.w * wide_scale) : 0.0;
    uint match = 0xFFFFFFFFu;
    uint nearest = 0xFFFFFFFFu;
    float nearest_d = 1.0e30;
    for (uint j = lo; j < n_jobs; ++j) {
      if (jobs[j].flags != target) break;
      const uint inst = jobs[j].instance;
      if (inst >= capacity || inst >= uint(instances.length())) continue;
      // An instance the instance pass (or the CPU) made inactive has the identity matrix: never a match.
      if ((instances[inst].custom_index_and_mask >> 24u) == 0u) continue;
      const vec3 p = vec3(instances[inst].row0.w, instances[inst].row1.w, instances[inst].row2.w);
      // 2 cm + 0.17 deg seen from the camera (+ the camera's possible error in uncertain frames)
      const float d = distance(p, q);
      const bool tight = d <= 0.02 + extra_move + (0.003 + extra_turn) * length(p);
      if (!tight && d >= nearest_d) continue;
      const vec3 a0 = instances[inst].row0.xyz;
      const vec3 a1 = instances[inst].row1.xyz;
      const vec3 a2 = instances[inst].row2.xyz;
      const float na = dot(a0, a0) + dot(a1, a1) + dot(a2, a2);
      // The same origin with another rotation is another object.
      if (!(na > 0.0) || dot(a0, b0) + dot(a1, b1) + dot(a2, b2) < 0.99 * sqrt(na * nb)) continue;
      if (tight) {
        match = inst;
        break;
      }
      nearest = inst;
      nearest_d = d;
    }
    if (match == 0xFFFFFFFFu && nearest != 0xFFFFFFFFu) {
      const vec3 p = vec3(instances[nearest].row0.w, instances[nearest].row1.w, instances[nearest].row2.w);
      const float reach = wide_reach + extra_move + (0.003 + extra_turn) * length(p);
      if (wide && nearest_d <= reach) {
        match = nearest;
        atomicAdd(rt_memory_stats[kRtFrameStatsBase + 325u], 1u);
        atomicMax(rt_memory_stats[kRtFrameStatsBase + 326u], uint(nearest_d * 1000.0 + 0.5));
      } else if (nearest_d <= max(reach, 0.5)) {
        near_copy = true;  // counted if appended (word 327)
      }
    }
    if (match != 0xFFFFFFFFu) {
      const uint inst = match;
      const vec3 p = vec3(instances[inst].row0.w, instances[inst].row1.w, instances[inst].row2.w);
      const vec3 a0 = instances[inst].row0.xyz;
      const vec3 a1 = instances[inst].row1.xyz;
      const vec3 a2 = instances[inst].row2.xyz;
      const uint own = instances[inst].custom_index_and_mask & 0xFFFFFFu;
      if (own != 0u && own - 1u != index && own - 1u < kGhostCells) {
        const uint other = rt_ghost_state.ghosts[own - 1u].id_stable;
        if ((other >> 24u) < (g.id_stable >> 24u)) {
          rt_ghost_state.ghosts[own - 1u].id_stable = (other & 0xFFFFFFu) | (g.id_stable & 0xFF000000u);
        }
        rt_ghost_state.ghosts[index].id_stable = id;  // seen count 0
        rt_ghost_state.ghosts[index].last_fill = rt_frame.fill - rt_frame.lifetime - 1u;  // ended
      } else {
        // The object has no entry of its own this fill (not stored): this one stays its entry, with
        // the object's matrix of this frame (until Dec 1 it kept the old one, up to 2 cm + 0.3 % and
        // ~10 deg off, and that is what stayed when the object left the view). Not refreshed with a
        // camera that disagreed with the game's (nothing is stored then, so every placed object of a
        // remembered mesh lands here): the stored matrix is the better one.
        rt_ghost_state.ghosts[index].last_fill = rt_frame.fill;
        if (!uncertain) {
          const mat4 placed_view = mat4(vec4(a0.x, a1.x, a2.x, 0.0), vec4(a0.y, a1.y, a2.y, 0.0),
                                        vec4(a0.z, a1.z, a2.z, 0.0), vec4(p, 1.0));
          const mat4 placed_world = rt_frame.ghost_inv_view * placed_view;
          const vec4 w0 = vec4(placed_world[0][0], placed_world[1][0], placed_world[2][0], placed_world[3][0]);
          const vec4 w1 = vec4(placed_world[0][1], placed_world[1][1], placed_world[2][1], placed_world[3][1]);
          const vec4 w2 = vec4(placed_world[0][2], placed_world[1][2], placed_world[2][2], placed_world[3][2]);
          if (!any(isnan(w0)) && !any(isnan(w1)) && !any(isnan(w2)) && !any(isinf(w0)) && !any(isinf(w1))
              && !any(isinf(w2))) {
            rt_ghost_state.ghosts[index].row0 = w0;
            rt_ghost_state.ghosts[index].row1 = w1;
            rt_ghost_state.ghosts[index].row2 = w2;
          }
          atomicAdd(rt_ghost_state.ghost_adopted, 1u);
        }
      }
      atomicAdd(rt_ghost_state.ghost_dups, 1u);
      return;
    }
  }
  if ((g.id_stable >> 24u) < rt_frame.min_stable) {
    // Not (yet) seen staying at this spot. Counted when placed recently (frame word 49: objects that
    // left the view before they were remembered; Dec 1 off-screen work).
    if (age <= 64u) atomicAdd(rt_memory_stats[kRtFrameStatsBase + 49u], 1u);
    return;
  }
  // Budget (URTI v37 / v67): importance = the mesh's radius x the object's scale / its distance from the
  // camera (view space: the camera at the origin), x 1.3 for a ghost that was in last frame. Counted
  // for the next frame's threshold; below this frame's threshold it is left out.
  const float radius = rt_ghost_state.ghost_radius[id];
  const float scale = max(length(world[0].xyz), max(length(world[1].xyz), length(world[2].xyz)));
  // Out of reach (ours, Dec 1: remembered objects reached 8,000-9,800 and the trace 20-38 ms): no
  // reflection ray gets there. Frame word 53.
  if (rt_frame.ghost_reach > 0.0 && length(view_space[3].xyz) - radius * scale > rt_frame.ghost_reach) {
    atomicAdd(rt_memory_stats[kRtFrameStatsBase + 53u], 1u);
    return;
  }
  // Same-spot copies (Dec 1, ours; measured first: frame words 54 and 55, left out only with bit 4). The
  // other level of detail of an object is another mesh id, so the checks above never end its entry: it
  // stays as a second copy on top of the object (off-screen review 3b). A remembered object with the
  // origin, box centre and box size (+-1 step) of a placed object of another mesh is such a copy; so is
  // one matching another remembered object that was placed over kSpotCopyFills later (parts of one model
  // leave the view together and keep both). The latter uses the spots the last fill noted. (The box since
  // the first try, which matched origin + radius only and took real walls out.)
  const vec4 box = rt_ghost_state.ghost_box[id];
  if ((rt_frame.ghosts_on & 32u) != 0u && box.w > 0.0) {
    const vec3 origin = world[3].xyz;
    const vec3 centre = (world * vec4(box.xyz, 1.0)).xyz;
    const int size_step = SpotSizeStep(box.w * scale);
    const bool leave_out = (rt_frame.ghosts_on & 16u) != 0u;
    if (PlacedSpotAt(origin, centre, size_step) || PlacedSpotAt(origin, centre, size_step - 1)
        || PlacedSpotAt(origin, centre, size_step + 1)) {
      atomicAdd(rt_memory_stats[kRtFrameStatsBase + 54u], 1u);
      if (leave_out) return;
    } else {
      NoteGhostSpot(origin, centre, size_step, g.last_fill);
      const uint newest = max(NewestGhostAt(origin, centre, size_step),
                              max(NewestGhostAt(origin, centre, size_step - 1), NewestGhostAt(origin, centre, size_step + 1)));
      if (newest > g.last_fill + kSpotCopyFills) {
        atomicAdd(rt_memory_stats[kRtFrameStatsBase + 55u], 1u);
        if (leave_out) return;
      }
    }
  }
  float importance = radius > 0.0 ? radius * scale / max(length(view_space[3].xyz), 0.1) : 1.0e6;
  if (was_in) importance *= 1.3;
  const uint bucket = GhostBucket(importance);
  atomicAdd(rt_ghost_state.ghost_hist[(rt_frame.fill & 1u) * kGhostBuckets + bucket], 1u);
  if (rt_frame.ghost_budget != 0u && bucket < rt_ghost_state.ghost_budget_threshold) {
    atomicAdd(rt_memory_stats[kRtFrameStatsBase + 47u], 1u);
    return;
  }
  bool outside_view = true;
  if (rt_frame.tan_half_x > 0.0 && rt_frame.tan_half_y > 0.0) {
    const vec3 c = view_space[3].xyz;  // forward is -z
    const float r = max(radius, 0.0) * scale;
    const float depth = -c.z;
    outside_view = depth + r < 0.05
                   || abs(c.x) - r * sqrt(1.0 + rt_frame.tan_half_x * rt_frame.tan_half_x) > rt_frame.tan_half_x * depth
                   || abs(c.y) - r * sqrt(1.0 + rt_frame.tan_half_y * rt_frame.tan_half_y) > rt_frame.tan_half_y * depth;
  }
  // Dec 8 2026 (the author: "in the reflections, I can't see the sky anymore"; log: 0.1 % of first rays reached nothing,
  // 65 % hit a remembered copy): the same copies as for the shadows (reached by the view but not drawn: hidden,
  // replaced, out of date) covered the sky. They are left out of every ray now; ghosts_on bit 8 (RtPocGhostsInView=1)
  // keeps them.
  if (!outside_view && (rt_frame.ghosts_on & 256u) == 0u) return;
  const uint n = atomicAdd(rt_ghost_state.ghost_count, 1u);
  const uint slot = min(job_count, capacity) + n;
  if (slot >= capacity || slot >= uint(instances.length())) return;
  // In this frame (next frame's 30 % bonus): only when it got a slot (Dec 1 review R7).
  atomicOr(rt_ghost_state.ghost_in_budget[budget_word], budget_bit);
  // In use as a ghost this fill (Dec 8 2026): the mesh store keeps its mesh over unused ones (EvictLeastUsed).
  rt_ghost_state.ghost_used_fill[id] = rt_frame.fill;
  // Wide check (frame word 327): appended although a placed object of this mesh, turned the same way, is within
  // 50 cm and past the wide check's reach (or the check is off): a copy further off, or a real neighbour.
  if (near_copy) atomicAdd(rt_memory_stats[kRtFrameStatsBase + 327u], 1u);
  instances[slot].row0 = vec4(view_space[0][0], view_space[1][0], view_space[2][0], view_space[3][0]);
  instances[slot].row1 = vec4(view_space[0][1], view_space[1][1], view_space[2][1], view_space[3][1]);
  instances[slot].row2 = vec4(view_space[0][2], view_space[1][2], view_space[2][2], view_space[3][2]);
  // Mask 0x01: static; custom index = the mesh id (the trace's object colours, Dec 1). 0x80 too for a solid mesh (alive
  // w bit 1, never alpha-tested; Dec 7 2026): the RT sun shadows' rays hit remembered copies of those (off-screen trees,
  // walls), from 25 cm on.
  // Dec 8 2026 (the author, new mission, marks at a fence and down a hill: "makes everything look dark", flickering
  // shadows; log: remembered copies blocked 13-25x more sun than real objects). A remembered copy the view reaches at
  // all is not drawn although it would be seen: hidden by the game, another level of detail, or out of date. First
  // try (wholly inside the view only) left 95 % of the blockers; now only copies wholly outside the view (trees
  // behind the camera) cast sun shadows. ghosts_on bit 7 (RtPocShadowGhosts=0): none do.
  const bool shadow_caster = (alive.w & 2u) != 0u && outside_view && (rt_frame.ghosts_on & 128u) == 0u;
  const uint ghost_mask = 0x01u | (shadow_caster ? 0x80u : 0u);
  instances[slot].custom_index_and_mask = (ghost_mask << 24u) | (id & 0xFFFFFFu);
  instances[slot].sbt_offset_and_flags = 0u;  // facing culling allowed (Dec 5 2026; only RTAO's rays ask for it)
  instances[slot].reference_low = alive.x;
  instances[slot].reference_high = alive.y;
}
