#version 460
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_GOOGLE_include_directive : require

// Detroit ray-traced reflections (research only; DETROIT_RT_POC builds, RtPoc=4).
// Per frame, inside the game's command buffer at its SSR pass: writes each instance's transform
// from the game's object matrices (S_MATRICES._mModelView, column-major, read through the
// buffer's device address). The CPU filled the jobs and the instances (structure reference,
// mask, identity or the camera's view for cloth) when the game submitted the frame.
// Ghost scenery (detroit_rt_scene_ghosts.glsli): each placed static instance also stores its world
// matrix (camera's view -> world times its view-space matrix) in the ghost table.
// Set 2 of a layout whose sets 0 and 1 are the game's SSR set and the runtime's set (unused here),
// so binding it leaves the game's bindings valid.
//
// SPDX-License-Identifier: MIT

layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer ModelView {
  vec4 columns[4];
};

struct Job {
  uint64_t matrix_address;  // 0: keep what the CPU wrote
  uint instance;
  uint flags;  // bit 31: a static mesh (ghost candidate); bits 0-23: its mesh id
};

layout(set = 2, binding = 1, std430) readonly buffer Jobs {
  uint job_count;
  uint capacity;
  uint pad1;
  uint pad2;
  Job jobs[];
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

// Refits by distance (Dec 1 review R1): per instance, a moving instance's distance from the camera (its
// object origin in view space, metres); the CPU starts every entry at NaN (unknown) and reads them at the
// slot's next fill (rt_poc.cpp FillScene).
layout(set = 2, binding = 9, std430) writeonly buffer RtMoverDistance { float rt_mover_distance[]; };

bool Finite(vec4 v) {
  return !any(isnan(v)) && !any(isinf(v));
}

// Stores (or refreshes) the ghost of a placed static instance: world = inv_view * model_view.
// Returns its entry + 1 (0: not stored).
uint StoreGhost(uint id, mat4 model_view) {
  if (id == 0u || id >= kGhostIds) return 0u;
  const uvec4 alive = rt_alive[id];
  if ((alive.w & 1u) == 0u) return 0u;  // not (yet) usable as a ghost
  const mat4 world = rt_frame.inv_view * model_view;
  const vec4 r0 = vec4(world[0][0], world[1][0], world[2][0], world[3][0]);
  const vec4 r1 = vec4(world[0][1], world[1][1], world[2][1], world[3][1]);
  const vec4 r2 = vec4(world[0][2], world[1][2], world[2][2], world[3][2]);
  if (!Finite(r0) || !Finite(r1) || !Finite(r2)) return 0u;
  const ivec3 cell = ivec3(floor(world[3].xyz / kGhostPositionStep + 0.5));
  uint h = GhostHash(id * 0x9E3779B9u ^ alive.z);
  h = GhostHash(h ^ uint(cell.x));
  h = GhostHash(h ^ uint(cell.y));
  h = GhostHash(h ^ uint(cell.z));
  const uint slot = h & (kGhostCells - 1u);
  const uint key = GhostHash(h ^ 0x632BE59Bu) | 1u;
  const uint fill = rt_frame.fill;
  int chosen = -1;
  bool claimed = false;
  bool have_oldest = false;
  uint oldest = 0u;
  uint oldest_age = 0u;
  for (uint probe = 0u; probe < kGhostProbes; ++probe) {
    const uint s = (slot + probe) & (kGhostCells - 1u);
    uint stored = rt_ghost_state.ghosts[s].key;
    if (stored == 0u) {
      stored = atomicCompSwap(rt_ghost_state.ghosts[s].key, 0u, key);
      if (stored == 0u) {
        chosen = int(s);
        claimed = true;
        break;
      }
    }
    if (stored == key) {
      chosen = int(s);
      break;
    }
    // Replaceable: no longer a ghost (too old), or never one (not yet seen staying there: a
    // moving "static" object leaves one such entry per spot) and not placed for 64 fills, or its
    // mesh was dropped or rebuilt since (it can never be appended again; before Dec 1 such entries
    // kept their cell for the whole lifetime and crowded the table). Dead entries go first.
    const uint age = fill - rt_ghost_state.ghosts[s].last_fill;
    const uint other_id = rt_ghost_state.ghosts[s].id_stable & 0xFFFFFFu;
    const bool dead = other_id == 0u || other_id >= kGhostIds || (rt_alive[other_id].w & 1u) == 0u
                      || rt_alive[other_id].z != rt_ghost_state.ghosts[s].gen;
    const bool young = (rt_ghost_state.ghosts[s].id_stable >> 24u) < rt_frame.min_stable;
    const uint rank = dead ? 0xFFFFFFFFu : age;  // the oldest (or a dead one) is taken
    if ((dead || age > rt_frame.lifetime || (young && age > 64u)) && (!have_oldest || rank > oldest_age)) {
      have_oldest = true;
      oldest_age = rank;
      oldest = s;
    }
  }
  if (chosen < 0 && have_oldest) {
    const uint previous = rt_ghost_state.ghosts[oldest].key;
    if (previous != 0u && atomicCompSwap(rt_ghost_state.ghosts[oldest].key, previous, key) == previous) {
      chosen = int(oldest);
      claimed = true;
    }
  }
  if (chosen < 0) {
    atomicAdd(rt_ghost_state.ghost_store_failed, 1u);
    return 0u;
  }
  const uint s = uint(chosen);
  uint stable = 1u;
  if (claimed) {
    atomicAdd(rt_ghost_state.ghost_claims, 1u);
  } else {
    const uint previous_stable = rt_ghost_state.ghosts[s].id_stable >> 24u;
    const uint last = rt_ghost_state.ghosts[s].last_fill;
    // Seen again at this spot in a later fill: one more (the same fill's duplicate draws don't count).
    stable = last != fill ? min(previous_stable + 1u, 255u) : max(previous_stable, 1u);
    // Placed in the previous fill too: how far its origin moved is the camera's error (diagnostics).
    if (fill - last == 1u) {
      const vec3 before = vec3(rt_ghost_state.ghosts[s].row0.w, rt_ghost_state.ghosts[s].row1.w,
                               rt_ghost_state.ghosts[s].row2.w);
      atomicMax(rt_ghost_state.ghost_shift_um, uint(min(distance(before, world[3].xyz) * 1.0e6, 4.0e9)));
    }
  }
  rt_ghost_state.ghosts[s].row0 = r0;
  rt_ghost_state.ghosts[s].row1 = r1;
  rt_ghost_state.ghosts[s].row2 = r2;
  rt_ghost_state.ghosts[s].id_stable = (id & 0xFFFFFFu) | (stable << 24u);
  rt_ghost_state.ghosts[s].gen = alive.z;
  rt_ghost_state.ghosts[s].last_fill = fill;
  return s + 1u;
}

// Same-spot copies (Dec 1): notes the spot (origin, box centre, box size) of a placed static object in this
// fill's half of the placed spots; the append pass looks remembered objects of other meshes up there.
void NotePlacedSpot(uint id, mat4 model_view) {
  if ((rt_frame.ghosts_on & 32u) == 0u || id == 0u || id >= kGhostIds) return;
  const vec4 box = rt_ghost_state.ghost_box[id];
  if (!(box.w > 0.0)) return;  // not measured: never counted as a copy
  const vec3 origin = (rt_frame.inv_view * vec4(model_view[3].xyz, 1.0)).xyz;
  const vec3 centre = (rt_frame.inv_view * (model_view * vec4(box.xyz, 1.0))).xyz;
  if (any(isnan(origin)) || any(isinf(origin)) || any(isnan(centre)) || any(isinf(centre))) return;
  const float scale = max(length(model_view[0].xyz), max(length(model_view[1].xyz), length(model_view[2].xyz)));
  const uint h = SpotHash(origin, centre, SpotSizeStep(box.w * scale), 1u);
  const uint key = SpotKey(h);
  const uint base = (rt_frame.fill & 1u) * kSpotPlacedCells;
  for (uint probe = 0u; probe < kSpotProbes; ++probe) {
    const uint s = base + ((h + probe) & (kSpotPlacedCells - 1u));
    const uint previous = atomicCompSwap(rt_ghost_state.spot_placed[s], 0u, key);
    if (previous == 0u || previous == key) return;
  }
}

void main() {
  uint index = gl_GlobalInvocationID.x;
  if (index >= min(job_count, capacity)) return;
  Job job = jobs[index];
  if (job.matrix_address == 0ul || job.instance >= capacity) return;
  ModelView m = ModelView(job.matrix_address);
  vec4 c0 = m.columns[0];
  vec4 c1 = m.columns[1];
  vec4 c2 = m.columns[2];
  vec4 c3 = m.columns[3];
  vec4 r0 = vec4(c0.x, c1.x, c2.x, c3.x);
  vec4 r1 = vec4(c0.y, c1.y, c2.y, c3.y);
  vec4 r2 = vec4(c0.z, c1.z, c2.z, c3.z);
  // A garbage matrix (huge scale or translation) would make a scene-sized instance every ray enters.
  const bool huge = length(c0.xyz) > 1.0e3 || length(c1.xyz) > 1.0e3 || length(c2.xyz) > 1.0e3
                    || any(greaterThan(abs(c3.xyz), vec3(1.0e5)));
  const bool finite = Finite(r0) && Finite(r1) && Finite(r2);
  // Vulkan: an active instance's 3x3 part must be invertible (VUID-VkTransformMatrixKHR-matrix-03799).
  // Games hide objects by scaling them to 0; such a matrix is inactive here (source check, Dec 1). The
  // determinant is compared with the product of the axis lengths, so only (nearly) flat or collapsed
  // matrices fail, whatever the scale.
  const float axes = length(c0.xyz) * length(c1.xyz) * length(c2.xyz);
  const bool singular = finite && !huge && !(abs(dot(cross(c0.xyz, c1.xyz), c2.xyz)) > 1.0e-6 * axes && axes > 0.0);
  if (singular) atomicAdd(rt_ghost_state.ghost_singular, 1u);
  const bool usable = finite && !huge && !singular;
  if (!usable) {
    // Inactive (reference 0): a zero matrix would put the whole mesh at the camera (view-space
    // origin), where every camera ray would have to step through it.
    instances[job.instance].row0 = vec4(1.0, 0.0, 0.0, 0.0);
    instances[job.instance].row1 = vec4(0.0, 1.0, 0.0, 0.0);
    instances[job.instance].row2 = vec4(0.0, 0.0, 1.0, 0.0);
    instances[job.instance].custom_index_and_mask = 0u;
    instances[job.instance].reference_low = 0u;
    instances[job.instance].reference_high = 0u;
    return;
  }
  instances[job.instance].row0 = r0;
  instances[job.instance].row1 = r1;
  instances[job.instance].row2 = r2;
  if (((instances[job.instance].custom_index_and_mask >> 24u) & 0x02u) != 0u
      && job.instance < uint(rt_mover_distance.length())) {
    rt_mover_distance[job.instance] = length(c3.xyz);
  }
  // Ghost scenery: a placed (mask not 0) static mesh with a usable matrix (not while frozen, bit 1).
  const uint packed = instances[job.instance].custom_index_and_mask;
  uint entry = 0u;
  if (usable && (rt_frame.ghosts_on & 3u) == 1u && (job.flags & 0x80000000u) != 0u && (packed >> 24u) != 0u) {
    const uint id = job.flags & 0xFFFFFFu;
    // Not with a camera that disagreed with the game's (bit 3): the world matrix would be off by it.
    // The mesh still counts as placed, so its remembered copies are checked against it.
    const mat4 model_view = mat4(vec4(c0.xyz, 0.0), vec4(c1.xyz, 0.0), vec4(c2.xyz, 0.0), vec4(c3.xyz, 1.0));
    if ((rt_frame.ghosts_on & 8u) == 0u) {
      entry = StoreGhost(id, model_view);
    }
    NotePlacedSpot(id, model_view);
    // For the append pass: this mesh is on screen in this fill (several threads write the same value).
    if (id != 0u && id < kGhostIds) rt_ghost_state.placed_fill[id] = rt_frame.fill;
  }
  // The custom index (low 24 bits; the trace reads only the mask byte) = this instance's ghost entry
  // + 1, or 0: the append pass ends stale entries of the same object and hands their count over.
  instances[job.instance].custom_index_and_mask = (packed & 0xFF000000u) | (entry & 0xFFFFFFu);
}
