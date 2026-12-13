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
  const mat4 world = rt_frame.ghost_inv_view * model_view;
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
  const vec3 origin = (rt_frame.ghost_inv_view * vec4(model_view[3].xyz, 1.0)).xyz;
  const vec3 centre = (rt_frame.ghost_inv_view * (model_view * vec4(box.xyz, 1.0))).xyz;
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
  // Native RT step 1 hold (Dec 8 2026; rt_poc.cpp): flags bit 29 = a held off-screen object (matrix from its hold slot,
  // bits 0-11), bit 30 = a drawn one whose world matrix is stored to its slot.
  const bool held = (job.flags & 0x20000000u) != 0u && (job.flags & 0x80000000u) == 0u;
  const bool hold_store = (job.flags & 0x40000000u) != 0u && (job.flags & 0x80000000u) == 0u;
  const uint hold_slot = job.flags & 4095u;
  if (job.instance >= capacity) return;
  if (held) {
    const uint base = hold_slot * 4u;
    const uint written = floatBitsToUint(rt_ghost_state.smap_hold[base + 3u].x);
    const mat4 world = mat4(vec4(rt_ghost_state.smap_hold[base].x, rt_ghost_state.smap_hold[base + 1u].x,
                                 rt_ghost_state.smap_hold[base + 2u].x, 0.0),
                            vec4(rt_ghost_state.smap_hold[base].y, rt_ghost_state.smap_hold[base + 1u].y,
                                 rt_ghost_state.smap_hold[base + 2u].y, 0.0),
                            vec4(rt_ghost_state.smap_hold[base].z, rt_ghost_state.smap_hold[base + 1u].z,
                                 rt_ghost_state.smap_hold[base + 2u].z, 0.0),
                            vec4(rt_ghost_state.smap_hold[base].w, rt_ghost_state.smap_hold[base + 1u].w,
                                 rt_ghost_state.smap_hold[base + 2u].w, 1.0));
    const mat4 placed = rt_frame.ghost_view * world;
    const vec4 r0 = vec4(placed[0].x, placed[1].x, placed[2].x, placed[3].x);
    const vec4 r1 = vec4(placed[0].y, placed[1].y, placed[2].y, placed[3].y);
    const vec4 r2 = vec4(placed[0].z, placed[1].z, placed[2].z, placed[3].z);
    // A moving object (its stored matrix changed between its last two stores, [3].y = 1) is held 2 fills only (RT
    // research S1, as RTX Remix never keeps moved objects): a car leaving the view must not leave a trail of copies.
    const bool moving = rt_ghost_state.smap_hold[base + 3u].y > 0.5;
    const uint age = rt_frame.fill - written;
    // The job's matrix address holds the hold's first stored fill (rt_poc.cpp): older slot data was another object's.
    const uint first = uint(job.matrix_address & 0xFFFFFFFFul);
    if (written == 0u || written < first || age > 16u || (moving && age > 2u) || !Finite(r0) || !Finite(r1)
        || !Finite(r2)) {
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
    // Dec 13 2026 (RT code skim, bug 3): a held object notes its spot here. The shared check below ("drawn or held")
    // never saw a held one, since this branch always returns first; so a remembered copy could be placed over it.
    if ((rt_frame.ghosts_on & 3u) == 1u) {
      const uint smap_id = (job.flags >> 12u) & 0x3FFFu;
      if (smap_id != 0u) NotePlacedSpot(smap_id, placed);
    }
    return;
  }
  if (job.matrix_address == 0ul) return;
  ModelView m = ModelView(job.matrix_address);
  vec4 c0 = m.columns[0];
  vec4 c1 = m.columns[1];
  vec4 c2 = m.columns[2];
  vec4 c3 = m.columns[3];
  // Native RT step 1 (Dec 8 2026): an object from the sun shadow map (instance mask 0x04, rt_poc.cpp kMaskShadowMap).
  // Its matrix is in the shadow pass's view space; the CPU wrote main camera x inverse pass camera as the transform.
  const bool shadow_map = ((instances[job.instance].custom_index_and_mask >> 24u) & 0x04u) != 0u;
  // RT glass (Dec 8 2026): job flag bit 28 = the same multiply for glass drawn after the SSR pass (the refraction pass:
  // its draws arrive with the previous frame's key, so its matrix is in that frame's view; the CPU wrote this view x
  // the inverse of that one). Not with the hold bits (shadow-map instances only).
  const bool multiply = shadow_map || ((job.flags & 0x10000000u) != 0u && (job.flags & 0x80000000u) == 0u);
  // Dec 8 2026 (bug skim): a busy slot runs this pass again on the rows it already wrote; bit 23 of the SBT offset
  // (unused by ray queries; the CPU writes 0 at each fill) marks rows already multiplied, so they are not done twice.
  const bool premultiplied = (instances[job.instance].sbt_offset_and_flags & 0x800000u) != 0u;
  if (multiply && !premultiplied) {
    const mat4 to_main = transpose(mat4(instances[job.instance].row0, instances[job.instance].row1,
                                        instances[job.instance].row2, vec4(0.0, 0.0, 0.0, 1.0)));
    const mat4 placed = to_main * mat4(c0, c1, c2, c3);
    c0 = placed[0];
    c1 = placed[1];
    c2 = placed[2];
    c3 = placed[3];
  } else if (multiply) {
    // Already multiplied (this slot's pass ran before without a new fill): the rows are the result.
    c0 = vec4(instances[job.instance].row0.x, instances[job.instance].row1.x, instances[job.instance].row2.x, 0.0);
    c1 = vec4(instances[job.instance].row0.y, instances[job.instance].row1.y, instances[job.instance].row2.y, 0.0);
    c2 = vec4(instances[job.instance].row0.z, instances[job.instance].row1.z, instances[job.instance].row2.z, 0.0);
    c3 = vec4(instances[job.instance].row0.w, instances[job.instance].row1.w, instances[job.instance].row2.w, 1.0);
  }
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
  if (multiply) instances[job.instance].sbt_offset_and_flags |= 0x800000u;
  // Not stored with a camera that disagreed with the game's (bit 3, as the ghosts): the world matrix would be off.
  if (hold_store && shadow_map && !premultiplied && (rt_frame.ghosts_on & 8u) == 0u) {
    // Its world matrix (the RT world: as the ghosts store it) and this fill, for the fills it is not drawn in.
    const mat4 world = rt_frame.ghost_inv_view * mat4(vec4(c0.xyz, 0.0), vec4(c1.xyz, 0.0), vec4(c2.xyz, 0.0), vec4(c3.xyz, 1.0));
    const uint base = hold_slot * 4u;
    // Moved since its last store (more than 2 cm, or turned)? Only when that store was recent (the slot may have had
    // another object before; a new hold starts as not moving).
    const uint before = floatBitsToUint(rt_ghost_state.smap_hold[base + 3u].x);
    float moved = 0.0;
    if (before != 0u && rt_frame.fill - before <= 16u) {
      const vec3 old_origin = vec3(rt_ghost_state.smap_hold[base].w, rt_ghost_state.smap_hold[base + 1u].w,
                                   rt_ghost_state.smap_hold[base + 2u].w);
      const vec3 old_x = rt_ghost_state.smap_hold[base].xyz;
      // Tolerance: the RT world is anchored to a chained camera that can be off by ~2 cm + 0.3 % of the distance while
      // walking (RT memory notes), so a still object must not count as moved.
      const float reach = distance(world[3].xyz, rt_frame.ghost_inv_view[3].xyz);
      const bool shifted = distance(old_origin, world[3].xyz) > 0.05 + 0.005 * reach
                           || distance(old_x, vec3(world[0].x, world[1].x, world[2].x)) > 0.02;
      moved = shifted ? 1.0 : 0.0;
    }
    rt_ghost_state.smap_hold[base] = vec4(world[0].x, world[1].x, world[2].x, world[3].x);
    rt_ghost_state.smap_hold[base + 1u] = vec4(world[0].y, world[1].y, world[2].y, world[3].y);
    rt_ghost_state.smap_hold[base + 2u] = vec4(world[0].z, world[1].z, world[2].z, world[3].z);
    rt_ghost_state.smap_hold[base + 3u] = vec4(uintBitsToFloat(rt_frame.fill), moved, 0.0, 0.0);
  }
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
  // Dec 10 2026 (flicker review): an off-screen object from the sun shadow maps (drawn or held) notes its spot too, so
  // the append pass does not also place a remembered copy of it there (often another level of detail of the same
  // object: rays flipped between a copy without a material and one with).
  if (usable && (rt_frame.ghosts_on & 3u) == 1u && hold_store && (job.flags & 0x80000000u) == 0u) {  // held: above
    const uint smap_id = (job.flags >> 12u) & 0x3FFFu;
    if (smap_id != 0u) {
      const mat4 smap_model_view =
          mat4(vec4(c0.xyz, 0.0), vec4(c1.xyz, 0.0), vec4(c2.xyz, 0.0), vec4(c3.xyz, 1.0));
      NotePlacedSpot(smap_id, smap_model_view);
    }
  }  // The custom index (low 24 bits; the trace reads only the mask byte) = this instance's ghost entry
  // + 1, or 0: the append pass ends stale entries of the same object and hands their count over.
  instances[job.instance].custom_index_and_mask = (packed & 0xFF000000u) | (entry & 0xFFFFFFu);
}
