#version 460
#extension GL_EXT_ray_query : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_GOOGLE_include_directive : require

// Detroit RT reflections (research only; DETROIT_RT_POC, RtPoc=4): the colour memory fill.
// Recorded by the RT reflection pass right after its trace (sssr_runtime.cpp RecordRt), at the game's
// SSR pass: one pixel of every 4x4 block (a different one each record, so 16 records cover them all)
// stores the colour the screen shows there into the world-space grid of detroit_rt_common.glsli,
// where later reflection rays find it when that point is hidden or off screen.
// Not stored: sky, pixels whose motion is not the camera's (moving objects: their colour would stay
// behind where they were) and anything with a NaN / infinite colour. With averaging (RtPocMemoryAverage,
// source check Dec 1, after NVIDIA SHaRC) every sample of the frame is summed per cell and
// detroit_rt_memory_resolve blends the frame's mean in; without it a cell that is seen again moves a
// quarter of the way towards each new sample (lights and screens change).
//
// SPDX-License-Identifier: MIT

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

#define RT_AIM 0
#include "detroit_rt_common.glsli"

const uint kMemoryReplaceAge = 120u;  // records: a cell this old may give its place to a new one
const float kMemoryBlend = 0.25;
const float kMovingPixels = 2.0;      // motion further than the camera's by this many pixels: moving

// The cell with `key` along its probe run: found, or an empty slot claimed, or else the oldest stale
// one taken over. -1: no room. `claimed`: the cell is new to this key.
int MemoryClaim(uint slot, uint key, uint record, out bool claimed) {
  claimed = false;
  uint oldest = 0u;
  uint oldest_age = 0u;
  for (uint probe = 0u; probe < kMemoryProbes; ++probe) {
    const uint s = (slot + probe) & (kMemoryCells - 1u);
    uint stored = rt_memory[s].key;
    if (stored == 0u) {
      stored = atomicCompSwap(rt_memory[s].key, 0u, key);
      if (stored == 0u) {
        claimed = true;
        return int(s);
      }
    }
    if (stored == key) return int(s);
    const uint age = MemoryAge(record, rt_memory[s].stamp);
    if (age > oldest_age) {
      oldest_age = age;
      oldest = s;
    }
  }
  if (oldest_age > kMemoryReplaceAge) {
    const uint previous = rt_memory[oldest].key;
    if (previous != 0u && atomicCompSwap(rt_memory[oldest].key, previous, key) == previous) {
      claimed = true;
      return int(oldest);
    }
  }
  return -1;
}

// Adds v to a float kept as bits in the accumulation half (no float atomics needed: a compare-and-swap
// loop). At most kMemoryMaxSamplesPerFrame threads add to one cell per frame (StoreMemorySample), so 64
// tries always land (each failed try means another thread's add landed).
void MemoryAccumAdd(uint index, float v) {
  uint expected = rt_memory_accum[index];
  for (int attempt = 0; attempt < 64; ++attempt) {
    const uint desired = floatBitsToUint(uintBitsToFloat(expected) + v);
    const uint seen = atomicCompSwap(rt_memory_accum[index], expected, desired);
    if (seen == expected) return;
    expected = seen;
  }
}

// Stores one sample into the cell of `world` at `level`. Returns 1 claimed, 2 updated, 0 no room.
uint StoreMemorySample(vec3 world, int level, vec3 colour, vec3 normal_world, uint record) {
  const uint flags = uint(sp.extra.z + 0.5);
  const bool average = (flags & kMemoryFlagAverage) != 0u;
  uint slot;
  uint key;
  MemoryKey(world, level, slot, key);
  bool claimed;
  int chosen = MemoryClaim(slot, key, record, claimed);
  // The other side of a surface that already owns this cell: its own key (MemorySideKey).
  if (chosen >= 0 && !claimed && (flags & kMemoryFlagSides) != 0u
      && dot(MemoryUnpackNormal(rt_memory[uint(chosen)].b_normal >> 16u), normal_world) < 0.0) {
    MemorySideKey(slot, key);
    chosen = MemoryClaim(slot, key, record, claimed);
  }
  if (chosen < 0) return 0u;
  const uint s = uint(chosen);
  if (claimed || !average) {
    // A new cell (with averaging: its first value, until the resolve pass after this fill); without
    // averaging (the order before the source check) a quarter of the way towards the sample.
    vec3 written = colour;
    if (!claimed) {
      const vec3 old = vec3(unpackHalf2x16(rt_memory[s].rg), unpackHalf2x16(rt_memory[s].b_normal & 0xFFFFu).x);
      if (!any(isnan(old)) && !any(isinf(old))) written = mix(old, colour, kMemoryBlend);
    }
    rt_memory[s].rg = packHalf2x16(written.rg);
    rt_memory[s].b_normal = (packHalf2x16(vec2(written.b, 0.0)) & 0xFFFFu) | (MemoryPackNormal(normal_world) << 16u);
    rt_memory[s].stamp = MemoryStamp(record, 0u);
  }
  if (average) {
    // This frame's sums (SHaRC): every sample counts, not the last one to write. A sample takes its place
    // first and only the first kMemoryMaxSamplesPerFrame add their colour (Dec 1 review S3/R6: far cells,
    // 3.84 m at level 8, collected thousands of fill pixels per frame; the 16-try loop then dropped
    // colours while the count kept them, pulling those cells darker). The resolve divides by the samples
    // that were added. 64 are plenty for a mean.
    const uint taken = atomicAdd(rt_memory_accum[4u * s + 3u], 1u);
    if (taken < kMemoryMaxSamplesPerFrame) {
      MemoryAccumAdd(4u * s, colour.r);
      MemoryAccumAdd(4u * s + 1u, colour.g);
      MemoryAccumAdd(4u * s + 2u, colour.b);
    }
  }
  return claimed ? 1u : 2u;
}

void main() {
  uint fresh = 0u;
  uint updated = 0u;
  uint moving = 0u;
  uint no_room = 0u;
  uint injected = 0u;          // surface colours written (frame word 50)
  uint injection_missed = 0u;  // camera rays without a hit within +-2 % (frame word 51)
  uint shiny = 0u;             // left out as mostly reflection (frame word 78)
  uint motion_bucket = 0u;     // 1-4: this static pixel's motion, frame words 80-83 (0 = not counted)
  const ivec2 offset = ivec2(int(sp.cache2.x + 0.5), int(sp.cache2.y + 0.5));
  const ivec2 pix = ivec2(gl_GlobalInvocationID.xy) * 4 + offset;
  const ivec2 size = ivec2(CB._uiOutputViewportSize);
  while (sp.cache.y > 0.5 && CB._iCheckerBoarded == 0 && all(lessThan(pix, size))) {  // once; break = skip
    const float d = texelFetch(DepthSampler, pix, 0).x;
    const uint eye = CB._uEyeIndex;
    const vec2 uv0 = vec2(pix) * CB._fOutputViewportInverseSize;
    const vec3 view_ray = (CB._mInvProjection[eye] * vec4(uv0 * 2.0 - 1.0, 0.0, 1.0)).xyz;
    const vec2 colour_uv = vec2(fma(uv0.x, CB._vInputViewportScaleBias.x, CB._vInputViewportScaleBias.z),
                                fma(uv0.y, CB._vInputViewportScaleBias.y, CB._vInputViewportScaleBias.w));
    const bool distance_map = (uint(sp.extra.z + 0.5) & kDistanceMapFlag) != 0u;
    if (!(d > 0.0)) {
      // The sky: it teaches the sky and distance map (URTI v84), nothing else.
      if (distance_map && colour_uv.x != -1.0) {
        DistanceMapLearn(mat3(sp.inv_view) * view_ray, textureLod(ColorSampler, colour_uv, 0.0).xyz, MemoryRecord());
      }
      break;
    }
    const vec3 P = view_ray * (1.0 / d);
    // Moving objects: the game's motion differs from what the camera alone would give.
    if (CB._iHandleMotion != 0) {
      const vec2 object_prev_uv =
          uv0 - textureLod(BaseMotionVectors, colour_uv, 0.0).xy * CB._vInputViewportInvScale;
      const vec4 prev_clip = CB._mPrevProjection[eye] * vec4((CB._mVsPosToPrevVsPos[eye] * vec4(P, 1.0)).xyz, 1.0);
      if (prev_clip.w > 0.0) {
        const vec2 camera_prev_uv = (prev_clip.xy / prev_clip.w) * 0.5 + 0.5;
        if (length((object_prev_uv - camera_prev_uv) * vec2(size)) > kMovingPixels) {
          moving = 1u;
          break;
        }
      }
      // A static pixel: its motion this frame is the camera's, in this pass's pixels (the denoiser's: both are the
      // SSR pass's size). Counted for the reprojection rule 5 cut-off (Dec 4 2026).
      const float motion_px = length((uv0 - object_prev_uv) * vec2(size));
      motion_bucket = motion_px < 0.25 ? 1u : (motion_px < 1.0 ? 2u : (motion_px < 4.0 ? 3u : 4u));
    }
    if (colour_uv.x == -1.0) break;
    vec3 colour = textureLod(ColorSampler, colour_uv, 0.0).xyz;
    if (any(isnan(colour)) || any(isinf(colour))) break;
    colour = clamp(colour, vec3(0.0), vec3(60000.0));
    // Our own reflection out first (Dec 5 2026, detroit_rt_common WithoutOurReflection); without it, the Dec 4 rule.
    const bool subtracted = WithoutOurReflection(pix, colour);
    // Something far away (over kDistanceMapFar) also teaches the sky and distance map, by its direction.
    if (distance_map && length(P) > kDistanceMapFar) DistanceMapLearn(mat3(sp.inv_view) * P, colour, MemoryRecord());
    // Mostly reflection (Dec 4 2026, detroit_rt_common MostlyReflection): a mirror's colour holds last frame's
    // reflection and fits only this view; it teaches neither the memory nor the surface colours. Its camera ray
    // still runs: it raises its triangle group's mirror score (SurfaceColourInject).
    const bool mostly_reflection = !subtracted && MostlyReflection(pix);
    // Surface colours (Dec 1 off-screen work): URTI v69 "a ray from the camera to the triangle seen", as
    // Kickstart RT's injection: towards the depth-rebuilt point, a hit counts only within +-2 % of its
    // distance (else the screen shows something the scene lacks). Static meshes (and their ghosts) only.
    if ((uint(sp.extra.z + 0.5) & kSurfaceFlag) != 0u) {
      const float distance = length(P);
      rayQueryEXT camera_query;
      rayQueryInitializeEXT(camera_query, RtScene, gl_RayFlagsOpaqueEXT, 0x01u, vec3(0.0), distance * 0.98,
                            P / max(distance, 1.0e-4), distance * 1.02);
      while (rayQueryProceedEXT(camera_query)) {
      }
      if (rayQueryGetIntersectionTypeEXT(camera_query, true) == gl_RayQueryCommittedIntersectionTriangleEXT) {
        const int instance = rayQueryGetIntersectionInstanceIdEXT(camera_query, true);
        const uint primitive = uint(rayQueryGetIntersectionPrimitiveIndexEXT(camera_query, true));
        if (SurfaceColourInject(ObjectIdOf(instance), primitive, colour, mostly_reflection, MemoryRecord())
            && !mostly_reflection) {
          injected = 1u;  // colours written (word 50); mirror-score-only writes are not counted
        }
      } else {
        injection_missed = 1u;
      }
    }
    if (mostly_reflection) {
      shiny = 1u;
      break;
    }
    // The surface's normal: the game's (SSR pixels), else rebuilt from depth.
    vec3 normal;
    const ivec2 spec_pix = ivec2((vec2(((pix * ivec2(2)) * CB._iScaleNeo4k.xy) + CB._iInputViewportOrigin)
                                  + vec2(0.5)) * CB._fUpscalingFactor);
    const uvec4 gathered = textureGather(
        NormalSSRSampler, ((vec2(spec_pix) + vec2(0.5)) * (0.5 * CB._fUpscalingInvFactor)) * CB._fInputTexelSize);
    if ((((gathered.x | gathered.y) | gathered.z | gathered.w) & kFlagMask) != 0u) {
      normal = DecodeNormal(SelectNormalWord(gathered));
    } else if (!RebuiltViewNormal(pix, normal)) {
      break;
    }
    const vec3 world = (sp.inv_view * vec4(P, 1.0)).xyz;
    const vec3 normal_world = normalize(mat3(sp.inv_view) * normal);
    if (any(isnan(world)) || any(isnan(normal_world))) break;
    const uint record = MemoryRecord();
    const int level = MemoryLevel(length(P));
    // This level, and the next coarser one (the cell size before Dec 1: walking away still finds data).
    const uint fine = StoreMemorySample(world, level, colour, normal_world, record);
    const uint coarse = level < kMemoryMaxLevel ? StoreMemorySample(world, level + 1, colour, normal_world, record) : 2u;
    if (fine == 0u || coarse == 0u) no_room = 1u;
    fresh = (fine == 1u ? 1u : 0u) + (coarse == 1u ? 1u : 0u);
    updated = (fine == 2u ? 1u : 0u) + (coarse == 2u ? 1u : 0u);
    break;
  }
  const uvec4 counts = subgroupAdd(uvec4(fresh, updated, moving, no_room));
  if (subgroupElect() && any(notEqual(counts, uvec4(0u)))) {
    atomicAdd(rt_memory_stats[0], counts.x);
    atomicAdd(rt_memory_stats[1], counts.y);
    atomicAdd(rt_memory_stats[2], counts.z);
    atomicAdd(rt_memory_stats[3], counts.w);
  }
  const uvec3 surface_counts = subgroupAdd(uvec3(injected, injection_missed, shiny));
  if (subgroupElect()) {
    if (surface_counts.x != 0u) atomicAdd(rt_memory_stats[kRtFrameStats + 50u], surface_counts.x);
    if (surface_counts.y != 0u) atomicAdd(rt_memory_stats[kRtFrameStats + 51u], surface_counts.y);
    if (surface_counts.z != 0u) atomicAdd(rt_memory_stats[kRtFrameStats + 78u], surface_counts.z);
  }
  const uvec4 motion_counts = subgroupAdd(uvec4(motion_bucket == 1u ? 1u : 0u, motion_bucket == 2u ? 1u : 0u,
                                                motion_bucket == 3u ? 1u : 0u, motion_bucket == 4u ? 1u : 0u));
  if (subgroupElect()) {
    for (uint i = 0u; i < 4u; ++i) {
      if (motion_counts[i] != 0u) atomicAdd(rt_memory_stats[kRtFrameStats + 80u + i], motion_counts[i]);
    }
  }
}
