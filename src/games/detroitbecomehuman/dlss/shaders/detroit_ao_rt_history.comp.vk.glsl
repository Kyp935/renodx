#version 460

// Detroit RTAO history (research builds only, DETROIT_RT_POC; Dec 2). Runs after detroit_ao_rt when the
// RTAO history is on (RtPocAoHistory, default 1): RTAO then traces ONE ray per pixel (as Microsoft's and
// Kickstart RT's RTAO do) and this pass keeps a per-pixel history across frames, so the noise of one ray
// averages out over up to 33 frames instead of tracing 4 rays every frame (RTAO test 6: 4 rays cost
// ~3-7 ms more than 1 ray in the penthouse rooms).
//
// Source: Microsoft DirectX-Graphics-Samples, D3D12RaytracingRealTimeDenoisedAmbientOcclusion (read Dec 2):
//  - RTAO/Shaders/Denoising/TemporalSupersampling_ReverseReprojectCS.hlsl: the previous frame's value at
//    the reprojected position from its 2x2 texels, bilinear weights x a depth test, invalid when the weight
//    sum is <= 1e-3; the cache holds the value, its squared mean and the frame count (tspp), valid entries
//    count at least 1 frame.
//  - RTAO/Shaders/Denoising/TemporalSupersampling_BlendWithCurrentFrameCS.hlsl + RTAO/Denoiser.cpp defaults:
//    the cached value is clamped to this frame's local mean +- max(0.6 x std dev, 0.05) (StdDevGamma 0.6,
//    MinStdDevTolerance 0.05); the frame count drops by saturate(4 x |clamp change|) (ClampDifferenceToTsppScale
//    4); count + 1 up to MaxTspp 33; blend factor max(1 / count, 1 / 33); a frame without a value keeps the
//    cached one.
//  - RTAO/Shaders/Denoising/CalculateMeanVarianceCS.hlsl: local mean and variance over a 9x9 window of this
//    frame's values (valid ones only), Bessel-corrected.
//  - Low-frame-count blur strength pow(1 - min(count, 12) / 12, 1) (LowTsppMaxTspp 12, LowTsppDecayConstant 1).
// Ours (no source fits; Microsoft uses motion vectors, normals and three bilateral blur passes, which this
// AO pass does not have):
//  - The reprojection follows the camera (rt_poc WriteAoParams: this view -> the previous AO frame's view).
//    Where that finds no history (RtPocAoMotion=1, Dec 2): LAST frame's motion vectors (copied at its SSR pass,
//    detroit_rt_scene_motion; this frame's are drawn only after this pass, RTAO probe 4), previous uv = uv -
//    motion, the history's depth tested against this pixel's (as Microsoft's reverse reprojection does with its
//    motion vectors) within 3 % + 2 x the slope + 2 mm. They are a frame old, so this is a second try only;
//    mostly for things that move themselves (Connor while the camera follows him). The clamp still applies.
//  - The depth test: the history texel's view z within 1 % + 2 x the local depth slope per pixel + 2 mm of
//    the reprojected point's z (no normals are stored).
//  - The low-frame-count blur is a mean over the same 9x9 window of the pixels on this pixel's plane (depth
//    within 2 % + 1 cm of the plane through the gentler neighbours), shown only (never written to the
//    history).
//
// SPDX-License-Identifier: MIT

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

// Must match xegtao::Constants in xegtao_state.hpp (std140; this pass declares the first 96 bytes).
layout(set = 1, binding = 10, std140) uniform AoConstants {
  vec4 ao_viewport;   // AO width, height, 1/width, 1/height (= the game's AO output)
  vec4 depth_size;    // depth width, height, 1/width, 1/height
  vec4 projection;    // HBAO _vfProjSetup.x, _vfProjSetup.y, _vfProjCoef.z, sky view Z
  vec4 ndc_to_view;   // mul.x, mul.y, add.x, add.y (x right, y up)
  vec4 gtao;          // effect radius (m), falloff range (0..1), final power, denoise blur beta
  vec4 quality;       // RTAO: rays per pixel, near distance for static scenery (m), depth mip offset, frame index
} pc;

// detroit_ao_rt RtaoFrame (128 bytes at the CORTAO constants' place).
layout(set = 1, binding = 19, std140) uniform RtaoFrame {
  vec4 row0;     // this frame's scene-space point -> the traced scene's (unused here)
  vec4 row1;
  vec4 row2;
  uvec4 info;
  vec4 prev0;    // this frame's scene-space point -> the previous AO frame's scene space (rows of a 3x4)
  vec4 prev1;
  vec4 prev2;
  uvec4 history; // x: prev0-2 valid (rt_poc, at the submit); y: the history images hold the previous AO
                 // frame's output (runtime); z: history on; w: most frames accumulated (33)
} rtao;

layout(set = 1, binding = 5) uniform sampler2D ViewZ;  // 5 MIPs, point sampler
layout(set = 1, binding = 6, r16f) uniform writeonly image2D OutAO;

layout(set = 3, binding = 0, r16f) uniform readonly image2D RawAO;         // this frame's visibility, -1 = none
layout(set = 3, binding = 1, rgba16f) uniform readonly image2D HistoryIn;  // value, squared mean, frames, view z
layout(set = 3, binding = 2, rgba16f) uniform writeonly image2D HistoryOut;
// Counters for the log (xegtao_runtime.cpp reads them 8 records later): 16 blocks of 8, block = frame & 15.
layout(set = 3, binding = 3, std430) buffer RtaoHistoryStats { uint stats[]; };
// Last frame's motion vectors (the traced scene slot's; rt_poc.cpp SceneSlot::motion): width, height, valid.
const uint kMotionMaxTexels = 1u << 21u;
layout(set = 2, binding = 10, std430) readonly buffer RtMotion {
  uvec4 header;
  uint packed_motion[];
} prev_motion;

const int kRadius = 4;              // 9x9 window (Microsoft Variance_BilateralFilterKernelWidth 9)
const int kTile = 8 + 2 * kRadius;  // 16x16 values per 8x8 group
shared float tile_value[kTile * kTile];
shared float tile_z[kTile * kTile];
shared uint group_counts[7];

vec3 ViewspacePosition(vec2 screen_pos, float view_z) {
  return vec3((pc.ndc_to_view.xy * screen_pos + pc.ndc_to_view.zw) * view_z, view_z);
}

float SampleViewZ(vec2 uv) { return textureLod(ViewZ, uv, pc.quality.z).r; }

// The history at uv_prev: its 2x2 texels, bilinear weights x a depth test against expected_z (Microsoft's
// reverse reprojection; ours: depth only). False when none fits.
bool FetchHistory(vec2 uv_prev, float expected_z, float tolerance, ivec2 size, out float cached, out float cached_sq,
                  out uint frames) {
  cached = 0.0;
  cached_sq = 0.0;
  frames = 0u;
  if (any(isnan(uv_prev)) || any(lessThan(uv_prev, vec2(-1.0))) || any(greaterThan(uv_prev, vec2(2.0)))) return false;
  const vec2 texel = uv_prev * pc.ao_viewport.xy - 0.5;
  const ivec2 base = ivec2(floor(texel));
  const vec2 f = texel - vec2(base);
  float weight_sum = 0.0;
  vec2 value_sum = vec2(0.0);
  float frames_sum = 0.0;
  for (int k = 0; k < 4; ++k) {
    const ivec2 o = ivec2(k & 1, k >> 1);
    const ivec2 t = base + o;
    if (any(lessThan(t, ivec2(0))) || any(greaterThanEqual(t, size))) continue;
    const vec4 h = imageLoad(HistoryIn, t);
    if (!(h.z >= 0.5) || !(h.w > 0.0) || !(abs(h.w - expected_z) <= tolerance) || isnan(h.x) || isnan(h.y)) continue;
    const float w = (o.x == 1 ? f.x : 1.0 - f.x) * (o.y == 1 ? f.y : 1.0 - f.y);
    weight_sum += w;
    value_sum += w * h.xy;
    frames_sum += w * max(1.0, h.z);
  }
  if (!(weight_sum > 1e-3)) return false;
  cached = value_sum.x / weight_sum;
  cached_sq = value_sum.y / weight_sum;
  frames = uint(round(frames_sum / weight_sum));
  return true;
}

// The signed depth step per pixel on the gentler side (a silhouette on one side does not count).
float GentleSlope(float centre, float before, float after) {
  const bool has_before = before > 0.0;
  const bool has_after = after > 0.0;
  if (!has_before && !has_after) return 0.0;
  if (!has_before) return after - centre;
  if (!has_after) return centre - before;
  return abs(after - centre) < abs(centre - before) ? after - centre : centre - before;
}

void main() {
  const ivec2 size = ivec2(pc.ao_viewport.xy);
  const ivec2 group_origin = ivec2(gl_WorkGroupID.xy) * 8;
  const uint local = gl_LocalInvocationIndex;
  if (local < 7u) group_counts[local] = 0u;
  for (uint i = local; i < uint(kTile * kTile); i += 64u) {
    const ivec2 t = ivec2(int(i) % kTile, int(i) / kTile);
    const ivec2 p = group_origin - kRadius + t;
    float v = -1.0;
    float z = 0.0;
    if (all(greaterThanEqual(p, ivec2(0))) && all(lessThan(p, size))) {
      v = imageLoad(RawAO, p).r;
      z = SampleViewZ((vec2(p) + 0.5) * pc.ao_viewport.zw);
      if (!(z > 0.0) || z >= pc.projection.w) z = 0.0;  // sky: no surface
    }
    tile_value[i] = v;
    tile_z[i] = z;
  }
  memoryBarrierShared();
  barrier();

  const ivec2 pixel = ivec2(gl_GlobalInvocationID.xy);
  const bool inside = all(lessThan(pixel, size));
  const int lx = int(gl_LocalInvocationID.x) + kRadius;
  const int ly = int(gl_LocalInvocationID.y) + kRadius;
  const float raw = tile_value[ly * kTile + lx];
  const float z = tile_z[ly * kTile + lx];
  const bool surface = inside && z > 0.0;

  bool cache_valid = false;
  bool found_by_motion = false;
  bool current_valid = false;
  bool clamped = false;
  uint frames_out = 0u;

  if (inside && !surface) {
    // Sky or beyond the far range: unoccluded, no history.
    imageStore(OutAO, pixel, vec4(1.0));
    imageStore(HistoryOut, pixel, vec4(1.0, 1.0, 0.0, 0.0));
  } else if (surface) {
    const vec2 uv = (vec2(pixel) + 0.5) * pc.ao_viewport.zw;
    current_valid = raw >= 0.0 && !isnan(raw);
    const float gx = GentleSlope(z, tile_z[ly * kTile + lx - 1], tile_z[ly * kTile + lx + 1]);
    const float gy = GentleSlope(z, tile_z[(ly - 1) * kTile + lx], tile_z[(ly + 1) * kTile + lx]);

    // This frame's local statistics (Microsoft CalculateMeanVariance: 9x9, valid values, Bessel) and the
    // mean of the values on this pixel's plane (ours, for the low-frame-count blur).
    float sum = 0.0;
    float sum_sq = 0.0;
    float n = 0.0;
    float plane_sum = 0.0;
    float plane_n = 0.0;
    const float plane_tolerance = 0.02 * z + 0.01;
    for (int dy = -kRadius; dy <= kRadius; ++dy) {
      for (int dx = -kRadius; dx <= kRadius; ++dx) {
        const int index = (ly + dy) * kTile + lx + dx;
        const float v = tile_value[index];
        if (!(v >= 0.0)) continue;
        sum += v;
        sum_sq += v * v;
        n += 1.0;
        const float zn = tile_z[index];
        if (zn > 0.0 && abs(zn - (z + gx * float(dx) + gy * float(dy))) <= plane_tolerance) {
          plane_sum += v;
          plane_n += 1.0;
        }
      }
    }
    const float mean = n > 0.0 ? sum / n : raw;
    const float variance = n > 1.0 ? max((sum_sq / n - mean * mean) * (n / (n - 1.0)), 0.0) : 0.0;
    const float plane_mean = plane_n > 0.0 ? plane_sum / plane_n : mean;

    // The previous frame's value at this point (reverse reprojection: the camera first).
    float cached = 0.0;
    float cached_sq = 0.0;
    uint frames = 0u;
    if (rtao.history.x == 1u && rtao.history.y == 1u) {
      const vec3 flip = vec3(1.0, -1.0, -1.0);
      const vec3 p = ViewspacePosition(uv, z) * flip;
      const mat3 turn = transpose(mat3(rtao.prev0.xyz, rtao.prev1.xyz, rtao.prev2.xyz));
      const vec3 move = vec3(rtao.prev0.w, rtao.prev1.w, rtao.prev2.w);
      const vec3 q = (turn * p + move) * flip;  // the previous frame's view space (x right, y up, z ahead)
      if (q.z > 0.0) {
        const vec2 uv_prev = (q.xy / q.z - pc.ndc_to_view.zw) / pc.ndc_to_view.xy;
        const float tolerance = 0.01 * q.z + 2.0 * max(abs(gx), abs(gy)) + 0.002;
        cache_valid = FetchHistory(uv_prev, q.z, tolerance, size, cached, cached_sq, frames);
      }
      // Then last frame's motion vectors (ours, see the header), where the traced slot holds them.
      if (!cache_valid && rtao.info.x == 1u && rtao.info.z == 1u) {
        const uvec4 header = prev_motion.header;
        if (header.z == 1u && header.x > 0u && header.y > 0u && header.x <= 16384u && header.y <= 16384u
            && header.x * header.y <= kMotionMaxTexels) {
          const uvec2 t = min(uvec2(uv * vec2(header.xy)), header.xy - 1u);
          const vec2 motion = unpackHalf2x16(prev_motion.packed_motion[t.y * header.x + t.x]);
          const float tolerance = 0.03 * z + 2.0 * max(abs(gx), abs(gy)) + 0.002;
          cache_valid = FetchHistory(uv - motion, z, tolerance, size, cached, cached_sq, frames);
          found_by_motion = cache_valid;
        }
      }
    }

    // Blend with this frame (Microsoft BlendWithCurrentFrame).
    const uint max_frames = clamp(rtao.history.w, 1u, 255u);
    float value = 1.0;
    float value_sq = 1.0;
    if (current_valid) {
      if (cache_valid) {
        const float spread = max(0.6 * sqrt(variance), 0.05);
        const float unclamped = cached;
        cached = clamp(cached, mean - spread, mean + spread);
        const float change = abs(cached - unclamped);
        clamped = change > 0.05;
        frames = uint(mix(float(frames), 0.0, clamp(4.0 * change, 0.0, 1.0)));
      } else {
        frames = 0u;
      }
      frames = min(frames + 1u, max_frames);
      const float a = min(max(1.0 / float(frames), 1.0 / float(max_frames)), 1.0);
      value = cache_valid ? mix(cached, raw, a) : raw;
      value_sq = cache_valid ? mix(cached_sq, raw * raw, a) : raw * raw;
      frames_out = frames;
    } else if (cache_valid) {
      // No value this frame (no finished scene): the history stays on screen.
      value = cached;
      value_sq = cached_sq;
      frames_out = frames;
    }

    // Few frames so far (just uncovered, or the clamp cut the history): lean on the plane's mean.
    float shown = value;
    if (current_valid) {
      const float strength = 1.0 - float(min(frames_out, 12u)) / 12.0;
      shown = mix(value, plane_mean, strength);
    }
    float visibility = pow(clamp(shown, 0.0, 1.0), max(pc.gtao.z, 0.0));
    visibility = max(visibility, 0.03);  // disallow total occlusion (as XeGTAO)
    if (isnan(visibility)) visibility = 1.0;
    imageStore(OutAO, pixel, vec4(visibility));
    imageStore(HistoryOut, pixel,
               frames_out != 0u ? vec4(value, value_sq, float(frames_out), z) : vec4(1.0, 1.0, 0.0, 0.0));
  }

  if (surface) {
    atomicAdd(group_counts[0], 1u);
    if (cache_valid) atomicAdd(group_counts[1], 1u);
    atomicAdd(group_counts[2], frames_out);
    if (frames_out < 4u) atomicAdd(group_counts[3], 1u);
    if (clamped) atomicAdd(group_counts[4], 1u);
    if (!current_valid && cache_valid) atomicAdd(group_counts[5], 1u);
    if (found_by_motion) atomicAdd(group_counts[6], 1u);
  }
  memoryBarrierShared();
  barrier();
  if (local < 7u) {
    const uint count = group_counts[local];
    const uint block = (uint(pc.quality.w + 0.5) & 15u) * 8u;
    if (count != 0u && block + local < uint(stats.length())) atomicAdd(stats[block + local], count);
  }
}
