#version 460

// Detroit AO history (all builds, Dec 2 2026; Ambient Occlusion "Temporal Filter", Off by default; the author: item 4,
// "last frame's camera at the AO pass"). Runs after the XeGTAO / CORTAO / GT-VBAO main pass when the filter is
// on: each pixel's AO is blended with its own value from earlier frames, found by following the game's camera, so
// the AO's per-frame noise (its noise pattern changes every frame) settles before the denoise and DLSS / FSR.
//
// The camera comes from the game itself: the S_PASS constants of this frame hold its view and the previous frame's
// (_mPreviousFrameMatrices), captured by the layer's camera snapshots (vulkan_layer.cpp RecordXegtaoTrace). The
// step "this frame's view -> the previous AO frame's view" is used only when the snapshot's previous view is the
// view the last AO frame used (the chain holds); otherwise this frame starts the history again.
//
// Source: the research build's detroit_ao_rt_history (Microsoft DirectX-Graphics-Samples,
// D3D12RaytracingRealTimeDenoisedAmbientOcclusion: reverse reprojection from the 2x2 texels with bilinear weights x a
// depth test, the cached value clamped to this frame's 9x9 mean +- max(0.6 x std dev, 0.05), the frame count cut by
// saturate(4 x |clamp change|), blend factor max(1 / count, 1 / max)). Changes for screen-space AO (ours):
//  - at most 8 frames (GTAO, Jimenez et al. 2016: 6 frames of temporal reprojection; screen-space AO changes with the
//    view, so a long history would lag);
//  - the input is already the final visibility (power and 0.03 floor applied by the main pass), so none is applied
//    here, and there is no low-frame-count blur (the denoise pass after this one filters spatially);
//  - no motion vectors (this frame's are drawn after the AO): moving things fail the depth test and restart.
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
  vec4 quality;       // slice count, steps per slice, depth mip offset, frame index
} pc;

// Binding 19 (the CORTAO constants' range, 160 bytes): bytes 96-159 hold the camera step (xegtao_runtime.cpp
// kAoStepOffset), written at the record.
layout(set = 1, binding = 19, std140) uniform AoStep {
  vec4 unused[6];
  vec4 prev0;   // this frame's view-space point -> the previous AO frame's (rows of a 3x4, the game's view space)
  vec4 prev1;
  vec4 prev2;
  uvec4 info;   // x: the history is usable (step known, the last AO record ran this pass); z: on; w: most frames
} step;

layout(set = 1, binding = 5) uniform sampler2D ViewZ;  // 5 MIPs, point sampler
layout(set = 1, binding = 6, r16f) uniform writeonly image2D OutAO;

layout(set = 2, binding = 0, r16f) uniform readonly image2D RawAO;         // this frame's visibility (main pass)
layout(set = 2, binding = 1, rgba16f) uniform readonly image2D HistoryIn;  // value, squared mean, frames, view z
layout(set = 2, binding = 2, rgba16f) uniform writeonly image2D HistoryOut;
// Counters for the log (xegtao_runtime.cpp reads them 8 records later): 16 blocks of 8, block = frame & 15.
layout(set = 2, binding = 3, std430) buffer AoHistoryStats { uint stats[]; };

const int kRadius = 4;              // 9x9 window (Microsoft Variance_BilateralFilterKernelWidth 9)
const int kTile = 8 + 2 * kRadius;  // 16x16 values per 8x8 group
shared float tile_value[kTile * kTile];
shared float tile_z[kTile * kTile];
shared uint group_counts[5];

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
  if (local < 5u) group_counts[local] = 0u;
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
  bool clamped = false;
  uint frames_out = 0u;

  if (inside && !surface) {
    // Sky or beyond the far range: unoccluded, no history.
    imageStore(OutAO, pixel, vec4(1.0));
    imageStore(HistoryOut, pixel, vec4(1.0, 1.0, 0.0, 0.0));
  } else if (surface) {
    const vec2 uv = (vec2(pixel) + 0.5) * pc.ao_viewport.zw;
    const bool current_valid = raw >= 0.0 && !isnan(raw);
    const float gx = GentleSlope(z, tile_z[ly * kTile + lx - 1], tile_z[ly * kTile + lx + 1]);
    const float gy = GentleSlope(z, tile_z[(ly - 1) * kTile + lx], tile_z[(ly + 1) * kTile + lx]);

    // This frame's local statistics (Microsoft CalculateMeanVariance: 9x9, valid values, Bessel).
    float sum = 0.0;
    float sum_sq = 0.0;
    float n = 0.0;
    for (int dy = -kRadius; dy <= kRadius; ++dy) {
      for (int dx = -kRadius; dx <= kRadius; ++dx) {
        const float v = tile_value[(ly + dy) * kTile + lx + dx];
        if (!(v >= 0.0)) continue;
        sum += v;
        sum_sq += v * v;
        n += 1.0;
      }
    }
    const float mean = n > 0.0 ? sum / n : raw;
    const float variance = n > 1.0 ? max((sum_sq / n - mean * mean) * (n / (n - 1.0)), 0.0) : 0.0;

    // The previous AO frame's value at this point (reverse reprojection by the game's camera).
    float cached = 0.0;
    float cached_sq = 0.0;
    uint frames = 0u;
    if (step.info.x == 1u) {
      const vec3 flip = vec3(1.0, -1.0, -1.0);
      const vec3 p = ViewspacePosition(uv, z) * flip;
      const mat3 turn = transpose(mat3(step.prev0.xyz, step.prev1.xyz, step.prev2.xyz));
      const vec3 move = vec3(step.prev0.w, step.prev1.w, step.prev2.w);
      const vec3 q = (turn * p + move) * flip;  // the previous frame's view space (x right, y up, z ahead)
      if (q.z > 0.0) {
        const vec2 uv_prev = (q.xy / q.z - pc.ndc_to_view.zw) / pc.ndc_to_view.xy;
        const float tolerance = 0.01 * q.z + 2.0 * max(abs(gx), abs(gy)) + 0.002;
        cache_valid = FetchHistory(uv_prev, q.z, tolerance, size, cached, cached_sq, frames);
      }
    }

    // Blend with this frame (Microsoft BlendWithCurrentFrame).
    const uint max_frames = clamp(step.info.w, 1u, 64u);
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
      value = cached;
      value_sq = cached_sq;
      frames_out = frames;
    }

    float visibility = clamp(value, 0.03, 1.0);  // the main pass's floor (XeGTAO)
    if (isnan(visibility)) visibility = 1.0;
    imageStore(OutAO, pixel, vec4(visibility));
    imageStore(HistoryOut, pixel,
               frames_out != 0u ? vec4(value, value_sq, float(frames_out), z) : vec4(1.0, 1.0, 0.0, 0.0));
  }

  if (surface) {
    atomicAdd(group_counts[0], 1u);
    if (cache_valid) atomicAdd(group_counts[1], 1u);
    atomicAdd(group_counts[2], frames_out);
    if (frames_out < 3u) atomicAdd(group_counts[3], 1u);
    if (clamped) atomicAdd(group_counts[4], 1u);
  }
  memoryBarrierShared();
  barrier();
  if (local < 5u) {
    const uint count = group_counts[local];
    const uint block = (uint(pc.quality.w + 0.5) & 15u) * 8u;
    if (count != 0u && block + local < uint(stats.length())) atomicAdd(stats[block + local], count);
  }
}
