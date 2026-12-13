#version 460
#extension GL_EXT_ray_query : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_GOOGLE_include_directive : require

// Detroit RT GI (research only; DETROIT_RT_POC, Dec 2): one diffuse bounce, ray traced, at the RT
// reflection pass (sssr_runtime.cpp RecordRt, right after the reflection trace, same sets 0-2).
//
// Source: NVIDIA Kickstart RT, shaders/Reflection_GI_rt.hlsli (GI mode): cosine-weighted rays around
// the surface normal, the hit's light taken from a cache of the lit screen, a miss gives no light,
// the result is radiance before albedo (albedo is applied when composing). Ours: the hit's colour
// comes from the reflection pass's sources (the screen, the colour memory, object / surface colours:
// detroit_rt_reflect.glsli TraceRayRt + ApplyMemory), the sky map's colour counts as no light (as
// DGI's screen-space GI: the game's ambient light already holds the sky), a hit without any colour
// is left out of the average (it is unknown, not black).
//
// Output (set 1 binding 22, rgba16f, the reflection pass's size / divisor): rgb = the mean radiance
// of the rays (cosine-weighted incoming light, before albedo = SSGI's OutGI.rgb), a = the sample's
// view depth in metres (> 0), negated when no ray found a colour, 0 for the sky. DGI's SSGI passes
// (adapter_runtime.cpp RecordSsgi, detroit_rt_gi_import) take it in place of SSGI's own trace: its
// temporal pass, denoiser and composite (albedo estimate, fade, bounce limit) do the rest.
//
// SPDX-License-Identifier: MIT

#define RT_AIM 0
#define RT_NO_MAIN 1
#include "detroit_rt_reflect.glsli"

layout(set = 1, binding = 22, rgba16f) uniform writeonly image2D RtGiOut;

// GI pipelines reuse specialization constant 0 (kRtSplitPercent in the reflection pass): bits 0-7 rays
// per sample, bits 8-15 the divisor (one sample per divisor x divisor pixels of the reflection pass).

// Light-source cap (as DGI's SSGI, detroit_ssgi_main kSceneRatio): a ray's light may be at most this
// many times the screen's average luminance (lamps, bulbs and neon would otherwise bounce as halos
// and speckle; the game lights their surroundings already).
const float kSceneRatio = 4.0;

// Hilbert curve + R2 sequence spatio-temporal noise (XeGTAO vaGTAO.hlsl; copied from detroit_ao_rt, Dec 2 pm).
uint GiHilbertIndex(uint pos_x, uint pos_y) {
  const uint kHilbertWidth = 64u;
  uint index = 0u;
  for (uint level = kHilbertWidth / 2u; level > 0u; level /= 2u) {
    uint region_x = (pos_x & level) > 0u ? 1u : 0u;
    uint region_y = (pos_y & level) > 0u ? 1u : 0u;
    index += level * level * ((3u * region_x) ^ region_y);
    if (region_y == 0u) {
      if (region_x == 1u) {
        pos_x = (kHilbertWidth - 1u) - pos_x;
        pos_y = (kHilbertWidth - 1u) - pos_y;
      }
      uint temp = pos_x;
      pos_x = pos_y;
      pos_y = temp;
    }
  }
  return index;
}

vec2 GiSpatioTemporalNoise(uvec2 pixel, uint temporal_index) {
  uint index = GiHilbertIndex(pixel.x % 64u, pixel.y % 64u);
  index += 288u * (temporal_index % 64u);
  return fract(0.5 + float(index) * vec2(0.75487766624669276005, 0.5698402909980532659114));
}

// Tile ray sharing (Dec 5 2026, 16 x 16 groups, shared memory) was removed the same day: the author saw its tile edges, and
// its ~29 KB of shared memory slowed the trace even with sharing off. The seamless replacement is the always-on gather
// in detroit_rt_gi_import (notes\RT GI noise.md).

// Per-sample results of TraceSample.
vec3 g_n = vec3(0.0, 0.0, 1.0);
vec3 g_p = vec3(0.0);
float g_depth = 0.0;
uint g_coloured = 0u;
uint g_uncoloured = 0u;
uint g_missed = 0u;
uint g_capped = 0u;
uint g_normal_kind = 0u;  // 1 flagged game normal, 2 unflagged game normal (specular colour), 3 depth-built
bool g_compared = false;
bool g_agrees = false;

// Returns 0 out of the image, 1 the sky, 2 no usable normal, 3 traced (result in out_colour / out_weight).
int TraceSample(ivec2 gi, ivec2 size, int rays, int divisor, out vec3 out_sum, out float out_weight) {
  out_sum = vec3(0.0);
  out_weight = 0.0;
  if (any(lessThan(gi, ivec2(0))) || any(greaterThanEqual(gi, size))) return 0;
  const ivec2 view_size = max(ivec2(CB._uiOutputViewportSize), ivec2(1));
  // The traced pixel of this sample's divisor x divisor block (Dec 5 2026 code review, Dec 2 Worth 5): it was always the
  // same one (the block's middle), so thin details between those pixels never got a sample. Now it steps through the
  // block, one pixel per record (all of a 2x2 block in 4 frames); the import keeps a sample only at its own stored depth
  // (alpha), and SSGI's history averages the positions.
  const uint block_step = MemoryRecord() % uint(divisor * divisor);
  const ivec2 in_block = ivec2(int(block_step) % divisor, int(block_step) / divisor);
  const ivec2 pix = min(gi * divisor + in_block, view_size - 1);
  g_spec_pix = ivec2((vec2(((pix * ivec2(2)) * CB._iScaleNeo4k.xy) + CB._iInputViewportOrigin) + vec2(0.5))
                     * CB._fUpscalingFactor);

  const float depth0 = texelFetch(DepthSampler, pix, 0).x;
  if (!(depth0 > 0.0)) return 1;  // the sky
  const uint eye = CB._uEyeIndex;
  const vec2 uv0 = vec2(pix) * CB._fOutputViewportInverseSize;
  const vec3 view_ray = (CB._mInvProjection[eye] * vec4(uv0 * 2.0 - 1.0, 0.0, 1.0)).xyz;
  const vec3 P0 = view_ray * (1.0 / depth0);
  const float view_depth = max(-P0.z, 1.0e-3);
  g_p = P0;
  g_depth = view_depth;
  const vec3 V = normalize(-P0);

  // Normals (the author, Dec 2: the game's first, depth-built ones only as a fallback). The game marks only its SSR
  // surfaces (flag bits 30-31, ~23 % of pixels), but its own cubemap pass (0x32EC9A05, dumps\lighting) decodes
  // the normal of every pixel that has a specular colour without looking at the flags: those words hold normals
  // too. So: the game's normal where it is flagged or the pixel has a specular colour (the game's own rule), else
  // the one rebuilt from depth. Counted against the depth-built normal (words 71-77) to check that claim.
  vec3 n = vec3(0.0, 0.0, 1.0);
  uint normal_kind = 0u;
  vec3 depth_n;
  const bool depth_ok = RebuiltViewNormal(pix, depth_n) && !any(isnan(depth_n));
  {
    const uvec4 gathered = textureGather(
        NormalSSRSampler, ((vec2(g_spec_pix) + vec2(0.5)) * (0.5 * CB._fUpscalingInvFactor)) * CB._fInputTexelSize);
    const bool flagged = (((gathered.x | gathered.y) | gathered.z | gathered.w) & kFlagMask) != 0u;
    const vec3 specular = texelFetch(SpecularColor, g_spec_pix, 0).rgb;
    const bool has_specular = specular.r > 0.0 || specular.g > 0.0 || specular.b > 0.0;
    const uint word = SelectNormalWord(gathered);
    // rt_jobs.flags bit 5 (RtPocGameNormals off / the F2 comparison shot): unflagged pixels take the depth-built
    // normal, as before Dec 2.
    const bool unflagged_ok = has_specular && (rt_jobs.flags & 32u) == 0u;
    if ((flagged || unflagged_ok) && word != 0u) {
      vec3 game = normalize(DecodeNormal(word));
      // A shading normal may face slightly away from the camera: mirror its view component (as SSGI).
      game = normalize(game - 2.0 * min(dot(game, V), 0.0) * V);
      if (!any(isnan(game)) && !any(isinf(game))) {
        n = game;
        normal_kind = flagged ? 1u : 2u;
      }
    }
  }
  if (normal_kind == 0u) {
    if (!depth_ok) return 2;
    n = depth_n;
    normal_kind = 3u;
  }
  g_n = n;
  g_normal_kind = normal_kind;
  g_compared = normal_kind != 3u && depth_ok;
  g_agrees = g_compared && dot(n, depth_n) > 0.7071;  // within 45 degrees

  // The screen's average luminance (the reflection pass's highlight cap does the same: the colour
  // pyramid's smallest level, 3 x 3 points).
  float cap_luminance = 0.0;
  {
    const int levels = textureQueryLevels(ColorSampler);
    vec3 average = vec3(0.0);
    for (int gy = 0; gy < 3; ++gy) {
      for (int gx = 0; gx < 3; ++gx) {
        const vec2 view_uv = (vec2(float(gx), float(gy)) + 0.5) / 3.0;
        const vec2 tex_uv = vec2(fma(view_uv.x, CB._vInputViewportScaleBias.x, CB._vInputViewportScaleBias.z),
                                 fma(view_uv.y, CB._vInputViewportScaleBias.y, CB._vInputViewportScaleBias.w));
        average += max(textureLod(ColorSampler, tex_uv, float(max(levels - 1, 0))).rgb, vec3(0.0));
      }
    }
    const float average_luminance = dot(average / 9.0, vec3(0.2126, 0.7152, 0.0722));
    if (average_luminance > 0.0 && !isinf(average_luminance)) cap_luminance = kSceneRatio * average_luminance;
  }

  // Tangent frame (Duff et al. 2017, branchless).
  const float s = n.z >= 0.0 ? 1.0 : -1.0;
  const float a = -1.0 / (s + n.z);
  const float c = n.x * n.y * a;
  const vec3 t = vec3(1.0 + s * n.x * n.x * a, s * c, -s * n.x);
  const vec3 b = vec3(c, s + n.y * n.y * a, -n.y);

  g_learn_object = false;  // GI rays teach nothing ...
  g_memory_count = false;  // ... and are not counted as reflection rays
  const uint record = MemoryRecord();
  const uint seed = MemoryHash((uint(gi.x) | (uint(gi.y) << 16u)) ^ (record * 0x9E3779B9u));
  // Dec 2 pm (RT GI noise): Hilbert curve + R2 sequence per sample and frame (XeGTAO's spatio-temporal noise, as
  // detroit_ao_rt) instead of white noise, so the directions a pixel sees over frames cover the hemisphere evenly
  // and the history converges faster. Header flag bit 6 = the white noise of before (comparison shots).
  const bool white_noise = (rt_jobs.flags & 64u) != 0u;
  const vec2 sequence = GiSpatioTemporalNoise(uvec2(gi), record);
  vec3 sum = vec3(0.0);
  float weight = 0.0;
  for (int i = 0; i < rays; ++i) {
    const uint h = MemoryHash(seed ^ (uint(i) * 0x85EBCA6Bu));
    // Cosine-weighted direction; the rays of one sample split the disc into strata (white noise) or step along
    // the R2 sequence from this sample's Hilbert / R2 point (as detroit_ao_rt).
    const vec2 r2 = fract(sequence + float(i) * vec2(0.75487766624669276005, 0.5698402909980532659114));
    const float u1 = white_noise ? (float(i) + float(h & 0xFFFFu) / 65536.0) / float(rays) : r2.x;
    const float u2 = white_noise ? float(h >> 16u) / 65536.0 : r2.y;
    const float radius = sqrt(u2);
    const float phi = 6.28318530718 * u1;
    const vec3 R = normalize(t * (cos(phi) * radius) + b * (sin(phi) * radius) + n * sqrt(max(1.0 - u2, 0.0)));
    const vec3 H = normalize(R + V);
    RayResult r = TraceRayRt(uv0, P0, n, H, R, 0.0, eye, rt_jobs.ray_mask & ~0x0Cu);  // no shadow-map objects (reflections only), no glass-only (0x08)
    ApplyMemory(r, uv0, eye, h);
    if (r.weight > 0.0 && r.reason != 49) {
      vec3 colour = max(r.color, vec3(0.0));
      if (any(isnan(colour)) || any(isinf(colour))) colour = vec3(0.0);
      const float luminance = dot(colour, vec3(0.2126, 0.7152, 0.0722));
      if (cap_luminance > 0.0 && luminance > cap_luminance) {
        colour *= cap_luminance / luminance;
        ++g_capped;
      }
      const float w = min(r.weight, 1.0);
      sum += colour * w;
      weight += w;
      ++g_coloured;
    } else if (g_rt_hit_known) {
      ++g_uncoloured;  // unknown: left out of the average
    } else {
      weight += 1.0;  // nothing within reach, or the sky: no bounce light
      ++g_missed;
    }
  }
  out_sum = sum;
  out_weight = weight;
  return 3;
}

void main() {
  g_memory_for_gi = true;  // the colour memory's look-up bit 1 (detroit_rt_common.glsli MemoryLookupsOn)
  const ivec2 size = imageSize(RtGiOut);
  const int rays = clamp(kRtSplitPercent & 255, 1, 8);
  const int divisor = clamp((kRtSplitPercent >> 8) & 255, 1, 4);
  const ivec2 gi = ivec2(gl_GlobalInvocationID.xy);
  vec3 sum;
  float weight;
  const int kind = TraceSample(gi, size, rays, divisor, sum, weight);
  vec3 result = weight > 0.0 ? sum / weight : vec3(0.0);
  if (kind == 0) return;
  if (kind == 1) {
    imageStore(RtGiOut, gi, vec4(0.0));  // the sky
    return;
  }
  if (kind == 2) {
    imageStore(RtGiOut, gi, vec4(0.0, 0.0, 0.0, -g_depth));
    return;
  }
  if (any(isnan(result)) || any(isinf(result))) {
    atomicAdd(rt_memory_stats[kRtFrameStats + 730u], 1u);  // Dec 13 2026: word 730, RT GI's NaN / Inf (made 0 here)
    result = vec3(0.0);
  }
  imageStore(RtGiOut, gi, vec4(clamp(result, vec3(0.0), vec3(65504.0)), weight > 0.0 ? g_depth : -g_depth));

  // Counters (detroit_rt_common.glsli kRtFrameStats words 66-77): samples, coloured rays, rays hitting
  // something without colour, rays finding nothing (or the sky), rays held to the light-source cap; normals.
  const uvec4 counts = subgroupAdd(uvec4(1u, g_coloured, g_uncoloured, g_missed));
  const uint capped_sum = subgroupAdd(g_capped);
  const uvec3 kinds = subgroupAdd(uvec3(g_normal_kind == 1u ? 1u : 0u, g_normal_kind == 2u ? 1u : 0u,
                                        g_normal_kind == 3u ? 1u : 0u));
  const uvec4 checks = subgroupAdd(uvec4(g_compared && g_normal_kind == 1u ? 1u : 0u,
                                         g_agrees && g_normal_kind == 1u ? 1u : 0u,
                                         g_compared && g_normal_kind == 2u ? 1u : 0u,
                                         g_agrees && g_normal_kind == 2u ? 1u : 0u));
  if (subgroupElect()) {
    atomicAdd(rt_memory_stats[kRtFrameStats + 66u], counts.x);
    if (counts.y != 0u) atomicAdd(rt_memory_stats[kRtFrameStats + 67u], counts.y);
    if (counts.z != 0u) atomicAdd(rt_memory_stats[kRtFrameStats + 68u], counts.z);
    if (counts.w != 0u) atomicAdd(rt_memory_stats[kRtFrameStats + 69u], counts.w);
    if (capped_sum != 0u) atomicAdd(rt_memory_stats[kRtFrameStats + 70u], capped_sum);
    if (kinds.x != 0u) atomicAdd(rt_memory_stats[kRtFrameStats + 71u], kinds.x);
    if (kinds.y != 0u) atomicAdd(rt_memory_stats[kRtFrameStats + 72u], kinds.y);
    if (kinds.z != 0u) atomicAdd(rt_memory_stats[kRtFrameStats + 73u], kinds.z);
    if (checks.x != 0u) atomicAdd(rt_memory_stats[kRtFrameStats + 74u], checks.x);
    if (checks.y != 0u) atomicAdd(rt_memory_stats[kRtFrameStats + 75u], checks.y);
    if (checks.z != 0u) atomicAdd(rt_memory_stats[kRtFrameStats + 76u], checks.z);
    if (checks.w != 0u) atomicAdd(rt_memory_stats[kRtFrameStats + 77u], checks.w);
  }
}
