#version 450

// Detroit SSGI - part of the RenoDX Detroit: Become Human add-on.
//
// Portions of this file are derived from XeGTAO
// (https://github.com/GameTechDev/XeGTAO), Copyright (C) 2016-2021 Intel
// Corporation, released under the MIT License. See LICENSE-XeGTAO.md.
// The visibility-bitmask GI gather is an independent implementation of the
// technique described in "Screen Space Indirect Lighting with Visibility
// Bitmask" (Therrien, Levesque, Gilet, 2023).
//
// SPDX-License-Identifier: MIT

// Per-frame constants (112 bytes, std140). A uniform buffer is used instead of
// push constants so the game's (and RenoDX's) push-constant state is never
// disturbed inside the hooked TAA command stream. Must match
// ssgi::Constants in ssgi_state.hpp.
layout(set = 0, binding = 13, std140) uniform SsgiConstants {
  vec4 viewport;    // width, height, 1/width, 1/height
  vec4 ndc_to_view; // mul.x, mul.y, add.x, add.y
  vec4 camera;      // depth_mul, depth_add, sky_view_z, noise_index
  vec4 gi;          // radius, thickness, slice_count, steps_per_slice
  vec4 composite;   // intensity, ao_strength, debug_view, depth_mip_offset
  vec4 temporal;    // history_valid, current_weight, depth_tolerance, color_mip_offset
  vec4 resolution;  // gi_width, gi_height, gi_lod (0 full, 1 half), second_bounce_gain
  vec4 method;      // gi_method, profile, game_normals (0/1), denoise mode
  vec4 limits;      // fade_distance, bounce_limit, limit_floor, compare split x
  vec4 svgf;        // x: SVGF GI denoiser on (0/1); y-w: detroit_ssgi_svgf only
  vec4 extra;       // research builds: x game albedo bound; y RT GI temporal (1 = below); z its most frames
  vec4 extra2;      // research builds: y bit 2 = RT GI pixels with alpha 0 are unknown light (detroit_rt_gi_import)
  vec4 extra3;      // Dec 5 2026: x the New filter's clamp (standard deviations, 0.6), y its history drop (4)
} pc;

// RT GI's unknown light (Dec 4 2026, detroit_rt_gi_import): a pixel written with alpha 0 had no known colour this
// frame. It is not a sample: the neighbourhood statistics and the spike removal leave it out, and RtGiTemporal keeps
// its history (else the mean of its known neighbours, else no bounce light yet).
bool RtGiKeepUnknown() { return pc.extra.y > 0.5 && (int(pc.extra2.y + 0.5) & 4) != 0; }

const float kPi = 3.1415926535897932;
const float kHalfPi = 1.5707963267948966;

// Pass 3: temporal accumulation. Removes single-pixel spikes (scale-free:
// clamped to the brightest neighbour), reprojects last frame's result with
// Detroit's motion vectors (previous_uv = uv - mv), rejects history whose
// stored depth disagrees, clamps it to the current 3x3 neighbourhood range
// (anti-ghosting), trusts it less on fast motion, and blends.
// For the SVGF GI denoiser (svgf.x) it also accumulates the first and second moment
// of the GI's luminance with the same reprojection and writes them with the history
// length and the resulting variance (mean square - mean^2; from the 3x3
// neighbourhood while the history is shorter than 4 frames), see detroit_ssgi_svgf.
// With the denoiser off it writes an empty moment history (length 0).

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(set = 0, binding = 6) uniform sampler2D ViewZ;            // mip 0 = this frame's view depth
layout(set = 0, binding = 10) uniform sampler2D CurrentGI;       // raw main-pass output
layout(set = 0, binding = 14) uniform sampler2D MotionVectors;   // RG16F, normalized UV
layout(set = 0, binding = 15) uniform sampler2D HistoryGI;
layout(set = 0, binding = 16) uniform sampler2D HistoryDepth;
layout(set = 0, binding = 17, rgba16f) uniform writeonly image2D OutHistoryGI;
layout(set = 0, binding = 18, r32f) uniform writeonly image2D OutHistoryDepth;
layout(set = 0, binding = 35) uniform sampler2D MomentsHistory;  // (mean, mean square, length, variance)
layout(set = 0, binding = 36, rgba16f) uniform writeonly image2D OutMoments;

float Luma(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }

// RT GI temporal (research builds, Dec 2 pm; pc.extra.y = 1 while RT GI runs with RtPocGiDenoise). RT GI has one
// ray per 2x2 pixels, so its 3x3 neighbourhood is a few correlated samples: the clip below kept pulling the history
// back to this frame's noise. This follows Microsoft's RTAO temporal supersampling instead (DirectX-Graphics-
// Samples D3D12RaytracingRealTimeDenoisedAmbientOcclusion, as detroit_ao_rt_history):
//  - CalculateMeanVarianceCS: this frame's mean and (Bessel) variance over a 9x9 window (here 5x5 taps 2 pixels
//    apart; ours: taps on another surface, view z off by more than 5 %, are left out);
//  - TemporalSupersampling_ReverseReprojectCS: the history from 2x2 bilinear taps that pass a depth test, with its
//    frame count (tspp, kept in the moments' z, which SVGF reads as its history length);
//  - BlendWithCurrentFrameCS: history clamped to mean +- max(0.6 x std dev, tolerance) (StdDevGamma 0.6); the
//    frame count drops by saturate(4 x clamp change) (ClampDifferenceToTsppScale 4); count + 1 up to the most
//    frames (MaxTspp 33; here pc.extra.z); blend max(1 / count, 1 / most).
//  Ours: radiance is HDR, so the tolerance (MinStdDevTolerance 0.05) and the clamp change are relative to the
//  window mean.
void RtGiTemporal(ivec2 pixel, ivec2 size, int gi_lod, float view_z, vec4 current) {
  const bool sky = !(view_z > 0.0) || view_z >= pc.camera.z;
  vec4 result = current;
  float frames = 0.0;
  float luma = max(Luma(current.rgb), 0.0);
  vec2 m = vec2(luma, luma * luma);
  float variance = 0.0;
  if (!sky) {
    vec3 s1 = vec3(0.0);
    vec3 s2 = vec3(0.0);
    vec2 l = vec2(0.0);
    float n = 0.0;
    const bool keep_unknown = RtGiKeepUnknown();
    const bool current_known = !keep_unknown || current.a > 0.5;
    for (int y = -2; y <= 2; ++y) {
      for (int x = -2; x <= 2; ++x) {
        const ivec2 p = clamp(pixel + 2 * ivec2(x, y), ivec2(0), size - 1);
        const float z = texelFetch(ViewZ, p, gi_lod).r;
        if (!(abs(z - view_z) <= 0.05 * view_z)) continue;
        const vec4 cs = texelFetch(CurrentGI, p, 0);
        if (keep_unknown && cs.a < 0.5) continue;  // unknown light: not a sample
        const vec3 c = max(cs.rgb, vec3(0.0));
        s1 += c;
        s2 += c * c;
        const float cl = Luma(c);
        l += vec2(cl, cl * cl);
        n += 1.0;
      }
    }
    const float known_taps = n;
    n = max(n, 1.0);
    const vec3 mean = s1 / n;
    const vec3 window_variance = n > 1.5 ? max((s2 / n - mean * mean) * (n / (n - 1.0)), vec3(0.0)) : vec3(0.0);
    const float window_luma_variance = n > 1.5 ? max((l.y / n - (l.x / n) * (l.x / n)) * (n / (n - 1.0)), 0.0) : 0.0;
    const float most = max(pc.extra.z, 1.0);

    float cached_frames = 0.0;
    vec4 history = vec4(0.0);
    vec2 history_m = vec2(0.0);
    if (pc.temporal.x > 0.5) {
      const vec2 uv = (vec2(pixel) + 0.5) / pc.resolution.xy;
      const ivec2 motion_pixel = min(pixel << gi_lod, ivec2(pc.viewport.xy) - 1);
      const vec2 previous_uv = uv - texelFetch(MotionVectors, motion_pixel, 0).xy;
      if (all(greaterThanEqual(previous_uv, vec2(0.0))) && all(lessThanEqual(previous_uv, vec2(1.0)))) {
        const vec2 texel = previous_uv * pc.resolution.xy - 0.5;
        const ivec2 base = ivec2(floor(texel));
        const vec2 f = texel - vec2(base);
        const float tolerance = pc.temporal.z * view_z;
        vec4 sum = vec4(0.0);
        vec3 moments_sum = vec3(0.0);
        float weight_sum = 0.0;
        for (int i = 0; i < 4; ++i) {
          const ivec2 offset = ivec2(i & 1, i >> 1);
          const ivec2 tap = clamp(base + offset, ivec2(0), size - 1);
          const float w = (offset.x == 1 ? f.x : 1.0 - f.x) * (offset.y == 1 ? f.y : 1.0 - f.y);
          if (abs(texelFetch(HistoryDepth, tap, 0).r - view_z) <= tolerance) {
            sum += texelFetch(HistoryGI, tap, 0) * w;
            moments_sum += texelFetch(MomentsHistory, tap, 0).xyz * w;
            weight_sum += w;
          }
        }
        if (weight_sum > 1e-3) {
          history = sum / weight_sum;
          const vec3 hm = moments_sum / weight_sum;
          history_m = hm.xy;
          cached_frames = hm.z;
        }
      }
    }
    if (!current_known) {
      // Unknown light here this frame: keep the history as it was (no new sample, so not counted up); without one,
      // the known neighbours' mean; without those, no bounce light yet (frames 0: the next frame starts afresh).
      if (cached_frames >= 0.5) {
        result = vec4(history.rgb, 1.0);
        frames = min(floor(cached_frames + 0.5), most);
        m = history_m;
      } else if (known_taps > 0.5) {
        result = vec4(mean, 1.0);
        frames = 1.0;
        const float mean_luma = max(Luma(mean), 0.0);
        m = vec2(mean_luma, mean_luma * mean_luma);
      } else {
        result = vec4(0.0, 0.0, 0.0, 1.0);
        frames = 0.0;
        m = vec2(0.0);
      }
    } else if (cached_frames >= 0.5) {
      // Clamp width and history drop: test words "gamma" / "drop" (Dec 5 2026, RT GI grain; 0.6 / 4 as before).
      const vec3 spread = max(pc.extra3.x * sqrt(window_variance), 0.05 * mean + vec3(1e-5));
      const vec3 clamped = clamp(history.rgb, mean - spread, mean + spread);
      const float change = Luma(abs(clamped - history.rgb)) / max(Luma(mean), 1e-4);
      cached_frames = mix(cached_frames, 0.0, clamp(pc.extra3.y * change, 0.0, 1.0));
      frames = min(floor(cached_frames + 0.5) + 1.0, most);
      const float a = max(1.0 / frames, 1.0 / most);
      result = vec4(mix(clamped, current.rgb, a), mix(history.a, current.a, a));
      m = mix(history_m, m, a);
    } else {
      frames = 1.0;
    }
    variance = max(m.y - m.x * m.x, 0.0);
    // m is the spread of single frames; the colour is their average over `frames`, so its noise is about
    // variance / frames (review Worth 13). Capped at 8 so settled areas still get some blur.
    if (frames >= 4.0) variance /= min(frames, 8.0);
    if (frames < 4.0) variance = window_luma_variance * (4.0 / max(frames, 1.0));  // as the SVGF moments below
  }
  if (any(isnan(result)) || any(isinf(result))) result = current;
  result.a = 1.0;  // RT GI has no AO term (detroit_rt_gi_import); alpha 0 only marked unknown light
  imageStore(OutHistoryGI, pixel, max(result, vec4(0.0)));
  imageStore(OutHistoryDepth, pixel, vec4(view_z));
  vec4 moments = sky ? vec4(0.0) : vec4(min(m, vec2(60000.0)), frames, min(variance, 60000.0));
  if (any(isnan(moments)) || any(isinf(moments))) moments = vec4(0.0);
  imageStore(OutMoments, pixel, moments);
}

void main() {
  // Runs at the GI resolution (see the main pass); history is stored there too.
  ivec2 pixel = ivec2(gl_GlobalInvocationID.xy);
  ivec2 size = ivec2(pc.resolution.xy);
  if (any(greaterThanEqual(pixel, size))) return;
  int gi_lod = int(pc.resolution.z + 0.5);

  float view_z = texelFetch(ViewZ, pixel, gi_lod).r;
  vec4 current = texelFetch(CurrentGI, pixel, 0);

  // Spike removal: a pixel may not be brighter than its brightest neighbour.
  // The same pass gathers the neighbourhood range used to clamp history.
  // The same pass gathers the neighbourhood's mean and variance, used to clip
  // history (variance clipping): unlike a min/max box, a single noisy
  // neighbour cannot stretch the accepted range.
  float neighbour_max = 0.0;
  float known_neighbours = 0.0;
  vec4 moment1 = vec4(0.0);
  vec4 moment2 = vec4(0.0);
  vec2 luma_moments = vec2(0.0);  // SVGF: neighbourhood luminance mean / mean square
  for (int y = -1; y <= 1; ++y) {
    for (int x = -1; x <= 1; ++x) {
      if (x == 0 && y == 0) continue;
      ivec2 p = clamp(pixel + ivec2(x, y), ivec2(0), size - 1);
      vec4 neighbour = texelFetch(CurrentGI, p, 0);
      if (!RtGiKeepUnknown() || neighbour.a > 0.5) {  // unknown RT GI light is not a neighbour (Dec 4 2026)
        neighbour_max = max(neighbour_max, Luma(neighbour.rgb));
        known_neighbours += 1.0;
      }
      moment1 += neighbour;
      moment2 += neighbour * neighbour;
      float neighbour_luma = max(Luma(neighbour.rgb), 0.0);
      luma_moments += vec2(neighbour_luma, neighbour_luma * neighbour_luma);
    }
  }
  float current_luma = Luma(current.rgb);
  if (current_luma > neighbour_max && current_luma > 0.0 && known_neighbours > 0.5) {
    current.rgb *= neighbour_max / current_luma;
  }
  if (pc.extra.y > 0.5) {
    RtGiTemporal(pixel, size, gi_lod, view_z, current);  // RT GI (research builds): see above
    return;
  }
  const bool svgf = pc.svgf.x > 0.5;
  float svgf_luma = max(Luma(current.rgb), 0.0);
  luma_moments = (luma_moments + vec2(svgf_luma, svgf_luma * svgf_luma)) / 9.0;
  vec3 svgf_history = vec3(0.0);  // reprojected (mean, mean square, length)
  bool svgf_history_valid = false;
  moment1 += current;
  moment2 += current * current;
  vec4 mean = moment1 / 9.0;
  vec4 sigma = sqrt(max(moment2 / 9.0 - mean * mean, vec4(0.0)));

  vec4 result = current;
  bool sky = !(view_z > 0.0) || view_z >= pc.camera.z;
  if (pc.temporal.x > 0.5 && !sky) {
    vec2 uv = (vec2(pixel) + 0.5) / pc.resolution.xy;
    // Motion vectors are full resolution; take the one under this GI pixel.
    ivec2 motion_pixel = min(pixel << gi_lod, ivec2(pc.viewport.xy) - 1);
    vec2 motion = texelFetch(MotionVectors, motion_pixel, 0).xy;
    vec2 previous_uv = uv - motion;
    float motion_pixels = length(motion * pc.viewport.xy);
    if (all(greaterThanEqual(previous_uv, vec2(0.0))) && all(lessThanEqual(previous_uv, vec2(1.0)))) {
      // Manual bilinear with per-tap depth rejection.
      vec2 texel = previous_uv * pc.resolution.xy - 0.5;
      ivec2 base = ivec2(floor(texel));
      vec2 f = texel - vec2(base);
      float tolerance = pc.temporal.z * view_z;
      vec4 sum = vec4(0.0);
      vec3 moments_sum = vec3(0.0);
      float weight_sum = 0.0;
      for (int i = 0; i < 4; ++i) {
        ivec2 offset = ivec2(i & 1, i >> 1);
        ivec2 tap = clamp(base + offset, ivec2(0), size - 1);
        float w = (offset.x == 1 ? f.x : 1.0 - f.x) * (offset.y == 1 ? f.y : 1.0 - f.y);
        float history_z = texelFetch(HistoryDepth, tap, 0).r;
        if (abs(history_z - view_z) <= tolerance) {
          sum += texelFetch(HistoryGI, tap, 0) * w;
          if (svgf) moments_sum += texelFetch(MomentsHistory, tap, 0).xyz * w;
          weight_sum += w;
        }
      }
      if (svgf && weight_sum > 0.05) {
        svgf_history = moments_sum / weight_sum;
        svgf_history_valid = svgf_history.z >= 0.5;  // 0 = no moments last frame
      }
      if (weight_sum > 0.05) {
        vec4 history = sum / weight_sum;
        // Anti-ghosting: history is clipped to mean +- gamma * sigma of what
        // this frame sees around the pixel. The raw GI is noisy, so gamma is
        // generous while still; it tightens on fast motion, where trails form.
        float motion_factor = clamp(motion_pixels / 16.0, 0.0, 1.0);
        float gamma = mix(2.0, 1.0, motion_factor);
        history = clamp(history, mean - gamma * sigma, mean + gamma * sigma);
        // Confidence drops where only part of the footprint survived and on
        // fast motion (reprojection is least reliable there).
        float current_weight = mix(1.0, pc.temporal.y, clamp(weight_sum, 0.0, 1.0));
        current_weight = mix(current_weight, max(current_weight, 0.5), motion_factor);
        result = mix(history, current, current_weight);
      }
    }
  }
  imageStore(OutHistoryGI, pixel, max(result, vec4(0.0)));
  imageStore(OutHistoryDepth, pixel, vec4(view_z));

  // SVGF moments (see the top). Moments blend at 20% per frame once the history is
  // long (as in the paper), faster while it is short.
  vec4 moments = vec4(0.0);
  if (svgf && !sky) {
    vec2 m = vec2(svgf_luma, svgf_luma * svgf_luma);
    float history_length = 1.0;
    if (svgf_history_valid) {
      history_length = min(svgf_history.z + 1.0, 32.0);
      m = mix(svgf_history.xy, m, max(1.0 / history_length, 0.2));
    }
    float variance = max(m.y - m.x * m.x, 0.0);
    if (history_length < 4.0) {
      // Too few frames for a temporal estimate: use the neighbourhood's, boosted while
      // the history is this short so new areas get blurred more.
      variance = max(luma_moments.y - luma_moments.x * luma_moments.x, 0.0)
                 * (4.0 / history_length);
    }
    moments = vec4(min(m, vec2(60000.0)), history_length, min(variance, 60000.0));
    if (any(isnan(moments)) || any(isinf(moments))) moments = vec4(0.0);
  }
  imageStore(OutMoments, pixel, moments);
}
