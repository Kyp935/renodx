#version 450

// Detroit SSGI - part of the RenoDX Detroit: Become Human add-on.
//
// SVGF-style GI denoiser ("GI Denoiser: SVGF"): an edge-avoiding a-trous wavelet
// filter guided by the variance of the GI, after "Spatiotemporal Variance-Guided
// Filtering: Real-Time Reconstruction for Path-Traced Global Illumination"
// (Schied, Kaplanyan, Wyman, Patney, Chaitanya, Burgess, Liu, Dachsbacher, Lefohn,
// Salvi; HPG 2017). Our own implementation for this pipeline (no code from the
// paper's authors).
//
// The temporal pass (detroit_ssgi_temporal) accumulates the GI and, while this
// denoiser is on, the first and second moment of its luminance and their history
// length. Their difference is the per-pixel variance: how noisy that pixel's GI
// still is. This pass is run four times (specialization constant kIteration =
// 0..3, tap spacing 1, 2, 4, 8 GI pixels) on a 5x5 B3-spline kernel. Each tap is
// weighted by:
//   - depth: how far the tap lies from the centre's surface plane (so slanted
//     floors and walls blur along themselves, silhouettes stop the blur);
//   - normal: the game's normals where it has them (cos^128);
//   - luminance: the luminance difference relative to the (3x3-smoothed) standard
//     deviation, so noisy areas blur a lot and clean, converged ones keep detail.
// The variance is filtered along with the colour (squared weights), so every
// iteration blurs less where the previous ones already removed the noise.
// Ping-pong: 0 source -> A, 1 A -> B, 2 B -> A, 3 A -> B; the composite reads B.
//
// SPDX-License-Identifier: MIT

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;
layout(constant_id = 0) const int kIteration = 0;

// Must match ssgi::Constants in ssgi_state.hpp (std140, 160 bytes).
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
  vec4 svgf;        // x: on (0/1), y: luminance sigma, z: normal power, w: depth sigma
} pc;

layout(set = 0, binding = 6) uniform sampler2D ViewZ;          // view depth, 5 MIPs
layout(set = 0, binding = 26) uniform usampler2D GameNormals;  // captured at the SSR pass
layout(set = 0, binding = 37) uniform sampler2D SvgfSource;    // accumulated GI (rgb, visibility)
layout(set = 0, binding = 38) uniform sampler2D SvgfMoments;   // (mean, mean square, history length, variance)
layout(set = 0, binding = 39) uniform sampler2D SvgfColorA;
layout(set = 0, binding = 40) uniform sampler2D SvgfColorB;
layout(set = 0, binding = 41, rgba16f) uniform writeonly image2D SvgfColorOutA;
layout(set = 0, binding = 42, rgba16f) uniform writeonly image2D SvgfColorOutB;
layout(set = 0, binding = 43) uniform sampler2D SvgfVarianceA;
layout(set = 0, binding = 44) uniform sampler2D SvgfVarianceB;
layout(set = 0, binding = 45, r32f) uniform writeonly image2D SvgfVarianceOutA;
layout(set = 0, binding = 46, r32f) uniform writeonly image2D SvgfVarianceOutB;

float Luma(vec3 c) { return dot(max(c, vec3(0.0)), vec3(0.2126, 0.7152, 0.0722)); }

vec4 LoadColor(ivec2 p) {
  if (kIteration == 0) return texelFetch(SvgfSource, p, 0);
  if ((kIteration & 1) == 1) return texelFetch(SvgfColorA, p, 0);
  return texelFetch(SvgfColorB, p, 0);
}

float LoadVariance(ivec2 p) {
  if (kIteration == 0) return texelFetch(SvgfMoments, p, 0).w;
  if ((kIteration & 1) == 1) return texelFetch(SvgfVarianceA, p, 0).r;
  return texelFetch(SvgfVarianceB, p, 0).r;
}

void Store(ivec2 p, vec4 colour, float variance) {
  if ((kIteration & 1) == 0) {
    imageStore(SvgfColorOutA, p, colour);
    imageStore(SvgfVarianceOutA, p, vec4(variance));
  } else {
    imageStore(SvgfColorOutB, p, colour);
    imageStore(SvgfVarianceOutB, p, vec4(variance));
  }
}

// The game's normal as stored (its own view space; only dot products are taken).
bool LoadNormal(ivec2 p, out vec3 normal) {
  normal = vec3(0.0);
  if (pc.method.z < 0.5) return false;
  vec2 uv = (vec2(p) + 0.5) / pc.resolution.xy;
  ivec2 size = textureSize(GameNormals, 0);
  ivec2 texel = clamp(ivec2(uv * vec2(size)), ivec2(0), size - 1);
  uint word = texelFetch(GameNormals, texel, 0).r;
  if ((word & 0xC0000000u) == 0u) return false;
  vec3 v = vec3(vec2(float(word & 32767u), float((word >> 15u) & 32767u))
                    * (3.0518509447574615478515625e-05 * 3.55539989471435546875)
                    - 1.777699947357177734375,
                1.0);
  float k = 2.0 / dot(v, v);
  normal = vec3(v.x * k, v.y * k, k - 1.0);
  return !(any(isnan(normal)) || any(isinf(normal)));
}

void main() {
  ivec2 p = ivec2(gl_GlobalInvocationID.xy);
  ivec2 size = ivec2(pc.resolution.xy);
  if (any(greaterThanEqual(p, size))) return;
  int gi_lod = int(pc.resolution.z + 0.5);
  int step_size = 1 << kIteration;

  vec4 centre = LoadColor(p);
  float centre_variance = LoadVariance(p);
  float zc = texelFetch(ViewZ, p, gi_lod).r;
  bool sky = !(zc > 0.0) || zc >= pc.camera.z;
  if (sky || any(isnan(centre)) || any(isinf(centre))) {
    Store(p, (any(isnan(centre)) || any(isinf(centre))) ? vec4(0.0, 0.0, 0.0, 1.0) : centre,
          max(centre_variance, 0.0));
    return;
  }

  // Depth plane at the centre, from the flatter side of each axis.
  float zl = texelFetch(ViewZ, clamp(p + ivec2(-1, 0), ivec2(0), size - 1), gi_lod).r;
  float zr = texelFetch(ViewZ, clamp(p + ivec2(1, 0), ivec2(0), size - 1), gi_lod).r;
  float zt = texelFetch(ViewZ, clamp(p + ivec2(0, -1), ivec2(0), size - 1), gi_lod).r;
  float zb = texelFetch(ViewZ, clamp(p + ivec2(0, 1), ivec2(0), size - 1), gi_lod).r;
  float dzdx = abs(zr - zc) < abs(zc - zl) ? (zr - zc) : (zc - zl);
  float dzdy = abs(zb - zc) < abs(zc - zt) ? (zb - zc) : (zc - zt);

  // Standard deviation for the luminance weight, smoothed over 3x3 (SVGF): a single
  // noisy variance estimate would otherwise switch the filter on and off per pixel.
  float smoothed_variance = 0.0;
  float smoothed_weight = 0.0;
  for (int y = -1; y <= 1; ++y) {
    for (int x = -1; x <= 1; ++x) {
      ivec2 q = p + ivec2(x, y);
      if (any(lessThan(q, ivec2(0))) || any(greaterThanEqual(q, size))) continue;
      float k = (x == 0 ? 0.5 : 0.25) * (y == 0 ? 0.5 : 0.25);
      smoothed_variance += LoadVariance(q) * k;
      smoothed_weight += k;
    }
  }
  smoothed_variance = max(smoothed_variance / max(smoothed_weight, 1e-6), 0.0);
  float luma_sigma = max(pc.svgf.y, 0.1);
  float normal_power = max(pc.svgf.z, 1.0);
  float depth_sigma = max(pc.svgf.w, 0.1);
  float luma_scale = 1.0 / (luma_sigma * sqrt(smoothed_variance) + 1e-4);

  vec3 nc;
  bool has_normal = LoadNormal(p, nc);
  float lc = Luma(centre.rgb);

  const float kH[3] = float[](0.375, 0.25, 0.0625);  // B3 spline
  vec4 sum = vec4(0.0);
  float weight_sum = 0.0;
  float variance_sum = 0.0;
  for (int y = -2; y <= 2; ++y) {
    for (int x = -2; x <= 2; ++x) {
      ivec2 q = p + ivec2(x, y) * step_size;
      if (any(lessThan(q, ivec2(0))) || any(greaterThanEqual(q, size))) continue;
      float h = kH[abs(x)] * kH[abs(y)];
      float w = h;
      if (x != 0 || y != 0) {
        float zq = texelFetch(ViewZ, q, gi_lod).r;
        if (!(zq > 0.0) || zq >= pc.camera.z) continue;
        float ox = float(x * step_size);
        float oy = float(y * step_size);
        float expected = zc + dzdx * ox + dzdy * oy;
        float tolerance = depth_sigma * (abs(dzdx * ox) + abs(dzdy * oy)) + 0.01 * zc + 1e-4;
        float w_depth = exp(-abs(zq - expected) / tolerance);
        float w_normal = 1.0;
        vec3 nq;
        if (has_normal && LoadNormal(q, nq)) w_normal = pow(max(dot(nc, nq), 0.0), normal_power);
        vec4 tap = LoadColor(q);
        if (any(isnan(tap)) || any(isinf(tap))) continue;
        float w_luma = exp(-abs(Luma(tap.rgb) - lc) * luma_scale);
        w = h * w_depth * w_normal * w_luma;
        sum += tap * w;
        weight_sum += w;
        variance_sum += w * w * LoadVariance(q);
        continue;
      }
      sum += centre * w;
      weight_sum += w;
      variance_sum += w * w * centre_variance;
    }
  }
  // The centre tap always counts (weight 0.140625), so weight_sum > 0.
  vec4 result = sum / weight_sum;
  float variance = variance_sum / (weight_sum * weight_sum);
  Store(p, max(result, vec4(0.0)), max(variance, 0.0));
}
