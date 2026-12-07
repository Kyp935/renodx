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
  vec4 resolution;  // gi_width, gi_height, gi_lod (0 full, 1 half), unused
} pc;

const float kPi = 3.1415926535897932;
const float kHalfPi = 1.5707963267948966;

// Pass 1: native depth -> 5-level viewspace-depth MIP chain (port of
// XeGTAO_PrefilterDepths16x16), plus a 5-level box-filtered MIP chain of the
// HDR scene color. Distant GI samples read the coarser color levels, which
// spreads small, very bright emitters into an area samples hit reliably
// (energy-conserving prefiltering instead of rare, huge hits = sparkles).
// Each 8x8 group covers 16x16 pixels.

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(set = 0, binding = 0) uniform sampler2D NativeDepth;
layout(set = 0, binding = 1, r32f) uniform writeonly image2D OutDepth0;
layout(set = 0, binding = 2, r32f) uniform writeonly image2D OutDepth1;
layout(set = 0, binding = 3, r32f) uniform writeonly image2D OutDepth2;
layout(set = 0, binding = 4, r32f) uniform writeonly image2D OutDepth3;
layout(set = 0, binding = 5, r32f) uniform writeonly image2D OutDepth4;
layout(set = 0, binding = 7) uniform sampler2D SceneColor;
layout(set = 0, binding = 20, rgba16f) uniform writeonly image2D OutColor0;
layout(set = 0, binding = 21, rgba16f) uniform writeonly image2D OutColor1;
layout(set = 0, binding = 22, rgba16f) uniform writeonly image2D OutColor2;
layout(set = 0, binding = 23, rgba16f) uniform writeonly image2D OutColor3;
layout(set = 0, binding = 24, rgba16f) uniform writeonly image2D OutColor4;

shared float g_scratch_depths[8][8];
shared vec4 g_scratch_colors[8][8];  // rgb: color, a: log2 luma (geometric-mean chain)

// Alpha of every color level holds log2(luma). Box-averaging it down the chain
// gives a geometric mean per block, which a small HDR emitter barely moves; the
// composite's relative-reflectance term compares these instead of plain means
// (plain means beside a light tube jumped ~30x and cut the wall's bounce in
// 16 px blocks). The GI trace only reads rgb.
vec4 WithLogLuma(vec3 color) {
  const vec3 kLuma = vec3(0.2126, 0.7152, 0.0722);
  return vec4(color, log2(dot(color, kLuma) + 1.0e-4));
}

layout(set = 0, binding = 14) uniform sampler2D MotionVectors;  // RG16F, normalized UV
layout(set = 0, binding = 15) uniform sampler2D HistoryGI;      // last frame's accumulated GI

vec3 LoadColor(ivec2 pixel) {
  ivec2 size = ivec2(pc.viewport.xy);
  pixel = clamp(pixel, ivec2(0), size - 1);
  vec3 color = texelFetch(SceneColor, pixel, 0).rgb;
  if (any(isnan(color)) || any(isinf(color))) return vec3(0.0);
  color = max(color, vec3(0.0));

  // Second bounce: add last frame's bounce light (reprojected) to the color the
  // GI gathers from, so bounced light bounces again over the next frames. It
  // uses the same 0.5-albedo tint as the composite, and the gain is < 1, so
  // the feedback converges instead of building up.
  float gain = pc.resolution.w;
  if (gain > 0.0 && pc.temporal.x > 0.5) {
    vec2 uv = (vec2(pixel) + 0.5) * pc.viewport.zw;
    vec2 previous_uv = uv - texelFetch(MotionVectors, pixel, 0).xy;
    if (all(greaterThanEqual(previous_uv, vec2(0.0)))
        && all(lessThanEqual(previous_uv, vec2(1.0)))) {
      vec3 bounce = textureLod(HistoryGI, previous_uv, 0.0).rgb;
      if (!(any(isnan(bounce)) || any(isinf(bounce)))) {
        float peak = max(color.r, max(color.g, color.b));
        vec3 albedo = peak > 1e-6 ? 0.5 * (color / peak) : vec3(0.5);
        vec3 added = max(bounce, vec3(0.0)) * albedo * gain;
        // Stability limit: re-bounced light may at most match the surface's
        // own brightness. Without it, dark walls beside a neon sign kept
        // feeding their own bounce back in each frame (at high Second Bounce
        // settings), building a bright band a short way out from the sign
        // with a darker gap in between. Lit surfaces still pass light on.
        const vec3 kLuma = vec3(0.2126, 0.7152, 0.0722);
        float own_luma = dot(color, kLuma);
        float added_luma = dot(added, kLuma);
        if (added_luma > own_luma) added *= added_luma > 0.0 ? own_luma / added_luma : 0.0;
        color += added;
      }
    }
  }
  return color;
}

// Detroit uses reverse-Z: depth = near / view_z - c, so
// view_z = depth_mul / (depth_add - depth) with depth_mul = -near, depth_add = -c.
float ToViewZ(float device_depth) {
  float view_z = pc.camera.x / (pc.camera.y - device_depth);
  return clamp(view_z, 0.0, 3.0e38);
}

float LoadViewZ(ivec2 pixel) {
  ivec2 size = ivec2(pc.viewport.xy);
  pixel = clamp(pixel, ivec2(0), size - 1);
  return ToViewZ(texelFetch(NativeDepth, pixel, 0).r);
}

// XeGTAO_DepthMIPFilter
float DepthMipFilter(float depth0, float depth1, float depth2, float depth3) {
  float max_depth = max(max(depth0, depth1), max(depth2, depth3));
  const float depth_range_scale_factor = 0.75;
  float effect_radius = depth_range_scale_factor * pc.gi.x * 1.457;
  float falloff_range = 0.615 * effect_radius;
  float falloff_from = effect_radius * (1.0 - 0.615);
  float falloff_mul = -1.0 / falloff_range;
  float falloff_add = falloff_from / falloff_range + 1.0;
  float weight0 = clamp((max_depth - depth0) * falloff_mul + falloff_add, 0.0, 1.0);
  float weight1 = clamp((max_depth - depth1) * falloff_mul + falloff_add, 0.0, 1.0);
  float weight2 = clamp((max_depth - depth2) * falloff_mul + falloff_add, 0.0, 1.0);
  float weight3 = clamp((max_depth - depth3) * falloff_mul + falloff_add, 0.0, 1.0);
  float weight_sum = max(weight0 + weight1 + weight2 + weight3, 1e-6);
  return (weight0 * depth0 + weight1 * depth1 + weight2 * depth2 + weight3 * depth3)
         / weight_sum;
}

void main() {
  uvec2 group_thread = gl_LocalInvocationID.xy;
  ivec2 base_coord = ivec2(gl_GlobalInvocationID.xy);
  ivec2 pix_coord = base_coord * 2;
  ivec2 size0 = ivec2(pc.viewport.xy);

  float depth0 = LoadViewZ(pix_coord + ivec2(0, 0));
  float depth1 = LoadViewZ(pix_coord + ivec2(1, 0));
  float depth2 = LoadViewZ(pix_coord + ivec2(0, 1));
  float depth3 = LoadViewZ(pix_coord + ivec2(1, 1));

  if (pix_coord.x + 0 < size0.x && pix_coord.y + 0 < size0.y)
    imageStore(OutDepth0, pix_coord + ivec2(0, 0), vec4(depth0));
  if (pix_coord.x + 1 < size0.x && pix_coord.y + 0 < size0.y)
    imageStore(OutDepth0, pix_coord + ivec2(1, 0), vec4(depth1));
  if (pix_coord.x + 0 < size0.x && pix_coord.y + 1 < size0.y)
    imageStore(OutDepth0, pix_coord + ivec2(0, 1), vec4(depth2));
  if (pix_coord.x + 1 < size0.x && pix_coord.y + 1 < size0.y)
    imageStore(OutDepth0, pix_coord + ivec2(1, 1), vec4(depth3));

  vec4 color0 = WithLogLuma(LoadColor(pix_coord + ivec2(0, 0)));
  vec4 color1 = WithLogLuma(LoadColor(pix_coord + ivec2(1, 0)));
  vec4 color2 = WithLogLuma(LoadColor(pix_coord + ivec2(0, 1)));
  vec4 color3 = WithLogLuma(LoadColor(pix_coord + ivec2(1, 1)));
  if (pix_coord.x + 0 < size0.x && pix_coord.y + 0 < size0.y)
    imageStore(OutColor0, pix_coord + ivec2(0, 0), color0);
  if (pix_coord.x + 1 < size0.x && pix_coord.y + 0 < size0.y)
    imageStore(OutColor0, pix_coord + ivec2(1, 0), color1);
  if (pix_coord.x + 0 < size0.x && pix_coord.y + 1 < size0.y)
    imageStore(OutColor0, pix_coord + ivec2(0, 1), color2);
  if (pix_coord.x + 1 < size0.x && pix_coord.y + 1 < size0.y)
    imageStore(OutColor0, pix_coord + ivec2(1, 1), color3);

  float dm1 = DepthMipFilter(depth0, depth1, depth2, depth3);
  vec4 cm1 = (color0 + color1 + color2 + color3) * 0.25;
  if (all(lessThan(base_coord, imageSize(OutDepth1)))) {
    imageStore(OutDepth1, base_coord, vec4(dm1));
    imageStore(OutColor1, base_coord, cm1);
  }
  g_scratch_depths[group_thread.x][group_thread.y] = dm1;
  g_scratch_colors[group_thread.x][group_thread.y] = cm1;
  barrier();

  if (all(equal(group_thread % 2u, uvec2(0u)))) {
    float in_tl = g_scratch_depths[group_thread.x + 0u][group_thread.y + 0u];
    float in_tr = g_scratch_depths[group_thread.x + 1u][group_thread.y + 0u];
    float in_bl = g_scratch_depths[group_thread.x + 0u][group_thread.y + 1u];
    float in_br = g_scratch_depths[group_thread.x + 1u][group_thread.y + 1u];
    float dm2 = DepthMipFilter(in_tl, in_tr, in_bl, in_br);
    vec4 cm2 = (g_scratch_colors[group_thread.x + 0u][group_thread.y + 0u]
                 + g_scratch_colors[group_thread.x + 1u][group_thread.y + 0u]
                 + g_scratch_colors[group_thread.x + 0u][group_thread.y + 1u]
                 + g_scratch_colors[group_thread.x + 1u][group_thread.y + 1u]) * 0.25;
    ivec2 coord2 = base_coord / 2;
    if (all(lessThan(coord2, imageSize(OutDepth2)))) {
      imageStore(OutDepth2, coord2, vec4(dm2));
      imageStore(OutColor2, coord2, cm2);
    }
    g_scratch_depths[group_thread.x][group_thread.y] = dm2;
    g_scratch_colors[group_thread.x][group_thread.y] = cm2;
  }
  barrier();

  if (all(equal(group_thread % 4u, uvec2(0u)))) {
    float in_tl = g_scratch_depths[group_thread.x + 0u][group_thread.y + 0u];
    float in_tr = g_scratch_depths[group_thread.x + 2u][group_thread.y + 0u];
    float in_bl = g_scratch_depths[group_thread.x + 0u][group_thread.y + 2u];
    float in_br = g_scratch_depths[group_thread.x + 2u][group_thread.y + 2u];
    float dm3 = DepthMipFilter(in_tl, in_tr, in_bl, in_br);
    vec4 cm3 = (g_scratch_colors[group_thread.x + 0u][group_thread.y + 0u]
                 + g_scratch_colors[group_thread.x + 2u][group_thread.y + 0u]
                 + g_scratch_colors[group_thread.x + 0u][group_thread.y + 2u]
                 + g_scratch_colors[group_thread.x + 2u][group_thread.y + 2u]) * 0.25;
    ivec2 coord3 = base_coord / 4;
    if (all(lessThan(coord3, imageSize(OutDepth3)))) {
      imageStore(OutDepth3, coord3, vec4(dm3));
      imageStore(OutColor3, coord3, cm3);
    }
    g_scratch_depths[group_thread.x][group_thread.y] = dm3;
    g_scratch_colors[group_thread.x][group_thread.y] = cm3;
  }
  barrier();

  if (all(equal(group_thread % 8u, uvec2(0u)))) {
    float in_tl = g_scratch_depths[group_thread.x + 0u][group_thread.y + 0u];
    float in_tr = g_scratch_depths[group_thread.x + 4u][group_thread.y + 0u];
    float in_bl = g_scratch_depths[group_thread.x + 0u][group_thread.y + 4u];
    float in_br = g_scratch_depths[group_thread.x + 4u][group_thread.y + 4u];
    float dm4 = DepthMipFilter(in_tl, in_tr, in_bl, in_br);
    vec4 cm4 = (g_scratch_colors[group_thread.x + 0u][group_thread.y + 0u]
                 + g_scratch_colors[group_thread.x + 4u][group_thread.y + 0u]
                 + g_scratch_colors[group_thread.x + 0u][group_thread.y + 4u]
                 + g_scratch_colors[group_thread.x + 4u][group_thread.y + 4u]) * 0.25;
    ivec2 coord4 = base_coord / 8;
    if (all(lessThan(coord4, imageSize(OutDepth4)))) {
      imageStore(OutDepth4, coord4, vec4(dm4));
      imageStore(OutColor4, coord4, cm4);
    }
  }
}
