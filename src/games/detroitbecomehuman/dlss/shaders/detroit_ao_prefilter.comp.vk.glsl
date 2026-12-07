#version 450

// Detroit XeGTAO - part of the RenoDX Detroit: Become Human add-on.
//
// Portions of this file are derived from XeGTAO
// (https://github.com/GameTechDev/XeGTAO), Copyright (C) 2016-2021 Intel
// Corporation, released under the MIT License. See LICENSE-XeGTAO.md.
//
// SPDX-License-Identifier: MIT

// Pass 1 of the XeGTAO replacement for Detroit's HBAO. Recorded right after
// the game's HBAO dispatch (0x2D2071B2), whose descriptor set 0 is still bound:
// binding 0 there is the game's full-resolution reverse-Z depth (sDepthBuffer).
// Writes a 5-level viewspace-depth MIP chain (port of
// XeGTAO_PrefilterDepths16x16). Each 8x8 group covers 16x16 depth pixels.

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

// Must match xegtao::Constants in xegtao_state.hpp (std140, 96 bytes).
layout(set = 1, binding = 10, std140) uniform AoConstants {
  vec4 ao_viewport;   // AO width, height, 1/width, 1/height (= the game's AO output)
  vec4 depth_size;    // depth width, height, 1/width, 1/height
  vec4 projection;    // HBAO _vfProjSetup.x, _vfProjSetup.y, _vfProjCoef.z, sky view Z
  vec4 ndc_to_view;   // mul.x, mul.y, add.x, add.y (x right, y up)
  vec4 gtao;          // effect radius (m), falloff range (0..1), final power, denoise blur beta
  vec4 quality;       // slice count, steps per slice, depth mip offset (log2 depth/AO), frame index
} pc;

layout(set = 0, binding = 0) uniform sampler2D NativeDepth;  // the game's sDepthBuffer
layout(set = 1, binding = 0, r32f) uniform writeonly image2D OutDepth0;
layout(set = 1, binding = 1, r32f) uniform writeonly image2D OutDepth1;
layout(set = 1, binding = 2, r32f) uniform writeonly image2D OutDepth2;
layout(set = 1, binding = 3, r32f) uniform writeonly image2D OutDepth3;
layout(set = 1, binding = 4, r32f) uniform writeonly image2D OutDepth4;

shared float g_scratch_depths[8][8];

// HBAO: view_z = _vfProjSetup.y / (depth + _vfProjSetup.x) * _vfProjCoef.z.
// The sign of that product depends on the game's conventions; distance from
// the camera is what XeGTAO needs, so the magnitude is used.
float ToViewZ(float device_depth) {
  float view_z = abs(pc.projection.y / (device_depth + pc.projection.x) * pc.projection.z);
  if (isnan(view_z) || isinf(view_z)) return 3.0e38;
  return clamp(view_z, 0.0, 3.0e38);
}

float LoadViewZ(ivec2 pixel) {
  ivec2 size = ivec2(pc.depth_size.xy);
  pixel = clamp(pixel, ivec2(0), size - 1);
  return ToViewZ(texelFetch(NativeDepth, pixel, 0).r);
}

// XeGTAO_DepthMIPFilter
float DepthMipFilter(float depth0, float depth1, float depth2, float depth3) {
  float max_depth = max(max(depth0, depth1), max(depth2, depth3));
  const float depth_range_scale_factor = 0.75;
  float effect_radius = depth_range_scale_factor * pc.gtao.x;
  float falloff_range = pc.gtao.y * effect_radius;
  float falloff_from = effect_radius * (1.0 - pc.gtao.y);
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
  ivec2 size0 = ivec2(pc.depth_size.xy);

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

  float dm1 = DepthMipFilter(depth0, depth1, depth2, depth3);
  if (all(lessThan(base_coord, imageSize(OutDepth1)))) imageStore(OutDepth1, base_coord, vec4(dm1));
  g_scratch_depths[group_thread.x][group_thread.y] = dm1;
  barrier();

  if (all(equal(group_thread % 2u, uvec2(0u)))) {
    float dm2 = DepthMipFilter(g_scratch_depths[group_thread.x + 0u][group_thread.y + 0u],
                               g_scratch_depths[group_thread.x + 1u][group_thread.y + 0u],
                               g_scratch_depths[group_thread.x + 0u][group_thread.y + 1u],
                               g_scratch_depths[group_thread.x + 1u][group_thread.y + 1u]);
    ivec2 coord2 = base_coord / 2;
    if (all(lessThan(coord2, imageSize(OutDepth2)))) imageStore(OutDepth2, coord2, vec4(dm2));
    g_scratch_depths[group_thread.x][group_thread.y] = dm2;
  }
  barrier();

  if (all(equal(group_thread % 4u, uvec2(0u)))) {
    float dm3 = DepthMipFilter(g_scratch_depths[group_thread.x + 0u][group_thread.y + 0u],
                               g_scratch_depths[group_thread.x + 2u][group_thread.y + 0u],
                               g_scratch_depths[group_thread.x + 0u][group_thread.y + 2u],
                               g_scratch_depths[group_thread.x + 2u][group_thread.y + 2u]);
    ivec2 coord3 = base_coord / 4;
    if (all(lessThan(coord3, imageSize(OutDepth3)))) imageStore(OutDepth3, coord3, vec4(dm3));
    g_scratch_depths[group_thread.x][group_thread.y] = dm3;
  }
  barrier();

  if (all(equal(group_thread % 8u, uvec2(0u)))) {
    float dm4 = DepthMipFilter(g_scratch_depths[group_thread.x + 0u][group_thread.y + 0u],
                               g_scratch_depths[group_thread.x + 4u][group_thread.y + 0u],
                               g_scratch_depths[group_thread.x + 0u][group_thread.y + 4u],
                               g_scratch_depths[group_thread.x + 4u][group_thread.y + 4u]);
    ivec2 coord4 = base_coord / 8;
    if (all(lessThan(coord4, imageSize(OutDepth4)))) imageStore(OutDepth4, coord4, vec4(dm4));
  }
}
