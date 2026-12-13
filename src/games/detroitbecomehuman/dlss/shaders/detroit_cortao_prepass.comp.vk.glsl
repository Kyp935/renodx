#version 450
#extension GL_GOOGLE_include_directive : require

// Detroit CORTAO - part of the RenoDX Detroit: Become Human add-on.
//
// Portions of this file are copied from the CORTAO reference implementation
// (https://github.com/theagentd/CORTAO, v1.0.3), Copyright (c) 2026 Daniel
// Isheden, released under the MIT License. See LICENSE-CORTAO.md.
//
// SPDX-License-Identifier: MIT

#extension GL_EXT_control_flow_attributes : enable

// Pass 2a (CORTAO method): CORTAO_Prepass at the game's AO resolution. Reads the
// ViewZ MIP chain written by the depth prefilter, rebuilds normals from it, and
// writes CORTAO's packed linear-depth + normal chain (R32_UINT, 6 mips).

#define CORTAO_GLSL 1
#define CORTAO_PERSPECTIVE_PROJECTION 1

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

// Must match xegtao::CortaoConstants in xegtao_state.hpp (std140, 80 bytes).
layout(set = 1, binding = 19, std140) uniform CortaoConstants {
  uvec4 ids;          // packed resolution (w | h << 16), random seed, mip count, unused
  vec4 radii;         // normal bias, world radius, max apparent circle radius coefficient, mip bias
  vec4 unproject;     // CORTAO unprojectParams (view space, camera looks down -Z)
  vec4 project;       // CORTAO projectionParams
  vec4 tuning;        // inverse max slope compensation, backface threshold, backface boost, final power
} cc;

layout(set = 1, binding = 5) uniform sampler2D ViewZ;  // linear view Z (+Z forward), point sampler

// Our view space is x right, y up, +Z forward. CORTAO's is the same with Z negated
// (the camera looks down -Z), so only Z flips when handing data to CORTAO.
vec3 ViewspacePosition(vec2 screen_pos, float view_z) {
  return vec3((pc.ndc_to_view.xy * screen_pos + pc.ndc_to_view.zw) * view_z, view_z);
}

float SampleViewZ(vec2 uv, float mip) { return textureLod(ViewZ, uv, mip).r; }

// XeGTAO_CalculateEdges
vec4 CalculateEdges(float center_z, float left_z, float right_z, float top_z, float bottom_z) {
  vec4 edges_lrtb = vec4(left_z, right_z, top_z, bottom_z) - center_z;
  float slope_lr = (edges_lrtb.y - edges_lrtb.x) * 0.5;
  float slope_tb = (edges_lrtb.w - edges_lrtb.z) * 0.5;
  vec4 edges_slope_adjusted = edges_lrtb + vec4(slope_lr, -slope_lr, slope_tb, -slope_tb);
  edges_lrtb = min(abs(edges_lrtb), abs(edges_slope_adjusted));
  return clamp(1.25 - edges_lrtb / (center_z * 0.011), 0.0, 1.0);
}

// XeGTAO_PackEdges
float PackEdges(vec4 edges_lrtb) {
  edges_lrtb = round(clamp(edges_lrtb, 0.0, 1.0) * 2.9);
  return dot(edges_lrtb, vec4(64.0 / 255.0, 16.0 / 255.0, 4.0 / 255.0, 1.0 / 255.0));
}

// XeGTAO_CalculateNormal
vec3 CalculateNormal(vec4 edges_lrtb, vec3 center, vec3 left, vec3 right, vec3 top, vec3 bottom) {
  vec4 accepted = clamp(vec4(edges_lrtb.x * edges_lrtb.z, edges_lrtb.z * edges_lrtb.y,
                             edges_lrtb.y * edges_lrtb.w, edges_lrtb.w * edges_lrtb.x) + 0.01,
                        0.0, 1.0);
  left = normalize(left - center);
  right = normalize(right - center);
  top = normalize(top - center);
  bottom = normalize(bottom - center);
  vec3 normal = accepted.x * cross(left, top) + accepted.y * cross(top, right)
                + accepted.z * cross(right, bottom) + accepted.w * cross(bottom, left);
  return normalize(normal);
}

// Depth-rebuilt, camera-facing normal in CORTAO view space (Z negated), plus the
// packed edges the denoise pass reads. center_z must be a valid (non-sky) depth.
vec3 RebuildNormalCortao(vec2 uv, float center_z, float base_mip, out float packed_edges) {
  vec2 pixel_size = pc.ao_viewport.zw;
  float left_z = SampleViewZ(uv - vec2(pixel_size.x, 0.0), base_mip);
  float right_z = SampleViewZ(uv + vec2(pixel_size.x, 0.0), base_mip);
  float top_z = SampleViewZ(uv - vec2(0.0, pixel_size.y), base_mip);
  float bottom_z = SampleViewZ(uv + vec2(0.0, pixel_size.y), base_mip);
  vec4 edges_lrtb = CalculateEdges(center_z, left_z, right_z, top_z, bottom_z);
  packed_edges = PackEdges(edges_lrtb);
  vec3 center = ViewspacePosition(uv, center_z);
  vec3 normal = CalculateNormal(
      edges_lrtb, center,
      ViewspacePosition(uv - vec2(pixel_size.x, 0.0), left_z),
      ViewspacePosition(uv + vec2(pixel_size.x, 0.0), right_z),
      ViewspacePosition(uv - vec2(0.0, pixel_size.y), top_z),
      ViewspacePosition(uv + vec2(0.0, pixel_size.y), bottom_z));
  vec3 view_vec = normalize(-center);
  // The rebuilt normal's handedness follows the projection's; make it face the camera.
  if (dot(normal, view_vec) < 0.0) normal = -normal;
  if (any(isnan(normal)) || any(isinf(normal))) normal = view_vec;
  return vec3(normal.xy, -normal.z);
}

layout(set = 1, binding = 11, r32ui) uniform restrict writeonly uimage2D OutPacked0;
layout(set = 1, binding = 12, r32ui) uniform restrict writeonly uimage2D OutPacked1;
layout(set = 1, binding = 13, r32ui) uniform restrict writeonly uimage2D OutPacked2;
layout(set = 1, binding = 14, r32ui) uniform restrict writeonly uimage2D OutPacked3;
layout(set = 1, binding = 15, r32ui) uniform restrict writeonly uimage2D OutPacked4;
layout(set = 1, binding = 16, r32ui) uniform restrict writeonly uimage2D OutPacked5;
#include "detroit_cortao_core.glsli"
#include "detroit_cortao_prepass_body.glsli"
// ---- Callbacks ---------------------------------------------------------------

// The prepass turns "depth" into linear depth as 1 / (depth * scale + offset).
// Our ViewZ is already linear, so hand it 1 / viewZ with scale 1 and offset 0.
// 0 marks sky / beyond the far range, which CORTAO treats as no geometry.
cortao_float cortao_loadDepth(cortao_int2 pixelCoords) {
  vec2 uv = (vec2(pixelCoords) + 0.5) * pc.ao_viewport.zw;
  float view_z = SampleViewZ(uv, pc.quality.z);
  return (view_z > 0.0 && view_z < pc.projection.w) ? 1.0 / view_z : 0.0;
}

cortao_float3 cortao_loadNormal(cortao_int2 pixelCoords) {
  vec2 uv = (vec2(pixelCoords) + 0.5) * pc.ao_viewport.zw;
  float view_z = SampleViewZ(uv, pc.quality.z);
  float unused_edges;
  return RebuildNormalCortao(uv, view_z, pc.quality.z, unused_edges);
}

void cortao_writePackedData(cortao_int2 pixelCoords, cortao_int mipLevel, cortao_uint data) {
  uvec4 value = uvec4(data, 0u, 0u, 0u);
  switch (mipLevel) {
    case 0: imageStore(OutPacked0, pixelCoords, value); break;
    case 1: imageStore(OutPacked1, pixelCoords, value); break;
    case 2: imageStore(OutPacked2, pixelCoords, value); break;
    case 3: imageStore(OutPacked3, pixelCoords, value); break;
    case 4: imageStore(OutPacked4, pixelCoords, value); break;
    case 5: imageStore(OutPacked5, pixelCoords, value); break;
    default: break;
  }
}

void main() {
  CORTAOPrepassParameters params;
  params.packedResolution = cc.ids.x;
  params.depthScale = 1.0;
  params.depthOffset = 0.0;
  params.randomSeed = cc.ids.y;
  params.mipCount = cc.ids.z;
  params._padding0 = 0u;
  params._padding1 = 0u;
  params._padding2 = 0u;
  cortao_prepass(gl_GlobalInvocationID.xy, params);
}
