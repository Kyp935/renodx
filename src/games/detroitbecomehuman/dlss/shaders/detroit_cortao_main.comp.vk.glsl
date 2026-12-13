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

// Pass 2b (CORTAO method): CORTAO_MainPass at the game's AO resolution, in place of
// the XeGTAO main pass. Reads CORTAO's packed chain (from detroit_cortao_prepass)
// and the 16-ray occluder lookup table, and writes the same two images the XeGTAO
// main pass does: visibility (1 = open) and packed edges, so detroit_ao_denoise
// and the hand-off to the game's lighting are shared by both AO methods.

#define CORTAO_GLSL 1
#define CORTAO_PERSPECTIVE_PROJECTION 1
#define CORTAO_16_BIT 0
#define CORTAO_SAMPLE_COUNT 16  // placeholder for the header's checks; see kSampleCount
#define CORTAO_RAY_COUNT 16
#define CORTAO_OCCLUDER_LOOKUP_TABLE 1

// Samples per pixel, set per quality level when the pipeline is created.
layout(constant_id = 0) const uint kSampleCount = 16u;

layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;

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

layout(set = 1, binding = 6, r16f) uniform writeonly image2D OutAO;
layout(set = 1, binding = 7, r32f) uniform writeonly image2D OutEdges;

// CORTAO's packed chain; border sampler so samples off screen read 0 (= no geometry).
layout(set = 1, binding = 17) uniform usampler2D PackedData;

// 24 x 24 x 16 x 16-ray occluder table (CORTAO tables/occluder/24x24x16x16_R16_UINT),
// x fastest, then y, then radius slice; two 16-bit entries per word.
layout(set = 1, binding = 18, std430) readonly buffer OccluderTable {
  uint words[];
} lut;
#include "detroit_cortao_core.glsli"
#include "detroit_cortao_main_body.glsli"
#include "detroit_cortao_main_tail.glsli"
// ---- Callbacks ---------------------------------------------------------------

cortao_float3 g_pixel_normal;  // set per pixel in main() before cortao_mainPass runs

cortao_half3 cortao_loadNormal(cortao_int2 pixelCoords) { return g_pixel_normal; }

cortao_uint cortao_samplePackedData(cortao_float2 texCoords, cortao_float mipmap) {
  return textureLod(PackedData, texCoords, mipmap).r;
}

cortao_uint cortao_sampleOccluderLookupTable(cortao_float3 texCoords) {
  // Nearest sampling with clamp-to-edge: texel = floor(coordinate * size).
  ivec3 texel = clamp(ivec3(floor(texCoords * vec3(24.0, 24.0, 16.0))),
                      ivec3(0), ivec3(23, 23, 15));
  uint index = uint(texel.z * 576 + texel.y * 24 + texel.x);
  uint word = lut.words[index >> 1u];
  return (word >> ((index & 1u) * 16u)) & 0xFFFFu;
}

void cortao_writeResult(cortao_int2 pixelCoords, cortao_half occlusion, cortao_half3 bentNormal,
                        cortao_half3x3 tangentSpaceTransform, cortao_uint rayBits) {
  // "occlusion" is the open fraction of rays (1 = unoccluded). CORTAO is physically
  // based, so a power of 1 is correct; the Strength setting raises it for a stronger look.
  float visibility = pow(clamp(float(occlusion), 0.0, 1.0), max(cc.tuning.w, 0.0));
  visibility = max(visibility, 0.03);  // disallow total occlusion (as XeGTAO)
  if (isnan(visibility)) visibility = 1.0;
  imageStore(OutAO, pixelCoords, vec4(visibility));
}

// Reorders the threads inside the workgroup to be more cache coherent (CORTAO reference).
uvec2 deinterleave(uint index) {
  uvec2 p = uvec2(index, index) >> uvec2(0, 1);
  p &= 0x5555u;
  p = (p ^ (p >> 1u)) & 0x3333u;
  p = (p ^ (p >> 2u)) & 0x0f0fu;
  p = (p ^ (p >> 4u)) & 0x00ffu;
  return p;
}

void main() {
  uvec2 pixel = gl_WorkGroupID.xy * gl_WorkGroupSize.xy + deinterleave(gl_LocalInvocationIndex);
  if (any(greaterThanEqual(pixel, uvec2(pc.ao_viewport.xy)))) return;

  vec2 uv = (vec2(pixel) + 0.5) * pc.ao_viewport.zw;
  float center_z = SampleViewZ(uv, pc.quality.z);

  // Sky and anything beyond the far range: unoccluded (matches the prepass).
  if (!(center_z > 0.0) || center_z >= pc.projection.w) {
    float left_z = SampleViewZ(uv - vec2(pc.ao_viewport.z, 0.0), pc.quality.z);
    float right_z = SampleViewZ(uv + vec2(pc.ao_viewport.z, 0.0), pc.quality.z);
    float top_z = SampleViewZ(uv - vec2(0.0, pc.ao_viewport.w), pc.quality.z);
    float bottom_z = SampleViewZ(uv + vec2(0.0, pc.ao_viewport.w), pc.quality.z);
    imageStore(OutEdges, ivec2(pixel),
               vec4(PackEdges(CalculateEdges(center_z, left_z, right_z, top_z, bottom_z))));
    imageStore(OutAO, ivec2(pixel), vec4(1.0));
    return;
  }

  float packed_edges;
  g_pixel_normal = RebuildNormalCortao(uv, center_z, pc.quality.z, packed_edges);
  imageStore(OutEdges, ivec2(pixel), vec4(packed_edges));

  CORTAOMainPassParameters params;
  params.packedResolution = cc.ids.x;
  params.randomSeed = cc.ids.y;
  params.normalBias = cc.radii.x;
  params.radius = cc.radii.y;
  params.unprojectParams = cc.unproject;
  params.projectionParams = cc.project;
  params.maxApparentCircleRadiusCoefficient = cc.radii.z;
  params.mipBias = cc.radii.w;
  params.inverseMaxSlopeCompensation = cc.tuning.x;
  params.backfaceThreshold = cc.tuning.y;
  params.backfaceBoost = cc.tuning.z;
  params._padding0 = 0u;
  params._padding1 = 0u;
  params._padding2 = 0u;
  cortao_mainPass(pixel, params);
}
