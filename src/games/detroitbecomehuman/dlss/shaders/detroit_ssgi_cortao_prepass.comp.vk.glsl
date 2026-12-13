#version 450
#extension GL_GOOGLE_include_directive : require

// Detroit SSGI (GI Method 2, CORTAO) - part of the RenoDX Detroit: Become Human add-on.
//
// Portions of this file are copied from the CORTAO reference implementation
// (https://github.com/theagentd/CORTAO, v1.0.3), Copyright (c) 2026 Daniel
// Isheden, released under the MIT License. See LICENSE-CORTAO.md. The XeGTAO
// helpers are derived from XeGTAO (Intel, MIT; see LICENSE-XeGTAO.md).
//
// SPDX-License-Identifier: MIT

#extension GL_EXT_control_flow_attributes : enable

// Pass 1b (GI Method 2): CORTAO_Prepass at the GI resolution. Reads the view-depth
// MIP chain written by the prefilter, takes normals from the game (where it has
// them) or rebuilds them from depth, and writes CORTAO's packed linear-depth +
// normal chain (R32_UINT, 6 mips) that detroit_ssgi_cortao_main samples.

#define CORTAO_GLSL 1
#define CORTAO_PERSPECTIVE_PROJECTION 1
#define CORTAO_16_BIT 0

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

// Per-frame constants (128 bytes, std140), shared with the other SSGI passes.
// Must match ssgi::Constants in ssgi_state.hpp.
layout(set = 0, binding = 13, std140) uniform SsgiConstants {
  vec4 viewport;    // width, height, 1/width, 1/height
  vec4 ndc_to_view; // mul.x, mul.y, add.x, add.y
  vec4 camera;      // depth_mul, depth_add, sky_view_z, noise_index
  vec4 gi;          // radius, thickness, slice_count, steps_per_slice
  vec4 composite;   // intensity, ao_strength, debug_view, depth_mip_offset
  vec4 temporal;    // history_valid, current_weight, depth_tolerance, color_mip_offset
  vec4 resolution;  // gi_width, gi_height, gi_lod (0 full, 1 half), second_bounce_gain
  vec4 method;      // gi_method (0 bitmask, 1 GT-VBGI), profile, game_normals (0/1), unused
} pc;

layout(set = 0, binding = 6) uniform sampler2D ViewZ;        // 5 MIPs, point sampler
layout(set = 0, binding = 26) uniform usampler2D GameNormals;  // captured at the SSR pass

layout(set = 0, binding = 27, r32ui) uniform restrict writeonly uimage2D OutPacked0;
layout(set = 0, binding = 28, r32ui) uniform restrict writeonly uimage2D OutPacked1;
layout(set = 0, binding = 29, r32ui) uniform restrict writeonly uimage2D OutPacked2;
layout(set = 0, binding = 30, r32ui) uniform restrict writeonly uimage2D OutPacked3;
layout(set = 0, binding = 31, r32ui) uniform restrict writeonly uimage2D OutPacked4;
layout(set = 0, binding = 32, r32ui) uniform restrict writeonly uimage2D OutPacked5;

// Game normal (30-bit stereographic + 2 flag bits) in this pass's view space
// (x right, y up, z into the screen; the game's camera looks down -z).
// False where game normals are off or the game wrote none. Unflagged words too (Dec 2 2026, from the RT build: every
// G-buffer pixel holds the game's normal, the flags only mark its SSR surfaces), where they roughly agree with the
// depth-built normal (dot > 0.3, the contact shadows' rule).
bool LoadGameNormal(vec2 uv, vec3 depth_normal, out vec3 normal) {
  normal = vec3(0.0);
  if (pc.method.z < 0.5) return false;
  ivec2 size = textureSize(GameNormals, 0);
  ivec2 texel = clamp(ivec2(uv * vec2(size)), ivec2(0), size - 1);
  uint word = texelFetch(GameNormals, texel, 0).r;
  if (word == 0u) return false;
  vec3 v = vec3(vec2(float(word & 32767u), float((word >> 15u) & 32767u))
                    * (3.0518509447574615478515625e-05 * 3.55539989471435546875)
                    - 1.777699947357177734375,
                1.0);
  float k = 2.0 / dot(v, v);
  // Game view space -> ours: y and z flipped, confirmed with the Normal Check
  // debug view (only that conversion matched the depth-rebuilt floor).
  normal = vec3(v.x * k, -v.y * k, -(k - 1.0));
  if (any(isnan(normal)) || any(isinf(normal))) return false;
  return (word & 0xC0000000u) != 0u || dot(normal, depth_normal) > 0.3;
}

vec3 ViewspacePosition(vec2 screen_pos, float view_z) {
  return vec3((pc.ndc_to_view.xy * screen_pos + pc.ndc_to_view.zw) * view_z, view_z);
}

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

// CORTAO's view space is ours with Z negated (the camera looks down -Z), so only
// Z flips when normals and positions are handed to CORTAO.

// The surface normal of a GI pixel in CORTAO view space: the game's own normal
// where it has one (mirrored to face the camera for this pixel's integral, as
// in detroit_ssgi_main), otherwise rebuilt from depth. `edges` is the XeGTAO
// edge estimate the denoise pass reads. view_z must be this pixel's view depth.
vec3 PixelNormalCortao(ivec2 pixel, float view_z, out vec4 edges) {
  ivec2 size = ivec2(pc.resolution.xy);
  int gi_lod = int(pc.resolution.z + 0.5);
  vec2 pixel_size = 1.0 / pc.resolution.xy;
  vec2 uv = (vec2(pixel) + 0.5) * pixel_size;
  float left_z = texelFetch(ViewZ, clamp(pixel + ivec2(-1, 0), ivec2(0), size - 1), gi_lod).r;
  float right_z = texelFetch(ViewZ, clamp(pixel + ivec2(1, 0), ivec2(0), size - 1), gi_lod).r;
  float top_z = texelFetch(ViewZ, clamp(pixel + ivec2(0, -1), ivec2(0), size - 1), gi_lod).r;
  float bottom_z = texelFetch(ViewZ, clamp(pixel + ivec2(0, 1), ivec2(0), size - 1), gi_lod).r;
  edges = CalculateEdges(view_z, left_z, right_z, top_z, bottom_z);
  vec3 surface_position = ViewspacePosition(uv, view_z);
  vec3 normal = CalculateNormal(
      edges, surface_position,
      ViewspacePosition(uv + vec2(-1.0, 0.0) * pixel_size, left_z),
      ViewspacePosition(uv + vec2(1.0, 0.0) * pixel_size, right_z),
      ViewspacePosition(uv + vec2(0.0, -1.0) * pixel_size, top_z),
      ViewspacePosition(uv + vec2(0.0, 1.0) * pixel_size, bottom_z));
  vec3 view_vec = normalize(-surface_position);
  // A visible surface must face the camera; this makes the result independent
  // of the handedness of the reconstructed cross products.
  if (dot(normal, view_vec) < 0.0) normal = -normal;
  vec3 game_normal;
  if (LoadGameNormal(uv, normal, game_normal)) {
    normal = normalize(game_normal - 2.0 * min(dot(game_normal, view_vec), 0.0) * view_vec);
  }
  if (any(isnan(normal)) || any(isinf(normal))) normal = view_vec;
  return vec3(normal.xy, -normal.z);
}

// CORTAO parameters, derived from the shared constants the way BuildCortaoConstants
// (xegtao_runtime.cpp) derives them for the AO passes. Keep the tuning values in
// step with kCortao* in xegtao_state.hpp.
const float kCortaoMaxScreenspaceRadiusHeightRatio = 0.2;
const float kCortaoMipBias = -4.0;
const float kCortaoMaxSlopeCompensation = 4.0;
const float kCortaoBackfaceThreshold = 0.5;
const float kCortaoBackfaceBoost = 0.0;
const uint kPackedMips = 6u;

// Changes every frame (pc.camera.w is the frame index modulo 64); drives CORTAO's
// temporal noise. Prepass and main pass must use the same value.
uint CortaoRandomSeed() { return (uint(pc.camera.w + 0.5) + 1u) * 2654435761u; }

// Packed chain resolution (the GI resolution): width | height << 16.
uint CortaoPackedResolution() {
  uvec2 size = uvec2(pc.resolution.xy + 0.5);
  return size.x | (size.y << 16u);
}
#include "detroit_cortao_core.glsli"
#include "detroit_cortao_prepass_body.glsli"

// ---- Callbacks ---------------------------------------------------------------

// CORTAO stores 1/depth as "depth"; sky and anything beyond the far range is 0.
cortao_float cortao_loadDepth(cortao_int2 pixelCoords) {
  float view_z = texelFetch(ViewZ, pixelCoords, int(pc.resolution.z + 0.5)).r;
  return (view_z > 0.0 && view_z < pc.camera.z) ? 1.0 / view_z : 0.0;
}

cortao_float3 cortao_loadNormal(cortao_int2 pixelCoords) {
  float view_z = texelFetch(ViewZ, pixelCoords, int(pc.resolution.z + 0.5)).r;
  vec4 unused_edges;
  return PixelNormalCortao(pixelCoords, view_z, unused_edges);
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
  params.packedResolution = CortaoPackedResolution();
  params.depthScale = 1.0;
  params.depthOffset = 0.0;
  params.randomSeed = CortaoRandomSeed();
  params.mipCount = kPackedMips;
  params._padding0 = 0u;
  params._padding1 = 0u;
  params._padding2 = 0u;
  cortao_prepass(gl_GlobalInvocationID.xy, params);
}
