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

// Pass 2 (GI Method 2): CORTAO_MainPass at the GI resolution, in place of the
// bitmask / GT-VBGI tracer. CORTAO decides which of its 16 cosine-distributed
// hemisphere rays each depth sample blocks (16-ray occluder table). Here every
// sample also carries the colour the game shows at it, and sends it only into
// the rays it newly covers: the ray count is then the share of the receiver's
// cosine-weighted hemisphere that sample lights. Output matches detroit_ssgi_main:
//   OutGI.rgb = cosine-weighted incoming radiance (before albedo),
//   OutGI.a   = ambient visibility (1 = unoccluded); OutEdges = packed edges,
// so the temporal and denoise passes are shared by all GI methods.

#define CORTAO_GLSL 1
#define CORTAO_PERSPECTIVE_PROJECTION 1
#define CORTAO_16_BIT 0
#define CORTAO_SAMPLE_COUNT 16  // placeholder for the header's checks; see kSampleCount
#define CORTAO_RAY_COUNT 16
#define CORTAO_OCCLUDER_LOOKUP_TABLE 1
#define CORTAO_GI_HOOK 1

// Samples per pixel, set per quality level when the pipeline is created.
layout(constant_id = 0) const uint kSampleCount = 16u;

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
layout(set = 0, binding = 25) uniform sampler2D ColorMips;   // HDR linear, 5 box-filtered MIPs
layout(set = 0, binding = 8, rgba16f) uniform writeonly image2D OutGI;
layout(set = 0, binding = 9, r32f) uniform writeonly image2D OutEdges;
layout(set = 0, binding = 26) uniform usampler2D GameNormals;  // captured at the SSR pass

// CORTAO's packed chain; border sampler so samples off screen read 0 (= no geometry).
layout(set = 0, binding = 33) uniform usampler2D PackedData;

// 24 x 24 x 16 x 16-ray occluder table (CORTAO tables/occluder/24x24x16x16_R16_UINT),
// x fastest, then y, then radius slice; two 16-bit entries per word.
layout(set = 0, binding = 34, std430) readonly buffer OccluderTable {
  uint words[];
} lut;

// Tuning of the gathered bounce light, first calibration against Visibility Bitmask and
// GT-VBGI (bounce-light debug view): CORTAO's overall level was close but its light was too
// flat, with weaker peaks along lit edges and about twice the wash on open walls. The fade
// therefore starts early so nearby surfaces dominate, and the scale restores the level.
// Still a first guess; re-check in game before relying on any of these.
const float kCortaoBounceScale = 1.6;
// Fraction of the radius where the distance fade starts, and the facing test range
// (dot of the sample normal with the direction back to the receiver).
const float kCortaoFadeStart = 0.2;
const float kCortaoFacingLo = 0.0;
const float kCortaoFacingHi = 0.3;
// Exponent on the share of rays a sample newly covers. Above 1 favours samples that cover
// many rays at once (close, large surfaces) over many samples that each add a sliver.
const float kCortaoRayShareExponent = 1.25;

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

const vec3 kLumaWeights = vec3(0.2126, 0.7152, 0.0722);

// Profile setting (temporary, for finding GPU cost): 0 Off, 1 no facing test,
// 2 no emitter test, 3 neither, 4 trace only (no sample colour at all).
bool ProfileSkipFacing() { int p = int(pc.method.y + 0.5); return p == 1 || p >= 3; }
bool ProfileSkipEmitter() { int p = int(pc.method.y + 0.5); return p >= 2; }
bool ProfileSkipLight() { return int(pc.method.y + 0.5) == 4; }

// Colour a GI sample sends, after the per-receiver limit and the light-source
// ceiling. `color_mip` selects the prefiltered level for the sample distance.
vec3 LoadSampleRadiance(vec2 sample_uv, float color_mip, float sample_luma_limit,
                        float emitter_threshold) {
  if (ProfileSkipLight()) return vec3(0.0);
  vec3 sample_radiance = textureLod(ColorMips, sample_uv, color_mip).rgb;
  // Never propagate NaN/Inf from the game's HDR color.
  if (any(isnan(sample_radiance)) || any(isinf(sample_radiance)))
    sample_radiance = vec3(0.0);
  sample_radiance = max(sample_radiance, vec3(0.0));
  float sample_luma = dot(sample_radiance, kLumaWeights);
  if (sample_luma > sample_luma_limit) {
    sample_radiance *= sample_luma_limit / sample_luma;
    sample_luma = sample_luma_limit;
  }
  // Light-source test at one fixed colour level (4x4), not at the
  // level this receiver's distance selected. The attenuation must
  // depend only on the sample, not on how far away the receiver is:
  // tested on the distance-dependent level, receivers right next to
  // a neon sign saw its full brightness and were darkened hard, while
  // receivers a little further read a blurred level that slipped
  // under the threshold - a dark ring, then a bright ring, around
  // signs and lamps instead of a smooth glow.
  const float kEmitterTestMip = 2.0;
  float emitter_luma = ProfileSkipEmitter()
                           ? 0.0
                           : dot(max(textureLod(ColorMips, sample_uv, kEmitterTestMip).rgb, vec3(0.0)),
                                 kLumaWeights);
  if (!ProfileSkipEmitter() && emitter_luma > emitter_threshold) {
    // A light source is also much brighter than its own surroundings
    // (a tube or bulb on a dark wall); a lit surface (a tabletop, a
    // sunlit floor) is about as bright as the area around it. Compare
    // the sample's full-resolution colour with its 16x16 level.
    float point_luma =
        dot(max(textureLod(ColorMips, sample_uv, 0.0).rgb, vec3(0.0)), kLumaWeights);
    // The darkest of four points around the sample (8x8 level, 24 px
    // away): at least one lands beside a light source whatever its
    // on-screen size, while all four stay on a large lit surface.
    vec2 ring = 24.0 * pc.viewport.zw;
    float around_luma = 3.4e38;
    for (int k = 0; k < 4; ++k) {
      vec2 dir = vec2((k & 1) == 0 ? -1.0 : 1.0, (k & 2) == 0 ? -1.0 : 1.0);
      around_luma = min(around_luma,
                        dot(max(textureLod(ColorMips, sample_uv + dir * ring, 3.0).rgb, vec3(0.0)),
                            kLumaWeights));
    }
    float emitterness =
        around_luma > 0.0 ? smoothstep(1.5, 4.0, point_luma / around_luma) : 1.0;
    // Monotonic ceiling instead of a fall-off. The old (threshold /
    // luma)^2 fall-off made a brighter sample add LESS than a dimmer
    // one: the wall right beside a neon sign (lit bright by the game)
    // was treated as a light and lost its bounce, while dimmer wall
    // further out kept it - a dark halo around signs. Now light
    // sources (emitterness 1) are held at the threshold, lit surfaces
    // (emitterness 0) may rise smoothly to 2x it, and nothing above
    // the threshold ever drops below it.
    float headroom = emitter_threshold * (1.0 - emitterness);
    float excess = emitter_luma - emitter_threshold;
    float target = headroom > 0.0
                       ? emitter_threshold + headroom * (1.0 - exp(-excess / headroom))
                       : emitter_threshold;
    sample_radiance *= target / emitter_luma;
  }
  return sample_radiance;
}


// ---- Per-pixel state shared with the gather hook -------------------------------
vec3 g_pixel_normal;         // CORTAO view space
vec2 g_center_uv;
float g_center_z;            // receiver view depth
float g_sample_luma_limit;   // see LoadSampleRadiance
float g_emitter_threshold;
vec3 g_radiance;             // light gathered so far

// Called by the CORTAO occluder loop for every sample inside the hemisphere with the
// rays that sample covers beyond those earlier samples already covered.
void cortao_gatherLight(vec2 sample_coords, float sample_depth, vec3 d_pos, vec3 sample_normal,
                        uint new_bits, float max_radius);
#include "detroit_cortao_core.glsli"
#include "detroit_cortao_main_body.glsli"
			#if CORTAO_GI_HOOK
				//Detroit: hand the rays this occluder newly covers to the GI gather.
				cortao_gatherLight(sampleCoords, sampleDepth, dPos, sampleNormal, occluderRayBits & ~rayBits, maxRadius);
			#endif
#include "detroit_cortao_main_tail.glsli"

// ---- Callbacks ---------------------------------------------------------------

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

void cortao_gatherLight(vec2 sample_coords, float sample_depth, vec3 d_pos, vec3 sample_normal,
                        uint new_bits, float max_radius) {
  if (new_bits == 0u) return;
  // World-space distance falloff: smooth and squared, reaching zero at the radius, so no
  // hard edge appears where CORTAO's sphere test ends and far samples add little.
  float sample_distance = length(d_pos);
  float distance_weight =
      1.0 - smoothstep(kCortaoFadeStart, 1.0, clamp(sample_distance / max_radius, 0.0, 1.0));
  distance_weight *= distance_weight;
  if (!(distance_weight > 0.0)) return;
  vec3 to_sample = d_pos / sample_distance;
  // A sample in front of the receiver (a hand before a shirt) only lights it if its
  // visible face points toward it; samples level with or behind the receiver skip
  // the test, where it rejects valid bounce (see detroit_ssgi_main, SampleFacing).
  // The sample normal is the exact one CORTAO already packed, not a depth rebuild.
  float in_front = smoothstep(0.02, 0.08, (g_center_z - sample_depth) / g_center_z);
  float facing = mix(1.0, smoothstep(kCortaoFacingLo, kCortaoFacingHi,
                                     dot(sample_normal, -to_sample)), in_front);
  // Coarser colour for distant samples (see the prefilter pass), capped at the 8x8 level.
  float distance_px = length((sample_coords - g_center_uv) * pc.viewport.xy);
  float color_mip = clamp(log2(max(distance_px, 1.0)) - pc.temporal.w, 0.0, 3.0);
  vec3 sample_radiance =
      LoadSampleRadiance(sample_coords, color_mip, g_sample_luma_limit, g_emitter_threshold);
  float ray_share = float(bitCount(new_bits)) * (1.0 / float(CORTAO_RAY_COUNT));
  g_radiance += sample_radiance
                * (pow(ray_share, kCortaoRayShareExponent) * distance_weight * facing);
}

void cortao_writeResult(cortao_int2 pixelCoords, cortao_half occlusion, cortao_half3 bentNormal,
                        cortao_half3x3 tangentSpaceTransform, cortao_uint rayBits) {
  vec3 radiance = g_radiance * kCortaoBounceScale;
  if (any(isnan(radiance)) || any(isinf(radiance))) radiance = vec3(0.0);
  float visibility = clamp(float(occlusion), 0.0, 1.0);
  if (isnan(visibility)) visibility = 1.0;
  imageStore(OutGI, pixelCoords, vec4(radiance, visibility));
}

void main() {
  // Runs at the GI resolution: full, or half per axis (one texel of view-depth
  // MIP 1 per GI pixel).
  ivec2 pixel = ivec2(gl_GlobalInvocationID.xy);
  ivec2 size = ivec2(pc.resolution.xy);
  if (any(greaterThanEqual(pixel, size))) return;
  int gi_lod = int(pc.resolution.z + 0.5);
  vec2 uv = (vec2(pixel) + 0.5) / pc.resolution.xy;

  float view_z = texelFetch(ViewZ, pixel, gi_lod).r;
  vec4 edges;
  g_pixel_normal = PixelNormalCortao(pixel, view_z, edges);
  imageStore(OutEdges, pixel, vec4(PackEdges(edges)));

  // Sky and anything beyond the far range: no GI, unoccluded.
  vec4 empty_result = vec4(0.0, 0.0, 0.0, 1.0);
  imageStore(OutGI, pixel, empty_result);
  if (!(view_z > 0.0) || view_z >= pc.camera.z) return;

  const float kEmitterRatio = 32.0;
  vec2 area_step = 8.0 * pc.viewport.zw;
  vec3 receiver_area = 0.25 * (textureLod(ColorMips, uv + vec2(-area_step.x, -area_step.y), 4.0).rgb
                               + textureLod(ColorMips, uv + vec2(area_step.x, -area_step.y), 4.0).rgb
                               + textureLod(ColorMips, uv + vec2(-area_step.x, area_step.y), 4.0).rgb
                               + textureLod(ColorMips, uv + vec2(area_step.x, area_step.y), 4.0).rgb);
  receiver_area = max(receiver_area, vec3(0.0));
  // Scene-relative cap: light sources (floor tubes, lamp shades, bulbs) are
  // far brighter than the frame's average, and the game already lights their
  // surroundings with them; bounced again they add a glowing halo. Ordinary
  // lit surfaces stay within a few times the average. The average is a 4x4
  // grid over the 16x16 colour level, identical for every pixel (cache hits).
  const float kSceneRatio = 4.0;
  float scene_luma = 0.0;
  for (int gy = 0; gy < 4; ++gy) {
    for (int gx = 0; gx < 4; ++gx) {
      vec2 grid_uv = (vec2(gx, gy) + 0.5) * 0.25;
      scene_luma += dot(max(textureLod(ColorMips, grid_uv, 4.0).rgb, vec3(0.0)), kLumaWeights);
    }
  }
  scene_luma *= 1.0 / 16.0;
  float sample_luma_limit = kEmitterRatio * dot(receiver_area, kLumaWeights);
  // Above kSceneRatio x the frame average a sample is treated as a light
  // source and held at a ceiling (see LoadSampleRadiance).
  float emitter_threshold = scene_luma > 0.0 ? kSceneRatio * scene_luma : 3.4e38;

  g_center_uv = uv;
  g_center_z = view_z;
  g_sample_luma_limit = sample_luma_limit;
  g_emitter_threshold = emitter_threshold;
  g_radiance = vec3(0.0);

  float tan_x = 0.5 * pc.ndc_to_view.x;
  float tan_y = pc.ndc_to_view.w;
  float max_apparent_radius = tan_y * kCortaoMaxScreenspaceRadiusHeightRatio * 2.0;

  CORTAOMainPassParameters params;
  params.packedResolution = CortaoPackedResolution();
  params.randomSeed = CortaoRandomSeed();
  params.normalBias = tan_x / pc.resolution.x * sqrt(2.0);
  params.radius = pc.gi.x;
  params.unprojectParams = pc.ndc_to_view;
  params.projectionParams = vec4(1.0 / pc.ndc_to_view.x, 1.0 / pc.ndc_to_view.y,
                                 pc.ndc_to_view.z / pc.ndc_to_view.x,
                                 pc.ndc_to_view.w / pc.ndc_to_view.y);
  params.maxApparentCircleRadiusCoefficient =
      max_apparent_radius / sqrt(max_apparent_radius * max_apparent_radius + 1.0);
  params.mipBias = log2((1.0 / tan_y) * pc.resolution.y * 0.5) + kCortaoMipBias;
  params.inverseMaxSlopeCompensation = 1.0 / kCortaoMaxSlopeCompensation;
  params.backfaceThreshold = kCortaoBackfaceThreshold;
  params.backfaceBoost = kCortaoBackfaceBoost;
  params._padding0 = 0u;
  params._padding1 = 0u;
  params._padding2 = 0u;
  cortao_mainPass(uvec2(pixel), params);
}
