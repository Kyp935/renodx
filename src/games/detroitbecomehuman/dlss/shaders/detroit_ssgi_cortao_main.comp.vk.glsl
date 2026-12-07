#version 450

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

// ---- CORTAO (MIT) ------------------------------------------------------------
// CORTAO Reference Implementation v1.0.3
//
// MIT License
//
// Copyright (c) 2026 Daniel Isheden
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
// 
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#ifndef CORTAO_GLSL
	#define CORTAO_GLSL 0
#endif

#ifndef CORTAO_HLSL
	#define CORTAO_HLSL 0
#endif

#if CORTAO_GLSL && CORTAO_HLSL
	#error "Please define exactly one of CORTAO_GLSL and CORTAO_HLSL to 1"
#endif

#ifndef CORTAO_16_BIT
	#define CORTAO_16_BIT 0
#endif

#if CORTAO_GLSL
	#define cortao_bool bool
	#define cortao_bool2 bvec2
	#define cortao_bool3 bvec3
	#define cortao_bool4 bvec4

	#define cortao_float float
	#define cortao_float2 vec2
	#define cortao_float3 vec3
	#define cortao_float4 vec4
	#define cortao_float3x3 mat3x3
	#define cortao_float4x4 mat4x4

	#define cortao_int int
	#define cortao_int2 ivec2
	#define cortao_int3 ivec3
	#define cortao_int4 ivec4

	#define cortao_uint uint
	#define cortao_uint2 uvec2
	#define cortao_uint3 uvec3
	#define cortao_uint4 uvec4
	
	#if CORTAO_16_BIT
		#define cortao_half float16_t
		#define cortao_half2 f16vec2
		#define cortao_half3 f16vec3
		#define cortao_half4 f16vec4
		#define cortao_half3x3 f16mat3x3
		#define cortao_half4x4 f16mat4x4

		#define cortao_short int16_t
		#define cortao_short2 i16vec2
		#define cortao_short3 i16vec3
		#define cortao_short4 i16vec4

		#define cortao_ushort uint16_t
		#define cortao_ushort2 u16vec2
		#define cortao_ushort3 u16vec3
		#define cortao_ushort4 u16vec4
		
	#else
		#define cortao_half float
		#define cortao_half2 vec2
		#define cortao_half3 vec3
		#define cortao_half4 vec4
		#define cortao_half3x3 mat3x3
		#define cortao_half4x4 mat4x4

		#define cortao_short int
		#define cortao_short2 ivec2
		#define cortao_short3 ivec3
		#define cortao_short4 ivec4

		#define cortao_ushort uint
		#define cortao_ushort2 uvec2
		#define cortao_ushort3 uvec3
		#define cortao_ushort4 uvec4
	#endif
	
	

	#define cortao_constant const

	//Please add '#extension GL_EXT_control_flow_attributes : enable' to enable loop unrolling
	#ifdef GL_EXT_control_flow_attributes
		#define cortao_unroll [[unroll]]
	#else
		#define cortao_unroll
	#endif
	
	//Functions

	#define cortao_float_to_uint(f) floatBitsToUint(f)
	#define cortao_uint_to_float(i) uintBitsToFloat(i)

	#define cortao_fma(a, b, c) fma(a, b, c)
	
	#define cortao_mul(a, b) ((a) * (b))

	#define cortao_lerp(x, y, a) mix(x, y, a)
	
	#define cortao_inverseSqrt(x) inversesqrt(x)

	#define cortao_bitCount(x) bitCount(x)
	
	#define cortao_unpack16(x) cortao_ushort2(x & 0xFFFFu, x >> 16u)

#elif CORTAO_HLSL
	#define cortao_bool bool
	#define cortao_bool2 bool2
	#define cortao_bool3 bool3
	#define cortao_bool4 bool4
	
	#define cortao_float float
	#define cortao_float2 float2
	#define cortao_float3 float3
	#define cortao_float4 float4
	#define cortao_float3x3 float3x3
	#define cortao_float4x4 float4x4
	
	#define cortao_int int
	#define cortao_int2 int2
	#define cortao_int3 int3
	#define cortao_int4 int4

	#define cortao_uint uint
	#define cortao_uint2 uint2
	#define cortao_uint3 uint3
	#define cortao_uint4 uint4
	
	
	#if CORTAO_16_BIT
		#define cortao_half float16_t
		#define cortao_half2 float16_t2
		#define cortao_half3 float16_t3
		#define cortao_half4 float16_t4
		#define cortao_half3x3 float16_t3x3
		#define cortao_half4x4 float16_t4x4

		#define cortao_short int16_t
		#define cortao_short2 int16_t2
		#define cortao_short3 int16_t3
		#define cortao_short4 int16_t4

		#define cortao_ushort uint16_t
		#define cortao_ushort2 uint16_t2
		#define cortao_ushort3 uint16_t3
		#define cortao_ushort4 uint16_t4
	#else
		#define cortao_half float
		#define cortao_half2 float2
		#define cortao_half3 float3
		#define cortao_half4 float4
		#define cortao_half3x3 float3x3
		#define cortao_half4x4 float4x4
	
		#define cortao_short int
		#define cortao_short2 int2
		#define cortao_short3 int3
		#define cortao_short4 int4
	
		#define cortao_ushort uint
		#define cortao_ushort2 uint2
		#define cortao_ushort3 uint3
		#define cortao_ushort4 uint4
	#endif



	#define cortao_constant static const

	#define cortao_unroll [unroll]

	#define cortao_float_to_uint(f) asuint(f)
	#define cortao_uint_to_float(i) asfloat(i)

	#define cortao_fma(a, b, c) ((a) * (b) + (c))
	
	#define cortao_mul(a, b) mul(b, a) //Flipped!

	#define cortao_lerp(x, y, a) lerp(x, y, a)

	#define cortao_inverseSqrt(x) rsqrt(x)

	#define cortao_bitCount(x) countbits(x)
	
	#define cortao_unpack16(x) cortao_ushort2(x & 0xFFFFu, x >> 16u)


#else
	#error "Please define exactly one of CORTAO_GLSL and CORTAO_HLSL to 1"
#endif



#ifndef CORTAO_PACKED_NORMAL_BITS
	#define CORTAO_PACKED_NORMAL_BITS 10
#endif

#if CORTAO_PACKED_NORMAL_BITS < 4 || CORTAO_PACKED_NORMAL_BITS > 20
	#error "CORTAO_PACKED_NORMAL_BITS must be between 4 and 20, inclusive."
#endif

#if (CORTAO_PACKED_NORMAL_BITS & 1) == 1
	#error "CORTAO_PACKED_NORMAL_BITS must be even when CORTAO_PACKED_DATA is CORTAO_PACKED_DATA_NORMAL."
#endif


cortao_constant cortao_float CORTAO_PI = cortao_float(3.1415926535897932384626433832795);
cortao_constant cortao_float CORTAO_PI2 = cortao_float(6.283185307179586476925286766559); //PI * 2.0
cortao_constant cortao_float CORTAO_GOLDEN_ANGLE = cortao_float(2.3999632297286533222315555066336); //PI * (3.0 - sqrt(5.0))


cortao_uint cortao_seed(cortao_uint2 coords) {
	cortao_uint2 q = coords * cortao_uint2(1719413u*929u, 140473u*2467u*11u);
	return q.x ^ q.y;
}

cortao_uint cortao_hash(cortao_uint n) {
    return n * (n ^ (n >> 15u));
}

cortao_uint2 cortao_hash(cortao_uint2 n) {
    return n * (n ^ (n >> 15u));
}


cortao_uint cortao_encodeNormal(cortao_float3 normal, cortao_float2 dither) {

	cortao_uint bitsPerComponent = cortao_uint(CORTAO_PACKED_NORMAL_BITS / 2);
	
	cortao_uint componentMask = (1u << bitsPerComponent) - 1u;
	cortao_uint componentMax = componentMask >> 1u;

	cortao_float2 encodedNormal = normal.xy * cortao_inverseSqrt(cortao_fma(normal.z, 2.0, 2.0));
	 
	cortao_int2 values = cortao_int2(floor(cortao_fma(encodedNormal, cortao_float2(componentMax, componentMax), dither)));

	return (cortao_uint(values.x) & componentMask) | ((cortao_uint(values.y) & componentMask) << bitsPerComponent);
}


cortao_half3 cortao_decodeNormal(cortao_uint packedData) {

	cortao_ushort bitsPerComponent = cortao_ushort(CORTAO_PACKED_NORMAL_BITS / 2);
	
	cortao_uint componentMask = (1u << bitsPerComponent) - 1u;
	cortao_uint componentMax = componentMask >> 1u;
	
	#if CORTAO_16_BIT
		cortao_ushort bits = cortao_ushort(16);
	#else
		cortao_ushort bits = cortao_ushort(32);
	#endif
	
	cortao_short2 leftShift = cortao_short2(bits - cortao_ushort2(bitsPerComponent, bitsPerComponent*2));
	cortao_short2 rightShift = cortao_short2(bits - bitsPerComponent, bits - bitsPerComponent);
	cortao_short2 values = cortao_short2((cortao_short2(packedData, packedData) << leftShift) >> rightShift);

	cortao_half2 e = cortao_half2(values) * cortao_half(1.0 / cortao_float(componentMax));
	
	cortao_half z = cortao_fma(-e.x, e.x, cortao_fma(-e.y, e.y, cortao_half(1.0)));
	return cortao_half3(e * (cortao_half(2.0) * sqrt(z)), cortao_fma(z, cortao_half(2.0), cortao_half(-1.0)));
}




cortao_float cortao_unpackDepth(cortao_uint packedData) {
	return cortao_uint_to_float(packedData);
}

cortao_float4 cortao_unpackDepth(cortao_uint4 packedData) {
	return cortao_uint_to_float(packedData);
}

cortao_ushort2 cortao_getResolution(cortao_uint packedResolution) {
	return cortao_unpack16(packedResolution);
}




//Preprocessor checks

#ifndef CORTAO_PERSPECTIVE_PROJECTION
	#define CORTAO_PERSPECTIVE_PROJECTION 0
#endif

#ifndef CORTAO_ORTHOGRAPHIC_PROJECTION
	#define CORTAO_ORTHOGRAPHIC_PROJECTION 0
#endif

#if CORTAO_PERSPECTIVE_PROJECTION && CORTAO_ORTHOGRAPHIC_PROJECTION
	#error "Please define exactly one of CORTAO_PERSPECTIVE_PROJECTION and CORTAO_ORTHOGRAPHIC_PROJECTION to 1"
#endif

#if !CORTAO_PERSPECTIVE_PROJECTION && !CORTAO_ORTHOGRAPHIC_PROJECTION
	#error "Please define exactly one of CORTAO_PERSPECTIVE_PROJECTION and CORTAO_ORTHOGRAPHIC_PROJECTION to 1"
#endif

#ifndef CORTAO_SAMPLE_COUNT
	#error "Pleased define CORTAO_SAMPLE_COUNT to the number of samples to do per pixel."
#endif

#if CORTAO_SAMPLE_COUNT < 1
	#error "CORTAO_SAMPLE_COUNT must be at least 1."
#endif

#ifndef CORTAO_RAY_COUNT
	#error "Please define CORTAO_RAY_COUNT to the number of rays to simulate. Valid values are 8 to 32, inclusive. A good default is 16. If using CORTAO_OCCLUDER_LOOKUP_TABLE, this must match what the lookup table contains."
#endif

#if CORTAO_RAY_COUNT < 8 || CORTAO_RAY_COUNT > 32
	#error "CORTAO_RAY_COUNT must be between 8 and 32, inclusive."
#endif


#ifndef CORTAO_OCCLUDER_LOOKUP_TABLE
	#define CORTAO_OCCLUDER_LOOKUP_TABLE 0
#endif

#ifndef CORTAO_BENT_NORMAL_LOOKUP_TABLE
	#define CORTAO_BENT_NORMAL_LOOKUP_TABLE 0
#endif


#ifndef CORTAO_DEBUG_HOOKS
	#define CORTAO_DEBUG_HOOKS 0
#endif


//Functions to implement

cortao_half3 cortao_loadNormal(cortao_int2 pixelCoords);

cortao_uint cortao_samplePackedData(cortao_float2 texCoords, cortao_float mipmap);

#if CORTAO_OCCLUDER_LOOKUP_TABLE
	cortao_uint cortao_sampleOccluderLookupTable(cortao_float3 texCoords);
#endif

#if CORTAO_BENT_NORMAL_LOOKUP_TABLE
	cortao_half3 cortao_loadBentNormalLookupTable(cortao_uint rayBits);
#endif

void cortao_writeResult(cortao_int2 pixelCoords, cortao_half occlusion, cortao_half3 bentNormal, cortao_half3x3 tangentSpaceTransform, cortao_uint rayBits);


#if CORTAO_DEBUG_HOOKS
	void cortao_debugCenterPixel(cortao_float3 position, cortao_float3 normal, cortao_float radius);
	void cortao_debugCulledOccluder(cortao_uint index, cortao_float3 occluderPosition);
	void cortao_debugPassedOccluder(cortao_uint index, cortao_float3 occluderPosition, cortao_float3 occluderNormal, cortao_float occluderRadius, cortao_uint rayBits);
#endif



//Public structs

struct CORTAOMainPassParameters {
	
	cortao_uint packedResolution;
	cortao_uint randomSeed;
	cortao_float normalBias;
	cortao_float radius;
	
	cortao_float4 unprojectParams;

	cortao_float4 projectionParams;
	
	cortao_float maxApparentCircleRadiusCoefficient;
	cortao_float mipBias;
	cortao_float inverseMaxSlopeCompensation;
	cortao_float backfaceThreshold;
	
	cortao_float backfaceBoost;
	cortao_uint _padding0;
	cortao_uint _padding1;
	cortao_uint _padding2;
};


//Public functions

cortao_half3 cortao_rayDirection(cortao_uint rayIndex) {
	
	cortao_float angle = cortao_float(rayIndex) * CORTAO_GOLDEN_ANGLE;
	cortao_float radius = sqrt((cortao_float(rayIndex) + 0.5) / cortao_float(CORTAO_RAY_COUNT));
	cortao_half3 rayDirection = cortao_half3(cos(angle) * radius, sin(angle) * radius, sqrt(cortao_float(1.0) - radius*radius));
	return rayDirection;
}



//Internal CORTAO stuff

cortao_float3 cortao_unprojectWithOffset(cortao_float4 unprojectParameters, cortao_float2 texCoords, cortao_float linearDepth, cortao_float3 offset) {
	//Lerp between the frustum corner directions.
	//Optimized by precomputing the difference between the corners, to turn it into FMA.
	cortao_float2 direction = cortao_fma(texCoords, unprojectParameters.xy, unprojectParameters.zw);
	
	#if CORTAO_PERSPECTIVE_PROJECTION
		//Calculate the view space direction as direction * depth. 
		//Also add an optional offset here, as it's free to do with FMA.
		return cortao_fma(cortao_float3(direction, -1.0), cortao_float3(linearDepth, linearDepth, linearDepth), offset);
	#else
		//For orthographic projections, the "direction" is really the starting XY coordinates, and only Z is affected by depth.
		return cortao_float3(direction, -linearDepth) + offset;
	#endif
}

cortao_float3 cortao_unproject(cortao_float4 unprojectParameters, cortao_float2 texCoords, cortao_float linearDepth) {
	return cortao_unprojectWithOffset(unprojectParameters, texCoords, linearDepth, cortao_float3(0, 0, 0));
}


cortao_uint cortao_computeRayOcclusion(
			cortao_float offsetDither,
			cortao_float3x3 offsetTransform, 
			cortao_half3x3 tangentSpaceTransform, 
			cortao_float mipBias, 
			cortao_float3 viewPosition, 
			cortao_half3 normal, 
			cortao_half3 viewDirection, 
			cortao_float maxRadius,
			CORTAOMainPassParameters params
) {
	
	cortao_uint rayBits = 0u;
	
	//Hack to preload the occluder lookup table descriptor, which is marginally faster at higher sample counts.
	#if CORTAO_OCCLUDER_LOOKUP_TABLE && CORTAO_SAMPLE_COUNT > 4
		rayBits = cortao_sampleOccluderLookupTable(cortao_float3(0, 0, 0));
	#endif
	

	//Don't unroll if we have too many samples, to prevent driver compilers from croaking.
	#if CORTAO_SAMPLE_COUNT <= 64
	cortao_unroll
	#endif
	for(cortao_uint i = 0u; i < kSampleCount; i++) {
		
		//these are constant for an unrolled loop, so free
		
		//Calculate the golden angle spiral direction
		cortao_float a = cortao_float(i) * CORTAO_GOLDEN_ANGLE;
		cortao_float2 spiral = cortao_float2(cos(a), sin(a));

		cortao_float inverseSampleCount = 1.0 / cortao_float(kSampleCount);
	
		//The skew is how much we suck the sample distribution into the center.
		cortao_float skew = 3.5;
		
		//Calculate an inner and outer radius for this sample. Dithering is used to choose a radius between these two values.
		cortao_float innerRadius = pow((cortao_float(i) + 0.0) * inverseSampleCount, skew*0.5);
		cortao_float outerRadius = pow((cortao_float(i) + 1.0) * inverseSampleCount, skew*0.5);
		
		//Precompute the inner and outer spiral positions. The dithered position will lie somewhere on a lerp between the two.
		cortao_float2 innerSpiral = cortao_float2(spiral * innerRadius);
		cortao_float2 outerSpiral = cortao_float2(spiral * outerRadius);

		//Calculate the area of the sampling circle that the sample is randomly moved over,
		//based on both a random rotation and a random radius dither to form a circular strip.
		//The weight is sqaure-rooted to account for the fact that the weight is applied to a radius, rather than an area. 
		cortao_float sampleArea = outerRadius*outerRadius - innerRadius*innerRadius;
		cortao_float sampleWeight = sqrt(sampleArea); //The square root of the percentage of the area of the circle that the sample can be placed in

		//The mip level depends on how far away we are from the center.
		cortao_float sampleMipmap = log2(outerRadius);
		
		//dynamic stuff from here on
		
		//Optimized lerp between the inner and outer sample positions based on a random dither value. 
		cortao_float2 sampleOffset = cortao_fma(outerSpiral - innerSpiral, cortao_float2(offsetDither, offsetDither), innerSpiral);
		
		//Apply the sample transformation matrix and do a perspective division.
		cortao_float3 projectedCoords = cortao_mul(offsetTransform, cortao_float3(sampleOffset, 1.0));
		cortao_float2 sampleCoords = projectedCoords.xy;
		#if CORTAO_PERSPECTIVE_PROJECTION
			sampleCoords /= projectedCoords.z;
		#endif
		
		//Add the precomputed mip bias and the per-sample mip level together to get our mip level, based on logarithmic identities.
		cortao_float mipmap = mipBias + sampleMipmap;
		
		//Sample the center pixel, and unpack depth only for now.
		cortao_uint packedData = cortao_samplePackedData(sampleCoords, mipmap);
		cortao_float sampleDepth = cortao_unpackDepth(packedData);
		
		//Calculate this sample's view space position relative to the center pixel.
		cortao_float3 dPos = cortao_unprojectWithOffset(params.unprojectParams, sampleCoords, sampleDepth, -viewPosition);
		
		//Do an early out if the sample ends up outside the hemisphere (radius and normal check).
		//Skybox samples and samples outside the screen have a linear depth of 0.0, which is always outside the hemisphere.
		cortao_float lengthSqrd = dot(dPos, dPos);
		if(lengthSqrd < maxRadius*maxRadius && dot(dPos, cortao_float3(normal)) > 0.0) {
			
			//Calculate the occluder direction.
			cortao_float inverseLength = cortao_inverseSqrt(lengthSqrd);
			cortao_half3 direction = cortao_half3(dPos * inverseLength);

			//Unpack the sample normal from the packed data we already read.
			cortao_half3 sampleNormal = cortao_decodeNormal(packedData);
			
			//Calculate the slope compensation weight and use it to calculate the normalized visual occluder radius.
			cortao_half slopeCompensation = cortao_inverseSqrt(max(dot(sampleNormal, viewDirection), cortao_half(params.inverseMaxSlopeCompensation)));			
			cortao_float occluderRadius = (maxRadius * sampleWeight) * (slopeCompensation * inverseLength);

			//Heuristically check for backface occluders.
			cortao_half sampleDot = dot(sampleNormal, direction);
			if(sampleDot < cortao_half(params.backfaceThreshold)) {
				//Not a backface occluder. Apply a normal offset to prevent self-occlusion.
				//This moves the occluder circle by 1 radius into the occluder object. As this is done after occluder normalization, 
				//Re-normalize the direction after we apply the offset to get the new direction, but keep the occluder radius the same.
				cortao_half adjustedOffset = cortao_half(-occluderRadius) / cortao_half(max(1.0 - occluderRadius * occluderRadius * 0.5, 0.000001));
				direction = normalize(cortao_fma(sampleNormal, cortao_half3(adjustedOffset, adjustedOffset, adjustedOffset), direction));
			} else {
				//This is a backface occluder. Don't do the normal offset, and optionally boost the slope compensation to avoid light leaking.
				occluderRadius *= cortao_lerp(cortao_half(1.0), slopeCompensation, cortao_half(params.backfaceBoost));
			}

			//Transform the occluder direction into the ray tracing tangent space.
			cortao_half3 hemisphereDirection = cortao_mul(direction, tangentSpaceTransform);
			
			cortao_uint occluderRayBits;
			#if CORTAO_OCCLUDER_LOOKUP_TABLE
			
				//Encode the normal as a spheremap projection, which is used as the lookup coordinates together with the occluder radius.
				cortao_half mul = cortao_inverseSqrt(cortao_fma(hemisphereDirection.z, cortao_half(8.0), cortao_half(8.0)));
				cortao_half2 sphereMapCoordinates = cortao_fma(hemisphereDirection.xy, cortao_half2(mul, mul), cortao_half2(0.5, 0.5));
				cortao_float3 lookupCoords = cortao_float3(sphereMapCoordinates, occluderRadius * sqrt(0.5));
				
				//Sphere map projection fails if the tangent space direction is (0, 0, -1), so ignore the invalid sample we do in that case.
				occluderRayBits = cortao_sampleOccluderLookupTable(lookupCoords) & (hemisphereDirection.z > cortao_half(-0.99) ? 0xFFFFFFFFu : 0u);
			#else
			{
				
				//Calculate the angular size of the occluder. This wraps the occluder around the hemisphere,
				//matching the occluded area of the hemisphere with the area of the circle linearly, to improve the scalability of CORTAO.
				cortao_half occluderCosAngle = cortao_half(max(0.0, 1.0 - occluderRadius * occluderRadius * 0.5));
				
				//Manually check each ray against hte occluder's angular size.
				occluderRayBits = 0u;
				for(cortao_uint j = 0u; j < CORTAO_RAY_COUNT; j++) {
					cortao_half3 rayDirection = cortao_rayDirection(j);
					if(dot(rayDirection, hemisphereDirection) > occluderCosAngle) {
						occluderRayBits |= 1u << j; 
					}
				}
			}
			#endif
			
			#if CORTAO_GI_HOOK
				//Detroit: hand the rays this occluder newly covers to the GI gather.
				cortao_gatherLight(sampleCoords, sampleDepth, dPos, sampleNormal, occluderRayBits & ~rayBits, maxRadius);
			#endif
			rayBits |= occluderRayBits;
			
			#if CORTAO_DEBUG_HOOKS
				cortao_debugPassedOccluder(i, viewPosition + dPos, direction, occluderRadius, occluderRayBits);
			#endif
		} else {
			#if CORTAO_DEBUG_HOOKS
				cortao_debugCulledOccluder(i, viewPosition + dPos);
			#endif
		}

		
	}
	
	return rayBits;
}




void cortao_constructSamplingBasis(cortao_float3 normal, out cortao_float3 tangent, out cortao_float3 bitangent) {
	
	//Frisvad's arbitrary orthonormal tangent basis construction.
	cortao_float a = cortao_float(1.0) / (cortao_float(1.0) + normal.z);
	cortao_float b = normal.x * normal.y * a;
	tangent = cortao_float3(cortao_fma(normal.x * normal.x,  a, cortao_float(-1.0)), b, normal.x);
	bitangent = cortao_float3(b, cortao_fma(normal.y * normal.y, a, cortao_float(-1.0)), normal.y);
}

void cortao_constructTangentBasis(cortao_half3 normal, out cortao_half3 tangent, out cortao_half3 bitangent) {
	//Also, frisvad's arbitrary orthonormal tangent basis construction, but copy-pasted and slightly tweaked.
	cortao_half a = cortao_half(1.0) / (cortao_half(1.0) + normal.z);
	cortao_half b = normal.x * normal.y * a;
	tangent = cortao_half3(cortao_fma(normal.x * normal.x,  a, cortao_half(-1.0)), b, normal.x);
	bitangent = cortao_half3(b, cortao_fma(normal.y * normal.y, a, cortao_half(-1.0)), normal.y);
}


cortao_half cortao_resolveOcclusion(cortao_uint rayBits) {
	//Calculate occlusion as 1.0 - occluded rays / total rays
	cortao_uint numBits = cortao_bitCount(rayBits);
	return cortao_fma(cortao_half(numBits), cortao_half(-1.0) / cortao_half(CORTAO_RAY_COUNT), cortao_half(1.0)); //1.0 - numBits/CORTAO_RAY_COUNT;
}






cortao_half3 cortao_resolveBentNormal(cortao_uint rayBits) {
	
	#if CORTAO_BENT_NORMAL_LOOKUP_TABLE
		return cortao_loadBentNormalLookupTable(rayBits);
		
	#else
		//Calculate the bent normal as the sum of all unoccluded rays.
		cortao_half3 bentNormal = cortao_half3(0, 0, 0);
		cortao_unroll for(cortao_uint i = 0; i < CORTAO_RAY_COUNT; i++) {
			
			cortao_half3 rayDirection = cortao_rayDirection(i);
			
			bentNormal += rayDirection * ((rayBits & (1u << i)) == 0u ? cortao_half(1.0) : cortao_half(0.0));
		}
		return normalize(bentNormal); //Normalize the bent normal in the end.
	#endif
}

void cortao_mainPass(cortao_uint2 pixelCoords, CORTAOMainPassParameters params) {
	
	//check if our pixel is out-of-bounds and early out in that case
	cortao_uint2 resolution = cortao_getResolution(params.packedResolution);
	if(pixelCoords.x >= resolution.x || pixelCoords.y >= resolution.y) {
		return;
	}
	
	cortao_float2 texCoords = (cortao_float2(pixelCoords) + 0.5) / cortao_float2(resolution);
	
	cortao_float linearDepth = cortao_unpackDepth(cortao_samplePackedData(texCoords, 0.0));
	if(linearDepth == 0.0) {
		//This is a skybox pixel, ignore it.
		return;
	}
	
	cortao_half3 normal = cortao_loadNormal(cortao_int2(pixelCoords));

	cortao_float3 viewPosition = cortao_unproject(params.unprojectParams, texCoords, linearDepth);

	
	//Setup a set of random variables used during the setup code
	cortao_uint2 random = cortao_hash(cortao_seed(pixelCoords) + cortao_unpack16(params.randomSeed));
	
	cortao_float randomSampleRotation = cortao_float(random.x) * (cortao_float(CORTAO_PI2) / cortao_float(0xFFFFFFFFu));
	cortao_float offsetDither = cortao_float(random.y) * (1.0 / cortao_float(0xFFFFFFFFu));
	cortao_half randomTangentRotation = cortao_half(cortao_float(random.x ^ random.y ^ params.randomSeed) * (cortao_float(CORTAO_PI2) / cortao_float(0xFFFFFFFFu)));
	cortao_float2 sampleRotation = cortao_float2(sin(randomSampleRotation), cos(randomSampleRotation));

	
	#if CORTAO_PERSPECTIVE_PROJECTION
		
		//To enforce a maximum screenspace radius, we precompute the maximum radius as a linear function of depth.
		cortao_float clampedRadius = min(params.radius, linearDepth * params.maxApparentCircleRadiusCoefficient);
		
		//As we get closer to the sampling sphere, it starts to appear as a larger and larger surface due to the horizon.
		//This code calculates the required expanded circle radius to sample the entire sphere.
		cortao_float inverseCircleDistance = cortao_inverseSqrt(linearDepth*linearDepth - clampedRadius*clampedRadius);
		cortao_float apparentCircleRadius = clampedRadius * inverseCircleDistance;
		cortao_float circleRadius = apparentCircleRadius * linearDepth;

		cortao_float3 viewDirection = -normalize(viewPosition);

		//Precompute the constant portion of the mip bias. 
		//Due to our sample projection, the sample pattern becomes stretched closer to the edge of the screen. Increase the mip bias to compensate.
		cortao_float stretchMultiplier = cortao_inverseSqrt(viewDirection.z);
		cortao_float baseMipBias = log2(apparentCircleRadius * stretchMultiplier) + params.mipBias;

		//Push the center pixel's position out slightly in the direction of the normal to avoid self-shadowing.
		cortao_float pixelSize = params.normalBias * linearDepth;
		viewPosition = cortao_fma(cortao_float3(normal), cortao_float3(pixelSize, pixelSize, pixelSize), viewPosition);
		
		//Build a 2D samnple rotation matrix.
		//Instead of scaling the circle tangents later, we bake the radius scaling in here, as it's cheaper to precompute.
		cortao_float2 scaledRotation = sampleRotation * circleRadius;
		cortao_float3x3 rotationScaleMatrix = cortao_float3x3(
			scaledRotation.x, -scaledRotation.y, 0.0,
			scaledRotation.y,  scaledRotation.x, 0.0,
			0.0, 0.0, 1.0
		);
		
		//Construct the 3D sampling circle's tangents.
		cortao_float3 right;
		cortao_float3 up;
		cortao_constructSamplingBasis(viewDirection, right, up);

		//Randomly flip the right vector.
		//This randomly switches between a clockwise and counter-clockwise sample pattern spiral, which cancels out some errors.
		if((random.x & 1u) == 0u) 
		{
			right = -right;
		}
		
		//Construct a 3x3 matrix that takes 2D sample positions and transforms them onto the 3D circle.
		cortao_float3x3 circleMatrix = cortao_float3x3(
			right, 
			up, 
			viewPosition
		);
		
		//A simplified, truncated projection matrix.
		//Only supports FOV and off-center projection; nothing else:
		//The NDC --> texture space transformation is baked into these constants on the CPU side.
		cortao_float3x3 projectionMatrix = cortao_float3x3(
			params.projectionParams.x, 0.0, 0.0,
			0.0, params.projectionParams.y, 0.0,
			params.projectionParams.zw, -1.0
		);

		//Multiply the 3 matrices together
		cortao_float3x3 offsetTransform = cortao_mul(projectionMatrix, cortao_mul(circleMatrix, rotationScaleMatrix));
		
		
	#else


		//In ortho projections, many parameters end up as constants.
		cortao_float clampedRadius = params.radius;
		cortao_half3 viewDirection = cortao_half3(0, 0, 1);
		cortao_float baseMipBias = params.mipBias;
	
		//Push the center pixel's position out slightly in the direction of the normal to avoid self-shadowing.
		cortao_float pixelSize = params.normalBias;
		viewPosition = cortao_fma(cortao_float3(normal), cortao_float3(pixelSize, pixelSize, pixelSize), viewPosition);
		
		//Build the simplified orthographic sample transformation.
		//This is really just a 3x2 matrix, but use a 3x3 matrix to match the perspective codepath.
		//Assume that the compiler can optimize away the division by 1.0 in the sample loop.
		cortao_float3x3 rotationScaleMatrix = cortao_float3x3(
			sampleRotation.x, -sampleRotation.y, 0.0,
			sampleRotation.y,  sampleRotation.x, 0.0,
			0.0, 0.0, 1.0
		);
		
		cortao_float3x3 projectionMatrix = cortao_float3x3(
				clampedRadius * params.projectionParams.x, 0.0, 0.0,
				0.0, clampedRadius * params.projectionParams.y, 0.0,
				texCoords, 1.0
		);
		
		cortao_float3x3 offsetTransform = cortao_mul(projectionMatrix, rotationScaleMatrix);
	#endif
	
	
	//Generate a tangent basis for the ray directions
	cortao_half3 t;
	cortao_half3 bt;
	cortao_constructTangentBasis(normal, t, bt);
#if 1
	//Randomly rotate the tangent and bitangent around the normal
	cortao_half s = sin(randomTangentRotation);
	cortao_half c = cos(randomTangentRotation);
	cortao_half3 tangent = c * t + s * bt;
	cortao_half3 bitangent = c * bt - s * t;
#else
	//It's cheaper to not do the rotation, but this is only acceptable with many rays and few samples, so disabled for now.
	cortao_half3 tangent = t;
	cortao_half3 bitangent = bt;
#endif
	cortao_half3x3 tangentSpaceTransform = cortao_half3x3(tangent, bitangent, normal);
	

	#if CORTAO_DEBUG_HOOKS
		cortao_debugCenterPixel(viewPosition, normal, clampedRadius);
	#endif
	
	
	
	cortao_uint rayBits = cortao_computeRayOcclusion(offsetDither, offsetTransform, tangentSpaceTransform, baseMipBias, viewPosition, normal, cortao_half3(viewDirection), clampedRadius, params);

	
	cortao_half occlusion = cortao_resolveOcclusion(rayBits);
	cortao_half3 bentNormal = cortao_mul(tangentSpaceTransform, cortao_resolveBentNormal(rayBits)); //Transform tangent space bent normal back to view space.
	
	cortao_writeResult(cortao_int2(pixelCoords), occlusion, bentNormal, tangentSpaceTransform, rayBits);
}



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
