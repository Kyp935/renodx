#version 450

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



cortao_float cortao_loadDepth(cortao_int2 pixelCoords);
cortao_float3 cortao_loadNormal(cortao_int2 pixelCoords);

void cortao_writePackedData(cortao_int2 pixelCoords, cortao_int mipLevel, cortao_uint data);


struct CORTAOPrepassParameters {
	cortao_uint packedResolution;
	cortao_float depthScale;
	cortao_float depthOffset;
	cortao_uint randomSeed;
	
	cortao_uint mipCount;
	cortao_uint _padding0;
	cortao_uint _padding1;
	cortao_uint _padding2;
};


void cortao_prepass(cortao_uint2 pixelCoords, CORTAOPrepassParameters params) {
	
	//check if our pixel is out-of-bounds and early out in that case
	cortao_uint2 resolution = cortao_getResolution(params.packedResolution);
	if(pixelCoords.x >= resolution.x || pixelCoords.y >= resolution.y) {
		return;
	}
	
	cortao_float depth = cortao_loadDepth(cortao_int2(pixelCoords));
	
	cortao_uint packedData = 0u;
	
	cortao_float skyBoxDepth = cortao_float(params.depthScale < 0.0); //Handles both standard and inverted depth
	if(depth != skyBoxDepth) {
		
		//Calculate the linear depth
		#if CORTAO_PERSPECTIVE_PROJECTION
			cortao_float linearDepth = 1.0 / cortao_fma(depth, params.depthScale, params.depthOffset);
		#else
			cortao_float linearDepth = cortao_fma(depth, params.depthScale, params.depthOffset);
		#endif
		
		cortao_float3 normal = cortao_loadNormal(cortao_int2(pixelCoords)); 
		
		//Pack a spheremap encoded normal
		cortao_uint seed = cortao_hash(cortao_seed(pixelCoords) + params.randomSeed);
		cortao_float2 dither = cortao_float2(cortao_unpack16(seed)) * (1.0 / cortao_float(0xFFFFu));
		cortao_uint mask = (1 << CORTAO_PACKED_NORMAL_BITS) - 1;
		cortao_uint packedNormal = cortao_encodeNormal(normal, dither);
		
		//Merge the linear depth and the packed normal
		packedData = (cortao_float_to_uint(linearDepth) & ~mask) | (packedNormal & mask);
	}
	
	cortao_writePackedData(cortao_int2(pixelCoords), 0, packedData);

	cortao_unroll for(cortao_int mipLevel = 1; mipLevel < 8; mipLevel++) {

		cortao_uint2 nextCoords = pixelCoords >> 1u;
		
		cortao_uint2 dither = cortao_uint2(params.randomSeed, params.randomSeed) >> cortao_uint2(mipLevel*2, mipLevel*2 + 1); 
		
		cortao_bool wrongPixel = cortao_bool(((pixelCoords.x ^ nextCoords.y ^ dither.x) | (pixelCoords.y ^ nextCoords.x ^ dither.y)) & 0x1u);

		pixelCoords = nextCoords;
		resolution = max(resolution >> 1u, 1u);

		if(any(cortao_bool4(mipLevel >= params.mipCount, wrongPixel, pixelCoords.x >= resolution.x, pixelCoords.y >= resolution.y))) {
			return;
		}
		
		cortao_writePackedData(cortao_int2(pixelCoords), mipLevel, packedData);
	}
	
}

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
