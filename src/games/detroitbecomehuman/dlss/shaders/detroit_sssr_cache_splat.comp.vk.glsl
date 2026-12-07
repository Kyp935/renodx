#version 450

// Detroit SSSR reflection cache - splat the current frame.
//
// Every depth pixel of the SSR input (the same lit colour and depth the trace
// reads, through the game's still-bound set 0) becomes a cache-space position
// and is offered to the texel of its direction from the camera: the nearest
// surface goes to layer 1, the nearest one clearly behind it to layer 2.
//
// SPDX-License-Identifier: MIT

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;
layout(constant_id = 0) const int kMode = 0;

struct sCB {
  mat4 _mProjection[2];
  mat4 _mPrevProjection[2];
  mat4 _mInvProjection[2];
  mat4 _mInvPrevProjection[2];
  mat4 _mVsPosToPrevVsPos[2];
  mat4 _mVsPosToPrevCsPos[2];
  vec4 _vProjSetup;
  vec4 _vInputViewportScaleBias;
  vec2 _vInputViewportInvScale;
  ivec2 _iInputViewportOrigin;
  ivec2 _iInputViewportSize;
  vec2 _fInputTexelSize;
  uvec2 _uiOutputViewportSize;
  vec2 _fOutputViewportInverseSize;
};
layout(set = 0, binding = 52, std140) uniform stc_CONSTANT_BUFFER_BLOCK_0 {
  sCB CB0;
} cbuf;
#define CB cbuf.CB0

layout(set = 0, binding = 0) uniform sampler2D ColorSampler;
layout(set = 0, binding = 2) uniform sampler2D DepthSampler;

// Must match sssr::Constants in sssr_state.hpp (std140, 208 bytes; trailing members may be omitted).
layout(set = 1, binding = 3, std140) uniform SssrParams {
  vec4 trace;     // x: thickness, y: max iterations, z: rays per pixel, w: debug view
  vec4 extra;     // x: top hi-Z level, y: intensity, z: split x, w: unused
  mat4 inv_view;  // view -> cache space
  mat4 view;      // cache space -> view
  vec4 cache;     // x: enabled, y: intensity, z: max age (frames), w: reset
  vec4 cache2;    // x: resolution, y: layers (1 or 2)
} sp;

// Octahedral mapping of a cache-space direction to [0,1]^2.
vec2 OctEncode(vec3 n) {
  n /= (abs(n.x) + abs(n.y) + abs(n.z));
  vec2 p = n.xy;
  if (n.z < 0.0) {
    p = (1.0 - abs(n.yx)) * vec2(n.x >= 0.0 ? 1.0 : -1.0, n.y >= 0.0 ? 1.0 : -1.0);
  }
  return p * 0.5 + 0.5;
}

ivec2 CacheTexel(vec3 dir, int resolution) {
  return clamp(ivec2(OctEncode(dir) * float(resolution)), ivec2(0), ivec2(resolution - 1));
}

// Layer 2 only takes surfaces clearly behind layer 1 (a different object, not
// the same surface seen from a slightly different place).
bool BehindLayer1(float distance_ws, float layer1_distance) {
  return distance_ws > layer1_distance * 1.04 + 0.1;
}

layout(set = 1, binding = 4, rgba16f) uniform writeonly image2DArray CacheColor;
layout(set = 1, binding = 5, rgba32f) uniform writeonly image2DArray CachePosition;
layout(set = 1, binding = 8, r32ui) uniform uimage2DArray CacheKey;

// Pass modes (specialization constant 0):
//   0: layer 1 key  - nearest distance per texel (atomic min)
//   1: layer 2 key  - nearest distance clearly behind layer 1
//   2: resolve      - the candidates that won write colour + position
void Emit(vec3 position, vec4 colour, int resolution, int layers) {
  const vec3 offset = position - sp.inv_view[3].xyz;
  const float distance_ws = length(offset);
  if (!(distance_ws > 1.0e-3) || isinf(distance_ws)) return;
  const ivec2 texel = CacheTexel(offset / distance_ws, resolution);
  const uint key = floatBitsToUint(distance_ws);
  if (kMode == 0) {
    imageAtomicMin(CacheKey, ivec3(texel, 0), key);
  } else if (kMode == 1) {
    if (layers < 2) return;
    const float layer1 = uintBitsToFloat(imageLoad(CacheKey, ivec3(texel, 0)).x);
    if (BehindLayer1(distance_ws, layer1)) imageAtomicMin(CacheKey, ivec3(texel, 1), key);
  } else {
    if (imageLoad(CacheKey, ivec3(texel, 0)).x == key) {
      imageStore(CacheColor, ivec3(texel, 0), colour);
      imageStore(CachePosition, ivec3(texel, 0), vec4(position, 1.0));
    } else if (layers >= 2 && imageLoad(CacheKey, ivec3(texel, 1)).x == key) {
      imageStore(CacheColor, ivec3(texel, 1), colour);
      imageStore(CachePosition, ivec3(texel, 1), vec4(position, 1.0));
    }
  }
}


// Colours stored in the cache must be finite and fit half float (rgba16f):
// one NaN or Inf reaching the reflection output breaks the game's exposure.
vec3 SafeColour(vec3 c) {
  if (any(isnan(c)) || any(isinf(c))) return vec3(0.0);
  return clamp(c, vec3(0.0), vec3(60000.0));
}

void main() {
  const ivec2 pix = ivec2(gl_GlobalInvocationID.xy);
  if (any(greaterThanEqual(uvec2(pix), CB._uiOutputViewportSize))) return;
  if (any(greaterThanEqual(pix, textureSize(DepthSampler, 0)))) return;
  const float depth = texelFetch(DepthSampler, pix, 0).x;
  if (!(depth > 0.0)) return;  // sky: nothing to store

  // Same reconstruction as the trace (corner convention, P = view_ray / depth).
  const vec2 uv = vec2(pix) * CB._fOutputViewportInverseSize;
  const vec3 view_ray = (CB._mInvProjection[0] * vec4(uv * 2.0 - 1.0, 0.0, 1.0)).xyz;
  const vec3 view_pos = view_ray * (1.0 / depth);
  const vec3 position = (sp.inv_view * vec4(view_pos, 1.0)).xyz;

  vec4 colour = vec4(0.0);  // age 0
  if (kMode == 2) {
    const vec2 colour_uv = vec2(
        fma(uv.x, CB._vInputViewportScaleBias.x, CB._vInputViewportScaleBias.z),
        fma(uv.y, CB._vInputViewportScaleBias.y, CB._vInputViewportScaleBias.w));
    colour.rgb = SafeColour(textureLod(ColorSampler, colour_uv, 0.0).xyz);
  }
  const int layers = min(int(sp.cache2.y + 0.5), imageSize(CacheKey).z);
  Emit(position, colour, imageSize(CacheKey).x, layers);
}
