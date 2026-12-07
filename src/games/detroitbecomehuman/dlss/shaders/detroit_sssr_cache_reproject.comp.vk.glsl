#version 450

// Detroit SSSR reflection cache - carry last frame's texels over (gather).
//
// Each texel of the new cache looks up the old cache in its own direction and
// takes the surfaces it finds there (nearest for layer 1, the nearest clearly
// behind it for layer 2). The old cache is addressed by direction from the old
// camera position, so the lookup walks a few fixed-point steps (guess the
// distance, look up the old direction of that point, take its distance).
// Gathering, unlike pushing each old texel to its new spot, leaves no holes and
// loses no samples when the camera moves, so off-screen data does not wear away.
// Surfaces that fall on screen are checked against this frame's depth:
//   - something nearer now covers them  -> kept (hidden, layer 2 material)
//   - the screen shows them (same depth) -> dropped, the splat refreshes them
//   - the screen shows something farther, or sky -> dropped as stale
// Texels are kept until the max age (cache.z, huge = unlimited).
//
// Mode 3 ("carry", one cache layer only): the gather runs once and writes every texel of
// this frame's cache directly (its key, colour and position, or empty), instead of a clear
// pass plus the gather twice (mode 0 for the keys, mode 2 for the winners). Each texel only
// ever takes its own gather result, so this gives the same cache: the splat that follows
// still replaces a texel wherever the screen shows something nearer (its key wins the
// atomic minimum, and its resolve then overwrites the colour and position).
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

layout(set = 0, binding = 2) uniform sampler2D DepthSampler;

// Must match sssr::Constants in sssr_state.hpp (std140, 208 bytes; trailing members may be omitted).
layout(set = 1, binding = 3, std140) uniform SssrParams {
  vec4 trace;     // x: thickness, y: max iterations, z: rays per pixel, w: debug view
  vec4 extra;     // x: top hi-Z level, y: intensity, z: split x, w: unused
  mat4 inv_view;  // view -> cache space
  mat4 view;      // cache space -> view
  vec4 cache;     // x: enabled, y: intensity, z: max age (frames), w: reset
  vec4 cache2;    // x: resolution, y: layers (1 or 2)
  vec4 prev_centre;  // xyz: last frame's camera position in cache space
} sp;

// Inverse of OctEncode: [0,1]^2 -> unit direction.
vec3 OctDecode(vec2 uv) {
  const vec2 p = uv * 2.0 - 1.0;
  vec3 n = vec3(p, 1.0 - abs(p.x) - abs(p.y));
  const float t = max(-n.z, 0.0);
  n.x += n.x >= 0.0 ? -t : t;
  n.y += n.y >= 0.0 ? -t : t;
  return normalize(n);
}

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
layout(set = 1, binding = 6, rgba16f) uniform readonly image2DArray PrevColor;
layout(set = 1, binding = 7, rgba32f) uniform readonly image2DArray PrevPosition;
layout(set = 1, binding = 8, r32ui) uniform uimage2DArray CacheKey;

// Pass modes (specialization constant 0):
//   0: layer 1 key  - nearest distance per texel (atomic min)
//   1: layer 2 key  - nearest distance clearly behind layer 1
//   2: resolve      - the candidates that won write colour + position
//   3: carry        - one layer: write key, colour and position directly (see the top)
void EmitAt(ivec2 texel, vec3 position, vec4 colour, int layers) {
  const float distance_ws = length(position - sp.inv_view[3].xyz);
  if (!(distance_ws > 1.0e-3) || isinf(distance_ws)) return;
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

// Mode 3: this texel of this frame's cache (layer 0) gets the carried surface, or empty.
// The key is the same distance bits EmitAt would use, so the splat compares against it.
void StoreCarry(ivec2 texel, bool found, vec3 position, vec4 colour) {
  float distance_ws = 0.0;
  if (found) {
    distance_ws = length(position - sp.inv_view[3].xyz);
    found = distance_ws > 1.0e-3 && !isinf(distance_ws);
  }
  if (found) {
    imageStore(CacheKey, ivec3(texel, 0), uvec4(floatBitsToUint(distance_ws)));
    imageStore(CacheColor, ivec3(texel, 0), colour);
    imageStore(CachePosition, ivec3(texel, 0), vec4(position, 1.0));
  } else {
    imageStore(CacheKey, ivec3(texel, 0), uvec4(0xFFFFFFFFu));
    imageStore(CacheColor, ivec3(texel, 0), vec4(0.0));
    imageStore(CachePosition, ivec3(texel, 0), vec4(0.0, 0.0, 0.0, -1.0));  // w <= 0: empty
  }
}

// True if the texel should survive into this frame.
bool KeepTexel(vec3 position) {
  const vec3 view_pos = (sp.view * vec4(position, 1.0)).xyz;
  if (!(view_pos.z < 0.0)) return true;  // behind the camera: off screen
  const vec4 clip = CB._mProjection[0] * vec4(view_pos, 1.0);
  if (!(clip.w > 0.0)) return true;
  const vec2 uv = (clip.xy / clip.w) * 0.5 + 0.5;
  if (any(lessThan(uv, vec2(0.0))) || any(greaterThanEqual(uv, vec2(1.0)))) return true;  // off screen
  const ivec2 size = min(ivec2(CB._uiOutputViewportSize), textureSize(DepthSampler, 0));
  const ivec2 pix = clamp(ivec2(uv * vec2(size)), ivec2(0), size - 1);
  const float depth = texelFetch(DepthSampler, pix, 0).x;
  if (!(depth > 0.0)) return false;  // sky there now: nothing at that spot any more
  // Current surface at that pixel (same reconstruction as the trace and splat).
  const vec2 pix_uv = vec2(pix) * CB._fOutputViewportInverseSize;
  const vec3 view_ray = (CB._mInvProjection[0] * vec4(pix_uv * 2.0 - 1.0, 0.0, 1.0)).xyz;
  const float surface_z = (view_ray * (1.0 / depth)).z;
  // Hidden behind the current surface (z is negative in front: farther = more negative)?
  return view_pos.z < surface_z * 1.03 - 0.05;
}


// Colours stored in the cache must be finite and fit half float (rgba16f):
// one NaN or Inf reaching the reflection output breaks the game's exposure.
vec3 SafeColour(vec3 c) {
  if (any(isnan(c)) || any(isinf(c))) return vec3(0.0);
  return clamp(c, vec3(0.0), vec3(60000.0));
}

void main() {
  const ivec2 texel = ivec2(gl_GlobalInvocationID.xy);
  const ivec3 prev_size = imageSize(PrevPosition);
  const int resolution = imageSize(CacheKey).x;
  if (any(greaterThanEqual(texel, ivec2(resolution)))) return;
  if (prev_size.x != resolution) {
    if (kMode == 3) StoreCarry(texel, false, vec3(0.0), vec4(0.0));
    return;
  }
  const int layers = min(int(sp.cache2.y + 0.5), min(prev_size.z, imageSize(CacheKey).z));
  const vec3 centre = sp.inv_view[3].xyz;
  const vec3 old_centre = sp.prev_centre.xyz;
  const vec3 dir = OctDecode((vec2(texel) + 0.5) / float(resolution));

  // Seed: the old surface in the same direction (exact if the camera did not move).
  ivec2 old_texel = CacheTexel(dir, resolution);
  vec4 seed = imageLoad(PrevPosition, ivec3(old_texel, 0));
  if (!(seed.w > 0.0) && layers > 1) seed = imageLoad(PrevPosition, ivec3(old_texel, 1));
  if (!(seed.w > 0.0)) {
    const ivec2 offsets[4] = ivec2[](ivec2(1, 0), ivec2(-1, 0), ivec2(0, 1), ivec2(0, -1));
    for (int i = 0; i < 4 && !(seed.w > 0.0); ++i) {
      const ivec2 n = clamp(old_texel + offsets[i], ivec2(0), ivec2(resolution - 1));
      seed = imageLoad(PrevPosition, ivec3(n, 0));
    }
  }
  if (!(seed.w > 0.0)) {  // nothing stored around this direction
    if (kMode == 3) StoreCarry(texel, false, vec3(0.0), vec4(0.0));
    return;
  }
  // Follow the parallax: where in the old cache is the point at that distance?
  float t = length(seed.xyz - centre);
  for (int i = 0; i < 3; ++i) {
    const vec3 offset = centre + dir * t - old_centre;
    const float len = length(offset);
    if (!(len > 1.0e-3)) break;
    old_texel = CacheTexel(offset / len, resolution);
    const vec4 p = imageLoad(PrevPosition, ivec3(old_texel, 0));
    if (!(p.w > 0.0)) break;
    t = length(p.xyz - centre);
  }

  // Candidates: old texels around that spot (both layers) whose surface lies in
  // this texel's direction (within about 1.5 texels).
  const float max_angle = 1.5 * 6.2831853 / float(resolution);
  const float min_cos = cos(max_angle);
  vec4 near_pos = vec4(0.0);
  vec4 near_col = vec4(0.0);
  float near_dist = 3.402823466e+38;
  // Collected so the second layer can be chosen once the nearest is known.
  vec4 cand_pos[18];
  vec4 cand_col[18];
  float cand_dist[18];
  int count = 0;
  for (int dy = -1; dy <= 1; ++dy) {
    for (int dx = -1; dx <= 1; ++dx) {
      const ivec2 n = old_texel + ivec2(dx, dy);
      if (any(lessThan(n, ivec2(0))) || any(greaterThanEqual(n, ivec2(resolution)))) continue;
      for (int layer = 0; layer < layers; ++layer) {
        const vec4 p = imageLoad(PrevPosition, ivec3(n, layer));
        if (!(p.w > 0.0)) continue;
        const vec3 v = p.xyz - centre;
        const float d = length(v);
        if (!(d > 1.0e-3) || dot(v / d, dir) < min_cos) continue;
        vec4 c = imageLoad(PrevColor, ivec3(n, layer));
        if (any(isnan(c.rgb)) || any(isinf(c.rgb))) continue;
        c.rgb = SafeColour(c.rgb);
        c.a += 1.0;  // age in frames (fp16: stops counting near 2048, fine for "unlimited")
        if (c.a > sp.cache.z) continue;
        if (!KeepTexel(p.xyz)) continue;
        cand_pos[count] = p;
        cand_col[count] = c;
        cand_dist[count] = d;
        ++count;
        if (d < near_dist) {
          near_dist = d;
          near_pos = p;
          near_col = c;
        }
      }
    }
  }
  if (kMode == 3) {
    StoreCarry(texel, count > 0, near_pos.xyz, near_col);
    return;
  }
  if (count == 0) return;
  EmitAt(texel, near_pos.xyz, near_col, layers);
  if (layers < 2) return;
  // Layer 2: the nearest candidate clearly behind the nearest one.
  float behind_dist = 3.402823466e+38;
  int behind = -1;
  for (int i = 0; i < count; ++i) {
    if (BehindLayer1(cand_dist[i], near_dist) && cand_dist[i] < behind_dist) {
      behind_dist = cand_dist[i];
      behind = i;
    }
  }
  if (behind >= 0) EmitAt(texel, cand_pos[behind].xyz, cand_col[behind], layers);
}
