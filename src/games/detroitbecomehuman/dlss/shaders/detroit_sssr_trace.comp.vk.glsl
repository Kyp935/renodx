#version 450
#extension GL_KHR_shader_subgroup_ballot : require

// Detroit SSSR - hierarchical screen-space reflection trace.
//
// Drop-in replacement for the game's SSR ray-march compute shader (CRC
// 0xBDD97306). It reads the game's own descriptor set 0 (same bindings, same
// constant buffer) and fills the same two outputs, so every later pass keeps
// working unchanged. Only the ray/surface intersection differs: the game's
// 48-step linear march is replaced by a traversal of the hi-Z depth pyramid.
//
// The hierarchical traversal (hi-Z cell stepping, initial advance, surface-plane
// clamp) follows AMD FidelityFX SSSR, Copyright (c) 2021 Advanced Micro Devices,
// Inc., MIT License (https://github.com/GPUOpen-Effects/FidelityFX-SSSR),
// adapted to Detroit's inverted depth range.
// Pixel mapping, normal/roughness decode, GGX ray generation, reflection-colour
// sampling, reprojection vectors and output packing mirror the game's shader.
//
// SPDX-License-Identifier: MIT

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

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
  float _fNearPlaneZ;
  float _fMaxDistance;
  int _iEnableSSR;
  float _fPowSSRRoughness;
  float _fMinExposure;
  int _iFrameIndex;
  ivec2 _iMousePos;
  ivec4 _iScaleNeo4k;
  float _fFarPlaneZ;
  int _iTopFringe;
  int _iTopFringeTransitionDist;
  float _fInvTopFringeTransitionDist;
  int _iSideFringe;
  int _iSideFringeTransitionDist;
  float _fInvSideFringeTransitionDist;
  int _iVisualizeFringe;
  int _iHandleMotion;
  int _iDisplaySSROnly;
  int _iDisplaySSRAlpha;
  float _fBlurFactor;
  int _iAllowOriginJitter;
  int _iAllowGGXJitter;
  float _fBlendReflectedScreenTop_Scale;
  float _fBlendReflectedScreenTop_Bias;
  float _fHaltonX_GGX;
  float _fHaltonY_GGX;
  float _fHaltonX_JitterStart;
  int _iCheckerBoarded;
  float _fUpscalingFactor;
  float _fUpscalingInvFactor;
  uint _uEyeIndex;
  float _fRaySizeFactor;
  float _fCoderTest0;
  float _fCoderTest1;
  float _fCoderTest2;
  float _fCoderTest3;
};

layout(set = 0, binding = 52, std140) uniform stc_CONSTANT_BUFFER_BLOCK_0 {
  sCB CB0;
} cbuf;

layout(set = 0, binding = 0) uniform sampler2D ColorSampler;
layout(set = 0, binding = 1) uniform usampler2D NormalSSRSampler;
layout(set = 0, binding = 2) uniform sampler2D DepthSampler;
layout(set = 0, binding = 3) uniform sampler2D SpecularColor;
layout(set = 0, binding = 5) uniform sampler3D BlueNoiseMultiRaysGGXSampler;
layout(set = 0, binding = 10) uniform sampler2D BaseMotionVectors;
layout(set = 0, binding = 16, rgba16f) uniform writeonly image2D ReflectedColor;
layout(set = 0, binding = 17, rg16f) uniform writeonly image2D ReflectionMotionVectorTex;

// Private hi-Z pyramid: level k here is depth level k + 1 (level 0 is the
// game's depth image itself).
layout(set = 1, binding = 2) uniform sampler2D HiZ;

// Must match sssr::Constants in sssr_state.hpp (std140, 240 bytes; trailing members may be omitted).
layout(set = 1, binding = 3, std140) uniform SssrParams {
  vec4 trace;  // x: relative thickness, y: max traversal iterations, z: rays per pixel, w: debug view
  vec4 extra;  // x: top hi-Z level index, y: reflection intensity, z: split x in pixels (0 = full), w: reflect unflagged pixels (0 off, 1 on, 2 on and use the cache there)
  mat4 inv_view;  // view -> cache space
  mat4 view;      // cache space -> view
  vec4 cache;     // x: enabled, y: intensity, z: max age (frames, huge = unlimited), w: reset
  vec4 cache2;    // x: resolution, y: layers (1 or 2), z: sharp read (nearest texel), w: flags (bit 0 roughness shortcuts, bit 1 one cache lookup per pixel)
  vec4 prev_centre;  // xyz: cache passes only; w: unflagged pixels trace one ray (1) or Rays Per Pixel (0)
  vec4 denoise;   // x: write the denoiser guide (0/1); y-w: used by detroit_sssr_denoise
  vec4 denoise2;  // x: guide normals in cache space (1) or view space (0); y-w: denoiser only
} sp;

// Reflection cache (written this frame by the cache passes before the trace):
// an octahedral map of directions around the camera, in cache space. Layer 0
// holds the nearest surface per direction, layer 1 (if present) the nearest
// one clearly behind it. rgb = colour, a = age in frames; position xyz =
// cache-space position of the stored surface, w <= 0 = empty.
layout(set = 1, binding = 4, rgba16f) uniform readonly image2DArray CacheColor;
layout(set = 1, binding = 5, rgba32f) uniform readonly image2DArray CachePosition;

// Reflection denoiser guide (read by detroit_sssr_denoise at the game's SSR
// temporal pass): normal + roughness, and linear depth (0 = no reflecting
// surface). A 1x1 stand-in is bound while the denoiser is off.
layout(set = 1, binding = 9, rgba16f) uniform writeonly image2D DenoiseGuide;
layout(set = 1, binding = 10, r32f) uniform writeonly image2D DenoiseDepth;

#define CB cbuf.CB0

const float kFloatMax = 3.402823466e+38;
const uint kFlagMask = 0xC0000000u;

// ---- Normal decode (30-bit stereographic, as written by the game) ----------
vec3 DecodeNormal(uint word) {
  const vec3 v = vec3(
      vec2(float((word >> 0u) & 32767u) * 3.0518509447574615478515625e-05,
           float((word >> 15u) & 32767u) * 3.0518509447574615478515625e-05)
              * 3.55539989471435546875
          - 1.777699947357177734375,
      1.0);
  const float k = 2.0 / dot(v, v);
  return vec3(v.xy * k, k - 1.0);
}

uint SelectNormalWord(uvec4 g) {
  if ((g.w & kFlagMask) != 0u) return g.w;
  if ((g.x & kFlagMask) != 0u) return g.x;
  if ((g.y & kFlagMask) != 0u) return g.y;
  return g.z;
}

// An unflagged pixel's own normal word, in the same order (0 = none written).
uint UnflaggedNormalWord(uvec4 g) {
  if (g.w != 0u) return g.w;
  if (g.x != 0u) return g.x;
  if (g.y != 0u) return g.y;
  return g.z;
}

// ---- GGX ray generation (blue noise, up to 10 retries below the surface) ---
void GenerateRay(ivec2 pix, int slice, vec3 N, float roughness, vec3 view_ray,
                 out vec3 H, out vec3 R) {
  ivec2 offset = ivec2(0);
  H = N;
  R = reflect(normalize(view_ray), N);
  for (int i = 0; i < 10; ++i) {
    const vec4 noise = texelFetch(
        BlueNoiseMultiRaysGGXSampler,
        ivec3((pix.x + offset.x) & 31, (pix.y + offset.y) & 31, slice), 0);
    const float u2 = mix(0.0500000007450580596923828125, 0.949999988079071044921875,
                         fract(noise.y + CB._fHaltonY_GGX));
    const float a2 = roughness * roughness;
    const float phi = 6.283185482025146484375
        * mix(0.0500000007450580596923828125, 0.949999988079071044921875,
              fract(noise.x + CB._fHaltonX_GGX));
    float cos_theta = 1.0;
    if (roughness > 0.007000000216066837310791015625) {
      cos_theta = sqrt((1.0 - u2) / (1.0 + (((a2 * a2) - 1.0) * u2)));
    }
    const float sin_theta = sqrt(1.0 - (cos_theta * cos_theta));
    const vec3 up = abs(N.z) < 0.999000012874603271484375 ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0);
    const vec3 T = normalize(cross(up, N));
    H = (T * (sin_theta * cos(phi))) + (cross(N, T) * (sin_theta * sin(phi))) + (N * cos_theta);
    R = reflect(normalize(view_ray), H);
    if (!(dot(R, N) < 0.0)) return;
    offset.x += ((i & 1) != 0) ? -7 : 5;
    offset.y += ((i & 2) != 0) ? 3 : -8;
  }
}

// ---- hi-Z access ------------------------------------------------------------
ivec2 LevelSize(int mip) {
  return mip == 0 ? textureSize(DepthSampler, 0) : textureSize(HiZ, mip - 1);
}

float LoadSurface(ivec2 cell, int mip) {
  const ivec2 size = LevelSize(mip);
  cell = clamp(cell, ivec2(0), size - 1);
  return mip == 0 ? texelFetch(DepthSampler, cell, 0).x : texelFetch(HiZ, cell, mip - 1).x;
}

// Hierarchical traversal of the depth pyramid (FidelityFX SSSR, inverted Z).
// origin/direction are in (uv.xy, depth); returns true on a hit.
// Dec 11 2026 (speed, test word "sssrearly=1", flag bit 2): AMD FidelityFX SSSR's low-occupancy exit. A wave stops
// searching once 4 or fewer of its rays are still marching (non-mirror rays only); a stopped ray is a hit only if it is
// within the thickness of the surface under it (as FFX validates by depth distance), else a miss (reason 3).
bool g_early_exit_ok = false;
const uint kMinTraversalOccupancy = 4u;

bool HierarchicalRaymarch(vec3 origin, vec3 direction, int max_iterations,
                          out vec3 position, out float ray_t, out int iterations,
                          out int exit_reason) {
  exit_reason = 2;  // 0 = hit, 1 = left the ray extent / screen, 2 = ran out of iterations
  const vec3 inv_direction = vec3(
      direction.x != 0.0 ? 1.0 / direction.x : kFloatMax,
      direction.y != 0.0 ? 1.0 / direction.y : kFloatMax,
      direction.z != 0.0 ? 1.0 / direction.z : kFloatMax);
  const int top_mip = int(sp.extra.x + 0.5);  // index of the coarsest level (0 = game depth)
  int mip = 0;
  // A texel of level k covers 2^k texels of the game's depth image (the pyramid sizes round
  // up, so textureSize() of a coarse level is NOT base / 2^k for non-power-of-two images
  // such as 1720x720). Cell addressing and cell boundaries therefore use the virtual
  // resolution base / 2^k; LoadSurface() still clamps to the real level size.
  const vec2 base_resolution = vec2(LevelSize(0));
  vec2 mip_resolution = base_resolution;
  vec2 mip_resolution_inv = 1.0 / mip_resolution;

  // Nudge boundaries so the ray never lands exactly on a cell edge.
  vec2 uv_offset = 0.005 * mip_resolution_inv;
  uv_offset = vec2(direction.x < 0.0 ? -uv_offset.x : uv_offset.x,
                   direction.y < 0.0 ? -uv_offset.y : uv_offset.y);
  const vec2 floor_offset = vec2(direction.x < 0.0 ? 0.0 : 1.0, direction.y < 0.0 ? 0.0 : 1.0);

  // Initial advance to avoid immediate self-intersection.
  {
    const vec2 mip_position = mip_resolution * origin.xy;
    vec2 xy_plane = floor(mip_position) + floor_offset;
    xy_plane = xy_plane * mip_resolution_inv + uv_offset;
    const vec2 t = xy_plane * inv_direction.xy - origin.xy * inv_direction.xy;
    ray_t = min(t.x, t.y);
    position = origin + ray_t * direction;
  }

  int i = 0;
  bool hit = false;
  while (i < max_iterations) {
    if (ray_t > 1.0 || any(lessThan(position.xy, vec2(0.0)))
        || any(greaterThanEqual(position.xy, vec2(1.0)))) {
      exit_reason = 1;
      break;  // left the ray extent or the screen
    }
    if (g_early_exit_ok && subgroupBallotBitCount(subgroupBallot(true)) <= kMinTraversalOccupancy) {
      const float s0 = LoadSurface(ivec2(floor(position.xy * base_resolution)), 0);
      const float pen = (s0 > 0.0 && position.z > 0.0) ? (s0 / position.z - 1.0) : 1.0e9;
      exit_reason = 3;
      if (abs(pen) <= max(sp.trace.x, 1.0e-4)) {
        hit = true;
        exit_reason = 0;
      }
      break;
    }
    const vec2 mip_position = mip_resolution * position.xy;
    const float surface_z = LoadSurface(ivec2(floor(mip_position)), mip);

    // Advance to the next cell boundary, or clamp at the surface plane.
    vec2 xy_plane = floor(mip_position) + floor_offset;
    xy_plane = xy_plane * mip_resolution_inv + uv_offset;
    const vec3 boundary_planes = vec3(xy_plane, surface_z);
    vec3 t = boundary_planes * inv_direction - origin * inv_direction;
    t.z = direction.z < 0.0 ? t.z : kFloatMax;  // only descend towards the surface
    const float t_min = min(min(t.x, t.y), t.z);
    const bool above_surface = surface_z < position.z;  // larger z = closer
    const bool skipped_tile =
        floatBitsToUint(t_min) != floatBitsToUint(t.z) && above_surface;
    ray_t = above_surface ? t_min : ray_t;
    position = origin + ray_t * direction;

    mip = skipped_tile ? min(mip + 1, top_mip) : mip - 1;
    mip_resolution = base_resolution * exp2(-float(max(mip, 0)));
    mip_resolution_inv = 1.0 / mip_resolution;
    ++i;
    if (mip < 0) {
      // Candidate hit: the ray is behind the surface of this depth texel. If it is far behind
      // it (the surface is a foreground object the ray passes behind, e.g. the character
      // seen from the floor next to his legs), treat that object as thin and keep marching
      // past it instead of ending the ray as a miss. A ray that genuinely lands on a surface
      // (small penetration) is a hit as before.
      const float cand_surface = LoadSurface(ivec2(floor(position.xy * base_resolution)), 0);
      const float cand_pen = position.z > 0.0 ? (cand_surface / position.z - 1.0) : 1.0e9;
      if (cand_surface > 0.0 && cand_pen > max(sp.trace.x, 1.0e-4)) {
        mip = 0;
        mip_resolution = base_resolution;
        mip_resolution_inv = 1.0 / mip_resolution;
        const vec2 cell = floor(base_resolution * position.xy);
        const vec2 next_plane = (cell + floor_offset) * mip_resolution_inv + uv_offset;
        const vec2 t_next = next_plane * inv_direction.xy - origin.xy * inv_direction.xy;
        ray_t = max(min(t_next.x, t_next.y), ray_t);
        position = origin + ray_t * direction;
        continue;
      }
      hit = true;
      exit_reason = 0;
      break;
    }
  }
  iterations = i;
  return hit;
}

struct RayResult {
  vec3 color;
  float weight;  // alpha contribution (0 = miss)
  vec2 motion;   // reflection motion vector (1024 = invalid)
  int iterations;
  vec2 hit_px;   // hit position in output-viewport pixels (game's pairing test)
  int reason;    // why the ray ended (debug view 3): see ReasonColour()
  float px_per_rad;  // screen hits: pixels a 1-radian change of direction moves the hit (0 otherwise)
};

// Debug view 3 palette for the first ray of each pixel.
vec3 ReasonColour(int reason) {
  if (reason == 0) return vec3(0.0, 1.0, 0.0);    // green: hit
  if (reason == 1) return vec3(1.0, 1.0, 0.0);    // yellow: ray left the screen / ray extent
  if (reason == 2) return vec3(0.0, 1.0, 1.0);    // cyan: ran out of traversal iterations
  if (reason == 10) return vec3(1.0, 0.0, 1.0);   // magenta: reflected towards the camera
  if (reason == 11) return vec3(0.5, 0.5, 0.5);   // grey: sky at the origin
  if (reason == 12) return vec3(1.0, 0.5, 0.0);   // orange: nothing left to trace in the unit square
  if (reason == 20) return vec3(0.5, 0.0, 1.0);   // purple: rejected as a self hit
  if (reason == 21) return vec3(0.5, 0.25, 0.0);  // brown: hit the sky
  if (reason == 22) return vec3(1.0, 0.4, 0.7);   // pink: hit rejected by the thickness test
  if (reason == 30) return vec3(0.0, 0.0, 0.0);   // black: cache, from this frame's screen
  if (reason == 31) return vec3(0.0, 0.0, 1.0);   // blue: cache, kept from earlier frames
  return vec3(1.0);
}

// ---- Reflection cache lookup -----------------------------------------------
vec2 OctEncode(vec3 n) {
  n /= (abs(n.x) + abs(n.y) + abs(n.z));
  vec2 p = n.xy;
  if (n.z < 0.0) {
    p = (1.0 - abs(n.yx)) * vec2(n.x >= 0.0 ? 1.0 : -1.0, n.y >= 0.0 ? 1.0 : -1.0);
  }
  return p * 0.5 + 0.5;
}

// The camera-direction back-face test below stands in for a surface normal, and
// is wrong for floors, ceilings and other surfaces seen at a grazing angle: a ray
// coming down to the floor on its way to the camera hits the floor's front face
// but still travels "towards the camera". Where the neighbouring cache texels
// form a continuous surface, rebuild its normal from them and test that instead.
// Returns true only when the rebuilt normal says the ray meets the front face.
bool CacheFrontFacing(ivec2 texel, int layer, vec3 position, vec3 dir_ws, vec3 to_camera) {
  const int resolution = int(sp.cache2.x + 0.5);
  const ivec2 hi = ivec2(resolution - 1);
  const vec4 pr = imageLoad(CachePosition, ivec3(clamp(texel + ivec2(1, 0), ivec2(0), hi), layer));
  const vec4 pl = imageLoad(CachePosition, ivec3(clamp(texel - ivec2(1, 0), ivec2(0), hi), layer));
  const vec4 pd = imageLoad(CachePosition, ivec3(clamp(texel + ivec2(0, 1), ivec2(0), hi), layer));
  const vec4 pu = imageLoad(CachePosition, ivec3(clamp(texel - ivec2(0, 1), ivec2(0), hi), layer));
  if (!(pr.w > 0.0 && pl.w > 0.0 && pd.w > 0.0 && pu.w > 0.0)) return false;
  // Neighbours must belong to the same surface (no depth jump).
  const float reach = 0.1 * length(to_camera);
  if (max(max(length(pr.xyz - position), length(pl.xyz - position)),
          max(length(pd.xyz - position), length(pu.xyz - position))) > reach) {
    return false;
  }
  vec3 n = cross(pr.xyz - pl.xyz, pd.xyz - pu.xyz);
  const float n_length = length(n);
  if (!(n_length > 1.0e-8)) return false;
  n /= n_length;
  if (dot(n, to_camera) < 0.0) n = -n;  // every cached surface faced the camera when stored
  return dot(dir_ws, n) < -0.05;
}

// Picks a layer of a texel for the ray. Layers are ordered near to far, and the
// nearest one that lies on the ray (within about a texel) wins: a farther layer
// is only used when the ray really passes behind the nearer surface. (Taking
// simply the closest-to-the-ray layer let rays see through surfaces.) If no
// layer lies on the ray, the closest one is returned; the caller's on-ray
// weighting then decides how much it counts.
// Back-face hits are skipped: every cached surface faced the camera when it was
// stored, so a ray travelling towards the camera can only meet it from behind.
// Without this a close-up (the main menu's face) reflects itself, and because
// the cached colour includes last frame's reflections the loop brightens the
// image every frame until it turns white.
// Returns false if no layer holds a surface in front of the ray origin.
bool BestLayer(ivec2 texel, int layers, vec3 origin_ws, vec3 dir_ws, float min_t,
               out vec4 position, out int layer, out float along, out float miss) {
  bool found = false;
  miss = 3.402823466e+38;
  const vec3 centre = sp.inv_view[3].xyz;
  const float texel_angle = 6.0 / max(sp.cache2.x, 1.0);
  for (int l = 0; l < layers; ++l) {
    const vec4 p = imageLoad(CachePosition, ivec3(texel, l));
    if (!(p.w > 0.0)) continue;
    const float a = dot(p.xyz - origin_ws, dir_ws);
    if (a < min_t) continue;
    const vec3 to_camera = centre - p.xyz;
    if (dot(dir_ws, to_camera) > 0.1 * length(to_camera)
        && !CacheFrontFacing(texel, l, p.xyz, dir_ws, to_camera)) {
      continue;  // back face
    }
    const float m = length(p.xyz - (origin_ws + dir_ws * a));
    const float on_ray_tolerance = length(p.xyz - centre) * texel_angle + 0.03 * a;
    if (m <= on_ray_tolerance) {
      // Nearest surface on the ray: it hides anything stored behind it.
      miss = m;
      position = p;
      layer = l;
      along = a;
      return true;
    }
    if (m < miss) {
      miss = m;
      position = p;
      layer = l;
      along = a;
      found = true;
    }
  }
  return found;
}

// Best surface in the direction: the texel itself, else one of its 4
// neighbours (the splat leaves small gaps where the screen is sparse).
// min_t: surfaces closer than this along the ray are skipped (pass a huge
// negative value to accept any surface, e.g. for the first distance guess).
bool CacheFetch(vec3 dir, int resolution, int layers, vec3 origin_ws, vec3 dir_ws, float min_t,
                out vec4 position, out float along) {
  const ivec2 base = clamp(ivec2(OctEncode(dir) * float(resolution)), ivec2(0), ivec2(resolution - 1));
  const ivec2 offsets[5] = ivec2[](ivec2(0), ivec2(1, 0), ivec2(-1, 0), ivec2(0, 1), ivec2(0, -1));
  for (int i = 0; i < 5; ++i) {
    const ivec2 texel = clamp(base + offsets[i], ivec2(0), ivec2(resolution - 1));
    int layer;
    float miss;
    if (BestLayer(texel, layers, origin_ws, dir_ws, min_t, position, layer, along, miss)) return true;
  }
  return false;
}

// Finds where a ray (cache space) meets the cached surfaces. The cache is addressed
// by direction from the camera, not from the ray origin, so the lookup walks a
// few fixed-point steps: guess a distance t along the ray, look up the direction
// from the camera to that point, project the stored surface back onto the ray.
// Returns the weight (0 = nothing usable) and the hit point.
float CacheTrace(vec3 origin_ws, vec3 dir_ws, float origin_distance, out vec3 colour, out vec3 hit_ws,
                 out float age) {
  colour = vec3(0.0);
  hit_ws = origin_ws;
  age = 0.0;
  const int resolution = int(sp.cache2.x + 0.5);
  const int layers = clamp(int(sp.cache2.y + 0.5), 1, 2);
  if (sp.cache.x < 0.5 || resolution < 2) return 0.0;
  const vec3 centre = sp.inv_view[3].xyz;
  const float min_t = 0.02 * origin_distance + 0.05;

  vec4 position;
  float along;
  // First guess: the surface straight along the ray's direction from the camera
  // (exact for distant surfaces). It only seeds the distance, so it may lie behind
  // the ray origin (rays starting far from the camera, e.g. floor ahead reflecting
  // a nearby ceiling): then start from its distance to the camera instead.
  if (!CacheFetch(dir_ws, resolution, layers, origin_ws, dir_ws, -3.402823466e+38, position, along)) {
    return 0.0;
  }
  float t = along;
  if (t < min_t) t = max(length(position.xyz - centre), min_t);
  for (int i = 0; i < 4; ++i) {
    const vec3 guess = origin_ws + dir_ws * t;
    const vec3 to_guess = guess - centre;
    const float len = length(to_guess);
    if (!(len > 1.0e-3)) return 0.0;
    if (!CacheFetch(to_guess / len, resolution, layers, origin_ws, dir_ws, min_t, position, along)) {
      return 0.0;
    }
    const bool settled = abs(along - t) < 0.01 * t;
    t = along;
    if (settled) break;
  }
  // Final lookup: bilinear blend of the texels around the converged direction,
  // each using its layer closest to the ray, keeping only surfaces that lie on
  // the ray. The share of the footprint that is covered becomes the weight, so
  // where the cache's data ends the reflection fades into the cubemap instead
  // of cutting off, and isolated empty texels are averaged over.
  const vec3 on_ray = origin_ws + dir_ws * t;
  const vec3 to_hit = on_ray - centre;
  const float hit_len = length(to_hit);
  if (!(hit_len > 1.0e-3)) return 0.0;
  const vec2 texel_pos = OctEncode(to_hit / hit_len) * float(resolution) - 0.5;
  const ivec2 nearest = ivec2(floor(texel_pos + 0.5));
  const float texel_size = hit_len * (6.0 / float(resolution));
  const float tolerance = texel_size + 0.03 * t;
  vec3 colour_sum = vec3(0.0);
  vec3 position_sum = vec3(0.0);
  float age_sum = 0.0;
  float weight_sum = 0.0;
  float footprint = 0.0;
  for (int dy = -1; dy <= 1; ++dy) {
    for (int dx = -1; dx <= 1; ++dx) {
      const ivec2 texel = nearest + ivec2(dx, dy);
      const vec2 d = abs(vec2(texel) - texel_pos);
      float tent = max(0.0, 1.0 - d.x) * max(0.0, 1.0 - d.y);  // bilinear
      if (sp.cache2.z > 0.5) tent = (dx == 0 && dy == 0) ? 1.0 : 0.0;  // sharp: nearest texel only
      if (tent <= 0.0) continue;
      footprint += tent;
      if (any(lessThan(texel, ivec2(0))) || any(greaterThanEqual(texel, ivec2(resolution)))) continue;
      vec4 p;
      int layer;
      float a;
      float miss;
      if (!BestLayer(texel, layers, origin_ws, dir_ws, min_t, p, layer, a, miss)) continue;
      const float on_line = 1.0 - smoothstep(0.5 * tolerance, tolerance, miss);
      if (on_line <= 0.0) continue;
      const vec4 c = imageLoad(CacheColor, ivec3(texel, layer));
      if (any(isnan(c.rgb)) || any(isinf(c.rgb))) continue;  // never let a bad texel through
      const float w = tent * on_line;
      colour_sum += c.rgb * w;
      position_sum += p.xyz * w;
      age_sum += c.a * w;
      weight_sum += w;
    }
  }
  if (weight_sum <= 1.0e-4) return 0.0;
  const float coverage = weight_sum / max(footprint, 1.0e-4);
  float weight = smoothstep(0.15, 0.75, coverage);
  const float mean_age = age_sum / weight_sum;
  // Fade out texels near the end of their life.
  const float max_age = max(sp.cache.z, 1.0);
  weight *= 1.0 - smoothstep(0.5 * max_age, max_age, mean_age);
  if (weight <= 0.0) return 0.0;
  colour = colour_sum / weight_sum;
  hit_ws = position_sum / weight_sum;
  age = mean_age;
  return clamp(weight * sp.cache.y, 0.0, 1.0);
}

// Fraction of the user's iteration budget a ray may use. Pixels the game did not flag for
// SSR (Reflect Unflagged Surfaces) use a reduced budget; the game's own pixels keep 1.0.
float g_iteration_scale = 1.0;

RayResult TraceRay(ivec2 pix, int slice, ivec2 noise_pix, vec3 N, float roughness,
                   out vec3 ray_origin, out vec3 ray_dir, out vec3 ray_half) {
  RayResult result;
  result.color = vec3(0.0);
  result.weight = 0.0;
  result.motion = vec2(1024.0);
  g_early_exit_ok = (uint(sp.cache2.w + 0.5) & 4u) != 0u && roughness >= 0.0001;
  result.iterations = 0;
  result.hit_px = vec2(-1.0e4);
  result.reason = 99;
  result.px_per_rad = 0.0;

  const uint eye = CB._uEyeIndex;
  const vec2 uv0 = vec2(pix) * CB._fOutputViewportInverseSize;
  const vec2 ndc0 = uv0 * 2.0 - 1.0;
  const vec3 view_ray = (CB._mInvProjection[eye] * vec4(ndc0, 0.0, 1.0)).xyz;

  vec3 H;
  vec3 R;
  GenerateRay(noise_pix, slice, N, roughness, view_ray, H, R);
  ray_origin = vec3(0.0);
  ray_dir = R;
  ray_half = H;

  const float depth0 = texelFetch(DepthSampler, pix, 0).x;
  if (depth0 <= 0.0) { result.reason = 11; return result; }  // sky
  const vec3 P0 = view_ray * (1.0 / depth0);
  ray_origin = P0;
  if (R.z > 0.0) { result.reason = 10; return result; }  // reflected towards the camera
  const vec3 P1 = P0 + R * CB._fMaxDistance;
  const vec4 clip1 = CB._mProjection[eye] * vec4(P1, 1.0);
  const vec2 ndc1 = clip1.xy / clip1.w;
  const float q0 = -1.0 / P0.z;
  const float q1 = -1.0 / P1.z;
  const vec3 pn0 = P0 * q0;
  const vec3 pn1 = P1 * q1;

  // Cap the screen-space length by roughness (as the game does).
  const vec2 out_size = vec2(CB._uiOutputViewportSize);
  const vec2 s0 = (ndc0 * 0.5 + 0.5) * out_size;
  const vec2 s1 = (ndc1 * 0.5 + 0.5) * out_size;
  const vec2 ds = s1 - s0;
  const float len2 = dot(ds, ds);
  const float max_len =
      (0.5 * mix(1080.0, 480.0, pow(roughness, 0.300000011920928955078125))) * CB._fRaySizeFactor;
  float f = 1.0;
  if (len2 > max_len * max_len) f = max_len * inversesqrt(len2);
  const vec2 ndc_end = mix(ndc0, ndc1, vec2(f));
  const vec3 pn_end = mix(pn0, pn1, vec3(f));
  const float q_end = mix(q0, q1, f);
  const vec2 uv_end = ndc_end * 0.5 + 0.5;

  // Screen-space ray (uv, depth); depth is affine in screen space.
  // The hi-Z traversal is cell based, so the ray must start at the pixel CENTRE: from the
  // pixel corner a ray heading left/up immediately falls into the neighbouring cell and
  // registers a bogus self hit. (The game's own linear march uses the corner convention;
  // the reported hit is shifted back below.)
  const vec2 half_px = 0.5 / vec2(LevelSize(0));
  const vec3 origin = vec3(uv0 + half_px, q0);
  vec3 direction = vec3(uv_end - uv0, q_end - q0);
  // Clip to the unit square so traversal never walks off the pyramid.
  float t_clip = 1.0;
  if (direction.x > 0.0) t_clip = min(t_clip, (1.0 - origin.x) / direction.x);
  if (direction.x < 0.0) t_clip = min(t_clip, (0.0 - origin.x) / direction.x);
  if (direction.y > 0.0) t_clip = min(t_clip, (1.0 - origin.y) / direction.y);
  if (direction.y < 0.0) t_clip = min(t_clip, (0.0 - origin.y) / direction.y);
  if (t_clip <= 0.0) { result.reason = 12; return result; }
  direction *= t_clip;

  vec3 hit_position;
  float hit_t;
  int iterations;
  int traverse_reason;
  const bool found = HierarchicalRaymarch(
      origin, direction, max(int(sp.trace.y * g_iteration_scale + 0.5), 1), hit_position, hit_t, iterations, traverse_reason);
  result.iterations = iterations;
  if (!found) { result.reason = traverse_reason; return result; }

  // Validate the hit: on screen, not a self hit, not sky, within thickness.
  const vec2 hit_uv = max(hit_position.xy - half_px, vec2(0.0));
  if (any(lessThan(hit_uv, vec2(0.0))) || any(greaterThan(hit_uv, vec2(1.0)))) { result.reason = 1; return result; }
  const vec2 depth_size = vec2(LevelSize(0));
  if (all(lessThan(abs(hit_uv - uv0), vec2(2.0) / depth_size))) { result.reason = 20; return result; }
  // The traversal addressed cells with hit_position (pixel-centre convention); hit_uv is shifted
  // back by half a pixel for the colour fetch, so reading the surface at hit_uv would sample the
  // neighbouring texel on half the hits (false hits along silhouettes).
  const float surface = LoadSurface(ivec2(floor(hit_position.xy * depth_size)), 0);
  if (surface <= 0.0) { result.reason = 21; return result; }
  const float penetration = hit_position.z > 0.0 ? (surface / hit_position.z - 1.0) : 1.0e9;
  float confidence = 1.0 - smoothstep(0.0, max(sp.trace.x, 1.0e-4), max(penetration, 0.0));
  confidence *= confidence;
  if (confidence <= 0.0) { result.reason = 22; return result; }

  // Fraction along the roughness-capped ray (what the game's fade uses).
  const float t_game = hit_t * t_clip;
  const vec3 hit_view = mix(pn0, pn_end, vec3(t_game)) * (1.0 / mix(q0, q_end, t_game));

  vec2 colour_uv = vec2(
      fma(hit_uv.x, CB._vInputViewportScaleBias.x, CB._vInputViewportScaleBias.z),
      fma(hit_uv.y, CB._vInputViewportScaleBias.y, CB._vInputViewportScaleBias.w));

  if (CB._iHandleMotion != 0) {
    const vec4 prev_hit = CB._mVsPosToPrevVsPos[eye] * vec4(hit_view, 1.0);
    const vec2 prev_uv = hit_uv - (textureLod(BaseMotionVectors, colour_uv, 0.0).xy
                                   * CB._vInputViewportInvScale);
    const vec2 prev_xy = (CB._mInvPrevProjection[eye]
                          * vec4(prev_uv.x * 2.0 - 1.0, prev_uv.y * 2.0 - 1.0, 0.0, 1.0)).xy
                         * (-prev_hit.z);
    const vec3 prev_normal = (CB._mVsPosToPrevVsPos[eye] * vec4(H, 0.0)).xyz;
    const vec3 prev_origin = (CB._mVsPosToPrevVsPos[eye] * vec4(P0, 1.0)).xyz;
    const vec3 delta = vec3(prev_xy, prev_hit.z) - prev_origin;
    const vec3 mirrored = prev_origin + (delta - (prev_normal * (2.0 * dot(delta, prev_normal))));
    const vec4 prev_clip = CB._mPrevProjection[eye] * vec4(mirrored, 1.0);
    if (prev_clip.w > 0.0) {
      result.motion = uv0 - (((prev_clip.xy * 0.5) / vec2(prev_clip.w)) + vec2(0.5));
    }
  }

  const float mip = clamp(
      log2(float(2u * CB._uiOutputViewportSize.x)
           * (((CB._fBlurFactor * length(hit_view - P0)) * (roughness * roughness))
              / (CB._mProjection[eye] * vec4(hit_view, 1.0)).w)),
      0.0, 10.0);
  vec3 colour = vec3(0.0);
  if (colour_uv.x != -1.0) colour = textureLod(ColorSampler, colour_uv, max(0.0, mip)).xyz;

  const float top_fade = clamp(
      (CB._fBlendReflectedScreenTop_Scale * hit_uv.y) + CB._fBlendReflectedScreenTop_Bias, 0.0, 1.0);
  const float top_fade_sq = top_fade * top_fade;
  // Soft fade towards the left / right / bottom screen edges (the top has its own fade):
  // a hit just inside the edge would otherwise be full strength right next to rays that
  // leave the screen and fall back to the cubemap, giving a hard cut-off.
  const float kEdgeFadeWidth = 0.08;  // fraction of the screen
  const float edge_dist = min(min(hit_uv.x, 1.0 - hit_uv.x), 1.0 - hit_uv.y);
  const float edge_fade = smoothstep(0.0, kEdgeFadeWidth, edge_dist);
  const float alpha = (1.0 - clamp((t_game - 0.60000002384185791015625) * 2.5, 0.0, 1.0))
                      * (top_fade_sq * top_fade_sq) * confidence * edge_fade;
  result.color = colour;
  result.weight = alpha;
  result.hit_px = hit_uv * out_size;
  // A small turn of the ray moves its hit sideways by about angle * travelled distance, which
  // projects to that over the hit's depth times the focal length in pixels.
  result.px_per_rad = length(hit_view - P0) / max(-hit_view.z, 1.0e-4)
                      * 0.5 * abs(CB._mProjection[eye][1][1]) * out_size.y;
  result.reason = 0;
  return result;
}

// Motion vector of a reflection whose (virtual) hit point is hit_view, as the
// game builds it for static geometry: mirror the hit about the surface in the
// previous frame and project that.
vec2 ReflectionMotion(vec2 uv0, vec3 origin_view, vec3 half_view, vec3 hit_view) {
  const uint eye = CB._uEyeIndex;
  const vec3 prev_hit = (CB._mVsPosToPrevVsPos[eye] * vec4(hit_view, 1.0)).xyz;
  const vec3 prev_normal = (CB._mVsPosToPrevVsPos[eye] * vec4(half_view, 0.0)).xyz;
  const vec3 prev_origin = (CB._mVsPosToPrevVsPos[eye] * vec4(origin_view, 1.0)).xyz;
  const vec3 delta = prev_hit - prev_origin;
  const vec3 mirrored = prev_origin + (delta - (prev_normal * (2.0 * dot(delta, prev_normal))));
  const vec4 prev_clip = CB._mPrevProjection[eye] * vec4(mirrored, 1.0);
  if (prev_clip.w <= 0.0) return vec2(1024.0);
  return uv0 - (((prev_clip.xy * 0.5) / vec2(prev_clip.w)) + vec2(0.5));
}

// Screen trace, then the reflection cache for whatever weight the screen did not
// supply (rays leaving the screen, rays towards the camera, distance and edge
// fades). Debug view 5 shows the cache alone.
// Set per pixel in main(): unflagged pixels keep the game's baked cubemap where the screen
// trace misses, unless "Cache On Unflagged Surfaces" is on.
bool g_skip_cache = false;

// "Cache Lookups: Once Per Pixel" (cache2.w bit 1): the first ray of a pixel that needs the
// cache looks it up, and the pixel's other rays reuse that result instead of each walking
// the cache themselves (the lookup is the most memory-heavy part of a ray). Off = every ray
// looks the cache up along its own direction, as before.
bool g_cache_once = false;
bool g_pixel_cache_done = false;
float g_pixel_cache_weight = 0.0;
vec3 g_pixel_cache_colour = vec3(0.0);
vec3 g_pixel_cache_hit_ws = vec3(0.0);
float g_pixel_cache_age = 0.0;

RayResult TraceRayWithCache(ivec2 pix, int slice, ivec2 noise_pix, vec3 N, float roughness) {
  vec3 origin_view;
  vec3 dir_view;
  vec3 half_view;
  RayResult result = TraceRay(pix, slice, noise_pix, N, roughness, origin_view, dir_view, half_view);
  const bool cache_only = int(sp.trace.w + 0.5) == 5;
  if (cache_only) {
    result.weight = 0.0;
    result.color = vec3(0.0);
    result.motion = vec2(1024.0);
    result.hit_px = vec2(-1.0e4);
  }
  if (g_skip_cache || sp.cache.x < 0.5 || result.reason == 11 || result.weight >= 0.999) return result;

  vec3 cache_colour;
  vec3 hit_ws;
  float cache_age;
  float cache_weight;
  if (g_cache_once && g_pixel_cache_done) {
    cache_colour = g_pixel_cache_colour;
    hit_ws = g_pixel_cache_hit_ws;
    cache_age = g_pixel_cache_age;
    cache_weight = g_pixel_cache_weight;
  } else {
    const vec3 origin_ws = (sp.inv_view * vec4(origin_view, 1.0)).xyz;
    const vec3 dir_ws = normalize(mat3(sp.inv_view) * dir_view);
    cache_weight = CacheTrace(origin_ws, dir_ws, length(origin_view), cache_colour, hit_ws, cache_age);
    if (g_cache_once) {
      g_pixel_cache_done = true;
      g_pixel_cache_colour = cache_colour;
      g_pixel_cache_hit_ws = hit_ws;
      g_pixel_cache_age = cache_age;
      g_pixel_cache_weight = cache_weight;
    }
  }
  if (cache_weight <= 0.0) return result;

  const float screen_weight = result.weight;
  const float added = (1.0 - screen_weight) * cache_weight;
  const float total = screen_weight + added;
  result.color = (result.color * screen_weight + cache_colour * added) / total;
  result.weight = total;
  if (screen_weight <= 0.0) {
    // Motion and pairing position come from the cache hit when the screen had none.
    const vec3 hit_view = (sp.view * vec4(hit_ws, 1.0)).xyz;
    const vec2 uv0 = vec2(pix) * CB._fOutputViewportInverseSize;
    if (CB._iHandleMotion != 0) result.motion = ReflectionMotion(uv0, origin_view, half_view, hit_view);
    const vec4 clip = CB._mProjection[CB._uEyeIndex] * vec4(hit_view, 1.0);
    if (clip.w > 0.0) {
      result.hit_px = ((clip.xy / clip.w) * 0.5 + 0.5) * vec2(CB._uiOutputViewportSize);
    }
    result.reason = cache_age >= 0.5 ? 31 : 30;
  }
  return result;
}

// View-space position of a pixel (same convention as TraceRay: P = view_ray / depth).
// Returns false for sky.
bool ViewPositionAt(ivec2 p, out vec3 position) {
  const ivec2 size = ivec2(CB._uiOutputViewportSize);
  p = clamp(p, ivec2(0), size - 1);
  const float d = texelFetch(DepthSampler, p, 0).x;
  position = vec3(0.0);
  if (d <= 0.0) return false;
  const vec2 uv = vec2(p) * CB._fOutputViewportInverseSize;
  const vec3 view_ray = (CB._mInvProjection[CB._uEyeIndex] * vec4(uv * 2.0 - 1.0, 0.0, 1.0)).xyz;
  position = view_ray * (1.0 / d);
  return true;
}

// Normal rebuilt from depth (experimental mode for pixels without a game normal). Uses,
// per axis, the neighbour with the smaller depth step so silhouettes do not bend it, and
// faces the camera. Returns false where it cannot be built (sky or missing neighbours).
bool RebuiltViewNormal(ivec2 p, out vec3 normal) {
  normal = vec3(0.0, 0.0, 1.0);
  vec3 c, l, r, u, d;
  if (!ViewPositionAt(p, c)) return false;
  if (!ViewPositionAt(p + ivec2(-1, 0), l)) l = c;
  if (!ViewPositionAt(p + ivec2(1, 0), r)) r = c;
  if (!ViewPositionAt(p + ivec2(0, -1), u)) u = c;
  if (!ViewPositionAt(p + ivec2(0, 1), d)) d = c;
  const vec3 dx = abs(r.z - c.z) < abs(c.z - l.z) ? (r - c) : (c - l);
  const vec3 dy = abs(d.z - c.z) < abs(c.z - u.z) ? (d - c) : (c - u);
  vec3 n = cross(dx, dy);
  const float len = length(n);
  if (!(len > 1.0e-12)) return false;
  n /= len;
  if (dot(n, c) > 0.0) n = -n;  // face the camera (the origin)
  normal = n;
  return true;
}

// Writes this pixel's denoiser guide (only while the denoiser runs). Normals go
// to cache space when the camera is known, so the denoiser can compare them
// with last frame's even when the camera turns.
void StoreDenoiseGuide(ivec2 thread, ivec2 pix, vec3 normal_view, float roughness, bool surface) {
  if (sp.denoise.x < 0.5 || any(greaterThanEqual(thread, imageSize(DenoiseGuide)))) return;
  float depth = 0.0;
  vec3 position;
  if (surface && ViewPositionAt(pix, position)) depth = abs(position.z);
  vec3 n = normal_view;
  if (sp.denoise2.x > 0.5) n = mat3(sp.inv_view) * n;
  imageStore(DenoiseGuide, thread, vec4(n, roughness));
  imageStore(DenoiseDepth, thread, vec4(depth, 0.0, 0.0, 0.0));
}

void main() {
  const ivec2 thread = ivec2(gl_GlobalInvocationID.xy);
  if (gl_GlobalInvocationID.x >= CB._uiOutputViewportSize.x
      || gl_GlobalInvocationID.y >= CB._uiOutputViewportSize.y) {
    return;
  }

  ivec2 pix = thread;
  if (CB._iCheckerBoarded != 0) {
    pix.x = (thread.x * 2) + ((thread.y ^ CB._iFrameIndex) & 1);
  }
  // Compare mode: the game's own result (already written) stays on the left of the split.
  if (sp.extra.z > 0.0 && float(pix.x) < sp.extra.z) return;
  const ivec2 spec_pix = ivec2((vec2(((pix * ivec2(2)) * CB._iScaleNeo4k.xy) + CB._iInputViewportOrigin)
                                + vec2(0.5)) * CB._fUpscalingFactor);

  // Edge fringe fade (disabled in practice, kept for fidelity).
  float fringe = 1.0;
  if (CB._iSideFringe != 0) {
    fringe = clamp(float(pix.x - CB._iSideFringe) * CB._fInvSideFringeTransitionDist, 0.0, 1.0)
             * (1.0 - clamp(float(uint(pix.x) - ((CB._uiOutputViewportSize.x - uint(CB._iSideFringe))
                                                 - uint(CB._iSideFringeTransitionDist)))
                                * CB._fInvSideFringeTransitionDist, 0.0, 1.0));
  }
  if (CB._iTopFringe != 0) {
    fringe *= clamp(float((CB._uiOutputViewportSize.y - uint(CB._iTopFringe)) - uint(pix.y))
                        * CB._fInvTopFringeTransitionDist, 0.0, 1.0);
  }
  if (CB._iVisualizeFringe != 0) {
    imageStore(ReflectedColor, thread, vec4(fringe, fringe, fringe, 0.0));
    if (CB._iHandleMotion != 0) imageStore(ReflectionMotionVectorTex, thread, vec4(1024.0, 1024.0, 0.0, 0.0));
    StoreDenoiseGuide(thread, pix, vec3(0.0, 0.0, 1.0), 1.0, false);
    return;
  }

  const vec4 specular = texelFetch(SpecularColor, spec_pix, 0);
  bool valid = fringe != 0.0;
  bool unflagged_ok = false;
  vec3 normal = vec3(0.0, 0.0, 1.0);
  float roughness = 1.0;
  if (valid) {
    const uvec4 gathered = textureGather(
        NormalSSRSampler,
        ((vec2(spec_pix) + vec2(0.5)) * (0.5 * CB._fUpscalingInvFactor)) * CB._fInputTexelSize);
    const bool any_flag = (((gathered.x | gathered.y) | gathered.z | gathered.w) & kFlagMask) != 0u;
    if (any_flag) {
      normal = DecodeNormal(SelectNormalWord(gathered));
      roughness = specular.w;
    } else if (sp.extra.w > 0.5 && (specular.x != 0.0 || specular.y != 0.0 || specular.z != 0.0)) {
      // Experimental: a pixel the game did not flag for SSR. Rebuild the normal from
      // depth and use the game's roughness. Pixels without a specular colour (sky,
      // foliage, skin) are skipped: the game gives them no specular reflection at all.
      vec3 rebuilt;
      if (RebuiltViewNormal(pix, rebuilt)) {
        normal = rebuilt;
        // Dec 2 2026 (the author: "should reflections be using normal map information too?"): the game writes its
        // normal-mapped normal for almost every pixel, flagged or not. Where it roughly agrees with the depth-built
        // one (the GI's and contact shadows' rule since the merge: dot > 0.3) it is used, so these reflections get
        // the surface detail (grooves, bumps, grain); elsewhere the depth-built normal stays.
        const uint word = UnflaggedNormalWord(gathered);
        if (word != 0u) {
          const vec3 game_normal = DecodeNormal(word);
          if (!any(isnan(game_normal)) && !any(isinf(game_normal)) && dot(game_normal, rebuilt) > 0.3) {
            normal = normalize(game_normal);
          }
        }
        roughness = specular.w;
        unflagged_ok = true;
      }
    }
    valid = any_flag || unflagged_ok;
    g_skip_cache = unflagged_ok && sp.extra.w < 1.5;
    g_iteration_scale = unflagged_ok ? 0.67 : 1.0;
  }
  const int stage_view = int(sp.trace.w + 0.5);
  if (!valid || CB._iEnableSSR == 0) {
    // Debug view 3 (pixel stage): red = no valid SSR normal at this pixel.
    imageStore(ReflectedColor, thread, stage_view == 3 ? vec4(1.0, 0.0, 0.0, 1.0) : vec4(0.0));
    if (CB._iHandleMotion != 0) imageStore(ReflectionMotionVectorTex, thread, vec4(512.0, 512.0, 0.0, 0.0));
    StoreDenoiseGuide(thread, pix, vec3(0.0, 0.0, 1.0), 1.0, false);
    return;
  }
  if (!unflagged_ok && specular.x == 0.0 && specular.y == 0.0 && specular.z == 0.0) {
    // Debug view 3: blue = zero specular colour.
    imageStore(ReflectedColor, thread, stage_view == 3 ? vec4(0.0, 0.0, 1.0, 1.0) : vec4(0.0));
    if (CB._iHandleMotion != 0) imageStore(ReflectionMotionVectorTex, thread, vec4(1024.0, 1024.0, 0.0, 0.0));
    StoreDenoiseGuide(thread, pix, normal, roughness, true);
    return;
  }
  if (roughness >= 0.8) {
    // Rough enough that the reflection fades out completely (roughness_fade below is 0 from
    // roughness 0.8), so tracing it would be thrown away: write what a traced pixel with zero
    // weight writes (colour and alpha 0, the "written" tag, no pair flag), without the rays.
    // Debug view 3: dark blue = too rough to reflect.
    const vec4 rough_out = stage_view == 3 ? vec4(0.0, 0.0, 0.5, 1.0) : vec4(0.0);
    const uint rough_green = ((packHalf2x16(vec2(rough_out.y, 0.0)) & 65535u) & 65534u) | 1u;
    const uint rough_alpha = (packHalf2x16(vec2(rough_out.w, 0.0)) & 65535u) & 65534u;
    imageStore(ReflectedColor, thread,
               vec4(rough_out.x, unpackHalf2x16(rough_green).x, rough_out.z,
                    unpackHalf2x16(rough_alpha).x));
    if (CB._iHandleMotion != 0) imageStore(ReflectionMotionVectorTex, thread, vec4(1024.0, 1024.0, 0.0, 0.0));
    StoreDenoiseGuide(thread, pix, normal, roughness, true);
    return;
  }

  // At least two rays: the game's bilateral upsample (a later pass) relies on a coherence flag
  // computed from the first two rays; see pair_flag below.
  // Unflagged pixels (Reflect Unflagged Surfaces, "Unflagged Rays" = 1) trace a single ray and
  // count it as both of those two rays: they are mostly rough surfaces the game never gave
  // SSR, where the reflection is blurred and the denoiser / DLSS average the noise over frames,
  // and blocks made only of them (walls, floors) finish in about half the time.
  // Rays Per Pixel 1 does the same on every pixel (until Dec 5 2026 it traced two rays, the same
  // as 2; code review item 23).
  const bool unflagged_one_ray = unflagged_ok && sp.prev_centre.w > 0.5;
  const bool one_ray = unflagged_one_ray || int(sp.trace.z + 0.5) <= 1;
  const int ray_count = one_ray ? 2 : clamp(int(sp.trace.z + 0.5), 2, 16);
  vec3 sum_colour = vec3(0.0);
  float sum_weight = 0.0;
  vec2 motion = vec2(1024.0);
  float best_weight = 0.0;
  int total_iterations = 0;
  // The game sets bit 0 of the reflection alpha when its first two rays both hit within one
  // pixel of each other. The upsample pass blends 75% towards the neighbourhood average for
  // flagged pixels and otherwise picks a min/max sample by pixel parity; never setting the
  // flag leaves broken, line-like reflections on smooth surfaces.
  bool pair_flag = false;
  vec2 first_hit_px = vec2(0.0);
  float first_weight = 0.0;
  int first_reason = 99;
  // Adaptive sampling: pixels whose first rays disagree (some hit, some miss: silhouette
  // edges, where per-pixel noise shows up as saw-teeth) get up to kExtraRays more rays.
  // Unflagged pixels skip the edge refinement: it costs the most where rays disagree.
  // Roughness shortcuts (sp.cache2.w, Reflections "Roughness Shortcuts"):
  //  - rough surfaces search with fewer steps (half the budget from roughness 0.7): their
  //    reflection is blurred and faded, so pixel-exact hits do not show;
  //  - no extra edge rays from roughness 0.4: blurred reflections have no hard edges to smooth;
  //  - on near-mirror surfaces the second ray is skipped when it would land within a pixel of
  //    the first (see below).
  const int trace_flags = int(sp.cache2.w + 0.5);
  const bool shortcuts = (trace_flags & 1) != 0;
  g_cache_once = (trace_flags & 2) != 0;
  if (shortcuts) g_iteration_scale *= mix(1.0, 0.5, smoothstep(0.3, 0.7, roughness));
  const int kExtraRays = (unflagged_ok || (shortcuts && roughness >= 0.4)) ? 0 : 4;
  bool reuse_first = false;
  RayResult first_result;
  const int noise_slices = max(textureSize(BlueNoiseMultiRaysGGXSampler, 0).z, 1);
  int total_rays = ray_count;
  int hit_rays = 0;
  for (int ray = 0; ray < ray_count + kExtraRays; ++ray) {
    if (ray == ray_count) {
      if (hit_rays == 0 || hit_rays == ray_count) break;  // coherent: no refinement needed
      total_rays = ray_count + kExtraRays;
    }
    const int wrap = ray / noise_slices;
    const bool reused = ray == 1 && reuse_first;
    const RayResult r = reused ? first_result
                               : TraceRayWithCache(pix, ray % noise_slices,
                                                   pix + ivec2(13 * wrap, 7 * wrap), normal, roughness);
    if (r.weight > 0.0) ++hit_rays;
    if (ray == 0) {
      first_hit_px = r.hit_px;
      first_weight = r.weight;
      first_reason = r.reason;
      if (one_ray) {
        // Ray 1 repeats ray 0: same colour and weight, and the "rays agree" flag set when it
        // reflects something.
        reuse_first = true;
        first_result = r;
      } else if (shortcuts && ray_count == 2) {
        // GGX sampling turns a ray by at most ~2 * atan(4.36 * roughness^2) from the mirror
        // direction (half-vector samples stay within 5-95 %). Below roughness 0.007 both rays
        // ARE the mirror ray; otherwise, if this ray hit on screen and the second could not
        // land more than a pixel away, the second ray would only repeat it: count this one
        // twice (same colour, weight and "rays agree" flag the two rays would give).
        const float spread = 2.0 * atan(4.36 * roughness * roughness);
        reuse_first = roughness <= 0.007
                      || (r.reason == 0 && r.weight > 0.0 && spread * r.px_per_rad < 1.0);
        first_result = r;
      }
    } else if (ray == 1) {
      const vec2 d = first_hit_px - r.hit_px;
      pair_flag = first_weight != 0.0 && r.weight != 0.0 && dot(d, d) <= 1.0;
    }
    if (!reused) total_iterations += r.iterations;
    sum_colour += r.color * r.weight;
    sum_weight += r.weight;
    if (r.weight > best_weight) {
      best_weight = r.weight;
      motion = r.motion;
    }
  }

  const float inv_weight = sum_weight != 0.0 ? 1.0 / sum_weight : 0.0;
  vec3 colour = sum_colour * inv_weight;
  const float roughness_fade = 1.0 - clamp((roughness - 0.5) * 3.3333332538604736328125, 0.0, 1.0);
  const float alpha = (sum_weight / float(total_rays)) * roughness_fade;
  colour = max(colour, vec3(0.0)) * sp.extra.y;
  // Last line of defence: a NaN/Inf here would poison the game's exposure and
  // turn the whole screen white.
  float safe_alpha = alpha;
  if (any(isnan(colour)) || any(isinf(colour)) || isnan(safe_alpha) || isinf(safe_alpha)) {
    colour = vec3(0.0);
    safe_alpha = 0.0;
  }
  colour = min(colour, vec3(60000.0));

  const int debug_view = int(sp.trace.w + 0.5);
  if (debug_view == 1) {
    colour = vec3(safe_alpha);
  } else if (debug_view == 2) {
    colour = vec3(float(total_iterations) / (float(total_rays) * max(sp.trace.y, 1.0)));
  } else if (debug_view == 3) {
    // Pixel stage: why the first ray ended (see ReasonColour); red / blue come from the early outs.
    colour = ReasonColour(first_reason);
  } else if (debug_view == 4) {
    // Where the first ray landed: red = hit x, green = hit y (0..1 of the screen), blue constant.
    colour = first_weight > 0.0
                 ? vec3(first_hit_px / vec2(CB._uiOutputViewportSize), 0.25)
                 : vec3(0.0);
  }
  const float out_alpha = debug_view == 3 ? 1.0 : safe_alpha;
  if (any(isnan(motion)) || any(isinf(motion))) motion = vec2(1024.0);  // invalid = no reprojection
  const vec4 packed_out = (CB._iDisplaySSRAlpha != 0 ? vec4(out_alpha, out_alpha, out_alpha, out_alpha)
                                                     : vec4(colour, out_alpha))
                          * fringe;
  // The game tags every written pixel in the lowest mantissa bit of green and sets the
  // lowest mantissa bit of alpha for paired (coherent) rays.
  const uint alpha_bits = ((packHalf2x16(vec2(packed_out.w, 0.0)) & 65535u) & 65534u)
                          | (pair_flag ? 1u : 0u);
  const uint green_bits = ((packHalf2x16(vec2(packed_out.y, 0.0)) & 65535u) & 65534u) | 1u;
  imageStore(ReflectedColor, thread,
             vec4(packed_out.x, unpackHalf2x16(green_bits).x, packed_out.z,
                  unpackHalf2x16(alpha_bits).x));
  if (CB._iHandleMotion != 0) imageStore(ReflectionMotionVectorTex, thread, vec4(motion, 0.0, 0.0));
  StoreDenoiseGuide(thread, pix, normal, roughness, true);
}
