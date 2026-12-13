#version 460
#extension GL_EXT_ray_query : require

// Detroit RT sun shadows (research builds only, DETROIT_RT_POC; Dec 2). Fills DGI's contact-shadow mask (1 = the
// sun reaches the pixel) by tracing one ray per pixel toward the sun in the RT scene, in place of Bend's
// screen-space march; DGI's contact apply pass then darkens only the sun's share of the pixel and only where the
// game's own sun shadow map lets the sun in (adapter_runtime.cpp RecordContactShadows).
//
// Source: NVIDIA Kickstart RT shaders/DirectLightingCache/Shadows_rt.hlsli (read Dec 2): one ray per pixel per
// frame toward a directional light, the direction jittered within the light's angular extent, flags FORCE_OPAQUE
// + ACCEPT_FIRST_HIT_AND_END_SEARCH, tMax unlimited, a surface turned away from the light (N.L <= 0) is not traced;
// they denoise with NRD SIGMA (we have none: the apply pass softens the mask over 3x3 pixels, DLSS/FSR does the
// rest). Ours: the direction is a uniform cone of the sun's angular diameter (RtPocShadowAngle, the real sun
// 0.53 deg); the ray start and near gaps are RTAO's (3 mm + 2 mm per metre along the normal; hits closer than
// 2 cm on static scenery, 10 cm on moving objects, a frame behind, are not trusted).
//
// The axis probe (ours; the author asked to probe the game for the inputs): this pass's view space (the contact
// shadows': x right, y up, z into the screen) and the RT scene's view space differ by axis signs that are not
// certain. On every 8th frame the pass also traces all 4 candidate conversions and counts how often each agrees
// with the game's own sun shadow map on pixels facing the sun where that map is clearly lit or shadowed; rt_poc
// picks the best one (5-s line "RT shadows:").
//
// SPDX-License-Identifier: MIT

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

// Set 0: DGI's contact-shadow set (adapter_shaders.hpp ContactBindings).
layout(set = 0, binding = 0) uniform sampler2D DepthTexture;  // the game's depth; texelFetch only
layout(set = 0, binding = 1, r32f) uniform writeonly image2D MaskOut;
// Must match contact::Constants in contact_state.hpp (std140, 880 bytes).
layout(set = 0, binding = 2, std140) uniform ContactParams {
  vec4 light_coordinate;
  vec4 depth_values;
  vec4 shadow_values;
  ivec4 info;  // dispatch count, shadow debug, width, height
  ivec4 dispatches[8];
  vec4 apply;
  vec4 sun;     // direction to the sun: x right, y up, z into the screen
  vec4 camera;  // tan_half_fov_x, tan_half_fov_y, near, depth_c
  vec4 shadow_info;  // cascades bound, static map bound, static fade start, sun-to-sky ratio
  vec4 normal_info;
  vec4 cascade_splits[2];
  mat4 cascade_matrices[8];
  mat4 static_matrix;
}
u;
layout(set = 0, binding = 5) uniform sampler2D ShadowCascades;
layout(set = 0, binding = 6) uniform sampler2D ShadowStatic;
// The game's normals captured at the SSR pass (R32_UINT; a 1x1 stand-in when none: u.normal_info.x = 0).
layout(set = 0, binding = 7) uniform usampler2D GameNormals;
// RT part (adapter_runtime.cpp kContactRtFrameOffset): rows 0-2 + info written when the game submits (this view
// -> the traced scene's view, rt_poc TakeSceneForPass), then the pass's own words.
layout(set = 0, binding = 8, std140) uniform RtShadowFrame {
  vec4 row0;
  vec4 row1;
  vec4 row2;
  uvec4 info;     // x = 1: valid; z = 1: the scene is this frame's (Dec 12 2026); w = 1: remembered copies placed with the exact view (item 32)
  vec4 params;    // cos of the sun cone's half angle, ray length (m), near gap static (m), near gap moving (m)
  uvec4 control;  // conversion in use (0-3), probe this frame (0/1), frame index, 1 = depth-built normals only
}
rt;
// Counters (cumulative; the CPU takes differences): per conversion v: [2v] agree, [2v + 1] tested; 8 pixels
// traced, 9 RT shadow, 10 RT shadow where the game's map says sun, 11 RT sun where the map says shadow (10 and 11
// on probe frames over the tested pixels of the conversion in use); normals (Dec 2, pixels with depth): 12 the
// game's flagged normal, 13 its unflagged normal (agrees with the depth-built one), 14 depth-built (the unflagged
// game normal disagreed), 15 depth-built (no game normal), 16 / 17 flagged / unflagged game normals within 45 deg
// of the depth-built one; what blocked the ray (Dec 8 2026, the conversion in use): 18 a static object's front face,
// 19 a static back face from 0.75 m, 20 a moving object, 21 a remembered copy; 22 pixels on a moving object (own limbs
// skipped up to kOwnLimbsM); 23 spare.
layout(set = 0, binding = 9, std430) buffer RtShadowStats { uint stats[]; };

// Set 1: the RT scene (rt_poc.cpp: top level).
layout(set = 1, binding = 0) uniform accelerationStructureEXT RtScene;

const uint kCounters = 24u;
shared uint group_counts[kCounters];

// ---- From detroit_contact_apply (the same view space and the game's shadow-map lookup) -------------------------
vec3 ViewPosition(ivec2 pixel, ivec2 size) {
  const float depth = texelFetch(DepthTexture, clamp(pixel, ivec2(0), size - 1), 0).r;
  const float z = u.camera.z / max(depth + u.camera.w, 1e-12);
  const vec2 uv = (vec2(pixel) + 0.5) / vec2(size);
  const vec2 xy = vec2((2.0 * uv.x - 1.0) * u.camera.x, (2.0 * uv.y - 1.0) * u.camera.y);
  return vec3(xy * z, z);  // x right, y up, z into the screen
}

vec3 RebuiltNormal(ivec2 pixel, ivec2 size) {
  const vec3 p = ViewPosition(pixel, size);
  const vec3 pl = ViewPosition(pixel + ivec2(-1, 0), size);
  const vec3 pr = ViewPosition(pixel + ivec2(1, 0), size);
  const vec3 pt = ViewPosition(pixel + ivec2(0, -1), size);
  const vec3 pb = ViewPosition(pixel + ivec2(0, 1), size);
  const vec3 dx = abs(pr.z - p.z) < abs(pl.z - p.z) ? pr - p : p - pl;
  const vec3 dy = abs(pb.z - p.z) < abs(pt.z - p.z) ? pb - p : p - pt;
  vec3 n = normalize(cross(dx, dy));
  if (dot(n, p) > 0.0) n = -n;
  return n;
}

float SampleShadowMap(sampler2D map, vec3 coord) {
  const vec2 size = vec2(textureSize(map, 0));
  float lit = 0.0;
  for (int i = 0; i < 4; ++i) {
    const vec2 offset = vec2((i & 1) != 0 ? 0.5 : -0.5, (i & 2) != 0 ? 0.5 : -0.5);
    const vec2 texel = coord.xy * size + offset - 0.5;
    const vec2 base = floor(texel);
    const vec2 f = texel - base;
    const vec4 stored = textureGather(map, (base + 1.0) / size, 0);
    const vec4 l = step(stored, vec4(coord.z));
    lit += mix(mix(l.w, l.z, f.x), mix(l.x, l.y, f.x), f.y);
  }
  return lit * 0.25;
}

float ShadowMapTest(sampler2D map, mat4 m, vec3 position, vec3 normal, vec3 to_sun) {
  const float map_per_unit = length(vec3(m[0][0], m[1][0], m[2][0]));
  const float texel = 1.0 / max(map_per_unit * float(textureSize(map, 0).x), 1e-6);
  const vec4 clip = m * vec4(position + (normal * 1.5 + to_sun) * texel, 1.0);
  if (!(abs(clip.w) > 1e-6)) return 1.0;
  const vec3 coord = clip.xyz / clip.w;
  if (any(isnan(coord)) || any(lessThan(coord, vec3(0.0))) || any(greaterThan(coord, vec3(1.0)))) return -1.0;
  return SampleShadowMap(map, coord);
}

// The game's sun shadow map at this point: 1 lit, 0 shadow, -1 outside the maps (unknown).
float GameSunVisibility(vec3 p, vec3 n) {
  if (u.shadow_info.x < 0.5) return -1.0;
  int cascade = 0;
  for (int k = 1; k <= 6; ++k) cascade += p.z > u.cascade_splits[k >> 2][k & 3] ? 1 : 0;
  const vec3 position = vec3(p.xy, -p.z);
  const vec3 normal = vec3(n.xy, -n.z);
  const vec3 to_sun = vec3(u.sun.xy, -u.sun.z);
  return ShadowMapTest(ShadowCascades, u.cascade_matrices[cascade], position, normal, to_sun);
}

// The game's normal at this pixel in this pass's view space (detroit_contact_apply LoadGameNormal: x right, y up,
// z into the screen). 0 none (not bound, empty word, not finite), 1 flagged (the game's SSR surfaces), 2 unflagged.
uint LoadGameNormal(ivec2 pixel, ivec2 size, out vec3 normal) {
  normal = vec3(0.0);
  if (u.normal_info.x < 0.5) return 0u;
  const ivec2 normal_size = textureSize(GameNormals, 0);
  const ivec2 texel = clamp(ivec2((vec2(pixel) + 0.5) / vec2(size) * vec2(normal_size)), ivec2(0), normal_size - 1);
  const uint word = texelFetch(GameNormals, texel, 0).r;
  if (word == 0u) return 0u;
  const vec3 v = vec3(vec2(float(word & 32767u), float((word >> 15u) & 32767u))
                          * (3.0518509447574615478515625e-05 * 3.55539989471435546875)
                          - 1.777699947357177734375,
                      1.0);
  const float k = 2.0 / dot(v, v);
  normal = normalize(vec3(v.x * k, v.y * k, -(k - 1.0)));
  if (any(isnan(normal)) || any(isinf(normal))) return 0u;
  return (word & 0xC0000000u) != 0u ? 1u : 2u;
}

// ---- Ours -------------------------------------------------------------------------------------------------------
uint HilbertIndex(uint pos_x, uint pos_y) {
  const uint kHilbertWidth = 64u;
  uint index = 0u;
  for (uint level = kHilbertWidth / 2u; level > 0u; level /= 2u) {
    const uint region_x = (pos_x & level) > 0u ? 1u : 0u;
    const uint region_y = (pos_y & level) > 0u ? 1u : 0u;
    index += level * level * ((3u * region_x) ^ region_y);
    if (region_y == 0u) {
      if (region_x == 1u) {
        pos_x = (kHilbertWidth - 1u) - pos_x;
        pos_y = (kHilbertWidth - 1u) - pos_y;
      }
      const uint temp = pos_x;
      pos_x = pos_y;
      pos_y = temp;
    }
  }
  return index;
}

vec2 SpatioTemporalNoise(uvec2 pixel, uint temporal_index) {
  uint index = HilbertIndex(pixel.x % 64u, pixel.y % 64u);
  index += 288u * (temporal_index % 64u);
  return fract(0.5 + float(index) * vec2(0.75487766624669276005, 0.5698402909980532659114));
}

void Basis(vec3 n, out vec3 t, out vec3 b) {
  const float s = n.z >= 0.0 ? 1.0 : -1.0;
  const float a = -1.0 / (s + n.z);
  const float c = n.x * n.y * a;
  t = vec3(1.0 + s * n.x * n.x * a, s * c, -s * n.x);
  b = vec3(c, s + n.y * n.y * a, -n.y);
}

// Conversion v from this pass's view space to the RT scene's view space of this frame (axis signs):
// 0 (x, y, -z) = the game's view space (the camera looks down -z), our best guess; 1 (x, -y, -z); 2 (x, y, z);
// 3 (x, -y, z).
vec3 Axes(uint v) { return vec3(1.0, (v & 1u) != 0u ? -1.0 : 1.0, (v & 2u) != 0u ? 1.0 : -1.0); }

// 1 = the sun reaches p (this pass's view space) through the RT scene with conversion v; 0 = blocked.
// count: add to the blocker counters (18-22; the conversion in use only, not the probe's other three).
float TraceSun(vec3 p, vec3 n, vec3 to_sun, uint v, vec2 noise, bool count) {
  const vec3 f = Axes(v);
  const mat3 turn = transpose(mat3(rt.row0.xyz, rt.row1.xyz, rt.row2.xyz));
  const vec3 move = vec3(rt.row0.w, rt.row1.w, rt.row2.w);
  const vec3 ps = turn * (p * f) + move;
  const vec3 ns = normalize(turn * (n * f));
  const vec3 ls = normalize(turn * (to_sun * f));
  const vec3 origin = ps + ns * (0.003 + 0.002 * length(p));
  // Uniform cone around the sun of the sun's angular diameter.
  vec3 t;
  vec3 b;
  Basis(ls, t, b);
  const float cos_theta = mix(1.0, rt.params.x, noise.x);
  const float sin_theta = sqrt(max(1.0 - cos_theta * cos_theta, 0.0));
  const float phi = 6.28318530718 * noise.y;
  const vec3 dir = normalize(t * (cos(phi) * sin_theta) + b * (sin(phi) * sin_theta) + ls * cos_theta);
  const float length_m = max(rt.params.y, 1.0);
  rayQueryEXT q;
  // Masks 0x10 / 0x20 (rt_poc.cpp kMaskOpaque*): static / moving objects that are not alpha-tested. Leaves, hair
  // and fences are solid in the RT scene (no texture lookups), so they are left to the game's shadow map, which
  // lets the sun through their gaps (Dec 2 test 1: solid leaves shadowed nearly everything under the trees).
  // Dec 7 2026 (the author's shots 23:27-23:28: whole ground triangles dark, white lines along their edges): the RT copy of the
  // ground can sit a little above the ground the game drew (another level of detail), so a ray starting on the drawn
  // ground left the RT ground through its back face and counted as shadowed. Back faces are now left out for the first
  // kBackFaceSkipM (culled in hardware, as RT AO's rays since Dec 5); every front face, and back faces further on (an
  // awning's underside), still block the sun.
  const float kBackFaceSkipM = 0.75;
  // Dec 7 2026 late (the author's shots 23:38: thin dark lines along the ground's triangle edges): the RT ground's facets can
  // stand up to a centimetre or so off the drawn (smooth-shaded) ground, more far away (coarser level of detail). A ray
  // leaving at a grazing angle stays within that gap for gap / sin(angle) metres and hit the next facet's front face.
  // The first hits are skipped for that distance (capped at 25 cm, so objects standing on the ground still shadow it).
  const float kFacetGapM = 0.01 + 0.004 * length(p);
  const float grazing_near = min(kFacetGapM / max(dot(ns, ls), 0.1), 0.25);
  rayQueryInitializeEXT(q, RtScene,
                        gl_RayFlagsOpaqueEXT | gl_RayFlagsTerminateOnFirstHitEXT | gl_RayFlagsCullBackFacingTrianglesEXT,
                        0x10u, origin, max(rt.params.z, grazing_near), dir, length_m);
  while (rayQueryProceedEXT(q)) {
  }
  if (rayQueryGetIntersectionTypeEXT(q, true) == gl_RayQueryCommittedIntersectionTriangleEXT) {
    if (count) atomicAdd(group_counts[18], 1u);
    return 0.0;
  }
  if (length_m > kBackFaceSkipM) {
    rayQueryEXT qb;
    rayQueryInitializeEXT(qb, RtScene, gl_RayFlagsOpaqueEXT | gl_RayFlagsTerminateOnFirstHitEXT, 0x10u, origin,
                          max(rt.params.z, kBackFaceSkipM), dir, length_m);
    while (rayQueryProceedEXT(qb)) {
    }
    if (rayQueryGetIntersectionTypeEXT(qb, true) == gl_RayQueryCommittedIntersectionTriangleEXT) {
      if (count) atomicAdd(group_counts[19], 1u);
      return 0.0;
    }
  }
  // Moving objects are a frame behind in the RT scene. Dec 8 2026 (the author: blotches on the back of Connor's jacket while
  // walking, mark 3 at 23:50:55): a ray leaving his jacket met last frame's copy of his own body from the inside and
  // counted as shadow. Back faces are skipped (as RT AO's rays since Dec 5): a copy of the start surface is left through
  // its back face; another object (or another limb) is met on its front face and still shadows.
  // Dec 8 2026 (the author: smaller blotches still on his back): his own arms' frame-old copies are met on their front faces.
  // A pixel on a moving object (a short probe back through the surface finds a moving copy within 10 cm: he moves ~5 cm a frame) skips moving
  // hits closer than kOwnLimbsM; the game's own shadow map still gives a character's self-shadowing.
  // Dec 12 2026 (root cause D, band-aid item 31): the scene is this frame's (rt.info.z = 1; rt_poc TakeSceneForPass) on
  // 100 % of frames in the final test, so moving objects are current: a hit on them near the start is real (an arm
  // shadowing the body), and neither gap applies: moving objects take the static objects' near rule (the facet gap).
  // Test builds' "sunscene=0" (the last scene) brings both gaps back.
  const bool scene_current = rt.info.z == 1u;
  const float kOwnLimbsM = 0.35;
  float moving_near = scene_current ? max(rt.params.z, grazing_near) : rt.params.w;
  if (!scene_current) {
    rayQueryEXT qp;
    rayQueryInitializeEXT(qp, RtScene, gl_RayFlagsOpaqueEXT | gl_RayFlagsTerminateOnFirstHitEXT, 0x20u,
                          ps + ns * 0.10, 0.0, -ns, 0.20);
    while (rayQueryProceedEXT(qp)) {
    }
    if (rayQueryGetIntersectionTypeEXT(qp, true) == gl_RayQueryCommittedIntersectionTriangleEXT) {
      moving_near = max(moving_near, kOwnLimbsM);
      if (count) atomicAdd(group_counts[22], 1u);
    }
  }
  rayQueryEXT qm;
  rayQueryInitializeEXT(qm, RtScene,
                        gl_RayFlagsOpaqueEXT | gl_RayFlagsTerminateOnFirstHitEXT | gl_RayFlagsCullBackFacingTrianglesEXT,
                        0x20u, origin, moving_near, dir, length_m);
  while (rayQueryProceedEXT(qm)) {
  }
  if (rayQueryGetIntersectionTypeEXT(qm, true) == gl_RayQueryCommittedIntersectionTriangleEXT) {
    if (count) {
      atomicAdd(group_counts[20], 1u);
      // Word 23 (Dec 12 2026): moving hits closer than the old gaps (35 cm, or the moving near gap) with this frame's
      // scene: the shadows the gaps used to drop (an arm on the body).
      if (scene_current && rayQueryGetIntersectionTEXT(qm, true) < max(kOwnLimbsM, rt.params.w)) {
        atomicAdd(group_counts[23], 1u);
      }
    }
    return 0.0;
  }
  // Remembered copies of solid meshes (mask 0x80, Dec 7 2026; the author: "shadows disappear and reappear depending on the
  // direction the camera is pointing"): the game draws only what the camera sees, so a tree behind the camera was not
  // in the scene and cast no shadow. Hits from 25 cm on only: a remembered copy can sit a few cm off its object (another
  // level of detail, a camera error), and must not shadow that object's own surface.
  // Dec 12 2026 (band-aid item 32, root cause C): copies placed with the game's exact view (rt.info.w = 1) sit where
  // their objects are drawn, so they start at the normal static gap like any static object.
  rayQueryEXT qg;
  rayQueryInitializeEXT(qg, RtScene, gl_RayFlagsOpaqueEXT | gl_RayFlagsTerminateOnFirstHitEXT, 0x80u, origin,
                        rt.info.w == 1u ? rt.params.z : max(rt.params.z, 0.25), dir, length_m);
  while (rayQueryProceedEXT(qg)) {
  }
  if (rayQueryGetIntersectionTypeEXT(qg, true) == gl_RayQueryCommittedIntersectionTriangleEXT) {
    if (count) atomicAdd(group_counts[21], 1u);
    return 0.0;
  }
  return 1.0;
}

void main() {
  const uint local = gl_LocalInvocationIndex;
  if (local < kCounters) group_counts[local] = 0u;
  memoryBarrierShared();
  barrier();

  const ivec2 pixel = ivec2(gl_GlobalInvocationID.xy);
  const ivec2 size = u.info.zw;
  const bool inside = all(lessThan(pixel, size));
  if (inside) {
    float mask = 1.0;
    const float depth = texelFetch(DepthTexture, pixel, 0).r;
    if (depth > 0.0 && rt.info.x == 1u) {
      const vec3 p = ViewPosition(pixel, size);
      // Normals (the author, Dec 2: the game's first, depth-built ones only as a fallback). Flagged words are the game's
      // SSR surfaces. The game's cubemap pass decodes every pixel's normal that has a specular colour without the
      // flags, so unflagged words hold normals too; this pass cannot see the specular colour, so an unflagged one is
      // used where it roughly agrees with the depth-built normal (dot > 0.3, as DGI's contact apply does), else the
      // depth-built one.
      const vec3 surface = RebuiltNormal(pixel, size);
      vec3 game;
      const uint kind = rt.control.w == 0u ? LoadGameNormal(pixel, size, game) : 0u;
      vec3 n = surface;
      if (kind != 0u) {
        const vec3 view = normalize(-p);
        game = normalize(game - 2.0 * min(dot(game, view), 0.0) * view);  // face the camera (as SSGI)
        const float agree = dot(game, surface);
        if (kind == 1u) {
          n = game;
          atomicAdd(group_counts[12], 1u);
          if (agree > 0.7071) atomicAdd(group_counts[16], 1u);
        } else if (agree > 0.3) {
          n = game;
          atomicAdd(group_counts[13], 1u);
          if (agree > 0.7071) atomicAdd(group_counts[17], 1u);
        } else {
          atomicAdd(group_counts[14], 1u);
        }
      } else {
        atomicAdd(group_counts[15], 1u);
      }
      const vec3 to_sun = normalize(u.sun.xyz);
      const float n_dot_l = dot(n, to_sun);
      if (n_dot_l > 0.0 && !any(isnan(p)) && !any(isnan(n))) {
        const vec2 noise = SpatioTemporalNoise(uvec2(pixel), rt.control.z);
        const uint chosen = min(rt.control.x, 3u);
        mask = TraceSun(p, n, to_sun, chosen, noise, true);
        atomicAdd(group_counts[8], 1u);
        if (mask < 0.5) atomicAdd(group_counts[9], 1u);
        if (rt.control.y == 1u && n_dot_l > 0.25) {
          const float game = GameSunVisibility(p, n);
          if (game >= 0.0 && (game < 0.1 || game > 0.9)) {
            const bool game_lit = game > 0.5;
            for (uint v = 0u; v < 4u; ++v) {
              const float rt_v = v == chosen ? mask : TraceSun(p, n, to_sun, v, noise, false);
              const bool rt_lit = rt_v > 0.5;
              if (rt_lit == game_lit) atomicAdd(group_counts[2u * v], 1u);
              atomicAdd(group_counts[2u * v + 1u], 1u);
            }
            if (mask < 0.5 && game_lit) atomicAdd(group_counts[10], 1u);
            if (mask > 0.5 && !game_lit) atomicAdd(group_counts[11], 1u);
          }
        }
      }
    }
    imageStore(MaskOut, pixel, vec4(mask));
  }
  memoryBarrierShared();
  barrier();
  if (local < kCounters) {
    const uint count = group_counts[local];
    if (count != 0u && local < uint(stats.length())) atomicAdd(stats[local], count);
  }
}
