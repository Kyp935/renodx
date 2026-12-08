#version 450
// Contact shadows for DGI (Detroit Graphical Improvements).
// Pass 0 clears the shadow mask to "lit" (Bend's dispatches never write the
// pixel under an on-screen light). Pass 1 darkens the lit scene colour before
// DLSS/FSR where the mask is in shadow, or shows a debug view. Only the sun's
// share of a pixel is taken away, and only where the game's own sun shadow map
// says the sun reaches it (no second darkening inside the game's shadows).
//
// SPDX-License-Identifier: MIT

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(constant_id = 0) const int kPass = 0;

// Bindings: see adapter_shaders.hpp ContactBindings.
layout(set = 0, binding = 0) uniform sampler2D DepthTexture;  // the game's depth; texelFetch only
layout(set = 0, binding = 1, r32f) uniform writeonly image2D MaskOut;
// Must match contact::Constants in contact_state.hpp (std140, 1024 bytes).
layout(set = 0, binding = 2, std140) uniform ContactParams {
  vec4 light_coordinate;
  vec4 depth_values;
  vec4 shadow_values;
  ivec4 info;  // dispatch count, shadow debug, width, height
  ivec4 dispatches[8];
  // strength, view (0 normal, 1 mask, 2 darkening, 3 sun visibility), compare split x,
  // raw mask (1: Bend's Edge Mask / Wave Index output, shown unsoftened)
  vec4 apply;
  vec4 sun;     // direction to the sun: x right, y up, z into the screen
  vec4 camera;  // tan_half_fov_x, tan_half_fov_y, near, depth_c
  // cascades bound (0/1), static map bound (0/1), static map fade start, sun-to-sky ratio
  vec4 shadow_info;
  vec4 normal_info;           // game normals bound (0/1)
  vec4 cascade_splits[2];     // _vfCascadeParams[0..7].x
  mat4 cascade_matrices[8];   // game view space -> cascade shadow map
  mat4 static_matrix;         // game view space -> static shadow map
  vec4 lighting_info;         // x: the game's lighting split bound at GameLighting (0/1)
  // Dec 3 2026: x the sun is on this frame, y Micro-Shadows, z Coloured AO Bounce, w Lamp Shadows (0/1 each, already
  // checked against their inputs on the CPU).
  vec4 extras;
  // The game's light list (bindings 17-20): x bound, y a lamp ray's length in pixels, z frame counter, w lamps traced.
  vec4 lights_info;
  mat4 cluster_matrix;   // S_PASS _mClusterProjMatrix (game view space -> cluster clip space)
  uvec4 cluster_dims;    // finest cluster grid: width, height, depth, width x height
  vec4 cluster_params;   // x _fInvNearP, y _fRcpLogZSliceGeomFactor, z counters bound (0/1)
}
u;
// The game's lighting split (Dec 2 2026 evening; Material Colors; albedo_spirv.hpp FindLighting): rgb = the game's
// indirect light (probe GI x albedo, after AO), a = the luminance of its direct light (the light list: the sun, lamps;
// after its shadows and AO), both in its lit colour's units; a < 0 = unknown (skin, metals, unmatched shaders).
// Where known, the sun's share of the pixel is the game's own direct / (direct + indirect), times the sun shadow map
// (the direct light includes lamps): no fixed sun-to-sky ratio, and inside the game's own shadows it is already ~0.
layout(set = 0, binding = 13) uniform sampler2D GameLighting;  // texelFetch only
// Item 5 (Dec 2 2026 evening; lighting_info.z = 1 when both are bound): the game's material info (r = its flags byte /
// 255, g = its scene zone / 255; 0 where its main pass drew nothing) and the sun's entry of its light array (light 0
// of g_cbLightArray0, the sun while its cascaded shadows are on): _uiSceneZoneBits = the zones the sun lights.
layout(set = 0, binding = 14) uniform sampler2D GameInfo;  // texelFetch only
layout(set = 0, binding = 15, std140) uniform SunLight {
  mat4 vs_to_ls;    // _mVsToLs
  vec4 vs_pos;      // _vfVsPos
  vec4 vs_dir;      // _vfVsDir
  uint type;        // _uiType: 2 point, 3 spot, 4 projector, else directional
  uint volumetric;  // _uiVolumetricData
  uint zone_bits;   // _uiSceneZoneBits (bit z = zone z)
}
sun_light;
layout(set = 0, binding = 3) uniform sampler2D MaskIn;  // texelFetch only
layout(set = 0, binding = 4, rgba16f) uniform image2D SceneColorRW;
// The game's sun shadow maps (depth images, read with textureGather) and its
// normals captured at the SSR pass. Stand-ins when the flags above are 0.
layout(set = 0, binding = 5) uniform sampler2D ShadowCascades;
layout(set = 0, binding = 6) uniform sampler2D ShadowStatic;
layout(set = 0, binding = 7) uniform usampler2D GameNormals;  // texelFetch only
// Shadow flicker filter (research builds, Dec 2 pm; detroit_contact_history): the history written this frame (the
// image MaskIn samples while the filter runs). y = the darkening of the last frame at this point (-1: none); this
// pass limits how fast a darkening changes and writes the one it used. Used only while normal_info.w = 1.
layout(set = 0, binding = 11, rgba16f) uniform image2D HistoryRW;
// Dec 3 2026 (Lamp Shadows, Micro-Shadows, Coloured AO Bounce). GameInfo's .b / .a (Material Colors, albedo_spirv.hpp)
// hold the AO factors the game itself applied: .b to its indirect light (1 - AO: the AO visibility), .a to its direct
// light (1 - 0.33 AO in game). Our copy of the game's albedo (rgb; a = 1 where found):
layout(set = 0, binding = 16) uniform sampler2D GameAlbedo;  // texelFetch only
// The game's clustered light list, from this frame's own S_PASS descriptor set (decompiled material shaders: the
// light loop of e.g. 0x0033E637). S_LIGHT0 / S_LIGHT1 exactly as the game declares them (std140, 112 / 128 bytes).
struct GameLight0 {
  mat4 vs_to_ls;    // _mVsToLs
  vec4 vs_pos;      // _vfVsPos (w: the projector's depth scale)
  vec4 vs_dir;      // _vfVsDir (towards the light; w: the distance falloff exponent)
  uint type;        // _uiType: 1 the sun (cascaded shadows), 2 point, 3 spot, 4 projector, else directional
  uint volumetric;  // _uiVolumetricData
  uint zone_bits;   // _uiSceneZoneBits
  float sp_out;     // _fSpHumbraOut_PrCUTranslate
};
struct GameLight1 {
  uvec4 color_flags;   // _uiLightColorIntensity_Flags: x half2 (r, g), y half2 (b, diffuse intensity), z.x half
                       // specular intensity, w flags
  vec4 atlas_scale_bias;
  vec4 atlas_scale_bias_static;
  vec4 linear_z_static;
  vec4 sp_projected_scale;  // _vfSpPrProjectedScale
  uint gobo_trans;
  uint gobo_scale;
  uint gobo_index;
  float penumbra;           // _fPenumbra (point: the near cut-off; projector: half2 edges)
  uint scattering_shadow;
  uint blur_radius;
  uint near_clip_x;         // half2 x2: the near clip plane
  uint near_clip_y;
  float shadow_bias;
  float inv_radius;         // _fInvRadius
  float sp_in;              // _fSpHumbraIn_PrCUScale
  float dummy;
};
layout(set = 0, binding = 17, std140) uniform GameLightArray0 { GameLight0 lights0[512]; };
layout(set = 0, binding = 18, std140) uniform GameLightArray1 { GameLight1 lights1[512]; };
layout(set = 0, binding = 19, std430) readonly buffer GameClusterCells { uvec2 cluster_cells[]; };  // count, first
layout(set = 0, binding = 20, std430) readonly buffer GameClusterIndices { uint cluster_indices[]; };
// The extras' counters (1 pixel in 1024; logged every 10 s by the adapter):
//  0 sampled, 1 with the split, 2 light list read, 3 lights in their cells, 4 cells over the cap, 5 lamp-lit, 6 lamp rays,
//  7 rays blocked, 8 micro-darkened, 9 bounce added, 10 lights skipped by their zones, 11 the sun found in the list,
//  12 skin pixels with their split, 13 ordinary opaque pixels with the material info (flags bit 7), 14 of those with a
//  TAA value below 15 (wet in rain: the Wet Surface Mask's input) (Dec 3).
// Shadows Before Glass (Dec 3; their own sampling, 1 pixel in 32 x 32, whenever the copy is bound): 15 sampled, 16 the
//  passes after the copy added light there (over 2 % of the pixel), 17 they dimmed it (over 2 %), 18 darkened pixels
//  whose added light was kept.
// 19 (extras' sampling, Dec 3): pixels lit by a lamp the game shadows itself (no contact ray for it).
// Glass show-through (Dec 5 2026; 1 pixel in 32 x 32 whenever the counters are bound): 20 sampled, 21 glass lets
// less than 95 % through, 22 less than 5 %, 23 the alpha is not a show-through value (outside 0-1).
layout(set = 0, binding = 21, std430) buffer ExtraStats { uint extra_stats[24]; };
// Shadows Before Glass (Dec 3 2026; glass_copy.hpp; lighting_info.y = 1 when bound): the lit image as it was right before
// the game's transparency pass (solid surfaces only, after its skin scattering, sky and fog). The final colour F holds
// what the later passes (glass, decals, particles, holograms, half-resolution translucency, the game's reflections)
// added to or took from it; only the copy's part is darkened: F - min(P, F) x darkening, per channel.
layout(set = 0, binding = 22) uniform sampler2D OpaqueColor;  // texelFetch only
layout(set = 0, binding = 23) uniform sampler2D GlassLayer;   // texelFetch only; bound when cluster_params.w = 1
const uint kMaxCellLights = 32u;
// (Dec 3 test, The Hostage at 33 % scale: 3 lamps x 16 steps cost 1.6 ms; 2 x 8, jittered every frame, about a third.)
const int kMaxLamps = 2;      // contact::kLampsTraced
const int kLampSteps = 8;     // contact::kLampRaySteps
const float kLampRayPixels = 48.0;  // contact::kLampRayPixels: the longest lamp ray (the Length setting can be shorter)
// Lamp Shadows' smoothing (Dec 3 2026): their darkening is an exponential average over about this many frames (a ray
// that flips every frame swings by ~14 % of its change instead of all of it; a new shadow is three-quarters in after 5
// frames).
const float kLampSmoothFrames = 4.0;
// A darkening may grow by at most this much per frame (ours). Dec 2 ~3:00 pm it was the only limit (fading was free):
// the black flicker mostly stopped, but a frame that wrongly lit an area then took 4 frames to darken again, so the
// same events showed as white flicker ("now im noticing white flickering"). Fading is limited too now, by u.sun.w
// (RtPocShadowFade, 0.25; 1 = free).
const float kDarkeningGrowth = 0.25;
// RT sun smoothing (filter bit 2, Dec 7 2026): the share of this frame's darkening in the blend with last frame's
// (reprojected and depth-tested by the history pass): 0.5 halves the one-ray-per-pixel noise at about one frame of lag.
const float kRtSunBlend = 0.5;

// Detroit's reverse-Z depth: view distance = near / (depth + depth_c); sky = 0.
// Detroit's images are stored bottom-up: row 0 is the bottom of the view.
vec3 ViewPosition(ivec2 pixel, ivec2 size) {
  const float depth = texelFetch(DepthTexture, clamp(pixel, ivec2(0), size - 1), 0).r;
  const float z = u.camera.z / max(depth + u.camera.w, 1e-12);
  const vec2 uv = (vec2(pixel) + 0.5) / vec2(size);
  const vec2 xy = vec2((2.0 * uv.x - 1.0) * u.camera.x, (2.0 * uv.y - 1.0) * u.camera.y);
  return vec3(xy * z, z);  // x right, y up, z into the screen
}

// Normal rebuilt from depth (the nearer of the two neighbours on each axis,
// so silhouettes do not bend it); faces the camera.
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

// The game's normal captured at the SSR pass (30-bit stereographic + 2 flag
// bits), in this pass's view space (x right, y up, z into the screen). The
// SSGI pass decodes the same word with y negated because its view space runs
// top-down; the images are stored bottom-up (see ViewPosition), so y keeps
// its sign here. False where the game wrote none or normals are not bound.
// Unflagged words too (Dec 2 2026, from the RT build: every G-buffer pixel holds the game's normal; the flags only
// mark its SSR surfaces); the caller keeps it only where it roughly agrees with the depth-built normal (dot > 0.3).
bool LoadGameNormal(ivec2 pixel, ivec2 size, out vec3 normal) {
  normal = vec3(0.0);
  if (u.normal_info.x < 0.5) return false;
  const ivec2 normal_size = textureSize(GameNormals, 0);
  const ivec2 texel = clamp(ivec2((vec2(pixel) + 0.5) / vec2(size) * vec2(normal_size)),
                            ivec2(0), normal_size - 1);
  const uint word = texelFetch(GameNormals, texel, 0).r;
  if (word == 0u) return false;
  const vec3 v = vec3(vec2(float(word & 32767u), float((word >> 15u) & 32767u))
                          * (3.0518509447574615478515625e-05 * 3.55539989471435546875)
                          - 1.777699947357177734375,
                      1.0);
  const float k = 2.0 / dot(v, v);
  normal = vec3(v.x * k, v.y * k, -(k - 1.0));
  return !(any(isnan(normal)) || any(isinf(normal)));
}

// One shadow-map test with a 3x3 tent filter (four bilinear 2x2 tests):
// 1 = the sun reaches the point. The cascade's depth row points at the sun,
// so the stored depth nearest the sun is the largest: a point is lit when its
// own depth is at least the stored one.
float SampleShadowMap(sampler2D map, vec3 coord) {
  const vec2 size = vec2(textureSize(map, 0));
  float lit = 0.0;
  for (int i = 0; i < 4; ++i) {
    const vec2 offset = vec2((i & 1) != 0 ? 0.5 : -0.5, (i & 2) != 0 ? 0.5 : -0.5);
    const vec2 texel = coord.xy * size + offset - 0.5;
    const vec2 base = floor(texel);
    const vec2 f = texel - base;
    // Gather order for the 2x2 block from base: (0,1), (1,1), (1,0), (0,0).
    const vec4 stored = textureGather(map, (base + 1.0) / size, 0);
    const vec4 l = step(stored, vec4(coord.z));
    lit += mix(mix(l.w, l.z, f.x), mix(l.x, l.y, f.x), f.y);
  }
  return lit * 0.25;
}

// The game's lookup (fog shader 0x3D110500) for one map; positions in the
// game's view space. The point is moved one shadow-map texel toward the sun
// and 1.5 along the surface normal, so a lit surface never shadows itself.
// Outside the map: 1 (no sun shadow there).
float ShadowMapTest(sampler2D map, mat4 m, vec3 position, vec3 normal, vec3 to_sun) {
  const float map_per_unit = length(vec3(m[0][0], m[1][0], m[2][0]));
  const float texel = 1.0 / max(map_per_unit * float(textureSize(map, 0).x), 1e-6);
  const vec4 clip = m * vec4(position + (normal * 1.5 + to_sun) * texel, 1.0);
  if (!(abs(clip.w) > 1e-6)) return 1.0;
  const vec3 coord = clip.xyz / clip.w;
  if (any(isnan(coord)) || any(lessThan(coord, vec3(0.0)))
      || any(greaterThan(coord, vec3(1.0)))) {
    return 1.0;
  }
  return SampleShadowMap(map, coord);
}

// How much the game's sun shadow maps let the sun reach this point (1 = fully).
// p, n: this pass's view space (z into the screen).
float SunVisibility(vec3 p, vec3 n) {
  // No usable game shadow map this frame (research builds, Dec 2 pm): no darkening. It used to be 1 (the sun reaches
  // everywhere), so the whole mask darkened on top of the game's own shadows for that frame: the author's park picture,
  // "a big shadow popped in for a second on the ground".
  if (u.shadow_info.x < 0.5) return 0.0;
  // Dec 8 2026, the RT sun shadow takeover test (shadow_info.x = 2): the game's materials no longer see their sun
  // shadow maps (they read "lit"), so neither does this pass: the RT mask alone takes the sun away.
  if (u.shadow_info.x > 1.5) return 1.0;
  const float view_distance = p.z;
  // The game's cascade choice: how many of _vfCascadeParams[1..6].x it exceeds.
  int cascade = 0;
  for (int k = 1; k <= 6; ++k) {
    cascade += view_distance > u.cascade_splits[k >> 2][k & 3] ? 1 : 0;
  }
  // Game view space: the camera looks down -z.
  const vec3 position = vec3(p.xy, -p.z);
  const vec3 normal = vec3(n.xy, -n.z);
  const vec3 to_sun = vec3(u.sun.xy, -u.sun.z);
  float visibility =
      ShadowMapTest(ShadowCascades, u.cascade_matrices[cascade], position, normal, to_sun);
  if (u.shadow_info.y > 0.5) {
    // The static (far) map fades in over 5 units, as in the game.
    const float fade = clamp(view_distance - u.shadow_info.z + 5.0, 0.0, 1.0);
    if (fade > 0.0) {
      visibility = mix(visibility,
                       ShadowMapTest(ShadowStatic, u.static_matrix, position, normal, to_sun),
                       fade);
    }
  }
  return visibility;
}

// Bend's mask softened over 3x3 pixels at a similar depth (tent weights): its
// edges are one pixel hard, while the game's own shadows are soft.
float SoftMask(ivec2 pixel, ivec2 size, float depth) {
  float sum = 0.0;
  float weight = 0.0;
  for (int y = -1; y <= 1; ++y) {
    for (int x = -1; x <= 1; ++x) {
      const ivec2 q = clamp(pixel + ivec2(x, y), ivec2(0), size - 1);
      // Reverse-Z depth is about 1 / distance: within 5% = a similar distance.
      const float d = texelFetch(DepthTexture, q, 0).r;
      float w = (x == 0 ? 2.0 : 1.0) * (y == 0 ? 2.0 : 1.0);
      if (abs(d - depth) > 0.05 * depth) w = 0.0;
      sum += w * clamp(texelFetch(MaskIn, q, 0).r, 0.0, 1.0);
      weight += w;
    }
  }
  return weight > 0.0 ? sum / weight : 1.0;
}

// ---- Dec 3 2026: the extras ------------------------------------------------------------------------------------

// Micro-shadows (Brinck & Maximov 2016, "The Technical Art of Uncharted 4"): the share of a light that still reaches
// a point in a crease, saturate(N.L + 2 AO^2 - 1), relative to the game's own flat AO on direct light (direct_factor,
// 1 - 0.33 AO in game), never above 1: a light from the open side keeps what the game gave it.
float MicroShadow(float n_dot_l, float visibility, float direct_factor) {
  const float aperture = 2.0 * visibility * visibility;
  const float micro = clamp(n_dot_l + aperture - 1.0, 0.0, 1.0);
  return min(micro / max(direct_factor, 0.05), 1.0);
}

// One light of the game's list at a point, exactly as its material shaders weigh it (decompiled light loop), without
// its own shadow map and gobo texture: the falloff (point, spot, projector) or 1 (directional), and the direction to
// the light. pg: game view space (the camera looks down -z). False = the light does not reach the point.
bool GameLightAt(uint index, vec3 pg, out float falloff, out vec3 to_light, out float distance_to_light) {
  const uint type = lights0[index].type;
  const vec4 pos = lights0[index].vs_pos;
  const vec4 dir = lights0[index].vs_dir;
  falloff = 0.0;
  to_light = dir.xyz;
  distance_to_light = 1e30;
  if (type == 2u || type == 3u) {
    const vec3 offset = pos.xyz - pg;
    const float d = length(offset);
    if (!(d > 0.0)) return false;
    to_light = offset / d;
    distance_to_light = d;
    float spot = 1.0;
    if (type == 2u) {
      if (d < lights1[index].penumbra) return false;
    } else {
      spot = smoothstep(lights0[index].sp_out, lights1[index].sp_in, dot(to_light, dir.xyz));
      if (spot <= 0.0) return false;
      const vec4 plane = vec4(unpackHalf2x16(lights1[index].near_clip_x), unpackHalf2x16(lights1[index].near_clip_y));
      if (dot(plane, vec4(pg, 1.0)) >= 0.0) return false;
    }
    const float range = clamp(1.0 - pow(d * lights1[index].inv_radius, 4.0), 0.0, 1.0);
    falloff = spot * range * range * pow(max(d, 0.01), -dir.w);
    return falloff > 0.0;
  }
  if (type == 4u) {
    const float d = dot(pos.xyz - pg, dir.xyz);
    mat4 m = lights0[index].vs_to_ls;
    m[0].w = 0.0;
    m[1].w = 0.0;
    m[2].w = 0.0;
    m[3].w = 1.0;
    const vec4 c = m * vec4(pg, 1.0);
    const vec4 scale = lights1[index].sp_projected_scale;
    const vec2 uv = (((c.xy - vec2(0.5)) * 2.0 + scale.zw) * scale.xy) * 0.5 + vec2(0.5);
    const float z = ((c.z + lights0[index].sp_out) * lights1[index].sp_in) * pos.w;
    // (The game: any of uv, z as uint above 1.0's bits = outside [0, 1] or negative.)
    if (any(greaterThan(floatBitsToUint(vec3(uv, z)), uvec3(1065353216u)))) return false;
    const vec4 plane = vec4(unpackHalf2x16(lights1[index].near_clip_x), unpackHalf2x16(lights1[index].near_clip_y));
    if (dot(plane, vec4(uv, z, 1.0)) >= 0.0) return false;
    const vec2 edge = unpackHalf2x16(floatBitsToUint(lights1[index].penumbra));
    const vec2 from_centre = abs(uv - vec2(0.5));
    float fade = 1.0;
    if (from_centre.x > edge.x || from_centre.y > edge.y) {
      const vec2 f = smoothstep(vec2(0.5), edge, from_centre);
      fade = f.x * f.y;
      if (fade <= 0.0) return false;
    }
    const float range = clamp(1.0 - pow(d * lights1[index].inv_radius, 4.0), 0.0, 1.0);
    falloff = fade * range * range * pow(max(d, 0.01), -dir.w);
    to_light = dir.xyz;
    // The distance to the projector's plane (Dec 3 test: unlimited, the ray toward a wall-mounted floor light crossed
    // its own wall and took the light's pool off the floor in front of it).
    distance_to_light = max(d, 0.0);
    return falloff > 0.0;
  }
  falloff = 1.0;  // directional (the sun is type 1)
  return true;
}

// The light's brightness for diffuse shading: luminance of its colour x its diffuse intensity.
float GameLightBrightness(uint index) {
  const vec2 rg = unpackHalf2x16(lights1[index].color_flags.x);
  const vec2 b_intensity = unpackHalf2x16(lights1[index].color_flags.y);
  return max(dot(vec3(rg, b_intensity.x), vec3(0.2126, 0.7152, 0.0722)) * b_intensity.y, 0.0);
}

// Lamp contact shadow: a short ray from the surface toward the light through the depth buffer (the usual screen-space
// contact-shadow march). p, n, l: this pass's view space (z into the screen); l toward the light, max_distance to it.
// 1 = the light reaches the point; blocked near the surface = 0, fading out over the ray's second half.
// smooth_n: the receiver's smooth normal (the game's where known): an occluder must stand out of that tangent plane.
float LampRay(vec3 p, vec3 n, vec3 smooth_n, vec3 l, float max_distance, ivec2 pixel, ivec2 size, out bool traced) {
  traced = false;
  // One pixel's height at this distance; the ray is the Length setting's pixel count long (as Bend's sun rays), but
  // at most kLampRayPixels (Dec 3 2026 morning: with Long, 120 pixels, things standing well in front of a wall, e.g. the
  // Hostage penthouse's planter, counted as touching it; contact shadows are for nearby contact).
  const float pixel_world = 2.0 * p.z * u.camera.y / float(size.y);
  // At most half way to the light (Dec 3 test: lamps set into a wall or fixture, e.g. the floor lights of the Hostage
  // hallway, were "blocked" by their own wall, so the floor right in front of them lost their light).
  const float ray_length = min(min(u.lights_info.y, kLampRayPixels) * pixel_world, max_distance * 0.5);
  if (!(ray_length > 3.0 * pixel_world)) return 1.0;
  traced = true;
  const vec3 start = p + n * (1.5 * pixel_world) + l * pixel_world;
  const float step_length = ray_length / float(kLampSteps);
  // Interleaved gradient noise (Jimenez 2014) over the pixels, the same every frame (Dec 3 2026 morning: turned every
  // frame, as Unreal's contact shadows do, it was noise the upscaler could not average while the camera moved: the author saw
  // the lamp shadows flicker when turning. Bend's sun shadows use no noise and stay steady).
  const vec2 noise_pixel = vec2(pixel);
  const float jitter = fract(52.9829189 * fract(dot(noise_pixel, vec2(0.06711056, 0.00583715))));
  // An occluder is anything in front of the ray by less than this (thicker than nothing, thinner than a wall
  // behind a person standing in front of it).
  const float thickness = 0.25 * ray_length + abs(l.z) * step_length * 2.0;
  // Dec 3 2026 evening (the author's screenshot, Connor's interrogation close-up: dark diagonal stripes on the shirt and
  // collar beside the tie, gone with Lamp Shadows off): at a low angle to the lamp the ray "hit" the shirt itself (the
  // depth buffer's facets of the same smooth surface), and the fixed per-pixel jitter dithered those borderline hits
  // into stripes. Shadow acne. Now a hit counts only as far as the occluder stands out of the receiver's own smooth
  // tangent plane (from the game's smooth normal): only a separate thing (a lapel, a hand, a cup) or a real fold
  // rising steeper than ~11-22 degrees blocks the lamp, and partly (soft) in between, not on/off. Points on the light
  // side of that plane are the only ones that can block it, so a real occluder always passes.
  float blocked = 0.0;
  for (int s = 0; s < kLampSteps; ++s) {
    const float t = (float(s) + jitter) * step_length;
    const vec3 q = start + l * t;
    if (q.z <= u.camera.z) break;
    const vec2 uv = vec2(q.x / (q.z * u.camera.x), q.y / (q.z * u.camera.y)) * 0.5 + 0.5;
    if (any(lessThan(uv, vec2(0.0))) || any(greaterThanEqual(uv, vec2(1.0)))) break;
    const ivec2 q_pixel = ivec2(uv * vec2(size));
    if (q_pixel == pixel) continue;
    const float d = texelFetch(DepthTexture, q_pixel, 0).r;
    if (!(d > 0.0)) continue;  // sky
    const float scene_z = u.camera.z / max(d + u.camera.w, 1e-12);
    const float in_front = q.z - scene_z;
    if (in_front > 0.002 * q.z && in_front < thickness) {
      const vec2 q_ndc = (vec2(q_pixel) + 0.5) / vec2(size) * 2.0 - 1.0;
      const vec3 occluder = vec3(q_ndc * vec2(u.camera.x, u.camera.y) * scene_z, scene_z);
      const vec3 offset = occluder - p;
      const float height = dot(offset, smooth_n);  // above the receiver's tangent plane (toward the light side)
      const float rise = height / max(length(offset), 1e-6);
      const float stands_out = smoothstep(0.2, 0.4, rise)
                               * smoothstep(pixel_world, 2.0 * pixel_world, height);
      blocked = max(blocked, stands_out * (1.0 - smoothstep(0.5, 1.0, t / ray_length)));
      if (blocked > 0.999) break;
    }
  }
  return 1.0 - blocked;
}

void CountExtra(bool sampled, uint slot) {
  if (sampled) atomicAdd(extra_stats[slot], 1u);
}

void main() {
  const ivec2 pixel = ivec2(gl_GlobalInvocationID.xy);
  const ivec2 size = u.info.zw;
  if (any(greaterThanEqual(pixel, size))) return;

  if (kPass == 0) {
    imageStore(MaskOut, pixel, vec4(1.0));
    return;
  }

  // Compare split: left of it the game's own image stays untouched.
  if (u.apply.z > 0.0 && float(pixel.x) < u.apply.z) return;

  const int view = int(u.apply.y + 0.5);
  const vec4 scene = imageLoad(SceneColorRW, pixel);
  // The game's glass show-through (Dec 5 2026, the author: "RT GI is rendering through glass" / "make sure all features handle
  // glass properly"): the game's transparency composite (0x20593E9D, wip\upscaler-2026-12-03) writes
  // Output = glass light + opaque x a, with a (the glass transmittance, 1 = no glass) from its transparency layer. The
  // image this pass reads has alpha 1 everywhere, so the layer itself is copied (glass_copy::TakeLayer; cluster_params.w
  // = 1 when bound). Light our passes add to or take from the solid surfaces is seen through the glass the same way: x a.
  const bool layer_bound = u.cluster_params.w > 0.5;
  const float layer_a =
      layer_bound ? texelFetch(GlassLayer, clamp(pixel, ivec2(0), textureSize(GlassLayer, 0) - 1), 0).a : 1.0;
  const bool alpha_valid = layer_bound && !isnan(layer_a) && layer_a >= 0.0 && layer_a <= 1.001;
  const float show_through = alpha_valid ? clamp(layer_a, 0.0, 1.0) : 1.0;
  {
    // Counter 23: sampled pixels without a usable layer value (no layer bound this frame, or not a 0-1 value).
    const bool alpha_counted = u.cluster_params.z > 0.5 && (pixel.x & 31) == 16 && (pixel.y & 31) == 16;
    CountExtra(alpha_counted, 20u);
    CountExtra(alpha_counted && alpha_valid && layer_a < 0.95, 21u);
    CountExtra(alpha_counted && alpha_valid && layer_a < 0.05, 22u);
    CountExtra(alpha_counted && !alpha_valid, 23u);
  }
  if (view == 7) {
    // RT AO's Black and White AO view (Dec 5 2026; lighting_info.w = 1 when the material info is bound): the AO factor
    // the game applied to this pixel's indirect light (GameInfo .b, where its lighting split is known), white = open,
    // black = fully occluded. The sky and pixels without the factor (skin, unmatched shaders) show white.
    float shown = 1.0;
    if (u.lighting_info.x > 0.5 && u.lighting_info.w > 0.5 && texelFetch(DepthTexture, pixel, 0).r > 0.0) {
      const vec4 split = texelFetch(GameLighting, clamp(pixel, ivec2(0), textureSize(GameLighting, 0) - 1), 0);
      if (split.a >= 0.0 && all(greaterThanEqual(split.rgb, vec3(0.0)))) {
        const vec4 info = texelFetch(GameInfo, clamp(pixel, ivec2(0), textureSize(GameInfo, 0) - 1), 0);
        if (info.a > 0.0) shown = clamp(info.b, 0.0, 1.0);
      }
    }
    imageStore(SceneColorRW, pixel, vec4(vec3(shown), scene.a));
    return;
  }
  const float depth = texelFetch(DepthTexture, pixel, 0).r;
  const bool sky = !(depth > 0.0);
  // (Dec 3 2026: without a sun this frame nothing traced the mask, which stays "lit": no 3x3 softening needed.)
  const float mask = u.apply.w > 0.5   ? clamp(texelFetch(MaskIn, pixel, 0).r, 0.0, 1.0)
                     : sky             ? 1.0
                     : u.extras.x < 0.5 ? 1.0
                                       : SoftMask(pixel, size, depth);

  if (view == 1) {
    imageStore(SceneColorRW, pixel, vec4(vec3(mask), scene.a));
    return;
  }

  float shade = 1.0;
  float visibility = 1.0;
  float darkening = 0.0;  // the share of the pixel's light taken away, before the strength
  int zone_check = 0;     // item 5, for the Sun Visibility view: 0 not checked, 1 the sun lights the zone, 2 it does not
  // Dec 3 2026: the extras (all 0 / off unless their options and inputs are on).
  const bool micro_on = u.extras.y > 0.5;
  const bool bounce_on = u.extras.z > 0.5;
  const bool lamps_on = u.extras.w > 0.5;
  const bool list_on = u.lights_info.x > 0.5;  // the game's light list (Lamp Shadows or Micro-Shadows)
  // (1 pixel in 32 x 32: Dec 3 test, 1 in 8 x 8 with atomics into host memory cost about 1.5 ms.)
  const bool counted = u.cluster_params.z > 0.5 && (micro_on || bounce_on || lamps_on) && (pixel.x & 31) == 0
                       && (pixel.y & 31) == 0;
  vec3 bounce_add = vec3(0.0);  // Coloured AO Bounce: light added (not darkened by the shadows)
  float lamp_light = 0.0;       // the lamps' share of the pixel (Lamp Shadows view)
  float lamp_dark = 0.0;        // the part of it their rays took away
  float micro_dark = 0.0;       // the micro-shadows' darkening (AO view)
  if (!sky && (mask < 0.999 || view == 3 || micro_on || bounce_on || lamps_on)) {
    CountExtra(counted, 0u);
    const vec3 p = ViewPosition(pixel, size);
    const vec3 surface = RebuiltNormal(pixel, size);
    const vec3 to_sun = u.sun.xyz;
    // Bend's mask is unreliable where the surface itself is turned (almost)
    // away from the sun: the depth buffer's own facets shadow it, which shows
    // the triangles of low-poly meshes.
    const float facing = smoothstep(0.02, 0.25, dot(surface, to_sun));
    // The game's own direct share where its lighting split is known (Material Colors).
    float sun_share = -1.0;
    vec4 split = vec4(-1.0);
    if (u.lighting_info.x > 0.5) {
      const ivec2 lighting_size = textureSize(GameLighting, 0);
      split = texelFetch(GameLighting, clamp(pixel, ivec2(0), lighting_size - 1), 0);
    }
    const bool split_known = split.a >= 0.0 && all(greaterThanEqual(split.rgb, vec3(0.0)));
    // The material info (item 5; Dec 3: .b / .a the game's AO factors), read where it can be this pixel's own.
    vec4 info = vec4(0.0);
    if ((u.lighting_info.z > 0.5 || micro_on || bounce_on || list_on) && split_known) {
      info = texelFetch(GameInfo, clamp(pixel, ivec2(0), textureSize(GameInfo, 0) - 1), 0);
    }
    const uint info_flags = uint(info.r * 255.0 + 0.5);
    const uint info_zone = uint(info.g * 255.0 + 0.5);
    const bool ao_known = split_known && info.a > 0.0;  // the game's AO factors were written (Dec 3)
    if (split_known) CountExtra(counted, 1u);
    if (info_flags >= 128u) {
      CountExtra(counted, 13u);
      CountExtra(counted && (info_flags & 15u) < 15u, 14u);
    }
    // Item 5: the sun lights only the scene zones in its _uiSceneZoneBits; a pixel of another zone gets no sun contact
    // shadow. Only where the material info is this pixel's own (the split known: skin pixels keep what was behind
    // them) and the zone list is set (0 = unknown: no change).
    bool sun_zone = true;
    if (u.lighting_info.z > 0.5 && split_known && (sun_light.type < 2u || sun_light.type > 4u)
        && sun_light.zone_bits != 0u) {
      if (info_flags != 0u && info_zone < 32u) {
        sun_zone = ((sun_light.zone_bits >> info_zone) & 1u) != 0u;
        zone_check = sun_zone ? 1 : 2;
      }
    }
    // Shading normal: the game's own (smooth, with normal maps) where it roughly agrees with the surface, else the
    // one rebuilt from depth.
    vec3 shading = surface;
    {
      vec3 game_normal;
      if (LoadGameNormal(pixel, size, game_normal) && dot(game_normal, surface) > 0.3) {
        shading = normalize(game_normal);
      }
    }
    float sun_map = -1.0;  // SunVisibility, computed once when needed
    if (!sun_zone) {
      sun_share = 0.0;
      visibility = 0.0;  // (shown by the Sun Visibility view)
    } else if (split_known) {
      const float indirect = dot(split.rgb, vec3(0.2126, 0.7152, 0.0722));
      // The game's direct light is the sun and its lamps; the mask follows only the sun, so the sun shadow
      // map still gates it (indoors under lamps: the sun does not reach, nothing is darkened).
      const float direct_share = split.a / max(split.a + indirect, 1e-6);
      sun_map = SunVisibility(p, surface);
      // Dec 7 2026 late (the author: "outlines of shadows ... that don't blend properly with the shadow"): split.a is the
      // game's direct light AFTER its own shadow, so in the game's soft shadow edge it is already part-dimmed; scaling
      // it by the map again took away too little there and left a light rim around our shadows. The map now only
      // gates (no sun at all = nothing to take away), with a short ramp so the gate itself shows no edge.
      sun_share = direct_share * smoothstep(0.0, 0.15, sun_map);
      visibility = sun_share;  // (shown by the Sun Visibility view in its place)
    }
    if (!(sun_share >= 0.0)) {
      visibility = SunVisibility(p, surface);
      // The sun's share of the pixel's light: K * N.L / (1 + K * N.L), K = how
      // much brighter the sun makes a surface facing it than the sky alone.
      const float sun_light = u.shadow_info.w * max(dot(shading, to_sun), 0.0);
      sun_share = visibility * sun_light / (1.0 + sun_light);
    }
    // What Bend's mask leaves of the sun (1 = all of it).
    const float sun_contact = 1.0 - facing * (1.0 - mask);
    // Micro-shadows of the sun (Dec 3): 1 = off, unknown, or no sun.
    float sun_micro = 1.0;
    if (micro_on && ao_known && u.extras.x > 0.5) {
      sun_micro = MicroShadow(max(dot(shading, to_sun), 0.0), info.b, info.a);
    }
    // (With the extras off this is the darkening as before: sun_share x facing x (1 - mask).)
    darkening = clamp(sun_share, 0.0, 1.0) * (1.0 - sun_micro * sun_contact);
    micro_dark = clamp(sun_share, 0.0, 1.0) * (1.0 - sun_micro);

    // Dec 3: the game's light list. Its direct light (the split) is shared among the pixel's lights the way its
    // materials weigh them; each light's share then loses what its micro-shadow and (the brightest lamps) its
    // contact ray take away. This replaces the sun-only rule above.
    // Skin (Dec 3 2026, albedo_spirv.hpp FindSkinLighting): rgb = its indirect diffuse, a = -1 - luminance(direct), both
    // before the albedo its SSS pass multiplies in. Only this list path reads it (to every other reader a < 0 is
    // "unknown"); the material info there is the surface behind the skin, so it stays unread (info = 0: no zone test).
    const bool skin_split = split.a < -1.0 && all(greaterThanEqual(split.rgb, vec3(0.0)));
    if (skin_split) CountExtra(counted, 12u);
    // Not on skin since the Dec 3 2026 morning test (the author: "shadow flicker on face in the elevator", "and in main
    // menu"; his screenshot: a hard, angular shadow from Chloe's nose across her cheek, changing every frame). A lamp ray
    // of the Length setting (Long: 120 pixels) crosses half a face in a close-up, so the nose "blocks" a lamp over the
    // whole cheek; the game's own close-up character shadows already shadow its lights there (our share estimate does
    // not know them), and the per-frame jitter decides whether a step lands on the thin nose ridge. Faces keep the game's
    // own shadows and the sun path below them, as before the night of Dec 2-3.
    if (list_on && split_known && u.cluster_dims.x != 0u) {
      const vec3 pg = vec3(p.xy, -p.z);
      const vec3 ng = vec3(shading.xy, -shading.z);
      const vec4 cluster_clip = u.cluster_matrix * vec4(pg, 1.0);
      const vec3 ndc = cluster_clip.xyz / cluster_clip.w;
      const int cx = clamp(int(float(u.cluster_dims.x) * (ndc.x * 0.5 + 0.5)), 0, int(u.cluster_dims.x) - 1);
      const int cy = clamp(int(float(u.cluster_dims.y) * (ndc.y * 0.5 + 0.5)), 0, int(u.cluster_dims.y) - 1);
      const int cz = clamp(int(log(p.z * u.cluster_params.x) * u.cluster_params.y), 0, int(u.cluster_dims.z) - 1);
      const uint cell = uint(cx + cy * int(u.cluster_dims.x) + cz * int(u.cluster_dims.w)) * 3u;
      if (!any(isnan(ndc)) && cell < uint(cluster_cells.length())) {
        CountExtra(counted, 2u);
        const uvec2 entry = cluster_cells[cell];
        if (entry.x > kMaxCellLights) CountExtra(counted, 4u);
        const uint count = min(entry.x, kMaxCellLights);
        float total = 0.0;       // all lights' estimates
        float micro_loss = 0.0;  // what their micro-shadows take away
        float sun_estimate = 0.0;
        float sun_light_micro = 1.0;
        bool sun_seen = false;
        // The two brightest lamps (not the sun): estimate, direction (this pass's space), distance, micro-shadow. Named
        // variables, not arrays: dynamically indexed arrays go to slow local memory.
        float lamp0_estimate = 0.0, lamp1_estimate = 0.0;
        vec3 lamp0_direction = vec3(0.0, 0.0, -1.0), lamp1_direction = vec3(0.0, 0.0, -1.0);
        float lamp0_distance = 0.0, lamp1_distance = 0.0;
        float lamp0_micro = 1.0, lamp1_micro = 1.0;
        bool zone_skip = false;
        bool shadowed_lamp = false;  // a lamp lighting the pixel has the game's own shadow map (no ray for it)
        for (uint i = 0u; i < count; ++i) {
          const uint slot = entry.y + i;
          if (slot >= uint(cluster_indices.length())) break;
          const uint index = cluster_indices[slot];
          if (index >= 512u) continue;
          // The game skips a light whose zone list leaves out the object's zone (ours: the pixel's zone).
          const uint zone_bits = lights0[index].zone_bits;
          if (info_flags != 0u && info_zone < 32u && zone_bits != 0u && ((zone_bits >> info_zone) & 1u) == 0u) {
            zone_skip = true;
            continue;
          }
          float falloff;
          vec3 to_light;
          float distance_to_light;
          if (!GameLightAt(index, pg, falloff, to_light, distance_to_light)) continue;
          const float n_dot_l = dot(ng, to_light);
          if (n_dot_l <= 0.0) continue;
          const bool is_sun = lights0[index].type == 1u;
          float estimate = GameLightBrightness(index) * falloff * n_dot_l;
          if (is_sun) {
            // The sun's own shadow maps (as its materials use them); a lamp's shadow map is not read (unknown: 1).
            if (u.shadow_info.x > 0.5) {
              if (sun_map < 0.0) sun_map = SunVisibility(p, surface);
              estimate *= sun_map;
            }
          }
          if (!(estimate > 0.0)) continue;
          const float micro = micro_on && ao_known ? MicroShadow(n_dot_l, info.b, info.a) : 1.0;
          total += estimate;
          micro_loss += estimate * (1.0 - micro);
          if (is_sun) {
            sun_seen = true;
            sun_estimate += estimate;
            sun_light_micro = micro;
            continue;
          }
          // A lamp the game shadows itself (its shadow map: _uiScatteringAndShadowAttenuation != ~0, the test its
          // materials make before sampling g_rb2DShadowPassTextures) gets no contact ray (Dec 3 2026 morning test,
          // the author's Hostage penthouse pictures: a ceiling spot's plant shadow on a white wall is the game's own, crisp;
          // our ray added a second, noisy one that smeared and flickered while the camera moved). It still counts in
          // the share of the pixel's direct light.
          if (lights1[index].scattering_shadow != 0xFFFFFFFFu) {
            shadowed_lamp = true;
            continue;
          }
          // Keep the two brightest (brightest first).
          if (lamps_on && estimate > lamp1_estimate) {
            const vec3 direction = vec3(to_light.xy, -to_light.z);
            if (estimate > lamp0_estimate) {
              lamp1_estimate = lamp0_estimate;
              lamp1_direction = lamp0_direction;
              lamp1_distance = lamp0_distance;
              lamp1_micro = lamp0_micro;
              lamp0_estimate = estimate;
              lamp0_direction = direction;
              lamp0_distance = distance_to_light;
              lamp0_micro = micro;
            } else {
              lamp1_estimate = estimate;
              lamp1_direction = direction;
              lamp1_distance = distance_to_light;
              lamp1_micro = micro;
            }
          }
        }
        if (zone_skip) CountExtra(counted, 10u);
        if (sun_seen) CountExtra(counted, 11u);
        if (shadowed_lamp) CountExtra(counted, 19u);
        if (counted) atomicAdd(extra_stats[3], count);  // the lights of the sampled pixels' cells
        if (total > 0.0) {
          const float indirect = dot(split.rgb, vec3(0.2126, 0.7152, 0.0722));
          const float direct = split_known ? split.a : -split.a - 1.0;
          const float direct_share = direct / max(direct + indirect, 1e-6);
          const float per_estimate = direct_share / total;
          // Micro-shadows of every light, then the sun's contact shadow (Bend's mask) on what is left of it.
          darkening = per_estimate * micro_loss;
          micro_dark = darkening;
          darkening += per_estimate * sun_estimate * sun_light_micro * (1.0 - sun_contact);
          lamp_light = per_estimate * (total - sun_estimate);
          if (lamps_on) {
            for (int k = 0; k < kMaxLamps; ++k) {
              const float share = per_estimate * (k == 0 ? lamp0_estimate : lamp1_estimate);
              if (!(share > 0.03)) break;  // (3 % of the pixel's light at least)
              if (k == 0) CountExtra(counted, 5u);
              const vec3 l = k == 0 ? lamp0_direction : lamp1_direction;
              const float lamp_facing = smoothstep(0.02, 0.25, dot(surface, l));
              if (lamp_facing <= 0.0) continue;
              bool traced;
              const float reach = LampRay(p, surface, shading, l, k == 0 ? lamp0_distance : lamp1_distance, pixel, size,
                                          traced);
              CountExtra(counted && traced, 6u);
              CountExtra(counted && reach < 0.5, 7u);
              const float taken = share * (k == 0 ? lamp0_micro : lamp1_micro) * lamp_facing * (1.0 - reach);
              darkening += taken;
              lamp_dark += taken;
            }
          }
          darkening = min(darkening, direct_share);
        } else {
          darkening = 0.0;  // no light of the list reaches the point: nothing direct to take away
          micro_dark = 0.0;
        }
      }
    }
    if (micro_dark > 0.01) CountExtra(counted, 8u);

    // Coloured AO Bounce (Dec 3; Jimenez et al. 2016 GTAO multi-bounce fit): the game's indirect light was dimmed by
    // its AO factor v; a surface of albedo a gets back what a multi-bounce visibility leaves: x (mb(v, a) / v - 1).
    if (bounce_on && ao_known) {
      const vec4 albedo = texelFetch(GameAlbedo, clamp(pixel, ivec2(0), textureSize(GameAlbedo, 0) - 1), 0);
      if (albedo.a > 0.75) {
        const float v = clamp(info.b, 0.0, 1.0);
        const vec3 a = 2.0404 * albedo.rgb - 0.3324;
        const vec3 b = -4.7951 * albedo.rgb + 0.6417;
        const vec3 c = 2.7552 * albedo.rgb + 0.6903;
        const vec3 gain = max((a * v + b) * v + c, vec3(1.0)) - 1.0;
        bounce_add = split.rgb * gain;
        if (any(isnan(bounce_add)) || any(isinf(bounce_add))) bounce_add = vec3(0.0);
        if (dot(bounce_add, vec3(0.2126, 0.7152, 0.0722))
            > 0.01 * dot(max(scene.rgb, vec3(0.0)), vec3(0.2126, 0.7152, 0.0722))) {
          CountExtra(counted, 9u);
        }
      }
    }
    if (isnan(darkening) || isinf(darkening)) darkening = 0.0;
  }
  darkening = clamp(darkening, 0.0, 1.0);
  // normal_info.w: bit 0 the Flicker Filter, bit 1 Lamp Shadows' smoothing (Dec 3 2026).
  const int filter_modes = int(u.normal_info.w + 0.5);
  if (filter_modes != 0 && u.apply.w < 0.5) {
    const vec4 h = imageLoad(HistoryRW, pixel);
    if (!isnan(h.y) && h.y >= 0.0) {
      const float last = min(h.y, 1.0);
      if ((filter_modes & 2) != 0) {
        // Lamp Shadows' smoothing (Dec 3 2026; the author: lamp shadows flickered on thin edges while the camera moved): the
        // lamps' part blends with last frame's at this point (reprojected, depth-tested by the history pass), as an
        // exponential average over about kLampSmoothFrames; the rest (the sun's) is left to the Flicker Filter below.
        const float other = clamp(darkening - lamp_dark, 0.0, darkening);
        const float lamps_now = darkening - other;
        const float lamps_last = max(last - other, 0.0);
        darkening = other + mix(lamps_last, lamps_now, 1.0 / kLampSmoothFrames);
      }
      if ((filter_modes & 4) != 0 && u.normal_info.z >= 0.0) darkening = mix(last, darkening, kRtSunBlend);
      if ((filter_modes & 1) != 0) {
        // Flicker filter, second step: within kDarkeningGrowth more and u.sun.w less than last frame here.
        // normal_info.z negative: hold (the sun jumped this frame, likely another camera's capture): last frame's.
        darkening = u.normal_info.z < 0.0 ? last
                                           : clamp(darkening, last - clamp(u.sun.w, 0.0, 1.0), last + kDarkeningGrowth);
      }
    }
    imageStore(HistoryRW, pixel, vec4(h.x, darkening, h.z, h.w));
  }
  shade = 1.0 - clamp(u.apply.x, 0.0, 1.0) * darkening;

  if (view == 3) {
    // The game's shadow map: white = the sun reaches the pixel. With the game's lighting split known (Material
    // Colors): the sun's share of the pixel's light instead (the game's direct share where the sun reaches).
    // Item 5: where the game's scene zone was checked against the sun's zone list, green-tinted (at least dark green:
    // the sun lights this zone) or dark red (it does not: no contact shadow there).
    vec3 shown = vec3(visibility);
    if (zone_check == 1) shown = vec3(0.6 * visibility, max(visibility, 0.15), 0.6 * visibility);
    if (zone_check == 2) shown = vec3(0.35, 0.0, 0.0);
    imageStore(SceneColorRW, pixel, vec4(shown, scene.a));
    return;
  }

  if (view == 2) {
    // The scene in grey times the darkening: readable at the game's exposure
    // (a plain 0..1 value shows nearly everything as white).
    const float luma = dot(max(scene.rgb, vec3(0.0)), vec3(0.2126, 0.7152, 0.0722));
    imageStore(SceneColorRW, pixel, vec4(vec3(luma * shade), scene.a));
    return;
  }
  if (view == 4) {
    // Lamp Shadows (Dec 3 2026): the scene in grey (so it follows the game's exposure), tinted orange by the lamps'
    // share of the pixel's light and blue where their contact rays take it away. Plain grey: no lamp light (or the
    // game's light list is not in use).
    const float luma = dot(max(scene.rgb, vec3(0.0)), vec3(0.2126, 0.7152, 0.0722));
    vec3 tint = mix(vec3(1.0), vec3(1.0, 0.45, 0.05), clamp(lamp_light * 1.5, 0.0, 1.0));
    if (lamp_light > 0.005) tint = mix(tint, vec3(0.1, 0.3, 1.0), clamp(2.0 * lamp_dark / lamp_light, 0.0, 1.0));
    imageStore(SceneColorRW, pixel, vec4(luma * tint, scene.a));
    return;
  }
  if (view == 5) {
    // AO Bounce / Micro-Shadows (Dec 3 2026): the scene in grey, red where the micro-shadows take light away, green
    // where the coloured bounce adds it (both relative to the pixel, x4).
    const float luma = dot(max(scene.rgb, vec3(0.0)), vec3(0.2126, 0.7152, 0.0722));
    const float added = dot(bounce_add, vec3(0.2126, 0.7152, 0.0722)) / max(luma, 1e-6);
    vec3 tint = mix(vec3(1.0), vec3(1.0, 0.1, 0.1), clamp(micro_dark * 4.0, 0.0, 1.0));
    tint = mix(tint, vec3(0.1, 1.0, 0.1), clamp(added * 4.0, 0.0, 1.0));
    imageStore(SceneColorRW, pixel, vec4(luma * tint, scene.a));
    return;
  }

  // Shadows Before Glass (Dec 3 2026): the solid surfaces' colour from before the game's transparency pass.
  const vec3 final_colour = max(scene.rgb, vec3(0.0));
  const bool opaque_on = u.lighting_info.y > 0.5;
  vec3 opaque_colour = final_colour;
  if (opaque_on) {
    opaque_colour = max(texelFetch(OpaqueColor, clamp(pixel, ivec2(0), textureSize(OpaqueColor, 0) - 1), 0).rgb,
                        vec3(0.0));
    if (any(isnan(opaque_colour)) || any(isinf(opaque_colour))) opaque_colour = final_colour;
  }
  // What the later passes added on top (kept at full brightness by the shadows).
  const vec3 added_later = max(final_colour - opaque_colour, vec3(0.0));
  {
    const bool glass_counted = opaque_on && u.cluster_params.z > 0.5 && (pixel.x & 31) == 0 && (pixel.y & 31) == 0;
    const float final_luma = dot(final_colour, vec3(0.2126, 0.7152, 0.0722));
    const float opaque_luma = dot(opaque_colour, vec3(0.2126, 0.7152, 0.0722));
    CountExtra(glass_counted, 15u);
    CountExtra(glass_counted && final_luma > opaque_luma + 0.02 * max(final_luma, 1e-6), 16u);
    CountExtra(glass_counted && final_luma < opaque_luma - 0.02 * max(opaque_luma, 1e-6), 17u);
    CountExtra(glass_counted && shade < 0.999 && dot(added_later, vec3(0.2126, 0.7152, 0.0722)) > 0.02 * final_luma,
               18u);
  }
  if (view == 6) {
    // Glass Layer (Dec 3 2026): the scene in grey, cyan where the passes after the copy (glass, decals, particles,
    // holograms, the game's reflections) added light the shadows now leave alone, amber where they dimmed the pixel
    // (tinted glass, smoke: darkened as before), green where a shadowed pixel's result changes. Without the copy this
    // frame: the scene in plain red-grey.
    const float luma = dot(final_colour, vec3(0.2126, 0.7152, 0.0722));
    vec3 tint = vec3(1.0);
    if (!opaque_on) {
      tint = vec3(1.0, 0.55, 0.55);
    } else {
      const float added = dot(added_later, vec3(0.2126, 0.7152, 0.0722)) / max(luma, 1e-6);
      const float dimmed =
          dot(max(opaque_colour - final_colour, vec3(0.0)), vec3(0.2126, 0.7152, 0.0722))
          / max(dot(opaque_colour, vec3(0.2126, 0.7152, 0.0722)), 1e-6);
      tint = mix(tint, vec3(0.1, 0.9, 1.0), clamp(added * 2.0, 0.0, 1.0));
      tint = mix(tint, vec3(1.0, 0.6, 0.1), clamp(dimmed * 2.0, 0.0, 1.0));
      // Green: a shadowed pixel whose result this changes (the light added later is no longer darkened), by how much.
      const float kept = dot(added_later, vec3(0.2126, 0.7152, 0.0722)) * (1.0 - shade) / max(luma, 1e-6);
      if (shade < 0.999 && kept > 0.01) tint = mix(tint, vec3(0.2, 1.0, 0.2), clamp(kept * 8.0, 0.35, 1.0));
    }
    imageStore(SceneColorRW, pixel, vec4(luma * tint, scene.a));
    return;
  }
  // (Dec 3 2026: + the coloured AO bounce, which the shadows do not darken.) With the copy: F - min(P, F) x darkening,
  // i.e. F x shade + (light added after the copy) x (1 - shade); never darker than F x shade, never brighter than F.
  // Through glass (Dec 5 2026): the solid surfaces' part is the copy x the glass show-through (without the copy: the
  // final colour x show-through), so shadows and bounce dim only what the glass lets through.
  if (shade < 1.0 || any(greaterThan(bounce_add, vec3(0.0)))) {
    const vec3 opaque_part =
        opaque_on ? min(opaque_colour * show_through, final_colour) : final_colour * show_through;
    const vec3 shaded = final_colour - opaque_part * (1.0 - shade);
    imageStore(SceneColorRW, pixel, vec4(shaded + bounce_add * show_through, scene.a));
  }
}
