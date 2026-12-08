#version 450

// Detroit SSGI - part of the RenoDX Detroit: Become Human add-on.
//
// Portions of this file are derived from XeGTAO
// (https://github.com/GameTechDev/XeGTAO), Copyright (C) 2016-2021 Intel
// Corporation, released under the MIT License. See LICENSE-XeGTAO.md.
// The visibility-bitmask GI gather is an independent implementation of the
// technique described in "Screen Space Indirect Lighting with Visibility
// Bitmask" (Therrien, Levesque, Gilet, 2023).
//
// SPDX-License-Identifier: MIT

// Per-frame constants (112 bytes, std140). A uniform buffer is used instead of
// push constants so the game's (and RenoDX's) push-constant state is never
// disturbed inside the hooked TAA command stream. Must match
// ssgi::Constants in ssgi_state.hpp.
layout(set = 0, binding = 13, std140) uniform SsgiConstants {
  vec4 viewport;    // width, height, 1/width, 1/height
  vec4 ndc_to_view; // mul.x, mul.y, add.x, add.y
  vec4 camera;      // depth_mul, depth_add, sky_view_z, noise_index
  vec4 gi;          // radius, thickness, slice_count, steps_per_slice
  vec4 composite;   // intensity, ao_strength, debug_view, depth_mip_offset
  vec4 temporal;    // history_valid, current_weight, depth_tolerance, color_mip_offset
  vec4 resolution;  // gi_width, gi_height, gi_lod (0 full, 1 half), second_bounce_gain
  vec4 method;      // gi_method, profile, game_normals (0/1), denoise mode (0 Full, 1 Light, 2 Off)
  vec4 limits;      // fade_distance (m, 0 = off), bounce_limit (x pixel luma, 0 = off), limit_floor, compare split x (pixels, 0 = off)
  vec4 svgf;        // (unused here)
  vec4 extra;       // x: the game's albedo is bound at GameAlbedo (research builds, Dec 2)
  vec4 extra2;      // x: write the wet-surface mask (item 5, Dec 2 2026 evening)
  vec4 extra3;      // z: the game's glass layer is bound at GlassLayer (Dec 5 2026)
} pc;

const float kPi = 3.1415926535897932;
const float kHalfPi = 1.5707963267948966;

// Pass 4: edge-aware denoise (5x5 depth-plane bilateral at full resolution,
// joint bilateral upsample at half resolution) and composite
// into the RGBA16F color the upscaler consumes.

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(set = 0, binding = 19) uniform sampler2D WorkingGI;    // temporally accumulated GI
layout(set = 0, binding = 11) uniform sampler2D WorkingEdges; // packed LRTB edges
layout(set = 0, binding = 12, rgba16f) uniform image2D SceneColorRW;
layout(set = 0, binding = 25) uniform sampler2D ColorMips;    // box-filtered HDR color
layout(set = 0, binding = 6) uniform sampler2D ViewZ;         // view depth, 5 MIPs
layout(set = 0, binding = 26) uniform usampler2D GameNormals; // captured at the SSR pass
// The game's albedo (research builds, Dec 2; albedo_probe.hpp): written by the patched material shaders.
// rgb = albedo (linear through the sRGB view), a = 1 albedo, 0.5 no diffuse (metals, unlit), 0 unknown.
// Only read when pc.extra.x = 1 (otherwise a stand-in image is bound).
layout(set = 0, binding = 48) uniform sampler2D GameAlbedo;
// The game's lighting split (Dec 2 2026 evening; Material Colors; extra.w = 1 when bound): rgb = its indirect light,
// a = its direct light's luminance (its lit colour's units; -1 unknown). Used by the Game Lighting Check view.
layout(set = 0, binding = 49) uniform sampler2D GameLighting;
// The game's material info (Dec 2 2026 evening, item 5; bound with the lighting split, extra.w = 1): r = its flags byte
// / 255 (bits 0-3 TAA value, 5 display flag, 6 skin, 7 opaque), g = its scene zone / 255; 0 where the non-skin
// G-buffer pass drew nothing. Skin pixels keep what was behind them (the skin pass has no room for it).
layout(set = 0, binding = 50) uniform sampler2D GameInfo;
// The wet-surface mask for DLSS / FSR (item 5; extra2.x = 1): (15 - the game's TAA value) / 15 on its ordinary surfaces
// (flags bit 7), 0 elsewhere. The game lowers that value on wet surfaces and puddles in rain, where its own TAA kept
// less history; DLSS takes the mask as its bias-current-colour mask, FSR as its reactive mask.
layout(set = 0, binding = 51, r32f) uniform writeonly image2D WetMaskOut;
layout(set = 0, binding = 52) uniform sampler2D GlassLayer;  // texelFetch only

// Game normal (30-bit stereographic + 2 flag bits), converted to this pass's
// view space (x right, y up, z into the screen; the game's camera looks down
// -z). Returns false where the game wrote no normal (flags clear).
// The game's normal exactly as stored (its own view space).
bool LoadGameNormalRaw(vec2 uv, out vec3 normal) {
  normal = vec3(0.0);
  if (pc.method.z < 0.5) return false;
  ivec2 size = textureSize(GameNormals, 0);
  ivec2 texel = clamp(ivec2(uv * vec2(size)), ivec2(0), size - 1);
  uint word = texelFetch(GameNormals, texel, 0).r;
  if ((word & 0xC0000000u) == 0u) return false;
  vec3 v = vec3(vec2(float(word & 32767u), float((word >> 15u) & 32767u))
                    * (3.0518509447574615478515625e-05 * 3.55539989471435546875)
                    - 1.777699947357177734375,
                1.0);
  float k = 2.0 / dot(v, v);
  normal = vec3(v.x * k, v.y * k, k - 1.0);
  return !(any(isnan(normal)) || any(isinf(normal)));
}

bool LoadGameNormal(vec2 uv, out vec3 normal) {
  normal = vec3(0.0);
  if (pc.method.z < 0.5) return false;
  ivec2 size = textureSize(GameNormals, 0);
  ivec2 texel = clamp(ivec2(uv * vec2(size)), ivec2(0), size - 1);
  uint word = texelFetch(GameNormals, texel, 0).r;
  if ((word & 0xC0000000u) == 0u) return false;
  vec3 v = vec3(vec2(float(word & 32767u), float((word >> 15u) & 32767u))
                    * (3.0518509447574615478515625e-05 * 3.55539989471435546875)
                    - 1.777699947357177734375,
                1.0);
  float k = 2.0 / dot(v, v);
  // Game view space -> ours: y and z flipped, confirmed with the Normal Check
  // debug view (only that conversion matched the depth-rebuilt floor).
  normal = vec3(v.x * k, -v.y * k, -(k - 1.0));
  return !(any(isnan(normal)) || any(isinf(normal)));
}

// As the GI passes use it since Dec 2 2026 (detroit_ssgi_main LoadGameNormalChecked): unflagged words too, where they
// roughly agree with the depth-built normal (for the Game Normals debug view).
bool LoadGameNormalChecked(vec2 uv, vec3 depth_normal, out vec3 normal) {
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
  normal = vec3(v.x * k, -v.y * k, -(k - 1.0));
  if (any(isnan(normal)) || any(isinf(normal))) return false;
  return (word & 0xC0000000u) != 0u || dot(normal, depth_normal) > 0.3;
}

// Normal rebuilt from full-resolution view depth (for the debug view).
vec3 RebuiltNormal(ivec2 pixel) {
  ivec2 size = ivec2(pc.viewport.xy);
  vec2 uv = (vec2(pixel) + 0.5) * pc.viewport.zw;
  float z = texelFetch(ViewZ, pixel, 0).r;
  float zl = texelFetch(ViewZ, clamp(pixel + ivec2(-1, 0), ivec2(0), size - 1), 0).r;
  float zr = texelFetch(ViewZ, clamp(pixel + ivec2(1, 0), ivec2(0), size - 1), 0).r;
  float zt = texelFetch(ViewZ, clamp(pixel + ivec2(0, -1), ivec2(0), size - 1), 0).r;
  float zb = texelFetch(ViewZ, clamp(pixel + ivec2(0, 1), ivec2(0), size - 1), 0).r;
  vec3 p = vec3((pc.ndc_to_view.xy * uv + pc.ndc_to_view.zw) * z, z);
  vec2 du = vec2(pc.viewport.z, 0.0);
  vec2 dv = vec2(0.0, pc.viewport.w);
  vec3 pl = vec3((pc.ndc_to_view.xy * (uv - du) + pc.ndc_to_view.zw) * zl, zl);
  vec3 pr = vec3((pc.ndc_to_view.xy * (uv + du) + pc.ndc_to_view.zw) * zr, zr);
  vec3 pt = vec3((pc.ndc_to_view.xy * (uv - dv) + pc.ndc_to_view.zw) * zt, zt);
  vec3 pb = vec3((pc.ndc_to_view.xy * (uv + dv) + pc.ndc_to_view.zw) * zb, zb);
  vec3 dx = abs(zr - z) < abs(zl - z) ? pr - p : p - pl;
  vec3 dy = abs(zb - z) < abs(zt - z) ? pb - p : p - pt;
  vec3 n = normalize(cross(dx, dy));
  if (dot(n, p) > 0.0) n = -n;  // visible surfaces face the camera
  return n;
}

// XeGTAO_UnpackEdges
vec4 UnpackEdges(float packed_value) {
  uint packed_bits = uint(packed_value * 255.5);
  vec4 edges_lrtb;
  edges_lrtb.x = float((packed_bits >> 6) & 3u) / 3.0;
  edges_lrtb.y = float((packed_bits >> 4) & 3u) / 3.0;
  edges_lrtb.z = float((packed_bits >> 2) & 3u) / 3.0;
  edges_lrtb.w = float((packed_bits >> 0) & 3u) / 3.0;
  return clamp(edges_lrtb, 0.0, 1.0);
}

ivec2 Clamped(ivec2 pixel) {
  return clamp(pixel, ivec2(0), ivec2(pc.viewport.xy) - 1);
}

vec4 LoadGI(ivec2 pixel) { return texelFetch(WorkingGI, Clamped(pixel), 0); }
vec4 LoadEdges(ivec2 pixel) { return UnpackEdges(texelFetch(WorkingEdges, Clamped(pixel), 0).r); }

// Half-resolution mode: joint bilateral upsample of the accumulated GI. The
// 4x4 GI texels around the pixel are weighted by a Gaussian on distance and
// by how well their depth (view-depth MIP 1, the depth the GI was traced at)
// matches this pixel's full-resolution depth, so bounce light never bleeds
// across silhouettes. The spatial kernel also does the denoising.
vec4 UpsampleGI(ivec2 pixel) {
  ivec2 gi_size = ivec2(pc.resolution.xy);
  int gi_lod = int(pc.resolution.z + 0.5);
  float view_z = texelFetch(ViewZ, pixel, 0).r;
  vec2 uv = (vec2(pixel) + 0.5) * pc.viewport.zw;
  vec2 gi_texel = uv * pc.resolution.xy - 0.5;
  ivec2 base = ivec2(floor(gi_texel));
  float depth_scale = 1.0 / max(0.02 * view_z, 1e-4);

  vec4 sum = vec4(0.0);
  float weight_sum = 0.0;
  vec4 nearest = vec4(0.0, 0.0, 0.0, 1.0);
  float nearest_dz = 3.4e38;
  // CORTAO (gi_method 2) leaves much more per-pixel noise than the other
  // methods, so it gets a wider 6x6 footprint (sigma 1.5 GI texels); the depth
  // weight below still keeps bounce light from crossing silhouettes.
  // Denoise mode: 0 Full (as above), 1 Light (the narrow 4x4 footprint for every method),
  // 2 Off (2x2 depth-aware bilinear upsample only).
  int denoise_mode = int(pc.method.w + 0.5);
  bool wide = pc.method.x > 1.5 && denoise_mode == 0;
  int tap_lo = wide ? -2 : -1;
  int tap_hi = wide ? 3 : 2;
  float sigma = wide ? 1.5 : 0.9;
  if (denoise_mode == 2) {
    tap_lo = 0;
    tap_hi = 1;
  }
  for (int y = tap_lo; y <= tap_hi; ++y) {
    for (int x = tap_lo; x <= tap_hi; ++x) {
      ivec2 tap = clamp(base + ivec2(x, y), ivec2(0), gi_size - 1);
      vec2 d = vec2(base + ivec2(x, y)) - gi_texel;
      float spatial = exp(-0.5 * dot(d, d) / (sigma * sigma));
      float tap_z = texelFetch(ViewZ, tap, gi_lod).r;
      float dz = abs(tap_z - view_z);
      float depth_weight = 1.0 / (1.0 + pow(dz * depth_scale, 4.0));
      vec4 value = texelFetch(WorkingGI, tap, 0);
      float w = spatial * depth_weight;
      sum += value * w;
      weight_sum += w;
      if (dz < nearest_dz) {
        nearest_dz = dz;
        nearest = value;
      }
    }
  }
  // Thin geometry missing from the half-resolution depth: no tap matches, so
  // borrow the closest one in depth rather than blending across the edge.
  return weight_sum > 0.02 ? sum / weight_sum : nearest;
}

// Full-resolution mode: 5x5 cross-bilateral filter. Taps are weighted by a
// Gaussian on distance, by how far each tap's view depth sits from the local
// depth plane (estimated from the center's neighbor gradients, so slanted
// floors and walls blur along themselves instead of rejecting every tap), and
// mildly by luma/visibility difference so strong contact shadows and bright
// bounce edges survive.
vec4 DenoiseFull(ivec2 pixel) {
  float zc = texelFetch(ViewZ, Clamped(pixel), 0).r;
  float zl = texelFetch(ViewZ, Clamped(pixel + ivec2(-1, 0)), 0).r;
  float zr = texelFetch(ViewZ, Clamped(pixel + ivec2(1, 0)), 0).r;
  float zt = texelFetch(ViewZ, Clamped(pixel + ivec2(0, -1)), 0).r;
  float zb = texelFetch(ViewZ, Clamped(pixel + ivec2(0, 1)), 0).r;
  // Take the gradient from the flatter side so a silhouette does not tilt the plane.
  float dzdx = abs(zr - zc) < abs(zc - zl) ? (zr - zc) : (zc - zl);
  float dzdy = abs(zb - zc) < abs(zc - zt) ? (zb - zc) : (zc - zt);
  float depth_scale = 1.0 / max(0.015 * zc, 1e-4);

  vec4 center = LoadGI(pixel);
  const vec3 kLuma = vec3(0.2126, 0.7152, 0.0722);
  float luma_c = dot(max(center.rgb, vec3(0.0)), kLuma);

  vec4 sum = vec4(0.0);
  float weight_sum = 0.0;
  // Denoise mode: 0 Full 5x5, 1 Light 3x3, 2 Off (centre tap only).
  int denoise_mode = int(pc.method.w + 0.5);
  int reach = denoise_mode == 0 ? 2 : (denoise_mode == 1 ? 1 : 0);
  for (int y = -reach; y <= reach; ++y) {
    for (int x = -reach; x <= reach; ++x) {
      ivec2 tap = Clamped(pixel + ivec2(x, y));
      float spatial = exp(-0.5 * float(x * x + y * y) / (1.4 * 1.4));
      float tz = texelFetch(ViewZ, tap, 0).r;
      float expected = zc + float(x) * dzdx + float(y) * dzdy;
      float dz = abs(tz - expected) * depth_scale;
      float w_depth = 1.0 / (1.0 + dz * dz * dz * dz);
      vec4 value = texelFetch(WorkingGI, tap, 0);
      float luma_t = dot(max(value.rgb, vec3(0.0)), kLuma);
      float w_luma = exp(-abs(luma_t - luma_c) / (0.75 * max(luma_c, luma_t) + 0.05));
      float w_vis = exp(-abs(value.a - center.a) * 3.0);
      float w = spatial * w_depth * mix(1.0, w_luma * w_vis, 0.6);
      sum += value * w;
      weight_sum += w;
    }
  }
  // The center tap always has weight >= spatial * 0.4, so this cannot be zero.
  return weight_sum > 1e-4 ? sum / weight_sum : center;
}

void main() {
  ivec2 pixel = ivec2(gl_GlobalInvocationID.xy);
  if (any(greaterThanEqual(pixel, ivec2(pc.viewport.xy)))) return;

  // The wet-surface mask (item 5), for every pixel before anything below returns early.
  if (pc.extra2.x > 0.5) {
    float wet = 0.0;
    if (pc.extra.w > 0.5) {
      const vec2 info = texelFetch(GameInfo, clamp(pixel, ivec2(0), textureSize(GameInfo, 0) - 1), 0).rg;
      const uint flags = uint(info.r * 255.0 + 0.5);
      // Skin pixels keep the material info of what was behind them (the skin pass writes none): no mask there.
      bool skin = false;
      if (pc.extra.x > 0.5) {
        const vec4 a = texelFetch(GameAlbedo, clamp(pixel, ivec2(0), textureSize(GameAlbedo, 0) - 1), 0);
        const vec4 split = texelFetch(GameLighting, clamp(pixel, ivec2(0), textureSize(GameLighting, 0) - 1), 0);
        skin = a.a > 0.75 && split.a < 0.0;
      }
      if (!skin && (flags & 128u) != 0u) wet = float(15u - (flags & 15u)) / 15.0;
    }
    imageStore(WetMaskOut, pixel, vec4(wet));
  }

  // Compare split: left of it the game's own image stays untouched.
  if (pc.limits.w > 0.0 && float(pixel.x) < pc.limits.w) return;

  // Normal debug views (sharp, per pixel): x right = red, y up = green,
  // facing the camera = low blue. Black = no game normal at this pixel.
  int normal_view = int(pc.composite.z + 0.5);
  if (normal_view == 5) {
    // Normal check, immune to the game's colour grading: the screen is split
    // into four vertical quarters, each converting the game's normal to this
    // pass's view space a different way:
    //   1: ( x,  y, -z)              2: ( x, -y, -z)  (in use; matched the floor)
    //   3: (-x,  y, -z)              4: ( x,  y,  z)
    // Where the game has a normal: white = matches the depth-rebuilt normal,
    // black = opposite. Elsewhere the scene is shown dimmed.
    vec4 scene = imageLoad(SceneColorRW, pixel);
    vec2 uv = (vec2(pixel) + 0.5) * pc.viewport.zw;
    vec3 shown = max(scene.rgb, vec3(0.0)) * 0.2;
    float z = texelFetch(ViewZ, pixel, 0).r;
    vec3 g;
    if (z > 0.0 && z < pc.camera.z && LoadGameNormalRaw(uv, g)) {
      int quarter = clamp(int(uv.x * 4.0), 0, 3);
      vec3 candidate = quarter == 0   ? vec3(g.x, g.y, -g.z)
                       : quarter == 1 ? vec3(g.x, -g.y, -g.z)
                       : quarter == 2 ? vec3(-g.x, g.y, -g.z)
                                      : vec3(g.x, g.y, g.z);
      vec3 rebuilt = RebuiltNormal(pixel);
      float agreement = any(isnan(rebuilt)) ? 0.0 : clamp(dot(normalize(candidate), rebuilt), 0.0, 1.0);
      shown = vec3(agreement * agreement);
    }
    // Thin dividers between the quarters.
    float quarter_edge = abs(fract(uv.x * 4.0 + 0.5) - 0.5) * pc.viewport.x * 0.25;
    if (quarter_edge < 2.0) shown = vec3(1.0, 0.0, 0.0);
    imageStore(SceneColorRW, pixel, vec4(shown, scene.a));
    return;
  }
  if (normal_view == 8) {
    // Game Lighting Check (Dec 2 2026 evening): the game's own lit brightness (direct + indirect, from its lighting
    // split) against the scene's brightness here, in flat colours an HDR screenshot keeps apart: green = within 10%
    // (the same units, so its indirect light can be replaced), red = the split brighter than the scene, blue = the
    // split darker (the scene was scaled since, or reflections, fog, glass, emissive were added); dim green / red /
    // blue = within 25%. Grey = unknown there (skin, metals, sky, unmatched shaders); black = no split bound.
    vec4 scene = imageLoad(SceneColorRW, pixel);
    vec3 shown = vec3(0.0);
    if (pc.extra.w > 0.5) {
      const ivec2 lighting_size = textureSize(GameLighting, 0);
      const vec4 split = texelFetch(GameLighting, clamp(pixel, ivec2(0), lighting_size - 1), 0);
      const vec3 kWeights = vec3(0.2126, 0.7152, 0.0722);
      if (split.a >= 0.0) {
        const float indirect = dot(max(split.rgb, vec3(0.0)), kWeights);
        const float lit = split.a + indirect;
        const float scene_luma = dot(max(scene.rgb, vec3(0.0)), kWeights);
        const float ratio = lit / max(scene_luma, 1e-6);
        if (ratio > 0.9 && ratio < 1.1) {
          shown = vec3(0.0, 1.0, 0.0);
        } else if (ratio >= 1.1) {
          shown = ratio < 1.25 ? vec3(0.4, 0.0, 0.0) : vec3(1.0, 0.0, 0.0);
        } else {
          shown = ratio > 0.8 ? vec3(0.0, 0.0, 0.4) : vec3(0.0, 0.0, 1.0);
        }
      } else {
        shown = vec3(0.25);
      }
    }
    imageStore(SceneColorRW, pixel, vec4(shown, scene.a));
    return;
  }
  if (normal_view == 9 || normal_view == 10) {
    // Material Flags (9) / Scene Zones (10) (Dec 2 2026 evening, item 5): the game's own per-pixel material data, as
    // its material shaders write it. Flags: green = an ordinary opaque surface, darker the lower its TAA value (wet
    // surfaces in rain); red added = the object's display flag (bit 24 of its flags); blue = no opaque bit; magenta =
    // skin; dark grey = nothing from the main pass (sky, or hair, glass and effects drawn later over the sky). Zones:
    // one colour per scene zone (the zone picks the game's baked GI grid and exposure). Black = no material data bound.
    vec4 scene = imageLoad(SceneColorRW, pixel);
    vec3 shown = vec3(0.0);
    if (pc.extra.w > 0.5) {
      const ivec2 info_size = textureSize(GameInfo, 0);
      const vec2 info = texelFetch(GameInfo, clamp(pixel, ivec2(0), info_size - 1), 0).rg;
      const uint flags = uint(info.r * 255.0 + 0.5);
      const uint zone = uint(info.g * 255.0 + 0.5);
      // Skin: the game's albedo known (a = 1) with the light split unknown (the skin pass writes no material info).
      bool skin = false;
      if (pc.extra.x > 0.5) {
        const vec4 a = texelFetch(GameAlbedo, clamp(pixel, ivec2(0), textureSize(GameAlbedo, 0) - 1), 0);
        const vec4 split = texelFetch(GameLighting, clamp(pixel, ivec2(0), textureSize(GameLighting, 0) - 1), 0);
        skin = a.a > 0.75 && split.a < 0.0;
      }
      if (skin) {
        shown = vec3(1.0, 0.0, 1.0);
      } else if (flags == 0u) {
        shown = vec3(0.15);
      } else if (normal_view == 9) {
        shown = vec3((flags & 32u) != 0u ? 1.0 : 0.0, float(flags & 15u) / 15.0, (flags & 128u) != 0u ? 0.0 : 1.0);
      } else {
        shown = 0.25 + 0.75 * fract(sin(vec3(float(zone)) * vec3(12.9898, 78.233, 37.719)) * 43758.5453);
      }
    }
    imageStore(SceneColorRW, pixel, vec4(shown, scene.a));
    return;
  }
  if (normal_view == 3 || normal_view == 4) {
    vec4 scene = imageLoad(SceneColorRW, pixel);
    vec3 shown = vec3(0.0);
    float z = texelFetch(ViewZ, pixel, 0).r;
    if (z > 0.0 && z < pc.camera.z) {
      vec3 n;
      if (normal_view == 3) {
        const vec3 rebuilt = RebuiltNormal(pixel);
        if (!any(isnan(rebuilt)) && LoadGameNormalChecked((vec2(pixel) + 0.5) * pc.viewport.zw, rebuilt, n)) {
          shown = n * 0.5 + 0.5;
        }
      } else {
        n = RebuiltNormal(pixel);
        if (!any(isnan(n))) shown = n * 0.5 + 0.5;
      }
    }
    imageStore(SceneColorRW, pixel, vec4(shown, scene.a));
    return;
  }

  vec4 gi;
  if (pc.resolution.z > 0.5) {
    gi = UpsampleGI(pixel);
  } else {
  gi = DenoiseFull(pixel);
  }

  vec3 irradiance = max(gi.rgb, vec3(0.0));
  if (any(isnan(irradiance)) || any(isinf(irradiance))) irradiance = vec3(0.0);
  float visibility = clamp(gi.a, 0.0, 1.0);

  float intensity = pc.composite.x;
  float ao_strength = pc.composite.y;
  int debug_view = int(pc.composite.z + 0.5);

  vec4 scene = imageLoad(SceneColorRW, pixel);
  vec3 color = max(scene.rgb, vec3(0.0));
  // The game's glass show-through (Dec 5 2026, the author: "RT GI is rendering through glass" / "make sure all features handle
  // glass properly"): the game's transparency composite (0x20593E9D, wip\upscaler-2026-12-03) writes
  // Output = glass light + opaque x a, with a (the glass transmittance, 1 = no glass) from its transparency layer. The
  // image this pass reads has alpha 1 everywhere, so the layer itself is copied (glass_copy::TakeLayer). Light our
  // passes add to or take from the solid surfaces is seen through the glass the same way: x a.
  float show_through = 1.0;
  if (pc.extra3.z > 0.5) {
    const float a = texelFetch(GlassLayer, clamp(pixel, ivec2(0), textureSize(GlassLayer, 0) - 1), 0).a;
    if (!isnan(a) && a >= 0.0 && a <= 1.001) show_through = clamp(a, 0.0, 1.0);
  }

  // Detroit renders forward, so no albedo buffer exists. Approximate the
  // surface tint from the lit color's chromaticity at a neutral 0.5 albedo.
  // The hue comes from a 4x4-filtered color level: per-pixel hue in dark,
  // noisy areas flickers, the filtered one is stable.
  vec2 uv = (vec2(pixel) + 0.5) * pc.viewport.zw;
  vec3 tint = max(textureLod(ColorMips, uv, 2.0).rgb, vec3(0.0));
  float peak = max(tint.r, max(tint.g, tint.b));
  vec3 albedo = peak > 1e-6 ? 0.5 * (tint / peak) : vec3(0.5);

  // Relative reflectance: hue alone would give a near-black fabric the same
  // 0.5 albedo as a white wall, so bright neighbours (skin above a dark
  // collar, a hand on a dark tie) bounce onto it at full strength. A surface
  // darker than its surroundings (2x2 vs 16x16 color level) reflects
  // proportionally less. Evenly lit areas keep ~1; the floor keeps some fill
  // in shadows next to lit areas.
  const vec3 kLuma = vec3(0.2126, 0.7152, 0.0722);
  // Compared as geometric means (alpha = log2 luma, see the prefilter): a plain
  // 16x16 mean next to an HDR light tube was so bright that the wall beside
  // it hit the 0.3 floor in 16 px blocks. The area is four taps spread +-8 px
  // (as in the main pass) so it varies smoothly instead of stepping at blocks.
  vec2 area_step = 8.0 * pc.viewport.zw;
  float self_log = textureLod(ColorMips, uv, 1.0).a;
  float area_log = 0.25 * (textureLod(ColorMips, uv + vec2(-area_step.x, -area_step.y), 4.0).a
                           + textureLod(ColorMips, uv + vec2(area_step.x, -area_step.y), 4.0).a
                           + textureLod(ColorMips, uv + vec2(-area_step.x, area_step.y), 4.0).a
                           + textureLod(ColorMips, uv + vec2(area_step.x, area_step.y), 4.0).a);
  float log_ratio = self_log - area_log;
  float reflectance = isnan(log_ratio) ? 1.0 : sqrt(exp2(clamp(log_ratio, -16.0, 0.0)));
  const vec3 estimate_hue = albedo;
  albedo *= max(reflectance, 0.3);

  // The game's own albedo where its material shaders wrote one (research builds): replaces the estimate.
  // 0 = estimate, 1 = the game's albedo, 2 = no diffuse (metal / unlit: no bounce, as in the game's own GI).
  int albedo_source = 0;
  if (pc.extra.x > 0.5) {
    vec4 game_albedo = texelFetch(GameAlbedo, clamp(pixel, ivec2(0), textureSize(GameAlbedo, 0) - 1), 0);
    if (game_albedo.a > 0.75) {
      albedo = clamp(game_albedo.rgb, vec3(0.0), vec3(1.0));
      albedo_source = 1;
    } else if (game_albedo.a > 0.25) {
      albedo = vec3(0.0);
      albedo_source = 2;
    }
  }

  // Pixels the game's albedo does not cover (mostly hair; see the bounce limit below): no 0.3 floor (Dec 5 2026).
  const bool unknown_albedo = pc.extra.x > 0.5 && albedo_source == 0;
  if (unknown_albedo) albedo = estimate_hue * reflectance;

  float ambient_visibility = mix(1.0, visibility, ao_strength);
  vec3 bounce = irradiance * albedo * intensity;

  // Distance fade: full strength up to half the fade distance, zero at it. Far
  // surfaces are only a few pixels wide per metre, so their GI reads as a glow
  // around lights instead of bounce light.
  if (pc.limits.x > 0.0) {
    float view_z = texelFetch(ViewZ, pixel, 0).r;
    bounce *= 1.0 - smoothstep(0.5 * pc.limits.x, pc.limits.x, view_z);
  }

  // Bounce limit: the added light may not exceed a multiple of the pixel's own
  // luminance (plus a small floor), so a dark pixel is not lifted by bright
  // neighbours, rain highlights or lamps.
  // Pixels the game's albedo does not cover while it is in use (research builds; mostly hair, drawn after the passes
  // that write it) keep the screen-colour guess, which is far too light for dark hair (the author, Dec 2: a white sheen on
  // hair, gone with RT GI off). Their bounce may add at most half the pixel's own brightness, whatever the limit
  // setting (code review, Dec 2; ours: no published rule exists for an unknown albedo).
  // Dec 5 2026 (the author: "make sure RT GI handles hair properly, as it seems to overly brighten it"): the half-brightness
  // cap still left dark hair visibly lifted. For these pixels the estimate now has no 0.3 floor (dark hair beside
  // lighter skin or a wall is as dark as it looks, not 0.3 of the area's colour), and the cap is a quarter.
  // (The floor is dropped above, where the albedo is chosen.)
  if (pc.limits.y > 0.0 || unknown_albedo) {
    float bounce_luma = dot(bounce, kLuma);
    const float multiple = unknown_albedo ? (pc.limits.y > 0.0 ? min(pc.limits.y, 0.25) : 0.25) : pc.limits.y;
    float allowed = multiple * dot(color, kLuma) + pc.limits.z;
    if (bounce_luma > allowed) bounce *= allowed / bounce_luma;
  }

  // Through glass (Dec 5 2026): only the part of the pixel the glass lets through gets the bounce and the occlusion.
  bounce *= show_through;
  vec3 result = color - color * show_through * (1.0 - ambient_visibility) + bounce;

  // With the game's lighting split (Material Colors; Dec 2 2026, the author: "replace instead of add"): the occlusion
  // darkens only the game's own indirect light (its probe GI x albedo, after its AO), never its direct light (sun,
  // lamps) or the reflections it adds later. Occlusion belongs to indirect light only (GTAO, Jimenez et al. 2016);
  // indirect = ambient x visibility + screen-space bounce (visibility bitmask, Therrien et al. 2023). Only matters
  // while the GI's own Ambient Occlusion is above 0 (with the mod's AO feeding the game's, ao_strength is 0 and both
  // forms are equal). Pixels without a split (skin, hair, glass, sky) keep the form above.
  if (pc.extra.w > 0.5 && ambient_visibility < 1.0) {
    const vec4 split = texelFetch(GameLighting, clamp(pixel, ivec2(0), textureSize(GameLighting, 0) - 1), 0);
    if (split.a >= 0.0 && all(greaterThanEqual(split.rgb, vec3(0.0))) && !any(isinf(split.rgb))) {
      const vec3 game_indirect = min(split.rgb * show_through, color);
      result = color - game_indirect * (1.0 - ambient_visibility) + bounce;
    }
  }

  if (debug_view == 1) {
    result = bounce;                          // bounce light only (after fade and limit)
  } else if (debug_view == 2) {
    result = vec3(visibility);                // ambient visibility only
  } else if (debug_view == 6) {
    result = albedo;                          // the albedo the bounce uses (the game's or the estimate)
  } else if (debug_view == 7) {
    // Where the albedo comes from: green = the game's, blue = no diffuse (metal / unlit), red = estimate.
    result = albedo_source == 1 ? vec3(0.0, 0.6, 0.0) : (albedo_source == 2 ? vec3(0.0, 0.0, 0.8) : vec3(0.8, 0.0, 0.0));
    result = mix(result, color * 0.5, 0.35);
  } else if (debug_view == 11) {
    result = vec3(show_through);              // Glass Show-Through (Dec 5 2026): white = no glass, darker = glass
  }
  imageStore(SceneColorRW, pixel, vec4(result, scene.a));
}
