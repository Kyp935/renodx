#version 450

// Detroit SSGI - part of the RenoDX Detroit: Become Human add-on.
//
// Portions of this file are derived from XeGTAO
// (https://github.com/GameTechDev/XeGTAO), Copyright (C) 2016-2021 Intel
// Corporation, released under the MIT License. See LICENSE-XeGTAO.md.
// The visibility-bitmask GI gather is an independent implementation of the
// technique described in "Screen Space Indirect Lighting with Visibility
// Bitmask" (Therrien, Levesque, Gilet, 2023).
// The GT-VBGI tracer (GI Method 1) is adapted from the MGSV RenoDX add-on
// (https://github.com/mqhaji/renodx/tree/mgsv/src/games/mgsv/lighting/indirect,
// Copyright (c) 2025 Carlos Lopez Jr., MIT), which adapts Mirko Salm
// (TinyTexel)'s GT-VBGI reference (https://www.shadertoy.com/view/lfdBWn) and
// bjornornorn's GT-VBAO thickness heuristic (https://www.shadertoy.com/view/3clGWB),
// both under their MIT option. See LICENSE-GTVBGI.md.
//
// SPDX-License-Identifier: MIT

// Per-frame constants (128 bytes, std140). A uniform buffer is used instead of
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
  vec4 method;      // gi_method (0 bitmask, 1 GT-VBGI), profile, game_normals (0/1), unused
} pc;

const float kPi = 3.1415926535897932;
const float kHalfPi = 1.5707963267948966;

// Pass 2: horizon-slice gather (XeGTAO structure) with a 32-sector
// visibility bitmask that yields one diffuse bounce and ambient visibility.
// Output: OutGI.rgb = cosine-weighted incoming radiance (before albedo),
//         OutGI.a   = ambient visibility (1 = unoccluded).

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(set = 0, binding = 6) uniform sampler2D ViewZ;        // 5 MIPs, point sampler
layout(set = 0, binding = 25) uniform sampler2D ColorMips;   // HDR linear, 5 box-filtered MIPs
layout(set = 0, binding = 8, rgba16f) uniform writeonly image2D OutGI;
layout(set = 0, binding = 9, r32f) uniform writeonly image2D OutEdges;
layout(set = 0, binding = 26) uniform usampler2D GameNormals;  // captured at the SSR pass

// Game normal (30-bit stereographic + 2 flag bits) in this pass's view space
// (x right, y up, z into the screen; the game's camera looks down -z).
// False where the game wrote none (flags clear) or game normals are off.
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

// The game's normal for this pixel's own surface, unflagged words too (Dec 2 2026, from the RT build): every pixel the
// game's G-buffer draws holds its normal; the flag bits only mark its SSR surfaces (~23 % of pixels; the game's own
// cubemap pass decodes the others too). An unflagged word is used where it roughly agrees with the depth-built normal
// (dot > 0.3, the contact shadows' rule), so a pixel the G-buffer did not draw keeps the depth-built one.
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

const uint kSectorCount = 32u;
// Emitting depth of foreground samples (viewspace units, Detroit: metres).
const float kForegroundLightThickness = 0.05;

// ---- XeGTAO helpers --------------------------------------------------------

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

// XeGTAO_FastACos (input [-1, 1], output [0, PI])
float FastACos(float in_x) {
  float x = abs(in_x);
  float res = (-0.156583 * x + kHalfPi) * sqrt(max(1.0 - x, 0.0));
  return in_x >= 0.0 ? res : kPi - res;
}

// Hilbert curve + R2 sequence spatio-temporal noise (XeGTAO vaGTAO.hlsl).
uint HilbertIndex(uint pos_x, uint pos_y) {
  const uint kHilbertWidth = 64u;
  uint index = 0u;
  for (uint level = kHilbertWidth / 2u; level > 0u; level /= 2u) {
    uint region_x = (pos_x & level) > 0u ? 1u : 0u;
    uint region_y = (pos_y & level) > 0u ? 1u : 0u;
    index += level * level * ((3u * region_x) ^ region_y);
    if (region_y == 0u) {
      if (region_x == 1u) {
        pos_x = (kHilbertWidth - 1u) - pos_x;
        pos_y = (kHilbertWidth - 1u) - pos_y;
      }
      uint temp = pos_x;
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

// Facing test for a GI sample, on full-resolution depth. The gather reads
// coarse depth MIPs, and at a silhouette (a hand in front of a shirt) those
// blend the near and far depths into a phantom surface that seems to face the
// background. Full-resolution depth at the sample point shows the real
// surface: its position and normal (per axis from the neighbour closer in
// depth, so silhouettes don't bend it). Returns 0..1: how much that surface
// faces the receiver at `center`.
float SampleFacing(vec2 sample_uv, vec3 center) {
  vec2 du = vec2(pc.viewport.z, 0.0);
  vec2 dv = vec2(0.0, pc.viewport.w);
  float z_c = textureLod(ViewZ, sample_uv, 0.0).r;
  float z_l = textureLod(ViewZ, sample_uv - du, 0.0).r;
  float z_r = textureLod(ViewZ, sample_uv + du, 0.0).r;
  float z_t = textureLod(ViewZ, sample_uv - dv, 0.0).r;
  float z_b = textureLod(ViewZ, sample_uv + dv, 0.0).r;
  vec3 p = ViewspacePosition(sample_uv, z_c);
  vec3 dx = abs(z_r - z_c) < abs(z_l - z_c)
                ? ViewspacePosition(sample_uv + du, z_r) - p
                : p - ViewspacePosition(sample_uv - du, z_l);
  vec3 dy = abs(z_b - z_c) < abs(z_t - z_c)
                ? ViewspacePosition(sample_uv + dv, z_b) - p
                : p - ViewspacePosition(sample_uv - dv, z_t);
  vec3 n = cross(dx, dy);
  float n_len = length(n);
  vec3 to_receiver = center - p;
  float d_len = length(to_receiver);
  if (!(n_len > 1e-12) || !(d_len > 1e-6)) return 0.0;
  n /= n_len;
  if (dot(n, p) > 0.0) n = -n;  // the visible side faces the camera
  // Lenient: surfaces at a shallow angle to the receiver still count; only
  // faces turned clearly away (the front of a hand vs. the shirt) fail.
  return smoothstep(-0.05, 0.2, dot(n, to_receiver / d_len));
}

// ---- Visibility bitmask (from the paper's description) ----------------------

// Sectors covering the normalized slice-angle interval [lo, hi] in [0, 1].
uint SectorMask(float lo, float hi) {
  uint first = uint(clamp(floor(lo * float(kSectorCount)), 0.0, float(kSectorCount)));
  uint last = uint(clamp(ceil(hi * float(kSectorCount)), 0.0, float(kSectorCount)));
  if (last <= first) return 0u;
  uint count = last - first;
  uint bits = count >= kSectorCount ? 0xFFFFFFFFu : ((1u << count) - 1u);
  return bits << first;
}

// ---- Sample radiance with emitter handling (shared by both GI methods) ------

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

// ---- GI Method 0: visibility bitmask on XeGTAO slices ------------------------

vec4 TraceBitmask(vec2 uv, vec2 pixel_size, int gi_lod, float view_z, vec3 center,
                  vec3 normal, vec3 view_vec, float screenspace_radius, vec2 noise,
                  float sample_luma_limit, float emitter_threshold) {
  float sky_view_z = pc.camera.z;
  float radius = pc.gi.x;
  float thickness = pc.gi.y;
  float slice_count = max(pc.gi.z, 1.0);
  float steps_per_slice = max(pc.gi.w, 1.0);
  float depth_mip_offset = pc.composite.w;
  const float kPixelTooCloseThreshold = 1.3;
  float min_s = kPixelTooCloseThreshold / screenspace_radius;

  vec3 radiance_sum = vec3(0.0);
  float visibility_sum = 0.0;
  float weight_sum = 0.0;

  for (float slice = 0.0; slice < slice_count; slice += 1.0) {
    float phi = ((slice + noise.x) / slice_count) * kPi;
    float cos_phi = cos(phi);
    float sin_phi = sin(phi);
    // Screen-space direction (y down) matching viewspace (cos, sin) (y up).
    vec2 omega = vec2(cos_phi, -sin_phi) * screenspace_radius;

    vec3 direction_vec = vec3(cos_phi, sin_phi, 0.0);
    vec3 ortho_direction_vec = direction_vec - dot(direction_vec, view_vec) * view_vec;
    vec3 axis_vec = normalize(cross(ortho_direction_vec, view_vec));
    vec3 projected_normal = normal - axis_vec * dot(normal, axis_vec);
    float projected_normal_length = length(projected_normal);
    if (projected_normal_length < 1e-4) continue;
    float sign_norm = sign(dot(ortho_direction_vec, projected_normal));
    float cos_norm = clamp(dot(projected_normal, view_vec) / projected_normal_length, 0.0, 1.0);
    float n = sign_norm * FastACos(cos_norm);

    uint occluded = 0u;
    vec3 slice_radiance = vec3(0.0);

    for (float step_index = 0.0; step_index < steps_per_slice; step_index += 1.0) {
      float step_base_noise = (slice + step_index * steps_per_slice) * 0.6180339887498948482;
      float step_noise = fract(noise.y + step_base_noise);
      float s = (step_index + step_noise) / steps_per_slice;
      s = s * s;  // XeGTAO sample distribution power 2
      s += min_s;
      vec2 sample_offset = s * omega;
      // In full-resolution pixels (one GI pixel spans 2^gi_lod of them).
      float mip_level = clamp(log2(length(sample_offset)) + float(gi_lod) - depth_mip_offset,
                              float(gi_lod), 4.0);
      sample_offset = round(sample_offset) * pixel_size;

      for (int side = 0; side < 2; ++side) {
        float side_sign = side == 0 ? 1.0 : -1.0;
        vec2 sample_uv = uv + side_sign * sample_offset;
        if (any(lessThan(sample_uv, vec2(0.0))) || any(greaterThan(sample_uv, vec2(1.0))))
          continue;
        float sample_z = textureLod(ViewZ, sample_uv, mip_level).r;
        if (!(sample_z > 0.0) || sample_z >= sky_view_z) continue;

        vec3 sample_pos = ViewspacePosition(sample_uv, sample_z);
        vec3 front_delta = sample_pos - center;
        float front_length = length(front_delta);
        if (front_length < 1e-5) continue;
        // World-space distance falloff (as in XeGTAO): screen-space neighbours
        // can be metres away in depth (a lamp in front of a far wall). Beyond
        // the effect radius a sample neither occludes nor lights the receiver;
        // the last 40% fades smoothly so no hard edge appears.
        float distance_weight = clamp((radius - front_length) / (0.4 * radius), 0.0, 1.0);
        if (distance_weight <= 0.0) continue;
        vec3 front_dir = front_delta / front_length;
        // The occluder is assumed to extend `thickness` behind its front face.
        vec3 back_pos = sample_pos + normalize(sample_pos) * thickness;
        vec3 back_dir = normalize(back_pos - center);

        float front_angle = side_sign * FastACos(clamp(dot(front_dir, view_vec), -1.0, 1.0));
        float back_angle = side_sign * FastACos(clamp(dot(back_dir, view_vec), -1.0, 1.0));
        // Map hemisphere angles around the projected normal to [0, 1].
        float t_front = clamp((front_angle - n) / kPi + 0.5, 0.0, 1.0);
        float t_back = clamp((back_angle - n) / kPi + 0.5, 0.0, 1.0);
        uint sample_mask = SectorMask(min(t_front, t_back), max(t_front, t_back));

        // Light comes from a thin layer for foreground samples. The thickness
        // guess suits occlusion (furniture, walls), but a hand or a sleeve in
        // front of the receiver is a few cm thick: treated as a 30 cm block of
        // lit skin it fills much of the receiver's view and glows onto it. So
        // samples in front of the receiver emit only from the first few cm
        // behind their visible surface; occlusion keeps the full thickness.
        float in_front = smoothstep(0.02, 0.08, (view_z - sample_z) / view_z);
        uint light_mask = sample_mask;
        if (in_front > 0.0) {
          float light_thickness = mix(thickness, min(thickness, kForegroundLightThickness),
                                      in_front);
          vec3 light_back_dir =
              normalize(sample_pos + normalize(sample_pos) * light_thickness - center);
          float light_back_angle =
              side_sign * FastACos(clamp(dot(light_back_dir, view_vec), -1.0, 1.0));
          float t_light = clamp((light_back_angle - n) / kPi + 0.5, 0.0, 1.0);
          light_mask = SectorMask(min(t_front, t_light), max(t_front, t_light));
        }
        uint newly_covered = light_mask & ~occluded;
        if (newly_covered != 0u) {
          // Coarser color for distant samples (see the prefilter pass). Capped
          // at the 8x8 level: coarser blocks around bright lights show up as
          // visible squares in the bounce.
          float color_mip = clamp(log2(max(length(sample_offset * pc.viewport.xy), 1.0))
                                  - pc.temporal.w, 0.0, 3.0);
          vec3 sample_radiance =
              LoadSampleRadiance(sample_uv, color_mip, sample_luma_limit, emitter_threshold);
          float cos_theta = clamp(dot(normal, front_dir), 0.0, 1.0);
          // Back-face rejection for foreground samples: the colour seen at a
          // sample is its camera-facing side. When the sample lies in front
          // of the receiver (a lit hand in front of a shirt), the side facing
          // the receiver is unseen and usually in shadow, so it may only light
          // the receiver if its visible face points toward it. Samples level
          // with or behind the receiver (walls, floors, foliage) skip the test:
          // there it rejects valid bounce. Occlusion is unaffected.
          if (cos_theta > 0.0) {
            float facing = in_front > 0.0 && !ProfileSkipFacing()
                               ? mix(1.0, SampleFacing(sample_uv, center), in_front)
                               : 1.0;
            slice_radiance += sample_radiance
                              * (float(bitCount(newly_covered)) * cos_theta * distance_weight
                                 * facing);
          }
        }
        occluded |= sample_mask;
      }
    }

    // Each sector spans PI/32 radians; the cosine lobe over a slice integrates
    // to 2, so PI/64 normalizes a fully lit slice of radiance L back to L.
    radiance_sum += slice_radiance * (kPi / 64.0) * projected_normal_length;
    visibility_sum += (1.0 - float(bitCount(occluded)) / float(kSectorCount))
                      * projected_normal_length;
    weight_sum += projected_normal_length;
  }

  vec3 radiance = weight_sum > 0.0 ? radiance_sum / weight_sum : vec3(0.0);
  float visibility = weight_sum > 0.0 ? visibility_sum / weight_sum : 1.0;
  return vec4(radiance, visibility);
}

// ---- GI Method 1: GT-VBGI ----------------------------------------------------
//
// Ground-truth visibility-bitmask GI. Differences from Method 0:
//   * Each mask bit is an equal share of the slice's cosine-weighted measure
//     (CDF sectors), so bounce light needs no per-sample cos term and a fully
//     lit hemisphere of radiance L returns exactly L.
//   * Slice directions are importance-sampled toward the projected normal and
//     every slice then counts equally.
//   * Occluder thickness is guessed per occluder from how far it runs along
//     the search (auto thickness), capped by the Object Thickness setting and
//     scaled by a random 2^(-1..1) that the temporal pass averages.
//   * Only a sample's own slab sends light; the extra sectors that extend the
//     occluder back to where it started block but stay dark (lit-sectors rule).
//   * Samples step exponentially out to the radius, one search per side,
//     sharing one mask per slice so nothing is counted twice.
// Kept from Method 0: the colour input and its emitter handling, the thin
// emitting layer for foreground samples, and their facing test.

const float kVbgiPi = 3.14159265358979323846;

// Sectors [first, end). Empty and full ranges first: a 32-bit shift by 32 is
// undefined.
uint VbgiSectorRange(uint first, uint end) {
  if (end <= first || first >= kSectorCount) return 0u;
  uint high = end < kSectorCount ? ((1u << end) - 1u) : 0xFFFFFFFFu;
  return high & ~((1u << first) - 1u);
}

// Importance-sample a slice direction (in the view-aligned basis) toward the
// projected surface normal (TinyTexel mode 3, asin form).
vec2 VbgiCosineSliceDirection(vec2 normal_xy, float phase) {
  float angle = phase * kVbgiPi;
  vec2 direction = vec2(cos(angle), sin(angle));
  float normal_length = length(normal_xy);
  if (normal_length == 0.0) return direction;
  direction *= dot(direction, normal_xy) < 0.0 ? -1.0 : 1.0;
  vec2 aligned_normal = normal_xy / normal_length;
  float x = direction.x * aligned_normal.y - direction.y * aligned_normal.x;
  float stretch_weight = clamp(normal_length, 0.0, 1.0);
  stretch_weight += (stretch_weight - stretch_weight * stretch_weight) * 0.15;
  float stretch = stretch_weight * (kVbgiPi * 0.5);
  float y = asin(clamp(x * sin(stretch), -1.0, 1.0)) / stretch;
  float aligned_x = sqrt(clamp(1.0 - y * y, 0.0, 1.0));
  return vec2(aligned_x * aligned_normal.x - y * aligned_normal.y,
              y * aligned_normal.x + aligned_x * aligned_normal.y);
}

// Cumulative cosine-weighted measure along a slice; x spans the receiver's
// hemisphere in [0, 1].
// sin_n = sin(normal_angle) and inv_denom = 1 / (4 (cos_n + normal_angle sin_n))
// are per slice, computed once by the caller.
float VbgiSliceCosineCdf(float x, float normal_angle, float cos_n, float sin_n, float inv_denom,
                         bool direction_is_right) {
  if (x <= 0.0 || x >= 1.0) return x;
  float phi = x * kVbgiPi - kVbgiPi * 0.5;
  float constant_weight = direction_is_right ? 3.0 : 1.0;
  float cosine_weight = direction_is_right ? -1.0 : 1.0;
  float angle_weight = direction_is_right ? 4.0 : 0.0;
  return (constant_weight * cos_n + cosine_weight * cos(normal_angle - 2.0 * phi)
          + (angle_weight * normal_angle + cosine_weight * 2.0 * phi + kVbgiPi) * sin_n)
         * inv_denom;
}

// x: sectors the sample blocks (its slab, extended back to the occluder's
// start). y: sectors it lights (its own front-to-light_thickness slab).
uvec2 VbgiCoverage(vec3 sample_point, float thickness, float light_thickness,
                   vec3 occluder_start, vec3 position, vec3 view_direction, float side,
                   float normal_angle, float cos_n, float sin_n, float inv_denom,
                   float sector_offset) {
  // Moving a view-space point back along its camera ray scales it.
  vec3 front = sample_point - position;
  vec3 back = sample_point * (1.0 + thickness / sample_point.z) - position;
  vec3 light_back = sample_point * (1.0 + light_thickness / sample_point.z) - position;
  vec3 start_back = occluder_start * (1.0 + thickness / occluder_start.z) - position;
  vec4 lengths_squared = vec4(dot(front, front), dot(back, back), dot(light_back, light_back),
                              dot(start_back, start_back));
  if (any(lessThan(lengths_squared, vec4(1e-12)))) return uvec2(0u);
  vec4 cosines = clamp(vec4(dot(front, view_direction), dot(back, view_direction),
                            dot(light_back, view_direction), dot(start_back, view_direction))
                           * inversesqrt(lengths_squared),
                       -1.0, 1.0);
  // Front, light back, and the occluder's back (the further of its own back
  // and its start's back).
  // XeGTAO's FastACos (under 0.01 rad error, well below one 1/32 sector) is
  // cheaper than three full acos per sample.
  vec3 horizon = clamp(vec3(FastACos(cosines.x), FastACos(cosines.z),
                            FastACos(min(cosines.y, cosines.w)))
                               * (side / kVbgiPi)
                           + normal_angle / kVbgiPi + 0.5,
                       0.0, 1.0);
  bool right = side > 0.0;
  horizon.x = VbgiSliceCosineCdf(horizon.x, normal_angle, cos_n, sin_n, inv_denom, right);
  horizon.y = VbgiSliceCosineCdf(horizon.y, normal_angle, cos_n, sin_n, inv_denom, right);
  horizon.z = VbgiSliceCosineCdf(horizon.z, normal_angle, cos_n, sin_n, inv_denom, right);
  uvec3 sectors = uvec3(floor(clamp(horizon + sector_offset, 0.0, 1.0) * float(kSectorCount)));
  return side < 0.0
             ? uvec2(VbgiSectorRange(sectors.z, sectors.x), VbgiSectorRange(sectors.y, sectors.x))
             : uvec2(VbgiSectorRange(sectors.x, sectors.z), VbgiSectorRange(sectors.x, sectors.y));
}

vec4 TraceVbgi(ivec2 pixel, int gi_lod, float view_z, vec3 surface_position, vec3 normal,
               float radius_px, float sample_luma_limit, float emitter_threshold) {
  float sky_view_z = pc.camera.z;
  float max_thickness = pc.gi.y;
  float radius = pc.gi.x;
  int slices = int(max(pc.gi.z, 1.0) + 0.5);
  int steps = int(max(pc.gi.w, 1.0) + 0.5);
  float depth_mip_offset = pc.composite.w;
  vec2 full_size = pc.viewport.xy;

  // Move the receiver a little off its surface, toward the camera side of its
  // plane, so rounding of the R32F view depth does not let it shade itself.
  float offset = min(2.0e-5 * view_z, 0.5 * max(dot(normal, -surface_position), 0.0));
  vec3 position = surface_position + normal * offset;
  vec3 view_direction = normalize(-position);
  if (!(position.z > 0.0) || dot(normal, view_direction) < 0.0) return vec4(0.0, 0.0, 0.0, 1.0);

  // Receiver in full-resolution pixels (pixel centres at i + 0.5).
  vec2 ray_start = ((position.xy / position.z - pc.ndc_to_view.zw) / pc.ndc_to_view.xy) * full_size;
  float step_multiplier = pow(radius_px, 1.0 / float(steps));

  // Basis around the view direction; slices rotate about it. view_direction.z
  // is negative (positive view depth), so the basis is never singular.
  float basis_scale = 1.0 / (1.0 - view_direction.z);
  vec3 axis_x = vec3(1.0 - view_direction.x * view_direction.x * basis_scale,
                     -view_direction.x * view_direction.y * basis_scale, view_direction.x);
  vec3 axis_y = vec3(-view_direction.x * view_direction.y * basis_scale,
                     1.0 - view_direction.y * view_direction.y * basis_scale, view_direction.y);
  vec2 normal_xy = vec2(dot(normal, axis_x), dot(normal, axis_y));

  // The view-space length one screen pixel spans at depth 1 along a direction
  // (ViewspacePosition is linear in uv and depth).
  vec2 noise_a = SpatioTemporalNoise(uvec2(pixel), uint(pc.camera.w));
  vec2 noise_b = SpatioTemporalNoise(uvec2(pixel) + uvec2(37u, 23u), uint(pc.camera.w) + 17u);
  // The receiver's own depth texel; a search sample landing on it is skipped.
  ivec2 receiver_texel = pixel;

  float visibility = 0.0;
  vec3 indirect = vec3(0.0);

  for (int slice = 0; slice < slices; ++slice) {
    // Slice angle stratified across slices; the other three values decorrelated
    // per slice with R2 / golden-ratio offsets.
    float fs = float(slice);
    vec4 phases = vec4((fs + noise_a.x) / float(slices),
                       fract(noise_a.y + fs * 0.6180339887498948),
                       fract(noise_b.x + fs * 0.7548776662466927),
                       fract(noise_b.y + fs * 0.5698402909980532));
    vec2 slice_direction = VbgiCosineSliceDirection(normal_xy, phases.x);
    vec3 slice_direction_3d = axis_x * slice_direction.x + axis_y * slice_direction.y;
    // Project the view-space slice direction to a screen direction with the
    // derivative of the projection at this point (ndc_to_view.y is negative,
    // which flips screen Y).
    vec2 screen_direction = vec2(
        full_size.x / pc.ndc_to_view.x * (slice_direction_3d.x - position.x / position.z * slice_direction_3d.z),
        full_size.y / pc.ndc_to_view.y * (slice_direction_3d.y - position.y / position.z * slice_direction_3d.z));
    float screen_length = length(screen_direction);
    if (!(screen_length > 1e-12)) {
      visibility += 1.0;
      continue;
    }
    screen_direction /= screen_length;

    vec3 slice_normal = cross(view_direction, slice_direction_3d);
    vec3 projected_normal = normal - slice_normal * dot(normal, slice_normal);
    float projected_length_squared = dot(projected_normal, projected_normal);
    if (projected_length_squared < 1e-12) {
      visibility += 1.0;
      continue;
    }
    float projected_inverse_length = inversesqrt(projected_length_squared);
    vec3 projected_tangent = cross(slice_normal, projected_normal);
    float cos_n = clamp(dot(projected_normal, view_direction) * projected_inverse_length, 0.0, 1.0);
    float normal_sign = dot(view_direction, projected_tangent) < 0.0 ? -1.0 : 1.0;
    float normal_angle = normal_sign * acos(cos_n);
    float sin_n = sin(normal_angle);
    float inv_denom = 1.0 / (4.0 * (cos_n + normal_angle * sin_n));
    float sector_offset = phases.z / float(kSectorCount);
    float radial_phase = phases.y;
    // Auto thickness (bjornornorn's GT-VBAO heuristic): an occluder is taken
    // to be as thick as it is long along the search, scaled by 2^(-1..1).
    float thickness_scale = exp2(2.0 * phases.w - 1.0);
    vec2 start_uv = ray_start * pc.viewport.zw;
    float gap_scale = length(ViewspacePosition(start_uv + screen_direction * pc.viewport.zw, 1.0)
                             - ViewspacePosition(start_uv, 1.0));

    // A set bit means a nearer sampled surface already owns this angular band.
    // Shared across both sides so GI cannot count it twice.
    uint occupied = 0u;
    for (int side = 0; side < 2 && occupied != 0xFFFFFFFFu; ++side) {
      float side_sign = side == 0 ? -1.0 : 1.0;
      vec2 ray_direction = screen_direction * side_sign;
      float side_phase = side == 0 ? radial_phase : 1.0 - radial_phase;
      float distance_px = pow(step_multiplier, side_phase);
      vec3 occluder_start = position;
      vec3 previous_point = position;
      float previous_distance_px = 0.0;
      float skipped_run = 0.0;
      bool crossed_background = false;
      for (int step_index = 0; step_index < steps; ++step_index) {
        float sample_distance = distance_px;
        distance_px *= step_multiplier;
        float gap_px = sample_distance - previous_distance_px;
        previous_distance_px = sample_distance;

        vec2 sample_px = ray_start + ray_direction * sample_distance;
        if (any(lessThan(sample_px, vec2(0.0))) || any(greaterThanEqual(sample_px, full_size)))
          break;
        // Coarser view depth further out (same rule as Method 0), never finer
        // than the GI resolution.
        int mip = int(clamp(floor(log2(max(sample_distance, 1.0)) - depth_mip_offset),
                            float(gi_lod), 4.0));
        ivec2 mip_size = textureSize(ViewZ, mip);
        ivec2 texel = clamp(ivec2(sample_px) >> mip, ivec2(0), mip_size - 1);
        if (mip == gi_lod && texel == receiver_texel) continue;
        float sample_z = texelFetch(ViewZ, texel, mip).r;
        // Rebuilt at the centre of the texel whose depth was read.
        vec2 sample_uv = (vec2(texel) + 0.5) / vec2(mip_size);

        uint covered = 0u;
        uint lit_sectors = 0u;
        float in_front = 0.0;
        float distance_weight = 0.0;
        vec3 sample_point = vec3(0.0);
        bool is_surface = sample_z > 0.0 && sample_z < sky_view_z;
        if (is_surface) {
          sample_point = ViewspacePosition(sample_uv, sample_z);
          // World-space radius, as in Method 0: a surface metres behind (or in
          // front of) the receiver neither blocks nor lights it - without this
          // a dark pole near the camera took the bright street far behind it
          // as bounce light. The last 40% fades the light smoothly.
          distance_weight = clamp((radius - length(sample_point - position)) / (0.4 * radius),
                                  0.0, 1.0);
          is_surface = distance_weight > 0.0;
        }
        if (!is_surface) {
          // Sky, or out of range: the next surface starts a new occluder.
          crossed_background = true;
        } else {
          vec3 step_offset = sample_point - previous_point;
          step_offset.xy *= thickness_scale;
          float toward_camera = dot(step_offset, view_direction);
          // A new occluder starts at a depth jump or after background.
          if (crossed_background
              || toward_camera * toward_camera > 0.81 * dot(step_offset, step_offset)) {
            occluder_start = sample_point;
            skipped_run = 0.5 * gap_px * sample_z * gap_scale;
          }
          crossed_background = false;
          previous_point = sample_point;
          float thickness = min(thickness_scale * (skipped_run + length(sample_point - occluder_start)),
                                max_thickness);
          // Foreground samples (a hand in front of a shirt) emit only from a
          // thin layer behind their visible surface; occlusion keeps the full
          // slab.
          in_front = smoothstep(0.02, 0.08, (view_z - sample_z) / view_z);
          float light_thickness = mix(thickness, min(thickness, kForegroundLightThickness), in_front);
          uvec2 masks = VbgiCoverage(sample_point, thickness, light_thickness, occluder_start,
                                     position, view_direction, side_sign, normal_angle, cos_n,
                                     sin_n, inv_denom, sector_offset);
          covered = masks.x;
          lit_sectors = masks.y;
        }
        // Gather radiance only for newly covered, lit sectors. Sectors an
        // occluder blocks but its own slab does not light stay dark.
        uint fresh = covered & lit_sectors & ~occupied;
        // Backface rejection with the game's normal at the sample: a surface
        // only sends light into its own hemisphere (TinyTexel / MGSV, using the
        // sample's normal projected into this slice). It still blocks.
        bool have_source_normal = false;
        if (fresh != 0u) {
          vec3 source_normal;
          if (LoadGameNormal(sample_uv, source_normal)) {
            have_source_normal = true;
            vec3 source_projected = source_normal - slice_normal * dot(source_normal, slice_normal);
            float source_length_squared = dot(source_projected, source_projected);
            if (source_length_squared > 1e-12) {
              bool flip_t = dot(projected_tangent, source_normal) < 0.0;
              float source_cos = clamp(dot(projected_normal, source_projected)
                                           * projected_inverse_length
                                           * inversesqrt(source_length_squared),
                                       -1.0, 1.0);
              float cutoff = acos(source_cos) / kVbgiPi;
              if (flip_t) cutoff = 1.0 - cutoff;
              cutoff = VbgiSliceCosineCdf(cutoff, normal_angle, cos_n, sin_n, inv_denom,
                                          cutoff * kVbgiPi - kVbgiPi * 0.5 > normal_angle);
              uint first = uint(floor(clamp(cutoff + sector_offset, 0.0, 1.0) * float(kSectorCount)));
              uint source_mask = VbgiSectorRange(first, kSectorCount);
              if (!flip_t) source_mask = ~source_mask;
              fresh &= source_mask;
            }
          }
        }
        if (fresh != 0u) {
          float color_mip = clamp(log2(max(sample_distance, 1.0)) - pc.temporal.w, 0.0, 3.0);
          vec3 radiance =
              LoadSampleRadiance(sample_uv, color_mip, sample_luma_limit, emitter_threshold);
          // The depth-based facing test is only a stand-in for missing normals.
          float facing = in_front > 0.0 && !have_source_normal && !ProfileSkipFacing()
                             ? mix(1.0, SampleFacing(sample_uv, position), in_front)
                             : 1.0;
          indirect += radiance
                      * (facing * distance_weight * float(bitCount(fresh)) / float(kSectorCount));
        }
        // Rejected or dark light still blocks.
        occupied |= covered;
        if (occupied == 0xFFFFFFFFu) break;
      }
    }
    visibility += 1.0 - float(bitCount(occupied)) / float(kSectorCount);
  }

  float inv_slices = 1.0 / float(slices);
  vec3 bounce = indirect * inv_slices;
  if (any(isnan(bounce)) || any(isinf(bounce))) bounce = vec3(0.0);
  return vec4(clamp(bounce, vec3(0.0), vec3(65504.0)), clamp(visibility * inv_slices, 0.0, 1.0));
}

void main() {
  // Runs at the GI resolution: full, or half per axis (one texel of view-depth
  // MIP 1 per GI pixel). All pixel units below are GI pixels unless noted.
  ivec2 pixel = ivec2(gl_GlobalInvocationID.xy);
  ivec2 size = ivec2(pc.resolution.xy);
  if (any(greaterThanEqual(pixel, size))) return;
  int gi_lod = int(pc.resolution.z + 0.5);
  int gi_method = int(pc.method.x + 0.5);

  vec2 pixel_size = 1.0 / pc.resolution.xy;
  vec2 uv = (vec2(pixel) + 0.5) * pixel_size;

  float view_z = texelFetch(ViewZ, pixel, gi_lod).r;
  float left_z = texelFetch(ViewZ, clamp(pixel + ivec2(-1, 0), ivec2(0), size - 1), gi_lod).r;
  float right_z = texelFetch(ViewZ, clamp(pixel + ivec2(1, 0), ivec2(0), size - 1), gi_lod).r;
  float top_z = texelFetch(ViewZ, clamp(pixel + ivec2(0, -1), ivec2(0), size - 1), gi_lod).r;
  float bottom_z = texelFetch(ViewZ, clamp(pixel + ivec2(0, 1), ivec2(0), size - 1), gi_lod).r;

  vec4 edges = CalculateEdges(view_z, left_z, right_z, top_z, bottom_z);
  imageStore(OutEdges, pixel, vec4(PackEdges(edges)));

  float sky_view_z = pc.camera.z;
  if (!(view_z > 0.0) || view_z >= sky_view_z) {
    imageStore(OutGI, pixel, vec4(0.0, 0.0, 0.0, 1.0));
    return;
  }

  vec3 surface_position = ViewspacePosition(uv, view_z);
  // Dec 10 2026 review: at the screen border the clamped neighbour is this pixel's own depth placed one pixel further
  // out, i.e. a fake surface facing the camera. Leave that side out of the normal (edges only for the normal; the
  // stored edges above are unchanged).
  vec4 normal_edges = edges;
  if (pixel.x == 0) normal_edges.x = 0.0;
  if (pixel.x == size.x - 1) normal_edges.y = 0.0;
  if (pixel.y == 0) normal_edges.z = 0.0;
  if (pixel.y == size.y - 1) normal_edges.w = 0.0;
  vec3 normal = CalculateNormal(
      normal_edges, surface_position,
      ViewspacePosition(uv + vec2(-1.0, 0.0) * pixel_size, left_z),
      ViewspacePosition(uv + vec2(1.0, 0.0) * pixel_size, right_z),
      ViewspacePosition(uv + vec2(0.0, -1.0) * pixel_size, top_z),
      ViewspacePosition(uv + vec2(0.0, 1.0) * pixel_size, bottom_z));
  vec3 view_vec = normalize(-surface_position);
  // A visible surface must face the camera; this makes the result
  // independent of the handedness of the reconstructed cross products.
  if (dot(normal, view_vec) < 0.0) normal = -normal;
  // The game's own normal where it has one: exact at edges and on curved or
  // normal-mapped surfaces, where the depth-rebuilt one is coarse. A shading
  // normal may face slightly away from the camera; mirror its view component
  // for this pixel's integral only (smooth, unlike flipping it).
  vec3 game_normal;
  if (LoadGameNormalChecked(uv, normal, game_normal)) {
    normal = game_normal - 2.0 * min(dot(game_normal, view_vec), 0.0) * view_vec;
    normal = normalize(normal);
  }
  if (any(isnan(normal))) {
    imageStore(OutGI, pixel, vec4(0.0, 0.0, 0.0, 1.0));
    return;
  }

  float radius = pc.gi.x;

  // Viewspace size of one pixel at this depth -> screen-space radius in pixels.
  float pixel_viewspace_size = view_z * abs(pc.ndc_to_view.x) * pixel_size.x;
  // Cap the on-screen radius: for surfaces right in front of the camera the
  // world radius would cover a large part of the screen, spreading the few
  // samples so thin (on coarse depth MIPs) that the result shimmers.
  float screenspace_radius = min(radius / pixel_viewspace_size, pc.resolution.y * 0.2);
  if (screenspace_radius < 1.0) {
    imageStore(OutGI, pixel, vec4(0.0, 0.0, 0.0, 1.0));
    return;
  }

  // Emitter limit (scale-free): a sample may be at most kEmitterRatio times
  // brighter than the average around the receiver. Tiny, very bright emitters
  // (lamp bulbs, LED strips) are rarely hit and the game already lights their
  // surroundings, so unclamped they only add speckle and double lighting.
  // Ordinary surface-to-surface bounce stays far below this. The reference is
  // four taps of the 16x16 level spread +-8 px, so it varies smoothly across
  // the screen instead of stepping at 16 px block borders.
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

  vec4 result;
  if (gi_method == 1) {
    // GT-VBGI steps in full-resolution pixels, exponentially out to the radius.
    float radius_px = screenspace_radius * exp2(float(gi_lod));
    if (radius_px < 2.0) {
      imageStore(OutGI, pixel, vec4(0.0, 0.0, 0.0, 1.0));
      return;
    }
    result = TraceVbgi(pixel, gi_lod, view_z, surface_position, normal, radius_px,
                       sample_luma_limit, emitter_threshold);
    // GT-VBGI weights grazing light strictly by its cosine and gathers about
    // half the bounce of Method 0 at the same Bounce Intensity (Eden Club:
    // GT-VBGI at 400% ~ Bitmask at 200%). Scale it so both methods look
    // alike at one setting.
    const float kVbgiBounceScale = 2.0;
    result.rgb *= kVbgiBounceScale;
  } else {
    // Pull the sampling origin slightly toward the camera (XeGTAO FP32 bias).
    vec3 center = ViewspacePosition(uv, view_z * 0.99999);
    vec2 noise = SpatioTemporalNoise(uvec2(pixel), uint(pc.camera.w));
    result = TraceBitmask(uv, pixel_size, gi_lod, view_z, center, normal, view_vec,
                          screenspace_radius, noise, sample_luma_limit, emitter_threshold);
  }
  imageStore(OutGI, pixel, result);
}
