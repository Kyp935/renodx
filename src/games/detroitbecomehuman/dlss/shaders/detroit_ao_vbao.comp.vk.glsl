#version 450

// Detroit GT-VBAO - part of the RenoDX Detroit: Become Human add-on.
//
// Portions of this file are derived from XeGTAO
// (https://github.com/GameTechDev/XeGTAO), Copyright (C) 2016-2021 Intel
// Corporation, released under the MIT License. See LICENSE-XeGTAO.md.
// The visibility-bitmask occlusion is adapted from the GI Method 1 tracer in
// detroit_ssgi_main.comp.vk.glsl (see LICENSE-GTVBGI.md): Mirko Salm
// (TinyTexel)'s GT-VBGI reference and bjornornorn's GT-VBAO thickness
// heuristic, via the MGSV RenoDX add-on (MIT).
//
// SPDX-License-Identifier: MIT

// Pass 2 (alternative to detroit_ao_main): ground-truth visibility-bitmask AO
// with automatic occluder thickness, at the game's AO resolution. Same
// bindings and outputs as detroit_ao_main, so the prefilter and the denoise
// that replaces the game's HBAO blur are shared. Normals are rebuilt from depth.
// Occlusion only: no radiance is gathered.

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

layout(set = 1, binding = 5) uniform sampler2D ViewZ;  // 5 MIPs, point sampler
layout(set = 1, binding = 6, r16f) uniform writeonly image2D OutAO;
layout(set = 1, binding = 7, r32f) uniform writeonly image2D OutEdges;

const float kPi = 3.1415926535897932;
const float kHalfPi = 1.5707963267948966;
// XeGTAO defaults.
const float kRadiusMultiplier = 1.457;
const float kSampleDistributionPower = 2.0;
const float kDepthMipSamplingOffset = 3.30;
const float kPixelTooCloseThreshold = 1.3;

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


// ---- Visibility bitmask (GT-VBGI, occlusion only) ----------------------------

const uint kSectorCount = 32u;
// Occluder thickness is guessed from how far a surface runs along the search
// and capped at this multiple of the effect radius.
const float kMaxThicknessRadiusRatio = 1.0;

// Sectors [first, end). Empty and full ranges first: a 32-bit shift by 32 is
// undefined.
uint SectorRange(uint first, uint end) {
  if (end <= first || first >= kSectorCount) return 0u;
  uint high = end < kSectorCount ? ((1u << end) - 1u) : 0xFFFFFFFFu;
  return high & ~((1u << first) - 1u);
}

// Importance-sample a slice direction toward the projected surface normal.
vec2 CosineSliceDirection(vec2 normal_xy, float phase) {
  float angle = phase * kPi;
  vec2 direction = vec2(cos(angle), sin(angle));
  float normal_length = length(normal_xy);
  if (normal_length == 0.0) return direction;
  direction *= dot(direction, normal_xy) < 0.0 ? -1.0 : 1.0;
  vec2 aligned_normal = normal_xy / normal_length;
  float x = direction.x * aligned_normal.y - direction.y * aligned_normal.x;
  float stretch_weight = clamp(normal_length, 0.0, 1.0);
  stretch_weight += (stretch_weight - stretch_weight * stretch_weight) * 0.15;
  float stretch = stretch_weight * kHalfPi;
  float y = asin(clamp(x * sin(stretch), -1.0, 1.0)) / stretch;
  float aligned_x = sqrt(clamp(1.0 - y * y, 0.0, 1.0));
  return vec2(aligned_x * aligned_normal.x - y * aligned_normal.y,
              y * aligned_normal.x + aligned_x * aligned_normal.y);
}

// Cumulative cosine-weighted measure along a slice; x spans the hemisphere in [0, 1].
float SliceCosineCdf(float x, float normal_angle, float cos_n, float sin_n, float inv_denom,
                     bool direction_is_right) {
  if (x <= 0.0 || x >= 1.0) return x;
  float phi = x * kPi - kHalfPi;
  float constant_weight = direction_is_right ? 3.0 : 1.0;
  float cosine_weight = direction_is_right ? -1.0 : 1.0;
  float angle_weight = direction_is_right ? 4.0 : 0.0;
  return (constant_weight * cos_n + cosine_weight * cos(normal_angle - 2.0 * phi)
          + (angle_weight * normal_angle + cosine_weight * 2.0 * phi + kPi) * sin_n)
         * inv_denom;
}

// Sectors a sample blocks: its slab (front to `thickness` behind along the
// camera ray), extended back to where its occluder started.
uint BlockedSectors(vec3 sample_point, float thickness, vec3 occluder_start, vec3 position,
                    vec3 view_direction, float side, float normal_angle, float cos_n,
                    float sin_n, float inv_denom, float sector_offset) {
  vec3 front = sample_point - position;
  vec3 back = sample_point * (1.0 + thickness / sample_point.z) - position;
  vec3 start_back = occluder_start * (1.0 + thickness / occluder_start.z) - position;
  vec3 lengths_squared = vec3(dot(front, front), dot(back, back), dot(start_back, start_back));
  if (any(lessThan(lengths_squared, vec3(1e-12)))) return 0u;
  vec3 cosines = clamp(vec3(dot(front, view_direction), dot(back, view_direction),
                            dot(start_back, view_direction))
                           * inversesqrt(lengths_squared),
                       -1.0, 1.0);
  vec2 horizon = clamp(vec2(FastACos(cosines.x), FastACos(min(cosines.y, cosines.z)))
                               * (side / kPi)
                           + normal_angle / kPi + 0.5,
                       0.0, 1.0);
  bool right = side > 0.0;
  horizon.x = SliceCosineCdf(horizon.x, normal_angle, cos_n, sin_n, inv_denom, right);
  horizon.y = SliceCosineCdf(horizon.y, normal_angle, cos_n, sin_n, inv_denom, right);
  uvec2 sectors = uvec2(floor(clamp(horizon + sector_offset, 0.0, 1.0) * float(kSectorCount)));
  return side < 0.0 ? SectorRange(sectors.y, sectors.x) : SectorRange(sectors.x, sectors.y);
}

void main() {
  ivec2 pixel = ivec2(gl_GlobalInvocationID.xy);
  ivec2 size = ivec2(pc.ao_viewport.xy);
  if (any(greaterThanEqual(pixel, size))) return;

  vec2 pixel_size = pc.ao_viewport.zw;
  vec2 full_size = pc.ao_viewport.xy;
  vec2 uv = (vec2(pixel) + 0.5) * pixel_size;
  float base_mip = pc.quality.z;

  float center_z = SampleViewZ(uv, base_mip);
  float left_z = SampleViewZ(uv - vec2(pixel_size.x, 0.0), base_mip);
  float right_z = SampleViewZ(uv + vec2(pixel_size.x, 0.0), base_mip);
  float top_z = SampleViewZ(uv - vec2(0.0, pixel_size.y), base_mip);
  float bottom_z = SampleViewZ(uv + vec2(0.0, pixel_size.y), base_mip);

  vec4 edges_lrtb = CalculateEdges(center_z, left_z, right_z, top_z, bottom_z);
  imageStore(OutEdges, pixel, vec4(PackEdges(edges_lrtb)));

  // Sky and anything beyond the far range: unoccluded.
  if (!(center_z > 0.0) || center_z >= pc.projection.w) {
    imageStore(OutAO, pixel, vec4(1.0));
    return;
  }

  vec3 surface_position = ViewspacePosition(uv, center_z);
  vec3 normal = CalculateNormal(
      edges_lrtb, surface_position,
      ViewspacePosition(uv - vec2(pixel_size.x, 0.0), left_z),
      ViewspacePosition(uv + vec2(pixel_size.x, 0.0), right_z),
      ViewspacePosition(uv - vec2(0.0, pixel_size.y), top_z),
      ViewspacePosition(uv + vec2(0.0, pixel_size.y), bottom_z));
  vec3 view_vec = normalize(-surface_position);
  if (dot(normal, view_vec) < 0.0) normal = -normal;
  if (any(isnan(normal))) normal = view_vec;

  float radius = pc.gtao.x;
  float max_thickness = radius * kMaxThicknessRadiusRatio;
  float pixel_viewspace_size = center_z * abs(pc.ndc_to_view.x) * pixel_size.x;
  float radius_px = min(radius / pixel_viewspace_size, full_size.y * 0.2);
  if (radius_px < 1.0) {
    imageStore(OutAO, pixel, vec4(1.0));
    return;
  }

  // Move the receiver a little off its surface so depth rounding cannot let it shade itself.
  float offset = min(2.0e-5 * center_z, 0.5 * max(dot(normal, -surface_position), 0.0));
  vec3 position = surface_position + normal * offset;
  vec3 view_direction = normalize(-position);
  if (!(position.z > 0.0) || dot(normal, view_direction) < 0.0) {
    imageStore(OutAO, pixel, vec4(1.0));
    return;
  }

  int slices = max(int(pc.quality.x + 0.5), 1);
  int steps = max(int(pc.quality.y + 0.5), 1) + 1;  // exponential steps need a few more than XeGTAO's
  vec2 ray_start = ((position.xy / position.z - pc.ndc_to_view.zw) / pc.ndc_to_view.xy) * full_size;
  float step_multiplier = pow(radius_px, 1.0 / float(steps));

  // Basis around the view direction; slices rotate about it.
  float basis_scale = 1.0 / (1.0 - view_direction.z);
  vec3 axis_x = vec3(1.0 - view_direction.x * view_direction.x * basis_scale,
                     -view_direction.x * view_direction.y * basis_scale, view_direction.x);
  vec3 axis_y = vec3(-view_direction.x * view_direction.y * basis_scale,
                     1.0 - view_direction.y * view_direction.y * basis_scale, view_direction.y);
  vec2 normal_xy = vec2(dot(normal, axis_x), dot(normal, axis_y));

  vec2 noise_a = SpatioTemporalNoise(uvec2(pixel), uint(pc.quality.w));
  vec2 noise_b = SpatioTemporalNoise(uvec2(pixel) + uvec2(37u, 23u), uint(pc.quality.w) + 17u);

  float visibility = 0.0;
  for (int slice = 0; slice < slices; ++slice) {
    float fs = float(slice);
    vec4 phases = vec4((fs + noise_a.x) / float(slices),
                       fract(noise_a.y + fs * 0.6180339887498948),
                       fract(noise_b.x + fs * 0.7548776662466927),
                       fract(noise_b.y + fs * 0.5698402909980532));
    vec2 slice_direction = CosineSliceDirection(normal_xy, phases.x);
    vec3 slice_direction_3d = axis_x * slice_direction.x + axis_y * slice_direction.y;
    vec2 screen_direction = vec2(
        full_size.x / pc.ndc_to_view.x
            * (slice_direction_3d.x - position.x / position.z * slice_direction_3d.z),
        full_size.y / pc.ndc_to_view.y
            * (slice_direction_3d.y - position.y / position.z * slice_direction_3d.z));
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
    // Auto thickness (bjornornorn's GT-VBAO heuristic): an occluder is taken to
    // be as thick as it is long along the search, scaled by 2^(-1..1); the
    // temporal pass averages the random scale.
    float thickness_scale = exp2(2.0 * phases.w - 1.0);
    vec2 start_uv = ray_start * pc.ao_viewport.zw;
    float gap_scale = length(ViewspacePosition(start_uv + screen_direction * pc.ao_viewport.zw, 1.0)
                             - ViewspacePosition(start_uv, 1.0));

    // A set bit means a nearer sampled surface already blocks this angular band
    // (shared across both sides).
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
        // Coarser depth further out (depth MIPs, same rule as the XeGTAO pass).
        float mip = floor(clamp(log2(max(sample_distance, 1.0)) + base_mip - kDepthMipSamplingOffset,
                                base_mip, 4.0));
        vec2 mip_size = vec2(textureSize(ViewZ, int(mip)));
        vec2 texel = floor(sample_px * pc.ao_viewport.zw * mip_size);
        vec2 sample_uv = (texel + 0.5) / mip_size;
        if (mip == base_mip && ivec2(sample_px) == pixel) continue;
        float sample_z = SampleViewZ(sample_uv, mip);

        uint covered = 0u;
        bool is_surface = sample_z > 0.0 && sample_z < pc.projection.w;
        vec3 sample_point = vec3(0.0);
        if (is_surface) {
          sample_point = ViewspacePosition(sample_uv, sample_z);
          // A surface beyond the radius (in world space) neither blocks nor lights.
          is_surface = length(sample_point - position) < radius;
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
          covered = BlockedSectors(sample_point, thickness, occluder_start, position, view_direction,
                                   side_sign, normal_angle, cos_n, sin_n, inv_denom, sector_offset);
        }
        occupied |= covered;
        if (occupied == 0xFFFFFFFFu) break;
      }
    }
    visibility += 1.0 - float(bitCount(occupied)) / float(kSectorCount);
  }

  visibility /= float(slices);
  visibility = pow(clamp(visibility, 0.0, 1.0), max(pc.gtao.z, 0.0));
  visibility = max(visibility, 0.03);  // disallow total occlusion (as XeGTAO)
  if (isnan(visibility)) visibility = 1.0;
  imageStore(OutAO, pixel, vec4(visibility));
}
