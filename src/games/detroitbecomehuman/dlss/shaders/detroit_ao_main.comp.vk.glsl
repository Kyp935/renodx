#version 450

// Detroit XeGTAO - part of the RenoDX Detroit: Become Human add-on.
//
// Portions of this file are derived from XeGTAO
// (https://github.com/GameTechDev/XeGTAO), Copyright (C) 2016-2021 Intel
// Corporation, released under the MIT License. See LICENSE-XeGTAO.md.
//
// SPDX-License-Identifier: MIT

// Pass 2: XeGTAO_MainPass at the game's AO resolution. Normals are rebuilt
// from depth (the game's normals are only captured later in the frame).
// Writes visibility (1 = open, after the final power) and packed edges for the
// denoise pass, which runs in place of the game's HBAO blur.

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

void main() {
  ivec2 pixel = ivec2(gl_GlobalInvocationID.xy);
  ivec2 size = ivec2(pc.ao_viewport.xy);
  if (any(greaterThanEqual(pixel, size))) return;

  vec2 pixel_size = pc.ao_viewport.zw;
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
  if (any(isnan(normal))) normal = view_vec;
  // Pull the sampling origin slightly toward the camera (XeGTAO FP32 bias).
  center = ViewspacePosition(uv, center_z * 0.99999);

  float effect_radius = pc.gtao.x * kRadiusMultiplier;
  float falloff_range = pc.gtao.y * effect_radius;
  float falloff_from = effect_radius * (1.0 - pc.gtao.y);
  float falloff_mul = -1.0 / falloff_range;
  float falloff_add = falloff_from / falloff_range + 1.0;

  // Viewspace size of one AO pixel at this depth.
  vec2 pixel_dir_viewspace_size = center_z * pc.ndc_to_view.xy * pixel_size;
  float screenspace_radius = effect_radius / abs(pixel_dir_viewspace_size.x);
  float visibility = 0.0;
  // Fade out for small screen radii (XeGTAO).
  visibility += clamp((10.0 - screenspace_radius) / 100.0, 0.0, 1.0) * 0.5;
  float min_s = kPixelTooCloseThreshold / screenspace_radius;

  vec2 noise = SpatioTemporalNoise(uvec2(pixel), uint(pc.quality.w));
  float noise_slice = noise.x;
  float noise_sample = noise.y;

  int slice_count = max(int(pc.quality.x + 0.5), 1);
  int steps_per_slice = max(int(pc.quality.y + 0.5), 1);

  for (int slice = 0; slice < slice_count; ++slice) {
    float slice_k = (float(slice) + noise_slice) / float(slice_count);
    float phi = slice_k * kPi;
    float cos_phi = cos(phi);
    float sin_phi = sin(phi);
    // Screen y points down, view y up.
    vec2 omega = vec2(cos_phi, -sin_phi) * screenspace_radius;

    vec3 direction_vec = vec3(cos_phi, sin_phi, 0.0);
    vec3 ortho_direction_vec = direction_vec - dot(direction_vec, view_vec) * view_vec;
    vec3 axis_vec = normalize(cross(ortho_direction_vec, view_vec));
    vec3 projected_normal_vec = normal - axis_vec * dot(normal, axis_vec);
    float sign_norm = sign(dot(ortho_direction_vec, projected_normal_vec));
    float projected_normal_vec_length = length(projected_normal_vec);
    float cos_norm = clamp(dot(projected_normal_vec, view_vec)
                               / max(projected_normal_vec_length, 1e-6),
                           0.0, 1.0);
    float n = sign_norm * FastACos(cos_norm);

    float low_horizon_cos0 = cos(n + kHalfPi);
    float low_horizon_cos1 = cos(n - kHalfPi);
    float horizon_cos0 = low_horizon_cos0;
    float horizon_cos1 = low_horizon_cos1;

    for (int step_index = 0; step_index < steps_per_slice; ++step_index) {
      float step_base_noise =
          float(slice + step_index * steps_per_slice) * 0.6180339887498948482;
      float step_noise = fract(noise_sample + step_base_noise);
      float s = (float(step_index) + step_noise) / float(steps_per_slice);
      s = pow(s, kSampleDistributionPower);
      s += min_s;

      vec2 sample_offset = s * omega;
      float sample_offset_length = length(sample_offset);
      // MIP selection in depth pixels (the AO grid may be coarser than depth).
      float mip_level = clamp(log2(sample_offset_length) + base_mip - kDepthMipSamplingOffset,
                              base_mip, 4.0);
      sample_offset = round(sample_offset) * pixel_size;

      vec2 sample_screen_pos0 = uv + sample_offset;
      float sz0 = SampleViewZ(sample_screen_pos0, mip_level);
      vec3 sample_pos0 = ViewspacePosition(sample_screen_pos0, sz0);

      vec2 sample_screen_pos1 = uv - sample_offset;
      float sz1 = SampleViewZ(sample_screen_pos1, mip_level);
      vec3 sample_pos1 = ViewspacePosition(sample_screen_pos1, sz1);

      vec3 sample_delta0 = sample_pos0 - center;
      vec3 sample_delta1 = sample_pos1 - center;
      float sample_dist0 = length(sample_delta0);
      float sample_dist1 = length(sample_delta1);
      vec3 sample_horizon_vec0 = sample_delta0 / max(sample_dist0, 1e-6);
      vec3 sample_horizon_vec1 = sample_delta1 / max(sample_dist1, 1e-6);

      float weight0 = clamp(sample_dist0 * falloff_mul + falloff_add, 0.0, 1.0);
      float weight1 = clamp(sample_dist1 * falloff_mul + falloff_add, 0.0, 1.0);

      float shc0 = dot(sample_horizon_vec0, view_vec);
      float shc1 = dot(sample_horizon_vec1, view_vec);
      shc0 = mix(low_horizon_cos0, shc0, weight0);
      shc1 = mix(low_horizon_cos1, shc1, weight1);

      horizon_cos0 = max(horizon_cos0, shc0);
      horizon_cos1 = max(horizon_cos1, shc1);
    }

    // Reduce the impact of the projected-normal length on thin occluders (XeGTAO).
    projected_normal_vec_length = mix(projected_normal_vec_length, 1.0, 0.05);

    float h0 = -FastACos(horizon_cos1);
    float h1 = FastACos(horizon_cos0);
    h0 = n + clamp(h0 - n, -kHalfPi, kHalfPi);
    h1 = n + clamp(h1 - n, -kHalfPi, kHalfPi);

    float iarc0 = (cos_norm + 2.0 * h0 * sin(n) - cos(2.0 * h0 - n)) / 4.0;
    float iarc1 = (cos_norm + 2.0 * h1 * sin(n) - cos(2.0 * h1 - n)) / 4.0;
    visibility += projected_normal_vec_length * (iarc0 + iarc1);
  }

  visibility /= float(slice_count);
  visibility = pow(clamp(visibility, 0.0, 1.0), max(pc.gtao.z, 0.0));
  visibility = max(visibility, 0.03);  // disallow total occlusion (XeGTAO)
  if (isnan(visibility)) visibility = 1.0;
  imageStore(OutAO, pixel, vec4(visibility));
}
