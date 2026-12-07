#version 450
// Contact shadows for DGI (Detroit Graphical Improvements): Bend Studio's
// screen-space shadows, ported from HLSL (bend_sss_gpu.h) to GLSL.
//
// Copyright 2023 Sony Interactive Entertainment.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// Modified for DGI (2026): ported to GLSL for Vulkan; Bend's up to 8 dispatches
// of one light are folded into a single dispatch (the per-dispatch wave offsets
// come from the uniform buffer, since the game's push constants must not be
// touched); depth is read with bounds-checked texelFetch (outside = far depth)
// instead of a clamp-to-border sampler; the wave-intrinsic early-out is
// removed; far-depth (sky) pixels are written as lit; writes are bounds-checked.
// The algorithm is otherwise unchanged.

layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

// Shadow length in pixels (Bend's SAMPLE_COUNT). Reads per thread = count / 64 + 2.
layout(constant_id = 0) const int kSampleCount = 60;
const int kWaveSize = 64;
const int kReadCount = kSampleCount / kWaveSize + 2;
const int kHardShadowSamples = 4;  // first samples that may fully shadow a pixel
const int kFadeOutSamples = 8;     // last samples that fade the shadow out

// Bindings: see adapter_shaders.hpp ContactBindings.
layout(set = 0, binding = 0) uniform sampler2D DepthTexture;  // the game's depth; texelFetch only
layout(set = 0, binding = 1, r32f) uniform writeonly image2D OutputTexture;  // 1 = lit
// Must match contact::Constants in contact_state.hpp (std140, 880 bytes).
layout(set = 0, binding = 2, std140) uniform ContactParams {
  // Bend's LightCoordinate: light pixel x, y, its depth (z/w), sign of w.
  vec4 light_coordinate;
  // far depth value, near depth value, surface thickness, bilinear threshold
  vec4 depth_values;
  // shadow contrast, ignore edge pixels (0/1), bilinear sampling offset mode (0/1),
  // precision offset (0/1)
  vec4 shadow_values;
  // dispatch count, debug view (0 off, 1 edge mask, 2 thread index, 3 wave index),
  // output width, output height
  ivec4 info;
  // per folded dispatch: wave offset x, y (pixels), group count y, first flat group index
  ivec4 dispatches[8];
  vec4 apply;   // used by detroit_contact_apply only (to the end of the block)
  vec4 sun;
  vec4 camera;
  vec4 shadow_info;
  vec4 normal_info;
  vec4 cascade_splits[2];
  mat4 cascade_matrices[8];
  mat4 static_matrix;
}
u;

shared float DepthData[kReadCount * kWaveSize];

float ReadDepth(vec2 pixel) {
  const ivec2 p = ivec2(floor(pixel));
  const ivec2 size = textureSize(DepthTexture, 0);
  if (any(lessThan(p, ivec2(0))) || any(greaterThanEqual(p, size))) {
    return u.depth_values.x;  // outside the image = far depth (Bend's border colour)
  }
  return texelFetch(DepthTexture, p, 0).r;
}

// Bend's ComputeWavefrontExtents.
void ComputeWavefrontExtents(
    ivec3 group_id, ivec2 wave_offset, uint thread_id, out vec2 out_delta_xy,
    out vec2 out_pixel_xy, out float out_pixel_distance, out bool out_major_axis_x) {
  ivec2 xy = group_id.yz * kWaveSize + wave_offset;

  // integer light position / fractional component
  const vec2 light_xy = floor(u.light_coordinate.xy) + 0.5;
  const vec2 light_xy_fraction = u.light_coordinate.xy - light_xy;
  const bool reverse_direction = u.light_coordinate.w > 0.0;

  const ivec2 sign_xy = sign(xy);
  const bool horizontal = abs(xy.x + sign_xy.y) < abs(xy.y - sign_xy.x);

  ivec2 axis;
  axis.x = horizontal ? (+sign_xy.y) : 0;
  axis.y = horizontal ? 0 : (-sign_xy.x);

  // Apply wave offset
  xy = axis * group_id.x + xy;
  const vec2 xy_f = vec2(xy);

  // For interpolation to the light centre, only the larger of the two axes matters
  const bool x_axis_major = abs(xy_f.x) > abs(xy_f.y);
  const float major_axis = x_axis_major ? xy_f.x : xy_f.y;

  const float major_axis_start = abs(major_axis);
  const float major_axis_end = abs(major_axis) - float(kWaveSize);

  float ma_light_frac = x_axis_major ? light_xy_fraction.x : light_xy_fraction.y;
  ma_light_frac = major_axis > 0.0 ? -ma_light_frac : ma_light_frac;

  // back in to screen direction
  const vec2 start_xy = xy_f + light_xy;

  // For the innermost ring, interpolate to a pixel-centred UV so the UV->pixel
  // rounding doesn't skip output pixels
  const vec2 end_xy =
      mix(u.light_coordinate.xy, start_xy,
          (major_axis_end + ma_light_frac) / (major_axis_start + ma_light_frac));

  // The major axis should be a round number
  const vec2 xy_delta = start_xy - end_xy;

  // Inverse the read order when reverse direction is true
  const float thread_step =
      float(thread_id ^ (reverse_direction ? 0u : uint(kWaveSize - 1)));

  out_pixel_xy = mix(start_xy, end_xy, thread_step / float(kWaveSize));
  out_pixel_distance = major_axis_start - thread_step + ma_light_frac;
  out_delta_xy = xy_delta;
  out_major_axis_x = x_axis_major;
}

void main() {
  // Unfold the dispatch: gl_WorkGroupID.y is a flat index over all folded
  // dispatches (each one groups_y * groups_z groups). Uniform per workgroup.
  const int flat_group = int(gl_WorkGroupID.y);
  const int dispatch_count = clamp(u.info.x, 1, 8);
  int d = 0;
  for (int k = 1; k < dispatch_count; ++k) {
    if (flat_group >= u.dispatches[k].w) d = k;
  }
  const ivec4 dispatch_entry = u.dispatches[d];
  const int local_group = flat_group - dispatch_entry.w;
  const int groups_y = max(dispatch_entry.z, 1);
  const ivec3 group_id =
      ivec3(int(gl_WorkGroupID.x), local_group % groups_y, local_group / groups_y);
  const uint thread_id = gl_LocalInvocationID.x;

  const float far_depth = u.depth_values.x;
  const float near_depth = u.depth_values.y;
  const float surface_thickness = u.depth_values.z;
  const float bilinear_threshold = u.depth_values.w;
  const float shadow_contrast = u.shadow_values.x;
  const bool ignore_edge_pixels = u.shadow_values.y > 0.5;
  const bool bilinear_sampling_offset_mode = u.shadow_values.z > 0.5;
  const bool use_precision_offset = u.shadow_values.w > 0.5;
  const int debug_view = u.info.y;

  vec2 xy_delta;
  vec2 pixel_xy;
  float pixel_distance;
  bool x_axis_major;  // major axis is x axis? abs(xy_delta.x) > abs(xy_delta.y)
  ComputeWavefrontExtents(group_id, dispatch_entry.xy, thread_id, xy_delta, pixel_xy,
                          pixel_distance, x_axis_major);

  // Read in the depth values
  float sampling_depth[kReadCount];
  float shadowing_depth[kReadCount];
  float depth_thickness_scale[kReadCount];
  float sample_distance[kReadCount];

  const float direction = -u.light_coordinate.w;
  const float z_sign = near_depth > far_depth ? -1.0 : 1.0;

  bool is_edge = false;
  const vec2 write_xy = floor(pixel_xy);

  for (int i = 0; i < kReadCount; i++) {
    // Depth is sampled twice per pixel per sample and interpolated with an edge
    // detect filter. Interpolation only occurs on the minor axis of the ray -
    // major axis coordinates are at pixel centres.
    const vec2 read_xy = floor(pixel_xy);
    const float minor_axis = x_axis_major ? pixel_xy.y : pixel_xy.x;

    // If a pixel was detected as an edge, optionally (ignore_edge_pixels) leave
    // it out of the shadow
    const float edge_skip = 1e20;  // pushes the value out of range

    float bilinear = fract(minor_axis) - 0.5;
    const float bias = bilinear > 0.0 ? 1.0 : -1.0;
    const vec2 offset_xy = vec2(x_axis_major ? 0.0 : bias, x_axis_major ? bias : 0.0);

    vec2 depths;
    depths.x = ReadDepth(read_xy);
    depths.y = ReadDepth(read_xy + offset_xy);

    // Depth thresholds (bilinear / shadow thickness) are a fraction of the
    // difference between the sampled depth and the far clip depth
    depth_thickness_scale[i] = abs(far_depth - depths.x);

    // If the depth variance is above the threshold, just use point filtering
    const bool use_point_filter =
        abs(depths.x - depths.y) > depth_thickness_scale[i] * bilinear_threshold;

    // For the edge-mask debug view
    if (i == 0) is_edge = use_point_filter;

    if (bilinear_sampling_offset_mode) {
      bilinear = use_point_filter ? 0.0 : bilinear;
      // shadow depth and starting depth are the same in this mode, unless skipping edges
      sampling_depth[i] = mix(depths.x, depths.y, abs(bilinear));
      shadowing_depth[i] =
          (ignore_edge_pixels && use_point_filter) ? edge_skip : sampling_depth[i];
    } else {
      // The pixel starts sampling at this depth
      sampling_depth[i] = depths.x;

      const float edge_depth = ignore_edge_pixels ? edge_skip : depths.x;
      // Any sample in this wavefront may be interpolated towards the bilinear
      // sample, so use a shadowing depth that is further away, based on the
      // difference between the two samples
      const float shadow_depth = depths.x + abs(depths.x - depths.y) * z_sign;

      // Shadows cast from this depth
      shadowing_depth[i] = use_point_filter ? edge_depth : shadow_depth;
    }

    // Store for later
    sample_distance[i] = pixel_distance + float(kWaveSize * i) * direction;

    // Iterate to the next pixel along the ray: kWaveSize pixels further
    pixel_xy += xy_delta * direction;
  }

  // Write the shadow depths to shared memory
  for (int i = 0; i < kReadCount; i++) {
    // Perspective-correct the shadowing depth; in this space all light rays are parallel
    float stored_depth = (shadowing_depth[i] - u.light_coordinate.z) / sample_distance[i];

    if (i != 0) {
      // Within sampling distance of the light, extended reads can overshoot the
      // light coordinate; ignore those samples
      stored_depth = sample_distance[i] > 0.0 ? stored_depth : 1e10;
    }

    DepthData[i * kWaveSize + int(thread_id)] = stored_depth;
  }

  // Every thread reaches this barrier (no early exit above).
  barrier();

  const ivec2 out_xy = ivec2(write_xy);
  if (any(lessThan(out_xy, ivec2(0))) || any(greaterThanEqual(out_xy, u.info.zw))) return;

  float start_depth = sampling_depth[0];

  // Sky / far plane: nothing to shadow (and the depth scale below would divide by 0).
  if (abs(start_depth - far_depth) <= 1e-7 * max(abs(near_depth - far_depth), 1e-20)
      && debug_view == 0) {
    imageStore(OutputTexture, out_xy, vec4(1.0));
    return;
  }

  // lerp away from far depth by a tiny fraction?
  if (use_precision_offset) start_depth = mix(start_depth, far_depth, -1.0 / 65535.0);

  // perspective-correct the depth
  start_depth = (start_depth - u.light_coordinate.z) / sample_distance[0];

  // Start by reading the next value
  const int sample_index = int(thread_id) + 1;

  vec4 shadow_value = vec4(1.0);
  float hard_shadow = 1.0;

  // Inverse of how large the shadowing window is for the projected sample data.
  // All values in DepthData are scaled by 1 / sample_distance, so all light
  // directions become parallel; the multiply by sample_distance[0] compensates
  // for that divide. 1 / surface_thickness applies the chosen thickness, and
  // 1 / depth_thickness_scale[0] because the thickness is a fraction of the
  // remaining depth to the far clip. min() keeps a minimum window width very
  // close to the light; + direction biases the centre pixel to fully lit or shadowed.
  const float depth_scale = min(sample_distance[0] + direction, 1.0 / surface_thickness)
                            * sample_distance[0] / depth_thickness_scale[0];

  start_depth = start_depth * depth_scale - z_sign;

  // The first hard-shadow samples: a single pixel can produce a full shadow
  for (int i = 0; i < kHardShadowSamples; i++) {
    const float depth_delta = abs(start_depth - DepthData[sample_index + i] * depth_scale);
    // distance of the sample closest to the reference depth
    hard_shadow = min(hard_shadow, depth_delta);
  }

  // The main shadow samples, accumulated into 4 values whose average softens
  // single-pixel shadows
  for (int i = kHardShadowSamples; i < kSampleCount - kFadeOutSamples; i++) {
    const float depth_delta = abs(start_depth - DepthData[sample_index + i] * depth_scale);
    shadow_value[i & 3] = min(shadow_value[i & 3], depth_delta);
  }

  // Final fade-out samples
  for (int i = kSampleCount - kFadeOutSamples; i < kSampleCount; i++) {
    const float depth_delta = abs(start_depth - DepthData[sample_index + i] * depth_scale);
    const float fade_out = float(i + 1 - (kSampleCount - kFadeOutSamples))
                           / float(kFadeOutSamples + 1) * 0.75;
    shadow_value[i & 3] = min(shadow_value[i & 3], depth_delta + fade_out);
  }

  // Contrast: 0 means a sample matched the reference depth exactly (full shadow);
  // the boost lets near matches shadow fully too.
  shadow_value = clamp(shadow_value * shadow_contrast + (1.0 - shadow_contrast), 0.0, 1.0);
  hard_shadow = clamp(hard_shadow * shadow_contrast + (1.0 - shadow_contrast), 0.0, 1.0);

  // Average of the 4 values reduces aliasing noise from the source depth
  float result = dot(shadow_value, vec4(0.25));

  // The first samples can always produce a hard shadow
  result = min(hard_shadow, result);

  if (debug_view == 1) result = is_edge ? 1.0 : 0.0;
  if (debug_view == 2) result = float(thread_id) / float(kWaveSize);
  if (debug_view == 3) result = fract(float(group_id.x) / float(kWaveSize));

  imageStore(OutputTexture, out_xy, vec4(result));
}
