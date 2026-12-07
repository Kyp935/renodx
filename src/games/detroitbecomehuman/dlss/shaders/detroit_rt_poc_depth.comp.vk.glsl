#version 450

// Detroit ray-tracing proof of concept (research only; DETROIT_RT_POC builds).
// Converts this frame's depth (the TAA input, render size) to view distance for the
// coverage test, with the same formula as the SSGI prefilter.
//
// SPDX-License-Identifier: MIT

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(set = 0, binding = 0) uniform sampler2D GameDepth;
layout(set = 0, binding = 1, r32f) uniform writeonly image2D OutViewZ;
layout(set = 0, binding = 2, std140) uniform Params {
  vec4 viewport;     // width, height, 1/width, 1/height
  vec4 ndc_to_view;  // as SSGI: xy = ndc_to_view.xy * uv + ndc_to_view.zw at view z 1
  vec4 camera;       // depth_mul (-near), depth_add (-c), sky_view_z, unused
  vec4 misc;
} p;

void main() {
  ivec2 pixel = ivec2(gl_GlobalInvocationID.xy);
  if (any(greaterThanEqual(pixel, ivec2(p.viewport.xy)))) return;
  float device_depth = texelFetch(GameDepth, pixel, 0).r;
  // Detroit uses reverse-Z: depth = near / view_z - c.
  float view_z = p.camera.x / (p.camera.y - device_depth);
  if (isnan(view_z) || isinf(view_z) || view_z < 0.0) view_z = 3.0e38;
  imageStore(OutViewZ, pixel, vec4(view_z, 0.0, 0.0, 0.0));
}
