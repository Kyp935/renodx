#version 450

// Detroit frame generation inputs - part of the RenoDX Detroit add-on.
//
// Detroit stores its render targets bottom-up (row 0 is the bottom of the view);
// only the final image is flipped for display. AMD's frame generation matches depth
// and motion vectors against the back buffer, which is top-down, so this pass copies
// the render area of both upside down into private images (top-down). The motion
// vectors' vertical direction is turned around on the CPU side (motion vector scale).
//
// SPDX-License-Identifier: MIT

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(set = 0, binding = 0) uniform sampler2D GameDepth;    // depth aspect
layout(set = 0, binding = 1) uniform sampler2D GameMotion;   // RG16F, normalized UV
layout(set = 0, binding = 2, r32f) uniform writeonly image2D FlippedDepth;
layout(set = 0, binding = 3, rgba16f) uniform writeonly image2D FlippedMotion;

layout(push_constant) uniform Constants {
  ivec2 render_size;
} constants;

void main() {
  ivec2 pixel = ivec2(gl_GlobalInvocationID.xy);
  if (any(greaterThanEqual(pixel, constants.render_size))) return;
  ivec2 source = ivec2(pixel.x, constants.render_size.y - 1 - pixel.y);
  imageStore(FlippedDepth, pixel, vec4(texelFetch(GameDepth, source, 0).r, 0.0, 0.0, 0.0));
  imageStore(FlippedMotion, pixel, vec4(texelFetch(GameMotion, source, 0).rg, 0.0, 0.0));
}
