#version 450

// Detroit normal capture - part of the RenoDX Detroit: Become Human add-on.
//
// Runs at the game's SSR dispatch, with the game's SSR descriptor set 0 still
// bound, and copies its normal target (NormalSSRSampler, R32_UINT, 30-bit
// stereographic normal + 2 flag bits) into a private image that the SSGI
// passes read later in the frame. Reading it through the game's own descriptor
// means the game image's layout is never touched.
//
// SPDX-License-Identifier: MIT

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(set = 0, binding = 1) uniform usampler2D NormalSSRSampler;
layout(set = 1, binding = 1, r32ui) uniform writeonly uimage2D CapturedNormals;

void main() {
  ivec2 pixel = ivec2(gl_GlobalInvocationID.xy);
  ivec2 size = imageSize(CapturedNormals);
  if (any(greaterThanEqual(pixel, size))) return;
  ivec2 source_size = textureSize(NormalSSRSampler, 0);
  ivec2 source = min(pixel, source_size - 1);
  imageStore(CapturedNormals, pixel, uvec4(texelFetch(NormalSSRSampler, source, 0).r, 0u, 0u, 0u));
}
