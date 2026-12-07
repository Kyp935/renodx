#version 450

// Detroit SSSR - hierarchical depth pyramid, first level.
//
// Reduces the game's own depth image (set 0 binding 2, the same descriptor the
// game's SSR ray-march uses) into level 1 of the private hi-Z pyramid. Detroit
// uses reverse Z, so the nearest surface of a 2x2 block is its MAX value.
//
// SPDX-License-Identifier: MIT

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(set = 0, binding = 2) uniform sampler2D DepthSampler;
layout(set = 1, binding = 1, r32f) uniform writeonly image2D DstLevel;

void main() {
  const ivec2 dst = ivec2(gl_GlobalInvocationID.xy);
  const ivec2 dst_size = imageSize(DstLevel);
  if (any(greaterThanEqual(dst, dst_size))) return;
  const ivec2 src_size = textureSize(DepthSampler, 0);
  // Odd source sizes: the last destination texel also covers the extra row/column.
  const ivec2 extent = ivec2(1)
      + ivec2(((src_size.x & 1) != 0 && dst.x == dst_size.x - 1) ? 1 : 0,
              ((src_size.y & 1) != 0 && dst.y == dst_size.y - 1) ? 1 : 0);
  const ivec2 origin = dst * 2;
  float nearest = 0.0;
  for (int y = 0; y <= extent.y; ++y) {
    for (int x = 0; x <= extent.x; ++x) {
      const ivec2 texel = min(origin + ivec2(x, y), src_size - 1);
      nearest = max(nearest, texelFetch(DepthSampler, texel, 0).x);
    }
  }
  imageStore(DstLevel, dst, vec4(nearest));
}
