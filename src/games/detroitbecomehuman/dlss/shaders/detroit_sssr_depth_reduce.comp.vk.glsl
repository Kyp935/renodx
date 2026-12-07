#version 450

// Detroit SSSR - hierarchical depth pyramid, levels 2..N.
// Reduces the previous pyramid level (set 1 binding 0) into the next
// (set 1 binding 1) with the same nearest-surface (max, reverse Z) rule.
//
// SPDX-License-Identifier: MIT

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(set = 1, binding = 0) uniform sampler2D SrcLevel;
layout(set = 1, binding = 1, r32f) uniform writeonly image2D DstLevel;

void main() {
  const ivec2 dst = ivec2(gl_GlobalInvocationID.xy);
  const ivec2 dst_size = imageSize(DstLevel);
  if (any(greaterThanEqual(dst, dst_size))) return;
  const ivec2 src_size = textureSize(SrcLevel, 0);
  const ivec2 extent = ivec2(1)
      + ivec2(((src_size.x & 1) != 0 && dst.x == dst_size.x - 1) ? 1 : 0,
              ((src_size.y & 1) != 0 && dst.y == dst_size.y - 1) ? 1 : 0);
  const ivec2 origin = dst * 2;
  float nearest = 0.0;
  for (int y = 0; y <= extent.y; ++y) {
    for (int x = 0; x <= extent.x; ++x) {
      const ivec2 texel = min(origin + ivec2(x, y), src_size - 1);
      nearest = max(nearest, texelFetch(SrcLevel, texel, 0).x);
    }
  }
  imageStore(DstLevel, dst, vec4(nearest));
}
