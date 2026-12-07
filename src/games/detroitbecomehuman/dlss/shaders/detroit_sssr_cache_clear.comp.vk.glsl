#version 450

// Detroit SSSR reflection cache - clear.
//
// First cache pass of a frame: empties this frame's cache images (every layer)
// and resets the per-texel distance keys used to pick the surfaces stored in
// each direction.
//
// SPDX-License-Identifier: MIT

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(set = 1, binding = 4, rgba16f) uniform writeonly image2DArray CacheColor;
layout(set = 1, binding = 5, rgba32f) uniform writeonly image2DArray CachePosition;
layout(set = 1, binding = 8, r32ui) uniform writeonly uimage2DArray CacheKey;

void main() {
  const ivec3 size = imageSize(CacheKey);
  const ivec2 texel = ivec2(gl_GlobalInvocationID.xy);
  if (any(greaterThanEqual(texel, size.xy))) return;
  for (int layer = 0; layer < size.z; ++layer) {
    imageStore(CacheKey, ivec3(texel, layer), uvec4(0xFFFFFFFFu));
    imageStore(CacheColor, ivec3(texel, layer), vec4(0.0));
    imageStore(CachePosition, ivec3(texel, layer), vec4(0.0, 0.0, 0.0, -1.0));  // w <= 0: empty
  }
}
