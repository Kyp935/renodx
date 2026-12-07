#version 450

// Detroit SSSR reflection cache - close holes.
//
// Carrying texels over frame to frame is a forward scatter: when the camera
// turns, some texels land on the same target (one is lost) and some targets
// get nothing. Left alone those holes pile up and the off-screen part of the
// cache wears away. This pass fills an empty texel from its nearest filled
// neighbour, but only when at least 5 of its 8 neighbours are filled: holes
// inside a surface close, while the edge of the cache's data (at most 3 filled
// neighbours along a straight edge) does not creep outwards.
//
// Which texels are filled is read from the distance keys (4 bytes per texel) instead of
// the positions (16 bytes): a texel holds a surface exactly when its key was set, and the
// key is that surface's distance from the camera, the value the nearest neighbour is
// chosen by. (Texels filled by this pass get no key, so they never fill further holes in
// the same pass.)
//
// SPDX-License-Identifier: MIT

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

// Must match sssr::Constants in sssr_state.hpp (std140, 208 bytes; trailing members may be omitted).
layout(set = 1, binding = 3, std140) uniform SssrParams {
  vec4 trace;
  vec4 extra;
  mat4 inv_view;  // view -> cache space
  mat4 view;      // cache space -> view
  vec4 cache;
  vec4 cache2;    // x: resolution, y: layers
} sp;

layout(set = 1, binding = 4, rgba16f) uniform image2DArray CacheColor;
layout(set = 1, binding = 5, rgba32f) uniform image2DArray CachePosition;
layout(set = 1, binding = 8, r32ui) uniform readonly uimage2DArray CacheKey;

const uint kEmptyKey = 0xFFFFFFFFu;

void main() {
  const ivec3 size = imageSize(CachePosition);
  const ivec2 texel = ivec2(gl_GlobalInvocationID.xy);
  if (any(greaterThanEqual(texel, size.xy))) return;
  const int layers = min(min(int(sp.cache2.y + 0.5), size.z), imageSize(CacheKey).z);
  for (int layer = 0; layer < layers; ++layer) {
    if (imageLoad(CacheKey, ivec3(texel, layer)).x != kEmptyKey) continue;
    int filled = 0;
    uint best_key = kEmptyKey;
    ivec2 best = texel;
    for (int dy = -1; dy <= 1; ++dy) {
      for (int dx = -1; dx <= 1; ++dx) {
        if (dx == 0 && dy == 0) continue;
        const ivec2 n = texel + ivec2(dx, dy);
        if (any(lessThan(n, ivec2(0))) || any(greaterThanEqual(n, size.xy))) continue;
        const uint key = imageLoad(CacheKey, ivec3(n, layer)).x;
        if (key == kEmptyKey) continue;
        ++filled;
        // Keys are the float bits of positive distances, so they order like the distances.
        if (key < best_key) {
          best_key = key;
          best = n;
        }
      }
    }
    if (filled < 5) continue;
    imageStore(CacheColor, ivec3(texel, layer), imageLoad(CacheColor, ivec3(best, layer)));
    imageStore(CachePosition, ivec3(texel, layer), imageLoad(CachePosition, ivec3(best, layer)));
  }
}
