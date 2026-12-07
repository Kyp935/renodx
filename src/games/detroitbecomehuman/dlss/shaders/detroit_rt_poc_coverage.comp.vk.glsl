#version 460
#extension GL_EXT_ray_query : require

// Detroit ray-tracing proof of concept (research only; DETROIT_RT_POC builds).
// Coverage test: rays from the camera into the ray-tracing scene built from the game's own
// buffers; the first hit's distance is compared with the game's depth. The game's view space
// is the instances' space (camera at the origin, looking down -z, y flipped relative to SSGI's
// view space: test 5 found that convention right).
// Instance masks (rt_poc.cpp, test 8): 0x01 normal, 0x02 blended with depth writes, 0x04 no
// depth write without EQUAL (see-through), 0x08 cloth with identity, 0x10 cloth with the
// camera's view, 0x20 / 0x40 the same two for see-through cloth. Four variants are traced:
//   A 0x13 (new: see-through out, cloth with the camera view)  -> pixels, culprits, counts
//   B 0x2F (as test 6)  C 0x0B (see-through out only)  D 0x57 (cloth view only) -> counts
// With counts[31] != 0 only variant A is traced and nothing is counted (a clean trace time).
//
// SPDX-License-Identifier: MIT

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(set = 0, binding = 0) uniform accelerationStructureEXT Scene;
layout(set = 0, binding = 1, r32f) uniform readonly image2D ViewZ;
layout(set = 0, binding = 2, std430) buffer Counters { uint counts[32]; };
layout(set = 0, binding = 3, std140) uniform Params {
  vec4 viewport;     // width, height, 1/width, 1/height
  vec4 ndc_to_view;  // as SSGI
  vec4 camera;       // depth_mul, depth_add, sky_view_z, unused
  vec4 misc;         // x: instance count
} p;

struct Pixel {
  float game_z;   // the game's view distance along -z
  float ray_z;    // the hit's view distance along -z (0: no hit)
  uint kind;      // 0 within 1%, 1 within 5%, 2 nearer, 3 farther, 4 no hit, 5 sky, 6 sky with a hit
  uint instance;  // instance hit (0xFFFFFFFF: none)
};
layout(set = 0, binding = 4, std430) writeonly buffer Pixels { Pixel pixels[]; };
// [i]: variant-A rays that hit instance i in front of the game's surface; [count + i]: behind it.
layout(set = 0, binding = 5, std430) buffer Culprits { uint culprit_hits[]; };

// counts: [0] pixels, [1] sky; per variant v (base 2 + 5 v): +0 within 1%, +1 within 5%,
// +2 nearer, +3 farther, +4 no hit.

uint Trace(vec3 direction, uint mask, out float ray_z, out uint instance, float length_per_z) {
  rayQueryEXT query;
  rayQueryInitializeEXT(query, Scene, gl_RayFlagsOpaqueEXT, mask, vec3(0.0), 0.01, direction, 100000.0);
  while (rayQueryProceedEXT(query)) {
  }
  ray_z = 0.0;
  instance = 0xFFFFFFFFu;
  if (rayQueryGetIntersectionTypeEXT(query, true) != gl_RayQueryCommittedIntersectionTriangleEXT) return 0u;
  ray_z = rayQueryGetIntersectionTEXT(query, true) / length_per_z;
  instance = uint(rayQueryGetIntersectionInstanceCustomIndexEXT(query, true));
  return 1u;
}

// 0 within 1%, 1 within 5%, 2 nearer, 3 farther, 4 no hit
uint Classify(uint hit, float ray_z, float view_z) {
  if (hit == 0u) return 4u;
  float relative = (ray_z - view_z) / max(view_z, 1e-4);
  if (abs(relative) < 0.01) return 0u;
  if (abs(relative) < 0.05) return 1u;
  return relative < 0.0 ? 2u : 3u;
}

void Count(uint variant, uint kind) {
  uint base = 2u + 5u * variant;
  if (kind == 0u) {
    atomicAdd(counts[base + 0u], 1u);
    atomicAdd(counts[base + 1u], 1u);
  } else if (kind == 1u) {
    atomicAdd(counts[base + 1u], 1u);
  } else {
    atomicAdd(counts[base + kind], 1u);
  }
}

void main() {
  ivec2 pixel = ivec2(gl_GlobalInvocationID.xy);
  ivec2 size = ivec2(p.viewport.xy);
  if (any(greaterThanEqual(pixel, size))) return;
  uint index = uint(pixel.y * size.x + pixel.x);
  uint instance_count = uint(p.misc.x);
  float view_z = imageLoad(ViewZ, pixel).r;
  bool timing_only = counts[31] != 0u;
  vec2 uv = (vec2(pixel) + 0.5) * p.viewport.zw;
  vec2 xy = p.ndc_to_view.xy * uv + p.ndc_to_view.zw;
  bool sky = !(view_z > 0.0) || view_z >= p.camera.z;
  vec3 direction = vec3(xy.x, -xy.y, -1.0);
  float length_per_z = length(direction);
  direction /= length_per_z;
  float ray_z;
  uint instance;
  uint hit = Trace(direction, 0x13u, ray_z, instance, length_per_z);
  if (timing_only) {
    Pixel quick;
    quick.game_z = view_z;
    quick.ray_z = ray_z;
    quick.kind = hit;
    quick.instance = instance;
    pixels[index] = quick;
    return;
  }
  atomicAdd(counts[0], 1u);
  uint kind;
  if (sky) {
    atomicAdd(counts[1], 1u);
    kind = hit != 0u ? 6u : 5u;
  } else {
    kind = Classify(hit, ray_z, view_z);
    Count(0u, kind);
    if (kind == 2u && instance < instance_count) atomicAdd(culprit_hits[instance], 1u);
    if (kind == 3u && instance < instance_count) atomicAdd(culprit_hits[instance_count + instance], 1u);
    const uint masks[3] = uint[3](0x2Fu, 0x0Bu, 0x57u);
    for (uint v = 0u; v < 3u; ++v) {
      float other_z;
      uint other_instance;
      uint other_hit = Trace(direction, masks[v], other_z, other_instance, length_per_z);
      Count(v + 1u, Classify(other_hit, other_z, view_z));
    }
  }
  Pixel result;
  result.game_z = sky ? 0.0 : view_z;
  result.ray_z = ray_z;
  result.kind = kind;
  result.instance = instance;
  pixels[index] = result;
}
