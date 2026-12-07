#version 460
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

// Detroit ray-tracing research (DETROIT_RT_POC, RtPoc=4): the size of a new static mesh, for the ghost
// budget's importance (after URTI: apparent size = box / distance). One workgroup per mesh, in DGI's
// build command buffer after the index copy: the largest distance of a vertex from the object's origin
// (object space), over the vertices its own (clamped) indices use, at most 65,536 indices sampled
// evenly (the importance only needs the size roughly). Written to the ghost table's radius array. Since the
// box (Dec 1): also the object-space box, for the same-spot copy check, from up to 2^20 indices.
//
// SPDX-License-Identifier: MIT

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer Words {
  uint words[];
};

layout(buffer_reference, std430, buffer_reference_align = 4) writeonly buffer Radius {
  uint bits;
};

// Same-spot copies (Dec 1, after the copies test: origin + radius called the walls of a room copies of each
// other): the mesh's object-space box, as its centre (xyz) and half diagonal (w; 0 = no vertex). Another
// level of detail of an object has (nearly) its box; parts of one model around a shared origin do not.
layout(buffer_reference, std430, buffer_reference_align = 16) writeonly buffer Box {
  vec4 centre_half;
};

layout(push_constant) uniform Bounds {
  uint64_t vertices;  // the first vertex's position (R32G32B32_SFLOAT)
  uint64_t indices;   // DGI's 32-bit index copy (already clamped to the vertices)
  uint64_t target;    // this mesh id's radius (a float)
  uint count;         // indices
  uint stride;        // vertex stride in bytes (a multiple of 4)
  uint64_t box;       // this mesh id's box (a vec4)
  uint64_t pad;
} p;

shared uint s_best[256];
shared vec3 s_lo[256];
shared vec3 s_hi[256];

void main() {
  const uint lane = gl_LocalInvocationID.x;
  // Up to 2^20 indices (since the box, Dec 1: the box must be exact enough for two levels of detail to
  // match; 65,536 before), evenly spaced above that. Once per new static mesh.
  const uint samples = min(p.count, 1048576u);
  const uint step = samples != 0u ? max(p.count / samples, 1u) : 1u;
  uint best = 0u;  // float bits of the largest length: non-negative floats order like their bits
  vec3 lo = vec3(3.0e38);
  vec3 hi = vec3(-3.0e38);
  Words indices = Words(p.indices);
  for (uint k = lane; k < samples; k += 256u) {
    const uint vertex = indices.words[k * step];
    Words position = Words(p.vertices + uint64_t(vertex) * uint64_t(p.stride));
    const vec3 v = vec3(uintBitsToFloat(position.words[0]), uintBitsToFloat(position.words[1]),
                        uintBitsToFloat(position.words[2]));
    const float r = length(v);
    if (!isnan(r) && !isinf(r)) {
      best = max(best, floatBitsToUint(r));
      lo = min(lo, v);
      hi = max(hi, v);
    }
  }
  s_best[lane] = best;
  s_lo[lane] = lo;
  s_hi[lane] = hi;
  barrier();
  if (lane == 0u) {
    uint m = 0u;
    vec3 all_lo = vec3(3.0e38);
    vec3 all_hi = vec3(-3.0e38);
    for (uint i = 0u; i < 256u; ++i) {
      m = max(m, s_best[i]);
      all_lo = min(all_lo, s_lo[i]);
      all_hi = max(all_hi, s_hi[i]);
    }
    Radius(p.target).bits = m;
    if (p.box != 0ul) {
      Box(p.box).centre_half = all(lessThanEqual(all_lo, all_hi))
                                   ? vec4(0.5 * (all_lo + all_hi), max(0.5 * length(all_hi - all_lo), 1.0e-6))
                                   : vec4(0.0);
    }
  }
}
