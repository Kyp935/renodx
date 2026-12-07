#version 460
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

// Detroit ray-tracing research (DETROIT_RT_POC, RtPoc=4): copies a draw's indices (16- or 32-bit,
// from the game's index buffer) into DGI's own 32-bit index buffer, each clamped to the highest
// vertex the bottom-level build declares (maxVertex). A draw whose indices point past its vertices
// (wrong per-draw data) then gives a wrong shape, never a read outside a buffer.
//
// SPDX-License-Identifier: MIT

layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer SourceWords {
  uint words[];
};

layout(buffer_reference, std430, buffer_reference_align = 4) writeonly buffer Target {
  uint values[];
};

layout(push_constant) uniform Copy {
  uint64_t source;   // first index's address (2- or 4-byte aligned)
  uint64_t target;   // DGI's buffer (4-byte aligned)
  uint count;        // indices
  uint index_size;   // 2 or 4
  uint max_vertex;   // clamp
  uint pad;
} p;

void main() {
  const uint i = gl_GlobalInvocationID.x;
  if (i >= p.count) return;
  const uint64_t base = p.source & ~uint64_t(3);
  const uint lead = uint(p.source & uint64_t(3));
  SourceWords source = SourceWords(base);
  uint value;
  if (p.index_size == 2u) {
    const uint byte_offset = lead + 2u * i;
    const uint word = source.words[byte_offset >> 2u];
    value = (byte_offset & 2u) != 0u ? (word >> 16u) : (word & 0xFFFFu);
  } else {
    value = source.words[i];  // 32-bit sources are 4-byte aligned (checked on the CPU)
  }
  Target(p.target).values[i] = min(value, p.max_vertex);
}
