#version 460
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

// Detroit ray-tracing proof of concept (research only; DETROIT_RT_POC builds).
// Writes each instance's transform from the game's object matrices (S_MATRICES._mModelView,
// column-major, read through the buffer's device address), after the frame that wrote them.
// The CPU already filled every instance (structure reference, mask, identity transform);
// jobs without a matrix address keep the identity (cloth: already in the pass's view space).
//
// SPDX-License-Identifier: MIT

layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer ModelView {
  vec4 columns[4];
};

struct Job {
  uint64_t matrix_address;  // 0: keep the identity
  uint instance;
  uint flags;
};

layout(set = 0, binding = 0, std430) readonly buffer Jobs {
  uint job_count;
  uint pad0;
  uint pad1;
  uint pad2;
  Job jobs[];
};

struct Instance {  // VkAccelerationStructureInstanceKHR
  vec4 row0;
  vec4 row1;
  vec4 row2;
  uint custom_index_and_mask;
  uint sbt_offset_and_flags;
  uint reference_low;
  uint reference_high;
};

layout(set = 0, binding = 1, std430) buffer Instances {
  Instance instances[];
};

bool Finite(vec4 v) {
  return !any(isnan(v)) && !any(isinf(v));
}

void main() {
  uint index = gl_GlobalInvocationID.x;
  if (index >= job_count) return;
  Job job = jobs[index];
  if (job.matrix_address == 0ul) return;
  ModelView m = ModelView(job.matrix_address);
  vec4 c0 = m.columns[0];
  vec4 c1 = m.columns[1];
  vec4 c2 = m.columns[2];
  vec4 c3 = m.columns[3];
  vec4 r0 = vec4(c0.x, c1.x, c2.x, c3.x);
  vec4 r1 = vec4(c0.y, c1.y, c2.y, c3.y);
  vec4 r2 = vec4(c0.z, c1.z, c2.z, c3.z);
  if (!Finite(r0) || !Finite(r1) || !Finite(r2)) {
    r0 = vec4(0.0);
    r1 = vec4(0.0);
    r2 = vec4(0.0);
  }
  instances[job.instance].row0 = r0;
  instances[job.instance].row1 = r1;
  instances[job.instance].row2 = r2;
}
