#version 460
#extension GL_GOOGLE_include_directive : require

// Detroit ray-traced reflections (research only; DETROIT_RT_POC builds, RtPoc=4): ghost scenery,
// pass 1. Every instance slot after this frame's placed instances becomes inactive, so ghosts
// appended by an earlier use of this slot never stay behind. Runs right after the instance pass (they
// write different slots), before the ghost append.
// Inactive = structure reference 0 (Vulkan: such an instance is inactive and left out of the build).
// Until Dec 1 they pointed at the placeholder triangle with the identity transform, i.e. ~3,700
// overlapping instances AT THE CAMERA (view space) that every ray starting at the camera (the
// borrow check) had to step through.
//
// SPDX-License-Identifier: MIT

layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

layout(set = 2, binding = 1, std430) readonly buffer Jobs {
  uint job_count;
  uint capacity;
  uint pad1;
  uint pad2;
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
layout(set = 2, binding = 2, std430) buffer Instances {
  Instance instances[];
};

#include "detroit_rt_scene_ghosts.glsli"

void main() {
  const uint index = gl_GlobalInvocationID.x;
  if (index < min(job_count, capacity) || index >= capacity || index >= uint(instances.length())) return;
  instances[index].row0 = vec4(1.0, 0.0, 0.0, 0.0);
  instances[index].row1 = vec4(0.0, 1.0, 0.0, 0.0);
  instances[index].row2 = vec4(0.0, 0.0, 1.0, 0.0);
  instances[index].custom_index_and_mask = 0u;  // mask 0: never hit
  instances[index].sbt_offset_and_flags = 0u;
  instances[index].reference_low = 0u;   // inactive: not in the top-level structure at all
  instances[index].reference_high = 0u;
}
