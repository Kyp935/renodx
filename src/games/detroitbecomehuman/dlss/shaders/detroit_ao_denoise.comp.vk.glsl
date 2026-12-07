#version 450

// Detroit XeGTAO - part of the RenoDX Detroit: Become Human add-on.
//
// Portions of this file are derived from XeGTAO
// (https://github.com/GameTechDev/XeGTAO), Copyright (C) 2016-2021 Intel
// Corporation, released under the MIT License. See LICENSE-XeGTAO.md.
//
// SPDX-License-Identifier: MIT

// Pass 3: XeGTAO_Denoise (edge-aware 3x3), recorded in place of the game's
// HBAO blur (0xE9DF0773), whose descriptor set 0 is still bound. Binding 16
// there is the game's OutOcclusion (R8 unorm), which its lighting reads as the
// amount of occlusion (0 = open), so 1 - visibility is written.

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

// Must match xegtao::Constants in xegtao_state.hpp (std140, 112 bytes).
layout(set = 1, binding = 10, std140) uniform AoConstants {
  vec4 ao_viewport;   // AO width, height, 1/width, 1/height (= the game's AO output)
  vec4 depth_size;    // depth width, height, 1/width, 1/height
  vec4 projection;    // HBAO _vfProjSetup.x, _vfProjSetup.y, _vfProjCoef.z, sky view Z
  vec4 ndc_to_view;   // mul.x, mul.y, add.x, add.y (x right, y up)
  vec4 gtao;          // effect radius (m), falloff range (0..1), final power, denoise blur beta
  vec4 quality;       // slice count, steps per slice, depth mip offset (log2 depth/AO), frame index
  vec4 split;         // x: compare split in AO pixels (0 = off); the game's own AO stays left of it, y: exaggerate AO (debug view)
} pc;

layout(set = 1, binding = 8) uniform sampler2D WorkingAO;
layout(set = 1, binding = 9) uniform sampler2D WorkingEdges;
layout(set = 0, binding = 16, r8) uniform writeonly image2D OutOcclusion;  // the game's

// XeGTAO_UnpackEdges
vec4 UnpackEdges(float packed_value) {
  uint packed_bits = uint(packed_value * 255.5);
  vec4 edges_lrtb;
  edges_lrtb.x = float((packed_bits >> 6) & 3u) / 3.0;
  edges_lrtb.y = float((packed_bits >> 4) & 3u) / 3.0;
  edges_lrtb.z = float((packed_bits >> 2) & 3u) / 3.0;
  edges_lrtb.w = float((packed_bits >> 0) & 3u) / 3.0;
  return clamp(edges_lrtb, 0.0, 1.0);
}

ivec2 Clamped(ivec2 pixel) { return clamp(pixel, ivec2(0), ivec2(pc.ao_viewport.xy) - 1); }
float LoadAO(ivec2 pixel) { return texelFetch(WorkingAO, Clamped(pixel), 0).r; }
vec4 LoadEdges(ivec2 pixel) { return UnpackEdges(texelFetch(WorkingEdges, Clamped(pixel), 0).r); }

void main() {
  ivec2 pixel = ivec2(gl_GlobalInvocationID.xy);
  if (any(greaterThanEqual(pixel, ivec2(pc.ao_viewport.xy)))) return;
  // Compare split: the game's own blur already wrote this pixel; leave it.
  if (pc.split.x > 0.0 && float(pixel.x) < pc.split.x) return;

  // Debug view "Raw AO": the main pass's result without the edge-aware blur, so the
  // noise it leaves is visible in the lit scene. The runtime sends a negative beta.
  if (pc.gtao.w < -0.5) {
    float raw = LoadAO(pixel);
    raw = clamp(isnan(raw) ? 1.0 : raw, 0.0, 1.0);
    imageStore(OutOcclusion, pixel, vec4(1.0 - raw, 0.0, 0.0, 0.0));
    return;
  }

  vec4 edges_c = LoadEdges(pixel);
  vec4 edges_l = LoadEdges(pixel + ivec2(-1, 0));
  vec4 edges_r = LoadEdges(pixel + ivec2(1, 0));
  vec4 edges_t = LoadEdges(pixel + ivec2(0, -1));
  vec4 edges_b = LoadEdges(pixel + ivec2(0, 1));

  // Symmetric edges: a neighbour only contributes if both sides agree.
  edges_c *= vec4(edges_l.y, edges_r.x, edges_t.w, edges_b.z);

  // Leak a little across edges where a pixel is almost entirely enclosed, so
  // single-pixel islands still get filtered (XeGTAO).
  const float kLeakThreshold = 2.5;
  const float kLeakStrength = 0.5;
  float edginess = clamp(4.0 - kLeakThreshold - dot(edges_c, vec4(1.0)), 0.0, 1.0)
                   / (4.0 - kLeakThreshold) * kLeakStrength;
  edges_c = clamp(edges_c + edginess, 0.0, 1.0);

  const float kDiagonalWeight = 0.85 * 0.5;
  float weight_tl = kDiagonalWeight * (edges_c.x * edges_l.z + edges_c.z * edges_t.x);
  float weight_tr = kDiagonalWeight * (edges_c.z * edges_t.y + edges_c.y * edges_r.z);
  float weight_bl = kDiagonalWeight * (edges_c.w * edges_b.x + edges_c.x * edges_l.w);
  float weight_br = kDiagonalWeight * (edges_c.y * edges_r.w + edges_c.w * edges_b.y);

  float center_weight = max(pc.gtao.w, 0.0);
  float sum = LoadAO(pixel) * center_weight
              + LoadAO(pixel + ivec2(-1, 0)) * edges_c.x
              + LoadAO(pixel + ivec2(1, 0)) * edges_c.y
              + LoadAO(pixel + ivec2(0, -1)) * edges_c.z
              + LoadAO(pixel + ivec2(0, 1)) * edges_c.w
              + LoadAO(pixel + ivec2(-1, -1)) * weight_tl
              + LoadAO(pixel + ivec2(1, -1)) * weight_tr
              + LoadAO(pixel + ivec2(-1, 1)) * weight_bl
              + LoadAO(pixel + ivec2(1, 1)) * weight_br;
  float weight_sum = center_weight + dot(edges_c, vec4(1.0))
                     + weight_tl + weight_tr + weight_bl + weight_br;
  float visibility = weight_sum > 1e-6 ? sum / weight_sum : LoadAO(pixel);
  visibility = clamp(isnan(visibility) ? 1.0 : visibility, 0.0, 1.0);
  // Debug view "Exaggerated AO": faint occlusion becomes strong, so it is easy to judge.
  if (pc.split.y > 0.5) visibility = pow(visibility, 8.0);

  imageStore(OutOcclusion, pixel, vec4(1.0 - visibility, 0.0, 0.0, 0.0));
}
