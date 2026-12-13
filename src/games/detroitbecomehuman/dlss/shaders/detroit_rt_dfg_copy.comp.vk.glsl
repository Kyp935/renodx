// Detroit RT glass (Dec 9 2026): copies the game's DFG LUT (its bindless texture 5, the split-sum (scale, bias) its
// glass shaders read at (N.V, roughness)) into DGI's own image once, so the glass pass reads it whatever game set is
// bound (sssr_runtime CopyGlassDfg). Sampled at the texel centres of the destination, bilinear, as the game samples it.
//
// SPDX-License-Identifier: MIT
#version 460

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

// Set 1 (Dec 9 2026 release skim): set 0 stays the game's SSR set (the pipeline layout repeats the game's set 0
// layout), so the trace, glass and GI passes recorded after this copy still see the game's set 0.
layout(set = 1, binding = 0) uniform sampler2D GameDfgLut;
layout(set = 1, binding = 1, rgba16f) uniform writeonly image2D DfgCopy;

void main() {
  const ivec2 size = imageSize(DfgCopy);
  const ivec2 p = ivec2(gl_GlobalInvocationID.xy);
  if (p.x >= size.x || p.y >= size.y) return;
  const vec2 uv = (vec2(p) + 0.5) / vec2(size);
  vec2 v = textureLod(GameDfgLut, uv, 0.0).xy;
  if (any(isnan(v)) || any(isinf(v))) v = vec2(0.0);
  imageStore(DfgCopy, p, vec4(v, 0.0, 1.0));
}
