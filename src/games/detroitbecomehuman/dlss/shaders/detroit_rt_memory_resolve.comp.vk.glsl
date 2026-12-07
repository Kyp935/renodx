#version 460
#extension GL_EXT_ray_query : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_GOOGLE_include_directive : require

// Detroit RT reflections (research only; DETROIT_RT_POC, RtPoc=4): the colour memory resolve.
// Recorded by the RT reflection pass right after the memory fill (sssr_runtime.cpp RecordRt), when
// averaging is on (RtPocMemoryAverage). After NVIDIA SHaRC (SharcCommon.h, SharcResolveEntry; source
// check Dec 1): the fill summed every sample of this frame per cell (second half of the memory
// buffer); here each cell with samples takes this frame's mean, blended with what it held weighted
// by the frames averaged so far (a running mean over the first kMemoryAverageFrames frames, then
// 1 / (kMemoryAverageFrames + 1) per frame), and the sums are cleared for the next frame. SHaRC
// weights by sample counts and caps the accumulated frames the same way; it also resolves every
// entry each frame (cells without samples return at once).
// Dec 4 2026 (the elevator ceiling and hallway flicker): with colour averaging (kColourAverageFlag) the same pass also
// resolves the object colours (the trace's on-screen hits) and the surface colours (the fill's camera rays), whose
// sums the trace and the fill left in rt_colour_accum. Until then each of their samples wrote its entry directly and
// the last writer of a frame won: one bright lamp pixel pulled a triangle group's colour far up for a few frames,
// and a group near the mirror cut-off switched its mark from frame to frame.
//
// SPDX-License-Identifier: MIT

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

#define RT_AIM 0
#include "detroit_rt_common.glsli"

// About half a second at 30 fps: lights and screens that change still show within a few frames, while
// a cell no longer swings with the few pixels one fill visits.
const uint kMemoryAverageFrames = 16u;

// Object colours: this frame's mean, weighted by its samples against those averaged so far (at most 64), as
// ObjectColourLearn's running mean of the first 64 samples, then 1/64 per sample.
void ResolveObjectColour(uint id) {
  const uint a = 4u * id;
  if (a + 3u >= uint(rt_colour_accum.length())) return;
  const uint taken = rt_colour_accum[a + 3u];
  if (taken == 0u) return;
  const vec3 sum = vec3(uintBitsToFloat(rt_colour_accum[a]), uintBitsToFloat(rt_colour_accum[a + 1u]),
                        uintBitsToFloat(rt_colour_accum[a + 2u]));
  rt_colour_accum[a] = 0u;
  rt_colour_accum[a + 1u] = 0u;
  rt_colour_accum[a + 2u] = 0u;
  rt_colour_accum[a + 3u] = 0u;
  if (id == 0u || id >= uint(rt_alive_ids.length())) return;
  const uint samples = min(taken, kMemoryMaxSamplesPerFrame);
  const vec3 mean = sum / float(samples);
  if (any(isnan(mean)) || any(isinf(mean))) return;
  const uint gen = rt_alive_ids[id].z;
  const uvec4 e = rt_object_colour[id];
  uint n = e.w == gen ? (e.y >> 16u) : 0u;
  vec3 m = clamp(mean, vec3(0.0), vec3(60000.0));
  if (n != 0u) {
    const vec3 old = vec3(unpackHalf2x16(e.x), unpackHalf2x16(e.y & 0xFFFFu).x);
    if (!any(isnan(old)) && !any(isinf(old))) m = mix(old, m, float(samples) / float(min(n, 64u) + samples));
  }
  n = min(n + samples, 65535u);
  rt_object_colour[id] = uvec4(packHalf2x16(m.rg), (packHalf2x16(vec2(m.b, 0.0)) & 0xFFFFu) | (n << 16u),
                               MemoryRecord(), gen);
}

// Surface colours: as the memory cells, a running mean over the first kSurfaceAverageFrames frames, then
// 1 / (kSurfaceAverageFrames + 1) per frame; the mirror score moves towards this frame's share of mostly-reflection
// samples at the same rate, with SurfaceColourInject's 0.6 / 0.4 marks.
void ResolveSurfaceColour(uint s) {
  const uint a = kSurfaceAccumBase + 4u * s;
  if (a + 3u >= uint(rt_colour_accum.length())) return;
  const uint counts = rt_colour_accum[a + 3u];
  if (counts == 0u) return;
  const vec3 sum = vec3(uintBitsToFloat(rt_colour_accum[a]), uintBitsToFloat(rt_colour_accum[a + 1u]),
                        uintBitsToFloat(rt_colour_accum[a + 2u]));
  rt_colour_accum[a] = 0u;
  rt_colour_accum[a + 1u] = 0u;
  rt_colour_accum[a + 2u] = 0u;
  rt_colour_accum[a + 3u] = 0u;
  const uvec4 e = rt_surface_colour[s];
  if (e.x == 0u) return;
  const uint id = e.x >> 18u;
  if (id >= uint(rt_alive_ids.length())) return;
  const uint gen = rt_alive_ids[id].z;
  const uint taken = min(counts & 0xFFFFFFu, kMemoryMaxSamplesPerFrame);
  if (taken == 0u) return;
  const uint mirror_samples = min(counts >> 24u, taken);
  const uint colour_samples = taken - mirror_samples;
  // An earlier resolve (or direct write) of this mesh generation: average with it (else this frame sets both).
  const bool earlier = e.w == gen && (e.z >> 16u) != 0u;
  const bool had_colour = earlier && (e.z & kSurfaceHasColourBit) != 0u;
  uint frames = earlier ? ((e.z >> kSurfaceFramesShift) & 31u) : 0u;
  if (earlier && frames == 0u) frames = kSurfaceAverageFrames;  // written by the direct rule: settled
  const float rate = 1.0 / float(min(frames, kSurfaceAverageFrames) + 1u);
  vec3 m = had_colour ? UnpackRgb9e5(e.y) : vec3(0.0);
  bool has_colour = had_colour;
  if (colour_samples != 0u) {
    const vec3 mean = sum / float(colour_samples);
    if (!any(isnan(mean)) && !any(isinf(mean))) {
      const vec3 c = clamp(mean, vec3(0.0), vec3(60000.0));
      m = had_colour ? mix(m, c, rate) : c;
      has_colour = true;
    }
  }
  const float share = float(mirror_samples) / float(taken);
  const float score = earlier ? mix(float((e.z >> 1u) & 0x1FFu) / kSurfaceScoreMax, share, rate) : share;
  const bool was_mirror = earlier && (e.z & kSurfaceMirrorBit) != 0u;
  const bool mirror = was_mirror ? score > 0.4 : score > 0.6;
  const uint stamp = max(MemoryRecord() & 0xFFFFu, 1u);  // 0 = never written
  const uint low = (has_colour ? kSurfaceHasColourBit : 0u)
                   | (uint(clamp(score, 0.0, 1.0) * kSurfaceScoreMax + 0.5) << 1u)
                   | (min(frames + 1u, kSurfaceAverageFrames) << kSurfaceFramesShift) | (mirror ? kSurfaceMirrorBit : 0u);
  rt_surface_colour[s] = uvec4(e.x, PackRgb9e5(m), low | (stamp << 16u), gen);
}

void main() {
  const uint s = gl_GlobalInvocationID.x;
  if (ColourAverageOn()) {
    if (s < kObjectColourIds) ResolveObjectColour(s);
    if (s < kSurfaceEntries) ResolveSurfaceColour(s);
  }
  if (s >= kMemoryCells) return;
  const uint taken = rt_memory_accum[4u * s + 3u];
  if (taken == 0u) return;
  const uint samples = min(taken, kMemoryMaxSamplesPerFrame);  // only these added their colour (fill)
  const vec3 sum = vec3(uintBitsToFloat(rt_memory_accum[4u * s]), uintBitsToFloat(rt_memory_accum[4u * s + 1u]),
                        uintBitsToFloat(rt_memory_accum[4u * s + 2u]));
  rt_memory_accum[4u * s] = 0u;
  rt_memory_accum[4u * s + 1u] = 0u;
  rt_memory_accum[4u * s + 2u] = 0u;
  rt_memory_accum[4u * s + 3u] = 0u;
  if (rt_memory[s].key == 0u) return;
  const vec3 mean = sum / float(samples);
  if (any(isnan(mean)) || any(isinf(mean))) return;
  const uint stamp = rt_memory[s].stamp;
  const uint frames = stamp >> 24u;
  const uint b_normal = rt_memory[s].b_normal;
  vec3 colour = clamp(mean, vec3(0.0), vec3(60000.0));
  if (frames != 0u) {
    const vec3 old = vec3(unpackHalf2x16(rt_memory[s].rg), unpackHalf2x16(b_normal & 0xFFFFu).x);
    if (!any(isnan(old)) && !any(isinf(old))) {
      colour = mix(old, colour, 1.0 / float(min(frames, kMemoryAverageFrames) + 1u));
    }
  }
  rt_memory[s].rg = packHalf2x16(colour.rg);
  rt_memory[s].b_normal = (packHalf2x16(vec2(colour.b, 0.0)) & 0xFFFFu) | (b_normal & 0xFFFF0000u);
  rt_memory[s].stamp = MemoryStamp(MemoryRecord(), min(frames + 1u, kMemoryAverageFrames));
}
