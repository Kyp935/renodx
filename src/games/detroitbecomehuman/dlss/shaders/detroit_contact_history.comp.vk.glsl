#version 450

// Shadow flicker filter (research builds only, DETROIT_RT_POC; Dec 2 pm). the author in the park: "shadows/lighting is
// flickering at some spots ... similar flickering when contact shadows was on". The shadow mask (RT sun shadows:
// one jittered ray per pixel; Bend's contact shadows: rebuilt every frame on the jittered depth) went straight to
// the apply pass, so pixels at shadow edges flipped between lit and shadowed from frame to frame. This pass keeps
// a per-pixel history of the mask between the mask passes and the apply pass (the apply reads its output).
//
// Source: Microsoft DirectX-Graphics-Samples, D3D12RaytracingRealTimeDenoisedAmbientOcclusion (RTAO temporal
// supersampling, as detroit_ao_rt_history and detroit_ssgi_temporal's RtGiTemporal): window mean / Bessel
// variance (CalculateMeanVarianceCS), reverse reprojection from 2x2 bilinear taps with a depth test
// (TemporalSupersampling_ReverseReprojectCS), history clamped to mean +- max(0.6 x std dev, 0.05), frame count
// x (1 - saturate(4 x clamp change)), + 1 up to the most frames, blend max(1 / count, 1 / most)
// (BlendWithCurrentFrameCS). The mask is 0-1 like AO, so their absolute tolerances apply as they are.
// Ours: the window is 5x5 taps 2 pixels apart (9x9 area) on this surface only (view z within 5 %); motion from the
// game's motion vectors as DGI's SSGI temporal pass reads them (previous uv = uv - motion); most frames 16 (a
// shadow moves with its caster; Microsoft's AO uses 33).
//
// SPDX-License-Identifier: MIT

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

// Bindings: see adapter_shaders.hpp ContactBindings.
layout(set = 0, binding = 0) uniform sampler2D DepthTexture;          // the game's depth; texelFetch only
layout(set = 0, binding = 1, r32f) uniform readonly image2D MaskRaw;  // this frame's mask (kMaskOut), 1 = lit
// Must match contact::Constants in contact_state.hpp (std140, 880 bytes); only the first fields are used.
layout(set = 0, binding = 2, std140) uniform ContactParams {
  vec4 light_coordinate;
  vec4 depth_values;
  vec4 shadow_values;
  ivec4 info;  // dispatch count, shadow debug, width, height
  ivec4 dispatches[8];
  vec4 apply;
  vec4 sun;
  vec4 camera;  // tan_half_fov_x, tan_half_fov_y, near, depth_c
  vec4 shadow_info;
  // x game normals bound; y history valid (0/1); z most frames, negative = hold this frame (the sun jumped: keep the
  // history, leave this frame's mask out; Dec 2 ~3:30 pm); w: bit 0 the Flicker Filter (the mask's history), bit 1
  // (Dec 3 2026) Lamp Shadows' smoothing (only last frame's darkening is carried; the mask passes through)
  vec4 normal_info;
}
u;
// (value, last frame's darkening, frames, view z). y: the darkening the apply pass used (written by it), carried here
// to the same place this frame so the apply pass can limit how fast a darkening changes (Dec 2 pm, second step).
// y = -1: no history here (no limit). Until Dec 2 ~3:10 pm it was 1, which limited growth only.
layout(set = 0, binding = 10) uniform sampler2D HistoryIn;
layout(set = 0, binding = 11, rgba16f) uniform writeonly image2D HistoryOut;
layout(set = 0, binding = 12) uniform sampler2D MotionVectors;          // RG16F, normalized UV

// Detroit's reverse-Z depth: view distance = near / (depth + depth_c); sky = 0 (as detroit_contact_apply).
float ViewZ(ivec2 pixel, ivec2 size) {
  const float depth = texelFetch(DepthTexture, clamp(pixel, ivec2(0), size - 1), 0).r;
  if (!(depth > 0.0)) return 0.0;
  return u.camera.z / max(depth + u.camera.w, 1e-12);
}

void main() {
  const ivec2 size = imageSize(MaskRaw);
  const ivec2 pixel = ivec2(gl_GlobalInvocationID.xy);
  if (any(greaterThanEqual(pixel, size))) return;
  const float raw = clamp(imageLoad(MaskRaw, pixel).r, 0.0, 1.0);
  const float z = ViewZ(pixel, size);
  if (!(z > 0.0) || u.normal_info.w < 0.5) {
    imageStore(HistoryOut, pixel, vec4(raw, -1.0, 0.0, z));  // y -1: no limit (no history here)
    return;
  }

  // This frame's mean and variance around the pixel, on its own surface.
  float s1 = 0.0;
  float s2 = 0.0;
  float n = 0.0;
  for (int y = -2; y <= 2; ++y) {
    for (int x = -2; x <= 2; ++x) {
      const ivec2 p = clamp(pixel + 2 * ivec2(x, y), ivec2(0), size - 1);
      const float pz = ViewZ(p, size);
      if (!(abs(pz - z) <= 0.05 * z)) continue;
      const float v = clamp(imageLoad(MaskRaw, p).r, 0.0, 1.0);
      s1 += v;
      s2 += v * v;
      n += 1.0;
    }
  }
  n = max(n, 1.0);
  const float mean = s1 / n;
  const float variance = n > 1.5 ? max((s2 / n - mean * mean) * (n / (n - 1.0)), 0.0) : 0.0;
  const float most = max(abs(u.normal_info.z), 1.0);
  const bool hold = u.normal_info.z < 0.0;

  // Last frame's filtered value where this point was (motion vectors), 2x2 taps that pass a depth test.
  float frames = 0.0;
  float cached = raw;
  float last_darkening = -1.0;  // no history: no limit in the apply pass
  if (u.normal_info.y > 0.5) {
    const vec2 uv = (vec2(pixel) + 0.5) / vec2(size);
    const vec2 previous_uv = uv - texelFetch(MotionVectors, pixel, 0).xy;
    if (all(greaterThanEqual(previous_uv, vec2(0.0))) && all(lessThanEqual(previous_uv, vec2(1.0)))) {
      const vec2 texel = previous_uv * vec2(size) - 0.5;
      const ivec2 base = ivec2(floor(texel));
      const vec2 f = texel - vec2(base);
      float sum = 0.0;
      float frames_sum = 0.0;
      float darkening_sum = 0.0;
      float darkening_weight = 0.0;
      float weight_sum = 0.0;
      for (int i = 0; i < 4; ++i) {
        const ivec2 offset = ivec2(i & 1, i >> 1);
        const ivec2 tap = clamp(base + offset, ivec2(0), size - 1);
        const float w = (offset.x == 1 ? f.x : 1.0 - f.x) * (offset.y == 1 ? f.y : 1.0 - f.y);
        const vec4 h = texelFetch(HistoryIn, tap, 0);
        if (h.z >= 0.5 && abs(h.w - z) <= 0.03 * z) {
          sum += h.x * w;
          frames_sum += h.z * w;
          weight_sum += w;
          if (h.y >= 0.0) {  // taps without a darkening (-1) are left out
            darkening_sum += min(h.y, 1.0) * w;
            darkening_weight += w;
          }
        }
      }
      if (weight_sum > 1e-3) {
        cached = sum / weight_sum;
        frames = frames_sum / weight_sum;
      }
      if (darkening_weight > 1e-3) last_darkening = darkening_sum / darkening_weight;
    }
  }

  float value = raw;
  const bool mask_filter = (int(u.normal_info.w + 0.5) & 1) != 0;
  if (!mask_filter) {
    frames = 1.0;  // (Dec 3 2026: the lamp smoothing alone: this frame's mask as it is, a valid history point)
  } else if (frames >= 0.5 && hold) {
    value = cached;  // this frame's mask was traced toward a wrong sun
    frames = max(floor(frames + 0.5), 1.0);
  } else if (frames >= 0.5) {
    const float spread = max(0.6 * sqrt(variance), 0.05);
    const float clamped = clamp(cached, mean - spread, mean + spread);
    frames = mix(frames, 0.0, clamp(4.0 * abs(clamped - cached), 0.0, 1.0));
    frames = min(floor(frames + 0.5) + 1.0, most);
    const float a = max(1.0 / frames, 1.0 / most);
    value = mix(clamped, raw, a);
  } else {
    frames = 1.0;
  }
  if (isnan(value) || isinf(value)) value = raw;
  if (isnan(last_darkening)) last_darkening = -1.0;
  imageStore(HistoryOut, pixel, vec4(clamp(value, 0.0, 1.0), last_darkening, frames, z));
}
