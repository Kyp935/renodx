#version 450

// Detroit RT GI import (research only; DETROIT_RT_POC, Dec 2): runs in DGI's SSGI chain
// (adapter_runtime.cpp RecordSsgi) in place of SSGI's own trace (detroit_ssgi_main) when RT GI is on,
// also with SSGI switched off. It takes the RT GI image (detroit_rt_gi, traced at the RT reflection
// pass at a lower resolution) and writes SSGI's working images, so SSGI's temporal pass, denoiser
// and composite do the rest:
//   OutGI.rgb = cosine-weighted incoming light before albedo (the RT result, upsampled with a depth
//               test: a GI sample at another depth than this pixel is not used), OutGI.a = 1 (no
//               ambient occlusion from here: RTAO has its own pass);
//   OutEdges  = XeGTAO's packed depth edges, exactly as detroit_ssgi_main writes them.
//
// Portions (CalculateEdges, PackEdges) are derived from XeGTAO (https://github.com/GameTechDev/XeGTAO),
// Copyright (C) 2016-2021 Intel Corporation, released under the MIT License. See LICENSE-XeGTAO.md.
//
// SPDX-License-Identifier: MIT

// Must match ssgi::Constants (ssgi_state.hpp); only these fields are read.
layout(set = 0, binding = 13, std140) uniform SsgiConstants {
  vec4 viewport;    // width, height, 1/width, 1/height
  vec4 ndc_to_view; // mul.x, mul.y, add.x, add.y
  vec4 camera;      // depth_mul, depth_add, sky_view_z, noise_index
  vec4 gi;
  vec4 composite;
  vec4 temporal;
  vec4 resolution;  // gi_width, gi_height, gi_lod (0 full, 1 half), second_bounce_gain
  vec4 method;
  vec4 limits;
  vec4 svgf;
  vec4 extra;
  vec4 extra2;      // y: bit 0 the pre-blur (history fix) below, bit 1 the spike filter, bit 2 unknown light kept,
                    // bit 3 the pre-blur always on at full radius (the seamless gather, Dec 5 2026)
                    // (below and detroit_ssgi_temporal; Dec 4 2026); z: the pre-blur's radius
                    // in RT samples; w: the history length (frames) at which it has faded out
} pc;

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(set = 0, binding = 6) uniform sampler2D ViewZ;  // 5 MIPs, point sampler
layout(set = 0, binding = 8, rgba16f) uniform writeonly image2D OutGI;
layout(set = 0, binding = 9, r32f) uniform writeonly image2D OutEdges;
layout(set = 0, binding = 47) uniform sampler2D RtGi;  // detroit_rt_gi's output (a: view depth, see there)
// Last frame's GI history (the pre-blur's history length): as detroit_ssgi_temporal.
layout(set = 0, binding = 14) uniform sampler2D MotionVectors;   // RG16F, normalized UV
layout(set = 0, binding = 16) uniform sampler2D HistoryDepth;
layout(set = 0, binding = 35) uniform sampler2D MomentsHistory;  // z: frames in the history (RtGiTemporal)

// How many frames the GI history holds at this pixel (0 = none): detroit_ssgi_temporal's reprojection (the game's
// motion vectors, the depth test), nearest texel only.
float HistoryFrames(ivec2 pixel, ivec2 size, int gi_lod, float view_z) {
  if (pc.temporal.x < 0.5) return 0.0;
  vec2 uv = (vec2(pixel) + 0.5) / vec2(size);
  ivec2 motion_pixel = min(pixel << gi_lod, ivec2(pc.viewport.xy) - 1);
  vec2 previous_uv = uv - texelFetch(MotionVectors, motion_pixel, 0).xy;
  if (any(lessThan(previous_uv, vec2(0.0))) || any(greaterThan(previous_uv, vec2(1.0)))) return 0.0;
  ivec2 tap = clamp(ivec2(previous_uv * vec2(size)), ivec2(0), size - 1);
  if (!(abs(texelFetch(HistoryDepth, tap, 0).r - view_z) <= pc.temporal.z * view_z)) return 0.0;
  return max(texelFetch(MomentsHistory, tap, 0).z, 0.0);
}

// XeGTAO_CalculateEdges
vec4 CalculateEdges(float center_z, float left_z, float right_z, float top_z, float bottom_z) {
  vec4 edges_lrtb = vec4(left_z, right_z, top_z, bottom_z) - center_z;
  float slope_lr = (edges_lrtb.y - edges_lrtb.x) * 0.5;
  float slope_tb = (edges_lrtb.w - edges_lrtb.z) * 0.5;
  vec4 edges_slope_adjusted = edges_lrtb + vec4(slope_lr, -slope_lr, slope_tb, -slope_tb);
  edges_lrtb = min(abs(edges_lrtb), abs(edges_slope_adjusted));
  return clamp(1.25 - edges_lrtb / (center_z * 0.011), 0.0, 1.0);
}

// XeGTAO_PackEdges
float PackEdges(vec4 edges_lrtb) {
  edges_lrtb = round(clamp(edges_lrtb, 0.0, 1.0) * 2.9);
  return dot(edges_lrtb, vec4(64.0 / 255.0, 16.0 / 255.0, 4.0 / 255.0, 1.0 / 255.0));
}

void main() {
  ivec2 pixel = ivec2(gl_GlobalInvocationID.xy);
  ivec2 size = ivec2(pc.resolution.xy);
  if (any(greaterThanEqual(pixel, size))) return;
  int gi_lod = int(pc.resolution.z + 0.5);

  float view_z = texelFetch(ViewZ, pixel, gi_lod).r;
  float left_z = texelFetch(ViewZ, clamp(pixel + ivec2(-1, 0), ivec2(0), size - 1), gi_lod).r;
  float right_z = texelFetch(ViewZ, clamp(pixel + ivec2(1, 0), ivec2(0), size - 1), gi_lod).r;
  float top_z = texelFetch(ViewZ, clamp(pixel + ivec2(0, -1), ivec2(0), size - 1), gi_lod).r;
  float bottom_z = texelFetch(ViewZ, clamp(pixel + ivec2(0, 1), ivec2(0), size - 1), gi_lod).r;
  imageStore(OutEdges, pixel, vec4(PackEdges(CalculateEdges(view_z, left_z, right_z, top_z, bottom_z))));

  if (!(view_z > 0.0) || view_z >= pc.camera.z) {
    imageStore(OutGI, pixel, vec4(0.0, 0.0, 0.0, 1.0));
    return;
  }

  ivec2 rt_size = textureSize(RtGi, 0);
  vec2 p = (vec2(pixel) + 0.5) / vec2(size) * vec2(rt_size) - 0.5;

  // History fix (Dec 3 2026, the author: "the GI is very noisy"). Sources: NVIDIA NRD's ReLAX "history fix" and ReBLUR's
  // pre-pass: a pixel whose history is short (after a camera cut, behind something that moved, at the screen edge
  // while turning) has only this frame's 1-2 rays, so it averages the samples around it over a disk (NRD: Poisson;
  // ours: a golden-angle spiral) that turns every pixel and frame, with weights that keep the samples on this
  // pixel's surface (NRD: a geometry weight against the pixel's plane). The disk shrinks as the history grows
  // (ReLAX: stride x (fix frames - frames) / fix frames) and is gone at pc.extra2.w frames: a long history needs no
  // help, and blurring it anyway left dark cloudy patches on the Hostage ceiling (the SVGF pass then saw too little
  // variance to smooth them). Ours: the RT image is already spaced (one sample per 2x2 reflection-pass pixels), so
  // the disk is measured in RT samples (most pc.extra2.z); the plane comes from the depth slopes as in the SVGF
  // pass (detroit_ssgi_svgf).
  //
  // Seamless gather (Dec 5 2026, extra2.y bit 3; the author: "make it look good at the maximum 4 rays", then "something you
  // did introduced tiling"). Screen probes (Lumen, SIGGRAPH 2022; AMD GI-1.0) and our tile ray sharing gave each
  // sample the rays of its neighbours on the same surface; on one plane that is the same as averaging the neighbours'
  // results, which this disk does, but centred on every pixel and turned every frame, so there are no tile edges.
  // Always on (NRD ReBLUR's pre-blur is too), at the full radius, with twice the taps and a flatter falloff so each
  // pixel averages ~20 samples x the rays per sample. SVGF stays geometry-only (lumasigma) to keep it from making blotches.
  const bool gather = (int(pc.extra2.y + 0.5) & 8) != 0;
  float fix_radius = 0.0;
  if (gather) {
    fix_radius = clamp(pc.extra2.z, 0.5, 8.0);
  } else if ((int(pc.extra2.y + 0.5) & 1) != 0) {
    float fix_frames = max(pc.extra2.w, 1.0);
    float frames = HistoryFrames(pixel, size, gi_lod, view_z);
    fix_radius = clamp(pc.extra2.z, 0.5, 8.0) * clamp((fix_frames - frames) / fix_frames, 0.0, 1.0);
  }
  if (fix_radius >= 0.75) {
    const int kTaps = gather ? 24 : 12;
    const float falloff = gather ? 0.75 : 2.0;  // exp(-falloff x (distance / radius)^2)
    float dzdx = abs(right_z - view_z) < abs(view_z - left_z) ? (right_z - view_z) : (view_z - left_z);
    float dzdy = abs(bottom_z - view_z) < abs(view_z - top_z) ? (bottom_z - view_z) : (view_z - top_z);
    // The disk: a golden-angle (Vogel) spiral of kTaps points, evenly spread, turned by interleaved gradient
    // noise (Jimenez 2014) that moves each frame.
    vec2 noise_pixel = vec2(pixel) + 5.588238 * pc.camera.w;
    float angle = 6.28318530718 * fract(52.9829189 * fract(dot(noise_pixel, vec2(0.06711056, 0.00583715))));
    float radius = fix_radius;
    vec2 gi_per_rt = vec2(size) / vec2(rt_size);  // GI pixels per RT sample
    vec3 blur_sum = vec3(0.0);
    float blur_weight = 0.0;
    for (int i = 0; i < kTaps; ++i) {
      float theta = angle + 2.39996323 * float(i);
      vec2 offset = vec2(cos(theta), sin(theta)) * (sqrt((float(i) + 0.5) / float(kTaps)) * radius);
      ivec2 tap = ivec2(floor(p + offset + 0.5));
      if (any(lessThan(tap, ivec2(0))) || any(greaterThanEqual(tap, rt_size))) continue;
      vec4 s = texelFetch(RtGi, tap, 0);
      if (!(s.a > 0.0)) continue;  // the sky, or no ray found a colour
      // The sample's place in GI pixels relative to this pixel, and the depth this pixel's plane has there.
      vec2 o = (vec2(tap) - p) * gi_per_rt;
      float expected = view_z + dzdx * o.x + dzdy * o.y;
      float tolerance = abs(dzdx * o.x) + abs(dzdy * o.y) + 0.01 * view_z + 1.0e-4;
      float plane = abs(s.a - expected) / tolerance;
      if (plane > 4.0) continue;
      float r2 = dot(vec2(tap) - p, vec2(tap) - p) / (radius * radius);
      float w = exp(-falloff * r2) * exp(-plane);
      blur_sum += s.rgb * w;
      blur_weight += w;
    }
    if (blur_weight > 1.0e-3) {
      vec3 blurred = blur_sum / blur_weight;
      if (any(isnan(blurred)) || any(isinf(blurred))) blurred = vec3(0.0);
      imageStore(OutGI, pixel, vec4(clamp(blurred, vec3(0.0), vec3(65504.0)), 1.0));
      return;
    }
    // No sample on this surface within reach: the plain upsample below.
  }

  // Bilinear taps of the RT image, each kept only where its sample lies at this pixel's depth (within
  // ~10 %; ours). Without any such tap: the tap closest in depth (thin objects the coarser RT image
  // missed borrow from their nearest sample instead of the background's light).
  ivec2 base = ivec2(floor(p));
  vec2 f = p - vec2(base);

  // Spike filter at the RT samples' own scale (Dec 3-4 2026; the author: "fine grain / speckle", worst in dark rooms).
  // A sample whose 1-2 rays met a lamp or a lit window carries many times the light of the samples around it; in a
  // dark room, after the game's exposure, such a sample pops for a frame and the history keeps a fading speck.
  // The temporal pass already holds each pixel to its brightest neighbour (detroit_ssgi_temporal, "spike removal"),
  // but one RT sample covers ~2-3 GI pixels here, so its neighbours there are copies of itself and that rule never
  // fires. The same rule at the RT samples' scale: each of the four taps may not be brighter than the brightest of
  // its 8 neighbouring samples (the 4x4 block around the taps; samples without a colour are not neighbours).
  const bool spike_filter = (int(pc.extra2.y + 0.5) & 2) != 0;
  vec4 block[16];
  float block_luma[16];  // < 0: the sky, or no ray found a colour
  for (int j = 0; j < 4; ++j) {
    for (int i = 0; i < 4; ++i) {
      int k = j * 4 + i;
      if (!spike_filter && (i == 0 || i == 3 || j == 0 || j == 3)) {
        block[k] = vec4(0.0);
        block_luma[k] = -1.0;
        continue;
      }
      block[k] = texelFetch(RtGi, clamp(base + ivec2(i - 1, j - 1), ivec2(0), rt_size - 1), 0);
      block_luma[k] = block[k].a > 0.0 ? dot(max(block[k].rgb, vec3(0.0)), vec3(0.2126, 0.7152, 0.0722)) : -1.0;
    }
  }

  vec3 sum = vec3(0.0);
  float weight_sum = 0.0;
  vec3 nearest = vec3(0.0);
  float nearest_dz = 3.4e38;
  for (int i = 0; i < 4; ++i) {
    ivec2 offset = ivec2(i & 1, i >> 1);
    int k = (offset.y + 1) * 4 + (offset.x + 1);
    vec4 s = block[k];
    if (!(block_luma[k] >= 0.0)) continue;  // the sky, or no ray found a colour
    if (spike_filter) {
      float brightest = -1.0;
      for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
          if (dx == 0 && dy == 0) continue;
          brightest = max(brightest, block_luma[k + dy * 4 + dx]);
        }
      }
      if (brightest >= 0.0 && block_luma[k] > brightest && block_luma[k] > 0.0) s.rgb *= brightest / block_luma[k];
    }
    float bilinear = (offset.x == 1 ? f.x : 1.0 - f.x) * (offset.y == 1 ? f.y : 1.0 - f.y);
    float dz = abs(s.a - view_z) / max(view_z, 1.0e-3);
    float w = bilinear * exp2(-dz * 30.0);
    sum += s.rgb * w;
    weight_sum += w;
    if (dz < nearest_dz) {
      nearest_dz = dz;
      nearest = s.rgb;
    }
  }
  vec3 gi = weight_sum > 1.0e-3 ? sum / weight_sum : nearest;
  if (any(isnan(gi)) || any(isinf(gi))) gi = vec3(0.0);
  // Unknown light (Dec 4 2026; the author: camera cuts show "Lighting shifts"): no tap found a colour (detroit_rt_gi: a hit
  // without any colour is unknown, not black), yet this wrote black, which the temporal pass took as a real sample.
  // After a cut to a view whose colours are not learned yet, many pixels went black and brightened again as the
  // colour memory learned them (clearing the learned colours on a still camera: the bounce light fell 23 % in one
  // frame, then took ~100 frames to settle). With extra2.y bit 2 (only while RT GI's own temporal pass runs) such
  // a pixel is written with alpha 0, and detroit_ssgi_temporal keeps its history or borrows its known neighbours.
  const bool known = weight_sum > 1.0e-3 || nearest_dz < 3.0e38;
  const bool mark_unknown = (int(pc.extra2.y + 0.5) & 4) != 0 && pc.extra.y > 0.5;
  imageStore(OutGI, pixel, vec4(clamp(gi, vec3(0.0), vec3(65504.0)), known || !mark_unknown ? 1.0 : 0.0));
}
