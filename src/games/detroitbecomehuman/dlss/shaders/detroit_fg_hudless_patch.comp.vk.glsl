#version 450

// Detroit frame generation, HUD-less copy (2 of 2) - part of the RenoDX Detroit add-on.
//
// AMD's frame generation is given a copy of each frame without the UI (HUDLessColor), in
// the back buffer's format and PQ encoding: it interpolates that copy and puts the real
// frame's pixels back wherever the two differ, so subtitles, prompts and menus are not
// smeared. Built right after the game's final pass has written the back buffer:
//   1. the back buffer is copied into HudLess (outside this shader), so every pixel the
//      UI did not touch is exactly the screen image (AMD sees no difference there);
//   2. here, every pixel where the shared RGBA16F image changed while the UI was drawn
//      (Snapshot != SceneAfterUi) gets the scene from before the UI instead, encoded the
//      way Detroit's final pass encodes (oetf_hdr_0xF478AFEF / oetf_hdr_cas_0x94F97DCF):
//      sRGB decode, game gamma, sRGB encode, 2.2 power, the RenoDX peak limiter, BT.709
//      to BT.2020 unless PsychoV already wrote BT.2020, then PQ at 300 nits = 1.0.
//      SDR (an 8-bit back buffer, `eight_bit`): the game's own final pass, assumed to stop
//      after the sRGB encode (the same first steps); the statistics show how well it fits.
// Detroit's images are bottom-up and the final pass flips rows; `flip` says so.
//
// Settings and statistics live in one small buffer slot per frame, written with
// vkCmdUpdateBuffer and copied back for the CPU (no push constants, so the game's push
// constant state is left alone). On every 4th frame (`collect`), the statistics compare
// the encode above with the real screen image on the pixels without UI of every 16th 8x8
// tile, for both row orders (within 1%: the encode is exact; within 25%: the images are
// the same picture), estimate the game's gamma from grey pixels, and record 9 probe
// pixels; the add-on logs them.
//
// SPDX-License-Identifier: MIT

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(set = 0, binding = 0) uniform sampler2D Snapshot;      // before the UI (RGBA16F)
layout(set = 0, binding = 1) uniform sampler2D SceneAfterUi;  // the game's image, UI drawn
layout(set = 0, binding = 2, r32ui) uniform uimage2D HudLess; // 10:10:10:2 or 8:8:8:8 bits as uint
layout(set = 0, binding = 3, std430) buffer Frame {
  // Settings: 0 frame, 1 flip, 2 swap red/blue (A2R10G10B10 or B8G8R8A8), 3 limiter on,
  // 4 limiter peak (display light, 1.0 = 300 nits; float bits), 5 BT.709 to BT.2020,
  // 6 1/gamma (float bits), 7 width, 8 height, 16 collect, 19 eight_bit (SDR: 8-bit sRGB).
  // Results (collect frames only): 9 UI pixels, 10/11 sampled / within 1% with this row
  // order, 12/13 sampled / within 1% the other way, 14/15 grey pixels used for the gamma
  // estimate / sum of their estimates x 1000, 17/18 within 25% this way / the other way.
  // Probes 24..95: 9 x {before UI rgb (float bits), after UI rgb (float bits), screen
  // (packed), our encode (packed)}.
  uint words[];
} frame;

const uint kCounters = 9u;
shared uint group_counts[kCounters];

float DecodeSrgb1(float value) {
  return value <= 0.040449999272823333740234375
             ? value * 0.077399380505084991455078125
             : pow((value + 0.054999999701976776123046875) * 0.947867333889007568359375,
                   2.400000095367431640625);
}

vec3 DecodeSrgb(vec3 value) {
  return vec3(DecodeSrgb1(value.x), DecodeSrgb1(value.y), DecodeSrgb1(value.z));
}

float EncodeSrgb1(float value) {
  return value <= 0.003130800090730190277099609375
             ? value * 12.9200000762939453125
             : pow(value, 0.4166666567325592041015625) * 1.05499994754791259765625
                   - 0.054999999701976776123046875;
}

vec3 EncodeSrgb(vec3 value) {
  return vec3(EncodeSrgb1(value.x), EncodeSrgb1(value.y), EncodeSrgb1(value.z));
}

bool EightBit() {
  return frame.words[19] != 0u;
}

// Detroit's final pass, without its optional sharpening (CAS).
vec3 EncodeLikeFinalPass(vec3 code) {
  const vec3 decoded = DecodeSrgb(max(code, vec3(0.0)));
  const vec3 gamma_adjusted = pow(decoded, vec3(uintBitsToFloat(frame.words[6])));
  const vec3 srgb_encoded = EncodeSrgb(gamma_adjusted);
  if (EightBit()) return srgb_encoded;  // SDR: written as is to the 8-bit back buffer
  vec3 display = pow(srgb_encoded, vec3(2.2000000476837158203125));
  if (frame.words[3] != 0u) {
    const float peak = uintBitsToFloat(frame.words[4]);
    const float brightest = max(max(display.x, display.y), display.z);
    if (brightest > peak) display *= peak / max(brightest, 1.0e-6);
  }
  if (frame.words[5] != 0u) {
    const mat3 bt709_to_bt2020 = mat3(
        vec3(0.627399981021881103515625,
             0.069099999964237213134765625,
             0.01640000008046627044677734375),
        vec3(0.329299986362457275390625,
             0.91949999332427978515625,
             0.087999999523162841796875),
        vec3(0.0432999990880489349365234375,
             0.011400000192224979400634765625,
             0.895600020885467529296875));
    display = bt709_to_bt2020 * display;
  }
  const vec3 normalized =
      ((display * 3.0) * 100.0) * 9.9999997473787516355514526367188e-05;
  const vec3 pq_power = pow(max(normalized, vec3(0.0)), vec3(0.1593017578125));
  return pow((vec3(0.8359375) + pq_power * 18.8515625) / (vec3(1.0) + pq_power * 18.6875),
             vec3(78.84375));
}

// The largest code: 1023 (10-bit) or 255 (8-bit).
float CodeMax() {
  return EightBit() ? 255.0 : 1023.0;
}

uvec3 Quantize(vec3 encoded) {
  return uvec3(clamp(encoded, vec3(0.0), vec3(1.0)) * CodeMax() + 0.5);
}

// The screen's alpha bits are kept.
uint Pack(uvec3 rgb, uint screen) {
  const uvec3 bits = frame.words[2] != 0u ? rgb.bgr : rgb;
  if (EightBit()) return bits.r | (bits.g << 8u) | (bits.b << 16u) | (screen & 0xFF000000u);
  return bits.r | (bits.g << 10u) | (bits.b << 20u) | (screen & 0xC0000000u);
}

uvec3 Unpack(uint value) {
  const uvec3 bits = EightBit()
                         ? uvec3(value & 255u, (value >> 8u) & 255u, (value >> 16u) & 255u)
                         : uvec3(value & 1023u, (value >> 10u) & 1023u, (value >> 20u) & 1023u);
  return frame.words[2] != 0u ? bits.bgr : bits;
}

// 1.0 = 10000 nits.
vec3 LinearFromPq(vec3 pq) {
  const vec3 p = pow(max(pq, vec3(0.0)), vec3(1.0 / 78.84375));
  return pow(max(p - 0.8359375, vec3(0.0)) / max(18.8515625 - 18.6875 * p, vec3(1.0e-6)),
             vec3(1.0 / 0.1593017578125));
}

// Screen codes (0..1) to linear light: PQ (1.0 = 10000 nits) or sRGB (1.0 = SDR white).
vec3 LinearFromCode(vec3 code) {
  return EightBit() ? DecodeSrgb(clamp(code, vec3(0.0), vec3(1.0))) : LinearFromPq(code);
}

float RatioDifference(float a, float b) {
  if (a == b) return 0.0;
  const float larger = max(a, b);
  return larger != 0.0 ? 1.0 - min(a, b) / larger : 1.0;
}

// The largest colour ratio difference (AMD counts 10% or more as UI and blends below that).
float Difference(vec3 code, vec3 screen_linear) {
  const vec3 encoded = LinearFromCode(vec3(Quantize(EncodeLikeFinalPass(code))) / CodeMax());
  return max(max(RatioDifference(encoded.x, screen_linear.x),
                 RatioDifference(encoded.y, screen_linear.y)),
             RatioDifference(encoded.z, screen_linear.z));
}

void main() {
  const uint local = gl_LocalInvocationIndex;
  if (local < kCounters) group_counts[local] = 0u;
  barrier();

  const ivec2 size = ivec2(int(frame.words[7]), int(frame.words[8]));
  const ivec2 pixel = ivec2(gl_GlobalInvocationID.xy);
  if (all(lessThan(pixel, size))) {
    const bool flip = frame.words[1] != 0u;
    const int flipped_row = size.y - 1 - pixel.y;
    const ivec2 source = ivec2(pixel.x, flip ? flipped_row : pixel.y);
    const vec4 before = texelFetch(Snapshot, source, 0);
    const vec4 after = texelFetch(SceneAfterUi, source, 0);
    const bool ui = any(notEqual(before.rgb, after.rgb));
    const bool collect = frame.words[16] != 0u;
    const bool measured = collect && (gl_WorkGroupID.x & 3u) == 0u && (gl_WorkGroupID.y & 3u) == 0u;

    // Probe pixels: a 3 x 3 grid over the screen.
    int probe = -1;
    if (collect) {
      for (int j = 0; j < 3; ++j) {
        for (int i = 0; i < 3; ++i) {
          if (pixel == ivec2(((2 * i + 1) * size.x) / 6, ((2 * j + 1) * size.y) / 6)) probe = j * 3 + i;
        }
      }
    }

    // The back buffer, copied in; only read where it is needed.
    const uint screen = ui || measured || probe >= 0 ? imageLoad(HudLess, pixel).r : 0u;
    const uint encoded = ui || probe >= 0 ? Pack(Quantize(EncodeLikeFinalPass(before.rgb)), screen) : 0u;
    if (ui) {
      imageStore(HudLess, pixel, uvec4(encoded, 0u, 0u, 0u));
      if (collect) atomicAdd(group_counts[0], 1u);
    }
    if (probe >= 0) {
      const uint base = 24u + uint(probe) * 8u;
      frame.words[base + 0u] = floatBitsToUint(before.r);
      frame.words[base + 1u] = floatBitsToUint(before.g);
      frame.words[base + 2u] = floatBitsToUint(before.b);
      frame.words[base + 3u] = floatBitsToUint(after.r);
      frame.words[base + 4u] = floatBitsToUint(after.g);
      frame.words[base + 5u] = floatBitsToUint(after.b);
      frame.words[base + 6u] = screen;
      frame.words[base + 7u] = encoded;
    }

    if (measured) {
      const vec3 screen_code = vec3(Unpack(screen)) / CodeMax();
      const vec3 screen_linear = LinearFromCode(screen_code);
      if (max(max(screen_linear.x, screen_linear.y), screen_linear.z) > 1.0e-4) {
        if (!ui) {
          atomicAdd(group_counts[1], 1u);
          const float difference = Difference(before.rgb, screen_linear);
          if (difference < 0.01) atomicAdd(group_counts[2], 1u);
          if (difference < 0.25) atomicAdd(group_counts[7], 1u);

          // Grey pixels: the colour matrix keeps grey grey, so the game's gamma is the
          // only unknown between the scene value and the screen value.
          const float grey = before.g;
          if (grey > 0.1 && grey < 0.9 && abs(before.r - grey) < 0.02 * grey
              && abs(before.b - grey) < 0.02 * grey) {
            // The screen value back to before the 2.2 power (HDR) or as stored (SDR): the
            // sRGB code of the gamma-adjusted value.
            const float display = screen_linear.g * (10000.0 / 300.0);
            const bool limited = !EightBit() && frame.words[3] != 0u
                                 && display > 0.95 * uintBitsToFloat(frame.words[4]);
            const float after_gamma = EightBit()
                                          ? DecodeSrgb1(screen_code.g)
                                          : DecodeSrgb1(pow(display, 1.0 / 2.2000000476837158203125));
            const float before_gamma = DecodeSrgb1(grey);
            if (!limited && after_gamma > 0.01 && after_gamma < 0.99 && before_gamma > 0.01
                && before_gamma < 0.99) {
              const float estimate = log(before_gamma) / log(after_gamma);
              if (estimate > 0.25 && estimate < 4.0) {
                atomicAdd(group_counts[5], 1u);
                atomicAdd(group_counts[6], uint(estimate * 1000.0 + 0.5));
              }
            }
          }
        }
        const ivec2 other = ivec2(pixel.x, flip ? pixel.y : flipped_row);
        const vec4 other_before = texelFetch(Snapshot, other, 0);
        const vec4 other_after = texelFetch(SceneAfterUi, other, 0);
        if (all(equal(other_before.rgb, other_after.rgb))) {
          atomicAdd(group_counts[3], 1u);
          const float difference = Difference(other_before.rgb, screen_linear);
          if (difference < 0.01) atomicAdd(group_counts[4], 1u);
          if (difference < 0.25) atomicAdd(group_counts[8], 1u);
        }
      }
    }
  }

  barrier();
  if (local < kCounters && group_counts[local] != 0u) {
    atomicAdd(frame.words[local < 7u ? 9u + local : 17u + (local - 7u)], group_counts[local]);
  }
}
