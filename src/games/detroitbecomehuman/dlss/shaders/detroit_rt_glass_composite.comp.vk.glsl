#version 460
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require

// Detroit RT reflections on glass: the composite (research only; DETROIT_RT_POC, Dec 8 2026, roadmap C1; RtPocGlass).
// Recorded by the adapter's prepare right after the contact pass (rt_poc.cpp RecordGlassComposite), on the prepared
// colour (the upscaler's input, render size, pre-exposed like the game's own image).
//
// The game's glass light sits in its transparency layer unscaled (premultiplied blending; its composite 0x20593E9D:
// out = layer.rgb + scene x layer.a) and reaches this image unchanged, so the change detroit_rt_glass computed for the
// glass's reflection (RT colour - the game's cubemap term, x the game's weights) is simply added here, where the glass
// pass found glass. Glass the game draws straight into the lit image (blended, with depth writes: the Eden Club's doors)
// adds its light the same way. Glass blending with SRC_ALPHA only where the layer gives its opacity.
//
// The glass image has the SSR pass's size: rgb = the change, a = 1 where glass was found (-1: glass blending with
// SRC_ALPHA, whose light the game scales by its opacity: the change is scaled by 1 - the layer's alpha here). It is read
// with a bilinear tap and divided by |alpha|, so the edge of a pane takes the change of its own glass texels only.
//
// Debug view (push constant x; test builds' dgi-refl-test.txt "glassview="): 1 shows what each part found, without the
// change: magenta = the change goes here, red = glass found but left (SRC_ALPHA glass without the layer's opacity),
// blue = the layer shows something see-through the pass did not find; 2 shows only the change (x 4, around grey).
// Counters (binding 3, rt_poc.cpp's 5-s "glass composite" line): see GlassCompositeCounts below.
//
// SPDX-License-Identifier: MIT

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(set = 0, binding = 0, rgba16f) uniform image2D SceneColor;
layout(set = 0, binding = 1) uniform sampler2D GlassChange;
layout(set = 0, binding = 2) uniform sampler2D GlassLayer;
// 0 pixels where the glass pass found glass, 1 where the game's layer shows glass, 2 both, 3 changed, 4 the summed
// |change| luminance x 10000, 5 composites (one per dispatch).
layout(set = 0, binding = 3, std430) buffer GlassCompositeCounts { uint counts[]; };
// The glass match check (Dec 12 2026, test builds): DGI's copy's glass object per pixel (the glass pass, 0 = none) and
// where the game's patched glass shaders drew (2 = at the stored glass depth, 1 = at another depth, 0 = not drawn;
// cleared here for the next frame). Counts 8-11: matched, other depth, phantom (DGI's copy only), missed (the game's
// only); from 16 a table of 1024 objects x {key, phantom, matched, other depth}.
layout(set = 0, binding = 4, r32ui) uniform readonly uimage2D GlassIdentity;
layout(set = 0, binding = 5, r32ui) uniform uimage2D GlassMarks;
const uint kTableBase = 16u;
const uint kTableSlots = 1024u;
// The depth relation (Dec 12 2026): marks 3+ = 3 + the fragment's depth / the stored glass depth x 10000; a histogram of
// that ratio: 80 buckets of 0.05 (0-4) from kHistBase, then 64 of 0.003125 (0.9-1.1).
const uint kHistBase = kTableBase + kTableSlots * 4u;
uint TableSlot(uint key) {
  const uint h = (key * 2654435761u) >> 22u;
  for (uint i = 0u; i < 8u; ++i) {
    const uint s = (h + i) & (kTableSlots - 1u);
    const uint prev = atomicCompSwap(counts[kTableBase + s * 4u], 0u, key);
    if (prev == 0u || prev == key) return s;
  }
  return 0xFFFFFFFFu;
}

layout(push_constant) uniform GlassCompositePush { ivec4 mode; } pc;

void Count(bool found, bool layer_glass, bool changed, float change_luminance) {
  const uint a = subgroupAdd(found ? 1u : 0u);
  const uint b = subgroupAdd(layer_glass ? 1u : 0u);
  const uint c = subgroupAdd(found && layer_glass ? 1u : 0u);
  const uint d = subgroupAdd(changed ? 1u : 0u);
  const uint e = subgroupAdd(changed ? uint(min(change_luminance, 100.0) * 10000.0) : 0u);
  if (subgroupElect()) {
    if (a != 0u) atomicAdd(counts[0], a);
    if (b != 0u) atomicAdd(counts[1], b);
    if (c != 0u) atomicAdd(counts[2], c);
    if (d != 0u) atomicAdd(counts[3], d);
    if (e != 0u) atomicAdd(counts[4], e);
  }
}

void main() {
  const ivec2 pixel = ivec2(gl_GlobalInvocationID.xy);
  const ivec2 size = imageSize(SceneColor);
  if (pixel == ivec2(0)) atomicAdd(counts[5], 1u);
  if (any(greaterThanEqual(pixel, size))) return;
  const int view = pc.mode.x;
  // The glass match check (runs for every pixel; the marks are cleared for the next frame).
  const ivec2 check_size = imageSize(GlassIdentity);
  int check_state = 0;  // 1 matched, 2 other depth, 3 phantom, 4 missed
  // Dec 12 2026: the identity and marks images have the glass pass's size (the SSR pass's: half this image's); this
  // pixel's texel there, checked once (by the first image pixel on it).
  const vec2 to_check = vec2(check_size) / vec2(size);
  const ivec2 texel = ivec2((vec2(pixel) + 0.5) * to_check);
  const ivec2 texel_before = ivec2((vec2(pixel) - 0.5) * to_check);
  const bool first = (pixel.x == 0 || texel_before.x != texel.x) && (pixel.y == 0 || texel_before.y != texel.y);
  if (first && all(lessThan(texel, check_size))) {
    const uint key = imageLoad(GlassIdentity, texel).x;
    const uint mark = imageLoad(GlassMarks, texel).x;
    imageStore(GlassMarks, texel, uvec4(0u));
    const bool matched = mark == 0xFFFFFFFEu;  // glass_spirv.hpp kMarkMatched (atomic max)
    // Dec 12 2026 (bug: the "else" below belonged to the ratio test, so every MATCHED pixel, and every DGI glass pixel
    // whose fragment had no stored depth, was counted as "drawn by the game where DGI has none"; the "0 % matched" of
    // the first six match runs was this): the state comes from the key and the mark alone.
    if (key != 0u) {
      check_state = matched ? 1 : (mark != 0u ? 2 : 3);
    } else if (mark != 0u) {
      check_state = 4;
    }
    if (mark >= 3u && !matched) {
      // glass_spirv.hpp kMarkCloseTop: the fragment closest to the stored depth (fragment z / stored z).
      const uint coded = mark - 3u;
      const float rel = float(399999u - min(coded >> 1u, 399999u)) / 100000.0;
      const float ratio = max((coded & 1u) != 0u ? 1.0 + rel : 1.0 - rel, 0.0);
      atomicAdd(counts[kHistBase + min(uint(ratio / 0.05), 79u)], 1u);
      if (ratio >= 0.9 && ratio < 1.1) atomicAdd(counts[kHistBase + 80u + min(uint((ratio - 0.9) / 0.003125), 63u)], 1u);
    }
    if (check_state != 0) atomicAdd(counts[7u + uint(check_state)], 1u);
    if (key != 0u) {
      const uint slot = TableSlot(key);
      if (slot != 0xFFFFFFFFu) {
        const uint field = check_state == 3 ? 1u : (check_state == 1 ? 2u : 3u);
        atomicAdd(counts[kTableBase + slot * 4u + field], 1u);
      }
    }
  }
  if (view == 3) {
    if (check_state != 0) {
      vec4 shown = imageLoad(SceneColor, pixel);
      shown.rgb = check_state == 1 ? vec3(0.0, 0.5, 0.0)
                  : (check_state == 2 ? vec3(0.5, 0.5, 0.0) : (check_state == 3 ? vec3(0.6, 0.0, 0.0) : vec3(0.0, 0.0, 0.5)));
      imageStore(SceneColor, pixel, shown);
    }
    return;
  }
  const ivec2 layer_size = textureSize(GlassLayer, 0);
  const vec4 layer = texelFetch(GlassLayer, clamp(pixel, ivec2(0), layer_size - 1), 0);
  const float show_through = layer.a;
  // Something see-through was drawn here: it hides some of what is behind (a < 1), or it added light (clear glass: its
  // reflection lands in rgb with a ~1; the Eden Club's panes take 1-3 % of the view, Dec 8 2026 test).
  const bool layer_glass = !isnan(show_through) && show_through >= 0.0
                           && (show_through < 0.999 || max(layer.r, max(layer.g, layer.b)) > 1.0e-6);
  // The bilinear tap, by hand (Dec 12 2026, auto test colour-still: magenta fringes around everything in front of
  // in-shader glass, e.g. plant branches and Connor's outline). One filtered read mixed in-shader texels (coverage 2)
  // with empty ones (0), so a border pixel read ~1 = "composite glass" and got the full change added on top of what
  // the game drew there (twice on real glass: its twin adds it too). Now in-shader texels are left out of the sum
  // and only weigh against it: the composite adds its own glass's change only where that glass outweighs in-shader
  // glass, and the edge of a pane still takes the change of its own glass texels only (divided by their coverage).
  const ivec2 glass_size = textureSize(GlassChange, 0);
  const vec2 glass_pos = (vec2(pixel) + 0.5) * vec2(glass_size) / vec2(size) - 0.5;
  const ivec2 glass_base = ivec2(floor(glass_pos));
  const vec2 glass_f = glass_pos - vec2(glass_base);
  // Dec 13 2026 (RT code skim, bug 2): the two glass kinds (alpha +: premultiplied, -: SRC_ALPHA) are summed apart.
  // One signed sum let the kinds cancel in the coverage where they meet (weights 0.6 / 0.4: coverage 0.2), and the
  // change divided by it came out 3-5x too strong on that seam. Now the kind with more coverage is used alone.
  vec4 change_plus = vec4(0.0);
  vec4 change_minus = vec4(0.0);
  float own_weight = 0.0;
  float in_shader_weight = 0.0;
  for (int corner = 0; corner < 4; ++corner) {
    const ivec2 offset = ivec2(corner & 1, corner >> 1);
    const vec4 v = texelFetch(GlassChange, clamp(glass_base + offset, ivec2(0), glass_size - 1), 0);
    if (any(isnan(v)) || any(isinf(v))) continue;
    const float w = (offset.x == 1 ? glass_f.x : 1.0 - glass_f.x) * (offset.y == 1 ? glass_f.y : 1.0 - glass_f.y);
    const float texel_coverage = abs(v.a);
    if (texel_coverage > 1.5) {
      in_shader_weight += w;
    } else if (texel_coverage > 0.01) {
      if (v.a < 0.0) {
        change_minus += v * w;
      } else {
        change_plus += v * w;
      }
      own_weight += w;
    }
  }
  const vec4 change = abs(change_minus.a) > change_plus.a ? change_minus : change_plus;
  const float coverage = abs(change.a);
  const bool found = coverage > 0.01 || in_shader_weight > 0.01;
  // Negative alpha: glass blending with SRC_ALPHA, whose own light (its reflection too) reached the layer x its opacity:
  // for the front pane that is 1 - the layer's alpha.
  const bool alpha_blended = change.a < 0.0;
  const float scale = alpha_blended ? clamp(1.0 - show_through, 0.0, 1.0) : 1.0;
  const vec3 delta = coverage > 0.01 ? change.rgb / coverage * scale : vec3(0.0);
  const float delta_luminance = abs(dot(delta, vec3(0.2126, 0.7152, 0.0722)));
  // Premultiplied glass: always (much of the game's glass is drawn straight into the lit image with depth writes, not
  // into the layer: Eden Club, Dec 8 2026). SRC_ALPHA glass: only where the layer gives its opacity.
  // In-shader glass (Dec 12 2026): coverage 2 = the game's own patched glass shader added the change where it drew this
  // glass (rt_poc_parts/glass_in_shader.inl): nothing to add here.
  const bool in_shader = in_shader_weight >= own_weight;
  const bool apply = coverage > 0.01 && !in_shader && (!alpha_blended || layer_glass);
  Count(found, layer_glass, apply && delta_luminance > 1.0e-6, delta_luminance);
  vec4 colour = imageLoad(SceneColor, pixel);
  if (view == 1) {
    if (found || layer_glass) {
      // Flat colours (0.5 shows as a light tone in this pre-exposed image; the scene is mostly far darker).
      colour.rgb = in_shader && found ? vec3(0.0, 0.5, 0.0)
                   : (apply ? vec3(0.5, 0.0, 0.5) : (found ? vec3(0.5, 0.0, 0.0) : vec3(0.0, 0.0, 0.5)));
      imageStore(SceneColor, pixel, colour);
    }
    return;
  }
  if (view == 2) {
    colour.rgb = apply ? clamp(vec3(0.5) + delta * 4.0, vec3(0.0), vec3(1.0)) : vec3(0.5);
    imageStore(SceneColor, pixel, colour);
    return;
  }
  if (!apply) return;
  colour.rgb = max(colour.rgb + delta, vec3(0.0));
  imageStore(SceneColor, pixel, colour);
}
