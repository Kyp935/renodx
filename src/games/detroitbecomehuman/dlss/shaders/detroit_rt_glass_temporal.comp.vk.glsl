#version 460

// Detroit RT reflections on glass: the glass history (research only; DETROIT_RT_POC; Dec 9 2026 evening, the author:
// "flickering of some objects in glass reflections, hair sometimes appears dark for a moment through glass").
//
// The glass pass (detroit_rt_glass) traces one mirror ray per pixel with no history, so whatever a ray hits differently
// from one frame to the next showed at once: an object only some frames hold (lamp views, cascades on alternate frames,
// Wider Culling), a character it looks past, another colour source. This pass blends this frame's change with last
// frame's steadied change, taken where the glass point was on screen last frame (binding 27, written by the glass pass
// from the game's _mVsPosToPrevCsPos), the usual temporal filter:
//   - history clamped to this frame's 3x3 neighbourhood (mean +- 1.25 sigma, inside its min / max), faded in by the
//     glass point's motion: no clamp while it stays put (flicker is averaged out, a one-frame dark patch too), in full
//     once it moves 4 pixels a frame (no smearing while panning);
//   - no history where the glass is new, off screen last frame, or of the other blending kind (alpha's sign).
// The result keeps the glass pass's encoding (rgb = change x coverage, a = +-coverage), and the composite reads it.
//
// SPDX-License-Identifier: MIT

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(set = 1, binding = 24, rgba16f) uniform readonly image2D GlassChange;
layout(set = 1, binding = 27, rg16f) uniform readonly image2D GlassMotion;
layout(set = 1, binding = 28) uniform sampler2D GlassHistory;
layout(set = 1, binding = 29, rgba16f) uniform writeonly image2D GlassSteady;

const float kNewWeight = 0.2;      // this frame's share where the history holds (~5 frames)
const float kTightSigma = 1.25;    // the clamp's width (sigmas) once the glass point moves kTightPixels or more
const float kStillPixels = 0.75;   // up to this motion (pixels of this pass): no clamp
const float kTightPixels = 4.0;
const float kCoverage = 0.01;

bool Finite(vec4 v) { return !any(isnan(v)) && !any(isinf(v)); }

void main() {
  const ivec2 p = ivec2(gl_GlobalInvocationID.xy);
  const ivec2 size = imageSize(GlassChange);
  if (any(greaterThanEqual(p, size))) return;
  const vec4 cur = imageLoad(GlassChange, p);
  const float cov = abs(cur.a);
  if (!(cov > kCoverage) || !Finite(cur)) {
    imageStore(GlassSteady, p, Finite(cur) ? cur : vec4(0.0));
    return;
  }
  const bool alpha_kind = cur.a < 0.0;
  const vec3 c = cur.rgb / cov;
  // This frame's neighbourhood (glass texels of the same kind).
  vec3 m1 = vec3(0.0);
  vec3 m2 = vec3(0.0);
  vec3 lo = c;
  vec3 hi = c;
  float n = 0.0;
  for (int dy = -1; dy <= 1; ++dy) {
    for (int dx = -1; dx <= 1; ++dx) {
      const vec4 v = imageLoad(GlassChange, clamp(p + ivec2(dx, dy), ivec2(0), size - 1));
      const float vc = abs(v.a);
      if (!(vc > kCoverage) || (v.a < 0.0) != alpha_kind || !Finite(v)) continue;
      const vec3 x = v.rgb / vc;
      m1 += x;
      m2 += x * x;
      lo = min(lo, x);
      hi = max(hi, x);
      n += 1.0;
    }
  }
  const vec3 mean = m1 / max(n, 1.0);
  const vec3 sigma = sqrt(max(m2 / max(n, 1.0) - mean * mean, vec3(0.0)));
  // Last frame's steadied change where this glass point was.
  const vec2 motion = imageLoad(GlassMotion, p).xy;
  const vec2 prev = vec2(p) + 0.5 + motion;
  const vec2 history_size = vec2(textureSize(GlassHistory, 0));
  bool valid = !any(isnan(motion)) && !any(isinf(motion)) && all(greaterThanEqual(prev, vec2(0.0)))
               && all(lessThan(prev, history_size));
  // Dec 13 2026 (RT code skim, bug 2): the four history texels by hand, only those of this pixel's glass kind (a
  // linear tap summed + and - coverage, which cancel where the two kinds meet; the change divided by that came out
  // several times too strong and was taken unclamped while the camera stood still).
  vec4 h = vec4(0.0);
  if (valid) {
    const ivec2 hsize = textureSize(GlassHistory, 0);
    const vec2 hp = prev - 0.5;
    const ivec2 hb = ivec2(floor(hp));
    const vec2 hf = hp - vec2(hb);
    for (int corner = 0; corner < 4; ++corner) {
      const ivec2 o = ivec2(corner & 1, corner >> 1);
      const vec4 t = texelFetch(GlassHistory, clamp(hb + o, ivec2(0), hsize - 1), 0);
      if (!Finite(t) || !(abs(t.a) > kCoverage) || (t.a < 0.0) != alpha_kind) continue;
      const float w = (o.x == 1 ? hf.x : 1.0 - hf.x) * (o.y == 1 ? hf.y : 1.0 - hf.y);
      h += t * w;
    }
  }
  const float hcov = abs(h.a);
  valid = valid && hcov > kCoverage && (h.a < 0.0) == alpha_kind && Finite(h);
  vec3 result = c;
  if (valid) {
    // The clamp fades in with the glass point's motion: none up to kStillPixels (a frame whose whole patch turns dark
    // has no spread to clamp to, so only an unclamped history averages it out), in full from kTightPixels.
    const vec3 raw = h.rgb / hcov;
    const vec3 clamped = clamp(raw, min(max(mean - kTightSigma * sigma, lo), c), max(min(mean + kTightSigma * sigma, hi), c));
    const float clamp_share = clamp((length(motion) - kStillPixels) / (kTightPixels - kStillPixels), 0.0, 1.0);
    result = mix(mix(raw, clamped, clamp_share), c, kNewWeight);
  }
  imageStore(GlassSteady, p, vec4(result * cov, cur.a));
}
