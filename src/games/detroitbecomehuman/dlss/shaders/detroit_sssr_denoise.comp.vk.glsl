#version 450

// Detroit SSSR - reflection denoiser, recorded in place of the game's SSR
// temporal filter (CRC 0x293BCBD8).
//
// Port of the AMD FidelityFX Reflection Denoiser (reproject, prefilter and
// resolve-temporal passes), Copyright (c) 2021 Advanced Micro Devices, Inc.,
// MIT License (https://github.com/GPUOpen-Effects/FidelityFX-Denoiser).
// ClipAABB comes from "Temporal Reprojection Anti-Aliasing", Copyright (c)
// 2015 Playdead, MIT License (https://github.com/playdeadgames/temporal).
//
// Changes for Detroit:
//  - The signal is the game's reflection colour premultiplied by its weight
//    (rgb * alpha, alpha), so the weight the game uses to blend in its baked
//    cubemap is denoised together with the colour. Inside a frame it is kept
//    exposed (times the game's exposure) so AMD's luminance-based weights see
//    display-like values; the history is stored unexposed and rescaled with
//    the game's previous-frame exposure compensation, as the game's own filter does.
//  - The parallax ("hit") reprojection uses the reflection motion vectors the
//    trace already writes instead of rebuilding them from a ray length.
//  - Normals, roughness and linear depth come from a guide image the trace
//    writes (normals in cache space, so they stay comparable when the camera turns).
//  - Full-screen 8x8 dispatches instead of a tile list; pixels outside the
//    image take part in every barrier but write nothing.
//  - A barrier before the 8x8 average reuses groupshared memory: AMD's code
//    relies on 64 threads running as one wave, which NVIDIA GPUs do not do.
//  - The last pass writes the game's own filtered-reflection image and its
//    8x8 tile flags in the game's format, so every later game pass is unchanged.
//  - 8x8 blocks without a single glossy pixel (sky, rough walls, skin, foliage)
//    skip the 16x16 neighbourhood loads and filters. Those pixels never use them
//    (AMD's passes only filter glossy pixels), so each writes exactly what the full
//    path writes for it. AMD's original only dispatched the tiles that need it.
//
// SPDX-License-Identifier: MIT

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;
// 0 = reproject (+ 8x8 average), 1 = spatial prefilter, 2 = temporal resolve + game output.
layout(constant_id = 0) const int kPass = 0;

// ---- The game's SSR temporal pass (descriptor set 0, still bound) ----------
struct TEMPORAL_AA_FOR_SSR_CONSTANT_BUFFER {
  vec4 _vfViewportSize_InvSize;
  vec4 _vfRenderTargetSize_InvSize;
  ivec4 _viViewportOrigin;
  int _iSSRTopFringe;
  int _iSSROnly;
  float _fHistoryBlendFactor;
  int _iFrameIndex;
  ivec4 _viScaleNeo4k;
  float _fTemporalUpsamplingRatio;
  float _fExposureScale;
  float _fPreviousFrameExposureCompensation;
  float _fScaleToPreviousResampledViewport;
  float _fDebugUVMotionScale;
  uint _uVisualizeDebugFlags;
  uint _uDebugOptionsFlags;
  int _iPadding1;
};

layout(set = 0, binding = 52, std140) uniform dyn_CONSTANT_BUFFER_BLOCK_0 {
  TEMPORAL_AA_FOR_SSR_CONSTANT_BUFFER _TAA;
} cbuf;
#define TAA cbuf._TAA

// This frame's trace output (rgba16f read as 16-bit integers: the lowest
// mantissa bits carry flags), reflection and surface motion, exposure.
layout(set = 0, binding = 0) uniform usampler2D CurrColorTex;
layout(set = 0, binding = 3) uniform sampler2D MotionVectorTex;
layout(set = 0, binding = 4) uniform sampler2D AvgLumMap;
layout(set = 0, binding = 5) uniform sampler2D ReflMotionVector;
layout(set = 0, binding = 16, rgba16f) uniform writeonly image2D OutSSRColorPass;
layout(set = 0, binding = 19, r8ui) uniform writeonly uimage2D ClampEventTileTexture;

// ---- Private images (descriptor set 1, the SSSR trace set) ------------------
// Must match sssr::Constants in sssr_state.hpp (std140, 240 bytes).
layout(set = 1, binding = 3, std140) uniform SssrParams {
  vec4 trace;
  vec4 extra;
  mat4 inv_view;
  mat4 view;
  vec4 cache;
  vec4 cache2;
  vec4 prev_centre;
  vec4 denoise;   // x: guide written, y: history valid, z: temporal stability, w: debug view
  vec4 denoise2;  // x: guide normals in cache space, y: max samples, z: roughness limit, w: sharpness
} sp;

layout(set = 1, binding = 9, rgba16f) uniform readonly image2D GuideCur;  // xyz normal, w roughness
layout(set = 1, binding = 10, r32f) uniform readonly image2D DepthCur;     // linear depth, 0 = none
layout(set = 1, binding = 11) uniform sampler2D GuideHist;
layout(set = 1, binding = 12) uniform sampler2D DepthHist;
layout(set = 1, binding = 13) uniform sampler2D RadianceHist;  // unexposed premultiplied
layout(set = 1, binding = 14) uniform usampler2D StatsHist;    // packHalf2x16(variance, samples)
layout(set = 1, binding = 15, rgba16f) uniform image2D Reprojected;
layout(set = 1, binding = 16, rgba16f) uniform writeonly image2D AverageOut;
layout(set = 1, binding = 17) uniform sampler2D AverageIn;
layout(set = 1, binding = 18, r32ui) uniform uimage2D StatsCur;
layout(set = 1, binding = 19, rgba16f) uniform image2D RadianceAlt;
layout(set = 1, binding = 20, r32ui) uniform uimage2D StatsAlt;
layout(set = 1, binding = 21, rgba16f) uniform writeonly image2D RadianceOut;

// ---- AMD's tuning (ffx_denoiser_reflections_config.h) -----------------------
const float kGaussianK = 3.0;
const float kRadianceWeightBias = 0.6;
const float kRadianceWeightVarianceK = 0.1;
const float kAvgRadianceLuminanceWeight = 0.3;
const float kPrefilterVarianceWeight = 4.4;
const float kReprojectSurfaceDiscardVarianceWeight = 1.5;
const float kPrefilterVarianceBias = 0.1;
const float kPrefilterNormalSigma = 512.0;
const float kPrefilterDepthSigma = 4.0;
const float kDisocclusionNormalWeight = 1.4;
const float kDisocclusionDepthWeight = 1.0;
const float kDisocclusionThreshold = 0.9;
const float kReprojectionNormalSimilarityThreshold = 0.9999;
const int kLocalNeighborhoodRadius = 4;
// Exposed values above this are clamped (fp16 images; far beyond anything visible).
const float kMaxSignal = 4096.0;
// Tolerance of the surface-reprojection distance test (squared, exposed units).
// AMD's test is "distance < spread": where there is no reflection at all, both are
// exactly 0 and the history was rejected every frame (0 < 0), so empty areas never
// built a history and took a blocky share of the 8x8 average instead.
const float kSurfaceDiscardEpsilon = 1.0e-4;

float SamplesForRoughness(float r) { return 1.0 - exp(-r * 100.0); }

// ---- Groupshared memory (one set of arrays shared by all three passes) ------
shared uint g_s0[16][16];
shared uint g_s1[16][16];
shared uint g_s2[16][16];
shared uint g_s3[16][16];
shared float g_sd[16][16];
shared uint g_tile_bits;
shared uint g_group_glossy;  // 1 = at least one glossy pixel in this 8x8 block

// ---- Helpers ----------------------------------------------------------------
ivec2 DnSize() { return imageSize(GuideCur); }
ivec2 GameOrigin() { return TAA._viViewportOrigin.xy; }

bool Inside(ivec2 p, ivec2 size) {
  return p.x >= 0 && p.y >= 0 && p.x < size.x && p.y < size.y;
}

float Exposure() {
  return max(max(TAA._fExposureScale, texelFetch(AvgLumMap, ivec2(0), 0).y), 0.001);
}

vec3 SafeNormalize(vec3 v) {
  const float len = length(v);
  return len > 1.0e-6 ? v / len : vec3(0.0, 0.0, 1.0);
}

float Luminance(vec4 s) { return max(dot(s.rgb, vec3(0.299, 0.587, 0.114)), 0.001); }

float ComputeTemporalVariance(vec4 history, vec4 current) {
  const float history_luminance = Luminance(history);
  const float luminance = Luminance(current);
  const float diff = abs(history_luminance - luminance) / max(max(history_luminance, luminance), 0.5);
  return diff * diff;
}

vec4 SanitizeSignal(vec4 s) {
  if (any(isnan(s)) || any(isinf(s))) return vec4(0.0);
  return vec4(clamp(s.rgb, vec3(0.0), vec3(kMaxSignal)), clamp(s.a, 0.0, 1.0));
}

vec4 DecodeHalf4(uvec4 u) {
  return vec4(unpackHalf2x16((u.x & 0xFFFFu) | ((u.y & 0xFFFFu) << 16u)),
              unpackHalf2x16((u.z & 0xFFFFu) | ((u.w & 0xFFFFu) << 16u)));
}

// Game colour (rgb, weight) -> premultiplied exposed signal.
vec4 ToSignal(vec4 c, float exposure) {
  const float a = clamp(c.a, 0.0, 1.0);
  return SanitizeSignal(vec4(max(c.rgb, vec3(0.0)) * (a * exposure), a));
}

// This frame's raw trace result at pixel p of the denoise image (0 outside it).
vec4 LoadRawSignal(ivec2 p, float exposure) {
  if (!Inside(p, DnSize())) return vec4(0.0);
  return ToSignal(DecodeHalf4(texelFetch(CurrColorTex, p + GameOrigin(), 0)), exposure);
}

// History is stored unexposed; the game rescales its own history the same way.
vec4 HistoryToSignal(vec4 h, float exposure) {
  return SanitizeSignal(vec4(max(h.rgb, vec3(0.0))
                                 * (TAA._fPreviousFrameExposureCompensation * exposure),
                             h.a));
}

vec4 SampleRadianceHistory(vec2 uv, float exposure) {
  return HistoryToSignal(textureLod(RadianceHist, uv, 0.0), exposure);
}

// Catmull-Rom read of the history (4x4 footprint as 5 bilinear taps; the four
// corner texels, whose weights are tiny, are left out). Re-sampling the history
// bilinearly every frame softens fine detail a little more each time the camera
// moves; this keeps it sharp. Overshoot is clamped by HistoryToSignal (no
// negative colour) and by the temporal pass's neighbourhood clip.
vec4 SampleRadianceHistoryCatmullRom(vec2 uv, float exposure) {
  const vec2 size = vec2(DnSize());
  const vec2 position = uv * size;
  const vec2 centre1 = floor(position - 0.5) + 0.5;  // texel centre left/above the sample
  const vec2 f = position - centre1;
  const vec2 w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
  const vec2 w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
  const vec2 w2 = f * (0.5 + f * (2.0 - 1.5 * f));
  const vec2 w3 = f * f * (-0.5 + 0.5 * f);
  const vec2 w12 = w1 + w2;
  const vec2 uv0 = (centre1 - 1.0) / size;
  const vec2 uv12 = (centre1 + w2 / w12) / size;
  const vec2 uv3 = (centre1 + 2.0) / size;
  const float k0 = w12.x * w0.y;
  const float k1 = w0.x * w12.y;
  const float k2 = w12.x * w12.y;
  const float k3 = w3.x * w12.y;
  const float k4 = w12.x * w3.y;
  const vec4 sum = textureLod(RadianceHist, vec2(uv12.x, uv0.y), 0.0) * k0
                   + textureLod(RadianceHist, vec2(uv0.x, uv12.y), 0.0) * k1
                   + textureLod(RadianceHist, uv12, 0.0) * k2
                   + textureLod(RadianceHist, vec2(uv3.x, uv12.y), 0.0) * k3
                   + textureLod(RadianceHist, vec2(uv12.x, uv3.y), 0.0) * k4;
  return HistoryToSignal(sum / (k0 + k1 + k2 + k3 + k4), exposure);
}

// The history value the temporal pass blends with: bilinear (AMD) at Sharpness 0,
// Catmull-Rom at 100%.
vec4 SampleRadianceHistorySharp(vec2 uv, float exposure) {
  const float sharpness = clamp(sp.denoise2.w, 0.0, 1.0);
  const vec4 bilinear = SampleRadianceHistory(uv, exposure);
  if (sharpness <= 0.0) return bilinear;
  return mix(bilinear, SampleRadianceHistoryCatmullRom(uv, exposure), sharpness);
}
vec4 LoadRadianceHistory(ivec2 p, float exposure) {
  p = clamp(p, ivec2(0), DnSize() - 1);
  return HistoryToSignal(texelFetch(RadianceHist, p, 0), exposure);
}
vec3 SampleNormalHistory(vec2 uv) { return SafeNormalize(textureLod(GuideHist, uv, 0.0).xyz); }
vec3 LoadNormalHistory(ivec2 p) {
  p = clamp(p, ivec2(0), DnSize() - 1);
  return SafeNormalize(texelFetch(GuideHist, p, 0).xyz);
}
float SampleRoughnessHistory(vec2 uv) { return textureLod(GuideHist, uv, 0.0).w; }
float SampleDepthHistory(vec2 uv) { return textureLod(DepthHist, uv, 0.0).x; }
float LoadDepthHistory(ivec2 p) {
  p = clamp(p, ivec2(0), DnSize() - 1);
  return texelFetch(DepthHist, p, 0).x;
}

vec2 UnpackStats(uint u) { return unpackHalf2x16(u); }
uint PackStats(float variance, float samples) { return packHalf2x16(vec2(variance, samples)); }

// Bilinear read of the packed (variance, sample count) history.
vec2 SampleStatsHistory(vec2 uv) {
  const ivec2 size = DnSize();
  const vec2 t = uv * vec2(size) - 0.5;
  const ivec2 b = ivec2(floor(t));
  const vec2 f = t - vec2(b);
  const ivec2 hi = size - 1;
  const vec2 s00 = UnpackStats(texelFetch(StatsHist, clamp(b, ivec2(0), hi), 0).x);
  const vec2 s10 = UnpackStats(texelFetch(StatsHist, clamp(b + ivec2(1, 0), ivec2(0), hi), 0).x);
  const vec2 s01 = UnpackStats(texelFetch(StatsHist, clamp(b + ivec2(0, 1), ivec2(0), hi), 0).x);
  const vec2 s11 = UnpackStats(texelFetch(StatsHist, clamp(b + ivec2(1, 1), ivec2(0), hi), 0).x);
  return mix(mix(s00, s10, f.x), mix(s01, s11, f.x), f.y);
}

struct Surface {
  vec3 normal;
  float roughness;
  float depth;
  bool valid;
};

Surface LoadSurface(ivec2 p) {
  Surface s;
  s.normal = vec3(0.0, 0.0, 1.0);
  s.roughness = 1.0;
  s.depth = 0.0;
  s.valid = false;
  if (!Inside(p, DnSize())) return s;
  const vec4 g = imageLoad(GuideCur, p);
  s.depth = imageLoad(DepthCur, p).x;
  s.valid = s.depth > 0.0;
  s.normal = SafeNormalize(g.xyz);
  s.roughness = clamp(g.w, 0.0, 1.0);
  return s;
}

bool IsGlossyReflection(float roughness) { return roughness < sp.denoise2.z; }

// sp.denoise.w: the debug view (bits 0-3) and the reprojection rule (bits 4-6; 0 = AMD's, as DGI's SSSR uses; the RT
// pass uses 1 since Dec 4 2026, rt_poc ReflectionDenoiseRule; test builds switch it with dgi-refl-test.txt "reproj=").
int ReprojectionRule() { return (int(sp.denoise.w + 0.5) >> 4) & 7; }
// Rule 5's cut-off (bits 7-12 and 13-18, in quarter pixels of this pass): no hit motion under the first, all of it
// from the second.
vec2 ReprojectionMotionRange() {
  const int w = int(sp.denoise.w + 0.5);
  const float lo = float((w >> 7) & 63) * 0.25;
  return vec2(lo, max(float((w >> 13) & 63) * 0.25, lo + 0.25));
}
bool IsMirrorReflection(float roughness) { return roughness < 0.0001; }

// Index of the game's full-resolution buffers (motion vectors) for an SSR pixel,
// exactly as the game's temporal filter computes it.
ivec2 FullResCoord(ivec2 game_pixel) {
  const ivec2 c = ivec2((vec2(game_pixel * (ivec2(2) * TAA._viScaleNeo4k.xy)) + vec2(0.5))
                        * TAA._fTemporalUpsamplingRatio);
  return clamp(c, ivec2(0), textureSize(MotionVectorTex, 0) - 1);
}

vec2 SurfaceMotion(ivec2 p) {
  const vec2 mv = texelFetch(MotionVectorTex, FullResCoord(p + GameOrigin()), 0).xy;
  return (any(isnan(mv)) || any(isinf(mv))) ? vec2(0.0) : mv;
}

// The reflection's own motion (its mirrored hit point), as written by the trace:
// 512 = no reflection here, 1024 = none for this pixel (the game then tries its
// four direct neighbours). False = no usable reflection motion.
bool ReflectionMotion(ivec2 p, out vec2 mv) {
  const ivec2 origin = GameOrigin();
  const ivec2 hi = origin + DnSize() - 1;
  const ivec2 g = p + origin;
  mv = texelFetch(ReflMotionVector, g, 0).xy;
  if (mv.x < 512.0) return true;
  if (mv.x != 1024.0) return false;
  const ivec2 offsets[4] = ivec2[](ivec2(1, 0), ivec2(-1, 0), ivec2(0, 1), ivec2(0, -1));
  for (int i = 0; i < 4; ++i) {
    const vec2 m = texelFetch(ReflMotionVector, clamp(g + offsets[i], origin, hi), 0).xy;
    if (m.x < 512.0) {
      mv = m;
      return true;
    }
  }
  return false;
}

// Reprojection rule 3 (RT test builds, Dec 4 2026): the reflection motion averaged over the 5x5 pixels around p
// (those with one). One pixel's motion is that of one random ray of the lobe, so on a glossy floor it jumps from
// pixel to pixel; the average keeps the reflected object's own motion (the aquarium's reflection moves unlike the
// floor) without the jumps. Ours, after NRD's idea of a spatially filtered hit distance for the virtual motion.
bool ReflectionMotionAveraged(ivec2 p, out vec2 mv) {
  const ivec2 origin = GameOrigin();
  const ivec2 hi = origin + DnSize() - 1;
  const ivec2 g = p + origin;
  vec2 sum = vec2(0.0);
  float count = 0.0;
  for (int y = -2; y <= 2; ++y) {
    for (int x = -2; x <= 2; ++x) {
      const vec2 m = texelFetch(ReflMotionVector, clamp(g + ivec2(x, y), origin, hi), 0).xy;
      if (m.x < 512.0) {
        sum += m;
        count += 1.0;
      }
    }
  }
  mv = count > 0.0 ? sum / count : vec2(0.0);
  return count > 0.0;
}

vec4 SampleAverageRadiance(ivec2 p) {
  const ivec2 size = DnSize();
  const ivec2 round_up8 = ((size + 7) / 8) * 8;
  return textureLod(AverageIn, (vec2(p) + 0.5) / vec2(round_up8), 0.0);
}

// From "Temporal Reprojection Anti-Aliasing" (Playdead, MIT): clips towards the box centre.
vec4 ClipAABB(vec4 aabb_min, vec4 aabb_max, vec4 prev_sample) {
  const vec4 aabb_center = 0.5 * (aabb_max + aabb_min);
  const vec4 extent_clip = 0.5 * (aabb_max - aabb_min) + 0.001;
  const vec4 color_vector = prev_sample - aabb_center;
  const vec4 color_vector_clip = abs(color_vector / extent_clip);
  const float max_abs_unit = max(max(color_vector_clip.x, color_vector_clip.y),
                                 max(color_vector_clip.z, color_vector_clip.w));
  return max_abs_unit > 1.0 ? aabb_center + color_vector / max_abs_unit : prev_sample;
}

// ---- Groupshared signal tile (16x16 around the 8x8 group) -------------------
void StoreSignalShared(ivec2 i, vec4 s) {
  g_s0[i.y][i.x] = packHalf2x16(s.xy);
  g_s1[i.y][i.x] = packHalf2x16(s.zw);
}
vec4 LoadSignalShared(ivec2 i) {
  return vec4(unpackHalf2x16(g_s0[i.y][i.x]), unpackHalf2x16(g_s1[i.y][i.x]));
}

const ivec2 kTileOffsets[4] = ivec2[](ivec2(0, 0), ivec2(8, 0), ivec2(0, 8), ivec2(8, 8));

// source 0: this frame's raw trace result, 1: the prefiltered result.
void InitializeSignalShared(ivec2 dispatch_id, ivec2 local_id, float exposure, int source) {
  const ivec2 base = dispatch_id - 4;
  vec4 values[4];
  for (int i = 0; i < 4; ++i) {
    const ivec2 q = base + kTileOffsets[i];
    if (source == 0) {
      values[i] = LoadRawSignal(q, exposure);
    } else {
      values[i] = Inside(q, DnSize()) ? imageLoad(RadianceAlt, q) : vec4(0.0);
    }
  }
  for (int j = 0; j < 4; ++j) StoreSignalShared(local_id + kTileOffsets[j], values[j]);
}

struct Moments {
  vec4 mean;
  vec4 variance;
};

float LocalNeighborhoodKernelWeight(float i) {
  const float radius = float(kLocalNeighborhoodRadius) + 1.0;
  return exp(-kGaussianK * (i * i) / (radius * radius));
}

Moments EstimateLocalNeighborhoodInGroup(ivec2 centre) {
  Moments estimate;
  estimate.mean = vec4(0.0);
  estimate.variance = vec4(0.0);
  float accumulated_weight = 0.0;
  for (int j = -kLocalNeighborhoodRadius; j <= kLocalNeighborhoodRadius; ++j) {
    for (int i = -kLocalNeighborhoodRadius; i <= kLocalNeighborhoodRadius; ++i) {
      const vec4 s = LoadSignalShared(centre + ivec2(i, j));
      const float weight = LocalNeighborhoodKernelWeight(float(i)) * LocalNeighborhoodKernelWeight(float(j));
      accumulated_weight += weight;
      estimate.mean += s * weight;
      estimate.variance += s * s * weight;
    }
  }
  estimate.mean /= accumulated_weight;
  estimate.variance /= accumulated_weight;
  estimate.variance = abs(estimate.variance - estimate.mean * estimate.mean);
  return estimate;
}

// ---- Pass 0: reproject ------------------------------------------------------
float GetDisocclusionFactor(vec3 normal, vec3 history_normal, float linear_depth, float history_linear_depth) {
  return exp(-abs(1.0 - max(0.0, dot(normal, history_normal))) * kDisocclusionNormalWeight)
         * exp(-abs(history_linear_depth - linear_depth) / linear_depth * kDisocclusionDepthWeight);
}

float GetLuminanceWeight(vec4 s) {
  return max(exp(-Luminance(s) * kAvgRadianceLuminanceWeight), 1.0e-2);
}

float Dot2(vec4 a) { return dot(a, a); }

// Rule 6 (Dec 4 2026): the most frames the history may count where the surface history failed the distance test.
// NRD ReBLUR keeps a short "fast history" (4 frames) to pull a lagging history back instead of dropping it.
const float kRule6FailedHistoryFrames = 4.0;
float g_history_cap = 1.0e9;  // PickReprojection: a cap on the history's frames (rule 6)

void PickReprojection(ivec2 p, ivec2 centre, Surface surface, float exposure,
                      out float disocclusion_factor, out vec2 reprojection_uv, out vec4 reprojection) {
  const ivec2 size = DnSize();
  const Moments local_neighborhood = EstimateLocalNeighborhoodInGroup(centre);
  const vec2 uv = (vec2(p) + 0.5) / vec2(size);
  const vec3 normal = surface.normal;
  const float linear_depth = surface.depth;
  vec3 history_normal;
  float history_linear_depth;
  {
    const vec2 surface_reprojection_uv = uv - SurfaceMotion(p);
    vec2 reflection_motion;
    const bool has_hit = ReprojectionRule() >= 3 ? ReflectionMotionAveraged(p, reflection_motion)
                                                 : ReflectionMotion(p, reflection_motion);
    const vec2 hit_reprojection_uv = has_hit ? uv - reflection_motion : surface_reprojection_uv;
    const vec3 surface_normal = SampleNormalHistory(surface_reprojection_uv);
    const vec3 hit_normal = SampleNormalHistory(hit_reprojection_uv);
    const vec4 surface_history = SampleRadianceHistory(surface_reprojection_uv, exposure);
    const vec4 hit_history = SampleRadianceHistory(hit_reprojection_uv, exposure);
    const float hit_normal_similarity = dot(hit_normal, normal);
    const float surface_normal_similarity = dot(surface_normal, normal);
    const float hit_roughness = SampleRoughnessHistory(hit_reprojection_uv);
    const float surface_roughness = SampleRoughnessHistory(surface_reprojection_uv);

    // Choose the reprojection based on similarity to the local neighbourhood.
    // Rule (RT test builds, Dec 4 2026; sp.denoise.w bits 4-6): 0 = AMD's (above), 1 = the surface's motion only,
    // 2 = on glossy surfaces less of the hit's motion the rougher they are, 3 = AMD's with the hit motion averaged
    // over 5x5 pixels (ReflectionMotionAveraged; rule 1 streaked the aquarium's floor reflection while turning). the author's floor "smoke": each pixel's hit
    // motion comes from one random ray of the lobe, so on a glossy floor it jumps from pixel to pixel and frame to
    // frame; with the camera's idle sway the history was fetched from scattered places and smeared into drifting
    // blobs. NRD's ReBLUR likewise leans on the virtual (hit) motion less as roughness grows.
    // 4 = rule 3's averaged hit motion only as far as the camera moves (Dec 4 2026, for the aquarium without the
    // smoke): NRD ReBLUR (REBLUR_TemporalAccumulation.cs.hlsl) scales its virtual-history amount by
    // slowMotionFactor = saturate(surface motion in pixels / 0.25), so under a quarter pixel per frame (the idle sway)
    // the surface's motion is used alone, as rule 1, and the reflection's own motion only once the camera moves.
    // 5 = rule 4 with a higher cut-off (Dec 4 2026): the author saw rule 4 end the aquarium reflection's flicker while
    // turning, but the boiling came back while standing still (the idle sway moves the picture by more than a
    // quarter pixel, so rule 4 already took the jumpy hit motion). Rule 1 under the range's start, rule 4's hit
    // motion fully from its end (sp.denoise.w bits 7-18; frame words 80-83 count the motion the fill sees).
    const int rule = ReprojectionRule();
    const float motion_px = length(SurfaceMotion(p) * vec2(size));
    const vec2 motion_range = ReprojectionMotionRange();
    const float slow_motion = rule == 4   ? clamp(motion_px / 0.25, 0.0, 1.0)
                              : rule == 5 ? smoothstep(motion_range.x, motion_range.y, motion_px)
                                          : 1.0;
    // 6 = rule 1 without dropping the history (Dec 4 2026): rule 1 threw the whole history away where the surface's
    // history failed the distance test below (the aquarium's floor reflection while turning, which moves unlike the
    // floor), so that spot started over, noisy, for a frame: the flicker the author saw. Rule 6 keeps the history but
    // lets it count at most kRule6FailedHistoryFrames there; the temporal resolve's clip to this frame's
    // neighbourhood (ClipAABB) still stops the smear.
    const bool rule6_failed = rule == 6
        && Dot2(surface_history - local_neighborhood.mean)
               > kReprojectSurfaceDiscardVarianceWeight * length(local_neighborhood.variance) + kSurfaceDiscardEpsilon;
    if (rule6_failed) g_history_cap = kRule6FailedHistoryFrames;
    if (rule != 1 && rule != 6 && has_hit && slow_motion > 0.0
        && hit_normal_similarity > kReprojectionNormalSimilarityThreshold  // mirror-reflection parallax
        && hit_normal_similarity + 1.0e-3 > surface_normal_similarity
        && abs(hit_roughness - surface.roughness) < abs(surface_roughness - surface.roughness) + 1.0e-3) {
      if (rule == 2 || rule >= 4) {
        const float hit_amount = rule >= 4 ? slow_motion : 1.0 - smoothstep(0.1, 0.4, surface.roughness);
        reprojection_uv = mix(surface_reprojection_uv, hit_reprojection_uv, hit_amount);
        history_normal = SampleNormalHistory(reprojection_uv);
        history_linear_depth = SampleDepthHistory(reprojection_uv);
        reprojection = SampleRadianceHistory(reprojection_uv, exposure);
      } else {
        history_normal = hit_normal;
        history_linear_depth = SampleDepthHistory(hit_reprojection_uv);
        reprojection_uv = hit_reprojection_uv;
        reprojection = hit_history;
      }
    } else if (rule == 6
               || Dot2(surface_history - local_neighborhood.mean)
                      <= kReprojectSurfaceDiscardVarianceWeight * length(local_neighborhood.variance)
                             + kSurfaceDiscardEpsilon) {
      // Surface reprojection, rejected on a simple distance test.
      history_normal = surface_normal;
      history_linear_depth = SampleDepthHistory(surface_reprojection_uv);
      reprojection_uv = surface_reprojection_uv;
      reprojection = surface_history;
    } else {
      disocclusion_factor = 0.0;
      reprojection_uv = surface_reprojection_uv;
      reprojection = vec4(0.0);
      return;
    }
  }
  disocclusion_factor = GetDisocclusionFactor(normal, history_normal, linear_depth, history_linear_depth);
  if (disocclusion_factor > kDisocclusionThreshold) {  // good enough
    reprojection = SampleRadianceHistorySharp(reprojection_uv, exposure);
    return;
  }

  // Not convinced of a disocclusion yet: look for the closest history sample nearby.
  {
    const vec2 dudv = 1.0 / vec2(size);
    const vec2 start_uv = reprojection_uv;
    for (int y = -1; y <= 1; ++y) {
      for (int x = -1; x <= 1; ++x) {
        const vec2 candidate_uv = start_uv + vec2(x, y) * dudv;
        const float weight = GetDisocclusionFactor(
            normal, SampleNormalHistory(candidate_uv), linear_depth, SampleDepthHistory(candidate_uv));
        if (weight > disocclusion_factor) {
          disocclusion_factor = weight;
          reprojection_uv = candidate_uv;
        }
      }
    }
    reprojection = SampleRadianceHistorySharp(reprojection_uv, exposure);
  }

  // Rare slow path (edges): rebuild the sample from the valid texels of its 2x2 footprint.
  if (disocclusion_factor < kDisocclusionThreshold) {
    const vec2 t = vec2(size) * reprojection_uv - 0.5;
    const ivec2 texel = ivec2(floor(t));
    const vec2 f = t - vec2(texel);
    const vec4 r00 = LoadRadianceHistory(texel + ivec2(0, 0), exposure);
    const vec4 r10 = LoadRadianceHistory(texel + ivec2(1, 0), exposure);
    const vec4 r01 = LoadRadianceHistory(texel + ivec2(0, 1), exposure);
    const vec4 r11 = LoadRadianceHistory(texel + ivec2(1, 1), exposure);
    const vec3 n00 = LoadNormalHistory(texel + ivec2(0, 0));
    const vec3 n10 = LoadNormalHistory(texel + ivec2(1, 0));
    const vec3 n01 = LoadNormalHistory(texel + ivec2(0, 1));
    const vec3 n11 = LoadNormalHistory(texel + ivec2(1, 1));
    const float d00 = LoadDepthHistory(texel + ivec2(0, 0));
    const float d10 = LoadDepthHistory(texel + ivec2(1, 0));
    const float d01 = LoadDepthHistory(texel + ivec2(0, 1));
    const float d11 = LoadDepthHistory(texel + ivec2(1, 1));
    const float half_threshold = kDisocclusionThreshold / 2.0;
    vec4 w;
    w.x = GetDisocclusionFactor(normal, n00, linear_depth, d00) > half_threshold ? 1.0 : 0.0;
    w.y = GetDisocclusionFactor(normal, n10, linear_depth, d10) > half_threshold ? 1.0 : 0.0;
    w.z = GetDisocclusionFactor(normal, n01, linear_depth, d01) > half_threshold ? 1.0 : 0.0;
    w.w = GetDisocclusionFactor(normal, n11, linear_depth, d11) > half_threshold ? 1.0 : 0.0;
    w.x *= (1.0 - f.x) * (1.0 - f.y);
    w.y *= f.x * (1.0 - f.y);
    w.z *= (1.0 - f.x) * f.y;
    w.w *= f.x * f.y;
    w /= max(w.x + w.y + w.z + w.w, 1.0e-3);
    reprojection = r00 * w.x + r10 * w.y + r01 * w.z + r11 * w.w;
    history_linear_depth = d00 * w.x + d10 * w.y + d01 * w.z + d11 * w.w;
    history_normal = n00 * w.x + n10 * w.y + n01 * w.z + n11 * w.w;
    disocclusion_factor = GetDisocclusionFactor(normal, history_normal, linear_depth, history_linear_depth);
  }
  if (disocclusion_factor < kDisocclusionThreshold) disocclusion_factor = 0.0;
}

// Pixel p's vote for its 8x8 block. Every thread of the group must call this (barriers).
bool GroupHasGlossy(ivec2 local_id, bool glossy) {
  if (local_id.x == 0 && local_id.y == 0) g_group_glossy = 0u;
  barrier();
  if (glossy) g_group_glossy = 1u;
  barrier();
  return g_group_glossy != 0u;
}

void Reproject(ivec2 p, ivec2 local_id) {
  const ivec2 size = DnSize();
  const float exposure = Exposure();
  const bool inside = Inside(p, size);
  const Surface surface = LoadSurface(p);
  // The neighbourhood tile is only read by glossy pixels (PickReprojection).
  if (GroupHasGlossy(local_id, inside && surface.valid && IsGlossyReflection(surface.roughness))) {
    InitializeSignalShared(p, local_id, exposure, 0);
  }
  barrier();

  const ivec2 centre = local_id + 4;
  vec4 radiance = inside ? LoadRawSignal(p, exposure) : vec4(0.0);
  float variance = 0.0;
  float num_samples = 0.0;
  vec4 reprojected = vec4(0.0);

  if (inside && surface.valid && IsGlossyReflection(surface.roughness)) {
    variance = 1.0;
    num_samples = 1.0;
    if (sp.denoise.y > 0.5) {
      float disocclusion_factor;
      vec2 reprojection_uv;
      vec4 reprojection;
      PickReprojection(p, centre, surface, exposure, disocclusion_factor, reprojection_uv, reprojection);
      if (all(greaterThan(reprojection_uv, vec2(0.0))) && all(lessThan(reprojection_uv, vec2(1.0)))
          && disocclusion_factor >= kDisocclusionThreshold) {
        const vec2 history = SampleStatsHistory(reprojection_uv);
        const float prev_variance = history.x;
        const float max_samples = max(8.0, sp.denoise2.y * SamplesForRoughness(surface.roughness));
        num_samples = min(min(max_samples, g_history_cap), history.y * disocclusion_factor + 1.0);
        const float new_variance = ComputeTemporalVariance(radiance, reprojection);
        variance = mix(new_variance, prev_variance, 1.0 / num_samples);
        reprojected = reprojection;
        // Mix the reprojection into the 8x8 average.
        radiance = mix(radiance, reprojection, 0.3);
      }
    }
  }
  if (inside) {
    imageStore(Reprojected, p, reprojected);
    imageStore(StatsCur, p, uvec4(PackStats(variance, num_samples), 0u, 0u, 0u));
  }

  // 8x8 -> 1 luminance-weighted average radiance.
  barrier();  // every neighbourhood read of the shared tile is done before it is reused
  float weight = GetLuminanceWeight(radiance);
  radiance *= weight;
  if (!inside || any(isinf(radiance)) || any(isnan(radiance)) || weight > 1.0e3) {
    radiance = vec4(0.0);
    weight = 0.0;
  }
  StoreSignalShared(local_id, radiance);
  g_sd[local_id.y][local_id.x] = weight;
  barrier();
  for (int i = 2; i <= 8; i = i * 2) {
    const int ox = local_id.x * i;
    const int oy = local_id.y * i;
    const int ix = local_id.x * i + i / 2;
    const int iy = local_id.y * i + i / 2;
    if (ix < 8 && iy < 8) {
      const vec4 sum = LoadSignalShared(ivec2(ox, oy)) + LoadSignalShared(ivec2(ox, iy))
                       + LoadSignalShared(ivec2(ix, oy)) + LoadSignalShared(ivec2(ix, iy));
      const float weight_sum = g_sd[oy][ox] + g_sd[iy][ox] + g_sd[oy][ix] + g_sd[iy][ix];
      StoreSignalShared(ivec2(ox, oy), sum);
      g_sd[oy][ox] = weight_sum;
    }
    barrier();
  }
  if (local_id.x == 0 && local_id.y == 0) {
    const vec4 sum = LoadSignalShared(ivec2(0, 0));
    imageStore(AverageOut, p / 8, sum / max(g_sd[0][0], 1.0e-3));
  }
}

// ---- Pass 1: spatial prefilter ----------------------------------------------
struct NeighborhoodSample {
  vec4 radiance;
  float variance;
  vec3 normal;
  float depth;
};

NeighborhoodSample LoadNeighborhoodShared(ivec2 i) {
  NeighborhoodSample s;
  s.radiance = LoadSignalShared(i);
  const vec2 nxy = unpackHalf2x16(g_s2[i.y][i.x]);
  const vec2 nzv = unpackHalf2x16(g_s3[i.y][i.x]);
  s.normal = vec3(nxy, nzv.x);
  s.variance = nzv.y;
  s.depth = g_sd[i.y][i.x];
  return s;
}

float GetEdgeStoppingNormalWeight(vec3 normal_p, vec3 normal_q) {
  return pow(max(dot(normal_p, normal_q), 0.0), kPrefilterNormalSigma);
}

float GetEdgeStoppingDepthWeight(float center_depth, float neighbor_depth) {
  if (neighbor_depth <= 0.0) return 0.0;  // no surface there
  return exp(-abs(center_depth - neighbor_depth) * center_depth * kPrefilterDepthSigma);
}

float GetRadianceWeight(vec4 center_radiance, vec4 neighbor_radiance, float variance) {
  return max(exp(-(kRadianceWeightBias + variance * kRadianceWeightVarianceK)
                 * length(center_radiance - neighbor_radiance)),
             1.0e-2);
}

void Prefilter(ivec2 p, ivec2 local_id) {
  const ivec2 size = DnSize();
  const float exposure = Exposure();
  {
    // No glossy pixel in this block: every pixel keeps its own value, as the full path
    // below writes for pixels that do not need the denoiser.
    const Surface own = LoadSurface(p);
    const bool own_inside = Inside(p, size);
    if (!GroupHasGlossy(local_id, own_inside && own.valid && IsGlossyReflection(own.roughness))) {
      if (!own_inside) return;
      const float own_variance = UnpackStats(imageLoad(StatsCur, p).x).x;
      imageStore(RadianceAlt, p, SanitizeSignal(LoadRawSignal(p, exposure)));
      imageStore(StatsAlt, p, uvec4(PackStats(own_variance, 0.0), 0u, 0u, 0u));
      return;
    }
  }
  {
    const ivec2 base = p - 4;
    vec4 radiance[4];
    float variance[4];
    vec3 normal[4];
    float depth[4];
    for (int i = 0; i < 4; ++i) {
      const ivec2 q = base + kTileOffsets[i];
      radiance[i] = LoadRawSignal(q, exposure);
      const Surface s = LoadSurface(q);
      variance[i] = Inside(q, size) ? UnpackStats(imageLoad(StatsCur, q).x).x : 0.0;
      normal[i] = s.normal;
      depth[i] = s.valid ? s.depth : 0.0;
    }
    for (int j = 0; j < 4; ++j) {
      const ivec2 t = local_id + kTileOffsets[j];
      StoreSignalShared(t, radiance[j]);
      g_s2[t.y][t.x] = packHalf2x16(normal[j].xy);
      g_s3[t.y][t.x] = packHalf2x16(vec2(normal[j].z, variance[j]));
      g_sd[t.y][t.x] = depth[j];
    }
  }
  barrier();
  if (!Inside(p, size)) return;  // no barrier follows

  const ivec2 centre = local_id + 4;
  const NeighborhoodSample center = LoadNeighborhoodShared(centre);
  const Surface surface = LoadSurface(p);
  vec4 resolved_radiance = center.radiance;
  float resolved_variance = center.variance;

  const bool needs_denoiser = surface.valid && center.variance > 0.0
                              && IsGlossyReflection(surface.roughness)
                              && !IsMirrorReflection(surface.roughness);
  if (needs_denoiser) {
    const vec4 avg_radiance = SampleAverageRadiance(p);
    // The initial weight removes fireflies: it costs some energy but is much more stable.
    float accumulated_weight = GetRadianceWeight(avg_radiance, center.radiance, center.variance);
    vec4 accumulated_radiance = center.radiance * accumulated_weight;
    float accumulated_variance = center.variance * accumulated_weight * accumulated_weight;
    // The first 15 numbers of Halton(2,3) stretched to [-3,3], skipping the centre.
    const ivec2 sample_offsets[15] = ivec2[](
        ivec2(0, 1), ivec2(-2, 1), ivec2(2, -3), ivec2(-3, 0), ivec2(1, 2), ivec2(-1, -2),
        ivec2(3, 0), ivec2(-3, 3), ivec2(0, -3), ivec2(-1, -1), ivec2(2, 1), ivec2(-2, -2),
        ivec2(1, 0), ivec2(0, 2), ivec2(3, -1));
    const float variance_weight =
        max(kPrefilterVarianceBias, 1.0 - exp(-(center.variance * kPrefilterVarianceWeight)));
    // Detroit addition ("Denoiser Sharpness"): AMD blurs over the same 7x7 area at
    // any roughness, which softens near-mirror surfaces such as puddles. Sharpness
    // scales the neighbours down on smooth surfaces only (fully at roughness 0, not
    // at all from roughness 0.5 up). 0 = AMD's filter unchanged.
    const float spatial_scale =
        1.0 - clamp(sp.denoise2.w, 0.0, 1.0) * (1.0 - clamp(surface.roughness / 0.5, 0.0, 1.0));
    for (int i = 0; i < 15; ++i) {
      const NeighborhoodSample neighbor = LoadNeighborhoodShared(centre + sample_offsets[i]);
      float weight = 1.0;
      weight *= GetEdgeStoppingNormalWeight(surface.normal, SafeNormalize(neighbor.normal));
      weight *= GetEdgeStoppingDepthWeight(surface.depth, neighbor.depth);
      weight *= GetRadianceWeight(avg_radiance, neighbor.radiance, center.variance);
      weight *= variance_weight * spatial_scale;
      accumulated_weight += weight;
      accumulated_radiance += weight * neighbor.radiance;
      accumulated_variance += weight * weight * neighbor.variance;
    }
    resolved_radiance = accumulated_radiance / accumulated_weight;
    resolved_variance = accumulated_variance / (accumulated_weight * accumulated_weight);
  }
  imageStore(RadianceAlt, p, SanitizeSignal(resolved_radiance));
  imageStore(StatsAlt, p, uvec4(PackStats(resolved_variance, 0.0), 0u, 0u, 0u));
}

// ---- Pass 2: temporal resolve, then the game's filtered-reflection output ----
// Game packing: the lowest mantissa bit of red = "clamp event" (none here), of
// green = "pixel written", of alpha = the trace's paired-ray flag.
vec4 PackGameOutput(vec3 rgb, float alpha, bool pair_flag) {
  const uint r = (packHalf2x16(vec2(rgb.r, 0.0)) & 0xFFFFu) & 0xFFFEu;
  const uint g = ((packHalf2x16(vec2(rgb.g, 0.0)) & 0xFFFFu) & 0xFFFEu) | 1u;
  const uint a = ((packHalf2x16(vec2(alpha, 0.0)) & 0xFFFFu) & 0xFFFEu) | (pair_flag ? 1u : 0u);
  return vec4(unpackHalf2x16(r).x, unpackHalf2x16(g).x, rgb.b, unpackHalf2x16(a).x);
}

void ResolveTemporal(ivec2 p, ivec2 local_id, ivec2 group_id) {
  const ivec2 size = DnSize();
  const float exposure = Exposure();
  if (local_id.x == 0 && local_id.y == 0) g_tile_bits = 0u;
  const bool inside = Inside(p, size);
  const Surface surface = LoadSurface(p);
  // The neighbourhood tile is only read by glossy pixels (the temporal resolve below).
  const bool group_glossy =
      GroupHasGlossy(local_id, inside && surface.valid && IsGlossyReflection(surface.roughness));
  if (group_glossy) InitializeSignalShared(p, local_id, exposure, 1);
  barrier();

  const ivec2 centre = local_id + 4;
  vec4 new_signal = vec4(0.0);
  if (inside) new_signal = group_glossy ? LoadSignalShared(centre) : imageLoad(RadianceAlt, p);
  float new_variance = inside ? UnpackStats(imageLoad(StatsAlt, p).x).x : 0.0;
  const vec2 current_stats = inside ? UnpackStats(imageLoad(StatsCur, p).x) : vec2(0.0);
  const float num_samples = current_stats.y;

  if (inside && surface.valid && IsGlossyReflection(surface.roughness)) {
    const vec4 avg_radiance = SampleAverageRadiance(p);
    const vec4 old_signal = imageLoad(Reprojected, p);
    Moments local_neighborhood = EstimateLocalNeighborhoodInGroup(centre);
    // Clip the history against this frame's local statistics.
    const vec4 color_std = (sqrt(local_neighborhood.variance) + length(local_neighborhood.mean - avg_radiance))
                           * sp.denoise.z * 1.4;
    local_neighborhood.mean = mix(local_neighborhood.mean, avg_radiance, 0.2);
    const vec4 clipped_old_signal =
        ClipAABB(local_neighborhood.mean - color_std, local_neighborhood.mean + color_std, old_signal);
    const float accumulation_speed = 1.0 / max(num_samples, 1.0);
    const float weight = 1.0 - accumulation_speed;
    // Blend with the average for small sample counts.
    new_signal = mix(new_signal, avg_radiance, 1.0 / max(num_samples + 1.0, 1.0));
    // Clip outliers.
    new_signal = ClipAABB(avg_radiance - color_std, avg_radiance + color_std, new_signal);
    // Blend with the history.
    new_signal = mix(new_signal, clipped_old_signal, weight);
    new_variance = mix(ComputeTemporalVariance(new_signal, clipped_old_signal), new_variance, weight);
    if (any(isinf(new_signal)) || any(isnan(new_signal)) || isinf(new_variance) || isnan(new_variance)) {
      new_signal = vec4(0.0);
      new_variance = 0.0;
    }
  }
  new_signal = SanitizeSignal(new_signal);

  uint tile_bits = 0u;
  if (inside) {
    // Next frame's history (unexposed).
    imageStore(RadianceOut, p, vec4(new_signal.rgb / exposure, new_signal.a));
    imageStore(StatsCur, p, uvec4(PackStats(new_variance, num_samples), 0u, 0u, 0u));

    const ivec2 g = p + GameOrigin();
    const bool top_fringe =
        p.y > int((TAA._vfViewportSize_InvSize.y - 1.0) - float(TAA._iSSRTopFringe));
    const bool has_data = !top_fringe && texelFetch(ReflMotionVector, g, 0).x != 512.0;
    if (!Inside(g, imageSize(OutSSRColorPass))) {
      // Outside the game's image (never expected): write nothing.
    } else if (!has_data) {
      imageStore(OutSSRColorPass, g, vec4(0.0));
    } else {
      const uvec4 raw_bits = texelFetch(CurrColorTex, g, 0);
      const bool pair_flag = (raw_bits.w & 1u) != 0u;
      float alpha = new_signal.a;
      vec3 rgb = alpha > 1.0e-4 ? new_signal.rgb / (alpha * exposure) : vec3(0.0);
      if (!surface.valid) {
        // No guide for this pixel (should not happen): pass the trace result through.
        const vec4 raw = DecodeHalf4(raw_bits);
        rgb = max(raw.rgb, vec3(0.0));
        alpha = clamp(raw.a, 0.0, 1.0);
      }
      const int debug_view = int(sp.denoise.w + 0.5) & 15;
      if (debug_view == 1) {
        // Accumulated history samples: black = none (fresh), white = the maximum.
        rgb = vec3(num_samples / max(sp.denoise2.y, 1.0)) / exposure;
        alpha = 1.0;
      } else if (debug_view == 2) {
        rgb = vec3(sqrt(max(new_variance, 0.0))) / exposure;
        alpha = 1.0;
      }
      rgb = clamp(rgb, vec3(0.0), vec3(60000.0));
      imageStore(OutSSRColorPass, g, PackGameOutput(rgb, clamp(alpha, 0.0, 1.0), pair_flag));
      tile_bits = 64u;  // tile has reflection data, no clamp events
    }
  }
  if (tile_bits != 0u) atomicOr(g_tile_bits, tile_bits);
  barrier();
  if (local_id.x == 0 && local_id.y == 0 && Inside(group_id, imageSize(ClampEventTileTexture))) {
    imageStore(ClampEventTileTexture, group_id, uvec4(g_tile_bits, 0u, 0u, 0u));
  }
}

void main() {
  const ivec2 p = ivec2(gl_GlobalInvocationID.xy);
  const ivec2 local_id = ivec2(gl_LocalInvocationID.xy);
  if (kPass == 0) {
    Reproject(p, local_id);
  } else if (kPass == 1) {
    Prefilter(p, local_id);
  } else {
    ResolveTemporal(p, local_id, ivec2(gl_WorkGroupID.xy));
  }
}
