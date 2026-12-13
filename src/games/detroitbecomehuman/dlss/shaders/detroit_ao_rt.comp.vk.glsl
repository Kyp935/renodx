#version 460
#extension GL_EXT_ray_query : require

// Detroit RTAO (ray-traced ambient occlusion) - research builds only (DETROIT_RT_POC).
//
// Pass 2 (alternative to detroit_ao_main / detroit_ao_vbao): a few short rays per pixel into the
// ray-traced scene DGI builds from the game's own draws (rt_poc.cpp), at the game's AO resolution.
// Same bindings and outputs as detroit_ao_vbao (set 1), so the depth prefilter before it and the
// denoise that replaces the game's HBAO blur are shared. The game runs this pass on its async compute
// queue, before the frame's scene exists (built at the SSR pass on the graphics queue): set 2 is the
// LAST finished scene (the previous frame's), and RtaoFrame moves the rays from this frame's view into
// that frame's view. Static scenery is exact; moving objects are a frame behind, so hits on them keep a
// larger near gap (they would otherwise shade the object they start on).
//
// Sources (RT-NEXT-AGENT-PROMPT-8 section 6, rtao-progress-2026-12-01.md):
//  - nvpro-samples vk_raytracing_tutorial_KHR ray_tracing_ao/shaders/ao.comp: compute + ray query,
//    cosine-weighted hemisphere, tMax = AO radius, per-ray weight 1 - t / radius when distance based,
//    AO = mean, then a power.
//  - NVIDIA Kickstart RT Reflection_AO_rt.hlsli: one ray per pixel, cosine hemisphere, origin offset
//    with the distance from the camera, opaque geometry, ao = saturate(hit t / radius).
//  - Microsoft D3D12RaytracingRealTimeDenoisedAmbientOcclusion: cosine sample sets rotated per frame,
//    the hit distance is needed (closest hit, not "first hit ends"), a denoiser afterwards.
// RTAO history (Dec 2, RtPocAoHistory=1 default): one ray per pixel; this pass writes the raw visibility
// (RawAO, set 3) and detroit_ao_rt_history blends it with the pixel's history (Microsoft's temporal cache).
// Ours: the ray start and near-hit rule are the reflection trace's (detroit_rt_reflect.glsli: 3 mm +
// 2 mm per metre along the normal; hits closer than the near distance are ignored, URTI v56); the
// space change is the PoC coverage test's (detroit_rt_poc_coverage: scene = (x, -y, -z) of this
// view space).
//
// SPDX-License-Identifier: MIT

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

// Must match xegtao::Constants in xegtao_state.hpp (std140, 112 bytes).
layout(set = 1, binding = 10, std140) uniform AoConstants {
  vec4 ao_viewport;   // AO width, height, 1/width, 1/height (= the game's AO output)
  vec4 depth_size;    // depth width, height, 1/width, 1/height
  vec4 projection;    // HBAO _vfProjSetup.x, _vfProjSetup.y, _vfProjCoef.z, sky view Z
  vec4 ndc_to_view;   // mul.x, mul.y, add.x, add.y (x right, y up)
  vec4 gtao;          // effect radius (m), falloff range (0..1), final power, denoise blur beta
  vec4 quality;       // RTAO: rays per pixel, near distance for static scenery (m), depth mip offset, frame index
  vec4 split;         // denoise only (x, y); RTAO: z = near distance for moving objects (m), w = test mask
                      // (0 everything; 1 static scenery only, 2 moving objects only: the F5 set's diagnostics)
} pc;

// Written when the game submits this pass (rt_poc.cpp WriteAoParams; binding 19 = the CORTAO constants'
// place): this frame's scene-space point -> the traced scene's (rows of a 3x4), info.x = 1 when valid.
// The second half (Dec 2) belongs to the history pass (detroit_ao_rt_history); history.z = 1: the history
// is on, so this pass writes its raw visibility to RawAO and the history pass writes OutAO.
layout(set = 1, binding = 19, std140) uniform RtaoFrame {
  vec4 row0;
  vec4 row1;
  vec4 row2;
  uvec4 info;
  vec4 prev0;
  vec4 prev1;
  vec4 prev2;
  uvec4 history;
  // The ray probe (test builds, Dec 4 2026 night; bytes 128-143, written by xegtao_runtime.cpp each RTAO record):
  // x = 1 on, y / z the AO pixel, w the record's block (0-15) in RtaoStats.
  uvec4 probe;
  // Options (Dec 5 2026; bytes 144-159, xegtao_runtime.cpp): x = 1 skips back-facing triangles (test word "aoback").
  uvec4 options;
} rtao;

layout(set = 1, binding = 5) uniform sampler2D ViewZ;  // 5 MIPs, point sampler
layout(set = 1, binding = 6, r16f) uniform writeonly image2D OutAO;
layout(set = 1, binding = 7, r32f) uniform writeonly image2D OutEdges;
// The history pass's input (Dec 2): this frame's visibility before the final power, -1 = no value.
layout(set = 3, binding = 0, r16f) uniform writeonly image2D RawAO;

layout(set = 2, binding = 0) uniform accelerationStructureEXT RtScene;
// The scene's instances (detroit_rt_common.glsli RtInstance): the mask byte tells moving objects (0x02:
// characters, cloth) from static scenery (0x01, remembered objects included).
struct RtInstance {
  vec4 row0;
  vec4 row1;
  vec4 row2;
  uint custom_index_and_mask;
  uint sbt_offset_and_flags;
  uint reference_low;
  uint reference_high;
};
layout(set = 2, binding = 2, std430) readonly buffer RtInstances { RtInstance rt_instances[]; };

// A hit instance's "moving" kind bit; an index outside the bound instance range (never expected) counts as not
// moving instead of reading past the buffer (Dec 5 2026 code review, Dec 2 Worth 26).
bool InstanceMoving(uint instance) {
  if (instance >= uint(rt_instances.length())) return false;
  return ((rt_instances[instance].custom_index_and_mask >> 24u) & 0x02u) != 0u;
}
// The ray probe (test builds, Dec 4 2026 night: the dark strip over the bedroom's framed picture). The scene's job
// header (detroit_rt_common.glsli RtJobs: instances below job_count are this fill's placed objects, the rest
// remembered copies whose custom index is their mesh id) and its frame block (the fill number, so the CPU finds what
// each placed instance was). The probe writes its block after the history pass's 16 x 8 counters (set 3 binding 3,
// xegtao_runtime.cpp; the CPU reads a block 8 records later, rt_poc NoteAoProbe).
layout(set = 2, binding = 1, std430) readonly buffer RtJobs {
  uint job_count;
  uint capacity;
  uint ray_mask;
  uint flags;
  uvec4 entries[];  // w: bit 31 static ghost candidate, bits 0-23 its mesh id; moving: bits 24-26 what the fill did
} rt_jobs;
layout(set = 2, binding = 5, std430) readonly buffer RtSceneFrame {
  mat4 inv_view;
  mat4 view;
  uint fill;
} rt_frame;
layout(set = 3, binding = 3, std430) buffer RtaoStats { uint rtao_stats[]; };
const uint kProbeBase = 128u;       // xegtao_runtime.cpp kRtaoStatsBlocks * kRtaoStatsWords
const uint kProbeRays = 64u;        // xegtao_state.hpp kRtaoProbeRays (an 8 x 8 cosine set)
const uint kProbeHeaderWords = 16u;
const uint kProbeRayWords = 8u;
const uint kProbeWords = kProbeHeaderWords + kProbeRays * kProbeRayWords;

const float kPi = 3.1415926535897932;

vec3 ViewspacePosition(vec2 screen_pos, float view_z) {
  return vec3((pc.ndc_to_view.xy * screen_pos + pc.ndc_to_view.zw) * view_z, view_z);
}

float SampleViewZ(vec2 uv, float mip) { return textureLod(ViewZ, uv, mip).r; }

// Back faces (Dec 5 2026, the bedroom picture strip: the probe saw rays leave the visible wall and hit the BACK of a
// wall mesh 8-13 cm in front of it, which the game's back-face culling hides). With options.x = 1 every triangle is a
// candidate (no-opaque flag) and only front faces are confirmed, so a ray passes through a back face as the game's
// raster does. Off (0): opaque, a hit on either side occludes (the rule before).
// Dec 5 2026 (night): the same rule in hardware. The scene's instances no longer disable facing culling (no other ray
// asks for culling, so nothing else changes), and the cull flag skips back faces during traversal instead of sending
// every triangle through AO_PROCEED (non-opaque candidates are the slow path: RTAO cost ~5.4 ms). Facing is defined the
// same way for the cull flag and rayQueryGetIntersectionFrontFaceEXT, so the result is the same.
uint AoRayFlags() {
  return rtao.options.x == 1u ? (gl_RayFlagsOpaqueEXT | gl_RayFlagsCullBackFacingTrianglesEXT) : gl_RayFlagsOpaqueEXT;
}
#define AO_PROCEED(q)                                                                         \
  while (rayQueryProceedEXT(q)) {                                                             \
    if (rayQueryGetIntersectionTypeEXT(q, false) == gl_RayQueryCandidateIntersectionTriangleEXT \
        && rayQueryGetIntersectionFrontFaceEXT(q, false)) {                                   \
      rayQueryConfirmIntersectionEXT(q);                                                      \
    }                                                                                         \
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

// XeGTAO_CalculateNormal
vec3 CalculateNormal(vec4 edges_lrtb, vec3 center, vec3 left, vec3 right, vec3 top, vec3 bottom) {
  vec4 accepted = clamp(vec4(edges_lrtb.x * edges_lrtb.z, edges_lrtb.z * edges_lrtb.y,
                             edges_lrtb.y * edges_lrtb.w, edges_lrtb.w * edges_lrtb.x) + 0.01,
                        0.0, 1.0);
  left = normalize(left - center);
  right = normalize(right - center);
  top = normalize(top - center);
  bottom = normalize(bottom - center);
  vec3 normal = accepted.x * cross(left, top) + accepted.y * cross(top, right)
                + accepted.z * cross(right, bottom) + accepted.w * cross(bottom, left);
  return normalize(normal);
}

// Hilbert curve + R2 sequence spatio-temporal noise (XeGTAO vaGTAO.hlsl, as detroit_ao_vbao).
uint HilbertIndex(uint pos_x, uint pos_y) {
  const uint kHilbertWidth = 64u;
  uint index = 0u;
  for (uint level = kHilbertWidth / 2u; level > 0u; level /= 2u) {
    uint region_x = (pos_x & level) > 0u ? 1u : 0u;
    uint region_y = (pos_y & level) > 0u ? 1u : 0u;
    index += level * level * ((3u * region_x) ^ region_y);
    if (region_y == 0u) {
      if (region_x == 1u) {
        pos_x = (kHilbertWidth - 1u) - pos_x;
        pos_y = (kHilbertWidth - 1u) - pos_y;
      }
      uint temp = pos_x;
      pos_x = pos_y;
      pos_y = temp;
    }
  }
  return index;
}

vec2 SpatioTemporalNoise(uvec2 pixel, uint temporal_index) {
  uint index = HilbertIndex(pixel.x % 64u, pixel.y % 64u);
  index += 288u * (temporal_index % 64u);
  return fract(0.5 + float(index) * vec2(0.75487766624669276005, 0.5698402909980532659114));
}

// Orthonormal basis around n (Duff et al. 2017, "Building an Orthonormal Basis, Revisited").
void Basis(vec3 n, out vec3 t, out vec3 b) {
  float s = n.z >= 0.0 ? 1.0 : -1.0;
  float a = -1.0 / (s + n.z);
  float c = n.x * n.y * a;
  t = vec3(1.0 + s * n.x * n.x * a, s * c, -s * n.x);
  b = vec3(c, s + n.y * n.y * a, -n.y);
}

// Cosine-weighted direction in the hemisphere around n (nvpro ao.comp's mapping).
vec3 CosineDirection(vec2 u, vec3 n, vec3 t, vec3 b) {
  float r = sqrt(u.y);
  float phi = 2.0 * kPi * u.x;
  vec3 local = vec3(cos(phi) * r, sin(phi) * r, sqrt(max(1.0 - u.y, 0.0)));
  return normalize(t * local.x + b * local.y + n * local.z);
}

// The probe's trace: as the AO rays (opaque, closest hit; a moving object's hit closer than the moving near gap is
// not trusted and the ray goes again into the static scenery only). Writes one ray's 8 words.
void ProbeRay(uint at, vec3 origin, vec3 direction, float near_t, float moving_near_t, float radius, uint ray_mask) {
  float hit_t = radius;
  uint instance_plus_one = 0u;
  uint primitive_and_flags = 0u;
  rayQueryEXT query;
  rayQueryInitializeEXT(query, RtScene, AoRayFlags(), ray_mask, origin, near_t, direction, radius);
  AO_PROCEED(query)
  if (rayQueryGetIntersectionTypeEXT(query, true) == gl_RayQueryCommittedIntersectionTriangleEXT) {
    hit_t = rayQueryGetIntersectionTEXT(query, true);
    uint instance = uint(rayQueryGetIntersectionInstanceIdEXT(query, true));
    instance_plus_one = instance + 1u;
    primitive_and_flags = (uint(rayQueryGetIntersectionPrimitiveIndexEXT(query, true)) & 0x0FFFFFFFu)
                          | (rayQueryGetIntersectionFrontFaceEXT(query, true) ? 0x20000000u : 0u);
    bool moving = InstanceMoving(instance);
    if (moving && hit_t < moving_near_t) {
      hit_t = radius;
      instance_plus_one = 0u;
      primitive_and_flags = 0x10000000u;  // bit 28: a moving object's near hit was dropped
      const uint probe_static = (ray_mask & 0x01u) != 0u ? 0x01u : (ray_mask & 0x40u);  // 0x40: remembered left out
      if (probe_static != 0u) {
        rayQueryEXT static_query;
        rayQueryInitializeEXT(static_query, RtScene, AoRayFlags(), probe_static, origin, near_t, direction, radius);
        AO_PROCEED(static_query)
        if (rayQueryGetIntersectionTypeEXT(static_query, true) == gl_RayQueryCommittedIntersectionTriangleEXT) {
          hit_t = rayQueryGetIntersectionTEXT(static_query, true);
          instance_plus_one = uint(rayQueryGetIntersectionInstanceIdEXT(static_query, true)) + 1u;
          primitive_and_flags = 0x10000000u
                                | (uint(rayQueryGetIntersectionPrimitiveIndexEXT(static_query, true)) & 0x0FFFFFFFu)
                                | (rayQueryGetIntersectionFrontFaceEXT(static_query, true) ? 0x20000000u : 0u);
        }
      }
    }
  }
  rtao_stats[at + 0u] = instance_plus_one;
  rtao_stats[at + 1u] = floatBitsToUint(hit_t);
  rtao_stats[at + 2u] = primitive_and_flags;
  if (instance_plus_one != 0u && instance_plus_one - 1u < uint(rt_instances.length())) {
    const uint instance = instance_plus_one - 1u;
    const RtInstance hit = rt_instances[instance];
    rtao_stats[at + 3u] = hit.custom_index_and_mask;
    // The object's origin in the traced scene's view space (metres).
    rtao_stats[at + 4u] = floatBitsToUint(hit.row0.w);
    rtao_stats[at + 5u] = floatBitsToUint(hit.row1.w);
    rtao_stats[at + 6u] = floatBitsToUint(hit.row2.w);
    // Placed: its job word (mesh id of static ghost candidates; moving kind). Remembered copy: all bits set.
    rtao_stats[at + 7u] = instance < rt_jobs.job_count ? rt_jobs.entries[instance].w : 0xFFFFFFFFu;
  } else {
    for (uint k = 3u; k < kProbeRayWords; ++k) rtao_stats[at + k] = 0u;
  }
}

// The hidden-hit check (Dec 5 2026): a hit point in the traced scene's view, back into this frame's view and onto the
// screen. True when it lands on screen, in front of the camera, and clearly in front of the visible depth there (the
// nearest of the pixel and its 4 neighbours, so a real object's edge is never taken for hidden).
bool HiddenHit(vec3 hit, float mip) {
  mat3 turn = transpose(mat3(rtao.row0.xyz, rtao.row1.xyz, rtao.row2.xyz));
  vec3 move = vec3(rtao.row0.w, rtao.row1.w, rtao.row2.w);
  vec3 q = (transpose(turn) * (hit - move)) * vec3(1.0, -1.0, -1.0);
  if (!(q.z > 0.05)) return false;
  vec2 uv = (q.xy / q.z - pc.ndc_to_view.zw) / pc.ndc_to_view.xy;
  if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0)))) return false;
  vec2 px = pc.ao_viewport.zw;
  float scene_z = SampleViewZ(uv, mip);
  scene_z = min(scene_z, SampleViewZ(uv + vec2(px.x, 0.0), mip));
  scene_z = min(scene_z, SampleViewZ(uv - vec2(px.x, 0.0), mip));
  scene_z = min(scene_z, SampleViewZ(uv + vec2(0.0, px.y), mip));
  scene_z = min(scene_z, SampleViewZ(uv - vec2(0.0, px.y), mip));
  if (!(scene_z > 0.0)) return false;
  return q.z < scene_z - (0.01 + 0.004 * scene_z);
}

void main() {
  ivec2 pixel = ivec2(gl_GlobalInvocationID.xy);
  ivec2 size = ivec2(pc.ao_viewport.xy);
  if (any(greaterThanEqual(pixel, size))) return;

  vec2 pixel_size = pc.ao_viewport.zw;
  vec2 uv = (vec2(pixel) + 0.5) * pixel_size;
  float base_mip = pc.quality.z;

  float center_z = SampleViewZ(uv, base_mip);
  float left_z = SampleViewZ(uv - vec2(pixel_size.x, 0.0), base_mip);
  float right_z = SampleViewZ(uv + vec2(pixel_size.x, 0.0), base_mip);
  float top_z = SampleViewZ(uv - vec2(0.0, pixel_size.y), base_mip);
  float bottom_z = SampleViewZ(uv + vec2(0.0, pixel_size.y), base_mip);

  vec4 edges_lrtb = CalculateEdges(center_z, left_z, right_z, top_z, bottom_z);
  imageStore(OutEdges, pixel, vec4(PackEdges(edges_lrtb)));

  const bool history_on = rtao.history.z == 1u;
  // Sky and anything beyond the far range: unoccluded (the history pass sees the sky in the depth itself).
  if (!(center_z > 0.0) || center_z >= pc.projection.w) {
    if (history_on) {
      imageStore(RawAO, pixel, vec4(-1.0));
    } else {
      imageStore(OutAO, pixel, vec4(1.0));
    }
    return;
  }
  // No valid view change this frame (the scene's slot was taken again, the RT world restarted, no camera):
  // no occlusion, or with the history on, no value this frame (the history pass keeps showing the history).
  if (rtao.info.x != 1u) {
    if (history_on) {
      imageStore(RawAO, pixel, vec4(-1.0));
    } else {
      imageStore(OutAO, pixel, vec4(1.0));
    }
    return;
  }

  vec3 surface_position = ViewspacePosition(uv, center_z);
  vec3 normal = CalculateNormal(
      edges_lrtb, surface_position,
      ViewspacePosition(uv - vec2(pixel_size.x, 0.0), left_z),
      ViewspacePosition(uv + vec2(pixel_size.x, 0.0), right_z),
      ViewspacePosition(uv - vec2(0.0, pixel_size.y), top_z),
      ViewspacePosition(uv + vec2(0.0, pixel_size.y), bottom_z));
  vec3 view_vec = normalize(-surface_position);
  if (dot(normal, view_vec) < 0.0) normal = -normal;
  if (any(isnan(normal))) normal = view_vec;

  // Into the scene's space (the game's view space: x right, y and z flipped; a rotation, so cross
  // products and the hemisphere keep their sense).
  const vec3 flip = vec3(1.0, -1.0, -1.0);
  vec3 p = surface_position * flip;
  vec3 n = normalize(normal * flip);
  float distance_to_camera = length(p);
  // Then into the traced scene's view (last frame's): a rigid move, so lengths are kept.
  mat3 turn = transpose(mat3(rtao.row0.xyz, rtao.row1.xyz, rtao.row2.xyz));
  vec3 move = vec3(rtao.row0.w, rtao.row1.w, rtao.row2.w);
  p = turn * p + move;
  n = normalize(turn * n);
  vec3 origin = p + n * (0.003 + 0.002 * distance_to_camera);

  float radius = max(pc.gtao.x, 0.05);
  float near_t = clamp(pc.quality.y, 0.0, radius * 0.5);
  // Dec 7 2026 (mark 15, Markus lying in the snow showed no contact AO): with back faces culled (options.x = 1) a
  // frame-old copy of the start surface faces away from the ray and is skipped in hardware, so moving objects need
  // only a small gap (at most 3 cm); the 10 cm default hid the band where a body meets the ground.
  float moving_near_t = clamp(rtao.options.x == 1u ? min(pc.split.z, 0.03) : pc.split.z, near_t, radius * 0.9);
  // Dec 12 2026 (root cause D, test builds' "aoscene=1"): info.w = 1: the traced scene is this frame's, so moving objects
  // are current and take the static near distance.
  if (rtao.info.w == 1u) moving_near_t = near_t;
  int rays = clamp(int(pc.quality.x + 0.5), 1, 16);
  uint test_mask = uint(pc.split.w + 0.5);
  // 3 (Dec 5 2026, test word "aomask=3"; the author's bedroom outlines): only objects that are not alpha-tested (instance mask
  // 0x10 static / 0x20 moving, as the RT sun shadows use). The game cuts alpha-tested ones (fringes, plants, decals) with
  // a texture; our rays see their whole quads as solid.
  uint ray_mask = test_mask == 1u ? 0x01u : (test_mask == 2u ? 0x02u : (test_mask == 3u ? 0x30u : 0xFFu));
  uint static_mask = test_mask == 3u ? 0x10u : 0x01u;
  // options.y = 1 (Dec 5 2026, the default; xegtao_state.hpp g_rtao_ghosts): leave out remembered objects. Static
  // objects placed this frame carry 0x40 as well; remembered ones only 0x01.
  if (rtao.options.y == 1u) {
    // (0x80 too since Dec 7 2026: remembered solid copies, for the RT sun shadows.)
    ray_mask = (ray_mask & ~0x81u) | ((ray_mask & 0x01u) != 0u ? 0x40u : 0u);
    if (static_mask == 0x01u) static_mask = 0x40u;
  }
  ray_mask &= ~0x04u;  // Dec 8 2026: objects from the sun shadow map are for the reflection rays only
  ray_mask &= ~0x08u;  // Dec 8 2026: glass-only instances (RT glass, rt_poc.cpp kMaskGlass) are for the glass pass only
  vec3 t;
  vec3 b;
  Basis(n, t, b);
  vec2 noise = SpatioTemporalNoise(uvec2(pixel), uint(pc.quality.w));

  float visibility = 0.0;
  for (int i = 0; i < rays; ++i) {
    // R2 steps between the rays of a pixel; the Hilbert/R2 noise moves the set per pixel and frame.
    vec2 u = fract(noise + float(i) * vec2(0.75487766624669276005, 0.5698402909980532659114));
    vec3 direction = CosineDirection(u, n, t, b);
    // One ray into everything. Moving objects (mask 0x02: characters, cloth) are a frame behind: a hit on one
    // closer than the moving near gap is not trusted (it may be the object the ray starts on, a frame earlier),
    // and the ray is traced again into the static scenery only (mask 0x01, remembered objects included).
    // options.z = 1 (Dec 5 2026, the default; test word "aoscreen"): a static hit that would sit clearly in front of
    // what the camera sees at that spot is geometry the game never shows (the author's bedroom back wall: meshes 1347/1348
    // a few cm in front of the visible wall). The ray goes on past it, up to two times.
    float hit_t = radius;
    float start_t = near_t;
    // Dec 7 2026 late (the author's shots 23:38: thin dark lines along the ground's triangle edges, inside shadows too): the
    // RT ground's facets can stand a little off the drawn, smooth-shaded ground (another level of detail), so a ray
    // leaving at a grazing angle met the next facet's front face right away. A static hit closer than that gap /
    // sin(angle) (at most 10 cm) is passed through, as a hidden hit is below.
    const float facet_near = min((0.005 + 0.002 * distance_to_camera) / max(dot(direction, n), 0.1), 0.1);
    for (int pass = 0; pass < 3; ++pass) {
      rayQueryEXT query;
      rayQueryInitializeEXT(query, RtScene, AoRayFlags(), ray_mask, origin, start_t, direction, radius);
      AO_PROCEED(query)
      if (rayQueryGetIntersectionTypeEXT(query, true) != gl_RayQueryCommittedIntersectionTriangleEXT) break;
      float t_hit = rayQueryGetIntersectionTEXT(query, true);
      uint instance = uint(rayQueryGetIntersectionInstanceIdEXT(query, true));
      bool moving = InstanceMoving(instance);
      if (moving && t_hit < moving_near_t) {
        if ((ray_mask & static_mask) == 0u) break;
        rayQueryEXT static_query;
        rayQueryInitializeEXT(static_query, RtScene, AoRayFlags(), static_mask, origin, start_t, direction, radius);
        AO_PROCEED(static_query)
        if (rayQueryGetIntersectionTypeEXT(static_query, true) != gl_RayQueryCommittedIntersectionTriangleEXT) break;
        t_hit = rayQueryGetIntersectionTEXT(static_query, true);
        moving = false;
      }
      if (!moving && t_hit < facet_near && start_t < facet_near) {
        start_t = facet_near;
        continue;
      }
      if (!moving && rtao.options.z == 1u && HiddenHit(origin + direction * t_hit, base_mip)) {
        start_t = t_hit + 0.01;
        if (start_t >= radius) break;
        continue;
      }
      hit_t = t_hit;
      break;
    }
    // Distance-weighted (nvpro "distance based", Kickstart RT): a hit at the start blocks fully, one at the
    // radius not at all.
    visibility += clamp((hit_t - near_t) / max(radius - near_t, 1e-4), 0.0, 1.0);
  }
  visibility /= float(rays);
  if (rtao.probe.x == 1u && uint(pixel.x) == rtao.probe.y && uint(pixel.y) == rtao.probe.z) {
    // The ray probe: kProbeRays rays over the whole hemisphere (an 8 x 8 stratified cosine set, jittered per
    // frame), each hit recorded. Header: 1 written, the fill, the placed count, the pixel, its view z, the ray
    // start's surface point and normal (traced scene's view space), rays, near, radius, moving near, ray mask.
    const uint base = kProbeBase + (rtao.probe.w % 16u) * kProbeWords;
    rtao_stats[base + 1u] = rt_frame.fill;
    rtao_stats[base + 2u] = rt_jobs.job_count;
    rtao_stats[base + 3u] = uint(pixel.x) | (uint(pixel.y) << 16u);
    rtao_stats[base + 4u] = floatBitsToUint(center_z);
    rtao_stats[base + 5u] = floatBitsToUint(p.x);
    rtao_stats[base + 6u] = floatBitsToUint(p.y);
    rtao_stats[base + 7u] = floatBitsToUint(p.z);
    rtao_stats[base + 8u] = floatBitsToUint(n.x);
    rtao_stats[base + 9u] = floatBitsToUint(n.y);
    rtao_stats[base + 10u] = floatBitsToUint(n.z);
    rtao_stats[base + 11u] = kProbeRays;
    rtao_stats[base + 12u] = floatBitsToUint(near_t);
    rtao_stats[base + 13u] = floatBitsToUint(radius);
    rtao_stats[base + 14u] = floatBitsToUint(moving_near_t);
    rtao_stats[base + 15u] = ray_mask;
    for (uint i = 0u; i < kProbeRays; ++i) {
      vec2 u = (vec2(float(i % 8u), float(i / 8u)) + noise) / 8.0;
      ProbeRay(base + kProbeHeaderWords + i * kProbeRayWords, origin, CosineDirection(u, n, t, b), near_t,
               moving_near_t, radius, ray_mask);
    }
    memoryBarrierBuffer();
    rtao_stats[base] = 1u;
  }
  if (history_on) {
    // The history pass blends this into the pixel's history, then applies the power (Dec 2).
    imageStore(RawAO, pixel, vec4(isnan(visibility) ? -1.0 : clamp(visibility, 0.0, 1.0)));
    return;
  }
  visibility = pow(clamp(visibility, 0.0, 1.0), max(pc.gtao.z, 0.0));
  visibility = max(visibility, 0.03);  // disallow total occlusion (as XeGTAO)
  if (isnan(visibility)) visibility = 1.0;
  imageStore(OutAO, pixel, vec4(visibility));
}
