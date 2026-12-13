/*
 * SPDX-License-Identifier: MIT
 *
 * Contact shadows (Bend Studio's screen-space shadows) for the sun: state
 * shared between the settings overlay (addon.cpp), the Vulkan layer's S_PASS
 * capture (vulkan_layer.cpp, publishes the sun direction) and the adapter
 * that records the passes before FSR/DLSS (adapter_runtime.cpp).
 */

#pragma once

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>

#include "game_frame.hpp"  // band-aid items 15, 18, 20 (Dec 12 2026): the game's frame number

namespace renodx::games::detroitbecomehuman::dlss::contact {

// Uniform buffer shared by detroit_contact_shadows and detroit_contact_apply
// (std140, 880 bytes; both shaders declare the whole block).
struct Constants {
  float light_coordinate[4];       // Bend LightCoordinate: pixel x, y, depth, sign of w
  float depth_values[4];           // far depth, near depth, surface thickness, bilinear threshold
  float shadow_values[4];          // contrast, ignore edges, bilinear offset mode, precision offset
  std::int32_t info[4];            // dispatch count, shadow debug (0, 1 edge, 3 wave), width, height
  std::int32_t dispatches[8][4];   // wave offset x, y (pixels), group count y, first flat group
  // strength, apply view (0 normal, 1 mask, 2 darkening, 3 sun visibility), split x,
  // raw mask (1 = show Bend's debug output unsoftened)
  float apply[4];
  float sun[4];                    // direction to the sun: x right, y up, z into the screen
  float camera[4];                 // tan_half_fov_x, tan_half_fov_y, near, depth_c
  // The game's sun shadow maps (see Sun): cascades bound (0/1), static map
  // bound (0/1), distance where the static map starts to fade in, sun-to-sky ratio.
  float shadow_info[4];
  float normal_info[4];             // game normals bound (0/1), unused x3
  float cascade_splits[8];          // _vfCascadeParams[0..7].x (view distance)
  float cascade_matrices[8][16];    // game view space -> cascade shadow map, column-major
  float static_matrix[16];          // game view space -> static shadow map, column-major
  // The game's lighting split (Dec 2 2026 evening; Material Colors): x = bound at binding 13 (0/1). With it the
  // apply pass takes the sun's share of each pixel from the game's own direct / indirect light instead of the
  // shadow-map lookup and the fixed sun-to-sky ratio. Item 5 (same evening): z = 1 when the sun's light-array entry
  // (binding 15) and the game's material info (binding 14) are bound. y (Dec 3 2026, Shadows Before Glass): 1 when this
  // frame's copy of the lit image from before the game's transparency pass is bound (binding 22). w unused.
  float lighting_info[4];
  // Dec 3 2026 (Lamp Shadows, Micro-Shadows, Coloured AO Bounce; all Off by default): x = Bend's sun mask was traced
  // this frame (0: the sun is gone or contact shadows are off; the mask stays "lit"), y = Micro-Shadows, z = Coloured
  // AO Bounce, w = Lamp Shadows (each 0/1, already checked against its inputs).
  float extras[4];
  // The game's light list (bindings 16-19): x = bound (0/1), y = a lamp ray's length in pixels (the Length setting),
  // z = frame counter (ray jitter), w = lamps traced per pixel.
  float lights_info[4];
  float cluster_matrix[16];          // S_PASS _ClusterInfo._mClusterProjMatrix (game view space -> cluster clip)
  std::uint32_t cluster_dims[4];     // _uiFinestMipWidth, _uiFinestMipHeight, _uiFinestMipDepth, _uiFinestMipWidthHeight
  float cluster_params[4];           // _fInvNearP, _fRcpLogZSliceGeomFactor, unused x2
};
// 1024 bytes: the RT frame block follows at kContactRtFrameOffset (adapter_runtime.cpp).
static_assert(sizeof(Constants) == 1024u);

// Shadow length presets (Bend's SAMPLE_COUNT, pixels along the ray).
inline constexpr int kLengthCount = 3;
inline constexpr std::int32_t kSampleCounts[kLengthCount] = {30, 60, 120};

// Bend's recommended starting values.
inline constexpr float kSurfaceThickness = 0.005f;
inline constexpr float kBilinearThreshold = 0.02f;
inline constexpr float kShadowContrast = 4.f;

// How much brighter the sun makes a surface facing it than the sky and bounce
// light alone. Only the sun's share of a pixel is taken away in contact
// shadow: share = K * N.L / (1 + K * N.L), so the result never goes black and
// fades out on surfaces turned away from the sun. Detroit's own sun shadows
// are very dark outdoors (about 5% of the lit ground on wet pavement).
inline constexpr float kSunToSkyRatio = 6.f;

// ---- Settings (written by the overlay) -------------------------------------
inline std::atomic<bool> g_enabled{false};
inline std::atomic<float> g_strength{1.f};  // 0..1
inline std::atomic<int> g_length{1};         // 0 Short, 1 Medium, 2 Long
// 0 Off, 1 Shadow Mask, 2 Darkening, 3 Edge Mask, 4 Wave Index, 5 Sun Visibility
inline std::atomic<int> g_debug_view{0};
// Flicker Filter (Dec 2 2026 merge; the RT build's shadow flicker filter, detroit_contact_history): keeps the shadow
// mask's history over frames (reprojected, depth-tested, variance-clamped: Microsoft's RTAO temporal supersampling).
// Off by default (a new feature). kFilterFadeLimit: how much a darkening may change per frame, both ways (the apply
// shader's u.sun.w). Dec 12 2026 (band-aid item 19, notes\Workflow\Band-aids.md): 1 = no limit. The 0.25 limits were
// added Dec 2 against one-frame sun outliers from another camera's capture (growth), then against the white flicker
// that limit itself caused (fade); the outliers' cause was fixed the same day, and the saved logs since count 12 in
// 2,308 five-second windows. RT builds' ini RtPocShadowFade=0.25 gives the old limit for an A/B.
inline std::atomic<bool> g_filter{false};
inline constexpr float kFilterFadeLimit = 1.f;
// 6 Lamp Shadows, 7 AO Bounce / Micro-Shadows (Dec 3 2026), 8 Glass Layer (Shadows Before Glass, Dec 3 2026).
inline constexpr int kDebugViewCount = 9;
// RT AO's "Black and White AO" debug view (Dec 5 2026, test builds; the author: "a greyscale ... that shows AO/occlusion"):
// the apply pass shows the AO factor the game applied to each pixel's indirect light (Material Colors' info .b: our
// RT AO as the game used it), white = open, black = fully occluded. Set by addon.cpp only while RT AO runs.
inline std::atomic<bool> g_rt_ao_bw_view{false};
// Its 5-second check (Dec 5 2026, test builds; the author: the whole view flickers back to normal colours while walking):
// 0 contact pass calls, 1-7 exits by Status (index 1 + status), 8 apply passes, 9 of them without the material info
// (white), 10 the longest gap between calls (ms), 11 gaps over 50 ms.
inline std::atomic<std::uint32_t> g_bw_check[12] = {};
inline std::atomic<std::uint64_t> g_bw_last_call_ms{0u};
inline std::atomic<std::uint64_t> g_bw_window_ms{0u};
// Shadows Before Glass (Dec 3 2026; glass_copy.hpp): the contact pass darkens only what the solid surfaces put in each
// pixel, using a copy of the lit image taken right before the game's transparency pass. The copy's hooks are chosen at
// start ([renodx-preset1] ContactShadowsBeforeGlass); this live switch (the menu) only stops the copy and its use. Off by
// default.
inline std::atomic<bool> g_before_glass{false};

// ---- Dec 3 2026: more of the game's lighting (the author: "1 2 and 3"; all Off by default, all need Material Colors) ----
// Lamp Shadows (Contact Shadows menu): contact shadows for the game's own lamps (point, spot and projector lights) and
// unshadowed directional lights, from its clustered light list (S_PASS _ClusterInfo, g_rbClusterCells / Indices,
// g_cbLightArray0 / 1): each pixel's lights are looked up the way its materials do, the game's direct light is shared
// among them by their own colour, intensity, falloff and N.L, and a short screen-space ray toward each of the
// brightest few lamps takes away that lamp's share where it is blocked. Since the Dec 3 2026 morning test (the author: face
// flicker in the elevator and menu; a smeared plant shadow while turning the camera): no rays on skin, and none toward
// lamps the game shadows itself (_uiScatteringAndShadowAttenuation != ~0).
inline std::atomic<bool> g_lamps{false};
// Micro-Shadows (Brinck & Maximov 2016, "The Technical Art of Uncharted 4"): direct light in occluded creases fades
// with the angle to the light, saturate(N.L + 2 AO^2 - 1), in place of the game's flat 33 % AO on direct light. NOT IN
// THE MENU since its Dec 3 2026 test (never set): the AO it has is the game's screen-space AO, which does not say from
// which side a crease is closed, so it took the light pools off the floor in front of wall-mounted floor lights (The
// Hostage hallway). Uncharted used material AO; the game's own equivalent, baked directional self-occlusion
// (interp_vfSelfOcclusion0/1, 183 of 1,548 G-buffer shaders), already shadows each light on those materials.
inline std::atomic<bool> g_micro_shadows{false};
// Coloured AO Bounce (Ambient Occlusion menu; Jimenez et al. 2016, "Practical Real-Time Strategies for Accurate
// Indirect Occlusion", the GTAO multi-bounce fit): light-coloured surfaces lose less ambient light in creases, and
// what comes back takes their colour; the game's own indirect light x (multi-bounce(AO, albedo) / AO - 1) is added.
inline std::atomic<bool> g_ao_bounce{false};
inline constexpr int kLampsTraced = 2;       // lamps traced per pixel (the brightest; Dec 3 test: 3 x 16 steps too slow)
inline constexpr int kLampRaySteps = 8;
// The longest lamp ray in pixels (Dec 3 2026 morning; the shader's kLampRayPixels): Long (120) reached planters standing
// in front of walls. Their noise is also fixed per pixel since then (it used to turn every frame).
inline constexpr float kLampRayPixels = 48.f;
[[nodiscard]] inline bool LightListWanted() {
  return (g_enabled.load(std::memory_order_relaxed) && g_lamps.load(std::memory_order_relaxed))
         || g_micro_shadows.load(std::memory_order_relaxed);
}
[[nodiscard]] inline bool ExtrasWanted() {
  return LightListWanted() || g_ao_bounce.load(std::memory_order_relaxed);
}

// ---- Sun (written by the layer's main-camera S_PASS capture) ---------------
// Direction to the sun in the game's view space (x right, y up, the camera
// looks down -z), from the depth row of the sun's first shadow cascade (light
// 0 casts the cascaded shadows). Confirmed in game: points at the sun.
struct Sun {
  float direction[3] = {0.f, 0.f, 0.f};
  bool active = false;  // the game uses cascaded (sun) shadows in this view
  // The game's sun shadow maps, so contact shadows only darken where the sun
  // reaches. From the same S_PASS capture: _LightSetup._CascadedShadow (eye 0)
  // and the lit materials' bindless g_rb2DShadowPassTextures (set 1, binding
  // 19): element 0 = the cascades, element 1 = the static (far) shadow map.
  // The game's lookup (fog shader 0x3D110500): cascade = how many of
  // _vfCascadeParams[1..6].x the view distance exceeds; shadow-map position =
  // _mCascadeMatrix[0][cascade] * (view position, 1), depth compared at z / w;
  // the static map fades in over 5 units from _vfCascadeShadowAttenuation.y.
  bool shadow_constants = false;     // the matrices and splits below were read
  float cascade_matrices[8][16] = {};
  float static_matrix[16] = {};
  float cascade_splits[8] = {};
  float static_fade_start = 0.f;
  bool static_enabled = false;       // _vfStaticShadowBlurRadius.x != -1
  std::uint64_t shadow_views[2] = {0u, 0u};    // VkImageView (0 = not found)
  std::uint32_t shadow_layouts[2] = {0u, 0u};  // VkImageLayout from the game's descriptor
  // g_shadow_maps_generation when the two views above were looked up (Dec 3 2026 review, item 7): once the game
  // destroys either view or its image, the contact pass binds neither. Whoever copies the views copies this with them.
  std::uint32_t shadow_generation = 0u;
  // The game frame this capture was made in (Dec 12 2026, band-aid items 15, 18, 20; game_frame.hpp): its shadow-map
  // views and light buffers were bound by the game in that frame, so by the game's destroy rule (released in frame N,
  // destroyed at the start of N + 4, after the GPU finished N + 1; notes\Reference\Exe\Exe map.md) DGI work recorded in
  // that frame or the next may use them. False on exes game_frame does not support (the old time rules then).
  bool frame_known = false;
  std::uint32_t capture_frame = 0u;
  // The capture's own camera, _mView (world -> its view space, column-major; research builds, Dec 2 2026 code review):
  // the direction and matrices above are in that camera's view space, which is not always the frame's main camera
  // (the game draws other views of the same size). FrameCameraSun moves them into the frame's camera.
  bool capture_view_known = false;
  float capture_view[16] = {};
  float capture_projection[2] = {0.f, 0.f};  // its _mNoJitterProjection p00, p11 (0 = unknown)
  // The scene zones the sun lights (Dec 2 2026 evening, item 5): light 0 of the same set's g_cbLightArray0 (the sun
  // while _uiCascadedUsed != 0), whose _uiSceneZoneBits say which zones it lights (bit z = zone z). The array is
  // device-local, so this is its buffer and offset (light 0's 112 bytes), bound to the contact pass (binding 15) and
  // read there. With the game's material info (Material Colors) the pass leaves pixels of other zones alone.
  bool light0_known = false;
  std::uint64_t light0_buffer = 0u;  // VkBuffer
  std::uint64_t light0_offset = 0u;
  // The game's light list (Dec 3 2026: Lamp Shadows, Micro-Shadows), from the same S_PASS descriptor set and capture,
  // whether or not the sun is active: g_cbLightArray0 / 1 (set 2 bindings 55 / 56; device-local, bound as uniform
  // buffers and read on the GPU), g_rbClusterCells / g_rbClusterIndices (bindings 27 / 28, storage buffers), and the
  // S_PASS cluster constants. In the capture's own view space: the contact pass uses it only from this frame's own
  // snapshot (FrameCamera).
  bool lights_known = false;
  std::uint64_t light_buffers[2] = {0u, 0u};  // VkBuffer
  std::uint64_t light_offsets[2] = {0u, 0u};
  std::uint64_t cluster_buffers[2] = {0u, 0u};  // cells, indices (VkBuffer)
  std::uint64_t cluster_offsets[2] = {0u, 0u};
  std::uint64_t cluster_ranges[2] = {0u, 0u};   // VK_WHOLE_SIZE as the game wrote it
  float cluster_matrix[16] = {};
  std::uint32_t cluster_dims[4] = {};
  float cluster_params[4] = {};
  // g_light_buffers_generation when the buffers above (and light0_buffer) were read (Dec 3 2026 review): a later
  // destroy of any of the game's light or cluster buffers bumps it, and the contact pass then binds none of them.
  std::uint32_t lights_generation = 0u;
};
// Bumped by the layer's vkDestroyBuffer hook when the game destroys a buffer it had bound as a light array or cluster
// buffer (Dec 3 2026 review): a Sun copy from before (snapshots, the published sun, the contact pass's held list) must
// not be bound any more.
inline std::atomic<std::uint32_t> g_light_buffers_generation{0u};
[[nodiscard]] inline bool LightBuffersCurrent(const Sun& sun) {
  return sun.lights_generation == g_light_buffers_generation.load(std::memory_order_acquire);
}
// The same for the game's sun shadow maps (Dec 3 2026 review, item 7: "the game's shadow-map images are reused without
// checking they still exist"). The layer's shadow-map guard (vulkan_layer.cpp, ReShade's destroy_resource_view and
// destroy_resource events) bumps it when the game destroys a view it had bound as its sun cascades or static map, or
// that view's image: a Sun copy from before (the published sun, the contact pass's last capture of the frame's camera)
// must not bind those views any more. The Vulkan spec (descriptor set updates): "Descriptors also become poison if the
// underlying resource or view object is destroyed."
inline std::atomic<std::uint32_t> g_shadow_maps_generation{0u};
// True while the guard runs. It is chosen at start, since ReShade's event lists must not change while the game runs:
// only when a feature that binds the game's shadow maps was on then ([renodx-preset1] ContactShadows or AOColorBounce;
// research builds also RtPoc). Without it the generation never moves and the maps are used as before (no change).
inline std::atomic<bool> g_shadow_guard{false};
// Dec 12 2026 (root cause A, notes\Workflow\Band-aids.md items 14-15): the capture takes the game's shadow maps from the
// last set-1 bind on this command buffer whose set holds them (the layer's NoteGraphicsSetOne). The descriptor census
// (test run Dec 12 evening) showed that the lookups that met an unrecorded set came only from 9 pipeline layouts that
// never met a recorded one, and the known ones only from 7 that never met an unrecorded one: other passes' set 1,
// which never holds the shadow maps. Test builds' "shadowset=0": the last set-1 bind of any draw (the old rule).
inline std::atomic<bool> g_shadow_set_any_bind{false};
// Dec 12 2026 (root cause A, second part): a capture made before its command buffer bound any set holding the maps (run 5:
// all the remaining fallbacks; run 6: 73 % of them see such a bind later on the same command buffer) is finished at that
// bind (the layer's FinishPendingContactSun) instead of taking the last-known maps; one never finished is not
// published (the frame's other captures are). Test builds' "shadowdefer=0": publish at once with the last-known maps.
inline std::atomic<bool> g_shadow_defer{true};
[[nodiscard]] inline bool ShadowMapsCurrent(const Sun& sun) {
  return sun.shadow_generation == g_shadow_maps_generation.load(std::memory_order_acquire);
}
// Dec 10 2026 (GPU crash at 23:29, device lost in the contact apply step while the author switched RT settings; the Eden
// Club crash pattern again): the game switched its sun cascades from view 0x9F59DCE0 to a new one. For a few frames
// the threads' sets disagreed (new, old, new, a placeholder in layout 5, old), the contact pass bound the old view from
// one of them, and the game destroyed that view 44 ms later: after its own last use, but while DGI's pass with it was
// still on the GPU. The guard above only helps passes recorded after the destroy. So the layer notes when the views it
// finds change (vulkan_layer.cpp LookUpShadowTextures), and the contact pass binds no game shadow map until they have
// been the same for kShadowViewsSettleMs (several frames in flight, even at 20 fps). In steady play they never change
// (the shadow map check: "its view changed 0 times"), so this only costs a few frames of held darkening at a switch.
inline std::atomic<std::uint64_t> g_shadow_views_changed_ms{0u};  // 0 = never changed
inline constexpr std::uint64_t kShadowViewsSettleMs = 250u;
[[nodiscard]] inline bool SettledSince(const std::atomic<std::uint64_t>& changed_ms, std::uint64_t now_ms) {
  const auto changed = changed_ms.load(std::memory_order_acquire);
  // (A change stamped by another thread just after now_ms was read counts as not settled.)
  return changed == 0u || (now_ms >= changed && now_ms - changed >= kShadowViewsSettleMs);
}
[[nodiscard]] inline bool ShadowViewsSettled(std::uint64_t now_ms) {
  return SettledSince(g_shadow_views_changed_ms, now_ms);
}
// The same for the game's light list (Dec 10 2026, second crash at 23:54, leaving a level for the main menu: device
// lost in the contact apply step). For ~0.4 s the captures alternated between the old level's light list (cluster
// cells 0xDD6D1170 with its light arrays) and the menu's (0xD1D422F0); a contact pass bound the old one and the game
// destroyed that cluster buffer 15 ms later, with the pass still on the GPU. The layer stamps this when a capture's
// cluster cells buffer differs from the last one found (vulkan_layer.cpp NoteLightListFound), and the contact pass
// binds none of the game's light buffers (light list, the sun's light-array entry) until it has been the same for
// kShadowViewsSettleMs. Only the cells buffer is compared: it changed only at that switch (in the crash report's list it
// stayed the same for 260 ms before), so steady play is unchanged.
inline std::atomic<std::uint64_t> g_light_list_changed_ms{0u};  // 0 = never changed
[[nodiscard]] inline bool LightListSettled(std::uint64_t now_ms) {
  return SettledSince(g_light_list_changed_ms, now_ms);
}
// Frames whose light buffers were held back for that (the 10-second contact check line; reset there).
inline std::atomic<std::uint32_t> g_light_list_unsettled{0u};
// Both are also stamped when the game destroys one of its shadow maps or light buffers (vulkan_layer.cpp
// ForgetShadowMapViewsLocked, ForgetLightBuffer): at a level unload it destroys them one after another, seconds apart,
// with no new ones first, and a capture still naming the next one to go must not be bound meanwhile. A pass recorded
// before the first destroy is not covered: it is only exposed if it bound a resource the game's own frame no longer
// used, which the switch checks above are for.
inline void NoteGameResourcesChanged(std::uint64_t now_ms) {
  g_shadow_views_changed_ms.store(now_ms, std::memory_order_release);
  g_light_list_changed_ms.store(now_ms, std::memory_order_release);
}

// Log hook for the contact pass's 10-second check line (set by the effects add-on; adapter_runtime has no ReShade log).
inline void (*g_log_hook)(const char* text) = nullptr;

// The frame's own camera (research builds, Dec 2 2026 code review): the frame generation camera snapshot that matched
// this frame's jitter (vulkan_layer.cpp FindCameraSnapshot), set by the layer right before the adapter records this
// frame's passes on the same thread and cleared after. Column-major; projection = _mNoJitterProjection[0].
struct FrameCamera {
  bool valid = false;
  float view[16] = {};      // world -> view
  float inv_view[16] = {};  // view -> world
  float projection[16] = {};
  // This frame's own sun constants (the matched snapshot's S_PASS; active = false when it had none). No image views:
  // the contact pass keeps those of the last published capture.
  Sun sun = {};
};
inline thread_local FrameCamera t_frame_camera;

// Column-major 4x4: out = a * b.
inline void MultiplyColumnMajor(const float* a, const float* b, float* out) {
  float result[16];
  for (int column = 0; column < 4; ++column) {
    for (int row = 0; row < 4; ++row) {
      float sum = 0.f;
      for (int k = 0; k < 4; ++k) sum += a[k * 4 + row] * b[column * 4 + k];
      result[column * 4 + row] = sum;
    }
  }
  for (int i = 0; i < 16; ++i) out[i] = result[i];
}

// Moves a captured sun into the frame camera's view space: the direction (through world space, rotation only) and the
// shadow matrices (cascade_frame = cascade_capture * view_capture * inv_view_frame). False (nothing changed) without a
// frame camera or the capture's camera. Same camera: an identity change.
inline bool FrameCameraSun(Sun* sun, const FrameCamera& frame) {
  if (sun == nullptr || !frame.valid || !sun->capture_view_known) return false;
  const float* view_c = sun->capture_view;
  float world[3];
  for (int c = 0; c < 3; ++c) {
    world[c] = view_c[c * 4 + 0] * sun->direction[0] + view_c[c * 4 + 1] * sun->direction[1]
               + view_c[c * 4 + 2] * sun->direction[2];
  }
  float moved[3];
  for (int r = 0; r < 3; ++r) {
    moved[r] = frame.view[0 * 4 + r] * world[0] + frame.view[1 * 4 + r] * world[1] + frame.view[2 * 4 + r] * world[2];
  }
  const float length = std::sqrt(moved[0] * moved[0] + moved[1] * moved[1] + moved[2] * moved[2]);
  if (!std::isfinite(length) || length < 1e-6f) return false;
  float change[16];  // capture view <- frame view
  MultiplyColumnMajor(view_c, frame.inv_view, change);
  for (const float value : change) {
    if (!std::isfinite(value)) return false;
  }
  for (int r = 0; r < 3; ++r) sun->direction[r] = moved[r] / length;
  for (auto& matrix : sun->cascade_matrices) MultiplyColumnMajor(matrix, change, matrix);
  MultiplyColumnMajor(sun->static_matrix, change, sun->static_matrix);
  return true;
}
// Band-aid items 15, 18, 20 (Dec 12 2026): the frame rule. With the game's frame number readable, the game's resources
// in a capture (shadow-map views, light buffers) and the sun itself are used only by passes recorded in the capture's
// frame or the next: exactly what the game's destroy rule makes safe. It replaces the 250 ms "settled" windows after a
// view or light-list switch, the 250 ms keeps of the last light list / sun entry, the 300 ms sun hold, the 500 ms
// capture age and the "newest capture must be the one with the maps" rule. Test builds' "framerule=0": the old rules.
inline std::atomic<bool> g_frame_rule{true};
[[nodiscard]] inline bool FrameNow(std::uint32_t* frame) {
  return g_frame_rule.load(std::memory_order_relaxed) && game_frame::Read(frame);
}
// Seen in `frame_now` or the frame before.
[[nodiscard]] inline bool SeenThisOrLastFrame(bool known, std::uint32_t seen, std::uint32_t frame_now) {
  return known && frame_now >= seen && frame_now - seen <= 1u;
}
inline std::atomic<bool> g_sun_capture_frame_known{false};  // the last capture of any kind has a frame number
inline std::atomic<std::uint32_t> g_sun_capture_frame{0u};
inline std::mutex g_sun_mutex;
inline Sun g_sun = {};  // the last capture with an active sun
inline std::atomic<std::uint64_t> g_sun_tick_ms{0u};         // last capture; 0 = never
inline std::atomic<std::uint64_t> g_sun_active_tick_ms{0u};  // last capture with a sun
// Dec 10 2026 review: capture numbers (not milliseconds) decide whether the newest capture is the one with the sun's
// shadow maps. With ticks, a no-sun capture in the same millisecond as the last sun capture kept the old (possibly
// destroyed) maps: the Eden Club crash pattern.
inline std::atomic<std::uint64_t> g_sun_capture_seq{0u};  // last capture's number
inline std::atomic<std::uint64_t> g_sun_active_seq{0u};   // number of the last capture with a sun
// When the contact pass last recorded (Dec 7 2026): captures newer than this belong to the frame being recorded.
inline std::atomic<std::uint64_t> g_prev_pass_ms{0u};

// A capture older than this is stale (loading screens, menus).
inline constexpr std::uint64_t kSunMaxAgeMs = 500u;
// The sun counts as gone only after this long without it: an occasional
// accepted capture without sun shadows (another camera's pass) must not make
// the contact shadows flicker.
inline constexpr std::uint64_t kSunHoldMs = 300u;
// The longest single frame CopySun treats as a slow frame rather than a stall (Dec 7 2026).
inline constexpr std::uint64_t kSunFrameMaxMs = 3000u;

// Captures of one frame (Dec 7 2026): the game's S_PASS sets of one frame are captured within a few ms.
inline constexpr std::uint64_t kSameFrameMs = 12u;
// Frames' captures that kept the shadow maps of an earlier capture of the same frame, and frames the contact pass
// held last frame's shadows for want of the maps (Dec 7 2026; logged by the contact check line, reset there).
inline std::atomic<std::uint32_t> g_maps_kept{0u};
inline std::atomic<std::uint32_t> g_map_hold_frames{0u};
// Frames whose sun was steadied (a world-space wobble under 3 deg) and the largest wobble, in millidegrees (Dec 7 2026).
inline std::atomic<std::uint32_t> g_sun_steadied{0u};
inline std::atomic<std::uint32_t> g_sun_steadied_max_mdeg{0u};
// The sun's light-array entry (zone check) per frame (Dec 8 2026): this frame's, last one kept (missing this frame,
// under 250 ms old, its buffers not destroyed since), none.
inline std::atomic<std::uint32_t> g_light0_fresh{0u};
inline std::atomic<std::uint32_t> g_light0_kept{0u};
inline std::atomic<std::uint32_t> g_light0_none{0u};

inline void PublishSun(const Sun& captured_in, std::uint64_t now_ms) {
  Sun captured = captured_in;
  captured.frame_known = game_frame::Read(&captured.capture_frame);  // items 15, 18, 20 (the frame rule)
  g_sun_capture_frame.store(captured.capture_frame, std::memory_order_relaxed);
  g_sun_capture_frame_known.store(captured.frame_known, std::memory_order_release);
  if (captured.active) {
    {
      const std::lock_guard lock(g_sun_mutex);
      Sun sun = captured;
      // Dec 7 2026 "same-frame keep" removed Dec 12 2026 (band-aid item 16, notes\Workflow\Band-aids.md): it gave a
      // capture without shadow maps the maps of an earlier capture of the same frame. Over 2,171 saved five-second
      // windows it fired 3 times, while 26,088 frames still went without maps: the cause is elsewhere (root cause A,
      // the descriptor census), and reusing another capture's views is the class of the Eden Club GPU crash.
      g_sun = sun;
    }
    g_sun_active_tick_ms.store(now_ms, std::memory_order_release);
  }
  {
    // Numbered under the sun lock so the two numbers always move together.
    const std::lock_guard lock(g_sun_mutex);
    const std::uint64_t seq = g_sun_capture_seq.load(std::memory_order_relaxed) + 1u;
    if (captured.active) g_sun_active_seq.store(seq, std::memory_order_release);
    g_sun_capture_seq.store(seq, std::memory_order_release);
  }
  g_sun_tick_ms.store(now_ms, std::memory_order_release);
}

// False while there is no recent capture at all; otherwise *out is the last
// active sun, or inactive once it has been gone for kSunHoldMs.
// Slow frames (Dec 7 2026, bug watch: one frame of 0.3-1.5 s switched the sun passes and Lamp Shadows off for a frame,
// "waiting for the camera" / "active without a sun", seen as blinks): a capture made since the caller's previous pass
// (fresh_since_ms, 0 = unknown) is this frame's, however long ago it was; and the hold is measured between captures
// (the newest one against the last one with a sun), not against the clock.
[[nodiscard]] inline bool CopySun(Sun* out, std::uint64_t now_ms, std::uint64_t fresh_since_ms = 0u) {
  const auto tick = g_sun_tick_ms.load(std::memory_order_acquire);
  if (tick == 0u) return false;
  // The frame rule (items 15, 18, 20, Dec 12 2026): a capture of this frame or the last, else none ("waiting for the
  // camera"); the last sun if it was captured then, else no sun. Its views and light buffers come with it: the game
  // bound them in that frame, so they live through this frame's DGI work (the destroy rule).
  if (std::uint32_t frame_now = 0u; FrameNow(&frame_now)) {
    if (!SeenThisOrLastFrame(g_sun_capture_frame_known.load(std::memory_order_acquire),
                             g_sun_capture_frame.load(std::memory_order_relaxed), frame_now)) {
      return false;
    }
    Sun held = {};
    {
      const std::lock_guard lock(g_sun_mutex);
      held = g_sun;
    }
    if (!held.active || !SeenThisOrLastFrame(held.frame_known, held.capture_frame, frame_now)) {
      *out = {};
      return true;
    }
    *out = held;
    return true;
  }
  // Never older than kSunFrameMaxMs (the pass was off for a while: its previous run is no guide then).
  const bool this_frame = fresh_since_ms != 0u && tick >= fresh_since_ms && now_ms - tick <= kSunFrameMaxMs;
  if (!this_frame && now_ms > tick && now_ms - tick > kSunMaxAgeMs) return false;
  const auto active_tick = g_sun_active_tick_ms.load(std::memory_order_acquire);
  if (active_tick == 0u || (tick > active_tick && tick - active_tick > kSunHoldMs)) {
    *out = {};
    return true;
  }
  bool newest_has_sun = false;
  {
    const std::lock_guard lock(g_sun_mutex);
    *out = g_sun;
    newest_has_sun = g_sun_active_seq.load(std::memory_order_acquire) == g_sun_capture_seq.load(std::memory_order_acquire);
  }
  // The Eden Club crash (Dec 5 2026, found with the test build's GPU crash reporter in three runs): at a scene change
  // the game's newest capture has no sun, and the held sun above still named the old shadow map. The game destroyed
  // that map ~15 ms after the contact pass was recorded with it (the game's own frame no longer used it, so nothing
  // told the game to wait), and the GPU then read freed memory in the contact apply step. So the game's own resources
  // in a held sun (its shadow-map views and its light-array buffer) are only used while the newest capture is the
  // one that had them; the sun's direction and matrices are still held, so the extras do not flicker.
  if (!newest_has_sun) {
    for (int i = 0; i < 2; ++i) {
      out->shadow_views[i] = 0u;
      out->shadow_layouts[i] = 0u;
    }
    out->light0_known = false;
    out->light0_buffer = 0u;
  }
  return true;
}

// ---- Status for the overlay ------------------------------------------------
enum class Status : std::uint32_t {
  kOff = 0u,
  kWaitingForCamera = 1u,
  kNoSun = 2u,
  kActive = 3u,
  kUnavailable = 4u,  // pipeline or resource creation failed
  kWaitingForUpscaler = 5u,
  kActiveNoSun = 6u,  // Dec 3 2026: no sun in this view; Lamp Shadows / Coloured Bounce still run
};
inline std::atomic<std::uint32_t> g_status{0u};
// Smoothed GPU time of the contact-shadow passes in milliseconds (0 = not measured).
inline std::atomic<float> g_gpu_time_ms{0.f};
// Whether the last active frame could use the game's sun shadow map.
inline std::atomic<bool> g_shadow_map_used{false};

[[nodiscard]] inline const char* StatusText(Status status) noexcept {
  switch (status) {
    case Status::kWaitingForCamera: return "Waiting for the game camera (load into gameplay)";
    case Status::kNoSun: return "No sun in this scene (indoors or at night): nothing to do";
    case Status::kActive: return "Active";
    case Status::kUnavailable: return "Unavailable: GPU resources could not be created (see ReShade.log)";
    case Status::kWaitingForUpscaler: return "Needs Temporal Anti-Aliasing set to DLSS/FSR";
    case Status::kActiveNoSun: return "Active (no sun here: lamp shadows only)";
    default: return "Off";
  }
}

}  // namespace renodx::games::detroitbecomehuman::dlss::contact
