/*
 * SPDX-License-Identifier: MIT
 *
 * Ray-tracing proof of concept (research only; see rt_poc.hpp). Built only with
 * DETROIT_RT_POC; does nothing unless [renodx-preset1] RtPoc is 1, 2 or 3.
 *
 * What Detroit does (shader dumps and the Nov 30 probe):
 *  - World vertex shaders read positions from bindless storage buffers (set 1, binding 39,
 *    slot _uiPositionsBufferIndex, element gl_VertexIndex + _uiPositionOffset), per-draw
 *    data from a dynamic uniform buffer (set 0, binding 52: _aMain[32] of S_INDICES, 48
 *    bytes each, indexed by gl_InstanceIndex + gl_DrawIDARB) and, for most of them, the
 *    object's matrices from set 1, binding 24 (S_MATRICES, 256 bytes; _mModelView at +128).
 *  - Cloth shaders read S_CLOTH_VERTEX (24 or 48 bytes, position first) and use the pass's
 *    view matrix instead of an object matrix.
 *  - All world draws are indexed (16-bit), one instance; about a third are direct draws,
 *    two thirds multi-draw indirect (stride 32).
 *
 * Step 2: on a capture frame, each world draw becomes a record (position buffer and offset,
 * index buffer and range, and the object's _mModelView read on the CPU).
 * Steps 3-4 (RtPoc=3): the game's position and index buffers get device addresses
 * (vkCreateBuffer / vkAllocateMemory flags), so the records can be built straight into
 * bottom-level structures. At the capture frame's TAA prepare, the game's depth is turned
 * into view distance; at that frame's present, the structures are built, one ray per pixel
 * is traced and compared with the depth, and the results and GPU times are logged when the
 * work has finished. Everything built is destroyed afterwards.
 * Test 7 ("fix the misses"):
 *  - See-through pipelines (blending on, or depth writes off without an EQUAL depth test:
 *    glass, screens, light panels) are marked from ReShade's init_pipeline state.
 *  - Characters (position buffers written by the skinning compute shaders, set 0 binding 45
 *    "OutputPosition") are copied at the TAA prepare, inside the game's command buffer, with
 *    their matrices, so they can be built as the frame drew them; the live buffers are
 *    built too. The per-draw entries are read again at present, to see if they changed.
 *  - Four variants of the coverage test (instance masks): new, as test 6, no see-through
 *    only, copied characters only.
 *  - Frames with fewer than 150 instances (loading) are skipped and retried.
 * Test 8: the copy made no difference (A = C, B = D), so it is gone. Instead:
 *  - Cloth (S_CLOTH_VERTEX) is stored in world space and drawn with the pass's _mView
 *    (S_PASS at set 2 binding 53, dynamic; eye 0's _mView at +128). Tests 5-7 used identity,
 *    so characters' clothes were missing. The view is read when the draw is recorded.
 *  - Only "no depth write without EQUAL" is left out; blended draws that write depth stay
 *    (test 7: leaving them out lost wall screens that are in the game's depth).
 *  - The position slots are resolved again at present (are they repointed after the draw?).
 *  - Also measured: the bottom-level size after compaction, a refit (update) of the moving
 *    meshes (characters, cloth) as a real feature would do each frame, and one ray per pixel
 *    without the coverage counting.
 * RtPoc=4 (ray-traced reflections): the scene is kept and updated every frame (draws per command
 * buffer, instances filled when the game submits its SSR pass, new meshes built in DGI's own
 * command buffer just before), and DGI's SSSR trace runs a ray-traced variant
 * (detroit_sssr_trace_rt) against it; see "Ray-traced reflections" below.
 * Log lines start with "Detroit RT PoC:".
 */

#ifdef DETROIT_RT_POC

#include "rt_poc.hpp"
#ifdef DETROIT_UPSCALER_FSR
#include "fg_streamline.hpp"  // VramReserveBytes (Dec 12 2026, band-aid item 9)
#endif
#include "albedo_probe.hpp"
#include "glass_spirv.hpp"  // in-shader glass (Dec 12 2026)
#include "albedo_spirv.hpp"  // native RT step 2: the albedo of each material shader
#include "test_tools.hpp"  // kTestLogs (Dec 3 2026)
#ifdef DETROIT_TEST_TOOLS  // Dec 11 2026 (rebuild Phase 6): test builds only
#include "test_only/cull_probe.hpp"  // culling probe (Dec 9 2026, test builds: camscan / watch)
#endif
#include "cull_widen.hpp"  // Wider Culling (Dec 9 2026, the RT window)
#include "pipeline_disk_cache.hpp"  // saved cache for our own pipelines (Dec 7 2026)
#include "gpu_crash.hpp"  // GPU crash reporter marks (Dec 5 2026, test build only)
#include "game_frame.hpp"  // the game's own frame number (Dec 12 2026, notes\Reference\Exe map.md)

#include <Windows.h>

#include <include/reshade.hpp>

#include <immintrin.h>  // streaming loads from mapped memory (Dec 8 2026)
#include <intrin.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <format>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "embed/detroit_rt_glass_composite.h"  // RT glass (Dec 8 2026)
#include "embed/detroit_rt_poc_coverage.h"
#include "embed/detroit_rt_poc_depth.h"
#include "embed/detroit_rt_poc_instances.h"
#include "embed/detroit_rt_scene_bounds.h"
#include "embed/detroit_rt_scene_ghost_append.h"
#include "embed/detroit_rt_scene_ghost_budget.h"
#include "embed/detroit_rt_scene_ghost_clear.h"
#include "embed/detroit_rt_scene_indices.h"
#include "embed/detroit_rt_scene_instances.h"
#include "embed/detroit_rt_scene_motion.h"
#include "embedded_bootstrap.hpp"
#include "glass_copy.hpp"  // RT glass (Dec 8 2026): the game's glass layer for the composite
#include "ssgi_state.hpp"
#include "sssr_state.hpp"
#include "xegtao_state.hpp"  // RTAO: the AO status for the 5-s line
#include "../../../utils/command_action.hpp"
#include "../../../utils/hash.hpp"
#include "../game_shaders.hpp"  // the game's shader hashes (Dec 10 2026)

namespace renodx::games::detroitbecomehuman::dlss::rt_poc {

namespace {

namespace embedded = renodx::games::detroitbecomehuman::dlss::embedded;
namespace ssgi_state = renodx::games::detroitbecomehuman::dlss::ssgi;
namespace sssr = renodx::games::detroitbecomehuman::dlss::sssr;
}  // namespace
}  // namespace renodx::games::detroitbecomehuman::dlss::rt_poc

namespace renodx::games::detroitbecomehuman::dlss::embedded {
// vulkan_layer.cpp (research builds): the CPU address of a persistently mapped buffer's start
// and how many bytes from there are mapped.
[[nodiscard]] bool RtPocMappedBufferPointer(std::uint64_t device, std::uint64_t buffer, const std::uint8_t** pointer,
                                            std::uint64_t* size);
// The same, also for memory mapped whole (*size is then UINT64_MAX: bound it by the buffer's size).
[[nodiscard]] bool RtPocMappedBufferBase(std::uint64_t device, std::uint64_t buffer, const std::uint8_t** pointer,
                                         std::uint64_t* size);
}  // namespace renodx::games::detroitbecomehuman::dlss::embedded

namespace renodx::games::detroitbecomehuman::dlss::rt_poc {
// In-shader glass (Dec 12 2026, rt_poc_parts/glass_in_shader.inl): the bind hook's twin swap and the test log line.
bool GlassTwinBind(VkCommandBuffer command_buffer, VkPipeline pipeline);
bool GlassHasTwin(std::uint64_t pipeline);
void GlassTwinBeforeDraw(std::uint64_t command_buffer);
void GlassNoteLayout(VkPipelineLayout layout, const VkPipelineLayoutCreateInfo* info);
bool GlassCheckOn();
std::string GlassInShaderStatus();
std::string GlassInShaderExtentText();
namespace {
namespace embedded = renodx::games::detroitbecomehuman::dlss::embedded;
namespace ssgi_state = renodx::games::detroitbecomehuman::dlss::ssgi;
namespace sssr = renodx::games::detroitbecomehuman::dlss::sssr;

// [renodx-preset1] reads (Dec 3 2026, the author: testing tools out of the release). The release build reads only the
// player settings (the "DGI Ray Tracing" window and the launcher's Ray Tracing page); every other RtPoc* key (test
// modes, probes, tuning knobs, the test label) keeps its default there. The test build (DETROIT_TEST_TOOLS) reads
// them all, as before.
[[nodiscard]] bool PlayerConfigKey(std::string_view key) {
  static constexpr std::array<std::string_view, 38> kPlayerKeys = {
      "RtPocSunSoft", "RtPocShine",  // Dec 11 2026: the window's "Soft Sun Shadows" and "Material Shine"
      "RayTracing", "RtToggleKey", "RtPocView", "RtPocRays", "RtPocIntensity", "RtPocDenoise", "RtPocGhosts", "RtPocShadowMap", "RtPocMaterialsLive",
      "RtPocGlass",  // Dec 8 2026: RT reflections on glass (the window's "Glass Reflections")
      "RtPocLampViews", "RtPocWiderCulling",  // Dec 9 2026: the window's "Lamp Views" and "Wider Culling"
      "RtPocMemory", "RtPocUnflagged", "RtPocAim", "RtPocSpecOcc", "RtPocSpecOccRadius", "RtPocShadows",
      "RtPocShadowStrength", "RtPocShadowFilter", "RtPocAo", "RtPocAoStrength", "RtPocAoRadius", "RtPocAoHistory",
      "RtPocGi", "RtPocGiIntensity", "RtPocGiRays", "RtPocGiDenoise", "RtPocGiFrames", "RtPocGiSvgf", "RtPocGiFade",
      "RtPocGiBounceLimit", "RtPocGameNormals", "RtPocAlbedo", "RtPocAlbedoUse", "SSGIGameAlbedo",
  };
  return std::find(kPlayerKeys.begin(), kPlayerKeys.end(), key) != kPlayerKeys.end();
}
bool ReadConfig(const char* key, float& value) {
#ifndef DETROIT_TEST_TOOLS
  if (!PlayerConfigKey(key)) return false;
#endif
  return reshade::get_config_value(nullptr, "renodx-preset1", key, value);
}

constexpr std::uint32_t kPerDrawBinding = 52u;   // set 0, dynamic uniform buffer
constexpr std::uint32_t kBindlessSet = 1u;
constexpr std::uint32_t kPositionsBinding = 39u; // set 1, storage buffers (bindless)
// RT glass smooth normals (Dec 9 2026): set 1 b40 g_rbNormals_Buffer[] (storage buffers, bindless): one 32-bit word per
// vertex, 3 x 10-bit signed (two's complement, > 512 negative) / 511, object space (the vertex shaders' decode).
constexpr std::uint32_t kNormalsBinding = 40u;
constexpr std::uint32_t kMatricesBinding = 24u;  // set 1, storage buffer
constexpr std::uint32_t kEntrySize = 48u;
constexpr std::uint32_t kEntryCount = 32u;
constexpr std::uint32_t kMatrixStride = 256u;
constexpr std::uint32_t kModelViewOffset = 128u;
constexpr std::size_t kMaxTrackedSets = 8192u;
constexpr std::uint64_t kFirstCaptureMs = 15000u;    // after the first gameplay frame
constexpr std::uint64_t kCaptureIntervalMs = 20000u;
constexpr int kMaxCaptures = 8;
constexpr std::uint64_t kMaxBlasBytes = 300ull * 1024ull * 1024ull;
constexpr std::size_t kMaxBlasCount = 8000u;
constexpr std::uint64_t kScratchBatchBytes = 64ull * 1024ull * 1024ull;
constexpr std::uint64_t kAsAlignment = 256u;
constexpr std::uint32_t kSkinOutputBinding = 45u;  // set 0 of the skinning compute shaders: OutputPosition
constexpr std::size_t kMinInstances = 150u;        // fewer: a loading or transitional frame (test 6's capture 1)
constexpr std::uint32_t kPassSet = 2u;
constexpr std::uint32_t kPassBinding = 53u;      // S_PASS, dynamic uniform buffer
constexpr std::uint32_t kLight0Binding = 55u;    // S_LIGHT_ARRAY0 (set 2): positions, types, zones (Dec 10 2026: lamps at hits)
constexpr std::uint32_t kLight1Binding = 56u;    // S_LIGHT_ARRAY1 (set 2): [0] = the sun's colour / intensity (halves)
constexpr std::uint64_t kPassViewOffset = 128u;  // _EyeData._mCurrentFrameMatrices[0]._mView
// Instance masks (the coverage shader's variants).
constexpr std::uint8_t kMaskNormal = 0x01u;
constexpr std::uint8_t kMaskBlendWrite = 0x02u;            // blending on, depth writes on: in the game's depth
constexpr std::uint8_t kMaskNoWrite = 0x04u;               // no depth write without EQUAL: see-through
constexpr std::uint8_t kMaskClothIdentity = 0x08u;         // cloth as tests 5-7 (identity)
constexpr std::uint8_t kMaskClothView = 0x10u;             // cloth with the camera's view matrix
constexpr std::uint8_t kMaskClothIdentityNoWrite = 0x20u;
constexpr std::uint8_t kMaskClothViewNoWrite = 0x40u;
// Vertex shaders of test 6's "behind" culprits (characters), also treated as characters.
constexpr std::array<std::uint32_t, 2> kCharacterShaders = {game_shaders::kCharacterVertexA, game_shaders::kCharacterVertexB};

template <typename T>
[[nodiscard]] std::uint64_t Opaque(T handle) {
  return reinterpret_cast<std::uint64_t>(handle);
}

template <typename T>
[[nodiscard]] T FromOpaque(std::uint64_t value) {
  return reinterpret_cast<T>(value);
}

void Log(const std::string& text) {
  reshade::log::message(reshade::log::level::info, ("Detroit RT PoC: " + text).c_str());
}

// Test build only (Dec 3 2026, the author: testing data and probes out of the player builds): the 5-s summaries,
// checks and probe lines. Their counters still run and reset as before; only the line is left out.
void TestLog(const std::string& text) {
  if constexpr (renodx::games::detroitbecomehuman::kTestLogs) Log(text);
}

[[nodiscard]] std::uint64_t NowMs() {
  return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
                                        std::chrono::steady_clock::now().time_since_epoch())
                                        .count());
}

[[nodiscard]] std::int64_t NowUs() {
  return std::chrono::duration_cast<std::chrono::microseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

[[nodiscard]] constexpr std::uint64_t AlignUp(std::uint64_t value, std::uint64_t alignment) {
  return (value + alignment - 1u) / alignment * alignment;
}

#include "rt_poc_parts/game_access.inl"  // Reading the game's data: mapped per-draw reads, Vulkan functions, layout and descriptor tracking, buffer addresses, pipelines
#include "rt_poc_parts/texture_mirror.inl"  // DGI's own texture array: the game's b12 mirrored, DGI slots per texture (item 23, Dec 12 2026)
#include "rt_poc_parts/sets_leaves_materials.inl"  // Descriptor set lifetime, see-through leaves (cut-out test from SPIR-V), base colour materials and BRDF reads
#include "rt_poc_parts/recording.inl"  // Per-thread recording state, draw records, the cubemap probe's draws, cubemap aiming
#include "rt_poc_parts/gpu_captures.inl"  // GPU helpers and captures
#include "rt_poc_parts/reflection_pass.inl"  // The ray-traced reflection pass, test-build diagnostics, scene-built checks
#include "rt_poc_parts/probes_compaction.inl"  // Cubemap probe frame order, the RTAO probe, compaction
#include "rt_poc_parts/instance_materials.inl"  // Each instance's base colour and positions, destroyed buffers' meshes, the one-frame pop finder, the AO ray probe
#include "rt_poc_parts/fill_scene.inl"  // FillScene: building the ray-traced scene from the frame's draws
#include "rt_poc_parts/scene_update.inl"  // Recording the scene update, submit handling, block pools, the shadow probe
#include "rt_poc_parts/reshade_events.inl"  // ReShade events and the native RT step 1 probe

}  // namespace

#include "rt_poc_parts/public_api.inl"  // The public API (rt_poc.hpp): reflections, settings and switches, test-build diagnostics
#include "rt_poc_parts/glass_in_shader.inl"  // In-shader glass: the game's glass shaders add the RT change themselves (Dec 12 2026)
#include "rt_poc_parts/shadows_gi_glass.inl"  // RT sun shadows, specular occlusion, RT GI, the RT glass composite
}  // namespace renodx::games::detroitbecomehuman::dlss::rt_poc

#endif  // DETROIT_RT_POC
