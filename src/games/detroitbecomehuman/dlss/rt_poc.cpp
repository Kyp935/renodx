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
#include "albedo_probe.hpp"
#include "test_tools.hpp"  // kTestLogs (Dec 3 2026)
#include "pipeline_disk_cache.hpp"  // saved cache for our own pipelines (Dec 7 2026)
#include "gpu_crash.hpp"  // GPU crash reporter marks (Dec 5 2026, test build only)

#include <Windows.h>

#include <include/reshade.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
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
#include "ssgi_state.hpp"
#include "sssr_state.hpp"
#include "xegtao_state.hpp"  // RTAO: the AO status for the 5-s line
#include "../../../utils/command_action.hpp"
#include "../../../utils/hash.hpp"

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
}  // namespace renodx::games::detroitbecomehuman::dlss::embedded

namespace renodx::games::detroitbecomehuman::dlss::rt_poc {
namespace {
namespace embedded = renodx::games::detroitbecomehuman::dlss::embedded;
namespace ssgi_state = renodx::games::detroitbecomehuman::dlss::ssgi;
namespace sssr = renodx::games::detroitbecomehuman::dlss::sssr;

// [renodx-preset1] reads (Dec 3 2026, the author: testing tools out of the release). The release build reads only the
// player settings (the "DGI Ray Tracing" window and the launcher's Ray Tracing page); every other RtPoc* key (test
// modes, probes, tuning knobs, the test label) keeps its default there. The test build (DETROIT_TEST_TOOLS) reads
// them all, as before.
[[nodiscard]] bool PlayerConfigKey(std::string_view key) {
  static constexpr std::array<std::string_view, 31> kPlayerKeys = {
      "RayTracing", "RtToggleKey", "RtPocView", "RtPocRays", "RtPocIntensity", "RtPocDenoise", "RtPocGhosts",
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
constexpr std::array<std::uint32_t, 2> kCharacterShaders = {0x62F30790u, 0x2AB605E9u};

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

template <std::size_t Size>
std::vector<std::uint32_t> ToWords(const std::uint8_t (&bytes)[Size]) {
  std::vector<std::uint32_t> words(Size / 4u);
  std::memcpy(words.data(), bytes, words.size() * 4u);
  return words;
}

// ---- Vulkan functions (ReShade's, so ReShade sees everything) ----------------------------------
struct VulkanFunctions {
  PFN_vkCreateBuffer create_buffer = nullptr;
  PFN_vkDestroyBuffer destroy_buffer = nullptr;
  PFN_vkGetBufferMemoryRequirements buffer_requirements = nullptr;
  PFN_vkAllocateMemory allocate_memory = nullptr;
  PFN_vkFreeMemory free_memory = nullptr;
  PFN_vkBindBufferMemory bind_buffer_memory = nullptr;
  PFN_vkMapMemory map_memory = nullptr;
  PFN_vkGetBufferDeviceAddress buffer_address = nullptr;
  PFN_vkCreateImage create_image = nullptr;
  PFN_vkDestroyImage destroy_image = nullptr;
  PFN_vkGetImageMemoryRequirements image_requirements = nullptr;
  PFN_vkBindImageMemory bind_image_memory = nullptr;
  PFN_vkCreateImageView create_image_view = nullptr;
  PFN_vkDestroyImageView destroy_image_view = nullptr;
  PFN_vkCreateSampler create_sampler = nullptr;
  PFN_vkCreateShaderModule create_shader_module = nullptr;
  PFN_vkDestroyShaderModule destroy_shader_module = nullptr;
  PFN_vkCreateDescriptorSetLayout create_set_layout = nullptr;
  PFN_vkCreatePipelineLayout create_pipeline_layout = nullptr;
  PFN_vkCreateComputePipelines create_compute_pipelines = nullptr;
  PFN_vkCreateDescriptorPool create_descriptor_pool = nullptr;
  PFN_vkAllocateDescriptorSets allocate_descriptor_sets = nullptr;
  PFN_vkUpdateDescriptorSets update_descriptor_sets = nullptr;
  PFN_vkCreateQueryPool create_query_pool = nullptr;
  PFN_vkDestroyQueryPool destroy_query_pool = nullptr;
  PFN_vkCmdWriteAccelerationStructuresPropertiesKHR cmd_write_as_properties = nullptr;
  PFN_vkGetQueryPoolResults query_results = nullptr;
  PFN_vkCreateCommandPool create_command_pool = nullptr;
  PFN_vkAllocateCommandBuffers allocate_command_buffers = nullptr;
  PFN_vkResetCommandPool reset_command_pool = nullptr;
  PFN_vkBeginCommandBuffer begin_command_buffer = nullptr;
  PFN_vkEndCommandBuffer end_command_buffer = nullptr;
  PFN_vkCreateFence create_fence = nullptr;
  PFN_vkGetFenceStatus fence_status = nullptr;
  PFN_vkResetFences reset_fences = nullptr;
  PFN_vkQueueSubmit queue_submit = nullptr;
  PFN_vkCreateSemaphore create_semaphore = nullptr;    // the RTAO-done semaphore (Dec 5 2026, AoDoneSignal)
  PFN_vkDestroySemaphore destroy_semaphore = nullptr;
  PFN_vkQueueWaitIdle queue_wait_idle = nullptr;
  PFN_vkDeviceWaitIdle device_wait_idle = nullptr;  // device destroy (Dec 5 2026 overnight review)
  PFN_vkQueueSubmit2 queue_submit2 = nullptr;
  PFN_vkGetDeviceQueue get_device_queue = nullptr;
  PFN_vkCmdPipelineBarrier cmd_barrier = nullptr;
  PFN_vkCmdBindPipeline cmd_bind_pipeline = nullptr;
  PFN_vkCmdBindDescriptorSets cmd_bind_sets = nullptr;
  PFN_vkCmdDispatch cmd_dispatch = nullptr;
  PFN_vkCmdPushConstants cmd_push_constants = nullptr;
  PFN_vkCmdFillBuffer cmd_fill_buffer = nullptr;
  PFN_vkCmdCopyBuffer cmd_copy_buffer = nullptr;
  PFN_vkCmdResetQueryPool cmd_reset_query_pool = nullptr;
  PFN_vkCmdWriteTimestamp cmd_timestamp = nullptr;
  PFN_vkCreateAccelerationStructureKHR create_as = nullptr;
  PFN_vkDestroyAccelerationStructureKHR destroy_as = nullptr;
  PFN_vkGetAccelerationStructureBuildSizesKHR as_sizes = nullptr;
  PFN_vkCmdBuildAccelerationStructuresKHR cmd_build_as = nullptr;
  PFN_vkGetAccelerationStructureDeviceAddressKHR as_address = nullptr;
  PFN_vkCmdCopyAccelerationStructureKHR cmd_copy_as = nullptr;  // compaction (Dec 1)
};

VulkanFunctions g_vk;
std::atomic<VkDevice> g_device = VK_NULL_HANDLE;
// The loader's callback: dispatchable objects made by a layer (our command buffer) need the
// loader's data written into them, or ReShade cannot find their device (test 4's crash).
PFN_vkSetDeviceLoaderData g_set_loader_data = nullptr;
VkPhysicalDeviceMemoryProperties g_memory_properties = {};
float g_timestamp_period_ns = 1.f;
std::vector<std::pair<std::uint32_t, std::uint32_t>> g_queue_families;  // (family, queue count) of the device
std::atomic<bool> g_ray_tracing_ready = false;
std::atomic<bool> g_buffer_hooks_ready = false;

// ---- Layout tracking (which dynamic offset belongs to binding 52) -------------------------
struct DynamicBinding {
  std::uint32_t binding = 0u;
  std::uint32_t count = 0u;
};

// Cubemap probe (RtPoc=4, log only; see "Cubemap probe" below): the full bindings of the set
// layouts that may be the cubemap pass's set 0 (binding 54, or a descriptor array at binding 4).
struct ProbeBinding {
  std::uint32_t binding = 0u;
  VkDescriptorType type = VK_DESCRIPTOR_TYPE_MAX_ENUM;
  std::uint32_t count = 0u;
  VkShaderStageFlags stages = 0u;
  VkDescriptorBindingFlags flags = 0u;
};

struct ProbeSetLayout {
  VkDescriptorSetLayoutCreateFlags flags = 0u;
  std::vector<ProbeBinding> bindings;  // by binding number
  bool cube = false;                   // the cubemap pass's signature: an array at b4, b25 and b54
  bool cube_at_creation = false;       // ... seen at creation (false: marked at the first cubemap draw)
  std::uint32_t cube_capacity = 0u;    // b4's descriptorCount
};

struct LayoutTracking {
  std::shared_mutex mutex;
  std::unordered_map<std::uint64_t, std::vector<DynamicBinding>> set_layouts;
  std::unordered_map<std::uint64_t, std::vector<std::uint64_t>> pipeline_layouts;
  // Cubemap probe (filled only with RtPoc=4).
  std::unordered_map<std::uint64_t, ProbeSetLayout> probe_sets;
  std::unordered_map<std::uint64_t, std::pair<std::uint32_t, std::uint32_t>> probe_push;  // layout -> (ranges, bytes)
};

LayoutTracking& Layouts() {
  static LayoutTracking tracking;
  return tracking;
}

[[nodiscard]] bool IsDynamicBuffer(VkDescriptorType type) {
  return type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC || type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC;
}

[[nodiscard]] bool IsBufferType(VkDescriptorType type) {
  return type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER || type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
         || IsDynamicBuffer(type);
}

[[nodiscard]] bool IsImageType(VkDescriptorType type) {
  return type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER || type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE
         || type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
}

// Cubemap probe (RtPoc=4): keeps the bindings of set layouts with binding 54 or an array at
// binding 4, and flags the cubemap pass's signature (descriptor array at b4, b25 and b54).
// The cubemap probe's descriptor tracking and 5-s lines: [renodx-preset1] RtPocCubeProbe=1 only
// (they lock on the game's descriptor updates). Cubemap aiming does not need them.
[[nodiscard]] bool CubeProbeLogging() {
  static const bool on = [] {
    float value = 0.f;
    (void)ReadConfig("RtPocCubeProbe", value);
    return value >= 0.5f;
  }();
  return on;
}

void ProbeNoteSetLayout(VkDescriptorSetLayout layout, const VkDescriptorSetLayoutCreateInfo* info) {
  if (!CubeProbeLogging()) return;
  if (info == nullptr || info->pBindings == nullptr || info->bindingCount == 0u) return;
  const VkDescriptorSetLayoutBindingFlagsCreateInfo* binding_flags = nullptr;
  for (auto* p = static_cast<const VkBaseInStructure*>(info->pNext); p != nullptr; p = p->pNext) {
    if (p->sType == VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO) {
      binding_flags = reinterpret_cast<const VkDescriptorSetLayoutBindingFlagsCreateInfo*>(p);
    }
  }
  bool has54 = false, has25 = false, array4 = false;
  std::uint32_t capacity = 0u;
  for (std::uint32_t i = 0u; i < info->bindingCount; ++i) {
    const auto& b = info->pBindings[i];
    if (b.binding == 54u) has54 = true;
    if (b.binding == 25u) has25 = true;
    if (b.binding == 4u && b.descriptorCount > 1u) {
      array4 = true;
      capacity = b.descriptorCount;
    }
  }
  if (!has54 && !array4) return;
  ProbeSetLayout entry;
  entry.flags = info->flags;
  for (std::uint32_t i = 0u; i < info->bindingCount; ++i) {
    const auto& b = info->pBindings[i];
    ProbeBinding pb;
    pb.binding = b.binding;
    pb.type = b.descriptorType;
    pb.count = b.descriptorCount;
    pb.stages = b.stageFlags;
    if (binding_flags != nullptr && binding_flags->pBindingFlags != nullptr && i < binding_flags->bindingCount) {
      pb.flags = binding_flags->pBindingFlags[i];
    }
    entry.bindings.push_back(pb);
  }
  std::sort(entry.bindings.begin(), entry.bindings.end(),
            [](const ProbeBinding& a, const ProbeBinding& b) { return a.binding < b.binding; });
  entry.cube = array4 && has25 && has54;
  entry.cube_at_creation = entry.cube;
  entry.cube_capacity = capacity;
  auto& layouts = Layouts();
  const std::unique_lock lock(layouts.mutex);
  if (layouts.probe_sets.size() >= 32768u) return;  // far more than the game makes
  layouts.probe_sets[Opaque(layout)] = std::move(entry);
}

// RT sun shadow takeover test (Dec 8 2026; rt_poc.hpp SunTakeoverWanted): the game's depth-compare samplers (its
// shadow-map samplers) and ours, which compares with ALWAYS, so a shadow-map read gives 1 (lit) everywhere.
std::mutex g_takeover_mutex;
std::unordered_set<std::uint64_t> g_compare_samplers;
std::atomic<std::uint64_t> g_takeover_sampler{0u};
std::atomic<std::uint64_t> g_takeover_swaps{0u};
std::atomic<std::uint32_t> g_takeover_logs{0u};
constexpr std::uint32_t kTakeoverBinding = 19u;  // the lit materials' g_rb2DShadowPassTextures[] (set 1)

// See-through leaves (Dec 8 2026; rt_poc.hpp LeavesWanted): the game's bindless set layout (set 1 of its draws:
// g_rb2DTextures b12, g_rbMaterials_Buffer b34, g_rbVertices b39), made with the compute stage added to b12 and b34
// so the reflection trace can read them, and its dynamic descriptor count.
constexpr std::uint32_t kLeafTextureBinding = 12u;
constexpr std::uint32_t kLeafMaterialBinding = 34u;
constexpr std::uint32_t kLeafVertexBinding = 39u;
// Dec 8 2026 (first test: 55 such layouts, one per pipeline family, and only the newest was accepted, so no draw had
// leaf data): every one is kept, with its dynamic descriptor count.
std::shared_mutex g_leaf_layouts_mutex;
std::unordered_map<std::uint64_t, std::uint32_t> g_leaf_set_layouts;  // layout -> dynamic descriptors
// Dec 8 2026 (GPU crash with leaves on): layout -> descriptors in its texture array (b12, high word) and material
// array (b34, low word); the trace never indexes past them.
std::unordered_map<std::uint64_t, std::uint64_t> g_leaf_layout_counts;
std::atomic<std::uint32_t> g_leaf_set_layouts_seen{0u};

VKAPI_ATTR VkResult VKAPI_CALL HookCreateSampler(VkDevice device, const VkSamplerCreateInfo* info,
                                                 const VkAllocationCallbacks* allocator, VkSampler* sampler) {
  const auto next = g_vk.create_sampler;
  if (next == nullptr) return VK_ERROR_INITIALIZATION_FAILED;  // never handed out without it
  const VkResult result = next(device, info, allocator, sampler);
  if (result != VK_SUCCESS || info == nullptr || sampler == nullptr || *sampler == VK_NULL_HANDLE
      || info->compareEnable != VK_TRUE) {
    return result;
  }
  try {
    const std::lock_guard lock(g_takeover_mutex);
    g_compare_samplers.insert(Opaque(*sampler));
    if (g_takeover_sampler.load(std::memory_order_acquire) == 0u) {
      VkSamplerCreateInfo ours = *info;
      ours.pNext = nullptr;
      ours.compareOp = VK_COMPARE_OP_ALWAYS;
      VkSampler made = VK_NULL_HANDLE;
      const VkResult made_result = next(device, &ours, nullptr, &made);
      if (made_result == VK_SUCCESS && made != VK_NULL_HANDLE) {
        g_takeover_sampler.store(Opaque(made), std::memory_order_release);
      }
      Log(std::format("sun takeover: the game's first depth-compare sampler (compare op {}, filter {}, address {}); "
                      "ours (compare ALWAYS = lit) {}",
                      static_cast<int>(info->compareOp), static_cast<int>(info->magFilter),
                      static_cast<int>(info->addressModeU),
                      made_result == VK_SUCCESS ? "made" : std::format("failed ({})", static_cast<int>(made_result))));
    }
  } catch (...) {
  }
  return result;
}

VKAPI_ATTR VkResult VKAPI_CALL HookCreateDescriptorSetLayout(
    VkDevice device,
    const VkDescriptorSetLayoutCreateInfo* info,
    const VkAllocationCallbacks* allocator,
    VkDescriptorSetLayout* layout) {
  const auto next = g_vk.create_set_layout;
  if (next == nullptr) return VK_ERROR_INITIALIZATION_FAILED;  // never handed out without it
  // The takeover test: a shadow-map binding with immutable samplers ignores the sampler of a descriptor write, so its
  // first two samplers are swapped here (a copy of the create info).
  const VkDescriptorSetLayoutCreateInfo* create_info = info;
  VkDescriptorSetLayoutCreateInfo takeover_info = {};
  std::vector<VkDescriptorSetLayoutBinding> takeover_bindings;
  std::vector<VkSampler> takeover_samplers;
  if (info != nullptr && info->pBindings != nullptr && SunTakeoverWanted()) {
    try {
      for (std::uint32_t i = 0u; i < info->bindingCount; ++i) {
        const auto& b = info->pBindings[i];
        if (b.binding != kTakeoverBinding || b.descriptorType != VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
            || b.pImmutableSamplers == nullptr || b.descriptorCount == 0u) {
          continue;
        }
        takeover_bindings.assign(info->pBindings, info->pBindings + info->bindingCount);
        takeover_samplers.assign(b.pImmutableSamplers, b.pImmutableSamplers + b.descriptorCount);
        std::uint32_t swapped = 0u;
        for (std::uint32_t k = 0u; k < 2u && k < b.descriptorCount; ++k) {
          const VkSampler ours = SunTakeoverSampler(takeover_samplers[k]);
          if (ours != VK_NULL_HANDLE) {
            takeover_samplers[k] = ours;
            ++swapped;
          }
        }
        takeover_bindings[i].pImmutableSamplers = takeover_samplers.data();
        takeover_info = *info;
        takeover_info.pBindings = takeover_bindings.data();
        if (swapped != 0u) create_info = &takeover_info;
        if (g_takeover_logs.fetch_add(1u, std::memory_order_relaxed) < 8u) {
          Log(std::format("sun takeover: a set layout with immutable samplers at binding 19 ({} of them): {} swapped",
                          b.descriptorCount, swapped));
        }
        break;
      }
    } catch (...) {
      create_info = info;
    }
  }
  // See-through leaves: the game's bindless layout gets the compute stage on its textures and materials (the
  // reflection trace binds the game's set as its set 4). Only the stage flags change.
  bool leaf_layout = false;
  std::uint32_t leaf_dynamic = 0u;
  std::uint32_t leaf_texture_count = 0u, leaf_material_count = 0u;
  if (info != nullptr && info->pBindings != nullptr && LeavesWanted()) {
    try {
      bool textures = false, materials = false, vertices = false;
      for (std::uint32_t i = 0u; i < info->bindingCount; ++i) {
        const auto& b = info->pBindings[i];
        if (b.binding == kLeafTextureBinding && b.descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER) textures = true;
        if (b.binding == kLeafMaterialBinding && b.descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER) materials = true;
        if (b.binding == kLeafVertexBinding && b.descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER) vertices = true;
        if (IsDynamicBuffer(b.descriptorType)) leaf_dynamic += b.descriptorCount;
        if (b.binding == kLeafTextureBinding) leaf_texture_count = b.descriptorCount;
        if (b.binding == kLeafMaterialBinding) leaf_material_count = b.descriptorCount;
      }
      if (textures && materials && vertices) {
        if (create_info != &takeover_info) {
          takeover_bindings.assign(info->pBindings, info->pBindings + info->bindingCount);
          takeover_info = *info;
          takeover_info.pBindings = takeover_bindings.data();
        }
        std::uint32_t added = 0u;
        for (auto& b : takeover_bindings) {
          if ((b.binding == kLeafTextureBinding || b.binding == kLeafMaterialBinding)
              && (b.stageFlags & VK_SHADER_STAGE_COMPUTE_BIT) == 0u) {
            b.stageFlags |= VK_SHADER_STAGE_COMPUTE_BIT;
            ++added;
          }
        }
        create_info = &takeover_info;
        leaf_layout = true;
        if (g_leaf_set_layouts_seen.load(std::memory_order_relaxed) < 4u) {
          Log(std::format("leaves: the game's bindless set layout ({} bindings, flags 0x{:X}, {} dynamic descriptors, "
                          "{} textures, {} material buffers): compute stage added to {} of textures b12 / materials b34",
                          info->bindingCount, static_cast<std::uint32_t>(info->flags), leaf_dynamic,
                          leaf_texture_count, leaf_material_count, added));
        }
      }
    } catch (...) {
      create_info = info;
      leaf_layout = false;
    }
  }
  const VkResult result = next(device, create_info, allocator, layout);
  if (result != VK_SUCCESS || info == nullptr || layout == nullptr || *layout == VK_NULL_HANDLE) return result;
  if (leaf_layout) {
    try {
      const std::unique_lock lock(g_leaf_layouts_mutex);
      g_leaf_set_layouts[Opaque(*layout)] = leaf_dynamic;
      g_leaf_layout_counts[Opaque(*layout)] =
          (static_cast<std::uint64_t>(leaf_texture_count) << 32u) | leaf_material_count;
    } catch (...) {
    }
    g_leaf_set_layouts_seen.fetch_add(1u, std::memory_order_relaxed);
  }
  try {
    std::vector<DynamicBinding> dynamic;
    for (std::uint32_t i = 0u; i < info->bindingCount && info->pBindings != nullptr; ++i) {
      const auto& binding = info->pBindings[i];
      if (IsDynamicBuffer(binding.descriptorType) && binding.descriptorCount != 0u) {
        dynamic.push_back({binding.binding, binding.descriptorCount});
      }
    }
    std::sort(dynamic.begin(), dynamic.end(),
              [](const DynamicBinding& a, const DynamicBinding& b) { return a.binding < b.binding; });
    auto& layouts = Layouts();
    const std::unique_lock lock(layouts.mutex);
    layouts.set_layouts[Opaque(*layout)] = std::move(dynamic);
  } catch (...) {
  }
  if (ReflectionsWanted()) {
    try {
      ProbeNoteSetLayout(*layout, info);
    } catch (...) {
    }
  }
  return result;
}

// Position of binding 52's offset among a bind call's dynamic offsets (first_set == 0).
[[nodiscard]] std::optional<std::uint32_t> PerDrawDynamicIndex(VkPipelineLayout layout) {
  auto& layouts = Layouts();
  const std::shared_lock lock(layouts.mutex);
  const auto pipeline = layouts.pipeline_layouts.find(Opaque(layout));
  if (pipeline == layouts.pipeline_layouts.end() || pipeline->second.empty()) return std::nullopt;
  const auto set_layout = layouts.set_layouts.find(pipeline->second[0]);
  if (set_layout == layouts.set_layouts.end()) return std::nullopt;
  std::uint32_t index = 0u;
  for (const auto& binding : set_layout->second) {
    if (binding.binding == kPerDrawBinding) return index;
    index += binding.count;
  }
  return std::nullopt;
}

// Position of (target_set, binding)'s offset among the dynamic offsets of a bind call that
// starts at first_set (dynamic offsets follow set order, then binding order).
[[nodiscard]] std::optional<std::uint32_t> DynamicIndex(VkPipelineLayout layout, std::uint32_t first_set,
                                                        std::uint32_t target_set, std::uint32_t binding) {
  auto& layouts = Layouts();
  const std::shared_lock lock(layouts.mutex);
  const auto pipeline = layouts.pipeline_layouts.find(Opaque(layout));
  if (pipeline == layouts.pipeline_layouts.end() || target_set < first_set || pipeline->second.size() <= target_set) {
    return std::nullopt;
  }
  std::uint32_t index = 0u;
  for (std::uint32_t set = first_set; set <= target_set; ++set) {
    const auto set_layout = layouts.set_layouts.find(pipeline->second[set]);
    if (set_layout == layouts.set_layouts.end()) return std::nullopt;
    for (const auto& b : set_layout->second) {
      if (set == target_set && b.binding == binding) return index;
      index += b.count;
    }
  }
  return std::nullopt;
}

// ---- The game's buffers: device addresses (RtPoc=3) -----------------------------------------
struct GameBuffer {
  std::uint64_t size = 0u;
  bool addressable = false;  // created with SHADER_DEVICE_ADDRESS and AS-build-input usage
  VkDeviceAddress address = 0u;  // its device address once asked for (GameBufferWithAddress)
};

std::shared_mutex g_buffer_mutex;
std::unordered_map<std::uint64_t, GameBuffer> g_game_buffers;
std::atomic<std::uint64_t> g_buffers_flagged = 0u;
std::atomic<std::uint64_t> g_buffer_flag_fallbacks = 0u;
std::atomic<std::uint64_t> g_memory_flagged = 0u;
std::atomic<std::uint64_t> g_memory_flag_fallbacks = 0u;

VKAPI_ATTR VkResult VKAPI_CALL HookCreateBuffer(
    VkDevice device, const VkBufferCreateInfo* info, const VkAllocationCallbacks* allocator, VkBuffer* buffer) {
  const auto next = g_vk.create_buffer;
  if (next == nullptr) return VK_ERROR_INITIALIZATION_FAILED;
  if (info == nullptr || buffer == nullptr) return next(device, info, allocator, buffer);
  constexpr VkBufferUsageFlags kWanted =
      VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
  // See-through leaves (Dec 8 2026): vertex buffers too (the reflection trace reads the leaves' UVs by address).
  const VkBufferUsageFlags kinds = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT
                                   | (LeavesWanted() ? VK_BUFFER_USAGE_VERTEX_BUFFER_BIT : 0u);
  const bool candidate = (info->usage & kinds) != 0u
                         && (info->flags & (VK_BUFFER_CREATE_SPARSE_BINDING_BIT | VK_BUFFER_CREATE_PROTECTED_BIT)) == 0u;
  VkResult result;
  bool addressable = false;
  if (candidate) {
    VkBufferCreateInfo amended = *info;
    amended.usage |= kWanted;
    result = next(device, &amended, allocator, buffer);
    if (result == VK_SUCCESS) {
      addressable = true;
      g_buffers_flagged.fetch_add(1u, std::memory_order_relaxed);
    } else {
      g_buffer_flag_fallbacks.fetch_add(1u, std::memory_order_relaxed);
      result = next(device, info, allocator, buffer);
    }
  } else {
    result = next(device, info, allocator, buffer);
  }
  if (result == VK_SUCCESS && *buffer != VK_NULL_HANDLE) {
    try {
      const std::unique_lock lock(g_buffer_mutex);
      if (g_game_buffers.size() > 400000u) g_game_buffers.clear();
      g_game_buffers[Opaque(*buffer)] = {info->size, addressable};
    } catch (...) {
    }
  }
  return result;
}

VKAPI_ATTR VkResult VKAPI_CALL HookAllocateMemory(
    VkDevice device, const VkMemoryAllocateInfo* info, const VkAllocationCallbacks* allocator, VkDeviceMemory* memory) {
  const auto next = g_vk.allocate_memory;
  if (next == nullptr) return VK_ERROR_INITIALIZATION_FAILED;
  if (info == nullptr) return next(device, info, allocator, memory);
  VkMemoryAllocateFlagsInfo* existing = nullptr;
  for (auto* p = static_cast<const VkBaseInStructure*>(info->pNext); p != nullptr; p = p->pNext) {
    switch (p->sType) {
      case VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO:
        existing = reinterpret_cast<VkMemoryAllocateFlagsInfo*>(const_cast<VkBaseInStructure*>(p));
        break;
      case VK_STRUCTURE_TYPE_IMPORT_MEMORY_WIN32_HANDLE_INFO_KHR:
      case VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT:
      case VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR:
        return next(device, info, allocator, memory);  // imported memory: leave as it is
      default:
        break;
    }
  }
  VkResult result;
  if (existing != nullptr) {
    const VkMemoryAllocateFlags old = existing->flags;
    existing->flags |= VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    result = next(device, info, allocator, memory);
    existing->flags = old;
  } else {
    VkMemoryAllocateFlagsInfo flags = {};
    flags.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
    flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    flags.pNext = info->pNext;
    VkMemoryAllocateInfo amended = *info;
    amended.pNext = &flags;
    result = next(device, &amended, allocator, memory);
  }
  if (result == VK_SUCCESS) {
    g_memory_flagged.fetch_add(1u, std::memory_order_relaxed);
  } else if (result != VK_ERROR_OUT_OF_DEVICE_MEMORY && result != VK_ERROR_OUT_OF_HOST_MEMORY) {
    g_memory_flag_fallbacks.fetch_add(1u, std::memory_order_relaxed);
    result = next(device, info, allocator, memory);
  }
  return result;
}

[[nodiscard]] std::optional<GameBuffer> FindGameBuffer(std::uint64_t buffer) {
  const std::shared_lock lock(g_buffer_mutex);
  const auto found = g_game_buffers.find(buffer);
  if (found == g_game_buffers.end()) return std::nullopt;
  return found->second;
}

// A game buffer with its device address (0 when not addressable). The address is asked for once per
// buffer and kept (Dec 1 review: FillScene asked the driver, through ReShade, ~2,000 times per frame).
[[nodiscard]] std::optional<GameBuffer> GameBufferWithAddress(VkDevice device, std::uint64_t buffer) {
  std::optional<GameBuffer> game = FindGameBuffer(buffer);
  if (!game.has_value() || !game->addressable || game->address != 0u || g_vk.buffer_address == nullptr) return game;
  VkBufferDeviceAddressInfo info = {};
  info.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
  info.buffer = FromOpaque<VkBuffer>(buffer);
  game->address = g_vk.buffer_address(device, &info);
  if (game->address != 0u) {
    const std::unique_lock lock(g_buffer_mutex);
    const auto found = g_game_buffers.find(buffer);
    if (found != g_game_buffers.end() && found->second.size == game->size) found->second.address = game->address;
  }
  return game;
}

// Game buffers destroyed since the last fill (HookDestroyBuffer; only those DGI knew), for FillScene
// to drop the meshes keyed by them: a recycled handle would otherwise keep the old shape.
std::mutex g_destroyed_mutex;
std::vector<std::uint64_t> g_destroyed_buffers;
std::atomic<std::uint64_t> g_buffers_destroyed{0u};  // since the last log line

[[nodiscard]] std::size_t GameBufferCount() {
  const std::shared_lock lock(g_buffer_mutex);
  return g_game_buffers.size();
}

// Mission loads (Dec 1 off-screen test: the colour memory and the remembered scenery carried from the
// protest march into the penthouse). URTI (docs/JOURNAL.md v79) clears its cache when the camera is
// lost (loading); our signal: at a load the game destroys most of its buffers at once (13,077 tracked ->
// 3,260 in 5 s, 79 %; streaming stays under 20 %). Checked at most every 500 ms from the destroy hook
// (it runs during loading screens too): 400 or more destroyed within ~3 s AND at least half of what
// was tracked -> the colour memory, the ghost table and the sky and distance map start again (once per 10 s
// at most). The floor was 3,000 until the Kamski test (Dec 1): after a fresh game start the main menu has
// only ~800 game buffers, so the first load never reached it and the menu's colour memory and sky map
// carried into the mission (the author: "reflections bugged when loading from main menu into that first
// scene"). Gameplay streaming stays under ~30 % of what is tracked, so the share keeps it apart.
std::atomic<std::uint64_t> g_buffers_destroyed_total{0u};
std::atomic<std::uint64_t> g_load_next_check_ms{0u};
std::atomic<std::uint32_t> g_mission_loads{0u};  // since the last log line
std::mutex g_load_mutex;
std::array<std::pair<std::uint64_t, std::uint64_t>, 8> g_load_samples = {};  // (ms, destroyed total), ring
std::size_t g_load_sample_next = 0u;
std::uint64_t g_load_last_trigger_ms = 0u;
void ResetGhostBudgetAfterLoad();
void RequestDistanceMapResetAfterLoad();
// Why map after a mission load (Dec 1 review S2): until this steady-clock time (ms) the trace shows the why
// map (ReflectionWhyOverlay); 0 = not. RtPocWhyAfterLoad = seconds (default 0 = off).
std::atomic<std::uint64_t> g_why_until_ms{0u};

void CheckMissionLoad() {
  const std::uint64_t total = g_buffers_destroyed_total.fetch_add(1u, std::memory_order_relaxed) + 1u;
  const std::uint64_t now = static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
  std::uint64_t next = g_load_next_check_ms.load(std::memory_order_relaxed);
  if (now < next || !g_load_next_check_ms.compare_exchange_strong(next, now + 500u, std::memory_order_relaxed)) return;
  const std::size_t tracked = GameBufferCount();
  std::uint64_t destroyed = 0u;
  {
    const std::lock_guard lock(g_load_mutex);
    g_load_samples[g_load_sample_next % g_load_samples.size()] = {now, total};
    ++g_load_sample_next;
    // The oldest sample within the last ~3.5 s.
    std::uint64_t base = total;
    for (const auto& [ms, count] : g_load_samples) {
      if (ms != 0u && now - ms <= 3500u && count < base) base = count;
    }
    destroyed = total - base;
    if (destroyed < 400u || destroyed * 2u < static_cast<std::uint64_t>(tracked) + destroyed
        || (g_load_last_trigger_ms != 0u && now - g_load_last_trigger_ms < 10000u)) {
      return;
    }
    g_load_last_trigger_ms = now;
  }
  RequestReflectionMemoryReset();
  RequestReflectionGhostReset();
  ResetGhostBudgetAfterLoad();
  RequestDistanceMapResetAfterLoad();
  static const float why_seconds = [] {
    float value = 0.f;
    (void)ReadConfig("RtPocWhyAfterLoad", value);
    return std::clamp(value, 0.f, 600.f);
  }();
  if (why_seconds > 0.f) {
    g_why_until_ms.store(now + static_cast<std::uint64_t>(why_seconds * 1000.f), std::memory_order_relaxed);
  }
  g_mission_loads.fetch_add(1u, std::memory_order_relaxed);
  Log(std::format("reflections: a mission load (the game destroyed {} of {} buffers within ~3 s): the colour memory, "
                  "the remembered scenery and the sky and distance map start again",
                  destroyed, static_cast<std::uint64_t>(tracked) + destroyed));
}

// A game buffer is being destroyed (NoteBufferDestroyed, from the layer's vkDestroyBuffer hook). Dec 1
// review: the map only grew and was cleared whole at 400,000 entries, after which every older buffer
// was unknown and its draws left the RT scene.
void ForgetGameBuffer(std::uint64_t buffer) {
  if (buffer == 0u) return;
  bool known = false;
  {
    const std::unique_lock lock(g_buffer_mutex);
    known = g_game_buffers.erase(buffer) != 0u;
  }
  if (!known) return;
  g_buffers_destroyed.fetch_add(1u, std::memory_order_relaxed);
  if (ReflectionsWanted()) {
    {
      const std::lock_guard lock(g_destroyed_mutex);
      if (g_destroyed_buffers.size() < 65536u) g_destroyed_buffers.push_back(buffer);
    }
    CheckMissionLoad();
  }
}

// ---- Descriptor tracking ------------------------------------------------------------------
struct BufferRange {
  std::uint64_t buffer = 0u;
  std::uint64_t offset = 0u;
  std::uint64_t range = 0u;
};

struct TemplateEntry {
  std::uint32_t binding = 0u;
  std::uint32_t first = 0u;
  std::uint32_t count = 0u;
  std::size_t offset = 0u;
  std::size_t stride = 0u;
};

struct DescriptorTracking {
  std::shared_mutex mutex;
  std::unordered_map<std::uint64_t, BufferRange> per_draw;   // set -> binding 52
  std::unordered_map<std::uint64_t, BufferRange> matrices;   // set -> binding 24
  std::unordered_map<std::uint64_t, BufferRange> pass;       // set -> binding 53 (S_PASS)
  std::unordered_map<std::uint64_t, std::unordered_map<std::uint32_t, BufferRange>> positions;  // set -> slot
  std::unordered_map<std::uint32_t, BufferRange> positions_latest;  // slot -> last write in any set
  std::unordered_map<std::uint64_t, std::vector<TemplateEntry>> templates;
  // Buffers written at binding 45 in any set: the skinning output (OutputPosition), and also
  // small atomic counters and coordinates of other compute shaders (harmless: never positions).
  std::unordered_set<std::uint64_t> skin_outputs;
};

DescriptorTracking& Descriptors() {
  static DescriptorTracking tracking;
  return tracking;
}

[[nodiscard]] bool Interesting(std::uint32_t binding) {
  return binding == kPerDrawBinding || binding == kPositionsBinding || binding == kMatricesBinding
         || binding == kSkinOutputBinding || binding == kPassBinding;
}

[[nodiscard]] bool IsSkinOutput(std::uint64_t buffer) {
  auto& d = Descriptors();
  const std::shared_lock lock(d.mutex);
  return d.skin_outputs.count(buffer) != 0u;
}

// Under the unique lock.
void RememberLocked(DescriptorTracking& d, std::uint64_t set, std::uint32_t binding, std::uint32_t element,
                    const VkDescriptorBufferInfo& info) {
  if (set == 0u || info.buffer == VK_NULL_HANDLE) return;
  const BufferRange range = {Opaque(info.buffer), info.offset, info.range};
  if (binding == kPerDrawBinding && element == 0u) {
    if (d.per_draw.size() > kMaxTrackedSets) d.per_draw.clear();
    d.per_draw[set] = range;
  } else if (binding == kMatricesBinding && element == 0u) {
    if (d.matrices.size() > kMaxTrackedSets) d.matrices.clear();
    d.matrices[set] = range;
  } else if (binding == kPassBinding && element == 0u) {
    if (d.pass.size() > kMaxTrackedSets) d.pass.clear();
    d.pass[set] = range;
  } else if (binding == kPositionsBinding) {
    if (d.positions.size() > kMaxTrackedSets) d.positions.clear();
    d.positions[set][element] = range;
    d.positions_latest[element] = range;
  } else if (binding == kSkinOutputBinding) {
    if (d.skin_outputs.size() > kMaxTrackedSets) d.skin_outputs.clear();
    d.skin_outputs.insert(range.buffer);
  }
}

// ---- Cubemap probe (RtPoc=4, log only): the cubemap pass's descriptor sets ----------------------
// Research for aiming the game's cubemaps from the ray-traced trace (cubemap_research.json,
// design.unknowns_to_probe). The probe reads the game's descriptor writes and constant buffers
// and logs "cubemap probe:" lines: one-off lines (device features, the pass's layouts, the
// shader's struct offsets) and a few lines every 5 s. It never binds, dispatches, writes, frees
// or changes anything the game or the trace uses, and nothing of it runs unless RtPoc=4.
// The pass: pixel shader 0x32EC9A05, set 0 = b4 samplerCube[] (cubemaps), b9 zone IDs, b24/b25
// cluster cells and indices (storage), b52 S_CLUSTER_LIGHT_SETUP_INFO, b53 S_IBL_PASS, b54
// S_IBL_ARRAY (dynamic uniform buffers).
constexpr std::uint32_t kCubemapShaderHash = 0x32EC9A05u;
constexpr std::uint32_t kCubeArrayBinding = 4u;
constexpr std::uint32_t kZoneBinding = 9u;
constexpr std::array<std::uint32_t, 5> kProbeBufferBindings = {24u, 25u, 52u, 53u, 54u};
constexpr std::size_t kProbeCells = 0u;    // b24 S_CLUSTER_CELL[] (8 bytes each)
constexpr std::size_t kProbeIndices = 1u;  // b25 uint[]
constexpr std::size_t kProbeSetup = 2u;    // b52 S_CLUSTER_LIGHT_SETUP_INFO
constexpr std::size_t kProbePass = 3u;     // b53 S_IBL_PASS
constexpr std::size_t kProbeArray = 4u;    // b54 S_IBL_ARRAY
constexpr std::uint32_t kMaxCubeElements = 16384u;
constexpr std::size_t kMaxProbeSets = 512u;
constexpr std::uint32_t kZoneIndex = UINT32_MAX;  // alive_views: a b9 view

struct ProbeSet {  // a descriptor set allocated with a cubemap-pass layout
  std::uint64_t layout = 0u;
  std::uint32_t capacity = 0u;        // b4's descriptorCount
  std::uint32_t variable_count = 0u;  // VkDescriptorSetVariableDescriptorCountAllocateInfo (0: none)
  std::array<BufferRange, 5> buffers = {};  // kProbeBufferBindings
  std::uint64_t zone_view = 0u;             // b9
  std::vector<std::pair<std::uint64_t, std::uint64_t>> cubes;  // b4: (view, sampler) per element
  std::uint32_t cube_elements = 0u;                            // b4 elements holding a view
  std::uint64_t allocated_frame = 0u;
  std::uint64_t last_write_frame = 0u;
  std::uint64_t last_draw_frame = 0u;
  std::uint32_t plain_writes = 0u, template_writes = 0u, copy_writes = 0u;
  bool from_draw = false;  // tracked since a cubemap draw (its layout lacked the signature)
};

struct ProbeTemplateEntry {
  std::uint32_t binding = 0u;
  std::uint32_t first = 0u;
  std::uint32_t count = 0u;
  VkDescriptorType type = VK_DESCRIPTOR_TYPE_MAX_ENUM;
  std::size_t offset = 0u;
  std::size_t stride = 0u;
};

struct ProbeWriteCounters {  // over all tracked cubemap sets, per 5 s
  std::uint64_t sets_allocated = 0u;
  std::uint64_t plain_elements = 0u, template_elements = 0u, copy_elements = 0u;  // b4 elements written
  std::uint64_t copy_unknown = 0u;     // copied elements from an untracked set or another binding
  std::uint64_t view_changes = 0u;     // a b4 index got another view than the last one written there
  std::uint64_t views_destroyed = 0u;  // destroyed image views that were written to b4
  std::uint64_t beyond = 0u;           // b4 elements at or past the layout's count (ignored)
  std::uint64_t buffer_writes = 0u;    // b24, b25, b52, b53, b54
  std::uint64_t zone_writes = 0u;      // b9
  std::uint64_t evicted = 0u;
  std::uint32_t max_index = 0u;
  bool any_index = false;
};

struct ProbeTracking {
  std::mutex mutex;
  std::unordered_map<std::uint64_t, ProbeSet> sets;
  std::unordered_map<std::uint64_t, std::vector<ProbeTemplateEntry>> templates;
  std::vector<std::uint64_t> latest;                             // b4 index -> last view written (any set)
  std::unordered_map<std::uint64_t, std::uint32_t> alive_views;  // written b4/b9 views not destroyed -> index
  std::unordered_set<std::uint64_t> samplers;                    // samplers written with b4 views
  std::unordered_map<std::uint64_t, std::uint64_t> pipeline_layouts;  // pipeline -> its creation layout
  ProbeWriteCounters window;
};

ProbeTracking& Probe() {
  static ProbeTracking tracking;
  return tracking;
}

std::atomic<std::uint64_t> g_probe_frame{1u};          // presents so far (mirrors g_frame_serial)
std::atomic<std::size_t> g_probe_tracked_sets{0u};     // Probe().sets.size()

// The camera's view (S_PASS _mView, eye 0) as last read for a draw record, for the probe's check
// of the probes' matrices when the cubemap draw's command buffer binds no S_PASS of its own.
struct ProbeView {
  std::mutex mutex;
  std::array<float, 16> view = {};
  std::uint64_t frame = 0u;
  bool ok = false;
};

ProbeView& LastPassView() {
  static ProbeView view;
  return view;
}

void ProbeNoteView(const std::array<float, 16>& view) {
  auto& v = LastPassView();
  const std::lock_guard lock(v.mutex);
  v.view = view;
  v.frame = g_probe_frame.load(std::memory_order_relaxed);
  v.ok = true;
}

// Set with each 5-s sample request: the next main-view world draw record reads its S_PASS view once.
std::atomic<bool> g_probe_want_view{false};

[[nodiscard]] int ProbeBufferSlot(std::uint32_t binding) {
  for (std::size_t i = 0u; i < kProbeBufferBindings.size(); ++i) {
    if (kProbeBufferBindings[i] == binding) return static_cast<int>(i);
  }
  return -1;
}

[[nodiscard]] bool ProbeRelevant(std::uint32_t binding) {
  return binding == kCubeArrayBinding || binding == kZoneBinding || ProbeBufferSlot(binding) >= 0;
}

// Under t.mutex. Sets unused (no write, no cubemap draw) for 240 frames go first; far too many, all.
void ProbeEvictLocked(ProbeTracking& t, std::uint64_t frame) {
  if (t.sets.size() < kMaxProbeSets) return;
  // At most once per frame (it scans every tracked set; allocations come many per frame).
  static std::uint64_t last_evict_frame = ~0ull;
  if (frame == last_evict_frame && t.sets.size() < kMaxProbeSets * 4u) return;
  last_evict_frame = frame;
  const std::size_t before = t.sets.size();
  std::erase_if(t.sets, [frame](const auto& entry) {
    const auto& s = entry.second;
    const std::uint64_t used = std::max({s.allocated_frame, s.last_write_frame, s.last_draw_frame});
    return used + 240u < frame;
  });
  if (t.sets.size() >= kMaxProbeSets * 4u) t.sets.clear();
  t.window.evicted += before - t.sets.size();
}

// Under t.mutex.
void ProbeBufferWriteLocked(ProbeTracking& t, ProbeSet& set, std::uint32_t binding, std::uint32_t element,
                            const VkDescriptorBufferInfo& info) {
  const int slot = ProbeBufferSlot(binding);
  if (slot < 0 || element != 0u) return;
  set.buffers[static_cast<std::size_t>(slot)] = {Opaque(info.buffer), info.offset, info.range};
  ++t.window.buffer_writes;
}

// Under t.mutex.
void ProbeImageWriteLocked(ProbeTracking& t, ProbeSet& set, std::uint32_t binding, std::uint32_t element,
                           std::uint64_t view, std::uint64_t sampler, std::uint64_t* counter) {
  if (binding == kZoneBinding) {
    if (element != 0u) return;
    set.zone_view = view;
    if (view != 0u && t.alive_views.size() < 65536u) t.alive_views[view] = kZoneIndex;
    ++t.window.zone_writes;
    return;
  }
  if (binding != kCubeArrayBinding) return;
  if (element >= set.capacity || element >= kMaxCubeElements) {
    ++t.window.beyond;
    return;
  }
  if (set.cubes.size() <= element) set.cubes.resize(static_cast<std::size_t>(element) + 1u);
  auto& slot = set.cubes[element];
  if (slot.first == 0u && view != 0u) ++set.cube_elements;
  if (slot.first != 0u && view == 0u && set.cube_elements > 0u) --set.cube_elements;
  slot = {view, sampler};
  ++*counter;
  if (!t.window.any_index || element > t.window.max_index) t.window.max_index = element;
  t.window.any_index = true;
  if (view == 0u) return;
  if (t.latest.size() <= element) t.latest.resize(static_cast<std::size_t>(element) + 1u, 0u);
  if (t.latest[element] != 0u && t.latest[element] != view) ++t.window.view_changes;
  t.latest[element] = view;
  if (t.alive_views.size() < 65536u) t.alive_views[view] = element;
  if (sampler != 0u && t.samplers.size() < 256u) t.samplers.insert(sampler);
}

// vkAllocateDescriptorSets (RtPoc=4): sets allocated with a cubemap-pass layout are tracked.
void ProbeOnAllocate(const VkDescriptorSetAllocateInfo* info, const VkDescriptorSet* sets) {
  if (info == nullptr || sets == nullptr || info->pSetLayouts == nullptr || info->descriptorSetCount == 0u) return;
  const VkDescriptorSetVariableDescriptorCountAllocateInfo* variable = nullptr;
  for (auto* p = static_cast<const VkBaseInStructure*>(info->pNext); p != nullptr; p = p->pNext) {
    if (p->sType == VK_STRUCTURE_TYPE_DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_ALLOCATE_INFO) {
      variable = reinterpret_cast<const VkDescriptorSetVariableDescriptorCountAllocateInfo*>(p);
    }
  }
  thread_local std::vector<std::uint32_t> capacities;  // 0: not a cubemap layout
  capacities.assign(info->descriptorSetCount, 0u);
  bool any = false;
  {
    auto& layouts = Layouts();
    const std::shared_lock lock(layouts.mutex);
    if (!layouts.probe_sets.empty()) {
      for (std::uint32_t i = 0u; i < info->descriptorSetCount; ++i) {
        const auto found = layouts.probe_sets.find(Opaque(info->pSetLayouts[i]));
        if (found == layouts.probe_sets.end() || !found->second.cube) continue;
        capacities[i] = std::max<std::uint32_t>(1u, found->second.cube_capacity);
        any = true;
      }
    }
  }
  if (!any && g_probe_tracked_sets.load(std::memory_order_relaxed) == 0u) return;
  auto& t = Probe();
  const std::lock_guard lock(t.mutex);
  const std::uint64_t frame = g_probe_frame.load(std::memory_order_relaxed);
  for (std::uint32_t i = 0u; i < info->descriptorSetCount; ++i) {
    const std::uint64_t set = Opaque(sets[i]);
    if (set == 0u) continue;
    if (capacities[i] == 0u) {
      t.sets.erase(set);  // a recycled handle
      continue;
    }
    ProbeEvictLocked(t, frame);
    ProbeSet fresh;
    fresh.layout = Opaque(info->pSetLayouts[i]);
    fresh.capacity = capacities[i];
    if (variable != nullptr && variable->pDescriptorCounts != nullptr && i < variable->descriptorSetCount) {
      fresh.variable_count = variable->pDescriptorCounts[i];
    }
    fresh.allocated_frame = frame;
    t.sets[set] = std::move(fresh);
    ++t.window.sets_allocated;
  }
  g_probe_tracked_sets.store(t.sets.size(), std::memory_order_relaxed);
}

VKAPI_ATTR VkResult VKAPI_CALL HookAllocateDescriptorSets(VkDevice device, const VkDescriptorSetAllocateInfo* info,
                                                          VkDescriptorSet* sets) {
  const auto next = g_vk.allocate_descriptor_sets;
  if (next == nullptr) return VK_ERROR_INITIALIZATION_FAILED;  // never handed out without it
  const VkResult result = next(device, info, sets);
  if (result != VK_SUCCESS) return result;
  try {
    ProbeOnAllocate(info, sets);
  } catch (...) {
  }
  return result;
}

// vkUpdateDescriptorSets (RtPoc=4): writes and copies into tracked cubemap sets.
void ProbeOnWrites(std::uint32_t write_count, const VkWriteDescriptorSet* writes, std::uint32_t copy_count,
                   const VkCopyDescriptorSet* copies) {
  if (g_probe_tracked_sets.load(std::memory_order_relaxed) == 0u) return;
  bool any = false;
  for (std::uint32_t i = 0u; i < write_count && writes != nullptr && !any; ++i) any = ProbeRelevant(writes[i].dstBinding);
  for (std::uint32_t i = 0u; i < copy_count && copies != nullptr && !any; ++i) any = ProbeRelevant(copies[i].dstBinding);
  if (!any) return;
  auto& t = Probe();
  const std::lock_guard lock(t.mutex);
  const std::uint64_t frame = g_probe_frame.load(std::memory_order_relaxed);
  for (std::uint32_t i = 0u; i < write_count && writes != nullptr; ++i) {
    const auto& w = writes[i];
    if (!ProbeRelevant(w.dstBinding)) continue;
    const auto found = t.sets.find(Opaque(w.dstSet));
    if (found == t.sets.end()) continue;
    auto& set = found->second;
    set.last_write_frame = frame;
    ++set.plain_writes;
    for (std::uint32_t k = 0u; k < w.descriptorCount; ++k) {
      const std::uint32_t element = w.dstArrayElement + k;
      if (IsBufferType(w.descriptorType)) {
        if (w.pBufferInfo != nullptr) ProbeBufferWriteLocked(t, set, w.dstBinding, element, w.pBufferInfo[k]);
      } else if (IsImageType(w.descriptorType) && w.pImageInfo != nullptr) {
        ProbeImageWriteLocked(t, set, w.dstBinding, element, Opaque(w.pImageInfo[k].imageView),
                              Opaque(w.pImageInfo[k].sampler), &t.window.plain_elements);
      }
    }
  }
  for (std::uint32_t i = 0u; i < copy_count && copies != nullptr; ++i) {
    const auto& c = copies[i];
    if (!ProbeRelevant(c.dstBinding)) continue;
    const auto dst = t.sets.find(Opaque(c.dstSet));
    if (dst == t.sets.end()) continue;
    dst->second.last_write_frame = frame;
    ++dst->second.copy_writes;
    const auto src = t.sets.find(Opaque(c.srcSet));
    if (src == t.sets.end() || c.srcBinding != c.dstBinding) {
      t.window.copy_unknown += c.descriptorCount;
      continue;
    }
    for (std::uint32_t k = 0u; k < c.descriptorCount; ++k) {
      const std::uint32_t from = c.srcArrayElement + k;
      const std::uint32_t to = c.dstArrayElement + k;
      if (c.dstBinding == kCubeArrayBinding) {
        const std::pair<std::uint64_t, std::uint64_t> value =
            from < src->second.cubes.size() ? src->second.cubes[from] : std::pair<std::uint64_t, std::uint64_t>{};
        ProbeImageWriteLocked(t, dst->second, kCubeArrayBinding, to, value.first, value.second,
                              &t.window.copy_elements);
      } else if (c.dstBinding == kZoneBinding) {
        if (from == 0u && to == 0u) {
          const std::uint64_t view = src->second.zone_view;
          ProbeImageWriteLocked(t, dst->second, kZoneBinding, 0u, view, 0u, &t.window.copy_elements);
        }
      } else if (from == 0u && to == 0u) {
        const int slot = ProbeBufferSlot(c.dstBinding);
        if (slot >= 0) {
          const BufferRange range = src->second.buffers[static_cast<std::size_t>(slot)];
          dst->second.buffers[static_cast<std::size_t>(slot)] = range;
          ++t.window.buffer_writes;
        }
      }
    }
  }
}

// vkCreateDescriptorUpdateTemplate (RtPoc=4): templates for the probe's candidate layouts.
void ProbeOnTemplateCreated(VkDescriptorUpdateTemplate update_template, const VkDescriptorUpdateTemplateCreateInfo* info) {
  if (info->templateType != VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_DESCRIPTOR_SET) return;
  {
    auto& layouts = Layouts();
    const std::shared_lock lock(layouts.mutex);
    if (layouts.probe_sets.count(Opaque(info->descriptorSetLayout)) == 0u) return;
  }
  std::vector<ProbeTemplateEntry> entries;
  for (std::uint32_t i = 0u; i < info->descriptorUpdateEntryCount && info->pDescriptorUpdateEntries != nullptr; ++i) {
    const auto& e = info->pDescriptorUpdateEntries[i];
    if (!ProbeRelevant(e.dstBinding) || e.descriptorCount == 0u) continue;
    if (!IsBufferType(e.descriptorType) && !IsImageType(e.descriptorType)) continue;
    entries.push_back({e.dstBinding, e.dstArrayElement, e.descriptorCount, e.descriptorType, e.offset, e.stride});
  }
  if (entries.empty()) return;
  auto& t = Probe();
  const std::lock_guard lock(t.mutex);
  if (t.templates.size() < 16384u) t.templates[Opaque(update_template)] = std::move(entries);
}

void ProbeOnTemplateDestroyed(VkDescriptorUpdateTemplate update_template) {
  auto& t = Probe();
  const std::lock_guard lock(t.mutex);
  t.templates.erase(Opaque(update_template));
}

// vkUpdateDescriptorSetWithTemplate (RtPoc=4): the update's data is the game's call argument.
void ProbeOnTemplateUpdate(VkDescriptorSet set, VkDescriptorUpdateTemplate update_template, const void* data) {
  if (data == nullptr || g_probe_tracked_sets.load(std::memory_order_relaxed) == 0u) return;
  auto& t = Probe();
  const std::lock_guard lock(t.mutex);
  const auto entries = t.templates.find(Opaque(update_template));
  if (entries == t.templates.end()) return;
  const auto found = t.sets.find(Opaque(set));
  if (found == t.sets.end()) return;
  auto& s = found->second;
  s.last_write_frame = g_probe_frame.load(std::memory_order_relaxed);
  ++s.template_writes;
  const auto* bytes = static_cast<const std::uint8_t*>(data);
  for (const auto& e : entries->second) {
    for (std::uint32_t k = 0u; k < e.count; ++k) {
      const std::uint8_t* at = bytes + e.offset + static_cast<std::size_t>(k) * e.stride;
      if (IsBufferType(e.type)) {
        VkDescriptorBufferInfo info = {};
        std::memcpy(&info, at, sizeof(info));
        ProbeBufferWriteLocked(t, s, e.binding, e.first + k, info);
      } else {
        VkDescriptorImageInfo info = {};
        std::memcpy(&info, at, sizeof(info));
        ProbeImageWriteLocked(t, s, e.binding, e.first + k, Opaque(info.imageView), Opaque(info.sampler),
                              &t.window.template_elements);
      }
    }
  }
}

// ReShade destroy_resource_view (RtPoc=4): a written b4/b9 view is gone (level streaming?).
void ProbeOnDestroyView(reshade::api::device*, reshade::api::resource_view view) {
  try {
    if (view.handle == 0u) return;
    auto& t = Probe();
    const std::lock_guard lock(t.mutex);
    const auto found = t.alive_views.find(view.handle);
    if (found == t.alive_views.end()) return;
    if (found->second != kZoneIndex) ++t.window.views_destroyed;
    t.alive_views.erase(found);
  } catch (...) {
  }
}

// ---- Pipelines: what their vertex shader reads ----------------------------------------------
enum PipeFlags : std::uint32_t {
  kWorld = 1u << 0,     // reads g_rbVertices (binding 39)
  kMatrices = 1u << 1,  // reads g_rbMatrices (object matrices)
  kCloth = 1u << 2,     // S_CLOTH_VERTEX
};

// Output state of a pipeline (ReShade's init_pipeline blend and depth-stencil subobjects).
enum StateFlags : std::uint8_t {
  kStateKnown = 1u << 0,         // a depth-stencil subobject was seen
  kStateBlend = 1u << 1,         // blending on for render target 0
  kStateNoDepthWrite = 1u << 2,  // depth test off or depth writes off
  kStateDepthEqual = 1u << 3,    // depth test EQUAL (a main pass after a depth prepass: opaque)
  // RT sun shadows (Dec 2): the pixel shader can discard (OpKill / OpTerminateInvocation / OpDemoteToHelper-
  // Invocation): alpha-tested leaves, hair, fences. Solid in the RT scene, so shadow rays leave them out.
  kStateAlphaTest = 1u << 4,
};

// Instance mask bits (Dec 2): 0x01 static, 0x02 moving as before; plus 0x10 / 0x20 on instances that are not
// alpha-tested (static / moving). Shadow rays ask for 0x10 / 0x20 only.
constexpr std::uint8_t kMaskOpaqueStatic = 0x10u;
constexpr std::uint8_t kMaskOpaqueMoving = 0x20u;
// 0x40 (Dec 5 2026): static objects placed this frame (on the game's screen). Remembered objects (detroit_rt_scene_ghost_
// append) carry 0x01 only, so RTAO's rays can leave them out (the author's bedroom: remembered copies a few cm off made dark
// bands, floor outlines and blocks under the bed; with them out the AO was right).
constexpr std::uint8_t kMaskPlacedStatic = 0x40u;

// True when a SPIR-V module contains a discard (OpKill 252, OpTerminateInvocation 4416,
// OpDemoteToHelperInvocation 5380).
[[nodiscard]] bool SpirvDiscards(const void* code, std::size_t size) {
  if (code == nullptr || size < 20u || (size % 4u) != 0u) return false;
  const auto* words = static_cast<const std::uint32_t*>(code);
  const std::size_t count = size / 4u;
  if (words[0] != 0x07230203u) return false;
  for (std::size_t i = 5u; i < count;) {
    const std::uint32_t word_count = words[i] >> 16u;
    const std::uint32_t opcode = words[i] & 0xFFFFu;
    if (opcode == 252u || opcode == 4416u || opcode == 5380u) return true;
    if (word_count == 0u) return false;
    i += word_count;
  }
  return false;
}
std::atomic<std::uint32_t> g_state_alpha_test = 0u;   // world pipelines that discard (log)
std::atomic<std::uint64_t> g_alpha_instances = 0u;    // placed instances without the opaque bit (log, summed)
std::atomic<std::uint64_t> g_alpha_fills = 0u;
std::atomic<std::uint64_t> g_see_through_instances = 0u;  // placed see-through instances, out of the shadow rays (log)

[[nodiscard]] bool SeeThrough(std::uint8_t state) {
  return (state & kStateBlend) != 0u || ((state & kStateNoDepthWrite) != 0u && (state & kStateDepthEqual) == 0u);
}

struct PipelineInfo {
  std::uint32_t flags = 0u;
  std::uint32_t stride = 0u;           // bytes per vertex in the position buffer
  std::uint32_t position_offset = 0u;  // offset of the position inside one vertex
  std::uint32_t vs_hash = 0u;          // CRC-32 of the vertex shader (RenoDX's dump name)
  std::uint8_t state = 0u;             // StateFlags
  // See-through leaves (Dec 8 2026): the pixel shader's cut-out test as read from its SPIR-V (leaf_bits 0: none, or
  // not understood) and where its UV comes from (the vertex input the vertex shader passes through).
  std::uint32_t leaf_bits = 0u;   // kLeaf* bits below
  float leaf_cut = 0.f;           // the game discards where the channel is below this (constant factors folded in)
  std::uint32_t uv_offset = 0u;   // bytes from a vertex's start to the UV components the test reads
  std::uint32_t uv_stride = 0u;   // the vertex stride of that binding (0: from the vertex buffer bind)
  std::uint32_t uv_binding = 0u;  // its vertex buffer binding
};

// PipelineInfo::leaf_bits (also the shader's table word, detroit_rt_reflect.glsli LeafPasses): bit 0 valid, bits 1-2
// the channel, bit 3 v negated, bits 4-7 the UV format (1 32-bit float, 2 16-bit float, 3 16-bit unorm, 4 16-bit
// snorm), bits 8-15 the texture index's offset in S_MATERIAL (4-byte words).
constexpr std::uint32_t kLeafValid = 1u;
constexpr std::uint32_t kLeafVNegated = 8u;

std::shared_mutex g_pipe_mutex;
std::unordered_map<std::uint64_t, PipelineInfo> g_pipes;
std::atomic<std::uint32_t> g_world_pipelines = 0u;
std::atomic<std::uint32_t> g_cloth_pipelines = 0u;
std::atomic<std::uint32_t> g_unparsed_world = 0u;
std::atomic<std::uint32_t> g_state_unknown = 0u;
std::atomic<std::uint32_t> g_state_blend = 0u;
std::atomic<std::uint32_t> g_state_no_depth_write = 0u;
std::atomic<std::uint32_t> g_state_equal = 0u;
std::atomic<std::uint32_t> g_state_see_through = 0u;

[[nodiscard]] std::string SpirvString(const std::uint32_t* words, std::size_t count) {
  std::string text;
  for (std::size_t i = 0u; i < count; ++i) {
    for (int b = 0; b < 4; ++b) {
      const char c = static_cast<char>((words[i] >> (8 * b)) & 0xFFu);
      if (c == '\0') return text;
      text.push_back(c);
    }
  }
  return text;
}

// Finds the vertex stride and the position's offset of g_rbVertices (set 1, binding 39).
[[nodiscard]] PipelineInfo ParseVertexShader(const void* code, std::size_t size) {
  PipelineInfo info;
  if (code == nullptr || size < 20u || (size % 4u) != 0u) return info;
  const auto* words = static_cast<const std::uint32_t*>(code);
  const std::size_t count = size / 4u;
  if (words[0] != 0x07230203u) return info;
  std::unordered_map<std::uint32_t, std::string> names;
  std::unordered_map<std::uint32_t, std::uint32_t> array_strides;
  std::unordered_map<std::uint64_t, std::uint32_t> member_offsets;
  std::unordered_map<std::uint32_t, std::vector<std::uint32_t>> structs;
  std::unordered_map<std::uint32_t, std::uint32_t> runtime_arrays;
  for (std::size_t i = 5u; i < count;) {
    const std::uint32_t op = words[i] & 0xFFFFu;
    const std::uint32_t length = words[i] >> 16u;
    if (length == 0u || i + length > count) break;
    const std::uint32_t* args = words + i + 1u;
    const std::size_t argc = length - 1u;
    switch (op) {
      case 5u:  // OpName
        if (argc >= 2u) names[args[0]] = SpirvString(args + 1, argc - 1u);
        break;
      case 71u:  // OpDecorate
        if (argc >= 3u && args[1] == 6u) array_strides[args[0]] = args[2];  // ArrayStride
        break;
      case 72u:  // OpMemberDecorate
        if (argc >= 4u && args[2] == 35u) {  // Offset
          member_offsets[(static_cast<std::uint64_t>(args[0]) << 32u) | args[1]] = args[3];
        }
        break;
      case 29u:  // OpTypeRuntimeArray
        if (argc >= 2u) runtime_arrays[args[0]] = args[1];
        break;
      case 30u:  // OpTypeStruct
        if (argc >= 1u) structs[args[0]] = std::vector<std::uint32_t>(args + 1, args + argc);
        break;
      default:
        break;
    }
    i += length;
  }
  for (const auto& [id, name] : names) {
    if (name.find("g_rbMatrices") != std::string::npos) info.flags |= kMatrices;
  }
  for (const auto& [id, name] : names) {
    if (name != "g_rbVertices_Layout") continue;
    info.flags |= kWorld;
    const auto layout = structs.find(id);
    if (layout == structs.end() || layout->second.empty()) break;
    const std::uint32_t array = layout->second[0];
    const auto element = runtime_arrays.find(array);
    const auto stride = array_strides.find(array);
    if (element == runtime_arrays.end() || stride == array_strides.end()) break;
    info.stride = stride->second;
    const auto element_name = names.find(element->second);
    if (element_name != names.end() && element_name->second.find("CLOTH") != std::string::npos) info.flags |= kCloth;
    if (structs.count(element->second) != 0u) {
      const auto offset = member_offsets.find(static_cast<std::uint64_t>(element->second) << 32u);
      if (offset != member_offsets.end()) info.position_offset = offset->second;
    }
    break;
  }
  return info;
}

// ---- See-through leaves (Dec 8 2026): the game's cut-out test, read from SPIR-V ----------------------------
// The game's alpha-tested pixel shaders (355 in the Dec 5 dump) mostly do
//   if (texture(g_rb2DTextures[g_rbMaterials_Buffer[material].g_rbMaterials[0].sN], interp_uv0).w < 0.5) discard;
// with N 0-3, the channel .w / .x / .y, sometimes times a constant, the UV sometimes .zw or * vec2(1, -1), thresholds
// 0.08-0.9. ParseLeafTest finds that chain from a discard back to the texture read; anything else is not understood
// (the object stays opaque to the reflection rays, as before).
struct SpirvIndex {
  const std::uint32_t* words = nullptr;
  std::size_t count = 0u;
  std::unordered_map<std::uint32_t, std::size_t> defs;  // result id -> instruction start (the ops below only)
  std::unordered_map<std::uint32_t, std::string> names;
  std::unordered_map<std::uint32_t, std::uint32_t> locations;
  std::unordered_map<std::uint64_t, std::uint32_t> member_offsets;
  std::vector<std::uint32_t> kill_labels;  // the blocks that discard
  std::vector<std::size_t> branches;       // OpBranchConditional
  std::vector<std::size_t> stores;         // OpStore

  [[nodiscard]] std::uint32_t Op(std::size_t at) const { return words[at] & 0xFFFFu; }
  [[nodiscard]] std::uint32_t Length(std::size_t at) const { return words[at] >> 16u; }
  [[nodiscard]] std::uint32_t Arg(std::size_t at, std::uint32_t k) const {
    return k + 1u < Length(at) ? words[at + 1u + k] : 0u;
  }
  [[nodiscard]] std::size_t Def(std::uint32_t id) const {
    const auto found = defs.find(id);
    return found != defs.end() ? found->second : SIZE_MAX;
  }
  [[nodiscard]] std::uint32_t DefOp(std::uint32_t id) const {
    const std::size_t at = Def(id);
    return at != SIZE_MAX ? Op(at) : 0u;
  }
  // A 32-bit float constant's value.
  [[nodiscard]] bool FloatConstant(std::uint32_t id, float* value) const {
    const std::size_t at = Def(id);
    if (at == SIZE_MAX || Op(at) != 43u || Length(at) != 4u) return false;
    const std::size_t type = Def(Arg(at, 0u));
    if (type == SIZE_MAX || Op(type) != 22u || Arg(type, 1u) != 32u) return false;
    const std::uint32_t bits = Arg(at, 2u);
    std::memcpy(value, &bits, 4u);
    return std::isfinite(*value);
  }
  [[nodiscard]] bool IntConstant(std::uint32_t id, std::uint32_t* value) const {
    const std::size_t at = Def(id);
    if (at == SIZE_MAX || Op(at) != 43u || Length(at) != 4u) return false;
    const std::size_t type = Def(Arg(at, 0u));
    if (type == SIZE_MAX || Op(type) != 21u) return false;
    *value = Arg(at, 2u);
    return true;
  }
  // Components of a vector type (1 for scalars, 0 unknown).
  [[nodiscard]] std::uint32_t Components(std::uint32_t type_id) const {
    const std::size_t at = Def(type_id);
    if (at == SIZE_MAX) return 0u;
    if (Op(at) == 23u) return Arg(at, 2u);
    return (Op(at) == 22u || Op(at) == 21u) ? 1u : 0u;
  }
  // An OpVariable's storage class (UINT32_MAX: not a variable).
  [[nodiscard]] std::uint32_t Storage(std::uint32_t id) const {
    const std::size_t at = Def(id);
    return at != SIZE_MAX && Op(at) == 59u ? Arg(at, 2u) : UINT32_MAX;
  }
  [[nodiscard]] bool Named(std::uint32_t id, std::string_view name) const {
    const auto found = names.find(id);
    return found != names.end() && found->second == name;
  }
};

[[nodiscard]] bool IndexSpirv(const void* code, std::size_t size, SpirvIndex* m) {
  if (code == nullptr || size < 20u || (size % 4u) != 0u) return false;
  m->words = static_cast<const std::uint32_t*>(code);
  m->count = size / 4u;
  if (m->words[0] != 0x07230203u) return false;
  std::uint32_t label = 0u;
  for (std::size_t i = 5u; i < m->count;) {
    const std::uint32_t op = m->words[i] & 0xFFFFu;
    const std::uint32_t length = m->words[i] >> 16u;
    if (length == 0u || i + length > m->count) return false;
    const std::uint32_t* args = m->words + i + 1u;
    const std::size_t argc = length - 1u;
    switch (op) {
      case 5u:  // OpName
        if (argc >= 2u) m->names[args[0]] = SpirvString(args + 1, argc - 1u);
        break;
      case 71u:  // OpDecorate ... Location
        if (argc >= 3u && args[1] == 30u) m->locations[args[0]] = args[2];
        break;
      case 72u:  // OpMemberDecorate ... Offset
        if (argc >= 4u && args[2] == 35u) m->member_offsets[(static_cast<std::uint64_t>(args[0]) << 32u) | args[1]] = args[3];
        break;
      case 21u:   // OpTypeInt
      case 22u:   // OpTypeFloat
      case 23u:   // OpTypeVector
      case 30u:   // OpTypeStruct
      case 32u:   // OpTypePointer
        if (argc >= 1u) m->defs[args[0]] = i;
        break;
      case 248u:  // OpLabel
        if (argc >= 1u) label = args[0];
        break;
      case 252u:   // OpKill
      case 4416u:  // OpTerminateInvocation
      case 5380u:  // OpDemoteToHelperInvocation
        if (label != 0u) m->kill_labels.push_back(label);
        break;
      case 250u:  // OpBranchConditional
        m->branches.push_back(i);
        break;
      case 62u:  // OpStore
        m->stores.push_back(i);
        break;
      case 43u:   // OpConstant
      case 44u:   // OpConstantComposite
      case 59u:   // OpVariable
      case 61u:   // OpLoad
      case 65u:   // OpAccessChain
      case 66u:   // OpInBoundsAccessChain
      case 79u:   // OpVectorShuffle
      case 81u:   // OpCompositeExtract
      case 83u:   // OpCopyObject
      case 87u:   // OpImageSampleImplicitLod
      case 88u:   // OpImageSampleExplicitLod
      case 124u:  // OpBitcast
      case 133u:  // OpFMul
      case 142u:  // OpVectorTimesScalar
      case 184u: case 185u: case 186u: case 187u:  // OpF{Ord,Unord}{LessThan,GreaterThan}
      case 188u: case 189u: case 190u: case 191u:  // ... Equal
        if (argc >= 2u) m->defs[args[1]] = i;
        break;
      default:
        break;
    }
    i += length;
  }
  return true;
}

struct LeafTest {
  bool ok = false;
  std::uint32_t location = 0u;   // the pixel shader's UV input location
  std::uint32_t component = 0u;  // first UV component read (0, or 2 for .zw)
  bool v_negated = false;        // uv * vec2(1, -1)
  std::uint32_t channel = 3u;
  float cut = 0.5f;
  std::uint32_t member_offset = 0u;  // the texture index's byte offset in S_MATERIAL
};

// Pass-throughs that do not change a value.
[[nodiscard]] std::uint32_t SkipCopies(const SpirvIndex& m, std::uint32_t id) {
  for (int guard = 0; guard < 8; ++guard) {
    const std::size_t at = m.Def(id);
    if (at == SIZE_MAX || (m.Op(at) != 83u && m.Op(at) != 124u)) return id;
    id = m.Arg(at, 2u);
  }
  return id;
}

// The texture index: g_rbMaterials_Buffer[material].g_rbMaterials[0].sN -> sN's byte offset in S_MATERIAL.
[[nodiscard]] bool LeafTextureIndex(const SpirvIndex& m, std::uint32_t id, std::uint32_t* member_offset) {
  id = SkipCopies(m, id);
  const std::size_t at = m.Def(id);
  if (at == SIZE_MAX) return false;
  std::uint32_t struct_id = 0u;
  std::uint32_t member = 0u;
  std::size_t chain = SIZE_MAX;
  if (m.Op(at) == 81u && m.Length(at) == 5u) {  // OpCompositeExtract(OpLoad(chain to S_MATERIAL), member)
    const std::size_t load = m.Def(m.Arg(at, 2u));
    if (load == SIZE_MAX || m.Op(load) != 61u) return false;
    struct_id = m.Arg(load, 0u);
    member = m.Arg(at, 3u);
    chain = m.Def(m.Arg(load, 2u));
    if (chain == SIZE_MAX || (m.Op(chain) != 65u && m.Op(chain) != 66u) || m.Length(chain) != 7u) return false;
  } else if (m.Op(at) == 61u) {  // OpLoad(chain to the member)
    chain = m.Def(m.Arg(at, 2u));
    if (chain == SIZE_MAX || (m.Op(chain) != 65u && m.Op(chain) != 66u) || m.Length(chain) != 8u) return false;
    if (!m.IntConstant(m.Arg(chain, 6u), &member)) return false;
    for (const auto& [name_id, name] : m.names) {
      if (name == "S_MATERIAL" && m.DefOp(name_id) == 30u) struct_id = name_id;
    }
  } else {
    return false;
  }
  if (!m.Named(m.Arg(chain, 2u), "g_rbMaterials_Buffer") || struct_id == 0u) return false;
  const auto offset = m.member_offsets.find((static_cast<std::uint64_t>(struct_id) << 32u) | member);
  if (offset == m.member_offsets.end() || (offset->second % 4u) != 0u || offset->second / 4u > 255u) return false;
  *member_offset = offset->second;
  return true;
}

// The UV: an input (location, first component), optionally .zw and / or * vec2(1, -1).
[[nodiscard]] bool LeafUv(const SpirvIndex& m, std::uint32_t id, LeafTest* t) {
  for (int guard = 0; guard < 6; ++guard) {
    id = SkipCopies(m, id);
    const std::size_t at = m.Def(id);
    if (at == SIZE_MAX) return false;
    switch (m.Op(at)) {
      case 61u: {  // OpLoad of an Input variable
        const std::uint32_t var = m.Arg(at, 2u);
        if (m.Storage(var) != 1u) return false;
        const auto location = m.locations.find(var);
        if (location == m.locations.end()) return false;
        t->location = location->second;
        return true;
      }
      case 79u: {  // OpVectorShuffle(v, v, a, a + 1)
        if (m.Length(at) != 7u) return false;
        const std::uint32_t v1 = m.Arg(at, 2u);
        const std::uint32_t a = m.Arg(at, 4u);
        const std::uint32_t b = m.Arg(at, 5u);
        const std::size_t v1_def = m.Def(v1);
        if (v1_def == SIZE_MAX || m.Op(v1_def) != 61u) return false;
        const std::uint32_t size1 = m.Components(m.Arg(v1_def, 0u));
        if (size1 == 0u || b != a + 1u || b >= size1 || t->component != 0u) return false;
        t->component = a;
        id = v1;
        break;
      }
      case 133u: {  // OpFMul(uv, vec2(1, +-1))
        std::uint32_t other = m.Arg(at, 3u);
        std::uint32_t value = m.Arg(at, 2u);
        if (m.DefOp(value) == 44u) std::swap(value, other);
        const std::size_t constant = m.Def(other);
        if (constant == SIZE_MAX || m.Op(constant) != 44u || m.Length(constant) != 5u) return false;
        float x = 0.f, y = 0.f;
        if (!m.FloatConstant(m.Arg(constant, 2u), &x) || !m.FloatConstant(m.Arg(constant, 3u), &y)) return false;
        if (x != 1.f || (y != 1.f && y != -1.f)) return false;
        if (y < 0.f) t->v_negated = !t->v_negated;
        id = value;
        break;
      }
      default:
        return false;
    }
  }
  return false;
}

// One discard's condition: "channel of one texture read (times constants) below a constant".
[[nodiscard]] bool LeafCondition(const SpirvIndex& m, std::size_t compare, bool discard_when_true, LeafTest* t) {
  const std::uint32_t op = m.Op(compare);
  const bool less = op >= 184u && op <= 189u && op != 186u && op != 187u;  // 184, 185, 188, 189: a < b
  const bool greater = op == 186u || op == 187u || op == 190u || op == 191u;  // a > b
  if (!less && !greater) return false;
  const std::uint32_t a = m.Arg(compare, 2u);
  const std::uint32_t b = m.Arg(compare, 3u);
  // Discarded where x is below c: true branch of x < c or c > x; false branch of x > c / x >= c or c < x.
  const bool x_first = discard_when_true ? less : greater;
  std::uint32_t x = x_first ? a : b;
  float cut = 0.f;
  if (!m.FloatConstant(x_first ? b : a, &cut)) return false;
  for (int guard = 0; guard < 6; ++guard) {
    x = SkipCopies(m, x);
    const std::size_t at = m.Def(x);
    if (at == SIZE_MAX) return false;
    if (m.Op(at) == 133u) {  // times a constant: fold it into the threshold
      float k = 0.f;
      std::uint32_t value = m.Arg(at, 2u);
      if (!m.FloatConstant(m.Arg(at, 3u), &k)) {
        if (!m.FloatConstant(value, &k)) return false;
        value = m.Arg(at, 3u);
      }
      if (!(k > 1.0e-6f)) return false;
      cut /= k;
      x = value;
      continue;
    }
    if (m.Op(at) != 81u || m.Length(at) != 5u) return false;  // OpCompositeExtract(sample, channel)
    const std::uint32_t channel = m.Arg(at, 3u);
    const std::size_t sample = m.Def(m.Arg(at, 2u));
    if (channel > 3u || sample == SIZE_MAX || (m.Op(sample) != 87u && m.Op(sample) != 88u)) return false;
    // The image: OpLoad(OpAccessChain(g_rb2DTextures, index)).
    const std::size_t image = m.Def(m.Arg(sample, 2u));
    if (image == SIZE_MAX || m.Op(image) != 61u) return false;
    const std::size_t chain = m.Def(m.Arg(image, 2u));
    if (chain == SIZE_MAX || (m.Op(chain) != 65u && m.Op(chain) != 66u) || m.Length(chain) != 5u) return false;
    if (!m.Named(m.Arg(chain, 2u), "g_rb2DTextures")) return false;
    LeafTest found;
    found.channel = channel;
    found.cut = cut;
    if (!LeafTextureIndex(m, m.Arg(chain, 3u), &found.member_offset)) return false;
    if (!LeafUv(m, m.Arg(sample, 3u), &found)) return false;
    if (!(found.cut > 0.f && found.cut <= 1.f)) return false;
    found.ok = true;
    *t = found;
    return true;
  }
  return false;
}

// The first discard that is a texture cut-out (others, such as the LOD fades' dither, are ignored).
[[nodiscard]] LeafTest ParseLeafTest(const void* code, std::size_t size) {
  LeafTest t;
  SpirvIndex m;
  if (!IndexSpirv(code, size, &m)) return t;
  for (const std::uint32_t label : m.kill_labels) {
    for (const std::size_t branch : m.branches) {
      const std::uint32_t when_true = m.Arg(branch, 1u);
      const std::uint32_t when_false = m.Arg(branch, 2u);
      if (when_true != label && when_false != label) continue;
      const std::size_t compare = m.Def(SkipCopies(m, m.Arg(branch, 0u)));
      if (compare == SIZE_MAX) continue;
      if (LeafCondition(m, compare, when_true == label, &t)) return t;
    }
  }
  return t;
}

// The vertex shader's input that feeds its output at `location` unchanged (UINT32_MAX: none, or changed).
[[nodiscard]] std::uint32_t PassThroughInput(const void* code, std::size_t size, std::uint32_t location) {
  SpirvIndex m;
  if (!IndexSpirv(code, size, &m)) return UINT32_MAX;
  std::uint32_t found = UINT32_MAX;
  for (const std::size_t store : m.stores) {
    const std::uint32_t target = m.Arg(store, 0u);
    if (m.Storage(target) != 3u) continue;  // Output
    const auto out_location = m.locations.find(target);
    if (out_location == m.locations.end() || out_location->second != location) continue;
    std::uint32_t value = SkipCopies(m, m.Arg(store, 1u));
    std::size_t at = m.Def(value);
    if (at != SIZE_MAX && m.Op(at) == 79u && m.Length(at) >= 5u) {  // an identity shuffle (.xy, .xyzw)
      bool identity = true;
      for (std::uint32_t k = 4u; k + 1u < m.Length(at); ++k) identity = identity && m.Arg(at, k) == k - 4u;
      if (!identity) return UINT32_MAX;
      at = m.Def(m.Arg(at, 2u));
    }
    if (at == SIZE_MAX || m.Op(at) != 61u || m.Storage(m.Arg(at, 2u)) != 1u) return UINT32_MAX;
    const auto in_location = m.locations.find(m.Arg(at, 2u));
    if (in_location == m.locations.end()) return UINT32_MAX;
    if (found != UINT32_MAX && found != in_location->second) return UINT32_MAX;  // stored twice, differently
    found = in_location->second;
  }
  return found;
}

// The UV format code (kLeaf bits 4-7) and bytes per component of a vertex input format (0: not readable).
[[nodiscard]] std::pair<std::uint32_t, std::uint32_t> LeafUvFormat(reshade::api::format value,
                                                                   std::uint32_t* components) {
  using reshade::api::format;
  switch (value) {
    case format::r32g32_float: *components = 2u; return {1u, 4u};
    case format::r32g32b32_float: *components = 3u; return {1u, 4u};
    case format::r32g32b32a32_float: *components = 4u; return {1u, 4u};
    case format::r16g16_float: *components = 2u; return {2u, 2u};
    case format::r16g16b16a16_float: *components = 4u; return {2u, 2u};
    case format::r16g16_unorm: *components = 2u; return {3u, 2u};
    case format::r16g16b16a16_unorm: *components = 4u; return {3u, 2u};
    case format::r16g16_snorm: *components = 2u; return {4u, 2u};
    case format::r16g16b16a16_snorm: *components = 4u; return {4u, 2u};
    default: *components = 0u; return {0u, 0u};
  }
}

// Pipelines with a discard and the outcome of reading their cut-out test (the "leaves:" log line).
std::atomic<std::uint32_t> g_leaf_pipes_alpha{0u};
std::atomic<std::uint32_t> g_leaf_pipes_ok{0u};
std::atomic<std::uint32_t> g_leaf_pipes_no_test{0u};      // the pixel shader's discard is not a texture cut-out
std::atomic<std::uint32_t> g_leaf_pipes_no_pass{0u};      // the vertex shader changes the UV
std::atomic<std::uint32_t> g_leaf_pipes_no_element{0u};   // no vertex input / an unreadable format
// Draws of such pipelines (Dec 8 2026 second build): with leaf data, or why not.
std::atomic<std::uint64_t> g_leaf_rec_ok{0u};
std::atomic<std::uint64_t> g_leaf_rec_no_set{0u};     // set 1 not one of the game's bindless layouts
std::atomic<std::uint64_t> g_leaf_rec_no_vb{0u};      // no vertex buffer bound at the UV's binding
std::atomic<std::uint64_t> g_leaf_rec_no_stride{0u};  // no stride (neither the pipeline's nor the bind's)

// Fills info's leaf fields from the pixel shader's test and the pipeline's vertex input.
void ApplyLeafTest(PipelineInfo* info, const LeafTest& test, const void* vs_code, std::size_t vs_size,
                   const reshade::api::input_element* elements, std::uint32_t element_count) {
  g_leaf_pipes_alpha.fetch_add(1u, std::memory_order_relaxed);
  if (!test.ok) {
    g_leaf_pipes_no_test.fetch_add(1u, std::memory_order_relaxed);
    return;
  }
  const std::uint32_t input = PassThroughInput(vs_code, vs_size, test.location);
  if (input == UINT32_MAX) {
    g_leaf_pipes_no_pass.fetch_add(1u, std::memory_order_relaxed);
    return;
  }
  for (std::uint32_t i = 0u; i < element_count && elements != nullptr; ++i) {
    const auto& e = elements[i];
    if (e.location != input) continue;
    std::uint32_t components = 0u;
    const auto [code, bytes] = LeafUvFormat(e.format, &components);
    if (code == 0u || test.component + 2u > components) break;
    info->uv_offset = e.offset + test.component * bytes;
    info->uv_stride = e.stride;
    info->uv_binding = e.buffer_binding;
    info->leaf_cut = test.cut;
    info->leaf_bits = kLeafValid | (test.channel << 1u) | (test.v_negated ? kLeafVNegated : 0u) | (code << 4u)
                      | ((test.member_offset / 4u) << 8u);
    g_leaf_pipes_ok.fetch_add(1u, std::memory_order_relaxed);
    return;
  }
  g_leaf_pipes_no_element.fetch_add(1u, std::memory_order_relaxed);
}

// ---- Per-thread recording state ---------------------------------------------------------------
struct CbRecords;

struct ThreadState {
  std::uint64_t command_buffer = 0u;
  std::shared_ptr<CbRecords> list;  // RtPoc=4: this command buffer's draws
  std::uint64_t set0 = 0u;
  std::uint64_t set1 = 0u;
  std::uint64_t set2 = 0u;            // S_PASS's set
  std::uint32_t pass_dynamic = 0u;    // its dynamic offset
  bool pass_known = false;
  std::uint64_t per_draw_dynamic = 0u;
  std::uint8_t per_draw_source = 0u;  // 0 none, 1 from the layout, 2 candidates checked by content
  std::array<std::uint32_t, 8> candidates = {};
  std::uint32_t candidate_count = 0u;
  PipelineInfo pipe;
  std::uint64_t index_buffer = 0u;
  std::uint64_t index_offset = 0u;
  std::uint32_t index_size = 0u;
  // See-through leaves (Dec 8 2026): the bound vertex buffers (bindings 0-7) and whether set 1 is the game's bindless
  // set with the compute stage (its pipeline layout's set 1 is g_leaf_set_layout).
  std::array<std::uint64_t, 8> vertex_buffers = {};
  std::array<std::uint64_t, 8> vertex_offsets = {};
  std::array<std::uint32_t, 8> vertex_strides = {};
  bool set1_leaf = false;
  std::uint64_t set1_layout = 0u;  // that layout (see-through leaves)
  std::uint64_t depth_key = 0u;
  std::uint64_t viewport_key = 0u;  // viewport 0's size (secondaries never see the render pass)
  // RtPoc=4: caches for one command buffer's recording (cleared with the state).
  std::uint64_t cpu_us = 0u;
  std::uint64_t cached_set0 = 0u;
  BufferRange cached_per_draw;
  std::uint64_t mapped_buffer = 0u;
  const std::uint8_t* mapped_pointer = nullptr;
  std::uint64_t mapped_size = 0u;
  std::uint64_t slots_set1 = 0u;
  std::unordered_map<std::uint32_t, BufferRange> slots;
  std::uint64_t matrices_set1 = 0u;
  bool matrices_found = false;
  BufferRange matrices;
  std::unordered_map<std::uint64_t, bool> skin;
  std::uint64_t view_set2 = 0u;
  std::uint32_t view_dynamic = 0u;
  bool view_ok = false;
  std::array<float, 16> view = {};
  // Cubemap probe (RtPoc=4): the last graphics pipeline and set-0 bind (layout, all dynamic offsets).
  std::uint64_t graphics_pipeline = 0u;
  std::uint64_t set0_layout = 0u;
  std::array<std::uint32_t, 8> set0_dynamic = {};
  std::uint32_t set0_dynamic_count = 0u;  // kept (at most 8)
  std::uint32_t set0_dynamic_total = 0u;  // in the bind call
  // RTAO probe 4 (Dec 2, log only): a render pass drawing into the game's motion vectors is open.
  bool mv_pass = false;
  bool mv_main_depth = false;               // with the main view's depth target
  std::size_t mv_records_at_begin = 0u;     // this command buffer's draw records when it began
  std::size_t mv_secondaries_at_begin = 0u;  // ... and the secondaries it had executed

  void Reset(std::uint64_t buffer) {
    *this = {};
    command_buffer = buffer;
  }
};

// One state per command buffer, up to kThreadStates per thread (the least recently used goes): a
// thread may record several command buffers interleaved. Until Dec 1 a single state was reset on
// every switch, so draws recorded after switching back had lost their pipeline, index buffer and sets.
constexpr std::size_t kThreadStates = 4u;
thread_local std::array<ThreadState, kThreadStates> t_states;
thread_local std::array<std::uint64_t, kThreadStates> t_state_used = {};
thread_local std::uint64_t t_state_clock = 0u;
thread_local std::size_t t_state_last = 0u;

void FlushThreadCpu(ThreadState& s);

ThreadState& StateFor(std::uint64_t command_buffer) {
  if (t_states[t_state_last].command_buffer == command_buffer) {
    t_state_used[t_state_last] = ++t_state_clock;
    return t_states[t_state_last];
  }
  std::size_t lru = 0u;
  for (std::size_t i = 0u; i < kThreadStates; ++i) {
    if (t_states[i].command_buffer == command_buffer) {
      t_state_last = i;
      t_state_used[i] = ++t_state_clock;
      return t_states[i];
    }
    if (t_state_used[i] < t_state_used[lru]) lru = i;
  }
  FlushThreadCpu(t_states[lru]);
  t_states[lru].Reset(command_buffer);
  t_state_used[lru] = ++t_state_clock;
  t_state_last = lru;
  return t_states[lru];
}

// ---- Records ---------------------------------------------------------------------------------
struct Indices {
  std::uint32_t v[12] = {};
  [[nodiscard]] std::uint32_t object() const { return v[0]; }
  [[nodiscard]] std::uint32_t material() const { return v[1]; }
  [[nodiscard]] std::uint32_t position_slot() const { return v[5]; }
  [[nodiscard]] std::uint32_t position_offset() const { return v[8]; }
  [[nodiscard]] std::uint32_t matrix() const { return v[11]; }
};
static_assert(sizeof(Indices) == kEntrySize);

// Where a draw's S_INDICES entry was read (to read it again at present).
struct EntryLocation {
  std::uint64_t buffer = 0u;
  std::uint64_t offset = 0u;
};

struct CbRecords;  // the draws recorded into one command buffer (RtPoc=4)

struct DrawRecord {
  Indices indices;                  // the S_INDICES entry as read when the draw was recorded
  EntryLocation entry;
  std::uint64_t set1 = 0u;          // to resolve the position slot again at present
  std::uint64_t slot_buffer = 0u;   // the slot's buffer and offset when the draw was recorded
  std::uint64_t slot_offset = 0u;
  std::array<float, 16> view = {};  // camera-space (cloth) draws: S_PASS _mView, column-major
  bool has_view = false;
  std::int32_t draw_vertex_offset = 0;    // the draw's vertexOffset (to resolve the positions again)
  std::uint32_t position_in_vertex = 0u;  // the position's offset inside one vertex
  std::uint64_t matrix_range = 0u;  // the matrices descriptor's range (bytes; VK_WHOLE_SIZE possible)
  std::uint64_t position_buffer = 0u;
  std::uint64_t vertex_offset_bytes = 0u;
  std::uint64_t index_buffer = 0u;
  std::uint64_t index_offset_bytes = 0u;
  std::uint64_t depth_key = 0u;
  std::uint64_t matrix_buffer = 0u;        // the object's S_MATRICES buffer (0: identity, e.g. cloth)
  std::uint64_t matrix_offset_bytes = 0u;  // _mModelView of this object inside it
  std::uint64_t matrix_base = 0u;          // the descriptor's offset into the matrices buffer (frame key)
  std::uint32_t vs_hash = 0u;
  std::uint32_t vertex_stride = 0u;
  std::uint32_t index_count = 0u;
  std::uint32_t matrix_index = 0u;
  std::uint32_t object_index = 0u;
  std::uint8_t index_size = 0u;
  std::uint8_t state = 0u;  // the pipeline's StateFlags
  bool has_transform = false;
  bool cloth = false;
  bool indirect = false;
  bool skin_output = false;       // positions in a buffer the skinning shaders write
  bool character_shader = false;  // one of kCharacterShaders
  bool entry_changed = false;     // RtPoc=4: its per-draw entry changed between the draw and the submit
  std::uint64_t frame = 0u;       // RtPoc=4: the frame (presents so far) it was submitted in
  // See-through leaves (Dec 8 2026): the draw's UV stream and its pixel shader's cut-out test (leaf_bits 0: none).
  std::uint64_t uv_buffer = 0u;
  std::uint64_t uv_offset_bytes = 0u;  // the UV of index 0 (the draw's vertexOffset included)
  std::uint32_t uv_stride = 0u;
  std::uint32_t leaf_bits = 0u;        // PipelineInfo::leaf_bits
  float leaf_cut = 0.f;
  std::uint64_t set1_layout = 0u;      // set1's layout (one of g_leaf_set_layouts)
};

std::atomic<std::uint64_t> g_taa_key = 0u;
std::atomic<int> g_view_mode{-1};  // RtPoc=4: 0 screen-space, 1 split, 2 ray traced (F8)
std::atomic<std::uint32_t> g_ray_mask{0xFFu};  // F6 probe: 0xFF all, 0x01 static, 0x02 moving, 0x00 none
std::uint64_t g_frame_serial = 1u;          // presents so far (under g_scene_mutex)
bool g_filled_since_present = false;        // (under g_scene_mutex)
std::mutex g_trace_mutex;
double g_trace_sum_ms = 0.0;
double g_trace_max_ms = 0.0;
std::uint64_t g_trace_count = 0u;
std::uint64_t g_trace_slow = 0u;  // frames of 30 ms or more
// The on-screen label's numbers (under g_trace_mutex): ~1 s average, the highest of the current
// and the previous 2 s window, frames of 30 ms or more since the view last changed.
double g_live_average_ms = 0.0;
double g_live_window_peak_ms = 0.0;
double g_live_previous_peak_ms = 0.0;
std::uint64_t g_live_window_start_ms = 0u;
std::uint64_t g_live_slow_since_change = 0u;
// F7 set (addon.cpp): the reflection pass's GPU time per shot, so each set says what each part costs
// (Dec 1 test 6: the trace rose 9.1 -> 10.5 ms with several changes at once). Timestamps arrive a few
// frames late, so the first kShotTimingSkip samples after a change still count for nobody.
constexpr int kShotTimingSlots = 8;
constexpr std::uint32_t kShotTimingSkip = 6u;
std::atomic<int> g_shot_label{0};
int g_shot_label_seen = 0;           // (under g_trace_mutex)
std::uint32_t g_shot_skip = 0u;      // (under g_trace_mutex)
std::array<double, kShotTimingSlots> g_shot_sum_ms = {};
std::array<std::uint32_t, kShotTimingSlots> g_shot_samples = {};
// Time budget (NoteTraceTime): the reflection pass's last 9 GPU times (under g_trace_mutex).
std::array<double, 9> g_budget_ring = {};
std::uint64_t g_budget_samples = 0u;
// Cost-driven ghost budget (NoteTraceTime): this 30-frame window's sum (under g_trace_mutex).
double g_cost_sum_ms = 0.0;
std::uint32_t g_cost_samples = 0u;

// RtPoc=4: every frame's draws, per command buffer (cleared when it is begun again).
constexpr std::size_t kMaxListRecords = 20000u;

// Cubemap probe (RtPoc=4, log only): one of the game's cubemap draws (pixel shader 0x32EC9A05).
struct CubemapCapture {
  std::uint64_t command_buffer = 0u;
  std::uint64_t set0 = 0u;
  std::uint64_t layout = 0u;        // the pipeline layout of the set-0 bind
  std::uint64_t pipeline = 0u;      // the bound graphics pipeline
  std::uint64_t record_seq = 0u;    // CPU record order (shared with the SSR scene records)
  std::uint64_t record_frame = 0u;  // presents so far when it was recorded
  std::uint64_t size_key = 0u;      // depth target or viewport, width << 32 | height
  bool in_render_pass = false;      // the render pass was begun in this command buffer (a primary)
  bool sampled = false;             // the 5-s sample was taken at this draw
};

struct CbRecords {
  std::vector<DrawRecord> records;
  // Secondary command buffers it executes, with the primary's depth target at that point (a
  // secondary's draws run inside the primary's render pass, which its own recording never sees).
  std::vector<std::pair<std::uint64_t, std::uint64_t>> secondaries;
  std::vector<CubemapCapture> cubemaps;  // cubemap probe (RtPoc=4)
};

std::mutex g_cb_mutex;
std::unordered_map<std::uint64_t, std::shared_ptr<CbRecords>> g_cb_lists;

[[nodiscard]] std::shared_ptr<CbRecords> ListFor(std::uint64_t command_buffer) {
  const std::lock_guard lock(g_cb_mutex);
  auto& list = g_cb_lists[command_buffer];
  if (!list) list = std::make_shared<CbRecords>();
  return list;
}


enum Failure : std::uint32_t {
  kNoSetZero,
  kNoPerDrawDescriptor,
  kPerDrawRead,
  kImplausible,
  kEntryRange,
  kNoSetOne,
  kSlotUnknown,
  kNoIndexBuffer,
  kArgsRead,
  kBadVertex,
  kNonIndexed,
  kNoMatrices,
  kMatrixRead,
  kFailureCount
};

constexpr std::array<const char*, kFailureCount> kFailureNames = {
    "no set 0",        "no binding 52",   "per-draw read",   "implausible",
    "entry >= 32",     "no set 1",        "slot unknown",    "no index buffer",
    "indirect args",   "bad base vertex", "non-indexed",     "no matrices binding",
    "matrix read"};

struct Counters {
  std::atomic<std::uint64_t> direct = 0u, indirect_calls = 0u, indirect_meshes = 0u;
  std::atomic<std::uint64_t> complete = 0u, cloth = 0u, slot_fallback = 0u, cpu_us = 0u;
  std::atomic<std::uint64_t> view_found = 0u, view_missing = 0u;
  std::array<std::atomic<std::uint64_t>, kFailureCount> failures = {};
  void Reset() {
    direct = 0u;
    indirect_calls = 0u;
    indirect_meshes = 0u;
    complete = 0u;
    cloth = 0u;
    slot_fallback = 0u;
    cpu_us = 0u;
    view_found = 0u;
    view_missing = 0u;
    for (auto& f : failures) f = 0u;
  }
};

Counters g_counters;

void FlushThreadCpu(ThreadState& s) {
  if (s.cpu_us != 0u) g_counters.cpu_us.fetch_add(s.cpu_us, std::memory_order_relaxed);
  s.cpu_us = 0u;
}
std::array<std::atomic<std::uint32_t>, kFailureCount> g_failure_logs = {};
std::atomic<std::uint32_t> g_record_logs = 0u;

// Draws are recorded only while this is set (one frame per capture).
std::atomic<bool> g_recording = false;
std::atomic<std::uint64_t> g_world_draws_this_frame = 0u;
std::mutex g_frame_mutex;
std::vector<DrawRecord> g_current;

// The text is only built for the first few failures of a kind (formatting per draw cost a lot).
#define RT_POC_FAIL(failure, text)                                                    \
  do {                                                                                \
    if (g_failure_logs[failure].load(std::memory_order_relaxed) < 3u) {               \
      NoteFailure(failure, text);                                                     \
    } else {                                                                          \
      g_counters.failures[failure].fetch_add(1u, std::memory_order_relaxed);          \
    }                                                                                 \
  } while (false)

void NoteFailure(Failure failure, const std::string& detail) {
  g_counters.failures[failure].fetch_add(1u, std::memory_order_relaxed);
  if (g_failure_logs[failure].fetch_add(1u, std::memory_order_relaxed) < 3u) {
    Log(std::format("record failed ({}): {}", kFailureNames[failure], detail));
  }
}

[[nodiscard]] bool Plausible(const Indices& ix, bool uses_matrices) {
  return ix.position_slot() < 4096u && ix.position_offset() < (1u << 28u) && ix.object() < (1u << 24u)
         && (!uses_matrices || ix.matrix() < (1u << 22u));
}

[[nodiscard]] std::optional<BufferRange> FindSlot(std::uint64_t set1, std::uint32_t slot, bool* fallback) {
  auto& d = Descriptors();
  const std::shared_lock lock(d.mutex);
  if (set1 != 0u) {
    const auto set = d.positions.find(set1);
    if (set != d.positions.end()) {
      const auto entry = set->second.find(slot);
      if (entry != set->second.end()) return entry->second;
    }
  }
  const auto latest = d.positions_latest.find(slot);
  if (latest != d.positions_latest.end()) {
    *fallback = true;
    return latest->second;
  }
  return std::nullopt;
}

[[nodiscard]] std::optional<BufferRange> FindMatrices(std::uint64_t set1) {
  auto& d = Descriptors();
  const std::shared_lock lock(d.mutex);
  const auto found = d.matrices.find(set1);
  if (found == d.matrices.end()) return std::nullopt;
  return found->second;
}

// Reads _aMain[entry] for the current draw.
[[nodiscard]] bool ReadEntry(std::uint64_t device, ThreadState& s, std::uint32_t entry, Indices* out,
                             EntryLocation* where) {
  if (s.per_draw_source == 0u || s.set0 == 0u) {
    RT_POC_FAIL(kNoSetZero, "no graphics bind of set 0 seen in this command buffer");
    return false;
  }
  if (entry >= kEntryCount) {
    RT_POC_FAIL(kEntryRange, std::format("entry {}", entry));
    return false;
  }
  BufferRange per_draw;
  if (s.cached_set0 == s.set0 && s.cached_per_draw.buffer != 0u) {
    per_draw = s.cached_per_draw;
  } else {
    auto& d = Descriptors();
    const std::shared_lock lock(d.mutex);
    const auto found = d.per_draw.find(s.set0);
    if (found == d.per_draw.end()) {
      RT_POC_FAIL(kNoPerDrawDescriptor, std::format("set 0x{:X}", s.set0));
      return false;
    }
    per_draw = found->second;
    s.cached_set0 = s.set0;
    s.cached_per_draw = per_draw;
  }
  const auto entry_offset = [&](std::uint64_t dynamic) {
    return per_draw.offset + dynamic + static_cast<std::uint64_t>(entry) * kEntrySize;
  };
  // The mapped pointer, looked up once per command buffer.
  if (s.mapped_buffer != per_draw.buffer) {
    s.mapped_buffer = per_draw.buffer;
    s.mapped_pointer = nullptr;
    s.mapped_size = 0u;
    const std::uint8_t* pointer = nullptr;
    std::uint64_t size = 0u;
    if (embedded::RtPocMappedBufferPointer(device, per_draw.buffer, &pointer, &size)) {
      s.mapped_pointer = pointer;
      s.mapped_size = size;
    }
  }
  const auto read_at = [&](std::uint64_t dynamic, Indices* indices, embedded::MappedBufferReadDetail* detail) {
    const std::uint64_t at = entry_offset(dynamic);
    if (s.mapped_pointer != nullptr && at + kEntrySize <= s.mapped_size) {
      std::memcpy(indices->v, s.mapped_pointer + at, kEntrySize);
      *detail = {};
      return true;
    }
    embedded::MappedBufferReadDiagnostics diagnostics = {};
    const bool read = embedded::ReadPersistentlyMappedBufferRange(device, per_draw.buffer, entry_offset(dynamic),
                                                                  kEntrySize, indices->v, &diagnostics);
    *detail = diagnostics.detail;
    return read;
  };
  const bool matrices = (s.pipe.flags & kMatrices) != 0u;
  if (s.per_draw_source == 1u) {
    embedded::MappedBufferReadDetail detail = {};
    if (!read_at(s.per_draw_dynamic, out, &detail)) {
      RT_POC_FAIL(kPerDrawRead, std::format("buffer 0x{:X} +{} dynamic {}: {}", per_draw.buffer, per_draw.offset,
                                            s.per_draw_dynamic, embedded::MappedBufferReadDetailName(detail)));
      return false;
    }
    if (!Plausible(*out, matrices)) {
      RT_POC_FAIL(kImplausible, std::format("slot {} offset {} object {} matrix {}", out->position_slot(),
                                            out->position_offset(), out->object(), out->matrix()));
      return false;
    }
    *where = {per_draw.buffer, entry_offset(s.per_draw_dynamic)};
    return true;
  }
  std::optional<Indices> chosen;
  embedded::MappedBufferReadDetail last_detail = {};
  for (std::uint32_t c = 0u; c < s.candidate_count; ++c) {
    Indices candidate;
    if (!read_at(s.candidates[c], &candidate, &last_detail)) continue;
    if (!Plausible(candidate, matrices)) continue;
    chosen = candidate;
    *where = {per_draw.buffer, entry_offset(s.candidates[c])};
    break;
  }
  if (!chosen.has_value()) {
    RT_POC_FAIL(kPerDrawRead, std::format("{} candidate offsets, none readable and plausible (last: {})",
                                          s.candidate_count, embedded::MappedBufferReadDetailName(last_detail)));
    return false;
  }
  *out = *chosen;
  return true;
}

// Where the draw's _mModelView is (the matrices buffer is GPU-only: test 4 found it not mapped,
// so the transform is read on the GPU after the frame, through the buffer's device address).
[[nodiscard]] bool FindTransform(ThreadState& s, std::uint32_t matrix, DrawRecord* record) {
  if (s.matrices_set1 != s.set1) {
    s.matrices_set1 = s.set1;
    const auto found = FindMatrices(s.set1);
    s.matrices_found = found.has_value();
    if (found.has_value()) s.matrices = *found;
  }
  const std::optional<BufferRange> matrices =
      s.matrices_found ? std::optional<BufferRange>(s.matrices) : std::nullopt;
  if (!matrices.has_value()) {
    RT_POC_FAIL(kNoMatrices, std::format("set 0x{:X}", s.set1));
    return false;
  }
  record->matrix_buffer = matrices->buffer;
  record->matrix_base = matrices->offset;
  record->matrix_range = matrices->range;
  record->matrix_offset_bytes =
      matrices->offset + static_cast<std::uint64_t>(matrix) * kMatrixStride + kModelViewOffset;
  return true;
}

// The camera's view matrix from the draw's S_PASS (eye 0), checked to be a rotation and translation.
[[nodiscard]] bool ReadPassView(std::uint64_t device, const ThreadState& s, std::array<float, 16>* view) {
  if (s.set2 == 0u || !s.pass_known) return false;
  BufferRange pass;
  {
    auto& d = Descriptors();
    const std::shared_lock lock(d.mutex);
    const auto found = d.pass.find(s.set2);
    if (found == d.pass.end()) return false;
    pass = found->second;
  }
  if (!embedded::ReadPersistentlyMappedBufferRange(device, pass.buffer, pass.offset + s.pass_dynamic + kPassViewOffset,
                                                   sizeof(float) * 16u, view->data())) {
    return false;
  }
  for (const float v : *view) {
    if (!std::isfinite(v)) return false;
  }
  for (int c = 0; c < 3; ++c) {
    const float* column = view->data() + c * 4;
    const float length = std::sqrt(column[0] * column[0] + column[1] * column[1] + column[2] * column[2]);
    if (std::abs(length - 1.f) > 0.02f) return false;
  }
  return std::abs((*view)[15] - 1.f) < 1e-3f;
}

void AddRecord(std::uint64_t device, ThreadState& s, const Indices& ix, const EntryLocation& where,
               std::uint32_t index_count, std::uint32_t first_index, std::int32_t vertex_offset, bool indirect) {
  if (s.index_buffer == 0u || (s.index_size != 2u && s.index_size != 4u)) {
    RT_POC_FAIL(kNoIndexBuffer, "no index buffer bound");
    return;
  }
  if (s.set1 == 0u) {
    RT_POC_FAIL(kNoSetOne, "no bindless set 1 bound");
    return;
  }
  bool fallback = false;
  std::optional<BufferRange> slot;
  if (s.slots_set1 != s.set1) {
    s.slots.clear();
    s.slots_set1 = s.set1;
  }
  if (const auto cached = s.slots.find(ix.position_slot()); cached != s.slots.end()) {
    slot = cached->second;
  } else {
    slot = FindSlot(s.set1, ix.position_slot(), &fallback);
    if (slot.has_value() && !fallback) s.slots.emplace(ix.position_slot(), *slot);
  }
  if (!slot.has_value()) {
    RT_POC_FAIL(kSlotUnknown, std::format("set 0x{:X} slot {}", s.set1, ix.position_slot()));
    return;
  }
  const std::int64_t base_vertex = static_cast<std::int64_t>(vertex_offset) + ix.position_offset();
  if (base_vertex < 0) {
    RT_POC_FAIL(kBadVertex, std::format("vertex offset {} + {}", vertex_offset, ix.position_offset()));
    return;
  }
  if (fallback) g_counters.slot_fallback.fetch_add(1u, std::memory_order_relaxed);
  DrawRecord record;
  record.indices = ix;
  record.entry = where;
  record.set1 = s.set1;
  record.slot_buffer = slot->buffer;
  record.slot_offset = slot->offset;
  record.state = s.pipe.state;
  if (const auto cached = s.skin.find(slot->buffer); cached != s.skin.end()) {
    record.skin_output = cached->second;
  } else {
    record.skin_output = IsSkinOutput(slot->buffer);
    s.skin.emplace(slot->buffer, record.skin_output);
  }
  record.character_shader =
      std::find(kCharacterShaders.begin(), kCharacterShaders.end(), s.pipe.vs_hash) != kCharacterShaders.end();
  record.position_buffer = slot->buffer;
  record.draw_vertex_offset = vertex_offset;
  record.position_in_vertex = s.pipe.position_offset;
  record.vertex_stride = s.pipe.stride;
  record.vertex_offset_bytes =
      slot->offset + static_cast<std::uint64_t>(base_vertex) * s.pipe.stride + s.pipe.position_offset;
  record.index_buffer = s.index_buffer;
  record.index_size = static_cast<std::uint8_t>(s.index_size);
  record.index_offset_bytes = s.index_offset + static_cast<std::uint64_t>(first_index) * s.index_size;
  record.index_count = index_count;
  record.matrix_index = ix.matrix();
  record.object_index = ix.object();
  record.indirect = indirect;
  record.depth_key = s.depth_key != 0u ? s.depth_key : s.viewport_key;
  record.cloth = (s.pipe.flags & kCloth) != 0u;
  record.vs_hash = s.pipe.vs_hash;
  if ((s.pipe.leaf_bits & kLeafValid) != 0u) {
    const std::size_t b = std::min<std::size_t>(s.pipe.uv_binding, s.vertex_buffers.size() - 1u);
    const std::uint32_t stride = s.pipe.uv_stride != 0u ? s.pipe.uv_stride : s.vertex_strides[b];
    const std::int64_t uv_start = static_cast<std::int64_t>(s.vertex_offsets[b])
                                  + static_cast<std::int64_t>(vertex_offset) * stride + s.pipe.uv_offset;
    if (!s.set1_leaf) {
      g_leaf_rec_no_set.fetch_add(1u, std::memory_order_relaxed);
    } else if (s.pipe.uv_binding >= s.vertex_buffers.size() || s.vertex_buffers[b] == 0u) {
      g_leaf_rec_no_vb.fetch_add(1u, std::memory_order_relaxed);
    } else if (stride == 0u || uv_start < 0) {
      g_leaf_rec_no_stride.fetch_add(1u, std::memory_order_relaxed);
    } else {
      record.uv_buffer = s.vertex_buffers[b];
      record.uv_offset_bytes = static_cast<std::uint64_t>(uv_start);
      record.uv_stride = stride;
      record.leaf_bits = s.pipe.leaf_bits;
      record.leaf_cut = s.pipe.leaf_cut;
      record.set1_layout = s.set1_layout;
      g_leaf_rec_ok.fetch_add(1u, std::memory_order_relaxed);
    }
  }
  // Cubemap probe: once per 5-s sample, the main view's camera (records are main-view draws).
  if (s.set2 != 0u && s.pass_known && g_probe_want_view.load(std::memory_order_relaxed) && ReflectionsWanted()) {
    std::array<float, 16> camera = {};
    if (ReadPassView(device, s, &camera)) {
      ProbeNoteView(camera);
      g_probe_want_view.store(false, std::memory_order_relaxed);
    }
  }
  if ((s.pipe.flags & kMatrices) != 0u) {
    record.has_transform = FindTransform(s, ix.matrix(), &record);
  } else {
    // Cloth: world space, drawn with the pass's _mView (identity is kept as the test-6 variant).
    record.has_transform = true;
    if (s.view_set2 == s.set2 && s.view_dynamic == s.pass_dynamic && s.view_set2 != 0u) {
      record.has_view = s.view_ok;
      record.view = s.view;
    } else {
      record.has_view = ReadPassView(device, s, &record.view);
      if (record.has_view && ReflectionsWanted()) ProbeNoteView(record.view);  // cubemap probe
      s.view_set2 = s.set2;
      s.view_dynamic = s.pass_dynamic;
      s.view_ok = record.has_view;
      s.view = record.view;
    }
    (record.has_view ? g_counters.view_found : g_counters.view_missing).fetch_add(1u, std::memory_order_relaxed);
  }
  if (!ReflectionsWanted()) {
    g_counters.complete.fetch_add(1u, std::memory_order_relaxed);
    if (record.cloth) g_counters.cloth.fetch_add(1u, std::memory_order_relaxed);
  }
  if (g_record_logs.load(std::memory_order_relaxed) < 6u && g_record_logs.fetch_add(1u, std::memory_order_relaxed) < 6u) {
    Log(std::format(
        "record: {} draw, depth {}x{}, positions 0x{:X} (+{} bytes, stride {}{}), indices 0x{:X} +{} count {} "
        "({}-bit), matrix {} (buffer 0x{:X} +{})",
        indirect ? "indirect" : "direct", static_cast<std::uint32_t>(record.depth_key >> 32u),
        static_cast<std::uint32_t>(record.depth_key & 0xFFFFFFFFu), record.position_buffer, record.vertex_offset_bytes,
        record.vertex_stride, record.cloth ? ", cloth" : "", record.index_buffer, record.index_offset_bytes,
        record.index_count, record.index_size * 8u, record.has_transform ? "found" : "missing", record.matrix_buffer,
        record.matrix_offset_bytes));
  }
  if (ReflectionsWanted()) {
    if (!s.list) s.list = ListFor(s.command_buffer);
    if (s.list->records.size() < kMaxListRecords) s.list->records.push_back(record);
    return;
  }
  const std::lock_guard lock(g_frame_mutex);
  if (g_current.size() < 200000u) g_current.push_back(record);
}

[[nodiscard]] std::uint64_t DeviceOf(reshade::api::command_list* cmd_list) {
  auto* device = cmd_list->get_device();
  return device != nullptr ? device->get_native() : 0u;
}

// ---- Cubemap probe (RtPoc=4, log only): the cubemap draw and its constant buffers ---------------
// std140 layouts from the decompiled shader (effects\cubemap_occlusion_0x32EC9A05.frag.vk.glsl);
// ProbeCheckIblSpirv compares them with the SPIR-V's own member offsets at pipeline creation.
struct IblEntry {          // S_IBL, 272 bytes
  float vs_to_ls[2][16];   // _mVsToLs[eye] (column-major)
  float ls_to_ws[16];      // _mLsToWs
  float extent_zone[4];    // _vfExtentSceneZone: xyz influence extent, w zone mask (a float)
  float parameters[4];     // _vfParameters: x fade start, y mip range, z > 0 skips the rotation, w intensity
  float box_min[4];        // _vfLsBoxMin
  float box_max[4];        // _vfLsBoxMax
  std::uint32_t uv_enable;  // _uUVSpecularEnable
  float uv_blend;           // _fUVSpecularBlend
  std::uint32_t specular0;  // _uiSpecular0TextureIndex
  std::uint32_t specular1;  // _uiSpecular1TextureIndex
};
static_assert(sizeof(IblEntry) == 272u);
static_assert(offsetof(IblEntry, ls_to_ws) == 128u && offsetof(IblEntry, extent_zone) == 192u
              && offsetof(IblEntry, parameters) == 208u && offsetof(IblEntry, box_min) == 224u
              && offsetof(IblEntry, box_max) == 240u && offsetof(IblEntry, uv_enable) == 256u
              && offsetof(IblEntry, specular1) == 268u);

struct IblPass {            // S_IBL_PASS, 192 bytes
  float inv_proj[2][16];    // _mInvProjMatrix[eye]
  float proj_setup[4];      // _vfProjSetup
  float viewport[4];        // _vfViewportTranslationScaling
  std::int32_t noise[4];    // _viNoiseOffset
  std::uint32_t eye;        // _uEyeIndex
  std::uint32_t eye_alignment;
  std::uint32_t debug_display;
  float far_plane;          // _fFarPlaneZ
};
static_assert(sizeof(IblPass) == 192u);
static_assert(offsetof(IblPass, proj_setup) == 128u && offsetof(IblPass, noise) == 160u
              && offsetof(IblPass, eye) == 176u && offsetof(IblPass, far_plane) == 188u);

constexpr std::uint32_t kIblCount = 128u;
constexpr std::uint64_t kIblArraySize = kIblCount * sizeof(IblEntry);  // 34,816
constexpr std::uint64_t kIblPassSize = sizeof(IblPass);
constexpr std::uint64_t kClusterSetupSize = 1840u;   // S_CLUSTER_LIGHT_SETUP_INFO (std140)
constexpr std::uint64_t kClusterInfoOffset = 1520u;  // its _ClusterInfo (S_CLUSTER_INFO, 320 bytes)
constexpr std::array<std::uint64_t, 3> kProbeUboSizes = {kClusterSetupSize, kIblPassSize, kIblArraySize};
constexpr std::array<const char*, 3> kProbeUboNames = {"b52 S_CLUSTER_LIGHT_SETUP_INFO", "b53 S_IBL_PASS",
                                                       "b54 S_IBL_ARRAY"};

using ProbeMat = std::array<double, 16>;  // column-major

[[nodiscard]] ProbeMat ProbeMatrix(const float* m) {
  ProbeMat r = {};
  for (std::size_t i = 0u; i < 16u; ++i) r[i] = m[i];
  return r;
}

[[nodiscard]] ProbeMat ProbeMultiply(const ProbeMat& a, const ProbeMat& b) {
  ProbeMat r = {};
  for (int c = 0; c < 4; ++c) {
    for (int row = 0; row < 4; ++row) {
      double sum = 0.0;
      for (int k = 0; k < 4; ++k) sum += a[k * 4 + row] * b[c * 4 + k];
      r[c * 4 + row] = sum;
    }
  }
  return r;
}

// Inverse of a rotation and translation (S_PASS _mView): R^T and -R^T t.
[[nodiscard]] ProbeMat ProbeRigidInverse(const ProbeMat& m) {
  ProbeMat r = {};
  for (int c = 0; c < 3; ++c) {
    for (int row = 0; row < 3; ++row) r[c * 4 + row] = m[row * 4 + c];
  }
  for (int row = 0; row < 3; ++row) {
    r[12 + row] = -(m[row * 4 + 0] * m[12] + m[row * 4 + 1] * m[13] + m[row * 4 + 2] * m[14]);
  }
  r[15] = 1.0;
  return r;
}

[[nodiscard]] double ProbeColumnLength(const ProbeMat& m, int c) {
  return std::sqrt(m[c * 4] * m[c * 4] + m[c * 4 + 1] * m[c * 4 + 1] + m[c * 4 + 2] * m[c * 4 + 2]);
}

[[nodiscard]] double ProbeDeterminant3(const ProbeMat& m) {
  const double* a = m.data();
  const double* b = m.data() + 4;
  const double* c = m.data() + 8;
  return a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0]);
}

[[nodiscard]] double ProbeSmoothstep(double edge0, double edge1, double x) {
  if (!(edge1 > edge0)) return x >= edge1 ? 1.0 : 0.0;
  const double t = std::clamp((x - edge0) / (edge1 - edge0), 0.0, 1.0);
  return t * t * (3.0 - 2.0 * t);
}

[[nodiscard]] std::string RangeText(std::uint64_t range) {
  return range == VK_WHOLE_SIZE ? std::string("whole") : std::to_string(range);
}

[[nodiscard]] const char* OnOff(bool value) { return value ? "on" : "off"; }

[[nodiscard]] const char* DescriptorTypeName(VkDescriptorType type) {
  switch (type) {
    case VK_DESCRIPTOR_TYPE_SAMPLER: return "sampler";
    case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER: return "combined image sampler";
    case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE: return "sampled image";
    case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE: return "storage image";
    case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER: return "uniform texel buffer";
    case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER: return "storage texel buffer";
    case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER: return "uniform buffer";
    case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: return "storage buffer";
    case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC: return "uniform buffer dynamic";
    case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC: return "storage buffer dynamic";
    case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT: return "input attachment";
    case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR: return "acceleration structure";
    default: return "other";
  }
}

// Reads of the game's constant buffers: only inside the descriptor's range, the buffer's size
// (when known) and its persistent mapping; a failure is counted and logged once per kind.
enum ProbeRead : std::uint8_t {
  kProbeReadOk,
  kProbeNoDescriptor,
  kProbeRangeSmall,
  kProbeNotMapped,
  kProbeOutside,
  kProbeReadKinds
};
constexpr std::array<const char*, kProbeReadKinds> kProbeReadNames = {
    "read", "no descriptor tracked", "descriptor range smaller than the struct",
    "not persistently mapped (or the buffer's size is unknown)", "outside the mapped range or the buffer"};
std::array<std::atomic<std::uint64_t>, kProbeReadKinds> g_probe_read_counts = {};
std::array<std::atomic<bool>, kProbeReadKinds> g_probe_read_logged = {};

ProbeRead ProbeReadGame(std::uint64_t device, const BufferRange& range, std::uint64_t dynamic, std::uint64_t size,
                        void* out, std::uint64_t* mapped_size, const char* what) {
  *mapped_size = 0u;
  ProbeRead result = kProbeReadOk;
  std::uint64_t at = 0u;
  const std::optional<GameBuffer> game = range.buffer != 0u ? FindGameBuffer(range.buffer) : std::nullopt;
  if (range.buffer == 0u || device == 0u) {
    result = kProbeNoDescriptor;
  } else if (range.range != VK_WHOLE_SIZE && range.range < size) {
    result = kProbeRangeSmall;
  } else if (range.offset > UINT64_MAX - dynamic) {
    result = kProbeOutside;
  } else {
    at = range.offset + dynamic;
    if (game.has_value() && (at > game->size || size > game->size - at)) result = kProbeOutside;
  }
  if (result == kProbeReadOk) {
    const std::uint8_t* pointer = nullptr;
    std::uint64_t mapped = 0u;
    if (embedded::RtPocMappedBufferPointer(device, range.buffer, &pointer, &mapped) && pointer != nullptr) {
      *mapped_size = mapped;
      if (at > mapped || size > mapped - at) {
        result = kProbeOutside;
      } else {
        std::memcpy(out, pointer + at, static_cast<std::size_t>(size));
      }
    } else if (game.has_value()) {
      // Mapped to the end of its memory (no known extent): the layer's checked read, and only
      // inside the buffer (checked above against its creation size).
      if (!embedded::ReadPersistentlyMappedBufferRange(device, range.buffer, at, size, out)) result = kProbeNotMapped;
    } else {
      result = kProbeNotMapped;
    }
  }
  if (result != kProbeReadOk) {
    g_probe_read_counts[result].fetch_add(1u, std::memory_order_relaxed);
    if (!g_probe_read_logged[result].exchange(true)) {
      Log(std::format("cubemap probe: {} not read ({}): buffer 0x{:X} +{} dynamic {} size {} range {} mapped {} "
                      "(logged once per kind, counted)",
                      what, kProbeReadNames[result], range.buffer, range.offset, dynamic, size, RangeText(range.range),
                      *mapped_size));
    }
  }
  return result;
}

[[nodiscard]] std::string ProbeViewText(reshade::api::device* device, std::uint64_t view) {
  if (device == nullptr || view == 0u) return "none";
  const reshade::api::resource_view handle = {view};
  const auto resource = device->get_resource_from_view(handle);
  if (resource.handle == 0u) return std::format("0x{:X} (no image known)", view);
  const auto desc = device->get_resource_desc(resource);
  const auto view_desc = device->get_resource_view_desc(handle);
  const bool cube = (desc.flags & reshade::api::resource_flags::cube_compatible) != reshade::api::resource_flags::none;
  return std::format("0x{:X} {}x{}, {} layers, {} mips, format {} (view format {}, mips {}+{}){}", view,
                     desc.texture.width, desc.texture.height, static_cast<std::uint32_t>(desc.texture.depth_or_layers),
                     static_cast<std::uint32_t>(desc.texture.levels), static_cast<std::uint32_t>(desc.texture.format),
                     static_cast<std::uint32_t>(view_desc.format), view_desc.texture.first_level,
                     view_desc.texture.level_count, cube ? ", cube-compatible" : "");
}

// The 5-s sample: one cubemap draw's descriptors and constant buffers, decoded when it is recorded
// (the text is logged at the next 5-s log); its command buffer's submit reads b52-b54 again.
struct ProbeSample {
  bool valid = false;
  std::uint64_t record_seq = 0u;
  std::uint64_t frame = 0u;
  std::array<BufferRange, 3> ubo = {};  // b52, b53, b54
  std::array<std::uint32_t, 3> dynamic = {};
  std::array<std::uint8_t, 3> read = {};  // ProbeRead
  std::vector<std::uint8_t> setup, pass, array;
  bool submit_checked = false;
  std::string submit_text;
  std::string capture_text, b4_text, ibl_text, probes_text;
};
std::mutex g_probe_sample_mutex;  // after g_scene_mutex, before Probe().mutex
ProbeSample g_probe_sample;
std::atomic<bool> g_probe_want_sample{false};
std::atomic<std::uint64_t> g_probe_seq{0u};             // CPU record order: cubemap draws and SSR scene records
std::atomic<std::uint32_t> g_probe_frame_draws{0u};     // cubemap draws since the last present
std::atomic<std::uint64_t> g_probe_frame_first_seq{0u};  // ... the first one's record order
std::atomic<std::uint64_t> g_probe_layout_seen{0u};      // the last set-0 bind layout looked at
std::atomic<std::uint32_t> g_probe_layout_logs{0u};

void ProbeTakeSampleLocked(reshade::api::command_list* cmd_list, const ThreadState& s, const CubemapCapture& c) {
  auto& sm = g_probe_sample;
  sm.valid = true;
  sm.record_seq = c.record_seq;
  sm.frame = c.record_frame;
  sm.submit_checked = false;
  sm.submit_text.clear();
  sm.probes_text.clear();
  auto* rdevice = cmd_list->get_device();
  const std::uint64_t device = rdevice != nullptr ? rdevice->get_native() : 0u;
  // The set's tracked descriptors, copied so the reads below run without the probe's lock.
  ProbeSet set;
  bool tracked = false;
  {
    auto& t = Probe();
    const std::lock_guard lock(t.mutex);
    const auto found = t.sets.find(c.set0);
    if (found != t.sets.end()) {
      set = found->second;
      tracked = true;
    }
  }
  // Fallback for b24/b52/b53: rt_poc's own descriptor tracking (keyed by set handle, any set).
  std::string fallback_text;
  {
    auto& d = Descriptors();
    const std::shared_lock lock(d.mutex);
    const std::array<std::pair<std::size_t, const std::unordered_map<std::uint64_t, BufferRange>*>, 3> maps = {{
        {kProbeCells, &d.matrices}, {kProbeSetup, &d.per_draw}, {kProbePass, &d.pass}}};
    for (const auto& [slot, map] : maps) {
      if (set.buffers[slot].buffer != 0u) continue;
      const auto found = map->find(c.set0);
      if (found == map->end()) continue;
      set.buffers[slot] = found->second;
      fallback_text += std::format("{}b{}", fallback_text.empty() ? "" : ", ", kProbeBufferBindings[slot]);
    }
  }
  // b52..b54: dynamic offsets follow binding order within set 0.
  std::string dynamic_text;
  for (std::size_t i = 0u; i < 3u; ++i) {
    const std::uint32_t binding = kProbeBufferBindings[kProbeSetup + i];
    const auto index = DynamicIndex(FromOpaque<VkPipelineLayout>(c.layout), 0u, 0u, binding);
    const bool known = index.has_value() && *index < s.set0_dynamic_count;
    sm.dynamic[i] = known ? s.set0_dynamic[*index] : 0u;
    sm.ubo[i] = set.buffers[kProbeSetup + i];
    dynamic_text += std::format("{}b{} {}", i == 0u ? "" : ", ", binding,
                                known ? std::format("#{} = {}", *index, sm.dynamic[i]) : std::string("unknown (0 used)"));
  }
  sm.setup.assign(static_cast<std::size_t>(kClusterSetupSize), 0u);
  sm.pass.assign(static_cast<std::size_t>(kIblPassSize), 0u);
  sm.array.assign(static_cast<std::size_t>(kIblArraySize), 0u);
  const std::array<std::uint8_t*, 3> outs = {sm.setup.data(), sm.pass.data(), sm.array.data()};
  std::string ubo_text;
  for (std::size_t i = 0u; i < 3u; ++i) {
    std::uint64_t mapped = 0u;
    sm.read[i] = ProbeReadGame(device, sm.ubo[i], sm.dynamic[i], kProbeUboSizes[i], outs[i], &mapped, kProbeUboNames[i]);
    const auto& r = sm.ubo[i];
    ubo_text += std::format("; {}: buffer 0x{:X} +{} range {} (struct {} bytes{}), mapped {}: {}", kProbeUboNames[i],
                            r.buffer, r.offset, RangeText(r.range), kProbeUboSizes[i],
                            r.range == VK_WHOLE_SIZE || r.buffer == 0u ? ""
                            : r.range == kProbeUboSizes[i]            ? ", equal"
                            : r.range > kProbeUboSizes[i]             ? ", range larger"
                                                                      : ", RANGE SMALLER",
                            mapped != 0u ? std::format("{} bytes from the buffer's start", mapped) : std::string("no pointer"),
                            kProbeReadNames[sm.read[i]]);
  }
  // b24 / b25: what an aimed trace would read through device addresses (not read here).
  std::string storage_text;
  std::array<std::uint64_t, 2> storage_elements = {};
  for (std::size_t slot : {kProbeCells, kProbeIndices}) {
    const auto& r = set.buffers[slot];
    const auto game = r.buffer != 0u ? FindGameBuffer(r.buffer) : std::nullopt;
    const std::uint8_t* pointer = nullptr;
    std::uint64_t mapped = 0u;
    const bool is_mapped =
        r.buffer != 0u && device != 0u && embedded::RtPocMappedBufferPointer(device, r.buffer, &pointer, &mapped);
    const std::uint64_t bytes = r.range != VK_WHOLE_SIZE         ? r.range
                                : game.has_value() && game->size > r.offset ? game->size - r.offset
                                                                             : 0u;
    const std::uint64_t element_size = slot == kProbeCells ? 8u : 4u;
    storage_elements[slot] = bytes / element_size;
    storage_text += std::format("; b{} {}: buffer 0x{:X} +{} range {} ({} {}), buffer size {}, device address {}, mapped {}",
                                kProbeBufferBindings[slot], slot == kProbeCells ? "cluster cells" : "cluster indices",
                                r.buffer, r.offset, RangeText(r.range), storage_elements[slot],
                                slot == kProbeCells ? "cells" : "indices",
                                game.has_value() ? std::to_string(game->size) : std::string("unknown"),
                                game.has_value() ? (game->addressable ? "yes" : "NO") : "unknown (not created via the hook)",
                                is_mapped ? std::format("yes ({} bytes)", mapped) : std::string("no"));
  }
  // The camera's view, for the matrices check: the main view's S_PASS read at a world draw record
  // (asked for together with this sample), else the S_PASS last bound in this command buffer.
  std::array<float, 16> view_f = {};
  bool view_ok = false;
  std::string view_source = "no S_PASS view known";
  std::array<float, 16> record_view = {};
  bool record_ok = false;
  std::uint64_t record_age = 0u;
  {
    auto& v = LastPassView();
    const std::lock_guard lock(v.mutex);
    if (v.ok) {
      record_view = v.view;
      record_ok = true;
      record_age = c.record_frame >= v.frame ? c.record_frame - v.frame : 0u;
    }
  }
  if (record_ok && record_age <= 1u) {
    view_f = record_view;
    view_ok = true;
    view_source = std::format("the main view's S_PASS at a draw record, {} frame(s) earlier", record_age);
  } else if (ReadPassView(device, s, &view_f)) {
    view_ok = true;
    view_source = "the S_PASS last bound in this command buffer (maybe not the main view)";
  } else if (record_ok) {
    view_f = record_view;
    view_ok = true;
    view_source = std::format("the main view's S_PASS at a draw record, {} frame(s) earlier (camera may have moved)",
                              record_age);
  }
  // Decode b53 and b54.
  IblPass pass = {};
  const bool pass_ok = sm.read[1] == kProbeReadOk;
  if (pass_ok) std::memcpy(&pass, sm.pass.data(), sizeof(pass));
  const std::uint32_t eye = pass_ok && pass.eye < 2u ? pass.eye : 0u;
  struct Candidate {
    std::uint32_t index = 0u;
    double outside = 0.0;  // the camera's max |local / extent|: below 1 = inside the influence box
  };
  std::vector<Candidate> candidates;
  std::uint32_t nonzero = 0u, nonfinite = 0u, zoned = 0u, blended = 0u, skip_rotation = 0u, holds_origin = 0u;
  std::uint32_t rigid = 0u, mono_same = 0u, missing_view = 0u, max_spec0 = 0u, max_spec1 = 0u, uv_enabled = 0u;
  double col_min = 1e30, col_max = 0.0, det_min = 1e30, det_max = -1e30, rot_err_max = 0.0, trans_err_max = 0.0;
  std::array<double, 4> param_min = {1e30, 1e30, 1e30, 1e30}, param_max = {-1e30, -1e30, -1e30, -1e30};
  const ProbeMat inv_view = view_ok ? ProbeRigidInverse(ProbeMatrix(view_f.data())) : ProbeMat{};
  const auto has_view = [&set](std::uint32_t index) {
    return index < set.cubes.size() && set.cubes[index].first != 0u;
  };
  if (sm.read[2] == kProbeReadOk) {
    candidates.reserve(kIblCount);
    for (std::uint32_t i = 0u; i < kIblCount; ++i) {
      IblEntry e = {};
      std::memcpy(&e, sm.array.data() + static_cast<std::size_t>(i) * sizeof(IblEntry), sizeof(IblEntry));
      if (!std::isfinite(e.extent_zone[0]) || !std::isfinite(e.extent_zone[1]) || !std::isfinite(e.extent_zone[2])) {
        ++nonfinite;
        continue;
      }
      if (e.extent_zone[0] == 0.f && e.extent_zone[1] == 0.f && e.extent_zone[2] == 0.f) continue;
      ++nonzero;
      if (std::isfinite(e.extent_zone[3]) && e.extent_zone[3] >= 1.f) ++zoned;
      if (e.uv_blend != 0.f) ++blended;
      if (e.uv_enable != 0u) ++uv_enabled;
      if (e.parameters[2] > 0.f) ++skip_rotation;
      if (e.box_min[0] <= 0.f && e.box_min[1] <= 0.f && e.box_min[2] <= 0.f && e.box_max[0] >= 0.f
          && e.box_max[1] >= 0.f && e.box_max[2] >= 0.f) {
        ++holds_origin;
      }
      if (std::memcmp(e.vs_to_ls[0], e.vs_to_ls[1], sizeof(e.vs_to_ls[0])) == 0) ++mono_same;
      const ProbeMat m = ProbeMatrix(e.vs_to_ls[eye]);
      for (int col = 0; col < 3; ++col) {
        const double length = ProbeColumnLength(m, col);
        col_min = std::min(col_min, length);
        col_max = std::max(col_max, length);
      }
      const double det = ProbeDeterminant3(m);
      det_min = std::min(det_min, det);
      det_max = std::max(det_max, det);
      if (std::abs(std::abs(det) - 1.0) < 0.01) ++rigid;
      for (std::size_t k = 0u; k < 4u; ++k) {
        param_min[k] = std::min(param_min[k], static_cast<double>(e.parameters[k]));
        param_max[k] = std::max(param_max[k], static_cast<double>(e.parameters[k]));
      }
      if (view_ok) {
        const ProbeMat product = ProbeMultiply(ProbeMatrix(e.ls_to_ws), m);
        for (int col = 0; col < 3; ++col) {
          for (int row = 0; row < 3; ++row) {
            rot_err_max = std::max(rot_err_max, std::abs(product[col * 4 + row] - inv_view[col * 4 + row]));
          }
        }
        const double dx = product[12] - inv_view[12], dy = product[13] - inv_view[13], dz = product[14] - inv_view[14];
        trans_err_max = std::max(trans_err_max, std::sqrt(dx * dx + dy * dy + dz * dz));
      }
      max_spec0 = std::max(max_spec0, e.specular0);
      if (e.uv_blend != 0.f) max_spec1 = std::max(max_spec1, e.specular1);
      if (!has_view(e.specular0) || (e.uv_blend != 0.f && !has_view(e.specular1))) ++missing_view;
      double outside = 0.0;
      for (int k = 0; k < 3; ++k) {
        outside = std::max(outside, std::abs(m[12 + k] / static_cast<double>(e.extent_zone[k])));
      }
      candidates.push_back({i, std::isfinite(outside) ? outside : 1e30});
    }
    std::sort(candidates.begin(), candidates.end(),
              [](const Candidate& a, const Candidate& b) { return a.outside < b.outside; });
    if (candidates.size() > 3u) candidates.resize(3u);
  }
  // Views to describe (b9 and the chosen probes' cubes), only while they are known to be alive.
  std::unordered_set<std::uint64_t> alive;
  {
    std::vector<std::uint64_t> wanted = {set.zone_view};
    for (const auto& cand : candidates) {
      IblEntry e = {};
      std::memcpy(&e, sm.array.data() + static_cast<std::size_t>(cand.index) * sizeof(IblEntry), sizeof(IblEntry));
      if (has_view(e.specular0)) wanted.push_back(set.cubes[e.specular0].first);
      if (has_view(e.specular1)) wanted.push_back(set.cubes[e.specular1].first);
    }
    auto& t = Probe();
    const std::lock_guard lock(t.mutex);
    for (const auto view : wanted) {
      if (view != 0u && t.alive_views.count(view) != 0u) alive.insert(view);
    }
  }
  const auto describe = [&](std::uint64_t view) {
    if (view == 0u) return std::string("none");
    if (alive.count(view) == 0u) return std::format("0x{:X} (not described: not known alive)", view);
    return ProbeViewText(rdevice, view);
  };
  sm.capture_text = std::format(
      "cubemap probe: capture (frame {}, command buffer 0x{:X}, {}x{}{}): pipeline 0x{:X}, set 0 0x{:X} ({}{}), "
      "dynamic offsets {} (of {} in the set-0 bind){}{}; b9 zone IDs {}",
      c.record_frame, c.command_buffer, static_cast<std::uint32_t>(c.size_key >> 32u),
      static_cast<std::uint32_t>(c.size_key & 0xFFFFFFFFu), c.in_render_pass ? ", render pass begun in it" : "",
      c.pipeline, c.set0,
      tracked ? (set.from_draw ? "tracked since the first cubemap draw only" : "tracked since its allocation")
              : "NOT tracked: not allocated with a cubemap layout while the probe watched",
      fallback_text.empty() ? std::string() : "; " + fallback_text + " from rt_poc's older descriptor tracking",
      dynamic_text, s.set0_dynamic_total, ubo_text, storage_text, describe(set.zone_view));
  std::uint32_t highest = 0u;
  for (std::uint32_t i = 0u; i < set.cubes.size(); ++i) {
    if (set.cubes[i].first != 0u) highest = i;
  }
  const std::uint64_t frame_now = c.record_frame;
  const auto ago = [frame_now](std::uint64_t f) { return f == 0u ? std::string("never") : std::to_string(frame_now >= f ? frame_now - f : 0u); };
  sm.b4_text = std::format(
      "cubemap probe: b4 cube array of set 0x{:X}: layout count {}{}, {} elements hold a view (highest index {}); "
      "updates since allocation: plain {}, template {}, copy {}; allocated {} and last written {} frames ago",
      c.set0, set.capacity,
      set.variable_count != 0u ? std::format(" (variable count {})", set.variable_count) : std::string(),
      set.cube_elements, highest, set.plain_writes, set.template_writes, set.copy_writes, ago(set.allocated_frame),
      ago(set.last_write_frame));
  if (sm.read[2] != kProbeReadOk) {
    sm.ibl_text = std::format("cubemap probe: IBL array (b54) not decoded: {}", kProbeReadNames[sm.read[2]]);
  } else {
    // Corner rays of the IBL pass's inverse projection, as tan(half FOV).
    std::string pass_text = "S_IBL_PASS (b53) not read";
    if (pass_ok) {
      const ProbeMat inv_proj = ProbeMatrix(pass.inv_proj[eye]);
      double tan_x = 0.0, tan_y = 0.0;
      for (const double x : {-1.0, 1.0}) {
        for (const double y : {-1.0, 1.0}) {
          const double rx = inv_proj[0] * x + inv_proj[4] * y + inv_proj[8] + inv_proj[12];
          const double ry = inv_proj[1] * x + inv_proj[5] * y + inv_proj[9] + inv_proj[13];
          const double rz = inv_proj[2] * x + inv_proj[6] * y + inv_proj[10] + inv_proj[14];
          if (rz != 0.0) {
            tan_x += std::abs(rx / rz) * 0.25;
            tan_y += std::abs(ry / rz) * 0.25;
          }
        }
      }
      pass_text = std::format(
          "S_IBL_PASS (b53): _uEyeIndex {} (alignment {}), debug display {}, far plane {:.3f}, proj setup ({:.5f}, "
          "{:.5f}, {:.5f}, {:.5f}), viewport ({:.4f}, {:.4f}, {:.4f}, {:.4f}), noise ({}, {}, {}, {}); corner rays of "
          "_mInvProjMatrix[eye]: tan(half FOV) {:.4f} x {:.4f} vs DGI's camera (ssgi_state) {:.4f} x {:.4f}; the SSR "
          "pass's own constants (its eye, _mInvProjection) are not reachable from rt_poc",
          pass.eye, pass.eye_alignment, pass.debug_display, pass.far_plane, pass.proj_setup[0], pass.proj_setup[1],
          pass.proj_setup[2], pass.proj_setup[3], pass.viewport[0], pass.viewport[1], pass.viewport[2],
          pass.viewport[3], pass.noise[0], pass.noise[1], pass.noise[2], pass.noise[3], tan_x, tan_y,
          ssgi_state::g_tan_half_fov_x.load(std::memory_order_relaxed),
          ssgi_state::g_tan_half_fov_y.load(std::memory_order_relaxed));
    }
    std::string cluster_text = "cluster info (b52) not read";
    if (sm.read[0] == kProbeReadOk) {
      std::uint32_t mip[4] = {};
      float near_far[4] = {};
      float slices[2] = {};
      std::memcpy(mip, sm.setup.data() + kClusterInfoOffset + 272u, sizeof(mip));
      std::memcpy(slices, sm.setup.data() + kClusterInfoOffset + 288u, sizeof(slices));
      std::memcpy(near_far, sm.setup.data() + kClusterInfoOffset + 304u, sizeof(near_far));
      const std::uint64_t needed = static_cast<std::uint64_t>(mip[3]) * mip[2] * 3u;
      cluster_text = std::format(
          "cluster info (b52 _ClusterInfo): finest {}x{}x{} (width*height {}), so cells[] needs {} entries and b24 holds "
          "{}{}; z slice factor {:.5f} (1/log {:.5f}), near {:.4f}, far {:.2f}, coincident with camera {:.1f}",
          mip[0], mip[1], mip[2], mip[3], needed, storage_elements[kProbeCells],
          needed > storage_elements[kProbeCells] ? " (TOO FEW)" : "", slices[0], slices[1], near_far[0], near_far[2],
          near_far[3]);
    }
    sm.ibl_text = std::format(
        "cubemap probe: IBL array (b54, eye {}): {} of {} probes with nonzero extents ({} entries not finite); {} with a "
        "zone mask, {} blend two cubemaps (_fUVSpecularBlend != 0; _uUVSpecularEnable set in {}), {} skip the LsToWs "
        "rotation (_vfParameters.z > 0), {} have a parallax box holding the local origin, eye 0 and 1 matrices equal in "
        "{}; mat3(_mVsToLs[eye]) column lengths {:.4f}..{:.4f}, det {:.4f}..{:.4f} ({} within 1% of +-1); "
        "_mLsToWs * _mVsToLs[eye] vs the inverse camera view ({}): {}; _vfParameters x {:.3f}..{:.3f}, y {:.3f}..{:.3f}, "
        "z {:.3f}..{:.3f}, w {:.3f}..{:.3f}; texture indices up to {} (Specular0) and {} (Specular1 of blended probes), "
        "{} probes name a b4 element this set holds no view for. {}. {}",
        eye, nonzero, kIblCount, nonfinite, zoned, blended, uv_enabled, skip_rotation, holds_origin, mono_same,
        nonzero != 0u ? col_min : 0.0, col_max, nonzero != 0u ? det_min : 0.0, nonzero != 0u ? det_max : 0.0, rigid,
        view_source,
        view_ok && nonzero != 0u
            ? std::format("largest rotation entry error {:.5f}, largest translation error {:.4f}", rot_err_max,
                          trans_err_max)
            : std::string("not computed"),
        nonzero != 0u ? param_min[0] : 0.0, nonzero != 0u ? param_max[0] : 0.0, nonzero != 0u ? param_min[1] : 0.0,
        nonzero != 0u ? param_max[1] : 0.0, nonzero != 0u ? param_min[2] : 0.0, nonzero != 0u ? param_max[2] : 0.0,
        nonzero != 0u ? param_min[3] : 0.0, nonzero != 0u ? param_max[3] : 0.0, max_spec0, max_spec1, missing_view,
        pass_text, cluster_text);
    std::string probes;
    for (const auto& cand : candidates) {
      IblEntry e = {};
      std::memcpy(&e, sm.array.data() + static_cast<std::size_t>(cand.index) * sizeof(IblEntry), sizeof(IblEntry));
      const ProbeMat m = ProbeMatrix(e.vs_to_ls[eye]);
      double weight = 1.0;
      for (int k = 0; k < 3; ++k) {
        const double ratio = std::abs(m[12 + k] / static_cast<double>(e.extent_zone[k]));
        weight *= 1.0 - ProbeSmoothstep(e.parameters[0], 1.0, ratio);
      }
      std::string error = "not computed";
      if (view_ok) {
        const ProbeMat product = ProbeMultiply(ProbeMatrix(e.ls_to_ws), m);
        double rot = 0.0;
        for (int col = 0; col < 3; ++col) {
          for (int row = 0; row < 3; ++row) rot = std::max(rot, std::abs(product[col * 4 + row] - inv_view[col * 4 + row]));
        }
        const double dx = product[12] - inv_view[12], dy = product[13] - inv_view[13], dz = product[14] - inv_view[14];
        error = std::format("rotation {:.5f}, translation {:.4f}", rot, std::sqrt(dx * dx + dy * dy + dz * dz));
      }
      const auto zone = std::isfinite(e.extent_zone[3]) && e.extent_zone[3] >= 0.f && e.extent_zone[3] < 4.2e9f
                            ? static_cast<std::uint32_t>(e.extent_zone[3])
                            : 0u;
      const bool origin = e.box_min[0] <= 0.f && e.box_min[1] <= 0.f && e.box_min[2] <= 0.f && e.box_max[0] >= 0.f
                          && e.box_max[1] >= 0.f && e.box_max[2] >= 0.f;
      probes += std::format(
          "{}#{}: camera at ({:.2f}, {:.2f}, {:.2f}) local = {:.2f} of the extent (game weight {:.3f}); "
          "mat3(VsToLs) columns {:.4f}/{:.4f}/{:.4f}, det {:.4f}; LsToWs*VsToLs vs inverse view: {}; LsToWs column 3 "
          "({:.2f}, {:.2f}, {:.2f}); params ({:.3f}, {:.3f}, {:.3f}, {:.3f}); extent ({:.2f}, {:.2f}, {:.2f}), zones "
          "0x{:X}; box ({:.2f}, {:.2f}, {:.2f})..({:.2f}, {:.2f}, {:.2f}), holds the origin {}; textures {}/{} (uv "
          "enable {}, blend {:.3f}); cube {}{}",
          probes.empty() ? "cubemap probe: probes nearest the camera: " : " | ", cand.index, m[12], m[13], m[14],
          cand.outside, weight, ProbeColumnLength(m, 0), ProbeColumnLength(m, 1), ProbeColumnLength(m, 2),
          ProbeDeterminant3(m), error, e.ls_to_ws[12], e.ls_to_ws[13], e.ls_to_ws[14], e.parameters[0],
          e.parameters[1], e.parameters[2], e.parameters[3], e.extent_zone[0], e.extent_zone[1], e.extent_zone[2], zone,
          e.box_min[0], e.box_min[1], e.box_min[2], e.box_max[0], e.box_max[1], e.box_max[2], origin ? "yes" : "no",
          e.specular0, e.specular1, e.uv_enable, e.uv_blend,
          describe(has_view(e.specular0) ? set.cubes[e.specular0].first : 0u),
          e.uv_blend != 0.f ? std::format("; second cube {}", describe(has_view(e.specular1) ? set.cubes[e.specular1].first : 0u))
                            : std::string());
    }
    sm.probes_text = std::move(probes);
  }
}

// Once per pipeline layout seen at a cubemap draw: the pass's layouts (logged for the first 4).
// A set-0 layout without the signature is marked here, so later sets of it are tracked.
void ProbeNoteLayout(const CubemapCapture& c, const ThreadState& s) {
  if (g_probe_layout_seen.exchange(c.layout, std::memory_order_relaxed) == c.layout) return;
  std::vector<std::uint64_t> set_layouts;
  std::optional<ProbeSetLayout> set0;
  std::optional<std::pair<std::uint32_t, std::uint32_t>> push;
  bool marked = false;
  {
    auto& layouts = Layouts();
    const std::unique_lock lock(layouts.mutex);
    const auto pipeline = layouts.pipeline_layouts.find(c.layout);
    if (pipeline != layouts.pipeline_layouts.end()) set_layouts = pipeline->second;
    if (!set_layouts.empty()) {
      const auto found = layouts.probe_sets.find(set_layouts[0]);
      if (found != layouts.probe_sets.end()) {
        if (!found->second.cube) {
          found->second.cube = true;
          if (found->second.cube_capacity == 0u) found->second.cube_capacity = kMaxCubeElements;
          marked = true;
        }
        set0 = found->second;
      }
    }
    const auto found_push = layouts.probe_push.find(c.layout);
    if (found_push != layouts.probe_push.end()) push = found_push->second;
  }
  std::uint64_t created_with = 0u;
  {
    auto& t = Probe();
    const std::lock_guard lock(t.mutex);
    const auto found = t.pipeline_layouts.find(c.pipeline);
    if (found != t.pipeline_layouts.end()) created_with = found->second;
    if (marked && c.set0 != 0u && t.sets.count(c.set0) == 0u) {
      const std::uint64_t frame = g_probe_frame.load(std::memory_order_relaxed);
      ProbeEvictLocked(t, frame);
      ProbeSet fresh;
      fresh.layout = set_layouts[0];
      fresh.capacity = set0->cube_capacity;
      fresh.allocated_frame = frame;
      fresh.from_draw = true;
      t.sets[c.set0] = std::move(fresh);
      g_probe_tracked_sets.store(t.sets.size(), std::memory_order_relaxed);
    }
  }
  if (g_probe_layout_logs.fetch_add(1u, std::memory_order_relaxed) >= 4u) return;
  std::string sets_text;
  for (std::size_t i = 0u; i < set_layouts.size(); ++i) {
    sets_text += std::format("{}0x{:X}", i == 0u ? "" : ", ", set_layouts[i]);
  }
  std::string bindings_text = "not recorded (no binding 54 and no array at binding 4)";
  if (set0.has_value()) {
    bindings_text.clear();
    for (const auto& b : set0->bindings) {
      bindings_text += std::format("{}b{} {} x{} stages 0x{:X} flags 0x{:X}", bindings_text.empty() ? "" : ", ", b.binding,
                                   DescriptorTypeName(b.type), b.count, b.stages, b.flags);
    }
  }
  std::string dynamic_text;
  for (const std::uint32_t binding : {52u, 53u, 54u}) {
    const auto index = DynamicIndex(FromOpaque<VkPipelineLayout>(c.layout), 0u, 0u, binding);
    dynamic_text += std::format("{}b{} {}", dynamic_text.empty() ? "" : ", ", binding,
                                index.has_value() ? std::format("#{}", *index) : std::string("-"));
  }
  Log(std::format(
      "cubemap probe: cubemap pass (pixel shader 0x{:08X}) pipeline 0x{:X} (created with layout {}), bound with "
      "pipeline layout 0x{:X}: {} sets ({}), push constants {}; set 0 layout {} (flags 0x{:X}{}; {}): {}; dynamic "
      "offsets in the set-0 bind: {} ({})",
      kCubemapShaderHash, c.pipeline, created_with != 0u ? std::format("0x{:X}", created_with) : std::string("unknown"),
      c.layout, set_layouts.size(), sets_text,
      push.has_value() ? std::format("{} ranges, {} bytes", push->first, push->second) : std::string("unknown"),
      set_layouts.empty() ? std::string("unknown") : std::format("0x{:X}", set_layouts[0]),
      set0.has_value() ? set0->flags : 0u,
      set0.has_value() && (set0->flags & VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT) != 0u
          ? ", update-after-bind pool"
          : "",
      !set0.has_value()      ? "not a probe candidate"
      : set0->cube_at_creation ? "cubemap signature seen at creation"
                               : "marked as the cubemap layout at this draw",
      bindings_text, s.set0_dynamic_total, dynamic_text));
}

// ---- Cubemap aiming (RtPocAim=1): this frame's cubemap pass, for the aim trace's set 3 ----------
struct AimCapture {
  std::uint64_t set = 0u;
  std::uint64_t set_layout = 0u;
  std::array<std::uint32_t, 3> dynamic = {};
  std::uint64_t frame = 0u;  // g_probe_frame (presents so far) when it was recorded
  bool valid = false;        // set 0 of a layout whose only dynamic bindings are b52, b53, b54, with 3 offsets
};
std::mutex g_aim_mutex;
AimCapture g_aim_capture;
std::atomic<bool> g_aim_live{true};
std::atomic<std::uint64_t> g_aim_used{0u};     // aim traces recorded (5-s window)
std::atomic<std::uint64_t> g_aim_missing{0u};  // aiming on, but no capture of this frame (plain trace)

[[nodiscard]] bool AimAtStartup() {
  static const bool on = [] {
    float value = 0.f;
    (void)ReadConfig("RtPocAim", value);
    return value >= 0.5f;
  }();
  return on;
}

[[nodiscard]] bool AimDebugAtStartup() {  // "aim everything" (rt_jobs.flags bit 1)
  static const bool on = [] {
    float value = 0.f;
    (void)ReadConfig("RtPocAimDebug", value);
    return value >= 0.5f;
  }();
  return on;
}

// The cubemap pass's set 0: its set layout, if its dynamic bindings are exactly b52, b53, b54.
[[nodiscard]] std::uint64_t AimSetLayout(std::uint64_t pipeline_layout) {
  auto& layouts = Layouts();
  const std::shared_lock lock(layouts.mutex);
  const auto pipeline = layouts.pipeline_layouts.find(pipeline_layout);
  if (pipeline == layouts.pipeline_layouts.end() || pipeline->second.empty()) return 0u;
  const auto set_layout = layouts.set_layouts.find(pipeline->second[0]);
  if (set_layout == layouts.set_layouts.end() || set_layout->second.size() != 3u) return 0u;
  constexpr std::array<std::uint32_t, 3> kBindings = {52u, 53u, 54u};
  for (std::size_t i = 0u; i < 3u; ++i) {
    if (set_layout->second[i].binding != kBindings[i] || set_layout->second[i].count != 1u) return 0u;
  }
  return pipeline->second[0];
}

// The game's cubemap draw (command_action callback on pixel shader 0x32EC9A05).
void OnCubemapDraw(reshade::api::command_list* cmd_list) {
  if (cmd_list == nullptr) return;
  const std::uint64_t cb = cmd_list->get_native();
  auto& s = StateFor(cb);
  if (AimAtStartup()) {
    AimCapture a;
    a.set = s.set0;
    a.set_layout = s.set0_layout != 0u ? AimSetLayout(s.set0_layout) : 0u;
    a.frame = g_probe_frame.load(std::memory_order_relaxed);
    a.valid = a.set != 0u && a.set_layout != 0u && s.set0_dynamic_total == 3u && s.set0_dynamic_count == 3u;
    for (std::size_t i = 0u; i < 3u; ++i) a.dynamic[i] = s.set0_dynamic[i];
    const std::lock_guard lock(g_aim_mutex);
    g_aim_capture = a;
  }
  if (!CubeProbeLogging()) return;  // the rest is the probe's log only
  CubemapCapture c;
  c.command_buffer = cb;
  c.set0 = s.set0;
  c.layout = s.set0_layout;
  c.pipeline = s.graphics_pipeline;
  c.record_seq = g_probe_seq.fetch_add(1u, std::memory_order_relaxed) + 1u;
  c.record_frame = g_probe_frame.load(std::memory_order_relaxed);
  c.size_key = s.depth_key != 0u ? s.depth_key : s.viewport_key;
  c.in_render_pass = s.depth_key != 0u;
  g_probe_frame_draws.fetch_add(1u, std::memory_order_relaxed);
  std::uint64_t none = 0u;
  g_probe_frame_first_seq.compare_exchange_strong(none, c.record_seq, std::memory_order_relaxed);
  if (c.layout != 0u) ProbeNoteLayout(c, s);
  if (c.set0 != 0u) {
    auto& t = Probe();
    const std::lock_guard lock(t.mutex);
    const auto found = t.sets.find(c.set0);
    if (found != t.sets.end()) found->second.last_draw_frame = c.record_frame;
  }
  if (g_probe_want_sample.exchange(false, std::memory_order_acq_rel)) {
    const std::lock_guard lock(g_probe_sample_mutex);
    ProbeTakeSampleLocked(cmd_list, s, c);
    c.sampled = true;
  }
  if (!s.list) s.list = ListFor(cb);
  if (s.list->cubemaps.size() < 64u) s.list->cubemaps.push_back(c);
}

namespace command_action = renodx::utils::command_action;

struct CubemapDrawCallback {
  template <typename Arguments>
    requires(std::is_same_v<Arguments, command_action::DrawArguments>
             || std::is_same_v<Arguments, command_action::DrawIndexedArguments>)
  [[nodiscard]] command_action::CallbackResult<command_action::CommandContext<Arguments>> operator()(
      command_action::CommandContext<Arguments>& context) const {
    try {
      OnCubemapDraw(context.cmd_list);
    } catch (...) {
    }
    return {};  // the draw runs unchanged
  }
};

// One-off: the member offsets of the IBL structs in a pixel shader's SPIR-V (when it carries
// names), against the std140 layout the probe decodes.
std::atomic<std::uint32_t> g_probe_spirv_logs{0u};
std::atomic<std::uint32_t> g_probe_spirv_shaders{0u};

void ProbeCheckIblSpirv(const void* code, std::size_t size, std::uint64_t pipeline) {
  if (code == nullptr || size < 20u || (size % 4u) != 0u) return;
  const std::string_view text(static_cast<const char*>(code), size);
  if (text.find("S_IBL") == std::string_view::npos) return;
  const auto* words = static_cast<const std::uint32_t*>(code);
  const std::size_t count = size / 4u;
  if (words[0] != 0x07230203u) return;
  struct Expected {
    const char* name;
    std::vector<std::uint32_t> offsets;
  };
  const std::array<Expected, 4> expected = {{
      {"S_IBL", {0u, 128u, 192u, 208u, 224u, 240u, 256u, 260u, 264u, 268u}},
      {"S_IBL_PASS", {0u, 128u, 144u, 160u, 176u, 180u, 184u, 188u}},
      {"S_CLUSTER_INFO",
       {0u, 128u, 192u, 256u, 272u, 276u, 280u, 284u, 288u, 292u, 296u, 300u, 304u, 308u, 312u, 316u}},
      {"S_CLUSTER_LIGHT_SETUP_INFO", {0u, 1520u}},
  }};
  std::unordered_map<std::uint32_t, std::string> names;
  std::unordered_map<std::uint64_t, std::uint32_t> offsets;
  std::unordered_map<std::uint32_t, std::uint32_t> strides;
  std::unordered_map<std::uint32_t, std::vector<std::uint32_t>> structs;
  for (std::size_t i = 5u; i < count;) {
    const std::uint32_t op = words[i] & 0xFFFFu;
    const std::uint32_t length = words[i] >> 16u;
    if (length == 0u || i + length > count) break;
    const std::uint32_t* args = words + i + 1u;
    const std::size_t argc = length - 1u;
    switch (op) {
      case 5u:  // OpName
        if (argc >= 2u) {
          std::string name = SpirvString(args + 1, argc - 1u);
          if (name.rfind("S_", 0) == 0) names[args[0]] = std::move(name);
        }
        break;
      case 71u:  // OpDecorate ArrayStride
        if (argc >= 3u && args[1] == 6u) strides[args[0]] = args[2];
        break;
      case 72u:  // OpMemberDecorate Offset
        if (argc >= 4u && args[2] == 35u) offsets[(static_cast<std::uint64_t>(args[0]) << 32u) | args[1]] = args[3];
        break;
      case 30u:  // OpTypeStruct
        if (argc >= 1u) structs[args[0]] = std::vector<std::uint32_t>(args + 1, args + argc);
        break;
      default:
        break;
    }
    i += length;
  }
  std::string result;
  bool all_match = true;
  bool found_any = false;
  for (const auto& want : expected) {
    for (const auto& [id, name] : names) {
      if (name != want.name || offsets.count(static_cast<std::uint64_t>(id) << 32u) == 0u) continue;
      found_any = true;
      std::string got;
      bool match = true;
      for (std::uint32_t member = 0u; member < want.offsets.size(); ++member) {
        const auto found = offsets.find((static_cast<std::uint64_t>(id) << 32u) | member);
        const std::uint32_t value = found != offsets.end() ? found->second : UINT32_MAX;
        if (value != want.offsets[member]) match = false;
        got += std::format("{}{}", member == 0u ? "" : "/", value == UINT32_MAX ? std::string("?") : std::to_string(value));
      }
      all_match = all_match && match;
      result += std::format("{}{} {}{}", result.empty() ? "" : "; ", name, match ? "matches" : "DIFFERS:", match ? "" : " " + got);
      break;
    }
  }
  for (const auto& [id, name] : names) {
    if (name != "S_IBL_ARRAY") continue;
    const auto members = structs.find(id);
    if (members == structs.end() || members->second.empty()) continue;
    const auto stride = strides.find(members->second[0]);
    if (stride == strides.end()) continue;
    const bool match = stride->second == sizeof(IblEntry);
    all_match = all_match && match;
    found_any = true;
    result += std::format("; S_IBL_ARRAY stride {}{}", stride->second, match ? " matches" : " DIFFERS");
    break;
  }
  if (!found_any) {
    if (g_probe_spirv_shaders.fetch_add(1u, std::memory_order_relaxed) == 0u) {
      Log("cubemap probe: a pixel shader names S_IBL but its SPIR-V has no member offsets to compare");
    }
    return;
  }
  // The first shader with offsets, and up to 3 that differ.
  static std::atomic<bool> logged_first{false};
  if (!logged_first.exchange(true) || (!all_match && g_probe_spirv_logs.fetch_add(1u, std::memory_order_relaxed) < 3u)) {
    Log(std::format("cubemap probe: IBL struct offsets in the SPIR-V of pipeline 0x{:X}'s pixel shader vs the probe's "
                    "std140 layout: {}",
                    pipeline, result));
  }
}

// One-off (device creation): the descriptor-indexing features the game enabled and the GPU's support.
void ProbeLogDeviceFeatures(VkInstance instance, VkPhysicalDevice physical_device,
                            PFN_vkGetInstanceProcAddr get_instance_proc_addr, const VkDeviceCreateInfo* info) {
  struct Features {
    bool runtime_array = false, partially_bound = false, sampled_nonuniform = false, storage_nonuniform = false;
    bool ubo_uab = false, sampled_uab = false, storage_uab = false, unused_pending = false, variable_count = false;
  };
  const auto take = [](Features* f, const auto& s) {
    f->runtime_array |= s.runtimeDescriptorArray != VK_FALSE;
    f->partially_bound |= s.descriptorBindingPartiallyBound != VK_FALSE;
    f->sampled_nonuniform |= s.shaderSampledImageArrayNonUniformIndexing != VK_FALSE;
    f->storage_nonuniform |= s.shaderStorageBufferArrayNonUniformIndexing != VK_FALSE;
    f->ubo_uab |= s.descriptorBindingUniformBufferUpdateAfterBind != VK_FALSE;
    f->sampled_uab |= s.descriptorBindingSampledImageUpdateAfterBind != VK_FALSE;
    f->storage_uab |= s.descriptorBindingStorageBufferUpdateAfterBind != VK_FALSE;
    f->unused_pending |= s.descriptorBindingUpdateUnusedWhilePending != VK_FALSE;
    f->variable_count |= s.descriptorBindingVariableDescriptorCount != VK_FALSE;
  };
  const auto text = [](const Features& f) {
    return std::format(
        "runtimeDescriptorArray {}, descriptorBindingPartiallyBound {}, shaderSampledImageArrayNonUniformIndexing {}, "
        "shaderStorageBufferArrayNonUniformIndexing {}, update after bind: uniform buffers {}, sampled images {}, "
        "storage buffers {}, descriptorBindingUpdateUnusedWhilePending {}, descriptorBindingVariableDescriptorCount {}",
        OnOff(f.runtime_array), OnOff(f.partially_bound), OnOff(f.sampled_nonuniform), OnOff(f.storage_nonuniform),
        OnOff(f.ubo_uab), OnOff(f.sampled_uab), OnOff(f.storage_uab), OnOff(f.unused_pending),
        OnOff(f.variable_count));
  };
  Features enabled;
  bool dynamic_indexing = false, indexing12 = false, extension = false;
  std::string sources;
  if (info != nullptr) {
    if (info->pEnabledFeatures != nullptr) {
      dynamic_indexing = info->pEnabledFeatures->shaderSampledImageArrayDynamicIndexing != VK_FALSE;
    }
    for (auto* p = static_cast<const VkBaseInStructure*>(info->pNext); p != nullptr; p = p->pNext) {
      if (p->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES) {
        const auto& f = *reinterpret_cast<const VkPhysicalDeviceVulkan12Features*>(p);
        take(&enabled, f);
        indexing12 |= f.descriptorIndexing != VK_FALSE;
        sources += sources.empty() ? "Vulkan 1.2 features" : ", Vulkan 1.2 features";
      } else if (p->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES) {
        take(&enabled, *reinterpret_cast<const VkPhysicalDeviceDescriptorIndexingFeatures*>(p));
        sources += sources.empty() ? "descriptor-indexing features" : ", descriptor-indexing features";
      } else if (p->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2) {
        dynamic_indexing |=
            reinterpret_cast<const VkPhysicalDeviceFeatures2*>(p)->features.shaderSampledImageArrayDynamicIndexing
            != VK_FALSE;
      }
    }
    for (std::uint32_t i = 0u; i < info->enabledExtensionCount && info->ppEnabledExtensionNames != nullptr; ++i) {
      const char* name = info->ppEnabledExtensionNames[i];
      if (name != nullptr && std::strcmp(name, VK_EXT_DESCRIPTOR_INDEXING_EXTENSION_NAME) == 0) extension = true;
    }
  }
  std::string supported_text = "not queried";
  std::string limits_text = "not queried";
  if (get_instance_proc_addr != nullptr && physical_device != VK_NULL_HANDLE) {
    auto features2 = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(
        get_instance_proc_addr(instance, "vkGetPhysicalDeviceFeatures2"));
    if (features2 == nullptr) {
      features2 = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(
          get_instance_proc_addr(instance, "vkGetPhysicalDeviceFeatures2KHR"));
    }
    if (features2 != nullptr) {
      VkPhysicalDeviceDescriptorIndexingFeatures indexing = {};
      indexing.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES;
      VkPhysicalDeviceFeatures2 all = {};
      all.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
      all.pNext = &indexing;
      features2(physical_device, &all);
      Features supported;
      take(&supported, indexing);
      supported_text = text(supported);
    }
    auto properties2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
        get_instance_proc_addr(instance, "vkGetPhysicalDeviceProperties2"));
    if (properties2 == nullptr) {
      properties2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
          get_instance_proc_addr(instance, "vkGetPhysicalDeviceProperties2KHR"));
    }
    if (properties2 != nullptr) {
      VkPhysicalDeviceDescriptorIndexingProperties indexing = {};
      indexing.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_PROPERTIES;
      VkPhysicalDeviceProperties2 all = {};
      all.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
      all.pNext = &indexing;
      properties2(physical_device, &all);
      const auto& l = all.properties.limits;
      limits_text = std::format(
          "API {}.{}, per stage: samplers {}, sampled images {}; per set: sampled images {}; bound sets {}; update after "
          "bind: per-stage sampled images {}, per-set sampled images {}, descriptors in all pools {}",
          VK_API_VERSION_MAJOR(all.properties.apiVersion), VK_API_VERSION_MINOR(all.properties.apiVersion),
          l.maxPerStageDescriptorSamplers, l.maxPerStageDescriptorSampledImages, l.maxDescriptorSetSampledImages,
          l.maxBoundDescriptorSets, indexing.maxPerStageDescriptorUpdateAfterBindSampledImages,
          indexing.maxDescriptorSetUpdateAfterBindSampledImages, indexing.maxUpdateAfterBindDescriptorsInAllPools);
    }
  }
  Log(std::format("cubemap probe: device features the game enabled (from {}): {}; shaderSampledImageArrayDynamicIndexing "
                  "{}; descriptorIndexing (1.2) {}; VK_EXT_descriptor_indexing {}",
                  sources.empty() ? std::string("no Vulkan 1.2 or descriptor-indexing struct") : sources, text(enabled),
                  OnOff(dynamic_indexing), OnOff(indexing12), extension ? "enabled" : "not enabled"));
  Log(std::format("cubemap probe: the GPU supports: {}; limits: {}", supported_text, limits_text));
}

// ---- GPU helpers ------------------------------------------------------------------------------
struct GpuBuffer {
  VkBuffer buffer = VK_NULL_HANDLE;
  VkDeviceMemory memory = VK_NULL_HANDLE;
  VkDeviceSize size = 0u;
  VkDeviceAddress address = 0u;
  void* mapped = nullptr;
};

[[nodiscard]] std::optional<std::uint32_t> FindMemoryType(std::uint32_t bits, VkMemoryPropertyFlags wanted) {
  for (std::uint32_t i = 0u; i < g_memory_properties.memoryTypeCount; ++i) {
    if ((bits & (1u << i)) != 0u && (g_memory_properties.memoryTypes[i].propertyFlags & wanted) == wanted) return i;
  }
  return std::nullopt;
}

void DestroyBuffer(VkDevice device, GpuBuffer* b) {
  gpu_crash::ForgetBuffer(b->address);  // GPU crash reporter (test build only)
  if (b->buffer != VK_NULL_HANDLE) g_vk.destroy_buffer(device, b->buffer, nullptr);
  if (b->memory != VK_NULL_HANDLE) g_vk.free_memory(device, b->memory, nullptr);
  *b = {};
}

// prefer_vram (host-visible buffers only; Dec 1 review R2): video memory the CPU can write (DEVICE_LOCAL |
// HOST_VISIBLE | HOST_COHERENT: on the RTX 4060 type 4, heap 0, Resizable BAR on), else the plain host type.
// For small buffers the CPU only WRITES every frame and the GPU reads a lot (the scene's instances, jobs,
// frame words and the ghost alive table): in system RAM (type 2, what host_visible alone picks) every
// reflection ray read them across PCIe. Never read such a buffer on the CPU (uncached, very slow).
// prefer_cached (host-visible buffers the CPU READS; review R1): HOST_CACHED system memory first.
[[nodiscard]] bool CreateGpuBuffer(VkDevice device, VkDeviceSize size, VkBufferUsageFlags usage, bool host_visible,
                                   GpuBuffer* out, const char* what, bool prefer_vram = false,
                                   bool prefer_cached = false) {
  *out = {};
  VkBufferCreateInfo info = {};
  info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  info.size = std::max<VkDeviceSize>(size, 16u);
  info.usage = usage;
  info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  if (g_vk.create_buffer(device, &info, nullptr, &out->buffer) != VK_SUCCESS) {
    Log(std::format("could not create the {} buffer ({:.1f} MB)", what, static_cast<double>(size) / 1048576.0));
    return false;
  }
  VkMemoryRequirements requirements = {};
  g_vk.buffer_requirements(device, out->buffer, &requirements);
  const VkMemoryPropertyFlags wanted = host_visible
                                           ? (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
                                           : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
  std::optional<std::uint32_t> type;
  if (host_visible && prefer_vram) {
    type = FindMemoryType(requirements.memoryTypeBits, wanted | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
  } else if (host_visible && prefer_cached) {
    type = FindMemoryType(requirements.memoryTypeBits, wanted | VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
  }
  if (!type.has_value()) type = FindMemoryType(requirements.memoryTypeBits, wanted);
  if (host_visible && prefer_vram && type.has_value()) {
    const bool vram = (g_memory_properties.memoryTypes[*type].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0u;
    Log(std::format("the {} buffer: memory type {} ({})", what, *type,
                    vram ? "video memory the CPU writes" : "system memory: no device-local host-visible type"));
  }
  if (!type.has_value()) {
    Log(std::format("no memory type for the {} buffer", what));
    DestroyBuffer(device, out);
    return false;
  }
  VkMemoryAllocateFlagsInfo flags = {};
  flags.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
  flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
  VkMemoryAllocateInfo allocate = {};
  allocate.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
  allocate.pNext = (usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) != 0u ? &flags : nullptr;
  allocate.allocationSize = requirements.size;
  allocate.memoryTypeIndex = *type;
  if (g_vk.allocate_memory(device, &allocate, nullptr, &out->memory) != VK_SUCCESS) {
    Log(std::format("could not allocate {:.1f} MB for the {} buffer", static_cast<double>(requirements.size) / 1048576.0,
                    what));
    DestroyBuffer(device, out);
    return false;
  }
  if (g_vk.bind_buffer_memory(device, out->buffer, out->memory, 0u) != VK_SUCCESS) {
    DestroyBuffer(device, out);
    return false;
  }
  out->size = info.size;
  if ((usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) != 0u) {
    VkBufferDeviceAddressInfo address = {};
    address.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
    address.buffer = out->buffer;
    out->address = g_vk.buffer_address(device, &address);
    gpu_crash::NoteBuffer(out->address, out->size, what);  // GPU crash reporter (test build only)
  }
  if (host_visible && g_vk.map_memory(device, out->memory, 0u, VK_WHOLE_SIZE, 0u, &out->mapped) != VK_SUCCESS) {
    DestroyBuffer(device, out);
    return false;
  }
  return true;
}

void Barrier(VkCommandBuffer cb, VkPipelineStageFlags source, VkAccessFlags source_access, VkPipelineStageFlags target,
             VkAccessFlags target_access) {
  VkMemoryBarrier barrier = {};
  barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  barrier.srcAccessMask = source_access;
  barrier.dstAccessMask = target_access;
  g_vk.cmd_barrier(cb, source, target, 0u, 1u, &barrier, 0u, nullptr, 0u, nullptr);
}

// Timestamps: 0 start, 1 bottom-level builds, 2 refit of the moving meshes, 3 top level,
// 4 one ray per pixel without counting, 5 the coverage test (four variants, counting).
constexpr std::uint32_t kTimestamps = 6u;

// Long-lived objects, made at the first capture.
struct DeviceObjects {
  bool ready = false;
  bool failed = false;
  VkSampler sampler = VK_NULL_HANDLE;
  VkDescriptorSetLayout depth_layout = VK_NULL_HANDLE;
  VkDescriptorSetLayout trace_layout = VK_NULL_HANDLE;
  VkPipelineLayout depth_pipeline_layout = VK_NULL_HANDLE;
  VkPipelineLayout trace_pipeline_layout = VK_NULL_HANDLE;
  VkPipeline depth_pipeline = VK_NULL_HANDLE;
  VkPipeline trace_pipeline = VK_NULL_HANDLE;
  VkDescriptorSetLayout instances_layout = VK_NULL_HANDLE;
  VkPipelineLayout instances_pipeline_layout = VK_NULL_HANDLE;
  VkPipeline instances_pipeline = VK_NULL_HANDLE;
  VkDescriptorPool pool = VK_NULL_HANDLE;
  VkDescriptorSet depth_set = VK_NULL_HANDLE;
  VkDescriptorSet trace_set = VK_NULL_HANDLE;
  VkDescriptorSet instances_set = VK_NULL_HANDLE;
  GpuBuffer params;     // host-visible uniform buffer
  GpuBuffer counters;   // device-local storage buffer
  GpuBuffer readback;   // host-visible
  GpuBuffer trace_params;  // host-visible uniform buffer of the trace (the prepare's may still be in use)
  VkQueryPool queries = VK_NULL_HANDLE;
  VkCommandPool command_pool = VK_NULL_HANDLE;
  VkCommandBuffer command_buffer = VK_NULL_HANDLE;
  VkFence fence = VK_NULL_HANDLE;
  std::uint32_t command_family = UINT32_MAX;
  VkImage view_z = VK_NULL_HANDLE;
  VkDeviceMemory view_z_memory = VK_NULL_HANDLE;
  VkImageView view_z_view = VK_NULL_HANDLE;
  std::uint32_t view_z_width = 0u;
  std::uint32_t view_z_height = 0u;
};

DeviceObjects g_objects;
PFN_vkGetDeviceProcAddr g_get_device_proc_addr = nullptr;  // set in OnDeviceCreated (Dec 7 2026)

[[nodiscard]] bool CreatePipeline(VkDevice device, const std::vector<std::uint32_t>& words,
                                  VkPipelineLayout layout, VkPipeline* pipeline) {
  VkShaderModuleCreateInfo module_info = {};
  module_info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
  module_info.codeSize = words.size() * 4u;
  module_info.pCode = words.data();
  VkShaderModule module = VK_NULL_HANDLE;
  if (g_vk.create_shader_module(device, &module_info, nullptr, &module) != VK_SUCCESS) return false;
  VkComputePipelineCreateInfo info = {};
  info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
  info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  info.stage.module = module;
  info.stage.pName = "main";
  info.layout = layout;
  const VkResult result =
      g_vk.create_compute_pipelines(device, pipeline_disk_cache::Get(device, g_get_device_proc_addr), 1u, &info, nullptr, pipeline);
  g_vk.destroy_shader_module(device, module, nullptr);
  if (result == VK_SUCCESS) pipeline_disk_cache::NoteCreated(words.data(), words.size() * 4u);
  return result == VK_SUCCESS;
}

[[nodiscard]] bool CreateSetLayout(VkDevice device, const std::vector<VkDescriptorSetLayoutBinding>& bindings,
                                   VkDescriptorSetLayout* layout, VkPipelineLayout* pipeline_layout) {
  VkDescriptorSetLayoutCreateInfo info = {};
  info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  info.bindingCount = static_cast<std::uint32_t>(bindings.size());
  info.pBindings = bindings.data();
  if (g_vk.create_set_layout(device, &info, nullptr, layout) != VK_SUCCESS) return false;
  VkPipelineLayoutCreateInfo pipeline_info = {};
  pipeline_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  pipeline_info.setLayoutCount = 1u;
  pipeline_info.pSetLayouts = layout;
  return g_vk.create_pipeline_layout(device, &pipeline_info, nullptr, pipeline_layout) == VK_SUCCESS;
}

[[nodiscard]] VkDescriptorSetLayoutBinding Binding(std::uint32_t binding, VkDescriptorType type) {
  VkDescriptorSetLayoutBinding b = {};
  b.binding = binding;
  b.descriptorType = type;
  b.descriptorCount = 1u;
  b.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  return b;
}

// Under g_capture_mutex.
[[nodiscard]] bool EnsureDeviceObjects(VkDevice device) {
  auto& o = g_objects;
  if (o.ready) return true;
  if (o.failed) return false;
  o.failed = true;  // until everything below worked
  VkSamplerCreateInfo sampler = {};
  sampler.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
  sampler.magFilter = VK_FILTER_NEAREST;
  sampler.minFilter = VK_FILTER_NEAREST;
  sampler.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
  sampler.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  sampler.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  sampler.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  if (g_vk.create_sampler(device, &sampler, nullptr, &o.sampler) != VK_SUCCESS) return false;
  if (!CreateSetLayout(device,
                       {Binding(0u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
                        Binding(1u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE), Binding(2u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER)},
                       &o.depth_layout, &o.depth_pipeline_layout)
      || !CreateSetLayout(device,
                          {Binding(0u, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR),
                           Binding(1u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE),
                           Binding(2u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
                           Binding(3u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER),
                           Binding(4u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
                           Binding(5u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)},
                          &o.trace_layout, &o.trace_pipeline_layout)
      || !CreateSetLayout(device,
                          {Binding(0u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER), Binding(1u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)},
                          &o.instances_layout, &o.instances_pipeline_layout)) {
    Log("could not create the descriptor layouts");
    return false;
  }
  if (!CreatePipeline(device, ToWords(__detroit_rt_poc_depth_base), o.depth_pipeline_layout, &o.depth_pipeline)
      || !CreatePipeline(device, ToWords(__detroit_rt_poc_coverage_base), o.trace_pipeline_layout,
                         &o.trace_pipeline)
      || !CreatePipeline(device, ToWords(__detroit_rt_poc_instances_base), o.instances_pipeline_layout,
                         &o.instances_pipeline)) {
    Log("could not create the compute pipelines");
    return false;
  }
  const std::array<VkDescriptorPoolSize, 5> sizes = {{
      {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u},
      {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 2u},
      {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 2u},
      {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 5u},
      {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1u},
  }};
  VkDescriptorPoolCreateInfo pool = {};
  pool.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
  pool.maxSets = 3u;
  pool.poolSizeCount = static_cast<std::uint32_t>(sizes.size());
  pool.pPoolSizes = sizes.data();
  if (g_vk.create_descriptor_pool(device, &pool, nullptr, &o.pool) != VK_SUCCESS) return false;
  const std::array<VkDescriptorSetLayout, 3> layouts = {o.depth_layout, o.trace_layout, o.instances_layout};
  std::array<VkDescriptorSet, 3> sets = {};
  VkDescriptorSetAllocateInfo allocate = {};
  allocate.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
  allocate.descriptorPool = o.pool;
  allocate.descriptorSetCount = 3u;
  allocate.pSetLayouts = layouts.data();
  if (g_vk.allocate_descriptor_sets(device, &allocate, sets.data()) != VK_SUCCESS) return false;
  o.depth_set = sets[0];
  o.trace_set = sets[1];
  o.instances_set = sets[2];
  if (!CreateGpuBuffer(device, 64u, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, true, &o.params, "parameters")
      || !CreateGpuBuffer(device, 128u,
                          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT
                              | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                          false, &o.counters, "counters")
      || !CreateGpuBuffer(device, 128u, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, &o.readback, "readback")
      || !CreateGpuBuffer(device, 64u, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, true, &o.trace_params, "trace parameters")) {
    return false;
  }
  VkQueryPoolCreateInfo queries = {};
  queries.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
  queries.queryType = VK_QUERY_TYPE_TIMESTAMP;
  queries.queryCount = kTimestamps;
  if (g_vk.create_query_pool(device, &queries, nullptr, &o.queries) != VK_SUCCESS) return false;
  VkFenceCreateInfo fence = {};
  fence.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
  if (g_vk.create_fence(device, &fence, nullptr, &o.fence) != VK_SUCCESS) return false;
  o.ready = true;
  o.failed = false;
  return true;
}

// Under g_capture_mutex.
[[nodiscard]] bool EnsureViewZ(VkDevice device, std::uint32_t width, std::uint32_t height) {
  auto& o = g_objects;
  if (o.view_z != VK_NULL_HANDLE && o.view_z_width == width && o.view_z_height == height) return true;
  if (o.view_z_view != VK_NULL_HANDLE) g_vk.destroy_image_view(device, o.view_z_view, nullptr);
  if (o.view_z != VK_NULL_HANDLE) g_vk.destroy_image(device, o.view_z, nullptr);
  if (o.view_z_memory != VK_NULL_HANDLE) g_vk.free_memory(device, o.view_z_memory, nullptr);
  o.view_z_view = VK_NULL_HANDLE;
  o.view_z = VK_NULL_HANDLE;
  o.view_z_memory = VK_NULL_HANDLE;
  VkImageCreateInfo image = {};
  image.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
  image.imageType = VK_IMAGE_TYPE_2D;
  image.format = VK_FORMAT_R32_SFLOAT;
  image.extent = {width, height, 1u};
  image.mipLevels = 1u;
  image.arrayLayers = 1u;
  image.samples = VK_SAMPLE_COUNT_1_BIT;
  image.tiling = VK_IMAGE_TILING_OPTIMAL;
  image.usage = VK_IMAGE_USAGE_STORAGE_BIT;
  image.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
  if (g_vk.create_image(device, &image, nullptr, &o.view_z) != VK_SUCCESS) return false;
  VkMemoryRequirements requirements = {};
  g_vk.image_requirements(device, o.view_z, &requirements);
  const auto type = FindMemoryType(requirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
  VkMemoryAllocateInfo allocate = {};
  allocate.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
  allocate.allocationSize = requirements.size;
  allocate.memoryTypeIndex = type.value_or(0u);
  if (!type.has_value() || g_vk.allocate_memory(device, &allocate, nullptr, &o.view_z_memory) != VK_SUCCESS
      || g_vk.bind_image_memory(device, o.view_z, o.view_z_memory, 0u) != VK_SUCCESS) {
    return false;
  }
  VkImageViewCreateInfo view = {};
  view.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
  view.image = o.view_z;
  view.viewType = VK_IMAGE_VIEW_TYPE_2D;
  view.format = VK_FORMAT_R32_SFLOAT;
  view.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
  if (g_vk.create_image_view(device, &view, nullptr, &o.view_z_view) != VK_SUCCESS) return false;
  o.view_z_width = width;
  o.view_z_height = height;
  return true;
}

// ---- Captures ---------------------------------------------------------------------------------
enum class Stage { kIdle, kRecording, kPending };

// What each instance is, for the culprit list.
struct InstanceInfo {
  std::uint32_t vs_hash = 0u;
  std::uint32_t triangles = 0u;
  std::uint32_t stride = 0u;
  std::uint32_t object = 0u;
  bool cloth = false;
  bool indirect = false;
  std::uint8_t state = 0u;  // the pipeline's StateFlags
  std::uint8_t kind = 0u;   // 0 other, 1 character, 2 cloth (identity), 3 cloth (camera view)
};

struct BuiltCapture {
  GpuBuffer blas_storage;
  GpuBuffer scratch;
  GpuBuffer instances;
  GpuBuffer jobs;
  GpuBuffer tlas_storage;
  GpuBuffer pixels;    // host-visible: per pixel game distance, ray distance, kind, instance
  GpuBuffer culprits;  // host-visible: per instance hits in front / behind
  std::vector<VkAccelerationStructureKHR> blas;
  VkAccelerationStructureKHR tlas = VK_NULL_HANDLE;
  VkQueryPool compacted = VK_NULL_HANDLE;  // compacted size of each bottom-level structure
  std::uint64_t blas_bytes = 0u;
  std::uint32_t dynamic_blas = 0u;         // refit after the build (characters, cloth)
  std::uint64_t dynamic_triangles = 0u;
  std::vector<InstanceInfo> info;
  std::uint32_t width = 0u;
  std::uint32_t height = 0u;
  std::uint64_t submitted_ms = 0u;
  std::string summary;
};

std::mutex g_capture_mutex;
Stage g_stage = Stage::kIdle;
int g_capture_count = 0;
std::uint64_t g_first_gameplay_ms = 0u;
std::uint64_t g_last_capture_ms = 0u;
bool g_depth_done = false;
std::uint32_t g_render_width = 0u;
std::uint32_t g_render_height = 0u;
BuiltCapture g_built;
std::atomic<std::uint32_t> g_prepare_logs = 0u;

void DestroyBuilt(VkDevice device) {
  auto& b = g_built;
  for (auto as : b.blas) {
    if (as != VK_NULL_HANDLE) g_vk.destroy_as(device, as, nullptr);
  }
  b.blas.clear();
  b.blas_bytes = 0u;
  b.dynamic_blas = 0u;
  b.dynamic_triangles = 0u;
  if (b.compacted != VK_NULL_HANDLE && g_vk.destroy_query_pool != nullptr) {
    g_vk.destroy_query_pool(device, b.compacted, nullptr);
  }
  b.compacted = VK_NULL_HANDLE;
  if (b.tlas != VK_NULL_HANDLE) g_vk.destroy_as(device, b.tlas, nullptr);
  b.tlas = VK_NULL_HANDLE;
  DestroyBuffer(device, &b.blas_storage);
  DestroyBuffer(device, &b.scratch);
  DestroyBuffer(device, &b.instances);
  DestroyBuffer(device, &b.jobs);
  DestroyBuffer(device, &b.tlas_storage);
  DestroyBuffer(device, &b.pixels);
  DestroyBuffer(device, &b.culprits);
  b.info.clear();
  b.summary.clear();
}

[[nodiscard]] bool IsCharacter(const DrawRecord& r) { return r.skin_output || r.character_shader; }

[[nodiscard]] std::uint32_t QueueFamilyOf(VkDevice device, VkQueue queue) {
  for (const auto& [family, count] : g_queue_families) {
    for (std::uint32_t index = 0u; index < count; ++index) {
      VkQueue candidate = VK_NULL_HANDLE;
      g_vk.get_device_queue(device, family, index, &candidate);
      if (candidate == queue) return family;
    }
  }
  return UINT32_MAX;
}

struct MeshKey {
  std::uint64_t position_buffer;
  std::uint64_t vertex_offset;
  std::uint64_t index_buffer;
  std::uint64_t index_offset;
  std::uint32_t index_count;
  std::uint32_t stride;
  bool operator==(const MeshKey&) const = default;
};

struct MeshKeyHash {
  std::size_t operator()(const MeshKey& k) const {
    std::uint64_t h = k.position_buffer * 0x9E3779B97F4A7C15ull;
    const auto mix = [&h](std::uint64_t v) { h ^= v + 0x7F4A7C159E3779B9ull + (h << 6u) + (h >> 2u); };
    mix(k.vertex_offset);
    mix(k.index_buffer);
    mix(k.index_offset);
    mix(k.index_count);
    mix(k.stride);
    return static_cast<std::size_t>(h);
  }
};

struct BlasJob {
  VkDeviceAddress index_source = 0u;  // RtPoc=4: the game's indices, copied (clamped) to the geometry's
  std::uint32_t index_source_size = 0u;
  VkBuildAccelerationStructureFlagsKHR flags = 0u;
  bool dynamic = false;  // characters and cloth: built with ALLOW_UPDATE and refit afterwards
  VkAccelerationStructureGeometryKHR geometry = {};
  VkAccelerationStructureBuildRangeInfoKHR range = {};
  VkAccelerationStructureBuildSizesInfoKHR sizes = {};
  VkDeviceSize storage_offset = 0u;
};

// Builds the scene from the capture frame's records and traces the coverage test, on the
// present queue right after the frame's own work. Under g_capture_mutex.
// Returns false when the frame had too few instances (loading): the caller retries soon.
[[nodiscard]] bool RunCapture(VkDevice device, VkQueue queue, std::vector<DrawRecord>&& records) {
  auto& o = g_objects;
  const std::uint64_t main_key = (static_cast<std::uint64_t>(g_render_width) << 32u) | g_render_height;
  std::size_t total = records.size();
  std::size_t main_view = 0u, no_transform = 0u, no_address = 0u, cloth = 0u, empty = 0u;
  std::unordered_map<MeshKey, std::uint32_t, MeshKeyHash> mesh_index;
  std::vector<BlasJob> jobs;
  struct InstanceSource {
    std::uint32_t blas = 0u;
    VkDeviceAddress matrix = 0u;  // 0: identity
    std::uint8_t mask = kMaskNormal;
    bool cpu_transform = false;     // the rows below (cloth with the camera view)
    std::array<float, 12> rows = {};  // 3x4, row-major
  };
  std::vector<InstanceSource> instances;
  std::size_t with_matrix = 0u;
  std::unordered_map<std::uint64_t, VkDeviceAddress> addresses;
  const auto address_of = [&](std::uint64_t buffer, std::uint64_t* size) -> VkDeviceAddress {
    const auto game = FindGameBuffer(buffer);
    if (!game.has_value() || !game->addressable) return 0u;
    *size = game->size;
    const auto found = addresses.find(buffer);
    if (found != addresses.end()) return found->second;
    VkBufferDeviceAddressInfo info = {};
    info.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
    info.buffer = FromOpaque<VkBuffer>(buffer);
    const VkDeviceAddress address = g_vk.buffer_address(device, &info);
    addresses.emplace(buffer, address);
    return address;
  };
  // One frame only: the records drawn with the most common matrices buffer and offset (another
  // frame's draws, recorded before this frame's present, use another part of the matrices ring).
  std::unordered_map<std::uint64_t, std::size_t> frame_keys;
  const auto frame_key = [](const DrawRecord& r) {
    return r.matrix_buffer * 0x9E3779B97F4A7C15ull ^ (r.matrix_base + 0x632BE59BD9B4E019ull);
  };
  for (const auto& r : records) {
    if (r.depth_key == main_key && r.matrix_buffer != 0u) ++frame_keys[frame_key(r)];
  }
  std::uint64_t chosen_frame = 0u;
  std::size_t chosen_count = 0u;
  for (const auto& [key, count] : frame_keys) {
    if (count > chosen_count) {
      chosen_frame = key;
      chosen_count = count;
    }
  }
  std::size_t other_frame = 0u;
  std::vector<InstanceInfo> info;
  std::uint64_t triangles = 0u, instance_triangles = 0u, blas_bytes = 0u, scratch_max = 0u;
  bool capped = false;
  std::size_t no_write_records = 0u, blend_write_records = 0u, characters = 0u, camera_space = 0u,
              camera_with_view = 0u;
  // One instance from a record: its object matrix, or for cloth identity or the camera's view.
  const auto add = [&](const DrawRecord& r, bool use_view, std::uint8_t mask, std::uint8_t kind) -> bool {
    VkDeviceAddress matrix_address = 0u;
    if (r.matrix_buffer != 0u) {
      std::uint64_t matrix_size = 0u;
      const VkDeviceAddress base = address_of(r.matrix_buffer, &matrix_size);
      if (base == 0u || r.matrix_offset_bytes + 64u > matrix_size) {
        ++no_address;
        return false;
      }
      matrix_address = base + r.matrix_offset_bytes;
    }
    const MeshKey key = {r.position_buffer, r.vertex_offset_bytes, r.index_buffer, r.index_offset_bytes,
                         r.index_count, r.vertex_stride};
    auto found = mesh_index.find(key);
    if (found == mesh_index.end()) {
      if (capped || jobs.size() >= kMaxBlasCount) {
        capped = true;
        return false;
      }
      std::uint64_t vertex_size = 0u, index_size_bytes = 0u;
      const VkDeviceAddress vertex_address = address_of(r.position_buffer, &vertex_size);
      const VkDeviceAddress index_address = address_of(r.index_buffer, &index_size_bytes);
      if (vertex_address == 0u || index_address == 0u || r.vertex_offset_bytes >= vertex_size
          || r.index_offset_bytes + static_cast<std::uint64_t>(r.index_count) * r.index_size > index_size_bytes) {
        ++no_address;
        return false;
      }
      const std::uint64_t vertices_left = (vertex_size - r.vertex_offset_bytes) / r.vertex_stride;
      if (vertices_left == 0u) {
        ++no_address;
        return false;
      }
      std::uint64_t max_vertex = vertices_left - 1u;
      if (r.index_size == 2u) max_vertex = std::min<std::uint64_t>(max_vertex, 65535u);
      BlasJob job;
      job.geometry.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
      job.geometry.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
      job.geometry.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
      auto& t = job.geometry.geometry.triangles;
      t.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
      t.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
      t.vertexData.deviceAddress = vertex_address + r.vertex_offset_bytes;
      t.vertexStride = r.vertex_stride;
      t.maxVertex = static_cast<std::uint32_t>(max_vertex);
      t.indexType = r.index_size == 2u ? VK_INDEX_TYPE_UINT16 : VK_INDEX_TYPE_UINT32;
      t.indexData.deviceAddress = index_address + r.index_offset_bytes;
      job.range.primitiveCount = r.index_count / 3u;
      VkAccelerationStructureBuildGeometryInfoKHR build = {};
      build.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
      build.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
      job.dynamic = IsCharacter(r) || r.matrix_buffer == 0u;
      job.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR
                  | VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR
                  | (job.dynamic ? VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR : 0u);
      build.flags = job.flags;
      build.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
      build.geometryCount = 1u;
      build.pGeometries = &job.geometry;
      job.sizes.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
      g_vk.as_sizes(device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &build, &job.range.primitiveCount,
                    &job.sizes);
      if (blas_bytes + AlignUp(job.sizes.accelerationStructureSize, kAsAlignment) > kMaxBlasBytes) {
        capped = true;
        return false;
      }
      job.storage_offset = blas_bytes;
      blas_bytes += AlignUp(job.sizes.accelerationStructureSize, kAsAlignment);
      scratch_max = std::max<std::uint64_t>(scratch_max, AlignUp(job.sizes.buildScratchSize, kAsAlignment));
      if (job.dynamic) {
        scratch_max = std::max<std::uint64_t>(scratch_max, AlignUp(job.sizes.updateScratchSize, kAsAlignment));
      }
      triangles += job.range.primitiveCount;
      found = mesh_index.emplace(key, static_cast<std::uint32_t>(jobs.size())).first;
      jobs.push_back(job);
    }
    if (r.cloth) ++cloth;
    if (matrix_address != 0u || use_view) ++with_matrix;
    instance_triangles += r.index_count / 3u;
    InstanceSource source;
    source.blas = found->second;
    source.matrix = matrix_address;
    source.mask = mask;
    if (use_view) {
      source.cpu_transform = true;
      for (std::size_t row = 0u; row < 3u; ++row) {
        for (std::size_t column = 0u; column < 4u; ++column) source.rows[row * 4u + column] = r.view[column * 4u + row];
      }
    }
    instances.push_back(source);
    info.push_back(
        {r.vs_hash, r.index_count / 3u, r.vertex_stride, r.object_index, r.cloth, r.indirect, r.state, kind});
    return true;
  };
  for (const auto& r : records) {
    if (r.depth_key != main_key) continue;
    ++main_view;
    if (r.matrix_buffer != 0u && frame_key(r) != chosen_frame) {
      ++other_frame;
      continue;
    }
    if (!r.has_transform) {
      ++no_transform;
      continue;
    }
    if (r.index_count < 3u || r.vertex_stride < 12u) {
      ++empty;
      continue;
    }
    const bool no_write = (r.state & kStateNoDepthWrite) != 0u && (r.state & kStateDepthEqual) == 0u;
    const bool blend_write = !no_write && (r.state & kStateBlend) != 0u;
    if (no_write) ++no_write_records;
    if (blend_write) ++blend_write_records;
    if (IsCharacter(r)) ++characters;
    if (r.matrix_buffer != 0u) {
      (void)add(r, false, no_write ? kMaskNoWrite : (blend_write ? kMaskBlendWrite : kMaskNormal),
                IsCharacter(r) ? 1u : 0u);
      continue;
    }
    // Cloth (camera space): identity as before, and the camera's view.
    ++camera_space;
    const std::uint8_t identity_mask = no_write ? kMaskClothIdentityNoWrite : kMaskClothIdentity;
    const std::uint8_t view_mask = no_write ? kMaskClothViewNoWrite : kMaskClothView;
    if (!r.has_view) {
      (void)add(r, false, static_cast<std::uint8_t>(identity_mask | view_mask), 2u);
      continue;
    }
    ++camera_with_view;
    (void)add(r, false, identity_mask, 2u);
    (void)add(r, true, view_mask, 3u);
  }
  // Read again at present: the per-draw entries (test 7: never changed) and the position slots
  // (is a slot pointed at another buffer after the draw was recorded?).
  std::size_t reread = 0u, reread_failed = 0u, changed = 0u, slots_checked = 0u, slots_changed = 0u,
              character_slots = 0u, character_slots_changed = 0u;
  std::string changes;
  for (const auto& r : records) {
    if (r.depth_key != main_key || r.entry.buffer == 0u) continue;
    if (r.matrix_buffer != 0u && frame_key(r) != chosen_frame) continue;
    Indices now;
    if (embedded::ReadPersistentlyMappedBufferRange(Opaque(device), r.entry.buffer, r.entry.offset, kEntrySize,
                                                    now.v)) {
      ++reread;
      if (std::memcmp(now.v, r.indices.v, sizeof(now.v)) != 0) ++changed;
    } else {
      ++reread_failed;
    }
    bool fallback = false;
    const auto slot = FindSlot(r.set1, r.indices.position_slot(), &fallback);
    if (!slot.has_value()) continue;
    ++slots_checked;
    const bool character = IsCharacter(r);
    if (character) ++character_slots;
    if (slot->buffer == r.slot_buffer && slot->offset == r.slot_offset) continue;
    ++slots_changed;
    if (character) ++character_slots_changed;
    if (slots_changed <= 3u) {
      changes += std::format("{}{}slot {}: 0x{:X} +{} -> 0x{:X} +{}", slots_changed == 1u ? "" : "; ",
                             character ? "character " : "", r.indices.position_slot(), r.slot_buffer, r.slot_offset,
                             slot->buffer, slot->offset);
    }
  }
  Log(std::format("capture {} read again at present: per-draw entries {} read ({} failed), {} changed; position slots "
                  "{} resolved, {} now point elsewhere (characters {} of {}){}{}",
                  g_capture_count, reread, reread_failed, changed, slots_checked, slots_changed,
                  character_slots_changed, character_slots, changes.empty() ? "" : "; e.g. ", changes));
  std::string head = std::format(
      "capture {}: {} records ({} in the main view {}x{}: {} from another frame ({} frame keys), {} without a "
      "transform, {} without device addresses, {} empty{}); {} instances ({} with the object's matrix, {} cloth with "
      "identity), {:.2f} M triangles drawn; {} distinct meshes, {:.2f} M triangles",
      g_capture_count, total, main_view, g_render_width, g_render_height, other_frame, frame_keys.size(),
      no_transform, no_address, empty, capped ? ", CAPPED" : "", instances.size(), with_matrix, cloth,
      static_cast<double>(instance_triangles) / 1e6, jobs.size(), static_cast<double>(triangles) / 1e6);
  head += std::format(
      "; no-depth-write records {} (left out of A and C), blended with depth writes {} (kept), cloth records {} ({} "
      "with the camera view, {} without), character records {}",
      no_write_records, blend_write_records, camera_space, camera_with_view, camera_space - camera_with_view,
      characters);
  if (instances.size() < kMinInstances) {
    Log(head + std::format("; fewer than {} instances (loading or a transitional frame): skipped, retried in 3 s",
                           kMinInstances));
    return false;
  }
  if (jobs.empty() || instances.empty()) {
    Log(head + "; nothing to build");
    return true;
  }

  // Top-level sizes first, so the shared scratch buffer fits both kinds of build.
  VkAccelerationStructureGeometryKHR tlas_geometry = {};
  tlas_geometry.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
  tlas_geometry.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
  tlas_geometry.geometry.instances.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
  VkAccelerationStructureBuildGeometryInfoKHR tlas_build = {};
  tlas_build.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
  tlas_build.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
  tlas_build.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
  tlas_build.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
  tlas_build.geometryCount = 1u;
  tlas_build.pGeometries = &tlas_geometry;
  const std::uint32_t instance_count = static_cast<std::uint32_t>(instances.size());
  VkAccelerationStructureBuildSizesInfoKHR tlas_sizes = {};
  tlas_sizes.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
  g_vk.as_sizes(device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &tlas_build, &instance_count, &tlas_sizes);

  // Resources.
  auto& b = g_built;
  scratch_max = std::max<std::uint64_t>(scratch_max, AlignUp(tlas_sizes.buildScratchSize, kAsAlignment));
  const std::uint64_t scratch_bytes =
      std::max<std::uint64_t>(scratch_max, std::min<std::uint64_t>(kScratchBatchBytes, AlignUp(scratch_max * 4u, kAsAlignment)));
  const VkBufferUsageFlags as_storage =
      VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
  const VkBufferUsageFlags scratch_usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
  if (!CreateGpuBuffer(device, blas_bytes, as_storage, false, &b.blas_storage, "BLAS storage")
      || !CreateGpuBuffer(device, scratch_bytes + kAsAlignment, scratch_usage, false, &b.scratch, "scratch")
      || !CreateGpuBuffer(device, instances.size() * sizeof(VkAccelerationStructureInstanceKHR),
                          VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR
                              | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                          true, &b.instances, "instances")
      || !CreateGpuBuffer(device, 16u + instances.size() * 16u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, &b.jobs,
                          "transform jobs")
      || !CreateGpuBuffer(device, static_cast<VkDeviceSize>(g_render_width) * g_render_height * 16u,
                          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, &b.pixels, "pixels")
      || !CreateGpuBuffer(device, instances.size() * 8u,
                          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, &b.culprits,
                          "culprits")) {
    DestroyBuilt(device);
    Log(head + "; resources failed");
    return true;
  }
  b.info = std::move(info);
  b.width = g_render_width;
  b.height = g_render_height;
  {
    // The trace's own copy of the parameters, with the instance count.
    std::array<float, 16> params = {};
    std::memcpy(params.data(), o.params.mapped, sizeof(params));
    params[12] = static_cast<float>(instances.size());
    std::memcpy(o.trace_params.mapped, params.data(), sizeof(params));
  }
  b.blas.assign(jobs.size(), VK_NULL_HANDLE);
  std::vector<VkDeviceAddress> blas_addresses(jobs.size(), 0u);
  for (std::size_t i = 0u; i < jobs.size(); ++i) {
    VkAccelerationStructureCreateInfoKHR info = {};
    info.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
    info.buffer = b.blas_storage.buffer;
    info.offset = jobs[i].storage_offset;
    info.size = jobs[i].sizes.accelerationStructureSize;
    info.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    if (g_vk.create_as(device, &info, nullptr, &b.blas[i]) != VK_SUCCESS) {
      DestroyBuilt(device);
      Log(head + "; creating a bottom-level structure failed");
      return true;
    }
    VkAccelerationStructureDeviceAddressInfoKHR address = {};
    address.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR;
    address.accelerationStructure = b.blas[i];
    blas_addresses[i] = g_vk.as_address(device, &address);
  }
  {
    VkQueryPoolCreateInfo compacted = {};
    compacted.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    compacted.queryType = VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR;
    compacted.queryCount = static_cast<std::uint32_t>(jobs.size());
    if (g_vk.cmd_write_as_properties == nullptr
        || g_vk.create_query_pool(device, &compacted, nullptr, &b.compacted) != VK_SUCCESS) {
      b.compacted = VK_NULL_HANDLE;  // measured only when it works
    }
  }
  b.blas_bytes = blas_bytes;
  // Scratch addresses must be multiples of 128 (minAccelerationStructureScratchOffsetAlignment).
  const VkDeviceAddress scratch_base = AlignUp(b.scratch.address, kAsAlignment);
  // Instances: identity transforms here; the instances shader writes each object's
  // _mModelView (read from the game's matrices on the GPU) over them before the top-level build.
  auto* instance_data = static_cast<VkAccelerationStructureInstanceKHR*>(b.instances.mapped);
  auto* job_data = static_cast<std::uint8_t*>(b.jobs.mapped);
  const std::uint32_t job_count = static_cast<std::uint32_t>(instances.size());
  std::memset(job_data, 0, 16u);
  std::memcpy(job_data, &job_count, sizeof(job_count));
  for (std::size_t i = 0u; i < instances.size(); ++i) {
    VkAccelerationStructureInstanceKHR instance = {};
    if (instances[i].cpu_transform) {
      for (std::size_t row = 0u; row < 3u; ++row) {
        for (std::size_t column = 0u; column < 4u; ++column) {
          instance.transform.matrix[row][column] = instances[i].rows[row * 4u + column];
        }
      }
    } else {
      instance.transform.matrix[0][0] = 1.f;
      instance.transform.matrix[1][1] = 1.f;
      instance.transform.matrix[2][2] = 1.f;
    }
    instance.instanceCustomIndex = static_cast<std::uint32_t>(i & 0xFFFFFFu);
    instance.mask = instances[i].mask;
    instance.instanceShaderBindingTableRecordOffset = 0u;
    instance.flags = 0u;  // facing culling allowed (Dec 5 2026; only RTAO's rays ask for it, see detroit_ao_rt AoRayFlags)
    instance.accelerationStructureReference = blas_addresses[instances[i].blas];
    instance_data[i] = instance;
    const std::uint64_t matrix = instances[i].matrix;
    const std::uint32_t target = static_cast<std::uint32_t>(i);
    const std::uint32_t flags = 0u;
    std::memcpy(job_data + 16u + i * 16u, &matrix, 8u);
    std::memcpy(job_data + 16u + i * 16u + 8u, &target, 4u);
    std::memcpy(job_data + 16u + i * 16u + 12u, &flags, 4u);
  }
  {
    VkDescriptorBufferInfo jobs_info = {b.jobs.buffer, 0u, b.jobs.size};
    VkDescriptorBufferInfo instances_info = {b.instances.buffer, 0u, b.instances.size};
    std::array<VkWriteDescriptorSet, 2> writes = {};
    for (std::uint32_t i = 0u; i < 2u; ++i) {
      writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      writes[i].dstSet = o.instances_set;
      writes[i].dstBinding = i;
      writes[i].descriptorCount = 1u;
      writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    }
    writes[0].pBufferInfo = &jobs_info;
    writes[1].pBufferInfo = &instances_info;
    g_vk.update_descriptor_sets(device, 2u, writes.data(), 0u, nullptr);
  }
  tlas_geometry.geometry.instances.data.deviceAddress = b.instances.address;
  if (!CreateGpuBuffer(device, tlas_sizes.accelerationStructureSize, as_storage, false, &b.tlas_storage,
                       "TLAS storage")) {
    DestroyBuilt(device);
    Log(head + "; top-level resources failed");
    return true;
  }
  VkAccelerationStructureCreateInfoKHR tlas_info = {};
  tlas_info.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
  tlas_info.buffer = b.tlas_storage.buffer;
  tlas_info.size = tlas_sizes.accelerationStructureSize;
  tlas_info.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
  if (g_vk.create_as(device, &tlas_info, nullptr, &b.tlas) != VK_SUCCESS) {
    DestroyBuilt(device);
    Log(head + "; creating the top-level structure failed");
    return true;
  }

  // Descriptors for the trace.
  VkWriteDescriptorSetAccelerationStructureKHR as_write = {};
  as_write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR;
  as_write.accelerationStructureCount = 1u;
  as_write.pAccelerationStructures = &b.tlas;
  VkDescriptorImageInfo view_z = {VK_NULL_HANDLE, o.view_z_view, VK_IMAGE_LAYOUT_GENERAL};
  VkDescriptorBufferInfo counters = {o.counters.buffer, 0u, o.counters.size};
  VkDescriptorBufferInfo params = {o.trace_params.buffer, 0u, o.trace_params.size};
  VkDescriptorBufferInfo pixels = {b.pixels.buffer, 0u, b.pixels.size};
  VkDescriptorBufferInfo culprits = {b.culprits.buffer, 0u, b.culprits.size};
  std::array<VkWriteDescriptorSet, 6> writes = {};
  for (std::uint32_t i = 0u; i < 6u; ++i) {
    writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[i].dstSet = o.trace_set;
    writes[i].dstBinding = i;
    writes[i].descriptorCount = 1u;
  }
  writes[0].descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
  writes[0].pNext = &as_write;
  writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
  writes[1].pImageInfo = &view_z;
  writes[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  writes[2].pBufferInfo = &counters;
  writes[3].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
  writes[3].pBufferInfo = &params;
  writes[4].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  writes[4].pBufferInfo = &pixels;
  writes[5].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  writes[5].pBufferInfo = &culprits;
  g_vk.update_descriptor_sets(device, static_cast<std::uint32_t>(writes.size()), writes.data(), 0u, nullptr);

  // Command buffer on the present queue's family.
  const std::uint32_t family = QueueFamilyOf(device, queue);
  if (family == UINT32_MAX) {
    DestroyBuilt(device);
    Log(head + "; the present queue's family was not found");
    return true;
  }
  if (o.command_pool == VK_NULL_HANDLE || o.command_family != family) {
    VkCommandPoolCreateInfo pool = {};
    pool.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pool.queueFamilyIndex = family;
    if (g_vk.create_command_pool(device, &pool, nullptr, &o.command_pool) != VK_SUCCESS) {
      DestroyBuilt(device);
      Log(head + "; command pool failed");
      return true;
    }
    VkCommandBufferAllocateInfo allocate = {};
    allocate.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    allocate.commandPool = o.command_pool;
    allocate.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocate.commandBufferCount = 1u;
    if (g_set_loader_data == nullptr
        || g_vk.allocate_command_buffers(device, &allocate, &o.command_buffer) != VK_SUCCESS) {
      DestroyBuilt(device);
      Log(head + "; command buffer failed (or no loader callback)");
      return true;
    }
    // As the loader does for the game's own command buffers (without this, ReShade's
    // functions cannot find the command buffer's device: test 4 crashed there).
    if (g_set_loader_data(device, o.command_buffer) != VK_SUCCESS) {
      DestroyBuilt(device);
      o.command_buffer = VK_NULL_HANDLE;
      Log(head + "; the loader's data could not be written into the command buffer");
      return true;
    }
    o.command_family = family;
  }
  g_vk.reset_command_pool(device, o.command_pool, 0u);
  VkCommandBufferBeginInfo begin = {};
  begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  VkCommandBuffer cb = o.command_buffer;
  if (g_vk.begin_command_buffer(cb, &begin) != VK_SUCCESS) {
    DestroyBuilt(device);
    Log(head + "; begin failed");
    return true;
  }
  g_vk.cmd_reset_query_pool(cb, o.queries, 0u, kTimestamps);
  if (b.compacted != VK_NULL_HANDLE) {
    g_vk.cmd_reset_query_pool(cb, b.compacted, 0u, static_cast<std::uint32_t>(jobs.size()));
  }
  // The frame's work (positions, skinning, the depth conversion at the TAA prepare) is done.
  Barrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_WRITE_BIT,
          VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
          VK_ACCESS_MEMORY_READ_BIT);
  g_vk.cmd_timestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, o.queries, 0u);
  // Bottom-level builds, in batches that share the scratch buffer.
  std::vector<VkAccelerationStructureBuildGeometryInfoKHR> infos;
  std::vector<const VkAccelerationStructureBuildRangeInfoKHR*> ranges;
  std::uint64_t scratch_used = 0u;
  std::uint32_t batches = 0u;
  const auto flush = [&]() {
    if (infos.empty()) return;
    g_vk.cmd_build_as(cb, static_cast<std::uint32_t>(infos.size()), infos.data(), ranges.data());
    Barrier(cb, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
            VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
            VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
            VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR);
    infos.clear();
    ranges.clear();
    scratch_used = 0u;
    ++batches;
  };
  infos.reserve(jobs.size());
  ranges.reserve(jobs.size());
  for (std::size_t i = 0u; i < jobs.size(); ++i) {
    const std::uint64_t need = AlignUp(jobs[i].sizes.buildScratchSize, kAsAlignment);
    if (scratch_used + need > scratch_bytes) flush();
    VkAccelerationStructureBuildGeometryInfoKHR build = {};
    build.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    build.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    build.flags = jobs[i].flags;
    build.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    build.dstAccelerationStructure = b.blas[i];
    build.geometryCount = 1u;
    build.pGeometries = &jobs[i].geometry;
    build.scratchData.deviceAddress = scratch_base + scratch_used;
    scratch_used += need;
    infos.push_back(build);
    ranges.push_back(&jobs[i].range);
  }
  flush();
  g_vk.cmd_timestamp(cb, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, o.queries, 1u);
  // Refit of the moving meshes in place, as a real feature would do every frame (same positions
  // here, so the result is unchanged; this measures its cost).
  for (std::size_t i = 0u; i < jobs.size(); ++i) {
    if (!jobs[i].dynamic) continue;
    const std::uint64_t need = AlignUp(jobs[i].sizes.updateScratchSize, kAsAlignment);
    if (scratch_used + need > scratch_bytes) flush();
    VkAccelerationStructureBuildGeometryInfoKHR build = {};
    build.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    build.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    build.flags = jobs[i].flags;
    build.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR;
    build.srcAccelerationStructure = b.blas[i];
    build.dstAccelerationStructure = b.blas[i];
    build.geometryCount = 1u;
    build.pGeometries = &jobs[i].geometry;
    build.scratchData.deviceAddress = scratch_base + scratch_used;
    scratch_used += need;
    infos.push_back(build);
    ranges.push_back(&jobs[i].range);
    ++b.dynamic_blas;
    b.dynamic_triangles += jobs[i].range.primitiveCount;
  }
  flush();
  g_vk.cmd_timestamp(cb, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, o.queries, 2u);
  if (b.compacted != VK_NULL_HANDLE) {
    g_vk.cmd_write_as_properties(cb, static_cast<std::uint32_t>(b.blas.size()), b.blas.data(),
                                 VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR, b.compacted, 0u);
  }
  // Transforms from the game's matrices (written by this frame), then the top-level build reads them.
  g_vk.cmd_bind_pipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, o.instances_pipeline);
  g_vk.cmd_bind_sets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, o.instances_pipeline_layout, 0u, 1u, &o.instances_set, 0u,
                     nullptr);
  g_vk.cmd_dispatch(cb, (job_count + 63u) / 64u, 1u, 1u);
  Barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
          VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
          VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR);
  // Top level.
  tlas_build.dstAccelerationStructure = b.tlas;
  tlas_build.scratchData.deviceAddress = scratch_base;
  VkAccelerationStructureBuildRangeInfoKHR tlas_range = {};
  tlas_range.primitiveCount = instance_count;
  const VkAccelerationStructureBuildRangeInfoKHR* tlas_ranges = &tlas_range;
  g_vk.cmd_build_as(cb, 1u, &tlas_build, &tlas_ranges);
  g_vk.cmd_timestamp(cb, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, o.queries, 3u);
  // One ray per pixel without counting (counts[31] = 1 tells the shader), for a clean trace time.
  g_vk.cmd_fill_buffer(cb, o.counters.buffer, 0u, VK_WHOLE_SIZE, 0u);
  g_vk.cmd_fill_buffer(cb, b.culprits.buffer, 0u, VK_WHOLE_SIZE, 0u);
  Barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
          VK_ACCESS_TRANSFER_WRITE_BIT);
  g_vk.cmd_fill_buffer(cb, o.counters.buffer, 124u, 4u, 1u);
  Barrier(cb, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR | VK_PIPELINE_STAGE_TRANSFER_BIT,
          VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR | VK_ACCESS_TRANSFER_WRITE_BIT,
          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
          VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
  g_vk.cmd_bind_pipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, o.trace_pipeline);
  g_vk.cmd_bind_sets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, o.trace_pipeline_layout, 0u, 1u, &o.trace_set, 0u, nullptr);
  g_vk.cmd_dispatch(cb, (g_render_width + 7u) / 8u, (g_render_height + 7u) / 8u, 1u);
  g_vk.cmd_timestamp(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, o.queries, 4u);
  // The coverage test (four variants, counting).
  Barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
          VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
  g_vk.cmd_fill_buffer(cb, o.counters.buffer, 0u, VK_WHOLE_SIZE, 0u);
  Barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
          VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
          VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
  g_vk.cmd_dispatch(cb, (g_render_width + 7u) / 8u, (g_render_height + 7u) / 8u, 1u);
  Barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
          VK_ACCESS_TRANSFER_READ_BIT);
  VkBufferCopy copy = {0u, 0u, 128u};
  g_vk.cmd_copy_buffer(cb, o.counters.buffer, o.readback.buffer, 1u, &copy);
  g_vk.cmd_timestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, o.queries, 5u);
  Barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
          VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT,
          VK_ACCESS_HOST_READ_BIT);
  if (g_vk.end_command_buffer(cb) != VK_SUCCESS) {
    DestroyBuilt(device);
    Log(head + "; end failed");
    return true;
  }
  g_vk.reset_fences(device, 1u, &o.fence);
  VkSubmitInfo submit = {};
  submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  submit.commandBufferCount = 1u;
  submit.pCommandBuffers = &cb;
  const VkResult submitted = g_vk.queue_submit(queue, 1u, &submit, o.fence);
  if (submitted != VK_SUCCESS) {
    DestroyBuilt(device);
    Log(head + std::format("; submit failed ({})", static_cast<int>(submitted)));
    return true;
  }
  b.submitted_ms = NowMs();
  b.summary = head + std::format("; {} build batches, BLAS {:.1f} MB before compaction, scratch {:.1f} MB, TLAS {:.2f} MB",
                                 batches, static_cast<double>(blas_bytes) / 1048576.0,
                                 static_cast<double>(b.scratch.size) / 1048576.0,
                                 static_cast<double>(tlas_sizes.accelerationStructureSize) / 1048576.0);
  g_stage = Stage::kPending;
  return true;
}

// The instances hit most often in front of (and behind) the game's surface. Under g_capture_mutex,
// after the capture's fence.
void LogCulprits() {
  const auto& b = g_built;
  const std::size_t count = b.info.size();
  if (count == 0u || b.culprits.mapped == nullptr || b.instances.mapped == nullptr) return;
  const auto* hits = static_cast<const std::uint32_t*>(b.culprits.mapped);
  const auto* instances = static_cast<const VkAccelerationStructureInstanceKHR*>(b.instances.mapped);
  for (int side = 0; side < 2; ++side) {
    std::vector<std::pair<std::uint32_t, std::uint32_t>> ranked;  // (hits, instance)
    for (std::size_t i = 0u; i < count; ++i) {
      const std::uint32_t n = hits[side * count + i];
      if (n != 0u) ranked.emplace_back(n, static_cast<std::uint32_t>(i));
    }
    std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b2) { return a.first > b2.first; });
    std::string text;
    for (std::size_t k = 0u; k < ranked.size() && k < (side == 0 ? 8u : 5u); ++k) {
      const auto i = ranked[k].second;
      const auto& m = instances[i].transform.matrix;
      const float scale = std::sqrt(m[0][0] * m[0][0] + m[1][0] * m[1][0] + m[2][0] * m[2][0]);
      const auto& n = b.info[i];
      std::string flags;
      if ((n.state & kStateKnown) == 0u) flags += ", state unknown";
      if ((n.state & kStateBlend) != 0u) flags += ", blend";
      if ((n.state & kStateNoDepthWrite) != 0u) flags += ", no depth write";
      if ((n.state & kStateDepthEqual) != 0u) flags += ", depth equal";
      constexpr std::array<const char*, 4> kKinds = {"", ", character", ", cloth (identity)",
                                                     ", cloth (camera view)"};
      flags += kKinds[std::min<std::size_t>(n.kind, 3u)];
      text += std::format(
          "{}#{} {} px: vs 0x{:08X}, {} triangles, stride {}{}{}{}, object {}, at ({:.1f}, {:.1f}, {:.1f}) scale {:.2f}",
          k == 0u ? "" : "; ", i, ranked[k].first, n.vs_hash, n.triangles, n.stride, n.cloth ? ", cloth" : "",
          n.indirect ? ", indirect" : "", flags, n.object, m[0][3], m[1][3], m[2][3], scale);
    }
    Log(std::format("capture {} objects hit most by variant-A rays {} the game's surface: {}", g_capture_count,
                    side == 0 ? "in front of" : "behind",
                    text.empty() ? std::string("none") : text));
  }
}

// game distance | ray distance | match map, side by side, as a 24-bit BMP next to the game.
void WriteCapturePicture() {
  const auto& b = g_built;
  if (b.pixels.mapped == nullptr || b.width == 0u || b.height == 0u) return;
  struct Pixel {
    float game_z;
    float ray_z;
    std::uint32_t kind;
    std::uint32_t instance;
  };
  const auto* pixels = static_cast<const Pixel*>(b.pixels.mapped);
  const std::uint32_t width = b.width * 3u;
  const std::uint32_t height = b.height;
  const std::uint32_t row_bytes = (width * 3u + 3u) & ~3u;
  std::vector<std::uint8_t> file(54u + static_cast<std::size_t>(row_bytes) * height, 0u);
  const auto put32 = [&file](std::size_t at, std::uint32_t v) { std::memcpy(file.data() + at, &v, 4u); };
  const auto put16 = [&file](std::size_t at, std::uint16_t v) { std::memcpy(file.data() + at, &v, 2u); };
  file[0] = 'B';
  file[1] = 'M';
  put32(2u, static_cast<std::uint32_t>(file.size()));
  put32(10u, 54u);
  put32(14u, 40u);
  put32(18u, width);
  put32(22u, static_cast<std::uint32_t>(-static_cast<std::int32_t>(height)));  // top-down rows
  put16(26u, 1u);
  put16(28u, 24u);
  put32(34u, static_cast<std::uint32_t>(row_bytes * height));
  const auto gray = [](float z) -> std::uint8_t {
    if (!(z > 0.f)) return 0u;
    const float v = std::log2(1.f + z) / std::log2(1.f + 200.f);
    return static_cast<std::uint8_t>(255.f * std::clamp(1.f - v, 0.f, 1.f));
  };
  // B, G, R per kind: within 1% green, within 5% yellow-green, nearer red, farther blue, no hit magenta,
  // sky dark grey, sky with a hit orange.
  constexpr std::array<std::array<std::uint8_t, 3>, 7> kColors = {{
      {0u, 190u, 0u}, {0u, 200u, 150u}, {0u, 0u, 230u}, {255u, 90u, 0u}, {255u, 0u, 255u}, {60u, 60u, 60u},
      {0u, 140u, 255u}}};
  for (std::uint32_t y = 0u; y < height; ++y) {
    std::uint8_t* row = file.data() + 54u + static_cast<std::size_t>(y) * row_bytes;
    for (std::uint32_t x = 0u; x < b.width; ++x) {
      const Pixel& p = pixels[static_cast<std::size_t>(y) * b.width + x];
      const std::uint8_t g = gray(p.game_z);
      const std::uint8_t r = gray(p.ray_z);
      std::uint8_t* a = row + static_cast<std::size_t>(x) * 3u;
      std::uint8_t* c2 = row + static_cast<std::size_t>(b.width + x) * 3u;
      std::uint8_t* d = row + static_cast<std::size_t>(2u * b.width + x) * 3u;
      if (p.game_z > 0.f) {
        a[0] = a[1] = a[2] = g;
      } else {
        a[0] = 90u;  // sky: dark blue
      }
      c2[0] = c2[1] = c2[2] = r;
      const auto& color = kColors[std::min<std::uint32_t>(p.kind, 6u)];
      d[0] = color[0];
      d[1] = color[1];
      d[2] = color[2];
    }
  }
  wchar_t exe[MAX_PATH] = {};
  if (GetModuleFileNameW(nullptr, exe, MAX_PATH) == 0u) return;
  std::wstring path(exe);
  const auto slash = path.find_last_of(L"\\/");
  if (slash == std::wstring::npos) return;
  path.resize(slash + 1u);
  path += std::format(L"rt-poc-capture-{}.bmp", g_capture_count);
  const HANDLE handle = CreateFileW(path.c_str(), GENERIC_WRITE, 0u, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (handle == INVALID_HANDLE_VALUE) return;
  DWORD written = 0u;
  const BOOL ok = WriteFile(handle, file.data(), static_cast<DWORD>(file.size()), &written, nullptr);
  CloseHandle(handle);
  Log(std::format("capture {} picture {} (game distance | ray distance | match: green within 1%, yellow-green within "
                  "5%, red in front, blue behind, magenta no hit)",
                  g_capture_count, ok != FALSE ? "saved as rt-poc-capture-" + std::to_string(g_capture_count) + ".bmp"
                                               : std::string("could not be written")));
}

// Logs and frees a submitted capture once the GPU is done. Under g_capture_mutex.
void PollCapture(VkDevice device) {
  auto& o = g_objects;
  const VkResult status = g_vk.fence_status(device, o.fence);
  if (status == VK_NOT_READY) {
    if (NowMs() - g_built.submitted_ms > 15000u && g_built.submitted_ms != 0u) {
      Log("capture result not ready after 15 s; giving up on it (resources kept)");
      g_built.submitted_ms = 0u;
      g_stage = Stage::kIdle;
    }
    return;
  }
  if (status != VK_SUCCESS) {
    Log(std::format("capture fence status {} (device lost?)", static_cast<int>(status)));
    g_stage = Stage::kIdle;
    return;
  }
  std::array<std::uint64_t, kTimestamps> stamps = {};
  const VkResult query = g_vk.query_results(device, o.queries, 0u, kTimestamps, sizeof(stamps), stamps.data(),
                                            sizeof(std::uint64_t), VK_QUERY_RESULT_64_BIT);
  std::array<std::uint32_t, 32> c = {};
  std::memcpy(c.data(), o.readback.mapped, sizeof(c));
  const auto ms = [&](int a, int b2) {
    return query == VK_SUCCESS ? static_cast<double>(stamps[b2] - stamps[a]) * g_timestamp_period_ns / 1e6 : -1.0;
  };
  const double pixels = std::max(1.0, static_cast<double>(c[0] - c[1]));
  const auto pct = [&](std::uint32_t v) { return 100.0 * static_cast<double>(v) / pixels; };
  Log(g_built.summary);
  std::string compacted = "not measured";
  if (g_built.compacted != VK_NULL_HANDLE && !g_built.blas.empty()) {
    std::vector<std::uint64_t> sizes(g_built.blas.size(), 0u);
    if (g_vk.query_results(device, g_built.compacted, 0u, static_cast<std::uint32_t>(sizes.size()),
                           sizes.size() * sizeof(std::uint64_t), sizes.data(), sizeof(std::uint64_t),
                           VK_QUERY_RESULT_64_BIT)
        == VK_SUCCESS) {
      std::uint64_t total = 0u;
      for (const auto size : sizes) total += AlignUp(size, kAsAlignment);
      compacted = std::format("{:.1f} MB ({:.0f}% of {:.1f} MB)", static_cast<double>(total) / 1048576.0,
                              g_built.blas_bytes != 0u ? 100.0 * static_cast<double>(total) / g_built.blas_bytes : 0.0,
                              static_cast<double>(g_built.blas_bytes) / 1048576.0);
    }
  }
  Log(std::format(
      "capture {} GPU: bottom-level builds {:.2f} ms, refit of the {} moving meshes ({:.2f} M triangles) {:.2f} ms, "
      "top level {:.2f} ms, one ray per pixel without counting {:.2f} ms, coverage test (4 variants, counting) {:.2f} "
      "ms; bottom level after compaction {}",
      g_capture_count, ms(0, 1), g_built.dynamic_blas, static_cast<double>(g_built.dynamic_triangles) / 1e6, ms(1, 2),
      ms(2, 3), ms(3, 4), ms(4, 5), compacted));
  constexpr std::array<const char*, 4> kVariants = {
      "A (no-depth-write left out, cloth with the camera view)", "B (everything, cloth identity: as test 6)",
      "C (no-depth-write left out only)", "D (cloth with the camera view only)"};
  for (std::uint32_t v = 0u; v < 4u; ++v) {
    const std::uint32_t base = 2u + 5u * v;
    Log(std::format(
        "capture {} coverage {}: {} pixels, {} sky; within 1% {:.1f}%, within 5% {:.1f}%, nearer {:.1f}%, farther "
        "{:.1f}%, no hit {:.1f}%",
        g_capture_count, kVariants[v], c[0], c[1], pct(c[base]), pct(c[base + 1u]), pct(c[base + 2u]),
        pct(c[base + 3u]), pct(c[base + 4u])));
  }
  LogCulprits();
  WriteCapturePicture();
  DestroyBuilt(device);
  g_stage = Stage::kIdle;
}

void LogRecordSummary(std::size_t records, double cpu_ms) {
  const auto get = [](const std::atomic<std::uint64_t>& v) { return v.load(std::memory_order_relaxed); };
  std::string failures;
  for (std::uint32_t f = 0u; f < kFailureCount; ++f) {
    const auto n = g_counters.failures[f].load(std::memory_order_relaxed);
    if (n == 0u) continue;
    if (!failures.empty()) failures += ", ";
    failures += std::format("{} {}", kFailureNames[f], n);
  }
  Log(std::format(
      "capture {} frame: world draws {} direct + {} indirect calls ({} meshes); {} records; cloth {} (camera view "
      "found {}, missing {}); slot from another "
      "set {}; failures: {}; CPU {:.1f} ms; game buffers made addressable {} (fallbacks {}), memory allocations flagged "
      "{} (fallbacks {}); world pipelines {}: see-through {} (blend {}, no depth write {}, depth equal {}, state "
      "unknown {})",
      g_capture_count, get(g_counters.direct), get(g_counters.indirect_calls), get(g_counters.indirect_meshes), records,
      get(g_counters.cloth), get(g_counters.view_found), get(g_counters.view_missing), get(g_counters.slot_fallback), failures.empty() ? std::string("none") : failures, cpu_ms,
      g_buffers_flagged.load(), g_buffer_flag_fallbacks.load(), g_memory_flagged.load(),
      g_memory_flag_fallbacks.load(), g_world_pipelines.load(), g_state_see_through.load(), g_state_blend.load(),
      g_state_no_depth_write.load(), g_state_equal.load(), g_state_unknown.load()));
}

// ---- Ray-traced reflections (RtPoc=4) -----------------------------------------------------------
// Every frame: draws are kept per command buffer. When the game submits the command buffer that
// holds its SSR pass, all draws submitted since the last one become that frame's instances
// (vkQueueSubmit hook, below); meshes seen for the first time are built in DGI's own command
// buffer, submitted just before the game's. Recorded into the game's command buffer at the SSR
// pass (RecordReflectionScene, from sssr_runtime.cpp): refits of the moving meshes, the instance
// transforms from the game's matrices, and the top-level build, right before the trace.
constexpr std::uint32_t kSceneSlots = 4u;
// 8192 (4096 before the ghost scenery): placed instances (up to ~2,600 seen) plus ghosts.
constexpr std::uint32_t kInstanceCapacity = 8192u;
// RTAO history (Dec 2): texels of the per-slot motion-vector copy (detroit_rt_scene_motion kMaxTexels; 8 MB).
constexpr std::uint32_t kMotionMaxTexels = 1u << 21u;
// Ghost scenery (detroit_rt_scene_ghosts.glsli): static objects kept in the scene after they leave
// the view. Must match the shader's kGhostCells / kGhostIds.
constexpr std::uint32_t kGhostCells = 32768u;  // detroit_rt_scene_ghosts.glsli (16384 until the off-screen work)
constexpr std::uint32_t kGhostIds = 16384u;   // mesh ids with an alive-table entry
// A ghost stays this many fills (~10 min) after its object was last placed. It was 3600 (~2 min)
// until Dec 1: looking down for two minutes, the scenery then popped out object by object.
constexpr std::uint32_t kGhostLifetimeFills = 18000u;
// ... once seen at the same spot in ReflectionGhostMinStable() fills (RtPocGhostMinStable; 30 until the
// Dec 1 off-screen work, 10 now).
// The table: 8 counters (32 bytes, detroit_rt_scene_ghosts.glsli RtGhostState; 4 until Dec 1), the
// entries, then per mesh id the last fill that placed it (placed_fill).
constexpr std::uint64_t kGhostCounterBytes = 32u;
// ... then (ghost budget, Dec 1) per mesh id its radius, per entry an "in last frame" bit, the importance
// histograms (2 x 64) and 4 budget words (detroit_rt_scene_ghosts.glsli). The radius array is written
// when meshes are built (detroit_rt_scene_bounds) and survives the table's clears.
constexpr std::uint64_t kGhostRadiusOffset = kGhostCounterBytes + static_cast<std::uint64_t>(kGhostCells) * 64u
                                             + static_cast<std::uint64_t>(kGhostIds) * 4u;
constexpr std::uint64_t kGhostRadiusBytes = static_cast<std::uint64_t>(kGhostIds) * 4u;
constexpr std::uint64_t kGhostBudgetBytes = static_cast<std::uint64_t>(kGhostCells) / 32u * 4u + 128u * 4u + 16u;
// ... then (same-spot copies, Dec 1 after the cost-limit test) per fill parity the spots of the placed static
// objects (16384 keys) and of the remembered objects (32768 x key + newest last fill;
// detroit_rt_scene_ghosts.glsli spot_placed / spot_ghost). The budget pass clears them as it goes.
constexpr std::uint64_t kGhostSpotBytes = 2u * 16384u * 4u + 2u * 32768u * 8u;
// ... then (since the box, Dec 1) per mesh id its object-space box (centre, half diagonal; vec4), written by
// detroit_rt_scene_bounds with the radius and, like it, never cleared with the table.
constexpr std::uint64_t kGhostBoxOffset = kGhostRadiusOffset + kGhostRadiusBytes + kGhostBudgetBytes + kGhostSpotBytes;
constexpr std::uint64_t kGhostBoxBytes = static_cast<std::uint64_t>(kGhostIds) * 16u;
static_assert(kGhostBoxOffset % 16u == 0u);
// ... then (Dec 8 2026) per mesh id the last fill that appended it as a ghost (ghost_used_fill), copied to the readback
// buffer at each SSR pass for EvictLeastUsed; never cleared with the table.
constexpr std::uint64_t kGhostUsedOffset = kGhostBoxOffset + kGhostBoxBytes;
constexpr std::uint64_t kGhostUsedBytes = static_cast<std::uint64_t>(kGhostIds) * 4u;
constexpr std::uint64_t kGhostStateBytes = kGhostUsedOffset + kGhostUsedBytes;
constexpr std::uint64_t kSceneFrameBytes = 176u;  // RtSceneFrame (160 until the ghost budget)
// A dropped mesh is destroyed this many fills after it was marked dead in the alive table: every
// frame that could have placed it as a ghost has finished by then (each fill waits for its slot's
// previous frame, and there are kSceneSlots slots).
constexpr std::uint64_t kRetireFills = kSceneSlots + 2u;
constexpr std::uint64_t kStructureChunkBytes = 32ull << 20u;
// Structures (320 MB before Dec 1 ghost test 1: the pools sat at the eviction trigger all the time,
// and each burst dropped the off-screen meshes the ghosts use). 576 MB until the Dec 1 re-sync
// test: the club level still sat at the trigger (~458 MB, ~5,500 meshes) and dropped 128-1,400
// meshes per 5 s, the ghost-only ones first; looking back at them meant 1,600 rebuilds in 5 s (a
// rare flicker of the floor when looking up). Video memory then: 5.3-5.6 of 6.8 GB allowed. The pool
// grows in chunks, so this is a limit, not a reservation.
constexpr std::uint64_t kMaxSceneBytes = 896ull << 20u;
constexpr std::uint64_t kIndexChunkBytes = 16ull << 20u;
// DGI's clamped index copies (96 MB before Dec 1, then 160): ~17 % of the structures' size.
constexpr std::uint64_t kMaxIndexBytes = 224ull << 20u;
// Least-recently-used meshes are dropped above this share of a cap, down to the lower one.
constexpr std::uint64_t kEvictAbovePercent = 80u;
// Down to 75 % (65 % before), at most 128 per fill (512 before): small batches, so a burst never drops
// a whole room's worth of off-screen meshes (and their ghosts) at once.
constexpr std::uint64_t kEvictToPercent = 75u;
constexpr std::size_t kMaxEvictionsPerFill = 128u;
constexpr std::uint32_t kMaxBuildsPerFill = 50u;
constexpr std::size_t kMaxRefitsPerFill = 1024u;
constexpr std::uint64_t kBuildScratchBytes = 32ull << 20u;
// Moving meshes: rebuilt in place (not only refit) when first used after creation, when another
// object's positions reach them, or every kRebuildAfterFills fills; refits go to the oldest first.
constexpr std::size_t kMaxRebuildsPerFill = 48u;
constexpr std::uint64_t kRebuildAfterFills = 120u;
constexpr std::uint64_t kMovingDecayFills = 60u;  // a "moving" index range goes back to static
constexpr std::size_t kMaxPoolRecords = 12000u;   // about 3 frames of main-view draws
constexpr std::uint32_t kBuildRing = 3u;

// GPU memory carved into blocks (first fit; a freed block merges with its free neighbours), so a
// single mesh can be dropped. Test 7: clearing the whole scene when it was full made the
// street's reflections flicker every time the camera turned.
struct PoolChunk {
  GpuBuffer buffer;
  VkDeviceSize base = 0u;                       // first aligned byte inside the buffer
  std::uint64_t bytes = 0u;                     // the buffer's size (0: released, see ReleaseEmptyChunks)
  std::map<std::uint64_t, std::uint64_t> free;  // offset from base -> size
};

struct Block {
  std::uint32_t chunk = UINT32_MAX;
  std::uint64_t offset = 0u;
  std::uint64_t size = 0u;
};

struct BlockPool {
  std::vector<PoolChunk> chunks;
  VkBufferUsageFlags usage = 0u;
  std::uint64_t chunk_bytes = 0u;
  std::uint64_t cap = 0u;
  // Video-memory budget (Dec 5 2026, review Worth 8; UpdatePoolBudget): new chunks only up to grow_limit, and least
  // used meshes are dropped above kEvictAbovePercent of evict_limit. Both are cap while the game has room.
  std::uint64_t grow_limit = UINT64_MAX;
  std::uint64_t evict_limit = UINT64_MAX;
  std::uint64_t alignment = 256u;
  std::uint64_t used = 0u;      // bytes in blocks handed out
  std::uint64_t reserved = 0u;  // bytes in chunks
  const char* what = "";
};

[[nodiscard]] bool PoolAllocate(VkDevice device, BlockPool& pool, std::uint64_t size, Block* out) {
  size = AlignUp(std::max<std::uint64_t>(size, 1u), pool.alignment);
  const auto take = [&pool, size, out](std::uint32_t c) {
    auto& free = pool.chunks[c].free;
    for (auto it = free.begin(); it != free.end(); ++it) {
      if (it->second < size) continue;
      const std::uint64_t offset = it->first;
      const std::uint64_t left = it->second - size;
      free.erase(it);
      if (left != 0u) free.emplace(offset + size, left);
      *out = {c, offset, size};
      pool.used += size;
      return true;
    }
    return false;
  };
  for (std::uint32_t c = 0u; c < pool.chunks.size(); ++c) {
    if (take(c)) return true;
  }
  const std::uint64_t bytes = std::max<std::uint64_t>(pool.chunk_bytes, size + pool.alignment);
  if (pool.reserved + bytes > std::min(pool.cap, pool.grow_limit)) return false;
  PoolChunk chunk;
  if (!CreateGpuBuffer(device, bytes, pool.usage, false, &chunk.buffer, pool.what)) return false;
  chunk.base = AlignUp(chunk.buffer.address, pool.alignment) - chunk.buffer.address;
  chunk.bytes = bytes;
  chunk.free.emplace(0u, (bytes - chunk.base) / pool.alignment * pool.alignment);
  pool.reserved += bytes;
  // A released chunk's slot is used again (blocks name their chunk by index, so indexes never move).
  for (std::uint32_t c = 0u; c < pool.chunks.size(); ++c) {
    if (pool.chunks[c].bytes == 0u) {
      pool.chunks[c] = std::move(chunk);
      return take(c);
    }
  }
  pool.chunks.push_back(std::move(chunk));
  return take(static_cast<std::uint32_t>(pool.chunks.size() - 1u));
}

void PoolFree(BlockPool& pool, Block& block) {
  if (block.chunk >= pool.chunks.size() || block.size == 0u) return;
  auto& free = pool.chunks[block.chunk].free;
  std::uint64_t offset = block.offset;
  std::uint64_t size = block.size;
  if (const auto next = free.find(offset + size); next != free.end()) {
    size += next->second;
    free.erase(next);
  }
  if (auto after = free.lower_bound(offset); after != free.begin()) {
    const auto previous = std::prev(after);
    if (previous->first + previous->second == offset) {
      offset = previous->first;
      size += previous->second;
      free.erase(previous);
    }
  }
  free.emplace(offset, size);
  pool.used -= block.size;
  block = {};
}

void PoolDestroy(VkDevice device, BlockPool& pool) {
  for (auto& chunk : pool.chunks) DestroyBuffer(device, &chunk.buffer);
  pool.chunks.clear();
  pool.used = 0u;
  pool.reserved = 0u;
}

[[nodiscard]] VkDeviceAddress BlockAddress(const BlockPool& pool, const Block& block) {
  const auto& chunk = pool.chunks[block.chunk];
  return chunk.buffer.address + chunk.base + block.offset;
}

// See-through leaves (Dec 8 2026): a placed draw's table entry (detroit_rt_reflect.glsli LeafPasses): x/y the UV of
// index 0, z/w the mesh's 32-bit index copy; then the material index, the UV stride, PipelineInfo::leaf_bits and the
// threshold's bits. False (entry left 0, the instance opaque) without a cut-out test or an addressable UV buffer.
std::mutex g_leaf_set_mutex;
std::uint64_t g_leaf_set = 0u;     // the game's bindless set of the last fill with leaf entries (g_leaf_set_mutex)
std::uint64_t g_leaf_layout = 0u;  // ... its layout
std::atomic<std::uint64_t> g_leaf_other_set{0u};  // leaf draws left opaque: another set than the fill's (log)
std::atomic<std::uint64_t> g_leaf_instances{0u};   // placed instances with an entry (log)
std::atomic<std::uint64_t> g_leaf_pool_draws{0u};    // Dec 8 2026: this fill's leaf draws in the pool (log)
std::atomic<std::uint64_t> g_leaf_pool_sets{0u};     // ... the different sets they use (log)
std::atomic<std::uint64_t> g_leaf_chosen_draws{0u};  // ... of them with the chosen set (log)
std::atomic<std::uint64_t> g_leaf_tries{0u};         // leaf draws that reached placement (new or dropped copy) (log)
std::atomic<std::uint64_t> g_leaf_no_index_copy{0u}; // ... with no index copy of their mesh (log)
std::atomic<std::uint64_t> g_leaf_no_uv{0u};         // ... with no UV buffer or stride (log)
std::atomic<std::uint64_t> g_leaf_guarded{0u};       // ... left opaque by the bounds (Dec 8 2026) (log)
std::uint64_t g_leaf_frame = 0u;  // the newest frame with leaf draws in this fill (under g_scene_mutex; Dec 8 2026)
std::atomic<std::uint64_t> g_leaf_unaddressable{0u};  // ... left opaque: the UV buffer has no address (log)
std::atomic<std::uint64_t> g_leaf_fills{0u};
std::atomic<std::uint64_t> g_leaf_set_changes{0u};  // the set differed from the last fill's (log)

[[nodiscard]] bool LeafEntry(VkDevice device, const DrawRecord& r, VkDeviceAddress index_copy,
                             std::array<std::uint32_t, 12>* entry);

struct SceneBlas {
  VkAccelerationStructureKHR handle = VK_NULL_HANDLE;
  VkDeviceAddress address = 0u;
  BlasJob job;  // geometry (fixed device addresses), for the build and the refits
  bool dynamic = false;
  bool built = false;
  bool alive = true;
  MeshKey key = {};
  Block storage;        // in the structure pool
  Block indices;        // DGI's clamped index copy, in the index pool
  std::uint64_t last_used = 0u;    // the last fill that placed an instance of it
  std::uint8_t slot_refs = 0u;     // slots whose current instances point at it (bit per slot)
  std::uint32_t build_context = UINT32_MAX;  // the build ring entry that last built or refit it
  std::uint64_t build_serial = 0u;           // ... and that entry's submit number then
  // Moving meshes: which object's positions it holds, when it was last built (BUILD) and refit.
  std::uint64_t identity = 0u;
  std::uint64_t built_fill = 0u;
  std::uint64_t last_refit_fill = 0u;
  bool needs_rebuild = false;
  // Dropped (evicted) but not destroyed yet: marked dead in the ghost alive table at retire_fill,
  // destroyed kRetireFills later (RetireBlas, DestroyRetired).
  bool retiring = false;
  std::uint64_t retire_fill = 0u;
  bool compacted = false;  // copied into a compacted structure (static meshes, Dec 1)
  // The draw it was made from (Dec 4 2026 night, the AO ray probe's names for remembered copies).
  std::uint32_t vs_hash = 0u;
  std::uint8_t state = 0u;  // StateFlags
  // Remembered copies cast RT sun shadows (Dec 7 2026): placed without alpha testing at least once, and never with it.
  // Dec 8 2026: counts instead (saturating), solid when placed without alpha testing at least 4 times as often as with it:
  // Detroit fades trees between levels of detail with a dithered (alpha-tested) draw, so a trunk seen fading once was
  // never solid again and cast no shadow once off screen (the author: tree shadows popped in and out as the camera turned).
  std::uint16_t seen_opaque = 0u;
  std::uint16_t seen_alpha = 0u;
};

// Index ranges drawn from skinning-output buffers: "moving" once their vertex offsets change from
// one frame to the next with the same number of objects (characters skinned into a ring). Props
// in the same buffers keep their offsets and stay static (test 7: half the street was "moving").
struct RangeMotion {
  std::vector<std::uint64_t> previous;
  std::uint64_t previous_fill = 0u;
  std::uint64_t last_change_fill = 0u;
  bool moving = false;
};

struct SceneSlot {
  GpuBuffer instances;  // host-visible: kInstanceCapacity VkAccelerationStructureInstanceKHR
  GpuBuffer jobs;       // host-visible: header (count, capacity) + one job per instance
  GpuBuffer frame;      // host-visible: RtSceneFrame (camera, fill number, ghost settings), set 2 b5
  // Refits by distance (Dec 1 review R1): per instance, a moving instance's distance from the camera
  // (metres; -1 unknown), written by the instance pass (set 2 b9), read at this slot's next fill
  // (host-visible, cached), with the moving mesh id of each instance of that fill.
  GpuBuffer distances;
  // RTAO history (Dec 2): the game's motion vectors of the frame that filled this slot (set 2 b10; header +
  // half2 per texel, detroit_rt_scene_motion), read by the next frame's RTAO history pass.
  GpuBuffer motion;
  std::vector<std::uint32_t> movers;
  std::uint64_t movers_fill = 0u;  // the fill that wrote `movers`
  // The RT pass's camera at its SSR pass (RecordReflectionScene), written into `frame` at the fill.
  std::array<float, 16> camera_inv_view = {};
  std::array<float, 16> camera_view = {};
  bool camera_valid = false;
  // Its last SSR-pass record has the ghost passes: they make every free instance slot inactive on
  // the GPU before the top-level build, so the CPU need not (FillScene).
  bool ghost_passes = false;
  GpuBuffer tlas_storage;
  GpuBuffer tlas_scratch;
  VkAccelerationStructureKHR tlas = VK_NULL_HANDLE;
  VkDescriptorSet set = VK_NULL_HANDLE;
  std::vector<std::uint32_t> ids;  // structures its current instances point at
  std::uint32_t width = 0u;
  std::uint32_t height = 0u;
  bool initialised = false;  // every instance written once (inactive ones point at a real structure)
  // Signalled when the game's submit that last used this slot has finished (an empty submit with
  // this fence follows it), so the CPU never rewrites instances the GPU still reads.
  VkFence fence = VK_NULL_HANDLE;
  bool fence_used = false;
  // Instance slots that may be active from this slot's last fill (the CPU's count, or all of them
  // when the ghost passes ran): a fill without the ghost passes makes these inactive again.
  std::uint32_t last_count = kInstanceCapacity;
  // The SSR pass that last recorded this slot (Scene::frame after it, low 32 bits) and the camera
  // check of that frame (NoteCameraCheck kind, 99 unknown): the pop finder's labels.
  std::uint32_t record = 0u;
  std::uint32_t camera_kind = 99u;
  // That frame's camera disagreed with the game's by this much (kinds 1 and 2; metres, radians): the
  // ghost passes widen their duplicate check by it and store nothing (FillScene, words 1, 6 and 7).
  float camera_off_move = 0.f;
  float camera_off_turn = 0.f;
  // That frame's camera was a held jump (g_camera_held_last): RTAO does not trace this scene (Dec 4 2026).
  bool camera_held = false;
  // A top-level build has been recorded for this slot at least once (RecordSceneUpdate), and the record
  // it was last recorded for (RTAO, Dec 2: the scene it traces must be a finished frame's).
  bool tlas_built = false;
  // RTAO history (Dec 2): the record whose SSR pass copied its motion vectors into `motion` (0 = none).
  std::uint32_t motion_record = 0u;
  std::uint32_t update_record = 0u;
};

// One-frame pop finder (detroit_rt_common.glsli kRtFrameStats): the trace counts per SSR pass (words
// 8 on of the colour memory counters), copied with that pass's ghost table counters into this
// slot's part of the readback buffer by the next SSR pass, and read at the slot's next fill.
constexpr std::uint32_t kFrameStatsWords = 328u;  // kRtFrameStatsWords (52 until the distance map, 84 until the tiles, 212 until Dec 4 night, 280 until the moving split)
constexpr std::uint32_t kFrameTileWords = 84u;     // kRtFrameTileWords: kFrameTileStride per screen tile from here (Dec 4 2026)
constexpr std::uint32_t kFrameTileStride = 15u;    // kRtFrameTileStride (8 until Dec 4 night, 12 until the moving split)
constexpr std::uint32_t kFramePyramidWord = 324u;  // kRtFramePyramidWord: the colour pyramid's smallest level x 4096
constexpr std::uint32_t kFrameRegionWords = kFrameStatsWords + 8u;  // + the ghost table's 8 counters
constexpr std::uint64_t kReadbackFrameOffset = 64u;                 // bytes: after the 16 memory / ghost words
// ... then per slot its frame region, then (Dec 8 2026) the ghost table's ghost_used_fill (kGhostIds words).
constexpr std::uint64_t kReadbackGhostUsedOffset =
    kReadbackFrameOffset + static_cast<std::uint64_t>(kSceneSlots) * kFrameRegionWords * 4u;
constexpr std::uint32_t kPopTiles = 16u;                            // 4 x 4 screen tiles
constexpr double kPopShare = 0.12;  // a tile's reflection differs this much from both neighbours

// What one fill put into the scene (for the pop lines), by SSR pass number.
struct FillInfo {
  std::uint32_t record = 0u;
  std::uint32_t placed = 0u;   // instances placed
  std::uint32_t built = 0u;    // new meshes built
  std::uint32_t dropped = 0u;  // meshes dropped (least used)
  std::uint32_t rebuilt = 0u;  // moving meshes rebuilt
  std::uint32_t camera = 99u;  // camera check kind
  // Dec 4 2026 night (every fourth frame while walking, a moving mesh's share of a tile jumps for one frame):
  std::uint32_t slot = 99u;         // the scene slot this fill wrote
  std::uint32_t refit = 0u;         // moving meshes refit
  std::uint32_t moving = 0u;        // moving instances placed; of them, structures that this fill:
  std::uint32_t moving_new = 0u;    // first built (positions maybe from before the game's skinning)
  std::uint32_t moving_other = 0u;  // refit or rebuilt with another object's positions
  std::uint32_t moving_stale = 0u;  // left with earlier positions
  std::uint32_t moving_out = 0u;    // left out by the test switch (dgi-refl-test.txt "movers=")
};

struct FrameSample {
  std::array<std::uint32_t, kFrameRegionWords> w = {};  // w[0]: the SSR pass's number
};

// One placed instance of a fill, before the fill writes them sorted by `flags` (FillScene).
struct PendingInstance {
  VkAccelerationStructureInstanceKHR instance = {};
  std::uint64_t matrix = 0u;  // the job's matrix address (0: keep the CPU's transform)
  std::uint32_t flags = 0u;   // bit 31: static ghost candidate; bits 0-23: mesh id
  std::uint32_t mover = 0u;   // a moving mesh's id (refits by distance, review R1); 0 otherwise
  std::uint32_t dyn_id = 0u;  // any moving mesh's id (with or without an object matrix; Dec 4 2026 night); 0 otherwise
  std::uint32_t record = UINT32_MAX;  // its draw in g_pool (the AO ray probe, test builds)
  std::uint32_t mesh = 0u;            // its mesh id (sc.blas)
  // See-through leaves (Dec 8 2026): its table entry (detroit_rt_reflect.glsli LeafPasses; all 0: opaque).
  std::array<std::uint32_t, 12> leaf = {};
};

// An unused instance slot: structure reference 0 makes it inactive (left out of the build).
[[nodiscard]] VkAccelerationStructureInstanceKHR InactiveInstance() {
  VkAccelerationStructureInstanceKHR inactive = {};
  inactive.transform.matrix[0][0] = 1.f;
  inactive.transform.matrix[1][1] = 1.f;
  inactive.transform.matrix[2][2] = 1.f;
  inactive.mask = 0u;
  inactive.accelerationStructureReference = 0u;
  return inactive;
}

// Moving meshes of one index range: which object (identity) each structure slot held last, and the
// fill that last placed it, so an object keeps its structure from frame to frame (FillScene).
struct DynamicRange {
  std::vector<std::uint64_t> identity;
  std::vector<std::uint64_t> used_fill;
};

// The pop finder's 5-s window.
struct PopWindow {
  std::uint64_t frames = 0u;    // SSR passes read
  std::uint64_t missing = 0u;   // passes never read (no RT trace that frame, or a fill skipped)
  std::uint64_t untraced = 0u;  // passes without a traced pixel
  std::uint64_t traced = 0u;    // traced pixels
  std::array<std::uint64_t, 6> outcome = {};  // first ray: screen, borrowed, memory, aimed, no colour, miss
  std::uint64_t ghost_hits = 0u;
  std::uint64_t near_hits = 0u;
  std::uint64_t moving_hits = 0u;  // first rays that ended on a moving mesh (character, cloth)
  std::uint64_t retraced = 0u;     // first rays traced again past a character
  std::uint64_t object_coloured = 0u;  // first rays coloured by the object colour (reason 47)
  std::uint64_t holes = 0u;     // first rays that stepped through a see-through hit (source check)
  std::uint64_t capped = 0u;    // first rays held to the highlight cap
  std::uint64_t budget_out = 0u;  // remembered objects the ghost budget left out (summed per pass)
  // Off-screen work (Dec 1): first rays coloured by surface colours, ghost entries waiting to be
  // remembered, surface colours written, fill camera rays without a hit (all summed per pass).
  std::uint64_t surface_coloured = 0u;
  std::uint64_t ghosts_waiting = 0u;
  std::uint64_t surface_written = 0u;
  std::uint64_t surface_missed = 0u;
  std::uint64_t map_coloured = 0u;  // first rays coloured by the sky and distance map (reason 49)
  std::uint64_t out_of_reach = 0u;  // remembered objects left out as out of reach (summed per pass)
  std::uint64_t copies_placed = 0u;  // remembered objects at the spot and size of a placed one (per pass)
  std::uint64_t copies_older = 0u;   // ... of a remembered one placed later (summed per pass)
  // The ghost append's wide check (frame words 325-327, Dec 4 2026 night): remembered entries tied to a placed
  // object of their mesh a few cm off (summed), the largest gap (mm), remembered objects appended within 50 cm of a
  // placed one of their mesh turned the same way (summed per pass).
  std::uint64_t wide_tied = 0u;
  std::uint32_t wide_gap_max_mm = 0u;
  std::uint64_t wide_left = 0u;
  std::uint64_t checked = 0u;   // passes compared with both neighbours
  std::uint64_t skipped = 0u;   // ... not compared: an F7 shot or F10 step had a switch off
  std::uint64_t pops = 0u;
  std::uint64_t alpha_pops = 0u;  // ... of which in the reflecting pixels (the rest: brightness only)
  std::uint32_t lines = 0u;     // pop lines logged
  double alpha_max = 0.0;       // the largest one-frame change that came back (share of the tile)
  std::uint32_t alpha_tile = 0u;
  double bright_max = 0.0;
  std::uint32_t bright_tile = 0u;
};

struct BuildContext {
  VkCommandBuffer command_buffer = VK_NULL_HANDLE;
  VkFence fence = VK_NULL_HANDLE;
  GpuBuffer scratch;
  VkQueryPool queries = VK_NULL_HANDLE;  // start / end timestamps of its last submit
  bool timed = false;
  std::uint64_t serial = 0u;  // submits so far
  // Compaction (Dec 1): the compacted sizes of the static meshes its last submit built, read back once
  // its fence has signalled (mesh id and its structure address then, to check it is still the same).
  VkQueryPool compact_queries = VK_NULL_HANDLE;
  std::vector<std::pair<std::uint32_t, VkDeviceAddress>> compact_ids;
};

// BLAS compaction (Dec 1; research: NVIDIA RTX best practices, Kickstart RT compacts static geometry):
// static meshes are built with ALLOW_COMPACTION, their compacted size is read back after the build,
// and they are copied into a structure of that size (about half: the PoC measured it in test 8). The
// old structure is destroyed once no frame can still use it. RtPocCompact=0 turns it off.
constexpr std::uint32_t kMaxCompactQueries = 256u;     // per build submit
constexpr std::size_t kMaxCompactsPerFill = 32u;
constexpr std::uint64_t kCompactWorthPercent = 90u;   // only when the compacted size is at most this share

[[nodiscard]] bool CompactionWanted() {
  static const bool on = [] {
    float value = 1.f;
    (void)ReadConfig("RtPocCompact", value);
    return value >= 0.5f;
  }();
  return on;
}

struct CompactCandidate {
  std::uint32_t id = 0u;
  VkDeviceAddress address = 0u;  // the structure the size was measured for
  VkDeviceSize size = 0u;        // its compacted size
};

// A structure replaced by its compacted copy: destroyed kRetireFills fills later, once the copy (in
// build context `context`, submit `serial`) has finished.
struct RetiredStructure {
  VkAccelerationStructureKHR handle = VK_NULL_HANDLE;
  Block storage;
  std::uint64_t fill = 0u;  // since this fill no frame can place it (counted from `switched`)
  std::uint32_t context = UINT32_MAX;
  std::uint64_t serial = 0u;
  // Compaction (source check, Dec 1): the ghost alive table still names this OLD structure until the
  // copy into the compacted one (`id`'s `new_address`, generation `gen`) has run on the GPU; frames
  // already queued read the table when they execute (Vulkan: a referenced structure must be valid
  // whenever the top level is used). `switched`: the table names the new one since `fill`.
  std::uint32_t id = 0u;
  VkDeviceAddress new_address = 0u;
  std::uint32_t gen = 0u;
  bool switched = false;
};

struct SceneStats {
  std::uint64_t ssr_records = 0u;      // SSR passes that recorded the scene
  std::uint64_t ssr_traced = 0u;       // ... of which handed the ray-traced trace a scene
  std::uint64_t submits = 0u;
  std::uint64_t submit_us = 0u;
  std::uint64_t fills = 0u;
  std::uint64_t fill_instances = 0u;
  std::uint64_t fill_records = 0u;
  std::uint64_t fill_duplicates = 0u;
  std::uint64_t fill_skipped_budget = 0u;
  std::uint64_t builds = 0u;
  std::uint64_t build_triangles = 0u;
  std::uint64_t builds_deferred = 0u;  // the build ring was busy
  std::uint64_t refits = 0u;
  std::uint64_t dynamic_created = 0u;
  std::uint64_t static_created = 0u;
  std::uint64_t slot_busy = 0u;       // fills skipped: the slot's last submit was still running
  std::uint64_t resets = 0u;
  std::uint64_t stale_skipped = 0u;    // records from frames before the previous one (not used)
  std::uint64_t stale_dropped = 0u;    // older records whose per-draw entry changed (dropped)
  std::uint64_t changed_kept = 0u;     // this frame's records whose entry changed (placed, never built from)
  std::uint64_t rebuilds = 0u;
  std::uint64_t identity_changed = 0u; // moving meshes that got another object's positions
  std::uint64_t refit_vertex_skip = 0u;
  std::uint64_t dynamic_stale = 0u;    // moving meshes placed without a refit or rebuild this fill
  std::uint64_t evictions = 0u;
  std::uint64_t evict_batch_max = 0u;  // the most meshes dropped in one fill
  std::uint64_t evicted_ghost_meshes = 0u;  // ... of them used by a remembered object in the last 64 fills (Dec 8 2026)
  // Ghost scenery, per fill (the count is the GPU's from a frame or two before): min / max ghosts,
  // and fills where placed + ghost objects fell by more than a quarter (from 200 or more).
  std::uint32_t ghost_min = 0u;
  std::uint32_t ghost_max = 0u;
  std::uint64_t ghost_samples = 0u;
  std::uint64_t scene_drops = 0u;
  std::uint32_t scene_change_max = 0u;  // the largest change of placed + ghost objects between two fills
  // The ghost table's own counters, sampled per fill (a frame or two late; a frame can be read twice
  // or missed): copies of on-screen objects ended, new entries, the largest origin move (um).
  std::uint64_t ghost_dups = 0u;
  std::uint32_t ghost_dups_max = 0u;
  std::uint64_t ghost_claims = 0u;
  std::uint32_t ghost_claims_max = 0u;
  std::uint32_t ghost_shift_max_um = 0u;
  std::uint32_t ghost_shift_fills_1mm = 0u;  // fills with a move of over 1 mm
  // Dec 1 review: placed static objects that found no ghost cell, older entries adopted (matrix
  // refreshed), and the most remembered objects skipped in one frame because their mesh was dropped.
  std::uint64_t ghost_store_failed = 0u;
  std::uint64_t ghost_adopted = 0u;
  std::uint32_t ghost_lost_max = 0u;
  // Source check (Dec 1): placed objects with a non-invertible matrix (left inactive), summed per fill.
  std::uint64_t ghost_singular = 0u;
  // Remembered objects that did not fit the instance capacity (kInstanceCapacity) with the placed ones,
  // summed per fill, and the fills that had any (Dec 1 review R3: they used to be dropped in thread order).
  std::uint64_t ghost_over_capacity = 0u;
  std::uint64_t ghost_over_capacity_fills = 0u;
  // Dec 1 test 6: fills whose camera disagreed with the game's (nothing stored, wider duplicate check).
  std::uint64_t uncertain_fills = 0u;
  // Moving-mesh identity test (per 5 s): matrix-drawn moving objects, and how many of them had the same
  // object number / matrix index in their index range in the previous fill.
  std::uint64_t identity_records = 0u;
  std::uint64_t identity_kept_object = 0u;
  std::uint64_t identity_kept_matrix = 0u;
  // Worth 9 probe (Dec 5 2026): the same with the object's skinned positions (buffer and offset) as its identity, and
  // records that took a second (or later) structure slot of their index range (several objects share the mesh).
  std::uint64_t identity_kept_positions = 0u;
  std::uint64_t identity_shared = 0u;
  // Worth 9 probe, the real check: moving structures placed in two fills in a row, and how many of them moved their
  // world origin more than 0.5 m between those fills (refit with another object's positions), largest move.
  std::uint64_t follow_compared = 0u;
  std::uint64_t follow_jumped = 0u;
  double follow_jump_max = 0.0;
  // BLAS compaction (static meshes): compacted, bytes before and after, skipped (not worth it).
  std::uint64_t compacted = 0u;
  std::uint64_t compact_before_bytes = 0u;
  std::uint64_t compact_after_bytes = 0u;
  std::uint64_t compact_skipped = 0u;
  std::uint64_t no_room = 0u;
  double build_gpu_ms = 0.0;  // DGI's build/refit command buffers, summed
  std::uint64_t build_gpu_count = 0u;
  std::uint64_t refits_capped = 0u;
  std::uint64_t refits_far_later = 0u;  // far moving meshes not refit or rebuilt this fill (review R1)
  std::uint64_t rejected = 0u;        // records whose geometry could not be used
  std::array<std::uint64_t, 6> rejected_why = {};  // RejectReason
  std::uint64_t resolved = 0u;          // records resolved again at submit
  std::uint64_t entries_changed = 0u;   // ... whose per-draw entry differed from the draw's time
  std::uint64_t entries_implausible = 0u;
  std::uint64_t slots_changed = 0u;     // ... whose positions (buffer or offset) differed
  std::uint64_t slot_fallback = 0u;     // ... whose slot is not in their set (dropped)
  std::uint64_t slot_missing = 0u;
  std::unordered_map<std::uint32_t, std::uint32_t> new_static_shaders;  // vertex shader -> new meshes
  std::uint64_t secondaries = 0u;
  std::uint64_t submit2 = 0u;
  std::uint64_t frames = 0u;
  std::uint32_t last_instances = 0u;
  std::uint32_t last_keys = 0u;
  std::uint64_t pool_records = 0u;  // records in the pool at the fills
  std::string last_depth_keys;      // the pool's most common depth targets at the last fill
};

struct Scene {
  bool ready = false;
  bool failed = false;
  VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
  VkDescriptorPool pool = VK_NULL_HANDLE;
  VkPipelineLayout layout = VK_NULL_HANDLE;  // game set 0, SSSR set 1, scene set 2
  VkDescriptorSetLayout layout_set0 = VK_NULL_HANDLE;
  VkDescriptorSetLayout layout_set1 = VK_NULL_HANDLE;
  VkPipeline instances_pipeline = VK_NULL_HANDLE;
  VkCommandPool command_pool = VK_NULL_HANDLE;
  std::uint32_t command_family = UINT32_MAX;
  std::array<SceneSlot, kSceneSlots> slots;
  std::array<BuildContext, kBuildRing> builds;
  std::uint32_t build_next = 0u;
  bool builds_ready = false;
  BlockPool structures;  // bottom-level structures
  BlockPool index_pool;  // DGI's clamped 32-bit copies of the meshes' indices
  std::vector<std::uint32_t> free_ids;
  std::uint64_t fill_serial = 0u;
  std::uint32_t no_room_fills = 0u;  // consecutive fills where new meshes found no room
  std::unordered_map<std::uint64_t, RangeMotion> ranges;
  VkPipelineLayout copy_layout = VK_NULL_HANDLE;
  VkPipeline copy_pipeline = VK_NULL_HANDLE;
  // Ghost budget (Dec 1): new static meshes' radius (same push-only layout), and whether the radius
  // array has been cleared once (in a build command buffer, before the first one is measured).
  VkPipeline bounds_pipeline = VK_NULL_HANDLE;
  bool ghost_radius_cleared = false;
  // Structure 0: one tiny triangle in DGI's own buffers, never destroyed. Inactive instances
  // (mask 0) point at it, so a top-level build never meets a freed structure, even right after a
  // reset.
  GpuBuffer placeholder_vertices;
  GpuBuffer placeholder_indices;
  GpuBuffer placeholder_storage;
  std::vector<SceneBlas> blas;
  std::unordered_map<MeshKey, std::uint32_t, MeshKeyHash> meshes;
  std::vector<std::uint32_t> refit;  // moving meshes of the latest fill, refit at the next SSR pass
  std::uint64_t frame = 0u;
  std::uint64_t fills = 0u;
  VkDeviceAddress fallback_reference = 0u;  // a built structure, for inactive instances
  std::uint32_t boost_fills = 0u;  // fills left with a bigger build budget (after a reset)
  // Slow frames (Dec 7 2026, bug watch: 10-15 s of 0.2-1.5 s frames in cutscenes with many cuts in new areas, while
  // the boost built up to 546 meshes per 5 s): the boosted budget only while frames are not already slow.
  std::uint64_t last_fill_ms = 0u;
  bool slow_frame = false;
  std::uint32_t boost_held = 0u;  // fills whose boost was held back by a slow frame (for the log)
  std::uint64_t tlas_scratch_size = 0u;
  SceneStats stats;
  std::uint64_t last_log_ms = 0u;
  // Colour memory of the RT reflection pass (set 2 bindings 3 and 4; detroit_rt_common.glsli): a
  // world-space hash grid of surface colours seen on screen, and its counters (cumulative, copied
  // to a host-visible buffer at each SSR pass; the 5-s log line shows the differences).
  GpuBuffer memory;
  GpuBuffer memory_stats;
  // 16 uints: the 8 memory counters, [8-15] the ghost table's 8 counters of a frame; then per scene
  // slot the pop finder's region (kReadbackFrameOffset, kFrameRegionWords).
  GpuBuffer memory_stats_readback;
  bool memory_stats_zeroed = false;
  std::array<std::uint32_t, 8> memory_stats_last = {};
  std::uint64_t memory_clears = 0u;
  // Ghost scenery (set 2 b6 ghost table, b7 alive table; detroit_rt_scene_ghosts.glsli).
  GpuBuffer ghost_state;  // device local: count + kGhostCells entries
  GpuBuffer alive;        // host visible: kGhostIds x uvec4 (address, generation, alive)
  // Object colours (set 2 b8, detroit_rt_common.glsli RtObjectColour): per mesh id, the running average
  // of its on-screen colour and the mesh generation it belongs to. Cleared at the first SSR pass.
  GpuBuffer object_colour;
  bool object_colour_cleared = false;
  std::vector<std::uint32_t> blas_gen;  // per mesh id: its alive-table generation
  bool ghost_state_cleared = false;
  VkPipeline ghost_clear_pipeline = VK_NULL_HANDLE;
  VkPipeline ghost_append_pipeline = VK_NULL_HANDLE;
  VkPipeline ghost_budget_pipeline = VK_NULL_HANDLE;  // not fatal: without it, no budget
  VkPipeline motion_pipeline = VK_NULL_HANDLE;  // RTAO history: the motion-vector copy (not fatal)
  std::vector<std::uint32_t> retiring;  // dropped meshes waiting for DestroyRetired
  std::uint64_t retiring_structure_bytes = 0u;
  std::uint64_t retiring_index_bytes = 0u;
  std::uint64_t retired_destroyed = 0u;  // since the last log line
  std::uint32_t ghost_scene_prev = 0u;  // placed + ghost objects at the previous fill (scene_drops)
  std::uint32_t placed_prev = 0u;       // the previous fill's placed instances
  // One-frame pop finder: what the recent fills did, the newest pass read, its two predecessors.
  std::array<FillInfo, 16> fill_info = {};
  std::uint32_t frame_read = 0u;
  std::array<FrameSample, 3> frame_hist = {};  // [0] three passes back, [1] two back, [2] the previous one
  std::uint32_t frame_hist_count = 0u;
  PopWindow pops;
  // FillScene's working sets, kept between fills so they are not allocated again every frame.
  std::vector<PendingInstance> fill_pending;
  // Refits by distance (review R1): per mesh id, its distance from the camera (m) at its last placement
  // that the GPU measured, and the fill that placed it.
  std::vector<std::pair<float, std::uint64_t>> mover_distance;
  std::unordered_map<std::uint64_t, std::size_t> fill_placed;  // place -> its index in fill_pending
  std::unordered_set<std::uint32_t> fill_refit_seen;
  std::unordered_set<std::uint32_t> fill_building;
  std::unordered_map<std::uint32_t, std::uint32_t> fill_moving_kind;  // moving mesh id -> this fill's kind (Dec 4 night)
  // RTAO test 3 (Dec 2): this fill's static places (matrix entry + index range), see FillScene.
  std::unordered_set<std::uint64_t> fill_static_places;
  std::unordered_map<std::uint64_t, std::uint64_t> fill_newest;
  std::unordered_map<std::uint64_t, std::pair<const std::uint8_t*, std::uint64_t>> resolve_mapped;
  std::unordered_map<std::uint64_t, std::optional<BufferRange>> resolve_slots;
  std::unordered_map<std::uint64_t, bool> resolve_skin;
  // Moving meshes: per index range, which object each structure slot holds (DynamicRange).
  std::unordered_map<std::uint64_t, DynamicRange> dynamic_ranges;
  // Game buffers destroyed since the last fill (HookDestroyBuffer): meshes keyed by them are dropped.
  // Per buffer, the meshes built from it (checked against the mesh's key when used).
  std::unordered_map<std::uint64_t, std::vector<std::uint32_t>> buffer_meshes;
  std::uint64_t destroyed_buffer_meshes = 0u;  // moving meshes retired for them, since the last log line
  std::uint64_t destroyed_buffer_unkeyed = 0u;  // static meshes un-keyed (kept for ghosts), since the last log line
  // Moving-mesh identity test: (index range, object number) and (index range, matrix index) of this
  // and the last fill.
  std::unordered_set<std::uint64_t> identity_now_object;
  std::unordered_set<std::uint64_t> identity_now_matrix;
  std::unordered_set<std::uint64_t> identity_last_object;
  std::unordered_set<std::uint64_t> identity_last_matrix;
  std::unordered_set<std::uint64_t> identity_now_positions;
  std::unordered_set<std::uint64_t> identity_last_positions;
  std::unordered_map<std::uint32_t, std::array<float, 3>> mover_origin;  // Worth 9 probe: per structure, last fill
  std::uint64_t mover_origin_fill = 0u;
  // Compaction: measured meshes waiting for their copy, and replaced structures waiting to be destroyed.
  std::vector<CompactCandidate> compact_ready;
  std::vector<RetiredStructure> retired_structures;
};

// Colour memory cells (16 bytes each); must match kMemoryCells in detroit_rt_common.glsli.
constexpr std::uint64_t kMemoryCells = 1ull << 22u;  // 64 MB (2^20 until Dec 1)
constexpr std::uint64_t kMemoryStatsCount = 8u;
// Set: clear the colour memory at the next SSR pass (start, camera space restarts, after a why map).
std::atomic<bool> g_memory_reset{true};
// Set: clear the object and surface colours (and the sky and distance map) at the next SSR pass (Dec 4 2026: a
// test build's "shiny=" change, so colours learned under the other rule do not linger).
std::atomic<bool> g_object_colour_reset{false};
std::atomic<bool> g_memory_live{true};  // false for the F7 set's "no memory" shot (lookups off)
std::atomic<bool> g_memory_fill_live{true};  // false during an F7 set (the screen shows test variants)
std::atomic<bool> g_ghosts_live{true};  // false for the F7 set's "no remembered scenery" shot
std::atomic<bool> g_memory_sharp_live{true};  // false for the F7 set's "old memory" shot
std::atomic<bool> g_see_through_live{true};   // false for the F7 set's "old characters" shot
std::atomic<bool> g_old_cells_live{false};    // true for the F7 set's "old cells" shot
std::atomic<bool> g_object_colour_live{true}; // false for the F7 set's "no object colours" shot
std::atomic<bool> g_holes_live{true};         // false for the F7 set's "no see-through" shot
std::atomic<bool> g_cap_live{true};           // false for the F7 set's "no highlight cap" shot
std::atomic<bool> g_ghost_budget_live{true};  // false for the F7 set's "no ghost budget" shot
// Cost-driven ghost budget (Dec 1, after URTI docs/JOURNAL.md v67: "every 30 frames, -15 % if the rebuild
// exceeds the target by 10 %, +8 % under 75 % of the target"; URTI measures its geometry rebuild, we the
// reflection pass, target RtPocGhostCostMs). kGhostCells = no limit. NoteTraceTime adjusts it. Default 0 (off)
// since the cost-limit test (Dec 1 12:16): the pass also holds the scene update and the trace of what is on
// screen (12 ms+ in the penthouse with no ghosts at all), so the budget sat at its floor and only removed
// off-screen data (colour missing ~1 % -> ~10 %) for ~3 fps; URTI times only what its budget controls.
constexpr std::uint32_t kGhostBudgetMin = 500u;
std::atomic<std::uint32_t> g_ghost_budget_dynamic{kGhostCells};
std::atomic<std::uint32_t> g_ghosts_last{0u};  // ghosts appended in the latest frame read back
// The budget the GPU got in the latest fill (FillScene): the set one, or the room left in the instance
// capacity when that is smaller (Dec 1 review R3); 0 = none.
std::atomic<std::uint32_t> g_ghost_budget_effective{0u};
constexpr std::uint32_t kGhostCapacityMargin = 64u;  // instance slots kept free of ghosts
void ResetGhostBudgetAfterLoad() { g_ghost_budget_dynamic.store(kGhostCells, std::memory_order_relaxed); }
// The sky and distance map is cleared at the next SSR pass after a mission load (Kamski test, Dec 1: it was
// never cleared, so the white menus' "sky" stayed in the first ~20 s of a mission).
std::atomic<bool> g_distance_map_reset{false};
void RequestDistanceMapResetAfterLoad() { g_distance_map_reset.store(true, std::memory_order_release); }
std::atomic<bool> g_near_live{true};          // false for the F7 set's "near hits" shot (5 cm rule off)
std::atomic<bool> g_surface_live{true};       // false for the F7 set's "no surface colours" shot
std::atomic<bool> g_distance_live{true};      // false for the F7 set's "no distance map" shot
std::atomic<bool> g_long_rays_live{false};    // true for the F7 set's "long rays" shot (range x 2.5)
std::atomic<bool> g_copies_keep_live{false};  // true for the F7 set's "with same-spot copies" shot
// World draws (and other draws) into depth targets other than the main view's, which the capture leaves
// out (OutsideMainView): shadow maps and the like. Off-screen work: do they carry objects we could use?
std::atomic<std::uint64_t> g_offview_world_draws{0u};
std::atomic<std::uint64_t> g_offview_other_draws{0u};
std::atomic<std::uint64_t> g_offview_last_key{0u};  // the last such world draw's depth target (w << 32 | h)
// Time budget (RtPocBudgetMs, URTI's refl_ms): 0 full quality, 1 no extra hops, 2 range x 0.75,
// 3 range x 0.5 (NoteTraceTime regulates it).
std::atomic<int> g_budget_level{0};
// F10 test key: the current test step (rt_poc.hpp ReflectionTestStep); 0 = everything on.
std::atomic<int> g_test_step{0};
// Set: clear the ghost table at the next SSR pass (the RT world space restarted).
std::atomic<bool> g_ghost_reset{false};
// The game's reflection resets seen by the RT pass's denoiser (NoteGameReflectionReset), per 5 s:
// restarted (real camera jump), kept with the camera's motion known, kept with it unknown, and the
// largest real move / turn at those frames.
std::atomic<std::uint32_t> g_game_resets_used{0u};
std::atomic<std::uint32_t> g_game_resets_late{0u};   // restarted when the jump was confirmed later (Dec 4 night)
// Camera switches (Dec 4 2026 night, the author: after a Ctrl switch "the reflections are incorrect for a second before
// fixing"; the log showed hundreds of new meshes per switch, 50 built per fill): a held camera jump (NoteCameraJumpHeld)
// gives the next fills the bigger build budget a scene reset gets (5x for 12 fills), so the new view's meshes are in
// the scene within a few frames. Test builds' dgi-refl-test.txt "cutboost=0" turns it off.
std::atomic<bool> g_cut_boost_request{false};
std::atomic<bool> g_cut_boost_live{true};
std::atomic<std::uint32_t> g_cut_boosts{0u};  // for the log
constexpr std::uint32_t kCutBoostFills = 12u;
// A fill this long after the previous one is a slow frame: no boosted build budget for it (Dec 7 2026).
constexpr std::uint64_t kSlowFillGapMs = 60u;
std::atomic<bool> g_late_cut_reset_live{true};       // "cutlate=" (test builds), on by default
std::atomic<std::uint32_t> g_game_resets_ignored{0u};
std::atomic<std::uint32_t> g_game_resets_unknown{0u};
std::atomic<std::uint32_t> g_game_reset_move_max_um{0u};
std::atomic<std::uint32_t> g_game_reset_turn_max_mdeg{0u};
// The matched camera against the predicted one (NoteCameraCheck), per 5 s: frames by kind, and the
// largest offsets of the matches that did not agree (kinds 1 and 2; 0.01 cm and 0.001 deg).
std::atomic<std::uint32_t> g_camera_check_kinds[7] = {};
std::atomic<std::uint32_t> g_camera_check_move_max{0u};
std::atomic<std::uint32_t> g_camera_check_turn_max{0u};
std::atomic<std::uint32_t> g_camera_check_run_max{0u};  // the longest run of predicted frames
std::atomic<std::uint32_t> g_camera_kind_last{99u};     // the latest frame's kind (the pop finder)
// The latest frame's disagreement between the chained camera and the game's (kinds 1 and 2 only, else
// 0): metres and radians. Such a frame's camera may be off by that much (RecordReflectionScene).
std::atomic<float> g_camera_off_move_last{0.f};
std::atomic<float> g_camera_off_turn_last{0.f};
// The latest frame's camera is a held jump (Dec 4 2026, ssr_capture.hpp jump_held): the game's camera was far
// from the chained one and the jump waits a frame to be confirmed, so at a real cut (Ctrl camera switch) this
// frame's camera is still the old one. RTAO traces nothing with it (WriteAoParams).
std::atomic<bool> g_camera_held_last{false};

// ---- Test-build diagnostics (Dec 4 2026, the author: "for the next test, can you make sure we have detailed logging to
// catch as much issues as we can"; rt_poc.hpp NoteStateChange / NoteSwitchEvent). Nothing runs outside the test
// builds. Lock order: g_diag_mutex is taken last (never held while taking g_scene_mutex or another lock).
struct DiagStateTrack {
  int last = -1;
  std::uint64_t since_ms = 0u;
  std::uint32_t logged_window = 0u;      // "state:" lines this 5-s window (at most kDiagStateLines)
  std::uint32_t suppressed_window = 0u;  // changes past that, for the overview line
  std::uint32_t changes_window = 0u;
};
constexpr std::uint32_t kDiagStateLines = 12u;
std::mutex g_diag_mutex;
std::array<DiagStateTrack, static_cast<std::size_t>(DiagState::kCount)> g_diag_states;
std::atomic<int> g_diag_state_fast[static_cast<std::size_t>(DiagState::kCount)] = {-1, -1, -1, -1};
// Camera switch reports (under g_diag_mutex; g_switch_open read without it first).
// Camera switches: 8 SSR passes; RT settings changes (Reflections Shown, RT GI / RTAO / shadows on or off): 20.
constexpr int kSwitchReportFrames = 8;
constexpr int kSettingsReportFrames = 20;
constexpr std::size_t kSwitchReportMaxChars = 12000u;
std::atomic<bool> g_switch_open{false};
std::uint32_t g_switch_id = 0u;
int g_switch_frame = 0;
int g_switch_frames_target = kSwitchReportFrames;
const char* g_switch_label = "camera switch";
std::uint64_t g_switch_start_ms = 0u;
std::string g_switch_text;
// The support pass: frames by path (rt_poc.hpp NoteSupportFrame), refusals.
std::atomic<std::uint32_t> g_support_frames[4] = {0u, 0u, 0u, 0u};
std::atomic<std::uint32_t> g_support_refused{0u};
// RT GI in the composite: history kept / restarted by reason (0-4), on this frame's image / an earlier one, on but no
// image (NoteGiFrame, NoteGiMissing).
std::atomic<std::uint32_t> g_gi_history_by[5] = {0u, 0u, 0u, 0u, 0u};
std::atomic<std::uint32_t> g_gi_image_new{0u}, g_gi_image_reused{0u}, g_gi_missing{0u};
std::uint64_t g_gi_last_image_tick = 0u;  // under g_diag_mutex

std::mutex g_scene_mutex;  // the scene, the pool and the SSR command buffers
Scene g_scene;
std::vector<DrawRecord> g_pool;
std::vector<std::uint64_t> g_pool_seq;
std::uint64_t g_submit_seq = 0u;
std::unordered_map<std::uint64_t, std::uint32_t> g_ssr_cbs;  // command buffer -> scene slot
// g_ssr_cbs has its own lock (taken inside g_scene_mutex where both are needed): resetting a command
// buffer no longer waits for a fill, which holds g_scene_mutex for milliseconds (Dec 1 review).
std::mutex g_ssr_cbs_mutex;
// RTAO (Dec 2). The game's AO pass runs on the async compute queue (family 2; RTAO test 1), in an earlier
// submit than the SSR pass that builds the scene on the graphics queue. RTAO therefore traces the last
// FINISHED scene (the previous frame's, built at its SSR pass), with its rays moved from this frame's view
// into that frame's (rt_poc TakeAoScene). The compute queue's AO waits for this frame's depth prepass on the
// graphics queue (a semaphore), whose signal covers all earlier graphics work: last frame's top-level build.
// The last scene filled and built at an SSR pass (under g_scene_mutex):
struct LastScene {
  bool valid = false;
  std::uint32_t slot = 0u;
  std::uint32_t record = 0u;
  std::uint64_t epoch = 0u;           // g_world_epoch when it was filled
  std::array<float, 16> view = {};    // its camera, RT world -> its view (column-major)
  std::uint64_t fill_ms = 0u;         // SteadyNowMs() of its fill (Dec 4 2026: RTAO takes no older scene)
};
LastScene g_last_scene;
// Restarts of the RT world space (RequestReflectionGhostReset): matrices of two epochs do not combine.
std::atomic<std::uint64_t> g_world_epoch{1u};
// The AO pass's command buffer -> where its submit writes the frame's view -> scene view matrix (under
// g_ssr_cbs_mutex, cleared when the command buffer is begun again).
struct AoParams {
  void* params = nullptr;  // 64 bytes in the AO pass's host-visible parameters: rows 0-2, then uvec4 info
  bool history = true;     // the RTAO history's camera step too (false: RT sun shadows, Dec 2: the scene step only)
  std::uint32_t slot = 0u;
  std::uint32_t record = 0u;
  std::uint64_t epoch = 0u;
  std::array<float, 16> view = {};
  bool scene_held = false;  // the traced scene's camera was a held jump (SceneSlot::camera_held)
};
std::unordered_map<std::uint64_t, AoParams> g_ao_param_cbs;

// Moving meshes are refit and rebuilt IN PLACE at the SSR pass (graphics queue), while this frame's RTAO pass (compute
// queue, submitted earlier) may still trace the last scene, which holds the same structures (Dec 2 code review Fix 8;
// Vulkan: a structure must not be written while a ray query reads it; a likely cause of MMU faults). Dec 5 2026:
// after the game's AO submit our hook signals a binary semaphore on the compute queue (its signal covers everything
// submitted earlier on that queue), and our next build submit waits for it before it writes any structure. The game's
// AO submit only waits for semaphores signalled before it (RTAO probe 4: "a wait never seen signalled in 0 frames"), so
// the wait cannot deadlock. A signal that no build consumed is consumed before the next one (binary semaphore rule).
// Dec 5 overnight review: a binary semaphore must also be unsignalled when its next signal EXECUTES, so a build that
// waits on "AO done" signals "build done", and the next "AO done" signal first waits for that (the GPU has then passed
// the build's wait). Neither chain can deadlock: each wait's signal was submitted before it.
VkSemaphore g_ao_done_semaphore = VK_NULL_HANDLE;     // made on first use, under g_ao_done_mutex
VkSemaphore g_build_done_semaphore = VK_NULL_HANDLE;  // signalled by a build that waited on g_ao_done_semaphore
std::mutex g_ao_done_mutex;
std::atomic<bool> g_ao_done_pending{false};     // a signal was submitted and no wait has taken it yet
std::atomic<bool> g_build_done_pending{false};  // the same for g_build_done_semaphore
thread_local bool t_submit_has_ao = false;   // this vkQueueSubmit holds an RTAO pass (OnSubmit)

// After a successful submit holding the game's AO pass, on its queue (ours to use inside the hook).
void AoDoneSignal(VkQueue queue) {
  const VkDevice device = g_device.load(std::memory_order_acquire);
  if (device == VK_NULL_HANDLE || g_vk.create_semaphore == nullptr || g_vk.queue_submit == nullptr) return;
  const std::lock_guard lock(g_ao_done_mutex);
  VkSemaphoreCreateInfo info = {};
  info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
  if (g_ao_done_semaphore == VK_NULL_HANDLE
      && g_vk.create_semaphore(device, &info, nullptr, &g_ao_done_semaphore) != VK_SUCCESS) {
    g_ao_done_semaphore = VK_NULL_HANDLE;
    return;
  }
  if (g_build_done_semaphore == VK_NULL_HANDLE
      && g_vk.create_semaphore(device, &info, nullptr, &g_build_done_semaphore) != VK_SUCCESS) {
    g_build_done_semaphore = VK_NULL_HANDLE;
    return;
  }
  // Batch 0 waits for what must be over before "AO done" may be signalled again (a binary semaphore must be unsignalled
  // when its signal executes, Dec 5 2026 overnight review): a signal no build waited for (taken here), and the last
  // build that did wait (its "build done" signal follows its wait, so the GPU has passed that wait). Batch 1 signals.
  const bool consume = g_ao_done_pending.exchange(false, std::memory_order_acq_rel);
  const bool after_build = g_build_done_pending.exchange(false, std::memory_order_acq_rel);
  const std::array<VkPipelineStageFlags, 2> stages = {VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                                      VK_PIPELINE_STAGE_ALL_COMMANDS_BIT};
  std::array<VkSemaphore, 2> waits = {};
  std::uint32_t wait_count = 0u;
  if (consume) waits[wait_count++] = g_ao_done_semaphore;
  if (after_build) waits[wait_count++] = g_build_done_semaphore;
  std::array<VkSubmitInfo, 2> batches = {};
  for (auto& b : batches) b.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  batches[0].waitSemaphoreCount = wait_count;
  batches[0].pWaitSemaphores = waits.data();
  batches[0].pWaitDstStageMask = stages.data();
  batches[1].signalSemaphoreCount = 1u;
  batches[1].pSignalSemaphores = &g_ao_done_semaphore;
  const VkSubmitInfo* first = wait_count != 0u ? &batches[0] : &batches[1];
  const std::uint32_t count = wait_count != 0u ? 2u : 1u;
  if (g_vk.queue_submit(queue, count, first, VK_NULL_HANDLE) == VK_SUCCESS) {
    g_ao_done_pending.store(true, std::memory_order_release);
  } else {
    // Nothing was submitted: the waits were not taken.
    if (consume) g_ao_done_pending.store(true, std::memory_order_release);
    if (after_build) g_build_done_pending.store(true, std::memory_order_release);
  }
}
// RTAO at camera cuts (Dec 4 2026; test builds' dgi-refl-test.txt "aocut=0" turns it off): no trace with a held
// jump's camera (that frame's, or the traced scene's), and the history restarts at a confirmed jump.
std::atomic<bool> g_ao_cut_skip_live{true};
// RTAO traces no scene older than this (Dec 4 2026: with RT reflections turned off nothing fills the scene, and
// the last one stayed in use for minutes, from wherever the camera was then).
constexpr std::uint64_t kAoSceneMaxAgeMs = 250u;
// (kAoParamsBytes: rt_poc.hpp, 128 since the RTAO history, Dec 2.)
// RTAO history (Dec 2): the camera of the last AO pass whose submit knew its camera (under g_scene_mutex), so
// the next one can move its pixels into that frame's view (detroit_ao_rt_history).
struct PrevAoView {
  bool valid = false;
  std::uint64_t epoch = 0u;
  std::array<float, 16> view = {};  // RT world -> that frame's view (column-major)
};
PrevAoView g_prev_ao_view;
struct AoStats {
  std::uint64_t taken = 0u, no_scene = 0u, written = 0u, stale_at_submit = 0u, no_camera = 0u;
  std::uint64_t history_written = 0u;  // submits that got the step to the previous AO frame's view
  double move_sum_m = 0.0, move_max_m = 0.0;  // how far the camera moved between the scene and the frame
  // Camera cuts (Dec 4 2026): frames not traced (held jump, or the scene's own camera was one), history
  // restarts at a confirmed jump; last finished scenes too old to trace (RT reflections turned off).
  std::uint64_t cut_trace_skipped = 0u, cut_history_dropped = 0u, scene_too_old = 0u;
};
AoStats g_ao_stats;  // under g_scene_mutex; logged and reset every 5 s
std::uint64_t g_motion_copies = 0u;
// RT specular occlusion (Dec 2): traced pixels, pixels it dimmed, their dimmed share x 255 (summed; logged and
// cleared with the "RT shadows:" line).
std::atomic<std::uint64_t> g_spec_occ_traced{0u}, g_spec_occ_pixels{0u}, g_spec_occ_share{0u};
// Memory fill samples left out as mostly reflection (Dec 4 2026, frame word 78; logged and cleared with the
// "colour memory" line).
std::atomic<std::uint64_t> g_memory_shiny_skipped{0u};
// First rays whose hit is marked mostly reflection (frame word 79), and first rays traced (word 1), for its share.
std::atomic<std::uint64_t> g_mirror_first_rays{0u}, g_mirror_traced{0u};
// Memory fill pixels on static surfaces by their motion (Dec 4 2026, frame words 80-83: under 0.25, 0.25-1, 1-4, 4+
// pixels of the SSR pass per frame; logged and cleared with the "colour memory" line), for rule 5's cut-off.
std::array<std::atomic<std::uint64_t>, 4> g_fill_motion{};
// RT GI probe (Dec 2): frame words 58-65 summed (logged and cleared with the "RT shadows:" line).
std::array<std::atomic<std::uint64_t>, 8> g_gi_probe{};
// RT GI (Dec 2): frame words 66-70 summed, and its GPU time (us) per traced frame (logged and cleared with the
// "RT shadows:" line).
std::array<std::atomic<std::uint64_t>, 12> g_gi_stats{};
std::atomic<std::uint64_t> g_gi_time_us{0u}, g_gi_time_samples{0u};  // RTAO history, under g_scene_mutex: motion-vector copies recorded (log)
std::atomic<std::uint64_t> g_secondaries_seen{0u};  // secondary command buffers executed (log)
std::atomic<std::uint64_t> g_submit2_seen{0u};      // vkQueueSubmit2 calls (log)

// ---- Cubemap probe (RtPoc=4, log only): frame order (under g_scene_mutex) ------------------------
// Per frame (present to present): the cubemap draws' CPU record order against the SSR pass's scene
// record, and their submits against the SSR command buffer's.
enum ProbeSsrState : std::uint8_t {
  kSsrEarlierSubmit,     // a cubemap draw was submitted in an earlier vkQueueSubmit this frame
  kSsrSameSubmitBefore,  // same vkQueueSubmit, its command buffer earlier in the list
  kSsrSameSubmitAfter,   // same vkQueueSubmit, later in the list
  kSsrInsideBefore,      // inside the SSR command buffer (or one it executes), recorded before the SSR pass
  kSsrInsideAfter,       // ... recorded after it
  kSsrNotSubmitted,      // recorded this frame, not submitted yet
  kSsrNone,              // no cubemap draw recorded this frame yet
  kSsrStates
};
constexpr std::array<const char*, kSsrStates> kSsrStateNames = {
    "earlier submit",         "same submit, earlier command buffer", "same submit, later command buffer",
    "inside it, before SSR",  "inside it, after SSR",                "recorded, not submitted yet",
    "none recorded yet"};

struct ProbeFrame {
  std::uint32_t submits = 0u;
  std::uint32_t capture_submits = 0u;  // cubemap draws submitted
  std::uint32_t capture_submit = 0u;   // the submit (1-based) of the first
  std::uint32_t capture_cb_index = UINT32_MAX;
  std::uint32_t capture_cb_count = 0u;
  bool capture_secondary = false;
  bool capture_in_ssr_cb = false;
  std::uint64_t capture_seq = 0u;
  std::uint64_t capture_record_frame = 0u;
  std::uint32_t ssr_records = 0u;
  std::uint64_t ssr_record_seq = 0u;  // the first SSR scene record's record order
  std::uint32_t ssr_submit = 0u;      // the submit (1-based) holding the first SSR command buffer
  std::uint32_t ssr_cb_index = 0u;
  std::uint32_t ssr_cb_count = 0u;
  int ssr_state = -1;
};

struct ProbeOrderWindow {
  std::uint64_t frames = 0u, draws = 0u;
  std::array<std::uint64_t, 4> frames_by_draws = {};  // 0, 1, 2, 3+ draws
  std::uint64_t submitted = 0u, primary = 0u, secondary = 0u, secondary_of_ssr = 0u, in_render_pass = 0u;
  std::uint64_t record_before = 0u, record_after = 0u, no_ssr_record = 0u;
  std::array<std::uint64_t, kSsrStates> ssr_states = {};
  std::uint64_t ssr_submits = 0u, recorded_by_ssr = 0u, submitted_by_ssr = 0u;
};

struct ProbeOrder {
  ProbeFrame frame;
  ProbeFrame last;
  std::uint32_t last_draws = 0u;
  std::uint64_t last_first_seq = 0u;
  ProbeOrderWindow window;
  std::uint64_t last_ssr_cb = 0u;
  std::uint64_t last_ssr_seq = 0u;
  std::uint64_t last_log_ms = 0u;
};

ProbeOrder g_probe_order;

struct ProbeSubmitted {
  std::shared_ptr<CbRecords> list;
  std::uint64_t command_buffer = 0u;
  std::uint64_t root = 0u;  // the submitted primary it belongs to (itself for a primary)
};

// RecordReflectionScene (under g_scene_mutex).
void ProbeNoteSsrRecordLocked(std::uint64_t command_buffer) {
  auto& p = g_probe_order;
  const std::uint64_t seq = g_probe_seq.fetch_add(1u, std::memory_order_relaxed) + 1u;
  if (p.frame.ssr_records++ == 0u) p.frame.ssr_record_seq = seq;
  p.last_ssr_cb = command_buffer;
  p.last_ssr_seq = seq;
}

// At the sampled draw's submit: do b52-b54 still hold what they held when the draw was recorded?
void ProbeCompareAtSubmit(std::uint64_t device, const CubemapCapture& c) {
  const std::lock_guard lock(g_probe_sample_mutex);
  auto& sm = g_probe_sample;
  if (!sm.valid || sm.submit_checked || sm.record_seq != c.record_seq) return;
  sm.submit_checked = true;
  std::string text = "; at its command buffer's submit:";
  const std::array<const std::vector<std::uint8_t>*, 3> before = {&sm.setup, &sm.pass, &sm.array};
  std::vector<std::uint8_t> now;
  for (std::size_t i = 0u; i < 3u; ++i) {
    if (sm.read[i] != kProbeReadOk) {
      text += std::format(" b{} not read at the draw;", 52u + i);
      continue;
    }
    now.assign(before[i]->size(), 0u);
    std::uint64_t mapped = 0u;
    const ProbeRead read = ProbeReadGame(device, sm.ubo[i], sm.dynamic[i], before[i]->size(), now.data(), &mapped,
                                         kProbeUboNames[i]);
    if (read != kProbeReadOk) {
      text += std::format(" b{} {};", 52u + i, kProbeReadNames[read]);
      continue;
    }
    std::size_t changed = 0u;
    for (std::size_t k = 0u; k < now.size(); ++k) changed += now[k] != (*before[i])[k] ? 1u : 0u;
    text += changed == 0u ? std::format(" b{} unchanged;", 52u + i)
                          : std::format(" b{} {} of {} bytes changed;", 52u + i, changed, now.size());
  }
  sm.submit_text = std::move(text);
}

// OnSubmit (under g_scene_mutex): `captured` are the submitted lists holding cubemap draws.
void ProbeOnSubmitLocked(VkDevice device, const std::vector<std::uint64_t>& command_buffers,
                         const std::vector<ProbeSubmitted>& captured) {
  auto& p = g_probe_order;
  ++p.frame.submits;
  std::uint32_t ssr_index = UINT32_MAX;
  std::uint64_t ssr_cb = 0u;
  const std::lock_guard ssr_lock(g_ssr_cbs_mutex);
  for (std::size_t i = 0u; i < command_buffers.size(); ++i) {
    if (g_ssr_cbs.count(command_buffers[i]) != 0u) {
      ssr_index = static_cast<std::uint32_t>(i);
      ssr_cb = command_buffers[i];
      break;
    }
  }
  const auto index_of = [&command_buffers](std::uint64_t cb) {
    for (std::size_t i = 0u; i < command_buffers.size(); ++i) {
      if (command_buffers[i] == cb) return static_cast<std::uint32_t>(i);
    }
    return UINT32_MAX;
  };
  std::uint32_t here = 0u;
  std::uint32_t first_index = UINT32_MAX;
  bool inside_before = false, inside_after = false;
  for (const auto& entry : captured) {
    const bool primary = entry.root == entry.command_buffer;
    const std::uint32_t root_index = index_of(entry.root);
    for (const auto& c : entry.list->cubemaps) {
      ++here;
      auto& w = p.window;
      ++w.submitted;
      ++(primary ? w.primary : w.secondary);
      if (!primary && ssr_cb != 0u && entry.root == ssr_cb) ++w.secondary_of_ssr;
      if (c.in_render_pass) ++w.in_render_pass;
      first_index = std::min(first_index, root_index);
      if (p.frame.capture_submits++ == 0u) {
        p.frame.capture_submit = p.frame.submits;
        p.frame.capture_cb_index = root_index;
        p.frame.capture_cb_count = static_cast<std::uint32_t>(command_buffers.size());
        p.frame.capture_secondary = !primary;
        p.frame.capture_in_ssr_cb = ssr_cb != 0u && entry.root == ssr_cb;
        p.frame.capture_seq = c.record_seq;
        p.frame.capture_record_frame = c.record_frame;
      }
      if (ssr_cb != 0u && entry.root == ssr_cb) {
        if (p.last_ssr_cb == ssr_cb && c.record_seq < p.last_ssr_seq) {
          inside_before = true;
        } else {
          inside_after = true;
        }
      }
      if (c.sampled) ProbeCompareAtSubmit(Opaque(device), c);
    }
  }
  if (ssr_index == UINT32_MAX || p.frame.ssr_submit != 0u) return;
  p.frame.ssr_submit = p.frame.submits;
  p.frame.ssr_cb_index = ssr_index;
  p.frame.ssr_cb_count = static_cast<std::uint32_t>(command_buffers.size());
  ProbeSsrState state = kSsrNone;
  if (p.frame.capture_submits > here) {
    state = kSsrEarlierSubmit;
  } else if (inside_before) {
    state = kSsrInsideBefore;
  } else if (inside_after) {
    state = kSsrInsideAfter;
  } else if (here > 0u) {
    state = first_index < ssr_index ? kSsrSameSubmitBefore : kSsrSameSubmitAfter;
  } else if (g_probe_frame_draws.load(std::memory_order_relaxed) > 0u) {
    state = kSsrNotSubmitted;
  }
  p.frame.ssr_state = state;
  auto& w = p.window;
  ++w.ssr_submits;
  ++w.ssr_states[state];
  if (state != kSsrNone) ++w.recorded_by_ssr;
  if (state <= kSsrInsideAfter) ++w.submitted_by_ssr;
}

void ProbeLogWindowLocked(std::uint64_t now) {
  auto& p = g_probe_order;
  const auto& w = p.window;
  const auto& f = p.last;
  std::string states;
  for (std::size_t i = 0u; i < kSsrStates; ++i) {
    states += std::format("{}{} {}", i == 0u ? "" : ", ", kSsrStateNames[i], w.ssr_states[i]);
  }
  std::string last = std::format("{} cubemap draw(s){}, {} SSR scene record(s){}, {} submits", p.last_draws,
                                 p.last_first_seq != 0u ? std::format(" (first at record #{})", p.last_first_seq)
                                                        : std::string(),
                                 f.ssr_records,
                                 f.ssr_record_seq != 0u ? std::format(" (first at record #{})", f.ssr_record_seq)
                                                        : std::string(),
                                 f.submits);
  if (f.capture_submits != 0u) {
    last += std::format("; cubemap draw #{} (recorded in frame {}) submitted in submit {} ({} command buffer {} of {}{})",
                        f.capture_seq, f.capture_record_frame, f.capture_submit,
                        f.capture_secondary ? "secondary of" : "primary",
                        f.capture_cb_index != UINT32_MAX ? std::to_string(f.capture_cb_index + 1u) : std::string("?"),
                        f.capture_cb_count, f.capture_in_ssr_cb ? ", the SSR command buffer" : "");
  } else {
    last += "; no cubemap draw submitted";
  }
  if (f.ssr_submit != 0u) {
    last += std::format("; SSR command buffer in submit {} (command buffer {} of {}): {}", f.ssr_submit,
                        f.ssr_cb_index + 1u, f.ssr_cb_count,
                        f.ssr_state >= 0 ? kSsrStateNames[static_cast<std::size_t>(f.ssr_state)] : "?");
  } else {
    last += "; no SSR command buffer submitted (screen-space view, or the trace not recorded)";
  }
  std::string failures;
  for (std::size_t i = 1u; i < kProbeReadKinds; ++i) {
    const std::uint64_t n = g_probe_read_counts[i].load(std::memory_order_relaxed);
    if (n != 0u) failures += std::format("{}{} {}", failures.empty() ? "" : ", ", kProbeReadNames[i], n);
  }
  Log(std::format(
      "cubemap probe: order over {} frames ({:.1f} s): cubemap draws {} (frames with 0/1/2/3+: {}/{}/{}/{}); "
      "submitted {}: primary {} ({} in a render pass begun there), secondary {} ({} executed by the SSR command "
      "buffer); CPU record order vs the SSR scene record of the frame: before {}, after {}, frames with a cubemap draw "
      "but no SSR record {}; at the SSR command buffer's submit ({} frames): {}; so this frame's cubemap draw was "
      "recorded by then in {} and submitted by then in {} of them; last frame: {}; constant-buffer read failures since "
      "start: {}",
      w.frames, static_cast<double>(now - p.last_log_ms) / 1000.0, w.draws, w.frames_by_draws[0], w.frames_by_draws[1],
      w.frames_by_draws[2], w.frames_by_draws[3], w.submitted, w.primary, w.in_render_pass, w.secondary,
      w.secondary_of_ssr, w.record_before, w.record_after, w.no_ssr_record, w.ssr_submits, states, w.recorded_by_ssr,
      w.submitted_by_ssr, last, failures.empty() ? std::string("none") : failures));
  // Descriptor writes over all tracked cubemap sets.
  ProbeWriteCounters wc;
  std::size_t tracked = 0u, templates = 0u, samplers = 0u, alive = 0u;
  {
    auto& t = Probe();
    const std::lock_guard lock(t.mutex);
    wc = t.window;
    t.window = {};
    tracked = t.sets.size();
    templates = t.templates.size();
    samplers = t.samplers.size();
    alive = t.alive_views.size();
  }
  const std::string writes = std::format(
      "; all cubemap sets over the 5 s: {} allocated (tracked now {}, evicted {}), b4 elements written plain {} / "
      "template {} / copy {} (copied from untracked sets or other bindings {}), highest index {}, an index got another "
      "view {} times, b4 views destroyed {}, elements past the layout's count {} (ignored); buffer descriptors {}, zone "
      "descriptors {}; samplers seen {}, views known alive {}, templates for candidate layouts {}",
      wc.sets_allocated, tracked, wc.evicted, wc.plain_elements, wc.template_elements, wc.copy_elements,
      wc.copy_unknown, wc.any_index ? std::to_string(wc.max_index) : std::string("-"), wc.view_changes,
      wc.views_destroyed, wc.beyond, wc.buffer_writes, wc.zone_writes, samplers, alive, templates);
  const std::lock_guard lock(g_probe_sample_mutex);
  auto& sm = g_probe_sample;
  if (!sm.valid) {
    Log("cubemap probe: no cubemap draw (pixel shader 0x32EC9A05) since the last sample" + writes);
    return;
  }
  Log(sm.capture_text + (sm.submit_checked ? sm.submit_text : std::string("; its command buffer was not seen at a submit")));
  Log(sm.b4_text + writes);
  Log(sm.ibl_text);
  if (!sm.probes_text.empty()) Log(sm.probes_text);
  sm.valid = false;
}

// OnPresent (under g_scene_mutex): ends the frame; logs every 5 s, then asks for a new sample.
void ProbeOnPresentLocked() {
  auto& p = g_probe_order;
  const std::uint32_t draws = g_probe_frame_draws.exchange(0u, std::memory_order_relaxed);
  const std::uint64_t first_seq = g_probe_frame_first_seq.exchange(0u, std::memory_order_relaxed);
  auto& w = p.window;
  ++w.frames;
  w.draws += draws;
  ++w.frames_by_draws[std::min<std::uint32_t>(draws, 3u)];
  if (draws > 0u) {
    if (p.frame.ssr_records == 0u) {
      ++w.no_ssr_record;
    } else if (first_seq != 0u && first_seq < p.frame.ssr_record_seq) {
      ++w.record_before;
    } else {
      ++w.record_after;
    }
  }
  p.last = p.frame;
  p.last_draws = draws;
  p.last_first_seq = first_seq;
  p.frame = {};
  const std::uint64_t now = NowMs();
  if (p.last_log_ms == 0u) {
    p.last_log_ms = now;
    g_probe_want_view.store(true, std::memory_order_relaxed);
    g_probe_want_sample.store(true, std::memory_order_release);
    return;
  }
  if (now - p.last_log_ms < 5000u) return;
  ProbeLogWindowLocked(now);
  p.window = {};
  p.last_log_ms = now;
  g_probe_want_view.store(true, std::memory_order_relaxed);
  g_probe_want_sample.store(true, std::memory_order_release);
}

// ---- RTAO probe (Dec 1 evening, log only) ---------------------------------------------------------
// Where the game's AO pass (HBAO dispatch 0x2D2071B2, ao_capture.hpp) sits in each frame against the SSR
// pass that builds the RT scene today: same command buffer, same submit, an earlier submit... and how
// many of the frame's draw records were submitted by then. Decides which scene RTAO can trace (handoff 8,
// section 9: build the scene at the AO pass, or trace last frame's).
enum AoRelation : std::uint8_t {
  kAoInsideBefore,       // inside the SSR command buffer (or a secondary it executes), recorded before the SSR pass
  kAoInsideAfter,        // ... recorded after it
  kAoSameSubmitEarlier,  // same vkQueueSubmit, its command buffer earlier in the list
  kAoSameSubmitLater,    // same vkQueueSubmit, later in the list
  kAoEarlierSubmit,      // an earlier vkQueueSubmit of the frame
  kAoLaterSubmit,        // a later vkQueueSubmit of the frame
  kAoWithoutSsr,         // an AO pass submitted, no SSR command buffer this frame
  kSsrWithoutAo,         // an SSR command buffer submitted, no AO pass this frame
  kAoRelations
};
constexpr std::array<const char*, kAoRelations> kAoRelationNames = {
    "in the SSR command buffer before the SSR pass", "in the SSR command buffer after it",
    "same submit, earlier command buffer",           "same submit, later command buffer",
    "an earlier submit",                             "a later submit",
    "AO without an SSR submit",                      "SSR without an AO pass"};

struct AoProbeRecord {
  std::uint64_t command_buffer = 0u;
  std::uint64_t seq = 0u;  // CPU record order (g_probe_seq, shared with the SSR scene records)
};
std::mutex g_ao_probe_mutex;                // the record side (the game's recording threads)
std::vector<AoProbeRecord> g_ao_recorded;   // AO dispatches recorded, not yet seen at a submit
std::uint64_t g_ao_unmatched = 0u;          // dropped from g_ao_recorded without a submit (log)
std::atomic<std::uint64_t> g_ao_recorded_count{0u};

// RTAO probe 4 (Dec 2, log only): would the AO pass (async compute) have this frame's motion vectors? The
// game's motion-vector image as bound at its SSR pass (binding 10), the render passes that draw into it (ended,
// not yet submitted; under g_ao_probe_mutex), and the semaphores of every submit (under g_scene_mutex): the AO
// submit waits for a graphics submit, whose signal covers everything submitted before it on that queue.
std::atomic<std::uint64_t> g_mv_image{0u};  // the last one seen
// The last 4 different ones (a game that alternates two images per frame is still caught).
std::array<std::atomic<std::uint64_t>, 4> g_mv_images{};
std::atomic<std::uint32_t> g_mv_images_next{0u};
std::atomic<std::uint64_t> g_mv_image_desc{0u};  // width | height << 16 | format << 32
std::atomic<std::uint64_t> g_mv_image_changes{0u};  // images not among the last 4
struct MvProbeRecord {
  std::uint64_t command_buffer = 0u;
  std::uint64_t world_draws = 0u;  // the world draw records inside it (its secondaries' included)
  bool main_depth = false;
};
std::vector<MvProbeRecord> g_mv_recorded;
struct SubmitSync {  // one vkQueueSubmit(2) call's semaphores
  std::vector<std::pair<std::uint64_t, std::uint64_t>> waits;    // semaphore, value (0: binary / none given)
  std::vector<std::pair<std::uint64_t, std::uint64_t>> signals;
};
struct SemaphoreSignal {
  std::uint64_t value = 0u;
  std::uint64_t seq = 0u;    // g_submit_seq of the signalling submit
  std::uint32_t queue = 0u;  // its queue id
};
std::unordered_map<std::uint64_t, std::vector<SemaphoreSignal>> g_semaphore_signals;  // last 8 per semaphore
std::unordered_map<std::uint64_t, std::uint32_t> g_queue_ids;                         // VkQueue -> 1, 2, ...

struct AoProbeFrame {
  std::uint32_t submits = 0u;
  std::uint64_t records = 0u;            // draw records submitted this frame so far
  std::uint32_t ao_dispatches = 0u;      // AO dispatches submitted this frame
  std::uint32_t ao_submit = 0u;          // 1-based submit holding the first one
  std::uint32_t ao_index = 0u, ao_count = 0u;  // its submitted (primary) command buffer, of how many
  bool ao_secondary = false;
  std::uint64_t ao_root = 0u, ao_seq = 0u;
  bool ssr_recorded_by_ao_submit = false;  // the SSR scene record (CPU) came after the AO record and before its submit
  std::uint64_t records_at_ao = 0u;
  std::uint32_t ssr_submit = 0u, ssr_index = 0u, ssr_count = 0u;
  std::uint64_t ssr_root = 0u, ssr_seq = 0u;
  std::uint64_t records_at_ssr = 0u;
  std::uint64_t ao_submit_seq = 0u;  // g_submit_seq of the AO submit (the fill sorts its records by it)
  // Probe 4 (Dec 2): the motion-vector passes submitted this frame, and what the AO submit waits for.
  std::uint32_t mv_passes = 0u;
  std::uint64_t mv_world_draws = 0u;
  std::uint32_t mv_main_depth = 0u;
  std::uint64_t mv_last_seq = 0u;    // g_submit_seq of the last submit holding one
  std::uint32_t mv_last_queue = 0u;
  bool mv_after_ao_submit = false;   // one came in a later submit than the AO's
  std::uint32_t ao_queue = 0u;
  std::uint32_t ao_waits = 0u;       // semaphores the AO submit waits for
  bool ao_wait_unresolved = false;   // one of them was never seen signalled
  std::uint64_t ao_wait_seq = 0u;    // the latest submit that signalled one of them
  std::uint32_t ao_wait_queue = 0u;
};
// Probe 4 per-frame outcomes.
enum MvRelation : std::uint8_t {
  kMvReadyEarlier,  // drawn in an earlier submit (same queue) than the one the AO waits for
  kMvReadySame,     // drawn in the submit the AO waits for
  kMvNotReady,      // drawn after it
  kMvOtherQueue,    // drawn on another queue than the AO's wait
  kMvWaitUnknown,   // the AO submit waits for nothing traced
  kMvNone,          // no motion-vector pass seen this frame
  kMvNoAo,          // no AO pass this frame
  kMvRelations
};

struct AoProbeWindow {
  std::uint64_t frames = 0u, recorded = 0u, submitted = 0u, secondary = 0u, frames_with_two_or_more = 0u;
  std::array<std::uint64_t, kAoRelations> relations = {};
  std::uint64_t both = 0u, ssr_recorded_by_ao_submit = 0u, submit_gap = 0u;
  std::uint64_t records_at_ao = 0u, records_at_ssr = 0u, submits = 0u;
  // Probe 2 (Dec 2): the fill's placed objects (FillScene) by where their draw was submitted. "early" =
  // by the AO submit (a fill there would have them), "late" = only after it; of the late ones: moving,
  // the same object (matrices buffer + object number) or the same matrix as an early one (another mesh
  // of an object already there, e.g. a prepass stream), and later draws dropped as duplicates.
  std::uint64_t fills = 0u, early = 0u, late = 0u, late_moving = 0u, late_same_object = 0u, late_same_matrix = 0u,
                late_duplicates = 0u, early_duplicates = 0u;
  std::unordered_map<std::uint32_t, std::uint64_t> late_shaders;  // vertex shader -> late-only objects
  // Probe 3 (Dec 2): of the late objects, how their mesh compares with the early meshes of the same matrix:
  // the same indices (buffer, offset, count: the same triangles, another position stream: a duplicate),
  // only the same index count, or another part of the object; no early mesh of that matrix at all. Depth
  // test EQUAL (a main pass after a prepass) among early / late; stride pairs (early -> late) of the same-
  // indices ones.
  std::uint64_t late_same_indices = 0u, late_same_indices_same_positions = 0u, late_same_count = 0u,
                late_other_part = 0u, late_no_early_mesh = 0u, early_equal = 0u, late_equal = 0u;
  std::unordered_map<std::uint64_t, std::uint64_t> stride_pairs;
  // Probe 4 (Dec 2): motion vectors against the AO pass.
  std::uint64_t mv_frames = 0u, mv_passes = 0u, mv_world_draws = 0u, mv_main_depth = 0u, mv_after_ao_submit = 0u;
  std::array<std::uint64_t, kMvRelations> mv_relations = {};
  std::uint64_t ao_wait_frames = 0u, ao_wait_gap = 0u, ao_waits = 0u, ao_wait_unresolved = 0u, ao_frames = 0u;
  std::uint64_t mv_queue = 0u, ao_queue = 0u, ao_wait_queue = 0u;  // the last ones seen
};

struct AoProbe {
  AoProbeFrame frame;
  AoProbeFrame last;
  int last_relation = -1;
  AoProbeWindow window;
  std::uint64_t last_log_ms = 0u;
};
AoProbe g_ao_probe;  // under g_scene_mutex

// Probe 4 (under g_scene_mutex): a small id per queue, in the order they first submit.
std::uint32_t QueueIdLocked(VkQueue queue) {
  auto& id = g_queue_ids[reinterpret_cast<std::uint64_t>(queue)];
  if (id == 0u) id = static_cast<std::uint32_t>(g_queue_ids.size());
  return id;
}

// Probe 4 (OnSubmit, under g_scene_mutex, before AoProbeOnSubmitLocked): the motion-vector passes in this submit.
void MvProbeOnSubmitLocked(const std::vector<std::uint64_t>& expanded, std::uint32_t queue_id) {
  std::vector<MvProbeRecord> matched;
  {
    const std::lock_guard lock(g_ao_probe_mutex);
    if (g_mv_recorded.empty()) return;
    for (auto it = g_mv_recorded.begin(); it != g_mv_recorded.end();) {
      if (std::find(expanded.begin(), expanded.end(), it->command_buffer) != expanded.end()) {
        matched.push_back(*it);
        it = g_mv_recorded.erase(it);
      } else {
        ++it;
      }
    }
  }
  auto& f = g_ao_probe.frame;
  for (const auto& m : matched) {
    ++f.mv_passes;
    f.mv_world_draws += m.world_draws;
    if (m.main_depth) ++f.mv_main_depth;
    f.mv_last_seq = g_submit_seq;
    f.mv_last_queue = queue_id;
    if (f.ao_submit != 0u) f.mv_after_ao_submit = true;
  }
}

// Probe 4 (OnSubmit, under g_scene_mutex, after the probes): this submit's semaphore signals.
void RecordSignalsLocked(std::uint32_t queue_id, const SubmitSync& sync) {
  if (g_semaphore_signals.size() > 4096u) g_semaphore_signals.clear();
  for (const auto& [semaphore, value] : sync.signals) {
    auto& list = g_semaphore_signals[semaphore];
    list.push_back({value, g_submit_seq, queue_id});
    if (list.size() > 8u) list.erase(list.begin());
  }
}

// OnSubmit (under g_scene_mutex), before anything else: `expanded` are the submitted command buffers and
// the secondaries they execute, `roots` the submitted primary each belongs to (same order). Probe 4: the
// submit's queue id and semaphores.
void AoProbeOnSubmitLocked(const std::vector<std::uint64_t>& command_buffers, const std::vector<std::uint64_t>& expanded,
                           const std::vector<std::uint64_t>& roots, std::uint64_t records, std::uint32_t queue_id,
                           const SubmitSync& sync) {
  auto& f = g_ao_probe.frame;
  ++f.submits;
  f.records += records;
  const auto primary_index = [&command_buffers](std::uint64_t cb) {
    for (std::size_t i = 0u; i < command_buffers.size(); ++i) {
      if (command_buffers[i] == cb) return static_cast<std::uint32_t>(i);
    }
    return UINT32_MAX;
  };
  // The SSR command buffer (a primary: the fill looks it up among the submitted ones).
  const auto& order = g_probe_order;
  if (f.ssr_submit == 0u) {
    const std::lock_guard ssr_lock(g_ssr_cbs_mutex);
    for (std::size_t i = 0u; i < command_buffers.size(); ++i) {
      if (g_ssr_cbs.count(command_buffers[i]) == 0u) continue;
      f.ssr_submit = f.submits;
      f.ssr_index = static_cast<std::uint32_t>(i);
      f.ssr_count = static_cast<std::uint32_t>(command_buffers.size());
      f.ssr_root = command_buffers[i];
      f.ssr_seq = order.last_ssr_cb == command_buffers[i] ? order.last_ssr_seq : 0u;
      f.records_at_ssr = f.records;
      break;
    }
  }
  std::vector<AoProbeRecord> matched;
  {
    const std::lock_guard lock(g_ao_probe_mutex);
    if (g_ao_recorded.empty()) return;
    for (auto it = g_ao_recorded.begin(); it != g_ao_recorded.end();) {
      if (std::find(expanded.begin(), expanded.end(), it->command_buffer) != expanded.end()) {
        matched.push_back(*it);
        it = g_ao_recorded.erase(it);
      } else {
        ++it;
      }
    }
  }
  for (const auto& m : matched) {
    ++g_ao_probe.window.submitted;
    ++f.ao_dispatches;
    std::uint64_t root = m.command_buffer;
    for (std::size_t i = 0u; i < expanded.size(); ++i) {
      if (expanded[i] == m.command_buffer) {
        root = roots[i];
        break;
      }
    }
    const bool secondary = root != m.command_buffer;
    if (secondary) ++g_ao_probe.window.secondary;
    if (f.ao_submit != 0u) continue;
    f.ao_submit = f.submits;
    f.ao_index = primary_index(root);
    f.ao_count = static_cast<std::uint32_t>(command_buffers.size());
    f.ao_secondary = secondary;
    f.ao_root = root;
    f.ao_seq = m.seq;
    f.ssr_recorded_by_ao_submit = order.last_ssr_seq > m.seq;
    f.records_at_ao = f.records;
    f.ao_submit_seq = g_submit_seq;
    // Probe 4: the submits whose signals this one waits for (binary: the last signal; timeline: the first
    // signal reaching the value).
    f.ao_queue = queue_id;
    f.ao_waits = static_cast<std::uint32_t>(sync.waits.size());
    for (const auto& [semaphore, value] : sync.waits) {
      const auto found = g_semaphore_signals.find(semaphore);
      const SemaphoreSignal* hit = nullptr;
      if (found != g_semaphore_signals.end() && !found->second.empty()) {
        const auto& list = found->second;
        const bool timeline = std::any_of(list.begin(), list.end(), [](const SemaphoreSignal& s) { return s.value != 0u; });
        if (!timeline || value == 0u) {
          hit = &list.back();
        } else {
          for (const auto& s : list) {
            if (s.value >= value) {
              hit = &s;
              break;
            }
          }
        }
      }
      if (hit == nullptr) {
        f.ao_wait_unresolved = true;
        continue;
      }
      if (hit->seq > f.ao_wait_seq) {
        f.ao_wait_seq = hit->seq;
        f.ao_wait_queue = hit->queue;
      }
    }
  }
}

// OnPresent (under g_scene_mutex): ends the frame; logs every 5 s.
void AoProbeOnPresentLocked() {
  auto& probe = g_ao_probe;
  const auto& f = probe.frame;
  auto& w = probe.window;
  ++w.frames;
  w.submits += f.submits;
  if (f.ao_dispatches >= 2u) ++w.frames_with_two_or_more;
  int relation = -1;
  if (f.ao_submit != 0u && f.ssr_submit != 0u) {
    if (f.ao_submit == f.ssr_submit) {
      if (f.ao_root == f.ssr_root) {
        relation = f.ssr_seq != 0u && f.ao_seq < f.ssr_seq ? kAoInsideBefore : kAoInsideAfter;
      } else {
        relation = f.ao_index < f.ssr_index ? kAoSameSubmitEarlier : kAoSameSubmitLater;
      }
    } else {
      relation = f.ao_submit < f.ssr_submit ? kAoEarlierSubmit : kAoLaterSubmit;
    }
    ++w.both;
    if (f.ssr_recorded_by_ao_submit) ++w.ssr_recorded_by_ao_submit;
    if (f.ssr_submit > f.ao_submit) w.submit_gap += f.ssr_submit - f.ao_submit;
    w.records_at_ao += f.records_at_ao;
    w.records_at_ssr += f.records_at_ssr;
  } else if (f.ao_submit != 0u) {
    relation = kAoWithoutSsr;
  } else if (f.ssr_submit != 0u) {
    relation = kSsrWithoutAo;
  }
  if (relation >= 0) ++w.relations[static_cast<std::size_t>(relation)];
  {
    // Probe 4: were this frame's motion vectors drawn before what the AO submit waits for?
    MvRelation mv = kMvNoAo;
    if (f.ao_submit != 0u) {
      ++w.ao_frames;
      if (f.mv_passes == 0u) {
        mv = kMvNone;
      } else if (f.ao_wait_seq == 0u) {
        mv = kMvWaitUnknown;
      } else if (f.mv_last_queue != f.ao_wait_queue) {
        mv = kMvOtherQueue;
      } else if (f.mv_last_seq < f.ao_wait_seq) {
        mv = kMvReadyEarlier;
      } else if (f.mv_last_seq == f.ao_wait_seq) {
        mv = kMvReadySame;
      } else {
        mv = kMvNotReady;
      }
      w.ao_waits += f.ao_waits;
      if (f.ao_wait_unresolved) ++w.ao_wait_unresolved;
      if (f.ao_wait_seq != 0u) {
        ++w.ao_wait_frames;
        w.ao_wait_gap += f.ao_submit_seq - f.ao_wait_seq;
        w.ao_wait_queue = f.ao_wait_queue;
      }
      w.ao_queue = f.ao_queue;
    }
    ++w.mv_relations[mv];
    if (f.mv_passes != 0u) {
      ++w.mv_frames;
      w.mv_passes += f.mv_passes;
      w.mv_world_draws += f.mv_world_draws;
      w.mv_main_depth += f.mv_main_depth;
      if (f.mv_after_ao_submit) ++w.mv_after_ao_submit;
      w.mv_queue = f.mv_last_queue;
    }
  }
  probe.last = f;
  probe.last_relation = relation;
  probe.frame = {};
  const std::uint64_t now = NowMs();
  if (probe.last_log_ms == 0u) {
    probe.last_log_ms = now;
    w = {};
    return;
  }
  if (now - probe.last_log_ms < 5000u) return;
  w.recorded = g_ao_recorded_count.exchange(0u, std::memory_order_relaxed);
  std::uint64_t unmatched = 0u;
  std::size_t waiting = 0u;
  {
    const std::lock_guard lock(g_ao_probe_mutex);
    unmatched = g_ao_unmatched;
    g_ao_unmatched = 0u;
    waiting = g_ao_recorded.size();
  }
  std::string relations;
  for (std::size_t i = 0u; i < kAoRelations; ++i) {
    relations += std::format("{}{} {}", i == 0u ? "" : ", ", kAoRelationNames[i], w.relations[i]);
  }
  const double both = static_cast<double>(std::max<std::uint64_t>(w.both, 1u));
  const auto& l = probe.last;
  std::string last = "no AO pass submitted";
  if (l.ao_submit != 0u) {
    last = std::format("AO in submit {} of {} ({} command buffer {} of {})", l.ao_submit, l.submits,
                       l.ao_secondary ? "a secondary of" : "primary", l.ao_index != UINT32_MAX ? l.ao_index + 1u : 0u,
                       l.ao_count);
  }
  last += l.ssr_submit != 0u ? std::format(", SSR in submit {} (command buffer {} of {})", l.ssr_submit,
                                           l.ssr_index + 1u, l.ssr_count)
                             : std::string(", no SSR submit");
  if (probe.last_relation >= 0) last += std::format(": {}", kAoRelationNames[static_cast<std::size_t>(probe.last_relation)]);
  {
    // Probe 2: would a fill at the AO submit have the scene?
    const double fills = static_cast<double>(std::max<std::uint64_t>(w.fills, 1u));
    std::vector<std::pair<std::uint64_t, std::uint32_t>> shaders;
    for (const auto& [hash, n] : w.late_shaders) shaders.emplace_back(n, hash);
    std::sort(shaders.begin(), shaders.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    std::string top;
    for (std::size_t i = 0u; i < shaders.size() && i < 6u; ++i) {
      top += std::format("{}0x{:08X} {:.0f}", i == 0u ? "" : ", ", shaders[i].second,
                         static_cast<double>(shaders[i].first) / fills);
    }
    TestLog(std::format(
        "RTAO probe 2: placed objects per fill over {} fills: {:.0f} from draws submitted by the AO submit, {:.0f} only "
        "from later draws ({:.0f} moving; {:.0f} the same object as an earlier one, {:.0f} the same matrix as an "
        "earlier one); draws dropped as the same mesh at the same place: {:.0f} later, {:.0f} earlier; later-only "
        "objects by vertex shader (per fill): {}",
        w.fills, static_cast<double>(w.early) / fills, static_cast<double>(w.late) / fills,
        static_cast<double>(w.late_moving) / fills, static_cast<double>(w.late_same_object) / fills,
        static_cast<double>(w.late_same_matrix) / fills, static_cast<double>(w.late_duplicates) / fills,
        static_cast<double>(w.early_duplicates) / fills, top.empty() ? std::string("none") : top));
    std::vector<std::pair<std::uint64_t, std::uint64_t>> strides;
    for (const auto& [pair, n] : w.stride_pairs) strides.emplace_back(n, pair);
    std::sort(strides.begin(), strides.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    std::string stride_text;
    for (std::size_t i = 0u; i < strides.size() && i < 4u; ++i) {
      stride_text += std::format("{}{} -> {} bytes {:.0f}", i == 0u ? "" : ", ", strides[i].second >> 32u,
                                 strides[i].second & 0xFFFFFFFFu, static_cast<double>(strides[i].first) / fills);
    }
    TestLog(std::format(
        "RTAO probe 3: the later-only objects per fill against the earlier meshes of the same matrix: the same "
        "indices (the same triangles) {:.0f} (of them the same position buffer {:.0f}), only the same index count "
        "{:.0f}, another part {:.0f}, no earlier mesh with that matrix {:.0f}; depth test EQUAL: earlier {:.0f} of "
        "{:.0f}, later-only {:.0f} of {:.0f}; vertex sizes of the same-indices ones (earlier -> later): {}",
        static_cast<double>(w.late_same_indices) / fills, static_cast<double>(w.late_same_indices_same_positions) / fills,
        static_cast<double>(w.late_same_count) / fills, static_cast<double>(w.late_other_part) / fills,
        static_cast<double>(w.late_no_early_mesh) / fills, static_cast<double>(w.early_equal) / fills,
        static_cast<double>(w.early) / fills, static_cast<double>(w.late_equal) / fills,
        static_cast<double>(w.late) / fills, stride_text.empty() ? std::string("none") : stride_text));
  }
  {
    // Probe 4 (Dec 2): the game's motion vectors against the AO pass.
    const std::uint64_t desc = g_mv_image_desc.load(std::memory_order_relaxed);
    const double mv_frames = static_cast<double>(std::max<std::uint64_t>(w.mv_frames, 1u));
    const double ao_frames = static_cast<double>(std::max<std::uint64_t>(w.ao_frames, 1u));
    std::string queues = std::format("queues seen {}", g_queue_ids.size());
    TestLog(std::format(
        "RTAO probe 4: the game's motion vectors (its SSR pass's binding 10: image 0x{:X}, {}x{}, format {}, an image "
        "not among the last 4 seen {} times): drawn into in {} of {} frames ({:.2f} render passes per such frame, {:.0f} world "
        "draws in them, with the main depth target {:.2f}), some submitted after the AO pass's submit in {} frames; "
        "the AO submit (queue {}) waits for {:.2f} semaphores per frame, the latest signalled {:.1f} submits before it "
        "(queue {}; a wait never seen signalled in {} frames); motion vectors READY for the AO pass: drawn in an "
        "earlier submit than the one it waits for {}, in that very submit {}; NOT READY (drawn after it) {}; drawn on "
        "another queue (motion vectors on queue {}) {}; AO wait not traced {}; no motion-vector pass seen {}; no AO "
        "pass {}; {}",
        g_mv_image.load(std::memory_order_relaxed), desc & 0xFFFFu, (desc >> 16u) & 0xFFFFu, desc >> 32u,
        g_mv_image_changes.exchange(0u, std::memory_order_relaxed), w.mv_frames, w.frames,
        static_cast<double>(w.mv_passes) / mv_frames, static_cast<double>(w.mv_world_draws) / mv_frames,
        static_cast<double>(w.mv_main_depth) / mv_frames, w.mv_after_ao_submit, w.ao_queue,
        static_cast<double>(w.ao_waits) / ao_frames,
        w.ao_wait_frames != 0u ? static_cast<double>(w.ao_wait_gap) / static_cast<double>(w.ao_wait_frames) : 0.0,
        w.ao_wait_queue, w.ao_wait_unresolved, w.mv_relations[kMvReadyEarlier], w.mv_relations[kMvReadySame],
        w.mv_relations[kMvNotReady], w.mv_queue, w.mv_relations[kMvOtherQueue], w.mv_relations[kMvWaitUnknown],
        w.mv_relations[kMvNone], w.mv_relations[kMvNoAo], queues));
  }
  TestLog(std::format(
      "RTAO probe: the game's AO pass over {} frames ({:.1f} s): AO dispatches recorded {}, submitted {} ({} in "
      "secondary command buffers), frames with 2 or more {}, recorded but never submitted {} (waiting now {}); "
      "against the SSR pass: {}; in the {} frames with both: the SSR scene record was already recorded when the AO "
      "command buffer was submitted in {}, the SSR submit came {:.2f} submits later on average, draw records "
      "submitted by the AO submit {:.0f} vs by the SSR submit {:.0f} ({:.0f} %); submits per frame {:.2f}; last "
      "frame: {}",
      w.frames, static_cast<double>(now - probe.last_log_ms) / 1000.0, w.recorded, w.submitted, w.secondary,
      w.frames_with_two_or_more, unmatched, waiting, relations, w.both, w.ssr_recorded_by_ao_submit,
      static_cast<double>(w.submit_gap) / both, static_cast<double>(w.records_at_ao) / both,
      static_cast<double>(w.records_at_ssr) / both,
      w.records_at_ssr != 0u ? 100.0 * static_cast<double>(w.records_at_ao) / static_cast<double>(w.records_at_ssr) : 0.0,
      w.frames != 0u ? static_cast<double>(w.submits) / static_cast<double>(w.frames) : 0.0, last));
  w = {};
  probe.last_log_ms = now;
}

[[nodiscard]] VkAccelerationStructureBuildGeometryInfoKHR TlasBuildInfo(const SceneSlot& slot,
                                                                      VkAccelerationStructureGeometryKHR* geometry) {
  *geometry = {};
  geometry->sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
  geometry->geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
  geometry->geometry.instances.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
  geometry->geometry.instances.data.deviceAddress = slot.instances.address;
  VkAccelerationStructureBuildGeometryInfoKHR build = {};
  build.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
  build.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
  build.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
  build.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
  build.geometryCount = 1u;
  build.pGeometries = geometry;
  build.dstAccelerationStructure = slot.tlas;
  return build;
}

// Under g_scene_mutex. The parts that do not depend on the game's SSR layout.
[[nodiscard]] bool EnsureScene(VkDevice device) {
  auto& sc = g_scene;
  if (sc.ready) return true;
  if (sc.failed || device == VK_NULL_HANDLE || !g_ray_tracing_ready.load(std::memory_order_acquire)) return false;
  sc.failed = true;  // until everything below worked
  sc.structures.usage = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
  sc.structures.chunk_bytes = kStructureChunkBytes;
  sc.structures.cap = kMaxSceneBytes;
  sc.structures.alignment = kAsAlignment;
  sc.structures.what = "scene structures";
  sc.index_pool.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT
                        | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
  sc.index_pool.chunk_bytes = kIndexChunkBytes;
  sc.index_pool.cap = kMaxIndexBytes;
  sc.index_pool.alignment = 16u;
  sc.index_pool.what = "scene indices";
  // 0 top level, 1 jobs, 2 instances, 3 colour memory, 4 its counters, 5 the frame (camera, ghost
  // settings), 6 the ghost table, 7 the alive table, 8 the object colours (Dec 1), 9 the moving
  // instances' distances (review R1), 10 the frame's motion vectors (RTAO history, Dec 2).
  const std::array<VkDescriptorSetLayoutBinding, 11> bindings = {{
      {0u, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
      {1u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
      {2u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
      {3u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
      {4u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
      {5u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
      {6u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
      {7u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
      {8u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
      {9u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
      {10u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
  }};
  VkDescriptorSetLayoutCreateInfo set_info = {};
  set_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  set_info.bindingCount = static_cast<std::uint32_t>(bindings.size());
  set_info.pBindings = bindings.data();
  if (g_vk.create_set_layout(device, &set_info, nullptr, &sc.set_layout) != VK_SUCCESS) {
    Log("reflections: could not create the scene's descriptor layout");
    return false;
  }
  const std::array<VkDescriptorPoolSize, 2> sizes = {{
      {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, kSceneSlots},
      {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 10u * kSceneSlots},
  }};
  VkDescriptorPoolCreateInfo pool = {};
  pool.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
  pool.maxSets = kSceneSlots;
  pool.poolSizeCount = static_cast<std::uint32_t>(sizes.size());
  pool.pPoolSizes = sizes.data();
  if (g_vk.create_descriptor_pool(device, &pool, nullptr, &sc.pool) != VK_SUCCESS) return false;
  // Colour memory (cleared on the GPU at the first SSR pass: g_memory_reset starts set).
  // Cells, then this frame's sums per cell (SHaRC-style averaging, detroit_rt_common.glsli RtMemory):
  // 2 x 64 MB = 128 MiB, Vulkan's guaranteed maxStorageBufferRange.
  if (!CreateGpuBuffer(device, kMemoryCells * 32u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                       false, &sc.memory, "colour memory")
      || !CreateGpuBuffer(device, (kMemoryStatsCount + kFrameStatsWords) * 4u,
                          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT
                              | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                          false, &sc.memory_stats, "colour memory counters")
      || !CreateGpuBuffer(device, kReadbackGhostUsedOffset + kGhostUsedBytes,
                          VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, &sc.memory_stats_readback,
                          "colour memory counters (readback)")
      || !CreateGpuBuffer(device, kGhostStateBytes,
                          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT
                              | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                          false, &sc.ghost_state, "ghost scenery")
      || !CreateGpuBuffer(device, static_cast<VkDeviceSize>(kGhostIds) * 16u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true,
                          &sc.alive, "ghost alive table", true)
      // Object colours, then the surface colours (2^20 x 16 bytes), then the sky and distance map (512^2 +
      // 64^2 texels x 16 bytes), then (Dec 4 2026) the object and surface colours' sums of a frame, 16 bytes per
      // entry (detroit_rt_common.glsli RtObjectColour, rt_colour_accum).
      || !CreateGpuBuffer(device,
                          static_cast<VkDeviceSize>(kGhostIds) * 16u + (VkDeviceSize{1} << 20u) * 16u
                              + (VkDeviceSize{512u} * 512u + VkDeviceSize{64u} * 64u) * 16u
                              + (static_cast<VkDeviceSize>(kGhostIds) + (VkDeviceSize{1} << 20u)) * 16u,
                          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, false, &sc.object_colour,
                          "object and surface colours")) {
    return false;
  }
  std::memset(sc.memory_stats_readback.mapped, 0, static_cast<std::size_t>(sc.memory_stats_readback.size));
  std::memset(sc.alive.mapped, 0, static_cast<std::size_t>(sc.alive.size));
  sc.blas_gen.assign(kGhostIds, 0u);
  sc.ghost_state_cleared = false;  // cleared on the GPU at the first SSR pass
  g_memory_reset.store(true, std::memory_order_release);
  // Top-level size for the full capacity (unused slots are inactive instances).
  {
    SceneSlot probe;
    VkAccelerationStructureGeometryKHR geometry;
    VkAccelerationStructureBuildGeometryInfoKHR build = TlasBuildInfo(probe, &geometry);
    VkAccelerationStructureBuildSizesInfoKHR sizes_info = {};
    sizes_info.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
    const std::uint32_t capacity = kInstanceCapacity;
    g_vk.as_sizes(device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &build, &capacity, &sizes_info);
    sc.tlas_scratch_size = sizes_info.buildScratchSize;
    const VkBufferUsageFlags as_storage =
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    const VkBufferUsageFlags scratch_usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    for (auto& slot : sc.slots) {
      if (!CreateGpuBuffer(device, static_cast<VkDeviceSize>(kInstanceCapacity) * sizeof(VkAccelerationStructureInstanceKHR),
                           VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR
                               | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                           true, &slot.instances, "scene instances", true)
          // See-through leaves (Dec 8 2026): 32 more bytes per instance after the job entries (LeafEntry).
          || !CreateGpuBuffer(device, 16u + static_cast<VkDeviceSize>(kInstanceCapacity) * (LeavesWanted() ? 64u : 16u),
                              VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, &slot.jobs, "scene jobs", true)
          || !CreateGpuBuffer(device, sizes_info.accelerationStructureSize, as_storage, false, &slot.tlas_storage,
                              "scene top level")
          || !CreateGpuBuffer(device, sc.tlas_scratch_size + kAsAlignment, scratch_usage, false, &slot.tlas_scratch,
                              "scene top-level scratch")
          || !CreateGpuBuffer(device, kSceneFrameBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, &slot.frame,
                              "scene frame", true)
          || !CreateGpuBuffer(device, static_cast<VkDeviceSize>(kInstanceCapacity) * 4u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                              true, &slot.distances, "moving distances", false, true)
          || !CreateGpuBuffer(device, 16u + static_cast<VkDeviceSize>(kMotionMaxTexels) * 4u,
                              VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false, &slot.motion, "motion vectors")) {
        return false;
      }
      std::memset(slot.frame.mapped, 0, static_cast<std::size_t>(slot.frame.size));  // ghosts off until a fill
      slot.movers.clear();
      VkFenceCreateInfo fence_info = {};
      fence_info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
      fence_info.flags = VK_FENCE_CREATE_SIGNALED_BIT;
      if (g_vk.create_fence(device, &fence_info, nullptr, &slot.fence) != VK_SUCCESS) return false;
      std::memset(slot.instances.mapped, 0, static_cast<std::size_t>(slot.instances.size));
      std::memset(slot.jobs.mapped, 0, 16u);
      const std::uint32_t capacity_value = kInstanceCapacity;
      std::memcpy(static_cast<std::uint8_t*>(slot.jobs.mapped) + 4u, &capacity_value, 4u);
      const std::uint32_t all_rays = 0xFFu;
      std::memcpy(static_cast<std::uint8_t*>(slot.jobs.mapped) + 8u, &all_rays, 4u);
      VkAccelerationStructureCreateInfoKHR tlas = {};
      tlas.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
      tlas.buffer = slot.tlas_storage.buffer;
      tlas.size = sizes_info.accelerationStructureSize;
      tlas.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
      if (g_vk.create_as(device, &tlas, nullptr, &slot.tlas) != VK_SUCCESS) return false;
      VkDescriptorSetAllocateInfo allocate = {};
      allocate.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
      allocate.descriptorPool = sc.pool;
      allocate.descriptorSetCount = 1u;
      allocate.pSetLayouts = &sc.set_layout;
      if (g_vk.allocate_descriptor_sets(device, &allocate, &slot.set) != VK_SUCCESS) return false;
      VkWriteDescriptorSetAccelerationStructureKHR as_write = {};
      as_write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR;
      as_write.accelerationStructureCount = 1u;
      as_write.pAccelerationStructures = &slot.tlas;
      const VkDescriptorBufferInfo jobs_info = {slot.jobs.buffer, 0u, slot.jobs.size};
      const VkDescriptorBufferInfo instances_info = {slot.instances.buffer, 0u, slot.instances.size};
      const VkDescriptorBufferInfo memory_info = {sc.memory.buffer, 0u, sc.memory.size};
      const VkDescriptorBufferInfo memory_stats_info = {sc.memory_stats.buffer, 0u, sc.memory_stats.size};
      const VkDescriptorBufferInfo frame_info = {slot.frame.buffer, 0u, slot.frame.size};
      const VkDescriptorBufferInfo ghost_info = {sc.ghost_state.buffer, 0u, sc.ghost_state.size};
      const VkDescriptorBufferInfo alive_info = {sc.alive.buffer, 0u, sc.alive.size};
      const VkDescriptorBufferInfo object_colour_info = {sc.object_colour.buffer, 0u, sc.object_colour.size};
      const VkDescriptorBufferInfo distances_info = {slot.distances.buffer, 0u, slot.distances.size};
      const VkDescriptorBufferInfo motion_info = {slot.motion.buffer, 0u, slot.motion.size};
      std::array<VkWriteDescriptorSet, 11> writes = {};
      for (std::uint32_t i = 0u; i < 11u; ++i) {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = slot.set;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1u;
      }
      writes[0].descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
      writes[0].pNext = &as_write;
      writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      writes[1].pBufferInfo = &jobs_info;
      writes[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      writes[2].pBufferInfo = &instances_info;
      writes[3].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      writes[3].pBufferInfo = &memory_info;
      writes[4].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      writes[4].pBufferInfo = &memory_stats_info;
      writes[5].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      writes[5].pBufferInfo = &frame_info;
      writes[6].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      writes[6].pBufferInfo = &ghost_info;
      writes[7].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      writes[7].pBufferInfo = &alive_info;
      writes[8].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      writes[8].pBufferInfo = &object_colour_info;
      writes[9].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      writes[9].pBufferInfo = &distances_info;
      writes[10].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      writes[10].pBufferInfo = &motion_info;
      g_vk.update_descriptor_sets(device, 11u, writes.data(), 0u, nullptr);
    }
  }
  {
    // The index copy: push constants only (it runs in DGI's own command buffer). 48 bytes since the mesh
    // box (detroit_rt_scene_bounds; the index copy uses 32).
    VkPushConstantRange range = {VK_SHADER_STAGE_COMPUTE_BIT, 0u, 48u};
    VkPipelineLayoutCreateInfo layout_info = {};
    layout_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layout_info.pushConstantRangeCount = 1u;
    layout_info.pPushConstantRanges = &range;
    if (g_vk.create_pipeline_layout(device, &layout_info, nullptr, &sc.copy_layout) != VK_SUCCESS
        || !CreatePipeline(device, ToWords(__detroit_rt_scene_indices_base), sc.copy_layout, &sc.copy_pipeline)) {
      Log("reflections: could not create the index copy pipeline");
      return false;
    }
    // The ghost budget's mesh sizes (not fatal: without it every mesh counts as important).
    if (!CreatePipeline(device, ToWords(__detroit_rt_scene_bounds_base), sc.copy_layout, &sc.bounds_pipeline)) {
      sc.bounds_pipeline = VK_NULL_HANDLE;
      Log("reflections: could not create the mesh size pipeline (the ghost budget keeps every mesh)");
    }
  }
  {
    const VkBufferUsageFlags input = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR
                                     | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    if (!CreateGpuBuffer(device, 64u, input, true, &sc.placeholder_vertices, "placeholder vertices")
        || !CreateGpuBuffer(device, 64u, input, true, &sc.placeholder_indices, "placeholder indices")) {
      return false;
    }
    const std::array<float, 9> vertices = {0.f, 0.f, 0.f, 1e-3f, 0.f, 0.f, 0.f, 1e-3f, 0.f};
    const std::array<std::uint32_t, 3> indices = {0u, 1u, 2u};
    std::memcpy(sc.placeholder_vertices.mapped, vertices.data(), sizeof(vertices));
    std::memcpy(sc.placeholder_indices.mapped, indices.data(), sizeof(indices));
    SceneBlas placeholder;
    auto& job = placeholder.job;
    job.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    job.geometry.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
    job.geometry.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
    job.geometry.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
    auto& t = job.geometry.geometry.triangles;
    t.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
    t.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
    t.vertexData.deviceAddress = sc.placeholder_vertices.address;
    t.vertexStride = 12u;
    t.maxVertex = 2u;
    t.indexType = VK_INDEX_TYPE_UINT32;
    t.indexData.deviceAddress = sc.placeholder_indices.address;
    job.range.primitiveCount = 1u;
    job.index_source = 0u;  // no copy: already DGI's
    VkAccelerationStructureBuildGeometryInfoKHR build = {};
    build.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    build.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    build.flags = job.flags;
    build.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    build.geometryCount = 1u;
    build.pGeometries = &job.geometry;
    job.sizes.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
    g_vk.as_sizes(device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &build, &job.range.primitiveCount,
                  &job.sizes);
    if (!CreateGpuBuffer(device, job.sizes.accelerationStructureSize,
                         VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                         false, &sc.placeholder_storage, "placeholder structure")) {
      return false;
    }
    VkAccelerationStructureCreateInfoKHR create = {};
    create.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
    create.buffer = sc.placeholder_storage.buffer;
    create.size = job.sizes.accelerationStructureSize;
    create.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    if (g_vk.create_as(device, &create, nullptr, &placeholder.handle) != VK_SUCCESS) return false;
    VkAccelerationStructureDeviceAddressInfoKHR address = {};
    address.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR;
    address.accelerationStructure = placeholder.handle;
    placeholder.address = g_vk.as_address(device, &address);
    sc.blas.push_back(placeholder);  // id 0
  }
  sc.ready = true;
  sc.failed = false;
  Log(std::format("reflections: scene ready ({} slots of {} instances, top level {:.2f} MB each)", kSceneSlots,
                  kInstanceCapacity, static_cast<double>(sc.slots[0].tlas_storage.size) / 1048576.0));
  return true;
}

// Under g_scene_mutex: DGI's own command buffers for new meshes, on the game's queue family.
[[nodiscard]] bool EnsureBuildRing(VkDevice device, VkQueue queue) {
  auto& sc = g_scene;
  const std::uint32_t family = QueueFamilyOf(device, queue);
  if (family == UINT32_MAX) return false;
  if (sc.builds_ready) return sc.command_family == family;
  if (g_set_loader_data == nullptr) return false;
  VkCommandPoolCreateInfo pool = {};
  pool.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
  pool.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  pool.queueFamilyIndex = family;
  if (g_vk.create_command_pool(device, &pool, nullptr, &sc.command_pool) != VK_SUCCESS) return false;
  for (auto& build : sc.builds) {
    VkCommandBufferAllocateInfo allocate = {};
    allocate.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    allocate.commandPool = sc.command_pool;
    allocate.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocate.commandBufferCount = 1u;
    if (g_vk.allocate_command_buffers(device, &allocate, &build.command_buffer) != VK_SUCCESS
        || g_set_loader_data(device, build.command_buffer) != VK_SUCCESS) {
      return false;
    }
    VkFenceCreateInfo fence = {};
    fence.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    fence.flags = VK_FENCE_CREATE_SIGNALED_BIT;
    if (g_vk.create_fence(device, &fence, nullptr, &build.fence) != VK_SUCCESS) return false;
    if (!CreateGpuBuffer(device, kBuildScratchBytes + kAsAlignment,
                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, false,
                         &build.scratch, "scene build scratch")) {
      return false;
    }
    VkQueryPoolCreateInfo queries = {};
    queries.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    queries.queryType = VK_QUERY_TYPE_TIMESTAMP;
    queries.queryCount = 2u;
    if (g_vk.create_query_pool(device, &queries, nullptr, &build.queries) != VK_SUCCESS) build.queries = VK_NULL_HANDLE;
    if (CompactionWanted() && g_vk.cmd_write_as_properties != nullptr && g_vk.cmd_copy_as != nullptr) {
      VkQueryPoolCreateInfo compact = {};
      compact.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
      compact.queryType = VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR;
      compact.queryCount = kMaxCompactQueries;
      if (g_vk.create_query_pool(device, &compact, nullptr, &build.compact_queries) != VK_SUCCESS) {
        build.compact_queries = VK_NULL_HANDLE;  // no compaction then
      }
    }
  }
  sc.command_family = family;
  sc.builds_ready = true;
  return true;
}

// Under g_scene_mutex: a mesh's ghost alive-table entry (detroit_rt_scene_ghosts.glsli). Ghosts place
// a mesh only while its entry says alive with the generation they stored; every change bumps the
// generation. Torn GPU reads are harmless: a new address with an old flag or generation is skipped,
// and a dead entry has address 0.
// w = 1 | check << 8, check = (low ^ high address word) & 0xFFFFFF: the ghost append pass skips an entry
// whose check does not fit its address (a torn read while the CPU rewrites it, e.g. after compaction
// moved the structure without a new generation).
// w bit 1 (Dec 7 2026): the mesh is solid (never alpha-tested), so its remembered copies cast RT sun shadows.
[[nodiscard]] std::array<std::uint32_t, 4> AliveEntry(VkDeviceAddress address, std::uint32_t generation,
                                                     bool solid = false) {
  const auto low = static_cast<std::uint32_t>(address & 0xFFFFFFFFull);
  const auto high = static_cast<std::uint32_t>(address >> 32u);
  return {low, high, generation, 1u | (solid ? 2u : 0u) | (((low ^ high) & 0xFFFFFFu) << 8u)};
}

[[nodiscard]] bool BlasSolid(const SceneBlas& blas) {
  return blas.seen_opaque != 0u && blas.seen_opaque >= 4u * static_cast<std::uint32_t>(blas.seen_alpha);
}

void SetAlive(std::uint32_t id, bool alive) {
  auto& sc = g_scene;
  if (id == 0u || id >= kGhostIds || sc.alive.mapped == nullptr || sc.blas_gen.size() != kGhostIds) return;
  ++sc.blas_gen[id];
  std::array<std::uint32_t, 4> entry = {0u, 0u, sc.blas_gen[id], 0u};
  if (alive && id < sc.blas.size() && sc.blas[id].address != 0u) {
    entry = AliveEntry(sc.blas[id].address, sc.blas_gen[id], BlasSolid(sc.blas[id]));
  }
  std::memcpy(static_cast<std::uint8_t*>(sc.alive.mapped) + static_cast<std::size_t>(id) * 16u, entry.data(), 16u);
}

// Under g_scene_mutex: a live mesh's structure moved (compaction): the new address, SAME generation, so
// its ghost entries and object colour stay valid. Called once the copy has run on the GPU
// (DestroyRetiredStructures; frames queued earlier still read the old address, which lives
// kRetireFills fills longer), or with the old address again when the copy's submit failed.
void SetAliveAddress(std::uint32_t id) {
  auto& sc = g_scene;
  if (id == 0u || id >= kGhostIds || sc.alive.mapped == nullptr || sc.blas_gen.size() != kGhostIds) return;
  if (id >= sc.blas.size() || sc.blas[id].address == 0u || sc.blas[id].dynamic || !sc.blas[id].built) return;
  const auto entry = AliveEntry(sc.blas[id].address, sc.blas_gen[id], BlasSolid(sc.blas[id]));
  std::memcpy(static_cast<std::uint8_t*>(sc.alive.mapped) + static_cast<std::size_t>(id) * 16u, entry.data(), 16u);
}

// Under g_scene_mutex: one mesh's structure and index copy go back to their pools. Only for meshes
// no slot's current instances point at, no unfinished build or refit touches and (ghost scenery) no
// running frame can have placed as a ghost (RetireBlas / DestroyRetired).
void DestroyBlas(VkDevice device, std::uint32_t id) {
  auto& sc = g_scene;
  auto& blas = sc.blas[id];
  if (!blas.alive || id == 0u) return;
  SetAlive(id, false);
  if (blas.handle != VK_NULL_HANDLE) g_vk.destroy_as(device, blas.handle, nullptr);
  PoolFree(sc.structures, blas.storage);
  PoolFree(sc.index_pool, blas.indices);
  if (const auto found = sc.meshes.find(blas.key); found != sc.meshes.end() && found->second == id) {
    sc.meshes.erase(found);
  }
  blas = {};
  blas.alive = false;
  sc.free_ids.push_back(id);
}

// Under g_scene_mutex: a dropped mesh is marked dead in the ghost alive table now (frames submitted
// from here on never place it as a ghost) and leaves the mesh map (no new placements); it is
// destroyed kRetireFills later (DestroyRetired), when no frame that read it as alive still runs.
void RetireBlas(std::uint32_t id) {
  auto& sc = g_scene;
  auto& blas = sc.blas[id];
  if (!blas.alive || blas.retiring || id == 0u) return;
  SetAlive(id, false);
  if (const auto found = sc.meshes.find(blas.key); found != sc.meshes.end() && found->second == id) {
    sc.meshes.erase(found);
  }
  blas.retiring = true;
  blas.retire_fill = sc.fill_serial;
  sc.retiring_structure_bytes += blas.storage.size;
  sc.retiring_index_bytes += blas.indices.size;
  sc.retiring.push_back(id);
}

// Under g_scene_mutex: destroys the retired meshes whose wait is over (all of them: only after the
// queue went idle).
void DestroyRetired(VkDevice device, bool everything) {
  auto& sc = g_scene;
  std::erase_if(sc.retiring, [&](std::uint32_t id) {
    if (id >= sc.blas.size()) return true;
    auto& blas = sc.blas[id];
    if (!blas.retiring) return true;
    if (!everything) {
      if (sc.fill_serial < blas.retire_fill + kRetireFills) return false;
      // Also never while a slot's instances still point at it (a mesh dropped while placed: its game
      // buffer was destroyed; that slot's next fill releases it) or its last build may still run.
      if (blas.slot_refs != 0u) return false;
      if (blas.build_context < kBuildRing) {
        const auto& context = sc.builds[blas.build_context];
        if (context.serial == blas.build_serial && g_vk.fence_status(device, context.fence) != VK_SUCCESS) return false;
      }
    }
    sc.retiring_structure_bytes -= std::min(sc.retiring_structure_bytes, blas.storage.size);
    sc.retiring_index_bytes -= std::min(sc.retiring_index_bytes, blas.indices.size);
    DestroyBlas(device, id);
    ++sc.retired_destroyed;
    return true;
  });
}

// ---- Compaction -------------------------------------------------------------------------------------
// Under g_scene_mutex: structures replaced by their compacted copies are destroyed once kRetireFills
// fills have passed (no frame still places them) and the copy reading them has finished.
void DestroyRetiredStructures(VkDevice device, bool everything) {
  auto& sc = g_scene;
  std::erase_if(sc.retired_structures, [&](RetiredStructure& r) {
    // The copy has run (its build context's fence, or a later submit of that context, which waited
    // for it): ghosts may use the compacted structure from now on; the old one goes kRetireFills
    // fills later, when no frame that read the old address can still run. (`everything` = ResetScene:
    // the queue is idle and every mesh was just marked dead: no switch, everything goes.)
    if (!r.switched && !everything) {
      bool copied = r.context >= kBuildRing;
      if (!copied) {
        const auto& context = sc.builds[r.context];
        copied = context.serial != r.serial || g_vk.fence_status(device, context.fence) == VK_SUCCESS;
      }
      if (!copied) return false;
      if (r.id != 0u && r.id < sc.blas.size() && r.id < sc.blas_gen.size()) {
        const auto& blas = sc.blas[r.id];
        if (blas.alive && !blas.retiring && blas.compacted && blas.address == r.new_address
            && sc.blas_gen[r.id] == r.gen) {
          SetAliveAddress(r.id);
        }
      }
      r.switched = true;
      r.fill = sc.fill_serial;
      return false;
    }
    if (!everything) {
      if (sc.fill_serial < r.fill + kRetireFills) return false;
      if (r.context < kBuildRing) {
        const auto& context = sc.builds[r.context];
        if (context.serial == r.serial && g_vk.fence_status(device, context.fence) != VK_SUCCESS) return false;
      }
    }
    if (r.handle != VK_NULL_HANDLE) g_vk.destroy_as(device, r.handle, nullptr);
    PoolFree(sc.structures, r.storage);
    return true;
  });
}

// Under g_scene_mutex, with a build context whose last submit has finished: its measured compacted
// sizes become candidates (when worth it: at most kCompactWorthPercent of the current size).
void ReadCompactedSizes(VkDevice device, BuildContext& context) {
  auto& sc = g_scene;
  if (context.compact_ids.empty() || context.compact_queries == VK_NULL_HANDLE) return;
  std::vector<std::uint64_t> sizes(context.compact_ids.size(), 0u);
  const VkResult result = g_vk.query_results(device, context.compact_queries, 0u,
                                             static_cast<std::uint32_t>(sizes.size()),
                                             sizes.size() * sizeof(std::uint64_t), sizes.data(),
                                             sizeof(std::uint64_t), VK_QUERY_RESULT_64_BIT);
  if (result == VK_SUCCESS) {
    for (std::size_t i = 0u; i < sizes.size(); ++i) {
      const auto [id, address] = context.compact_ids[i];
      if (id == 0u || id >= sc.blas.size()) continue;
      const auto& blas = sc.blas[id];
      if (!blas.alive || blas.retiring || !blas.built || blas.dynamic || blas.compacted || blas.address != address) continue;
      const std::uint64_t size = AlignUp(sizes[i], kAsAlignment);
      if (size == 0u || size * 100u > blas.storage.size * kCompactWorthPercent) {
        ++sc.stats.compact_skipped;
        continue;
      }
      if (sc.compact_ready.size() < 8192u) sc.compact_ready.push_back({id, address, size});
    }
  }
  context.compact_ids.clear();
}

// One planned copy into a compacted structure (FillScene): the mesh already points at `handle`.
struct CompactCopy {
  std::uint32_t id = 0u;
  VkAccelerationStructureKHR source = VK_NULL_HANDLE;  // the old structure
  Block source_storage;
  VkDeviceAddress source_address = 0u;
};

// Under g_scene_mutex, before a fill places its instances: up to kMaxCompactsPerFill measured meshes
// get a compacted structure; the mesh points at it from now on (the copy is recorded in this fill's
// build command buffer, submitted before the game's).
void PlanCompaction(VkDevice device, std::vector<CompactCopy>* copies) {
  auto& sc = g_scene;
  std::size_t used = 0u;
  while (used < sc.compact_ready.size() && copies->size() < kMaxCompactsPerFill) {
    const CompactCandidate candidate = sc.compact_ready[used++];
    if (candidate.id >= sc.blas.size()) continue;
    auto& blas = sc.blas[candidate.id];
    if (!blas.alive || blas.retiring || !blas.built || blas.dynamic || blas.compacted || blas.address != candidate.address) {
      continue;
    }
    Block storage;
    if (!PoolAllocate(device, sc.structures, candidate.size, &storage)) break;  // no room: try later
    const auto& chunk = sc.structures.chunks[storage.chunk];
    VkAccelerationStructureCreateInfoKHR create = {};
    create.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
    create.buffer = chunk.buffer.buffer;
    create.offset = chunk.base + storage.offset;
    create.size = candidate.size;
    create.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    VkAccelerationStructureKHR handle = VK_NULL_HANDLE;
    if (g_vk.create_as(device, &create, nullptr, &handle) != VK_SUCCESS) {
      PoolFree(sc.structures, storage);
      continue;
    }
    VkAccelerationStructureDeviceAddressInfoKHR address_info = {};
    address_info.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR;
    address_info.accelerationStructure = handle;
    const VkDeviceAddress address = g_vk.as_address(device, &address_info);
    if (address == 0u) {
      g_vk.destroy_as(device, handle, nullptr);
      PoolFree(sc.structures, storage);
      continue;
    }
    copies->push_back({candidate.id, blas.handle, blas.storage, blas.address});
    sc.stats.compact_before_bytes += blas.storage.size;
    sc.stats.compact_after_bytes += storage.size;
    blas.handle = handle;
    blas.address = address;
    blas.storage = storage;
    blas.compacted = true;
    // Not yet in the alive table: frames already queued would place ghosts on it before the copy
    // runs. DestroyRetiredStructures switches the table once the copy's submit has finished.
  }
  sc.compact_ready.erase(sc.compact_ready.begin(), sc.compact_ready.begin() + static_cast<std::ptrdiff_t>(used));
}

// The build submit failed: the planned copies did not happen, so each mesh goes back to its old structure.
void UndoCompaction(VkDevice device, const std::vector<CompactCopy>& copies) {
  auto& sc = g_scene;
  for (const auto& copy : copies) {
    if (copy.id >= sc.blas.size()) continue;
    auto& blas = sc.blas[copy.id];
    sc.stats.compact_before_bytes -= std::min(sc.stats.compact_before_bytes, copy.source_storage.size);
    sc.stats.compact_after_bytes -= std::min(sc.stats.compact_after_bytes, blas.storage.size);
    g_vk.destroy_as(device, blas.handle, nullptr);
    PoolFree(sc.structures, blas.storage);
    blas.handle = copy.source;
    blas.address = copy.source_address;
    blas.storage = copy.source_storage;
    blas.compacted = false;
    SetAliveAddress(copy.id);
  }
}

// Under g_scene_mutex: above kEvictAbovePercent of a cap, the least recently used meshes (not used
// in the last two fills, not in any slot, not in an unfinished build) are dropped down to
// kEvictToPercent, at most kMaxEvictionsPerFill per fill. Retired meshes not destroyed yet count as
// already gone.
void EvictLeastUsed(VkDevice device) {
  auto& sc = g_scene;
  const auto above = [&sc](std::uint64_t percent) {
    const std::uint64_t structures = sc.structures.used - std::min(sc.structures.used, sc.retiring_structure_bytes);
    const std::uint64_t indices = sc.index_pool.used - std::min(sc.index_pool.used, sc.retiring_index_bytes);
    const std::uint64_t structure_limit = std::min(sc.structures.cap, sc.structures.evict_limit);
    const std::uint64_t index_limit = std::min(sc.index_pool.cap, sc.index_pool.evict_limit);
    return structures * 100u > structure_limit * percent || indices * 100u > index_limit * percent;
  };
  if (!above(kEvictAbovePercent)) return;
  std::vector<std::pair<std::uint64_t, std::uint32_t>> candidates;
  const auto* ghost_used =
      ReflectionGhostsEnabled() && sc.memory_stats_readback.mapped != nullptr
              && sc.memory_stats_readback.size >= kReadbackGhostUsedOffset + kGhostUsedBytes
          ? reinterpret_cast<const std::uint32_t*>(static_cast<const std::uint8_t*>(sc.memory_stats_readback.mapped)
                                                   + kReadbackGhostUsedOffset)
          : nullptr;
  const auto fill32 = static_cast<std::uint32_t>(sc.fill_serial & 0xFFFFFFFFull);
  std::uint64_t ghost_kept_candidates = 0u;
  for (std::uint32_t id = 1u; id < sc.blas.size(); ++id) {
    const auto& blas = sc.blas[id];
    if (!blas.alive || blas.retiring || blas.slot_refs != 0u || blas.last_used + 2u > sc.fill_serial) continue;
    if (blas.build_context < kBuildRing) {
      const auto& context = sc.builds[blas.build_context];
      if (context.serial == blas.build_serial && g_vk.fence_status(device, context.fence) != VK_SUCCESS) continue;
    }
    // Dec 8 2026 (the author: "when I look away from an object or I look down too fast, the remembered scenery ... disappear
    // too fast"): a mesh a remembered object used as a ghost counts as used then, so meshes nothing uses go first and
    // remembered scenery in reach (appended) goes last. Before, only placing counted: ghost-only meshes went first.
    std::uint64_t last = blas.last_used;
    if (ghost_used != nullptr && id < kGhostIds && ghost_used[id] != 0u) {
      const std::uint32_t since = fill32 - ghost_used[id];  // fills since its last append (wraps safely)
      if (since < kGhostLifetimeFills && since <= sc.fill_serial) {
        last = std::max<std::uint64_t>(last, sc.fill_serial - since);
        ++ghost_kept_candidates;
      }
    }
    candidates.emplace_back(last, id);
  }
  std::sort(candidates.begin(), candidates.end());
  std::size_t evicted = 0u;
  for (const auto& [last_used, id] : candidates) {
    if (evicted >= kMaxEvictionsPerFill || !above(kEvictToPercent)) break;
    RetireBlas(id);
    ++evicted;
  }
  sc.stats.evictions += evicted;
  sc.stats.evict_batch_max = std::max<std::uint64_t>(sc.stats.evict_batch_max, evicted);
  // How many of the dropped meshes remembered objects had used (log: "evicted while in use as ghosts").
  for (std::size_t i = 0u; i < evicted && i < candidates.size(); ++i) {
    const std::uint32_t id = candidates[i].second;
    if (ghost_used != nullptr && id < kGhostIds && ghost_used[id] != 0u
        && fill32 - ghost_used[id] < 64u) {
      ++sc.stats.evicted_ghost_meshes;
    }
  }
  (void)ghost_kept_candidates;
}

// The geometry of a record as a bottom-level build (the game's own buffers, by device address).
// Why a record's geometry could not be used (MakeBlasJob).
enum RejectReason : int {
  kRejectNone,
  kRejectNotAddressable,  // the positions or indices are not in a buffer DGI flagged
  kRejectVertexOffset,    // the first vertex lies past the end of the position buffer
  kRejectIndexRange,      // the index range runs past the end of the index buffer
  kRejectAlignment,
  kRejectOther,
  kRejectCount
};

bool LeafEntry(VkDevice device, const DrawRecord& r, VkDeviceAddress index_copy, std::array<std::uint32_t, 12>* entry) {
  g_leaf_tries.fetch_add(1u, std::memory_order_relaxed);
  if ((r.leaf_bits & kLeafValid) == 0u || r.uv_buffer == 0u || r.uv_stride == 0u) {
    g_leaf_no_uv.fetch_add(1u, std::memory_order_relaxed);
    return false;
  }
  if (index_copy == 0u) {
    g_leaf_no_index_copy.fetch_add(1u, std::memory_order_relaxed);
    return false;
  }
  const auto uv = GameBufferWithAddress(device, r.uv_buffer);
  if (!uv.has_value() || !uv->addressable || uv->address == 0u || r.uv_offset_bytes >= uv->size
      || ((uv->address + r.uv_offset_bytes) % 4u) != 0u || (r.uv_stride % 4u) != 0u) {
    g_leaf_unaddressable.fetch_add(1u, std::memory_order_relaxed);
    return false;
  }
  const VkDeviceAddress uv_address = uv->address + r.uv_offset_bytes;
  // Dec 8 2026 (GPU crash at 02:07 with leaves on): every read the trace makes is bounded. The UV buffer's vertices
  // from this draw's first one (a 4-byte read past a vertex's UV stays inside the stride), the layout's texture and
  // material counts, and only this frame's draws (an older one's set may already be rewritten).
  std::uint64_t counts = 0u;
  {
    const std::shared_lock lock(g_leaf_layouts_mutex);
    const auto found = g_leaf_layout_counts.find(r.set1_layout);
    if (found != g_leaf_layout_counts.end()) counts = found->second;
  }
  const std::uint32_t texture_count = static_cast<std::uint32_t>(counts >> 32u);
  const std::uint32_t material_count = static_cast<std::uint32_t>(counts & 0xFFFFFFFFull);
  const std::uint64_t uv_vertices = (uv->size - r.uv_offset_bytes) / r.uv_stride;
  if (r.frame != g_leaf_frame || texture_count == 0u || material_count == 0u || uv_vertices == 0u
      || r.indices.material() >= material_count) {
    g_leaf_guarded.fetch_add(1u, std::memory_order_relaxed);
    return false;
  }
  std::uint32_t cut_bits = 0u;
  std::memcpy(&cut_bits, &r.leaf_cut, 4u);
  *entry = {static_cast<std::uint32_t>(uv_address), static_cast<std::uint32_t>(uv_address >> 32u),
            static_cast<std::uint32_t>(index_copy), static_cast<std::uint32_t>(index_copy >> 32u),
            r.indices.material(), r.uv_stride, r.leaf_bits, cut_bits,
            static_cast<std::uint32_t>(std::min<std::uint64_t>(uv_vertices, 0xFFFFFFFFull)), texture_count,
            material_count, 0u};
  g_leaf_instances.fetch_add(1u, std::memory_order_relaxed);
  return true;
}

[[nodiscard]] bool MakeBlasJob(VkDevice device, const DrawRecord& r, bool dynamic, BlasJob* job,
                               int* reason = nullptr) {
  const auto reject = [reason](int why) {
    if (reason != nullptr) *reason = why;
    return false;
  };
  const auto positions = GameBufferWithAddress(device, r.position_buffer);
  const auto indices = GameBufferWithAddress(device, r.index_buffer);
  if (!positions.has_value() || !positions->addressable || !indices.has_value() || !indices->addressable) {
    return reject(kRejectNotAddressable);
  }
  if (r.vertex_offset_bytes >= positions->size) return reject(kRejectVertexOffset);
  if (r.index_offset_bytes + static_cast<std::uint64_t>(r.index_count) * r.index_size > indices->size) {
    return reject(kRejectIndexRange);
  }
  const std::uint64_t vertices_left = (positions->size - r.vertex_offset_bytes) / r.vertex_stride;
  if (vertices_left == 0u) return reject(kRejectVertexOffset);
  const VkDeviceAddress vertex_address = positions->address;
  const VkDeviceAddress index_address = indices->address;
  if (vertex_address == 0u || index_address == 0u) return reject(kRejectNotAddressable);
  std::uint64_t max_vertex = vertices_left - 1u;
  if (r.index_size == 2u) max_vertex = std::min<std::uint64_t>(max_vertex, 65535u);
  *job = {};
  job->dynamic = dynamic;
  job->flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR
               | (dynamic ? VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR
                          : (CompactionWanted() ? VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR : 0u));
  job->geometry.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
  job->geometry.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
  job->geometry.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
  auto& t = job->geometry.geometry.triangles;
  t.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
  t.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
  t.vertexData.deviceAddress = vertex_address + r.vertex_offset_bytes;
  t.vertexStride = r.vertex_stride;
  t.maxVertex = static_cast<std::uint32_t>(max_vertex);
  // DGI's clamped 32-bit copy of the indices (address set by the caller); the copy reads the game's.
  t.indexType = VK_INDEX_TYPE_UINT32;
  t.indexData.deviceAddress = 0u;
  job->index_source = index_address + r.index_offset_bytes;
  job->index_source_size = r.index_size;
  if (r.index_size == 4u && (job->index_source % 4u) != 0u) return reject(kRejectAlignment);
  if ((t.vertexData.deviceAddress % 4u) != 0u) return reject(kRejectAlignment);
  job->range.primitiveCount = r.index_count / 3u;
  // 16-bit indices (Dec 5 2026 code review, Dec 2 item 27): the copy shader (detroit_rt_scene_indices) reads whole
  // 4-byte words, so when the range ends 2 bytes into a word that is the game buffer's last, it would read 2 bytes past
  // the buffer. Such a mesh (only one that ends at its buffer's very end) leaves out its last triangle.
  if (r.index_size == 2u && job->range.primitiveCount != 0u) {
    const VkDeviceAddress buffer_end = index_address + indices->size;
    const VkDeviceAddress words_end =
        (job->index_source + static_cast<std::uint64_t>(job->range.primitiveCount) * 6u + 3u) & ~VkDeviceAddress{3};
    if (words_end > buffer_end) --job->range.primitiveCount;
  }
  if (job->range.primitiveCount == 0u) return reject(kRejectIndexRange);
  VkAccelerationStructureBuildGeometryInfoKHR build = {};
  build.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
  build.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
  build.flags = job->flags;
  build.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
  build.geometryCount = 1u;
  build.pGeometries = &job->geometry;
  job->sizes.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
  g_vk.as_sizes(device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &build, &job->range.primitiveCount,
                &job->sizes);
  return job->sizes.accelerationStructureSize != 0u ? true : reject(kRejectOther);
}

// Batched bottom-level builds or refits into `cb`, sharing `scratch`.
void RecordBlasBatch(VkCommandBuffer cb, const std::vector<std::uint32_t>& ids, bool update, const GpuBuffer& scratch,
                     std::uint64_t scratch_bytes) {
  const gpu_crash::Scope crash_mark(cb, gpu_crash::Pass::kRtBlasBuild);
  auto& sc = g_scene;
  const VkDeviceAddress base = AlignUp(scratch.address, kAsAlignment);
  std::vector<VkAccelerationStructureBuildGeometryInfoKHR> infos;
  std::vector<const VkAccelerationStructureBuildRangeInfoKHR*> ranges;
  std::uint64_t used = 0u;
  const auto flush = [&]() {
    if (infos.empty()) return;
    g_vk.cmd_build_as(cb, static_cast<std::uint32_t>(infos.size()), infos.data(), ranges.data());
    Barrier(cb, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
            VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
            VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR);
    infos.clear();
    ranges.clear();
    used = 0u;
  };
  infos.reserve(ids.size());
  ranges.reserve(ids.size());
  for (const std::uint32_t id : ids) {
    auto& blas = sc.blas[id];
    const std::uint64_t need =
        AlignUp(update ? blas.job.sizes.updateScratchSize : blas.job.sizes.buildScratchSize, kAsAlignment);
    if (need > scratch_bytes) continue;
    if (used + need > scratch_bytes) flush();
    VkAccelerationStructureBuildGeometryInfoKHR build = {};
    build.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    build.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    build.flags = blas.job.flags;
    build.mode = update ? VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR : VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    build.srcAccelerationStructure = update ? blas.handle : VK_NULL_HANDLE;
    build.dstAccelerationStructure = blas.handle;
    build.geometryCount = 1u;
    build.pGeometries = &blas.job.geometry;
    build.scratchData.deviceAddress = base + used;
    used += need;
    infos.push_back(build);
    ranges.push_back(&blas.job.range);
  }
  flush();
}

// What a scene reset leaves behind (Dec 5 2026 code review, Dec 2 Fix 3). ResetScene waits only for its own queue;
// an RTAO pass already running on the game's compute queue may still trace the old structures and read the old index
// pool. So they are freed kRetireFills fills later (the rule compaction's retired structures use), not at the reset.
// Under g_scene_mutex.
struct ResetLeftovers {
  std::vector<VkAccelerationStructureKHR> structures;
  std::vector<GpuBuffer> buffers;
  std::uint64_t fill = 0u;  // g_scene.fill_serial at the reset
};
std::vector<ResetLeftovers> g_reset_leftovers;

void PoolHandOver(BlockPool& pool, ResetLeftovers& leftovers) {
  for (auto& chunk : pool.chunks) {
    if (chunk.buffer.buffer != VK_NULL_HANDLE || chunk.buffer.memory != VK_NULL_HANDLE) {
      leftovers.buffers.push_back(chunk.buffer);
    }
  }
  pool.chunks.clear();
  pool.used = 0u;
  pool.reserved = 0u;
}

// `everything`: free all of them now (only where nothing can trace any more).
void UpdatePoolBudget(VkDevice device);  // after MemoryBudgetText

void FreeResetLeftovers(VkDevice device, bool everything) {
  std::erase_if(g_reset_leftovers, [&](ResetLeftovers& l) {
    if (!everything && g_scene.fill_serial < l.fill + kRetireFills) return false;
    for (const auto handle : l.structures) {
      if (handle != VK_NULL_HANDLE) g_vk.destroy_as(device, handle, nullptr);
    }
    for (auto& buffer : l.buffers) DestroyBuffer(device, &buffer);
    return true;
  });
}

// Under g_scene_mutex, in the vkQueueSubmit hook (this queue is ours to use): the scene is nearly
// full, so everything but the placeholder goes. The queue is waited idle first, so nothing still
// uses the structures; every slot's instances then point at the placeholder (inactive) until the
// next fills, which rebuild the scene a few dozen meshes per frame.
void ResetScene(VkDevice device, VkQueue queue) {
  auto& sc = g_scene;
  const std::uint64_t bytes = sc.structures.used;
  const std::size_t structures = sc.blas.size();
  if (g_vk.queue_wait_idle == nullptr || g_vk.queue_wait_idle(queue) != VK_SUCCESS) return;
  // The old scene is unusable from here on (Dec 2 2026 code review): RT shadow, RTAO and RT GI passes recorded earlier
  // but submitted after this point find another epoch at their submit and leave their parameters zero (no tracing),
  // and no pass takes the last scene until the next fill. An RTAO pass already running on the compute
  // queue is not waited for here (only this queue is ours to wait on): the old scene is freed later instead (Dec 5
  // 2026, ResetLeftovers).
  g_last_scene.valid = false;
  g_world_epoch.fetch_add(1u, std::memory_order_acq_rel);
  ResetLeftovers leftovers;  // freed kRetireFills fills from now (FreeResetLeftovers), not here
  leftovers.fill = sc.fill_serial;
  for (std::size_t i = 1u; i < sc.blas.size(); ++i) {
    if (sc.blas[i].alive && sc.blas[i].handle != VK_NULL_HANDLE) leftovers.structures.push_back(sc.blas[i].handle);
  }
  // Ghost scenery: no mesh is alive any more (the queue is idle, so no frame still reads the table).
  for (std::uint32_t id = 1u; id < kGhostIds; ++id) SetAlive(id, false);
  // Compaction: replaced structures go with the rest (their storage is in the pool handed over below), measured sizes
  // are stale.
  for (const auto& r : sc.retired_structures) {
    if (r.handle != VK_NULL_HANDLE) leftovers.structures.push_back(r.handle);
  }
  sc.retired_structures.clear();
  sc.compact_ready.clear();
  for (auto& build : sc.builds) build.compact_ids.clear();
  sc.retiring.clear();
  sc.retiring_structure_bytes = 0u;
  sc.retiring_index_bytes = 0u;
  sc.blas.resize(1u);
  sc.blas[0].slot_refs = 0u;
  sc.meshes.clear();
  sc.free_ids.clear();
  PoolHandOver(sc.structures, leftovers);
  PoolHandOver(sc.index_pool, leftovers);
  g_reset_leftovers.push_back(std::move(leftovers));
  for (auto& slot : sc.slots) slot.ids.clear();
  sc.no_room_fills = 0u;
  sc.fallback_reference = sc.blas[0].address;
  sc.dynamic_ranges.clear();  // their structures are gone
  sc.buffer_meshes.clear();
  for (auto& slot : sc.slots) {
    auto* data = static_cast<VkAccelerationStructureInstanceKHR*>(slot.instances.mapped);
    for (std::uint32_t i = 0u; i < kInstanceCapacity; ++i) data[i] = InactiveInstance();
    const std::uint32_t zero = 0u;
    std::memcpy(slot.jobs.mapped, &zero, 4u);
    slot.initialised = true;
    slot.last_count = 0u;
  }
  ++sc.stats.resets;
  sc.boost_fills = 12u;
  Log(std::format("reflections: scene nearly full ({:.1f} MB, {} structures): cleared, rebuilt over the next frames",
                  static_cast<double>(bytes) / 1048576.0, structures));
}

// Under g_scene_mutex: every main-view draw resolved again now, as the GPU will read it for this
// submit: the per-draw entry (Detroit may write it after recording the draw) and the bindless
// position slot (streaming may point it elsewhere). Draws whose slot is not in their own set are
// dropped (the fallback to another set's slot gave junk meshes in the street).
void ResolvePoolAtSubmit(VkDevice device, std::uint64_t main_key) {
  auto& st = g_scene.stats;
  auto& mapped = g_scene.resolve_mapped;
  auto& slots = g_scene.resolve_slots;
  auto& skin = g_scene.resolve_skin;
  mapped.clear();
  slots.clear();
  skin.clear();
  for (auto& r : g_pool) {
    if (r.depth_key != main_key || r.entry.buffer == 0u || !r.has_transform) continue;
    ++st.resolved;
    auto m = mapped.find(r.entry.buffer);
    if (m == mapped.end()) {
      const std::uint8_t* pointer = nullptr;
      std::uint64_t size = 0u;
      if (!embedded::RtPocMappedBufferPointer(Opaque(device), r.entry.buffer, &pointer, &size)) {
        pointer = nullptr;
        size = 0u;
      }
      m = mapped.emplace(r.entry.buffer, std::make_pair(pointer, size)).first;
    }
    Indices now = r.indices;
    bool read = false;
    if (m->second.first != nullptr && r.entry.offset + kEntrySize <= m->second.second) {
      std::memcpy(now.v, m->second.first + r.entry.offset, kEntrySize);
      read = true;
    } else {
      read = embedded::ReadPersistentlyMappedBufferRange(Opaque(device), r.entry.buffer, r.entry.offset, kEntrySize,
                                                         now.v);
    }
    if (read && std::memcmp(now.v, r.indices.v, sizeof(now.v)) != 0) {
      ++st.entries_changed;
      if (r.frame < g_frame_serial) {
        // A draw from an earlier frame: its entry now holds another draw's data (a chimera of two
        // draws). Dropped (the corridor spike, Dec 1 00:14:42: 43,466 such entries in one fill).
        ++st.stale_dropped;
        r.has_transform = false;
        continue;
      }
      if (Plausible(now, r.matrix_buffer != 0u)) {
        r.indices = now;
        r.entry_changed = true;
        ++st.changed_kept;
      } else {
        ++st.entries_implausible;
      }
    }
    const std::uint32_t slot_index = r.indices.position_slot();
    const std::uint64_t key = (r.set1 * 0x9E3779B97F4A7C15ull) ^ slot_index;
    auto found = slots.find(key);
    if (found == slots.end()) {
      bool fallback = false;
      std::optional<BufferRange> range = FindSlot(r.set1, slot_index, &fallback);
      if (fallback) {
        ++st.slot_fallback;
        range = std::nullopt;
      } else if (!range.has_value()) {
        ++st.slot_missing;
      }
      found = slots.emplace(key, range).first;
    }
    if (!found->second.has_value()) {
      r.has_transform = false;  // unusable
      continue;
    }
    const BufferRange& range = *found->second;
    const std::int64_t base_vertex = static_cast<std::int64_t>(r.draw_vertex_offset) + r.indices.position_offset();
    if (base_vertex < 0) {
      r.has_transform = false;
      continue;
    }
    const std::uint64_t vertex_offset =
        range.offset + static_cast<std::uint64_t>(base_vertex) * r.vertex_stride + r.position_in_vertex;
    if (range.buffer != r.position_buffer || vertex_offset != r.vertex_offset_bytes) ++st.slots_changed;
    r.position_buffer = range.buffer;
    r.vertex_offset_bytes = vertex_offset;
    auto is_skin = skin.find(range.buffer);
    if (is_skin == skin.end()) is_skin = skin.emplace(range.buffer, IsSkinOutput(range.buffer)).first;
    r.skin_output = is_skin->second;
    r.object_index = r.indices.object();
    if (r.matrix_buffer != 0u) {
      r.matrix_index = r.indices.matrix();
      r.matrix_offset_bytes =
          r.matrix_base + static_cast<std::uint64_t>(r.indices.matrix()) * kMatrixStride + kModelViewOffset;
    }
  }
}

// ---- Meshes of destroyed game buffers ---------------------------------------------------------------
// Under g_scene_mutex. A mesh is keyed by its game buffers' handles; once the game destroys one, a new
// buffer may get the same handle with other contents, and the old structure would be used for it.
void NoteBufferMesh(std::uint64_t buffer, std::uint32_t id) {
  auto& sc = g_scene;
  if (buffer == 0u) return;
  if (sc.buffer_meshes.size() > 200000u) sc.buffer_meshes.clear();  // a safety cap (handles are then not tracked)
  auto& ids = sc.buffer_meshes[buffer];
  if (ids.size() >= 64u) {
    // Drop ids whose mesh no longer uses this buffer (dropped and rebuilt meshes leave old ids).
    std::erase_if(ids, [&sc, buffer](std::uint32_t old) {
      if (old >= sc.blas.size()) return true;
      const auto& blas = sc.blas[old];
      return !blas.alive || blas.retiring || (blas.key.position_buffer != buffer && blas.key.index_buffer != buffer);
    });
  }
  ids.push_back(id);
}

// Dec 1 test: the game frees 300-4,000 buffers per 5 s while streaming; retiring their meshes dropped
// 50-730 per 5 s and with them remembered scenery that was still right (a structure keeps its own
// geometry). So a STATIC mesh is only un-keyed: no new draw can find it under a recycled handle, but
// it stays alive for the ghost scenery until the usual least-used eviction. A MOVING mesh is retired
// (it is never a ghost, and without its key it would only take room).
void DropMeshesOfDestroyedBuffers() {
  auto& sc = g_scene;
  std::vector<std::uint64_t> destroyed;
  {
    const std::lock_guard lock(g_destroyed_mutex);
    destroyed.swap(g_destroyed_buffers);
  }
  for (const std::uint64_t buffer : destroyed) {
    const auto found = sc.buffer_meshes.find(buffer);
    if (found == sc.buffer_meshes.end()) continue;
    for (const std::uint32_t id : found->second) {
      if (id == 0u || id >= sc.blas.size()) continue;
      auto& blas = sc.blas[id];
      if (!blas.alive || blas.retiring) continue;
      if (blas.key.position_buffer != buffer && blas.key.index_buffer != buffer) continue;
      if (blas.dynamic) {
        RetireBlas(id);
        ++sc.destroyed_buffer_meshes;
        continue;
      }
      if (const auto key = sc.meshes.find(blas.key); key != sc.meshes.end() && key->second == id) {
        sc.meshes.erase(key);
        ++sc.destroyed_buffer_unkeyed;
      }
    }
    sc.buffer_meshes.erase(found);
  }
}

// ---- One-frame pop finder ------------------------------------------------------------------------
// A flicker the eye catches is one frame whose reflection differs from the frames before and after.
// The trace sums alpha and brightness per screen tile (4 x 4) per SSR pass; a pass whose tile differs
// from both neighbours by over kPopShare, in the same direction, while the two passes before it and the
// one after agree (a steady baseline), is a pop. Dec 1 test 1 compared with the two neighbours only:
// 118 of 138 "pops" were brightness noise, often a frame-to-frame alternation (ray jitter on thin
// bright lights, which the denoiser smooths); the steady baseline rules that out.
// Each pop gets one log line with what the scene did around it (capped per 5 s).

const FillInfo* FillInfoFor(const Scene& sc, std::uint32_t record) {
  const FillInfo& info = sc.fill_info[record % sc.fill_info.size()];
  return info.record == record ? &info : nullptr;
}

void CheckPop(Scene& sc, const FrameSample& a2, const FrameSample& a, const FrameSample& m, const FrameSample& b) {
  auto& p = sc.pops;
  // A switch an F7 shot or F10 step turns off changes the reflection on purpose.
  if (!g_memory_live.load(std::memory_order_relaxed) || !g_ghosts_live.load(std::memory_order_relaxed)
      || !g_aim_live.load(std::memory_order_relaxed) || !g_memory_sharp_live.load(std::memory_order_relaxed)
      || !g_see_through_live.load(std::memory_order_relaxed) || g_old_cells_live.load(std::memory_order_relaxed)
      || !g_object_colour_live.load(std::memory_order_relaxed) || !g_holes_live.load(std::memory_order_relaxed)
      || !g_cap_live.load(std::memory_order_relaxed) || !g_ghost_budget_live.load(std::memory_order_relaxed)
      || !g_near_live.load(std::memory_order_relaxed) || !g_surface_live.load(std::memory_order_relaxed)
      || !g_distance_live.load(std::memory_order_relaxed) || g_long_rays_live.load(std::memory_order_relaxed)
      || g_copies_keep_live.load(std::memory_order_relaxed) || ReflectionDebugView() != 0
      || g_test_step.load(std::memory_order_relaxed) != 0) {
    ++p.skipped;
    return;
  }
  ++p.checked;
  double best = 0.0;
  std::uint32_t best_tile = 0u;
  bool best_bright = false;
  double best_alpha = 0.0;  // the largest change in the reflecting pixels alone (alpha pops)
  for (std::uint32_t kind = 0u; kind < 2u; ++kind) {
    const std::uint32_t base = kind == 0u ? 12u : 28u;
    // Tiles with little reflection are left out: 2,000 fully reflecting pixels; brightness 1,500 as
    // logged (was 100 until Dec 1 test 6, when a dark tile at 600-1,050 "popped" by 20 % every 8-16
    // passes with nothing else changing: the game's repeating ray pattern on a few bright samples).
    const double floor = kind == 0u ? 255.0 * 2000.0 : 64.0 * 1500.0;
    for (std::uint32_t t = 0u; t < kPopTiles; ++t) {
      const double va2 = a2.w[base + t];
      const double va = a.w[base + t];
      const double vm = m.w[base + t];
      const double vb = b.w[base + t];
      const double ref = std::max(va, vb);
      if (ref < floor) continue;
      const double da = vm - va;
      const double db = vm - vb;
      if ((da > 0.0) != (db > 0.0) || da == 0.0 || db == 0.0) continue;
      const double change = std::min(std::abs(da), std::abs(db));
      // The baseline must be steady: the neighbours agree, and so does the pass before.
      if (std::abs(va - vb) > 0.4 * change || std::abs(va2 - va) > 0.4 * change) continue;
      const double share = change / ref;
      if (kind == 0u) best_alpha = std::max(best_alpha, share);
      if (kind == 0u && share > p.alpha_max) {
        p.alpha_max = share;
        p.alpha_tile = t;
      }
      if (kind == 1u && share > p.bright_max) {
        p.bright_max = share;
        p.bright_tile = t;
      }
      if (share > best) {
        best = share;
        best_tile = t;
        best_bright = kind == 1u;
      }
    }
  }
  if (best < kPopShare) return;
  ++p.pops;
  if (best_alpha >= kPopShare) ++p.alpha_pops;  // also when the brightness change was the larger one
  if (p.lines >= 6u) return;
  ++p.lines;
  const std::uint32_t base = best_bright ? 28u : 12u;
  const auto pct = [](const FrameSample& s, std::uint32_t word) {
    return s.w[1] == 0u ? 0.0 : 100.0 * static_cast<double>(s.w[word]) / static_cast<double>(s.w[1]);
  };
  const auto three = [&](std::uint32_t word) {
    return std::format("{:.0f}/{:.0f}/{:.0f}", pct(a, word), pct(m, word), pct(b, word));
  };
  const auto fill_text = [&](const FrameSample& s) {
    const FillInfo* f = FillInfoFor(sc, s.w[0]);
    if (f == nullptr) return std::string("?");
    return std::format("placed {} built {} dropped {} rebuilt {} camera {}", f->placed, f->built, f->dropped,
                       f->rebuilt, f->camera);
  };
  const double scale = best_bright ? 64.0 : 255.0;
  TestLog(std::format("reflections: POP at SSR pass {}: tile row {} col {} {} {:.0f} -> {:.0f} -> {:.0f} ({:+.0f}%); "
                  "first ray in % before/pop/after: screen {}, memory {}, hit without colour {}, nothing within "
                  "reach {}, ghost hits {} (within 2 cm: {}/{}/{} rays), ended on a character {}, traced again past "
                  "a character {}; ghosts {}/{}/{}, copies ended {}/{}/{}, new "
                  "entries {}/{}/{}; fills: before [{}], pop [{}], after [{}]",
                  m.w[0], best_tile / 4u, best_tile % 4u, best_bright ? "brightness" : "reflecting pixels",
                  a.w[base + best_tile] / scale, m.w[base + best_tile] / scale, b.w[base + best_tile] / scale,
                  100.0 * (static_cast<double>(m.w[base + best_tile]) - static_cast<double>(a.w[base + best_tile]))
                      / std::max(1.0, static_cast<double>(a.w[base + best_tile])),
                  three(2u), three(4u), three(6u), three(7u), three(8u), a.w[9], m.w[9], b.w[9], three(10u),
                  three(11u),
                  a.w[kFrameStatsWords + 0u], m.w[kFrameStatsWords + 0u], b.w[kFrameStatsWords + 0u],
                  a.w[kFrameStatsWords + 1u], m.w[kFrameStatsWords + 1u], b.w[kFrameStatsWords + 1u],
                  a.w[kFrameStatsWords + 2u], m.w[kFrameStatsWords + 2u], b.w[kFrameStatsWords + 2u], fill_text(a),
                  fill_text(m), fill_text(b)));
  // The popping tile's own rays (Dec 4 2026; the shares above are the whole screen's): before / pop / after.
  const std::uint32_t tw = kFrameTileWords + kFrameTileStride * best_tile;
  const auto tile_pct = [&](const FrameSample& s, std::uint32_t c) {
    return s.w[tw] == 0u ? 0.0 : 100.0 * static_cast<double>(s.w[tw + c]) / static_cast<double>(s.w[tw]);
  };
  const auto tile_three = [&](std::uint32_t c) {
    return std::format("{:.1f}/{:.1f}/{:.1f}", tile_pct(a, c), tile_pct(m, c), tile_pct(b, c));
  };
  const auto bright_three = [&](std::uint32_t c) {
    return std::format("{:.0f}/{:.0f}/{:.0f}", a.w[tw + c] / 64.0, m.w[tw + c] / 64.0, b.w[tw + c] / 64.0);
  };
  TestLog(std::format("reflections: POP tile row {} col {} at SSR pass {}, its own rays before/pop/after: traced pixels "
                      "{}/{}/{}; first ray in %: screen {}, memory {}, hit without colour or nothing within reach {}, ended on a moving mesh "
                      "{}; brightness of the pixels whose first ray took the screen {}, the memory {}, ended on a moving "
                      "mesh {} (all {:.0f}/{:.0f}/{:.0f})",
                      best_tile / 4u, best_tile % 4u, m.w[0], a.w[tw], m.w[tw], b.w[tw], tile_three(1u), tile_three(2u),
                      tile_three(3u), tile_three(4u), bright_three(5u), bright_three(6u), bright_three(7u),
                      a.w[28u + best_tile] / 64.0, m.w[28u + best_tile] / 64.0, b.w[28u + best_tile] / 64.0));
  // Dec 4 2026 night (the frozen-camera pops: same hits, brighter screen colour): did the game's own image change
  // (under this tile, and over the whole screen), did the depth check flip, and did the highlight cap's base move?
  // And the whole screen's reflection, to tell a local pop from a global one.
  const auto screen_sum = [&](const FrameSample& s, std::uint32_t first, std::uint32_t stride, std::uint32_t c) {
    double sum = 0.0;
    for (std::uint32_t t = 0u; t < kPopTiles; ++t) sum += static_cast<double>(s.w[first + stride * t + c]);
    return sum / 64.0;
  };
  TestLog(std::format("reflections: POP tile row {} col {} at SSR pass {}, before/pop/after: the game's own image under its "
                      "traced pixels {}, under the whole screen's {:.0f}/{:.0f}/{:.0f}; whole screen's reflection "
                      "brightness {:.0f}/{:.0f}/{:.0f}; first rays in %: whose hit the depth check called hidden {}, that "
                      "hit remembered scenery {}, coloured by the object / surface colours or the sky map {}; the colour "
                      "pyramid's smallest level {:.4f}/{:.4f}/{:.4f}",
                      best_tile / 4u, best_tile % 4u, m.w[0], bright_three(8u),
                      screen_sum(a, kFrameTileWords, kFrameTileStride, 8u), screen_sum(m, kFrameTileWords, kFrameTileStride, 8u),
                      screen_sum(b, kFrameTileWords, kFrameTileStride, 8u), screen_sum(a, 28u, 1u, 0u),
                      screen_sum(m, 28u, 1u, 0u), screen_sum(b, 28u, 1u, 0u), tile_three(9u), tile_three(10u),
                      tile_three(11u), a.w[kFramePyramidWord] / 4096.0, m.w[kFramePyramidWord] / 4096.0,
                      b.w[kFramePyramidWord] / 4096.0));
  // Which rule changed the remembered scenery (the frozen pops of Dec 4 night: whole-screen ghost hits 47 -> 40 % for
  // one frame, same ghost count): the whole screen's other colour sources, the ghost passes' leave-outs and the ghost
  // table's counters (detroit_rt_scene_ghosts.glsli), before/pop/after.
  const auto raw_three = [&](std::uint32_t word) { return std::format("{}/{}/{}", a.w[word], m.w[word], b.w[word]); };
  TestLog(std::format("reflections: POP at SSR pass {}, whole screen before/pop/after: first rays in % borrowed {}, "
                      "object colour {}, surface colour {}, sky map {}, aimed cubemap {}; remembered objects left out by "
                      "the ghost budget {}, out of reach {}, as copies of a placed object {}, as copies of one placed "
                      "later {}, waiting to be remembered {}; ghost table: appended {}, not appended (placed this "
                      "frame) {}, new entries {}, largest origin move {} um, no cell {}, adopted {}, mesh gone {}, flat "
                      "matrix {}",
                      m.w[0], three(3u), three(44u), three(48u), three(52u), three(5u), raw_three(47u), raw_three(53u),
                      raw_three(54u), raw_three(55u), raw_three(49u), raw_three(kFrameStatsWords + 0u),
                      raw_three(kFrameStatsWords + 1u), raw_three(kFrameStatsWords + 2u), raw_three(kFrameStatsWords + 3u),
                      raw_three(kFrameStatsWords + 4u), raw_three(kFrameStatsWords + 5u), raw_three(kFrameStatsWords + 6u),
                      raw_three(kFrameStatsWords + 7u)));
  // Dec 4 2026 night, later (every fourth frame while walking, the tile's first rays ending on a moving mesh jumped from
  // ~2 % to ~30 % for one frame): what each frame did to the moving meshes those rays ended on, and the fills' counts.
  const auto fill_three = [&](std::uint32_t FillInfo::*member) {
    const FillInfo* fa = FillInfoFor(sc, a.w[0]);
    const FillInfo* fm = FillInfoFor(sc, m.w[0]);
    const FillInfo* fb = FillInfoFor(sc, b.w[0]);
    const auto one = [member](const FillInfo* f) { return f == nullptr ? std::string("?") : std::to_string(f->*member); };
    return one(fa) + "/" + one(fm) + "/" + one(fb);
  };
  TestLog(std::format("reflections: POP tile row {} col {} at SSR pass {}, moving meshes before/pop/after: first rays in % "
                      "that ended on one first built that frame (its positions maybe from before the game's skinning) {}, "
                      "refit or rebuilt with another object's positions {}, left with earlier positions {} (all moving "
                      "{}); fills: scene slot {}, moving instances placed {}, of them first built {}, with another "
                      "object's positions {}, left with earlier positions {}, left out by the test switch {}; moving "
                      "meshes rebuilt {}, refit {}",
                      best_tile / 4u, best_tile % 4u, m.w[0], tile_three(12u), tile_three(13u), tile_three(14u),
                      tile_three(4u), fill_three(&FillInfo::slot), fill_three(&FillInfo::moving),
                      fill_three(&FillInfo::moving_new), fill_three(&FillInfo::moving_other),
                      fill_three(&FillInfo::moving_stale), fill_three(&FillInfo::moving_out),
                      fill_three(&FillInfo::rebuilt), fill_three(&FillInfo::refit)));
}

// One SSR pass's counters (read at a fill, five passes late): into the 5-s window, and the pass
// before it is checked against its two neighbours.
void NoteFrameCounters(Scene& sc, const FrameSample& now) {
  const std::uint32_t id = now.w[0];
  if (id == 0u) return;
  auto& p = sc.pops;
  if (sc.frame_read != 0u) {
    const std::uint32_t step = id - sc.frame_read;  // unsigned: wraps like the pass numbers
    if (step == 0u || step > 0x80000000u) return;  // read already (or older)
    if (step > 1u) {
      p.missing += step - 1u;
      sc.frame_hist_count = 0u;
    }
  }
  sc.frame_read = id;
  ++p.frames;
  if (now.w[1] == 0u) {
    ++p.untraced;
    sc.frame_hist_count = 0u;
    return;
  }
  p.traced += now.w[1];
  for (std::size_t i = 0u; i < p.outcome.size(); ++i) p.outcome[i] += now.w[2u + i];
  p.ghost_hits += now.w[8];
  p.near_hits += now.w[9];
  p.moving_hits += now.w[10];
  p.retraced += now.w[11];
  p.object_coloured += now.w[44];
  p.holes += now.w[45];
  p.capped += now.w[46];
  p.budget_out += now.w[47];
  p.surface_coloured += now.w[48];
  p.ghosts_waiting += now.w[49];
  p.surface_written += now.w[50];
  p.surface_missed += now.w[51];
  p.map_coloured += now.w[52];
  p.out_of_reach += now.w[53];
  p.copies_placed += now.w[54];
  p.copies_older += now.w[55];
  p.wide_tied += now.w[325];
  p.wide_gap_max_mm = std::max(p.wide_gap_max_mm, now.w[326]);
  p.wide_left += now.w[327];
  g_spec_occ_traced.fetch_add(now.w[1], std::memory_order_relaxed);
  g_spec_occ_pixels.fetch_add(now.w[56], std::memory_order_relaxed);
  g_memory_shiny_skipped.fetch_add(now.w[78], std::memory_order_relaxed);
  g_mirror_first_rays.fetch_add(now.w[79], std::memory_order_relaxed);
  g_mirror_traced.fetch_add(now.w[1], std::memory_order_relaxed);
  for (std::size_t i = 0u; i < g_fill_motion.size(); ++i) {
    g_fill_motion[i].fetch_add(now.w[80u + i], std::memory_order_relaxed);
  }
  g_spec_occ_share.fetch_add(now.w[57], std::memory_order_relaxed);
  for (std::size_t i = 0u; i < g_gi_probe.size(); ++i) g_gi_probe[i].fetch_add(now.w[58u + i], std::memory_order_relaxed);
  for (std::size_t i = 0u; i < g_gi_stats.size(); ++i) g_gi_stats[i].fetch_add(now.w[66u + i], std::memory_order_relaxed);
  if (sc.frame_hist_count >= 3u) CheckPop(sc, sc.frame_hist[0], sc.frame_hist[1], sc.frame_hist[2], now);
  sc.frame_hist[0] = sc.frame_hist[1];
  sc.frame_hist[1] = sc.frame_hist[2];
  sc.frame_hist[2] = now;
  sc.frame_hist_count = std::min(sc.frame_hist_count + 1u, 3u);
}

float ReadPresetValue(const char* key, float fallback);  // below ([renodx-preset1] values)

// RtPocPassCopies (read at startup, default 0): keep the main pass's copies of the depth prepass's triangles
// as instances of their own (as before Dec 2).
[[nodiscard]] bool PassCopiesKept() {
  static const bool keep = ReadPresetValue("RtPocPassCopies", 0.f) >= 0.5f;
  return keep;
}

// Copies left out (under g_scene_mutex; the RTAO 5-s line): fills, prepass copies of a main-pass draw, other
// repeats of a placed static / moving mesh at the same matrix entry and index range.
struct PassCopyStats {
  std::uint64_t fills = 0u, prepass = 0u, static_copies = 0u, moving_copies = 0u;
};
PassCopyStats g_pass_copies;

// ---- AO ray probe (test builds, Dec 4 2026 night: the dark strip over the bedroom's framed picture) -----------
// dgi-refl-test.txt "aoprobe=x,y" (xegtao::g_rtao_probe_x / _y): the RTAO trace sends 64 extra rays from that screen
// spot each frame and records each closest hit (detroit_ao_rt ProbeRay); xegtao_runtime.cpp hands the block to
// NoteAoProbe 8 records later. The fills keep what each placed instance was (its draw), so the log names the objects.
// Lock order: g_scene_mutex, then g_ao_ray_probe_mutex (NoteAoProbe takes only the latter).
struct AoRayProbeInstance {
  std::uint32_t mesh = 0u;
  std::uint32_t vs_hash = 0u;
  std::uint32_t triangles = 0u;
  std::uint32_t object = 0u;  // the draw's object index
  std::uint8_t state = 0u;    // StateFlags
  std::uint8_t kind = 0u;     // bit 0 moving, 1 cloth in the camera's view (no object matrix), 2 character
                              // shader, 3 skinning output, 4 known (from this fill's draw)
};
struct AoRayProbeObject {
  AoRayProbeInstance info;
  std::uint32_t rays = 0u;        // rays whose closest hit it was
  std::uint32_t remembered = 0u;  // ... on a remembered copy
  std::uint32_t front = 0u;       // ... on a front face
  std::uint32_t not_opaque = 0u;  // ... on an instance without the opaque bit (alpha-tested: AO still hits it)
  double darkening = 0.0;         // sum of each ray's darkening (1 at the ray's start, 0 at the radius)
  double t_sum = 0.0;
  float nearest = 1e9f;
  std::array<float, 3> origin = {};  // the object's origin in the traced view (last seen)
};
struct AoRayProbeWindow {
  std::uint32_t frames = 0u, rays = 0u, misses = 0u, moving_dropped = 0u, fill_unknown = 0u;
  double darkening = 0.0;
  std::uint32_t pixel = 0u, mask = 0u;
  float view_z = 0.f, near_t = 0.f, radius = 0.f, moving_near_t = 0.f;
  std::array<float, 3> point = {}, normal = {};
  std::unordered_map<std::uint64_t, AoRayProbeObject> objects;  // key: mesh id, + 1 << 32 for remembered copies
};
std::mutex g_ao_ray_probe_mutex;
std::vector<std::pair<std::uint32_t, std::vector<AoRayProbeInstance>>> g_ao_ray_probe_fills;  // last 16 fills
AoRayProbeWindow g_ao_ray_probe_window;

[[nodiscard]] bool AoRayProbeOn() {
#ifdef DETROIT_TEST_TOOLS
  namespace xegtao = renodx::games::detroitbecomehuman::dlss::xegtao;
  return xegtao::g_rtao_probe_x.load(std::memory_order_relaxed) >= 0.f;
#else
  return false;
#endif
}

void NoteAoRayProbeFill(std::uint32_t fill, std::vector<AoRayProbeInstance>&& instances) {
  std::lock_guard lock(g_ao_ray_probe_mutex);
  if (g_ao_ray_probe_fills.size() >= 16u) g_ao_ray_probe_fills.erase(g_ao_ray_probe_fills.begin());
  g_ao_ray_probe_fills.emplace_back(fill, std::move(instances));
}

// Under g_scene_mutex, from the vkQueueSubmit hook: this frame's draws (the pool) become the
// instances of `slot_index`, whose top-level build the game's command buffer is about to run.
[[nodiscard]] bool FillScene(VkDevice device, VkQueue queue, std::uint32_t slot_index) {
  auto& sc = g_scene;
  auto& slot = sc.slots[slot_index];
  // The GPU may still read this slot's instances from its last use: keep them (stale but valid).
  if (slot.fence_used && g_vk.fence_status(device, slot.fence) != VK_SUCCESS) {
    ++sc.stats.slot_busy;
    return false;
  }
  // Last resort only: new meshes found no room for many fills in a row (the pools are fragmented or
  // everything is in use).
  if (sc.blas.size() > 1u && sc.blas[0].built && sc.no_room_fills > 240u) ResetScene(device, queue);
  ++sc.fill_serial;
  {
    const std::uint64_t fill_now = NowMs();
    sc.slow_frame = sc.last_fill_ms != 0u && fill_now > sc.last_fill_ms && fill_now - sc.last_fill_ms > kSlowFillGapMs;
    sc.last_fill_ms = fill_now;
    if (sc.slow_frame && sc.boost_fills != 0u) ++sc.boost_held;
  }
  if (g_cut_boost_request.exchange(false, std::memory_order_acq_rel) && g_cut_boost_live.load(std::memory_order_relaxed)) {
    sc.boost_fills = std::max(sc.boost_fills, kCutBoostFills);
    g_cut_boosts.fetch_add(1u, std::memory_order_relaxed);
  }
  // One-frame pop finder: this slot's part of the readback buffer was written by its last submit,
  // which has finished (fence above); this frame's submit, not yet made, writes it next.
  if (sc.memory_stats_readback.mapped != nullptr) {
    FrameSample sample;
    std::memcpy(sample.w.data(),
                static_cast<const std::uint8_t*>(sc.memory_stats_readback.mapped) + kReadbackFrameOffset
                    + static_cast<std::size_t>(slot_index) * kFrameRegionWords * 4u,
                sizeof(sample.w));
    NoteFrameCounters(sc, sample);
  }
  const std::uint64_t evictions_before = sc.stats.evictions;
  const std::uint64_t builds_before = sc.stats.builds;
  const std::uint64_t rebuilds_before = sc.stats.rebuilds;
  // This slot's previous instances are no longer read (its fence signalled): release their references.
  for (const std::uint32_t id : slot.ids) {
    if (id < sc.blas.size()) sc.blas[id].slot_refs &= static_cast<std::uint8_t>(~(1u << slot_index));
  }
  slot.ids.clear();
  // Refits by distance (Dec 1 review R1): this slot's last fill has finished (fence above), so its
  // instance pass wrote each moving instance's distance from the camera (NaN where it did not run).
  if (slot.distances.mapped != nullptr && !slot.movers.empty()) {
    const auto* distances = static_cast<const float*>(slot.distances.mapped);
    if (sc.mover_distance.size() < sc.blas.size()) sc.mover_distance.resize(sc.blas.size(), {-1.f, 0u});
    for (std::size_t i = 0u; i < slot.movers.size() && i < kInstanceCapacity; ++i) {
      const std::uint32_t id = slot.movers[i];
      if (id == 0u || id >= sc.mover_distance.size()) continue;
      const float distance = distances[i];
      if (!(distance >= 0.f) || distance > 1.0e6f) continue;
      auto& entry = sc.mover_distance[id];
      // The nearest of its instances in that fill (identical characters share a mesh slot's structure).
      if (entry.second == slot.movers_fill) {
        entry.first = std::min(entry.first, distance);
      } else {
        entry = {distance, slot.movers_fill};
      }
    }
  }
  // Worth 9 probe (Dec 5 2026, log only): this slot's last fill has finished, so its instances hold the transforms the
  // instances pass wrote (view space) and `frame` that fill's inverse view. Per moving structure: its world origin
  // against the fill before (consecutive fills only).
  if (slot.instances.mapped != nullptr && slot.frame.mapped != nullptr && !slot.movers.empty()) {
    const auto* placed_now = static_cast<const VkAccelerationStructureInstanceKHR*>(slot.instances.mapped);
    std::array<float, 16> iv = {};
    std::memcpy(iv.data(), slot.frame.mapped, 64u);
    std::unordered_map<std::uint32_t, std::array<float, 3>> origins;
    for (std::size_t i = 0u; i < slot.movers.size() && i < kInstanceCapacity; ++i) {
      const std::uint32_t id = slot.movers[i];
      if (id == 0u || placed_now[i].accelerationStructureReference == 0u) continue;
      const auto& m = placed_now[i].transform.matrix;
      const float x = m[0][3];
      const float y = m[1][3];
      const float z = m[2][3];
      origins.try_emplace(id, std::array<float, 3>{iv[0] * x + iv[4] * y + iv[8] * z + iv[12],
                                                   iv[1] * x + iv[5] * y + iv[9] * z + iv[13],
                                                   iv[2] * x + iv[6] * y + iv[10] * z + iv[14]});
    }
    if (sc.mover_origin_fill != 0u && sc.mover_origin_fill + 1u == slot.movers_fill) {
      for (const auto& [id, o] : origins) {
        const auto before = sc.mover_origin.find(id);
        if (before == sc.mover_origin.end()) continue;
        const double dx = o[0] - before->second[0];
        const double dy = o[1] - before->second[1];
        const double dz = o[2] - before->second[2];
        const double moved = std::sqrt(dx * dx + dy * dy + dz * dz);
        if (!(moved < 1.0e6)) continue;
        ++sc.stats.follow_compared;
        if (moved > 0.5) ++sc.stats.follow_jumped;
        sc.stats.follow_jump_max = std::max(sc.stats.follow_jump_max, moved);
      }
    }
    sc.mover_origin.swap(origins);
    sc.mover_origin_fill = slot.movers_fill;
  }
  slot.movers.clear();
  DropMeshesOfDestroyedBuffers();
  DestroyRetired(device, false);
  DestroyRetiredStructures(device, false);
  FreeResetLeftovers(device, false);  // a scene reset's old structures and pools (Dec 5 2026)
  UpdatePoolBudget(device);           // the video-memory budget, once a second (Dec 5 2026)
  EvictLeastUsed(device);
  if (ReflectionGhostsEnabled() && sc.memory_stats_readback.mapped != nullptr) {
    // Ghost diagnostics: the GPU's ghost count (copied at each SSR pass) with the placed instances of
    // about the same frame. A sudden fall of their sum is what a flicker of the scene looks like.
    std::array<std::uint32_t, 8> ghost_words = {};
    // This slot's own copy (its submit has finished; see the pop finder above), not the shared words 8-15 that
    // every submit overwrites: a frame is then counted once (review Fix 21, Dec 5 2026).
    std::memcpy(ghost_words.data(),
                static_cast<const std::uint8_t*>(sc.memory_stats_readback.mapped) + kReadbackFrameOffset
                    + (static_cast<std::size_t>(slot_index) * kFrameRegionWords + kFrameStatsWords) * 4u,
                sizeof(ghost_words));
    const std::uint32_t ghosts = ghost_words[0];
    g_ghosts_last.store(ghosts, std::memory_order_relaxed);  // the cost-driven budget starts from it
    auto& st = sc.stats;
    st.ghost_store_failed += ghost_words[4];
    st.ghost_adopted += ghost_words[5];
    st.ghost_lost_max = std::max(st.ghost_lost_max, ghost_words[6]);
    st.ghost_singular += ghost_words[7];
    if (static_cast<std::uint64_t>(ghost_words[0]) + sc.placed_prev > kInstanceCapacity) {
      st.ghost_over_capacity += static_cast<std::uint64_t>(ghost_words[0]) + sc.placed_prev - kInstanceCapacity;
      ++st.ghost_over_capacity_fills;
    }
    st.ghost_dups += ghost_words[1];
    st.ghost_dups_max = std::max(st.ghost_dups_max, ghost_words[1]);
    st.ghost_claims += ghost_words[2];
    st.ghost_claims_max = std::max(st.ghost_claims_max, ghost_words[2]);
    st.ghost_shift_max_um = std::max(st.ghost_shift_max_um, ghost_words[3]);
    if (ghost_words[3] > 1000u) ++st.ghost_shift_fills_1mm;
    st.ghost_min = st.ghost_samples == 0u ? ghosts : std::min(st.ghost_min, ghosts);
    st.ghost_max = st.ghost_samples == 0u ? ghosts : std::max(st.ghost_max, ghosts);
    ++st.ghost_samples;
    const std::uint32_t total = ghosts + sc.placed_prev;
    if (sc.ghost_scene_prev >= 200u && static_cast<std::uint64_t>(total) * 4u < static_cast<std::uint64_t>(sc.ghost_scene_prev) * 3u) {
      ++st.scene_drops;
    }
    if (st.ghost_samples > 1u) {
      st.scene_change_max = std::max(st.scene_change_max,
                                     total > sc.ghost_scene_prev ? total - sc.ghost_scene_prev : sc.ghost_scene_prev - total);
    }
    sc.ghost_scene_prev = total;
  }
  const std::uint64_t taa_key = g_taa_key.load(std::memory_order_relaxed);
  const std::uint64_t main_key =
      taa_key != 0u ? taa_key : ((static_cast<std::uint64_t>(slot.width) << 32u) | slot.height);
  const auto frame_key = [](const DrawRecord& r) {
    return r.matrix_buffer * 0x9E3779B97F4A7C15ull ^ (r.matrix_base + 0x632BE59BD9B4E019ull);
  };
  ResolvePoolAtSubmit(device, main_key);
  sc.stats.pool_records += g_pool.size();
  if (sc.fill_serial % 32u == 0u || sc.stats.last_depth_keys.empty()) {
    // Diagnostics: the pool's depth targets (for the 5-s line; every 32nd fill, not every frame).
    std::unordered_map<std::uint64_t, std::uint32_t> depth_counts;
    for (const auto& r : g_pool) ++depth_counts[r.depth_key];
    std::vector<std::pair<std::uint32_t, std::uint64_t>> ranked;
    for (const auto& [key, n] : depth_counts) ranked.emplace_back(n, key);
    std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    std::string text;
    for (std::size_t i = 0u; i < ranked.size() && i < 4u; ++i) {
      text += std::format("{}{}x{}: {}", i == 0u ? "" : ", ", static_cast<std::uint32_t>(ranked[i].second >> 32u),
                          static_cast<std::uint32_t>(ranked[i].second & 0xFFFFFFFFu), ranked[i].first);
    }
    sc.stats.last_depth_keys = text;
  }
  // This frame's draws: the matrices key submitted last (a frame's tail submitted after its SSR
  // pass ends up in the next pool with the previous frame's key).
  auto& newest = sc.fill_newest;  // key -> highest submit number
  newest.clear();
  for (std::size_t i = 0u; i < g_pool.size(); ++i) {
    const auto& r = g_pool[i];
    if (r.depth_key != main_key || r.matrix_buffer == 0u) continue;
    auto& seq = newest[frame_key(r)];
    seq = std::max(seq, g_pool_seq[i]);
  }
  std::uint64_t chosen = 0u, chosen_seq = 0u;
  for (const auto& [key, seq] : newest) {
    if (seq >= chosen_seq) {
      chosen = key;
      chosen_seq = seq;
    }
  }
  sc.stats.last_keys = static_cast<std::uint32_t>(newest.size());
  // Room for new meshes this frame?
  bool can_build = EnsureBuildRing(device, queue);
  BuildContext* build_context = nullptr;
  if (can_build) {
    build_context = &sc.builds[sc.build_next];
    if (g_vk.fence_status(device, build_context->fence) != VK_SUCCESS) {
      can_build = false;
      build_context = nullptr;
    } else if (build_context->timed && build_context->queries != VK_NULL_HANDLE) {
      std::array<std::uint64_t, 2> stamps = {};
      if (g_vk.query_results(device, build_context->queries, 0u, 2u, sizeof(stamps), stamps.data(),
                             sizeof(std::uint64_t), VK_QUERY_RESULT_64_BIT)
          == VK_SUCCESS) {
        sc.stats.build_gpu_ms += static_cast<double>(stamps[1] - stamps[0]) * g_timestamp_period_ns / 1e6;
        ++sc.stats.build_gpu_count;
      }
      build_context->timed = false;
    }
  }
  // Compaction: this context's last measured sizes, then this fill's copies (planned BEFORE the
  // instances are placed, so they already point at the compacted structures).
  std::vector<CompactCopy> compact_copies;
  if (build_context != nullptr && build_context->compact_queries != VK_NULL_HANDLE) {
    ReadCompactedSizes(device, *build_context);
    PlanCompaction(device, &compact_copies);
  }
  std::vector<std::uint32_t> to_build;
  auto& building = sc.fill_building;
  building.clear();
  if (can_build && !sc.blas.empty() && !sc.blas[0].built) {
    to_build.push_back(0u);
    building.insert(0u);
  }
  const auto range_key = [](const DrawRecord& r) {
    std::uint64_t range = r.index_buffer * 0x9E3779B97F4A7C15ull;
    range ^= r.index_offset_bytes + 0x7F4A7C159E3779B9ull + (range << 6u) + (range >> 2u);
    range ^= (static_cast<std::uint64_t>(r.index_count) << 20u) ^ r.vertex_stride;
    return range;
  };
  {
    // Which index ranges of the skinning-output buffers move (offsets change, same object count).
    std::unordered_map<std::uint64_t, std::vector<std::uint64_t>> offsets;
    for (const auto& r : g_pool) {
      if (r.depth_key != main_key || !r.has_transform || !r.skin_output || r.character_shader
          || r.matrix_buffer == 0u || frame_key(r) != chosen || r.frame + 1u < g_frame_serial || r.entry_changed) {
        continue;
      }
      offsets[range_key(r)].push_back(r.position_buffer ^ (r.vertex_offset_bytes * 0x632BE59BD9B4E019ull));
    }
    for (auto& [range, list] : offsets) {
      std::sort(list.begin(), list.end());
      list.erase(std::unique(list.begin(), list.end()), list.end());
      auto& motion = sc.ranges[range];
      const bool changed = motion.previous_fill + 1u == sc.fill_serial && motion.previous.size() == list.size()
                           && motion.previous != list;
      if (changed) {
        motion.moving = true;
        motion.last_change_fill = sc.fill_serial;
      } else if (motion.moving && sc.fill_serial - motion.last_change_fill > kMovingDecayFills) {
        motion.moving = false;  // a culling swap or a slot re-point, not motion
      }
      motion.previous = std::move(list);
      motion.previous_fill = sc.fill_serial;
    }
    if (sc.ranges.size() > 200000u) sc.ranges.clear();
  }
  std::vector<std::uint32_t> refit;
  auto& refit_seen = sc.fill_refit_seen;
  refit_seen.clear();
  auto& placed = sc.fill_placed;
  placed.clear();
  struct MovingCandidate {
    std::uint32_t id = 0u;
    VkDeviceAddress vertex_address = 0u;
    std::uint64_t identity = 0u;
    bool identity_changed = false;
    std::uint32_t rebuild_rank = 4u;
  };
  std::vector<MovingCandidate> candidates;
  auto* instance_data = static_cast<VkAccelerationStructureInstanceKHR*>(slot.instances.mapped);
  auto* job_data = static_cast<std::uint8_t*>(slot.jobs.mapped);
  auto& pending = sc.fill_pending;  // this fill's instances, written sorted by flags after the loop
  pending.clear();
  std::uint64_t matrix_memo_buffer = 0u;
  std::optional<GameBuffer> matrix_memo;
  std::uint32_t count = 0u;
  std::uint64_t used_records = 0u;
  bool no_room = false;
  // Moving meshes: which object draws an index range. A matrix-drawn object is known by its matrix's
  // INDEX in this frame's block (the block moves through a ring every frame, so its address, used until
  // Dec 1, was new every frame: ~1,000 moving meshes per fill got "another object's positions", most only
  // refit with them, which slows rays and can show a wrong pose for a frame). Cloth: its positions.
  // Dec 1 test: the matrix index changed every frame too ("another object's positions" unchanged), so
  // the S_INDICES object number is used now; both are counted below (how often each is seen again in
  // the next fill) to show which one, if any, follows an object.
  const auto object_identity = [](const DrawRecord& r) -> std::uint64_t {
    if (r.matrix_buffer != 0u) {
      return 0x4F424A0000000000ull ^ (r.matrix_buffer * 0x9E3779B97F4A7C15ull) ^ r.object_index;
    }
    return r.position_buffer ^ (r.vertex_offset_bytes * 0x632BE59BD9B4E019ull);
  };
  auto& identity_now_object = sc.identity_now_object;
  auto& identity_now_matrix = sc.identity_now_matrix;
  identity_now_object.clear();
  identity_now_matrix.clear();
  sc.identity_now_positions.clear();
  // Each object keeps its structure slot from fill to fill (two passes of the same object share it,
  // identical characters get their own). A new object takes the slot unused the longest (not one used
  // in this fill), so a range never has more slots than objects drawn at once (as before Dec 1), even
  // if the game's matrix indices are not stable.
  if (sc.dynamic_ranges.size() > 50000u) sc.dynamic_ranges.clear();
  const auto dynamic_slot = [&sc, &range_key](const DrawRecord& r, std::uint64_t identity) -> std::uint64_t {
    auto& range = sc.dynamic_ranges[range_key(r)];
    std::size_t free_slot = range.identity.size();
    for (std::size_t i = 0u; i < range.identity.size(); ++i) {
      if (range.identity[i] == identity) {
        range.used_fill[i] = sc.fill_serial;
        return i;
      }
      if (range.used_fill[i] != sc.fill_serial
          && (free_slot == range.identity.size() || range.used_fill[i] < range.used_fill[free_slot])) {
        free_slot = i;
      }
    }
    if (free_slot == range.identity.size()) {
      range.identity.push_back(identity);
      range.used_fill.push_back(sc.fill_serial);
    } else {
      range.identity[free_slot] = identity;
      range.used_fill[free_slot] = sc.fill_serial;
    }
    return free_slot;
  };
  // RTAO probe 2 (log only): would a fill at the game's AO submit have this frame's objects?
  const std::uint64_t probe_ao_seq = g_ao_probe.frame.ao_submit != 0u ? g_ao_probe.frame.ao_submit_seq : 0u;
  std::unordered_set<std::uint64_t> probe_early_objects;
  std::unordered_set<std::uint64_t> probe_early_matrices;
  // Probe 3 (Dec 2): the mesh of each early object, by its matrix (several parts can share one).
  struct ProbeMesh {
    std::uint64_t index_buffer;
    std::uint64_t index_offset;
    std::uint64_t position_buffer;
    std::uint64_t vertex_offset;
    std::uint32_t index_count;
    std::uint32_t stride;
    std::uint8_t state;
  };
  std::unordered_map<std::uint64_t, std::vector<ProbeMesh>> probe_early_meshes;
  struct ProbeLate {
    std::uint64_t object;
    std::uint64_t matrix;
    std::uint32_t vs_hash;
    bool moving;
    ProbeMesh mesh;
  };
  std::vector<ProbeLate> probe_late_objects;
  // RTAO tests 3-4 (Dec 2): the depth prepass and the main pass (depth test EQUAL) draw with the same matrix
  // entry and index range, from another vertex range. Keeping the prepass's copy alone (test 4) left 26 % of
  // the reflection rays without a hit (0.1 % before) at the same spot: the prepass copy is not the geometry
  // the screen shows. So per matrix entry and index range the main pass's copy is kept and the prepass's is
  // left out; other repeats keep the first placed. RtPocPassCopies=1: both, as before.
  const bool drop_copies = !PassCopiesKept();
  const auto pass_key = [](const DrawRecord& r) {
    return 0x5A5A000000000000ull ^ (r.matrix_buffer * 0x9E3779B97F4A7C15ull)
           ^ ((r.matrix_offset_bytes + 1u) * 0xC2B2AE3D27D4EB4Full) ^ (r.index_buffer * 0x632BE59BD9B4E019ull)
           ^ (r.index_offset_bytes * 0xD6E8FEB86659FD93ull) ^ static_cast<std::uint64_t>(r.index_count);
  };
  auto& equal_places = sc.fill_static_places;  // the main pass's places (depth test EQUAL)
  equal_places.clear();
  // RT sun shadows, leaves (Dec 2 ~3:25 pm; the author: "blocky tree shadow"): index ranges drawn with an alpha test
  // (a discarding pixel shader) without depth test EQUAL, i.e. the depth prepass of leaves, fences and hair. The main
  // pass draws the same triangles again with EQUAL and a shader that does not discard (the prepass already cut the
  // holes), and that copy is the one placed (below, or the only one for meshes without an object matrix): it was
  // solid for shadow rays, so tree tops cast hard, blocky shadows. Such a copy now takes the prepass's alpha test.
  static std::unordered_set<std::uint64_t> alpha_ranges;  // under g_scene_mutex
  alpha_ranges.clear();
  const auto range_of = [](const DrawRecord& r) {
    return 0xA1FA000000000000ull ^ (r.index_buffer * 0x632BE59BD9B4E019ull)
           ^ (r.index_offset_bytes * 0xD6E8FEB86659FD93ull) ^ static_cast<std::uint64_t>(r.index_count);
  };
  for (const auto& r : g_pool) {
    if (r.depth_key != main_key || r.index_count < 3u || r.frame + 1u < g_frame_serial) continue;
    if ((r.state & kStateAlphaTest) != 0u && (r.state & kStateDepthEqual) == 0u) alpha_ranges.insert(range_of(r));
  }
  std::uint64_t alpha_from_prepass = 0u;
  std::uint64_t see_through_placed = 0u;  // glass and other see-through draws (Dec 8 2026; log)
  // See-through leaves: the game's bindless set of the draws with an entry, and its layout. The last fill's stays while
  // draws use it (the trace's pipeline is made per layout; switching every fill would remake it every frame).
  std::uint64_t leaf_set = 0u;
  std::uint64_t leaf_layout = 0u;
  std::unordered_map<std::uint64_t, const DrawRecord*> leaf_by_place;  // place -> the prepass's leaf draw (below)
  // Dec 8 2026 (play test: "the game's set changed" on 1199 of 1200 fills, 0 leaf instances): the game binds a new
  // set every frame, so a set kept from the last fill never matched. Each fill now takes the set most of its own leaf
  // draws were recorded with.
  if (LeavesWanted()) {
    std::unordered_map<std::uint64_t, std::pair<std::uint32_t, std::uint64_t>> leaf_sets;  // set -> draws, layout
    g_leaf_frame = 0u;
    for (const auto& r : g_pool) {
      if (r.leaf_bits != 0u && r.set1 != 0u && r.depth_key == main_key && r.frame + 1u >= g_frame_serial) {
        g_leaf_frame = std::max(g_leaf_frame, r.frame);
      }
    }
    for (const auto& r : g_pool) {
      if (r.leaf_bits == 0u || r.set1 == 0u || r.depth_key != main_key || !r.has_transform) continue;
      if (r.frame != g_leaf_frame || (r.matrix_buffer != 0u && frame_key(r) != chosen)) continue;
      // Dec 8 2026 (counters: 195 leaf draws per fill in the pool, 0 reached placement): the leaf draw with the cut-out
      // test is the depth prepass, which is dropped for the main pass's depth-equal copy (no discard, no leaf bits).
      // The kept copy takes the prepass's leaf data by their shared place.
      if (r.matrix_buffer != 0u) leaf_by_place.try_emplace(pass_key(r), &r);
      auto& entry = leaf_sets[r.set1];
      ++entry.first;
      entry.second = r.set1_layout;
    }
    std::uint32_t most = 0u;
    std::uint64_t all = 0u;
    for (const auto& [set, entry] : leaf_sets) all += entry.first;
    g_leaf_pool_draws.fetch_add(all, std::memory_order_relaxed);
    g_leaf_pool_sets.fetch_add(leaf_sets.size(), std::memory_order_relaxed);
    for (const auto& [set, entry] : leaf_sets) {
      if (entry.first > most && entry.second != 0u) {
        most = entry.first;
        leaf_set = set;
        leaf_layout = entry.second;
      }
    }
    g_leaf_chosen_draws.fetch_add(most, std::memory_order_relaxed);
  }
  bool leaf_matched = false;              // ... a draw of this fill used it
  std::uint64_t leaf_other_set = 0u;      // ... leaf draws left opaque: recorded with another set
  std::uint64_t leaf_next_set = 0u;       // ... the first other set seen (taken next fill if none used this one)
  std::uint64_t leaf_next_layout = 0u;
  if (drop_copies) {
    ++g_pass_copies.fills;
    for (const auto& r : g_pool) {
      if (r.depth_key != main_key || !r.has_transform || r.index_count < 3u || r.vertex_stride < 12u) continue;
      if (r.matrix_buffer == 0u || frame_key(r) != chosen || r.frame + 1u < g_frame_serial) continue;
      if ((r.state & kStateDepthEqual) != 0u) equal_places.insert(pass_key(r));
    }
  }
  for (const auto& r : g_pool) {
    if (count >= kInstanceCapacity) break;
    if (r.depth_key != main_key || !r.has_transform || r.index_count < 3u || r.vertex_stride < 12u) continue;
    if (r.matrix_buffer != 0u && frame_key(r) != chosen) continue;
    if (r.frame + 1u < g_frame_serial) {
      ++sc.stats.stale_skipped;
      continue;
    }
    if ((r.state & kStateNoDepthWrite) != 0u && (r.state & kStateDepthEqual) == 0u) continue;  // see-through
    if (r.matrix_buffer == 0u && !r.has_view) continue;  // cloth without the camera's view
    ++used_records;
    // Moving meshes (characters, cloth) get new positions every frame, often at a new place in a
    // ring: one structure per object and index range, refit below with this frame's positions.
    bool dynamic = r.matrix_buffer == 0u || r.character_shader;
    if (!dynamic && r.skin_output) {
      const auto motion = sc.ranges.find(range_key(r));
      dynamic = motion != sc.ranges.end() && motion->second.moving;
    }
    if (drop_copies && r.matrix_buffer != 0u && (r.state & kStateDepthEqual) == 0u
        && equal_places.count(pass_key(r)) != 0u) {
      ++g_pass_copies.prepass;  // the main pass's copy (depth test EQUAL) is placed instead
      continue;
    }
    if (dynamic && r.matrix_buffer != 0u) {
      // Identity test: is this object's number (or matrix index) in this range also in the last fill?
      const std::uint64_t range = range_key(r);
      const std::uint64_t by_object = range ^ (static_cast<std::uint64_t>(r.object_index) * 0x9E3779B97F4A7C15ull);
      const std::uint64_t by_matrix = range ^ (static_cast<std::uint64_t>(r.matrix_index) * 0x632BE59BD9B4E019ull);
      if (identity_now_object.insert(by_object).second) {
        ++sc.stats.identity_records;
        if (sc.identity_last_object.count(by_object) != 0u) ++sc.stats.identity_kept_object;
      }
      if (identity_now_matrix.insert(by_matrix).second && sc.identity_last_matrix.count(by_matrix) != 0u) {
        ++sc.stats.identity_kept_matrix;
      }
      const std::uint64_t by_positions =
          range ^ (r.position_buffer * 0xD6E8FEB86659FD93ull) ^ (r.vertex_offset_bytes * 0x9E3779B97F4A7C15ull);
      if (sc.identity_now_positions.insert(by_positions).second
          && sc.identity_last_positions.count(by_positions) != 0u) {
        ++sc.stats.identity_kept_positions;
      }
    }
    const std::uint64_t moving_slot = dynamic ? dynamic_slot(r, object_identity(r)) : 0u;
    if (dynamic && r.matrix_buffer != 0u && moving_slot != 0u) ++sc.stats.identity_shared;
    const MeshKey key = dynamic ? MeshKey{0xD1A0000000000000ull ^ moving_slot, 0u,
                                          r.index_buffer, r.index_offset_bytes, r.index_count, r.vertex_stride}
                                : MeshKey{r.position_buffer, r.vertex_offset_bytes, r.index_buffer,
                                          r.index_offset_bytes, r.index_count, r.vertex_stride};
    std::uint32_t id;
    const auto found = sc.meshes.find(key);
    if (found != sc.meshes.end()) {
      id = found->second;
    } else {
      if (!can_build
          || to_build.size() >= ((sc.boost_fills != 0u && !sc.slow_frame) ? kMaxBuildsPerFill * 5u : kMaxBuildsPerFill)) {
        ++sc.stats.fill_skipped_budget;
        continue;
      }
      if (r.entry_changed) continue;  // never build a mesh (static or moving) from a changed entry
      SceneBlas blas;
      int why = kRejectNone;
      if (!MakeBlasJob(device, r, dynamic, &blas.job, &why)) {
        ++sc.stats.rejected;
        ++sc.stats.rejected_why[static_cast<std::size_t>(std::clamp(why, 0, kRejectCount - 1))];
        continue;
      }
      blas.dynamic = blas.job.dynamic;
      if (blas.job.sizes.buildScratchSize > kBuildScratchBytes) {
        ++sc.stats.fill_skipped_budget;
        continue;
      }
      if (!PoolAllocate(device, sc.index_pool, static_cast<std::uint64_t>(blas.job.range.primitiveCount) * 12u,
                        &blas.indices)) {
        ++sc.stats.no_room;
        no_room = true;
        continue;
      }
      if (!PoolAllocate(device, sc.structures, blas.job.sizes.accelerationStructureSize, &blas.storage)) {
        PoolFree(sc.index_pool, blas.indices);
        ++sc.stats.no_room;
        no_room = true;
        continue;
      }
      blas.job.geometry.geometry.triangles.indexData.deviceAddress = BlockAddress(sc.index_pool, blas.indices);
      const auto& chunk = sc.structures.chunks[blas.storage.chunk];
      VkAccelerationStructureCreateInfoKHR create = {};
      create.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
      create.buffer = chunk.buffer.buffer;
      create.offset = chunk.base + blas.storage.offset;
      create.size = blas.job.sizes.accelerationStructureSize;
      create.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
      if (g_vk.create_as(device, &create, nullptr, &blas.handle) != VK_SUCCESS) {
        PoolFree(sc.index_pool, blas.indices);
        PoolFree(sc.structures, blas.storage);
        continue;
      }
      VkAccelerationStructureDeviceAddressInfoKHR address = {};
      address.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR;
      address.accelerationStructure = blas.handle;
      blas.address = g_vk.as_address(device, &address);
      blas.key = key;
      blas.alive = true;
      blas.vs_hash = r.vs_hash;
      blas.state = r.state;
      blas.identity = object_identity(r);
      blas.built_fill = sc.fill_serial;
      blas.last_refit_fill = sc.fill_serial;
      blas.needs_rebuild = dynamic;  // one rebuild at first use (it may predate this frame's skinning)
      if (!sc.free_ids.empty()) {
        id = sc.free_ids.back();
        sc.free_ids.pop_back();
        sc.blas[id] = blas;
      } else {
        id = static_cast<std::uint32_t>(sc.blas.size());
        sc.blas.push_back(blas);
      }
      sc.meshes.emplace(key, id);
      if (id < sc.mover_distance.size()) sc.mover_distance[id] = {-1.f, 0u};  // a reused id: no old distance
      if (!dynamic) NoteBufferMesh(r.position_buffer, id);
      NoteBufferMesh(r.index_buffer, id);
      to_build.push_back(id);
      building.insert(id);
      if (dynamic) {
        ++sc.stats.dynamic_created;
      } else {
        ++sc.stats.static_created;
        if (sc.stats.new_static_shaders.size() < 256u || sc.stats.new_static_shaders.count(r.vs_hash) != 0u) {
          ++sc.stats.new_static_shaders[r.vs_hash];
        }
      }
    }
    auto& blas = sc.blas[id];
    const bool building_now = !blas.built && building.count(id) != 0u;
    if (!blas.built && !building_now) continue;
    // Instance transform: the object's matrix (read on the GPU), or the camera's view (cloth).
    VkDeviceAddress matrix_address = 0u;
    if (r.matrix_buffer != 0u) {
      // Nearly every record uses the same matrices buffer: looked up once per fill, not per record.
      if (r.matrix_buffer != matrix_memo_buffer) {
        matrix_memo_buffer = r.matrix_buffer;
        matrix_memo = GameBufferWithAddress(device, r.matrix_buffer);
      }
      if (!matrix_memo.has_value() || !matrix_memo->addressable || matrix_memo->address == 0u
          || r.matrix_offset_bytes + 64u > matrix_memo->size) {
        continue;
      }
      matrix_address = matrix_memo->address + r.matrix_offset_bytes;
    }
    // The same mesh drawn twice in the same place (depth prepass and main pass) is one instance.
    std::uint64_t place = (static_cast<std::uint64_t>(id) << 40u) ^ matrix_address;
    if (r.matrix_buffer == 0u) {
      std::uint32_t view_bits = 0u;
      std::memcpy(&view_bits, &r.view[12], 4u);
      place ^= 0xC107000000000000ull ^ view_bits;
    }
    // RTAO probe 3 (Dec 2): the main pass draws the depth prepass's triangles again (same matrix, same index
    // buffer, offset and count, another vertex range; depth test EQUAL): ~40 % of the placed objects were such
    // copies, overlapping exactly (NVIDIA: overlapping instances cost every ray in the overlap). One instance
    // per matrix and index range for static meshes: the first placed (the prepass's). RtPocPassCopies=1 keeps
    // both, as before.
    const bool pass_place = drop_copies && r.matrix_buffer != 0u;
    if (pass_place) place = pass_key(r);
    const bool probe_late = probe_ao_seq != 0u && g_pool_seq[static_cast<std::size_t>(&r - g_pool.data())] > probe_ao_seq;
    if (const auto [kept, inserted] = placed.try_emplace(place, pending.size()); !inserted) {
      // RT sun shadows: a dropped copy that discards (a prepass with the alpha test) makes the kept one alpha-tested.
      if ((r.state & kStateAlphaTest) != 0u && kept->second < pending.size()) {
        pending[kept->second].instance.mask &= static_cast<std::uint8_t>(~(kMaskOpaqueStatic | kMaskOpaqueMoving));
      }
      // See-through leaves: the dropped copy's cut-out test (the prepass's), with the kept one's index copy (same
      // index range).
      if (r.leaf_bits != 0u && kept->second < pending.size() && pending[kept->second].leaf[6] == 0u
          && (leaf_set == 0u || r.set1 == leaf_set)) {
        auto& kept_one = pending[kept->second];
        const auto& kept_blas = sc.blas[kept_one.mesh];
        if (kept_blas.indices.size != 0u
            && LeafEntry(device, r, BlockAddress(sc.index_pool, kept_blas.indices), &kept_one.leaf)) {
          kept_one.instance.flags |= VK_GEOMETRY_INSTANCE_FORCE_NO_OPAQUE_BIT_KHR;
          leaf_set = r.set1;
          leaf_layout = r.set1_layout;
          leaf_matched = true;
        }
      }
      ++sc.stats.fill_duplicates;
      if (pass_place) ++(blas.dynamic ? g_pass_copies.moving_copies : g_pass_copies.static_copies);
      if (probe_ao_seq != 0u) ++(probe_late ? g_ao_probe.window.late_duplicates : g_ao_probe.window.early_duplicates);
      continue;
    }
    if (probe_ao_seq != 0u) {
      // RTAO probe 2 (log only): placed from a draw submitted by the AO submit, or only later.
      const std::uint64_t object = r.matrix_buffer != 0u ? (r.matrix_buffer * 0x9E3779B97F4A7C15ull) ^ r.object_index : 0u;
      const ProbeMesh mesh = {r.index_buffer, r.index_offset_bytes, r.position_buffer, r.vertex_offset_bytes,
                              r.index_count, r.vertex_stride, r.state};
      if (!probe_late) {
        ++g_ao_probe.window.early;
        if ((r.state & kStateDepthEqual) != 0u) ++g_ao_probe.window.early_equal;
        if (object != 0u) probe_early_objects.insert(object);
        if (matrix_address != 0u) {
          probe_early_matrices.insert(matrix_address);
          probe_early_meshes[matrix_address].push_back(mesh);
        }
      } else {
        ++g_ao_probe.window.late;
        if ((r.state & kStateDepthEqual) != 0u) ++g_ao_probe.window.late_equal;
        probe_late_objects.push_back({object, matrix_address, r.vs_hash, blas.dynamic, mesh});
      }
    }
    VkAccelerationStructureInstanceKHR instance = {};
    if (r.matrix_buffer == 0u) {
      for (std::size_t row = 0u; row < 3u; ++row) {
        for (std::size_t column = 0u; column < 4u; ++column) instance.transform.matrix[row][column] = r.view[column * 4u + row];
      }
    } else {
      instance.transform.matrix[0][0] = 1.f;
      instance.transform.matrix[1][1] = 1.f;
      instance.transform.matrix[2][2] = 1.f;
    }
    instance.instanceCustomIndex = count & 0xFFFFFFu;  // set again after sorting
    instance.mask = blas.dynamic ? 0x02u : (0x01u | kMaskPlacedStatic);  // F9 probe: rays can leave out either kind
    bool alpha_tested = (r.state & kStateAlphaTest) != 0u;
    if (!alpha_tested && (r.state & kStateDepthEqual) != 0u && alpha_ranges.count(range_of(r)) != 0u) {
      alpha_tested = true;  // the main pass's copy of an alpha-tested prepass draw (see alpha_ranges)
      ++alpha_from_prepass;
    }
    // Dec 8 2026 (the author, Plaza glass roof, marks 8 and 9: "the sun goes through the glass" in the game, but with RT
    // sun shadows on the area under it was dark): see-through draws (blending on, or no depth write outside a depth-
    // equal main pass: glass, haze, decals) never block the sun and never count toward a mesh being solid.
    const bool see_through = SeeThrough(r.state);
    if (see_through) ++see_through_placed;
    // Remembered copies of solid meshes cast RT sun shadows (Dec 7 2026; the author: "shadows disappear and reappear
    // depending on the direction the camera is pointing": trees off screen are only remembered copies, mask 0x01, which
    // the shadow rays (0x10) never hit). The mesh's alive entry says whether it is solid (bit 1).
    if (!blas.dynamic && id < kGhostIds && !see_through) {
      const bool was_solid = BlasSolid(blas);
      if (alpha_tested) {
        if (blas.seen_alpha < 0xFFFFu) ++blas.seen_alpha;
      } else {
        if (blas.seen_opaque < 0xFFFFu) ++blas.seen_opaque;
      }
      if (BlasSolid(blas) != was_solid) SetAliveAddress(id);
    }
    // Dec 8 2026 (the author: tree branches' shadows still pop a little): a solid mesh drawn dithered while it fades between
    // levels of detail was left out of the shadow rays for those frames (and its remembered copy too: it was placed),
    // so its shadow dropped out during every fade. A mesh that is solid by its counts stays solid through a fade.
    if (!see_through && (!alpha_tested || (!blas.dynamic && id < kGhostIds && BlasSolid(blas)))) {
      instance.mask |= blas.dynamic ? kMaskOpaqueMoving : kMaskOpaqueStatic;
    }
    // Facing culling allowed (Dec 5 2026): only RTAO's rays ask for it (back faces skipped in hardware, detroit_ao_rt
    // AoRayFlags); every other ray type hits both sides as before.
    instance.flags = 0u;
    // See-through leaves (Dec 8 2026): with a table entry the instance is non-opaque; only the reflection trace's
    // rays (no Opaque flag) see that, every other ray type still forces opaque.
    std::array<std::uint32_t, 12> leaf = {};
    // The draw with the leaf data: this one, or the dropped prepass at the same place (Dec 8 2026).
    const DrawRecord* lr = &r;
    if (r.leaf_bits == 0u && r.matrix_buffer != 0u && !leaf_by_place.empty()) {
      const auto pre = leaf_by_place.find(pass_key(r));
      if (pre != leaf_by_place.end() && pre->second->index_count == r.index_count
          && pre->second->index_offset_bytes == r.index_offset_bytes) {
        lr = pre->second;
      }
    }
    // One bindless set per fill (the trace binds one): draws recorded with another set stay opaque (counted).
    if (lr->leaf_bits != 0u && leaf_set != 0u && lr->set1 != leaf_set) {
      ++leaf_other_set;
      if (leaf_next_set == 0u) {
        leaf_next_set = lr->set1;
        leaf_next_layout = lr->set1_layout;
      }
    } else if (lr->leaf_bits != 0u && blas.indices.size != 0u
               && LeafEntry(device, *lr, BlockAddress(sc.index_pool, blas.indices), &leaf)) {
      instance.flags |= VK_GEOMETRY_INSTANCE_FORCE_NO_OPAQUE_BIT_KHR;
      leaf_set = lr->set1;
      leaf_layout = lr->set1_layout;
      leaf_matched = true;
    }
    instance.accelerationStructureReference = blas.address;
    blas.last_used = sc.fill_serial;
    if ((blas.slot_refs & (1u << slot_index)) == 0u) {
      blas.slot_refs = static_cast<std::uint8_t>(blas.slot_refs | (1u << slot_index));
      slot.ids.push_back(id);
    }
    // Ghost scenery: a static mesh with an object matrix may be kept after it leaves the view.
    const std::uint32_t flags =
        (!blas.dynamic && matrix_address != 0u && id < kGhostIds) ? (0x80000000u | (id & 0xFFFFFFu)) : 0u;
    pending.push_back({instance, matrix_address, flags, blas.dynamic && matrix_address != 0u ? id : 0u,
                       blas.dynamic ? id : 0u, static_cast<std::uint32_t>(&r - g_pool.data()),
                       id, leaf});  // written sorted after the loop
    ++count;
    // This frame's positions for a moving mesh built earlier: a candidate for a rebuild or a refit
    // (same vertex count; chosen after the loop). Never from a changed entry.
    if (blas.dynamic && blas.built && !r.entry_changed && refit_seen.insert(id).second) {
      const auto positions = GameBufferWithAddress(device, r.position_buffer);
      if (positions.has_value() && positions->addressable && r.vertex_offset_bytes < positions->size) {
        const std::uint64_t vertices_left = (positions->size - r.vertex_offset_bytes) / r.vertex_stride;
        if (vertices_left >= static_cast<std::uint64_t>(blas.job.geometry.geometry.triangles.maxVertex) + 1u) {
          const VkDeviceAddress base = positions->address;
          if (base != 0u) {
            MovingCandidate candidate;
            candidate.id = id;
            candidate.vertex_address = base + r.vertex_offset_bytes;
            candidate.identity = object_identity(r);
            candidates.push_back(candidate);
          }
        } else {
          ++sc.stats.refit_vertex_skip;
        }
      }
    }
  }
  g_alpha_instances.fetch_add(alpha_from_prepass, std::memory_order_relaxed);
  g_see_through_instances.fetch_add(see_through_placed, std::memory_order_relaxed);
  (void)leaf_next_layout;
  if (leaf_matched && leaf_set != 0u && leaf_layout != 0u) {
    const std::lock_guard lock(g_leaf_set_mutex);
    if (g_leaf_set != leaf_set) g_leaf_set_changes.fetch_add(1u, std::memory_order_relaxed);
    g_leaf_set = leaf_set;
    g_leaf_layout = leaf_layout;
  }
  g_leaf_other_set.fetch_add(leaf_other_set, std::memory_order_relaxed);
  if (LeavesWanted() && (g_leaf_fills.fetch_add(1u, std::memory_order_relaxed) + 1u) % 1200u == 0u) {
    const double fills = 1200.0;
    Log(std::format(
        "leaves: alpha-tested world pipelines {}: cut-out test read {}, not a texture cut-out {}, UV changed in the "
        "vertex shader {}, no readable UV input {}; bindless layouts seen {}; per fill (last 1200): see-through leaf "
        "instances {:.1f}, left opaque (UV buffer without address) {:.1f}, (another set) {:.1f}; the game's set changed {} "
        "times; leaf draws recorded: with data {}, set 1 not a bindless layout {}, no vertex buffer {}, no stride {}; per "
        "fill: leaf draws in the pool {:.1f} in {:.1f} sets ({:.1f} with the chosen set), reached placement {:.1f}, "
        "of them no UV {:.1f}, no index copy {:.1f}, outside the bounds (left solid) {:.1f}",
        g_leaf_pipes_alpha.load(std::memory_order_relaxed), g_leaf_pipes_ok.load(std::memory_order_relaxed),
        g_leaf_pipes_no_test.load(std::memory_order_relaxed), g_leaf_pipes_no_pass.load(std::memory_order_relaxed),
        g_leaf_pipes_no_element.load(std::memory_order_relaxed),
        g_leaf_set_layouts_seen.load(std::memory_order_relaxed),
        static_cast<double>(g_leaf_instances.exchange(0u, std::memory_order_relaxed)) / fills,
        static_cast<double>(g_leaf_unaddressable.exchange(0u, std::memory_order_relaxed)) / fills,
        static_cast<double>(g_leaf_other_set.exchange(0u, std::memory_order_relaxed)) / fills,
        g_leaf_set_changes.exchange(0u, std::memory_order_relaxed), g_leaf_rec_ok.exchange(0u, std::memory_order_relaxed),
        g_leaf_rec_no_set.exchange(0u, std::memory_order_relaxed), g_leaf_rec_no_vb.exchange(0u, std::memory_order_relaxed),
        g_leaf_rec_no_stride.exchange(0u, std::memory_order_relaxed),
        static_cast<double>(g_leaf_pool_draws.exchange(0u, std::memory_order_relaxed)) / fills,
        static_cast<double>(g_leaf_pool_sets.exchange(0u, std::memory_order_relaxed)) / fills,
        static_cast<double>(g_leaf_chosen_draws.exchange(0u, std::memory_order_relaxed)) / fills,
        static_cast<double>(g_leaf_tries.exchange(0u, std::memory_order_relaxed)) / fills,
        static_cast<double>(g_leaf_no_uv.exchange(0u, std::memory_order_relaxed)) / fills,
        static_cast<double>(g_leaf_no_index_copy.exchange(0u, std::memory_order_relaxed)) / fills,
        static_cast<double>(g_leaf_guarded.exchange(0u, std::memory_order_relaxed)) / fills));
  }
  g_alpha_fills.fetch_add(1u, std::memory_order_relaxed);
  if (probe_ao_seq != 0u) {
    auto& w = g_ao_probe.window;
    ++w.fills;
    for (const auto& late : probe_late_objects) {
      if (late.moving) ++w.late_moving;
      if (late.object != 0u && probe_early_objects.count(late.object) != 0u) ++w.late_same_object;
      if (late.matrix != 0u && probe_early_matrices.count(late.matrix) != 0u) ++w.late_same_matrix;
      if (w.late_shaders.size() < 512u || w.late_shaders.count(late.vs_hash) != 0u) ++w.late_shaders[late.vs_hash];
      // Probe 3: is it the same triangles as an early mesh of the same matrix (another position stream),
      // or another part of the object?
      const auto found = late.matrix != 0u ? probe_early_meshes.find(late.matrix) : probe_early_meshes.end();
      if (found == probe_early_meshes.end()) {
        ++w.late_no_early_mesh;
        continue;
      }
      const ProbeMesh* same_indices = nullptr;
      const ProbeMesh* same_count = nullptr;
      for (const auto& e : found->second) {
        if (e.index_buffer == late.mesh.index_buffer && e.index_offset == late.mesh.index_offset
            && e.index_count == late.mesh.index_count) {
          same_indices = &e;
          break;
        }
        if (same_count == nullptr && e.index_count == late.mesh.index_count) same_count = &e;
      }
      if (same_indices != nullptr) {
        ++w.late_same_indices;
        if (same_indices->position_buffer == late.mesh.position_buffer) ++w.late_same_indices_same_positions;
        const std::uint64_t pair = (static_cast<std::uint64_t>(same_indices->stride) << 32u) | late.mesh.stride;
        if (w.stride_pairs.size() < 64u || w.stride_pairs.count(pair) != 0u) ++w.stride_pairs[pair];
      } else if (same_count != nullptr) {
        ++w.late_same_count;
      } else {
        ++w.late_other_part;
      }
    }
  }
  sc.identity_last_object.swap(identity_now_object);
  sc.identity_last_matrix.swap(identity_now_matrix);
  sc.identity_last_positions.swap(sc.identity_now_positions);
  // Moving meshes: rebuild (BUILD in place) the most needy, refit the rest oldest first.
  std::vector<std::uint32_t> rebuild;
  if (build_context == nullptr) {
    sc.stats.dynamic_stale += candidates.size();  // the build ring is busy: no refit or rebuild this fill
    candidates.clear();
  }
  {
    for (auto& c : candidates) {
      const auto& blas = sc.blas[c.id];
      c.identity_changed = c.identity != blas.identity;
      if (c.identity_changed) ++sc.stats.identity_changed;
      // Priority: first use after creation (one-shot flag), another object's positions, then age;
      // rank 3 is not rebuilt (refit only).
      if (blas.needs_rebuild) {
        c.rebuild_rank = 0u;
      } else if (c.identity_changed) {
        c.rebuild_rank = 1u;
      } else if (sc.fill_serial - blas.built_fill > kRebuildAfterFills) {
        c.rebuild_rank = 2u;
      } else {
        c.rebuild_rank = 3u;
      }
    }
    // Refits by distance (Dec 1 review R1; NVIDIA RTX best practices: update BLASes only for objects that
    // matter): reflection rays stop at ~10 m, so a moving mesh further than RtPocRefitNearM (default 25 m,
    // 0 = off) from the camera at its last measured placement is refit or rebuilt only every 8th fill, past
    // the ghost reach (60 m) every 32nd; it keeps the pose it had meanwhile. First builds always run.
    // (The park: ~1,000 refits per fill drove the 10-18 ms submit hook.)
    static const float refit_near_m = [] {
      float value = 25.f;
      (void)ReadConfig("RtPocRefitNearM", value);
      return std::clamp(value, 0.f, 10000.f);
    }();
    if (refit_near_m > 0.f) {
      const float reach = ReflectionGhostReach();
      std::erase_if(candidates, [&sc, reach](const MovingCandidate& c) {
        if (c.id >= sc.mover_distance.size() || c.id >= sc.blas.size()) return false;
        const auto& blas = sc.blas[c.id];
        if (blas.needs_rebuild) return false;
        const auto [distance, fill] = sc.mover_distance[c.id];
        if (!(distance > refit_near_m) || sc.fill_serial > fill + 30u) return false;  // near, unknown or old
        const std::uint64_t every = reach > 0.f && distance > reach ? 32u : 8u;
        if (sc.fill_serial >= std::max(blas.last_refit_fill, blas.built_fill) + every) return false;
        ++sc.stats.refits_far_later;
        return true;
      });
    }
    std::stable_sort(candidates.begin(), candidates.end(), [this_sc = &sc](const MovingCandidate& a, const MovingCandidate& b) {
      if (a.rebuild_rank != b.rebuild_rank) return a.rebuild_rank < b.rebuild_rank;
      return this_sc->blas[a.id].built_fill < this_sc->blas[b.id].built_fill;
    });
    std::vector<MovingCandidate> refit_candidates;
    for (const auto& c : candidates) {
      if (c.rebuild_rank < 3u && rebuild.size() < kMaxRebuildsPerFill) {
        auto& blas = sc.blas[c.id];
        blas.job.geometry.geometry.triangles.vertexData.deviceAddress = c.vertex_address;
        blas.identity = c.identity;
        blas.built_fill = sc.fill_serial;
        blas.last_refit_fill = sc.fill_serial;
        blas.needs_rebuild = false;
        rebuild.push_back(c.id);
      } else {
        refit_candidates.push_back(c);
      }
    }
    // Refits: another object's positions first, then the longest without one.
    std::stable_sort(refit_candidates.begin(), refit_candidates.end(),
                     [this_sc = &sc](const MovingCandidate& a, const MovingCandidate& b) {
                       if (a.identity_changed != b.identity_changed) return a.identity_changed;
                       return this_sc->blas[a.id].last_refit_fill < this_sc->blas[b.id].last_refit_fill;
                     });
    for (const auto& c : refit_candidates) {
      if (refit.size() >= kMaxRefitsPerFill) {
        ++sc.stats.refits_capped;
        ++sc.stats.dynamic_stale;  // placed with the positions it last had
        continue;
      }
      auto& blas = sc.blas[c.id];
      blas.job.geometry.geometry.triangles.vertexData.deviceAddress = c.vertex_address;
      blas.identity = c.identity;
      blas.last_refit_fill = sc.fill_serial;
      refit.push_back(c.id);
    }
  }
  // New meshes built, moving ones refit, in DGI's command buffer submitted before the game's (this
  // frame's skinning was submitted earlier in the frame; if not, the pose is a frame old).
  bool builds_submitted = false;  // Dec 4 2026 night: what this fill did to the moving meshes (below)
  if ((!to_build.empty() || !refit.empty() || !rebuild.empty() || !compact_copies.empty()) && build_context != nullptr) {
    VkCommandBuffer cb = build_context->command_buffer;
    g_vk.reset_fences(device, 1u, &build_context->fence);
    VkCommandBufferBeginInfo begin = {};
    begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    bool submitted = false;
    bool clear_radius = false;  // this command buffer clears the ghost budget's radius array (once)
    // Compaction: the static meshes built now get their compacted size measured (read at this context's
    // next use).
    std::vector<std::pair<std::uint32_t, VkDeviceAddress>> compact_measured;
    std::vector<VkAccelerationStructureKHR> compact_handles;
    if (build_context->compact_queries != VK_NULL_HANDLE) {
      for (const std::uint32_t id : to_build) {
        const auto& blas = sc.blas[id];
        if (id == 0u || blas.dynamic || (blas.job.flags & VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR) == 0u) {
          continue;
        }
        if (compact_measured.size() >= kMaxCompactQueries) break;
        compact_measured.emplace_back(id, blas.address);
        compact_handles.push_back(blas.handle);
      }
    }
    if (g_vk.begin_command_buffer(cb, &begin) == VK_SUCCESS) {
      if (build_context->queries != VK_NULL_HANDLE) {
        g_vk.cmd_reset_query_pool(cb, build_context->queries, 0u, 2u);
        g_vk.cmd_timestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, build_context->queries, 0u);
      }
      if (!compact_measured.empty()) {
        g_vk.cmd_reset_query_pool(cb, build_context->compact_queries, 0u,
                                  static_cast<std::uint32_t>(compact_measured.size()));
      }
      // Ghost budget: the mesh radius array starts at 0 ("not measured": kept) once, before any size
      // pass writes it (the SSR pass's table clears leave it alone).
      clear_radius = !sc.ghost_radius_cleared && sc.ghost_state.buffer != VK_NULL_HANDLE;
      if (clear_radius) {
        g_vk.cmd_fill_buffer(cb, sc.ghost_state.buffer, kGhostRadiusOffset, kGhostRadiusBytes, 0u);
        g_vk.cmd_fill_buffer(cb, sc.ghost_state.buffer, kGhostBoxOffset, kGhostBoxBytes, 0u);  // boxes: none yet
        g_vk.cmd_fill_buffer(cb, sc.ghost_state.buffer, kGhostUsedOffset, kGhostUsedBytes, 0u);  // never a ghost yet
        Barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
      }
      Barrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_WRITE_BIT,
              VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
              VK_ACCESS_MEMORY_READ_BIT);
      if (!compact_copies.empty()) {
        // Compacted copies (the meshes already point at the new structures; the old ones stay until no
        // frame can use them).
        for (const auto& copy : compact_copies) {
          VkCopyAccelerationStructureInfoKHR info = {};
          info.sType = VK_STRUCTURE_TYPE_COPY_ACCELERATION_STRUCTURE_INFO_KHR;
          info.src = copy.source;
          info.dst = sc.blas[copy.id].handle;
          info.mode = VK_COPY_ACCELERATION_STRUCTURE_MODE_COMPACT_KHR;
          g_vk.cmd_copy_as(cb, &info);
        }
        Barrier(cb, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
                VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR);
      }
      if (!to_build.empty()) {
        // New meshes' indices, clamped into DGI's copies, then the builds read those.
        g_vk.cmd_bind_pipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, sc.copy_pipeline);
        for (const std::uint32_t id : to_build) {
          const auto& job = sc.blas[id].job;
          if (job.index_source == 0u) continue;  // the placeholder: already DGI's indices
          struct {
            std::uint64_t source;
            std::uint64_t target;
            std::uint32_t count;
            std::uint32_t index_size;
            std::uint32_t max_vertex;
            std::uint32_t pad;
          } copy = {job.index_source, job.geometry.geometry.triangles.indexData.deviceAddress,
                    job.range.primitiveCount * 3u, job.index_source_size, job.geometry.geometry.triangles.maxVertex, 0u};
          static_assert(sizeof(copy) == 32u);
          g_vk.cmd_push_constants(cb, sc.copy_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(copy), &copy);
          g_vk.cmd_dispatch(cb, (copy.count + 63u) / 64u, 1u, 1u);
        }
        Barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR);
        // Ghost budget: each new static mesh's radius (detroit_rt_scene_bounds), from the same index copy.
        if (sc.bounds_pipeline != VK_NULL_HANDLE && sc.ghost_state.address != 0u
            && (sc.ghost_radius_cleared || clear_radius)) {
          g_vk.cmd_bind_pipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, sc.bounds_pipeline);
          for (const std::uint32_t id : to_build) {
            const auto& blas = sc.blas[id];
            if (id == 0u || id >= kGhostIds || blas.dynamic || blas.job.index_source == 0u) continue;
            struct {
              std::uint64_t vertices;
              std::uint64_t indices;
              std::uint64_t target;
              std::uint32_t count;
              std::uint32_t stride;
              std::uint64_t box;  // the mesh's object-space box (same-spot copies, Dec 1)
              std::uint64_t pad;
            } bounds = {blas.job.geometry.geometry.triangles.vertexData.deviceAddress,
                        blas.job.geometry.geometry.triangles.indexData.deviceAddress,
                        sc.ghost_state.address + kGhostRadiusOffset + static_cast<std::uint64_t>(id) * 4u,
                        blas.job.range.primitiveCount * 3u,
                        static_cast<std::uint32_t>(blas.job.geometry.geometry.triangles.vertexStride),
                        sc.ghost_state.address + kGhostBoxOffset + static_cast<std::uint64_t>(id) * 16u,
                        0u};
            static_assert(sizeof(bounds) == 48u);
            g_vk.cmd_push_constants(cb, sc.copy_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(bounds), &bounds);
            g_vk.cmd_dispatch(cb, 1u, 1u, 1u);
          }
        }
        RecordBlasBatch(cb, to_build, false, build_context->scratch, kBuildScratchBytes);
        // (RecordBlasBatch ends with a build-to-read barrier: the sizes can be written now.)
        if (!compact_handles.empty()) {
          g_vk.cmd_write_as_properties(cb, static_cast<std::uint32_t>(compact_handles.size()), compact_handles.data(),
                                       VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
                                       build_context->compact_queries, 0u);
        }
      }
      // Rebuilds: BUILD into the same structure (same sizes: primitive count, maxVertex, flags and
      // formats unchanged; DGI's clamped indices unchanged), so its address and later refits stay valid.
      if (!rebuild.empty()) RecordBlasBatch(cb, rebuild, false, build_context->scratch, kBuildScratchBytes);
      if (!refit.empty()) RecordBlasBatch(cb, refit, true, build_context->scratch, kBuildScratchBytes);
      if (build_context->queries != VK_NULL_HANDLE) {
        g_vk.cmd_timestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, build_context->queries, 1u);
      }
      if (g_vk.end_command_buffer(cb) == VK_SUCCESS) {
        VkSubmitInfo submit = {};
        submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submit.commandBufferCount = 1u;
        submit.pCommandBuffers = &cb;
        // This frame's RTAO pass first (Dec 5 2026, AoDoneSignal): the refits and rebuilds below write structures
        // it may still trace.
        const VkPipelineStageFlags ao_wait_stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        bool ao_wait = false;
        {
          const std::lock_guard ao_lock(g_ao_done_mutex);
          ao_wait = g_ao_done_semaphore != VK_NULL_HANDLE
                    && g_ao_done_pending.exchange(false, std::memory_order_acq_rel);
          const bool build_signal = ao_wait && g_build_done_semaphore != VK_NULL_HANDLE
                                    && !g_build_done_pending.load(std::memory_order_acquire);
          if (ao_wait) {
            submit.waitSemaphoreCount = 1u;
            submit.pWaitSemaphores = &g_ao_done_semaphore;
            submit.pWaitDstStageMask = &ao_wait_stage;
          }
          if (build_signal) {
            submit.signalSemaphoreCount = 1u;
            submit.pSignalSemaphores = &g_build_done_semaphore;
          }
          submitted = g_vk.queue_submit(queue, 1u, &submit, build_context->fence) == VK_SUCCESS;
          if (!submitted && ao_wait) g_ao_done_pending.store(true, std::memory_order_release);
          if (submitted && build_signal) g_build_done_pending.store(true, std::memory_order_release);
        }
      }
    }
    if (submitted) {
      builds_submitted = true;
      if (clear_radius) sc.ghost_radius_cleared = true;
      build_context->timed = build_context->queries != VK_NULL_HANDLE;
      ++build_context->serial;
      build_context->compact_ids = std::move(compact_measured);
      for (const auto& copy : compact_copies) {
        // The old structure goes once no frame can place it and this copy has read it; the mesh waits
        // for this submit before it may be dropped (eviction checks its build context).
        sc.retired_structures.push_back({copy.source, copy.source_storage, sc.fill_serial, sc.build_next,
                                         build_context->serial, copy.id, sc.blas[copy.id].address,
                                         copy.id < sc.blas_gen.size() ? sc.blas_gen[copy.id] : 0u, false});
        sc.blas[copy.id].build_context = sc.build_next;
        sc.blas[copy.id].build_serial = build_context->serial;
        ++sc.stats.compacted;
      }
      for (const std::uint32_t id : to_build) {
        sc.blas[id].build_context = sc.build_next;
        sc.blas[id].build_serial = build_context->serial;
      }
      for (const std::uint32_t id : refit) {
        sc.blas[id].build_context = sc.build_next;
        sc.blas[id].build_serial = build_context->serial;
      }
      for (const std::uint32_t id : rebuild) {
        sc.blas[id].build_context = sc.build_next;
        sc.blas[id].build_serial = build_context->serial;
      }
      sc.stats.rebuilds += rebuild.size();
      sc.build_next = (sc.build_next + 1u) % kBuildRing;
      for (const std::uint32_t id : to_build) {
        sc.blas[id].built = true;
        SetAlive(id, !sc.blas[id].dynamic);  // ghost scenery: static meshes only
        ++sc.stats.builds;
        sc.stats.build_triangles += sc.blas[id].job.range.primitiveCount;
      }
      sc.stats.refits += refit.size();
    } else {
      // Not built: drop the instances that used them (inactive below) and forget the meshes.
      Log("reflections: the build of new meshes could not be submitted");
      // Moving meshes keep their last positions; a dropped rebuild is asked for again.
      sc.stats.dynamic_stale += refit.size() + rebuild.size();
      for (const std::uint32_t id : rebuild) sc.blas[id].needs_rebuild = true;
      // The compacted copies did not happen: those meshes go back to their old structures, and this
      // fill's instances with them.
      if (!compact_copies.empty()) {
        std::unordered_map<VkDeviceAddress, VkDeviceAddress> back;
        for (const auto& copy : compact_copies) back.emplace(sc.blas[copy.id].address, copy.source_address);
        UndoCompaction(device, compact_copies);
        for (std::uint32_t i = 0u; i < count; ++i) {
          const auto found = back.find(pending[i].instance.accelerationStructureReference);
          if (found != back.end()) pending[i].instance.accelerationStructureReference = found->second;
        }
      }
      build_context->compact_ids.clear();
      // Inactive (reference 0): a top-level build must never reference a structure that was not built
      // (until Dec 1 only the mask was cleared, so the reference to the unbuilt structure stayed).
      std::unordered_set<VkDeviceAddress> unbuilt;
      for (const std::uint32_t id : to_build) unbuilt.insert(sc.blas[id].address);
      for (std::uint32_t i = 0u; i < count; ++i) {
        if (unbuilt.count(pending[i].instance.accelerationStructureReference) != 0u) {
          pending[i].instance.mask = 0u;
          pending[i].instance.accelerationStructureReference = 0u;
          pending[i].flags = 0u;  // not a ghost candidate either
        }
      }
      for (const std::uint32_t id : to_build) {
        for (auto it = sc.meshes.begin(); it != sc.meshes.end();) {
          it = it->second == id ? sc.meshes.erase(it) : std::next(it);
        }
      }
    }
  }
  if (sc.fallback_reference == 0u && !sc.blas.empty() && sc.blas[0].built) sc.fallback_reference = sc.blas[0].address;
  // Dec 4 2026 night (every fourth frame while walking, the share of a tile's first rays ending on a moving mesh jumped
  // from ~2 % to ~30 % for one frame): what this fill did to each moving mesh's structure, for the pop lines (job flag
  // bits 24-26, read by the trace) and the test switch "movers=" (dgi-refl-test.txt; such instances left out): 1 first
  // built (from this frame's vertex address, maybe before the game's skinning wrote it), 2 refit or rebuilt with
  // another object's positions, 3 refit or rebuilt, none: left with earlier positions (4).
  auto& moving_kind = sc.fill_moving_kind;
  moving_kind.clear();
  if (builds_submitted) {
    for (const std::uint32_t id : rebuild) moving_kind[id] = 3u;
    for (const std::uint32_t id : refit) moving_kind[id] = 3u;
    for (const auto& c : candidates) {
      if (!c.identity_changed) continue;
      const auto found = moving_kind.find(c.id);
      if (found != moving_kind.end()) found->second = 2u;
    }
    for (const std::uint32_t id : to_build) {
      if (id < sc.blas.size() && sc.blas[id].dynamic) moving_kind[id] = 1u;
    }
  }
  // This fill's instances and jobs, sorted by the job flags: static ghost candidates by mesh id, so the
  // ghost append pass finds a mesh's placed instances by binary search (detroit_rt_scene_ghost_append).
  // Instance index = job index; the order does not matter to the top-level structure.
  std::stable_sort(pending.begin(), pending.end(),
                   [](const PendingInstance& a, const PendingInstance& b) { return a.flags < b.flags; });
  // Refits by distance: which moving mesh each instance is (read at this slot's next fill); the distances
  // start unknown (NaN), the instance pass writes the moving ones.
  if (slot.distances.mapped != nullptr) {
    std::memset(slot.distances.mapped, 0xFF, static_cast<std::size_t>(slot.distances.size));
    slot.movers.resize(count);
    for (std::uint32_t i = 0u; i < count; ++i) slot.movers[i] = pending[i].mover;
    slot.movers_fill = sc.fill_serial;
  }
  const std::uint32_t movers_out = ReflectionMoversTest();  // test builds' "movers=" (0: none left out)
  // See-through leaves: the table after the job entries (instance index = job index; ghosts stay opaque).
  std::uint8_t* const leaf_table =
      LeavesWanted() && slot.jobs.size >= 16u + static_cast<VkDeviceSize>(kInstanceCapacity) * 64u
          ? job_data + 16u + static_cast<std::size_t>(kInstanceCapacity) * 16u
          : nullptr;
  std::array<std::uint32_t, 5> moving_counts = {};  // [0] all moving instances, [1..4] by kind
  std::uint32_t moving_left_out = 0u;
  for (std::uint32_t i = 0u; i < count; ++i) {
    pending[i].instance.instanceCustomIndex = i & 0xFFFFFFu;
    // Moving meshes carry what this fill did to their structure (bits 24-26; their flags are 0 otherwise, so the
    // jobs stay sorted for the ghost append's search: every value below bit 31 sorts before its candidates).
    std::uint32_t job_flags = pending[i].flags;
    if (pending[i].dyn_id != 0u && (job_flags & 0x80000000u) == 0u) {
      const auto found = moving_kind.find(pending[i].dyn_id);
      const std::uint32_t kind = found != moving_kind.end() ? found->second : 4u;
      job_flags |= kind << 24u;
      ++moving_counts[0];
      ++moving_counts[kind];
      // Switch bits: 1 first built, 2 another object's positions, 4 left with earlier positions (kind 4); kind 3
      // (refit or rebuilt with its own positions) is never left out. (Until the next build, bit 4 meant kind 3.)
      const std::uint32_t kind_bit = kind == 1u ? 1u : (kind == 2u ? 2u : (kind == 4u ? 4u : 0u));
      if ((movers_out & kind_bit) != 0u && pending[i].instance.mask != 0u) {
        pending[i].instance.mask = 0u;  // no ray hits it this frame
        ++moving_left_out;
      }
    }
    instance_data[i] = pending[i].instance;
    if (leaf_table != nullptr) std::memcpy(leaf_table + i * 48u, pending[i].leaf.data(), 48u);
    std::memcpy(job_data + 16u + i * 16u, &pending[i].matrix, 8u);
    std::memcpy(job_data + 16u + i * 16u + 8u, &i, 4u);
    std::memcpy(job_data + 16u + i * 16u + 12u, &job_flags, 4u);
  }
  if (AoRayProbeOn()) {
    // The AO ray probe (test builds): what each placed instance of this fill is (instance index = job index).
    std::vector<AoRayProbeInstance> infos(count);
    for (std::uint32_t i = 0u; i < count; ++i) {
      const auto& p = pending[i];
      auto& info = infos[i];
      info.mesh = p.mesh;
      if (p.record >= g_pool.size()) continue;
      const auto& r = g_pool[p.record];
      info.vs_hash = r.vs_hash;
      info.triangles = r.index_count / 3u;
      info.object = r.object_index;
      info.state = r.state;
      const bool moving = p.mesh < sc.blas.size() && sc.blas[p.mesh].dynamic;
      info.kind = static_cast<std::uint8_t>((moving ? 1u : 0u) | (r.matrix_buffer == 0u ? 2u : 0u)
                                            | (r.character_shader ? 4u : 0u) | (r.skin_output ? 8u : 0u) | 16u);
    }
    NoteAoRayProbeFill(static_cast<std::uint32_t>(sc.fill_serial & 0xFFFFFFFFull), std::move(infos));
  }
  // The rest are inactive: structure reference 0 (Vulkan leaves such instances out of the build).
  // Until Dec 1 they pointed at the placeholder with the identity transform, i.e. thousands of
  // overlapping instances at the camera (view-space origin) that rays from the camera stepped through.
  // Slots never filled yet get inactive instances everywhere first (their top-level build may be
  // recorded before their first fill).
  if (sc.fallback_reference != 0u) {
    for (std::uint32_t s = 0u; s < kSceneSlots; ++s) {
      auto& other = sc.slots[s];
      if (other.initialised || s == slot_index) continue;
      auto* other_data = static_cast<VkAccelerationStructureInstanceKHR*>(other.instances.mapped);
      for (std::uint32_t i = 0u; i < kInstanceCapacity; ++i) other_data[i] = InactiveInstance();
      const std::uint32_t zero = 0u;
      std::memcpy(other.jobs.mapped, &zero, 4u);
      other.initialised = true;
    }
  }
  // (With the ghost passes the GPU makes every slot from `count` on inactive before the top-level
  // build; reading back ghosts here would only cost time. Without them, the slots this fill no longer
  // uses: up to last fill's count, tracked on the CPU instead of read back from mapped GPU memory.)
  if (!slot.ghost_passes) {
    const std::uint32_t used_before = std::min(std::max(slot.last_count, count), kInstanceCapacity);
    for (std::uint32_t i = count; i < used_before; ++i) instance_data[i] = InactiveInstance();
  }
  slot.last_count = slot.ghost_passes ? kInstanceCapacity : count;
  slot.initialised = sc.fallback_reference != 0u;
  sc.placed_prev = count;
  {
    // The frame (detroit_rt_scene_ghosts.glsli RtSceneFrame): camera, fill number, ghost settings.
    // The slot's last frame has finished (fence above), so nothing reads it now.
    std::array<std::uint32_t, 8> words = {};
    words[0] = static_cast<std::uint32_t>(sc.fill_serial & 0xFFFFFFFFull);
    // Bit 0: ghosts this frame (bit 1 would freeze them, bit 2 would append copies of on-screen
    // objects as before Dec 1; both unused). F10 test step 4 (index 3) switches the ghosts off, as "no
    // camera" does; the passes still run.
    words[1] = (ReflectionGhostsEnabled() && g_ghosts_live.load(std::memory_order_relaxed)
                && g_test_step.load(std::memory_order_relaxed) != 3 && slot.camera_valid && sc.fallback_reference != 0u)
                   ? 1u
                   : 0u;
    words[2] = kGhostLifetimeFills;
    words[3] = ReflectionGhostMinStable();
    words[4] = static_cast<std::uint32_t>(sc.fallback_reference & 0xFFFFFFFFull);
    words[5] = static_cast<std::uint32_t>(sc.fallback_reference >> 32u);
    // The frame's camera disagreed with the game's (Dec 1 test 6: the frames before a re-sync had
    // 1.5 M ray starts inside copies of on-screen objects): bit 3 = store no ghost this frame (the
    // world matrices would be off), words 6/7 = how far the camera may be off (metres, radians), by
    // which the append pass widens its duplicate check.
    // Same-spot copies (Dec 1): bit 5 = the spot tables are kept (the budget pass clears them), so the
    // passes note and count copies; bit 4 = copies are left out (RtPocGhostCopies or the F7 shot).
    if ((words[1] & 1u) != 0u && sc.ghost_budget_pipeline != VK_NULL_HANDLE) {
      words[1] |= 32u;
      if (ReflectionGhostCopiesOut()) words[1] |= 16u;
    }
    // Bit 6 (Dec 4 2026 night): the append pass's wide check (rt_poc.hpp ReflectionGhostWide).
    if ((words[1] & 1u) != 0u && ReflectionGhostWide()) words[1] |= 64u;
    // Bit 7 (Dec 8 2026): remembered copies cast no RT sun shadow (RtPocShadowGhosts=0; default 1).
    {
      static const bool shadow_ghosts = ReadPresetValue("RtPocShadowGhosts", 1.f) >= 0.5f;
      if (!shadow_ghosts) words[1] |= 128u;
      // Bit 8 (Dec 8 2026): remembered copies the view reaches are kept for every ray (RtPocGhostsInView=1; default 0).
      static const bool in_view_ghosts = ReadPresetValue("RtPocGhostsInView", 0.f) >= 0.5f;
      if (in_view_ghosts) words[1] |= 256u;
    }
    if ((words[1] & 1u) != 0u && (slot.camera_off_move > 0.f || slot.camera_off_turn > 0.f)) {
      words[1] |= 8u;
      std::memcpy(&words[6], &slot.camera_off_move, 4u);
      std::memcpy(&words[7], &slot.camera_off_turn, 4u);
      ++sc.stats.uncertain_fills;
    }
    // Ghost budget (RtPocGhostBudget; 0 = none): ghosts kept by importance (detroit_rt_scene_ghost_budget).
    // Word 1: how far remembered objects may be (metres, float bits; RtPocGhostReachM).
    const float reach = ReflectionGhostReach();
    std::uint32_t reach_bits = 0u;
    std::memcpy(&reach_bits, &reach, 4u);
    // The ghost budget: the set one (RtPocGhostBudget / cost-driven; 0 = none), but never more than the
    // instance slots this fill leaves free (Dec 1 review R3): past the capacity the append used to drop
    // ghosts in thread order; the budget pass leaves out the least important ones instead (from last
    // frame's counts, so a few may still not fit; counted as "over the instance capacity").
    std::uint32_t ghost_budget = ReflectionGhostBudget();
    const std::uint32_t room =
        kInstanceCapacity > count + kGhostCapacityMargin ? kInstanceCapacity - count - kGhostCapacityMargin : 1u;
    if (ghost_budget == 0u || ghost_budget > room) ghost_budget = room;
    g_ghost_budget_effective.store(ghost_budget, std::memory_order_relaxed);
    // Words 2-3 (Dec 8 2026): the camera's tan of half the field of view, for the append pass's in-view test.
    const float tan_x = ssgi_state::g_tan_half_fov_x.load(std::memory_order_relaxed);
    const float tan_y = ssgi_state::g_tan_half_fov_y.load(std::memory_order_relaxed);
    std::uint32_t tan_x_bits = 0u, tan_y_bits = 0u;
    if (tan_x > 0.f && tan_y > 0.f && tan_x < 100.f && tan_y < 100.f) {
      std::memcpy(&tan_x_bits, &tan_x, 4u);
      std::memcpy(&tan_y_bits, &tan_y, 4u);
    }
    {
      static std::atomic<std::uint32_t> view_logs{0u};
      if ((sc.fill_serial % 3000u) == 0u && view_logs.fetch_add(1u, std::memory_order_relaxed) < 20u) {
        Log(std::format("RT shadows: remembered copies cast sun shadows only wholly outside the view (tan half fov "
                        "{:.3f} x {:.3f}{}); RtPocShadowGhosts {}",
                        tan_x, tan_y, tan_x_bits == 0u ? ", not known: all cast" : "",
                        (words[1] & 128u) != 0u ? "0 (none cast)" : "1"));
      }
    }
    const std::array<std::uint32_t, 4> budget_words = {ghost_budget, reach_bits, tan_x_bits, tan_y_bits};
    auto* frame = static_cast<std::uint8_t*>(slot.frame.mapped);
    if (frame != nullptr) {
      std::memcpy(frame, slot.camera_inv_view.data(), 64u);
      std::memcpy(frame + 64u, slot.camera_view.data(), 64u);
      std::memcpy(frame + 128u, words.data(), sizeof(words));
      std::memcpy(frame + 160u, budget_words.data(), sizeof(budget_words));
    }
  }
  std::memcpy(job_data, &count, 4u);
  {
    const std::uint32_t ray_mask = g_ray_mask.load(std::memory_order_relaxed);
    std::memcpy(job_data + 8u, &ray_mask, 4u);
    // Header word 3: bit 1 "aim everything" (RtPocAimDebug, the aim trace only); bit 2 RT specular occlusion
    // (Dec 2), bit 3 its debug view, bits 8-15 its radius in decimetres.
    const int spec_occ = SpecularOcclusionMode();
    const auto radius_dm =
        static_cast<std::uint32_t>(std::clamp(SpecularOcclusionRadius() * 10.f + 0.5f, 1.f, 255.f));
    const std::uint32_t flags = (AimDebugAtStartup() ? 2u : 0u) | (spec_occ >= 1 ? 4u : 0u)
                                | (spec_occ == 2 ? 8u : 0u) | (radius_dm << 8u) | (GiProbeEnabled() ? 16u : 0u)
                                | (GameNormalsEnabled() ? 0u : 32u)   // bit 5: RT GI without unflagged game normals
                                | (GiDenoiseEnabled() ? 0u : 64u);    // bit 6: RT GI white-noise rays (before Dec 2 pm)
    std::memcpy(job_data + 12u, &flags, 4u);
  }
  if (sc.boost_fills != 0u) --sc.boost_fills;
  sc.no_room_fills = no_room ? sc.no_room_fills + 1u : 0u;
  if (count > 0u && sc.fallback_reference != 0u) ++sc.fills;
  ++sc.stats.fills;
  sc.stats.fill_instances += count;
  sc.stats.fill_records += used_records;
  sc.stats.last_instances = count;
  {
    // What this fill did, for the pop lines (the trace of this pass is read a few fills later).
    FillInfo& info = sc.fill_info[slot.record % sc.fill_info.size()];
    info.record = slot.record;
    info.placed = count;
    info.built = static_cast<std::uint32_t>(sc.stats.builds - builds_before);
    info.dropped = static_cast<std::uint32_t>(sc.stats.evictions - evictions_before);
    info.rebuilt = static_cast<std::uint32_t>(sc.stats.rebuilds - rebuilds_before);
    info.camera = slot.camera_kind;
    info.slot = slot_index;
    info.refit = builds_submitted ? static_cast<std::uint32_t>(refit.size()) : 0u;
    info.moving = moving_counts[0];
    info.moving_new = moving_counts[1];
    info.moving_other = moving_counts[2];
    info.moving_stale = moving_counts[4];
    info.moving_out = moving_left_out;
  }
  if (SwitchReportOpen()) {
    // Test builds: how fast the new view's meshes came in (camera switch report).
    NoteSwitchEvent(std::format("scene fill: {} objects placed, {} new meshes built, {} rebuilt, {} moving left with "
                                "earlier positions{}{}",
                                count, sc.stats.builds - builds_before, sc.stats.rebuilds - rebuilds_before,
                                moving_counts[4], sc.boost_fills != 0u ? " (build boost on)" : "",
                                no_room ? " (NO ROOM for some)" : ""));
  }
  return true;
}

// Records a frame's scene update for slot `slot_index` (under g_scene_mutex): the colour memory and ghost
// counters to the readback copy and the clears asked for, the instance transforms, the remembered objects
// (ghost passes) and the top-level build, then a build -> trace barrier. At the SSR pass it goes into the
// game's command buffer with the RT pass's layout (set 2 only: the game's sets 0-1 and push constants stay
// valid).
void RecordSceneUpdate(VkCommandBuffer cb, std::uint32_t slot_index, VkPipelineLayout layout, VkPipeline instances,
                       VkPipeline ghost_clear, VkPipeline ghost_budget, VkPipeline ghost_append) {
  const gpu_crash::Scope crash_mark(cb, gpu_crash::Pass::kRtSceneUpdate);
  auto& sc = g_scene;
  auto& slot = sc.slots[slot_index];
  // This frame's skinning and earlier traces of the moving meshes are done.
  Barrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_WRITE_BIT,
          VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
          VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR
              | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
  // Colour memory: the counters so far go to the host-visible copy (read by the 5-s log line); the
  // cells are cleared when asked (start, camera space restart, after the F7 why map).
  if (sc.memory.buffer != VK_NULL_HANDLE && g_vk.cmd_copy_buffer != nullptr && g_vk.cmd_fill_buffer != nullptr) {
    Barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
    // First the copies to the host-visible buffer, then (after a barrier) the clears.
    const bool first_use = !sc.memory_stats_zeroed;
    const bool ghost_table = sc.ghost_state.buffer != VK_NULL_HANDLE;
    // The last SSR pass's frame counters and ghost counters go to THIS slot's part of the readback
    // buffer: the CPU reads it at this slot's next fill, after this submit has finished.
    const VkDeviceSize frame_region =
        kReadbackFrameOffset + static_cast<VkDeviceSize>(slot_index) * kFrameRegionWords * 4u;
    if (!first_use) {
      VkBufferCopy region = {};
      region.size = kMemoryStatsCount * 4u;
      g_vk.cmd_copy_buffer(cb, sc.memory_stats.buffer, sc.memory_stats_readback.buffer, 1u, &region);
      VkBufferCopy frame_copy = {};
      frame_copy.srcOffset = kMemoryStatsCount * 4u;
      frame_copy.dstOffset = frame_region;
      frame_copy.size = kFrameStatsWords * 4u;
      g_vk.cmd_copy_buffer(cb, sc.memory_stats.buffer, sc.memory_stats_readback.buffer, 1u, &frame_copy);
    }
    // Ghost scenery: last frame's eight counters to the readback copy (words 8-15, and the frame
    // region), then they restart; the whole table is cleared at the first use and when the RT world
    // space restarts.
    if (ghost_table && sc.ghost_state_cleared) {
      VkBufferCopy ghost_region = {};
      ghost_region.srcOffset = 0u;
      ghost_region.dstOffset = 8u * 4u;
      ghost_region.size = kGhostCounterBytes;
      g_vk.cmd_copy_buffer(cb, sc.ghost_state.buffer, sc.memory_stats_readback.buffer, 1u, &ghost_region);
      ghost_region.dstOffset = frame_region + kFrameStatsWords * 4u;
      g_vk.cmd_copy_buffer(cb, sc.ghost_state.buffer, sc.memory_stats_readback.buffer, 1u, &ghost_region);
      // Which meshes the remembered objects use (Dec 8 2026; read by EvictLeastUsed, a frame or two late).
      if (sc.ghost_radius_cleared) {
        VkBufferCopy used_region = {};
        used_region.srcOffset = kGhostUsedOffset;
        used_region.dstOffset = kReadbackGhostUsedOffset;
        used_region.size = kGhostUsedBytes;
        g_vk.cmd_copy_buffer(cb, sc.ghost_state.buffer, sc.memory_stats_readback.buffer, 1u, &used_region);
      }
    }
    Barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
    if (first_use) {
      g_vk.cmd_fill_buffer(cb, sc.memory_stats.buffer, 0u, VK_WHOLE_SIZE, 0u);
      sc.memory_stats_zeroed = true;
    } else {
      // This pass's frame counters start at 0, labelled with its number.
      g_vk.cmd_fill_buffer(cb, sc.memory_stats.buffer, (kMemoryStatsCount + 1u) * 4u, (kFrameStatsWords - 1u) * 4u, 0u);
      g_vk.cmd_fill_buffer(cb, sc.memory_stats.buffer, kMemoryStatsCount * 4u, 4u, slot.record);
    }
    if (g_memory_reset.exchange(false, std::memory_order_acq_rel)) {
      g_vk.cmd_fill_buffer(cb, sc.memory.buffer, 0u, VK_WHOLE_SIZE, 0u);
      ++sc.memory_clears;
    }
    if ((!sc.object_colour_cleared || g_object_colour_reset.exchange(false, std::memory_order_acq_rel))
        && sc.object_colour.buffer != VK_NULL_HANDLE) {
      // Each entry carries its mesh's generation, so reused mesh ids never take an old colour; only
      // the first use (garbage memory) needs a clear.
      g_vk.cmd_fill_buffer(cb, sc.object_colour.buffer, 0u, VK_WHOLE_SIZE, 0u);
      sc.object_colour_cleared = true;
    }
    if (sc.object_colour.buffer != VK_NULL_HANDLE && g_distance_map_reset.exchange(false, std::memory_order_acq_rel)) {
      // After a mission load: the sky and distance map (after the object and surface colours, which carry
      // their mesh's generation and need no clear).
      const VkDeviceSize map_offset =
          static_cast<VkDeviceSize>(kGhostIds) * 16u + (VkDeviceSize{1} << 20u) * 16u;
      g_vk.cmd_fill_buffer(cb, sc.object_colour.buffer, map_offset, VK_WHOLE_SIZE, 0u);
    }
    if (ghost_table) {
      const bool clear_all = !sc.ghost_state_cleared || g_ghost_reset.exchange(false, std::memory_order_acq_rel);
      // Everything but the meshes' radius array (written when meshes are built; the ghost budget).
      g_vk.cmd_fill_buffer(cb, sc.ghost_state.buffer, 0u, clear_all ? kGhostRadiusOffset : kGhostCounterBytes, 0u);
      if (clear_all) {
        g_vk.cmd_fill_buffer(cb, sc.ghost_state.buffer, kGhostRadiusOffset + kGhostRadiusBytes,
                             kGhostBudgetBytes + kGhostSpotBytes, 0u);
      }
      sc.ghost_state_cleared = true;
    }
    Barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_HOST_BIT,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_HOST_READ_BIT);
  }
  // Instance transforms (set 2 only: the game's sets 0-1 and push constants stay valid).
  g_vk.cmd_bind_pipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, instances);
  g_vk.cmd_bind_sets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 2u, 1u, &slot.set, 0u, nullptr);
  g_vk.cmd_dispatch(cb, (kInstanceCapacity + 63u) / 64u, 1u, 1u);
  if (ReflectionGhostsEnabled() && ghost_clear != VK_NULL_HANDLE
      && ghost_append != VK_NULL_HANDLE && sc.ghost_state.buffer != VK_NULL_HANDLE) {
    // Ghost scenery: every free slot inactive (it writes other slots than the instance pass), then
    // the ghosts into the free slots (they read the ghost table the instance pass wrote).
    g_vk.cmd_bind_pipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ghost_clear);
    g_vk.cmd_dispatch(cb, (kInstanceCapacity + 63u) / 64u, 1u, 1u);
    // Ghost budget: this frame's threshold from last frame's importance counts (workgroup 0); all 32
    // workgroups clear the same-spot tables (the next fill's placed spots, this fill's remembered ones).
    if (ghost_budget != VK_NULL_HANDLE) {
      g_vk.cmd_bind_pipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ghost_budget);
      g_vk.cmd_dispatch(cb, 32u, 1u, 1u);
    }
    Barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    g_vk.cmd_bind_pipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ghost_append);
    g_vk.cmd_dispatch(cb, (kGhostCells + 63u) / 64u, 1u, 1u);
    slot.ghost_passes = true;
  }
  Barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
          VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
          VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR);
  VkAccelerationStructureGeometryKHR geometry;
  VkAccelerationStructureBuildGeometryInfoKHR build = TlasBuildInfo(slot, &geometry);
  build.scratchData.deviceAddress = AlignUp(slot.tlas_scratch.address, kAsAlignment);
  VkAccelerationStructureBuildRangeInfoKHR range = {};
  range.primitiveCount = kInstanceCapacity;
  const VkAccelerationStructureBuildRangeInfoKHR* ranges = &range;
  g_vk.cmd_build_as(cb, 1u, &build, &ranges);
  Barrier(cb, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR);
  slot.tlas_built = true;
}



// Under g_scene_mutex, at present: the RTAO line every 5 s while anything happened.
// Test builds (Dec 4 2026, the author: "detailed logging to catch as much issues as we can"): every 5 s, the support pass,
// RT GI's history and images, and how many state changes there were (the "state:" lines say which).
void LogDiagOverview() {
  if constexpr (renodx::games::detroitbecomehuman::kTestLogs) {
    static std::uint64_t last_ms = 0u;
    const std::uint64_t now = NowMs();
    if (last_ms == 0u) last_ms = now;
    if (now - last_ms < 5000u) return;
    const double seconds = static_cast<double>(now - last_ms) / 1000.0;
    last_ms = now;
    std::array<std::uint32_t, 4> support = {};
    for (std::size_t i = 0u; i < support.size(); ++i) support[i] = g_support_frames[i].exchange(0u, std::memory_order_relaxed);
    const std::uint32_t refused = g_support_refused.exchange(0u, std::memory_order_relaxed);
    std::array<std::uint32_t, 5> gi = {};
    for (std::size_t i = 0u; i < gi.size(); ++i) gi[i] = g_gi_history_by[i].exchange(0u, std::memory_order_relaxed);
    const std::uint32_t gi_new = g_gi_image_new.exchange(0u, std::memory_order_relaxed);
    const std::uint32_t gi_reused = g_gi_image_reused.exchange(0u, std::memory_order_relaxed);
    const std::uint32_t gi_missing = g_gi_missing.exchange(0u, std::memory_order_relaxed);
    std::array<std::uint32_t, static_cast<std::size_t>(DiagState::kCount)> changes = {};
    std::array<std::uint32_t, static_cast<std::size_t>(DiagState::kCount)> suppressed = {};
    {
      const std::lock_guard lock(g_diag_mutex);
      for (std::size_t i = 0u; i < changes.size(); ++i) {
        changes[i] = g_diag_states[i].changes_window;
        suppressed[i] = g_diag_states[i].suppressed_window;
        g_diag_states[i].changes_window = g_diag_states[i].logged_window = g_diag_states[i].suppressed_window = 0u;
      }
    }
    const std::uint32_t support_total = support[0] + support[1] + support[2] + support[3];
    const std::uint32_t gi_total = gi_new + gi_reused;
    if (support_total == 0u && gi_total == 0u && gi_missing == 0u && changes[0] + changes[1] + changes[2] + changes[3] == 0u) {
      return;
    }
    TestLog(std::format(
        "overview: over {:.1f} s: support pass (Reflections Shown = Game's Own with RT GI / RTAO / RT shadows) {} frames: "
        "after SSSR's trace {}, after the game's ray march {}, after SSSR's compare trace {}, after SSSR refused {}; "
        "REFUSED {}; RT GI in the GI composite {} frames: on this frame's GI image {}, on the SAME image as the frame "
        "before {} (the RT pass did not run that frame), RT GI on but NO fresh image {}; GI history kept {}, restarted "
        "by the game's reset {}, at confirmed camera jumps {}, at a gap or the first frame {}, by the test cut {}; state "
        "changes: RT effects {}, RTAO {}, RT GI {}, RT sun shadows {} (lines left out as too many: {}, {}, {}, {})",
        seconds, support_total, support[0], support[1], support[2], support[3], refused, gi_total, gi_new, gi_reused,
        gi_missing, gi[0], gi[1], gi[2], gi[3], gi[4], changes[0], changes[1], changes[2], changes[3], suppressed[0],
        suppressed[1], suppressed[2], suppressed[3]));
  }
}

void LogAoStats() {
  static std::uint64_t last_ms = 0u;
  const std::uint64_t now = NowMs();
  if (last_ms == 0u) last_ms = now;
  if (now - last_ms < 5000u) return;
  auto& s = g_ao_stats;
  const double seconds = static_cast<double>(now - last_ms) / 1000.0;
  last_ms = now;
  if (s.taken == 0u && s.no_scene == 0u) {
    s = {};
    return;
  }
  namespace xegtao = renodx::games::detroitbecomehuman::dlss::xegtao;
  const auto copies_per = [](std::uint64_t n) {
    return g_pass_copies.fills != 0u ? static_cast<double>(n) / static_cast<double>(g_pass_copies.fills) : 0.0;
  };
  // RTAO history (Dec 2): the history pass's counters, summed per frame by xegtao_runtime.cpp.
  std::array<std::uint64_t, 8> h = {};
  for (std::size_t i = 0u; i < h.size(); ++i) h[i] = xegtao::g_rtao_history_stats[i].exchange(0u, std::memory_order_relaxed);
  const double pixels = static_cast<double>(std::max<std::uint64_t>(h[0], 1u));
  const int history_live = xegtao::g_rtao_history_live.load(std::memory_order_relaxed);
  const bool history_on = history_live >= 0 ? history_live == 1 : AoHistoryEnabled();
  TestLog(std::format(
      "RTAO: over {:.1f} s: AO passes tracing the last finished scene {} (no finished scene {}, scene too old: nothing "
      "filled it lately {}); at camera cuts (aocut {}): frames not traced {}, history restarts {}; camera written at "
      "the submit {} (the scene changed before the submit {}, no fresh camera {}); camera move from that scene's "
      "frame {:.1f} mm mean, {:.1f} mm max; AO trace + denoise GPU time (smoothed) {:.2f} ms; AO status {}; "
      "left out per fill: depth prepass copies of a main-pass draw {:.0f}, other repeats of a static mesh {:.0f}, "
      "of a moving mesh {:.0f}; history {} (up to {} frames): step to the previous AO frame's camera written {}, "
      "{} frames counted, surface pixels with a usable history {:.1f} % (found through last frame's motion vectors "
      "{:.2f} %; motion vectors {}, copies recorded {}), frames per pixel {:.1f} mean, pixels with under 4 frames "
      "{:.1f} %, history pulled toward this frame (moving things, light changes) {:.2f} %, history shown without a "
      "scene {:.0f} pixels per frame",
      seconds, s.taken, s.no_scene, s.scene_too_old, g_ao_cut_skip_live.load(std::memory_order_relaxed) ? "on" : "off", s.cut_trace_skipped,
      s.cut_history_dropped, s.written, s.stale_at_submit, s.no_camera,
      s.written != 0u ? s.move_sum_m * 1000.0 / static_cast<double>(s.written) : 0.0, s.move_max_m * 1000.0,
      xegtao::g_gpu_time_ms.load(std::memory_order_relaxed),
      xegtao::StatusText(static_cast<xegtao::Status>(xegtao::g_status.load(std::memory_order_relaxed)),
                         static_cast<xegtao::FallbackReason>(xegtao::g_fallback_reason.load(std::memory_order_relaxed))),
      copies_per(g_pass_copies.prepass), copies_per(g_pass_copies.static_copies),
      copies_per(g_pass_copies.moving_copies), history_on ? "on" : "off", AoHistoryFrames(), s.history_written, h[7],
      100.0 * static_cast<double>(h[1]) / pixels, 100.0 * static_cast<double>(h[6]) / pixels,
      AoMotionEnabled() ? "on" : "off (RtPocAoMotion=0)", g_motion_copies, static_cast<double>(h[2]) / pixels,
      100.0 * static_cast<double>(h[3]) / pixels, 100.0 * static_cast<double>(h[4]) / pixels,
      h[7] != 0u ? static_cast<double>(h[5]) / static_cast<double>(h[7]) : 0.0));
  g_motion_copies = 0u;
  s = {};
  g_pass_copies = {};
}

#ifdef DETROIT_TEST_TOOLS
// The AO ray probe's 5-s line (test builds; under g_scene_mutex: remembered copies are named from sc.blas).
void LogAoRayProbeLocked() {
  static std::uint64_t last_ms = 0u;
  const std::uint64_t now = NowMs();
  if (last_ms == 0u) last_ms = now;
  if (now - last_ms < 5000u) return;
  last_ms = now;
  AoRayProbeWindow w;
  {
    std::lock_guard lock(g_ao_ray_probe_mutex);
    w = std::move(g_ao_ray_probe_window);
    g_ao_ray_probe_window = {};
    if (!AoRayProbeOn()) g_ao_ray_probe_fills.clear();
  }
  if (w.frames == 0u) {
    if (AoRayProbeOn()) TestLog("AO probe: on, but its pixel was not traced in the last 5 s (sky, no scene, or RTAO off)");
    return;
  }
  const auto state_text = [](std::uint8_t state) {
    std::string text;
    if ((state & kStateKnown) == 0u) text += "state unknown ";
    if ((state & kStateBlend) != 0u) text += "BLEND ";
    if ((state & kStateNoDepthWrite) != 0u) text += "NO-DEPTH-WRITE ";
    if ((state & kStateDepthEqual) != 0u) text += "depth-equal ";
    if ((state & kStateAlphaTest) != 0u) text += "ALPHA-TEST ";
    if (text.empty()) text = "opaque ";
    text.pop_back();
    return text;
  };
  std::vector<std::pair<std::uint64_t, AoRayProbeObject*>> ranked;
  for (auto& [key, object] : w.objects) {
    // Remembered copies and placed meshes this probe has no draw for: named from the mesh's structure.
    const std::uint32_t mesh = static_cast<std::uint32_t>(key & 0xFFFFFFFFull);
    if ((object.info.kind & 16u) == 0u && mesh < g_scene.blas.size()) {
      const auto& blas = g_scene.blas[mesh];
      object.info.mesh = mesh;
      object.info.vs_hash = blas.vs_hash;
      object.info.state = blas.state;
      object.info.triangles = blas.job.range.primitiveCount;
      object.info.kind = static_cast<std::uint8_t>(blas.dynamic ? 1u : 0u);
    }
    ranked.emplace_back(key, &object);
  }
  std::sort(ranked.begin(), ranked.end(),
            [](const auto& a, const auto& b) { return a.second->darkening > b.second->darkening; });
  const double rays = static_cast<double>(std::max<std::uint32_t>(w.rays, 1u));
  std::string list;
  for (std::size_t k = 0u; k < ranked.size() && k < 8u; ++k) {
    const auto& o = *ranked[k].second;
    const bool remembered = (ranked[k].first >> 32u) != 0u;
    const double distance = std::sqrt(static_cast<double>(o.origin[0]) * o.origin[0]
                                      + static_cast<double>(o.origin[1]) * o.origin[1]
                                      + static_cast<double>(o.origin[2]) * o.origin[2]);
    std::string kind = (o.info.kind & 1u) != 0u ? "moving" : "static";
    if ((o.info.kind & 2u) != 0u) kind += ", cloth (camera view)";
    if ((o.info.kind & 4u) != 0u) kind += ", character shader";
    if ((o.info.kind & 8u) != 0u) kind += ", skinning output";
    list += std::format(
        "{}{}) {} mesh {} vs {:08X} {}, {} triangles, object {}, {}{}: {:.1f} % of the darkening, rays {:.1f} %, nearest "
        "{:.1f} cm, mean {:.1f} cm, front faces {:.0f} %, origin {:.2f} m away ({:.2f}, {:.2f}, {:.2f})",
        k == 0u ? "" : "; ", k + 1u, remembered ? "REMEMBERED copy of" : "placed", ranked[k].first & 0xFFFFFFFFull,
        o.info.vs_hash, kind, o.info.triangles, o.info.object, state_text(o.info.state),
        o.not_opaque != 0u ? ", no opaque bit (alpha-tested)" : "",
        w.darkening > 0.0 ? 100.0 * o.darkening / w.darkening : 0.0, 100.0 * o.rays / rays, o.nearest * 100.0,
        o.rays != 0u ? o.t_sum * 100.0 / o.rays : 0.0, o.rays != 0u ? 100.0 * o.front / o.rays : 0.0, distance,
        o.origin[0], o.origin[1], o.origin[2]);
  }
  TestLog(std::format(
      "AO probe: AO pixel ({}, {}), view z {:.3f} m, surface point ({:.3f}, {:.3f}, {:.3f}) normal ({:.2f}, {:.2f}, "
      "{:.2f}) in the traced view; radius {:.2f} m, near {:.1f} cm (moving {:.1f} cm), ray mask {}; {} frames x 64 "
      "rays: darkening {:.1f} % (misses {:.1f} %, moving near hits dropped {}, frames whose fill was not known {}); "
      "objects by their share of the darkening: {}",
      w.pixel & 0xFFFFu, w.pixel >> 16u, w.view_z, w.point[0], w.point[1], w.point[2], w.normal[0], w.normal[1],
      w.normal[2], w.radius, w.near_t * 100.f, w.moving_near_t * 100.f, w.mask, w.frames,
      100.0 * w.darkening / rays, 100.0 * w.misses / rays, w.moving_dropped, w.fill_unknown,
      list.empty() ? std::string("none") : list));
}
#endif  // DETROIT_TEST_TOOLS

// M = to_view x inv_view (column-major: element (r, c) at [c * 4 + r]) as the rows 0-2 of a 3x4 (std140
// vec4s), in doubles (the views can be far from the world origin). False when not finite. `move`: the length
// of its translation (how far the camera moved between the two views).
bool RigidRows(const float* to_view, const float* inv_view, std::array<float, 12>* rows, double* move) {
  std::array<double, 16> m = {};
  for (int r = 0; r < 4; ++r) {
    for (int c = 0; c < 4; ++c) {
      double sum = 0.0;
      for (int k = 0; k < 4; ++k) {
        sum += static_cast<double>(to_view[k * 4 + r]) * static_cast<double>(inv_view[c * 4 + k]);
      }
      m[static_cast<std::size_t>(c * 4 + r)] = sum;
    }
  }
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 4; ++c) {
      (*rows)[static_cast<std::size_t>(r * 4 + c)] = static_cast<float>(m[static_cast<std::size_t>(c * 4 + r)]);
    }
  }
  for (const float v : *rows) {
    if (!std::isfinite(v)) return false;
  }
  *move = std::sqrt(m[12] * m[12] + m[13] * m[13] + m[14] * m[14]);
  return true;
}

// RTAO, under g_scene_mutex at the AO pass's submit: this frame's view -> the traced scene's view (rows 0-2
// of a 3x4, std140 vec4s) and info.x = 1, or info.x = 0 (no occlusion this frame) when the scene's slot was
// taken again, the RT world restarted or no fresh camera exists. RTAO history (Dec 2): also this frame's view
// -> the previous AO frame's view (byte 64) and the word at byte 112 = 1 when that frame's camera is known
// (same RT world); the history pass otherwise starts again from this frame.
void WriteAoParams(const AoParams& entry) {
  auto& sc = g_scene;
  auto* out = static_cast<std::uint8_t*>(entry.params);
  if (out == nullptr) return;
  const std::uint64_t epoch = g_world_epoch.load(std::memory_order_acquire);
  sssr::CameraMatrices camera = {};
  // Test builds: what this AO frame did, for the open camera switch report (rt_poc.hpp NoteSwitchEvent).
  const bool report = entry.history && SwitchReportOpen();
  if (!sssr::CopyCamera(&camera, sssr::SteadyNowMs())) {
    if (!entry.history) return;
    ++g_ao_stats.no_camera;
    g_prev_ao_view.valid = false;  // this frame's history is placed in an unknown view
    if (report) NoteSwitchEvent("AO: NOT traced (no fresh camera)");
    return;
  }
  // Camera cuts (Dec 4 2026, the author: after a Ctrl camera switch "areas of the room darken for a second before
  // fixing themselves", and turning RTAO off stopped it). The camera check holds a jump one frame before taking
  // it (ssr_capture.hpp), so at a real cut this frame's camera is still the old one; the next frame's camera is
  // right, but the scene it traces was filled with the held one. Both frames placed this frame's pixels several
  // metres off in the traced scene, and the history kept that occlusion for about a second (1/n blending). Those
  // frames trace nothing (the history pass shows its history), and the history restarts at the confirmed jump,
  // as Microsoft's RTAO and Kickstart RT restart theirs at a camera cut. A lone far snapshot that the next
  // frame does not confirm costs two frames without a new sample.
  const bool cut_rule = entry.history && g_ao_cut_skip_live.load(std::memory_order_relaxed);
  const bool held_now = g_camera_held_last.load(std::memory_order_relaxed);
  const bool jump_now = g_camera_kind_last.load(std::memory_order_relaxed) == 3u;
  if (entry.history) {
    std::array<float, 12> rows = {};
    double move = 0.0;
    if (cut_rule && jump_now) {
      ++g_ao_stats.cut_history_dropped;  // the step stays unknown: the history pass starts again
      if (report) NoteSwitchEvent("AO history RESTARTED (confirmed jump)");
    } else if (g_prev_ao_view.valid && g_prev_ao_view.epoch == epoch
               && RigidRows(g_prev_ao_view.view.data(), camera.inv_view, &rows, &move)) {
      const std::uint32_t known = 1u;
      std::memcpy(out + 64, rows.data(), sizeof(rows));
      std::memcpy(out + 64 + sizeof(rows), &known, sizeof(known));
      ++g_ao_stats.history_written;
      if (report) NoteSwitchEvent(std::format("AO history kept (camera {:.2f} m from the last AO frame's)", move));
    } else if (report) {
      NoteSwitchEvent("AO history restarted (the last AO frame's camera unknown, or the RT world restarted)");
    }
    g_prev_ao_view.valid = true;
    g_prev_ao_view.epoch = epoch;
    std::memcpy(g_prev_ao_view.view.data(), camera.view, sizeof(camera.view));
  }
  if (sc.slots[entry.slot].record != entry.record || entry.epoch != epoch) {
    if (entry.history) ++g_ao_stats.stale_at_submit;
    if (report) NoteSwitchEvent("AO: NOT traced (its scene changed before the submit)");
    return;
  }
  if (cut_rule && (held_now || entry.scene_held)) {
    ++g_ao_stats.cut_trace_skipped;  // info.x stays 0: no new value this frame
    if (report) {
      NoteSwitchEvent(std::string("AO: NOT traced (held camera: ")
                      + (held_now && entry.scene_held ? "this frame's and the scene's" : held_now ? "this frame's" : "the traced scene's")
                      + "; the history is shown)");
    }
    return;
  }
  std::array<float, 12> rows = {};
  double move = 0.0;
  if (!RigidRows(entry.view.data(), camera.inv_view, &rows, &move)) {
    if (entry.history) ++g_ao_stats.no_camera;
    if (report) NoteSwitchEvent("AO: NOT traced (no camera step to the scene)");
    return;
  }
  if (report) {
    // Darkening check: a traced scene far from this frame's camera puts occlusion in the wrong places.
    NoteSwitchEvent(std::format("AO: traced; its scene's camera {:.2f} m from this frame's{}", move,
                                move > 0.5 ? " (FAR: wrong occlusion likely)" : ""));
  }
  if (!entry.history) {
    // RT sun shadows: the scene step only (rows 0-2, info.x = 1).
    const std::array<std::uint32_t, 4> info = {1u, entry.record, 0u, 0u};
    std::memcpy(out, rows.data(), sizeof(rows));
    std::memcpy(out + sizeof(rows), info.data(), sizeof(info));
    return;
  }
  g_ao_stats.move_sum_m += move;
  g_ao_stats.move_max_m = std::max(g_ao_stats.move_max_m, move);
  ++g_ao_stats.written;
  // info.z (RTAO history, Dec 2): the traced slot holds its frame's motion vectors (RecordMotionCopy).
  const bool motion = AoMotionEnabled() && sc.slots[entry.slot].motion_record == entry.record;
  const std::array<std::uint32_t, 4> info = {1u, entry.record, motion ? 1u : 0u, 0u};
  std::memcpy(out, rows.data(), sizeof(rows));
  std::memcpy(out + sizeof(rows), info.data(), sizeof(info));
}

// The submitted command buffers' draws go to the pool; the one with the SSR pass fills its slot. Returns the
// scene slot it filled in [0] (the caller fences it after the game's submit; [1] unused), or -1.
[[nodiscard]] std::array<std::int32_t, 2> OnSubmit(VkQueue queue, const std::vector<std::uint64_t>& command_buffers,
                                                   const SubmitSync& sync) {
  const VkDevice device = g_device.load(std::memory_order_acquire);
  if (device == VK_NULL_HANDLE) return {-1, -1};
  const std::int64_t start = NowUs();
  std::vector<std::pair<std::shared_ptr<CbRecords>, std::uint64_t>> lists;  // list, inherited depth target
  std::vector<ProbeSubmitted> probe_lists;  // cubemap probe: the lists holding cubemap draws
  std::vector<std::uint64_t> expanded;      // RTAO probe: every command buffer of the submit (secondaries too)
  std::vector<std::uint64_t> roots;         // the submitted primary each one belongs to
  std::uint64_t submitted_records = 0u;
  {
    // The lists of the submitted command buffers and the secondaries they execute.
    std::vector<std::pair<std::uint64_t, std::uint64_t>> pending;
    for (const auto cb : command_buffers) {
      pending.emplace_back(cb, 0u);
      roots.push_back(cb);
    }
    for (std::size_t i = 0u; i < pending.size() && i < 8192u; ++i) {
      auto list = ListFor(pending[i].first);
      const std::uint64_t root = roots[i];
      for (const auto& [secondary, depth_key] : list->secondaries) {
        pending.emplace_back(secondary, depth_key != 0u ? depth_key : pending[i].second);
        roots.push_back(root);
      }
      if (!list->cubemaps.empty()) probe_lists.push_back({list, pending[i].first, root});
      submitted_records += list->records.size();
      lists.emplace_back(std::move(list), pending[i].second);
    }
    expanded.reserve(pending.size());
    for (const auto& entry : pending) expanded.push_back(entry.first);
    roots.resize(expanded.size());
  }
  const std::lock_guard lock(g_scene_mutex);
  ++g_submit_seq;
  ++g_scene.stats.submits;
  try {
    if (CubeProbeLogging()) ProbeOnSubmitLocked(device, command_buffers, probe_lists);
  } catch (...) {
  }
  try {
    const std::uint32_t queue_id = QueueIdLocked(queue);
    MvProbeOnSubmitLocked(expanded, queue_id);  // RTAO probe 4 (log only)
    AoProbeOnSubmitLocked(command_buffers, expanded, roots, submitted_records, queue_id, sync);  // RTAO probe (log only)
    RecordSignalsLocked(queue_id, sync);  // RTAO probe 4
  } catch (...) {
  }
  std::array<std::int32_t, 2> fences = {-1, -1};
  // RTAO: the AO pass's command buffer is submitted (compute queue): its parameters get this frame's view ->
  // the traced scene's view, now that the frame's camera is known (its SSR pass was recorded before).
  {
    std::vector<AoParams> due;
    {
      const std::lock_guard ssr_lock(g_ssr_cbs_mutex);
      if (!g_ao_param_cbs.empty()) {
        for (const auto cb : command_buffers) {
          if (const auto found = g_ao_param_cbs.find(cb); found != g_ao_param_cbs.end()) {
            due.push_back(found->second);
            g_ao_param_cbs.erase(found);
          }
        }
        if (!due.empty()) t_submit_has_ao = true;  // the hook signals g_ao_done_semaphore after it (Dec 5 2026)
      }
    }
    for (const auto& entry : due) WriteAoParams(entry);
  }
  if (ReflectionViewMode() == 0 && !RtSupportPassWanted()) {
    // Screen-space view: nothing is filled, so nothing is kept (old records would reach the next fill). With RT GI,
    // RTAO or RT shadows on, the support pass fills the scene as the reflection pass does (Dec 4 2026).
    g_pool.clear();
    g_pool_seq.clear();
    g_scene.stats.submit_us += static_cast<std::uint64_t>(NowUs() - start);
    return fences;
  }
  for (const auto& [list, inherited] : lists) {
    const std::size_t first = g_pool.size();
    g_pool.insert(g_pool.end(), list->records.begin(), list->records.end());
    g_pool_seq.insert(g_pool_seq.end(), list->records.size(), g_submit_seq);
    for (std::size_t i = first; i < g_pool.size(); ++i) {
      g_pool[i].frame = g_frame_serial;
      g_pool[i].entry_changed = false;
    }
    if (inherited != 0u) {
      for (std::size_t i = first; i < g_pool.size(); ++i) {
        if (g_pool[i].depth_key == 0u) g_pool[i].depth_key = inherited;
      }
    }
  }
  std::int32_t slot = -1;
  {
    const std::lock_guard ssr_lock(g_ssr_cbs_mutex);
    for (const auto cb : command_buffers) {
      const auto found = g_ssr_cbs.find(cb);
      if (found != g_ssr_cbs.end()) slot = static_cast<std::int32_t>(found->second);
    }
  }
  if (slot >= 0 && g_scene.ready) {
    if (FillScene(device, queue, static_cast<std::uint32_t>(slot))) {
      fences[0] = slot;
      // RTAO: a scene filled and built for this frame is the next AO pass's (the next frame's).
      const auto& filled = g_scene.slots[static_cast<std::uint32_t>(slot)];
      if (filled.update_record == filled.record && filled.camera_valid && filled.tlas_built) {
        g_last_scene.valid = true;
        g_last_scene.slot = static_cast<std::uint32_t>(slot);
        g_last_scene.record = filled.record;
        g_last_scene.epoch = g_world_epoch.load(std::memory_order_acquire);
        g_last_scene.view = filled.camera_view;
        g_last_scene.fill_ms = sssr::SteadyNowMs();
      }
    }
    g_filled_since_present = true;
    g_pool.clear();
    g_pool_seq.clear();
  } else if (g_pool.size() > kMaxPoolRecords) {
    g_pool.clear();
    g_pool_seq.clear();
  }
  g_scene.stats.submit_us += static_cast<std::uint64_t>(NowUs() - start);
  return fences;
}

// After the game's submit that holds a filled slot: an empty submit signals the slot's fence when
// everything before it on the queue (that submit included) has finished.
void FenceSlot(VkQueue queue, std::int32_t slot_index) {
  if (slot_index < 0) return;
  const VkDevice device = g_device.load(std::memory_order_acquire);
  if (device == VK_NULL_HANDLE) return;
  const std::lock_guard lock(g_scene_mutex);
  auto& slot = g_scene.slots[static_cast<std::uint32_t>(slot_index)];
  if (slot.fence_used && g_vk.fence_status(device, slot.fence) != VK_SUCCESS) return;
  g_vk.reset_fences(device, 1u, &slot.fence);
  slot.fence_used = g_vk.queue_submit(queue, 0u, nullptr, slot.fence) == VK_SUCCESS;
}

// RTAO probe 4 (Dec 2): a submit without command buffers still signals semaphores (cross-queue syncs).
void OnEmptySubmit(VkQueue queue, const SubmitSync& sync) {
  if (sync.signals.empty()) return;
  const std::lock_guard lock(g_scene_mutex);
  ++g_submit_seq;
  RecordSignalsLocked(QueueIdLocked(queue), sync);
}

VKAPI_ATTR VkResult VKAPI_CALL HookQueueSubmit(VkQueue queue, std::uint32_t count, const VkSubmitInfo* submits,
                                               VkFence fence) {
  const auto next = g_vk.queue_submit;
  if (next == nullptr) return VK_ERROR_INITIALIZATION_FAILED;  // never handed out without it
  std::array<std::int32_t, 2> filled = {-1, -1};
  t_submit_has_ao = false;
  try {
    std::vector<std::uint64_t> buffers;
    SubmitSync sync;  // RTAO probe 4
    for (std::uint32_t i = 0u; i < count && submits != nullptr; ++i) {
      for (std::uint32_t k = 0u; k < submits[i].commandBufferCount && submits[i].pCommandBuffers != nullptr; ++k) {
        buffers.push_back(Opaque(submits[i].pCommandBuffers[k]));
      }
      const VkTimelineSemaphoreSubmitInfo* timeline = nullptr;
      for (auto* next_info = static_cast<const VkBaseInStructure*>(submits[i].pNext); next_info != nullptr;
           next_info = next_info->pNext) {
        if (next_info->sType == VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO) {
          timeline = reinterpret_cast<const VkTimelineSemaphoreSubmitInfo*>(next_info);
          break;
        }
      }
      for (std::uint32_t k = 0u; k < submits[i].waitSemaphoreCount && submits[i].pWaitSemaphores != nullptr; ++k) {
        const std::uint64_t value = timeline != nullptr && timeline->pWaitSemaphoreValues != nullptr
                                            && k < timeline->waitSemaphoreValueCount
                                        ? timeline->pWaitSemaphoreValues[k]
                                        : 0u;
        sync.waits.emplace_back(reinterpret_cast<std::uint64_t>(submits[i].pWaitSemaphores[k]), value);
      }
      for (std::uint32_t k = 0u; k < submits[i].signalSemaphoreCount && submits[i].pSignalSemaphores != nullptr; ++k) {
        const std::uint64_t value = timeline != nullptr && timeline->pSignalSemaphoreValues != nullptr
                                            && k < timeline->signalSemaphoreValueCount
                                        ? timeline->pSignalSemaphoreValues[k]
                                        : 0u;
        sync.signals.emplace_back(reinterpret_cast<std::uint64_t>(submits[i].pSignalSemaphores[k]), value);
      }
    }
    if (!buffers.empty()) {
      filled = OnSubmit(queue, buffers, sync);
    } else {
      OnEmptySubmit(queue, sync);
    }
  } catch (...) {
  }
  const VkResult result = next(queue, count, submits, fence);
  if (result == VK_SUCCESS) {
    try {
      FenceSlot(queue, filled[0]);
      if (filled[1] != filled[0]) FenceSlot(queue, filled[1]);
      if (t_submit_has_ao) AoDoneSignal(queue);  // Dec 5 2026: our next build waits for this RTAO pass
    } catch (...) {
    }
  }
  t_submit_has_ao = false;
  return result;
}

VKAPI_ATTR VkResult VKAPI_CALL HookQueueSubmit2(VkQueue queue, std::uint32_t count, const VkSubmitInfo2* submits,
                                                VkFence fence) {
  const auto next = g_vk.queue_submit2;
  if (next == nullptr) return VK_ERROR_INITIALIZATION_FAILED;
  std::array<std::int32_t, 2> filled = {-1, -1};
  try {
    std::vector<std::uint64_t> buffers;
    SubmitSync sync;  // RTAO probe 4
    for (std::uint32_t i = 0u; i < count && submits != nullptr; ++i) {
      for (std::uint32_t k = 0u; k < submits[i].commandBufferInfoCount && submits[i].pCommandBufferInfos != nullptr;
           ++k) {
        buffers.push_back(Opaque(submits[i].pCommandBufferInfos[k].commandBuffer));
      }
      for (std::uint32_t k = 0u; k < submits[i].waitSemaphoreInfoCount && submits[i].pWaitSemaphoreInfos != nullptr;
           ++k) {
        sync.waits.emplace_back(reinterpret_cast<std::uint64_t>(submits[i].pWaitSemaphoreInfos[k].semaphore),
                                submits[i].pWaitSemaphoreInfos[k].value);
      }
      for (std::uint32_t k = 0u;
           k < submits[i].signalSemaphoreInfoCount && submits[i].pSignalSemaphoreInfos != nullptr; ++k) {
        sync.signals.emplace_back(reinterpret_cast<std::uint64_t>(submits[i].pSignalSemaphoreInfos[k].semaphore),
                                  submits[i].pSignalSemaphoreInfos[k].value);
      }
    }
    g_submit2_seen.fetch_add(1u, std::memory_order_relaxed);
    if (!buffers.empty()) {
      filled = OnSubmit(queue, buffers, sync);
    } else {
      OnEmptySubmit(queue, sync);
    }
  } catch (...) {
  }
  const VkResult result = next(queue, count, submits, fence);
  if (result == VK_SUCCESS) {
    try {
      FenceSlot(queue, filled[0]);
      if (filled[1] != filled[0]) FenceSlot(queue, filled[1]);
    } catch (...) {
    }
  }
  return result;
}

// Device-local memory in use and the budget Windows gives the game (VK_EXT_memory_budget).
PFN_vkGetPhysicalDeviceMemoryProperties2 g_memory_properties2 = nullptr;
VkPhysicalDevice g_physical_device = VK_NULL_HANDLE;

[[nodiscard]] std::string MemoryBudgetText() {
  if (g_memory_properties2 == nullptr || g_physical_device == VK_NULL_HANDLE) return "not measured";
  VkPhysicalDeviceMemoryBudgetPropertiesEXT budget = {};
  budget.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
  VkPhysicalDeviceMemoryProperties2 properties = {};
  properties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
  properties.pNext = &budget;
  g_memory_properties2(g_physical_device, &properties);
  std::uint64_t used = 0u, allowed = 0u;
  for (std::uint32_t h = 0u; h < properties.memoryProperties.memoryHeapCount; ++h) {
    if ((properties.memoryProperties.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) == 0u) continue;
    used += budget.heapUsage[h];
    allowed += budget.heapBudget[h];
  }
  if (allowed == 0u) return "not reported";
  return std::format("{:.0f} of {:.0f} MB", static_cast<double>(used) / 1048576.0,
                     static_cast<double>(allowed) / 1048576.0);
}

// RT pools and the video-memory budget (Dec 5 2026, Dec 2 review Worth 8). Detroit's device does not ask Windows for
// a budget, and going over it can end in a device lost (AMD's guidance: stay well inside it, read it now and then,
// not every frame). Once a second (under g_scene_mutex, from the fill): with the device-local heaps' use under
// kBudgetUsePercent of their budget, the pools may grow into 4/5 (structures) and 1/5 (index copies) of the room
// left; over it, the overshoot is taken from them the same way: least used meshes are dropped (EvictLeastUsed, at
// most kMaxEvictionsPerFill per fill) and chunks left empty are released after kRetireFills fills (rare: the Dec 5
// test showed the meshes left spread over every chunk, so mostly the limit only stops growth). Never below
// kMinSceneBytes / kMinIndexBytes. Without a reported budget, nothing changes.
constexpr std::uint64_t kBudgetUsePercent = 90u;
constexpr std::uint64_t kMinSceneBytes = 192ull << 20u;
// 64 (not 32): the Dec 5 02:49 test (pretend budget) at 32 MB dropped ~1,300 meshes per 5 s for the index copies alone,
// with the structures well under their floor (index copies run at ~30 % of the structures' size).
constexpr std::uint64_t kMinIndexBytes = 64ull << 20u;
std::uint64_t g_budget_checked_ms = 0u;
std::atomic<std::uint32_t> g_budget_test_mb{0u};  // test builds' "budgetmb=N" (0 = the real budget)
std::uint64_t g_budget_tight_checks = 0u;    // checks over the budget (since the last log line)
std::uint64_t g_budget_released_chunks = 0u;
std::uint64_t g_budget_released_bytes = 0u;

[[nodiscard]] bool ReadDeviceLocalBudget(std::uint64_t* used, std::uint64_t* allowed) {
  *used = 0u;
  *allowed = 0u;
  if (g_memory_properties2 == nullptr || g_physical_device == VK_NULL_HANDLE) return false;
  VkPhysicalDeviceMemoryBudgetPropertiesEXT budget = {};
  budget.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
  VkPhysicalDeviceMemoryProperties2 properties = {};
  properties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
  properties.pNext = &budget;
  g_memory_properties2(g_physical_device, &properties);
  for (std::uint32_t h = 0u; h < properties.memoryProperties.memoryHeapCount; ++h) {
    if ((properties.memoryProperties.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) == 0u) continue;
    *used += budget.heapUsage[h];
    *allowed += budget.heapBudget[h];
  }
  if (const std::uint32_t test_mb = g_budget_test_mb.load(std::memory_order_relaxed); test_mb != 0u) {
    *allowed = static_cast<std::uint64_t>(test_mb) << 20u;
  }
  return *allowed != 0u;
}

// Empty chunks (one free block covering the whole chunk) go to the reset leftovers list, destroyed kRetireFills fills
// later like any retired structure; their slot in pool.chunks stays (bytes 0) and is used again by PoolAllocate.
void ReleaseEmptyChunks(BlockPool& pool) {
  if (pool.reserved <= pool.evict_limit) return;
  ResetLeftovers leftovers;
  leftovers.fill = g_scene.fill_serial;
  for (auto& chunk : pool.chunks) {
    if (pool.reserved <= pool.evict_limit) break;
    if (chunk.bytes == 0u || chunk.free.size() != 1u || chunk.free.begin()->first != 0u
        || chunk.free.begin()->second != (chunk.bytes - chunk.base) / pool.alignment * pool.alignment) {
      continue;
    }
    leftovers.buffers.push_back(chunk.buffer);
    pool.reserved -= std::min(pool.reserved, chunk.bytes);
    ++g_budget_released_chunks;
    g_budget_released_bytes += chunk.bytes;
    chunk = {};
  }
  if (!leftovers.buffers.empty()) g_reset_leftovers.push_back(std::move(leftovers));
}

void UpdatePoolBudget(VkDevice /*device*/) {
  auto& sc = g_scene;
  const std::uint64_t now = NowMs();
  if (g_budget_checked_ms != 0u && now >= g_budget_checked_ms && now - g_budget_checked_ms < 1000u) return;
  g_budget_checked_ms = now;
  std::uint64_t used = 0u, allowed = 0u;
  if (!ReadDeviceLocalBudget(&used, &allowed)) {
    for (auto* pool : {&sc.structures, &sc.index_pool}) pool->grow_limit = pool->evict_limit = UINT64_MAX;
    return;
  }
  const std::int64_t room = static_cast<std::int64_t>(allowed / 100u * kBudgetUsePercent) - static_cast<std::int64_t>(used);
  const auto limit = [](const BlockPool& pool, std::int64_t share, std::uint64_t floor) {
    const std::int64_t target = static_cast<std::int64_t>(pool.reserved) + share;
    return std::clamp<std::uint64_t>(target > 0 ? static_cast<std::uint64_t>(target) : 0u, std::min(floor, pool.cap),
                                     pool.cap);
  };
  sc.structures.grow_limit = limit(sc.structures, room / 5 * 4, kMinSceneBytes);
  sc.index_pool.grow_limit = limit(sc.index_pool, room / 5, kMinIndexBytes);
  // Drops follow the same limit (a pool that may not grow makes room by dropping least used meshes, as it does at its
  // cap; otherwise "no room" would pile up to a full scene reset). With plenty of room both are the cap, as before.
  sc.structures.evict_limit = sc.structures.grow_limit;
  sc.index_pool.evict_limit = sc.index_pool.grow_limit;
  if (room >= 0) return;
  ++g_budget_tight_checks;
  // Over the budget: the limits sit below what is reserved now; chunks emptied by the drops are given back.
  ReleaseEmptyChunks(sc.structures);
  ReleaseEmptyChunks(sc.index_pool);
}

[[nodiscard]] std::string PoolBudgetText() {
  std::string text = std::format("; RT pools over the budget {} of the checks, chunks released {} ({:.0f} MB)",
                                 g_budget_tight_checks, g_budget_released_chunks,
                                 static_cast<double>(g_budget_released_bytes) / 1048576.0);
  g_budget_tight_checks = 0u;
  g_budget_released_chunks = 0u;
  g_budget_released_bytes = 0u;
  return text;
}

void LogSceneStats() {
  auto& sc = g_scene;
  const std::uint64_t now = NowMs();
  if (sc.last_log_ms == 0u) {
    sc.last_log_ms = now;
    return;
  }
  if (now - sc.last_log_ms < 5000u) return;
  double trace_mean = 0.0, trace_max = 0.0;
  std::uint64_t trace_count = 0u, trace_slow = 0u;
  {
    const std::lock_guard trace_lock(g_trace_mutex);
    trace_count = g_trace_count;
    trace_mean = g_trace_count != 0u ? g_trace_sum_ms / static_cast<double>(g_trace_count) : 0.0;
    trace_max = g_trace_max_ms;
    trace_slow = g_trace_slow;
    g_trace_sum_ms = 0.0;
    g_trace_max_ms = 0.0;
    g_trace_count = 0u;
    g_trace_slow = 0u;
  }
  auto& st = sc.stats;
  st.secondaries += g_secondaries_seen.exchange(0u, std::memory_order_relaxed);
  st.submit2 += g_submit2_seen.exchange(0u, std::memory_order_relaxed);
  const double frames = std::max<double>(1.0, static_cast<double>(st.frames));
  const double fills = std::max<double>(1.0, static_cast<double>(st.fills));
  TestLog(std::format(
      "reflections: {} frames in {:.1f} s; SSR passes {} ({} ray traced), submits {} (Submit2 {}), fills {}: {:.0f} "
      "instances ({:.0f} records, {:.0f} duplicates dropped) per fill, last {} instances from {} matrices keys; new "
      "meshes built {} ({:.2f} M triangles; moving ones created {}), {} left for later (budget or busy); refits {:.0f} "
      "per fill; view {}; scene "
      "{} structures, {:.1f} MB; draw following {:.2f} ms CPU per frame, submit hook {:.2f} ms per frame; secondary "
      "command buffers {}; pool {:.0f} records per fill, depth targets at the last fill: {} (main view {}x{}); new "
      "static meshes {} (most by vertex shader: {}), records rejected {}, refits over the cap {}, far moving meshes refit later {}, fills skipped "
      "(slot busy) {}; indices {:.1f} MB; scene resets {}; trace with the scene update per frame {:.2f} ms mean, {:.1f} ms max, {} frames of "
      "30 ms or more ({} measured); video memory {}; stale records skipped {}, dropped {}, changed kept {}; moving: "
      "rebuilt {}, refit skipped (vertex range) {}, another object's positions {}, placed without refit {}; ray mask "
      "0x{:02X}; dropped (least used) {}, no room {}, alive {} of {} "
      "slots, pools {:.0f}/{:.0f} MB structures and {:.0f}/{:.0f} MB indices, moving index ranges {}; resolved again at submit {} (entry changed {}, implausible "
      "{}; positions changed {}; slot only in another set {} (dropped), slot missing {}); rejected: not addressable {}, "
      "vertex offset {}, index range {}, alignment {}, other {}; GPU: SSSR {:.2f} ms (trace with the scene update {:.2f}, "
      "pyramid {:.2f}, cache {:.2f}), new meshes and refits {:.2f} ms per submit ({} measured)",
      st.frames, static_cast<double>(now - sc.last_log_ms) / 1000.0, st.ssr_records, st.ssr_traced, st.submits,
      st.submit2, st.fills, static_cast<double>(st.fill_instances) / fills, static_cast<double>(st.fill_records) / fills,
      static_cast<double>(st.fill_duplicates) / fills, st.last_instances, st.last_keys, st.builds,
      static_cast<double>(st.build_triangles) / 1e6, st.dynamic_created, st.fill_skipped_budget,
      static_cast<double>(st.refits) / fills,
      std::array<const char*, 3>{"screen-space", "split", "ray traced"}[static_cast<std::size_t>(ReflectionViewMode())],
      sc.blas.size(),
      static_cast<double>(sc.structures.used) / 1048576.0,
      static_cast<double>(g_counters.cpu_us.exchange(0u)) / 1000.0 / frames,
      static_cast<double>(st.submit_us) / 1000.0 / frames, st.secondaries,
      static_cast<double>(st.pool_records) / fills, st.last_depth_keys,
      static_cast<std::uint32_t>(g_taa_key.load() >> 32u), static_cast<std::uint32_t>(g_taa_key.load() & 0xFFFFFFFFu),
      st.static_created,
      [&st] {
        std::vector<std::pair<std::uint32_t, std::uint32_t>> ranked;
        for (const auto& [vs, n] : st.new_static_shaders) ranked.emplace_back(n, vs);
        std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        std::string text;
        for (std::size_t i = 0u; i < ranked.size() && i < 4u; ++i) {
          text += std::format("{}0x{:08X} {}", i == 0u ? "" : ", ", ranked[i].second, ranked[i].first);
        }
        return text.empty() ? std::string("none") : text;
      }(),
      st.rejected, st.refits_capped, st.refits_far_later, st.slot_busy, static_cast<double>(sc.index_pool.used) / 1048576.0, st.resets,
      trace_mean, trace_max, trace_slow, trace_count, MemoryBudgetText() + PoolBudgetText(), st.stale_skipped, st.stale_dropped,
      st.changed_kept, st.rebuilds, st.refit_vertex_skip, st.identity_changed, st.dynamic_stale,
      g_ray_mask.load(std::memory_order_relaxed),
      st.evictions, st.no_room, sc.blas.size() - sc.free_ids.size(), sc.blas.size(),
      static_cast<double>(sc.structures.used) / 1048576.0, static_cast<double>(sc.structures.reserved) / 1048576.0,
      static_cast<double>(sc.index_pool.used) / 1048576.0, static_cast<double>(sc.index_pool.reserved) / 1048576.0,
      [&sc] {
        std::size_t moving = 0u;
        for (const auto& [range, motion] : sc.ranges) moving += motion.moving ? 1u : 0u;
        return moving;
      }(),
      st.resolved, st.entries_changed, st.entries_implausible, st.slots_changed, st.slot_fallback, st.slot_missing,
      st.rejected_why[kRejectNotAddressable], st.rejected_why[kRejectVertexOffset], st.rejected_why[kRejectIndexRange],
      st.rejected_why[kRejectAlignment], st.rejected_why[kRejectOther],
      sssr::g_gpu_time_ms.load(), sssr::g_gpu_trace_ms.load(), sssr::g_gpu_pyramid_ms.load(),
      sssr::g_gpu_cache_ms.load(),
      st.build_gpu_count != 0u ? st.build_gpu_ms / static_cast<double>(st.build_gpu_count) : 0.0, st.build_gpu_count));
  const std::uint32_t last_instances = st.last_instances;
  const std::uint32_t last_keys = st.last_keys;
  std::string depth_keys = st.last_depth_keys;
  struct {
    std::uint32_t ghost_min, ghost_max;
    std::uint64_t ghost_samples, scene_drops, evict_batch_max;
    std::uint32_t scene_change_max;
    std::uint64_t dups, claims;
    std::uint32_t dups_max, claims_max, shift_max_um, shift_fills_1mm;
  } const ghost_stats = {st.ghost_min,      st.ghost_max,        st.ghost_samples,      st.scene_drops,
                         st.evict_batch_max, st.scene_change_max, st.ghost_dups,         st.ghost_claims,
                         st.ghost_dups_max,  st.ghost_claims_max, st.ghost_shift_max_um, st.ghost_shift_fills_1mm};
  // Dec 8 2026: the meshes remembered objects used in the last 64 fills, as the CPU reads them (0 would mean the
  // readback of ghost_used_fill does not arrive and the eviction rule has no effect).
  std::uint32_t ghost_used_recent = 0u;
  if (sc.memory_stats_readback.mapped != nullptr
      && sc.memory_stats_readback.size >= kReadbackGhostUsedOffset + kGhostUsedBytes) {
    const auto* used = reinterpret_cast<const std::uint32_t*>(
        static_cast<const std::uint8_t*>(sc.memory_stats_readback.mapped) + kReadbackGhostUsedOffset);
    const auto fill32 = static_cast<std::uint32_t>(sc.fill_serial & 0xFFFFFFFFull);
    for (std::uint32_t id = 1u; id < kGhostIds; ++id) {
      if (used[id] != 0u && fill32 - used[id] < 64u) ++ghost_used_recent;
    }
  }
  const std::string ghost_review_text =
      std::format("; placed objects that found no ghost cell {}, older entries kept for their object {}, most "
                  "remembered objects skipped in one frame because their mesh was dropped {}; placed objects with a "
                  "flat or zero-size matrix (left out) {}; remembered objects over the instance capacity ({}): {} in "
                  "{} fills; meshes dropped from the full store {}, of them used by remembered objects in the last 64 "
                  "fills {} (Dec 8 2026: those now go last); meshes in use by remembered objects (read back) {}",
                  st.ghost_store_failed, st.ghost_adopted, st.ghost_lost_max, st.ghost_singular, kInstanceCapacity,
                  st.ghost_over_capacity, st.ghost_over_capacity_fills, st.evictions, st.evicted_ghost_meshes,
                  ghost_used_recent);
  // Dec 1 second batch: one line with what each new fix did.
  const auto percent = [](std::uint64_t part, std::uint64_t whole) {
    return whole == 0u ? 0.0 : 100.0 * static_cast<double>(part) / static_cast<double>(whole);
  };
  const std::string batch_text = std::format(
      "reflections: fix check: moving objects drawn {} (with the same object number in the last fill {:.1f}%, "
      "same matrix index {:.1f}%, same skinned positions {:.1f}%; records on a second or later slot of their mesh "
      "{}; moving structures placed in two fills in a row {}, moved over 0.5 m between them {} (largest {:.1f})); "
      "compacted {} meshes ({:.1f} MB -> {:.1f} MB), not worth it {}, waiting {}, "
      "replaced structures waiting to go {}; for destroyed game buffers: static meshes kept for ghosts only {}, "
      "moving meshes dropped {}; fills with an uncertain camera (nothing remembered, wider copy check) {}",
      st.identity_records, percent(st.identity_kept_object, st.identity_records),
      percent(st.identity_kept_matrix, st.identity_records),
      percent(st.identity_kept_positions, st.identity_records), st.identity_shared, st.follow_compared,
      st.follow_jumped, st.follow_jump_max, st.compacted,
      static_cast<double>(st.compact_before_bytes) / 1048576.0, static_cast<double>(st.compact_after_bytes) / 1048576.0,
      st.compact_skipped, sc.compact_ready.size(), sc.retired_structures.size(), sc.destroyed_buffer_unkeyed,
      sc.destroyed_buffer_meshes, st.uncertain_fills);
  sc.destroyed_buffer_unkeyed = 0u;
  st = {};
  st.last_instances = last_instances;
  st.last_keys = last_keys;
  st.last_depth_keys = std::move(depth_keys);
  sc.last_log_ms = now;
  if (AimAtStartup()) {
    const std::uint64_t used = g_aim_used.exchange(0u, std::memory_order_relaxed);
    const std::uint64_t missing = g_aim_missing.exchange(0u, std::memory_order_relaxed);
    TestLog(std::format("reflections: cubemap aiming {}: aimed traces {}, without this frame's cubemap pass {}{}",
                    g_aim_live.load(std::memory_order_relaxed) ? "on" : "off (F7 shot)", used, missing,
                    AimDebugAtStartup() ? "; aim everything (RtPocAimDebug)" : ""));
  }
  if (ReflectionMemoryEnabled() && sc.memory_stats_readback.mapped != nullptr) {
    // Cumulative GPU counters (copied at each SSR pass): the differences since the last line.
    std::array<std::uint32_t, 8> now_counts = {};
    std::memcpy(now_counts.data(), sc.memory_stats_readback.mapped, sizeof(now_counts));
    std::array<std::uint32_t, 8> d = {};
    for (std::size_t i = 0u; i < d.size(); ++i) d[i] = now_counts[i] - sc.memory_stats_last[i];
    sc.memory_stats_last = now_counts;
    const double looked = std::max(1.0, static_cast<double>(d[4]));
    const std::uint64_t mirror_rays = g_mirror_first_rays.exchange(0u, std::memory_order_relaxed);
    const std::uint64_t mirror_traced = g_mirror_traced.exchange(0u, std::memory_order_relaxed);
    const double mirror_share =
        mirror_traced != 0u ? 100.0 * static_cast<double>(mirror_rays) / static_cast<double>(mirror_traced) : 0.0;
    TestLog(std::format("reflections: colour memory {}: cells new {}, updated {}; samples skipped on moving objects {}, "
                    "without room {}, as mostly reflection {} (over {}% of the game's specular weight; 0 = rule off); "
                    "first rays on surfaces marked mostly reflection {:.1f}% (left to the game's cubemap); "
                    "hits looked up {}, found {} ({:.0f}%), memory gave most of the colour {} "
                    "({:.0f}%), found but facing away {}; cleared {} times so far",
                    g_memory_live.load(std::memory_order_relaxed) ? "on" : "lookups off (F7 shot)", d[0], d[1], d[2],
                    d[3], g_memory_shiny_skipped.exchange(0u, std::memory_order_relaxed), ReflectionShinySkip(),
                    mirror_share, d[4], d[5], 100.0 * d[5] / looked, d[6], 100.0 * d[6] / looked, d[7],
                    sc.memory_clears));
    std::array<std::uint64_t, 4> motion = {};
    std::uint64_t motion_total = 0u;
    for (std::size_t i = 0u; i < motion.size(); ++i) {
      motion[i] = g_fill_motion[i].exchange(0u, std::memory_order_relaxed);
      motion_total += motion[i];
    }
    const double motion_scale = motion_total != 0u ? 100.0 / static_cast<double>(motion_total) : 0.0;
    const std::pair<float, float> range = ReflectionDenoiseMotionRange();
    TestLog(std::format("reflections: motion of static surfaces (memory fill pixels, SSR pass pixels per frame): under "
                        "0.25 {:.1f}%, 0.25-1 {:.1f}%, 1-4 {:.1f}%, 4 and more {:.1f}% ({} pixels); filter rule {}, "
                        "rule 5 range {:.2f}-{:.2f}",
                        motion_scale * static_cast<double>(motion[0]), motion_scale * static_cast<double>(motion[1]),
                        motion_scale * static_cast<double>(motion[2]), motion_scale * static_cast<double>(motion[3]),
                        motion_total, ReflectionDenoiseRule(), range.first, range.second));
  }
  if (ReflectionGhostsEnabled()) {
    std::uint32_t ghosts_last = 0u;
    if (sc.memory_stats_readback.mapped != nullptr) {
      std::memcpy(&ghosts_last, static_cast<const std::uint8_t*>(sc.memory_stats_readback.mapped) + 32u, 4u);
    }
    TestLog(std::format("reflections: ghost scenery {}: {} ghosts in the last frame (free instance slots {}), dropped meshes "
                    "waiting {} ({:.1f} MB), destroyed after the wait {}; per fill: ghosts min {} max {}, placed + "
                    "ghost objects fell by over a quarter in {} of {} fills, largest eviction batch {}, largest change of "
                    "placed + ghost objects between two fills {}; copies of on-screen objects ended {} (most in "
                    "one fill {}), new entries {} (most in one fill {}), largest move of a stored origin between "
                    "two fills {:.2f} mm (over 1 mm in {} fills){}",
                    sc.ghost_clear_pipeline != VK_NULL_HANDLE ? "on" : "off (no pipelines)", ghosts_last,
                    kInstanceCapacity - std::min<std::uint32_t>(st.last_instances, kInstanceCapacity), sc.retiring.size(),
                    static_cast<double>(sc.retiring_structure_bytes + sc.retiring_index_bytes) / 1048576.0,
                    sc.retired_destroyed, ghost_stats.ghost_min, ghost_stats.ghost_max, ghost_stats.scene_drops,
                    ghost_stats.ghost_samples, ghost_stats.evict_batch_max, ghost_stats.scene_change_max,
                    ghost_stats.dups, ghost_stats.dups_max, ghost_stats.claims, ghost_stats.claims_max,
                    ghost_stats.shift_max_um / 1000.0, ghost_stats.shift_fills_1mm,
                    ghost_review_text));
    sc.retired_destroyed = 0u;
  }
  {
    // One-frame pop finder (CheckPop): per 5 s.
    const auto& p = sc.pops;
    const double traced = std::max(1.0, static_cast<double>(p.traced));
    const auto share = [traced](std::uint64_t n) { return 100.0 * static_cast<double>(n) / traced; };
    const std::uint64_t offview_world = g_offview_world_draws.exchange(0u, std::memory_order_relaxed);
    const std::uint64_t offview_other = g_offview_other_draws.exchange(0u, std::memory_order_relaxed);
    const std::uint64_t offview_key = g_offview_last_key.load(std::memory_order_relaxed);
    TestLog(std::format("reflections: frame check: {} SSR passes read ({} not read, {} without a traced pixel), {} "
                    "compared with both neighbours ({} not: an F7 shot or F10 step); one-frame pops {} (in the "
                    "reflecting pixels {}, {} logged); largest one-frame change that came back: reflecting pixels "
                    "{:.1f}% (tile row {} col "
                    "{}), brightness {:.1f}% (tile row {} col {}); first ray: screen {:.1f}%, borrowed {:.1f}%, "
                    "memory {:.1f}%, object colour {:.1f}%, aimed cubemap {:.1f}%, hit without colour {:.1f}%, "
                    "nothing within reach {:.1f}%; hit a ghost {:.1f}% (within 2 cm of the start {}); ended on a "
                    "character {:.2f}%, traced again past a character {:.2f}%; stepped through a see-through hit "
                    "{:.2f}%, highlight held to the cap {:.2f}%, time budget step {}; remembered objects left out "
                    "by the ghost budget ({}) {:.0f} per pass; surface colour {:.1f}% of first rays, surface colours "
                    "written {:.0f} per pass, fill camera rays without a hit {:.0f} per pass, objects waiting to be "
                    "remembered (seen in fewer than {} fills) {:.0f} per pass; sky and distance map {:.1f}% of first "
                    "rays; draws into other depth targets (left out, e.g. shadow maps) per pass: world {:.0f} (last "
                    "target {}x{}), other {:.0f}; remembered objects out of reach ({:.0f} m) {:.0f} per pass, cost-driven "
                    "ghost budget {} (target {:.0f} ms), mission loads {}; same-spot copies (remembered objects with the "
                    "origin and box of another: LOD copies?) of a placed object {:.0f} per pass, of a remembered object "
                    "placed later {:.0f} per pass, left out: {}; game buffers tracked {}, destroyed {}",
                    p.frames, p.missing, p.untraced, p.checked, p.skipped, p.pops, p.alpha_pops, p.lines,
                    100.0 * p.alpha_max,
                    p.alpha_tile / 4u, p.alpha_tile % 4u, 100.0 * p.bright_max, p.bright_tile / 4u,
                    p.bright_tile % 4u, share(p.outcome[0]), share(p.outcome[1]), share(p.outcome[2]),
                    share(p.object_coloured), share(p.outcome[3]), share(p.outcome[4]), share(p.outcome[5]),
                    share(p.ghost_hits), p.near_hits, share(p.moving_hits), share(p.retraced), share(p.holes),
                    share(p.capped), ReflectionBudgetLevel(), g_ghost_budget_effective.load(std::memory_order_relaxed),
                    p.frames != 0u ? static_cast<double>(p.budget_out) / static_cast<double>(p.frames) : 0.0,
                    share(p.surface_coloured),
                    p.frames != 0u ? static_cast<double>(p.surface_written) / static_cast<double>(p.frames) : 0.0,
                    p.frames != 0u ? static_cast<double>(p.surface_missed) / static_cast<double>(p.frames) : 0.0,
                    ReflectionGhostMinStable(),
                    p.frames != 0u ? static_cast<double>(p.ghosts_waiting) / static_cast<double>(p.frames) : 0.0,
                    share(p.map_coloured),
                    p.frames != 0u ? static_cast<double>(offview_world) / static_cast<double>(p.frames) : 0.0,
                    static_cast<std::uint32_t>(offview_key >> 32u), static_cast<std::uint32_t>(offview_key & 0xFFFFFFFFu),
                    p.frames != 0u ? static_cast<double>(offview_other) / static_cast<double>(p.frames) : 0.0,
                    ReflectionGhostReach(),
                    p.frames != 0u ? static_cast<double>(p.out_of_reach) / static_cast<double>(p.frames) : 0.0,
                    g_ghost_budget_dynamic.load(std::memory_order_relaxed) >= kGhostCells
                        ? std::string("none")
                        : std::to_string(g_ghost_budget_dynamic.load(std::memory_order_relaxed)),
                    [] {
                      float value = 0.f;
                      (void)ReadConfig("RtPocGhostCostMs", value);
                      return static_cast<double>(value);
                    }(),
                    g_mission_loads.exchange(0u, std::memory_order_relaxed),
                    p.frames != 0u ? static_cast<double>(p.copies_placed) / static_cast<double>(p.frames) : 0.0,
                    p.frames != 0u ? static_cast<double>(p.copies_older) / static_cast<double>(p.frames) : 0.0,
                    ReflectionGhostCopiesOut() ? "yes" : "no",
                    GameBufferCount(),
                    g_buffers_destroyed.exchange(0u, std::memory_order_relaxed)));
    // The ghost append's wide check (Dec 4 2026 night; the author's AO "big shadow going right through it vertically").
    TestLog(std::format(
        "reflections: wide check ({}): remembered copies a few cm off an object on screen (stored with a camera that "
        "was a little off, e.g. while walking) tied to it instead of shown as a second copy: {} (largest gap {:.1f} "
        "cm); remembered objects shown within 50 cm of a placed one of their mesh turned the same way (a copy further "
        "off, or a real neighbour): {:.1f} per pass",
        ReflectionGhostWide() ? "on" : "off (test file wide=0)", p.wide_tied,
        static_cast<double>(p.wide_gap_max_mm) * 0.1,
        p.frames != 0u ? static_cast<double>(p.wide_left) / static_cast<double>(p.frames) : 0.0));
    sc.pops = {};
    TestLog(batch_text);
    sc.destroyed_buffer_meshes = 0u;
  }
  {
    const std::uint32_t used = g_game_resets_used.exchange(0u, std::memory_order_relaxed);
    const std::uint32_t ignored = g_game_resets_ignored.exchange(0u, std::memory_order_relaxed);
    const std::uint32_t unknown = g_game_resets_unknown.exchange(0u, std::memory_order_relaxed);
    const std::uint32_t move_max = g_game_reset_move_max_um.exchange(0u, std::memory_order_relaxed);
    const std::uint32_t turn_max = g_game_reset_turn_max_mdeg.exchange(0u, std::memory_order_relaxed);
    const std::uint32_t late = g_game_resets_late.exchange(0u, std::memory_order_relaxed);
    if (used != 0u || ignored != 0u || unknown != 0u || late != 0u) {
      TestLog(std::format("reflections: the game dropped its reflection history in {} frames: the RT denoiser restarted "
                      "at {} (the game's camera jumped), kept its history at {} (no jump), also restarted at {} (camera motion "
                      "unknown); at those frames the game's camera moved at most {:.1f} cm and turned at most "
                      "{:.2f} deg; restarted one or two frames later, when the jump was confirmed, {} times (late "
                      "restart {})",
                      used + ignored + unknown, used, ignored, unknown, move_max / 10000.0, turn_max / 1000.0, late,
                      ReflectionLateCutReset() ? "on" : "off"));
    }
    const std::uint32_t boosts = g_cut_boosts.exchange(0u, std::memory_order_relaxed);
    const std::uint32_t boost_held = sc.boost_held;
    sc.boost_held = 0u;
    if (boosts != 0u || boost_held != 0u || !g_cut_boost_live.load(std::memory_order_relaxed)) {
      TestLog(std::format("reflections: camera switches (held camera jumps) {}: the next {} fills could build up to {} "
                          "new meshes each instead of {} (cutboost {}); boosted fills held to {} by a slow frame "
                          "(over {} ms): {}",
                          boosts, kCutBoostFills, kMaxBuildsPerFill * 5u, kMaxBuildsPerFill,
                          g_cut_boost_live.load(std::memory_order_relaxed) ? "on" : "off", kMaxBuildsPerFill,
                          kSlowFillGapMs, boost_held));
    }
    std::uint32_t kinds[7] = {};
    std::uint32_t checked = 0u;
    for (int i = 0; i < 7; ++i) {
      kinds[i] = g_camera_check_kinds[i].exchange(0u, std::memory_order_relaxed);
      checked += kinds[i];
    }
    const std::uint32_t check_move = g_camera_check_move_max.exchange(0u, std::memory_order_relaxed);
    const std::uint32_t check_turn = g_camera_check_turn_max.exchange(0u, std::memory_order_relaxed);
    const std::uint32_t check_run = g_camera_check_run_max.exchange(0u, std::memory_order_relaxed);
    if (checked != 0u) {
      TestLog(std::format("reflections: camera check: {} frames; the matched snapshot was this frame's camera (within "
                      "0.3 mm / 0.002 deg of the chained one) in {}, off by about one frame's motion in {} (another "
                      "frame's camera) and off otherwise in {} (largest {:.2f} cm, {:.3f} deg); jumps (cuts, the "
                      "snapshot was used) {}; no match {}; longest run of chained frames {}; re-synced to the "
                      "snapshots {} times (the game moved the camera without saying so); far snapshots of another "
                      "view the game drew beside this camera {} (ignored: not a jump)",
                      checked, kinds[0], kinds[1], kinds[2], check_move / 100.0, check_turn / 1000.0, kinds[3],
                      kinds[4], check_run, kinds[5], kinds[6]));
    }
  }
}

// ---- ReShade events ---------------------------------------------------------------------------
// Cubemap probe (RtPoc=4): each pipeline's creation layout, and the IBL structs' offsets in pixel shaders.
void ProbeOnInitPipeline(reshade::api::pipeline_layout layout, std::uint32_t subobject_count,
                         const reshade::api::pipeline_subobject* subobjects, reshade::api::pipeline pipeline) {
  try {
    {
      auto& t = Probe();
      const std::lock_guard lock(t.mutex);
      if (t.pipeline_layouts.size() >= 65536u) t.pipeline_layouts.clear();
      t.pipeline_layouts[pipeline.handle] = layout.handle;
    }
    for (std::uint32_t i = 0u; i < subobject_count && subobjects != nullptr; ++i) {
      const auto& sub = subobjects[i];
      if (sub.type != reshade::api::pipeline_subobject_type::pixel_shader || sub.data == nullptr || sub.count == 0u) {
        continue;
      }
      const auto& desc = static_cast<const reshade::api::shader_desc*>(sub.data)[0];
      ProbeCheckIblSpirv(desc.code, desc.code_size, pipeline.handle);
    }
  } catch (...) {
  }
}

void OnInitPipeline(reshade::api::device*, reshade::api::pipeline_layout layout, std::uint32_t subobject_count,
                    const reshade::api::pipeline_subobject* subobjects, reshade::api::pipeline pipeline) {
  if (ReflectionsWanted()) ProbeOnInitPipeline(layout, subobject_count, subobjects, pipeline);
  try {
    // Output state first (blend and depth-stencil subobjects), then the vertex shader.
    std::uint8_t state = 0u;
    LeafTest leaf;  // see-through leaves (Dec 8 2026): the pixel shader's cut-out test
    const reshade::api::input_element* elements = nullptr;
    std::uint32_t element_count = 0u;
    for (std::uint32_t i = 0u; i < subobject_count; ++i) {
      const auto& sub = subobjects[i];
      if (sub.data == nullptr || sub.count == 0u) continue;
      if (sub.type == reshade::api::pipeline_subobject_type::input_layout) {
        elements = static_cast<const reshade::api::input_element*>(sub.data);
        element_count = sub.count;
      } else if (sub.type == reshade::api::pipeline_subobject_type::blend_state) {
        const auto& blend = static_cast<const reshade::api::blend_desc*>(sub.data)[0];
        if (blend.blend_enable[0]) state |= kStateBlend;
      } else if (sub.type == reshade::api::pipeline_subobject_type::depth_stencil_state) {
        const auto& depth = static_cast<const reshade::api::depth_stencil_desc*>(sub.data)[0];
        state |= kStateKnown;
        if (!depth.depth_enable || !depth.depth_write_mask) state |= kStateNoDepthWrite;
        if (depth.depth_enable && depth.depth_func == reshade::api::compare_op::equal) state |= kStateDepthEqual;
      } else if (sub.type == reshade::api::pipeline_subobject_type::pixel_shader) {
        const auto& ps = static_cast<const reshade::api::shader_desc*>(sub.data)[0];
        if (SpirvDiscards(ps.code, ps.code_size)) {
          state |= kStateAlphaTest;
          if (LeavesWanted()) leaf = ParseLeafTest(ps.code, ps.code_size);
        }
      }
    }
    for (std::uint32_t i = 0u; i < subobject_count; ++i) {
      const auto& sub = subobjects[i];
      if (sub.type != reshade::api::pipeline_subobject_type::vertex_shader || sub.data == nullptr || sub.count == 0u) {
        continue;
      }
      const auto& desc = static_cast<const reshade::api::shader_desc*>(sub.data)[0];
      PipelineInfo info = ParseVertexShader(desc.code, desc.code_size);
      if ((info.flags & kWorld) == 0u) return;  // Dec 7 2026 (precompile work): hash only the pipelines kept
      if (desc.code != nullptr && desc.code_size != 0u) {
        info.vs_hash = renodx::utils::hash::ComputeCRC32(static_cast<const std::uint8_t*>(desc.code), desc.code_size);
      }
      info.state = state;
      if ((state & kStateKnown) == 0u) g_state_unknown.fetch_add(1u, std::memory_order_relaxed);
      if ((state & kStateBlend) != 0u) g_state_blend.fetch_add(1u, std::memory_order_relaxed);
      if ((state & kStateNoDepthWrite) != 0u) g_state_no_depth_write.fetch_add(1u, std::memory_order_relaxed);
      if ((state & kStateDepthEqual) != 0u) g_state_equal.fetch_add(1u, std::memory_order_relaxed);
      if (SeeThrough(state)) g_state_see_through.fetch_add(1u, std::memory_order_relaxed);
      if ((state & kStateAlphaTest) != 0u) g_state_alpha_test.fetch_add(1u, std::memory_order_relaxed);
      if (info.stride == 0u) {
        if (g_unparsed_world.fetch_add(1u, std::memory_order_relaxed) < 3u) {
          Log(std::format("world pipeline 0x{:X}: vertex stride not found in its SPIR-V", pipeline.handle));
        }
        return;
      }
      g_world_pipelines.fetch_add(1u, std::memory_order_relaxed);
      if ((info.flags & kCloth) != 0u) g_cloth_pipelines.fetch_add(1u, std::memory_order_relaxed);
      if ((state & kStateAlphaTest) != 0u && LeavesWanted()) {
        ApplyLeafTest(&info, leaf, desc.code, desc.code_size, elements, element_count);
      }
      const std::unique_lock lock(g_pipe_mutex);
      g_pipes[pipeline.handle] = info;
      return;
    }
  } catch (...) {
  }
}

void OnDestroyPipeline(reshade::api::device*, reshade::api::pipeline pipeline) {
  if (ReflectionsWanted()) {
    try {
      auto& t = Probe();
      const std::lock_guard lock(t.mutex);
      t.pipeline_layouts.erase(pipeline.handle);
    } catch (...) {
    }
  }
  const std::unique_lock lock(g_pipe_mutex);
  g_pipes.erase(pipeline.handle);
}

void OnResetCommandList(reshade::api::command_list* cmd_list) {
  const std::uint64_t buffer = cmd_list->get_native();
  auto& s = StateFor(buffer);
  FlushThreadCpu(s);
  s.Reset(buffer);
  if (!ReflectionsWanted()) return;
  try {
    s.list = ListFor(buffer);
    s.list->records.clear();
    s.list->secondaries.clear();
    s.list->cubemaps.clear();
    const std::lock_guard lock(g_ssr_cbs_mutex);
    g_ssr_cbs.erase(buffer);
    g_ao_param_cbs.erase(buffer);  // RTAO
  } catch (...) {
  }
}

// The game freed a command buffer (Dec 5 2026 code review): its draw list and slots are dropped. They used to stay
// for the whole session, one per command buffer the game ever made.
void OnDestroyCommandList(reshade::api::command_list* cmd_list) {
  if (cmd_list == nullptr) return;
  try {
    const std::uint64_t buffer = cmd_list->get_native();
    {
      const std::lock_guard lock(g_cb_mutex);
      g_cb_lists.erase(buffer);
    }
    const std::lock_guard lock(g_ssr_cbs_mutex);
    g_ssr_cbs.erase(buffer);
    g_ao_param_cbs.erase(buffer);  // RTAO
  } catch (...) {
  }
}

void OnExecuteSecondary(reshade::api::command_list* cmd_list, reshade::api::command_list* secondary) {
  if (cmd_list == nullptr || secondary == nullptr) return;
  try {
    const std::uint64_t primary = cmd_list->get_native();
    const std::uint64_t depth_key = StateFor(primary).depth_key;
    auto list = ListFor(primary);
    list->secondaries.emplace_back(secondary->get_native(), depth_key);
    g_secondaries_seen.fetch_add(1u, std::memory_order_relaxed);
  } catch (...) {
  }
}

void OnBindPipeline(reshade::api::command_list* cmd_list, reshade::api::pipeline_stage stages,
                    reshade::api::pipeline pipeline) {
  if (static_cast<std::uint32_t>(stages & reshade::api::pipeline_stage::all_graphics) == 0u) return;
  auto& s = StateFor(cmd_list->get_native());
  s.graphics_pipeline = pipeline.handle;  // cubemap probe
  const std::shared_lock lock(g_pipe_mutex);
  const auto found = g_pipes.find(pipeline.handle);
  s.pipe = found != g_pipes.end() ? found->second : PipelineInfo{};
}

// See-through leaves (Dec 8 2026; registered with LeavesWanted): the leaves' UV streams.
void OnBindVertexBuffers(reshade::api::command_list* cmd_list, std::uint32_t first, std::uint32_t count,
                         const reshade::api::resource* buffers, const std::uint64_t* offsets,
                         const std::uint32_t* strides) {
  if (buffers == nullptr) return;
  auto& s = StateFor(cmd_list->get_native());
  for (std::uint32_t i = 0u; i < count; ++i) {
    const std::uint32_t b = first + i;
    if (b >= s.vertex_buffers.size()) break;
    s.vertex_buffers[b] = buffers[i].handle;
    s.vertex_offsets[b] = offsets != nullptr ? offsets[i] : 0u;
    s.vertex_strides[b] = strides != nullptr ? strides[i] : 0u;
  }
}

void OnBindIndexBuffer(reshade::api::command_list* cmd_list, reshade::api::resource buffer, std::uint64_t offset,
                       std::uint32_t index_size) {
  auto& s = StateFor(cmd_list->get_native());
  s.index_buffer = buffer.handle;
  s.index_offset = offset;
  s.index_size = index_size;
}

void OnBeginRenderPass(reshade::api::command_list* cmd_list, std::uint32_t count,
                       const reshade::api::render_pass_render_target_desc* rts,
                       const reshade::api::render_pass_depth_stencil_desc* ds) {
  auto& s = StateFor(cmd_list->get_native());
  s.depth_key = 0u;
  s.mv_pass = false;
  auto* device = cmd_list->get_device();
  if (device == nullptr) return;
  if (ds != nullptr && ds->view.handle != 0u) {
    const auto resource = device->get_resource_from_view(ds->view);
    if (resource.handle != 0u) {
      const auto desc = device->get_resource_desc(resource);
      s.depth_key = (static_cast<std::uint64_t>(desc.texture.width) << 32u) | desc.texture.height;
    }
  }
  // RTAO probe 4 (Dec 2, log only): does this render pass draw into the game's motion vectors?
  if (g_mv_image.load(std::memory_order_relaxed) == 0u || rts == nullptr || count == 0u || !ReflectionsWanted()) return;
  try {
    for (std::uint32_t i = 0u; i < count; ++i) {
      if (rts[i].view.handle == 0u) continue;
      const std::uint64_t image = device->get_resource_from_view(rts[i].view).handle;
      if (image == 0u
          || std::none_of(g_mv_images.begin(), g_mv_images.end(),
                          [image](const std::atomic<std::uint64_t>& known) { return known.load(std::memory_order_relaxed) == image; })) {
        continue;
      }
      if (!s.list) s.list = ListFor(s.command_buffer);
      s.mv_pass = true;
      s.mv_main_depth = s.depth_key != 0u && s.depth_key == g_taa_key.load(std::memory_order_relaxed);
      s.mv_records_at_begin = s.list->records.size();
      s.mv_secondaries_at_begin = s.list->secondaries.size();
      break;
    }
  } catch (...) {
  }
}

void OnEndRenderPass(reshade::api::command_list* cmd_list) {
  auto& s = StateFor(cmd_list->get_native());
  s.depth_key = 0u;
  if (!s.mv_pass) return;
  // RTAO probe 4: the motion-vector pass ended; its world draws (its secondaries' included) and command buffer
  // wait for the submit.
  s.mv_pass = false;
  try {
    MvProbeRecord record;
    record.command_buffer = s.command_buffer;
    record.main_depth = s.mv_main_depth;
    if (s.list) {
      const std::size_t records = s.list->records.size();
      record.world_draws = records > s.mv_records_at_begin ? records - s.mv_records_at_begin : 0u;
      for (std::size_t i = s.mv_secondaries_at_begin; i < s.list->secondaries.size(); ++i) {
        record.world_draws += ListFor(s.list->secondaries[i].first)->records.size();
      }
    }
    const std::lock_guard lock(g_ao_probe_mutex);
    if (g_mv_recorded.size() >= 256u) g_mv_recorded.erase(g_mv_recorded.begin());
    g_mv_recorded.push_back(record);
  } catch (...) {
  }
}

// RtPoc=4: only the main view's draws are kept (the depth target, or in a secondary command
// buffer the viewport, must be the TAA input's size; unknown sizes are kept).
[[nodiscard]] bool OutsideMainView(const ThreadState& s) {
  const std::uint64_t key = s.depth_key != 0u ? s.depth_key : s.viewport_key;
  const std::uint64_t main_view = g_taa_key.load(std::memory_order_relaxed);
  return key != 0u && main_view != 0u && key != main_view;
}

// Off-screen work (Dec 1): counts the draws the capture leaves out because they go to another depth
// target (shadow maps and the like), world draws apart, for the 5-s log line. Counting only.
void NoteOffViewDraw(const ThreadState& s, bool world, std::uint64_t count) {
  if (world) {
    g_offview_world_draws.fetch_add(count, std::memory_order_relaxed);
    g_offview_last_key.store(s.depth_key != 0u ? s.depth_key : s.viewport_key, std::memory_order_relaxed);
  } else {
    g_offview_other_draws.fetch_add(count, std::memory_order_relaxed);
  }
}

bool OnDrawIndexed(reshade::api::command_list* cmd_list, std::uint32_t index_count, std::uint32_t,
                   std::uint32_t first_index, std::int32_t vertex_offset, std::uint32_t first_instance) {
  auto& s = StateFor(cmd_list->get_native());
  if ((s.pipe.flags & kWorld) == 0u) {
    if (ReflectionsWanted() && OutsideMainView(s)) NoteOffViewDraw(s, false, 1u);
    return false;
  }
  const bool reflections = ReflectionsWanted();
  if (reflections) {
    if (OutsideMainView(s)) {
      NoteOffViewDraw(s, true, 1u);
      return false;
    }
  } else {
    g_world_draws_this_frame.fetch_add(1u, std::memory_order_relaxed);
  }
  if (!g_recording.load(std::memory_order_relaxed)) return false;
  const std::int64_t start = NowUs();
  try {
    if (!reflections) g_counters.direct.fetch_add(1u, std::memory_order_relaxed);
    Indices ix;
    EntryLocation where;
    const std::uint64_t device = DeviceOf(cmd_list);
    if (ReadEntry(device, s, first_instance, &ix, &where)) {
      AddRecord(device, s, ix, where, index_count, first_index, vertex_offset, false);
    }
  } catch (...) {
  }
  s.cpu_us += static_cast<std::uint64_t>(NowUs() - start);
  return false;
}

bool OnDrawOrDispatchIndirect(reshade::api::command_list* cmd_list, reshade::api::indirect_command type,
                              reshade::api::resource buffer, std::uint64_t offset, std::uint32_t draw_count,
                              std::uint32_t stride) {
  if (type != reshade::api::indirect_command::draw_indexed) return false;
  auto& s = StateFor(cmd_list->get_native());
  if ((s.pipe.flags & kWorld) == 0u) {
    if (ReflectionsWanted() && OutsideMainView(s)) NoteOffViewDraw(s, false, draw_count);
    return false;
  }
  const bool reflections = ReflectionsWanted();
  if (reflections) {
    if (OutsideMainView(s)) {
      NoteOffViewDraw(s, true, draw_count);
      return false;
    }
  } else {
    g_world_draws_this_frame.fetch_add(draw_count, std::memory_order_relaxed);
  }
  if (!g_recording.load(std::memory_order_relaxed)) return false;
  const std::int64_t start = NowUs();
  try {
    if (!reflections) {
      g_counters.indirect_calls.fetch_add(1u, std::memory_order_relaxed);
      g_counters.indirect_meshes.fetch_add(draw_count, std::memory_order_relaxed);
    }
    if (draw_count != 0u && draw_count <= 1024u) {
      const std::uint32_t step = stride != 0u ? stride : static_cast<std::uint32_t>(sizeof(VkDrawIndexedIndirectCommand));
      const std::uint64_t bytes = static_cast<std::uint64_t>(draw_count - 1u) * step + sizeof(VkDrawIndexedIndirectCommand);
      thread_local std::vector<std::uint8_t> args;
      args.resize(static_cast<std::size_t>(bytes));
      embedded::MappedBufferReadDiagnostics diagnostics = {};
      const std::uint64_t device = DeviceOf(cmd_list);
      if (!embedded::ReadPersistentlyMappedBufferRange(device, buffer.handle, offset, bytes, args.data(), &diagnostics)) {
        RT_POC_FAIL(kArgsRead, std::format("args buffer 0x{:X} +{}: {}", buffer.handle, offset,
                                           embedded::MappedBufferReadDetailName(diagnostics.detail)));
      } else {
        for (std::uint32_t k = 0u; k < draw_count; ++k) {
          VkDrawIndexedIndirectCommand command = {};
          std::memcpy(&command, args.data() + static_cast<std::size_t>(k) * step, sizeof(command));
          if (command.indexCount == 0u || command.instanceCount == 0u) continue;
          Indices ix;
          EntryLocation where;
          if (ReadEntry(device, s, command.firstInstance + k, &ix, &where)) {
            AddRecord(device, s, ix, where, command.indexCount, command.firstIndex, command.vertexOffset, true);
          }
        }
      }
    }
  } catch (...) {
  }
  s.cpu_us += static_cast<std::uint64_t>(NowUs() - start);
  return false;
}

void OnBindViewports(reshade::api::command_list* cmd_list, std::uint32_t first, std::uint32_t count,
                     const reshade::api::viewport* viewports) {
  if (first != 0u || count == 0u || viewports == nullptr) return;
  auto& s = StateFor(cmd_list->get_native());
  const auto width = static_cast<std::uint32_t>(std::abs(viewports[0].width) + 0.5f);
  const auto height = static_cast<std::uint32_t>(std::abs(viewports[0].height) + 0.5f);
  s.viewport_key = (static_cast<std::uint64_t>(width) << 32u) | height;
}

void OnPresent(reshade::api::command_queue* queue, reshade::api::swapchain*, const reshade::api::rect*,
               const reshade::api::rect*, std::uint32_t, const reshade::api::rect*) {
  if (ReflectionsWanted()) {
    try {
      // The test keys F8, F6 and F10 only work with "Test Label and Keys" Shown (RtPocLabel; Hidden by
      // default since Dec 3, when the RT build started shipping to players).
      const bool test_keys = ReflectionLabel();
      static bool f8_was_down = false;
      const bool f8_down = test_keys && (GetAsyncKeyState(VK_F8) & 0x8000) != 0;
      if (f8_down && !f8_was_down) {
        DWORD process = 0u;
        const HWND foreground = GetForegroundWindow();
        if (foreground != nullptr) GetWindowThreadProcessId(foreground, &process);
        if (process == GetCurrentProcessId()) {
          const int next = (ReflectionViewMode() + 1) % 3;  // split -> ray traced -> screen-space -> split
          SetReflectionViewMode(next);
          constexpr std::array<const char*, 3> kNames = {"screen-space everywhere (ray tracing off)",
                                                         "split (right half ray traced)", "ray traced everywhere"};
          Log(std::format("reflections view (F8): {}", kNames[static_cast<std::size_t>(next)]));
        }
      }
      f8_was_down = f8_down;
      // F6 probe: which instances rays may hit (static are 0x01, moving 0x02). Not F9: DGI's
      // Compare-shot key defaults to F9.
      static bool f9_was_down = false;
      const bool f9_down = test_keys && (GetAsyncKeyState(VK_F6) & 0x8000) != 0;
      if (f9_down && !f9_was_down) {
        DWORD process = 0u;
        const HWND foreground = GetForegroundWindow();
        if (foreground != nullptr) GetWindowThreadProcessId(foreground, &process);
        if (process == GetCurrentProcessId()) {
          const std::uint32_t current = g_ray_mask.load(std::memory_order_relaxed);
          const std::uint32_t next = current == 0xFFu ? 0x01u : (current == 0x01u ? 0x02u : (current == 0x02u ? 0x00u : 0xFFu));
          g_ray_mask.store(next, std::memory_order_relaxed);
          Log(std::format("reflections probe (F6): rays hit {}",
                          next == 0xFFu ? "everything" : (next == 0x01u ? "static meshes only"
                                                          : (next == 0x02u ? "moving meshes only" : "nothing"))));
        }
      }
      f9_was_down = f9_down;
      // F10 test key: the next test step (rt_poc.hpp ReflectionTestStep).
      static bool f10_was_down = false;
      const bool f10_down = test_keys && (GetAsyncKeyState(VK_F10) & 0x8000) != 0;
      if (f10_down && !f10_was_down) {
        DWORD process = 0u;
        const HWND foreground = GetForegroundWindow();
        if (foreground != nullptr) GetWindowThreadProcessId(foreground, &process);
        if (process == GetCurrentProcessId()) {
          const int next = (g_test_step.load(std::memory_order_relaxed) + 1) % kReflectionTestSteps;
          g_test_step.store(next, std::memory_order_relaxed);
          Log(std::format("reflections test (F10): step {} of {}: {}", next + 1, kReflectionTestSteps,
                          ReflectionTestStepText(next)));
        }
      }
      f10_was_down = f10_down;
      g_world_draws_this_frame.store(0u, std::memory_order_relaxed);
      const std::lock_guard lock(g_scene_mutex);
      ++g_scene.stats.frames;
      // A frame that filled nothing leaves nothing for the next fill.
      if (!g_filled_since_present) {
        g_pool.clear();
        g_pool_seq.clear();
      }
      g_filled_since_present = false;
      ++g_frame_serial;
      g_probe_frame.store(g_frame_serial, std::memory_order_relaxed);
      try {
        if (CubeProbeLogging()) ProbeOnPresentLocked();  // cubemap probe (log only)
      } catch (...) {
      }
      try {
        AoProbeOnPresentLocked();  // RTAO probe (log only)
      } catch (...) {
      }
      LogAoStats();  // RTAO
#ifdef DETROIT_TEST_TOOLS
      LogAoRayProbeLocked();  // RTAO ray probe (dgi-refl-test.txt aoprobe=x,y)
#endif
      LogShadowStats();  // RT sun shadows
      LogDiagOverview();  // test builds: support pass, RT GI history, state changes
      LogSceneStats();
    } catch (...) {
    }
    return;
  }
  try {
    const std::uint64_t world = g_world_draws_this_frame.exchange(0u, std::memory_order_relaxed);
    const std::uint64_t now = NowMs();
    const VkDevice device = g_device.load(std::memory_order_acquire);
    const std::lock_guard lock(g_capture_mutex);
    switch (g_stage) {
      case Stage::kRecording: {
        g_recording.store(false, std::memory_order_relaxed);
        std::vector<DrawRecord> records;
        {
          const std::lock_guard frame_lock(g_frame_mutex);
          records.swap(g_current);
        }
        LogRecordSummary(records.size(), static_cast<double>(g_counters.cpu_us.load()) / 1000.0);
        g_stage = Stage::kIdle;
        if (!DeviceFeaturesWanted() || !g_ray_tracing_ready.load() || device == VK_NULL_HANDLE) break;
        if (!g_depth_done) {
          Log(std::format("capture {}: no TAA prepare this frame (DLSS/FSR off?); nothing built", g_capture_count));
          break;
        }
        if (!RunCapture(device, reinterpret_cast<VkQueue>(queue->get_native()), std::move(records))) {
          // A loading frame: try again in 3 s without using up a capture.
          --g_capture_count;
          g_last_capture_ms = now - kCaptureIntervalMs + 3000u;
        }
        break;
      }
      case Stage::kPending:
        if (device != VK_NULL_HANDLE) PollCapture(device);
        break;
      case Stage::kIdle:
        if (world < 100u) break;
        if (g_first_gameplay_ms == 0u) g_first_gameplay_ms = now;
        if (g_capture_count >= kMaxCaptures || now - g_first_gameplay_ms < kFirstCaptureMs
            || (g_last_capture_ms != 0u && now - g_last_capture_ms < kCaptureIntervalMs)) {
          break;
        }
        ++g_capture_count;
        g_last_capture_ms = now;
        g_depth_done = false;
        g_counters.Reset();
        {
          const std::lock_guard frame_lock(g_frame_mutex);
          g_current.clear();
        }
        g_stage = Stage::kRecording;
        g_recording.store(true, std::memory_order_relaxed);
        break;
    }
  } catch (...) {
  }
}

}  // namespace

// ---- Public -------------------------------------------------------------------------------
int ModeAtStartup() {
  static const int mode = [] {
    float value = 0.f;
    (void)ReadConfig("RtPoc", value);
    const int rounded = static_cast<int>(value + 0.5f);
    const int test = rounded < 0 ? 0 : (rounded > 4 ? 4 : rounded);
    if (test != 0) return test;
    // The in-game menu's and the launcher's switch ("Ray-Traced Reflections", experimental): the
    // reflections mode. Read once: ray tracing needs device features asked for at device creation.
    float user = 0.f;
    (void)ReadConfig("RayTracing", user);
    return user >= 0.5f ? 4 : 0;
  }();
  return mode;
}

bool ReflectionsStartedByTestKey() {
  static const bool test = [] {
    float value = 0.f;
    (void)ReadConfig("RtPoc", value);
    return value >= 0.5f;
  }();
  return test;
}

bool ReflectionDeviceReady() { return g_ray_tracing_ready.load(std::memory_order_acquire); }

bool EnabledAtStartup() { return ModeAtStartup() != 0; }
bool DeviceFeaturesWanted() {
  const int mode = ModeAtStartup();
  return mode == 1 || mode == 3 || mode == 4;
}
bool RecordsWanted() { return ModeAtStartup() >= 2; }
bool ReflectionsWanted() { return ModeAtStartup() == 4; }

void NoteTraceTime(double ms) {
  if (!ReflectionsWanted() || !(ms >= 0.0) || ms > 10000.0) return;
  const std::lock_guard lock(g_trace_mutex);
  g_trace_sum_ms += ms;
  g_trace_max_ms = std::max(g_trace_max_ms, ms);
  ++g_trace_count;
  if (ms >= 30.0) ++g_trace_slow;
  g_live_average_ms = g_live_average_ms > 0.0 ? g_live_average_ms * 0.95 + ms * 0.05 : ms;
  const std::uint64_t now = NowMs();
  if (now - g_live_window_start_ms >= 2000u) {
    g_live_previous_peak_ms = g_live_window_peak_ms;
    g_live_window_peak_ms = 0.0;
    g_live_window_start_ms = now;
  }
  g_live_window_peak_ms = std::max(g_live_window_peak_ms, ms);
  if (ms >= 30.0) ++g_live_slow_since_change;
  // Time budget (source check, Dec 1: URTI's refl_ms, "checked every frame on the median of the last 9
  // frames"; one step when over the target by 25 %, back below 65 %, every 30 frames). RtPocBudgetMs,
  // 0 = off (default: the steps change what reflections show). Not during an F7 set.
  static const double budget = [] {
    float value = 0.f;
    (void)ReadConfig("RtPocBudgetMs", value);
    return std::clamp(static_cast<double>(value), 0.0, 100.0);
  }();
  if (budget > 0.0 && ReflectionPassView() != 0 && g_shot_label.load(std::memory_order_relaxed) == 0) {
    g_budget_ring[g_budget_samples % g_budget_ring.size()] = ms;
    ++g_budget_samples;
    if (g_budget_samples >= g_budget_ring.size() && g_budget_samples % 30u == 0u) {
      auto sorted = g_budget_ring;
      std::nth_element(sorted.begin(), sorted.begin() + 4, sorted.end());
      const double median = sorted[4];
      int level = g_budget_level.load(std::memory_order_relaxed);
      if (median > budget * 1.25) {
        level = std::min(level + 1, 3);
      } else if (median < budget * 0.65) {
        level = std::max(level - 1, 0);
      }
      g_budget_level.store(level, std::memory_order_relaxed);
    }
  }
  // Cost-driven ghost budget (URTI v67, see g_ghost_budget_dynamic): every 30 measured frames, -15 % when
  // the mean is over the target by 10 % (from the ghosts actually appended, so it bites at once), +8 %
  // (at least 50) when under 75 % of it. RtPocGhostCostMs (default 0 = off since the cost-limit test; 12
  // before). Not during an F7 set.
  static const double cost_target = [] {
    float value = 0.f;
    (void)ReadConfig("RtPocGhostCostMs", value);
    return std::clamp(static_cast<double>(value), 0.0, 100.0);
  }();
  if (cost_target > 0.0 && ReflectionPassView() != 0 && g_shot_label.load(std::memory_order_relaxed) == 0) {
    g_cost_sum_ms += ms;
    if (++g_cost_samples >= 30u) {
      const double mean = g_cost_sum_ms / static_cast<double>(g_cost_samples);
      g_cost_sum_ms = 0.0;
      g_cost_samples = 0u;
      std::uint32_t budget = g_ghost_budget_dynamic.load(std::memory_order_relaxed);
      if (mean > cost_target * 1.1) {
        const std::uint32_t from =
            std::min(budget, std::max(g_ghosts_last.load(std::memory_order_relaxed), kGhostBudgetMin));
        budget = std::max(kGhostBudgetMin, static_cast<std::uint32_t>(static_cast<double>(from) * 0.85));
      } else if (mean < cost_target * 0.75 && budget < kGhostCells) {
        budget = std::min(kGhostCells, std::max(budget + 50u, static_cast<std::uint32_t>(static_cast<double>(budget) * 1.08)));
      }
      g_ghost_budget_dynamic.store(budget, std::memory_order_relaxed);
    }
  }
  const int label = g_shot_label.load(std::memory_order_relaxed);
  if (label != g_shot_label_seen) {
    g_shot_label_seen = label;
    g_shot_skip = kShotTimingSkip;
  }
  if (label >= 1 && label <= kShotTimingSlots) {
    if (g_shot_skip > 0u) {
      --g_shot_skip;
    } else {
      g_shot_sum_ms[static_cast<std::size_t>(label - 1)] += ms;
      ++g_shot_samples[static_cast<std::size_t>(label - 1)];
    }
  }
}

void SetShotTimingLabel(int label) {
  if (label == 1) {
    const std::lock_guard lock(g_trace_mutex);
    g_shot_sum_ms.fill(0.0);
    g_shot_samples.fill(0u);
  }
  g_shot_label.store(std::clamp(label, 0, kShotTimingSlots), std::memory_order_relaxed);
}

void TakeShotTimings(double* average_ms, std::uint32_t* samples, int count) {
  const std::lock_guard lock(g_trace_mutex);
  for (int i = 0; i < count; ++i) {
    const bool known = i < kShotTimingSlots && g_shot_samples[static_cast<std::size_t>(i)] != 0u;
    samples[i] = i < kShotTimingSlots ? g_shot_samples[static_cast<std::size_t>(i)] : 0u;
    average_ms[i] = known ? g_shot_sum_ms[static_cast<std::size_t>(i)] / static_cast<double>(samples[i]) : -1.0;
  }
}

void SetReflectionViewMode(int mode) {
  (void)ReflectionViewMode();  // the start value (RtPocView) is read first, so it never overrides this
  g_view_mode.store(std::clamp(mode, 0, 2), std::memory_order_relaxed);
  const std::lock_guard lock(g_trace_mutex);
  g_live_slow_since_change = 0u;
}

std::uint32_t ReflectionRayMask() { return g_ray_mask.load(std::memory_order_relaxed); }

LiveTraceInfo LiveTrace() {
  const std::lock_guard lock(g_trace_mutex);
  LiveTraceInfo info;
  info.average_ms = g_live_average_ms;
  info.peak_ms = std::max(g_live_window_peak_ms, g_live_previous_peak_ms);
  info.slow_frames = g_live_slow_since_change;
  return info;
}

int ReflectionViewMode() {
  int mode = g_view_mode.load(std::memory_order_relaxed);
  if (mode < 0) {
    float value = 2.f;  // ray traced (the in-game menu's default; tests set RtPocView)
    (void)ReadConfig("RtPocView", value);
    mode = std::clamp(static_cast<int>(value + 0.5f), 0, 2);
    int expected = -1;
    if (!g_view_mode.compare_exchange_strong(expected, mode)) mode = expected;
  }
  return mode;
}

int ReflectionSplitPercent() {
  static const int split = [] {
    float value = 0.f;
    (void)ReadConfig("RtPocSplit", value);
    return std::clamp(static_cast<int>(value + 0.5f), 0, 100);
  }();
  return split;
}

// ---- The RT reflection pass's own settings and switches ------------------------------------
namespace {
std::atomic<bool> g_effects_on{true};       // ModEffects (addon.cpp SyncSssrSettings)
std::atomic<bool> g_denoise_live{true};     // false while the F7 why map is taken
std::atomic<int> g_pass_debug_view{0};      // live only (the F7 why map)

float ReadPresetValue(const char* key, float fallback) {
  float value = fallback;
  (void)ReadConfig(key, value);
  return value;
}

// The options the in-game menu can change while playing (SetReflectionOption): the ini value at the
// first use, then whatever the menu sets.
constexpr float kOptionUnset = -1.0e30f;
std::atomic<float> g_options[static_cast<int>(ReflectionOption::kCount)] = {
    kOptionUnset, kOptionUnset, kOptionUnset, kOptionUnset, kOptionUnset, kOptionUnset};
std::atomic<int> g_label{-1};  // the test label: -1 not read yet, 0 hidden, 1 shown

float LiveOption(ReflectionOption option, const char* key, float fallback) {
  auto& slot = g_options[static_cast<int>(option)];
  float value = slot.load(std::memory_order_relaxed);
  if (!(value > -1.0e29f)) {
    value = ReadPresetValue(key, fallback);
    slot.store(value, std::memory_order_relaxed);
  }
  return value;
}
}  // namespace

void SetEffectsOn(bool on) { g_effects_on.store(on, std::memory_order_relaxed); }

int ReflectionPassView() {
  if (!ReflectionsWanted() || !g_effects_on.load(std::memory_order_relaxed)) return 0;
  return ReflectionViewMode();
}

bool RtSupportPassWanted() {
  if (!ReflectionsWanted() || !g_effects_on.load(std::memory_order_relaxed) || ReflectionViewMode() != 0) return false;
  namespace xegtao = renodx::games::detroitbecomehuman::dlss::xegtao;
  return GiEnabled() || ShadowsEnabled() || xegtao::g_method.load(std::memory_order_relaxed) == 3;
}

int ReflectionRays() {
  return std::clamp(static_cast<int>(LiveOption(ReflectionOption::kRays, "RtPocRays", 2.f) + 0.5f), 2, 16);
}

float ReflectionIntensity() {
  return std::clamp(LiveOption(ReflectionOption::kIntensity, "RtPocIntensity", 100.f), 0.f, 400.f) * 0.01f;
}

bool ReflectionUnflagged() {
  return LiveOption(ReflectionOption::kUnflagged, "RtPocUnflagged", 1.f) >= 0.5f;
}

bool ReflectionDenoise() {
  return LiveOption(ReflectionOption::kDenoise, "RtPocDenoise", 1.f) >= 0.5f
         && g_denoise_live.load(std::memory_order_relaxed);
}

void SetReflectionDenoiseLive(bool on) { g_denoise_live.store(on, std::memory_order_relaxed); }

void SetReflectionOption(ReflectionOption option, float value) {
  const int index = static_cast<int>(option);
  if (index < 0 || index >= static_cast<int>(ReflectionOption::kCount) || !std::isfinite(value)) return;
  g_options[index].store(value, std::memory_order_relaxed);
}

bool ReflectionLabel() {
  int shown = g_label.load(std::memory_order_relaxed);
  if (shown < 0) {
    shown = ReadPresetValue("RtPocLabel", 0.f) >= 0.5f ? 1 : 0;  // Hidden by default (Dec 3)
    g_label.store(shown, std::memory_order_relaxed);
  }
  return shown != 0;
}

void SetReflectionLabel(bool on) { g_label.store(on ? 1 : 0, std::memory_order_relaxed); }

bool ReflectionMemoryEnabled() {
  return LiveOption(ReflectionOption::kMemory, "RtPocMemory", 1.f) >= 0.5f;
}

bool ReflectionMemoryLookups() {
  return ReflectionMemoryEnabled() && g_memory_live.load(std::memory_order_relaxed)
         && g_test_step.load(std::memory_order_relaxed) != 2;  // F10 test step 3
}

void SetReflectionMemoryLive(bool on) { g_memory_live.store(on, std::memory_order_relaxed); }

bool ReflectionMemoryFillLive() { return g_memory_fill_live.load(std::memory_order_relaxed); }

void SetReflectionMemoryFillLive(bool on) { g_memory_fill_live.store(on, std::memory_order_relaxed); }

void SetReflectionGhostsLive(bool on) { g_ghosts_live.store(on, std::memory_order_relaxed); }

void RequestReflectionMemoryReset() { g_memory_reset.store(true, std::memory_order_release); }

bool ReflectionGhostsEnabled() {
  return LiveOption(ReflectionOption::kGhosts, "RtPocGhosts", 1.f) >= 0.5f;
}

void RequestReflectionGhostReset() {
  g_ghost_reset.store(true, std::memory_order_release);
  g_world_epoch.fetch_add(1u, std::memory_order_acq_rel);  // RTAO: the RT world space restarts
}

// Dec 4 2026 night: a game reset whose jump was confirmed on a following frame (ssr_capture.hpp); "cutlate=0" in the
// test builds' dgi-refl-test.txt turns the late restart off (the rule before).
bool ReflectionLateCutReset() { return g_late_cut_reset_live.load(std::memory_order_relaxed); }

void SetReflectionLateCutResetLive(bool on) { g_late_cut_reset_live.store(on, std::memory_order_relaxed); }

void NoteGameReflectionResetLate(std::uint32_t move_um, std::uint32_t turn_mdeg) {
  g_game_resets_late.fetch_add(1u, std::memory_order_relaxed);
  if (SwitchReportOpen()) {
    NoteSwitchEvent(std::format("RT denoiser restarted late (at the confirmed jump, {:.2f} m / {:.1f} deg)",
                                move_um / 1.0e6, turn_mdeg / 1000.0));
  }
}

void NoteGameReflectionReset(bool restarted, bool known, std::uint32_t move_um, std::uint32_t turn_mdeg) {
  (restarted ? g_game_resets_used : (known ? g_game_resets_ignored : g_game_resets_unknown))
      .fetch_add(1u, std::memory_order_relaxed);
  if (SwitchReportOpen()) {
    NoteSwitchEvent(std::string("the game dropped its SSR history (RT denoiser ")
                    + (restarted ? "restarted" : (known ? "kept its history: no jump seen yet" : "restarted: camera motion unknown"))
                    + ")");
  }
  if (!known) return;
  const auto raise = [](std::atomic<std::uint32_t>& maximum, std::uint32_t value) {
    std::uint32_t seen = maximum.load(std::memory_order_relaxed);
    while (value > seen && !maximum.compare_exchange_weak(seen, value, std::memory_order_relaxed)) {
    }
  };
  raise(g_game_reset_move_max_um, move_um);
  raise(g_game_reset_turn_max_mdeg, turn_mdeg);
}

// ---- Test-build diagnostics (rt_poc.hpp; globals next to g_camera_held_last) ----
void NoteStateChange(DiagState which, int state, const char* text) {
  if constexpr (renodx::games::detroitbecomehuman::kTestLogs) {
    const auto index = static_cast<std::size_t>(which);
    if (index >= g_diag_states.size() || text == nullptr) return;
    if (g_diag_state_fast[index].load(std::memory_order_relaxed) == state) return;
    const std::uint64_t now = NowMs();
    std::string line;
    {
      const std::lock_guard lock(g_diag_mutex);
      auto& track = g_diag_states[index];
      if (track.last == state) return;
      const bool first = track.last < 0;
      const std::uint64_t lasted_ms = track.since_ms != 0u && now >= track.since_ms ? now - track.since_ms : 0u;
      track.last = state;
      track.since_ms = now;
      g_diag_state_fast[index].store(state, std::memory_order_relaxed);
      ++track.changes_window;
      if (track.logged_window >= kDiagStateLines) {
        ++track.suppressed_window;
      } else {
        ++track.logged_window;
        line = first ? std::format("state: {}", text)
                     : std::format("state: {} (the previous state lasted {:.2f} s)", text, lasted_ms / 1000.0);
      }
      if (g_switch_open.load(std::memory_order_relaxed) && g_switch_text.size() < kSwitchReportMaxChars) {
        g_switch_text += "; [state] ";
        g_switch_text += text;
      }
    }
    if (!line.empty()) Log(line);
  } else {
    (void)which;
    (void)state;
    (void)text;
  }
}

bool SwitchReportOpen() {
  if constexpr (renodx::games::detroitbecomehuman::kTestLogs) {
    return g_switch_open.load(std::memory_order_relaxed);
  } else {
    return false;
  }
}

void NoteSwitchEvent(const std::string& text) {
  if (!SwitchReportOpen()) return;
  const std::lock_guard lock(g_diag_mutex);
  if (!g_switch_open.load(std::memory_order_relaxed)) return;
  if (g_switch_text.size() + text.size() + 2u > kSwitchReportMaxChars) return;
  g_switch_text += "; ";
  g_switch_text += text;
}

void NoteSupportFrame(int path, bool recorded) {
  if constexpr (renodx::games::detroitbecomehuman::kTestLogs) {
    if (path >= 0 && path < 4) g_support_frames[path].fetch_add(1u, std::memory_order_relaxed);
    if (!recorded) g_support_refused.fetch_add(1u, std::memory_order_relaxed);
    if (SwitchReportOpen()) {
      static constexpr const char* kPaths[4] = {"after SSSR's trace", "after the game's ray march",
                                                "after SSSR's compare trace", "after SSSR refused"};
      NoteSwitchEvent(std::format("support pass {} ({})", path >= 0 && path < 4 ? kPaths[path] : "?",
                                  recorded ? "recorded" : "REFUSED"));
    }
  } else {
    (void)path;
    (void)recorded;
  }
}

void NoteGiFrame(int history, std::uint64_t image_tick) {
  if constexpr (renodx::games::detroitbecomehuman::kTestLogs) {
    if (history >= 0 && history < 5) g_gi_history_by[history].fetch_add(1u, std::memory_order_relaxed);
    bool reused = false;
    {
      const std::lock_guard lock(g_diag_mutex);
      reused = image_tick != 0u && image_tick == g_gi_last_image_tick;
      g_gi_last_image_tick = image_tick;
    }
    (reused ? g_gi_image_reused : g_gi_image_new).fetch_add(1u, std::memory_order_relaxed);
    NoteStateChange(DiagState::kGi, 1, "RT GI: in the GI composite");
    if (SwitchReportOpen()) {
      static constexpr const char* kHistory[5] = {
          "history kept", "history RESTARTED by the game's reset", "history RESTARTED at the confirmed jump",
          "history restarted (gap or first frame)", "history restarted (test cut)"};
      const std::uint64_t now = NowMs();
      NoteSwitchEvent(std::format("GI composite: {}, {}", history >= 0 && history < 5 ? kHistory[history] : "?",
                                  reused ? std::format("SAME GI image as last time ({} ms old)",
                                                       image_tick != 0u && now >= image_tick ? now - image_tick : 0u)
                                         : std::string("this frame's GI image")));
    }
  } else {
    (void)history;
    (void)image_tick;
  }
}

void NoteGiMissing() {
  if constexpr (renodx::games::detroitbecomehuman::kTestLogs) {
    g_gi_missing.fetch_add(1u, std::memory_order_relaxed);
    NoteStateChange(DiagState::kGi, 2,
                    "RT GI: on, but no fresh RT GI image (the RT pass has not run lately): no ray-traced GI shown");
    if (SwitchReportOpen()) NoteSwitchEvent("GI composite: NO fresh RT GI image");
  }
}

namespace {
// The effects state (test builds), checked once per frame from BeginCameraCheck: logged when it changes.
void CheckEffectsState() {
  if constexpr (renodx::games::detroitbecomehuman::kTestLogs) {
    namespace xegtao = renodx::games::detroitbecomehuman::dlss::xegtao;
    const int view = ReflectionViewMode();
    const bool effects_on = g_effects_on.load(std::memory_order_relaxed);
    const bool gi = GiEnabled();
    const bool ao = xegtao::g_method.load(std::memory_order_relaxed) == 3;
    const bool shadows = ShadowsEnabled();
    const bool support = RtSupportPassWanted();
    const int pass_view = ReflectionPassView();
    const int mask = view | (effects_on ? 4 : 0) | (gi ? 8 : 0) | (ao ? 16 : 0) | (shadows ? 32 : 0)
                     | (support ? 64 : 0) | (pass_view << 7);
    if (g_diag_state_fast[static_cast<std::size_t>(DiagState::kEffects)].load(std::memory_order_relaxed) == mask) {
      return;
    }
    static constexpr const char* kViews[3] = {"Game's Own", "Split", "Ray Traced"};
    const std::string text = std::format(
        "RT effects: Reflections Shown {}, mod effects {}, RT GI {}, RTAO {}, RT sun shadows {} -> the RT pass {}",
        kViews[std::clamp(view, 0, 2)], effects_on ? "on" : "off (Vanilla)", gi ? "on" : "off", ao ? "on" : "off",
        shadows ? "on" : "off",
        pass_view == 2   ? "traces reflections everywhere"
        : pass_view == 1 ? "traces reflections right of the split"
        : support        ? "runs as the support pass (no reflection rays)"
                         : "is idle");
    const bool first = g_diag_state_fast[static_cast<std::size_t>(DiagState::kEffects)].load(std::memory_order_relaxed) < 0;
    NoteStateChange(DiagState::kEffects, mask, text.c_str());
    // A settings change (not the first state at startup): the next 20 SSR passes in one report, as a camera switch's.
    if (!first) {
      const std::lock_guard lock(g_diag_mutex);
      if (!g_switch_open.load(std::memory_order_relaxed)) {
        ++g_switch_id;
        g_switch_frame = 0;
        g_switch_frames_target = kSettingsReportFrames;
        g_switch_label = "RT settings change";
        g_switch_start_ms = NowMs();
        g_switch_text = "frame 0: " + text;
        g_switch_open.store(true, std::memory_order_relaxed);
      }
    }
  }
}
}  // namespace

void BeginCameraCheck() {
  // A frame without a check (first frame, gap, cut, no prediction) must not keep the last frame's.
  g_camera_kind_last.store(99u, std::memory_order_relaxed);
  g_camera_off_move_last.store(0.f, std::memory_order_relaxed);
  g_camera_off_turn_last.store(0.f, std::memory_order_relaxed);
  g_camera_held_last.store(false, std::memory_order_relaxed);
  if constexpr (renodx::games::detroitbecomehuman::kTestLogs) {
    CheckEffectsState();
    // The open camera switch report: the next SSR pass, or the finished line.
    if (g_switch_open.load(std::memory_order_relaxed)) {
      std::string done;
      {
        const std::lock_guard lock(g_diag_mutex);
        if (g_switch_open.load(std::memory_order_relaxed)) {
          ++g_switch_frame;
          if (g_switch_frame > g_switch_frames_target) {
            const std::uint64_t now = NowMs();
            done = std::format(
                "{} #{} ({} SSR passes over {} ms; entries by SSR pass, \"frame 0\" the {}; the AO pass runs before "
                "the SSR pass, so its entries sit under the frame before their own): {}",
                g_switch_label, g_switch_id, g_switch_frames_target,
                now >= g_switch_start_ms ? now - g_switch_start_ms : 0u,
                g_switch_frames_target == kSettingsReportFrames ? "change" : "held jump", g_switch_text);
            g_switch_text.clear();
            g_switch_open.store(false, std::memory_order_relaxed);
          } else if (g_switch_text.size() < kSwitchReportMaxChars) {
            g_switch_text += std::format(" | frame {}:", g_switch_frame);
          }
        }
      }
      if (!done.empty()) Log(done);
    }
  }
}

void NoteCameraJumpHeld() {
  g_camera_held_last.store(true, std::memory_order_relaxed);
  g_cut_boost_request.store(true, std::memory_order_release);  // the new view's meshes: a bigger build budget
  if constexpr (renodx::games::detroitbecomehuman::kTestLogs) {
    const std::lock_guard lock(g_diag_mutex);
    if (!g_switch_open.load(std::memory_order_relaxed)) {
      ++g_switch_id;
      g_switch_frame = 0;
      g_switch_frames_target = kSwitchReportFrames;
      g_switch_label = "camera switch";
      g_switch_start_ms = NowMs();
      g_switch_text = "frame 0: HELD camera jump (the camera is still the old one this frame)";
      g_switch_open.store(true, std::memory_order_relaxed);
    } else if (g_switch_text.size() < kSwitchReportMaxChars) {
      g_switch_text += "; another HELD camera jump";
    }
  }
}
bool ReflectionCutBoost() { return g_cut_boost_live.load(std::memory_order_relaxed); }
void SetReflectionCutBoostLive(bool on) { g_cut_boost_live.store(on, std::memory_order_relaxed); }

bool AoCutSkip() { return g_ao_cut_skip_live.load(std::memory_order_relaxed); }
void SetAoCutSkipLive(bool on) { g_ao_cut_skip_live.store(on, std::memory_order_relaxed); }

// Uncertain = the offsets are set (NoteCameraUncertain this frame). Until the Dec 1 source-check test
// every disagreeing snapshot counted: 4-16 frames per 5 s in gameplay, none of them followed by a
// re-sync, i.e. wrong snapshots with a right chain.
bool CameraUncertain() {
  // Also a frame whose only fitting snapshot was another view's (kind 6, Dec 4 2026 night): the chain is kept, but
  // after a switch to a view the game already drew beside it that frame's camera is the old one, so its colours are
  // not remembered (no offsets: the scene record's duplicate check stays as it is).
  return g_camera_off_move_last.load(std::memory_order_relaxed) > 0.f
         || g_camera_off_turn_last.load(std::memory_order_relaxed) > 0.f
         || g_camera_kind_last.load(std::memory_order_relaxed) == 6u;
}

void NoteCameraUncertain(double off_move, double off_turn) {
  // At least a micrometre / microradian, so a "follows" frame with a tiny gap still counts.
  g_camera_off_move_last.store(static_cast<float>(std::clamp(off_move, 1.0e-6, 1.0)), std::memory_order_relaxed);
  g_camera_off_turn_last.store(static_cast<float>(std::clamp(off_turn * 0.017453292519943295, 1.0e-6, 0.5)),
                               std::memory_order_relaxed);
}

void NoteCameraOtherView(double off_move, double off_turn, std::uint32_t followed_snapshots,
                         std::uint32_t candidate_snapshots, std::uint32_t candidate_lead,
                         std::uint32_t followed_captures_ago, std::uint32_t followed_age_ms,
                         std::uint32_t candidate_age_ms) {
  if constexpr (renodx::games::detroitbecomehuman::kTestLogs) {
    static std::atomic<std::uint32_t> logged{0u};
    if (logged.fetch_add(1u, std::memory_order_relaxed) >= 16u) return;
    TestLog(std::format("reflections: camera check: a far snapshot ({:.2f} m, {:.1f} deg from the followed camera) is "
                        "another view, not a jump: it was first kept {} captures before the followed camera's latest "
                        "snapshot ({} ms ago, {} captures ago; that view's first one still kept {} ms ago); snapshots "
                        "in the last 250 ms: followed camera {}, that view {}",
                        off_move, off_turn, candidate_lead, followed_age_ms, followed_captures_ago, candidate_age_ms,
                        followed_snapshots, candidate_snapshots));
  } else {
    (void)off_move;
    (void)off_turn;
    (void)followed_snapshots;
    (void)candidate_snapshots;
    (void)candidate_lead;
    (void)followed_captures_ago;
    (void)followed_age_ms;
    (void)candidate_age_ms;
  }
}

void NoteCameraCheck(std::uint32_t kind, double off_move, double off_turn, std::uint32_t run) {
  if (kind > 6u) return;
  g_camera_check_kinds[kind].fetch_add(1u, std::memory_order_relaxed);
  g_camera_kind_last.store(kind, std::memory_order_relaxed);
  if (SwitchReportOpen()) {
    static constexpr const char* kKinds[7] = {"camera as predicted", "camera one frame's motion off",
                                              "camera off (not a jump)", "camera JUMP CONFIRMED",
                                              "camera chained (no snapshot)", "camera re-synced",
                                              "another view's camera (not a jump; the chain kept)"};
    NoteSwitchEvent(kind == 4u ? std::string(kKinds[4])
                               : std::format("{} ({:.2f} m, {:.1f} deg from the predicted one)", kKinds[kind], off_move,
                                             off_turn));
  }
  const auto raise = [](std::atomic<std::uint32_t>& maximum, std::uint32_t value) {
    std::uint32_t seen = maximum.load(std::memory_order_relaxed);
    while (value > seen && !maximum.compare_exchange_weak(seen, value, std::memory_order_relaxed)) {
    }
  };
  raise(g_camera_check_run_max, run);
  if (kind != 1u && kind != 2u) return;
  raise(g_camera_check_move_max, static_cast<std::uint32_t>(std::min(off_move * 10000.0, 4.0e9)));
  raise(g_camera_check_turn_max, static_cast<std::uint32_t>(std::min(off_turn * 1000.0, 4.0e9)));
}

// Test builds' dgi-refl-test.txt (Dec 4 2026, the floor "smoke"): -1 = RtPocMemoryJitter, else 0 / 1.
std::atomic<int> g_memory_jitter_live{-1};
// Screen-top fade of on-screen hits (the game's SSR rule, kept from the SSSR trace): on as before unless a test
// turns it off (dgi-refl-test.txt "topfade=0").
std::atomic<bool> g_screen_top_fade_live{true};

bool ReflectionMemoryJitter() {
  static const bool jitter = ReadPresetValue("RtPocMemoryJitter", 1.f) >= 0.5f;
  const int live = g_memory_jitter_live.load(std::memory_order_relaxed);
  return live >= 0 ? live != 0 : jitter;
}

void SetReflectionMemoryJitterLive(int mode) {
  g_memory_jitter_live.store(std::clamp(mode, -1, 1), std::memory_order_relaxed);
}

// The RT denoiser's reprojection rule (detroit_sssr_denoise PickReprojection): 0 AMD's (before Dec 4), 1 the surface's
// motion only, 2 less of the hit's motion the rougher the surface, 3 AMD's with the hit motion averaged over 5x5
// pixels. Test builds' dgi-refl-test.txt "reproj=".
// Default 1 since Dec 4 2026: the author's floor "smoke" (the reflection drifting while standing still) was gone with it,
// with no trails while walking and turning; pan captures about even with rule 0 (0.31 vs 0.35 % changing pixels one
// way, 0.70 vs 0.50 % the other, mostly the screen edge). DGI's SSSR keeps AMD's rule (its denoise.w is 0-2).
// Default 6 since Dec 4 2026 evening: rule 1 flickered on the Hostage aquarium's floor reflection while turning (its
// history dropped where it failed the distance test); rule 6 keeps it for up to 4 frames. the author: "that looks good";
// pan captures at the aquarium 0.81 / 0.90 % flickering pixels against rule 1's 1.54 %, brief sparks 3-4 against 7.
// Rules 4 and 5 (the reflection's own motion) ended the flicker but boiled: that motion is too jumpy to steer by.
std::atomic<int> g_denoise_rule_live{6};

int ReflectionDenoiseRule() { return g_denoise_rule_live.load(std::memory_order_relaxed); }

// 4 (Dec 4 2026 test): rule 3's hit motion only as far as the camera moves (NRD's slowMotionFactor), for the aquarium.
// 5 (Dec 4 2026 test): rule 4 above a motion range (ReflectionDenoiseMotionRange): rule 1 while the idle sway moves
// the picture a little, the hit motion while turning.
// 6 (Dec 4 2026 test): rule 1 that keeps a failed history for at most 4 frames instead of dropping it.
void SetReflectionDenoiseRuleLive(int rule) { g_denoise_rule_live.store(std::clamp(rule, 0, 6), std::memory_order_relaxed); }

// Rule 5's range in SSR pass pixels per frame (dgi-refl-test.txt "movefrom=" / "movefull=", test builds), in quarter
// pixels 0-63 (the shader's bits).
std::atomic<int> g_denoise_motion_from_q{4}, g_denoise_motion_full_q{12};

std::pair<float, float> ReflectionDenoiseMotionRange() {
  return {0.25f * static_cast<float>(g_denoise_motion_from_q.load(std::memory_order_relaxed)),
          0.25f * static_cast<float>(g_denoise_motion_full_q.load(std::memory_order_relaxed))};
}

void SetReflectionDenoiseMotionRangeLive(float from_px, float full_px) {
  const int from_q = std::clamp(static_cast<int>(std::lround(from_px * 4.f)), 0, 63);
  const int full_q = std::clamp(static_cast<int>(std::lround(full_px * 4.f)), 0, 63);
  g_denoise_motion_from_q.store(from_q, std::memory_order_relaxed);
  g_denoise_motion_full_q.store(std::max(full_q, std::min(from_q + 1, 63)), std::memory_order_relaxed);
}

bool ReflectionScreenTopFade() { return g_screen_top_fade_live.load(std::memory_order_relaxed); }

void SetReflectionScreenTopFadeLive(bool on) { g_screen_top_fade_live.store(on, std::memory_order_relaxed); }

// Mostly-reflection pixels teach no colours (Dec 4 2026, the Hostage elevator's mirror walls turned milky white:
// detroit_rt_common MostlyReflection). Percent of the game's specular weight (luminance) over which a pixel is
// left out; 0 = the rule off (as before). RtPocShinySkip, or a test build's dgi-refl-test.txt "shiny=".
std::atomic<int> g_shiny_skip_live{-1};

int ReflectionShinySkip() {
  static const int percent = static_cast<int>(std::lround(std::clamp(ReadPresetValue("RtPocShinySkip", 25.f), 0.f, 100.f)));
  const int live = g_shiny_skip_live.load(std::memory_order_relaxed);
  return live >= 0 ? live : percent;
}

void SetReflectionShinySkipLive(int percent) {
  const int before = ReflectionShinySkip();
  g_shiny_skip_live.store(std::clamp(percent, -1, 100), std::memory_order_relaxed);
  if (ReflectionShinySkip() != before) {
    // Cells and colours learned under the other rule would linger (a skipped wall's are never updated again).
    g_memory_reset.store(true, std::memory_order_release);
    g_object_colour_reset.store(true, std::memory_order_release);
  }
}

// The mirror rule's roughness cut-off (Dec 5 2026, rt_poc.hpp ReflectionShinyRough).
std::atomic<int> g_shiny_rough_live{-1};

int ReflectionShinyRough() {
  static const int steps = static_cast<int>(std::lround(std::clamp(ReadPresetValue("RtPocShinyRough", 2.f), 0.f, 15.f)));
  const int live = g_shiny_rough_live.load(std::memory_order_relaxed);
  return live >= 0 ? live : steps;
}

void SetReflectionShinyRoughLive(int steps) {
  const int before = ReflectionShinyRough();
  g_shiny_rough_live.store(std::clamp(steps, -1, 15), std::memory_order_relaxed);
  if (ReflectionShinyRough() != before) {
    // As SetReflectionShinySkipLive: what was learned (or marked) under the other rule would linger.
    g_memory_reset.store(true, std::memory_order_release);
    g_object_colour_reset.store(true, std::memory_order_release);
  }
}

// The proper mirror fix (Dec 5 2026, rt_poc.hpp ReflectionMirrorSubtract).
std::atomic<int> g_mirror_subtract_live{-1};

bool ReflectionMirrorSubtract() {
  static const bool on = ReadPresetValue("RtPocMirrorSubtract", 1.f) >= 0.5f;
  const int live = g_mirror_subtract_live.load(std::memory_order_relaxed);
  return live >= 0 ? live != 0 : on;
}

void SetPoolBudgetTestMb(std::uint32_t mb) { g_budget_test_mb.store(mb, std::memory_order_relaxed); }

void SetReflectionMirrorSubtractLive(int on) {
  const bool before = ReflectionMirrorSubtract();
  g_mirror_subtract_live.store(std::clamp(on, -1, 1), std::memory_order_relaxed);
  if (ReflectionMirrorSubtract() != before) {
    // As SetReflectionShinySkipLive: what was learned under the other way would linger.
    g_memory_reset.store(true, std::memory_order_release);
    g_object_colour_reset.store(true, std::memory_order_release);
  }
}

// Dec 4 2026 test (the white sheet over the Hostage hallway's ceiling, colour memory on only): reflection rays may
// skip the memory cells while the surface and object colours still answer (sp.extra.z bit 18).
std::atomic<bool> g_memory_cells_live{true};

bool ReflectionMemoryCells() { return g_memory_cells_live.load(std::memory_order_relaxed); }

void SetReflectionMemoryCellsLive(bool on) { g_memory_cells_live.store(on, std::memory_order_relaxed); }

// Dec 4 2026 (the elevator ceiling and hallway flicker): the object and surface colours average each frame's
// samples (sp.extra.z bit 19); false = the direct rule before it, where the last writer of a frame wins.
std::atomic<bool> g_colour_average_live{true};

bool ReflectionColourAverage() { return g_colour_average_live.load(std::memory_order_relaxed); }

void SetReflectionColourAverageLive(bool on) { g_colour_average_live.store(on, std::memory_order_relaxed); }

// Dec 4 2026 night (test builds' dgi-refl-test.txt "stability=" / "copies="; -1 = unset).
std::atomic<float> g_denoise_stability_live{-1.f};
std::atomic<int> g_copies_test_live{-1};

float ReflectionDenoiseStability(float fallback) {
  const float value = g_denoise_stability_live.load(std::memory_order_relaxed);
  return value >= 0.f ? value : fallback;
}

void SetReflectionDenoiseStabilityLive(float value) {
  g_denoise_stability_live.store(std::isfinite(value) ? std::clamp(value, 0.f, 10.f) : -1.f, std::memory_order_relaxed);
}

void SetReflectionGhostCopiesTestLive(int value) {
  g_copies_test_live.store(value < 0 ? -1 : (value != 0 ? 1 : 0), std::memory_order_relaxed);
}

int ReflectionGhostCopiesTest() { return g_copies_test_live.load(std::memory_order_relaxed); }

// The ghost append's wide check (rt_poc.hpp ReflectionGhostWide; frame bit 64).
std::atomic<bool> g_ghost_wide_live{true};

void SetReflectionGhostWideLive(bool on) { g_ghost_wide_live.store(on, std::memory_order_relaxed); }

bool ReflectionGhostWide() { return g_ghost_wide_live.load(std::memory_order_relaxed); }

void NoteAoProbe(const std::uint32_t* block, std::uint32_t words) {
  namespace xegtao = renodx::games::detroitbecomehuman::dlss::xegtao;
  if (block == nullptr || words < xegtao::kRtaoProbeWords) return;
  const auto as_float = [](std::uint32_t bits) {
    float value = 0.f;
    std::memcpy(&value, &bits, 4u);
    return value;
  };
  std::lock_guard lock(g_ao_ray_probe_mutex);
  auto& w = g_ao_ray_probe_window;
  const std::uint32_t fill = block[1];
  const std::vector<AoRayProbeInstance>* placed = nullptr;
  for (const auto& entry : g_ao_ray_probe_fills) {
    if (entry.first == fill) placed = &entry.second;
  }
  ++w.frames;
  if (placed == nullptr) ++w.fill_unknown;
  w.pixel = block[3];
  w.view_z = as_float(block[4]);
  w.point = {as_float(block[5]), as_float(block[6]), as_float(block[7])};
  w.normal = {as_float(block[8]), as_float(block[9]), as_float(block[10])};
  w.near_t = as_float(block[12]);
  w.radius = as_float(block[13]);
  w.moving_near_t = as_float(block[14]);
  w.mask = block[15];
  const std::uint32_t job_count = block[2];
  const std::uint32_t rays = std::min(block[11], xegtao::kRtaoProbeRays);
  const float span = std::max(w.radius - w.near_t, 1e-4f);
  for (std::uint32_t i = 0u; i < rays; ++i) {
    const std::uint32_t* ray = block + xegtao::kRtaoProbeHeaderWords + i * xegtao::kRtaoProbeRayWords;
    ++w.rays;
    if ((ray[2] & 0x10000000u) != 0u) ++w.moving_dropped;
    if (ray[0] == 0u) {
      ++w.misses;
      continue;
    }
    const std::uint32_t instance = ray[0] - 1u;
    const float t = as_float(ray[1]);
    const double darkening = 1.0 - std::clamp(static_cast<double>((t - w.near_t) / span), 0.0, 1.0);
    const bool remembered = instance >= job_count;
    std::uint32_t mesh = ray[3] & 0xFFFFFFu;  // remembered copies: the custom index is the mesh id
    AoRayProbeInstance info;
    if (!remembered) {
      if (placed != nullptr && instance < placed->size()) {
        info = (*placed)[instance];
        mesh = info.mesh;
      } else {
        mesh = (ray[7] & 0x80000000u) != 0u ? (ray[7] & 0xFFFFFFu) : 0xFFFFFFu;  // a static candidate's id, else unknown
      }
    }
    auto& o = w.objects[(remembered ? (1ull << 32u) : 0ull) | mesh];
    if ((info.kind & 16u) != 0u) o.info = info;
    ++o.rays;
    if (remembered) ++o.remembered;
    if ((ray[2] & 0x20000000u) != 0u) ++o.front;
    if (((ray[3] >> 24u) & (kMaskOpaqueStatic | kMaskOpaqueMoving)) == 0u) ++o.not_opaque;
    o.darkening += darkening;
    w.darkening += darkening;
    o.t_sum += t;
    o.nearest = std::min(o.nearest, t);
    o.origin = {as_float(ray[4]), as_float(ray[5]), as_float(ray[6])};
  }
}

// Dec 4 2026 night, later (every fourth frame while walking, a moving mesh's share of a tile jumped for one frame):
// test builds' dgi-refl-test.txt "mask=" (the F6 probe's ray mask) and "movers=" (moving instances left out by what
// this frame did to their structure).
std::atomic<std::uint32_t> g_movers_test_live{0u};

void SetReflectionRayMaskLive(std::uint32_t mask) { g_ray_mask.store(mask & 0xFFu, std::memory_order_relaxed); }

void SetReflectionMoversTestLive(std::uint32_t bits) { g_movers_test_live.store(bits & 7u, std::memory_order_relaxed); }

std::uint32_t ReflectionMoversTest() { return g_movers_test_live.load(std::memory_order_relaxed); }

bool ReflectionMemorySharp() {
  static const bool sharp = ReadPresetValue("RtPocMemorySharp", 1.f) >= 0.5f;
  return sharp && g_memory_sharp_live.load(std::memory_order_relaxed);
}

void SetReflectionMemorySharpLive(bool on) { g_memory_sharp_live.store(on, std::memory_order_relaxed); }

bool ReflectionSeeThrough() {
  static const bool see_through = ReadPresetValue("RtPocSeeThrough", 1.f) >= 0.5f;
  return see_through && g_see_through_live.load(std::memory_order_relaxed);
}

void SetReflectionSeeThroughLive(bool on) { g_see_through_live.store(on, std::memory_order_relaxed); }

bool ReflectionOldCells() { return g_old_cells_live.load(std::memory_order_relaxed); }

void SetReflectionOldCellsLive(bool on) { g_old_cells_live.store(on, std::memory_order_relaxed); }

bool ReflectionObjectColours() {
  static const bool on = ReadPresetValue("RtPocObjectColour", 1.f) >= 0.5f;
  return on && g_object_colour_live.load(std::memory_order_relaxed);
}

void SetReflectionObjectColoursLive(bool on) { g_object_colour_live.store(on, std::memory_order_relaxed); }

bool ReflectionMemoryAverage() {
  static const bool on = ReadPresetValue("RtPocMemoryAverage", 1.f) >= 0.5f;
  return on;
}

bool ReflectionMemorySides() {
  static const bool on = ReadPresetValue("RtPocMemorySides", 1.f) >= 0.5f;
  return on;
}

int ReflectionHoleHops() {
  static const int hops = std::clamp(static_cast<int>(ReadPresetValue("RtPocHoleHops", 2.f) + 0.5f), 0, 3);
  if (!g_holes_live.load(std::memory_order_relaxed)) return 0;
  // The time budget's first step: no extra hops (URTI: fewer hops before a shorter range).
  return g_budget_level.load(std::memory_order_relaxed) >= 1 ? 0 : hops;
}

void SetReflectionHolesLive(bool on) { g_holes_live.store(on, std::memory_order_relaxed); }

float ReflectionHighlightCap() {
  static const float cap = std::clamp(ReadPresetValue("RtPocHighlightCap", 32.f), 0.f, 10000.f);
  return g_cap_live.load(std::memory_order_relaxed) ? cap : 0.f;
}

void SetReflectionCapLive(bool on) { g_cap_live.store(on, std::memory_order_relaxed); }

float ReflectionRangeScale() {
  const int level = g_budget_level.load(std::memory_order_relaxed);
  const float budget = level >= 3 ? 0.5f : (level == 2 ? 0.75f : 1.f);
  return g_long_rays_live.load(std::memory_order_relaxed) ? budget * 2.5f : budget;
}

void SetReflectionLongRaysLive(bool on) { g_long_rays_live.store(on, std::memory_order_relaxed); }

bool ReflectionDistanceMap() {
  static const bool on = ReadPresetValue("RtPocDistanceMap", 1.f) >= 0.5f;
  return on && g_distance_live.load(std::memory_order_relaxed);
}

void SetReflectionDistanceMapLive(bool on) { g_distance_live.store(on, std::memory_order_relaxed); }

int ReflectionBudgetLevel() { return g_budget_level.load(std::memory_order_relaxed); }

std::uint32_t ReflectionGhostBudget() {
  // A fixed budget (RtPocGhostBudget, default 0 = none; the Dec 1 budget test: a fixed 2000 saved no time
  // in the pod hall), else the cost-driven one (RtPocGhostCostMs, NoteTraceTime; kGhostCells = none).
  static const std::uint32_t fixed =
      static_cast<std::uint32_t>(std::clamp(ReadPresetValue("RtPocGhostBudget", 0.f), 0.f, 32768.f) + 0.5f);
  if (!g_ghost_budget_live.load(std::memory_order_relaxed)) return 0u;
  if (fixed != 0u) return fixed;
  const std::uint32_t dynamic = g_ghost_budget_dynamic.load(std::memory_order_relaxed);
  return dynamic >= kGhostCells ? 0u : dynamic;
}

float ReflectionGhostReach() {
  // Remembered objects whose nearest point is further than this from the camera are left out: no
  // reflection reaches them (ours; RtPocGhostReachM, default 60, 0 = all).
  static const float reach = std::clamp(ReadPresetValue("RtPocGhostReachM", 60.f), 0.f, 10000.f);
  return reach;
}

void SetReflectionGhostBudgetLive(bool on) { g_ghost_budget_live.store(on, std::memory_order_relaxed); }

bool ReflectionGhostCopiesOut() {
  // Same-spot copies (Dec 1, after the cost-limit test; ours): a remembered object with the origin (2 cm),
  // box centre (5 cm) and box size (~9 %) of a placed object of another mesh, or of a remembered one placed
  // over 8 fills later, is most likely another level of detail of the same object (origin + radius alone,
  // the first try, also matched the walls of a room around a shared origin). Counted always; left out by
  // default (RtPocGhostCopies, default 1 since the copies-by-box test: coverage flat, trace -5 to -8 ms in the
  // penthouse; 0 = kept), except during the F7 set's "with same-spot copies" shot.
  static const bool on = ReadPresetValue("RtPocGhostCopies", 1.f) >= 0.5f;
  const int test = g_copies_test_live.load(std::memory_order_relaxed);  // dgi-refl-test.txt "copies=" (test builds)
  return (test >= 0 ? test == 1 : on) && !g_copies_keep_live.load(std::memory_order_relaxed);
}

void SetReflectionGhostCopiesKeepLive(bool keep) { g_copies_keep_live.store(keep, std::memory_order_relaxed); }

bool ReflectionSurfaceColours() {
  static const bool on = ReadPresetValue("RtPocSurfaceColour", 1.f) >= 0.5f;
  return on && g_surface_live.load(std::memory_order_relaxed);
}

void SetReflectionSurfaceColoursLive(bool on) { g_surface_live.store(on, std::memory_order_relaxed); }

std::uint32_t ReflectionGhostMinStable() {
  // Fills an object must be seen at the same spot before it is remembered (ours, against moving "static"
  // objects such as cars: an entry is keyed by a 2 cm grid, so a moving one starts over every frame).
  // 30 until the Dec 1 off-screen work: objects that left the view within a second were never
  // remembered.
  static const std::uint32_t fills =
      static_cast<std::uint32_t>(std::clamp(ReadPresetValue("RtPocGhostMinStable", 10.f), 1.f, 255.f) + 0.5f);
  return fills;
}

int ReflectionNearIgnoreCm() {
  static const int cm = std::clamp(static_cast<int>(ReadPresetValue("RtPocNearIgnoreCm", 5.f) + 0.5f), 0, 63);
  return g_near_live.load(std::memory_order_relaxed) ? cm : 0;
}

void SetReflectionNearIgnoreLive(bool on) { g_near_live.store(on, std::memory_order_relaxed); }

int ReflectionTestStep() { return g_test_step.load(std::memory_order_relaxed); }

const char* ReflectionTestStepText(int step) {
  switch (step) {
    case 0: return "everything on";
    case 1: return "baked reflection images OFF (cubemap aiming)";
    case 2: return "colour memory OFF";
    case 3: return "remembered scenery OFF";
    default: return "?";
  }
}

int ReflectionDebugView() { return g_pass_debug_view.load(std::memory_order_relaxed); }

int ReflectionWhyOverlay() {
  // The view the trace shows (sssr_runtime.cpp constants.trace[3]): the debug view, or the why map for
  // RtPocWhyAfterLoad seconds after a mission load (Dec 1 review S2: what the first seconds' reflections
  // are made of). Only the picture changes: the memory fill, denoiser and counters run as normal.
  const int view = ReflectionDebugView();
  if (view != 0) return view;
  const std::uint64_t until = g_why_until_ms.load(std::memory_order_relaxed);
  if (until == 0u) return 0;
  const std::uint64_t now = static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
  return now < until ? 3 : 0;
}

void SetReflectionDebugView(int view) {
  g_pass_debug_view.store(std::clamp(view, 0, 4), std::memory_order_relaxed);
}

VkPipelineLayout ReflectionPipelineLayout(const ReflectionTraceInfo& info) {
  if (!ReflectionsWanted() || info.set0_layout == VK_NULL_HANDLE || info.set1_layout == VK_NULL_HANDLE) {
    return VK_NULL_HANDLE;
  }
  try {
    const VkDevice device = g_device.load(std::memory_order_acquire);
    const std::lock_guard lock(g_scene_mutex);
    auto& sc = g_scene;
    if (!EnsureScene(device)) return VK_NULL_HANDLE;
    if (sc.layout != VK_NULL_HANDLE && sc.layout_set0 == info.set0_layout && sc.layout_set1 == info.set1_layout) {
      return sc.layout;
    }
    // (A new game layout: the old pipeline objects may still be in flight; they are kept.)
    const std::array<VkDescriptorSetLayout, 3> sets = {info.set0_layout, info.set1_layout, sc.set_layout};
    VkPipelineLayoutCreateInfo layout_info = {};
    layout_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layout_info.setLayoutCount = static_cast<std::uint32_t>(sets.size());
    layout_info.pSetLayouts = sets.data();
    layout_info.pushConstantRangeCount = info.push_ranges != nullptr ? info.push_range_count : 0u;
    layout_info.pPushConstantRanges = info.push_ranges;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    if (g_vk.create_pipeline_layout(device, &layout_info, nullptr, &layout) != VK_SUCCESS) {
      Log("reflections: could not create the trace's pipeline layout");
      return VK_NULL_HANDLE;
    }
    VkPipeline pipeline = VK_NULL_HANDLE;
    // Ghost scenery passes (not fatal: without them, no ghosts).
    if (sc.ghost_clear_pipeline == VK_NULL_HANDLE) {  // also with the ghosts off: the menu can switch them on
      VkPipeline clear = VK_NULL_HANDLE;
      VkPipeline append = VK_NULL_HANDLE;
      if (CreatePipeline(device, ToWords(__detroit_rt_scene_ghost_clear_base), layout, &clear)
          && CreatePipeline(device, ToWords(__detroit_rt_scene_ghost_append_base), layout, &append)) {
        sc.ghost_clear_pipeline = clear;
        sc.ghost_append_pipeline = append;
        VkPipeline budget = VK_NULL_HANDLE;
        if (CreatePipeline(device, ToWords(__detroit_rt_scene_ghost_budget_base), layout, &budget)) {
          sc.ghost_budget_pipeline = budget;
        } else {
          Log("reflections: could not create the ghost budget pipeline (no budget)");
        }
      } else {
        Log("reflections: could not create the ghost scenery pipelines (no ghosts)");
      }
    }
    if (!CreatePipeline(device, ToWords(__detroit_rt_scene_instances_base), layout, &pipeline)) {
      Log("reflections: could not create the instance pipeline");
      return VK_NULL_HANDLE;
    }
    {
      // RTAO history (Dec 2): the motion-vector copy (not fatal: the history then follows the camera only).
      VkPipeline motion = VK_NULL_HANDLE;
      if (CreatePipeline(device, ToWords(__detroit_rt_scene_motion_base), layout, &motion)) {
        sc.motion_pipeline = motion;
      } else {
        Log("reflections: could not create the motion-vector copy pipeline (RTAO history follows the camera only)");
      }
    }
    sc.layout = layout;
    sc.layout_set0 = info.set0_layout;
    sc.layout_set1 = info.set1_layout;
    sc.instances_pipeline = pipeline;
    Log(std::format("reflections: RT pass layout ready (SSR {}x{}, {} push-constant ranges, split {}%; "
                    "RT settings: rays {}, intensity {:.2f}, unflagged surfaces {}, denoiser {}, colour memory {}, "
                    "ghost scenery {}, memory jitter {}; {} instance slots)",
                    info.width, info.height, info.push_range_count, ReflectionSplitPercent(), ReflectionRays(),
                    ReflectionIntensity(), ReflectionUnflagged() ? "on" : "off",
                    ReflectionDenoise() ? "on" : "off", ReflectionMemoryEnabled() ? "on" : "off",
                    ReflectionGhostsEnabled() ? "on" : "off", ReflectionMemoryJitter() ? "on" : "off",
                    kInstanceCapacity));
    return layout;
  } catch (...) {
    return VK_NULL_HANDLE;
  }
}

bool ReflectionAimEnabled() {
  return AimAtStartup() && g_aim_live.load(std::memory_order_relaxed)
         && g_test_step.load(std::memory_order_relaxed) != 1;  // F10 test step 2
}

void SetReflectionAim(bool on) { g_aim_live.store(on, std::memory_order_relaxed); }

bool ReflectionAimForFrame(ReflectionAim* aim) {
  if (aim == nullptr || !ReflectionsWanted() || !ReflectionAimEnabled()) return false;
  AimCapture a;
  {
    const std::lock_guard lock(g_aim_mutex);
    a = g_aim_capture;
  }
  // Only this frame's: the game used that set (and its dynamic offsets) for this frame's cubemap
  // draw, which it records and submits before the SSR pass (cubemap probe, Dec 1).
  if (!a.valid || a.frame != g_probe_frame.load(std::memory_order_relaxed)) {
    g_aim_missing.fetch_add(1u, std::memory_order_relaxed);
    return false;
  }
  aim->set = FromOpaque<VkDescriptorSet>(a.set);
  aim->set_layout = FromOpaque<VkDescriptorSetLayout>(a.set_layout);
  for (std::size_t i = 0u; i < 3u; ++i) aim->dynamic[i] = a.dynamic[i];
  g_aim_used.fetch_add(1u, std::memory_order_relaxed);
  return true;
}

// Under g_scene_mutex: the aim trace's layout, rebuilt when the trace layout or the cubemap
// pass's set layout changes (old ones may be in flight: kept, as the trace layout's).
VkPipelineLayout g_aim_layout = VK_NULL_HANDLE;
VkPipelineLayout g_aim_layout_base = VK_NULL_HANDLE;
VkDescriptorSetLayout g_aim_layout_cube = VK_NULL_HANDLE;

VkPipelineLayout ReflectionAimPipelineLayout(const ReflectionTraceInfo& info, VkDescriptorSetLayout cube_layout) {
  if (!ReflectionsWanted() || cube_layout == VK_NULL_HANDLE) return VK_NULL_HANDLE;
  const VkPipelineLayout base = ReflectionPipelineLayout(info);
  if (base == VK_NULL_HANDLE) return VK_NULL_HANDLE;
  try {
    const VkDevice device = g_device.load(std::memory_order_acquire);
    const std::lock_guard lock(g_scene_mutex);
    auto& sc = g_scene;
    if (g_aim_layout != VK_NULL_HANDLE && g_aim_layout_base == base && g_aim_layout_cube == cube_layout) {
      return g_aim_layout;
    }
    // Sets 0-2 and the push constants exactly as the trace layout's, so sets bound with either stay
    // valid for the other.
    const std::array<VkDescriptorSetLayout, 4> sets = {info.set0_layout, info.set1_layout, sc.set_layout, cube_layout};
    VkPipelineLayoutCreateInfo layout_info = {};
    layout_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layout_info.setLayoutCount = static_cast<std::uint32_t>(sets.size());
    layout_info.pSetLayouts = sets.data();
    layout_info.pushConstantRangeCount = info.push_ranges != nullptr ? info.push_range_count : 0u;
    layout_info.pPushConstantRanges = info.push_ranges;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    if (g_vk.create_pipeline_layout(device, &layout_info, nullptr, &layout) != VK_SUCCESS) {
      Log("reflections: could not create the aim trace's pipeline layout");
      return VK_NULL_HANDLE;
    }
    g_aim_layout = layout;
    g_aim_layout_base = base;
    g_aim_layout_cube = cube_layout;
    Log(std::format("reflections: cubemap aiming ready (the cubemap pass's set layout 0x{:X} as set 3)",
                    Opaque(cube_layout)));
    return layout;
  } catch (...) {
    return VK_NULL_HANDLE;
  }
}

bool LeafSetForFrame(LeafBinding* leaf) {
  if (leaf == nullptr || !LeavesWanted()) return false;
  std::uint64_t set = 0u, layout = 0u;
  {
    const std::lock_guard lock(g_leaf_set_mutex);
    set = g_leaf_set;
    layout = g_leaf_layout;
  }
  if (layout == 0u || set == 0u) return false;
  std::uint32_t dynamic = 0u;
  {
    const std::shared_lock lock(g_leaf_layouts_mutex);
    const auto found = g_leaf_set_layouts.find(layout);
    if (found == g_leaf_set_layouts.end()) return false;
    dynamic = found->second;
  }
  leaf->set = FromOpaque<VkDescriptorSet>(set);
  leaf->layout = FromOpaque<VkDescriptorSetLayout>(layout);
  leaf->dynamic_count = dynamic;
  return true;
}

// Under g_scene_mutex: the leaf trace layouts (plain and aimed), rebuilt when a set layout changes (old ones may be in
// flight: kept), and the empty set 3 of the plain one.
struct LeafLayoutCache {
  VkPipelineLayout layout = VK_NULL_HANDLE;
  VkPipelineLayout base = VK_NULL_HANDLE;
  VkDescriptorSetLayout cube = VK_NULL_HANDLE;
  VkDescriptorSetLayout game = VK_NULL_HANDLE;
};
std::array<LeafLayoutCache, 2> g_leaf_layouts = {};
VkDescriptorSetLayout g_leaf_empty_set_layout = VK_NULL_HANDLE;

VkPipelineLayout ReflectionLeafPipelineLayout(const ReflectionTraceInfo& info, VkDescriptorSetLayout cube_layout,
                                              VkDescriptorSetLayout game_layout) {
  if (!LeavesWanted() || game_layout == VK_NULL_HANDLE) return VK_NULL_HANDLE;
  const VkPipelineLayout base = ReflectionPipelineLayout(info);
  if (base == VK_NULL_HANDLE) return VK_NULL_HANDLE;
  try {
    const VkDevice device = g_device.load(std::memory_order_acquire);
    const std::lock_guard lock(g_scene_mutex);
    auto& sc = g_scene;
    auto& cache = g_leaf_layouts[cube_layout != VK_NULL_HANDLE ? 1u : 0u];
    if (cache.layout != VK_NULL_HANDLE && cache.base == base && cache.cube == cube_layout && cache.game == game_layout) {
      return cache.layout;
    }
    if (cube_layout == VK_NULL_HANDLE && g_leaf_empty_set_layout == VK_NULL_HANDLE) {
      VkDescriptorSetLayoutCreateInfo empty = {};
      empty.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
      if (g_vk.create_set_layout == nullptr
          || g_vk.create_set_layout(device, &empty, nullptr, &g_leaf_empty_set_layout) != VK_SUCCESS) {
        g_leaf_empty_set_layout = VK_NULL_HANDLE;
        Log("leaves: could not create the empty set layout");
        return VK_NULL_HANDLE;
      }
    }
    // Sets 0-2 and the push constants exactly as the trace layout's (sets bound with either stay valid for the other).
    const std::array<VkDescriptorSetLayout, 5> sets = {
        info.set0_layout, info.set1_layout, sc.set_layout,
        cube_layout != VK_NULL_HANDLE ? cube_layout : g_leaf_empty_set_layout, game_layout};
    VkPipelineLayoutCreateInfo layout_info = {};
    layout_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layout_info.setLayoutCount = static_cast<std::uint32_t>(sets.size());
    layout_info.pSetLayouts = sets.data();
    layout_info.pushConstantRangeCount = info.push_ranges != nullptr ? info.push_range_count : 0u;
    layout_info.pPushConstantRanges = info.push_ranges;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    if (g_vk.create_pipeline_layout(device, &layout_info, nullptr, &layout) != VK_SUCCESS) {
      Log("leaves: could not create the leaf trace's pipeline layout");
      return VK_NULL_HANDLE;
    }
    cache = {layout, base, cube_layout, game_layout};
    Log(std::format("leaves: see-through leaves trace ready ({}, the game's bindless set layout 0x{:X} as set 4)",
                    cube_layout != VK_NULL_HANDLE ? "with cubemap aiming" : "plain", Opaque(game_layout)));
    return layout;
  } catch (...) {
    return VK_NULL_HANDLE;
  }
}

// RTAO history (Dec 2), under g_scene_mutex at the SSR pass after the scene update: the game's motion vectors of
// this frame into this slot (detroit_rt_scene_motion), read by the next frame's RTAO history pass. The game's
// set 0 (its SSR set: constants, BaseMotionVectors) is still bound; sets 0-1 stay valid (same layout).
void RecordMotionCopy(VkCommandBuffer cb, std::uint32_t slot_index, const ReflectionTraceInfo& info) {
  const gpu_crash::Scope crash_mark(cb, gpu_crash::Pass::kRtMotionCopy);
  auto& sc = g_scene;
  auto& slot = sc.slots[slot_index];
  if (!AoMotionEnabled() || sc.motion_pipeline == VK_NULL_HANDLE || slot.motion.buffer == VK_NULL_HANDLE) return;
  // Dispatched over the larger of the motion vectors' size (RTAO probe 4) and the SSR pass's; the shader keeps
  // to the image's own size.
  const std::uint64_t desc = g_mv_image_desc.load(std::memory_order_relaxed);
  const std::uint32_t width = std::max(static_cast<std::uint32_t>(desc & 0xFFFFu), info.width);
  const std::uint32_t height = std::max(static_cast<std::uint32_t>((desc >> 16u) & 0xFFFFu), info.height);
  if (width == 0u || height == 0u) return;
  // This slot's buffer was last read by an AO pass two or more frames ago (ordered by the game's semaphores).
  g_vk.cmd_bind_pipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, sc.motion_pipeline);
  g_vk.cmd_bind_sets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, sc.layout, 2u, 1u, &slot.set, 0u, nullptr);
  g_vk.cmd_dispatch(cb, (width + 7u) / 8u, (height + 7u) / 8u, 1u);
  slot.motion_record = slot.record;
  ++g_motion_copies;
}

bool RecordReflectionScene(VkCommandBuffer command_buffer, const ReflectionTraceInfo& info, VkDescriptorSet* scene_set) {
  const gpu_crash::Scope crash_mark(command_buffer, gpu_crash::Pass::kRtReflections);
  if (!ReflectionsWanted() || command_buffer == VK_NULL_HANDLE || scene_set == nullptr) return false;
  try {
    const VkDevice device = g_device.load(std::memory_order_acquire);
    const std::lock_guard lock(g_scene_mutex);
    auto& sc = g_scene;
    if (!EnsureScene(device) || sc.layout == VK_NULL_HANDLE || sc.instances_pipeline == VK_NULL_HANDLE) return false;
    const auto slot_index = static_cast<std::uint32_t>(sc.frame++ % kSceneSlots);
    auto& slot = sc.slots[slot_index];
    slot.record = static_cast<std::uint32_t>(sc.frame & 0xFFFFFFFFull);
    slot.camera_kind = g_camera_kind_last.load(std::memory_order_relaxed);
    slot.camera_off_move = g_camera_off_move_last.load(std::memory_order_relaxed);
    slot.camera_off_turn = g_camera_off_turn_last.load(std::memory_order_relaxed);
    slot.camera_held = g_camera_held_last.load(std::memory_order_relaxed);
    slot.width = info.width;
    slot.height = info.height;
    slot.ghost_passes = false;
    slot.camera_valid = info.inv_view != nullptr && info.view != nullptr;
    if (slot.camera_valid) {
      std::memcpy(slot.camera_inv_view.data(), info.inv_view, 64u);
      std::memcpy(slot.camera_view.data(), info.view, 64u);
    }
    {
      const std::lock_guard ssr_lock(g_ssr_cbs_mutex);
      g_ssr_cbs[Opaque(command_buffer)] = slot_index;
    }
    ++sc.stats.ssr_records;
    ProbeNoteSsrRecordLocked(Opaque(command_buffer));  // cubemap probe: CPU record order (counter only)
    // Nothing built yet, or this slot never filled: the screen-space trace this frame.
    if (sc.fills == 0u || !slot.initialised) return false;
    RecordSceneUpdate(command_buffer, slot_index, sc.layout, sc.instances_pipeline, sc.ghost_clear_pipeline,
                      sc.ghost_budget_pipeline, sc.ghost_append_pipeline);
    slot.update_record = slot.record;  // RTAO: this frame's build is in the game's command buffer
    RecordMotionCopy(command_buffer, slot_index, info);  // RTAO history: this frame's motion vectors
    *scene_set = slot.set;
    ++sc.stats.ssr_traced;
    return true;
  } catch (...) {
    return false;
  }
}

void OnDeviceCreated(VkInstance instance, VkPhysicalDevice physical_device,
                     PFN_vkGetInstanceProcAddr get_instance_proc_addr, VkDevice device,
                     PFN_vkGetDeviceProcAddr get_device_proc_addr, PFN_vkSetDeviceLoaderData set_loader_data,
                     const VkDeviceCreateInfo* create_info, bool ray_tracing_enabled, const std::string& device_text) {
  // Albedo probe (Dec 2, log only, RtPocAlbedoProbe=1): independent of RtPoc's mode.
  try {
    albedo_probe::OnDeviceCreated(instance, physical_device, get_instance_proc_addr, device, get_device_proc_addr);
  } catch (...) {
  }
  if (!EnabledAtStartup() || get_device_proc_addr == nullptr) return;
  g_set_loader_data = set_loader_data;
  g_get_device_proc_addr = get_device_proc_addr;  // for the saved pipeline cache (Dec 7 2026)
  const auto load = [&](const char* name) { return get_device_proc_addr(device, name); };
#define RT_POC_LOAD(member, type, name) g_vk.member = reinterpret_cast<type>(load(name))
  RT_POC_LOAD(create_buffer, PFN_vkCreateBuffer, "vkCreateBuffer");
  RT_POC_LOAD(device_wait_idle, PFN_vkDeviceWaitIdle, "vkDeviceWaitIdle");
  RT_POC_LOAD(destroy_buffer, PFN_vkDestroyBuffer, "vkDestroyBuffer");
  RT_POC_LOAD(buffer_requirements, PFN_vkGetBufferMemoryRequirements, "vkGetBufferMemoryRequirements");
  RT_POC_LOAD(allocate_memory, PFN_vkAllocateMemory, "vkAllocateMemory");
  RT_POC_LOAD(free_memory, PFN_vkFreeMemory, "vkFreeMemory");
  RT_POC_LOAD(bind_buffer_memory, PFN_vkBindBufferMemory, "vkBindBufferMemory");
  RT_POC_LOAD(map_memory, PFN_vkMapMemory, "vkMapMemory");
  RT_POC_LOAD(buffer_address, PFN_vkGetBufferDeviceAddress, "vkGetBufferDeviceAddress");
  if (g_vk.buffer_address == nullptr) RT_POC_LOAD(buffer_address, PFN_vkGetBufferDeviceAddress, "vkGetBufferDeviceAddressKHR");
  RT_POC_LOAD(create_image, PFN_vkCreateImage, "vkCreateImage");
  RT_POC_LOAD(destroy_image, PFN_vkDestroyImage, "vkDestroyImage");
  RT_POC_LOAD(image_requirements, PFN_vkGetImageMemoryRequirements, "vkGetImageMemoryRequirements");
  RT_POC_LOAD(bind_image_memory, PFN_vkBindImageMemory, "vkBindImageMemory");
  RT_POC_LOAD(create_image_view, PFN_vkCreateImageView, "vkCreateImageView");
  RT_POC_LOAD(destroy_image_view, PFN_vkDestroyImageView, "vkDestroyImageView");
  RT_POC_LOAD(create_sampler, PFN_vkCreateSampler, "vkCreateSampler");
  RT_POC_LOAD(create_shader_module, PFN_vkCreateShaderModule, "vkCreateShaderModule");
  RT_POC_LOAD(destroy_shader_module, PFN_vkDestroyShaderModule, "vkDestroyShaderModule");
  RT_POC_LOAD(create_set_layout, PFN_vkCreateDescriptorSetLayout, "vkCreateDescriptorSetLayout");
  RT_POC_LOAD(create_pipeline_layout, PFN_vkCreatePipelineLayout, "vkCreatePipelineLayout");
  RT_POC_LOAD(create_compute_pipelines, PFN_vkCreateComputePipelines, "vkCreateComputePipelines");
  RT_POC_LOAD(create_descriptor_pool, PFN_vkCreateDescriptorPool, "vkCreateDescriptorPool");
  RT_POC_LOAD(allocate_descriptor_sets, PFN_vkAllocateDescriptorSets, "vkAllocateDescriptorSets");
  RT_POC_LOAD(update_descriptor_sets, PFN_vkUpdateDescriptorSets, "vkUpdateDescriptorSets");
  RT_POC_LOAD(create_query_pool, PFN_vkCreateQueryPool, "vkCreateQueryPool");
  RT_POC_LOAD(destroy_query_pool, PFN_vkDestroyQueryPool, "vkDestroyQueryPool");
  RT_POC_LOAD(cmd_write_as_properties, PFN_vkCmdWriteAccelerationStructuresPropertiesKHR,
              "vkCmdWriteAccelerationStructuresPropertiesKHR");
  RT_POC_LOAD(query_results, PFN_vkGetQueryPoolResults, "vkGetQueryPoolResults");
  RT_POC_LOAD(create_command_pool, PFN_vkCreateCommandPool, "vkCreateCommandPool");
  RT_POC_LOAD(allocate_command_buffers, PFN_vkAllocateCommandBuffers, "vkAllocateCommandBuffers");
  RT_POC_LOAD(reset_command_pool, PFN_vkResetCommandPool, "vkResetCommandPool");
  RT_POC_LOAD(begin_command_buffer, PFN_vkBeginCommandBuffer, "vkBeginCommandBuffer");
  RT_POC_LOAD(end_command_buffer, PFN_vkEndCommandBuffer, "vkEndCommandBuffer");
  RT_POC_LOAD(create_fence, PFN_vkCreateFence, "vkCreateFence");
  RT_POC_LOAD(fence_status, PFN_vkGetFenceStatus, "vkGetFenceStatus");
  RT_POC_LOAD(reset_fences, PFN_vkResetFences, "vkResetFences");
  RT_POC_LOAD(queue_submit, PFN_vkQueueSubmit, "vkQueueSubmit");
  RT_POC_LOAD(create_semaphore, PFN_vkCreateSemaphore, "vkCreateSemaphore");
  RT_POC_LOAD(destroy_semaphore, PFN_vkDestroySemaphore, "vkDestroySemaphore");
  RT_POC_LOAD(queue_wait_idle, PFN_vkQueueWaitIdle, "vkQueueWaitIdle");
  RT_POC_LOAD(queue_submit2, PFN_vkQueueSubmit2, "vkQueueSubmit2");
  if (g_vk.queue_submit2 == nullptr) RT_POC_LOAD(queue_submit2, PFN_vkQueueSubmit2, "vkQueueSubmit2KHR");
  RT_POC_LOAD(get_device_queue, PFN_vkGetDeviceQueue, "vkGetDeviceQueue");
  RT_POC_LOAD(cmd_barrier, PFN_vkCmdPipelineBarrier, "vkCmdPipelineBarrier");
  RT_POC_LOAD(cmd_bind_pipeline, PFN_vkCmdBindPipeline, "vkCmdBindPipeline");
  RT_POC_LOAD(cmd_bind_sets, PFN_vkCmdBindDescriptorSets, "vkCmdBindDescriptorSets");
  RT_POC_LOAD(cmd_dispatch, PFN_vkCmdDispatch, "vkCmdDispatch");
  RT_POC_LOAD(cmd_push_constants, PFN_vkCmdPushConstants, "vkCmdPushConstants");
  RT_POC_LOAD(cmd_fill_buffer, PFN_vkCmdFillBuffer, "vkCmdFillBuffer");
  RT_POC_LOAD(cmd_copy_buffer, PFN_vkCmdCopyBuffer, "vkCmdCopyBuffer");
  RT_POC_LOAD(cmd_reset_query_pool, PFN_vkCmdResetQueryPool, "vkCmdResetQueryPool");
  RT_POC_LOAD(cmd_timestamp, PFN_vkCmdWriteTimestamp, "vkCmdWriteTimestamp");
  RT_POC_LOAD(create_as, PFN_vkCreateAccelerationStructureKHR, "vkCreateAccelerationStructureKHR");
  RT_POC_LOAD(destroy_as, PFN_vkDestroyAccelerationStructureKHR, "vkDestroyAccelerationStructureKHR");
  RT_POC_LOAD(as_sizes, PFN_vkGetAccelerationStructureBuildSizesKHR, "vkGetAccelerationStructureBuildSizesKHR");
  RT_POC_LOAD(cmd_build_as, PFN_vkCmdBuildAccelerationStructuresKHR, "vkCmdBuildAccelerationStructuresKHR");
  RT_POC_LOAD(as_address, PFN_vkGetAccelerationStructureDeviceAddressKHR, "vkGetAccelerationStructureDeviceAddressKHR");
  RT_POC_LOAD(cmd_copy_as, PFN_vkCmdCopyAccelerationStructureKHR, "vkCmdCopyAccelerationStructureKHR");
#undef RT_POC_LOAD
  g_device.store(device, std::memory_order_release);
  if (ReflectionsWanted()) {
    try {
      ProbeLogDeviceFeatures(instance, physical_device, get_instance_proc_addr, create_info);  // cubemap probe
    } catch (...) {
    }
  }
  if (create_info != nullptr && create_info->pQueueCreateInfos != nullptr) {
    for (std::uint32_t i = 0u; i < create_info->queueCreateInfoCount; ++i) {
      g_queue_families.emplace_back(create_info->pQueueCreateInfos[i].queueFamilyIndex,
                                    create_info->pQueueCreateInfos[i].queueCount);
    }
  }
  if (get_instance_proc_addr != nullptr && physical_device != VK_NULL_HANDLE) {
    const auto memory = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(
        get_instance_proc_addr(instance, "vkGetPhysicalDeviceMemoryProperties"));
    const auto properties = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(
        get_instance_proc_addr(instance, "vkGetPhysicalDeviceProperties"));
    if (memory != nullptr) memory(physical_device, &g_memory_properties);
    g_memory_properties2 = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties2>(
        get_instance_proc_addr(instance, "vkGetPhysicalDeviceMemoryProperties2"));
    g_physical_device = physical_device;
    if (properties != nullptr) {
      VkPhysicalDeviceProperties p = {};
      properties(physical_device, &p);
      g_timestamp_period_ns = p.limits.timestampPeriod;
    }
  }
  if (!DeviceFeaturesWanted()) {
    Log("device created without ray tracing on purpose (RtPoc=" + std::to_string(ModeAtStartup())
        + ": draw records only)");
    return;
  }
  if (!ray_tracing_enabled) {
    Log("device created WITHOUT ray tracing: " + device_text);
    return;
  }
  const bool functions = g_vk.buffer_address != nullptr && g_vk.create_as != nullptr && g_vk.destroy_as != nullptr
                         && g_vk.as_sizes != nullptr && g_vk.cmd_build_as != nullptr && g_vk.as_address != nullptr;
  Log(std::format("device created with ray tracing ({}); ray-tracing functions {}; {} memory types, timestamp {:.2f} ns; "
                  "loader callback {}",
                  device_text, functions ? "loaded" : "MISSING", g_memory_properties.memoryTypeCount,
                  g_timestamp_period_ns, g_set_loader_data != nullptr ? "found" : "MISSING"));
  if (!functions) return;
  g_ray_tracing_ready.store(true, std::memory_order_release);
  // The game's buffers get device addresses only when the scene is going to be built.
  if (RecordsWanted()) g_buffer_hooks_ready.store(true, std::memory_order_release);
}

void OnDeviceDestroyed(VkDevice device) {
  if (!EnabledAtStartup() || g_device.load(std::memory_order_acquire) != device) return;
  g_ray_tracing_ready.store(false, std::memory_order_release);
  g_buffer_hooks_ready.store(false, std::memory_order_release);
  // Our own submits (scene builds, the RTAO-done signal) must be finished before what they use is freed; the game
  // waits for its own work, but Vulkan does not wait for ours (Dec 5 2026 overnight review).
  if (g_vk.device_wait_idle != nullptr) (void)g_vk.device_wait_idle(device);
  // The scene's structures and pools (Dec 5 2026 code review, Dec 2 Worth 26). The game has finished all its work
  // before destroying the device (Vulkan requires it). Still left to the driver: the slots' small buffers, pipelines,
  // build contexts.
  try {
    const std::lock_guard lock(g_scene_mutex);
    auto& sc = g_scene;
    if (g_vk.destroy_as != nullptr) {
      FreeResetLeftovers(device, true);
      // As ResetScene: dead entries' structures were already freed (eviction), so only living ones and the
      // placeholder (entry 0).
      for (std::size_t i = 0u; i < sc.blas.size(); ++i) {
        auto& blas = sc.blas[i];
        if (blas.handle != VK_NULL_HANDLE && (i == 0u || blas.alive)) g_vk.destroy_as(device, blas.handle, nullptr);
        blas.handle = VK_NULL_HANDLE;
      }
      for (const auto& r : sc.retired_structures) {
        if (r.handle != VK_NULL_HANDLE) g_vk.destroy_as(device, r.handle, nullptr);
      }
      sc.retired_structures.clear();
      PoolDestroy(device, sc.structures);
      PoolDestroy(device, sc.index_pool);
    }
  } catch (...) {
  }
  {
    const std::lock_guard lock(g_ao_done_mutex);
    if (g_ao_done_semaphore != VK_NULL_HANDLE && g_vk.destroy_semaphore != nullptr) {
      g_vk.destroy_semaphore(device, g_ao_done_semaphore, nullptr);
    }
    g_ao_done_semaphore = VK_NULL_HANDLE;
    g_ao_done_pending.store(false, std::memory_order_release);
    if (g_build_done_semaphore != VK_NULL_HANDLE && g_vk.destroy_semaphore != nullptr) {
      g_vk.destroy_semaphore(device, g_build_done_semaphore, nullptr);
    }
    g_build_done_semaphore = VK_NULL_HANDLE;
    g_build_done_pending.store(false, std::memory_order_release);
  }
  g_device.store(VK_NULL_HANDLE, std::memory_order_release);
}

void NoteBufferDestroyed(std::uint64_t buffer) {
  if (!RecordsWanted()) return;
  try {
    ForgetGameBuffer(buffer);
  } catch (...) {
  }
}

void NoteAoPassRecorded(std::uint64_t command_buffer) {
  if (command_buffer == 0u || !ReflectionsWanted() || !g_ray_tracing_ready.load(std::memory_order_acquire)) return;
  try {
    const std::uint64_t seq = g_probe_seq.fetch_add(1u, std::memory_order_relaxed) + 1u;
    g_ao_recorded_count.fetch_add(1u, std::memory_order_relaxed);
    const std::lock_guard lock(g_ao_probe_mutex);
    if (g_ao_recorded.size() >= 64u) {
      g_ao_recorded.erase(g_ao_recorded.begin());
      ++g_ao_unmatched;
    }
    g_ao_recorded.push_back({command_buffer, seq});
  } catch (...) {
  }
}

bool TakeAoScene(VkCommandBuffer command_buffer, void* params, AoSceneInfo* info) {
  if (info == nullptr) return false;
  *info = {};
  if (params != nullptr) std::memset(params, 0, kAoParamsBytes);  // invalid until the submit writes it
  if (command_buffer == VK_NULL_HANDLE || params == nullptr || !ReflectionsWanted()
      || !g_ray_tracing_ready.load(std::memory_order_acquire)) {
    return false;
  }
  try {
    const VkDevice device = g_device.load(std::memory_order_acquire);
    const std::lock_guard lock(g_scene_mutex);
    auto& sc = g_scene;
    if (!EnsureScene(device)) return false;
    info->set_layout = sc.set_layout;
    const auto& last = g_last_scene;
    // The last finished scene, unless its slot has been taken again since (its record changes at the SSR
    // record that takes it) or the RT world space restarted.
    if (!last.valid || sc.slots[last.slot].record != last.record
        || last.epoch != g_world_epoch.load(std::memory_order_acquire)) {
      ++g_ao_stats.no_scene;
      NoteStateChange(DiagState::kAo, 2, "RTAO: no finished RT scene (the game's AO is used)");
      if (SwitchReportOpen()) NoteSwitchEvent("AO: NOT traced (no finished scene; the game's AO)");
      return false;
    }
    // Nothing filled it lately (RT reflections off, Dec 4 2026): the game's AO, not a scene from long ago.
    const std::uint64_t now_ms = sssr::SteadyNowMs();
    if (now_ms > last.fill_ms && now_ms - last.fill_ms > sssr::GapLimitMs(kAoSceneMaxAgeMs)) {
      ++g_ao_stats.scene_too_old;
      NoteStateChange(DiagState::kAo, 3,
                      "RTAO: the last RT scene is too old (nothing filled it for over 250 ms; the game's AO is used)");
      if (SwitchReportOpen()) NoteSwitchEvent("AO: NOT traced (scene too old; the game's AO)");
      return false;
    }
    NoteStateChange(DiagState::kAo, 1, "RTAO: tracing the RT scene");
    AoParams entry;
    entry.params = params;
    entry.slot = last.slot;
    entry.record = last.record;
    entry.epoch = last.epoch;
    entry.view = last.view;
    entry.scene_held = sc.slots[last.slot].camera_held;
    {
      const std::lock_guard ssr_lock(g_ssr_cbs_mutex);
      g_ao_param_cbs[Opaque(command_buffer)] = entry;
    }
    ++g_ao_stats.taken;
    info->set = sc.slots[last.slot].set;
    return true;
  } catch (...) {
    return false;
  }
}

bool TakeSceneForPass(VkCommandBuffer command_buffer, void* params, AoSceneInfo* info) {
  if (info == nullptr) return false;
  *info = {};
  if (params != nullptr) std::memset(params, 0, 64u);  // invalid until the submit writes it
  if (command_buffer == VK_NULL_HANDLE || params == nullptr || !ReflectionsWanted()
      || !g_ray_tracing_ready.load(std::memory_order_acquire)) {
    return false;
  }
  try {
    const VkDevice device = g_device.load(std::memory_order_acquire);
    const std::lock_guard lock(g_scene_mutex);
    auto& sc = g_scene;
    if (!EnsureScene(device)) return false;
    info->set_layout = sc.set_layout;
    const auto& last = g_last_scene;
    if (!last.valid || sc.slots[last.slot].record != last.record
        || last.epoch != g_world_epoch.load(std::memory_order_acquire)) {
      return false;
    }
    const std::uint64_t now_ms = sssr::SteadyNowMs();  // as TakeAoScene: no scene from long ago
    if (now_ms > last.fill_ms && now_ms - last.fill_ms > sssr::GapLimitMs(kAoSceneMaxAgeMs)) return false;
    AoParams entry;
    entry.params = params;
    entry.history = false;
    entry.slot = last.slot;
    entry.record = last.record;
    entry.epoch = last.epoch;
    entry.view = last.view;
    {
      const std::lock_guard ssr_lock(g_ssr_cbs_mutex);
      g_ao_param_cbs[Opaque(command_buffer)] = entry;
    }
    info->set = sc.slots[last.slot].set;
    return true;
  } catch (...) {
    return false;
  }
}

// ---- RT sun shadows (Dec 2): settings, the axis probe and the log line -----------------------------------
std::atomic<int> g_shadow_live{-1};  // the F4 set: -1 by RtPocShadows, 0 off, 1 on
std::atomic<int> g_shadow_axes{-1};  // the conversion in use (0-3; -1 = not decided: the default, 0)
std::mutex g_shadow_stats_mutex;
std::array<std::uint64_t, kShadowStatWords> g_shadow_window = {};  // since the last log line
std::array<std::uint64_t, kShadowStatWords> g_shadow_total = {};   // since start (the axis choice)
std::uint64_t g_shadow_frames = 0u, g_shadow_no_scene = 0u, g_shadow_no_sun = 0u;

// ---- RT specular occlusion (Dec 2) ------------------------------------------------------------------------
std::atomic<int> g_spec_occ_live{-1};  // the F3 set: -1 by RtPocSpecOcc, 0 off, 1 on, 2 on + its debug view

int SpecularOcclusionMode() {
  static const bool on = ReadPresetValue("RtPocSpecOcc", 0.f) >= 0.5f;
  const int live = g_spec_occ_live.load(std::memory_order_relaxed);
  return live >= 0 ? live : (on ? 1 : 0);
}

void SetSpecularOcclusionLive(int mode) {
  g_spec_occ_live.store(std::clamp(mode, -1, 2), std::memory_order_relaxed);
}

std::atomic<float> g_spec_occ_radius_live{0.f};  // RT settings window (Dec 2 pm); 0 = the ini value

float SpecularOcclusionRadius() {
  static const float metres = std::clamp(ReadPresetValue("RtPocSpecOccRadius", 1.5f), 0.2f, 25.f);
  const float live = g_spec_occ_radius_live.load(std::memory_order_relaxed);
  return live > 0.f ? std::clamp(live, 0.2f, 25.f) : metres;
}

void SetSpecularOcclusionRadius(float metres) { g_spec_occ_radius_live.store(metres, std::memory_order_relaxed); }

bool GiProbeEnabled() {
  // Log only (its rays light nothing): test build only (Dec 3 2026).
  if constexpr (!renodx::games::detroitbecomehuman::kTestLogs) return false;
  static const bool on = ReadPresetValue("RtPocGiProbe", 1.f) >= 0.5f;
  return on;
}

// ---- RT GI (Dec 2) ----------------------------------------------------------------------------------------
std::atomic<int> g_gi_live{-1};  // the F2 set: -1 by RtPocGi, 0 off, 1 on

bool GiAvailable() {
  // Dec 2 pm (RT settings window): made whenever ray tracing runs, so the window can switch RT GI on live.
  // Dec 3 2026 (the author: ray tracing switched off must cost nothing): only when ray tracing starts at all, so a leftover
  // RtPocGi=1 with the switch off makes no RT GI image or pipeline.
  static const bool on = EnabledAtStartup() && (ReadPresetValue("RtPocGi", 0.f) >= 0.5f || ReflectionsWanted());
  return on;
}

bool GiEnabled() {
  if (!GiAvailable()) return false;
  const int live = g_gi_live.load(std::memory_order_relaxed);
  return live < 0 || live == 1;
}

void SetGiLive(int mode) { g_gi_live.store(std::clamp(mode, -1, 1), std::memory_order_relaxed); }

std::uint32_t GiRays() {
  static const auto rays = static_cast<std::uint32_t>(std::clamp(ReadPresetValue("RtPocGiRays", 2.f), 1.f, 8.f) + 0.5f);
  return rays;
}

std::uint32_t GiDivisor() {
  static const auto divisor =
      static_cast<std::uint32_t>(std::clamp(ReadPresetValue("RtPocGiDivisor", 2.f), 1.f, 4.f) + 0.5f);
  return divisor;
}

std::atomic<int> g_game_normals_live{-1};

bool GameNormalsEnabled() {
  static const bool on = ReadPresetValue("RtPocGameNormals", 1.f) >= 0.5f;
  const int live = g_game_normals_live.load(std::memory_order_relaxed);
  return live >= 0 ? live == 1 : on;
}

void SetGameNormalsLive(int mode) { g_game_normals_live.store(std::clamp(mode, -1, 1), std::memory_order_relaxed); }

// RT GI noise (Dec 2, the author: "the gi is really noisy"): Hilbert + R2 ray directions and a per-pixel frame count
// history (Microsoft's RTAO temporal supersampling) in place of white-noise rays and SSGI's 3x3-clipped blend.
std::atomic<int> g_gi_denoise_live{-1};

bool GiDenoiseEnabled() {
  // Default Old (0) since Dec 5 2026: with the seamless gather the author picked it ("i think we perfected it").
  static const bool on = ReadPresetValue("RtPocGiDenoise", 0.f) >= 0.5f;
  const int live = g_gi_denoise_live.load(std::memory_order_relaxed);
  return live >= 0 ? live == 1 : on;
}

void SetGiDenoiseLive(int mode) { g_gi_denoise_live.store(std::clamp(mode, -1, 1), std::memory_order_relaxed); }

// SVGF (DGI's GI denoiser, shared plumbing) on RT GI whatever the menu's "GI Denoiser" says: the test of Dec 2 pm
// showed the temporal pass alone leaves a few dark specks that SVGF removes (~0.6 ms).
std::atomic<int> g_gi_svgf_live{-1};

bool GiSvgfEnabled() {
  static const bool on = ReadPresetValue("RtPocGiSvgf", 1.f) >= 0.5f;
  const int live = g_gi_svgf_live.load(std::memory_order_relaxed);
  return live >= 0 ? live == 1 : on;
}

void SetGiSvgfLive(int mode) { g_gi_svgf_live.store(std::clamp(mode, -1, 1), std::memory_order_relaxed); }

// RT GI pre-blur (Dec 3, the author: "the GI is very noisy"): NRD's ReBLUR / ReLAX pre-pass in detroit_rt_gi_import.
std::atomic<int> g_gi_prefilter_live{-1};
std::atomic<float> g_gi_prefilter_radius_live{0.f};  // 0 = the ini value

bool GiPrefilterEnabled() {
  // Off by default (Dec 4): measured in the Hostage hallway it did not calm the GI (the same or more change per
  // frame, with or without history), and blurring long histories left cloudy patches.
  static const bool on = ReadPresetValue("RtPocGiPrefilter", 0.f) >= 0.5f;
  const int live = g_gi_prefilter_live.load(std::memory_order_relaxed);
  return live >= 0 ? live == 1 : on;
}

void SetGiPrefilterLive(int mode) { g_gi_prefilter_live.store(std::clamp(mode, -1, 1), std::memory_order_relaxed); }

float GiPrefilterRadius() {
  static const float radius = std::clamp(ReadPresetValue("RtPocGiPrefilterRadius", 3.f), 0.5f, 8.f);
  const float live = g_gi_prefilter_radius_live.load(std::memory_order_relaxed);
  return live > 0.f ? std::clamp(live, 0.5f, 8.f) : radius;
}

void SetGiPrefilterRadius(float radius) {
  g_gi_prefilter_radius_live.store(std::isfinite(radius) ? std::max(radius, 0.f) : 0.f, std::memory_order_relaxed);
}

// RT GI spike filter (Dec 4, the author: "fine grain / speckle", dark rooms): in detroit_rt_gi_import, each RT sample is
// held to its brightest neighbouring sample (RtPocGiSpikes, default 0). Measured Dec 4 (Hostage hallway and elevator,
// still, history reset every frame, and the author's own view): no less change from frame to frame, and the bounce light
// ~5 % darker. the author's grain was gone without it (likely the memory tidy-up fix, defrag_alias_fix.hpp), so it stays Off.
std::atomic<int> g_gi_spikes_live{-1};

bool GiSpikeFilterEnabled() {
  static const bool on = ReadPresetValue("RtPocGiSpikes", 0.f) >= 0.5f;
  const int live = g_gi_spikes_live.load(std::memory_order_relaxed);
  return live >= 0 ? live == 1 : on;
}

void SetGiSpikeFilterLive(int mode) { g_gi_spikes_live.store(std::clamp(mode, -1, 1), std::memory_order_relaxed); }

// RT GI unknown light (Dec 4 2026; the author: camera cuts show "Lighting shifts"): a GI pixel without any known colour
// keeps its history instead of taking black (detroit_rt_gi_import, detroit_ssgi_temporal). Default on;
// dgi-gi-test.txt "unknown=0|1" (test builds).
std::atomic<bool> g_gi_keep_unknown_live{true};

bool GiKeepUnknown() { return g_gi_keep_unknown_live.load(std::memory_order_relaxed); }

void SetGiKeepUnknownLive(bool on) { g_gi_keep_unknown_live.store(on, std::memory_order_relaxed); }

// RT GI seamless gather (Dec 5 2026; rt_poc.hpp). On by default (the author: "i think we perfected it"): RtPocGiGather
// (1) and its radius RtPocGiGatherRadius (5 RT samples, 0.5-8); test words "gather=0|1" and "radius=R".
std::atomic<int> g_gi_gather_live{-1};
bool GiGatherEnabled() {
  static const bool on = ReadPresetValue("RtPocGiGather", 1.f) >= 0.5f;
  const int live = g_gi_gather_live.load(std::memory_order_relaxed);
  return live >= 0 ? live == 1 : on;
}
void SetGiGatherLive(bool on) { g_gi_gather_live.store(on ? 1 : 0, std::memory_order_relaxed); }
float GiGatherRadius() {
  static const float radius = std::clamp(ReadPresetValue("RtPocGiGatherRadius", 5.f), 0.5f, 8.f);
  const float live = g_gi_prefilter_radius_live.load(std::memory_order_relaxed);
  return live > 0.f ? std::clamp(live, 0.5f, 8.f) : radius;
}

// The history length at which the pre-blur has faded out (ReLAX's history fix; RtPocGiFixFrames, 8, 1-64).
std::atomic<float> g_gi_fix_frames_live{0.f};  // 0 = the ini value

float GiPrefilterFixFrames() {
  static const float frames = std::clamp(ReadPresetValue("RtPocGiFixFrames", 8.f), 1.f, 64.f);
  const float live = g_gi_fix_frames_live.load(std::memory_order_relaxed);
  return live > 0.f ? std::clamp(live, 1.f, 64.f) : frames;
}

void SetGiPrefilterFixFrames(float frames) {
  g_gi_fix_frames_live.store(std::isfinite(frames) ? std::max(frames, 0.f) : 0.f, std::memory_order_relaxed);
}

// Test file only: a camera cut every N GI frames (the GI history dropped), so a recording shows what the GI looks
// like right after the game's many camera cuts. 0 = off (always, outside the test).
std::atomic<int> g_gi_cut_every{0};
std::atomic<std::uint32_t> g_gi_cut_counter{0u};

void SetGiCutEvery(int frames) { g_gi_cut_every.store(std::clamp(frames, 0, 1000), std::memory_order_relaxed); }
int GiCutEvery() { return g_gi_cut_every.load(std::memory_order_relaxed); }

bool GiHistoryCutNow() {
  const int every = g_gi_cut_every.load(std::memory_order_relaxed);
  if (every <= 0) return false;
  return g_gi_cut_counter.fetch_add(1u, std::memory_order_relaxed) % static_cast<std::uint32_t>(every) == 0u;
}

// Camera switches (Dec 4 2026, the author: "darkening is fixed, but reflections seem to bring it back"): the game confirms
// a camera jump one frame late (ssr_capture.hpp jump_held), so the RT GI traced at the held frame used the old
// camera's scene against the new view, and the game's own history reset (that same frame) kept it as the first
// sample. At the confirmed jump (kind 3) the GI history is dropped again, as the RT denoiser's late restart does.
// Test builds' dgi-refl-test.txt "gicut=0" turns it off.
std::atomic<bool> g_gi_cut_late_live{true};
std::atomic<std::uint32_t> g_gi_cuts_late{0u};  // for the log

bool GiCutLateNow() {
  if (!g_gi_cut_late_live.load(std::memory_order_relaxed)) return false;
  if (g_camera_kind_last.load(std::memory_order_relaxed) != 3u) return false;
  g_gi_cuts_late.fetch_add(1u, std::memory_order_relaxed);
  return true;
}

bool GiCutLate() { return g_gi_cut_late_live.load(std::memory_order_relaxed); }
void SetGiCutLateLive(bool on) { g_gi_cut_late_live.store(on, std::memory_order_relaxed); }

std::atomic<std::uint32_t> g_gi_frames_live{0u};  // RT settings window; 0 = the ini value

std::uint32_t GiMaxFrames() {
  static const auto frames =
      static_cast<std::uint32_t>(std::clamp(ReadPresetValue("RtPocGiFrames", 32.f), 4.f, 255.f) + 0.5f);
  const std::uint32_t live = g_gi_frames_live.load(std::memory_order_relaxed);
  return live != 0u ? std::clamp(live, 4u, 255u) : frames;
}

void SetGiMaxFrames(std::uint32_t frames) { g_gi_frames_live.store(frames, std::memory_order_relaxed); }

// RT GI's own composite values (Dec 2 pm, the author: RT options independent of the other DGI features): used by the GI
// composite while RT GI runs instead of the Global Illumination menu's (SSGI's) values.
std::atomic<float> g_gi_intensity{1.f};
std::atomic<float> g_gi_fade_distance{80.f};
std::atomic<float> g_gi_bounce_limit{2.f};
std::atomic<int> g_gi_view{0};

float GiIntensity() { return g_gi_intensity.load(std::memory_order_relaxed); }
float GiFadeDistance() { return g_gi_fade_distance.load(std::memory_order_relaxed); }
float GiBounceLimit() { return g_gi_bounce_limit.load(std::memory_order_relaxed); }
int GiView() { return g_gi_view.load(std::memory_order_relaxed); }
void SetGiComposite(float intensity, float fade_distance, float bounce_limit, int view) {
  g_gi_intensity.store(std::max(intensity, 0.f), std::memory_order_relaxed);
  g_gi_fade_distance.store(std::max(fade_distance, 0.f), std::memory_order_relaxed);
  g_gi_bounce_limit.store(std::max(bounce_limit, 0.f), std::memory_order_relaxed);
  g_gi_view.store(std::clamp(view, 0, 4), std::memory_order_relaxed);  // 4 Glass Show-Through (Dec 5 2026)
}

// RT sun shadows' own values (Dec 2 pm): strength, debug view and the flicker filter (detroit_contact_history).
std::atomic<float> g_shadow_strength{1.f};
std::atomic<int> g_shadow_view{0};
std::atomic<bool> g_shadow_filter{true};

float ShadowStrength() { return g_shadow_strength.load(std::memory_order_relaxed); }
int ShadowView() { return g_shadow_view.load(std::memory_order_relaxed); }
bool ShadowFilterEnabled() { return g_shadow_filter.load(std::memory_order_relaxed); }
void LogText(const std::string& text) { Log(text); }

void SetShadowOptions(float strength, int view, bool filter) {
  g_shadow_strength.store(std::clamp(strength, 0.f, 1.f), std::memory_order_relaxed);
  g_shadow_view.store(std::clamp(view, 0, 3), std::memory_order_relaxed);
  g_shadow_filter.store(filter, std::memory_order_relaxed);
}

void NoteGiTime(double ms) {
  if (!(ms >= 0.0) || ms > 100.0) return;
  g_gi_time_us.fetch_add(static_cast<std::uint64_t>(ms * 1000.0 + 0.5), std::memory_order_relaxed);
  g_gi_time_samples.fetch_add(1u, std::memory_order_relaxed);
}

bool ShadowsEnabled() {
  // Dec 3 2026 (the author: ray tracing switched off must cost nothing): without a ray-tracing device there is no RT scene
  // to trace, so a leftover RtPocShadows=1 must not run the contact-shadow passes and the sun capture for nothing.
  if (!ReflectionDeviceReady()) return false;
  static const bool on = ReadPresetValue("RtPocShadows", 0.f) >= 0.5f;
  const int live = g_shadow_live.load(std::memory_order_relaxed);
  return live >= 0 ? live == 1 : on;
}

void SetShadowsLive(int mode) { g_shadow_live.store(std::clamp(mode, -1, 1), std::memory_order_relaxed); }

bool SunTakeoverWanted() {
  static const bool on = RecordsWanted() && DeviceFeaturesWanted() && ReadPresetValue("RtPocSunTakeover", 0.f) >= 0.5f
                         && ReadPresetValue("RtPocShadows", 0.f) >= 0.5f;
  return on;
}

VkSampler SunTakeoverSampler(VkSampler game) {
  if (game == VK_NULL_HANDLE || !SunTakeoverWanted()) return VK_NULL_HANDLE;
  const std::uint64_t ours = g_takeover_sampler.load(std::memory_order_acquire);
  if (ours == 0u || ours == Opaque(game)) return VK_NULL_HANDLE;
  {
    const std::lock_guard lock(g_takeover_mutex);
    if (!g_compare_samplers.contains(Opaque(game))) return VK_NULL_HANDLE;
  }
  if (g_takeover_swaps.fetch_add(1u, std::memory_order_relaxed) == 0u) {
    Log("sun takeover: on: the game's sun shadow maps now read \"lit\" in its own shaders (first descriptor swapped); "
        "the RT sun shadows alone shadow the sun until the game restarts");
  }
  return FromOpaque<VkSampler>(ours);
}

bool SunTakeoverActive() { return g_takeover_swaps.load(std::memory_order_relaxed) != 0u; }

bool LeavesWanted() {
  static const bool on = ReflectionsWanted() && DeviceFeaturesWanted() && ReadPresetValue("RtPocLeaves", 1.f) >= 0.5f;
  return on;
}

float ShadowAngleDegrees() {
  static const float degrees = std::clamp(ReadPresetValue("RtPocShadowAngle", 0.53f), 0.f, 10.f);
  return degrees;
}

int ShadowAxes() {
  static const int forced = static_cast<int>(std::clamp(ReadPresetValue("RtPocShadowAxes", -1.f), -1.f, 3.f));
  if (forced >= 0) return forced;
  const int chosen = g_shadow_axes.load(std::memory_order_relaxed);
  return chosen >= 0 ? chosen : 0;
}

// Spike finder (Dec 2 pm; the author's park picture: "a big shadow popped in for a second on the ground"): per frame, the
// share of traced pixels in RT shadow (word 9 / 8); the window keeps its mean, lowest and highest, and the frames
// where it rose or fell by more than 5 points from the frame before. Until Dec 2 ~3:10 pm it also tracked word 10 / 8
// ("new shadows") per frame, but word 10 counts only on axis-probe frames (every 8th): its "spikes every 8th frame"
// were that schedule, not the shadows.
struct ShadowSpikes {
  double shadow_sum = 0.0, shadow_min = 101.0, shadow_max = 0.0, rise_max = 0.0, fall_max = 0.0;
  double last_shadow = -1.0;
  std::uint32_t frames = 0u, rises = 0u, falls = 0u;
};
ShadowSpikes g_shadow_spikes;
// Sun direction check (NoteSunDirection; logged with the "RT shadows:" line).
struct SunSteps {
  std::array<float, 3> prev1 = {}, prev2 = {};
  std::array<float, 3> accepted = {};  // the last sun not held
  std::uint32_t have = 0u;
  bool have_accepted = false;
  std::uint32_t held_run = 0u;  // frames held in a row
  std::uint32_t frames = 0u, turns = 0u, outliers = 0u, held = 0u;
  double turn_max = 0.0, outlier_max = 0.0;
  std::array<std::uint32_t, 5> camera = {};  // frames by camera state (NoteSunDirection)
  // The same in world space (Dec 5 2026, review Fix 20): the last frame's sun and the last accepted one, when known.
  std::array<float, 3> world_prev = {}, world_accepted = {};
  bool have_world_prev = false, have_world_accepted = false;
};
SunSteps g_sun_steps;  // under g_shadow_stats_mutex
// Hold (Dec 2 ~3:30 pm; ours): the sun turned more than this from both the last frame's and the last accepted one.
constexpr double kSunHoldDegrees = 10.0;
constexpr std::uint32_t kSunHoldMaxRun = 2u;

bool ShadowAxisTestEnabled() {
  static const bool enabled = ReadPresetValue("RtPocShadowAxisTest", 0.f) >= 0.5f;
  return enabled;
}

float ShadowFadeLimit() {
  static const float limit = std::clamp(ReadPresetValue("RtPocShadowFade", 0.25f), 0.01f, 1.f);
  return limit;
}

bool NoteSunDirection(const float* direction, int camera_state, const float* world_direction) {
  if (direction == nullptr) return false;
  const std::array<float, 3> now = {direction[0], direction[1], direction[2]};
  if (!(std::isfinite(now[0]) && std::isfinite(now[1]) && std::isfinite(now[2]))) return false;
  const auto angle = [](const std::array<float, 3>& a, const std::array<float, 3>& b) {
    const double d = std::clamp(static_cast<double>(a[0]) * b[0] + static_cast<double>(a[1]) * b[1]
                                    + static_cast<double>(a[2]) * b[2],
                                -1.0, 1.0);
    return std::acos(d) * 57.29577951308232;
  };
  const std::lock_guard lock(g_shadow_stats_mutex);
  auto& s = g_sun_steps;
  ++s.frames;
  ++s.camera[static_cast<std::size_t>(std::clamp(camera_state, 0, 4))];
  if (s.have >= 1u) {
    const double step = angle(now, s.prev1);
    if (step > 2.0) {
      ++s.turns;
      s.turn_max = std::max(s.turn_max, step);
    }
    if (s.have >= 2u) {
      // The frame before was an outlier: it turned more than 2 deg away from the one before it, and this frame is
      // back within half of that.
      const double away = angle(s.prev1, s.prev2);
      const double back = angle(now, s.prev2);
      if (away > 2.0 && back < 0.5 * away) {
        ++s.outliers;
        s.outlier_max = std::max(s.outlier_max, away);
      }
    }
  }
  // Hold: the sun jumped away from both the last frame's and the last accepted one (a capture of another camera's
  // pass, see the check above; the Dec 2 3:18 pm park test logged one-frame outliers of 24-89 deg). Such a frame
  // keeps last frame's shadows (moved with the motion vectors). A real cut: the next frame agrees with this one and
  // is accepted; at most kSunHoldMaxRun frames are held in a row.
  // With the frame's own camera (camera_state 1-3, code review Dec 2) the sun is already in this frame's view: a jump
  // is a real cut or turn, never another camera's capture, so nothing is held.
  // In world space when this frame's and the stored suns' cameras are known (Dec 5 2026, review Fix 20): the view-space
  // directions also differ by the camera's own turn, so a fast turn without a frame camera was held as a jump.
  std::array<float, 3> world = {};
  bool world_known = false;
  if (world_direction != nullptr && std::isfinite(world_direction[0]) && std::isfinite(world_direction[1])
      && std::isfinite(world_direction[2])) {
    world = {world_direction[0], world_direction[1], world_direction[2]};
    world_known = true;
  }
  bool hold = false;
  if (camera_state == 0 && s.have >= 1u && s.have_accepted && s.held_run < kSunHoldMaxRun) {
    if (world_known && s.have_world_prev && s.have_world_accepted) {
      hold = angle(world, s.world_prev) > kSunHoldDegrees && angle(world, s.world_accepted) > kSunHoldDegrees;
    } else {
      hold = angle(now, s.prev1) > kSunHoldDegrees && angle(now, s.accepted) > kSunHoldDegrees;
    }
  }
  if (hold) {
    ++s.held_run;
    ++s.held;
  } else {
    s.held_run = 0u;
    s.accepted = now;
    s.have_accepted = true;
    s.world_accepted = world;
    s.have_world_accepted = world_known;
  }
  s.world_prev = world;
  s.have_world_prev = world_known;
  s.prev2 = s.prev1;
  s.prev1 = now;
  s.have = std::min(s.have + 1u, 2u);
  return hold;
}

void NoteShadowFrame(const std::uint32_t* deltas, bool traced, bool sun, bool scene) {
  // Test builds: the state, and the open camera switch report (before g_shadow_stats_mutex: g_diag_mutex goes last).
  if (!sun) {
    NoteStateChange(DiagState::kShadows, 2,
                    "RT sun shadows: no sun in this scene (indoors or night): nothing to trace, the game's shadows");
  } else if (!scene) {
    NoteStateChange(DiagState::kShadows, 3, "RT sun shadows: sun, but no finished RT scene: nothing traced");
  } else {
    NoteStateChange(DiagState::kShadows, 1, "RT sun shadows: tracing");
  }
  if (SwitchReportOpen()) {
    NoteSwitchEvent(!sun ? "shadows: no sun" : (!scene ? "shadows: NO finished scene" : "shadows: traced"));
  }
  const std::lock_guard lock(g_shadow_stats_mutex);
  ++g_shadow_frames;
  if (!sun) ++g_shadow_no_sun;
  if (sun && !scene) ++g_shadow_no_scene;
  if (!traced || deltas == nullptr) return;
  for (std::size_t i = 0u; i < kShadowStatWords; ++i) {
    g_shadow_window[i] += deltas[i];
    g_shadow_total[i] += deltas[i];
  }
  if (deltas[8] != 0u) {
    auto& s = g_shadow_spikes;
    const double shadow = std::min(100.0 * static_cast<double>(deltas[9]) / static_cast<double>(deltas[8]), 100.0);
    if (s.last_shadow >= 0.0) {
      const double change = shadow - s.last_shadow;
      if (change > 5.0) {
        ++s.rises;
        s.rise_max = std::max(s.rise_max, change);
      } else if (change < -5.0) {
        ++s.falls;
        s.fall_max = std::max(s.fall_max, -change);
      }
    }
    s.last_shadow = shadow;
    s.shadow_sum += shadow;
    s.shadow_min = std::min(s.shadow_min, shadow);
    s.shadow_max = std::max(s.shadow_max, shadow);
    ++s.frames;
  }
}

// At present (with the RTAO line): the 5-s "RT shadows:" line, and the axis choice (ours; the probe the author asked
// for): which of the 4 axis conversions between the contact-shadow pass's view space and the RT scene agrees best
// with the game's own sun shadow map, on pixels facing the sun where that map is clearly lit or clearly shadowed.
void LogShadowStats() {
  static std::uint64_t last_ms = 0u;
  const std::uint64_t now = NowMs();
  if (last_ms == 0u) last_ms = now;
  if (now - last_ms < 5000u) return;
  last_ms = now;
  std::array<std::uint64_t, kShadowStatWords> w = {};
  std::array<std::uint64_t, kShadowStatWords> t = {};
  std::uint64_t frames = 0u, no_scene = 0u, no_sun = 0u;
  ShadowSpikes spikes;
  SunSteps sun_steps;
  {
    const std::lock_guard lock(g_shadow_stats_mutex);
    w = g_shadow_window;
    t = g_shadow_total;
    frames = g_shadow_frames;
    no_scene = g_shadow_no_scene;
    no_sun = g_shadow_no_sun;
    g_shadow_window = {};
    g_shadow_frames = g_shadow_no_scene = g_shadow_no_sun = 0u;
    spikes = g_shadow_spikes;
    const double keep_shadow = g_shadow_spikes.last_shadow;
    g_shadow_spikes = {};
    g_shadow_spikes.last_shadow = keep_shadow;
    sun_steps = g_sun_steps;
    g_sun_steps.frames = g_sun_steps.turns = g_sun_steps.outliers = g_sun_steps.held = 0u;
    g_sun_steps.camera = {};
    g_sun_steps.turn_max = g_sun_steps.outlier_max = 0.0;
  }
  if (spikes.frames != 0u) {
    TestLog(std::format("RT shadows per frame ({} frames): pixels in RT shadow mean {:.1f} %, lowest {:.1f} %, highest "
                    "{:.1f} %; rose by more than 5 points from the frame before {} times (largest {:.1f}), fell {} "
                    "times (largest {:.1f})",
                    spikes.frames, spikes.shadow_sum / spikes.frames, spikes.shadow_min, spikes.shadow_max, spikes.rises,
                    spikes.rise_max, spikes.falls, spikes.fall_max));
  }
  if (sun_steps.frames != 0u) {
    TestLog(std::format("RT shadows sun check ({} frames): the sun's direction turned more than 2 deg from the frame before "
                    "{} times (largest {:.1f} deg); one-frame outliers (turned away, back the next frame) {} (largest "
                    "{:.1f} deg); frames held (kept last frame's shadows) {}; the sun: this frame's snapshot {}, the "
                    "last capture: this frame's camera {}, an older frame's {}, another view's {}, no frame camera {}",
                    sun_steps.frames, sun_steps.turns, sun_steps.turn_max, sun_steps.outliers, sun_steps.outlier_max,
                    sun_steps.held, sun_steps.camera[4], sun_steps.camera[1], sun_steps.camera[2], sun_steps.camera[3],
                    sun_steps.camera[0]));
  }
  {
    const std::uint64_t traced = g_spec_occ_traced.exchange(0u, std::memory_order_relaxed);
    const std::uint64_t dimmed = g_spec_occ_pixels.exchange(0u, std::memory_order_relaxed);
    const std::uint64_t share = g_spec_occ_share.exchange(0u, std::memory_order_relaxed);
    if (traced != 0u) {
      TestLog(std::format("RT specular occlusion: {} (radius {:.1f} m); dimmed {:.2f} % of the reflection pixels traced, by "
                      "{:.1f} % of their reflection on average",
                      SpecularOcclusionMode() == 0 ? "off" : "on", SpecularOcclusionRadius(),
                      100.0 * static_cast<double>(dimmed) / static_cast<double>(traced),
                      dimmed != 0u ? 100.0 * static_cast<double>(share) / 255.0 / static_cast<double>(dimmed) : 0.0));
    }
  }
  {
    std::array<std::uint64_t, 8> gi = {};
    for (std::size_t i = 0u; i < gi.size(); ++i) gi[i] = g_gi_probe[i].exchange(0u, std::memory_order_relaxed);
    if (gi[7] != 0u) {
      const double rays = static_cast<double>(gi[7]);
      const auto pct = [&](std::size_t i) { return 100.0 * static_cast<double>(gi[i]) / rays; };
      TestLog(std::format("RT GI probe: {} diffuse rays (one pixel in 64 per frame, any surface); coloured by the screen "
                      "{:.1f} %, the colour memory {:.1f} %, object / surface colours {:.1f} %, the sky and distance map "
                      "{:.1f} %, another source {:.1f} %; hit without colour {:.1f} %; nothing within reach {:.1f} %",
                      gi[7], pct(0), pct(1), pct(2), pct(3), pct(4), pct(5), pct(6)));
    }
  }
  {
    std::array<std::uint64_t, 12> gi = {};
    for (std::size_t i = 0u; i < gi.size(); ++i) gi[i] = g_gi_stats[i].exchange(0u, std::memory_order_relaxed);
    const std::uint64_t time_us = g_gi_time_us.exchange(0u, std::memory_order_relaxed);
    const std::uint64_t time_samples = g_gi_time_samples.exchange(0u, std::memory_order_relaxed);
    if (gi[0] != 0u) {
      const double rays = static_cast<double>(std::max<std::uint64_t>(gi[1] + gi[2] + gi[3], 1u));
      const auto pct = [&](std::size_t i) { return 100.0 * static_cast<double>(gi[i]) / rays; };
      TestLog(std::format("RT GI: {} ({} rays per sample, one sample per {}x{} reflection-pass pixels); {} samples in 5 s; "
                      "rays coloured {:.1f} % (held to the light cap {:.1f} %), hit without colour {:.1f} % (left out), "
                      "nothing within reach or sky {:.1f} % (no light); GPU time {:.2f} ms ({} frames); spike filter {}, pre-blur {} (radius {:.1f})",
                      GiEnabled() ? "on" : "off", GiRays(), GiDivisor(), GiDivisor(), gi[0], pct(1), pct(4), pct(2),
                      pct(3),
                      time_samples != 0u ? static_cast<double>(time_us) / 1000.0 / static_cast<double>(time_samples)
                                         : 0.0,
                      time_samples, GiSpikeFilterEnabled() ? "on" : "off", GiPrefilterEnabled() ? "on" : "off",
                      GiPrefilterRadius()));
      const auto share = [](std::uint64_t part, std::uint64_t whole) {
        return whole != 0u ? 100.0 * static_cast<double>(part) / static_cast<double>(whole) : 0.0;
      };
      TestLog(std::format("RT GI normals: the game's flagged {:.1f} %, the game's unflagged (has a specular colour) {:.1f} %, "
                      "depth-built {:.1f} % of samples; within 45 deg of the depth-built normal: flagged {:.1f} % of {}, "
                      "unflagged {:.1f} % of {}",
                      share(gi[5], gi[0]), share(gi[6], gi[0]), share(gi[7], gi[0]), share(gi[9], gi[8]), gi[8],
                      share(gi[11], gi[10]), gi[10]));
    } else if (time_samples != 0u) {
      // Dec 5 2026: the counters above come with the reflection pass's frame check, which reads nothing while no
      // reflection pixel is traced; the GI pass's own time still comes, so it is logged alone.
      TestLog(std::format("RT GI: GPU time {:.2f} ms ({} frames, {} rays per sample, seamless gather {})",
                          static_cast<double>(time_us) / 1000.0 / static_cast<double>(time_samples), time_samples,
                          GiRays(), GiGatherEnabled() ? "on" : "off"));
    }
    const std::uint32_t gi_cuts = g_gi_cuts_late.exchange(0u, std::memory_order_relaxed);
    if (gi_cuts != 0u || !g_gi_cut_late_live.load(std::memory_order_relaxed)) {
      TestLog(std::format("RT GI: history dropped again at {} confirmed camera jumps (one frame after the game's own "
                          "reset; gicut {})",
                          gi_cuts, g_gi_cut_late_live.load(std::memory_order_relaxed) ? "on" : "off"));
    }
  }
  if (frames == 0u) return;
  std::array<double, 4> total_agree = {};
  std::string agree_text;
  for (std::size_t v = 0u; v < 4u; ++v) {
    const double wa =
        w[v * 2u + 1u] != 0u ? 100.0 * static_cast<double>(w[v * 2u]) / static_cast<double>(w[v * 2u + 1u]) : 0.0;
    total_agree[v] =
        t[v * 2u + 1u] != 0u ? 100.0 * static_cast<double>(t[v * 2u]) / static_cast<double>(t[v * 2u + 1u]) : 0.0;
    agree_text += std::format("{}{}: {:.1f} % ({:.1f} % of {} since start)", v == 0u ? "" : ", ", v, wa,
                              total_agree[v], t[v * 2u + 1u]);
  }
  // Choose: every conversion has at least 200k test pixels and the best beats the second by 3 points.
  std::string choice = "not decided yet";
  bool enough = true;
  for (std::size_t v = 0u; v < 4u; ++v) enough = enough && t[v * 2u + 1u] >= 200000u;
  if (enough) {
    std::array<std::size_t, 4> order = {0u, 1u, 2u, 3u};
    std::sort(order.begin(), order.end(),
              [&](std::size_t a, std::size_t b) { return total_agree[a] > total_agree[b]; });
    if (total_agree[order[0]] - total_agree[order[1]] >= 3.0) {
      const int previous = g_shadow_axes.exchange(static_cast<int>(order[0]), std::memory_order_relaxed);
      choice = std::format("conversion {} chosen ({:.1f} % against {:.1f} %){}", order[0], total_agree[order[0]],
                           total_agree[order[1]], previous != static_cast<int>(order[0]) ? " - CHANGED" : "");
    } else {
      choice = std::format("too close to call ({:.1f} % against {:.1f} %)", total_agree[order[0]],
                           total_agree[order[1]]);
    }
  }
  const double traced = static_cast<double>(std::max<std::uint64_t>(w[8], 1u));
  // Words 10 and 11 count on probe frames, over the pixels the conversion in use was tested on.
  const auto in_use = static_cast<std::size_t>(std::clamp(ShadowAxes(), 0, 3));
  const double tested = static_cast<double>(std::max<std::uint64_t>(w[in_use * 2u + 1u], 1u));
  const std::uint64_t alpha_fills = g_alpha_fills.exchange(0u, std::memory_order_relaxed);
  const std::uint64_t alpha_instances = g_alpha_instances.exchange(0u, std::memory_order_relaxed);
  const double alpha_per_fill =
      alpha_fills != 0u ? static_cast<double>(alpha_instances) / static_cast<double>(alpha_fills) : 0.0;
  TestLog(std::format(
      "RT shadows: {} frames ({} without the game's sun, {} without a finished scene); in use {} (conversion {}, "
      "sun size {:.2f} deg); pixels traced {:.0f} per frame, RT says shadow on {:.1f} % of them; of the tested "
      "pixels: RT shadow where the game's shadow map says sun {:.1f} % (the new shadows), RT sun where the game's "
      "map says shadow {:.1f} %; axis probe agreement with the game's shadow map: {}; {}; world pipelines that "
      "discard (alpha-tested: left out of shadow rays) {}; main-pass copies of alpha-tested prepass draws (leaves) "
      "left out too {:.1f} per fill",
      frames, no_sun, no_scene, ShadowsEnabled() ? "on" : "off", ShadowAxes(), ShadowAngleDegrees(),
      static_cast<double>(w[8]) / static_cast<double>(frames), 100.0 * static_cast<double>(w[9]) / traced,
      100.0 * static_cast<double>(w[10]) / tested, 100.0 * static_cast<double>(w[11]) / tested, agree_text, choice,
      g_state_alpha_test.load(std::memory_order_relaxed), alpha_per_fill));
  {
    const double with_depth = static_cast<double>(std::max<std::uint64_t>(w[12] + w[13] + w[14] + w[15], 1u));
    const auto pct = [&](std::uint64_t part) { return 100.0 * static_cast<double>(part) / with_depth; };
    TestLog(std::format("RT shadows normals: the game's flagged {:.1f} %, the game's unflagged (agrees with depth) {:.1f} %, "
                    "depth-built (unflagged disagreed) {:.1f} %, depth-built (no game normal) {:.1f} % of pixels; within "
                    "45 deg of the depth-built normal: flagged {:.1f} %, unflagged used {:.1f} %",
                    pct(w[12]), pct(w[13]), pct(w[14]), pct(w[15]),
                    w[12] != 0u ? 100.0 * static_cast<double>(w[16]) / static_cast<double>(w[12]) : 0.0,
                    w[13] != 0u ? 100.0 * static_cast<double>(w[17]) / static_cast<double>(w[13]) : 0.0));
  }
  {
    // Dec 8 2026 (the author: tree shadows pop in and out as the camera turns, only with RT sun shadows on): what blocked
    // the sun, per frame, to tell on-screen objects from remembered copies.
    const double per_frame = static_cast<double>(std::max<std::uint64_t>(frames, 1u));
    // Shares the alpha counters' fill count (both summed per fill, read here; Dec 8 2026: see-through objects).
    const std::uint64_t see_through = g_see_through_instances.exchange(0u, std::memory_order_relaxed);
    TestLog(std::format("RT shadows blockers per frame: static objects {:.0f} (back faces from 0.75 m {:.0f}), moving "
                        "{:.0f}, remembered copies {:.0f}; pixels on moving objects (own limbs within 35 cm skipped) "
                        "{:.0f}; see-through objects (glass) left out of the shadow rays {:.1f} per fill",
                        static_cast<double>(w[18]) / per_frame, static_cast<double>(w[19]) / per_frame,
                        static_cast<double>(w[20]) / per_frame, static_cast<double>(w[21]) / per_frame,
                        static_cast<double>(w[22]) / per_frame,
                        alpha_fills != 0u ? static_cast<double>(see_through) / static_cast<double>(alpha_fills) : 0.0));
  }
}

int AoRaysOverride() {
  static const int rays = std::clamp(static_cast<int>(ReadPresetValue("RtPocAoRays", 0.f) + 0.5f), 0, 16);
  return rays;
}

float AoNearIgnore() {
  static const float cm = std::clamp(ReadPresetValue("RtPocAoNearCm", 2.f), 0.f, 30.f);
  return cm * 0.01f;
}

float AoMovingNearIgnore() {
  static const float cm = std::clamp(ReadPresetValue("RtPocAoMovingNearCm", 10.f), 0.f, 50.f);
  return cm * 0.01f;
}

void NoteMotionVectorImage(std::uint64_t image, std::uint32_t width, std::uint32_t height, std::uint32_t format) {
  if (image == 0u) return;
  g_mv_image.store(image, std::memory_order_relaxed);
  const bool known = std::any_of(g_mv_images.begin(), g_mv_images.end(), [image](const std::atomic<std::uint64_t>& k) {
    return k.load(std::memory_order_relaxed) == image;
  });
  if (!known) {
    g_mv_images[g_mv_images_next.fetch_add(1u, std::memory_order_relaxed) % g_mv_images.size()].store(
        image, std::memory_order_relaxed);
    g_mv_image_changes.fetch_add(1u, std::memory_order_relaxed);
  }
  g_mv_image_desc.store(static_cast<std::uint64_t>(width & 0xFFFFu) | (static_cast<std::uint64_t>(height & 0xFFFFu) << 16u)
                            | (static_cast<std::uint64_t>(format) << 32u),
                        std::memory_order_relaxed);
}

bool AoMotionEnabled() {
  static const bool on = ReadPresetValue("RtPocAoMotion", 1.f) >= 0.5f;
  return on;
}

bool AoHistoryEnabled() {
  static const bool on = ReadPresetValue("RtPocAoHistory", 1.f) >= 0.5f;
  return on;
}

std::uint32_t AoHistoryFrames() {
  static const auto frames =
      static_cast<std::uint32_t>(std::clamp(ReadPresetValue("RtPocAoHistoryFrames", 33.f), 1.f, 255.f) + 0.5f);
  return frames;
}

PFN_vkVoidFunction FindDeviceFunction(const char* name) {
  if (const auto probe = albedo_probe::FindDeviceFunction(name); probe != nullptr) return probe;
  if (name == nullptr || !RecordsWanted()) return nullptr;
  if (std::strcmp(name, "vkCreateDescriptorSetLayout") == 0 && g_vk.create_set_layout != nullptr) {
    return reinterpret_cast<PFN_vkVoidFunction>(&HookCreateDescriptorSetLayout);
  }
  // The sun takeover test (Dec 8 2026; off by default): the game's depth-compare samplers.
  if (std::strcmp(name, "vkCreateSampler") == 0 && g_vk.create_sampler != nullptr && SunTakeoverWanted()) {
    return reinterpret_cast<PFN_vkVoidFunction>(&HookCreateSampler);
  }
  if (ReflectionsWanted() && g_ray_tracing_ready.load(std::memory_order_acquire)) {
    if (std::strcmp(name, "vkQueueSubmit") == 0 && g_vk.queue_submit != nullptr) {
      return reinterpret_cast<PFN_vkVoidFunction>(&HookQueueSubmit);
    }
    if ((std::strcmp(name, "vkQueueSubmit2") == 0 || std::strcmp(name, "vkQueueSubmit2KHR") == 0)
        && g_vk.queue_submit2 != nullptr) {
      return reinterpret_cast<PFN_vkVoidFunction>(&HookQueueSubmit2);
    }
    // Cubemap probe (log only, RtPocCubeProbe=1): which descriptor sets have the cubemap pass's layout.
    if (CubeProbeLogging() && std::strcmp(name, "vkAllocateDescriptorSets") == 0
        && g_vk.allocate_descriptor_sets != nullptr) {
      return reinterpret_cast<PFN_vkVoidFunction>(&HookAllocateDescriptorSets);
    }
  }
  if (g_buffer_hooks_ready.load(std::memory_order_acquire)) {
    if (std::strcmp(name, "vkCreateBuffer") == 0 && g_vk.create_buffer != nullptr) {
      return reinterpret_cast<PFN_vkVoidFunction>(&HookCreateBuffer);
    }
    // (vkDestroyBuffer: the layer's own hook calls NoteBufferDestroyed; hooking it here would hide
    // the layer's, which keeps its mapped-buffer bookkeeping.)
    if (std::strcmp(name, "vkAllocateMemory") == 0 && g_vk.allocate_memory != nullptr) {
      return reinterpret_cast<PFN_vkVoidFunction>(&HookAllocateMemory);
    }
  }
  return nullptr;
}

void OnPipelineLayoutCreated(VkPipelineLayout layout, const VkPipelineLayoutCreateInfo* info) {
  if (!RecordsWanted() || info == nullptr || layout == VK_NULL_HANDLE) return;
  try {
    std::vector<std::uint64_t> sets;
    for (std::uint32_t i = 0u; i < info->setLayoutCount && info->pSetLayouts != nullptr; ++i) {
      sets.push_back(Opaque(info->pSetLayouts[i]));
    }
    auto& layouts = Layouts();
    const std::unique_lock lock(layouts.mutex);
    layouts.pipeline_layouts[Opaque(layout)] = std::move(sets);
    if (ReflectionsWanted() && layouts.probe_push.size() < 65536u) {  // cubemap probe
      std::uint32_t bytes = 0u;
      for (std::uint32_t i = 0u; i < info->pushConstantRangeCount && info->pPushConstantRanges != nullptr; ++i) {
        bytes = std::max(bytes, info->pPushConstantRanges[i].offset + info->pPushConstantRanges[i].size);
      }
      layouts.probe_push[Opaque(layout)] = {info->pushConstantRangeCount, bytes};
    }
  } catch (...) {
  }
}

void OnGraphicsBind(VkCommandBuffer command_buffer, VkPipelineLayout layout, std::uint32_t first_set,
                    std::uint32_t set_count, const VkDescriptorSet* sets, std::uint32_t dynamic_offset_count,
                    const std::uint32_t* dynamic_offsets) {
  if (!RecordsWanted() || sets == nullptr || set_count == 0u) return;
  auto& s = StateFor(Opaque(command_buffer));
  if (first_set <= kBindlessSet && kBindlessSet - first_set < set_count) {
    s.set1 = Opaque(sets[kBindlessSet - first_set]);
    if (LeavesWanted()) {  // see-through leaves: is it one of the game's bindless layouts (with the compute stage)?
      s.set1_leaf = false;
      s.set1_layout = 0u;
      std::uint64_t set_layout = 0u;
      {
        auto& layouts = Layouts();
        const std::shared_lock lock(layouts.mutex);
        const auto pipeline = layouts.pipeline_layouts.find(Opaque(layout));
        if (pipeline != layouts.pipeline_layouts.end() && pipeline->second.size() > kBindlessSet) {
          set_layout = pipeline->second[kBindlessSet];
        }
      }
      if (set_layout != 0u) {
        const std::shared_lock lock(g_leaf_layouts_mutex);
        if (g_leaf_set_layouts.contains(set_layout)) {
          s.set1_leaf = true;
          s.set1_layout = set_layout;
        }
      }
    }
  }
  if (first_set <= kPassSet && kPassSet - first_set < set_count) {
    s.set2 = Opaque(sets[kPassSet - first_set]);
    s.pass_known = false;
    const auto pass_index = DynamicIndex(layout, first_set, kPassSet, kPassBinding);
    if (pass_index.has_value() && dynamic_offsets != nullptr && *pass_index < dynamic_offset_count) {
      s.pass_dynamic = dynamic_offsets[*pass_index];
      s.pass_known = true;
    }
  }
  if (first_set != 0u) return;
  s.set0 = Opaque(sets[0]);
  s.per_draw_source = 0u;
  s.candidate_count = 0u;
  if (ReflectionsWanted()) {  // cubemap probe: the bind's layout and all its dynamic offsets
    s.set0_layout = Opaque(layout);
    s.set0_dynamic_total = dynamic_offsets != nullptr ? dynamic_offset_count : 0u;
    s.set0_dynamic_count = std::min<std::uint32_t>(s.set0_dynamic_total, static_cast<std::uint32_t>(s.set0_dynamic.size()));
    for (std::uint32_t i = 0u; i < s.set0_dynamic_count; ++i) s.set0_dynamic[i] = dynamic_offsets[i];
  }
  if (dynamic_offset_count == 0u || dynamic_offsets == nullptr) return;
  const auto index = PerDrawDynamicIndex(layout);
  if (index.has_value() && *index < dynamic_offset_count) {
    s.per_draw_dynamic = dynamic_offsets[*index];
    s.per_draw_source = 1u;
    return;
  }
  s.candidate_count = std::min<std::uint32_t>(dynamic_offset_count, static_cast<std::uint32_t>(s.candidates.size()));
  for (std::uint32_t i = 0u; i < s.candidate_count; ++i) s.candidates[i] = dynamic_offsets[i];
  s.per_draw_source = 2u;
}

void OnDescriptorWrites(std::uint32_t write_count, const VkWriteDescriptorSet* writes, std::uint32_t copy_count,
                        const VkCopyDescriptorSet* copies) {
  if (!RecordsWanted()) return;
  if (ReflectionsWanted()) {
    try {
      ProbeOnWrites(write_count, writes, copy_count, copies);  // cubemap probe (reads only)
    } catch (...) {
    }
  }
  try {
    bool any = false;
    for (std::uint32_t i = 0u; i < write_count && writes != nullptr && !any; ++i) {
      any = Interesting(writes[i].dstBinding) && IsBufferType(writes[i].descriptorType);
    }
    for (std::uint32_t i = 0u; i < copy_count && copies != nullptr && !any; ++i) {
      any = Interesting(copies[i].dstBinding);
    }
    if (!any) return;
    auto& d = Descriptors();
    const std::unique_lock lock(d.mutex);
    for (std::uint32_t i = 0u; i < write_count && writes != nullptr; ++i) {
      const auto& w = writes[i];
      if (!Interesting(w.dstBinding) || !IsBufferType(w.descriptorType) || w.pBufferInfo == nullptr) continue;
      for (std::uint32_t k = 0u; k < w.descriptorCount; ++k) {
        RememberLocked(d, Opaque(w.dstSet), w.dstBinding, w.dstArrayElement + k, w.pBufferInfo[k]);
      }
    }
    for (std::uint32_t i = 0u; i < copy_count && copies != nullptr; ++i) {
      const auto& c = copies[i];
      if (!Interesting(c.dstBinding) || c.srcBinding != c.dstBinding || c.dstBinding == kSkinOutputBinding) continue;
      const std::uint64_t src = Opaque(c.srcSet);
      const std::uint64_t dst = Opaque(c.dstSet);
      if (c.dstBinding == kPositionsBinding) {
        const auto source = d.positions.find(src);
        if (source == d.positions.end()) continue;
        const auto slots = source->second;  // copy: the map may rehash below
        for (std::uint32_t k = 0u; k < c.descriptorCount; ++k) {
          const auto entry = slots.find(c.srcArrayElement + k);
          if (entry != slots.end()) d.positions[dst][c.dstArrayElement + k] = entry->second;
        }
      } else {
        auto& map = c.dstBinding == kPerDrawBinding ? d.per_draw
                    : c.dstBinding == kPassBinding  ? d.pass
                                                    : d.matrices;
        const auto source = map.find(src);
        if (source != map.end()) {
          const BufferRange range = source->second;
          map[dst] = range;
        }
      }
    }
  } catch (...) {
  }
}

void OnTemplateCreated(VkDescriptorUpdateTemplate update_template, const VkDescriptorUpdateTemplateCreateInfo* info) {
  if (!RecordsWanted() || info == nullptr || update_template == VK_NULL_HANDLE) return;
  if (ReflectionsWanted()) {
    try {
      ProbeOnTemplateCreated(update_template, info);  // cubemap probe
    } catch (...) {
    }
  }
  try {
    std::vector<TemplateEntry> entries;
    for (std::uint32_t i = 0u; i < info->descriptorUpdateEntryCount && info->pDescriptorUpdateEntries != nullptr; ++i) {
      const auto& e = info->pDescriptorUpdateEntries[i];
      if (!Interesting(e.dstBinding) || !IsBufferType(e.descriptorType) || e.descriptorCount == 0u) continue;
      entries.push_back({e.dstBinding, e.dstArrayElement, e.descriptorCount, e.offset, e.stride});
    }
    auto& d = Descriptors();
    const std::unique_lock lock(d.mutex);
    if (entries.empty()) {
      d.templates.erase(Opaque(update_template));
    } else {
      d.templates[Opaque(update_template)] = std::move(entries);
    }
  } catch (...) {
  }
}

void OnTemplateDestroyed(VkDescriptorUpdateTemplate update_template) {
  if (!RecordsWanted()) return;
  if (ReflectionsWanted()) {
    try {
      ProbeOnTemplateDestroyed(update_template);  // cubemap probe
    } catch (...) {
    }
  }
  auto& d = Descriptors();
  const std::unique_lock lock(d.mutex);
  d.templates.erase(Opaque(update_template));
}

void OnTemplateUpdate(VkDescriptorSet set, VkDescriptorUpdateTemplate update_template, const void* data) {
  if (!RecordsWanted() || data == nullptr) return;
  if (ReflectionsWanted()) {
    try {
      ProbeOnTemplateUpdate(set, update_template, data);  // cubemap probe (reads only)
    } catch (...) {
    }
  }
  try {
    auto& d = Descriptors();
    std::vector<TemplateEntry> entries;
    {
      const std::shared_lock lock(d.mutex);
      const auto found = d.templates.find(Opaque(update_template));
      if (found == d.templates.end()) return;
      entries = found->second;
    }
    const std::unique_lock lock(d.mutex);
    for (const auto& e : entries) {
      for (std::uint32_t k = 0u; k < e.count; ++k) {
        VkDescriptorBufferInfo info = {};
        std::memcpy(&info, static_cast<const std::uint8_t*>(data) + e.offset + static_cast<std::size_t>(k) * e.stride,
                    sizeof(info));
        RememberLocked(d, Opaque(set), e.binding, e.first + k, info);
      }
    }
  } catch (...) {
  }
}

void RecordPrepare(VkCommandBuffer command_buffer, VkImageView depth_view, VkImageLayout depth_layout,
                   std::uint32_t width, std::uint32_t height) {
  const gpu_crash::Scope crash_mark(command_buffer, gpu_crash::Pass::kRtPrepare);
  if (ReflectionsWanted()) {
    if (width != 0u && height != 0u) {
      g_taa_key.store((static_cast<std::uint64_t>(width) << 32u) | height, std::memory_order_relaxed);
    }
    return;
  }
  if (!g_recording.load(std::memory_order_relaxed) || !g_ray_tracing_ready.load(std::memory_order_acquire)) return;
  try {
    const VkDevice device = g_device.load(std::memory_order_acquire);
    const std::lock_guard lock(g_capture_mutex);
    if (g_stage != Stage::kRecording || g_depth_done || device == VK_NULL_HANDLE || command_buffer == VK_NULL_HANDLE
        || depth_view == VK_NULL_HANDLE || width == 0u || height == 0u) {
      return;
    }
    const float tan_x = ssgi_state::g_tan_half_fov_x.load(std::memory_order_relaxed);
    const float tan_y = ssgi_state::g_tan_half_fov_y.load(std::memory_order_relaxed);
    const float near_plane = ssgi_state::g_near.load(std::memory_order_relaxed);
    const float depth_c = ssgi_state::g_depth_c.load(std::memory_order_relaxed);
    if (!(tan_x > 0.f) || !(tan_y > 0.f) || !(near_plane > 0.f) || !(depth_c > 0.f)) {
      if (g_prepare_logs.fetch_add(1u) < 3u) Log("capture skipped: the game's camera is not known yet");
      return;
    }
    if (!EnsureDeviceObjects(device) || !EnsureViewZ(device, width, height)) {
      if (g_prepare_logs.fetch_add(1u) < 3u) Log("capture skipped: could not create the PoC's GPU objects");
      return;
    }
    auto& o = g_objects;
    const std::array<float, 16> params = {
        static_cast<float>(width), static_cast<float>(height), 1.f / static_cast<float>(width),
        1.f / static_cast<float>(height),
        2.f * tan_x, -2.f * tan_y, -tan_x, tan_y,
        -near_plane, -depth_c, 0.9f * near_plane / depth_c, 0.f,
        0.f, 0.f, 0.f, 0.f};
    std::memcpy(o.params.mapped, params.data(), sizeof(params));
    VkDescriptorImageInfo depth = {o.sampler, depth_view, depth_layout};
    VkDescriptorImageInfo view_z = {VK_NULL_HANDLE, o.view_z_view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorBufferInfo uniform = {o.params.buffer, 0u, o.params.size};
    std::array<VkWriteDescriptorSet, 3> writes = {};
    for (std::uint32_t i = 0u; i < 3u; ++i) {
      writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      writes[i].dstSet = o.depth_set;
      writes[i].dstBinding = i;
      writes[i].descriptorCount = 1u;
    }
    writes[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    writes[0].pImageInfo = &depth;
    writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    writes[1].pImageInfo = &view_z;
    writes[2].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    writes[2].pBufferInfo = &uniform;
    g_vk.update_descriptor_sets(device, static_cast<std::uint32_t>(writes.size()), writes.data(), 0u, nullptr);
    VkImageMemoryBarrier to_general = {};
    to_general.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    to_general.srcAccessMask = 0u;
    to_general.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    to_general.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    to_general.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    to_general.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    to_general.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    to_general.image = o.view_z;
    to_general.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
    g_vk.cmd_barrier(command_buffer, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0u, 0u,
                     nullptr, 0u, nullptr, 1u, &to_general);
    g_vk.cmd_bind_pipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, o.depth_pipeline);
    g_vk.cmd_bind_sets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, o.depth_pipeline_layout, 0u, 1u, &o.depth_set,
                       0u, nullptr);
    g_vk.cmd_dispatch(command_buffer, (width + 7u) / 8u, (height + 7u) / 8u, 1u);
    g_depth_done = true;
    g_render_width = width;
    g_render_height = height;
  } catch (...) {
  }
}

void Use() {
  albedo_probe::Use();  // Dec 2, log only (RtPocAlbedoProbe=1)
  if (!EnabledAtStartup()) return;
  if (!RecordsWanted()) {
    Log(std::format("on (research build), RtPoc={}: ray-tracing device only; draw records off", ModeAtStartup()));
    return;
  }
  reshade::register_event<reshade::addon_event::init_pipeline>(OnInitPipeline);
  reshade::register_event<reshade::addon_event::destroy_pipeline>(OnDestroyPipeline);
  reshade::register_event<reshade::addon_event::reset_command_list>(OnResetCommandList);
  reshade::register_event<reshade::addon_event::destroy_command_list>(OnDestroyCommandList);
  reshade::register_event<reshade::addon_event::bind_pipeline>(OnBindPipeline);
  reshade::register_event<reshade::addon_event::bind_index_buffer>(OnBindIndexBuffer);
  if (LeavesWanted()) reshade::register_event<reshade::addon_event::bind_vertex_buffers>(OnBindVertexBuffers);
  reshade::register_event<reshade::addon_event::begin_render_pass>(OnBeginRenderPass);
  reshade::register_event<reshade::addon_event::end_render_pass>(OnEndRenderPass);
  reshade::register_event<reshade::addon_event::draw_indexed>(OnDrawIndexed);
  reshade::register_event<reshade::addon_event::draw_or_dispatch_indirect>(OnDrawOrDispatchIndirect);
  reshade::register_event<reshade::addon_event::present>(OnPresent);
  if (ReflectionsWanted()) {
    reshade::register_event<reshade::addon_event::execute_secondary_command_list>(OnExecuteSecondary);
    reshade::register_event<reshade::addon_event::bind_viewports>(OnBindViewports);
    // Cubemap probe (log only): the game's cubemap draws, keyed on the original shader's hash (so
    // DGI's replacement of it is seen too), and destroyed views that were cubemap descriptors.
    // Registered before renodx::mods::shader::Use, which turns on command_action's draw events.
    command_action::Register(CubemapDrawCallback{},
                             {.shader_hash = kCubemapShaderHash, .command_types = command_action::COMMAND_TYPE_DIRECT_DRAW});
    reshade::register_event<reshade::addon_event::destroy_resource_view>(ProbeOnDestroyView);
    Log("cubemap probe: on (log only): pixel shader 0x32EC9A05 draws, the cubemap pass's descriptor sets and "
        "constant buffers; lines every 5 s");
    g_recording.store(true, std::memory_order_relaxed);  // every frame
    Log(std::format("on (research build), RtPoc=4: ray-traced reflections (the scene every frame; the RT reflection "
                    "pass, SSSR on or off, right of {}% of the width in the split view); F8 cycles split / ray traced / "
                    "screen-space, start view {}",
                    ReflectionSplitPercent(), ReflectionViewMode()));
    return;
  }
  Log(std::format("on (research build), RtPoc={}: {}; one capture frame every {} s (first after {} s of gameplay, at "
                  "most {}); logs only, draws nothing on screen",
                  ModeAtStartup(),
                  DeviceFeaturesWanted() ? "ray-tracing scene from the game's buffers and a coverage test"
                                         : "draw records only (no ray tracing)",
                  kCaptureIntervalMs / 1000u, kFirstCaptureMs / 1000u, kMaxCaptures));
}

}  // namespace renodx::games::detroitbecomehuman::dlss::rt_poc

#endif  // DETROIT_RT_POC
