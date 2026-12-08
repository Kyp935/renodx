/*
 * SPDX-License-Identifier: MIT
 */

#include "sssr_runtime.hpp"

#include <algorithm>
#include <cmath>
#include <array>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <limits>
#include <mutex>
#include <span>
#include <string>
#include <vector>

#include "test_tools.hpp"  // kTestLogs (Dec 5 2026: the SSSR pass times line)
#include "pipeline_disk_cache.hpp"  // saved cache for our own pipelines (Dec 7 2026)
#include "embed/detroit_sssr_cache_clear.h"
#include "embed/detroit_sssr_cache_fill.h"
#include "embed/detroit_sssr_cache_reproject.h"
#include "embed/detroit_sssr_cache_splat.h"
#include "embed/detroit_sssr_denoise.h"
#include "embed/detroit_sssr_depth_first.h"
#include "embed/detroit_sssr_depth_reduce.h"
#include "embed/detroit_sssr_normal_copy.h"
#include "embed/detroit_sssr_trace.h"
#ifdef DETROIT_RT_POC
#include "embed/detroit_rt_gi.h"
#include "embed/detroit_rt_memory_fill.h"
#include "embed/detroit_rt_memory_resolve.h"
#include "embed/detroit_rt_reflect.h"
#include "embed/detroit_rt_reflect_aim.h"
#include "embed/detroit_rt_reflect_aim_leaf.h"
#include "embed/detroit_rt_reflect_leaf.h"
#include "rt_poc.hpp"
#endif

namespace renodx::games::detroitbecomehuman::dlss {
namespace {

template <std::size_t Size>
consteval auto ToSpirvWords(const std::uint8_t (&bytes)[Size]) {
  static_assert(Size != 0u);
  static_assert(Size % sizeof(std::uint32_t) == 0u);

  std::array<std::uint32_t, Size / sizeof(std::uint32_t)> words = {};
  for (std::size_t index = 0u; index < words.size(); ++index) {
    const auto byte_index = index * sizeof(std::uint32_t);
    words[index] = static_cast<std::uint32_t>(bytes[byte_index])
                   | (static_cast<std::uint32_t>(bytes[byte_index + 1u]) << 8u)
                   | (static_cast<std::uint32_t>(bytes[byte_index + 2u]) << 16u)
                   | (static_cast<std::uint32_t>(bytes[byte_index + 3u]) << 24u);
  }
  return words;
}

alignas(std::uint32_t) constexpr auto kDepthFirstSpirv =
    ToSpirvWords(__detroit_sssr_depth_first_base);
alignas(std::uint32_t) constexpr auto kDepthReduceSpirv =
    ToSpirvWords(__detroit_sssr_depth_reduce_base);
alignas(std::uint32_t) constexpr auto kTraceSpirv =
    ToSpirvWords(__detroit_sssr_trace_base);
#ifdef DETROIT_RT_POC
// The RT reflection pass (RtPoc=4, research builds only; Impl::RecordRt).
alignas(std::uint32_t) constexpr auto kRtReflectSpirv =
    ToSpirvWords(__detroit_rt_reflect_base);
// ... with cubemap aiming (RtPocAim=1): set 3 is the game's cubemap pass's set 0.
alignas(std::uint32_t) constexpr auto kRtReflectAimSpirv =
    ToSpirvWords(__detroit_rt_reflect_aim_base);
// ... with see-through leaves (Dec 8 2026, RtPocLeaves): set 4 is the game's bindless set (rt::LeafSetForFrame).
alignas(std::uint32_t) constexpr auto kRtReflectLeafSpirv = ToSpirvWords(__detroit_rt_reflect_leaf_base);
alignas(std::uint32_t) constexpr auto kRtReflectAimLeafSpirv = ToSpirvWords(__detroit_rt_reflect_aim_leaf_base);
static_assert(kRtReflectLeafSpirv.front() == UINT32_C(0x07230203));
static_assert(kRtReflectAimLeafSpirv.front() == UINT32_C(0x07230203));
// ... and its colour memory fill (after the trace).
alignas(std::uint32_t) constexpr auto kRtMemoryFillSpirv =
    ToSpirvWords(__detroit_rt_memory_fill_base);
// ... and its resolve (after the fill; SHaRC-style averaging, source check Dec 1).
alignas(std::uint32_t) constexpr auto kRtMemoryResolveSpirv =
    ToSpirvWords(__detroit_rt_memory_resolve_base);
static_assert(kRtMemoryResolveSpirv.front() == UINT32_C(0x07230203));
// ... and RT GI (Dec 2; after the trace, into the slot's GI image).
alignas(std::uint32_t) constexpr auto kRtGiSpirv = ToSpirvWords(__detroit_rt_gi_base);
static_assert(kRtGiSpirv.front() == UINT32_C(0x07230203));
static_assert(kRtReflectSpirv.front() == UINT32_C(0x07230203));
static_assert(kRtReflectAimSpirv.front() == UINT32_C(0x07230203));
static_assert(kRtMemoryFillSpirv.front() == UINT32_C(0x07230203));
// Colour memory: how long a cell is used (records of the RT pass, about frames) for static and
// moving-mesh hits, and the order the fill visits the 16 pixels of each 4x4 block. Static: 18000, as
// long as a ghost lives (rt_poc.cpp kGhostLifetimeFills; 3600 until Dec 1: after 1-2 minutes the
// ghost scenery's hits lost their colour and the game's stretched cubemap showed there). Cells are
// never freed by age, only replaced when their probe run is full, so this costs no memory.
constexpr float kRtMemoryMaxAge = 18000.f;
constexpr float kRtMemoryMovingMaxAge = 45.f;
constexpr std::array<std::uint32_t, 16> kRtMemoryFillOrder = {0u, 10u, 2u, 8u, 5u, 15u, 7u, 13u,
                                                               1u, 11u, 3u, 9u, 4u, 14u, 6u, 12u};
// The RT pass's denoiser tuning (its own; SSSR's sliders are not read): temporal stability and
// sharpness as DGI's defaults in the tests so far (70 %, 100 %).
constexpr float kRtDenoiseStability = 0.7f;
constexpr float kRtDenoiseSharpness = 1.0f;
#endif
alignas(std::uint32_t) constexpr auto kNormalCopySpirv =
    ToSpirvWords(__detroit_sssr_normal_copy_base);
alignas(std::uint32_t) constexpr auto kCacheClearSpirv =
    ToSpirvWords(__detroit_sssr_cache_clear_base);
alignas(std::uint32_t) constexpr auto kCacheReprojectSpirv =
    ToSpirvWords(__detroit_sssr_cache_reproject_base);
alignas(std::uint32_t) constexpr auto kCacheSplatSpirv =
    ToSpirvWords(__detroit_sssr_cache_splat_base);
alignas(std::uint32_t) constexpr auto kCacheFillSpirv =
    ToSpirvWords(__detroit_sssr_cache_fill_base);
alignas(std::uint32_t) constexpr auto kDenoiseSpirv =
    ToSpirvWords(__detroit_sssr_denoise_base);
static_assert(kDenoiseSpirv.front() == UINT32_C(0x07230203));
static_assert(kCacheClearSpirv.front() == UINT32_C(0x07230203));
static_assert(kCacheFillSpirv.front() == UINT32_C(0x07230203));
static_assert(kCacheReprojectSpirv.front() == UINT32_C(0x07230203));
static_assert(kCacheSplatSpirv.front() == UINT32_C(0x07230203));
static_assert(kNormalCopySpirv.front() == UINT32_C(0x07230203));
static_assert(kDepthFirstSpirv.front() == UINT32_C(0x07230203));
static_assert(kDepthReduceSpirv.front() == UINT32_C(0x07230203));
static_assert(kTraceSpirv.front() == UINT32_C(0x07230203));

constexpr VkFormat kPyramidFormat = VK_FORMAT_R32_SFLOAT;
// The game's SSR normal target format (30-bit normal + 2 flag bits).
constexpr VkFormat kNormalFormat = VK_FORMAT_R32_UINT;
constexpr std::uint32_t kMaxLevels = 12u;      // pyramid levels (depth level 1..12)
constexpr std::size_t kRingSize = 4u;          // frames that may be in flight
constexpr std::uint64_t kRetireRecords = 120u; // records before a replaced slot is destroyed
constexpr VkDeviceSize kParamsSize = 256u;
static_assert(sizeof(sssr::Constants) <= kParamsSize);
constexpr std::uint32_t kGroupSize = 8u;
// Reflection cache formats: colour + age, world position + valid flag, distance key.
constexpr VkFormat kCacheColorFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
constexpr VkFormat kCachePositionFormat = VK_FORMAT_R32G32B32A32_SFLOAT;
constexpr VkFormat kCacheKeyFormat = VK_FORMAT_R32_UINT;
// A gap longer than this between records (loading, SSSR off) discards the cache.
constexpr std::uint64_t kCacheMaxGapMs = 1600u;
// Reflection denoiser images. Base storage formats only (no optional GPU feature needed).
constexpr VkFormat kDenoiseGuideFormat = VK_FORMAT_R16G16B16A16_SFLOAT;     // normal xyz + roughness
constexpr VkFormat kDenoiseDepthFormat = VK_FORMAT_R32_SFLOAT;              // linear depth, 0 = none
constexpr VkFormat kDenoiseRadianceFormat = VK_FORMAT_R16G16B16A16_SFLOAT;  // premultiplied colour + weight
constexpr VkFormat kDenoiseStatsFormat = VK_FORMAT_R32_UINT;                // half (variance, samples)
// A longer gap than this between denoised frames discards the denoiser history.
constexpr std::uint64_t kDenoiseMaxGapMs = 500u;
constexpr float kDenoiseMaxSamples = 32.f;      // AMD's default history length
constexpr float kDenoiseRoughnessLimit = 0.8f;  // the trace fades reflections out by roughness 0.8
// Timestamps per slot: 0 start, 1 cache, 2 depth pyramid, 3 trace end, 4-5 denoiser start/end, 6-7 RT GI
// start/end (research builds).
constexpr std::uint32_t kTimestampCount = 8u;

}  // namespace

struct SssrRuntime::Impl {
  VkInstance instance = VK_NULL_HANDLE;
  VkPhysicalDevice physical_device = VK_NULL_HANDLE;
  VkDevice device = VK_NULL_HANDLE;
  PFN_vkGetInstanceProcAddr get_instance_proc_addr = nullptr;
  PFN_vkGetDeviceProcAddr get_device_proc_addr = nullptr;
  VkPhysicalDeviceMemoryProperties memory_properties = {};
  bool available = false;
  bool timing_available = false;
  float timestamp_period_ns = 0.f;
  const char* last_error = "";
  // Serialises Record (as XegtaoRuntime does): slots, cache and counters are shared.
  std::mutex mutex;

  struct Procedures {
    PFN_vkGetPhysicalDeviceFormatProperties get_physical_device_format_properties = nullptr;
    PFN_vkCreateShaderModule create_shader_module = nullptr;
    PFN_vkDestroyShaderModule destroy_shader_module = nullptr;
    PFN_vkCreateComputePipelines create_compute_pipelines = nullptr;
    PFN_vkDestroyPipeline destroy_pipeline = nullptr;
    PFN_vkCreateDescriptorSetLayout create_descriptor_set_layout = nullptr;
    PFN_vkDestroyDescriptorSetLayout destroy_descriptor_set_layout = nullptr;
    PFN_vkCreatePipelineLayout create_pipeline_layout = nullptr;
    PFN_vkDestroyPipelineLayout destroy_pipeline_layout = nullptr;
    PFN_vkCreateDescriptorPool create_descriptor_pool = nullptr;
    PFN_vkDestroyDescriptorPool destroy_descriptor_pool = nullptr;
    PFN_vkAllocateDescriptorSets allocate_descriptor_sets = nullptr;
    PFN_vkUpdateDescriptorSets update_descriptor_sets = nullptr;
    PFN_vkCreateSampler create_sampler = nullptr;
    PFN_vkDestroySampler destroy_sampler = nullptr;
    PFN_vkCreateImage create_image = nullptr;
    PFN_vkDestroyImage destroy_image = nullptr;
    PFN_vkGetImageMemoryRequirements get_image_memory_requirements = nullptr;
    PFN_vkCreateImageView create_image_view = nullptr;
    PFN_vkDestroyImageView destroy_image_view = nullptr;
    PFN_vkCreateBuffer create_buffer = nullptr;
    PFN_vkDestroyBuffer destroy_buffer = nullptr;
    PFN_vkGetBufferMemoryRequirements get_buffer_memory_requirements = nullptr;
    PFN_vkAllocateMemory allocate_memory = nullptr;
    PFN_vkFreeMemory free_memory = nullptr;
    PFN_vkBindImageMemory bind_image_memory = nullptr;
    PFN_vkBindBufferMemory bind_buffer_memory = nullptr;
    PFN_vkMapMemory map_memory = nullptr;
    PFN_vkUnmapMemory unmap_memory = nullptr;
    PFN_vkCmdBindPipeline cmd_bind_pipeline = nullptr;
    PFN_vkCmdBindDescriptorSets cmd_bind_descriptor_sets = nullptr;
    PFN_vkCmdDispatch cmd_dispatch = nullptr;
    PFN_vkCmdPipelineBarrier cmd_pipeline_barrier = nullptr;
    PFN_vkCreateQueryPool create_query_pool = nullptr;
    PFN_vkDestroyQueryPool destroy_query_pool = nullptr;
    PFN_vkGetQueryPoolResults get_query_pool_results = nullptr;
    PFN_vkCmdResetQueryPool cmd_reset_query_pool = nullptr;
    PFN_vkCmdWriteTimestamp cmd_write_timestamp = nullptr;
  } procedures;

  // ---- Objects tied to the game's pipeline layout (created on first use) ----
  VkDescriptorSetLayout key_set0_layout = VK_NULL_HANDLE;
  std::array<VkPushConstantRange, 4u> key_push_ranges = {};
  std::uint32_t key_push_range_count = 0u;
  VkDescriptorSetLayout set1_layout = VK_NULL_HANDLE;
  VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
  VkPipeline first_pipeline = VK_NULL_HANDLE;
  VkPipeline reduce_pipeline = VK_NULL_HANDLE;
  VkPipeline trace_pipeline = VK_NULL_HANDLE;
#ifdef DETROIT_RT_POC
  // The RT reflection pass (RtPoc=4): its layout belongs to rt_poc (game set 0, our set 1, scene set 2).
  // [0] split view, [1] ray traced everywhere (the split is a specialisation constant).
  std::array<VkPipeline, 2> rt_trace_pipelines = {};
  std::array<VkPipelineLayout, 2> rt_trace_layouts = {};
  bool rt_trace_failed = false;
  // ... with cubemap aiming (RtPocAim=1), per view variant; used only with this frame's cubemap pass.
  std::array<VkPipeline, 2> rt_aim_pipelines = {};
  std::array<VkPipelineLayout, 2> rt_aim_layouts = {};
  bool rt_aim_failed = false;
  // ... with see-through leaves (Dec 8 2026): plain and aimed, per view variant.
  std::array<VkPipeline, 2> rt_leaf_pipelines = {};
  std::array<VkPipelineLayout, 2> rt_leaf_layouts = {};
  std::array<VkPipeline, 2> rt_leaf_aim_pipelines = {};
  std::array<VkPipelineLayout, 2> rt_leaf_aim_layouts = {};
  bool rt_leaf_failed = false;
  // ... its colour memory fill (same layout as the plain trace), and the record number it stamps.
  VkPipeline rt_memory_pipeline = VK_NULL_HANDLE;
  VkPipelineLayout rt_memory_layout = VK_NULL_HANDLE;
  bool rt_memory_failed = false;
  std::uint32_t rt_memory_record = 0u;
  // ... the memory resolve (averaging; without it the fill blends each sample directly, as before).
  VkPipeline rt_resolve_pipeline = VK_NULL_HANDLE;
  VkPipelineLayout rt_resolve_layout = VK_NULL_HANDLE;
  bool rt_resolve_failed = false;
  // ... RT GI (Dec 2; RtPocGi): its trace (same layout as the plain trace).
  VkPipeline rt_gi_pipeline = VK_NULL_HANDLE;
  VkPipelineLayout rt_gi_layout = VK_NULL_HANDLE;
  bool rt_gi_failed = false;
#endif
  VkPipeline normal_pipeline = VK_NULL_HANDLE;
  VkPipeline cache_clear_pipeline = VK_NULL_HANDLE;
  VkPipeline cache_fill_pipeline = VK_NULL_HANDLE;
  // Index = pass mode: 0 layer-1 keys, 1 layer-2 keys, 2 resolve.
  // Modes 0-2: keys / layer-2 keys / resolve; 3: one-pass carry (one cache layer).
  std::array<VkPipeline, 4u> cache_reproject_pipelines = {};
  std::array<VkPipeline, 3u> cache_splat_pipelines = {};
  VkSampler sampler = VK_NULL_HANDLE;

  // ---- Reflection cache (persistent across frames, ping-pong) ----------------
  // Parity p writes images[p] and reads images[1 - p]; each record writes the
  // current pair into its slot's trace set (set 1, bindings 4-8). Queue order plus
  // the compute barriers serialise frames, so one pair serves every frame in flight.
  // A 1x1 cache is kept while the cache is off so those bindings are always valid.
  struct CacheImage {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
  };
  struct Cache {
    std::array<CacheImage, 2u> color = {};
    std::array<CacheImage, 2u> position = {};
    CacheImage key = {};
    std::uint32_t resolution = 0u;
    std::uint32_t layers = 1u;  // 1 = nearest surface only, 2 = also the one behind it
    std::uint32_t parity = 0u;
    bool initialized = false;  // layouts transitioned to GENERAL
    bool valid = false;
  };
  Cache cache;
  struct RetiredCache {
    Cache cache;
    std::uint64_t retired_at = 0u;
  };
  std::vector<RetiredCache> retired_caches;
  // The size chosen for the current request (quality + layers). If the
  // requested size cannot be created a smaller one is chosen once and kept
  // until the request changes, so a failure is not retried every frame.
  std::uint32_t cache_request_key = 0u;
  std::uint32_t cache_choice_resolution = 1u;
  std::uint32_t cache_choice_layers = 1u;
  std::uint64_t cache_last_record_ms = 0u;
  std::array<float, 3u> cache_prev_centre = {};  // camera position (cache space) last frame
  bool cache_had_data = false;        // last frame wrote a real cache

  // ---- Captured game normals (read by the SSGI passes later in the frame) ----
  // One image: SSGI reads it after this frame's copy and before the next one
  // in queue order, and the copy's barrier waits for earlier compute reads.
  struct NormalCapture {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkDescriptorSet set = VK_NULL_HANDLE;
    VkExtent2D extent = {0u, 0u};
    bool valid = false;
  };
  NormalCapture normal_capture;
  struct RetiredNormalCapture {
    NormalCapture capture;
    std::uint64_t retired_at = 0u;
  };
  std::vector<RetiredNormalCapture> retired_normal_captures;
  // Creation failed at this size: do not retry every frame, only after a resize.
  bool normal_capture_failed = false;
  VkExtent2D normal_capture_failed_extent = {0u, 0u};

  // ---- Reflection denoiser (persistent across frames, ping-pong by parity) ----
  // Parity p: the trace writes guide/depth[p]; the denoiser reads them, with
  // guide/depth/radiance/stats[1 - p] as last frame's history, writes stats[p],
  // reuses radiance/stats[1 - p] for the prefiltered result (the history has been
  // read by then) and writes the final result to radiance[p], next frame's
  // history. A 1x1 set stands in while the denoiser is off so the trace's guide
  // bindings are always valid (the trace writes the guide only when told to).
  struct Denoise {
    std::array<CacheImage, 2u> guide = {};
    std::array<CacheImage, 2u> depth = {};
    std::array<CacheImage, 2u> radiance = {};
    std::array<CacheImage, 2u> stats = {};
    CacheImage reprojected = {};
    CacheImage average = {};  // 8x8 average radiance (1/8 size)
    VkExtent2D extent = {0u, 0u};
    std::uint32_t parity = 0u;
    bool initialized = false;  // layouts transitioned to GENERAL
    bool valid = false;
  };
  Denoise denoise;
  struct RetiredDenoise {
    Denoise denoise;
    std::uint64_t retired_at = 0u;
  };
  std::vector<RetiredDenoise> retired_denoise;
  // Creation failed at this size: the 1x1 stand-in is used until the size changes.
  bool denoise_failed = false;
  VkExtent2D denoise_failed_extent = {0u, 0u};
  // The history images hold last frame's denoised result (cleared by gaps, cuts, resizes).
  bool denoise_history_valid = false;
  bool denoise_history_cache_space = false;  // its normals are in cache space (else view space)
  bool denoise_history_rt = false;  // research builds: the history came from the RT pass (a switch drops it)
  std::uint64_t denoise_last_ms = 0u;
  // Set by Record (trace with the guide), consumed by RecordDenoise in the same command buffer.
  struct DenoisePending {
    VkCommandBuffer command_buffer = VK_NULL_HANDLE;
    std::size_t slot_index = 0u;
    VkExtent2D extent = {0u, 0u};
    bool cache_space = false;
    bool valid = false;
    bool rt = false;  // the slot is in rt_slots (the RT reflection pass), not slots
  };
  DenoisePending denoise_pending;
  // Pipeline layout of the denoiser passes: the game's temporal-pass set 0 + our
  // set 1. The same object as pipeline_layout when the game uses one set 0 layout
  // for both passes.
  VkPipelineLayout denoise_layout = VK_NULL_HANDLE;
  bool denoise_layout_owned = false;
  VkDescriptorSetLayout denoise_key_set0 = VK_NULL_HANDLE;
  std::array<VkPushConstantRange, 4u> denoise_key_push_ranges = {};
  std::uint32_t denoise_key_push_count = 0u;
  std::array<VkPipeline, 3u> denoise_pipelines = {};  // reproject, prefilter, temporal resolve
  // Creating them failed once: do not retry (and stall) every frame.
  bool denoise_pipelines_failed = false;
  const char* denoise_pipelines_error = "";
  VkSampler linear_sampler = VK_NULL_HANDLE;

  // ---- Per-frame-slot pyramid -------------------------------------------------
  struct Slot {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory image_memory = VK_NULL_HANDLE;
    std::array<VkImageView, kMaxLevels> level_views = {};
    std::array<VkExtent2D, kMaxLevels> level_extents = {};
    std::uint32_t level_count = 0u;
    VkImageView all_view = VK_NULL_HANDLE;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, kMaxLevels> reduce_sets = {};
    VkDescriptorSet trace_set = VK_NULL_HANDLE;
    std::array<VkImageView, 5u> cache_views = {};  // cache images last written into trace_set
    std::array<VkImageView, 13u> denoise_views = {};  // denoiser images last written (bindings 9-21)
    VkBuffer params = VK_NULL_HANDLE;
    VkDeviceMemory params_memory = VK_NULL_HANDLE;
    void* params_mapped = nullptr;
    VkExtent2D base_extent = {0u, 0u};
    bool valid = false;
    // GPU timing (see kTimestampCount).
    VkQueryPool query_pool = VK_NULL_HANDLE;
    bool timing_pending = false;
    bool denoise_timed = false;  // timestamps 4-5 were written with this recording
    // RT GI (research builds, Dec 2; RT slots with RtPocGi only): the GI image (set 1 binding 22).
    VkImage gi_image = VK_NULL_HANDLE;
    VkDeviceMemory gi_memory = VK_NULL_HANDLE;
    VkImageView gi_view = VK_NULL_HANDLE;
    VkExtent2D gi_extent = {0u, 0u};
    bool gi_timed = false;  // timestamps 6-7 were written with this recording
  };
  std::array<Slot, kRingSize> slots = {};
  struct RetiredSlot {
    Slot slot;
    std::uint64_t retired_at = 0u;
  };
  std::vector<RetiredSlot> retired;
  std::uint64_t record_counter = 0u;  // every record (the retire clock)
  std::uint64_t slot_counter = 0u;    // SSSR records (picks the slot)
#ifdef DETROIT_RT_POC
  // The RT reflection pass's own ring (parameters, set 1, timing; no pyramid), so each pass keeps one
  // slot per frame when both run in a frame (split view with SSSR on).
  std::array<Slot, kRingSize> rt_slots = {};
  std::uint64_t rt_slot_counter = 0u;
  // SSSR captured the game's normals since the last RT record (split view): the RT pass need not (Dec 2). With
  // SSSR off in split view, the RT pass captures them itself, so RT GI / RT shadows keep the game's normals.
  bool sssr_captured_normals = false;
#endif

  template <typename Procedure>
  bool LoadDeviceProcedure(Procedure* procedure, const char* name) {
    *procedure = reinterpret_cast<Procedure>(get_device_proc_addr(device, name));
    return *procedure != nullptr;
  }

  bool LoadProcedures() {
    procedures.get_physical_device_format_properties =
        reinterpret_cast<PFN_vkGetPhysicalDeviceFormatProperties>(
            get_instance_proc_addr(instance, "vkGetPhysicalDeviceFormatProperties"));
    return procedures.get_physical_device_format_properties != nullptr
           && LoadDeviceProcedure(&procedures.create_shader_module, "vkCreateShaderModule")
           && LoadDeviceProcedure(&procedures.destroy_shader_module, "vkDestroyShaderModule")
           && LoadDeviceProcedure(&procedures.create_compute_pipelines, "vkCreateComputePipelines")
           && LoadDeviceProcedure(&procedures.destroy_pipeline, "vkDestroyPipeline")
           && LoadDeviceProcedure(
               &procedures.create_descriptor_set_layout, "vkCreateDescriptorSetLayout")
           && LoadDeviceProcedure(
               &procedures.destroy_descriptor_set_layout, "vkDestroyDescriptorSetLayout")
           && LoadDeviceProcedure(&procedures.create_pipeline_layout, "vkCreatePipelineLayout")
           && LoadDeviceProcedure(&procedures.destroy_pipeline_layout, "vkDestroyPipelineLayout")
           && LoadDeviceProcedure(&procedures.create_descriptor_pool, "vkCreateDescriptorPool")
           && LoadDeviceProcedure(&procedures.destroy_descriptor_pool, "vkDestroyDescriptorPool")
           && LoadDeviceProcedure(&procedures.allocate_descriptor_sets, "vkAllocateDescriptorSets")
           && LoadDeviceProcedure(&procedures.update_descriptor_sets, "vkUpdateDescriptorSets")
           && LoadDeviceProcedure(&procedures.create_sampler, "vkCreateSampler")
           && LoadDeviceProcedure(&procedures.destroy_sampler, "vkDestroySampler")
           && LoadDeviceProcedure(&procedures.create_image, "vkCreateImage")
           && LoadDeviceProcedure(&procedures.destroy_image, "vkDestroyImage")
           && LoadDeviceProcedure(
               &procedures.get_image_memory_requirements, "vkGetImageMemoryRequirements")
           && LoadDeviceProcedure(&procedures.create_image_view, "vkCreateImageView")
           && LoadDeviceProcedure(&procedures.destroy_image_view, "vkDestroyImageView")
           && LoadDeviceProcedure(&procedures.create_buffer, "vkCreateBuffer")
           && LoadDeviceProcedure(&procedures.destroy_buffer, "vkDestroyBuffer")
           && LoadDeviceProcedure(
               &procedures.get_buffer_memory_requirements, "vkGetBufferMemoryRequirements")
           && LoadDeviceProcedure(&procedures.allocate_memory, "vkAllocateMemory")
           && LoadDeviceProcedure(&procedures.free_memory, "vkFreeMemory")
           && LoadDeviceProcedure(&procedures.bind_image_memory, "vkBindImageMemory")
           && LoadDeviceProcedure(&procedures.bind_buffer_memory, "vkBindBufferMemory")
           && LoadDeviceProcedure(&procedures.map_memory, "vkMapMemory")
           && LoadDeviceProcedure(&procedures.unmap_memory, "vkUnmapMemory")
           && LoadDeviceProcedure(&procedures.cmd_bind_pipeline, "vkCmdBindPipeline")
           && LoadDeviceProcedure(&procedures.cmd_bind_descriptor_sets, "vkCmdBindDescriptorSets")
           && LoadDeviceProcedure(&procedures.cmd_dispatch, "vkCmdDispatch")
           && LoadDeviceProcedure(&procedures.cmd_pipeline_barrier, "vkCmdPipelineBarrier");
  }

  // Optional GPU timing: missing procedures or no timestamp support just leave it off.
  void LoadTimingProcedures() {
    timing_available = false;
    const auto get_properties = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(
        get_instance_proc_addr(instance, "vkGetPhysicalDeviceProperties"));
    if (get_properties == nullptr) return;
    VkPhysicalDeviceProperties properties = {};
    get_properties(physical_device, &properties);
    if (properties.limits.timestampComputeAndGraphics != VK_TRUE
        || properties.limits.timestampPeriod <= 0.f) {
      return;
    }
    timestamp_period_ns = properties.limits.timestampPeriod;
    timing_available =
        LoadDeviceProcedure(&procedures.create_query_pool, "vkCreateQueryPool")
        && LoadDeviceProcedure(&procedures.destroy_query_pool, "vkDestroyQueryPool")
        && LoadDeviceProcedure(&procedures.get_query_pool_results, "vkGetQueryPoolResults")
        && LoadDeviceProcedure(&procedures.cmd_reset_query_pool, "vkCmdResetQueryPool")
        && LoadDeviceProcedure(&procedures.cmd_write_timestamp, "vkCmdWriteTimestamp");
  }

  std::uint32_t FindMemoryType(
      std::uint32_t type_bits, VkMemoryPropertyFlags required) const {
    for (std::uint32_t index = 0u; index < memory_properties.memoryTypeCount; ++index) {
      const bool allowed = (type_bits & (UINT32_C(1) << index)) != 0u;
      const auto flags = memory_properties.memoryTypes[index].propertyFlags;
      if (allowed && (flags & required) == required) return index;
    }
    return std::numeric_limits<std::uint32_t>::max();
  }

  [[nodiscard]] bool Fail(const char* message) {
    last_error = message;
    return false;
  }

  // ---- Slot lifetime ---------------------------------------------------------
  void DestroySlot(Slot* slot) const {
    if (slot->query_pool != VK_NULL_HANDLE && procedures.destroy_query_pool != nullptr) {
      procedures.destroy_query_pool(device, slot->query_pool, nullptr);
    }
    if (slot->params_mapped != nullptr) procedures.unmap_memory(device, slot->params_memory);
    if (slot->params != VK_NULL_HANDLE) procedures.destroy_buffer(device, slot->params, nullptr);
    if (slot->params_memory != VK_NULL_HANDLE) procedures.free_memory(device, slot->params_memory, nullptr);
    // Destroying the pool frees every set allocated from it.
    if (slot->pool != VK_NULL_HANDLE) procedures.destroy_descriptor_pool(device, slot->pool, nullptr);
    if (slot->all_view != VK_NULL_HANDLE) procedures.destroy_image_view(device, slot->all_view, nullptr);
    for (auto view : slot->level_views) {
      if (view != VK_NULL_HANDLE) procedures.destroy_image_view(device, view, nullptr);
    }
    if (slot->image != VK_NULL_HANDLE) procedures.destroy_image(device, slot->image, nullptr);
    if (slot->image_memory != VK_NULL_HANDLE) procedures.free_memory(device, slot->image_memory, nullptr);
    if (slot->gi_view != VK_NULL_HANDLE) procedures.destroy_image_view(device, slot->gi_view, nullptr);
    if (slot->gi_image != VK_NULL_HANDLE) procedures.destroy_image(device, slot->gi_image, nullptr);
    if (slot->gi_memory != VK_NULL_HANDLE) procedures.free_memory(device, slot->gi_memory, nullptr);
    *slot = {};
  }

  void ReleaseRetired(bool everything) {
    std::erase_if(retired, [&](RetiredSlot& entry) {
      if (!everything && record_counter - entry.retired_at < kRetireRecords) return false;
      DestroySlot(&entry.slot);
      return true;
    });
    std::erase_if(retired_normal_captures, [&](RetiredNormalCapture& entry) {
      if (!everything && record_counter - entry.retired_at < kRetireRecords) return false;
      DestroyNormalCapture(&entry.capture);
      return true;
    });
    std::erase_if(retired_caches, [&](RetiredCache& entry) {
      if (!everything && record_counter - entry.retired_at < kRetireRecords) return false;
      DestroyCache(&entry.cache);
      return true;
    });
    std::erase_if(retired_denoise, [&](RetiredDenoise& entry) {
      if (!everything && record_counter - entry.retired_at < kRetireRecords) return false;
      DestroyDenoise(&entry.denoise);
      return true;
    });
  }

  void DestroyCacheImage(CacheImage* image) const {
    if (image->view != VK_NULL_HANDLE) procedures.destroy_image_view(device, image->view, nullptr);
    if (image->image != VK_NULL_HANDLE) procedures.destroy_image(device, image->image, nullptr);
    if (image->memory != VK_NULL_HANDLE) procedures.free_memory(device, image->memory, nullptr);
    *image = {};
  }

  void DestroyCache(Cache* target) const {
    for (auto& image : target->color) DestroyCacheImage(&image);
    for (auto& image : target->position) DestroyCacheImage(&image);
    DestroyCacheImage(&target->key);
    *target = {};
  }

  bool CreateCacheImage(
      std::uint32_t resolution, std::uint32_t layers, VkFormat format, CacheImage* out) {
    const VkImageCreateInfo image_info = {
        VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, 0u, VK_IMAGE_TYPE_2D, format,
        {resolution, resolution, 1u}, 1u, layers, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL,
        VK_IMAGE_USAGE_STORAGE_BIT, VK_SHARING_MODE_EXCLUSIVE, 0u, nullptr,
        VK_IMAGE_LAYOUT_UNDEFINED};
    if (procedures.create_image(device, &image_info, nullptr, &out->image) != VK_SUCCESS) {
      return Fail("vkCreateImage failed for the reflection cache");
    }
    VkMemoryRequirements requirements = {};
    procedures.get_image_memory_requirements(device, out->image, &requirements);
    const auto memory_type =
        FindMemoryType(requirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (memory_type == std::numeric_limits<std::uint32_t>::max()) {
      return Fail("no device-local memory type for the reflection cache");
    }
    const VkMemoryAllocateInfo allocate_info = {
        VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, requirements.size, memory_type};
    if (procedures.allocate_memory(device, &allocate_info, nullptr, &out->memory) != VK_SUCCESS
        || procedures.bind_image_memory(device, out->image, out->memory, 0u) != VK_SUCCESS) {
      return Fail("could not allocate or bind reflection cache memory");
    }
    const VkImageViewCreateInfo view_info = {
        VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0u, out->image,
        VK_IMAGE_VIEW_TYPE_2D_ARRAY, format,
        {VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
         VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY},
        {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, layers}};
    if (procedures.create_image_view(device, &view_info, nullptr, &out->view) != VK_SUCCESS) {
      return Fail("could not create a reflection cache view");
    }
    return true;
  }

  bool CreateCache(std::uint32_t resolution, std::uint32_t layers, Cache* out) {
    Cache created = {};
    created.resolution = resolution;
    created.layers = layers;
    bool ok = true;
    for (std::uint32_t index = 0u; index < 2u && ok; ++index) {
      ok = CreateCacheImage(resolution, layers, kCacheColorFormat, &created.color[index])
           && CreateCacheImage(resolution, layers, kCachePositionFormat, &created.position[index]);
    }
    ok = ok && CreateCacheImage(resolution, layers, kCacheKeyFormat, &created.key);
    if (!ok) {
      DestroyCache(&created);
      return false;
    }
    created.valid = true;
    *out = created;
    return true;
  }

  void DestroyDenoise(Denoise* target) const {
    for (auto* group : {&target->guide, &target->depth, &target->radiance, &target->stats}) {
      for (auto& image : *group) DestroyCacheImage(&image);
    }
    DestroyCacheImage(&target->reprojected);
    DestroyCacheImage(&target->average);
    *target = {};
  }

  // A sampled + storage 2D image (GENERAL layout throughout) for the denoiser.
  bool CreateDenoiseImage(VkExtent2D extent, VkFormat format, CacheImage* out) {
    const VkImageCreateInfo image_info = {
        VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, 0u, VK_IMAGE_TYPE_2D, format,
        {extent.width, extent.height, 1u}, 1u, 1u, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL,
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT, VK_SHARING_MODE_EXCLUSIVE, 0u,
        nullptr, VK_IMAGE_LAYOUT_UNDEFINED};
    if (procedures.create_image(device, &image_info, nullptr, &out->image) != VK_SUCCESS) {
      return Fail("vkCreateImage failed for the reflection denoiser");
    }
    VkMemoryRequirements requirements = {};
    procedures.get_image_memory_requirements(device, out->image, &requirements);
    const auto memory_type =
        FindMemoryType(requirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (memory_type == std::numeric_limits<std::uint32_t>::max()) {
      return Fail("no device-local memory type for the reflection denoiser");
    }
    const VkMemoryAllocateInfo allocate_info = {
        VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, requirements.size, memory_type};
    if (procedures.allocate_memory(device, &allocate_info, nullptr, &out->memory) != VK_SUCCESS
        || procedures.bind_image_memory(device, out->image, out->memory, 0u) != VK_SUCCESS) {
      return Fail("could not allocate or bind reflection denoiser memory");
    }
    const VkImageViewCreateInfo view_info = {
        VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0u, out->image,
        VK_IMAGE_VIEW_TYPE_2D, format,
        {VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
         VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY},
        {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u}};
    if (procedures.create_image_view(device, &view_info, nullptr, &out->view) != VK_SUCCESS) {
      return Fail("could not create a reflection denoiser view");
    }
    return true;
  }

  bool CreateDenoise(VkExtent2D extent, Denoise* out) {
    Denoise created = {};
    created.extent = extent;
    const VkExtent2D average_extent = {
        std::max(1u, (extent.width + 7u) / 8u), std::max(1u, (extent.height + 7u) / 8u)};
    bool ok = true;
    for (std::uint32_t index = 0u; index < 2u && ok; ++index) {
      ok = CreateDenoiseImage(extent, kDenoiseGuideFormat, &created.guide[index])
           && CreateDenoiseImage(extent, kDenoiseDepthFormat, &created.depth[index])
           && CreateDenoiseImage(extent, kDenoiseRadianceFormat, &created.radiance[index])
           && CreateDenoiseImage(extent, kDenoiseStatsFormat, &created.stats[index]);
    }
    ok = ok && CreateDenoiseImage(extent, kDenoiseRadianceFormat, &created.reprojected)
         && CreateDenoiseImage(average_extent, kDenoiseRadianceFormat, &created.average);
    if (!ok) {
      DestroyDenoise(&created);
      return false;
    }
    created.valid = true;
    *out = created;
    return true;
  }

  void DestroyNormalCapture(NormalCapture* capture) const {
    if (capture->pool != VK_NULL_HANDLE) procedures.destroy_descriptor_pool(device, capture->pool, nullptr);
    if (capture->view != VK_NULL_HANDLE) procedures.destroy_image_view(device, capture->view, nullptr);
    if (capture->image != VK_NULL_HANDLE) procedures.destroy_image(device, capture->image, nullptr);
    if (capture->memory != VK_NULL_HANDLE) procedures.free_memory(device, capture->memory, nullptr);
    *capture = {};
  }

  // Creates the capture image (sampled by SSGI, written here as storage) and
  // the set 1 descriptor set the copy shader writes it through.
  bool CreateNormalCapture(VkExtent2D extent, NormalCapture* out) {
    NormalCapture capture = {};
    capture.extent = extent;
    const VkImageCreateInfo image_info = {
        VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, 0u, VK_IMAGE_TYPE_2D, kNormalFormat,
        {extent.width, extent.height, 1u}, 1u, 1u, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL,
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT,
        VK_SHARING_MODE_EXCLUSIVE, 0u, nullptr, VK_IMAGE_LAYOUT_UNDEFINED};
    if (procedures.create_image(device, &image_info, nullptr, &capture.image) != VK_SUCCESS) {
      return Fail("vkCreateImage failed for the normal capture");
    }
    VkMemoryRequirements requirements = {};
    procedures.get_image_memory_requirements(device, capture.image, &requirements);
    const auto memory_type =
        FindMemoryType(requirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (memory_type == std::numeric_limits<std::uint32_t>::max()) {
      DestroyNormalCapture(&capture);
      return Fail("no device-local memory type for the normal capture");
    }
    const VkMemoryAllocateInfo allocate_info = {
        VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, requirements.size, memory_type};
    if (procedures.allocate_memory(device, &allocate_info, nullptr, &capture.memory) != VK_SUCCESS
        || procedures.bind_image_memory(device, capture.image, capture.memory, 0u) != VK_SUCCESS) {
      DestroyNormalCapture(&capture);
      return Fail("could not allocate or bind normal capture memory");
    }
    const VkImageViewCreateInfo view_info = {
        VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0u, capture.image,
        VK_IMAGE_VIEW_TYPE_2D, kNormalFormat,
        {VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
         VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY},
        {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u}};
    if (procedures.create_image_view(device, &view_info, nullptr, &capture.view) != VK_SUCCESS) {
      DestroyNormalCapture(&capture);
      return Fail("could not create the normal capture view");
    }
    const VkDescriptorPoolSize pool_size = {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u};
    const VkDescriptorPoolCreateInfo pool_info = {
        VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0u, 1u, 1u, &pool_size};
    if (procedures.create_descriptor_pool(device, &pool_info, nullptr, &capture.pool) != VK_SUCCESS) {
      DestroyNormalCapture(&capture);
      return Fail("vkCreateDescriptorPool failed for the normal capture");
    }
    const VkDescriptorSetAllocateInfo set_info = {
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, capture.pool, 1u, &set1_layout};
    if (procedures.allocate_descriptor_sets(device, &set_info, &capture.set) != VK_SUCCESS) {
      DestroyNormalCapture(&capture);
      return Fail("vkAllocateDescriptorSets failed for the normal capture");
    }
    const VkDescriptorImageInfo image_descriptor = {VK_NULL_HANDLE, capture.view, VK_IMAGE_LAYOUT_GENERAL};
    const VkWriteDescriptorSet write = {
        VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, capture.set, 1u, 0u, 1u,
        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &image_descriptor, nullptr, nullptr};
    procedures.update_descriptor_sets(device, 1u, &write, 0u, nullptr);
    capture.valid = true;
    *out = capture;
    return true;
  }

  static void UnpublishNormals() {
    sssr::g_normal_view.store(0u, std::memory_order_relaxed);
    sssr::g_normal_tick_ms.store(0u, std::memory_order_relaxed);
  }

  // pyramid = false (the RT reflection pass): no hi-Z pyramid, no reduce sets, binding 2 unwritten
  // (the RT trace does not use it).
  bool CreateSlot(VkExtent2D base, Slot* out, bool pyramid = true) {
    Slot slot = {};
    slot.base_extent = base;

    // Pyramid level k holds depth level k + 1: sizes round up.
    VkExtent2D extent = base;
    while (pyramid && slot.level_count < kMaxLevels) {
      extent = {std::max(1u, (extent.width + 1u) / 2u), std::max(1u, (extent.height + 1u) / 2u)};
      slot.level_extents[slot.level_count++] = extent;
      if (extent.width == 1u && extent.height == 1u) break;
    }

    VkMemoryRequirements requirements = {};
    std::uint32_t memory_type = 0u;
    VkMemoryAllocateInfo allocate_info = {};
    if (pyramid) {
      const VkImageCreateInfo image_info = {
          VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, 0u, VK_IMAGE_TYPE_2D, kPyramidFormat,
          {slot.level_extents[0].width, slot.level_extents[0].height, 1u},
          slot.level_count, 1u, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL,
          VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT,
          VK_SHARING_MODE_EXCLUSIVE, 0u, nullptr, VK_IMAGE_LAYOUT_UNDEFINED};
      if (procedures.create_image(device, &image_info, nullptr, &slot.image) != VK_SUCCESS) {
        return Fail("vkCreateImage failed for the hi-Z pyramid");
      }
      procedures.get_image_memory_requirements(device, slot.image, &requirements);
      memory_type = FindMemoryType(requirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
      if (memory_type == std::numeric_limits<std::uint32_t>::max()) {
        DestroySlot(&slot);
        return Fail("no device-local memory type for the hi-Z pyramid");
      }
      allocate_info = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, requirements.size, memory_type};
      if (procedures.allocate_memory(device, &allocate_info, nullptr, &slot.image_memory) != VK_SUCCESS
          || procedures.bind_image_memory(device, slot.image, slot.image_memory, 0u) != VK_SUCCESS) {
        DestroySlot(&slot);
        return Fail("could not allocate or bind hi-Z pyramid memory");
      }

      const VkComponentMapping identity = {
          VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
          VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY};
      for (std::uint32_t level = 0u; level < slot.level_count; ++level) {
        const VkImageViewCreateInfo view_info = {
            VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0u, slot.image,
            VK_IMAGE_VIEW_TYPE_2D, kPyramidFormat, identity,
            {VK_IMAGE_ASPECT_COLOR_BIT, level, 1u, 0u, 1u}};
        if (procedures.create_image_view(device, &view_info, nullptr, &slot.level_views[level])
            != VK_SUCCESS) {
          DestroySlot(&slot);
          return Fail("could not create a hi-Z level view");
        }
      }
      const VkImageViewCreateInfo all_info = {
          VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0u, slot.image,
          VK_IMAGE_VIEW_TYPE_2D, kPyramidFormat, identity,
          {VK_IMAGE_ASPECT_COLOR_BIT, 0u, slot.level_count, 0u, 1u}};
      if (procedures.create_image_view(device, &all_info, nullptr, &slot.all_view) != VK_SUCCESS) {
        DestroySlot(&slot);
        return Fail("could not create the hi-Z pyramid view");
      }
    }

    // Parameter buffer (host visible, persistently mapped).
    const VkBufferCreateInfo buffer_info = {
        VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0u, kParamsSize,
        VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, VK_SHARING_MODE_EXCLUSIVE, 0u, nullptr};
    if (procedures.create_buffer(device, &buffer_info, nullptr, &slot.params) != VK_SUCCESS) {
      DestroySlot(&slot);
      return Fail("vkCreateBuffer failed for the SSSR parameters");
    }
    procedures.get_buffer_memory_requirements(device, slot.params, &requirements);
    memory_type = FindMemoryType(
        requirements.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (memory_type == std::numeric_limits<std::uint32_t>::max()) {
      DestroySlot(&slot);
      return Fail("no host-visible memory type for the SSSR parameters");
    }
    allocate_info = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, requirements.size, memory_type};
    if (procedures.allocate_memory(device, &allocate_info, nullptr, &slot.params_memory) != VK_SUCCESS
        || procedures.bind_buffer_memory(device, slot.params, slot.params_memory, 0u) != VK_SUCCESS
        || procedures.map_memory(device, slot.params_memory, 0u, VK_WHOLE_SIZE, 0u, &slot.params_mapped)
               != VK_SUCCESS) {
      DestroySlot(&slot);
      return Fail("could not allocate or map the SSSR parameters");
    }
    std::memset(slot.params_mapped, 0, static_cast<std::size_t>(kParamsSize));

    if (timing_available) {
      const VkQueryPoolCreateInfo query_info = {
          VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, nullptr, 0u, VK_QUERY_TYPE_TIMESTAMP,
          kTimestampCount, 0u};
      if (procedures.create_query_pool(device, &query_info, nullptr, &slot.query_pool)
          != VK_SUCCESS) {
        slot.query_pool = VK_NULL_HANDLE;  // timing is optional
      }
    }

#ifdef DETROIT_RT_POC
    // RT GI (Dec 2): the RT slot's GI image (rgba16f, the pass's size / divisor). Not fatal: without it there
    // is no RT GI.
    if (!pyramid && rt_poc::GiAvailable()) {
      const std::uint32_t divisor = rt_poc::GiDivisor();
      slot.gi_extent = {std::max(1u, (base.width + divisor - 1u) / divisor),
                        std::max(1u, (base.height + divisor - 1u) / divisor)};
      const VkImageCreateInfo gi_info = {
          VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, 0u, VK_IMAGE_TYPE_2D, VK_FORMAT_R16G16B16A16_SFLOAT,
          {slot.gi_extent.width, slot.gi_extent.height, 1u}, 1u, 1u, VK_SAMPLE_COUNT_1_BIT,
          VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT,
          VK_SHARING_MODE_EXCLUSIVE, 0u, nullptr, VK_IMAGE_LAYOUT_UNDEFINED};
      bool gi_ok = procedures.create_image(device, &gi_info, nullptr, &slot.gi_image) == VK_SUCCESS;
      if (gi_ok) {
        VkMemoryRequirements gi_requirements = {};
        procedures.get_image_memory_requirements(device, slot.gi_image, &gi_requirements);
        const std::uint32_t gi_type =
            FindMemoryType(gi_requirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        const VkMemoryAllocateInfo gi_allocate = {
            VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, gi_requirements.size, gi_type};
        gi_ok = gi_type != std::numeric_limits<std::uint32_t>::max()
                && procedures.allocate_memory(device, &gi_allocate, nullptr, &slot.gi_memory) == VK_SUCCESS
                && procedures.bind_image_memory(device, slot.gi_image, slot.gi_memory, 0u) == VK_SUCCESS;
      }
      if (gi_ok) {
        const VkImageViewCreateInfo gi_view_info = {
            VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0u, slot.gi_image, VK_IMAGE_VIEW_TYPE_2D,
            VK_FORMAT_R16G16B16A16_SFLOAT,
            {VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
             VK_COMPONENT_SWIZZLE_IDENTITY},
            {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u}};
        gi_ok = procedures.create_image_view(device, &gi_view_info, nullptr, &slot.gi_view) == VK_SUCCESS;
      }
      if (!gi_ok) {
        if (slot.gi_view != VK_NULL_HANDLE) procedures.destroy_image_view(device, slot.gi_view, nullptr);
        if (slot.gi_image != VK_NULL_HANDLE) procedures.destroy_image(device, slot.gi_image, nullptr);
        if (slot.gi_memory != VK_NULL_HANDLE) procedures.free_memory(device, slot.gi_memory, nullptr);
        slot.gi_view = VK_NULL_HANDLE;
        slot.gi_image = VK_NULL_HANDLE;
        slot.gi_memory = VK_NULL_HANDLE;
        slot.gi_extent = {0u, 0u};
      }
    }
#endif

    // Descriptor sets: one per reduce level plus the trace set.
    // Every set uses the full set 1 layout; only the trace set fills bindings 4-21.
    const std::array<VkDescriptorPoolSize, 3u> pool_sizes = {{
        // + 5 denoiser samplers (trace set)
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 2u * (kMaxLevels + 1u) + 5u},
        // + cache images, 8 denoiser images and the RT GI image (trace set)
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, kMaxLevels + 1u + 5u + 8u + 1u},
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, kMaxLevels + 1u},
    }};
    const VkDescriptorPoolCreateInfo pool_info = {
        VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0u, kMaxLevels + 1u,
        static_cast<std::uint32_t>(pool_sizes.size()), pool_sizes.data()};
    if (procedures.create_descriptor_pool(device, &pool_info, nullptr, &slot.pool) != VK_SUCCESS) {
      DestroySlot(&slot);
      return Fail("vkCreateDescriptorPool failed");
    }
    std::array<VkDescriptorSetLayout, kMaxLevels + 1u> layouts = {};
    layouts.fill(set1_layout);
    std::array<VkDescriptorSet, kMaxLevels + 1u> sets = {};
    const std::uint32_t set_count = slot.level_count + 1u;
    const VkDescriptorSetAllocateInfo allocate_sets = {
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, slot.pool, set_count, layouts.data()};
    if (procedures.allocate_descriptor_sets(device, &allocate_sets, sets.data()) != VK_SUCCESS) {
      DestroySlot(&slot);
      return Fail("vkAllocateDescriptorSets failed");
    }
    for (std::uint32_t level = 0u; level < slot.level_count; ++level) slot.reduce_sets[level] = sets[level];
    slot.trace_set = sets[slot.level_count];

    std::array<VkWriteDescriptorSet, 2u * kMaxLevels + 2u> writes = {};
    std::array<VkDescriptorImageInfo, 2u * kMaxLevels + 1u> images = {};
    VkDescriptorBufferInfo buffer_descriptor = {slot.params, 0u, sizeof(sssr::Constants)};
    std::uint32_t write_count = 0u;
    std::uint32_t image_count = 0u;
    for (std::uint32_t level = 0u; level < slot.level_count; ++level) {
      images[image_count] = {VK_NULL_HANDLE, slot.level_views[level], VK_IMAGE_LAYOUT_GENERAL};
      writes[write_count++] = {
          VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, slot.reduce_sets[level], 1u, 0u,
          1u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &images[image_count], nullptr, nullptr};
      ++image_count;
      if (level > 0u) {
        images[image_count] = {sampler, slot.level_views[level - 1u], VK_IMAGE_LAYOUT_GENERAL};
        writes[write_count++] = {
            VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, slot.reduce_sets[level], 0u, 0u,
            1u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &images[image_count], nullptr, nullptr};
        ++image_count;
      }
    }
    if (pyramid) {
      images[image_count] = {sampler, slot.all_view, VK_IMAGE_LAYOUT_GENERAL};
      writes[write_count++] = {
          VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, slot.trace_set, 2u, 0u,
          1u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &images[image_count], nullptr, nullptr};
      ++image_count;
    }
    writes[write_count++] = {
        VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, slot.trace_set, 3u, 0u,
        1u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &buffer_descriptor, nullptr};
    if (slot.gi_view != VK_NULL_HANDLE) {
      images[image_count] = {VK_NULL_HANDLE, slot.gi_view, VK_IMAGE_LAYOUT_GENERAL};
      writes[write_count++] = {
          VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, slot.trace_set, 22u, 0u,
          1u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &images[image_count], nullptr, nullptr};
      ++image_count;
    }
    procedures.update_descriptor_sets(device, write_count, writes.data(), 0u, nullptr);

    slot.valid = true;
    *out = slot;
    return true;
  }

  // ---- Objects tied to the game's pipeline layout ------------------------------
  // spec_value >= 0 sets specialization constant 0 (int). layout: VK_NULL_HANDLE = pipeline_layout.
  bool CreatePipeline(
      std::span<const std::uint32_t> spirv, VkPipeline* pipeline, std::int32_t spec_value = -1,
      VkPipelineLayout layout = VK_NULL_HANDLE) {
    const VkShaderModuleCreateInfo module_info = {
        VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0u, spirv.size_bytes(), spirv.data()};
    VkShaderModule module = VK_NULL_HANDLE;
    if (procedures.create_shader_module(device, &module_info, nullptr, &module) != VK_SUCCESS) {
      return Fail("vkCreateShaderModule failed");
    }
    const VkSpecializationMapEntry spec_entry = {0u, 0u, sizeof(std::int32_t)};
    const VkSpecializationInfo spec_info = {1u, &spec_entry, sizeof(spec_value), &spec_value};
    const VkPipelineShaderStageCreateInfo stage = {
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0u,
        VK_SHADER_STAGE_COMPUTE_BIT, module, "main", spec_value >= 0 ? &spec_info : nullptr};
    const VkComputePipelineCreateInfo pipeline_info = {
        VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0u, stage,
        layout != VK_NULL_HANDLE ? layout : pipeline_layout, VK_NULL_HANDLE, 0};
    const VkResult result = procedures.create_compute_pipelines(
        device, pipeline_disk_cache::Get(device, get_device_proc_addr), 1u, &pipeline_info, nullptr, pipeline);
    procedures.destroy_shader_module(device, module, nullptr);
    if (result == VK_SUCCESS) pipeline_disk_cache::NoteCreated(spirv.data(), spirv.size_bytes());
    return result == VK_SUCCESS ? true : Fail("vkCreateComputePipelines failed");
  }

  void DestroyPipelineObjects() {
    // The denoiser objects first: their layout may be pipeline_layout itself.
    for (auto& pipeline : denoise_pipelines) {
      if (pipeline != VK_NULL_HANDLE) procedures.destroy_pipeline(device, pipeline, nullptr);
      pipeline = VK_NULL_HANDLE;
    }
    if (denoise_layout_owned && denoise_layout != VK_NULL_HANDLE) {
      procedures.destroy_pipeline_layout(device, denoise_layout, nullptr);
    }
    denoise_layout = VK_NULL_HANDLE;
    denoise_layout_owned = false;
    denoise_key_set0 = VK_NULL_HANDLE;
    denoise_key_push_count = 0u;
    denoise_pipelines_failed = false;
    for (auto* pipeline : {&first_pipeline, &reduce_pipeline, &trace_pipeline, &normal_pipeline,
                           &cache_clear_pipeline, &cache_fill_pipeline,
                           &cache_reproject_pipelines[0],
                           &cache_reproject_pipelines[1], &cache_reproject_pipelines[2],
                           &cache_reproject_pipelines[3], &cache_splat_pipelines[0], &cache_splat_pipelines[1],
                           &cache_splat_pipelines[2]}) {
      if (*pipeline != VK_NULL_HANDLE) procedures.destroy_pipeline(device, *pipeline, nullptr);
      *pipeline = VK_NULL_HANDLE;
    }
#ifdef DETROIT_RT_POC
    // The current RT pass pipelines (their layouts belong to rt_poc). Ones replaced earlier were kept
    // for frames in flight and are not tracked.
    for (auto* list : {&rt_trace_pipelines, &rt_aim_pipelines, &rt_leaf_pipelines, &rt_leaf_aim_pipelines}) {
      for (auto& pipeline : *list) {
        if (pipeline != VK_NULL_HANDLE) procedures.destroy_pipeline(device, pipeline, nullptr);
        pipeline = VK_NULL_HANDLE;
      }
    }
    rt_trace_layouts = {};
    rt_aim_layouts = {};
    rt_leaf_layouts = {};
    rt_leaf_aim_layouts = {};
    if (rt_memory_pipeline != VK_NULL_HANDLE) procedures.destroy_pipeline(device, rt_memory_pipeline, nullptr);
    rt_memory_pipeline = VK_NULL_HANDLE;
    rt_memory_layout = VK_NULL_HANDLE;
    if (rt_resolve_pipeline != VK_NULL_HANDLE) procedures.destroy_pipeline(device, rt_resolve_pipeline, nullptr);
    rt_resolve_pipeline = VK_NULL_HANDLE;
    rt_resolve_layout = VK_NULL_HANDLE;
    if (rt_gi_pipeline != VK_NULL_HANDLE) procedures.destroy_pipeline(device, rt_gi_pipeline, nullptr);
    rt_gi_pipeline = VK_NULL_HANDLE;
    rt_gi_layout = VK_NULL_HANDLE;
#endif
    if (pipeline_layout != VK_NULL_HANDLE) {
      procedures.destroy_pipeline_layout(device, pipeline_layout, nullptr);
      pipeline_layout = VK_NULL_HANDLE;
    }
    if (set1_layout != VK_NULL_HANDLE) {
      procedures.destroy_descriptor_set_layout(device, set1_layout, nullptr);
      set1_layout = VK_NULL_HANDLE;
    }

    key_set0_layout = VK_NULL_HANDLE;
    key_push_range_count = 0u;
  }

  static bool SamePushRanges(
      const std::array<VkPushConstantRange, 4u>& a, std::uint32_t a_count,
      const std::array<VkPushConstantRange, 4u>& b, std::uint32_t b_count) {
    if (a_count != b_count) return false;
    for (std::uint32_t index = 0u; index < a_count; ++index) {
      if (a[index].stageFlags != b[index].stageFlags || a[index].offset != b[index].offset
          || a[index].size != b[index].size) {
        return false;
      }
    }
    return true;
  }

  bool EnsurePipelines(const SssrGameLayout& game) {
    if (game.set0_layout == VK_NULL_HANDLE || game.push_constant_range_count > 4u) {
      return Fail("the game's pipeline layout is not tracked");
    }
    if (pipeline_layout != VK_NULL_HANDLE) {
      // One game layout is supported; a different one is refused (the objects
      // may still be referenced by command buffers in flight).
      return key_set0_layout == game.set0_layout
                     && SamePushRanges(key_push_ranges, key_push_range_count,
                                       game.push_constant_ranges, game.push_constant_range_count)
                 ? true
                 : Fail("the game's SSR pipeline layout changed");
    }

    if (sampler == VK_NULL_HANDLE) {
      const VkSamplerCreateInfo sampler_info = {
          VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, nullptr, 0u, VK_FILTER_NEAREST, VK_FILTER_NEAREST,
          VK_SAMPLER_MIPMAP_MODE_NEAREST, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
          VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
          0.0f, VK_FALSE, 1.0f, VK_FALSE, VK_COMPARE_OP_ALWAYS, 0.0f, VK_LOD_CLAMP_NONE,
          VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK, VK_FALSE};
      if (procedures.create_sampler(device, &sampler_info, nullptr, &sampler) != VK_SUCCESS) {
        return Fail("vkCreateSampler failed");
      }
    }
    if (linear_sampler == VK_NULL_HANDLE) {
      // Bilinear history reads of the reflection denoiser (single-level images).
      const VkSamplerCreateInfo sampler_info = {
          VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, nullptr, 0u, VK_FILTER_LINEAR, VK_FILTER_LINEAR,
          VK_SAMPLER_MIPMAP_MODE_NEAREST, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
          VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
          0.0f, VK_FALSE, 1.0f, VK_FALSE, VK_COMPARE_OP_ALWAYS, 0.0f, 0.0f,
          VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK, VK_FALSE};
      if (procedures.create_sampler(device, &sampler_info, nullptr, &linear_sampler) != VK_SUCCESS) {
        return Fail("vkCreateSampler failed for the reflection denoiser");
      }
    }

    // 0-3: pyramid / trace / parameters; 4-8: reflection cache (this frame's
    // colour + position, last frame's colour + position, distance keys). The
    // cache lives in set 1 on purpose: binding a set 2 of our own on the
    // compute bind point replaced the game's set 2, which later compute passes
    // (skin subsurface scattering) still rely on - skin turned black or white.
    // 9-21: reflection denoiser (see detroit_sssr_denoise.comp.vk.glsl); the
    // trace writes 9-10 (the guide), the denoiser passes use all of them.
#ifdef DETROIT_RT_POC
    constexpr std::size_t kSet1Bindings = 23u;  // + 22: the RT GI image (research builds, Dec 2)
#else
    constexpr std::size_t kSet1Bindings = 22u;
#endif
    const std::array<VkDescriptorSetLayoutBinding, kSet1Bindings> bindings = {{
        {0u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {2u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {3u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {4u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {5u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {6u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {7u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {8u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {9u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {10u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {11u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {12u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {13u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {14u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {15u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {16u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {17u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {18u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {19u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {20u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {21u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
#ifdef DETROIT_RT_POC
        {22u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
#endif
    }};
    const VkDescriptorSetLayoutCreateInfo set_layout_info = {
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0u,
        static_cast<std::uint32_t>(bindings.size()), bindings.data()};
    if (procedures.create_descriptor_set_layout(device, &set_layout_info, nullptr, &set1_layout)
        != VK_SUCCESS) {
      return Fail("vkCreateDescriptorSetLayout failed");
    }

    // Set 0 is the game's own layout handle (identically defined = compatible);
    // the push constant ranges mirror the game's so push constants stay valid.
    const std::array<VkDescriptorSetLayout, 2u> set_layouts = {game.set0_layout, set1_layout};
    const VkPipelineLayoutCreateInfo layout_info = {
        VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0u,
        static_cast<std::uint32_t>(set_layouts.size()), set_layouts.data(),
        game.push_constant_range_count,
        game.push_constant_range_count != 0u ? game.push_constant_ranges.data() : nullptr};
    if (procedures.create_pipeline_layout(device, &layout_info, nullptr, &pipeline_layout) != VK_SUCCESS) {
      DestroyPipelineObjects();
      return Fail("vkCreatePipelineLayout failed");
    }
    if (!CreatePipeline(kDepthFirstSpirv, &first_pipeline)
        || !CreatePipeline(kDepthReduceSpirv, &reduce_pipeline)
        || !CreatePipeline(kTraceSpirv, &trace_pipeline)
        || !CreatePipeline(kNormalCopySpirv, &normal_pipeline)
        || !CreatePipeline(kCacheClearSpirv, &cache_clear_pipeline)
        || !CreatePipeline(kCacheFillSpirv, &cache_fill_pipeline)
        || !CreatePipeline(kCacheReprojectSpirv, &cache_reproject_pipelines[0], 0)
        || !CreatePipeline(kCacheReprojectSpirv, &cache_reproject_pipelines[1], 1)
        || !CreatePipeline(kCacheReprojectSpirv, &cache_reproject_pipelines[2], 2)
        || !CreatePipeline(kCacheReprojectSpirv, &cache_reproject_pipelines[3], 3)
        || !CreatePipeline(kCacheSplatSpirv, &cache_splat_pipelines[0], 0)
        || !CreatePipeline(kCacheSplatSpirv, &cache_splat_pipelines[1], 1)
        || !CreatePipeline(kCacheSplatSpirv, &cache_splat_pipelines[2], 2)) {
      DestroyPipelineObjects();
      return false;
    }
    key_set0_layout = game.set0_layout;
    key_push_ranges = game.push_constant_ranges;
    key_push_range_count = game.push_constant_range_count;
    return true;
  }

  // Pipelines of the reflection denoiser, recorded at the game's SSR temporal
  // dispatch. Its set 0 layout is used as is (so the game's bound set 0, including
  // the dynamic b52 offset, stays valid); if it is the trace's layout, the trace's
  // pipeline layout is shared. One game layout is supported; a different one later
  // is refused (the objects may still be referenced by command buffers in flight).
  bool EnsureDenoisePipelines(const SssrGameLayout& game) {
    if (pipeline_layout == VK_NULL_HANDLE || set1_layout == VK_NULL_HANDLE
        || linear_sampler == VK_NULL_HANDLE) {
      return Fail("the SSSR passes are not set up yet");
    }
    if (game.set0_layout == VK_NULL_HANDLE || game.push_constant_range_count > 4u) {
      return Fail("the game's SSR temporal pipeline layout is not tracked");
    }
    if (denoise_layout != VK_NULL_HANDLE) {
      return denoise_key_set0 == game.set0_layout
                     && SamePushRanges(denoise_key_push_ranges, denoise_key_push_count,
                                       game.push_constant_ranges, game.push_constant_range_count)
                 ? true
                 : Fail("the game's SSR temporal pipeline layout changed");
    }
    if (denoise_pipelines_failed) return Fail(denoise_pipelines_error);
    VkPipelineLayout layout = VK_NULL_HANDLE;
    bool owned = false;
    if (game.set0_layout == key_set0_layout
        && SamePushRanges(key_push_ranges, key_push_range_count,
                          game.push_constant_ranges, game.push_constant_range_count)) {
      layout = pipeline_layout;
    } else {
      const std::array<VkDescriptorSetLayout, 2u> set_layouts = {game.set0_layout, set1_layout};
      const VkPipelineLayoutCreateInfo layout_info = {
          VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0u,
          static_cast<std::uint32_t>(set_layouts.size()), set_layouts.data(),
          game.push_constant_range_count,
          game.push_constant_range_count != 0u ? game.push_constant_ranges.data() : nullptr};
      if (procedures.create_pipeline_layout(device, &layout_info, nullptr, &layout) != VK_SUCCESS) {
        denoise_pipelines_failed = true;
        denoise_pipelines_error = "vkCreatePipelineLayout failed for the reflection denoiser";
        return Fail(denoise_pipelines_error);
      }
      owned = true;
    }
    std::array<VkPipeline, 3u> created = {};
    for (std::int32_t pass = 0; pass < 3; ++pass) {
      if (!CreatePipeline(kDenoiseSpirv, &created[static_cast<std::size_t>(pass)], pass, layout)) {
        for (auto pipeline : created) {
          if (pipeline != VK_NULL_HANDLE) procedures.destroy_pipeline(device, pipeline, nullptr);
        }
        if (owned) procedures.destroy_pipeline_layout(device, layout, nullptr);
        denoise_pipelines_failed = true;
        denoise_pipelines_error = "the reflection denoiser pipelines could not be created";
        return Fail(denoise_pipelines_error);
      }
    }
    denoise_pipelines = created;
    denoise_layout = layout;
    denoise_layout_owned = owned;
    denoise_key_set0 = game.set0_layout;
    denoise_key_push_ranges = game.push_constant_ranges;
    denoise_key_push_count = game.push_constant_range_count;
    return true;
  }

  // ---- Shared by the SSSR record and the RT reflection pass -------------------------
  // The game's SSR normal target, captured for the SSGI passes later in the frame. Failure here
  // only skips the capture (SSGI then keeps its depth-rebuilt normals). True = capture this record.
  bool PrepareNormalCapture(std::uint32_t normal_width, std::uint32_t normal_height) {
    const VkExtent2D normal_extent = {normal_width, normal_height};
    const bool blocked = normal_capture_failed
                         && normal_capture_failed_extent.width == normal_extent.width
                         && normal_capture_failed_extent.height == normal_extent.height;
    if (normal_width == 0u || normal_height == 0u || blocked) return false;
    if (!normal_capture.valid || normal_capture.extent.width != normal_extent.width
        || normal_capture.extent.height != normal_extent.height) {
      if (normal_capture.valid) {
        // SSGI may still read the old one in frames in flight: retire it.
        retired_normal_captures.push_back({normal_capture, record_counter});
        normal_capture = {};
        UnpublishNormals();
      }
      if (!CreateNormalCapture(normal_extent, &normal_capture)) {
        normal_capture_failed = true;  // last_error keeps the reason
        normal_capture_failed_extent = normal_extent;
      } else {
        normal_capture_failed = false;
      }
    }
    return normal_capture.valid;
  }

  void RecordNormalCapture(VkCommandBuffer command_buffer, std::uint32_t normal_width, std::uint32_t normal_height) {
    const auto& proc = procedures;
    // Discard the old contents; wait for last frame's SSGI reads (compute).
    const VkImageMemoryBarrier normal_acquire = {
        VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_READ_BIT,
        VK_ACCESS_SHADER_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
        VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, normal_capture.image,
        {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u}};
    proc.cmd_pipeline_barrier(
        command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0u, 0u, nullptr, 0u, nullptr, 1u, &normal_acquire);
    // Reads the game's normal target through the game's still-bound set 0.
    proc.cmd_bind_pipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, normal_pipeline);
    proc.cmd_bind_descriptor_sets(
        command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout, 1u, 1u,
        &normal_capture.set, 0u, nullptr);
    proc.cmd_dispatch(
        command_buffer, (normal_width + kGroupSize - 1u) / kGroupSize,
        (normal_height + kGroupSize - 1u) / kGroupSize, 1u);
    // Visibility for the SSGI reads comes from the compute write -> read memory barrier the
    // caller records next (it covers every compute write).
    sssr::g_normal_width.store(normal_width, std::memory_order_relaxed);
    sssr::g_normal_height.store(normal_height, std::memory_order_relaxed);
    sssr::g_normal_view.store(
        reinterpret_cast<std::uint64_t>(normal_capture.view), std::memory_order_relaxed);
    sssr::g_normal_tick_ms.store(
        static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
                                       std::chrono::steady_clock::now().time_since_epoch())
                                       .count()),
        std::memory_order_release);
  }

  // Reflection denoiser images: full size while the denoiser runs, else the 1x1 stand-in (also
  // after a failed creation at this size, until the size changes). False = not even the stand-in.
  bool PrepareDenoise(VkExtent2D base, bool wanted) {
    const bool blocked = denoise_failed && denoise_failed_extent.width == base.width
                         && denoise_failed_extent.height == base.height;
    const VkExtent2D extent = wanted && !blocked ? base : VkExtent2D{1u, 1u};
    if (!denoise.valid || denoise.extent.width != extent.width || denoise.extent.height != extent.height) {
      if (denoise.valid) {
        // Frames in flight may still use the old images: retire, don't destroy.
        retired_denoise.push_back({denoise, record_counter});
        denoise = {};
      }
      denoise_history_valid = false;
      if (!CreateDenoise(extent, &denoise)) {
        if (extent.width == 1u && extent.height == 1u) return false;  // last_error keeps the reason
        denoise_failed = true;
        denoise_failed_extent = extent;
        if (!CreateDenoise({1u, 1u}, &denoise)) return false;
      } else if (extent.width != 1u || extent.height != 1u) {
        denoise_failed = false;
      }
    }
    return true;
  }

  // This frame's denoiser images into the slot's set (bindings 9-21; see the Denoise comment for
  // which parity each binding gets). The slot is not in flight any more (ring of kRingSize
  // records), and its set is not bound yet in this command buffer.
  void WriteDenoiseViews(Slot& slot) {
    const auto& dn = denoise;
    const std::uint32_t p = dn.parity;
    const std::uint32_t q = 1u - p;
    const std::array<VkImageView, 13u> views = {
        dn.guide[p].view,    dn.depth[p].view,    dn.guide[q].view,  dn.depth[q].view,
        dn.radiance[q].view, dn.stats[q].view,    dn.reprojected.view, dn.average.view,
        dn.average.view,     dn.stats[p].view,    dn.radiance[q].view, dn.stats[q].view,
        dn.radiance[p].view};
    if (views == slot.denoise_views) return;
    constexpr VkDescriptorType kStorage = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    constexpr VkDescriptorType kSampled = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    // Float history is read bilinearly; the integer stats image with the nearest sampler.
    const std::array<VkDescriptorType, 13u> types = {
        kStorage, kStorage, kSampled, kSampled, kSampled, kSampled, kStorage,
        kStorage, kSampled, kStorage, kStorage, kStorage, kStorage};
    const std::array<VkSampler, 13u> samplers = {
        VK_NULL_HANDLE, VK_NULL_HANDLE, linear_sampler, linear_sampler,
        linear_sampler, sampler, VK_NULL_HANDLE, VK_NULL_HANDLE,
        linear_sampler, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
    std::array<VkDescriptorImageInfo, 13u> images = {};
    std::array<VkWriteDescriptorSet, 13u> writes = {};
    for (std::uint32_t index = 0u; index < 13u; ++index) {
      images[index] = {samplers[index], views[index], VK_IMAGE_LAYOUT_GENERAL};
      writes[index] = {
          VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, slot.trace_set, 9u + index, 0u, 1u,
          types[index], &images[index], nullptr, nullptr};
    }
    procedures.update_descriptor_sets(device, 13u, writes.data(), 0u, nullptr);
    slot.denoise_views = views;
  }

  // First use of the denoiser images: to GENERAL.
  void InitDenoiseLayouts(VkCommandBuffer command_buffer) {
    if (denoise.initialized) return;
    const auto& dn = denoise;
    const std::array<VkImage, 10u> denoise_images = {
        dn.guide[0].image, dn.guide[1].image, dn.depth[0].image, dn.depth[1].image,
        dn.radiance[0].image, dn.radiance[1].image, dn.stats[0].image, dn.stats[1].image,
        dn.reprojected.image, dn.average.image};
    std::array<VkImageMemoryBarrier, 10u> init = {};
    for (std::size_t index = 0u; index < init.size(); ++index) {
      init[index] = {
          VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0u,
          VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
          VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
          VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, denoise_images[index],
          {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u}};
    }
    procedures.cmd_pipeline_barrier(
        command_buffer, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0u, 0u, nullptr, 0u, nullptr, static_cast<std::uint32_t>(init.size()), init.data());
    denoise.initialized = true;
  }

#ifdef DETROIT_RT_POC
  // ---- The RT reflection pass (RtPoc=4) ----------------------------------------------
  // rt_mode 1: ray traced everywhere, in place of the game's SSR ray march. rt_mode 2: split view,
  // after SSSR's or the game's trace in this command buffer (pixels left of the split are kept).
  // Only RT parts run: no reflection cache, no hi-Z pyramid, no SSSR trace, none of SSSR's
  // settings. Shared plumbing: set 1's layout, the normal capture for SSGI (mode 1) and the
  // denoiser (mode 1, with the RT pass's own denoise setting; in split view the left side's
  // denoiser, if any, covers the whole image). Called under the mutex. False = nothing recorded
  // but a timestamp (no binding changed): the caller falls back.
  bool RecordRt(VkCommandBuffer command_buffer, const SssrGameLayout& game_layout, const SssrRecordInfo& info) {
    namespace rt = renodx::games::detroitbecomehuman::dlss::rt_poc;
    const auto& proc = procedures;
    const bool full = info.rt_mode == 1u;
    // rt_mode 3 (Dec 4 2026, the author: "all features need to run independent of each other"): the support pass. The
    // reflections show the game's own (or SSSR's), RT GI / RTAO / RT shadows are on: the scene update, RT GI and the
    // colour memory run, the reflection trace does not, and the reflection outputs and denoiser are left alone.
    const bool support = info.rt_mode == 3u;
    if (rt_trace_failed) return Fail("the RT reflection pass's pipeline could not be created");
    if (!EnsurePipelines(game_layout)) return false;
    ReleaseRetired(false);

    // The trace's layout (rt_poc's: game set 0, our set 1, the scene's set 2) and pipeline.
    rt::ReflectionTraceInfo rt_info;
    rt_info.set0_layout = game_layout.set0_layout;
    rt_info.set1_layout = set1_layout;
    rt_info.push_ranges = game_layout.push_constant_ranges.data();
    rt_info.push_range_count = game_layout.push_constant_range_count;
    rt_info.width = info.width;
    rt_info.height = info.height;
    const VkPipelineLayout rt_layout = rt::ReflectionPipelineLayout(rt_info);
    if (rt_layout == VK_NULL_HANDLE) return Fail("the RT reflection pass's layout is not available");
    const std::size_t variant = full ? 1u : 0u;
    const std::int32_t split = full ? 0 : std::clamp(rt::ReflectionSplitPercent(), 0, 100);
    auto& pipeline = rt_trace_pipelines[variant];
    if (!support && (pipeline == VK_NULL_HANDLE || rt_trace_layouts[variant] != rt_layout)) {
      pipeline = VK_NULL_HANDLE;  // an old one may be in flight: kept
      if (!CreatePipeline(kRtReflectSpirv, &pipeline, split, rt_layout)) {
        rt_trace_failed = true;
        pipeline = VK_NULL_HANDLE;
        return false;  // last_error says why
      }
      rt_trace_layouts[variant] = rt_layout;
    }
    // The colour memory: the reflections' option ("Colour Memory"), and always with RT GI on (Dec 4 2026: its rays take
    // colours from it, so RT GI does not depend on a reflections option).
    const bool memory_wanted = (rt::ReflectionMemoryEnabled() && !support) || rt::GiEnabled();
    // The colour memory fill. Not fatal: without it the pass runs and the memory stays as it is.
    if (memory_wanted && !rt_memory_failed
        && (rt_memory_pipeline == VK_NULL_HANDLE || rt_memory_layout != rt_layout)) {
      rt_memory_pipeline = VK_NULL_HANDLE;  // an old one may be in flight: kept
      if (CreatePipeline(kRtMemoryFillSpirv, &rt_memory_pipeline, -1, rt_layout)) {
        rt_memory_layout = rt_layout;
      } else {
        rt_memory_failed = true;
        rt_memory_pipeline = VK_NULL_HANDLE;
      }
    }
    // Its resolve (averaging). Not fatal either: without it the fill blends each sample directly.
    if (memory_wanted && rt::ReflectionMemoryAverage() && !rt_resolve_failed
        && (rt_resolve_pipeline == VK_NULL_HANDLE || rt_resolve_layout != rt_layout)) {
      rt_resolve_pipeline = VK_NULL_HANDLE;  // an old one may be in flight: kept
      if (CreatePipeline(kRtMemoryResolveSpirv, &rt_resolve_pipeline, -1, rt_layout)) {
        rt_resolve_layout = rt_layout;
      } else {
        rt_resolve_failed = true;
        rt_resolve_pipeline = VK_NULL_HANDLE;
      }
    }
    // RT GI (Dec 2). Not fatal: without it there is no RT GI. Specialization constant 0: rays | divisor << 8.
    if (rt::GiAvailable() && !rt_gi_failed && (rt_gi_pipeline == VK_NULL_HANDLE || rt_gi_layout != rt_layout)) {
      rt_gi_pipeline = VK_NULL_HANDLE;  // an old one may be in flight: kept
      const auto gi_spec = static_cast<std::int32_t>(rt::GiRays() | (rt::GiDivisor() << 8u));
      if (CreatePipeline(kRtGiSpirv, &rt_gi_pipeline, gi_spec, rt_layout)) {
        rt_gi_layout = rt_layout;
      } else {
        rt_gi_failed = true;
        rt_gi_pipeline = VK_NULL_HANDLE;
      }
    }

    const std::size_t slot_index = static_cast<std::size_t>(rt_slot_counter % kRingSize);
    auto& slot = rt_slots[slot_index];
    const VkExtent2D base = {info.width, info.height};
    if (!slot.valid || slot.base_extent.width != base.width || slot.base_extent.height != base.height) {
      if (slot.valid) {
        // The old slot may still be read by frames in flight: retire, don't destroy.
        retired.push_back({slot, record_counter});
        slot = {};
      }
      if (!CreateSlot(base, &slot, false)) return false;
    }
    const bool capture_normals =
        (full || !sssr_captured_normals) && PrepareNormalCapture(info.normal_width, info.normal_height);
    sssr_captured_normals = false;
    // Ray traced everywhere: the denoiser images as the RT pass's setting wants them. Split view:
    // whatever the left side set up this frame (the guide bindings only need valid images).
    if (full ? !PrepareDenoise(base, info.denoise) : (!denoise.valid && !PrepareDenoise(base, false))) {
      return false;
    }

    // ---- Fallible on the CPU is done. The scene update comes first: if there is no scene yet,
    // nothing but a timestamp has been recorded and the caller falls back. ----
    const bool timing = slot.query_pool != VK_NULL_HANDLE;
    if (timing && slot.timing_pending) {
      // 0 start, 1 after the scene update, 2 after the normal capture, 3 end of the trace.
      std::array<std::uint64_t, 4u> stamps = {};
      if (proc.get_query_pool_results(
              device, slot.query_pool, 0u, 4u, sizeof(stamps), stamps.data(), sizeof(std::uint64_t),
              VK_QUERY_RESULT_64_BIT)
              == VK_SUCCESS
          && stamps[3u] > stamps[0u]) {
        // The scene update and the trace, as the label has shown since the first tests.
        rt::NoteTraceTime(static_cast<double>(stamps[3u] - stamps[0u]) * timestamp_period_ns * 1e-6);
      }
      if (slot.gi_timed) {
        std::array<std::uint64_t, 2u> gi_stamps = {};
        if (proc.get_query_pool_results(
                device, slot.query_pool, 6u, 2u, sizeof(gi_stamps), gi_stamps.data(), sizeof(std::uint64_t),
                VK_QUERY_RESULT_64_BIT)
                == VK_SUCCESS
            && gi_stamps[1u] > gi_stamps[0u]) {
          rt::NoteGiTime(static_cast<double>(gi_stamps[1u] - gi_stamps[0u]) * timestamp_period_ns * 1e-6);
        }
      }
      slot.timing_pending = false;
      slot.denoise_timed = false;
      slot.gi_timed = false;
    }
    if (timing) {
      proc.cmd_reset_query_pool(command_buffer, slot.query_pool, 0u, kTimestampCount);
      proc.cmd_write_timestamp(command_buffer, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, slot.query_pool, 0u);
    }
    // This frame's camera (the RT world space): the scene's ghost scenery and the parameters below.
    const std::uint64_t now_ms = sssr::SteadyNowMs();
    sssr::CameraMatrices camera = {};
    const bool camera_valid = sssr::CopyCamera(&camera, now_ms);
    if (camera_valid) {
      rt_info.inv_view = camera.inv_view;
      rt_info.view = camera.view;
    }
    VkDescriptorSet scene_set = VK_NULL_HANDLE;
    if (!rt::RecordReflectionScene(command_buffer, rt_info, &scene_set) || scene_set == VK_NULL_HANDLE) {
      // This command buffer reset the slot's queries: the next record takes the next slot.
      ++rt_slot_counter;
      return Fail("no ray-tracing scene for this frame yet");
    }

    // Cubemap aiming: the aim variant with this frame's cubemap pass bound as set 3. Without it
    // (aiming off, no capture this frame, any failure) the plain pipeline runs.
    VkPipeline bound_pipeline = pipeline;
    VkPipelineLayout bound_layout = rt_layout;
    VkDescriptorSet aim_set = VK_NULL_HANDLE;
    std::array<std::uint32_t, 3> aim_dynamic = {};
    rt::ReflectionAim aim;
    if (!support && !rt_aim_failed && rt::ReflectionAimForFrame(&aim)) {
      const VkPipelineLayout aim_layout = rt::ReflectionAimPipelineLayout(rt_info, aim.set_layout);
      if (aim_layout != VK_NULL_HANDLE) {
        auto& aim_pipeline = rt_aim_pipelines[variant];
        if (aim_pipeline == VK_NULL_HANDLE || rt_aim_layouts[variant] != aim_layout) {
          aim_pipeline = VK_NULL_HANDLE;  // an old one may be in flight: kept
          if (CreatePipeline(kRtReflectAimSpirv, &aim_pipeline, split, aim_layout)) {
            rt_aim_layouts[variant] = aim_layout;
          } else {
            rt_aim_failed = true;
            aim_pipeline = VK_NULL_HANDLE;
          }
        }
        if (aim_pipeline != VK_NULL_HANDLE) {
          bound_pipeline = aim_pipeline;
          bound_layout = aim_layout;
          aim_set = aim.set;
          for (std::size_t i = 0u; i < 3u; ++i) aim_dynamic[i] = aim.dynamic[i];
        }
      }
    }

    // See-through leaves (Dec 8 2026): the same trace with the game's bindless set as set 4 (its alpha-tested objects
    // are non-opaque in the scene; the trace samples their cut-out textures). Without the game's set yet, or on any
    // failure, the trace above runs (it treats them as opaque).
    VkDescriptorSet leaf_set = VK_NULL_HANDLE;
    std::uint32_t leaf_dynamic = 0u;
    rt::LeafBinding leaf;
    if (!support && !rt_leaf_failed && rt::LeafSetForFrame(&leaf)) {
      const bool aimed = aim_set != VK_NULL_HANDLE;
      const VkPipelineLayout leaf_layout =
          rt::ReflectionLeafPipelineLayout(rt_info, aimed ? aim.set_layout : VK_NULL_HANDLE, leaf.layout);
      if (leaf_layout != VK_NULL_HANDLE) {
        auto& leaf_pipeline = (aimed ? rt_leaf_aim_pipelines : rt_leaf_pipelines)[variant];
        auto& leaf_pipeline_layout = (aimed ? rt_leaf_aim_layouts : rt_leaf_layouts)[variant];
        if (leaf_pipeline == VK_NULL_HANDLE || leaf_pipeline_layout != leaf_layout) {
          leaf_pipeline = VK_NULL_HANDLE;  // an old one may be in flight: kept
          const bool made = aimed ? CreatePipeline(kRtReflectAimLeafSpirv, &leaf_pipeline, split, leaf_layout)
                                  : CreatePipeline(kRtReflectLeafSpirv, &leaf_pipeline, split, leaf_layout);
          if (made) {
            leaf_pipeline_layout = leaf_layout;
          } else {
            rt_leaf_failed = true;
            leaf_pipeline = VK_NULL_HANDLE;
            rt::LogText("leaves: the see-through leaves trace could not be created; the plain trace runs");
          }
        }
        if (leaf_pipeline != VK_NULL_HANDLE) {
          bound_pipeline = leaf_pipeline;
          bound_layout = leaf_layout;
          leaf_set = leaf.set;
          leaf_dynamic = leaf.dynamic_count;
        }
      }
    }

    // Denoiser state (ray traced everywhere only). The history must be the RT pass's own.
    bool denoise_active = false;
    bool denoise_history = false;
    if (full) {
      // A trace with the guide whose denoiser never ran leaves the history more than a frame old.
      if (denoise_pending.valid) denoise_history_valid = false;
      denoise_pending = {};
      const bool denoise_reset = sssr::g_denoise_reset_request.exchange(false, std::memory_order_acq_rel);
      denoise_active = info.denoise && denoise.extent.width == base.width && denoise.extent.height == base.height;
      denoise_history = denoise_active && denoise_history_valid && denoise_history_rt && denoise.initialized
                        && !denoise_reset && now_ms - denoise_last_ms <= sssr::GapLimitMs(kDenoiseMaxGapMs)
                        && denoise_history_cache_space == camera_valid;
    }

    // Parameters: the RT pass's own settings, in sssr::Constants' layout (fields the RT shader and
    // the denoiser read; the rest stay 0).
    sssr::Constants constants = {};
    constants.trace[2] = static_cast<float>(rt::ReflectionRays());
    constants.trace[3] = static_cast<float>(rt::ReflectionWhyOverlay());  // debug view, or the why map after a load
    constants.extra[1] = rt::ReflectionIntensity();
    constants.extra[3] = rt::ReflectionUnflagged() ? 1.f : 0.f;
    std::memcpy(constants.inv_view, camera.inv_view, sizeof(constants.inv_view));
    std::memcpy(constants.view, camera.view, sizeof(constants.view));
    constants.denoise[0] = denoise_active ? 1.f : 0.f;
    constants.denoise[1] = denoise_history ? 1.f : 0.f;
    constants.denoise[2] = rt::ReflectionDenoiseStability(kRtDenoiseStability);  // test file "stability=" (Dec 4 night)
    // Bits 4-5: the reprojection rule (detroit_sssr_denoise ReprojectionRule; 0 = AMD's); bits 0-3: no debug view.
    // Bits 7-12 / 13-18 (Dec 4 2026): rule 5's motion range in quarter pixels (detroit_sssr_denoise).
    const std::pair<float, float> motion_range = rt::ReflectionDenoiseMotionRange();
    constants.denoise[3] = static_cast<float>(16 * rt::ReflectionDenoiseRule()
                                              + 128 * std::clamp(static_cast<int>(std::lround(motion_range.first * 4.f)), 0, 63)
                                              + 8192 * std::clamp(static_cast<int>(std::lround(motion_range.second * 4.f)), 0, 63));
    constants.denoise2[0] = camera_valid ? 1.f : 0.f;
    constants.denoise2[1] = kDenoiseMaxSamples;
    constants.denoise2[2] = kDenoiseRoughnessLimit;
    constants.denoise2[3] = kRtDenoiseSharpness;
    // Colour memory (world space: needs this frame's camera). No fill while a debug view is shown or an
    // F7 comparison set runs (the screen holds debug colours or test variants then), nor from a frame
    // whose camera disagreed with the game's (Dec 1 test 6: its colours would land off by that much).
    const std::uint32_t memory_record = ++rt_memory_record;
    const bool memory_fill = memory_wanted && camera_valid && rt_memory_pipeline != VK_NULL_HANDLE
                             && rt::ReflectionDebugView() == 0 && rt::ReflectionMemoryFillLive()
                             && !rt::CameraUncertain();
    const std::uint32_t fill_pixel = kRtMemoryFillOrder[memory_record % 16u];
    // Look-ups (Dec 4 2026): bit 0 the reflection trace (its option and test switches), bit 1 RT GI (whenever it runs;
    // detroit_rt_common.glsli MemoryLookupsOn).
    constants.cache[0] = camera_valid ? static_cast<float>((rt::ReflectionMemoryLookups() && !support ? 1u : 0u)
                                                           | (rt::GiEnabled() ? 2u : 0u))
                                      : 0.f;
    constants.cache[1] = memory_fill ? 1.f : 0.f;
    constants.cache[2] = kRtMemoryMaxAge;
    constants.cache[3] = static_cast<float>(memory_record & 0xFFFFFFu);  // exact as a float
    constants.cache2[0] = static_cast<float>(fill_pixel % 4u);
    constants.cache2[1] = static_cast<float>(fill_pixel / 4u);
    constants.cache2[2] = kRtMemoryMovingMaxAge;
    // Bit 0 lookup jitter, bit 1 the mirror fix (Dec 5 2026, detroit_rt_common WithoutOurReflection).
    constants.cache2[3] = static_cast<float>((rt::ReflectionMemoryJitter() ? 1u : 0u)
                                             | (rt::ReflectionMirrorSubtract() ? 2u : 0u));
    // RT pass only (detroit_rt_common.glsli RtParams.prev_centre): sharp memory lookups, look past
    // characters the trace cannot colour.
    constants.prev_centre[0] = rt::ReflectionMemorySharp() ? 1.f : 0.f;
    constants.prev_centre[1] = rt::ReflectionSeeThrough() ? 1.f : 0.f;
    constants.prev_centre[2] = rt::ReflectionOldCells() ? 1.f : 0.f;
    constants.prev_centre[3] = rt::ReflectionObjectColours() ? 1.f : 0.f;
    // Source check (Dec 1), fields the RT shaders did not use before: trace.x see-through hops (URTI),
    // trace.y the time budget's range scale, extra.x the highlight cap (x the screen's average),
    // extra.z the colour memory's flags (1 averaging with the resolve pass, 2 two sides per cell).
    const bool memory_average = rt::ReflectionMemoryAverage() && rt_resolve_pipeline != VK_NULL_HANDLE;
    constants.trace[0] = static_cast<float>(rt::ReflectionHoleHops());
    constants.trace[1] = rt::ReflectionRangeScale();
    constants.extra[0] = rt::ReflectionHighlightCap();
    // extra.z bits 2-7: hits closer than this many cm to a ray's start are ignored (URTI v56).
    // Bit 8: surface colours (inject in the fill, look up in the trace; detroit_rt_common.glsli kSurfaceFlag).
    constants.extra[2] = static_cast<float>((memory_average ? 1u : 0u) | (rt::ReflectionMemorySides() ? 2u : 0u)
                                            | (static_cast<std::uint32_t>(rt::ReflectionNearIgnoreCm()) << 2u)
                                            | (rt::ReflectionSurfaceColours() ? 256u : 0u)
                                            | (rt::ReflectionDistanceMap() ? 512u : 0u)  // bit 9: the map
                                            // bit 10: on-screen hits keep their full weight up to the screen top
                                            | (rt::ReflectionScreenTopFade() ? 0u : 1024u)
                                            // bits 11-17: mostly-reflection pixels teach no colours (percent)
                                            | (static_cast<std::uint32_t>(std::clamp(rt::ReflectionShinySkip(), 0, 100))
                                               << 11u)
                                            // bit 18 (test builds): look-ups skip the memory cells
                                            | (rt::ReflectionMemoryCells() ? 0u : 262144u)
                                            // bit 19: object and surface colours average this frame's samples
                                            // (the resolve below runs; detroit_rt_common kColourAverageFlag)
                                            | (memory_fill && memory_average && rt::ReflectionColourAverage()
                                                   ? 524288u
                                                   : 0u)
                                            // bits 20-23: the mostly-reflection rule's roughness cut-off (x 0.05)
                                            | (static_cast<std::uint32_t>(std::clamp(rt::ReflectionShinyRough(), 0, 15))
                                               << 20u));
    std::memcpy(slot.params_mapped, &constants, sizeof(constants));
    WriteDenoiseViews(slot);
    ++rt_slot_counter;
    ++record_counter;

    if (timing) {
      proc.cmd_write_timestamp(command_buffer, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, slot.query_pool, 1u);
    }
    InitDenoiseLayouts(command_buffer);
    if (capture_normals) RecordNormalCapture(command_buffer, info.normal_width, info.normal_height);
    // The game's (or SSSR's) writes to the outputs and the normal capture -> the trace.
    const VkMemoryBarrier pass_barrier = {
        VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT,
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
    proc.cmd_pipeline_barrier(
        command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0u, 1u, &pass_barrier, 0u, nullptr, 0u, nullptr);
    if (timing) {
      proc.cmd_write_timestamp(command_buffer, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, slot.query_pool, 2u);
    }
    if (!support) {  // the reflection trace (the support pass has none)
      proc.cmd_bind_pipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, bound_pipeline);
      proc.cmd_bind_descriptor_sets(
          command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, bound_layout, 1u, 1u, &slot.trace_set, 0u, nullptr);
      proc.cmd_bind_descriptor_sets(
          command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, bound_layout, 2u, 1u, &scene_set, 0u, nullptr);
      if (aim_set != VK_NULL_HANDLE) {
        proc.cmd_bind_descriptor_sets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, bound_layout, 3u, 1u,
                                      &aim_set, 3u, aim_dynamic.data());
      }
      if (leaf_set != VK_NULL_HANDLE) {  // see-through leaves: the game's bindless set (dynamic offsets 0)
        const std::vector<std::uint32_t> zeros(leaf_dynamic, 0u);
        proc.cmd_bind_descriptor_sets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, bound_layout, 4u, 1u, &leaf_set,
                                      leaf_dynamic, zeros.empty() ? nullptr : zeros.data());
      }
      proc.cmd_dispatch(command_buffer, info.groups_x, info.groups_y, 1u);
    }
    // RT GI (Dec 2): its own rays into the slot's GI image, before the memory fill (it reads the colour memory
    // as the reflection trace did; the fill's barrier below orders the two). Sets 1-2 bound again with the plain
    // layout (the aim variant's has a set 3). Published for the SSGI chain later in the frame (adapter_runtime).
    if (rt::GiEnabled() && rt_gi_pipeline != VK_NULL_HANDLE && slot.gi_view != VK_NULL_HANDLE) {
      if (timing) {
        proc.cmd_write_timestamp(command_buffer, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, slot.query_pool, 6u);
      }
      const VkImageMemoryBarrier gi_begin = {
          VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0u, VK_ACCESS_SHADER_WRITE_BIT,
          VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
          slot.gi_image, {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u}};
      proc.cmd_pipeline_barrier(
          command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
          0u, 0u, nullptr, 0u, nullptr, 1u, &gi_begin);
      proc.cmd_bind_pipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, rt_gi_pipeline);
      proc.cmd_bind_descriptor_sets(
          command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, rt_layout, 1u, 1u, &slot.trace_set, 0u, nullptr);
      proc.cmd_bind_descriptor_sets(
          command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, rt_layout, 2u, 1u, &scene_set, 0u, nullptr);
      // 8 x 8 groups (detroit_rt_gi). The Dec 5 tile ray sharing (16 x 16 groups, one more per axis) was removed the same
      // day: the author saw its tile edges, and its shared memory slowed the trace even with sharing off.
      proc.cmd_dispatch(command_buffer, (slot.gi_extent.width + 7u) / 8u, (slot.gi_extent.height + 7u) / 8u, 1u);
      if (timing) {
        proc.cmd_write_timestamp(command_buffer, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, slot.query_pool, 7u);
        slot.gi_timed = true;
      }
      sssr::g_rt_gi_view.store(reinterpret_cast<std::uint64_t>(slot.gi_view), std::memory_order_relaxed);
      sssr::g_rt_gi_tick_ms.store(now_ms, std::memory_order_release);
    }
    if (memory_fill) {
      // After the trace read the memory: this frame's screen goes in (one pixel per 4x4 block). The
      // sets bound above stay valid (the fill's layout is the plain trace's: sets 0-2 the same).
      proc.cmd_pipeline_barrier(
          command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
          0u, 1u, &pass_barrier, 0u, nullptr, 0u, nullptr);
      proc.cmd_bind_pipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, rt_memory_pipeline);
      const std::uint32_t fill_x = (info.width + 3u) / 4u;
      const std::uint32_t fill_y = (info.height + 3u) / 4u;
      proc.cmd_dispatch(command_buffer, (fill_x + kGroupSize - 1u) / kGroupSize, (fill_y + kGroupSize - 1u) / kGroupSize,
                        1u);
      if (memory_average) {
        // This frame's sums into the cells (every cell; those without samples return at once).
        proc.cmd_pipeline_barrier(
            command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0u, 1u, &pass_barrier, 0u, nullptr, 0u, nullptr);
        proc.cmd_bind_pipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, rt_resolve_pipeline);
        constexpr std::uint32_t kMemoryCellCount = 1u << 22u;  // detroit_rt_common.glsli kMemoryCells
        proc.cmd_dispatch(command_buffer, kMemoryCellCount / 256u, 1u, 1u);
      }
    }
    if (timing) {
      proc.cmd_write_timestamp(command_buffer, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, slot.query_pool, 3u);
      slot.timing_pending = true;
    }
    // The denoiser runs later in this command buffer, at the game's temporal pass.
    if (full) {
      if (denoise_active) {
        denoise_pending = {command_buffer, slot_index, base, camera_valid, true, true};
      } else {
        denoise_history_valid = false;
      }
    }
    if (rt::SwitchReportOpen()) {  // test builds: the camera switch report
      rt::NoteSwitchEvent(std::format(
          "RT pass {} (reflection rays {}, RT GI {}, colour memory fill {}, camera {}, denoiser {})",
          support ? "support" : (full ? "everywhere" : "split"), support ? "no" : "yes",
          rt::GiEnabled() && rt_gi_pipeline != VK_NULL_HANDLE && slot.gi_view != VK_NULL_HANDLE ? "traced" : "no",
          memory_fill ? "yes" : "no (camera uncertain, debug view or off)", camera_valid ? "known" : "UNKNOWN",
          !full ? "n/a" : (denoise_active ? (denoise_history ? "history kept" : "history RESTARTED") : "off")));
    }
    return true;
  }
#endif  // DETROIT_RT_POC

  bool SupportsPyramidFormat() const {
    VkFormatProperties properties = {};
    procedures.get_physical_device_format_properties(physical_device, kPyramidFormat, &properties);
    constexpr VkFormatFeatureFlags kRequired =
        VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT;
    return (properties.optimalTilingFeatures & kRequired) == kRequired;
  }

  void DestroyAll() {
    UnpublishNormals();
    if (normal_capture.valid || normal_capture.image != VK_NULL_HANDLE) {
      DestroyNormalCapture(&normal_capture);
    }
    if (cache.valid || cache.key.image != VK_NULL_HANDLE) DestroyCache(&cache);
    if (denoise.valid || denoise.average.image != VK_NULL_HANDLE) DestroyDenoise(&denoise);
    denoise_pending = {};
    denoise_history_valid = false;
    for (auto& slot : slots) {
      if (slot.valid || slot.image != VK_NULL_HANDLE) DestroySlot(&slot);
    }
#ifdef DETROIT_RT_POC
    for (auto& slot : rt_slots) {
      if (slot.valid || slot.params != VK_NULL_HANDLE) DestroySlot(&slot);
    }
#endif
    ReleaseRetired(true);
    DestroyPipelineObjects();
    if (sampler != VK_NULL_HANDLE) {
      procedures.destroy_sampler(device, sampler, nullptr);
      sampler = VK_NULL_HANDLE;
    }
    if (linear_sampler != VK_NULL_HANDLE) {
      procedures.destroy_sampler(device, linear_sampler, nullptr);
      linear_sampler = VK_NULL_HANDLE;
    }
  }
};

SssrRuntime::SssrRuntime() : impl_(std::make_unique<Impl>()) {}
SssrRuntime::~SssrRuntime() { Shutdown(); }

bool SssrRuntime::Initialize(const SssrRuntimeCreateInfo& create_info) {
  auto& impl = *impl_;
  if (create_info.device == VK_NULL_HANDLE || create_info.get_instance_proc_addr == nullptr
      || create_info.get_device_proc_addr == nullptr) {
    impl.last_error = "invalid SSSR runtime create info";
    return false;
  }
  impl.instance = create_info.instance;
  impl.physical_device = create_info.physical_device;
  impl.device = create_info.device;
  impl.get_instance_proc_addr = create_info.get_instance_proc_addr;
  impl.get_device_proc_addr = create_info.get_device_proc_addr;
  impl.memory_properties = create_info.memory_properties;
  if (!impl.LoadProcedures()) {
    impl.last_error = "a required Vulkan procedure is missing";
    return false;
  }
  if (!impl.SupportsPyramidFormat()) {
    impl.last_error = "R32_SFLOAT sampled+storage images are not supported";
    return false;
  }
  impl.LoadTimingProcedures();
  impl.available = true;
  return true;
}

bool SssrRuntime::Record(
    VkCommandBuffer command_buffer,
    const SssrGameLayout& game_layout,
    const SssrRecordInfo& info) {
  auto& impl = *impl_;
  const std::lock_guard lock(impl.mutex);
  const auto& proc = impl.procedures;
  if (!impl.available || command_buffer == VK_NULL_HANDLE) {
    return impl.Fail("SSSR runtime unavailable");
  }
  if (info.width == 0u || info.height == 0u || info.groups_x == 0u || info.groups_y == 0u) {
    return impl.Fail("empty SSR dispatch");
  }
#ifdef DETROIT_RT_POC
  // The RT reflection pass: its own path (none of the SSSR passes below).
  if (info.rt_mode != 0u) return impl.RecordRt(command_buffer, game_layout, info);
#endif
  // A trace with the guide whose denoiser never ran (the game's filter ran instead)
  // leaves the denoiser history more than one frame old.
  if (impl.denoise_pending.valid) impl.denoise_history_valid = false;
  impl.denoise_pending = {};
  if (!impl.EnsurePipelines(game_layout)) return false;

  impl.ReleaseRetired(false);
  const std::size_t slot_index = static_cast<std::size_t>(impl.slot_counter % kRingSize);
  auto& slot = impl.slots[slot_index];
  const VkExtent2D base = {info.width, info.height};
  if (!slot.valid || slot.base_extent.width != base.width || slot.base_extent.height != base.height) {
    if (slot.valid) {
      // The old slot may still be read by frames in flight: retire, don't destroy.
      impl.retired.push_back({slot, impl.record_counter});
      slot = {};
    }
    if (!impl.CreateSlot(base, &slot)) return false;
  }

  // Normal capture target. Failure here only skips the capture (SSGI then
  // keeps its depth-rebuilt normals); it never stops the SSSR passes.
  const bool capture_normals = impl.PrepareNormalCapture(info.normal_width, info.normal_height);
#ifdef DETROIT_RT_POC
  impl.sssr_captured_normals = capture_normals;
#endif

  // Reflection cache. The trace shader always references the cache bindings, so a 1x1 cache
  // stands in while the cache is off, the camera is unknown, or creating the
  // full-size one failed.
  sssr::CameraMatrices camera = {};
  const std::uint64_t now_ms = sssr::SteadyNowMs();
  const bool camera_valid = sssr::CopyCamera(&camera, now_ms);
  const bool cache_wanted = sssr::g_cache_enabled.load(std::memory_order_relaxed) && camera_valid;
  const std::uint32_t requested_resolution =
      sssr::CacheResolution(sssr::g_cache_quality.load(std::memory_order_relaxed));
  // Second cache layer is tabled: with 2 layers the main menu goes white (needs both a
  // populated layer 1 and the fill pass; cause not found). Always run with 1 layer.
  const std::uint32_t requested_layers = 1u;
  const std::uint32_t request_key = (requested_resolution << 2u) | requested_layers;
  if (request_key != impl.cache_request_key) {
    // New settings: try the full requested size again.
    impl.cache_request_key = request_key;
    impl.cache_choice_resolution = requested_resolution;
    impl.cache_choice_layers = requested_layers;
    sssr::g_cache_error.store(nullptr, std::memory_order_relaxed);
  }
  std::uint32_t cache_resolution = cache_wanted ? impl.cache_choice_resolution : 1u;
  std::uint32_t cache_layers = cache_wanted ? impl.cache_choice_layers : 1u;
  if (!impl.cache.valid || impl.cache.resolution != cache_resolution
      || impl.cache.layers != cache_layers) {
    if (impl.cache.valid) {
      impl.retired_caches.push_back({impl.cache, impl.record_counter});
      impl.cache = {};
    }
    // Step down until something fits: first one layer, then half the
    // resolution (not below 512). 1x1 is the "cache off" stand-in.
    while (!impl.CreateCache(cache_resolution, cache_layers, &impl.cache)) {
      if (cache_resolution == 1u) return false;  // last_error keeps the reason
      sssr::g_cache_error.store(impl.last_error, std::memory_order_relaxed);
      if (cache_layers > 1u) {
        cache_layers = 1u;
      } else if (cache_resolution > 512u) {
        cache_resolution /= 2u;
      } else {
        cache_resolution = 1u;
      }
    }
    if (cache_wanted) {
      impl.cache_choice_resolution = cache_resolution;
      impl.cache_choice_layers = cache_layers;
    }
  }
  const bool run_cache = impl.cache.resolution > 1u;
  // A cache-space restart (cut in chain space, gap, teleport, anchoring change): old texels are
  // meaningless. The denoiser's history restarts at every camera cut too (screen-space history),
  // also while the world-space cache carries on (ssr_capture.hpp, WorldAnchor).
  const bool chain_reset = sssr::g_cache_reset_request.exchange(false, std::memory_order_acq_rel);
  const bool denoise_reset =
      sssr::g_denoise_reset_request.exchange(false, std::memory_order_acq_rel) || chain_reset;
  const bool cache_reset = !impl.cache.initialized || !impl.cache_had_data || chain_reset
                           || now_ms - impl.cache_last_record_ms > kCacheMaxGapMs;

  // Reflection denoiser images: full size while the denoiser runs, else the 1x1
  // stand-in (also after a failed creation at this size, until the size changes).
  if (!impl.PrepareDenoise(base, info.denoise)) return false;  // last_error keeps the reason
  const bool denoise_active = info.denoise && impl.denoise.extent.width == base.width
                              && impl.denoise.extent.height == base.height;
  const bool denoise_cache_space = camera_valid;
  // (denoise_history_rt: research builds; a history the RT reflection pass left is dropped.)
  const bool denoise_history = denoise_active && impl.denoise_history_valid && !impl.denoise_history_rt
                               && impl.denoise.initialized && !denoise_reset
                               && now_ms - impl.denoise_last_ms <= sssr::GapLimitMs(kDenoiseMaxGapMs)
                               && impl.denoise_history_cache_space == denoise_cache_space;

  // ---- Everything fallible is done; from here on only commands are recorded. ----
  // GPU time of this slot's previous recording (read without waiting).
  const bool timing = slot.query_pool != VK_NULL_HANDLE;
  if (timing && slot.timing_pending) {
    // Timestamps: 0 start, 1 after the cache update, 2 after the depth pyramid, 3 end of the
    // trace; 4-5 the denoiser (recorded later, at the game's temporal pass), if it ran.
    std::array<std::uint64_t, 4u> timestamps = {};
    if (proc.get_query_pool_results(
            impl.device, slot.query_pool, 0u, 4u, sizeof(timestamps), timestamps.data(),
            sizeof(std::uint64_t), VK_QUERY_RESULT_64_BIT)
            == VK_SUCCESS
        && timestamps[3u] > timestamps[0u] && timestamps[1u] >= timestamps[0u]
        && timestamps[2u] >= timestamps[1u] && timestamps[3u] >= timestamps[2u]) {
      const auto to_ms = [&](std::uint64_t from, std::uint64_t to) {
        return static_cast<double>(to - from) * impl.timestamp_period_ns * 1e-6;
      };
      const auto smooth = [](std::atomic<float>& target, double ms) {
        const float previous = target.load(std::memory_order_relaxed);
        target.store(
            previous > 0.f ? previous * 0.9f + static_cast<float>(ms) * 0.1f
                           : static_cast<float>(ms),
            std::memory_order_relaxed);
      };
      double denoise_ms = 0.0;
      std::array<std::uint64_t, 2u> denoise_stamps = {};
      if (slot.denoise_timed
          && proc.get_query_pool_results(
                 impl.device, slot.query_pool, 4u, 2u, sizeof(denoise_stamps),
                 denoise_stamps.data(), sizeof(std::uint64_t), VK_QUERY_RESULT_64_BIT)
                 == VK_SUCCESS
          && denoise_stamps[1u] >= denoise_stamps[0u]) {
        denoise_ms = to_ms(denoise_stamps[0u], denoise_stamps[1u]);
      }
      const double ms = to_ms(timestamps[0u], timestamps[3u]);
#ifdef DETROIT_RT_POC
      // The RT test label's trace time, for comparison in the screen-space view (the RT pass reports
      // its own otherwise). Every frame, slow ones included (the smoothed timers below skip frames of
      // 100 ms or more). Not while the RT pass runs as the support pass: it reports its own time then.
      if (renodx::games::detroitbecomehuman::dlss::rt_poc::ReflectionPassView() == 0
          && !renodx::games::detroitbecomehuman::dlss::rt_poc::RtSupportPassWanted()) {
        renodx::games::detroitbecomehuman::dlss::rt_poc::NoteTraceTime(to_ms(timestamps[2u], timestamps[3u]));
      }
#endif
      if (ms < 100.0 && denoise_ms < 100.0) {
#ifdef DETROIT_RT_POC
        // Per-pass times (Dec 5 2026, optimisation work): averaged and logged every 10 s, test build only.
        if constexpr (renodx::games::detroitbecomehuman::kTestLogs) {
          static std::array<double, 5u> pass_ms = {};
          static std::uint32_t pass_frames = 0u;
          static std::uint32_t denoised_frames = 0u;
          static std::uint64_t pass_log_ms = 0u;
          pass_ms[0u] += ms + denoise_ms;
          pass_ms[1u] += to_ms(timestamps[0u], timestamps[1u]);
          pass_ms[2u] += to_ms(timestamps[1u], timestamps[2u]);
          pass_ms[3u] += to_ms(timestamps[2u], timestamps[3u]);
          pass_ms[4u] += denoise_ms;
          ++pass_frames;
          if (slot.denoise_timed) ++denoised_frames;
          if (pass_log_ms == 0u) pass_log_ms = now_ms;
          if (now_ms >= pass_log_ms + 10000u && pass_frames != 0u) {
            const double n = static_cast<double>(pass_frames);
            renodx::games::detroitbecomehuman::dlss::rt_poc::LogText(std::format(
                "SSSR pass times ({} frames, trace {}x{}, cache {} at {}, denoiser on {} frames): all {:.2f} ms = "
                "normal copy and cache {:.2f}, depth pyramid {:.2f}, trace {:.2f}, denoiser {:.2f}",
                pass_frames, info.width, info.height, run_cache ? "on" : "off", impl.cache.resolution,
                denoised_frames, pass_ms[0u] / n, pass_ms[1u] / n, pass_ms[2u] / n, pass_ms[3u] / n,
                pass_ms[4u] / n));
            pass_ms = {};
            pass_frames = 0u;
            denoised_frames = 0u;
            pass_log_ms = now_ms;
          }
        }
#endif
        smooth(sssr::g_gpu_time_ms, ms + denoise_ms);
        smooth(sssr::g_gpu_cache_ms, to_ms(timestamps[0u], timestamps[1u]));
        smooth(sssr::g_gpu_pyramid_ms, to_ms(timestamps[1u], timestamps[2u]));
        smooth(sssr::g_gpu_trace_ms, to_ms(timestamps[2u], timestamps[3u]));
        if (slot.denoise_timed) {
          smooth(sssr::g_gpu_denoise_ms, denoise_ms);
        } else {
          sssr::g_gpu_denoise_ms.store(0.f, std::memory_order_relaxed);
        }
      }
    }
    slot.timing_pending = false;
    slot.denoise_timed = false;
  }
  if (timing) {
    proc.cmd_reset_query_pool(command_buffer, slot.query_pool, 0u, kTimestampCount);
    proc.cmd_write_timestamp(
        command_buffer, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, slot.query_pool, 0u);
  }
  if (capture_normals) impl.RecordNormalCapture(command_buffer, info.normal_width, info.normal_height);
  sssr::Constants constants = info.constants;
  constants.extra[0] = static_cast<float>(slot.level_count);  // coarsest level index
  constants.extra[3] = !sssr::g_reflect_unflagged.load(std::memory_order_relaxed)
                           ? 0.f
                           : (sssr::g_cache_on_unflagged.load(std::memory_order_relaxed) ? 2.f : 1.f);
  std::memcpy(constants.inv_view, camera.inv_view, sizeof(constants.inv_view));
  std::memcpy(constants.view, camera.view, sizeof(constants.view));
  constants.cache[0] = run_cache ? 1.f : 0.f;
  constants.cache[1] = std::max(sssr::g_cache_intensity.load(std::memory_order_relaxed), 0.f);
  constants.cache[2] = sssr::g_cache_unlimited.load(std::memory_order_relaxed)
                           ? 1.0e30f  // never expires (and never fades)
                           : static_cast<float>(std::clamp(
                                 sssr::g_cache_max_age.load(std::memory_order_relaxed), 1, 1800));
  constants.cache[3] = cache_reset ? 1.f : 0.f;
  constants.cache2[0] = static_cast<float>(impl.cache.resolution);
  constants.cache2[1] = static_cast<float>(impl.cache.layers);
  constants.cache2[2] = sssr::g_cache_sharp.load(std::memory_order_relaxed) ? 1.f : 0.f;
  constants.cache2[3] =
      (sssr::g_roughness_shortcuts.load(std::memory_order_relaxed) ? 1.f : 0.f)
      + (sssr::g_cache_once_per_pixel.load(std::memory_order_relaxed) ? 2.f : 0.f);
  constants.prev_centre[0] = impl.cache_prev_centre[0];
  constants.prev_centre[1] = impl.cache_prev_centre[1];
  constants.prev_centre[2] = impl.cache_prev_centre[2];
  constants.prev_centre[3] = sssr::g_unflagged_full_rays.load(std::memory_order_relaxed) ? 0.f : 1.f;
  constants.denoise[0] = denoise_active ? 1.f : 0.f;
  constants.denoise[1] = denoise_history ? 1.f : 0.f;
  constants.denoise[2] =
      std::clamp(sssr::g_denoise_stability.load(std::memory_order_relaxed), 0.f, 1.f);
  constants.denoise[3] = static_cast<float>(
      std::clamp(sssr::g_denoise_debug.load(std::memory_order_relaxed), 0, 2));
  constants.denoise2[0] = denoise_cache_space ? 1.f : 0.f;
  constants.denoise2[1] = kDenoiseMaxSamples;
  constants.denoise2[2] = kDenoiseRoughnessLimit;
  constants.denoise2[3] =
      std::clamp(sssr::g_denoise_sharpness.load(std::memory_order_relaxed), 0.f, 1.f);
  std::memcpy(slot.params_mapped, &constants, sizeof(constants));
  // This frame's cache images go into the slot's trace set (set 1, bindings 4-8).
  // Like the parameters above, the slot is not in flight any more (ring of
  // kRingSize records), and the set is not bound yet in this command buffer.
  {
    const std::uint32_t parity = impl.cache.parity;
    const std::array<VkImageView, 5u> views = {
        impl.cache.color[parity].view, impl.cache.position[parity].view,
        impl.cache.color[1u - parity].view, impl.cache.position[1u - parity].view,
        impl.cache.key.view};
    if (views != slot.cache_views) {
      std::array<VkDescriptorImageInfo, 5u> images = {};
      std::array<VkWriteDescriptorSet, 5u> writes = {};
      for (std::uint32_t index = 0u; index < 5u; ++index) {
        images[index] = {VK_NULL_HANDLE, views[index], VK_IMAGE_LAYOUT_GENERAL};
        writes[index] = {
            VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, slot.trace_set, 4u + index, 0u, 1u,
            VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &images[index], nullptr, nullptr};
      }
      proc.update_descriptor_sets(impl.device, 5u, writes.data(), 0u, nullptr);
      slot.cache_views = views;
    }
  }
  // This frame's denoiser images go into bindings 9-21 the same way.
  impl.WriteDenoiseViews(slot);
  ++impl.record_counter;
  ++impl.slot_counter;

  // The pyramid is rewritten in full every record: discard its old contents.
  const VkImageMemoryBarrier acquire = {
      VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
      VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
      VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
      VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
      VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, slot.image,
      {VK_IMAGE_ASPECT_COLOR_BIT, 0u, slot.level_count, 0u, 1u}};
  const VkMemoryBarrier pass_barrier = {
      VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT,
      VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
  // The memory barrier orders this record after the game's own dispatch (compare mode
  // runs after it and writes the same output images).
  proc.cmd_pipeline_barrier(
      command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
      0u, 1u, &pass_barrier, 0u, nullptr, 1u, &acquire);
  const auto barrier = [&]() {
    proc.cmd_pipeline_barrier(
        command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0u, 1u, &pass_barrier, 0u, nullptr, 0u, nullptr);
  };
  const auto groups = [](std::uint32_t size) { return (size + kGroupSize - 1u) / kGroupSize; };

  // ---- Reflection cache: clear, carry off-screen texels over, splat this frame ----
  if (!impl.cache.initialized) {
    std::array<VkImageMemoryBarrier, 5u> init = {};
    const std::array<VkImage, 5u> cache_images = {
        impl.cache.color[0].image, impl.cache.color[1].image, impl.cache.position[0].image,
        impl.cache.position[1].image, impl.cache.key.image};
    for (std::size_t index = 0u; index < init.size(); ++index) {
      init[index] = {
          VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0u,
          VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
          VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
          VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, cache_images[index],
          {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, VK_REMAINING_ARRAY_LAYERS}};
    }
    proc.cmd_pipeline_barrier(
        command_buffer, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0u, 0u, nullptr, 0u, nullptr, static_cast<std::uint32_t>(init.size()), init.data());
    impl.cache.initialized = true;
  }
  impl.InitDenoiseLayouts(command_buffer);
  if (run_cache) {
    const std::uint32_t cache_groups = groups(impl.cache.resolution);
    // The cache passes read the parameters (set 1 binding 3) from the trace set.
    proc.cmd_bind_descriptor_sets(
        command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, impl.pipeline_layout, 1u, 1u,
        &slot.trace_set, 0u, nullptr);
    // One layer (always, see the layer choice above): a single gather pass carries last
    // frame's cache over and writes every texel (its key, colour and position, or empty),
    // in place of the clear and the gather's two key / resolve passes. Same result, about
    // a third less work at 2048x2048. After a reset there is nothing to carry: clear.
    const bool carry = !cache_reset && impl.cache.layers == 1u;
    if (carry) {
      proc.cmd_bind_pipeline(
          command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, impl.cache_reproject_pipelines[3]);
    } else {
      proc.cmd_bind_pipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, impl.cache_clear_pipeline);
    }
    proc.cmd_dispatch(command_buffer, cache_groups, cache_groups, 1u);
    // Mode 0: layer-1 keys, 1: layer-2 keys (needs the final layer-1 keys),
    // 2: resolve. Sources: last frame's cache (both layers) and this frame's screen.
    for (std::uint32_t mode = 0u; mode < 3u; ++mode) {
      if (mode == 1u && impl.cache.layers < 2u) continue;
      barrier();
      if (!cache_reset && !carry) {
        proc.cmd_bind_pipeline(
            command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, impl.cache_reproject_pipelines[mode]);
        proc.cmd_dispatch(command_buffer, cache_groups, cache_groups, 1u);
      }
      proc.cmd_bind_pipeline(
          command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, impl.cache_splat_pipelines[mode]);
      proc.cmd_dispatch(command_buffer, groups(info.width), groups(info.height), 1u);
    }
    // Close the holes the carry-over leaves (see detroit_sssr_cache_fill).
    barrier();
    proc.cmd_bind_pipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, impl.cache_fill_pipeline);
    proc.cmd_dispatch(command_buffer, cache_groups, cache_groups, 1u);
    // The trace's barrier below makes these writes visible to it.
  }
  if (timing) {
    proc.cmd_write_timestamp(
        command_buffer, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, slot.query_pool, 1u);
  }

  // Level 1 <- the game's depth (read through the game's still-bound set 0).
  proc.cmd_bind_pipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, impl.first_pipeline);
  proc.cmd_bind_descriptor_sets(
      command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, impl.pipeline_layout, 1u, 1u,
      &slot.reduce_sets[0], 0u, nullptr);
  proc.cmd_dispatch(
      command_buffer, groups(slot.level_extents[0].width), groups(slot.level_extents[0].height), 1u);

  // Levels 2..N <- the previous level.
  if (slot.level_count > 1u) {
    proc.cmd_bind_pipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, impl.reduce_pipeline);
    for (std::uint32_t level = 1u; level < slot.level_count; ++level) {
      barrier();
      proc.cmd_bind_descriptor_sets(
          command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, impl.pipeline_layout, 1u, 1u,
          &slot.reduce_sets[level], 0u, nullptr);
      proc.cmd_dispatch(
          command_buffer, groups(slot.level_extents[level].width),
          groups(slot.level_extents[level].height), 1u);
    }
  }

  barrier();
  if (timing) {
    proc.cmd_write_timestamp(
        command_buffer, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, slot.query_pool, 2u);
  }
  proc.cmd_bind_pipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, impl.trace_pipeline);
  proc.cmd_bind_descriptor_sets(
      command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, impl.pipeline_layout, 1u, 1u,
      &slot.trace_set, 0u, nullptr);
  proc.cmd_dispatch(command_buffer, info.groups_x, info.groups_y, 1u);
  if (timing) {
    proc.cmd_write_timestamp(
        command_buffer, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, slot.query_pool, 3u);
    slot.timing_pending = true;
  }

  if (run_cache) impl.cache.parity ^= 1u;  // next frame reads what this one wrote
  sssr::g_cache_active_resolution.store(run_cache ? impl.cache.resolution : 0u, std::memory_order_relaxed);
  sssr::g_cache_active_layers.store(run_cache ? impl.cache.layers : 0u, std::memory_order_relaxed);
  impl.cache_had_data = run_cache;
  impl.cache_prev_centre = {camera.inv_view[12], camera.inv_view[13], camera.inv_view[14]};
  impl.cache_last_record_ms = now_ms;
  // The denoiser runs later in this command buffer, at the game's temporal pass.
  if (denoise_active) {
    impl.denoise_pending = {command_buffer, slot_index, base, denoise_cache_space, true};
  } else {
    impl.denoise_history_valid = false;
  }
  return true;
}

bool SssrRuntime::RecordDenoise(
    VkCommandBuffer command_buffer,
    const SssrGameLayout& game_layout,
    const SssrDenoiseRecordInfo& info) {
  auto& impl = *impl_;
  const std::lock_guard lock(impl.mutex);
  const auto& proc = impl.procedures;
  if (!impl.available || command_buffer == VK_NULL_HANDLE) {
    return impl.Fail("SSSR runtime unavailable");
  }
  const auto pending = impl.denoise_pending;
  if (!pending.valid || pending.command_buffer != command_buffer) {
    return impl.Fail(impl.denoise_failed
                         ? "the reflection denoiser images could not be created at this size"
                         : "no SSSR trace with the denoiser guide was recorded in this command buffer");
  }
  if (pending.extent.width != info.width || pending.extent.height != info.height) {
    return impl.Fail("the game's SSR temporal output size differs from the traced size");
  }
#ifdef DETROIT_RT_POC
  // The RT reflection pass's guide lives in its own ring.
  auto& slot = pending.rt ? impl.rt_slots[pending.slot_index] : impl.slots[pending.slot_index];
#else
  auto& slot = impl.slots[pending.slot_index];
#endif
  if (!slot.valid || slot.base_extent.width != pending.extent.width
      || slot.base_extent.height != pending.extent.height) {
    return impl.Fail("the SSSR slot was replaced before its denoise");
  }
  if (!impl.denoise.valid || impl.denoise.extent.width != pending.extent.width
      || impl.denoise.extent.height != pending.extent.height) {
    return impl.Fail("the reflection denoiser images changed before the denoise");
  }
  if (!impl.EnsureDenoisePipelines(game_layout)) return false;

  // ---- Everything fallible is done; from here on only commands are recorded. ----
  impl.denoise_pending = {};
  // The game dropped its own reflection history this frame (a camera cut; ssr_capture.hpp):
  // drop ours too. The "history" flag (denoise[1]) is read only by the denoise passes recorded
  // below, from this slot's host-coherent parameter buffer, which the GPU reads after submit.
  // The reflection cache restarts on the next frame (its passes are already recorded), unless
  // it lives in world space, where a camera cut doesn't invalidate it (WorldAnchor).
  if (sssr::g_game_reflection_reset_pending.exchange(false, std::memory_order_acq_rel)) {
    const float no_history = 0.f;
    std::memcpy(static_cast<std::uint8_t*>(slot.params_mapped) + offsetof(sssr::Constants, denoise)
                    + sizeof(float),
                &no_history, sizeof(no_history));
    if (!sssr::g_cache_world_anchored.load(std::memory_order_acquire)) {
      sssr::g_cache_reset_request.store(true, std::memory_order_release);
    }
    sssr::g_game_reflection_resets.fetch_add(1u, std::memory_order_relaxed);
  }
  const bool timing = slot.query_pool != VK_NULL_HANDLE && slot.timing_pending;
  if (timing) {
    proc.cmd_write_timestamp(
        command_buffer, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, slot.query_pool, 4u);
  }
  // The trace's guide and the game's work since -> the denoiser; each pass -> the next;
  // the last pass -> the game's passes after its (replaced) temporal filter.
  const VkMemoryBarrier pass_barrier = {
      VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT,
      VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
  const auto barrier = [&]() {
    proc.cmd_pipeline_barrier(
        command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0u, 1u, &pass_barrier, 0u, nullptr, 0u, nullptr);
  };
  barrier();
  // Set 1 = this frame's trace set (parameters + denoiser images); the game's set 0
  // (this frame's trace result, the filtered output and the tile flags) stays bound.
  proc.cmd_bind_descriptor_sets(
      command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, impl.denoise_layout, 1u, 1u,
      &slot.trace_set, 0u, nullptr);
  const std::uint32_t groups_x = (info.width + kGroupSize - 1u) / kGroupSize;
  const std::uint32_t groups_y = (info.height + kGroupSize - 1u) / kGroupSize;
  for (const VkPipeline pipeline : impl.denoise_pipelines) {
    proc.cmd_bind_pipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    proc.cmd_dispatch(command_buffer, groups_x, groups_y, 1u);
    barrier();
  }
  if (timing) {
    proc.cmd_write_timestamp(
        command_buffer, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, slot.query_pool, 5u);
    slot.denoise_timed = true;
  }
  impl.denoise.parity ^= 1u;  // next frame reads what this one wrote
  impl.denoise_history_valid = true;
  impl.denoise_history_cache_space = pending.cache_space;
  impl.denoise_history_rt = pending.rt;
  impl.denoise_last_ms = sssr::SteadyNowMs();
  return true;
}

const char* SssrRuntime::LastError() const noexcept { return impl_->last_error; }

void SssrRuntime::Shutdown() noexcept {
  auto& impl = *impl_;
  if (!impl.available) return;
  impl.available = false;
  impl.DestroyAll();
}

}  // namespace renodx::games::detroitbecomehuman::dlss
