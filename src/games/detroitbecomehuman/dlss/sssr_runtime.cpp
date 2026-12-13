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
#include <map>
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
#include "embed/detroit_rt_glass.h"  // RT glass (Dec 8 2026)
#include "gpu_crash.hpp"  // RT glass pass marks (Dec 9 2026)
#include "embed/detroit_rt_glass_fog.h"  // RT glass with the game's fog (Dec 8 2026, second pass)
#include "embed/detroit_rt_dfg_copy.h"  // RT glass: DGI's copy of the game's DFG LUT (Dec 9 2026)
#include "embed/detroit_rt_glass_temporal.h"  // RT glass history (Dec 9 2026 evening)
#include "embed/detroit_rt_memory_fill.h"
#include "embed/detroit_rt_memory_resolve.h"
#include "embed/detroit_rt_reflect.h"
#include "embed/detroit_rt_reflect_aim.h"
#include "embed/detroit_rt_reflect_aim_leaf.h"
#include "embed/detroit_rt_reflect_leaf.h"
#include "embed/detroit_rt_reflect_aim_leaf_nogi.h"  // Dec 10 2026: set 4 without the game's GI bindings
#include "embed/detroit_rt_reflect_leaf_nogi.h"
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
// RT glass (Dec 8 2026, RtPocGlass): the glass pass, recorded right after the trace with the aimed leaf layout.
alignas(std::uint32_t) constexpr auto kRtGlassSpirv = ToSpirvWords(__detroit_rt_glass_base);
static_assert(kRtGlassSpirv.front() == UINT32_C(0x07230203));
// ... with the game's fog (Dec 8 2026, second pass): reads the game's fog volume (set 4 = its bindless set, b18), for
// layouts where b18 got the compute stage (rt::LeafBinding::fog).
alignas(std::uint32_t) constexpr auto kRtGlassFogSpirv = ToSpirvWords(__detroit_rt_glass_fog_base);
// ... DGI's copy of the game's DFG LUT (Dec 9 2026).
alignas(std::uint32_t) constexpr auto kRtDfgCopySpirv = ToSpirvWords(__detroit_rt_dfg_copy_base);
static_assert(kRtDfgCopySpirv.front() == UINT32_C(0x07230203));
// ... the glass history (Dec 9 2026 evening): this frame's glass change blended with last frame's.
alignas(std::uint32_t) constexpr auto kRtGlassTemporalSpirv = ToSpirvWords(__detroit_rt_glass_temporal_base);
static_assert(kRtGlassTemporalSpirv.front() == UINT32_C(0x07230203));
static_assert(kRtGlassFogSpirv.front() == UINT32_C(0x07230203));
alignas(std::uint32_t) constexpr auto kRtReflectAimLeafSpirv = ToSpirvWords(__detroit_rt_reflect_aim_leaf_base);
static_assert(kRtReflectLeafSpirv.front() == UINT32_C(0x07230203));
static_assert(kRtReflectAimLeafSpirv.front() == UINT32_C(0x07230203));
alignas(std::uint32_t) constexpr auto kRtReflectLeafNoGiSpirv = ToSpirvWords(__detroit_rt_reflect_leaf_nogi_base);
alignas(std::uint32_t) constexpr auto kRtReflectAimLeafNoGiSpirv = ToSpirvWords(__detroit_rt_reflect_aim_leaf_nogi_base);
static_assert(kRtReflectLeafNoGiSpirv.front() == UINT32_C(0x07230203));
static_assert(kRtReflectAimLeafNoGiSpirv.front() == UINT32_C(0x07230203));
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
#ifdef DETROIT_RT_POC
// RT glass (Dec 8 2026): set 1 binding 24 in each slot's pool; + 27 (the glass point's motion) and 29 (the steadied
// change) since the glass history (Dec 9 2026 evening).
constexpr std::uint32_t kGlassBindings = 5u;  // + 30 (the in-shader glass depth), 31 (the match check's object), Dec 12
constexpr std::uint32_t kGlassFogBindings = 1u;  // RT glass fog (Dec 9 2026): set 1 binding 25 (sampler3D)
// RT glass DFG (Dec 9 2026): set 1 binding 26 (sampler2D, DGI's copy); + 28 (the glass history, sampler2D).
constexpr std::uint32_t kGlassDfgBindings = 2u;
constexpr std::uint32_t kDfgSize = 128u;         // DGI's DFG copy (the LUT is smooth; sampled bilinear)
constexpr std::uint32_t kDfgMaxCopies = 8u;      // copies per session (one per new LUT view; the LUT is static)
#else
constexpr std::uint32_t kGlassBindings = 0u;
constexpr std::uint32_t kGlassFogBindings = 0u;
constexpr std::uint32_t kGlassDfgBindings = 0u;
#endif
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
    PFN_vkCmdClearColorImage cmd_clear_color_image = nullptr;  // RT glass DFG copy (Dec 9 2026; optional)
    PFN_vkCmdCopyImage cmd_copy_image = nullptr;  // in-shader glass (Dec 12 2026; optional)
    PFN_vkCmdBlitImage cmd_blit_image = nullptr;  // in-shader glass: the change to the game's glass size (Dec 12 2026)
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
  // RT review 10 (Dec 9 2026): leaf, aimed-leaf and glass pipelines, one per (pipeline layout, kind): made once, destroyed
  // at teardown. Each was a single slot remade whenever the layout differed, which with several game bindless layouts
  // and the glass pass sharing the aimed layout cache meant a new pipeline almost every frame (never freed).
  // Key: (layout handle, kind bits: 1 aimed, 2 glass, 4 glass fog, 8 ray traced everywhere variant).
  std::map<std::pair<std::uint64_t, std::uint32_t>, VkPipeline> rt_layout_pipelines;  // (references stay valid)
  VkPipeline& LayoutPipeline(VkPipelineLayout layout, std::uint32_t kind) {
    return rt_layout_pipelines[{static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(layout)), kind}];
  }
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
  // ... RT glass (Dec 8 2026; RtPocGlass): its pass (detroit_rt_glass, the aimed leaf layout), per view variant.
  std::array<VkPipeline, 2> rt_glass_pipelines = {};
  std::array<VkPipelineLayout, 2> rt_glass_layouts = {};
  std::array<bool, 2> rt_glass_fog = {};  // the pipeline is the fog variant
  bool rt_glass_failed = false;
  // RT glass DFG (Dec 9 2026): DGI's own copy of the game's DFG LUT (trace set binding 26, cleared to 0 until copied).
  VkImage dfg_image = VK_NULL_HANDLE;
  VkDeviceMemory dfg_memory = VK_NULL_HANDLE;
  VkImageView dfg_view = VK_NULL_HANDLE;
  VkDescriptorSetLayout dfg_set_layout = VK_NULL_HANDLE;
  VkPipelineLayout dfg_pipeline_layout = VK_NULL_HANDLE;
  VkPipeline dfg_pipeline = VK_NULL_HANDLE;
  VkDescriptorPool dfg_pool = VK_NULL_HANDLE;
  std::uint32_t dfg_copies = 0u;           // sets used from dfg_pool (one per copy, at most kDfgMaxCopies)
  VkImageView dfg_copied_from = VK_NULL_HANDLE;
  bool dfg_cleared = false;
  bool dfg_failed = false;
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
    // RT glass (Dec 8 2026; RtPocGlass): the glass pass's image (set 1 binding 24, rgba16f, the pass's size), made the
    // first time glass runs in this slot.
    VkImage glass_image = VK_NULL_HANDLE;
    VkDeviceMemory glass_memory = VK_NULL_HANDLE;
    VkImageView glass_view = VK_NULL_HANDLE;
    // The glass history (Dec 9 2026 evening): each glass pixel's motion (binding 27, rg16f), made with the glass image.
    VkImage glass_motion_image = VK_NULL_HANDLE;
    VkDeviceMemory glass_motion_memory = VK_NULL_HANDLE;
    VkImageView glass_motion_view = VK_NULL_HANDLE;
    VkImageView glass_history_written[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};  // what bindings 28 / 29 hold
    VkImageView in_shader_depth_written = VK_NULL_HANDLE;  // in-shader glass (Dec 12 2026): what binding 30 holds
    VkImageView glass_identity_written = VK_NULL_HANDLE;   // the glass match check (Dec 12 2026): what binding 31 holds
    bool glass_failed = false;
    // RT glass fog (Dec 9 2026): what binding 25 of the trace set holds (rt::GlassFogForFrame), and whether this
    // frame's glass pass may read it (written for this frame, not destroyed since).
    VkImageView glass_fog_view = VK_NULL_HANDLE;
    VkSampler glass_fog_sampler = VK_NULL_HANDLE;
    VkImageLayout glass_fog_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    std::uint64_t glass_fog_generation = 0u;
    bool glass_fog_ready = false;
    VkImageView glass_dfg_written = VK_NULL_HANDLE;  // RT glass DFG (Dec 9 2026): what binding 26 holds
    VkDescriptorSet glass_dfg_set = VK_NULL_HANDLE;  // ... in this trace set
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
#include "sssr_runtime_parts/setup.inl"  // Impl: device procedures, slots, images, the shared normals
#include "sssr_runtime_parts/glass_denoise.inl"  // Impl: RT glass history and the denoiser pipelines
#include "sssr_runtime_parts/record.inl"  // Impl: denoiser views and the pass recording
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
  // populated layer 1 and the fill pass; cause not found). Always run with 1 layer, but for test builds'
  // "cachelayers=2" (Dec 12 2026, band-aid item 13: to find which pass brings the white).
  const std::uint32_t requested_layers =
      sssr::g_cache_layers_test.load(std::memory_order_relaxed) == 2u ? 2u : 1u;
  const std::uint32_t request_key = (requested_resolution << 2u) | requested_layers;
  if (request_key != impl.cache_request_key) {
    // New settings: try the full requested size again.
    impl.cache_request_key = request_key;
    impl.cache_choice_resolution = requested_resolution;
    impl.cache_choice_layers = requested_layers;
    sssr::g_cache_error.store(nullptr, std::memory_order_relaxed);
  }
  // Dec 10 2026 review: a camera gap over 250 ms (a shader-compile hitch, a loading screen) swapped the full cache for
  // the 1x1 stand-in and made a new full one (54-218 MB) on the render thread when the camera came back. While the
  // cache is switched on, the full cache is now kept through the gap; it only pauses (cache_had_data = false, so it
  // restarts cleanly when the camera returns).
  const bool hold_cache = !cache_wanted && sssr::g_cache_enabled.load(std::memory_order_relaxed) && !camera_valid
                          && impl.cache.valid && impl.cache.resolution > 1u
                          && impl.cache.resolution == impl.cache_choice_resolution
                          && impl.cache.layers == impl.cache_choice_layers;
  std::uint32_t cache_resolution =
      cache_wanted ? impl.cache_choice_resolution : (hold_cache ? impl.cache.resolution : 1u);
  std::uint32_t cache_layers = cache_wanted ? impl.cache_choice_layers : (hold_cache ? impl.cache.layers : 1u);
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
  const bool run_cache = impl.cache.resolution > 1u && !hold_cache;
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
      + (sssr::g_cache_once_per_pixel.load(std::memory_order_relaxed) ? 2.f : 0.f)
      + (sssr::g_early_exit.load(std::memory_order_relaxed) ? 4.f : 0.f);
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
    // Close the holes the carry-over leaves (see detroit_sssr_cache_fill). Test builds' "cachefill=0" skips it.
    barrier();
    if (sssr::g_cache_fill_test.load(std::memory_order_relaxed) == 0u) {
      proc.cmd_bind_pipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, impl.cache_fill_pipeline);
      proc.cmd_dispatch(command_buffer, cache_groups, cache_groups, 1u);
    }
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
