/*
 * SPDX-License-Identifier: MIT
 */

#include "xegtao_runtime.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <span>
#include <vector>

#include "cortao_tables.hpp"
#include "ssgi_state.hpp"
#include "pipeline_disk_cache.hpp"  // saved cache for our own pipelines (Dec 7 2026)
#include "embed/detroit_ao_denoise.h"
#include "embed/detroit_ao_main.h"
#include "embed/detroit_ao_prefilter.h"
#include "embed/detroit_ao_vbao.h"
#include "embed/detroit_cortao_main.h"
#include "embed/detroit_cortao_prepass.h"
#include "embed/detroit_ao_history.h"  // AO Temporal Filter (Dec 2 2026 evening, all builds)
#ifdef DETROIT_RT_POC
#include "embed/detroit_ao_rt.h"
#include "embed/detroit_ao_rt_history.h"
#include "rt_poc.hpp"  // RTAO (research builds): the ray-traced scene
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

alignas(std::uint32_t) constexpr auto kPrefilterSpirv =
    ToSpirvWords(__detroit_ao_prefilter_base);
alignas(std::uint32_t) constexpr auto kMainSpirv = ToSpirvWords(__detroit_ao_main_base);
alignas(std::uint32_t) constexpr auto kDenoiseSpirv = ToSpirvWords(__detroit_ao_denoise_base);
alignas(std::uint32_t) constexpr auto kVbaoSpirv = ToSpirvWords(__detroit_ao_vbao_base);
alignas(std::uint32_t) constexpr auto kCortaoPrepassSpirv =
    ToSpirvWords(__detroit_cortao_prepass_base);
alignas(std::uint32_t) constexpr auto kCortaoMainSpirv = ToSpirvWords(__detroit_cortao_main_base);
static_assert(kPrefilterSpirv.front() == UINT32_C(0x07230203));
static_assert(kMainSpirv.front() == UINT32_C(0x07230203));
static_assert(kDenoiseSpirv.front() == UINT32_C(0x07230203));
static_assert(kVbaoSpirv.front() == UINT32_C(0x07230203));
static_assert(kCortaoPrepassSpirv.front() == UINT32_C(0x07230203));
static_assert(kCortaoMainSpirv.front() == UINT32_C(0x07230203));
alignas(std::uint32_t) constexpr auto kAoHistorySpirv = ToSpirvWords(__detroit_ao_history_base);
static_assert(kAoHistorySpirv.front() == UINT32_C(0x07230203));
#ifdef DETROIT_RT_POC
alignas(std::uint32_t) constexpr auto kRtaoSpirv = ToSpirvWords(__detroit_ao_rt_base);
static_assert(kRtaoSpirv.front() == UINT32_C(0x07230203));
alignas(std::uint32_t) constexpr auto kRtaoHistorySpirv = ToSpirvWords(__detroit_ao_rt_history_base);
static_assert(kRtaoHistorySpirv.front() == UINT32_C(0x07230203));
#endif
// AO history (RTAO's since Dec 2; the screen-space methods' AO Temporal Filter since the Dec 2 2026 evening, all
// builds): per pixel the value, its squared mean, the frames accumulated and the view z.
constexpr VkFormat kRtaoHistoryFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
// The history set (RTAO: set 3; detroit_ao_history: set 2): 0 raw visibility (r16f), 1 history read, 2 history
// written (rgba16f), 3 the counters (storage buffer).
constexpr std::uint32_t kRtaoHistoryBindings = 4u;
// Counters: 16 blocks (frame & 15) of 8 words; a block is read 8 records after its frame.
constexpr std::uint32_t kRtaoStatsBlocks = 16u;
constexpr std::uint32_t kRtaoStatsWords = 8u;
constexpr std::uint32_t kRtaoStatsLag = 8u;
// The RTAO ray probe (test builds, Dec 4 2026 night): 16 more blocks of xegtao::kRtaoProbeWords after the counters
// (detroit_ao_rt kProbeBase), read with the same lag.
#if defined(DETROIT_RT_POC) && defined(DETROIT_TEST_TOOLS)
constexpr std::uint32_t kRtaoProbeBlocksWords = kRtaoStatsBlocks * xegtao::kRtaoProbeWords;
#else
constexpr std::uint32_t kRtaoProbeBlocksWords = 0u;
#endif

constexpr VkFormat kDepthFormat = VK_FORMAT_R32_SFLOAT;
constexpr VkFormat kAoFormat = VK_FORMAT_R16_SFLOAT;
constexpr VkFormat kEdgesFormat = VK_FORMAT_R32_SFLOAT;
constexpr std::uint32_t kDepthMips = 5u;
constexpr std::size_t kRingSize = 4u;           // frames that may be in flight
constexpr std::uint64_t kRetireRecords = 120u;  // records before a replaced slot is destroyed
constexpr VkFormat kPackedFormat = VK_FORMAT_R32_UINT;  // CORTAO packed depth + normal
constexpr std::uint32_t kPackedMips = 6u;
// Parameter buffer: Constants at 0, CortaoConstants at kCortaoParamsOffset (a
// multiple of any uniform-buffer offset alignment Vulkan allows, at most 256).
constexpr VkDeviceSize kParamsSize = 512u;
constexpr VkDeviceSize kCortaoParamsOffset = 256u;
// Binding 19's range: the CORTAO constants, or RTAO's per-frame block (128 bytes since the RTAO history); bytes
// 96-159 hold the AO Temporal Filter's camera step (detroit_ao_history AoStep; Dec 2 2026 evening).
constexpr VkDeviceSize kBinding19Bytes = 160u;
constexpr VkDeviceSize kAoStepOffset = 96u;  // within binding 19
static_assert(kAoStepOffset >= 80u && kAoStepOffset + 64u <= kBinding19Bytes);
static_assert(kBinding19Bytes >= 80u && kCortaoParamsOffset + kBinding19Bytes <= kParamsSize);
constexpr std::uint32_t kGroupSize = 8u;
constexpr std::uint32_t kPrefilterTile = 16u;   // depth pixels per prefilter group side

// Set 1 bindings (see the shaders).
constexpr std::uint32_t kBindingDepthMip0 = 0u;  // 0..4 storage r32f
constexpr std::uint32_t kBindingViewZ = 5u;      // sampler2D, all mips
constexpr std::uint32_t kBindingOutAO = 6u;      // storage r16f
constexpr std::uint32_t kBindingOutEdges = 7u;   // storage r32f
constexpr std::uint32_t kBindingWorkingAO = 8u;  // sampler2D
constexpr std::uint32_t kBindingWorkingEdges = 9u;
constexpr std::uint32_t kBindingConstants = 10u;
// CORTAO bindings (only written for slots that have CORTAO resources).
constexpr std::uint32_t kBindingPackedMip0 = 11u;     // 11..16 storage r32ui
constexpr std::uint32_t kBindingPackedSampled = 17u;  // usampler2D, all mips, border sampler
constexpr std::uint32_t kBindingOccluderLut = 18u;    // storage buffer
constexpr std::uint32_t kBindingCortaoConstants = 19u;
constexpr std::uint32_t kBindingCount = 20u;

constexpr std::uint32_t kCortaoGroupSize = 16u;  // the CORTAO main pass is 16x16

// CORTAO works in a view space that is ours with Z negated (the camera looks down
// -Z). Our ndc_to_view = (2 tan_x, -2 tan_y, -tan_x, tan_y), so CORTAO's unproject
// parameters are those values as they are, and its projection parameters follow
// from them (these equal CORTAOConfigurationParameters' for a centred projection
// with flipY). Radius and AO size come from the shared Constants.
xegtao::CortaoConstants BuildCortaoConstants(const xegtao::Constants& c, std::uint32_t frame) {
  const float ux = c.ndc_to_view[0];
  const float uy = c.ndc_to_view[1];
  const float uz = c.ndc_to_view[2];
  const float uw = c.ndc_to_view[3];
  const float tan_x = 0.5f * ux;
  const float tan_y = uw;
  const auto width = static_cast<std::uint32_t>(c.ao_viewport[0]);
  const auto height = static_cast<std::uint32_t>(c.ao_viewport[1]);
  const float max_apparent_radius = tan_y * xegtao::kCortaoMaxScreenspaceRadiusHeightRatio * 2.0f;

  xegtao::CortaoConstants out = {};
  out.ids[0] = width | (height << 16u);
  out.ids[1] = (frame + 1u) * 2654435761u;  // changes every frame, drives CORTAO's temporal noise
  out.ids[2] = kPackedMips;
  out.radii[0] = tan_x / static_cast<float>(width) * std::sqrt(2.0f);
  out.radii[1] = c.gtao[0];
  out.radii[2] = max_apparent_radius / std::sqrt(max_apparent_radius * max_apparent_radius + 1.0f);
  out.radii[3] = std::log2((1.0f / tan_y) * static_cast<float>(height) * 0.5f)
                 + xegtao::kCortaoMipBias;
  out.unproject[0] = ux;
  out.unproject[1] = uy;
  out.unproject[2] = uz;
  out.unproject[3] = uw;
  out.project[0] = 1.0f / ux;
  out.project[1] = 1.0f / uy;
  out.project[2] = uz / ux;
  out.project[3] = uw / uy;
  out.tuning[0] = 1.0f / xegtao::kCortaoMaxSlopeCompensation;
  out.tuning[1] = xegtao::kCortaoBackfaceThreshold;
  out.tuning[2] = xegtao::kCortaoBackfaceBoost;
  out.tuning[3] = c.gtao[2];
  return out;
}

struct KeyedLayout {
  VkDescriptorSetLayout set0 = VK_NULL_HANDLE;
  std::array<VkPushConstantRange, 4u> push_ranges = {};
  std::uint32_t push_range_count = 0u;
  VkPipelineLayout layout = VK_NULL_HANDLE;
};

}  // namespace

struct XegtaoRuntime::Impl {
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
    PFN_vkCmdCopyImage cmd_copy_image = nullptr;  // AO Temporal Filter (optional: without it the filter stays off)
    PFN_vkCreateQueryPool create_query_pool = nullptr;
    PFN_vkDestroyQueryPool destroy_query_pool = nullptr;
    PFN_vkGetQueryPoolResults get_query_pool_results = nullptr;
    PFN_vkCmdResetQueryPool cmd_reset_query_pool = nullptr;
    PFN_vkCmdWriteTimestamp cmd_write_timestamp = nullptr;
  } procedures;

  VkSampler sampler = VK_NULL_HANDLE;
  VkSampler border_sampler = VK_NULL_HANDLE;  // clamp to an integer transparent-black border
  VkBuffer lut_buffer = VK_NULL_HANDLE;       // CORTAO occluder table
  VkDeviceMemory lut_memory = VK_NULL_HANDLE;
  VkDescriptorSetLayout set1_layout = VK_NULL_HANDLE;
  KeyedLayout trace_layout;    // the HBAO dispatch's set 0 + set 1
  KeyedLayout resolve_layout;  // the blur dispatch's set 0 + set 1
  VkPipeline prefilter_pipeline = VK_NULL_HANDLE;
  VkPipeline main_pipeline = VK_NULL_HANDLE;
  VkPipeline vbao_pipeline = VK_NULL_HANDLE;  // GT-VBAO main pass (same bindings as main_pipeline)
  VkPipeline denoise_pipeline = VK_NULL_HANDLE;
  VkPipeline cortao_prepass_pipeline = VK_NULL_HANDLE;
  // Main pipelines by samples per pixel (a specialization constant). The count follows
  // the quality level and the render scale (ssgi::CortaoScaledSampleCount); each is
  // created the first time it is used.
  std::array<VkPipeline, ssgi::kCortaoSampleSlots> cortao_main_pipelines = {};
  // RTAO (research builds): the HBAO dispatch's set 0, our set 1 and the RT scene's set 2, with the
  // game's push-constant ranges (so its bound set 0 and push constants stay valid).
  VkPipelineLayout rtao_layout = VK_NULL_HANDLE;
  VkDescriptorSetLayout rtao_layout_set0 = VK_NULL_HANDLE;
  VkDescriptorSetLayout rtao_layout_scene = VK_NULL_HANDLE;
  VkPipeline rtao_pipeline = VK_NULL_HANDLE;
  bool rtao_failed = false;

  struct Image {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;  // all mips
  };

  // AO history (RTAO's since Dec 2, detroit_ao_rt_history, Microsoft's RTAO temporal cache: set 3 of both RTAO
  // pipelines; all builds since the Dec 2 2026 evening for the screen-space methods' Temporal Filter,
  // detroit_ao_history: set 2). The images outlive the frame ring: each AO pass reads the history the previous one
  // wrote (ping-pong), on the same compute queue.
  VkDescriptorSetLayout rtao_history_set_layout = VK_NULL_HANDLE;
#ifdef DETROIT_RT_POC
  VkPipeline rtao_history_pipeline = VK_NULL_HANDLE;
#endif
  // The Temporal Filter's layout (the HBAO dispatch's set 0 and push ranges, our set 1, the history set 2) and
  // pipeline, made on first use; a failure turns the filter off for the session.
  VkPipelineLayout ao_history_layout = VK_NULL_HANDLE;
  VkDescriptorSetLayout ao_history_layout_set0 = VK_NULL_HANDLE;
  VkPipeline ao_history_pipeline = VK_NULL_HANDLE;
  bool ao_history_failed = false;
  struct RtaoHistory {
    Image raw;                    // this frame's visibility before the power (r16f; -1 = no value)
    std::array<Image, 2u> cache;  // value, squared mean, frames, view z
    VkDescriptorPool pool = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, 2u> sets = {};  // [p] reads cache[p], writes cache[p ^ 1]
    VkExtent2D extent = {0u, 0u};
    bool valid = false;
    bool used = false;  // recorded once (the images left UNDEFINED); false: the first use transitions them
  };
  RtaoHistory rtao_history;
  std::vector<std::pair<RtaoHistory, std::uint64_t>> rtao_history_retired;  // with the record it was replaced at
  VkBuffer rtao_stats = VK_NULL_HANDLE;  // the history pass's counters (host-visible, persistently mapped)
  VkDeviceMemory rtao_stats_memory = VK_NULL_HANDLE;
  std::uint32_t* rtao_stats_mapped = nullptr;
  std::uint32_t rtao_history_parity = 0u;  // the cache image the last history pass wrote
  bool rtao_history_ready = false;         // the last AO record ran the history pass (nothing in between)

  // ---- Per-frame-slot resources --------------------------------------------
  struct Slot {
    Image depth;
    std::array<VkImageView, kDepthMips> depth_level_views = {};
    Image ao;
    Image edges;
    Image packed;  // CORTAO packed depth + normal chain (only when has_cortao)
    std::array<VkImageView, kPackedMips> packed_level_views = {};
    bool has_cortao = false;
    bool ao_transfer = false;  // `ao` may be copied (made while the AO Temporal Filter is on)
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkDescriptorSet set = VK_NULL_HANDLE;
    VkBuffer params = VK_NULL_HANDLE;
    VkDeviceMemory params_memory = VK_NULL_HANDLE;
    void* params_mapped = nullptr;
    VkExtent2D depth_extent = {0u, 0u};
    VkExtent2D ao_extent = {0u, 0u};
    bool valid = false;
    // GPU timing: 0/1 trace begin/end, 2/3 resolve begin/end.
    VkQueryPool query_pool = VK_NULL_HANDLE;
    bool trace_timed = false;
    bool resolve_timed = false;
  };
  std::array<Slot, kRingSize> slots = {};
  struct RetiredSlot {
    Slot slot;
    std::uint64_t retired_at = 0u;
  };
  std::vector<RetiredSlot> retired;
  std::uint64_t record_counter = 0u;

  // The trace a resolve may consume: same command buffer, same AO size.
  struct PendingTrace {
    VkCommandBuffer command_buffer = VK_NULL_HANDLE;
    std::size_t slot_index = 0u;
    VkExtent2D ao_extent = {0u, 0u};
    bool valid = false;
  };
  PendingTrace pending;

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
           && LoadDeviceProcedure(&procedures.cmd_pipeline_barrier, "vkCmdPipelineBarrier")
           && (LoadDeviceProcedure(&procedures.cmd_copy_image, "vkCmdCopyImage") || true);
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

  std::uint32_t FindMemoryType(std::uint32_t type_bits, VkMemoryPropertyFlags required) const {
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

  bool SupportsFormat(VkFormat format) const {
    VkFormatProperties properties = {};
    procedures.get_physical_device_format_properties(physical_device, format, &properties);
    constexpr VkFormatFeatureFlags kRequired =
        VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT;
    return (properties.optimalTilingFeatures & kRequired) == kRequired;
  }

  // ---- Images ----------------------------------------------------------------
  void DestroyImage(Image* image) const {
    if (image->view != VK_NULL_HANDLE) procedures.destroy_image_view(device, image->view, nullptr);
    if (image->image != VK_NULL_HANDLE) procedures.destroy_image(device, image->image, nullptr);
    if (image->memory != VK_NULL_HANDLE) procedures.free_memory(device, image->memory, nullptr);
    *image = {};
  }

  // extra_usage: transfer bits for the AO Temporal Filter's copy (only on the images it copies, only while it is on).
  bool CreateImage(VkFormat format, VkExtent2D extent, std::uint32_t mips, Image* out,
                   VkImageUsageFlags extra_usage = 0u) {
    Image image = {};
    const VkImageCreateInfo image_info = {
        VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, 0u, VK_IMAGE_TYPE_2D, format,
        {extent.width, extent.height, 1u}, mips, 1u, VK_SAMPLE_COUNT_1_BIT,
        VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | extra_usage,
        VK_SHARING_MODE_EXCLUSIVE, 0u, nullptr, VK_IMAGE_LAYOUT_UNDEFINED};
    if (procedures.create_image(device, &image_info, nullptr, &image.image) != VK_SUCCESS) {
      return Fail("vkCreateImage failed for an XeGTAO image");
    }
    VkMemoryRequirements requirements = {};
    procedures.get_image_memory_requirements(device, image.image, &requirements);
    const auto memory_type =
        FindMemoryType(requirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (memory_type == std::numeric_limits<std::uint32_t>::max()) {
      DestroyImage(&image);
      return Fail("no device-local memory type for an XeGTAO image");
    }
    const VkMemoryAllocateInfo allocate_info = {
        VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, requirements.size, memory_type};
    if (procedures.allocate_memory(device, &allocate_info, nullptr, &image.memory) != VK_SUCCESS
        || procedures.bind_image_memory(device, image.image, image.memory, 0u) != VK_SUCCESS) {
      DestroyImage(&image);
      return Fail("could not allocate or bind XeGTAO image memory");
    }
    const VkImageViewCreateInfo view_info = {
        VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0u, image.image,
        VK_IMAGE_VIEW_TYPE_2D, format,
        {VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
         VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY},
        {VK_IMAGE_ASPECT_COLOR_BIT, 0u, mips, 0u, 1u}};
    if (procedures.create_image_view(device, &view_info, nullptr, &image.view) != VK_SUCCESS) {
      DestroyImage(&image);
      return Fail("could not create an XeGTAO image view");
    }
    *out = image;
    return true;
  }

  // ---- Slot lifetime ---------------------------------------------------------
  void DestroySlot(Slot* slot) const {
    if (slot->query_pool != VK_NULL_HANDLE && procedures.destroy_query_pool != nullptr) {
      procedures.destroy_query_pool(device, slot->query_pool, nullptr);
    }
    if (slot->params_mapped != nullptr) procedures.unmap_memory(device, slot->params_memory);
    if (slot->params != VK_NULL_HANDLE) procedures.destroy_buffer(device, slot->params, nullptr);
    if (slot->params_memory != VK_NULL_HANDLE) procedures.free_memory(device, slot->params_memory, nullptr);
    // Destroying the pool frees the set allocated from it.
    if (slot->pool != VK_NULL_HANDLE) procedures.destroy_descriptor_pool(device, slot->pool, nullptr);
    for (auto view : slot->depth_level_views) {
      if (view != VK_NULL_HANDLE) procedures.destroy_image_view(device, view, nullptr);
    }
    for (auto view : slot->packed_level_views) {
      if (view != VK_NULL_HANDLE) procedures.destroy_image_view(device, view, nullptr);
    }
    DestroyImage(&slot->packed);
    DestroyImage(&slot->depth);
    DestroyImage(&slot->ao);
    DestroyImage(&slot->edges);
    *slot = {};
  }

  void ReleaseRetired(bool everything) {
    std::erase_if(retired, [&](RetiredSlot& entry) {
      if (!everything && record_counter - entry.retired_at < kRetireRecords) return false;
      DestroySlot(&entry.slot);
      return true;
    });
  }

  // The parameter-buffer upload of the CORTAO table and its sampler are shared by
  // every slot; created on first use. False = CORTAO cannot run on this device.
  bool EnsureCortaoShared() {
    if (lut_buffer != VK_NULL_HANDLE) return true;
    if (!SupportsFormat(kPackedFormat)) {
      return Fail("R32_UINT sampled+storage images are not supported (CORTAO)");
    }
    if (border_sampler == VK_NULL_HANDLE) {
      const VkSamplerCreateInfo sampler_info = {
          VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, nullptr, 0u, VK_FILTER_NEAREST, VK_FILTER_NEAREST,
          VK_SAMPLER_MIPMAP_MODE_NEAREST, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
          VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
          0.0f, VK_FALSE, 1.0f, VK_FALSE, VK_COMPARE_OP_ALWAYS, 0.0f, VK_LOD_CLAMP_NONE,
          VK_BORDER_COLOR_INT_TRANSPARENT_BLACK, VK_FALSE};
      if (procedures.create_sampler(device, &sampler_info, nullptr, &border_sampler) != VK_SUCCESS) {
        border_sampler = VK_NULL_HANDLE;
        return Fail("vkCreateSampler failed for the CORTAO border sampler");
      }
    }
    constexpr VkDeviceSize kLutBytes = sizeof(cortao::kOccluderLut16);
    const VkBufferCreateInfo buffer_info = {
        VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0u, kLutBytes,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_SHARING_MODE_EXCLUSIVE, 0u, nullptr};
    VkBuffer buffer = VK_NULL_HANDLE;
    if (procedures.create_buffer(device, &buffer_info, nullptr, &buffer) != VK_SUCCESS) {
      return Fail("vkCreateBuffer failed for the CORTAO occluder table");
    }
    VkMemoryRequirements requirements = {};
    procedures.get_buffer_memory_requirements(device, buffer, &requirements);
    // Prefer memory the GPU reads without crossing the bus (ReBAR/BAR); fall back to host memory.
    constexpr VkMemoryPropertyFlags kHostCoherent =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    auto memory_type = FindMemoryType(
        requirements.memoryTypeBits, kHostCoherent | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (memory_type == std::numeric_limits<std::uint32_t>::max()) {
      memory_type = FindMemoryType(requirements.memoryTypeBits, kHostCoherent);
    }
    VkDeviceMemory memory = VK_NULL_HANDLE;
    void* mapped = nullptr;
    const VkMemoryAllocateInfo allocate_info = {
        VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, requirements.size, memory_type};
    if (memory_type == std::numeric_limits<std::uint32_t>::max()
        || procedures.allocate_memory(device, &allocate_info, nullptr, &memory) != VK_SUCCESS
        || procedures.bind_buffer_memory(device, buffer, memory, 0u) != VK_SUCCESS
        || procedures.map_memory(device, memory, 0u, VK_WHOLE_SIZE, 0u, &mapped) != VK_SUCCESS) {
      if (memory != VK_NULL_HANDLE) procedures.free_memory(device, memory, nullptr);
      procedures.destroy_buffer(device, buffer, nullptr);
      return Fail("could not allocate or map the CORTAO occluder table");
    }
    std::memcpy(mapped, cortao::kOccluderLut16.data(), static_cast<std::size_t>(kLutBytes));
    procedures.unmap_memory(device, memory);
    lut_buffer = buffer;
    lut_memory = memory;
    return true;
  }

  bool CreateSlot(VkExtent2D depth_extent, VkExtent2D ao_extent, bool cortao, bool ao_transfer, Slot* out) {
    Slot slot = {};
    slot.depth_extent = depth_extent;
    slot.ao_extent = ao_extent;
    if (!CreateImage(kDepthFormat, depth_extent, kDepthMips, &slot.depth)
        || !CreateImage(kAoFormat, ao_extent, 1u, &slot.ao, ao_transfer ? VK_IMAGE_USAGE_TRANSFER_SRC_BIT : 0u)
        || !CreateImage(kEdgesFormat, ao_extent, 1u, &slot.edges)) {
      DestroySlot(&slot);
      return false;
    }
    slot.ao_transfer = ao_transfer;
    for (std::uint32_t level = 0u; level < kDepthMips; ++level) {
      const VkImageViewCreateInfo view_info = {
          VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0u, slot.depth.image,
          VK_IMAGE_VIEW_TYPE_2D, kDepthFormat,
          {VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
           VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY},
          {VK_IMAGE_ASPECT_COLOR_BIT, level, 1u, 0u, 1u}};
      if (procedures.create_image_view(device, &view_info, nullptr, &slot.depth_level_views[level])
          != VK_SUCCESS) {
        DestroySlot(&slot);
        return Fail("could not create an XeGTAO depth level view");
      }
    }

    if (cortao) {
      if (!EnsureCortaoShared()) {
        DestroySlot(&slot);
        return false;
      }
      if (!CreateImage(kPackedFormat, ao_extent, kPackedMips, &slot.packed)) {
        DestroySlot(&slot);
        return false;
      }
      for (std::uint32_t level = 0u; level < kPackedMips; ++level) {
        const VkImageViewCreateInfo view_info = {
            VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0u, slot.packed.image,
            VK_IMAGE_VIEW_TYPE_2D, kPackedFormat,
            {VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
             VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY},
            {VK_IMAGE_ASPECT_COLOR_BIT, level, 1u, 0u, 1u}};
        if (procedures.create_image_view(
                device, &view_info, nullptr, &slot.packed_level_views[level]) != VK_SUCCESS) {
          DestroySlot(&slot);
          return Fail("could not create a CORTAO packed level view");
        }
      }
      slot.has_cortao = true;
    }

    // Parameter buffer (host visible, persistently mapped).
    const VkBufferCreateInfo buffer_info = {
        VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0u, kParamsSize,
        VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, VK_SHARING_MODE_EXCLUSIVE, 0u, nullptr};
    if (procedures.create_buffer(device, &buffer_info, nullptr, &slot.params) != VK_SUCCESS) {
      DestroySlot(&slot);
      return Fail("vkCreateBuffer failed for the XeGTAO parameters");
    }
    VkMemoryRequirements requirements = {};
    procedures.get_buffer_memory_requirements(device, slot.params, &requirements);
    const auto memory_type = FindMemoryType(
        requirements.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (memory_type == std::numeric_limits<std::uint32_t>::max()) {
      DestroySlot(&slot);
      return Fail("no host-visible memory type for the XeGTAO parameters");
    }
    const VkMemoryAllocateInfo allocate_info = {
        VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, requirements.size, memory_type};
    if (procedures.allocate_memory(device, &allocate_info, nullptr, &slot.params_memory) != VK_SUCCESS
        || procedures.bind_buffer_memory(device, slot.params, slot.params_memory, 0u) != VK_SUCCESS
        || procedures.map_memory(device, slot.params_memory, 0u, VK_WHOLE_SIZE, 0u, &slot.params_mapped)
               != VK_SUCCESS) {
      DestroySlot(&slot);
      return Fail("could not allocate or map the XeGTAO parameters");
    }
    std::memset(slot.params_mapped, 0, static_cast<std::size_t>(kParamsSize));

    if (timing_available) {
      const VkQueryPoolCreateInfo query_info = {
          VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, nullptr, 0u, VK_QUERY_TYPE_TIMESTAMP, 4u, 0u};
      if (procedures.create_query_pool(device, &query_info, nullptr, &slot.query_pool)
          != VK_SUCCESS) {
        slot.query_pool = VK_NULL_HANDLE;  // timing is optional
      }
    }

    // One set holds everything; each shader declares only what it uses.
    // Budget the whole layout (bindings 0-19), not only what a slot writes:
    // storage images 0-4, 6, 7, 11-16; samplers 5, 8, 9, 17; uniforms 10, 19; storage buffer 18.
    const std::array<VkDescriptorPoolSize, 4u> pool_sizes = {{
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, kDepthMips + 2u + kPackedMips},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 4u},
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 2u},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u},
    }};
    const VkDescriptorPoolCreateInfo pool_info = {
        VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0u, 1u,
        static_cast<std::uint32_t>(pool_sizes.size()), pool_sizes.data()};
    if (procedures.create_descriptor_pool(device, &pool_info, nullptr, &slot.pool) != VK_SUCCESS) {
      DestroySlot(&slot);
      return Fail("vkCreateDescriptorPool failed for XeGTAO");
    }
    const VkDescriptorSetAllocateInfo set_info = {
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, slot.pool, 1u, &set1_layout};
    if (procedures.allocate_descriptor_sets(device, &set_info, &slot.set) != VK_SUCCESS) {
      DestroySlot(&slot);
      return Fail("vkAllocateDescriptorSets failed for XeGTAO");
    }

    std::array<VkDescriptorImageInfo, kDepthMips + 5u + kPackedMips + 1u> images = {};
    std::array<VkWriteDescriptorSet, kBindingCount> writes = {};
    std::uint32_t count = 0u;
    const auto add_image = [&](std::uint32_t binding, VkDescriptorType type, VkSampler image_sampler,
                               VkImageView view) {
      images[count] = {image_sampler, view, VK_IMAGE_LAYOUT_GENERAL};
      writes[count] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, slot.set, binding, 0u, 1u,
                       type, &images[count], nullptr, nullptr};
      ++count;
    };
    for (std::uint32_t level = 0u; level < kDepthMips; ++level) {
      add_image(kBindingDepthMip0 + level, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_NULL_HANDLE,
                slot.depth_level_views[level]);
    }
    add_image(kBindingViewZ, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, sampler, slot.depth.view);
    add_image(kBindingOutAO, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_NULL_HANDLE, slot.ao.view);
    add_image(kBindingOutEdges, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_NULL_HANDLE, slot.edges.view);
    add_image(kBindingWorkingAO, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, sampler, slot.ao.view);
    add_image(kBindingWorkingEdges, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, sampler,
              slot.edges.view);
    const VkDescriptorBufferInfo buffer_descriptor = {slot.params, 0u, sizeof(xegtao::Constants)};
    writes[count] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, slot.set, kBindingConstants,
                     0u, 1u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &buffer_descriptor,
                     nullptr};
    ++count;
    // CORTAO bindings. Slots without CORTAO resources leave them unwritten: the
    // XeGTAO shaders never use them. The constants at binding 19 are written for every slot: RTAO
    // (research builds) keeps its per-frame block there (detroit_ao_rt RtaoFrame).
    const VkDescriptorBufferInfo lut_descriptor = {lut_buffer, 0u, VK_WHOLE_SIZE};
    static_assert(sizeof(xegtao::CortaoConstants) <= kBinding19Bytes);
    const VkDescriptorBufferInfo cortao_descriptor = {slot.params, kCortaoParamsOffset, kBinding19Bytes};
    if (!slot.has_cortao) {
      writes[count] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, slot.set,
                       kBindingCortaoConstants, 0u, 1u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr,
                       &cortao_descriptor, nullptr};
      ++count;
    }
    if (slot.has_cortao) {
      for (std::uint32_t level = 0u; level < kPackedMips; ++level) {
        add_image(kBindingPackedMip0 + level, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_NULL_HANDLE,
                  slot.packed_level_views[level]);
      }
      add_image(kBindingPackedSampled, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, border_sampler,
                slot.packed.view);
      writes[count] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, slot.set,
                       kBindingOccluderLut, 0u, 1u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr,
                       &lut_descriptor, nullptr};
      ++count;
      writes[count] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, slot.set,
                       kBindingCortaoConstants, 0u, 1u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr,
                       &cortao_descriptor, nullptr};
      ++count;
    }
    procedures.update_descriptor_sets(device, count, writes.data(), 0u, nullptr);

    slot.valid = true;
    *out = slot;
    return true;
  }

  // ---- Pipelines -------------------------------------------------------------
  bool CreatePipeline(std::span<const std::uint32_t> spirv, VkPipelineLayout layout,
                      VkPipeline* pipeline,
                      const VkSpecializationInfo* specialization = nullptr) {
    const VkShaderModuleCreateInfo module_info = {
        VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0u, spirv.size_bytes(), spirv.data()};
    VkShaderModule module = VK_NULL_HANDLE;
    if (procedures.create_shader_module(device, &module_info, nullptr, &module) != VK_SUCCESS) {
      return Fail("vkCreateShaderModule failed for XeGTAO");
    }
    const VkPipelineShaderStageCreateInfo stage = {
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0u,
        VK_SHADER_STAGE_COMPUTE_BIT, module, "main", specialization};
    const VkComputePipelineCreateInfo pipeline_info = {
        VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0u, stage, layout,
        VK_NULL_HANDLE, 0};
    const VkResult result = procedures.create_compute_pipelines(
        device, pipeline_disk_cache::Get(device, get_device_proc_addr), 1u, &pipeline_info, nullptr, pipeline);
    procedures.destroy_shader_module(device, module, nullptr);
    if (result == VK_SUCCESS) pipeline_disk_cache::NoteCreated(spirv.data(), spirv.size_bytes());
    return result == VK_SUCCESS ? true : Fail("vkCreateComputePipelines failed for XeGTAO");
  }

  bool EnsureShared() {
    if (sampler == VK_NULL_HANDLE) {
      const VkSamplerCreateInfo sampler_info = {
          VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, nullptr, 0u, VK_FILTER_NEAREST, VK_FILTER_NEAREST,
          VK_SAMPLER_MIPMAP_MODE_NEAREST, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
          VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
          0.0f, VK_FALSE, 1.0f, VK_FALSE, VK_COMPARE_OP_ALWAYS, 0.0f, VK_LOD_CLAMP_NONE,
          VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK, VK_FALSE};
      if (procedures.create_sampler(device, &sampler_info, nullptr, &sampler) != VK_SUCCESS) {
        return Fail("vkCreateSampler failed for XeGTAO");
      }
    }
    if (set1_layout == VK_NULL_HANDLE) {
      std::array<VkDescriptorSetLayoutBinding, kBindingCount> bindings = {};
      for (std::uint32_t binding = 0u; binding < kBindingCount; ++binding) {
        VkDescriptorType type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        if (binding == kBindingViewZ || binding == kBindingWorkingAO
            || binding == kBindingWorkingEdges || binding == kBindingPackedSampled) {
          type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        } else if (binding == kBindingConstants || binding == kBindingCortaoConstants) {
          type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        } else if (binding == kBindingOccluderLut) {
          type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        }
        bindings[binding] = {binding, type, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
      }
      const VkDescriptorSetLayoutCreateInfo set_layout_info = {
          VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0u,
          static_cast<std::uint32_t>(bindings.size()), bindings.data()};
      if (procedures.create_descriptor_set_layout(device, &set_layout_info, nullptr, &set1_layout)
          != VK_SUCCESS) {
        return Fail("vkCreateDescriptorSetLayout failed for XeGTAO");
      }
    }
    return true;
  }

  static bool SameKey(const KeyedLayout& keyed, const XegtaoGameLayout& game) {
    if (keyed.set0 != game.set0_layout || keyed.push_range_count != game.push_constant_range_count) {
      return false;
    }
    for (std::uint32_t index = 0u; index < keyed.push_range_count; ++index) {
      const auto& a = keyed.push_ranges[index];
      const auto& b = game.push_constant_ranges[index];
      if (a.stageFlags != b.stageFlags || a.offset != b.offset || a.size != b.size) return false;
    }
    return true;
  }

  // Creates the pipeline layout for one hooked dispatch on first use. One game
  // layout per recording point is supported; a different one is refused (the
  // objects may still be referenced by command buffers in flight).
  bool EnsureLayout(const XegtaoGameLayout& game, KeyedLayout* keyed) {
    if (game.set0_layout == VK_NULL_HANDLE || game.push_constant_range_count > 4u) {
      return Fail("the game's AO pipeline layout is not tracked");
    }
    if (keyed->layout != VK_NULL_HANDLE) {
      return SameKey(*keyed, game) ? true : Fail("the game's AO pipeline layout changed");
    }
    if (!EnsureShared()) return false;
    // Set 0 is the game's own layout handle (identically defined = compatible);
    // the push constant ranges mirror the game's so push constants stay valid.
    const std::array<VkDescriptorSetLayout, 2u> set_layouts = {game.set0_layout, set1_layout};
    const VkPipelineLayoutCreateInfo layout_info = {
        VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0u,
        static_cast<std::uint32_t>(set_layouts.size()), set_layouts.data(),
        game.push_constant_range_count,
        game.push_constant_range_count != 0u ? game.push_constant_ranges.data() : nullptr};
    if (procedures.create_pipeline_layout(device, &layout_info, nullptr, &keyed->layout)
        != VK_SUCCESS) {
      keyed->layout = VK_NULL_HANDLE;
      return Fail("vkCreatePipelineLayout failed for XeGTAO");
    }
    keyed->set0 = game.set0_layout;
    keyed->push_ranges = game.push_constant_ranges;
    keyed->push_range_count = game.push_constant_range_count;
    return true;
  }

  // cortao_samples: CORTAO samples per pixel (1..32), ignored for the other methods.
  bool EnsureTracePipelines(const XegtaoGameLayout& game, bool cortao, bool vbao,
                            std::uint32_t cortao_samples) {
    if (!EnsureLayout(game, &trace_layout)) return false;
    if (prefilter_pipeline == VK_NULL_HANDLE
        && !CreatePipeline(kPrefilterSpirv, trace_layout.layout, &prefilter_pipeline)) {
      return false;
    }
    if (vbao) {
      if (vbao_pipeline == VK_NULL_HANDLE
          && !CreatePipeline(kVbaoSpirv, trace_layout.layout, &vbao_pipeline)) {
        return false;
      }
      return true;
    }
    if (!cortao) {
      if (main_pipeline == VK_NULL_HANDLE
          && !CreatePipeline(kMainSpirv, trace_layout.layout, &main_pipeline)) {
        return false;
      }
      return true;
    }
    if (!EnsureCortaoShared()) return false;
    if (cortao_prepass_pipeline == VK_NULL_HANDLE
        && !CreatePipeline(kCortaoPrepassSpirv, trace_layout.layout, &cortao_prepass_pipeline)) {
      return false;
    }
    const std::uint32_t sample_count = std::clamp(cortao_samples, 1u, ssgi::kCortaoMaxSamples);
    auto& main_for_count = cortao_main_pipelines[sample_count];
    if (main_for_count == VK_NULL_HANDLE) {
      // Specialization constant 0 = samples per pixel.
      const VkSpecializationMapEntry entry = {0u, 0u, sizeof(std::uint32_t)};
      const VkSpecializationInfo specialization = {1u, &entry, sizeof(sample_count), &sample_count};
      if (!CreatePipeline(
              kCortaoMainSpirv, trace_layout.layout, &main_for_count, &specialization)) {
        return false;
      }
    }
    return true;
  }

  bool EnsureResolvePipeline(const XegtaoGameLayout& game) {
    if (!EnsureLayout(game, &resolve_layout)) return false;
    if (denoise_pipeline == VK_NULL_HANDLE
        && !CreatePipeline(kDenoiseSpirv, resolve_layout.layout, &denoise_pipeline)) {
      return false;
    }
    return true;
  }

  // The AO history set's layout (shared by RTAO and the Temporal Filter).
  bool EnsureHistorySetLayout() {
    if (rtao_history_set_layout != VK_NULL_HANDLE) return true;
    std::array<VkDescriptorSetLayoutBinding, kRtaoHistoryBindings> bindings = {};
    for (std::uint32_t binding = 0u; binding < kRtaoHistoryBindings; ++binding) {
      bindings[binding] = {binding,
                           binding == 3u ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                           1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    }
    const VkDescriptorSetLayoutCreateInfo set_layout_info = {
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0u,
        static_cast<std::uint32_t>(bindings.size()), bindings.data()};
    if (procedures.create_descriptor_set_layout(device, &set_layout_info, nullptr, &rtao_history_set_layout)
        != VK_SUCCESS) {
      rtao_history_set_layout = VK_NULL_HANDLE;
      return Fail("vkCreateDescriptorSetLayout failed for the AO history");
    }
    return true;
  }

  // The AO Temporal Filter's layout (the HBAO dispatch's set 0 and push ranges, our set 1, the history set 2) and
  // pipeline (Dec 2 2026 evening). A failure turns the filter off for the session (the AO itself still runs).
  bool EnsureAoHistoryPipeline(const XegtaoGameLayout& game) {
    if (ao_history_failed) return Fail("the AO Temporal Filter pipeline could not be created");
    if (procedures.cmd_copy_image == nullptr) {
      ao_history_failed = true;
      return Fail("vkCmdCopyImage is missing (AO Temporal Filter)");
    }
    if (!EnsureLayout(game, &trace_layout)) return false;
    if (ao_history_layout != VK_NULL_HANDLE) {
      return ao_history_layout_set0 == game.set0_layout ? true
                                                        : Fail("AO Temporal Filter: the game's AO layout changed");
    }
    if (!EnsureHistorySetLayout()) {
      ao_history_failed = true;
      return false;
    }
    const std::array<VkDescriptorSetLayout, 3u> set_layouts = {game.set0_layout, set1_layout,
                                                               rtao_history_set_layout};
    const VkPipelineLayoutCreateInfo layout_info = {
        VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0u,
        static_cast<std::uint32_t>(set_layouts.size()), set_layouts.data(),
        game.push_constant_range_count,
        game.push_constant_range_count != 0u ? game.push_constant_ranges.data() : nullptr};
    if (procedures.create_pipeline_layout(device, &layout_info, nullptr, &ao_history_layout) != VK_SUCCESS) {
      ao_history_layout = VK_NULL_HANDLE;
      ao_history_failed = true;
      return Fail("vkCreatePipelineLayout failed for the AO Temporal Filter");
    }
    if (!CreatePipeline(kAoHistorySpirv, ao_history_layout, &ao_history_pipeline)) {
      ao_history_failed = true;
      return false;
    }
    ao_history_layout_set0 = game.set0_layout;
    return true;
  }

#ifdef DETROIT_RT_POC
  // RTAO: the trace's layout (the HBAO dispatch's set 0 and push ranges, our set 1, the RT scene's set
  // 2) and pipeline, created on first use. A failure is final for the session (nothing retries).
  // Set 3 (the RTAO history, Dec 2) is part of the layout of both RTAO pipelines (the trace writes the raw
  // visibility there), so it is bound in every RTAO frame, history on or off.
  bool EnsureRtaoPipeline(const XegtaoGameLayout& game, VkDescriptorSetLayout scene_layout) {
    if (rtao_failed) return Fail("the RTAO pipeline could not be created");
    if (scene_layout == VK_NULL_HANDLE) return Fail("RTAO: the ray-traced scene is not ready");
    if (!EnsureLayout(game, &trace_layout)) return false;
    if (rtao_layout != VK_NULL_HANDLE) {
      if (rtao_layout_set0 == game.set0_layout && rtao_layout_scene == scene_layout) return true;
      return Fail("RTAO: the game's AO layout or the scene layout changed");
    }
    if (!EnsureHistorySetLayout()) {
      rtao_failed = true;
      return false;
    }
    const std::array<VkDescriptorSetLayout, 4u> set_layouts = {game.set0_layout, set1_layout, scene_layout,
                                                               rtao_history_set_layout};
    const VkPipelineLayoutCreateInfo layout_info = {
        VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0u,
        static_cast<std::uint32_t>(set_layouts.size()), set_layouts.data(),
        game.push_constant_range_count,
        game.push_constant_range_count != 0u ? game.push_constant_ranges.data() : nullptr};
    if (procedures.create_pipeline_layout(device, &layout_info, nullptr, &rtao_layout) != VK_SUCCESS) {
      rtao_layout = VK_NULL_HANDLE;
      rtao_failed = true;
      return Fail("vkCreatePipelineLayout failed for RTAO");
    }
    if (!CreatePipeline(kRtaoSpirv, rtao_layout, &rtao_pipeline)
        || !CreatePipeline(kRtaoHistorySpirv, rtao_layout, &rtao_history_pipeline)) {
      rtao_failed = true;
      return false;
    }
    rtao_layout_set0 = game.set0_layout;
    rtao_layout_scene = scene_layout;
    return true;
  }
#endif

  void DestroyRtaoHistory(RtaoHistory* history) {
    // Destroying the pool frees its sets.
    if (history->pool != VK_NULL_HANDLE) procedures.destroy_descriptor_pool(device, history->pool, nullptr);
    DestroyImage(&history->raw);
    for (auto& image : history->cache) DestroyImage(&image);
    *history = {};
  }

  void ReleaseRetiredHistory(bool everything) {
    std::erase_if(rtao_history_retired, [&](std::pair<RtaoHistory, std::uint64_t>& entry) {
      if (!everything && record_counter - entry.second < kRetireRecords) return false;
      DestroyRtaoHistory(&entry.first);
      return true;
    });
  }

  // The counters buffer: video memory the CPU can map when there is some (the shader's atomics stay on
  // the GPU), else host memory.
  bool EnsureRtaoStats() {
    if (rtao_stats != VK_NULL_HANDLE) return true;
    constexpr VkDeviceSize kBytes = (kRtaoStatsBlocks * kRtaoStatsWords + kRtaoProbeBlocksWords) * sizeof(std::uint32_t);
    const VkBufferCreateInfo buffer_info = {
        VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0u, kBytes,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_SHARING_MODE_EXCLUSIVE, 0u, nullptr};
    VkBuffer buffer = VK_NULL_HANDLE;
    if (procedures.create_buffer(device, &buffer_info, nullptr, &buffer) != VK_SUCCESS) {
      return Fail("vkCreateBuffer failed for the RTAO history counters");
    }
    VkMemoryRequirements requirements = {};
    procedures.get_buffer_memory_requirements(device, buffer, &requirements);
    constexpr VkMemoryPropertyFlags kHostCoherent =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    auto memory_type = FindMemoryType(
        requirements.memoryTypeBits, kHostCoherent | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (memory_type == std::numeric_limits<std::uint32_t>::max()) {
      memory_type = FindMemoryType(requirements.memoryTypeBits, kHostCoherent);
    }
    VkDeviceMemory memory = VK_NULL_HANDLE;
    void* mapped = nullptr;
    const VkMemoryAllocateInfo allocate_info = {
        VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, requirements.size, memory_type};
    if (memory_type == std::numeric_limits<std::uint32_t>::max()
        || procedures.allocate_memory(device, &allocate_info, nullptr, &memory) != VK_SUCCESS
        || procedures.bind_buffer_memory(device, buffer, memory, 0u) != VK_SUCCESS
        || procedures.map_memory(device, memory, 0u, VK_WHOLE_SIZE, 0u, &mapped) != VK_SUCCESS) {
      if (memory != VK_NULL_HANDLE) procedures.free_memory(device, memory, nullptr);
      procedures.destroy_buffer(device, buffer, nullptr);
      return Fail("could not allocate or map the RTAO history counters");
    }
    std::memset(mapped, 0, static_cast<std::size_t>(kBytes));
    rtao_stats = buffer;
    rtao_stats_memory = memory;
    rtao_stats_mapped = static_cast<std::uint32_t*>(mapped);
    return true;
  }

  // The history images at the AO size (a new size retires the old ones: frames in flight may still read
  // them; the history starts again).
  bool EnsureRtaoHistory(VkExtent2D extent) {
    if (!EnsureRtaoStats()) return false;
    if (rtao_history.valid && rtao_history.extent.width == extent.width
        && rtao_history.extent.height == extent.height) {
      return true;
    }
    if (rtao_history.valid) {
      rtao_history_retired.emplace_back(rtao_history, record_counter);
      rtao_history = {};
    }
    rtao_history_ready = false;
    if (!SupportsFormat(kRtaoHistoryFormat)) {
      return Fail("R16G16B16A16_SFLOAT sampled+storage images are not supported (RTAO history)");
    }
    RtaoHistory history = {};
    history.extent = extent;
    // (raw: also a copy target, for the AO Temporal Filter: the screen-space main pass writes the slot's AO image.)
    if (!CreateImage(kAoFormat, extent, 1u, &history.raw, VK_IMAGE_USAGE_TRANSFER_DST_BIT)
        || !CreateImage(kRtaoHistoryFormat, extent, 1u, &history.cache[0])
        || !CreateImage(kRtaoHistoryFormat, extent, 1u, &history.cache[1])) {
      DestroyRtaoHistory(&history);
      return false;
    }
    const std::array<VkDescriptorPoolSize, 2u> pool_sizes = {{
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 6u},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2u},
    }};
    const VkDescriptorPoolCreateInfo pool_info = {
        VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0u, 2u,
        static_cast<std::uint32_t>(pool_sizes.size()), pool_sizes.data()};
    if (procedures.create_descriptor_pool(device, &pool_info, nullptr, &history.pool) != VK_SUCCESS) {
      DestroyRtaoHistory(&history);
      return Fail("vkCreateDescriptorPool failed for the RTAO history");
    }
    const std::array<VkDescriptorSetLayout, 2u> layouts = {rtao_history_set_layout, rtao_history_set_layout};
    const VkDescriptorSetAllocateInfo set_info = {
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, history.pool, 2u, layouts.data()};
    if (procedures.allocate_descriptor_sets(device, &set_info, history.sets.data()) != VK_SUCCESS) {
      DestroyRtaoHistory(&history);
      return Fail("vkAllocateDescriptorSets failed for the RTAO history");
    }
    std::array<VkDescriptorImageInfo, 6u> images = {};
    std::array<VkWriteDescriptorSet, 8u> writes = {};
    const VkDescriptorBufferInfo stats_descriptor = {rtao_stats, 0u, VK_WHOLE_SIZE};
    std::uint32_t count = 0u;
    for (std::uint32_t parity = 0u; parity < 2u; ++parity) {
      const std::array<VkImageView, 3u> views = {history.raw.view, history.cache[parity].view,
                                                 history.cache[parity ^ 1u].view};
      for (std::uint32_t binding = 0u; binding < 3u; ++binding) {
        images[parity * 3u + binding] = {VK_NULL_HANDLE, views[binding], VK_IMAGE_LAYOUT_GENERAL};
        writes[count++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, history.sets[parity], binding, 0u, 1u,
                           VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &images[parity * 3u + binding], nullptr, nullptr};
      }
      writes[count++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, history.sets[parity], 3u, 0u, 1u,
                         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &stats_descriptor, nullptr};
    }
    procedures.update_descriptor_sets(device, count, writes.data(), 0u, nullptr);
    history.valid = true;
    rtao_history = history;
    rtao_history_parity = 0u;
    return true;
  }

  // At an RTAO record (frame = this record's number): adds the counters of the frame kRtaoStatsLag records ago
  // to the log's sums and clears its block, then clears this frame's block.
  void CollectRtaoStats(std::uint64_t frame) {
    if (rtao_stats_mapped == nullptr) return;
    auto* old_block = rtao_stats_mapped + ((frame + kRtaoStatsBlocks - kRtaoStatsLag) % kRtaoStatsBlocks) * kRtaoStatsWords;
    if (old_block[0] != 0u) {
      for (std::uint32_t i = 0u; i < 7u; ++i) {
        xegtao::g_rtao_history_stats[i].fetch_add(old_block[i], std::memory_order_relaxed);
      }
      xegtao::g_rtao_history_stats[7].fetch_add(1u, std::memory_order_relaxed);
    }
    std::memset(old_block, 0, kRtaoStatsWords * sizeof(std::uint32_t));
    std::memset(rtao_stats_mapped + (frame % kRtaoStatsBlocks) * kRtaoStatsWords, 0,
                kRtaoStatsWords * sizeof(std::uint32_t));
#if defined(DETROIT_RT_POC) && defined(DETROIT_TEST_TOOLS)
    // The ray probe's block of the same frame (word 0 = 1 when the probe pixel was traced): to rt_poc's log, then
    // marked read.
    std::uint32_t* probe = rtao_stats_mapped + kRtaoStatsBlocks * kRtaoStatsWords
                           + ((frame + kRtaoStatsBlocks - kRtaoStatsLag) % kRtaoStatsBlocks) * xegtao::kRtaoProbeWords;
    if (probe[0] == 1u) {
      rt_poc::NoteAoProbe(probe, xegtao::kRtaoProbeWords);
      probe[0] = 0u;
    }
#endif
  }

  void DestroyAll() {
    pending = {};
    for (auto& slot : slots) {
      if (slot.valid || slot.depth.image != VK_NULL_HANDLE) DestroySlot(&slot);
    }
    ReleaseRetired(true);
    for (auto* pipeline : {&prefilter_pipeline, &main_pipeline, &vbao_pipeline, &denoise_pipeline,
                           &cortao_prepass_pipeline}) {
      if (*pipeline != VK_NULL_HANDLE) procedures.destroy_pipeline(device, *pipeline, nullptr);
      *pipeline = VK_NULL_HANDLE;
    }
    for (auto& pipeline : cortao_main_pipelines) {
      if (pipeline != VK_NULL_HANDLE) procedures.destroy_pipeline(device, pipeline, nullptr);
      pipeline = VK_NULL_HANDLE;
    }
    if (rtao_pipeline != VK_NULL_HANDLE) procedures.destroy_pipeline(device, rtao_pipeline, nullptr);
    rtao_pipeline = VK_NULL_HANDLE;
    if (rtao_layout != VK_NULL_HANDLE) procedures.destroy_pipeline_layout(device, rtao_layout, nullptr);
    rtao_layout = VK_NULL_HANDLE;
#ifdef DETROIT_RT_POC
    if (rtao_history_pipeline != VK_NULL_HANDLE) procedures.destroy_pipeline(device, rtao_history_pipeline, nullptr);
    rtao_history_pipeline = VK_NULL_HANDLE;
#endif
    if (ao_history_pipeline != VK_NULL_HANDLE) procedures.destroy_pipeline(device, ao_history_pipeline, nullptr);
    ao_history_pipeline = VK_NULL_HANDLE;
    if (ao_history_layout != VK_NULL_HANDLE) procedures.destroy_pipeline_layout(device, ao_history_layout, nullptr);
    ao_history_layout = VK_NULL_HANDLE;
    ao_history_layout_set0 = VK_NULL_HANDLE;
    if (rtao_history.valid || rtao_history.raw.image != VK_NULL_HANDLE) DestroyRtaoHistory(&rtao_history);
    ReleaseRetiredHistory(true);
    if (rtao_history_set_layout != VK_NULL_HANDLE) {
      procedures.destroy_descriptor_set_layout(device, rtao_history_set_layout, nullptr);
      rtao_history_set_layout = VK_NULL_HANDLE;
    }
    if (rtao_stats_mapped != nullptr) procedures.unmap_memory(device, rtao_stats_memory);
    rtao_stats_mapped = nullptr;
    if (rtao_stats != VK_NULL_HANDLE) procedures.destroy_buffer(device, rtao_stats, nullptr);
    rtao_stats = VK_NULL_HANDLE;
    if (rtao_stats_memory != VK_NULL_HANDLE) procedures.free_memory(device, rtao_stats_memory, nullptr);
    rtao_stats_memory = VK_NULL_HANDLE;
    rtao_history_ready = false;
    if (lut_buffer != VK_NULL_HANDLE) procedures.destroy_buffer(device, lut_buffer, nullptr);
    if (lut_memory != VK_NULL_HANDLE) procedures.free_memory(device, lut_memory, nullptr);
    lut_buffer = VK_NULL_HANDLE;
    lut_memory = VK_NULL_HANDLE;
    if (border_sampler != VK_NULL_HANDLE) {
      procedures.destroy_sampler(device, border_sampler, nullptr);
      border_sampler = VK_NULL_HANDLE;
    }
    for (auto* keyed : {&trace_layout, &resolve_layout}) {
      if (keyed->layout != VK_NULL_HANDLE) {
        procedures.destroy_pipeline_layout(device, keyed->layout, nullptr);
      }
      *keyed = {};
    }
    if (set1_layout != VK_NULL_HANDLE) {
      procedures.destroy_descriptor_set_layout(device, set1_layout, nullptr);
      set1_layout = VK_NULL_HANDLE;
    }
    if (sampler != VK_NULL_HANDLE) {
      procedures.destroy_sampler(device, sampler, nullptr);
      sampler = VK_NULL_HANDLE;
    }
  }
};

XegtaoRuntime::XegtaoRuntime() : impl_(std::make_unique<Impl>()) {}
XegtaoRuntime::~XegtaoRuntime() { Shutdown(); }

bool XegtaoRuntime::Initialize(const XegtaoRuntimeCreateInfo& create_info) {
  auto& impl = *impl_;
  if (create_info.device == VK_NULL_HANDLE || create_info.get_instance_proc_addr == nullptr
      || create_info.get_device_proc_addr == nullptr) {
    impl.last_error = "invalid XeGTAO runtime create info";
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
  if (!impl.SupportsFormat(kDepthFormat) || !impl.SupportsFormat(kAoFormat)
      || !impl.SupportsFormat(kEdgesFormat)) {
    impl.last_error = "R32_SFLOAT/R16_SFLOAT sampled+storage images are not supported";
    return false;
  }
  impl.LoadTimingProcedures();
  impl.available = true;
  return true;
}

bool XegtaoRuntime::RecordTrace(
    VkCommandBuffer command_buffer,
    const XegtaoGameLayout& game_layout,
    const XegtaoTraceRecordInfo& info) {
  auto& impl = *impl_;
  const std::lock_guard lock(impl.mutex);
  const auto& proc = impl.procedures;
  if (!impl.available || command_buffer == VK_NULL_HANDLE) {
    return impl.Fail("XeGTAO runtime unavailable");
  }
  if (info.depth_width == 0u || info.depth_height == 0u || info.ao_width == 0u
      || info.ao_height == 0u) {
    return impl.Fail("empty XeGTAO trace");
  }
  const int method = xegtao::g_method.load(std::memory_order_relaxed);
  const bool cortao = method == 1;
  const bool vbao = method == 2;
#ifdef DETROIT_RT_POC
  const bool rtao = method == 3;  // research builds: ray-traced AO
#else
  constexpr bool rtao = false;
#endif
  const int quality = std::clamp(xegtao::g_quality.load(std::memory_order_relaxed), 0, 3);
  // AO history (RTAO's since Dec 2; the Temporal Filter's since the Dec 2 2026 evening): usable only when the AO
  // record just before this one ran the history pass; any other record (another method, a declined frame) or a
  // failure below starts it again.
  const bool rtao_history_was_ready = impl.rtao_history_ready;
  impl.rtao_history_ready = false;
  impl.ReleaseRetiredHistory(false);
  // AO Temporal Filter (screen-space methods): its pipeline and images are made before anything is recorded; if
  // they cannot be, the AO runs without it this frame (the error is kept for the log).
  bool ss_history = !rtao && xegtao::g_history.load(std::memory_order_relaxed);
  bool ss_history_first_use = false;
  // CORTAO traces more samples per pixel below native render scale, where its noise
  // shows most (see ssgi::CortaoScaledSampleCount). If the pipeline for the raised
  // count cannot be created, the quality level's own count is used.
  std::uint32_t cortao_samples = 0u;
  if (cortao) {
    const std::uint32_t base_samples =
        std::clamp(xegtao::GetCortaoSampleCount(quality), 1u, ssgi::kCortaoMaxSamples);
    cortao_samples = ssgi::CortaoScaledSampleCount(base_samples, ssgi::FreshUpscalePixelRatio());
    if (!impl.EnsureTracePipelines(game_layout, cortao, vbao, cortao_samples)) {
      if (cortao_samples == base_samples) return false;
      cortao_samples = base_samples;
      if (!impl.EnsureTracePipelines(game_layout, cortao, vbao, cortao_samples)) return false;
    }
  } else if (!impl.EnsureTracePipelines(game_layout, cortao, vbao, 0u)) {
    return false;
  }
  xegtao::g_cortao_samples.store(cortao_samples, std::memory_order_relaxed);

  impl.ReleaseRetired(false);
  const std::size_t slot_index = static_cast<std::size_t>(impl.record_counter % kRingSize);
  auto& slot = impl.slots[slot_index];
  const VkExtent2D depth_extent = {info.depth_width, info.depth_height};
  const VkExtent2D ao_extent = {info.ao_width, info.ao_height};
  if (!slot.valid || slot.depth_extent.width != depth_extent.width
      || slot.depth_extent.height != depth_extent.height
      || slot.ao_extent.width != ao_extent.width || slot.ao_extent.height != ao_extent.height
      || (cortao && !slot.has_cortao) || (ss_history && !slot.ao_transfer)) {
    if (slot.valid) {
      // The old slot may still be read by frames in flight: retire, don't destroy.
      impl.retired.push_back({slot, impl.record_counter});
      slot = {};
    }
    if (!impl.CreateSlot(depth_extent, ao_extent, cortao, ss_history, &slot)) return false;
  }
  if (ss_history) {
    if (!impl.EnsureAoHistoryPipeline(game_layout) || !impl.EnsureRtaoHistory(ao_extent)) {
      ss_history = false;
      xegtao::g_history_error.store(impl.last_error, std::memory_order_relaxed);
    } else {
      ss_history_first_use = !impl.rtao_history.used;
    }
  }

#ifdef DETROIT_RT_POC
  // RTAO: this frame's ray-traced scene slot. Taken even when it cannot be traced yet (nothing built,
  // first frames), so the scene is built at this pass and the SSR pass of the frame reuses it.
  VkDescriptorSet rtao_scene = VK_NULL_HANDLE;
  bool rtao_history_on = false;
  bool rtao_history_first_use = false;
  if (rtao) {
    // The last finished ray-traced scene (the previous frame's: this pass runs on the async compute
    // queue, the scene is built on the graphics queue). Its per-frame block (binding 19, the CORTAO
    // constants' place) is zeroed now and filled when the game submits this command buffer.
    static_assert(rt_poc::kAoParamsBytes <= kBinding19Bytes);
    rt_poc::AoSceneInfo scene;
    const bool traceable = rt_poc::TakeAoScene(
        command_buffer, static_cast<std::byte*>(slot.params_mapped) + kCortaoParamsOffset, &scene);
    if (!impl.EnsureRtaoPipeline(game_layout, scene.set_layout)) return false;
    if (!traceable || scene.set == VK_NULL_HANDLE) {
      return impl.Fail("RTAO: no finished ray-traced scene yet (the game's AO is used)");
    }
    // The history images (set 3 is bound in every RTAO frame, history on or off).
    if (!impl.EnsureRtaoHistory(ao_extent)) return false;
    rtao_scene = scene.set;
    const int history_live = xegtao::g_rtao_history_live.load(std::memory_order_relaxed);
    rtao_history_on = history_live >= 0 ? history_live == 1 : rt_poc::AoHistoryEnabled();
    rtao_history_first_use = !impl.rtao_history.used;
  }
#endif

  // ---- Everything fallible is done; from here on only commands are recorded. ----
  xegtao::Constants constants = info.constants;
  const auto frame_index = static_cast<std::uint32_t>(impl.record_counter % 64u);
  constants.quality[3] = static_cast<float>(frame_index);
  if (cortao || vbao || rtao) {
    // CORTAO, GT-VBAO and RTAO are physically based: Strength 100% is a power of 1, not XeGTAO's 2.2.
    constants.gtao[2] = xegtao::kCortaoFinalPower
                        * std::clamp(xegtao::g_strength.load(std::memory_order_relaxed), 0.f, 3.f);
  }
#ifdef DETROIT_RT_POC
  if (rtao) {
    // Rays per pixel (Low 1, Medium 2, High 3, Ultra 4; RtPocAoRays overrides; RTAO test 2: Ultra's 8 rays,
    // each traced twice, cost ~20 ms in the hallway) and the near distances (m) for static scenery and for
    // moving objects (a frame behind).
    // With the RTAO history (Dec 2) one ray per pixel at every level, as Microsoft's and Kickstart RT's RTAO;
    // the history averages the noise over frames.
    constexpr std::array<float, 4u> kRays = {1.f, 2.f, 3.f, 4.f};
    const int live_rays = std::clamp(xegtao::g_rtao_rays_live.load(std::memory_order_relaxed), 0, 16);
    const int override_rays = live_rays > 0 ? live_rays : rt_poc::AoRaysOverride();
    constants.quality[0] = override_rays > 0 ? static_cast<float>(override_rays)
                           : rtao_history_on ? 1.f
                                             : kRays[static_cast<std::size_t>(quality)];
    constants.quality[1] = rt_poc::AoNearIgnore();
    constants.split[2] = rt_poc::AoMovingNearIgnore();
    constants.split[3] = static_cast<float>(std::clamp(xegtao::g_rtao_test_mask.load(std::memory_order_relaxed), 0, 3));
    // The runtime's words of RtaoFrame's history (bytes 116-127; rt_poc writes 0-115 at the submit): the
    // history images hold the previous AO frame's output, the history is on, most frames accumulated.
    const std::array<std::uint32_t, 3u> history_words = {
        rtao_history_on && rtao_history_was_ready && impl.rtao_history.used ? 1u : 0u,
        rtao_history_on ? 1u : 0u, rt_poc::AoHistoryFrames()};
    std::memcpy(static_cast<std::byte*>(slot.params_mapped) + kCortaoParamsOffset + 116u, history_words.data(),
                sizeof(history_words));
    // The ray probe (RtaoFrame.probe, bytes 128-143; test builds): on, the AO pixel, this record's block. Always
    // written, so an earlier AO method's words there (the Temporal Filter's step) never read as a probe.
    std::array<std::uint32_t, 4u> probe_words = {};
#ifdef DETROIT_TEST_TOOLS
    const float probe_x = xegtao::g_rtao_probe_x.load(std::memory_order_relaxed);
    const float probe_y = xegtao::g_rtao_probe_y.load(std::memory_order_relaxed);
    if (probe_x >= 0.f && probe_y >= 0.f && ao_extent.width != 0u && ao_extent.height != 0u) {
      probe_words = {1u,
                     std::min(static_cast<std::uint32_t>(probe_x * static_cast<float>(ao_extent.width)),
                              ao_extent.width - 1u),
                     std::min(static_cast<std::uint32_t>(probe_y * static_cast<float>(ao_extent.height)),
                              ao_extent.height - 1u),
                     static_cast<std::uint32_t>(impl.record_counter % kRtaoStatsBlocks)};
    }
#endif
    static_assert(128u + sizeof(probe_words) <= kBinding19Bytes);
    std::memcpy(static_cast<std::byte*>(slot.params_mapped) + kCortaoParamsOffset + 128u, probe_words.data(),
                sizeof(probe_words));
    // RTAO options (RtaoFrame.options, bytes 144-159; Dec 5 2026): x = skip back-facing triangles (default 1; test
    // word "aoback"). Always written (0 = hits on either side occlude, the rule before). y = leave out remembered objects
    // (default 1; xegtao::g_rtao_ghosts 0, test word "aoghosts").
    const std::array<std::uint32_t, 4u> option_words = {
        xegtao::g_rtao_back_faces.load(std::memory_order_relaxed) == 1 ? 1u : 0u,
        xegtao::g_rtao_ghosts.load(std::memory_order_relaxed) == 0 ? 1u : 0u,
        xegtao::g_rtao_screen_check.load(std::memory_order_relaxed) == 1 ? 1u : 0u, 0u};  // z: hidden-hit check
    static_assert(144u + sizeof(option_words) <= kBinding19Bytes);
    std::memcpy(static_cast<std::byte*>(slot.params_mapped) + kCortaoParamsOffset + 144u, option_words.data(),
                sizeof(option_words));
    impl.CollectRtaoStats(impl.record_counter);
  }
#endif
  std::memcpy(slot.params_mapped, &constants, sizeof(constants));
  if (cortao) {
    const auto cortao_constants = BuildCortaoConstants(constants, frame_index);
    std::memcpy(static_cast<std::byte*>(slot.params_mapped) + kCortaoParamsOffset,
                &cortao_constants, sizeof(cortao_constants));
  }
  if (ss_history) {
    // AO Temporal Filter: the camera step (detroit_ao_history AoStep at binding 19 + kAoStepOffset) and whether the
    // history images hold the previous AO frame (the record just before this one ran the filter, same images).
    const bool usable = info.camera_step_valid && rtao_history_was_ready && impl.rtao_history.used;
    const std::array<std::uint32_t, 4u> step_info = {usable ? 1u : 0u, 0u, 1u, xegtao::kHistoryMaxFrames};
    auto* step = static_cast<std::byte*>(slot.params_mapped) + kCortaoParamsOffset + kAoStepOffset;
    std::memcpy(step, info.camera_step.data(), sizeof(float) * 12u);
    std::memcpy(step + 48, step_info.data(), sizeof(step_info));
    (usable ? xegtao::g_history_runs : xegtao::g_history_restarts).fetch_add(1u, std::memory_order_relaxed);
    impl.CollectRtaoStats(impl.record_counter);
  }
  ++impl.record_counter;

  // GPU time of this slot's previous trace + resolve (read without waiting).
  const bool timing = slot.query_pool != VK_NULL_HANDLE;
  if (timing && slot.trace_timed && slot.resolve_timed) {
    std::array<std::uint64_t, 4u> timestamps = {};
    if (proc.get_query_pool_results(
            impl.device, slot.query_pool, 0u, 4u, sizeof(timestamps), timestamps.data(),
            sizeof(std::uint64_t), VK_QUERY_RESULT_64_BIT)
            == VK_SUCCESS
        && timestamps[1u] > timestamps[0u] && timestamps[3u] > timestamps[2u]) {
      const double ms =
          static_cast<double>((timestamps[1u] - timestamps[0u]) + (timestamps[3u] - timestamps[2u]))
          * impl.timestamp_period_ns * 1e-6;
      if (ms < 100.0) {
        const float previous = xegtao::g_gpu_time_ms.load(std::memory_order_relaxed);
        xegtao::g_gpu_time_ms.store(
            previous > 0.f ? previous * 0.9f + static_cast<float>(ms) * 0.1f
                           : static_cast<float>(ms),
            std::memory_order_relaxed);
      }
    }
  }
  slot.trace_timed = false;
  slot.resolve_timed = false;
  if (timing) proc.cmd_reset_query_pool(command_buffer, slot.query_pool, 0u, 4u);

  // All private images are rewritten in full: discard their old contents, and
  // wait for any earlier compute reads of them (previous frames' denoise).
  std::array<VkImageMemoryBarrier, 4u> acquire = {{
      {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
       VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
       VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
       VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
       VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, slot.depth.image,
       {VK_IMAGE_ASPECT_COLOR_BIT, 0u, kDepthMips, 0u, 1u}},
      {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
       VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
       VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
       VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
       VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, slot.ao.image,
       {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u}},
      {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
       VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
       VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
       VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
       VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, slot.edges.image,
       {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u}},
  }};
  std::uint32_t acquire_count = 3u;
  if (cortao) {
    acquire[acquire_count++] = {
        VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
        VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, slot.packed.image,
        {VK_IMAGE_ASPECT_COLOR_BIT, 0u, kPackedMips, 0u, 1u}};
  }
  const VkMemoryBarrier pass_barrier = {
      VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT,
      VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
  proc.cmd_pipeline_barrier(
      command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
      0u, 0u, nullptr, 0u, nullptr, acquire_count, acquire.data());
  if (timing) {
    proc.cmd_write_timestamp(
        command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, slot.query_pool, 0u);
  }
  const auto groups = [](std::uint32_t size, std::uint32_t tile) { return (size + tile - 1u) / tile; };

  // Depth MIPs <- the game's depth (read through the HBAO's still-bound set 0).
  proc.cmd_bind_pipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, impl.prefilter_pipeline);
  proc.cmd_bind_descriptor_sets(
      command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, impl.trace_layout.layout, 1u, 1u,
      &slot.set, 0u, nullptr);
  proc.cmd_dispatch(
      command_buffer, groups(info.depth_width, kPrefilterTile),
      groups(info.depth_height, kPrefilterTile), 1u);
  proc.cmd_pipeline_barrier(
      command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
      0u, 1u, &pass_barrier, 0u, nullptr, 0u, nullptr);

  if (cortao) {
    // CORTAO prepass (packed linear depth + normal chain), then its main pass. Both
    // run at the AO resolution; the main pass writes the same visibility and edge
    // images the XeGTAO main pass does, so the denoise below is shared.
    proc.cmd_bind_pipeline(
        command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, impl.cortao_prepass_pipeline);
    proc.cmd_dispatch(
        command_buffer, groups(info.ao_width, kGroupSize), groups(info.ao_height, kGroupSize), 1u);
    proc.cmd_pipeline_barrier(
        command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0u, 1u, &pass_barrier, 0u, nullptr, 0u, nullptr);
    proc.cmd_bind_pipeline(
        command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE,
        impl.cortao_main_pipelines[cortao_samples]);
    proc.cmd_dispatch(
        command_buffer, groups(info.ao_width, kCortaoGroupSize),
        groups(info.ao_height, kCortaoGroupSize), 1u);
  } else if (rtao) {
#ifdef DETROIT_RT_POC
    // RTAO main pass (same set-1 bindings and outputs as GT-VBAO). The scene's top level was built on the
    // graphics queue last frame (ordered before this compute work by the game's semaphore; the barrier
    // also covers a scene built on this queue).
    const VkMemoryBarrier as_barrier = {
        VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
        VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_SHADER_READ_BIT};
    proc.cmd_pipeline_barrier(
        command_buffer, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0u, 1u, &as_barrier, 0u, nullptr, 0u, nullptr);
    // RTAO history (Dec 2): the last AO pass's history writes (earlier on this queue) -> this pass; the
    // images' first use moves them out of UNDEFINED (their contents are never read before written: the
    // history counts as empty then).
    auto& history = impl.rtao_history;
    {
      const VkMemoryBarrier history_barrier = {
          VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT,
          VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
      std::array<VkImageMemoryBarrier, 3u> first_use = {};
      const std::array<VkImage, 3u> images = {history.raw.image, history.cache[0].image, history.cache[1].image};
      for (std::size_t i = 0u; i < images.size(); ++i) {
        first_use[i] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0u,
                        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                        VK_IMAGE_LAYOUT_GENERAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, images[i],
                        {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u}};
      }
      proc.cmd_pipeline_barrier(
          command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0u, 1u,
          &history_barrier, 0u, nullptr, rtao_history_first_use ? static_cast<std::uint32_t>(first_use.size()) : 0u,
          first_use.data());
      history.used = true;
    }
    proc.cmd_bind_pipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, impl.rtao_pipeline);
    const std::array<VkDescriptorSet, 3u> sets = {slot.set, rtao_scene, history.sets[impl.rtao_history_parity]};
    proc.cmd_bind_descriptor_sets(
        command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, impl.rtao_layout, 1u,
        static_cast<std::uint32_t>(sets.size()), sets.data(), 0u, nullptr);
    proc.cmd_dispatch(
        command_buffer, groups(info.ao_width, kGroupSize), groups(info.ao_height, kGroupSize), 1u);
    if (rtao_history_on) {
      // The raw visibility -> the history pass, which writes the AO (and the next frame's history).
      proc.cmd_pipeline_barrier(
          command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
          0u, 1u, &pass_barrier, 0u, nullptr, 0u, nullptr);
      proc.cmd_bind_pipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, impl.rtao_history_pipeline);
      proc.cmd_dispatch(
          command_buffer, groups(info.ao_width, kGroupSize), groups(info.ao_height, kGroupSize), 1u);
      impl.rtao_history_parity ^= 1u;
      impl.rtao_history_ready = true;
    }
#endif
  } else {
    // XeGTAO or GT-VBAO main pass at the AO resolution (same bindings and outputs).
    proc.cmd_bind_pipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                           vbao ? impl.vbao_pipeline : impl.main_pipeline);
    proc.cmd_dispatch(
        command_buffer, groups(info.ao_width, kGroupSize), groups(info.ao_height, kGroupSize), 1u);
  }

  if (ss_history) {
    // AO Temporal Filter (Dec 2 2026 evening): the main pass's AO is copied to the history's raw image (the filter
    // reads a 9x9 neighbourhood of it, so it cannot read and write one image), then the filter writes the slot's AO
    // image (which the denoise reads) and the next frame's history.
    auto& history = impl.rtao_history;
    std::array<VkImageMemoryBarrier, 4u> before = {};
    std::uint32_t before_count = 0u;
    before[before_count++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT,
                              VK_ACCESS_TRANSFER_READ_BIT, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
                              VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, slot.ao.image,
                              {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u}};
    if (ss_history_first_use) {
      // First use: out of UNDEFINED (never read before written: the history counts as empty then).
      for (const VkImage image : {history.raw.image, history.cache[0].image, history.cache[1].image}) {
        before[before_count++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0u,
                                  VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT
                                      | VK_ACCESS_SHADER_WRITE_BIT,
                                  VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, VK_QUEUE_FAMILY_IGNORED,
                                  VK_QUEUE_FAMILY_IGNORED, image, {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u}};
      }
      history.used = true;
    } else {
      // The last filter pass read the raw image (earlier on this queue) -> this copy writes it.
      before[before_count++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_READ_BIT,
                                VK_ACCESS_TRANSFER_WRITE_BIT, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
                                VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, history.raw.image,
                                {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u}};
    }
    proc.cmd_pipeline_barrier(
        command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0u, 0u, nullptr, 0u, nullptr,
        before_count, before.data());
    const VkImageCopy region = {{VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u}, {0, 0, 0},
                                {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u}, {0, 0, 0},
                                {info.ao_width, info.ao_height, 1u}};
    proc.cmd_copy_image(command_buffer, slot.ao.image, VK_IMAGE_LAYOUT_GENERAL, history.raw.image,
                        VK_IMAGE_LAYOUT_GENERAL, 1u, &region);
    // The copy (raw written, the slot's AO read) and the last filter pass's history writes -> the filter.
    const VkMemoryBarrier filter_barrier = {
        VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
    proc.cmd_pipeline_barrier(
        command_buffer, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0u, 1u, &filter_barrier, 0u, nullptr, 0u, nullptr);
    proc.cmd_bind_pipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, impl.ao_history_pipeline);
    const std::array<VkDescriptorSet, 2u> sets = {slot.set, history.sets[impl.rtao_history_parity]};
    proc.cmd_bind_descriptor_sets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, impl.ao_history_layout, 1u,
                                  static_cast<std::uint32_t>(sets.size()), sets.data(), 0u, nullptr);
    proc.cmd_dispatch(
        command_buffer, groups(info.ao_width, kGroupSize), groups(info.ao_height, kGroupSize), 1u);
    impl.rtao_history_parity ^= 1u;
    impl.rtao_history_ready = true;
  }

  if (timing) {
    proc.cmd_write_timestamp(
        command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, slot.query_pool, 1u);
    slot.trace_timed = true;
  }
  impl.pending = {command_buffer, slot_index, ao_extent, true};
  return true;
}

bool XegtaoRuntime::RecordResolve(
    VkCommandBuffer command_buffer,
    const XegtaoGameLayout& game_layout,
    std::uint32_t ao_width,
    std::uint32_t ao_height) {
  auto& impl = *impl_;
  const std::lock_guard lock(impl.mutex);
  const auto& proc = impl.procedures;
  if (!impl.available || command_buffer == VK_NULL_HANDLE) {
    return impl.Fail("XeGTAO runtime unavailable");
  }
  const auto pending = impl.pending;
  if (!pending.valid || pending.command_buffer != command_buffer) {
    return impl.Fail("no XeGTAO trace recorded in this command buffer");
  }
  if (pending.ao_extent.width != ao_width || pending.ao_extent.height != ao_height) {
    return impl.Fail("the game's AO output size differs from the traced size");
  }
  auto& slot = impl.slots[pending.slot_index];
  if (!slot.valid) return impl.Fail("the XeGTAO slot was replaced before its resolve");
  if (!impl.EnsureResolvePipeline(game_layout)) return false;

  // ---- Everything fallible is done; from here on only commands are recorded. ----
  impl.pending = {};
  const bool timing = slot.query_pool != VK_NULL_HANDLE && slot.trace_timed;
  if (timing) {
    proc.cmd_write_timestamp(
        command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, slot.query_pool, 2u);
  }
  // The main pass's writes (and the game's own work since) -> denoise reads.
  const VkMemoryBarrier pass_barrier = {
      VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT,
      VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
  proc.cmd_pipeline_barrier(
      command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
      0u, 1u, &pass_barrier, 0u, nullptr, 0u, nullptr);
  // Writes the game's OutOcclusion through the blur's still-bound set 0.
  proc.cmd_bind_pipeline(
      command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, impl.denoise_pipeline);
  proc.cmd_bind_descriptor_sets(
      command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, impl.resolve_layout.layout, 1u, 1u,
      &slot.set, 0u, nullptr);
  proc.cmd_dispatch(
      command_buffer, (ao_width + kGroupSize - 1u) / kGroupSize,
      (ao_height + kGroupSize - 1u) / kGroupSize, 1u);
  if (timing) {
    proc.cmd_write_timestamp(
        command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, slot.query_pool, 3u);
    slot.resolve_timed = true;
  }
  return true;
}

const char* XegtaoRuntime::LastError() const noexcept { return impl_->last_error; }

void XegtaoRuntime::Shutdown() noexcept {
  auto& impl = *impl_;
  if (!impl.available) return;
  impl.available = false;
  impl.DestroyAll();
}

}  // namespace renodx::games::detroitbecomehuman::dlss
