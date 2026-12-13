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
#include "gpu_crash.hpp"  // test builds' GPU crash marks (Dec 13 2026: DGI's AO passes on the compute queue)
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

#include "xegtao_runtime_parts/impl_procedures.inl"
#include "xegtao_runtime_parts/impl_images_slots.inl"
#include "xegtao_runtime_parts/impl_pipelines.inl"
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

#include "xegtao_runtime_parts/record_trace.inl"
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
  const gpu_crash::Scope crash_mark(command_buffer, gpu_crash::Pass::kAoResolve);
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
