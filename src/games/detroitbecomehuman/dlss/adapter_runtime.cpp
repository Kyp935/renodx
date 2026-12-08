/*
 * SPDX-License-Identifier: MIT
 */

#include "adapter_runtime.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <mutex>
#include <span>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include "adapter_shaders.hpp"
#include "contact_dispatch.hpp"
#include "contact_state.hpp"
#include "pipeline_disk_cache.hpp"  // saved cache for our own pipelines (Dec 7 2026)
#include "cortao_tables.hpp"
#include "ssgi_state.hpp"
#include "sssr_state.hpp"
#include "utils/dlss/vulkan_barriers.hpp"
#ifdef DETROIT_RT_POC
#include "rt_poc.hpp"
#endif
#include "albedo_probe.hpp"  // Material Colors (all builds since the Dec 2 2026 merge)
#include "glass_copy.hpp"    // Shadows Before Glass (Dec 3 2026)
#include "gpu_crash.hpp"  // GPU crash reporter marks (Dec 5 2026, test build only)
#include "test_tools.hpp"    // kTestLogs (Dec 3 2026)
#include "bug_watch.hpp"     // shadow watch (Dec 7 2026, test build only)

namespace renodx::games::detroitbecomehuman::dlss {
namespace {

constexpr VkFormat kNativeCurrentColorFormat = VK_FORMAT_E5B9G9R9_UFLOAT_PACK32;
constexpr VkFormat kNativeMotionVectorFormat = VK_FORMAT_R16G16_SFLOAT;
constexpr VkFormat kNativeDepthFormat = VK_FORMAT_D32_SFLOAT_S8_UINT;
constexpr VkFormat kNativeOutputFormat = VK_FORMAT_R32_UINT;
constexpr VkFormat kAdaptedColorFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
constexpr VkFormat kSsgiScalarFormat = VK_FORMAT_R32_SFLOAT;
// SSGI GPU timestamps: before the passes, then after the prefilter, the CORTAO prepass, the trace, the temporal pass,
// SVGF and the composite (Dec 5 2026; the per-pass log line is test build only).
constexpr std::uint32_t kSsgiTimestamps = 7u;
constexpr VkFormat kSsgiPackedFormat = VK_FORMAT_R32_UINT;  // CORTAO packed depth + normal
constexpr VkDeviceSize kSsgiConstantsBufferSize = 256u;
constexpr VkDeviceSize kContactConstantsBufferSize = 2048u;
#ifdef DETROIT_RT_POC
// RT sun shadows (Dec 2): detroit_rt_sun_shadow's RtShadowFrame (the scene step written at the submit by rt_poc,
// then the pass's own words) after the contact constants.
constexpr VkDeviceSize kContactRtFrameOffset = 1024u;
constexpr VkDeviceSize kContactRtFrameBytes = 128u;
static_assert(kContactRtFrameOffset + kContactRtFrameBytes <= kContactConstantsBufferSize);
#endif
static_assert(sizeof(contact::Constants) <= kContactConstantsBufferSize);
constexpr std::uint32_t kMaximumScratchBundlesHardLimit = 8u;

template <typename Handle>
Handle FromOpaque(std::uint64_t handle) {
  if constexpr (std::is_pointer_v<Handle>) {
    return reinterpret_cast<Handle>(static_cast<std::uintptr_t>(handle));
  } else {
    return static_cast<Handle>(handle);
  }
}

template <typename Handle>
std::uint64_t ToOpaque(Handle handle) {
  if constexpr (std::is_pointer_v<Handle>) {
    return static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(handle));
  } else {
    return static_cast<std::uint64_t>(handle);
  }
}

constexpr AdapterResult Success() {
  return {AdapterStatus::kSuccess, AdapterDetail::kNone, VK_SUCCESS};
}

constexpr AdapterResult Fallback(AdapterDetail detail) {
  return {AdapterStatus::kFallback, detail, VK_SUCCESS};
}

constexpr AdapterResult VulkanError(VkResult result) {
  return {AdapterStatus::kError, AdapterDetail::kVulkanFailure, result};
}

bool IsSampledLayout(VkImageLayout layout) {
  return layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
         || layout == VK_IMAGE_LAYOUT_GENERAL;
}

bool IsDepthReadLayout(VkImageLayout layout) {
  return layout == VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL
         || layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
         || layout == VK_IMAGE_LAYOUT_GENERAL;
}

std::uint32_t DispatchCount(std::uint32_t extent, std::uint32_t group_size) {
  return extent / group_size + (extent % group_size == 0u ? 0u : 1u);
}

VkImageSubresourceRange ColorSubresourceRange() {
  return {
      VK_IMAGE_ASPECT_COLOR_BIT,
      0u,
      1u,
      0u,
      1u,
  };
}

}  // namespace

struct AdapterRuntime::Impl {
  struct Procedures {
    PFN_vkGetPhysicalDeviceFormatProperties get_physical_device_format_properties = nullptr;
    PFN_vkGetPhysicalDeviceProperties get_physical_device_properties = nullptr;
    PFN_vkCreateSampler create_sampler = nullptr;
    PFN_vkDestroySampler destroy_sampler = nullptr;
    PFN_vkCreateDescriptorSetLayout create_descriptor_set_layout = nullptr;
    PFN_vkDestroyDescriptorSetLayout destroy_descriptor_set_layout = nullptr;
    PFN_vkCreatePipelineLayout create_pipeline_layout = nullptr;
    PFN_vkDestroyPipelineLayout destroy_pipeline_layout = nullptr;
    PFN_vkCreateShaderModule create_shader_module = nullptr;
    PFN_vkDestroyShaderModule destroy_shader_module = nullptr;
    PFN_vkCreateComputePipelines create_compute_pipelines = nullptr;
    PFN_vkDestroyPipeline destroy_pipeline = nullptr;
    PFN_vkCreateDescriptorPool create_descriptor_pool = nullptr;
    PFN_vkDestroyDescriptorPool destroy_descriptor_pool = nullptr;
    PFN_vkAllocateDescriptorSets allocate_descriptor_sets = nullptr;
    PFN_vkUpdateDescriptorSets update_descriptor_sets = nullptr;
    PFN_vkCreateImage create_image = nullptr;
    PFN_vkDestroyImage destroy_image = nullptr;
    PFN_vkGetImageMemoryRequirements get_image_memory_requirements = nullptr;
    PFN_vkAllocateMemory allocate_memory = nullptr;
    PFN_vkFreeMemory free_memory = nullptr;
    PFN_vkBindImageMemory bind_image_memory = nullptr;
    PFN_vkCreateImageView create_image_view = nullptr;
    PFN_vkDestroyImageView destroy_image_view = nullptr;
    PFN_vkCmdPipelineBarrier cmd_pipeline_barrier = nullptr;
    PFN_vkCmdBindPipeline cmd_bind_pipeline = nullptr;
    PFN_vkCmdBindDescriptorSets cmd_bind_descriptor_sets = nullptr;
    PFN_vkCmdPushConstants cmd_push_constants = nullptr;
    PFN_vkCmdDispatch cmd_dispatch = nullptr;
    PFN_vkCreateEvent create_event = nullptr;
    PFN_vkDestroyEvent destroy_event = nullptr;
    PFN_vkGetEventStatus get_event_status = nullptr;
    PFN_vkResetEvent reset_event = nullptr;
    PFN_vkCmdSetEvent cmd_set_event = nullptr;
    PFN_vkDeviceWaitIdle device_wait_idle = nullptr;
  } procedures;

  struct ImageAllocation {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkExtent2D extent = {};
    renodx::utils::dlss::vulkan::TrackedImageState state = {};
  };

  struct PackConstants {
    float sharpening = 0.f;
    float normalization = 1.f;
  };
  static_assert(sizeof(PackConstants) == adapter_shaders::kPackPushConstantSize);

  // Detroit SSGI per-command-buffer resources (created on first use).
  struct MipChain {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    std::array<VkImageView, adapter_shaders::SsgiBindings::kDepthMipCount> mip_views = {};
    VkImageView view = VK_NULL_HANDLE;  // all levels
    std::uint32_t mip_count = 0u;
  };

  // CORTAO's packed depth + normal chain (GI Method 2), created on first use.
  struct PackedChain {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    std::array<VkImageView, adapter_shaders::SsgiBindings::kPackedMipCount> mip_views = {};
    VkImageView view = VK_NULL_HANDLE;  // all levels
  };

  struct SsgiResources {
    VkExtent2D extent = {};
    VkExtent2D gi_extent = {};  // GI trace resolution: extent, or half per axis
    MipChain depth;  // viewspace depth, r32f
    MipChain color;  // box-filtered HDR color, rgba16f
    ImageAllocation gi;
    ImageAllocation edges;
    // 1x1 R32_UINT bound in place of the captured game normals when there are
    // none; the shaders never read it then (constants method.z = 0).
    ImageAllocation normal_fallback;
    PackedChain packed;  // only while GI Method 2 is selected
    // SVGF GI denoiser ping-pong images at the GI resolution (see detroit_ssgi_svgf):
    // [0] = A, [1] = B (the final output after its four iterations).
    std::array<ImageAllocation, 2u> svgf_color = {};     // rgba16f: GI rgb, visibility
    std::array<ImageAllocation, 2u> svgf_variance = {};  // r32f
    // The wet-surface mask for DLSS / FSR (item 5, Dec 2 2026 evening; ssgi::g_wet_mask): r32f, render size.
    ImageAllocation wet_mask;
    VkBuffer constants_buffer = VK_NULL_HANDLE;
    VkDeviceMemory constants_memory = VK_NULL_HANDLE;
    void* constants_mapped = nullptr;
    VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
    VkDescriptorSet descriptor_set = VK_NULL_HANDLE;
    // Two timestamps around the SSGI passes; read back the next time this
    // command buffer is recorded (by then its previous submission is done).
    VkQueryPool query_pool = VK_NULL_HANDLE;
    bool timing_pending = false;
    bool ready = false;
    bool failed = false;
    bool cortao_failed = false;  // packed chain could not be created at this size
  };

  // Contact shadows per-command-buffer resources (created on first use).
  struct ContactResources {
    VkExtent2D extent = {};
    ImageAllocation mask;  // r32f shadow mask, 1 = lit
    // 1x1 stand-ins bound when the game's shadow maps / normals are absent
    // (never read then; only kept in GENERAL).
    ImageAllocation float_fallback;  // r32f
    ImageAllocation uint_fallback;   // r32ui
    VkBuffer constants_buffer = VK_NULL_HANDLE;
    VkDeviceMemory constants_memory = VK_NULL_HANDLE;
    void* constants_mapped = nullptr;
    VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
    VkDescriptorSet descriptor_set = VK_NULL_HANDLE;
    // Two timestamps around the passes; read back the next time this command
    // buffer is recorded (by then its previous submission is done).
    VkQueryPool query_pool = VK_NULL_HANDLE;
    bool timing_pending = false;
    bool ready = false;
    bool failed = false;
  };

  struct ScratchBundle {
    VkCommandBuffer command_buffer = VK_NULL_HANDLE;
    ImageAllocation color;
    ImageAllocation dlss_output;
    VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
    VkDescriptorSet prepare_descriptor_set = VK_NULL_HANDLE;
    VkDescriptorSet pack_descriptor_set = VK_NULL_HANDLE;
    VkEvent completion_event = VK_NULL_HANDLE;
    DetroitDlssResource native_motion_vectors = {};
    DetroitDlssResource native_output = {};
    renodx::utils::dlss::vulkan::TrackedImageState native_output_state = {};
    std::uint64_t token = 0u;
    std::uint64_t recording_generation = 1u;
    std::uint64_t prepared_generation = 0u;
    PackConstants pack_constants = {};
    SsgiResources ssgi;
    ContactResources contact;
    bool active = false;
    bool tainted = false;
    bool completion_pending = false;
    bool one_time_submit = false;
  };

  mutable std::mutex mutex;
  bool initialized = false;
  VkInstance instance = VK_NULL_HANDLE;
  VkPhysicalDevice physical_device = VK_NULL_HANDLE;
  VkDevice device = VK_NULL_HANDLE;
  PFN_vkGetInstanceProcAddr get_instance_proc_addr = nullptr;
  PFN_vkGetDeviceProcAddr get_device_proc_addr = nullptr;
  VkPhysicalDeviceMemoryProperties memory_properties = {};
  VkPhysicalDeviceProperties physical_device_properties = {};
  std::uint32_t maximum_scratch_bundles = 0u;
  std::uint64_t next_token = 1u;

  VkSampler sampler = VK_NULL_HANDLE;
  VkDescriptorSetLayout prepare_descriptor_set_layout = VK_NULL_HANDLE;
  VkDescriptorSetLayout pack_descriptor_set_layout = VK_NULL_HANDLE;
  VkPipelineLayout prepare_pipeline_layout = VK_NULL_HANDLE;
  VkPipelineLayout pack_pipeline_layout = VK_NULL_HANDLE;
  VkPipeline prepare_pipeline = VK_NULL_HANDLE;
  VkPipeline pack_pipeline = VK_NULL_HANDLE;

  // Detroit SSGI shared objects. Optional: a failure here only disables SSGI.
  struct SsgiProcedures {
    PFN_vkCreateBuffer create_buffer = nullptr;
    PFN_vkDestroyBuffer destroy_buffer = nullptr;
    PFN_vkGetBufferMemoryRequirements get_buffer_memory_requirements = nullptr;
    PFN_vkBindBufferMemory bind_buffer_memory = nullptr;
    PFN_vkMapMemory map_memory = nullptr;
    PFN_vkUnmapMemory unmap_memory = nullptr;
    // GPU timing (optional; missing only hides the overlay readout).
    PFN_vkCreateQueryPool create_query_pool = nullptr;
    PFN_vkDestroyQueryPool destroy_query_pool = nullptr;
    PFN_vkGetQueryPoolResults get_query_pool_results = nullptr;
    PFN_vkCmdResetQueryPool cmd_reset_query_pool = nullptr;
    PFN_vkCmdWriteTimestamp cmd_write_timestamp = nullptr;
    // RT GI history feedback (research builds, Dec 5 2026; optional: without it "feedback=1" does nothing).
    PFN_vkCmdCopyImage cmd_copy_image = nullptr;
  } ssgi_procedures;
  bool ssgi_available = false;
  bool ssgi_timing_available = false;
  VkSampler ssgi_sampler = VK_NULL_HANDLE;
  // Trilinear sampler for the prefiltered color chain: blending between MIP
  // levels avoids brightness steps (concentric bands) where a GI sample's
  // distance crosses a level boundary.
  VkSampler ssgi_linear_sampler = VK_NULL_HANDLE;
  VkDescriptorSetLayout ssgi_descriptor_set_layout = VK_NULL_HANDLE;
  VkPipelineLayout ssgi_pipeline_layout = VK_NULL_HANDLE;
  VkPipeline ssgi_prefilter_pipeline = VK_NULL_HANDLE;
  VkPipeline ssgi_main_pipeline = VK_NULL_HANDLE;
  VkPipeline ssgi_denoise_pipeline = VK_NULL_HANDLE;
  VkPipeline ssgi_temporal_pipeline = VK_NULL_HANDLE;
  // RT GI import (research builds, Dec 2): replaces the main trace while RT GI runs.
  VkPipeline ssgi_rt_gi_pipeline = VK_NULL_HANDLE;
  // The G-buffer extras (Material Colors: our albedo and lighting-split images): the G-buffer begin count last moved
  // to GENERAL here (GbufferExtras; the record functions are const).
  mutable std::uint64_t gbuffer_extras_serial = 0u;
  // SVGF GI denoiser: one pipeline per a-trous iteration (specialization constant).
  // Optional: if they cannot be created, "GI Denoiser: SVGF" falls back to Standard.
  std::array<VkPipeline, ssgi::kSvgfIterations> ssgi_svgf_pipelines = {};
  bool ssgi_svgf_available = false;
  // GI Method 2 (CORTAO): created the first time it is selected (see EnsureSsgiCortao).
  mutable VkSampler ssgi_border_sampler = VK_NULL_HANDLE;
  mutable VkBuffer ssgi_cortao_table_buffer = VK_NULL_HANDLE;
  mutable VkDeviceMemory ssgi_cortao_table_memory = VK_NULL_HANDLE;
  mutable VkPipeline ssgi_cortao_prepass_pipeline = VK_NULL_HANDLE;
  // Main pipelines by samples per pixel (see EnsureSsgiCortaoMainPipeline).
  mutable std::array<VkPipeline, ssgi::kCortaoSampleSlots> ssgi_cortao_main_pipelines = {};
  mutable bool ssgi_cortao_failed = false;  // sticky: stay on Method 0 for this session

  // Temporal history shared by every command buffer (frames execute in
  // submission order on one queue). Two sets alternate read/write per frame.
  struct SsgiHistory {
    VkExtent2D extent = {};
    std::array<ImageAllocation, 2u> gi = {};
    std::array<ImageAllocation, 2u> depth = {};
    // SVGF luminance moments (mean, mean square, history length, variance), written
    // every frame by the temporal pass (zeros while the SVGF denoiser is off).
    std::array<ImageAllocation, 2u> moments = {};
    std::array<bool, 2u> initialized = {};
    std::uint32_t write_index = 0u;
    bool valid = false;
    std::uint64_t last_tick_ms = 0u;
  };
  mutable SsgiHistory ssgi_history;
  // Shadow flicker filter (research builds, Dec 2 pm; detroit_contact_history): the shadow mask's history, shared
  // by every command buffer like the GI history (value, unused, frames, view z; two alternate read / write).
  struct ContactHistory {
    VkExtent2D extent = {};
    std::array<ImageAllocation, 2u> images = {};
    std::array<bool, 2u> initialized = {};
    std::uint32_t write_index = 0u;
    bool valid = false;
    std::uint64_t last_tick_ms = 0u;
  };
  mutable ContactHistory contact_history;
  VkPipeline contact_history_pipeline = VK_NULL_HANDLE;
  // History images replaced on a resolution change may still be referenced by
  // in-flight frames; they are destroyed only at shutdown.
  struct RetiredSsgiImage {
    ImageAllocation image;
    std::uint64_t retired_at = 0u;  // ssgi_frame_counter when it was replaced
  };
  mutable std::vector<RetiredSsgiImage> ssgi_retired_images;
  // Counts SSGI frames recorded; a retired image is destroyed once this many
  // more frames have been recorded, by which point every frame that could have
  // referenced it has long finished on the GPU.
  mutable std::uint64_t ssgi_frame_counter = 0u;
  static constexpr std::uint64_t kSsgiRetireFrames = 120u;

  // Contact shadows shared objects. Optional: they use the SSGI procedures
  // (buffers, timing), and a failure only disables contact shadows.
  bool contact_available = false;
  VkSampler contact_sampler = VK_NULL_HANDLE;
  VkDescriptorSetLayout contact_descriptor_set_layout = VK_NULL_HANDLE;
  VkPipelineLayout contact_pipeline_layout = VK_NULL_HANDLE;
  VkPipeline contact_clear_pipeline = VK_NULL_HANDLE;
  VkPipeline contact_apply_pipeline = VK_NULL_HANDLE;
  // The shadow pass per Length preset (sample count is a specialization
  // constant), created the first time each preset is used.
  mutable std::array<VkPipeline, contact::kLengthCount> contact_shadow_pipelines = {};
  mutable std::array<bool, contact::kLengthCount> contact_shadow_pipeline_failed = {};
  // Dec 3 2026: the lamp / AO extras' counters (host-visible storage buffer; the apply pass adds to them for 1 pixel in
  // 1024, the 10-second check line logs what was added since the last one). Optional.
  // 0-14 the extras (Dec 3 2026), 15-18 Shadows Before Glass (same day; logged on their own line), 19 the extras again
  // (pixels lit by a lamp the game shadows itself: no contact ray for it).
  // 20-23 the glass show-through (Dec 5 2026; logged on the extras line).
  static constexpr std::size_t kContactExtraStatWords = 24u;
  static constexpr std::size_t kContactGlassAlphaWord = 20u;
  static constexpr std::size_t kContactExtrasLogged = 15u;
  static constexpr std::size_t kContactShadowedLampWord = 19u;
  VkBuffer contact_extra_stats = VK_NULL_HANDLE;
  VkDeviceMemory contact_extra_stats_memory = VK_NULL_HANDLE;
  std::uint32_t* contact_extra_stats_mapped = nullptr;
  mutable std::array<std::uint32_t, kContactExtraStatWords> contact_extra_stats_last = {};
  mutable std::uint32_t contact_extra_frame = 0u;
#ifdef DETROIT_RT_POC
  // RT sun shadows (Dec 2): the trace (set 0 = the contact set, set 1 = the RT scene), created when the scene's
  // layout is first known; the counters (host-visible storage buffer) and their last values read.
  mutable VkPipelineLayout contact_rt_layout = VK_NULL_HANDLE;
  mutable VkDescriptorSetLayout contact_rt_scene_layout = VK_NULL_HANDLE;
  mutable VkPipeline contact_rt_pipeline = VK_NULL_HANDLE;
  mutable bool contact_rt_failed = false;
  VkBuffer contact_rt_stats = VK_NULL_HANDLE;
  VkDeviceMemory contact_rt_stats_memory = VK_NULL_HANDLE;
  std::uint32_t* contact_rt_stats_mapped = nullptr;
  mutable std::array<std::uint32_t, rt_poc::kShadowStatWords> contact_rt_stats_last = {};
  mutable std::uint32_t contact_rt_frame = 0u;
#endif

  std::unordered_map<VkCommandBuffer, ScratchBundle> bundles;
  std::vector<ScratchBundle> idle_bundles;

  template <typename Procedure>
  bool LoadDeviceProcedure(Procedure* procedure, const char* name) {
    *procedure = reinterpret_cast<Procedure>(get_device_proc_addr(device, name));
    return *procedure != nullptr;
  }

  template <typename Procedure>
  bool LoadInstanceProcedure(Procedure* procedure, const char* name) {
    *procedure = reinterpret_cast<Procedure>(get_instance_proc_addr(instance, name));
    return *procedure != nullptr;
  }

  bool LoadProcedures() {
    return LoadInstanceProcedure(
               &procedures.get_physical_device_format_properties,
               "vkGetPhysicalDeviceFormatProperties")
           && LoadInstanceProcedure(
               &procedures.get_physical_device_properties,
               "vkGetPhysicalDeviceProperties")
           && LoadDeviceProcedure(&procedures.create_sampler, "vkCreateSampler")
           && LoadDeviceProcedure(&procedures.destroy_sampler, "vkDestroySampler")
           && LoadDeviceProcedure(
               &procedures.create_descriptor_set_layout,
               "vkCreateDescriptorSetLayout")
           && LoadDeviceProcedure(
               &procedures.destroy_descriptor_set_layout,
               "vkDestroyDescriptorSetLayout")
           && LoadDeviceProcedure(
               &procedures.create_pipeline_layout,
               "vkCreatePipelineLayout")
           && LoadDeviceProcedure(
               &procedures.destroy_pipeline_layout,
               "vkDestroyPipelineLayout")
           && LoadDeviceProcedure(&procedures.create_shader_module, "vkCreateShaderModule")
           && LoadDeviceProcedure(&procedures.destroy_shader_module, "vkDestroyShaderModule")
           && LoadDeviceProcedure(
               &procedures.create_compute_pipelines,
               "vkCreateComputePipelines")
           && LoadDeviceProcedure(&procedures.destroy_pipeline, "vkDestroyPipeline")
           && LoadDeviceProcedure(
               &procedures.create_descriptor_pool,
               "vkCreateDescriptorPool")
           && LoadDeviceProcedure(
               &procedures.destroy_descriptor_pool,
               "vkDestroyDescriptorPool")
           && LoadDeviceProcedure(
               &procedures.allocate_descriptor_sets,
               "vkAllocateDescriptorSets")
           && LoadDeviceProcedure(
               &procedures.update_descriptor_sets,
               "vkUpdateDescriptorSets")
           && LoadDeviceProcedure(&procedures.create_image, "vkCreateImage")
           && LoadDeviceProcedure(&procedures.destroy_image, "vkDestroyImage")
           && LoadDeviceProcedure(
               &procedures.get_image_memory_requirements,
               "vkGetImageMemoryRequirements")
           && LoadDeviceProcedure(&procedures.allocate_memory, "vkAllocateMemory")
           && LoadDeviceProcedure(&procedures.free_memory, "vkFreeMemory")
           && LoadDeviceProcedure(&procedures.bind_image_memory, "vkBindImageMemory")
           && LoadDeviceProcedure(&procedures.create_image_view, "vkCreateImageView")
           && LoadDeviceProcedure(&procedures.destroy_image_view, "vkDestroyImageView")
           && LoadDeviceProcedure(
               &procedures.cmd_pipeline_barrier,
               "vkCmdPipelineBarrier")
           && LoadDeviceProcedure(&procedures.cmd_bind_pipeline, "vkCmdBindPipeline")
           && LoadDeviceProcedure(
               &procedures.cmd_bind_descriptor_sets,
               "vkCmdBindDescriptorSets")
           && LoadDeviceProcedure(
               &procedures.cmd_push_constants,
               "vkCmdPushConstants")
           && LoadDeviceProcedure(&procedures.cmd_dispatch, "vkCmdDispatch")
           && LoadDeviceProcedure(&procedures.create_event, "vkCreateEvent")
           && LoadDeviceProcedure(&procedures.destroy_event, "vkDestroyEvent")
           && LoadDeviceProcedure(&procedures.get_event_status, "vkGetEventStatus")
           && LoadDeviceProcedure(&procedures.reset_event, "vkResetEvent")
           && LoadDeviceProcedure(&procedures.cmd_set_event, "vkCmdSetEvent")
           && LoadDeviceProcedure(&procedures.device_wait_idle, "vkDeviceWaitIdle");
  }

  bool SupportsOptimalFormat(VkFormat format, VkFormatFeatureFlags required) const {
    VkFormatProperties properties = {};
    procedures.get_physical_device_format_properties(
        physical_device,
        format,
        &properties);
    return (properties.optimalTilingFeatures & required) == required;
  }

  bool ValidateFormatSupport() const {
    constexpr VkFormatFeatureFlags kSampled = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
    constexpr VkFormatFeatureFlags kSampledStorage =
        VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT;
    return SupportsOptimalFormat(kNativeCurrentColorFormat, kSampled)
           && SupportsOptimalFormat(kNativeMotionVectorFormat, kSampled)
           && SupportsOptimalFormat(kNativeDepthFormat, kSampled)
           && SupportsOptimalFormat(kNativeOutputFormat, VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT)
           && SupportsOptimalFormat(kAdaptedColorFormat, kSampledStorage);
  }

  AdapterResult CreateComputePipeline(
      std::span<const std::uint32_t> spirv,
      VkPipelineLayout layout,
      VkPipeline* pipeline,
      const VkSpecializationInfo* specialization = nullptr) const {
    if (spirv.empty() || spirv.front() != UINT32_C(0x07230203) || layout == VK_NULL_HANDLE
        || pipeline == nullptr) {
      return Fallback(AdapterDetail::kInvalidArgument);
    }

    const VkShaderModuleCreateInfo module_info = {
        VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        nullptr,
        0u,
        spirv.size_bytes(),
        spirv.data(),
    };
    VkShaderModule shader_module = VK_NULL_HANDLE;
    VkResult result = procedures.create_shader_module(
        device,
        &module_info,
        nullptr,
        &shader_module);
    if (result != VK_SUCCESS) return VulkanError(result);

    const VkPipelineShaderStageCreateInfo stage_info = {
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        nullptr,
        0u,
        VK_SHADER_STAGE_COMPUTE_BIT,
        shader_module,
        "main",
        specialization,
    };
    const VkComputePipelineCreateInfo pipeline_info = {
        VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        nullptr,
        0u,
        stage_info,
        layout,
        VK_NULL_HANDLE,
        0,
    };
    result = procedures.create_compute_pipelines(
        device,
        pipeline_disk_cache::Get(device, get_device_proc_addr),
        1u,
        &pipeline_info,
        nullptr,
        pipeline);
    procedures.destroy_shader_module(device, shader_module, nullptr);
    if (result == VK_SUCCESS) pipeline_disk_cache::NoteCreated(spirv.data(), spirv.size_bytes());
    if (result != VK_SUCCESS) {
      if (*pipeline != VK_NULL_HANDLE) {
        procedures.destroy_pipeline(device, *pipeline, nullptr);
        *pipeline = VK_NULL_HANDLE;
      }
      return VulkanError(result);
    }
    return Success();
  }

  AdapterResult CreateSharedObjects() {
    const VkSamplerCreateInfo sampler_info = {
        VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        nullptr,
        0u,
        // Prepare uses texelFetch, so filtering is irrelevant there. The pack
        // shader uses this sampler only for the explicitly enabled spatial
        // diagnostic path; the regular DLSS path remains an exact texelFetch.
        VK_FILTER_LINEAR,
        VK_FILTER_LINEAR,
        VK_SAMPLER_MIPMAP_MODE_NEAREST,
        VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        0.f,
        VK_FALSE,
        1.f,
        VK_FALSE,
        VK_COMPARE_OP_NEVER,
        0.f,
        0.f,
        VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK,
        VK_FALSE,
    };
    VkResult result = procedures.create_sampler(device, &sampler_info, nullptr, &sampler);
    if (result != VK_SUCCESS) return VulkanError(result);

    const std::array<VkDescriptorSetLayoutBinding, 2u> prepare_bindings = {{
        {
            adapter_shaders::PrepareColorMotionBindings::kCurrentColor,
            VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            1u,
            VK_SHADER_STAGE_COMPUTE_BIT,
            nullptr,
        },
        {
            adapter_shaders::PrepareColorMotionBindings::kOutputColor,
            VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            1u,
            VK_SHADER_STAGE_COMPUTE_BIT,
            nullptr,
        },
    }};
    const VkDescriptorSetLayoutCreateInfo prepare_layout_info = {
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        nullptr,
        0u,
        static_cast<std::uint32_t>(prepare_bindings.size()),
        prepare_bindings.data(),
    };
    result = procedures.create_descriptor_set_layout(
        device,
        &prepare_layout_info,
        nullptr,
        &prepare_descriptor_set_layout);
    if (result != VK_SUCCESS) return VulkanError(result);

    const std::array<VkDescriptorSetLayoutBinding, 2u> pack_bindings = {{
        {
            adapter_shaders::PackColorBindings::kDlssColor,
            VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            1u,
            VK_SHADER_STAGE_COMPUTE_BIT,
            nullptr,
        },
        {
            adapter_shaders::PackColorBindings::kOutputColorPass,
            VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            1u,
            VK_SHADER_STAGE_COMPUTE_BIT,
            nullptr,
        },
    }};
    const VkDescriptorSetLayoutCreateInfo pack_layout_info = {
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        nullptr,
        0u,
        static_cast<std::uint32_t>(pack_bindings.size()),
        pack_bindings.data(),
    };
    result = procedures.create_descriptor_set_layout(
        device,
        &pack_layout_info,
        nullptr,
        &pack_descriptor_set_layout);
    if (result != VK_SUCCESS) return VulkanError(result);

    const VkPipelineLayoutCreateInfo prepare_pipeline_layout_info = {
        VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        nullptr,
        0u,
        1u,
        &prepare_descriptor_set_layout,
        0u,
        nullptr,
    };
    result = procedures.create_pipeline_layout(
        device,
        &prepare_pipeline_layout_info,
        nullptr,
        &prepare_pipeline_layout);
    if (result != VK_SUCCESS) return VulkanError(result);

    const VkPushConstantRange pack_push_constant_range = {
        VK_SHADER_STAGE_COMPUTE_BIT,
        0u,
        adapter_shaders::kPackPushConstantRangeSize,
    };
    const VkPipelineLayoutCreateInfo pack_pipeline_layout_info = {
        VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        nullptr,
        0u,
        1u,
        &pack_descriptor_set_layout,
        1u,
        &pack_push_constant_range,
    };
    result = procedures.create_pipeline_layout(
        device,
        &pack_pipeline_layout_info,
        nullptr,
        &pack_pipeline_layout);
    if (result != VK_SUCCESS) return VulkanError(result);

    auto pipeline_result = CreateComputePipeline(
        adapter_shaders::GetPrepareColorMotionSpirv(),
        prepare_pipeline_layout,
        &prepare_pipeline);
    if (!pipeline_result.Succeeded()) return pipeline_result;
    return CreateComputePipeline(
        adapter_shaders::GetPackColorSpirv(),
        pack_pipeline_layout,
        &pack_pipeline);
  }

  void DestroyImage(ImageAllocation* allocation) const {
    if (allocation == nullptr) return;
    if (allocation->view != VK_NULL_HANDLE) {
      procedures.destroy_image_view(device, allocation->view, nullptr);
    }
    if (allocation->image != VK_NULL_HANDLE) {
      procedures.destroy_image(device, allocation->image, nullptr);
    }
    if (allocation->memory != VK_NULL_HANDLE) {
      procedures.free_memory(device, allocation->memory, nullptr);
    }
    *allocation = {};
  }

  void DestroyBundle(ScratchBundle* bundle) const {
    if (bundle == nullptr) return;
    if (bundle->completion_event != VK_NULL_HANDLE) {
      procedures.destroy_event(device, bundle->completion_event, nullptr);
    }
    if (bundle->descriptor_pool != VK_NULL_HANDLE) {
      procedures.destroy_descriptor_pool(device, bundle->descriptor_pool, nullptr);
    }
    DestroySsgiResources(&bundle->ssgi);
    DestroyContactResources(&bundle->contact);
    DestroyImage(&bundle->dlss_output);
    DestroyImage(&bundle->color);
    *bundle = {};
  }

  void DestroySharedObjects() {
    for (auto& [command_buffer, bundle] : bundles) {
      (void)command_buffer;
      DestroyBundle(&bundle);
    }
    bundles.clear();
    for (auto& bundle : idle_bundles) {
      DestroyBundle(&bundle);
    }
    idle_bundles.clear();
    DestroyContactObjects();
    DestroySsgiObjects();
    if (pack_pipeline != VK_NULL_HANDLE) {
      procedures.destroy_pipeline(device, pack_pipeline, nullptr);
      pack_pipeline = VK_NULL_HANDLE;
    }
    if (prepare_pipeline != VK_NULL_HANDLE) {
      procedures.destroy_pipeline(device, prepare_pipeline, nullptr);
      prepare_pipeline = VK_NULL_HANDLE;
    }
    if (pack_pipeline_layout != VK_NULL_HANDLE) {
      procedures.destroy_pipeline_layout(device, pack_pipeline_layout, nullptr);
      pack_pipeline_layout = VK_NULL_HANDLE;
    }
    if (prepare_pipeline_layout != VK_NULL_HANDLE) {
      procedures.destroy_pipeline_layout(device, prepare_pipeline_layout, nullptr);
      prepare_pipeline_layout = VK_NULL_HANDLE;
    }
    if (pack_descriptor_set_layout != VK_NULL_HANDLE) {
      procedures.destroy_descriptor_set_layout(
          device,
          pack_descriptor_set_layout,
          nullptr);
      pack_descriptor_set_layout = VK_NULL_HANDLE;
    }
    if (prepare_descriptor_set_layout != VK_NULL_HANDLE) {
      procedures.destroy_descriptor_set_layout(
          device,
          prepare_descriptor_set_layout,
          nullptr);
      prepare_descriptor_set_layout = VK_NULL_HANDLE;
    }
    if (sampler != VK_NULL_HANDLE) {
      procedures.destroy_sampler(device, sampler, nullptr);
      sampler = VK_NULL_HANDLE;
    }
  }

  std::uint32_t FindMemoryType(
      std::uint32_t memory_type_bits,
      VkMemoryPropertyFlags required_flags) const {
    for (std::uint32_t index = 0u; index < memory_properties.memoryTypeCount; ++index) {
      const bool allowed = (memory_type_bits & (UINT32_C(1) << index)) != 0u;
      const auto flags = memory_properties.memoryTypes[index].propertyFlags;
      if (allowed && (flags & required_flags) == required_flags) return index;
    }
    return std::numeric_limits<std::uint32_t>::max();
  }

  AdapterResult CreateImage(
      VkFormat format,
      VkExtent2D extent,
      ImageAllocation* allocation,
      VkImageUsageFlags extra_usage = 0u) const {
    if (allocation == nullptr || extent.width == 0u || extent.height == 0u) {
      return Fallback(AdapterDetail::kInvalidArgument);
    }

    ImageAllocation created = {};
    created.format = format;
    created.extent = extent;
    const VkImageCreateInfo image_info = {
        VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        nullptr,
        0u,
        VK_IMAGE_TYPE_2D,
        format,
        {extent.width, extent.height, 1u},
        1u,
        1u,
        VK_SAMPLE_COUNT_1_BIT,
        VK_IMAGE_TILING_OPTIMAL,
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT
            | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | extra_usage,
        VK_SHARING_MODE_EXCLUSIVE,
        0u,
        nullptr,
        VK_IMAGE_LAYOUT_UNDEFINED,
    };
    VkResult result = procedures.create_image(device, &image_info, nullptr, &created.image);
    if (result != VK_SUCCESS) return VulkanError(result);

    VkMemoryRequirements memory_requirements = {};
    procedures.get_image_memory_requirements(
        device,
        created.image,
        &memory_requirements);
    const auto memory_type = FindMemoryType(
        memory_requirements.memoryTypeBits,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (memory_type == std::numeric_limits<std::uint32_t>::max()) {
      DestroyImage(&created);
      return Fallback(AdapterDetail::kUnsupportedFormat);
    }

    const VkMemoryAllocateInfo memory_info = {
        VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        nullptr,
        memory_requirements.size,
        memory_type,
    };
    result = procedures.allocate_memory(device, &memory_info, nullptr, &created.memory);
    if (result != VK_SUCCESS) {
      DestroyImage(&created);
      return VulkanError(result);
    }
    result = procedures.bind_image_memory(device, created.image, created.memory, 0u);
    if (result != VK_SUCCESS) {
      DestroyImage(&created);
      return VulkanError(result);
    }

    const VkImageViewCreateInfo view_info = {
        VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        nullptr,
        0u,
        created.image,
        VK_IMAGE_VIEW_TYPE_2D,
        format,
        {
            VK_COMPONENT_SWIZZLE_IDENTITY,
            VK_COMPONENT_SWIZZLE_IDENTITY,
            VK_COMPONENT_SWIZZLE_IDENTITY,
            VK_COMPONENT_SWIZZLE_IDENTITY,
        },
        ColorSubresourceRange(),
    };
    result = procedures.create_image_view(device, &view_info, nullptr, &created.view);
    if (result != VK_SUCCESS) {
      DestroyImage(&created);
      return VulkanError(result);
    }

    created.state = {
        .image = created.image,
        .image_view = created.view,
        .range = ColorSubresourceRange(),
        .format = format,
        .usage = image_info.usage,
        .layout = VK_IMAGE_LAYOUT_UNDEFINED,
        .stage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
        .access = 0u,
        .queue_family = VK_QUEUE_FAMILY_IGNORED,
        .contents_valid = false,
    };

    *allocation = created;
    return Success();
  }

  void UpdateStableDescriptors(ScratchBundle* bundle) const {
    const std::array<VkDescriptorImageInfo, 2u> images = {{
        {VK_NULL_HANDLE, bundle->color.view, VK_IMAGE_LAYOUT_GENERAL},
        {
            sampler,
            bundle->dlss_output.view,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        },
    }};
    const std::array<VkWriteDescriptorSet, 2u> writes = {{
        {
            VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            nullptr,
            bundle->prepare_descriptor_set,
            adapter_shaders::PrepareColorMotionBindings::kOutputColor,
            0u,
            1u,
            VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            &images[0u],
            nullptr,
            nullptr,
        },
        {
            VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            nullptr,
            bundle->pack_descriptor_set,
            adapter_shaders::PackColorBindings::kDlssColor,
            0u,
            1u,
            VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            &images[1u],
            nullptr,
            nullptr,
        },
    }};
    procedures.update_descriptor_sets(
        device,
        static_cast<std::uint32_t>(writes.size()),
        writes.data(),
        0u,
        nullptr);
  }

  AdapterResult CreateBundle(
      VkCommandBuffer command_buffer,
      std::uint32_t render_width,
      std::uint32_t render_height,
      std::uint32_t output_width,
      std::uint32_t output_height,
      ScratchBundle* bundle) const {
    if (bundle == nullptr) return Fallback(AdapterDetail::kInvalidArgument);
    ScratchBundle created = {};
    created.command_buffer = command_buffer;
    const VkEventCreateInfo event_info = {
        VK_STRUCTURE_TYPE_EVENT_CREATE_INFO,
        nullptr,
        0u,
    };
    VkResult vk_result = procedures.create_event(
        device, &event_info, nullptr, &created.completion_event);
    if (vk_result != VK_SUCCESS) {
      DestroyBundle(&created);
      return VulkanError(vk_result);
    }
    auto result = CreateImage(
        kAdaptedColorFormat,
        {render_width, render_height},
        &created.color);
    if (!result.Succeeded()) {
      DestroyBundle(&created);
      return result;
    }
    result = CreateImage(
        kAdaptedColorFormat,
        {output_width, output_height},
        &created.dlss_output);
    if (!result.Succeeded()) {
      DestroyBundle(&created);
      return result;
    }

    const std::array<VkDescriptorPoolSize, 2u> pool_sizes = {{
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 2u},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 2u},
    }};
    const VkDescriptorPoolCreateInfo pool_info = {
        VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        nullptr,
        0u,
        2u,
        static_cast<std::uint32_t>(pool_sizes.size()),
        pool_sizes.data(),
    };
    vk_result = procedures.create_descriptor_pool(
        device,
        &pool_info,
        nullptr,
        &created.descriptor_pool);
    if (vk_result != VK_SUCCESS) {
      DestroyBundle(&created);
      return VulkanError(vk_result);
    }

    const std::array<VkDescriptorSetLayout, 2u> layouts = {
        prepare_descriptor_set_layout,
        pack_descriptor_set_layout,
    };
    const VkDescriptorSetAllocateInfo allocate_info = {
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        nullptr,
        created.descriptor_pool,
        static_cast<std::uint32_t>(layouts.size()),
        layouts.data(),
    };
    std::array<VkDescriptorSet, 2u> sets = {};
    vk_result = procedures.allocate_descriptor_sets(device, &allocate_info, sets.data());
    if (vk_result != VK_SUCCESS) {
      DestroyBundle(&created);
      return VulkanError(vk_result);
    }
    created.prepare_descriptor_set = sets[0u];
    created.pack_descriptor_set = sets[1u];
    UpdateStableDescriptors(&created);
    *bundle = created;
    return Success();
  }

  static bool BundleDimensionsMatch(
      const ScratchBundle& bundle,
      const AdapterPrepareInfo& prepare_info) {
    return bundle.color.extent.width == prepare_info.render_width
           && bundle.color.extent.height == prepare_info.render_height
           && bundle.dlss_output.extent.width == prepare_info.output_width
           && bundle.dlss_output.extent.height == prepare_info.output_height;
  }

  static void ResetBundleForDiscardedRecording(
      ScratchBundle* bundle,
      VkCommandBuffer command_buffer) {
    if (bundle == nullptr) return;
    bundle->command_buffer = command_buffer;
    bundle->native_motion_vectors = {};
    bundle->native_output = {};
    bundle->native_output_state = {};
    bundle->token = 0u;
    bundle->recording_generation = 1u;
    bundle->prepared_generation = 0u;
    bundle->pack_constants = {};
    bundle->active = false;
    bundle->tainted = false;
    bundle->completion_pending = false;
    bundle->one_time_submit = false;

    // An explicit command-buffer reset or a signaled one-time completion event
    // invalidates the old recording. Every private image is fully overwritten
    // on its next use, so UNDEFINED safely discards its prior contents without
    // requiring knowledge of a partially recorded NGX layout sequence.
    // SSGI images are transitioned from UNDEFINED every frame (their contents
    // are fully rewritten), so they need no state reset here.
    for (auto* allocation : {&bundle->color, &bundle->dlss_output}) {
      allocation->state.layout = VK_IMAGE_LAYOUT_UNDEFINED;
      allocation->state.stage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
      allocation->state.access = 0u;
      allocation->state.contents_valid = false;
    }
  }

  void RecycleBundle(VkCommandBuffer command_buffer) {
    const auto found = bundles.find(command_buffer);
    if (found == bundles.end()) return;

    ScratchBundle bundle = found->second;
    bundles.erase(found);
    if (bundle.completion_event != VK_NULL_HANDLE
        && procedures.reset_event(device, bundle.completion_event)
               != VK_SUCCESS) {
      DestroyBundle(&bundle);
      return;
    }
    ResetBundleForDiscardedRecording(&bundle, VK_NULL_HANDLE);
    // Initialize reserves maximum_scratch_bundles entries, and mapped + idle
    // can never exceed that limit. This push therefore performs no allocation
    // on a command-buffer reset hot path.
    idle_bundles.push_back(bundle);
  }

  void RecordCompletion(ScratchBundle* bundle) const {
    if (bundle == nullptr || bundle->completion_event == VK_NULL_HANDLE) return;
    procedures.cmd_set_event(
        bundle->command_buffer,
        bundle->completion_event,
        // NGX owns its internal command sequence, so completion must cover
        // every earlier stage before its private resources can be recycled.
        VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
    bundle->completion_pending = true;
  }

  bool ValidateDispatchDimensions(const AdapterPrepareInfo& prepare_info) const {
    if (prepare_info.render_width > physical_device_properties.limits.maxImageDimension2D
        || prepare_info.render_height > physical_device_properties.limits.maxImageDimension2D
        || prepare_info.output_width > physical_device_properties.limits.maxImageDimension2D
        || prepare_info.output_height > physical_device_properties.limits.maxImageDimension2D) {
      return false;
    }
    const auto render_groups_x = DispatchCount(
        prepare_info.render_width,
        adapter_shaders::kWorkgroupSize[0u]);
    const auto render_groups_y = DispatchCount(
        prepare_info.render_height,
        adapter_shaders::kWorkgroupSize[1u]);
    const auto output_groups_x = DispatchCount(
        prepare_info.output_width,
        adapter_shaders::kWorkgroupSize[0u]);
    const auto output_groups_y = DispatchCount(
        prepare_info.output_height,
        adapter_shaders::kWorkgroupSize[1u]);
    return render_groups_x <= physical_device_properties.limits.maxComputeWorkGroupCount[0u]
           && render_groups_y
                  <= physical_device_properties.limits.maxComputeWorkGroupCount[1u]
           && output_groups_x
                  <= physical_device_properties.limits.maxComputeWorkGroupCount[0u]
           && output_groups_y
                  <= physical_device_properties.limits.maxComputeWorkGroupCount[1u];
  }

  bool ValidatePrepareInfo(const AdapterPrepareInfo& prepare_info) const {
    if (prepare_info.command_buffer == VK_NULL_HANDLE || prepare_info.render_width == 0u
        || prepare_info.render_height == 0u || prepare_info.output_width == 0u
        || prepare_info.output_height == 0u) {
      return false;
    }
    const auto& color = prepare_info.current_color;
    const auto& depth = prepare_info.depth;
    const auto& motion = prepare_info.motion_vectors;
    const auto& output = prepare_info.output_color_pass;
    const auto& output_state = prepare_info.output_color_pass_state;
    const VkAccessFlags output_access =
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    const bool exact_output_state =
        output_state.image == FromOpaque<VkImage>(output.image)
        && output_state.image_view == FromOpaque<VkImageView>(output.image_view)
        && output_state.range.aspectMask == VK_IMAGE_ASPECT_COLOR_BIT
        && output_state.range.baseMipLevel == output.mip_level
        && output_state.range.levelCount == 1u
        && output_state.range.baseArrayLayer == output.array_layer
        && output_state.range.layerCount == 1u
        && output_state.format == kNativeOutputFormat
        && (output_state.usage & VK_IMAGE_USAGE_STORAGE_BIT) != 0u
        && output_state.layout == VK_IMAGE_LAYOUT_GENERAL
        && output_state.stage == VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
        && (output_state.access & output_access) != 0u
        && (output_state.access & ~output_access) == 0u
        && output_state.queue_family == VK_QUEUE_FAMILY_IGNORED
        && output_state.contents_valid;
    return color.image != 0u && color.image_view != 0u
           && color.format == kNativeCurrentColorFormat
           && color.width >= prepare_info.render_width
           && color.height >= prepare_info.render_height
           && IsSampledLayout(static_cast<VkImageLayout>(color.layout))
           && depth.image != 0u && depth.image_view != 0u
           && depth.format == kNativeDepthFormat
           && depth.width >= prepare_info.render_width
           && depth.height >= prepare_info.render_height
           && IsDepthReadLayout(static_cast<VkImageLayout>(depth.layout))
           && motion.image != 0u && motion.image_view != 0u
           && motion.format == kNativeMotionVectorFormat
           && motion.width >= prepare_info.render_width
           && motion.height >= prepare_info.render_height
           && IsSampledLayout(static_cast<VkImageLayout>(motion.layout))
           && output.image != 0u && output.image_view != 0u
           && output.format == kNativeOutputFormat
           && output.width >= prepare_info.output_width
           && output.height >= prepare_info.output_height
           && output.layout == VK_IMAGE_LAYOUT_GENERAL
           && exact_output_state
           && std::isfinite(prepare_info.dlaa_sharpening)
           && prepare_info.dlaa_sharpening >= 0.f
           && prepare_info.dlaa_sharpening <= 1.f
           && std::isfinite(prepare_info.dlaa_sharpening_normalization)
           && prepare_info.dlaa_sharpening_normalization >= 1.f
           && ValidateDispatchDimensions(prepare_info);
  }

  void UpdateFrameDescriptors(
      ScratchBundle* bundle,
      const AdapterPrepareInfo& prepare_info) const {
    const std::array<VkDescriptorImageInfo, 2u> images = {{
        {
            sampler,
            FromOpaque<VkImageView>(prepare_info.current_color.image_view),
            static_cast<VkImageLayout>(prepare_info.current_color.layout),
        },
        {
            VK_NULL_HANDLE,
            FromOpaque<VkImageView>(prepare_info.output_color_pass.image_view),
            VK_IMAGE_LAYOUT_GENERAL,
        },
    }};
    const std::array<VkWriteDescriptorSet, 2u> writes = {{
        {
            VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            nullptr,
            bundle->prepare_descriptor_set,
            adapter_shaders::PrepareColorMotionBindings::kCurrentColor,
            0u,
            1u,
            VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            &images[0u],
            nullptr,
            nullptr,
        },
        {
            VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            nullptr,
            bundle->pack_descriptor_set,
            adapter_shaders::PackColorBindings::kOutputColorPass,
            0u,
            1u,
            VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            &images[1u],
            nullptr,
            nullptr,
        },
    }};
    procedures.update_descriptor_sets(
        device,
        static_cast<std::uint32_t>(writes.size()),
        writes.data(),
        0u,
        nullptr);
  }

  void RecordPrepare(
      ScratchBundle* bundle,
      const AdapterPrepareInfo& prepare_info) const {
    const gpu_crash::Scope crash_mark(bundle->command_buffer, gpu_crash::Pass::kAdapterPrepare);
    const std::array before_prepare_plans = {
        renodx::utils::dlss::vulkan::PlanScratchStorageWrite(bundle->color.state),
        renodx::utils::dlss::vulkan::PlanScratchStorageWrite(
            bundle->dlss_output.state),
    };
    const std::array before_prepare = {
        before_prepare_plans[0u].barrier,
        before_prepare_plans[1u].barrier,
    };
    procedures.cmd_pipeline_barrier(
        prepare_info.command_buffer,
        before_prepare_plans[0u].source_stage
            | before_prepare_plans[1u].source_stage,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0u,
        0u,
        nullptr,
        0u,
        nullptr,
        static_cast<std::uint32_t>(before_prepare.size()),
        before_prepare.data());
    for (auto* state : {&bundle->color.state, &bundle->dlss_output.state}) {
      state->layout = VK_IMAGE_LAYOUT_GENERAL;
      state->stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
      state->access = VK_ACCESS_SHADER_WRITE_BIT;
    }

    procedures.cmd_bind_pipeline(
        prepare_info.command_buffer,
        VK_PIPELINE_BIND_POINT_COMPUTE,
        prepare_pipeline);
    procedures.cmd_bind_descriptor_sets(
        prepare_info.command_buffer,
        VK_PIPELINE_BIND_POINT_COMPUTE,
        prepare_pipeline_layout,
        0u,
        1u,
        &bundle->prepare_descriptor_set,
        0u,
        nullptr);
    procedures.cmd_dispatch(
        prepare_info.command_buffer,
        DispatchCount(prepare_info.render_width, adapter_shaders::kWorkgroupSize[0u]),
        DispatchCount(prepare_info.render_height, adapter_shaders::kWorkgroupSize[1u]),
        1u);
    bundle->color.state.contents_valid = true;
    // Detroit SSGI reads and rewrites the prepared color while it is still in
    // GENERAL/compute-write state; the barrier below then hands it to FSR/DLSS.
    RecordSsgi(bundle, prepare_info);
    // Contact shadows darken the result in the same state (after the GI, so
    // its debug views show the mask alone).
    RecordContactShadows(bundle, prepare_info);
#ifdef DETROIT_RT_POC
    // Ray-tracing proof of concept: on a capture frame, this frame's depth as view distance.
    rt_poc::RecordPrepare(
        prepare_info.command_buffer, FromOpaque<VkImageView>(prepare_info.depth.image_view),
        static_cast<VkImageLayout>(prepare_info.depth.layout), prepare_info.render_width,
        prepare_info.render_height);
#endif
    // Prepare does not write the NGX output, but its transition established the
    // exact GENERAL/storage state that Evaluate will consume and overwrite.
    bundle->dlss_output.state.contents_valid = false;

    const auto after_prepare_plan =
        renodx::utils::dlss::vulkan::PlanPreparedColorSampledRead(
            bundle->color.state);
    const std::array after_prepare = {after_prepare_plan.barrier};
    procedures.cmd_pipeline_barrier(
        prepare_info.command_buffer,
        after_prepare_plan.source_stage,
        after_prepare_plan.destination_stage,
        0u,
        0u,
        nullptr,
        0u,
        nullptr,
        static_cast<std::uint32_t>(after_prepare.size()),
        after_prepare.data());
    bundle->color.state.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    bundle->color.state.stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    bundle->color.state.access = VK_ACCESS_SHADER_READ_BIT;
  }

  // ===========================================================================
  // Detroit SSGI
  // ===========================================================================

  AdapterResult CreateSsgiObjects() {
    if (!LoadDeviceProcedure(&ssgi_procedures.create_buffer, "vkCreateBuffer")
        || !LoadDeviceProcedure(&ssgi_procedures.destroy_buffer, "vkDestroyBuffer")
        || !LoadDeviceProcedure(
            &ssgi_procedures.get_buffer_memory_requirements,
            "vkGetBufferMemoryRequirements")
        || !LoadDeviceProcedure(&ssgi_procedures.bind_buffer_memory, "vkBindBufferMemory")
        || !LoadDeviceProcedure(&ssgi_procedures.map_memory, "vkMapMemory")
        || !LoadDeviceProcedure(&ssgi_procedures.unmap_memory, "vkUnmapMemory")) {
      return Fallback(AdapterDetail::kMissingProcedure);
    }
    ssgi_timing_available =
        LoadDeviceProcedure(&ssgi_procedures.create_query_pool, "vkCreateQueryPool")
        && LoadDeviceProcedure(&ssgi_procedures.destroy_query_pool, "vkDestroyQueryPool")
        && LoadDeviceProcedure(&ssgi_procedures.get_query_pool_results, "vkGetQueryPoolResults")
        && LoadDeviceProcedure(&ssgi_procedures.cmd_reset_query_pool, "vkCmdResetQueryPool")
        && LoadDeviceProcedure(&ssgi_procedures.cmd_write_timestamp, "vkCmdWriteTimestamp")
        && physical_device_properties.limits.timestampComputeAndGraphics == VK_TRUE
        && physical_device_properties.limits.timestampPeriod > 0.f;
#ifdef DETROIT_RT_POC
    if (!LoadDeviceProcedure(&ssgi_procedures.cmd_copy_image, "vkCmdCopyImage")) {
      ssgi_procedures.cmd_copy_image = nullptr;
    }
#endif
    constexpr VkFormatFeatureFlags kSampledStorage =
        VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT;
    if (!SupportsOptimalFormat(kSsgiScalarFormat, kSampledStorage)
        || !SupportsOptimalFormat(kAdaptedColorFormat, kSampledStorage)) {
      return Fallback(AdapterDetail::kUnsupportedFormat);
    }

    const VkSamplerCreateInfo sampler_info = {
        VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        nullptr,
        0u,
        VK_FILTER_NEAREST,
        VK_FILTER_NEAREST,
        VK_SAMPLER_MIPMAP_MODE_NEAREST,
        VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        0.f,
        VK_FALSE,
        1.f,
        VK_FALSE,
        VK_COMPARE_OP_NEVER,
        0.f,
        16.f,
        VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK,
        VK_FALSE,
    };
    VkResult result =
        procedures.create_sampler(device, &sampler_info, nullptr, &ssgi_sampler);
    if (result != VK_SUCCESS) return VulkanError(result);
    VkSamplerCreateInfo linear_sampler_info = sampler_info;
    linear_sampler_info.magFilter = VK_FILTER_LINEAR;
    linear_sampler_info.minFilter = VK_FILTER_LINEAR;
    linear_sampler_info.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    result = procedures.create_sampler(
        device, &linear_sampler_info, nullptr, &ssgi_linear_sampler);
    if (result != VK_SUCCESS) return VulkanError(result);

    using Bindings = adapter_shaders::SsgiBindings;
    std::array<VkDescriptorSetLayoutBinding, Bindings::kCount> bindings = {};
    for (std::uint32_t index = 0u; index < Bindings::kCount; ++index) {
      bindings[index] = {index, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u,
                         VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    }
    for (const auto sampled : {Bindings::kNativeDepth, Bindings::kViewZ, Bindings::kSceneColor,
                               Bindings::kWorkingGI, Bindings::kWorkingEdges,
                               Bindings::kMotionVectors, Bindings::kHistoryGI,
                               Bindings::kHistoryDepth, Bindings::kAccumulatedGI,
                               Bindings::kColorMips, Bindings::kGameNormals,
                               Bindings::kMomentsHistory, Bindings::kSvgfSource,
                               Bindings::kSvgfMoments, Bindings::kSvgfColorA,
                               Bindings::kSvgfColorB, Bindings::kSvgfVarianceA,
                               Bindings::kSvgfVarianceB, Bindings::kRtGi, Bindings::kGameAlbedo,
                               Bindings::kGameLighting, Bindings::kGameInfo, Bindings::kGlassLayer}) {
      bindings[sampled].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    }
    bindings[Bindings::kConstants].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    bindings[Bindings::kPackedData].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    bindings[Bindings::kOccluderTable].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    const VkDescriptorSetLayoutCreateInfo layout_info = {
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        nullptr,
        0u,
        static_cast<std::uint32_t>(bindings.size()),
        bindings.data(),
    };
    result = procedures.create_descriptor_set_layout(
        device, &layout_info, nullptr, &ssgi_descriptor_set_layout);
    if (result != VK_SUCCESS) return VulkanError(result);

    const VkPipelineLayoutCreateInfo pipeline_layout_info = {
        VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        nullptr,
        0u,
        1u,
        &ssgi_descriptor_set_layout,
        0u,
        nullptr,
    };
    result = procedures.create_pipeline_layout(
        device, &pipeline_layout_info, nullptr, &ssgi_pipeline_layout);
    if (result != VK_SUCCESS) return VulkanError(result);

    auto pipeline_result = CreateComputePipeline(
        adapter_shaders::GetSsgiPrefilterSpirv(), ssgi_pipeline_layout,
        &ssgi_prefilter_pipeline);
    if (!pipeline_result.Succeeded()) return pipeline_result;
    pipeline_result = CreateComputePipeline(
        adapter_shaders::GetSsgiMainSpirv(), ssgi_pipeline_layout, &ssgi_main_pipeline);
    if (!pipeline_result.Succeeded()) return pipeline_result;
    pipeline_result = CreateComputePipeline(
        adapter_shaders::GetSsgiTemporalSpirv(), ssgi_pipeline_layout,
        &ssgi_temporal_pipeline);
    if (!pipeline_result.Succeeded()) return pipeline_result;
    pipeline_result = CreateComputePipeline(
        adapter_shaders::GetSsgiDenoiseSpirv(), ssgi_pipeline_layout,
        &ssgi_denoise_pipeline);
    if (!pipeline_result.Succeeded()) return pipeline_result;
    // SVGF GI denoiser (optional): spacing 1, 2, 4, 8 via the iteration constant.
    ssgi_svgf_available = true;
    for (std::uint32_t iteration = 0u; iteration < ssgi::kSvgfIterations; ++iteration) {
      const std::int32_t value = static_cast<std::int32_t>(iteration);
      const VkSpecializationMapEntry entry = {0u, 0u, sizeof(value)};
      const VkSpecializationInfo specialization = {1u, &entry, sizeof(value), &value};
      if (!CreateComputePipeline(adapter_shaders::GetSsgiSvgfSpirv(), ssgi_pipeline_layout,
                                 &ssgi_svgf_pipelines[iteration], &specialization)
               .Succeeded()) {
        ssgi_svgf_available = false;
        break;
      }
    }
#ifdef DETROIT_RT_POC
    // RT GI import (Dec 2). Not fatal: without it RT GI does not run.
    if (!CreateComputePipeline(adapter_shaders::GetRtGiImportSpirv(), ssgi_pipeline_layout, &ssgi_rt_gi_pipeline)
             .Succeeded()) {
      ssgi_rt_gi_pipeline = VK_NULL_HANDLE;
    }
#endif
    return Success();
  }

  void DestroySsgiObjects() {
    DestroySsgiHistory();
    DestroyContactHistory();  // (shares the retired list)
    for (auto& retired : ssgi_retired_images) DestroyImage(&retired.image);
    ssgi_retired_images.clear();
    for (auto* pipeline : {&ssgi_prefilter_pipeline, &ssgi_main_pipeline,
                           &ssgi_temporal_pipeline, &ssgi_denoise_pipeline, &ssgi_rt_gi_pipeline}) {
      if (*pipeline != VK_NULL_HANDLE) {
        procedures.destroy_pipeline(device, *pipeline, nullptr);
        *pipeline = VK_NULL_HANDLE;
      }
    }
    for (auto& pipeline : ssgi_svgf_pipelines) {
      if (pipeline != VK_NULL_HANDLE) {
        procedures.destroy_pipeline(device, pipeline, nullptr);
        pipeline = VK_NULL_HANDLE;
      }
    }
    ssgi_svgf_available = false;
    for (auto* pipeline : {&ssgi_cortao_prepass_pipeline}) {
      if (*pipeline != VK_NULL_HANDLE) {
        procedures.destroy_pipeline(device, *pipeline, nullptr);
        *pipeline = VK_NULL_HANDLE;
      }
    }
    for (auto& pipeline : ssgi_cortao_main_pipelines) {
      if (pipeline != VK_NULL_HANDLE) {
        procedures.destroy_pipeline(device, pipeline, nullptr);
        pipeline = VK_NULL_HANDLE;
      }
    }
    if (ssgi_cortao_table_buffer != VK_NULL_HANDLE) {
      ssgi_procedures.destroy_buffer(device, ssgi_cortao_table_buffer, nullptr);
      ssgi_cortao_table_buffer = VK_NULL_HANDLE;
    }
    if (ssgi_cortao_table_memory != VK_NULL_HANDLE) {
      procedures.free_memory(device, ssgi_cortao_table_memory, nullptr);
      ssgi_cortao_table_memory = VK_NULL_HANDLE;
    }
    if (ssgi_border_sampler != VK_NULL_HANDLE) {
      procedures.destroy_sampler(device, ssgi_border_sampler, nullptr);
      ssgi_border_sampler = VK_NULL_HANDLE;
    }
    ssgi_cortao_failed = false;
    if (ssgi_pipeline_layout != VK_NULL_HANDLE) {
      procedures.destroy_pipeline_layout(device, ssgi_pipeline_layout, nullptr);
      ssgi_pipeline_layout = VK_NULL_HANDLE;
    }
    if (ssgi_descriptor_set_layout != VK_NULL_HANDLE) {
      procedures.destroy_descriptor_set_layout(device, ssgi_descriptor_set_layout, nullptr);
      ssgi_descriptor_set_layout = VK_NULL_HANDLE;
    }
    if (ssgi_sampler != VK_NULL_HANDLE) {
      procedures.destroy_sampler(device, ssgi_sampler, nullptr);
      ssgi_sampler = VK_NULL_HANDLE;
    }
    if (ssgi_linear_sampler != VK_NULL_HANDLE) {
      procedures.destroy_sampler(device, ssgi_linear_sampler, nullptr);
      ssgi_linear_sampler = VK_NULL_HANDLE;
    }
    ssgi_available = false;
  }

  void DestroySsgiResources(SsgiResources* resources) const {
    if (resources == nullptr) return;
    if (resources->descriptor_pool != VK_NULL_HANDLE) {
      procedures.destroy_descriptor_pool(device, resources->descriptor_pool, nullptr);
    }
    if (resources->query_pool != VK_NULL_HANDLE
        && ssgi_procedures.destroy_query_pool != nullptr) {
      ssgi_procedures.destroy_query_pool(device, resources->query_pool, nullptr);
    }
    if (resources->constants_mapped != nullptr && ssgi_procedures.unmap_memory != nullptr) {
      ssgi_procedures.unmap_memory(device, resources->constants_memory);
    }
    if (resources->constants_buffer != VK_NULL_HANDLE && ssgi_procedures.destroy_buffer != nullptr) {
      ssgi_procedures.destroy_buffer(device, resources->constants_buffer, nullptr);
    }
    if (resources->constants_memory != VK_NULL_HANDLE) {
      procedures.free_memory(device, resources->constants_memory, nullptr);
    }
    for (auto* chain : {&resources->depth, &resources->color}) {
      for (auto view : chain->mip_views) {
        if (view != VK_NULL_HANDLE) procedures.destroy_image_view(device, view, nullptr);
      }
      if (chain->view != VK_NULL_HANDLE) {
        procedures.destroy_image_view(device, chain->view, nullptr);
      }
      if (chain->image != VK_NULL_HANDLE) procedures.destroy_image(device, chain->image, nullptr);
      if (chain->memory != VK_NULL_HANDLE) procedures.free_memory(device, chain->memory, nullptr);
    }
    DestroyImage(&resources->gi);
    DestroyImage(&resources->edges);
    DestroyImage(&resources->normal_fallback);
    for (auto& image : resources->svgf_color) DestroyImage(&image);
    for (auto& image : resources->svgf_variance) DestroyImage(&image);
    DestroyImage(&resources->wet_mask);
    DestroySsgiPackedChain(&resources->packed);
    const bool failed = resources->failed;
    *resources = {};
    resources->failed = failed;
  }

  AdapterResult CreateSsgiMipChain(VkFormat format, VkExtent2D extent, MipChain* chain) const {
    std::uint32_t mip_count = 1u;
    for (std::uint32_t size = std::max(extent.width, extent.height);
         size > 1u && mip_count < adapter_shaders::SsgiBindings::kDepthMipCount;
         size >>= 1u) {
      ++mip_count;
    }
    chain->mip_count = mip_count;
    const VkImageCreateInfo image_info = {
        VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        nullptr,
        0u,
        VK_IMAGE_TYPE_2D,
        format,
        {extent.width, extent.height, 1u},
        mip_count,
        1u,
        VK_SAMPLE_COUNT_1_BIT,
        VK_IMAGE_TILING_OPTIMAL,
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT,
        VK_SHARING_MODE_EXCLUSIVE,
        0u,
        nullptr,
        VK_IMAGE_LAYOUT_UNDEFINED,
    };
    VkResult result =
        procedures.create_image(device, &image_info, nullptr, &chain->image);
    if (result != VK_SUCCESS) return VulkanError(result);
    VkMemoryRequirements requirements = {};
    procedures.get_image_memory_requirements(device, chain->image, &requirements);
    const auto memory_type =
        FindMemoryType(requirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (memory_type == std::numeric_limits<std::uint32_t>::max()) {
      return Fallback(AdapterDetail::kUnsupportedFormat);
    }
    const VkMemoryAllocateInfo memory_info = {
        VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, requirements.size, memory_type};
    result = procedures.allocate_memory(device, &memory_info, nullptr, &chain->memory);
    if (result != VK_SUCCESS) return VulkanError(result);
    result = procedures.bind_image_memory(device, chain->image, chain->memory, 0u);
    if (result != VK_SUCCESS) return VulkanError(result);

    for (std::uint32_t mip = 0u; mip <= mip_count; ++mip) {
      const bool full_chain = mip == mip_count;
      const VkImageViewCreateInfo view_info = {
          VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
          nullptr,
          0u,
          chain->image,
          VK_IMAGE_VIEW_TYPE_2D,
          format,
          {VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
           VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY},
          {VK_IMAGE_ASPECT_COLOR_BIT, full_chain ? 0u : mip, full_chain ? mip_count : 1u, 0u, 1u},
      };
      VkImageView* target = full_chain ? &chain->view : &chain->mip_views[mip];
      result = procedures.create_image_view(device, &view_info, nullptr, target);
      if (result != VK_SUCCESS) return VulkanError(result);
    }
    return Success();
  }

  AdapterResult CreateSsgiConstantsBuffer(SsgiResources* resources) const {
    const VkBufferCreateInfo buffer_info = {
        VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        nullptr,
        0u,
        kSsgiConstantsBufferSize,
        VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
        VK_SHARING_MODE_EXCLUSIVE,
        0u,
        nullptr,
    };
    VkResult result = ssgi_procedures.create_buffer(
        device, &buffer_info, nullptr, &resources->constants_buffer);
    if (result != VK_SUCCESS) return VulkanError(result);
    VkMemoryRequirements requirements = {};
    ssgi_procedures.get_buffer_memory_requirements(
        device, resources->constants_buffer, &requirements);
    const auto memory_type = FindMemoryType(
        requirements.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (memory_type == std::numeric_limits<std::uint32_t>::max()) {
      return Fallback(AdapterDetail::kUnsupportedFormat);
    }
    const VkMemoryAllocateInfo memory_info = {
        VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, requirements.size, memory_type};
    result = procedures.allocate_memory(
        device, &memory_info, nullptr, &resources->constants_memory);
    if (result != VK_SUCCESS) return VulkanError(result);
    result = ssgi_procedures.bind_buffer_memory(
        device, resources->constants_buffer, resources->constants_memory, 0u);
    if (result != VK_SUCCESS) return VulkanError(result);
    result = ssgi_procedures.map_memory(
        device, resources->constants_memory, 0u, VK_WHOLE_SIZE, 0u,
        &resources->constants_mapped);
    if (result != VK_SUCCESS) return VulkanError(result);
    return Success();
  }

  AdapterResult CreateSsgiResources(
      ScratchBundle* bundle, VkExtent2D extent, VkExtent2D gi_extent) const {
    auto& resources = bundle->ssgi;
    resources.extent = extent;
    resources.gi_extent = gi_extent;
    auto result = CreateSsgiMipChain(kSsgiScalarFormat, extent, &resources.depth);
    if (!result.Succeeded()) return result;
    result = CreateSsgiMipChain(kAdaptedColorFormat, extent, &resources.color);
    if (!result.Succeeded()) return result;
    result = CreateImage(kAdaptedColorFormat, gi_extent, &resources.gi);
    if (!result.Succeeded()) return result;
    result = CreateImage(kSsgiScalarFormat, gi_extent, &resources.edges);
    if (!result.Succeeded()) return result;
    result = CreateImage(VK_FORMAT_R32_UINT, {1u, 1u}, &resources.normal_fallback);
    if (!result.Succeeded()) return result;
    for (std::uint32_t index = 0u; index < 2u; ++index) {
      result = CreateImage(kAdaptedColorFormat, gi_extent, &resources.svgf_color[index]);
      if (!result.Succeeded()) return result;
      result = CreateImage(kSsgiScalarFormat, gi_extent, &resources.svgf_variance[index]);
      if (!result.Succeeded()) return result;
    }
    result = CreateImage(kSsgiScalarFormat, extent, &resources.wet_mask);  // item 5 (r32f: no extended format)
    if (!result.Succeeded()) return result;
    result = CreateSsgiConstantsBuffer(&resources);
    if (!result.Succeeded()) return result;
    if (ssgi_timing_available) {
      // One timestamp before the passes and one after each (Dec 5 2026: per-pass times, kSsgiTimestamps).
      const VkQueryPoolCreateInfo query_info = {
          VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, nullptr, 0u, VK_QUERY_TYPE_TIMESTAMP, kSsgiTimestamps, 0u};
      if (ssgi_procedures.create_query_pool(device, &query_info, nullptr, &resources.query_pool)
          != VK_SUCCESS) {
        resources.query_pool = VK_NULL_HANDLE;  // timing is optional
      }
    }

    // Sized for every binding of the shared layout (see SsgiBindings): the
    // samplers, storage images and the CORTAO table are written only when used.
    const std::array<VkDescriptorPoolSize, 4u> pool_sizes = {{
        // + the RT GI image, the game's albedo, the game's lighting split, the material info (Dec 2 2026 evening)
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 24u},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 27u},  // + the wet-surface mask (item 5)
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1u},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u},
    }};
    const VkDescriptorPoolCreateInfo pool_info = {
        VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        nullptr,
        0u,
        1u,
        static_cast<std::uint32_t>(pool_sizes.size()),
        pool_sizes.data(),
    };
    VkResult vk_result = procedures.create_descriptor_pool(
        device, &pool_info, nullptr, &resources.descriptor_pool);
    if (vk_result != VK_SUCCESS) return VulkanError(vk_result);
    const VkDescriptorSetAllocateInfo allocate_info = {
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        nullptr,
        resources.descriptor_pool,
        1u,
        &ssgi_descriptor_set_layout,
    };
    vk_result = procedures.allocate_descriptor_sets(
        device, &allocate_info, &resources.descriptor_set);
    if (vk_result != VK_SUCCESS) return VulkanError(vk_result);

    // Stable descriptors: everything except the game's depth view.
    using Bindings = adapter_shaders::SsgiBindings;
    std::array<VkDescriptorImageInfo, Bindings::kCount> images = {};
    std::array<VkWriteDescriptorSet, Bindings::kCount> writes = {};
    std::uint32_t write_count = 0u;
    const auto add_image = [&](std::uint32_t binding, VkDescriptorType type, VkImageView view) {
      images[write_count] = {
          type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ? ssgi_sampler : VK_NULL_HANDLE,
          view,
          VK_IMAGE_LAYOUT_GENERAL,
      };
      writes[write_count] = {
          VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, resources.descriptor_set,
          binding, 0u, 1u, type, &images[write_count], nullptr, nullptr};
      ++write_count;
    };
    for (std::uint32_t mip = 0u; mip < Bindings::kDepthMipCount; ++mip) {
      // Tiny render targets have fewer MIPs; the shader bounds-checks with
      // imageSize, so repeating the last level is harmless.
      const auto level = std::min(mip, resources.depth.mip_count - 1u);
      add_image(Bindings::kDepthMip0 + mip, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                resources.depth.mip_views[level]);
      add_image(Bindings::kColorMip0 + mip, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                resources.color.mip_views[level]);
    }
    add_image(Bindings::kViewZ, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, resources.depth.view);
    add_image(Bindings::kColorMips, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, resources.color.view);
    images[write_count - 1u].sampler = ssgi_linear_sampler;
    add_image(Bindings::kSceneColor, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, bundle->color.view);
    add_image(Bindings::kOutGI, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, resources.gi.view);
    add_image(Bindings::kOutEdges, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, resources.edges.view);
    add_image(Bindings::kWorkingGI, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, resources.gi.view);
    add_image(Bindings::kWorkingEdges, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
              resources.edges.view);
    add_image(Bindings::kSceneColorRW, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, bundle->color.view);
    add_image(Bindings::kSvgfColorA, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
              resources.svgf_color[0u].view);
    add_image(Bindings::kSvgfColorB, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
              resources.svgf_color[1u].view);
    add_image(Bindings::kSvgfColorOutA, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
              resources.svgf_color[0u].view);
    add_image(Bindings::kSvgfColorOutB, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
              resources.svgf_color[1u].view);
    add_image(Bindings::kSvgfVarianceA, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
              resources.svgf_variance[0u].view);
    add_image(Bindings::kSvgfVarianceB, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
              resources.svgf_variance[1u].view);
    add_image(Bindings::kSvgfVarianceOutA, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
              resources.svgf_variance[0u].view);
    add_image(Bindings::kSvgfVarianceOutB, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
              resources.svgf_variance[1u].view);
    add_image(Bindings::kWetMaskOut, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, resources.wet_mask.view);
    const VkDescriptorBufferInfo buffer = {
        resources.constants_buffer, 0u, sizeof(ssgi::Constants)};
    writes[write_count] = {
        VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, resources.descriptor_set,
        Bindings::kConstants, 0u, 1u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &buffer,
        nullptr};
    ++write_count;
    procedures.update_descriptor_sets(device, write_count, writes.data(), 0u, nullptr);
    resources.ready = true;
    return Success();
  }

  void DestroySsgiHistory() const {
    for (auto& image : ssgi_history.gi) DestroyImage(&image);
    for (auto& image : ssgi_history.depth) DestroyImage(&image);
    for (auto& image : ssgi_history.moments) DestroyImage(&image);
    ssgi_history = {};
  }

  // Destroys retired history images that no in-flight frame can still use.
  void ReleaseRetiredSsgiImages() const {
    std::erase_if(ssgi_retired_images, [this](RetiredSsgiImage& retired) {
      if (ssgi_frame_counter - retired.retired_at < kSsgiRetireFrames) return false;
      DestroyImage(&retired.image);
      return true;
    });
  }

  // The G-buffer extras of this frame (Material Colors; Dec 2 2026): our albedo and lighting-split images when they
  // match `extent`. The G-buffer passes leave them in COLOR_ATTACHMENT_OPTIMAL; the first reader after each
  // non-skin G-buffer begin moves both to GENERAL in its command buffer (the next frame's non-skin pass starts them
  // from UNDEFINED, so they can stay GENERAL until then). False = none (Material Colors off, another size).
  bool GbufferExtras(VkCommandBuffer command_buffer, VkExtent2D extent, albedo_probe::FrameAlbedo* out) const {
    albedo_probe::FrameAlbedo extras;
    if (!albedo_probe::LatestAlbedo(&extras) || extras.view == VK_NULL_HANDLE || extras.width != extent.width
        || extras.height != extent.height) {
      return false;
    }
    if (extras.serial != gbuffer_extras_serial) {
      gbuffer_extras_serial = extras.serial;
      std::array<VkImageMemoryBarrier, 3u> barriers = {};
      std::uint32_t count = 0u;
      for (const VkImage image : {extras.image, extras.lighting_image, extras.info_image}) {
        if (image == VK_NULL_HANDLE) continue;
        barriers[count++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,   nullptr,
                             VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,     VK_ACCESS_SHADER_READ_BIT,
                             VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                             VK_QUEUE_FAMILY_IGNORED,                  VK_QUEUE_FAMILY_IGNORED,
                             image,                                    {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u}};
      }
      procedures.cmd_pipeline_barrier(command_buffer, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0u, 0u, nullptr, 0u, nullptr, count,
                                      barriers.data());
    }
    *out = extras;
    return true;
  }

  // Shadow flicker filter (research builds, Dec 2 pm): the shared mask history for a render extent. Replaced
  // images retire like the GI history's.
  bool EnsureContactHistory(VkExtent2D extent) const {
    if (contact_history.extent.width == extent.width && contact_history.extent.height == extent.height
        && contact_history.images[0u].image != VK_NULL_HANDLE) {
      return true;
    }
    for (auto& image : contact_history.images) {
      if (image.image != VK_NULL_HANDLE) ssgi_retired_images.push_back({image, ssgi_frame_counter});
      image = {};
    }
    contact_history = {};
    contact_history.extent = extent;
    for (auto& image : contact_history.images) {
      if (!CreateImage(kAdaptedColorFormat, extent, &image).Succeeded()) {
        DestroyContactHistory();
        return false;
      }
    }
    return true;
  }

  void DestroyContactHistory() const {
    for (auto& image : contact_history.images) DestroyImage(&image);
    contact_history = {};
  }

  // (Re)creates the shared history for a new render extent.
  bool EnsureSsgiHistory(VkExtent2D extent) const {
    if (ssgi_history.extent.width == extent.width
        && ssgi_history.extent.height == extent.height
        && ssgi_history.gi[0u].image != VK_NULL_HANDLE) {
      return true;
    }
    for (auto* images : {&ssgi_history.gi, &ssgi_history.depth, &ssgi_history.moments}) {
      for (auto& image : *images) {
        if (image.image != VK_NULL_HANDLE) {
          ssgi_retired_images.push_back({image, ssgi_frame_counter});
        }
        image = {};
      }
    }
    ssgi_history = {};
    ssgi_history.extent = extent;
    for (std::uint32_t index = 0u; index < 2u; ++index) {
#ifdef DETROIT_RT_POC
      constexpr VkImageUsageFlags kHistoryUsage = VK_IMAGE_USAGE_TRANSFER_DST_BIT;  // RT GI feedback copy (Dec 5)
#else
      constexpr VkImageUsageFlags kHistoryUsage = 0u;
#endif
      if (!CreateImage(kAdaptedColorFormat, extent, &ssgi_history.gi[index], kHistoryUsage).Succeeded()
          || !CreateImage(kSsgiScalarFormat, extent, &ssgi_history.depth[index]).Succeeded()
          || !CreateImage(kAdaptedColorFormat, extent, &ssgi_history.moments[index])
                  .Succeeded()) {
        DestroySsgiHistory();
        return false;
      }
    }
    return true;
  }

  [[nodiscard]] static VkImageMemoryBarrier SsgiImageBarrier(
      VkImage image,
      std::uint32_t mip_count,
      VkImageLayout old_layout,
      VkAccessFlags source_access,
      VkAccessFlags destination_access) {
    return {
        VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        nullptr,
        source_access,
        destination_access,
        old_layout,
        VK_IMAGE_LAYOUT_GENERAL,
        VK_QUEUE_FAMILY_IGNORED,
        VK_QUEUE_FAMILY_IGNORED,
        image,
        {VK_IMAGE_ASPECT_COLOR_BIT, 0u, mip_count, 0u, 1u},
    };
  }

  void CmdComputeBarrier(VkCommandBuffer command_buffer,
                         std::span<const VkImageMemoryBarrier> barriers) const {
    procedures.cmd_pipeline_barrier(
        command_buffer,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0u, 0u, nullptr, 0u, nullptr,
        static_cast<std::uint32_t>(barriers.size()),
        barriers.data());
  }

  // ---- GI Method 2 (CORTAO) ----------------------------------------------------
  // Everything here is created the first time the method is selected, so sessions
  // that never use it pay nothing. A failure is reported to RecordSsgi, which then
  // runs Method 0 for the frame, before any command has been recorded.

  // The occluder table: 24 x 24 x 16 x 16-ray entries, read by the main pass.
  bool CreateSsgiCortaoTable() const {
    constexpr VkDeviceSize kTableBytes = sizeof(cortao::kOccluderLut16);
    const VkBufferCreateInfo buffer_info = {
        VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0u, kTableBytes,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_SHARING_MODE_EXCLUSIVE, 0u, nullptr};
    VkBuffer buffer = VK_NULL_HANDLE;
    if (ssgi_procedures.create_buffer(device, &buffer_info, nullptr, &buffer) != VK_SUCCESS) {
      return false;
    }
    VkMemoryRequirements requirements = {};
    ssgi_procedures.get_buffer_memory_requirements(device, buffer, &requirements);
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
    const VkMemoryAllocateInfo memory_info = {
        VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, requirements.size, memory_type};
    if (memory_type == std::numeric_limits<std::uint32_t>::max()
        || procedures.allocate_memory(device, &memory_info, nullptr, &memory) != VK_SUCCESS
        || ssgi_procedures.bind_buffer_memory(device, buffer, memory, 0u) != VK_SUCCESS
        || ssgi_procedures.map_memory(device, memory, 0u, VK_WHOLE_SIZE, 0u, &mapped)
               != VK_SUCCESS) {
      if (memory != VK_NULL_HANDLE) procedures.free_memory(device, memory, nullptr);
      ssgi_procedures.destroy_buffer(device, buffer, nullptr);
      return false;
    }
    std::memcpy(mapped, cortao::kOccluderLut16.data(), static_cast<std::size_t>(kTableBytes));
    ssgi_procedures.unmap_memory(device, memory);
    ssgi_cortao_table_buffer = buffer;
    ssgi_cortao_table_memory = memory;
    return true;
  }

  // Objects shared by every command buffer: the packed chain's border sampler,
  // the occluder table and the prepass pipeline.
  bool EnsureSsgiCortaoShared() const {
    if (ssgi_cortao_prepass_pipeline != VK_NULL_HANDLE) return true;
    constexpr VkFormatFeatureFlags kSampledStorage =
        VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT;
    if (!SupportsOptimalFormat(kSsgiPackedFormat, kSampledStorage)) return false;
    if (ssgi_border_sampler == VK_NULL_HANDLE) {
      // Samples that fall off screen read 0, which CORTAO treats as "no geometry".
      const VkSamplerCreateInfo sampler_info = {
          VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, nullptr, 0u, VK_FILTER_NEAREST,
          VK_FILTER_NEAREST, VK_SAMPLER_MIPMAP_MODE_NEAREST,
          VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
          VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER, 0.f, VK_FALSE, 1.f, VK_FALSE,
          VK_COMPARE_OP_ALWAYS, 0.f, VK_LOD_CLAMP_NONE, VK_BORDER_COLOR_INT_TRANSPARENT_BLACK,
          VK_FALSE};
      if (procedures.create_sampler(device, &sampler_info, nullptr, &ssgi_border_sampler)
          != VK_SUCCESS) {
        ssgi_border_sampler = VK_NULL_HANDLE;
        return false;
      }
    }
    if (ssgi_cortao_table_buffer == VK_NULL_HANDLE && !CreateSsgiCortaoTable()) return false;
    return CreateComputePipeline(
               adapter_shaders::GetSsgiCortaoPrepassSpirv(), ssgi_pipeline_layout,
               &ssgi_cortao_prepass_pipeline)
        .Succeeded();
  }

  // The main pass takes its sample count as a specialization constant, so each
  // count is its own pipeline, created when first used. The count follows the
  // quality level and the render scale (ssgi::CortaoScaledSampleCount).
  bool EnsureSsgiCortaoMainPipeline(std::uint32_t sample_count) const {
    sample_count = std::clamp(sample_count, 1u, ssgi::kCortaoMaxSamples);
    auto& pipeline = ssgi_cortao_main_pipelines[sample_count];
    if (pipeline != VK_NULL_HANDLE) return true;
    const VkSpecializationMapEntry entry = {0u, 0u, sizeof(sample_count)};
    const VkSpecializationInfo specialization = {1u, &entry, sizeof(sample_count), &sample_count};
    return CreateComputePipeline(
               adapter_shaders::GetSsgiCortaoMainSpirv(), ssgi_pipeline_layout, &pipeline,
               &specialization)
        .Succeeded();
  }

  void DestroySsgiPackedChain(PackedChain* chain) const {
    for (auto view : chain->mip_views) {
      if (view != VK_NULL_HANDLE) procedures.destroy_image_view(device, view, nullptr);
    }
    if (chain->view != VK_NULL_HANDLE) procedures.destroy_image_view(device, chain->view, nullptr);
    if (chain->image != VK_NULL_HANDLE) procedures.destroy_image(device, chain->image, nullptr);
    if (chain->memory != VK_NULL_HANDLE) procedures.free_memory(device, chain->memory, nullptr);
    *chain = {};
  }

  // CORTAO's packed depth + normal chain at the GI resolution: kPackedMipCount
  // levels, one storage view per level for the prepass and one sampled view of all.
  AdapterResult CreateSsgiPackedChain(VkExtent2D extent, PackedChain* chain) const {
    constexpr std::uint32_t kMips = adapter_shaders::SsgiBindings::kPackedMipCount;
    // The larger side must reach 2^(kMips - 1) for the image to have that many levels.
    if (std::max(extent.width, extent.height) < (1u << (kMips - 1u))) {
      return Fallback(AdapterDetail::kInvalidArgument);
    }
    const VkImageCreateInfo image_info = {
        VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        nullptr,
        0u,
        VK_IMAGE_TYPE_2D,
        kSsgiPackedFormat,
        {extent.width, extent.height, 1u},
        kMips,
        1u,
        VK_SAMPLE_COUNT_1_BIT,
        VK_IMAGE_TILING_OPTIMAL,
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT,
        VK_SHARING_MODE_EXCLUSIVE,
        0u,
        nullptr,
        VK_IMAGE_LAYOUT_UNDEFINED,
    };
    VkResult result = procedures.create_image(device, &image_info, nullptr, &chain->image);
    if (result != VK_SUCCESS) return VulkanError(result);
    VkMemoryRequirements requirements = {};
    procedures.get_image_memory_requirements(device, chain->image, &requirements);
    const auto memory_type =
        FindMemoryType(requirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (memory_type == std::numeric_limits<std::uint32_t>::max()) {
      return Fallback(AdapterDetail::kUnsupportedFormat);
    }
    const VkMemoryAllocateInfo memory_info = {
        VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, requirements.size, memory_type};
    result = procedures.allocate_memory(device, &memory_info, nullptr, &chain->memory);
    if (result != VK_SUCCESS) return VulkanError(result);
    result = procedures.bind_image_memory(device, chain->image, chain->memory, 0u);
    if (result != VK_SUCCESS) return VulkanError(result);

    for (std::uint32_t mip = 0u; mip <= kMips; ++mip) {
      const bool full_chain = mip == kMips;
      const VkImageViewCreateInfo view_info = {
          VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
          nullptr,
          0u,
          chain->image,
          VK_IMAGE_VIEW_TYPE_2D,
          kSsgiPackedFormat,
          {VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
           VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY},
          {VK_IMAGE_ASPECT_COLOR_BIT, full_chain ? 0u : mip, full_chain ? kMips : 1u, 0u, 1u},
      };
      VkImageView* target = full_chain ? &chain->view : &chain->mip_views[mip];
      result = procedures.create_image_view(device, &view_info, nullptr, target);
      if (result != VK_SUCCESS) return VulkanError(result);
    }
    return Success();
  }

  // Per command buffer: the packed chain and the descriptors that point at it
  // and at the occluder table. Needs EnsureSsgiCortaoShared() to have succeeded.
  bool EnsureSsgiCortaoResources(SsgiResources* resources) const {
    if (resources->packed.image != VK_NULL_HANDLE) return true;
    if (resources->cortao_failed) return false;
    if (!CreateSsgiPackedChain(resources->gi_extent, &resources->packed).Succeeded()) {
      DestroySsgiPackedChain(&resources->packed);
      resources->cortao_failed = true;
      return false;
    }
    using Bindings = adapter_shaders::SsgiBindings;
    std::array<VkDescriptorImageInfo, Bindings::kPackedMipCount + 1u> images = {};
    std::array<VkWriteDescriptorSet, Bindings::kPackedMipCount + 2u> writes = {};
    std::uint32_t write_count = 0u;
    for (std::uint32_t mip = 0u; mip < Bindings::kPackedMipCount; ++mip) {
      images[mip] = {VK_NULL_HANDLE, resources->packed.mip_views[mip], VK_IMAGE_LAYOUT_GENERAL};
      writes[write_count] = {
          VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, resources->descriptor_set,
          Bindings::kPackedMip0 + mip, 0u, 1u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &images[mip],
          nullptr, nullptr};
      ++write_count;
    }
    images[Bindings::kPackedMipCount] = {
        ssgi_border_sampler, resources->packed.view, VK_IMAGE_LAYOUT_GENERAL};
    writes[write_count] = {
        VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, resources->descriptor_set,
        Bindings::kPackedData, 0u, 1u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        &images[Bindings::kPackedMipCount], nullptr, nullptr};
    ++write_count;
    const VkDescriptorBufferInfo table = {ssgi_cortao_table_buffer, 0u, VK_WHOLE_SIZE};
    writes[write_count] = {
        VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, resources->descriptor_set,
        Bindings::kOccluderTable, 0u, 1u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &table,
        nullptr};
    ++write_count;
    procedures.update_descriptor_sets(device, write_count, writes.data(), 0u, nullptr);
    return true;
  }

  // Everything GI Method 2 needs for this command buffer and sample count.
  // *sample_count is the count wanted; if its pipeline cannot be created, the
  // quality level's own count (base_samples) is used and written back.
  // False = it cannot run (sticky for the shared objects, until the resolution
  // changes for the per-command-buffer ones).
  bool EnsureSsgiCortao(SsgiResources* resources, std::uint32_t base_samples,
                        std::uint32_t* sample_count) const {
    // Why GI Method 2 fell back to Method 0 (Dec 5 2026: the pass-time line showed method 0 with SSGIMethod=2 and
    // nothing in the log said why). Test build: logged once per reason.
    const auto why = [&](const char* reason) {
#ifdef DETROIT_RT_POC
      static std::array<const char*, 4u> logged = {};
      for (auto& entry : logged) {
        if (entry == reason) return;
        if (entry == nullptr) {
          entry = reason;
          rt_poc::LogText(std::format(
              "SSGI: GI Method CORTAO could not be set up ({}); Visibility Bitmask runs instead. Samples wanted {}, "
              "quality's own {}, GI size {}x{}.",
              reason, *sample_count, base_samples, resources->gi_extent.width, resources->gi_extent.height));
          return;
        }
      }
#else
      (void)reason;
#endif
    };
    if (ssgi_cortao_failed) return false;
    if (!EnsureSsgiCortaoShared()) {
      ssgi_cortao_failed = true;
      why("shared objects: packed format, border sampler, occluder table or prepass pipeline");
      return false;
    }
    if (!EnsureSsgiCortaoMainPipeline(*sample_count)) {
      if (*sample_count == base_samples || !EnsureSsgiCortaoMainPipeline(base_samples)) {
        ssgi_cortao_failed = true;
        why("main pipeline");
        return false;
      }
      *sample_count = base_samples;
    }
    if (!EnsureSsgiCortaoResources(resources)) {
      why("packed depth and normal chain for this size");
      return false;
    }
    return true;
  }

  // Records prefilter -> (CORTAO prepass) -> main -> temporal -> denoise/composite
  // on the prepared color.
  // Preconditions: bundle->color is in GENERAL, last written by compute.
  void RecordSsgi(ScratchBundle* bundle, const AdapterPrepareInfo& prepare_info) const {
    const gpu_crash::Scope crash_mark(bundle->command_buffer, gpu_crash::Pass::kSsgi);
    using ssgi::Status;
    // The render scale of this upscaled frame, for CORTAO's sample count here and in
    // the AO passes (which read it on the next frame). Published even with GI off.
    if (prepare_info.render_width > 0u && prepare_info.render_height > 0u
        && prepare_info.output_width > 0u && prepare_info.output_height > 0u) {
      const double pixel_ratio =
          (static_cast<double>(prepare_info.output_width) * prepare_info.output_height)
          / (static_cast<double>(prepare_info.render_width) * prepare_info.render_height);
      ssgi::g_upscale_pixel_ratio.store(static_cast<float>(pixel_ratio), std::memory_order_relaxed);
      ssgi::g_upscale_ratio_tick_ms.store(ssgi::NowMs(), std::memory_order_relaxed);
      ssgi::g_upscaled_frame_count.fetch_add(1u, std::memory_order_relaxed);
    }
    const auto set_status = [](Status status) {
      ssgi::g_status.store(static_cast<std::uint32_t>(status), std::memory_order_relaxed);
      if (status != Status::kActive) ssgi::g_gpu_time_ms.store(0.f, std::memory_order_relaxed);
    };
    // RT GI (research builds, Dec 2): the RT reflection pass's GI image of this frame takes the place of
    // SSGI's own trace; it runs with SSGI switched off too (shared plumbing).
    VkImageView rt_gi_view = VK_NULL_HANDLE;
#ifdef DETROIT_RT_POC
    std::uint64_t rt_gi_tick = 0u;  // the GI image's publish time (test-build diagnostics)
    if (rt_poc::GiEnabled() && ssgi_rt_gi_pipeline != VK_NULL_HANDLE) {
      const auto gi_tick = sssr::g_rt_gi_tick_ms.load(std::memory_order_acquire);
      const auto gi_view = sssr::g_rt_gi_view.load(std::memory_order_relaxed);
      const auto gi_now = ssgi::NowMs();
      if (gi_view != 0u && gi_tick != 0u && gi_now >= gi_tick && gi_now - gi_tick <= sssr::GapLimitMs(ssgi::kHistoryMaxGapMs)) {
        rt_gi_view = reinterpret_cast<VkImageView>(gi_view);
        rt_gi_tick = gi_tick;
      } else {
        rt_poc::NoteGiMissing();
      }
    }
#endif
    const bool rt_gi = rt_gi_view != VK_NULL_HANDLE;
    if (!ssgi::g_enabled.load(std::memory_order_relaxed) && !rt_gi) {
      set_status(Status::kOff);
      return;
    }
    if (!ssgi_available || bundle->ssgi.failed) {
      set_status(Status::kUnavailable);
      return;
    }
    const auto camera_tick = ssgi::g_camera_tick_ms.load(std::memory_order_relaxed);
    const auto now = ssgi::NowMs();
    float tan_x = ssgi::g_tan_half_fov_x.load(std::memory_order_relaxed);
    float tan_y = ssgi::g_tan_half_fov_y.load(std::memory_order_relaxed);
    float near_plane = ssgi::g_near.load(std::memory_order_relaxed);
    float depth_c = ssgi::g_depth_c.load(std::memory_order_relaxed);
    // The frame's own camera when the layer matched one (Dec 2 2026 code review, all builds since the merge; see the
    // contact pass).
    if (const auto& frame_camera = contact::t_frame_camera;
        frame_camera.valid && frame_camera.projection[0] > 0.f && frame_camera.projection[5] > 0.f
        && frame_camera.projection[14] > 0.f && frame_camera.projection[10] > 0.f
        && std::isfinite(frame_camera.projection[0]) && std::isfinite(frame_camera.projection[5])) {
      tan_x = 1.f / frame_camera.projection[0];
      tan_y = 1.f / frame_camera.projection[5];
      near_plane = frame_camera.projection[14];
      depth_c = frame_camera.projection[10];
    }
    if (camera_tick == 0u || now < camera_tick || now - camera_tick > ssgi::kCameraMaxAgeMs
        || !(tan_x > 0.f) || !(tan_y > 0.f) || !(near_plane > 0.f) || !(depth_c > 0.f)
        || !std::isfinite(tan_x) || !std::isfinite(tan_y)) {
      set_status(Status::kWaitingForCamera);
      return;
    }

    const VkExtent2D extent = {prepare_info.render_width, prepare_info.render_height};
    // Half resolution traces one GI pixel per texel of view-depth MIP 1, whose
    // size Vulkan defines as max(1, size >> 1).
    // RT GI (research builds) always composes at full resolution (its samples are spaced already).
    const bool half_resolution =
        ssgi::g_half_resolution.load(std::memory_order_relaxed) && !rt_gi
        && extent.width >= 4u && extent.height >= 4u;
    const VkExtent2D gi_extent =
        half_resolution ? VkExtent2D{extent.width >> 1u, extent.height >> 1u} : extent;
    auto& resources = bundle->ssgi;
    if (!resources.ready || resources.extent.width != extent.width
        || resources.extent.height != extent.height
        || resources.gi_extent.width != gi_extent.width
        || resources.gi_extent.height != gi_extent.height) {
      DestroySsgiResources(&resources);
      if (!CreateSsgiResources(bundle, extent, gi_extent).Succeeded()) {
        DestroySsgiResources(&resources);
        resources.failed = true;
        set_status(Status::kUnavailable);
        return;
      }
    }

    if (!EnsureSsgiHistory(gi_extent)) {
      resources.failed = true;
      set_status(Status::kUnavailable);
      return;
    }
    // GI Method 2 (CORTAO) needs extra GPU resources. They are created here, before
    // anything is recorded; if that fails, Method 0 runs this frame and the overlay
    // says so.
    const int quality = std::clamp(ssgi::g_quality.load(std::memory_order_relaxed), 0, 3);
    int gi_method = std::clamp(ssgi::g_gi_method.load(std::memory_order_relaxed), 0, 2);
    if (rt_gi) gi_method = 0;  // RT GI: its import runs in place of the trace (no CORTAO resources)
    bool cortao_fallback = false;
    // CORTAO traces more samples per pixel below native render scale, where its noise
    // shows most (ssgi::CortaoScaledSampleCount). Half resolution GI keeps its own
    // saving: the count follows the render scale only.
    std::uint32_t cortao_samples = 0u;
    if (gi_method == 2) {
      const std::uint32_t base_samples =
          std::clamp(ssgi::GetCortaoSampleCount(quality), 1u, ssgi::kCortaoMaxSamples);
      cortao_samples =
          ssgi::CortaoScaledSampleCount(base_samples, ssgi::FreshUpscalePixelRatio());
      if (!EnsureSsgiCortao(&resources, base_samples, &cortao_samples)) {
        gi_method = 0;
        cortao_fallback = true;
        cortao_samples = 0u;
      }
    }
    ssgi::g_cortao_samples.store(cortao_samples, std::memory_order_relaxed);

    // GI Denoiser: SVGF (variance-guided a-trous after the temporal pass) or Standard.
    bool svgf_wanted = ssgi::g_svgf.load(std::memory_order_relaxed);
#ifdef DETROIT_RT_POC
    // RT GI (Dec 2 pm): SVGF on it regardless of the menu's GI Denoiser (RtPocGiSvgf, default 1).
    if (rt_gi && rt_poc::GiDenoiseEnabled()) svgf_wanted = rt_poc::GiSvgfEnabled();
#endif
    const bool svgf = svgf_wanted && ssgi_svgf_available;
    // RT GI may run fewer a-trous passes (test word "passes", ssgi::g_rt_gi_svgf_passes); SSGI always runs all four.
    const std::uint32_t svgf_passes =
        rt_gi ? static_cast<std::uint32_t>(std::clamp(ssgi::g_rt_gi_svgf_passes.load(std::memory_order_relaxed), 1,
                                                      static_cast<int>(ssgi::kSvgfIterations)))
              : ssgi::kSvgfIterations;

    ++ssgi_frame_counter;
    ReleaseRetiredSsgiImages();
    const std::uint32_t write_index = ssgi_history.write_index;
    const std::uint32_t read_index = write_index ^ 1u;
    // The game's own TAA reset (camera cut, new scene) drops the GI history too: at a cut the
    // game's motion vectors point back into the last shot, and its light would blend in for
    // several frames.
    bool history_valid = ssgi_history.valid && ssgi_history.initialized[read_index]
                         && !prepare_info.history_reset
                         && now >= ssgi_history.last_tick_ms
                         && now - ssgi_history.last_tick_ms <= sssr::GapLimitMs(ssgi::kHistoryMaxGapMs);
#ifdef DETROIT_RT_POC
    // Test file only (dgi-gi-test.txt "cut=N"): a fake camera cut every N RT GI frames. Off (0) otherwise.
    bool gi_test_cut = false;
    bool gi_late_cut = false;
    if (rt_gi && rt_poc::GiHistoryCutNow()) {
      history_valid = false;
      gi_test_cut = true;
    }
    // Camera switches (Dec 4 2026): the held frame's RT GI used the old camera's scene; dropped again at the
    // confirmed jump, a frame after the game's own reset.
    if (rt_gi && history_valid && rt_poc::GiCutLateNow()) {
      history_valid = false;
      gi_late_cut = true;
    }
#endif
    if (prepare_info.history_reset) ssgi::g_history_resets.fetch_add(1u, std::memory_order_relaxed);
    // Frame capture test only ("cutto=N"): its camera jump drops the history as a camera cut would.
    if (const std::uint32_t left = ssgi::g_capture_cut_frames.load(std::memory_order_relaxed); left != 0u) {
      ssgi::g_capture_cut_frames.store(left - 1u, std::memory_order_relaxed);
      history_valid = false;
    }
#ifdef DETROIT_RT_POC
    // Test-build diagnostics: why the RT GI history was kept or restarted this frame.
    if (rt_gi) {
      rt_poc::NoteGiFrame(history_valid                  ? 0
                          : prepare_info.history_reset ? 1
                          : gi_late_cut                ? 2
                          : gi_test_cut                ? 4
                                                       : 3,
                          rt_gi_tick);
    }
#endif

    // Game normals captured at this frame's SSR pass (by the SSSR runtime).
    // Used only when fresh: SSR off in the game, Replace Game SSR off or a
    // loading screen leave the last capture stale.
    VkImageView game_normals_view = VK_NULL_HANDLE;
    bool normals_wanted = ssgi::g_use_game_normals.load(std::memory_order_relaxed);
#ifdef DETROIT_RT_POC
    if (rt_gi) normals_wanted = rt_poc::GameNormalsEnabled();  // RT GI's own setting (RT settings window)
#endif
    if (normals_wanted) {
      const auto normal_tick = sssr::g_normal_tick_ms.load(std::memory_order_acquire);
      const auto normal_view = sssr::g_normal_view.load(std::memory_order_relaxed);
      if (normal_view != 0u && normal_tick != 0u && now >= normal_tick
          && now - normal_tick <= sssr::GapLimitMs(ssgi::kHistoryMaxGapMs)) {
        game_normals_view = reinterpret_cast<VkImageView>(normal_view);
      }
    }
    ssgi::g_game_normals_active.store(game_normals_view != VK_NULL_HANDLE,
                                      std::memory_order_relaxed);

    // Per-frame constants.
    const auto preset = ssgi::GetQualityPreset(ssgi::g_quality.load(std::memory_order_relaxed));
    const float width = static_cast<float>(extent.width);
    const float height = static_cast<float>(extent.height);
    const int split_percent = std::clamp(ssgi::g_split_percent.load(std::memory_order_relaxed), 0, 95);
    const float split_pixels =
        split_percent > 0 ? std::floor(width * static_cast<float>(split_percent) * 0.01f) : 0.f;
    // The game's albedo (Material Colors; research builds Dec 2, all builds since the merge): our image written by the
    // patched material shaders this frame, when it matches the composite's size. It is moved to GENERAL once per
    // G-buffer begin.
    // The lighting split (Dec 2 2026 evening) comes with it, for the Game Lighting Check debug view.
    VkImageView albedo_view = VK_NULL_HANDLE;
    VkImageView lighting_view = VK_NULL_HANDLE;
    VkImageView info_view = VK_NULL_HANDLE;  // the material info (Dec 2 2026 evening, item 5), bound with the split
    // The game's glass layer (Dec 5 2026; the author: "RT GI is rendering through glass"): GI is scaled by its show-through.
    VkImageView glass_view = VK_NULL_HANDLE;
    {
      glass_copy::FrameOpaque layer;
      if (glass_copy::TakeLayer(prepare_info.command_buffer, extent.width, extent.height, &layer)) {
        glass_view = layer.view;
      }
    }
    {
      albedo_probe::FrameAlbedo extras;
      if (GbufferExtras(prepare_info.command_buffer, extent, &extras)) {
        if (albedo_probe::UseGameAlbedo()) albedo_view = extras.view;
        if (extras.info_view != VK_NULL_HANDLE) {
          lighting_view = extras.lighting_view;
          info_view = extras.info_view;
        }
      }
    }
    // Wet Surface Mask (item 5): the composite turns the game's TAA value into the DLSS / FSR mask this frame.
    const bool wet_mask = ssgi::g_wet_mask.load(std::memory_order_relaxed) && info_view != VK_NULL_HANDLE;
    // RT GI temporal (research builds, Dec 2 pm): detroit_ssgi_temporal's RtGiTemporal while RT GI runs.
    float rt_gi_temporal = 0.f;
    float rt_gi_frames = 0.f;
    // RT GI import options (Dec 3-4; detroit_rt_gi_import): bits (1 pre-blur, 2 spike filter), the pre-blur's
    // radius in RT samples and its fade-out length.
    float rt_gi_prefilter = 0.f;
    float rt_gi_prefilter_radius = 0.f;
    float rt_gi_fix_frames = 8.f;  // ... and the history length at which it has faded out
#ifdef DETROIT_RT_POC
    if (rt_gi && rt_poc::GiDenoiseEnabled()) {
      rt_gi_temporal = 1.f;
      rt_gi_frames = static_cast<float>(rt_poc::GiMaxFrames());
    }
    // extra2.y bits: 1 the pre-blur, 2 the spike filter (detroit_rt_gi_import), 4 unknown light kept (Dec 4 2026:
    // pixels without any known colour keep their history; detroit_rt_gi_import, detroit_ssgi_temporal RtGiTemporal).
    if (rt_gi && rt_poc::GiSpikeFilterEnabled()) rt_gi_prefilter += 2.f;
    if (rt_gi && rt_gi_temporal > 0.5f && rt_poc::GiKeepUnknown()) rt_gi_prefilter += 4.f;
    // 8: the seamless gather (Dec 5 2026): the pre-blur always on at full radius (rt_poc::GiGatherEnabled).
    if (rt_gi && rt_poc::GiGatherEnabled()) {
      rt_gi_prefilter += 8.f;
      rt_gi_prefilter_radius = rt_poc::GiGatherRadius();
    } else if (rt_gi && rt_poc::GiPrefilterEnabled()) {
      rt_gi_prefilter += 1.f;
      rt_gi_prefilter_radius = rt_poc::GiPrefilterRadius();
      rt_gi_fix_frames = rt_poc::GiPrefilterFixFrames();
    }
#endif
    // The composite's values: the Global Illumination (SSGI) menu's, or RT GI's own while it runs (research builds,
    // Dec 2 pm; the author: RT options independent of the other DGI features). RT GI has no AO term and no second
    // bounce (its rays already see the game's lit image).
    float composite_intensity = std::max(ssgi::g_intensity.load(std::memory_order_relaxed), 0.f);
    float composite_ao = std::clamp(ssgi::g_ao_strength.load(std::memory_order_relaxed), 0.f, 1.f);
    float composite_view = static_cast<float>(ssgi::g_debug_view.load(std::memory_order_relaxed));
    float composite_fade = std::max(ssgi::g_fade_distance.load(std::memory_order_relaxed), 0.f);
    float composite_limit = std::max(ssgi::g_bounce_limit.load(std::memory_order_relaxed), 0.f);
    float second_bounce = std::clamp(ssgi::g_second_bounce.load(std::memory_order_relaxed), 0.f, 1.f)
                          * std::min(std::max(ssgi::g_intensity.load(std::memory_order_relaxed), 0.f), 1.f);
    float denoise_mode =
        static_cast<float>(std::clamp(ssgi::g_denoise_mode.load(std::memory_order_relaxed), 0, 2));
#ifdef DETROIT_RT_POC
    if (rt_gi) {
      composite_intensity = rt_poc::GiIntensity();
      composite_ao = 0.f;
      const int view = rt_poc::GiView();
      composite_view = view == 1 ? 1.f : (view == 2 ? 6.f : (view == 3 ? 7.f : (view == 4 ? 11.f : 0.f)));
      composite_fade = rt_poc::GiFadeDistance();
      composite_limit = rt_poc::GiBounceLimit();
      second_bounce = 0.f;
      denoise_mode = 0.f;  // Full (SVGF turns it to Off below)
    }
#endif
    const ssgi::Constants constants = {
        .viewport = {width, height, 1.f / width, 1.f / height},
        .ndc_to_view = {2.f * tan_x, -2.f * tan_y, -tan_x, tan_y},
        .camera = {-near_plane, -depth_c, 0.9f * near_plane / depth_c,
                   static_cast<float>(
                       ssgi::g_frame_index.fetch_add(1u, std::memory_order_relaxed) % 64u)},
        .gi = {std::max(ssgi::g_radius.load(std::memory_order_relaxed), 0.01f),
               std::max(ssgi::g_thickness.load(std::memory_order_relaxed), 0.001f),
               preset.slice_count, preset.steps_per_slice},
        .composite = {composite_intensity, composite_ao, composite_view, 3.3f},
        .temporal = {history_valid ? 1.f : 0.f,
                     1.f - std::clamp(ssgi::g_temporal_smoothing.load(std::memory_order_relaxed),
                                      0.f, 0.95f),
                     ssgi::kTemporalDepthTolerance, ssgi::kColorMipOffset},
        .resolution = {static_cast<float>(gi_extent.width),
                       static_cast<float>(gi_extent.height),
                       half_resolution ? 1.f : 0.f,
                       // Loop gain of the second bounce; intensity above 100%
                       // is not fed back, so the feedback always converges.
                       second_bounce},
        .method = {static_cast<float>(gi_method),
                   static_cast<float>(
                       std::clamp(ssgi::g_profile.load(std::memory_order_relaxed), 0, 4)),
                   game_normals_view != VK_NULL_HANDLE ? 1.f : 0.f,
                   // With SVGF the composite only upsamples (Denoise Mode Off): the
                   // a-trous passes already did the spatial filtering.
                   svgf ? 2.f : denoise_mode},
        .limits = {composite_fade, composite_limit, ssgi::kBounceLimitFloor,
                   // Compare split: first render-resolution pixel column that gets GI.
                   split_pixels},
        .svgf = {svgf ? 1.f : 0.f,
                 rt_gi && ssgi::g_rt_gi_luma_sigma.load(std::memory_order_relaxed) > 0.f
                     ? ssgi::g_rt_gi_luma_sigma.load(std::memory_order_relaxed)
                     : ssgi::kSvgfLumaSigma,
                 ssgi::kSvgfNormalPower,
                 ssgi::kSvgfDepthSigma},
        .extra = {albedo_view != VK_NULL_HANDLE ? 1.f : 0.f, rt_gi_temporal, rt_gi_frames,
                  lighting_view != VK_NULL_HANDLE ? 1.f : 0.f},
        .extra2 = {wet_mask ? 1.f : 0.f, rt_gi_prefilter, rt_gi_prefilter_radius, rt_gi_fix_frames},
        .extra3 = {std::clamp(ssgi::g_rt_gi_clamp_gamma.load(std::memory_order_relaxed), 0.1f, 8.f),
                   std::clamp(ssgi::g_rt_gi_clamp_drop.load(std::memory_order_relaxed), 0.f, 16.f),
                   glass_view != VK_NULL_HANDLE ? 1.f : 0.f, 0.f},
    };
    std::memcpy(resources.constants_mapped, &constants, sizeof(constants));

    // The game's depth view can change between frames.
    const VkDescriptorImageInfo depth_info = {
        ssgi_sampler,
        FromOpaque<VkImageView>(prepare_info.depth.image_view),
        static_cast<VkImageLayout>(prepare_info.depth.layout),
    };
    using Bindings = adapter_shaders::SsgiBindings;
    const std::array<VkDescriptorImageInfo, 12u> frame_images = {{
        depth_info,
        {ssgi_sampler, FromOpaque<VkImageView>(prepare_info.motion_vectors.image_view),
         static_cast<VkImageLayout>(prepare_info.motion_vectors.layout)},
        {ssgi_sampler, ssgi_history.gi[read_index].view, VK_IMAGE_LAYOUT_GENERAL},
        {ssgi_sampler, ssgi_history.depth[read_index].view, VK_IMAGE_LAYOUT_GENERAL},
        {VK_NULL_HANDLE, ssgi_history.gi[write_index].view, VK_IMAGE_LAYOUT_GENERAL},
        {VK_NULL_HANDLE, ssgi_history.depth[write_index].view, VK_IMAGE_LAYOUT_GENERAL},
        // The composite's GI: the SVGF output (the last pass's image: B after an even count) or the accumulated GI.
        {ssgi_sampler,
         svgf ? resources.svgf_color[(svgf_passes - 1u) & 1u].view : ssgi_history.gi[write_index].view,
         VK_IMAGE_LAYOUT_GENERAL},
        {ssgi_sampler,
         game_normals_view != VK_NULL_HANDLE ? game_normals_view : resources.normal_fallback.view,
         VK_IMAGE_LAYOUT_GENERAL},
        {ssgi_sampler, ssgi_history.moments[read_index].view, VK_IMAGE_LAYOUT_GENERAL},
        {VK_NULL_HANDLE, ssgi_history.moments[write_index].view, VK_IMAGE_LAYOUT_GENERAL},
        {ssgi_sampler, ssgi_history.gi[write_index].view, VK_IMAGE_LAYOUT_GENERAL},
        {ssgi_sampler, ssgi_history.moments[write_index].view, VK_IMAGE_LAYOUT_GENERAL},
    }};
    const std::array<std::pair<std::uint32_t, VkDescriptorType>, 12u> frame_bindings = {{
        {Bindings::kNativeDepth, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER},
        {Bindings::kMotionVectors, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER},
        {Bindings::kHistoryGI, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER},
        {Bindings::kHistoryDepth, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER},
        {Bindings::kOutHistoryGI, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
        {Bindings::kOutHistoryDepth, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
        {Bindings::kAccumulatedGI, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER},
        {Bindings::kGameNormals, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER},
        {Bindings::kMomentsHistory, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER},
        {Bindings::kOutMoments, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
        {Bindings::kSvgfSource, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER},
        {Bindings::kSvgfMoments, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER},
    }};
    std::array<VkWriteDescriptorSet, 12u> frame_writes = {};
    for (std::size_t index = 0u; index < frame_writes.size(); ++index) {
      frame_writes[index] = {
          VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, resources.descriptor_set,
          frame_bindings[index].first, 0u, 1u, frame_bindings[index].second,
          &frame_images[index], nullptr, nullptr};
    }
    procedures.update_descriptor_sets(
        device, static_cast<std::uint32_t>(frame_writes.size()), frame_writes.data(), 0u,
        nullptr);

    if (rt_gi) {
      const VkDescriptorImageInfo rt_gi_info = {ssgi_sampler, rt_gi_view, VK_IMAGE_LAYOUT_GENERAL};
      const VkWriteDescriptorSet rt_gi_write = {
          VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, resources.descriptor_set, Bindings::kRtGi, 0u, 1u,
          VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &rt_gi_info, nullptr, nullptr};
      procedures.update_descriptor_sets(device, 1u, &rt_gi_write, 0u, nullptr);
    }
    {
      // Always written (the composite reads it whenever extra.x = 1; the colour MIPs stand in otherwise).
      const VkDescriptorImageInfo albedo_info = {
          ssgi_sampler, albedo_view != VK_NULL_HANDLE ? albedo_view : resources.color.view, VK_IMAGE_LAYOUT_GENERAL};
      const VkWriteDescriptorSet albedo_write = {
          VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, resources.descriptor_set, Bindings::kGameAlbedo, 0u, 1u,
          VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &albedo_info, nullptr, nullptr};
      procedures.update_descriptor_sets(device, 1u, &albedo_write, 0u, nullptr);
    }
    {
      // The lighting split (Dec 2 2026 evening), always written (read only when extra.w = 1).
      const VkDescriptorImageInfo lighting_info = {
          ssgi_sampler, lighting_view != VK_NULL_HANDLE ? lighting_view : resources.color.view,
          VK_IMAGE_LAYOUT_GENERAL};
      const VkWriteDescriptorSet lighting_write = {
          VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, resources.descriptor_set, Bindings::kGameLighting, 0u, 1u,
          VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &lighting_info, nullptr, nullptr};
      procedures.update_descriptor_sets(device, 1u, &lighting_write, 0u, nullptr);
      // The material info (item 5), always written with it (read only when extra.w = 1).
      const VkDescriptorImageInfo game_info = {
          ssgi_sampler, info_view != VK_NULL_HANDLE ? info_view : resources.color.view, VK_IMAGE_LAYOUT_GENERAL};
      const VkWriteDescriptorSet info_write = {
          VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, resources.descriptor_set, Bindings::kGameInfo, 0u, 1u,
          VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &game_info, nullptr, nullptr};
      procedures.update_descriptor_sets(device, 1u, &info_write, 0u, nullptr);
      // The glass layer, always written (read only when extra3.z = 1).
      const VkDescriptorImageInfo glass_info = {
          ssgi_sampler, glass_view != VK_NULL_HANDLE ? glass_view : resources.color.view, VK_IMAGE_LAYOUT_GENERAL};
      const VkWriteDescriptorSet glass_write = {
          VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, resources.descriptor_set, Bindings::kGlassLayer, 0u, 1u,
          VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &glass_info, nullptr, nullptr};
      procedures.update_descriptor_sets(device, 1u, &glass_write, 0u, nullptr);
    }

    const auto command_buffer = prepare_info.command_buffer;
    // (The G-buffer extras were moved to GENERAL by GbufferExtras above, once per G-buffer begin.)
    if (albedo_view != VK_NULL_HANDLE) albedo_probe::NoteAlbedoRead();

    // GPU time of the previous recording of this command buffer.
    const bool timing = resources.query_pool != VK_NULL_HANDLE;
    if (timing && resources.timing_pending) {
      std::array<std::uint64_t, kSsgiTimestamps> timestamps = {};
      const std::uint32_t last = kSsgiTimestamps - 1u;
      if (ssgi_procedures.get_query_pool_results(
              device, resources.query_pool, 0u, kSsgiTimestamps, sizeof(timestamps), timestamps.data(),
              sizeof(std::uint64_t), VK_QUERY_RESULT_64_BIT)
              == VK_SUCCESS
          && timestamps[last] > timestamps[0u]) {
        const double tick_ms = physical_device_properties.limits.timestampPeriod * 1e-6;
        const double ms = static_cast<double>(timestamps[last] - timestamps[0u]) * tick_ms;
        if (ms < 100.0) {
          const float previous = ssgi::g_gpu_time_ms.load(std::memory_order_relaxed);
          const float smoothed = previous > 0.f
                                     ? previous * 0.9f + static_cast<float>(ms) * 0.1f
                                     : static_cast<float>(ms);
          ssgi::g_gpu_time_ms.store(smoothed, std::memory_order_relaxed);
#ifdef DETROIT_RT_POC
          // Per-pass times (Dec 5 2026, optimisation work): averaged and logged every 10 s, test build only.
          if constexpr (renodx::games::detroitbecomehuman::kTestLogs) {
            static std::array<double, kSsgiTimestamps> pass_ms = {};
            static std::uint32_t pass_frames = 0u;
            static std::uint64_t pass_log_ms = 0u;
            for (std::uint32_t index = 1u; index < kSsgiTimestamps; ++index) {
              if (timestamps[index] >= timestamps[index - 1u]) {
                pass_ms[index] += static_cast<double>(timestamps[index] - timestamps[index - 1u]) * tick_ms;
              }
            }
            pass_ms[0u] += ms;
            ++pass_frames;
            if (pass_log_ms == 0u) pass_log_ms = now;
            if (now >= pass_log_ms + 10000u && pass_frames != 0u) {
              const double n = static_cast<double>(pass_frames);
              rt_poc::LogText(std::format(
                  "SSGI pass times ({} frames, GI {}x{} of {}x{}, method {}, {} samples, {}): all {:.2f} ms = "
                  "prefilter {:.2f}, CORTAO prepass {:.2f}, trace {:.2f}, temporal {:.2f}, SVGF {:.2f}, "
                  "composite {:.2f}",
                  pass_frames, gi_extent.width, gi_extent.height, extent.width, extent.height, gi_method,
                  cortao_samples, svgf ? "SVGF" : "Standard denoiser", pass_ms[0u] / n, pass_ms[1u] / n,
                  pass_ms[2u] / n, pass_ms[3u] / n, pass_ms[4u] / n, pass_ms[5u] / n, pass_ms[6u] / n));
              pass_ms = {};
              pass_frames = 0u;
              pass_log_ms = now;
            }
          }
#endif
        }
      }
      resources.timing_pending = false;
    }
    if (timing) ssgi_procedures.cmd_reset_query_pool(command_buffer, resources.query_pool, 0u, kSsgiTimestamps);
    // A timestamp after a pass (1 prefilter, 2 CORTAO prepass, 3 trace, 4 temporal, 5 SVGF, 6 composite).
    const auto stamp = [&](std::uint32_t index) {
      if (timing) {
        ssgi_procedures.cmd_write_timestamp(
            command_buffer, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, resources.query_pool, index);
      }
    };

    constexpr VkAccessFlags kReadWrite = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    // Color: prepare's write -> our read/write. SSGI images: contents are fully
    // rewritten every frame, so they are discarded (UNDEFINED -> GENERAL).
    const std::array begin_barriers = {
        SsgiImageBarrier(bundle->color.image, 1u, VK_IMAGE_LAYOUT_GENERAL,
                         VK_ACCESS_SHADER_WRITE_BIT, kReadWrite),
        SsgiImageBarrier(resources.depth.image, resources.depth.mip_count,
                         VK_IMAGE_LAYOUT_UNDEFINED, 0u, VK_ACCESS_SHADER_WRITE_BIT),
        SsgiImageBarrier(resources.color.image, resources.color.mip_count,
                         VK_IMAGE_LAYOUT_UNDEFINED, 0u, VK_ACCESS_SHADER_WRITE_BIT),
        SsgiImageBarrier(resources.gi.image, 1u, VK_IMAGE_LAYOUT_UNDEFINED, 0u,
                         VK_ACCESS_SHADER_WRITE_BIT),
        SsgiImageBarrier(resources.edges.image, 1u, VK_IMAGE_LAYOUT_UNDEFINED, 0u,
                         VK_ACCESS_SHADER_WRITE_BIT),
        // Placeholder for absent game normals: never read, only kept in GENERAL.
        SsgiImageBarrier(resources.normal_fallback.image, 1u, VK_IMAGE_LAYOUT_UNDEFINED, 0u,
                         VK_ACCESS_SHADER_READ_BIT),
        // History written this frame: fully rewritten, so discard.
        SsgiImageBarrier(ssgi_history.gi[write_index].image, 1u, VK_IMAGE_LAYOUT_UNDEFINED, 0u,
                         VK_ACCESS_SHADER_WRITE_BIT),
        SsgiImageBarrier(ssgi_history.depth[write_index].image, 1u, VK_IMAGE_LAYOUT_UNDEFINED,
                         0u, VK_ACCESS_SHADER_WRITE_BIT),
        // History read this frame: last frame's compute writes -> reads.
        SsgiImageBarrier(ssgi_history.gi[read_index].image, 1u,
                         ssgi_history.initialized[read_index] ? VK_IMAGE_LAYOUT_GENERAL
                                                              : VK_IMAGE_LAYOUT_UNDEFINED,
                         VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT),
        SsgiImageBarrier(ssgi_history.depth[read_index].image, 1u,
                         ssgi_history.initialized[read_index] ? VK_IMAGE_LAYOUT_GENERAL
                                                              : VK_IMAGE_LAYOUT_UNDEFINED,
                         VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT),
        // SVGF moments: written every frame (discard), last frame's read.
        SsgiImageBarrier(ssgi_history.moments[write_index].image, 1u, VK_IMAGE_LAYOUT_UNDEFINED,
                         0u, VK_ACCESS_SHADER_WRITE_BIT),
        SsgiImageBarrier(ssgi_history.moments[read_index].image, 1u,
                         ssgi_history.initialized[read_index] ? VK_IMAGE_LAYOUT_GENERAL
                                                              : VK_IMAGE_LAYOUT_UNDEFINED,
                         VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT),
        // SVGF ping-pong images: rewritten every frame they are used (discard).
        SsgiImageBarrier(resources.svgf_color[0u].image, 1u, VK_IMAGE_LAYOUT_UNDEFINED, 0u,
                         VK_ACCESS_SHADER_WRITE_BIT),
        SsgiImageBarrier(resources.svgf_color[1u].image, 1u, VK_IMAGE_LAYOUT_UNDEFINED, 0u,
                         VK_ACCESS_SHADER_WRITE_BIT),
        SsgiImageBarrier(resources.svgf_variance[0u].image, 1u, VK_IMAGE_LAYOUT_UNDEFINED, 0u,
                         VK_ACCESS_SHADER_WRITE_BIT),
        SsgiImageBarrier(resources.svgf_variance[1u].image, 1u, VK_IMAGE_LAYOUT_UNDEFINED, 0u,
                         VK_ACCESS_SHADER_WRITE_BIT),
        // The wet-surface mask (item 5): rewritten every frame it is used (discard); kept in GENERAL otherwise.
        SsgiImageBarrier(resources.wet_mask.image, 1u, VK_IMAGE_LAYOUT_UNDEFINED, 0u, VK_ACCESS_SHADER_WRITE_BIT),
    };
    CmdComputeBarrier(command_buffer, begin_barriers);
    if (rt_gi) {
      // The RT pass's GI image (written earlier on this queue, at the game's SSR pass) -> the import.
      const VkMemoryBarrier rt_gi_ready = {
          VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT};
      procedures.cmd_pipeline_barrier(
          command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0u, 1u,
          &rt_gi_ready, 0u, nullptr, 0u, nullptr);
    }
    if (timing) {
      ssgi_procedures.cmd_write_timestamp(
          command_buffer, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, resources.query_pool, 0u);
    }

    procedures.cmd_bind_pipeline(
        command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, ssgi_prefilter_pipeline);
    procedures.cmd_bind_descriptor_sets(
        command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, ssgi_pipeline_layout, 0u, 1u,
        &resources.descriptor_set, 0u, nullptr);
    procedures.cmd_dispatch(
        command_buffer,
        DispatchCount(extent.width, adapter_shaders::kSsgiPrefilterTile[0u]),
        DispatchCount(extent.height, adapter_shaders::kSsgiPrefilterTile[1u]),
        1u);
    stamp(1u);

    const std::array depth_ready = {
        SsgiImageBarrier(resources.depth.image, resources.depth.mip_count,
                         VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_SHADER_WRITE_BIT,
                         VK_ACCESS_SHADER_READ_BIT),
        SsgiImageBarrier(resources.color.image, resources.color.mip_count,
                         VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_SHADER_WRITE_BIT,
                         VK_ACCESS_SHADER_READ_BIT),
    };
    CmdComputeBarrier(command_buffer, depth_ready);

    VkPipeline main_pipeline = ssgi_main_pipeline;
    if (gi_method == 2) {
      // CORTAO's packed depth + normal chain, rebuilt every frame (contents discarded).
      const std::array packed_begin = {
          SsgiImageBarrier(resources.packed.image, Bindings::kPackedMipCount,
                           VK_IMAGE_LAYOUT_UNDEFINED, 0u, VK_ACCESS_SHADER_WRITE_BIT),
      };
      CmdComputeBarrier(command_buffer, packed_begin);
      procedures.cmd_bind_pipeline(
          command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, ssgi_cortao_prepass_pipeline);
      procedures.cmd_dispatch(
          command_buffer,
          DispatchCount(gi_extent.width, adapter_shaders::kWorkgroupSize[0u]),
          DispatchCount(gi_extent.height, adapter_shaders::kWorkgroupSize[1u]),
          1u);
      const std::array packed_ready = {
          SsgiImageBarrier(resources.packed.image, Bindings::kPackedMipCount,
                           VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_SHADER_WRITE_BIT,
                           VK_ACCESS_SHADER_READ_BIT),
      };
      CmdComputeBarrier(command_buffer, packed_ready);
      main_pipeline = ssgi_cortao_main_pipelines[cortao_samples];
    }
    stamp(2u);
    if (rt_gi) main_pipeline = ssgi_rt_gi_pipeline;  // RT GI: the import in place of the trace
    procedures.cmd_bind_pipeline(
        command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, main_pipeline);
    procedures.cmd_dispatch(
        command_buffer,
        DispatchCount(gi_extent.width, adapter_shaders::kWorkgroupSize[0u]),
        DispatchCount(gi_extent.height, adapter_shaders::kWorkgroupSize[1u]),
        1u);
    stamp(3u);

    const std::array gi_ready = {
        SsgiImageBarrier(resources.gi.image, 1u, VK_IMAGE_LAYOUT_GENERAL,
                         VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT),
        SsgiImageBarrier(resources.edges.image, 1u, VK_IMAGE_LAYOUT_GENERAL,
                         VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT),
    };
    CmdComputeBarrier(command_buffer, gi_ready);

    procedures.cmd_bind_pipeline(
        command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, ssgi_temporal_pipeline);
    procedures.cmd_dispatch(
        command_buffer,
        DispatchCount(gi_extent.width, adapter_shaders::kWorkgroupSize[0u]),
        DispatchCount(gi_extent.height, adapter_shaders::kWorkgroupSize[1u]),
        1u);
    stamp(4u);

    const std::array history_ready = {
        SsgiImageBarrier(ssgi_history.gi[write_index].image, 1u, VK_IMAGE_LAYOUT_GENERAL,
                         VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT),
        SsgiImageBarrier(ssgi_history.moments[write_index].image, 1u, VK_IMAGE_LAYOUT_GENERAL,
                         VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT),
    };
    CmdComputeBarrier(command_buffer, history_ready);

    if (svgf) {
      // Four a-trous iterations at the GI resolution: 0 source -> A, 1 A -> B,
      // 2 B -> A, 3 A -> B. Each one's output is read by the next (and B by the
      // composite).
      for (std::uint32_t iteration = 0u; iteration < svgf_passes; ++iteration) {
        procedures.cmd_bind_pipeline(
            command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, ssgi_svgf_pipelines[iteration]);
        procedures.cmd_dispatch(
            command_buffer,
            DispatchCount(gi_extent.width, adapter_shaders::kWorkgroupSize[0u]),
            DispatchCount(gi_extent.height, adapter_shaders::kWorkgroupSize[1u]),
            1u);
        const std::uint32_t written = iteration & 1u;
        const std::array svgf_ready = {
            SsgiImageBarrier(resources.svgf_color[written].image, 1u, VK_IMAGE_LAYOUT_GENERAL,
                             VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT),
            SsgiImageBarrier(resources.svgf_variance[written].image, 1u,
                             VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_SHADER_WRITE_BIT,
                             VK_ACCESS_SHADER_READ_BIT),
        };
        CmdComputeBarrier(command_buffer, svgf_ready);
#ifdef DETROIT_RT_POC
        // RT GI grain (Dec 5 2026, test word "feedback=1"): the first pass's output becomes the history, as in the
        // SVGF paper (Schied et al. 2017, section 4.3) and NRD ReBLUR (recurrent). The later passes only feed the
        // composite. Iteration 0 has read the history by now (its barrier above).
        if (iteration == 0u && rt_gi && ssgi_procedures.cmd_copy_image != nullptr
            && ssgi::g_rt_gi_feedback.load(std::memory_order_relaxed) != 0) {
          std::array<VkImageMemoryBarrier, 2u> to_copy = {
              SsgiImageBarrier(resources.svgf_color[0u].image, 1u, VK_IMAGE_LAYOUT_GENERAL,
                               VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT),
              SsgiImageBarrier(ssgi_history.gi[write_index].image, 1u, VK_IMAGE_LAYOUT_GENERAL,
                               VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                               VK_ACCESS_TRANSFER_WRITE_BIT),
          };
          procedures.cmd_pipeline_barrier(
              command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0u, 0u,
              nullptr, 0u, nullptr, static_cast<std::uint32_t>(to_copy.size()), to_copy.data());
          VkImageCopy region = {};
          region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
          region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
          region.extent = {gi_extent.width, gi_extent.height, 1u};
          ssgi_procedures.cmd_copy_image(
              command_buffer, resources.svgf_color[0u].image, VK_IMAGE_LAYOUT_GENERAL,
              ssgi_history.gi[write_index].image, VK_IMAGE_LAYOUT_GENERAL, 1u, &region);
          std::array<VkImageMemoryBarrier, 2u> after_copy = {
              SsgiImageBarrier(resources.svgf_color[0u].image, 1u, VK_IMAGE_LAYOUT_GENERAL,
                               VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT),
              SsgiImageBarrier(ssgi_history.gi[write_index].image, 1u, VK_IMAGE_LAYOUT_GENERAL,
                               VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT),
          };
          procedures.cmd_pipeline_barrier(
              command_buffer, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0u, 0u,
              nullptr, 0u, nullptr, static_cast<std::uint32_t>(after_copy.size()), after_copy.data());
        }
#endif
      }
    }
    stamp(5u);

    procedures.cmd_bind_pipeline(
        command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, ssgi_denoise_pipeline);
    procedures.cmd_dispatch(
        command_buffer,
        DispatchCount(extent.width, adapter_shaders::kWorkgroupSize[0u]),
        DispatchCount(extent.height, adapter_shaders::kWorkgroupSize[1u]),
        1u);
    if (wet_mask) {
      // The wet-surface mask (item 5): the composite's writes -> the upscaler's reads (DLSS / FSR, compute), and the
      // hand-off to this thread's evaluate (vulkan_layer.cpp BridgeEvaluate).
      const std::array wet_ready = {SsgiImageBarrier(resources.wet_mask.image, 1u, VK_IMAGE_LAYOUT_GENERAL,
                                                     VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT)};
      CmdComputeBarrier(command_buffer, wet_ready);
      ssgi::t_wet_mask = {ToOpaque(resources.wet_mask.image), ToOpaque(resources.wet_mask.view), extent.width,
                          extent.height};
    }
    stamp(kSsgiTimestamps - 1u);
    if (timing) resources.timing_pending = true;

    // bundle->color remains GENERAL / compute / shader-write, which is exactly
    // the state RecordPrepare's following barrier expects.
    bundle->color.state.layout = VK_IMAGE_LAYOUT_GENERAL;
    bundle->color.state.stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    bundle->color.state.access = VK_ACCESS_SHADER_WRITE_BIT;

    // Both history images were transitioned to GENERAL above.
    ssgi_history.initialized = {true, true};
    ssgi_history.valid = true;
    ssgi_history.last_tick_ms = now;
    ssgi_history.write_index = read_index;
    set_status(cortao_fallback ? Status::kCortaoFallback : Status::kActive);
  }

  // ===========================================================================
  // Contact shadows (Bend Studio's screen-space shadows, for the sun)
  // ===========================================================================

  AdapterResult CreateContactObjects() {
    constexpr VkFormatFeatureFlags kSampledStorage =
        VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT;
    if (!SupportsOptimalFormat(kSsgiScalarFormat, kSampledStorage)) {
      return Fallback(AdapterDetail::kUnsupportedFormat);
    }
    // Every image is read with texelFetch; the sampler only completes the
    // combined image-sampler descriptors.
    const VkSamplerCreateInfo sampler_info = {
        VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        nullptr,
        0u,
        VK_FILTER_NEAREST,
        VK_FILTER_NEAREST,
        VK_SAMPLER_MIPMAP_MODE_NEAREST,
        VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        0.f,
        VK_FALSE,
        1.f,
        VK_FALSE,
        VK_COMPARE_OP_NEVER,
        0.f,
        0.f,
        VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK,
        VK_FALSE,
    };
    VkResult result =
        procedures.create_sampler(device, &sampler_info, nullptr, &contact_sampler);
    if (result != VK_SUCCESS) return VulkanError(result);

    using Bindings = adapter_shaders::ContactBindings;
    const std::array<VkDescriptorSetLayoutBinding, Bindings::kCount> bindings = {{
        {Bindings::kDepth, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u,
         VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {Bindings::kMaskOut, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_COMPUTE_BIT,
         nullptr},
        {Bindings::kConstants, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1u,
         VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {Bindings::kMaskIn, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u,
         VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {Bindings::kSceneColorRW, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u,
         VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {Bindings::kShadowCascades, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u,
         VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {Bindings::kShadowStatic, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u,
         VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {Bindings::kGameNormals, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u,
         VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {Bindings::kRtFrame, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {Bindings::kRtStats, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        // Shadow flicker filter (research builds, Dec 2 pm): written only when it runs.
        {Bindings::kHistoryIn, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {Bindings::kHistoryOut, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {Bindings::kMotionVectors, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT,
         nullptr},
        // The game's lighting split (Material Colors; Dec 2 2026 evening): always written (a stand-in when absent).
        {Bindings::kGameLighting, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT,
         nullptr},
        // Item 5 (same evening): the game's material info and the sun's light-array entry; always written.
        {Bindings::kGameInfo, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {Bindings::kSunLight, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        // Dec 3 2026: the lamp / AO extras' inputs (always written; stand-ins when absent) and counters.
        {Bindings::kGameAlbedo, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {Bindings::kLights0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {Bindings::kLights1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {Bindings::kClusterCells, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {Bindings::kClusterIndices, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {Bindings::kExtraStats, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        // Shadows Before Glass (Dec 3 2026): the lit image from before the game's transparency pass (stand-in when
        // absent).
        {Bindings::kOpaqueColor, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {Bindings::kGlassLayer, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    }};
    const VkDescriptorSetLayoutCreateInfo layout_info = {
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        nullptr,
        0u,
        static_cast<std::uint32_t>(bindings.size()),
        bindings.data(),
    };
    result = procedures.create_descriptor_set_layout(
        device, &layout_info, nullptr, &contact_descriptor_set_layout);
    if (result != VK_SUCCESS) return VulkanError(result);

    const VkPipelineLayoutCreateInfo pipeline_layout_info = {
        VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        nullptr,
        0u,
        1u,
        &contact_descriptor_set_layout,
        0u,
        nullptr,
    };
    result = procedures.create_pipeline_layout(
        device, &pipeline_layout_info, nullptr, &contact_pipeline_layout);
    if (result != VK_SUCCESS) return VulkanError(result);

    // The clear and apply passes are one shader (specialization constant 0 = pass).
    for (std::int32_t pass = 0; pass < 2; ++pass) {
      const VkSpecializationMapEntry entry = {0u, 0u, sizeof(std::int32_t)};
      const VkSpecializationInfo specialization = {1u, &entry, sizeof(pass), &pass};
      const auto pipeline_result = CreateComputePipeline(
          adapter_shaders::GetContactApplySpirv(), contact_pipeline_layout,
          pass == 0 ? &contact_clear_pipeline : &contact_apply_pipeline, &specialization);
      if (!pipeline_result.Succeeded()) return pipeline_result;
    }
#ifdef DETROIT_RT_POC
    CreateContactRtStats();  // not fatal: without it, no RT sun shadows
#endif
    CreateContactExtraStats();  // not fatal: without it, the extras are not counted
    // Shadow flicker filter (Dec 2 pm; all builds since the merge): not fatal (the mask goes straight to the apply
    // pass then).
    if (!CreateComputePipeline(adapter_shaders::GetContactHistorySpirv(), contact_pipeline_layout,
                               &contact_history_pipeline)
             .Succeeded()) {
      contact_history_pipeline = VK_NULL_HANDLE;
    }
    return Success();
  }

  // Dec 3 2026: the lamp / AO extras' counters (host-visible, coherent; zeroed once).
  void CreateContactExtraStats() {
    constexpr VkDeviceSize kBytes = kContactExtraStatWords * 4u;
    const VkBufferCreateInfo buffer_info = {
        VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0u, kBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VK_SHARING_MODE_EXCLUSIVE, 0u, nullptr};
    if (ssgi_procedures.create_buffer(device, &buffer_info, nullptr, &contact_extra_stats) != VK_SUCCESS) {
      contact_extra_stats = VK_NULL_HANDLE;
      return;
    }
    VkMemoryRequirements requirements = {};
    ssgi_procedures.get_buffer_memory_requirements(device, contact_extra_stats, &requirements);
    constexpr VkMemoryPropertyFlags kHost = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    // Video memory the CPU can map when there is some (GPU atomics into host memory cross the bus), else host memory.
    auto memory_type = FindMemoryType(requirements.memoryTypeBits, kHost | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (memory_type == std::numeric_limits<std::uint32_t>::max()) {
      memory_type = FindMemoryType(requirements.memoryTypeBits, kHost);
    }
    void* mapped = nullptr;
    const VkMemoryAllocateInfo allocate_info = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, requirements.size,
                                                memory_type};
    if (memory_type == std::numeric_limits<std::uint32_t>::max()
        || procedures.allocate_memory(device, &allocate_info, nullptr, &contact_extra_stats_memory) != VK_SUCCESS
        || ssgi_procedures.bind_buffer_memory(device, contact_extra_stats, contact_extra_stats_memory, 0u)
               != VK_SUCCESS
        || ssgi_procedures.map_memory(device, contact_extra_stats_memory, 0u, VK_WHOLE_SIZE, 0u, &mapped)
               != VK_SUCCESS) {
      if (contact_extra_stats_memory != VK_NULL_HANDLE) {
        procedures.free_memory(device, contact_extra_stats_memory, nullptr);
      }
      ssgi_procedures.destroy_buffer(device, contact_extra_stats, nullptr);
      contact_extra_stats = VK_NULL_HANDLE;
      contact_extra_stats_memory = VK_NULL_HANDLE;
      return;
    }
    std::memset(mapped, 0, kBytes);
    contact_extra_stats_mapped = static_cast<std::uint32_t*>(mapped);
  }

#ifdef DETROIT_RT_POC
  // RT sun shadows (Dec 2): the counters buffer (video memory the CPU maps when there is some).
  void CreateContactRtStats() {
    const VkBufferCreateInfo buffer_info = {
        VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0u, 128u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VK_SHARING_MODE_EXCLUSIVE, 0u, nullptr};
    if (ssgi_procedures.create_buffer(device, &buffer_info, nullptr, &contact_rt_stats) != VK_SUCCESS) {
      contact_rt_stats = VK_NULL_HANDLE;
      return;
    }
    VkMemoryRequirements requirements = {};
    ssgi_procedures.get_buffer_memory_requirements(device, contact_rt_stats, &requirements);
    constexpr VkMemoryPropertyFlags kHost = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    auto memory_type = FindMemoryType(requirements.memoryTypeBits, kHost | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (memory_type == std::numeric_limits<std::uint32_t>::max()) {
      memory_type = FindMemoryType(requirements.memoryTypeBits, kHost);
    }
    void* mapped = nullptr;
    const VkMemoryAllocateInfo allocate_info = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, requirements.size,
                                                memory_type};
    if (memory_type == std::numeric_limits<std::uint32_t>::max()
        || procedures.allocate_memory(device, &allocate_info, nullptr, &contact_rt_stats_memory) != VK_SUCCESS
        || ssgi_procedures.bind_buffer_memory(device, contact_rt_stats, contact_rt_stats_memory, 0u) != VK_SUCCESS
        || ssgi_procedures.map_memory(device, contact_rt_stats_memory, 0u, VK_WHOLE_SIZE, 0u, &mapped) != VK_SUCCESS) {
      if (contact_rt_stats_memory != VK_NULL_HANDLE) procedures.free_memory(device, contact_rt_stats_memory, nullptr);
      ssgi_procedures.destroy_buffer(device, contact_rt_stats, nullptr);
      contact_rt_stats = VK_NULL_HANDLE;
      contact_rt_stats_memory = VK_NULL_HANDLE;
      return;
    }
    static_assert(rt_poc::kShadowStatWords * 4u <= 128u);
    std::memset(mapped, 0, 128u);
    contact_rt_stats_mapped = static_cast<std::uint32_t*>(mapped);
  }

  // The trace pipeline for the RT scene's set layout (created once; a failure is final).
  [[nodiscard]] bool EnsureContactRtPipeline(VkDescriptorSetLayout scene_layout) const {
    if (contact_rt_failed || scene_layout == VK_NULL_HANDLE) return false;
    if (contact_rt_pipeline != VK_NULL_HANDLE) return contact_rt_scene_layout == scene_layout;
    const std::array<VkDescriptorSetLayout, 2u> layouts = {contact_descriptor_set_layout, scene_layout};
    const VkPipelineLayoutCreateInfo layout_info = {
        VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0u, 2u, layouts.data(), 0u, nullptr};
    if (procedures.create_pipeline_layout(device, &layout_info, nullptr, &contact_rt_layout) != VK_SUCCESS) {
      contact_rt_layout = VK_NULL_HANDLE;
      contact_rt_failed = true;
      return false;
    }
    if (!CreateComputePipeline(adapter_shaders::GetRtSunShadowSpirv(), contact_rt_layout, &contact_rt_pipeline)
             .Succeeded()
        || contact_rt_pipeline == VK_NULL_HANDLE) {
      contact_rt_pipeline = VK_NULL_HANDLE;
      contact_rt_failed = true;
      return false;
    }
    contact_rt_scene_layout = scene_layout;
    return true;
  }
#endif

  void DestroyContactObjects() {
    if (contact_extra_stats_mapped != nullptr && ssgi_procedures.unmap_memory != nullptr) {
      ssgi_procedures.unmap_memory(device, contact_extra_stats_memory);
    }
    contact_extra_stats_mapped = nullptr;
    if (contact_extra_stats != VK_NULL_HANDLE && ssgi_procedures.destroy_buffer != nullptr) {
      ssgi_procedures.destroy_buffer(device, contact_extra_stats, nullptr);
    }
    contact_extra_stats = VK_NULL_HANDLE;
    if (contact_extra_stats_memory != VK_NULL_HANDLE) procedures.free_memory(device, contact_extra_stats_memory, nullptr);
    contact_extra_stats_memory = VK_NULL_HANDLE;
#ifdef DETROIT_RT_POC
    if (contact_rt_pipeline != VK_NULL_HANDLE) procedures.destroy_pipeline(device, contact_rt_pipeline, nullptr);
    contact_rt_pipeline = VK_NULL_HANDLE;
    if (contact_rt_layout != VK_NULL_HANDLE) procedures.destroy_pipeline_layout(device, contact_rt_layout, nullptr);
    contact_rt_layout = VK_NULL_HANDLE;
    contact_rt_scene_layout = VK_NULL_HANDLE;
    if (contact_rt_stats_mapped != nullptr && ssgi_procedures.unmap_memory != nullptr) {
      ssgi_procedures.unmap_memory(device, contact_rt_stats_memory);
    }
    contact_rt_stats_mapped = nullptr;
    if (contact_rt_stats != VK_NULL_HANDLE && ssgi_procedures.destroy_buffer != nullptr) {
      ssgi_procedures.destroy_buffer(device, contact_rt_stats, nullptr);
    }
    contact_rt_stats = VK_NULL_HANDLE;
    if (contact_rt_stats_memory != VK_NULL_HANDLE) procedures.free_memory(device, contact_rt_stats_memory, nullptr);
    contact_rt_stats_memory = VK_NULL_HANDLE;
#endif
    for (auto& pipeline : contact_shadow_pipelines) {
      if (pipeline != VK_NULL_HANDLE) {
        procedures.destroy_pipeline(device, pipeline, nullptr);
        pipeline = VK_NULL_HANDLE;
      }
    }
    contact_shadow_pipeline_failed = {};
    for (auto* pipeline : {&contact_clear_pipeline, &contact_apply_pipeline, &contact_history_pipeline}) {
      if (*pipeline != VK_NULL_HANDLE) {
        procedures.destroy_pipeline(device, *pipeline, nullptr);
        *pipeline = VK_NULL_HANDLE;
      }
    }
    if (contact_pipeline_layout != VK_NULL_HANDLE) {
      procedures.destroy_pipeline_layout(device, contact_pipeline_layout, nullptr);
      contact_pipeline_layout = VK_NULL_HANDLE;
    }
    if (contact_descriptor_set_layout != VK_NULL_HANDLE) {
      procedures.destroy_descriptor_set_layout(device, contact_descriptor_set_layout, nullptr);
      contact_descriptor_set_layout = VK_NULL_HANDLE;
    }
    if (contact_sampler != VK_NULL_HANDLE) {
      procedures.destroy_sampler(device, contact_sampler, nullptr);
      contact_sampler = VK_NULL_HANDLE;
    }
    contact_available = false;
  }

  // The shadow pass for a Length preset; created on first use. A failure is
  // remembered (no retry every frame) and only disables contact shadows.
  [[nodiscard]] VkPipeline EnsureContactShadowPipeline(int length) const {
    const auto index =
        static_cast<std::size_t>(std::clamp(length, 0, contact::kLengthCount - 1));
    if (contact_shadow_pipelines[index] != VK_NULL_HANDLE) return contact_shadow_pipelines[index];
    if (contact_shadow_pipeline_failed[index]) return VK_NULL_HANDLE;
    const std::int32_t sample_count = contact::kSampleCounts[index];
    const VkSpecializationMapEntry entry = {0u, 0u, sizeof(std::int32_t)};
    const VkSpecializationInfo specialization = {1u, &entry, sizeof(sample_count),
                                                 &sample_count};
    VkPipeline pipeline = VK_NULL_HANDLE;
    if (!CreateComputePipeline(adapter_shaders::GetContactShadowsSpirv(),
                               contact_pipeline_layout, &pipeline, &specialization)
             .Succeeded()
        || pipeline == VK_NULL_HANDLE) {
      contact_shadow_pipeline_failed[index] = true;
      return VK_NULL_HANDLE;
    }
    contact_shadow_pipelines[index] = pipeline;
    return pipeline;
  }

  // Shaders at start (Dec 8 2026; the author: "precompile as much of the mod as possible", then "Now"): the pipelines this
  // runtime otherwise makes the first time a feature runs are made here, at device creation (the game's loading), so a
  // shader that changed in an update compiles during loading instead of freezing play (Dec 8 test: the changed RT sun
  // shadow shader took 691 ms mid-play). With the saved cache each costs well under a millisecond. Only with the saved
  // pipeline cache on (PipelineCacheFile, default 1).
  // - Contact Shadows: all three Length presets (kept: the same pipelines the pass would make).
  // - SSGI CORTAO: the shared prepass and the main pass for every even sample count (kept).
  // - RT sun shadows: the real layout needs the RT scene's set layout, made later by rt_poc; a copy of that layout with
  //   the same bindings (rt_poc.cpp EnsureScene, 11 bindings) puts the pipeline in the cache, then everything is
  //   destroyed. If rt_poc's bindings ever change, the copy just misses the cache (no harm).
  void PrewarmPipelines() const {
    if (pipeline_disk_cache::Get(device, get_device_proc_addr) == VK_NULL_HANDLE) return;
    const auto started = pipeline_disk_cache::NowUs();
    std::uint32_t made = 0u;
    if (contact_available) {
      for (int length = 0; length < contact::kLengthCount; ++length) {
        if (EnsureContactShadowPipeline(length) != VK_NULL_HANDLE) ++made;
      }
    }
    if (ssgi_available && EnsureSsgiCortaoShared()) {
      ++made;
      for (std::uint32_t samples = 2u; samples <= ssgi::kCortaoMaxSamples; samples += 2u) {
        if (EnsureSsgiCortaoMainPipeline(samples)) ++made;
      }
    }
#ifdef DETROIT_RT_POC
    if (contact_available && rt_poc::ReflectionDeviceReady()) {
      std::array<VkDescriptorSetLayoutBinding, 11> bindings = {};
      for (std::uint32_t i = 0u; i < bindings.size(); ++i) {
        bindings[i] = {i, i == 0u ? VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u,
                       VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
      }
      const VkDescriptorSetLayoutCreateInfo set_info = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr,
                                                        0u, static_cast<std::uint32_t>(bindings.size()),
                                                        bindings.data()};
      VkDescriptorSetLayout scene_copy = VK_NULL_HANDLE;
      VkPipelineLayout layout_copy = VK_NULL_HANDLE;
      VkPipeline pipeline_copy = VK_NULL_HANDLE;
      if (procedures.create_descriptor_set_layout(device, &set_info, nullptr, &scene_copy) == VK_SUCCESS) {
        const std::array<VkDescriptorSetLayout, 2u> layouts = {contact_descriptor_set_layout, scene_copy};
        const VkPipelineLayoutCreateInfo layout_info = {
            VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0u, 2u, layouts.data(), 0u, nullptr};
        if (procedures.create_pipeline_layout(device, &layout_info, nullptr, &layout_copy) == VK_SUCCESS) {
          if (CreateComputePipeline(adapter_shaders::GetRtSunShadowSpirv(), layout_copy, &pipeline_copy).Succeeded()
              && pipeline_copy != VK_NULL_HANDLE) {
            ++made;
            procedures.destroy_pipeline(device, pipeline_copy, nullptr);
          }
          procedures.destroy_pipeline_layout(device, layout_copy, nullptr);
        }
        procedures.destroy_descriptor_set_layout(device, scene_copy, nullptr);
      }
    }
#endif
    if (contact::g_log_hook != nullptr) {
      const std::string text = std::format("Detroit pipeline cache: made {} pipelines at start in {:.1f} ms", made,
                                           static_cast<double>(pipeline_disk_cache::NowUs() - started) / 1000.0);
      contact::g_log_hook(text.c_str());
    }
  }

  void DestroyContactResources(ContactResources* resources) const {
    if (resources == nullptr) return;
    if (resources->descriptor_pool != VK_NULL_HANDLE) {
      procedures.destroy_descriptor_pool(device, resources->descriptor_pool, nullptr);
    }
    if (resources->query_pool != VK_NULL_HANDLE
        && ssgi_procedures.destroy_query_pool != nullptr) {
      ssgi_procedures.destroy_query_pool(device, resources->query_pool, nullptr);
    }
    if (resources->constants_mapped != nullptr && ssgi_procedures.unmap_memory != nullptr) {
      ssgi_procedures.unmap_memory(device, resources->constants_memory);
    }
    if (resources->constants_buffer != VK_NULL_HANDLE
        && ssgi_procedures.destroy_buffer != nullptr) {
      ssgi_procedures.destroy_buffer(device, resources->constants_buffer, nullptr);
    }
    if (resources->constants_memory != VK_NULL_HANDLE) {
      procedures.free_memory(device, resources->constants_memory, nullptr);
    }
    DestroyImage(&resources->mask);
    DestroyImage(&resources->float_fallback);
    DestroyImage(&resources->uint_fallback);
    const bool failed = resources->failed;
    *resources = {};
    resources->failed = failed;
  }

  AdapterResult CreateContactResources(ScratchBundle* bundle, VkExtent2D extent) const {
    auto& resources = bundle->contact;
    resources.extent = extent;
    auto result = CreateImage(kSsgiScalarFormat, extent, &resources.mask);
    if (!result.Succeeded()) return result;
    result = CreateImage(kSsgiScalarFormat, {1u, 1u}, &resources.float_fallback);
    if (!result.Succeeded()) return result;
    result = CreateImage(VK_FORMAT_R32_UINT, {1u, 1u}, &resources.uint_fallback);
    if (!result.Succeeded()) return result;

    const VkBufferCreateInfo buffer_info = {
        VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        nullptr,
        0u,
        kContactConstantsBufferSize,
        // (Dec 3 2026: also a stand-in for the storage buffers below; the shader then reads none and writes none.)
        VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VK_SHARING_MODE_EXCLUSIVE,
        0u,
        nullptr,
    };
    VkResult vk_result = ssgi_procedures.create_buffer(
        device, &buffer_info, nullptr, &resources.constants_buffer);
    if (vk_result != VK_SUCCESS) return VulkanError(vk_result);
    VkMemoryRequirements requirements = {};
    ssgi_procedures.get_buffer_memory_requirements(
        device, resources.constants_buffer, &requirements);
    const auto memory_type = FindMemoryType(
        requirements.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (memory_type == std::numeric_limits<std::uint32_t>::max()) {
      return Fallback(AdapterDetail::kUnsupportedFormat);
    }
    const VkMemoryAllocateInfo memory_info = {
        VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, requirements.size, memory_type};
    vk_result = procedures.allocate_memory(
        device, &memory_info, nullptr, &resources.constants_memory);
    if (vk_result != VK_SUCCESS) return VulkanError(vk_result);
    vk_result = ssgi_procedures.bind_buffer_memory(
        device, resources.constants_buffer, resources.constants_memory, 0u);
    if (vk_result != VK_SUCCESS) return VulkanError(vk_result);
    vk_result = ssgi_procedures.map_memory(
        device, resources.constants_memory, 0u, VK_WHOLE_SIZE, 0u,
        &resources.constants_mapped);
    if (vk_result != VK_SUCCESS) return VulkanError(vk_result);

    if (ssgi_timing_available) {
      const VkQueryPoolCreateInfo query_info = {
          VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, nullptr, 0u, VK_QUERY_TYPE_TIMESTAMP, 2u, 0u};
      if (ssgi_procedures.create_query_pool(device, &query_info, nullptr, &resources.query_pool)
          != VK_SUCCESS) {
        resources.query_pool = VK_NULL_HANDLE;  // timing is optional
      }
    }

    const std::array<VkDescriptorPoolSize, 4u> pool_sizes = {{
        // + the flicker filter's history and motion (Dec 2 pm), the game's lighting split (Dec 2 evening), its material
        // info and the sun's light-array entry (item 5, same evening), the albedo, the light arrays, the cluster
        // buffers and the extras' counters (Dec 3), the copy from before the game's transparency pass (Dec 3)
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 12u},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 3u},
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 5u},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4u},
    }};
    const VkDescriptorPoolCreateInfo pool_info = {
        VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        nullptr,
        0u,
        1u,
        static_cast<std::uint32_t>(pool_sizes.size()),
        pool_sizes.data(),
    };
    vk_result = procedures.create_descriptor_pool(
        device, &pool_info, nullptr, &resources.descriptor_pool);
    if (vk_result != VK_SUCCESS) return VulkanError(vk_result);
    const VkDescriptorSetAllocateInfo allocate_info = {
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        nullptr,
        resources.descriptor_pool,
        1u,
        &contact_descriptor_set_layout,
    };
    vk_result = procedures.allocate_descriptor_sets(
        device, &allocate_info, &resources.descriptor_set);
    if (vk_result != VK_SUCCESS) return VulkanError(vk_result);

    // Stable descriptors: the mask (both ways) and the constants. The game's
    // depth and the prepared colour are written every frame.
    using Bindings = adapter_shaders::ContactBindings;
    const VkDescriptorImageInfo mask_storage = {VK_NULL_HANDLE, resources.mask.view,
                                                VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo mask_sampled = {contact_sampler, resources.mask.view,
                                                VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorBufferInfo constants = {resources.constants_buffer, 0u,
                                              sizeof(contact::Constants)};
    const std::array<VkWriteDescriptorSet, 3u> writes = {{
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, resources.descriptor_set,
         Bindings::kMaskOut, 0u, 1u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &mask_storage, nullptr,
         nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, resources.descriptor_set,
         Bindings::kMaskIn, 0u, 1u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &mask_sampled,
         nullptr, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, resources.descriptor_set,
         Bindings::kConstants, 0u, 1u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &constants,
         nullptr},
    }};
    procedures.update_descriptor_sets(
        device, static_cast<std::uint32_t>(writes.size()), writes.data(), 0u, nullptr);
#ifdef DETROIT_RT_POC
    // RT sun shadows: its block in the constants buffer and the shared counters.
    if (contact_rt_stats != VK_NULL_HANDLE) {
      const VkDescriptorBufferInfo rt_frame = {resources.constants_buffer, kContactRtFrameOffset, kContactRtFrameBytes};
      const VkDescriptorBufferInfo rt_stats = {contact_rt_stats, 0u, VK_WHOLE_SIZE};
      const std::array<VkWriteDescriptorSet, 2u> rt_writes = {{
          {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, resources.descriptor_set, Bindings::kRtFrame, 0u, 1u,
           VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &rt_frame, nullptr},
          {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, resources.descriptor_set, Bindings::kRtStats, 0u, 1u,
           VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &rt_stats, nullptr},
      }};
      procedures.update_descriptor_sets(device, static_cast<std::uint32_t>(rt_writes.size()), rt_writes.data(), 0u,
                                        nullptr);
    }
#endif
    resources.ready = true;
    return Success();
  }

  // The Black and White AO view's 5-second check (Dec 5 2026, test builds; contact_state.hpp g_bw_check).
  static void NoteBwViewCall() {
    const std::uint64_t now = ssgi::NowMs();
    const std::uint64_t last = contact::g_bw_last_call_ms.exchange(now, std::memory_order_relaxed);
    if (last != 0u && now >= last) {
      const auto gap = static_cast<std::uint32_t>(std::min<std::uint64_t>(now - last, 0xFFFFFFFFu));
      if (gap > contact::g_bw_check[10].load(std::memory_order_relaxed)) {
        contact::g_bw_check[10].store(gap, std::memory_order_relaxed);
      }
      if (gap > 50u) contact::g_bw_check[11].fetch_add(1u, std::memory_order_relaxed);
    }
    contact::g_bw_check[0].fetch_add(1u, std::memory_order_relaxed);
    const std::uint64_t window = contact::g_bw_window_ms.load(std::memory_order_relaxed);
    if (window == 0u || now < window) {
      contact::g_bw_window_ms.store(now, std::memory_order_relaxed);
      return;
    }
    if (now - window < 5000u) return;
    contact::g_bw_window_ms.store(now, std::memory_order_relaxed);
    std::array<std::uint32_t, 12u> c = {};
    for (std::size_t i = 0u; i < c.size(); ++i) c[i] = contact::g_bw_check[i].exchange(0u, std::memory_order_relaxed);
    char text[512];
    std::snprintf(text, sizeof(text),
                  "Detroit AO view check (%.1f s): contact pass calls %u; apply passes %u (no material info: %u); "
                  "skipped: off %u, waiting for camera %u, no sun %u, unavailable %u, waiting for upscaler %u, "
                  "other %u; longest gap between calls %u ms, gaps over 50 ms %u",
                  static_cast<double>(now - window) / 1000.0, c[0], c[8], c[9], c[1], c[2], c[3], c[5], c[6],
                  c[4] + c[7], c[10], c[11]);
    if (contact::g_log_hook != nullptr) contact::g_log_hook(text);
  }

  // Records the contact-shadow passes on the prepared colour: clear the mask,
  // Bend's shadow pass toward the sun, then darken (or a debug view).
  // Preconditions: bundle->color is in GENERAL, last written by compute.
  void RecordContactShadows(ScratchBundle* bundle, const AdapterPrepareInfo& prepare_info) const {
    const gpu_crash::Scope crash_mark(bundle->command_buffer, gpu_crash::Pass::kContact);
    using contact::Status;
    const auto set_status = [](Status status) {
      contact::g_status.store(static_cast<std::uint32_t>(status), std::memory_order_relaxed);
      bug_watch::NoteStatus(static_cast<std::uint32_t>(status));  // test build only (Dec 7 2026)
      if (status != Status::kActive && status != Status::kActiveNoSun) {
        if (contact::g_rt_ao_bw_view.load(std::memory_order_relaxed)) {
          const auto index = 1u + std::min<std::uint32_t>(static_cast<std::uint32_t>(status), 6u);
          contact::g_bw_check[index].fetch_add(1u, std::memory_order_relaxed);
        }
        contact::g_gpu_time_ms.store(0.f, std::memory_order_relaxed);
        contact::g_shadow_map_used.store(false, std::memory_order_relaxed);
      }
    };
    const bool bend_wanted = contact::g_enabled.load(std::memory_order_relaxed);
    // Dec 3 2026 (the author: "1 2 and 3"): Lamp Shadows (with the contact shadows), Micro-Shadows and Coloured AO Bounce
    // (Ambient Occlusion menu) run in the apply pass, also with the contact shadows off or without a sun. All Off by
    // default; all need Material Colors (the game's lighting split and material info).
    const bool lamps_wanted = bend_wanted && contact::g_lamps.load(std::memory_order_relaxed);
    const bool micro_wanted = contact::g_micro_shadows.load(std::memory_order_relaxed);
    const bool bounce_wanted = contact::g_ao_bounce.load(std::memory_order_relaxed);
    // RT AO's Black and White AO view (Dec 5 2026, contact_state.hpp): runs the apply pass like the extras.
    const bool ao_bw_view = contact::g_rt_ao_bw_view.load(std::memory_order_relaxed);
    const bool extras_wanted = lamps_wanted || micro_wanted || bounce_wanted || ao_bw_view;
    if (kTestLogs && ao_bw_view) NoteBwViewCall();
#ifdef DETROIT_RT_POC
    // RT sun shadows (Dec 2): the same passes with the mask traced in the RT scene; they run with the contact
    // shadows off too (RT effects stand alone; this is shared plumbing).
    const bool rt_wanted = rt_poc::ShadowsEnabled() && contact_rt_stats != VK_NULL_HANDLE && !contact_rt_failed;
#else
    constexpr bool rt_wanted = false;
#endif
    if (!bend_wanted && !rt_wanted && !extras_wanted) {
      set_status(Status::kOff);
      return;
    }
    if (!contact_available || bundle->contact.failed) {
      set_status(Status::kUnavailable);
      return;
    }
    // The main camera's projection (shared with SSGI) and the sun, both from
    // the layer's S_PASS capture.
    const auto camera_tick = ssgi::g_camera_tick_ms.load(std::memory_order_relaxed);
    const auto now = ssgi::NowMs();
    float tan_x = ssgi::g_tan_half_fov_x.load(std::memory_order_relaxed);
    float tan_y = ssgi::g_tan_half_fov_y.load(std::memory_order_relaxed);
    float near_plane = ssgi::g_near.load(std::memory_order_relaxed);
    float depth_c = ssgi::g_depth_c.load(std::memory_order_relaxed);
    // The frame's own camera when the layer matched one (Dec 2 2026 code review, all builds since the merge): the last
    // "main camera" capture is sometimes another view of the same size (logged: fov 27.87 / 24.37 / 27.87 deg within
    // 115 ms).
    const auto& frame_camera = contact::t_frame_camera;
    const bool frame_projection = frame_camera.valid && frame_camera.projection[0] > 0.f
                                  && frame_camera.projection[5] > 0.f && frame_camera.projection[14] > 0.f
                                  && frame_camera.projection[10] > 0.f && std::isfinite(frame_camera.projection[0])
                                  && std::isfinite(frame_camera.projection[5]);
    if (frame_projection) {
      tan_x = 1.f / frame_camera.projection[0];
      tan_y = 1.f / frame_camera.projection[5];
      near_plane = frame_camera.projection[14];
      depth_c = frame_camera.projection[10];
    }
    contact::Sun sun = {};
    // Slow frames (Dec 7 2026, contact_state.hpp CopySun): a capture since the previous pass is this frame's.
    const auto prev_pass_ms = contact::g_prev_pass_ms.exchange(now, std::memory_order_acq_rel);
    const bool camera_this_frame = prev_pass_ms != 0u && camera_tick >= prev_pass_ms && now >= camera_tick
                                   && now - camera_tick <= contact::kSunFrameMaxMs;
    if (camera_tick == 0u || now < camera_tick
        || (!camera_this_frame && now - camera_tick > ssgi::kCameraMaxAgeMs)
        || !(tan_x > 0.f) || !(tan_y > 0.f) || !(near_plane > 0.f) || !(depth_c > 0.f)
        || !std::isfinite(tan_x) || !std::isfinite(tan_y) || !contact::CopySun(&sun, now, prev_pass_ms)) {
      set_status(Status::kWaitingForCamera);
      return;
    }
    // Without a sun (indoors, night) the extras still run (Dec 3 2026); the sun's own passes do not.
    const bool sun_on = sun.active;
    if (!sun_on) {
#ifdef DETROIT_RT_POC
      if (rt_wanted) rt_poc::NoteShadowFrame(nullptr, false, false, false);
#endif
      if (!extras_wanted) {
        set_status(Status::kNoSun);
        return;
      }
    }
    // Which sun constants fit this frame (Dec 2 2026; release test at 17:31: the Sun Visibility view flickered). The
    // shadow cascades are fitted to the camera every frame, so only this frame's own S_PASS matrices match the shadow
    // map the game drew this frame. camera_state:
    //   4 this frame's own sun, from the camera snapshot matched by its jitter (the normal case; image views and
    //     layouts stay the last published capture's: the snapshots have none);
    //   1 the last capture was this frame's camera; 2 an older frame of it (moved into this frame: the cascades may be
    //     off by their snapping); 3 another view (another field of view or direction: its cascades fit another
    //     frustum, so the last capture of this frame's camera is used again, moved, when there is one);
    //   0 no frame camera (the last capture as it is).
    // (Until the merge the last capture was always used as it is; after it, moved into the frame camera but without
    // the field-of-view check.)
    int camera_state = 0;
    {
      static contact::Sun last_main = {};  // the last capture of the frame's own camera (one device, one recorder)
      static bool last_main_valid = false;
      if (frame_projection && frame_camera.sun.active) {
        contact::Sun own = frame_camera.sun;
        for (int i = 0; i < 2; ++i) {
          own.shadow_views[i] = sun.shadow_views[i];
          own.shadow_layouts[i] = sun.shadow_layouts[i];
        }
        own.shadow_generation = sun.shadow_generation;  // Dec 3 2026 review (item 7): it goes with the views
        sun = own;
        camera_state = 4;
      } else if (frame_projection && sun.capture_view_known) {
        float largest = 0.f;
        for (int i = 0; i < 16; ++i) largest = std::max(largest, std::abs(sun.capture_view[i] - frame_camera.view[i]));
        float turn = 0.f;  // the largest difference of the rotation part
        for (int column = 0; column < 3; ++column) {
          for (int row = 0; row < 3; ++row) {
            turn = std::max(turn, std::abs(sun.capture_view[column * 4 + row] - frame_camera.view[column * 4 + row]));
          }
        }
        const float p00 = sun.capture_projection[0];
        const float p11 = sun.capture_projection[1];
        const bool same_projection = p00 > 0.f && p11 > 0.f
                                     && std::abs(p00 - frame_camera.projection[0]) <= 0.005f * frame_camera.projection[0]
                                     && std::abs(p11 - frame_camera.projection[5]) <= 0.005f * frame_camera.projection[5];
        if (!same_projection || turn >= 0.05f) {
          camera_state = 3;
          contact::Sun again = last_main;
          if (last_main_valid && contact::FrameCameraSun(&again, frame_camera)) {
            for (int i = 0; i < 2; ++i) {
              again.shadow_views[i] = sun.shadow_views[i];
              again.shadow_layouts[i] = sun.shadow_layouts[i];
            }
            again.shadow_generation = sun.shadow_generation;  // Dec 3 2026 review (item 7): it goes with the views
            sun = again;
          } else {
            (void)contact::FrameCameraSun(&sun, frame_camera);
          }
        } else {
          last_main = sun;
          last_main_valid = true;
          if (contact::FrameCameraSun(&sun, frame_camera)) camera_state = largest <= 1e-4f ? 1 : 2;
        }
      }
    }
    {
      // The 10-second check line (all builds): where the sun came from, the game's shadow map, and how the sun turned.
      struct Check {
        std::uint64_t start_ms = 0u;
        std::uint32_t frames = 0u, turns = 0u, outliers = 0u, map_usable = 0u;
        std::uint32_t map_destroyed = 0u;  // Dec 3 2026 review (item 7): held views the game had destroyed since
        std::array<std::uint32_t, 5> states = {};
        float turn_max = 0.f, outlier_max = 0.f;
        std::array<float, 3> prev1 = {}, prev2 = {};
        std::uint32_t have = 0u;
      };
      static Check check;
      const auto angle = [](const float* a, const float* b) {
        const float d = std::clamp(a[0] * b[0] + a[1] * b[1] + a[2] * b[2], -1.f, 1.f);
        return std::acos(d) * 57.2957795f;
      };
      if (check.start_ms == 0u) check.start_ms = now;
      if (sun_on) {  // (Dec 3 2026: the extras also run without a sun)
        ++check.frames;
        ++check.states[static_cast<std::size_t>(std::clamp(camera_state, 0, 4))];
        if (sun.shadow_constants && sun.shadow_views[0] != 0u) {
          if (contact::ShadowMapsCurrent(sun)) {
            ++check.map_usable;
          } else {
            ++check.map_destroyed;
          }
        }
        if (check.have >= 1u) {
          const float step = angle(sun.direction, check.prev1.data());
          if (step > 2.f) {
            ++check.turns;
            check.turn_max = std::max(check.turn_max, step);
          }
          if (check.have >= 2u) {
            const float away = angle(check.prev1.data(), check.prev2.data());
            if (away > 2.f && angle(sun.direction, check.prev2.data()) < 0.5f * away) {
              ++check.outliers;
              check.outlier_max = std::max(check.outlier_max, away);
            }
          }
        }
        check.prev2 = check.prev1;
        check.prev1 = {sun.direction[0], sun.direction[1], sun.direction[2]};
        check.have = std::min(check.have + 1u, 2u);
      }
      if (now >= check.start_ms + 10000u) {
        if (contact::g_log_hook != nullptr && check.frames != 0u) {
          const std::string text = std::format(
              "Detroit contact check ({} frames): sun from this frame's snapshot {}, the last capture: same camera {}, "
              "an older frame {}, another view {} (the last of this camera reused when known), no frame camera {}; "
              "game shadow map usable {} (dropped: destroyed by the game {}); sun turned over 2 deg {} times (largest "
              "{:.1f}), one-frame outliers {} (largest {:.1f}); shadow maps kept from an earlier capture of the same "
              "frame {}, frames that held last frame's shadows for want of the map {}; sun steadied {} frames (world-space "
              "wobble under 3 deg, largest {:.2f} deg); the sun's zone entry: this frame's {}, kept from up to 250 ms "
              "ago {}, none {}",
              check.frames, check.states[4], check.states[1], check.states[2], check.states[3], check.states[0],
              check.map_usable, check.map_destroyed, check.turns, check.turn_max, check.outliers, check.outlier_max,
              contact::g_maps_kept.exchange(0u, std::memory_order_relaxed),
              contact::g_map_hold_frames.exchange(0u, std::memory_order_relaxed),
              contact::g_sun_steadied.exchange(0u, std::memory_order_relaxed),
              static_cast<float>(contact::g_sun_steadied_max_mdeg.exchange(0u, std::memory_order_relaxed)) / 1000.f,
              contact::g_light0_fresh.exchange(0u, std::memory_order_relaxed),
              contact::g_light0_kept.exchange(0u, std::memory_order_relaxed),
              contact::g_light0_none.exchange(0u, std::memory_order_relaxed));
          contact::g_log_hook(text.c_str());
        }
        const auto keep1 = check.prev1;
        const auto keep2 = check.prev2;
        const auto keep_have = check.have;
        check = {};
        check.start_ms = now;
        check.prev1 = keep1;
        check.prev2 = keep2;
        check.have = keep_have;
      }
    }
#ifdef DETROIT_RT_POC
    // Sun direction check (research builds, Dec 2 ~3:10 pm; the author: black, then white flicker with RT sun shadows):
    // counts the frames whose sun turned from the frame before and the one-frame outliers. Without a frame camera a
    // jump holds this frame (the flicker filter keeps last frame's shadows; normal_info.z negative below).
    // The sun in world space for the check (Dec 5 2026, review Fix 20): through the camera whose view space it is in
    // (the frame camera after FrameCameraSun, states 1-4; the capture's own camera as it is, state 0).
    const float* sun_basis = nullptr;
    if (camera_state != 0 && frame_camera.valid) {
      sun_basis = frame_camera.view;
    } else if (camera_state == 0 && sun.capture_view_known) {
      sun_basis = sun.capture_view;
    }
    float sun_world[3] = {0.f, 0.f, 0.f};
    if (sun_basis != nullptr) {
      for (int c = 0; c < 3; ++c) {
        sun_world[c] = sun_basis[c * 4 + 0] * sun.direction[0] + sun_basis[c * 4 + 1] * sun.direction[1]
                       + sun_basis[c * 4 + 2] * sun.direction[2];
      }
    }
    const bool sun_hold = rt_wanted && sun_on
                          && rt_poc::NoteSunDirection(sun.direction, camera_state,
                                                      sun_basis != nullptr ? sun_world : nullptr);
    // Steady sun (Dec 7 2026; the author: "do a full review of the sun shadow RT code to improve it, and improve
    // stability"): the sun does not move between frames, but its direction is read from the game's cascade matrix and
    // moved through a camera, so it can wobble a little (a camera a frame off, rounding). Small world-space changes
    // (under kSteadyDegrees) are followed slowly (kSteadyFollow per frame: time of day still moves it); a bigger one
    // (a new scene) is taken at once. The view-space direction is rebuilt from the steady one with the same camera, so
    // every shadow ray this frame uses it.
    if (sun_on && sun_basis != nullptr) {
      constexpr float kSteadyDegrees = 3.f;
      constexpr float kSteadyFollow = 0.05f;
      static float steady[3] = {0.f, 0.f, 0.f};
      static bool have_steady = false;
      const float length = std::sqrt(sun_world[0] * sun_world[0] + sun_world[1] * sun_world[1]
                                     + sun_world[2] * sun_world[2]);
      if (std::isfinite(length) && length > 1e-6f) {
        const float world[3] = {sun_world[0] / length, sun_world[1] / length, sun_world[2] / length};
        const float d = std::clamp(world[0] * steady[0] + world[1] * steady[1] + world[2] * steady[2], -1.f, 1.f);
        const float degrees = std::acos(d) * 57.2957795f;
        if (!have_steady || !(degrees < kSteadyDegrees)) {
          for (int c = 0; c < 3; ++c) steady[c] = world[c];
          have_steady = true;
        } else {
          float mixed[3];
          for (int c = 0; c < 3; ++c) mixed[c] = steady[c] + (world[c] - steady[c]) * kSteadyFollow;
          const float m = std::sqrt(mixed[0] * mixed[0] + mixed[1] * mixed[1] + mixed[2] * mixed[2]);
          if (m > 1e-6f) {
            for (int c = 0; c < 3; ++c) steady[c] = mixed[c] / m;
          }
          contact::g_sun_steadied.fetch_add(1u, std::memory_order_relaxed);
          const auto milli = static_cast<std::uint32_t>(degrees * 1000.f);
          auto seen = contact::g_sun_steadied_max_mdeg.load(std::memory_order_relaxed);
          while (milli > seen
                 && !contact::g_sun_steadied_max_mdeg.compare_exchange_weak(seen, milli, std::memory_order_relaxed)) {
          }
        }
        // Back into the view space of sun_basis (a rotation: its transpose undoes it).
        float view[3];
        for (int k = 0; k < 3; ++k) {
          view[k] = sun_basis[0 * 4 + k] * steady[0] + sun_basis[1 * 4 + k] * steady[1] + sun_basis[2 * 4 + k] * steady[2];
        }
        const float v = std::sqrt(view[0] * view[0] + view[1] * view[1] + view[2] * view[2]);
        if (std::isfinite(v) && v > 1e-6f) {
          for (int k = 0; k < 3; ++k) sun.direction[k] = view[k] / v;
        }
      }
    }
#else
    (void)camera_state;
#endif

    const VkExtent2D extent = {prepare_info.render_width, prepare_info.render_height};
    auto& resources = bundle->contact;
    if (!resources.ready || resources.extent.width != extent.width
        || resources.extent.height != extent.height) {
      DestroyContactResources(&resources);
      if (!CreateContactResources(bundle, extent).Succeeded()) {
        DestroyContactResources(&resources);
        resources.failed = true;
        set_status(Status::kUnavailable);
        return;
      }
    }
    // RT sun shadows: the last finished RT scene (its view step is written when the game submits this command
    // buffer) and the trace pipeline; else Bend's pass when the contact shadows are on.
    bool use_rt = false;
    VkDescriptorSet rt_scene_set = VK_NULL_HANDLE;
#ifdef DETROIT_RT_POC
    bool rt_scene_ok = false;
    if (rt_wanted && sun_on) {
      rt_poc::AoSceneInfo scene_info;
      rt_scene_ok = rt_poc::TakeSceneForPass(
          prepare_info.command_buffer, static_cast<std::byte*>(resources.constants_mapped) + kContactRtFrameOffset,
          &scene_info);
      if (rt_scene_ok && scene_info.set != VK_NULL_HANDLE && EnsureContactRtPipeline(scene_info.set_layout)) {
        use_rt = true;
        rt_scene_set = scene_info.set;
      }
    }
    // The counters the GPU added since the last frame read (the frames before this one).
    const auto note_rt_frame = [&]() {
      if (!rt_wanted) return;
      std::array<std::uint32_t, rt_poc::kShadowStatWords> deltas = {};
      if (contact_rt_stats_mapped != nullptr) {
        for (std::size_t i = 0u; i < deltas.size(); ++i) {
          const std::uint32_t value = contact_rt_stats_mapped[i];
          deltas[i] = value - contact_rt_stats_last[i];
          contact_rt_stats_last[i] = value;
        }
      }
      // Without a sun this frame was counted already (the no-sun note above; until Dec 4 2026 it was counted a
      // second time here as "without a finished scene"): only the counters are taken.
      if (sun_on) rt_poc::NoteShadowFrame(deltas.data(), true, true, rt_scene_ok);
      if (sun_on && rt_scene_ok) bug_watch::NoteRtShare(deltas[8], deltas[9]);  // test build only (Dec 7 2026)
    };
#else
    const auto note_rt_frame = []() {};
#endif
    VkPipeline shadow_pipeline = VK_NULL_HANDLE;
    // RT shadows wanted, but no finished scene this frame (a scene change or a world restart): with the flicker filter
    // on, the history and apply passes still run in "hold" (last frame's shadows, moved with the motion vectors) and
    // no mask is traced. Until the Dec 2 2026 code review the pass stopped here, so RT shadows blinked off (white).
    bool no_scene_hold = false;
    bool bend_run = false;  // Bend's pass traces the sun's mask this frame (Dec 3 2026: named; the extras run without)
    // RT sun shadows wanted but no finished scene this frame, with the flicker filter on (Dec 7 2026, bug watch: with
    // the contact shadows also on, these frames switched to Bend's pass for 1-3 frames and back, 18 times in 43 min):
    // hold last frame's RT shadows instead, as with the contact shadows off.
#ifdef DETROIT_RT_POC
    const bool rt_hold_wanted = rt_wanted && sun_on && rt_poc::ShadowFilterEnabled();
#else
    constexpr bool rt_hold_wanted = false;
#endif
    if (!use_rt) {
      if (!bend_wanted || !sun_on || rt_hold_wanted) {
#ifdef DETROIT_RT_POC
        no_scene_hold = rt_hold_wanted;
#endif
        if (!no_scene_hold && !extras_wanted) {
          note_rt_frame();
          set_status(Status::kActive);  // RT shadows wanted, no finished scene yet: nothing this frame
          return;
        }
      } else {
        shadow_pipeline = EnsureContactShadowPipeline(contact::g_length.load(std::memory_order_relaxed));
        if (shadow_pipeline == VK_NULL_HANDLE) {
          set_status(Status::kUnavailable);
          return;
        }
        bend_run = true;
      }
    }

    // The sun's screen position: Detroit's projection times (direction, 0) in
    // the game's view space (the camera looks down -z): x' = x / tan_x,
    // y' = y / tan_y, z' = depth_c * z, w' = -z.
    // Detroit's images are stored bottom-up (row 0 = the bottom of the view;
    // only the final image is flipped for display), while Bend's formula maps
    // clip y up to row 0, so y' is negated. With y' as is, the light landed
    // mirrored below the horizon and all ground read as shadowed (seen in game
    // and reproduced in a CPU simulation of the shader).
    const float* to_sun = sun.direction;
    contact::DispatchList list = {};
    contact::FoldedDispatch folded = {};
    if (sun_on) {
      const float light_projection[4] = {to_sun[0] / tan_x, -to_sun[1] / tan_y,
                                         depth_c * to_sun[2], -to_sun[2]};
      const int viewport[2] = {static_cast<int>(extent.width), static_cast<int>(extent.height)};
      const int min_bounds[2] = {0, 0};
      list = contact::BuildDispatchList(light_projection, viewport, min_bounds, viewport);
      folded = contact::FoldDispatchList(list);
    }
    if (bend_run && (folded.count == 0 || folded.total_groups == 0u)) bend_run = false;
    if (!use_rt && !no_scene_hold && !bend_run && !extras_wanted) {
      set_status(Status::kActive);  // nothing on screen can be shadowed
      return;
    }

    // Debug views: 1 Shadow Mask, 2 Darkening, 3 Edge Mask, 4 Wave Index,
    // 5 Sun Visibility. Edge Mask and Wave Index are written into the mask by
    // Bend's shader. Apply views: 0 normal, 1 mask, 2 darkening, 3 sun visibility.
    int debug_view = std::clamp(contact::g_debug_view.load(std::memory_order_relaxed), 0,
                                contact::kDebugViewCount - 1);
#ifdef DETROIT_RT_POC
    // RT sun shadows use their own view (RT settings window, Dec 2 pm): 1 mask, 2 darkening, 3 sun visibility.
    if (use_rt || no_scene_hold) {
      const int rt_view = rt_poc::ShadowView();
      debug_view = rt_view == 1 ? 1 : (rt_view == 2 ? 2 : (rt_view == 3 ? 5 : 0));
    }
#endif
    // Contact shadows off (only Coloured Bounce runs): their Debug View is hidden in the menu, so a view left selected
    // there must not show (Dec 3 2026 review).
    if (!bend_wanted && !use_rt && !no_scene_hold) debug_view = 0;
    const std::int32_t shadow_debug = debug_view == 3 ? 1 : (debug_view == 4 ? 3 : 0);
    // (Dec 3 2026: 6 Lamp Shadows -> apply view 4, 7 AO Bounce / Micro-Shadows -> 5, 8 Glass Layer -> 6.)
    const float apply_view = ao_bw_view        ? 7.f  // Black and White AO (Dec 5 2026)
                             : debug_view == 2 ? 2.f
                             : debug_view == 5 ? 3.f
                             : debug_view == 6 ? 4.f
                             : debug_view == 7 ? 5.f
                             : debug_view == 8 ? 6.f
                             : debug_view != 0 ? 1.f
                                               : 0.f;

    // The game's sun shadow maps, when the layer found them for this view and
    // they are in a layout a shader may read (the one the game samples them in).
    const auto readable_layout = [](std::uint32_t layout) {
      switch (static_cast<VkImageLayout>(layout)) {
        case VK_IMAGE_LAYOUT_GENERAL:
        case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL:
        case VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL:
        case VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL:
        case VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL:
        case VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL:
          return true;
        default:
          return false;
      }
    };
    // And only while neither view nor its image was destroyed by the game since the layer looked the views up (Dec 3
    // 2026 review, item 7; contact::ShadowMapsCurrent, bumped by the layer's shadow-map guard): a destroyed one would
    // read freed memory on the GPU (a fault, the same kind as the Eden Club crash). Checked once here, at record time;
    // the frame then has no shadow map (the stand-in view below, no sun darkening this frame), as when none was found,
    // until the next capture publishes the game's new views (usually the next frame).
    const bool maps_current = contact::ShadowMapsCurrent(sun);
    const bool use_cascades = maps_current && sun.shadow_constants && sun.shadow_views[0] != 0u
                              && readable_layout(sun.shadow_layouts[0]);
    const bool use_static = use_cascades && sun.static_enabled && sun.shadow_views[1] != 0u
                            && readable_layout(sun.shadow_layouts[1]);
    contact::g_shadow_map_used.store(use_cascades, std::memory_order_relaxed);
    // Dec 7 2026 (the author: RT sun shadows flickered; the Sun Visibility view flickered over the whole screen): a frame
    // with the sun but without the game's shadow map has no sun share in the apply pass, so all sun darkening vanished
    // for that frame. With the Flicker Filter on, such a frame now holds last frame's darkening (moved with the motion
    // vectors), at most kMapHoldFrames in a row (longer: the game really dropped its sun shadows).
    constexpr std::uint32_t kMapHoldFrames = 6u;
    static std::uint32_t map_missing_run = 0u;
    const bool map_missing = sun_on && !use_cascades;
    map_missing_run = map_missing ? map_missing_run + 1u : 0u;
    const bool map_hold = map_missing && map_missing_run <= kMapHoldFrames;
    if (map_hold) contact::g_map_hold_frames.fetch_add(1u, std::memory_order_relaxed);
#ifdef DETROIT_RT_POC
    {
      // Shadow-map check (Dec 2 pm; the author's park picture: "a big shadow popped in for a second on the ground"):
      // frames where the game's sun shadow map was not usable here, and why; and how often its view changed. Without
      // it the apply pass used to treat the sun as reaching everywhere (now: no darkening that frame).
      static std::atomic<std::uint32_t> frames{0u}, used{0u}, no_constants{0u}, no_view{0u}, unreadable{0u},
          view_changes{0u}, static_used{0u}, destroyed{0u};
      static std::atomic<std::uint64_t> last_view{0u};
      static std::atomic<std::uint32_t> last_unreadable_layout{0u};
      static std::atomic<std::uint64_t> last_log_ms{0u};
      frames.fetch_add(1u, std::memory_order_relaxed);
      if (use_cascades) used.fetch_add(1u, std::memory_order_relaxed);
      if (use_static) static_used.fetch_add(1u, std::memory_order_relaxed);
      if (!sun.shadow_constants) {
        no_constants.fetch_add(1u, std::memory_order_relaxed);
      } else if (sun.shadow_views[0] == 0u) {
        no_view.fetch_add(1u, std::memory_order_relaxed);
      } else if (!maps_current) {
        destroyed.fetch_add(1u, std::memory_order_relaxed);  // Dec 3 2026 review (item 7)
      } else if (!readable_layout(sun.shadow_layouts[0])) {
        unreadable.fetch_add(1u, std::memory_order_relaxed);
        last_unreadable_layout.store(sun.shadow_layouts[0], std::memory_order_relaxed);
      }
      if (sun.shadow_views[0] != 0u && last_view.exchange(sun.shadow_views[0], std::memory_order_relaxed)
                                           != sun.shadow_views[0]) {
        view_changes.fetch_add(1u, std::memory_order_relaxed);
      }
      const auto log_now = ssgi::NowMs();
      const auto last = last_log_ms.load(std::memory_order_relaxed);
      if (last == 0u) {
        last_log_ms.store(log_now, std::memory_order_relaxed);
      } else if (log_now - last >= 5000u) {
        last_log_ms.store(log_now, std::memory_order_relaxed);
        // The counters reset every 5 s in every build; the line is test build only (Dec 3 2026).
        const std::string text =
            std::format("shadow map check: {} frames; the game's sun shadow map usable on {} (static map {}); "
                        "not usable: no constants {}, no view {}, destroyed by the game since it was found {}, in an "
                        "unreadable layout {} (last {}); its view changed {} times",
                        frames.exchange(0u), used.exchange(0u), static_used.exchange(0u), no_constants.exchange(0u),
                        no_view.exchange(0u), destroyed.exchange(0u), unreadable.exchange(0u),
                        last_unreadable_layout.load(), view_changes.exchange(0u));
        if constexpr (renodx::games::detroitbecomehuman::kTestLogs) rt_poc::LogText(text);
      }
    }
#endif

    // Game normals captured at this frame's SSR pass (only while Replace Game
    // SSR runs); the depth-rebuilt normals are used otherwise.
    VkImageView game_normals_view = VK_NULL_HANDLE;
    {
      const auto normal_tick = sssr::g_normal_tick_ms.load(std::memory_order_acquire);
      const auto normal_view = sssr::g_normal_view.load(std::memory_order_relaxed);
      if (normal_view != 0u && normal_tick != 0u && now >= normal_tick
          && now - normal_tick <= sssr::GapLimitMs(ssgi::kHistoryMaxGapMs)) {
        game_normals_view = reinterpret_cast<VkImageView>(normal_view);
      }
    }
    const float width = static_cast<float>(extent.width);
    const int split_percent =
        std::clamp(ssgi::g_split_percent.load(std::memory_order_relaxed), 0, 95);
    const float split_pixels =
        split_percent > 0 ? std::floor(width * static_cast<float>(split_percent) * 0.01f) : 0.f;

    // Strength: RT sun shadows use their own (RT settings window, Dec 2 pm); contact shadows the menu's.
    float shadow_strength =
        bend_wanted ? std::clamp(contact::g_strength.load(std::memory_order_relaxed), 0.f, 1.f) : 1.f;
    // Shadow flicker filter (Dec 2 pm; detroit_contact_history): the mask's history over frames, and how fast the
    // darkening may change. RT sun shadows: the RT window's Flicker Filter (research builds). Bend's contact shadows:
    // the Contact Shadows menu's Flicker Filter (all builds since the Dec 2 2026 merge; Off by default).
    bool filter_wanted = contact::g_filter.load(std::memory_order_relaxed);
    float fade_limit = contact::kFilterFadeLimit;
    bool filter = false;
    bool filter_history_valid = false;
    // The history images always exist, in every build: the apply shader declares binding 11 (it writes the darkening
    // it used while the filter runs), so that descriptor must always be valid. Until the Dec 2 2026 code review they
    // were made in research builds only, so a release built from this tree would have run with binding 11 empty.
    const bool history_ready = EnsureContactHistory(extent);
    if (!history_ready) {
      set_status(Status::kUnavailable);
      return;
    }
#ifdef DETROIT_RT_POC
    if (use_rt || no_scene_hold) {
      shadow_strength = rt_poc::ShadowStrength();
      filter_wanted = rt_poc::ShadowFilterEnabled();
      fade_limit = rt_poc::ShadowFadeLimit();
    }
#endif
    filter = filter_wanted && contact_history_pipeline != VK_NULL_HANDLE
             && prepare_info.motion_vectors.image_view != 0u && debug_view != 3 && debug_view != 4
             && (bend_run || use_rt || no_scene_hold);  // (Dec 3 2026: no sun mask this frame, nothing to filter)
    if (filter) {
      const auto filter_now = ssgi::NowMs();
      filter_history_valid = contact_history.valid
                             && contact_history.initialized[contact_history.write_index ^ 1u]
                             && !prepare_info.history_reset && filter_now >= contact_history.last_tick_ms
                             && filter_now - contact_history.last_tick_ms <= sssr::GapLimitMs(ssgi::kHistoryMaxGapMs);
    }
    // The game's lighting split (Material Colors; Dec 2 2026 evening): with it the apply pass removes exactly the
    // game's own direct light where the mask says the sun is blocked.
    VkImageView lighting_view = VK_NULL_HANDLE;
    VkImageView info_view = VK_NULL_HANDLE;  // item 5: the game's material info (flags, scene zone)
    VkImageView albedo_view = VK_NULL_HANDLE;  // Dec 3 2026: Coloured AO Bounce
    {
      albedo_probe::FrameAlbedo extras;
      if (GbufferExtras(prepare_info.command_buffer, extent, &extras)) {
        lighting_view = extras.lighting_view;
        info_view = extras.info_view;
        albedo_view = extras.view;
      }
    }
    // Item 5 (Dec 2 2026 evening): pixels in scene zones the sun does not light get no sun contact shadow. Needs the
    // material info and the sun's light-array entry (light 0 of this frame's S_PASS set; read on the GPU).
    // (Dec 3 2026 review: and the game has not destroyed one of its light buffers since this sun was read.)
    // Dec 8 2026 (the author: the Sun Visibility view flashed every shadow dark green while the camera moved): some frames'
    // captures miss the sun's entry, so the zone check (and its green tint) came and went. A frame without it keeps the
    // last one for up to 250 ms, as the light list below does, while the game has destroyed none of its light buffers.
    std::uint64_t light0_buffer = 0u;
    std::uint64_t light0_offset = 0u;
    {
      static std::uint64_t last_buffer = 0u;
      static std::uint64_t last_offset = 0u;
      static std::uint32_t last_generation = 0u;
      static std::uint64_t last_ms = 0u;
      const std::uint64_t light0_now = ssgi::NowMs();
      if (sun.light0_known && sun.light0_buffer != 0u && contact::LightBuffersCurrent(sun)) {
        light0_buffer = sun.light0_buffer;
        light0_offset = sun.light0_offset;
        last_buffer = light0_buffer;
        last_offset = light0_offset;
        last_generation = sun.lights_generation;
        last_ms = light0_now;
        contact::g_light0_fresh.fetch_add(1u, std::memory_order_relaxed);
      } else if (last_buffer != 0u && light0_now >= last_ms && light0_now - last_ms <= 250u
                 && last_generation == contact::g_light_buffers_generation.load(std::memory_order_acquire)) {
        light0_buffer = last_buffer;
        light0_offset = last_offset;
        contact::g_light0_kept.fetch_add(1u, std::memory_order_relaxed);
      } else {
        contact::g_light0_none.fetch_add(1u, std::memory_order_relaxed);
      }
    }
    const bool sun_zones = info_view != VK_NULL_HANDLE && lighting_view != VK_NULL_HANDLE && light0_buffer != 0u;
    // Dec 3 2026: the extras. All need the game's lighting split and material info (Material Colors); the bounce also
    // our albedo copy; Lamp Shadows and Micro-Shadows the game's light list of THIS frame's own S_PASS (the matched
    // camera snapshot: its lamp positions are in this frame's view space; without one the sun-only rules are used).
    const bool split_ok = lighting_view != VK_NULL_HANDLE && info_view != VK_NULL_HANDLE;
    const contact::Sun* light_list = frame_projection && frame_camera.sun.lights_known ? &frame_camera.sun : nullptr;
    {
      // A frame without its own list (test: about 1 in 25, the snapshot missed its lit draws) keeps the last one for up
      // to 250 ms rather than dropping the lamp shadows for a frame (a flicker). Its buffers are the same (the game
      // updates them in place: offset 0 every frame in the test), so only the cluster constants are a frame old; they
      // follow the projection, not the view.
      static contact::Sun last_list = {};
      static std::uint64_t last_list_ms = 0u;
      if (light_list != nullptr) {
        last_list = *light_list;
        last_list_ms = now;
      } else if (last_list.lights_known && last_list_ms != 0u && now >= last_list_ms && now - last_list_ms <= 250u
                 && (lamps_wanted || micro_wanted)) {
        light_list = &last_list;
      }
      // (Dec 3 2026 review: never a list whose buffers the game has destroyed since, e.g. at a level change.)
      if (light_list != nullptr && !contact::LightBuffersCurrent(*light_list)) light_list = nullptr;
    }
    constexpr VkDeviceSize kLights0Bytes = 512u * 112u;
    constexpr VkDeviceSize kLights1Bytes = 512u * 128u;
    const bool lights_ok = split_ok && (lamps_wanted || micro_wanted) && light_list != nullptr
                           && physical_device_properties.limits.maxUniformBufferRange >= kLights1Bytes;
    const bool micro_on = micro_wanted && split_ok;
    const bool bounce_on = bounce_wanted && split_ok && albedo_view != VK_NULL_HANDLE;
    const bool lamps_on = lamps_wanted && lights_ok;
    // Dec 3 2026 (the author, Hostage penthouse: lamp shadows "still flickering ... in aquarium in some parts, and inside
    // connors jacket near tie, mostly happens with camera movement"; gone with contact shadows off): the upscaler's
    // sub-pixel jitter moves thin edges (a tie, a lapel, leaves) every frame, so a lamp ray flips between blocked and
    // clear. Lamp Shadows always smooth their own darkening over frames through the history pass (its motion vectors and
    // depth test, as the sun mask's), also without a sun and with the Flicker Filter off; that option still controls
    // the sun mask's history and the change limit. normal_info.w: bit 0 the Flicker Filter, bit 1 the lamp smoothing.
    const bool lamp_smooth = lamps_on && contact_history_pipeline != VK_NULL_HANDLE
                             && prepare_info.motion_vectors.image_view != 0u && debug_view != 3 && debug_view != 4;
    const bool history_run = filter || lamp_smooth;
    if (lamp_smooth && !filter) {
      const auto smooth_now = ssgi::NowMs();
      filter_history_valid = contact_history.valid && contact_history.initialized[contact_history.write_index ^ 1u]
                             && !prepare_info.history_reset && smooth_now >= contact_history.last_tick_ms
                             && smooth_now - contact_history.last_tick_ms <= sssr::GapLimitMs(ssgi::kHistoryMaxGapMs);
    }
    // Bit 2 (Dec 7 2026, stability review): RT sun shadows also blend with last frame's darkening (one ray per pixel
    // per frame leaves noisy edges; the Flicker Filter alone only limits how fast they change).
    const bool rt_smooth = filter && (use_rt || no_scene_hold);
    const float filter_modes = static_cast<float>((filter ? 1 : 0) + (lamp_smooth ? 2 : 0) + (rt_smooth ? 4 : 0));
    const bool stats_on = contact_extra_stats != VK_NULL_HANDLE && contact_extra_stats_mapped != nullptr;
    if (extras_wanted) {
      // The extras' 10-second check line: why they ran or not, and what the apply pass counted (1 pixel in 1024).
      static std::uint64_t extras_start_ms = 0u;
      static std::array<std::uint32_t, 6u> extras_frames = {};  // frames, split, light list, lamps, micro, bounce
      static std::array<std::uint64_t, 6u> last_grid = {};       // W, H, D, cells range, indices range, light offset
      if (extras_start_ms == 0u) extras_start_ms = now;
      if (light_list != nullptr) {
        last_grid = {light_list->cluster_dims[0], light_list->cluster_dims[1], light_list->cluster_dims[2],
                     light_list->cluster_ranges[0], light_list->cluster_ranges[1], light_list->light_offsets[0]};
      }
      ++extras_frames[0];
      if (split_ok) ++extras_frames[1];
      if (lights_ok) ++extras_frames[2];
      if (lamps_on) ++extras_frames[3];
      if (micro_on) ++extras_frames[4];
      if (bounce_on) ++extras_frames[5];
      if (now >= extras_start_ms + 10000u) {
        std::array<std::uint32_t, kContactExtraStatWords> added = {};
        if (stats_on) {
          for (std::size_t i = 0u; i < kContactExtrasLogged; ++i) {  // (15-18: the glass line below)
            const std::uint32_t value = contact_extra_stats_mapped[i];
            added[i] = value - contact_extra_stats_last[i];
            contact_extra_stats_last[i] = value;
          }
          const std::uint32_t shadowed = contact_extra_stats_mapped[kContactShadowedLampWord];
          added[kContactShadowedLampWord] = shadowed - contact_extra_stats_last[kContactShadowedLampWord];
          contact_extra_stats_last[kContactShadowedLampWord] = shadowed;
          for (std::size_t i = kContactGlassAlphaWord; i < kContactGlassAlphaWord + 4u; ++i) {
            const std::uint32_t value = contact_extra_stats_mapped[i];
            added[i] = value - contact_extra_stats_last[i];
            contact_extra_stats_last[i] = value;
          }
        }
        if (renodx::games::detroitbecomehuman::kTestLogs  // the 5-s check lines: test build only (Dec 3 2026)
            && contact::g_log_hook != nullptr) {
          const std::string text = std::format(
              "Detroit contact extras check ({} frames; wanted: lamps {}, micro-shadows {}, bounce {}): Material Colors "
              "split {}, this frame's light list {}, lamps on {}, micro on {}, bounce on {}, sun {} | 1 pixel in 1024: "
              "{} sampled, {} with the split, {} light list read, lights in their cells {} (cells over 32: {}), lamp-lit {}, lamp "
              "rays {} blocked {}, micro-darkened {}, bounce added {}, lights skipped by zone {}, the sun in the list {}, skin {}, "
              "opaque {} of them wet (TAA value < 15) {}, lit by a lamp the game shadows itself (no ray for it) {}"
              "{} | glass show-through (1 pixel in 1024): {} sampled, under 95 % {}, under 5 % {}, not a 0-1 value {}"
              " | last light list: grid {}x{}x{}, cells range {}, indices range {}, light array offset {} | contact "
              "pass GPU {:.2f} ms",
              extras_frames[0], lamps_wanted ? 1 : 0, micro_wanted ? 1 : 0, bounce_wanted ? 1 : 0, extras_frames[1],
              extras_frames[2], extras_frames[3], extras_frames[4], extras_frames[5], sun_on ? 1 : 0, added[0],
              added[1], added[2], added[3], added[4], added[5], added[6], added[7], added[8], added[9], added[10],
              added[11], added[12], added[13], added[14], added[kContactShadowedLampWord],
              stats_on ? "" : " (no counters)", added[kContactGlassAlphaWord], added[kContactGlassAlphaWord + 1u],
              added[kContactGlassAlphaWord + 2u], added[kContactGlassAlphaWord + 3u], last_grid[0], last_grid[1], last_grid[2], last_grid[3],
              last_grid[4], last_grid[5], contact::g_gpu_time_ms.load(std::memory_order_relaxed));
          contact::g_log_hook(text.c_str());
        }
        extras_frames = {};
        extras_start_ms = now;
      }
    }
    // Shadows Before Glass (Dec 3 2026; glass_copy.hpp): this frame's copy of the lit image from right before the game's
    // transparency pass (moved to GENERAL here). With it the apply pass darkens only what the solid surfaces put in each
    // pixel; light that glass, holograms, particles, fog and the game's reflections added later keeps its brightness.
    VkImageView opaque_view = VK_NULL_HANDLE;
    // The game's glass layer (Dec 5 2026; glass_copy::TakeLayer): what the pass adds or takes is scaled by its
    // show-through (alpha), so shadows and bounce light behind glass stay behind it.
    VkImageView contact_glass_view = VK_NULL_HANDLE;
    {
      glass_copy::FrameOpaque layer;
      if (glass_copy::TakeLayer(prepare_info.command_buffer, extent.width, extent.height, &layer)) {
        contact_glass_view = layer.view;
      }
    }
    if (contact::g_before_glass.load(std::memory_order_relaxed) && glass_copy::Ready()) {
      glass_copy::FrameOpaque opaque;
      if (glass_copy::TakeOpaque(prepare_info.command_buffer, extent.width, extent.height, &opaque)) {
        opaque_view = opaque.view;
      }
      // Its 10-second check line: frames with the copy, and the apply pass's counters 15-18 (1 pixel in 1024).
      static std::uint64_t glass_start_ms = 0u;
      static std::uint32_t glass_frames = 0u;
      static std::uint32_t glass_used = 0u;
      if (glass_start_ms == 0u) glass_start_ms = now;
      ++glass_frames;
      if (opaque_view != VK_NULL_HANDLE) ++glass_used;
      if (now >= glass_start_ms + 10000u) {
        std::array<std::uint32_t, 4u> added = {};
        if (stats_on) {
          for (std::size_t i = 0u; i < added.size(); ++i) {
            const std::size_t word = kContactExtrasLogged + i;
            const std::uint32_t value = contact_extra_stats_mapped[word];
            added[i] = value - contact_extra_stats_last[word];
            contact_extra_stats_last[word] = value;
          }
        }
        if (renodx::games::detroitbecomehuman::kTestLogs  // the 5-s check lines: test build only (Dec 3 2026)
            && contact::g_log_hook != nullptr) {
          const std::string text = std::format(
              "Detroit contact glass check ({} frames, the copy from before the game's transparency pass used in {}) | "
              "1 pixel in 1024 with it: {} sampled, the later passes added light there (over 2 %) {}, dimmed it {}, "
              "darkened pixels whose added light was kept {}{}",
              glass_frames, glass_used, added[0], added[1], added[2], added[3], stats_on ? "" : " (no counters)");
          contact::g_log_hook(text.c_str());
        }
        glass_frames = 0u;
        glass_used = 0u;
        glass_start_ms = now;
      }
    }

    contact::Constants constants = {
        .light_coordinate = {list.light_coordinate[0], list.light_coordinate[1],
                             list.light_coordinate[2], list.light_coordinate[3]},
        // Detroit's reverse-Z depth: far (sky) = 0, near = 1.
        .depth_values = {0.f, 1.f, contact::kSurfaceThickness, contact::kBilinearThreshold},
        .shadow_values = {contact::kShadowContrast, 0.f, 0.f, 0.f},
        .info = {folded.count, shadow_debug, static_cast<std::int32_t>(extent.width),
                 static_cast<std::int32_t>(extent.height)},
        .dispatches = {},
        .apply = {shadow_strength, apply_view, split_pixels, (shadow_debug != 0 && !use_rt) ? 1.f : 0.f},
        // The apply pass rebuilds normals with z into the screen. w: how much a darkening may fade per frame
        // (the flicker filter; 1 = at once).
        .sun = {to_sun[0], to_sun[1], -to_sun[2], fade_limit},
        .camera = {tan_x, tan_y, near_plane, depth_c},
        // x: 2 = the RT sun shadow takeover test (RtPocSunTakeover): the game's sun shadow maps read "lit" in its own
        // shaders, so the apply pass treats them as lit too (no gate) and the RT mask alone shadows the sun.
#ifdef DETROIT_RT_POC
        .shadow_info = {use_cascades ? (rt_poc::SunTakeoverActive() ? 2.f : 1.f) : 0.f, use_static ? 1.f : 0.f,
                        sun.static_fade_start, contact::kSunToSkyRatio},
#else
        .shadow_info = {use_cascades ? 1.f : 0.f, use_static ? 1.f : 0.f, sun.static_fade_start,
                        contact::kSunToSkyRatio},
#endif
        // y-w: the shadow flicker filter (history valid, most frames (negative: hold this frame), on).
#ifdef DETROIT_RT_POC
        .normal_info = {game_normals_view != VK_NULL_HANDLE ? 1.f : 0.f, filter_history_valid ? 1.f : 0.f,
                        (sun_hold || no_scene_hold || map_hold) ? -16.f : 16.f, filter_modes},
#else
        .normal_info = {game_normals_view != VK_NULL_HANDLE ? 1.f : 0.f, filter_history_valid ? 1.f : 0.f,
                        map_hold ? -16.f : 16.f, filter_modes},
#endif
        .cascade_splits = {},
        .cascade_matrices = {},
        .static_matrix = {},
        .lighting_info = {lighting_view != VK_NULL_HANDLE ? 1.f : 0.f, opaque_view != VK_NULL_HANDLE ? 1.f : 0.f,
                          sun_zones ? 1.f : 0.f, ao_bw_view && info_view != VK_NULL_HANDLE ? 1.f : 0.f},
        .extras = {sun_on ? 1.f : 0.f, micro_on ? 1.f : 0.f, bounce_on ? 1.f : 0.f, lamps_on ? 1.f : 0.f},
        .lights_info = {lights_ok ? 1.f : 0.f,
                        static_cast<float>(contact::kSampleCounts[static_cast<std::size_t>(
                            std::clamp(contact::g_length.load(std::memory_order_relaxed), 0, contact::kLengthCount - 1))]),
                        static_cast<float>(contact_extra_frame++ & 1023u), static_cast<float>(contact::kLampsTraced)},
        .cluster_matrix = {},
        .cluster_dims = {},
        .cluster_params = {0.f, 0.f, stats_on ? 1.f : 0.f, contact_glass_view != VK_NULL_HANDLE ? 1.f : 0.f},
    };
    if (lights_ok) {
      std::memcpy(constants.cluster_matrix, light_list->cluster_matrix, sizeof(constants.cluster_matrix));
      std::memcpy(constants.cluster_dims, light_list->cluster_dims, sizeof(constants.cluster_dims));
      constants.cluster_params[0] = light_list->cluster_params[0];
      constants.cluster_params[1] = light_list->cluster_params[1];
    }
    std::memcpy(constants.cascade_splits, sun.cascade_splits, sizeof(constants.cascade_splits));
    std::memcpy(constants.cascade_matrices, sun.cascade_matrices,
                sizeof(constants.cascade_matrices));
    std::memcpy(constants.static_matrix, sun.static_matrix, sizeof(constants.static_matrix));
    for (std::size_t index = 0u; index < folded.entries.size(); ++index) {
      for (std::size_t component = 0u; component < 4u; ++component) {
        constants.dispatches[index][component] = folded.entries[index][component];
      }
    }
    std::memcpy(resources.constants_mapped, &constants, sizeof(constants));
#ifdef DETROIT_RT_POC
    if (use_rt) {
      // The pass's own words (bytes 64-95 of its block; rt_poc writes 0-63 at the submit).
      const float half_angle = rt_poc::ShadowAngleDegrees() * 0.5f * 0.01745329252f;
      const std::array<float, 4u> rt_params = {std::cos(half_angle), 150.f, 0.02f, 0.10f};
      const std::array<std::uint32_t, 4u> rt_control = {
          static_cast<std::uint32_t>(std::clamp(rt_poc::ShadowAxes(), 0, 3)),
          (rt_poc::ShadowAxisTestEnabled() && contact_rt_frame % 8u == 0u) ? 1u : 0u,
          contact_rt_frame, rt_poc::GameNormalsEnabled() ? 0u : 1u};  // w = 1: depth-built normals only
      ++contact_rt_frame;
      auto* block = static_cast<std::byte*>(resources.constants_mapped) + kContactRtFrameOffset;
      std::memcpy(block + 64, rt_params.data(), sizeof(rt_params));
      std::memcpy(block + 80, rt_control.data(), sizeof(rt_control));
    }
#endif

    // The game's depth view can change between frames; the prepared colour is
    // rewritten too, in case the bundle's image was replaced.
    using Bindings = adapter_shaders::ContactBindings;
    const VkDescriptorImageInfo depth_info = {
        contact_sampler,
        FromOpaque<VkImageView>(prepare_info.depth.image_view),
        static_cast<VkImageLayout>(prepare_info.depth.layout),
    };
    const VkDescriptorImageInfo color_info = {VK_NULL_HANDLE, bundle->color.view,
                                              VK_IMAGE_LAYOUT_GENERAL};
    // The game's shadow maps in the layout its own materials read them in.
    const VkDescriptorImageInfo cascades_info =
        use_cascades
            ? VkDescriptorImageInfo{contact_sampler,
                                    reinterpret_cast<VkImageView>(sun.shadow_views[0]),
                                    static_cast<VkImageLayout>(sun.shadow_layouts[0])}
            : VkDescriptorImageInfo{contact_sampler, resources.float_fallback.view,
                                    VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo static_info =
        use_static
            ? VkDescriptorImageInfo{contact_sampler,
                                    reinterpret_cast<VkImageView>(sun.shadow_views[1]),
                                    static_cast<VkImageLayout>(sun.shadow_layouts[1])}
            : VkDescriptorImageInfo{contact_sampler, resources.float_fallback.view,
                                    VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo normals_info = {
        contact_sampler,
        game_normals_view != VK_NULL_HANDLE ? game_normals_view : resources.uint_fallback.view,
        VK_IMAGE_LAYOUT_GENERAL};
    const std::array<VkWriteDescriptorSet, 5u> frame_writes = {{
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, resources.descriptor_set,
         Bindings::kDepth, 0u, 1u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &depth_info,
         nullptr, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, resources.descriptor_set,
         Bindings::kSceneColorRW, 0u, 1u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &color_info,
         nullptr, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, resources.descriptor_set,
         Bindings::kShadowCascades, 0u, 1u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
         &cascades_info, nullptr, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, resources.descriptor_set,
         Bindings::kShadowStatic, 0u, 1u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
         &static_info, nullptr, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, resources.descriptor_set,
         Bindings::kGameNormals, 0u, 1u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
         &normals_info, nullptr, nullptr},
    }};
    procedures.update_descriptor_sets(
        device, static_cast<std::uint32_t>(frame_writes.size()), frame_writes.data(), 0u,
        nullptr);
    {
      // The apply pass reads the filtered mask (the history written this frame) or the raw one; the filter's
      // own inputs when it runs (research builds, Dec 2 pm).
      const std::uint32_t history_write = contact_history.write_index;
      const std::uint32_t history_read = history_write ^ 1u;
      // (With the lamp smoothing alone the history's x is this frame's raw mask: the same values.)
      const VkDescriptorImageInfo mask_in_info = {
          contact_sampler, history_run ? contact_history.images[history_write].view : resources.mask.view,
          VK_IMAGE_LAYOUT_GENERAL};
      std::array<VkWriteDescriptorSet, 7u> filter_writes = {};
      std::uint32_t filter_write_count = 0u;
      // Item 5: the game's material info and the sun's light-array entry (light 0, 112 bytes), always written (the mask
      // and our constants stand in; read only when lighting_info.z = 1).
      const VkDescriptorImageInfo game_info = {
          contact_sampler, info_view != VK_NULL_HANDLE ? info_view : resources.mask.view, VK_IMAGE_LAYOUT_GENERAL};
      filter_writes[filter_write_count++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, resources.descriptor_set,
                                             Bindings::kGameInfo, 0u, 1u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                             &game_info, nullptr, nullptr};
      const VkDescriptorBufferInfo sun_light = sun_zones
                                                   ? VkDescriptorBufferInfo{FromOpaque<VkBuffer>(light0_buffer),
                                                                            light0_offset, 112u}
                                                   : VkDescriptorBufferInfo{resources.constants_buffer, 0u, 112u};
      filter_writes[filter_write_count++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, resources.descriptor_set,
                                             Bindings::kSunLight, 0u, 1u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr,
                                             &sun_light, nullptr};
      filter_writes[filter_write_count++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, resources.descriptor_set,
                                             Bindings::kMaskIn, 0u, 1u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                             &mask_in_info, nullptr, nullptr};
      // The game's lighting split, always written (the mask stands in; read only when lighting_info.x = 1).
      const VkDescriptorImageInfo lighting_info = {
          contact_sampler, lighting_view != VK_NULL_HANDLE ? lighting_view : resources.mask.view,
          VK_IMAGE_LAYOUT_GENERAL};
      filter_writes[filter_write_count++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, resources.descriptor_set,
                                             Bindings::kGameLighting, 0u, 1u,
                                             VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &lighting_info, nullptr,
                                             nullptr};
      VkDescriptorImageInfo history_in_info = {};
      VkDescriptorImageInfo history_out_info = {};
      VkDescriptorImageInfo motion_info = {};
      if (contact_history.images[history_write].view != VK_NULL_HANDLE) {
        // Always written (the apply shader declares it; it is used only while the filter runs).
        history_out_info = {VK_NULL_HANDLE, contact_history.images[history_write].view, VK_IMAGE_LAYOUT_GENERAL};
        filter_writes[filter_write_count++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr,
                                               resources.descriptor_set, Bindings::kHistoryOut, 0u, 1u,
                                               VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &history_out_info, nullptr, nullptr};
      }
      if (history_run) {
        history_in_info = {contact_sampler, contact_history.images[history_read].view, VK_IMAGE_LAYOUT_GENERAL};
        motion_info = {contact_sampler, FromOpaque<VkImageView>(prepare_info.motion_vectors.image_view),
                       static_cast<VkImageLayout>(prepare_info.motion_vectors.layout)};
        filter_writes[filter_write_count++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr,
                                               resources.descriptor_set, Bindings::kHistoryIn, 0u, 1u,
                                               VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &history_in_info, nullptr,
                                               nullptr};
        filter_writes[filter_write_count++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr,
                                               resources.descriptor_set, Bindings::kMotionVectors, 0u, 1u,
                                               VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &motion_info, nullptr,
                                               nullptr};
      }
      procedures.update_descriptor_sets(device, filter_write_count, filter_writes.data(), 0u, nullptr);
    }
    {
      // Dec 3 2026: the extras' inputs, always written (the mask / our constants buffer stand in; read only when the
      // constants say so) and the counters.
      const VkDescriptorImageInfo albedo_info = {
          contact_sampler, albedo_view != VK_NULL_HANDLE ? albedo_view : resources.mask.view, VK_IMAGE_LAYOUT_GENERAL};
      const VkDescriptorBufferInfo stand_in = {resources.constants_buffer, 0u, kContactConstantsBufferSize};
      const VkDescriptorBufferInfo lights0 =
          lights_ok ? VkDescriptorBufferInfo{FromOpaque<VkBuffer>(light_list->light_buffers[0]),
                                             light_list->light_offsets[0], kLights0Bytes}
                    : stand_in;
      const VkDescriptorBufferInfo lights1 =
          lights_ok ? VkDescriptorBufferInfo{FromOpaque<VkBuffer>(light_list->light_buffers[1]),
                                             light_list->light_offsets[1], kLights1Bytes}
                    : stand_in;
      const VkDescriptorBufferInfo cells =
          lights_ok ? VkDescriptorBufferInfo{FromOpaque<VkBuffer>(light_list->cluster_buffers[0]),
                                             light_list->cluster_offsets[0], light_list->cluster_ranges[0]}
                    : stand_in;
      const VkDescriptorBufferInfo indices =
          lights_ok ? VkDescriptorBufferInfo{FromOpaque<VkBuffer>(light_list->cluster_buffers[1]),
                                             light_list->cluster_offsets[1], light_list->cluster_ranges[1]}
                    : stand_in;
      const VkDescriptorBufferInfo stats =
          stats_on ? VkDescriptorBufferInfo{contact_extra_stats, 0u, VK_WHOLE_SIZE} : stand_in;
      // Shadows Before Glass: the copy, or the mask as a stand-in (read only when lighting_info.y = 1).
      const VkDescriptorImageInfo opaque_info = {
          contact_sampler, opaque_view != VK_NULL_HANDLE ? opaque_view : resources.mask.view, VK_IMAGE_LAYOUT_GENERAL};
      const VkDescriptorImageInfo glass_layer_info = {
          contact_sampler, contact_glass_view != VK_NULL_HANDLE ? contact_glass_view : resources.mask.view,
          VK_IMAGE_LAYOUT_GENERAL};
      const std::array<VkWriteDescriptorSet, 8u> extra_writes = {{
          {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, resources.descriptor_set, Bindings::kOpaqueColor, 0u, 1u,
           VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &opaque_info, nullptr, nullptr},
          {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, resources.descriptor_set, Bindings::kGlassLayer, 0u, 1u,
           VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &glass_layer_info, nullptr, nullptr},
          {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, resources.descriptor_set, Bindings::kGameAlbedo, 0u, 1u,
           VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &albedo_info, nullptr, nullptr},
          {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, resources.descriptor_set, Bindings::kLights0, 0u, 1u,
           VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &lights0, nullptr},
          {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, resources.descriptor_set, Bindings::kLights1, 0u, 1u,
           VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &lights1, nullptr},
          {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, resources.descriptor_set, Bindings::kClusterCells, 0u, 1u,
           VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &cells, nullptr},
          {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, resources.descriptor_set, Bindings::kClusterIndices, 0u,
           1u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &indices, nullptr},
          {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, resources.descriptor_set, Bindings::kExtraStats, 0u, 1u,
           VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &stats, nullptr},
      }};
      procedures.update_descriptor_sets(device, static_cast<std::uint32_t>(extra_writes.size()), extra_writes.data(),
                                        0u, nullptr);
      {
        // GPU crash reporter (test build only): the game's inputs written this frame.
        const auto note = [](std::size_t slot, const char* name, auto handle) {
          gpu_crash::NoteBound(slot, name, (std::uint64_t)(handle));
        };
        note(0u, "depth view", depth_info.imageView);
        note(1u, "normals view", game_normals_view);
        note(2u, "shadow cascades view", use_cascades ? cascades_info.imageView : VK_NULL_HANDLE);
        note(3u, "static shadow view", use_static ? static_info.imageView : VK_NULL_HANDLE);
        note(4u, "lighting split view", lighting_view);
        note(5u, "material info view", info_view);
        note(6u, "albedo view", albedo_view);
        note(7u, "sun light buffer", sun_zones ? FromOpaque<VkBuffer>(light0_buffer) : VK_NULL_HANDLE);
        note(8u, "light array 0 buffer", lights_ok ? lights0.buffer : VK_NULL_HANDLE);
        note(9u, "light array 1 buffer", lights_ok ? lights1.buffer : VK_NULL_HANDLE);
        note(10u, "cluster cells buffer", lights_ok ? cells.buffer : VK_NULL_HANDLE);
        note(11u, "cluster indices buffer", lights_ok ? indices.buffer : VK_NULL_HANDLE);
        note(12u, "motion vectors view", history_run ? (VkImageView)FromOpaque<VkImageView>(prepare_info.motion_vectors.image_view) : VK_NULL_HANDLE);
        note(13u, "opaque colour view", opaque_view);
        note(14u, "glass layer view", contact_glass_view);
      }
    }

    const auto command_buffer = prepare_info.command_buffer;

    // GPU time of the previous recording of this command buffer.
    const bool timing = resources.query_pool != VK_NULL_HANDLE;
    if (timing && resources.timing_pending) {
      std::array<std::uint64_t, 2u> timestamps = {};
      if (ssgi_procedures.get_query_pool_results(
              device, resources.query_pool, 0u, 2u, sizeof(timestamps), timestamps.data(),
              sizeof(std::uint64_t), VK_QUERY_RESULT_64_BIT)
              == VK_SUCCESS
          && timestamps[1u] > timestamps[0u]) {
        const double ms = static_cast<double>(timestamps[1u] - timestamps[0u])
                          * physical_device_properties.limits.timestampPeriod * 1e-6;
        if (ms < 100.0) {
          const float previous = contact::g_gpu_time_ms.load(std::memory_order_relaxed);
          const float smoothed = previous > 0.f
                                     ? previous * 0.9f + static_cast<float>(ms) * 0.1f
                                     : static_cast<float>(ms);
          contact::g_gpu_time_ms.store(smoothed, std::memory_order_relaxed);
          bug_watch::NoteGpu(ms);  // test build only (Dec 7 2026)
        }
      }
      resources.timing_pending = false;
    }
    if (timing) ssgi_procedures.cmd_reset_query_pool(command_buffer, resources.query_pool, 0u, 2u);

    constexpr VkAccessFlags kReadWrite = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    // Colour: the prepare / GI write -> our read/write. The mask is rebuilt
    // every frame, so its old contents are discarded.
    const std::array begin_barriers = {
        SsgiImageBarrier(bundle->color.image, 1u, VK_IMAGE_LAYOUT_GENERAL,
                         VK_ACCESS_SHADER_WRITE_BIT, kReadWrite),
        SsgiImageBarrier(resources.mask.image, 1u, VK_IMAGE_LAYOUT_UNDEFINED, 0u,
                         VK_ACCESS_SHADER_WRITE_BIT),
        // Stand-ins: never read, only kept in GENERAL.
        SsgiImageBarrier(resources.float_fallback.image, 1u, VK_IMAGE_LAYOUT_UNDEFINED, 0u,
                         VK_ACCESS_SHADER_READ_BIT),
        SsgiImageBarrier(resources.uint_fallback.image, 1u, VK_IMAGE_LAYOUT_UNDEFINED, 0u,
                         VK_ACCESS_SHADER_READ_BIT),
    };
    CmdComputeBarrier(command_buffer, begin_barriers);
    if (timing) {
      ssgi_procedures.cmd_write_timestamp(
          command_buffer, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, resources.query_pool, 0u);
    }

    procedures.cmd_bind_pipeline(
        command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, contact_clear_pipeline);
    procedures.cmd_bind_descriptor_sets(
        command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, contact_pipeline_layout, 0u, 1u,
        &resources.descriptor_set, 0u, nullptr);
    gpu_crash::Mark(command_buffer, gpu_crash::Pass::kContactClear, false);
    procedures.cmd_dispatch(
        command_buffer,
        DispatchCount(extent.width, adapter_shaders::kWorkgroupSize[0u]),
        DispatchCount(extent.height, adapter_shaders::kWorkgroupSize[1u]),
        1u);
    gpu_crash::Mark(command_buffer, gpu_crash::Pass::kContactClear, true);

    // Clear -> Bend's scattered writes (write after write).
    const std::array cleared = {
        SsgiImageBarrier(resources.mask.image, 1u, VK_IMAGE_LAYOUT_GENERAL,
                         VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_WRITE_BIT),
    };
    CmdComputeBarrier(command_buffer, cleared);
    if (use_rt) {
#ifdef DETROIT_RT_POC
      // RT sun shadows: the scene's top level was built earlier on this queue (last frame's SSR pass).
      const VkMemoryBarrier as_barrier = {
          VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
          VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_SHADER_READ_BIT};
      procedures.cmd_pipeline_barrier(
          command_buffer, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
          0u, 1u, &as_barrier, 0u, nullptr, 0u, nullptr);
      procedures.cmd_bind_pipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, contact_rt_pipeline);
      const std::array<VkDescriptorSet, 2u> rt_sets = {resources.descriptor_set, rt_scene_set};
      procedures.cmd_bind_descriptor_sets(
          command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, contact_rt_layout, 0u, 2u, rt_sets.data(), 0u, nullptr);
      gpu_crash::Mark(command_buffer, gpu_crash::Pass::kContactRtSun, false);
      procedures.cmd_dispatch(
          command_buffer,
          DispatchCount(extent.width, adapter_shaders::kWorkgroupSize[0u]),
          DispatchCount(extent.height, adapter_shaders::kWorkgroupSize[1u]),
          1u);
      gpu_crash::Mark(command_buffer, gpu_crash::Pass::kContactRtSun, true);
#endif
    } else if (bend_run) {
      procedures.cmd_bind_pipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, shadow_pipeline);
      // All of Bend's dispatches for the light, folded into one (the shader
      // unfolds gl_WorkGroupID.y with the table in the constants).
      gpu_crash::Mark(command_buffer, gpu_crash::Pass::kContactBend, false);
      procedures.cmd_dispatch(
          command_buffer, static_cast<std::uint32_t>(contact::kWaveSize), folded.total_groups, 1u);
      gpu_crash::Mark(command_buffer, gpu_crash::Pass::kContactBend, true);
    }

    const std::array mask_ready = {
        SsgiImageBarrier(resources.mask.image, 1u, VK_IMAGE_LAYOUT_GENERAL,
                         VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT),
    };
    CmdComputeBarrier(command_buffer, mask_ready);
    if (history_run) {
      // Shadow flicker filter (Dec 2 pm; all builds since the merge): this frame's mask + last frame's history -> the history written now, which
      // the apply pass reads in place of the raw mask. (Dec 3 2026: also for the lamp smoothing alone; the mask is then
      // passed through and only last frame's darkening is carried.)
      const std::uint32_t history_write = contact_history.write_index;
      const std::uint32_t history_read = history_write ^ 1u;
      const std::array history_begin = {
          SsgiImageBarrier(contact_history.images[history_write].image, 1u, VK_IMAGE_LAYOUT_UNDEFINED, 0u,
                           VK_ACCESS_SHADER_WRITE_BIT),
          SsgiImageBarrier(contact_history.images[history_read].image, 1u,
                           contact_history.initialized[history_read] ? VK_IMAGE_LAYOUT_GENERAL
                                                                     : VK_IMAGE_LAYOUT_UNDEFINED,
                           VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT),
      };
      CmdComputeBarrier(command_buffer, history_begin);
      procedures.cmd_bind_pipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, contact_history_pipeline);
      procedures.cmd_bind_descriptor_sets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, contact_pipeline_layout,
                                          0u, 1u, &resources.descriptor_set, 0u, nullptr);
      gpu_crash::Mark(command_buffer, gpu_crash::Pass::kContactHistory, false);
      procedures.cmd_dispatch(command_buffer, DispatchCount(extent.width, adapter_shaders::kWorkgroupSize[0u]),
                              DispatchCount(extent.height, adapter_shaders::kWorkgroupSize[1u]), 1u);
      gpu_crash::Mark(command_buffer, gpu_crash::Pass::kContactHistory, true);
      // (The apply pass reads it and writes back the darkening it used.)
      const std::array history_written = {
          SsgiImageBarrier(contact_history.images[history_write].image, 1u, VK_IMAGE_LAYOUT_GENERAL,
                           VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT),
      };
      CmdComputeBarrier(command_buffer, history_written);
      contact_history.initialized = {true, true};
      contact_history.valid = true;
      contact_history.last_tick_ms = ssgi::NowMs();
      contact_history.write_index = history_read;
    }
    if (ao_bw_view) {
      contact::g_bw_check[8].fetch_add(1u, std::memory_order_relaxed);
      if (info_view == VK_NULL_HANDLE) contact::g_bw_check[9].fetch_add(1u, std::memory_order_relaxed);
    }
    procedures.cmd_bind_pipeline(
        command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, contact_apply_pipeline);
    // (Set 0 again with the contact layout: the RT trace bound it with its own, compatible one.)
    procedures.cmd_bind_descriptor_sets(
        command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, contact_pipeline_layout, 0u, 1u,
        &resources.descriptor_set, 0u, nullptr);
    gpu_crash::Mark(command_buffer, gpu_crash::Pass::kContactApply, false);
    procedures.cmd_dispatch(
        command_buffer,
        DispatchCount(extent.width, adapter_shaders::kWorkgroupSize[0u]),
        DispatchCount(extent.height, adapter_shaders::kWorkgroupSize[1u]),
        1u);
    gpu_crash::Mark(command_buffer, gpu_crash::Pass::kContactApply, true);
    if (timing) {
      ssgi_procedures.cmd_write_timestamp(
          command_buffer, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, resources.query_pool, 1u);
      resources.timing_pending = true;
    }

    // bundle->color remains GENERAL / compute / shader-write, which is exactly
    // the state RecordPrepare's following barrier expects.
    bundle->color.state.layout = VK_IMAGE_LAYOUT_GENERAL;
    bundle->color.state.stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    bundle->color.state.access = VK_ACCESS_SHADER_WRITE_BIT;
    note_rt_frame();
    bug_watch::NoteRun(bend_run, use_rt, no_scene_hold, lamps_wanted);  // test build only (Dec 7 2026)
    set_status(sun_on ? Status::kActive : Status::kActiveNoSun);
  }

  void RecordPack(ScratchBundle* bundle) const {
    const gpu_crash::Scope crash_mark(bundle->command_buffer, gpu_crash::Pass::kAdapterPack);
    auto& pack_source = bundle->dlss_output;
    const auto source_plan =
        renodx::utils::dlss::vulkan::PlanNgxOutputSampledRead(
            pack_source.state);
    const auto native_output_plan =
        renodx::utils::dlss::vulkan::PlanNativeOutputPackWrite(
            bundle->native_output_state);
    const std::array before_pack = {
        source_plan.barrier,
        native_output_plan.barrier,
    };
    procedures.cmd_pipeline_barrier(
        bundle->command_buffer,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0u,
        0u,
        nullptr,
        0u,
        nullptr,
        static_cast<std::uint32_t>(before_pack.size()),
        before_pack.data());
    pack_source.state.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    pack_source.state.stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    pack_source.state.access = VK_ACCESS_SHADER_READ_BIT;

    procedures.cmd_bind_pipeline(
        bundle->command_buffer,
        VK_PIPELINE_BIND_POINT_COMPUTE,
        pack_pipeline);
    procedures.cmd_bind_descriptor_sets(
        bundle->command_buffer,
        VK_PIPELINE_BIND_POINT_COMPUTE,
        pack_pipeline_layout,
        0u,
        1u,
        &bundle->pack_descriptor_set,
        0u,
        nullptr);
    procedures.cmd_push_constants(
        bundle->command_buffer,
        pack_pipeline_layout,
        VK_SHADER_STAGE_COMPUTE_BIT,
        adapter_shaders::kPackPushConstantOffset,
        adapter_shaders::kPackPushConstantSize,
        &bundle->pack_constants);
    procedures.cmd_dispatch(
        bundle->command_buffer,
        DispatchCount(
            bundle->dlss_output.extent.width,
            adapter_shaders::kWorkgroupSize[0u]),
        DispatchCount(
            bundle->dlss_output.extent.height,
            adapter_shaders::kWorkgroupSize[1u]),
        1u);
    bundle->native_output_state.stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    bundle->native_output_state.access = VK_ACCESS_SHADER_WRITE_BIT;
    bundle->native_output_state.layout = VK_IMAGE_LAYOUT_GENERAL;
    bundle->native_output_state.contents_valid = true;

    const auto after_pack =
        renodx::utils::dlss::vulkan::PlanPackedOutputDownstream(
            bundle->native_output_state);
    procedures.cmd_pipeline_barrier(
        bundle->command_buffer,
        after_pack.source_stage,
        after_pack.destination_stage,
        0u,
        0u,
        nullptr,
        0u,
        nullptr,
        1u,
        &after_pack.barrier);
    bundle->native_output_state.access =
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
  }

  static DetroitDlssResource MakeScratchResource(const ImageAllocation& allocation) {
    return {
        ToOpaque(allocation.image),
        ToOpaque(allocation.view),
        static_cast<std::uint32_t>(allocation.format),
        static_cast<std::uint32_t>(allocation.state.layout),
        allocation.extent.width,
        allocation.extent.height,
        0u,
        0u,
        0u,
        0u,
    };
  }
};

AdapterRuntime::AdapterRuntime() : impl_(std::make_unique<Impl>()) {}

// Vulkan teardown is explicit in HookDestroyDevice. A global DeviceState may
// otherwise reach this destructor during CRT process detach under the Windows
// loader lock, where waiting on or calling into the driver can deadlock exit.
// The OS reclaims any remaining process resources on that exceptional path.
AdapterRuntime::~AdapterRuntime() = default;

AdapterResult AdapterRuntime::Initialize(const AdapterRuntimeCreateInfo& create_info) {
  const std::lock_guard lock(impl_->mutex);
  if (impl_->initialized) return Fallback(AdapterDetail::kAlreadyInitialized);
  if (create_info.instance == VK_NULL_HANDLE
      || create_info.physical_device == VK_NULL_HANDLE
      || create_info.device == VK_NULL_HANDLE
      || create_info.get_instance_proc_addr == nullptr
      || create_info.get_device_proc_addr == nullptr
      || create_info.memory_properties.memoryTypeCount == 0u
      || create_info.maximum_scratch_bundles == 0u
      || create_info.maximum_scratch_bundles > kMaximumScratchBundlesHardLimit) {
    return Fallback(AdapterDetail::kInvalidArgument);
  }

  impl_->instance = create_info.instance;
  impl_->physical_device = create_info.physical_device;
  impl_->device = create_info.device;
  impl_->get_instance_proc_addr = create_info.get_instance_proc_addr;
  impl_->get_device_proc_addr = create_info.get_device_proc_addr;
  impl_->memory_properties = create_info.memory_properties;
  impl_->maximum_scratch_bundles = create_info.maximum_scratch_bundles;
  impl_->idle_bundles.reserve(impl_->maximum_scratch_bundles);
  if (!impl_->LoadProcedures()) {
    impl_->instance = VK_NULL_HANDLE;
    impl_->physical_device = VK_NULL_HANDLE;
    impl_->device = VK_NULL_HANDLE;
    return Fallback(AdapterDetail::kMissingProcedure);
  }
  impl_->procedures.get_physical_device_properties(
      impl_->physical_device,
      &impl_->physical_device_properties);
  if (!impl_->ValidateFormatSupport()) {
    impl_->instance = VK_NULL_HANDLE;
    impl_->physical_device = VK_NULL_HANDLE;
    impl_->device = VK_NULL_HANDLE;
    return Fallback(AdapterDetail::kUnsupportedFormat);
  }

  auto result = impl_->CreateSharedObjects();
  if (!result.Succeeded()) {
    impl_->DestroySharedObjects();
    impl_->instance = VK_NULL_HANDLE;
    impl_->physical_device = VK_NULL_HANDLE;
    impl_->device = VK_NULL_HANDLE;
    return result;
  }
  // SSGI is optional: failure leaves the upscaler path untouched.
  impl_->ssgi_available = impl_->CreateSsgiObjects().Succeeded();
  if (!impl_->ssgi_available) impl_->DestroySsgiObjects();
  // Contact shadows are optional too, and use the SSGI procedures.
  impl_->contact_available =
      impl_->ssgi_available && impl_->CreateContactObjects().Succeeded();
  if (!impl_->contact_available) impl_->DestroyContactObjects();
  impl_->PrewarmPipelines();  // Dec 8 2026: shaders at start
  impl_->initialized = true;
  return Success();
}

AdapterResult AdapterRuntime::Prepare(
    const AdapterPrepareInfo& prepare_info,
    AdapterPreparedFrame* prepared_frame) {
  if (prepared_frame == nullptr) return Fallback(AdapterDetail::kInvalidArgument);
  *prepared_frame = {};
  const std::lock_guard lock(impl_->mutex);
  if (!impl_->initialized) return Fallback(AdapterDetail::kNotInitialized);
  if (!impl_->ValidatePrepareInfo(prepare_info)) {
    return Fallback(AdapterDetail::kUnexpectedResource);
  }

  auto found = impl_->bundles.find(prepare_info.command_buffer);
  if (found == impl_->bundles.end()) {
    Impl::ScratchBundle created = {};
    const auto matching_idle = std::find_if(
        impl_->idle_bundles.begin(),
        impl_->idle_bundles.end(),
        [&](const Impl::ScratchBundle& bundle) {
          return !bundle.tainted
                 && Impl::BundleDimensionsMatch(bundle, prepare_info);
        });
    if (matching_idle != impl_->idle_bundles.end()) {
      created = *matching_idle;
      impl_->idle_bundles.erase(matching_idle);
      Impl::ResetBundleForDiscardedRecording(
          &created,
          prepare_info.command_buffer);
    } else {
      const std::size_t allocated_bundle_count =
          impl_->bundles.size() + impl_->idle_bundles.size();
      if (allocated_bundle_count >= impl_->maximum_scratch_bundles) {
        if (impl_->idle_bundles.empty()) {
          return Fallback(AdapterDetail::kScratchCapacityExceeded);
        }

        // All mapped bundles may still be referenced by pending work. An idle
        // bundle, however, crossed a successful explicit reset boundary and is
        // safe to rebuild for a new extent without increasing the cap.
        created = impl_->idle_bundles.back();
        impl_->idle_bundles.pop_back();
        impl_->DestroyBundle(&created);
      }

      auto create_result = impl_->CreateBundle(
          prepare_info.command_buffer,
          prepare_info.render_width,
          prepare_info.render_height,
          prepare_info.output_width,
          prepare_info.output_height,
          &created);
      if (!create_result.Succeeded()) return create_result;
    }
    found = impl_->bundles.emplace(prepare_info.command_buffer, created).first;
  }

  auto& bundle = found->second;
  if (bundle.active || bundle.prepared_generation == bundle.recording_generation) {
    return Fallback(AdapterDetail::kUnsafeCommandBufferReuse);
  }
  if (bundle.tainted || !Impl::BundleDimensionsMatch(bundle, prepare_info)) {
    const auto recording_generation = bundle.recording_generation;
    impl_->DestroyBundle(&bundle);
    auto create_result = impl_->CreateBundle(
        prepare_info.command_buffer,
        prepare_info.render_width,
        prepare_info.render_height,
        prepare_info.output_width,
        prepare_info.output_height,
        &bundle);
    if (!create_result.Succeeded()) {
      impl_->bundles.erase(found);
      return create_result;
    }
    bundle.recording_generation = recording_generation;
  }

  impl_->UpdateFrameDescriptors(&bundle, prepare_info);
  impl_->RecordPrepare(&bundle, prepare_info);
  bundle.native_motion_vectors = prepare_info.motion_vectors;
  bundle.native_output = prepare_info.output_color_pass;
  bundle.native_output_state = prepare_info.output_color_pass_state;
  bundle.pack_constants = {
      .sharpening = prepare_info.dlaa_sharpening,
      .normalization = prepare_info.dlaa_sharpening_normalization,
  };
  bundle.one_time_submit = prepare_info.one_time_submit;
  bundle.active = true;
  bundle.prepared_generation = bundle.recording_generation;
  bundle.token = impl_->next_token++;
  if (impl_->next_token == 0u) impl_->next_token = 1u;

  prepared_frame->token = bundle.token;
  prepared_frame->command_buffer = prepare_info.command_buffer;
  prepared_frame->color = Impl::MakeScratchResource(bundle.color);
  prepared_frame->depth = prepare_info.depth;
  prepared_frame->motion_vectors = bundle.native_motion_vectors;
  prepared_frame->output = Impl::MakeScratchResource(bundle.dlss_output);
  prepared_frame->color_state = bundle.color.state;
  prepared_frame->output_state = bundle.dlss_output.state;
  prepared_frame->native_output_state = bundle.native_output_state;
  prepared_frame->output_width = prepare_info.output_width;
  prepared_frame->output_height = prepare_info.output_height;
  return Success();
}

AdapterResult AdapterRuntime::CommitAfterNgx(
    const AdapterPreparedFrame& prepared_frame,
    bool ngx_succeeded) {
  const std::lock_guard lock(impl_->mutex);
  if (!impl_->initialized) return Fallback(AdapterDetail::kNotInitialized);
  const auto found = impl_->bundles.find(prepared_frame.command_buffer);
  if (found == impl_->bundles.end() || !found->second.active
      || found->second.token != prepared_frame.token
      || prepared_frame.token == 0u) {
    return Fallback(AdapterDetail::kStalePreparedFrame);
  }
  auto& bundle = found->second;
  if (!ngx_succeeded) {
    bundle.active = false;
    // NGX can fail after recording only part of its command sequence. Do not
    // guess which layout it left the private images in; discard its tracked
    // layouts at the next safe command-buffer recording boundary.
    bundle.tainted = true;
    impl_->RecordCompletion(&bundle);
    return Fallback(AdapterDetail::kNgxEvaluationFailed);
  }

  const auto expected_color = Impl::MakeScratchResource(bundle.color);
  const auto expected_output = Impl::MakeScratchResource(bundle.dlss_output);
  const bool prepared_resources_match =
      prepared_frame.color.image == expected_color.image
      && prepared_frame.color.image_view == expected_color.image_view
      && prepared_frame.motion_vectors.image == bundle.native_motion_vectors.image
      && prepared_frame.motion_vectors.image_view
             == bundle.native_motion_vectors.image_view
      && prepared_frame.motion_vectors.layout == bundle.native_motion_vectors.layout
      && prepared_frame.motion_vectors.format == bundle.native_motion_vectors.format
      && prepared_frame.output.image == expected_output.image
      && prepared_frame.output.image_view == expected_output.image_view
      && prepared_frame.color_state == bundle.color.state
      && prepared_frame.output_state == bundle.dlss_output.state
      && prepared_frame.native_output_state == bundle.native_output_state
      && prepared_frame.output_width == bundle.dlss_output.extent.width
      && prepared_frame.output_height == bundle.dlss_output.extent.height;
  if (!prepared_resources_match) {
    bundle.active = false;
    bundle.tainted = true;
    impl_->RecordCompletion(&bundle);
    return Fallback(AdapterDetail::kStalePreparedFrame);
  }

  // A successful NGX Evaluate recorded a compute storage write to this private
  // output. This is the only point where its contents become valid.
  bundle.dlss_output.state.layout = VK_IMAGE_LAYOUT_GENERAL;
  bundle.dlss_output.state.stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
  bundle.dlss_output.state.access = VK_ACCESS_SHADER_WRITE_BIT;
  bundle.dlss_output.state.contents_valid = true;
  impl_->RecordPack(&bundle);
  impl_->RecordCompletion(&bundle);
  bundle.active = false;
  return Success();
}

std::size_t AdapterRuntime::PollCompletedOneTimeCommandBuffers(
    std::span<VkCommandBuffer> completed) noexcept {
  const std::lock_guard lock(impl_->mutex);
  if (!impl_->initialized || completed.empty()) return 0u;

  std::size_t count = 0u;
  for (auto bundle = impl_->bundles.begin();
       bundle != impl_->bundles.end() && count < completed.size();) {
    auto& state = bundle->second;
    if (!state.one_time_submit || !state.completion_pending
        || impl_->procedures.get_event_status(
               impl_->device, state.completion_event)
               != VK_EVENT_SET) {
      ++bundle;
      continue;
    }
    if (impl_->procedures.reset_event(
            impl_->device, state.completion_event)
        != VK_SUCCESS) {
      ++bundle;
      continue;
    }

    completed[count++] = bundle->first;
    auto recycled = state;
    bundle = impl_->bundles.erase(bundle);
    Impl::ResetBundleForDiscardedRecording(&recycled, VK_NULL_HANDLE);
    impl_->idle_bundles.push_back(recycled);
  }
  return count;
}

void AdapterRuntime::RecycleCommandBuffer(VkCommandBuffer command_buffer) noexcept {
  if (command_buffer == VK_NULL_HANDLE) return;
  const std::lock_guard lock(impl_->mutex);
  if (!impl_->initialized) return;
  impl_->RecycleBundle(command_buffer);
}

AdapterResult AdapterRuntime::RetireCommandBuffer(VkCommandBuffer command_buffer) {
  if (command_buffer == VK_NULL_HANDLE) return Fallback(AdapterDetail::kInvalidArgument);
  const std::lock_guard lock(impl_->mutex);
  if (!impl_->initialized) return Fallback(AdapterDetail::kNotInitialized);
  const auto found = impl_->bundles.find(command_buffer);
  if (found == impl_->bundles.end()) return Success();
  // The caller contract guarantees that the command buffer is not pending.
  // Unlike RecycleCommandBuffer, this path may run before the downstream
  // free/destroy call has invalidated the old recording, so do not expose its
  // descriptor sets to another command buffer through the idle pool.
  impl_->DestroyBundle(&found->second);
  impl_->bundles.erase(found);
  return Success();
}

void AdapterRuntime::Shutdown(bool wait_for_idle) noexcept {
  const std::lock_guard lock(impl_->mutex);
  if (!impl_->initialized) return;
  if (wait_for_idle) {
    (void)impl_->procedures.device_wait_idle(impl_->device);
  }
  impl_->DestroySharedObjects();
  impl_->procedures = {};
  impl_->physical_device_properties = {};
  impl_->memory_properties = {};
  impl_->instance = VK_NULL_HANDLE;
  impl_->physical_device = VK_NULL_HANDLE;
  impl_->device = VK_NULL_HANDLE;
  impl_->get_instance_proc_addr = nullptr;
  impl_->get_device_proc_addr = nullptr;
  impl_->maximum_scratch_bundles = 0u;
  impl_->next_token = 1u;
  impl_->initialized = false;
}

}  // namespace renodx::games::detroitbecomehuman::dlss
