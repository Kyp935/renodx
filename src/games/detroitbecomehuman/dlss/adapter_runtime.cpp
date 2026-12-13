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
#include "test_only/bug_watch.hpp"     // shadow watch (Dec 7 2026, test build only)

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
    // Dec 10 2026 review: the SVGF images and the wet mask are full size only while their option is on (else 1x1
    // stand-ins that are bound but never read or written); about 50 MB less per command buffer at 3440x1440.
    bool svgf_full = false;
    bool wet_full = false;
    // Dec 10 2026 (base review item 6): the images above (depth, color, gi, edges, normal_fallback, svgf_*, wet_mask)
    // are copies of the handles of the one shared set (SsgiScratch, ssgi_scratch); this bundle does not own them. Its
    // descriptor set is rebuilt when the shared set's generation changes.
    std::uint64_t scratch_generation = 0u;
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
    std::uint64_t failed_at_ms = 0u;  // Dec 10 2026 review: a failure is retried after kResourceRetryMs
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
    std::uint64_t failed_at_ms = 0u;  // Dec 10 2026 review: a failure is retried after kResourceRetryMs
  };

  // Dec 10 2026 review: a failed allocation (e.g. video memory briefly full) used to switch GI / contact shadows off for
  // that one command buffer until the next resolution change. With up to 8 command buffers in turn, the effect then
  // ran on some frames and not others (flicker). Now every failure is retried after this long.
  static constexpr std::uint64_t kResourceRetryMs = 2000u;
  // Dec 12 2026 (band-aid item 5, notes\Workflow\Band-aids.md): why an allocation fails was only guessed ("video memory
  // briefly full") and a failure left no line of its own (a shared "unavailable" status). Each one now logs what failed
  // and Vulkan's result (VK_ERROR_OUT_OF_DEVICE_MEMORY = -2, host -1, ...), at most 12 a session, so the retry can be
  // judged on evidence.
  static void LogResourceFailure(const char* what, VkResult result, VkExtent2D extent) {
    static std::atomic<std::uint32_t> logged{0u};
    const std::uint32_t n = logged.fetch_add(1u, std::memory_order_relaxed);
    if (n >= 12u) return;
    if (contact::g_log_hook == nullptr) return;
    const std::string text = std::format("Detroit {}: could not create its images at {}x{} (Vulkan result {}); tried "
                                         "again in {} s.{}",
                                         what, extent.width, extent.height, static_cast<int>(result),
                                         kResourceRetryMs / 1000u, n == 11u ? " (last such line this session)" : "");
    contact::g_log_hook(text.c_str());
  }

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
    std::uint32_t look_key = ~0u;  // Dec 10 2026 review: GI method / quality / denoiser the history was made with
  };
  mutable SsgiHistory ssgi_history;
  // Dec 10 2026 (base review item 6): GI's per-frame working images, one set shared by every command buffer (it was a
  // full set per command buffer, ~95 MB each at 3440x1440). Safe for the same reason as the history: frames run in
  // submission order on one queue, and every GI pass starts with a compute -> compute barrier that discards these
  // images (UNDEFINED), so a frame's writes wait for the previous frame's reads. A replaced set is retired (freed
  // after kSsgiRetireFrames), never destroyed while a frame may still use it.
  struct SsgiScratch {
    VkExtent2D extent = {};
    VkExtent2D gi_extent = {};
    bool svgf_full = false;
    bool wet_full = false;
    MipChain depth;
    MipChain color;
    ImageAllocation gi;
    ImageAllocation edges;
    ImageAllocation normal_fallback;
    std::array<ImageAllocation, 2u> svgf_color = {};
    std::array<ImageAllocation, 2u> svgf_variance = {};
    ImageAllocation wet_mask;
    std::uint64_t generation = 0u;  // 0 = none
  };
  mutable SsgiScratch ssgi_scratch;
  mutable std::uint64_t ssgi_scratch_generations = 0u;
  struct RetiredSsgiScratch {
    SsgiScratch scratch;
    std::uint64_t retired_at = 0u;
  };
  mutable std::vector<RetiredSsgiScratch> ssgi_retired_scratch;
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

#include "adapter_runtime_parts/resources.inl"  // Impl: formats, images, samplers and other shared resources
#include "adapter_runtime_parts/command_bundles.inl"  // Impl: per-command-buffer bundles and their descriptor sets
#include "adapter_runtime_parts/ssgi_resources.inl"  // Impl: SSGI resources (mip chains, history, denoiser images)
#include "adapter_runtime_parts/ssgi_record.inl"  // Impl: SSGI shared objects (CORTAO) and recording
#include "adapter_runtime_parts/contact_setup.inl"  // Impl: contact shadow objects and settings
#include "adapter_runtime_parts/contact_record.inl"  // Impl: contact shadows, lamp shadows, coloured bounce and RT shadow recording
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
