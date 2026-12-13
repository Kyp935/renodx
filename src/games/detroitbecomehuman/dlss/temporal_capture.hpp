/*
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <limits>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <Windows.h>

#include <include/reshade.hpp>

#include "../../../utils/command_action.hpp"
#include "../../../utils/data.hpp"
#include "../../../utils/shader.hpp"
#include "dlss_bridge_client.hpp"
#include "embedded_bootstrap.hpp"
#include "mapped_read.hpp"
#include "../supported_build.hpp"
#include "taa_contract.hpp"
#include "temporal_mode_state.hpp"

namespace renodx::games::detroitbecomehuman::temporal_capture {

inline constexpr std::array<std::uint32_t, DETROIT_DLSS_TAA_SAMPLED_BINDING_COUNT>
    kSampledBindings = {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u, 9u};
inline constexpr std::array<std::uint32_t, DETROIT_DLSS_TAA_STORAGE_BINDING_COUNT>
    kStorageBindings = {16u, 17u, 18u, 19u};
inline constexpr std::array<std::uint32_t, 7u> kSparseBindings = {
    1u, 3u, 4u, 5u, 7u, 16u, 52u};
inline constexpr std::array<std::string_view, kSampledBindings.size()>
    kSampledLabels = {
        "PrevAADepth",
        "CurrColor",
        "PrevColor",
        "CurrDepth",
        "MotionVectors",
        "AvgLuminance",
        "Flags",
        "PrevSpeedFlags",
        "Optional9",
};
inline constexpr std::array<std::string_view, kStorageBindings.size()>
    kStorageLabels = {
        "OutColorPass",
        "OutAADepth",
        "OutSpeedFlags",
        "OutContourHistory",
};
// SPIR-V reflection of the exact 37,236-byte 0xB5506A45 module proves the
// declared block size. A live snapshot is still required to prove the bound
// range, dynamic offset, payload and field meanings for the current dispatch.
inline constexpr std::uint64_t kReflectedTemporalConstantsSize = 496u;

// The exact SPIR-V establishes these semantics independent of frame state.
// Descriptor/layout, constants, jitter, dimensions, exposure policy and
// history are still enabled only after their current-frame checks pass below.
inline constexpr DetroitDlssVerificationFlags kStaticTemporalSemantics =
    DETROIT_DLSS_VERIFY_RESOURCE_SEMANTICS
    | DETROIT_DLSS_VERIFY_DEPTH_CONVENTION
    | DETROIT_DLSS_VERIFY_MOTION_VECTOR_DIRECTION_AND_SCALE
    | DETROIT_DLSS_VERIFY_MOTION_VECTORS_INCLUDE_CAMERA
    | DETROIT_DLSS_VERIFY_CURRENT_COLOR_IS_UI_FREE;

// Vulkan enum values observed and statically tied to the exact TAA interface.
inline constexpr std::uint32_t kVkFormatRg16Float = 83u;
inline constexpr std::uint32_t kVkFormatRgba16Float = 97u;
inline constexpr std::uint32_t kVkFormatR32Uint = 98u;
inline constexpr std::uint32_t kVkFormatRgb9e5 = 123u;
inline constexpr std::uint32_t kVkFormatD32FloatS8Uint = 130u;
inline constexpr std::uint32_t kVkImageLayoutGeneral = 1u;
inline constexpr std::uint32_t kVkImageLayoutShaderReadOnly = 5u;
inline constexpr bool kStopBeforeBridgeEvaluateForDiagnostic = false;

enum class RuntimeStatus : std::uint32_t {
  kNative = 0u,
  kWaitingForDispatch,
  kDescriptorContractIncomplete,
  kBridgeInputReadyDiagnostic,
  kTemporalContractUnverified,
  kBridgeFallback,
  kDlssActive,
};

struct ResolvedSlot {
  reshade::api::descriptor_type type = reshade::api::descriptor_type::sampler;
  reshade::api::resource_view view = {0u};
  reshade::api::buffer_range buffer = {};
  reshade::api::descriptor_table table = {0u};
  std::uint32_t set_index = std::numeric_limits<std::uint32_t>::max();
  bool found = false;
};

struct ResolvedBindings {
  std::array<ResolvedSlot, kSampledBindings.size()> sampled = {};
  std::array<ResolvedSlot, kStorageBindings.size()> storage = {};
  ResolvedSlot constants = {};
  std::uint32_t constants_descriptor_type = 0u;
};

struct SparseDescriptorSlot {
  reshade::api::descriptor_type type = reshade::api::descriptor_type::sampler;
  reshade::api::resource_view view = {0u};
  reshade::api::buffer_range buffer = {};
  bool valid = false;
};

struct SparseDescriptorTable {
  std::uint64_t epoch = 0u;
  std::array<SparseDescriptorSlot, kSparseBindings.size()> slots = {};
};

struct __declspec(uuid("95bf0125-a20e-4db7-89ad-7d2a1fd73662"))
    SparseDescriptorDeviceData {
  std::shared_mutex mutex;
  std::unordered_map<std::uint64_t, SparseDescriptorTable> tables;
  std::uint64_t next_epoch = 1u;
};

struct CapturedImage {
  std::uint64_t image = 0u;
  std::uint64_t image_view = 0u;
  std::uint32_t format = 0u;
  std::uint32_t width = 0u;
  std::uint32_t height = 0u;
  std::uint32_t mip_level = 0u;
  std::uint32_t array_layer = 0u;
  std::uint32_t layout = 0u;
  bool valid = false;
};

struct TemporalConstantsCaptureDiagnostics {
  const char* detail = "not_attempted";
  dlss::embedded::MappedBufferReadDiagnostics persistent_read = {};
  std::uint64_t buffer = 0u;
  std::uint64_t resource_size = 0u;
  std::uint64_t descriptor_offset = 0u;
  std::uint64_t descriptor_range = 0u;
  std::uint64_t effective_offset = 0u;
  std::uint32_t dynamic_offset = 0u;
  std::uint32_t descriptor_type = 0u;
  std::uint32_t resource_type = 0u;
  std::uint32_t heap = 0u;
  std::uint32_t usage = 0u;
  bool slot_found = false;
  bool remap_attempted = false;
  bool remap_succeeded = false;
  bool remap_pointer_valid = false;
};

struct ImageShape {
  std::uint32_t format = 0u;
  std::uint32_t width = 0u;
  std::uint32_t height = 0u;
  std::uint32_t mip_level = 0u;
  std::uint32_t array_layer = 0u;
  std::uint32_t layout = 0u;

  bool operator==(const ImageShape&) const = default;
};

struct ContractShape {
  std::uint64_t pipeline_layout = 0u;
  std::array<ImageShape, kSampledBindings.size()> sampled = {};
  std::array<ImageShape, kStorageBindings.size()> storage = {};
  std::uint64_t constants_size = 0u;
  std::uint32_t constants_descriptor_type = 0u;

  bool operator==(const ContractShape&) const = default;
};

inline temporal_mode_state::Tracker mode_state;
inline std::atomic<RuntimeStatus> runtime_status = RuntimeStatus::kNative;
inline std::atomic_bool bridge_input_ready_diagnostic_reached = false;
inline std::atomic<float> dlaa_sharpening = 0.f;
inline std::atomic<float> dlaa_sharpening_normalization = 1.f;
// Multiple Vulkan frames may be recorded concurrently. Associate the valid
// DLSS result with the exact native command list that later records final CAS;
// a process-global frame boolean can suppress CAS on the wrong in-flight frame.
// Detroit records the main view and auxiliary full-resolution temporal passes
// into different Vulkan command buffers. Applying NGX to every matching TAA
// dispatch permanently pins one ~100 MiB scratch bundle to each reusable
// command buffer. Learn the command buffers that also record the verified
// scene composite, and run DLSS only on that main-view set.
inline std::shared_mutex main_temporal_command_list_mutex;
inline std::unordered_set<std::uint64_t> main_temporal_command_lists;
// Dec 5 2026 (the author: one-frame flashes of the plain game while walking, many at mission starts): the game keeps adding
// command buffers, and the first TAA in each new one stayed native until the scene composite marked it (no DLSS and
// none of the adapter's effects that frame). The output images (b16) the main view's TAA writes: a new command buffer
// whose TAA writes one of them is the main view at once. Auxiliary TAA passes write other images and stay native.
inline std::array<std::atomic<std::uint64_t>, 4u> main_temporal_output_images = {};
inline std::atomic<std::uint32_t> main_temporal_output_next{0u};
inline std::atomic<std::uint32_t> main_temporal_learned_by_output{0u};
inline thread_local std::uint64_t latest_temporal_command_list = 0u;
inline thread_local std::uint64_t latest_temporal_dispatch_serial = 0u;
inline thread_local reshade::api::pipeline native_temporal_pipeline = {0u};
inline thread_local reshade::api::pipeline_layout native_temporal_pipeline_layout = {0u};
inline thread_local bool auxiliary_temporal_replacement_requested = false;
inline thread_local std::uint64_t auxiliary_temporal_replacement_generation = 0u;
inline std::atomic_uint64_t frame_counter = 0u;
inline std::atomic_uint64_t evaluation_serial = 0u;
inline std::atomic_bool evaluation_serial_tracking_enabled = false;
static_assert(std::atomic_uint64_t::is_always_lock_free);
inline std::mutex contract_mutex;
inline ContractShape last_contract_shape = {};
inline bool has_logged_contract = false;
inline constexpr std::uint64_t kUnloggedTelemetryKey =
    std::numeric_limits<std::uint64_t>::max();
inline constexpr std::uint32_t kMaximumSnapshotDiagnosticLogs = 16u;
inline constexpr std::uint32_t kMaximumBridgeDiagnosticAttempts = 3u;
inline std::atomic_uint64_t last_logged_snapshot_diagnostic_key =
    kUnloggedTelemetryKey;
inline std::atomic_uint32_t snapshot_diagnostic_log_count = 0u;
inline std::atomic_uint32_t bridge_diagnostic_attempt_count = 0u;
inline std::atomic_bool has_logged_bridge_input_ready = false;
inline std::atomic_uint64_t last_logged_dlss_success_key =
    kUnloggedTelemetryKey;
inline std::atomic_uint64_t last_logged_evaluation_key =
    kUnloggedTelemetryKey;
inline std::atomic_bool has_logged_auxiliary_fallback_replay = false;
inline std::atomic_bool has_logged_auxiliary_active = false;
// Serialize mode publication with one temporal evaluation. The tracker mutex
// itself must not cross ReShade/Vulkan calls: private command-buffer creation
// synchronously re-enters the command-list lifecycle callbacks below.
inline std::mutex mode_transition_mutex;

#include "temporal_capture_parts/command_lists_and_mode.inl"

#include "temporal_capture_parts/descriptors_and_capture.inl"

#include "temporal_capture_parts/contract_and_learning.inl"

#include "temporal_capture_parts/after_dispatch.inl"

struct TemporalDispatchCallback {
  [[nodiscard]] renodx::utils::command_action::CallbackResult<
      renodx::utils::command_action::CommandContext<
          renodx::utils::command_action::DispatchArguments>>
  operator()(renodx::utils::command_action::CommandContext<
             renodx::utils::command_action::DispatchArguments>& context) const {
    auxiliary_temporal_replacement_requested = false;
    auxiliary_temporal_replacement_generation = 0u;
    native_temporal_pipeline = {0u};
    native_temporal_pipeline_layout = {0u};
    if (temporal_mode_state::CanUseNativeModeFastPath(mode_state.GetMode())) {
      if (context.cmd_list != nullptr) {
        ObserveTemporalCommandList(
            context.cmd_list->get_native(), NextTemporalDispatchSerial());
      }
      return {};
    }
    auto* shader_state =
        renodx::utils::command_action::GetShaderState(&context);
    if (shader_state != nullptr) {
      auto& compute_state =
          shader_state->stage_states[renodx::utils::shader::COMPUTE_INDEX];
      renodx::utils::shader::PopulateStageState(&compute_state);
      native_temporal_pipeline = compute_state.pipeline_details != nullptr
                                     ? compute_state.pipeline_details->pipeline
                                     : compute_state.pipeline;
      native_temporal_pipeline_layout =
          compute_state.pipeline_details != nullptr
              ? compute_state.pipeline_details->layout
              : reshade::api::pipeline_layout{0u};
    }
    return {
        .post_callback = &AfterNativeTemporalDispatch,
        .replay = true,
    };
  }
};

inline constexpr TemporalDispatchCallback kTemporalDispatchCallback;

inline void Use(DWORD fdw_reason) {
  switch (fdw_reason) {
    case DLL_PROCESS_ATTACH: {
      mode_state.Reset();
      bridge_input_ready_diagnostic_reached.store(false, std::memory_order_relaxed);
      last_logged_snapshot_diagnostic_key.store(
          kUnloggedTelemetryKey,
          std::memory_order_relaxed);
      snapshot_diagnostic_log_count.store(0u, std::memory_order_relaxed);
      bridge_diagnostic_attempt_count.store(0u, std::memory_order_relaxed);
      has_logged_bridge_input_ready.store(false, std::memory_order_relaxed);
      {
        std::unique_lock lock(main_temporal_command_list_mutex);
        main_temporal_command_lists.clear();
      }
      last_logged_dlss_success_key.store(
          kUnloggedTelemetryKey,
          std::memory_order_relaxed);
      evaluation_serial.store(0u, std::memory_order_relaxed);
      evaluation_serial_tracking_enabled.store(false, std::memory_order_relaxed);
      last_logged_evaluation_key.store(
          kUnloggedTelemetryKey,
          std::memory_order_relaxed);
      Log(
          reshade::log::level::info,
          "using Vulkan TLS command metadata; global ReShade state tracking is disabled.");
      reshade::register_event<reshade::addon_event::init_device>(
          OnInitSparseDescriptorDevice);
      reshade::register_event<reshade::addon_event::destroy_device>(
          OnDestroySparseDescriptorDevice);
      reshade::register_event<reshade::addon_event::update_descriptor_tables>(
          OnUpdateSparseDescriptorTables);
      reshade::register_event<reshade::addon_event::copy_descriptor_tables>(
          OnCopySparseDescriptorTables);
      renodx::utils::command_action::Register(
          kTemporalDispatchCallback,
          {
              .shader_hash = supported_build::kTemporalAaShaderCrc,
              .command_types =
                  renodx::utils::command_action::COMMAND_TYPE_DISPATCH,
          });
#ifdef DETROIT_UPSCALER_FSR
      renodx::utils::command_action::Register(
          kTemporalDispatchCallback,
          {
              .shader_hash = supported_build::kTemporalAaUpscaleShaderCrc,
              .command_types =
                  renodx::utils::command_action::COMMAND_TYPE_DISPATCH,
          });
#endif
      reshade::register_event<reshade::addon_event::destroy_command_list>(
          OnDestroyTemporalCommandList);
      reshade::register_event<reshade::addon_event::reset_command_list>(
          OnResetTemporalCommandList);
      break;
    }
    case DLL_PROCESS_DETACH:
      reshade::unregister_event<reshade::addon_event::reset_command_list>(
          OnResetTemporalCommandList);
      reshade::unregister_event<reshade::addon_event::destroy_command_list>(
          OnDestroyTemporalCommandList);
      renodx::utils::command_action::Unregister(kTemporalDispatchCallback);
      reshade::unregister_event<reshade::addon_event::copy_descriptor_tables>(
          OnCopySparseDescriptorTables);
      reshade::unregister_event<reshade::addon_event::update_descriptor_tables>(
          OnUpdateSparseDescriptorTables);
      reshade::unregister_event<reshade::addon_event::destroy_device>(
          OnDestroySparseDescriptorDevice);
      reshade::unregister_event<reshade::addon_event::init_device>(
          OnInitSparseDescriptorDevice);
      // The Vulkan layer owns NGX/Vulkan teardown at vkDestroyDevice. Do not
      // call its ABI while the Windows loader lock is held here.
      mode_state.Reset();
      {
        std::unique_lock lock(main_temporal_command_list_mutex);
        main_temporal_command_lists.clear();
      }
      break;
  }
}

}  // namespace renodx::games::detroitbecomehuman::temporal_capture
