/*
 * SPDX-License-Identifier: MIT
 */

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#include <Windows.h>

#include <bcrypt.h>
#include <detours.h>

#include <vulkan/vulkan.h>
#include <vulkan/vk_layer.h>

#include <nvsdk_ngx_helpers.h>
#include <nvsdk_ngx_helpers_vk.h>
#include <include/reshade.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "dlss_bridge_abi.h"
#include "../supported_build.hpp"
#include "taa_contract.hpp"
#include "adapter_runtime.hpp"
#include "sssr_bridge.hpp"
#include "sssr_runtime.hpp"
#include "xegtao_bridge.hpp"
#include "xegtao_runtime.hpp"
#include "embedded_bootstrap.hpp"
#include "evaluation_trace.hpp"
#include "feature_recording_registry.hpp"
#include "utils/dlss/ngx_vulkan.hpp"
#include "ssgi_state.hpp"
#include "test_tools.hpp"  // kTestLogs (Dec 3 2026)
#ifdef DETROIT_TEST_TOOLS
#include "aim_probe.hpp"   // aim test 3 (Dec 6 2026; test build only since 1.0.1)
#endif
#include "contact_state.hpp"
#include "fg_probe.hpp"
#include "fg_streamline.hpp"
#include "fg_swapchain.hpp"
#ifdef DETROIT_UPSCALER_FSR
#include "fsr_backend.hpp"
namespace fsr = renodx::games::detroitbecomehuman::dlss::fsr;

namespace renodx::games::detroitbecomehuman::dlss {
std::atomic<int> g_dlss_jitter_mode{3};
std::atomic<bool> g_dlss_mv_jittered{false};
}
#endif

namespace ssgi = renodx::games::detroitbecomehuman::dlss::ssgi;
namespace contact = renodx::games::detroitbecomehuman::dlss::contact;
namespace fg_swapchain = renodx::games::detroitbecomehuman::dlss::fg_swapchain;
namespace fg_streamline = renodx::games::detroitbecomehuman::dlss::fg_streamline;
#ifdef DETROIT_RT_POC
#include "rt_poc.hpp"
namespace rt_poc = renodx::games::detroitbecomehuman::dlss::rt_poc;
#endif
// The game's albedo for the GI (Material Colors; all builds since the Dec 2 2026 merge; research builds reach it
// through rt_poc).
#include "albedo_probe.hpp"
namespace albedo_probe = renodx::games::detroitbecomehuman::dlss::albedo_probe;
// Shadows Before Glass (Dec 3 2026; Off by default): told where the upscaler runs (its trace and counters).
#include "glass_copy.hpp"
namespace glass_copy = renodx::games::detroitbecomehuman::dlss::glass_copy;
// GPU crash reporter (Dec 5 2026; test build only, empty functions otherwise).
#include "gpu_crash.hpp"
namespace gpu_crash = renodx::games::detroitbecomehuman::dlss::gpu_crash;
#ifdef DETROIT_TEST_TOOLS
// Ultrawide menu crash (Dec 3 2026, test build only): frame buffers the game makes larger than their images are made
// at the size that fits (see the header). The crash itself is fixed in the game's memory tidy-up
// (defrag_alias_fix.hpp, all builds); this only catches it if it ever comes back.
#include "framebuffer_guard.hpp"
namespace framebuffer_guard = renodx::games::detroitbecomehuman::dlss::framebuffer_guard;
// GPU crash hunt (Dec 3 2026, test build only): frame buffers / render areas wider than their images.
#include "width_check.hpp"
namespace width_check = renodx::games::detroitbecomehuman::dlss::width_check;
#endif

namespace {

constexpr char kProjectId[] = "910b88f3-e60e-4c9d-a959-9a46b3e7dcc3";
constexpr char kEngineVersion[] = "Build12158144";
constexpr std::uint64_t kInstanceExtensionsEnabled = UINT64_C(1) << 0u;
constexpr std::uint64_t kDeviceExtensionsEnabled = UINT64_C(1) << 1u;
constexpr std::uint64_t kReflectedTemporalConstantsSize = 496u;
constexpr std::size_t kMaximumCachedExtensionListBytes = 16u * 1024u;
constexpr std::size_t kMaximumCachedExtensionCount = 64u;
constexpr std::size_t kMaximumAdapterScratchBundles = 8u;
// Lifecycle cleanup can make all eight bundles reusable before its stale
// exact-registry entries are removed. Keep room for both the retiring and the
// newly assigned owners without increasing the actual GPU scratch allocation.
constexpr std::size_t kMaximumFeatureRecordingCandidates =
    kMaximumAdapterScratchBundles * 2u;
constexpr std::array<std::uint32_t, DETROIT_DLSS_TAA_IMAGE_BINDING_COUNT>
    kTemporalImageBindings = {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u, 9u, 16u, 17u, 18u, 19u};

using BootstrapStatus =
    renodx::games::detroitbecomehuman::dlss::embedded::BootstrapStatus;
using renodx::games::detroitbecomehuman::dlss::embedded::
    RestoreVulkanLayerDispatchPointer;

std::mutex bootstrap_mutex;
std::string cached_instance_extensions;
std::string cached_device_extensions;
std::atomic<BootstrapStatus> bootstrap_status = BootstrapStatus::kFirstRunSetup;
std::atomic<bool> executable_verified = false;
std::atomic<bool> hooks_attached = false;
std::atomic<bool> loaded_early = false;
std::atomic<bool> cached_extensions_ready = false;
std::atomic_uint64_t bootstrap_status_revision = 1u;
std::atomic<bool> runtime_command_tracking_enabled = false;
std::atomic<bool> native_command_hooks_installed = false;
std::atomic<std::uintptr_t> fast_command_dispatch_key = 0u;
std::atomic<PFN_vkBeginCommandBuffer> fast_begin_command_buffer = nullptr;
std::atomic<PFN_vkUpdateDescriptorSets> fast_update_descriptor_sets = nullptr;
std::atomic<PFN_vkCmdBindDescriptorSets> fast_cmd_bind_descriptor_sets = nullptr;

static_assert(std::atomic<PFN_vkBeginCommandBuffer>::is_always_lock_free);
static_assert(std::atomic<PFN_vkUpdateDescriptorSets>::is_always_lock_free);
static_assert(std::atomic<PFN_vkCmdBindDescriptorSets>::is_always_lock_free);

PFN_vkCreateInstance reshade_create_instance = nullptr;
PFN_vkCreateDevice reshade_create_device = nullptr;
PFN_vkGetInstanceProcAddr reshade_get_instance_proc_addr = nullptr;
PFN_vkGetDeviceProcAddr reshade_get_device_proc_addr = nullptr;
// ReShade's window surface functions, kept by HookGetInstanceProcAddr with NVIDIA DLSS
// frame generation chosen (the add-on's surface hooks pass through Streamline to them).
fg_streamline::PfnCreateWin32Surface reshade_create_win32_surface = nullptr;
fg_streamline::PfnDestroySurface reshade_destroy_surface = nullptr;

void SetBootstrapStatus(BootstrapStatus status, std::string detail);

enum class BridgeDetail : std::uint32_t {
  kNone = 0u,
  kNoActiveDevice = 0xD1550001u,
  kUnsupportedExecutable = 0xD1550002u,
  kExtensionsUnavailable = 0xD1550003u,
  kNgxInitializationFailed = 0xD1550004u,
  kNgxCapabilityUnavailable = 0xD1550005u,
  kInvalidAbi = 0xD1550006u,
  kNotConfigured = 0xD1550007u,
  kNativeMode = 0xD1550008u,
  kTemporalContractUnverified = 0xD1550009u,
  kInvalidFrame = 0xD155000Au,
  kFeatureCreationFailed = 0xD155000Bu,
  kEvaluationFailed = 0xD155000Cu,
  kCommandStateUnrestorable = 0xD155000Du,
  kAdapterUnavailable = 0xD155000Eu,
  kAdapterPrepareFailed = 0xD155000Fu,
  kAdapterCommitFailed = 0xD1550010u,
  kDeviceIdentityMismatch = 0xD1550011u,
  kFeatureCreationPending = 0xD1550012u,
};

constexpr std::uint32_t kAdapterPrepareDetailBase = 0xD1551000u;
constexpr std::uint32_t kAdapterCommitDetailBase = 0xD1552000u;

HMODULE layer_module = nullptr;
std::mutex trace_mutex;
HANDLE trace_file = INVALID_HANDLE_VALUE;

template <typename Handle>
std::uint64_t ToOpaque(Handle handle) {
  if constexpr (std::is_pointer_v<Handle>) {
    return static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(handle));
  } else {
    return static_cast<std::uint64_t>(handle);
  }
}

template <typename Handle>
Handle FromOpaque(std::uint64_t handle) {
  if constexpr (std::is_pointer_v<Handle>) {
    return reinterpret_cast<Handle>(static_cast<std::uintptr_t>(handle));
  } else {
    return static_cast<Handle>(handle);
  }
}

template <typename Dispatchable>
std::uintptr_t DispatchKey(Dispatchable handle) {
  if (handle == VK_NULL_HANDLE) return 0u;
  return reinterpret_cast<std::uintptr_t>(*reinterpret_cast<void* const*>(handle));
}

std::wstring GetModulePath(HMODULE module) {
  std::vector<wchar_t> buffer(1024u);
  for (;;) {
    const DWORD length = GetModuleFileNameW(module, buffer.data(), static_cast<DWORD>(buffer.size()));
    if (length == 0u) return {};
    if (length < buffer.size() - 1u) return std::wstring(buffer.data(), length);
    buffer.resize(buffer.size() * 2u);
  }
}

std::wstring GetLayerDirectory() {
  const std::filesystem::path module_path(GetModulePath(layer_module));
  return module_path.empty() ? std::wstring() : module_path.parent_path().wstring();
}

void Trace(std::string_view message) {
  const auto directory = GetLayerDirectory();
  if (directory.empty()) return;
  const auto path = std::filesystem::path(directory) / L"DetroitDLSSBootstrap.log";
  const std::lock_guard lock(trace_mutex);
  if (trace_file == INVALID_HANDLE_VALUE) {
    trace_file = CreateFileW(
        path.c_str(),
        FILE_APPEND_DATA,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        nullptr,
        OPEN_ALWAYS,
        FILE_ATTRIBUTE_NORMAL,
        nullptr);
  }
  if (trace_file == INVALID_HANDLE_VALUE) return;
  DWORD written = 0u;
  (void)WriteFile(
      trace_file,
      message.data(),
      static_cast<DWORD>(std::min<std::size_t>(message.size(), MAXDWORD)),
      &written,
      nullptr);
  static constexpr char newline[] = "\r\n";
  (void)WriteFile(trace_file, newline, 2u, &written, nullptr);
}

void TraceEvaluationMessage(
    std::string_view message,
    reshade::log::level level = reshade::log::level::info) noexcept {
  try {
    Trace(message);
    const std::string reshade_message =
        std::string("Detroit DLSS bridge: ") + std::string(message);
    reshade::log::message(level, reshade_message.c_str());
  } catch (...) {
    // Diagnostics must not change bridge control flow.
  }
}

void CloseTraceFile() {
  const std::lock_guard lock(trace_mutex);
  if (trace_file == INVALID_HANDLE_VALUE) return;
  (void)FlushFileBuffers(trace_file);
  CloseHandle(trace_file);
  trace_file = INVALID_HANDLE_VALUE;
}

struct EvaluationTraceConfiguration final {
  bool first_three = false;
};

const EvaluationTraceConfiguration& GetEvaluationTraceConfiguration() {
  static const EvaluationTraceConfiguration configuration = [] {
    const auto module_path = std::filesystem::path(GetModulePath(layer_module));
    if (module_path.empty()) return EvaluationTraceConfiguration{};
    const auto ini_path = module_path.parent_path() / L"ReShade.ini";
    const bool first_three =
        GetPrivateProfileIntW(
            L"renodx-dev",
            L"DetroitDLSSTraceFirstThree",
            0,
            ini_path.c_str())
        == 1;
    return EvaluationTraceConfiguration{
        .first_three = first_three,
    };
  }();
  return configuration;
}

enum class TraceNgxCall : std::uint8_t {
  kNone,
  kInitialize,
  kCreate,
  kEvaluate,
};

constexpr std::string_view TraceNgxCallName(TraceNgxCall call) noexcept {
  switch (call) {
    case TraceNgxCall::kNone:
      return "none";
    case TraceNgxCall::kInitialize:
      return "initialize";
    case TraceNgxCall::kCreate:
      return "create";
    case TraceNgxCall::kEvaluate:
      return "evaluate";
  }
  return "invalid_call";
}

struct EvaluationTraceRecord final {
  std::uint32_t trace_window = 0u;
  std::uint32_t attempt = 0u;
  std::uint64_t frame = 0u;
  DetroitDlssMode mode = DETROIT_DLSS_MODE_NATIVE;
  std::uint64_t recording_generation = 0u;
  std::uint64_t feature_generation = 0u;
  TraceNgxCall ngx_call = TraceNgxCall::kNone;
  NVSDK_NGX_Result ngx_result = NVSDK_NGX_Result_Success;
  VkResult vk_result = VK_SUCCESS;
  renodx::games::detroitbecomehuman::dlss::AdapterResult prepare = {};
  renodx::games::detroitbecomehuman::dlss::AdapterResult commit = {};
  std::uint64_t command_buffer = 0u;
  std::uint64_t consumer_image = 0u;
  std::uint64_t consumer_view = 0u;
  bool ngx_called = false;
  bool prepare_called = false;
  bool commit_called = false;
};

void TraceEvaluationTerminal(
    const EvaluationTraceRecord& record,
    renodx::games::detroitbecomehuman::dlss::EvaluationTerminal terminal) noexcept {
  if (record.attempt == 0u) return;
  try {
    TraceEvaluationMessage(std::format(
        "DLSS trace_window={} attempt={} terminal={} ngx_call={} ngx_called={} "
        "frame={} mode={} "
        "recording_generation={} feature_generation={} ngx_result={} vk_result={} "
        "prepare_called={} prepare_status={} prepare_detail={} prepare_vk={} "
        "commit_called={} commit_status={} commit_detail={} commit_vk={} "
        "command_buffer=0x{:X} consumer_binding=b16 consumer_image=0x{:X} "
        "consumer_view=0x{:X}",
        record.trace_window,
        record.attempt,
        renodx::games::detroitbecomehuman::dlss::EvaluationTerminalName(terminal),
        TraceNgxCallName(record.ngx_call),
        record.ngx_called,
        record.frame,
        static_cast<std::uint32_t>(record.mode),
        record.recording_generation,
        record.feature_generation,
        static_cast<std::int32_t>(record.ngx_result),
        static_cast<std::int32_t>(record.vk_result),
        record.prepare_called,
        static_cast<std::uint32_t>(record.prepare.status),
        static_cast<std::uint32_t>(record.prepare.detail),
        static_cast<std::int32_t>(record.prepare.vk_result),
        record.commit_called,
        static_cast<std::uint32_t>(record.commit.status),
        static_cast<std::uint32_t>(record.commit.detail),
        static_cast<std::int32_t>(record.commit.vk_result),
        record.command_buffer,
        record.consumer_image,
        record.consumer_view),
        terminal
                == renodx::games::detroitbecomehuman::dlss::
                       EvaluationTerminal::kSuccess
            ? reshade::log::level::info
            : reshade::log::level::warning);
  } catch (...) {
    // Observability must never alter the post-pack success classification.
  }
}

void TraceEvaluationPhase(
    const EvaluationTraceRecord& record,
    std::string_view phase,
    std::string_view state = "begin") noexcept {
  if (record.attempt == 0u) return;
  try {
    TraceEvaluationMessage(std::format(
        "DLSS trace_window={} attempt={} event=phase phase={} state={} "
        "frame={} command_buffer=0x{:X} recording_generation={}",
        record.trace_window,
        record.attempt,
        phase,
        state,
        record.frame,
        record.command_buffer,
        record.recording_generation));
  } catch (...) {
    // Diagnostics must not change bridge control flow.
  }
}

void TraceEvaluationInputs(
    const EvaluationTraceRecord& record,
    const DetroitDlssTemporalFrameInputs& inputs) noexcept {
  if (record.attempt == 0u) return;
  try {
    TraceEvaluationMessage(std::format(
        "DLSS trace_window={} attempt={} event=bridge_input frame={} mode={} "
        "shader=0x{:08X} flags=0x{:X} verification=0x{:X} "
        "verification_missing=0x{:X} command_buffer=0x{:X} "
        "descriptor_set=0x{:X} pipeline_layout=0x{:X} pipeline=0x{:X} "
        "constants_buffer=0x{:X} constants_offset={} constants_size={} "
        "dynamic_offset={} render={}x{} output={}x{} reset={} "
        "jitter=({}, {}) mv_scale=({}, {}) pre_exposure={} sharpening={} "
        "normalization={} color=0x{:X}/0x{:X} depth=0x{:X}/0x{:X} "
        "mv=0x{:X}/0x{:X} exposure=0x{:X}/0x{:X} output=0x{:X}/0x{:X}",
        record.trace_window,
        record.attempt,
        inputs.frame_id,
        static_cast<std::uint32_t>(record.mode),
        inputs.shader_crc,
        inputs.flags,
        inputs.verification_flags,
        DETROIT_DLSS_VERIFY_MANDATORY_MASK & ~inputs.verification_flags,
        inputs.command_buffer,
        inputs.descriptor_set,
        inputs.pipeline_layout,
        inputs.compute_pipeline,
        inputs.constants_buffer,
        inputs.constants_offset,
        inputs.constants_size,
        inputs.constants_dynamic_offset,
        inputs.render_width,
        inputs.render_height,
        inputs.output_width,
        inputs.output_height,
        inputs.reset,
        inputs.jitter_x,
        inputs.jitter_y,
        inputs.motion_vector_scale_x,
        inputs.motion_vector_scale_y,
        inputs.pre_exposure,
        inputs.dlaa_sharpening,
        inputs.dlaa_sharpening_normalization,
        inputs.current_color.image,
        inputs.current_color.image_view,
        inputs.depth.image,
        inputs.depth.image_view,
        inputs.motion_vectors.image,
        inputs.motion_vectors.image_view,
        inputs.exposure.image,
        inputs.exposure.image_view,
        inputs.output.image,
        inputs.output.image_view));
  } catch (...) {
    // Diagnostics must not change bridge control flow.
  }
}


std::wstring GetNgxDataDirectory() {
  DWORD required = GetEnvironmentVariableW(L"LOCALAPPDATA", nullptr, 0u);
  std::wstring base;
  if (required != 0u) {
    base.resize(required);
    const DWORD written = GetEnvironmentVariableW(L"LOCALAPPDATA", base.data(), required);
    if (written != 0u && written < required) base.resize(written);
  }
  if (base.empty()) base = GetLayerDirectory();

  const auto path = std::filesystem::path(base) / L"RenoDX" / L"DetroitBecomeHuman" / L"NGX";
  std::error_code error;
  std::filesystem::create_directories(path, error);
  return error ? base : path.wstring();
}

bool HashFileSha256(
    const std::filesystem::path& path, std::array<std::uint8_t, 32u>* digest) {
  if (digest == nullptr) return false;

  BCRYPT_ALG_HANDLE algorithm = nullptr;
  BCRYPT_HASH_HANDLE hash = nullptr;
  HANDLE file = INVALID_HANDLE_VALUE;
  std::vector<std::uint8_t> hash_object;
  bool success = false;
  do {
    if (BCryptOpenAlgorithmProvider(&algorithm, BCRYPT_SHA256_ALGORITHM, nullptr, 0u) < 0) break;
    DWORD object_size = 0u;
    DWORD copied = 0u;
    if (BCryptGetProperty(
            algorithm,
            BCRYPT_OBJECT_LENGTH,
            reinterpret_cast<PUCHAR>(&object_size),
            sizeof(object_size),
            &copied,
            0u)
        < 0) {
      break;
    }
    hash_object.resize(object_size);
    if (BCryptCreateHash(
            algorithm,
            &hash,
            hash_object.data(),
            static_cast<ULONG>(hash_object.size()),
            nullptr,
            0u,
            0u)
        < 0) {
      break;
    }

    file = CreateFileW(
        path.c_str(),
        GENERIC_READ,
        FILE_SHARE_READ | FILE_SHARE_DELETE,
        nullptr,
        OPEN_EXISTING,
        FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN,
        nullptr);
    if (file == INVALID_HANDLE_VALUE) break;

    std::array<std::uint8_t, 64u * 1024u> buffer = {};
    for (;;) {
      DWORD bytes_read = 0u;
      if (ReadFile(file, buffer.data(), static_cast<DWORD>(buffer.size()), &bytes_read, nullptr)
          == FALSE) {
        break;
      }
      if (bytes_read == 0u) {
        success = BCryptFinishHash(
                      hash, digest->data(), static_cast<ULONG>(digest->size()), 0u)
                  >= 0;
        break;
      }
      if (BCryptHashData(hash, buffer.data(), bytes_read, 0u) < 0) break;
    }
  } while (false);

  if (file != INVALID_HANDLE_VALUE) CloseHandle(file);
  if (hash != nullptr) BCryptDestroyHash(hash);
  if (algorithm != nullptr) BCryptCloseAlgorithmProvider(algorithm, 0u);
  return success;
}

bool CheckSupportedHostExecutable() {
  const std::filesystem::path executable(GetModulePath(nullptr));
  if (_wcsicmp(
          executable.filename().c_str(),
          std::filesystem::path(
              renodx::games::detroitbecomehuman::supported_build::kExecutableName)
              .wstring()
              .c_str())
      != 0) {
    return false;
  }
#ifdef DETROIT_UPSCALER_FSR
  // FSR build: accept any DetroitBecomeHuman.exe (Steam or Epic). The TAA
  // shader CRC contract still has to match before the upscaler is used.
  {
    WIN32_FILE_ATTRIBUTE_DATA fsr_attributes = {};
    std::uint64_t fsr_size = 0u;
    if (GetFileAttributesExW(executable.c_str(), GetFileExInfoStandard, &fsr_attributes) != FALSE) {
      fsr_size = static_cast<std::uint64_t>(fsr_attributes.nFileSizeHigh) << 32u
                 | fsr_attributes.nFileSizeLow;
    }
    reshade::log::message(
        fsr_size == renodx::games::detroitbecomehuman::supported_build::kExecutableSize
            ? reshade::log::level::info
            : reshade::log::level::warning,
        fsr_size == renodx::games::detroitbecomehuman::supported_build::kExecutableSize
            ? "Detroit FSR: executable size matches the Steam reference build."
            : "Detroit FSR: executable differs from the Steam reference build (Epic or other revision); continuing.");
    return true;
  }
#endif

  WIN32_FILE_ATTRIBUTE_DATA attributes = {};
  if (GetFileAttributesExW(executable.c_str(), GetFileExInfoStandard, &attributes) == FALSE) {
    return false;
  }
  const std::uint64_t size =
      static_cast<std::uint64_t>(attributes.nFileSizeHigh) << 32u | attributes.nFileSizeLow;
  if (size != renodx::games::detroitbecomehuman::supported_build::kExecutableSize) return false;

  std::array<std::uint8_t, 32u> digest = {};
  return HashFileSha256(executable, &digest)
         && renodx::games::detroitbecomehuman::supported_build::MatchesExecutableIdentity(
             size, digest);
}

bool IsSupportedHostExecutable() {
  static std::once_flag once;
  static bool supported = false;
  std::call_once(once, [] { supported = CheckSupportedHostExecutable(); });
  return supported;
}

struct NgxDiscovery {
  std::wstring feature_path = GetLayerDirectory();
  std::wstring data_path = GetNgxDataDirectory();
  const wchar_t* feature_paths[1] = {feature_path.c_str()};
  NVSDK_NGX_FeatureCommonInfo feature_info = {};

  NgxDiscovery() {
    feature_info.PathListInfo.Path = feature_paths;
    feature_info.PathListInfo.Length = 1u;
  }
};

struct InstanceState {
  VkInstance instance = VK_NULL_HANDLE;
  PFN_vkGetInstanceProcAddr next_get_instance_proc_addr = nullptr;
  bool ngx_extensions_enabled = false;
  // The instance extensions it was created with, space-separated. Recorded only with
  // NVIDIA DLSS frame generation chosen at startup (its probe compares them).
  std::string enabled_extensions;
  // The Vulkan version it was created for (VkApplicationInfo::apiVersion, 1.0 if none).
  std::uint32_t api_version = 0u;
};

struct DescriptorLayoutBinding {
  std::uint32_t binding = 0u;
  VkDescriptorType descriptor_type = VK_DESCRIPTOR_TYPE_MAX_ENUM;
  std::uint32_t descriptor_count = 0u;
};

struct DescriptorSetLayoutState {
  std::vector<DescriptorLayoutBinding> bindings;
  bool temporal_candidate = false;
  bool dof_composite_candidate = false;
};

struct PipelineLayoutState {
  std::vector<VkDescriptorSetLayout> set_layouts;
  std::vector<VkPushConstantRange> push_constant_ranges;
};

struct BufferDescriptorState {
  VkDescriptorType descriptor_type = VK_DESCRIPTOR_TYPE_MAX_ENUM;
  VkBuffer buffer = VK_NULL_HANDLE;
  VkDeviceSize offset = 0u;
  VkDeviceSize range = 0u;
  DetroitDlssDescriptorSourceFlags source_flags = 0u;
  std::uint64_t update_serial = 0u;
};

struct ImageDescriptorState {
  VkDescriptorType descriptor_type = VK_DESCRIPTOR_TYPE_MAX_ENUM;
  VkSampler sampler = VK_NULL_HANDLE;
  VkImageView image_view = VK_NULL_HANDLE;
  VkImageLayout image_layout = VK_IMAGE_LAYOUT_UNDEFINED;
  DetroitDlssDescriptorSourceFlags source_flags = 0u;
  std::uint64_t update_serial = 0u;
};

struct DescriptorSetState {
  VkDescriptorPool pool = VK_NULL_HANDLE;
  VkDescriptorSetLayout layout = VK_NULL_HANDLE;
  std::unordered_map<std::uint64_t, BufferDescriptorState> buffer_descriptors;
  std::unordered_map<std::uint64_t, ImageDescriptorState> image_descriptors;
};

struct BufferState {
  VkDeviceSize size = 0u;
  VkBufferUsageFlags usage = 0u;
  VkDeviceMemory memory = VK_NULL_HANDLE;
  VkDeviceSize memory_offset = 0u;
  std::vector<std::uint8_t> shadow_bytes;
  std::vector<std::uint8_t> shadow_valid_bytes;
  std::vector<VkDeviceSize> temporal_slot_offsets;
  std::vector<std::uint64_t> temporal_slot_hashes;
  std::vector<VkDeviceSize> temporal_slot_scratch_offsets;
  std::vector<std::uint64_t> temporal_slot_scratch_hashes;
  bool temporal_slot_hashes_primed = false;
};

struct ImageState {
  VkImageCreateFlags flags = 0u;
  VkImageType type = VK_IMAGE_TYPE_2D;
  VkFormat format = VK_FORMAT_UNDEFINED;
  VkExtent3D extent = {};
  std::uint32_t mip_levels = 0u;
  std::uint32_t array_layers = 0u;
  VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;
  VkImageUsageFlags usage = 0u;
};

struct ImageViewState {
  VkImage image = VK_NULL_HANDLE;
  VkImageViewType type = VK_IMAGE_VIEW_TYPE_2D;
  VkFormat format = VK_FORMAT_UNDEFINED;
  VkImageSubresourceRange subresource_range = {};
};

struct MemoryState {
  VkDeviceSize allocation_size = 0u;
  VkMemoryPropertyFlags property_flags = 0u;
  void* mapped_pointer = nullptr;
  VkDeviceSize mapped_offset = 0u;
  VkDeviceSize mapped_size = 0u;
};

struct BoundDescriptorState {
  VkDescriptorSet descriptor_set = VK_NULL_HANDLE;
  VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
  VkDeviceSize dynamic_offset = 0u;
  bool dynamic_offset_valid = false;
};

struct ComputeCommandRestoreState {
  VkPipeline pipeline = VK_NULL_HANDLE;
  VkPipelineLayout descriptor_layout = VK_NULL_HANDLE;
  std::uint32_t first_set = 0u;
  std::vector<VkDescriptorSet> descriptor_sets;
  std::vector<std::uint32_t> dynamic_offsets;
  std::uint64_t recording_generation = 0u;
  bool one_time_submit = false;
};

struct DofCompositeCommandState {
  VkPipeline pipeline = VK_NULL_HANDLE;
  VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
  VkDescriptorSet descriptor_set = VK_NULL_HANDLE;
  std::uint32_t dynamic_offset = 0u;
  bool dynamic_offset_valid = false;
};

struct DynamicDescriptorTemplateEntry {
  std::size_t offset = 0u;
};

struct NarrowBufferMemoryBinding {
  VkDeviceMemory memory = VK_NULL_HANDLE;
  VkDeviceSize offset = 0u;
};

struct NarrowMappedMemory {
  const void* pointer = nullptr;
  VkDeviceSize offset = 0u;
  VkDeviceSize size = 0u;
};

struct DeviceState {
  VkInstance instance = VK_NULL_HANDLE;
  VkPhysicalDevice physical_device = VK_NULL_HANDLE;
  VkDevice device = VK_NULL_HANDLE;
  VkQueue graphics_queue = VK_NULL_HANDLE;
  std::uint32_t graphics_queue_family = std::numeric_limits<std::uint32_t>::max();
  std::uint32_t graphics_queue_index = 0u;
  // Frame generation (phase 2): queues chosen for AMD FSR Frame Generation's swapchain
  // when FrameGeneration was on at startup. VK_NULL_HANDLE when not chosen.
  bool frame_generation_requested = false;
  VkQueue frame_generation_present_queue = VK_NULL_HANDLE;
  std::uint32_t frame_generation_present_family = 0u;
  bool frame_generation_present_borrowed = false;
  VkQueue frame_generation_acquire_queue = VK_NULL_HANDLE;
  std::uint32_t frame_generation_acquire_family = 0u;
  bool frame_generation_acquire_borrowed = false;
  PFN_vkGetInstanceProcAddr next_get_instance_proc_addr = nullptr;
  PFN_vkGetDeviceProcAddr next_get_device_proc_addr = nullptr;
  PFN_vkUpdateDescriptorSets next_update_descriptor_sets = nullptr;
  PFN_vkCreateDescriptorUpdateTemplate next_create_descriptor_update_template = nullptr;
  PFN_vkDestroyDescriptorUpdateTemplate next_destroy_descriptor_update_template = nullptr;
  PFN_vkUpdateDescriptorSetWithTemplate next_update_descriptor_set_with_template = nullptr;
  PFN_vkBindBufferMemory next_bind_buffer_memory = nullptr;
  PFN_vkBindBufferMemory2 next_bind_buffer_memory2 = nullptr;
  PFN_vkDestroyBuffer next_destroy_buffer = nullptr;
  PFN_vkFreeMemory next_free_memory = nullptr;
  PFN_vkMapMemory next_map_memory = nullptr;
  PFN_vkUnmapMemory next_unmap_memory = nullptr;
  PFN_vkBeginCommandBuffer next_begin_command_buffer = nullptr;
  PFN_vkEndCommandBuffer next_end_command_buffer = nullptr;
  PFN_vkQueueSubmit next_queue_submit = nullptr;
  PFN_vkWaitForFences next_wait_for_fences = nullptr;
  PFN_vkCreateFence next_create_fence = nullptr;
  PFN_vkDestroyFence next_destroy_fence = nullptr;
  PFN_vkCmdPipelineBarrier next_cmd_pipeline_barrier = nullptr;
  PFN_vkCreateCommandPool next_create_command_pool = nullptr;
  PFN_vkAllocateCommandBuffers next_allocate_command_buffers = nullptr;
  PFN_vkFreeCommandBuffers next_free_command_buffers = nullptr;
  PFN_vkDestroyCommandPool next_destroy_command_pool = nullptr;
  PFN_vkCmdBindPipeline next_cmd_bind_pipeline = nullptr;
  PFN_vkCmdBindDescriptorSets next_cmd_bind_descriptor_sets = nullptr;
  PFN_vkCmdPushConstants next_cmd_push_constants = nullptr;
  PFN_vkCreatePipelineLayout next_create_pipeline_layout = nullptr;
  PFN_vkDestroyPipelineLayout next_destroy_pipeline_layout = nullptr;
  bool supported_executable = false;
  bool ngx_extensions_enabled = false;
  bool adapter_available = false;
  bool configured = false;
  std::uint64_t identity = 0u;
  std::uint64_t context_identity = 0u;
  std::uint64_t configured_identity = 0u;
  std::atomic<bool> destroying = false;
  DetroitDlssModeSettings settings = {};
  std::unique_ptr<NgxDiscovery> ngx_discovery;
  std::unique_ptr<renodx::utils::dlss::vulkan::NgxContext> ngx_context;
  renodx::utils::dlss::vulkan::OperationResult last_ngx_initialization = {};
  std::atomic<bool> feature_lifecycle_tracking_active = false;
  // False-positive-only filter for command buffers that have ever recorded
  // NGX work. A missing bit proves an arbitrary submission cannot reference a
  // feature and keeps that hot path allocation- and lock-free.
  std::atomic<std::uint64_t> feature_command_buffer_bloom = 0u;
  renodx::games::detroitbecomehuman::dlss::FeatureRecordingRegistry<
      kMaximumFeatureRecordingCandidates>
      feature_recording_candidates;
  bool ngx_shutdown_requested = false;
  renodx::games::detroitbecomehuman::dlss::AdapterRuntime adapter_runtime;
  renodx::games::detroitbecomehuman::dlss::SssrRuntime sssr_runtime;
  bool sssr_available = false;
  renodx::games::detroitbecomehuman::dlss::XegtaoRuntime xegtao_runtime;
  bool xegtao_available = false;
  std::atomic<std::uint64_t> last_adapter_failure = 0u;
  std::atomic<std::uint64_t> last_ngx_failure = 0u;
  renodx::games::detroitbecomehuman::dlss::FirstThreeAttemptWindow
      evaluation_trace_window;
  // BridgeEvaluate holds mutex while this reusable snapshot is populated and
  // consumed, so steady-state evaluation does not allocate copies of the
  // command buffer's descriptor and dynamic-offset vectors every frame.
  ComputeCommandRestoreState evaluation_restore_state;
  std::mutex mutex;

  std::shared_mutex descriptor_template_mutex;
  std::unordered_map<std::uint64_t, DynamicDescriptorTemplateEntry>
      dynamic_descriptor_templates;
  std::shared_mutex mapped_buffer_mutex;
  std::unordered_map<std::uint64_t, NarrowBufferMemoryBinding>
      narrow_buffer_bindings;
  std::unordered_map<std::uint64_t, NarrowMappedMemory> narrow_mapped_memories;

  VkPhysicalDeviceMemoryProperties memory_properties = {};
  VkDeviceSize min_uniform_buffer_offset_alignment = 1u;
  std::mutex tracking_mutex;
  std::unordered_map<std::uint64_t, DescriptorSetLayoutState> descriptor_set_layouts;
  std::unordered_map<std::uint64_t, PipelineLayoutState> pipeline_layouts;
  // Filled by the always-on vkCreatePipelineLayout hook; read only by RecordSssr.
  std::unordered_map<std::uint64_t, PipelineLayoutState> sssr_layouts;
  std::unordered_map<std::uint64_t, DescriptorSetState> descriptor_sets;
  std::unordered_map<std::uint64_t, BufferState> buffers;
  std::unordered_map<std::uint64_t, ImageState> images;
  std::unordered_map<std::uint64_t, ImageViewState> image_views;
  std::unordered_map<std::uint64_t, MemoryState> memories;
  std::unordered_map<
      std::uint64_t,
      std::unordered_map<std::uint64_t, BoundDescriptorState>>
      command_buffer_descriptors;
  std::unordered_map<std::uint64_t, ComputeCommandRestoreState>
      command_buffer_restore_states;
  std::unordered_map<std::uint64_t, DofCompositeCommandState>
      command_buffer_dof_composite_states;
  std::unordered_map<std::uint64_t, std::uint64_t>
      command_buffer_recording_generations;
  std::uint64_t next_recording_generation = 1u;
};

BridgeDetail MakeAdapterBridgeDetail(
    bool preparing,
    renodx::games::detroitbecomehuman::dlss::AdapterDetail detail) {
  const std::uint32_t base = preparing ? kAdapterPrepareDetailBase : kAdapterCommitDetailBase;
  return static_cast<BridgeDetail>(base | (static_cast<std::uint32_t>(detail) & 0xFFu));
}

void TraceAdapterFailureOnce(
    DeviceState* state,
    bool preparing,
    const renodx::games::detroitbecomehuman::dlss::AdapterResult& result) {
  if (state == nullptr) return;
  const std::uint64_t stage = preparing ? 1u : 2u;
  const std::uint64_t key = stage << 56u
                            | static_cast<std::uint64_t>(result.detail) << 32u
                            | static_cast<std::uint32_t>(result.vk_result);
  if (state->last_adapter_failure.exchange(key, std::memory_order_acq_rel) == key) return;

  std::string message = preparing ? "DLSS adapter prepare failed" : "DLSS adapter commit failed";
  message += ": status ";
  message += std::to_string(static_cast<std::uint32_t>(result.status));
  message += ", detail ";
  message += std::to_string(static_cast<std::uint32_t>(result.detail));
  message += ", VkResult ";
  message += std::to_string(static_cast<std::int32_t>(result.vk_result));
  Trace(message);
}

void TraceNgxFailureOnce(
    DeviceState* state,
    std::uint32_t stage,
    std::string_view stage_name,
    NVSDK_NGX_Result ngx_result) {
  if (state == nullptr) return;
  const std::uint64_t key = static_cast<std::uint64_t>(stage) << 32u
                            | static_cast<std::uint32_t>(ngx_result);
  if (state->last_ngx_failure.exchange(key, std::memory_order_acq_rel) == key) return;

  std::string message = "DLSS NGX ";
  message.append(stage_name);
  message += " failed: result ";
  message += std::to_string(static_cast<std::int32_t>(ngx_result));
  Trace(message);
}

std::mutex state_mutex;
std::unordered_map<std::uintptr_t, std::shared_ptr<InstanceState>> instances;
std::unordered_map<std::uintptr_t, std::shared_ptr<DeviceState>> devices;
std::weak_ptr<DeviceState> active_device;
std::atomic<std::uint64_t> active_device_identity = 0u;
std::atomic<std::uint64_t> device_registry_generation = 1u;
std::atomic<std::uint64_t> next_device_identity = 1u;

std::shared_ptr<InstanceState> FindInstance(VkInstance instance) {
  const std::lock_guard lock(state_mutex);
  const auto found = instances.find(DispatchKey(instance));
  return found == instances.end() ? nullptr : found->second;
}

std::shared_ptr<InstanceState> FindInstance(VkPhysicalDevice physical_device) {
  const std::lock_guard lock(state_mutex);
  const auto found = instances.find(DispatchKey(physical_device));
  return found == instances.end() ? nullptr : found->second;
}

std::shared_ptr<DeviceState> FindDevice(VkDevice device) {
  const std::lock_guard lock(state_mutex);
  const auto found = devices.find(DispatchKey(device));
  return found == devices.end() ? nullptr : found->second;
}

template <typename Dispatchable>
const std::shared_ptr<DeviceState>& FindDeviceCached(Dispatchable handle) {
  struct ThreadCache {
    std::uintptr_t dispatch_key = 0u;
    std::uint64_t generation = 0u;
    std::shared_ptr<DeviceState> state;
  };
  thread_local ThreadCache cache;

  const std::uintptr_t dispatch_key = DispatchKey(handle);
  const std::uint64_t generation =
      device_registry_generation.load(std::memory_order_acquire);
  if (cache.dispatch_key == dispatch_key && cache.generation == generation) {
    return cache.state;
  }

  const std::lock_guard lock(state_mutex);
  const auto found = devices.find(dispatch_key);
  cache.dispatch_key = dispatch_key;
  cache.generation = device_registry_generation.load(std::memory_order_relaxed);
  cache.state = found == devices.end() ? nullptr : found->second;
  return cache.state;
}

template <typename Dispatchable>
DeviceState* FindDeviceFast(Dispatchable handle) {
  return FindDeviceCached(handle).get();
}

template <typename Dispatchable>
std::shared_ptr<DeviceState> FindDeviceSharedFast(Dispatchable handle) {
  return FindDeviceCached(handle);
}

struct ThreadComputeCommandState {
  std::uint64_t command_buffer = 0u;
  VkPipeline pipeline = VK_NULL_HANDLE;
  VkPipelineLayout descriptor_layout = VK_NULL_HANDLE;
  VkDescriptorSet descriptor_set = VK_NULL_HANDLE;
  std::uint32_t constants_dynamic_offset = 0u;
  VkCommandBufferUsageFlags begin_flags = 0u;
  std::uint64_t recording_generation = 0u;
  bool recording_active = false;
  bool descriptor_bound_after_begin = false;
  bool evaluation_claimed = false;
  bool dof_composite_descriptor_set_bound = false;
};

struct ThreadDynamicDescriptorUpdateScope {
  VkDevice device = VK_NULL_HANDLE;
  std::uint32_t write_count = 0u;
  const VkWriteDescriptorSet* writes = nullptr;
  VkDescriptorSet template_descriptor_set = VK_NULL_HANDLE;
  VkDescriptorUpdateTemplate descriptor_update_template = VK_NULL_HANDLE;
  const void* template_data = nullptr;
};

ThreadDynamicDescriptorUpdateScope& GetCurrentDynamicDescriptorUpdateScope() {
  thread_local ThreadDynamicDescriptorUpdateScope scope;
  return scope;
}

ThreadComputeCommandState& GetCurrentThreadComputeCommandState() {
  thread_local ThreadComputeCommandState state;
  return state;
}

// The game's compute descriptor bindings in the command buffer being recorded
// on this thread. Our passes bind their own set 1 on the compute bind point,
// which by the Vulkan rules disturbs the game's sets >= 1; the game relies on
// some of them staying bound after the SSR pass (its skin pass reads the set 2
// bound earlier - when we replaced it, skin turned black or white). After our
// passes the calls that produced the current bindings are replayed in their
// original order, which restores exactly the state the game left.
struct ComputeBindCall {
  std::uint64_t sequence = 0u;
  VkPipelineLayout layout = VK_NULL_HANDLE;
  std::uint32_t first_set = 0u;
  std::uint32_t set_count = 0u;
  std::array<VkDescriptorSet, 4u> sets = {};
  std::uint32_t dynamic_offset_count = 0u;
  std::array<std::uint32_t, 32u> dynamic_offsets = {};
};

struct ThreadComputeBindHistory {
  std::uint64_t command_buffer = 0u;
  std::uint64_t sequence = 0u;
  // Per set index: the call that last bound it (sequence 0 = never bound).
  std::array<ComputeBindCall, 4u> latest = {};
  bool overflow = false;  // a call we could not record: do not restore
};

ThreadComputeBindHistory& GetComputeBindHistory() {
  thread_local ThreadComputeBindHistory history;
  return history;
}

void ResetComputeBindHistory(VkCommandBuffer command_buffer) {
  auto& history = GetComputeBindHistory();
  history = {};
  history.command_buffer = ToOpaque(command_buffer);
}

void RecordComputeBind(
    VkCommandBuffer command_buffer, VkPipelineLayout layout, std::uint32_t first_set,
    std::uint32_t set_count, const VkDescriptorSet* sets, std::uint32_t dynamic_offset_count,
    const std::uint32_t* dynamic_offsets) {
  auto& history = GetComputeBindHistory();
  if (history.command_buffer != ToOpaque(command_buffer)) ResetComputeBindHistory(command_buffer);
  if (set_count == 0u || sets == nullptr) return;
  if (first_set + set_count > history.latest.size()
      || dynamic_offset_count > ComputeBindCall{}.dynamic_offsets.size()
      || (dynamic_offset_count != 0u && dynamic_offsets == nullptr)) {
    history.overflow = true;
    return;
  }
  ComputeBindCall call = {};
  call.sequence = ++history.sequence;
  call.layout = layout;
  call.first_set = first_set;
  call.set_count = set_count;
  std::copy_n(sets, set_count, call.sets.begin());
  call.dynamic_offset_count = dynamic_offset_count;
  if (dynamic_offset_count != 0u) {
    std::copy_n(dynamic_offsets, dynamic_offset_count, call.dynamic_offsets.begin());
  }
  for (std::uint32_t index = first_set; index < first_set + set_count; ++index) {
    history.latest[index] = call;
  }
}

// Replays the game's binding calls after our own passes. False if the history
// does not cover this command buffer (nothing is replayed then).
bool RestoreGameComputeBindings(
    PFN_vkCmdBindDescriptorSets bind_descriptor_sets, VkCommandBuffer command_buffer) {
  auto& history = GetComputeBindHistory();
  if (bind_descriptor_sets == nullptr || history.overflow
      || history.command_buffer != ToOpaque(command_buffer)) {
    return false;
  }
  std::array<const ComputeBindCall*, 4u> calls = {};
  std::uint32_t count = 0u;
  for (const auto& call : history.latest) {
    if (call.sequence == 0u) continue;
    bool seen = false;
    for (std::uint32_t index = 0u; index < count; ++index) {
      seen |= calls[index]->sequence == call.sequence;
    }
    if (!seen) calls[count++] = &call;
  }
  std::sort(calls.begin(), calls.begin() + count,
            [](const ComputeBindCall* a, const ComputeBindCall* b) {
              return a->sequence < b->sequence;
            });
  for (std::uint32_t index = 0u; index < count; ++index) {
    const auto& call = *calls[index];
    bind_descriptor_sets(
        command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, call.layout, call.first_set,
        call.set_count, call.sets.data(), call.dynamic_offset_count,
        call.dynamic_offset_count != 0u ? call.dynamic_offsets.data() : nullptr);
  }
  return true;
}

bool ReadCommandRecordingMetadata(
    std::uint64_t command_buffer,
    std::uint64_t pipeline_layout,
    std::uint64_t descriptor_set,
    bool claim_evaluation,
    renodx::games::detroitbecomehuman::dlss::embedded::
        CommandRecordingMetadata* metadata) {
  if (metadata == nullptr) return false;
  *metadata = {};
  auto& local = GetCurrentThreadComputeCommandState();
  if (command_buffer == 0u || !local.recording_active
      || !local.descriptor_bound_after_begin
      || local.recording_generation == 0u
      || local.command_buffer != command_buffer
      || local.descriptor_layout == VK_NULL_HANDLE
      || local.descriptor_set == VK_NULL_HANDLE
      || (claim_evaluation
          && (pipeline_layout == 0u || descriptor_set == 0u))
      || (pipeline_layout != 0u
          && ToOpaque(local.descriptor_layout) != pipeline_layout)
      || (descriptor_set != 0u
          && ToOpaque(local.descriptor_set) != descriptor_set)
      || (claim_evaluation && local.evaluation_claimed)) {
    return false;
  }
  if (claim_evaluation) local.evaluation_claimed = true;
  *metadata = {
      .command_buffer = command_buffer,
      .pipeline_layout = ToOpaque(local.descriptor_layout),
      .descriptor_set = ToOpaque(local.descriptor_set),
      .recording_generation = local.recording_generation,
      .begin_flags = local.begin_flags,
      .constants_dynamic_offset = local.constants_dynamic_offset,
  };
  return true;
}

class ThreadComputeCommandStates final {
 public:
  ThreadComputeCommandState& operator[](std::uint64_t command_buffer) {
    if (cached_command_buffer_ == command_buffer && cached_state_ != nullptr) {
      return *cached_state_;
    }
    auto [entry, inserted] = states_.try_emplace(command_buffer);
    (void)inserted;
    cached_command_buffer_ = command_buffer;
    // Rehash invalidates iterators, but unordered_map keeps references and
    // pointers to elements valid. Erase explicitly invalidates this cache.
    cached_state_ = &entry->second;
    return *cached_state_;
  }

  ThreadComputeCommandState* Find(std::uint64_t command_buffer) {
    if (cached_command_buffer_ == command_buffer && cached_state_ != nullptr) {
      return cached_state_;
    }
    const auto found = states_.find(command_buffer);
    if (found == states_.end()) return nullptr;
    cached_command_buffer_ = command_buffer;
    cached_state_ = &found->second;
    return cached_state_;
  }

 private:
  std::unordered_map<std::uint64_t, ThreadComputeCommandState> states_;
  std::uint64_t cached_command_buffer_ = 0u;
  ThreadComputeCommandState* cached_state_ = nullptr;
};

ThreadComputeCommandStates& GetThreadComputeCommandStates() {
  thread_local ThreadComputeCommandStates states;
  return states;
}

constexpr std::uint64_t DescriptorSlotKey(
    std::uint32_t binding, std::uint32_t array_element) {
  return static_cast<std::uint64_t>(binding) << 32u | array_element;
}

constexpr std::uint64_t CommandDescriptorKey(
    std::uint32_t set_index, std::uint32_t binding) {
  return static_cast<std::uint64_t>(set_index) << 32u | binding;
}

bool IsBufferDescriptorType(VkDescriptorType descriptor_type) {
  return descriptor_type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER
         || descriptor_type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC
         || descriptor_type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
         || descriptor_type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC;
}

bool IsDynamicBufferDescriptorType(VkDescriptorType descriptor_type) {
  return descriptor_type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC
         || descriptor_type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC;
}

bool IsImageDescriptorType(VkDescriptorType descriptor_type) {
  return descriptor_type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
         || descriptor_type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE
         || descriptor_type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
         || descriptor_type == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT;
}

constexpr std::uint64_t BindingMask(std::uint32_t binding) {
  return binding < 64u ? UINT64_C(1) << binding : 0u;
}

constexpr std::uint32_t MipExtent(std::uint32_t extent, std::uint32_t mip_level) {
  return mip_level >= 32u ? 1u : std::max(extent >> mip_level, 1u);
}


bool HasDofCompositePushConstantRange(const PipelineLayoutState& layout) {
  if (layout.push_constant_ranges.size() != 1u) return false;
  const auto& range = layout.push_constant_ranges[0u];
  return range.offset == 0u && range.size == 112u
      && (range.stageFlags & VK_SHADER_STAGE_COMPUTE_BIT) != 0u;
}


std::shared_ptr<DeviceState> GetActiveDevice() {
  const std::lock_guard lock(state_mutex);
  return active_device.lock();
}

bool IsActiveDevice(const std::shared_ptr<DeviceState>& state) {
  return state != nullptr && state->identity != 0u
         && active_device_identity.load(std::memory_order_acquire)
                == state->identity;
}

bool ReadCachedNgxExtensions(
    bool instance_extensions,
    std::vector<std::string>* required_extensions) {
  if (required_extensions == nullptr) return false;
  std::string serialized;
  {
    const std::lock_guard lock(bootstrap_mutex);
    serialized = instance_extensions
                     ? cached_instance_extensions
                     : cached_device_extensions;
  }
  if (serialized.size() >= kMaximumCachedExtensionListBytes) return false;
  if (serialized.empty()) return true;

  std::string_view list(serialized);
  std::size_t start = 0u;
  while (start <= list.size()) {
    const auto end = list.find(';', start);
    const auto item = list.substr(
        start,
        end == std::string_view::npos ? list.size() - start : end - start);
    if (item.empty() || item.size() >= VK_MAX_EXTENSION_NAME_SIZE) return false;
    if (std::any_of(
            item.begin(), item.end(), [](char character) {
              return character < 0x21 || character > 0x7Eu;
            })) {
      return false;
    }
    if (std::none_of(
            required_extensions->begin(),
            required_extensions->end(),
            [item](const std::string& existing) { return existing == item; })) {
      required_extensions->emplace_back(item);
      if (required_extensions->size() > kMaximumCachedExtensionCount) return false;
    }
    if (end == std::string_view::npos) break;
    start = end + 1u;
  }
  return true;
}

bool BuildCachedExtensionList(
    std::uint32_t original_count,
    const char* const* original_names,
    const std::vector<std::string>& required,
    std::vector<std::string>* storage,
    std::vector<const char*>* enabled_names) {
  if (storage == nullptr || enabled_names == nullptr
      || (original_count != 0u && original_names == nullptr)) {
    return false;
  }
  storage->reserve(static_cast<std::size_t>(original_count) + required.size());
  for (std::uint32_t index = 0u; index < original_count; ++index) {
    if (original_names[index] == nullptr || original_names[index][0] == '\0') return false;
    storage->emplace_back(original_names[index]);
  }
  for (const auto& name : required) {
    if (std::none_of(storage->begin(), storage->end(), [&name](const std::string& item) {
          return item == name;
        })) {
      storage->push_back(name);
    }
  }
  enabled_names->reserve(storage->size());
  for (const auto& name : *storage) enabled_names->push_back(name.c_str());
  return true;
}

bool PhysicalDeviceSupportsRequiredExtensions(
    PFN_vkGetInstanceProcAddr get_instance_proc_addr,
    VkInstance instance,
    VkPhysicalDevice physical_device,
    const std::vector<std::string>& required) {
  if (required.empty()) return true;
  if (get_instance_proc_addr == nullptr || instance == VK_NULL_HANDLE
      || physical_device == VK_NULL_HANDLE) {
    return false;
  }
  const auto enumerate = reinterpret_cast<PFN_vkEnumerateDeviceExtensionProperties>(
      get_instance_proc_addr(instance, "vkEnumerateDeviceExtensionProperties"));
  if (enumerate == nullptr) return false;

  std::vector<VkExtensionProperties> available;
  for (std::uint32_t attempt = 0u; attempt < 3u; ++attempt) {
    std::uint32_t count = 0u;
    if (enumerate(physical_device, nullptr, &count, nullptr) != VK_SUCCESS) return false;
    available.resize(count);
    const VkResult result = enumerate(
        physical_device,
        nullptr,
        &count,
        available.empty() ? nullptr : available.data());
    available.resize(count);
    if (result == VK_SUCCESS) break;
    if (result != VK_INCOMPLETE || attempt == 2u) return false;
  }

  return std::all_of(required.begin(), required.end(), [&available](const std::string& name) {
    return std::any_of(
        available.begin(),
        available.end(),
        [&name](const VkExtensionProperties& property) {
          return name == property.extensionName;
        });
  });
}

NVSDK_NGX_PerfQuality_Value ToNgxQuality() {
  return NVSDK_NGX_PerfQuality_Value_DLAA;
}

std::uint32_t ToNgxCreateFlags(DetroitDlssCreateFlags flags) {
  std::uint32_t ngx_flags = NVSDK_NGX_DLSS_Feature_Flags_None;
  if ((flags & DETROIT_DLSS_CREATE_HDR) != 0u) {
    ngx_flags |= NVSDK_NGX_DLSS_Feature_Flags_IsHDR;
  }
  if ((flags & DETROIT_DLSS_CREATE_MOTION_VECTORS_LOW_RESOLUTION) != 0u) {
    ngx_flags |= NVSDK_NGX_DLSS_Feature_Flags_MVLowRes;
  }
  if ((flags & DETROIT_DLSS_CREATE_DEPTH_INVERTED) != 0u) {
    ngx_flags |= NVSDK_NGX_DLSS_Feature_Flags_DepthInverted;
  }
  if ((flags & DETROIT_DLSS_CREATE_MOTION_VECTORS_JITTERED) != 0u
      && renodx::games::detroitbecomehuman::dlss::g_dlss_mv_jittered.load(std::memory_order_relaxed)) {
    ngx_flags |= NVSDK_NGX_DLSS_Feature_Flags_MVJittered;
  }
  if ((flags & DETROIT_DLSS_CREATE_AUTO_EXPOSURE) != 0u) {
    ngx_flags |= NVSDK_NGX_DLSS_Feature_Flags_AutoExposure;
  }
  return ngx_flags;
}

std::uint64_t CommandBufferBloomBit(std::uint64_t command_buffer) {
  command_buffer ^= command_buffer >> 33u;
  command_buffer *= UINT64_C(0xff51afd7ed558ccd);
  command_buffer ^= command_buffer >> 33u;
  return UINT64_C(1) << (command_buffer & 63u);
}


bool PublishThreadCommandRecordingLocked(
    DeviceState* state,
    std::uint64_t command_buffer,
    ThreadComputeCommandState* local) {
  if (state == nullptr || command_buffer == 0u || local == nullptr
      || !local->recording_active) {
    return false;
  }

  const auto published_generation =
      state->command_buffer_recording_generations.find(command_buffer);
  if (local->recording_generation == 0u) {
    if (published_generation
        != state->command_buffer_recording_generations.end()) {
      return false;
    }
    auto generation = state->next_recording_generation++;
    if (generation == 0u) {
      generation = state->next_recording_generation++;
    }
    local->recording_generation = generation;
  } else if (
      published_generation
          == state->command_buffer_recording_generations.end()
      || published_generation->second != local->recording_generation) {
    // A begin/reset on another recording thread invalidated this TLS entry.
    return false;
  }

  state->command_buffer_recording_generations[command_buffer] =
      local->recording_generation;
  return true;
}

void MarkFeatureRecordingCandidateLocked(
    DeviceState* state, VkCommandBuffer command_buffer) {
  const auto handle = ToOpaque(command_buffer);
  (void)state->feature_recording_candidates.Insert(handle);
  // Overflow intentionally falls back to Bloom-only matching, so even the
  // candidate that exhausted the exact registry must publish its bit.
  state->feature_command_buffer_bloom.fetch_or(
      CommandBufferBloomBit(handle), std::memory_order_release);
}

bool MayBeFeatureRecordingCandidate(
    const DeviceState& state, VkCommandBuffer command_buffer) {
  if (command_buffer == VK_NULL_HANDLE
      || !state.feature_lifecycle_tracking_active.load(
          std::memory_order_acquire)) {
    return false;
  }
  const auto bloom = state.feature_command_buffer_bloom.load(
      std::memory_order_acquire);
  const auto handle = ToOpaque(command_buffer);
  if ((bloom & CommandBufferBloomBit(handle)) == 0u) return false;
  return state.feature_recording_candidates.Overflowed()
         || state.feature_recording_candidates.Contains(handle);
}

void UnmarkFeatureRecordingCandidateLocked(
    DeviceState* state, std::uint64_t command_buffer) {
  if (state == nullptr || command_buffer == 0u) return;
  (void)state->feature_recording_candidates.Erase(command_buffer);
  if (!state->feature_recording_candidates.Overflowed()
      && state->feature_recording_candidates.Empty()) {
    state->feature_command_buffer_bloom.store(0u, std::memory_order_release);
  }
}

NVSDK_NGX_Result CoreInitializeProject(
    void*,
    const char* project_id,
    NVSDK_NGX_EngineType engine_type,
    const char* engine_version,
    const wchar_t* application_data_path,
    VkInstance instance,
    VkPhysicalDevice physical_device,
    VkDevice device,
    PFN_vkGetInstanceProcAddr get_instance_proc_addr,
    PFN_vkGetDeviceProcAddr get_device_proc_addr,
    const NVSDK_NGX_FeatureCommonInfo* feature_info,
    NVSDK_NGX_Version sdk_version) {
  return NVSDK_NGX_VULKAN_Init_with_ProjectID(
      project_id,
      engine_type,
      engine_version,
      application_data_path,
      instance,
      physical_device,
      device,
      get_instance_proc_addr,
      get_device_proc_addr,
      feature_info,
      sdk_version);
}

NVSDK_NGX_Result CoreGetCapabilityParameters(
    void*, NVSDK_NGX_Parameter** parameters) {
  return NVSDK_NGX_VULKAN_GetCapabilityParameters(parameters);
}

NVSDK_NGX_Result CoreGetParameterI(
    void*, NVSDK_NGX_Parameter* parameters, const char* name, int* value) {
  return NVSDK_NGX_Parameter_GetI(parameters, name, value);
}

NVSDK_NGX_Result CoreQueryMode(
    void*,
    NVSDK_NGX_Parameter* parameters,
    const renodx::utils::dlss::vulkan::ModeQuery* query,
    renodx::utils::dlss::vulkan::ModeSettings* settings) {
  return NGX_DLSS_GET_OPTIMAL_SETTINGS(
      parameters,
      query->output_width,
      query->output_height,
      query->mode,
      &settings->optimal_width,
      &settings->optimal_height,
      &settings->maximum_width,
      &settings->maximum_height,
      &settings->minimum_width,
      &settings->minimum_height,
      &settings->sharpness);
}

NVSDK_NGX_Result CoreAllocateParameters(
    void*, NVSDK_NGX_Parameter** parameters) {
  return NVSDK_NGX_VULKAN_AllocateParameters(parameters);
}

NVSDK_NGX_Result CoreDestroyParameters(
    void*, NVSDK_NGX_Parameter* parameters) {
  return NVSDK_NGX_VULKAN_DestroyParameters(parameters);
}

NVSDK_NGX_Result CoreCreateFeature(
    void*,
    VkDevice device,
    VkCommandBuffer command_buffer,
    NVSDK_NGX_Handle** feature,
    NVSDK_NGX_Parameter* parameters,
    const renodx::utils::dlss::vulkan::FeatureConfig* config) {
  NVSDK_NGX_DLSS_Create_Params create_parameters = {};
  create_parameters.Feature.InWidth = config->render_width;
  create_parameters.Feature.InHeight = config->render_height;
  create_parameters.Feature.InTargetWidth = config->output_width;
  create_parameters.Feature.InTargetHeight = config->output_height;
  create_parameters.Feature.InPerfQualityValue =
      (config->render_width != config->output_width || config->render_height != config->output_height)
          ? NVSDK_NGX_PerfQuality_Value_MaxQuality
          : static_cast<NVSDK_NGX_PerfQuality_Value>(config->mode);
  create_parameters.InFeatureCreateFlags = static_cast<int>(config->create_flags);
  // DLSSPreset in [renodx-preset1]: 0 = the driver's default, 1.. = preset A, B, ...
  // The choice is applied to every quality mode. Takes effect when the feature is created.
  {
    float preset_choice = 0.f;
    (void)reshade::get_config_value(nullptr, "renodx-preset1", "DLSSPreset", preset_choice);
    constexpr unsigned kPresetValues[] = {0u, 1u, 2u, 3u, 4u, 5u, 6u, 10u, 11u, 12u, 13u};
    const int preset_index = static_cast<int>(preset_choice + 0.5f);
    if (parameters != nullptr && preset_index > 0
        && preset_index < static_cast<int>(std::size(kPresetValues))) {
      const unsigned preset = kPresetValues[preset_index];
      for (const char* name : {"DLSS.Hint.Render.Preset.DLAA", "DLSS.Hint.Render.Preset.Quality",
                               "DLSS.Hint.Render.Preset.Balanced", "DLSS.Hint.Render.Preset.Performance",
                               "DLSS.Hint.Render.Preset.UltraPerformance", "DLSS.Hint.Render.Preset.UltraQuality"}) {
        NVSDK_NGX_Parameter_SetUI(parameters, name, preset);
      }
      reshade::log::message(reshade::log::level::info,
                            std::format("Detroit DLSS: render preset {} requested.", preset).c_str());
    }
  }
  return NGX_VULKAN_CREATE_DLSS_EXT1(
      device,
      command_buffer,
      1u,
      1u,
      feature,
      parameters,
      &create_parameters);
}

NVSDK_NGX_Result CoreEvaluateFeature(
    void*,
    VkCommandBuffer command_buffer,
    NVSDK_NGX_Handle* feature,
    NVSDK_NGX_Parameter* parameters,
    const renodx::utils::dlss::vulkan::EvaluateInfo* info) {
  auto* color = const_cast<NVSDK_NGX_Resource_VK*>(&info->color->ngx);
  auto* depth = const_cast<NVSDK_NGX_Resource_VK*>(&info->depth->ngx);
  auto* motion_vectors =
      const_cast<NVSDK_NGX_Resource_VK*>(&info->motion_vectors->ngx);
  auto* output = const_cast<NVSDK_NGX_Resource_VK*>(&info->output->ngx);
  auto* exposure = info->exposure == nullptr
                       ? nullptr
                       : const_cast<NVSDK_NGX_Resource_VK*>(&info->exposure->ngx);
  NVSDK_NGX_VK_DLSS_Eval_Params evaluation = {};
  evaluation.Feature.pInColor = color;
  evaluation.Feature.pInOutput = output;
  evaluation.pInDepth = depth;
  evaluation.pInMotionVectors = motion_vectors;
  evaluation.pInExposureTexture = exposure;
  const int jitter_choice = renodx::games::detroitbecomehuman::dlss::g_dlss_jitter_mode.load(std::memory_order_relaxed);
  evaluation.InJitterOffsetX = (jitter_choice == 1 || jitter_choice == 3) ? -info->jitter_x : info->jitter_x;
  evaluation.InJitterOffsetY = (jitter_choice == 2 || jitter_choice == 3) ? -info->jitter_y : info->jitter_y;
  evaluation.InRenderSubrectDimensions = {
      info->render_width, info->render_height};
  evaluation.InReset = info->reset;
  evaluation.InMVScaleX = info->motion_vector_scale_x;
  evaluation.InMVScaleY = info->motion_vector_scale_y;
  evaluation.InPreExposure = info->pre_exposure;
  evaluation.InExposureScale = info->exposure_scale;
  // Wet Surface Mask (Dec 2 2026 evening, item 5): this frame's mask from the GI composite (same thread, same command
  // buffer, written and made visible before this), as DLSS's bias-current-colour mask.
  NVSDK_NGX_Resource_VK wet_mask = {};
  const auto& wet = renodx::games::detroitbecomehuman::dlss::ssgi::t_wet_mask;
  if (wet.view != 0u && wet.image != 0u && wet.width == info->render_width && wet.height == info->render_height) {
    wet_mask = NVSDK_NGX_Create_ImageView_Resource_VK(
        FromOpaque<VkImageView>(wet.view), FromOpaque<VkImage>(wet.image), {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u},
        VK_FORMAT_R32_SFLOAT, wet.width, wet.height, false);
    evaluation.pInBiasCurrentColorMask = &wet_mask;
  }
  return NGX_VULKAN_EVALUATE_DLSS_EXT(
      command_buffer, feature, parameters, &evaluation);
}

NVSDK_NGX_Result CoreReleaseFeature(void*, NVSDK_NGX_Handle* feature) {
  return NVSDK_NGX_VULKAN_ReleaseFeature(feature);
}

NVSDK_NGX_Result CoreShutdown(void*, VkDevice device) {
  return NVSDK_NGX_VULKAN_Shutdown1(device);
}

VkResult CoreCreateCommandPool(
    void* context,
    VkDevice device,
    const VkCommandPoolCreateInfo* create_info,
    const VkAllocationCallbacks* allocator,
    VkCommandPool* command_pool) {
  auto* state = static_cast<DeviceState*>(context);
  return state->next_create_command_pool(
      device, create_info, allocator, command_pool);
}

void CoreDestroyCommandPool(
    void* context,
    VkDevice device,
    VkCommandPool command_pool,
    const VkAllocationCallbacks* allocator) {
  static_cast<DeviceState*>(context)->next_destroy_command_pool(
      device, command_pool, allocator);
}

VkResult CoreAllocateCommandBuffers(
    void* context,
    VkDevice device,
    const VkCommandBufferAllocateInfo* allocate_info,
    VkCommandBuffer* command_buffers) {
  auto* const state = static_cast<DeviceState*>(context);
  const VkResult result = state->next_allocate_command_buffers(
      device, allocate_info, command_buffers);
  if (result != VK_SUCCESS || allocate_info == nullptr
      || command_buffers == nullptr) {
    return result;
  }

  // This callback invokes ReShade's layer trampoline internally rather than
  // returning through the Vulkan loader. ReShade registers each command buffer
  // during allocation, but the loader therefore never replaces the downstream
  // dispatch pointer with ReShade's device dispatch pointer. Without this fix,
  // ReShade's vkBeginCommandBuffer cannot resolve its device and dereferences a
  // null device_impl before NGX feature creation reaches Evaluate.
  for (std::uint32_t index = 0u; index < allocate_info->commandBufferCount;
       ++index) {
    if (!RestoreVulkanLayerDispatchPointer(device, command_buffers[index])) {
      return VK_ERROR_INITIALIZATION_FAILED;
    }
  }
  return result;
}

void CoreFreeCommandBuffers(
    void* context,
    VkDevice device,
    VkCommandPool command_pool,
    std::uint32_t command_buffer_count,
    const VkCommandBuffer* command_buffers) {
  static_cast<DeviceState*>(context)->next_free_command_buffers(
      device, command_pool, command_buffer_count, command_buffers);
}

VkResult CoreBeginCommandBuffer(
    void* context,
    VkCommandBuffer command_buffer,
    const VkCommandBufferBeginInfo* begin_info) {
  return static_cast<DeviceState*>(context)->next_begin_command_buffer(
      command_buffer, begin_info);
}

VkResult CoreEndCommandBuffer(void* context, VkCommandBuffer command_buffer) {
  return static_cast<DeviceState*>(context)->next_end_command_buffer(
      command_buffer);
}

VkResult CoreCreateFence(
    void* context,
    VkDevice device,
    const VkFenceCreateInfo* create_info,
    const VkAllocationCallbacks* allocator,
    VkFence* fence) {
  return static_cast<DeviceState*>(context)->next_create_fence(
      device, create_info, allocator, fence);
}

void CoreDestroyFence(
    void* context,
    VkDevice device,
    VkFence fence,
    const VkAllocationCallbacks* allocator) {
  static_cast<DeviceState*>(context)->next_destroy_fence(
      device, fence, allocator);
}

VkResult CoreWaitForFences(
    void* context,
    VkDevice device,
    std::uint32_t fence_count,
    const VkFence* fences,
    VkBool32 wait_all,
    std::uint64_t timeout) {
  return static_cast<DeviceState*>(context)->next_wait_for_fences(
      device, fence_count, fences, wait_all, timeout);
}

VkResult CoreSubmit(
    void* context,
    VkQueue queue,
    std::uint32_t submit_count,
    const VkSubmitInfo* submits,
    VkFence fence) {
  auto* state = static_cast<DeviceState*>(context);
  return state->next_queue_submit(queue, submit_count, submits, fence);
}

void UpdateFeatureTrackingStateLocked(DeviceState* state) {
  const bool has_features =
      state->ngx_context != nullptr && state->ngx_context->HasFeatures();
  const bool has_lifecycle_candidates =
      has_features
      || state->feature_recording_candidates.HasLifecycleCandidates();
  state->feature_lifecycle_tracking_active.store(
      has_lifecycle_candidates, std::memory_order_release);
  if (state->ngx_shutdown_requested && !has_features
      && state->ngx_context != nullptr) {
    state->ngx_context->Shutdown();
    state->ngx_context.reset();
    state->ngx_discovery.reset();
    state->ngx_shutdown_requested = false;
  }
}

bool EnsureNgxInitialized(DeviceState* state) {
  if (state == nullptr || state->destroying.load(std::memory_order_acquire)) {
    return false;
  }
  if (state->ngx_context != nullptr) {
    state->last_ngx_initialization = {
        .stage = renodx::utils::dlss::vulkan::OperationStage::kInitialize,
        .ngx_result = state->ngx_context->IsAvailable()
                          ? NVSDK_NGX_Result_Success
                          : NVSDK_NGX_Result_FAIL_NotInitialized,
    };
    return state->ngx_context->IsAvailable();
  }
  if (!state->supported_executable || !state->ngx_extensions_enabled
      || state->graphics_queue == VK_NULL_HANDLE
      || state->graphics_queue_family == std::numeric_limits<std::uint32_t>::max()
      || state->next_queue_submit == nullptr
      || state->next_create_command_pool == nullptr
      || state->next_destroy_command_pool == nullptr
      || state->next_allocate_command_buffers == nullptr
      || state->next_free_command_buffers == nullptr
      || state->next_begin_command_buffer == nullptr
      || state->next_end_command_buffer == nullptr
      || state->next_create_fence == nullptr
      || state->next_destroy_fence == nullptr
      || state->next_wait_for_fences == nullptr) {
    state->last_ngx_initialization = {
        .stage = renodx::utils::dlss::vulkan::OperationStage::kInitialize,
        .ngx_result = NVSDK_NGX_Result_FAIL_InvalidParameter,
    };
    return false;
  }

  state->ngx_discovery = std::make_unique<NgxDiscovery>();
  state->ngx_shutdown_requested = false;
#ifdef DETROIT_UPSCALER_FSR
  const bool use_fsr_backend = fsr::IsActive();
#endif
  renodx::utils::dlss::vulkan::DeviceCreateInfo create_info = {
      .instance = state->instance,
      .physical_device = state->physical_device,
      .device = state->device,
      .graphics_queue = state->graphics_queue,
      .graphics_queue_family = state->graphics_queue_family,
      .get_instance_proc_addr = state->next_get_instance_proc_addr,
      .get_device_proc_addr = state->next_get_device_proc_addr,
      .project_id = kProjectId,
      .engine_version = kEngineVersion,
      .application_data_path = state->ngx_discovery->data_path,
      .feature_info = &state->ngx_discovery->feature_info,
      .sdk_version = NVSDK_NGX_Version_API,
      .ngx = {
          .context = state,
#ifdef DETROIT_UPSCALER_FSR
          .initialize_project = use_fsr_backend ? &fsr::InitializeProject : &CoreInitializeProject,
          .get_capability_parameters = use_fsr_backend ? &fsr::GetCapabilityParameters : &CoreGetCapabilityParameters,
          .get_parameter_i = use_fsr_backend ? &fsr::GetParameterI : &CoreGetParameterI,
          .query_mode = use_fsr_backend ? &fsr::QueryMode : &CoreQueryMode,
          .allocate_parameters = use_fsr_backend ? &fsr::AllocateParameters : &CoreAllocateParameters,
          .destroy_parameters = use_fsr_backend ? &fsr::DestroyParameters : &CoreDestroyParameters,
          .create_feature = use_fsr_backend ? &fsr::CreateFeature : &CoreCreateFeature,
          .evaluate_feature = use_fsr_backend ? &fsr::EvaluateFeature : &CoreEvaluateFeature,
          .release_feature = use_fsr_backend ? &fsr::ReleaseFeature : &CoreReleaseFeature,
          .shutdown = use_fsr_backend ? &fsr::Shutdown : &CoreShutdown,
#else
          .initialize_project = &CoreInitializeProject,
          .get_capability_parameters = &CoreGetCapabilityParameters,
          .get_parameter_i = &CoreGetParameterI,
          .query_mode = &CoreQueryMode,
          .allocate_parameters = &CoreAllocateParameters,
          .destroy_parameters = &CoreDestroyParameters,
          .create_feature = &CoreCreateFeature,
          .evaluate_feature = &CoreEvaluateFeature,
          .release_feature = &CoreReleaseFeature,
          .shutdown = &CoreShutdown,
#endif
      },
      .vulkan = {
          .context = state,
          .create_command_pool = &CoreCreateCommandPool,
          .destroy_command_pool = &CoreDestroyCommandPool,
          .allocate_command_buffers = &CoreAllocateCommandBuffers,
          .free_command_buffers = &CoreFreeCommandBuffers,
          .begin_command_buffer = &CoreBeginCommandBuffer,
          .end_command_buffer = &CoreEndCommandBuffer,
          .create_fence = &CoreCreateFence,
          .destroy_fence = &CoreDestroyFence,
          .wait_for_fences = &CoreWaitForFences,
      },
      .submit_context = state,
      .submit = &CoreSubmit,
  };
  state->ngx_context =
      std::make_unique<renodx::utils::dlss::vulkan::NgxContext>(
          std::move(create_info));
  const auto result = state->ngx_context->Initialize();
  state->last_ngx_initialization = result;
  if (!result.Succeeded()) {
    TraceNgxFailureOnce(state, 0u, "initialization", result.ngx_result);
    state->ngx_context.reset();
    state->ngx_discovery.reset();
    return false;
  }
  return true;
}

void RetireActiveFeatureLocked(DeviceState* state) {
  if (state->ngx_context != nullptr) {
    state->ngx_context->RetireActive();
  }
  UpdateFeatureTrackingStateLocked(state);
}

void RequestNgxShutdown(DeviceState* state) {
  const std::lock_guard lock(state->mutex);
  state->ngx_shutdown_requested = true;
  RetireActiveFeatureLocked(state);
  state->configured = false;
  state->context_identity = 0u;
  state->configured_identity = 0u;
}

void ForceShutdownNgxForDeviceDestroy(DeviceState* state) {
  const std::lock_guard lock(state->mutex);
  if (state->ngx_context != nullptr) {
    state->ngx_context->DiscardAllRecordings();
    state->ngx_context->Shutdown();
    state->ngx_context.reset();
  }
  state->ngx_discovery.reset();
  state->ngx_shutdown_requested = false;
  state->feature_lifecycle_tracking_active.store(false, std::memory_order_release);
  state->feature_recording_candidates.Clear();
  state->feature_command_buffer_bloom.store(0u, std::memory_order_release);
  state->configured = false;
  state->context_identity = 0u;
  state->configured_identity = 0u;
}


bool IsValidResource(const DetroitDlssResource& resource, std::uint32_t width, std::uint32_t height) {
  return resource.image != 0u && resource.image_view != 0u
         && resource.format != VK_FORMAT_UNDEFINED
         && resource.layout != VK_IMAGE_LAYOUT_UNDEFINED && resource.width >= width
         && resource.height >= height;
}

NVSDK_NGX_Resource_VK MakeNgxResource(
    const DetroitDlssResource& resource,
    VkImageAspectFlags aspect,
    bool read_write) {
  const VkImageSubresourceRange range = {
      aspect,
      resource.mip_level,
      1u,
      resource.array_layer,
      1u,
  };
  return NVSDK_NGX_Create_ImageView_Resource_VK(
      FromOpaque<VkImageView>(resource.image_view),
      FromOpaque<VkImage>(resource.image),
      range,
      static_cast<VkFormat>(resource.format),
      resource.width,
      resource.height,
      read_write);
}

renodx::utils::dlss::vulkan::ImageResource MakeCoreImageResource(
    const DetroitDlssResource& resource,
    VkImageAspectFlags aspect,
    bool read_write,
    VkImageUsageFlags usage,
    VkAccessFlags access) {
  return {
      .ngx = MakeNgxResource(resource, aspect, read_write),
      .state = {
          .image = FromOpaque<VkImage>(resource.image),
          .image_view = FromOpaque<VkImageView>(resource.image_view),
          .range = {
              .aspectMask = aspect,
              .baseMipLevel = resource.mip_level,
              .levelCount = 1u,
              .baseArrayLayer = resource.array_layer,
              .layerCount = 1u,
          },
          .format = static_cast<VkFormat>(resource.format),
          .usage = usage,
          .layout = static_cast<VkImageLayout>(resource.layout),
          .stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
          .access = access,
          .queue_family = VK_QUEUE_FAMILY_IGNORED,
          .contents_valid = true,
      },
      .width = resource.width,
      .height = resource.height,
  };
}

std::optional<renodx::utils::dlss::vulkan::TrackedImageState>
CaptureNativeOutputTrackedState(const DetroitDlssResource& resource) {
  if (resource.image == 0u || resource.image_view == 0u
      || resource.format != VK_FORMAT_R32_UINT
      || resource.layout != VK_IMAGE_LAYOUT_GENERAL
      || resource.width == 0u || resource.height == 0u) {
    return std::nullopt;
  }
  return renodx::utils::dlss::vulkan::TrackedImageState{
      .image = FromOpaque<VkImage>(resource.image),
      .image_view = FromOpaque<VkImageView>(resource.image_view),
      .range = {
          .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
          .baseMipLevel = resource.mip_level,
          .levelCount = 1u,
          .baseArrayLayer = resource.array_layer,
          .layerCount = 1u,
      },
      .format = static_cast<VkFormat>(resource.format),
      .usage = VK_IMAGE_USAGE_STORAGE_BIT,
      .layout = VK_IMAGE_LAYOUT_GENERAL,
      .stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
      .access = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
      .queue_family = VK_QUEUE_FAMILY_IGNORED,
      .contents_valid = true,
  };
}


void SetEvaluationResult(
    DetroitDlssEvaluateResult* result,
    DetroitDlssResultCode status,
    BridgeDetail detail,
    std::uint64_t frame_id,
    DetroitDlssEvaluateFlags flags = 0u) {
  if (result == nullptr || result->struct_size < sizeof(*result)
      || result->abi_version != DETROIT_DLSS_ABI_VERSION) {
    return;
  }
  const auto caller_struct_size = result->struct_size;
  *result = {};
  result->struct_size = caller_struct_size;
  result->abi_version = DETROIT_DLSS_ABI_VERSION;
  result->status = status;
  result->detail_code = static_cast<std::uint32_t>(detail);
  result->frame_id = frame_id;
  result->flags = flags;
}

bool AddWithoutOverflow(
    std::uint64_t left, std::uint64_t right, std::uint64_t* result) {
  if (result == nullptr || left > std::numeric_limits<std::uint64_t>::max() - right) {
    return false;
  }
  *result = left + right;
  return true;
}


DetroitDlssResultCode DETROIT_DLSS_CALL BridgeGetContext(DetroitDlssBootstrapContext* context) {
  if (context == nullptr || context->struct_size < sizeof(*context)
      || context->abi_version != DETROIT_DLSS_ABI_VERSION) {
    return DETROIT_DLSS_RESULT_ERROR;
  }

  const auto state = GetActiveDevice();
  if (state == nullptr || state->destroying.load(std::memory_order_acquire)) {
    return DETROIT_DLSS_RESULT_FALLBACK;
  }

  const std::lock_guard lock(state->mutex);
  if (state->destroying.load(std::memory_order_acquire)) {
    return DETROIT_DLSS_RESULT_FALLBACK;
  }
  const bool ngx_available = EnsureNgxInitialized(state.get());
#ifdef DETROIT_UPSCALER_FSR
  if (fsr::IsActive()) {
    const std::string fsr_status = fsr::GetStatusText();
    SetBootstrapStatus(
        ngx_available ? BootstrapStatus::kDlaaReady : BootstrapStatus::kNativeFallback,
        fsr_status.c_str());
  } else {
    SetBootstrapStatus(
        ngx_available ? BootstrapStatus::kDlaaReady : BootstrapStatus::kNativeFallback,
        ngx_available ? "DLSS active" : "DLSS initialization or capability check failed");
  }
#else
  SetBootstrapStatus(
      ngx_available ? BootstrapStatus::kDlaaReady : BootstrapStatus::kNativeFallback,
      ngx_available ? "DLAA ready" : "NGX initialization or capability check failed");
#endif

  const auto struct_size = context->struct_size;
  *context = {};
  context->struct_size = struct_size;
  context->abi_version = DETROIT_DLSS_ABI_VERSION;
  context->vk_instance = ToOpaque(state->instance);
  context->vk_physical_device = ToOpaque(state->physical_device);
  context->vk_device = ToOpaque(state->device);
  context->vk_graphics_queue = ToOpaque(state->graphics_queue);
  context->vk_get_instance_proc_addr = ToOpaque(state->next_get_instance_proc_addr);
  context->vk_get_device_proc_addr = ToOpaque(state->next_get_device_proc_addr);
  context->graphics_queue_family_index = state->graphics_queue_family;
  context->graphics_queue_index = state->graphics_queue_index;
  if (state->supported_executable) {
    context->capability_flags |= DETROIT_DLSS_CAPABILITY_SUPPORTED_EXECUTABLE;
  }
  if (ngx_available && state->adapter_available
      && renodx::games::detroitbecomehuman::supported_build::
          kTemporalInputsEmpiricallyVerified) {
    context->capability_flags |= DETROIT_DLSS_CAPABILITY_DLAA
                                 | DETROIT_DLSS_CAPABILITY_AUTO_EXPOSURE
                                 | DETROIT_DLSS_CAPABILITY_TEMPORAL_INPUTS_VERIFIED;
  }
  if (state->ngx_extensions_enabled) {
    context->enabled_extension_flags =
        kInstanceExtensionsEnabled | kDeviceExtensionsEnabled;
  }
  state->context_identity = state->identity;
  return ngx_available ? DETROIT_DLSS_RESULT_SUCCESS : DETROIT_DLSS_RESULT_FALLBACK;
}

DetroitDlssResultCode FillTemporalConstantsForBindingLocked(
    const DeviceState& state,
    std::uint64_t command_buffer,
    std::uint32_t descriptor_set_index,
    std::uint32_t binding,
    std::uint64_t descriptor_set_handle,
    std::uint64_t pipeline_layout_handle,
    VkDeviceSize dynamic_offset,
    bool dynamic_offset_valid,
    DetroitDlssTemporalConstantsSnapshot* snapshot,
    DetroitDlssTemporalConstantsDiagnostics* diagnostics) {
  const auto set_detail = [&](DetroitDlssTemporalConstantsDetail detail) {
    if (diagnostics != nullptr && diagnostics->detail_code == DETROIT_DLSS_CONSTANTS_DETAIL_NONE) {
      diagnostics->detail_code = detail;
    }
  };

  snapshot->descriptor_set = descriptor_set_handle;
  snapshot->pipeline_layout = pipeline_layout_handle;
  snapshot->dynamic_offset = dynamic_offset;
  if (!dynamic_offset_valid) {
    set_detail(DETROIT_DLSS_CONSTANTS_DETAIL_DYNAMIC_OFFSET_INVALID);
    return DETROIT_DLSS_RESULT_FALLBACK;
  }

  const auto descriptor_set = state.descriptor_sets.find(snapshot->descriptor_set);
  if (descriptor_set == state.descriptor_sets.end()) {
    set_detail(DETROIT_DLSS_CONSTANTS_DETAIL_DESCRIPTOR_SET_UNTRACKED);
    return DETROIT_DLSS_RESULT_FALLBACK;
  }
  const auto descriptor =
      descriptor_set->second.buffer_descriptors.find(DescriptorSlotKey(binding, 0u));
  if (descriptor == descriptor_set->second.buffer_descriptors.end()
      || !IsBufferDescriptorType(descriptor->second.descriptor_type)
      || descriptor->second.buffer == VK_NULL_HANDLE) {
    set_detail(DETROIT_DLSS_CONSTANTS_DETAIL_DESCRIPTOR_MISSING);
    return DETROIT_DLSS_RESULT_FALLBACK;
  }

  snapshot->buffer = ToOpaque(descriptor->second.buffer);
  snapshot->descriptor_offset = descriptor->second.offset;
  snapshot->descriptor_type = static_cast<std::uint32_t>(descriptor->second.descriptor_type);
  snapshot->valid_flags = DETROIT_DLSS_CONSTANTS_DESCRIPTOR_VALID
                          | DETROIT_DLSS_CONSTANTS_DYNAMIC_OFFSET_VALID;
  if (diagnostics != nullptr) {
    diagnostics->descriptor_source_flags = descriptor->second.source_flags;
    diagnostics->descriptor_update_serial = descriptor->second.update_serial;
  }

  std::uint64_t effective_offset = 0u;
  if (!AddWithoutOverflow(
          snapshot->descriptor_offset, snapshot->dynamic_offset, &effective_offset)) {
    set_detail(DETROIT_DLSS_CONSTANTS_DETAIL_OFFSET_OVERFLOW);
    return DETROIT_DLSS_RESULT_FALLBACK;
  }
  snapshot->effective_offset = effective_offset;
  snapshot->valid_flags |= DETROIT_DLSS_CONSTANTS_EFFECTIVE_OFFSET_VALID;

  const auto buffer = state.buffers.find(snapshot->buffer);
  if (buffer == state.buffers.end() || effective_offset > buffer->second.size
      || buffer->second.memory == VK_NULL_HANDLE) {
    set_detail(DETROIT_DLSS_CONSTANTS_DETAIL_BUFFER_UNTRACKED);
    return DETROIT_DLSS_RESULT_FALLBACK;
  }
  if (diagnostics != nullptr) {
    diagnostics->buffer_size = buffer->second.size;
    diagnostics->buffer_usage = buffer->second.usage;
    diagnostics->buffer_memory_offset = buffer->second.memory_offset;
  }

  const std::uint64_t available_buffer_bytes = buffer->second.size - effective_offset;
  const std::uint64_t resolved_range = descriptor->second.range == VK_WHOLE_SIZE
                                           ? available_buffer_bytes
                                           : descriptor->second.range;
  if (resolved_range == 0u || resolved_range > available_buffer_bytes) {
    set_detail(DETROIT_DLSS_CONSTANTS_DETAIL_RANGE_INVALID);
    return DETROIT_DLSS_RESULT_FALLBACK;
  }
  snapshot->descriptor_range = resolved_range;
  snapshot->valid_flags |= DETROIT_DLSS_CONSTANTS_RANGE_VALID;

  const bool supported_temporal_binding =
      descriptor_set_index == DETROIT_DLSS_TAA_DESCRIPTOR_SET
      && binding == DETROIT_DLSS_TAA_CONSTANT_BINDING_52;
  if (supported_temporal_binding && resolved_range < kReflectedTemporalConstantsSize) {
    set_detail(DETROIT_DLSS_CONSTANTS_DETAIL_RANGE_TOO_SMALL);
    return DETROIT_DLSS_RESULT_FALLBACK;
  }
  const std::uint64_t bytes_to_copy = supported_temporal_binding
                                          ? kReflectedTemporalConstantsSize
                                          : std::min<std::uint64_t>(
                                                resolved_range,
                                                DETROIT_DLSS_TEMPORAL_CONSTANTS_CAPACITY);
  if (diagnostics != nullptr) diagnostics->required_payload_size = bytes_to_copy;

  const auto memory = state.memories.find(ToOpaque(buffer->second.memory));
  if (memory == state.memories.end()) {
    set_detail(DETROIT_DLSS_CONSTANTS_DETAIL_MEMORY_UNTRACKED);
    return DETROIT_DLSS_RESULT_FALLBACK;
  }
  if (diagnostics != nullptr) {
    diagnostics->allocation_size = memory->second.allocation_size;
    diagnostics->memory_property_flags = memory->second.property_flags;
    diagnostics->mapped_offset = memory->second.mapped_offset;
    diagnostics->mapped_size = memory->second.mapped_size;
  }
  if ((memory->second.property_flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) == 0u) {
    set_detail(DETROIT_DLSS_CONSTANTS_DETAIL_MEMORY_NOT_HOST_VISIBLE);
    return DETROIT_DLSS_RESULT_FALLBACK;
  }

  std::uint64_t memory_absolute_offset = 0u;
  if (!AddWithoutOverflow(
          buffer->second.memory_offset, effective_offset, &memory_absolute_offset)) {
    set_detail(DETROIT_DLSS_CONSTANTS_DETAIL_OFFSET_OVERFLOW);
    return DETROIT_DLSS_RESULT_FALLBACK;
  }
  if (memory_absolute_offset > memory->second.allocation_size
      || bytes_to_copy > memory->second.allocation_size - memory_absolute_offset) {
    set_detail(DETROIT_DLSS_CONSTANTS_DETAIL_MAPPED_RANGE_MISS);
    return DETROIT_DLSS_RESULT_FALLBACK;
  }

  if (memory->second.mapped_pointer != nullptr) {
    if (memory_absolute_offset < memory->second.mapped_offset) {
      set_detail(DETROIT_DLSS_CONSTANTS_DETAIL_MAPPED_RANGE_MISS);
      return DETROIT_DLSS_RESULT_FALLBACK;
    }
    const std::uint64_t mapped_relative_offset =
        memory_absolute_offset - memory->second.mapped_offset;
    if (mapped_relative_offset > memory->second.mapped_size
        || bytes_to_copy > memory->second.mapped_size - mapped_relative_offset) {
      set_detail(DETROIT_DLSS_CONSTANTS_DETAIL_MAPPED_RANGE_MISS);
      return DETROIT_DLSS_RESULT_FALLBACK;
    }
    std::memcpy(
        snapshot->constants,
        static_cast<const std::uint8_t*>(memory->second.mapped_pointer)
            + mapped_relative_offset,
        static_cast<std::size_t>(bytes_to_copy));
    snapshot->source_flags = DETROIT_DLSS_CONSTANTS_SOURCE_MAPPED_MEMORY;
  } else {
    const auto shadow_offset = static_cast<std::size_t>(effective_offset);
    const auto shadow_size = static_cast<std::size_t>(bytes_to_copy);
    if (shadow_offset > buffer->second.shadow_bytes.size()
        || shadow_size > buffer->second.shadow_bytes.size() - shadow_offset
        || buffer->second.shadow_valid_bytes.size()
               != buffer->second.shadow_bytes.size()
        || !std::all_of(
            buffer->second.shadow_valid_bytes.begin() + shadow_offset,
            buffer->second.shadow_valid_bytes.begin() + shadow_offset + shadow_size,
            [](std::uint8_t value) { return value != 0u; })) {
      set_detail(DETROIT_DLSS_CONSTANTS_DETAIL_MEMORY_NOT_MAPPED);
      return DETROIT_DLSS_RESULT_FALLBACK;
    }
    std::memcpy(
        snapshot->constants,
        buffer->second.shadow_bytes.data() + shadow_offset,
        shadow_size);
    snapshot->source_flags = DETROIT_DLSS_CONSTANTS_SOURCE_SHADOW_COPY;
  }
  snapshot->bytes_written = static_cast<std::uint32_t>(bytes_to_copy);
  snapshot->valid_flags |= DETROIT_DLSS_CONSTANTS_PAYLOAD_VALID;
  return DETROIT_DLSS_RESULT_SUCCESS;
}

DetroitDlssResultCode FillTemporalConstantsLocked(
    const DeviceState& state,
    std::uint64_t command_buffer,
    std::uint32_t descriptor_set_index,
    std::uint32_t binding,
    DetroitDlssTemporalConstantsSnapshot* snapshot,
    DetroitDlssTemporalConstantsDiagnostics* diagnostics) {
  const auto command = state.command_buffer_descriptors.find(command_buffer);
  if (command == state.command_buffer_descriptors.end()) {
    if (diagnostics != nullptr) {
      diagnostics->detail_code = DETROIT_DLSS_CONSTANTS_DETAIL_BINDING_UNTRACKED;
    }
    return DETROIT_DLSS_RESULT_FALLBACK;
  }
  const auto bound = command->second.find(CommandDescriptorKey(descriptor_set_index, binding));
  if (bound == command->second.end()) {
    if (diagnostics != nullptr) {
      diagnostics->detail_code = DETROIT_DLSS_CONSTANTS_DETAIL_BINDING_UNTRACKED;
    }
    return DETROIT_DLSS_RESULT_FALLBACK;
  }
  return FillTemporalConstantsForBindingLocked(
      state,
      command_buffer,
      descriptor_set_index,
      binding,
      ToOpaque(bound->second.descriptor_set),
      ToOpaque(bound->second.pipeline_layout),
      bound->second.dynamic_offset,
      bound->second.dynamic_offset_valid,
      snapshot,
      diagnostics);
}

DetroitDlssResultCode DETROIT_DLSS_CALL BridgeGetTemporalConstants(
    std::uint64_t command_buffer,
    std::uint32_t descriptor_set_index,
    std::uint32_t binding,
    DetroitDlssTemporalConstantsSnapshot* snapshot) {
  if (snapshot == nullptr || snapshot->struct_size < sizeof(*snapshot)
      || snapshot->abi_version != DETROIT_DLSS_ABI_VERSION || command_buffer == 0u) {
    return DETROIT_DLSS_RESULT_ERROR;
  }

  const auto struct_size = snapshot->struct_size;
  *snapshot = {};
  snapshot->struct_size = struct_size;
  snapshot->abi_version = DETROIT_DLSS_ABI_VERSION;
  snapshot->descriptor_set_index = descriptor_set_index;
  snapshot->binding = binding;
  snapshot->command_buffer = command_buffer;

  const auto state =
      FindDeviceSharedFast(FromOpaque<VkCommandBuffer>(command_buffer));
  if (state == nullptr || !state->supported_executable
      || state->destroying.load(std::memory_order_acquire)) {
    return DETROIT_DLSS_RESULT_FALLBACK;
  }
  const std::lock_guard lock(state->tracking_mutex);
  return FillTemporalConstantsLocked(
      *state, command_buffer, descriptor_set_index, binding, snapshot, nullptr);
}

bool FillImageBindingLocked(
    const DeviceState& state,
    const DescriptorSetState& descriptor_set,
    VkDescriptorSet descriptor_set_handle,
    std::uint32_t binding,
    DetroitDlssImageBindingSnapshot* snapshot) {
  snapshot->struct_size = sizeof(*snapshot);
  snapshot->binding = binding;
  snapshot->descriptor_set = ToOpaque(descriptor_set_handle);

  const auto descriptor =
      descriptor_set.image_descriptors.find(DescriptorSlotKey(binding, 0u));
  if (descriptor == descriptor_set.image_descriptors.end()
      || !IsImageDescriptorType(descriptor->second.descriptor_type)) {
    return false;
  }

  snapshot->descriptor_type = static_cast<std::uint32_t>(descriptor->second.descriptor_type);
  snapshot->sampler = ToOpaque(descriptor->second.sampler);
  snapshot->resource.image_view = ToOpaque(descriptor->second.image_view);
  snapshot->resource.layout = static_cast<std::uint32_t>(descriptor->second.image_layout);
  snapshot->source_flags = descriptor->second.source_flags;
  snapshot->update_serial = descriptor->second.update_serial;
  snapshot->valid_flags |= DETROIT_DLSS_IMAGE_DESCRIPTOR_VALID;
  if (descriptor->second.image_layout != VK_IMAGE_LAYOUT_UNDEFINED) {
    snapshot->valid_flags |= DETROIT_DLSS_IMAGE_DESCRIPTOR_LAYOUT_VALID;
  }

  const auto image_view = state.image_views.find(snapshot->resource.image_view);
  if (image_view == state.image_views.end()
      || image_view->second.image == VK_NULL_HANDLE) {
    return false;
  }
  snapshot->resource.image = ToOpaque(image_view->second.image);
  snapshot->resource.format = static_cast<std::uint32_t>(image_view->second.format);
  snapshot->resource.mip_level = image_view->second.subresource_range.baseMipLevel;
  snapshot->resource.array_layer = image_view->second.subresource_range.baseArrayLayer;
  snapshot->view_type = static_cast<std::uint32_t>(image_view->second.type);
  snapshot->aspect_mask = image_view->second.subresource_range.aspectMask;
  snapshot->valid_flags |= DETROIT_DLSS_IMAGE_VIEW_VALID;
  if (image_view->second.format != VK_FORMAT_UNDEFINED) {
    snapshot->valid_flags |= DETROIT_DLSS_IMAGE_FORMAT_VALID;
  }

  const auto image = state.images.find(snapshot->resource.image);
  if (image == state.images.end()) return false;
  snapshot->image_format = static_cast<std::uint32_t>(image->second.format);
  snapshot->image_type = static_cast<std::uint32_t>(image->second.type);
  snapshot->image_mip_levels = image->second.mip_levels;
  snapshot->image_array_layers = image->second.array_layers;
  snapshot->image_width = image->second.extent.width;
  snapshot->image_height = image->second.extent.height;
  snapshot->image_depth = image->second.extent.depth;
  snapshot->sample_count = static_cast<std::uint32_t>(image->second.samples);
  snapshot->image_usage = image->second.usage;
  snapshot->image_create_flags = image->second.flags;
  snapshot->valid_flags |= DETROIT_DLSS_IMAGE_VALID;

  const auto& range = image_view->second.subresource_range;
  if (range.baseMipLevel < image->second.mip_levels
      && range.baseArrayLayer < image->second.array_layers) {
    const std::uint32_t available_levels =
        image->second.mip_levels - range.baseMipLevel;
    const std::uint32_t available_layers =
        image->second.array_layers - range.baseArrayLayer;
    snapshot->level_count = range.levelCount == VK_REMAINING_MIP_LEVELS
                                ? available_levels
                                : range.levelCount;
    snapshot->layer_count = range.layerCount == VK_REMAINING_ARRAY_LAYERS
                                ? available_layers
                                : range.layerCount;
    if (snapshot->level_count != 0u && snapshot->level_count <= available_levels
        && snapshot->layer_count != 0u && snapshot->layer_count <= available_layers) {
      snapshot->valid_flags |= DETROIT_DLSS_IMAGE_SUBRESOURCE_VALID;
    }
  }

  snapshot->resource.width = MipExtent(image->second.extent.width, range.baseMipLevel);
  snapshot->resource.height = MipExtent(image->second.extent.height, range.baseMipLevel);
  if (snapshot->resource.width != 0u && snapshot->resource.height != 0u
      && image->second.extent.depth != 0u) {
    snapshot->valid_flags |= DETROIT_DLSS_IMAGE_EXTENT_VALID;
  }
  return (snapshot->valid_flags & DETROIT_DLSS_IMAGE_MANDATORY_MASK)
         == DETROIT_DLSS_IMAGE_MANDATORY_MASK;
}

bool HasRequiredTemporalDescriptors(const DescriptorSetState& descriptor_set) {
  for (const std::uint32_t binding : kTemporalImageBindings) {
    if ((BindingMask(binding) & DETROIT_DLSS_TAA_REQUIRED_IMAGE_MASK) == 0u) {
      continue;
    }
    const auto image = descriptor_set.image_descriptors.find(
        DescriptorSlotKey(binding, 0u));
    if (image == descriptor_set.image_descriptors.end()
        || !IsImageDescriptorType(image->second.descriptor_type)
        || image->second.image_view == VK_NULL_HANDLE) {
      return false;
    }
  }
  const auto constants = descriptor_set.buffer_descriptors.find(
      DescriptorSlotKey(DETROIT_DLSS_TAA_CONSTANT_BINDING_52, 0u));
  return constants != descriptor_set.buffer_descriptors.end()
         && IsDynamicBufferDescriptorType(constants->second.descriptor_type)
         && constants->second.buffer != VK_NULL_HANDLE;
}

std::optional<std::pair<VkDescriptorSet, DescriptorSetState*>>
ResolveExpectedTemporalDescriptorSetLocked(
    DeviceState* state,
    std::uint32_t descriptor_set_index,
    VkDescriptorSet expected_descriptor_set,
    VkPipelineLayout expected_pipeline_layout) {
  if (expected_descriptor_set == VK_NULL_HANDLE) return std::nullopt;
  const auto pipeline_layout =
      state->pipeline_layouts.find(ToOpaque(expected_pipeline_layout));
  if (pipeline_layout == state->pipeline_layouts.end()
      || descriptor_set_index >= pipeline_layout->second.set_layouts.size()) {
    return std::nullopt;
  }
  const auto descriptor_set =
      state->descriptor_sets.find(ToOpaque(expected_descriptor_set));
  if (descriptor_set == state->descriptor_sets.end()
      || descriptor_set->second.layout
             != pipeline_layout->second.set_layouts[descriptor_set_index]
      || !HasRequiredTemporalDescriptors(descriptor_set->second)) {
    return std::nullopt;
  }
  return std::pair{expected_descriptor_set, &descriptor_set->second};
}

std::uint64_t HashTemporalConstants(std::span<const std::uint8_t> bytes) {
  std::uint64_t hash = UINT64_C(14695981039346656037);
  for (const std::uint8_t byte : bytes) {
    hash ^= byte;
    hash *= UINT64_C(1099511628211);
  }
  return hash;
}

bool ReadTemporalConstantsBytesLocked(
    const DeviceState& state,
    const BufferState& buffer,
    VkDeviceSize effective_offset,
    std::array<std::uint8_t, kReflectedTemporalConstantsSize>* bytes) {
  if (bytes == nullptr || buffer.memory == VK_NULL_HANDLE
      || effective_offset > buffer.size
      || kReflectedTemporalConstantsSize > buffer.size - effective_offset) {
    return false;
  }
  const auto memory = state.memories.find(ToOpaque(buffer.memory));
  if (memory == state.memories.end()) return false;
  std::uint64_t absolute_offset = 0u;
  if (!AddWithoutOverflow(
          buffer.memory_offset, effective_offset, &absolute_offset)) {
    return false;
  }
  if (memory->second.mapped_pointer != nullptr) {
    if (absolute_offset < memory->second.mapped_offset) return false;
    const std::uint64_t relative =
        absolute_offset - memory->second.mapped_offset;
    if (relative > memory->second.mapped_size
        || kReflectedTemporalConstantsSize
               > memory->second.mapped_size - relative) {
      return false;
    }
    std::memcpy(
        bytes->data(),
        static_cast<const std::uint8_t*>(memory->second.mapped_pointer)
            + relative,
        bytes->size());
    return true;
  }
  const auto offset = static_cast<std::size_t>(effective_offset);
  if (offset > buffer.shadow_bytes.size()
      || bytes->size() > buffer.shadow_bytes.size() - offset
      || buffer.shadow_valid_bytes.size() != buffer.shadow_bytes.size()
      || !std::all_of(
          buffer.shadow_valid_bytes.begin() + offset,
          buffer.shadow_valid_bytes.begin() + offset + bytes->size(),
          [](std::uint8_t valid) { return valid != 0u; })) {
    return false;
  }
  std::memcpy(bytes->data(), buffer.shadow_bytes.data() + offset, bytes->size());
  return true;
}

std::optional<VkDeviceSize> ResolveChangedTemporalConstantsSlotLocked(
    DeviceState* state,
    DescriptorSetState* descriptor_set,
    const DetroitDlssTemporalDescriptorSnapshot& snapshot) {
  const auto descriptor = descriptor_set->buffer_descriptors.find(
      DescriptorSlotKey(DETROIT_DLSS_TAA_CONSTANT_BINDING_52, 0u));
  if (descriptor == descriptor_set->buffer_descriptors.end()
      || !IsDynamicBufferDescriptorType(descriptor->second.descriptor_type)) {
    return std::nullopt;
  }
  const auto tracked_buffer =
      state->buffers.find(ToOpaque(descriptor->second.buffer));
  if (tracked_buffer == state->buffers.end()) return std::nullopt;
  auto& buffer = tracked_buffer->second;
  const VkDeviceSize alignment =
      std::max<VkDeviceSize>(state->min_uniform_buffer_offset_alignment, 1u);
  if (alignment > std::numeric_limits<VkDeviceSize>::max()
                      - (kReflectedTemporalConstantsSize - 1u)) {
    return std::nullopt;
  }
  const VkDeviceSize stride =
      ((kReflectedTemporalConstantsSize + alignment - 1u) / alignment)
      * alignment;
  if (stride == 0u || descriptor->second.offset > buffer.size) {
    return std::nullopt;
  }

  auto& offsets = buffer.temporal_slot_scratch_offsets;
  auto& hashes = buffer.temporal_slot_scratch_hashes;
  offsets.clear();
  hashes.clear();
  offsets.reserve(buffer.temporal_slot_offsets.size());
  hashes.reserve(buffer.temporal_slot_hashes.size());
  bool topology_changed = !buffer.temporal_slot_hashes_primed;
  std::optional<VkDeviceSize> changed_slot;
  bool ambiguous = false;
  const std::uint32_t render_width = snapshot.images[1u].resource.width;
  const std::uint32_t render_height = snapshot.images[1u].resource.height;
  const std::uint32_t output_width = snapshot.images[9u].resource.width;
  const std::uint32_t output_height = snapshot.images[9u].resource.height;
  for (VkDeviceSize dynamic_offset = 0u;;) {
    std::uint64_t effective_offset = 0u;
    if (!AddWithoutOverflow(
            descriptor->second.offset, dynamic_offset, &effective_offset)
        || effective_offset > buffer.size
        || kReflectedTemporalConstantsSize > buffer.size - effective_offset) {
      break;
    }
    std::array<std::uint8_t, kReflectedTemporalConstantsSize> bytes = {};
    if (!ReadTemporalConstantsBytesLocked(
            *state, buffer, effective_offset, &bytes)) {
      return std::nullopt;
    }
    const std::size_t slot_index = offsets.size();
    const std::uint64_t hash = HashTemporalConstants(bytes);
    offsets.push_back(dynamic_offset);
    hashes.push_back(hash);
    if (!topology_changed) {
      if (slot_index >= buffer.temporal_slot_offsets.size()
          || slot_index >= buffer.temporal_slot_hashes.size()
          || buffer.temporal_slot_offsets[slot_index] != dynamic_offset) {
        topology_changed = true;
      } else if (hash != buffer.temporal_slot_hashes[slot_index]) {
        const auto decoded =
            renodx::games::detroitbecomehuman::taa_contract::DecodeConstants(
                std::as_bytes(std::span(bytes)));
        const bool frame_valid =
            decoded.has_value()
            && renodx::games::detroitbecomehuman::taa_contract::
                   BuildNgxFrameParameters(
                       decoded->raw,
                       render_width,
                       render_height,
                       output_width,
                       output_height)
                       .IsValid();
        if (!frame_valid || changed_slot.has_value()) {
          ambiguous = true;
        } else {
          changed_slot = dynamic_offset;
        }
      }
    }
    if (dynamic_offset > std::numeric_limits<VkDeviceSize>::max() - stride) {
      break;
    }
    dynamic_offset += stride;
  }
  if (offsets.empty()) return std::nullopt;

  topology_changed |= buffer.temporal_slot_offsets.size() != offsets.size()
                      || buffer.temporal_slot_hashes.size() != hashes.size();
  buffer.temporal_slot_offsets.swap(offsets);
  buffer.temporal_slot_hashes.swap(hashes);
  buffer.temporal_slot_hashes_primed = true;
  if (topology_changed) return std::nullopt;
  return !ambiguous ? changed_slot : std::nullopt;
}

DetroitDlssResultCode DETROIT_DLSS_CALL BridgeGetTemporalSnapshot(
    std::uint64_t command_buffer,
    std::uint32_t descriptor_set_index,
    std::uint64_t expected_descriptor_set,
    std::uint64_t expected_pipeline_layout,
    DetroitDlssTemporalDescriptorSnapshot* snapshot) {
  if (snapshot == nullptr || snapshot->struct_size < sizeof(*snapshot)
      || snapshot->abi_version != DETROIT_DLSS_ABI_VERSION || command_buffer == 0u) {
    return DETROIT_DLSS_RESULT_ERROR;
  }

  const auto struct_size = snapshot->struct_size;
  *snapshot = {};
  snapshot->struct_size = struct_size;
  snapshot->abi_version = DETROIT_DLSS_ABI_VERSION;
  snapshot->descriptor_set_index = descriptor_set_index;
  snapshot->image_binding_count = DETROIT_DLSS_TAA_IMAGE_BINDING_COUNT;
  snapshot->command_buffer = command_buffer;
  snapshot->required_image_mask = DETROIT_DLSS_TAA_REQUIRED_IMAGE_MASK;
  snapshot->constants = {
      .struct_size = sizeof(DetroitDlssTemporalConstantsSnapshot),
      .abi_version = DETROIT_DLSS_ABI_VERSION,
      .descriptor_set_index = descriptor_set_index,
      .binding = DETROIT_DLSS_TAA_CONSTANT_BINDING_52,
      .command_buffer = command_buffer,
  };
  snapshot->constants_diagnostics.struct_size =
      sizeof(DetroitDlssTemporalConstantsDiagnostics);

  const auto set_detail = [&](DetroitDlssTemporalSnapshotDetail detail) {
    if (snapshot->detail_code == DETROIT_DLSS_SNAPSHOT_DETAIL_NONE) {
      snapshot->detail_code = detail;
    }
  };
  const auto state =
      FindDeviceSharedFast(FromOpaque<VkCommandBuffer>(command_buffer));
  if (state == nullptr || !state->supported_executable
      || state->destroying.load(std::memory_order_acquire)) {
    set_detail(DETROIT_DLSS_SNAPSHOT_DETAIL_DEVICE_UNAVAILABLE);
    return DETROIT_DLSS_RESULT_FALLBACK;
  }

  auto* local_recording =
      GetThreadComputeCommandStates().Find(command_buffer);
  if (local_recording == nullptr || !local_recording->recording_active) {
    set_detail(DETROIT_DLSS_SNAPSHOT_DETAIL_COMMAND_UNTRACKED);
    return DETROIT_DLSS_RESULT_FALLBACK;
  }

  const std::lock_guard lock(state->tracking_mutex);
  VkDescriptorSet resolved_descriptor_set = VK_NULL_HANDLE;
  DescriptorSetState* resolved_descriptor_state = nullptr;
  bool targeted_update_resolved = false;
  std::optional<VkDeviceSize> targeted_constants_dynamic_offset;
  const auto command = state->command_buffer_descriptors.find(command_buffer);
  if (command != state->command_buffer_descriptors.end()) {
    snapshot->snapshot_flags |= DETROIT_DLSS_SNAPSHOT_COMMAND_TRACKED;
    const auto anchor_bound = command->second.find(CommandDescriptorKey(
        descriptor_set_index, DETROIT_DLSS_TAA_SAMPLED_BINDING_1));
    if (anchor_bound == command->second.end()) {
      set_detail(DETROIT_DLSS_SNAPSHOT_DETAIL_SET_UNBOUND);
      return DETROIT_DLSS_RESULT_FALLBACK;
    }
    snapshot->snapshot_flags |= DETROIT_DLSS_SNAPSHOT_SET_BOUND;
    resolved_descriptor_set = anchor_bound->second.descriptor_set;
    snapshot->pipeline_layout = ToOpaque(anchor_bound->second.pipeline_layout);
    const auto restore = state->command_buffer_restore_states.find(command_buffer);
    if (restore != state->command_buffer_restore_states.end()) {
      snapshot->compute_pipeline = ToOpaque(restore->second.pipeline);
    }
  } else {
    if (expected_descriptor_set == 0u || expected_pipeline_layout == 0u) {
      set_detail(DETROIT_DLSS_SNAPSHOT_DETAIL_COMMAND_UNTRACKED);
      return DETROIT_DLSS_RESULT_FALLBACK;
    }
    const auto targeted = ResolveExpectedTemporalDescriptorSetLocked(
        state.get(),
        descriptor_set_index,
        FromOpaque<VkDescriptorSet>(expected_descriptor_set),
        FromOpaque<VkPipelineLayout>(expected_pipeline_layout));
    if (!targeted.has_value()) {
      set_detail(DETROIT_DLSS_SNAPSHOT_DETAIL_TARGETED_SET_UNAVAILABLE);
      return DETROIT_DLSS_RESULT_FALLBACK;
    }
    resolved_descriptor_set = targeted->first;
    resolved_descriptor_state = targeted->second;
    snapshot->pipeline_layout = expected_pipeline_layout;
    snapshot->snapshot_flags |=
        DETROIT_DLSS_SNAPSHOT_TARGETED_UPDATE_RESOLVED;
    targeted_update_resolved = true;
  }
  snapshot->descriptor_set = ToOpaque(resolved_descriptor_set);

  if (expected_descriptor_set == 0u || snapshot->descriptor_set == expected_descriptor_set) {
    snapshot->snapshot_flags |= DETROIT_DLSS_SNAPSHOT_EXPECTED_SET_MATCH;
  } else {
    set_detail(DETROIT_DLSS_SNAPSHOT_DETAIL_DESCRIPTOR_SET_MISMATCH);
  }
  if (expected_pipeline_layout == 0u
      || snapshot->pipeline_layout == expected_pipeline_layout) {
    snapshot->snapshot_flags |=
        DETROIT_DLSS_SNAPSHOT_EXPECTED_PIPELINE_LAYOUT_MATCH;
  } else {
    set_detail(DETROIT_DLSS_SNAPSHOT_DETAIL_PIPELINE_LAYOUT_MISMATCH);
  }

  const auto descriptor_set = state->descriptor_sets.find(snapshot->descriptor_set);
  if (descriptor_set == state->descriptor_sets.end()) {
    set_detail(DETROIT_DLSS_SNAPSHOT_DETAIL_DESCRIPTOR_SET_UNTRACKED);
    return DETROIT_DLSS_RESULT_FALLBACK;
  }
  resolved_descriptor_state = &descriptor_set->second;
  snapshot->snapshot_flags |= DETROIT_DLSS_SNAPSHOT_DESCRIPTOR_SET_TRACKED;

  const auto pipeline_layout = state->pipeline_layouts.find(snapshot->pipeline_layout);
  if (pipeline_layout != state->pipeline_layouts.end()
      && descriptor_set_index < pipeline_layout->second.set_layouts.size()
      && pipeline_layout->second.set_layouts[descriptor_set_index]
             == descriptor_set->second.layout) {
    snapshot->snapshot_flags |= DETROIT_DLSS_SNAPSHOT_PIPELINE_LAYOUT_TRACKED;
  } else {
    set_detail(DETROIT_DLSS_SNAPSHOT_DETAIL_PIPELINE_LAYOUT_UNTRACKED);
  }

  for (std::size_t index = 0u; index < kTemporalImageBindings.size(); ++index) {
    const std::uint32_t binding = kTemporalImageBindings[index];
    const bool required =
        (BindingMask(binding) & DETROIT_DLSS_TAA_REQUIRED_IMAGE_MASK) != 0u;
    auto& image_snapshot = snapshot->images[index];
    const bool complete = FillImageBindingLocked(
        *state,
         *resolved_descriptor_state,
         resolved_descriptor_set,
        binding,
        &image_snapshot);
    if ((image_snapshot.valid_flags & DETROIT_DLSS_IMAGE_DESCRIPTOR_VALID) != 0u) {
      snapshot->present_image_mask |= BindingMask(binding);
    } else if (required) {
      set_detail(DETROIT_DLSS_SNAPSHOT_DETAIL_IMAGE_DESCRIPTOR_MISSING);
    }
    if (complete) {
      snapshot->complete_image_mask |= BindingMask(binding);
    } else if (required) {
      if ((image_snapshot.valid_flags & DETROIT_DLSS_IMAGE_VIEW_VALID) == 0u
          && (image_snapshot.valid_flags & DETROIT_DLSS_IMAGE_DESCRIPTOR_VALID) != 0u) {
        set_detail(DETROIT_DLSS_SNAPSHOT_DETAIL_IMAGE_VIEW_UNTRACKED);
      } else if ((image_snapshot.valid_flags & DETROIT_DLSS_IMAGE_VALID) == 0u
                 && (image_snapshot.valid_flags & DETROIT_DLSS_IMAGE_VIEW_VALID) != 0u) {
        set_detail(DETROIT_DLSS_SNAPSHOT_DETAIL_IMAGE_UNTRACKED);
      } else {
        set_detail(DETROIT_DLSS_SNAPSHOT_DETAIL_IMAGE_METADATA_INCOMPLETE);
      }
    }
  }
  if ((snapshot->complete_image_mask & snapshot->required_image_mask)
      == snapshot->required_image_mask) {
    snapshot->snapshot_flags |= DETROIT_DLSS_SNAPSHOT_REQUIRED_IMAGES_COMPLETE;
  } else {
    set_detail(DETROIT_DLSS_SNAPSHOT_DETAIL_REQUIRED_IMAGES_INCOMPLETE);
  }

  if (targeted_update_resolved) {
    targeted_constants_dynamic_offset = ResolveChangedTemporalConstantsSlotLocked(
        state.get(), resolved_descriptor_state, *snapshot);
    if (!targeted_constants_dynamic_offset.has_value()) {
      set_detail(DETROIT_DLSS_SNAPSHOT_DETAIL_CONSTANTS_SLOT_AMBIGUOUS);
      return DETROIT_DLSS_RESULT_FALLBACK;
    }
  }

  const auto constants_status = targeted_update_resolved
      ? FillTemporalConstantsForBindingLocked(
            *state,
            command_buffer,
            descriptor_set_index,
            DETROIT_DLSS_TAA_CONSTANT_BINDING_52,
            snapshot->descriptor_set,
            snapshot->pipeline_layout,
            *targeted_constants_dynamic_offset,
            true,
            &snapshot->constants,
            &snapshot->constants_diagnostics)
      : FillTemporalConstantsLocked(
            *state,
            command_buffer,
            descriptor_set_index,
            DETROIT_DLSS_TAA_CONSTANT_BINDING_52,
            &snapshot->constants,
            &snapshot->constants_diagnostics);
  if ((snapshot->constants.valid_flags & DETROIT_DLSS_CONSTANTS_DESCRIPTOR_VALID) != 0u) {
    snapshot->snapshot_flags |= DETROIT_DLSS_SNAPSHOT_CONSTANTS_DESCRIPTOR_VALID;
  }
  if (constants_status == DETROIT_DLSS_RESULT_SUCCESS
      && (snapshot->constants.valid_flags & DETROIT_DLSS_CONSTANTS_PAYLOAD_VALID) != 0u) {
    snapshot->snapshot_flags |= DETROIT_DLSS_SNAPSHOT_CONSTANTS_PAYLOAD_VALID;
  } else {
    set_detail(DETROIT_DLSS_SNAPSHOT_DETAIL_CONSTANTS_UNAVAILABLE);
  }

  const bool command_acquired =
      (snapshot->snapshot_flags
       & DETROIT_DLSS_SNAPSHOT_COMMAND_ACQUISITION_MASK)
          == DETROIT_DLSS_SNAPSHOT_COMMAND_ACQUISITION_MASK
      || (snapshot->snapshot_flags
          & DETROIT_DLSS_SNAPSHOT_TARGETED_UPDATE_RESOLVED)
             != 0u;
  const bool snapshot_complete =
      snapshot->detail_code == DETROIT_DLSS_SNAPSHOT_DETAIL_NONE
      && command_acquired
      && (snapshot->snapshot_flags
          & DETROIT_DLSS_SNAPSHOT_COMMON_MANDATORY_MASK)
             == DETROIT_DLSS_SNAPSHOT_COMMON_MANDATORY_MASK;
  if (!snapshot_complete) return DETROIT_DLSS_RESULT_FALLBACK;
  if (!PublishThreadCommandRecordingLocked(
          state.get(), command_buffer, local_recording)) {
    set_detail(DETROIT_DLSS_SNAPSHOT_DETAIL_COMMAND_UNTRACKED);
    return DETROIT_DLSS_RESULT_FALLBACK;
  }
  return DETROIT_DLSS_RESULT_SUCCESS;
}

DetroitDlssResultCode DETROIT_DLSS_CALL BridgeQueryMode(
    DetroitDlssMode mode,
    std::uint32_t output_width,
    std::uint32_t output_height,
    DetroitDlssModeSettings* settings) {
  if (settings == nullptr || settings->struct_size < sizeof(*settings)
      || settings->abi_version != DETROIT_DLSS_ABI_VERSION || output_width == 0u
      || output_height == 0u) {
    return DETROIT_DLSS_RESULT_ERROR;
  }
  TraceEvaluationMessage(std::format(
      "DLSS event=query_mode_begin mode={} output={}x{}",
      static_cast<std::uint32_t>(mode),
      output_width,
      output_height));

  const auto struct_size = settings->struct_size;
  *settings = {};
  settings->struct_size = struct_size;
  settings->abi_version = DETROIT_DLSS_ABI_VERSION;
  settings->mode = mode;
  settings->output_width = output_width;
  settings->output_height = output_height;
  if (mode != DETROIT_DLSS_MODE_NATIVE
      && mode != DETROIT_DLSS_MODE_DLAA) {
    return DETROIT_DLSS_RESULT_FALLBACK;
  }
  if (mode == DETROIT_DLSS_MODE_NATIVE) {
    settings->render_width = output_width;
    settings->render_height = output_height;
    settings->min_render_width = output_width;
    settings->min_render_height = output_height;
    settings->max_render_width = output_width;
    settings->max_render_height = output_height;
    return DETROIT_DLSS_RESULT_SUCCESS;
  }

  // The exact native TAA computes history UV as current_uv - MotionVectorTex
  // and never applies its b52 jitter coordinates to that lookup. Therefore b4
  // already includes the inter-frame jitter displacement; tell NGX explicitly
  // so it does not apply a second jitter correction to those motion vectors.
  settings->create_flags = DETROIT_DLSS_CREATE_HDR
                           | DETROIT_DLSS_CREATE_MOTION_VECTORS_LOW_RESOLUTION
                           | DETROIT_DLSS_CREATE_DEPTH_INVERTED
                           | DETROIT_DLSS_CREATE_MOTION_VECTORS_JITTERED
                           | DETROIT_DLSS_CREATE_AUTO_EXPOSURE;

  const auto state = GetActiveDevice();
  if (state == nullptr || state->destroying.load(std::memory_order_acquire)) {
    return DETROIT_DLSS_RESULT_FALLBACK;
  }
  const std::lock_guard lock(state->mutex);
  if (state->destroying.load(std::memory_order_acquire)) {
    return DETROIT_DLSS_RESULT_FALLBACK;
  }
  if (!EnsureNgxInitialized(state.get())) return DETROIT_DLSS_RESULT_FALLBACK;

  renodx::utils::dlss::vulkan::ModeSettings queried = {};
  const auto query_result = state->ngx_context->QueryMode(
      {
          .mode = ToNgxQuality(),
          .output_width = output_width,
          .output_height = output_height,
      },
      &queried);
  if (!query_result.Succeeded()
      || queried.optimal_width == 0u || queried.optimal_height == 0u
      || queried.optimal_width != output_width
      || queried.optimal_height != output_height) {
    return DETROIT_DLSS_RESULT_FALLBACK;
  }
  // This Detroit integration is DLAA-only. Query NGX to prove support, but
  // never publish a reduced internal render extent.
  settings->render_width = output_width;
  settings->render_height = output_height;
  settings->max_render_width = output_width;
  settings->max_render_height = output_height;
  settings->min_render_width = output_width;
  settings->min_render_height = output_height;
#ifdef DETROIT_UPSCALER_FSR
  // FSR upscales whatever extent the game's Resolution Scaling renders at.
  settings->min_render_width = std::max(1u, (output_width + 2u) / 3u);
  settings->min_render_height = std::max(1u, (output_height + 2u) / 3u);
#endif
  TraceEvaluationMessage(std::format(
      "DLSS event=query_mode_end status=success mode={} create_flags=0x{:X} render={}x{} output={}x{}",
      static_cast<std::uint32_t>(mode),
      settings->create_flags,
      settings->render_width,
      settings->render_height,
      settings->output_width,
      settings->output_height));
  return DETROIT_DLSS_RESULT_SUCCESS;
}

DetroitDlssResultCode DETROIT_DLSS_CALL BridgeConfigure(
    const DetroitDlssModeSettings* settings) {
  if (settings == nullptr || settings->struct_size < sizeof(*settings)
      || settings->abi_version != DETROIT_DLSS_ABI_VERSION
      || (settings->create_flags & ~DETROIT_DLSS_CREATE_KNOWN_MASK) != 0u
      || settings->output_width == 0u || settings->output_height == 0u
      || settings->render_width == 0u || settings->render_height == 0u) {
    return DETROIT_DLSS_RESULT_ERROR;
  }
  TraceEvaluationMessage(std::format(
      "DLSS event=configure_begin mode={} create_flags=0x{:X} render={}x{} output={}x{}",
      static_cast<std::uint32_t>(settings->mode),
      settings->create_flags,
      settings->render_width,
      settings->render_height,
      settings->output_width,
      settings->output_height));

  const auto state = GetActiveDevice();
  if (state == nullptr || state->destroying.load(std::memory_order_acquire)) {
    return DETROIT_DLSS_RESULT_FALLBACK;
  }
  const std::lock_guard lock(state->mutex);
  if (state->destroying.load(std::memory_order_acquire)
      || state->context_identity != state->identity) {
    return DETROIT_DLSS_RESULT_FALLBACK;
  }
  if (settings->mode != DETROIT_DLSS_MODE_NATIVE
      && settings->mode != DETROIT_DLSS_MODE_DLAA) {
    RetireActiveFeatureLocked(state.get());
    state->configured = false;
    return DETROIT_DLSS_RESULT_FALLBACK;
  }
  const bool fixed_native_extent =
      settings->render_width == settings->output_width
      && settings->render_height == settings->output_height
      && settings->min_render_width == settings->output_width
      && settings->min_render_height == settings->output_height
      && settings->max_render_width == settings->output_width
      && settings->max_render_height == settings->output_height;
#ifdef DETROIT_UPSCALER_FSR
  const bool usable_extent =
      fixed_native_extent
      || (settings->mode != DETROIT_DLSS_MODE_NATIVE
          && settings->min_render_width != 0u && settings->min_render_height != 0u
          && settings->max_render_width == settings->output_width
          && settings->max_render_height == settings->output_height
          && settings->min_render_width <= settings->render_width
          && settings->min_render_height <= settings->render_height
          && settings->render_width <= settings->output_width
          && settings->render_height <= settings->output_height);
#else
  const bool usable_extent = fixed_native_extent;
#endif
  if (!usable_extent) {
    RetireActiveFeatureLocked(state.get());
    state->configured = false;
    return DETROIT_DLSS_RESULT_FALLBACK;
  }
  if (settings->mode != DETROIT_DLSS_MODE_NATIVE
      && !EnsureNgxInitialized(state.get())) {
    return DETROIT_DLSS_RESULT_FALLBACK;
  }

  const bool settings_changed =
      !state->configured
      || std::memcmp(&state->settings, settings, sizeof(*settings)) != 0;
  if (state->configured && settings_changed) {
    RetireActiveFeatureLocked(state.get());
  }
  if (settings->mode == DETROIT_DLSS_MODE_NATIVE) {
    RetireActiveFeatureLocked(state.get());
  }
  if (settings_changed && GetEvaluationTraceConfiguration().first_three) {
    // A process-wide counter can be exhausted while the user is still in a
    // different AA mode. Start a fresh bounded window on the actual non-native
    // configuration transition.
    if (settings->mode != DETROIT_DLSS_MODE_NATIVE) {
      const auto trace_window = state->evaluation_trace_window.Arm();
      try {
        TraceEvaluationMessage(std::format(
            "DLSS trace_window={} event=armed mode={} render={}x{} output={}x{}",
            trace_window,
            static_cast<std::uint32_t>(settings->mode),
            settings->render_width,
            settings->render_height,
            settings->output_width,
            settings->output_height));
      } catch (...) {
        // Diagnostic formatting must not affect a mode transition.
      }
    }
  }
  state->settings = *settings;
  state->configured = true;
  state->configured_identity = state->context_identity;
  TraceEvaluationMessage(std::format(
      "DLSS event=configure_end status=success mode={} settings_changed={} identity={}",
      static_cast<std::uint32_t>(settings->mode),
      settings_changed,
      state->configured_identity));
  return DETROIT_DLSS_RESULT_SUCCESS;
}


bool CaptureComputeRestoreState(
    DeviceState* state,
    const DetroitDlssTemporalFrameInputs& inputs,
    ComputeCommandRestoreState* restore) {
  if (state == nullptr || restore == nullptr || inputs.compute_pipeline == 0u
      || inputs.pipeline_layout == 0u || inputs.descriptor_set == 0u
      || inputs.descriptor_set_index != DETROIT_DLSS_TAA_DESCRIPTOR_SET
      || inputs.constants_dynamic_offset
             > std::numeric_limits<std::uint32_t>::max()) {
    return false;
  }

  renodx::games::detroitbecomehuman::dlss::embedded::
      CommandRecordingMetadata metadata = {};
  if (!renodx::games::detroitbecomehuman::dlss::embedded::
          ClaimCommandRecordingEvaluation(
              inputs.command_buffer,
              inputs.pipeline_layout,
              inputs.descriptor_set,
              &metadata)
      || metadata.constants_dynamic_offset
             != inputs.constants_dynamic_offset) {
    return false;
  }

  restore->pipeline = FromOpaque<VkPipeline>(inputs.compute_pipeline);
  restore->descriptor_layout =
      FromOpaque<VkPipelineLayout>(inputs.pipeline_layout);
  restore->first_set = inputs.descriptor_set_index;
  restore->descriptor_sets.assign(
      1u, FromOpaque<VkDescriptorSet>(inputs.descriptor_set));
  restore->dynamic_offsets.assign(1u, metadata.constants_dynamic_offset);
  restore->recording_generation = metadata.recording_generation;
  restore->one_time_submit =
      (metadata.begin_flags & VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT)
      != 0u;
  return true;
}

bool RestoreComputeCommandState(
    DeviceState* state,
    VkCommandBuffer command_buffer,
    const ComputeCommandRestoreState& restore) {
  const auto bind_pipeline = state->next_cmd_bind_pipeline;
  const auto bind_descriptor_sets = state->next_cmd_bind_descriptor_sets;
  if (bind_pipeline == nullptr || bind_descriptor_sets == nullptr
      || restore.pipeline == VK_NULL_HANDLE || restore.descriptor_layout == VK_NULL_HANDLE
      || restore.descriptor_sets.empty()) {
    return false;
  }
  bind_pipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, restore.pipeline);
  bind_descriptor_sets(
      command_buffer,
      VK_PIPELINE_BIND_POINT_COMPUTE,
      restore.descriptor_layout,
      restore.first_set,
      static_cast<std::uint32_t>(restore.descriptor_sets.size()),
      restore.descriptor_sets.data(),
      static_cast<std::uint32_t>(restore.dynamic_offsets.size()),
      restore.dynamic_offsets.empty() ? nullptr : restore.dynamic_offsets.data());
  return true;
}

bool CanRestoreComputeCommandState(
    const DeviceState* state,
    const ComputeCommandRestoreState& restore) {
  return state != nullptr && state->next_cmd_bind_pipeline != nullptr
         && state->next_cmd_bind_descriptor_sets != nullptr
         && restore.pipeline != VK_NULL_HANDLE
         && restore.descriptor_layout != VK_NULL_HANDLE
         && !restore.descriptor_sets.empty();
}

#ifdef DETROIT_UPSCALER_FSR
// Frame generation's camera (step 4d; defined with the S_PASS capture, before
// ProbePassConstants): whether camera snapshots are kept (AMD FSR or NVIDIA DLSS chosen),
// and the game's camera matrices for the TAA frame being recorded, by its jitter (render
// pixels).
int FrameGenerationChoiceAtStartup();
bool CameraSnapshotsWanted();
// sun_out (optional): the matched snapshot's sun constants (active = false when it has none).
bool FindCameraSnapshot(
    float jitter_x, float jitter_y, std::uint32_t render_width, std::uint32_t render_height,
    fg_streamline::CameraMatrices* out, contact::Sun* sun_out = nullptr);
#endif

// Frame generation (FrameGeneration on): hands one upscaled frame to AMD's frame
// generation. Records AMD's prepare step on the game's command buffer, right after the
// upscaler, with depth and motion vectors in the layouts the upscaler read them in and
// the same jitter and motion-vector conventions as the FSR upscaler. Does nothing unless
// a frame generation swapchain is live.
void RecordFrameGenerationPrepare(
    VkCommandBuffer command_buffer,
    const DetroitDlssTemporalFrameInputs& inputs,
    const renodx::utils::dlss::vulkan::ImageResource& depth,
    const renodx::utils::dlss::vulkan::ImageResource& motion_vectors,
    bool reset,
    const fg_streamline::CameraMatrices* found_camera = nullptr) {
#ifdef DETROIT_UPSCALER_FSR
  if (!fg_swapchain::FrameGenerationReady()) return;
  const auto to_image = [](const renodx::utils::dlss::vulkan::ImageResource& resource) {
    return fg_swapchain::FrameImage{
        .image = resource.state.image,
        .view = resource.state.image_view,
        .format = resource.state.format,
        .layout = resource.state.layout,
        .range = resource.state.range,
        .width = resource.width,
        .height = resource.height,
    };
  };
  const auto convention = fsr::ToFfxConvention(
      inputs.jitter_x,
      inputs.jitter_y,
      inputs.motion_vector_scale_x,
      inputs.motion_vector_scale_y);
  // The game's own vertical field of view when the camera capture is fresh.
  float fov_vertical = convention.camera_fov_vertical;
  const float tan_half_fov = std::fabs(ssgi::g_tan_half_fov_y.load(std::memory_order_relaxed));
  const std::uint64_t camera_tick = ssgi::g_camera_tick_ms.load(std::memory_order_acquire);
  const bool camera_fresh = camera_tick != 0u && ssgi::NowMs() - camera_tick <= ssgi::kCameraMaxAgeMs
                            && std::isfinite(tan_half_fov) && tan_half_fov > 0.01f && tan_half_fov < 100.f;
  if (camera_fresh) fov_vertical = 2.f * std::atan(tan_half_fov);
  // The rest of the projection, for NVIDIA DLSS (0 when not fresh).
  const float tan_half_fov_x = std::fabs(ssgi::g_tan_half_fov_x.load(std::memory_order_relaxed));
  const float depth_c = ssgi::g_depth_c.load(std::memory_order_relaxed);
  const bool projection_fresh = camera_fresh && std::isfinite(tan_half_fov_x) && tan_half_fov_x > 0.01f
                                && tan_half_fov_x < 100.f && std::isfinite(depth_c) && depth_c > 0.f;
  // The game's camera matrices for this frame (step 4d; both frame generation methods).
  // Research builds look it up once per frame before the adapter's passes (BridgeEvaluate) and hand it in here, so the
  // frame chain counts each frame once.
  fg_streamline::CameraMatrices camera_matrices;
  if (found_camera != nullptr) {
    camera_matrices = *found_camera;
  } else if (CameraSnapshotsWanted()) {
    (void)FindCameraSnapshot(
        inputs.jitter_x, inputs.jitter_y, inputs.render_width, inputs.render_height, &camera_matrices);
  }
  fg_swapchain::RecordFrame({
      .command_buffer = command_buffer,
      .depth = to_image(depth),
      .motion_vectors = to_image(motion_vectors),
      .render_width = inputs.render_width,
      .render_height = inputs.render_height,
      .output_width = inputs.output_width,
      .output_height = inputs.output_height,
      .jitter_x = convention.jitter_x,
      .jitter_y = convention.jitter_y,
      .motion_vector_scale_x = convention.motion_vector_scale_x,
      .motion_vector_scale_y = convention.motion_vector_scale_y,
      .camera_near = convention.camera_near,
      .camera_far = convention.camera_far,
      .fov_vertical = fov_vertical,
      .reset = reset,  // the upscaler's reset this frame (BridgeEvaluate)
      .tan_half_fov_x = projection_fresh ? tan_half_fov_x : 0.f,
      .tan_half_fov_y = projection_fresh ? tan_half_fov : 0.f,
      .depth_c = projection_fresh ? depth_c : 0.f,
      .motion_vectors_jittered =
          renodx::games::detroitbecomehuman::dlss::g_dlss_mv_jittered.load(std::memory_order_relaxed),
      .camera = camera_matrices,
  });
#else
  (void)command_buffer;
  (void)inputs;
  (void)depth;
  (void)motion_vectors;
  (void)reset;
#endif
}

// "Reset History at Camera Cuts" (sssr_state.hpp g_upscaler_cut_reset): true when the game's SSR
// temporal filter dropped its history this frame (a camera cut). Taken once; a cut older than
// 100 ms (no evaluation reached this point since) is dropped rather than applied late.
[[nodiscard]] bool TakeGameCameraCut() {
  namespace sssr = renodx::games::detroitbecomehuman::dlss::sssr;
  constexpr std::uint64_t kMaxAgeMs = 100u;
  const std::uint64_t seen = sssr::g_game_cut_pending_ms.exchange(0u, std::memory_order_acq_rel);
  if (seen == 0u || !sssr::g_upscaler_cut_reset.load(std::memory_order_relaxed)) return false;
  return sssr::SteadyNowMs() <= seen + kMaxAgeMs;
}

// Camera-cut check (log only; nothing rendered changes). Cuts are noted by the SSSR pass's camera
// chain (sssr_state.hpp: more than 2 m or about 40 degrees in one frame, from the game's own
// view -> previous view transform) and by the game's SSR temporal filter dropping its history.
// Here, at every DLSS / FSR evaluation: once a cut is 0.3 s old, log whether the upscaler got a
// history reset within 0.3 s of it, from the game (game_reset) or from "Reset History at Camera
// Cuts" (cut_reset). A cut without one shows ghosts of the previous shot for a few frames. Needs
// the SSSR reflections, the reflection denoiser or "Reset History at Camera Cuts" on.
void CheckCameraCutReset(bool game_reset, bool cut_reset) {
  if constexpr (!renodx::games::detroitbecomehuman::kTestLogs) return;  // log only: test build only (Dec 3 2026)
  namespace sssr = renodx::games::detroitbecomehuman::dlss::sssr;
  constexpr std::uint64_t kWindowMs = 300u;
  constexpr std::uint32_t kMaxLogs = 60u;
  static std::uint64_t last_game_reset_ms = 0u;
  static std::uint64_t last_cut_reset_ms = 0u;
  static std::uint64_t checked_cut_ms = 0u;
  static std::uint32_t cuts = 0u;
  static std::uint32_t missed = 0u;
  static std::uint32_t logged = 0u;
  static std::mutex mutex;
  const std::lock_guard lock(mutex);
  const std::uint64_t now = sssr::SteadyNowMs();
  if (game_reset) last_game_reset_ms = now;
  if (cut_reset) last_cut_reset_ms = now;
  const std::uint64_t cut = sssr::g_cut_seen_ms.load(std::memory_order_acquire);
  if (cut == 0u || cut == checked_cut_ms || now < cut + kWindowMs) return;
  checked_cut_ms = cut;
  const auto near_cut = [cut](std::uint64_t reset_ms) {
    return reset_ms != 0u && reset_ms + kWindowMs >= cut && reset_ms <= cut + kWindowMs;
  };
  const bool by_game = near_cut(last_game_reset_ms);
  const bool by_setting = !by_game && near_cut(last_cut_reset_ms);
  ++cuts;
  if (!by_game) ++missed;
  if (logged >= kMaxLogs) return;
  ++logged;
  const double move_m = sssr::g_cut_move_cm.load(std::memory_order_relaxed) / 100.0;
  const double turn_deg = sssr::g_cut_turn_deg10.load(std::memory_order_relaxed) / 10.0;
  const std::string seen =
      sssr::g_cut_source.load(std::memory_order_relaxed) == 1u
          ? std::string("seen by the game (it dropped its reflection history)")
          : std::format("moved {:.2f} m, turned {:.1f} degrees", move_m, turn_deg);
  reshade::log::message(
      by_game || by_setting ? reshade::log::level::info : reshade::log::level::warning,
      std::format("Detroit cut check: camera cut ({}): {}; {} of {} cuts so far "
                  "had no reset from the game; GI history dropped at {} reset(s), reflection history at {}.{}",
                  seen,
                  by_game      ? "the game reset the upscaler's history with it"
                  : by_setting ? "the game kept the upscaler's history; reset here instead "
                                 "(Reset History at Camera Cuts)"
                               : "NO upscaler history reset within 0.3 s",
                  missed,
                  cuts,
                  renodx::games::detroitbecomehuman::dlss::ssgi::g_history_resets.load(std::memory_order_relaxed),
                  sssr::g_game_reflection_resets.load(std::memory_order_relaxed),
                  logged == kMaxLogs ? " (last cut check line this session)" : "")
          .c_str());
}

#if defined(DETROIT_UPSCALER_FSR) && defined(DETROIT_TEST_TOOLS)
// "stillkeep=1" (test builds, Dec 4 2026 night; sssr_state.hpp g_keep_still_reset; Off by default). the author: "false
// camera cuts while just walking", the angle unchanged. The cut pictures (cut_pictures.hpp) showed the game resetting
// the upscaler's history with the camera still (cut-20, aquarium hallway) and the frame after it smeared. Here, at a
// reset (reset is true), this frame's own camera (matched by its jitter) is compared with the last evaluated frame's:
// under the RT jump limits (0.5 m, 20 degrees) and with the same lens (projection within 5%), the reset is dropped, so
// the upscaler, GI and frame generation keep their history. Every evaluation stores its camera. Self-check: a kept
// reset that the RT camera check then confirms as a jump (within 150 ms) is counted and logged as a wrong keep.
[[nodiscard]] bool KeepHistoryAtStillReset(bool reset, const fg_streamline::CameraMatrices& camera) {
  namespace sssr = renodx::games::detroitbecomehuman::dlss::sssr;
  constexpr double kJumpMetres = 0.5;
  constexpr double kJumpDegrees = 20.0;
  constexpr std::uint64_t kSelfCheckMs = 150u;
  constexpr std::uint32_t kMaxLogs = 60u;
  static std::mutex mutex;
  static bool have_last = false;
  static std::array<float, 16> last_inv_view{};
  static std::array<float, 16> last_projection{};
  static std::uint64_t kept_ms = 0u;
  static std::uint64_t jump_at_keep = 0u;
  static std::uint32_t kept = 0u;
  static std::uint32_t wrong = 0u;
  static std::uint32_t logged = 0u;
  const std::lock_guard lock(mutex);
  const std::uint64_t now = sssr::SteadyNowMs();
  if (kept_ms != 0u) {
    const std::uint64_t jump = sssr::g_jump_confirmed_ms.load(std::memory_order_acquire);
    if (jump != jump_at_keep && jump >= kept_ms) {
      ++wrong;
      const std::uint64_t delay_ms = jump - kept_ms;
      kept_ms = 0u;
      reshade::log::message(reshade::log::level::warning,
                            std::format("Detroit cut check: a kept upscaler history was WRONG: the RT camera check "
                                        "confirmed a camera jump {} ms after it ({} of {} kept resets so far).",
                                        delay_ms, wrong, kept)
                                .c_str());
    } else if (now > kept_ms + kSelfCheckMs) {
      kept_ms = 0u;
    }
  }
  bool keep = false;
  double moved = 0.0;
  double turned = 0.0;
  const std::array<float, 16>& inv_view = camera.inv_view;
  const std::array<float, 16>& projection = camera.projection;
  if (reset && camera.valid && have_last && sssr::g_keep_still_reset.load(std::memory_order_relaxed)) {
    const double dx = static_cast<double>(inv_view[12]) - last_inv_view[12];
    const double dy = static_cast<double>(inv_view[13]) - last_inv_view[13];
    const double dz = static_cast<double>(inv_view[14]) - last_inv_view[14];
    moved = std::sqrt(dx * dx + dy * dy + dz * dz);
    // trace(R_last^T R_now): the dot products of the three axis columns.
    double trace = 0.0;
    for (int column = 0; column < 3; ++column) {
      for (int row = 0; row < 3; ++row) {
        trace += static_cast<double>(inv_view[column * 4 + row]) * last_inv_view[column * 4 + row];
      }
    }
    turned = std::acos(std::clamp((trace - 1.0) * 0.5, -1.0, 1.0)) * 57.29577951308232;
    const auto same = [](float now_value, float last_value) {
      return std::abs(static_cast<double>(now_value) - last_value) <= 0.05 * std::abs(static_cast<double>(last_value));
    };
    keep = std::isfinite(moved) && std::isfinite(turned) && moved < kJumpMetres && turned < kJumpDegrees
           && same(projection[0], last_projection[0]) && same(projection[5], last_projection[5]);
  }
  if (camera.valid) {
    last_inv_view = inv_view;
    last_projection = projection;
    have_last = true;
  }
  if (!keep) return false;
  ++kept;
  kept_ms = now;
  jump_at_keep = sssr::g_jump_confirmed_ms.load(std::memory_order_acquire);
  if (logged < kMaxLogs) {
    ++logged;
    reshade::log::message(reshade::log::level::info,
                          std::format("Detroit cut check: the game reset the upscaler's history, but this frame's "
                                      "camera moved {:.1f} cm and turned {:.2f} deg: history kept (stillkeep=1; {} "
                                      "kept so far, {} of them wrong).{}",
                                      moved * 100.0, turned, kept, wrong,
                                      logged == kMaxLogs ? " (last such line this session)" : "")
                              .c_str());
  }
  return true;
}
#endif

#ifdef DETROIT_UPSCALER_FSR
// The camera cut check (Dec 5 2026; the author: "sometimes when I'm walking the image gets blurry for a second", then "I
// think all our features should have that check, that way it's easier to know when these false camera cuts are
// happening and we can pinpoint it"). One check for every history DGI keeps across frames: DLSS / FSR, GI, contact
// shadows and frame generation (all take this frame's upscaler reset), and the SSSR reflections (ssr_capture.hpp reads
// the motion published here). The RT passes use the same limits on the RT world camera (ssr_capture.hpp).
// Every evaluation compares this frame's own camera (matched by its jitter) with the last evaluated frame's. A reset
// asked for by the game's TAA or by "Reset History at Camera Cuts" (the game's reflections dropped their history) is
// kept only if the camera jumped (over 0.5 m or 20 degrees, or a new lens) or is unknown; otherwise it is dropped and
// the next frame is checked again: a jump there resets then, one frame late. A scene load always resets.
// In the 08:04 session (4.5 min walking) the game reset 50 times: 40 by its TAA, 10 by its reflections only (those
// reset by DGI's setting), and the RT check confirmed a jump one frame later at 37.
enum class CutGate { kNone, kDrop, kLateReset };
[[nodiscard]] CutGate CameraCutCheck(bool game_reset, bool dgi_reset, bool scene_loaded,
                                     const fg_streamline::CameraMatrices& camera) {
  namespace sssr_state = renodx::games::detroitbecomehuman::dlss::sssr;
  constexpr double kJumpMetres = 0.5;
  constexpr double kJumpDegrees = 20.0;
  constexpr std::uint32_t kMaxLogs = 80u;
  static std::mutex mutex;
  static bool have_last = false;
  static std::array<float, 16> last_inv_view{};
  static std::array<float, 16> last_projection{};
  static std::uint32_t real = 0u;     // reset kept: the camera jumped
  static std::uint32_t unknown = 0u;  // reset kept: the camera was unknown
  static std::uint32_t dropped = 0u;  // reset dropped: no jump
  static std::uint32_t late = 0u;     // dropped, then the camera jumped the frame after
  static std::uint32_t logged = 0u;
  static bool check_next = false;     // the last frame's reset was dropped: check this frame for a late jump
  const std::lock_guard lock(mutex);
  const std::uint64_t now_ms = sssr_state::SteadyNowMs();
  const bool late_check = check_next;
  check_next = false;
  bool measured = false;
  bool still = false;
  double moved = 0.0;
  double turned = 0.0;
  if (camera.valid && have_last) {
    const double dx = static_cast<double>(camera.inv_view[12]) - last_inv_view[12];
    const double dy = static_cast<double>(camera.inv_view[13]) - last_inv_view[13];
    const double dz = static_cast<double>(camera.inv_view[14]) - last_inv_view[14];
    moved = std::sqrt(dx * dx + dy * dy + dz * dz);
    // trace(R_last^T R_now): the dot products of the three axis columns.
    double trace = 0.0;
    for (int column = 0; column < 3; ++column) {
      for (int row = 0; row < 3; ++row) {
        trace += static_cast<double>(camera.inv_view[column * 4 + row]) * last_inv_view[column * 4 + row];
      }
    }
    turned = std::acos(std::clamp((trace - 1.0) * 0.5, -1.0, 1.0)) * 57.29577951308232;
    const auto same = [](float now_value, float last_value) {
      return std::abs(static_cast<double>(now_value) - last_value) <= 0.05 * std::abs(static_cast<double>(last_value));
    };
    measured = std::isfinite(moved) && std::isfinite(turned);
    still = measured && moved < kJumpMetres && turned < kJumpDegrees
            && same(camera.projection[0], last_projection[0]) && same(camera.projection[5], last_projection[5]);
  }
  // Published every frame for the SSSR denoiser's reset (sssr_state.hpp g_frame_*_ms, read in ssr_capture.hpp).
  if (!measured) {
    sssr_state::g_frame_unknown_ms.store(now_ms, std::memory_order_release);
  } else {
    sssr_state::g_frame_camera_ms.store(now_ms, std::memory_order_release);
    if (!still) sssr_state::g_frame_jump_ms.store(now_ms, std::memory_order_release);
  }
  if (camera.valid) {
    last_inv_view = camera.inv_view;
    last_projection = camera.projection;
    have_last = true;
  } else {
    have_last = false;
  }
  const bool wanted = game_reset || dgi_reset;
  CutGate gate = CutGate::kNone;
  const char* verdict = nullptr;
  if (scene_loaded) {
    // A load: always reset (not logged).
  } else if (wanted) {
    if (still) {
      gate = CutGate::kDrop;
      check_next = true;
      ++dropped;
      verdict = "no jump: history KEPT (a false cut)";
    } else if (measured) {
      ++real;
      verdict = "real cut: reset";
    } else {
      ++unknown;
      verdict = "camera unknown: reset";
    }
  } else if (late_check && !still) {
    gate = CutGate::kLateReset;
    ++late;
    verdict = measured ? "the camera jumped one frame after a kept cut: reset now (late)"
                       : "camera unknown one frame after a kept cut: reset now (late)";
  } else if (measured && !still) {
    // A jump nobody asked to reset for (log only, at most 20 lines: a very fast turn at a low frame rate can pass the
    // limits too, so nothing is reset here).
    static std::uint32_t unasked = 0u;
    ++unasked;
    if constexpr (renodx::games::detroitbecomehuman::kTestLogs) {
      if (unasked <= 20u) {
        reshade::log::message(reshade::log::level::info,
                              std::format("Detroit camera cut check: the camera jumped (moved {:.1f} cm, turned {:.2f} "
                                          "deg) without a reset from the game: nothing reset ({} so far).{}",
                                          moved * 100.0, turned, unasked,
                                          unasked == 20u ? " (last such line this session)" : "")
                                  .c_str());
      }
    }
  }
  if constexpr (renodx::games::detroitbecomehuman::kTestLogs) {
    if (verdict != nullptr && logged < kMaxLogs) {
      ++logged;
      const char* source = !wanted        ? "follow-up"
                           : game_reset && dgi_reset ? "the game's TAA and its reflections"
                           : game_reset              ? "the game's TAA"
                                                     : "the game's reflections only (Reset History at Camera Cuts)";
      reshade::log::message(
          gate == CutGate::kLateReset ? reshade::log::level::warning : reshade::log::level::info,
          std::format("Detroit camera cut check: reset asked by {}; camera {}: {} (so far: {} real, {} unknown, {} "
                      "false kept, {} of them late){}",
                      source,
                      measured ? std::format("moved {:.1f} cm, turned {:.2f} deg", moved * 100.0, turned)
                               : std::string("unknown"),
                      verdict, real, unknown, dropped, late,
                      logged == kMaxLogs ? " (last such line this session)" : "")
              .c_str());
    }
  }
  return gate;
}
#endif

DetroitDlssResultCode DETROIT_DLSS_CALL BridgeEvaluate(
    const DetroitDlssTemporalFrameInputs* inputs,
    DetroitDlssEvaluateResult* result) {
  if (result == nullptr || result->struct_size < sizeof(*result)
      || result->abi_version != DETROIT_DLSS_ABI_VERSION) {
    return DETROIT_DLSS_RESULT_ERROR;
  }
  if (inputs == nullptr || inputs->struct_size < sizeof(*inputs)
      || inputs->abi_version != DETROIT_DLSS_ABI_VERSION) {
    SetEvaluationResult(result, DETROIT_DLSS_RESULT_ERROR, BridgeDetail::kInvalidAbi, 0u);
    return DETROIT_DLSS_RESULT_ERROR;
  }
  const std::uint64_t frame_id = inputs->frame_id;

  if ((inputs->verification_flags & DETROIT_DLSS_VERIFY_MANDATORY_MASK)
      != DETROIT_DLSS_VERIFY_MANDATORY_MASK) {
    SetEvaluationResult(
        result,
        DETROIT_DLSS_RESULT_FALLBACK,
        BridgeDetail::kTemporalContractUnverified,
        frame_id);
    return DETROIT_DLSS_RESULT_FALLBACK;
  }

  const auto command_buffer = FromOpaque<VkCommandBuffer>(inputs->command_buffer);
  const auto state = inputs->command_buffer == 0u
                         ? nullptr
                         : FindDeviceSharedFast(command_buffer);
  if (state == nullptr) {
    SetEvaluationResult(
        result, DETROIT_DLSS_RESULT_FALLBACK, BridgeDetail::kNoActiveDevice, frame_id);
    return DETROIT_DLSS_RESULT_FALLBACK;
  }
  if (!IsActiveDevice(state)) {
    SetEvaluationResult(
        result,
        DETROIT_DLSS_RESULT_FALLBACK,
        BridgeDetail::kDeviceIdentityMismatch,
        frame_id);
    return DETROIT_DLSS_RESULT_FALLBACK;
  }

  std::array<VkCommandBuffer, kMaximumAdapterScratchBundles>
      completed_one_time_command_buffers = {};
  const auto completed_one_time_count =
      state->adapter_runtime.PollCompletedOneTimeCommandBuffers(
          completed_one_time_command_buffers);

  const std::lock_guard lock(state->mutex);
  EvaluationTraceRecord trace_record = {
      .frame = frame_id,
      .mode = state->settings.mode,
      .command_buffer = inputs->command_buffer,
      .consumer_image = inputs->output.image,
      .consumer_view = inputs->output.image_view,
  };
  if (GetEvaluationTraceConfiguration().first_three) {
    const auto attempt = state->evaluation_trace_window.Begin();
    if (attempt.has_value()) {
      trace_record.trace_window = attempt->window;
      trace_record.attempt = attempt->attempt;
      TraceEvaluationInputs(trace_record, *inputs);
    }
  }
  if (state->destroying.load(std::memory_order_acquire)
      || state->context_identity != state->identity) {
    TraceEvaluationTerminal(
        trace_record,
        renodx::games::detroitbecomehuman::dlss::EvaluationTerminal::
            kDeviceIdentityMismatch);
    SetEvaluationResult(
        result,
        DETROIT_DLSS_RESULT_FALLBACK,
        BridgeDetail::kDeviceIdentityMismatch,
        frame_id);
    return DETROIT_DLSS_RESULT_FALLBACK;
  }
  for (std::size_t index = 0u; index < completed_one_time_count; ++index) {
    const auto completed = ToOpaque(completed_one_time_command_buffers[index]);
    if (state->ngx_context != nullptr) {
      state->ngx_context->DiscardRecording(completed);
    }
    UnmarkFeatureRecordingCandidateLocked(state.get(), completed);
  }
  if (completed_one_time_count != 0u) {
    UpdateFeatureTrackingStateLocked(state.get());
  }
  if (!state->configured) {
    TraceEvaluationTerminal(
        trace_record,
        renodx::games::detroitbecomehuman::dlss::EvaluationTerminal::
            kNotConfigured);
    SetEvaluationResult(
        result, DETROIT_DLSS_RESULT_FALLBACK, BridgeDetail::kNotConfigured, frame_id);
    return DETROIT_DLSS_RESULT_FALLBACK;
  }
  if (state->configured_identity != state->identity) {
    TraceEvaluationTerminal(
        trace_record,
        renodx::games::detroitbecomehuman::dlss::EvaluationTerminal::
            kDeviceIdentityMismatch);
    SetEvaluationResult(
        result,
        DETROIT_DLSS_RESULT_FALLBACK,
        BridgeDetail::kDeviceIdentityMismatch,
        frame_id);
    return DETROIT_DLSS_RESULT_FALLBACK;
  }
  if (state->settings.mode != DETROIT_DLSS_MODE_DLAA) {
    TraceEvaluationTerminal(
        trace_record,
        renodx::games::detroitbecomehuman::dlss::EvaluationTerminal::
            kNativeMode);
    SetEvaluationResult(
        result, DETROIT_DLSS_RESULT_FALLBACK, BridgeDetail::kNativeMode, frame_id);
    return DETROIT_DLSS_RESULT_FALLBACK;
  }
  if (!state->adapter_available) {
    TraceEvaluationTerminal(
        trace_record,
        renodx::games::detroitbecomehuman::dlss::EvaluationTerminal::
            kAdapterUnavailable);
    SetEvaluationResult(
        result,
        DETROIT_DLSS_RESULT_FALLBACK,
        BridgeDetail::kAdapterUnavailable,
        frame_id);
    return DETROIT_DLSS_RESULT_FALLBACK;
  }

  const bool auto_exposure =
      (state->settings.create_flags & DETROIT_DLSS_CREATE_AUTO_EXPOSURE) != 0u;
  const bool valid_frame =
      inputs->shader_crc == DETROIT_DLSS_TEMPORAL_AA_SHADER_CRC
      && inputs->descriptor_set_index == DETROIT_DLSS_TAA_DESCRIPTOR_SET
      && inputs->command_buffer != 0u && inputs->descriptor_set != 0u
      && inputs->pipeline_layout != 0u && inputs->compute_pipeline != 0u
      && inputs->constants_buffer != 0u
      && inputs->constants_size != 0u
      && (inputs->flags & DETROIT_DLSS_FRAME_TEMPORAL_INPUTS_READY) != 0u
      && inputs->render_width == state->settings.render_width
      && inputs->render_height == state->settings.render_height
      && inputs->output_width == state->settings.output_width
      && inputs->output_height == state->settings.output_height
      && IsValidResource(inputs->current_color, inputs->render_width, inputs->render_height)
      && IsValidResource(inputs->depth, inputs->render_width, inputs->render_height)
      && IsValidResource(inputs->motion_vectors, inputs->render_width, inputs->render_height)
      && IsValidResource(inputs->output, inputs->output_width, inputs->output_height)
      && (auto_exposure
              ? (inputs->flags & DETROIT_DLSS_FRAME_ALLOW_AUTO_EXPOSURE) != 0u
              : IsValidResource(inputs->exposure, 1u, 1u))
      && std::isfinite(inputs->jitter_x) && std::isfinite(inputs->jitter_y)
      && std::isfinite(inputs->motion_vector_scale_x)
      && std::isfinite(inputs->motion_vector_scale_y) && std::isfinite(inputs->pre_exposure)
      && inputs->pre_exposure > 0.f;
  if (!valid_frame) {
    if (trace_record.attempt != 0u) {
      std::uint64_t failed = 0u;
      const auto mark = [&failed](std::uint32_t bit, bool condition) {
        if (!condition) failed |= UINT64_C(1) << bit;
      };
      mark(0u, inputs->shader_crc == DETROIT_DLSS_TEMPORAL_AA_SHADER_CRC);
      mark(1u, inputs->descriptor_set_index == DETROIT_DLSS_TAA_DESCRIPTOR_SET);
      mark(2u, inputs->command_buffer != 0u);
      mark(3u, inputs->descriptor_set != 0u);
      mark(4u, inputs->pipeline_layout != 0u);
      mark(5u, inputs->compute_pipeline != 0u);
      mark(6u, inputs->constants_buffer != 0u && inputs->constants_size != 0u);
      mark(
          7u,
          (inputs->flags & DETROIT_DLSS_FRAME_TEMPORAL_INPUTS_READY) != 0u);
      mark(
          8u,
          inputs->render_width == state->settings.render_width
              && inputs->render_height == state->settings.render_height);
      mark(
          9u,
          inputs->output_width == state->settings.output_width
              && inputs->output_height == state->settings.output_height);
      mark(
          10u,
          IsValidResource(
              inputs->current_color,
              inputs->render_width,
              inputs->render_height));
      mark(
          11u,
          IsValidResource(
              inputs->depth, inputs->render_width, inputs->render_height));
      mark(
          12u,
          IsValidResource(
              inputs->motion_vectors,
              inputs->render_width,
              inputs->render_height));
      mark(
          13u,
          IsValidResource(
              inputs->output, inputs->output_width, inputs->output_height));
      mark(
          14u,
          auto_exposure
              ? (inputs->flags & DETROIT_DLSS_FRAME_ALLOW_AUTO_EXPOSURE) != 0u
              : IsValidResource(inputs->exposure, 1u, 1u));
      mark(15u, std::isfinite(inputs->jitter_x));
      mark(16u, std::isfinite(inputs->jitter_y));
      mark(17u, std::isfinite(inputs->motion_vector_scale_x));
      mark(18u, std::isfinite(inputs->motion_vector_scale_y));
      mark(
          19u,
          std::isfinite(inputs->pre_exposure) && inputs->pre_exposure > 0.f);
      TraceEvaluationMessage(
          std::format(
              "DLSS trace_window={} attempt={} event=invalid_frame failed_mask=0x{:X} labels=shader,set,command,descriptor,layout,pipeline,constants,ready,render_extent,output_extent,color,depth,mv,output,exposure,jitter_x,jitter_y,mv_scale_x,mv_scale_y,pre_exposure",
              trace_record.trace_window,
              trace_record.attempt,
              failed),
          reshade::log::level::warning);
    }
    TraceEvaluationTerminal(
        trace_record,
        renodx::games::detroitbecomehuman::dlss::EvaluationTerminal::
            kInvalidFrame);
    SetEvaluationResult(
        result, DETROIT_DLSS_RESULT_FALLBACK, BridgeDetail::kInvalidFrame, frame_id);
    return DETROIT_DLSS_RESULT_FALLBACK;
  }

  auto& restore_state = state->evaluation_restore_state;
  TraceEvaluationPhase(trace_record, "capture_restore_state");
  if (!CaptureComputeRestoreState(state.get(), *inputs, &restore_state)
      || !CanRestoreComputeCommandState(state.get(), restore_state)) {
    TraceEvaluationTerminal(
        trace_record,
        renodx::games::detroitbecomehuman::dlss::EvaluationTerminal::
            kCommandStateUnrestorable);
    SetEvaluationResult(
        result,
        DETROIT_DLSS_RESULT_FALLBACK,
        BridgeDetail::kCommandStateUnrestorable,
        frame_id);
    return DETROIT_DLSS_RESULT_FALLBACK;
  }
  trace_record.recording_generation = restore_state.recording_generation;
  TraceEvaluationPhase(trace_record, "capture_restore_state", "end");

  TraceEvaluationPhase(trace_record, "native_output_state");
  const auto native_output_state =
      CaptureNativeOutputTrackedState(inputs->output);
  if (!native_output_state.has_value()) {
    TraceEvaluationTerminal(
        trace_record,
        renodx::games::detroitbecomehuman::dlss::EvaluationTerminal::
            kResourceRejected);
    SetEvaluationResult(
        result,
        DETROIT_DLSS_RESULT_FALLBACK,
        BridgeDetail::kInvalidFrame,
        frame_id);
    return DETROIT_DLSS_RESULT_FALLBACK;
  }
  TraceEvaluationPhase(trace_record, "native_output_state", "end");

  const bool initializes_ngx = state->ngx_context == nullptr;
  TraceEvaluationPhase(trace_record, "ensure_ngx_initialized");
  if (!EnsureNgxInitialized(state.get())) {
    trace_record.ngx_call = TraceNgxCall::kInitialize;
    trace_record.ngx_called = initializes_ngx;
    trace_record.ngx_result = state->last_ngx_initialization.ngx_result;
    trace_record.vk_result = state->last_ngx_initialization.vk_result;
    TraceEvaluationTerminal(
        trace_record,
        renodx::games::detroitbecomehuman::dlss::EvaluationTerminal::
            kNgxInitializationFailed);
    SetEvaluationResult(
        result,
        DETROIT_DLSS_RESULT_FALLBACK,
        BridgeDetail::kNgxInitializationFailed,
        frame_id);
    return DETROIT_DLSS_RESULT_FALLBACK;
  }
  TraceEvaluationPhase(trace_record, "ensure_ngx_initialized", "end");

  const std::uint32_t create_flags = ToNgxCreateFlags(state->settings.create_flags);
  TraceEvaluationPhase(trace_record, "configure_feature");
  const auto configure_result = state->ngx_context->ConfigureFeature({
      .mode = ToNgxQuality(),
      .render_width = state->settings.render_width,
      .render_height = state->settings.render_height,
      .output_width = state->settings.output_width,
      .output_height = state->settings.output_height,
      .create_flags = create_flags,
  });
  TraceEvaluationPhase(trace_record, "configure_feature", "end");
  UpdateFeatureTrackingStateLocked(state.get());
  trace_record.feature_generation = configure_result.feature_generation;
  trace_record.ngx_result = configure_result.ngx_result;
  trace_record.vk_result = configure_result.vk_result;
  const auto configure_stage = configure_result.stage;
  const bool create_called =
      configure_result.feature_created
      || configure_stage
             == renodx::utils::dlss::vulkan::OperationStage::kCreateFeature
      || configure_stage
             == renodx::utils::dlss::vulkan::OperationStage::kEndCommandBuffer
      || configure_stage
             == renodx::utils::dlss::vulkan::OperationStage::kCreateFence
      || configure_stage
             == renodx::utils::dlss::vulkan::OperationStage::kSubmitFeature
      || configure_stage
             == renodx::utils::dlss::vulkan::OperationStage::kWaitFeature;
  if (create_called) {
    trace_record.ngx_call = TraceNgxCall::kCreate;
    trace_record.ngx_called = true;
  }
  if (!configure_result.Succeeded()) {
    TraceNgxFailureOnce(
        state.get(),
        1u,
        "feature creation",
        configure_result.ngx_result);
    TraceEvaluationTerminal(
        trace_record,
        renodx::games::detroitbecomehuman::dlss::EvaluationTerminal::
            kFeatureCreationFailed);
    SetEvaluationResult(
        result,
        DETROIT_DLSS_RESULT_FALLBACK,
        BridgeDetail::kFeatureCreationFailed,
        frame_id);
    return DETROIT_DLSS_RESULT_FALLBACK;
  }
  // NVIDIA's Vulkan create call records GPU work. The reusable core records
  // it on a private primary command buffer, submits it with a private fence,
  // and waits for that fence. This first Detroit frame still replays native
  // TAA; NGX Evaluate starts on the next frame with reset forced by the core.
  if (configure_result.feature_created) {
    TraceEvaluationTerminal(
        trace_record,
        renodx::games::detroitbecomehuman::dlss::EvaluationTerminal::
            kFeatureCreationPending);
    SetEvaluationResult(
        result,
        DETROIT_DLSS_RESULT_FALLBACK,
        BridgeDetail::kFeatureCreationPending,
        frame_id);
    return DETROIT_DLSS_RESULT_FALLBACK;
  }

  state->ngx_context->BeginRecording(
      inputs->command_buffer, restore_state.one_time_submit);

  using renodx::games::detroitbecomehuman::dlss::AdapterPreparedFrame;
  using renodx::games::detroitbecomehuman::dlss::AdapterPrepareInfo;
  // The reset DLSS / FSR get this frame (also given to GI through the prepare info and to frame
  // generation): the game's own, plus a camera cut its TAA kept history through when "Reset
  // History at Camera Cuts" is on.
  const bool game_reset =
      inputs->reset != 0u
      || (inputs->flags & (DETROIT_DLSS_FRAME_CAMERA_CUT | DETROIT_DLSS_FRAME_SCENE_LOADED)) != 0u;
  bool cut_reset = TakeGameCameraCut();
  bool upscaler_reset = game_reset || cut_reset;
  AdapterPreparedFrame prepared_frame = {};
#ifdef DETROIT_UPSCALER_FSR
  // The frame's own camera (Dec 2 2026 code review): the snapshot matched by this frame's jitter, looked up before the
  // adapter records SSGI and the contact / RT shadow passes, which read it on this thread (contact::t_frame_camera)
  // instead of the last "main camera" capture, which is sometimes another view of the same size. Frame generation
  // gets the same lookup below.
  fg_streamline::CameraMatrices frame_camera_matrices;
  const bool frame_camera_looked_up = CameraSnapshotsWanted();
  contact::t_frame_camera = {};
  if (frame_camera_looked_up) {
    (void)FindCameraSnapshot(inputs->jitter_x, inputs->jitter_y, inputs->render_width, inputs->render_height,
                             &frame_camera_matrices, &contact::t_frame_camera.sun);
    if (frame_camera_matrices.valid) {
      auto& frame_camera = contact::t_frame_camera;
      std::copy(frame_camera_matrices.view.begin(), frame_camera_matrices.view.end(), frame_camera.view);
      std::copy(frame_camera_matrices.inv_view.begin(), frame_camera_matrices.inv_view.end(), frame_camera.inv_view);
      std::copy(frame_camera_matrices.projection.begin(), frame_camera_matrices.projection.end(),
                frame_camera.projection);
      frame_camera.valid = true;
#ifdef DETROIT_TEST_TOOLS
      // Aim test 3 (Dec 6 2026, test build only): this frame's render camera for addon.cpp's "Get screen position" log.
      renodx::games::detroitbecomehuman::dlss::aim_probe::Publish(
          frame_camera_matrices.projection, frame_camera_matrices.view, static_cast<float>(inputs->jitter_x),
          static_cast<float>(inputs->jitter_y), static_cast<std::uint32_t>(inputs->render_width),
          static_cast<std::uint32_t>(inputs->render_height));
#endif
    }
    // The camera cut check (Dec 5 2026, CameraCutCheck): a reset only at a real camera jump, for every feature.
    const bool scene_loaded = (inputs->flags & DETROIT_DLSS_FRAME_SCENE_LOADED) != 0u;
    switch (CameraCutCheck(game_reset && !scene_loaded, cut_reset, scene_loaded, frame_camera_matrices)) {
      case CutGate::kDrop:
        cut_reset = false;
        upscaler_reset = false;
        break;
      case CutGate::kLateReset:
        cut_reset = true;
        upscaler_reset = true;
        break;
      case CutGate::kNone:
        break;
    }
  }
#ifdef DETROIT_TEST_TOOLS
  // "stillkeep=1" (test builds, Off by default): a reset without a camera jump is dropped (never at a scene load).
  if (KeepHistoryAtStillReset(
          upscaler_reset && (inputs->flags & DETROIT_DLSS_FRAME_SCENE_LOADED) == 0u, frame_camera_matrices)) {
    upscaler_reset = false;
  }
#endif
#endif
  // Wet Surface Mask (item 5): only a mask the GI composite writes during this Prepare reaches this frame's evaluate.
  ssgi::t_wet_mask = {};
  // Shadows Before Glass (a no-op while it is off): the upscaler's place in the frame, for its trace and counters.
  glass_copy::NoteUpscaler(command_buffer, inputs->current_color.image);
  TraceEvaluationPhase(trace_record, "adapter_prepare");
  const auto prepare_result = state->adapter_runtime.Prepare(
      AdapterPrepareInfo{
          .command_buffer = command_buffer,
          .current_color = inputs->current_color,
          .depth = inputs->depth,
          .motion_vectors = inputs->motion_vectors,
          .output_color_pass = inputs->output,
          .output_color_pass_state = *native_output_state,
          .render_width = inputs->render_width,
          .render_height = inputs->render_height,
          .output_width = inputs->output_width,
          .output_height = inputs->output_height,
          .dlaa_sharpening = inputs->dlaa_sharpening,
          .dlaa_sharpening_normalization =
              inputs->dlaa_sharpening_normalization,
          .one_time_submit = restore_state.one_time_submit,
          .history_reset = upscaler_reset,
      },
      &prepared_frame);
#ifdef DETROIT_UPSCALER_FSR
  contact::t_frame_camera = {};  // only for this frame's Prepare
#endif
  TraceEvaluationPhase(trace_record, "adapter_prepare", "end");
  trace_record.prepare_called = true;
  trace_record.prepare = prepare_result;
  if (!prepare_result.Succeeded()) {
    TraceAdapterFailureOnce(state.get(), true, prepare_result);
    // The complete restore contract was validated before Prepare. Both Vulkan
    // bind commands are void, so recording this restoration cannot fail after
    // the adapter has changed command state.
    TraceEvaluationPhase(trace_record, "restore_compute_state");
    (void)RestoreComputeCommandState(state.get(), command_buffer, restore_state);
    TraceEvaluationPhase(trace_record, "restore_compute_state", "end");
    TraceEvaluationTerminal(
        trace_record,
        renodx::games::detroitbecomehuman::dlss::EvaluationTerminal::
            kPrepareFailed);
    SetEvaluationResult(
        result,
        DETROIT_DLSS_RESULT_FALLBACK,
        MakeAdapterBridgeDetail(true, prepare_result.detail),
        frame_id);
    return DETROIT_DLSS_RESULT_FALLBACK;
  }

  auto color = MakeCoreImageResource(
      prepared_frame.color,
      VK_IMAGE_ASPECT_COLOR_BIT,
      false,
      VK_IMAGE_USAGE_SAMPLED_BIT,
      VK_ACCESS_SHADER_READ_BIT);
  color.state = prepared_frame.color_state;
  auto depth = MakeCoreImageResource(
      prepared_frame.depth,
      VK_IMAGE_ASPECT_DEPTH_BIT,
      false,
      VK_IMAGE_USAGE_SAMPLED_BIT,
      VK_ACCESS_SHADER_READ_BIT);
  auto motion_vectors = MakeCoreImageResource(
      prepared_frame.motion_vectors,
      VK_IMAGE_ASPECT_COLOR_BIT,
      false,
      VK_IMAGE_USAGE_SAMPLED_BIT,
      VK_ACCESS_SHADER_READ_BIT);
  auto output = MakeCoreImageResource(
      prepared_frame.output,
      VK_IMAGE_ASPECT_COLOR_BIT,
      true,
      VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
      VK_ACCESS_SHADER_WRITE_BIT);
  output.state = prepared_frame.output_state;
  auto exposure = MakeCoreImageResource(
      inputs->exposure,
      VK_IMAGE_ASPECT_COLOR_BIT,
      false,
      VK_IMAGE_USAGE_SAMPLED_BIT,
      VK_ACCESS_SHADER_READ_BIT);

  CheckCameraCutReset(game_reset && upscaler_reset, cut_reset);
  {
    // The game's jitter pattern (Dec 3 2026, log only; the author's FSR Ultra Performance shimmer): the jitter of 160 frames
    // in a row, once per session, and how many distinct positions they hold. AMD (FSR 3.1 docs, "Camera jitter") and
    // NVIDIA (DLSS guide 3.7.1.1) both ask for 8 x scale^2 positions: 72 at Ultra Performance (Jitter Pattern setting).
    static std::mutex jitter_mutex;
    static std::vector<std::pair<float, float>> jitter_seen;
    static bool jitter_logged = false;
    const std::lock_guard jitter_lock(jitter_mutex);
    if (!jitter_logged) {
      jitter_seen.emplace_back(inputs->jitter_x, inputs->jitter_y);
      if (jitter_seen.size() >= 160u) {
        jitter_logged = true;
        std::vector<std::pair<float, float>> distinct;
        std::string list;
        for (const auto& item : jitter_seen) {
          if (std::find(distinct.begin(), distinct.end(), item) == distinct.end()) distinct.push_back(item);
          list += std::format("({:.4f},{:.4f}) ", item.first, item.second);
        }
        std::size_t period = 0u;  // the shortest repeat that explains all 160
        for (std::size_t p = 1u; p <= 128u && period == 0u; ++p) {
          bool repeats = true;
          for (std::size_t i = p; i < jitter_seen.size() && repeats; ++i) repeats = jitter_seen[i] == jitter_seen[i - p];
          if (repeats) period = p;
        }
        reshade::log::message(
            reshade::log::level::info,
            std::format("Detroit jitter pattern: {} distinct positions in 160 frames, repeats every {} frames "
                        "(0 = no repeat within 128); render {}x{}: {}",
                        distinct.size(), period, inputs->render_width, inputs->render_height, list)
                .c_str());
      }
    }
  }
#ifdef DETROIT_UPSCALER_FSR
  // The FSR upscaler's camera (Dec 3 2026, review-2026-12-02 "Worth doing" 4): this frame's own field of view, near and
  // far, from the snapshot matched above, for the FSR dispatch inside the evaluate below (same thread; fsr_backend.cpp
  // EvaluateFeature). Without a match FSR takes the last main-camera capture, then the old fixed 60 degrees. Cleared
  // right after the evaluate, like the wet mask. NVIDIA DLSS sessions never read it.
  fsr::t_upscaler_camera = {};
  if (frame_camera_matrices.valid) {
    const auto& projection = frame_camera_matrices.projection;  // _mNoJitterProjection[0], column-major
    if (std::isfinite(projection[5]) && projection[5] > 0.f) {
      (void)fsr::UpscalerCameraFromProjection(
          1.f / projection[5], projection[14], projection[10], &fsr::t_upscaler_camera);
    }
  }
#endif
  TraceEvaluationPhase(trace_record, "ngx_evaluate");
  const auto evaluate_result = state->ngx_context->Evaluate({
      .recording_key = ToOpaque(command_buffer),
      .command_buffer = command_buffer,
      .color = &color,
      .depth = &depth,
      .motion_vectors = &motion_vectors,
      .output = &output,
      .exposure = auto_exposure ? nullptr : &exposure,
      .jitter_x = inputs->jitter_x,
      .jitter_y = inputs->jitter_y,
      .motion_vector_scale_x = inputs->motion_vector_scale_x,
      .motion_vector_scale_y = inputs->motion_vector_scale_y,
      .pre_exposure = inputs->pre_exposure,
      .exposure_scale = 1.f,
      .render_width = inputs->render_width,
      .render_height = inputs->render_height,
      .one_time_submit = restore_state.one_time_submit,
      .reset = upscaler_reset,
  });
  ssgi::t_wet_mask = {};  // (item 5: used by this evaluate only)
#ifdef DETROIT_UPSCALER_FSR
  fsr::t_upscaler_camera = {};  // (Dec 3 2026: used by this evaluate only)
#endif
  TraceEvaluationPhase(trace_record, "ngx_evaluate", "end");
  MarkFeatureRecordingCandidateLocked(
      state.get(), command_buffer);
  UpdateFeatureTrackingStateLocked(state.get());
  trace_record.ngx_call = TraceNgxCall::kEvaluate;
  trace_record.ngx_called = true;
  trace_record.ngx_result = evaluate_result.ngx_result;
  trace_record.vk_result = evaluate_result.vk_result;
  trace_record.feature_generation = evaluate_result.feature_generation;
  const bool ngx_succeeded = evaluate_result.Succeeded()
                              && evaluate_result.output_valid;
  TraceEvaluationPhase(trace_record, "adapter_commit");
  const auto commit_result =
      state->adapter_runtime.CommitAfterNgx(prepared_frame, ngx_succeeded);
  TraceEvaluationPhase(trace_record, "adapter_commit", "end");
  trace_record.commit_called = true;
  trace_record.commit = commit_result;
  // Frame generation (FrameGeneration on only): AMD's prepare step for this frame. It
  // binds AMD's compute pipeline; the restore below rebinds the game's.
  if (ngx_succeeded && commit_result.Succeeded()) {
#ifdef DETROIT_UPSCALER_FSR
    RecordFrameGenerationPrepare(command_buffer, *inputs, depth, motion_vectors, upscaler_reset,
                                 frame_camera_looked_up ? &frame_camera_matrices : nullptr);
#else
    RecordFrameGenerationPrepare(command_buffer, *inputs, depth, motion_vectors, upscaler_reset);
#endif
  }
  // Commit may write b16, so no fallible decision is allowed after this point.
  // The restore contract was proved before any adapter/NGX commands were
  // recorded and these Vulkan bind calls have no failure return.
  TraceEvaluationPhase(trace_record, "restore_compute_state");
  (void)RestoreComputeCommandState(state.get(), command_buffer, restore_state);
  TraceEvaluationPhase(trace_record, "restore_compute_state", "end");
  if (!evaluate_result.Succeeded()) {
    TraceNgxFailureOnce(
        state.get(), 2u, "evaluation", evaluate_result.ngx_result);
    TraceEvaluationTerminal(
        trace_record,
        renodx::games::detroitbecomehuman::dlss::EvaluationTerminal::
            kEvaluateFailed);
    SetEvaluationResult(
        result, DETROIT_DLSS_RESULT_FALLBACK, BridgeDetail::kEvaluationFailed, frame_id);
    return DETROIT_DLSS_RESULT_FALLBACK;
  }
  if (!commit_result.Succeeded()) {
    TraceAdapterFailureOnce(state.get(), false, commit_result);
    TraceEvaluationTerminal(
        trace_record,
        renodx::games::detroitbecomehuman::dlss::EvaluationTerminal::
            kCommitFailed);
    SetEvaluationResult(
        result,
        DETROIT_DLSS_RESULT_FALLBACK,
        MakeAdapterBridgeDetail(false, commit_result.detail),
        frame_id);
    return DETROIT_DLSS_RESULT_FALLBACK;
  }

  TraceEvaluationTerminal(
      trace_record,
      renodx::games::detroitbecomehuman::dlss::EvaluationTerminal::kSuccess);
  SetEvaluationResult(
      result,
      DETROIT_DLSS_RESULT_SUCCESS,
      BridgeDetail::kNone,
      frame_id,
      DETROIT_DLSS_EVALUATE_OUTPUT_VALID
          | (auto_exposure ? DETROIT_DLSS_EVALUATE_USED_AUTO_EXPOSURE : 0u));
  return DETROIT_DLSS_RESULT_SUCCESS;
}

// ---------------------------------------------------------------------------
// SSGI groundwork: capture Detroit's per-view S_PASS constant buffer.
// Detroit binds it at set 2 / binding 53 (UNIFORM_BUFFER_DYNAMIC, 4096 bytes)
// for its forward material draws only, so no fixed shader hash carries it.
// Descriptor writes tell us which sets hold it; vkCmdBindDescriptorSets gives
// the dynamic offset. The dynamic-offset index is not assumed: each candidate
// offset is validated against S_PASS's own near-plane fields. The main
// camera's projection is published to ssgi_state.hpp for the SSGI passes.
// ---------------------------------------------------------------------------
constexpr std::uint32_t kPassConstantsBinding = 53u;
constexpr VkDeviceSize kPassConstantsSize = 4096u;
// Byte offsets inside S_PASS (from the reflected SPIR-V of the material passes).
constexpr std::size_t kPassNoJitterProjection = 1408u;  // mat4[2], eye 0 used
constexpr std::size_t kPassFrameBufferViewportSize = 1744u;  // + one_on_size, _vViewportSize
constexpr std::size_t kPassClusterNearP = 3888u;  // _fNearP, _fInvNearP, _fFarP
constexpr std::size_t kPassLocalSceneExposure = 3944u;  // _fLocalSceneExposure (float)

// Contact shadows, phase 0 (read-only, log only): what the game's lit
// materials know about the sun and their light list. Read from the same
// main-camera S_PASS as above, plus the two light arrays of the same
// descriptor set (set 2, bindings 55/56: static uniform buffers in the lit
// material shaders). In Detroit's volumetric shader light 0 is the
// cascaded-shadow (sun) light whenever _uiCascadedUsed != 0; light types
// 2 = point, 3 = spot, 4 = projector, anything else = directional. Logged at
// most every few seconds and capped; nothing is published or changed.
// Off for release (it wrote ~270 lines per session). The sun and shadow-map
// capture that contact shadows use does not depend on it.
constexpr bool kContactProbeEnabled = false;
constexpr std::uint32_t kLightArray0Binding = 55u;  // S_LIGHT0[512], stride 112
constexpr std::uint32_t kLightArray1Binding = 56u;  // S_LIGHT1[512], stride 128
constexpr std::size_t kLightCount = 512u;
constexpr std::size_t kLight0Stride = 112u;
constexpr std::size_t kLight1Stride = 128u;
constexpr std::array<VkDeviceSize, 2u> kLightArraySizes = {
    kLightCount * kLight0Stride, kLightCount * kLight1Stride};
constexpr std::size_t kPassView = 128u;            // _mView, eye 0
constexpr std::size_t kPassSunColor = 1952u;       // _cSunColor, then _vSunDir
constexpr std::size_t kPassCascadeMatrix = 2064u;  // _mCascadeMatrix[eye 0][cascade 0]
constexpr std::size_t kPassCascadedUsed = 3568u;   // _LightSetup._uiCascadedUsed
constexpr std::size_t kPassIntensities = 3904u;    // IBL, GI, AO direct, AO indirect
constexpr std::size_t kPassNearFarPlane = 4008u;   // _fNearPlane, _fFarPlane
// Contact shadows, phase 2: the game's sun shadow maps, so contact shadows only
// darken where the sun reaches (no second darkening inside the game's own
// shadows). Lit materials bind the bindless g_rb2DShadowPassTextures[] at set 1,
// binding 19 (combined image samplers; element 0 = the cascades, 1 = the static
// map); S_PASS holds the matrices (offsets from the fog shader's SPIR-V).
// Tracked whether or not the probe logging above is on.
constexpr std::uint32_t kShadowTexturesSet = 1u;
constexpr std::uint32_t kShadowTexturesBinding = 19u;
constexpr std::size_t kPassStaticShadowMatrix = 3088u;  // _mViewSpaceToStaticShadowMapSpace[0]
constexpr std::size_t kPassCascadeAttenuation = 3216u;  // _vfCascadeShadowAttenuation
constexpr std::size_t kPassStaticBlurRadius = 3248u;    // _vfStaticShadowBlurRadius
constexpr std::size_t kPassCascadeParams = 3392u;       // _vfCascadeParams[8]
constexpr std::uint32_t kShadowLogs = 20u;
constexpr std::uint64_t kContactSunIntervalMs = 4000u;
constexpr std::uint64_t kContactLightsIntervalMs = 10000u;
constexpr std::uint32_t kContactSunLogs = 150u;
constexpr std::uint32_t kContactLightLogs = 60u;
namespace bootstrap = renodx::games::detroitbecomehuman::dlss::embedded;

struct LightArrayDescriptors {
  std::array<VkBuffer, 2u> buffers = {VK_NULL_HANDLE, VK_NULL_HANDLE};
  std::array<VkDeviceSize, 2u> offsets = {0u, 0u};
};

// The game's clustered light list (Dec 3 2026: Lamp Shadows, Micro-Shadows): the lit materials' set 2 holds, next to
// S_PASS (53) and the light arrays (55, 56), the cluster cells (27: {LightCount, LightFirstIndex} per cell, 3 per
// cluster) and the light indices (28), both storage buffers.
constexpr std::uint32_t kClusterCellsBinding = 27u;
constexpr std::uint32_t kClusterIndicesBinding = 28u;
// S_PASS _ClusterInfo (offsets from the material shaders' S_PASS: S_CLUSTER_INFO starts at 3584).
constexpr std::size_t kPassClusterProjMatrix = 3712u;  // _mClusterProjMatrix (mat4)
constexpr std::size_t kPassClusterDims = 3856u;        // _uiFinestMipWidth, Height, Depth, WidthHeight (uints)
constexpr std::size_t kPassClusterFactors = 3872u;     // _fZSliceGeomFactor, _fRcpLogZSliceGeomFactor, 2 x dummy,
                                                       // _fNearP, _fInvNearP, _fFarP, _fClusterCoincidentWithCamera

// One descriptor set's light arrays and cluster buffers (Dec 3 2026).
struct GameLightSet {
  std::array<VkBuffer, 2u> arrays = {VK_NULL_HANDLE, VK_NULL_HANDLE};
  std::array<VkDeviceSize, 2u> array_offsets = {0u, 0u};
  std::array<VkBuffer, 2u> cluster = {VK_NULL_HANDLE, VK_NULL_HANDLE};  // cells, indices
  std::array<VkDeviceSize, 2u> cluster_offsets = {0u, 0u};
  std::array<VkDeviceSize, 2u> cluster_ranges = {0u, 0u};
  [[nodiscard]] bool Complete() const {
    return arrays[0u] != VK_NULL_HANDLE && arrays[1u] != VK_NULL_HANDLE && cluster[0u] != VK_NULL_HANDLE
           && cluster[1u] != VK_NULL_HANDLE;
  }
};

struct PassDescriptor {
  VkBuffer buffer = VK_NULL_HANDLE;
  VkDeviceSize offset = 0u;
  // The same descriptor set's g_cbLightArray0 (Dec 2 2026 evening, item 5): light 0 is the sun whenever
  // _uiCascadedUsed != 0; its _uiSceneZoneBits say which scene zones it lights. Filled at the lookup (light0_sets).
  VkBuffer light0 = VK_NULL_HANDLE;
  VkDeviceSize light0_offset = 0u;
  // The same set's light arrays and cluster buffers (Dec 3 2026; filled at the lookup from game_light_sets).
  GameLightSet lights;
  // contact::g_light_buffers_generation at that lookup (under the probe lock; Dec 3 2026 review).
  std::uint32_t lights_generation = 0u;
};

// g_rb2DShadowPassTextures elements 0 and 1 of one descriptor set.
struct ShadowTextureDescriptors {
  std::array<VkImageView, 2u> views = {VK_NULL_HANDLE, VK_NULL_HANDLE};
  std::array<VkImageLayout, 2u> layouts = {VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_UNDEFINED};
  bool used = false;  // seen with a main-camera capture (kept when the map is trimmed)
};

// The shadow-map guard (Dec 3 2026 review, item 7): a followed view whose image is not looked up yet.
constexpr std::uint64_t kShadowImageUnknown = ~0ull;
constexpr std::uint32_t kShadowGuardLogs = 12u;  // "Detroit shadow-map guard:" lines per session

// An update-template entry that writes binding 19 from element first_element.
struct ShadowTemplateEntry {
  std::size_t offset = 0u;
  std::size_t stride = 0u;
  std::uint32_t first_element = 0u;
  std::uint32_t count = 0u;
};

// The last graphics descriptor set bound at set index 1 on this thread (the lit
// materials' bindless set) and the command buffer it was bound in.
struct GraphicsSetOne {
  VkCommandBuffer command_buffer = VK_NULL_HANDLE;
  VkDescriptorSet set = VK_NULL_HANDLE;
};
thread_local GraphicsSetOne t_graphics_set_one = {};

struct PassProbeState {
  std::shared_mutex mutex;
  std::unordered_map<std::uint64_t, PassDescriptor> sets;
  std::unordered_map<std::uint64_t, std::size_t> templates;
  std::atomic<std::uint64_t> next_probe_ms = 0u;
  std::atomic<std::uint32_t> logged = 0u;
  std::atomic<std::uint32_t> misses_logged = 0u;
  std::atomic<std::uint32_t> subrect_logged = 0u;
  std::atomic<std::uint32_t> rejects_logged = 0u;
  // Largest main-camera draw area seen recently. A much smaller perspective
  // draw (a quarter-size auxiliary pass) must not overwrite the main camera.
  std::atomic<float> best_area = 0.f;
  std::atomic<std::uint64_t> best_area_ms = 0u;
  float last_p00 = 0.f;
  float last_p11 = 0.f;
  // Light 0's buffer per descriptor set (all builds, Dec 2 2026 evening, item 5: the sun's scene zones).
  std::unordered_map<std::uint64_t, std::pair<VkBuffer, VkDeviceSize>> light0_sets;
  // The light arrays and cluster buffers per descriptor set (Dec 3 2026; only while contact::LightListWanted()), and
  // the update templates' entries for the cluster buffers (bindings 27, 28).
  std::unordered_map<std::uint64_t, GameLightSet> game_light_sets;
  std::unordered_map<std::uint64_t, std::array<std::optional<std::size_t>, 2u>> cluster_templates;
  std::atomic<std::uint32_t> cluster_logged = 0u;
  // Every buffer remembered as a light array or cluster buffer (Dec 3 2026 review; vkDestroyBuffer checks it).
  std::unordered_set<std::uint64_t> light_buffers;
  std::atomic<bool> any_light_buffer = false;
  // Contact-shadow probe (log only).
  std::unordered_map<std::uint64_t, LightArrayDescriptors> light_sets;
  std::unordered_map<std::uint64_t, std::array<std::optional<std::size_t>, 2u>>
      light_templates;
  std::atomic<std::uint64_t> next_sun_ms = 0u;
  std::atomic<std::uint64_t> next_lights_ms = 0u;
  std::atomic<std::uint32_t> sun_logged = 0u;
  std::atomic<std::uint32_t> lights_logged = 0u;
  // The game's sun shadow maps per descriptor set (from descriptor writes).
  std::unordered_map<std::uint64_t, ShadowTextureDescriptors> shadow_sets;
  std::unordered_map<std::uint64_t, std::vector<ShadowTemplateEntry>> shadow_templates;
  // The data size those templates read (all their entries), for the sun takeover test's copy (Dec 8 2026).
  std::unordered_map<std::uint64_t, std::size_t> shadow_template_bytes;
  std::atomic<std::uint32_t> shadow_logged = 0u;
  std::atomic<std::uint32_t> shadow_fallback_logged = 0u;
  std::array<std::uint64_t, 3u> last_shadow_logged = {};  // known, view 0, view 1 (under mutex)
  // The views last found in a set used by the main camera. The game records
  // on several threads, each with its own copy of the bindless set, and some
  // copies are never written where the layer sees it (seen in game: about 2 of
  // 8 sets unknown, all known ones holding the same views). A capture with
  // such a set uses these instead, or the shadow map would switch on and off
  // between frames (flicker). Updated whenever a used set is rewritten.
  ShadowTextureDescriptors last_known_shadows;  // under mutex
  // The shadow-map guard (Dec 3 2026 review, item 7; only while contact::g_shadow_guard, under mutex): every view the
  // game wrote as element 0 or 1 of binding 19 and has not destroyed since, with its image (kShadowImageUnknown until
  // looked up at the next destroy event), and those images. Only live views are here (each leaves at its destroy), so
  // it holds a handful of entries.
  std::unordered_map<std::uint64_t, std::uint64_t> shadow_view_images;
  std::unordered_set<std::uint64_t> shadow_images;
  std::atomic<bool> any_shadow_view = false;        // shadow_view_images was ever filled (the events' fast exit)
  std::atomic<bool> shadow_images_pending = false;  // a view's image is still kShadowImageUnknown
  std::atomic<std::uint32_t> shadow_guard_logged = 0u;
};

PassProbeState& GetPassProbe() {
  static PassProbeState probe;
  return probe;
}

[[nodiscard]] bool IsPassConstantsType(VkDescriptorType type) {
  return type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC
         || type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
}

void RememberPassDescriptor(VkDescriptorSet set, const VkDescriptorBufferInfo& info) {
  if (set == VK_NULL_HANDLE || info.buffer == VK_NULL_HANDLE) return;
  if (info.range != VK_WHOLE_SIZE && info.range != kPassConstantsSize) return;
  auto& probe = GetPassProbe();
  const std::unique_lock lock(probe.mutex);
  if (probe.sets.size() > 8192u) probe.sets.clear();
  probe.sets[ToOpaque(set)] = {.buffer = info.buffer, .offset = info.offset};
}

[[nodiscard]] bool IsShadowTextureType(VkDescriptorType type) {
  return type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
         || type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
}

void RememberShadowTexture(
    VkDescriptorSet set, std::uint32_t element, const VkDescriptorImageInfo& info) {
  if (set == VK_NULL_HANDLE || element >= 2u) return;
  auto& probe = GetPassProbe();
  const std::unique_lock lock(probe.mutex);
  if (probe.shadow_sets.size() > 16384u) {
    // Keep the sets a main-camera capture has used (the bindless set is
    // written when the shadow maps are created); forget the rest.
    std::erase_if(probe.shadow_sets, [](const auto& entry) { return !entry.second.used; });
  }
  auto& entry = probe.shadow_sets[ToOpaque(set)];
  entry.views[element] = info.imageView;
  entry.layouts[element] = info.imageLayout;
  if (entry.used) {
    probe.last_known_shadows.views[element] = info.imageView;
    probe.last_known_shadows.layouts[element] = info.imageLayout;
  }
  // The shadow-map guard (Dec 3 2026 review, item 7): from here on the view is followed until the game destroys it or
  // its image (see ForgetShadowMapViewsLocked). The view is valid now: the spec requires it for the game's write.
  if (info.imageView != VK_NULL_HANDLE && contact::g_shadow_guard.load(std::memory_order_acquire)
      && probe.shadow_view_images.emplace(ToOpaque(info.imageView), kShadowImageUnknown).second) {
    probe.shadow_images_pending.store(true, std::memory_order_release);
    probe.any_shadow_view.store(true, std::memory_order_release);
  }
}

// vkUpdateDescriptorSets copies: a set whose binding 19 is copied from a known
// set gets the same shadow-map views.
void ObserveShadowDescriptorCopies(std::uint32_t count, const VkCopyDescriptorSet* copies) {
  if (copies == nullptr) return;
  for (std::uint32_t index = 0u; index < count; ++index) {
    const auto& copy = copies[index];
    if (copy.srcBinding != kShadowTexturesBinding || copy.dstBinding != kShadowTexturesBinding
        || copy.srcSet == VK_NULL_HANDLE || copy.dstSet == VK_NULL_HANDLE) {
      continue;
    }
    for (std::uint32_t element = 0u; element < 2u; ++element) {
      if (element < copy.dstArrayElement || element - copy.dstArrayElement >= copy.descriptorCount) {
        continue;
      }
      const std::uint32_t source_element = copy.srcArrayElement + (element - copy.dstArrayElement);
      if (source_element >= 2u) continue;
      VkDescriptorImageInfo info = {};
      {
        auto& probe = GetPassProbe();
        const std::shared_lock lock(probe.mutex);
        const auto source = probe.shadow_sets.find(ToOpaque(copy.srcSet));
        if (source == probe.shadow_sets.end()
            || source->second.views[source_element] == VK_NULL_HANDLE) {
          continue;
        }
        info.imageView = source->second.views[source_element];
        info.imageLayout = source->second.layouts[source_element];
      }
      RememberShadowTexture(copy.dstSet, element, info);
    }
  }
}

void RememberLightArrayDescriptor(
    VkDescriptorSet set, std::size_t slot, const VkDescriptorBufferInfo& info) {
  if (slot >= kLightArraySizes.size()) return;
  if (set == VK_NULL_HANDLE || info.buffer == VK_NULL_HANDLE) return;
  if (info.range != VK_WHOLE_SIZE && info.range < kLightArraySizes[slot]) return;
  auto& probe = GetPassProbe();
  // Light 0's buffer per set, for the sun's scene zones (all builds, Dec 2 2026 evening, item 5; ReadSunConstants).
  if (slot == 0u && contact::g_enabled.load(std::memory_order_relaxed)) {
    const std::unique_lock lock(probe.mutex);
    if (probe.light0_sets.size() > 8192u) probe.light0_sets.clear();
    probe.light0_sets[ToOpaque(set)] = {info.buffer, info.offset};
    probe.light_buffers.insert(ToOpaque(info.buffer));
    probe.any_light_buffer.store(true, std::memory_order_release);
  }
  // Both arrays for the game's light list (Dec 3 2026: Lamp Shadows, Micro-Shadows).
  if (contact::LightListWanted()) {
    const std::unique_lock lock(probe.mutex);
    if (probe.game_light_sets.size() > 8192u) probe.game_light_sets.clear();
    auto& entry = probe.game_light_sets[ToOpaque(set)];
    entry.arrays[slot] = info.buffer;
    entry.array_offsets[slot] = info.offset;
    probe.light_buffers.insert(ToOpaque(info.buffer));
    probe.any_light_buffer.store(true, std::memory_order_release);
  }
  if (!kContactProbeEnabled) return;
  // Stop tracking once the light log lines are used up (no cost afterwards).
  if (probe.lights_logged.load(std::memory_order_relaxed) >= kContactLightLogs) return;
  const std::unique_lock lock(probe.mutex);
  if (probe.light_sets.size() > 8192u) probe.light_sets.clear();
  auto& entry = probe.light_sets[ToOpaque(set)];
  entry.buffers[slot] = info.buffer;
  entry.offsets[slot] = info.offset;
}

// The cluster cells (slot 0, binding 27) or light indices (slot 1, binding 28) of one set (Dec 3 2026). Plain storage
// buffers only: a dynamic one would need the bind's offset (logged once if seen).
void RememberClusterDescriptor(
    VkDescriptorSet set, std::size_t slot, VkDescriptorType type, const VkDescriptorBufferInfo& info) {
  if (slot >= 2u || set == VK_NULL_HANDLE || info.buffer == VK_NULL_HANDLE) return;
  if (!contact::LightListWanted()) return;
  auto& probe = GetPassProbe();
  if (probe.cluster_logged.fetch_add(1u, std::memory_order_relaxed) < 2u) {
    reshade::log::message(
        reshade::log::level::info,
        std::format("Detroit lights: cluster {} buffer seen (descriptor type {}, offset {}, range {}){}",
                    slot == 0u ? "cells" : "indices", static_cast<int>(type), info.offset,
                    info.range == VK_WHOLE_SIZE ? std::string("whole") : std::to_string(info.range),
                    type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER ? "" : " - not a plain storage buffer: not used")
            .c_str());
  }
  if (type != VK_DESCRIPTOR_TYPE_STORAGE_BUFFER) return;
  const std::unique_lock lock(probe.mutex);
  if (probe.game_light_sets.size() > 8192u) probe.game_light_sets.clear();
  auto& entry = probe.game_light_sets[ToOpaque(set)];
  entry.cluster[slot] = info.buffer;
  entry.cluster_offsets[slot] = info.offset;
  entry.cluster_ranges[slot] = info.range;
  probe.light_buffers.insert(ToOpaque(info.buffer));
  probe.any_light_buffer.store(true, std::memory_order_release);
}

// vkDestroyBuffer (Dec 3 2026 review): when the game destroys a buffer it had bound as a light array or cluster buffer,
// forget every set entry that names it and bump contact::g_light_buffers_generation, so no older Sun copy (snapshots,
// the published sun, the contact pass's held list) binds it again. One hash lookup for any other buffer.
void ForgetLightBuffer(VkBuffer buffer) {
  auto& probe = GetPassProbe();
  if (!probe.any_light_buffer.load(std::memory_order_acquire) || buffer == VK_NULL_HANDLE) return;
  const auto key = ToOpaque(buffer);
  {
    const std::shared_lock lock(probe.mutex);
    if (probe.light_buffers.find(key) == probe.light_buffers.end()) return;
  }
  const std::unique_lock lock(probe.mutex);
  if (probe.light_buffers.erase(key) == 0u) return;
  std::erase_if(probe.game_light_sets, [buffer](const auto& entry) {
    const auto& set = entry.second;
    return set.arrays[0u] == buffer || set.arrays[1u] == buffer || set.cluster[0u] == buffer
           || set.cluster[1u] == buffer;
  });
  std::erase_if(probe.light0_sets, [buffer](const auto& entry) { return entry.second.first == buffer; });
  contact::g_light_buffers_generation.fetch_add(1u, std::memory_order_acq_rel);
}

// ---- The shadow-map guard (Dec 3 2026 review, item 7) -------------------------------------------------------------
// The review: the layer remembers the game's sun shadow-map views (shadow_sets, last_known_shadows, the published sun)
// and the contact pass binds them up to half a second later, but nothing checked whether the game had destroyed them
// meanwhile (a level or settings change): the GPU would read freed memory, the same kind of fault as the Eden Club
// crash. Its fix: listen to ReShade's destroy_resource_view event (an add-on event, not a new Vulkan hook), drop the
// view from shadow_sets, last_known_shadows and the published sun, and check before writing the descriptor. The image
// too: the Vulkan spec (descriptor set updates) says "Descriptors also become poison if the underlying resource or view
// object is destroyed", so ReShade's destroy_resource (the game's vkDestroyImage) counts as well. Built like
// ForgetLightBuffer above: the set entries lose the view and contact::g_shadow_maps_generation is bumped, so every Sun
// copy from before is dropped at the contact pass (contact::ShadowMapsCurrent). Only while contact::g_shadow_guard
// (chosen at start, UseShadowMapGuard).

void LogShadowGuard(PassProbeState& probe, const std::string& text) {
  if (probe.shadow_guard_logged.fetch_add(1u, std::memory_order_relaxed) >= kShadowGuardLogs) return;
  reshade::log::message(reshade::log::level::info, ("Detroit shadow-map guard: " + text).c_str());
}

// Drops these views (the caller holds probe.mutex uniquely): from the followed list, from every set entry and from the
// last known views; then bumps the generation, under the same lock as LookUpShadowTextures reads it with the views, so
// a Sun looked up before this carries the old value. Returns how many set entries held one of them.
std::size_t ForgetShadowMapViewsLocked(PassProbeState& probe, const std::vector<std::uint64_t>& views) {
  if (views.empty()) return 0u;
  const auto named = [&views](VkImageView view) {
    return view != VK_NULL_HANDLE && std::find(views.begin(), views.end(), ToOpaque(view)) != views.end();
  };
  std::size_t entries = 0u;
  for (auto& item : probe.shadow_sets) {
    auto& entry = item.second;
    bool held = false;
    for (std::size_t i = 0u; i < 2u; ++i) {
      if (!named(entry.views[i])) continue;
      entry.views[i] = VK_NULL_HANDLE;
      entry.layouts[i] = VK_IMAGE_LAYOUT_UNDEFINED;
      held = true;
    }
    if (held) ++entries;
  }
  for (std::size_t i = 0u; i < 2u; ++i) {
    if (!named(probe.last_known_shadows.views[i])) continue;
    probe.last_known_shadows.views[i] = VK_NULL_HANDLE;
    probe.last_known_shadows.layouts[i] = VK_IMAGE_LAYOUT_UNDEFINED;
  }
  for (const auto view : views) probe.shadow_view_images.erase(view);
  probe.shadow_images.clear();
  for (const auto& item : probe.shadow_view_images) {
    if (item.second != kShadowImageUnknown && item.second != 0u) probe.shadow_images.insert(item.second);
  }
  contact::g_shadow_maps_generation.fetch_add(1u, std::memory_order_acq_rel);
  return entries;
}

// ReShade's destroy_resource_view: the game's vkDestroyImageView, called before the view goes. One flag test for any
// view until the game has written its shadow maps, then one hash lookup.
void OnShadowGuardDestroyView(reshade::api::device* /*device*/, reshade::api::resource_view view) {
  auto& probe = GetPassProbe();
  if (!probe.any_shadow_view.load(std::memory_order_acquire) || view.handle == 0u) return;
  {
    const std::shared_lock lock(probe.mutex);
    if (probe.shadow_view_images.find(view.handle) == probe.shadow_view_images.end()) return;
  }
  std::size_t entries = 0u;
  {
    const std::unique_lock lock(probe.mutex);
    if (probe.shadow_view_images.find(view.handle) == probe.shadow_view_images.end()) return;
    entries = ForgetShadowMapViewsLocked(probe, std::vector<std::uint64_t>{view.handle});
  }
  LogShadowGuard(probe, std::format("the game destroyed sun shadow-map view 0x{:X} ({} descriptor sets held it); "
                                    "every copy from before is dropped",
                                    view.handle, entries));
}

// ReShade's destroy_resource: the game's vkDestroyImage (and vkDestroyBuffer), called before the object goes. A view
// whose image is gone may not be bound either.
void OnShadowGuardDestroyResource(reshade::api::device* device, reshade::api::resource resource) {
  auto& probe = GetPassProbe();
  if (!probe.any_shadow_view.load(std::memory_order_acquire) || resource.handle == 0u) return;
  if (device != nullptr && probe.shadow_images_pending.load(std::memory_order_acquire)) {
    // The images of newly followed views, asked of ReShade, which keeps each view's image while the view lives (as
    // ssr_capture and ao_capture ask it). Every followed view is alive: the guard is registered before the game makes
    // its device, so it has seen every destroy, and a view's destroy waits for this lock before the view goes. Done at
    // the first destroy event after the view was written, so before any image of it can go.
    const std::unique_lock lock(probe.mutex);
    for (auto& item : probe.shadow_view_images) {
      if (item.second != kShadowImageUnknown) continue;
      item.second = device->get_resource_from_view(reshade::api::resource_view{item.first}).handle;
      if (item.second != 0u) probe.shadow_images.insert(item.second);
    }
    probe.shadow_images_pending.store(false, std::memory_order_release);
  }
  {
    const std::shared_lock lock(probe.mutex);
    if (probe.shadow_images.find(resource.handle) == probe.shadow_images.end()) return;
  }
  std::vector<std::uint64_t> views;
  std::size_t entries = 0u;
  {
    const std::unique_lock lock(probe.mutex);
    for (const auto& item : probe.shadow_view_images) {
      if (item.second == resource.handle) views.push_back(item.first);
    }
    if (views.empty()) return;
    entries = ForgetShadowMapViewsLocked(probe, views);
  }
  LogShadowGuard(probe, std::format("the game destroyed sun shadow-map image 0x{:X} before its view (views {}, {} "
                                    "descriptor sets held them); every copy from before is dropped",
                                    resource.handle, views.size(), entries));
}

// Whether a feature that binds the game's sun shadow maps was on at start ([renodx-preset1]): the contact pass runs for
// Contact Shadows (Lamp Shadows needs it) and Coloured AO Bounce. (Micro-Shadows is never set; GI does not read the
// shadow maps.) Research builds: also whenever the RT device is on, since RT sun shadows can be switched on at any time.
[[nodiscard]] bool ShadowMapGuardWantedAtStartup() {
  const auto on = [](const char* key) {
    float value = 0.f;
    (void)reshade::get_config_value(nullptr, "renodx-preset1", key, value);
    return value >= 0.5f;
  };
  if (on("ContactShadows") || on("AOColorBounce")) return true;
#ifdef DETROIT_RT_POC
  if (rt_poc::EnabledAtStartup()) return true;
#endif
  return false;
}

// Registers the guard's two ReShade events, once, from AttachEarlyHooks: before the game makes its Vulkan device, so
// the guard sees every destroy from before the first view is followed. At start only, as every other add-on event of
// DGI: ReShade's event lists are read by the game's threads without a lock, so they must not change while it runs.
// With every feature above off at start nothing is registered (the release rule: nothing new hooked); one switched on
// later in the session uses the shadow maps as before (unguarded) until the game is restarted.
void UseShadowMapGuard() {
  static std::atomic<bool> registered{false};
  if (registered.load(std::memory_order_acquire) || !ShadowMapGuardWantedAtStartup()) return;
  if (registered.exchange(true, std::memory_order_acq_rel)) return;
  reshade::register_event<reshade::addon_event::destroy_resource_view>(&OnShadowGuardDestroyView);
  reshade::register_event<reshade::addon_event::destroy_resource>(&OnShadowGuardDestroyResource);
  contact::g_shadow_guard.store(true, std::memory_order_release);
  reshade::log::message(reshade::log::level::info,
                        "Detroit shadow-map guard: on (a feature that uses the game's sun shadow maps was on at "
                        "start): a shadow map the game destroys is never bound again");
}

void ObservePassDescriptorWrites(
    std::uint32_t count, const VkWriteDescriptorSet* writes) {
  if (writes == nullptr) return;
  for (std::uint32_t index = 0u; index < count; ++index) {
    const auto& write = writes[index];
    // The cluster buffers (Dec 3 2026); one write may continue from binding 27 into 28 (one buffer each).
    if ((write.dstBinding == kClusterCellsBinding || write.dstBinding == kClusterIndicesBinding)
        && write.dstArrayElement == 0u && write.descriptorCount != 0u && write.pBufferInfo != nullptr
        && (write.descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
            || write.descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC)) {
      const std::size_t first = write.dstBinding == kClusterCellsBinding ? 0u : 1u;
      for (std::size_t slot = first; slot < 2u && slot - first < write.descriptorCount; ++slot) {
        RememberClusterDescriptor(write.dstSet, slot, write.descriptorType, write.pBufferInfo[slot - first]);
      }
      continue;
    }
    if (write.dstBinding == kShadowTexturesBinding && write.pImageInfo != nullptr
        && IsShadowTextureType(write.descriptorType)) {
      for (std::uint32_t element = 0u; element < 2u; ++element) {
        if (element >= write.dstArrayElement
            && element - write.dstArrayElement < write.descriptorCount) {
          RememberShadowTexture(write.dstSet, element,
                                write.pImageInfo[element - write.dstArrayElement]);
        }
      }
      continue;
    }
    if (write.dstArrayElement != 0u || write.descriptorCount == 0u
        || write.pBufferInfo == nullptr || !IsPassConstantsType(write.descriptorType)) {
      continue;
    }
    if (write.dstBinding == kPassConstantsBinding) {
      RememberPassDescriptor(write.dstSet, write.pBufferInfo[0u]);
    } else if (write.dstBinding == kLightArray0Binding) {
      RememberLightArrayDescriptor(write.dstSet, 0u, write.pBufferInfo[0u]);
      // One write may continue into the next binding (each holds one buffer).
      if (write.descriptorCount >= 2u) {
        RememberLightArrayDescriptor(write.dstSet, 1u, write.pBufferInfo[1u]);
      }
    } else if (write.dstBinding == kLightArray1Binding) {
      RememberLightArrayDescriptor(write.dstSet, 1u, write.pBufferInfo[0u]);
    }
  }
}

[[nodiscard]] bool ReadPassRange(
    std::uint64_t device, const PassDescriptor& descriptor, std::uint64_t dynamic_offset,
    std::size_t offset, std::size_t size, float* destination) {
  return renodx::games::detroitbecomehuman::dlss::embedded::ReadPersistentlyMappedBufferRange(
      device,
      ToOpaque(descriptor.buffer),
      descriptor.offset + dynamic_offset + offset,
      size,
      destination);
}

void LogContact(reshade::log::level level, const std::string& message) {
  reshade::log::message(level, ("Detroit contact probe: " + message).c_str());
}

[[nodiscard]] float HalfToFloat(std::uint32_t half) {
  const float sign = (half & 0x8000u) != 0u ? -1.f : 1.f;
  const int exponent = static_cast<int>((half >> 10u) & 0x1Fu);
  const int mantissa = static_cast<int>(half & 0x3FFu);
  if (exponent == 0) return sign * std::ldexp(static_cast<float>(mantissa), -24);
  if (exponent == 31) {
    return mantissa == 0 ? sign * std::numeric_limits<float>::infinity()
                         : std::numeric_limits<float>::quiet_NaN();
  }
  return sign * std::ldexp(static_cast<float>(mantissa + 1024), exponent - 25);
}

struct ProjectedDirection {
  float x = 0.f;  // NDC (clip / w); meaningless when w is ~0
  float y = 0.f;
  float w = 0.f;  // > 0: in front of the camera
};

// Projects a view-space direction (w = 0) with the column-major projection:
// where a light that far away in that direction appears on screen.
[[nodiscard]] ProjectedDirection ProjectDirection(
    const std::array<float, 16u>& p, const float* d) {
  const float cx = p[0u] * d[0u] + p[4u] * d[1u] + p[8u] * d[2u];
  const float cy = p[1u] * d[0u] + p[5u] * d[1u] + p[9u] * d[2u];
  const float cw = p[3u] * d[0u] + p[7u] * d[1u] + p[11u] * d[2u];
  const float inv = std::abs(cw) > 1e-6f ? 1.f / cw : 0.f;
  return {.x = cx * inv, .y = cy * inv, .w = cw};
}

[[nodiscard]] bool ReadLightArray(
    std::uint64_t device, VkBuffer buffer, VkDeviceSize offset, std::size_t size,
    void* destination, bootstrap::MappedBufferReadDetail* detail) {
  bootstrap::MappedBufferReadDiagnostics diagnostics = {};
  const bool read = bootstrap::ReadPersistentlyMappedBufferRange(
      device, ToOpaque(buffer), offset, size, destination, &diagnostics);
  *detail = diagnostics.detail;
  return read;
}

void LogContactSun(
    std::uint64_t device, const PassDescriptor& pass, std::uint64_t dynamic,
    const std::array<float, 16u>& p, std::uint32_t serial, bool set_has_lights,
    std::size_t light_sets) {
  std::array<float, 16u> view = {};
  std::array<float, 8u> sun = {};       // _cSunColor, _vSunDir
  std::array<float, 16u> cascade = {};  // _mCascadeMatrix[0][0], column-major
  std::array<float, 1u> used_bits = {};
  std::array<float, 4u> intensities = {};
  std::array<float, 2u> planes = {};
  if (!ReadPassRange(device, pass, dynamic, kPassView, sizeof(view), view.data())
      || !ReadPassRange(device, pass, dynamic, kPassSunColor, sizeof(sun), sun.data())
      || !ReadPassRange(device, pass, dynamic, kPassCascadeMatrix, sizeof(cascade),
                        cascade.data())
      || !ReadPassRange(device, pass, dynamic, kPassCascadedUsed, sizeof(used_bits),
                        used_bits.data())
      || !ReadPassRange(device, pass, dynamic, kPassIntensities, sizeof(intensities),
                        intensities.data())
      || !ReadPassRange(device, pass, dynamic, kPassNearFarPlane, sizeof(planes),
                        planes.data())) {
    LogContact(reshade::log::level::warning, std::format("sun #{}: S_PASS read failed", serial));
    return;
  }
  std::uint32_t cascaded_used = 0u;
  std::memcpy(&cascaded_used, used_bits.data(), sizeof(cascaded_used));
  float view_error = 0.f;
  for (std::size_t i = 0u; i < view.size(); ++i) {
    view_error = std::max(view_error, std::abs(view[i] - (i % 5u == 0u ? 1.f : 0.f)));
  }
  const float* sun_dir = sun.data() + 4u;
  const float sun_length = std::sqrt(
      sun_dir[0u] * sun_dir[0u] + sun_dir[1u] * sun_dir[1u] + sun_dir[2u] * sun_dir[2u]);
  // The cascade matrix maps view space to shadow-map space; for an orthographic
  // sun its depth row (row 2) is the light's view-space axis (sign unverified).
  std::array<float, 3u> axis = {cascade[2u], cascade[6u], cascade[10u]};
  const float axis_length =
      std::sqrt(axis[0u] * axis[0u] + axis[1u] * axis[1u] + axis[2u] * axis[2u]);
  if (axis_length > 0.f) {
    for (float& value : axis) value /= axis_length;
  }
  const float agreement =
      sun_length > 0.f && axis_length > 0.f
          ? (sun_dir[0u] * axis[0u] + sun_dir[1u] * axis[1u] + sun_dir[2u] * axis[2u])
                / sun_length
          : 0.f;
  const auto sun_ndc = ProjectDirection(p, sun_dir);
  const auto axis_ndc = ProjectDirection(p, axis.data());
  LogContact(
      reshade::log::level::info,
      std::format(
          "sun #{} cascades={} sunDir=({:.3f},{:.3f},{:.3f} w={:.3g} len={:.3f}) "
          "sunColor=({:.3g},{:.3g},{:.3g} a={:.3g}) cascadeAxis=({:.3f},{:.3f},{:.3f} "
          "len={:.3g}) cascadeRow3=({:.3g},{:.3g},{:.3g},{:.3g}) dot(sun,axis)={:.3f} "
          "sunNdc=({:.3f},{:.3f} w={:.3f}) axisNdc=({:.3f},{:.3f} w={:.3f}) "
          "ibl={:.3g} gi={:.3g} aoDirect={:.3g} aoIndirect={:.3g} near={:.4g} far={:.4g} "
          "viewErr={:.3g} setHasLights={} lightSets={}",
          serial, cascaded_used, sun_dir[0u], sun_dir[1u], sun_dir[2u], sun_dir[3u],
          sun_length, sun[0u], sun[1u], sun[2u], sun[3u], axis[0u], axis[1u], axis[2u],
          axis_length, cascade[3u], cascade[7u], cascade[11u], cascade[15u], agreement,
          sun_ndc.x, sun_ndc.y, sun_ndc.w, axis_ndc.x, axis_ndc.y, axis_ndc.w,
          intensities[0u], intensities[1u], intensities[2u], intensities[3u], planes[0u],
          planes[1u], view_error, set_has_lights ? 1 : 0, light_sets));
}

void LogContactLights(
    std::uint64_t device, const LightArrayDescriptors& lights,
    const std::array<float, 16u>& p, std::uint32_t serial) {
  std::vector<std::uint8_t> array0(kLightArraySizes[0u]);
  std::vector<std::uint8_t> array1(kLightArraySizes[1u]);
  bootstrap::MappedBufferReadDetail detail0 = {};
  bootstrap::MappedBufferReadDetail detail1 = {};
  const bool read0 = ReadLightArray(
      device, lights.buffers[0u], lights.offsets[0u], array0.size(), array0.data(), &detail0);
  const bool read1 = ReadLightArray(
      device, lights.buffers[1u], lights.offsets[1u], array1.size(), array1.data(), &detail1);
  if (!read0 || !read1) {
    LogContact(
        reshade::log::level::warning,
        std::format("lights #{}: light arrays not readable on the CPU (array0: {}, array1: {})",
                    serial, bootstrap::MappedBufferReadDetailName(detail0),
                    bootstrap::MappedBufferReadDetailName(detail1)));
    return;
  }
  struct Light {
    std::uint32_t index = 0u;
    std::uint32_t type = 0u;
    std::array<float, 4u> pos = {};
    std::array<float, 4u> dir = {};
    std::array<float, 4u> color = {};  // rgb, intensity
    std::uint32_t flags = 0u;
    std::uint32_t volumetric = 0u;
    float strength = 0.f;  // max(rgb) * intensity
    float distance = 0.f;  // from the camera (view space)
  };
  auto read_light = [&](std::uint32_t index) {
    Light light = {.index = index};
    const std::uint8_t* a = array0.data() + index * kLight0Stride;
    const std::uint8_t* b = array1.data() + index * kLight1Stride;
    std::array<std::uint32_t, 4u> packed = {};
    std::memcpy(light.pos.data(), a + 64u, sizeof(light.pos));
    std::memcpy(light.dir.data(), a + 80u, sizeof(light.dir));
    std::memcpy(&light.type, a + 96u, sizeof(light.type));
    std::memcpy(&light.volumetric, a + 100u, sizeof(light.volumetric));
    std::memcpy(packed.data(), b, sizeof(packed));
    light.color = {HalfToFloat(packed[0u] & 0xFFFFu), HalfToFloat(packed[0u] >> 16u),
                   HalfToFloat(packed[1u] & 0xFFFFu), HalfToFloat(packed[1u] >> 16u)};
    light.flags = packed[3u];
    light.strength =
        std::max({light.color[0u], light.color[1u], light.color[2u]}) * light.color[3u];
    light.distance = std::sqrt(light.pos[0u] * light.pos[0u] + light.pos[1u] * light.pos[1u]
                               + light.pos[2u] * light.pos[2u]);
    return light;
  };

  std::array<std::uint32_t, 6u> counts = {};  // types 0..4, other
  std::uint32_t used = 0u;
  int last_used = -1;
  std::array<Light, 4u> top = {};
  std::array<float, 4u> top_score = {};
  std::size_t top_count = 0u;
  for (std::uint32_t index = 0u; index < kLightCount; ++index) {
    const Light light = read_light(index);
    if (!std::isfinite(light.strength) || light.strength <= 0.f) continue;
    ++used;
    last_used = static_cast<int>(index);
    ++counts[std::min<std::uint32_t>(light.type, 5u)];
    if (index == 0u || light.type < 2u || light.type > 4u) continue;
    // Local lights: rank by brightness at the camera.
    const float score = light.strength / std::max(light.distance * light.distance, 0.25f);
    std::size_t slot = top_count;
    while (slot > 0u && top_score[slot - 1u] < score) --slot;
    if (slot >= top.size()) continue;
    for (std::size_t move = std::min(top_count, top.size() - 1u); move > slot; --move) {
      top[move] = top[move - 1u];
      top_score[move] = top_score[move - 1u];
    }
    top[slot] = light;
    top_score[slot] = score;
    top_count = std::min(top_count + 1u, top.size());
  }

  const Light first = read_light(0u);
  const auto first_ndc = ProjectDirection(p, first.dir.data());
  LogContact(
      reshade::log::level::info,
      std::format(
          "lights #{} used={} lastUsed={} types t0={} t1={} point(2)={} spot(3)={} "
          "proj(4)={} other={} | light0 type={} dir=({:.3f},{:.3f},{:.3f} w={:.3g}) "
          "pos=({:.3g},{:.3g},{:.3g}) rgb=({:.3g},{:.3g},{:.3g}) intensity={:.3g} "
          "flags=0x{:08X} volumetric=0x{:08X} dirNdc=({:.3f},{:.3f} w={:.3f})",
          serial, used, last_used, counts[0u], counts[1u], counts[2u], counts[3u], counts[4u],
          counts[5u], first.type, first.dir[0u], first.dir[1u], first.dir[2u], first.dir[3u],
          first.pos[0u], first.pos[1u], first.pos[2u], first.color[0u], first.color[1u],
          first.color[2u], first.color[3u], first.flags, first.volumetric, first_ndc.x,
          first_ndc.y, first_ndc.w));
  if (top_count == 0u) return;
  std::string nearby;
  for (std::size_t i = 0u; i < top_count; ++i) {
    const auto& light = top[i];
    nearby += std::format(
        " [#{} type={} dist={:.3g} strength={:.3g} pos=({:.3g},{:.3g},{:.3g})]", light.index,
        light.type, light.distance, light.strength, light.pos[0u], light.pos[1u],
        light.pos[2u]);
  }
  LogContact(reshade::log::level::info,
             std::format("lights #{} brightest local lights at the camera:{}", serial, nearby));
}

// The game's shadow-map views for the lit materials' set 1 (0 = not found),
// and a capped log line whenever they change.
void LookUpShadowTextures(VkDescriptorSet set, contact::Sun* sun) {
  auto& probe = GetPassProbe();
  ShadowTextureDescriptors found = {};
  bool known = false;
  bool fallback = false;
  bool changed = false;
  std::size_t tracked = 0u;
  std::uint32_t generation = 0u;
  {
    const std::unique_lock lock(probe.mutex);
    // The views' generation (Dec 3 2026 review, item 7; see ForgetShadowMapViewsLocked), read under the same lock as
    // the views: a destroy after this bumps it, and the contact pass then drops these views.
    generation = contact::g_shadow_maps_generation.load(std::memory_order_acquire);
    tracked = probe.shadow_sets.size();
    bool seen_without_maps = false;
    if (set != VK_NULL_HANDLE) {
      const auto entry = probe.shadow_sets.find(ToOpaque(set));
      if (entry != probe.shadow_sets.end() && entry->second.views[0u] != VK_NULL_HANDLE) {
        entry->second.used = true;
        found = entry->second;
        known = true;
        probe.last_known_shadows = found;
      } else if (entry != probe.shadow_sets.end()) {
        // Eden Club crash (Dec 5 2026): the game's set this frame has no shadow maps, so the game may destroy the old
        // ones while this frame runs. Never fall back to them then (only for a set never seen being written).
        seen_without_maps = true;
      }
    }
    if (!known && !seen_without_maps && probe.last_known_shadows.views[0u] != VK_NULL_HANDLE) {
      found = probe.last_known_shadows;
      fallback = true;
    }
    // Logged when the views change (not the set: the threads' sets alternate).
    const std::array<std::uint64_t, 3u> key = {
        (known || fallback) ? 1u : 0u, ToOpaque(found.views[0u]), ToOpaque(found.views[1u])};
    if (key != probe.last_shadow_logged) {
      probe.last_shadow_logged = key;
      changed = true;
    }
  }
  if (fallback
      && probe.shadow_fallback_logged.fetch_add(1u, std::memory_order_relaxed) < 3u) {
    LogContact(reshade::log::level::info,
               std::format("shadow maps: set1=0x{:X} has no known shadow maps; using the last "
                           "known ones (cascades view=0x{:X})",
                           ToOpaque(set), ToOpaque(found.views[0u])));
  }
  for (std::size_t i = 0u; i < 2u; ++i) {
    sun->shadow_views[i] = ToOpaque(found.views[i]);
    sun->shadow_layouts[i] = static_cast<std::uint32_t>(found.layouts[i]);
  }
  sun->shadow_generation = generation;
  // A feature that uses the shadow maps was switched on after the start, so the guard is not running (Dec 3 2026
  // review, item 7; UseShadowMapGuard): said once, so a test log shows it.
  if (found.views[0u] != VK_NULL_HANDLE && !contact::g_shadow_guard.load(std::memory_order_relaxed)) {
    static std::atomic<bool> unguarded_logged{false};
    if (!unguarded_logged.exchange(true, std::memory_order_relaxed)) {
      reshade::log::message(reshade::log::level::info,
                            "Detroit shadow-map guard: off this session (no feature that uses the game's sun shadow "
                            "maps was on at start); they are used as before until the game is restarted");
    }
  }
  if (changed && probe.shadow_logged.fetch_add(1u, std::memory_order_relaxed) < kShadowLogs) {
    LogContact(
        reshade::log::level::info,
        std::format(
            "shadow maps: set1=0x{:X} known={} cascades view=0x{:X} layout={} "
            "static view=0x{:X} layout={} constants={} splits=({:.3g},{:.3g},{:.3g},{:.3g},"
            "{:.3g},{:.3g},{:.3g},{:.3g}) staticFadeStart={:.3g} staticOn={} "
            "cascade0Row3=({:.3g},{:.3g},{:.3g},{:.3g}) tracked sets={}",
            ToOpaque(set), known ? 1 : 0, sun->shadow_views[0u], sun->shadow_layouts[0u],
            sun->shadow_views[1u], sun->shadow_layouts[1u], sun->shadow_constants ? 1 : 0,
            sun->cascade_splits[0u], sun->cascade_splits[1u], sun->cascade_splits[2u],
            sun->cascade_splits[3u], sun->cascade_splits[4u], sun->cascade_splits[5u],
            sun->cascade_splits[6u], sun->cascade_splits[7u], sun->static_fade_start,
            sun->static_enabled ? 1 : 0, sun->cascade_matrices[0][3u],
            sun->cascade_matrices[0][7u], sun->cascade_matrices[0][11u],
            sun->cascade_matrices[0][15u], tracked));
  }
}

// Publishes the sun for the contact-shadow pass (adapter_runtime.cpp) from
// every main-camera capture while contact shadows are on: the depth row of
// the first sun cascade, which points at the sun (confirmed in game with the
// probe below), whether the game uses sun shadows in this view at all, and
// the game's sun shadow maps (matrices, cascade splits, image views).
// The sun's constants of one S_PASS (direction, active, cascade and static matrices, splits): no image views.
// False = unreadable. Shared by PublishContactSun and the camera snapshots (Dec 2 2026 release test).
bool ReadSunConstants(std::uint64_t device, const PassDescriptor& pass, std::uint64_t dynamic, contact::Sun* out) {
  contact::Sun& sun = *out;
  std::array<float, 1u> used_bits = {};
  // _mCascadeMatrix[eye 0][0..7] are contiguous (stride 64), column-major.
  if (!ReadPassRange(device, pass, dynamic, kPassCascadeMatrix, sizeof(sun.cascade_matrices),
                     &sun.cascade_matrices[0][0])
      || !ReadPassRange(device, pass, dynamic, kPassCascadedUsed, sizeof(used_bits),
                        used_bits.data())) {
    return false;
  }
  std::uint32_t cascaded_used = 0u;
  std::memcpy(&cascaded_used, used_bits.data(), sizeof(cascaded_used));
  const float* cascade = sun.cascade_matrices[0];
  const float x = cascade[2u];
  const float y = cascade[6u];
  const float z = cascade[10u];
  const float length = std::sqrt(x * x + y * y + z * z);
  sun.active = cascaded_used != 0u && std::isfinite(length) && length > 1e-12f;
  if (sun.active) {
    sun.direction[0] = x / length;
    sun.direction[1] = y / length;
    sun.direction[2] = z / length;
    std::array<float, 4u> attenuation = {};
    std::array<float, 4u> blur_radius = {};
    std::array<float, 32u> params = {};
    sun.shadow_constants =
        ReadPassRange(device, pass, dynamic, kPassStaticShadowMatrix, sizeof(sun.static_matrix),
                      sun.static_matrix)
        && ReadPassRange(device, pass, dynamic, kPassCascadeAttenuation, sizeof(attenuation),
                         attenuation.data())
        && ReadPassRange(device, pass, dynamic, kPassStaticBlurRadius, sizeof(blur_radius),
                         blur_radius.data())
        && ReadPassRange(device, pass, dynamic, kPassCascadeParams, sizeof(params),
                         params.data());
    if (sun.shadow_constants) {
      for (std::size_t k = 0u; k < 8u; ++k) sun.cascade_splits[k] = params[k * 4u];
      sun.static_fade_start = attenuation[1u];
      sun.static_enabled = blur_radius[0u] != -1.f;
    }
    // The sun's scene zones (Dec 2 2026 evening, item 5): light 0 of the same set (S_LIGHT0 stride 112: _uiType at
    // 96, _uiVolumetricData 100, _uiSceneZoneBits 104). The light arrays are device-local (NEXT-AGENT-PROMPT-7: not
    // readable on the CPU), so the contact pass binds this range and reads it on the GPU (type check there too).
    if (pass.light0 != VK_NULL_HANDLE) {
      sun.light0_buffer = ToOpaque(pass.light0);
      sun.light0_offset = pass.light0_offset;
      sun.light0_known = true;
    }
  }
  // The generation these buffers belong to (Dec 3 2026 review; see ForgetLightBuffer): read at the set lookup.
  sun.lights_generation = pass.lights_generation;
  // The game's light list (Dec 3 2026: Lamp Shadows, Micro-Shadows), with or without the sun: the set's light arrays and
  // cluster buffers (read on the GPU) and the S_PASS cluster constants.
  if (pass.lights.Complete() && contact::LightListWanted()) {
    std::array<float, 16u> cluster_matrix = {};
    std::array<float, 4u> dims_words = {};
    std::array<float, 8u> factors = {};
    if (ReadPassRange(device, pass, dynamic, kPassClusterProjMatrix, sizeof(cluster_matrix), cluster_matrix.data())
        && ReadPassRange(device, pass, dynamic, kPassClusterDims, sizeof(dims_words), dims_words.data())
        && ReadPassRange(device, pass, dynamic, kPassClusterFactors, sizeof(factors), factors.data())) {
      std::array<std::uint32_t, 4u> dims = {};
      std::memcpy(dims.data(), dims_words.data(), sizeof(dims));
      bool finite = std::isfinite(factors[1u]) && std::isfinite(factors[5u]) && factors[5u] > 0.f;
      for (const float value : cluster_matrix) finite = finite && std::isfinite(value);
      if (finite && dims[0u] != 0u && dims[1u] != 0u && dims[2u] != 0u && dims[0u] <= 4096u && dims[1u] <= 4096u
          && dims[2u] <= 4096u && dims[3u] == dims[0u] * dims[1u]) {
        std::copy(cluster_matrix.begin(), cluster_matrix.end(), sun.cluster_matrix);
        std::copy(dims.begin(), dims.end(), sun.cluster_dims);
        sun.cluster_params[0] = factors[5u];  // _fInvNearP
        sun.cluster_params[1] = factors[1u];  // _fRcpLogZSliceGeomFactor
        for (std::size_t i = 0u; i < 2u; ++i) {
          sun.light_buffers[i] = ToOpaque(pass.lights.arrays[i]);
          sun.light_offsets[i] = pass.lights.array_offsets[i];
          sun.cluster_buffers[i] = ToOpaque(pass.lights.cluster[i]);
          sun.cluster_offsets[i] = pass.lights.cluster_offsets[i];
          sun.cluster_ranges[i] = pass.lights.cluster_ranges[i];
        }
        sun.lights_known = true;
      }
    }
  }
  return true;
}

void PublishContactSun(
    std::uint64_t device, const PassDescriptor& pass, std::uint64_t dynamic,
    std::uint64_t now, VkDescriptorSet shadow_set, const std::array<float, 16u>& projection) {
  // (Dec 3 2026: also for Lamp Shadows, Micro-Shadows and Coloured AO Bounce, which run in the contact pass.)
#ifdef DETROIT_RT_POC
  // RT sun shadows (research builds, Dec 2) need the same sun with the contact shadows off.
  if (!contact::g_enabled.load(std::memory_order_relaxed) && !rt_poc::ShadowsEnabled() && !contact::ExtrasWanted()) {
    return;
  }
#else
  if (!contact::g_enabled.load(std::memory_order_relaxed) && !contact::ExtrasWanted()) return;
#endif
  contact::Sun sun = {};
  if (!ReadSunConstants(device, pass, dynamic, &sun)) return;
  if (sun.active) {
    LookUpShadowTextures(shadow_set, &sun);
    // The capture's own camera (_mView), so the contact pass can move the sun into the frame's camera when this
    // capture came from another view (Dec 2 2026 code review, all builds since the merge; contact_state.hpp
    // FrameCameraSun).
    sun.capture_view_known =
        ReadPassRange(device, pass, dynamic, kPassView, sizeof(sun.capture_view), sun.capture_view);
    if (sun.capture_view_known) {
      for (const float value : sun.capture_view) sun.capture_view_known &= std::isfinite(value);
    }
    // And its projection's scale (p00, p11): a second view with the same camera but another field of view has its
    // own cascade fit (Dec 2 2026 release test: Sun Visibility flickered; fov 27.87 / 24.37 deg 4 ms apart).
    sun.capture_projection[0] = projection[0u];
    sun.capture_projection[1] = projection[5u];
  }
  contact::PublishSun(sun, now);
}

// Material probe (read-only, log only): the main camera's S_PASS settings that shape
// skin, eyes and highlights, to see what the game uses before any of them is changed:
// skin scattering on/off and width, the skin shadow offsets and skin Fresnel values, the
// specular anti-aliasing ("NDF filtering": widens highlights where normals vary inside a
// pixel) for materials and eyes, the eye roughness bias, the direct-specular clamp, and
// how much AO darkens direct / indirect light. Logged at start and whenever one of them
// changes (at most every 2 s, capped per session). Offsets from the reflected SPIR-V of
// the game's motion-vector pass 0xBB013DE1 (S_PASS struct; spvnames.py --structs).
// Lines start with "Detroit material probe".
constexpr bool kMaterialProbeEnabled = false;  // off for release (Nov 30): diagnostic only
constexpr std::uint32_t kMaterialProbeLogs = 30u;
constexpr std::uint64_t kMaterialProbeIntervalMs = 2000u;  // after a log line
constexpr std::uint64_t kMaterialProbeCheckMs = 500u;      // between checks
constexpr std::size_t kPassSkinLightSetup = 3520u;  // _LightSetup._vfSkinUVParamsAndNormalBias ..
constexpr std::size_t kPassMaterialFlags = 3904u;   // _fIBLIntensity .. _fTAADropsSharpness
constexpr std::size_t kPassSpecularFilter = 4000u;  // _fAARotation .. _fZero
constexpr std::size_t kPassEyeRoughnessBias = 4088u;

void LogMaterialConstants(
    std::uint64_t device, const PassDescriptor& pass, std::uint64_t dynamic, std::uint64_t now) {
  if (!kMaterialProbeEnabled) return;
  static std::atomic_uint32_t logged = 0u;
  static std::atomic_uint64_t next_ms = 0u;
  static std::mutex mutex;
  static std::array<float, 20u> last = {};
  static bool have_last = false;
  if (logged.load(std::memory_order_relaxed) >= kMaterialProbeLogs) return;
  std::uint64_t next = next_ms.load(std::memory_order_relaxed);
  if (now < next) return;
  // One check per interval across all recording threads.
  if (!next_ms.compare_exchange_strong(next, now + kMaterialProbeCheckMs,
                                       std::memory_order_relaxed)) {
    return;
  }
  std::array<float, 16u> skin = {};      // 3520..3583
  std::array<float, 14u> flags = {};     // 3904..3959
  std::array<float, 10u> specular = {};  // 4000..4039
  std::array<float, 1u> eye = {};        // 4088
  if (!ReadPassRange(device, pass, dynamic, kPassSkinLightSetup, sizeof(skin), skin.data())
      || !ReadPassRange(device, pass, dynamic, kPassMaterialFlags, sizeof(flags), flags.data())
      || !ReadPassRange(device, pass, dynamic, kPassSpecularFilter, sizeof(specular),
                        specular.data())
      || !ReadPassRange(device, pass, dynamic, kPassEyeRoughnessBias, sizeof(eye), eye.data())) {
    return;
  }
  const auto as_int = [](float value) {
    std::int32_t result = 0;
    std::memcpy(&result, &value, sizeof(result));
    return result;
  };
  // What counts as a change (exposure, near/far and the like move all the time).
  const std::array<float, 20u> watched = {
      skin[0u], skin[1u], skin[2u], skin[3u], skin[8u], skin[9u], skin[10u], skin[11u],
      skin[13u], flags[2u], flags[3u], static_cast<float>(as_int(flags[8u])),
      static_cast<float>(as_int(flags[9u])), specular[1u], specular[4u], specular[5u],
      specular[6u], specular[7u], specular[8u], eye[0u]};
  {
    const std::lock_guard lock(mutex);
    bool changed = !have_last;
    for (std::size_t index = 0u; index < watched.size() && !changed; ++index) {
      const float a = watched[index];
      const float b = last[index];
      changed = !(std::abs(a - b) <= 1e-4f * std::max(1.f, std::abs(a)));
    }
    if (!changed) return;
    last = watched;
    have_last = true;
  }
  next_ms.store(now + kMaterialProbeIntervalMs, std::memory_order_relaxed);
  logged.fetch_add(1u, std::memory_order_relaxed);
  reshade::log::message(
      reshade::log::level::info,
      std::format(
          "Detroit material probe: skinSSS={} hairPrepass={} SSSWidth={:.4g} "
          "skinUVParamsNormalBias=({:.4g},{:.4g},{:.4g},{:.4g}) skinF0F90=({:.4g},{:.4g},{:.4g},{:.4g}) "
          "offsetBias={:.4g} | NDF variance={:.4g} threshold={:.4g} eye variance={:.4g} "
          "threshold={:.4g} surfaceGradientFiltering={:.4g} eyeRoughnessBias={:.4g} "
          "clampDirectSpecular={:.4g} AArotation={:.4g} | AO direct={:.3g} indirect={:.3g} "
          "IBL={:.3g} GI={:.3g} emissive={:.3g} TAAdropsSharpness={:.3g} localExposure={:.3g}",
          as_int(flags[8u]), as_int(flags[9u]), skin[13u], skin[0u], skin[1u], skin[2u],
          skin[3u], skin[8u], skin[9u], skin[10u], skin[11u], skin[14u], specular[4u],
          specular[5u], specular[6u], specular[7u], specular[8u], eye[0u], specular[1u],
          specular[0u], flags[2u], flags[3u], flags[0u], flags[1u], flags[7u], flags[13u],
          flags[10u])
          .c_str());
}

// Called for each accepted main-camera S_PASS capture (at most every 2 ms).
void ProbeContactShadowInputs(
    std::uint64_t device, VkDescriptorSet set, const PassDescriptor& pass,
    std::uint64_t dynamic, const std::array<float, 16u>& p, std::uint64_t now,
    VkDescriptorSet shadow_set) {
  LogMaterialConstants(device, pass, dynamic, now);
  PublishContactSun(device, pass, dynamic, now, shadow_set, p);
  if (!kContactProbeEnabled) return;
  auto& probe = GetPassProbe();
  const bool sun_due =
      now >= probe.next_sun_ms.load(std::memory_order_relaxed)
      && probe.sun_logged.load(std::memory_order_relaxed) < kContactSunLogs;
  const bool lights_due =
      now >= probe.next_lights_ms.load(std::memory_order_relaxed)
      && probe.lights_logged.load(std::memory_order_relaxed) < kContactLightLogs;
  if (!sun_due && !lights_due) return;

  std::optional<LightArrayDescriptors> lights;
  std::size_t light_sets = 0u;
  {
    const std::shared_lock lock(probe.mutex);
    light_sets = probe.light_sets.size();
    const auto entry = probe.light_sets.find(ToOpaque(set));
    if (entry != probe.light_sets.end() && entry->second.buffers[0u] != VK_NULL_HANDLE
        && entry->second.buffers[1u] != VK_NULL_HANDLE) {
      lights = entry->second;
    }
  }

  if (sun_due) {
    std::uint64_t next = probe.next_sun_ms.load(std::memory_order_relaxed);
    if (now >= next
        && probe.next_sun_ms.compare_exchange_strong(
            next, now + kContactSunIntervalMs, std::memory_order_relaxed)) {
      LogContactSun(device, pass, dynamic, p,
                    probe.sun_logged.fetch_add(1u, std::memory_order_relaxed),
                    lights.has_value(), light_sets);
    }
  }
  // Sets without light arrays (unlit draws) just wait for the next lit one.
  if (lights_due && lights.has_value()) {
    std::uint64_t next = probe.next_lights_ms.load(std::memory_order_relaxed);
    if (now >= next
        && probe.next_lights_ms.compare_exchange_strong(
            next, now + kContactLightsIntervalMs, std::memory_order_relaxed)) {
      LogContactLights(device, *lights, p,
                       probe.lights_logged.fetch_add(1u, std::memory_order_relaxed));
    }
  }
}

#ifdef DETROIT_UPSCALER_FSR
// ---------------------------------------------------------------------------
// Frame generation, step 4d: the game's camera matrices, for Streamline (NVIDIA DLSS) and
// the camera position and axes for AMD FSR frame generation. The main camera's S_PASS is looked for at most every 250 us (ProbeCameraSnapshot; the
// SSGI capture's 2 ms missed about 60% of frames in the first test), and each one found
// keeps a snapshot of that frame's camera: view, inverse view, the previous frame's
// view-projection, view and inverse view, and the jitter of its jittered projection. S_PASS
// is read on the game's worker threads while the TAA is recorded on another, so the TAA
// frame (RecordFrameGenerationPrepare) takes the newest snapshot whose jitter matches its
// own (the jitter changes every frame), whose view is the render size, and that was taken
// during the last two TAA frames (the jitter pattern repeats, so an older snapshot can
// match a frame it doesn't belong to). Of those, one whose previous view is the last
// matched frame's view is preferred (the frame chain). Which signs S_PASS's jitter has
// against the TAA's is learnt from the first frames (the first test: the same signs). With
// no match, Streamline gets identity camera motion as before and AMD the last camera it got.
// Only with frame generation chosen (AMD FSR or NVIDIA DLSS); nothing runs otherwise.
// ---------------------------------------------------------------------------
constexpr std::size_t kPassViewProj = 64u;              // _mViewProj, eye 0 (unjittered)
constexpr std::size_t kPassInvView = 192u;              // _mInvView, eye 0
constexpr std::size_t kPassPrevViewProj = 704u;         // _mPreviousFrameMatrices[0]._mViewProj
constexpr std::size_t kPassPrevView = 768u;             // _mPreviousFrameMatrices[0]._mView
constexpr std::size_t kPassPrevInvView = 832u;          // _mPreviousFrameMatrices[0]._mInvView
constexpr std::size_t kPassJitteredProjection = 1280u;  // _mJitteredProjection[0]
constexpr std::size_t kPassCameraPosition = 1696u;      // _vWorldSpaceCameraPosition[0]
constexpr std::size_t kPassCameraBytes = kPassCameraPosition + 16u;  // read in one go from 0
#ifdef DETROIT_RT_POC
// RT builds (Dec 4 2026): 32. The game's S_PASS views give about 4 new snapshots per frame (the main camera, other
// views of the same size, the main one again between them: 900-970 per 10 s at 22 fps), so 8 held about two frames.
// At the author's glass wall the frame's own camera was sometimes gone before its SSR pass, and the RT world took another
// still view's camera (46 m away) for that frame. The readers scan the ring newest first, so more entries only add
// older candidates.
constexpr std::size_t kCameraSnapshotCount = 32u;
#else
constexpr std::size_t kCameraSnapshotCount = 8u;
#endif
constexpr std::uint64_t kCameraSnapshotMaxAgeMs = 250u;
constexpr std::uint64_t kCameraProbeIntervalUs = 250u;
constexpr float kCameraJitterTolerance = 0.01f;  // render pixels
constexpr std::uint32_t kCameraSignFrames = 16u;  // TAA frames per round of sign voting
constexpr std::uint64_t kCameraWindowMs = 10000u;

struct CameraSnapshot {
  std::uint64_t ms = 0u;   // last seen; 0 = empty
  std::uint64_t seq = 0u;  // CameraSnapshots::lookups when last seen
  // Capture order (CameraSnapshots::captures; Dec 4 2026 night, RT builds' other-view check): when this camera was
  // first kept and last seen again (a refresh of the newest entry moves only the second).
  std::uint64_t first_order = 0u;
  std::uint64_t last_order = 0u;
  float width = 0.f;       // the main view's target (the render size)
  float height = 0.f;
  // _mJitteredProjection[0] p8 * width / 2 and p9 * height / 2: render pixels, S_PASS's signs.
  float jitter_x = 0.f;
  float jitter_y = 0.f;
  fg_streamline::CameraMatrices matrices;
  // For the checks only.
  std::array<float, 16u> view_proj = {};
  std::array<float, 4u> world_position = {};
  // This frame's sun constants from the same S_PASS (Dec 2 2026 release test: the contact pass used the last
  // "main camera" capture, which misses most frames and is sometimes another view; the shadow cascades move with the
  // camera, so only this frame's own matrices fit the shadow map drawn this frame). No image views here.
  bool sun_valid = false;
  contact::Sun sun = {};
};

struct CameraSnapshots {
  std::mutex mutex;
  std::array<CameraSnapshot, kCameraSnapshotCount> ring = {};
  std::size_t newest = 0u;
  std::uint64_t lookups = 0u;  // TAA frames that asked for a camera
  std::uint64_t captures = 0u;  // snapshots captured (kept or refreshed): CameraSnapshot's order
  // The view of the last matched frame and its lookup number: the next frame's snapshot
  // should have it as its previous view (the frame chain).
  std::array<float, 16u> last_view = {};
  std::uint64_t last_view_lookup = 0u;  // 0 = none
  // The jitter's signs (bit 0: x flipped, bit 1: y flipped); -1 until learnt.
  int signs = -1;
  std::array<std::uint32_t, 4u> sign_votes = {};
  std::uint32_t sign_frames = 0u;
  std::uint32_t sign_rounds_logged = 0u;
  std::uint32_t checks_logged = 0u;
  // The 10 s window (TAA frames asked for a camera).
  std::uint64_t window_start_ms = 0u;
  std::uint32_t frames = 0u;
  std::uint32_t matched = 0u;
  std::array<std::uint32_t, 4u> matched_age = {};  // 0 = the newest snapshot, 3 = 3 or more older
  std::uint32_t no_snapshot = 0u;
  std::uint32_t no_match = 0u;
  std::uint32_t old_skipped = 0u;  // no match, but an older snapshot had the same jitter
  std::uint32_t learning = 0u;
  std::uint32_t pushed = 0u;  // new snapshots kept
  std::uint32_t pushed_unjittered = 0u;  // of which without jitter (never match a TAA frame)
  std::uint32_t chain_ok = 0u;      // matched, and its previous view is the last frame's view
  std::uint32_t chain_broken = 0u;  // matched after a matched frame, but the chain didn't hold
  std::uint32_t chain_choices = 0u;  // the chain picked another snapshot than the newest match
};

// True when `previous_view` (a snapshot's previous-frame view) is `view` (the last frame's).
bool SameCameraView(const std::array<float, 16u>& previous_view, const std::array<float, 16u>& view) {
  for (std::size_t i = 0u; i < 16u; ++i) {
    if (std::abs(previous_view[i] - view[i]) > 1e-5f + 1e-5f * std::abs(view[i])) return false;
  }
  return true;
}

CameraSnapshots& GetCameraSnapshots() {
  static CameraSnapshots snapshots;
  return snapshots;
}

// With either frame generation method: NVIDIA's gets the matrices, AMD's the camera position
// and axes (fg_swapchain.cpp). Also while the reflection cache is on: it is anchored to the
// game's exact camera (GameCameraForSsrFrame). Nothing runs with both off.
bool CameraSnapshotsWanted() {
  const int choice = FrameGenerationChoiceAtStartup();
#ifdef DETROIT_RT_POC
  // Research builds: the RT reflection pass's colour memory is anchored to the game's camera too.
  if (rt_poc::ReflectionsWanted()) return true;
#endif
  // Also while DGI's GI or contact shadows run (Dec 2 2026 merge): they take this frame's camera from the matched
  // snapshot (BridgeEvaluate, contact::t_frame_camera), not from the last "main camera" capture, which is sometimes
  // another view of the same size.
  // And while the AO Temporal Filter runs (Dec 2 2026 evening): its camera step comes from them (AoCameraStep).
  return choice == 1 || choice == 2  // kFrameGenerationAmd, kFrameGenerationNvidia
         || renodx::games::detroitbecomehuman::dlss::sssr::g_cache_enabled.load(std::memory_order_relaxed)
         || ssgi::g_enabled.load(std::memory_order_relaxed) || contact::g_enabled.load(std::memory_order_relaxed)
         || contact::ExtrasWanted()  // Dec 3 2026: the contact pass's lamp / AO extras (this frame's light list)
         || (renodx::games::detroitbecomehuman::dlss::xegtao::g_history.load(std::memory_order_relaxed)
             && renodx::games::detroitbecomehuman::dlss::xegtao::g_enabled.load(std::memory_order_relaxed));
}

// One read cadence for both camera readers: ProbeCameraSnapshot skips the 250 us after any
// capture, including ProbePassConstants' (GI, contact shadows), so one frame's camera is not
// read twice.
std::atomic<std::uint64_t> g_camera_next_probe_us{0u};

std::uint64_t SteadyNowUs() {
  return static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch())
          .count());
}

// From ProbePassConstants, for an accepted main-camera capture (`projection` is its
// _mNoJitterProjection[0]; `width` x `height` its target).
void CaptureCameraSnapshot(
    std::uint64_t device, const PassDescriptor& pass, std::uint64_t dynamic,
    const std::array<float, 16u>& projection, float width, float height, std::uint64_t now) {
  std::array<float, kPassCameraBytes / 4u> words = {};
  if (!ReadPassRange(device, pass, dynamic, 0u, sizeof(words), words.data())) return;
  g_camera_next_probe_us.store(SteadyNowUs() + kCameraProbeIntervalUs, std::memory_order_relaxed);
  // Only the fields used must be finite (eye 1's are not).
  for (const std::size_t offset : {kPassViewProj, kPassView, kPassInvView, kPassPrevViewProj, kPassPrevView,
                                   kPassPrevInvView, kPassJitteredProjection}) {
    for (std::size_t i = 0u; i < 16u; ++i) {
      if (!std::isfinite(words[offset / 4u + i])) return;
    }
  }
  for (std::size_t i = 0u; i < 4u; ++i) {
    if (!std::isfinite(words[kPassCameraPosition / 4u + i])) return;
  }
  const auto matrix_at = [&words](std::size_t offset) {
    std::array<float, 16u> matrix = {};
    std::memcpy(matrix.data(), words.data() + offset / 4u, sizeof(matrix));
    return matrix;
  };
  CameraSnapshot snapshot;
  snapshot.ms = now;
  snapshot.width = width;
  snapshot.height = height;
  const auto jittered = matrix_at(kPassJitteredProjection);
  snapshot.jitter_x = jittered[8u] * width * 0.5f;
  snapshot.jitter_y = jittered[9u] * height * 0.5f;
  auto& matrices = snapshot.matrices;
  matrices.valid = true;
  matrices.projection = projection;
  matrices.view = matrix_at(kPassView);
  matrices.inv_view = matrix_at(kPassInvView);
  matrices.prev_view_proj = matrix_at(kPassPrevViewProj);
  matrices.prev_view = matrix_at(kPassPrevView);
  matrices.prev_inv_view = matrix_at(kPassPrevInvView);
  snapshot.view_proj = matrix_at(kPassViewProj);
  std::memcpy(snapshot.world_position.data(), words.data() + kPassCameraPosition / 4u,
              sizeof(snapshot.world_position));
  // The sun (contact shadows, RT sun shadows): only while they run.
  // (Dec 3 2026: and the game's light list for Lamp Shadows / Micro-Shadows.)
#ifdef DETROIT_RT_POC
  const bool sun_wanted =
      contact::g_enabled.load(std::memory_order_relaxed) || rt_poc::ShadowsEnabled() || contact::ExtrasWanted();
#else
  const bool sun_wanted = contact::g_enabled.load(std::memory_order_relaxed) || contact::ExtrasWanted();
#endif
  if (sun_wanted && ReadSunConstants(device, pass, dynamic, &snapshot.sun)) {
    snapshot.sun_valid = true;
    std::copy(matrices.view.begin(), matrices.view.end(), snapshot.sun.capture_view);
    snapshot.sun.capture_view_known = true;
    snapshot.sun.capture_projection[0] = projection[0u];
    snapshot.sun.capture_projection[1] = projection[5u];
  }

  auto& snapshots = GetCameraSnapshots();
  const std::lock_guard lock(snapshots.mutex);
  // The same frame's camera again (several draws per frame): only refresh its time.
  auto& newest = snapshots.ring[snapshots.newest];
  if (newest.ms != 0u && newest.width == snapshot.width && newest.height == snapshot.height
      && newest.jitter_x == snapshot.jitter_x && newest.jitter_y == snapshot.jitter_y
      && newest.matrices.view == matrices.view && newest.matrices.prev_view_proj == matrices.prev_view_proj
      && newest.matrices.projection == matrices.projection) {
    newest.ms = now;
    newest.seq = snapshots.lookups;
    newest.last_order = ++snapshots.captures;
    // The game's light list (Dec 3 2026): the frame's first capture is usually its depth pass, whose set 2 has no
    // light arrays or cluster buffers (test: the list known on 1 frame in 7); a later lit draw of the same frame adds
    // them here.
    if (snapshot.sun_valid && snapshot.sun.lights_known && !(newest.sun_valid && newest.sun.lights_known)) {
      if (!newest.sun_valid) {
        newest.sun = snapshot.sun;
        newest.sun_valid = true;
      } else {
        auto& sun = newest.sun;
        const auto& add = snapshot.sun;
        sun.lights_known = true;
        std::copy(std::begin(add.light_buffers), std::end(add.light_buffers), sun.light_buffers);
        std::copy(std::begin(add.light_offsets), std::end(add.light_offsets), sun.light_offsets);
        std::copy(std::begin(add.cluster_buffers), std::end(add.cluster_buffers), sun.cluster_buffers);
        std::copy(std::begin(add.cluster_offsets), std::end(add.cluster_offsets), sun.cluster_offsets);
        std::copy(std::begin(add.cluster_ranges), std::end(add.cluster_ranges), sun.cluster_ranges);
        std::copy(std::begin(add.cluster_matrix), std::end(add.cluster_matrix), sun.cluster_matrix);
        std::copy(std::begin(add.cluster_dims), std::end(add.cluster_dims), sun.cluster_dims);
        std::copy(std::begin(add.cluster_params), std::end(add.cluster_params), sun.cluster_params);
        // (A buffer destroyed between the two reads: the older generation, so neither is bound.)
        sun.lights_generation = std::min(sun.lights_generation, add.lights_generation);
      }
    }
    return;
  }
  snapshot.seq = snapshots.lookups;
  snapshot.first_order = ++snapshots.captures;
  snapshot.last_order = snapshot.first_order;
  snapshots.newest = (snapshots.newest + 1u) % kCameraSnapshotCount;
  snapshots.ring[snapshots.newest] = snapshot;
  ++snapshots.pushed;
  if (std::abs(snapshot.jitter_x) < 1e-4f && std::abs(snapshot.jitter_y) < 1e-4f) ++snapshots.pushed_unjittered;
}

// With frame generation chosen, from each graphics descriptor bind: looks for the main camera's S_PASS
// at most every 250 us (binds that repeat this thread's last checked sets and offsets
// within 2 ms are skipped first), with ProbePassConstants' main-camera test, and keeps a
// snapshot of it. ProbePassConstants itself (SSGI, contact shadows) is unchanged.
thread_local std::uint64_t t_camera_bind_key = 0u;
thread_local std::uint64_t t_camera_bind_us = 0u;

void ProbeCameraSnapshot(
    VkCommandBuffer command_buffer,
    std::uint32_t descriptor_set_count,
    const VkDescriptorSet* descriptor_sets,
    std::uint32_t dynamic_offset_count,
    const std::uint32_t* dynamic_offsets) {
  std::uint64_t key = 1469598103934665603ull;
  const auto mix = [&key](std::uint64_t value) { key = (key ^ value) * 1099511628211ull; };
  for (std::uint32_t index = 0u; index < descriptor_set_count; ++index) mix(ToOpaque(descriptor_sets[index]));
  for (std::uint32_t index = 0u; index < dynamic_offset_count; ++index) mix(dynamic_offsets[index]);
  const std::uint64_t now_us = SteadyNowUs();
  if (key == t_camera_bind_key && now_us - t_camera_bind_us < 2000u) return;
  std::uint64_t next = g_camera_next_probe_us.load(std::memory_order_relaxed);
  if (now_us < next) return;

  auto& probe = GetPassProbe();
  std::optional<PassDescriptor> found;
  {
    const std::shared_lock lock(probe.mutex);
    if (probe.sets.empty()) return;
    for (std::uint32_t index = 0u; index < descriptor_set_count; ++index) {
      const auto entry = probe.sets.find(ToOpaque(descriptor_sets[index]));
      if (entry != probe.sets.end()) {
        found = entry->second;
        // The same set's light 0 (the sun's scene zones; item 5).
        const auto light0 = probe.light0_sets.find(ToOpaque(descriptor_sets[index]));
        if (light0 != probe.light0_sets.end()) {
          found->light0 = light0->second.first;
          found->light0_offset = light0->second.second;
        }
        // The same set's light arrays and cluster buffers (Dec 3 2026: the game's light list).
        const auto lights = probe.game_light_sets.find(ToOpaque(descriptor_sets[index]));
        if (lights != probe.game_light_sets.end()) found->lights = lights->second;
        found->lights_generation = contact::g_light_buffers_generation.load(std::memory_order_acquire);
        break;
      }
    }
  }
  if (!found.has_value()) return;
  if (!g_camera_next_probe_us.compare_exchange_strong(
          next, now_us + kCameraProbeIntervalUs, std::memory_order_relaxed)) {
    return;
  }
  t_camera_bind_key = key;
  t_camera_bind_us = now_us;
  auto* state = FindDeviceFast(command_buffer);
  if (state == nullptr || state->device == VK_NULL_HANDLE) return;
  const auto device = ToOpaque(state->device);

  const std::uint32_t candidates = std::min(dynamic_offset_count, 16u);
  for (std::uint32_t index = 0u; index <= candidates; ++index) {
    if (index == candidates && candidates != 0u) break;
    const std::uint64_t dynamic = index < candidates ? dynamic_offsets[index] : 0u;
    std::array<float, 16u> p = {};  // _mNoJitterProjection[0], column-major
    std::array<float, 2u> target = {};  // _vFrameBufferViewportSize.xy
    if (!ReadPassRange(device, *found, dynamic, kPassNoJitterProjection, sizeof(p), p.data())
        || !ReadPassRange(device, *found, dynamic, kPassFrameBufferViewportSize, sizeof(target), target.data())) {
      continue;
    }
    bool finite = true;
    for (const float value : p) finite &= std::isfinite(value);
    const bool main_camera =
        finite && std::isfinite(target[0u]) && std::isfinite(target[1u]) && p[0u] > 0.f && p[5u] > 0.f
        && std::abs(p[11u] + 1.f) < 1e-4f && std::abs(p[15u]) < 1e-6f && std::abs(p[8u]) < 1e-4f
        && std::abs(p[9u]) < 1e-4f && p[14u] > 0.f && p[10u] > 0.f && target[0u] > 0.f && target[1u] > 0.f;
    if (!main_camera) continue;
    CaptureCameraSnapshot(device, *found, dynamic, p, target[0u], target[1u], ssgi::NowMs());
    return;
  }
}

// Column-major 4x4 helpers for the checks (double).
std::array<double, 16u> CameraMultiply(const std::array<float, 16u>& a, const std::array<float, 16u>& b) {
  std::array<double, 16u> result = {};
  for (std::size_t c = 0u; c < 4u; ++c) {
    for (std::size_t r = 0u; r < 4u; ++r) {
      double sum = 0.0;
      for (std::size_t k = 0u; k < 4u; ++k) {
        sum += static_cast<double>(a[k * 4u + r]) * static_cast<double>(b[c * 4u + k]);
      }
      result[c * 4u + r] = sum;
    }
  }
  return result;
}

// The first matched frames: are the matrices what their names say?
std::string DescribeCameraChecks(
    const CameraSnapshot& snapshot, float jitter_x, float jitter_y, std::size_t age, std::uint32_t check) {
  const auto& m = snapshot.matrices;
  const auto projected = CameraMultiply(m.projection, m.view);
  double view_proj_error = 0.0;
  double view_proj_largest = 0.0;
  for (std::size_t i = 0u; i < 16u; ++i) {
    view_proj_error = std::max(view_proj_error, std::abs(static_cast<double>(snapshot.view_proj[i]) - projected[i]));
    view_proj_largest = std::max(view_proj_largest, std::abs(static_cast<double>(snapshot.view_proj[i])));
  }
  const auto round_trip = CameraMultiply(m.inv_view, m.view);
  double inverse_error = 0.0;
  for (std::size_t i = 0u; i < 16u; ++i) {
    inverse_error = std::max(inverse_error, std::abs(round_trip[i] - (i % 5u == 0u ? 1.0 : 0.0)));
  }
  const double dx = static_cast<double>(m.inv_view[12u]) - snapshot.world_position[0u];
  const double dy = static_cast<double>(m.inv_view[13u]) - snapshot.world_position[1u];
  const double dz = static_cast<double>(m.inv_view[14u]) - snapshot.world_position[2u];
  return std::format(
      "Detroit FG: camera check {}: TAA jitter ({:.4f}, {:.4f}) px matched snapshot {} (0 = newest), "
      "its jitter ({:.4f}, {:.4f}) px at {}x{}; |view-projection - projection x view| {:.3g} (largest entry {:.3g}); "
      "|inverse view x view - I| {:.3g}; camera position ({:.3f}, {:.3f}, {:.3f}) vs the game's ({:.3f}, {:.3f}, "
      "{:.3f}): {:.4f} m apart.",
      check, jitter_x, jitter_y, age, snapshot.jitter_x, snapshot.jitter_y, snapshot.width, snapshot.height,
      view_proj_error, view_proj_largest, inverse_error, m.inv_view[12u], m.inv_view[13u], m.inv_view[14u],
      snapshot.world_position[0u], snapshot.world_position[1u], snapshot.world_position[2u],
      std::sqrt(dx * dx + dy * dy + dz * dz));
}

bool FindCameraSnapshot(
    float jitter_x, float jitter_y, std::uint32_t render_width, std::uint32_t render_height,
    fg_streamline::CameraMatrices* out, contact::Sun* sun_out) {
  if (out == nullptr) return false;
  if (sun_out != nullptr) *sun_out = {};
  const std::uint64_t now = ssgi::NowMs();
  std::vector<std::string> messages;
  bool found = false;
  {
    auto& s = GetCameraSnapshots();
    const std::lock_guard lock(s.mutex);
    if (s.window_start_ms == 0u) s.window_start_ms = now;
    ++s.frames;
    ++s.lookups;

    // Candidates, newest first: the render size, and seen since the TAA frame before the
    // previous one began (a snapshot pushed between TAA lookups i-1 and i has seq i; lookup i
    // runs with lookups = i + 1). Older ones in `old`, for the counts only.
    std::array<std::size_t, kCameraSnapshotCount> candidates = {};  // ring ages
    std::array<std::size_t, kCameraSnapshotCount> old = {};
    std::size_t count = 0u;
    std::size_t old_count = 0u;
    for (std::size_t age = 0u; age < kCameraSnapshotCount; ++age) {
      const auto& snapshot = s.ring[(s.newest + kCameraSnapshotCount - age) % kCameraSnapshotCount];
      if (snapshot.ms == 0u || (now > snapshot.ms && now - snapshot.ms > renodx::games::detroitbecomehuman::dlss::sssr::GapLimitMs(kCameraSnapshotMaxAgeMs))) continue;
      if (std::abs(snapshot.width - static_cast<float>(render_width)) >= 0.5f
          || std::abs(snapshot.height - static_cast<float>(render_height)) >= 0.5f) {
        continue;
      }
      if (snapshot.seq + 2u < s.lookups) {
        old[old_count++] = age;
        continue;
      }
      candidates[count++] = age;
    }
    const auto at_age = [&s](std::size_t age) -> const CameraSnapshot& {
      return s.ring[(s.newest + kCameraSnapshotCount - age) % kCameraSnapshotCount];
    };
    const auto matches = [jitter_x, jitter_y](const CameraSnapshot& snapshot, int signs) {
      const float sx = (signs & 1) != 0 ? -1.f : 1.f;
      const float sy = (signs & 2) != 0 ? -1.f : 1.f;
      return std::abs(sx * snapshot.jitter_x - jitter_x) < kCameraJitterTolerance
             && std::abs(sy * snapshot.jitter_y - jitter_y) < kCameraJitterTolerance;
    };

    if (count == 0u) {
      ++s.no_snapshot;
    } else if (s.signs < 0) {
      // Learning the signs: vote with the two newest candidates (the TAA's own frame is one of
      // them, or the game is recording the next one already). A wrong sign could only match a
      // frame two or more away.
      ++s.learning;
      for (int signs = 0; signs < 4; ++signs) {
        bool any = false;
        for (std::size_t i = 0u; i < std::min<std::size_t>(count, 2u); ++i) any |= matches(at_age(candidates[i]), signs);
        if (any) ++s.sign_votes[static_cast<std::size_t>(signs)];
      }
      if (++s.sign_frames >= kCameraSignFrames) {
        std::array<int, 4u> order = {0, 1, 2, 3};
        std::sort(order.begin(), order.end(), [&s](int a, int b) {
          return s.sign_votes[static_cast<std::size_t>(a)] > s.sign_votes[static_cast<std::size_t>(b)];
        });
        const std::uint32_t best = s.sign_votes[static_cast<std::size_t>(order[0u])];
        const std::uint32_t second = s.sign_votes[static_cast<std::size_t>(order[1u])];
        if (best >= kCameraSignFrames / 2u && best >= 2u * second) {
          s.signs = order[0u];
          messages.push_back(std::format(
              "Detroit FG: camera snapshots: S_PASS's jitter has the TAA's signs {} x, {} y ({} of {} "
              "frames matched; votes {} {} {} {}).",
              (s.signs & 1) != 0 ? "flipped" : "same", (s.signs & 2) != 0 ? "flipped" : "same", best,
              s.sign_frames, s.sign_votes[0u], s.sign_votes[1u], s.sign_votes[2u], s.sign_votes[3u]));
        } else {
          if (s.sign_rounds_logged < 3u) {
            ++s.sign_rounds_logged;
            const auto& newest = at_age(candidates[0u]);
            messages.push_back(std::format(
                "Detroit FG: camera snapshots: no clear jitter match in {} frames (votes same {}, x "
                "flipped {}, y flipped {}, both flipped {}); TAA jitter ({:.4f}, {:.4f}) px, newest snapshot "
                "({:.4f}, {:.4f}) px at {}x{}; trying again.",
                s.sign_frames, s.sign_votes[0u], s.sign_votes[1u], s.sign_votes[2u], s.sign_votes[3u], jitter_x,
                jitter_y, newest.jitter_x, newest.jitter_y, newest.width, newest.height));
          }
          s.sign_votes = {};
        }
        s.sign_frames = 0u;
      }
    } else {
      // The newest snapshot with this frame's jitter; when the last frame was matched, the
      // newest such snapshot that continues its chain is preferred (another view drawn at the
      // render size with the same jitter can't take the frame's place).
      const bool have_chain = s.last_view_lookup != 0u && s.last_view_lookup + 1u == s.lookups;
      std::size_t chosen = kCameraSnapshotCount;  // index into candidates
      std::size_t first_match = kCameraSnapshotCount;
      for (std::size_t i = 0u; i < count; ++i) {
        const auto& snapshot = at_age(candidates[i]);
        if (!matches(snapshot, s.signs)) continue;
        if (first_match == kCameraSnapshotCount) first_match = i;
        if (!have_chain || SameCameraView(snapshot.matrices.prev_view, s.last_view)) {
          chosen = i;
          break;
        }
      }
      if (chosen == kCameraSnapshotCount) chosen = first_match;
      if (chosen != kCameraSnapshotCount) {
        const auto& snapshot = at_age(candidates[chosen]);
        *out = snapshot.matrices;
        if (sun_out != nullptr && snapshot.sun_valid) *sun_out = snapshot.sun;  // sun_out->active marks it
        found = true;
        ++s.matched;
        ++s.matched_age[std::min<std::size_t>(candidates[chosen], 3u)];
        if (have_chain) {
          if (SameCameraView(snapshot.matrices.prev_view, s.last_view)) {
            ++s.chain_ok;
            if (chosen != first_match) ++s.chain_choices;
          } else {
            ++s.chain_broken;
          }
        }
        s.last_view = snapshot.matrices.view;
        s.last_view_lookup = s.lookups;
        if (s.checks_logged < 3u) {
          messages.push_back(
              DescribeCameraChecks(snapshot, jitter_x, jitter_y, candidates[chosen], ++s.checks_logged));
        }
      }
      if (!found) {
        ++s.no_match;
        for (std::size_t i = 0u; i < old_count; ++i) {
          if (matches(at_age(old[i]), s.signs)) {
            ++s.old_skipped;
            break;
          }
        }
      }
    }

    if (now - s.window_start_ms >= kCameraWindowMs) {
      messages.push_back(std::format(
          "Detroit FG: camera matrices for {} of {} frames in the last {:.0f} s (matched snapshot: newest "
          "{}, 1 older {}, 2 older {}, 3+ older {}; no snapshot {}, no jitter match {} (of which only an older "
          "snapshot matched {}), still learning {}); frame chain held {} times, broke {}, chose another snapshot {}; "
          "{} new snapshots ({} without jitter).",
          s.matched, s.frames, static_cast<double>(now - s.window_start_ms) / 1000.0, s.matched_age[0u],
          s.matched_age[1u], s.matched_age[2u], s.matched_age[3u], s.no_snapshot, s.no_match, s.old_skipped,
          s.learning, s.chain_ok, s.chain_broken, s.chain_choices, s.pushed, s.pushed_unjittered));
      s.window_start_ms = now;
      s.frames = 0u;
      s.matched = 0u;
      s.matched_age = {};
      s.no_snapshot = 0u;
      s.no_match = 0u;
      s.old_skipped = 0u;
      s.learning = 0u;
      s.pushed = 0u;
      s.pushed_unjittered = 0u;
      s.chain_ok = 0u;
      s.chain_broken = 0u;
      s.chain_choices = 0u;
    }
  }
  for (const auto& message : messages) reshade::log::message(reshade::log::level::info, message.c_str());
  return found;
}
#endif

// Captures the main camera's projection for SSGI. S_PASS is bound for every
// view the game renders (main camera, shadow maps, UI), so a candidate is only
// accepted when it is Detroit's unjittered reverse-Z perspective with no
// off-centre shift and a framebuffer that matches its viewport.
void ProbePassConstants(
    VkCommandBuffer command_buffer,
    std::uint32_t descriptor_set_count,
    const VkDescriptorSet* descriptor_sets,
    std::uint32_t dynamic_offset_count,
    const std::uint32_t* dynamic_offsets) {
  auto& probe = GetPassProbe();
  const std::uint64_t now = ssgi::NowMs();
  std::uint64_t next = probe.next_probe_ms.load(std::memory_order_relaxed);
  if (now < next) return;

  std::optional<PassDescriptor> found;
  VkDescriptorSet found_set = VK_NULL_HANDLE;
  {
    const std::shared_lock lock(probe.mutex);
    if (probe.sets.empty()) return;
    for (std::uint32_t index = 0u; index < descriptor_set_count; ++index) {
      const auto entry = probe.sets.find(ToOpaque(descriptor_sets[index]));
      if (entry != probe.sets.end()) {
        found = entry->second;
        found_set = descriptor_sets[index];
        // The same set's light 0 (the sun's scene zones; item 5).
        const auto light0 = probe.light0_sets.find(ToOpaque(descriptor_sets[index]));
        if (light0 != probe.light0_sets.end()) {
          found->light0 = light0->second.first;
          found->light0_offset = light0->second.second;
        }
        // The same set's light arrays and cluster buffers (Dec 3 2026: the game's light list).
        const auto lights = probe.game_light_sets.find(ToOpaque(descriptor_sets[index]));
        if (lights != probe.game_light_sets.end()) found->lights = lights->second;
        found->lights_generation = contact::g_light_buffers_generation.load(std::memory_order_acquire);
        break;
      }
    }
  }
  if (!found.has_value()) return;
  // At most one capture attempt every 2 ms across all recording threads.
  if (!probe.next_probe_ms.compare_exchange_strong(
          next, now + 2u, std::memory_order_relaxed)) {
    return;
  }
  auto* state = FindDeviceFast(command_buffer);
  if (state == nullptr || state->device == VK_NULL_HANDLE) return;
  const auto device = ToOpaque(state->device);

  const std::uint32_t candidates = std::min(dynamic_offset_count, 16u);
  bool any_valid = false;
  for (std::uint32_t index = 0u; index <= candidates; ++index) {
    if (index == candidates && candidates != 0u) break;
    const std::uint64_t dynamic = index < candidates ? dynamic_offsets[index] : 0u;

    std::array<float, 3u> cluster = {};  // _fNearP, _fInvNearP, _fFarP
    if (!ReadPassRange(device, *found, dynamic, kPassClusterNearP, sizeof(cluster),
                       cluster.data())) {
      continue;
    }
    const float near_p = cluster[0u];
    const float inv_near_p = cluster[1u];
    const float far_p = cluster[2u];
    if (!std::isfinite(near_p) || !std::isfinite(inv_near_p) || !std::isfinite(far_p)
        || near_p <= 0.f || far_p <= near_p
        || std::abs(near_p * inv_near_p - 1.f) > 1e-3f) {
      continue;
    }
    any_valid = true;

    std::array<float, 16u> p = {};  // _mNoJitterProjection[0], column-major
    std::array<float, 12u> viewports = {};  // fb_viewport, one_on_fb, viewport
    if (!ReadPassRange(device, *found, dynamic, kPassNoJitterProjection, sizeof(p), p.data())
        || !ReadPassRange(device, *found, dynamic, kPassFrameBufferViewportSize,
                          sizeof(viewports), viewports.data())) {
      continue;
    }
    bool finite = true;
    for (const float value : p) finite &= std::isfinite(value);
    const float fb_width = viewports[0u];
    const float fb_height = viewports[1u];
    const float vp_width = viewports[8u];   // _vViewportSize at +32
    const float vp_height = viewports[9u];
    const bool main_camera =
        finite && p[0u] > 0.f && p[5u] > 0.f
        && std::abs(p[11u] + 1.f) < 1e-4f          // reverse-Z perspective
        && std::abs(p[15u]) < 1e-6f
        && std::abs(p[8u]) < 1e-4f && std::abs(p[9u]) < 1e-4f  // not off-centre
        && p[14u] > 0.f && p[10u] > 0.f            // near plane, depth constant
        && fb_width > 0.f && fb_height > 0.f;
    // Render target and viewport sizes are not compared: below 70% resolution
    // scale they differ for the main view (sizes are logged below).
    if (!main_camera) {
      const bool perspective = finite && std::abs(p[11u] + 1.f) < 1e-4f;
      if (perspective && probe.rejects_logged.fetch_add(1u, std::memory_order_relaxed) < 5u) {
        reshade::log::message(
            reshade::log::level::info,
            std::format("Detroit SSGI: perspective view rejected: p00={:.4g} p11={:.4g} "
                        "p8={:.4g} p9={:.4g} p10={:.4g} p14={:.4g} p15={:.4g} "
                        "target={}x{} viewport={}x{}",
                        p[0u], p[5u], p[8u], p[9u], p[10u], p[14u], p[15u], fb_width,
                        fb_height, vp_width, vp_height)
                .c_str());
      }
      continue;
    }
    if ((std::abs(fb_width - vp_width) >= 0.5f || std::abs(fb_height - vp_height) >= 0.5f)
        && probe.subrect_logged.fetch_add(1u, std::memory_order_relaxed) < 5u) {
      reshade::log::message(
          reshade::log::level::info,
          std::format("Detroit SSGI: main camera draws into a sub-area: viewport={}x{} "
                      "target={}x{}",
                      vp_width, vp_height, fb_width, fb_height)
              .c_str());
    }

    {
      // Skip auxiliary draws that are far smaller than the main view seen in
      // the last 500 ms; they can carry a different projection.
      const float area = fb_width * fb_height;
      const float best = probe.best_area.load(std::memory_order_relaxed);
      const std::uint64_t best_ms = probe.best_area_ms.load(std::memory_order_relaxed);
      if (best > 0.f && now - best_ms < 500u && area < 0.25f * best) continue;
      if (area >= best || now - best_ms >= 500u) {
        probe.best_area.store(area, std::memory_order_relaxed);
        probe.best_area_ms.store(now, std::memory_order_relaxed);
      }
    }

    const float tan_x = 1.f / p[0u];
    const float tan_y = 1.f / p[5u];
    ssgi::g_tan_half_fov_x.store(tan_x, std::memory_order_relaxed);
    ssgi::g_tan_half_fov_y.store(tan_y, std::memory_order_relaxed);
    ssgi::g_near.store(p[14u], std::memory_order_relaxed);
    ssgi::g_depth_c.store(p[10u], std::memory_order_relaxed);
    ssgi::g_camera_tick_ms.store(now, std::memory_order_release);
    {
      // The game's scene exposure, for the Night Vision look (real light = buffer / exposure).
      float scene_exposure = 0.f;
      if (ReadPassRange(device, *found, dynamic, kPassLocalSceneExposure, sizeof(scene_exposure),
                        &scene_exposure)
          // Sane range only: one read gave 3e-41 (a view whose pass leaves the field unset).
          && std::isfinite(scene_exposure) && scene_exposure > 1.0e-7f && scene_exposure < 100.f) {
        const float previous = ssgi::g_scene_exposure.exchange(scene_exposure, std::memory_order_relaxed);
        static std::atomic<std::uint32_t> exposure_logged{0u};
        static float exposure_last_logged = 0.f;
        const bool big_change = exposure_last_logged <= 0.f
                                || scene_exposure > exposure_last_logged * 2.f
                                || scene_exposure < exposure_last_logged * 0.5f;
        if (big_change && previous != scene_exposure
            && exposure_logged.fetch_add(1u, std::memory_order_relaxed) < 30u) {
          exposure_last_logged = scene_exposure;
          reshade::log::message(
              reshade::log::level::info,
              std::format("Detroit looks: game scene exposure {:.6g} (1 light unit = {:.4g} cd/m2)",
                          scene_exposure, 1.f / scene_exposure)
                  .c_str());
        }
      }
    }
#ifdef DETROIT_UPSCALER_FSR
    // NVIDIA DLSS frame generation: this frame's camera matrices (step 4d).
    if (CameraSnapshotsWanted()) CaptureCameraSnapshot(device, *found, dynamic, p, fb_width, fb_height, now);
#endif

    // Diagnostics: the first capture, then FOV changes (capped).
    const bool changed = std::abs(p[0u] - probe.last_p00) > 1e-2f * std::abs(p[0u])
                         || std::abs(p[5u] - probe.last_p11) > 1e-2f * std::abs(p[5u]);
    const auto logged = probe.logged.load(std::memory_order_relaxed);
    if (changed && logged < 20u) {
      probe.logged.store(logged + 1u, std::memory_order_relaxed);
      probe.last_p00 = p[0u];
      probe.last_p11 = p[5u];
      reshade::log::message(
          reshade::log::level::info,
          std::format(
              "Detroit SSGI: main camera fov_y={:.2f} fov_x={:.2f} near={:.6g} "
              "depth_c={:.6g} viewport={}x{}",
              2.f * std::atan(tan_y) * 57.2957795f, 2.f * std::atan(tan_x) * 57.2957795f,
              p[14u], p[10u], fb_width, fb_height)
              .c_str());
    }
    // The lit materials' set 1, bound on this thread for this command buffer.
    const VkDescriptorSet shadow_set = t_graphics_set_one.command_buffer == command_buffer
                                           ? t_graphics_set_one.set
                                           : VK_NULL_HANDLE;
    ProbeContactShadowInputs(device, found_set, *found, dynamic, p, now, shadow_set);
    return;
  }
  if (!any_valid && probe.misses_logged.fetch_add(1u, std::memory_order_relaxed) < 3u) {
    reshade::log::message(
        reshade::log::level::warning,
        std::format("Detroit SSGI: binding-53 set bound but no dynamic offset "
                    "validated (offsets={}, buffer=0x{:X}, base={})",
                    dynamic_offset_count, ToOpaque(found->buffer), found->offset)
            .c_str());
  }
}

#ifdef DETROIT_RT_POC
// The RT sun shadow takeover test (Dec 8 2026, rt_poc::SunTakeoverWanted): writes of binding 19 elements 0 and 1 (the
// game's sun shadow maps) get rt_poc's compare-ALWAYS sampler in place of the game's depth-compare sampler. Returns the
// writes to pass on (a patched copy in out_writes / out_images, or the game's own when nothing matched).
const VkWriteDescriptorSet* TakeoverShadowWrites(std::uint32_t count, const VkWriteDescriptorSet* writes,
                                                 std::vector<VkWriteDescriptorSet>& out_writes,
                                                 std::vector<VkDescriptorImageInfo>& out_images) {
  if (writes == nullptr || count == 0u) return writes;
  const auto matches = [](const VkWriteDescriptorSet& w) {
    return w.dstBinding == kShadowTexturesBinding && w.pImageInfo != nullptr && w.dstArrayElement < 2u
           && w.descriptorCount != 0u && w.descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
  };
  std::size_t needed = 0u;
  for (std::uint32_t i = 0u; i < count; ++i) {
    if (matches(writes[i])) needed += writes[i].descriptorCount;
  }
  if (needed == 0u) return writes;
  try {
    out_writes.assign(writes, writes + count);
    out_images.reserve(needed);  // no reallocation below: the pointers into it stay valid
    bool changed = false;
    for (auto& w : out_writes) {
      if (!matches(w)) continue;
      const std::size_t start = out_images.size();
      out_images.insert(out_images.end(), w.pImageInfo, w.pImageInfo + w.descriptorCount);
      for (std::uint32_t element = w.dstArrayElement; element < 2u && element - w.dstArrayElement < w.descriptorCount;
           ++element) {
        auto& info = out_images[start + (element - w.dstArrayElement)];
        const VkSampler ours = rt_poc::SunTakeoverSampler(info.sampler);
        if (ours != VK_NULL_HANDLE) {
          info.sampler = ours;
          changed = true;
        }
      }
      w.pImageInfo = out_images.data() + start;
    }
    return changed ? out_writes.data() : writes;
  } catch (...) {
    return writes;
  }
}

// Bytes a descriptor update template reads from its data for one entry (Dec 8 2026, the takeover test's copy).
[[nodiscard]] std::size_t TemplateEntryEnd(const VkDescriptorUpdateTemplateEntry& entry) {
  if (entry.descriptorCount == 0u) return entry.offset;
  if (entry.descriptorType == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK) return entry.offset + entry.descriptorCount;
  std::size_t bytes = sizeof(VkDescriptorBufferInfo);
  switch (entry.descriptorType) {
    case VK_DESCRIPTOR_TYPE_SAMPLER:
    case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
    case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
    case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
    case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
      bytes = sizeof(VkDescriptorImageInfo);
      break;
    case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
    case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
      bytes = sizeof(VkBufferView);
      break;
    case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR:
      bytes = sizeof(VkAccelerationStructureKHR);
      break;
    default:
      break;
  }
  return entry.offset + static_cast<std::size_t>(entry.descriptorCount - 1u) * entry.stride + bytes;
}
#endif

VKAPI_ATTR VkResult VKAPI_CALL LayerCreateDynamicDescriptorUpdateTemplate(
    VkDevice device,
    const VkDescriptorUpdateTemplateCreateInfo* create_info,
    const VkAllocationCallbacks* allocator,
    VkDescriptorUpdateTemplate* descriptor_update_template) {
  auto* state = FindDeviceFast(device);
  if (state == nullptr || state->next_create_descriptor_update_template == nullptr) {
    return VK_ERROR_EXTENSION_NOT_PRESENT;
  }
  const VkResult result = state->next_create_descriptor_update_template(
      device, create_info, allocator, descriptor_update_template);
  if (result != VK_SUCCESS || create_info == nullptr
      || descriptor_update_template == nullptr) {
    return result;
  }

  {
    std::optional<std::size_t> pass_entry;
    std::array<std::optional<std::size_t>, 2u> light_entries = {};
    std::array<std::optional<std::size_t>, 2u> cluster_entries = {};  // bindings 27, 28 (Dec 3 2026)
    std::vector<ShadowTemplateEntry> shadow_entries;
    for (std::uint32_t index = 0u;
         index < create_info->descriptorUpdateEntryCount;
         ++index) {
      const auto& entry = create_info->pDescriptorUpdateEntries[index];
      if ((entry.dstBinding == kClusterCellsBinding || entry.dstBinding == kClusterIndicesBinding)
          && entry.dstArrayElement == 0u && entry.descriptorCount >= 1u
          && entry.descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER) {
        const std::size_t first = entry.dstBinding == kClusterCellsBinding ? 0u : 1u;
        cluster_entries[first] = entry.offset;
        if (first == 0u && entry.descriptorCount >= 2u) cluster_entries[1u] = entry.offset + entry.stride;
      }
      if (entry.dstBinding == kShadowTexturesBinding && entry.dstArrayElement < 2u
          && entry.descriptorCount != 0u && IsShadowTextureType(entry.descriptorType)) {
        shadow_entries.push_back({.offset = entry.offset,
                                  .stride = entry.stride,
                                  .first_element = entry.dstArrayElement,
                                  .count = entry.descriptorCount});
      }
      if (entry.dstBinding == kPassConstantsBinding && entry.dstArrayElement == 0u
          && entry.descriptorCount >= 1u && IsPassConstantsType(entry.descriptorType)) {
        pass_entry = entry.offset;
      }
      // (All builds since the Dec 2 2026 evening: light 0's buffer gives the sun's scene zones.)
      if (entry.dstArrayElement == 0u && entry.descriptorCount >= 1u
          && IsPassConstantsType(entry.descriptorType)) {
        if (entry.dstBinding == kLightArray0Binding) {
          light_entries[0u] = entry.offset;
          if (entry.descriptorCount >= 2u) light_entries[1u] = entry.offset + entry.stride;
        } else if (entry.dstBinding == kLightArray1Binding) {
          light_entries[1u] = entry.offset;
        }
      }
    }
    auto& probe = GetPassProbe();
    const std::unique_lock lock(probe.mutex);
    if (pass_entry.has_value()) {
      probe.templates[ToOpaque(*descriptor_update_template)] = *pass_entry;
    } else {
      probe.templates.erase(ToOpaque(*descriptor_update_template));
    }
    if (light_entries[0u].has_value() || light_entries[1u].has_value()) {
      probe.light_templates[ToOpaque(*descriptor_update_template)] = light_entries;
    } else {
      probe.light_templates.erase(ToOpaque(*descriptor_update_template));
    }
    if (cluster_entries[0u].has_value() || cluster_entries[1u].has_value()) {
      probe.cluster_templates[ToOpaque(*descriptor_update_template)] = cluster_entries;
    } else {
      probe.cluster_templates.erase(ToOpaque(*descriptor_update_template));
    }
    if (!shadow_entries.empty()) {
      probe.shadow_templates[ToOpaque(*descriptor_update_template)] = std::move(shadow_entries);
#ifdef DETROIT_RT_POC
      std::size_t bytes = 0u;
      for (std::uint32_t index = 0u; index < create_info->descriptorUpdateEntryCount; ++index) {
        bytes = std::max(bytes, TemplateEntryEnd(create_info->pDescriptorUpdateEntries[index]));
      }
      probe.shadow_template_bytes[ToOpaque(*descriptor_update_template)] = bytes;
#endif
    } else {
      probe.shadow_templates.erase(ToOpaque(*descriptor_update_template));
      probe.shadow_template_bytes.erase(ToOpaque(*descriptor_update_template));
    }
  }

  std::optional<DynamicDescriptorTemplateEntry> dynamic_entry;
  for (std::uint32_t index = 0u;
       index < create_info->descriptorUpdateEntryCount;
       ++index) {
    const auto& entry = create_info->pDescriptorUpdateEntries[index];
    if (entry.dstBinding == DETROIT_DLSS_TAA_CONSTANT_BINDING_52
        && entry.dstArrayElement == 0u && entry.descriptorCount == 1u
        && entry.descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC) {
      dynamic_entry = {.offset = entry.offset};
    }
  }
#ifdef DETROIT_RT_POC
  rt_poc::OnTemplateCreated(*descriptor_update_template, create_info);
#endif
  const std::unique_lock lock(state->descriptor_template_mutex);
  const auto key = ToOpaque(*descriptor_update_template);
  if (dynamic_entry.has_value()) {
    state->dynamic_descriptor_templates[key] = *dynamic_entry;
  } else {
    state->dynamic_descriptor_templates.erase(key);
  }
  return result;
}

VKAPI_ATTR void VKAPI_CALL LayerDestroyDynamicDescriptorUpdateTemplate(
    VkDevice device,
    VkDescriptorUpdateTemplate descriptor_update_template,
    const VkAllocationCallbacks* allocator) {
  auto* state = FindDeviceFast(device);
  if (state == nullptr) return;
  {
    const std::unique_lock lock(state->descriptor_template_mutex);
    state->dynamic_descriptor_templates.erase(
        ToOpaque(descriptor_update_template));
  }
  {
    auto& probe = GetPassProbe();
    const std::unique_lock lock(probe.mutex);
    probe.templates.erase(ToOpaque(descriptor_update_template));
    probe.light_templates.erase(ToOpaque(descriptor_update_template));
    probe.shadow_templates.erase(ToOpaque(descriptor_update_template));
    probe.shadow_template_bytes.erase(ToOpaque(descriptor_update_template));
  }
#ifdef DETROIT_RT_POC
  rt_poc::OnTemplateDestroyed(descriptor_update_template);
#endif
  if (state->next_destroy_descriptor_update_template != nullptr) {
    state->next_destroy_descriptor_update_template(
        device, descriptor_update_template, allocator);
  }
}

VKAPI_ATTR void VKAPI_CALL LayerUpdateDynamicDescriptorSetWithTemplate(
    VkDevice device,
    VkDescriptorSet descriptor_set,
    VkDescriptorUpdateTemplate descriptor_update_template,
    const void* descriptor_data) {
  auto* state = FindDeviceFast(device);
  if (state == nullptr
      || state->next_update_descriptor_set_with_template == nullptr) {
    return;
  }

#ifdef DETROIT_RT_POC
  rt_poc::OnTemplateUpdate(descriptor_set, descriptor_update_template, descriptor_data);
  std::size_t takeover_bytes = 0u;
  std::vector<std::byte> takeover_data;
#endif
  const void* passed_data = descriptor_data;  // the game's data, or the takeover test's patched copy
  if (descriptor_data != nullptr) {
    std::optional<std::size_t> pass_offset;
    std::array<std::optional<std::size_t>, 2u> light_offsets = {};
    std::array<std::optional<std::size_t>, 2u> cluster_offsets = {};
    std::vector<ShadowTemplateEntry> shadow_entries;
    {
      auto& probe = GetPassProbe();
      const std::shared_lock lock(probe.mutex);
      const auto entry = probe.templates.find(ToOpaque(descriptor_update_template));
      if (entry != probe.templates.end()) pass_offset = entry->second;
      const auto lights = probe.light_templates.find(ToOpaque(descriptor_update_template));
      if (lights != probe.light_templates.end()) light_offsets = lights->second;
      const auto cluster = probe.cluster_templates.find(ToOpaque(descriptor_update_template));
      if (cluster != probe.cluster_templates.end()) cluster_offsets = cluster->second;
      const auto shadows = probe.shadow_templates.find(ToOpaque(descriptor_update_template));
      if (shadows != probe.shadow_templates.end()) shadow_entries = shadows->second;
#ifdef DETROIT_RT_POC
      const auto bytes = probe.shadow_template_bytes.find(ToOpaque(descriptor_update_template));
      if (bytes != probe.shadow_template_bytes.end()) takeover_bytes = bytes->second;
#endif
    }
#ifdef DETROIT_RT_POC
    // The RT sun shadow takeover test (Dec 8 2026, off by default): a copy of the data with rt_poc's compare-ALWAYS
    // sampler for the sun shadow maps (binding 19, elements 0 and 1).
    if (!shadow_entries.empty() && takeover_bytes != 0u && rt_poc::SunTakeoverWanted()) {
      try {
        bool changed = false;
        for (const auto& shadow : shadow_entries) {
          for (std::uint32_t element = shadow.first_element;
               element < 2u && element - shadow.first_element < shadow.count; ++element) {
            const std::size_t at =
                shadow.offset + static_cast<std::size_t>(element - shadow.first_element) * shadow.stride;
            if (at + sizeof(VkDescriptorImageInfo) > takeover_bytes) continue;
            VkDescriptorImageInfo info = {};
            std::memcpy(&info, static_cast<const std::byte*>(descriptor_data) + at, sizeof(info));
            const VkSampler ours = rt_poc::SunTakeoverSampler(info.sampler);
            if (ours == VK_NULL_HANDLE) continue;
            if (!changed) {
              takeover_data.assign(static_cast<const std::byte*>(descriptor_data),
                                   static_cast<const std::byte*>(descriptor_data) + takeover_bytes);
              changed = true;
            }
            info.sampler = ours;
            std::memcpy(takeover_data.data() + at, &info, sizeof(info));
          }
        }
        if (changed) passed_data = takeover_data.data();
      } catch (...) {
        passed_data = descriptor_data;
      }
    }
#endif
    for (const auto& shadow : shadow_entries) {
      for (std::uint32_t element = 0u; element < 2u; ++element) {
        if (element < shadow.first_element || element - shadow.first_element >= shadow.count) {
          continue;
        }
        VkDescriptorImageInfo info = {};
        std::memcpy(&info,
                    static_cast<const std::byte*>(descriptor_data) + shadow.offset
                        + static_cast<std::size_t>(element - shadow.first_element)
                              * shadow.stride,
                    sizeof(info));
        RememberShadowTexture(descriptor_set, element, info);
      }
    }
    if (pass_offset.has_value()) {
      VkDescriptorBufferInfo info = {};
      std::memcpy(&info,
                  static_cast<const std::byte*>(descriptor_data) + *pass_offset,
                  sizeof(info));
      RememberPassDescriptor(descriptor_set, info);
    }
    for (std::size_t slot = 0u; slot < light_offsets.size(); ++slot) {
      if (!light_offsets[slot].has_value()) continue;
      VkDescriptorBufferInfo info = {};
      std::memcpy(&info,
                  static_cast<const std::byte*>(descriptor_data) + *light_offsets[slot],
                  sizeof(info));
      RememberLightArrayDescriptor(descriptor_set, slot, info);
    }
    for (std::size_t slot = 0u; slot < cluster_offsets.size(); ++slot) {
      if (!cluster_offsets[slot].has_value()) continue;
      VkDescriptorBufferInfo info = {};
      std::memcpy(&info, static_cast<const std::byte*>(descriptor_data) + *cluster_offsets[slot], sizeof(info));
      RememberClusterDescriptor(descriptor_set, slot, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, info);
    }
  }

  auto& current = GetCurrentDynamicDescriptorUpdateScope();
  const auto previous = current;
  current = {
      .device = device,
      .template_descriptor_set = descriptor_set,
      .descriptor_update_template = descriptor_update_template,
      .template_data = passed_data,
  };
  state->next_update_descriptor_set_with_template(
      device, descriptor_set, descriptor_update_template, passed_data);
  current = previous;
}

VKAPI_ATTR VkResult VKAPI_CALL LayerObserveBindBufferMemory(
    VkDevice device,
    VkBuffer buffer,
    VkDeviceMemory memory,
    VkDeviceSize memory_offset) {
  auto* state = FindDeviceFast(device);
  if (state == nullptr || state->next_bind_buffer_memory == nullptr) {
    return VK_ERROR_INITIALIZATION_FAILED;
  }
  const VkResult result =
      state->next_bind_buffer_memory(device, buffer, memory, memory_offset);
  if (result == VK_SUCCESS) {
    const std::unique_lock lock(state->mapped_buffer_mutex);
    state->narrow_buffer_bindings[ToOpaque(buffer)] = {
        .memory = memory,
        .offset = memory_offset,
    };
  }
  return result;
}

VKAPI_ATTR VkResult VKAPI_CALL LayerObserveBindBufferMemory2(
    VkDevice device,
    std::uint32_t bind_info_count,
    const VkBindBufferMemoryInfo* bind_infos) {
  auto* state = FindDeviceFast(device);
  if (state == nullptr || state->next_bind_buffer_memory2 == nullptr) {
    return VK_ERROR_EXTENSION_NOT_PRESENT;
  }
  const VkResult result =
      state->next_bind_buffer_memory2(device, bind_info_count, bind_infos);
  if (result == VK_SUCCESS && bind_infos != nullptr) {
    const std::unique_lock lock(state->mapped_buffer_mutex);
    for (std::uint32_t index = 0u; index < bind_info_count; ++index) {
      state->narrow_buffer_bindings[ToOpaque(bind_infos[index].buffer)] = {
          .memory = bind_infos[index].memory,
          .offset = bind_infos[index].memoryOffset,
      };
    }
  }
  return result;
}

VKAPI_ATTR VkResult VKAPI_CALL LayerObserveMapMemory(
    VkDevice device,
    VkDeviceMemory memory,
    VkDeviceSize offset,
    VkDeviceSize size,
    VkMemoryMapFlags flags,
    void** data) {
  auto* state = FindDeviceFast(device);
  if (state == nullptr || state->next_map_memory == nullptr) {
    return VK_ERROR_INITIALIZATION_FAILED;
  }
  const VkResult result =
      state->next_map_memory(device, memory, offset, size, flags, data);
  if (result == VK_SUCCESS && data != nullptr && *data != nullptr) {
    const std::unique_lock lock(state->mapped_buffer_mutex);
    state->narrow_mapped_memories[ToOpaque(memory)] = {
        .pointer = *data,
        .offset = offset,
        .size = size,
    };
  }
  return result;
}

VKAPI_ATTR void VKAPI_CALL LayerObserveUnmapMemory(
    VkDevice device, VkDeviceMemory memory) {
  auto* state = FindDeviceFast(device);
  if (state == nullptr) return;
  {
    const std::unique_lock lock(state->mapped_buffer_mutex);
    const auto mapped = state->narrow_mapped_memories.find(ToOpaque(memory));
    if (mapped != state->narrow_mapped_memories.end()) {
      mapped->second.pointer = nullptr;
    }
  }
  if (state->next_unmap_memory != nullptr) {
    state->next_unmap_memory(device, memory);
  }
}

VKAPI_ATTR void VKAPI_CALL LayerObserveDestroyBuffer(
    VkDevice device,
    VkBuffer buffer,
    const VkAllocationCallbacks* allocator) {
  auto* state = FindDeviceFast(device);
  if (state == nullptr) return;
#ifdef DETROIT_RT_POC
  rt_poc::NoteBufferDestroyed(ToOpaque(buffer));  // research builds: the RT scene's buffer map
#endif
  ForgetLightBuffer(buffer);  // Dec 3 2026 review: the game's light / cluster buffers
  if (state->next_destroy_buffer != nullptr) {
    state->next_destroy_buffer(device, buffer, allocator);
  }
  const std::unique_lock lock(state->mapped_buffer_mutex);
  state->narrow_buffer_bindings.erase(ToOpaque(buffer));
}

VKAPI_ATTR VkResult VKAPI_CALL LayerObserveCreatePipelineLayout(
    VkDevice device,
    const VkPipelineLayoutCreateInfo* create_info,
    const VkAllocationCallbacks* allocator,
    VkPipelineLayout* pipeline_layout) {
  auto* state = FindDeviceFast(device);
  if (state == nullptr || state->next_create_pipeline_layout == nullptr) {
    return VK_ERROR_INITIALIZATION_FAILED;
  }
  const VkResult result =
      state->next_create_pipeline_layout(device, create_info, allocator, pipeline_layout);
  if (result == VK_SUCCESS && create_info != nullptr && pipeline_layout != nullptr
      && *pipeline_layout != VK_NULL_HANDLE) {
    PipelineLayoutState layout = {};
    if (create_info->pSetLayouts != nullptr) {
      layout.set_layouts.assign(
          create_info->pSetLayouts, create_info->pSetLayouts + create_info->setLayoutCount);
    }
    if (create_info->pPushConstantRanges != nullptr) {
      layout.push_constant_ranges.assign(
          create_info->pPushConstantRanges,
          create_info->pPushConstantRanges + create_info->pushConstantRangeCount);
    }
    const std::lock_guard lock(state->tracking_mutex);
    state->sssr_layouts[ToOpaque(*pipeline_layout)] = std::move(layout);
  }
#ifdef DETROIT_RT_POC
  if (result == VK_SUCCESS && pipeline_layout != nullptr) rt_poc::OnPipelineLayoutCreated(*pipeline_layout, create_info);
#endif
  return result;
}

VKAPI_ATTR void VKAPI_CALL LayerObserveDestroyPipelineLayout(
    VkDevice device,
    VkPipelineLayout pipeline_layout,
    const VkAllocationCallbacks* allocator) {
  auto* state = FindDeviceFast(device);
  if (state == nullptr) return;
  {
    const std::lock_guard lock(state->tracking_mutex);
    state->sssr_layouts.erase(ToOpaque(pipeline_layout));
  }
  if (state->next_destroy_pipeline_layout != nullptr) {
    state->next_destroy_pipeline_layout(device, pipeline_layout, allocator);
  }
}

VKAPI_ATTR void VKAPI_CALL LayerObserveFreeMemory(
    VkDevice device,
    VkDeviceMemory memory,
    const VkAllocationCallbacks* allocator) {
  auto* state = FindDeviceFast(device);
  if (state == nullptr) return;
  {
    const std::unique_lock lock(state->mapped_buffer_mutex);
    state->narrow_mapped_memories.erase(ToOpaque(memory));
  }
  if (state->next_free_memory != nullptr) {
    state->next_free_memory(device, memory, allocator);
  }
}

VKAPI_ATTR void VKAPI_CALL LayerUpdateDynamicConstantBufferDescriptorSets(
    VkDevice device,
    std::uint32_t descriptor_write_count,
    const VkWriteDescriptorSet* descriptor_writes,
    std::uint32_t descriptor_copy_count,
    const VkCopyDescriptorSet* descriptor_copies) {
  PFN_vkUpdateDescriptorSets trampoline = nullptr;
  if (fast_command_dispatch_key.load(std::memory_order_acquire)
      == DispatchKey(device)) {
    trampoline = fast_update_descriptor_sets.load(std::memory_order_relaxed);
  }
  if (trampoline == nullptr) {
    auto* state = FindDeviceFast(device);
    if (state != nullptr) trampoline = state->next_update_descriptor_sets;
  }
  if (trampoline == nullptr) return;

  ObservePassDescriptorWrites(descriptor_write_count, descriptor_writes);
  ObserveShadowDescriptorCopies(descriptor_copy_count, descriptor_copies);
#ifdef DETROIT_RT_POC
  rt_poc::OnDescriptorWrites(descriptor_write_count, descriptor_writes, descriptor_copy_count, descriptor_copies);
  // The RT sun shadow takeover test (Dec 8 2026, off by default): the sun shadow maps' sampler becomes ours.
  std::vector<VkWriteDescriptorSet> takeover_writes;
  std::vector<VkDescriptorImageInfo> takeover_images;
  if (rt_poc::SunTakeoverWanted()) {
    descriptor_writes = TakeoverShadowWrites(descriptor_write_count, descriptor_writes, takeover_writes, takeover_images);
  }
#endif

  auto& current = GetCurrentDynamicDescriptorUpdateScope();
  const auto previous = current;
  current = {
      .device = device,
      .write_count = descriptor_write_count,
      .writes = descriptor_writes,
  };
  trampoline(
      device,
      descriptor_write_count,
      descriptor_writes,
      descriptor_copy_count,
      descriptor_copies);
  current = previous;
}

VKAPI_ATTR VkResult VKAPI_CALL LayerBeginCommandBuffer(
    VkCommandBuffer command_buffer, const VkCommandBufferBeginInfo* begin_info) {
  PFN_vkBeginCommandBuffer trampoline = nullptr;
  if (fast_command_dispatch_key.load(std::memory_order_acquire)
      == DispatchKey(command_buffer)) {
    trampoline = fast_begin_command_buffer.load(std::memory_order_relaxed);
  }
  if (trampoline == nullptr) {
    auto* state = FindDeviceFast(command_buffer);
    if (state != nullptr) trampoline = state->next_begin_command_buffer;
  }
  if (trampoline == nullptr) return VK_ERROR_INITIALIZATION_FAILED;
  const VkResult result = trampoline(command_buffer, begin_info);
  if (result == VK_SUCCESS) {
    // ReShade emits reset_command_list before its downstream begin call. Only
    // recycle NGX/scratch state after the driver accepted the new recording.
    renodx::games::detroitbecomehuman::dlss::embedded::
        RecycleFeatureCommandBuffer(ToOpaque(command_buffer));
    ResetComputeBindHistory(command_buffer);
    if (t_graphics_set_one.command_buffer == command_buffer) t_graphics_set_one = {};
    auto& local = GetCurrentThreadComputeCommandState();
    auto next_generation = local.recording_generation + 1u;
    if (next_generation == 0u) next_generation = 1u;
    local = {
        .command_buffer = ToOpaque(command_buffer),
        .begin_flags = begin_info != nullptr ? begin_info->flags : 0u,
        .recording_generation = next_generation,
        .recording_active = true,
    };
  }
  return result;
}

VKAPI_ATTR void VKAPI_CALL LayerCmdBindDescriptorSets(
    VkCommandBuffer command_buffer,
    VkPipelineBindPoint pipeline_bind_point,
    VkPipelineLayout layout,
    std::uint32_t first_set,
    std::uint32_t descriptor_set_count,
    const VkDescriptorSet* descriptor_sets,
    std::uint32_t dynamic_offset_count,
    const std::uint32_t* dynamic_offsets) {
  PFN_vkCmdBindDescriptorSets trampoline = nullptr;
  if (fast_command_dispatch_key.load(std::memory_order_acquire)
      == DispatchKey(command_buffer)) {
    trampoline =
        fast_cmd_bind_descriptor_sets.load(std::memory_order_relaxed);
  }
  if (trampoline == nullptr) {
    auto* state = FindDeviceFast(command_buffer);
    if (state != nullptr) trampoline = state->next_cmd_bind_descriptor_sets;
  }
  if (trampoline == nullptr) return;
  trampoline(
      command_buffer,
      pipeline_bind_point,
      layout,
      first_set,
      descriptor_set_count,
      descriptor_sets,
      dynamic_offset_count,
      dynamic_offsets);

  if (pipeline_bind_point == VK_PIPELINE_BIND_POINT_COMPUTE) {
    RecordComputeBind(
        command_buffer, layout, first_set, descriptor_set_count, descriptor_sets,
        dynamic_offset_count, dynamic_offsets);
  }

  if (pipeline_bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS
      && descriptor_set_count != 0u && descriptor_sets != nullptr) {
    // Remember the bindless set 1 for the game's shadow maps (see PublishContactSun).
    if (first_set <= kShadowTexturesSet
        && kShadowTexturesSet - first_set < descriptor_set_count) {
      t_graphics_set_one = {command_buffer, descriptor_sets[kShadowTexturesSet - first_set]};
    }
#ifdef DETROIT_RT_POC
    rt_poc::OnGraphicsBind(
        command_buffer, layout, first_set, descriptor_set_count, descriptor_sets, dynamic_offset_count,
        dynamic_offsets);
#endif
    ProbePassConstants(
        command_buffer, descriptor_set_count, descriptor_sets,
        dynamic_offset_count, dynamic_offsets);
#ifdef DETROIT_UPSCALER_FSR
    // Frame generation (AMD FSR or NVIDIA DLSS): the main camera's matrices for every frame (step 4d).
    if (CameraSnapshotsWanted()) {
      ProbeCameraSnapshot(
          command_buffer, descriptor_set_count, descriptor_sets, dynamic_offset_count, dynamic_offsets);
    }
#endif
  }

  if (!runtime_command_tracking_enabled.load(std::memory_order_acquire)) return;

  if (pipeline_bind_point != VK_PIPELINE_BIND_POINT_COMPUTE
      || first_set != DETROIT_DLSS_TAA_DESCRIPTOR_SET
      || descriptor_set_count == 0u || descriptor_sets == nullptr
      || dynamic_offset_count != 1u || dynamic_offsets == nullptr) {
    return;
  }
  auto& local = GetCurrentThreadComputeCommandState();
  if (!local.recording_active
      || local.command_buffer != ToOpaque(command_buffer)) {
    return;
  }
  local.descriptor_layout = layout;
  local.descriptor_set = descriptor_sets[0u];
  local.constants_dynamic_offset = dynamic_offsets[0u];
  local.descriptor_bound_after_begin = true;
  local.evaluation_claimed = false;
}


PFN_vkVoidFunction FindTrackedDeviceFunction(const char* name) {
#ifdef DETROIT_RT_POC
  // Ray-tracing proof of concept: descriptor set layouts (only with RtPoc=1). It asks the albedo output first.
  if (const auto poc = rt_poc::FindDeviceFunction(name); poc != nullptr) return poc;
#else
  // The albedo output (Material Colors): its pipeline, render pass and framebuffer hooks, only while it is on.
  if (const auto albedo = albedo_probe::FindDeviceFunction(name); albedo != nullptr) return albedo;
#endif
  // Layout tracking must be live before the game creates its layouts, so these
  // two are not gated on native_command_hooks_installed.
  if (std::strcmp(name, "vkCreatePipelineLayout") == 0) {
    return reinterpret_cast<PFN_vkVoidFunction>(&LayerObserveCreatePipelineLayout);
  }
  if (std::strcmp(name, "vkDestroyPipelineLayout") == 0) {
    return reinterpret_cast<PFN_vkVoidFunction>(&LayerObserveDestroyPipelineLayout);
  }
  if (!native_command_hooks_installed.load(std::memory_order_acquire)) {
    return nullptr;
  }
  if (std::strcmp(name, "vkBeginCommandBuffer") == 0) {
    return reinterpret_cast<PFN_vkVoidFunction>(&LayerBeginCommandBuffer);
  }
  if (std::strcmp(name, "vkCmdBindDescriptorSets") == 0) {
    return reinterpret_cast<PFN_vkVoidFunction>(&LayerCmdBindDescriptorSets);
  }
  if (std::strcmp(name, "vkUpdateDescriptorSets") == 0) {
    return reinterpret_cast<PFN_vkVoidFunction>(
        &LayerUpdateDynamicConstantBufferDescriptorSets);
  }
  if (std::strcmp(name, "vkCreateDescriptorUpdateTemplate") == 0
      || std::strcmp(name, "vkCreateDescriptorUpdateTemplateKHR") == 0) {
    return reinterpret_cast<PFN_vkVoidFunction>(
        &LayerCreateDynamicDescriptorUpdateTemplate);
  }
  if (std::strcmp(name, "vkDestroyDescriptorUpdateTemplate") == 0
      || std::strcmp(name, "vkDestroyDescriptorUpdateTemplateKHR") == 0) {
    return reinterpret_cast<PFN_vkVoidFunction>(
        &LayerDestroyDynamicDescriptorUpdateTemplate);
  }
  if (std::strcmp(name, "vkUpdateDescriptorSetWithTemplate") == 0
      || std::strcmp(name, "vkUpdateDescriptorSetWithTemplateKHR") == 0) {
    return reinterpret_cast<PFN_vkVoidFunction>(
        &LayerUpdateDynamicDescriptorSetWithTemplate);
  }
  if (std::strcmp(name, "vkBindBufferMemory") == 0) {
    return reinterpret_cast<PFN_vkVoidFunction>(&LayerObserveBindBufferMemory);
  }
  if (std::strcmp(name, "vkBindBufferMemory2") == 0
      || std::strcmp(name, "vkBindBufferMemory2KHR") == 0) {
    return reinterpret_cast<PFN_vkVoidFunction>(&LayerObserveBindBufferMemory2);
  }
  if (std::strcmp(name, "vkMapMemory") == 0) {
    return reinterpret_cast<PFN_vkVoidFunction>(&LayerObserveMapMemory);
  }
  if (std::strcmp(name, "vkUnmapMemory") == 0) {
    return reinterpret_cast<PFN_vkVoidFunction>(&LayerObserveUnmapMemory);
  }
  if (std::strcmp(name, "vkDestroyBuffer") == 0) {
    return reinterpret_cast<PFN_vkVoidFunction>(&LayerObserveDestroyBuffer);
  }
  if (std::strcmp(name, "vkFreeMemory") == 0) {
    return reinterpret_cast<PFN_vkVoidFunction>(&LayerObserveFreeMemory);
  }
  return nullptr;
}

void DETROIT_DLSS_CALL BridgeShutdown() {
  const auto state = GetActiveDevice();
  if (state != nullptr) RequestNgxShutdown(state.get());
}

std::mutex bootstrap_detail_mutex;
std::string bootstrap_detail = "First-run setup";

void SetBootstrapStatus(BootstrapStatus status, std::string detail) {
  const std::lock_guard lock(bootstrap_detail_mutex);
  if (bootstrap_status.load(std::memory_order_relaxed) == status
      && bootstrap_detail == detail) {
    return;
  }
  bootstrap_detail = std::move(detail);
  bootstrap_status.store(status, std::memory_order_release);
  bootstrap_status_revision.fetch_add(1u, std::memory_order_release);
}

std::shared_ptr<InstanceState> EnsureInstanceState(VkInstance instance) {
  if (instance == VK_NULL_HANDLE || reshade_get_instance_proc_addr == nullptr) return nullptr;
  if (const auto existing = FindInstance(instance); existing != nullptr) return existing;
  auto state = std::make_shared<InstanceState>();
  state->instance = instance;
  state->next_get_instance_proc_addr = reshade_get_instance_proc_addr;
  state->ngx_extensions_enabled = false;
  const std::lock_guard lock(state_mutex);
  const auto [iterator, inserted] = instances.emplace(DispatchKey(instance), state);
  return inserted ? state : iterator->second;
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL HookGetDeviceProcAddr(
    VkDevice device, const char* name);
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL HookGetInstanceProcAddr(
    VkInstance instance, const char* name);

// [renodx-preset1] FrameGeneration at startup (defined with the frame generation queues).
int FrameGenerationChoiceAtStartup();
constexpr int kFrameGenerationAmd = 1;
constexpr int kFrameGenerationNvidia = 2;

VKAPI_ATTR VkResult VKAPI_CALL HookCreateInstance(
    const VkInstanceCreateInfo* create_info,
    const VkAllocationCallbacks* allocator,
    VkInstance* instance) {
  Trace("HookCreateInstance: enter");
  if (create_info == nullptr || instance == nullptr) return VK_ERROR_INITIALIZATION_FAILED;
  if (reshade_create_instance == nullptr) return VK_ERROR_INITIALIZATION_FAILED;

  bool ngx_extensions_enabled = false;
  std::vector<std::string> extension_storage;
  std::vector<const char*> enabled_extensions;
  VkInstanceCreateInfo amended_create_info = *create_info;
  if (cached_extensions_ready.load(std::memory_order_acquire)) {
    std::vector<std::string> required;
    ngx_extensions_enabled = ReadCachedNgxExtensions(true, &required)
                             && BuildCachedExtensionList(
                                 create_info->enabledExtensionCount,
                                 create_info->ppEnabledExtensionNames,
                                 required,
                                 &extension_storage,
                                 &enabled_extensions);
    if (ngx_extensions_enabled) {
      amended_create_info.enabledExtensionCount =
          static_cast<std::uint32_t>(enabled_extensions.size());
      amended_create_info.ppEnabledExtensionNames = enabled_extensions.data();
    }
    Trace(ngx_extensions_enabled ? "HookCreateInstance: NGX extensions appended"
                                 : "HookCreateInstance: invalid cache; native fallback");
  }

  // NVIDIA DLSS frame generation (Streamline): the instance asks for Vulkan 1.3 and the
  // external memory / semaphore capability extensions, as Streamline's own vkCreateInstance
  // does (its code uses Vulkan 1.3 function names). If the driver refuses, the game's own
  // request is used and NVIDIA DLSS stays off.
  const std::uint32_t requested_api_version =
      create_info->pApplicationInfo != nullptr && create_info->pApplicationInfo->apiVersion != 0u
          ? create_info->pApplicationInfo->apiVersion
          : VK_API_VERSION_1_0;
  std::uint32_t api_version = requested_api_version;
  const VkInstanceCreateInfo fallback_create_info = amended_create_info;
  VkApplicationInfo streamline_application_info = {};
  std::vector<const char*> streamline_extensions;
  bool streamline_changes = false;
  if (FrameGenerationChoiceAtStartup() == kFrameGenerationNvidia) {
    if (requested_api_version < VK_API_VERSION_1_3) {
      if (create_info->pApplicationInfo != nullptr) {
        streamline_application_info = *create_info->pApplicationInfo;
      } else {
        streamline_application_info.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
      }
      streamline_application_info.apiVersion = VK_API_VERSION_1_3;
      amended_create_info.pApplicationInfo = &streamline_application_info;
      api_version = VK_API_VERSION_1_3;
      streamline_changes = true;
    }
    if (amended_create_info.ppEnabledExtensionNames != nullptr) {
      streamline_extensions.assign(
          amended_create_info.ppEnabledExtensionNames,
          amended_create_info.ppEnabledExtensionNames + amended_create_info.enabledExtensionCount);
    }
    for (const char* wanted :
         {VK_KHR_EXTERNAL_MEMORY_CAPABILITIES_EXTENSION_NAME, VK_KHR_EXTERNAL_SEMAPHORE_CAPABILITIES_EXTENSION_NAME}) {
      const bool present = std::any_of(
          streamline_extensions.begin(), streamline_extensions.end(), [wanted](const char* name) {
            return name != nullptr && std::strcmp(name, wanted) == 0;
          });
      if (!present) {
        streamline_extensions.push_back(wanted);
        streamline_changes = true;
      }
    }
    amended_create_info.enabledExtensionCount = static_cast<std::uint32_t>(streamline_extensions.size());
    amended_create_info.ppEnabledExtensionNames = streamline_extensions.data();
  }

  loaded_early.store(true, std::memory_order_release);
  VkResult result = reshade_create_instance(&amended_create_info, allocator, instance);
  if (result != VK_SUCCESS && streamline_changes) {
    reshade::log::message(
        reshade::log::level::warning,
        std::format(
            "Detroit FG: NVIDIA DLSS: the driver refused the Vulkan 1.3 instance (result {}); using the "
            "game's own request, so NVIDIA DLSS stays off.",
            static_cast<int>(result))
            .c_str());
    amended_create_info = fallback_create_info;
    api_version = requested_api_version;
    streamline_changes = false;
    result = reshade_create_instance(&amended_create_info, allocator, instance);
  }
  if (result == VK_SUCCESS) {
    auto state = std::make_shared<InstanceState>();
    state->instance = *instance;
    state->next_get_instance_proc_addr = reshade_get_instance_proc_addr;
    state->ngx_extensions_enabled = ngx_extensions_enabled;
    state->api_version = api_version;
    if (FrameGenerationChoiceAtStartup() == kFrameGenerationNvidia
        && amended_create_info.ppEnabledExtensionNames != nullptr) {
      for (std::uint32_t i = 0u; i < amended_create_info.enabledExtensionCount; ++i) {
        const char* name = amended_create_info.ppEnabledExtensionNames[i];
        if (name == nullptr) continue;
        if (!state->enabled_extensions.empty()) state->enabled_extensions += ' ';
        state->enabled_extensions += name;
      }
      if (streamline_changes) {
        reshade::log::message(
            reshade::log::level::info,
            std::format(
                "Detroit FG: NVIDIA DLSS: Vulkan instance created for version {}.{} (the game asks for {}.{}), "
                "with {} extensions: {}.",
                VK_API_VERSION_MAJOR(api_version),
                VK_API_VERSION_MINOR(api_version),
                VK_API_VERSION_MAJOR(requested_api_version),
                VK_API_VERSION_MINOR(requested_api_version),
                amended_create_info.enabledExtensionCount,
                state->enabled_extensions)
                .c_str());
      }
    }
    const std::lock_guard lock(state_mutex);
    instances[DispatchKey(*instance)] = std::move(state);
  }
  return result;
}

VKAPI_ATTR void VKAPI_CALL HookDestroyInstance(
    VkInstance instance,
    const VkAllocationCallbacks* allocator) {
  const auto state = FindInstance(instance);
  if (state == nullptr) return;
  const auto trampoline = reinterpret_cast<PFN_vkDestroyInstance>(
      state->next_get_instance_proc_addr(instance, "vkDestroyInstance"));
  {
    const std::lock_guard lock(state_mutex);
    instances.erase(DispatchKey(instance));
  }
  if (trampoline != nullptr) trampoline(instance, allocator);
}

// ---- Frame generation queues (phase 2) ------------------------------------------
// AMD FSR Frame Generation's swapchain presents from a queue of its own and acquires
// images on another, next to the game's queue. With FrameGeneration on at startup
// ([renodx-preset1] FrameGeneration=1) both are chosen here, before the device exists:
// a spare queue of a fitting family is added to the game's request; when the GPU has
// none left (on NVIDIA Detroit asks for every graphics and compute queue), one the game
// creates is borrowed, the highest index, as the game submits to the lowest ones. With
// FrameGeneration off nothing here runs and the game's request is passed on unchanged.
struct FrameGenerationQueueChoice {
  bool valid = false;
  std::uint32_t family = 0u;
  std::uint32_t index = 0u;
  bool added = false;  // false: borrowed from the game's own queues
};

struct FrameGenerationQueuePlan {
  FrameGenerationQueueChoice present;
  FrameGenerationQueueChoice acquire;
  bool added_any = false;
};

// [renodx-preset1] FrameGeneration, read once: 0 off, 1 AMD FSR, 2 NVIDIA DLSS
// (fg_streamline.hpp). addon.cpp reads the same key the same way for its overlay.
int FrameGenerationChoiceAtStartup() {
  static const int choice = [] {
    float value = 0.f;
    (void)reshade::get_config_value(nullptr, "renodx-preset1", "FrameGeneration", value);
    return value >= 1.5f ? kFrameGenerationNvidia : value >= 0.5f ? kFrameGenerationAmd : 0;
  }();
  return choice;
}

// AMD FSR frame generation (everything in this section and fg_swapchain.hpp).
bool FrameGenerationRequestedAtStartup() {
  return FrameGenerationChoiceAtStartup() == kFrameGenerationAmd;
}

std::string DescribeFrameGenerationQueue(const char* role, const FrameGenerationQueueChoice& choice) {
  if (!choice.valid) return std::format("{} none found", role);
  return std::format(
      "{} f{}i{} ({})",
      role,
      choice.family,
      choice.index,
      choice.added ? "added" : "borrowed from the game's queues");
}

// Fills `queue_infos` (and `priority_storage`, which they point into) with the game's
// queue requests plus any added queue. Returns the chosen queues.
FrameGenerationQueuePlan PlanFrameGenerationQueues(
    VkInstance instance,
    VkPhysicalDevice physical_device,
    const VkDeviceCreateInfo& create_info,
    std::vector<VkDeviceQueueCreateInfo>* queue_infos,
    std::vector<std::vector<float>>* priority_storage) {
  FrameGenerationQueuePlan plan;
  if (reshade_get_instance_proc_addr == nullptr || create_info.pQueueCreateInfos == nullptr) {
    return plan;
  }
  using GetWin32PresentationSupport = VkBool32(VKAPI_PTR*)(VkPhysicalDevice, std::uint32_t);
  const auto get_families = reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(
      reshade_get_instance_proc_addr(instance, "vkGetPhysicalDeviceQueueFamilyProperties"));
  const auto get_present_support = reinterpret_cast<GetWin32PresentationSupport>(
      reshade_get_instance_proc_addr(instance, "vkGetPhysicalDeviceWin32PresentationSupportKHR"));
  if (get_families == nullptr || get_present_support == nullptr) return plan;

  std::uint32_t family_count = 0u;
  get_families(physical_device, &family_count, nullptr);
  std::vector<VkQueueFamilyProperties> families(family_count);
  get_families(physical_device, &family_count, families.data());
  families.resize(family_count);
  if (families.empty()) return plan;

  // The game's request, copied so queues can be appended.
  queue_infos->assign(
      create_info.pQueueCreateInfos, create_info.pQueueCreateInfos + create_info.queueCreateInfoCount);
  priority_storage->assign(queue_infos->size(), {});
  std::vector<std::uint32_t> used(family_count, 0u);      // queues the game asks for
  std::vector<std::int32_t> plain_info(family_count, -1);  // its unflagged request per family
  for (std::size_t i = 0u; i < queue_infos->size(); ++i) {
    const auto& info = (*queue_infos)[i];
    if (info.queueFamilyIndex >= family_count) continue;
    used[info.queueFamilyIndex] += info.queueCount;
    if (info.flags == 0u && plain_info[info.queueFamilyIndex] < 0) {
      plain_info[info.queueFamilyIndex] = static_cast<std::int32_t>(i);
    }
  }

  const auto flags_of = [&families](std::uint32_t family) { return families[family].queueFlags; };
  const auto can_present = [&](std::uint32_t family) {
    return get_present_support(physical_device, family) != VK_FALSE;
  };
  const auto spare = [&](std::uint32_t family) {
    return families[family].queueCount > used[family] ? families[family].queueCount - used[family]
                                                       : 0u;
  };
  const auto add_queue = [&](std::uint32_t family) -> FrameGenerationQueueChoice {
    std::uint32_t index = 0u;
    if (plain_info[family] >= 0) {
      auto& info = (*queue_infos)[static_cast<std::size_t>(plain_info[family])];
      auto& priorities = (*priority_storage)[static_cast<std::size_t>(plain_info[family])];
      if (priorities.empty()) {
        priorities.assign(info.pQueuePriorities, info.pQueuePriorities + info.queueCount);
      }
      index = info.queueCount;
      priorities.push_back(1.f);
      ++info.queueCount;
    } else {
      VkDeviceQueueCreateInfo info = {};
      info.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
      info.queueFamilyIndex = family;
      info.queueCount = 1u;
      plain_info[family] = static_cast<std::int32_t>(queue_infos->size());
      queue_infos->push_back(info);
      priority_storage->push_back({1.f});
    }
    ++used[family];
    plan.added_any = true;
    return {.valid = true, .family = family, .index = index, .added = true};
  };
  // Borrow the game's highest unflagged queue of `family`, keeping `avoid` free.
  const auto borrow_queue = [&](std::uint32_t family,
                                const FrameGenerationQueueChoice& avoid) -> FrameGenerationQueueChoice {
    if (plain_info[family] < 0) return {};
    const auto count = (*queue_infos)[static_cast<std::size_t>(plain_info[family])].queueCount;
    // Never the game's first queue of a family, which is the one it submits to.
    for (std::uint32_t index = count; index-- > 1u;) {
      if (avoid.valid && avoid.family == family && avoid.index == index) continue;
      return {.valid = true, .family = family, .index = index, .added = false};
    }
    return {};
  };
  const auto has = [](VkQueueFlags flags, VkQueueFlags bits) { return (flags & bits) == bits; };
  constexpr VkQueueFlags kGraphicsCompute = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT;

  // Present queue: a graphics family that can present, else a compute family; added
  // when there is a spare queue, otherwise borrowed.
  for (int pass = 0; pass < 4 && !plan.present.valid; ++pass) {
    for (std::uint32_t family = 0u; family < family_count && !plan.present.valid; ++family) {
      const VkQueueFlags flags = flags_of(family);
      const bool graphics = has(flags, kGraphicsCompute);
      const bool compute = !graphics && has(flags, VK_QUEUE_COMPUTE_BIT);
      if (!(pass % 2 == 0 ? graphics : compute) || !can_present(family)) continue;
      if (pass < 2) {
        if (spare(family) > 0u) plan.present = add_queue(family);
      } else {
        plan.present = borrow_queue(family, {});
      }
    }
  }

  // Image acquire queue: no capability needed. A plain transfer family first (no video
  // or optical-flow bits), then any family without graphics or compute, then any.
  const auto plain_transfer = [&](std::uint32_t family) {
    const VkQueueFlags flags = flags_of(family);
    return (flags & ~(VK_QUEUE_TRANSFER_BIT | VK_QUEUE_SPARSE_BINDING_BIT)) == 0u
           && has(flags, VK_QUEUE_TRANSFER_BIT);
  };
  const auto no_graphics_or_compute = [&](std::uint32_t family) {
    return (flags_of(family) & kGraphicsCompute) == 0u;
  };
  for (int pass = 0; pass < 6 && !plan.acquire.valid; ++pass) {
    for (std::uint32_t family = 0u; family < family_count && !plan.acquire.valid; ++family) {
      const bool kind = pass % 3 == 0 ? plain_transfer(family)
                        : pass % 3 == 1 ? no_graphics_or_compute(family)
                                        : true;
      if (!kind) continue;
      if (pass < 3) {
        if (spare(family) > 0u) plan.acquire = add_queue(family);
      } else {
        plan.acquire = borrow_queue(family, plan.present);
      }
    }
  }

  for (std::size_t i = 0u; i < queue_infos->size(); ++i) {
    if (!(*priority_storage)[i].empty()) {
      (*queue_infos)[i].pQueuePriorities = (*priority_storage)[i].data();
    }
  }
  return plan;
}

// AMD's frame generation swapchain uses timeline semaphores. With frame generation on,
// the device gets VK_KHR_timeline_semaphore and the timelineSemaphore feature (in the
// game's own Vulkan 1.2 / timeline features struct when it has one, which is restored
// after vkCreateDevice; otherwise in a struct put in front of its chain).
struct TimelineSemaphoreAmendment {
  std::vector<const char*> extensions;
  VkPhysicalDeviceTimelineSemaphoreFeatures added_feature = {};
  VkBool32* patched_feature = nullptr;
  VkBool32 patched_original = VK_FALSE;
  void Restore() {
    if (patched_feature != nullptr) {
      *patched_feature = patched_original;
      patched_feature = nullptr;
    }
  }
};

bool AmendForTimelineSemaphores(
    VkInstance instance,
    VkPhysicalDevice physical_device,
    VkDeviceCreateInfo* info,
    TimelineSemaphoreAmendment* amendment) {
  if (reshade_get_instance_proc_addr == nullptr) return false;
  auto get_features = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(
      reshade_get_instance_proc_addr(instance, "vkGetPhysicalDeviceFeatures2"));
  if (get_features == nullptr) {
    get_features = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(
        reshade_get_instance_proc_addr(instance, "vkGetPhysicalDeviceFeatures2KHR"));
  }
  if (get_features == nullptr) return false;
  VkPhysicalDeviceTimelineSemaphoreFeatures supported = {};
  supported.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES;
  VkPhysicalDeviceFeatures2 features = {};
  features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
  features.pNext = &supported;
  get_features(physical_device, &features);
  if (supported.timelineSemaphore == VK_FALSE
      || !PhysicalDeviceSupportsRequiredExtensions(
          reshade_get_instance_proc_addr,
          instance,
          physical_device,
          {VK_KHR_TIMELINE_SEMAPHORE_EXTENSION_NAME})) {
    return false;
  }

  amendment->extensions.assign(
      info->ppEnabledExtensionNames, info->ppEnabledExtensionNames + info->enabledExtensionCount);
  const bool has_extension = std::any_of(
      amendment->extensions.begin(), amendment->extensions.end(), [](const char* name) {
        return name != nullptr && std::strcmp(name, VK_KHR_TIMELINE_SEMAPHORE_EXTENSION_NAME) == 0;
      });
  if (!has_extension) amendment->extensions.push_back(VK_KHR_TIMELINE_SEMAPHORE_EXTENSION_NAME);
  info->enabledExtensionCount = static_cast<std::uint32_t>(amendment->extensions.size());
  info->ppEnabledExtensionNames = amendment->extensions.data();

  for (auto* next = static_cast<const VkBaseInStructure*>(info->pNext); next != nullptr;
       next = next->pNext) {
    VkBool32* feature = nullptr;
    if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES) {
      feature = &reinterpret_cast<VkPhysicalDeviceVulkan12Features*>(
                     const_cast<VkBaseInStructure*>(next))->timelineSemaphore;
    } else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES) {
      feature = &reinterpret_cast<VkPhysicalDeviceTimelineSemaphoreFeatures*>(
                     const_cast<VkBaseInStructure*>(next))->timelineSemaphore;
    }
    if (feature == nullptr) continue;
    if (*feature == VK_FALSE) {
      amendment->patched_feature = feature;
      amendment->patched_original = *feature;
      *feature = VK_TRUE;
    }
    return true;
  }
  amendment->added_feature.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES;
  amendment->added_feature.pNext = const_cast<void*>(info->pNext);
  amendment->added_feature.timelineSemaphore = VK_TRUE;
  info->pNext = &amendment->added_feature;
  return true;
}

// Frame generation diagnostics (FrameGeneration on only): NVIDIA's GPU checkpoints and
// the device fault report, so a GPU crash ("device lost") can say which step the GPU was
// in. Each is added only when the GPU supports it. `amendment->extensions` is the list
// `info` already points at (AmendForTimelineSemaphores); `diagnostics` must outlive the
// vkCreateDevice call.
struct FrameGenerationDiagnostics {
  VkPhysicalDeviceFaultFeaturesEXT fault = {};
  bool checkpoints = false;
  bool device_fault = false;
};

void AmendForFrameGenerationDiagnostics(
    VkInstance instance,
    VkPhysicalDevice physical_device,
    VkDeviceCreateInfo* info,
    TimelineSemaphoreAmendment* amendment,
    FrameGenerationDiagnostics* diagnostics) {
  if (reshade_get_instance_proc_addr == nullptr) return;
  const auto add = [amendment](const char* name) {
    const bool present = std::any_of(
        amendment->extensions.begin(), amendment->extensions.end(), [name](const char* entry) {
          return entry != nullptr && std::strcmp(entry, name) == 0;
        });
    if (!present) amendment->extensions.push_back(name);
  };
  if (PhysicalDeviceSupportsRequiredExtensions(
          reshade_get_instance_proc_addr,
          instance,
          physical_device,
          {VK_NV_DEVICE_DIAGNOSTIC_CHECKPOINTS_EXTENSION_NAME})) {
    add(VK_NV_DEVICE_DIAGNOSTIC_CHECKPOINTS_EXTENSION_NAME);
    diagnostics->checkpoints = true;
  }
  auto get_features = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(
      reshade_get_instance_proc_addr(instance, "vkGetPhysicalDeviceFeatures2"));
  if (get_features == nullptr) {
    get_features = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(
        reshade_get_instance_proc_addr(instance, "vkGetPhysicalDeviceFeatures2KHR"));
  }
  bool fault_chained = false;
  for (auto* next = static_cast<const VkBaseInStructure*>(info->pNext); next != nullptr; next = next->pNext) {
    if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_EXT) fault_chained = true;
  }
  if (get_features != nullptr && !fault_chained
      && PhysicalDeviceSupportsRequiredExtensions(
          reshade_get_instance_proc_addr, instance, physical_device, {VK_EXT_DEVICE_FAULT_EXTENSION_NAME})) {
    VkPhysicalDeviceFaultFeaturesEXT supported = {};
    supported.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_EXT;
    VkPhysicalDeviceFeatures2 features = {};
    features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    features.pNext = &supported;
    get_features(physical_device, &features);
    if (supported.deviceFault == VK_TRUE) {
      add(VK_EXT_DEVICE_FAULT_EXTENSION_NAME);
      diagnostics->fault.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_EXT;
      diagnostics->fault.pNext = const_cast<void*>(info->pNext);
      diagnostics->fault.deviceFault = VK_TRUE;
      diagnostics->fault.deviceFaultVendorBinary = VK_FALSE;
      info->pNext = &diagnostics->fault;
      diagnostics->device_fault = true;
    }
  }
  info->enabledExtensionCount = static_cast<std::uint32_t>(amendment->extensions.size());
  info->ppEnabledExtensionNames = amendment->extensions.data();
}

// The loader's link to the next layer, which each layer advances in place while creating
// the device. Restored before a retry.
VkLayerDeviceCreateInfo* FindDeviceLayerLink(const VkDeviceCreateInfo& create_info) {
  for (auto* next = static_cast<const VkBaseInStructure*>(create_info.pNext); next != nullptr;
       next = next->pNext) {
    if (next->sType != VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO) continue;
    auto* link = reinterpret_cast<VkLayerDeviceCreateInfo*>(const_cast<VkBaseInStructure*>(next));
    if (link->function == VK_LAYER_LINK_INFO) return link;
  }
  return nullptr;
}

// The loader's callback that writes its own data into a dispatchable handle (queue,
// command buffer) that a layer obtained below the loader's entry points. Layers below
// (and the loader's own functions) read that data; without it they see the driver's
// 0x01CDC0DE marker instead.
PFN_vkSetDeviceLoaderData FindDeviceLoaderDataCallback(const VkDeviceCreateInfo& create_info) {
  for (auto* next = static_cast<const VkBaseInStructure*>(create_info.pNext); next != nullptr;
       next = next->pNext) {
    if (next->sType != VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO) continue;
    const auto* info = reinterpret_cast<const VkLayerDeviceCreateInfo*>(next);
    if (info->function == VK_LOADER_DATA_CALLBACK) return info->u.pfnSetDeviceLoaderData;
  }
  return nullptr;
}

// Frame generation groundwork, phase 1 (log only, see fg_probe.hpp): the GPU, its
// queue families and which of them can present, and the queues the game created.
// Queries only; logged by the effects add-on at the next present.
void RecordFrameGenerationDeviceProbe(
    VkInstance instance,
    VkPhysicalDevice physical_device,
    VkDevice device,
    const VkDeviceCreateInfo* create_info,
    VkQueue graphics_queue,
    std::string_view frame_generation_text) {
  namespace fg_probe = renodx::games::detroitbecomehuman::dlss::fg_probe;
  if constexpr (!fg_probe::kEnabled) return;
  if (reshade_get_instance_proc_addr == nullptr || reshade_get_device_proc_addr == nullptr
      || create_info == nullptr) {
    return;
  }
  using GetWin32PresentationSupport = VkBool32(VKAPI_PTR*)(VkPhysicalDevice, std::uint32_t);
  const auto get_properties = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(
      reshade_get_instance_proc_addr(instance, "vkGetPhysicalDeviceProperties"));
  const auto get_families = reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(
      reshade_get_instance_proc_addr(instance, "vkGetPhysicalDeviceQueueFamilyProperties"));
  const auto get_present_support = reinterpret_cast<GetWin32PresentationSupport>(
      reshade_get_instance_proc_addr(instance, "vkGetPhysicalDeviceWin32PresentationSupportKHR"));
  const auto get_device_queue = reinterpret_cast<PFN_vkGetDeviceQueue>(
      reshade_get_device_proc_addr(device, "vkGetDeviceQueue"));

  std::string text = "Detroit FG probe: GPU ";
  if (get_properties != nullptr) {
    VkPhysicalDeviceProperties properties = {};
    get_properties(physical_device, &properties);
    properties.deviceName[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE - 1u] = '\0';
    text += std::format(
        "{} (vendor 0x{:04X}, driver 0x{:08X}, Vulkan {}.{}.{})",
        properties.deviceName,
        properties.vendorID,
        properties.driverVersion,
        VK_API_VERSION_MAJOR(properties.apiVersion),
        VK_API_VERSION_MINOR(properties.apiVersion),
        VK_API_VERSION_PATCH(properties.apiVersion));
  } else {
    text += "(properties unavailable)";
  }

  text += "; queue families:";
  if (get_families != nullptr) {
    std::uint32_t family_count = 0u;
    get_families(physical_device, &family_count, nullptr);
    std::vector<VkQueueFamilyProperties> families(family_count);
    get_families(physical_device, &family_count, families.data());
    families.resize(family_count);
    for (std::uint32_t family = 0u; family < family_count; ++family) {
      const VkQueueFlags flags = families[family].queueFlags;
      std::string kinds;
      const auto add_kind = [&kinds](const char* kind) {
        if (!kinds.empty()) kinds += "+";
        kinds += kind;
      };
      if ((flags & VK_QUEUE_GRAPHICS_BIT) != 0u) add_kind("graphics");
      if ((flags & VK_QUEUE_COMPUTE_BIT) != 0u) add_kind("compute");
      if ((flags & VK_QUEUE_TRANSFER_BIT) != 0u) add_kind("transfer");
      if ((flags & VK_QUEUE_SPARSE_BINDING_BIT) != 0u) add_kind("sparse");
      if (kinds.empty()) kinds = "other";
      const char* present = "unknown";
      if (get_present_support != nullptr) {
        present = get_present_support(physical_device, family) != VK_FALSE ? "yes" : "no";
      }
      text += std::format(
          " [{}] {} (flags 0x{:X}) x{} present={};",
          family,
          kinds,
          static_cast<std::uint32_t>(flags),
          families[family].queueCount,
          present);
    }
  } else {
    text += " (unavailable);";
  }

  text += " the game creates:";
  std::array<fg_probe::QueueEntry, fg_probe::kMaxQueues> entries = {};
  std::size_t entry_count = 0u;
  for (std::uint32_t info = 0u; info < create_info->queueCreateInfoCount; ++info) {
    const auto& queue_info = create_info->pQueueCreateInfos[info];
    text += std::format(
        " family {} x{}{};",
        queue_info.queueFamilyIndex,
        queue_info.queueCount,
        queue_info.flags != 0u ? std::format(" (flags 0x{:X})", queue_info.flags) : "");
    // Protected queues need vkGetDeviceQueue2; Detroit is not expected to use them.
    if (get_device_queue == nullptr || queue_info.flags != 0u) continue;
    for (std::uint32_t index = 0u;
         index < queue_info.queueCount && entry_count < entries.size();
         ++index) {
      VkQueue queue = VK_NULL_HANDLE;
      get_device_queue(device, queue_info.queueFamilyIndex, index, &queue);
      if (queue == VK_NULL_HANDLE) continue;
      entries[entry_count++] = {
          .queue = reinterpret_cast<std::uint64_t>(queue),
          .family = queue_info.queueFamilyIndex,
          .index = index,
      };
    }
  }
  std::string extension_names;
  for (std::uint32_t i = 0u; i < create_info->enabledExtensionCount; ++i) {
    if (create_info->ppEnabledExtensionNames == nullptr
        || create_info->ppEnabledExtensionNames[i] == nullptr) {
      continue;
    }
    if (!extension_names.empty()) extension_names += " ";
    extension_names += create_info->ppEnabledExtensionNames[i];
  }
  text += std::format(
      " {} extension(s) enabled ({}); frame generation: {}",
      create_info->enabledExtensionCount,
      extension_names,
      frame_generation_text);
  fg_probe::SetDeviceInfo(
      std::move(text), entries.data(), entry_count, reinterpret_cast<std::uint64_t>(graphics_queue));
}

// ---- NVIDIA DLSS frame generation (Streamline): the device request ---------------
// Streamline's extensions, features and queues are added the way Streamline's own
// vkCreateDevice adds them (ReShade, below, follows the same rule): features go into the
// game's Vulkan 1.2 / 1.3 feature structs when it has them; one by one when the game
// names features one by one; otherwise into new Vulkan 1.2 / 1.3 structs. The game's own
// structs that are changed are put back after vkCreateDevice.
// Queues: Detroit asks for every graphics and compute queue there is, so Streamline's are
// borrowed (the highest indexes, as AMD's present queue), and native optical flow needs
// index 0 of the optical flow family, which Detroit also creates and uses. All of them are
// shared, and locked per call below ReShade (fg_swapchain.cpp, "Shared queues").
struct StreamlineQueue {
  bool valid = false;
  std::uint32_t family = 0u;
  std::uint32_t index = 0u;
  std::uint32_t flags = 0u;
  bool added = false;  // false: borrowed from the game's own queues
};

struct StreamlineDeviceAmendment {
  std::vector<std::string> extension_names;
  std::vector<const char*> extensions;
  std::vector<VkDeviceQueueCreateInfo> queue_infos;
  std::vector<std::vector<float>> priorities;
  VkPhysicalDeviceVulkan12Features vulkan12 = {};
  VkPhysicalDeviceVulkan13Features vulkan13 = {};
  VkPhysicalDeviceTimelineSemaphoreFeatures timeline = {};
  VkPhysicalDeviceBufferDeviceAddressFeatures buffer_device_address = {};
  VkPhysicalDeviceSynchronization2Features synchronization2 = {};
  VkPhysicalDeviceOpticalFlowFeaturesNV optical_flow = {};
  std::vector<std::pair<VkBool32*, VkBool32>> patched;  // the game's structs, put back after
  StreamlineQueue graphics;
  StreamlineQueue compute;
  StreamlineQueue optical_flow_queue;
  bool native_optical_flow = false;
  std::string text;  // for the log
  void Restore() {
    for (auto& [feature, original] : patched) *feature = original;
    patched.clear();
  }
};

std::string StreamlineQueueText(const char* role, const StreamlineQueue& queue) {
  if (!queue.valid) return std::format("{} none", role);
  return std::format("{} f{}i{} ({})", role, queue.family, queue.index, queue.added ? "added" : "shared with the game");
}

// Applies `needs` to `info` (whose extension list and queue list are replaced by ones in
// `amendment`). False, with `info` unchanged, when something cannot be met.
bool AmendForStreamline(
    VkInstance instance,
    VkPhysicalDevice physical_device,
    const fg_streamline::DeviceNeeds& needs,
    VkDeviceCreateInfo* info,
    StreamlineDeviceAmendment* amendment,
    std::string* why_not) {
  if (reshade_get_instance_proc_addr == nullptr) {
    *why_not = "the Vulkan functions to check the GPU are missing";
    return false;
  }
  const auto get_features = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(
      reshade_get_instance_proc_addr(instance, "vkGetPhysicalDeviceFeatures2"));
  const auto get_families = reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(
      reshade_get_instance_proc_addr(instance, "vkGetPhysicalDeviceQueueFamilyProperties"));
  if (get_features == nullptr || get_families == nullptr) {
    *why_not = "the Vulkan functions to check the GPU are missing";
    return false;
  }

  // What the GPU supports.
  VkPhysicalDeviceOpticalFlowFeaturesNV supported_optical_flow = {};
  supported_optical_flow.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_OPTICAL_FLOW_FEATURES_NV;
  VkPhysicalDeviceVulkan13Features supported13 = {};
  supported13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
  supported13.pNext = &supported_optical_flow;
  VkPhysicalDeviceVulkan12Features supported12 = {};
  supported12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
  supported12.pNext = &supported13;
  VkPhysicalDeviceFeatures2 supported = {};
  supported.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
  supported.pNext = &supported12;
  get_features(physical_device, &supported);
  std::string missing;
  const auto require = [&missing](bool wanted, VkBool32 available, const char* name) {
    if (!wanted || available != VK_FALSE) return;
    if (!missing.empty()) missing += ", ";
    missing += name;
  };
  require(needs.timeline_semaphore, supported12.timelineSemaphore, "timelineSemaphore");
  require(needs.descriptor_indexing, supported12.descriptorIndexing, "descriptorIndexing");
  require(needs.buffer_device_address, supported12.bufferDeviceAddress, "bufferDeviceAddress");
  require(needs.synchronization2, supported13.synchronization2, "synchronization2");
  if (!missing.empty()) {
    *why_not = "the GPU lacks the Vulkan features " + missing;
    return false;
  }

  // Queue families.
  std::uint32_t family_count = 0u;
  get_families(physical_device, &family_count, nullptr);
  std::vector<VkQueueFamilyProperties> families(family_count);
  get_families(physical_device, &family_count, families.data());
  families.resize(family_count);
  std::uint32_t optical_flow_family = UINT32_MAX;
  for (std::uint32_t family = 0u; family < family_count; ++family) {
    if ((families[family].queueFlags & VK_QUEUE_OPTICAL_FLOW_BIT_NV) != 0u) {
      optical_flow_family = family;
      break;
    }
  }
  amendment->native_optical_flow =
      needs.optical_flow && optical_flow_family != UINT32_MAX && supported_optical_flow.opticalFlow != VK_FALSE;
  std::uint32_t graphics_family = UINT32_MAX;
  std::uint32_t compute_family = UINT32_MAX;
  for (std::uint32_t family = 0u; family < family_count; ++family) {
    if (amendment->native_optical_flow && family == optical_flow_family) continue;
    const VkQueueFlags flags = families[family].queueFlags;
    if ((flags & VK_QUEUE_GRAPHICS_BIT) != 0u) {
      if (graphics_family == UINT32_MAX) graphics_family = family;
    } else if ((flags & VK_QUEUE_COMPUTE_BIT) != 0u) {
      if (compute_family == UINT32_MAX) compute_family = family;
    }
  }
  if (graphics_family == UINT32_MAX || (needs.compute_queues > 0u && compute_family == UINT32_MAX)) {
    *why_not = "the GPU has no fitting graphics or compute queue family";
    return false;
  }

  // The game's queue request, copied so queues can be added.
  amendment->queue_infos.assign(info->pQueueCreateInfos, info->pQueueCreateInfos + info->queueCreateInfoCount);
  amendment->priorities.assign(amendment->queue_infos.size(), {});
  const auto find_info = [amendment](std::uint32_t family) -> std::int32_t {
    for (std::size_t i = 0u; i < amendment->queue_infos.size(); ++i) {
      if (amendment->queue_infos[i].queueFamilyIndex == family) return static_cast<std::int32_t>(i);
    }
    return -1;
  };
  // `count` queues of `family` for Streamline: added when the family has spare queues,
  // otherwise the game's highest ones (never its first, which it submits to), leaving
  // `reserve_top` free at the top (the graphics family's last queue is the one ReShade
  // submits to and waits on at every present; Streamline's presenting thread keeps away).
  const auto plan = [&](std::uint32_t family, std::uint32_t count, std::uint32_t reserve_top) -> StreamlineQueue {
    StreamlineQueue queue;
    if (count == 0u || family >= family_count) return queue;
    const std::int32_t existing = find_info(family);
    const std::uint32_t used =
        existing >= 0 ? amendment->queue_infos[static_cast<std::size_t>(existing)].queueCount : 0u;
    const std::uint32_t capacity = families[family].queueCount;
    queue.family = family;
    queue.flags = existing >= 0 ? amendment->queue_infos[static_cast<std::size_t>(existing)].flags : 0u;
    if (capacity >= used + count) {
      if (existing >= 0) {
        auto& queue_info = amendment->queue_infos[static_cast<std::size_t>(existing)];
        auto& priorities = amendment->priorities[static_cast<std::size_t>(existing)];
        priorities.assign(queue_info.pQueuePriorities, queue_info.pQueuePriorities + queue_info.queueCount);
        for (std::uint32_t i = 0u; i < count; ++i) priorities.push_back(1.f);
        queue_info.queueCount += count;
      } else {
        VkDeviceQueueCreateInfo queue_info = {};
        queue_info.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        queue_info.queueFamilyIndex = family;
        queue_info.queueCount = count;
        amendment->queue_infos.push_back(queue_info);
        amendment->priorities.emplace_back(count, 1.f);
      }
      queue.valid = true;
      queue.index = used;
      queue.added = true;
      return queue;
    }
    if (used < count + 1u + reserve_top) return queue;  // nothing to borrow without the game's first queue
    queue.valid = true;
    queue.index = used - count - reserve_top;
    return queue;
  };
  amendment->graphics = plan(graphics_family, std::max(needs.graphics_queues, 1u), 1u);
  amendment->compute = plan(compute_family, needs.compute_queues, 0u);
  if (amendment->native_optical_flow) {
    // Native optical flow runs on queue 0 of the first optical flow family.
    const std::int32_t existing = find_info(optical_flow_family);
    amendment->optical_flow_queue.valid = true;
    amendment->optical_flow_queue.family = optical_flow_family;
    amendment->optical_flow_queue.index = 0u;
    if (existing >= 0) {
      amendment->optical_flow_queue.flags = amendment->queue_infos[static_cast<std::size_t>(existing)].flags;
    } else {
      VkDeviceQueueCreateInfo queue_info = {};
      queue_info.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
      queue_info.queueFamilyIndex = optical_flow_family;
      queue_info.queueCount = 1u;
      amendment->queue_infos.push_back(queue_info);
      amendment->priorities.push_back({1.f});
      amendment->optical_flow_queue.added = true;
    }
  }
  if (!amendment->graphics.valid || (needs.compute_queues > 0u && !amendment->compute.valid)) {
    *why_not = "no graphics or compute queue could be found for Streamline";
    return false;
  }

  // From here on `info` changes.
  for (std::size_t i = 0u; i < amendment->queue_infos.size(); ++i) {
    if (!amendment->priorities[i].empty()) amendment->queue_infos[i].pQueuePriorities = amendment->priorities[i].data();
  }
  info->queueCreateInfoCount = static_cast<std::uint32_t>(amendment->queue_infos.size());
  info->pQueueCreateInfos = amendment->queue_infos.data();

  // The game's feature structs.
  VkPhysicalDeviceVulkan12Features* game12 = nullptr;
  VkPhysicalDeviceVulkan13Features* game13 = nullptr;
  VkPhysicalDeviceTimelineSemaphoreFeatures* game_timeline = nullptr;
  VkPhysicalDeviceBufferDeviceAddressFeatures* game_buffer_device_address = nullptr;
  VkPhysicalDeviceSynchronization2Features* game_synchronization2 = nullptr;
  VkPhysicalDeviceOpticalFlowFeaturesNV* game_optical_flow = nullptr;
  bool individual12 = false;
  bool individual13 = false;
  std::string chain;
  for (auto* next = static_cast<const VkBaseInStructure*>(info->pNext); next != nullptr; next = next->pNext) {
    auto* writable = const_cast<VkBaseInStructure*>(next);
    if (!chain.empty()) chain += ' ';
    chain += std::to_string(static_cast<std::uint32_t>(next->sType));
    switch (next->sType) {
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES:
        game12 = reinterpret_cast<VkPhysicalDeviceVulkan12Features*>(writable);
        break;
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES:
        game13 = reinterpret_cast<VkPhysicalDeviceVulkan13Features*>(writable);
        break;
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES:
        game_timeline = reinterpret_cast<VkPhysicalDeviceTimelineSemaphoreFeatures*>(writable);
        individual12 = true;
        break;
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES:
        game_buffer_device_address = reinterpret_cast<VkPhysicalDeviceBufferDeviceAddressFeatures*>(writable);
        individual12 = true;
        break;
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES:
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_INT64_FEATURES:
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES:
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES:
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SCALAR_BLOCK_LAYOUT_FEATURES:
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGELESS_FRAMEBUFFER_FEATURES:
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_UNIFORM_BUFFER_STANDARD_LAYOUT_FEATURES:
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_EXTENDED_TYPES_FEATURES:
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SEPARATE_DEPTH_STENCIL_LAYOUTS_FEATURES:
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_QUERY_RESET_FEATURES:
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES:
        individual12 = true;
        break;
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES:
        game_synchronization2 = reinterpret_cast<VkPhysicalDeviceSynchronization2Features*>(writable);
        individual13 = true;
        break;
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES:
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_ROBUSTNESS_FEATURES:
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INLINE_UNIFORM_BLOCK_FEATURES:
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_FEATURES:
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_CREATION_CACHE_CONTROL_FEATURES:
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIVATE_DATA_FEATURES:
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_DEMOTE_TO_HELPER_INVOCATION_FEATURES:
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES:
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_TERMINATE_INVOCATION_FEATURES:
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES:
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TEXTURE_COMPRESSION_ASTC_HDR_FEATURES:
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ZERO_INITIALIZE_WORKGROUP_MEMORY_FEATURES:
        individual13 = true;
        break;
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_OPTICAL_FLOW_FEATURES_NV:
        game_optical_flow = reinterpret_cast<VkPhysicalDeviceOpticalFlowFeaturesNV*>(writable);
        break;
      default:
        break;
    }
  }
  const auto enable = [amendment](VkBool32* feature) {
    if (*feature != VK_FALSE) return;
    amendment->patched.emplace_back(feature, *feature);
    *feature = VK_TRUE;
  };
  const auto prepend = [info](void* structure) {
    auto* base = static_cast<VkBaseOutStructure*>(structure);
    base->pNext = static_cast<VkBaseOutStructure*>(const_cast<void*>(info->pNext));
    info->pNext = structure;
  };
  std::vector<std::string> wanted_extensions = needs.device_extensions;
  const auto want = [&wanted_extensions](const char* name) {
    if (std::find(wanted_extensions.begin(), wanted_extensions.end(), std::string(name)) == wanted_extensions.end()) {
      wanted_extensions.emplace_back(name);
    }
  };
  std::string how12;
  std::string how13;
  if (game12 != nullptr) {
    if (needs.timeline_semaphore) enable(&game12->timelineSemaphore);
    if (needs.descriptor_indexing) enable(&game12->descriptorIndexing);
    if (needs.buffer_device_address) enable(&game12->bufferDeviceAddress);
    how12 = "in the game's Vulkan 1.2 features";
  } else if (individual12) {
    if (needs.timeline_semaphore) {
      if (game_timeline != nullptr) {
        enable(&game_timeline->timelineSemaphore);
      } else {
        amendment->timeline.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES;
        amendment->timeline.timelineSemaphore = VK_TRUE;
        prepend(&amendment->timeline);
      }
      want(VK_KHR_TIMELINE_SEMAPHORE_EXTENSION_NAME);
    }
    if (needs.buffer_device_address) {
      if (game_buffer_device_address != nullptr) {
        enable(&game_buffer_device_address->bufferDeviceAddress);
      } else {
        amendment->buffer_device_address.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES;
        amendment->buffer_device_address.bufferDeviceAddress = VK_TRUE;
        prepend(&amendment->buffer_device_address);
      }
      want(VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME);
    }
    if (needs.descriptor_indexing) want(VK_EXT_DESCRIPTOR_INDEXING_EXTENSION_NAME);
    how12 = "one by one, as the game names them";
  } else {
    amendment->vulkan12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    amendment->vulkan12.timelineSemaphore = needs.timeline_semaphore ? VK_TRUE : VK_FALSE;
    amendment->vulkan12.descriptorIndexing = needs.descriptor_indexing ? VK_TRUE : VK_FALSE;
    amendment->vulkan12.bufferDeviceAddress = needs.buffer_device_address ? VK_TRUE : VK_FALSE;
    prepend(&amendment->vulkan12);
    how12 = "in a new Vulkan 1.2 features struct";
  }
  if (needs.synchronization2) {
    if (game13 != nullptr) {
      enable(&game13->synchronization2);
      how13 = "in the game's Vulkan 1.3 features";
    } else if (individual13) {
      if (game_synchronization2 != nullptr) {
        enable(&game_synchronization2->synchronization2);
      } else {
        amendment->synchronization2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES;
        amendment->synchronization2.synchronization2 = VK_TRUE;
        prepend(&amendment->synchronization2);
      }
      want(VK_KHR_SYNCHRONIZATION_2_EXTENSION_NAME);
      how13 = "one by one, as the game names them";
    } else {
      amendment->vulkan13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
      amendment->vulkan13.synchronization2 = VK_TRUE;
      prepend(&amendment->vulkan13);
      how13 = "in a new Vulkan 1.3 features struct";
    }
  }
  if (amendment->native_optical_flow) {
    if (game_optical_flow != nullptr) {
      enable(&game_optical_flow->opticalFlow);
    } else {
      amendment->optical_flow.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_OPTICAL_FLOW_FEATURES_NV;
      amendment->optical_flow.opticalFlow = VK_TRUE;
      prepend(&amendment->optical_flow);
    }
    want(VK_NV_OPTICAL_FLOW_EXTENSION_NAME);
  }

  // Extensions: the game's, plus Streamline's.
  amendment->extensions.assign(info->ppEnabledExtensionNames, info->ppEnabledExtensionNames + info->enabledExtensionCount);
  std::string added;
  for (const auto& name : wanted_extensions) {
    const bool present = std::any_of(
        amendment->extensions.begin(), amendment->extensions.end(), [&name](const char* existing) {
          return existing != nullptr && name == existing;
        });
    if (present) continue;
    amendment->extensions.push_back(name.c_str());
    if (!added.empty()) added += ", ";
    added += name;
  }
  // `wanted_extensions` ends here, so every name is copied into the amendment (all of them
  // first, then the pointers, which a growing vector of strings would invalidate).
  amendment->extension_names.clear();
  for (const char* name : amendment->extensions) amendment->extension_names.emplace_back(name != nullptr ? name : "");
  amendment->extensions.clear();
  for (const auto& name : amendment->extension_names) amendment->extensions.push_back(name.c_str());
  info->enabledExtensionCount = static_cast<std::uint32_t>(amendment->extensions.size());
  info->ppEnabledExtensionNames = amendment->extensions.data();

  amendment->text = std::format(
      "extensions added: {}; Vulkan 1.2 features {}{}; queues: {}, {}, {}; the game's feature chain: {}",
      added.empty() ? std::string("none") : added,
      how12,
      how13.empty() ? std::string() : "; synchronization2 " + how13,
      StreamlineQueueText("graphics", amendment->graphics),
      StreamlineQueueText("compute", amendment->compute),
      amendment->native_optical_flow ? StreamlineQueueText("optical flow", amendment->optical_flow_queue)
                                     : std::string("optical flow through interop (no native queue)"),
      chain.empty() ? std::string("empty") : chain);
  return true;
}

#ifdef DETROIT_RT_POC
// Ray-tracing proof of concept (rt_poc.hpp): acceleration structures, ray queries and
// buffer device addresses on the game's device. Only with [renodx-preset1] RtPoc=1 in a
// DETROIT_RT_POC build. Same approach as AmendForStreamline: the game's own feature structs
// are switched on where they exist (and put back after), otherwise new ones are prepended.
struct RayTracingDeviceAmendment {
  std::vector<std::string> extension_names;
  std::vector<const char*> extensions;
  VkPhysicalDeviceAccelerationStructureFeaturesKHR acceleration = {};
  VkPhysicalDeviceRayQueryFeaturesKHR ray_query = {};
  VkPhysicalDeviceBufferDeviceAddressFeatures buffer_device_address = {};
  VkPhysicalDeviceVulkan12Features vulkan12 = {};
  std::vector<std::pair<VkBool32*, VkBool32>> patched;
  std::string text;
  void Restore() {
    for (auto& [feature, original] : patched) *feature = original;
    patched.clear();
  }
};

bool AmendForRayTracing(
    VkInstance instance,
    VkPhysicalDevice physical_device,
    std::uint32_t instance_api_version,
    VkDeviceCreateInfo* info,
    RayTracingDeviceAmendment* amendment,
    std::string* why_not) {
  if (reshade_get_instance_proc_addr == nullptr) {
    *why_not = "the Vulkan functions to check the GPU are missing";
    return false;
  }
  auto get_features = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(
      reshade_get_instance_proc_addr(instance, "vkGetPhysicalDeviceFeatures2"));
  if (get_features == nullptr) {
    get_features = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(
        reshade_get_instance_proc_addr(instance, "vkGetPhysicalDeviceFeatures2KHR"));
  }
  if (get_features == nullptr) {
    *why_not = "vkGetPhysicalDeviceFeatures2 is missing";
    return false;
  }
  const bool core12 = instance_api_version >= VK_API_VERSION_1_2;
  std::vector<std::string> required = {
      VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
      VK_KHR_RAY_QUERY_EXTENSION_NAME,
      VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME,
  };
  if (!core12) {
    required.emplace_back(VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME);
    required.emplace_back(VK_EXT_DESCRIPTOR_INDEXING_EXTENSION_NAME);
    required.emplace_back(VK_KHR_SPIRV_1_4_EXTENSION_NAME);
    required.emplace_back(VK_KHR_SHADER_FLOAT_CONTROLS_EXTENSION_NAME);
  }
  if (!PhysicalDeviceSupportsRequiredExtensions(
          reshade_get_instance_proc_addr, instance, physical_device, required)) {
    *why_not = "the GPU lacks a ray-tracing extension";
    return false;
  }
  VkPhysicalDeviceBufferDeviceAddressFeatures supported_address = {};
  supported_address.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES;
  VkPhysicalDeviceRayQueryFeaturesKHR supported_query = {};
  supported_query.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR;
  supported_query.pNext = &supported_address;
  VkPhysicalDeviceAccelerationStructureFeaturesKHR supported_acceleration = {};
  supported_acceleration.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR;
  supported_acceleration.pNext = &supported_query;
  VkPhysicalDeviceFeatures2 supported = {};
  supported.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
  supported.pNext = &supported_acceleration;
  get_features(physical_device, &supported);
  if (supported_acceleration.accelerationStructure == VK_FALSE || supported_query.rayQuery == VK_FALSE
      || supported_address.bufferDeviceAddress == VK_FALSE) {
    *why_not = "the GPU lacks accelerationStructure, rayQuery or bufferDeviceAddress";
    return false;
  }

  // The request's feature structs (the game's, NGX's or Streamline's).
  VkPhysicalDeviceVulkan12Features* request12 = nullptr;
  VkPhysicalDeviceBufferDeviceAddressFeatures* request_address = nullptr;
  VkPhysicalDeviceAccelerationStructureFeaturesKHR* request_acceleration = nullptr;
  VkPhysicalDeviceRayQueryFeaturesKHR* request_query = nullptr;
  bool individual12 = false;
  for (auto* next = static_cast<const VkBaseInStructure*>(info->pNext); next != nullptr; next = next->pNext) {
    auto* writable = const_cast<VkBaseInStructure*>(next);
    switch (next->sType) {
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES:
        request12 = reinterpret_cast<VkPhysicalDeviceVulkan12Features*>(writable);
        break;
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES:
        request_address = reinterpret_cast<VkPhysicalDeviceBufferDeviceAddressFeatures*>(writable);
        individual12 = true;
        break;
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR:
        request_acceleration = reinterpret_cast<VkPhysicalDeviceAccelerationStructureFeaturesKHR*>(writable);
        break;
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR:
        request_query = reinterpret_cast<VkPhysicalDeviceRayQueryFeaturesKHR*>(writable);
        break;
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES:
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_INT64_FEATURES:
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES:
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES:
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SCALAR_BLOCK_LAYOUT_FEATURES:
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGELESS_FRAMEBUFFER_FEATURES:
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_UNIFORM_BUFFER_STANDARD_LAYOUT_FEATURES:
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_EXTENDED_TYPES_FEATURES:
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SEPARATE_DEPTH_STENCIL_LAYOUTS_FEATURES:
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_QUERY_RESET_FEATURES:
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES:
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES:
        individual12 = true;
        break;
      default:
        break;
    }
  }
  const auto enable = [amendment](VkBool32* feature) {
    if (*feature != VK_FALSE) return;
    amendment->patched.emplace_back(feature, *feature);
    *feature = VK_TRUE;
  };
  const auto prepend = [info](void* structure) {
    auto* base = static_cast<VkBaseOutStructure*>(structure);
    base->pNext = static_cast<VkBaseOutStructure*>(const_cast<void*>(info->pNext));
    info->pNext = structure;
  };
  std::string how_address;
  if (request12 != nullptr) {
    enable(&request12->bufferDeviceAddress);
    how_address = "in the request's Vulkan 1.2 features";
  } else if (request_address != nullptr) {
    enable(&request_address->bufferDeviceAddress);
    how_address = "in the request's buffer-device-address struct";
  } else if (core12 && !individual12) {
    amendment->vulkan12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    amendment->vulkan12.bufferDeviceAddress = VK_TRUE;
    prepend(&amendment->vulkan12);
    how_address = "in a new Vulkan 1.2 features struct";
  } else {
    amendment->buffer_device_address.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES;
    amendment->buffer_device_address.bufferDeviceAddress = VK_TRUE;
    prepend(&amendment->buffer_device_address);
    how_address = "in a new buffer-device-address struct";
  }
  if (request_acceleration != nullptr) {
    enable(&request_acceleration->accelerationStructure);
  } else {
    amendment->acceleration.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR;
    amendment->acceleration.accelerationStructure = VK_TRUE;
    prepend(&amendment->acceleration);
  }
  if (request_query != nullptr) {
    enable(&request_query->rayQuery);
  } else {
    amendment->ray_query.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR;
    amendment->ray_query.rayQuery = VK_TRUE;
    prepend(&amendment->ray_query);
  }

  // Extensions: the request's, plus the ray-tracing ones.
  amendment->extensions.assign(info->ppEnabledExtensionNames, info->ppEnabledExtensionNames + info->enabledExtensionCount);
  std::string added;
  for (const auto& name : required) {
    const bool present = std::any_of(
        amendment->extensions.begin(), amendment->extensions.end(),
        [&name](const char* existing) { return existing != nullptr && name == existing; });
    if (present) continue;
    amendment->extensions.push_back(name.c_str());
    if (!added.empty()) added += ", ";
    added += name;
  }
  amendment->extension_names.clear();
  for (const char* name : amendment->extensions) amendment->extension_names.emplace_back(name != nullptr ? name : "");
  amendment->extensions.clear();
  for (const auto& name : amendment->extension_names) amendment->extensions.push_back(name.c_str());
  info->enabledExtensionCount = static_cast<std::uint32_t>(amendment->extensions.size());
  info->ppEnabledExtensionNames = amendment->extensions.data();
  amendment->text = std::format(
      "Vulkan {}.{} instance; extensions added: {}; bufferDeviceAddress {}",
      VK_API_VERSION_MAJOR(instance_api_version), VK_API_VERSION_MINOR(instance_api_version),
      added.empty() ? std::string("none") : added, how_address);
  return true;
}
#endif

VKAPI_ATTR VkResult VKAPI_CALL HookCreateDevice(
    VkPhysicalDevice physical_device,
    const VkDeviceCreateInfo* create_info,
    const VkAllocationCallbacks* allocator,
    VkDevice* device) {
  Trace("HookCreateDevice: enter");
  if (create_info == nullptr || device == nullptr) return VK_ERROR_INITIALIZATION_FAILED;
  const auto instance_state = FindInstance(physical_device);
  if (instance_state == nullptr || reshade_create_device == nullptr
      || reshade_get_instance_proc_addr == nullptr || reshade_get_device_proc_addr == nullptr) {
    Trace("HookCreateDevice: bootstrap state unavailable");
    return reshade_create_device != nullptr
               ? reshade_create_device(physical_device, create_info, allocator, device)
               : VK_ERROR_INITIALIZATION_FAILED;
  }

  bool ngx_extensions_enabled = false;
  std::vector<std::string> extension_storage;
  std::vector<const char*> enabled_extensions;
  VkDeviceCreateInfo amended_create_info = *create_info;
  if (instance_state->ngx_extensions_enabled) {
    std::vector<std::string> required;
    ngx_extensions_enabled = ReadCachedNgxExtensions(false, &required)
                             && PhysicalDeviceSupportsRequiredExtensions(
                                 reshade_get_instance_proc_addr,
                                 instance_state->instance,
                                 physical_device,
                                 required)
                             && BuildCachedExtensionList(
                                 create_info->enabledExtensionCount,
                                 create_info->ppEnabledExtensionNames,
                                 required,
                                 &extension_storage,
                                 &enabled_extensions);
    if (ngx_extensions_enabled) {
      amended_create_info.enabledExtensionCount =
          static_cast<std::uint32_t>(enabled_extensions.size());
      amended_create_info.ppEnabledExtensionNames = enabled_extensions.data();
    }
    Trace(ngx_extensions_enabled
              ? "vkCreateDevice: NGX device extensions appended"
              : "vkCreateDevice: NGX device extensions unavailable; native fallback");
  }

  // NVIDIA DLSS frame generation: Streamline starts and says what the device needs (only
  // with NVIDIA DLSS chosen; the request is changed further down).
  fg_streamline::DeviceNeeds streamline_needs;
  if (FrameGenerationChoiceAtStartup() == kFrameGenerationNvidia) {
    Trace("vkCreateDevice: NVIDIA DLSS frame generation setup");
    (void)fg_streamline::PrepareDevice(
        {
            .instance = instance_state->instance,
            .physical_device = physical_device,
            .get_instance_proc_addr = reshade_get_instance_proc_addr,
            .create_info = &amended_create_info,
            .instance_extensions = &instance_state->enabled_extensions,
            .instance_api_version = instance_state->api_version,
        },
        &streamline_needs);
  }

  // Frame generation queues (phase 2): only with AMD FSR frame generation at startup.
  const bool frame_generation_requested = FrameGenerationRequestedAtStartup();
  std::vector<VkDeviceQueueCreateInfo> frame_generation_queue_infos;
  std::vector<std::vector<float>> frame_generation_priorities;
  FrameGenerationQueuePlan frame_generation_plan;
  if (frame_generation_requested) {
    Trace("vkCreateDevice: plan frame generation queues");
    frame_generation_plan = PlanFrameGenerationQueues(
        instance_state->instance,
        physical_device,
        *create_info,
        &frame_generation_queue_infos,
        &frame_generation_priorities);
  }
  VkDeviceCreateInfo device_create_info = amended_create_info;
  if (frame_generation_plan.added_any) {
    device_create_info.queueCreateInfoCount =
        static_cast<std::uint32_t>(frame_generation_queue_infos.size());
    device_create_info.pQueueCreateInfos = frame_generation_queue_infos.data();
  }
  VkLayerDeviceCreateInfo* const layer_link = FindDeviceLayerLink(*create_info);
  VkLayerDeviceLink* const saved_layer_info =
      layer_link != nullptr ? layer_link->u.pLayerInfo : nullptr;
  const PFN_vkSetDeviceLoaderData set_loader_data = FindDeviceLoaderDataCallback(*create_info);

  // Frame generation swapchain (phase 3): timeline semaphores, then the add-on below
  // ReShade. Both only with the frame generation queues chosen.
  TimelineSemaphoreAmendment timeline_amendment;
  FrameGenerationDiagnostics frame_generation_diagnostics;
  bool frame_generation_timeline = false;
  bool frame_generation_below_reshade = false;
  if (frame_generation_requested && frame_generation_plan.present.valid
      && frame_generation_plan.acquire.valid && layer_link != nullptr) {
    Trace("vkCreateDevice: frame generation timeline semaphores and layer link");
    frame_generation_timeline = AmendForTimelineSemaphores(
        instance_state->instance, physical_device, &device_create_info, &timeline_amendment);
    if (frame_generation_timeline) {
      AmendForFrameGenerationDiagnostics(
          instance_state->instance,
          physical_device,
          &device_create_info,
          &timeline_amendment,
          &frame_generation_diagnostics);
      frame_generation_below_reshade = fg_swapchain::InstallBelowReShade(layer_link);
    }
  }

  // NVIDIA DLSS frame generation: Streamline's extensions, features and queues, then the
  // add-on below ReShade (fg_swapchain.hpp in its NVIDIA mode).
  StreamlineDeviceAmendment streamline_amendment;
  bool streamline_amended = false;
  bool streamline_below_reshade = false;
  if (streamline_needs.attach) {
    std::string why_not;
    if (layer_link == nullptr) {
      fg_streamline::CancelDevice("the Vulkan loader gave no layer link to go below ReShade");
    } else {
      Trace("vkCreateDevice: NVIDIA DLSS device changes and layer link");
      VkDeviceCreateInfo streamline_create_info = device_create_info;
      if (!AmendForStreamline(
              instance_state->instance,
              physical_device,
              streamline_needs,
              &streamline_create_info,
              &streamline_amendment,
              &why_not)) {
        fg_streamline::CancelDevice(why_not);
      } else {
        streamline_below_reshade = fg_swapchain::InstallBelowReShade(layer_link);
        if (streamline_below_reshade) {
          device_create_info = streamline_create_info;
          streamline_amended = true;
          reshade::log::message(
              reshade::log::level::info,
              ("Detroit FG: NVIDIA DLSS: device request: " + streamline_amendment.text + ".").c_str());
        } else {
          streamline_amendment.Restore();
          fg_streamline::CancelDevice("the add-on could not go below ReShade");
        }
      }
    }
  }

#ifdef DETROIT_RT_POC
  // Ray-tracing proof of concept: last, so it sees Streamline's and NGX's changes.
  RayTracingDeviceAmendment ray_tracing_amendment;
  bool ray_tracing_amended = false;
  std::string ray_tracing_text = "not requested";
  if (rt_poc::DeviceFeaturesWanted()) {
    VkDeviceCreateInfo ray_tracing_info = device_create_info;
    std::string why_not;
    if (AmendForRayTracing(
            instance_state->instance, physical_device, instance_state->api_version, &ray_tracing_info,
            &ray_tracing_amendment, &why_not)) {
      device_create_info = ray_tracing_info;
      ray_tracing_amended = true;
      ray_tracing_text = ray_tracing_amendment.text;
    } else {
      ray_tracing_text = why_not;
    }
  }
#else
  constexpr bool ray_tracing_amended = false;
#endif
  // GPU crash reporter (test build only, gpu_crash.hpp): NVIDIA's GPU checkpoints and the driver's fault report for
  // every run, not only with AMD frame generation (which already asked for both above).
  TimelineSemaphoreAmendment crash_amendment;
  FrameGenerationDiagnostics crash_diagnostics;
  bool crash_amended = false;
#ifdef DETROIT_TEST_TOOLS
  if (!frame_generation_diagnostics.checkpoints && !frame_generation_diagnostics.device_fault) {
    VkDeviceCreateInfo crash_info = device_create_info;
    crash_amendment.extensions.assign(
        crash_info.ppEnabledExtensionNames,
        crash_info.ppEnabledExtensionNames + crash_info.enabledExtensionCount);
    AmendForFrameGenerationDiagnostics(
        instance_state->instance, physical_device, &crash_info, &crash_amendment, &crash_diagnostics);
    if (crash_diagnostics.checkpoints || crash_diagnostics.device_fault) {
      device_create_info = crash_info;
      crash_amended = true;
    }
  }
#endif
  VkResult result =
      reshade_create_device(physical_device, &device_create_info, allocator, device);
  timeline_amendment.Restore();
  streamline_amendment.Restore();
#ifdef DETROIT_RT_POC
  ray_tracing_amendment.Restore();
  const bool ray_tracing_on = ray_tracing_amended && result == VK_SUCCESS;
  if (result != VK_SUCCESS && ray_tracing_amended) {
    ray_tracing_text = std::format(
        "the driver refused the device with ray tracing (result {}); the game's own request was used",
        static_cast<int>(result));
  }
#endif
  bool frame_generation_queues_rejected = false;
  if (result != VK_SUCCESS && layer_link != nullptr
      && (frame_generation_plan.added_any || frame_generation_timeline
          || frame_generation_below_reshade || streamline_amended || streamline_below_reshade
          || ray_tracing_amended || crash_amended)) {
    // Never let frame generation stop the game from starting: retry with the game's own
    // request, the loader's link put back first.
    Trace("vkCreateDevice: failed with frame generation changes; retrying without them");
    if (streamline_amended || streamline_below_reshade) {
      fg_streamline::CancelDevice(std::format(
          "the driver refused the device with Streamline's changes (result {}); the game's own request "
          "was used",
          static_cast<int>(result)));
    }
    frame_generation_queues_rejected = true;
    frame_generation_plan = {};
    if (frame_generation_below_reshade || streamline_below_reshade) fg_swapchain::CancelInstall();
    frame_generation_timeline = false;
    frame_generation_below_reshade = false;
    streamline_amended = false;
    streamline_below_reshade = false;
    layer_link->u.pLayerInfo = saved_layer_info;
    crash_amended = false;
    result = reshade_create_device(physical_device, &amended_create_info, allocator, device);
  }
  if (result != VK_SUCCESS) return result;
  {
    // Which diagnostics the device really got (the frame generation request, or the reporter's own).
    const bool fg_diagnostics = frame_generation_timeline;
    gpu_crash::OnDeviceCreated(
        *device, reshade_get_device_proc_addr,
        (fg_diagnostics && frame_generation_diagnostics.checkpoints) || (crash_amended && crash_diagnostics.checkpoints),
        (fg_diagnostics && frame_generation_diagnostics.device_fault)
            || (crash_amended && crash_diagnostics.device_fault));
  }
#ifdef DETROIT_RT_POC
  rt_poc::OnDeviceCreated(
      instance_state->instance, physical_device, reshade_get_instance_proc_addr, *device,
      reshade_get_device_proc_addr, set_loader_data, &device_create_info, ray_tracing_on, ray_tracing_text);
#else
  // The albedo output (Material Colors, all builds since the Dec 2 2026 merge): keeps the next functions. Nothing
  // happens while it is off.
  albedo_probe::OnDeviceCreated(instance_state->instance, physical_device, reshade_get_instance_proc_addr, *device,
                                reshade_get_device_proc_addr);
#endif

  auto state = std::make_shared<DeviceState>();
  state->instance = instance_state->instance;
  state->physical_device = physical_device;
  state->device = *device;
  state->next_get_instance_proc_addr = reshade_get_instance_proc_addr;
  state->next_get_device_proc_addr = reshade_get_device_proc_addr;
  state->next_update_descriptor_sets =
      reinterpret_cast<PFN_vkUpdateDescriptorSets>(
          reshade_get_device_proc_addr(*device, "vkUpdateDescriptorSets"));
  state->next_create_descriptor_update_template =
      reinterpret_cast<PFN_vkCreateDescriptorUpdateTemplate>(
          reshade_get_device_proc_addr(
              *device, "vkCreateDescriptorUpdateTemplate"));
  if (state->next_create_descriptor_update_template == nullptr) {
    state->next_create_descriptor_update_template =
        reinterpret_cast<PFN_vkCreateDescriptorUpdateTemplate>(
            reshade_get_device_proc_addr(
                *device, "vkCreateDescriptorUpdateTemplateKHR"));
  }
  state->next_destroy_descriptor_update_template =
      reinterpret_cast<PFN_vkDestroyDescriptorUpdateTemplate>(
          reshade_get_device_proc_addr(
              *device, "vkDestroyDescriptorUpdateTemplate"));
  if (state->next_destroy_descriptor_update_template == nullptr) {
    state->next_destroy_descriptor_update_template =
        reinterpret_cast<PFN_vkDestroyDescriptorUpdateTemplate>(
            reshade_get_device_proc_addr(
                *device, "vkDestroyDescriptorUpdateTemplateKHR"));
  }
  state->next_update_descriptor_set_with_template =
      reinterpret_cast<PFN_vkUpdateDescriptorSetWithTemplate>(
          reshade_get_device_proc_addr(
              *device, "vkUpdateDescriptorSetWithTemplate"));
  if (state->next_update_descriptor_set_with_template == nullptr) {
    state->next_update_descriptor_set_with_template =
        reinterpret_cast<PFN_vkUpdateDescriptorSetWithTemplate>(
            reshade_get_device_proc_addr(
                *device, "vkUpdateDescriptorSetWithTemplateKHR"));
  }
  state->next_bind_buffer_memory = reinterpret_cast<PFN_vkBindBufferMemory>(
      reshade_get_device_proc_addr(*device, "vkBindBufferMemory"));
  state->next_bind_buffer_memory2 = reinterpret_cast<PFN_vkBindBufferMemory2>(
      reshade_get_device_proc_addr(*device, "vkBindBufferMemory2"));
  if (state->next_bind_buffer_memory2 == nullptr) {
    state->next_bind_buffer_memory2 =
        reinterpret_cast<PFN_vkBindBufferMemory2>(
            reshade_get_device_proc_addr(*device, "vkBindBufferMemory2KHR"));
  }
  state->next_destroy_buffer = reinterpret_cast<PFN_vkDestroyBuffer>(
      reshade_get_device_proc_addr(*device, "vkDestroyBuffer"));
  state->next_free_memory = reinterpret_cast<PFN_vkFreeMemory>(
      reshade_get_device_proc_addr(*device, "vkFreeMemory"));
  state->next_map_memory = reinterpret_cast<PFN_vkMapMemory>(
      reshade_get_device_proc_addr(*device, "vkMapMemory"));
  state->next_unmap_memory = reinterpret_cast<PFN_vkUnmapMemory>(
      reshade_get_device_proc_addr(*device, "vkUnmapMemory"));
  state->next_begin_command_buffer =
      reinterpret_cast<PFN_vkBeginCommandBuffer>(
          reshade_get_device_proc_addr(*device, "vkBeginCommandBuffer"));
  state->next_end_command_buffer = reinterpret_cast<PFN_vkEndCommandBuffer>(
      reshade_get_device_proc_addr(*device, "vkEndCommandBuffer"));
  state->next_queue_submit = reinterpret_cast<PFN_vkQueueSubmit>(
      reshade_get_device_proc_addr(*device, "vkQueueSubmit"));
  state->next_wait_for_fences = reinterpret_cast<PFN_vkWaitForFences>(
      reshade_get_device_proc_addr(*device, "vkWaitForFences"));
  state->next_create_fence = reinterpret_cast<PFN_vkCreateFence>(
      reshade_get_device_proc_addr(*device, "vkCreateFence"));
  state->next_destroy_fence = reinterpret_cast<PFN_vkDestroyFence>(
      reshade_get_device_proc_addr(*device, "vkDestroyFence"));
  state->next_cmd_pipeline_barrier = reinterpret_cast<PFN_vkCmdPipelineBarrier>(
      reshade_get_device_proc_addr(*device, "vkCmdPipelineBarrier"));
  state->next_create_command_pool = reinterpret_cast<PFN_vkCreateCommandPool>(
      reshade_get_device_proc_addr(*device, "vkCreateCommandPool"));
  state->next_allocate_command_buffers =
      reinterpret_cast<PFN_vkAllocateCommandBuffers>(
          reshade_get_device_proc_addr(*device, "vkAllocateCommandBuffers"));
  state->next_free_command_buffers =
      reinterpret_cast<PFN_vkFreeCommandBuffers>(
          reshade_get_device_proc_addr(*device, "vkFreeCommandBuffers"));
  state->next_destroy_command_pool =
      reinterpret_cast<PFN_vkDestroyCommandPool>(
          reshade_get_device_proc_addr(*device, "vkDestroyCommandPool"));
  state->next_cmd_bind_pipeline = reinterpret_cast<PFN_vkCmdBindPipeline>(
      reshade_get_device_proc_addr(*device, "vkCmdBindPipeline"));
  state->next_cmd_bind_descriptor_sets =
      reinterpret_cast<PFN_vkCmdBindDescriptorSets>(
          reshade_get_device_proc_addr(*device, "vkCmdBindDescriptorSets"));
  state->next_cmd_push_constants = reinterpret_cast<PFN_vkCmdPushConstants>(
      reshade_get_device_proc_addr(*device, "vkCmdPushConstants"));
  state->next_create_pipeline_layout = reinterpret_cast<PFN_vkCreatePipelineLayout>(
      reshade_get_device_proc_addr(*device, "vkCreatePipelineLayout"));
  state->next_destroy_pipeline_layout = reinterpret_cast<PFN_vkDestroyPipelineLayout>(
      reshade_get_device_proc_addr(*device, "vkDestroyPipelineLayout"));
  state->supported_executable = executable_verified.load(std::memory_order_acquire);
  state->ngx_extensions_enabled = ngx_extensions_enabled;
  state->identity = next_device_identity.fetch_add(1u, std::memory_order_relaxed);

  const auto get_memory_properties =
      reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(
          reshade_get_instance_proc_addr(
              instance_state->instance, "vkGetPhysicalDeviceMemoryProperties"));
  if (get_memory_properties != nullptr) {
    Trace("vkCreateDevice: query memory properties");
    get_memory_properties(physical_device, &state->memory_properties);
  }

  const auto get_physical_device_properties =
      reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(
          reshade_get_instance_proc_addr(
              instance_state->instance, "vkGetPhysicalDeviceProperties"));
  if (get_physical_device_properties != nullptr) {
    VkPhysicalDeviceProperties properties = {};
    get_physical_device_properties(physical_device, &properties);
    state->min_uniform_buffer_offset_alignment = std::max<VkDeviceSize>(
        properties.limits.minUniformBufferOffsetAlignment, 1u);
  }

  const auto get_queue_family_properties =
      reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(
          reshade_get_instance_proc_addr(
              instance_state->instance, "vkGetPhysicalDeviceQueueFamilyProperties"));
  if (get_queue_family_properties != nullptr) {
    Trace("vkCreateDevice: query queue families");
    std::uint32_t family_count = 0u;
    get_queue_family_properties(physical_device, &family_count, nullptr);
    std::vector<VkQueueFamilyProperties> families(family_count);
    get_queue_family_properties(physical_device, &family_count, families.data());
    for (std::uint32_t index = 0u; index < create_info->queueCreateInfoCount; ++index) {
      const auto& queue = create_info->pQueueCreateInfos[index];
      if (queue.queueCount != 0u && queue.queueFamilyIndex < families.size()
          && (families[queue.queueFamilyIndex].queueFlags & VK_QUEUE_GRAPHICS_BIT) != 0u) {
        state->graphics_queue_family = queue.queueFamilyIndex;
        break;
      }
    }
  }

  if (state->graphics_queue_family != std::numeric_limits<std::uint32_t>::max()) {
    Trace("vkCreateDevice: resolve graphics queue");
    const auto get_device_queue = reinterpret_cast<PFN_vkGetDeviceQueue>(
        reshade_get_device_proc_addr(*device, "vkGetDeviceQueue"));
    if (get_device_queue != nullptr) {
      get_device_queue(
          *device,
          state->graphics_queue_family,
          state->graphics_queue_index,
          &state->graphics_queue);
    }
  }

  state->frame_generation_requested = frame_generation_requested;
  std::string frame_generation_text = "off at startup, no queues changed";
  if (frame_generation_requested) {
    if (frame_generation_queues_rejected) {
      frame_generation_text =
          "on, but the device refused the frame generation changes; created without them";
    } else {
      frame_generation_text =
          "on; queues " + DescribeFrameGenerationQueue("present", frame_generation_plan.present)
          + ", " + DescribeFrameGenerationQueue("image acquire", frame_generation_plan.acquire)
          + (frame_generation_below_reshade ? "; timeline semaphores on; below ReShade"
             : frame_generation_plan.present.valid && frame_generation_plan.acquire.valid
                 ? (frame_generation_timeline ? "; could not get below ReShade"
                                              : "; timeline semaphores not available")
                 : "; frame generation swapchain off");
      const auto get_device_queue = reinterpret_cast<PFN_vkGetDeviceQueue>(
          reshade_get_device_proc_addr(*device, "vkGetDeviceQueue"));
      if (get_device_queue != nullptr) {
        if (frame_generation_plan.present.valid) {
          get_device_queue(
              *device,
              frame_generation_plan.present.family,
              frame_generation_plan.present.index,
              &state->frame_generation_present_queue);
          state->frame_generation_present_family = frame_generation_plan.present.family;
          state->frame_generation_present_borrowed = !frame_generation_plan.present.added;
        }
        if (frame_generation_plan.acquire.valid) {
          get_device_queue(
              *device,
              frame_generation_plan.acquire.family,
              frame_generation_plan.acquire.index,
              &state->frame_generation_acquire_queue);
          state->frame_generation_acquire_family = frame_generation_plan.acquire.family;
          state->frame_generation_acquire_borrowed = !frame_generation_plan.acquire.added;
        }
        // These queues were fetched below the loader's entry point, so the loader's data
        // is written into them here, as a layer must (the game's own queues have it).
        if (frame_generation_below_reshade && set_loader_data != nullptr) {
          if (state->frame_generation_present_queue != VK_NULL_HANDLE) {
            (void)set_loader_data(*device, state->frame_generation_present_queue);
          }
          if (state->frame_generation_acquire_queue != VK_NULL_HANDLE) {
            (void)set_loader_data(*device, state->frame_generation_acquire_queue);
          }
        }
      }
    }
  }

  if (frame_generation_below_reshade) {
    Trace("vkCreateDevice: frame generation swapchain setup");
    fg_swapchain::OnDeviceCreated({
        .instance = state->instance,
        .physical_device = physical_device,
        .get_instance_proc_addr = reshade_get_instance_proc_addr,
        .device = *device,
        .game_queue = state->graphics_queue,
        .game_family = state->graphics_queue_family,
        .present_queue = state->frame_generation_present_queue,
        .present_family = state->frame_generation_present_family,
        .acquire_queue = state->frame_generation_acquire_queue,
        .acquire_family = state->frame_generation_acquire_family,
        .gpu_checkpoints = frame_generation_diagnostics.checkpoints,
        .device_fault = frame_generation_diagnostics.device_fault,
        .set_loader_data = set_loader_data,
        // The HUD-less copy's compute passes put the game's compute bindings back.
        .replay_compute_bindings = &RestoreGameComputeBindings,
    });
  }

  // NVIDIA DLSS frame generation: Streamline's queues (fetched through ReShade, so the
  // lower layer records them; the loader's data is written into them as for AMD's), the
  // lower layer in its NVIDIA mode, then the device handed to Streamline.
  if (streamline_below_reshade) {
    Trace("vkCreateDevice: NVIDIA DLSS attach");
    std::array<VkQueue, 4> streamline_queues = {};
    const auto get_device_queue = reinterpret_cast<PFN_vkGetDeviceQueue>(
        reshade_get_device_proc_addr(*device, "vkGetDeviceQueue"));
    const auto fetch = [&](const StreamlineQueue& queue, std::uint32_t offset, std::size_t slot) {
      if (!queue.valid || get_device_queue == nullptr || slot >= streamline_queues.size()) return;
      get_device_queue(*device, queue.family, queue.index + offset, &streamline_queues[slot]);
      if (streamline_queues[slot] != VK_NULL_HANDLE && set_loader_data != nullptr) {
        (void)set_loader_data(*device, streamline_queues[slot]);
      }
    };
    fetch(streamline_amendment.graphics, 0u, 0u);
    for (std::uint32_t i = 0u; i < streamline_needs.compute_queues && i < 2u; ++i) {
      fetch(streamline_amendment.compute, i, 1u + i);
    }
    if (streamline_amendment.native_optical_flow) fetch(streamline_amendment.optical_flow_queue, 0u, 3u);
    fg_swapchain::OnDeviceCreated({
        .instance = state->instance,
        .physical_device = physical_device,
        .get_instance_proc_addr = reshade_get_instance_proc_addr,
        .device = *device,
        .game_queue = state->graphics_queue,
        .game_family = state->graphics_queue_family,
        .set_loader_data = set_loader_data,
        .replay_compute_bindings = &RestoreGameComputeBindings,
        .streamline = true,
        .streamline_queues = streamline_queues,
        .streamline_connect = &fg_streamline::ConnectDevice,
    });
    fg_streamline::AttachDevice({
        .instance = state->instance,
        .app_physical_device = fg_swapchain::ApplicationPhysicalDevice(),
        .device = *device,
        .get_device_proc_addr = fg_swapchain::StreamlineDeviceProcAddr(),
        .graphics_family = streamline_amendment.graphics.family,
        .graphics_index = streamline_amendment.graphics.index,
        .graphics_flags = streamline_amendment.graphics.flags,
        .compute_family = streamline_amendment.compute.family,
        .compute_index = streamline_amendment.compute.index,
        .compute_flags = streamline_amendment.compute.flags,
        .optical_flow_family = streamline_amendment.optical_flow_queue.family,
        .optical_flow_index = streamline_amendment.optical_flow_queue.index,
        .optical_flow_flags = streamline_amendment.optical_flow_queue.flags,
        .native_optical_flow = streamline_amendment.native_optical_flow,
        .reshade_create_surface = reinterpret_cast<PFN_vkVoidFunction>(reshade_create_win32_surface),
        .reshade_destroy_surface = reinterpret_cast<PFN_vkVoidFunction>(reshade_destroy_surface),
    });
  }

  Trace("vkCreateDevice: frame generation probe");
  RecordFrameGenerationDeviceProbe(
      state->instance,
      physical_device,
      *device,
      create_info,
      state->graphics_queue,
      frame_generation_text);

  const auto adapter_result = state->adapter_runtime.Initialize({
      .instance = state->instance,
      .physical_device = state->physical_device,
      .device = state->device,
      .get_instance_proc_addr = state->next_get_instance_proc_addr,
      .get_device_proc_addr = state->next_get_device_proc_addr,
      .memory_properties = state->memory_properties,
      .maximum_scratch_bundles = static_cast<std::uint32_t>(
          kMaximumAdapterScratchBundles),
  });
  state->adapter_available = adapter_result.Succeeded();
  Trace(state->adapter_available
            ? "vkCreateDevice: DLSS format adapter initialized"
            : "vkCreateDevice: DLSS format adapter unavailable; native fallback");

  state->sssr_available = state->sssr_runtime.Initialize({
      .instance = state->instance,
      .physical_device = state->physical_device,
      .device = state->device,
      .get_instance_proc_addr = state->next_get_instance_proc_addr,
      .get_device_proc_addr = state->next_get_device_proc_addr,
      .memory_properties = state->memory_properties,
  });
  Trace(state->sssr_available
            ? "vkCreateDevice: SSSR runtime initialized"
            : std::string("vkCreateDevice: SSSR runtime unavailable: ")
                  + state->sssr_runtime.LastError());

  state->xegtao_available = state->xegtao_runtime.Initialize({
      .instance = state->instance,
      .physical_device = state->physical_device,
      .device = state->device,
      .get_instance_proc_addr = state->next_get_instance_proc_addr,
      .get_device_proc_addr = state->next_get_device_proc_addr,
      .memory_properties = state->memory_properties,
  });
  Trace(state->xegtao_available
            ? "vkCreateDevice: XeGTAO runtime initialized"
            : std::string("vkCreateDevice: XeGTAO runtime unavailable: ")
                  + state->xegtao_runtime.LastError());

  bool installed_as_fast_device = false;
  const auto device_dispatch_key = DispatchKey(*device);
  {
    const std::lock_guard lock(state_mutex);
    devices[device_dispatch_key] = state;
    if (state->graphics_queue != VK_NULL_HANDLE && active_device.expired()) {
      active_device = state;
      active_device_identity.store(state->identity, std::memory_order_release);
      installed_as_fast_device = true;
    }
    device_registry_generation.fetch_add(1u, std::memory_order_release);
  }
  if (installed_as_fast_device) {
    fast_begin_command_buffer.store(
        state->next_begin_command_buffer, std::memory_order_relaxed);
    fast_update_descriptor_sets.store(
        state->next_update_descriptor_sets, std::memory_order_relaxed);
    fast_cmd_bind_descriptor_sets.store(
        state->next_cmd_bind_descriptor_sets, std::memory_order_relaxed);
    fast_command_dispatch_key.store(
        device_dispatch_key, std::memory_order_release);
  }
  Trace("vkCreateDevice: state installed; return success");
  return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL HookDestroyDevice(
    VkDevice device,
    const VkAllocationCallbacks* allocator) {
  Trace("vkDestroyDevice: enter");
#ifdef DETROIT_RT_POC
  rt_poc::OnDeviceDestroyed(device);
#endif
  const auto state = FindDevice(device);
  PFN_vkDestroyDevice trampoline = nullptr;
  if (state != nullptr && state->next_get_device_proc_addr != nullptr) {
    trampoline = reinterpret_cast<PFN_vkDestroyDevice>(
        state->next_get_device_proc_addr(device, "vkDestroyDevice"));
  }
  if (trampoline == nullptr && reshade_get_device_proc_addr != nullptr) {
    trampoline = reinterpret_cast<PFN_vkDestroyDevice>(
        reshade_get_device_proc_addr(device, "vkDestroyDevice"));
  }
  if (state == nullptr) {
    if (trampoline != nullptr
        && trampoline != reinterpret_cast<PFN_vkDestroyDevice>(
                             &HookDestroyDevice)) {
      trampoline(device, allocator);
      Trace("vkDestroyDevice: untracked device forwarded");
    } else {
      Trace("vkDestroyDevice: untracked device downstream unavailable");
    }
    return;
  }
  if (trampoline == nullptr
      || trampoline
          == reinterpret_cast<PFN_vkDestroyDevice>(&HookDestroyDevice)) {
    Trace("vkDestroyDevice: downstream destroy unavailable; cleanup skipped");
    return;
  }
  state->destroying.store(true, std::memory_order_release);
  fg_swapchain::OnDeviceDestroyed(device);
  fg_streamline::OnDeviceDestroyed();
  const auto device_dispatch_key = DispatchKey(device);
  auto expected_fast_key = device_dispatch_key;
  if (fast_command_dispatch_key.compare_exchange_strong(
          expected_fast_key,
          0u,
          std::memory_order_acq_rel,
          std::memory_order_acquire)) {
    fast_begin_command_buffer.store(nullptr, std::memory_order_relaxed);
    fast_update_descriptor_sets.store(nullptr, std::memory_order_relaxed);
    fast_cmd_bind_descriptor_sets.store(nullptr, std::memory_order_relaxed);
  }
  {
    const std::lock_guard lock(state_mutex);
    if (active_device.lock() == state) {
      active_device.reset();
      active_device_identity.store(0u, std::memory_order_release);
    }
    devices.erase(DispatchKey(device));
    device_registry_generation.fetch_add(1u, std::memory_order_release);
  }
  // Vulkan requires the application to finish every submitted command before
  // vkDestroyDevice. Do not add a second device-idle wait at this terminal
  // boundary: it is redundant for a valid application and was able to strand
  // Detroit's shutdown thread inside the NVIDIA driver after Alt+F4.
  Trace("vkDestroyDevice: NGX cleanup begin");
  ForceShutdownNgxForDeviceDestroy(state.get());
  Trace("vkDestroyDevice: NGX cleanup complete");
  Trace("vkDestroyDevice: adapter cleanup begin");
  state->adapter_runtime.Shutdown(false);
  Trace("vkDestroyDevice: adapter cleanup complete");
  state->sssr_runtime.Shutdown();
  state->sssr_available = false;
  state->xegtao_runtime.Shutdown();
  state->xegtao_available = false;
  state->adapter_available = false;
  Trace("vkDestroyDevice: forwarding terminal destroy");
  trampoline(device, allocator);
  Trace("vkDestroyDevice: complete");
  CloseTraceFile();
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL HookGetDeviceProcAddr(
    VkDevice device, const char* name) {
  if (name == nullptr) return nullptr;
  if (std::strcmp(name, "vkGetDeviceProcAddr") == 0) {
    return reinterpret_cast<PFN_vkVoidFunction>(&HookGetDeviceProcAddr);
  }
  if (reshade_get_device_proc_addr == nullptr) return nullptr;
  const auto downstream = reshade_get_device_proc_addr(device, name);
  if (device == VK_NULL_HANDLE) return downstream;
  const auto state = FindDevice(device);
  if (state == nullptr) return downstream;
  if (downstream == nullptr) return nullptr;
  if (std::strcmp(name, "vkDestroyDevice") == 0) {
    return reinterpret_cast<PFN_vkVoidFunction>(&HookDestroyDevice);
  }
  const auto tracked = FindTrackedDeviceFunction(name);
  auto chosen = tracked != nullptr ? tracked : downstream;
#ifdef DETROIT_TEST_TOOLS
  // GPU crash hunt (test build only): the width check sits between the frame buffer guard and what the game would
  // get, so it sees the frame buffers and render passes as the guard passes them on.
  // GPU crash reporter (test build only): watches submit / present / wait results for a lost device.
  if (const auto watched = gpu_crash::Wrap(name, chosen); watched != nullptr) chosen = watched;
  if (const auto checked = width_check::Wrap(name, chosen); checked != nullptr) chosen = checked;
  // Ultrawide menu crash (test build only): the frame buffer guard sits in front (a few create/destroy calls and
  // render pass begins; everything else is handed out unchanged).
  if (const auto guarded = framebuffer_guard::Wrap(name, chosen); guarded != nullptr) return guarded;
#endif
  return chosen;
}

// NVIDIA DLSS frame generation: the game's window surfaces go through Streamline once it
// is connected (it records each surface's window, which DLSS Frame Generation needs).
// Only with NVIDIA DLSS chosen at startup; ReShade's own functions are kept for it
// (reshade_create_win32_surface / reshade_destroy_surface, near the top).
VKAPI_ATTR VkResult VKAPI_CALL HookCreateWin32Surface(
    VkInstance instance,
    const void* create_info,
    const VkAllocationCallbacks* allocator,
    VkSurfaceKHR* surface) {
  return fg_streamline::CreateWin32Surface(instance, create_info, allocator, surface, reshade_create_win32_surface);
}

VKAPI_ATTR void VKAPI_CALL HookDestroySurface(
    VkInstance instance, VkSurfaceKHR surface, const VkAllocationCallbacks* allocator) {
  fg_streamline::DestroySurface(instance, surface, allocator, reshade_destroy_surface);
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL HookGetInstanceProcAddr(
    VkInstance instance, const char* name) {
  if (name == nullptr) return nullptr;
  if (std::strcmp(name, "vkGetInstanceProcAddr") == 0) {
    return reinterpret_cast<PFN_vkVoidFunction>(&HookGetInstanceProcAddr);
  }
  if (std::strcmp(name, "vkGetDeviceProcAddr") == 0) {
    return reinterpret_cast<PFN_vkVoidFunction>(&HookGetDeviceProcAddr);
  }
  if (std::strcmp(name, "vkCreateInstance") == 0) {
    return reinterpret_cast<PFN_vkVoidFunction>(&HookCreateInstance);
  }
  if (reshade_get_instance_proc_addr == nullptr) return nullptr;
  const auto downstream = reshade_get_instance_proc_addr(instance, name);
  if (downstream != nullptr && FrameGenerationChoiceAtStartup() == kFrameGenerationNvidia) {
    if (std::strcmp(name, "vkCreateWin32SurfaceKHR") == 0) {
      reshade_create_win32_surface = reinterpret_cast<fg_streamline::PfnCreateWin32Surface>(downstream);
      return reinterpret_cast<PFN_vkVoidFunction>(&HookCreateWin32Surface);
    }
    if (std::strcmp(name, "vkDestroySurfaceKHR") == 0) {
      reshade_destroy_surface = reinterpret_cast<fg_streamline::PfnDestroySurface>(downstream);
      return reinterpret_cast<PFN_vkVoidFunction>(&HookDestroySurface);
    }
  }
  if (std::strcmp(name, "vkCreateDevice") == 0 && downstream != nullptr) {
    reshade_create_device = reinterpret_cast<PFN_vkCreateDevice>(downstream);
    (void)EnsureInstanceState(instance);
    return reinterpret_cast<PFN_vkVoidFunction>(&HookCreateDevice);
  }
  if (instance == VK_NULL_HANDLE) return downstream;
  const auto state = EnsureInstanceState(instance);
  if (state == nullptr) return downstream;
  if (downstream == nullptr) return nullptr;
  if (std::strcmp(name, "vkDestroyInstance") == 0) {
    return reinterpret_cast<PFN_vkVoidFunction>(&HookDestroyInstance);
  }
  if (std::strcmp(name, "vkDestroyDevice") == 0) {
    return reinterpret_cast<PFN_vkVoidFunction>(&HookDestroyDevice);
  }
  if (const auto tracked = FindTrackedDeviceFunction(name); tracked != nullptr) return tracked;
  return downstream;
}


}  // namespace

namespace renodx::games::detroitbecomehuman::dlss::embedded {

void SetRuntimeCommandTracking(bool enabled) {
  runtime_command_tracking_enabled.store(enabled, std::memory_order_release);
}

bool GetCommandRecordingMetadata(
    std::uint64_t command_buffer,
    CommandRecordingMetadata* metadata) {
  return ReadCommandRecordingMetadata(
      command_buffer,
      0u,
      0u,
      false,
      metadata);
}

bool GetCurrentDynamicConstantBufferBinding(
    std::uint64_t device,
    std::uint64_t descriptor_set,
    DynamicConstantBufferBinding* binding) {
  if (binding == nullptr) return false;
  *binding = {};
  const auto& current = GetCurrentDynamicDescriptorUpdateScope();
  if (device == 0u || descriptor_set == 0u
      || ToOpaque(current.device) != device) {
    return false;
  }

  bool found = false;
  if (current.writes != nullptr) {
    for (std::uint32_t index = 0u; index < current.write_count; ++index) {
      const auto& write = current.writes[index];
      if (ToOpaque(write.dstSet) != descriptor_set
          || write.dstBinding != DETROIT_DLSS_TAA_CONSTANT_BINDING_52
          || write.dstArrayElement != 0u || write.descriptorCount != 1u
          || write.descriptorType != VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC
          || write.pBufferInfo == nullptr
          || write.pBufferInfo[0u].buffer == VK_NULL_HANDLE) {
        continue;
      }
      *binding = {
          .buffer = ToOpaque(write.pBufferInfo[0u].buffer),
          .offset = write.pBufferInfo[0u].offset,
          .range = write.pBufferInfo[0u].range,
          .descriptor_type = static_cast<std::uint32_t>(write.descriptorType),
      };
      found = true;
    }
  }
  if (current.template_data != nullptr
      && current.descriptor_update_template != VK_NULL_HANDLE
      && ToOpaque(current.template_descriptor_set) == descriptor_set) {
    const auto state = FindDeviceSharedFast(current.device);
    if (state != nullptr) {
      const std::shared_lock lock(state->descriptor_template_mutex);
      const auto entry = state->dynamic_descriptor_templates.find(
          ToOpaque(current.descriptor_update_template));
      if (entry != state->dynamic_descriptor_templates.end()) {
        VkDescriptorBufferInfo buffer_info = {};
        std::memcpy(
            &buffer_info,
            static_cast<const std::uint8_t*>(current.template_data)
                + entry->second.offset,
            sizeof(buffer_info));
        if (buffer_info.buffer != VK_NULL_HANDLE) {
          *binding = {
              .buffer = ToOpaque(buffer_info.buffer),
              .offset = buffer_info.offset,
              .range = buffer_info.range,
              .descriptor_type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
          };
          found = true;
        }
      }
    }
  }
  return found;
}

bool ReadPersistentlyMappedBufferRange(
    std::uint64_t device,
    std::uint64_t buffer,
    std::uint64_t offset,
    std::uint64_t size,
    void* destination,
    MappedBufferReadDiagnostics* diagnostics) {
  if (diagnostics != nullptr) *diagnostics = {};
  const auto fail = [diagnostics](MappedBufferReadDetail detail) {
    if (diagnostics != nullptr) diagnostics->detail = detail;
    return false;
  };
  if (device == 0u || buffer == 0u || size == 0u || destination == nullptr) {
    return fail(MappedBufferReadDetail::kInvalidArgument);
  }
  const auto state = FindDeviceSharedFast(FromOpaque<VkDevice>(device));
  if (state == nullptr || state->destroying.load(std::memory_order_acquire)) {
    return fail(MappedBufferReadDetail::kDeviceUnavailable);
  }

  const std::shared_lock lock(state->mapped_buffer_mutex);
  if (diagnostics != nullptr) {
    diagnostics->tracked_buffer_count = state->narrow_buffer_bindings.size();
    diagnostics->tracked_memory_count = state->narrow_mapped_memories.size();
  }
  const auto binding = state->narrow_buffer_bindings.find(buffer);
  if (binding == state->narrow_buffer_bindings.end()
      || binding->second.memory == VK_NULL_HANDLE) {
    return fail(MappedBufferReadDetail::kBufferBindingMissing);
  }
  if (diagnostics != nullptr) {
    diagnostics->memory = ToOpaque(binding->second.memory);
    diagnostics->binding_offset = binding->second.offset;
  }
  const auto mapped = state->narrow_mapped_memories.find(
      ToOpaque(binding->second.memory));
  if (mapped == state->narrow_mapped_memories.end()) {
    return fail(MappedBufferReadDetail::kMappedMemoryMissing);
  }
  if (diagnostics != nullptr) {
    diagnostics->mapped_offset = mapped->second.offset;
    diagnostics->mapped_size = mapped->second.size;
  }
  if (mapped->second.pointer == nullptr) {
    return fail(MappedBufferReadDetail::kMappedPointerMissing);
  }

  std::uint64_t absolute_offset = 0u;
  if (!AddWithoutOverflow(binding->second.offset, offset, &absolute_offset)) {
    return fail(MappedBufferReadDetail::kOffsetOverflow);
  }
  if (diagnostics != nullptr) diagnostics->absolute_offset = absolute_offset;
  if (absolute_offset < mapped->second.offset) {
    return fail(MappedBufferReadDetail::kBeforeMappedRange);
  }
  const std::uint64_t relative_offset =
      absolute_offset - mapped->second.offset;
  if (diagnostics != nullptr) diagnostics->relative_offset = relative_offset;
  if (mapped->second.size != VK_WHOLE_SIZE
      && (relative_offset > mapped->second.size
          || size > mapped->second.size - relative_offset)) {
    return fail(MappedBufferReadDetail::kMappedRangeExceeded);
  }
  if (relative_offset > std::numeric_limits<std::size_t>::max()
      || size > std::numeric_limits<std::size_t>::max()) {
    return fail(MappedBufferReadDetail::kAddressRangeUnsupported);
  }
  std::memcpy(
      destination,
      static_cast<const std::uint8_t*>(mapped->second.pointer)
          + static_cast<std::size_t>(relative_offset),
      static_cast<std::size_t>(size));
  if (diagnostics != nullptr) {
    diagnostics->detail = MappedBufferReadDetail::kSuccess;
  }
  return true;
}

#ifdef DETROIT_RT_POC
// Ray-traced reflections (research builds): the CPU address of a persistently mapped buffer's
// start and how many bytes from there are mapped, so the PoC reads per-draw data without a lookup
// per draw. Same checks as ReadPersistentlyMappedBufferRange.
bool RtPocMappedBufferPointer(std::uint64_t device, std::uint64_t buffer, const std::uint8_t** pointer,
                              std::uint64_t* size) {
  if (device == 0u || buffer == 0u || pointer == nullptr || size == nullptr) return false;
  const auto state = FindDeviceSharedFast(FromOpaque<VkDevice>(device));
  if (state == nullptr || state->destroying.load(std::memory_order_acquire)) return false;
  const std::shared_lock lock(state->mapped_buffer_mutex);
  const auto binding = state->narrow_buffer_bindings.find(buffer);
  if (binding == state->narrow_buffer_bindings.end() || binding->second.memory == VK_NULL_HANDLE) return false;
  const auto mapped = state->narrow_mapped_memories.find(ToOpaque(binding->second.memory));
  if (mapped == state->narrow_mapped_memories.end() || mapped->second.pointer == nullptr) return false;
  if (binding->second.offset < mapped->second.offset) return false;
  const std::uint64_t relative = binding->second.offset - mapped->second.offset;
  if (mapped->second.size == VK_WHOLE_SIZE) return false;  // unknown extent: use the checked read
  if (relative >= mapped->second.size) return false;
  *pointer = static_cast<const std::uint8_t*>(mapped->second.pointer) + static_cast<std::size_t>(relative);
  *size = mapped->second.size - relative;
  return true;
}
#endif

bool ClaimCommandRecordingEvaluation(
    std::uint64_t command_buffer,
    std::uint64_t pipeline_layout,
    std::uint64_t descriptor_set,
    CommandRecordingMetadata* metadata) {
  return ReadCommandRecordingMetadata(
      command_buffer,
      pipeline_layout,
      descriptor_set,
      true,
      metadata);
}

void RecycleFeatureCommandBuffer(std::uint64_t command_buffer) {
  if (command_buffer == 0u) return;
  const auto native = FromOpaque<VkCommandBuffer>(command_buffer);
  auto* state = FindDeviceFast(native);
  if (state == nullptr || !MayBeFeatureRecordingCandidate(*state, native)) {
    return;
  }
  const std::lock_guard lock(state->mutex);
  state->adapter_runtime.RecycleCommandBuffer(native);
  if (state->ngx_context != nullptr) {
    state->ngx_context->DiscardRecording(command_buffer);
  }
  UnmarkFeatureRecordingCandidateLocked(state, command_buffer);
  UpdateFeatureTrackingStateLocked(state);
}

void RetireFeatureCommandBuffer(std::uint64_t command_buffer) {
  if (command_buffer == 0u) return;
  const auto native = FromOpaque<VkCommandBuffer>(command_buffer);
  auto* state = FindDeviceFast(native);
  if (state == nullptr || !MayBeFeatureRecordingCandidate(*state, native)) {
    return;
  }
  const std::lock_guard lock(state->mutex);
  (void)state->adapter_runtime.RetireCommandBuffer(native);
  if (state->ngx_context != nullptr) {
    state->ngx_context->DiscardRecording(command_buffer);
  }
  UnmarkFeatureRecordingCandidateLocked(state, command_buffer);
  UpdateFeatureTrackingStateLocked(state);
}

bool AttachEarlyHooks(
    HMODULE addon_module,
    const ExtensionCache& cache,
    bool install_native_command_hooks) {
  layer_module = addon_module;
  // Frame generation test switch (FrameGeneration on and ReShade.ini [RENODX_DETROIT_FG]
  // HideCaptureLayer=1): TikTok LIVE Studio's Vulkan capture layer is left out of this
  // game only, through the switch in its own layer manifest. Set here, before the game
  // creates its Vulkan instance, which is when the loader reads it.
  if (FrameGenerationRequestedAtStartup()) {
    static std::atomic<bool> capture_layer_checked{false};
    if (!capture_layer_checked.exchange(true, std::memory_order_acq_rel)) {
      int hide = 0;
      if (!reshade::get_config_value(nullptr, "RENODX_DETROIT_FG", "HideCaptureLayer", hide)) {
        reshade::set_config_value(nullptr, "RENODX_DETROIT_FG", "HideCaptureLayer", 0);
        hide = 0;
      }
      if (hide != 0) {
        (void)SetEnvironmentVariableW(L"DISABLE_VK_LAYER_MEDIASDK_HOOK_1", L"1");
        reshade::log::message(
            reshade::log::level::warning,
            "Detroit FG: TikTok LIVE Studio's Vulkan capture layer is hidden from this game "
            "(ReShade.ini [RENODX_DETROIT_FG] HideCaptureLayer=1).");
      }
    }
  }
  const bool runtime_hooks_enabled = install_native_command_hooks;
  native_command_hooks_installed.store(
      runtime_hooks_enabled, std::memory_order_release);
  Trace(runtime_hooks_enabled
            ? "DLAA-only Vulkan begin/b52 hooks installed"
            : "Targeted Vulkan command hooks disabled");
  if (hooks_attached.load(std::memory_order_acquire)) return true;
  const bool cache_valid = CanAttachEarlyHooks(cache);
  {
    const std::lock_guard lock(bootstrap_mutex);
    cached_extensions_ready.store(cache_valid, std::memory_order_release);
    cached_instance_extensions = cache_valid ? cache.instance_extensions : std::string();
    cached_device_extensions = cache_valid ? cache.device_extensions : std::string();
  }
  if (!cache_valid) {
    SetBootstrapStatus(BootstrapStatus::kFirstRunSetup, "First-run setup");
    return false;
  }

  const HMODULE reshade = GetModuleHandleW(L"ReShade64.dll");
  if (reshade == nullptr) {
    SetBootstrapStatus(BootstrapStatus::kNativeFallback, "ReShade64.dll is not loaded");
    return false;
  }
  reshade_create_instance = reinterpret_cast<PFN_vkCreateInstance>(
      GetProcAddress(reshade, "vkCreateInstance"));
  reshade_get_instance_proc_addr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(
      GetProcAddress(reshade, "vkGetInstanceProcAddr"));
  reshade_get_device_proc_addr = reinterpret_cast<PFN_vkGetDeviceProcAddr>(
      GetProcAddress(reshade, "vkGetDeviceProcAddr"));
  if (reshade_create_instance == nullptr || reshade_get_instance_proc_addr == nullptr
      || reshade_get_device_proc_addr == nullptr) {
    SetBootstrapStatus(BootstrapStatus::kNativeFallback, "ReShade Vulkan exports are missing");
    return false;
  }

  if (DetourTransactionBegin() != NO_ERROR
      || DetourUpdateThread(GetCurrentThread()) != NO_ERROR
      || DetourAttach(
             reinterpret_cast<PVOID*>(&reshade_create_instance),
             reinterpret_cast<PVOID>(&HookCreateInstance))
             != NO_ERROR
      || DetourAttach(
             reinterpret_cast<PVOID*>(&reshade_get_instance_proc_addr),
             reinterpret_cast<PVOID>(&HookGetInstanceProcAddr))
             != NO_ERROR
      || DetourAttach(
             reinterpret_cast<PVOID*>(&reshade_get_device_proc_addr),
             reinterpret_cast<PVOID>(&HookGetDeviceProcAddr))
             != NO_ERROR
      || DetourTransactionCommit() != NO_ERROR) {
    (void)DetourTransactionAbort();
    SetBootstrapStatus(BootstrapStatus::kNativeFallback, "Failed to attach ReShade Vulkan hooks");
    return false;
  }
  hooks_attached.store(true, std::memory_order_release);
  // The shadow-map guard (Dec 3 2026 review, item 7): its two ReShade events, here before the game makes its device,
  // only with the descriptor tracking on and a feature that binds the game's shadow maps on at start.
  if (runtime_hooks_enabled) UseShadowMapGuard();
  // GPU crash reporter (test build only; empty otherwise): which of the game's inputs it destroyed.
  if (runtime_hooks_enabled) gpu_crash::RegisterEvents();
  SetBootstrapStatus(
      cache_valid ? BootstrapStatus::kEarlyHookActive : BootstrapStatus::kFirstRunSetup,
      cache_valid ? "Early hook active" : "First-run setup");
  return true;
}


bool VerifySupportedExecutable() {
  const bool supported = IsSupportedHostExecutable();
  executable_verified.store(supported, std::memory_order_release);
  {
    const std::lock_guard lock(state_mutex);
    for (const auto& [_, state] : devices) state->supported_executable = supported;
  }
  if (!supported) {
    SetBootstrapStatus(BootstrapStatus::kNativeFallback, "Unsupported Detroit executable");
  }
  return supported;
}


void RefreshDeferredStatus() {
  if (!VerifySupportedExecutable()) return;
  const auto state = GetActiveDevice();
  if (state == nullptr) {
    SetBootstrapStatus(BootstrapStatus::kFirstRunSetup, "Waiting for Vulkan device");
  } else if (!loaded_early.load(std::memory_order_acquire)) {
    SetBootstrapStatus(BootstrapStatus::kRestartRequired, "Restart required");
  } else if (!state->ngx_extensions_enabled) {
    SetBootstrapStatus(BootstrapStatus::kNativeFallback, "NGX extension cache was not applied");
  } else {
#ifdef DETROIT_UPSCALER_FSR
    SetBootstrapStatus(
        BootstrapStatus::kEarlyHookActive,
        fsr::IsActive() ? "Early hook active; starting FSR" : "Early hook active; starting DLSS");
#else
    SetBootstrapStatus(BootstrapStatus::kEarlyHookActive, "Early hook active; checking NGX");
#endif
  }
}

void SetNativeFallback(const char* reason) {
  SetBootstrapStatus(
      BootstrapStatus::kNativeFallback,
      reason != nullptr && reason[0] != '\0' ? reason : "Native TAA fallback");
}

void SetRestartRequired() {
  SetBootstrapStatus(BootstrapStatus::kRestartRequired, "Restart required");
}


std::uint64_t GetStatusRevision() {
  return bootstrap_status_revision.load(std::memory_order_acquire);
}

const char* GetStatusText() {
  thread_local std::string copy;
  const std::lock_guard lock(bootstrap_detail_mutex);
  copy = bootstrap_detail;
  return copy.c_str();
}

bool WasLoadedEarly() { return loaded_early.load(std::memory_order_acquire); }


bool CanInsertComputeWriteBarrier(std::uint64_t command_buffer) {
  if (command_buffer == 0u) return false;
  const auto state =
      FindDeviceSharedFast(FromOpaque<VkCommandBuffer>(command_buffer));
  return state != nullptr
         && !state->destroying.load(std::memory_order_acquire)
         && state->next_cmd_pipeline_barrier != nullptr;
}

bool CaptureDofCompositeImageSnapshot(
    std::uint64_t command_buffer,
    DofCompositeImageSnapshot* snapshot,
    DofCompositeCaptureDetail* detail) {
  if (detail != nullptr) {
    *detail = DofCompositeCaptureDetail::kNotAttempted;
  }
  const auto fail = [detail](DofCompositeCaptureDetail failure) {
    if (detail != nullptr) *detail = failure;
    return false;
  };
  if (snapshot == nullptr || command_buffer == 0u) {
    return fail(DofCompositeCaptureDetail::kInvalidArgument);
  }
  *snapshot = {};
  const auto state =
      FindDeviceSharedFast(FromOpaque<VkCommandBuffer>(command_buffer));
  if (state == nullptr) {
    return fail(DofCompositeCaptureDetail::kDeviceStateUnavailable);
  }
  if (!state->supported_executable) {
    return fail(DofCompositeCaptureDetail::kUnsupportedExecutable);
  }
  if (state->destroying.load(std::memory_order_acquire)) {
    return fail(DofCompositeCaptureDetail::kDeviceDestroying);
  }
  if (state->next_cmd_push_constants == nullptr) {
    return fail(DofCompositeCaptureDetail::kPushConstantsUnavailable);
  }

  const std::lock_guard lock(state->tracking_mutex);
  const auto command =
      state->command_buffer_dof_composite_states.find(command_buffer);
  if (command == state->command_buffer_dof_composite_states.end()) {
    return fail(DofCompositeCaptureDetail::kCommandStateMissing);
  }
  if (command->second.pipeline == VK_NULL_HANDLE
      || command->second.pipeline_layout == VK_NULL_HANDLE
      || command->second.descriptor_set == VK_NULL_HANDLE
      || !command->second.dynamic_offset_valid) {
    return fail(DofCompositeCaptureDetail::kCommandStateIncomplete);
  }
  const auto descriptor_set =
      state->descriptor_sets.find(ToOpaque(command->second.descriptor_set));
  if (descriptor_set == state->descriptor_sets.end()) {
    return fail(DofCompositeCaptureDetail::kDescriptorSetMissing);
  }
  const auto descriptor_layout = state->descriptor_set_layouts.find(
      ToOpaque(descriptor_set->second.layout));
  if (descriptor_layout == state->descriptor_set_layouts.end()) {
    return fail(DofCompositeCaptureDetail::kDescriptorSetLayoutMissing);
  }
  if (!descriptor_layout->second.dof_composite_candidate) {
    return fail(DofCompositeCaptureDetail::kDescriptorSetLayoutMismatch);
  }
  const auto pipeline_layout = state->pipeline_layouts.find(
      ToOpaque(command->second.pipeline_layout));
  if (pipeline_layout == state->pipeline_layouts.end()) {
    return fail(DofCompositeCaptureDetail::kPipelineLayoutMissing);
  }
  if (pipeline_layout->second.set_layouts.size() != 1u
      || pipeline_layout->second.set_layouts[0u] != descriptor_set->second.layout
      || !HasDofCompositePushConstantRange(pipeline_layout->second)) {
    return fail(DofCompositeCaptureDetail::kPipelineLayoutMismatch);
  }
  const auto& push_constant_range =
      pipeline_layout->second.push_constant_ranges[0u];

  DofCompositeImageSnapshot candidate = {
      .command_buffer = command_buffer,
      .descriptor_set = ToOpaque(command->second.descriptor_set),
      .pipeline_layout = ToOpaque(command->second.pipeline_layout),
      .compute_pipeline = ToOpaque(command->second.pipeline),
      .descriptor_set_index = 0u,
      .binding = 16u,
      .dynamic_offset_count = 1u,
      .dynamic_offset = command->second.dynamic_offset,
      .push_constant_stage_flags = push_constant_range.stageFlags,
      .push_constant_offset = push_constant_range.offset,
      .push_constant_size = push_constant_range.size,
  };
  if (!FillImageBindingLocked(
          *state,
          descriptor_set->second,
           command->second.descriptor_set,
           candidate.binding,
           &candidate.image)) {
    return fail(DofCompositeCaptureDetail::kOutputBindingUnavailable);
  }
  if (!FillImageBindingLocked(
          *state,
          descriptor_set->second,
           command->second.descriptor_set,
           3u,
           &candidate.depth)) {
    return fail(DofCompositeCaptureDetail::kDepthBindingUnavailable);
  }
  if (candidate.image.descriptor_type
      != static_cast<std::uint32_t>(VK_DESCRIPTOR_TYPE_STORAGE_IMAGE)) {
    return fail(DofCompositeCaptureDetail::kOutputDescriptorTypeMismatch);
  }
  if (candidate.image.resource.layout != VK_IMAGE_LAYOUT_GENERAL) {
    return fail(DofCompositeCaptureDetail::kOutputLayoutMismatch);
  }
  if (candidate.depth.descriptor_type
      != static_cast<std::uint32_t>(
          VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)) {
    return fail(DofCompositeCaptureDetail::kDepthDescriptorTypeMismatch);
  }
  *snapshot = candidate;
  // Freeze the verified game state while the add-on records its private
  // pipelines. If ReShade happens to route those binds through this embedded
  // layer, they must not overwrite the restore snapshot. Native restore thaws
  // tracking after rebinding Detroit's original state.
  GetThreadComputeCommandStates()[command_buffer]
      .dof_composite_descriptor_set_bound = false;
  if (detail != nullptr) *detail = DofCompositeCaptureDetail::kSuccess;
  return true;
}

bool ReleaseDofCompositeImageSnapshot(
    const DofCompositeImageSnapshot& snapshot) {
  if (snapshot.command_buffer == 0u || snapshot.descriptor_set == 0u
      || snapshot.pipeline_layout == 0u || snapshot.compute_pipeline == 0u
      || snapshot.descriptor_set_index != 0u
      || snapshot.dynamic_offset_count != 1u) {
    return false;
  }
  const auto state = FindDeviceSharedFast(
      FromOpaque<VkCommandBuffer>(snapshot.command_buffer));
  if (state == nullptr || state->destroying.load(std::memory_order_acquire)) {
    return false;
  }
  {
    const std::lock_guard lock(state->tracking_mutex);
    const auto command = state->command_buffer_dof_composite_states.find(
        snapshot.command_buffer);
    if (command == state->command_buffer_dof_composite_states.end()
        || !command->second.dynamic_offset_valid
        || ToOpaque(command->second.pipeline) != snapshot.compute_pipeline
        || ToOpaque(command->second.pipeline_layout) != snapshot.pipeline_layout
        || ToOpaque(command->second.descriptor_set) != snapshot.descriptor_set
        || command->second.dynamic_offset != snapshot.dynamic_offset) {
      return false;
    }
    const auto layout = state->pipeline_layouts.find(
        ToOpaque(command->second.pipeline_layout));
    if (layout == state->pipeline_layouts.end()
        || !HasDofCompositePushConstantRange(layout->second)) {
      return false;
    }
  }
  auto& local = GetThreadComputeCommandStates()[snapshot.command_buffer];
  local.pipeline = FromOpaque<VkPipeline>(snapshot.compute_pipeline);
  local.dof_composite_descriptor_set_bound = true;
  return true;
}

bool RestoreDofCompositeComputeState(
    const DofCompositeImageSnapshot& snapshot,
    const void* push_constant_data,
    std::uint32_t push_constant_size) {
  if (snapshot.command_buffer == 0u || snapshot.descriptor_set == 0u
      || snapshot.pipeline_layout == 0u || snapshot.compute_pipeline == 0u
      || snapshot.descriptor_set_index != 0u
      || snapshot.dynamic_offset_count != 1u
      || snapshot.push_constant_stage_flags == 0u
      || snapshot.push_constant_offset != 0u
      || snapshot.push_constant_size != 112u
      || push_constant_data == nullptr
      || push_constant_size != snapshot.push_constant_size) {
    return false;
  }
  const auto command_buffer =
      FromOpaque<VkCommandBuffer>(snapshot.command_buffer);
  const auto state = FindDeviceSharedFast(command_buffer);
  if (state == nullptr || state->destroying.load(std::memory_order_acquire)
      || state->next_cmd_bind_pipeline == nullptr
      || state->next_cmd_bind_descriptor_sets == nullptr
      || state->next_cmd_push_constants == nullptr) {
    return false;
  }

  VkPipeline pipeline = VK_NULL_HANDLE;
  VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
  VkDescriptorSet descriptor_set = VK_NULL_HANDLE;
  std::uint32_t dynamic_offset = 0u;
  {
    const std::lock_guard lock(state->tracking_mutex);
    const auto command = state->command_buffer_dof_composite_states.find(
        snapshot.command_buffer);
    if (command == state->command_buffer_dof_composite_states.end()
        || !command->second.dynamic_offset_valid
        || ToOpaque(command->second.pipeline) != snapshot.compute_pipeline
        || ToOpaque(command->second.pipeline_layout) != snapshot.pipeline_layout
        || ToOpaque(command->second.descriptor_set) != snapshot.descriptor_set
        || command->second.dynamic_offset != snapshot.dynamic_offset) {
      return false;
    }
    const auto layout = state->pipeline_layouts.find(
        ToOpaque(command->second.pipeline_layout));
    if (layout == state->pipeline_layouts.end()
        || !HasDofCompositePushConstantRange(layout->second)) {
      return false;
    }
    const auto& push_constant_range = layout->second.push_constant_ranges[0u];
    if (push_constant_range.stageFlags != snapshot.push_constant_stage_flags
        || push_constant_range.offset != snapshot.push_constant_offset
        || push_constant_range.size != snapshot.push_constant_size) {
      return false;
    }
    pipeline = command->second.pipeline;
    pipeline_layout = command->second.pipeline_layout;
    descriptor_set = command->second.descriptor_set;
    dynamic_offset = command->second.dynamic_offset;
  }

  state->next_cmd_bind_pipeline(
      command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
  state->next_cmd_bind_descriptor_sets(
      command_buffer,
      VK_PIPELINE_BIND_POINT_COMPUTE,
      pipeline_layout,
      snapshot.descriptor_set_index,
      1u,
      &descriptor_set,
      1u,
      &dynamic_offset);
  state->next_cmd_push_constants(
      command_buffer,
      pipeline_layout,
      static_cast<VkShaderStageFlags>(snapshot.push_constant_stage_flags),
      snapshot.push_constant_offset,
      snapshot.push_constant_size,
      push_constant_data);
  auto& local = GetThreadComputeCommandStates()[snapshot.command_buffer];
  local.pipeline = pipeline;
  local.dof_composite_descriptor_set_bound = true;
  {
    const std::lock_guard lock(state->tracking_mutex);
    state->command_buffer_dof_composite_states[snapshot.command_buffer] = {
        .pipeline = pipeline,
        .pipeline_layout = pipeline_layout,
        .descriptor_set = descriptor_set,
        .dynamic_offset = dynamic_offset,
        .dynamic_offset_valid = true,
    };
  }
  return true;
}

bool RecordSssr(const SssrDispatchInfo& info) {
  // Each early exit logs its reason once (the caller falls back to the game's SSR).
  const auto refuse = [](const char* reason) {
    thread_local const char* last = nullptr;
    if (reason != last) {
      last = reason;
      Trace(std::string("SSSR: refused before recording: ") + reason);
    }
    return false;
  };
  if (info.command_buffer == 0u || info.game_pipeline_layout == 0u) {
    return refuse("no command buffer or pipeline layout handle");
  }
  const auto command_buffer = FromOpaque<VkCommandBuffer>(info.command_buffer);
  const auto state = FindDeviceSharedFast(command_buffer);
  if (state == nullptr) return refuse("command buffer has no tracked device");
  if (state->destroying.load(std::memory_order_acquire)) return refuse("device is being destroyed");
  if (!state->sssr_available) return refuse("SSSR runtime unavailable on this device");

  SssrGameLayout game_layout = {};
  {
    const std::lock_guard lock(state->tracking_mutex);
    const auto layout = state->sssr_layouts.find(info.game_pipeline_layout);
    if (layout == state->sssr_layouts.end()) {
      return refuse("game pipeline layout is not tracked by the layer");
    }
    if (layout->second.set_layouts.empty()) return refuse("game pipeline layout has no set layouts");
    if (layout->second.push_constant_ranges.size() > game_layout.push_constant_ranges.size()) {
      return refuse("game pipeline layout has more than 4 push-constant ranges");
    }
    game_layout.set0_layout = layout->second.set_layouts[0u];
    game_layout.push_constant_range_count =
        static_cast<std::uint32_t>(layout->second.push_constant_ranges.size());
    std::copy(
        layout->second.push_constant_ranges.begin(),
        layout->second.push_constant_ranges.end(),
        game_layout.push_constant_ranges.begin());
  }

  const SssrRecordInfo record_info = {
      .width = info.width,
      .height = info.height,
      .groups_x = info.groups_x,
      .groups_y = info.groups_y,
      .normal_width = info.normal_width,
      .normal_height = info.normal_height,
      .denoise = info.denoise,
      .constants = info.constants,
      .rt_mode = info.rt_mode,
  };
  const bool recorded =
      state->sssr_runtime.Record(command_buffer, game_layout, record_info);
  if (recorded
      && !RestoreGameComputeBindings(state->next_cmd_bind_descriptor_sets, command_buffer)) {
    thread_local bool restore_logged = false;
    if (!restore_logged) {
      restore_logged = true;
      Trace("SSSR: the game's compute bindings could not be restored after the SSR passes "
            "(binding history unavailable for this command buffer)");
    }
  }
  if (!recorded) {
    // Log each distinct failure once: the caller falls back to the game's SSR.
    thread_local const char* last_logged = nullptr;
    const char* error = state->sssr_runtime.LastError();
    if (error != last_logged) {
      last_logged = error;
      Trace(std::string(info.rt_mode != 0u ? "RT reflection pass: record refused: " : "SSSR: record refused: ")
            + error);
    }
  }
  return recorded;
}

bool GameCameraForSsrFrame(const float* view_to_prev, float* view, float* inv_view, const double* prefer_inv_view) {
#ifdef DETROIT_UPSCALER_FSR
  if (view_to_prev == nullptr || view == nullptr || inv_view == nullptr) return false;
  // A snapshot from this frame: newer than ~3 frames at 30 fps.
  constexpr std::uint64_t kMaxAgeMs = 100u;
  static constexpr float kRotationTolerance = 2e-3f;     // matrix entries
  static constexpr float kTranslationTolerance = 5e-3f;  // metres
  const std::uint64_t now = ssgi::NowMs();
  // This frame's view -> last frame's view = previous view (world -> previous view) x inverse view.
  const auto fits_motion = [view_to_prev](const CameraSnapshot& snapshot) {
    const auto product = CameraMultiply(snapshot.matrices.prev_view, snapshot.matrices.inv_view);
    for (std::size_t i = 0u; i < 16u; ++i) {
      const float tolerance = (i >= 12u && i < 15u) ? kTranslationTolerance : kRotationTolerance;
      if (std::abs(product[i] - static_cast<double>(view_to_prev[i])) > tolerance) return false;
    }
    return true;
  };
  // Distance from the preferred camera: metres, and |R_a - R_b| / sqrt(2) as an angle in degrees.
  const auto from_preferred = [prefer_inv_view](const CameraSnapshot& snapshot, double* move, double* turn) {
    const auto& m = snapshot.matrices.inv_view;
    const double dx = static_cast<double>(m[12]) - prefer_inv_view[12];
    const double dy = static_cast<double>(m[13]) - prefer_inv_view[13];
    const double dz = static_cast<double>(m[14]) - prefer_inv_view[14];
    double sum = 0.0;
    for (int column = 0; column < 3; ++column) {
      for (int row = 0; row < 3; ++row) {
        const double d = static_cast<double>(m[column * 4 + row]) - prefer_inv_view[column * 4 + row];
        sum += d * d;
      }
    }
    *move = std::sqrt(dx * dx + dy * dy + dz * dz);
    *turn = std::sqrt(sum * 0.5) * 57.29577951308232;
  };
  std::string dump;  // RT test builds: the ring when the preferred camera was missing (logged after the lock)
  {
    auto& snapshots = GetCameraSnapshots();
    const std::lock_guard lock(snapshots.mutex);
    const CameraSnapshot* newest_match = nullptr;
    bool preferred = false;
    for (std::size_t age = 0u; age < kCameraSnapshotCount; ++age) {
      const std::size_t index = (snapshots.newest + kCameraSnapshotCount - age) % kCameraSnapshotCount;
      const CameraSnapshot& snapshot = snapshots.ring[index];
      if (snapshot.ms == 0u || now < snapshot.ms || now - snapshot.ms > kMaxAgeMs) continue;
      if (!fits_motion(snapshot)) continue;
      if (newest_match == nullptr) newest_match = &snapshot;
      if (prefer_inv_view == nullptr) break;
      // The preferred camera (the one the caller already follows): the same test as ssr_capture.hpp's "same"
      // (0.3 mm, 0.002 deg).
      double move = 0.0;
      double turn = 0.0;
      from_preferred(snapshot, &move, &turn);
      if (move <= 0.0003 && turn <= 0.002) {
        newest_match = &snapshot;
        preferred = true;
        break;
      }
    }
    if (newest_match == nullptr) return false;
    std::memcpy(view, newest_match->matrices.view.data(), 16u * sizeof(float));
    std::memcpy(inv_view, newest_match->matrices.inv_view.data(), 16u * sizeof(float));
#ifdef DETROIT_RT_POC
    // Test builds (Dec 4 2026): when another view far from the followed camera (a cut's size: 0.5 m / 20 deg) is all
    // that matched, the whole ring once per case (capped): was the frame's own camera pushed out, too old, or there
    // but not fitting the frame's motion?
    if constexpr (renodx::games::detroitbecomehuman::kTestLogs) {
      static std::uint32_t dumps_logged = 0u;
      double move = 0.0;
      double turn = 0.0;
      if (prefer_inv_view != nullptr && !preferred) from_preferred(*newest_match, &move, &turn);
      if (prefer_inv_view != nullptr && !preferred && (move > 0.5 || turn > 20.0) && dumps_logged < 12u) {
        ++dumps_logged;
        dump = std::format(
            "Detroit RT PoC: reflections: camera snapshots: only another view matched ({:.2f} m, {:.1f} deg from the "
            "followed camera; dump {} of 12). Ring, newest first (age ms, size, jitter px, m / deg from the followed "
            "camera, fits the frame's motion):",
            move, turn, dumps_logged);
        for (std::size_t age = 0u; age < kCameraSnapshotCount; ++age) {
          const CameraSnapshot& snapshot =
              snapshots.ring[(snapshots.newest + kCameraSnapshotCount - age) % kCameraSnapshotCount];
          if (snapshot.ms == 0u) continue;
          double m = 0.0;
          double t = 0.0;
          from_preferred(snapshot, &m, &t);
          dump += std::format(" [{}: {} ms, {:.0f}x{:.0f}, ({:.3f}, {:.3f}), {:.2f} / {:.1f}, {}]", age,
                              now >= snapshot.ms ? static_cast<std::int64_t>(now - snapshot.ms)
                                                 : -static_cast<std::int64_t>(snapshot.ms - now),
                              snapshot.width, snapshot.height, snapshot.jitter_x, snapshot.jitter_y, m, t,
                              fits_motion(snapshot) ? "yes" : "no");
        }
      }
    }
#else
    (void)preferred;
#endif
  }
  if (!dump.empty()) reshade::log::message(reshade::log::level::info, dump.c_str());
  return true;
#else
  (void)view_to_prev;
  (void)view;
  (void)inv_view;
  (void)prefer_inv_view;
  return false;
#endif
}

bool CameraIsOtherView(const double* followed_inv_view, double followed_move, double followed_turn,
                       const float* candidate_inv_view, std::uint64_t followed_since, OtherViewCheck* check) {
#ifdef DETROIT_UPSCALER_FSR
  if (followed_inv_view == nullptr || candidate_inv_view == nullptr) return false;
  const std::uint64_t now = ssgi::NowMs();
  // Distance between a snapshot's camera and a camera: metres, and |R_a - R_b| / sqrt(2) as degrees (as
  // GameCameraForSsrFrame's).
  const auto distance = [](const CameraSnapshot& snapshot, const auto* other, double* move, double* turn) {
    const auto& m = snapshot.matrices.inv_view;
    const double dx = static_cast<double>(m[12]) - static_cast<double>(other[12]);
    const double dy = static_cast<double>(m[13]) - static_cast<double>(other[13]);
    const double dz = static_cast<double>(m[14]) - static_cast<double>(other[14]);
    double sum = 0.0;
    for (int column = 0; column < 3; ++column) {
      for (int row = 0; row < 3; ++row) {
        const double d = static_cast<double>(m[column * 4 + row]) - static_cast<double>(other[column * 4 + row]);
        sum += d * d;
      }
    }
    *move = std::sqrt(dx * dx + dy * dy + dz * dz);
    *turn = std::sqrt(sum * 0.5) * 57.29577951308232;
  };
  // Snapshots of the last 400 ms (slow frames: a capture's 230-390 ms ones still see the frame before).
  constexpr std::uint64_t kMaxAgeMs = 400u;
  // The candidate's own earlier snapshots: within 10 cm / 2 deg of it (a still or slow view).
  constexpr double kCandidateMove = 0.10;
  constexpr double kCandidateTurn = 2.0;
  std::uint64_t followed_last = 0u;     // the followed camera's latest sighting (capture order)
  std::uint64_t followed_last_ms = 0u;
  std::uint64_t candidate_first = 0u;   // the candidate camera's first sighting still in the ring
  std::uint64_t candidate_first_ms = 0u;
  std::uint32_t followed_count = 0u;
  std::uint32_t candidate_count = 0u;
  std::uint64_t captures = 0u;
  {
    auto& snapshots = GetCameraSnapshots();
    const std::lock_guard lock(snapshots.mutex);
    captures = snapshots.captures;
    for (const CameraSnapshot& snapshot : snapshots.ring) {
      if (snapshot.ms == 0u || now < snapshot.ms || now - snapshot.ms > kMaxAgeMs) continue;
      double move = 0.0;
      double turn = 0.0;
      distance(snapshot, followed_inv_view, &move, &turn);
      if (move <= followed_move && turn <= followed_turn) {
        ++followed_count;
        if (snapshot.last_order > followed_last) {
          followed_last = snapshot.last_order;
          followed_last_ms = snapshot.ms;
        }
        continue;
      }
      distance(snapshot, candidate_inv_view, &move, &turn);
      if (move <= kCandidateMove && turn <= kCandidateTurn) {
        ++candidate_count;
        if (candidate_first == 0u || snapshot.first_order < candidate_first) {
          candidate_first = snapshot.first_order;
          candidate_first_ms = snapshot.ms;
        }
      }
    }
  }
  const bool other = followed_last != 0u && candidate_first != 0u && candidate_first < followed_last
                     && followed_last > followed_since;
  if (check != nullptr) {
    check->captures_now = captures;
    check->followed_snapshots = followed_count;
    check->candidate_snapshots = candidate_count;
    check->followed_captures_ago =
        followed_last != 0u ? static_cast<std::uint32_t>(std::min<std::uint64_t>(captures - followed_last, 9999u))
                            : 0u;
    check->candidate_lead = (followed_last != 0u && candidate_first != 0u && candidate_first < followed_last)
                                ? static_cast<std::uint32_t>(std::min<std::uint64_t>(followed_last - candidate_first, 9999u))
                                : 0u;
    check->followed_age_ms =
        followed_last_ms != 0u ? static_cast<std::uint32_t>(std::min<std::uint64_t>(now - followed_last_ms, 9999u)) : 0u;
    check->candidate_age_ms =
        candidate_first_ms != 0u ? static_cast<std::uint32_t>(std::min<std::uint64_t>(now - candidate_first_ms, 9999u))
                                 : 0u;
  }
  return other;
#else
  (void)followed_inv_view;
  (void)followed_move;
  (void)followed_turn;
  (void)candidate_inv_view;
  (void)followed_since;
  (void)check;
  return false;
#endif
}

bool RecordSssrDenoise(const SssrDenoiseDispatchInfo& info) {
  // Each early exit logs its reason once (the caller keeps the game's filter).
  const auto refuse = [](const char* reason) {
    thread_local const char* last = nullptr;
    if (reason != last) {
      last = reason;
      Trace(std::string("SSSR denoiser: refused before recording: ") + reason);
    }
    return false;
  };
  if (info.command_buffer == 0u || info.game_pipeline_layout == 0u) {
    return refuse("no command buffer or pipeline layout handle");
  }
  const auto command_buffer = FromOpaque<VkCommandBuffer>(info.command_buffer);
  const auto state = FindDeviceSharedFast(command_buffer);
  if (state == nullptr) return refuse("command buffer has no tracked device");
  if (state->destroying.load(std::memory_order_acquire)) return refuse("device is being destroyed");
  if (!state->sssr_available) return refuse("SSSR runtime unavailable on this device");

  SssrGameLayout game_layout = {};
  {
    const std::lock_guard lock(state->tracking_mutex);
    // sssr_layouts holds every pipeline layout the game creates.
    const auto layout = state->sssr_layouts.find(info.game_pipeline_layout);
    if (layout == state->sssr_layouts.end()) {
      return refuse("game pipeline layout is not tracked by the layer");
    }
    if (layout->second.set_layouts.empty()) return refuse("game pipeline layout has no set layouts");
    if (layout->second.push_constant_ranges.size() > game_layout.push_constant_ranges.size()) {
      return refuse("game pipeline layout has more than 4 push-constant ranges");
    }
    game_layout.set0_layout = layout->second.set_layouts[0u];
    game_layout.push_constant_range_count =
        static_cast<std::uint32_t>(layout->second.push_constant_ranges.size());
    std::copy(
        layout->second.push_constant_ranges.begin(),
        layout->second.push_constant_ranges.end(),
        game_layout.push_constant_ranges.begin());
  }

  const SssrDenoiseRecordInfo record_info = {.width = info.width, .height = info.height};
  const bool recorded =
      state->sssr_runtime.RecordDenoise(command_buffer, game_layout, record_info);
  if (recorded
      && !RestoreGameComputeBindings(state->next_cmd_bind_descriptor_sets, command_buffer)) {
    thread_local bool restore_logged = false;
    if (!restore_logged) {
      restore_logged = true;
      Trace("SSSR denoiser: the game's compute bindings could not be restored afterwards "
            "(binding history unavailable for this command buffer)");
    }
  }
  if (!recorded) {
    // Log each distinct failure once: the caller falls back to the game's filter.
    thread_local const char* last_logged = nullptr;
    const char* error = state->sssr_runtime.LastError();
    if (error != last_logged) {
      last_logged = error;
      Trace(std::string("SSSR denoiser: record refused: ") + error);
    }
  }
  return recorded;
}

namespace {

// Shared by both XeGTAO recording points. Each early exit logs its reason once
// per call site (the caller keeps the game's HBAO result).
[[nodiscard]] std::shared_ptr<DeviceState> FindXegtaoDevice(
    std::uint64_t opaque_command_buffer, std::uint64_t pipeline_layout,
    XegtaoGameLayout* game_layout, const char** reason) {
  if (opaque_command_buffer == 0u || pipeline_layout == 0u) {
    *reason = "no command buffer or pipeline layout handle";
    return nullptr;
  }
  const auto command_buffer = FromOpaque<VkCommandBuffer>(opaque_command_buffer);
  auto state = FindDeviceSharedFast(command_buffer);
  if (state == nullptr) {
    *reason = "command buffer has no tracked device";
    return nullptr;
  }
  if (state->destroying.load(std::memory_order_acquire)) {
    *reason = "device is being destroyed";
    return nullptr;
  }
  if (!state->xegtao_available) {
    *reason = "XeGTAO runtime unavailable on this device";
    return nullptr;
  }
  const std::lock_guard lock(state->tracking_mutex);
  // sssr_layouts holds every pipeline layout the game creates.
  const auto layout = state->sssr_layouts.find(pipeline_layout);
  if (layout == state->sssr_layouts.end()) {
    *reason = "game pipeline layout is not tracked by the layer";
    return nullptr;
  }
  if (layout->second.set_layouts.empty()) {
    *reason = "game pipeline layout has no set layouts";
    return nullptr;
  }
  if (layout->second.push_constant_ranges.size() > game_layout->push_constant_ranges.size()) {
    *reason = "game pipeline layout has more than 4 push-constant ranges";
    return nullptr;
  }
  game_layout->set0_layout = layout->second.set_layouts[0u];
  game_layout->push_constant_range_count =
      static_cast<std::uint32_t>(layout->second.push_constant_ranges.size());
  std::copy(
      layout->second.push_constant_ranges.begin(),
      layout->second.push_constant_ranges.end(),
      game_layout->push_constant_ranges.begin());
  return state;
}

void TraceXegtaoOnce(const char* prefix, const char* reason) {
  thread_local const char* last = nullptr;
  if (reason != last) {
    last = reason;
    Trace(std::string("XeGTAO: ") + prefix + reason);
  }
}

// AO Temporal Filter (Dec 2 2026 evening; the author: item 4, "last frame's camera at the AO pass"; "I want all features to
// use as much information from the game as possible"): this frame's view -> the previous AO frame's view, from the
// game's own S_PASS (its _mView / _mInvView and _mPreviousFrameMatrices[0]._mView, kept by the camera snapshots).
// The AO's field of view (its HBAO projection) picks the main camera's snapshots (other views of the same size have
// other FOVs); the chain (the snapshot's previous view is the view the last AO frame used) proves the snapshot is this
// frame's. Without it the filter starts its history again this frame (never a wrong reprojection).
struct AoCameraState {
  std::mutex mutex;
  bool last_valid = false;
  std::array<float, 16u> last_view = {};
  // The 10 s log window.
  std::uint64_t window_start_ms = 0u;
  std::uint32_t frames = 0u;
  std::uint32_t chained = 0u;       // this frame's camera found (the chain holds)
  std::uint32_t not_captured = 0u;  // the newest main-camera snapshot is still the last AO frame's
  std::uint32_t restarted = 0u;     // a new camera without the chain (a cut, a skipped frame, the first frame)
  std::uint32_t no_snapshot = 0u;   // no recent snapshot with the AO's field of view
  double fov_ratio_sum = 0.0;       // the newest snapshot's FOV against the AO's (1 = the same camera)
  std::uint32_t fov_ratio_count = 0u;
};

AoCameraState& GetAoCameraState() {
  static AoCameraState state;
  return state;
}

bool AoCameraStep(const XegtaoTraceInfo& info, std::array<float, 12u>* rows) {
  // ndc_to_view = (2 tan_x, -2 tan_y, -tan_x, tan_y) (xegtao_runtime.cpp); the snapshot's projection [0] = 1 / tan_x,
  // [5] = 1 / tan_y.
  const float tan_x = 0.5f * std::abs(info.constants.ndc_to_view[0]);
  const float tan_y = 0.5f * std::abs(info.constants.ndc_to_view[1]);
  constexpr std::uint64_t kMaxAgeMs = 100u;
  constexpr float kFovTolerance = 0.01f;
  const std::uint64_t now = ssgi::NowMs();
  auto& ao = GetAoCameraState();
  const std::lock_guard ao_lock(ao.mutex);
  ++ao.frames;
  const CameraSnapshot* newest = nullptr;
  const CameraSnapshot* chained = nullptr;
  auto& snapshots = GetCameraSnapshots();
  const std::lock_guard lock(snapshots.mutex);
  bool first = true;
  for (std::size_t age = 0u; age < kCameraSnapshotCount; ++age) {
    const CameraSnapshot& s = snapshots.ring[(snapshots.newest + kCameraSnapshotCount - age) % kCameraSnapshotCount];
    if (s.ms == 0u || now < s.ms || now - s.ms > kMaxAgeMs || !s.matrices.valid) continue;
    const float p0 = std::abs(s.matrices.projection[0u]);
    const float p5 = std::abs(s.matrices.projection[5u]);
    if (!(p0 > 0.f) || !(p5 > 0.f)) continue;
    const float ratio_x = tan_x * p0;  // the AO's tan / the snapshot's
    const float ratio_y = tan_y * p5;
    if (first && std::isfinite(ratio_x)) {
      first = false;
      ao.fov_ratio_sum += ratio_x;
      ++ao.fov_ratio_count;
    }
    if (std::abs(ratio_x - 1.f) > kFovTolerance || std::abs(ratio_y - 1.f) > kFovTolerance) continue;
    if (newest == nullptr) newest = &s;
    if (ao.last_valid && SameCameraView(s.matrices.prev_view, ao.last_view)) {
      chained = &s;
      break;
    }
  }
  if (chained != nullptr) {
    // This frame's view -> last frame's view = previous view (world -> previous view) x inverse view, as rows of a
    // 3x4 (column-major source; the RT build's RigidRows layout).
    const auto m = CameraMultiply(chained->matrices.prev_view, chained->matrices.inv_view);
    bool finite = true;
    for (std::size_t r = 0u; r < 3u; ++r) {
      for (std::size_t c = 0u; c < 4u; ++c) {
        const auto value = static_cast<float>(m[c * 4u + r]);
        finite = finite && std::isfinite(value);
        (*rows)[r * 4u + c] = value;
      }
    }
    ao.last_view = chained->matrices.view;
    ao.last_valid = true;
    if (finite) {
      ++ao.chained;
      return true;
    }
    ++ao.restarted;
    return false;
  }
  if (newest != nullptr && ao.last_valid && SameCameraView(newest->matrices.view, ao.last_view)) {
    ++ao.not_captured;  // this frame's camera is not captured yet: keep the last view, start again
    return false;
  }
  if (newest != nullptr) {
    ++ao.restarted;
    ao.last_view = newest->matrices.view;
    ao.last_valid = true;
    return false;
  }
  ++ao.no_snapshot;
  ao.last_valid = false;
  return false;
}

// Every 10 s while the filter runs: where its camera came from, and what the history did (GPU counters).
void LogAoHistoryCheck() {
  auto& ao = GetAoCameraState();
  const std::uint64_t now = ssgi::NowMs();
  std::string text;
  {
    const std::lock_guard lock(ao.mutex);
    if (ao.window_start_ms == 0u) ao.window_start_ms = now;
    if (now < ao.window_start_ms + 10000u) return;
    namespace xs = renodx::games::detroitbecomehuman::dlss::xegtao;
    const std::uint64_t surface = xs::g_rtao_history_stats[0].exchange(0u, std::memory_order_relaxed);
    const std::uint64_t usable = xs::g_rtao_history_stats[1].exchange(0u, std::memory_order_relaxed);
    const std::uint64_t frame_sum = xs::g_rtao_history_stats[2].exchange(0u, std::memory_order_relaxed);
    const std::uint64_t few = xs::g_rtao_history_stats[3].exchange(0u, std::memory_order_relaxed);
    const std::uint64_t clamped = xs::g_rtao_history_stats[4].exchange(0u, std::memory_order_relaxed);
    for (std::size_t i = 5u; i < 8u; ++i) xs::g_rtao_history_stats[i].store(0u, std::memory_order_relaxed);
    const std::uint32_t runs = xs::g_history_runs.exchange(0u, std::memory_order_relaxed);
    const std::uint32_t restarts = xs::g_history_restarts.exchange(0u, std::memory_order_relaxed);
    const char* error = xs::g_history_error.exchange(nullptr, std::memory_order_relaxed);
    const auto pct = [](std::uint64_t part, std::uint64_t whole) {
      return whole != 0u ? 100.0 * static_cast<double>(part) / static_cast<double>(whole) : 0.0;
    };
    text = std::format(
        "Detroit AO temporal filter check ({} AO frames): the game's camera for this frame {} ({:.0f}%), not captured "
        "yet {}, restarted {} (cut, skipped or first frame), no snapshot {}; AO / camera field of view {:.4f}; filter "
        "passes with history {}, started again {}; pixels with usable history {:.1f}% (mean frames {:.2f}), few "
        "frames {:.1f}%, clamped {:.1f}%{}{}",
        ao.frames, ao.chained, pct(ao.chained, ao.frames), ao.not_captured, ao.restarted, ao.no_snapshot,
        ao.fov_ratio_count != 0u ? ao.fov_ratio_sum / ao.fov_ratio_count : 0.0, runs, restarts, pct(usable, surface),
        surface != 0u ? static_cast<double>(frame_sum) / static_cast<double>(surface) : 0.0, pct(few, surface),
        pct(clamped, surface), error != nullptr ? "; not run: " : "", error != nullptr ? error : "");
    ao.window_start_ms = now;
    ao.frames = ao.chained = ao.not_captured = ao.restarted = ao.no_snapshot = 0u;
    ao.fov_ratio_sum = 0.0;
    ao.fov_ratio_count = 0u;
  }
  if (contact::g_log_hook != nullptr) contact::g_log_hook(text.c_str());
}

}  // namespace

bool RecordXegtaoTrace(const XegtaoTraceInfo& info) {
  XegtaoGameLayout game_layout = {};
  const char* reason = "";
  const auto state = FindXegtaoDevice(
      info.command_buffer, info.game_pipeline_layout, &game_layout, &reason);
  if (state == nullptr) {
    TraceXegtaoOnce("trace refused before recording: ", reason);
    return false;
  }
  XegtaoTraceRecordInfo record_info = {
      .depth_width = info.depth_width,
      .depth_height = info.depth_height,
      .ao_width = info.ao_width,
      .ao_height = info.ao_height,
      .constants = info.constants,
  };
  // AO Temporal Filter (Dec 2 2026 evening, Off by default): the game's camera step for the screen-space methods
  // (RTAO, method 3 in research builds, has its own).
  if (xegtao::g_history.load(std::memory_order_relaxed) && xegtao::g_method.load(std::memory_order_relaxed) != 3) {
    record_info.camera_step_valid = AoCameraStep(info, &record_info.camera_step);
    LogAoHistoryCheck();
  }
  const bool recorded = state->xegtao_runtime.RecordTrace(
      FromOpaque<VkCommandBuffer>(info.command_buffer), game_layout, record_info);
  if (!recorded) TraceXegtaoOnce("trace refused: ", state->xegtao_runtime.LastError());
  // Put the game's compute bindings back (see RestoreGameComputeBindings).
  if (recorded
      && !RestoreGameComputeBindings(
          state->next_cmd_bind_descriptor_sets, FromOpaque<VkCommandBuffer>(info.command_buffer))) {
    TraceXegtaoOnce("trace: ", "the game's compute bindings could not be restored afterwards");
  }
  return recorded;
}

bool RecordXegtaoResolve(const XegtaoResolveInfo& info) {
  XegtaoGameLayout game_layout = {};
  const char* reason = "";
  const auto state = FindXegtaoDevice(
      info.command_buffer, info.game_pipeline_layout, &game_layout, &reason);
  if (state == nullptr) {
    TraceXegtaoOnce("resolve refused before recording: ", reason);
    return false;
  }
  const bool recorded = state->xegtao_runtime.RecordResolve(
      FromOpaque<VkCommandBuffer>(info.command_buffer), game_layout, info.ao_width,
      info.ao_height);
  if (!recorded) TraceXegtaoOnce("resolve refused: ", state->xegtao_runtime.LastError());
  // Put the game's compute bindings back (see RestoreGameComputeBindings).
  if (recorded
      && !RestoreGameComputeBindings(
          state->next_cmd_bind_descriptor_sets, FromOpaque<VkCommandBuffer>(info.command_buffer))) {
    TraceXegtaoOnce("resolve: ", "the game's compute bindings could not be restored afterwards");
  }
  return recorded;
}

bool InsertComputeWriteBarrier(std::uint64_t command_buffer) {
  if (command_buffer == 0u) return false;
  const auto vk_command_buffer =
      FromOpaque<VkCommandBuffer>(command_buffer);
  const auto state = FindDeviceSharedFast(vk_command_buffer);
  if (state == nullptr
      || state->destroying.load(std::memory_order_acquire)
      || state->next_cmd_pipeline_barrier == nullptr) {
    return false;
  }
  const VkMemoryBarrier barrier = {
      VK_STRUCTURE_TYPE_MEMORY_BARRIER,
      nullptr,
      VK_ACCESS_SHADER_WRITE_BIT,
      VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
  };
  state->next_cmd_pipeline_barrier(
      vk_command_buffer,
      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
      0u,
      1u,
      &barrier,
      0u,
      nullptr,
      0u,
      nullptr);
  return true;
}

DetroitDlssResultCode DETROIT_DLSS_CALL GetApi(
    std::uint32_t requested_version, DetroitDlssApiV2* api) {
  if (api == nullptr || api->struct_size < sizeof(*api)
      || requested_version != DETROIT_DLSS_ABI_VERSION
      || !executable_verified.load(std::memory_order_acquire)) {
    return DETROIT_DLSS_RESULT_ERROR;
  }
  const auto struct_size = api->struct_size;
  *api = {};
  api->struct_size = struct_size;
  api->abi_version = DETROIT_DLSS_ABI_VERSION;
  api->get_context = &BridgeGetContext;
  api->get_temporal_constants = &BridgeGetTemporalConstants;
  api->get_temporal_snapshot = &BridgeGetTemporalSnapshot;
  api->query_mode = &BridgeQueryMode;
  api->configure = &BridgeConfigure;
  api->evaluate = &BridgeEvaluate;
  api->shutdown = &BridgeShutdown;
  return DETROIT_DLSS_RESULT_SUCCESS;
}

}  // namespace renodx::games::detroitbecomehuman::dlss::embedded
