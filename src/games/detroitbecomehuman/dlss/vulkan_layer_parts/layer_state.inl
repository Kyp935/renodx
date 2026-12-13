// Layer state: instances, devices, images, mapped memory, per-thread command state.
// Part of vulkan_layer.cpp: included at its original place inside it (rebuild Phase 2, Dec 11 2026: the code
// was moved unchanged, in the same order; not a standalone header).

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
  // Dec 10 2026 review: the buffer's memory size (vkGetBufferMemoryRequirements at bind; 0 = unknown). Bounds reads
  // when the game mapped its memory whole (VK_WHOLE_SIZE), where the mapped extent is not known.
  VkDeviceSize size = 0u;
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
  PFN_vkGetBufferMemoryRequirements next_get_buffer_memory_requirements = nullptr;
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
#ifdef DETROIT_RT_POC
  // Bug skim (vulkan) item 8 (Dec 9 2026): and the game's compute pipeline (known only with RT reflections on).
  rt_poc::RebindGameComputePipeline(command_buffer);
#endif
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

