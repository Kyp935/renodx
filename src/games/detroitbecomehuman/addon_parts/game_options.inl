// Game options file, upscaler mode, resolution scale, ReShade capture and embedded hooks glue.
// Part of addon.cpp: included at its original place inside addon.cpp's anonymous namespace (rebuild
// Phase 2, Dec 11 2026: the code was moved unchanged, in the same order; not a standalone header).


std::filesystem::path GetModulePath(HMODULE module) {
  std::vector<wchar_t> path(1024u);
  for (;;) {
    const DWORD length = GetModuleFileNameW(
        module, path.data(), static_cast<DWORD>(path.size()));
    if (length == 0u) return {};
    if (length < path.size() - 1u) {
      return std::filesystem::path(std::wstring(path.data(), length));
    }
    path.resize(path.size() * 2u);
  }
}

std::string ReadConfigString(const char* section, const char* key) {
  std::size_t size = 0u;
  if (!reshade::get_config_value(nullptr, section, key, nullptr, &size) || size == 0u) {
    return {};
  }
  std::string value(size, '\0');
  if (!reshade::get_config_value(nullptr, section, key, value.data(), &size)) return {};
  value.resize(std::min(size, value.size()));
  while (!value.empty() && value.back() == '\0') value.pop_back();
  return value;
}

std::vector<std::string> ReadConfigArray(const char* section, const char* key) {
  std::size_t size = 0u;
  if (!reshade::get_config_value(nullptr, section, key, nullptr, &size) || size == 0u) {
    return {};
  }
  std::string raw(size, '\0');
  if (!reshade::get_config_value(nullptr, section, key, raw.data(), &size)) return {};
  std::vector<std::string> values;
  for (std::size_t offset = 0u; offset < raw.size();) {
    const std::size_t length = std::strlen(raw.c_str() + offset);
    if (length == 0u) break;
    values.emplace_back(raw.c_str() + offset, length);
    offset += length + 1u;
  }
  return values;
}

bool EnsureLoadFromDllMainEntry() {
  const auto filename = GetModulePath(addon_module).filename().string();
  if (filename.empty()) return false;
  auto values = ReadConfigArray("ADDON", "LoadFromDllMain");
  if (!embedded_dlss::MergeLoadFromDllMainEntry(&values, filename)) return true;
  std::string serialized;
  for (const auto& value : values) {
    serialized.append(value);
    serialized.push_back('\0');
  }
  reshade::set_config_value(
      nullptr, "ADDON", "LoadFromDllMain", serialized.data(), serialized.size());
  reshade::log::message(
      reshade::log::level::warning,
      "Detroit DLSS: added addon to ADDON.LoadFromDllMain; restart required.");
  return true;
}

#ifdef DETROIT_EFFECTS_ADDON
// Replaces the numeric value of one key in the game's GraphicOptions.JSON. The
// game reads that file at startup and rewrites it when its graphics options are
// saved, so callers re-apply their choice on every launch.
void SetGraphicsOptionNumber(const char* key_name, const char* value) {
  const auto path = GetModulePath(nullptr).parent_path() / L"GraphicOptions.JSON";
  const HANDLE input = CreateFileW(
      path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
      OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (input == INVALID_HANDLE_VALUE) {
    reshade::log::message(
        reshade::log::level::warning,
        "Detroit graphics options: GraphicOptions.JSON not found; nothing changed.");
    return;
  }
  LARGE_INTEGER size = {};
  std::string text;
  if (GetFileSizeEx(input, &size) != FALSE && size.QuadPart > 0
      && size.QuadPart < (1 << 20)) {
    text.resize(static_cast<std::size_t>(size.QuadPart));
    DWORD read = 0u;
    if (ReadFile(input, text.data(), static_cast<DWORD>(text.size()), &read, nullptr)
        == FALSE) {
      read = 0u;
    }
    text.resize(read);
  }
  CloseHandle(input);
  const std::string key = std::string("\"") + key_name + "\"";
  const auto key_position = text.find(key);
  if (key_position == std::string::npos) return;
  const auto colon = text.find(':', key_position + key.size());
  if (colon == std::string::npos) return;
  auto start = colon + 1u;
  while (start < text.size() && (text[start] == ' ' || text[start] == '\t')) ++start;
  auto end = start;
  while (end < text.size()
         && ((text[end] >= '0' && text[end] <= '9') || text[end] == '.'
             || text[end] == '-' || text[end] == '+' || text[end] == 'e'
             || text[end] == 'E')) {
    ++end;
  }
  if (end == start) return;
  if (text.compare(start, end - start, value) == 0) return;
  text.replace(start, end - start, value);
  // Written to a temporary file next to it, checked, then swapped in (Dec 2 2026 code review:
  // it was rewritten in place, so a failed write could leave the game's options cut off).
  std::filesystem::path temp_path = path;
  temp_path += L".dgi-tmp";
  const HANDLE output = CreateFileW(
      temp_path.c_str(), GENERIC_WRITE, 0u, nullptr, CREATE_ALWAYS,
      FILE_ATTRIBUTE_NORMAL, nullptr);
  if (output == INVALID_HANDLE_VALUE) {
    reshade::log::message(
        reshade::log::level::warning,
        "Detroit graphics options: could not write GraphicOptions.JSON.");
    return;
  }
  DWORD written = 0u;
  BOOL ok = WriteFile(
      output, text.data(), static_cast<DWORD>(text.size()), &written, nullptr);
  if (ok != FALSE && written != static_cast<DWORD>(text.size())) ok = FALSE;
  if (ok != FALSE) ok = FlushFileBuffers(output);
  CloseHandle(output);
  if (ok != FALSE) {
    ok = MoveFileExW(
        temp_path.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH);
  }
  if (ok == FALSE) DeleteFileW(temp_path.c_str());
  const std::string message = std::string("Detroit graphics options: ")
                              + (ok != FALSE ? "set " : "failed to set (the file is unchanged) ")
                              + key_name + " to " + value + ".";
  reshade::log::message(
      ok != FALSE ? reshade::log::level::info : reshade::log::level::warning,
      message.c_str());
}

void ApplyUncapFps() { SetGraphicsOptionNumber("FRAME_RATE_LIMIT", "4"); }

// Reads one numeric key of the game's GraphicOptions.JSON (Dec 3 2026: Texture Sharpness needs the render scale).
bool ReadGraphicsOptionNumber(const char* key_name, float* out) {
  const auto path = GetModulePath(nullptr).parent_path() / L"GraphicOptions.JSON";
  const HANDLE input = CreateFileW(
      path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
      OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (input == INVALID_HANDLE_VALUE) return false;
  LARGE_INTEGER size = {};
  std::string text;
  if (GetFileSizeEx(input, &size) != FALSE && size.QuadPart > 0 && size.QuadPart < (1 << 20)) {
    text.resize(static_cast<std::size_t>(size.QuadPart));
    DWORD read = 0u;
    if (ReadFile(input, text.data(), static_cast<DWORD>(text.size()), &read, nullptr) == FALSE) read = 0u;
    text.resize(read);
  }
  CloseHandle(input);
  const std::string key = std::string("\"") + key_name + "\"";
  const auto key_position = text.find(key);
  if (key_position == std::string::npos) return false;
  const auto colon = text.find(':', key_position + key.size());
  if (colon == std::string::npos) return false;
  const char* begin = text.c_str() + colon + 1u;
  char* end = nullptr;
  const float value = std::strtof(begin, &end);
  if (end == begin || !std::isfinite(value)) return false;
  *out = value;
  return true;
}

// Index 0 leaves the game's own setting alone. Values below 0.7 need the
// in-memory minimum patch (UnlockLowResolutionScale, defined further down).
// AMD FSR presets: Native AA, Quality (1.5x), Balanced (1.7x), Performance (2x),
// Ultra Performance (3x). Ultra Performance uses 0.334 so the render size stays
// at or above one third of the output.
constexpr const char* kResolutionScaleValues[] = {
    nullptr, "1.0", "0.667", "0.588", "0.5", "0.334"};
constexpr int kFirstLowResolutionScaleIndex = 2;

void UnlockLowResolutionScale();

void ApplyResolutionScaleOverride(int index) {
  constexpr int count = static_cast<int>(std::size(kResolutionScaleValues));
  if (index <= 0 || index >= count) return;
  if (index >= kFirstLowResolutionScaleIndex) UnlockLowResolutionScale();
  SetGraphicsOptionNumber("RESOLUTION_SCALING", kResolutionScaleValues[index]);
}
#endif

embedded_dlss::ExtensionCache ReadExtensionCache() {
  embedded_dlss::ExtensionCache cache;
#ifdef DETROIT_UPSCALER_FSR
  {
    // Pick the upscaler once per launch: DLSS needs an NVIDIA driver and
    // nvngx_dlss.dll next to the add-on; otherwise FSR is used.
    float choice = 0.f;  // 0 = Auto, 1 = FSR, 2 = DLSS
    (void)reshade::get_config_value(nullptr, "renodx-preset1", "UpscalerBackend", choice);
    std::array<wchar_t, MAX_PATH + 1u> system_directory = {};
    const UINT system_length = GetSystemDirectoryW(
        system_directory.data(), static_cast<UINT>(system_directory.size()));
    const bool nvidia_driver =
        system_length != 0u && system_length < system_directory.size()
        && std::filesystem::exists(
            std::filesystem::path(system_directory.data()) / L"nvapi64.dll");
    const bool ngx_present = std::filesystem::is_regular_file(
        GetModulePath(addon_module).parent_path() / L"nvngx_dlss.dll");
    const bool dlss_possible = nvidia_driver && ngx_present;
    const bool use_dlss = choice >= 1.5f ? dlss_possible : (choice < 0.5f && dlss_possible);
    renodx::games::detroitbecomehuman::dlss::fsr::SetActive(!use_dlss);
    reshade::log::message(
        reshade::log::level::info,
        use_dlss ? "Detroit upscaler: DLSS selected."
                 : (choice >= 1.5f
                        ? "Detroit upscaler: DLSS requested but unavailable (needs NVIDIA driver and nvngx_dlss.dll); using FSR."
                        : "Detroit upscaler: FSR selected."));
    if (!use_dlss) {
      // FSR needs no NGX-specific Vulkan extensions, so there is nothing to
      // probe. Hand the layer a valid empty cache so its early hooks attach on
      // any DetroitBecomeHuman.exe (Steam or Epic).
      cache.schema_version = embedded_dlss::kCacheSchemaVersion;
      cache.ready = true;
      cache.executable_sha256 = std::string(embedded_dlss::kSupportedExecutableSha256);
      return cache;
    }
  }
#endif
  int schema = 0;
  bool ready = false;
  (void)reshade::get_config_value(
      nullptr, "RENODX_DETROIT_DLSS", "BootstrapVersion", schema);
  (void)reshade::get_config_value(
      nullptr, "RENODX_DETROIT_DLSS", "BootstrapReady", ready);
  cache.schema_version = schema > 0 ? static_cast<std::uint32_t>(schema) : 0u;
  cache.ready = ready;
  cache.executable_sha256 =
      ReadConfigString("RENODX_DETROIT_DLSS", "ExecutableSha256");
  cache.instance_extensions =
      ReadConfigString("RENODX_DETROIT_DLSS", "InstanceExtensions");
  cache.device_extensions =
      ReadConfigString("RENODX_DETROIT_DLSS", "DeviceExtensions");
  return cache;
}

bool ReadStartupEmbeddedHookRequest() {
  float startup_dof_mode = 0.f;
  (void)reshade::get_config_value(
      nullptr, "renodx-preset1", "DepthOfFieldMode", startup_dof_mode);
  return embedded_dlss::NeedsEmbeddedBridge(
      DETROIT_DLSS_MODE_NATIVE,
      startup_dof_mode >= 2.5f);
}

void WriteExtensionCache(const embedded_dlss::ExtensionCache& cache) {
  reshade::set_config_value(
      nullptr, "RENODX_DETROIT_DLSS", "BootstrapReady", false);
  reshade::set_config_value(
      nullptr,
      "RENODX_DETROIT_DLSS",
      "BootstrapVersion",
      static_cast<int>(cache.schema_version));
  reshade::set_config_value(
      nullptr, "RENODX_DETROIT_DLSS", "ExecutableSha256", cache.executable_sha256.c_str());
  reshade::set_config_value(
      nullptr, "RENODX_DETROIT_DLSS", "InstanceExtensions", cache.instance_extensions.c_str());
  reshade::set_config_value(
      nullptr, "RENODX_DETROIT_DLSS", "DeviceExtensions", cache.device_extensions.c_str());
  reshade::set_config_value(
      nullptr, "RENODX_DETROIT_DLSS", "BootstrapReady", cache.ready);
}

struct ReShadeCaptureState {
  bool initialized = false;
  bool enabled = false;
  bool captured = false;
  bool automatic_postfix = true;
  DetroitDlssMode observed_mode = DETROIT_DLSS_MODE_NATIVE;
  std::uint64_t last_evaluation_serial = 0u;
  std::uint32_t stable_frames = 0u;
  std::uint32_t delay_seconds = RESHADE_CAPTURE_DEFAULT_DELAY_SECONDS;
  std::chrono::steady_clock::time_point stable_since;
  bool stable_since_valid = false;
  std::string postfix;
};

std::mutex reshade_capture_mutex;
ReShadeCaptureState reshade_capture;

void LogUltrawide(reshade::log::level level, const std::string& message) {
  reshade::log::message(level, ("Detroit ultrawide: " + message).c_str());
}

void LogReShadeCapture(reshade::log::level level, const std::string& message) {
  reshade::log::message(level, ("Detroit ReShade capture: " + message).c_str());
}

std::string GetDlssModePostfix(DetroitDlssMode mode) {
  switch (mode) {
    case DETROIT_DLSS_MODE_NATIVE:
      return "Native-TAA";
    case DETROIT_DLSS_MODE_DLAA:
      return "DLAA";
    default:
      return "Unknown-Mode";
  }
}

bool InitializeReShadeCaptureRequest() {
  std::scoped_lock lock(reshade_capture_mutex);
  if (reshade_capture.initialized) return reshade_capture.enabled;
  reshade_capture.initialized = true;

  std::array<char, 96u> value = {};
  const DWORD length = GetEnvironmentVariableA(
      RESHADE_CAPTURE_ENVIRONMENT,
      value.data(),
      static_cast<DWORD>(value.size()));
  if (length == 0u || length >= value.size()) return false;

  const std::string_view requested(value.data(), length);
  reshade_capture.enabled = true;
  reshade_capture.automatic_postfix = requested == "1" || requested == "auto";
  if (!reshade_capture.automatic_postfix) {
    reshade_capture.postfix.reserve(requested.size());
    for (const unsigned char character : requested) {
      const bool allowed = (character >= 'a' && character <= 'z')
                           || (character >= 'A' && character <= 'Z')
                           || (character >= '0' && character <= '9')
                           || character == '-' || character == '_';
      reshade_capture.postfix.push_back(allowed ? static_cast<char>(character)
                                                : '-');
    }
    if (reshade_capture.postfix.empty()) {
      reshade_capture.automatic_postfix = true;
    }
  }

  std::array<char, 16u> delay_value = {};
  const DWORD delay_length = GetEnvironmentVariableA(
      RESHADE_CAPTURE_DELAY_ENVIRONMENT,
      delay_value.data(),
      static_cast<DWORD>(delay_value.size()));
  if (delay_length != 0u && delay_length < delay_value.size()) {
    std::uint32_t requested_delay = 0u;
    const auto* begin = delay_value.data();
    const auto* end = begin + delay_length;
    const auto parse_result = std::from_chars(begin, end, requested_delay);
    if (parse_result.ec == std::errc{} && parse_result.ptr == end
        && requested_delay <= RESHADE_CAPTURE_MAX_DELAY_SECONDS) {
      reshade_capture.delay_seconds = requested_delay;
    } else {
      LogReShadeCapture(
          reshade::log::level::warning,
          std::format(
              "ignored invalid {} value '{}'; expected 0-{} seconds.",
              RESHADE_CAPTURE_DELAY_ENVIRONMENT,
              std::string_view(begin, delay_length),
              RESHADE_CAPTURE_MAX_DELAY_SECONDS));
    }
  }

  LogReShadeCapture(
      reshade::log::level::info,
      std::format(
          "one clean internal screenshot requested after {} stable frames and "
          "{} stable seconds.",
          RESHADE_CAPTURE_STABLE_FRAMES,
          reshade_capture.delay_seconds));
  temporal_capture::SetEvaluationSerialTracking(true);
  return true;
}


void StoreRuntimeFloat(volatile LONG* destination, float value) {
  const auto bits = std::bit_cast<std::uint32_t>(value);
  InterlockedExchange(destination, static_cast<LONG>(bits));
}

void RefreshUltrawideValues() {
  auto values = ultrawide::CalculateActiveValues(
      output_width.load(std::memory_order_relaxed),
      output_height.load(std::memory_order_relaxed),
      aspect_ratio_enabled.load(std::memory_order_relaxed)
          && !ultrawide_force_vanilla.load(std::memory_order_relaxed));
#ifdef DETROIT_TEST_TOOLS  // test build only (Dec 3 2026): Ultrawide menu crash hunt
  // TestUltrawideParts=1: only the 3D scene is widened (the UI keeps 16:9); 2: only the UI (Scaleform) is widened.
  int parts = 0;
  (void)reshade::get_config_value(nullptr, "renodx-preset1", "TestUltrawideParts", parts);
  if (parts == 1) values.ui_half_extent = ultrawide::kNativeUiHalfExtent;
  if (parts == 2) values.aspect_ratio = ultrawide::kVanillaAspect;
  if (parts != 0) {
    reshade::log::message(
        reshade::log::level::warning,
        std::format("Detroit ultrawide: TEST TestUltrawideParts={} (scene aspect {:.6f}, Scaleform half-extent {:.6f})",
                    parts, values.aspect_ratio, values.ui_half_extent)
            .c_str());
  }
#endif

  if (auto* runtime_data = ultrawide_runtime_data.load(std::memory_order_acquire);
      runtime_data != nullptr) {
    StoreRuntimeFloat(&runtime_data->aspect_ratio_bits, values.aspect_ratio);
    StoreRuntimeFloat(&runtime_data->ui_half_extent_bits, values.ui_half_extent);
  }
}

void ForceUltrawideRuntimeVanilla() {
  ultrawide_force_vanilla.store(true, std::memory_order_release);
  if (auto* runtime_data = ultrawide_runtime_data.load(std::memory_order_acquire);
      runtime_data != nullptr) {
    StoreRuntimeFloat(&runtime_data->aspect_ratio_bits, ultrawide::kVanillaAspect);
    StoreRuntimeFloat(
        &runtime_data->ui_half_extent_bits, ultrawide::kNativeUiHalfExtent);
  }
}

void ApplyAspectRatioMode(float selected_mode) {
  const bool enabled = selected_mode >= 0.5f;
  aspect_ratio_mode = enabled ? 1.f : 0.f;
  aspect_ratio_enabled.store(enabled, std::memory_order_relaxed);
  RefreshUltrawideValues();

  if (ultrawide_installed.load(std::memory_order_acquire)) {
    const auto width = output_width.load(std::memory_order_relaxed);
    const auto height = output_height.load(std::memory_order_relaxed);
    const auto values = ultrawide::CalculateActiveValues(
        width,
        height,
        enabled && !ultrawide_force_vanilla.load(std::memory_order_relaxed));
    LogUltrawide(
        reshade::log::level::info,
        std::format(
            "aspect mode changed: swapchain {}x{}, scene aspect {:.6f}, Scaleform half-extent {:.6f}, mode {}.",
            width,
            height,
            values.aspect_ratio,
            values.ui_half_extent,
            enabled ? "Auto" : "Vanilla 16:9"));
  }
}

void OnAspectRatioModeChanged() {
  ApplyAspectRatioMode(aspect_ratio_mode);
}

void RefreshEmbeddedCommandTracking() {
  const bool requested = embedded_dlss::NeedsRuntimeCommandTracking(
      temporal_capture::GetMode(), dof_mode >= 2.5f);
  embedded_dlss::SetRuntimeCommandTracking(
      requested && embedded_hooks_active.load(std::memory_order_acquire));
}

void ApplyDlssMode(float selected_mode) {
  auto next_mode =
      renodx::games::detroitbecomehuman::dlss_policy::ParsePersistedDlssMode(
          selected_mode);
  if (!embedded_dlss::kDlssRuntimeEnabled) {
    next_mode = DETROIT_DLSS_MODE_NATIVE;
  }
  dlss_mode = static_cast<float>(next_mode);
  temporal_capture::SetMode(next_mode);
  RefreshEmbeddedCommandTracking();
}

void OnDlssModeChanged() {
  ApplyDlssMode(dlss_mode);
}

ultrawide::PatchOperationResult AtomicWriteRipDisplacement(
    std::uint8_t* destination,
    std::int32_t expected,
    std::int32_t replacement,
    DWORD& original_protection) {
  constexpr std::uintptr_t kAtomicWordSize = sizeof(LONG64);
  const auto destination_address = reinterpret_cast<std::uintptr_t>(destination);
  const auto atomic_address = destination_address & ~(kAtomicWordSize - 1u);
  const auto displacement_offset = destination_address - atomic_address;
  if (displacement_offset + sizeof(std::int32_t) > kAtomicWordSize) {
    LogUltrawide(
        reshade::log::level::error,
        "RIP displacement crosses an atomic 64-bit word boundary.");
    return {};
  }

  auto* atomic_word = reinterpret_cast<volatile LONG64*>(atomic_address);
  DWORD old_protection = 0;
  if (VirtualProtect(
          reinterpret_cast<void*>(atomic_address),
          kAtomicWordSize,
          PAGE_EXECUTE_READWRITE,
          &old_protection)
      == FALSE) {
    LogUltrawide(
        reshade::log::level::error,
        std::format("VirtualProtect failed before write (error {}).", GetLastError()));
    return {};
  }
  if (original_protection == 0u) original_protection = old_protection;

  ultrawide::PatchOperationResult result;
  const LONG64 observed = InterlockedCompareExchange64(atomic_word, 0, 0);
  std::int32_t observed_displacement = 0;
  std::memcpy(
      &observed_displacement,
      reinterpret_cast<const std::uint8_t*>(&observed) + displacement_offset,
      sizeof(observed_displacement));

  switch (ultrawide::DecideDisplacementWrite(
      observed_displacement, expected, replacement)) {
    case ultrawide::DisplacementWriteAction::kAlreadyReplaced:
      result.bytes_written = true;
      break;
    case ultrawide::DisplacementWriteAction::kWriteReplacement: {
      LONG64 desired = observed;
      std::memcpy(
          reinterpret_cast<std::uint8_t*>(&desired) + displacement_offset,
          &replacement,
          sizeof(replacement));
      result.bytes_written =
          InterlockedCompareExchange64(atomic_word, desired, observed) == observed;
      if (result.bytes_written) {
        FlushInstructionCache(
            GetCurrentProcess(),
            reinterpret_cast<const void*>(atomic_address),
            kAtomicWordSize);
      } else {
        LogUltrawide(
            reshade::log::level::error,
            "RIP displacement changed concurrently; atomic patch was refused.");
      }
      break;
    }
    case ultrawide::DisplacementWriteAction::kRefuse:
      LogUltrawide(
          reshade::log::level::error,
          "RIP displacement no longer has the expected value; atomic patch was refused.");
      break;
  }

  const DWORD final_protection = original_protection;
  DWORD ignored_protection = 0;
  result.final_protection_restored = VirtualProtect(
                                         reinterpret_cast<void*>(atomic_address),
                                         kAtomicWordSize,
                                         final_protection,
                                         &ignored_protection)
                                     != FALSE;
  if (!result.final_protection_restored) {
    LogUltrawide(
        reshade::log::level::error,
        std::format("VirtualProtect failed while restoring protection (error {}).", GetLastError()));
  }
  return result;
}

#ifdef DETROIT_EFFECTS_ADDON
// Resolution scales below the game's own 70% minimum need the game's minimum
// changed before the game starts (it builds its setting limits before this
// add-on loads), so that is done on the exe itself by "Patch Detroit exe.cmd".
// This only checks whether the running exe carries that change and says so in
// the log; it never modifies the game.
void UnlockLowResolutionScale() {
  // Epic build and (Dec 13 2026) Steam Build 12158144: the same movss load (the launcher's exe patch already knew both;
  // Steam file offset 0x15BFD6 = RVA 0x15C9D6).
  struct BuildFacts {
    std::uint32_t timestamp, image_size;
    std::size_t load_rva;
    std::int32_t original_displacement, low_displacement;  // -> 0.7f / -> 0.1f
  };
  constexpr BuildFacts kBuilds[] = {
      {0x64DD157Eu, 0x0388F000u, 0x15D076u, 0x01D40DCE, 0x01777C02},  // Epic
      {0x64DD1BF3u, 0x038C1000u, 0x15C9D6u, 0x01D405D6, 0x01777222},  // Steam Build 12158144
  };
  constexpr std::array<std::uint8_t, 4> kLoadOpcode = {0xF3, 0x0F, 0x10, 0x05};

  static std::atomic_bool reported = false;
  if (reported.exchange(true, std::memory_order_acq_rel)) return;

  const auto* module_base =
      reinterpret_cast<const std::uint8_t*>(GetModuleHandleW(nullptr));
  if (module_base == nullptr) return;
  const auto* dos_header = reinterpret_cast<const IMAGE_DOS_HEADER*>(module_base);
  if (dos_header->e_magic != IMAGE_DOS_SIGNATURE) return;
  const auto* nt_headers = reinterpret_cast<const IMAGE_NT_HEADERS64*>(
      module_base + dos_header->e_lfanew);
  const BuildFacts* facts = nullptr;
  if (nt_headers->Signature == IMAGE_NT_SIGNATURE) {
    for (const auto& b : kBuilds) {
      if (nt_headers->FileHeader.TimeDateStamp == b.timestamp && nt_headers->OptionalHeader.SizeOfImage == b.image_size
          && std::memcmp(module_base + b.load_rva, kLoadOpcode.data(), kLoadOpcode.size()) == 0) {
        facts = &b;
      }
    }
  }
  if (facts == nullptr) {
    reshade::log::message(
        reshade::log::level::warning,
        "Detroit resolution scale: scales below 70% are only supported on the Epic build and Steam Build 12158144 of the game.");
    return;
  }
  const std::size_t kLoadRva = facts->load_rva;
  const std::int32_t kOriginalDisplacement = facts->original_displacement;
  const std::int32_t kLowDisplacement = facts->low_displacement;
  std::int32_t displacement = 0;
  std::memcpy(&displacement, module_base + kLoadRva + kLoadOpcode.size(), sizeof(displacement));
  if (displacement == kLowDisplacement) {
    reshade::log::message(
        reshade::log::level::info,
        "Detroit resolution scale: the exe's 70% minimum is already lowered; scales below 70% are available.");
  } else if (displacement == kOriginalDisplacement) {
    reshade::log::message(
        reshade::log::level::warning,
        "Detroit resolution scale: the game's exe still has its 70% minimum, so the game will use 70% instead. Run \"Patch Detroit exe.cmd\" once to allow lower scales.");
  }
}
#endif

struct MainModuleText {
  std::uint8_t* module_base;
  std::span<const std::uint8_t> text;
  const ultrawide::BuildSpec* build;
};

std::optional<MainModuleText> GetSupportedMainModuleText() {
  auto* module_base = reinterpret_cast<std::uint8_t*>(GetModuleHandleW(nullptr));
  if (module_base == nullptr) return std::nullopt;

  const auto* dos_header = reinterpret_cast<const IMAGE_DOS_HEADER*>(module_base);
  if (dos_header->e_magic != IMAGE_DOS_SIGNATURE) return std::nullopt;

  const auto* nt_headers = reinterpret_cast<const IMAGE_NT_HEADERS64*>(
      module_base + dos_header->e_lfanew);
  if (nt_headers->Signature != IMAGE_NT_SIGNATURE
      || nt_headers->FileHeader.Machine != IMAGE_FILE_MACHINE_AMD64
      || nt_headers->OptionalHeader.Magic != IMAGE_NT_OPTIONAL_HDR64_MAGIC) {
    return std::nullopt;
  }

  const ultrawide::BuildSpec* build = nullptr;
  for (const auto& candidate_build : ultrawide::kSupportedBuilds) {
    if (nt_headers->FileHeader.TimeDateStamp == candidate_build.timestamp
        && nt_headers->OptionalHeader.SizeOfImage == candidate_build.image_size) {
      build = &candidate_build;
      break;
    }
  }
  if (build == nullptr) {
    LogUltrawide(
        reshade::log::level::error,
        std::format(
            "unsupported DetroitBecomeHuman.exe (timestamp 0x{:08X}, image size 0x{:08X}).",
            nt_headers->FileHeader.TimeDateStamp,
            nt_headers->OptionalHeader.SizeOfImage));
    return std::nullopt;
  }

  const auto* section = IMAGE_FIRST_SECTION(nt_headers);
  for (std::uint16_t index = 0; index < nt_headers->FileHeader.NumberOfSections; ++index) {
    if (std::memcmp(section[index].Name, ".text", 5u) != 0) continue;
    return MainModuleText{
        .module_base = module_base,
        .text = std::span<const std::uint8_t>(
            module_base + section[index].VirtualAddress,
            section[index].Misc.VirtualSize),
        .build = build,
    };
  }
  return std::nullopt;
}

std::uint8_t* FindUniquePattern(
    const MainModuleText& module,
    std::span<const ultrawide::PatternByte> pattern,
    const char* label) {
  const auto matches = ultrawide::FindPatternMatches(module.text, pattern);
  if (matches.size() != 1u) {
    LogUltrawide(
        reshade::log::level::error,
        std::format("{} signature matched {} times; aspect fix was not installed.", label, matches.size()));
    return nullptr;
  }
  return const_cast<std::uint8_t*>(module.text.data()) + matches.front();
}

void* AllocateNearPatchData(
    const MainModuleText& module,
    std::uintptr_t aspect_next_instruction,
    std::uintptr_t ui_next_instruction) {
  SYSTEM_INFO system_info = {};
  GetSystemInfo(&system_info);
  const auto allocation_granularity =
      static_cast<std::uintptr_t>(system_info.dwAllocationGranularity);
  const auto page_size = static_cast<std::size_t>(system_info.dwPageSize);
  const auto align_up = [allocation_granularity](std::uintptr_t value) {
    return (value + allocation_granularity - 1u) & ~(allocation_granularity - 1u);
  };

  auto cursor = align_up(
      reinterpret_cast<std::uintptr_t>(module.module_base) + module.build->image_size);
  const auto upper_bound =
      reinterpret_cast<std::uintptr_t>(module.module_base) + 0x70000000u;

  while (cursor < upper_bound) {
    MEMORY_BASIC_INFORMATION memory_info = {};
    if (VirtualQuery(
            reinterpret_cast<const void*>(cursor),
            &memory_info,
            sizeof(memory_info))
        == 0u) {
      break;
    }

    const auto region_base = reinterpret_cast<std::uintptr_t>(memory_info.BaseAddress);
    const auto region_end = region_base + memory_info.RegionSize;
    if (memory_info.State == MEM_FREE) {
      const auto candidate = align_up(region_base);
      if (candidate + page_size <= region_end
          && ultrawide::CalculateRipDisplacement(
                 aspect_next_instruction, candidate)
                 .has_value()
          && ultrawide::CalculateRipDisplacement(
                 ui_next_instruction, candidate + sizeof(LONG))
                 .has_value()) {
        if (auto* allocation = VirtualAlloc(
                reinterpret_cast<void*>(candidate),
                page_size,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE);
            allocation != nullptr) {
          return allocation;
        }
      }
    }

    if (region_end <= cursor) break;
    cursor = region_end;
  }
  return nullptr;
}

