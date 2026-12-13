// fg_streamline.cpp part: logging, calls into NVIDIA's runtime, state. Included at its original place in fg_streamline.cpp (rebuild Phase 5,
// Dec 13 2026: moved unchanged, in the same order; not a standalone header).
// ---- Logging -------------------------------------------------------------------------

void Log(reshade::log::level level, std::string_view message) noexcept {
  try {
    const std::string text = std::string("Detroit FG: ") + std::string(message);
    reshade::log::message(level, text.c_str());
  } catch (...) {
    // Diagnostics must never change control flow.
  }
}
void LogInfo(std::string_view message) noexcept {
  Log(reshade::log::level::info, std::string("NVIDIA DLSS: ") + std::string(message));
}
void LogWarning(std::string_view message) noexcept {
  Log(reshade::log::level::warning, std::string("NVIDIA DLSS: ") + std::string(message));
}
void LogError(std::string_view message) noexcept {
  Log(reshade::log::level::error, std::string("NVIDIA DLSS: ") + std::string(message));
}

std::string Narrow(std::wstring_view text) {
  if (text.empty()) return {};
  const int size = WideCharToMultiByte(
      CP_UTF8, 0, text.data(), static_cast<int>(text.size()), nullptr, 0, nullptr, nullptr);
  if (size <= 0) return {};
  std::string result(static_cast<std::size_t>(size), '\0');
  (void)WideCharToMultiByte(
      CP_UTF8, 0, text.data(), static_cast<int>(text.size()), result.data(), size, nullptr, nullptr);
  return result;
}

// Streamline's own log, forwarded to ReShade.log (capped: Streamline can be chatty).
std::atomic<std::uint32_t> g_streamline_info_lines{0u};
std::atomic<std::uint32_t> g_streamline_problem_lines{0u};
constexpr std::uint32_t kMaxStreamlineInfoLines = 400u;
constexpr std::uint32_t kMaxStreamlineProblemLines = 400u;

void OnStreamlineLog(sl::LogType type, const char* message) {
  try {
    if (message == nullptr) return;
    std::string_view text(message);
    while (!text.empty() && (text.back() == '\n' || text.back() == '\r' || text.back() == ' ')) {
      text.remove_suffix(1u);
    }
    if (text.empty()) return;
    const bool info = type == sl::LogType::eInfo;
    // Streamline's information lines (hundreds per session) only in the test build (Dec 3 2026); its warnings and
    // errors are logged in every build.
    if (info && !kTestLogs) return;
    auto& counter = info ? g_streamline_info_lines : g_streamline_problem_lines;
    const std::uint32_t cap = info ? kMaxStreamlineInfoLines : kMaxStreamlineProblemLines;
    const std::uint32_t count = counter.fetch_add(1u, std::memory_order_relaxed);
    if (count > cap) return;
    if (count == cap) {
      Log(reshade::log::level::info,
          info ? "Streamline: (further information lines are not logged)"
               : "Streamline: (further warnings and errors are not logged)");
      return;
    }
    const auto level = type == sl::LogType::eError  ? reshade::log::level::error
                       : type == sl::LogType::eWarn ? reshade::log::level::warning
                                                    : reshade::log::level::info;
    Log(level, std::string("Streamline: ") + std::string(text));
  } catch (...) {
  }
}

#define DGI_SL_RESULT_NAME(name) \
  case sl::Result::name:         \
    return #name;

const char* ResultName(sl::Result result) {
  switch (result) {
    DGI_SL_RESULT_NAME(eOk)
    DGI_SL_RESULT_NAME(eErrorIO)
    DGI_SL_RESULT_NAME(eErrorDriverOutOfDate)
    DGI_SL_RESULT_NAME(eErrorOSOutOfDate)
    DGI_SL_RESULT_NAME(eErrorOSDisabledHWS)
    DGI_SL_RESULT_NAME(eErrorDeviceNotCreated)
    DGI_SL_RESULT_NAME(eErrorNoSupportedAdapterFound)
    DGI_SL_RESULT_NAME(eErrorAdapterNotSupported)
    DGI_SL_RESULT_NAME(eErrorNoPlugins)
    DGI_SL_RESULT_NAME(eErrorVulkanAPI)
    DGI_SL_RESULT_NAME(eErrorDXGIAPI)
    DGI_SL_RESULT_NAME(eErrorD3DAPI)
    DGI_SL_RESULT_NAME(eErrorNRDAPI)
    DGI_SL_RESULT_NAME(eErrorNVAPI)
    DGI_SL_RESULT_NAME(eErrorReflexAPI)
    DGI_SL_RESULT_NAME(eErrorNGXFailed)
    DGI_SL_RESULT_NAME(eErrorJSONParsing)
    DGI_SL_RESULT_NAME(eErrorMissingProxy)
    DGI_SL_RESULT_NAME(eErrorMissingResourceState)
    DGI_SL_RESULT_NAME(eErrorInvalidIntegration)
    DGI_SL_RESULT_NAME(eErrorMissingInputParameter)
    DGI_SL_RESULT_NAME(eErrorNotInitialized)
    DGI_SL_RESULT_NAME(eErrorComputeFailed)
    DGI_SL_RESULT_NAME(eErrorInitNotCalled)
    DGI_SL_RESULT_NAME(eErrorExceptionHandler)
    DGI_SL_RESULT_NAME(eErrorInvalidParameter)
    DGI_SL_RESULT_NAME(eErrorMissingConstants)
    DGI_SL_RESULT_NAME(eErrorDuplicatedConstants)
    DGI_SL_RESULT_NAME(eErrorMissingOrInvalidAPI)
    DGI_SL_RESULT_NAME(eErrorCommonConstantsMissing)
    DGI_SL_RESULT_NAME(eErrorUnsupportedInterface)
    DGI_SL_RESULT_NAME(eErrorFeatureMissing)
    DGI_SL_RESULT_NAME(eErrorFeatureNotSupported)
    DGI_SL_RESULT_NAME(eErrorFeatureMissingHooks)
    DGI_SL_RESULT_NAME(eErrorFeatureFailedToLoad)
    DGI_SL_RESULT_NAME(eErrorFeatureWrongPriority)
    DGI_SL_RESULT_NAME(eErrorFeatureMissingDependency)
    DGI_SL_RESULT_NAME(eErrorFeatureManagerInvalidState)
    DGI_SL_RESULT_NAME(eErrorInvalidState)
    DGI_SL_RESULT_NAME(eWarnOutOfVRAM)
  }
  return "unknown result";
}

#undef DGI_SL_RESULT_NAME

// ---- Calls into NVIDIA's runtime ---------------------------------------------------------
// Guarded: a crash inside Streamline turns NVIDIA frame generation off for the session
// instead of ending the game. No C++ objects with destructors live in these frames.

sl::Result GuardedInit(PFun_slInit* fn, const sl::Preferences& preferences, DWORD* fault) {
  __try {
    return fn(preferences, sl::kSDKVersion);
  } __except (EXCEPTION_EXECUTE_HANDLER) {
    *fault = GetExceptionCode();
    return sl::Result::eErrorExceptionHandler;
  }
}

sl::Result GuardedShutdown(PFun_slShutdown* fn, DWORD* fault) {
  __try {
    return fn();
  } __except (EXCEPTION_EXECUTE_HANDLER) {
    *fault = GetExceptionCode();
    return sl::Result::eErrorExceptionHandler;
  }
}

sl::Result GuardedIsSupported(
    PFun_slIsFeatureSupported* fn, sl::Feature feature, const sl::AdapterInfo& adapter, DWORD* fault) {
  __try {
    return fn(feature, adapter);
  } __except (EXCEPTION_EXECUTE_HANDLER) {
    *fault = GetExceptionCode();
    return sl::Result::eErrorExceptionHandler;
  }
}

sl::Result GuardedRequirements(
    PFun_slGetFeatureRequirements* fn, sl::Feature feature, sl::FeatureRequirements* requirements,
    DWORD* fault) {
  __try {
    return fn(feature, *requirements);
  } __except (EXCEPTION_EXECUTE_HANDLER) {
    *fault = GetExceptionCode();
    return sl::Result::eErrorExceptionHandler;
  }
}

sl::Result GuardedVersion(
    PFun_slGetFeatureVersion* fn, sl::Feature feature, sl::FeatureVersion* version, DWORD* fault) {
  __try {
    return fn(feature, *version);
  } __except (EXCEPTION_EXECUTE_HANDLER) {
    *fault = GetExceptionCode();
    return sl::Result::eErrorExceptionHandler;
  }
}

sl::Result GuardedSetVulkanInfo(PFun_slSetVulkanInfo* fn, const sl::VulkanInfo& info, DWORD* fault) {
  __try {
    return fn(info);
  } __except (EXCEPTION_EXECUTE_HANDLER) {
    *fault = GetExceptionCode();
    return sl::Result::eErrorExceptionHandler;
  }
}

sl::Result GuardedIsLoaded(PFun_slIsFeatureLoaded* fn, sl::Feature feature, bool* loaded, DWORD* fault) {
  __try {
    return fn(feature, *loaded);
  } __except (EXCEPTION_EXECUTE_HANDLER) {
    *fault = GetExceptionCode();
    return sl::Result::eErrorExceptionHandler;
  }
}

sl::Result GuardedFeatureFunction(
    PFun_slGetFeatureFunction* fn, sl::Feature feature, const char* name, void** function, DWORD* fault) {
  __try {
    return fn(feature, name, *function);
  } __except (EXCEPTION_EXECUTE_HANDLER) {
    *fault = GetExceptionCode();
    return sl::Result::eErrorExceptionHandler;
  }
}

std::string FaultText(DWORD fault) {
  return fault != 0u ? std::format(" (crashed inside Streamline, exception 0x{:08X})", fault) : std::string();
}

// ---- State ---------------------------------------------------------------------------------

std::atomic<bool> g_probed{false};
std::atomic<bool> g_initialized{false};  // slInit succeeded and slShutdown was not called yet
PFun_slShutdown* g_shutdown = nullptr;   // written before g_initialized is set
HMODULE g_interposer = nullptr;

std::mutex g_status_mutex;
std::string g_status;

void SetStatus(std::string text) {
  const std::lock_guard lock(g_status_mutex);
  g_status = std::move(text);
}

// A plain Authenticode check (Windows' own), for nvngx_dlssg.dll: it carries one
// signature, NVIDIA's, so Streamline's dual-signature check does not fit it. NVIDIA's NGX
// checks the file again when it loads it.
bool HasValidSignature(const std::filesystem::path& path) {
  using VerifyTrust = LONG(WINAPI*)(HWND, GUID*, LPVOID);
  static const VerifyTrust verify = [] {
    const HMODULE wintrust = LoadLibraryExW(L"wintrust.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    return wintrust != nullptr
               ? reinterpret_cast<VerifyTrust>(reinterpret_cast<void*>(GetProcAddress(wintrust, "WinVerifyTrust")))
               : nullptr;
  }();
  if (verify == nullptr) return false;
  WINTRUST_FILE_INFO file = {};
  file.cbStruct = sizeof(file);
  file.pcwszFilePath = path.c_str();
  WINTRUST_DATA data = {};
  data.cbStruct = sizeof(data);
  data.dwUIChoice = WTD_UI_NONE;
  data.fdwRevocationChecks = WTD_REVOKE_NONE;
  data.dwUnionChoice = WTD_CHOICE_FILE;
  data.pFile = &file;
  data.dwStateAction = WTD_STATEACTION_VERIFY;
  data.dwProvFlags = WTD_CACHE_ONLY_URL_RETRIEVAL;
  GUID action = WINTRUST_ACTION_GENERIC_VERIFY_V2;
  const LONG status = verify(nullptr, &action, &data);
  data.dwStateAction = WTD_STATEACTION_CLOSE;
  (void)verify(nullptr, &action, &data);
  return status == ERROR_SUCCESS;
}

