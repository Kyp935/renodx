// fg_streamline.cpp part: multi frame generation (MFG) and MFG Unlocker (Dec 13 2026). Included inside
// fg_streamline.cpp's anonymous namespace, after vulkan_lookups.inl; not a standalone header.
//
// DLSS-G can put more than one generated frame between two rendered frames (DLSSGOptions::numFramesToGenerate,
// up to DLSSGState::numFramesToGenerateMax). NVIDIA allows that only on RTX 50: an RTX 40 reports a maximum of 1.
// MFG Unlocker (https://github.com/dashdogy/MFG-Unlocker, MIT, by dashdogy) lifts that limit on RTX 40 / 30 / 20 by
// patching NVIDIA's DLSS-G files in memory. DGI does not copy its code: the player downloads MFGUnlocker.dll, puts it
// in the game folder, and switches [renodx-preset1] MfgUnlocker on; DGI then loads it right before Streamline's
// interposer, so its hooks see slInit, sl.dlss_g.dll and nvngx_dlssg.dll load. Its own menu (Backspace) defaults to
// "Follow game", so the multiplier DGI asks for (FrameGenerationMultiplier) is the one used.
//
// Off by default: FrameGenerationMultiplier 2x asks for one generated frame (the old behaviour) and MfgUnlocker 0 loads
// nothing. With FrameGeneration not NVIDIA none of this runs (PrepareDevice never runs).

// The player's multiplier: frames on screen per rendered frame, 2 .. 6 (SetWantedMultiplier).
std::atomic<std::uint32_t> g_wanted_multiplier{2u};
// Set when the player changes it: a count DLSS-G refused may be tried again.
std::atomic<bool> g_multiplier_changed{false};
// DLSSGState::numFramesToGenerateMax, read after every present (AfterPresent); 0 = not read yet.
std::atomic<std::uint32_t> g_max_generated{0u};

constexpr std::uint32_t kMaxMultiplier = 6u;  // Streamline 2.14: up to 5 generated frames (6x)

// Generated frames per rendered frame to ask DLSS-G for: the player's choice, within what DLSS-G reports.
std::uint32_t GeneratedFramesWanted() {
  const std::uint32_t wanted = std::clamp(g_wanted_multiplier.load(std::memory_order_acquire), 2u, kMaxMultiplier) - 1u;
  const std::uint32_t most = g_max_generated.load(std::memory_order_acquire);
  return std::clamp(wanted, 1u, std::max(most, 1u));
}

// ---- MFG Unlocker ----------------------------------------------------------------------

constexpr wchar_t kMfgUnlockerFile[] = L"MFGUnlocker.dll";
// MFG Unlocker's public export (single_module.cpp); present under every file name it is given.
constexpr char kMfgUnlockerExport[] = "MfgUnlockSingleModuleQuery";
// The names its install guide offers (docs/install.md): a copy the player installed that way is already loaded.
constexpr const wchar_t* kMfgUnlockerProxyNames[] = {
    L"version.dll",     L"dinput8.dll",     L"winmm.dll",       L"d3d9.dll",          L"d3d10.dll",
    L"d3d11.dll",       L"d3d12.dll",       L"dxgi.dll",        L"dsound.dll",        L"wininet.dll",
    L"winhttp.dll",     L"binkw64.dll",     L"bink2w64.dll",    L"xinput1_1.dll",     L"xinput1_2.dll",
    L"xinput1_3.dll",   L"xinput1_4.dll",   L"xinput9_1_0.dll", L"xinputuap.dll",     L"MFGUnlocker.dll"};

std::atomic<bool> g_mfg_unlocker_loaded{false};

bool MfgUnlockerWanted() {
  float value = 0.f;
  (void)reshade::get_config_value(nullptr, "renodx-preset1", "MfgUnlocker", value);
  return value >= 0.5f;
}

// A module already in the process that is MFG Unlocker (by its export), or nullptr.
HMODULE FindLoadedMfgUnlocker(const wchar_t** name) {
  for (const wchar_t* candidate : kMfgUnlockerProxyNames) {
    const HMODULE module = GetModuleHandleW(candidate);
    if (module != nullptr && GetProcAddress(module, kMfgUnlockerExport) != nullptr) {
      *name = candidate;
      return module;
    }
  }
  return nullptr;
}

// Its DllMain runs here: a crash in it must not take the game down.
HMODULE GuardedLoadLibrary(const wchar_t* path, DWORD* error, DWORD* fault) {
  __try {
    const HMODULE module = LoadLibraryExW(path, nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
    if (module == nullptr) *error = GetLastError();
    return module;
  } __except (EXCEPTION_EXECUTE_HANDLER) {
    *fault = GetExceptionCode();
    return nullptr;
  }
}

// Before Streamline's interposer is loaded (PrepareDevice). Never stops DLSS-G: without the unlocker DLSS-G runs at
// what the GPU allows.
void LoadMfgUnlocker(const std::filesystem::path& folder) {
  const wchar_t* loaded_name = nullptr;
  if (FindLoadedMfgUnlocker(&loaded_name) != nullptr) {
    // Installed by its own guide (a proxy name the game loads): it is already running; loading a second copy would
    // only be suppressed by its own process claim.
    g_mfg_unlocker_loaded.store(true, std::memory_order_release);
    LogInfo(std::format(
        "MFG Unlocker is already loaded (as {}); DGI does not load it again.", Narrow(loaded_name)));
    return;
  }
  if (!MfgUnlockerWanted()) return;
  const std::filesystem::path path = folder / kMfgUnlockerFile;
  std::error_code error_code;
  if (!std::filesystem::is_regular_file(path, error_code)) {
    LogWarning(std::format(
        "MFG Unlocker is switched on, but {} is not in the game folder ({}). Download it from "
        "github.com/dashdogy/MFG-Unlocker (Releases) and put it there. DLSS-G runs with what this GPU allows.",
        Narrow(kMfgUnlockerFile), Narrow(folder.wstring())));
    return;
  }
  const auto start = std::chrono::steady_clock::now();
  DWORD error = 0u;
  DWORD fault = 0u;
  const HMODULE module = GuardedLoadLibrary(path.c_str(), &error, &fault);
  const auto ms =
      std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count();
  if (module == nullptr) {
    LogError(std::format(
        "MFG Unlocker could not be loaded ({}). DLSS-G runs with what this GPU allows.",
        fault != 0u ? std::format("it crashed while starting, exception 0x{:08X}", fault)
                    : std::format("Windows error {}", error)));
    return;
  }
  if (GetProcAddress(module, kMfgUnlockerExport) == nullptr) {
    LogWarning(std::format(
        "{} was loaded but is not MFG Unlocker (no {} export); it stays loaded, DLSS-G runs with what this GPU "
        "allows.",
        Narrow(kMfgUnlockerFile), kMfgUnlockerExport));
    return;
  }
  g_mfg_unlocker_loaded.store(true, std::memory_order_release);
  LogInfo(std::format(
      "MFG Unlocker loaded from the game folder before Streamline ({} ms). Its menu is on Backspace; keep its MFG mode "
      "on \"Follow game\" so DGI's Frame Generation Multiplier is used. Its log: RTXMFG-*.log in the game folder.",
      ms));
}
