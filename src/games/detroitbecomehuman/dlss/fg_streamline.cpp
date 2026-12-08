/*
 * SPDX-License-Identifier: MIT
 *
 * NVIDIA DLSS Frame Generation through Streamline (see fg_streamline.hpp). Step 1: the
 * probe. Uses Streamline's headers (MIT, NVIDIA; dlss/sl/, licence in
 * dlss/sl/LICENSE-Streamline.txt).
 *
 * Lines in ReShade.log start with "Detroit FG: NVIDIA DLSS:" (ours) and
 * "Detroit FG: Streamline:" (Streamline's own log, forwarded).
 */

#define VK_NO_PROTOTYPES  // every Vulkan call here goes through the given proc-addr functions

// NVIDIA's signature check defines UNICODE before <windows.h> and defines its functions
// in the header, so it is included here only, and first.
#include "sl/sl_security.h"

#include "fg_streamline.hpp"

#include <Windows.h>

#include <vulkan/vulkan.h>
#include <vulkan/vulkan_win32.h>

#include "sl/sl.h"
#include "sl/sl_dlss_g.h"
#include "sl/sl_helpers_vk.h"
#include "sl/sl_reflex.h"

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
#include <mutex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../frame_limiter.hpp"
#include "fg_swapchain.hpp"  // VideoMemoryText, CheckVideoMemory (Dec 7 2026)
#include "test_tools.hpp"

namespace renodx::games::detroitbecomehuman::dlss::fg_streamline {
namespace {

// DGI's NGX identity, the same as the DLSS upscaler's (vulkan_layer.cpp).
constexpr char kProjectId[] = "910b88f3-e60e-4c9d-a959-9a46b3e7dcc3";
constexpr char kEngineVersion[] = "Build12158144";

// NVIDIA's files, expected in the game folder. The first five are Streamline's.
constexpr std::array<const wchar_t*, 6> kNvidiaFiles = {
    L"sl.interposer.dll", L"sl.common.dll", L"sl.dlss_g.dll",
    L"sl.reflex.dll",     L"sl.pcl.dll",    L"nvngx_dlssg.dll"};
constexpr std::size_t kStreamlineFileCount = 5u;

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

// ---- Streamline's Vulkan lookups -----------------------------------------------------------
// Streamline loads vulkan-1.dll and asks it for vkGetDeviceProcAddr; everything it calls
// on the device comes from there. That would enter the layer chain at the top (ReShade,
// then the add-on's own entries below it, which hand the game's swapchain to Streamline:
// a loop). So Streamline's GetProcAddress import is pointed here, in memory only, and its
// vkGetDeviceProcAddr is the layer below ReShade (fg_swapchain::StreamlineDeviceProcAddr).

HMODULE g_vulkan_loader = nullptr;
PFN_vkGetDeviceProcAddr g_routed_device_proc_addr = nullptr;  // set before the patch
std::atomic<std::uint32_t> g_routed_lookups{0u};

// Streamline's instance-level lookups stay on vulkan-1.dll (the application-level
// handles it is given need the loader), except the two window surface functions: the
// game's surface calls come to Streamline from the add-on's own hooks above ReShade
// (vulkan_layer.cpp), so Streamline must pass them on to ReShade's functions, not to the
// loader's (which would come back to those hooks).
PFN_vkGetInstanceProcAddr g_loader_get_instance_proc_addr = nullptr;
PFN_vkVoidFunction g_reshade_create_surface = nullptr;
PFN_vkVoidFunction g_reshade_destroy_surface = nullptr;
std::atomic<std::uint32_t> g_routed_instance_lookups{0u};

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL SlGetInstanceProcAddr(VkInstance instance, const char* name) {
  if (name == nullptr) return nullptr;
  if (std::strcmp(name, "vkGetInstanceProcAddr") == 0) {
    return reinterpret_cast<PFN_vkVoidFunction>(&SlGetInstanceProcAddr);
  }
  if (std::strcmp(name, "vkCreateWin32SurfaceKHR") == 0 && g_reshade_create_surface != nullptr) {
    g_routed_instance_lookups.fetch_add(1u, std::memory_order_relaxed);
    return g_reshade_create_surface;
  }
  if (std::strcmp(name, "vkDestroySurfaceKHR") == 0 && g_reshade_destroy_surface != nullptr) {
    g_routed_instance_lookups.fetch_add(1u, std::memory_order_relaxed);
    return g_reshade_destroy_surface;
  }
  return g_loader_get_instance_proc_addr != nullptr ? g_loader_get_instance_proc_addr(instance, name) : nullptr;
}

FARPROC WINAPI StreamlineGetProcAddress(HMODULE module, LPCSTR name) {
  if (module != nullptr && module == g_vulkan_loader && name != nullptr
      && (reinterpret_cast<std::uintptr_t>(name) >> 16u) != 0u) {
    if (g_routed_device_proc_addr != nullptr && std::strcmp(name, "vkGetDeviceProcAddr") == 0) {
      g_routed_lookups.fetch_add(1u, std::memory_order_relaxed);
      return reinterpret_cast<FARPROC>(reinterpret_cast<void*>(g_routed_device_proc_addr));
    }
    if (g_loader_get_instance_proc_addr != nullptr && std::strcmp(name, "vkGetInstanceProcAddr") == 0) {
      return reinterpret_cast<FARPROC>(reinterpret_cast<void*>(&SlGetInstanceProcAddr));
    }
  }
  return GetProcAddress(module, name);
}

// Points `module`'s GetProcAddress imports at StreamlineGetProcAddress. Returns how many.
std::uint32_t RouteGetProcAddress(HMODULE module) {
  if (module == nullptr) return 0u;
  auto* const base = reinterpret_cast<std::uint8_t*>(module);
  const auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
  if (dos->e_magic != IMAGE_DOS_SIGNATURE) return 0u;
  const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(base + dos->e_lfanew);
  if (nt->Signature != IMAGE_NT_SIGNATURE || nt->OptionalHeader.Magic != IMAGE_NT_OPTIONAL_HDR64_MAGIC) {
    return 0u;
  }
  const auto& directory = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_IMPORT];
  if (directory.VirtualAddress == 0u) return 0u;
  std::uint32_t patched = 0u;
  for (auto* descriptor = reinterpret_cast<IMAGE_IMPORT_DESCRIPTOR*>(base + directory.VirtualAddress);
       descriptor->Name != 0u;
       ++descriptor) {
    if (descriptor->OriginalFirstThunk == 0u) continue;  // names not available
    auto* names = reinterpret_cast<IMAGE_THUNK_DATA64*>(base + descriptor->OriginalFirstThunk);
    auto* addresses = reinterpret_cast<IMAGE_THUNK_DATA64*>(base + descriptor->FirstThunk);
    for (; names->u1.AddressOfData != 0u; ++names, ++addresses) {
      if (IMAGE_SNAP_BY_ORDINAL64(names->u1.Ordinal)) continue;
      const auto* by_name = reinterpret_cast<const IMAGE_IMPORT_BY_NAME*>(base + names->u1.AddressOfData);
      if (std::strcmp(reinterpret_cast<const char*>(by_name->Name), "GetProcAddress") != 0) continue;
      DWORD old_protection = 0u;
      if (VirtualProtect(&addresses->u1.Function, sizeof(addresses->u1.Function), PAGE_READWRITE, &old_protection)
          == FALSE) {
        continue;
      }
      addresses->u1.Function = reinterpret_cast<ULONGLONG>(&StreamlineGetProcAddress);
      (void)VirtualProtect(&addresses->u1.Function, sizeof(addresses->u1.Function), old_protection, &old_protection);
      ++patched;
    }
  }
  return patched;
}

std::filesystem::path GameFolder() {
  std::vector<wchar_t> buffer(1024u);
  const DWORD length = GetModuleFileNameW(nullptr, buffer.data(), static_cast<DWORD>(buffer.size()));
  if (length == 0u || length >= buffer.size() - 1u) return {};
  return std::filesystem::path(std::wstring(buffer.data(), length)).parent_path();
}

std::string JoinNames(const char* const* names, std::uint32_t count) {
  if (names == nullptr || count == 0u) return "none";
  std::string text;
  for (std::uint32_t i = 0u; i < count; ++i) {
    if (names[i] == nullptr) continue;
    if (!text.empty()) text += ", ";
    text += names[i];
  }
  return text.empty() ? std::string("none") : text;
}

std::string VersionText(const sl::Version& version) {
  return version ? version.toStr() : std::string("unknown");
}

std::string FlagsText(sl::FeatureRequirementFlags flags) {
  const auto bits = static_cast<std::uint32_t>(flags);
  const auto has = [bits](sl::FeatureRequirementFlags flag) {
    return (bits & static_cast<std::uint32_t>(flag)) != 0u;
  };
  return std::format(
      "Vulkan {}, D3D12 {}, needs hardware-accelerated GPU scheduling {}, needs VSync off {}",
      has(sl::FeatureRequirementFlags::eVulkanSupported) ? "yes" : "no",
      has(sl::FeatureRequirementFlags::eD3D12Supported) ? "yes" : "no",
      has(sl::FeatureRequirementFlags::eHardwareSchedulingRequired) ? "yes" : "no",
      has(sl::FeatureRequirementFlags::eVSyncOffRequired) ? "yes" : "no");
}

std::vector<std::string> SplitWords(const std::string* text) {
  std::vector<std::string> words;
  if (text == nullptr) return words;
  std::size_t start = 0u;
  while (start < text->size()) {
    const std::size_t end = text->find(' ', start);
    const std::size_t stop = end == std::string::npos ? text->size() : end;
    if (stop > start) words.emplace_back(text->substr(start, stop - start));
    start = stop + 1u;
  }
  return words;
}

bool Contains(const std::vector<std::string>& list, const char* name) {
  return name != nullptr && std::find(list.begin(), list.end(), std::string(name)) != list.end();
}

std::string QueueFlagsText(VkQueueFlags flags) {
  std::string text;
  const auto add = [&text](const char* name) {
    if (!text.empty()) text += "+";
    text += name;
  };
  if ((flags & VK_QUEUE_GRAPHICS_BIT) != 0u) add("graphics");
  if ((flags & VK_QUEUE_COMPUTE_BIT) != 0u) add("compute");
  if ((flags & VK_QUEUE_TRANSFER_BIT) != 0u) add("transfer");
  if ((flags & VK_QUEUE_VIDEO_DECODE_BIT_KHR) != 0u) add("video decode");
  if ((flags & VK_QUEUE_VIDEO_ENCODE_BIT_KHR) != 0u) add("video encode");
  if ((flags & VK_QUEUE_OPTICAL_FLOW_BIT_NV) != 0u) add("optical flow");
  return text.empty() ? std::string("none") : text;
}

// The GPU's name, driver and LUID (Streamline identifies the GPU by its LUID).
struct GpuInfo {
  bool luid_valid = false;
  std::array<std::uint8_t, VK_LUID_SIZE> luid = {};
  std::string name;
  std::uint32_t vendor = 0u;
  std::uint32_t driver_version = 0u;
};

GpuInfo ReadGpu(const ProbeContext& context) {
  GpuInfo gpu;
  auto get_properties2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
      context.get_instance_proc_addr(context.instance, "vkGetPhysicalDeviceProperties2"));
  if (get_properties2 == nullptr) {
    get_properties2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
        context.get_instance_proc_addr(context.instance, "vkGetPhysicalDeviceProperties2KHR"));
  }
  if (get_properties2 == nullptr) return gpu;
  VkPhysicalDeviceIDProperties id = {};
  id.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES;
  VkPhysicalDeviceProperties2 properties = {};
  properties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
  properties.pNext = &id;
  get_properties2(context.physical_device, &properties);
  gpu.name = properties.properties.deviceName;
  gpu.vendor = properties.properties.vendorID;
  gpu.driver_version = properties.properties.driverVersion;
  gpu.luid_valid = id.deviceLUIDValid != VK_FALSE;
  std::memcpy(gpu.luid.data(), id.deviceLUID, gpu.luid.size());
  return gpu;
}

std::string DriverText(const GpuInfo& gpu) {
  if (gpu.vendor == 0x10DEu) {  // NVIDIA's encoding: 10 bits major, 8 bits minor
    return std::format("{}.{:02}", gpu.driver_version >> 22u, (gpu.driver_version >> 14u) & 0xFFu);
  }
  return std::format("0x{:08X}", gpu.driver_version);
}

std::vector<std::string> SupportedDeviceExtensions(const ProbeContext& context) {
  std::vector<std::string> names;
  const auto enumerate = reinterpret_cast<PFN_vkEnumerateDeviceExtensionProperties>(
      context.get_instance_proc_addr(context.instance, "vkEnumerateDeviceExtensionProperties"));
  if (enumerate == nullptr) return names;
  std::uint32_t count = 0u;
  if (enumerate(context.physical_device, nullptr, &count, nullptr) != VK_SUCCESS || count == 0u) {
    return names;
  }
  std::vector<VkExtensionProperties> properties(count);
  if (enumerate(context.physical_device, nullptr, &count, properties.data()) < 0) return names;
  properties.resize(count);
  for (const auto& property : properties) names.emplace_back(property.extensionName);
  return names;
}

std::vector<std::string> RequestedDeviceExtensions(const VkDeviceCreateInfo* info) {
  std::vector<std::string> names;
  if (info == nullptr || info->ppEnabledExtensionNames == nullptr) return names;
  for (std::uint32_t i = 0u; i < info->enabledExtensionCount; ++i) {
    if (info->ppEnabledExtensionNames[i] != nullptr) names.emplace_back(info->ppEnabledExtensionNames[i]);
  }
  return names;
}

// "f0 graphics+compute+transfer: the game asks for 16 of 16; ..."
std::string QueueText(const ProbeContext& context) {
  const auto get_families = reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(
      context.get_instance_proc_addr(context.instance, "vkGetPhysicalDeviceQueueFamilyProperties"));
  if (get_families == nullptr) return "unknown";
  std::uint32_t count = 0u;
  get_families(context.physical_device, &count, nullptr);
  std::vector<VkQueueFamilyProperties> families(count);
  get_families(context.physical_device, &count, families.data());
  families.resize(count);
  std::vector<std::uint32_t> asked(families.size(), 0u);
  if (context.create_info != nullptr && context.create_info->pQueueCreateInfos != nullptr) {
    for (std::uint32_t i = 0u; i < context.create_info->queueCreateInfoCount; ++i) {
      const auto& info = context.create_info->pQueueCreateInfos[i];
      if (info.queueFamilyIndex < asked.size()) asked[info.queueFamilyIndex] += info.queueCount;
    }
  }
  std::string text;
  for (std::size_t family = 0u; family < families.size(); ++family) {
    if (!text.empty()) text += "; ";
    text += std::format(
        "f{} {}: the game asks for {} of {}",
        family,
        QueueFlagsText(families[family].queueFlags),
        asked[family],
        families[family].queueCount);
  }
  return text.empty() ? std::string("none") : text;
}

// What the overlay says for the support check's result.
std::string SupportStatus(sl::Result result) {
  switch (result) {
    case sl::Result::eOk:
      return "NVIDIA DLSS can run on this PC";
    case sl::Result::eErrorOSDisabledHWS:
      return "NVIDIA DLSS needs Hardware-accelerated GPU scheduling on (Windows Settings > "
             "System > Display > Graphics), then a PC restart";
    case sl::Result::eErrorDriverOutOfDate:
      return "NVIDIA DLSS needs a newer NVIDIA driver";
    case sl::Result::eErrorOSOutOfDate:
      return "NVIDIA DLSS needs a newer Windows (10 version 2004 or later)";
    case sl::Result::eErrorNoSupportedAdapterFound:
    case sl::Result::eErrorAdapterNotSupported:
      return "NVIDIA DLSS frame generation needs an RTX 40 or 50 series GPU";
    default:
      return std::format("NVIDIA DLSS is not available ({}; see ReShade.log)", ResultName(result));
  }
}

struct Api {
  PFun_slInit* init = nullptr;
  PFun_slShutdown* shutdown = nullptr;
  PFun_slIsFeatureSupported* is_supported = nullptr;
  PFun_slGetFeatureRequirements* requirements = nullptr;
  PFun_slGetFeatureVersion* version = nullptr;
  PFun_slSetVulkanInfo* set_vulkan_info = nullptr;
  PFun_slIsFeatureLoaded* is_loaded = nullptr;
  PFun_slGetFeatureFunction* feature_function = nullptr;
};
Api g_api;  // written in PrepareDevice, before the device exists

void AddExtension(std::vector<std::string>* list, const char* name) {
  if (name == nullptr || *name == '\0') return;
  if (std::find(list->begin(), list->end(), std::string(name)) == list->end()) list->emplace_back(name);
}

// Streamline's Vulkan 1.2 / 1.3 feature names that the add-on can switch on. Others are
// collected in `unhandled`.
void AddFeatureNames(const char* const* names, std::uint32_t count, DeviceNeeds* needs, std::string* unhandled) {
  if (names == nullptr) return;
  for (std::uint32_t i = 0u; i < count; ++i) {
    const char* name = names[i];
    if (name == nullptr) continue;
    const std::string_view feature(name);
    if (feature == "timelineSemaphore") {
      needs->timeline_semaphore = true;
    } else if (feature == "descriptorIndexing") {
      needs->descriptor_indexing = true;
    } else if (feature == "bufferDeviceAddress") {
      needs->buffer_device_address = true;
    } else if (feature == "synchronization2") {
      needs->synchronization2 = true;
    } else {
      if (!unhandled->empty()) *unhandled += ", ";
      *unhandled += name;
    }
  }
}

// Support, requirements and version of one feature, logged, and its needs added to
// `needs`. Returns the support result.
sl::Result ReportFeature(
    const Api& api,
    sl::Feature feature,
    const char* name,
    const sl::AdapterInfo& adapter,
    const std::vector<std::string>& requested_extensions,
    const std::vector<std::string>& supported_extensions,
    const std::vector<std::string>& instance_extensions,
    DeviceNeeds* needs,
    std::string* unhandled,
    std::string* unsupported_extensions) {
  DWORD fault = 0u;
  const sl::Result supported = GuardedIsSupported(api.is_supported, feature, adapter, &fault);
  LogInfo(std::format("{}: supported on this GPU: {}{}", name, ResultName(supported), FaultText(fault)));

  sl::FeatureRequirements requirements;
  fault = 0u;
  const sl::Result read = GuardedRequirements(api.requirements, feature, &requirements, &fault);
  if (read != sl::Result::eOk) {
    LogWarning(std::format("{}: requirements not available: {}{}", name, ResultName(read), FaultText(fault)));
  } else {
    LogInfo(std::format(
        "{}: {}; Windows {} (needs {}), driver {} (needs {}); queues it needs: graphics {}, "
        "compute {}, optical flow {}; viewports up to {}; CPU threads {}; resources to tag: {}",
        name,
        FlagsText(requirements.flags),
        VersionText(requirements.osVersionDetected),
        VersionText(requirements.osVersionRequired),
        VersionText(requirements.driverVersionDetected),
        VersionText(requirements.driverVersionRequired),
        requirements.vkNumGraphicsQueuesRequired,
        requirements.vkNumComputeQueuesRequired,
        requirements.vkNumOpticalFlowQueuesRequired,
        requirements.maxNumViewports,
        requirements.maxNumCPUThreads,
        requirements.numRequiredTags));
    // Device extensions against the game's request and the GPU.
    std::string device_text;
    for (std::uint32_t i = 0u; i < requirements.vkNumDeviceExtensions; ++i) {
      const char* extension =
          requirements.vkDeviceExtensions != nullptr ? requirements.vkDeviceExtensions[i] : nullptr;
      if (extension == nullptr) continue;
      if (!device_text.empty()) device_text += ", ";
      device_text += extension;
      device_text += Contains(requested_extensions, extension)   ? " (the game asks for it)"
                     : Contains(supported_extensions, extension) ? " (to add; the GPU has it)"
                                                                 : " (MISSING on this GPU)";
    }
    std::string instance_text;
    for (std::uint32_t i = 0u; i < requirements.vkNumInstanceExtensions; ++i) {
      const char* extension =
          requirements.vkInstanceExtensions != nullptr ? requirements.vkInstanceExtensions[i] : nullptr;
      if (extension == nullptr) continue;
      if (!instance_text.empty()) instance_text += ", ";
      instance_text += extension;
      if (!instance_extensions.empty()) {
        instance_text += Contains(instance_extensions, extension) ? " (the game's instance has it)"
                                                                  : " (NOT on the game's instance)";
      }
    }
    LogInfo(std::format(
        "{}: device extensions: {}; instance extensions: {}; Vulkan 1.2 features: {}; Vulkan 1.3 "
        "features: {}",
        name,
        device_text.empty() ? std::string("none") : device_text,
        instance_text.empty() ? std::string("none") : instance_text,
        JoinNames(requirements.vkFeatures12, requirements.vkNumFeatures12),
        JoinNames(requirements.vkFeatures13, requirements.vkNumFeatures13)));
    // What the device must get.
    for (std::uint32_t i = 0u; i < requirements.vkNumDeviceExtensions; ++i) {
      const char* extension =
          requirements.vkDeviceExtensions != nullptr ? requirements.vkDeviceExtensions[i] : nullptr;
      if (extension == nullptr) continue;
      if (!Contains(supported_extensions, extension)) {
        if (!unsupported_extensions->empty()) *unsupported_extensions += ", ";
        *unsupported_extensions += extension;
        continue;
      }
      AddExtension(&needs->device_extensions, extension);
      if (std::strcmp(extension, VK_NV_OPTICAL_FLOW_EXTENSION_NAME) == 0) needs->optical_flow = true;
    }
    AddFeatureNames(requirements.vkFeatures12, requirements.vkNumFeatures12, needs, unhandled);
    AddFeatureNames(requirements.vkFeatures13, requirements.vkNumFeatures13, needs, unhandled);
    needs->graphics_queues += requirements.vkNumGraphicsQueuesRequired;
    needs->compute_queues += requirements.vkNumComputeQueuesRequired;
    needs->optical_flow_queues += requirements.vkNumOpticalFlowQueuesRequired;
    if (requirements.vkNumOpticalFlowQueuesRequired > 0u) needs->optical_flow = true;
  }

  sl::FeatureVersion version;
  fault = 0u;
  if (GuardedVersion(api.version, feature, &version, &fault) == sl::Result::eOk) {
    LogInfo(std::format(
        "{}: Streamline plugin {}, NGX {}", name, VersionText(version.versionSL), VersionText(version.versionNGX)));
  }
  return supported;
}

}  // namespace

bool PrepareDevice(const ProbeContext& context, DeviceNeeds* needs) {
  *needs = {};
  if (g_probed.exchange(true, std::memory_order_acq_rel)) return false;
  if (context.instance == VK_NULL_HANDLE || context.physical_device == VK_NULL_HANDLE
      || context.get_instance_proc_addr == nullptr) {
    LogError("got no GPU to check; NVIDIA DLSS stays off.");
    SetStatus("NVIDIA DLSS: could not check this PC (see ReShade.log)");
    return false;
  }
  LogInfo(
      "chosen at startup ([renodx-preset1] FrameGeneration=2). Streamline is connected to the "
      "game's Vulkan device, and DLSS Frame Generation runs in gameplay (off in menus, pause and loading).");

  // NVIDIA's files, in the game folder.
  const std::filesystem::path folder = GameFolder();
  std::string missing;
  for (const wchar_t* name : kNvidiaFiles) {
    std::error_code error;
    if (!std::filesystem::is_regular_file(folder / name, error)) {
      if (!missing.empty()) missing += ", ";
      missing += Narrow(name);
    }
  }
  if (!missing.empty()) {
    LogError(std::format(
        "missing in the game folder ({}): {}. Copy them from bin\\x64 of NVIDIA's Streamline SDK "
        "(not the development folder). NVIDIA DLSS stays off.",
        Narrow(folder.wstring()),
        missing));
    SetStatus("NVIDIA DLSS: files missing in the game folder: " + missing);
    return false;
  }

  // NVIDIA's signatures (Streamline's check: signed, and also signed by NVIDIA).
  const auto signature_start = std::chrono::steady_clock::now();
  std::string signatures;
  bool interposer_signed = false;
  for (std::size_t i = 0u; i < kNvidiaFiles.size(); ++i) {
    const std::filesystem::path path = folder / kNvidiaFiles[i];
    const bool streamline = i < kStreamlineFileCount;
    const bool valid = streamline ? sl::security::verifyEmbeddedSignature(path.c_str())
                                  : HasValidSignature(path);
    if (i == 0u) interposer_signed = valid;
    if (!signatures.empty()) signatures += ", ";
    signatures += std::format("{} {}", Narrow(kNvidiaFiles[i]), valid ? "yes" : "NO");
  }
  const auto signature_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                std::chrono::steady_clock::now() - signature_start)
                                .count();
  LogInfo(std::format("signed by NVIDIA: {} (checked in {} ms)", signatures, signature_ms));
  if (!interposer_signed) {
    LogError("sl.interposer.dll is not correctly signed by NVIDIA, so it was not loaded. NVIDIA DLSS stays off.");
    SetStatus("NVIDIA DLSS: sl.interposer.dll is not signed by NVIDIA, so it was not loaded");
    return false;
  }

  // Streamline's interposer, then its API.
  const std::filesystem::path interposer_path = folder / kNvidiaFiles[0];
  g_interposer = LoadLibraryExW(interposer_path.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
  if (g_interposer == nullptr) {
    LogError(std::format("could not load sl.interposer.dll (Windows error {}). NVIDIA DLSS stays off.", GetLastError()));
    SetStatus("NVIDIA DLSS: sl.interposer.dll could not be loaded (see ReShade.log)");
    return false;
  }
  Api& api = g_api;
  api.init = reinterpret_cast<PFun_slInit*>(GetProcAddress(g_interposer, "slInit"));
  api.shutdown = reinterpret_cast<PFun_slShutdown*>(GetProcAddress(g_interposer, "slShutdown"));
  api.is_supported =
      reinterpret_cast<PFun_slIsFeatureSupported*>(GetProcAddress(g_interposer, "slIsFeatureSupported"));
  api.requirements = reinterpret_cast<PFun_slGetFeatureRequirements*>(
      GetProcAddress(g_interposer, "slGetFeatureRequirements"));
  api.version =
      reinterpret_cast<PFun_slGetFeatureVersion*>(GetProcAddress(g_interposer, "slGetFeatureVersion"));
  api.set_vulkan_info =
      reinterpret_cast<PFun_slSetVulkanInfo*>(GetProcAddress(g_interposer, "slSetVulkanInfo"));
  api.is_loaded = reinterpret_cast<PFun_slIsFeatureLoaded*>(GetProcAddress(g_interposer, "slIsFeatureLoaded"));
  api.feature_function =
      reinterpret_cast<PFun_slGetFeatureFunction*>(GetProcAddress(g_interposer, "slGetFeatureFunction"));
  if (api.init == nullptr || api.shutdown == nullptr || api.is_supported == nullptr
      || api.requirements == nullptr || api.version == nullptr || api.set_vulkan_info == nullptr
      || api.is_loaded == nullptr || api.feature_function == nullptr) {
    LogError("sl.interposer.dll lacks Streamline's functions (wrong file?). NVIDIA DLSS stays off.");
    SetStatus("NVIDIA DLSS: sl.interposer.dll is not the expected Streamline file");
    return false;
  }

  // Manual hooking: Streamline hooks nothing by itself; the add-on decides what goes
  // through it. No over-the-air downloads.
  const std::wstring plugin_folder = folder.wstring();
  const wchar_t* plugin_paths[] = {plugin_folder.c_str()};
  const sl::Feature features[] = {sl::kFeatureDLSS_G, sl::kFeatureReflex, sl::kFeaturePCL};
  sl::Preferences preferences;
  preferences.showConsole = false;
  preferences.logLevel = sl::LogLevel::eDefault;
  preferences.pathsToPlugins = plugin_paths;
  preferences.numPathsToPlugins = 1u;
  preferences.pathToLogsAndData = nullptr;
  preferences.logMessageCallback = &OnStreamlineLog;
  preferences.flags = sl::PreferenceFlags::eDisableCLStateTracking | sl::PreferenceFlags::eUseManualHooking
                      | sl::PreferenceFlags::eUseFrameBasedResourceTagging;
  preferences.featuresToLoad = features;
  preferences.numFeaturesToLoad = static_cast<std::uint32_t>(std::size(features));
  preferences.applicationId = 0u;
  preferences.engine = sl::EngineType::eCustom;
  preferences.engineVersion = kEngineVersion;
  preferences.projectId = kProjectId;
  preferences.renderAPI = sl::RenderAPI::eVulkan;

  const auto init_start = std::chrono::steady_clock::now();
  DWORD fault = 0u;
  const sl::Result init = GuardedInit(api.init, preferences, &fault);
  const auto init_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                           std::chrono::steady_clock::now() - init_start)
                           .count();
  LogInfo(std::format("Streamline started: {} ({} ms){}", ResultName(init), init_ms, FaultText(fault)));
  if (init != sl::Result::eOk) {
    SetStatus(std::format("NVIDIA DLSS: Streamline did not start ({}; see ReShade.log)", ResultName(init)));
    return false;
  }
  g_shutdown = api.shutdown;
  g_initialized.store(true, std::memory_order_release);

  // The GPU and the game's device request.
  const GpuInfo gpu = ReadGpu(context);
  LogInfo(std::format(
      "GPU {} (driver {}), LUID {}", gpu.name.empty() ? std::string("unknown") : gpu.name,
      DriverText(gpu), gpu.luid_valid ? "valid" : "not reported"));
  LogInfo("queue families: " + QueueText(context));
  const std::vector<std::string> requested = RequestedDeviceExtensions(context.create_info);
  const std::vector<std::string> supported = SupportedDeviceExtensions(context);
  const std::vector<std::string> instance_extensions = SplitWords(context.instance_extensions);
  LogInfo(std::format(
      "the game's device request: {} extensions ({} available on the GPU); its instance: {} "
      "extensions",
      requested.size(),
      supported.size(),
      instance_extensions.empty() ? std::string("unknown") : std::to_string(instance_extensions.size())));

  sl::AdapterInfo adapter;
  std::array<std::uint8_t, VK_LUID_SIZE> luid = gpu.luid;
  if (gpu.luid_valid) {
    adapter.deviceLUID = luid.data();
    adapter.deviceLUIDSizeInBytes = static_cast<std::uint32_t>(luid.size());
  }
  std::string unhandled;
  std::string unsupported;
  const sl::Result frame_generation = ReportFeature(
      api, sl::kFeatureDLSS_G, "DLSS Frame Generation", adapter, requested, supported, instance_extensions,
      needs, &unhandled, &unsupported);
  const sl::Result reflex = ReportFeature(
      api, sl::kFeatureReflex, "Reflex", adapter, requested, supported, instance_extensions, needs, &unhandled,
      &unsupported);
  (void)ReportFeature(
      api, sl::kFeaturePCL, "PC Latency", adapter, requested, supported, instance_extensions, needs, &unhandled,
      &unsupported);

  // Streamline's own baseline (what its vkCreateDevice adds for every integration):
  // timeline semaphores, descriptor indexing, buffer device address, push descriptors,
  // and synchronization2 when optical flow runs natively.
  needs->timeline_semaphore = true;
  needs->descriptor_indexing = true;
  needs->buffer_device_address = true;
  AddExtension(&needs->device_extensions, VK_KHR_TIMELINE_SEMAPHORE_EXTENSION_NAME);
  AddExtension(&needs->device_extensions, VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME);
  if (needs->optical_flow) needs->synchronization2 = true;

  std::string refusal;
  if (frame_generation != sl::Result::eOk) {
    refusal = SupportStatus(frame_generation);
  } else if (reflex != sl::Result::eOk) {
    refusal = std::format("NVIDIA DLSS needs NVIDIA Reflex, which is not available here ({})", ResultName(reflex));
  } else if (!unsupported.empty()) {
    refusal = "NVIDIA DLSS needs device extensions this GPU lacks: " + unsupported;
  } else if (!unhandled.empty()) {
    refusal = "NVIDIA DLSS needs Vulkan features the mod cannot switch on yet: " + unhandled;
  } else if (context.instance_api_version < VK_API_VERSION_1_3) {
    refusal = "NVIDIA DLSS needs the game's Vulkan instance at version 1.3, and it could not be raised";
  }
  if (!refusal.empty()) {
    LogWarning(refusal + "; NVIDIA DLSS stays off.");
    SetStatus(refusal);
    *needs = {};
    return false;
  }
  needs->attach = true;
  std::string extensions;
  for (const auto& extension : needs->device_extensions) {
    if (!extensions.empty()) extensions += ", ";
    extensions += extension;
  }
  LogInfo(std::format(
      "the device gets: extensions {}; features: timeline semaphores, descriptor indexing, buffer device "
      "address{}{}; queues: graphics {}, compute {}, optical flow {}.",
      extensions,
      needs->synchronization2 ? ", synchronization2" : "",
      needs->optical_flow ? ", optical flow" : "",
      needs->graphics_queues,
      needs->compute_queues,
      needs->optical_flow_queues));
  SetStatus("NVIDIA DLSS: connecting to the game's device");
  return true;
}

// The device is handed over at the game's first swapchain, not inside vkCreateDevice:
// until vkCreateDevice has returned to the game, the Vulkan loader has not finished its
// own setup of the device, and NVIDIA's NGX (started by Streamline) looks up every
// device function through the loader, getting none (it then crashed inside Streamline).
// Streamline's own vkCreateDevice also hands the device over only after it was created.
namespace {

std::mutex g_attach_mutex;
AttachInfo g_attach = {};
bool g_attach_pending = false;

// After the device is connected: Streamline's swapchain and surface entries (its
// interposer's exports), written before g_connected is set.
std::atomic<bool> g_connected{false};
SwapchainFunctions g_swapchain_functions = {};
PfnCreateWin32Surface g_streamline_create_surface = nullptr;
PfnDestroySurface g_streamline_destroy_surface = nullptr;

// Per-frame functions (step 4), written before g_connected is set. The feature ones come
// from slGetFeatureFunction (the headers' inline helpers would need sl.interposer.lib).
struct FrameApi {
  PFun_slGetNewFrameToken* new_frame_token = nullptr;
  PFun_slSetConstants* set_constants = nullptr;
  PFun_slSetTagForFrame* set_tag_for_frame = nullptr;
  PFun_slDLSSGSetOptions* dlssg_set_options = nullptr;
  PFun_slDLSSGGetState* dlssg_get_state = nullptr;
  PFun_slReflexSetOptions* reflex_set_options = nullptr;
  PFun_slReflexSleep* reflex_sleep = nullptr;
  PFun_slPCLSetMarker* pcl_set_marker = nullptr;
};
FrameApi g_frame_api;

// Surfaces made through Streamline (it knows their window).
std::mutex g_surface_mutex;
std::vector<VkSurfaceKHR> g_streamline_surfaces;
thread_local bool g_in_surface_call = false;  // Streamline calling back into the hooks
std::atomic<std::uintptr_t> g_window{0u};     // the game's window (its last surface's)

void RememberWindow(const void* create_info) {
  const auto* info = static_cast<const VkWin32SurfaceCreateInfoKHR*>(create_info);
  if (info != nullptr && info->sType == VK_STRUCTURE_TYPE_WIN32_SURFACE_CREATE_INFO_KHR && info->hwnd != nullptr) {
    g_window.store(reinterpret_cast<std::uintptr_t>(info->hwnd), std::memory_order_release);
  }
}

void ConnectLocked(const AttachInfo& info);

}  // namespace

void AttachDevice(const AttachInfo& info) {
  if (!g_initialized.load(std::memory_order_acquire) || g_api.set_vulkan_info == nullptr) return;
  {
    const std::lock_guard lock(g_attach_mutex);
    g_attach = info;
    g_attach_pending = true;
  }
  LogInfo("the device is handed to Streamline at the game's first swapchain (after the Vulkan loader has set it up).");
  SetStatus("NVIDIA DLSS: waiting for the game's first swapchain");
}

void ConnectDevice() {
  const std::lock_guard lock(g_attach_mutex);
  if (!g_attach_pending) return;
  g_attach_pending = false;
  ConnectLocked(g_attach);
}

namespace {

void ConnectLocked(const AttachInfo& info) {
  if (!g_initialized.load(std::memory_order_acquire)) return;
  if (info.device == VK_NULL_HANDLE || info.app_physical_device == VK_NULL_HANDLE
      || info.get_device_proc_addr == nullptr) {
    LogError(std::format(
        "could not hand the device to Streamline (device {}, GPU handle {}, routed functions {}); NVIDIA DLSS stays off.",
        info.device != VK_NULL_HANDLE ? "ok" : "missing",
        info.app_physical_device != VK_NULL_HANDLE ? "ok" : "missing",
        info.get_device_proc_addr != nullptr ? "ok" : "missing"));
    SetStatus("NVIDIA DLSS: could not connect to the game's device (see ReShade.log)");
    return;
  }

  // Streamline's vulkan-1.dll lookups, routed below ReShade (see above).
  g_vulkan_loader = GetModuleHandleW(L"vulkan-1.dll");
  g_routed_device_proc_addr = info.get_device_proc_addr;
  g_loader_get_instance_proc_addr =
      g_vulkan_loader != nullptr
          ? reinterpret_cast<PFN_vkGetInstanceProcAddr>(
                reinterpret_cast<void*>(GetProcAddress(g_vulkan_loader, "vkGetInstanceProcAddr")))
          : nullptr;
  g_reshade_create_surface = info.reshade_create_surface;
  g_reshade_destroy_surface = info.reshade_destroy_surface;
  std::string routes;
  for (std::size_t i = 0u; i < kStreamlineFileCount; ++i) {
    const HMODULE module = i == 0u ? g_interposer : GetModuleHandleW(kNvidiaFiles[i]);
    if (module == nullptr) continue;
    const std::uint32_t patched = RouteGetProcAddress(module);
    if (!routes.empty()) routes += ", ";
    routes += std::format("{} {}", Narrow(kNvidiaFiles[i]), patched);
  }
  LogInfo(std::format(
      "Streamline's GetProcAddress imports pointed at the add-on (in memory only): {}.", routes));

  sl::VulkanInfo vulkan;
  vulkan.device = info.device;
  vulkan.instance = info.instance;
  vulkan.physicalDevice = info.app_physical_device;
  vulkan.graphicsQueueFamily = info.graphics_family;
  vulkan.graphicsQueueIndex = info.graphics_index;
  vulkan.graphicsQueueCreateFlags = info.graphics_flags;
  vulkan.computeQueueFamily = info.compute_family;
  vulkan.computeQueueIndex = info.compute_index;
  vulkan.computeQueueCreateFlags = info.compute_flags;
  vulkan.opticalFlowQueueFamily = info.optical_flow_family;
  vulkan.opticalFlowQueueIndex = info.optical_flow_index;
  vulkan.opticalFlowQueueCreateFlags = info.optical_flow_flags;
  vulkan.useNativeOpticalFlowMode = info.native_optical_flow;

  const auto start = std::chrono::steady_clock::now();
  DWORD fault = 0u;
  const sl::Result result = GuardedSetVulkanInfo(g_api.set_vulkan_info, vulkan, &fault);
  const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                              std::chrono::steady_clock::now() - start)
                              .count();
  LogInfo(std::format(
      "device handed to Streamline: {} ({} ms){}; queues graphics f{}i{}, compute f{}i{}+, optical flow f{}i{} "
      "({}); Streamline asked for vkGetDeviceProcAddr through the add-on {} time(s).",
      ResultName(result),
      elapsed_ms,
      FaultText(fault),
      info.graphics_family,
      info.graphics_index,
      info.compute_family,
      info.compute_index,
      info.optical_flow_family,
      info.optical_flow_index,
      info.native_optical_flow ? "native" : "interop",
      g_routed_lookups.load(std::memory_order_relaxed)));
  if (result != sl::Result::eOk) {
    SetStatus(std::format("NVIDIA DLSS: Streamline refused the game's device ({}; see ReShade.log)", ResultName(result)));
    return;
  }

  // What is ready now that the device is set.
  std::string loaded_text;
  for (const auto& [feature, name] : {std::pair{sl::kFeatureDLSS_G, "DLSS Frame Generation"},
                                      std::pair{sl::kFeatureReflex, "Reflex"},
                                      std::pair{sl::kFeaturePCL, "PC Latency"}}) {
    bool loaded = false;
    fault = 0u;
    const sl::Result read = GuardedIsLoaded(g_api.is_loaded, feature, &loaded, &fault);
    if (!loaded_text.empty()) loaded_text += ", ";
    loaded_text += std::format(
        "{} {}", name, read == sl::Result::eOk ? (loaded ? "loaded" : "not loaded") : ResultName(read));
  }
  void* get_state = nullptr;
  fault = 0u;
  const sl::Result function =
      GuardedFeatureFunction(g_api.feature_function, sl::kFeatureDLSS_G, "slDLSSGGetState", &get_state, &fault);
  sl::FeatureVersion version;
  fault = 0u;
  const bool have_version =
      GuardedVersion(g_api.version, sl::kFeatureDLSS_G, &version, &fault) == sl::Result::eOk;
  LogInfo(std::format(
      "after attaching: {}; DLSS-G functions {}; NGX {}.",
      loaded_text,
      function == sl::Result::eOk && get_state != nullptr ? "available" : ResultName(function),
      have_version ? VersionText(version.versionNGX) : std::string("unknown")));

  // Streamline's swapchain and surface entries, for the game's next surfaces and its
  // HDR swapchain.
  const auto entry = [](const char* name) { return reinterpret_cast<void*>(GetProcAddress(g_interposer, name)); };
  g_swapchain_functions.create = reinterpret_cast<PFN_vkCreateSwapchainKHR>(entry("vkCreateSwapchainKHR"));
  g_swapchain_functions.destroy = reinterpret_cast<PFN_vkDestroySwapchainKHR>(entry("vkDestroySwapchainKHR"));
  g_swapchain_functions.get_images = reinterpret_cast<PFN_vkGetSwapchainImagesKHR>(entry("vkGetSwapchainImagesKHR"));
  g_swapchain_functions.acquire = reinterpret_cast<PFN_vkAcquireNextImageKHR>(entry("vkAcquireNextImageKHR"));
  g_swapchain_functions.present = reinterpret_cast<PFN_vkQueuePresentKHR>(entry("vkQueuePresentKHR"));
  g_swapchain_functions.device_wait_idle = reinterpret_cast<PFN_vkDeviceWaitIdle>(entry("vkDeviceWaitIdle"));
  g_streamline_create_surface = reinterpret_cast<PfnCreateWin32Surface>(entry("vkCreateWin32SurfaceKHR"));
  g_streamline_destroy_surface = reinterpret_cast<PfnDestroySurface>(entry("vkDestroySurfaceKHR"));
  const bool complete = g_swapchain_functions.create != nullptr && g_swapchain_functions.destroy != nullptr
                        && g_swapchain_functions.get_images != nullptr && g_swapchain_functions.acquire != nullptr
                        && g_swapchain_functions.present != nullptr
                        && g_swapchain_functions.device_wait_idle != nullptr
                        && g_streamline_create_surface != nullptr && g_streamline_destroy_surface != nullptr
                        && g_reshade_create_surface != nullptr && g_reshade_destroy_surface != nullptr;
  if (!complete) {
    LogError(std::format(
        "Streamline's swapchain or surface functions are missing (ReShade's surface functions {}); the game's "
        "swapchains stay normal.",
        g_reshade_create_surface != nullptr && g_reshade_destroy_surface != nullptr ? "found" : "missing"));
    SetStatus("NVIDIA DLSS: connected, but Streamline's swapchain functions are missing (see ReShade.log)");
    return;
  }

  // Per-frame functions: frame tokens, constants and tags (the interposer's exports),
  // then DLSS-G, Reflex and PC Latency (each plugin's, through slGetFeatureFunction).
  g_frame_api.new_frame_token = reinterpret_cast<PFun_slGetNewFrameToken*>(entry("slGetNewFrameToken"));
  g_frame_api.set_constants = reinterpret_cast<PFun_slSetConstants*>(entry("slSetConstants"));
  g_frame_api.set_tag_for_frame = reinterpret_cast<PFun_slSetTagForFrame*>(entry("slSetTagForFrame"));
  const auto feature_function = [](sl::Feature feature, const char* name) {
    void* function = nullptr;
    DWORD feature_fault = 0u;
    const sl::Result read = GuardedFeatureFunction(g_api.feature_function, feature, name, &function, &feature_fault);
    if (read != sl::Result::eOk || function == nullptr) {
      LogWarning(std::format("{} is not available: {}{}", name, ResultName(read), FaultText(feature_fault)));
      return static_cast<void*>(nullptr);
    }
    return function;
  };
  g_frame_api.dlssg_set_options =
      reinterpret_cast<PFun_slDLSSGSetOptions*>(feature_function(sl::kFeatureDLSS_G, "slDLSSGSetOptions"));
  g_frame_api.dlssg_get_state =
      reinterpret_cast<PFun_slDLSSGGetState*>(feature_function(sl::kFeatureDLSS_G, "slDLSSGGetState"));
  g_frame_api.reflex_set_options =
      reinterpret_cast<PFun_slReflexSetOptions*>(feature_function(sl::kFeatureReflex, "slReflexSetOptions"));
  g_frame_api.reflex_sleep = reinterpret_cast<PFun_slReflexSleep*>(feature_function(sl::kFeatureReflex, "slReflexSleep"));
  g_frame_api.pcl_set_marker = reinterpret_cast<PFun_slPCLSetMarker*>(feature_function(sl::kFeaturePCL, "slPCLSetMarker"));
  LogInfo(std::format(
      "per-frame functions: frame tokens {}, constants {}, tags {}, DLSS-G options {} / state {}, Reflex options {} / "
      "sleep {}, PC Latency markers {}.",
      g_frame_api.new_frame_token != nullptr ? "yes" : "NO",
      g_frame_api.set_constants != nullptr ? "yes" : "NO",
      g_frame_api.set_tag_for_frame != nullptr ? "yes" : "NO",
      g_frame_api.dlssg_set_options != nullptr ? "yes" : "NO",
      g_frame_api.dlssg_get_state != nullptr ? "yes" : "NO",
      g_frame_api.reflex_set_options != nullptr ? "yes" : "NO",
      g_frame_api.reflex_sleep != nullptr ? "yes" : "NO",
      g_frame_api.pcl_set_marker != nullptr ? "yes" : "NO"));
  g_connected.store(true, std::memory_order_release);
  LogInfo(
      "connected. From now on the game's window surfaces are made through Streamline, and its HDR swapchain "
      "goes through Streamline's; DLSS Frame Generation switches on in gameplay.");
  SetStatus("NVIDIA DLSS is connected; it starts in gameplay");
}

}  // namespace

void CancelDevice(const std::string& reason) {
  LogWarning(reason + "; NVIDIA DLSS stays off.");
  SetStatus("NVIDIA DLSS: " + reason);
}

VkResult CreateWin32Surface(
    VkInstance instance,
    const void* create_info,
    const VkAllocationCallbacks* allocator,
    VkSurfaceKHR* surface,
    PfnCreateWin32Surface reshade_function) {
  if (!g_in_surface_call) RememberWindow(create_info);
  if (g_in_surface_call || !g_connected.load(std::memory_order_acquire) || g_streamline_create_surface == nullptr) {
    return reshade_function != nullptr ? reshade_function(instance, create_info, allocator, surface)
                                       : VK_ERROR_INITIALIZATION_FAILED;
  }
  g_in_surface_call = true;
  const VkResult result = g_streamline_create_surface(instance, create_info, allocator, surface);
  g_in_surface_call = false;
  if (result == VK_SUCCESS && surface != nullptr && *surface != VK_NULL_HANDLE) {
    std::size_t count = 0u;
    {
      const std::lock_guard lock(g_surface_mutex);
      g_streamline_surfaces.push_back(*surface);
      count = g_streamline_surfaces.size();
    }
    static std::atomic<std::uint32_t> logged{0u};
    if (logged.fetch_add(1u, std::memory_order_relaxed) < 4u) {
      LogInfo(std::format(
          "window surface 0x{:X} made through Streamline, which records its window ({} such surface(s) alive).",
          reinterpret_cast<std::uintptr_t>(*surface),
          count));
    }
  } else if (result != VK_SUCCESS) {
    LogWarning(std::format("Streamline could not make a window surface (result {}).", static_cast<int>(result)));
  }
  return result;
}

void DestroySurface(
    VkInstance instance, VkSurfaceKHR surface, const VkAllocationCallbacks* allocator, PfnDestroySurface reshade_function) {
  bool known = false;
  if (surface != VK_NULL_HANDLE) {
    const std::lock_guard lock(g_surface_mutex);
    const auto found = std::find(g_streamline_surfaces.begin(), g_streamline_surfaces.end(), surface);
    if (found != g_streamline_surfaces.end()) {
      g_streamline_surfaces.erase(found);
      known = true;
    }
  }
  if (known && !g_in_surface_call && g_streamline_destroy_surface != nullptr) {
    g_in_surface_call = true;
    g_streamline_destroy_surface(instance, surface, allocator);
    g_in_surface_call = false;
    return;
  }
  if (reshade_function != nullptr) reshade_function(instance, surface, allocator);
}

bool IsStreamlineSurface(VkSurfaceKHR surface) {
  if (surface == VK_NULL_HANDLE || !g_connected.load(std::memory_order_acquire)) return false;
  const std::lock_guard lock(g_surface_mutex);
  return std::find(g_streamline_surfaces.begin(), g_streamline_surfaces.end(), surface) != g_streamline_surfaces.end();
}

bool GetSwapchainFunctions(SwapchainFunctions* out) {
  if (!g_connected.load(std::memory_order_acquire)) return false;
  if (out != nullptr) *out = g_swapchain_functions;
  return true;
}

// ---- Per frame (step 4) --------------------------------------------------------------------
namespace {

sl::Result GuardedNewFrameToken(
    PFun_slGetNewFrameToken* fn, sl::FrameToken** token, const std::uint32_t* index, DWORD* fault) {
  __try {
    return fn(*token, index);
  } __except (EXCEPTION_EXECUTE_HANDLER) {
    *fault = GetExceptionCode();
    return sl::Result::eErrorExceptionHandler;
  }
}

sl::Result GuardedSetConstants(
    PFun_slSetConstants* fn, const sl::Constants& constants, const sl::FrameToken& token,
    const sl::ViewportHandle& viewport, DWORD* fault) {
  __try {
    return fn(constants, token, viewport);
  } __except (EXCEPTION_EXECUTE_HANDLER) {
    *fault = GetExceptionCode();
    return sl::Result::eErrorExceptionHandler;
  }
}

sl::Result GuardedSetTags(
    PFun_slSetTagForFrame* fn, const sl::FrameToken& token, const sl::ViewportHandle& viewport,
    const sl::ResourceTag* tags, std::uint32_t count, sl::CommandBuffer* command_buffer, DWORD* fault) {
  __try {
    return fn(token, viewport, tags, count, command_buffer);
  } __except (EXCEPTION_EXECUTE_HANDLER) {
    *fault = GetExceptionCode();
    return sl::Result::eErrorExceptionHandler;
  }
}

sl::Result GuardedReflexSetOptions(PFun_slReflexSetOptions* fn, const sl::ReflexOptions& options, DWORD* fault) {
  __try {
    return fn(options);
  } __except (EXCEPTION_EXECUTE_HANDLER) {
    *fault = GetExceptionCode();
    return sl::Result::eErrorExceptionHandler;
  }
}

sl::Result GuardedReflexSleep(PFun_slReflexSleep* fn, const sl::FrameToken& token, DWORD* fault) {
  __try {
    return fn(token);
  } __except (EXCEPTION_EXECUTE_HANDLER) {
    *fault = GetExceptionCode();
    return sl::Result::eErrorExceptionHandler;
  }
}

sl::Result GuardedMarker(PFun_slPCLSetMarker* fn, sl::PCLMarker marker, const sl::FrameToken& token, DWORD* fault) {
  __try {
    return fn(marker, token);
  } __except (EXCEPTION_EXECUTE_HANDLER) {
    *fault = GetExceptionCode();
    return sl::Result::eErrorExceptionHandler;
  }
}

sl::Result GuardedDLSSGGetState(
    PFun_slDLSSGGetState* fn, const sl::ViewportHandle& viewport, sl::DLSSGState* state, DWORD* fault) {
  __try {
    return fn(viewport, *state, nullptr);
  } __except (EXCEPTION_EXECUTE_HANDLER) {
    *fault = GetExceptionCode();
    return sl::Result::eErrorExceptionHandler;
  }
}

// Failures: a crash inside Streamline, or 10 errors in a row, stop the per-frame calls for
// the session (the game keeps running; frame generation stays off).
std::atomic<bool> g_reflex_set{false};
std::atomic<bool> g_frame_failed{false};
std::atomic<std::uint32_t> g_errors_in_row{0u};
std::atomic<std::uint32_t> g_errors_logged{0u};
std::atomic<std::uint32_t> g_errors_window{0u};

// Notes a per-frame call's result. False when it failed.
bool NoteResult(const char* call, std::uint64_t id, sl::Result result, DWORD fault) {
  if (result == sl::Result::eOk) {
    g_errors_in_row.store(0u, std::memory_order_relaxed);
    return true;
  }
  g_errors_window.fetch_add(1u, std::memory_order_relaxed);
  const std::uint32_t in_row = g_errors_in_row.fetch_add(1u, std::memory_order_relaxed) + 1u;
  if (g_errors_logged.fetch_add(1u, std::memory_order_relaxed) < 20u) {
    LogWarning(std::format(
        "{} for frame {}: {}{}; {}.", call, id, ResultName(result), FaultText(fault), fg_swapchain::VideoMemoryText()));
  }
  if ((fault != 0u || in_row >= 10u) && !g_frame_failed.exchange(true, std::memory_order_acq_rel)) {
    LogError(std::format(
        "{}; the per-frame calls to Streamline stop for this session (frame generation stays off); {}.",
        fault != 0u ? "Streamline crashed in a per-frame call" : "10 Streamline errors in a row",
        fg_swapchain::VideoMemoryText()));
    SetStatus("NVIDIA DLSS: stopped after Streamline errors (see ReShade.log)");
  }
  return false;
}

// The frame token for frame `id` (Streamline keeps a few; get it right before each use).
const sl::FrameToken* Token(std::uint64_t id, const char* call) {
  if (g_frame_api.new_frame_token == nullptr) return nullptr;
  sl::FrameToken* token = nullptr;
  const std::uint32_t index = static_cast<std::uint32_t>(id);
  DWORD fault = 0u;
  const sl::Result result = GuardedNewFrameToken(g_frame_api.new_frame_token, &token, &index, &fault);
  if (!NoteResult(call, id, result, fault) || token == nullptr) return nullptr;
  return token;
}

sl::float4x4 Matrix(const std::array<float, 16>& rows) {
  sl::float4x4 matrix;
  for (std::uint32_t r = 0u; r < 4u; ++r) {
    matrix.setRow(r, sl::float4(rows[r * 4u], rows[r * 4u + 1u], rows[r * 4u + 2u], rows[r * 4u + 3u]));
  }
  return matrix;
}

const std::array<float, 16> kIdentity = {1.f, 0.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 0.f, 1.f};

// ---- The game's camera (step 4d) ------------------------------------------------------------
// Detroit's matrices are column-major for column vectors (GLSL). Byte for byte that is
// Streamline's row-major matrix for row vectors: the same transform, so they are copied as is.
// Products are worked out in double, in Detroit's order.
using Matrix4d = std::array<double, 16>;

Matrix4d ToDouble(const std::array<float, 16>& matrix) {
  Matrix4d result = {};
  for (std::size_t i = 0u; i < 16u; ++i) result[i] = static_cast<double>(matrix[i]);
  return result;
}

// Column-major: a * b.
Matrix4d Multiply(const Matrix4d& a, const Matrix4d& b) {
  Matrix4d result = {};
  for (std::size_t c = 0u; c < 4u; ++c) {
    for (std::size_t r = 0u; r < 4u; ++r) {
      double sum = 0.0;
      for (std::size_t k = 0u; k < 4u; ++k) sum += a[k * 4u + r] * b[c * 4u + k];
      result[c * 4u + r] = sum;
    }
  }
  return result;
}

// A general 4x4 inverse (cofactors). False when singular or not finite.
bool Invert(const Matrix4d& m, Matrix4d* out) {
  Matrix4d inv = {};
  inv[0] = m[5] * m[10] * m[15] - m[5] * m[11] * m[14] - m[9] * m[6] * m[15] + m[9] * m[7] * m[14]
           + m[13] * m[6] * m[11] - m[13] * m[7] * m[10];
  inv[4] = -m[4] * m[10] * m[15] + m[4] * m[11] * m[14] + m[8] * m[6] * m[15] - m[8] * m[7] * m[14]
           - m[12] * m[6] * m[11] + m[12] * m[7] * m[10];
  inv[8] = m[4] * m[9] * m[15] - m[4] * m[11] * m[13] - m[8] * m[5] * m[15] + m[8] * m[7] * m[13]
           + m[12] * m[5] * m[11] - m[12] * m[7] * m[9];
  inv[12] = -m[4] * m[9] * m[14] + m[4] * m[10] * m[13] + m[8] * m[5] * m[14] - m[8] * m[6] * m[13]
            - m[12] * m[5] * m[10] + m[12] * m[6] * m[9];
  inv[1] = -m[1] * m[10] * m[15] + m[1] * m[11] * m[14] + m[9] * m[2] * m[15] - m[9] * m[3] * m[14]
           - m[13] * m[2] * m[11] + m[13] * m[3] * m[10];
  inv[5] = m[0] * m[10] * m[15] - m[0] * m[11] * m[14] - m[8] * m[2] * m[15] + m[8] * m[3] * m[14]
           + m[12] * m[2] * m[11] - m[12] * m[3] * m[10];
  inv[9] = -m[0] * m[9] * m[15] + m[0] * m[11] * m[13] + m[8] * m[1] * m[15] - m[8] * m[3] * m[13]
           - m[12] * m[1] * m[11] + m[12] * m[3] * m[9];
  inv[13] = m[0] * m[9] * m[14] - m[0] * m[10] * m[13] - m[8] * m[1] * m[14] + m[8] * m[2] * m[13]
            + m[12] * m[1] * m[10] - m[12] * m[2] * m[9];
  inv[2] = m[1] * m[6] * m[15] - m[1] * m[7] * m[14] - m[5] * m[2] * m[15] + m[5] * m[3] * m[14]
           + m[13] * m[2] * m[7] - m[13] * m[3] * m[6];
  inv[6] = -m[0] * m[6] * m[15] + m[0] * m[7] * m[14] + m[4] * m[2] * m[15] - m[4] * m[3] * m[14]
           - m[12] * m[2] * m[7] + m[12] * m[3] * m[6];
  inv[10] = m[0] * m[5] * m[15] - m[0] * m[7] * m[13] - m[4] * m[1] * m[15] + m[4] * m[3] * m[13]
            + m[12] * m[1] * m[7] - m[12] * m[3] * m[5];
  inv[14] = -m[0] * m[5] * m[14] + m[0] * m[6] * m[13] + m[4] * m[1] * m[14] - m[4] * m[2] * m[13]
            - m[12] * m[1] * m[6] + m[12] * m[2] * m[5];
  inv[3] = -m[1] * m[6] * m[11] + m[1] * m[7] * m[10] + m[5] * m[2] * m[11] - m[5] * m[3] * m[10]
           - m[9] * m[2] * m[7] + m[9] * m[3] * m[6];
  inv[7] = m[0] * m[6] * m[11] - m[0] * m[7] * m[10] - m[4] * m[2] * m[11] + m[4] * m[3] * m[10]
           + m[8] * m[2] * m[7] - m[8] * m[3] * m[6];
  inv[11] = -m[0] * m[5] * m[11] + m[0] * m[7] * m[9] + m[4] * m[1] * m[11] - m[4] * m[3] * m[9]
            - m[8] * m[1] * m[7] + m[8] * m[3] * m[5];
  inv[15] = m[0] * m[5] * m[10] - m[0] * m[6] * m[9] - m[4] * m[1] * m[10] + m[4] * m[2] * m[9]
            + m[8] * m[1] * m[6] - m[8] * m[2] * m[5];
  const double determinant = m[0] * inv[0] + m[1] * inv[4] + m[2] * inv[8] + m[3] * inv[12];
  if (!std::isfinite(determinant) || std::abs(determinant) < 1e-30) return false;
  for (std::size_t i = 0u; i < 16u; ++i) {
    inv[i] /= determinant;
    if (!std::isfinite(inv[i])) return false;
  }
  *out = inv;
  return true;
}

sl::float4x4 ToStreamline(const Matrix4d& matrix) {
  std::array<float, 16> rows = {};
  for (std::size_t i = 0u; i < 16u; ++i) rows[i] = static_cast<float>(matrix[i]);
  return Matrix(rows);
}

// The camera's motion from one frame to the next, from the game's matrices.
struct CameraMotion {
  bool valid = false;
  Matrix4d projection = {};
  Matrix4d inv_projection = {};
  Matrix4d clip_to_prev_clip = {};
  Matrix4d prev_clip_to_clip = {};
  std::array<double, 3> position = {};
  std::array<double, 3> right = {};
  std::array<double, 3> up = {};
  std::array<double, 3> forward = {};
  // Diagnostics: how far the camera moved and turned since the previous frame, and
  // max |clipToPrevClip * prevClipToClip - I|.
  double moved = 0.0;
  double turned_degrees = 0.0;
  double inverse_error = 0.0;
};

std::atomic<std::uint32_t> g_camera_rejected{0u};
std::atomic<std::uint32_t> g_camera_logged{0u};

// clipToPrevClip = previous projection * (previous view * inverse current view) * inverse
// current projection: Streamline's order (clipToView, viewToViewPrev, viewToClipPrev) for
// column vectors. The previous projection is taken camera-centred (previous view-projection
// * previous inverse view), as Streamline's matrix helpers do, so the world positions'
// large numbers cancel in double. Camera axes from the inverse view: right = column 0, up =
// column 1, forward = -column 2 (view space looks down -z), position = column 3.
CameraMotion ComputeCameraMotion(const CameraMatrices& matrices) {
  CameraMotion motion;
  if (!matrices.valid) return motion;
  const auto reject = [](const char* why) {
    if (g_camera_rejected.fetch_add(1u, std::memory_order_relaxed) < 3u) {
      LogWarning(std::format("camera matrices not used for a frame: {}; identity camera motion instead.", why));
    }
  };
  motion.projection = ToDouble(matrices.projection);
  if (!Invert(motion.projection, &motion.inv_projection)) {
    reject("the projection has no inverse");
    return motion;
  }
  const Matrix4d inv_view = ToDouble(matrices.inv_view);
  const Matrix4d prev_projection = Multiply(ToDouble(matrices.prev_view_proj), ToDouble(matrices.prev_inv_view));
  const Matrix4d view_to_prev_view = Multiply(ToDouble(matrices.prev_view), inv_view);
  motion.clip_to_prev_clip = Multiply(Multiply(prev_projection, view_to_prev_view), motion.inv_projection);
  if (!Invert(motion.clip_to_prev_clip, &motion.prev_clip_to_clip)) {
    reject("clip-to-previous-clip has no inverse");
    return motion;
  }
  const Matrix4d round_trip = Multiply(motion.clip_to_prev_clip, motion.prev_clip_to_clip);
  for (std::size_t i = 0u; i < 16u; ++i) {
    if (!std::isfinite(motion.clip_to_prev_clip[i])) {
      reject("clip-to-previous-clip is not finite");
      return motion;
    }
    motion.inverse_error = std::max(motion.inverse_error, std::abs(round_trip[i] - (i % 5u == 0u ? 1.0 : 0.0)));
  }
  const auto axis = [&](std::size_t column, double sign, std::array<double, 3>* out) {
    const double x = inv_view[column * 4u] * sign;
    const double y = inv_view[column * 4u + 1u] * sign;
    const double z = inv_view[column * 4u + 2u] * sign;
    const double length = std::sqrt(x * x + y * y + z * z);
    if (!std::isfinite(length) || length < 1e-6) return false;
    *out = {x / length, y / length, z / length};
    return true;
  };
  if (!axis(0u, 1.0, &motion.right) || !axis(1u, 1.0, &motion.up) || !axis(2u, -1.0, &motion.forward)) {
    reject("the view matrix has no usable axes");
    return motion;
  }
  motion.position = {inv_view[12], inv_view[13], inv_view[14]};
  for (const double value : motion.position) {
    if (!std::isfinite(value)) {
      reject("the camera position is not finite");
      return motion;
    }
  }
  const double dx = motion.position[0] - static_cast<double>(matrices.prev_inv_view[12]);
  const double dy = motion.position[1] - static_cast<double>(matrices.prev_inv_view[13]);
  const double dz = motion.position[2] - static_cast<double>(matrices.prev_inv_view[14]);
  motion.moved = std::sqrt(dx * dx + dy * dy + dz * dz);
  const double trace = view_to_prev_view[0] + view_to_prev_view[5] + view_to_prev_view[10];
  motion.turned_degrees = std::acos(std::clamp((trace - 1.0) * 0.5, -1.0, 1.0)) * 57.29577951308232;
  motion.valid = true;
  return motion;
}

void LogCameraMotion(std::uint64_t id, const CameraMotion& motion) {
  const auto& c = motion.clip_to_prev_clip;
  LogInfo(std::format(
      "camera matrices (frame {}): position ({:.3f}, {:.3f}, {:.3f}), forward ({:.3f}, {:.3f}, {:.3f}), up ({:.3f}, "
      "{:.3f}, {:.3f}); moved {:.4f} m and turned {:.3f} degrees since the previous frame; clipToPrevClip rows "
      "[{:.5f} {:.5f} {:.5f} {:.5f}] [{:.5f} {:.5f} {:.5f} {:.5f}] [{:.5f} {:.5f} {:.6g} {:.5f}] [{:.5f} {:.5f} {:.6g} "
      "{:.5f}], inverse check {:.2g}.",
      id, motion.position[0], motion.position[1], motion.position[2], motion.forward[0], motion.forward[1],
      motion.forward[2], motion.up[0], motion.up[1], motion.up[2], motion.moved, motion.turned_degrees,
      c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8], c[9], c[10], c[11], c[12], c[13], c[14], c[15],
      motion.inverse_error));
}

// Streamline's common constants for one frame. Every field is set (Streamline checks for
// unset values only once). Matrices are row-major for row vectors, without jitter.
// Detroit's projection is reverse-Z with a finite far plane: clip z = depth_c * z + near,
// clip w = -z (view z is negative in front of the camera), so depth = near / d - depth_c.
// With the game's matrices for the frame (step 4d), Streamline gets the camera's real
// motion (clipToPrevClip), position and axes; without them (no capture matched the frame),
// identity motion and axes as before, and the camera's motion is only in the motion vectors
// (cameraMotionIncluded).
sl::Constants BuildConstants(const FrameCamera& camera, std::uint64_t id) {
  const float aspect = camera.aspect > 0.f ? camera.aspect : 1.f;
  float tan_y = camera.tan_half_fov_y;
  if (!(tan_y > 0.f) || !std::isfinite(tan_y)) tan_y = std::tan(camera.fov_vertical * 0.5f);
  float tan_x = camera.tan_half_fov_x;
  if (!(tan_x > 0.f) || !std::isfinite(tan_x)) tan_x = tan_y * aspect;
  float near_plane = camera.camera_near > 0.f ? camera.camera_near : 0.1f;
  float depth_c = camera.depth_c > 0.f && std::isfinite(camera.depth_c) ? camera.depth_c : 1e-5f;

  const CameraMotion motion = ComputeCameraMotion(camera.matrices);
  if (motion.valid) {
    // This frame's own projection (the newest SSGI capture may belong to another frame).
    const auto& p = camera.matrices.projection;
    if (p[0] > 0.f && p[5] > 0.f && p[10] > 0.f && p[14] > 0.f) {
      tan_x = 1.f / p[0];
      tan_y = 1.f / p[5];
      depth_c = p[10];
      near_plane = p[14];
    }
    if (g_camera_logged.fetch_add(1u, std::memory_order_relaxed) < 3u) LogCameraMotion(id, motion);
  }

  sl::Constants constants;
  if (motion.valid) {
    constants.cameraViewToClip = ToStreamline(motion.projection);
    constants.clipToCameraView = ToStreamline(motion.inv_projection);
  } else {
    constants.cameraViewToClip = Matrix({1.f / tan_x, 0.f, 0.f, 0.f,
                                         0.f, 1.f / tan_y, 0.f, 0.f,
                                         0.f, 0.f, depth_c, -1.f,
                                         0.f, 0.f, near_plane, 0.f});
    constants.clipToCameraView = Matrix({tan_x, 0.f, 0.f, 0.f,
                                         0.f, tan_y, 0.f, 0.f,
                                         0.f, 0.f, 0.f, 1.f / near_plane,
                                         0.f, 0.f, -1.f, depth_c / near_plane});
  }
  constants.clipToLensClip = Matrix(kIdentity);
  constants.clipToPrevClip = motion.valid ? ToStreamline(motion.clip_to_prev_clip) : Matrix(kIdentity);
  constants.prevClipToClip = motion.valid ? ToStreamline(motion.prev_clip_to_clip) : Matrix(kIdentity);
  constants.jitterOffset = sl::float2(camera.jitter_x, camera.jitter_y);
  constants.mvecScale = sl::float2(camera.motion_vector_scale_x, camera.motion_vector_scale_y);
  constants.cameraPinholeOffset = sl::float2(0.f, 0.f);
  if (motion.valid) {
    const auto vector = [](const std::array<double, 3>& v) {
      return sl::float3(static_cast<float>(v[0]), static_cast<float>(v[1]), static_cast<float>(v[2]));
    };
    constants.cameraPos = vector(motion.position);
    constants.cameraUp = vector(motion.up);
    constants.cameraRight = vector(motion.right);
    constants.cameraFwd = vector(motion.forward);
  } else {
    constants.cameraPos = sl::float3(0.f, 0.f, 0.f);
    constants.cameraUp = sl::float3(0.f, 1.f, 0.f);
    constants.cameraRight = sl::float3(1.f, 0.f, 0.f);
    constants.cameraFwd = sl::float3(0.f, 0.f, -1.f);
  }
  constants.cameraNear = near_plane;
  constants.cameraFar = camera.camera_far > near_plane ? camera.camera_far : 10000.f;
  constants.cameraFOV = 2.f * std::atan(tan_y);
  constants.cameraAspectRatio = tan_x / tan_y;
  constants.motionVectorsInvalidValue = 0.f;
  constants.depthInverted = sl::Boolean::eTrue;
  constants.cameraMotionIncluded = sl::Boolean::eTrue;
  constants.motionVectors3D = sl::Boolean::eFalse;
  constants.reset = camera.reset ? sl::Boolean::eTrue : sl::Boolean::eFalse;
  constants.orthographicProjection = sl::Boolean::eFalse;
  constants.motionVectorsDilated = sl::Boolean::eFalse;
  constants.motionVectorsJittered = camera.motion_vectors_jittered ? sl::Boolean::eTrue : sl::Boolean::eFalse;
  constants.minRelativeLinearDepthObjectSeparation = 40.f;
  return constants;
}

sl::Resource MakeResource(const TagImage& image) {
  sl::Resource resource(sl::ResourceType::eTex2d, reinterpret_cast<void*>(image.image), nullptr,
                        reinterpret_cast<void*>(image.view), static_cast<std::uint32_t>(image.layout));
  resource.width = image.width;
  resource.height = image.height;
  resource.nativeFormat = static_cast<std::uint32_t>(image.format);
  resource.mipLevels = 1u;
  resource.arrayLayers = 1u;
  resource.flags = image.flags;
  resource.usage = image.usage;
  return resource;
}

sl::PCLMarker ToPclMarker(Marker marker) {
  switch (marker) {
    case Marker::kSimulationStart: return sl::PCLMarker::eSimulationStart;
    case Marker::kSimulationEnd: return sl::PCLMarker::eSimulationEnd;
    case Marker::kRenderSubmitStart: return sl::PCLMarker::eRenderSubmitStart;
    case Marker::kRenderSubmitEnd: return sl::PCLMarker::eRenderSubmitEnd;
    case Marker::kPresentStart: return sl::PCLMarker::ePresentStart;
    case Marker::kPresentEnd: return sl::PCLMarker::ePresentEnd;
  }
  return sl::PCLMarker::eSimulationStart;
}

const char* MarkerName(Marker marker) {
  switch (marker) {
    case Marker::kSimulationStart: return "SimulationStart";
    case Marker::kSimulationEnd: return "SimulationEnd";
    case Marker::kRenderSubmitStart: return "RenderSubmitStart";
    case Marker::kRenderSubmitEnd: return "RenderSubmitEnd";
    case Marker::kPresentStart: return "PresentStart";
    case Marker::kPresentEnd: return "PresentEnd";
  }
  return "?";
}

// The 10 s summary (written on the present thread).
struct FrameSummary {
  std::chrono::steady_clock::time_point start = {};
  bool started = false;
  std::uint32_t presents = 0u;
  std::uint32_t sleeps = 0u;
  double sleep_ms_total = 0.0;
  double sleep_ms_max = 0.0;
  std::uint64_t frames_shown = 0u;
  std::uint32_t inputs = 0u;  // frames given constants and tags (atomic below)
};
FrameSummary g_frame_summary;
std::atomic<std::uint32_t> g_inputs_window{0u};
std::atomic<std::uint32_t> g_last_status{0xFFFFFFFFu};
std::atomic<bool> g_logged_first_inputs{false};
std::atomic<DWORD> g_inputs_thread{0u};
std::atomic<DWORD> g_present_thread{0u};

// ---- Switching DLSS Frame Generation on and off (step 4b) ----
sl::Result GuardedSetOptions(
    PFun_slDLSSGSetOptions* fn, const sl::ViewportHandle& viewport, const sl::DLSSGOptions& options, DWORD* fault) {
  __try {
    return fn(viewport, options);
  } __except (EXCEPTION_EXECUTE_HANDLER) {
    *fault = GetExceptionCode();
    return sl::Result::eErrorExceptionHandler;
  }
}

sl::Result GuardedEstimate(
    PFun_slDLSSGGetState* fn, const sl::ViewportHandle& viewport, sl::DLSSGState* state,
    const sl::DLSSGOptions* options, DWORD* fault) {
  __try {
    return fn(viewport, *state, options);
  } __except (EXCEPTION_EXECUTE_HANDLER) {
    *fault = GetExceptionCode();
    return sl::Result::eErrorExceptionHandler;
  }
}

// Streamline's API error callback (its present thread): only stored; the next present
// switches generation off.
std::atomic<std::int32_t> g_api_error{0};
void OnApiError(const sl::APIError& error) {
  std::int32_t expected = 0;
  if (g_api_error.compare_exchange_strong(expected, static_cast<std::int32_t>(error.vkRes), std::memory_order_acq_rel)) {
    // Dec 7 2026 (low-VRAM investigation): which Vulkan error, and how full the card was. -2 is
    // VK_ERROR_OUT_OF_DEVICE_MEMORY.
    LogWarning(std::format("Streamline reported Vulkan error {}; frame generation pauses until the next swapchain (-2: "
                           "or until video memory is back under budget); {}.",
                           static_cast<std::int32_t>(error.vkRes), fg_swapchain::VideoMemoryText()));
  }
}

constexpr std::uint32_t kOnAfterFreshPresents = 3u;
constexpr std::uint32_t kStatusFailuresBeforeStop = 3u;
// Pauses instead of a stop for the session (Dec 8 2026, for 1.0.2). Dec 8 01:57 DLSS-G answered eWarnOutOfVRAM 3 times
// at 6.66 GB of a 6.63 GB budget, and the 3-strikes rules below kept frame generation off until the game was restarted.
// Now those rules (and Streamline's Vulkan error -2, out of video memory) pause it: it tries again after
// kRetryFirstWaitSeconds (doubled each time, at most kRetryLongestWaitSeconds), once video memory is at least 256 MB
// under Windows' budget (fg_swapchain::VideoMemoryHasRoom). Nothing changes before DLSS-G has had problems.
constexpr std::uint32_t kRetryFirstWaitSeconds = 15u;
constexpr std::uint32_t kRetryLongestWaitSeconds = 300u;
std::chrono::seconds RetryWait(std::uint32_t retries_so_far) {
  std::uint32_t seconds = kRetryFirstWaitSeconds;
  for (std::uint32_t i = 0u; i < retries_so_far && seconds < kRetryLongestWaitSeconds; ++i) seconds *= 2u;
  return std::chrono::seconds(std::min(seconds, kRetryLongestWaitSeconds));
}
// Riding out short gaps (Dec 3 2026; review Fix 6; the author picked "Frame gen hitches"). A present without a new frame
// during play (log: every time the capture learns a new main-view command buffer, its first frame stays native: bursts of
// ~17 a minute at scene starts) used to switch generation off at once, and on again 3 frames later with a reset: ~100 ms
// at half the shown frame rate and two mode changes each time. Now, after at least kRideOutAfterOnPresents presents with
// generation on, up to kRideOutPresents such presents in a row keep it on: that frame gets last frame's constants marked
// as a reset and null tags (Streamline's DLSS-G guide, "If validity of tagged resources cannot be guaranteed ... all tags
// should be set to null pointers"), so DLSS-G shows it without a generated frame and goes on. Longer gaps (menus,
// pauses, loading) switch it off as before. If DLSS-G reports a problem within kRideOutStatusWindow presents of a gap
// frame, gaps switch it off again for the session (not counted toward kStatusFailuresBeforeStop).
// (First test, 10:37: 2 and 30 rode out single gaps, but the capture learns several new command buffers on consecutive
// frames at a scene start (3-4 in a row), and some bursts came right after a switch on.)
constexpr std::uint32_t kRideOutPresents = 6u;
constexpr std::uint32_t kRideOutAfterOnPresents = 10u;
constexpr std::uint32_t kRideOutStatusWindow = 3u;
std::atomic<bool> g_ride_out_disabled{false};
// The last frame's constants (SetFrameInputs), for a gap frame.
std::mutex g_last_constants_mutex;
sl::Constants g_last_constants = {};
bool g_last_constants_valid = false;

// The picture's area in the back buffer at the last fresh present (SetHudLessTag), for the gap frames after it: left,
// top, width and height in 16 bits each (width 0 = the picture fills the screen). Dec 6 2026.
std::atomic<std::uint64_t> g_picture_area{0u};
std::atomic<std::uint64_t> g_logged_picture_area{0u};

std::uint64_t PackArea(const PictureArea* area) {
  if (area == nullptr || area->width == 0u || area->height == 0u) return 0u;
  return static_cast<std::uint64_t>(area->left & 0xFFFFu) | (static_cast<std::uint64_t>(area->top & 0xFFFFu) << 16u)
         | (static_cast<std::uint64_t>(area->width & 0xFFFFu) << 32u)
         | (static_cast<std::uint64_t>(area->height & 0xFFFFu) << 48u);
}

// Streamline's back buffer extent for a packed area (top first).
sl::Extent AreaExtent(std::uint64_t packed) {
  return sl::Extent{static_cast<std::uint32_t>((packed >> 16u) & 0xFFFFu), static_cast<std::uint32_t>(packed & 0xFFFFu),
                    static_cast<std::uint32_t>((packed >> 32u) & 0xFFFFu),
                    static_cast<std::uint32_t>((packed >> 48u) & 0xFFFFu)};
}

// The present thread's view of DLSS-G (and the overlay line), under g_switch_mutex.
struct Switch {
  bool on = false;
  std::uint32_t fresh_streak = 0u;
  bool blocked = false;  // a present failed: off until the next swapchain
  std::uint32_t status_failures = 0u;
  std::uint32_t set_failures = 0u;
  bool vram_logged = false;
  // A pause after problems (Dec 8 2026; see kRetryFirstWaitSeconds): since when, how often it tried again, and whether
  // Streamline's out-of-video-memory error is part of it.
  std::chrono::steady_clock::time_point paused_at = {};
  std::uint32_t retries = 0u;
  bool vk_memory_paused = false;
  // Test build: one faked shortage (fg_swapchain::TestMemoryShortageSeconds): on since, done, refusals left to fake.
  std::chrono::steady_clock::time_point test_on_since = {};
  bool test_done = false;
  std::uint32_t test_refusals = 0u;
  SwapchainInfo swapchain = {};
  std::uint32_t render_width = 0u;
  std::uint32_t render_height = 0u;
  const char* off_reason = "starting";
  // The overlay's 1 s window.
  std::chrono::steady_clock::time_point status_start = {};
  bool status_started = false;
  std::uint32_t status_fresh = 0u;
  std::uint64_t status_shown = 0u;
  std::uint32_t status_on = 0u;
  // The 10 s summary.
  std::uint32_t switched_on = 0u;
  std::uint32_t switched_off = 0u;
  std::uint32_t on_presents = 0u;
  std::uint32_t rode_out = 0u;  // presents without a new frame that kept generation on (10 s window)
  // Riding out gaps (Dec 3 2026): presents with generation on since it was switched on, gap presents in a row now, and
  // presents since the last one.
  std::uint32_t on_run = 0u;
  std::uint32_t ride_out_streak = 0u;
  std::uint32_t since_ride_out = 1000u;
};
std::mutex g_switch_mutex;
Switch g_switch;
std::atomic<bool> g_nv_on{false};
std::atomic<std::uint32_t> g_nv_fresh_streak{0u};
std::atomic<bool> g_nv_blocked{false};
std::atomic<bool> g_generation_stopped{false};  // bad status kept coming back: paused (TryResumeLocked)

bool WindowActive() {
  const auto window = reinterpret_cast<HWND>(g_window.load(std::memory_order_acquire));
  if (window == nullptr || IsWindow(window) == FALSE) return true;
  const HWND root = GetAncestor(window, GA_ROOT);
  if (IsIconic(root != nullptr ? root : window) != FALSE) return false;
  const HWND foreground = GetForegroundWindow();
  if (foreground == nullptr) return false;
  const HWND foreground_root = GetAncestor(foreground, GA_ROOT);
  return foreground == window || (root != nullptr && foreground_root == root);
}

bool StatusBad() {
  const std::uint32_t status = g_last_status.load(std::memory_order_acquire);
  return status != 0u && status != 0xFFFFFFFFu;
}

// Why generation must stay off now (nullptr: it may run). Any thread.
const char* OffReason() {
  if (g_generation_stopped.load(std::memory_order_acquire)) {
    return "paused after DLSS-G reported problems (tries again when video memory allows)";
  }
  if (g_nv_blocked.load(std::memory_order_acquire)) return "a present failed (waiting for a new swapchain)";
  if (g_api_error.load(std::memory_order_acquire) != 0) return "Streamline reported a Vulkan error";
  if (StatusBad()) return "DLSS-G reports a problem";
  if (!WindowActive()) return "the game window is minimized or in the background";
  return nullptr;
}

sl::DLSSGOptions MakeOptions(const Switch& state, bool on) {
  sl::DLSSGOptions options;
  options.mode = on ? sl::DLSSGMode::eOn : sl::DLSSGMode::eOff;
  options.numFramesToGenerate = 1u;
  options.flags = sl::DLSSGFlags::eRetainResourcesWhenOff;
  options.numBackBuffers = state.swapchain.image_count;
  options.mvecDepthWidth = state.render_width;
  options.mvecDepthHeight = state.render_height;
  options.colorWidth = state.swapchain.width;
  options.colorHeight = state.swapchain.height;
  options.colorBufferFormat = static_cast<std::uint32_t>(state.swapchain.format);
  options.mvecBufferFormat = static_cast<std::uint32_t>(VK_FORMAT_R16G16B16A16_SFLOAT);
  options.depthBufferFormat = static_cast<std::uint32_t>(VK_FORMAT_R32_SFLOAT);
  options.hudLessBufferFormat = static_cast<std::uint32_t>(state.swapchain.format);  // SetHudLessTag
  options.onErrorCallback = &OnApiError;
  options.queueParallelismMode = sl::DLSSGQueueParallelismMode::eBlockPresentingClientQueue;
  return options;
}

// Switches DLSS-G on or off. Caller holds g_switch_mutex; the present thread.
void SetModeLocked(Switch* state, bool on, const char* reason) {
  if (g_frame_api.dlssg_set_options == nullptr) return;
  const sl::ViewportHandle viewport(0u);
  const sl::DLSSGOptions options = MakeOptions(*state, on);
  DWORD fault = 0u;
  sl::Result result = sl::Result::eWarnOutOfVRAM;
  if (on && state->test_refusals != 0u) {
    --state->test_refusals;  // test build: the faked shortage answers as DLSS-G did on Dec 8
  } else {
    result = GuardedSetOptions(g_frame_api.dlssg_set_options, viewport, options, &fault);
  }
  const bool ok = NoteResult("slDLSSGSetOptions", 0u, result, fault);
  LogInfo(std::format(
      "DLSS Frame Generation {} ({}): {}{}; rendering {}x{}, screen {}x{} format {}.",
      on ? "ON" : "off",
      reason,
      ResultName(result),
      FaultText(fault),
      state->render_width,
      state->render_height,
      state->swapchain.width,
      state->swapchain.height,
      static_cast<int>(state->swapchain.format)));
  if (!ok) {
    if (++state->set_failures >= kStatusFailuresBeforeStop
        && !g_generation_stopped.exchange(true, std::memory_order_acq_rel)) {
      state->paused_at = std::chrono::steady_clock::now();
      LogError(std::format(
          "DLSS-G refused its options 3 times; frame generation pauses and tries again in {} s or later, once video "
          "memory is under budget; {}.",
          RetryWait(state->retries).count(), fg_swapchain::VideoMemoryText()));
    }
    return;
  }
  state->set_failures = 0u;
  state->on = on;
  g_nv_on.store(on, std::memory_order_release);
  if (on) {
    ++state->switched_on;
  } else {
    ++state->switched_off;
    state->off_reason = reason;
  }
  if (on && !state->vram_logged && g_frame_api.dlssg_get_state != nullptr) {
    state->vram_logged = true;
    sl::DLSSGOptions estimate = options;
    estimate.flags = options.flags | sl::DLSSGFlags::eRequestVRAMEstimate;
    sl::DLSSGState estimated;
    DWORD estimate_fault = 0u;
    const sl::Result read =
        GuardedEstimate(g_frame_api.dlssg_get_state, viewport, &estimated, &estimate, &estimate_fault);
    LogInfo(std::format(
        "DLSS-G video memory estimate: {} MB ({}{}).",
        estimated.estimatedVRAMUsageInBytes / (1024u * 1024u),
        ResultName(read),
        FaultText(estimate_fault)));
  }
}

}  // namespace

void BeforeSwapchainChange() {
  if (!g_connected.load(std::memory_order_acquire)) return;
  const std::lock_guard lock(g_switch_mutex);
  if (g_switch.on) SetModeLocked(&g_switch, false, "the swapchain changes");
}

void OnSwapchainCreated(const SwapchainInfo& info) {
  if (!g_connected.load(std::memory_order_acquire)) return;
  {
    const std::lock_guard lock(g_switch_mutex);
    if (g_switch.on) SetModeLocked(&g_switch, false, "new swapchain");
    g_switch.swapchain = info;
    g_switch.fresh_streak = 0u;
    g_switch.blocked = false;
    g_switch.vk_memory_paused = false;
    g_switch.off_reason = "new swapchain";
    g_nv_fresh_streak.store(0u, std::memory_order_release);
    g_nv_blocked.store(false, std::memory_order_release);
    const std::int32_t api_error = g_api_error.exchange(0, std::memory_order_acq_rel);
    if (api_error != 0) LogInfo(std::format("Streamline's Vulkan error {} is cleared by the new swapchain.", api_error));
  }
  LogInfo(std::format(
      "Streamline swapchain {}x{} format {}, {} images.",
      info.width,
      info.height,
      static_cast<int>(info.format),
      info.image_count));
  if (g_frame_failed.load(std::memory_order_acquire)) return;
  if (g_frame_api.reflex_set_options == nullptr || g_frame_api.new_frame_token == nullptr
      || g_frame_api.set_constants == nullptr || g_frame_api.set_tag_for_frame == nullptr
      || g_frame_api.reflex_sleep == nullptr || g_frame_api.pcl_set_marker == nullptr) {
    LogWarning("Streamline's per-frame functions are missing; no frame inputs are given to it.");
    return;
  }
  sl::ReflexOptions options;
  options.mode = sl::ReflexMode::eLowLatency;
  options.frameLimitUs = 0u;
  options.useMarkersToOptimize = false;
  options.virtualKey = 0u;
  options.idThread = 0u;
  DWORD fault = 0u;
  const sl::Result result = GuardedReflexSetOptions(g_frame_api.reflex_set_options, options, &fault);
  LogInfo(std::format("Reflex low-latency mode for the new swapchain: {}{}", ResultName(result), FaultText(fault)));
  if (result == sl::Result::eOk) {
    g_reflex_set.store(true, std::memory_order_release);
  } else if (fault != 0u) {
    g_frame_failed.store(true, std::memory_order_release);
  }
}

bool InputsActive() {
  return g_connected.load(std::memory_order_acquire) && g_reflex_set.load(std::memory_order_acquire)
         && !g_frame_failed.load(std::memory_order_acquire);
}

bool SetFrameInputs(
    std::uint64_t id,
    const FrameCamera& camera,
    const TagImage& depth,
    const TagImage& motion,
    VkCommandBuffer command_buffer) {
  if (!InputsActive()) return false;
  const sl::FrameToken* token = Token(id, "slGetNewFrameToken");
  if (token == nullptr) return false;
  const sl::ViewportHandle viewport(0u);

  const sl::Constants constants = BuildConstants(camera, id);
  DWORD fault = 0u;
  sl::Result result = GuardedSetConstants(g_frame_api.set_constants, constants, *token, viewport, &fault);
  if (!NoteResult("slSetConstants", id, result, fault)) return false;
  {
    // (Dec 3 2026: kept for a gap frame, see kRideOutPresents.)
    const std::lock_guard lock(g_last_constants_mutex);
    g_last_constants = constants;
    g_last_constants_valid = true;
  }

  sl::Resource depth_resource = MakeResource(depth);
  sl::Resource motion_resource = MakeResource(motion);
  const sl::ResourceTag tags[2] = {
      sl::ResourceTag(&depth_resource, sl::kBufferTypeDepth, sl::ResourceLifecycle::eValidUntilPresent, nullptr),
      sl::ResourceTag(&motion_resource, sl::kBufferTypeMotionVectors, sl::ResourceLifecycle::eValidUntilPresent, nullptr),
  };
  fault = 0u;
  result = GuardedSetTags(g_frame_api.set_tag_for_frame, *token, viewport, tags, 2u, nullptr, &fault);
  if (result == sl::Result::eErrorMissingInputParameter && fault == 0u && command_buffer != VK_NULL_HANDLE) {
    // Streamline wants the command buffer after all (it records nothing for these tags).
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed)) {
      LogInfo("Streamline asked for the command buffer with the tags; it gets the game's.");
    }
    result = GuardedSetTags(
        g_frame_api.set_tag_for_frame, *token, viewport, tags, 2u, reinterpret_cast<sl::CommandBuffer*>(command_buffer),
        &fault);
  }
  if (!NoteResult("slSetTagForFrame", id, result, fault)) return false;

  g_inputs_window.fetch_add(1u, std::memory_order_relaxed);
  if (g_inputs_thread.exchange(GetCurrentThreadId(), std::memory_order_relaxed) == 0u
      && !g_logged_first_inputs.exchange(true, std::memory_order_relaxed)) {
    LogInfo(std::format(
        "first frame inputs (frame {}, thread {}): depth {}x{} format {} layout {}, motion vectors {}x{} format {} "
        "layout {}; jitter ({:.3f}, {:.3f}) px, motion vector scale ({:.6f}, {:.6f}), near {} far {}, vertical field "
        "of view {:.1f} degrees, aspect {:.3f}, tan(fov/2) ({:.4f}, {:.4f}), depth c {:.3g}, reset {}, jittered motion "
        "vectors {}.",
        id,
        GetCurrentThreadId(),
        depth.width,
        depth.height,
        static_cast<int>(depth.format),
        static_cast<int>(depth.layout),
        motion.width,
        motion.height,
        static_cast<int>(motion.format),
        static_cast<int>(motion.layout),
        constants.jitterOffset.x,
        constants.jitterOffset.y,
        constants.mvecScale.x,
        constants.mvecScale.y,
        constants.cameraNear,
        constants.cameraFar,
        constants.cameraFOV * 57.29578f,
        constants.cameraAspectRatio,
        camera.tan_half_fov_x,
        camera.tan_half_fov_y,
        camera.depth_c,
        camera.reset ? "yes" : "no",
        camera.motion_vectors_jittered ? "yes" : "no"));
  }
  return true;
}

// The picture's area for frame `id` (Dec 6 2026): a back buffer tag without an image, only its extent (Streamline's
// DLSS-G guide, "Backbuffer Subrect Support": the image pointer is optional, Streamline knows the back buffer). Its own
// call, so a refusal leaves the other tags alone; after one refusal it is not sent again this session.
std::atomic<bool> g_area_refused{false};

void TagPictureArea(const sl::FrameToken& token, std::uint64_t id, std::uint64_t packed) {
  if (packed == 0u || g_area_refused.load(std::memory_order_acquire)) return;
  const sl::Extent extent = AreaExtent(packed);
  const sl::ResourceTag tag(nullptr, sl::kBufferTypeBackbuffer, sl::ResourceLifecycle::eValidUntilPresent, &extent);
  DWORD fault = 0u;
  const sl::Result result =
      GuardedSetTags(g_frame_api.set_tag_for_frame, token, sl::ViewportHandle(0u), &tag, 1u, nullptr, &fault);
  if (fault != 0u) {
    (void)NoteResult("slSetTagForFrame (picture area)", id, result, fault);
    return;
  }
  if (result != sl::Result::eOk && !g_area_refused.exchange(true, std::memory_order_acq_rel)) {
    LogWarning(std::format(
        "the picture's area ({}x{} at {}, {}) was refused for frame {}: {}; DLSS-G works on the whole back buffer.",
        extent.width, extent.height, extent.left, extent.top, id, ResultName(result)));
  }
}

void SetHudLessTag(std::uint64_t id, const TagImage* hud_less, const PictureArea* area) {
  if (!InputsActive()) return;
  const sl::FrameToken* token = Token(id, "slGetNewFrameToken");
  if (token == nullptr) return;
  const sl::ViewportHandle viewport(0u);
  const std::uint64_t packed = PackArea(area);
  g_picture_area.store(packed, std::memory_order_release);
  if (g_logged_picture_area.exchange(packed, std::memory_order_acq_rel) != packed) {
    const sl::Extent extent = AreaExtent(packed);
    LogInfo(packed != 0u ? std::format("from frame {}, DLSS-G works on the picture's area of the back buffer: {}x{} at "
                                       "({}, {}) (the picture does not fill the screen).",
                                       id, extent.width, extent.height, extent.left, extent.top)
                         : std::format("from frame {}, the picture fills the screen again; DLSS-G works on the whole "
                                       "back buffer.",
                                       id));
  }
  TagPictureArea(*token, id, packed);
  sl::Resource resource;
  if (hud_less != nullptr) resource = MakeResource(*hud_less);
  const sl::ResourceTag tag(
      hud_less != nullptr ? &resource : nullptr, sl::kBufferTypeHUDLessColor, sl::ResourceLifecycle::eValidUntilPresent,
      nullptr);
  DWORD fault = 0u;
  const sl::Result result = GuardedSetTags(g_frame_api.set_tag_for_frame, *token, viewport, &tag, 1u, nullptr, &fault);
  if (!NoteResult("slSetTagForFrame (HUD-less)", id, result, fault)) return;
  static std::atomic<bool> logged{false};
  if (hud_less != nullptr && !logged.exchange(true, std::memory_order_relaxed)) {
    LogInfo(std::format(
        "first HUD-less image tagged (frame {}): {}x{} format {} layout {}, view 0x{:X}.",
        id,
        hud_less->width,
        hud_less->height,
        static_cast<int>(hud_less->format),
        static_cast<int>(hud_less->layout),
        reinterpret_cast<std::uintptr_t>(hud_less->view)));
  }
}

void SetMarker(Marker marker, std::uint64_t id) {
  if (!InputsActive()) return;
  const sl::FrameToken* token = Token(id, "slGetNewFrameToken");
  if (token == nullptr) return;
  DWORD fault = 0u;
  const sl::Result result = GuardedMarker(g_frame_api.pcl_set_marker, ToPclMarker(marker), *token, &fault);
  (void)NoteResult(MarkerName(marker), id, result, fault);
}

// A gap frame (a present without a new frame, generation on; see kRideOutPresents): last frame's constants marked as a
// reset and null depth, motion vector and HUD-less tags for its id. False if any call failed (then generation is
// switched off as before). The present thread, under g_switch_mutex.
bool RideOutLocked(std::uint64_t id) {
  sl::Constants constants;
  {
    const std::lock_guard lock(g_last_constants_mutex);
    if (!g_last_constants_valid) return false;
    constants = g_last_constants;
  }
  constants.reset = sl::Boolean::eTrue;
  const sl::FrameToken* token = Token(id, "slGetNewFrameToken");
  if (token == nullptr) return false;
  const sl::ViewportHandle viewport(0u);
  DWORD fault = 0u;
  sl::Result result = GuardedSetConstants(g_frame_api.set_constants, constants, *token, viewport, &fault);
  if (!NoteResult("slSetConstants (gap frame)", id, result, fault)) return false;
  const sl::ResourceTag tags[3] = {
      sl::ResourceTag(nullptr, sl::kBufferTypeDepth, sl::ResourceLifecycle::eValidUntilPresent, nullptr),
      sl::ResourceTag(nullptr, sl::kBufferTypeMotionVectors, sl::ResourceLifecycle::eValidUntilPresent, nullptr),
      sl::ResourceTag(nullptr, sl::kBufferTypeHUDLessColor, sl::ResourceLifecycle::eValidUntilPresent, nullptr),
  };
  fault = 0u;
  result = GuardedSetTags(g_frame_api.set_tag_for_frame, *token, viewport, tags, 3u, nullptr, &fault);
  if (!NoteResult("slSetTagForFrame (gap frame)", id, result, fault)) return false;
  // The last fresh frame's picture area (Dec 6 2026), as for that frame.
  TagPictureArea(*token, id, g_picture_area.load(std::memory_order_acquire));
  return true;
}

// Ends a pause after problems (see kRetryFirstWaitSeconds) when its wait is over and video memory has room. The present
// thread, under g_switch_mutex, while generation is off.
void TryResumeLocked(Switch* state) {
  const bool stopped = g_generation_stopped.load(std::memory_order_acquire);
  const bool vk_memory = g_api_error.load(std::memory_order_acquire) == VK_ERROR_OUT_OF_DEVICE_MEMORY;
  if (!stopped && !vk_memory) return;
  const auto now = std::chrono::steady_clock::now();
  if (vk_memory && !state->vk_memory_paused) {
    state->vk_memory_paused = true;
    if (!stopped) state->paused_at = now;
  }
  if (now - state->paused_at < RetryWait(state->retries)) return;
  if (!fg_swapchain::VideoMemoryHasRoom()) return;
  ++state->retries;
  state->set_failures = 0u;
  state->status_failures = 0u;
  if (vk_memory) {
    std::int32_t expected = VK_ERROR_OUT_OF_DEVICE_MEMORY;
    (void)g_api_error.compare_exchange_strong(expected, 0, std::memory_order_acq_rel);
    state->vk_memory_paused = false;
  }
  g_generation_stopped.store(false, std::memory_order_release);
  LogWarning(std::format("trying frame generation again after problems (time {}); {}.", state->retries,
                         fg_swapchain::VideoMemoryText()));
}

bool WantsResetForNextFrame() {
  if (!InputsActive() || g_nv_on.load(std::memory_order_acquire)) return false;
  return g_nv_fresh_streak.load(std::memory_order_acquire) + 1u >= kOnAfterFreshPresents && OffReason() == nullptr;
}

void BeforePresent(
    std::uint64_t id, bool fresh, bool frame_reset, std::uint32_t render_width, std::uint32_t render_height) {
  if (!InputsActive()) return;
  const std::lock_guard lock(g_switch_mutex);
  Switch& state = g_switch;
  if (render_width != 0u && render_height != 0u) {
    state.render_width = render_width;
    state.render_height = render_height;
  }
  state.fresh_streak = fresh ? state.fresh_streak + 1u : 0u;
  g_nv_fresh_streak.store(state.fresh_streak, std::memory_order_release);
  if (fresh) ++state.status_fresh;

  if (!state.on) TryResumeLocked(&state);  // Dec 8 2026
  const char* reason = OffReason();
  if (state.on) {
    // Test build: one faked shortage after TestMemoryShortage seconds on: off now, the next 3 tries refused.
    if (const std::uint32_t test_seconds = fg_swapchain::TestMemoryShortageSeconds();
        test_seconds != 0u && !state.test_done) {
      const auto now = std::chrono::steady_clock::now();
      if (state.test_on_since == std::chrono::steady_clock::time_point{}) {
        state.test_on_since = now;
      } else if (now - state.test_on_since >= std::chrono::seconds(test_seconds)) {
        state.test_done = true;
        state.test_refusals = kStatusFailuresBeforeStop;
        LogWarning("test: faking a video memory shortage (DLSS-G refuses to switch on 3 times).");
        state.on_run = 0u;
        state.ride_out_streak = 0u;
        SetModeLocked(&state, false, "test: faked video memory shortage");
        return;
      }
    }
    ++state.on_presents;
    ++state.status_on;
    if (state.since_ride_out < 1000u) ++state.since_ride_out;
    if (fresh && reason == nullptr) {
      ++state.on_run;
      state.ride_out_streak = 0u;
      return;
    }
    // A short gap during play (Dec 3 2026; see kRideOutPresents): keep generation on.
    if (!fresh && reason == nullptr && !g_ride_out_disabled.load(std::memory_order_acquire)
        && state.on_run >= kRideOutAfterOnPresents && state.ride_out_streak < kRideOutPresents && RideOutLocked(id)) {
      ++state.ride_out_streak;
      ++state.rode_out;
      state.since_ride_out = 0u;
      return;
    }
    const char* why = reason != nullptr ? reason : "no new frame (menu, pause or loading)";
    if (reason != nullptr && StatusBad()) {
      if (state.since_ride_out <= kRideOutStatusWindow) {
        // Right after a gap frame: DLSS-G did not take it. Gaps switch generation off again (as before Dec 3 2026);
        // this is not counted as one of the problems that stop it for the session.
        if (!g_ride_out_disabled.exchange(true, std::memory_order_acq_rel)) {
          LogWarning(std::format(
              "DLSS-G reported status 0x{:X} right after a present without a new frame that kept generation on; "
              "such gaps switch generation off again for this session.",
              g_last_status.load(std::memory_order_acquire)));
        }
      } else if (++state.status_failures >= kStatusFailuresBeforeStop
                 && !g_generation_stopped.exchange(true, std::memory_order_acq_rel)) {
        state.paused_at = std::chrono::steady_clock::now();
        LogError(std::format(
            "DLSS-G reported a problem 3 times (status 0x{:X}); frame generation pauses and tries again in {} s or "
            "later, once video memory is under budget; {}.",
            g_last_status.load(std::memory_order_acquire), RetryWait(state.retries).count(),
            fg_swapchain::VideoMemoryText()));
      }
    }
    state.on_run = 0u;
    state.ride_out_streak = 0u;
    LogInfo(std::format("frame {}: switching off.", id));
    SetModeLocked(&state, false, why);
    return;
  }
  if (reason != nullptr) {
    state.off_reason = reason;
    return;
  }
  if (!fresh) {
    state.off_reason = "no new frames (menu, pause or loading)";
    return;
  }
  if (state.fresh_streak < kOnAfterFreshPresents || !frame_reset) return;
  if (state.swapchain.image_count == 0u || state.render_width == 0u) {
    state.off_reason = "the swapchain or render size is not known yet";
    return;
  }
  LogInfo(std::format("frame {}: switching on after {} presents with new frames.", id, state.fresh_streak));
  state.on_run = 0u;
  state.ride_out_streak = 0u;
  SetModeLocked(&state, true, "gameplay");
}

void AfterPresent(std::uint64_t next_id, VkResult present_result) {
  if (!InputsActive()) return;
  g_present_thread.store(GetCurrentThreadId(), std::memory_order_relaxed);
  auto& summary = g_frame_summary;
  ++summary.presents;
  std::uint32_t shown_now = 0u;
  if (present_result < 0) {
    const std::lock_guard lock(g_switch_mutex);
    if (!g_switch.blocked) {
      g_switch.blocked = true;
      g_nv_blocked.store(true, std::memory_order_release);
      LogInfo(std::format(
          "present failed ({}); frame generation waits for a new swapchain.", static_cast<int>(present_result)));
    }
  }

  // DLSS-G's state: its status, and how many frames it put on screen.
  if (g_frame_api.dlssg_get_state != nullptr) {
    sl::DLSSGState state;
    DWORD fault = 0u;
    const sl::ViewportHandle viewport(0u);
    const sl::Result result = GuardedDLSSGGetState(g_frame_api.dlssg_get_state, viewport, &state, &fault);
    if (NoteResult("slDLSSGGetState", next_id, result, fault)) {
      summary.frames_shown += state.numFramesActuallyPresented;
      shown_now = state.numFramesActuallyPresented;
      const auto status = static_cast<std::uint32_t>(state.status);
      if (g_last_status.exchange(status, std::memory_order_relaxed) != status) {
        LogInfo(std::format(
            "DLSS-G status 0x{:X} ({}); smallest supported size {}, at most {} generated frame(s) per rendered "
            "frame, VSync support {}.",
            status,
            status == 0u ? "ok" : "not ok: 1 resolution too low, 2 Reflex not detected, 4 HDR format, 8 constants, "
                                  "16 back buffer index",
            state.minWidthOrHeight,
            state.numFramesToGenerateMax,
            state.bIsVsyncSupportAvailable == sl::Boolean::eTrue ? "yes" : "no"));
      }
    }
  }

  // The frame limit waits here in NVIDIA mode: before Reflex's sleep and the simulation-start
  // marker, so neither counts the wait as game time (frame_limiter.hpp). Off: returns at once.
  renodx::games::detroitbecomehuman::frame_limiter::BeforeReflexSleep(
      g_nv_on.load(std::memory_order_acquire));

  // Reflex: wait for the best moment to start the next frame, then its start.
  if (const sl::FrameToken* token = Token(next_id, "slGetNewFrameToken"); token != nullptr) {
    const auto start = std::chrono::steady_clock::now();
    DWORD fault = 0u;
    const sl::Result result = GuardedReflexSleep(g_frame_api.reflex_sleep, *token, &fault);
    const double slept_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    if (NoteResult("slReflexSleep", next_id, result, fault)) {
      ++summary.sleeps;
      summary.sleep_ms_total += slept_ms;
      summary.sleep_ms_max = std::max(summary.sleep_ms_max, slept_ms);
    }
  }
  SetMarker(Marker::kSimulationStart, next_id);

  const auto now = std::chrono::steady_clock::now();
  std::uint32_t switched_on = 0u;
  std::uint32_t switched_off = 0u;
  std::uint32_t on_presents = 0u;
  std::uint32_t rode_out = 0u;
  {
    const std::lock_guard lock(g_switch_mutex);
    Switch& state = g_switch;
    state.status_shown += shown_now;
    if (!state.status_started) {
      state.status_started = true;
      state.status_start = now;
    } else if (const double window = std::chrono::duration<double>(now - state.status_start).count(); window >= 1.0) {
      if (state.on || state.status_on != 0u) {
        SetStatus(std::format(
            "NVIDIA DLSS frame generation on: {:.0f} fps rendered, {:.0f} fps shown",
            state.status_fresh / window,
            state.status_shown / window));
      } else {
        SetStatus(std::format("NVIDIA DLSS frame generation off: {}", state.off_reason));
      }
      state.status_start = now;
      fg_swapchain::CheckVideoMemory();  // new peaks, over / under budget (Dec 7 2026)
      state.status_fresh = 0u;
      state.status_shown = 0u;
      state.status_on = 0u;
    }
    switched_on = state.switched_on;
    switched_off = state.switched_off;
    on_presents = state.on_presents;
    rode_out = state.rode_out;
  }

  if (!summary.started) {
    summary.started = true;
    summary.start = now;
    return;
  }
  const double seconds = std::chrono::duration<double>(now - summary.start).count();
  if (seconds < 10.0) return;
  LogInfo(std::format(
      "last {:.1f} s: {} presents, {} frames given inputs, Reflex sleep {:.2f} ms average / {:.2f} ms longest, "
      "{} frame(s) shown by DLSS-G, {} Streamline error(s); threads: inputs {}, present {}; generation on for {} "
      "present(s), switched on {} / off {} time(s), kept on through {} present(s) without a new frame{}; {}.",
      seconds,
      summary.presents,
      g_inputs_window.exchange(0u, std::memory_order_relaxed),
      summary.sleeps != 0u ? summary.sleep_ms_total / summary.sleeps : 0.0,
      summary.sleep_ms_max,
      summary.frames_shown,
      g_errors_window.exchange(0u, std::memory_order_relaxed),
      g_inputs_thread.load(std::memory_order_relaxed),
      g_present_thread.load(std::memory_order_relaxed),
      on_presents,
      switched_on,
      switched_off,
      rode_out,
      g_ride_out_disabled.load(std::memory_order_acquire) ? " (riding out gaps is off: DLSS-G refused one)" : "",
      fg_swapchain::VideoMemoryText()));
  {
    const std::lock_guard lock(g_switch_mutex);
    g_switch.on_presents = 0u;
    g_switch.switched_on = 0u;
    g_switch.switched_off = 0u;
    g_switch.rode_out = 0u;
  }
  summary = FrameSummary{};
  summary.started = true;
  summary.start = now;
}

void OnDeviceDestroyed() {
  if (!g_initialized.exchange(false, std::memory_order_acq_rel)) return;
  DWORD fault = 0u;
  const sl::Result result = GuardedShutdown(g_shutdown, &fault);
  LogInfo(std::format("Streamline shut down: {}{}", ResultName(result), FaultText(fault)));
}

std::string StatusText() {
  const std::lock_guard lock(g_status_mutex);
  return g_status;
}

bool GeneratingNow() {
  return g_nv_on.load(std::memory_order_acquire);
}

}  // namespace renodx::games::detroitbecomehuman::dlss::fg_streamline
