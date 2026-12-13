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

#include "fg_streamline_parts/runtime_and_state.inl"
#include "fg_streamline_parts/vulkan_lookups.inl"
#include "fg_streamline_parts/mfg.inl"  // multi frame generation, MFG Unlocker (Dec 13 2026)
}  // namespace
#include "fg_streamline_parts/device_connect.inl"
#include "fg_streamline_parts/per_frame.inl"
#include "fg_streamline_parts/public_api.inl"
}  // namespace renodx::games::detroitbecomehuman::dlss::fg_streamline
