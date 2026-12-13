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
#include "game_frame.hpp"  // Dec 12 2026: the game's own frame number (notes\Reference\Exe map.md)
#include "evaluation_trace.hpp"
#include "feature_recording_registry.hpp"
#include "utils/dlss/ngx_vulkan.hpp"
#include "ssgi_state.hpp"
#include "test_tools.hpp"  // kTestLogs (Dec 3 2026)
#ifdef DETROIT_TEST_TOOLS
#include "test_only/aim_probe.hpp"   // aim test 3 (Dec 6 2026; test build only since 1.0.1)
#include "frame_context.hpp"  // rebuild Phase 2 frame context, step 1 compare (Dec 11 2026; test builds)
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
#include "test_only/framebuffer_guard.hpp"
namespace framebuffer_guard = renodx::games::detroitbecomehuman::dlss::framebuffer_guard;
// GPU crash hunt (Dec 3 2026, test build only): frame buffers / render areas wider than their images.
#include "test_only/width_check.hpp"
namespace width_check = renodx::games::detroitbecomehuman::dlss::width_check;
#endif

namespace {

#include "vulkan_layer_parts/layer_state.inl"  // Layer state: instances, devices, images, mapped memory, per-thread command state
#include "vulkan_layer_parts/ngx_dlss.inl"  // NVIDIA NGX / DLSS: features, evaluation, command buffers
#include "vulkan_layer_parts/temporal_capture.inl"  // The game's temporal (TAA) pass: descriptors, the upscaler point, camera-cut checks
#include "vulkan_layer_parts/frame_context.inl"  // Frame context capture: S_PASS constants, light arrays, shadow-map guard, the sun
#include "vulkan_layer_parts/camera_snapshots.inl"  // Camera snapshots: this frame's view, projection and previous-frame matrices
#include "vulkan_layer_parts/device_functions.inl"  // Buffer memory, tracked device functions, bootstrap status
#include "vulkan_layer_parts/fg_device.inl"  // Frame generation: queues, FSR FG and Streamline device requests
#include "vulkan_layer_parts/rt_device.inl"  // Ray-tracing device features and vkCreateDevice

}  // namespace

namespace renodx::games::detroitbecomehuman::dlss::embedded {

#include "vulkan_layer_parts/embedded_api.inl"  // The embedded API: command tracking, DLSS feature calls, executable check
#include "vulkan_layer_parts/effect_bridges.inl"  // Bridges to the effects: SSSR, SSR camera, AO history

}  // namespace renodx::games::detroitbecomehuman::dlss::embedded
