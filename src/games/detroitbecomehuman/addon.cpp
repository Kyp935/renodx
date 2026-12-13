/*
 * SPDX-License-Identifier: MIT
 */

#define ImTextureID ImU64
#define DEBUG_LEVEL_0

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <limits>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include <Windows.h>

#ifdef DETROIT_EFFECTS_ADDON
#include <detours.h>  // aim pick fix (Dec 6 2026)
#endif

#ifdef DETROIT_UPSCALER_FSR
#define DETROIT_UPSCALER_NAME "DLSS/FSR"
#else
#define DETROIT_UPSCALER_NAME "DLAA"
#endif

#include <deps/imgui/imgui.h>
#include <embed/shaders.h>
// The fork references a temporal_aux_exact shader that was never committed;
// build the committed temporal_aux.comp.vk.glsl instead.
#include <embed/temporal_aux.h>
#include <include/reshade.hpp>

#include "../../mods/shader.hpp"
#include "../../templates/settings.hpp"
#include "../../utils/cross_addon.hpp"
#include "../../utils/date.hpp"
#include "../../utils/settings.hpp"
#include "../../utils/swapchain.hpp"
#include "./dlss/embedded_bootstrap.hpp"
#include "./debug/render_debug.hpp"
#include "./effects/dof_runtime.hpp"
#include "./effects/retinal_capture.hpp"
#include "./effects/retinal_observability.hpp"
#include "./hdr/peak_brightness.hpp"
#include "./shared.h"
#include "./dlss/temporal_capture.hpp"
#include "./dlss/sssr_state.hpp"
#ifdef DETROIT_TEST_TOOLS
#include "./dlss/test_only/aim_probe.hpp"  // aim test 3 (Dec 6 2026; test build only since 1.0.1)
#endif
#include "./dlss/ssr_capture.hpp"
#include "./dlss/game_frame.hpp"  // Dec 12 2026: the game's own frame number (notes\Reference\Exe map.md)
#include "./dlss/surface_capture.hpp"
#include "./dlss/xegtao_state.hpp"
#include "./dlss/ao_capture.hpp"
#include "./dlss/ssgi_state.hpp"
#include "./dlss/contact_state.hpp"
#include "./dlss/fg_probe.hpp"
#ifdef DETROIT_UPSCALER_FSR
#include "./dlss/fg_streamline.hpp"
#include "./dlss/fg_swapchain.hpp"
#include "./dlss/texture_bias.hpp"  // Texture Sharpness (Dec 3 2026)
#include "./dlss/jitter_patch.hpp"  // Jitter Pattern (Dec 3 2026)
#include "./dlss/frame_capture.hpp"  // Frame Capture test tool (Dec 3 2026)
#ifdef DETROIT_TEST_TOOLS
#include "./dlss/test_only/cut_pictures.hpp"  // Cut Pictures test tool (Dec 4 2026 night)
#include "./dlss/test_only/bug_watch.hpp"  // Caps Lock bug marker, hitches, crash trace (Dec 7 2026)
#endif
#include "./dlss/test_tools.hpp"  // kTestLogs: test-build-only log lines (Dec 3 2026)
#endif
#ifdef DETROIT_RT_POC
#include "./dlss/rt_poc.hpp"
#ifdef DETROIT_TEST_TOOLS
#include "./dlss/test_only/cull_probe.hpp"  // culling probe (Dec 9 2026, test builds)
#endif
#include "./dlss/cull_widen.hpp"  // Wider Culling (Dec 9 2026, the RT window)
#endif
#ifdef DETROIT_EFFECTS_ADDON
#include "./dlss/albedo_probe.hpp"  // Material Colors (all builds since the Dec 2 2026 merge)
#include "./dlss/defrag_alias_fix.hpp"  // Ultrawide menu crash fix (Dec 3 2026, all builds)
#include "./dlss/pipeline_disk_cache.hpp"  // saved cache for our own pipelines (Dec 7 2026, all builds)
#endif
#include "./ultrawide.hpp"
#include "./frame_limiter.hpp"
#include "./quality_table.hpp"

#ifndef DETROIT_EFFECTS_ADDON
namespace renodx::games::detroitbecomehuman::dlss::embedded {

void SetRuntimeCommandTracking(bool) {}
bool CanInsertComputeWriteBarrier(std::uint64_t) { return false; }
bool InsertComputeWriteBarrier(std::uint64_t) { return false; }

bool CaptureDofCompositeImageSnapshot(
    std::uint64_t,
    DofCompositeImageSnapshot* snapshot,
    DofCompositeCaptureDetail* detail) {
  if (snapshot != nullptr) *snapshot = {};
  if (detail != nullptr) *detail = DofCompositeCaptureDetail::kNotAttempted;
  return false;
}

bool ReleaseDofCompositeImageSnapshot(const DofCompositeImageSnapshot&) {
  return false;
}

bool RestoreDofCompositeComputeState(
    const DofCompositeImageSnapshot&,
    const void*,
    std::uint32_t) {
  return false;
}

}  // namespace renodx::games::detroitbecomehuman::dlss::embedded

#endif

#ifdef DETROIT_UPSCALER_FSR
namespace renodx::games::detroitbecomehuman::dlss::fsr {
void SetTuning(int jitter_mode, bool jitter_cancellation);
void SetStability(float bright_pixels, float thin_objects);
void SetActive(bool active);
bool IsActive();
}  // namespace renodx::games::detroitbecomehuman::dlss::fsr

namespace renodx::games::detroitbecomehuman::dlss {
extern std::atomic<int> g_dlss_jitter_mode;
extern std::atomic<bool> g_dlss_mv_jittered;
}
#endif

namespace {
#include "addon_parts/settings_state.inl"  // Settings values (the [renodx-preset1] globals) and their Sync functions
#include "addon_parts/game_options.inl"  // Game options file, upscaler mode, resolution scale, ReShade capture and embedded hooks glue
#include "addon_parts/ultrawide.inl"  // Ultrawide: HUD layout fix, reticle fix, aim tests, the aspect patch
std::atomic_uint64_t last_dlaa_sharpening_log_key =
    std::numeric_limits<std::uint64_t>::max();
std::atomic_uint64_t last_dof_log_key =
    std::numeric_limits<std::uint64_t>::max();

constexpr std::uint32_t RUNTIME_FLAG_DLSS_OUTPUT = 1u << 0u;
constexpr std::uint32_t RUNTIME_FLAG_PSYCHOV_BT2020 = 1u << 1u;
constexpr std::uint32_t RUNTIME_FLAG_EXPERIMENTAL_MOTION_BLUR = 1u << 2u;
constexpr std::uint32_t RUNTIME_FLAG_MASK =
    RUNTIME_FLAG_DLSS_OUTPUT | RUNTIME_FLAG_PSYCHOV_BT2020
    | RUNTIME_FLAG_EXPERIMENTAL_MOTION_BLUR;

// Film grain scale rides in bits 4..11 of runtime_flags (the flag bits stay in 0..2).
// Field 0 means "unset" and the shader keeps the game's grain; otherwise the field is
// percent + 1, so 1 = 0% (no grain) and 101 = 100% (the game's own grain).
constexpr std::uint32_t RUNTIME_GRAIN_SHIFT = 4u;
constexpr std::uint32_t RUNTIME_GRAIN_FIELD_MASK = 0xFFu << RUNTIME_GRAIN_SHIFT;

// Effects add-on only: bits 12..23 carry Even Motion Blur's tan(half vertical FOV) x 2048 (0 = off). A float holds
// every integer below 2^24 exactly, so the whole 24-bit word survives the push constant.
constexpr std::uint32_t RUNTIME_EVEN_BLUR_SHIFT = 12u;
constexpr long RUNTIME_RAW_MAX = 0xFFFFFFl;

std::uint32_t GetRuntimeRaw(const ShaderInjectData& injection) {
  if (!std::isfinite(injection.runtime_flags)) return 0u;
  return static_cast<std::uint32_t>(
      std::clamp(std::lround(injection.runtime_flags), 0l, RUNTIME_RAW_MAX));
}

std::uint32_t GetRuntimeFlags(const ShaderInjectData& injection) {
  return GetRuntimeRaw(injection) & RUNTIME_FLAG_MASK;
}

std::uint32_t GrainRuntimeBits() {
  if (!ModEffectsOn()) return 0u;  // Vanilla: the game's own grain (Dec 3 2026)
  const float percent = std::clamp(film_grain, 0.f, 200.f);
  if (percent == 100.f) return 0u;
  return (static_cast<std::uint32_t>(std::lround(percent)) + 1u)
         << RUNTIME_GRAIN_SHIFT;
}

#include "addon_parts/test_words.inl"  // Test-word files (looks, motion blur, perf sweep, GI and RT test words) and runtime flags
#include "addon_parts/feature_hooks.inl"  // Per-feature hooks: depth of field, HDR / peak brightness, shader replacements
#include "addon_parts/settings_menu.inl"  // The settings menu (renodx settings list)
#include "addon_parts/rt_window.inl"  // The ray-tracing settings window
#include "addon_parts/overlay_compare.inl"  // Swapchain events, toggle keys, compare shots and the overlay
void OnPresent(
    [[maybe_unused]] reshade::api::command_queue* queue,
    reshade::api::swapchain* swapchain,
    const reshade::api::rect*,
    const reshade::api::rect*,
    uint32_t,
    const reshade::api::rect*) {
  if constexpr (kEffectsAddon) {
    // Frame generation groundwork (log only, see dlss/fg_probe.hpp).
    renodx::games::detroitbecomehuman::dlss::fg_probe::OnPresent(queue, swapchain);
#ifdef DETROIT_EFFECTS_ADDON
    renodx::games::detroitbecomehuman::dlss::defrag_alias_fix::Report();
    renodx::games::detroitbecomehuman::dlss::pipeline_disk_cache::SaveIfIdle();  // Dec 7 2026
#ifdef DETROIT_TEST_TOOLS
    // Dec 12 2026: does the game's frame number rise by one per present (notes\Reference\Exe map.md)?
    renodx::games::detroitbecomehuman::dlss::game_frame::NotePresent(GetTickCount64());
#endif
#endif
#ifdef DETROIT_RT_POC
    // Dec 9 2026 (release skim 7): Wider Culling widens only once the RT device is ready (SyncRtSettings checks it);
    // the first syncs run before the device exists, so sync once more when it is.
    {
      static bool rt_device_synced = false;
      if (!rt_device_synced && renodx::games::detroitbecomehuman::dlss::rt_poc::ReflectionDeviceReady()) {
        rt_device_synced = true;
        SyncRtSettings();
      }
    }
#endif
    if (embedded_hooks_requested_at_startup
        && !bootstrap_setup_attempted.load(std::memory_order_acquire)
        && !bootstrap_setup_attempted.exchange(true, std::memory_order_acq_rel)) {
      (void)EnsureLoadFromDllMainEntry();
      embedded_dlss::RefreshDeferredStatus();
      const bool cache_valid =
          embedded_dlss::IsValidCache(initial_extension_cache);
#ifdef DETROIT_UPSCALER_FSR
      const bool fsr_selected = renodx::games::detroitbecomehuman::dlss::fsr::IsActive();
      if (fsr_selected && !embedded_dlss::WasLoadedEarly()) {
        embedded_dlss::SetRestartRequired();
        reshade::log::message(
            reshade::log::level::warning,
            "Detroit FSR: first run - restart the game once so the addon loads early.");
      }
      if (!fsr_selected && (!cache_valid || !embedded_dlss::WasLoadedEarly())) {
#else
      if (!cache_valid || !embedded_dlss::WasLoadedEarly()) {
#endif
        const auto ngx_path =
            GetModulePath(addon_module).parent_path() / L"nvngx_dlss.dll";
        if (std::filesystem::is_regular_file(ngx_path)) {
          embedded_dlss::ExtensionCache refreshed;
          if (embedded_dlss::QueryRequiredExtensionsIsolated(addon_module, &refreshed)) {
            WriteExtensionCache(refreshed);
            initial_extension_cache = std::move(refreshed);
            embedded_dlss::SetRestartRequired();
          }
        } else {
          embedded_dlss::SetNativeFallback("nvngx_dlss.dll is missing");
          reshade::log::message(
              reshade::log::level::error,
              "Detroit DLSS: nvngx_dlss.dll is missing; Native TAA fallback is active.");
        }
      }
    }
#ifdef DETROIT_UPSCALER_FSR
    {
      // Frame generation status, refreshed at most 4x a second. With FrameGeneration off
      // at startup the frame generation code reports nothing, so only a changed switch
      // ("restart") can show here.
      static thread_local std::uint64_t fg_label_tick_ms = 0u;
      const auto fg_now_ms = renodx::games::detroitbecomehuman::dlss::ssgi::NowMs();
      if (fg_now_ms - fg_label_tick_ms >= 250u) {
        fg_label_tick_ms = fg_now_ms;
        std::string label;
        const int fg_chosen = FrameGenerationChoice(frame_generation);
        // Multi frame generation (Dec 13 2026): the multiplier applies live (DLSS-G only; a no-op when unchanged).
        if (frame_generation_at_startup == 2) {
          renodx::games::detroitbecomehuman::dlss::fg_streamline::SetWantedMultiplier(
              FrameGenerationMultiplier(frame_generation_multiplier));
        }
        // RenoDX's "Off" preset shows defaults without changing the saved setting.
        if (renodx::utils::settings::preset_index > 1
            && fg_chosen != frame_generation_at_startup) {
          // Dec 10 2026 review: the game always starts on Preset 1, and options that apply at start (frame
          // generation, upscaler, resolution scale, jitter pattern, texture sharpness, Uncap FPS) read Preset 1 only.
          label = "Options that apply at game start are read from Preset 1 only: set them there.";
        } else if (renodx::utils::settings::preset_index != 0
            && fg_chosen != frame_generation_at_startup) {
          label = fg_chosen == 0 ? std::string("Restart the game to turn frame generation off.")
                                 : std::format(
                                       "Restart the game to use {} frame generation.",
                                       FrameGenerationChoiceName(fg_chosen));
        } else {
          // NVIDIA DLSS (dlss/fg_streamline.hpp) or AMD FSR (dlss/fg_swapchain.hpp).
          const std::string fg_text =
              frame_generation_at_startup == 2
                  ? renodx::games::detroitbecomehuman::dlss::fg_streamline::StatusText()
                  : renodx::games::detroitbecomehuman::dlss::fg_swapchain::StatusText();
          if (!fg_text.empty()) label = "Frame generation: " + fg_text;
        }
        frame_generation_status_visible = !label.empty();
        if (auto* setting = renodx::utils::settings::FindSetting("FrameGenerationStatus");
            setting != nullptr) {
          if (setting->label != label) setting->label = std::move(label);
        }
      }
    }
    {
      namespace ssgi = renodx::games::detroitbecomehuman::dlss::ssgi;
      auto status = static_cast<ssgi::Status>(ssgi::g_status.load(std::memory_order_relaxed));
      if (ssgi_enabled >= 0.5f && temporal_capture::GetMode() == DETROIT_DLSS_MODE_NATIVE) {
        status = ssgi::Status::kWaitingForUpscaler;
      }
      // The GPU time is shown in 0.1 ms steps, refreshed at most 4x a second.
      static thread_local std::uint32_t displayed_ssgi_status = UINT32_MAX;
      static thread_local int displayed_ssgi_tenths = -1;
      static thread_local std::uint64_t ssgi_label_tick_ms = 0u;
      const auto now_ms = ssgi::NowMs();
      const float gpu_ms = ssgi::g_gpu_time_ms.load(std::memory_order_relaxed);
      const int tenths = status == ssgi::Status::kActive && gpu_ms > 0.f
                             ? static_cast<int>(gpu_ms * 10.f + 0.5f)
                             : -1;
      // CORTAO's samples per pixel (raised below native render scale); 0 = other method.
      static thread_local std::uint32_t displayed_ssgi_samples = 0u;
      const std::uint32_t gi_samples = status == ssgi::Status::kActive
                                           ? ssgi::g_cortao_samples.load(std::memory_order_relaxed)
                                           : 0u;
      const bool status_changed = displayed_ssgi_status != static_cast<std::uint32_t>(status)
                                  || gi_samples != displayed_ssgi_samples;
      if (status_changed
          || (tenths != displayed_ssgi_tenths && now_ms - ssgi_label_tick_ms >= 250u)) {
        if (auto* setting = renodx::utils::settings::FindSetting("SSGIStatus");
            setting != nullptr) {
          setting->label = tenths >= 0
                               ? std::format("{} - GPU {}.{} ms{}{}", ssgi::StatusText(status),
                                             tenths / 10, tenths % 10,
                                             ssgi::g_game_normals_active.load(std::memory_order_relaxed)
                                                 ? " - game normals"
                                                 : "",
                                             gi_samples > 0u
                                                 ? std::format(" - {} samples", gi_samples)
                                                 : std::string())
                               : std::string(ssgi::StatusText(status));
          displayed_ssgi_status = static_cast<std::uint32_t>(status);
          displayed_ssgi_samples = gi_samples;
          displayed_ssgi_tenths = tenths;
          ssgi_label_tick_ms = now_ms;
        }
      }
    }
    {
      namespace contact = renodx::games::detroitbecomehuman::dlss::contact;
      auto contact_status =
          static_cast<contact::Status>(contact::g_status.load(std::memory_order_relaxed));
      if (contact_shadows >= 0.5f && temporal_capture::GetMode() == DETROIT_DLSS_MODE_NATIVE) {
        contact_status = contact::Status::kWaitingForUpscaler;
      }
      // The GPU time is shown in 0.1 ms steps, refreshed at most 4x a second.
      static thread_local std::uint32_t displayed_contact_status = UINT32_MAX;
      static thread_local int displayed_contact_tenths = -1;
      static thread_local int displayed_contact_shadow_map = -1;
      static thread_local std::uint64_t contact_label_tick_ms = 0u;
      const auto contact_now_ms = renodx::games::detroitbecomehuman::dlss::ssgi::NowMs();
      const float contact_gpu_ms = contact::g_gpu_time_ms.load(std::memory_order_relaxed);
      const int contact_tenths =
          (contact_status == contact::Status::kActive || contact_status == contact::Status::kActiveNoSun)
                  && contact_gpu_ms > 0.f
              ? static_cast<int>(contact_gpu_ms * 10.f + 0.5f)
              : -1;
      // Whether the game's sun shadow map is in use (only shown while active).
      const int contact_shadow_map =
          contact_status == contact::Status::kActive
              ? (contact::g_shadow_map_used.load(std::memory_order_relaxed) ? 1 : 0)
              : -1;
      if (displayed_contact_status != static_cast<std::uint32_t>(contact_status)
          || contact_shadow_map != displayed_contact_shadow_map
          || (contact_tenths != displayed_contact_tenths
              && contact_now_ms - contact_label_tick_ms >= 250u)) {
        if (auto* setting = renodx::utils::settings::FindSetting("ContactShadowsStatus");
            setting != nullptr) {
          std::string text = contact::StatusText(contact_status);
          if (contact_shadow_map == 1) text += " (game shadow map in use)";
          if (contact_shadow_map == 0) text += " (game shadow map not found)";
          setting->label = contact_tenths >= 0
                               ? std::format("{} - GPU {}.{} ms", text, contact_tenths / 10,
                                             contact_tenths % 10)
                               : text;
          displayed_contact_status = static_cast<std::uint32_t>(contact_status);
          displayed_contact_tenths = contact_tenths;
          displayed_contact_shadow_map = contact_shadow_map;
          contact_label_tick_ms = contact_now_ms;
        }
      }
    }
#endif
    {
      namespace sssr = renodx::games::detroitbecomehuman::dlss::sssr;
      static thread_local std::uint64_t displayed_sssr_key = UINT64_MAX;
      const auto sssr_status = sssr::g_status.load(std::memory_order_relaxed);
      const auto sssr_reason = sssr::g_fallback_reason.load(std::memory_order_relaxed);
      const std::uint64_t key = (static_cast<std::uint64_t>(sssr_status) << 32) | sssr_reason;
      // The GPU time is shown in 0.1 ms steps, refreshed at most 4x a second.
      static thread_local int displayed_sssr_tenths = -1;
      static thread_local std::uint64_t sssr_label_tick_ms = 0u;
      const auto sssr_now_ms = renodx::games::detroitbecomehuman::dlss::ssgi::NowMs();
      const float sssr_gpu_ms = sssr::g_gpu_time_ms.load(std::memory_order_relaxed);
      const int sssr_tenths =
          sssr_status == static_cast<std::uint32_t>(sssr::Status::kActive) && sssr_gpu_ms > 0.f
              ? static_cast<int>(sssr_gpu_ms * 10.f + 0.5f)
              : -1;
      if (key != displayed_sssr_key
          || (sssr_tenths != displayed_sssr_tenths && sssr_now_ms - sssr_label_tick_ms >= 250u)) {
        if (auto* setting = renodx::utils::settings::FindSetting("SSSRStatus");
            setting != nullptr) {
          std::string text(sssr::StatusText(
              static_cast<sssr::Status>(sssr_status),
              static_cast<sssr::FallbackReason>(sssr_reason)));
          if (sssr_tenths >= 0) {
            text += std::format(" - GPU {}.{} ms", sssr_tenths / 10, sssr_tenths % 10);
            const float cache_ms = sssr::g_gpu_cache_ms.load(std::memory_order_relaxed);
            const float pyramid_ms = sssr::g_gpu_pyramid_ms.load(std::memory_order_relaxed);
            const float trace_ms = sssr::g_gpu_trace_ms.load(std::memory_order_relaxed);
            const float denoise_ms = sssr::g_gpu_denoise_ms.load(std::memory_order_relaxed);
            if (trace_ms > 0.f && denoise_ms > 0.f) {
              text += std::format(
                  " (cache {:.1f}, depth {:.1f}, trace {:.1f}, denoise {:.1f})", cache_ms,
                  pyramid_ms, trace_ms, denoise_ms);
            } else if (trace_ms > 0.f) {
              text += std::format(
                  " (cache {:.1f}, depth {:.1f}, trace {:.1f})", cache_ms, pyramid_ms, trace_ms);
            }
          }
          setting->label = std::move(text);
          displayed_sssr_key = key;
          displayed_sssr_tenths = sssr_tenths;
          sssr_label_tick_ms = sssr_now_ms;
        }
      }
      // Reflection cache: size in use, or why it is not running.
      static thread_local std::string displayed_cache_text;
      const auto cache_resolution = sssr::g_cache_active_resolution.load(std::memory_order_relaxed);
      const auto cache_layers = sssr::g_cache_active_layers.load(std::memory_order_relaxed);
      const char* cache_error = sssr::g_cache_error.load(std::memory_order_relaxed);
      // Built only when its inputs change (Dec 10 2026, release skim: it was formatted every frame).
      static thread_local std::uint64_t displayed_cache_key = UINT64_MAX;
      static thread_local const char* displayed_cache_error = nullptr;
      const std::uint64_t cache_key =
          (sssr_status == static_cast<std::uint32_t>(sssr::Status::kActive) ? 1ull << 63 : 0ull)
          | (static_cast<std::uint64_t>(cache_resolution) << 16) | static_cast<std::uint64_t>(cache_layers & 0xFFFFu);
      const bool cache_inputs_changed = cache_key != displayed_cache_key || cache_error != displayed_cache_error;
      displayed_cache_key = cache_key;
      displayed_cache_error = cache_error;
      std::string cache_text;
      if (!cache_inputs_changed) {
        cache_text = displayed_cache_text;
      } else if (sssr_status != static_cast<std::uint32_t>(sssr::Status::kActive)) {
        cache_text = "Cache: off (needs the SSSR replacement active)";
      } else if (cache_resolution == 0u) {
        cache_text = cache_error != nullptr
                         ? std::string("Cache: could not be created (") + cache_error + ")"
                         : "Cache: waiting for the camera";
      } else {
        cache_text = std::format("Cache: {}x{}, {} layer{}", cache_resolution, cache_resolution,
                                 cache_layers, cache_layers == 1u ? "" : "s");
        if (cache_error != nullptr) cache_text += " (reduced: the requested size failed)";
      }
      if (cache_text != displayed_cache_text) {
        if (auto* setting = renodx::utils::settings::FindSetting("SSSRCacheStatus");
            setting != nullptr) {
          setting->label = cache_text;
          displayed_cache_text = cache_text;
        }
      }
      // Reflection denoiser: active, or why the game's filters are in use.
      static thread_local std::uint32_t displayed_denoise_state = UINT32_MAX;
      const auto denoise_state = sssr_status == static_cast<std::uint32_t>(sssr::Status::kActive)
                                     ? sssr::g_denoise_state.load(std::memory_order_relaxed)
                                     : static_cast<std::uint32_t>(sssr::DenoiseState::kNoTrace);
      if (denoise_state != displayed_denoise_state) {
        if (auto* setting = renodx::utils::settings::FindSetting("SSSRDenoiseStatus");
            setting != nullptr) {
          setting->label = sssr::DenoiseStateText(static_cast<sssr::DenoiseState>(denoise_state));
          displayed_denoise_state = denoise_state;
        }
      }
    }
    {
      namespace xegtao = renodx::games::detroitbecomehuman::dlss::xegtao;
      static thread_local std::uint64_t displayed_ao_key = UINT64_MAX;
      auto ao_status = xegtao::g_status.load(std::memory_order_relaxed);
      const auto ao_reason = xegtao::g_fallback_reason.load(std::memory_order_relaxed);
      // No AO pass for a while (menus, loading screens): don't keep showing "Active".
      if (ao_status == static_cast<std::uint32_t>(xegtao::Status::kActive)) {
        const auto tick = xegtao::g_active_tick_ms.load(std::memory_order_relaxed);
        const auto now = renodx::games::detroitbecomehuman::dlss::ssgi::NowMs();
        if (tick == 0u || now < tick || now - tick > 500u) {
          ao_status = static_cast<std::uint32_t>(xegtao::Status::kWaitingForHbao);
        }
      } else if (ao_status == static_cast<std::uint32_t>(xegtao::Status::kOff)
                 && XegtaoOn()) {
        ao_status = static_cast<std::uint32_t>(xegtao::Status::kWaitingForHbao);
      }
      const std::uint64_t key = (static_cast<std::uint64_t>(ao_status) << 32)
                                | ao_reason;
      // The GPU time is shown in 0.1 ms steps, refreshed at most 4x a second.
      static thread_local int displayed_ao_tenths = -1;
      static thread_local std::uint64_t ao_label_tick_ms = 0u;
      const auto ao_now_ms = renodx::games::detroitbecomehuman::dlss::ssgi::NowMs();
      const float ao_gpu_ms = xegtao::g_gpu_time_ms.load(std::memory_order_relaxed);
      const int ao_tenths =
          ao_status == static_cast<std::uint32_t>(xegtao::Status::kActive) && ao_gpu_ms > 0.f
              ? static_cast<int>(ao_gpu_ms * 10.f + 0.5f)
              : -1;
      // CORTAO's samples per pixel (raised below native render scale); 0 = other method.
      static thread_local std::uint32_t displayed_ao_samples = 0u;
      const std::uint32_t ao_samples =
          ao_status == static_cast<std::uint32_t>(xegtao::Status::kActive)
              ? xegtao::g_cortao_samples.load(std::memory_order_relaxed)
              : 0u;
      if (key != displayed_ao_key || ao_samples != displayed_ao_samples
          || (ao_tenths != displayed_ao_tenths && ao_now_ms - ao_label_tick_ms >= 250u)) {
        if (auto* setting = renodx::utils::settings::FindSetting("AOStatus");
            setting != nullptr) {
          std::string text(xegtao::StatusText(
              static_cast<xegtao::Status>(ao_status),
              static_cast<xegtao::FallbackReason>(ao_reason)));
          if (ao_tenths >= 0) {
            text += std::format(" - GPU {}.{} ms", ao_tenths / 10, ao_tenths % 10);
          }
          if (ao_samples > 0u) text += std::format(" - {} samples", ao_samples);
          setting->label = std::move(text);
          displayed_ao_key = key;
          displayed_ao_samples = ao_samples;
          displayed_ao_tenths = ao_tenths;
          ao_label_tick_ms = ao_now_ms;
        }
      }
      // Total of the three effects that are running, in the Compare section.
      {
        namespace ssgi_total = renodx::games::detroitbecomehuman::dlss::ssgi;
        namespace sssr_total = renodx::games::detroitbecomehuman::dlss::sssr;
        static thread_local std::string displayed_cost_text;
        static thread_local std::uint64_t cost_label_tick_ms = 0u;
        float total_ms = 0.f;
        std::string parts;
        const auto add_part = [&](const char* name, float ms) {
          if (ms <= 0.f) return;
          total_ms += ms;
          parts += std::format("{}{} {:.1f}", parts.empty() ? "" : " + ", name, ms);
        };
        if (ssgi_total::g_status.load(std::memory_order_relaxed)
            == static_cast<std::uint32_t>(ssgi_total::Status::kActive)) {
          add_part("GI", ssgi_total::g_gpu_time_ms.load(std::memory_order_relaxed));
        }
        if (sssr_total::g_status.load(std::memory_order_relaxed)
            == static_cast<std::uint32_t>(sssr_total::Status::kActive)) {
          add_part("Reflections", sssr_total::g_gpu_time_ms.load(std::memory_order_relaxed));
        }
        if (ao_status == static_cast<std::uint32_t>(xegtao::Status::kActive)) {
          add_part("AO", ao_gpu_ms);
        }
        const std::string cost_text =
            parts.empty() ? std::string("Mod effects cost: no effect is running")
                          : std::format("Mod effects cost: {:.1f} ms ({})", total_ms, parts);
        if (cost_text != displayed_cost_text && ao_now_ms - cost_label_tick_ms >= 250u) {
          if (auto* setting = renodx::utils::settings::FindSetting("CostStatus");
              setting != nullptr) {
            setting->label = cost_text;
            displayed_cost_text = cost_text;
            cost_label_tick_ms = ao_now_ms;
          }
        }
      }
    }
    static thread_local std::uint64_t displayed_bootstrap_revision = 0u;
    const auto bootstrap_revision = embedded_dlss::GetStatusRevision();
    if (displayed_bootstrap_revision != bootstrap_revision) {
      if (auto* status =
              renodx::utils::settings::FindSetting("DLSSBootstrapStatus");
          status != nullptr) {
        status->label = embedded_hooks_requested_at_startup
                            ? embedded_dlss::GetStatusText()
                            : "Native TAA fallback: targeted " DETROIT_UPSCALER_NAME " backend not loaded.";
      }
      displayed_bootstrap_revision = bootstrap_revision;
    }
    if (!ultrawide_install_attempted.load(std::memory_order_acquire)
        && TryTrackGameSwapchain(swapchain)
        && UpdateUltrawideFromSwapchain(swapchain, false)
        && !ultrawide_install_attempted.exchange(
            true, std::memory_order_acq_rel)) {
      InstallUltrawidePatch();
    }
    UpdateRenderDebugRuntime();
    UpdateDofRuntimeMode();
    TrySaveRequestedReShadeScreenshot(swapchain);
#if defined(DETROIT_UPSCALER_FSR) && defined(DETROIT_TEST_TOOLS)
    // Frame Capture (Dec 3 2026; dlss/frame_capture.hpp): nothing runs until its key or request file asks.
    // Test build only (Dec 3 2026, the author: testing tools out of the release).
    if (auto* capture_runtime = tracked_effect_runtime.load(std::memory_order_acquire);
        capture_runtime != nullptr && swapchain != nullptr
        && capture_runtime->get_device() == swapchain->get_device()) {
      renodx::games::detroitbecomehuman::dlss::frame_capture::OnPresent(capture_runtime, swapchain);
      renodx::games::detroitbecomehuman::dlss::camera_freeze::OnPresent(capture_runtime->get_hwnd());
      // Bug watch (Dec 7 2026; dlss/bug_watch.hpp): Caps Lock marks a moment (log block + screenshot), hitches and
      // frame pacing, crash trace. Test build only.
      if (const auto mark = renodx::games::detroitbecomehuman::dlss::bug_watch::OnPresent(
              static_cast<HWND>(capture_runtime->get_hwnd()));
          mark != 0u) {
        static constexpr const char* kMarkKeys[] = {
            "FrameGeneration", "FrameLimit", "FrameLimitFps", "DLSSMode", "ResolutionScalePreset", "AspectRatioMode",
            "SSGIEnabled", "SSGIQuality", "AOSource", "SSSREnabled", "SSSRCache", "CubemapOcclusion", "ContactShadows",
            "ContactShadowsLamps", "ContactShadowsLength", "ContactShadowsStrength", "ContactShadowsFlickerFilter",
            "ContactShadowsBeforeGlass", "ContactShadowsDebugView", "SkinDetail", "DepthOfFieldMode", "RayTracing",
            "RtPocShadows", "RtPocShadowStrength", "RtPocShadowFilter", "RtPocShadowView", "RtPocAo", "RtPocGi",
            "RtPocSpecOcc", "RtPocMemory", "UltraShadows", "TextureSharpness"};
        std::string settings;
        for (const char* key : kMarkKeys) {
          char value[64] = {};
          std::size_t size = sizeof(value);
          if (reshade::get_config_value(nullptr, "renodx-preset1", key, value, &size)) {
            settings += std::format("{}{}={}", settings.empty() ? "" : " ", key, value);
          }
        }
        reshade::log::message(reshade::log::level::info,
                              std::format("Detroit bug watch: MARK {}: settings: {}", mark, settings).c_str());
        reshade::log::message(
            reshade::log::level::info,
            std::format("Detroit bug watch: MARK {}: video memory {}", mark,
                        renodx::games::detroitbecomehuman::dlss::fg_swapchain::VideoMemoryText())
                .c_str());
        capture_runtime->save_screenshot(std::format("MARK-{:02}", mark).c_str());
      }
    }
    // Cut Pictures (Dec 4 2026 night; dlss/cut_pictures.hpp): off unless dgi-refl-test.txt says "cutpics=1".
    renodx::games::detroitbecomehuman::dlss::cut_pictures::OnPresent(queue, swapchain);
    // While a recording runs the game slows to ~4 frames a second: the GI / reflection / camera "too old" limits
    // stretch 8x meanwhile, so the recording sees the effects as they play (sssr_state.hpp GapLimitMs).
    renodx::games::detroitbecomehuman::dlss::sssr::g_slow_capture.store(
        renodx::games::detroitbecomehuman::dlss::frame_capture::g_state.load(std::memory_order_relaxed) != 0,
        std::memory_order_relaxed);
#endif
    UpdateToggleKeys(swapchain);
    UpdateCompareShot(swapchain);
#if defined(DETROIT_EFFECTS_ADDON) && defined(DETROIT_RT_POC) && defined(DETROIT_TEST_TOOLS)
    UpdateCompareSweep(swapchain);  // Shift + F9 / dgi-compare-test.txt (test build)
#endif
#ifdef DETROIT_RT_POC
    UpdateRtCompareShot(swapchain);
    UpdateAoCompareShot(swapchain);
    UpdateShadowCompareShot(swapchain);
    UpdateSpecOccCompareShot(swapchain);
    UpdateGiCompareShot(swapchain);
#endif
  } else {
    if (TryTrackGameSwapchain(swapchain)) {
      (void)UpdateUltrawideFromSwapchain(swapchain, false);
    }
    const auto color_space = swapchain->get_color_space();
    shader_injection.output_is_hdr =
        IsHdrOutputColorSpace(color_space) ? 1.f : 0.f;
    if (peak_brightness::ParseSource(peak_brightness_source)
        != peak_brightness::Source::kManual) {
      UpdatePeakBrightness(swapchain, false);
    }
    shader_injection.ui_path_active =
        ui_path_seen.load(std::memory_order_relaxed) ? 1.f : 0.f;
  }
  // The carrier bit describes the frame that just finished. Clear all
  // transient flags so a video/loading frame without the scene composite
  // falls back to Detroit's native BT.709 intermediate.
  // (Dec 10 2026 review: written once per add-on below; a first grain-only write let render threads see a half value.)
#ifndef DETROIT_EFFECTS_ADDON
  shader_injection.runtime_flags =
      static_cast<float>(GrainRuntimeBits() | BloomDebugBits());
  shader_injection.dof_runtime_mode = static_cast<float>(BloomRuntimeCode());
#ifdef DETROIT_TEST_TOOLS
  PollLookTestFile();
#endif
  shader_injection.psychov17_bleaching = static_cast<float>(SceneLookCode());
  shader_injection.psychov17_hue_restore = static_cast<float>(LightLookCode());
  shader_injection.psychov22_compression = SceneExposureForLooks();
#else
  shader_injection.runtime_flags =
      static_cast<float>(GrainRuntimeBits() | EvenMotionBlurBits());
  // Motion Blur Shutter / Quality (Dec 3 2026): the rendered frame time, then the code in psychov17_bleaching
  // (the packing is above UpdateMotionBlurCode). 0 with both settings at Game.
  const bool game_present = TryTrackGameSwapchain(swapchain);
  if (game_present) MeasureMotionBlurFrameTime();
#ifdef DETROIT_TEST_TOOLS
  PollMotionBlurTestFile();
#ifdef DETROIT_RT_POC
  PollGiTestFile();
  PollReflTestFile();
  PollPerfSweepFile();
  if (game_present) PerfSweepOnPresent();
#endif
#endif
  shader_injection.psychov17_bleaching = static_cast<float>(UpdateMotionBlurCode());
  {
    const std::uint32_t code = CubemapOcclusionCode();
    const std::uint32_t hardening_code = CubemapHardeningCode();
    shader_injection.psychov22_compression = static_cast<float>(code);
    shader_injection.psychov17_hue_restore = static_cast<float>(hardening_code);
    cubemap_occlusion_replace.store(code != 0u, std::memory_order_relaxed);
    static thread_local int displayed_cubemap_state = -1;
    int state = 0;  // 0 waiting, 1 active, 2 vanilla compare
    if (!ModEffectsOn()) {
      state = 2;
    } else if (code != 0u) {
      const auto last = cubemap_occlusion_last_replace_ms.load(std::memory_order_relaxed);
      const auto now = renodx::games::detroitbecomehuman::dlss::sssr::SteadyNowMs();
      state = (last != 0u && now >= last && now - last <= 1000u) ? 1 : 0;
    }
    if (CubemapFeaturesOn() && state != displayed_cubemap_state) {
      if (auto* setting = renodx::utils::settings::FindSetting("CubemapOcclusionStatus");
          setting != nullptr) {
        setting->label = state == 1   ? "Active"
                         : state == 2 ? "Off while DGI Effects is set to Vanilla"
                                      : "Waiting for the cubemap pass (it runs where the game shows cubemap reflections)";
        displayed_cubemap_state = state;
      }
    }
  }
  {
    const std::uint32_t skin_code = SkinCode();
    shader_injection.psychov_cone_response = static_cast<float>(skin_code);
    shader_injection.psychov_exposure_match = static_cast<float>(SkinShineCode());
    skin_replace.store(skin_code != 0u, std::memory_order_relaxed);
    static thread_local int displayed_skin_state = -1;
    int state = 0;  // 0 waiting, 1 active, 2 vanilla compare
    if (!ModEffectsOn()) {
      state = 2;
    } else if (skin_code != 0u) {
      const auto last = skin_last_replace_ms.load(std::memory_order_relaxed);
      const auto now = renodx::games::detroitbecomehuman::dlss::sssr::SteadyNowMs();
      state = (last != 0u && now >= last && now - last <= 1000u) ? 1 : 0;
    }
    if (SkinFeaturesOn() && state != displayed_skin_state) {
      if (auto* setting = renodx::utils::settings::FindSetting("SkinStatus");
          setting != nullptr) {
        setting->label = state == 1   ? "Active"
                         : state == 2 ? "Off while DGI Effects is set to Vanilla"
                                      : "Waiting for the skin pass (it runs while a face or hands are on screen)";
        displayed_skin_state = state;
      }
    }
  }
  {
    // Beyond Ultra status (quality_table.hpp), refreshed about twice a second.
    static thread_local std::uint64_t next_status_ms = 0u;
    const auto now = renodx::games::detroitbecomehuman::dlss::sssr::SteadyNowMs();
    if (now >= next_status_ms) {
      next_status_ms = now + 500u;
      if (auto* setting = renodx::utils::settings::FindSetting("BeyondUltraStatus"); setting != nullptr) {
        auto text = renodx::games::detroitbecomehuman::quality_table::StatusText();
        if (setting->label != text) setting->label = std::move(text);
      }
    }
  }
#endif
}

}  // namespace

#ifdef DETROIT_EFFECTS_ADDON
extern "C" __declspec(dllexport) constexpr const char* NAME =
    "RenoDX Detroit Effects";
extern "C" __declspec(dllexport) constexpr const char* DESCRIPTION =
    "Optional non-HDR effects for RenoDX Detroit (Vulkan, experimental)";
// For the core add-on's Night Vision look (Dec 3 2026): the game's scene exposure from this
// add-on's camera capture, or 0 when it has not been read in the last 2 s (loading, menus).
extern "C" __declspec(dllexport) float DgiSceneExposure() {
  namespace ssgi = renodx::games::detroitbecomehuman::dlss::ssgi;
  const std::uint64_t tick = ssgi::g_camera_tick_ms.load(std::memory_order_acquire);
  const std::uint64_t now = ssgi::NowMs();
  if (tick == 0u || now < tick || now - tick > ssgi::kCameraMaxAgeMs) return 0.f;
  return ssgi::g_scene_exposure.load(std::memory_order_relaxed);
}
// For the core add-on's Night Vision look (Dec 12 2026, band-aid items 11-12): the scene exposure of the frame DLSS / FSR
// matched by its jitter (its own S_PASS), or 0 when no frame was matched in the last 2 s (no upscaler, loading).
extern "C" __declspec(dllexport) float DgiSceneExposureFrame() {
  namespace ssgi = renodx::games::detroitbecomehuman::dlss::ssgi;
  const std::uint64_t matched = ssgi::g_frame_exposure_ms.load(std::memory_order_acquire);
  const std::uint64_t now = ssgi::NowMs();
  if (matched == 0u || now < matched || now - matched > ssgi::kCameraMaxAgeMs) return 0.f;
  return ssgi::g_frame_exposure.load(std::memory_order_relaxed);
}
// For the core add-on (Dec 3 2026): whether DGI's effects are on (Mod) or off (Vanilla: the Mod / Vanilla switch or
// key, Preset Off), so its looks, bloom and film grain follow the same switch.
extern "C" __declspec(dllexport) bool DgiModEffectsOn() { return ModEffectsOn(); }
// From the core add-on (Dec 10 2026 review): the peak brightness its tone mapper uses, for AMD frame generation.
extern "C" __declspec(dllexport) void DgiSetEffectivePeakNits(float nits) {
#ifdef DETROIT_UPSCALER_FSR
  renodx::games::detroitbecomehuman::dlss::fg_swapchain::SetEffectivePeakNits(nits);
#else
  (void)nits;
#endif
}
#else
extern "C" __declspec(dllexport) constexpr const char* NAME = "RenoDX";
extern "C" __declspec(dllexport) constexpr const char* DESCRIPTION =
    "RenoDX HDR for Detroit: Become Human (Vulkan, experimental)";
#endif

#ifdef DETROIT_RT_POC
// Greys the main window's settings that ray tracing replaces while it runs (RtReplacesSssr and the others above).
// Their values stay as set and count again when ray tracing is off. Material Colors (SSGIGameAlbedo), Coloured
// Bounce and Skip Game AO keep working with it, so they are left alone.
void GreyOutWhatRtReplaces() {
  for (auto* setting : settings) {
    if (setting == nullptr) continue;
    if (setting->value_type == renodx::utils::settings::SettingValueType::TEXT) continue;
    const std::string& key = setting->key;
    bool (*replaced)() = nullptr;
    if (key.starts_with("SSSR")) {
      replaced = &RtReplacesSssr;
    } else if (key.starts_with("SSGI") && key != "SSGIGameAlbedo") {
      replaced = &RtReplacesSsgi;
    } else if (key == "AOSource" || key == "AOQuality" || key == "AORadius" || key == "AOStrength"
               || key == "AOTemporalFilter") {
      replaced = &RtReplacesAo;
    }
    if (replaced == nullptr) continue;
    auto previous = setting->is_enabled;
    setting->is_enabled = [previous, replaced]() { return !replaced() && (previous == nullptr || previous()); };
  }
}
#endif

bool AttachAddon(HMODULE h_module) {
  // Both modules publish callback addresses that remain valid until process
  // teardown. Pin before registering either add-on with ReShade.
  HMODULE pinned_module = nullptr;
  if (!GetModuleHandleExW(
          GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS
              | GET_MODULE_HANDLE_EX_FLAG_PIN,
          reinterpret_cast<LPCWSTR>(&AttachAddon),
          &pinned_module)) {
    return false;
  }
  if (addon_attached.exchange(true, std::memory_order_acq_rel)) return true;
  addon_module = h_module;
  DisableThreadLibraryCalls(h_module);
  if (!reshade::register_addon(h_module)) {
    addon_attached.store(false, std::memory_order_release);
    return false;
  }
  // register_addon initializes ReShade's cached handle for this module. No
  // other ReShade API (including config access) is valid before this point.
  (void)addon_shared.RegisterModule();
  if (addon_shared.data == nullptr) {
    addon_attached.store(false, std::memory_order_release);
    return false;
  }
  renodx::mods::shader::allow_multiple_push_constants = true;
  renodx::mods::shader::force_pipeline_cloning = true;
  // Dec 10 2026 (release skim item 11): settings migrations first, before anything below reads DLSSMode at start (an
  // old value counted as "upscaling on" for one session: low render scale, jitter patch).
  MigrateDlssModeSettings();
#ifdef DETROIT_EFFECTS_ADDON
  // The contact pass's 10-second check line (adapter_runtime.cpp has no ReShade log of its own; Dec 2 2026).
  renodx::games::detroitbecomehuman::dlss::contact::g_log_hook = [](const char* text) {
    reshade::log::message(reshade::log::level::info, text);
  };
#endif

#ifdef DETROIT_EFFECTS_ADDON
  // Ultrawide menu crash fix (Dec 3 2026, all builds): the game's memory tidy-up leaves its shared render targets in
  // place (dlss/defrag_alias_fix.hpp). Patched here, before the game draws its first frame.
  (void)renodx::games::detroitbecomehuman::dlss::defrag_alias_fix::Install();
  // Ultrawide reticle fix (Dec 6 2026, all builds): the clue scan reticle and lock frames follow the widened HUD.
  reticle_fix::Install();
#ifdef DETROIT_TEST_TOOLS
  // Aim tests 3 and 4 (Dec 6 2026, Epic build, test build only): log the game's "Get screen position" against the
  // render camera, and its points at each ReShade screenshot.
  screen_probe::Install();
#endif
  {
    float uncap = 0.f;
    (void)reshade::get_config_value(nullptr, "renodx-preset1", "UncapFps", uncap);
    // Dec 8 2026 (code skim L5): Uncap FPS remembers the game's own frame cap (FRAME_RATE_LIMIT) when it takes over,
    // and puts it back when it is turned off (it used to stay uncapped until the player picked a limit in the game).
    if (uncap >= 0.5f) {
      float current = -1.f;
      if (ReadGraphicsOptionNumber("FRAME_RATE_LIMIT", &current) && current >= 0.f && std::abs(current - 4.f) > 0.5f) {
        reshade::set_config_value(nullptr, "renodx-preset1", "UncapFpsSavedLimit", current);
      }
      ApplyUncapFps();
    } else {
      float saved = -1.f;
      float current = -1.f;
      if (reshade::get_config_value(nullptr, "renodx-preset1", "UncapFpsSavedLimit", saved) && saved >= 0.f
          && ReadGraphicsOptionNumber("FRAME_RATE_LIMIT", &current) && std::abs(current - 4.f) < 0.5f) {
        const std::string value = std::to_string(static_cast<int>(saved + 0.5f));
        SetGraphicsOptionNumber("FRAME_RATE_LIMIT", value.c_str());
      }
      // Dec 10 2026 (release skim): the saved cap is used once, on the first start with Uncap off; if the game's cap
      // was not "Off" then (the player picked one), it is dropped too, so a later in-game "Off" is never undone.
      if (saved >= 0.f) reshade::set_config_value(nullptr, "renodx-preset1", "UncapFpsSavedLimit", -1.f);
    }
    float scale_choice = 0.f;
    (void)reshade::get_config_value(
        nullptr, "renodx-preset1", "ResolutionScalePreset", scale_choice);
    int scale_index = static_cast<int>(scale_choice + 0.5f);
    // Dec 8 2026 (code skim): with upscaling off (DLSSMode 0 = the game's own TAA) a low render scale only blurs the
    // picture, and the launcher writes "game setting" (0) then, which left an earlier low value (e.g. 0.334) in
    // GraphicOptions.JSON. Upscaling off: back to 1.0 when the preset or the game's file is below the game's own 0.7.
    float upscale_mode = -1.f;
    if (reshade::get_config_value(nullptr, "renodx-preset1", "DLSSMode", upscale_mode) && upscale_mode < 0.5f) {
      float current = 1.f;
      if (scale_index >= kFirstLowResolutionScaleIndex
          || (scale_index == 0 && ReadGraphicsOptionNumber("RESOLUTION_SCALING", &current) && current < 0.699f)) {
        scale_index = 1;
      }
    }
    ApplyResolutionScaleOverride(scale_index);
#ifdef DETROIT_UPSCALER_FSR
    // The same key and test as the Vulkan layer's startup read, so the overlay can tell
    // when the switch was changed this session (a restart applies it).
    float frame_generation_choice = 0.f;
    (void)reshade::get_config_value(
        nullptr, "renodx-preset1", "FrameGeneration", frame_generation_choice);
    frame_generation_at_startup = FrameGenerationChoice(frame_generation_choice);
    // Texture Sharpness (Dec 3 2026): only with DLSS / FSR as the anti-aliasing at start; the render scale is the
    // game's RESOLUTION_SCALING as it starts with it (after the override above).
    {
      float sharpness = 0.f;
      float aa_choice = static_cast<float>(DETROIT_DLSS_MODE_DLAA);
      (void)reshade::get_config_value(nullptr, "renodx-preset1", "TextureSharpness", sharpness);
      (void)reshade::get_config_value(nullptr, "renodx-preset1", "DLSSMode", aa_choice);
      const int sharpness_mode = std::clamp(static_cast<int>(sharpness + 0.5f), 0, 2);
      // Camera Freeze (Dec 3 2026; test tool): its hook only when switched on at start. Test build only.
#ifdef DETROIT_TEST_TOOLS
      {
        float freeze = 0.f;
        (void)reshade::get_config_value(nullptr, "renodx-preset1", "CameraFreeze", freeze);
        if (freeze >= 0.5f) (void)renodx::games::detroitbecomehuman::dlss::camera_freeze::Install();
      }
#endif
#ifdef DETROIT_RT_POC
      {
        // Wider Culling (Dec 9 2026, the RT window, Off by default): hooked only when it is on with ray tracing on at
        // start (Off = never hooked); SyncRtSettings sets the distance.
        float wider = 0.f;
        (void)reshade::get_config_value(nullptr, "renodx-preset1", "RtPocWiderCulling", wider);
        namespace cull_widen = renodx::games::detroitbecomehuman::dlss::cull_widen;
        if (cull_widen::ChoiceMetres(wider) > 0.f
            && renodx::games::detroitbecomehuman::dlss::rt_poc::ReflectionsWanted()
            && cull_widen::InstallFrustumHook()) {
          SyncRtSettings();
        }
      }
#endif
      // Jitter Pattern (Dec 3 2026): the same conditions; patched before the game draws its first frame.
      float pattern = 0.f;
      (void)reshade::get_config_value(nullptr, "renodx-preset1", "JitterPattern", pattern);
      if (pattern >= 0.5f && aa_choice >= 0.5f) {
        float render_scale = 1.f;
        if (!ReadGraphicsOptionNumber("RESOLUTION_SCALING", &render_scale)) render_scale = 1.f;
        (void)renodx::games::detroitbecomehuman::dlss::jitter_patch::Install(render_scale);
      }
      if (sharpness_mode != 0 && aa_choice >= 0.5f) {
        float render_scale = 0.f;
        if (ReadGraphicsOptionNumber("RESOLUTION_SCALING", &render_scale)) {
          renodx::games::detroitbecomehuman::dlss::texture_bias::Use(
              renodx::games::detroitbecomehuman::dlss::texture_bias::BiasFor(render_scale, sharpness_mode),
              render_scale, sharpness_mode);
        } else {
          reshade::log::message(reshade::log::level::warning,
                                "Detroit texture sharpness: the game's RESOLUTION_SCALING could not be read; off.");
        }
      }
    }
#endif
  }
  initial_extension_cache = ReadExtensionCache();
  embedded_hooks_requested_at_startup = ReadStartupEmbeddedHookRequest();
  if (embedded_hooks_requested_at_startup) {
    embedded_hooks_active.store(
        embedded_dlss::AttachEarlyHooks(
            h_module,
            initial_extension_cache,
            true),
        std::memory_order_release);
  } else {
    reshade::log::message(
        reshade::log::level::info,
        "Detroit DLAA/Retinal: lightweight Vulkan backend is not loaded; Native TAA remains active.");
  }
  renodx::games::detroitbecomehuman::dlss_bridge_client::client.SetApiProvider(
      &embedded_dlss::GetApi);
  renodx::utils::settings::on_preset_changed_callbacks.emplace_back(
      &OnAspectRatioModeChanged);
  renodx::utils::settings::on_preset_changed_callbacks.emplace_back(
      &OnDlssModeChanged);
  renodx::utils::settings::on_preset_changed_callbacks.emplace_back(
      &OnDofSettingsChanged);
  renodx::utils::settings::on_preset_changed_callbacks.emplace_back(
      &OnExperimentalMotionBlurSettingsChanged);
  renodx::utils::settings::on_preset_changed_callbacks.emplace_back(
      &OnRenderDebugSettingsChanged);
  renodx::utils::settings::on_preset_changed_callbacks.emplace_back(
      &SyncDlaaSharpening);
#ifdef DETROIT_UPSCALER_FSR
  renodx::utils::settings::on_preset_changed_callbacks.emplace_back(&SyncFsrTuning);
#endif
  renodx::utils::settings::on_preset_changed_callbacks.emplace_back(&SyncModEffects);
  reshade::register_event<reshade::addon_event::init_swapchain>(OnInitSwapchain);
  reshade::register_event<reshade::addon_event::destroy_swapchain>(OnDestroySwapchain);
  reshade::register_event<reshade::addon_event::init_effect_runtime>(OnInitEffectRuntime);
  reshade::register_event<reshade::addon_event::destroy_effect_runtime>(OnDestroyEffectRuntime);
  reshade::register_event<reshade::addon_event::destroy_device>(OnDestroyDevice);
  reshade::register_event<reshade::addon_event::present>(OnPresent);
  reshade::register_event<reshade::addon_event::reshade_open_overlay>(OnOverlayOpen);  // Dec 10 2026 review
#ifdef DETROIT_UPSCALER_FSR
  reshade::register_event<reshade::addon_event::finish_present>(OnFinishPresent);
#endif
#ifdef DETROIT_UPSCALER_FSR
  // Only with frame generation chosen at startup (Dec 2 2026 code review: it was registered
  // with FrameGeneration off too; the release rule is that nothing new is hooked then). The
  // log-only fg_probe it also feeds is off for release.
  if (frame_generation_at_startup != 0) {
    reshade::register_event<reshade::addon_event::execute_command_list>(
        OnFrameGenerationProbeSubmit);
  }
#endif
  MigrateRetinalDofSettings();  // (MigrateDlssModeSettings runs at the top of AttachAddon since Dec 10)
#ifdef DETROIT_RT_POC
  GreyOutWhatRtReplaces();
#endif
  renodx::utils::settings::Use(
      DLL_PROCESS_ATTACH, &settings, &OnPresetOff);
  temporal_capture::Use(DLL_PROCESS_ATTACH);
#ifdef DETROIT_EFFECTS_ADDON
  ssr_capture::Use(DLL_PROCESS_ATTACH);
  ao_capture::Use(DLL_PROCESS_ATTACH);
#ifdef DETROIT_TEST_TOOLS
  // Test build only: the surface capture (inactive unless DGI-surface-capture.enable sits next to the game exe). The
  // cubemap probe was removed Dec 11 2026 (rebuild Phase 6: its question was answered Nov 30; it logged nothing).
  renodx::games::detroitbecomehuman::surface_capture::Use(DLL_PROCESS_ATTACH);
#endif
#ifdef DETROIT_RT_POC
  // Ray-tracing proof of concept (research build only; needs RtPoc=1).
#if defined(DETROIT_UPSCALER_FSR) && defined(DETROIT_TEST_TOOLS)
  // Pipeline timing (Dec 7 2026, test builds; dlss/bug_watch.hpp): the game's pipeline calls through ReShade.
  reshade::register_event<reshade::addon_event::create_pipeline>(
      [](reshade::api::device*, reshade::api::pipeline_layout, uint32_t, const reshade::api::pipeline_subobject*) {
        renodx::games::detroitbecomehuman::dlss::bug_watch::NotePipelineCreateEvent();
        return false;
      });
  reshade::register_event<reshade::addon_event::init_pipeline>(
      [](reshade::api::device*, reshade::api::pipeline_layout, uint32_t, const reshade::api::pipeline_subobject*,
         reshade::api::pipeline) { renodx::games::detroitbecomehuman::dlss::bug_watch::NotePipelineInitEvent(); });
#endif
  renodx::games::detroitbecomehuman::dlss::rt_poc::Use();
  UseRtSettingsWindow();  // the "DGI Ray Tracing" window (Dec 2 pm)
  // RtPoc=4 only (the callback returns at once otherwise): the RT test label.
  reshade::register_event<reshade::addon_event::reshade_overlay>(OnRtPocOverlay);
#else
  // Material Colors (the albedo output; rt_poc::Use does this in research builds): its events, only while it is on.
  renodx::games::detroitbecomehuman::dlss::albedo_probe::Use();
#endif
#endif
  renodx::mods::shader::use_shared_pipeline_injection = true;
  renodx::mods::shader::Use(
      DLL_PROCESS_ATTACH, effect_shaders, &shader_injection);
  OnAspectRatioModeChanged();
  OnDlssModeChanged();
  OnDofSettingsChanged();
  OnExperimentalMotionBlurSettingsChanged();
  OnRenderDebugSettingsChanged();
  addon_shared.data->effects_api.store(&effects_api, std::memory_order_release);
  SyncDlaaSharpening();
#ifdef DETROIT_UPSCALER_FSR
  SyncFsrTuning();
  SyncSsgiSettings();
#endif
  SyncSssrSettings();
  SyncXegtaoSettings();
#ifdef DETROIT_RT_POC
  SyncRtSettings();  // the menu's values (the same ini keys rt_poc.cpp reads at its first use)
#endif
  // Beyond Ultra: does nothing while every setting is "Game".
  renodx::utils::settings::on_preset_changed_callbacks.emplace_back(&SyncQualityTable);
  SyncQualityTable();
#else
  renodx::utils::settings::on_preset_changed_callbacks.emplace_back(
      &OnPeakBrightnessSettingsChanged);
  renodx::utils::settings::on_preset_changed_callbacks.emplace_back(
      &SyncDlaaSharpening);
  reshade::register_event<reshade::addon_event::init_swapchain>(OnInitSwapchain);
  reshade::register_event<reshade::addon_event::destroy_swapchain>(OnDestroySwapchain);
  reshade::register_event<reshade::addon_event::present>(OnPresent);
  reshade::register_event<reshade::addon_event::reshade_open_overlay>(OnOverlayOpen);  // Dec 10 2026 review
  MigrateToneMapTypeSettings();
  renodx::utils::settings::Use(
      DLL_PROCESS_ATTACH, &settings, &OnPresetOff);
  // HDR UI replacement queries the active render targets.
  renodx::utils::swapchain::Use(DLL_PROCESS_ATTACH);
  renodx::mods::shader::Use(
      DLL_PROCESS_ATTACH, hdr_shaders, &shader_injection);
  OnPeakBrightnessSettingsChanged();
  SyncDlaaSharpening();
#endif
  return true;
}

void DetachAddon(HMODULE h_module, bool process_terminating) {
  (void)h_module;
  (void)process_terminating;
  // AttachAddon guarantees that the module is pinned before any registration.
  // DllMain therefore only records terminal state. Vulkan/ReShade/settings and
  // Detours teardown must never run while the Windows loader lock is held.
  addon_attached.store(false, std::memory_order_release);
}

BOOL APIENTRY DllMain(HMODULE h_module, DWORD reason, LPVOID reserved) {
  if (reason == DLL_PROCESS_ATTACH) {
#ifdef DETROIT_EFFECTS_ADDON
    if (embedded_dlss::IsExtensionProbeHost()) {
      DisableThreadLibraryCalls(h_module);
      return TRUE;
    }
#endif
    return AttachAddon(h_module) ? TRUE : FALSE;
  }
  if (reason == DLL_PROCESS_DETACH) DetachAddon(h_module, reserved != nullptr);
  return TRUE;
}
