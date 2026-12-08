/*
 * SPDX-License-Identifier: MIT
 *
 * FidelityFX SSSR integration, hooked on the game's SSR ray-march dispatch
 * (0xBDD97306).
 *
 * Milestone 0 (always on): tracks the descriptors bound to the dispatch and
 * logs the formats, sizes and constants of the first few dispatches.
 * Milestone 1 (overlay toggle "Replace game SSR"): records a private hi-Z
 * depth pyramid and a hierarchical trace (sssr_runtime.cpp) in place of the
 * game's dispatch, writing the same two output images. If any precondition
 * fails the game's own dispatch runs instead, so the toggle can never leave the
 * reflections empty.
 * Reflection denoiser (overlay "Reflection Denoiser: FidelityFX"): the trace also
 * writes a guide, and the game's SSR temporal filter (0x293BCBD8) later in the
 * same command buffer is replaced by the AMD FidelityFX Reflection Denoiser
 * passes, which write the game's filtered image and tile flags. Any failed
 * precondition keeps the game's filter.
 */

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <format>
#include <limits>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <unordered_map>

#include <Windows.h>

#include <include/reshade.hpp>

#include "../../../utils/command_action.hpp"
#include "../../../utils/data.hpp"
#include "embedded_bootstrap.hpp"
#include "mapped_read.hpp"
#include "sssr_bridge.hpp"
#include "sssr_state.hpp"
#include "test_tools.hpp"  // kTestLogs (Dec 3 2026)
#ifdef DETROIT_RT_POC
#include "rt_poc.hpp"  // the RT reflection pass (research builds)
#endif

namespace renodx::games::detroitbecomehuman::ssr_capture {

inline constexpr std::uint32_t kRayMarchShaderCrc = 0xBDD97306u;
inline constexpr std::uint32_t kTemporalShaderCrc = 0x293BCBD8u;  // the game's SSR temporal filter
inline constexpr std::array<std::uint32_t, 10u> kBindings = {
    0u, 1u, 2u, 3u, 5u, 6u, 10u, 16u, 17u, 52u};
inline constexpr std::array<const char*, 10u> kLabels = {
    "ColorSampler",
    "NormalSSR",
    "Depth",
    "SpecularColor(a=roughness)",
    "BlueNoiseGGX",
    "BlueNoiseJitter",
    "BaseMotionVectors",
    "ReflectedColor(out)",
    "ReflectionMV(out)",
    "sCB(b52)"};
inline constexpr std::uint32_t kMaximumLogs = 4u;

struct Slot {
  reshade::api::descriptor_type type = reshade::api::descriptor_type::sampler;
  reshade::api::resource_view view = {0u};
  reshade::api::buffer_range buffer = {};
  bool valid = false;
};

struct Table {
  std::array<Slot, kBindings.size()> slots = {};
};

// Dec 3 2026 (review item 16, lighter descriptor tracking): a cheaper hash for the set map, which is looked up
// for the game's descriptor writes. MSVC's std::hash<uint64_t> hashes the handle one byte at a time (eight
// multiplies, each waiting for the last); this is MurmurHash3's 64-bit finalizer (two multiplies), which still
// mixes every bit of the handle into the low bits the map's buckets use. Only the speed changes: nothing
// walks the map in order, every use is find() or [].
struct TableHandleHash {
  [[nodiscard]] std::size_t operator()(std::uint64_t handle) const noexcept {
    handle ^= handle >> 33u;
    handle *= 0xFF51AFD7ED558CCDull;
    handle ^= handle >> 33u;
    handle *= 0xC4CEB9FE1A85EC53ull;
    handle ^= handle >> 33u;
    return static_cast<std::size_t>(handle);
  }
};

struct __declspec(uuid("3f1c9a52-6d0e-4b7a-9a41-5b7d2c0e8a13")) DeviceData {
  std::shared_mutex mutex;
  std::unordered_map<std::uint64_t, Table, TableHandleHash> tables;
  std::size_t next_growth_log = 1024u;  // NoteTableGrowth (test builds)
};

inline std::atomic_uint32_t log_count = 0u;
#ifdef DETROIT_RT_POC
// The RT world camera (the anchor) from last frame to this one (UpdateCacheCamera, NoteWorldMotion):
// move in micrometres, turn in millidegrees, known only when both frames had that camera. At the
// game's own reflection resets the SSR constants report no motion at all (Dec 1: the camera chain
// read "still" at every one), so only this tells a real camera jump from a false reset.
inline std::atomic_uint32_t g_world_move_um = 0u;
inline std::atomic_uint32_t g_world_turn_mdeg = 0u;
inline std::atomic_bool g_world_motion_known = false;
// A real cut for the RT pass's denoiser: the exact camera moved over 0.5 m or turned over 20 deg in
// one frame (walking is ~5 cm and a quick turn a few degrees per frame at ~35 fps).
inline constexpr std::uint32_t kRtCutMoveUm = 500000u;
inline constexpr std::uint32_t kRtCutTurnMdeg = 20000u;
#endif
inline std::atomic_uint64_t last_shape_key = 0u;

// The command buffer recording whose trace wrote the denoiser guide (0 = none).
// The game reuses command buffers every frame, so the recording generation is
// compared too: the denoiser only ever pairs with this recording's trace.
inline std::atomic_uint64_t g_denoise_trace_command_buffer = 0u;
inline std::atomic_uint64_t g_denoise_trace_generation = 0u;

inline void ClearDenoiseTrace() {
  g_denoise_trace_command_buffer.store(0u, std::memory_order_relaxed);
  g_denoise_trace_generation.store(0u, std::memory_order_relaxed);
}

inline void Log(reshade::log::level level, const std::string& message) {
  reshade::log::message(level, ("Detroit SSR probe: " + message).c_str());
}

// Test builds (Dec 7 2026, review leftover "descriptor-table maps never shrink"): ReShade has no event for the game
// freeing descriptor sets, so entries are never removed. Vulkan reuses a freed set's handle, so the map should level
// off at the most sets alive at once. A log line each time the map doubles (from 1024) shows whether it does.
inline void NoteTableGrowth(DeviceData* data) {
  if constexpr (!renodx::games::detroitbecomehuman::kTestLogs) return;
  if (data->tables.size() < data->next_growth_log) return;
  data->next_growth_log *= 2u;
  Log(reshade::log::level::info,
      std::format("descriptor table map grew to {} entries (test build; logged at each doubling).", data->tables.size()));
}

// Publishes the denoiser state for the overlay and logs each change (capped).
inline void SetDenoiseState(dlss::sssr::DenoiseState state, const char* detail = nullptr) {
  using dlss::sssr::DenoiseState;
  const auto code = static_cast<std::uint32_t>(state);
  const auto previous = dlss::sssr::g_denoise_state.exchange(code, std::memory_order_relaxed);
  static std::atomic_uint32_t logged = 0u;
  // Test build only (Dec 3 2026): the plain on / off changes. Problems (the warning states) are logged in every build.
  const bool problem = state != DenoiseState::kActive && state != DenoiseState::kOff;
  if (previous != code && (problem || renodx::games::detroitbecomehuman::kTestLogs)
      && logged.fetch_add(1u, std::memory_order_relaxed) < 50u) {
    std::string message = dlss::sssr::DenoiseStateText(state);
    if (detail != nullptr) message += std::string(" - ") + detail;
    Log(state == DenoiseState::kActive || state == DenoiseState::kOff ? reshade::log::level::info
                                                                       : reshade::log::level::warning,
        message);
  }
}

// Dec 3 2026 (review item 16): binding -> slot through a 64-entry table built at compile time, in place of a
// search of kBindings that ran twice for each of the game's descriptor writes. The static_asserts prove the
// table gives exactly what that search (std::find over kBindings) gave, for every binding.
inline constexpr std::uint8_t kNoSlot = 0xFFu;
inline constexpr std::uint32_t kSlotLookupSize = 64u;
static_assert(*std::max_element(kBindings.begin(), kBindings.end()) < kSlotLookupSize);
static_assert(kBindings.size() < kNoSlot);

[[nodiscard]] constexpr std::array<std::uint8_t, kSlotLookupSize> MakeSlotLookup() {
  std::array<std::uint8_t, kSlotLookupSize> lookup = {};
  for (auto& slot : lookup) slot = kNoSlot;
  for (std::size_t i = 0u; i < kBindings.size(); ++i) {
    // The first match wins, as with std::find (kBindings has no repeats anyway).
    if (lookup[kBindings[i]] == kNoSlot) lookup[kBindings[i]] = static_cast<std::uint8_t>(i);
  }
  return lookup;
}
inline constexpr std::array<std::uint8_t, kSlotLookupSize> kSlotOfBinding = MakeSlotLookup();

[[nodiscard]] constexpr bool SlotLookupMatchesSearch() {
  for (std::uint32_t binding = 0u; binding < kSlotLookupSize; ++binding) {
    const auto found = std::find(kBindings.begin(), kBindings.end(), binding);
    const std::size_t expected = found == kBindings.end()
                                     ? std::size_t{kNoSlot}
                                     : static_cast<std::size_t>(found - kBindings.begin());
    if (std::size_t{kSlotOfBinding[binding]} != expected) return false;
  }
  return true;
}
static_assert(SlotLookupMatchesSearch());

[[nodiscard]] constexpr std::optional<std::size_t> IndexOf(std::uint32_t binding) {
  // Bindings from 64 up: none is tracked (the first static_assert above), as the search found.
  if (binding >= kSlotLookupSize || kSlotOfBinding[binding] == kNoSlot) return std::nullopt;
  return static_cast<std::size_t>(kSlotOfBinding[binding]);
}

[[nodiscard]] inline Slot ReadSlot(
    reshade::api::device* device,
    const reshade::api::descriptor_table_update& update) {
  Slot slot = {.type = update.type};
  if (update.count == 0u || update.descriptors == nullptr) {
    dlss::embedded::DynamicConstantBufferBinding binding = {};
    if (device != nullptr && update.binding == 52u
        && static_cast<std::uint32_t>(update.type) == 8u
        && dlss::embedded::GetCurrentDynamicConstantBufferBinding(
            device->get_native(), update.table.handle, &binding)) {
      slot.buffer = {
          .buffer = reshade::api::resource{binding.buffer},
          .offset = binding.offset,
          .size = binding.range};
      slot.valid = binding.buffer != 0u;
    }
    return slot;
  }
  switch (update.type) {
    case reshade::api::descriptor_type::sampler_with_resource_view:
      slot.view = static_cast<const reshade::api::sampler_with_resource_view*>(
                      update.descriptors)[0u]
                      .view;
      slot.valid = slot.view.handle != 0u;
      break;
    case reshade::api::descriptor_type::shader_resource_view:
    case reshade::api::descriptor_type::unordered_access_view:
    case reshade::api::descriptor_type::buffer_shader_resource_view:
    case reshade::api::descriptor_type::buffer_unordered_access_view:
      slot.view = static_cast<const reshade::api::resource_view*>(
          update.descriptors)[0u];
      slot.valid = slot.view.handle != 0u;
      break;
    case reshade::api::descriptor_type::constant_buffer:
      slot.buffer = static_cast<const reshade::api::buffer_range*>(
          update.descriptors)[0u];
      slot.valid = slot.buffer.buffer.handle != 0u;
      break;
    default:
      if (static_cast<std::uint32_t>(update.type) == 8u) {
        slot.buffer = static_cast<const reshade::api::buffer_range*>(
            update.descriptors)[0u];
        slot.valid = slot.buffer.buffer.handle != 0u;
      }
      break;
  }
  return slot;
}

inline void OnInitDevice(reshade::api::device* device) {
  renodx::utils::data::Create<DeviceData>(device);
}
inline void OnDestroyDevice(reshade::api::device* device) {
  renodx::utils::data::Delete<DeviceData>(device);
}

// Dec 3 2026 (review item 16): a descriptor write this file keeps. The same test the loop in OnUpdateTables
// makes, so the early-out below skips only calls where that loop would have changed nothing.
[[nodiscard]] inline bool IsTrackedUpdate(const reshade::api::descriptor_table_update& update) {
  return update.array_offset == 0u && update.table.handle != 0u && IndexOf(update.binding).has_value();
}

// Dec 3 2026 (review item 16): a descriptor copy this file keeps. The same test the loop in OnCopyTables makes.
[[nodiscard]] inline bool IsTrackedCopy(const reshade::api::descriptor_table_copy& copy) {
  return copy.source_array_offset == 0u && copy.dest_array_offset == 0u && copy.count != 0u
         && IndexOf(copy.source_binding).has_value() && IndexOf(copy.dest_binding).has_value();
}

inline bool OnUpdateTables(
    reshade::api::device* device,
    std::uint32_t count,
    const reshade::api::descriptor_table_update* updates) {
  if (device == nullptr || count == 0u || updates == nullptr) return false;
  // No device data lookup and no lock unless at least one write is kept (Dec 3 2026: the check now also
  // skips writes to set 0, which the loop below never kept, and stops at the first kept write).
  bool relevant = false;
  for (std::uint32_t i = 0u; i < count && !relevant; ++i) relevant = IsTrackedUpdate(updates[i]);
  if (!relevant) return false;
  auto* data = renodx::utils::data::Get<DeviceData>(device);
  if (data == nullptr) return false;
  const std::unique_lock lock(data->mutex);
  // Dec 3 2026 (review item 16): a set's writes usually come back to back (one per binding; a template update
  // is always one set), so the set is looked up in the map once per run of writes, not once per write. The
  // kept pointer is the entry tables[handle] would return: entries never move (rehashing an unordered_map
  // keeps references valid) and nothing removes one while the lock is held.
  std::uint64_t cached_handle = 0u;
  Table* cached = nullptr;
  for (std::uint32_t i = 0u; i < count; ++i) {
    const auto& update = updates[i];
    if (update.array_offset != 0u || update.table.handle == 0u) continue;
    const auto index = IndexOf(update.binding);
    if (!index.has_value()) continue;
    if (cached == nullptr || update.table.handle != cached_handle) {
      cached = &data->tables[update.table.handle];
      cached_handle = update.table.handle;
    }
    cached->slots[*index] = ReadSlot(device, update);
  }
  NoteTableGrowth(data);
  return false;
}

inline bool OnCopyTables(
    reshade::api::device* device,
    std::uint32_t count,
    const reshade::api::descriptor_table_copy* copies) {
  if (device == nullptr || count == 0u || copies == nullptr) return false;
  // Dec 3 2026 (review item 16): the lock used to be taken for every call with copies, even when none is between
  // bindings this file tracks. Now only when the loop below keeps at least one copy.
  bool relevant = false;
  for (std::uint32_t i = 0u; i < count && !relevant; ++i) relevant = IsTrackedCopy(copies[i]);
  if (!relevant) return false;
  auto* data = renodx::utils::data::Get<DeviceData>(device);
  if (data == nullptr) return false;
  const std::unique_lock lock(data->mutex);
  for (std::uint32_t i = 0u; i < count; ++i) {
    const auto& copy = copies[i];
    if (copy.source_array_offset != 0u || copy.dest_array_offset != 0u
        || copy.count == 0u) {
      continue;
    }
    const auto src = IndexOf(copy.source_binding);
    const auto dst = IndexOf(copy.dest_binding);
    if (!src.has_value() || !dst.has_value()) continue;
    Slot slot = {};
    const auto found = data->tables.find(copy.source_table.handle);
    if (found != data->tables.end()) slot = found->second.slots[*src];
    data->tables[copy.dest_table.handle].slots[*dst] = slot;
  }
  NoteTableGrowth(data);
  return false;
}

[[nodiscard]] inline std::string Describe(
    reshade::api::device* device, const Slot& slot) {
  if (!slot.valid) return "unbound";
  if (slot.view.handle == 0u) {
    return std::format(
        "buffer=0x{:X} offset={} size={} type={}",
        slot.buffer.buffer.handle,
        slot.buffer.offset,
        slot.buffer.size,
        static_cast<std::uint32_t>(slot.type));
  }
  const auto resource = device->get_resource_from_view(slot.view);
  if (resource.handle == 0u) return "view without resource";
  const auto rd = device->get_resource_desc(resource);
  const auto vd = device->get_resource_view_desc(slot.view);
  return std::format(
      "image=0x{:X} type={} {}x{}x{} levels={} res_fmt={} view_fmt={} "
      "view_type={} mip={}+{} layer={}",
      resource.handle,
      static_cast<std::uint32_t>(rd.type),
      rd.texture.width,
      rd.texture.height,
      static_cast<std::uint32_t>(rd.texture.depth_or_layers),
      static_cast<std::uint32_t>(rd.texture.levels),
      static_cast<std::uint32_t>(rd.texture.format),
      static_cast<std::uint32_t>(vd.format),
      static_cast<std::uint32_t>(vd.type),
      vd.texture.first_level,
      vd.texture.level_count,
      vd.texture.first_layer);
}

#ifdef DETROIT_RT_POC
// RTAO probe 4 (Dec 2, log only): hands the game's motion-vector image (binding 10, BaseMotionVectors, of
// this SSR dispatch) to rt_poc, which watches for the render passes that draw into it.
inline void NoteGameMotionVectors(reshade::api::command_list* cmd_list, reshade::api::device* device) {
  dlss::embedded::CommandRecordingMetadata metadata = {};
  if (!dlss::embedded::GetCommandRecordingMetadata(cmd_list->get_native(), &metadata)
      || metadata.descriptor_set == 0u) {
    return;
  }
  auto* data = renodx::utils::data::Get<DeviceData>(device);
  if (data == nullptr) return;
  reshade::api::resource_view view = {0u};
  {
    const std::shared_lock lock(data->mutex);
    const auto found = data->tables.find(metadata.descriptor_set);
    if (found == data->tables.end()) return;
    const auto& slot = found->second.slots[*IndexOf(10u)];
    if (!slot.valid) return;
    view = slot.view;
  }
  if (view.handle == 0u) return;
  const auto resource = device->get_resource_from_view(view);
  if (resource.handle == 0u) return;
  const auto desc = device->get_resource_desc(resource);
  dlss::rt_poc::NoteMotionVectorImage(resource.handle, desc.texture.width, desc.texture.height,
                                      static_cast<std::uint32_t>(desc.texture.format));
}
#endif

struct RayMarchCallback {
  using Result = renodx::utils::command_action::CallbackResult<
      renodx::utils::command_action::CommandContext<
          renodx::utils::command_action::DispatchArguments>>;
  using Context = renodx::utils::command_action::CommandContext<
      renodx::utils::command_action::DispatchArguments>;

  [[nodiscard]] Result operator()(Context& context) const {
    if (context.cmd_list == nullptr) return {};
    auto* device = context.cmd_list->get_device();
    if (device == nullptr
        || device->get_api() != reshade::api::device_api::vulkan) {
      return {};
    }
#ifdef DETROIT_RT_POC
    if (dlss::rt_poc::ReflectionsWanted()) NoteGameMotionVectors(context.cmd_list, device);  // RTAO probe 4
    // The RT reflection pass (research builds): its own pass at this hook, SSSR on or off.
    if (const int rt_view = dlss::rt_poc::ReflectionPassView(); rt_view != 0) {
      return RtFrame(context, device, rt_view, dlss::sssr::g_replace.load(std::memory_order_relaxed));
    }
    // Reflections Shown = Game's Own with RT GI, RTAO or RT shadows on (Dec 4 2026, the author: "all features need to run
    // independent of each other"): the reflections as below, plus the RT pass as a support pass (rt_mode 3).
    if (dlss::rt_poc::RtSupportPassWanted()) {
      return SupportFrame(context, device, dlss::sssr::g_replace.load(std::memory_order_relaxed));
    }
#endif
    if (!dlss::sssr::g_replace.load(std::memory_order_relaxed)) {
#ifdef DETROIT_RT_POC
      // RT on but the game's own reflections shown this frame (the F7 set's screen-space shot): the RT
      // world camera still takes this frame's motion. Without it the chain missed ~24 frames per set,
      // slipped by up to 0.46 deg and had to re-sync afterwards (Dec 1 test 6). SSSR's paths (Replace)
      // update it themselves.
      if (dlss::rt_poc::ReflectionsWanted()) FollowCameraOnly(context, device);
#endif
      ClearDenoiseTrace();
      dlss::sssr::g_status.store(
          static_cast<std::uint32_t>(dlss::sssr::Status::kOff), std::memory_order_relaxed);
      if (log_count.load(std::memory_order_relaxed) < kMaximumLogs) {
        LogProbe(context, device);
      }
      return {};
    }
    if (dlss::sssr::g_split_percent.load(std::memory_order_relaxed) > 0) {
      // Compare mode: let the game's ray march run, then trace over the right side.
      ClearDenoiseTrace();  // the game's filters keep both halves comparable
      Result result = {};
      result.post_callback = &PostCompare;
      return result;
    }
    return Replace(context, device);
  }

 private:
  static void PostCompare(Context& context, const void* /*data*/) {
    if (context.cmd_list == nullptr) return;
    auto* device = context.cmd_list->get_device();
    if (device == nullptr) return;
    (void)Replace(context, device);  // on failure the game's full result simply stays
  }

  // Keeps the game's dispatch and records why (shown in the overlay, logged once).
  [[nodiscard]] static Result Fallback(dlss::sssr::FallbackReason reason) {
    using dlss::sssr::FallbackReason;
    ClearDenoiseTrace();
    dlss::sssr::g_fallback_reason.store(
        static_cast<std::uint32_t>(reason), std::memory_order_relaxed);
    dlss::sssr::g_status.store(
        static_cast<std::uint32_t>(dlss::sssr::Status::kGameFallback),
        std::memory_order_relaxed);
    static std::atomic_uint32_t last_logged = UINT32_MAX;
    const auto code = static_cast<std::uint32_t>(reason);
    if (last_logged.exchange(code, std::memory_order_relaxed) != code) {
      Log(reshade::log::level::warning,
          std::string("SSSR not used: ")
              + dlss::sssr::StatusText(dlss::sssr::Status::kGameFallback, reason));
    }
    return {};
  }

#ifdef DETROIT_RT_POC
  // The game's exact camera (view -> world, column-major, metres) this frame, or nullptr: publishes
  // how far it moved and turned since the last frame (g_world_*). Called once per frame from
  // UpdateCacheCamera, under its lock.
  static void NoteWorldMotion(const float* inv_view, std::uint64_t now) {
    static float last[16] = {};
    static std::uint64_t last_ms = 0u;  // 0 = no exact camera last frame
    bool known = false;
    double move = 0.0;
    double turn = 0.0;
    if (inv_view != nullptr && last_ms != 0u && now >= last_ms && now - last_ms <= 200u) {
      const double dx = static_cast<double>(inv_view[12]) - last[12];
      const double dy = static_cast<double>(inv_view[13]) - last[13];
      const double dz = static_cast<double>(inv_view[14]) - last[14];
      move = std::sqrt(dx * dx + dy * dy + dz * dz);
      // Rotation angle between the two frames: trace(R_last^T R_now) = 1 + 2 cos(angle).
      double trace = 0.0;
      for (int column = 0; column < 3; ++column) {
        for (int row = 0; row < 3; ++row) {
          trace += static_cast<double>(last[column * 4 + row]) * inv_view[column * 4 + row];
        }
      }
      const double cosine = std::clamp((trace - 1.0) * 0.5, -1.0, 1.0);
      turn = std::acos(cosine) * (180.0 / 3.14159265358979323846);
      known = std::isfinite(move) && std::isfinite(turn);
    }
    if (inv_view != nullptr) {
      std::memcpy(last, inv_view, sizeof(last));
      last_ms = now;
    } else {
      last_ms = 0u;
    }
    g_world_move_um.store(known ? static_cast<std::uint32_t>(std::min(move * 1.0e6, 4.0e9)) : 0u,
                          std::memory_order_relaxed);
    g_world_turn_mdeg.store(known ? static_cast<std::uint32_t>(std::min(turn * 1000.0, 4.0e9)) : 0u,
                            std::memory_order_relaxed);
    g_world_motion_known.store(known, std::memory_order_relaxed);
  }
#endif

  // Reflection cache: chain this frame's view -> last frame's view transform
  // into the cache-space camera and publish it for the runtime.
  static void UpdateCacheCamera(const float* view_to_prev) {
    static std::mutex mutex;
    static dlss::sssr::CameraChain chain;
    static std::uint32_t logged = 0u;
    static std::uint32_t status_logged = 0u;
    static std::uint32_t resets = 0u;
    static std::uint64_t next_status_ms = 0u;
    const std::uint64_t now = dlss::sssr::SteadyNowMs();
    const std::lock_guard lock(mutex);
#ifdef DETROIT_RT_POC
    dlss::rt_poc::BeginCameraCheck();
#endif
    const auto reset = chain.Update(view_to_prev, now);
    float view[16];
    float inv_view[16];
    chain.Get(view, inv_view);
    // While the reflection cache is on, its space is the game's world space where the game's
    // exact camera is known (WorldAnchor, sssr_state.hpp); the chain still spots the cuts.
    static dlss::sssr::WorldAnchor anchor;
    static bool anchor_was_active = false;
    static std::uint32_t anchor_logged = 0u;
    dlss::sssr::WorldAnchor::Result anchored;
#ifdef DETROIT_RT_POC
    // The RT pass's colour memory lives in world space too (RtPoc=4, whatever SSSR's cache does).
    const bool anchor_wanted = dlss::sssr::g_cache_enabled.load(std::memory_order_relaxed)
                               || dlss::rt_poc::ReflectionsWanted();
#else
    const bool anchor_wanted = dlss::sssr::g_cache_enabled.load(std::memory_order_relaxed);
#endif
    if (anchor_wanted) {
      float game_view[16];
      float game_inv_view[16];
#ifdef DETROIT_RT_POC
      // RT builds (Dec 4 2026, the author: reflections "pop in/out", "everywhere"): of the matching snapshots, the one that
      // is the chained camera wins. With a still camera the game's other views that hold still match too; the newest
      // was another view's camera on about a third of the frames at his glass wall (35-44 "jumps" per 5 s, frozen and
      // paused), and each moved the remembered scenery away for a frame.
      double prefer[16];
      const bool have_prefer = anchor.Predict(view_to_prev, prefer);
      bool exact =
          dlss::embedded::GameCameraForSsrFrame(view_to_prev, game_view, game_inv_view, have_prefer ? prefer : nullptr);
#else
      bool exact = dlss::embedded::GameCameraForSsrFrame(view_to_prev, game_view, game_inv_view);
#endif
      // (Research builds until the Dec 2 2026 merge; all builds since, for the reflection cache too: the code review
      // found the release cache following a neighbour frame's camera. The counters and the RT memory resets stay
      // research-only.)
      // The RT world camera is CHAINED from this frame's own motion (Dec 1 flicker hunt: the ghost
      // scenery flickered). GameCameraForSsrFrame only compares the frame's motion with each
      // snapshot's (within 2e-3 / 5 mm) and returns the newest that fits, so with a still or smoothly
      // moving camera it returns a neighbour frame's snapshot (2-22 % of gameplay frames, up to 13 cm /
      // 1.1 deg off). Every such camera moved all ghosts for a frame and, through the 2 cm keys of
      // objects with far pivots, left displaced copies of on-screen objects. The chained camera (last
      // frame's x this view -> last view) is this frame's camera up to a fixed offset of the space,
      // which is harmless; snapping to a snapshot because it is "close" is not (a first check with
      // 2 mm / 0.02 deg still stepped the space while standing still). So a snapshot is used only
      // when there is no camera to chain from (first frame, gap) or it is a jump (over 0.5 m or
      // 20 deg from the chained one: a cut, a teleport), or as a re-sync: the game can move the camera
      // without saying so in the SSR constants (Dec 1: 26.5 cm after a pause, at one of its
      // reflection resets), and the chain is then off for good. A wrong (neighbour frame's) snapshot
      // is off for a frame; after such a move every snapshot is off by the same amount, i.e. the
      // snapshots follow the frame's motion from one to the next while the chain disagrees. Three
      // such frames in a row: the snapshot is taken. The counters say how often each case happened.
      static double last_snapshot[16] = {};  // the last frame's matched snapshot (view -> world)
      static bool last_snapshot_valid = false;
      // Frames since the chain last agreed with a snapshot (or took one): how long it may have been off.
      static std::uint32_t since_same = 0u;
      bool follows = false;  // this snapshot = the last one moved by this frame's motion
      const auto camera_difference = [](const double* a, const float* b, double* move, double* turn) {
        const double dx = static_cast<double>(b[12]) - a[12];
        const double dy = static_cast<double>(b[13]) - a[13];
        const double dz = static_cast<double>(b[14]) - a[14];
        *move = std::sqrt(dx * dx + dy * dy + dz * dz);
        // Rotation difference, linear in the angle (the acos of a trace has a floor of ~0.02 deg for
        // float32 matrices): |R_b - R_a| (Frobenius) = sqrt(2) x angle.
        double sum = 0.0;
        for (int column = 0; column < 3; ++column) {
          for (int row = 0; row < 3; ++row) {
            const double d = static_cast<double>(b[column * 4 + row]) - a[column * 4 + row];
            sum += d * d;
          }
        }
        *turn = std::sqrt(sum * 0.5) * 57.29577951308232;
      };
      if (exact && last_snapshot_valid && reset == dlss::sssr::CameraChain::Reset::kNone) {
        double motion[16];
        double expected[16];
        for (int i = 0; i < 16; ++i) motion[i] = static_cast<double>(view_to_prev[i]);
        dlss::sssr::CameraChain::Multiply(last_snapshot, motion, expected);
        double move = 0.0;
        double turn = 0.0;
        camera_difference(expected, game_inv_view, &move, &turn);
        follows = move <= 0.0003 && turn <= 0.002;
      }
      last_snapshot_valid = exact;
      if (exact) {
        for (int i = 0; i < 16; ++i) last_snapshot[i] = static_cast<double>(game_inv_view[i]);
      }
      if (reset == dlss::sssr::CameraChain::Reset::kNone) {
        static std::uint32_t chained_run = 0u;  // frames in a row chained
        static std::uint32_t resync_run = 0u;   // frames in a row: snapshots follow the motion, the chain is off
        double predicted[16];
        if (anchor.Predict(view_to_prev, predicted)) {
          if (!exact) {
            ++chained_run;
            ++since_same;
#ifdef DETROIT_RT_POC
            dlss::rt_poc::NoteCameraCheck(4u, 0.0, 0.0, chained_run);
#endif
          } else {
            double off_move = 0.0;
            double off_turn = 0.0;
            camera_difference(predicted, game_inv_view, &off_move, &off_turn);
            double frame_sum = 0.0;
            for (int column = 0; column < 3; ++column) {
              for (int row = 0; row < 3; ++row) {
                const double f = static_cast<double>(view_to_prev[column * 4 + row]) - (column == row ? 1.0 : 0.0);
                frame_sum += f * f;
              }
            }
            const double frame_turn = std::sqrt(frame_sum * 0.5) * 57.29577951308232;
            const double frame_move = chain.LastMove();
            const bool same = off_move <= 0.0003 && off_turn <= 0.002;
#ifdef DETROIT_RT_POC
            // RT builds (Dec 4 2026): a jump is taken only when it is confirmed: the snapshot follows the last frame's,
            // which was far off too. A lone far snapshot is another view's camera (as a lone disagreeing one is a
            // wrong snapshot, below); that frame keeps the chain and stores nothing. A real cut waits one frame.
            static bool jump_waiting = false;
            // Dec 4 2026 night (the author's frozen camera: "jumps" of 15.87 m / 81 deg every 25-45 s, each confirmed one
            // restarting RTAO, RT GI and the RT denoiser and moving the RT world to that camera, while frame
            // generation's camera chain never broke; at 16 fps and in slow capture frames the followed camera's own
            // snapshot was often not taken yet or over 100 ms old): a far snapshot that the game kept before the
            // followed camera's latest one is another view it draws beside this camera (its own camera while frozen,
            // a menu's view), not a cut: the chain is kept, nothing is held or restarted. At a real cut the new camera
            // appears only after the old one's last snapshot, so it is held and confirmed as before. The followed
            // camera's snapshots of the last few frames: within 6 frames' motion (2 cm / 0.2 deg more), at most half
            // the jump threshold.
            // A second such frame in a row needs the followed camera seen again since the first: after a switch to a
            // view the game already drew beside it (leaving Camera Freeze, a menu) it is not, and that frame is held
            // and the next confirmed as at any cut (one frame later than a cut to a new camera).
            static std::uint64_t other_view_order = 0u;  // capture order at the last frame's other-view decision
            const bool far_raw = off_move > 0.5 || off_turn > 20.0;
            dlss::embedded::OtherViewCheck other_check = {};
            const bool other_view =
                far_raw
                && dlss::embedded::CameraIsOtherView(predicted, std::min(0.25, 6.0 * frame_move + 0.02),
                                                     std::min(10.0, 6.0 * frame_turn + 0.2), game_inv_view,
                                                     other_view_order, &other_check);
            other_view_order = other_view ? other_check.captures_now : 0u;
            if (other_view) {
              dlss::rt_poc::NoteCameraOtherView(off_move, off_turn, other_check.followed_snapshots,
                                                other_check.candidate_snapshots, other_check.candidate_lead,
                                                other_check.followed_captures_ago, other_check.followed_age_ms,
                                                other_check.candidate_age_ms);
            }
            const bool far_off = far_raw && !other_view;
            const bool jump = far_off && jump_waiting && follows;
            const bool jump_held = far_off && !jump;
            if (jump) dlss::sssr::g_jump_confirmed_ms.store(dlss::sssr::SteadyNowMs(), std::memory_order_release);
            jump_waiting = jump_held;
            if (jump_held) {
              dlss::rt_poc::NoteCameraUncertain(off_move, off_turn);
              dlss::rt_poc::NoteCameraJumpHeld();  // RTAO: no trace with this camera (Dec 4 2026)
            }
#else
            const bool jump = off_move > 0.5 || off_turn > 20.0;
            constexpr bool other_view = false;
#endif
            // Off by about one frame's motion: another frame's camera.
            const bool one_frame = std::abs(off_move - frame_move) <= 0.25 * frame_move + 0.0003
                                   && std::abs(off_turn - frame_turn) <= 0.25 * frame_turn + 0.002;
            // Re-sync after 3 such frames, or after 2 when the gap is far more than the frame's own motion
            // (over twice it + 1 cm / 0.1 deg): a snapshot one or two frames stale is off by about one or
            // two frames' motion, so only a real unreported move (or missed frames) passes. Our own rule
            // (the sources have no camera chain); it shortens the uncertain frames by one.
            static std::uint32_t resync_clear_run = 0u;
            // Another view's snapshot (RT builds) is no sign that the chain is off: it never leads to a re-sync.
            const bool candidate = !same && !jump && follows && !other_view;
            const bool clear_gap = off_move > 2.0 * frame_move + 0.01 || off_turn > 2.0 * frame_turn + 0.1;
            resync_run = candidate ? resync_run + 1u : 0u;
            resync_clear_run = (candidate && clear_gap) ? resync_clear_run + 1u : 0u;
            const bool resync = resync_run >= 3u || resync_clear_run >= 2u;
            if (resync) {
              resync_run = 0u;
              resync_clear_run = 0u;
            }
            // The chained camera may be off only when the snapshot both disagrees and follows the last
            // one (a real move the frame's motion did not report); a lone disagreeing snapshot is a wrong
            // snapshot (Dec 1 source-check test: 4-16 per 5 s, never followed by a re-sync). The re-sync
            // frame itself takes the snapshot: not uncertain.
#ifdef DETROIT_RT_POC
            if (candidate && !resync) dlss::rt_poc::NoteCameraUncertain(off_move, off_turn);
#endif
            since_same = (same || jump) ? 0u : since_same + 1u;
            // What was stored while the chain agreed with the game's camera is in the game's world, and a
            // re-sync goes back to that world: it only ends the few frames the chain was off (the game
            // moved the camera without saying so, or the chain missed frames). Until Dec 1 (test 6) every
            // re-sync over 2 cm / 0.1 deg also cleared the colour memory and the remembered scenery; each
            // F7 set slipped the chain by up to 0.46 deg and so wiped both. They start again only when
            // the chain went unconfirmed for longer (kResyncWipeFrames): then much may have been stored
            // in a shifted world.
            constexpr std::uint32_t kResyncWipeFrames = 30u;
            if (resync && since_same > kResyncWipeFrames && (off_move > 0.02 || off_turn > 0.1)) {
#ifdef DETROIT_RT_POC
              dlss::rt_poc::RequestReflectionMemoryReset();
              dlss::rt_poc::RequestReflectionGhostReset();
#endif
              // SSSR's reflection cache holds positions of that shifted space too (Dec 2 2026 merge).
              dlss::sssr::g_cache_reset_request.store(true, std::memory_order_release);
            }
            if (resync) since_same = 0u;
            if (!jump && !resync) {
              exact = false;
              ++chained_run;
            } else {
              chained_run = 0u;
            }
#ifdef DETROIT_RT_POC
            dlss::rt_poc::NoteCameraCheck(
                resync ? 5u : (same ? 0u : (jump ? 3u : (other_view ? 6u : (one_frame ? 1u : 2u)))), off_move,
                off_turn, chained_run);
#else
            (void)one_frame;
#endif
          }
        }
      } else if (exact) {
        since_same = 0u;  // a chain restart takes the snapshot
      }
      anchored = anchor.Update(exact ? game_inv_view : nullptr, view_to_prev, reset, now);
      if (anchored.active) anchor.Get(view, inv_view);
    } else {
      anchored = anchor.Update(nullptr, nullptr, dlss::sssr::CameraChain::Reset::kInvalid, now);
    }
#ifdef DETROIT_RT_POC
    // The RT world camera's own motion since the last frame (the anchor's: chained, or a snapshot at a
    // jump), for the RT denoiser at the game's reflection resets: a jump there is a real cut.
    NoteWorldMotion(anchored.active ? inv_view : nullptr, now);
#endif
    if (anchored.active != anchor_was_active && anchor_logged < 10u) {
      ++anchor_logged;
      Log(reshade::log::level::info,
          anchored.active ? "SSSR cache: anchored to the game's camera (world space); camera cuts keep the cache."
                          : "SSSR cache: no game camera match; the cache follows the camera chain (it restarts at cuts).");
    }
    const bool anchor_changed = anchored.active != anchor_was_active;
    anchor_was_active = anchored.active;
    if (reset != dlss::sssr::CameraChain::Reset::kNone) {
      ++resets;
      dlss::sssr::g_denoise_reset_request.store(true, std::memory_order_release);
    }
    // The cache restarts when its space changes: every chain restart in chain space; in world
    // space only after a gap, a teleport or when anchoring starts or ends.
    const bool cache_restart = anchored.active
                                   ? anchored.space_reset
                                   : (reset != dlss::sssr::CameraChain::Reset::kNone || anchored.space_reset);
    if (cache_restart) dlss::sssr::g_cache_reset_request.store(true, std::memory_order_release);
#ifdef DETROIT_RT_POC
    // The RT pass's colour memory is keyed by position in this space. In world space (anchored) a
    // gap, a camera cut or a teleport leaves positions valid: it restarts only when the space itself
    // changes (anchoring starts or ends) or, in chain space, at every chain restart.
    if (anchor_changed || (!anchored.active && (reset != dlss::sssr::CameraChain::Reset::kNone || anchored.space_reset))) {
      dlss::rt_poc::RequestReflectionMemoryReset();
      dlss::rt_poc::RequestReflectionGhostReset();  // ghost scenery: world matrices in the same space
    }
#endif
    dlss::sssr::g_cache_world_anchored.store(anchored.active, std::memory_order_release);
    if (reset == dlss::sssr::CameraChain::Reset::kCut) {
      // For the camera-cut check (log only; see sssr_state.hpp).
      dlss::sssr::g_cut_move_cm.store(
          static_cast<std::uint32_t>(std::min(chain.LastMove() * 100.0, 4.0e9)), std::memory_order_relaxed);
      dlss::sssr::g_cut_turn_deg10.store(
          static_cast<std::uint32_t>(std::min(chain.LastAngleDegrees() * 10.0, 4.0e9)), std::memory_order_relaxed);
      dlss::sssr::g_cut_source.store(0u, std::memory_order_relaxed);
      dlss::sssr::g_cut_seen_ms.store(now, std::memory_order_release);
    }
    // Every 2 s while the cache is on: is the camera motion actually arriving?
    // Capped at 5 lines per session for release (was 200: ~170 lines in a short session).
    if (renodx::games::detroitbecomehuman::kTestLogs  // test build only (Dec 3 2026)
        && dlss::sssr::g_cache_enabled.load(std::memory_order_relaxed) && now >= next_status_ms
        && status_logged < 5u) {
      next_status_ms = now + 2000u;
      ++status_logged;
      const double* m = chain.Matrix();
      std::uint32_t exact_frames = 0u;
      std::uint32_t chained_frames = 0u;
      std::uint32_t unanchored_frames = 0u;
      anchor.TakeCounts(&exact_frames, &chained_frames, &unanchored_frames);
      Log(reshade::log::level::info,
          std::format("SSSR cache chain: last frame move={:.4f} turn={:.3f} deg | since reset "
                      "offset=({:.2f},{:.2f},{:.2f}) turn={:.1f} deg | resets={} | world anchor: exact {}, "
                      "chained {}, not anchored {} frames",
                      chain.LastMove(), chain.LastAngleDegrees(), m[12], m[13], m[14],
                      chain.TotalAngleDegrees(), resets, exact_frames, chained_frames, unanchored_frames));
    }
    // Cache size in use / creation failures, logged whenever they change.
    {
      static std::uint32_t last_resolution = UINT32_MAX;
      static std::uint32_t last_layers = UINT32_MAX;
      static const char* last_error = nullptr;
      const auto resolution = dlss::sssr::g_cache_active_resolution.load(std::memory_order_relaxed);
      const auto layers = dlss::sssr::g_cache_active_layers.load(std::memory_order_relaxed);
      const char* error = dlss::sssr::g_cache_error.load(std::memory_order_relaxed);
      if (resolution != last_resolution || layers != last_layers || error != last_error) {
        last_resolution = resolution;
        last_layers = layers;
        last_error = error;
        Log(error != nullptr ? reshade::log::level::warning : reshade::log::level::info,
            std::format("SSSR cache: in use {}x{} with {} layer(s){}{}", resolution, resolution,
                        layers, error != nullptr ? "; the requested size failed: " : "",
                        error != nullptr ? error : ""));
      }
    }
    dlss::sssr::PublishCamera(view, inv_view, now);
    if (reset != dlss::sssr::CameraChain::Reset::kNone && logged < 10u) {
      ++logged;
      static constexpr const char* kReasons[] = {"none", "first frame", "gap", "invalid matrix", "camera cut"};
      const float* a = view_to_prev;
      Log(reshade::log::level::info,
          std::format("SSSR cache: camera chain reset ({}); view->prev translation=({:.3f},{:.3f},{:.3f}) "
                      "diag=({:.4f},{:.4f},{:.4f}) bottom=({:.3f},{:.3f},{:.3f},{:.3f})",
                      kReasons[static_cast<std::uint32_t>(reset)], a[12], a[13], a[14],
                      a[0], a[5], a[10], a[3], a[7], a[11], a[15]));
    }
  }

  // Offsets into sCB (std140, 1008 bytes), derived from the shader's struct.
  struct ConstantsHeader {
    float scale_bias_x = 0.f;
    float scale_bias_y = 0.f;
    std::int32_t origin_x = 0;
    std::int32_t origin_y = 0;
    std::int32_t input_size_x = 0;
    std::int32_t input_size_y = 0;
    std::uint32_t output_size_x = 0u;
    std::uint32_t output_size_y = 0u;
    std::int32_t neo_x = 0;
    std::int32_t neo_y = 0;
    std::uint32_t eye = 0u;
    // Diagnostics only (logged once; the tracer reads them from the constant buffer itself).
    std::int32_t checkerboarded = 0;
    float upscaling_factor = 0.f;
    std::int32_t handle_motion = 0;
    std::int32_t side_fringe = 0;
    std::int32_t top_fringe = 0;
    // _mVsPosToPrevVsPos[eye] (offset 512 + 64 * eye): this frame's view space -> last frame's.
    float view_to_prev[16] = {};
  };
  static constexpr std::uint64_t kConstantsSize = 1008u;

  template <typename T>
  [[nodiscard]] static T ReadAt(const std::uint8_t* bytes, std::size_t offset) {
    T value = {};
    std::memcpy(&value, bytes + offset, sizeof(T));
    return value;
  }

  [[nodiscard]] static bool ReadConstants(
      reshade::api::device* device,
      const Slot& cb,
      std::uint64_t dynamic_offset,
      ConstantsHeader* header) {
    std::array<std::uint8_t, kConstantsSize> bytes = {};
    const auto effective = cb.buffer.offset + dynamic_offset;
    // The game's own persistent mapping; our own map only where the game has none (mapped_read.hpp, Dec 5 2026).
    if (!dlss::mapped_read::ReadGameBuffer(device, cb.buffer.buffer, effective, kConstantsSize, bytes.data())) {
      return false;
    }
    header->scale_bias_x = ReadAt<float>(bytes.data(), 784u);
    header->scale_bias_y = ReadAt<float>(bytes.data(), 788u);
    header->origin_x = ReadAt<std::int32_t>(bytes.data(), 808u);
    header->origin_y = ReadAt<std::int32_t>(bytes.data(), 812u);
    header->input_size_x = ReadAt<std::int32_t>(bytes.data(), 816u);
    header->input_size_y = ReadAt<std::int32_t>(bytes.data(), 820u);
    header->output_size_x = ReadAt<std::uint32_t>(bytes.data(), 832u);
    header->output_size_y = ReadAt<std::uint32_t>(bytes.data(), 836u);
    header->neo_x = ReadAt<std::int32_t>(bytes.data(), 880u);
    header->neo_y = ReadAt<std::int32_t>(bytes.data(), 884u);
    header->eye = ReadAt<std::uint32_t>(bytes.data(), 984u);
    header->top_fringe = ReadAt<std::int32_t>(bytes.data(), 900u);
    header->side_fringe = ReadAt<std::int32_t>(bytes.data(), 912u);
    header->handle_motion = ReadAt<std::int32_t>(bytes.data(), 928u);
    header->checkerboarded = ReadAt<std::int32_t>(bytes.data(), 972u);
    header->upscaling_factor = ReadAt<float>(bytes.data(), 976u);
    if (header->eye < 2u) {
      std::memcpy(header->view_to_prev, bytes.data() + 512u + 64u * header->eye,
                  sizeof(header->view_to_prev));
    }
    return true;
  }

  // What a trace in place of the game's ray march needs (SSSR's or the RT reflection pass's).
  struct Prepared {
    dlss::embedded::CommandRecordingMetadata metadata = {};
    Table table = {};
    std::uint32_t width = 0u;
    std::uint32_t height = 0u;
    ConstantsHeader header = {};
  };

  [[nodiscard]] static Result Replace(Context& context, reshade::api::device* device) {
    Prepared prepared;
    dlss::sssr::FallbackReason reason = dlss::sssr::FallbackReason::kNoMetadata;
    if (!Prepare(context, device, &prepared, &reason)) return Fallback(reason);
    UpdateCacheCamera(prepared.header.view_to_prev);
    return RecordSssrPass(context, device, prepared,
                          std::clamp(dlss::sssr::g_split_percent.load(std::memory_order_relaxed), 0, 95));
  }

  // The game's bindings, sizes and constants for this dispatch, checked. False = no trace can
  // replace the game's here (`reason` says why).
  [[nodiscard]] static bool Prepare(Context& context, reshade::api::device* device, Prepared* out,
                                    dlss::sssr::FallbackReason* reason) {
    using dlss::sssr::FallbackReason;
    const auto fail = [reason](FallbackReason why) {
      *reason = why;
      return false;
    };
    auto& metadata = out->metadata;
    if (!dlss::embedded::GetCommandRecordingMetadata(
            context.cmd_list->get_native(), &metadata)
        || metadata.descriptor_set == 0u || metadata.pipeline_layout == 0u) {
      return fail(FallbackReason::kNoMetadata);
    }
    auto* data = renodx::utils::data::Get<DeviceData>(device);
    if (data == nullptr) return fail(FallbackReason::kBindingsMissing);
    auto& table = out->table;
    {
      const std::shared_lock lock(data->mutex);
      const auto found = data->tables.find(metadata.descriptor_set);
      if (found == data->tables.end()) return fail(FallbackReason::kBindingsMissing);
      table = found->second;
    }
    // Everything the trace shaders read or write (binding 6 is unused by them).
    for (const std::uint32_t binding : {0u, 1u, 2u, 3u, 5u, 10u, 16u, 17u, 52u}) {
      if (!table.slots[*IndexOf(binding)].valid) return fail(FallbackReason::kBindingsMissing);
    }

    const auto& depth_slot = table.slots[*IndexOf(2u)];
    const auto depth_resource = device->get_resource_from_view(depth_slot.view);
    if (depth_resource.handle == 0u) return fail(FallbackReason::kBindingsMissing);
    const auto depth_desc = device->get_resource_desc(depth_resource);
    const std::uint32_t width = depth_desc.texture.width;
    const std::uint32_t height = depth_desc.texture.height;
    out->width = width;
    out->height = height;

    auto& header = out->header;
    if (!ReadConstants(
            device, table.slots[*IndexOf(52u)], metadata.constants_dynamic_offset, &header)) {
      return fail(FallbackReason::kConstantsUnreadable);
    }
    {
      static std::atomic_uint32_t logged = 0u;
      if (logged.fetch_add(1u, std::memory_order_relaxed) < 3u) {
        Log(reshade::log::level::info,
            std::format(
                "SSSR constants: depth={}x{} groups={}x{} scale_bias={},{} origin={},{} "
                "input_size={}x{} output_size={}x{} neo={},{} eye={} checkerboarded={} "
                "upscaling_factor={} handle_motion={} side_fringe={} top_fringe={}",
                width, height, context.arguments.group_count_x, context.arguments.group_count_y,
                header.scale_bias_x, header.scale_bias_y, header.origin_x, header.origin_y,
                header.input_size_x, header.input_size_y, header.output_size_x,
                header.output_size_y, header.neo_x, header.neo_y, header.eye,
                header.checkerboarded, header.upscaling_factor, header.handle_motion,
                header.side_fringe, header.top_fringe));
      }
    }
    // The trace addresses the depth image directly as uv * size; that equals the
    // game's addressing only for a plain, full-viewport, single-eye setup.
    const bool plain_viewport =
        header.eye < 2u && header.origin_x == 0 && header.origin_y == 0
        && header.neo_x >= 0 && header.neo_x < 8 && header.neo_y >= 0 && header.neo_y < 8
        && header.scale_bias_x == 1.0f && header.scale_bias_y == 1.0f
        && (header.input_size_x >> header.neo_x) == static_cast<std::int32_t>(width)
        && (header.input_size_y >> header.neo_y) == static_cast<std::int32_t>(height)
        && header.output_size_x == width && header.output_size_y == height
        && static_cast<std::uint64_t>(context.arguments.group_count_x) * 8u >= width
        && static_cast<std::uint64_t>(context.arguments.group_count_y) * 8u >= height
        && width > 0u && height > 0u && width <= 8192u && height <= 8192u;
    if (!plain_viewport) return fail(FallbackReason::kViewportMismatch);
    return true;
  }

  // The game's normal target (binding 1) size: captured for the SSGI passes.
  static void NormalTargetSize(reshade::api::device* device, const Prepared& p,
                               dlss::embedded::SssrDispatchInfo* info) {
    if (const auto normal_resource = device->get_resource_from_view(p.table.slots[*IndexOf(1u)].view);
        normal_resource.handle != 0u) {
      const auto normal_desc = device->get_resource_desc(normal_resource);
      info->normal_width = normal_desc.texture.width;
      info->normal_height = normal_desc.texture.height;
    }
  }

  // DGI's SSSR passes in place of the game's ray march. split_percent > 0: compare mode (recorded
  // after the game's dispatch, which keeps the left part).
  [[nodiscard]] static Result RecordSssrPass(Context& context, reshade::api::device* device,
                                             const Prepared& p, int split_percent) {
    using dlss::sssr::FallbackReason;
    const std::uint32_t width = p.width;
    const auto& metadata = p.metadata;
    const auto& header = p.header;
    dlss::embedded::SssrDispatchInfo info = {};
    info.command_buffer = metadata.command_buffer;
    info.game_pipeline_layout = metadata.pipeline_layout;
    info.width = p.width;
    info.height = p.height;
    info.groups_x = context.arguments.group_count_x;
    info.groups_y = context.arguments.group_count_y;
    NormalTargetSize(device, p, &info);
    info.constants.trace[0] = std::clamp(dlss::sssr::g_thickness.load(std::memory_order_relaxed), 0.01f, 2.0f);
    info.constants.trace[1] = static_cast<float>(
        std::clamp(dlss::sssr::g_max_iterations.load(std::memory_order_relaxed), 8, 256));
    info.constants.trace[2] = static_cast<float>(
        std::clamp(dlss::sssr::g_rays_per_pixel.load(std::memory_order_relaxed), 1, 16));
    info.constants.trace[3] = static_cast<float>(
        std::clamp(dlss::sssr::g_debug_view.load(std::memory_order_relaxed), 0, 5));
    info.constants.extra[1] = std::max(dlss::sssr::g_intensity.load(std::memory_order_relaxed), 0.f);
    info.constants.extra[2] = split_percent > 0
                                  ? std::floor(static_cast<float>(width) * split_percent * 0.01f)
                                  : 0.f;
    // Reflection denoiser: needs the plain (non-checkerboarded, unsplit) trace.
    info.denoise = dlss::sssr::g_denoiser.load(std::memory_order_relaxed) == 1
                   && split_percent == 0 && header.checkerboarded == 0;

    if (!dlss::embedded::RecordSssr(info)) return Fallback(FallbackReason::kRuntimeRefused);
    if (info.denoise) {
      g_denoise_trace_command_buffer.store(metadata.command_buffer, std::memory_order_relaxed);
      g_denoise_trace_generation.store(metadata.recording_generation, std::memory_order_relaxed);
    } else {
      ClearDenoiseTrace();
    }

    dlss::sssr::g_fallback_reason.store(0u, std::memory_order_relaxed);
    dlss::sssr::g_status.store(
        static_cast<std::uint32_t>(dlss::sssr::Status::kActive), std::memory_order_relaxed);
    Result result = {};
    result.bypass = true;  // the game's own ray march is replaced
    return result;
  }

#ifdef DETROIT_RT_POC
  // ---- The RT reflection pass (research builds, RtPoc=4) ------------------------------------
  // rt_view 2 (ray traced everywhere): the RT pass in place of the game's ray march; if it cannot
  // run this frame (no scene yet, any failure), SSSR (when on) or the game's ray march runs.
  // rt_view 1 (split): SSSR (when on) or the game's ray march fills the image, then the RT pass
  // redoes the part right of RtPocSplit. Nothing here depends on SSSR being on.
  [[nodiscard]] static Result RtFrame(Context& context, reshade::api::device* device, int rt_view,
                                      bool sssr_on) {
    if (rt_view == 1 && !sssr_on) {
      ClearDenoiseTrace();  // the game's filter keeps both halves comparable
      Result result = {};
      result.post_callback = &PostRt;
      return result;
    }
    Prepared prepared;
    dlss::sssr::FallbackReason reason = dlss::sssr::FallbackReason::kNoMetadata;
    if (!Prepare(context, device, &prepared, &reason)) {
      NoteRtState(0, dlss::sssr::StatusText(dlss::sssr::Status::kGameFallback, reason));
      if (sssr_on) return Fallback(reason);
      ClearDenoiseTrace();
      return {};
    }
    UpdateCacheCamera(prepared.header.view_to_prev);
    if (rt_view == 2) {
      if (RecordRtPass(context, device, prepared, 1u)) {
        Result result = {};
        result.bypass = true;  // the game's own ray march is replaced
        return result;
      }
      if (sssr_on) return RecordSssrPass(context, device, prepared, 0);
      return {};  // the game's ray march (RecordRtPass cleared the denoiser pairing)
    }
    // Split view with SSSR on: SSSR over the whole image (its own compare split is not used
    // here), then the RT pass on the right part. If SSSR refuses, the game's ray march runs alone.
    Result result = RecordSssrPass(context, device, prepared, 0);
    if (result.bypass) (void)RecordRtPass(context, device, prepared, 2u);
    return result;
  }

  // The support pass (Dec 4 2026): Reflections Shown is Game's Own, RT GI / RTAO / RT shadows are on. The reflections
  // are what this hook gives without ray tracing (SSSR's trace in place of the game's ray march, SSSR's compare mode,
  // or the game's ray march); the RT pass then records the scene update, RT GI and the colour memory after them
  // (never before a dispatch of the game's: it binds its own pipelines and sets) and writes no reflection output.
  [[nodiscard]] static Result SupportFrame(Context& context, reshade::api::device* device, bool sssr_on) {
    if (sssr_on && dlss::sssr::g_split_percent.load(std::memory_order_relaxed) <= 0) {
      Prepared prepared;
      dlss::sssr::FallbackReason reason = dlss::sssr::FallbackReason::kNoMetadata;
      if (!Prepare(context, device, &prepared, &reason)) {
        NoteRtState(0, dlss::sssr::StatusText(dlss::sssr::Status::kGameFallback, reason));
        dlss::rt_poc::NoteSupportFrame(0, false);
        return Fallback(reason);
      }
      UpdateCacheCamera(prepared.header.view_to_prev);
      Result result = RecordSssrPass(context, device, prepared, 0);
      if (result.bypass) {
        // The game's dispatch is skipped.
        dlss::rt_poc::NoteSupportFrame(0, RecordRtPass(context, device, prepared, 3u));
      } else {
        result.post_callback = &PostSupportOnly;  // SSSR refused: after the game's ray march (camera already taken)
      }
      return result;
    }
    // The game's ray march runs first (SSSR off, or SSSR's compare mode, which traces after it).
    ClearDenoiseTrace();
    if (!sssr_on) {
      dlss::sssr::g_status.store(static_cast<std::uint32_t>(dlss::sssr::Status::kOff), std::memory_order_relaxed);
    }
    Result result = {};
    result.post_callback = sssr_on ? &PostSupportCompare : &PostSupport;
    return result;
  }

  // After the game's ray march: this frame's camera, then the support pass.
  static void PostSupport(Context& context, const void* /*data*/) {
    if (context.cmd_list == nullptr) return;
    auto* device = context.cmd_list->get_device();
    if (device == nullptr) return;
    Prepared prepared;
    dlss::sssr::FallbackReason reason = dlss::sssr::FallbackReason::kNoMetadata;
    if (!Prepare(context, device, &prepared, &reason)) {
      NoteRtState(0, dlss::sssr::StatusText(dlss::sssr::Status::kGameFallback, reason));
      dlss::rt_poc::NoteSupportFrame(1, false);
      return;
    }
    UpdateCacheCamera(prepared.header.view_to_prev);
    dlss::rt_poc::NoteSupportFrame(1, RecordRtPass(context, device, prepared, 3u));
  }

  // SSSR's compare mode: as PostCompare (SSSR right of its split, after the game's ray march), then the support pass.
  static void PostSupportCompare(Context& context, const void* /*data*/) {
    if (context.cmd_list == nullptr) return;
    auto* device = context.cmd_list->get_device();
    if (device == nullptr) return;
    Prepared prepared;
    dlss::sssr::FallbackReason reason = dlss::sssr::FallbackReason::kNoMetadata;
    if (!Prepare(context, device, &prepared, &reason)) {
      (void)Fallback(reason);
      dlss::rt_poc::NoteSupportFrame(2, false);
      return;
    }
    UpdateCacheCamera(prepared.header.view_to_prev);
    (void)RecordSssrPass(context, device, prepared,
                         std::clamp(dlss::sssr::g_split_percent.load(std::memory_order_relaxed), 0, 95));
    dlss::rt_poc::NoteSupportFrame(2, RecordRtPass(context, device, prepared, 3u));
  }

  // SSSR refused this frame (the camera was taken before it): the support pass after the game's ray march.
  static void PostSupportOnly(Context& context, const void* /*data*/) {
    if (context.cmd_list == nullptr) return;
    auto* device = context.cmd_list->get_device();
    if (device == nullptr) return;
    Prepared prepared;
    dlss::sssr::FallbackReason reason = dlss::sssr::FallbackReason::kNoMetadata;
    dlss::rt_poc::NoteSupportFrame(
        3, Prepare(context, device, &prepared, &reason) && RecordRtPass(context, device, prepared, 3u));
  }

  // Only the RT world camera follows this frame (nothing is traced or replaced): the game's reflections
  // run, the camera chain does not miss the frame's motion.
  static void FollowCameraOnly(Context& context, reshade::api::device* device) {
    Prepared prepared;
    dlss::sssr::FallbackReason reason = dlss::sssr::FallbackReason::kNoMetadata;
    if (Prepare(context, device, &prepared, &reason)) UpdateCacheCamera(prepared.header.view_to_prev);
  }

  // Split view with SSSR off: after the game's ray march.
  static void PostRt(Context& context, const void* /*data*/) {
    if (context.cmd_list == nullptr) return;
    auto* device = context.cmd_list->get_device();
    if (device == nullptr) return;
    Prepared prepared;
    dlss::sssr::FallbackReason reason = dlss::sssr::FallbackReason::kNoMetadata;
    if (!Prepare(context, device, &prepared, &reason)) {
      NoteRtState(0, dlss::sssr::StatusText(dlss::sssr::Status::kGameFallback, reason));
      return;  // the game's full result stays
    }
    UpdateCacheCamera(prepared.header.view_to_prev);
    (void)RecordRtPass(context, device, prepared, 2u);
  }

  // Records the RT pass: mode 1 everywhere (with the RT pass's own denoise setting), mode 2 right of
  // the split (no denoiser of its own: the left side's, if any, covers the image). False = nothing
  // was recorded (the vulkan layer logs why, as "RT reflection pass: record refused").
  [[nodiscard]] static bool RecordRtPass(Context& context, reshade::api::device* device, const Prepared& p,
                                         std::uint32_t mode) {
    dlss::embedded::SssrDispatchInfo info = {};
    info.command_buffer = p.metadata.command_buffer;
    info.game_pipeline_layout = p.metadata.pipeline_layout;
    info.width = p.width;
    info.height = p.height;
    info.groups_x = context.arguments.group_count_x;
    info.groups_y = context.arguments.group_count_y;
    // Mode 1: in place of SSSR's capture (SSGI). Mode 2 (Dec 2): used only when SSSR did not capture this frame
    // (sssr_runtime RecordRt), so RT GI and RT shadows keep the game's normals with SSSR off.
    NormalTargetSize(device, p, &info);
    info.denoise = mode == 1u && dlss::rt_poc::ReflectionDenoise() && p.header.checkerboarded == 0;
    info.rt_mode = mode;
    const bool recorded = dlss::embedded::RecordSssr(info);
    if (mode == 1u) {
      if (recorded && info.denoise) {
        g_denoise_trace_command_buffer.store(p.metadata.command_buffer, std::memory_order_relaxed);
        g_denoise_trace_generation.store(p.metadata.recording_generation, std::memory_order_relaxed);
      } else {
        ClearDenoiseTrace();
      }
    }
    NoteRtState(recorded ? static_cast<int>(mode) : 0, recorded ? nullptr : "the RT pass refused this frame");
    return recorded;
  }

  // Logs each change of the RT pass's state (at most 60 lines): 0 not used, 1 everywhere, 2 split.
  static void NoteRtState(int state, const char* why) {
    static std::atomic_int last = -1;
    static std::atomic_uint32_t logged = 0u;
    if (last.exchange(state, std::memory_order_relaxed) == state
        || logged.fetch_add(1u, std::memory_order_relaxed) >= 60u) {
      return;
    }
    reshade::log::message(
        state == 0 ? reshade::log::level::warning : reshade::log::level::info,
        (std::string("Detroit RT PoC: reflections: RT pass ")
         + (state == 1   ? "running (ray traced everywhere)"
            : state == 2 ? "running (split view, right part)"
            : state == 3 ? "running as the support pass (RT GI / RTAO / RT shadows; the reflections are the game's own)"
                         : std::string("not used: ") + (why != nullptr ? why : "unknown")))
            .c_str());
  }
#endif  // DETROIT_RT_POC

  static void LogProbe(Context& context, reshade::api::device* device) {
    dlss::embedded::CommandRecordingMetadata metadata = {};
    if (!dlss::embedded::GetCommandRecordingMetadata(
            context.cmd_list->get_native(), &metadata)
        || metadata.descriptor_set == 0u) {
      Log(reshade::log::level::warning, "no command recording metadata");
      return;
    }
    auto* data = renodx::utils::data::Get<DeviceData>(device);
    if (data == nullptr) return;
    Table table = {};
    {
      const std::shared_lock lock(data->mutex);
      const auto found = data->tables.find(metadata.descriptor_set);
      if (found == data->tables.end()) {
        Log(reshade::log::level::warning,
            std::format("descriptor set 0x{:X} untracked", metadata.descriptor_set));
        return;
      }
      table = found->second;
    }
    const auto serial = log_count.fetch_add(1u, std::memory_order_relaxed);
    Log(reshade::log::level::info,
        std::format(
            "ray march #{} cmd=0x{:X} set=0x{:X} layout=0x{:X} b52 dyn offset={} "
            "groups={}x{}x{}",
            serial,
            metadata.command_buffer,
            metadata.descriptor_set,
            metadata.pipeline_layout,
            metadata.constants_dynamic_offset,
            context.arguments.group_count_x,
            context.arguments.group_count_y,
            context.arguments.group_count_z));
    for (std::size_t i = 0u; i < kBindings.size(); ++i) {
      Log(reshade::log::level::info,
          std::format(
              "  b{} {}: {}",
              kBindings[i],
              kLabels[i],
              Describe(device, table.slots[i])));
    }
    // Read the b52 header (first projection matrices) to confirm the layout.
    const auto& cb = table.slots[kBindings.size() - 1u];
    if (cb.valid && cb.buffer.buffer.handle != 0u) {
      const auto effective = cb.buffer.offset + metadata.constants_dynamic_offset;
      float values[16] = {};
      const bool read = dlss::mapped_read::ReadGameBuffer(device, cb.buffer.buffer, effective, sizeof(values), values);
      if (read) {
        Log(reshade::log::level::info,
            std::format(
                "  b52 first 16 floats: {} {} {} {} | {} {} {} {} | {} {} {} {} | {} {} {} {}",
                values[0], values[1], values[2], values[3],
                values[4], values[5], values[6], values[7],
                values[8], values[9], values[10], values[11],
                values[12], values[13], values[14], values[15]));
      } else {
        Log(reshade::log::level::info, "  b52 could not be mapped");
      }
    }
  }
};

inline constexpr RayMarchCallback kCallback;

// The game's SSR temporal filter: replaced by the reflection denoiser when it is
// selected and this command buffer recording traced with the guide.
struct TemporalCallback {
  using Result = renodx::utils::command_action::CallbackResult<
      renodx::utils::command_action::CommandContext<
          renodx::utils::command_action::DispatchArguments>>;
  using Context = renodx::utils::command_action::CommandContext<
      renodx::utils::command_action::DispatchArguments>;

  [[nodiscard]] Result operator()(Context& context) const {
    using dlss::sssr::DenoiseState;
    if (context.cmd_list == nullptr) return {};
    auto* device = context.cmd_list->get_device();
    if (device == nullptr
        || device->get_api() != reshade::api::device_api::vulkan) {
      return {};
    }
#ifdef DETROIT_RT_POC
    // Research builds: ray traced everywhere = the RT pass's own denoise setting; otherwise SSSR's
    // (in the split view the left side's denoiser covers the whole image).
    const bool rt_denoise = dlss::rt_poc::ReflectionPassView() == 2;
    const bool denoise_wanted =
        rt_denoise ? dlss::rt_poc::ReflectionDenoise()
                   : (dlss::sssr::g_denoiser.load(std::memory_order_relaxed) == 1
                      && dlss::sssr::g_replace.load(std::memory_order_relaxed));
#else
    const bool rt_denoise = false;
    const bool denoise_wanted = dlss::sssr::g_denoiser.load(std::memory_order_relaxed) == 1
                                && dlss::sssr::g_replace.load(std::memory_order_relaxed);
#endif
    const bool cut_wanted = dlss::sssr::g_upscaler_cut_reset.load(std::memory_order_relaxed);
    if (!denoise_wanted && !cut_wanted) {
      SetDenoiseState(DenoiseState::kOff);
      return {};
    }
    dlss::embedded::CommandRecordingMetadata metadata = {};
    const bool have_metadata =
        dlss::embedded::GetCommandRecordingMetadata(context.cmd_list->get_native(), &metadata)
        && metadata.descriptor_set != 0u && metadata.pipeline_layout != 0u;
    auto* data = renodx::utils::data::Get<DeviceData>(device);
    Table table = {};
    bool have_table = false;
    if (have_metadata && data != nullptr) {
      const std::shared_lock lock(data->mutex);
      const auto found = data->tables.find(metadata.descriptor_set);
      if (found != data->tables.end()) {
        table = found->second;
        have_table = true;
      }
    }
    // The game's own reflection reset: its filter drops last frame's reflection
    // (_fHistoryBlendFactor falls to 0) at a camera cut. Our denoiser drops its history with it
    // (below); with "Reset History at Camera Cuts" on, the upscaler of this frame does too.
    const bool game_cut =
        have_table
        && NoteGameHistoryBlend(device, table.slots[*IndexOf(52u)], metadata.constants_dynamic_offset);
    if (game_cut && cut_wanted) {
      dlss::sssr::g_game_cut_pending_ms.store(dlss::sssr::SteadyNowMs(), std::memory_order_release);
    }
    if (!denoise_wanted) {
      SetDenoiseState(DenoiseState::kOff);
      return {};
    }
    if (!rt_denoise && dlss::sssr::g_split_percent.load(std::memory_order_relaxed) > 0) {
      SetDenoiseState(DenoiseState::kSplit);
      return {};
    }
    if (!have_metadata) {
      SetDenoiseState(DenoiseState::kUnsupported, "no command recording metadata");
      return {};
    }
    // Only directly after our own trace in this same recording.
    const auto traced_command_buffer =
        g_denoise_trace_command_buffer.exchange(0u, std::memory_order_relaxed);
    const auto traced_generation = g_denoise_trace_generation.exchange(0u, std::memory_order_relaxed);
    if (traced_command_buffer == 0u) {
      SetDenoiseState(DenoiseState::kNoTrace, "no SSSR trace with the guide before this pass");
      return {};
    }
    if (traced_command_buffer != metadata.command_buffer
        || traced_generation != metadata.recording_generation) {
      SetDenoiseState(DenoiseState::kNoTrace,
                      "the trace was recorded in another command buffer or recording");
      return {};
    }
    if (data == nullptr) {
      SetDenoiseState(DenoiseState::kUnsupported);
      return {};
    }
    if (!have_table) {
      SetDenoiseState(DenoiseState::kUnsupported, "the temporal pass's descriptor set is not tracked");
      return {};
    }
    // Binding 16 = OutSSRColorPass: its size must be the traced size.
    const auto& output = table.slots[*IndexOf(16u)];
    const auto output_resource =
        output.valid ? device->get_resource_from_view(output.view) : reshade::api::resource{0u};
    if (output_resource.handle == 0u) {
      SetDenoiseState(DenoiseState::kUnsupported, "the temporal pass's output is not tracked");
      return {};
    }
    const auto output_desc = device->get_resource_desc(output_resource);
    const std::uint32_t width = output_desc.texture.width;
    const std::uint32_t height = output_desc.texture.height;
    if (width == 0u || height == 0u
        || static_cast<std::uint64_t>(context.arguments.group_count_x) * 8u < width
        || static_cast<std::uint64_t>(context.arguments.group_count_y) * 8u < height) {
      SetDenoiseState(DenoiseState::kUnsupported, "the temporal pass does not cover its output");
      return {};
    }
    // The game's reflection reset (read above): our denoiser drops its history too.
    bool denoiser_reset = game_cut;
#ifdef DETROIT_RT_POC
    // Dec 4 2026 night (the author: after a camera switch with Ctrl, "areas of the room darken for a second before fixing
    // themselves"): the camera check confirms a jump only on the frame after the cut (UpdateCacheCamera, "a real cut
    // waits one frame"), so at the frame where the game dropped its reflection history the RT world camera had not
    // moved yet ("kept its history at 7 (no jump); moved at most 0.0 cm" for 7 Ctrl cuts in 5 s) and the old view's
    // reflections faded out over the new one. Such a reset now waits up to two frames for the confirmed jump and
    // restarts the denoiser then (one frame late). A false reset of the game (no jump follows) still keeps the history.
    static std::uint32_t rt_reset_wait_frames = 0u;
    if (rt_denoise && (game_cut || rt_reset_wait_frames != 0u)) {
      // The RT pass's denoiser: the game drops its reflection history 1-3 times per 5 s during
      // normal play (Dec 1 tests, camera forward too), and each drop restarted the denoiser (a
      // few noisy frames: a flicker). On those frames the SSR constants report no camera motion,
      // so the camera chain called every one "still". The game's exact camera shows the real
      // motion: only a real jump restarts the denoiser; otherwise (or unknown) it keeps its history.
      const bool known = g_world_motion_known.load(std::memory_order_relaxed);
      const std::uint32_t move_um = g_world_move_um.load(std::memory_order_relaxed);
      const std::uint32_t turn_mdeg = g_world_turn_mdeg.load(std::memory_order_relaxed);
      const bool jumped = known && (move_um > kRtCutMoveUm || turn_mdeg > kRtCutTurnMdeg);
      if (game_cut) {
        // Dec 5 2026 code review (Dec 2 Fix 32): with the camera motion unknown (a long hitch, a gap in the camera
        // chain) the game's own reset is followed: it may be a real cut with nothing left to confirm it, and the logs
        // show it is rare (2 of 11 five-second reports had one), so a false one costs little.
        denoiser_reset = jumped || !known;
        dlss::rt_poc::NoteGameReflectionReset(jumped, known, move_um, turn_mdeg);
        rt_reset_wait_frames = (!denoiser_reset && dlss::rt_poc::ReflectionLateCutReset()) ? 2u : 0u;
      } else {
        --rt_reset_wait_frames;
        if (jumped) {
          denoiser_reset = true;
          rt_reset_wait_frames = 0u;
          dlss::rt_poc::NoteGameReflectionResetLate(move_um, turn_mdeg);
        }
      }
    } else if (!rt_denoise) {
      rt_reset_wait_frames = 0u;
    }
#endif
    // The SSSR denoiser the same way (Dec 5 2026, the author: "can we change the reflection reset to be the same way?"):
    // the game drops its reflection history while walking with the camera barely moving, and each drop restarted the
    // denoiser and the reflection cache (a few noisy frames). When the DLSS / FSR evaluation tracks the frame's own
    // camera (sssr_state.hpp g_frame_*_ms; it runs after this pass, so it reports the frame before), the restart waits
    // up to two frames: it happens only if the camera jumped, or was unknown, at the cut frame or the one after
    // (restart one or two frames late). Without that camera (no DLSS / FSR, or a long hitch) it follows the game.
    static std::uint32_t sssr_reset_wait_frames = 0u;
    static std::uint64_t sssr_cut_ms = 0u;
    if (!rt_denoise) {
      namespace s = dlss::sssr;
      static std::uint32_t held = 0u;
      static std::uint32_t late = 0u;
      static std::uint32_t kept = 0u;
      static std::uint32_t followed = 0u;
      static std::uint32_t logged = 0u;
      const std::uint64_t now = s::SteadyNowMs();
      const std::uint64_t camera_ms = s::g_frame_camera_ms.load(std::memory_order_acquire);
      const bool tracked = camera_ms != 0u && now >= camera_ms && now - camera_ms <= 200u;
      const char* event = nullptr;
      if (game_cut) {
        if (tracked) {
          denoiser_reset = false;
          sssr_reset_wait_frames = 2u;
          sssr_cut_ms = now;
          ++held;
        } else {
          sssr_reset_wait_frames = 0u;
          ++followed;
          event = "camera not tracked: restarted with the game";
        }
      } else if (sssr_reset_wait_frames != 0u) {
        --sssr_reset_wait_frames;
        if (s::g_frame_jump_ms.load(std::memory_order_acquire) >= sssr_cut_ms
            || s::g_frame_unknown_ms.load(std::memory_order_acquire) >= sssr_cut_ms) {
          denoiser_reset = true;
          sssr_reset_wait_frames = 0u;
          ++late;
          event = "the camera jumped: restarted one or two frames late";
        } else if (sssr_reset_wait_frames == 0u) {
          ++kept;
          event = "no camera jump: history kept";
        }
      }
      if (renodx::games::detroitbecomehuman::kTestLogs && event != nullptr && logged < 40u) {
        ++logged;
        reshade::log::message(
            reshade::log::level::info,
            std::format("Detroit SSSR reset: the game dropped its reflection history; {} "
                        "(held {}, kept {}, late {}, followed the game {} so far).",
                        event, held, kept, late, followed)
                .c_str());
      }
    } else {
      sssr_reset_wait_frames = 0u;
    }
    dlss::sssr::g_game_reflection_reset_pending.store(denoiser_reset, std::memory_order_release);
    dlss::embedded::SssrDenoiseDispatchInfo info = {};
    info.command_buffer = metadata.command_buffer;
    info.game_pipeline_layout = metadata.pipeline_layout;
    info.width = width;
    info.height = height;
    const bool recorded = dlss::embedded::RecordSssrDenoise(info);
    // Consumed by the denoiser when it recorded; never carried to a later frame.
    dlss::sssr::g_game_reflection_reset_pending.store(false, std::memory_order_release);
    if (!recorded) {
      SetDenoiseState(DenoiseState::kRefused, "the reason is logged by the layer as 'SSSR denoiser:'");
      return {};
    }
    SetDenoiseState(DenoiseState::kActive);
    Result result = {};
    result.bypass = true;  // the game's temporal filter is replaced
    return result;
  }

 private:
  // Reads the game's _fHistoryBlendFactor (byte 56 of TEMPORAL_AA_FOR_SSR_CONSTANT_BUFFER,
  // binding 52; dumps\ssr\s_0x293BCBD8.glsl) and says whether the game drops its reflection
  // history this frame. Up to 3 frames in a row count; a value that stays 0 longer is ignored,
  // since it would never let the denoiser build up history. Logs the first value and each change
  // between 0 and not 0 (at most 20 lines).
  [[nodiscard]] static bool NoteGameHistoryBlend(
      reshade::api::device* device, const Slot& cb, std::uint64_t dynamic_offset) {
    static constexpr std::uint64_t kBlendOffset = 56u;
    static constexpr float kZero = 1e-4f;
    static std::mutex mutex;
    static float last = -1.f;
    static std::uint32_t zero_run = 0u;
    static std::uint32_t logged = 0u;
    if (!cb.valid || cb.buffer.buffer.handle == 0u) return false;
    float blend = -1.f;
    const auto effective = cb.buffer.offset + dynamic_offset + kBlendOffset;
    const bool read = dlss::mapped_read::ReadGameBuffer(device, cb.buffer.buffer, effective, sizeof(blend), &blend);
    if (!read || !std::isfinite(blend)) return false;
    const std::lock_guard lock(mutex);
    const bool zero = blend <= kZero;
    zero_run = zero ? zero_run + 1u : 0u;
    const bool reset = zero && zero_run <= 3u;
    if (reset && zero_run == 1u) {
      // A cut the camera chain can't see (the game reports no camera motion at a hard cut):
      // the camera-cut check (vulkan_layer.cpp CheckCameraCutReset) checks it too.
      dlss::sssr::g_cut_move_cm.store(0u, std::memory_order_relaxed);
      dlss::sssr::g_cut_turn_deg10.store(0u, std::memory_order_relaxed);
      dlss::sssr::g_cut_source.store(1u, std::memory_order_relaxed);
      dlss::sssr::g_cut_seen_ms.store(dlss::sssr::SteadyNowMs(), std::memory_order_release);
    }
    if (renodx::games::detroitbecomehuman::kTestLogs  // test build only (Dec 3 2026)
        && logged < 20u && (last < 0.f || zero != (last <= kZero))) {
      ++logged;
      Log(reshade::log::level::info,
          std::format("SSR temporal: the game's reflection history weight is {:.3f}{}",
                      blend,
                      reset  ? " (the game drops last frame's reflection: a camera cut)"
                      : zero ? " (stays 0; not used as a reset)"
                             : ""));
    }
    last = blend;
    return reset;
  }
};

inline constexpr TemporalCallback kTemporalCallback;

inline void Use(DWORD fdw_reason) {
  switch (fdw_reason) {
    case DLL_PROCESS_ATTACH:
      log_count.store(0u, std::memory_order_relaxed);
      reshade::register_event<reshade::addon_event::init_device>(OnInitDevice);
      reshade::register_event<reshade::addon_event::destroy_device>(OnDestroyDevice);
      reshade::register_event<reshade::addon_event::update_descriptor_tables>(OnUpdateTables);
      reshade::register_event<reshade::addon_event::copy_descriptor_tables>(OnCopyTables);
      renodx::utils::command_action::Register(
          kCallback,
          {.shader_hash = kRayMarchShaderCrc,
           .command_types = renodx::utils::command_action::COMMAND_TYPE_DISPATCH});
      renodx::utils::command_action::Register(
          kTemporalCallback,
          {.shader_hash = kTemporalShaderCrc,
           .command_types = renodx::utils::command_action::COMMAND_TYPE_DISPATCH});
      break;
    case DLL_PROCESS_DETACH:
      renodx::utils::command_action::Unregister(kTemporalCallback);
      renodx::utils::command_action::Unregister(kCallback);
      reshade::unregister_event<reshade::addon_event::copy_descriptor_tables>(OnCopyTables);
      reshade::unregister_event<reshade::addon_event::update_descriptor_tables>(OnUpdateTables);
      reshade::unregister_event<reshade::addon_event::destroy_device>(OnDestroyDevice);
      reshade::unregister_event<reshade::addon_event::init_device>(OnInitDevice);
      break;
  }
}

}  // namespace renodx::games::detroitbecomehuman::ssr_capture
