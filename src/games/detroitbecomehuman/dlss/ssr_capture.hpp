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
#include "game_frame.hpp"  // band-aid item 22 (Dec 12 2026): the SSR pass's game frame
#include "mapped_read.hpp"
#include "sssr_bridge.hpp"
#include "sssr_state.hpp"
#include "test_tools.hpp"  // kTestLogs (Dec 3 2026)
#ifdef DETROIT_RT_POC
#include "rt_poc.hpp"  // the RT reflection pass (research builds)
#endif
#include "../game_shaders.hpp"  // the game's shader hashes (Dec 10 2026)

namespace renodx::games::detroitbecomehuman::ssr_capture {

inline constexpr std::uint32_t kRayMarchShaderCrc = renodx::games::detroitbecomehuman::game_shaders::kSsrRayMarch;
inline constexpr std::uint32_t kTemporalShaderCrc = renodx::games::detroitbecomehuman::game_shaders::kSsrTemporal;  // the game's SSR temporal filter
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

#include "ssr_capture_parts/cache_camera.inl"
#include "ssr_capture_parts/sssr_record.inl"
#include "ssr_capture_parts/rt_pass.inl"
};

inline constexpr RayMarchCallback kCallback;

#include "ssr_capture_parts/temporal_callback.inl"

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
