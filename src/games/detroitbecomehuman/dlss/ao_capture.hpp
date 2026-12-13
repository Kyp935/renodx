/*
 * SPDX-License-Identifier: MIT
 *
 * XeGTAO in place of Detroit's HBAO. The game's AO chain is four compute
 * dispatches: depth downsample (0x3716A34F), HBAO (0x2D2071B2, writes packed
 * depth+AO and a tile mask), tile dilation (0x94C0FAD2) and a blur
 * (0xE9DF0773) that writes OutOcclusion (R8 unorm, 0 = open), which the
 * game's materials read as g_rb2DPassTextures[11] and apply in full to
 * their ambient light and, scaled by S_PASS _fAmbiantOcclusionDirectIntensity
 * (0.33 in every scene probed, Nov 29; Indirect 1.0), to sunlight and lamps
 * too (decompiled 0xD5A99586). Dec 3 2026 (review Worth 23): whatever is
 * written here gets both, exactly as the game's own HBAO did.
 *
 *  - After the HBAO dispatch (which still runs, so its outputs stay valid for
 *    any other reader) the XeGTAO depth prefilter and main pass are recorded,
 *    reading the game's depth through the HBAO's bound set 0 and its
 *    projection from the HBAO constants.
 *  - The blur is replaced by the XeGTAO denoise, writing OutOcclusion through
 *    the blur's bound set 0.
 *
 * If any precondition fails the game's own dispatches run, so the toggle can
 * never leave the AO empty.
 */

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <format>
#include <optional>
#include <shared_mutex>
#include <string>
#include <unordered_map>

#include <Windows.h>

#include <include/reshade.hpp>

#include "../../../utils/command_action.hpp"
#include "../../../utils/data.hpp"
#ifdef DETROIT_TEST_TOOLS  // Dec 11 2026 (rebuild Phase 6): test builds only, as its one call below
#include "test_only/ao_reader_probe.hpp"  // log only, AoReaderProbe=1 (Dec 3 2026)
#endif
#include "test_tools.hpp"  // kTestLogs (Dec 7 2026, NoteTableGrowth)
#include "embedded_bootstrap.hpp"
#include "mapped_read.hpp"
#include "ssgi_state.hpp"
#include "xegtao_bridge.hpp"
#include "xegtao_state.hpp"
#ifdef DETROIT_RT_POC
#include "rt_poc.hpp"  // RTAO probe (research builds)
#endif
#include "../game_shaders.hpp"  // the game's shader hashes (Dec 10 2026)

namespace renodx::games::detroitbecomehuman::ao_capture {

namespace xegtao = renodx::games::detroitbecomehuman::dlss::xegtao;

inline constexpr std::uint32_t kHbaoShaderCrc = renodx::games::detroitbecomehuman::game_shaders::kHbao;
inline constexpr std::uint32_t kBlurShaderCrc = renodx::games::detroitbecomehuman::game_shaders::kHbaoBlur;
// HBAO: b0 sDepthBuffer, b16 PackedDepthAndAO. Blur: b16 OutOcclusion. Both: b52 constants.
inline constexpr std::array<std::uint32_t, 3u> kBindings = {0u, 16u, 52u};
inline constexpr std::size_t kSlotDepth = 0u;
inline constexpr std::size_t kSlotOutput = 1u;
inline constexpr std::size_t kSlotConstants = 2u;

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
// walks the map in order, every use is find() or []. (The same as ssr_capture.hpp's.)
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

struct __declspec(uuid("8b2e4d71-3c5a-4f09-b6e2-7d1a9c4f2e58")) DeviceData {
  std::shared_mutex mutex;
  std::unordered_map<std::uint64_t, Table, TableHandleHash> tables;
  std::size_t next_growth_log = 1024u;  // NoteTableGrowth (test builds)
};

inline void Log(reshade::log::level level, const std::string& message) {
  reshade::log::message(level, ("Detroit XeGTAO: " + message).c_str());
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
static_assert(kSlotOfBinding[0u] == kSlotDepth && kSlotOfBinding[16u] == kSlotOutput
              && kSlotOfBinding[52u] == kSlotConstants);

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
      slot.view = static_cast<const reshade::api::resource_view*>(update.descriptors)[0u];
      slot.valid = slot.view.handle != 0u;
      break;
    case reshade::api::descriptor_type::constant_buffer:
      slot.buffer = static_cast<const reshade::api::buffer_range*>(update.descriptors)[0u];
      slot.valid = slot.buffer.buffer.handle != 0u;
      break;
    default:
      if (static_cast<std::uint32_t>(update.type) == 8u) {
        slot.buffer = static_cast<const reshade::api::buffer_range*>(update.descriptors)[0u];
        slot.valid = slot.buffer.buffer.handle != 0u;
      }
      break;
  }
  return slot;
}

inline void OnInitDevice(reshade::api::device* device) {
  renodx::utils::data::Create<DeviceData>(device);
#ifdef DETROIT_TEST_TOOLS
  ao_reader_probe::MaybeStart();  // (only with AoReaderProbe=1; test build only, Dec 3 2026)
#endif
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
    if (copy.source_array_offset != 0u || copy.dest_array_offset != 0u || copy.count == 0u) {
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

// Fallback bookkeeping: keeps the game's HBAO result and records why (shown in
// the overlay, logged once per reason).
inline void SetFallback(xegtao::FallbackReason reason) {
  xegtao::g_fallback_reason.store(static_cast<std::uint32_t>(reason), std::memory_order_relaxed);
  xegtao::g_status.store(
      static_cast<std::uint32_t>(xegtao::Status::kGameFallback), std::memory_order_relaxed);
  static std::atomic_uint32_t last_logged = UINT32_MAX;
  const auto code = static_cast<std::uint32_t>(reason);
  if (last_logged.exchange(code, std::memory_order_relaxed) != code) {
    Log(reshade::log::level::warning,
        std::string("XeGTAO not used: ")
            + xegtao::StatusText(xegtao::Status::kGameFallback, reason));
  }
}

[[nodiscard]] inline bool LookupTable(
    reshade::api::command_list* cmd_list,
    dlss::embedded::CommandRecordingMetadata* metadata,
    Table* table,
    xegtao::FallbackReason* reason) {
  auto* device = cmd_list->get_device();
  if (!dlss::embedded::GetCommandRecordingMetadata(cmd_list->get_native(), metadata)
      || metadata->descriptor_set == 0u || metadata->pipeline_layout == 0u) {
    *reason = xegtao::FallbackReason::kNoMetadata;
    return false;
  }
  auto* data = renodx::utils::data::Get<DeviceData>(device);
  if (data == nullptr) {
    *reason = xegtao::FallbackReason::kBindingsMissing;
    return false;
  }
  const std::shared_lock lock(data->mutex);
  const auto found = data->tables.find(metadata->descriptor_set);
  if (found == data->tables.end()) {
    *reason = xegtao::FallbackReason::kBindingsMissing;
    return false;
  }
  *table = found->second;
  return true;
}

[[nodiscard]] inline bool ViewSize(
    reshade::api::device* device, const Slot& slot, std::uint32_t* width, std::uint32_t* height) {
  if (!slot.valid || slot.view.handle == 0u) return false;
  const auto resource = device->get_resource_from_view(slot.view);
  if (resource.handle == 0u) return false;
  const auto desc = device->get_resource_desc(resource);
  const auto view_desc = device->get_resource_view_desc(slot.view);
  const std::uint32_t level = view_desc.texture.first_level;
  *width = std::max(1u, desc.texture.width >> level);
  *height = std::max(1u, desc.texture.height >> level);
  return *width > 0u && *height > 0u;
}

// The first 80 bytes of POST_PROCESSING_HBAO_COMPUTE_CONSTANT_BUFFER (std140):
// _vfProjSetup (0), _vfProjCoef (16), _vfScreenRatio (32), _viNeoScale (48),
// _fDefRadius (64), _fDefNegInvSqrRadius, _fDefSqrRadius, _fDefMaxRadiusPixel.
struct HbaoConstants {
  float proj_setup[4] = {};
  float proj_coef[4] = {};
  float screen_ratio[4] = {};
  std::int32_t neo_scale[4] = {};
  float radius = 0.f;
  float neg_inv_sqr_radius = 0.f;
  float sqr_radius = 0.f;
  float max_radius_pixel = 0.f;
};
static_assert(sizeof(HbaoConstants) == 80u);

[[nodiscard]] inline bool ReadHbaoConstants(
    reshade::api::device* device, const Slot& cb, std::uint64_t dynamic_offset,
    HbaoConstants* out) {
  if (!cb.valid || cb.buffer.buffer.handle == 0u) return false;
  // Through the game's own persistent mapping; DGI maps the memory itself only when the game has not
  // (mapped_read.hpp, Dec 5 2026: mapping memory the game keeps mapped is invalid Vulkan).
  const std::uint64_t offset = cb.buffer.offset + dynamic_offset;
  if (!dlss::mapped_read::ReadGameBuffer(device, cb.buffer.buffer, offset, sizeof(HbaoConstants), out)) {
    return false;
  }
  for (const float value : out->proj_setup) {
    if (!std::isfinite(value)) return false;
  }
  for (const float value : out->proj_coef) {
    if (!std::isfinite(value)) return false;
  }
  return out->proj_setup[1] != 0.f && out->proj_coef[2] != 0.f
         && std::abs(out->proj_coef[0]) > 1e-6f && std::abs(out->proj_coef[1]) > 1e-6f;
}

// Set by the HBAO post-callback, consumed by the blur hook on the same thread
// (both dispatches are recorded back to back into one command buffer).
inline thread_local std::uint64_t traced_command_buffer = 0u;
// Skip Game AO Passes (Dec 3 2026): this AO chain's HBAO was skipped (its tile pass is then skipped too).
inline thread_local bool hbao_skipped = false;

struct HbaoCallback {
  using Context = renodx::utils::command_action::CommandContext<
      renodx::utils::command_action::DispatchArguments>;
  using Result = renodx::utils::command_action::CallbackResult<Context>;

  [[nodiscard]] Result operator()(Context& context) const {
    if (context.cmd_list == nullptr) return {};
    auto* device = context.cmd_list->get_device();
    if (device == nullptr || device->get_api() != reshade::api::device_api::vulkan) return {};
#ifdef DETROIT_RT_POC
    // RTAO probe (log only): where this AO pass sits against the SSR pass, whatever DGI's AO does.
    dlss::rt_poc::NoteAoPassRecorded(context.cmd_list->get_native());
#endif
    traced_command_buffer = 0u;
    hbao_skipped = false;
    if (!xegtao::g_enabled.load(std::memory_order_relaxed)) {
      xegtao::g_status.store(
          static_cast<std::uint32_t>(xegtao::Status::kOff), std::memory_order_relaxed);
      return {};
    }
    // Skip Game AO Passes (Dec 3 2026; xegtao_state.hpp g_skip_game_ao): DGI's AO is recorded in the HBAO's place (it
    // reads only the game's depth and the HBAO's constants, bound already) and the HBAO is skipped; if recording fails,
    // the HBAO runs and the game's own blur is used, as before. Not in Compare mode (the game's blur needs the HBAO).
    if (xegtao::g_skip_game_ao_ready.load(std::memory_order_relaxed)
        && xegtao::g_skip_game_ao.load(std::memory_order_relaxed)
        && !xegtao::g_skip_game_ao_failed.load(std::memory_order_relaxed)
        && xegtao::g_split_percent.load(std::memory_order_relaxed) == 0) {
      Result result = {};
      if (Trace(context)) {
        result.bypass = true;
        hbao_skipped = true;
        const auto skipped = xegtao::g_skipped_hbao.fetch_add(1u, std::memory_order_relaxed) + 1u;
        if (skipped == 1u || skipped % 3600u == 0u) {
          Log(reshade::log::level::info,
              std::format("Skip Game AO Passes: the game's HBAO skipped {} time(s), its AO chain's tile pass {} time(s) "
                          "(DGI's AO recorded in their place)",
                          skipped, xegtao::g_skipped_tiles.load(std::memory_order_relaxed)));
        }
      }
      return result;
    }
    // The game's HBAO runs as usual; XeGTAO is recorded right after it.
    Result result = {};
    result.post_callback = &PostHbao;
    return result;
  }

 private:
  static void PostHbao(Context& context, const void* /*data*/) { (void)Trace(context); }

  // Records DGI's AO for this AO chain (sets traced_command_buffer). False: a precondition failed (the reason is
  // published); the game's blur then runs.
  static bool Trace(Context& context) {
    if (context.cmd_list == nullptr) return false;
    auto* device = context.cmd_list->get_device();
    if (device == nullptr) return false;

    dlss::embedded::CommandRecordingMetadata metadata = {};
    Table table = {};
    auto reason = xegtao::FallbackReason::kNone;
    if (!LookupTable(context.cmd_list, &metadata, &table, &reason)) {
      SetFallback(reason);
      return false;
    }
    std::uint32_t depth_width = 0u;
    std::uint32_t depth_height = 0u;
    std::uint32_t ao_width = 0u;
    std::uint32_t ao_height = 0u;
    if (!ViewSize(device, table.slots[kSlotDepth], &depth_width, &depth_height)
        || !ViewSize(device, table.slots[kSlotOutput], &ao_width, &ao_height)) {
      SetFallback(xegtao::FallbackReason::kBindingsMissing);
      return false;
    }
    HbaoConstants hbao = {};
    if (!ReadHbaoConstants(
            device, table.slots[kSlotConstants], metadata.constants_dynamic_offset, &hbao)) {
      SetFallback(xegtao::FallbackReason::kConstantsUnreadable);
      return false;
    }

    // The AO grid must be the depth grid or an even reduction of it.
    const float scale_x = static_cast<float>(depth_width) / static_cast<float>(ao_width);
    const float scale_y = static_cast<float>(depth_height) / static_cast<float>(ao_height);
    const bool sizes_ok = ao_width <= depth_width && ao_height <= depth_height
                          && std::abs(scale_x - scale_y) < 0.1f * scale_x && scale_x <= 16.f
                          && depth_width <= 16384u && depth_height <= 16384u;
    {
      static std::atomic_uint32_t logged = 0u;
      if (logged.fetch_add(1u, std::memory_order_relaxed) < 2u) {
        namespace ssgi = dlss::ssgi;
        Log(reshade::log::level::info,
            std::format(
                "HBAO: depth={}x{} ao={}x{} groups={}x{} proj_setup=({},{}) proj_coef=({},{},{}) "
                "neo_scale=({},{},{},{}) game_radius={} max_radius_px={} | camera probe: "
                "near={} c={} tan=({},{})",
                depth_width, depth_height, ao_width, ao_height,
                context.arguments.group_count_x, context.arguments.group_count_y,
                hbao.proj_setup[0], hbao.proj_setup[1], hbao.proj_coef[0], hbao.proj_coef[1],
                hbao.proj_coef[2], hbao.neo_scale[0], hbao.neo_scale[1], hbao.neo_scale[2],
                hbao.neo_scale[3], hbao.radius, hbao.max_radius_pixel,
                ssgi::g_near.load(std::memory_order_relaxed),
                ssgi::g_depth_c.load(std::memory_order_relaxed),
                ssgi::g_tan_half_fov_x.load(std::memory_order_relaxed),
                ssgi::g_tan_half_fov_y.load(std::memory_order_relaxed)));
      }
    }
    if (!sizes_ok) {
      SetFallback(xegtao::FallbackReason::kSizeMismatch);
      return false;
    }

    const float tan_x = std::abs(hbao.proj_coef[0]);
    const float tan_y = std::abs(hbao.proj_coef[1]);
    const auto preset =
        xegtao::GetQualityPreset(xegtao::g_quality.load(std::memory_order_relaxed));
    dlss::embedded::XegtaoTraceInfo info = {};
    info.command_buffer = metadata.command_buffer;
    info.game_pipeline_layout = metadata.pipeline_layout;
    info.depth_width = depth_width;
    info.depth_height = depth_height;
    info.ao_width = ao_width;
    info.ao_height = ao_height;
    auto& c = info.constants;
    c.ao_viewport[0] = static_cast<float>(ao_width);
    c.ao_viewport[1] = static_cast<float>(ao_height);
    c.ao_viewport[2] = 1.f / static_cast<float>(ao_width);
    c.ao_viewport[3] = 1.f / static_cast<float>(ao_height);
    c.depth_size[0] = static_cast<float>(depth_width);
    c.depth_size[1] = static_cast<float>(depth_height);
    c.depth_size[2] = 1.f / static_cast<float>(depth_width);
    c.depth_size[3] = 1.f / static_cast<float>(depth_height);
    c.projection[0] = hbao.proj_setup[0];
    c.projection[1] = hbao.proj_setup[1];
    c.projection[2] = hbao.proj_coef[2];
    c.projection[3] = xegtao::kSkyViewZ;
    // NDC (uv * 2 - 1, y down) -> view space (x right, y up), per unit of view Z.
    c.ndc_to_view[0] = 2.f * tan_x;
    c.ndc_to_view[1] = -2.f * tan_y;
    c.ndc_to_view[2] = -tan_x;
    c.ndc_to_view[3] = tan_y;
    c.gtao[0] = std::clamp(xegtao::g_radius.load(std::memory_order_relaxed), 0.05f, 5.f);
    c.gtao[1] = xegtao::kFalloffRange;
    c.gtao[2] = xegtao::kFinalValuePower
                * std::clamp(xegtao::g_strength.load(std::memory_order_relaxed), 0.f, 3.f);
    // A negative beta tells the denoise pass to pass the raw AO through (Debug View: Raw AO).
    // Denoise Mode Off does the same; Light keeps more of the centre pixel.
    const int denoise_mode = std::clamp(xegtao::g_denoise_mode.load(std::memory_order_relaxed), 0, 2);
    c.gtao[3] = (xegtao::g_debug_view.load(std::memory_order_relaxed) == 1 || denoise_mode == 2)
                    ? -1.f
                    : (denoise_mode == 1 ? xegtao::kDenoiseBlurBetaLight
                                         : xegtao::kDenoiseBlurBeta);
    c.quality[0] = preset.slice_count;
    c.quality[1] = preset.steps_per_slice;
    c.quality[2] = std::clamp(std::log2(std::max(scale_x, 1.f)), 0.f, 4.f);
    c.quality[3] = 0.f;  // frame index, set by the runtime
    {
      const int split_percent =
          std::clamp(xegtao::g_split_percent.load(std::memory_order_relaxed), 0, 95);
      c.split[0] = split_percent > 0
                       ? std::floor(static_cast<float>(ao_width) * split_percent * 0.01f)
                       : 0.f;
      // Debug View 2 (Exaggerated AO): the denoise raises visibility to a high power.
      c.split[1] = xegtao::g_debug_view.load(std::memory_order_relaxed) == 2 ? 1.f : 0.f;
    }

    if (!dlss::embedded::RecordXegtaoTrace(info)) {
      SetFallback(xegtao::FallbackReason::kRuntimeRefused);
      return false;
    }
    traced_command_buffer = metadata.command_buffer;
    return true;
  }
};

struct BlurCallback {
  using Context = renodx::utils::command_action::CommandContext<
      renodx::utils::command_action::DispatchArguments>;
  using Result = renodx::utils::command_action::CallbackResult<Context>;

  [[nodiscard]] Result operator()(Context& context) const {
    if (context.cmd_list == nullptr) return {};
    auto* device = context.cmd_list->get_device();
    if (device == nullptr || device->get_api() != reshade::api::device_api::vulkan) return {};
    if (!xegtao::g_enabled.load(std::memory_order_relaxed)) {
      // (Switched off live between this chain's HBAO and its blur: one frame; the next HBAO runs again.)
      hbao_skipped = false;
      traced_command_buffer = 0u;
      return {};
    }
    if (xegtao::g_split_percent.load(std::memory_order_relaxed) > 0) {
      // Compare mode: the game's own blur runs for the whole frame (its AO stays left of the
      // split), then our denoise overwrites only the pixels right of it.
      Result result = {};
      result.post_callback = &PostBlur;
      return result;
    }
    return Run(context, true);
  }

 private:
  static void PostBlur(Context& context, const void* /*data*/) {
    (void)Run(context, false);  // on failure the game's full result simply stays
  }

  // Skip Game AO Passes (Dec 5 2026 code review): DGI's AO failed at the blur although this chain's HBAO was already
  // skipped, so the game's blur reads AO nothing wrote this frame (one wrong frame). The HBAO is no longer skipped
  // this session: a failure that repeats then shows the game's own AO, not a stale picture every frame.
  static void NoteSkipFailed(xegtao::FallbackReason reason) {
    if (xegtao::g_skip_game_ao_failed.exchange(true, std::memory_order_relaxed)) return;
    Log(reshade::log::level::warning,
        std::format("Skip Game AO Passes: DGI's AO failed after the game's HBAO was skipped (reason {}); the game's "
                    "AO passes run again for the rest of this session",
                    static_cast<std::uint32_t>(reason)));
  }

  [[nodiscard]] static Result Run(Context& context, bool bypass_game_blur) {
    const bool skipped = hbao_skipped;
    hbao_skipped = false;  // (the chain ends here)
    const auto fail = [skipped](xegtao::FallbackReason reason) {
      SetFallback(reason);
      if (skipped) NoteSkipFailed(reason);
      return Result{};
    };
    if (context.cmd_list == nullptr) return fail(xegtao::FallbackReason::kNoTrace);
    auto* device = context.cmd_list->get_device();
    if (device == nullptr) return fail(xegtao::FallbackReason::kNoTrace);

    const auto traced = traced_command_buffer;
    traced_command_buffer = 0u;
    if (traced == 0u) {
      // The HBAO post-callback already recorded why, unless it never ran.
      if (xegtao::g_status.load(std::memory_order_relaxed)
          != static_cast<std::uint32_t>(xegtao::Status::kGameFallback)) {
        SetFallback(xegtao::FallbackReason::kNoTrace);
      }
      return {};
    }

    dlss::embedded::CommandRecordingMetadata metadata = {};
    Table table = {};
    auto reason = xegtao::FallbackReason::kNone;
    if (!LookupTable(context.cmd_list, &metadata, &table, &reason)) return fail(reason);
    if (metadata.command_buffer != traced) return fail(xegtao::FallbackReason::kNoTrace);
    std::uint32_t ao_width = 0u;
    std::uint32_t ao_height = 0u;
    if (!ViewSize(device, table.slots[kSlotOutput], &ao_width, &ao_height)) {
      return fail(xegtao::FallbackReason::kBindingsMissing);
    }
    if (static_cast<std::uint64_t>(context.arguments.group_count_x) * 8u < ao_width
        || static_cast<std::uint64_t>(context.arguments.group_count_y) * 8u < ao_height) {
      return fail(xegtao::FallbackReason::kSizeMismatch);
    }

    dlss::embedded::XegtaoResolveInfo info = {};
    info.command_buffer = metadata.command_buffer;
    info.game_pipeline_layout = metadata.pipeline_layout;
    info.ao_width = ao_width;
    info.ao_height = ao_height;
    if (!dlss::embedded::RecordXegtaoResolve(info)) return fail(xegtao::FallbackReason::kRuntimeRefused);

    xegtao::g_fallback_reason.store(0u, std::memory_order_relaxed);
    xegtao::g_status.store(
        static_cast<std::uint32_t>(xegtao::Status::kActive), std::memory_order_relaxed);
    xegtao::g_active_tick_ms.store(dlss::ssgi::NowMs(), std::memory_order_relaxed);
    Result result = {};
    result.bypass = bypass_game_blur;  // the game's blur is replaced (kept in Compare mode)
    return result;
  }
};

// Skip Game AO Passes (Dec 3 2026): the AO chain's tile dilation (0x94C0FAD2 between this chain's skipped HBAO and its
// blur, in the same command buffer) is skipped too: it only feeds the blur DGI replaces. The same shader builds the
// TAA's tiles later in the frame (after the blur): that one always runs.
inline constexpr std::uint32_t kTileShaderCrc = renodx::games::detroitbecomehuman::game_shaders::kDilateTiles;
struct TileCallback {
  using Context = renodx::utils::command_action::CommandContext<
      renodx::utils::command_action::DispatchArguments>;
  using Result = renodx::utils::command_action::CallbackResult<Context>;

  [[nodiscard]] Result operator()(Context& context) const {
    if (context.cmd_list == nullptr || !hbao_skipped || traced_command_buffer == 0u) return {};
    if (traced_command_buffer != context.cmd_list->get_native()) return {};
    if (!xegtao::g_skip_game_ao.load(std::memory_order_relaxed)
        || xegtao::g_split_percent.load(std::memory_order_relaxed) != 0) {
      return {};
    }
    xegtao::g_skipped_tiles.fetch_add(1u, std::memory_order_relaxed);
    Result result = {};
    result.bypass = true;
    return result;
  }
};

inline constexpr HbaoCallback kHbaoCallback;
inline constexpr BlurCallback kBlurCallback;
inline constexpr TileCallback kTileCallback;

inline void Use(DWORD fdw_reason) {
  switch (fdw_reason) {
    case DLL_PROCESS_ATTACH:
      reshade::register_event<reshade::addon_event::init_device>(OnInitDevice);
      reshade::register_event<reshade::addon_event::destroy_device>(OnDestroyDevice);
      reshade::register_event<reshade::addon_event::update_descriptor_tables>(OnUpdateTables);
      reshade::register_event<reshade::addon_event::copy_descriptor_tables>(OnCopyTables);
      renodx::utils::command_action::Register(
          kHbaoCallback,
          {.shader_hash = kHbaoShaderCrc,
           .command_types = renodx::utils::command_action::COMMAND_TYPE_DISPATCH});
      renodx::utils::command_action::Register(
          kBlurCallback,
          {.shader_hash = kBlurShaderCrc,
           .command_types = renodx::utils::command_action::COMMAND_TYPE_DISPATCH});
      {
        // Skip Game AO Passes (Dec 3 2026; Off by default): its tile hook only when it was on at start (restart to
        // turn it on; turning it off works at once).
        // Dec 5 2026 menu cleanup: hidden and On by default, so the hook is only added when an AO that replaces the
        // game's (the menu's AO, or RT AO in RT builds) was on at start.
        const auto read = [](const char* key, float fallback) {
          float value = fallback;
          (void)reshade::get_config_value(nullptr, "renodx-preset1", key, value);
          return value;
        };
        bool replaced = read("AOSource", 0.f) >= 0.5f;
#ifdef DETROIT_RT_POC
        replaced = replaced || (read("RayTracing", 0.f) >= 0.5f && read("RtPocAo", 0.f) >= 0.5f);
#endif
        if (read("AOSkipGamePasses", 1.f) >= 0.5f && replaced) {
          renodx::utils::command_action::Register(
              kTileCallback,
              {.shader_hash = kTileShaderCrc,
               .command_types = renodx::utils::command_action::COMMAND_TYPE_DISPATCH});
          xegtao::g_skip_game_ao_ready.store(true, std::memory_order_relaxed);
        }
      }
      break;
    case DLL_PROCESS_DETACH:
      if (xegtao::g_skip_game_ao_ready.exchange(false, std::memory_order_relaxed)) {
        renodx::utils::command_action::Unregister(kTileCallback);
      }
      renodx::utils::command_action::Unregister(kBlurCallback);
      renodx::utils::command_action::Unregister(kHbaoCallback);
      reshade::unregister_event<reshade::addon_event::copy_descriptor_tables>(OnCopyTables);
      reshade::unregister_event<reshade::addon_event::update_descriptor_tables>(OnUpdateTables);
      reshade::unregister_event<reshade::addon_event::destroy_device>(OnDestroyDevice);
      reshade::unregister_event<reshade::addon_event::init_device>(OnInitDevice);
      break;
  }
}

}  // namespace renodx::games::detroitbecomehuman::ao_capture
