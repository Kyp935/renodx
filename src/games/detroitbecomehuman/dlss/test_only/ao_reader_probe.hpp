/*
 * SPDX-License-Identifier: MIT
 *
 * AO reader probe (Dec 3 2026, log only; review Worth 17: "skip the game's HBAO when DGI's AO replaces it ... check with
 * a capture that nothing else reads those images"). Active only with [renodx-preset1] AoReaderProbe=1 at start.
 *
 * The game's AO chain: depth downsample (0x3716A34F), HBAO (0x2D2071B2, writes packed depth+AO and a tile mask), tile
 * dilation (0x94C0FAD2), blur (0xE9DF0773, writes OutOcclusion). DGI's AO (ao_capture.hpp) runs after the HBAO and
 * replaces the blur, so the HBAO and tile results are thrown away - unless something else reads them.
 *
 * This notes every image and buffer the HBAO and tile passes have bound for writing (storage descriptors: the
 * "targets"), and then, for every draw and dispatch, which of its bound descriptor sets hold a target: the shader
 * hash, set, binding and array element are counted. The AO passes themselves (HBAO, tile, blur) are left out. A
 * binding only says the shader COULD read it (the game also binds big shared texture arrays); one that shows up here
 * needs a look at that shader's code. Log lines "Detroit AO reader probe:" every 10 s.
 */

#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <format>
#include <map>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <include/reshade.hpp>

#include "../../../../utils/shader.hpp"
#include "../../game_shaders.hpp"  // the game's shader hashes (Dec 10 2026)

namespace renodx::games::detroitbecomehuman::ao_reader_probe {

inline constexpr std::uint32_t kDownsampleShader = renodx::games::detroitbecomehuman::game_shaders::kDepthMin4x;
inline constexpr std::uint32_t kHbaoShader = renodx::games::detroitbecomehuman::game_shaders::kHbao;
inline constexpr std::uint32_t kTileShader = renodx::games::detroitbecomehuman::game_shaders::kDilateTiles;
inline constexpr std::uint32_t kBlurShader = renodx::games::detroitbecomehuman::game_shaders::kHbaoBlur;

struct Entry {
  std::uint32_t binding = 0u;
  std::uint32_t element = 0u;
  std::uint32_t type = 0u;  // reshade::api::descriptor_type
  std::uint64_t resource = 0u;
};

struct Bound {
  std::array<std::vector<std::uint64_t>, 2u> sets;  // [0] graphics, [1] compute: descriptor table per set index
  std::uint32_t last_compute = 0u;  // the last compute shader dispatched in this command list (AO chain order)
};

struct State {
  std::mutex mutex;
  std::unordered_map<std::uint64_t, std::vector<Entry>> tables;
  std::unordered_map<std::uint64_t, Bound> bound;  // command list -> bound tables
  std::unordered_map<std::uint64_t, std::string> targets;  // resource -> who writes it (text)
  // (shader hash, stage, set, binding, element) -> times seen with a target bound
  std::map<std::array<std::uint64_t, 6u>, std::uint32_t> readers;
  std::uint64_t start_ms = 0u;
  std::uint32_t draws = 0u;
  std::uint32_t dispatches = 0u;
  std::uint32_t ao_passes = 0u;
  std::uint32_t tile_in_chain = 0u;   // 0x94C0FAD2 right after the HBAO (or itself) in the same command list
  std::uint32_t tile_elsewhere = 0u;  // 0x94C0FAD2 anywhere else (a shared helper?)
  std::map<std::uint32_t, std::uint32_t> tile_elsewhere_after;  // the compute shader before it -> times
  bool targets_logged = false;
};

inline std::atomic<bool> g_registered{false};
inline State* g_state = nullptr;

inline void Log(const std::string& text) {
  reshade::log::message(reshade::log::level::info, ("Detroit AO reader probe: " + text).c_str());
}

[[nodiscard]] inline std::uint64_t NowMs() {
  return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
                                        std::chrono::steady_clock::now().time_since_epoch())
                                        .count());
}

[[nodiscard]] inline bool Wanted() {
  static const bool on = [] {
    float value = 0.f;
    (void)reshade::get_config_value(nullptr, "renodx-preset1", "AoReaderProbe", value);
    return value >= 0.5f;
  }();
  return on;
}

// The resource behind one descriptor of an update (0 = none / not an image or storage buffer).
[[nodiscard]] inline std::uint64_t ResourceOf(reshade::api::device* device, reshade::api::descriptor_type type,
                                              const void* descriptors, std::uint32_t index) {
  using T = reshade::api::descriptor_type;
  reshade::api::resource_view view = {0u};
  switch (type) {
    case T::sampler_with_resource_view:
      view = static_cast<const reshade::api::sampler_with_resource_view*>(descriptors)[index].view;
      break;
    case T::shader_resource_view:
    case T::unordered_access_view:
    case T::buffer_shader_resource_view:
    case T::buffer_unordered_access_view:
      view = static_cast<const reshade::api::resource_view*>(descriptors)[index];
      break;
    case T::shader_storage_buffer:
      return static_cast<const reshade::api::buffer_range*>(descriptors)[index].buffer.handle;
    default:
      return 0u;
  }
  if (view.handle == 0u || device == nullptr) return 0u;
  return device->get_resource_from_view(view).handle;
}

[[nodiscard]] inline bool IsStorage(std::uint32_t type) {
  using T = reshade::api::descriptor_type;
  return type == static_cast<std::uint32_t>(T::unordered_access_view)
         || type == static_cast<std::uint32_t>(T::buffer_unordered_access_view)
         || type == static_cast<std::uint32_t>(T::shader_storage_buffer);
}

inline void SetEntry(std::vector<Entry>* entries, const Entry& entry) {
  for (auto& e : *entries) {
    if (e.binding == entry.binding && e.element == entry.element) {
      e = entry;
      return;
    }
  }
  entries->push_back(entry);
}

inline bool OnUpdateTables(reshade::api::device* device, std::uint32_t count,
                           const reshade::api::descriptor_table_update* updates) {
  if (g_state == nullptr || updates == nullptr) return false;
  const std::lock_guard lock(g_state->mutex);
  for (std::uint32_t u = 0u; u < count; ++u) {
    const auto& update = updates[u];
    if (update.descriptors == nullptr || update.table.handle == 0u) continue;
    auto& entries = g_state->tables[update.table.handle];
    for (std::uint32_t i = 0u; i < update.count; ++i) {
      const std::uint64_t resource = ResourceOf(device, update.type, update.descriptors, i);
      SetEntry(&entries, {update.binding, update.array_offset + i, static_cast<std::uint32_t>(update.type), resource});
    }
  }
  return false;
}

inline bool OnCopyTables(reshade::api::device*, std::uint32_t count, const reshade::api::descriptor_table_copy* copies) {
  if (g_state == nullptr || copies == nullptr) return false;
  const std::lock_guard lock(g_state->mutex);
  for (std::uint32_t c = 0u; c < count; ++c) {
    const auto& copy = copies[c];
    const auto source = g_state->tables.find(copy.source_table.handle);
    if (source == g_state->tables.end()) continue;
    const std::vector<Entry> from = source->second;
    auto& to = g_state->tables[copy.dest_table.handle];
    for (std::uint32_t i = 0u; i < copy.count; ++i) {
      for (const auto& e : from) {
        if (e.binding == copy.source_binding && e.element == copy.source_array_offset + i) {
          SetEntry(&to, {copy.dest_binding, copy.dest_array_offset + i, e.type, e.resource});
        }
      }
    }
  }
  return false;
}

inline void OnBindTables(reshade::api::command_list* cmd_list, reshade::api::shader_stage stages,
                         reshade::api::pipeline_layout, std::uint32_t first, std::uint32_t count,
                         const reshade::api::descriptor_table* tables) {
  if (g_state == nullptr || cmd_list == nullptr || tables == nullptr) return;
  const bool compute = (static_cast<std::uint32_t>(stages) & static_cast<std::uint32_t>(reshade::api::shader_stage::compute))
                       != 0u;
  const bool graphics = (static_cast<std::uint32_t>(stages) & ~static_cast<std::uint32_t>(reshade::api::shader_stage::compute))
                        != 0u;
  const std::lock_guard lock(g_state->mutex);
  auto& bound = g_state->bound[cmd_list->get_native()];
  for (int s = 0; s < 2; ++s) {
    if ((s == 0 && !graphics) || (s == 1 && !compute)) continue;
    auto& sets = bound.sets[static_cast<std::size_t>(s)];
    if (sets.size() < first + count) sets.resize(first + count, 0u);
    for (std::uint32_t i = 0u; i < count; ++i) sets[first + i] = tables[i].handle;
  }
}

inline void MaybeSummary() {
  const std::uint64_t now = NowMs();
  if (g_state->start_ms == 0u) g_state->start_ms = now;
  if (now < g_state->start_ms + 10000u) return;
  std::string text = std::format("{} draws, {} dispatches ({} of the game's AO chain) in 10 s; tile shader 0x94C0FAD2 "
                                 "in the AO chain {}, elsewhere {} (after:",
                                 g_state->draws, g_state->dispatches, g_state->ao_passes, g_state->tile_in_chain,
                                 g_state->tile_elsewhere);
  for (const auto& [before, times] : g_state->tile_elsewhere_after) text += std::format(" 0x{:08X} {}x", before, times);
  text += std::format("); {} target(s) (set 0 outputs of the chain's HBAO / tile); other shaders with a target bound: ",
                      g_state->targets.size());
  if (g_state->readers.empty()) text += "NONE";
  std::uint32_t listed = 0u;
  for (const auto& [key, times] : g_state->readers) {
    if (++listed > 40u) {
      text += " ...";
      break;
    }
    text += std::format("[{} 0x{:08X} set {} binding {} element {} target 0x{:X}: {}x] ", key[1] == 1u ? "cs" : "ps/vs",
                        static_cast<std::uint32_t>(key[0]), key[2], key[3], key[4], key[5], times);
  }
  Log(text);
  g_state->readers.clear();
  g_state->draws = 0u;
  g_state->dispatches = 0u;
  g_state->ao_passes = 0u;
  g_state->tile_in_chain = 0u;
  g_state->tile_elsewhere = 0u;
  g_state->tile_elsewhere_after.clear();
  g_state->start_ms = now;
}

inline void Check(reshade::api::command_list* cmd_list, bool compute) {
  if (g_state == nullptr || cmd_list == nullptr) return;
  auto* shader_data = cmd_list->get_private_data<renodx::utils::shader::CommandListData>();
  std::uint32_t hash = 0u;
  if (shader_data != nullptr) {
    hash = compute ? renodx::utils::shader::GetCurrentComputeShaderHash(shader_data)
                   : renodx::utils::shader::GetCurrentPixelShaderHash(shader_data);
    if (!compute && hash == 0u) hash = renodx::utils::shader::GetCurrentVertexShaderHash(shader_data);
  }
  auto* device = cmd_list->get_device();
  const std::lock_guard lock(g_state->mutex);
  if (compute) {
    ++g_state->dispatches;
  } else {
    ++g_state->draws;
  }
  const auto bound = g_state->bound.find(cmd_list->get_native());
  if (bound == g_state->bound.end()) {
    MaybeSummary();
    return;
  }
  const auto& sets = bound->second.sets[compute ? 1u : 0u];
  // The AO chain: HBAO, then the tile shader right after it (it also runs elsewhere: a shared helper), then the blur.
  bool writer = false;
  bool ao_pass = false;
  if (compute) {
    const std::uint32_t before = bound->second.last_compute;
    if (hash == kHbaoShader) {
      writer = true;
    } else if (hash == kTileShader) {
      if (before == kHbaoShader || before == kTileShader) {
        writer = true;
        ++g_state->tile_in_chain;
      } else {
        ++g_state->tile_elsewhere;
        ++g_state->tile_elsewhere_after[before];
      }
    }
    ao_pass = writer || hash == kBlurShader || hash == kDownsampleShader;
    bound->second.last_compute = hash;
  }
  if (ao_pass) ++g_state->ao_passes;
  for (std::size_t s = 0u; s < sets.size(); ++s) {
    const auto table = g_state->tables.find(sets[s]);
    if (table == g_state->tables.end()) continue;
    for (const auto& e : table->second) {
      if (e.resource == 0u) continue;
      // (Set 0 only: the passes' own sets. Set 1 still holds what earlier passes bound, e.g. 2048x2048 images.)
      if (writer && s == 0u && IsStorage(e.type) && g_state->targets.count(e.resource) == 0u) {
        std::string what = std::format("0x{:08X} set {} binding {} element {}", hash, s, e.binding, e.element);
        if (device != nullptr && e.type != static_cast<std::uint32_t>(reshade::api::descriptor_type::shader_storage_buffer)) {
          const auto desc = device->get_resource_desc(reshade::api::resource{e.resource});
          what += std::format(", {}x{} format {}", desc.texture.width, desc.texture.height,
                              static_cast<std::uint32_t>(desc.texture.format));
        }
        g_state->targets.emplace(e.resource, what);
        Log(std::format("target 0x{:X}: written by {}", e.resource, what));
        continue;
      }
      if (ao_pass) continue;
      if (g_state->targets.count(e.resource) != 0u) {
        ++g_state->readers[{hash, compute ? 1u : 0u, s, e.binding, e.element, e.resource}];
      }
    }
  }
  MaybeSummary();
}

inline bool OnDispatch(reshade::api::command_list* cmd_list, std::uint32_t, std::uint32_t, std::uint32_t) {
  Check(cmd_list, true);
  return false;
}
inline bool OnDraw(reshade::api::command_list* cmd_list, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t) {
  Check(cmd_list, false);
  return false;
}
inline bool OnDrawIndexed(reshade::api::command_list* cmd_list, std::uint32_t, std::uint32_t, std::uint32_t,
                          std::int32_t, std::uint32_t) {
  Check(cmd_list, false);
  return false;
}
inline bool OnDrawOrDispatchIndirect(reshade::api::command_list* cmd_list, reshade::api::indirect_command type,
                                     reshade::api::resource, std::uint64_t, std::uint32_t, std::uint32_t) {
  Check(cmd_list, type == reshade::api::indirect_command::dispatch);
  return false;
}

// Called from ao_capture's init_device: registers the probe's events once, only with AoReaderProbe=1.
inline void MaybeStart() {
  if (!Wanted() || g_registered.exchange(true)) return;
  g_state = new State();
  reshade::register_event<reshade::addon_event::update_descriptor_tables>(OnUpdateTables);
  reshade::register_event<reshade::addon_event::copy_descriptor_tables>(OnCopyTables);
  reshade::register_event<reshade::addon_event::bind_descriptor_tables>(OnBindTables);
  reshade::register_event<reshade::addon_event::dispatch>(OnDispatch);
  reshade::register_event<reshade::addon_event::draw>(OnDraw);
  reshade::register_event<reshade::addon_event::draw_indexed>(OnDrawIndexed);
  reshade::register_event<reshade::addon_event::draw_or_dispatch_indirect>(OnDrawOrDispatchIndirect);
  Log("on (AoReaderProbe=1, log only): which shaders have the HBAO / tile passes' outputs bound; a summary every 10 s");
}

}  // namespace renodx::games::detroitbecomehuman::ao_reader_probe
