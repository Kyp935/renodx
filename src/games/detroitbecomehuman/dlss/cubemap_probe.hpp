/*
 * SPDX-License-Identifier: MIT
 *
 * Passive probe, changes nothing. Logs every cube-compatible texture the game creates
 * (size, mip levels, format, usage) and every render-target / depth view created on one,
 * so ReShade.log shows how large the reflection cubemaps are and whether any are drawn
 * into at run time (captured live) or only ever sampled (baked). Lines start with
 * "Detroit cubemap probe".
 */

#pragma once

#include <atomic>
#include <cstdint>
#include <format>
#include <mutex>
#include <string>
#include <unordered_set>

#include <Windows.h>

#include <include/reshade.hpp>

namespace renodx::games::detroitbecomehuman::cubemap_probe {

inline constexpr std::uint32_t kMaximumLogs = 600u;
// Off for release (Nov 30): the cubemap sizes it was written to find are known, and it
// logged one line per cubemap the game creates (~150 per session).
inline constexpr bool kLogEnabled = false;

inline std::atomic_uint32_t log_count = 0u;
inline std::mutex cube_mutex;
inline std::unordered_set<std::uint64_t> cube_resources;

inline void Log(const std::string& message) {
  if constexpr (!kLogEnabled) return;
  if (log_count.fetch_add(1u, std::memory_order_relaxed) >= kMaximumLogs) return;
  reshade::log::message(
      reshade::log::level::info, ("Detroit cubemap probe: " + message).c_str());
}

inline void OnInitResource(
    reshade::api::device* /*device*/,
    const reshade::api::resource_desc& desc,
    const reshade::api::subresource_data* /*initial_data*/,
    reshade::api::resource_usage /*initial_state*/,
    reshade::api::resource resource) {
  if (desc.type != reshade::api::resource_type::texture_2d
      || (desc.flags & reshade::api::resource_flags::cube_compatible)
             == reshade::api::resource_flags::none) {
    return;
  }
  {
    const std::scoped_lock lock(cube_mutex);
    cube_resources.insert(resource.handle);
  }
  Log(std::format(
      "create image=0x{:X} {}x{} layers={} levels={} format={} usage=0x{:X} flags=0x{:X}",
      resource.handle,
      desc.texture.width,
      desc.texture.height,
      static_cast<std::uint32_t>(desc.texture.depth_or_layers),
      static_cast<std::uint32_t>(desc.texture.levels),
      static_cast<std::uint32_t>(desc.texture.format),
      static_cast<std::uint32_t>(desc.usage),
      static_cast<std::uint32_t>(desc.flags)));
}

inline void OnDestroyResource(
    reshade::api::device* /*device*/, reshade::api::resource resource) {
  const std::scoped_lock lock(cube_mutex);
  cube_resources.erase(resource.handle);
}

// A render-target or depth view on a cube means something draws into it: a live capture
// (or a one-off prefilter pass at load time; the surrounding create lines tell them apart).
inline void OnInitResourceView(
    reshade::api::device* /*device*/,
    reshade::api::resource resource,
    reshade::api::resource_usage usage_type,
    const reshade::api::resource_view_desc& desc,
    reshade::api::resource_view view) {
  if ((usage_type & (reshade::api::resource_usage::render_target
                     | reshade::api::resource_usage::depth_stencil))
      == reshade::api::resource_usage::undefined) {
    return;
  }
  {
    const std::scoped_lock lock(cube_mutex);
    if (!cube_resources.contains(resource.handle)) return;
  }
  Log(std::format(
      "render view=0x{:X} image=0x{:X} usage=0x{:X} view_type={} format={} mip={}+{} layer={}+{}",
      view.handle,
      resource.handle,
      static_cast<std::uint32_t>(usage_type),
      static_cast<std::uint32_t>(desc.type),
      static_cast<std::uint32_t>(desc.format),
      desc.texture.first_level,
      desc.texture.level_count,
      desc.texture.first_layer,
      desc.texture.layer_count));
}

inline void Use(DWORD fdw_reason) {
  switch (fdw_reason) {
    case DLL_PROCESS_ATTACH:
      log_count.store(0u, std::memory_order_relaxed);
      reshade::register_event<reshade::addon_event::init_resource>(OnInitResource);
      reshade::register_event<reshade::addon_event::destroy_resource>(OnDestroyResource);
      reshade::register_event<reshade::addon_event::init_resource_view>(OnInitResourceView);
      break;
    case DLL_PROCESS_DETACH:
      reshade::unregister_event<reshade::addon_event::init_resource_view>(OnInitResourceView);
      reshade::unregister_event<reshade::addon_event::destroy_resource>(OnDestroyResource);
      reshade::unregister_event<reshade::addon_event::init_resource>(OnInitResource);
      break;
  }
}

}  // namespace renodx::games::detroitbecomehuman::cubemap_probe
