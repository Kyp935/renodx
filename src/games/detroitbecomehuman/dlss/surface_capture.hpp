/*
 * SPDX-License-Identifier: MIT
 *
 * Diagnostic only, and inactive unless a file named "DGI-surface-capture.enable" sits next to
 * DetroitBecomeHuman.exe (checked once at start-up). Without that file nothing below is
 * registered and the game is untouched.
 *
 * When enabled, a "DGI Diagnostics" tab in the ReShade overlay has one button. Pressing it
 * copies the images two of the game's passes read, at the moment they read them, and saves
 * them as raw files plus a .txt description each in "<game folder>\dgi-surface-capture\<time>\":
 *  - the skin pass (pixel shader 0x64C6F05C, the second half of the game's screen-space
 *    subsurface scattering): depth, albedo, specular and diffuse lighting (bindings 2..6);
 *  - the cubemap reflection pass (pixel shader 0x32EC9A05, drawn just before the skin pass):
 *    packed normals, specular colour + roughness, TAA flags (bindings 5, 7, 8).
 * The game's picture is not changed. Purpose: find out what the game's albedo image
 * (g_tsAlbedoMap) holds outside skin, e.g. whether its alpha is the roughness the cubemap
 * pass uses. ReShade.log lines start with "Detroit surface capture".
 *
 * How: both passes are draws inside render passes, where copies are not allowed, so the
 * draws only note which images are bound to them (set 0). The copies are recorded at the
 * next compute dispatch in the skin pass's command buffer, which is outside any render pass
 * (in captured frames the game's next command after the skin pass is a compute dispatch).
 * They go into CPU-readable buffers that are written to disk 10 presents later, when the GPU
 * has long finished that frame.
 */

#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <ctime>
#include <filesystem>
#include <format>
#include <fstream>
#include <mutex>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include <Windows.h>

#include <include/reshade.hpp>

#include "../../../utils/command_action.hpp"
#include "../game_shaders.hpp"  // the game's shader hashes (Dec 10 2026)

namespace renodx::games::detroitbecomehuman::surface_capture {

inline constexpr std::uint32_t kSkinPassShaderCrc = renodx::games::detroitbecomehuman::game_shaders::kSkinPass;
inline constexpr std::uint32_t kCubemapPassShaderCrc = renodx::games::detroitbecomehuman::game_shaders::kCubemapPass;
inline constexpr std::uint32_t kFirstBinding = 2u;
inline constexpr std::uint32_t kTrackedBindingCount = 8u;  // set 0 bindings 2..9

struct Target {
  std::uint32_t binding = 0u;
  const char* name = "";
};
inline constexpr std::array<Target, 5u> kSkinTargets = {{
    {2u, "skin-b2-linear-depth"},
    {3u, "skin-b3-albedo"},
    {4u, "skin-b4-specular-lighting"},
    {5u, "skin-b5-diffuse-h-pass"},
    {6u, "skin-b6-diffuse-v-pass"},
}};
inline constexpr std::array<Target, 3u> kCubemapTargets = {{
    {5u, "cubemap-b5-normal-packed"},
    {7u, "cubemap-b7-specular-colour-roughness"},
    {8u, "cubemap-b8-taa-flags"},
}};
inline constexpr std::uint32_t kPresentsBeforeReadback = 10u;
inline constexpr std::uint32_t kTimeoutPresents = 600u;
inline constexpr std::size_t kMaximumTrackedTables = 262144u;
inline constexpr const wchar_t* kEnableFileName = L"DGI-surface-capture.enable";

using Views = std::array<reshade::api::resource_view, kTrackedBindingCount>;

enum class Phase : std::uint32_t {
  kIdle,
  kArmed,               // waiting for the skin pass
  kWaitingForDispatch,  // skin pass seen, waiting for a point outside the render pass
  kCopied,              // copies recorded, waiting before reading them back
};

struct Copy {
  std::uint32_t binding = 0u;
  const char* name = "";
  reshade::api::resource image = {0u};
  reshade::api::resource_desc desc = {};
  reshade::api::format view_format = reshade::api::format::unknown;
  reshade::api::resource buffer = {0u};  // owned CPU-readable buffer
  std::uint32_t row_pitch = 0u;
  std::uint64_t size = 0u;
};

struct State {
  std::mutex mutex;  // guards everything in State
  Phase phase = Phase::kIdle;
  std::uint32_t presents = 0u;
  std::uintptr_t command_list = 0u;  // command list that drew the skin pass
  reshade::api::device* device = nullptr;
  Views views = {};                          // skin pass
  Views cubemap_views = {};                  // cubemap pass seen while armed
  std::uintptr_t cubemap_command_list = 0u;  // its command list (0 = not seen)
  std::vector<Copy> copies;
  std::string status = "Not captured yet.";
};

inline std::atomic_bool g_enabled = false;
inline State g_state;
// Mirror of g_state.phase for the hot paths (every dispatch / draw), read without the lock.
inline std::atomic<Phase> g_phase = Phase::kIdle;

// Descriptor set -> images at bindings 2..9, kept up to date from every descriptor write.
inline std::mutex g_tables_mutex;
inline std::unordered_map<std::uint64_t, Views> g_tables;

// Must be called with g_state.mutex held.
inline void SetPhase(Phase phase) {
  g_state.phase = phase;
  g_phase.store(phase, std::memory_order_relaxed);
}

// Last graphics descriptor set 0 bound on this thread (command buffers are recorded by one
// thread at a time, so the skin-pass draw that follows on the same thread sees its own set).
inline thread_local std::uintptr_t t_bound_command_list = 0u;
inline thread_local std::uint64_t t_bound_set_zero = 0u;

inline void Log(reshade::log::level level, const std::string& message) {
  reshade::log::message(level, ("Detroit surface capture: " + message).c_str());
}

[[nodiscard]] inline std::filesystem::path ExeDirectory() {
  wchar_t buffer[MAX_PATH] = {};
  const DWORD length = GetModuleFileNameW(nullptr, buffer, MAX_PATH);
  if (length == 0u || length >= MAX_PATH) return {};
  return std::filesystem::path(buffer).parent_path();
}

[[nodiscard]] inline int IndexOf(std::uint32_t binding) {
  if (binding < kFirstBinding || binding >= kFirstBinding + kTrackedBindingCount) return -1;
  return static_cast<int>(binding - kFirstBinding);
}

[[nodiscard]] inline reshade::api::resource_view ReadView(
    const reshade::api::descriptor_table_update& update, std::uint32_t element) {
  switch (update.type) {
    case reshade::api::descriptor_type::sampler_with_resource_view:
      return static_cast<const reshade::api::sampler_with_resource_view*>(update.descriptors)[element].view;
    case reshade::api::descriptor_type::shader_resource_view:
      return static_cast<const reshade::api::resource_view*>(update.descriptors)[element];
    default:
      return {0u};
  }
}

inline bool OnUpdateTables(
    reshade::api::device* /*device*/,
    std::uint32_t count,
    const reshade::api::descriptor_table_update* updates) {
  if (!g_enabled.load(std::memory_order_relaxed) || count == 0u || updates == nullptr) return false;
  for (std::uint32_t i = 0u; i < count; ++i) {
    const auto& update = updates[i];
    if (update.table.handle == 0u || update.array_offset != 0u || update.count == 0u
        || update.descriptors == nullptr) {
      continue;
    }
    // A Vulkan write with several descriptors continues into the following bindings
    // (each of these bindings holds one image).
    for (std::uint32_t element = 0u; element < update.count; ++element) {
      const int index = IndexOf(update.binding + element);
      if (index < 0) continue;
      const auto view = ReadView(update, element);
      const std::scoped_lock lock(g_tables_mutex);
      if (g_tables.size() >= kMaximumTrackedTables) g_tables.clear();
      g_tables[update.table.handle][static_cast<std::size_t>(index)] = view;
    }
  }
  return false;
}

inline bool OnCopyTables(
    reshade::api::device* /*device*/,
    std::uint32_t count,
    const reshade::api::descriptor_table_copy* copies) {
  if (!g_enabled.load(std::memory_order_relaxed) || count == 0u || copies == nullptr) return false;
  const std::scoped_lock lock(g_tables_mutex);
  for (std::uint32_t i = 0u; i < count; ++i) {
    const auto& copy = copies[i];
    if (copy.source_array_offset != 0u || copy.dest_array_offset != 0u) continue;
    for (std::uint32_t element = 0u; element < copy.count; ++element) {
      const int source = IndexOf(copy.source_binding + element);
      const int dest = IndexOf(copy.dest_binding + element);
      if (source < 0 || dest < 0) continue;
      reshade::api::resource_view view = {0u};
      const auto found = g_tables.find(copy.source_table.handle);
      if (found != g_tables.end()) view = found->second[static_cast<std::size_t>(source)];
      g_tables[copy.dest_table.handle][static_cast<std::size_t>(dest)] = view;
    }
  }
  return false;
}

inline void OnBindTables(
    reshade::api::command_list* cmd_list,
    reshade::api::shader_stage stages,
    reshade::api::pipeline_layout /*layout*/,
    std::uint32_t first,
    std::uint32_t count,
    const reshade::api::descriptor_table* tables) {
  if (!g_enabled.load(std::memory_order_relaxed) || cmd_list == nullptr || tables == nullptr
      || first != 0u || count == 0u
      || (stages & reshade::api::shader_stage::pixel) == static_cast<reshade::api::shader_stage>(0)) {
    return;
  }
  t_bound_command_list = reinterpret_cast<std::uintptr_t>(cmd_list);
  t_bound_set_zero = tables[0].handle;
}

// Views bound as set 0 for this draw (false if the bind or the set's writes were not seen).
[[nodiscard]] inline bool BoundViews(std::uintptr_t key, Views* views) {
  if (t_bound_command_list != key || t_bound_set_zero == 0u) return false;
  const std::scoped_lock tables_lock(g_tables_mutex);
  const auto found = g_tables.find(t_bound_set_zero);
  if (found == g_tables.end()) return false;
  *views = found->second;
  return true;
}

// The cubemap pass (drawn before the skin pass): remember its images for the copy.
inline void NoteCubemapPass(reshade::api::command_list* cmd_list) {
  if (!g_enabled.load(std::memory_order_relaxed) || cmd_list == nullptr
      || g_phase.load(std::memory_order_relaxed) != Phase::kArmed) {
    return;
  }
  const auto key = reinterpret_cast<std::uintptr_t>(cmd_list);
  Views views = {};
  if (!BoundViews(key, &views)) return;
  const std::scoped_lock lock(g_state.mutex);
  if (g_state.phase != Phase::kArmed) return;
  g_state.cubemap_views = views;
  g_state.cubemap_command_list = key;
}

// The skin pass: note its images; the copies happen at the next dispatch (see OnDispatch).
inline void NoteSkinPass(reshade::api::command_list* cmd_list) {
  if (!g_enabled.load(std::memory_order_relaxed) || cmd_list == nullptr
      || g_phase.load(std::memory_order_relaxed) != Phase::kArmed) {
    return;
  }
  const auto key = reinterpret_cast<std::uintptr_t>(cmd_list);
  const bool bound = t_bound_command_list == key && t_bound_set_zero != 0u;
  Views views = {};
  const bool known = bound && BoundViews(key, &views);
  const std::scoped_lock lock(g_state.mutex);
  if (g_state.phase != Phase::kArmed) return;
  if (!bound) {
    g_state.status = "The skin pass ran, but its descriptor set was not seen being bound. Try again.";
    Log(reshade::log::level::warning, "skin pass without a tracked bind of set 0");
    SetPhase(Phase::kIdle);
    return;
  }
  if (!known) {
    g_state.status = std::format(
        "The skin pass ran, but its images are unknown (set 0x{:X} was never seen being written). "
        "Try again.",
        t_bound_set_zero);
    Log(reshade::log::level::warning, g_state.status);
    SetPhase(Phase::kIdle);
    return;
  }
  g_state.views = views;
  g_state.command_list = key;
  g_state.device = cmd_list->get_device();
  SetPhase(Phase::kWaitingForDispatch);
  g_state.presents = 0u;
  g_state.status = "Skin pass found, copying...";
  Log(reshade::log::level::info,
      std::format("skin pass found: set 0x{:X}; cubemap pass {}",
                  t_bound_set_zero,
                  g_state.cubemap_command_list == key ? "seen in the same command list"
                                                      : "not seen in this command list"));
}

template <typename Arguments>
inline constexpr bool kIsDraw =
    std::is_same_v<Arguments, renodx::utils::command_action::DrawArguments>
    || std::is_same_v<Arguments, renodx::utils::command_action::DrawIndexedArguments>;

template <typename Arguments>
using DrawResult = renodx::utils::command_action::CallbackResult<
    renodx::utils::command_action::CommandContext<Arguments>>;

struct SkinPassCallback {
  template <typename Arguments>
    requires(kIsDraw<Arguments>)
  [[nodiscard]] DrawResult<Arguments> operator()(
      renodx::utils::command_action::CommandContext<Arguments>& context) const {
    NoteSkinPass(context.cmd_list);
    return {};
  }
};

struct CubemapPassCallback {
  template <typename Arguments>
    requires(kIsDraw<Arguments>)
  [[nodiscard]] DrawResult<Arguments> operator()(
      renodx::utils::command_action::CommandContext<Arguments>& context) const {
    NoteCubemapPass(context.cmd_list);
    return {};
  }
};

inline constexpr SkinPassCallback kSkinPassCallback;
inline constexpr CubemapPassCallback kCubemapPassCallback;

// Must be called with g_state.mutex held.
inline void RecordCopies(reshade::api::command_list* cmd_list) {
  auto* device = cmd_list->get_device();
  g_state.copies.clear();
  std::string skipped;
  struct Source {
    Target target;
    reshade::api::resource_view view;
  };
  std::vector<Source> sources;
  for (const auto& target : kSkinTargets) {
    sources.push_back({target, g_state.views[static_cast<std::size_t>(IndexOf(target.binding))]});
  }
  if (g_state.cubemap_command_list == g_state.command_list) {
    for (const auto& target : kCubemapTargets) {
      sources.push_back(
          {target, g_state.cubemap_views[static_cast<std::size_t>(IndexOf(target.binding))]});
    }
  } else {
    skipped += " cubemap-pass:not-seen";
  }
  for (const auto& source : sources) {
    const auto view = source.view;
    const char* name = source.target.name;
    if (view.handle == 0u) {
      skipped += std::format(" {}:unbound", name);
      continue;
    }
    const auto image = device->get_resource_from_view(view);
    if (image.handle == 0u) {
      skipped += std::format(" {}:no-image", name);
      continue;
    }
    const auto desc = device->get_resource_desc(image);
    if (desc.type != reshade::api::resource_type::texture_2d || desc.texture.samples != 1u) {
      skipped += std::format(" {}:not-plain-2d", name);
      continue;
    }
    const auto view_format = device->get_resource_view_desc(view).format;
    std::uint32_t row_pitch = reshade::api::format_row_pitch(desc.texture.format, desc.texture.width);
    if (row_pitch == 0u) row_pitch = reshade::api::format_row_pitch(view_format, desc.texture.width);
    if (row_pitch == 0u) {
      skipped += std::format(" {}:unknown-format-{}", name, static_cast<std::uint32_t>(desc.texture.format));
      continue;
    }
    const std::uint64_t size = static_cast<std::uint64_t>(row_pitch) * desc.texture.height;
    reshade::api::resource buffer = {0u};
    if (!device->create_resource(
            reshade::api::resource_desc(size, reshade::api::memory_heap::gpu_to_cpu,
                                        reshade::api::resource_usage::copy_dest),
            nullptr, reshade::api::resource_usage::copy_dest, &buffer)
        || buffer.handle == 0u) {
      skipped += std::format(" {}:no-buffer", name);
      continue;
    }
    // The pass that bound this image sampled it, so it is in the shader-read layout.
    cmd_list->barrier(image, reshade::api::resource_usage::shader_resource,
                      reshade::api::resource_usage::copy_source);
    cmd_list->copy_texture_to_buffer(image, 0u, nullptr, buffer, 0u, 0u, 0u);
    cmd_list->barrier(image, reshade::api::resource_usage::copy_source,
                      reshade::api::resource_usage::shader_resource);
    g_state.copies.push_back({
        .binding = source.target.binding,
        .name = name,
        .image = image,
        .desc = desc,
        .view_format = view_format,
        .buffer = buffer,
        .row_pitch = row_pitch,
        .size = size,
    });
  }
  g_state.device = device;
  SetPhase(Phase::kCopied);
  g_state.presents = 0u;
  g_state.status = std::format("Copied {} image(s), saving shortly...", g_state.copies.size());
  Log(reshade::log::level::info,
      std::format("recorded {} copies{}{}", g_state.copies.size(),
                  skipped.empty() ? "" : ", skipped:", skipped));
}

inline bool OnDispatch(
    reshade::api::command_list* cmd_list,
    std::uint32_t /*group_count_x*/,
    std::uint32_t /*group_count_y*/,
    std::uint32_t /*group_count_z*/) {
  if (!g_enabled.load(std::memory_order_relaxed) || cmd_list == nullptr
      || g_phase.load(std::memory_order_relaxed) != Phase::kWaitingForDispatch) {
    return false;
  }
  const std::scoped_lock lock(g_state.mutex);
  if (g_state.phase != Phase::kWaitingForDispatch
      || g_state.command_list != reinterpret_cast<std::uintptr_t>(cmd_list)) {
    return false;
  }
  RecordCopies(cmd_list);
  return false;
}

[[nodiscard]] inline std::string TimeStamp() {
  const std::time_t now = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
  std::tm local = {};
  localtime_s(&local, &now);
  return std::format("{:04}-{:02}-{:02}_{:02}-{:02}-{:02}",
                     local.tm_year + 1900, local.tm_mon + 1, local.tm_mday,
                     local.tm_hour, local.tm_min, local.tm_sec);
}

// Must be called with g_state.mutex held.
inline void WriteFiles() {
  auto* device = g_state.device;
  const auto folder = ExeDirectory() / "dgi-surface-capture" / TimeStamp();
  std::error_code error;
  std::filesystem::create_directories(folder, error);
  std::uint32_t written = 0u;
  for (const auto& copy : g_state.copies) {
    void* data = nullptr;
    if (!error && device != nullptr
        && device->map_buffer_region(copy.buffer, 0u, copy.size,
                                     reshade::api::map_access::read_only, &data)
        && data != nullptr) {
      std::ofstream raw(folder / (std::string(copy.name) + ".bin"), std::ios::binary);
      raw.write(static_cast<const char*>(data), static_cast<std::streamsize>(copy.size));
      device->unmap_buffer_region(copy.buffer);
      std::ofstream info(folder / (std::string(copy.name) + ".txt"));
      info << std::format(
          "binding={}\nwidth={}\nheight={}\nresource_format={}\nview_format={}\nrow_pitch={}\n"
          "bytes={}\nimage=0x{:X}\nnote=rows are stored as in the game (row 0 = bottom of the view)\n",
          copy.binding, copy.desc.texture.width, copy.desc.texture.height,
          static_cast<std::uint32_t>(copy.desc.texture.format),
          static_cast<std::uint32_t>(copy.view_format), copy.row_pitch, copy.size,
          copy.image.handle);
      if (raw.good() && info.good()) ++written;
    }
    if (device != nullptr) device->destroy_resource(copy.buffer);
  }
  g_state.copies.clear();
  g_state.cubemap_command_list = 0u;
  SetPhase(Phase::kIdle);
  g_state.status = error ? std::format("Could not create the folder {}.", folder.string())
                         : std::format("Saved {} image(s) to {}", written, folder.string());
  Log(written > 0u ? reshade::log::level::info : reshade::log::level::warning, g_state.status);
}

inline void OnPresent(
    reshade::api::command_queue* /*queue*/,
    reshade::api::swapchain* /*swapchain*/,
    const reshade::api::rect* /*source_rect*/,
    const reshade::api::rect* /*dest_rect*/,
    std::uint32_t /*dirty_rect_count*/,
    const reshade::api::rect* /*dirty_rects*/) {
  if (!g_enabled.load(std::memory_order_relaxed)
      || g_phase.load(std::memory_order_relaxed) == Phase::kIdle) {
    return;
  }
  const std::scoped_lock lock(g_state.mutex);
  switch (g_state.phase) {
    case Phase::kCopied:
      if (++g_state.presents >= kPresentsBeforeReadback) WriteFiles();
      break;
    case Phase::kArmed:
    case Phase::kWaitingForDispatch:
      if (++g_state.presents >= kTimeoutPresents) {
        g_state.status = g_state.phase == Phase::kArmed
                             ? "The skin pass did not run (no face on screen?). Try again."
                             : "The skin pass ran, but no compute pass followed it. Nothing was copied.";
        Log(reshade::log::level::warning, g_state.status);
        SetPhase(Phase::kIdle);
      }
      break;
    default:
      break;
  }
}

inline void DrawOverlay(reshade::api::effect_runtime* /*runtime*/) {
  Phase phase = Phase::kIdle;
  std::string status;
  {
    const std::scoped_lock lock(g_state.mutex);
    phase = g_state.phase;
    status = g_state.status;
  }
  ImGui::TextWrapped(
      "Saves the images the game's skin pass (albedo, lighting, depth) and cubemap reflection "
      "pass (normals, specular colour and roughness) read, to the dgi-surface-capture folder "
      "in the game folder. Have a face on screen, then press the button. Nothing in the game "
      "changes.");
  ImGui::BeginDisabled(phase != Phase::kIdle);
  if (ImGui::Button("Capture skin-pass images")) {
    const std::scoped_lock lock(g_state.mutex);
    if (g_state.phase == Phase::kIdle) {
      SetPhase(Phase::kArmed);
      g_state.cubemap_command_list = 0u;
      g_state.presents = 0u;
      g_state.status = "Waiting for the skin pass...";
      Log(reshade::log::level::info, "capture armed");
    }
  }
  ImGui::EndDisabled();
  ImGui::TextWrapped("%s", status.c_str());
}

inline void Use(DWORD fdw_reason) {
  if (fdw_reason != DLL_PROCESS_ATTACH) return;
  const auto folder = ExeDirectory();
  std::error_code error;
  if (folder.empty() || !std::filesystem::exists(folder / kEnableFileName, error)) return;
  g_enabled.store(true, std::memory_order_relaxed);
  reshade::register_event<reshade::addon_event::update_descriptor_tables>(OnUpdateTables);
  reshade::register_event<reshade::addon_event::copy_descriptor_tables>(OnCopyTables);
  reshade::register_event<reshade::addon_event::bind_descriptor_tables>(OnBindTables);
  reshade::register_event<reshade::addon_event::dispatch>(OnDispatch);
  reshade::register_event<reshade::addon_event::present>(OnPresent);
  renodx::utils::command_action::Register(
      kCubemapPassCallback,
      {.shader_hash = kCubemapPassShaderCrc,
       .command_types = renodx::utils::command_action::COMMAND_TYPE_DIRECT_DRAW});
  renodx::utils::command_action::Register(
      kSkinPassCallback,
      {.shader_hash = kSkinPassShaderCrc,
       .command_types = renodx::utils::command_action::COMMAND_TYPE_DIRECT_DRAW});
  reshade::register_overlay("DGI Diagnostics", &DrawOverlay);
  Log(reshade::log::level::info, "enabled (DGI-surface-capture.enable found)");
}

}  // namespace renodx::games::detroitbecomehuman::surface_capture
