/*
 * SPDX-License-Identifier: MIT
 *
 * Detroit Camera Freeze / free camera / time pause (Dec 3 2026; the author: "is there a way we can stop the camera from
 * moving? ... that can help alot with comparisons", "Build it", "Yes, pause time", "can we also add a freecam style
 * settings, so we can take screenshots at the exact same positions"). A test tool, Off by default.
 *
 * Source: the open-source Simple FreeCam + DBHook (github.com/BZIUKK/DetroitSDK, MIT). Their addresses are the Steam
 * build's; found again in the Epic build on Dec 3 2026 (DetroitSDK's byte patterns + Ghidra):
 *   - Camera. The game ships its developer free camera. The camera director's update (Epic FUN_1409c7480, RVA 0x9C7480)
 *     returns early, leaving the camera to the director's "FreeCam" node (director + 0x1F0), when the node's switch
 *     (node + 0x304) and a developer flag that is 0 in retail (Epic RVA 0x2A1A340, Steam 0x2A192B0) are both set. The
 *     node then uses its own state, 16 floats at node + 0x198 (row-vector matrix: rows 0-2 axes, row 3 position; the
 *     engine clears the fourth column), at full weight (node + 0x300 = 1.0) keeping its state (node + 0x321 = 1).
 *     Hooked (Detours) to see each director; while frozen the held state (moved by the fly keys) is written back before
 *     each update, as the free cam does.
 *   - Time. Script command PauseGame / ResumeGame of the pause object (Lua: QDScript.GO_b31ecf7d661f93b0[''], its
 *     GetCI() through CppCall), run as a small Lua chunk on the game's own Lua state, the way DBHook runs mods: from the
 *     game's CppCall (Epic RVA 0x54A460, a Lua C function called by the game's scripts many times a second), and from
 *     the frame dispatcher (Epic RVA 0x5C4180) on the Lua thread when no CppCall came for 250 ms (scripts stalled).
 *     Lua 5.1 (engine): lua_load 0x6B4A30, lua_pcall 0x6B4920, lua_tolstring 0x6B32C0; lua_State.top +0x10, base +0x18,
 *     TValue 16 bytes; the stack height is restored after each chunk (DBHook's LuaSetTop).
 * Installed at start only when the "Camera Freeze" setting is on, and only after every function's first bytes match.
 * A frame capture (frame_capture.hpp) can turn the held camera (pan, degrees per update) or move it sideways (strafe,
 * metres per update) while it records, taken back when it ends; the turn axis is handed back for its motion
 * compensation (Dec 3 2026).
 */

#pragma once

#include <Windows.h>

#include <detours.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <format>
#include <string>

#include <include/reshade.hpp>

namespace renodx::games::detroitbecomehuman::dlss::camera_freeze {

// ---- addresses (Epic build) ----------------------------------------------------------------------------------------
inline constexpr std::uintptr_t kUpdateRva = 0x9C7480u;
inline constexpr std::uintptr_t kDevFlagRva = 0x2A1A340u;
inline constexpr std::uintptr_t kCppCallRva = 0x54A460u;
inline constexpr std::uintptr_t kDispatcherRva = 0x5C4180u;
inline constexpr std::uintptr_t kLuaLoadRva = 0x6B4A30u;
inline constexpr std::uintptr_t kLuaPcallRva = 0x6B4920u;
inline constexpr std::uintptr_t kLuaToLStringRva = 0x6B32C0u;
inline constexpr std::uint8_t kUpdateStart[] = {
    0x48, 0x8B, 0xC4, 0x56, 0x57, 0x41, 0x56, 0x48, 0x83, 0xEC, 0x50, 0x48, 0xC7, 0x40, 0xC8, 0xFE, 0xFF, 0xFF, 0xFF, 0x48,
    0x89, 0x58, 0x18, 0x48, 0x89, 0x68, 0x20, 0x48, 0x8B, 0xF9, 0x48, 0x8B, 0x81, 0xF0, 0x01, 0x00, 0x00, 0x80, 0xB8, 0x04};
inline constexpr std::uint8_t kCppCallStart[] = {0x48, 0x8B, 0xD1, 0x48, 0x8B, 0x0D, 0x9E, 0xB5, 0x4C, 0x02, 0x48,
                                                 0x85, 0xC9, 0x0F, 0x85, 0x8D, 0x01, 0x00, 0x00, 0x33, 0xC0, 0xC3};
inline constexpr std::uint8_t kDispatcherStart[] = {0x48, 0x89, 0x74, 0x24, 0x10, 0x57, 0x48, 0x83, 0xEC, 0x20, 0x33, 0xF6,
                                                    0x48, 0x8B, 0xF9, 0x89, 0x31, 0x8B, 0x01, 0x3D, 0x90, 0x00, 0x00, 0x00};
inline constexpr std::uint8_t kLuaLoadStart[] = {0x48, 0x89, 0x5C, 0x24, 0x08, 0x48, 0x89, 0x6C, 0x24, 0x10, 0x48, 0x89,
                                                 0x74, 0x24, 0x18, 0x48, 0x89, 0x7C, 0x24, 0x20, 0x41, 0x56, 0x48, 0x81,
                                                 0xEC, 0x80, 0x00, 0x00, 0x00, 0x4C, 0x8B, 0xF2, 0x48, 0x8B, 0xE9};
inline constexpr std::uint8_t kLuaPcallStart[] = {0x48, 0x89, 0x5C, 0x24, 0x08, 0x48, 0x89, 0x6C, 0x24, 0x10, 0x48,
                                                  0x89, 0x74, 0x24, 0x18, 0x48, 0x89, 0x7C, 0x24, 0x20, 0x41, 0x56,
                                                  0x48, 0x83, 0xEC, 0x40, 0x44, 0x8B, 0xF2, 0x48, 0x8B, 0xF9};
inline constexpr std::uint8_t kLuaToLStringStart[] = {0x48, 0x89, 0x5C, 0x24, 0x08, 0x48, 0x89, 0x6C, 0x24, 0x10, 0x48,
                                                      0x89, 0x74, 0x24, 0x18, 0x48, 0x89, 0x7C, 0x24, 0x20, 0x41, 0x56,
                                                      0x48, 0x83, 0xEC, 0x20, 0x49, 0x8B, 0xF0, 0x8B, 0xEA};
inline constexpr std::uintptr_t kNodeOffset = 0x1F0u;
inline constexpr std::uintptr_t kStateOffset = 0x198u;
inline constexpr std::uintptr_t kWeightOffset = 0x300u;
inline constexpr std::uintptr_t kEnableOffset = 0x304u;
inline constexpr std::uintptr_t kKeepOffset = 0x321u;
inline constexpr std::size_t kNodeSize = 0x328u;
inline constexpr int kSlots = 3;

using UpdateFn = void (*)(void* director);
using CppCallFn = int (*)(void* lua_state);
using DispatcherFn = void* (*)(void* scheduler);
using LuaReader = const char* (*)(void* lua_state, void* data, std::size_t* size);
using LuaLoadFn = int (*)(void* lua_state, LuaReader reader, void* data, const char* chunk_name);
using LuaPcallFn = int (*)(void* lua_state, int nargs, int nresults, int errfunc);
using LuaToLStringFn = const char* (*)(void* lua_state, int index, std::size_t* length);

inline UpdateFn g_original = nullptr;
inline CppCallFn g_cpp_call = nullptr;
inline DispatcherFn g_dispatcher = nullptr;
inline LuaLoadFn g_lua_load = nullptr;
inline LuaPcallFn g_lua_pcall = nullptr;
inline LuaToLStringFn g_lua_tolstring = nullptr;
inline std::uint8_t* g_module = nullptr;

// ---- settings and requests (any thread) ------------------------------------------------------------------------------
inline std::atomic<bool> g_installed{false};
inline std::atomic<bool> g_pause_installed{false};
inline std::atomic<bool> g_key_freeze{false};      // F6 (the freeze key)
inline std::atomic<bool> g_capture_freeze{false};  // held by a frame capture
inline std::atomic<bool> g_pause_time{true};       // also pause the game's time while frozen
inline std::atomic<float> g_speed{2.f};            // fly speed, metres per second (Shift x4)
inline std::atomic<int> g_hotkey{0};
inline std::atomic<int> g_goto_slot{0};            // 1..3: move the held camera to a saved position (game thread)
inline std::atomic<int> g_save_slot{0};            // 1..3: save the held camera (game thread)
inline std::atomic<std::uint32_t> g_frozen{0u};    // directors held now
// A frame capture's pan: degrees of yaw added per camera update (one per game frame), so two runs get the same motion
// whatever the frame time (frames slow down while a capture records). 0 = none.
inline std::atomic<float> g_pan_per_frame{0.f};
// A frame capture's strafe: metres moved along the held camera's right axis per camera update (like the pan). 0 = none.
inline std::atomic<float> g_strafe_per_frame{0.f};
// The axis the pan turns about, in the held camera's own space (right, up, back): the world's Y axis, since the pan is
// added to the yaw (Compose: Ry(yaw) applied to the axis rows). It stays fixed while the camera pans. Written at each
// held update for the frame capture's motion compensation; updates = how many times (0 = never written).
inline std::atomic<float> g_pan_axis_x{0.f};
inline std::atomic<float> g_pan_axis_y{1.f};
inline std::atomic<float> g_pan_axis_z{0.f};
inline std::atomic<std::uint32_t> g_pan_axis_updates{0u};
inline std::atomic<int> g_time_paused{0};          // 1 while the game's time is paused by this tool

[[nodiscard]] inline bool Wanted() {
  return g_key_freeze.load(std::memory_order_acquire) || g_capture_freeze.load(std::memory_order_acquire);
}

[[nodiscard]] inline bool Writable(const void* address, std::size_t size) {
  MEMORY_BASIC_INFORMATION info = {};
  if (address == nullptr || VirtualQuery(address, &info, sizeof(info)) == 0u) return false;
  if (info.State != MEM_COMMIT || (info.Protect & (PAGE_GUARD | PAGE_NOACCESS)) != 0u) return false;
  if ((info.Protect & (PAGE_READWRITE | PAGE_EXECUTE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_WRITECOPY)) == 0u) {
    return false;
  }
  const auto end = static_cast<const std::uint8_t*>(info.BaseAddress) + info.RegionSize;
  return static_cast<const std::uint8_t*>(address) + size <= end;
}

[[nodiscard]] inline bool GameInFront() {
  DWORD process = 0u;
  GetWindowThreadProcessId(GetForegroundWindow(), &process);
  return process == GetCurrentProcessId();
}

[[nodiscard]] inline bool KeyDown(int key) { return (GetAsyncKeyState(key) & 0x8000) != 0; }

// ---- saved positions ----------------------------------------------------------------------------------------------
[[nodiscard]] inline std::filesystem::path SlotsFile() {
  wchar_t exe[MAX_PATH] = {};
  if (GetModuleFileNameW(nullptr, exe, MAX_PATH) == 0u) return {};
  return std::filesystem::path(exe).parent_path() / L"dgi-camera-positions.txt";
}

// Reads slot n (1..3): 16 floats. False when not saved.
inline bool LoadSlot(int n, float out[16]) {
  FILE* file = nullptr;
  if (_wfopen_s(&file, SlotsFile().c_str(), L"r") != 0 || file == nullptr) return false;
  char line[1024];
  bool found = false;
  while (std::fgets(line, sizeof(line), file) != nullptr) {
    int slot = 0;
    float v[16];
    if (std::sscanf(line, "slot%d %f %f %f %f %f %f %f %f %f %f %f %f %f %f %f %f", &slot, &v[0], &v[1], &v[2], &v[3],
                    &v[4], &v[5], &v[6], &v[7], &v[8], &v[9], &v[10], &v[11], &v[12], &v[13], &v[14], &v[15])
            == 17
        && slot == n) {
      std::memcpy(out, v, sizeof(v));
      found = true;
    }
  }
  std::fclose(file);
  return found;
}

inline bool SaveSlot(int n, const float state[16]) {
  std::array<std::string, kSlots> lines;
  for (int s = 1; s <= kSlots; ++s) {
    float v[16];
    if (s == n) {
      std::memcpy(v, state, sizeof(v));
    } else if (!LoadSlot(s, v)) {
      continue;
    }
    std::string text = std::format("slot{}", s);
    for (float f : v) text += std::format(" {:.6f}", f);
    lines[static_cast<std::size_t>(s - 1)] = text;
  }
  FILE* file = nullptr;
  if (_wfopen_s(&file, SlotsFile().c_str(), L"w") != 0 || file == nullptr) return false;
  std::fputs("# DGI camera positions (Camera Freeze): slotN then the camera's 16 floats (rows: right, up, back, "
             "position). Ctrl+1..3 saves, 1..3 goes there.\n",
             file);
  for (const auto& l : lines) {
    if (!l.empty()) std::fprintf(file, "%s\n", l.c_str());
  }
  std::fclose(file);
  return true;
}

// ---- camera (game thread, inside the director update) ---------------------------------------------------------------
struct Held {
  std::uint8_t* director = nullptr;
  std::uint8_t* node = nullptr;
  float base[16] = {};  // the camera when frozen (or a saved position): axes rows 0..2, position row 3
  float yaw = 0.f, pitch = 0.f;
  float move[3] = {};
  // A frame capture's pan / strafe so far: taken back once its pan and strafe are 0 again, so a capture never leaves
  // the held camera turned or moved (the Camera Freeze key can keep holding it after the capture).
  float capture_yaw = 0.f;
  float capture_move[3] = {};
  float out[16] = {};   // what is written each update
  std::chrono::steady_clock::time_point last;
  std::uint32_t unseen = 0u;
  bool releasing = false;
};
inline std::array<Held, 4> g_held{};
inline bool g_was_frozen = false;

// Rotation as the free cam does it: Q = Ry(yaw) * Rx(pitch) applied to each axis row, position + move.
inline void Compose(Held& h) {
  const float cy = std::cos(h.yaw), sy = std::sin(h.yaw), cp = std::cos(h.pitch), sp = std::sin(h.pitch);
  const float a11 = cy, a12 = sy * sp, a13 = sy * cp;
  const float a21 = 0.f, a22 = cp, a23 = -sp;
  const float a31 = -sy, a32 = cy * sp, a33 = cy * cp;
  for (int i = 0; i < 3; ++i) {
    const float x = h.base[i * 4], y = h.base[i * 4 + 1], z = h.base[i * 4 + 2];
    h.out[i * 4] = a11 * x + a12 * y + a13 * z;
    h.out[i * 4 + 1] = a21 * x + a22 * y + a23 * z;
    h.out[i * 4 + 2] = a31 * x + a32 * y + a33 * z;
    h.out[i * 4 + 3] = 0.f;
  }
  h.out[12] = h.base[12] + h.move[0];
  h.out[13] = h.base[13] + h.move[1];
  h.out[14] = h.base[14] + h.move[2];
  h.out[15] = h.base[15];
}

// The fly keys (numpad; Shift = x4), only while the game has focus.
inline void Fly(Held& h) {
  const auto now = std::chrono::steady_clock::now();
  float dt = h.last.time_since_epoch().count() == 0 ? 0.f : std::chrono::duration<float>(now - h.last).count();
  h.last = now;
  dt = std::clamp(dt, 0.f, 0.1f);
  if (dt <= 0.f || !GameInFront()) return;
  const float speed = g_speed.load(std::memory_order_relaxed) * (KeyDown(VK_SHIFT) ? 4.f : 1.f) * dt;
  const float turn = 1.0f * dt;  // radians per second
  if (KeyDown(VK_NUMPAD7)) h.yaw += turn;
  if (KeyDown(VK_NUMPAD1)) h.yaw -= turn;
  if (KeyDown(VK_ADD)) h.pitch -= turn;
  if (KeyDown(VK_SUBTRACT)) h.pitch += turn;
  h.pitch = std::clamp(h.pitch, -1.48f, 1.48f);
  Compose(h);
  const auto step = [&h](int row, float amount) {
    h.move[0] += h.out[row * 4] * amount;
    h.move[1] += h.out[row * 4 + 1] * amount;
    h.move[2] += h.out[row * 4 + 2] * amount;
  };
  if (KeyDown(VK_NUMPAD8)) step(2, -speed);  // row 2 points away from the view
  if (KeyDown(VK_NUMPAD2)) step(2, speed);
  if (KeyDown(VK_NUMPAD6)) step(0, speed);
  if (KeyDown(VK_NUMPAD4)) step(0, -speed);
  if (KeyDown(VK_NUMPAD9)) step(1, speed);
  if (KeyDown(VK_NUMPAD3)) step(1, -speed);
}

inline void Hooked(void* director_ptr) {
  auto* director = static_cast<std::uint8_t*>(director_ptr);
  const bool want = Wanted();
  auto* dev_flag = g_module + kDevFlagRva;
  for (auto& h : g_held) {
    if (h.director != nullptr && h.director != director && ++h.unseen > 600u) h = {};  // gone (scene change)
  }
  Held* held = nullptr;
  for (auto& h : g_held) {
    if (h.director == director && director != nullptr) held = &h;
  }
  if (want && director != nullptr && Writable(director + kNodeOffset, 8u)) {
    std::uint8_t* node = nullptr;
    std::memcpy(&node, director + kNodeOffset, sizeof(node));
    if (node != nullptr && Writable(node, kNodeSize)) {
      if (held == nullptr || held->node != node || held->releasing) {
        if (held == nullptr) {
          for (auto& h : g_held) {
            if (h.director == nullptr) {
              held = &h;
              break;
            }
          }
        }
        if (held != nullptr) {
          *held = {};
          held->director = director;
          held->node = node;
          std::memcpy(held->base, node + kStateOffset, sizeof(held->base));
          held->base[3] = held->base[7] = held->base[11] = 0.f;  // the engine keeps the fourth column clear
          Compose(*held);
          const float weight = 1.f;
          std::memcpy(node + kWeightOffset, &weight, sizeof(weight));
          node[kKeepOffset] = 1u;
          node[kEnableOffset] = 1u;
          *dev_flag = 1u;
          g_frozen.fetch_add(1u, std::memory_order_relaxed);
          reshade::log::message(
              reshade::log::level::info,
              std::format("Detroit camera freeze: holding the camera of director {:p} at ({:.2f}, {:.2f}, {:.2f})",
                          static_cast<const void*>(director), held->base[12], held->base[13], held->base[14])
                  .c_str());
        }
      }
      if (held != nullptr) {
        held->unseen = 0u;
        // Saved positions: go to one (fresh base, no yaw / move) or save this one. The first held director takes it.
        if (const int go = g_goto_slot.exchange(0, std::memory_order_acq_rel); go != 0) {
          float saved[16];
          if (LoadSlot(go, saved)) {
            std::memcpy(held->base, saved, sizeof(saved));
            held->yaw = held->pitch = 0.f;
            held->move[0] = held->move[1] = held->move[2] = 0.f;
            held->capture_yaw = 0.f;
            held->capture_move[0] = held->capture_move[1] = held->capture_move[2] = 0.f;
            reshade::log::message(reshade::log::level::info,
                                  std::format("Detroit camera freeze: moved to saved position {} ({:.2f}, {:.2f}, {:.2f})",
                                              go, saved[12], saved[13], saved[14])
                                      .c_str());
          } else {
            reshade::log::message(reshade::log::level::warning,
                                  std::format("Detroit camera freeze: position {} is not saved", go).c_str());
          }
        }
        Fly(*held);
        const float pan = g_pan_per_frame.load(std::memory_order_relaxed) * 0.017453293f;
        const float strafe = g_strafe_per_frame.load(std::memory_order_relaxed);
        if (pan == 0.f && strafe == 0.f) {
          // No capture motion (any more): take back what a capture turned and moved (0 when none did).
          held->yaw -= held->capture_yaw;
          for (int k = 0; k < 3; ++k) held->move[k] -= held->capture_move[k];
          held->capture_yaw = 0.f;
          held->capture_move[0] = held->capture_move[1] = held->capture_move[2] = 0.f;
        }
        held->yaw += pan;
        held->capture_yaw += pan;
        Compose(*held);
        if (strafe != 0.f) {
          // Sideways along the camera's right axis (row 0), as the fly key does.
          for (int k = 0; k < 3; ++k) {
            const float step = held->out[k] * strafe;
            held->move[k] += step;
            held->capture_move[k] += step;
          }
          Compose(*held);
        }
        // World Y in camera space: the Y parts of the right, up and back rows.
        g_pan_axis_x.store(held->out[1], std::memory_order_relaxed);
        g_pan_axis_y.store(held->out[5], std::memory_order_relaxed);
        g_pan_axis_z.store(held->out[9], std::memory_order_relaxed);
        g_pan_axis_updates.fetch_add(1u, std::memory_order_release);
        if (const int save = g_save_slot.exchange(0, std::memory_order_acq_rel); save != 0) {
          const bool ok = SaveSlot(save, held->out);
          reshade::log::message(
              ok ? reshade::log::level::info : reshade::log::level::warning,
              std::format("Detroit camera freeze: {} position {} ({:.2f}, {:.2f}, {:.2f})",
                          ok ? "saved" : "could not save", save, held->out[12], held->out[13], held->out[14])
                  .c_str());
        }
        std::memcpy(node + kStateOffset, held->out, sizeof(held->out));
        *dev_flag = 1u;
      }
    }
  } else if (!want) {
    if (g_was_frozen) {
      *dev_flag = 0u;  // the game's camera comes back at once
      for (auto& h : g_held) {
        if (h.director != nullptr) h.releasing = true;
      }
      g_frozen.store(0u, std::memory_order_relaxed);
      reshade::log::message(reshade::log::level::info, "Detroit camera freeze: released");
    }
    if (held != nullptr && held->releasing) {
      if (Writable(held->node, kNodeSize)) held->node[kEnableOffset] = 0u;
      *held = {};
    }
  }
  g_was_frozen = want;
  g_original(director_ptr);
}

// ---- time pause (the game's Lua thread) ------------------------------------------------------------------------------
inline constexpr const char* kPauseChunk =
    "local ok, err = pcall(function()\n"
    "  local go = QDScript and QDScript.GO_b31ecf7d661f93b0 and QDScript.GO_b31ecf7d661f93b0['']\n"
    "  if not go then error('pause object not found') end\n"
    "  local ci = CppCall(go, 'GetCI')\n"
    "  if not ci then error('GetCI gave nothing') end\n"
    "  ci:PauseGame()\n"
    "end)\n"
    "return ok and 'ok' or tostring(err)\n";
inline constexpr const char* kResumeChunk =
    "local ok, err = pcall(function()\n"
    "  local go = QDScript and QDScript.GO_b31ecf7d661f93b0 and QDScript.GO_b31ecf7d661f93b0['']\n"
    "  if not go then error('pause object not found') end\n"
    "  local ci = CppCall(go, 'GetCI')\n"
    "  if not ci then error('GetCI gave nothing') end\n"
    "  ci:ResumeGame()\n"
    "end)\n"
    "return ok and 'ok' or tostring(err)\n";

inline thread_local bool t_in_chunk = false;
inline std::atomic<void*> g_main_lua{nullptr};
inline std::atomic<DWORD> g_lua_thread{0u};
inline std::atomic<std::uint64_t> g_last_cpp_call_ms{0u};
inline std::atomic<int> g_pause_failures{0};
inline std::atomic<bool> g_pause_busy{false};

struct ChunkReader {
  const char* text = nullptr;
  std::size_t size = 0u;
};
inline const char* ReadChunk(void* /*lua_state*/, void* data, std::size_t* size) {
  auto* reader = static_cast<ChunkReader*>(data);
  if (reader->size == 0u) {
    *size = 0u;
    return nullptr;
  }
  *size = reader->size;
  reader->size = 0u;
  return reader->text;
}

// Runs a chunk that returns a string; the Lua stack is put back to its height before the call.
inline std::string RunChunk(void* lua_state, const char* text) {
  auto* state = static_cast<std::uint8_t*>(lua_state);
  std::uintptr_t top = 0u, base = 0u;
  std::memcpy(&top, state + 0x10, sizeof(top));
  std::memcpy(&base, state + 0x18, sizeof(base));
  if (top < base) return "the Lua stack looks wrong";
  const std::uintptr_t height = (top - base) / 16u;
  ChunkReader reader{text, std::strlen(text)};
  std::string result;
  if (g_lua_load(lua_state, &ReadChunk, &reader, "=dgi_camera_freeze") != 0) {
    std::size_t length = 0u;
    const char* message = g_lua_tolstring(lua_state, -1, &length);
    result = std::string("load failed: ") + (message != nullptr ? std::string(message, length) : "?");
  } else if (g_lua_pcall(lua_state, 0, 1, 0) != 0) {
    std::size_t length = 0u;
    const char* message = g_lua_tolstring(lua_state, -1, &length);
    result = std::string("run failed: ") + (message != nullptr ? std::string(message, length) : "?");
  } else {
    std::size_t length = 0u;
    const char* message = g_lua_tolstring(lua_state, -1, &length);
    result = message != nullptr ? std::string(message, length) : "no result";
  }
  std::memcpy(&base, state + 0x18, sizeof(base));
  const std::uintptr_t restored = base + height * 16u;
  std::memcpy(state + 0x10, &restored, sizeof(restored));
  return result;
}

[[nodiscard]] inline std::uint64_t NowMs() { return GetTickCount64(); }

// Pauses or resumes the game's time to match the freeze, on this Lua state. One attempt at a time.
inline void SyncTime(void* lua_state) {
  const int want = (Wanted() && g_pause_time.load(std::memory_order_relaxed)) ? 1 : 0;
  if (want == g_time_paused.load(std::memory_order_acquire)) return;
  if (g_pause_failures.load(std::memory_order_relaxed) >= 5) return;
  if (g_pause_busy.exchange(true, std::memory_order_acq_rel)) return;
  t_in_chunk = true;
  const std::string result = RunChunk(lua_state, want != 0 ? kPauseChunk : kResumeChunk);
  t_in_chunk = false;
  if (result == "ok") {
    g_time_paused.store(want, std::memory_order_release);
    g_pause_failures.store(0, std::memory_order_relaxed);
    reshade::log::message(reshade::log::level::info,
                          want != 0 ? "Detroit camera freeze: game time paused" : "Detroit camera freeze: game time resumed");
  } else {
    const int failures = g_pause_failures.fetch_add(1, std::memory_order_relaxed) + 1;
    reshade::log::message(reshade::log::level::warning,
                          std::format("Detroit camera freeze: could not {} game time ({}){}",
                                      want != 0 ? "pause" : "resume", result,
                                      failures >= 5 ? "; giving up until the next freeze" : "")
                              .c_str());
  }
  g_pause_busy.store(false, std::memory_order_release);
}

inline int HookedCppCall(void* lua_state) {
  if (lua_state != nullptr && !t_in_chunk) {
    g_last_cpp_call_ms.store(NowMs(), std::memory_order_relaxed);
    void* expected = nullptr;
    if (g_main_lua.compare_exchange_strong(expected, lua_state, std::memory_order_acq_rel)) {
      g_lua_thread.store(GetCurrentThreadId(), std::memory_order_release);
    }
    SyncTime(lua_state);
  }
  return g_cpp_call(lua_state);
}

inline void* HookedDispatcher(void* scheduler) {
  // Only when the scripts stalled (no CppCall for 250 ms) and on the Lua thread, with the main Lua state.
  if (!t_in_chunk && GetCurrentThreadId() == g_lua_thread.load(std::memory_order_acquire)
      && NowMs() - g_last_cpp_call_ms.load(std::memory_order_relaxed) > 250u) {
    if (void* lua_state = g_main_lua.load(std::memory_order_acquire); lua_state != nullptr) SyncTime(lua_state);
  }
  return g_dispatcher(scheduler);
}

// ---- install ------------------------------------------------------------------------------------------------------
[[nodiscard]] inline bool Matches(std::uintptr_t rva, const std::uint8_t* bytes, std::size_t size) {
  return std::memcmp(g_module + rva, bytes, size) == 0;
}

inline bool Install() {
  if (g_installed.load(std::memory_order_acquire)) return true;
  g_module = reinterpret_cast<std::uint8_t*>(GetModuleHandleW(nullptr));
  if (g_module == nullptr) return false;
  if (!Matches(kUpdateRva, kUpdateStart, sizeof(kUpdateStart)) || g_module[kDevFlagRva] != 0u) {
    reshade::log::message(reshade::log::level::warning,
                          "Detroit camera freeze: this DetroitBecomeHuman.exe is not the build it was made for; off.");
    return false;
  }
  const bool time_ok = Matches(kCppCallRva, kCppCallStart, sizeof(kCppCallStart))
                       && Matches(kDispatcherRva, kDispatcherStart, sizeof(kDispatcherStart))
                       && Matches(kLuaLoadRva, kLuaLoadStart, sizeof(kLuaLoadStart))
                       && Matches(kLuaPcallRva, kLuaPcallStart, sizeof(kLuaPcallStart))
                       && Matches(kLuaToLStringRva, kLuaToLStringStart, sizeof(kLuaToLStringStart));
  g_original = reinterpret_cast<UpdateFn>(g_module + kUpdateRva);
  if (time_ok) {
    g_cpp_call = reinterpret_cast<CppCallFn>(g_module + kCppCallRva);
    g_dispatcher = reinterpret_cast<DispatcherFn>(g_module + kDispatcherRva);
    g_lua_load = reinterpret_cast<LuaLoadFn>(g_module + kLuaLoadRva);
    g_lua_pcall = reinterpret_cast<LuaPcallFn>(g_module + kLuaPcallRva);
    g_lua_tolstring = reinterpret_cast<LuaToLStringFn>(g_module + kLuaToLStringRva);
  }
  bool ok = DetourTransactionBegin() == NO_ERROR && DetourUpdateThread(GetCurrentThread()) == NO_ERROR
            && DetourAttach(reinterpret_cast<PVOID*>(&g_original), reinterpret_cast<PVOID>(&Hooked)) == NO_ERROR;
  if (ok && time_ok) {
    ok = DetourAttach(reinterpret_cast<PVOID*>(&g_cpp_call), reinterpret_cast<PVOID>(&HookedCppCall)) == NO_ERROR
         && DetourAttach(reinterpret_cast<PVOID*>(&g_dispatcher), reinterpret_cast<PVOID>(&HookedDispatcher))
                == NO_ERROR;
  }
  if (!ok || DetourTransactionCommit() != NO_ERROR) {
    (void)DetourTransactionAbort();
    reshade::log::message(reshade::log::level::warning, "Detroit camera freeze: the hooks could not be installed; off.");
    return false;
  }
  g_installed.store(true, std::memory_order_release);
  g_pause_installed.store(time_ok, std::memory_order_release);
  reshade::log::message(reshade::log::level::info,
                        time_ok ? "Detroit camera freeze: ready (developer free camera + time pause, Epic build)"
                                : "Detroit camera freeze: ready (camera only: the time-pause functions differ)");
  return true;
}

// From the present event: the keys, while the game has focus. Freeze key toggles; Ctrl+1..3 saves the held camera;
// 1..3 goes to a saved position while the camera is held (Dec 7 2026: no longer freezes first).
inline void OnPresent(void* window) {
  if (!g_installed.load(std::memory_order_acquire)) return;
  static bool freeze_down = false;
  static std::array<bool, kSlots> slot_down = {};
  const bool focused = GetForegroundWindow() == static_cast<HWND>(window);
  const int key = g_hotkey.load(std::memory_order_relaxed);
  if (key != 0) {
    const bool down = focused && KeyDown(key);
    if (down && !freeze_down) g_key_freeze.store(!g_key_freeze.load(std::memory_order_relaxed), std::memory_order_release);
    freeze_down = down;
  }
  for (int s = 0; s < kSlots; ++s) {
    const bool down = focused && KeyDown('1' + s);
    if (down && !slot_down[static_cast<std::size_t>(s)]) {
      if (KeyDown(VK_CONTROL)) {
        if (Wanted()) g_save_slot.store(s + 1, std::memory_order_release);
      } else if (key != 0 && g_key_freeze.load(std::memory_order_acquire)) {
        // Only while the camera is already held (Dec 7 2026, the author: "it keeps moving the camera when i use the number
        // keys which i need to play"): the game uses 1-3 in play.
        g_goto_slot.store(s + 1, std::memory_order_release);
      }
    }
    slot_down[static_cast<std::size_t>(s)] = down;
  }
}

}  // namespace renodx::games::detroitbecomehuman::dlss::camera_freeze
