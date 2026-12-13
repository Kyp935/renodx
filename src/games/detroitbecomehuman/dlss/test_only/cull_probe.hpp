/*
 * SPDX-License-Identifier: MIT
 *
 * Culling probe (Dec 9 2026, test builds only; the author: "more real-time off-screen data, including directly behind the
 * Player camera"). Detroit culls on the CPU, so objects behind the camera never reach a draw. To widen that culling we
 * first need the game's code that does it. Two tools, both started by dgi-refl-test.txt words, both log only:
 *   - "camscan=N" (a new N runs it again): scans this process's committed read-write memory for the main camera's
 *     _mView as this frame's S_PASS holds it (exact float bits; columns and rows), and logs every hit with the floats
 *     around it. Run it while the camera is frozen (Camera Freeze), so the values do not move.
 *   - "watch=N addr=0x... rw=1|3 len=1|2|4|8" (a new N starts it; addr 0 = the main camera's _mView in the mapped
 *     S_PASS of the latest frame): sets a hardware data breakpoint (debug register 0) on every thread of the game for
 *     3 seconds, counts the instructions that touched the address (their return-to address, as an exe RVA when inside
 *     the exe) and keeps the registers of the first hit of each. Then clears it and logs. rw=1 writes, 3 reads + writes.
 * Nothing in the game is changed (the breakpoint traps are continued at once).
 */

#pragma once

#include <Windows.h>
#include <TlHelp32.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <format>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <include/reshade.hpp>

#include <detours.h>

namespace renodx::games::detroitbecomehuman::dlss::cull_probe {

inline void Log(const std::string& text) {
  reshade::log::message(reshade::log::level::info, ("Detroit cull probe: " + text).c_str());
}

// The latest main camera _mView (S_PASS +kPassViewOffset) and where its mapped copy was.
inline std::mutex g_view_mutex;
inline std::array<float, 16> g_view = {};
inline std::atomic<std::uintptr_t> g_view_address{0u};
inline std::atomic<bool> g_view_known{false};

inline void NoteMainView(const std::array<float, 16>& view, const void* mapped) {
  {
    const std::lock_guard lock(g_view_mutex);
    g_view = view;
  }
  if (mapped != nullptr) g_view_address.store(reinterpret_cast<std::uintptr_t>(mapped), std::memory_order_relaxed);
  g_view_known.store(true, std::memory_order_relaxed);
}

inline std::string Where(std::uintptr_t address) {
  const auto base = reinterpret_cast<std::uintptr_t>(GetModuleHandleW(nullptr));
  MEMORY_BASIC_INFORMATION info = {};
  if (VirtualQuery(reinterpret_cast<const void*>(address), &info, sizeof(info)) != 0
      && reinterpret_cast<std::uintptr_t>(info.AllocationBase) == base) {
    return std::format("exe+0x{:X} (Ghidra 0x{:X})", address - base, 0x140000000ull + (address - base));
  }
  HMODULE module = nullptr;
  if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                         reinterpret_cast<LPCWSTR>(address), &module)
      && module != nullptr) {
    wchar_t name[MAX_PATH] = {};
    GetModuleFileNameW(module, name, MAX_PATH);
    std::wstring w = name;
    const auto slash = w.find_last_of(L"\\/");
    if (slash != std::wstring::npos) w = w.substr(slash + 1u);
    return std::format("{}+0x{:X}", std::string(w.begin(), w.end()), address - reinterpret_cast<std::uintptr_t>(module));
  }
  return std::format("0x{:X}", address);
}

// ---- camscan ---------------------------------------------------------------------------------------------------------
inline std::string FloatsAround(const std::uint8_t* region, std::size_t size, std::size_t at) {
  std::string text;
  const std::size_t start = at >= 64u ? at - 64u : 0u;
  const std::size_t end = std::min(size, at + 192u);
  for (std::size_t i = start; i + 4u <= end; i += 4u) {
    float f = 0.f;
    std::memcpy(&f, region + i, 4u);
    text += std::format("{}{}{:.5g}", i == start ? "" : " ", i == at ? "[" : "", f);
    if (i == at) text += "]";
  }
  return text;
}

inline void RunScan() {
  if (!g_view_known.load(std::memory_order_relaxed)) {
    Log("camscan: no main camera yet");
    return;
  }
  std::array<float, 16> v;
  {
    const std::lock_guard lock(g_view_mutex);
    v = g_view;
  }
  Log(std::format("camscan: _mView columns [{:.6g} {:.6g} {:.6g} {:.6g} | {:.6g} {:.6g} {:.6g} {:.6g} | {:.6g} {:.6g} "
                  "{:.6g} {:.6g} | {:.6g} {:.6g} {:.6g} {:.6g}]",
                  v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[10], v[11], v[12], v[13], v[14], v[15]));
  struct Pattern {
    const char* name;
    std::array<float, 3> values;
  };
  const std::array<Pattern, 4> patterns = {{
      {"column 0 (x axis, column-major)", {v[0], v[1], v[2]}},
      {"column 3 (translation, column-major)", {v[12], v[13], v[14]}},
      {"row 0 (row-major x axis)", {v[0], v[4], v[8]}},
      {"row 3 / translation (row-major)", {v[12], v[13], v[14]}},  // the same bytes; kept to read the context twice
  }};
  std::array<int, 4> hits = {};
  const HANDLE self = GetCurrentProcess();
  std::uintptr_t address = 0x10000u;
  std::uint64_t scanned = 0u;
  std::vector<std::uint8_t> buffer;
  MEMORY_BASIC_INFORMATION info = {};
  while (address < 0x7FFFFFFF0000ull
         && VirtualQuery(reinterpret_cast<const void*>(address), &info, sizeof(info)) == sizeof(info)) {
    const std::uintptr_t next = reinterpret_cast<std::uintptr_t>(info.BaseAddress) + info.RegionSize;
    const DWORD protect = info.Protect & 0xFFu;
    const bool writable = protect == PAGE_READWRITE || protect == PAGE_WRITECOPY || protect == PAGE_EXECUTE_READWRITE;
    if (info.State == MEM_COMMIT && writable && (info.Protect & PAGE_GUARD) == 0u && info.RegionSize < (1ull << 31u)) {
      buffer.resize(info.RegionSize);
      SIZE_T read = 0u;
      if (ReadProcessMemory(self, info.BaseAddress, buffer.data(), info.RegionSize, &read) && read >= 12u) {
        scanned += read;
        for (std::size_t p = 0u; p < 3u; ++p) {  // the 4th repeats the 2nd
          std::uint8_t needle[12];
          std::memcpy(needle, patterns[p].values.data(), 12u);
          if (std::memcmp(needle, "\0\0\0\0\0\0\0\0\0\0\0\0", 12u) == 0) continue;
          for (std::size_t i = 0u; i + 12u <= read; i += 4u) {
            if (std::memcmp(buffer.data() + i, needle, 12u) != 0) continue;
            if (hits[p] < 24) {
              const auto at = reinterpret_cast<std::uintptr_t>(info.BaseAddress) + i;
              Log(std::format("camscan: {} at 0x{:X} ({}, region type 0x{:X} protect 0x{:X}): {}", patterns[p].name, at,
                              Where(at), info.Type, info.Protect, FloatsAround(buffer.data(), read, i)));
            }
            ++hits[p];
          }
        }
      }
    }
    if (next <= address) break;
    address = next;
  }
  Log(std::format("camscan: done, {} MB scanned; hits: column 0 {}, translation {}, row 0 {}", scanned >> 20u, hits[0],
                  hits[1], hits[2]));
}

inline std::atomic<bool> g_scan_running{false};

inline void RequestScan() {
  if (g_scan_running.exchange(true)) return;
  std::thread([] {
    try {
      RunScan();
    } catch (...) {
      Log("camscan: failed");
    }
    g_scan_running.store(false);
  }).detach();
}

// ---- watch -------------------------------------------------------------------------------------------------------------
struct Hit {
  std::atomic<std::uintptr_t> rip{0u};
  std::atomic<std::uint64_t> count{0u};
  std::atomic<bool> regs_ready{false};
  std::array<std::uint64_t, 16> regs = {};  // rax rcx rdx rbx rsp rbp rsi rdi r8-r15
};
inline std::array<Hit, 64> g_hits;
inline std::atomic<std::uint64_t> g_overflow{0u};
inline std::atomic<bool> g_watch_running{false};
inline PVOID g_handler = nullptr;

inline LONG CALLBACK OnSingleStep(EXCEPTION_POINTERS* e) {
  if (e == nullptr || e->ExceptionRecord == nullptr || e->ContextRecord == nullptr) return EXCEPTION_CONTINUE_SEARCH;
  if (e->ExceptionRecord->ExceptionCode != EXCEPTION_SINGLE_STEP) return EXCEPTION_CONTINUE_SEARCH;
  CONTEXT* c = e->ContextRecord;
  if ((c->Dr6 & 0xFu) == 0u) return EXCEPTION_CONTINUE_SEARCH;
  const auto rip = reinterpret_cast<std::uintptr_t>(e->ExceptionRecord->ExceptionAddress);
  bool placed = false;
  for (auto& h : g_hits) {
    std::uintptr_t seen = h.rip.load(std::memory_order_relaxed);
    if (seen == 0u && h.rip.compare_exchange_strong(seen, rip)) {
      h.regs = {c->Rax, c->Rcx, c->Rdx, c->Rbx, c->Rsp, c->Rbp, c->Rsi, c->Rdi,
                c->R8,  c->R9,  c->R10, c->R11, c->R12, c->R13, c->R14, c->R15};
      h.regs_ready.store(true, std::memory_order_release);
      h.count.fetch_add(1u, std::memory_order_relaxed);
      placed = true;
      break;
    }
    if (seen == rip) {  // (after a failed exchange, seen holds the winner's address)
      h.count.fetch_add(1u, std::memory_order_relaxed);
      placed = true;
      break;
    }
  }
  if (!placed) g_overflow.fetch_add(1u, std::memory_order_relaxed);
  c->Dr6 = 0u;
  return EXCEPTION_CONTINUE_EXECUTION;
}

// Sets (or clears, dr7 0) debug register 0 on every thread of this process but the caller.
inline int SetAllThreads(std::uintptr_t address, DWORD64 dr7) {
  const DWORD pid = GetCurrentProcessId();
  const DWORD me = GetCurrentThreadId();
  const HANDLE snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0u);
  if (snapshot == INVALID_HANDLE_VALUE) return 0;
  int done = 0;
  THREADENTRY32 entry = {};
  entry.dwSize = sizeof(entry);
  for (BOOL more = Thread32First(snapshot, &entry); more; more = Thread32Next(snapshot, &entry)) {
    if (entry.th32OwnerProcessID != pid || entry.th32ThreadID == me) continue;
    const HANDLE thread =
        OpenThread(THREAD_GET_CONTEXT | THREAD_SET_CONTEXT | THREAD_SUSPEND_RESUME, FALSE, entry.th32ThreadID);
    if (thread == nullptr) continue;
    if (SuspendThread(thread) != static_cast<DWORD>(-1)) {
      CONTEXT context = {};
      context.ContextFlags = CONTEXT_DEBUG_REGISTERS;
      if (GetThreadContext(thread, &context)) {
        context.Dr0 = address;
        context.Dr7 = dr7;
        context.Dr6 = 0u;
        if (SetThreadContext(thread, &context)) ++done;
      }
      ResumeThread(thread);
    }
    CloseHandle(thread);
  }
  CloseHandle(snapshot);
  return done;
}

inline void RunWatch(std::uintptr_t address, int rw, int len, int seconds) {
  for (auto& h : g_hits) {
    h.rip.store(0u);
    h.count.store(0u);
    h.regs_ready.store(false);
  }
  g_overflow.store(0u);
  if (g_handler == nullptr) g_handler = AddVectoredExceptionHandler(1u, &OnSingleStep);
  const DWORD64 len_bits = len == 1 ? 0u : len == 2 ? 1u : len == 8 ? 2u : 3u;
  const DWORD64 rw_bits = rw == 1 ? 1u : 3u;
  const DWORD64 dr7 = 1u | (rw_bits << 16u) | (len_bits << 18u);
  const int set = SetAllThreads(address, dr7);
  Log(std::format("watch: 0x{:X} ({}), {} len {}, on {} threads for {} s", address, Where(address),
                  rw == 1 ? "writes" : "reads and writes", len, set, seconds));
  Sleep(static_cast<DWORD>(seconds) * 1000u);
  const int cleared = SetAllThreads(0u, 0u);
  Sleep(200u);
  int listed = 0;
  for (const auto& h : g_hits) {
    const std::uintptr_t rip = h.rip.load();
    if (rip == 0u) continue;
    ++listed;
    std::string regs = "?";
    if (h.regs_ready.load(std::memory_order_acquire)) {
      const auto& r = h.regs;
      regs = std::format("rax {:X} rcx {:X} rdx {:X} rbx {:X} rsp {:X} rbp {:X} rsi {:X} rdi {:X} r8 {:X} r9 {:X} r10 {:X} "
                         "r11 {:X} r12 {:X} r13 {:X} r14 {:X} r15 {:X}",
                         r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8], r[9], r[10], r[11], r[12], r[13], r[14],
                         r[15]);
    }
    Log(std::format("watch: hit after {} x{}: first registers {}", Where(rip), h.count.load(), regs));
  }
  Log(std::format("watch: done ({} places, {} hits not listed, cleared on {} threads)", listed, g_overflow.load(), cleared));
}

inline void RequestWatch(std::uintptr_t address, int rw, int len, int seconds = 3) {
  if (address == 0u) address = g_view_address.load(std::memory_order_relaxed);
  if (address == 0u) {
    Log("watch: no address (no main camera yet)");
    return;
  }
  if (g_watch_running.exchange(true)) return;
  std::thread([address, rw, len, seconds] {
    try {
      RunWatch(address, rw, len, seconds);
    } catch (...) {
      SetAllThreads(0u, 0u);
      Log("watch: failed");
    }
    g_watch_running.store(false);
  }).detach();
}

// Wider culling (found with the tools above) is in cull_widen.hpp (the RT window's "Wider Culling").

}  // namespace renodx::games::detroitbecomehuman::dlss::cull_probe
