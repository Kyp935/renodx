/*
 * SPDX-License-Identifier: MIT
 *
 * Detroit Cut Pictures (test build only; Dec 4 2026 night; the author: "It still looks like there are false camera cuts
 * while just walking", and asked whether the picture jumps to a new angle: "No, angle stays"). While on
 * (dgi-refl-test.txt "cutpics=1"), every real frame's back buffer is copied into one of kRing CPU-readable buffers
 * (no waiting). When a cut is seen (the game drops its reflection history, the camera chain sees a big jump, or the RT
 * camera check confirms a jump: sssr_state.hpp g_cut_seen_ms / g_jump_confirmed_ms), the 3 frames before that present,
 * its own frame and the next one are saved side by side at quarter size (oldest left) in
 * dgi-captures\cuts-<time>\cut-NN.png, and a "Detroit cut pictures:" log line gives the picture change between
 * neighbours: a new camera angle changes most of the picture, a lighting / AO / reflection restart only some of it.
 * Costs while on: one back buffer copy per frame (GPU), 5 copies of host memory, and a short pause at each cut (the
 * queue is drained once, the pictures are made). Nothing runs while off.
 */

#pragma once

#include <Windows.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <format>
#include <string>
#include <vector>

#include <include/reshade.hpp>

#include "../frame_capture.hpp"  // PqToNits, HalfToFloat, ToDisplay, WritePng, GameFolder, Encoding
#include "../sssr_state.hpp"     // the cut signals

namespace renodx::games::detroitbecomehuman::dlss::cut_pictures {

inline constexpr std::uint32_t kRing = 5u;     // frames kept: the 3 before the cut's present, its own, the next
inline constexpr std::uint32_t kScale = 4u;    // pictures at a quarter of the width and height
inline constexpr std::uint32_t kMaxCuts = 60u;  // pictures per session
inline constexpr float kChanged = 0.05f;       // a pixel "changed" (perceptual brightness 0..1)

inline std::atomic<bool> g_enabled{false};  // dgi-refl-test.txt "cutpics=0|1" (addon.cpp PollReflTestFile)

struct State {
  reshade::api::device* device = nullptr;
  std::array<reshade::api::resource, kRing> buffers = {};
  std::array<std::uint64_t, kRing> serial = {};  // the present copied there (0 = none yet)
  std::uint32_t width = 0u, height = 0u, row_pitch = 0u, bytes_per_pixel = 4u;
  reshade::api::format format = reshade::api::format::unknown;
  frame_capture::Encoding encoding = frame_capture::Encoding::kUnknown;
  std::uint64_t presents = 0u;
  std::uint64_t last_cut_ms = 0u, last_jump_ms = 0u;
  std::uint64_t trigger = 0u;  // the present a cut was seen at (0 = none waiting)
  std::string trigger_text;
  std::uint32_t saved = 0u, ignored = 0u;
  std::filesystem::path folder;
  bool failed = false;
};
inline State g_state;  // the present thread only

inline void Log(const std::string& text, reshade::log::level level = reshade::log::level::info) {
  reshade::log::message(level, ("Detroit cut pictures: " + text).c_str());
}

inline void Free(reshade::api::command_queue* queue) {
  auto& s = g_state;
  if (s.device != nullptr) {
    if (queue != nullptr) queue->wait_idle();  // the last copies may still run
    for (auto& buffer : s.buffers) {
      if (buffer.handle != 0u) s.device->destroy_resource(buffer);
      buffer = {0u};
    }
  }
  s.device = nullptr;
  s.serial = {};
  s.width = s.height = s.row_pitch = 0u;
  s.trigger = 0u;
}

[[nodiscard]] inline frame_capture::Encoding EncodingOf(reshade::api::format format, reshade::api::color_space space) {
  using frame_capture::Encoding;
  switch (format) {
    case reshade::api::format::r10g10b10a2_unorm:
      return space == reshade::api::color_space::hdr10_pq ? Encoding::kPq10 : Encoding::kUnknown;
    case reshade::api::format::b10g10r10a2_unorm:
      return space == reshade::api::color_space::hdr10_pq ? Encoding::kBgrPq10 : Encoding::kUnknown;
    case reshade::api::format::r16g16b16a16_float:
      return Encoding::kScrgb16;
    case reshade::api::format::r8g8b8a8_unorm:
      return Encoding::kSrgb8;
    case reshade::api::format::b8g8r8a8_unorm:
      return Encoding::kBgr8;
    default:
      return Encoding::kUnknown;
  }
}

// One pixel of a copy: linear BT.709 nits (as frame_capture::DecodePixel) and perceptual brightness 0..1.
inline void Decode(const std::uint8_t* row, std::uint32_t x, frame_capture::Encoding encoding, float rgb[3],
                   float* luma) {
  using frame_capture::Encoding;
  switch (encoding) {
    case Encoding::kPq10:
    case Encoding::kBgrPq10: {
      std::uint32_t v;
      std::memcpy(&v, row + x * 4u, 4u);
      std::uint32_t r = v & 1023u, g = (v >> 10u) & 1023u, b = (v >> 20u) & 1023u;
      if (encoding == Encoding::kBgrPq10) std::swap(r, b);
      *luma = (0.2627f * r + 0.6780f * g + 0.0593f * b) / 1023.f;
      const auto& pq = frame_capture::PqToNits();
      const float r2 = pq[r], g2 = pq[g], b2 = pq[b];
      rgb[0] = 1.6605f * r2 - 0.5876f * g2 - 0.0728f * b2;
      rgb[1] = -0.1246f * r2 + 1.1329f * g2 - 0.0083f * b2;
      rgb[2] = -0.0182f * r2 - 0.1006f * g2 + 1.1187f * b2;
      return;
    }
    case Encoding::kScrgb16: {
      std::uint16_t h[3];
      std::memcpy(h, row + x * 8u, 6u);
      const auto& half = frame_capture::HalfToFloat();
      for (int c = 0; c < 3; ++c) rgb[c] = half[h[c]] * 80.f;
      const float y = std::max(0.f, 0.2126f * rgb[0] + 0.7152f * rgb[1] + 0.0722f * rgb[2]);
      *luma = std::isfinite(y) ? std::log2(1.f + std::min(y, 10000.f)) / 13.288f : 1.f;
      return;
    }
    case Encoding::kSrgb8:
    case Encoding::kBgr8: {
      std::uint8_t r = row[x * 4u], g = row[x * 4u + 1u], b = row[x * 4u + 2u];
      if (encoding == Encoding::kBgr8) std::swap(r, b);
      *luma = (0.2126f * r + 0.7152f * g + 0.0722f * b) / 255.f;
      const auto lin = [](std::uint8_t c) {
        const float v = c / 255.f;
        return 203.f * (v <= 0.04045f ? v / 12.92f : std::pow((v + 0.055f) / 1.055f, 2.4f));
      };
      rgb[0] = lin(r);
      rgb[1] = lin(g);
      rgb[2] = lin(b);
      return;
    }
    default:
      rgb[0] = rgb[1] = rgb[2] = 0.f;
      *luma = 0.f;
  }
}

// At the present two after the cut's: the queue is drained (the copies of the frames up to the last present are done),
// the kRing frames are made into one strip, and the log gets the change between neighbours.
inline void Save(reshade::api::command_queue* queue) {
  auto& s = g_state;
  const std::uint64_t first = s.trigger - 3u;
  for (std::uint64_t f = first; f < first + kRing; ++f) {
    if (s.serial[f % kRing] != f) {
      ++s.ignored;
      Log(std::format("a cut at present {} ({}): not all its frames were copied; no picture", s.trigger, s.trigger_text));
      return;
    }
  }
  queue->wait_idle();
  const std::uint32_t w = s.width / kScale, h = s.height / kScale;
  constexpr std::uint32_t kGap = 4u;
  const std::uint32_t strip_width = w * kRing + kGap * (kRing - 1u);
  std::vector<std::uint8_t> strip(static_cast<std::size_t>(strip_width) * h * 3u, 255u);  // white gaps
  std::array<std::vector<float>, kRing> lumas;
  std::array<float, kRing> mean_luma = {};
  for (std::uint32_t k = 0u; k < kRing; ++k) {
    const auto buffer = s.buffers[(first + k) % kRing];
    void* mapped = nullptr;
    if (!s.device->map_buffer_region(buffer, 0u, UINT64_MAX, reshade::api::map_access::read_only, &mapped)
        || mapped == nullptr) {
      ++s.ignored;
      Log("could not read a copy; no picture", reshade::log::level::warning);
      return;
    }
    const auto* data = static_cast<const std::uint8_t*>(mapped);
    auto& luma = lumas[k];
    luma.assign(static_cast<std::size_t>(w) * h, 0.f);
    double luma_sum = 0.0;
    for (std::uint32_t y = 0u; y < h; ++y) {
      for (std::uint32_t x = 0u; x < w; ++x) {
        // The mean of 4 of the 16 pixels under this one (2 x 2 spread over the 4 x 4 block).
        float sum[3] = {0.f, 0.f, 0.f};
        float l_sum = 0.f;
        for (std::uint32_t j = 0u; j < 2u; ++j) {
          const std::uint8_t* row = data + static_cast<std::size_t>(y * kScale + 1u + 2u * j) * s.row_pitch;
          for (std::uint32_t i = 0u; i < 2u; ++i) {
            float rgb[3];
            float l = 0.f;
            Decode(row, x * kScale + 1u + 2u * i, s.encoding, rgb, &l);
            for (int c = 0; c < 3; ++c) sum[c] += rgb[c];
            l_sum += l;
          }
        }
        auto* out = strip.data() + (static_cast<std::size_t>(y) * strip_width + k * (w + kGap) + x) * 3u;
        for (int c = 0; c < 3; ++c) out[c] = frame_capture::ToDisplay(sum[c] * 0.25f);
        luma[static_cast<std::size_t>(y) * w + x] = l_sum * 0.25f;
        luma_sum += l_sum * 0.25f;
      }
    }
    s.device->unmap_buffer_region(buffer);
    mean_luma[k] = static_cast<float>(luma_sum / (static_cast<double>(w) * h));
  }
  if (s.folder.empty()) {
    std::time_t now = std::time(nullptr);
    std::tm local = {};
    localtime_s(&local, &now);
    char stamp[32] = {};
    std::strftime(stamp, sizeof(stamp), "%Y%m%d-%H%M%S", &local);
    s.folder = frame_capture::GameFolder() / L"dgi-captures" / (std::string("cuts-") + stamp);
  }
  std::error_code error;
  std::filesystem::create_directories(s.folder, error);
  ++s.saved;
  const auto path = s.folder / std::format("cut-{:02}.png", s.saved);
  const bool written = frame_capture::WritePng(path, strip_width, h, strip);
  std::string changes;
  for (std::uint32_t k = 1u; k < kRing; ++k) {
    double diff = 0.0;
    std::size_t changed = 0u;
    for (std::size_t i = 0u; i < lumas[k].size(); ++i) {
      const float d = std::abs(lumas[k][i] - lumas[k - 1u][i]);
      diff += d;
      if (d > kChanged) ++changed;
    }
    const double n = static_cast<double>(std::max<std::size_t>(lumas[k].size(), 1u));
    changes += std::format("{}{}->{}: {:.4f} mean, {:.1f} % changed", k == 1u ? "" : "; ", k, k + 1u, diff / n,
                           100.0 * static_cast<double>(changed) / n);
  }
  Log(std::format("cut {} at present {} ({}): {} {}; frames 1-5 = 3 before the present it was seen at, that present's "
                  "(4), the next (5); brightness {:.3f} {:.3f} {:.3f} {:.3f} {:.3f}; change between neighbours "
                  "(perceptual 0..1; changed = over {:.2f}): {}",
                  s.saved, s.trigger, s.trigger_text, written ? "saved" : "could NOT write", path.string(),
                  mean_luma[0], mean_luma[1], mean_luma[2], mean_luma[3], mean_luma[4], kChanged, changes));
}

// The present event (addon.cpp OnPresent, test build): copies this frame and saves the pictures of a seen cut.
inline void OnPresent(reshade::api::command_queue* queue, reshade::api::swapchain* swapchain) {
  auto& s = g_state;
  if (!g_enabled.load(std::memory_order_relaxed)) {
    if (s.device != nullptr) {
      Free(queue);
      Log(std::format("off ({} pictures saved, {} cuts without one)", s.saved, s.ignored));
    }
    s.failed = false;
    return;
  }
  if (queue == nullptr || swapchain == nullptr || s.failed) return;
  auto* device = swapchain->get_device();
  const auto back_buffer = swapchain->get_current_back_buffer();
  if (device == nullptr || back_buffer.handle == 0u) return;
  const auto desc = device->get_resource_desc(back_buffer);
  if (s.device != device || desc.texture.width != s.width || desc.texture.height != s.height
      || desc.texture.format != s.format) {
    Free(queue);
    const auto format = reshade::api::format_to_default_typed(desc.texture.format);
    s.encoding = EncodingOf(format, swapchain->get_color_space());
    s.bytes_per_pixel = s.encoding == frame_capture::Encoding::kScrgb16 ? 8u : 4u;
    s.row_pitch = reshade::api::format_row_pitch(desc.texture.format, desc.texture.width);
    if (s.encoding == frame_capture::Encoding::kUnknown || s.row_pitch < desc.texture.width * s.bytes_per_pixel
        || desc.texture.width < 64u || desc.texture.height < 64u || desc.texture.samples > 1u) {
      s.failed = true;
      Log(std::format("this back buffer (format {}, colour space {}) is not supported; off until switched again",
                      static_cast<std::uint32_t>(format), static_cast<std::uint32_t>(swapchain->get_color_space())),
          reshade::log::level::warning);
      return;
    }
    const std::uint64_t size = static_cast<std::uint64_t>(s.row_pitch) * desc.texture.height;
    s.device = device;
    for (auto& buffer : s.buffers) {
      if (!device->create_resource(reshade::api::resource_desc(size, reshade::api::memory_heap::gpu_to_cpu,
                                                               reshade::api::resource_usage::copy_dest),
                                   nullptr, reshade::api::resource_usage::copy_dest, &buffer)
          || buffer.handle == 0u) {
        buffer = {0u};
        Free(queue);
        s.failed = true;
        Log("could not create the frame copies; off until switched again", reshade::log::level::warning);
        return;
      }
    }
    s.width = desc.texture.width;
    s.height = desc.texture.height;
    s.format = desc.texture.format;
    s.last_cut_ms = sssr::g_cut_seen_ms.load(std::memory_order_acquire);
    s.last_jump_ms = sssr::g_jump_confirmed_ms.load(std::memory_order_acquire);
    Log(std::format("on: {}x{}, the last {} frames kept ({:.0f} MB of host memory)", s.width, s.height, kRing,
                    static_cast<double>(size) * kRing / 1048576.0));
  }
  ++s.presents;
  // A cut seen since the last present: the game dropped its reflection history or the camera chain saw a jump
  // (g_cut_seen_ms), or the RT camera check confirmed one (g_jump_confirmed_ms, one frame after the cut).
  const std::uint64_t cut_ms = sssr::g_cut_seen_ms.load(std::memory_order_acquire);
  const std::uint64_t jump_ms = sssr::g_jump_confirmed_ms.load(std::memory_order_acquire);
  std::string seen;
  if (cut_ms != s.last_cut_ms) {
    seen = sssr::g_cut_source.load(std::memory_order_relaxed) == 1u
               ? std::string("the game dropped its reflection history")
               : std::format("the camera chain saw a jump of {:.2f} m, {:.1f} deg",
                             sssr::g_cut_move_cm.load(std::memory_order_relaxed) / 100.0,
                             sssr::g_cut_turn_deg10.load(std::memory_order_relaxed) / 10.0);
  }
  if (jump_ms != s.last_jump_ms) {
    seen += std::string(seen.empty() ? "" : ", and ") + "the RT camera check confirmed a jump";
  }
  s.last_cut_ms = cut_ms;
  s.last_jump_ms = jump_ms;
  if (!seen.empty()) {
    if (s.trigger == 0u && s.presents > kRing && s.saved < kMaxCuts) {
      s.trigger = s.presents;
      s.trigger_text = seen;
    } else if (s.trigger != 0u) {
      s.trigger_text += std::format("; at the next present{}: {}", s.presents - s.trigger > 1u ? "s" : "", seen);
    } else {
      ++s.ignored;
    }
  }
  if (s.trigger != 0u && s.presents == s.trigger + 2u) {
    Save(queue);
    s.trigger = 0u;
  }
  // This frame's copy (recorded into the immediate command list, which the present submits after the game's work).
  const std::uint32_t slot = static_cast<std::uint32_t>(s.presents % kRing);
  auto* cmd_list = queue->get_immediate_command_list();
  if (cmd_list == nullptr) return;
  cmd_list->barrier(back_buffer, reshade::api::resource_usage::present, reshade::api::resource_usage::copy_source);
  cmd_list->copy_texture_to_buffer(back_buffer, 0u, nullptr, s.buffers[slot], 0u, 0u, 0u);
  cmd_list->barrier(back_buffer, reshade::api::resource_usage::copy_source, reshade::api::resource_usage::present);
  s.serial[slot] = s.presents;
}

}  // namespace renodx::games::detroitbecomehuman::dlss::cut_pictures
