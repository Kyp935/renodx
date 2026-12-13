/*
 * SPDX-License-Identifier: MIT
 *
 * Detroit Frame Capture (Dec 3 2026; the author: "id like you to be able to judge the entire image so you can see
 * flickering or irregularities"). A test tool: captures a run of consecutive frames of the game's final image (the
 * back buffer at the generic present event, before ReShade's overlay; real frames, not frame-generation ones) and
 * writes pictures and a report someone can judge without watching the game:
 *   - frame.png: the last frame (half size, HDR tone-mapped for viewing).
 *   - problems.png: the same, dimmed, with flicker in red (how often a pixel's brightness turned up then down between
 *     frames: steady motion turns one way, flicker alternates), brief single-pixel sparks in yellow and brief black
 *     specks in cyan (steady ones, such as stars and distant lamps, in dim orange); the worst areas boxed in white.
 *   - hot-NN.png: each boxed flicker area at full size x2, the last 4 frames side by side (oldest left).
 *   - spark-NN.png: the same for the areas with the most brief sparks / specks.
 *   - report.txt: scores, the boxed areas (screen pixels), per-frame brightness / change / brief sparks / specks (pops
 *     and exposure jumps stand out), and the [renodx-preset1] settings at the time.
 * Triggers: the "Frame Capture Key" (Off by default), or a file dgi-capture-request.txt in the game folder (content
 * optional: "frames=90", "note=some-name", "camera=N", "pan=D", "strafe=M", "freeze=0", "cutto=N", "cutat=F",
 * "savecam=N", "flash=1": flash-NN.png close-ups of one-frame flashes, see Job::flash), so a test script can ask for
 * one without a key press. Nothing runs until triggered; while capturing, each frame waits for its copy (the game slows
 * down during the capture only).
 * Pan motion compensation (Dec 3 2026): while the frozen camera turns ("pan=D" degrees per camera update), each frame is
 * compared with the frame before turned back. A pure turn maps one frame onto the next exactly (a rotation homography
 * from the game's field of view, ssgi_state.hpp, and the turn axis, camera_freeze.hpp). The turn per captured frame is
 * measured from the pictures (a coarse search on 16x16-pixel averages, both signs and 0, refined on 8x8 ones) and the
 * exact pan (x a whole number of camera updates) used when the pictures agree. Each pixel's history (change, direction,
 * reversals, frames followed) is carried along with the motion. "strafe=M" (metres sideways per camera update) has
 * parallax and is not compensated.
 * Brief sparks (Dec 3 2026): a spark / speck counts as brief (the problem) when the same spot, followed with the
 * camera's turn, is clearly darker (specks: brighter) in the frames around it, within 2 frames; steady ones (3+ frames:
 * stars, lamps, neon) are reported apart.
 */

#pragma once

#include <Windows.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <format>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <include/reshade.hpp>

#include "camera_freeze.hpp"
#include "ssgi_state.hpp"  // the main camera's field of view (pan motion compensation)

namespace renodx::games::detroitbecomehuman::dlss::frame_capture {

inline constexpr std::uint32_t kDefaultFrames = 60u;
inline constexpr std::uint32_t kMinFrames = 8u;
inline constexpr std::uint32_t kMaxFrames = 240u;
inline constexpr std::uint32_t kRing = 4u;          // full frames kept for the close-up strips
inline constexpr std::uint32_t kBlock = 32u;        // problem areas are found on a 32 px grid
inline constexpr std::uint32_t kCrop = 160u;        // close-up size (screen pixels), shown x2
inline constexpr std::uint32_t kHotspots = 8u;
inline constexpr std::uint32_t kSparkSpots = 4u;
// "flash=1" (Dec 4 2026): one-frame flashes of a 32 px block (brighter or darker for one frame, then back).
inline constexpr std::uint32_t kFlashSpots = 6u;     // the strongest kept, no two within 4 blocks of each other
inline constexpr std::uint32_t kFlashCrop = 384u;    // their close-ups (screen pixels, shown x1)
inline constexpr float kFlashMin = 0.01f;            // a flash that counts (block mean, perceptual 0..1 scale)
inline constexpr float kChange = 0.006f;            // a brightness change that counts (perceptual 0..1 scale)
inline constexpr float kSpark = 0.12f;              // a pixel this much brighter / darker than all 8 neighbours
inline constexpr std::uint32_t kMaxCandidates = 100000u;  // sparks / specks judged per frame (more are counted only)
inline constexpr std::size_t kMaxEvents = 4000000u;       // judged sparks / specks kept for the pictures
inline constexpr std::uint32_t kMaxWorkers = 8u;          // threads for the compensated pass
inline constexpr double kRadPerDeg = 0.017453292519943295;

inline std::atomic<int> g_hotkey{0};                 // virtual-key code, 0 = off
inline std::atomic<std::uint32_t> g_frames{kDefaultFrames};

enum class Encoding { kUnknown, kSrgb8, kBgr8, kPq10, kBgrPq10, kScrgb16 };

struct FrameStats {
  float mean_luma = 0.f;
  float mean_change = 0.f;          // with pan motion compensation: along the motion (the leftover difference)
  std::uint32_t sparks = 0u;        // brief sparks (1-2 frames) shown in this frame
  std::uint32_t specks = 0u;        // brief black specks
  std::uint32_t sparks_all = 0u;    // every spark / speck found in this frame (brief, steady, undecided)
  std::uint32_t specks_all = 0u;
  // Pan motion compensation: this frame's turn from the frame before.
  float turn_deg = 0.f;             // the turn used
  float turn_est_deg = 0.f;         // the turn measured from the pictures
  std::uint8_t turn_source = 0u;    // 0 not measured, 1 the exact pan x turn_k, 2 the usual measured turn, 3 this pair's
  std::int8_t turn_k = 0;
  float raw_change = 0.f;           // mean change without compensation
  float no_source = 0.f;            // share of the picture with no source in the frame before
};

// A spark / speck found in one frame, waiting for the frames after it. Spot states in the frames around it:
inline constexpr std::uint8_t kSpotUnknown = 0u;  // not seen (before the first / after the last frame, off screen)
inline constexpr std::uint8_t kSpotGone = 1u;     // clearly darker there (specks: clearly brighter)
inline constexpr std::uint8_t kSpotThere = 2u;    // still there
struct SparkCandidate {
  float value = 0.f;   // the pixel's brightness
  float ref = 0.f;     // its brightest neighbour (specks: darkest)
  std::uint32_t frame = 0u;
  std::uint16_t x = 0u, y = 0u;
  bool speck = false;
  std::uint8_t before1 = kSpotUnknown, before2 = kSpotUnknown, after1 = kSpotUnknown, after2 = kSpotUnknown;
};
// A judged spark / speck (brief or steady), for the pictures.
struct SparkEvent {
  std::uint16_t x = 0u, y = 0u;
  std::uint16_t frame = 0u;
  std::uint8_t speck = 0u;
  std::uint8_t brief = 0u;
};

struct Mat3 {
  float m[9] = {1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f};  // row-major
};

// The rendered picture on the screen and the camera's projection, for pan motion compensation. Camera space is the
// game's: x right, y up, z back (the view looks down -z).
struct Warp {
  float cx = 0.f, cy = 0.f;            // picture centre (screen pixels; pixel x spans x .. x + 1)
  float kx = 1.f, ky = 1.f;            // screen pixels per unit of tan(angle) from the view direction
  int x0 = 0, x1 = 0, y0 = 0, y1 = 0;  // first / last pixel inside the picture (black bars outside it)
  float axis[3] = {0.f, 1.f, 0.f};     // the turn axis in camera space
};

// Brightness averaged over factor x factor blocks (the turn is measured on these).
struct LowRes {
  std::uint32_t w = 0u, h = 0u, factor = 1u;
  int x0 = 0, x1 = -1, y0 = 0, y1 = -1;  // blocks inside the picture
  std::vector<float> v;
};

struct FlashShot {
  std::uint32_t frame = 0u, x = 0u, y = 0u;   // the flash frame; top-left of the 32 px block (screen pixels)
  float before = 0.f, at = 0.f, after = 0.f;  // the block's mean brightness in the frame before, the flash, after
  float score = 0.f;                          // the smaller of the two steps
  std::vector<std::uint8_t> strip;            // before / flash / after close-ups, display RGB8
  std::uint32_t strip_w = 0u, strip_h = 0u;
};

struct Job {
  std::uint32_t width = 0u, height = 0u, frames_wanted = 0u, frames_done = 0u;
  Encoding encoding = Encoding::kUnknown;
  std::string format_name;
  std::string note;
  std::array<std::uint32_t, 4> region = {};      // "region=x,y,w,h": an area measured on its own (Dec 9 2026)
  std::filesystem::path folder;
  std::vector<std::uint8_t> raw;                 // one back buffer copy
  std::vector<float> luma[3];                    // perceptual brightness of the last 3 frames (frame n in [n % 3])
  std::vector<float> sum_change;                 // sum of |change| per pixel
  std::vector<std::int8_t> last_sign;            // direction of the last counted change
  std::vector<std::uint8_t> flips;               // direction reversals per pixel
  std::array<std::vector<std::uint8_t>, kRing> ring;  // display RGB8 of the last kRing frames
  std::vector<FrameStats> stats;
  std::string settings;
  std::string camera_note = "moving (Camera Freeze not used)";
  // Motion (request "pan=" / "strafe="; applied only while the camera is frozen).
  float pan_deg = 0.f;
  float strafe_m = 0.f;
  bool frozen = false;
  bool compensate = false;                       // pan motion compensation on
  std::string motion_note = "not used";
  Warp warp;
  std::vector<double> yaw;                       // per frame: radians turned since the first frame (0 without)
  LowRes low8[2], low16[2];                      // [0] this frame, [1] the frame before
  std::vector<double> estimates;                 // picture-measured turns of pairs that matched no exact pan
  std::vector<std::uint8_t> tracked;             // compensated: frame pairs each pixel's history was followed for
  std::vector<float> next_sum;                   // compensated: the history arrays written this frame
  std::vector<std::int8_t> next_sign;
  std::vector<std::uint8_t> next_flips, next_tracked;
  // Sparks / specks: found in one frame, judged brief or steady once the 2 frames after it are in.
  std::vector<SparkCandidate> pending;
  std::vector<SparkEvent> events;
  std::uint64_t brief_sparks = 0u, brief_specks = 0u, steady_sparks = 0u, steady_specks = 0u;
  std::uint64_t undecided_sparks = 0u, undecided_specks = 0u, unjudged = 0u;
  double analysis_ms = 0.0, compensation_ms = 0.0;  // summed over the frames (AddFrame, and its turn measurement + pass)
  // "flash=1" (Dec 4 2026; the author: RT reflections flash on Connor's jacket in a cutscene): every frame is kept for the
  // close-ups, the 32 px blocks' mean brightness of the last 3 frames (frame n in [n % 3]) is compared, and the
  // strongest one-frame flashes are kept as before / flash / after close-ups (flash-NN.png).
  bool flash = false;
  std::vector<float> block_luma[3];
  std::vector<FlashShot> flashes;
  std::uint64_t flash_blocks = 0u;   // block flashes of kFlashMin or more (all frames)
  std::vector<std::uint32_t> flash_frames;  // per frame: blocks that flashed by kFlashMin or more
};

inline std::atomic<int> g_state{0};  // 0 idle, 1 capturing, 2 writing, 3 waiting for a frozen camera to settle
inline std::unique_ptr<Job> g_job;   // owned by the present thread while capturing
// Camera Freeze (camera_freeze.hpp): a capture freezes the camera when the tool is installed (request "freeze=0" to
// skip), waits kSettleFrames for the upscaler's history to settle on the still view, then records.
inline constexpr std::uint32_t kSettleFrames = 40u;
inline std::uint32_t g_settle_left = 0u;
inline std::uint32_t g_pending_frames = 0u;
inline std::string g_pending_note;
inline float g_pending_pan = 0.f;
inline float g_pending_strafe = 0.f;
// "cutto=N" / "cutat=F" (Dec 4 2026; the author: RT GI's "Lighting shifts" at camera cuts): after recorded frame F (default
// 10), move the frozen camera to saved position N (camera_freeze.hpp slots 1-3): a camera cut inside the recording.
inline int g_cut_slot = 0;
inline std::uint32_t g_cut_at = 10u;
// "savecam=N" (Dec 4 2026): when the recording starts, save the frozen camera as position N (a later cutto=N jumps
// back to it).
inline int g_save_cam = 0;
inline bool g_flash_wanted = false;  // "flash=1": find one-frame flashes (Job::flash)
inline std::array<std::uint32_t, 4> g_next_region = {};  // "region=x,y,w,h" of the next capture (Dec 9 2026)
inline void SaveCameraIfAsked() {
  if (g_save_cam == 0) return;
  camera_freeze::g_save_slot.store(g_save_cam, std::memory_order_release);
  reshade::log::message(reshade::log::level::info,
                        std::format("Detroit frame capture: saving the frozen camera as position {}", g_save_cam).c_str());
  g_save_cam = 0;
}
inline bool g_froze_for_capture = false;

// ---- small helpers -------------------------------------------------------------------------------------------------
[[nodiscard]] inline float Clamp01(float v) { return v < 0.f ? 0.f : (v > 1.f ? 1.f : v); }

[[nodiscard]] inline const std::array<float, 1024>& PqToNits() {
  static const std::array<float, 1024> table = [] {
    std::array<float, 1024> t = {};
    constexpr double m1 = 0.1593017578125, m2 = 78.84375, c1 = 0.8359375, c2 = 18.8515625, c3 = 18.6875;
    for (std::size_t i = 0; i < t.size(); ++i) {
      const double e = std::pow(static_cast<double>(i) / 1023.0, 1.0 / m2);
      const double v = std::max(e - c1, 0.0) / (c2 - c3 * e);
      t[i] = static_cast<float>(10000.0 * std::pow(v, 1.0 / m1));
    }
    return t;
  }();
  return table;
}

[[nodiscard]] inline const std::vector<float>& HalfToFloat() {
  static const std::vector<float> table = [] {
    std::vector<float> t(65536u);
    for (std::uint32_t h = 0u; h < 65536u; ++h) {
      const std::uint32_t sign = (h >> 15u) & 1u, exponent = (h >> 10u) & 31u, mantissa = h & 1023u;
      float v;
      if (exponent == 0u) {
        v = std::ldexp(static_cast<float>(mantissa), -24);
      } else if (exponent == 31u) {
        v = mantissa != 0u ? std::numeric_limits<float>::quiet_NaN() : std::numeric_limits<float>::infinity();
      } else {
        v = std::ldexp(static_cast<float>(mantissa + 1024u), static_cast<int>(exponent) - 25);
      }
      t[h] = sign != 0u ? -v : v;
    }
    return t;
  }();
  return table;
}

// Linear light in nits -> display 8-bit sRGB (exposure: SDR white 203 nits -> 0.78 before the sRGB curve), through a
// 4096-entry table on log2(1 + nits).
inline constexpr float kDisplayLogScale = 4095.f / 13.288f;  // log2(1 + 10000)
[[nodiscard]] inline const std::array<std::uint8_t, 4096>& DisplayTable() {
  static const std::array<std::uint8_t, 4096> table = [] {
    std::array<std::uint8_t, 4096> t = {};
    for (std::size_t i = 0; i < t.size(); ++i) {
      const float nits = std::exp2(static_cast<float>(i) / kDisplayLogScale) - 1.f;
      const float x = 1.f - std::exp(-1.5f * nits / 203.f);
      const float s = x <= 0.0031308f ? 12.92f * x : 1.055f * std::pow(x, 1.f / 2.4f) - 0.055f;
      t[i] = static_cast<std::uint8_t>(Clamp01(s) * 255.f + 0.5f);
    }
    return t;
  }();
  return table;
}
[[nodiscard]] inline std::uint8_t ToDisplay(float nits) {
  if (!(nits > 0.f)) return 0u;
  const float index = std::log2(1.f + std::min(nits, 10000.f)) * kDisplayLogScale;
  return DisplayTable()[static_cast<std::size_t>(std::min(index, 4095.f))];
}

// Decodes pixel i of the raw copy: perceptual brightness (0..1) and linear BT.709 nits.
inline void DecodePixel(const Job& job, std::size_t i, float* luma, float rgb[3]) {
  const std::uint8_t* p = job.raw.data();
  switch (job.encoding) {
    case Encoding::kPq10:
    case Encoding::kBgrPq10: {
      std::uint32_t v;
      std::memcpy(&v, p + i * 4u, 4u);
      std::uint32_t r = v & 1023u, g = (v >> 10u) & 1023u, b = (v >> 20u) & 1023u;
      if (job.encoding == Encoding::kBgrPq10) std::swap(r, b);
      *luma = (0.2627f * r + 0.6780f * g + 0.0593f * b) / 1023.f;  // PQ is perceptual already
      const auto& pq = PqToNits();
      const float r2 = pq[r], g2 = pq[g], b2 = pq[b];  // BT.2020 -> BT.709
      rgb[0] = 1.6605f * r2 - 0.5876f * g2 - 0.0728f * b2;
      rgb[1] = -0.1246f * r2 + 1.1329f * g2 - 0.0083f * b2;
      rgb[2] = -0.0182f * r2 - 0.1006f * g2 + 1.1187f * b2;
      return;
    }
    case Encoding::kScrgb16: {
      std::uint16_t h[3];
      std::memcpy(h, p + i * 8u, 6u);
      const auto& half = HalfToFloat();
      for (int c = 0; c < 3; ++c) rgb[c] = half[h[c]] * 80.f;
      const float y = std::max(0.f, 0.2126f * rgb[0] + 0.7152f * rgb[1] + 0.0722f * rgb[2]);
      *luma = std::isfinite(y) ? std::log2(1.f + std::min(y, 10000.f)) / 13.288f : 1.f;  // log2(1 + 10000)
      return;
    }
    case Encoding::kSrgb8:
    case Encoding::kBgr8: {
      std::uint8_t r = p[i * 4u], g = p[i * 4u + 1u], b = p[i * 4u + 2u];
      if (job.encoding == Encoding::kBgr8) std::swap(r, b);
      *luma = (0.2126f * r + 0.7152f * g + 0.0722f * b) / 255.f;
      const auto lin = [](std::uint8_t c) {
        const float s = c / 255.f;
        return 203.f * (s <= 0.04045f ? s / 12.92f : std::pow((s + 0.055f) / 1.055f, 2.4f));
      };
      rgb[0] = lin(r);
      rgb[1] = lin(g);
      rgb[2] = lin(b);
      return;
    }
    default:
      *luma = 0.f;
      rgb[0] = rgb[1] = rgb[2] = 0.f;
  }
}

// ---- PNG (stored deflate: no compression library needed) ------------------------------------------------------------
[[nodiscard]] inline std::uint32_t Crc32(const std::uint8_t* data, std::size_t size, std::uint32_t crc = 0u) {
  static const std::array<std::uint32_t, 256> table = [] {
    std::array<std::uint32_t, 256> t = {};
    for (std::uint32_t n = 0u; n < 256u; ++n) {
      std::uint32_t c = n;
      for (int k = 0; k < 8; ++k) c = (c & 1u) != 0u ? 0xEDB88320u ^ (c >> 1u) : c >> 1u;
      t[n] = c;
    }
    return t;
  }();
  crc = ~crc;
  for (std::size_t i = 0; i < size; ++i) crc = table[(crc ^ data[i]) & 0xFFu] ^ (crc >> 8u);
  return ~crc;
}

inline bool WritePng(const std::filesystem::path& path, std::uint32_t width, std::uint32_t height,
                     const std::vector<std::uint8_t>& rgb) {
  std::vector<std::uint8_t> raw;
  raw.reserve(static_cast<std::size_t>(height) * (width * 3u + 1u));
  for (std::uint32_t y = 0u; y < height; ++y) {
    raw.push_back(0u);
    const auto* row = rgb.data() + static_cast<std::size_t>(y) * width * 3u;
    raw.insert(raw.end(), row, row + static_cast<std::size_t>(width) * 3u);
  }
  std::vector<std::uint8_t> z = {0x78u, 0x01u};
  std::uint32_t a = 1u, b = 0u;
  for (std::uint8_t v : raw) {
    a = (a + v) % 65521u;
    b = (b + a) % 65521u;
  }
  for (std::size_t at = 0u; at < raw.size() || at == 0u;) {
    const std::size_t n = std::min<std::size_t>(65535u, raw.size() - at);
    const bool last = at + n >= raw.size();
    z.push_back(last ? 1u : 0u);
    z.push_back(static_cast<std::uint8_t>(n & 0xFFu));
    z.push_back(static_cast<std::uint8_t>(n >> 8u));
    z.push_back(static_cast<std::uint8_t>(~n & 0xFFu));
    z.push_back(static_cast<std::uint8_t>((~n >> 8u) & 0xFFu));
    z.insert(z.end(), raw.begin() + static_cast<std::ptrdiff_t>(at), raw.begin() + static_cast<std::ptrdiff_t>(at + n));
    at += n;
    if (last) break;
  }
  const std::uint32_t adler = (b << 16u) | a;
  for (int s = 24; s >= 0; s -= 8) z.push_back(static_cast<std::uint8_t>(adler >> s));

  std::vector<std::uint8_t> file = {0x89u, 'P', 'N', 'G', 0x0Du, 0x0Au, 0x1Au, 0x0Au};
  const auto chunk = [&file](const char* type, const std::vector<std::uint8_t>& data) {
    const auto n = static_cast<std::uint32_t>(data.size());
    for (int s = 24; s >= 0; s -= 8) file.push_back(static_cast<std::uint8_t>(n >> s));
    const std::size_t start = file.size();
    file.insert(file.end(), type, type + 4);
    file.insert(file.end(), data.begin(), data.end());
    const std::uint32_t crc = Crc32(file.data() + start, file.size() - start);
    for (int s = 24; s >= 0; s -= 8) file.push_back(static_cast<std::uint8_t>(crc >> s));
  };
  std::vector<std::uint8_t> header(13u, 0u);
  for (int s = 0; s < 4; ++s) {
    header[s] = static_cast<std::uint8_t>(width >> (24 - 8 * s));
    header[4 + s] = static_cast<std::uint8_t>(height >> (24 - 8 * s));
  }
  header[8] = 8u;  // bit depth
  header[9] = 2u;  // RGB
  chunk("IHDR", header);
  chunk("IDAT", z);
  chunk("IEND", {});
  const HANDLE handle = CreateFileW(path.c_str(), GENERIC_WRITE, 0u, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (handle == INVALID_HANDLE_VALUE) return false;
  DWORD written = 0u;
  const BOOL ok = WriteFile(handle, file.data(), static_cast<DWORD>(file.size()), &written, nullptr);
  CloseHandle(handle);
  return ok != FALSE && written == file.size();
}

// ---- capture ---------------------------------------------------------------------------------------------------------
[[nodiscard]] inline std::filesystem::path GameFolder() {
  wchar_t exe[MAX_PATH] = {};
  if (GetModuleFileNameW(nullptr, exe, MAX_PATH) == 0u) return {};
  return std::filesystem::path(exe).parent_path();
}

[[nodiscard]] inline std::string SettingsSnapshot() {
  static constexpr const char* kKeys[] = {
      "UpscalerBackend", "DLSSMode", "DLSSPreset", "ResolutionScalePreset", "FrameGeneration", "JitterPattern",
      "TextureSharpness", "FSRGameCamera", "FSRBrightPixelStability", "FSRThinObjectStability", "AOSource",
      "AOSkipGamePasses", "SSSREnabled", "ContactShadows", "ContactShadowsLamps", "ContactShadowsBeforeGlass",
      "SSGIEnabled", "SSGIIntensity", "AOColorBounce"};
  std::string text;
  for (const char* key : kKeys) {
    char value[64] = {};
    std::size_t size = sizeof(value);
    if (reshade::get_config_value(nullptr, "renodx-preset1", key, value, &size)) {
      text += std::format("  {} = {}\n", key, value);
    }
  }
  return text;
}

// ---- pan motion compensation ------------------------------------------------------------------------------------------
// The request's motion: pan (degrees per camera update) and strafe (metres per camera update); applied only while the
// camera is frozen (camera_freeze.hpp).
struct Motion {
  float pan_deg = 0.f;
  float strafe_m = 0.f;
  bool frozen = false;
};

// Turn by `rad` about the unit `axis` (Rodrigues).
[[nodiscard]] inline Mat3 Rotation(const float axis[3], double rad) {
  const double c = std::cos(rad), s = std::sin(rad), t = 1.0 - c;
  const double x = axis[0], y = axis[1], z = axis[2];
  Mat3 r;
  r.m[0] = static_cast<float>(c + x * x * t);
  r.m[1] = static_cast<float>(x * y * t - z * s);
  r.m[2] = static_cast<float>(x * z * t + y * s);
  r.m[3] = static_cast<float>(y * x * t + z * s);
  r.m[4] = static_cast<float>(c + y * y * t);
  r.m[5] = static_cast<float>(y * z * t - x * s);
  r.m[6] = static_cast<float>(z * x * t - y * s);
  r.m[7] = static_cast<float>(z * y * t + x * s);
  r.m[8] = static_cast<float>(c + z * z * t);
  return r;
}

// Where screen pixel (x, y) of one frame (pixel-index coordinates) was in another frame, `r` = Rotation(axis, the yaw
// of this frame - the yaw of the other). False when it falls behind that camera. For a camera that turned left by
// yaw (the pan's sign), the source of the centre pixel lies left of the centre: content moves right.
inline bool MapPoint(const Warp& w, const Mat3& r, float x, float y, float* ox, float* oy) {
  const float dx = (x + 0.5f - w.cx) / w.kx, dy = (w.cy - (y + 0.5f)) / w.ky;
  const float sz = r.m[6] * dx + r.m[7] * dy - r.m[8];
  if (!(sz < -1e-4f)) return false;
  const float inv = -1.f / sz;
  *ox = w.cx + (r.m[0] * dx + r.m[1] * dy - r.m[2]) * inv * w.kx - 0.5f;
  *oy = w.cy - (r.m[3] * dx + r.m[4] * dy - r.m[5]) * inv * w.ky - 0.5f;
  return true;
}

inline void SetUpLowRes(LowRes& l, std::uint32_t width, std::uint32_t height, std::uint32_t factor, const Warp& w) {
  l.factor = factor;
  l.w = width / factor;
  l.h = height / factor;
  l.v.assign(static_cast<std::size_t>(l.w) * l.h, 0.f);
  // Blocks whose centre lies inside the picture by at least one and a half blocks (the blur below reaches one block
  // further).
  const float f = static_cast<float>(factor), half = 0.5f * (f - 1.f);
  l.x0 = std::max(0, static_cast<int>(std::ceil((static_cast<float>(w.x0) + 1.5f * f - half) / f)));
  l.x1 = std::min(static_cast<int>(l.w) - 1, static_cast<int>(std::floor((static_cast<float>(w.x1) - 1.5f * f - half) / f)));
  l.y0 = std::max(0, static_cast<int>(std::ceil((static_cast<float>(w.y0) + 1.5f * f - half) / f)));
  l.y1 = std::min(static_cast<int>(l.h) - 1, static_cast<int>(std::floor((static_cast<float>(w.y1) - 1.5f * f - half) / f)));
}

// A [1 2 1] / 4 blur in both directions: block averages alias fine texture, which biases the turn measurement; the
// blur removes most of it (checked on rendered test frames: 0.600 degrees measured 0.5625 without, 0.5998 with).
inline void BlurLowRes(LowRes& l) {
  if (l.w < 3u || l.h < 3u) return;
  std::vector<float> row(l.w);
  for (std::uint32_t y = 0u; y < l.h; ++y) {
    float* p = l.v.data() + static_cast<std::size_t>(y) * l.w;
    std::copy(p, p + l.w, row.begin());
    for (std::uint32_t x = 0u; x < l.w; ++x) {
      p[x] = 0.25f * (row[x > 0u ? x - 1u : 0u] + 2.f * row[x] + row[x + 1u < l.w ? x + 1u : x]);
    }
  }
  std::vector<float> column(l.h);
  for (std::uint32_t x = 0u; x < l.w; ++x) {
    for (std::uint32_t y = 0u; y < l.h; ++y) column[y] = l.v[static_cast<std::size_t>(y) * l.w + x];
    for (std::uint32_t y = 0u; y < l.h; ++y) {
      l.v[static_cast<std::size_t>(y) * l.w + x] =
          0.25f * (column[y > 0u ? y - 1u : 0u] + 2.f * column[y] + column[y + 1u < l.h ? y + 1u : y]);
    }
  }
}

// 8x8 and 16x16 block averages of a frame's brightness, blurred.
inline void BuildLowRes(const std::vector<float>& luma, std::uint32_t width, LowRes& l8, LowRes& l16) {
  std::fill(l8.v.begin(), l8.v.end(), 0.f);
  for (std::uint32_t y = 0u; y < l8.h * 8u; ++y) {
    const float* row = luma.data() + static_cast<std::size_t>(y) * width;
    float* out = l8.v.data() + static_cast<std::size_t>(y / 8u) * l8.w;
    for (std::uint32_t bx = 0u; bx < l8.w; ++bx) {
      const float* p = row + static_cast<std::size_t>(bx) * 8u;
      out[bx] += p[0] + p[1] + p[2] + p[3] + p[4] + p[5] + p[6] + p[7];
    }
  }
  for (auto& v : l8.v) v *= 1.f / 64.f;
  for (std::uint32_t y = 0u; y < l16.h; ++y) {
    const float* a = l8.v.data() + static_cast<std::size_t>(y) * 2u * l8.w;
    const float* b = a + l8.w;
    float* out = l16.v.data() + static_cast<std::size_t>(y) * l16.w;
    for (std::uint32_t x = 0u; x < l16.w; ++x) {
      out[x] = 0.25f * (a[2u * x] + a[2u * x + 1u] + b[2u * x] + b[2u * x + 1u]);
    }
  }
  BlurLowRes(l8);
  BlurLowRes(l16);
}

// Mean squared difference between this frame's block averages and the frame before's turned by `rad`; +inf when less
// than half of the picture overlaps.
[[nodiscard]] inline double TurnCost(const Warp& w, const LowRes& cur, const LowRes& prev, double rad) {
  if (cur.x1 <= cur.x0 || cur.y1 <= cur.y0) return std::numeric_limits<double>::infinity();
  const Mat3 r = Rotation(w.axis, rad);
  const float f = static_cast<float>(cur.factor), half = 0.5f * (f - 1.f);
  const float lo_x = static_cast<float>(cur.x0), hi_x = static_cast<float>(cur.x1);
  const float lo_y = static_cast<float>(cur.y0), hi_y = static_cast<float>(cur.y1);
  double sum = 0.0;
  std::size_t used = 0u, total = 0u;
  for (int by = cur.y0; by <= cur.y1; ++by) {
    const float dy = (w.cy - (static_cast<float>(by) * f + half + 0.5f)) / w.ky;
    const float* row = cur.v.data() + static_cast<std::size_t>(by) * cur.w;
    for (int bx = cur.x0; bx <= cur.x1; ++bx) {
      ++total;
      const float dx = (static_cast<float>(bx) * f + half + 0.5f - w.cx) / w.kx;
      const float sz = r.m[6] * dx + r.m[7] * dy - r.m[8];
      if (!(sz < -1e-4f)) continue;
      const float inv = -1.f / sz;
      const float lx = (w.cx + (r.m[0] * dx + r.m[1] * dy - r.m[2]) * inv * w.kx - 0.5f - half) / f;
      const float ly = (w.cy - (r.m[3] * dx + r.m[4] * dy - r.m[5]) * inv * w.ky - 0.5f - half) / f;
      if (!(lx >= lo_x && lx <= hi_x && ly >= lo_y && ly <= hi_y)) continue;
      const int xi = static_cast<int>(lx), yi = static_cast<int>(ly);
      const float fx = lx - static_cast<float>(xi), fy = ly - static_cast<float>(yi);
      const int xn = std::min(xi + 1, cur.x1), yn = std::min(yi + 1, cur.y1);
      const float* p0 = prev.v.data() + static_cast<std::size_t>(yi) * prev.w;
      const float* p1 = prev.v.data() + static_cast<std::size_t>(yn) * prev.w;
      const float top = p0[xi] + (p0[xn] - p0[xi]) * fx;
      const float bottom = p1[xi] + (p1[xn] - p1[xi]) * fx;
      const float d = row[bx] - (top + (bottom - top) * fy);
      sum += static_cast<double>(d) * d;
      ++used;
    }
  }
  if (used == 0u || used * 2u < total) return std::numeric_limits<double>::infinity();
  return sum / static_cast<double>(used);
}

struct Turn {
  double estimate = 0.0;     // measured from the pictures (radians of yaw)
  double used = 0.0;         // used for this frame pair
  std::uint8_t source = 0u;  // 0 not measured (used 0), 1 the exact pan x k, 2 the usual measured turn, 3 this pair's
  int k = 0;
};

// This frame's turn from the frame before (job.low8 / low16: [0] this frame, [1] the frame before).
inline Turn MeasureTurn(Job& job) {
  Turn turn;
  const Warp& w = job.warp;
  const double requested = static_cast<double>(job.pan_deg) * kRadPerDeg;
  // Screen pixels the picture centre moves per radian of turn (at least a quarter of the horizontal scale).
  const double px = std::max(std::hypot(static_cast<double>(w.kx) * w.axis[1], static_cast<double>(w.ky) * w.axis[0]),
                             0.25 * w.kx);
  // Coarse: 16x16 averages, turns from -3x to +3x the requested pan (0 included), in steps of a quarter of it but no
  // more than 8 screen pixels at the centre.
  const double step = std::min(std::fabs(requested) / 4.0, 8.0 / px);
  if (!(step > 0.0)) return turn;
  const int reach = std::clamp(static_cast<int>(std::ceil(3.0 * std::fabs(requested) / step)), 4, 48);
  double best = 0.0, best_cost = std::numeric_limits<double>::infinity();
  for (int k = -reach; k <= reach; ++k) {
    const double cost = TurnCost(w, job.low16[0], job.low16[1], k * step);
    if (cost < best_cost) {
      best_cost = cost;
      best = k * step;
    }
  }
  if (!std::isfinite(best_cost)) return turn;
  // Refine on 8x8 averages: step towards the lower side while it improves, halve the step when neither side does, until
  // the step is under a quarter of a screen pixel; then fit a parabola through the last three.
  const auto cost8 = [&job, &w](double rad) { return TurnCost(w, job.low8[0], job.low8[1], rad); };
  double theta = best, c0 = cost8(theta), h = step;
  if (!std::isfinite(c0)) return turn;
  for (int i = 0; i < 32; ++i) {
    const double cm = cost8(theta - h), cp = cost8(theta + h);
    if (cm < c0 && cm <= cp) {
      theta -= h;
      c0 = cm;
      continue;
    }
    if (cp < c0) {
      theta += h;
      c0 = cp;
      continue;
    }
    if (h * px <= 0.25) break;
    h *= 0.5;
  }
  double c_est = c0;
  {
    const double cm = cost8(theta - h), cp = cost8(theta + h);
    const double curve = cm - 2.0 * c0 + cp;
    if (std::isfinite(cm) && std::isfinite(cp) && curve > 0.0) {
      const double fitted = theta + std::clamp(0.5 * (cm - cp) / curve, -1.0, 1.0) * h;
      const double c_fit = cost8(fitted);
      if (c_fit <= c0) {
        theta = fitted;
        c_est = c_fit;
      }
    }
  }
  turn.estimate = theta;
  // The camera turns by exactly the requested pan at each camera update, so a frame pair shows a whole number of them
  // (0 when no update came between two presents, 2 when two did). Use that exact turn when the pictures agree.
  const double slack = c_est * 1.05 + 1e-9;
  const auto k = static_cast<int>(std::lround(theta / requested));
  if (std::abs(k) <= 4 && std::fabs(theta - k * requested) <= 0.3 * std::fabs(requested)
      && cost8(k * requested) <= slack) {
    turn.used = k * requested;
    turn.source = 1u;
    turn.k = k;
    return turn;
  }
  // Otherwise the usual measured turn of the earlier odd pairs (steadier than each pair's own), when it fits.
  if (job.estimates.size() >= 3u) {
    std::vector<double> sorted = job.estimates;
    const auto middle = sorted.begin() + static_cast<std::ptrdiff_t>(sorted.size() / 2u);
    std::nth_element(sorted.begin(), middle, sorted.end());
    const double usual = *middle;
    if (std::fabs(theta - usual) <= 0.15 * std::fabs(usual) + 0.25 / px && cost8(usual) <= slack) {
      turn.used = usual;
      turn.source = 2u;
      return turn;
    }
  }
  turn.used = theta;
  turn.source = 3u;
  if (std::fabs(theta) * px > 0.25) job.estimates.push_back(theta);
  return turn;
}

[[nodiscard]] inline std::uint32_t Workers() {
  return std::clamp(std::thread::hardware_concurrency() / 2u, 1u, kMaxWorkers);
}

// fn(first_row, end_row, worker) over [0, rows) on up to `workers` threads (this thread does the first share).
template <typename Fn>
inline void ParallelRows(std::uint32_t rows, std::uint32_t workers, const Fn& fn) {
  workers = std::clamp(workers, 1u, kMaxWorkers);
  const std::uint32_t chunk = (rows + workers - 1u) / workers;
  std::vector<std::thread> threads;
  threads.reserve(workers);
  for (std::uint32_t k = 1u; k < workers; ++k) {
    const std::uint32_t first = std::min(rows, k * chunk), end = std::min(rows, first + chunk);
    if (first >= end) break;
    try {
      threads.emplace_back([&fn, first, end, k] { fn(first, end, k); });
    } catch (...) {
      fn(first, end, k);  // no thread available: do it here
    }
  }
  fn(0u, std::min(rows, chunk), 0u);
  for (auto& t : threads) t.join();
}

inline void CatmullRom(float t, float w[4]) {
  const float t2 = t * t, t3 = t2 * t;
  w[0] = 0.5f * (-t3 + 2.f * t2 - t);
  w[1] = 0.5f * (3.f * t3 - 5.f * t2 + 2.f);
  w[2] = 0.5f * (-3.f * t3 + 4.f * t2 + t);
  w[3] = 0.5f * (t3 - t2);
}

// Brightness at (x, y) (pixel-index coordinates inside the picture), Catmull-Rom: sharper than bilinear, so fine
// texture does not read as change.
[[nodiscard]] inline float SampleSharp(const std::vector<float>& img, std::uint32_t width, const Warp& w, float x,
                                       float y) {
  const int xi = static_cast<int>(x), yi = static_cast<int>(y);
  float wx[4], wy[4];
  CatmullRom(x - static_cast<float>(xi), wx);
  CatmullRom(y - static_cast<float>(yi), wy);
  int cols[4];
  for (int k = 0; k < 4; ++k) cols[k] = std::clamp(xi - 1 + k, w.x0, w.x1);
  float v = 0.f;
  for (int r = 0; r < 4; ++r) {
    const float* row = img.data() + static_cast<std::size_t>(std::clamp(yi - 1 + r, w.y0, w.y1)) * width;
    v += wy[r] * (wx[0] * row[cols[0]] + wx[1] * row[cols[1]] + wx[2] * row[cols[2]] + wx[3] * row[cols[3]]);
  }
  return v;
}

// The flicker pass along the turn: each pixel's previous value is read where that point was in the frame before, and
// its history (change sum, last direction, reversals, frames followed) comes from there too. Pixels whose point was
// outside the frame before start a new history. Black bars outside the picture stay put.
inline void CompensatedPass(Job& job, const std::vector<float>& cur, const std::vector<float>& prev, double rad,
                            FrameStats& stats) {
  const Warp& w = job.warp;
  const Mat3 r = Rotation(w.axis, rad);
  const std::uint32_t width = job.width, height = job.height;
  struct Totals {
    double change = 0.0, raw = 0.0;
    std::uint64_t counted = 0u, none = 0u;
  };
  std::array<Totals, kMaxWorkers> totals = {};
  const float step_x = r.m[0] / w.kx, step_y = r.m[3] / w.kx, step_z = r.m[6] / w.kx;
  const float lo_x = static_cast<float>(w.x0), hi_x = static_cast<float>(w.x1);
  const float lo_y = static_cast<float>(w.y0), hi_y = static_cast<float>(w.y1);
  const auto run = [&](std::uint32_t first, std::uint32_t end, std::uint32_t worker) {
    Totals t;
    for (std::uint32_t y = first; y < end; ++y) {
      const bool row_inside = static_cast<int>(y) >= w.y0 && static_cast<int>(y) <= w.y1;
      const float dy = (w.cy - (static_cast<float>(y) + 0.5f)) / w.ky;
      const float dx0 = (0.5f - w.cx) / w.kx;
      const float base_x = r.m[0] * dx0 + r.m[1] * dy - r.m[2];
      const float base_y = r.m[3] * dx0 + r.m[4] * dy - r.m[5];
      const float base_z = r.m[6] * dx0 + r.m[7] * dy - r.m[8];
      for (std::uint32_t x = 0u; x < width; ++x) {
        const std::size_t i = static_cast<std::size_t>(y) * width + x;
        const float c = cur[i];
        t.raw += std::fabs(c - prev[i]);
        float before = prev[i];
        std::size_t j = i;
        if (row_inside && static_cast<int>(x) >= w.x0 && static_cast<int>(x) <= w.x1) {
          const float fx = static_cast<float>(x);
          const float sz = base_z + fx * step_z;
          bool found = sz < -1e-4f;
          float px = 0.f, py = 0.f;
          if (found) {
            const float inv = -1.f / sz;
            px = w.cx + (base_x + fx * step_x) * inv * w.kx - 0.5f;
            py = w.cy - (base_y + fx * step_y) * inv * w.ky - 0.5f;
            found = px >= lo_x && px <= hi_x && py >= lo_y && py <= hi_y;
          }
          if (!found) {
            job.next_sum[i] = 0.f;
            job.next_sign[i] = 0;
            job.next_flips[i] = 0u;
            job.next_tracked[i] = 0u;
            ++t.none;
            continue;
          }
          before = SampleSharp(prev, width, w, px, py);
          const int sx = std::clamp(static_cast<int>(px + 0.5f), w.x0, w.x1);
          const int sy = std::clamp(static_cast<int>(py + 0.5f), w.y0, w.y1);
          j = static_cast<std::size_t>(sy) * width + static_cast<std::size_t>(sx);
        }
        float sum = job.sum_change[j];
        std::int8_t sign = job.last_sign[j];
        std::uint8_t flips = job.flips[j];
        const std::uint8_t tracked = job.tracked[j];
        const float d = c - before;
        const float ad = std::fabs(d);
        sum += ad;
        if (ad >= kChange) {
          const std::int8_t s = d > 0.f ? 1 : -1;
          if (sign == -s && flips < 255u) ++flips;
          sign = s;
        }
        job.next_sum[i] = sum;
        job.next_sign[i] = sign;
        job.next_flips[i] = flips;
        job.next_tracked[i] = static_cast<std::uint8_t>(tracked < 255u ? tracked + 1u : 255u);
        t.change += ad;
        ++t.counted;
      }
    }
    totals[worker] = t;
  };
  ParallelRows(height, Workers(), run);
  Totals all;
  for (const auto& t : totals) {
    all.change += t.change;
    all.raw += t.raw;
    all.counted += t.counted;
    all.none += t.none;
  }
  std::swap(job.sum_change, job.next_sum);
  std::swap(job.last_sign, job.next_sign);
  std::swap(job.flips, job.next_flips);
  std::swap(job.tracked, job.next_tracked);
  const double picture = static_cast<double>(w.x1 - w.x0 + 1) * static_cast<double>(w.y1 - w.y0 + 1);
  stats.mean_change = all.counted != 0u ? static_cast<float>(all.change / static_cast<double>(all.counted)) : 0.f;
  stats.raw_change = static_cast<float>(all.raw / (static_cast<double>(width) * height));
  stats.no_source = static_cast<float>(static_cast<double>(all.none) / std::max(1.0, picture));
}

// Sets up pan motion compensation when it applies; otherwise says why not.
inline void SetUpMotion(Job& job, const Motion& motion) {
  job.pan_deg = motion.pan_deg;
  job.strafe_m = motion.strafe_m;
  job.frozen = motion.frozen;
  if (!motion.frozen) {
    job.motion_note = motion.pan_deg != 0.f || motion.strafe_m != 0.f
                          ? "not used (the camera is not frozen, so pan / strafe were not applied)"
                          : "not used (camera not frozen)";
    return;
  }
  if (motion.strafe_m != 0.f) {
    job.motion_note =
        "off (strafe: near and far things move by different amounts, which turning the picture back cannot undo; "
        "flicker and sparks are compared at the same screen place, so moving edges count as changing)";
    return;
  }
  if (motion.pan_deg == 0.f) {
    job.motion_note = "not needed (camera still: no pan)";
    return;
  }
  const float tx = std::fabs(ssgi::g_tan_half_fov_x.load(std::memory_order_relaxed));
  const float ty = std::fabs(ssgi::g_tan_half_fov_y.load(std::memory_order_relaxed));
  const std::uint64_t tick = ssgi::g_camera_tick_ms.load(std::memory_order_acquire);
  const std::uint64_t now = ssgi::NowMs();
  const bool fresh = tick != 0u && (now <= tick || now - tick <= ssgi::kCameraMaxAgeMs);
  if (!fresh || !std::isfinite(tx) || !std::isfinite(ty) || tx < 0.05f || tx > 20.f || ty < 0.05f || ty > 20.f) {
    job.motion_note =
        "off (the game's field of view is not known: its camera was not read in the last 2 seconds; flicker is "
        "compared at the same screen place, so most of the screen counts as changing)";
    return;
  }
  Warp& w = job.warp;
  const float sw = static_cast<float>(job.width), sh = static_cast<float>(job.height);
  // The rendered picture: the field of view's shape, centred (black bars when it differs from the screen's).
  const float view_aspect = tx / ty, screen_aspect = sw / sh;
  float pw = sw, ph = sh;
  if (view_aspect > screen_aspect * 1.01f) {
    ph = sw / view_aspect;
  } else if (view_aspect < screen_aspect / 1.01f) {
    pw = sh * view_aspect;
  }
  w.cx = 0.5f * sw;
  w.cy = 0.5f * sh;
  w.kx = 0.5f * pw / tx;
  w.ky = 0.5f * ph / ty;
  const int last_x = static_cast<int>(job.width) - 1, last_y = static_cast<int>(job.height) - 1;
  w.x0 = std::clamp(static_cast<int>(std::ceil(w.cx - 0.5f * pw - 0.5f)), 0, last_x);
  w.x1 = std::clamp(static_cast<int>(std::floor(w.cx + 0.5f * pw - 0.5f)), 0, last_x);
  w.y0 = std::clamp(static_cast<int>(std::ceil(w.cy - 0.5f * ph - 0.5f)), 0, last_y);
  w.y1 = std::clamp(static_cast<int>(std::floor(w.cy + 0.5f * ph - 0.5f)), 0, last_y);
  // The turn axis from the held camera (world Y in camera space); straight up when it was never written.
  bool axis_known = false;
  if (camera_freeze::g_pan_axis_updates.load(std::memory_order_acquire) != 0u) {
    const float ax = camera_freeze::g_pan_axis_x.load(std::memory_order_relaxed);
    const float ay = camera_freeze::g_pan_axis_y.load(std::memory_order_relaxed);
    const float az = camera_freeze::g_pan_axis_z.load(std::memory_order_relaxed);
    const float length = std::sqrt(ax * ax + ay * ay + az * az);
    if (std::isfinite(length) && length > 0.5f) {
      w.axis[0] = ax / length;
      w.axis[1] = ay / length;
      w.axis[2] = az / length;
      axis_known = true;
    }
  }
  const std::size_t pixels = static_cast<std::size_t>(job.width) * job.height;
  job.tracked.assign(pixels, 0u);
  job.next_sum.assign(pixels, 0.f);
  job.next_sign.assign(pixels, 0);
  job.next_flips.assign(pixels, 0u);
  job.next_tracked.assign(pixels, 0u);
  for (int n = 0; n < 2; ++n) {
    SetUpLowRes(job.low8[n], job.width, job.height, 8u, w);
    SetUpLowRes(job.low16[n], job.width, job.height, 16u, w);
  }
  job.compensate = true;
  job.motion_note = std::format(
      "on. The camera only turns, so each frame is compared with the frame before turned back by its measured turn "
      "(turn axis in camera space: x {:.2f} y {:.2f} z {:.2f}{}; picture {}x{} pixels, field of view {:.1f} x {:.1f} "
      "degrees)",
      w.axis[0], w.axis[1], w.axis[2], axis_known ? "" : ", assumed: the camera gave none", w.x1 - w.x0 + 1,
      w.y1 - w.y0 + 1, 2.0 * std::atan(tx) / kRadPerDeg, 2.0 * std::atan(ty) / kRadPerDeg);
}

// ---- sparks / specks ---------------------------------------------------------------------------------------------------
// Where pixel (x, y) of one frame shows in another, `r` = Rotation(axis, yaw of this frame - yaw of the other); the
// same place without compensation or in the black bars. False when it falls outside the picture.
inline bool FollowPixel(const Job& job, const Mat3& r, std::uint32_t x, std::uint32_t y, float* ox, float* oy) {
  const Warp& w = job.warp;
  const int xi = static_cast<int>(x), yi = static_cast<int>(y);
  if (!job.compensate || xi < w.x0 || xi > w.x1 || yi < w.y0 || yi > w.y1) {
    *ox = static_cast<float>(x);
    *oy = static_cast<float>(y);
    return true;
  }
  if (!MapPoint(w, r, static_cast<float>(x), static_cast<float>(y), ox, oy)) return false;
  return *ox >= static_cast<float>(w.x0) - 0.5f && *ox < static_cast<float>(w.x1) + 0.5f
         && *oy >= static_cast<float>(w.y0) - 0.5f && *oy < static_cast<float>(w.y1) + 0.5f;
}

// Whether a spark / speck is still there at (x, y) of another frame: the brightest (specks: darkest) pixel of the 3x3
// around it against half-way between the spark and its surroundings.
[[nodiscard]] inline std::uint8_t SpotStatus(const Job& job, const std::vector<float>& luma, float x, float y,
                                             const SparkCandidate& c) {
  const int w = static_cast<int>(job.width), h = static_cast<int>(job.height);
  const int xi = std::clamp(static_cast<int>(std::lround(x)), 0, w - 1);
  const int yi = std::clamp(static_cast<int>(std::lround(y)), 0, h - 1);
  float v = c.speck ? std::numeric_limits<float>::max() : std::numeric_limits<float>::lowest();
  for (int dy = -1; dy <= 1; ++dy) {
    const float* row = luma.data() + static_cast<std::size_t>(std::clamp(yi + dy, 0, h - 1)) * job.width;
    for (int dx = -1; dx <= 1; ++dx) {
      const float s = row[std::clamp(xi + dx, 0, w - 1)];
      v = c.speck ? std::min(v, s) : std::max(v, s);
    }
  }
  const float mid = 0.5f * (c.value + c.ref);
  if (c.speck) return v > mid ? kSpotGone : kSpotThere;
  return v < mid ? kSpotGone : kSpotThere;
}

// 1 brief (there for 1-2 frames, gone before and after), 2 steady (there for 3+ frames), 0 undecided.
[[nodiscard]] inline int Classify(const SparkCandidate& c) {
  const bool b1_there = c.before1 == kSpotThere, b2_there = c.before2 == kSpotThere;
  const bool a1_there = c.after1 == kSpotThere, a2_there = c.after2 == kSpotThere;
  const bool b1_gone = c.before1 == kSpotGone, b2_gone = c.before2 == kSpotGone;
  const bool a1_gone = c.after1 == kSpotGone, a2_gone = c.after2 == kSpotGone;
  if ((b1_there && a1_there) || (b1_there && b2_there) || (a1_there && a2_there)) return 2;
  if ((b1_gone && a1_gone) || (b1_gone && a1_there && a2_gone) || (b2_gone && b1_there && a1_gone)) return 1;
  return 0;
}

inline void JudgeCandidate(Job& job, const SparkCandidate& c) {
  const int verdict = Classify(c);
  if (verdict == 0) {
    ++(c.speck ? job.undecided_specks : job.undecided_sparks);
    return;
  }
  if (verdict == 1) {
    ++(c.speck ? job.brief_specks : job.brief_sparks);
    if (c.frame < job.stats.size()) {
      auto& s = job.stats[c.frame];
      ++(c.speck ? s.specks : s.sparks);
    }
  } else {
    ++(c.speck ? job.steady_specks : job.steady_sparks);
  }
  if (job.events.size() < kMaxEvents) {
    job.events.push_back(SparkEvent{c.x, c.y, static_cast<std::uint16_t>(c.frame),
                                    static_cast<std::uint8_t>(c.speck ? 1u : 0u),
                                    static_cast<std::uint8_t>(verdict == 1 ? 1u : 0u)});
  }
}

// This frame (`cur`, frame job.frames_done) after the sparks / specks of the 2 frames before it; those of the frame 2
// before are judged now.
inline void FollowSparks(Job& job, const std::vector<float>& cur) {
  const std::uint32_t f = job.frames_done;
  if (job.pending.empty() || f == 0u) return;
  Mat3 back1, back2;  // frame f-1 / f-2 -> this frame
  if (job.compensate) {
    back1 = Rotation(job.warp.axis, job.yaw[f - 1u] - job.yaw[f]);
    if (f >= 2u) back2 = Rotation(job.warp.axis, job.yaw[f - 2u] - job.yaw[f]);
  }
  std::size_t judged = 0u;
  for (auto& c : job.pending) {
    const bool older = c.frame + 2u == f;
    float ox = 0.f, oy = 0.f;
    std::uint8_t status = kSpotUnknown;
    if (FollowPixel(job, older ? back2 : back1, c.x, c.y, &ox, &oy)) status = SpotStatus(job, cur, ox, oy, c);
    if (older) {
      c.after2 = status;
      JudgeCandidate(job, c);
      ++judged;
    } else {
      c.after1 = status;
    }
  }
  // The judged ones (frame f-2) come first in the list.
  job.pending.erase(job.pending.begin(), job.pending.begin() + static_cast<std::ptrdiff_t>(judged));
}

// This frame's sparks / specks (a pixel kSpark brighter / darker than all 8 neighbours), with the same spot in the 2
// frames before it.
inline void FindSparks(Job& job, const std::vector<float>& cur, const std::vector<float>& prev,
                       const std::vector<float>& prev2, FrameStats& stats) {
  const std::uint32_t w = job.width, h = job.height, f = job.frames_done;
  Mat3 to1, to2;  // this frame -> frame f-1 / f-2
  if (job.compensate && f >= 1u) to1 = Rotation(job.warp.axis, job.yaw[f] - job.yaw[f - 1u]);
  if (job.compensate && f >= 2u) to2 = Rotation(job.warp.axis, job.yaw[f] - job.yaw[f - 2u]);
  std::uint32_t kept = 0u;
  const auto add = [&](std::uint32_t x, std::uint32_t y, bool speck, float value, float ref) {
    if (kept >= kMaxCandidates) {
      ++job.unjudged;
      return;
    }
    SparkCandidate c;
    c.value = value;
    c.ref = ref;
    c.frame = f;
    c.x = static_cast<std::uint16_t>(x);
    c.y = static_cast<std::uint16_t>(y);
    c.speck = speck;
    float ox = 0.f, oy = 0.f;
    if (f >= 1u && FollowPixel(job, to1, x, y, &ox, &oy)) c.before1 = SpotStatus(job, prev, ox, oy, c);
    if (f >= 2u && FollowPixel(job, to2, x, y, &ox, &oy)) c.before2 = SpotStatus(job, prev2, ox, oy, c);
    job.pending.push_back(c);
    ++kept;
  };
  for (std::uint32_t y = 1u; y + 1u < h; ++y) {
    const float* up = cur.data() + static_cast<std::size_t>(y - 1u) * w;
    const float* mid = cur.data() + static_cast<std::size_t>(y) * w;
    const float* down = cur.data() + static_cast<std::size_t>(y + 1u) * w;
    for (std::uint32_t x = 1u; x + 1u < w; ++x) {
      const float c = mid[x];
      const float n_max = std::max({up[x - 1u], up[x], up[x + 1u], mid[x - 1u], mid[x + 1u], down[x - 1u], down[x],
                                    down[x + 1u]});
      const float n_min = std::min({up[x - 1u], up[x], up[x + 1u], mid[x - 1u], mid[x + 1u], down[x - 1u], down[x],
                                    down[x + 1u]});
      if (c > n_max + kSpark) {
        ++stats.sparks_all;
        add(x, y, false, c, n_max);
      } else if (c < n_min - kSpark) {
        ++stats.specks_all;
        add(x, y, true, c, n_min);
      }
    }
  }
}

inline bool Start(reshade::api::effect_runtime* runtime, reshade::api::swapchain* swapchain, std::uint32_t frames,
                  const std::string& note, const Motion& motion = {}) {
  if (runtime == nullptr || swapchain == nullptr || g_state.load(std::memory_order_acquire) != 0) return false;
  auto* device = runtime->get_device();
  if (device == nullptr) return false;
  const auto desc = device->get_resource_desc(runtime->get_current_back_buffer());
  const auto format = reshade::api::format_to_default_typed(desc.texture.format);
  const auto space = swapchain->get_color_space();
  auto job = std::make_unique<Job>();
  job->width = desc.texture.width;
  job->height = desc.texture.height;
  job->frames_wanted = std::clamp(frames, kMinFrames, kMaxFrames);
  job->note = note;
  job->region = g_next_region;
  switch (format) {
    case reshade::api::format::r10g10b10a2_unorm:
      job->encoding = space == reshade::api::color_space::hdr10_pq ? Encoding::kPq10 : Encoding::kUnknown;
      job->format_name = "R10G10B10A2 HDR10 (PQ)";
      break;
    case reshade::api::format::b10g10r10a2_unorm:
      job->encoding = space == reshade::api::color_space::hdr10_pq ? Encoding::kBgrPq10 : Encoding::kUnknown;
      job->format_name = "B10G10R10A2 HDR10 (PQ)";
      break;
    case reshade::api::format::r16g16b16a16_float:
      job->encoding = Encoding::kScrgb16;
      job->format_name = "R16G16B16A16 float (scRGB)";
      break;
    case reshade::api::format::r8g8b8a8_unorm:
      job->encoding = Encoding::kSrgb8;
      job->format_name = "R8G8B8A8 (sRGB)";
      break;
    case reshade::api::format::b8g8r8a8_unorm:
      job->encoding = Encoding::kBgr8;
      job->format_name = "B8G8R8A8 (sRGB)";
      break;
    default:
      break;
  }
  if (job->encoding == Encoding::kUnknown || job->width < kCrop || job->height < kCrop) {
    reshade::log::message(reshade::log::level::warning,
                          std::format("Detroit frame capture: this back buffer (format {}, colour space {}) is not "
                                      "supported; nothing captured.",
                                      static_cast<std::uint32_t>(format), static_cast<std::uint32_t>(space))
                              .c_str());
    return false;
  }
  const std::size_t pixels = static_cast<std::size_t>(job->width) * job->height;
  const std::size_t bpp = job->encoding == Encoding::kScrgb16 ? 8u : 4u;
  job->raw.resize(pixels * bpp);
  for (auto& luma : job->luma) luma.assign(pixels, 0.f);
  job->sum_change.assign(pixels, 0.f);
  job->last_sign.assign(pixels, 0);
  job->flips.assign(pixels, 0u);
  for (auto& frame : job->ring) frame.assign(pixels * 3u, 0u);
  SetUpMotion(*job, motion);
  job->settings = SettingsSnapshot();
  job->flash = g_flash_wanted;
  if (job->flash) {
    const std::size_t blocks = static_cast<std::size_t>(job->width / kBlock) * (job->height / kBlock);
    for (auto& b : job->block_luma) b.assign(blocks, 0.f);
  }
  std::time_t now = std::time(nullptr);
  std::tm local = {};
  localtime_s(&local, &now);
  char stamp[32] = {};
  std::strftime(stamp, sizeof(stamp), "%Y%m%d-%H%M%S", &local);
  std::string name = stamp;
  if (!note.empty()) name += "-" + note;
  job->folder = GameFolder() / L"dgi-captures" / name;
  g_job = std::move(job);
  g_state.store(1, std::memory_order_release);
  reshade::log::message(reshade::log::level::info,
                        std::format("Detroit frame capture: started, {} frames of {}x{} {}; motion compensation {}",
                                    g_job->frames_wanted, g_job->width, g_job->height, g_job->format_name,
                                    g_job->motion_note)
                            .c_str());
  return true;
}

// "flash=1": this frame's 32 px block means; with 3 frames in, the blocks of the frame before that went up and came back
// down (or down and back up) are flashes. This frame's strongest is kept when it beats a kept one nearby or the weakest.
inline void FindFlashes(Job& job, const std::vector<float>& cur) {
  const std::uint32_t w = job.width, f = job.frames_done, bw = w / kBlock, bh = job.height / kBlock;
  auto& now = job.block_luma[f % 3u];
  const auto& mid = job.block_luma[(f + 2u) % 3u];     // frame f-1: the flash
  const auto& first = job.block_luma[(f + 1u) % 3u];   // frame f-2
  for (std::uint32_t by = 0u; by < bh; ++by) {
    for (std::uint32_t bx = 0u; bx < bw; ++bx) {
      double sum = 0.0;
      for (std::uint32_t y = by * kBlock; y < (by + 1u) * kBlock; ++y) {
        const float* row = cur.data() + static_cast<std::size_t>(y) * w + bx * kBlock;
        for (std::uint32_t x = 0u; x < kBlock; ++x) sum += row[x];
      }
      now[static_cast<std::size_t>(by) * bw + bx] = static_cast<float>(sum / (kBlock * kBlock));
    }
  }
  job.flash_frames.push_back(0u);
  if (f < 2u) return;
  float best = 0.f;
  std::size_t best_block = 0u;
  std::uint32_t count = 0u;
  for (std::size_t b = 0u; b < now.size(); ++b) {
    const float up = mid[b] - first[b], back = now[b] - mid[b];
    if (up * back >= 0.f) continue;
    const float score = std::min(std::fabs(up), std::fabs(back));
    if (score >= kFlashMin) ++count;
    if (score > best) {
      best = score;
      best_block = b;
    }
  }
  job.flash_blocks += count;
  job.flash_frames[f - 1u] = count;
  if (best < kFlashMin) return;
  const std::uint32_t bx = static_cast<std::uint32_t>(best_block % bw), by = static_cast<std::uint32_t>(best_block / bw);
  // A kept flash within 4 blocks: replace it when weaker, else keep it. Otherwise fill up or replace the weakest.
  std::size_t slot = job.flashes.size();
  for (std::size_t i = 0u; i < job.flashes.size(); ++i) {
    const auto& k = job.flashes[i];
    if (std::abs(static_cast<int>(k.x / kBlock) - static_cast<int>(bx)) <= 4
        && std::abs(static_cast<int>(k.y / kBlock) - static_cast<int>(by)) <= 4) {
      if (k.score >= best) return;
      slot = i;
      break;
    }
  }
  if (slot == job.flashes.size()) {
    if (job.flashes.size() < kFlashSpots) {
      job.flashes.emplace_back();
    } else {
      slot = 0u;
      for (std::size_t i = 1u; i < job.flashes.size(); ++i) {
        if (job.flashes[i].score < job.flashes[slot].score) slot = i;
      }
      if (job.flashes[slot].score >= best) return;
    }
  }
  FlashShot& shot = job.flashes[slot];
  shot.frame = f - 1u;
  shot.x = bx * kBlock;
  shot.y = by * kBlock;
  shot.before = first[best_block];
  shot.at = mid[best_block];
  shot.after = now[best_block];
  shot.score = best;
  // The close-ups: frames f-2, f-1 and f from the ring (this frame's display copy is written in AddFrame's decode).
  const std::uint32_t crop_w = std::min(kFlashCrop, w), crop_h = std::min(kFlashCrop, job.height);
  const std::uint32_t centre_x = shot.x + kBlock / 2u, centre_y = shot.y + kBlock / 2u;
  const std::uint32_t cx = std::min(w - crop_w, centre_x > crop_w / 2u ? centre_x - crop_w / 2u : 0u);
  const std::uint32_t cy = std::min(job.height - crop_h, centre_y > crop_h / 2u ? centre_y - crop_h / 2u : 0u);
  shot.strip_w = crop_w * 3u + 8u;
  shot.strip_h = crop_h;
  shot.strip.assign(static_cast<std::size_t>(shot.strip_w) * shot.strip_h * 3u, 255u);
  for (std::uint32_t k = 0u; k < 3u; ++k) {
    const auto& frame = job.ring[(f + kRing - 2u + k) % kRing];
    const std::uint32_t ox = k * (crop_w + 4u);
    for (std::uint32_t y = 0u; y < crop_h; ++y) {
      std::memcpy(shot.strip.data() + (static_cast<std::size_t>(y) * shot.strip_w + ox) * 3u,
                  frame.data() + (static_cast<std::size_t>(cy + y) * w + cx) * 3u, static_cast<std::size_t>(crop_w) * 3u);
    }
  }
  // The flash block itself boxed in the middle picture (magenta).
  const std::uint32_t x0 = shot.x - cx + crop_w + 4u, y0 = shot.y - cy;
  for (std::uint32_t i = 0u; i < kBlock; ++i) {
    for (const auto [px, py] : {std::pair{x0 + i, y0}, std::pair{x0 + i, y0 + kBlock - 1u}, std::pair{x0, y0 + i},
                                std::pair{x0 + kBlock - 1u, y0 + i}}) {
      if (px >= shot.strip_w || py >= shot.strip_h) continue;
      std::uint8_t* p = shot.strip.data() + (static_cast<std::size_t>(py) * shot.strip_w + px) * 3u;
      p[0] = 255u;
      p[1] = 0u;
      p[2] = 255u;
    }
  }
}

// One captured frame: decode, compare with the last one (along the turn when compensating), judge the sparks / specks
// of the frames before, find this frame's, keep it in the ring.
inline void AddFrame(Job& job) {
  const auto started = std::chrono::steady_clock::now();
  const std::uint32_t w = job.width, h = job.height, f = job.frames_done;
  const std::size_t pixels = static_cast<std::size_t>(w) * h;
  auto& cur = job.luma[f % 3u];
  const auto& prev = job.luma[(f + 2u) % 3u];   // frame f-1
  const auto& prev2 = job.luma[(f + 1u) % 3u];  // frame f-2
  auto& display = job.ring[job.frames_done % kRing];
  // Pictures are only made of the last kRing frames.
  const bool keep = job.flash || job.frames_done + kRing >= job.frames_wanted;
  double luma_sum = 0.0, change_sum = 0.0;
  for (std::size_t i = 0; i < pixels; ++i) {
    float rgb[3];
    DecodePixel(job, i, &cur[i], rgb);
    if (keep) {
      display[i * 3u] = ToDisplay(rgb[0]);
      display[i * 3u + 1u] = ToDisplay(rgb[1]);
      display[i * 3u + 2u] = ToDisplay(rgb[2]);
    }
    luma_sum += cur[i];
  }
  FrameStats stats = {};
  double turn = 0.0;  // radians of yaw from the frame before
  if (job.compensate) {
    const auto compensation_started = std::chrono::steady_clock::now();
    BuildLowRes(cur, w, job.low8[0], job.low16[0]);
    if (f > 0u) {
      const Turn measured = MeasureTurn(job);
      turn = measured.used;
      stats.turn_deg = static_cast<float>(measured.used / kRadPerDeg);
      stats.turn_est_deg = static_cast<float>(measured.estimate / kRadPerDeg);
      stats.turn_source = measured.source;
      stats.turn_k = static_cast<std::int8_t>(measured.k);
      CompensatedPass(job, cur, prev, turn, stats);
    }
    std::swap(job.low8[0], job.low8[1]);
    std::swap(job.low16[0], job.low16[1]);
    job.compensation_ms +=
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - compensation_started).count();
  } else if (f > 0u) {
    for (std::size_t i = 0; i < pixels; ++i) {
      const float d = cur[i] - prev[i];
      const float ad = std::fabs(d);
      job.sum_change[i] += ad;
      change_sum += ad;
      if (ad >= kChange) {
        const std::int8_t sign = d > 0.f ? 1 : -1;
        if (job.last_sign[i] == -sign && job.flips[i] < 255u) ++job.flips[i];
        job.last_sign[i] = sign;
      }
    }
    stats.mean_change = static_cast<float>(change_sum / static_cast<double>(pixels));
    stats.raw_change = stats.mean_change;
  }
  job.yaw.push_back(f > 0u ? job.yaw[f - 1u] + turn : 0.0);
  if (job.flash) FindFlashes(job, cur);
  FollowSparks(job, cur);
  FindSparks(job, cur, prev, prev2, stats);
  stats.mean_luma = static_cast<float>(luma_sum / static_cast<double>(pixels));
  job.stats.push_back(stats);
  ++job.frames_done;
  job.analysis_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
}

struct Spot {
  std::uint32_t x = 0u, y = 0u;  // top-left of the block, screen pixels
  double score = 0.0;
};

[[nodiscard]] inline std::vector<Spot> PickSpots(const std::vector<double>& blocks, std::uint32_t bw, std::uint32_t bh,
                                                 std::uint32_t count) {
  std::vector<std::uint32_t> order(blocks.size());
  for (std::uint32_t i = 0u; i < order.size(); ++i) order[i] = i;
  std::sort(order.begin(), order.end(), [&blocks](std::uint32_t a, std::uint32_t b) { return blocks[a] > blocks[b]; });
  std::vector<Spot> spots;
  for (std::uint32_t i : order) {
    if (spots.size() >= count || blocks[i] <= 0.0) break;
    const std::uint32_t bx = i % bw, by = i / bw;
    bool close_by = false;  // ("near" is a Windows macro)
    for (const auto& s : spots) {
      const int dx = static_cast<int>(s.x / kBlock) - static_cast<int>(bx);
      const int dy = static_cast<int>(s.y / kBlock) - static_cast<int>(by);
      close_by |= std::abs(dx) <= 4 && std::abs(dy) <= 4;
    }
    if (!close_by) spots.push_back({bx * kBlock, by * kBlock, blocks[i]});
  }
  (void)bh;
  return spots;
}

// The last kRing frames' crop around a spot, x2, oldest left.
inline bool WriteStrip(const Job& job, const Spot& spot, const std::filesystem::path& path) {
  const std::uint32_t frames = std::min(kRing, job.frames_done);
  const std::uint32_t cx = std::min(job.width - kCrop, spot.x + kBlock / 2u > kCrop / 2u ? spot.x + kBlock / 2u - kCrop / 2u : 0u);
  const std::uint32_t cy = std::min(job.height - kCrop, spot.y + kBlock / 2u > kCrop / 2u ? spot.y + kBlock / 2u - kCrop / 2u : 0u);
  const std::uint32_t out_w = frames * kCrop * 2u + (frames - 1u) * 4u, out_h = kCrop * 2u;
  std::vector<std::uint8_t> out(static_cast<std::size_t>(out_w) * out_h * 3u, 255u);
  for (std::uint32_t f = 0u; f < frames; ++f) {
    const auto& frame = job.ring[(job.frames_done - frames + f) % kRing];
    const std::uint32_t ox = f * (kCrop * 2u + 4u);
    for (std::uint32_t y = 0u; y < out_h; ++y) {
      for (std::uint32_t x = 0u; x < kCrop * 2u; ++x) {
        const std::size_t src = (static_cast<std::size_t>(cy + y / 2u) * job.width + cx + x / 2u) * 3u;
        const std::size_t dst = (static_cast<std::size_t>(y) * out_w + ox + x) * 3u;
        std::memcpy(out.data() + dst, frame.data() + src, 3u);
      }
    }
  }
  return WritePng(path, out_w, out_h, out);
}

inline void Finish(std::unique_ptr<Job> job) {
  const std::uint32_t w = job->width, h = job->height, half_w = w / 2u, half_h = h / 2u;
  const std::size_t pixels = static_cast<std::size_t>(w) * h;
  std::error_code error;
  std::filesystem::create_directories(job->folder, error);
  const auto& last = job->ring[(job->frames_done - 1u) % kRing];
  const float pairs = static_cast<float>(std::max(1u, job->frames_done - 1u));
  const float turns = static_cast<float>(std::max(1u, job->frames_done - 2u));

  // Flicker per pixel: reversal rate x (average change, saturating at 4x the threshold). With pan motion compensation
  // each pixel's history covers the frames it was followed for; only those followed long enough are judged.
  std::vector<float> flicker(pixels, 0.f);
  std::size_t flicker_pixels = 0u, moving_pixels = 0u, judged_pixels = pixels;
  double rate_sum = 0.0;
  std::uint32_t min_track = 0u;
  if (job->compensate) {
    // A quarter of the capture, at least 6 and at most 16 frame pairs (a fast pan carries points off the screen).
    min_track = std::clamp((job->frames_done - 1u) / 4u, 6u, 16u);
    judged_pixels = 0u;
    for (std::size_t i = 0; i < pixels; ++i) {
      const std::uint32_t tracked = job->tracked[i];
      if (tracked < min_track) continue;
      ++judged_pixels;
      const float change = job->sum_change[i] / static_cast<float>(tracked);
      if (change < kChange) continue;
      ++moving_pixels;
      const float rate = job->flips[i] / static_cast<float>(tracked - 1u);
      rate_sum += rate;
      flicker[i] = rate * Clamp01(change / (4.f * kChange));
      if (rate >= 0.3f) ++flicker_pixels;
    }
  } else {
    for (std::size_t i = 0; i < pixels; ++i) {
      const float change = job->sum_change[i] / pairs;
      if (change < kChange) continue;
      ++moving_pixels;
      const float rate = job->flips[i] / turns;
      rate_sum += rate;
      flicker[i] = rate * Clamp01(change / (4.f * kChange));
      if (rate >= 0.3f) ++flicker_pixels;
    }
  }

  // Sparks / specks still waiting for later frames are judged with what is known; then all of them are placed on the
  // last frame (followed with the camera's turn when compensating).
  for (const auto& c : job->pending) JudgeCandidate(*job, c);
  job->pending.clear();
  std::vector<std::uint8_t> brief_spark_hits(pixels, 0u), brief_speck_hits(pixels, 0u), steady_hits(pixels, 0u);
  {
    const std::uint32_t last_frame = job->frames_done - 1u;
    std::vector<Mat3> to_last(job->compensate ? job->frames_done : 0u);
    for (std::uint32_t g = 0u; g < to_last.size(); ++g) {
      to_last[g] = Rotation(job->warp.axis, job->yaw[g] - job->yaw[last_frame]);
    }
    const Mat3 same{};
    for (const auto& e : job->events) {
      float ox = 0.f, oy = 0.f;
      if (!FollowPixel(*job, job->compensate ? to_last[e.frame] : same, e.x, e.y, &ox, &oy)) continue;
      const std::size_t i = static_cast<std::size_t>(std::clamp(static_cast<int>(std::lround(oy)), 0, static_cast<int>(h) - 1)) * w
                            + static_cast<std::size_t>(std::clamp(static_cast<int>(std::lround(ox)), 0, static_cast<int>(w) - 1));
      auto& hits = e.brief == 0u ? steady_hits : (e.speck != 0u ? brief_speck_hits : brief_spark_hits);
      if (hits[i] < 255u) ++hits[i];
    }
  }
  const std::uint32_t bw = w / kBlock, bh = h / kBlock;
  std::vector<double> flicker_blocks(static_cast<std::size_t>(bw) * bh, 0.0), spark_blocks(flicker_blocks.size(), 0.0);
  for (std::uint32_t y = 0u; y < bh * kBlock; ++y) {
    for (std::uint32_t x = 0u; x < bw * kBlock; ++x) {
      const std::size_t i = static_cast<std::size_t>(y) * w + x;
      const std::size_t b = static_cast<std::size_t>(y / kBlock) * bw + x / kBlock;
      flicker_blocks[b] += flicker[i];
      spark_blocks[b] += brief_spark_hits[i] + brief_speck_hits[i];
    }
  }
  const auto hot = PickSpots(flicker_blocks, bw, bh, kHotspots);
  const auto sparks = PickSpots(spark_blocks, bw, bh, kSparkSpots);

  // frame.png and problems.png at half size.
  std::vector<std::uint8_t> frame_half(static_cast<std::size_t>(half_w) * half_h * 3u);
  std::vector<std::uint8_t> problems(frame_half.size());
  for (std::uint32_t y = 0u; y < half_h; ++y) {
    for (std::uint32_t x = 0u; x < half_w; ++x) {
      float f = 0.f;
      int spark = 0, speck = 0, steady = 0;
      std::uint32_t sum[3] = {};
      for (std::uint32_t dy = 0u; dy < 2u; ++dy) {
        for (std::uint32_t dx = 0u; dx < 2u; ++dx) {
          const std::size_t i = static_cast<std::size_t>(y * 2u + dy) * w + x * 2u + dx;
          for (int c = 0; c < 3; ++c) sum[c] += last[i * 3u + c];
          f = std::max(f, flicker[i]);
          spark += brief_spark_hits[i];
          speck += brief_speck_hits[i];
          steady += steady_hits[i];
        }
      }
      const std::size_t o = (static_cast<std::size_t>(y) * half_w + x) * 3u;
      for (int c = 0; c < 3; ++c) frame_half[o + c] = static_cast<std::uint8_t>(sum[c] / 4u);
      const float gray = (0.2126f * sum[0] + 0.7152f * sum[1] + 0.0722f * sum[2]) / 4.f * 0.35f;
      float r = gray, g = gray, b = gray;
      r = std::max(r, 255.f * Clamp01(f * 1.6f));
      if (steady > 0) { r = 150.f; g = 90.f; b = 0.f; }
      if (spark > 0) { r = 255.f; g = 230.f; b = 0.f; }
      if (speck > 0) { r = 0.f; g = 230.f; b = 255.f; }
      problems[o] = static_cast<std::uint8_t>(r);
      problems[o + 1u] = static_cast<std::uint8_t>(g);
      problems[o + 2u] = static_cast<std::uint8_t>(b);
    }
  }
  const auto box = [&problems, half_w, half_h](const Spot& s, std::uint8_t r, std::uint8_t g, std::uint8_t b) {
    const std::uint32_t x0 = s.x / 2u, y0 = s.y / 2u, x1 = std::min(half_w - 1u, x0 + kBlock / 2u + 6u);
    const std::uint32_t y1 = std::min(half_h - 1u, y0 + kBlock / 2u + 6u);
    const auto put = [&](std::uint32_t x, std::uint32_t y) {
      const std::size_t o = (static_cast<std::size_t>(y) * half_w + x) * 3u;
      problems[o] = r;
      problems[o + 1u] = g;
      problems[o + 2u] = b;
    };
    for (std::uint32_t x = x0 > 3u ? x0 - 3u : 0u; x <= x1; ++x) {
      put(x, y0 > 3u ? y0 - 3u : 0u);
      put(x, y1);
    }
    for (std::uint32_t y = y0 > 3u ? y0 - 3u : 0u; y <= y1; ++y) {
      put(x0 > 3u ? x0 - 3u : 0u, y);
      put(x1, y);
    }
  };
  for (const auto& s : hot) box(s, 255u, 255u, 255u);
  for (const auto& s : sparks) box(s, 255u, 0u, 255u);
  bool ok = WritePng(job->folder / L"frame.png", half_w, half_h, frame_half);
  ok &= WritePng(job->folder / L"problems.png", half_w, half_h, problems);
  // Dec 5 2026 (RT GI grain): the last frame at full size too; half size averages away one-pixel grain.
  ok &= WritePng(job->folder / L"frame-full.png", w, h, last);
  for (std::size_t i = 0; i < hot.size(); ++i) {
    ok &= WriteStrip(*job, hot[i], job->folder / std::format(L"hot-{:02}.png", i + 1u));
  }
  for (std::size_t i = 0; i < sparks.size(); ++i) {
    ok &= WriteStrip(*job, sparks[i], job->folder / std::format(L"spark-{:02}.png", i + 1u));
  }
  std::sort(job->flashes.begin(), job->flashes.end(),
            [](const FlashShot& a, const FlashShot& b) { return a.score > b.score; });
  for (std::size_t i = 0; i < job->flashes.size(); ++i) {
    const auto& shot = job->flashes[i];
    ok &= WritePng(job->folder / std::format(L"flash-{:02}.png", i + 1u), shot.strip_w, shot.strip_h, shot.strip);
  }

  // report.txt
  std::string text;
  text += std::format("DGI frame capture {}\n", job->folder.filename().string());
  text += std::format("{} consecutive frames, {}x{}, {} (real frames only: frame generation's are not seen)\n",
                      job->frames_done, w, h, job->format_name);
  text += std::format("Camera: {}\n", job->camera_note);
  text += std::format("Motion compensation: {}\n", job->motion_note);
  if (job->compensate) {
    std::vector<float> measured;
    std::array<std::uint32_t, 9> by_k = {};
    std::uint32_t usual = 0u, own = 0u, failed = 0u, exact = 0u;
    double leftover = 0.0, raw = 0.0, none = 0.0;
    for (std::size_t i = 1; i < job->stats.size(); ++i) {
      const auto& s = job->stats[i];
      leftover += s.mean_change;
      raw += s.raw_change;
      none += s.no_source;
      if (s.turn_source == 0u) {
        ++failed;
        continue;
      }
      measured.push_back(s.turn_est_deg);
      if (s.turn_source == 1u) {
        ++exact;
        ++by_k[static_cast<std::size_t>(std::clamp(static_cast<int>(s.turn_k), -4, 4) + 4)];
      } else if (s.turn_source == 2u) {
        ++usual;
      } else {
        ++own;
      }
    }
    const double frame_pairs = static_cast<double>(std::max<std::size_t>(1u, job->stats.size() - 1u));
    if (!measured.empty()) {
      std::vector<float> sorted = measured;
      std::sort(sorted.begin(), sorted.end());
      text += std::format("  Turn per captured frame, measured from the pictures: median {:+.4f} degrees (requested "
                          "{:+.4f} per camera update), from {:+.4f} to {:+.4f}\n",
                          sorted[sorted.size() / 2u], job->pan_deg, sorted.front(), sorted.back());
    }
    std::string k_list;
    for (int k = -4; k <= 4; ++k) {
      const std::uint32_t n = by_k[static_cast<std::size_t>(k + 4)];
      if (n != 0u) k_list += std::format("{}x{}: {}", k_list.empty() ? "" : ", ", k, n);
    }
    text += std::format("  Turn used: the exact pan x a whole number of camera updates on {} of {} frame pairs ({}); "
                        "the usual measured turn on {}; that pair's own measurement on {}; none (could not measure) on "
                        "{}\n",
                        exact, job->stats.size() - 1u, k_list.empty() ? "none" : k_list, usual, own, failed);
    text += std::format("  Leftover difference after turning back: {:.5f} on average (without compensation: {:.5f}); a "
                        "good fit is close to a still camera's\n",
                        leftover / frame_pairs, raw / frame_pairs);
    text += std::format("  No source in the frame before (came in at the screen edge): {:.2f} % of the picture per "
                        "frame; judged: pixels followed for at least {} frames, {:.1f} % of the screen\n",
                        100.0 * none / frame_pairs, min_track + 1u,
                        100.0 * static_cast<double>(judged_pixels) / static_cast<double>(pixels));
  }
  text += "\n";
  const char* const share_of = job->compensate ? "of the judged pixels" : "of the screen";
  const double judged = static_cast<double>(std::max<std::size_t>(1u, judged_pixels));
  const double moving_share = 100.0 * static_cast<double>(moving_pixels) / judged;
  text += std::format("Changing pixels (average change >= {:.3f}{}): {:.2f} % {}\n", kChange,
                      job->compensate ? " along the motion" : "", moving_share, share_of);
  text += std::format("Flickering pixels (direction reversed on >= 30 % of frames): {:.3f} % {}\n",
                      100.0 * static_cast<double>(flicker_pixels) / judged, share_of);
  text += std::format("Average reversal rate of the changing pixels: {:.3f} (steady motion ~0, random flicker ~0.5+)\n",
                      moving_pixels != 0u ? rate_sum / static_cast<double>(moving_pixels) : 0.0);
  // Dec 9 2026 evening: "region=x,y,w,h" (screen pixels) measures one area on its own (e.g. hair seen through glass).
  // Dec 11 2026: with pan compensation too (the region is in the last frame's pixels; only pixels followed for at least
  // min_track frames count, as for the whole screen).
  if (job->region[2] > 0u && job->region[3] > 0u) {
    const std::uint32_t x0 = std::min(job->region[0], w - 1u), y0 = std::min(job->region[1], h - 1u);
    const std::uint32_t x1 = std::min(w, x0 + job->region[2]), y1 = std::min(h, y0 + job->region[3]);
    double change_sum = 0.0;
    std::size_t region_pixels = 0u, region_moving = 0u, region_flicker = 0u, region_specks = 0u, region_sparks = 0u;
    for (std::uint32_t y = y0; y < y1; ++y) {
      for (std::uint32_t x = x0; x < x1; ++x) {
        const std::size_t i = static_cast<std::size_t>(y) * w + x;
        const std::uint32_t tracked = job->compensate ? job->tracked[i] : 0u;
        if (job->compensate && tracked < min_track) continue;
        const float change = job->compensate ? job->sum_change[i] / static_cast<float>(tracked) : job->sum_change[i] / pairs;
        change_sum += change;
        ++region_pixels;
        region_specks += brief_speck_hits[i];
        region_sparks += brief_spark_hits[i];
        if (change < kChange) continue;
        ++region_moving;
        const float rate = job->compensate ? job->flips[i] / static_cast<float>(tracked - 1u) : job->flips[i] / turns;
        if (rate >= 0.3f) ++region_flicker;
      }
    }
    const double n = static_cast<double>(std::max<std::size_t>(1u, region_pixels));
    text += std::format("Region x {} y {} w {} h {}: average change per frame {:.5f}; changing pixels {:.2f} %; flickering "
                        "pixels {:.3f} %; brief dark specks {}, brief sparks {}\n",
                        x0, y0, x1 - x0, y1 - y0, change_sum / n, 100.0 * region_moving / n,
                        100.0 * region_flicker / n, region_specks, region_sparks);
  }
  text += std::format("Sparks (a pixel {:.2f} brighter than all 8 neighbours): {} brief (1-2 frames: the problem), {} "
                      "steady (3+ frames: stars, lamps, neon; not a problem), {} undecided (first / last frames, "
                      "screen edge)\n",
                      kSpark, job->brief_sparks, job->steady_sparks, job->undecided_sparks);
  text += std::format("Black specks (a pixel {:.2f} darker than all 8 neighbours): {} brief, {} steady, {} undecided\n",
                      kSpark, job->brief_specks, job->steady_specks, job->undecided_specks);
  const bool still = job->frozen && job->pan_deg == 0.f && job->strafe_m == 0.f;
  text += std::format("  Brief = the same spot{} is clearly darker (specks: brighter) in the frames around it, within 2 "
                      "frames.\n",
                      job->compensate ? " (followed with the camera's turn)"
                      : still        ? ""
                                     : " (at the same screen place: the camera moved, so moving lights can count as "
                                       "brief)");
  if (job->unjudged != 0u) {
    text += std::format("  Not judged: {} (more than {} in one frame)\n", job->unjudged, kMaxCandidates);
  }
  {
    const double frames = static_cast<double>(std::max(1u, job->frames_done));
    text += std::format("Analysis time per captured frame: {:.1f} ms on average{}\n", job->analysis_ms / frames,
                        job->compensate ? std::format(" (motion compensation {:.1f} ms of it)", job->compensation_ms / frames)
                                        : std::string());
  }
  text += "\n";
  text += "Worst flicker areas (white boxes in problems.png; hot-NN.png = last 4 frames, oldest left; x, y = screen "
          "pixels of the 32 px block):\n";
  for (std::size_t i = 0; i < hot.size(); ++i) {
    text += std::format("  hot-{:02}: x {} y {}  score {:.1f}\n", i + 1u, hot[i].x, hot[i].y, hot[i].score);
  }
  text += std::format("Most brief sparks / specks (magenta boxes; spark-NN.png; in problems.png brief sparks are "
                      "yellow, brief specks cyan, steady ones dim orange{}):\n",
                      job->compensate ? "; all placed on the last frame" : "");
  for (std::size_t i = 0; i < sparks.size(); ++i) {
    text += std::format("  spark-{:02}: x {} y {}  hits {:.0f}\n", i + 1u, sparks[i].x, sparks[i].y, sparks[i].score);
  }
  if (job->flash) {
    text += std::format("\nOne-frame flashes (flash=1): 32 px blocks that went brighter or darker for one frame and came "
                        "back by {:.2f} or more: {} in all\n",
                        kFlashMin, job->flash_blocks);
    text += "  Strongest (flash-NN.png: the frame before, the flash, the frame after, the block boxed in magenta; x, y = "
            "screen pixels of the block; block brightness before -> flash -> after):\n";
    for (std::size_t i = 0; i < job->flashes.size(); ++i) {
      const auto& shot = job->flashes[i];
      text += std::format("  flash-{:02}: frame {:3}  x {:4} y {:4}  {:.4f} -> {:.4f} -> {:.4f} ({:+.0f} %)\n", i + 1u,
                          shot.frame, shot.x, shot.y, shot.before, shot.at, shot.after,
                          shot.before > 1.0e-4f ? 100.0 * (shot.at - shot.before) / shot.before : 0.0);
    }
    text += "  Blocks flashing per frame:";
    for (std::size_t i = 0; i < job->flash_frames.size(); ++i) {
      text += std::format("{}{}", i % 30u == 0u ? "\n   " : " ", job->flash_frames[i]);
    }
    text += "\n";
  }
  text += "\nPer frame: mean brightness, mean change from the frame before (a jump = a pop or flash), brief sparks, "
          "brief specks";
  text += job->compensate ? ", turn from the frame before in degrees (no mark = the exact pan; ~ = the usual measured "
                            "turn; * = this pair's measurement; ! = not measured), change without compensation\n"
                          : "\n";
  float change_mean = 0.f;
  for (std::size_t i = 1; i < job->stats.size(); ++i) change_mean += job->stats[i].mean_change;
  change_mean /= static_cast<float>(std::max<std::size_t>(1u, job->stats.size() - 1u));
  for (std::size_t i = 0; i < job->stats.size(); ++i) {
    const auto& s = job->stats[i];
    const bool jump = i > 0u && s.mean_change > 3.f * change_mean && s.mean_change > 0.01f;
    std::string motion;
    if (job->compensate) {
      static constexpr const char* kMarks[] = {"!", " ", "~", "*"};
      motion = i == 0u ? std::string("        --          --")
                       : std::format("  {:+8.4f}{}  {:.5f}", s.turn_deg, kMarks[std::min<std::size_t>(s.turn_source, 3u)],
                                     s.raw_change);
    }
    text += std::format("  {:3}: {:.4f}  {:.5f}  {:6}  {:6}{}{}\n", i, s.mean_luma, s.mean_change, s.sparks, s.specks,
                        motion, jump ? "  <-- jump" : "");
  }
  text += "\nSettings ([renodx-preset1]):\n" + job->settings;
  {
    const HANDLE handle = CreateFileW((job->folder / L"report.txt").c_str(), GENERIC_WRITE, 0u, nullptr, CREATE_ALWAYS,
                                      FILE_ATTRIBUTE_NORMAL, nullptr);
    if (handle != INVALID_HANDLE_VALUE) {
      DWORD written = 0u;
      ok &= WriteFile(handle, text.data(), static_cast<DWORD>(text.size()), &written, nullptr) != FALSE;
      CloseHandle(handle);
    } else {
      ok = false;
    }
  }
  reshade::log::message(ok ? reshade::log::level::info : reshade::log::level::warning,
                        std::format("Detroit frame capture: {} {} (flickering {:.3f} % {}, brief sparks {}, brief specks "
                                    "{}, steady sparks {})",
                                    ok ? "saved to" : "could not write everything to", job->folder.string(),
                                    100.0 * static_cast<double>(flicker_pixels) / judged, share_of, job->brief_sparks,
                                    job->brief_specks, job->steady_sparks)
                            .c_str());
}

// From the add-on's present event (the render thread), every frame.
inline void OnPresent(reshade::api::effect_runtime* runtime, reshade::api::swapchain* swapchain) {
  if (runtime == nullptr || swapchain == nullptr) return;
  const int state = g_state.load(std::memory_order_acquire);
  if (state == 0) {
    // Triggers: the request file (checked about twice a second) or the key (while the game has focus).
    static std::uint32_t poll = 0u;
    static bool key_down = false;
    bool start = false;
    std::uint32_t frames = g_frames.load(std::memory_order_relaxed);
    std::string note;
    bool no_freeze = false;
    int camera_slot = 0;  // "camera=N": freeze at saved camera position N (camera_freeze.hpp)
    float pan = 0.f;      // "pan=D": while recording, turn the frozen camera D degrees per frame
    float strafe = 0.f;   // "strafe=M": while recording, move the frozen camera M metres sideways per frame
    if (++poll % 15u == 0u) {
      const auto request = GameFolder() / L"dgi-capture-request.txt";
      if (GetFileAttributesW(request.c_str()) != INVALID_FILE_ATTRIBUTES) {
        std::string body;
        const HANDLE handle = CreateFileW(request.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr,
                                          OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (handle != INVALID_HANDLE_VALUE) {
          char buffer[512] = {};
          DWORD read = 0u;
          if (ReadFile(handle, buffer, sizeof(buffer) - 1u, &read, nullptr) != FALSE) body.assign(buffer, read);
          CloseHandle(handle);
        }
        DeleteFileW(request.c_str());
        no_freeze = body.find("freeze=0") != std::string::npos;
        if (const auto at = body.find("pan="); at != std::string::npos) {
          pan = std::clamp(std::strtof(body.c_str() + at + 4u, nullptr), -2.f, 2.f);
          if (!std::isfinite(pan)) pan = 0.f;
        }
        if (const auto at = body.find("strafe="); at != std::string::npos) {
          strafe = std::clamp(std::strtof(body.c_str() + at + 7u, nullptr), -0.5f, 0.5f);
          if (!std::isfinite(strafe)) strafe = 0.f;
        }
        if (const auto at = body.find("camera="); at != std::string::npos) {
          camera_slot = std::clamp(static_cast<int>(std::strtol(body.c_str() + at + 7u, nullptr, 10)), 0, 3);
        }
        g_cut_slot = 0;
        g_cut_at = 10u;
        g_save_cam = 0;
        g_flash_wanted = body.find("flash=1") != std::string::npos;
        g_next_region = {};
        if (const auto at = body.find("region="); at != std::string::npos) {
          unsigned rx = 0u, ry = 0u, rw = 0u, rh = 0u;
          if (std::sscanf(body.c_str() + at + 7u, "%u,%u,%u,%u", &rx, &ry, &rw, &rh) == 4) g_next_region = {rx, ry, rw, rh};
        }
        if (const auto at = body.find("savecam="); at != std::string::npos) {
          g_save_cam = std::clamp(static_cast<int>(std::strtol(body.c_str() + at + 8u, nullptr, 10)), 0, 3);
        }
        if (const auto at = body.find("cutto="); at != std::string::npos) {
          g_cut_slot = std::clamp(static_cast<int>(std::strtol(body.c_str() + at + 6u, nullptr, 10)), 0, 3);
        }
        if (const auto at = body.find("cutat="); at != std::string::npos) {
          g_cut_at = static_cast<std::uint32_t>(std::clamp(std::strtol(body.c_str() + at + 6u, nullptr, 10), 1l, 250l));
        }
        if (const auto at = body.find("frames="); at != std::string::npos) {
          frames = static_cast<std::uint32_t>(std::strtoul(body.c_str() + at + 7u, nullptr, 10));
        }
        if (const auto at = body.find("note="); at != std::string::npos) {
          for (std::size_t i = at + 5u; i < body.size() && note.size() < 40u; ++i) {
            const char c = body[i];
            if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' || c == '_') {
              note.push_back(c);
            } else {
              break;
            }
          }
        }
        start = true;
      }
    }
    if (const int key = g_hotkey.load(std::memory_order_relaxed); key != 0) {
      const bool down = (GetAsyncKeyState(key) & 0x8000) != 0
                        && GetForegroundWindow() == static_cast<HWND>(runtime->get_hwnd());
      if (down && !key_down) start = true;
      key_down = down;
    }
    if (start) {
      const bool freeze = camera_freeze::g_installed.load(std::memory_order_acquire) && !no_freeze;
      if (freeze && camera_slot != 0) camera_freeze::g_goto_slot.store(camera_slot, std::memory_order_release);
      if (freeze && (camera_slot != 0 || !camera_freeze::g_key_freeze.load(std::memory_order_acquire))) {
        // Freeze first (at the saved position, if asked) and let the upscaler settle on the still view.
        camera_freeze::g_capture_freeze.store(true, std::memory_order_release);
        g_froze_for_capture = true;
        g_settle_left = kSettleFrames;
        g_pending_frames = frames;
        g_pending_note = note;
        g_pending_pan = pan;
        g_pending_strafe = strafe;
        g_state.store(3, std::memory_order_release);
        reshade::log::message(reshade::log::level::info,
                              "Detroit frame capture: freezing the camera, recording in 40 frames");
      } else {
        g_froze_for_capture = false;
        // Already frozen by the Camera Freeze key: record at once (the pan / strafe start with the recording).
        const bool held = freeze && camera_freeze::g_frozen.load(std::memory_order_relaxed) != 0u;
        if (Start(runtime, swapchain, frames, note, Motion{pan, strafe, held}) && g_job != nullptr && freeze) {
          g_job->camera_note = std::format(
              "frozen (Camera Freeze key), pan {:.3f} degrees per frame, strafe {:.3f} metres per frame", pan, strafe);
          camera_freeze::g_pan_per_frame.store(pan, std::memory_order_release);
          camera_freeze::g_strafe_per_frame.store(strafe, std::memory_order_release);
          SaveCameraIfAsked();
        }
      }
    }
    return;
  }
  if (state == 3) {
    if (g_settle_left > 0u) {
      --g_settle_left;
      return;
    }
    g_state.store(0, std::memory_order_release);
    const bool held = camera_freeze::g_frozen.load(std::memory_order_relaxed) != 0u;
    if (Start(runtime, swapchain, g_pending_frames, g_pending_note, Motion{g_pending_pan, g_pending_strafe, held})
        && g_job != nullptr) {
      g_job->camera_note = std::format(
          "frozen for this capture ({} camera director(s) held, {} frames to settle), game time {}, pan {:.3f} "
          "degrees per frame, strafe {:.3f} metres per frame",
          camera_freeze::g_frozen.load(std::memory_order_relaxed), kSettleFrames,
          camera_freeze::g_time_paused.load(std::memory_order_relaxed) != 0 ? "paused" : "running", g_pending_pan,
          g_pending_strafe);
      camera_freeze::g_pan_per_frame.store(g_pending_pan, std::memory_order_release);
      camera_freeze::g_strafe_per_frame.store(g_pending_strafe, std::memory_order_release);
      SaveCameraIfAsked();
    } else {
      camera_freeze::g_capture_freeze.store(false, std::memory_order_release);
      g_froze_for_capture = false;
    }
    return;
  }
  if (state != 1 || g_job == nullptr) return;
  auto& job = *g_job;
  if (!runtime->capture_screenshot(job.raw.data())) {
    reshade::log::message(reshade::log::level::warning, "Detroit frame capture: a frame could not be read; stopped.");
    camera_freeze::g_pan_per_frame.store(0.f, std::memory_order_release);
    camera_freeze::g_strafe_per_frame.store(0.f, std::memory_order_release);
    if (g_froze_for_capture) {
      camera_freeze::g_capture_freeze.store(false, std::memory_order_release);
      g_froze_for_capture = false;
    }
    g_job.reset();
    g_state.store(0, std::memory_order_release);
    return;
  }
  AddFrame(job);
  if (g_cut_slot != 0 && job.frames_done == g_cut_at) {
    // The requested camera cut (cutto=): the held camera jumps to the saved position from the next frame on.
    camera_freeze::g_goto_slot.store(g_cut_slot, std::memory_order_release);
    ssgi::g_capture_cut_frames.store(3u, std::memory_order_relaxed);  // the GI history drops as at a real cut
    reshade::log::message(reshade::log::level::info,
                          std::format("Detroit frame capture: camera cut to saved position {} after frame {}",
                                      g_cut_slot, g_cut_at)
                              .c_str());
    g_cut_slot = 0;
  }
  if (job.frames_done < job.frames_wanted) return;
  camera_freeze::g_pan_per_frame.store(0.f, std::memory_order_release);
  camera_freeze::g_strafe_per_frame.store(0.f, std::memory_order_release);
  if (g_froze_for_capture) {
    camera_freeze::g_capture_freeze.store(false, std::memory_order_release);
    g_froze_for_capture = false;
  }
  g_state.store(2, std::memory_order_release);
  job.raw = {};
  for (auto& luma : job.luma) luma = {};
  job.next_sum = {};
  job.next_sign = {};
  job.next_flips = {};
  job.next_tracked = {};
  for (auto& low : job.low8) low.v = {};
  for (auto& low : job.low16) low.v = {};
  std::thread([job_ptr = std::move(g_job)]() mutable {
    Finish(std::move(job_ptr));
    g_state.store(0, std::memory_order_release);
  }).detach();
}

}  // namespace renodx::games::detroitbecomehuman::dlss::frame_capture
