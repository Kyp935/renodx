#ifndef SRC_GAMES_DETROITBECOMEHUMAN_ULTRAWIDE_HPP_
#define SRC_GAMES_DETROITBECOMEHUMAN_ULTRAWIDE_HPP_

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <vector>

namespace renodx::games::detroitbecomehuman::ultrawide {

inline constexpr std::uint32_t kSupportedExeTimestamp = 0x64DD1BF3u;
inline constexpr std::uint32_t kSupportedExeImageSize = 0x038C1000u;

inline constexpr float kVanillaAspect = 16.f / 9.f;
inline constexpr float kNativeUiHalfExtent = 0.5f;
inline constexpr float kDefaultTargetAspect = 3440.f / 1440.f;

constexpr float CalculateUiHalfExtent(float aspect_ratio) {
  return kNativeUiHalfExtent * aspect_ratio / kVanillaAspect;
}

struct ActiveValues {
  float aspect_ratio;
  float ui_half_extent;
};

constexpr ActiveValues CalculateActiveValues(
    std::uint32_t width,
    std::uint32_t height,
    bool enabled) {
  float detected_aspect = kVanillaAspect;
  if (width != 0u && height != 0u) {
    detected_aspect = static_cast<float>(width) / static_cast<float>(height);
  }

  const float active_aspect = enabled && detected_aspect > kVanillaAspect
                                  ? detected_aspect
                                  : kVanillaAspect;
  return {
      .aspect_ratio = active_aspect,
      .ui_half_extent = CalculateUiHalfExtent(active_aspect),
  };
}

struct PatternByte {
  std::uint8_t value;
  bool wildcard = false;
};

template <std::size_t PatternSize, std::size_t InstructionSize>
struct PatchSpec {
  std::array<PatternByte, PatternSize> pattern;
  std::size_t instruction_offset;
  std::array<std::uint8_t, InstructionSize> instruction;
  std::size_t displacement_offset;
  std::size_t expected_pattern_file_offset;
  std::uintptr_t expected_instruction_rva;
  std::uintptr_t expected_original_target_rva;
};

template <std::size_t PatternSize, std::size_t InstructionSize>
consteval bool IsPatchSpecValid(const PatchSpec<PatternSize, InstructionSize>& spec) {
  if (spec.instruction_offset + InstructionSize > PatternSize
      || spec.displacement_offset + sizeof(std::int32_t) != InstructionSize) {
    return false;
  }
  for (std::size_t index = 0; index < InstructionSize; ++index) {
    const auto& pattern_byte = spec.pattern[spec.instruction_offset + index];
    if (pattern_byte.wildcard || pattern_byte.value != spec.instruction[index]) return false;
  }
  return true;
}

inline constexpr PatchSpec<21u, 8u> kAspectGetterPatch = {
    .pattern = {{{0xF3},
                 {0x0F},
                 {0x10},
                 {0x05},
                 {0x3D},
                 {0x0C},
                 {0xD4},
                 {0x01},
                 {0xC3},
                 {0xF3},
                 {0x0F},
                 {0x10},
                 {0x05},
                 {0x80},
                 {0x0C},
                 {0xD4},
                 {0x01},
                 {0xC3},
                 {0xCC},
                 {0xCC},
                 {0xCC}}},
    .instruction_offset = 9u,
    .instruction = {0xF3, 0x0F, 0x10, 0x05, 0x80, 0x0C, 0xD4, 0x01},
    .displacement_offset = 4u,
    .expected_pattern_file_offset = 0x15BB03u,
    .expected_instruction_rva = 0x15C50Cu,
    .expected_original_target_rva = 0x1E9D194u,
};

inline constexpr PatchSpec<33u, 9u> kUiHalfExtentPatch = {
    .pattern = {{{0x48},
                 {0x8B},
                 {0x03},
                 {0x48},
                 {0x8B},
                 {0xCB},
                 {0xFF},
                 {0x50},
                 {0x10},
                 {0x48},
                 {0x8B},
                 {0x03},
                 {0x48},
                 {0x8B},
                 {0xCB},
                 {0xF3},
                 {0x44},
                 {0x0F},
                 {0x10},
                 {0x35},
                 {0x3F},
                 {0xB0},
                 {0x2D},
                 {0x01},
                 {0x44},
                 {0x0F},
                 {0x28},
                 {0xC0},
                 {0xF3},
                 {0x45},
                 {0x0F},
                 {0x59},
                 {0xC6}}},
    .instruction_offset = 15u,
    .instruction = {0xF3, 0x44, 0x0F, 0x10, 0x35, 0x3F, 0xB0, 0x2D, 0x01},
    .displacement_offset = 5u,
    .expected_pattern_file_offset = 0xBC14F5u,
    .expected_instruction_rva = 0xBC1F04u,
    .expected_original_target_rva = 0x1E9CF4Cu,
};

static_assert(IsPatchSpecValid(kAspectGetterPatch));
static_assert(IsPatchSpecValid(kUiHalfExtentPatch));

// ---- Epic Games Store build (PE timestamp 0x64DD157E, 57,782,272 bytes). Same two
// float loads as the Steam build, found by signature in the Epic exe; only the code
// addresses and RIP displacements differ. ----
inline constexpr std::uint32_t kEpicExeTimestamp = 0x64DD157Eu;
inline constexpr std::uint32_t kEpicExeImageSize = 0x0388F000u;

inline constexpr PatchSpec<21u, 8u> kEpicAspectGetterPatch = {
    .pattern = {{{0xF3}, {0x0F}, {0x10}, {0x05}, {0x35}, {0x14}, {0xD4}, {0x01},
                 {0xC3}, {0xF3}, {0x0F}, {0x10}, {0x05}, {0x78}, {0x14}, {0xD4},
                 {0x01}, {0xC3}, {0xCC}, {0xCC}, {0xCC}}},
    .instruction_offset = 9u,
    .instruction = {0xF3, 0x0F, 0x10, 0x05, 0x78, 0x14, 0xD4, 0x01},
    .displacement_offset = 4u,
    .expected_pattern_file_offset = 0x15C1A3u,
    .expected_instruction_rva = 0x15CBACu,
    .expected_original_target_rva = 0x1E9E02Cu,
};

inline constexpr PatchSpec<33u, 9u> kEpicUiHalfExtentPatch = {
    .pattern = {{{0x48}, {0x8B}, {0x03}, {0x48}, {0x8B}, {0xCB}, {0xFF}, {0x50},
                 {0x10}, {0x48}, {0x8B}, {0x03}, {0x48}, {0x8B}, {0xCB}, {0xF3},
                 {0x44}, {0x0F}, {0x10}, {0x35}, {0x57}, {0xBD}, {0x2D}, {0x01},
                 {0x44}, {0x0F}, {0x28}, {0xC0}, {0xF3}, {0x45}, {0x0F}, {0x59},
                 {0xC6}}},
    .instruction_offset = 15u,
    .instruction = {0xF3, 0x44, 0x0F, 0x10, 0x35, 0x57, 0xBD, 0x2D, 0x01},
    .displacement_offset = 5u,
    .expected_pattern_file_offset = 0xBC1675u,
    .expected_instruction_rva = 0xBC2084u,
    .expected_original_target_rva = 0x1E9DDE4u,
};

static_assert(IsPatchSpecValid(kEpicAspectGetterPatch));
static_assert(IsPatchSpecValid(kEpicUiHalfExtentPatch));

// The supported executables. The add-on picks the entry whose PE timestamp and image
// size match the running exe, and refuses to patch anything else.
struct BuildSpec {
  const char* name;
  std::uint32_t timestamp;
  std::uint32_t image_size;
  const PatchSpec<21u, 8u>* aspect;
  const PatchSpec<33u, 9u>* ui;
};

inline constexpr std::array<BuildSpec, 2u> kSupportedBuilds = {{
    {"Steam Build 12158144", kSupportedExeTimestamp, kSupportedExeImageSize,
     &kAspectGetterPatch, &kUiHalfExtentPatch},
    {"Epic Games Store build", kEpicExeTimestamp, kEpicExeImageSize,
     &kEpicAspectGetterPatch, &kEpicUiHalfExtentPatch},
}};

enum class RuntimePatchId : std::uint8_t {
  kAspectGetter,
  kUiHalfExtent,
};

inline constexpr std::array kRuntimePatchPlan = {
    RuntimePatchId::kAspectGetter,
    RuntimePatchId::kUiHalfExtent,
};
inline constexpr std::size_t kAspectPatchIndex = 0u;
inline constexpr std::size_t kUiPatchIndex = 1u;

static_assert(kRuntimePatchPlan.size() == 2u);
static_assert(kRuntimePatchPlan[kAspectPatchIndex] == RuntimePatchId::kAspectGetter);
static_assert(kRuntimePatchPlan[kUiPatchIndex] == RuntimePatchId::kUiHalfExtent);

struct PatchOperationResult {
  bool bytes_written = false;
  bool final_protection_restored = false;

  [[nodiscard]] constexpr bool Succeeded() const {
    return bytes_written && final_protection_restored;
  }
};

enum class DisplacementWriteAction {
  kWriteReplacement,
  kAlreadyReplaced,
  kRefuse,
};

constexpr DisplacementWriteAction DecideDisplacementWrite(
    std::int32_t observed,
    std::int32_t expected,
    std::int32_t replacement) {
  if (observed == replacement) return DisplacementWriteAction::kAlreadyReplaced;
  if (observed == expected) return DisplacementWriteAction::kWriteReplacement;
  return DisplacementWriteAction::kRefuse;
}

template <typename Apply, typename Restore, std::size_t PatchCount>
bool ApplyPatchTransaction(
    Apply&& apply,
    Restore&& restore,
    std::array<bool, PatchCount>& active_patches) {
  active_patches = {};
  for (std::size_t index = 0; index < active_patches.size(); ++index) {
    const auto result = apply(index);
    active_patches[index] = result.bytes_written;
    if (result.Succeeded()) continue;

    for (std::size_t rollback = index + 1u; rollback-- > 0u;) {
      if (!active_patches[rollback]) continue;
      if (restore(rollback).Succeeded()) active_patches[rollback] = false;
    }
    return false;
  }
  return true;
}

template <typename Restore, std::size_t PatchCount>
bool RestorePatchTransaction(
    Restore&& restore,
    std::array<bool, PatchCount>& active_patches) {
  bool restored = true;
  for (std::size_t index = active_patches.size(); index-- > 0u;) {
    if (!active_patches[index]) continue;
    if (restore(index).Succeeded()) {
      active_patches[index] = false;
    } else {
      restored = false;
    }
  }
  return restored;
}

inline std::vector<std::size_t> FindPatternMatches(
    std::span<const std::uint8_t> data,
    std::span<const PatternByte> pattern) {
  std::vector<std::size_t> matches;
  if (pattern.empty() || data.size() < pattern.size()) return matches;

  for (std::size_t offset = 0; offset <= data.size() - pattern.size(); ++offset) {
    bool matched = true;
    for (std::size_t index = 0; index < pattern.size(); ++index) {
      if (!pattern[index].wildcard && data[offset + index] != pattern[index].value) {
        matched = false;
        break;
      }
    }
    if (matched) matches.push_back(offset);
  }
  return matches;
}

inline std::optional<std::int32_t> CalculateRipDisplacement(
    std::uintptr_t next_instruction,
    std::uintptr_t target) {
  if (target >= next_instruction) {
    const auto distance = target - next_instruction;
    if (distance > static_cast<std::uintptr_t>(std::numeric_limits<std::int32_t>::max())) {
      return std::nullopt;
    }
    return static_cast<std::int32_t>(distance);
  }

  const auto distance = next_instruction - target;
  constexpr auto kMaxNegativeDistance =
      static_cast<std::uintptr_t>(std::numeric_limits<std::int32_t>::max()) + 1u;
  if (distance > kMaxNegativeDistance) return std::nullopt;
  return static_cast<std::int32_t>(-static_cast<std::int64_t>(distance));
}

// ---- HUD layout fix (Dec 6 2026, Nexus report "Blurry and UWD cropped": date card and "Turn off" prompt cut off) ----
// The half-extent load above sits 0x2D4 bytes into the game's Scaleform HUD layout function (Epic 0x140BC1DB0). That
// function places one HUD piece (a Scaleform movie) by one of 9 alignments, byte [piece+0xED]: rows top / middle /
// bottom, columns left / centre / right. Its alignment terms grow with the half-extent h, so raising h from 0.5 to
// 0.5 * aspect / (16/9) kept the HUD at its 16:9 size but slid top and bottom pieces off the screen (about 250 px at
// 3440x1440). The fix works out the alignment the 16:9 game uses (h 0.5, aspect 16/9) and moves the piece by the
// difference through its own offset fields, so each piece sits where it sits in the 16:9 game, inside the middle
// 16:9 part of the screen. Read from the Epic exe with llvm-objdump; the Steam build is accepted only if the same
// code bytes are found (HashHudLayoutCode).
inline constexpr std::size_t kHudLayoutLoadOffset = 0x2D4u;

struct HudCodeRange {
  std::size_t offset;
  std::size_t size;
};

// Every part of the layout function the fix depends on (field offsets, the 9 cases, the offset math), without its
// RIP-relative loads, which differ between builds. FNV-1a 64 of these bytes in the Epic exe.
inline constexpr std::array<HudCodeRange, 10u> kHudLayoutCodeRanges = {{
    {0x000u, 0x21u},  // prologue
    {0x1FAu, 0x0Cu},  // movie = [piece+0x1B0]; frame rect into [rsp+0x40]
    {0x24Fu, 0x06u},  // call [movie vtable+0x98] (frame rect)
    {0x271u, 0x07u},  // cmp [context+0x1208] (which HUD size pair)
    {0x27Au, 0x0Du},  // [context+0x11AC], [context+0x11B0]
    {0x289u, 0x0Du},  // [context+0x119C], [context+0x11A0]
    {0x2DDu, 0x80u},  // alignment terms: scale [piece+0xD0/0xD4], rect, aspect, alignment [piece+0xED]
    {0x36Bu, 0x05u},  // switch jump
    {0x370u, 0x93u},  // the 9 cases
    {0x403u, 0x46u},  // offsets [piece+0xD8/0xDC], 3D-attached check [piece+0xC8]
}};
inline constexpr std::uint64_t kHudLayoutCodeHash = 0x577C1CDD5FB5CD90ull;
inline constexpr std::size_t kHudLayoutCodeEnd = 0x449u;
// The switch's jump table holds image-relative case addresses; its RVA is the disp32 at this offset.
inline constexpr std::size_t kHudLayoutJumpTableDisplacement = 0x367u;
inline constexpr std::array<std::size_t, 9u> kHudLayoutCaseOffsets = {
    0x370u, 0x37Fu, 0x38Au, 0x39Au, 0x3A5u, 0x3AFu, 0x3BEu, 0x3CEu, 0x3DDu};
// The piece class's vtable slots 1 and 2 return the stage size: movss xmm0, [rcx+0x228 / 0x22C]; ret.
inline constexpr std::array<std::uint8_t, 9u> kHudStageWidthGetter = {
    0xF3, 0x0F, 0x10, 0x81, 0x28, 0x02, 0x00, 0x00, 0xC3};
inline constexpr std::array<std::uint8_t, 9u> kHudStageHeightGetter = {
    0xF3, 0x0F, 0x10, 0x81, 0x2C, 0x02, 0x00, 0x00, 0xC3};
inline constexpr std::size_t kHudLayoutVtableIndex = 4u;

inline std::uint64_t HashHudLayoutCode(const std::uint8_t* function) {
  std::uint64_t hash = 0xCBF29CE484222325ull;
  for (const auto& range : kHudLayoutCodeRanges) {
    for (std::size_t index = 0; index < range.size; ++index) {
      hash ^= function[range.offset + index];
      hash *= 0x100000001B3ull;
    }
  }
  return hash;
}

struct HudLayoutInputs {
  float scale_x;       // [piece+0xD0]
  float scale_y;       // [piece+0xD4]
  float stage_width;   // [piece+0x228], the movie's stage size
  float stage_height;  // [piece+0x22C]
  float rect_left;     // the Scaleform movie's frame rect (movie vtable +0x98)
  float rect_right;
  float rect_bottom;
  std::uint8_t alignment;  // [piece+0xED], 0..8
};

struct HudAlignment {
  float x;
  float y;
};

// The game's alignment terms (all of the placement except the offset fields), as at 0x140BC2075-0x140BC21C3.
inline HudAlignment CalculateHudAlignment(
    const HudLayoutInputs& in, float half_extent, float aspect) {
  const float column_extent = in.stage_width * half_extent;
  const float row_extent = in.stage_height * half_extent;
  const float row_screen = row_extent / aspect;
  const bool has_rect = !(in.rect_right - in.rect_left == 0.f);
  const float column_rect =
      (has_rect ? in.rect_right * half_extent : column_extent) * in.scale_x;
  const float row_rect =
      (has_rect ? in.rect_bottom * half_extent : row_extent) * in.scale_y;

  HudAlignment result = {0.f, 0.f};
  switch (in.alignment % 3u) {
    case 0u:  result.x = column_rect - column_extent; break;
    case 2u:  result.x = column_extent - column_rect; break;
    default:  break;
  }
  switch (in.alignment / 3u) {
    case 0u:  result.y = row_rect - row_screen; break;
    case 2u:  result.y = row_screen - row_rect; break;
    default:  break;
  }
  result.x += (1.f - in.scale_x) * column_extent;
  result.y += (1.f - in.scale_y) * row_extent;
  return result;
}

struct HudOffsetCorrection {
  float offset_x_delta;  // add to [piece+0xD8]
  float offset_y_delta;  // add to [piece+0xDC]
  float shift_x;         // the resulting move, in the piece's stage units
  float shift_y;
};

// How much to add to the piece's offset fields so that the game's own layout at (half_extent, hud_aspect) puts it
// where the 16:9 game (half-extent 0.5, aspect 16/9) puts it. The game adds stage_width * offset_x to x and
// subtracts stage_height * offset_y / aspect from y; aspect is 1 when the movie's frame rect has no width.
inline std::optional<HudOffsetCorrection> CalculateHudOffsetCorrection(
    const HudLayoutInputs& in, float offset_y, float half_extent, float hud_aspect) {
  if (in.alignment > 8u || !(in.stage_width > 0.f) || !(in.stage_height > 0.f)
      || !(hud_aspect > 0.f) || !(half_extent > 0.f)) {
    return std::nullopt;
  }
  const bool has_rect = !(in.rect_right - in.rect_left == 0.f);
  const float game_aspect = has_rect ? hud_aspect : 1.f;
  const float vanilla_aspect = has_rect ? kVanillaAspect : 1.f;
  const auto game = CalculateHudAlignment(in, half_extent, game_aspect);
  const auto vanilla = CalculateHudAlignment(in, kNativeUiHalfExtent, vanilla_aspect);

  const float shift_x = vanilla.x - game.x;
  const float shift_y = (vanilla.y - in.stage_height * offset_y / vanilla_aspect)
                        - (game.y - in.stage_height * offset_y / game_aspect);
  HudOffsetCorrection correction = {
      .offset_x_delta = shift_x / in.stage_width,
      .offset_y_delta = -shift_y * game_aspect / in.stage_height,
      .shift_x = shift_x,
      .shift_y = shift_y,
  };
  const auto finite = [](float value) {
    return value == value && value - value == 0.f;
  };
  if (!finite(correction.offset_x_delta) || !finite(correction.offset_y_delta)) return std::nullopt;
  return correction;
}

}  // namespace renodx::games::detroitbecomehuman::ultrawide

#endif  // SRC_GAMES_DETROITBECOMEHUMAN_ULTRAWIDE_HPP_
