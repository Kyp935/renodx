// Ultrawide: HUD layout fix, reticle fix, aim tests, the aspect patch.
// Part of addon.cpp: included at its original place inside addon.cpp's anonymous namespace (rebuild
// Phase 2, Dec 11 2026: the code was moved unchanged, in the same order; not a standalone header).

// ---- Ultrawide HUD layout fix (Dec 6 2026; see ultrawide.hpp "HUD layout fix") ----
// While the ultrawide patch is installed, one pointer in the game's vtable for its HUD piece class points to
// HudLayoutHook; no game code bytes change. For each piece the game lays out, the hook moves the piece by the
// difference between the game's alignment at the widened half-extent and the 16:9 one, through the piece's own
// offset fields, calls the game, and puts the offsets back. Inactive when the half-extent is 0.5 (16:9 screens,
// Aspect Ratio = Vanilla 16:9). Build 1 (19:30) skipped pieces attached to 3D objects and moved nothing in the TV
// scene; build 2 moves them too and logs the first 16 pieces and a summary.
constexpr std::size_t kHudPieceAttachment = 0xC8u;    // non-null: attached to a 3D object (the game adds the
                                                      // alignment to that object's matrix; same alignment terms)
constexpr std::size_t kHudPieceScaleX = 0xD0u;
constexpr std::size_t kHudPieceScaleY = 0xD4u;
constexpr std::size_t kHudPieceOffsetX = 0xD8u;
constexpr std::size_t kHudPieceOffsetY = 0xDCu;
constexpr std::size_t kHudPieceVisibility = 0xE0u;    // layout only when > 0
constexpr std::size_t kHudPieceFlags = 0xE8u;         // bit 3: the layout is worked out this call
constexpr std::size_t kHudPieceKind = 0xECu;          // layout only when 3
constexpr std::size_t kHudPieceAlignment = 0xEDu;
constexpr std::size_t kHudPieceMovie = 0x1B0u;
constexpr std::size_t kHudPieceName = 0x1D8u;
constexpr std::size_t kHudPieceStageWidth = 0x228u;
constexpr std::size_t kHudPieceStageHeight = 0x22Cu;
constexpr std::size_t kHudContextSizeSelect = 0x1208u;
constexpr std::size_t kHudContextSizeFirst = 0x119Cu;   // width, height
constexpr std::size_t kHudContextSizeSecond = 0x11ACu;  // width, height
constexpr std::size_t kHudMovieFrameRectSlot = 0x98u / sizeof(void*);
// 3x4 matrix at +0x180 (rows of 4 floats); for attached pieces the game adds the layout X / Y to its translation.
constexpr std::size_t kHudPieceMatrix = 0x180u;
constexpr std::size_t kHudPieceMatrixX = 0x18Cu;
constexpr std::size_t kHudPieceMatrixY = 0x19Cu;
constexpr std::size_t kHudPieceMatrixZ = 0x1ACu;
// Log (aim test, Dec 6 20:15; test build only since 1.0.1): up to kHudLayoutLogLimit lines; each distinct piece name once (up to
// kHudLayoutLogNames), attached pieces again whenever their anchor moved by kHudAnchorRelogDistance stage units.
// Full-screen pieces with no offset of their own that the fix did not move are not logged.
constexpr std::uint32_t kHudLayoutLogLimit = 250u;
constexpr std::size_t kHudLayoutLogNames = 64u;
constexpr float kHudAnchorRelogDistance = 40.f;

using HudLayoutFn = void (*)(std::uint8_t* piece, std::uint8_t* context, float delta);
using HudMovieFrameRectFn = float* (*)(void* movie, float* rect);

// Why a piece the game lays out was left alone (first entry: it was moved).
enum class HudLayoutSkip : std::uint8_t {
  kNone,
  kKind,
  kVisibility,
  kAlignment,
  kNoMovie,
  kNoSize,
  kAspect,
  kMath,
  kCount,
};
constexpr std::array<const char*, static_cast<std::size_t>(HudLayoutSkip::kCount)> kHudLayoutSkipNames = {
    "moved", "kind is not 3", "not visible", "alignment above 8", "no Scaleform movie", "no HUD size",
    "HUD aspect differs", "no valid result"};

struct HudLayoutProbe {
  HudLayoutSkip skip = HudLayoutSkip::kNone;
  bool attached = false;
  bool second_size = false;
  std::uint8_t kind = 0u;
  std::uint32_t flags = 0u;
  std::uint32_t hud_width = 0u;
  std::uint32_t hud_height = 0u;
  float visibility = 0.f;
  float half_extent = 0.f;
  float hud_aspect = 0.f;
  float offset_x = 0.f;
  float offset_y = 0.f;
  std::array<float, 4> rect = {};
  ultrawide::HudLayoutInputs inputs = {};
  ultrawide::HudOffsetCorrection correction = {};
};

struct HudLayoutHookState {
  void** slot = nullptr;
  void* original = nullptr;
};

HudLayoutHookState hud_layout_hook;  // guarded by ultrawide_patch_mutex
std::atomic<void*> hud_layout_original = nullptr;
std::atomic_uint64_t hud_layout_calls = 0u;
std::atomic_uint64_t hud_layout_worked_out = 0u;
std::array<std::atomic_uint64_t, static_cast<std::size_t>(HudLayoutSkip::kCount)> hud_layout_results = {};
std::atomic_uint32_t hud_layout_pieces_logged = 0u;  // lines written
std::mutex hud_layout_log_mutex;
struct HudLoggedPiece {
  std::string name;
  float anchor_x = 0.f;
  float anchor_y = 0.f;
};
std::vector<HudLoggedPiece> hud_layout_logged_pieces;  // guarded by hud_layout_log_mutex

// The attached piece's matrix before the game's layout call (diagonal and translation) and the translation after.
struct HudAnchor {
  std::array<float, 3> diagonal = {};
  std::array<float, 3> before = {};
  std::array<float, 2> after = {};
};

template <typename T>
T ReadHudField(const std::uint8_t* base, std::size_t offset) {
  T value;
  std::memcpy(&value, base + offset, sizeof(T));
  return value;
}

template <typename T>
void WriteHudField(std::uint8_t* base, std::size_t offset, T value) {
  std::memcpy(base + offset, &value, sizeof(T));
}

std::string ReadHudPieceName(const std::uint8_t* piece) {
  const auto* name = ReadHudField<const char*>(piece, kHudPieceName);
  if (name == nullptr) return "?";
  std::array<char, 96> buffer = {};
  SIZE_T read = 0;
  if (ReadProcessMemory(GetCurrentProcess(), name, buffer.data(), buffer.size() - 1u, &read) == FALSE
      && read == 0) {
    return "?";
  }
  std::string result;
  for (std::size_t index = 0; index < read && buffer[index] != '\0'; ++index) {
    const char character = buffer[index];
    result.push_back(character >= 0x20 && character < 0x7F ? character : '?');
  }
  return result.empty() ? "?" : result;
}

// What a piece the game lays out while the HUD is widened is, and whether the fix moved it (see kHudLayoutLogLimit).
void LogHudLayoutPiece(const std::uint8_t* piece, const HudLayoutProbe& probe, const HudAnchor& anchor) {
  if (hud_layout_pieces_logged.load(std::memory_order_relaxed) >= kHudLayoutLogLimit) return;
  // Full-screen pieces with no offset of their own that the fix left in place say nothing new.
  if (!probe.attached && probe.skip == HudLayoutSkip::kNone && std::abs(probe.correction.shift_x) < 0.5f
      && std::abs(probe.correction.shift_y) < 0.5f && probe.offset_x == 0.f && probe.offset_y == 0.f) {
    return;
  }
  // Logged again when it moved: attached pieces by their anchor, others by their own offset (x 1000).
  const float key_x = probe.attached ? anchor.before[0] : probe.offset_x * 1000.f;
  const float key_y = probe.attached ? anchor.before[1] : probe.offset_y * 1000.f;
  auto name = ReadHudPieceName(piece);
  std::scoped_lock lock(hud_layout_log_mutex);
  if (hud_layout_pieces_logged.load(std::memory_order_relaxed) >= kHudLayoutLogLimit) return;
  auto entry = std::find_if(hud_layout_logged_pieces.begin(), hud_layout_logged_pieces.end(),
                            [&name](const HudLoggedPiece& logged) { return logged.name == name; });
  if (entry != hud_layout_logged_pieces.end()) {
    if (std::hypot(key_x - entry->anchor_x, key_y - entry->anchor_y) < kHudAnchorRelogDistance) return;
    entry->anchor_x = key_x;
    entry->anchor_y = key_y;
  } else {
    if (hud_layout_logged_pieces.size() >= kHudLayoutLogNames) return;
    hud_layout_logged_pieces.push_back({.name = name, .anchor_x = key_x, .anchor_y = key_y});
  }
  hud_layout_pieces_logged.fetch_add(1u, std::memory_order_relaxed);

  const auto result =
      probe.skip == HudLayoutSkip::kNone
          ? std::format("moved {:.1f}, {:.1f} stage units", probe.correction.shift_x, probe.correction.shift_y)
          : std::format("left alone ({})", kHudLayoutSkipNames[static_cast<std::size_t>(probe.skip)]);
  const auto anchor_text =
      probe.attached
          ? std::format(", matrix diagonal {:.3f} {:.3f} {:.3f}, anchor {:.1f} {:.1f} {:.1f} -> {:.1f} {:.1f}",
                        anchor.diagonal[0], anchor.diagonal[1], anchor.diagonal[2], anchor.before[0],
                        anchor.before[1], anchor.before[2], anchor.after[0], anchor.after[1])
          : std::string();
  LogUltrawide(
      reshade::log::level::info,
      std::format(
          "HUD piece \"{}\": kind {}, flags 0x{:X}, visible {:.2f}, attached {}, alignment {}, scale {:.3f} {:.3f}, "
          "offset {:.4f} {:.4f}, stage {:.0f}x{:.0f}, frame rect {:.1f} {:.1f} {:.1f} {:.1f}, HUD size {}x{} "
          "(pair {}), half-extent {:.4f}{}: {}.",
          name,
          probe.kind,
          probe.flags,
          probe.visibility,
          probe.attached ? "yes" : "no",
          probe.inputs.alignment,
          probe.inputs.scale_x,
          probe.inputs.scale_y,
          probe.offset_x,
          probe.offset_y,
          probe.inputs.stage_width,
          probe.inputs.stage_height,
          probe.rect[0],
          probe.rect[1],
          probe.rect[2],
          probe.rect[3],
          probe.hud_width,
          probe.hud_height,
          probe.second_size ? 2 : 1,
          probe.half_extent,
          anchor_text,
          result));
}

// Returns false when the fix is off (half-extent 0.5) or the game works out no layout in this call. Otherwise fills
// the probe; probe.skip says whether the piece can be moved.
bool ProbeHudLayout(std::uint8_t* piece, std::uint8_t* context, HudLayoutProbe& probe) {
  auto* runtime_data = ultrawide_runtime_data.load(std::memory_order_acquire);
  if (runtime_data == nullptr || piece == nullptr || context == nullptr) return false;
  probe.half_extent = std::bit_cast<float>(
      static_cast<std::uint32_t>(runtime_data->ui_half_extent_bits));
  if (!(probe.half_extent > ultrawide::kNativeUiHalfExtent + 1e-4f)) return false;
  probe.flags = ReadHudField<std::uint32_t>(piece, kHudPieceFlags);
  if ((probe.flags & 0x8u) == 0u) return false;

  probe.attached = ReadHudField<const void*>(piece, kHudPieceAttachment) != nullptr;
  probe.kind = ReadHudField<std::uint8_t>(piece, kHudPieceKind);
  probe.visibility = ReadHudField<float>(piece, kHudPieceVisibility);
  probe.offset_x = ReadHudField<float>(piece, kHudPieceOffsetX);
  probe.offset_y = ReadHudField<float>(piece, kHudPieceOffsetY);
  probe.inputs.scale_x = ReadHudField<float>(piece, kHudPieceScaleX);
  probe.inputs.scale_y = ReadHudField<float>(piece, kHudPieceScaleY);
  probe.inputs.stage_width = ReadHudField<float>(piece, kHudPieceStageWidth);
  probe.inputs.stage_height = ReadHudField<float>(piece, kHudPieceStageHeight);
  probe.inputs.alignment = ReadHudField<std::uint8_t>(piece, kHudPieceAlignment);
  probe.second_size = ReadHudField<std::int32_t>(context, kHudContextSizeSelect) != 0;
  const auto size_offset = probe.second_size ? kHudContextSizeSecond : kHudContextSizeFirst;
  probe.hud_width = ReadHudField<std::uint32_t>(context, size_offset);
  probe.hud_height = ReadHudField<std::uint32_t>(context, size_offset + sizeof(std::uint32_t));

  // The game itself lays out only kind-3 pieces with visibility above 0 (0x140BC1E07-0x140BC1F32).
  if (probe.kind != 3u) {
    probe.skip = HudLayoutSkip::kKind;
    return true;
  }
  if (!(probe.visibility > 0.f)) {
    probe.skip = HudLayoutSkip::kVisibility;
    return true;
  }
  if (probe.inputs.alignment > 8u) {
    probe.skip = HudLayoutSkip::kAlignment;
    return true;
  }
  auto* movie = ReadHudField<void*>(piece, kHudPieceMovie);
  if (movie == nullptr) {
    probe.skip = HudLayoutSkip::kNoMovie;
    return true;
  }
  if (probe.hud_width == 0u || probe.hud_height == 0u) {
    probe.skip = HudLayoutSkip::kNoSize;
    return true;
  }
  probe.hud_aspect = static_cast<float>(probe.hud_width) / static_cast<float>(probe.hud_height);
  // The half-extent was made for the swapchain's aspect; leave the HUD alone while its own size disagrees.
  const float expected_aspect =
      probe.half_extent * ultrawide::kVanillaAspect / ultrawide::kNativeUiHalfExtent;
  if (std::abs(probe.hud_aspect - expected_aspect) > 0.01f * expected_aspect) {
    probe.skip = HudLayoutSkip::kAspect;
    return true;
  }

  // The same frame rect the game reads a moment later (movie vtable +0x98, RectF returned through rdx).
  auto** movie_vtable = *reinterpret_cast<void***>(movie);
  const auto get_frame_rect =
      reinterpret_cast<HudMovieFrameRectFn>(movie_vtable[kHudMovieFrameRectSlot]);
  get_frame_rect(movie, probe.rect.data());
  probe.inputs.rect_left = probe.rect[0];
  probe.inputs.rect_right = probe.rect[2];
  probe.inputs.rect_bottom = probe.rect[3];

  const auto correction = ultrawide::CalculateHudOffsetCorrection(
      probe.inputs, probe.offset_y, probe.half_extent, probe.hud_aspect);
  if (!correction.has_value()) {
    probe.skip = HudLayoutSkip::kMath;
    return true;
  }
  probe.correction = correction.value();
  return true;
}

void HudLayoutHook(std::uint8_t* piece, std::uint8_t* context, float delta) {
  const auto original = reinterpret_cast<HudLayoutFn>(
      hud_layout_original.load(std::memory_order_acquire));
  hud_layout_calls.fetch_add(1u, std::memory_order_relaxed);
  HudLayoutProbe probe;
  const bool worked_out = ProbeHudLayout(piece, context, probe);
  const bool move = worked_out && probe.skip == HudLayoutSkip::kNone;
  const float adjusted_x = probe.offset_x + probe.correction.offset_x_delta;
  const float adjusted_y = probe.offset_y + probe.correction.offset_y_delta;
  if (move) {
    WriteHudField(piece, kHudPieceOffsetX, adjusted_x);
    WriteHudField(piece, kHudPieceOffsetY, adjusted_y);
  }
  HudAnchor anchor;
  if (worked_out && probe.attached) {
    anchor.diagonal = {ReadHudField<float>(piece, kHudPieceMatrix), ReadHudField<float>(piece, kHudPieceMatrix + 0x14u),
                       ReadHudField<float>(piece, kHudPieceMatrix + 0x28u)};
    anchor.before = {ReadHudField<float>(piece, kHudPieceMatrixX), ReadHudField<float>(piece, kHudPieceMatrixY),
                     ReadHudField<float>(piece, kHudPieceMatrixZ)};
  }

  original(piece, context, delta);

  if (!worked_out) return;
  if (probe.attached) {
    anchor.after = {ReadHudField<float>(piece, kHudPieceMatrixX), ReadHudField<float>(piece, kHudPieceMatrixY)};
  }
  if (move) {
    // Put the game's own offsets back, unless a script changed them in the meantime.
    if (std::bit_cast<std::uint32_t>(ReadHudField<float>(piece, kHudPieceOffsetX))
        == std::bit_cast<std::uint32_t>(adjusted_x)) {
      WriteHudField(piece, kHudPieceOffsetX, probe.offset_x);
    }
    if (std::bit_cast<std::uint32_t>(ReadHudField<float>(piece, kHudPieceOffsetY))
        == std::bit_cast<std::uint32_t>(adjusted_y)) {
      WriteHudField(piece, kHudPieceOffsetY, probe.offset_y);
    }
  }
  hud_layout_worked_out.fetch_add(1u, std::memory_order_relaxed);
  hud_layout_results[static_cast<std::size_t>(probe.skip)].fetch_add(1u, std::memory_order_relaxed);
  // The per-piece lines are an aim-test tool (Dec 6 2026): test build only since 1.0.1; the summary is always logged.
  if constexpr (renodx::games::detroitbecomehuman::kTestLogs) LogHudLayoutPiece(piece, probe, anchor);
}

void LogHudLayoutSummary() {
  std::string left_alone;
  for (std::size_t index = 1; index < hud_layout_results.size(); ++index) {
    const auto count = hud_layout_results[index].load(std::memory_order_relaxed);
    if (count == 0u) continue;
    left_alone += std::format("{}{} {}", left_alone.empty() ? "" : ", ", count, kHudLayoutSkipNames[index]);
  }
  LogUltrawide(
      reshade::log::level::info,
      std::format(
          "HUD layout fix summary: {} layout calls, {} worked out while widened, {} moved{}{}.",
          hud_layout_calls.load(std::memory_order_relaxed),
          hud_layout_worked_out.load(std::memory_order_relaxed),
          hud_layout_results[0].load(std::memory_order_relaxed),
          left_alone.empty() ? "" : "; left alone: ",
          left_alone));
}

bool IsInsideText(const MainModuleText& module, const std::uint8_t* address, std::size_t size) {
  const auto* begin = module.text.data();
  const auto* end = begin + module.text.size();
  return address >= begin && address <= end && size <= static_cast<std::size_t>(end - address);
}

bool WriteVtableSlot(void** slot, void* expected, void* replacement) {
  DWORD old_protection = 0;
  if (VirtualProtect(slot, sizeof(void*), PAGE_READWRITE, &old_protection) == FALSE) return false;
  const bool swapped =
      InterlockedCompareExchangePointer(slot, replacement, expected) == expected;
  DWORD restored = 0;
  (void)VirtualProtect(slot, sizeof(void*), old_protection, &restored);
  return swapped;
}

// Caller holds ultrawide_patch_mutex. A failure only leaves the HUD as it was before the fix.
void InstallHudLayoutHook(const MainModuleText& module, std::uint8_t* ui_half_extent_load) {
  if (hud_layout_hook.slot != nullptr) return;
  const auto refuse = [](const std::string& reason) {
    LogUltrawide(reshade::log::level::warning, "HUD layout fix not installed: " + reason);
  };

  auto* function = ui_half_extent_load - ultrawide::kHudLayoutLoadOffset;
  if (!IsInsideText(module, function, ultrawide::kHudLayoutCodeEnd)) {
    refuse("the layout function is outside the game's code.");
    return;
  }
  if (const auto hash = ultrawide::HashHudLayoutCode(function); hash != ultrawide::kHudLayoutCodeHash) {
    refuse(std::format("the layout code differs from the known build (hash 0x{:016X}).", hash));
    return;
  }
  const auto jump_table_rva = ReadHudField<std::int32_t>(
      function, ultrawide::kHudLayoutJumpTableDisplacement);
  for (std::size_t index = 0; index < ultrawide::kHudLayoutCaseOffsets.size(); ++index) {
    const auto* entry = module.module_base + jump_table_rva + index * sizeof(std::uint32_t);
    if (jump_table_rva <= 0
        || static_cast<std::uint32_t>(jump_table_rva) + (index + 1u) * sizeof(std::uint32_t)
               > module.build->image_size
        || module.module_base + ReadHudField<std::uint32_t>(entry, 0u)
               != function + ultrawide::kHudLayoutCaseOffsets[index]) {
      refuse("the alignment cases differ from the known build.");
      return;
    }
  }

  // Find the one vtable slot that holds the function, in the read-only data sections.
  const auto* dos_header = reinterpret_cast<const IMAGE_DOS_HEADER*>(module.module_base);
  const auto* nt_headers = reinterpret_cast<const IMAGE_NT_HEADERS64*>(
      module.module_base + dos_header->e_lfanew);
  const auto* section = IMAGE_FIRST_SECTION(nt_headers);
  void** slot = nullptr;
  std::size_t slot_count = 0;
  for (std::uint16_t index = 0; index < nt_headers->FileHeader.NumberOfSections; ++index) {
    const auto characteristics = section[index].Characteristics;
    if ((characteristics & IMAGE_SCN_MEM_READ) == 0u
        || (characteristics & (IMAGE_SCN_MEM_EXECUTE | IMAGE_SCN_MEM_WRITE)) != 0u) {
      continue;
    }
    auto* begin = module.module_base + section[index].VirtualAddress;
    const auto size = static_cast<std::size_t>(section[index].Misc.VirtualSize);
    for (std::size_t offset = 0; offset + sizeof(void*) <= size; offset += sizeof(void*)) {
      if (ReadHudField<const void*>(begin, offset) != function) continue;
      slot = reinterpret_cast<void**>(begin + offset);
      ++slot_count;
    }
  }
  if (slot_count != 1u) {
    refuse(std::format("the layout function is in {} vtable slots, expected 1.", slot_count));
    return;
  }
  const auto getter_matches = [&module](const void* getter, std::span<const std::uint8_t> bytes) {
    const auto* code = static_cast<const std::uint8_t*>(getter);
    return IsInsideText(module, code, bytes.size())
           && std::memcmp(code, bytes.data(), bytes.size()) == 0;
  };
  void** vtable = slot - ultrawide::kHudLayoutVtableIndex;
  if (!getter_matches(vtable[1], ultrawide::kHudStageWidthGetter)
      || !getter_matches(vtable[2], ultrawide::kHudStageHeightGetter)) {
    refuse("the HUD piece class differs from the known build.");
    return;
  }

  hud_layout_original.store(function, std::memory_order_release);
  if (!WriteVtableSlot(slot, function, reinterpret_cast<void*>(&HudLayoutHook))) {
    refuse("the vtable slot could not be written.");
    return;
  }
  hud_layout_hook = {.slot = slot, .original = function};
  LogUltrawide(
      reshade::log::level::info,
      std::format(
          "HUD layout fix installed (layout function RVA 0x{:X}, vtable slot RVA 0x{:X}).",
          static_cast<std::uintptr_t>(function - module.module_base),
          static_cast<std::uintptr_t>(reinterpret_cast<std::uint8_t*>(slot) - module.module_base)));
}

// Caller holds ultrawide_patch_mutex.
void RestoreHudLayoutHook() {
  if (hud_layout_hook.slot == nullptr) return;
  LogHudLayoutSummary();
  if (!WriteVtableSlot(
          hud_layout_hook.slot, reinterpret_cast<void*>(&HudLayoutHook), hud_layout_hook.original)) {
    // The hook stays in place; it is harmless (the add-on is pinned and it does nothing at half-extent 0.5).
    LogUltrawide(reshade::log::level::error, "HUD layout fix could not be removed from the vtable.");
    return;
  }
  hud_layout_hook = {};
}

#ifdef DETROIT_EFFECTS_ADDON
// ---- Ultrawide reticle fix (Dec 6 2026; Benik3's report, the author: "hud is still offset when aiming") ----
// The clue scan's amber reticle and the lock frames on the clues are drawn by the HUD's Flash movie. The function
// found below (RVA 0xB4CC00 in the Epic build) hands the movie's ActionScript "QDF_update" the lock zone's centre
// (+0x84 / +0x88) and up to 16 clue points (entry +0x8 / +0xC), all in NDC (x right, y up, -1..1). The movie turns
// them into 16:9 stage units (640 + x * 640, 360 - y * 360), but our widened stage is half-extent / 0.5 times larger
// in both directions and starts at the top of the screen, so on ultrawide the points land pulled toward the centre in
// x and squashed toward the top in y (3440x1440: the reticle at y 575 instead of 778 at Vanilla 16:9, where it lines
// up). For that one call the hook hands the movie x * s and 1 - (1 - y) * s (s = half-extent / 0.5) and then puts the
// game's values back. The game's own lock test runs before this call on its own values and is not changed. Inactive
// at half-extent 0.5 (16:9 screens, Aspect Ratio = Vanilla 16:9). Found by its code bytes (exactly one match, call
// targets left open), so it also installs on the Steam build if that function is the same; checked on Epic only.
namespace reticle_fix {
constexpr std::size_t kZoneX = 0x84u;
constexpr std::size_t kZoneY = 0x88u;
constexpr std::size_t kEntries = 0x90u;     // pointer to an array of entry pointers
constexpr std::size_t kEntryCount = 0x98u;  // count * 2 (the low bit is a flag)
constexpr std::uint32_t kMaxEntries = 16u;  // the game hands the movie at most 16
constexpr std::size_t kEntryX = 0x8u;
constexpr std::size_t kEntryY = 0xCu;
// The game sends the values only when both are set (the movie is set up and shown); otherwise it starts the movie.
constexpr std::size_t kMovieReady = 0x240u;
constexpr std::size_t kMovieShown = 0x241u;
constexpr std::uint32_t kLogLimit = 12u;
constexpr std::uint32_t kEntriesLogged = 4u;
// The function's first 470 bytes (to the end of its clue loop); ?? = call targets, which differ between builds.
constexpr std::string_view kPattern =
    "40 53 57 48 83 EC 28 80 B9 A0 00 00 00 00 48 8B F9 74 30 48 83 B9 00 02 00 00 00 75 0C 48 81 C1 "
    "20 01 00 00 E8 ?? ?? ?? ?? 48 8B 87 00 02 00 00 48 85 C0 0F 84 08 02 00 00 48 83 B8 88 00 00 00 "
    "00 EB 08 48 83 B9 08 02 00 00 00 0F 84 F0 01 00 00 0F B6 87 40 02 00 00 84 C0 0F 84 A1 01 00 00 "
    "80 BF 41 02 00 00 00 0F 84 90 01 00 00 F3 0F 10 97 84 00 00 00 48 8B 97 10 02 00 00 48 89 74 24 "
    "48 48 8D B7 20 02 00 00 48 8B CE 4C 89 74 24 50 4C 89 7C 24 20 E8 ?? ?? ?? ?? 48 8B 97 10 02 00 "
    "00 48 8B CE F3 0F 10 97 88 00 00 00 48 83 C2 50 E8 ?? ?? ?? ?? 48 8B 97 10 02 00 00 45 33 F6 45 "
    "8B C6 48 8B CE 44 38 87 8C 00 00 00 41 0F 95 C0 48 81 C2 A0 00 00 00 E8 ?? ?? ?? ?? 8B 8F 98 00 "
    "00 00 B8 10 00 00 00 48 8B 97 10 02 00 00 D1 E9 3B C8 0F 42 C1 48 81 C2 F0 00 00 00 44 8B C0 44 "
    "8B F8 48 8B CE E8 ?? ?? ?? ?? 4D 85 FF 0F 84 C3 00 00 00 48 89 6C 24 40 BD 05 00 00 00 0F 1F 00 "
    "48 8B 87 90 00 00 00 48 8B CE 4A 8B 1C F0 8D 45 FF 48 8D 14 80 48 C1 E2 04 48 03 97 10 02 00 00 "
    "44 8B 03 E8 ?? ?? ?? ?? F3 0F 10 53 08 48 8B CE 8B C5 48 8D 14 80 48 C1 E2 04 48 03 97 10 02 00 "
    "00 E8 ?? ?? ?? ?? F3 0F 10 53 0C 8D 45 01 48 8B CE 48 8D 14 80 48 C1 E2 04 48 03 97 10 02 00 00 "
    "E8 ?? ?? ?? ?? F3 0F 10 53 10 8D 45 02 48 8B CE 48 8D 14 80 48 C1 E2 04 48 03 97 10 02 00 00 E8 "
    "?? ?? ?? ?? 44 8B 43 04 8D 45 03 48 8B CE 48 8D 14 80 48 C1 E2 04 48 03 97 10 02 00 00 E8 ?? ?? "
    "?? ?? 83 C5 05 49 FF C6 4D 3B F7 0F 8C 4F FF FF FF 48 8B 6C 24 40";
constexpr std::size_t kPatternSize = 470u;

// The game passes only the HUD object (rcx); the other registers and the return value are passed through untouched.
using UpdateFn = std::uintptr_t (*)(std::uint8_t* hud, void* arg2, void* arg3, void* arg4);
UpdateFn original_update = nullptr;
std::atomic_uint32_t lines_logged = 0u;
std::atomic_uint32_t logged_scale_bits = 0u;  // the scale of the last "lock zone" line
std::atomic_bool logged_entries = false;

std::vector<ultrawide::PatternByte> ParsePattern(std::string_view text) {
  const auto nibble = [](char c) -> int {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
  };
  std::vector<ultrawide::PatternByte> bytes;
  for (std::size_t index = 0; index + 1u < text.size();) {
    if (text[index] == ' ') {
      ++index;
      continue;
    }
    if (text[index] == '?' && text[index + 1u] == '?') {
      bytes.push_back({.value = 0u, .wildcard = true});
    } else {
      const int high = nibble(text[index]);
      const int low = nibble(text[index + 1u]);
      if (high < 0 || low < 0) return {};
      bytes.push_back({.value = static_cast<std::uint8_t>(high * 16 + low)});
    }
    index += 2u;
  }
  return bytes;
}

// half-extent / 0.5 while the ultrawide HUD widening is on, otherwise 1.
float Scale() {
  auto* runtime_data = ultrawide_runtime_data.load(std::memory_order_acquire);
  if (runtime_data == nullptr) return 1.f;
  const float half_extent =
      std::bit_cast<float>(static_cast<std::uint32_t>(runtime_data->ui_half_extent_bits));
  if (!(half_extent > ultrawide::kNativeUiHalfExtent + 1e-4f) || !(half_extent < 4.f)) return 1.f;
  return half_extent / ultrawide::kNativeUiHalfExtent;
}

void Log(reshade::log::level level, const std::string& text) {
  reshade::log::message(level, ("Detroit reticle fix: " + text).c_str());
}

struct SavedValue {
  float* field = nullptr;
  std::uint32_t original_bits = 0u;
  std::uint32_t written_bits = 0u;
};

std::uintptr_t UpdateHook(std::uint8_t* hud, void* arg2, void* arg3, void* arg4) {
  const float scale = Scale();
  if (hud == nullptr || !(scale > 1.0001f) || hud[kMovieReady] == 0u || hud[kMovieShown] == 0u) {
    return original_update(hud, arg2, arg3, arg4);
  }

  std::array<SavedValue, 2u * (kMaxEntries + 1u)> saved = {};
  std::size_t saved_count = 0u;
  const auto change = [&saved, &saved_count](float* field, float value) {
    saved[saved_count++] = {
        .field = field,
        .original_bits = std::bit_cast<std::uint32_t>(*field),
        .written_bits = std::bit_cast<std::uint32_t>(value),
    };
    *field = value;
  };
  // Returns false when the point is not a finite pair (then it is left alone).
  const auto scale_point = [&change, scale](std::uint8_t* base, std::size_t x_offset, std::size_t y_offset) {
    auto* x = reinterpret_cast<float*>(base + x_offset);
    auto* y = reinterpret_cast<float*>(base + y_offset);
    const float old_x = *x;
    const float old_y = *y;
    if (!std::isfinite(old_x) || !std::isfinite(old_y)) return false;
    change(x, old_x * scale);
    change(y, 1.f - (1.f - old_y) * scale);
    return true;
  };

  const float zone_x = *reinterpret_cast<const float*>(hud + kZoneX);
  const float zone_y = *reinterpret_cast<const float*>(hud + kZoneY);
  (void)scale_point(hud, kZoneX, kZoneY);

  struct LoggedEntry {
    std::int32_t id = 0;
    std::int32_t state = 0;
    float x = 0.f;
    float y = 0.f;
  };
  std::array<LoggedEntry, kEntriesLogged> logged = {};
  std::uint32_t logged_count = 0u;
  auto* const* entries = *reinterpret_cast<std::uint8_t* const* const*>(hud + kEntries);
  const std::uint32_t count =
      std::min(*reinterpret_cast<const std::uint32_t*>(hud + kEntryCount) >> 1u, kMaxEntries);
  if (entries != nullptr) {
    for (std::uint32_t index = 0; index < count; ++index) {
      auto* entry = entries[index];
      if (entry == nullptr || std::find(entries, entries + index, entry) != entries + index) continue;
      const LoggedEntry before = {
          .id = *reinterpret_cast<const std::int32_t*>(entry),
          .state = *reinterpret_cast<const std::int32_t*>(entry + 4u),
          .x = *reinterpret_cast<const float*>(entry + kEntryX),
          .y = *reinterpret_cast<const float*>(entry + kEntryY),
      };
      if (scale_point(entry, kEntryX, kEntryY) && logged_count < kEntriesLogged) logged[logged_count++] = before;
    }
  }

  // Log: the lock zone each time the scale changes, and the first clue points once.
  const auto scale_bits = std::bit_cast<std::uint32_t>(scale);
  if (logged_scale_bits.load(std::memory_order_relaxed) != scale_bits
      && lines_logged.load(std::memory_order_relaxed) < kLogLimit) {
    logged_scale_bits.store(scale_bits, std::memory_order_relaxed);
    lines_logged.fetch_add(1u, std::memory_order_relaxed);
    Log(reshade::log::level::info,
        std::format("active, scale {:.4f}: the movie gets the lock zone centre ({:.4f}, {:.4f}) as ({:.4f}, {:.4f}) "
                    "(on a 1440-high screen the reticle should sit at y {:.0f}); {} clue points this frame.",
                    scale, zone_x, zone_y, zone_x * scale, 1.f - (1.f - zone_y) * scale,
                    (0.5f - zone_y * 0.5f) * 1440.f, count));
  }
  if (logged_count > 0u && !logged_entries.exchange(true, std::memory_order_relaxed)) {
    std::string text = std::format("first clue points (scale {:.4f}):", scale);
    for (std::uint32_t index = 0; index < logged_count; ++index) {
      const auto& entry = logged[index];
      text += std::format(" [id {} state {}: ({:.4f}, {:.4f}) as ({:.4f}, {:.4f})]", entry.id, entry.state,
                          entry.x, entry.y, entry.x * scale, 1.f - (1.f - entry.y) * scale);
    }
    Log(reshade::log::level::info, text);
  }

  const auto result = original_update(hud, arg2, arg3, arg4);
  // Put the game's values back, unless something wrote a new one meanwhile.
  for (std::size_t index = saved_count; index-- > 0u;) {
    if (std::bit_cast<std::uint32_t>(*saved[index].field) == saved[index].written_bits) {
      *saved[index].field = std::bit_cast<float>(saved[index].original_bits);
    }
  }
  return result;
}

// Once, at start, before the game draws. A refusal leaves the HUD as it was.
void Install() {
  if (original_update != nullptr) return;
  const auto refuse = [](const std::string& reason) { Log(reshade::log::level::warning, "not installed: " + reason); };
  auto* base = reinterpret_cast<std::uint8_t*>(GetModuleHandleW(nullptr));
  if (base == nullptr) return;
  const auto* dos_header = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
  if (dos_header->e_magic != IMAGE_DOS_SIGNATURE) return;
  const auto* nt_headers = reinterpret_cast<const IMAGE_NT_HEADERS64*>(base + dos_header->e_lfanew);
  if (nt_headers->Signature != IMAGE_NT_SIGNATURE
      || nt_headers->OptionalHeader.Magic != IMAGE_NT_OPTIONAL_HDR64_MAGIC) {
    return;
  }
  std::span<const std::uint8_t> text;
  const auto* section = IMAGE_FIRST_SECTION(nt_headers);
  for (std::uint16_t index = 0; index < nt_headers->FileHeader.NumberOfSections; ++index) {
    if (std::memcmp(section[index].Name, ".text", 5u) != 0) continue;
    text = std::span<const std::uint8_t>(base + section[index].VirtualAddress, section[index].Misc.VirtualSize);
    break;
  }
  if (text.empty()) {
    refuse("the game's code section was not found.");
    return;
  }
  const auto pattern = ParsePattern(kPattern);
  if (pattern.size() != kPatternSize) {
    refuse("the code signature is malformed.");
    return;
  }
  const auto matches = ultrawide::FindPatternMatches(text, pattern);
  if (matches.size() != 1u) {
    refuse(std::format("the HUD movie call matched {} times in the game's code, expected 1.", matches.size()));
    return;
  }
  auto* function = const_cast<std::uint8_t*>(text.data()) + matches.front();
  original_update = reinterpret_cast<UpdateFn>(function);
  if (DetourTransactionBegin() != NO_ERROR) {
    original_update = nullptr;
    refuse("the hook could not be placed.");
    return;
  }
  const bool ok =
      DetourUpdateThread(GetCurrentThread()) == NO_ERROR
      && DetourAttach(reinterpret_cast<PVOID*>(&original_update), reinterpret_cast<PVOID>(&UpdateHook)) == NO_ERROR;
  if (!ok || DetourTransactionCommit() != NO_ERROR) {
    if (!ok) (void)DetourTransactionAbort();
    original_update = nullptr;
    refuse("the hook could not be placed.");
    return;
  }
  Log(reshade::log::level::info,
      std::format("installed (HUD movie call at RVA 0x{:X}; acts only while the ultrawide HUD is widened).",
                  static_cast<std::uintptr_t>(function - base)));
}
}  // namespace reticle_fix
#endif

#if defined(DETROIT_EFFECTS_ADDON) && defined(DETROIT_TEST_TOOLS)
// ---- Aim test 3 (Dec 6 2026; TEST BUILD ONLY since 1.0.1; the author: "the lower the resolution scale, the less the
// HUD matches where you need to aim") ----
// Test 2 showed the aim is always the plain screen centre, and that the lock frame and clue markers are not HUD layout
// pieces. The game places them from "Get screen position" (script command VceGetScreenPosition, and HUD code): the
// function at RVA 0x85C390 takes a world point through the camera's view (camera object +0x80) and the projection rows
// at camera +0x300..+0x33C, divides by w and returns NDC x, y, z and an on-screen flag. The camera comes from RVA
// 0x9CB690, which it calls; a second hook notes that result on the same thread only. Per caller, this logs the NDC the
// game got, the projection it used, and the same world point projected with the render camera of the last upscaled
// frame (dlss/aim_probe.hpp). If the two NDCs differ, the HUD uses a camera the picture was not drawn with. Logs only;
// changes nothing. Epic build only (hash of both functions).
namespace screen_probe {
constexpr std::uint32_t kEpicTimestamp = 0x64DD157Eu;
constexpr std::uint32_t kEpicImageSize = 0x0388F000u;
constexpr std::size_t kProjectRva = 0x85C390u;
constexpr std::size_t kProjectSize = 0x2E7u;  // through its last ret (RVA 0x85C676)
constexpr std::uint64_t kProjectHash = 0x378D28C485E09CA8ull;
constexpr std::size_t kCameraRva = 0x9CB690u;
constexpr std::size_t kCameraSize = 0x5Fu;  // through its last ret (RVA 0x9CB6EE)
constexpr std::uint64_t kCameraHash = 0x3F82EDD42D1FDF4Dull;
// Four rows of four floats: clip = (view.x, view.y, view.z, 1) times these rows (row vector on the left).
constexpr std::size_t kCameraProjection = 0x300u;
// Log: each caller's first call, then again when its projection moved by kProjectionChange in any element or
// kCallerRelogMs passed, up to kLogLimit lines and kMaxCallers callers.
constexpr std::uint32_t kLogLimit = 200u;
constexpr std::size_t kMaxCallers = 24u;
constexpr std::uint64_t kCallerRelogMs = 3000u;
constexpr float kProjectionChange = 0.01f;

using ProjectFn = bool (*)(void* object, std::int32_t index, const float* world, float* out, std::uint8_t* on_screen);
using CameraFn = std::uint8_t* (*)(void* object);
ProjectFn original_project = nullptr;
CameraFn original_camera = nullptr;
std::uintptr_t module_base = 0u;
thread_local bool t_inside = false;
thread_local std::uint8_t* t_camera = nullptr;

struct CallerState {
  std::uintptr_t rva = 0u;
  std::uint64_t calls = 0u;
  std::uint64_t last_log_ms = 0u;
  std::array<float, 16> last_projection = {};
};
std::mutex mutex;
std::vector<CallerState> callers;  // guarded by mutex
std::uint32_t lines_logged = 0u;   // guarded by mutex
std::atomic_bool log_full = false;  // kLogLimit reached: later calls skip the lock

std::uint64_t Hash(const std::uint8_t* bytes, std::size_t size) {
  std::uint64_t hash = 0xCBF29CE484222325ull;
  for (std::size_t index = 0; index < size; ++index) {
    hash ^= bytes[index];
    hash *= 0x100000001B3ull;
  }
  return hash;
}

// Column-major matrix for column vectors: element (row, column) = m[column * 4 + row].
std::array<float, 4> Transform(const std::array<float, 16>& m, const std::array<float, 4>& v) {
  std::array<float, 4> result = {};
  for (std::size_t row = 0; row < 4u; ++row) {
    result[row] = m[row] * v[0] + m[4u + row] * v[1] + m[8u + row] * v[2] + m[12u + row] * v[3];
  }
  return result;
}

std::string Floats(const float* values, std::size_t count) {
  std::string text;
  for (std::size_t index = 0; index < count; ++index) {
    text += std::format("{}{:.4f}", index == 0u ? "" : " ", values[index]);
  }
  return text;
}

void Note(std::uintptr_t return_address, const float* world, const float* out, const std::uint8_t* on_screen,
          bool result, const std::uint8_t* camera) {
  if (!result || world == nullptr || out == nullptr || camera == nullptr) return;
  if (log_full.load(std::memory_order_relaxed)) return;
  std::array<float, 16> projection = {};
  std::memcpy(projection.data(), camera + kCameraProjection, sizeof(projection));
  const std::uintptr_t rva = return_address - module_base;
  const std::uint64_t now = GetTickCount64();

  std::scoped_lock lock(mutex);
  if (lines_logged >= kLogLimit) {
    log_full.store(true, std::memory_order_relaxed);
    return;
  }
  auto caller = std::find_if(callers.begin(), callers.end(),
                             [rva](const CallerState& state) { return state.rva == rva; });
  const char* why = "first call";
  if (caller == callers.end()) {
    if (callers.size() >= kMaxCallers) return;
    callers.push_back({.rva = rva});
    caller = callers.end() - 1;
  } else {
    float largest = 0.f;
    for (std::size_t index = 0; index < projection.size(); ++index) {
      largest = (std::max)(largest, std::abs(projection[index] - caller->last_projection[index]));
    }
    ++caller->calls;
    if (largest >= kProjectionChange) {
      why = "projection changed";
    } else if (now - caller->last_log_ms >= kCallerRelogMs) {
      why = "periodic";
    } else {
      return;
    }
  }
  if (caller->calls == 0u) caller->calls = 1u;
  caller->last_log_ms = now;
  caller->last_projection = projection;
  ++lines_logged;

  std::string render_text = "render camera: none yet";
  const auto render = renodx::games::detroitbecomehuman::dlss::aim_probe::Copy();
  if (render.valid) {
    const auto view_point = Transform(render.view, {world[0], world[1], world[2], 1.f});
    const auto clip = Transform(render.projection, view_point);
    const std::string ndc_text =
        std::abs(clip[3]) > 1e-6f
            ? std::format("{:.4f} {:.4f} {:.4f}", clip[0] / clip[3], clip[1] / clip[3], clip[2] / clip[3])
            : std::string("w 0");
    render_text = std::format(
        "render camera (frame {}, {}x{}, jitter {:.3f} {:.3f}): same point NDC {}, view {}, projection columns {}",
        render.count, render.render_width, render.render_height, render.jitter_x, render.jitter_y, ndc_text,
        Floats(view_point.data(), 3u), Floats(render.projection.data(), 16u));
  }
  reshade::log::message(
      reshade::log::level::info,
      std::format(
          "Detroit aim probe: screen position for caller RVA 0x{:X} ({}, call {}): world {} -> NDC {} (on screen {}); "
          "game camera projection rows {}; {}.",
          rva, why, caller->calls, Floats(world, 3u), Floats(out, 3u),
          on_screen != nullptr ? (*on_screen != 0u ? "yes" : "no") : "not asked", Floats(projection.data(), 16u),
          render_text)
          .c_str());
}

// ---- Aim test 4 (Dec 6 2026; TEST ONLY, remove before release; the author: "add the test 4 build for the hud") ----
// Test 3 showed the game's NDC is right and the offset comes from how the HUD maps NDC onto our widened stage. Every
// successful call is kept in a ring (caller, world point, NDC, on-screen flag, time). When ReShade saves a screenshot
// (Print Screen), the points of the last kShotWindowMs are logged once per caller and world point, with the pixel
// each would land on if drawn straight from NDC (x right, y up). Matching the markers in the PNG to those lines gives
// the HUD's real mapping in x and y.
constexpr std::size_t kShotRing = 2048u;
constexpr std::uint64_t kShotWindowMs = 250u;
constexpr std::size_t kShotLines = 150u;
constexpr std::uint32_t kShotLimit = 5u;

struct Shot {
  std::uintptr_t rva = 0u;
  std::uint64_t tick_ms = 0u;
  std::array<float, 3> world = {};
  std::array<float, 3> ndc = {};
  std::int32_t on_screen = -1;  // -1 = not asked
};
std::mutex shot_mutex;
std::array<Shot, kShotRing> shots = {};  // guarded by shot_mutex
std::size_t shot_next = 0u;              // guarded by shot_mutex
std::size_t shot_count = 0u;             // guarded by shot_mutex
std::atomic<std::uint32_t> screenshots_logged{0u};

void Remember(std::uintptr_t return_address, const float* world, const float* out, const std::uint8_t* on_screen,
              bool result) {
  if (!result || world == nullptr || out == nullptr) return;
  if (screenshots_logged.load(std::memory_order_relaxed) >= kShotLimit) return;
  Shot shot;
  shot.rva = return_address - module_base;
  shot.tick_ms = GetTickCount64();
  shot.world = {world[0], world[1], world[2]};
  shot.ndc = {out[0], out[1], out[2]};
  shot.on_screen = on_screen != nullptr ? (*on_screen != 0u ? 1 : 0) : -1;
  std::scoped_lock lock(shot_mutex);
  shots[shot_next] = shot;
  shot_next = (shot_next + 1u) % kShotRing;
  shot_count = (std::min)(shot_count + 1u, kShotRing);
}

// ReShade saved a screenshot (its present thread).
void OnScreenshot(reshade::api::effect_runtime* runtime, const char* path) {
  const std::uint32_t number = screenshots_logged.fetch_add(1u, std::memory_order_relaxed) + 1u;
  if (number > kShotLimit) return;
  std::uint32_t width = 0u;
  std::uint32_t height = 0u;
  if (runtime != nullptr) runtime->get_screenshot_width_and_height(&width, &height);
  std::vector<Shot> window;
  {
    std::scoped_lock lock(shot_mutex);
    const std::uint64_t now = GetTickCount64();
    window.reserve(shot_count);
    for (std::size_t age = 0u; age < shot_count; ++age) {  // newest first
      const Shot& shot = shots[(shot_next + kShotRing - 1u - age) % kShotRing];
      if (shot.tick_ms + kShotWindowMs < now) break;
      window.push_back(shot);
    }
  }
  std::vector<Shot> points;  // the newest call per caller and world point
  for (const Shot& shot : window) {
    const bool seen = std::any_of(points.begin(), points.end(), [&shot](const Shot& kept) {
      return kept.rva == shot.rva && kept.world == shot.world;
    });
    if (!seen) points.push_back(shot);
  }
  std::sort(points.begin(), points.end(), [](const Shot& a, const Shot& b) {
    if (a.rva != b.rva) return a.rva < b.rva;
    if (a.ndc[1] != b.ndc[1]) return a.ndc[1] > b.ndc[1];
    return a.ndc[0] < b.ndc[0];
  });
  std::string callers_text;
  for (const Shot& point : points) {
    const std::string name = std::format("0x{:X}", point.rva);
    if (callers_text.find(name) == std::string::npos) callers_text += (callers_text.empty() ? "" : " ") + name;
  }
  reshade::log::message(
      reshade::log::level::info,
      std::format("Detroit aim test 4: screenshot {} ({}), {}x{}: {} points projected in the last {} ms ({} calls), "
                  "callers {}.",
                  number, path != nullptr ? path : "no path", width, height, points.size(), kShotWindowMs,
                  window.size(), callers_text.empty() ? "none" : callers_text)
          .c_str());
  const std::size_t shown = (std::min)(points.size(), kShotLines);
  for (std::size_t index = 0u; index < shown; ++index) {
    const Shot& point = points[index];
    const float pixel_x = (point.ndc[0] * 0.5f + 0.5f) * static_cast<float>(width);
    const float pixel_y = (0.5f - point.ndc[1] * 0.5f) * static_cast<float>(height);
    reshade::log::message(
        reshade::log::level::info,
        std::format("Detroit aim test 4: screenshot {} point {}: caller RVA 0x{:X}, world {} -> NDC {} (on screen {}), "
                    "{} ms before; straight from NDC at pixel ({:.0f}, {:.0f}).",
                    number, index + 1u, point.rva, Floats(point.world.data(), 3u), Floats(point.ndc.data(), 3u),
                    point.on_screen < 0 ? "not asked" : (point.on_screen != 0 ? "yes" : "no"),
                    GetTickCount64() - point.tick_ms, pixel_x, pixel_y)
            .c_str());
  }
  if (points.size() > shown) {
    reshade::log::message(reshade::log::level::info,
                          std::format("Detroit aim test 4: screenshot {}: {} more points not logged.", number,
                                      points.size() - shown)
                              .c_str());
  }
}

std::uint8_t* CameraHook(void* object) {
  auto* camera = original_camera(object);
  if (t_inside) t_camera = camera;
  return camera;
}

bool ProjectHook(void* object, std::int32_t index, const float* world, float* out, std::uint8_t* on_screen) {
  const auto return_address = reinterpret_cast<std::uintptr_t>(__builtin_return_address(0));
  t_inside = true;
  t_camera = nullptr;
  const bool result = original_project(object, index, world, out, on_screen);
  t_inside = false;
  Remember(return_address, world, out, on_screen, result);  // test 4
  Note(return_address, world, out, on_screen, result, t_camera);
  return result;
}

// Once, at start, before the game draws. A refusal leaves the game as it is.
void Install() {
  if (original_project != nullptr) return;
  const auto refuse = [](const char* reason) {
    reshade::log::message(reshade::log::level::warning,
                          (std::string("Detroit aim probe: not installed: ") + reason).c_str());
  };
  auto* base = reinterpret_cast<std::uint8_t*>(GetModuleHandleW(nullptr));
  if (base == nullptr) return;
  const auto* dos_header = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
  if (dos_header->e_magic != IMAGE_DOS_SIGNATURE) return;
  const auto* nt_headers = reinterpret_cast<const IMAGE_NT_HEADERS64*>(base + dos_header->e_lfanew);
  if (nt_headers->Signature != IMAGE_NT_SIGNATURE || nt_headers->FileHeader.TimeDateStamp != kEpicTimestamp
      || nt_headers->OptionalHeader.SizeOfImage != kEpicImageSize) {
    refuse("only the Epic build of the game is known.");
    return;
  }
  if (Hash(base + kProjectRva, kProjectSize) != kProjectHash || Hash(base + kCameraRva, kCameraSize) != kCameraHash) {
    refuse("the game's screen position code differs from the known build.");
    return;
  }
  module_base = reinterpret_cast<std::uintptr_t>(base);
  original_project = reinterpret_cast<ProjectFn>(base + kProjectRva);
  original_camera = reinterpret_cast<CameraFn>(base + kCameraRva);
  if (DetourTransactionBegin() != NO_ERROR) {
    original_project = nullptr;
    original_camera = nullptr;
    refuse("the hook could not be placed.");
    return;
  }
  const bool ok =
      DetourUpdateThread(GetCurrentThread()) == NO_ERROR
      && DetourAttach(reinterpret_cast<PVOID*>(&original_camera), reinterpret_cast<PVOID>(&CameraHook)) == NO_ERROR
      && DetourAttach(reinterpret_cast<PVOID*>(&original_project), reinterpret_cast<PVOID>(&ProjectHook)) == NO_ERROR;
  if (!ok || DetourTransactionCommit() != NO_ERROR) {
    if (!ok) (void)DetourTransactionAbort();
    original_project = nullptr;
    original_camera = nullptr;
    refuse("the hook could not be placed.");
    return;
  }
  renodx::games::detroitbecomehuman::dlss::aim_probe::g_wanted.store(true, std::memory_order_relaxed);
  reshade::register_event<reshade::addon_event::reshade_screenshot>(OnScreenshot);  // test 4
  reshade::log::message(reshade::log::level::info,
                        "Detroit aim probe: installed (screen position function RVA 0x85C390, camera RVA 0x9CB690); "
                        "test 4: a ReShade screenshot logs the points of the last 250 ms.");
}
}  // namespace screen_probe
#endif

bool InstallUltrawidePatch() {
  std::scoped_lock lock(ultrawide_patch_mutex);
  if (ultrawide_installed.load(std::memory_order_acquire)) return true;
  if (ultrawide_patch.active_patches[ultrawide::kAspectPatchIndex]
      || ultrawide_patch.active_patches[ultrawide::kUiPatchIndex]) {
    LogUltrawide(
        reshade::log::level::error,
        "a previous partial patch is still active; refusing another installation attempt.");
    return false;
  }

  const auto module = GetSupportedMainModuleText();
  if (!module.has_value()) {
    LogUltrawide(reshade::log::level::error, "supported main-module layout was not found.");
    return false;
  }

  const auto& aspect_spec = *module->build->aspect;
  const auto& ui_spec = *module->build->ui;
  auto* aspect_pattern = FindUniquePattern(
      module.value(), aspect_spec.pattern, "aspect getter");
  auto* ui_pattern = FindUniquePattern(
      module.value(), ui_spec.pattern, "UI half-extent");
  if (aspect_pattern == nullptr || ui_pattern == nullptr) return false;

  auto* aspect_getter =
      aspect_pattern + aspect_spec.instruction_offset;
  auto* ui_half_extent_load =
      ui_pattern + ui_spec.instruction_offset;
  if (std::memcmp(
          aspect_getter,
          aspect_spec.instruction.data(),
          aspect_spec.instruction.size())
          != 0
      || std::memcmp(
             ui_half_extent_load,
             ui_spec.instruction.data(),
             ui_spec.instruction.size())
             != 0) {
    LogUltrawide(reshade::log::level::error, "instruction validation failed.");
    return false;
  }

  UltrawidePatchState candidate;
  candidate.displacement_addresses[ultrawide::kAspectPatchIndex] =
      aspect_getter + aspect_spec.displacement_offset;
  candidate.displacement_addresses[ultrawide::kUiPatchIndex] =
      ui_half_extent_load + ui_spec.displacement_offset;
  std::memcpy(
      &candidate.original_displacements[ultrawide::kAspectPatchIndex],
      candidate.displacement_addresses[ultrawide::kAspectPatchIndex],
      sizeof(std::int32_t));
  std::memcpy(
      &candidate.original_displacements[ultrawide::kUiPatchIndex],
      candidate.displacement_addresses[ultrawide::kUiPatchIndex],
      sizeof(std::int32_t));
  const auto aspect_original_target = reinterpret_cast<std::uintptr_t>(
                                          aspect_getter
                                          + aspect_spec.instruction.size())
                                      + candidate.original_displacements[ultrawide::kAspectPatchIndex];
  const auto ui_original_target = reinterpret_cast<std::uintptr_t>(
                                      ui_half_extent_load
                                      + ui_spec.instruction.size())
                                  + candidate.original_displacements[ultrawide::kUiPatchIndex];
  if (aspect_original_target
          != reinterpret_cast<std::uintptr_t>(module->module_base)
                 + aspect_spec.expected_original_target_rva
      || ui_original_target
             != reinterpret_cast<std::uintptr_t>(module->module_base)
                    + ui_spec.expected_original_target_rva) {
    LogUltrawide(
        reshade::log::level::error,
        std::format("original RIP targets do not match {}; aspect fix was refused.", module->build->name));
    return false;
  }

  auto* runtime_data = static_cast<UltrawideRuntimeData*>(AllocateNearPatchData(
      module.value(),
      reinterpret_cast<std::uintptr_t>(
          aspect_getter + aspect_spec.instruction.size()),
      reinterpret_cast<std::uintptr_t>(
          ui_half_extent_load + ui_spec.instruction.size())));
  if (runtime_data == nullptr) {
    LogUltrawide(reshade::log::level::error, "could not allocate RIP-relative runtime data.");
    return false;
  }

  candidate.runtime_data = runtime_data;
  ultrawide_runtime_data.store(runtime_data, std::memory_order_release);
  RefreshUltrawideValues();

  const auto aspect_displacement = ultrawide::CalculateRipDisplacement(
      reinterpret_cast<std::uintptr_t>(
          aspect_getter + aspect_spec.instruction.size()),
      reinterpret_cast<std::uintptr_t>(&runtime_data->aspect_ratio_bits));
  const auto ui_displacement = ultrawide::CalculateRipDisplacement(
      reinterpret_cast<std::uintptr_t>(
          ui_half_extent_load + ui_spec.instruction.size()),
      reinterpret_cast<std::uintptr_t>(&runtime_data->ui_half_extent_bits));
  if (!aspect_displacement.has_value() || !ui_displacement.has_value()) {
    ultrawide_runtime_data.store(nullptr, std::memory_order_release);
    LogUltrawide(reshade::log::level::error, "allocated data is outside RIP-relative range.");
    return false;
  }

  candidate.redirected_displacements[ultrawide::kAspectPatchIndex] =
      aspect_displacement.value();
  candidate.redirected_displacements[ultrawide::kUiPatchIndex] =
      ui_displacement.value();

  const auto apply = [&candidate](std::size_t index) {
    return AtomicWriteRipDisplacement(
        candidate.displacement_addresses[index],
        candidate.original_displacements[index],
        candidate.redirected_displacements[index],
        candidate.original_protections[index]);
  };
  const auto restore = [&candidate](std::size_t index) {
    return AtomicWriteRipDisplacement(
        candidate.displacement_addresses[index],
        candidate.redirected_displacements[index],
        candidate.original_displacements[index],
        candidate.original_protections[index]);
  };

  if (!ultrawide::ApplyPatchTransaction(apply, restore, candidate.active_patches)) {
    const bool rollback_complete =
        !candidate.active_patches[ultrawide::kAspectPatchIndex]
        && !candidate.active_patches[ultrawide::kUiPatchIndex];
    if (rollback_complete) {
      ultrawide_runtime_data.store(nullptr, std::memory_order_release);
    } else {
      ForceUltrawideRuntimeVanilla();
      ultrawide_patch = candidate;
      LogUltrawide(
          reshade::log::level::error,
          "installation rollback was incomplete; remaining redirect points to safe vanilla values.");
    }
    return false;
  }

  ultrawide_patch = candidate;
  ultrawide_force_vanilla.store(false, std::memory_order_release);
  RefreshUltrawideValues();
  ultrawide_installed.store(true, std::memory_order_release);
  const auto width = output_width.load(std::memory_order_relaxed);
  const auto height = output_height.load(std::memory_order_relaxed);
  const auto values = ultrawide::CalculateActiveValues(
      width,
      height,
      aspect_ratio_enabled.load(std::memory_order_relaxed));
  LogUltrawide(
      reshade::log::level::info,
      std::format(
          "automatic override installed for {}: swapchain {}x{}, scene aspect {:.6f}, Scaleform half-extent {:.6f}, mode {}.",
          module->build->name,
          width,
          height,
          values.aspect_ratio,
          values.ui_half_extent,
          aspect_ratio_enabled.load(std::memory_order_relaxed) ? "Auto" : "Vanilla 16:9"));
  InstallHudLayoutHook(module.value(), ui_half_extent_load);
  return true;
}

void RestoreUltrawidePatch() {
  std::scoped_lock lock(ultrawide_patch_mutex);
  RestoreHudLayoutHook();
  if (!ultrawide_patch.active_patches[ultrawide::kAspectPatchIndex]
      && !ultrawide_patch.active_patches[ultrawide::kUiPatchIndex]) {
    return;
  }

  ForceUltrawideRuntimeVanilla();

  const auto restore = [](std::size_t index) {
    return AtomicWriteRipDisplacement(
        ultrawide_patch.displacement_addresses[index],
        ultrawide_patch.redirected_displacements[index],
        ultrawide_patch.original_displacements[index],
        ultrawide_patch.original_protections[index]);
  };
  const bool restored = ultrawide::RestorePatchTransaction(
      restore, ultrawide_patch.active_patches);
  ultrawide_installed.store(false, std::memory_order_release);
  if (!restored) {
    LogUltrawide(
        reshade::log::level::error,
        "one or more original displacements could not be restored; safe vanilla data remains allocated.");
    return;
  }

  ultrawide_runtime_data.store(nullptr, std::memory_order_release);
  ultrawide_force_vanilla.store(false, std::memory_order_release);
  ultrawide_patch = {};
  LogUltrawide(
      reshade::log::level::info,
      "original scene aspect and Scaleform projection instructions restored.");
}

ShaderInjectData shader_injection;
std::atomic_bool ui_path_seen = false;
