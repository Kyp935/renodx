// The public API (rt_poc.hpp): reflections, settings and switches, test-build diagnostics.
// Part of rt_poc.cpp: included at its original place inside it (rebuild Phase 2, Dec 11 2026: the code
// was moved unchanged, in the same order; not a standalone header).

// ---- Public -------------------------------------------------------------------------------
int ModeAtStartup() {
  static const int mode = [] {
    float value = 0.f;
    (void)ReadConfig("RtPoc", value);
    const int rounded = static_cast<int>(value + 0.5f);
    const int test = rounded < 0 ? 0 : (rounded > 4 ? 4 : rounded);
    if (test != 0) return test;
    // The in-game menu's and the launcher's switch ("Ray-Traced Reflections", experimental): the
    // reflections mode. Read once: ray tracing needs device features asked for at device creation.
    float user = 0.f;
    (void)ReadConfig("RayTracing", user);
    return user >= 0.5f ? 4 : 0;
  }();
  return mode;
}

bool ReflectionsStartedByTestKey() {
  static const bool test = [] {
    float value = 0.f;
    (void)ReadConfig("RtPoc", value);
    return value >= 0.5f;
  }();
  return test;
}

bool ReflectionDeviceReady() { return g_ray_tracing_ready.load(std::memory_order_acquire); }

bool EnabledAtStartup() { return ModeAtStartup() != 0; }
bool DeviceFeaturesWanted() {
  const int mode = ModeAtStartup();
  return mode == 1 || mode == 3 || mode == 4;
}
bool RecordsWanted() { return ModeAtStartup() >= 2; }
bool ReflectionsWanted() { return ModeAtStartup() == 4; }

void NoteTraceTime(double ms) {
  if (!ReflectionsWanted() || !(ms >= 0.0) || ms > 10000.0) return;
  const std::lock_guard lock(g_trace_mutex);
  g_trace_sum_ms += ms;
  g_trace_max_ms = std::max(g_trace_max_ms, ms);
  ++g_trace_count;
  if (ms >= 30.0) ++g_trace_slow;
  g_live_average_ms = g_live_average_ms > 0.0 ? g_live_average_ms * 0.95 + ms * 0.05 : ms;
  const std::uint64_t now = NowMs();
  if (now - g_live_window_start_ms >= 2000u) {
    g_live_previous_peak_ms = g_live_window_peak_ms;
    g_live_window_peak_ms = 0.0;
    g_live_window_start_ms = now;
  }
  g_live_window_peak_ms = std::max(g_live_window_peak_ms, ms);
  if (ms >= 30.0) ++g_live_slow_since_change;
  // Time budget (source check, Dec 1: URTI's refl_ms, "checked every frame on the median of the last 9
  // frames"; one step when over the target by 25 %, back below 65 %, every 30 frames). RtPocBudgetMs,
  // 0 = off (default: the steps change what reflections show). Not during an F7 set.
  static const double budget = [] {
    float value = 0.f;
    (void)ReadConfig("RtPocBudgetMs", value);
    return std::clamp(static_cast<double>(value), 0.0, 100.0);
  }();
  if (budget > 0.0 && ReflectionPassView() != 0 && g_shot_label.load(std::memory_order_relaxed) == 0) {
    g_budget_ring[g_budget_samples % g_budget_ring.size()] = ms;
    ++g_budget_samples;
    if (g_budget_samples >= g_budget_ring.size() && g_budget_samples % 30u == 0u) {
      auto sorted = g_budget_ring;
      std::nth_element(sorted.begin(), sorted.begin() + 4, sorted.end());
      const double median = sorted[4];
      int level = g_budget_level.load(std::memory_order_relaxed);
      if (median > budget * 1.25) {
        level = std::min(level + 1, 3);
      } else if (median < budget * 0.65) {
        level = std::max(level - 1, 0);
      }
      g_budget_level.store(level, std::memory_order_relaxed);
    }
  }
  // Cost-driven ghost budget (URTI v67, see g_ghost_budget_dynamic): every 30 measured frames, -15 % when
  // the mean is over the target by 10 % (from the ghosts actually appended, so it bites at once), +8 %
  // (at least 50) when under 75 % of it. RtPocGhostCostMs (default 0 = off since the cost-limit test; 12
  // before). Not during an F7 set.
  static const double cost_target = [] {
    float value = 0.f;
    (void)ReadConfig("RtPocGhostCostMs", value);
    return std::clamp(static_cast<double>(value), 0.0, 100.0);
  }();
  if (cost_target > 0.0 && ReflectionPassView() != 0 && g_shot_label.load(std::memory_order_relaxed) == 0) {
    g_cost_sum_ms += ms;
    if (++g_cost_samples >= 30u) {
      const double mean = g_cost_sum_ms / static_cast<double>(g_cost_samples);
      g_cost_sum_ms = 0.0;
      g_cost_samples = 0u;
      std::uint32_t budget = g_ghost_budget_dynamic.load(std::memory_order_relaxed);
      if (mean > cost_target * 1.1) {
        const std::uint32_t from =
            std::min(budget, std::max(g_ghosts_last.load(std::memory_order_relaxed), kGhostBudgetMin));
        budget = std::max(kGhostBudgetMin, static_cast<std::uint32_t>(static_cast<double>(from) * 0.85));
      } else if (mean < cost_target * 0.75 && budget < kGhostCells) {
        budget = std::min(kGhostCells, std::max(budget + 50u, static_cast<std::uint32_t>(static_cast<double>(budget) * 1.08)));
      }
      g_ghost_budget_dynamic.store(budget, std::memory_order_relaxed);
    }
  }
  const int label = g_shot_label.load(std::memory_order_relaxed);
  if (label != g_shot_label_seen) {
    g_shot_label_seen = label;
    g_shot_skip = kShotTimingSkip;
  }
  if (label >= 1 && label <= kShotTimingSlots) {
    if (g_shot_skip > 0u) {
      --g_shot_skip;
    } else {
      g_shot_sum_ms[static_cast<std::size_t>(label - 1)] += ms;
      ++g_shot_samples[static_cast<std::size_t>(label - 1)];
    }
  }
}

void SetShotTimingLabel(int label) {
  if (label == 1) {
    const std::lock_guard lock(g_trace_mutex);
    g_shot_sum_ms.fill(0.0);
    g_shot_samples.fill(0u);
  }
  g_shot_label.store(std::clamp(label, 0, kShotTimingSlots), std::memory_order_relaxed);
}

void TakeShotTimings(double* average_ms, std::uint32_t* samples, int count) {
  const std::lock_guard lock(g_trace_mutex);
  for (int i = 0; i < count; ++i) {
    const bool known = i < kShotTimingSlots && g_shot_samples[static_cast<std::size_t>(i)] != 0u;
    samples[i] = i < kShotTimingSlots ? g_shot_samples[static_cast<std::size_t>(i)] : 0u;
    average_ms[i] = known ? g_shot_sum_ms[static_cast<std::size_t>(i)] / static_cast<double>(samples[i]) : -1.0;
  }
}

void SetReflectionViewMode(int mode) {
  (void)ReflectionViewMode();  // the start value (RtPocView) is read first, so it never overrides this
  g_view_mode.store(std::clamp(mode, 0, 2), std::memory_order_relaxed);
  const std::lock_guard lock(g_trace_mutex);
  g_live_slow_since_change = 0u;
}

std::uint32_t ReflectionRayMask() { return g_ray_mask.load(std::memory_order_relaxed); }

LiveTraceInfo LiveTrace() {
  const std::lock_guard lock(g_trace_mutex);
  LiveTraceInfo info;
  info.average_ms = g_live_average_ms;
  info.peak_ms = std::max(g_live_window_peak_ms, g_live_previous_peak_ms);
  info.slow_frames = g_live_slow_since_change;
  return info;
}

int ReflectionViewMode() {
  int mode = g_view_mode.load(std::memory_order_relaxed);
  if (mode < 0) {
    float value = 2.f;  // ray traced (the in-game menu's default; tests set RtPocView)
    (void)ReadConfig("RtPocView", value);
    mode = std::clamp(static_cast<int>(value + 0.5f), 0, 2);
    int expected = -1;
    if (!g_view_mode.compare_exchange_strong(expected, mode)) mode = expected;
  }
  return mode;
}

int ReflectionSplitPercent() {
  static const int split = [] {
    float value = 0.f;
    (void)ReadConfig("RtPocSplit", value);
    return std::clamp(static_cast<int>(value + 0.5f), 0, 100);
  }();
  return split;
}

// ---- The RT reflection pass's own settings and switches ------------------------------------
namespace {
std::atomic<bool> g_effects_on{true};       // ModEffects (addon.cpp SyncSssrSettings)
std::atomic<bool> g_denoise_live{true};     // false while the F7 why map is taken
std::atomic<int> g_pass_debug_view{0};      // live only (the F7 why map)

float ReadPresetValue(const char* key, float fallback) {
  float value = fallback;
  (void)ReadConfig(key, value);
  return value;
}

// The options the in-game menu can change while playing (SetReflectionOption): the ini value at the
// first use, then whatever the menu sets.
constexpr float kOptionUnset = -1.0e30f;
std::atomic<float> g_options[static_cast<int>(ReflectionOption::kCount)] = {
    kOptionUnset, kOptionUnset, kOptionUnset, kOptionUnset, kOptionUnset, kOptionUnset, kOptionUnset, kOptionUnset,
    kOptionUnset, kOptionUnset};
static_assert(static_cast<int>(ReflectionOption::kCount) == 10, "one kOptionUnset per option above");
std::atomic<int> g_label{-1};  // the test label: -1 not read yet, 0 hidden, 1 shown

float LiveOption(ReflectionOption option, const char* key, float fallback) {
  auto& slot = g_options[static_cast<int>(option)];
  float value = slot.load(std::memory_order_relaxed);
  if (!(value > -1.0e29f)) {
    value = ReadPresetValue(key, fallback);
    slot.store(value, std::memory_order_relaxed);
  }
  return value;
}
}  // namespace

void SetEffectsOn(bool on) { g_effects_on.store(on, std::memory_order_relaxed); }

int ReflectionPassView() {
  if (!ReflectionsWanted() || !g_effects_on.load(std::memory_order_relaxed)) return 0;
  return ReflectionViewMode();
}

bool RtSupportPassWanted() {
  if (!ReflectionsWanted() || !g_effects_on.load(std::memory_order_relaxed) || ReflectionViewMode() != 0) return false;
  namespace xegtao = renodx::games::detroitbecomehuman::dlss::xegtao;
  return GiEnabled() || ShadowsEnabled() || xegtao::g_method.load(std::memory_order_relaxed) == 3;
}

int ReflectionRays() {
  return std::clamp(static_cast<int>(LiveOption(ReflectionOption::kRays, "RtPocRays", 2.f) + 0.5f), 2, 16);
}

float ReflectionIntensity() {
  return std::clamp(LiveOption(ReflectionOption::kIntensity, "RtPocIntensity", 100.f), 0.f, 400.f) * 0.01f;
}

bool ReflectionUnflagged() {
  return LiveOption(ReflectionOption::kUnflagged, "RtPocUnflagged", 1.f) >= 0.5f;
}

bool ReflectionDenoise() {
  return LiveOption(ReflectionOption::kDenoise, "RtPocDenoise", 1.f) >= 0.5f
         && g_denoise_live.load(std::memory_order_relaxed);
}

void SetReflectionDenoiseLive(bool on) { g_denoise_live.store(on, std::memory_order_relaxed); }

void SetReflectionOption(ReflectionOption option, float value) {
  const int index = static_cast<int>(option);
  if (index < 0 || index >= static_cast<int>(ReflectionOption::kCount) || !std::isfinite(value)) return;
  g_options[index].store(value, std::memory_order_relaxed);
}

bool ReflectionLabel() {
  int shown = g_label.load(std::memory_order_relaxed);
  if (shown < 0) {
    shown = ReadPresetValue("RtPocLabel", 0.f) >= 0.5f ? 1 : 0;  // Hidden by default (Dec 3)
    g_label.store(shown, std::memory_order_relaxed);
  }
  return shown != 0;
}

void SetReflectionLabel(bool on) { g_label.store(on ? 1 : 0, std::memory_order_relaxed); }

bool ReflectionMemoryEnabled() {
  return LiveOption(ReflectionOption::kMemory, "RtPocMemory", 1.f) >= 0.5f;
}

bool ReflectionMemoryLookups() {
  return ReflectionMemoryEnabled() && g_memory_live.load(std::memory_order_relaxed)
         && g_test_step.load(std::memory_order_relaxed) != 2;  // F10 test step 3
}

void SetReflectionMemoryLive(bool on) { g_memory_live.store(on, std::memory_order_relaxed); }

bool ReflectionMemoryFillLive() { return g_memory_fill_live.load(std::memory_order_relaxed); }

void SetReflectionMemoryFillLive(bool on) { g_memory_fill_live.store(on, std::memory_order_relaxed); }

void SetReflectionGhostsLive(bool on) { g_ghosts_live.store(on, std::memory_order_relaxed); }

void RequestReflectionMemoryReset() { g_memory_reset.store(true, std::memory_order_release); }

bool ReflectionGhostsEnabled() {
  return LiveOption(ReflectionOption::kGhosts, "RtPocGhosts", 1.f) >= 0.5f;
}

bool ReflectionShadowMapEnabled() {
  return ReflectionsWanted() && LiveOption(ReflectionOption::kShadowMap, "RtPocShadowMap", 1.f) >= 0.5f;
}

bool GlassPossible() { return ReflectionsWanted() && LeavesWanted(); }

bool ReflectionGlassEnabled() {
  return kGlassReflectionsAllowed && GlassPossible() && LiveOption(ReflectionOption::kGlass, "RtPocGlass", 0.f) >= 0.5f;
}

bool GlassAimForFrame(ReflectionAim* aim) {
  if (aim == nullptr || !ReflectionGlassEnabled()) return false;
  AimCapture a;
  {
    const std::lock_guard lock(g_aim_mutex);
    a = g_aim_capture;
  }
  if (!a.valid || a.frame != g_probe_frame.load(std::memory_order_relaxed)) return false;
  aim->set = FromOpaque<VkDescriptorSet>(a.set);
  aim->set_layout = FromOpaque<VkDescriptorSetLayout>(a.set_layout);
  for (std::size_t i = 0u; i < 3u; ++i) aim->dynamic[i] = a.dynamic[i];
  return true;
}

void RequestReflectionGhostReset() {
  g_ghost_reset.store(true, std::memory_order_release);
  g_world_epoch.fetch_add(1u, std::memory_order_acq_rel);  // RTAO: the RT world space restarts
}

// Dec 4 2026 night: a game reset whose jump was confirmed on a following frame (ssr_capture.hpp); "cutlate=0" in the
// test builds' dgi-refl-test.txt turns the late restart off (the rule before).
bool ReflectionLateCutReset() { return g_late_cut_reset_live.load(std::memory_order_relaxed); }

void SetReflectionLateCutResetLive(bool on) { g_late_cut_reset_live.store(on, std::memory_order_relaxed); }

void NoteGameReflectionResetLate(std::uint32_t move_um, std::uint32_t turn_mdeg) {
  g_game_resets_late.fetch_add(1u, std::memory_order_relaxed);
  if (SwitchReportOpen()) {
    NoteSwitchEvent(std::format("RT denoiser restarted late (at the confirmed jump, {:.2f} m / {:.1f} deg)",
                                move_um / 1.0e6, turn_mdeg / 1000.0));
  }
}

void NoteGameReflectionReset(bool restarted, bool known, std::uint32_t move_um, std::uint32_t turn_mdeg) {
  (restarted ? g_game_resets_used : (known ? g_game_resets_ignored : g_game_resets_unknown))
      .fetch_add(1u, std::memory_order_relaxed);
  if (SwitchReportOpen()) {
    NoteSwitchEvent(std::string("the game dropped its SSR history (RT denoiser ")
                    + (restarted ? "restarted" : (known ? "kept its history: no jump seen yet" : "restarted: camera motion unknown"))
                    + ")");
  }
  if (!known) return;
  const auto raise = [](std::atomic<std::uint32_t>& maximum, std::uint32_t value) {
    std::uint32_t seen = maximum.load(std::memory_order_relaxed);
    while (value > seen && !maximum.compare_exchange_weak(seen, value, std::memory_order_relaxed)) {
    }
  };
  raise(g_game_reset_move_max_um, move_um);
  raise(g_game_reset_turn_max_mdeg, turn_mdeg);
}

// ---- Test-build diagnostics (rt_poc.hpp; globals next to g_camera_held_last) ----
void NoteStateChange(DiagState which, int state, const char* text) {
  if constexpr (renodx::games::detroitbecomehuman::kTestLogs) {
    const auto index = static_cast<std::size_t>(which);
    if (index >= g_diag_states.size() || text == nullptr) return;
    if (g_diag_state_fast[index].load(std::memory_order_relaxed) == state) return;
    const std::uint64_t now = NowMs();
    std::string line;
    {
      const std::lock_guard lock(g_diag_mutex);
      auto& track = g_diag_states[index];
      if (track.last == state) return;
      const bool first = track.last < 0;
      const std::uint64_t lasted_ms = track.since_ms != 0u && now >= track.since_ms ? now - track.since_ms : 0u;
      track.last = state;
      track.since_ms = now;
      g_diag_state_fast[index].store(state, std::memory_order_relaxed);
      ++track.changes_window;
      if (track.logged_window >= kDiagStateLines) {
        ++track.suppressed_window;
      } else {
        ++track.logged_window;
        line = first ? std::format("state: {}", text)
                     : std::format("state: {} (the previous state lasted {:.2f} s)", text, lasted_ms / 1000.0);
      }
      if (g_switch_open.load(std::memory_order_relaxed) && g_switch_text.size() < kSwitchReportMaxChars) {
        g_switch_text += "; [state] ";
        g_switch_text += text;
      }
    }
    if (!line.empty()) Log(line);
  } else {
    (void)which;
    (void)state;
    (void)text;
  }
}

bool SwitchReportOpen() {
  if constexpr (renodx::games::detroitbecomehuman::kTestLogs) {
    return g_switch_open.load(std::memory_order_relaxed);
  } else {
    return false;
  }
}

void NoteSwitchEvent(const std::string& text) {
  if (!SwitchReportOpen()) return;
  const std::lock_guard lock(g_diag_mutex);
  if (!g_switch_open.load(std::memory_order_relaxed)) return;
  if (g_switch_text.size() + text.size() + 2u > kSwitchReportMaxChars) return;
  g_switch_text += "; ";
  g_switch_text += text;
}

void NoteSupportFrame(int path, bool recorded) {
  if constexpr (renodx::games::detroitbecomehuman::kTestLogs) {
    if (path >= 0 && path < 4) g_support_frames[path].fetch_add(1u, std::memory_order_relaxed);
    if (!recorded) g_support_refused.fetch_add(1u, std::memory_order_relaxed);
    if (SwitchReportOpen()) {
      static constexpr const char* kPaths[4] = {"after SSSR's trace", "after the game's ray march",
                                                "after SSSR's compare trace", "after SSSR refused"};
      NoteSwitchEvent(std::format("support pass {} ({})", path >= 0 && path < 4 ? kPaths[path] : "?",
                                  recorded ? "recorded" : "REFUSED"));
    }
  } else {
    (void)path;
    (void)recorded;
  }
}

void NoteGiFrame(int history, std::uint64_t image_tick) {
  if constexpr (renodx::games::detroitbecomehuman::kTestLogs) {
    if (history >= 0 && history < 5) g_gi_history_by[history].fetch_add(1u, std::memory_order_relaxed);
    bool reused = false;
    {
      const std::lock_guard lock(g_diag_mutex);
      reused = image_tick != 0u && image_tick == g_gi_last_image_tick;
      g_gi_last_image_tick = image_tick;
    }
    (reused ? g_gi_image_reused : g_gi_image_new).fetch_add(1u, std::memory_order_relaxed);
    NoteStateChange(DiagState::kGi, 1, "RT GI: in the GI composite");
    if (SwitchReportOpen()) {
      static constexpr const char* kHistory[5] = {
          "history kept", "history RESTARTED by the game's reset", "history RESTARTED at the confirmed jump",
          "history restarted (gap or first frame)", "history restarted (test cut)"};
      const std::uint64_t now = NowMs();
      NoteSwitchEvent(std::format("GI composite: {}, {}", history >= 0 && history < 5 ? kHistory[history] : "?",
                                  reused ? std::format("SAME GI image as last time ({} ms old)",
                                                       image_tick != 0u && now >= image_tick ? now - image_tick : 0u)
                                         : std::string("this frame's GI image")));
    }
  } else {
    (void)history;
    (void)image_tick;
  }
}

void NoteGiMissing() {
  if constexpr (renodx::games::detroitbecomehuman::kTestLogs) {
    g_gi_missing.fetch_add(1u, std::memory_order_relaxed);
    NoteStateChange(DiagState::kGi, 2,
                    "RT GI: on, but no fresh RT GI image (the RT pass has not run lately): no ray-traced GI shown");
    if (SwitchReportOpen()) NoteSwitchEvent("GI composite: NO fresh RT GI image");
  }
}

namespace {
// The effects state (test builds), checked once per frame from BeginCameraCheck: logged when it changes.
void CheckEffectsState() {
  if constexpr (renodx::games::detroitbecomehuman::kTestLogs) {
    namespace xegtao = renodx::games::detroitbecomehuman::dlss::xegtao;
    const int view = ReflectionViewMode();
    const bool effects_on = g_effects_on.load(std::memory_order_relaxed);
    const bool gi = GiEnabled();
    const bool ao = xegtao::g_method.load(std::memory_order_relaxed) == 3;
    const bool shadows = ShadowsEnabled();
    const bool support = RtSupportPassWanted();
    const int pass_view = ReflectionPassView();
    const int mask = view | (effects_on ? 4 : 0) | (gi ? 8 : 0) | (ao ? 16 : 0) | (shadows ? 32 : 0)
                     | (support ? 64 : 0) | (pass_view << 7);
    if (g_diag_state_fast[static_cast<std::size_t>(DiagState::kEffects)].load(std::memory_order_relaxed) == mask) {
      return;
    }
    static constexpr const char* kViews[3] = {"Game's Own", "Split", "Ray Traced"};
    const std::string text = std::format(
        "RT effects: Reflections Shown {}, mod effects {}, RT GI {}, RTAO {}, RT sun shadows {} -> the RT pass {}",
        kViews[std::clamp(view, 0, 2)], effects_on ? "on" : "off (Vanilla)", gi ? "on" : "off", ao ? "on" : "off",
        shadows ? "on" : "off",
        pass_view == 2   ? "traces reflections everywhere"
        : pass_view == 1 ? "traces reflections right of the split"
        : support        ? "runs as the support pass (no reflection rays)"
                         : "is idle");
    const bool first = g_diag_state_fast[static_cast<std::size_t>(DiagState::kEffects)].load(std::memory_order_relaxed) < 0;
    NoteStateChange(DiagState::kEffects, mask, text.c_str());
    // A settings change (not the first state at startup): the next 20 SSR passes in one report, as a camera switch's.
    if (!first) {
      const std::lock_guard lock(g_diag_mutex);
      if (!g_switch_open.load(std::memory_order_relaxed)) {
        ++g_switch_id;
        g_switch_frame = 0;
        g_switch_frames_target = kSettingsReportFrames;
        g_switch_label = "RT settings change";
        g_switch_start_ms = NowMs();
        g_switch_text = "frame 0: " + text;
        g_switch_open.store(true, std::memory_order_relaxed);
      }
    }
  }
}
}  // namespace

void BeginCameraCheck() {
  // A frame without a check (first frame, gap, cut, no prediction) must not keep the last frame's.
  g_camera_kind_last.store(99u, std::memory_order_relaxed);
  g_camera_off_move_last.store(0.f, std::memory_order_relaxed);
  g_camera_off_turn_last.store(0.f, std::memory_order_relaxed);
  g_camera_held_last.store(false, std::memory_order_relaxed);
  if constexpr (renodx::games::detroitbecomehuman::kTestLogs) {
    CheckEffectsState();
    // The open camera switch report: the next SSR pass, or the finished line.
    if (g_switch_open.load(std::memory_order_relaxed)) {
      std::string done;
      {
        const std::lock_guard lock(g_diag_mutex);
        if (g_switch_open.load(std::memory_order_relaxed)) {
          ++g_switch_frame;
          if (g_switch_frame > g_switch_frames_target) {
            const std::uint64_t now = NowMs();
            done = std::format(
                "{} #{} ({} SSR passes over {} ms; entries by SSR pass, \"frame 0\" the {}; the AO pass runs before "
                "the SSR pass, so its entries sit under the frame before their own): {}",
                g_switch_label, g_switch_id, g_switch_frames_target,
                now >= g_switch_start_ms ? now - g_switch_start_ms : 0u,
                g_switch_frames_target == kSettingsReportFrames ? "change" : "held jump", g_switch_text);
            g_switch_text.clear();
            g_switch_open.store(false, std::memory_order_relaxed);
          } else if (g_switch_text.size() < kSwitchReportMaxChars) {
            g_switch_text += std::format(" | frame {}:", g_switch_frame);
          }
        }
      }
      if (!done.empty()) Log(done);
    }
  }
}

void NoteCameraJumpHeld() {
  g_camera_held_last.store(true, std::memory_order_relaxed);
  g_cut_boost_request.store(true, std::memory_order_release);  // the new view's meshes: a bigger build budget
  if constexpr (renodx::games::detroitbecomehuman::kTestLogs) {
    const std::lock_guard lock(g_diag_mutex);
    if (!g_switch_open.load(std::memory_order_relaxed)) {
      ++g_switch_id;
      g_switch_frame = 0;
      g_switch_frames_target = kSwitchReportFrames;
      g_switch_label = "camera switch";
      g_switch_start_ms = NowMs();
      g_switch_text = "frame 0: HELD camera jump (the camera is still the old one this frame)";
      g_switch_open.store(true, std::memory_order_relaxed);
    } else if (g_switch_text.size() < kSwitchReportMaxChars) {
      g_switch_text += "; another HELD camera jump";
    }
  }
}
bool ReflectionCutBoost() { return g_cut_boost_live.load(std::memory_order_relaxed); }
void SetReflectionCutBoostLive(bool on) { g_cut_boost_live.store(on, std::memory_order_relaxed); }

bool AoCutSkip() { return g_ao_cut_skip_live.load(std::memory_order_relaxed); }
void SetAoCutSkipLive(bool on) { g_ao_cut_skip_live.store(on, std::memory_order_relaxed); }

// Uncertain = the offsets are set (NoteCameraUncertain this frame). Until the Dec 1 source-check test
// every disagreeing snapshot counted: 4-16 frames per 5 s in gameplay, none of them followed by a
// re-sync, i.e. wrong snapshots with a right chain.
bool CameraUncertain() {
  // Also a frame whose only fitting snapshot was another view's (kind 6, Dec 4 2026 night): the chain is kept, but
  // after a switch to a view the game already drew beside it that frame's camera is the old one, so its colours are
  // not remembered (no offsets: the scene record's duplicate check stays as it is).
  return g_camera_off_move_last.load(std::memory_order_relaxed) > 0.f
         || g_camera_off_turn_last.load(std::memory_order_relaxed) > 0.f
         || g_camera_kind_last.load(std::memory_order_relaxed) == 6u;
}

void NoteCameraUncertain(double off_move, double off_turn) {
  // At least a micrometre / microradian, so a "follows" frame with a tiny gap still counts.
  g_camera_off_move_last.store(static_cast<float>(std::clamp(off_move, 1.0e-6, 1.0)), std::memory_order_relaxed);
  g_camera_off_turn_last.store(static_cast<float>(std::clamp(off_turn * 0.017453292519943295, 1.0e-6, 0.5)),
                               std::memory_order_relaxed);
}

void NoteCameraOtherView(double off_move, double off_turn, std::uint32_t followed_snapshots,
                         std::uint32_t candidate_snapshots, std::uint32_t candidate_lead,
                         std::uint32_t followed_captures_ago, std::uint32_t followed_age_ms,
                         std::uint32_t candidate_age_ms) {
  if constexpr (renodx::games::detroitbecomehuman::kTestLogs) {
    static std::atomic<std::uint32_t> logged{0u};
    if (logged.fetch_add(1u, std::memory_order_relaxed) >= 16u) return;
    TestLog(std::format("reflections: camera check: a far snapshot ({:.2f} m, {:.1f} deg from the followed camera) is "
                        "another view, not a jump: it was first kept {} captures before the followed camera's latest "
                        "snapshot ({} ms ago, {} captures ago; that view's first one still kept {} ms ago); snapshots "
                        "in the last 250 ms: followed camera {}, that view {}",
                        off_move, off_turn, candidate_lead, followed_age_ms, followed_captures_ago, candidate_age_ms,
                        followed_snapshots, candidate_snapshots));
  } else {
    (void)off_move;
    (void)off_turn;
    (void)followed_snapshots;
    (void)candidate_snapshots;
    (void)candidate_lead;
    (void)followed_captures_ago;
    (void)followed_age_ms;
    (void)candidate_age_ms;
  }
}

void NoteCameraCheck(std::uint32_t kind, double off_move, double off_turn, std::uint32_t run) {
  if (kind > 7u) return;
  g_camera_check_kinds[kind].fetch_add(1u, std::memory_order_relaxed);
  g_camera_kind_last.store(kind, std::memory_order_relaxed);
  if (SwitchReportOpen()) {
    static constexpr const char* kKinds[8] = {"camera as predicted", "camera one frame's motion off",
                                              "camera off (not a jump)", "camera JUMP CONFIRMED",
                                              "camera chained (no snapshot)", "camera re-synced",
                                              "another view's camera (not a jump; the chain kept)",
                                              "the frame's own camera (game frame number)"};
    NoteSwitchEvent(kind == 4u ? std::string(kKinds[4])
                               : std::format("{} ({:.2f} m, {:.1f} deg from the predicted one)", kKinds[kind], off_move,
                                             off_turn));
  }
  const auto raise = [](std::atomic<std::uint32_t>& maximum, std::uint32_t value) {
    std::uint32_t seen = maximum.load(std::memory_order_relaxed);
    while (value > seen && !maximum.compare_exchange_weak(seen, value, std::memory_order_relaxed)) {
    }
  };
  raise(g_camera_check_run_max, run);
  if (kind != 1u && kind != 2u) return;
  raise(g_camera_check_move_max, static_cast<std::uint32_t>(std::min(off_move * 10000.0, 4.0e9)));
  raise(g_camera_check_turn_max, static_cast<std::uint32_t>(std::min(off_turn * 1000.0, 4.0e9)));
}

// Test builds' dgi-refl-test.txt (Dec 4 2026, the floor "smoke"): -1 = RtPocMemoryJitter, else 0 / 1.
std::atomic<int> g_memory_jitter_live{-1};
// Screen-top fade of on-screen hits (the game's SSR rule, kept from the SSSR trace): on as before unless a test
// turns it off (dgi-refl-test.txt "topfade=0").
std::atomic<bool> g_screen_top_fade_live{true};

bool ReflectionMemoryJitter() {
  static const bool jitter = ReadPresetValue("RtPocMemoryJitter", 1.f) >= 0.5f;
  const int live = g_memory_jitter_live.load(std::memory_order_relaxed);
  return live >= 0 ? live != 0 : jitter;
}

void SetReflectionMemoryJitterLive(int mode) {
  g_memory_jitter_live.store(std::clamp(mode, -1, 1), std::memory_order_relaxed);
}

// The RT denoiser's reprojection rule (detroit_sssr_denoise PickReprojection): 0 AMD's (before Dec 4), 1 the surface's
// motion only, 2 less of the hit's motion the rougher the surface, 3 AMD's with the hit motion averaged over 5x5
// pixels. Test builds' dgi-refl-test.txt "reproj=".
// Default 1 since Dec 4 2026: the author's floor "smoke" (the reflection drifting while standing still) was gone with it,
// with no trails while walking and turning; pan captures about even with rule 0 (0.31 vs 0.35 % changing pixels one
// way, 0.70 vs 0.50 % the other, mostly the screen edge). DGI's SSSR keeps AMD's rule (its denoise.w is 0-2).
// Default 6 since Dec 4 2026 evening: rule 1 flickered on the Hostage aquarium's floor reflection while turning (its
// history dropped where it failed the distance test); rule 6 keeps it for up to 4 frames. the author: "that looks good";
// pan captures at the aquarium 0.81 / 0.90 % flickering pixels against rule 1's 1.54 %, brief sparks 3-4 against 7.
// Rules 4 and 5 (the reflection's own motion) ended the flicker but boiled: that motion is too jumpy to steer by.
std::atomic<int> g_denoise_rule_live{6};

int ReflectionDenoiseRule() { return g_denoise_rule_live.load(std::memory_order_relaxed); }

// 4 (Dec 4 2026 test): rule 3's hit motion only as far as the camera moves (NRD's slowMotionFactor), for the aquarium.
// 5 (Dec 4 2026 test): rule 4 above a motion range (ReflectionDenoiseMotionRange): rule 1 while the idle sway moves
// the picture a little, the hit motion while turning.
// 6 (Dec 4 2026 test): rule 1 that keeps a failed history for at most 4 frames instead of dropping it.
void SetReflectionDenoiseRuleLive(int rule) { g_denoise_rule_live.store(std::clamp(rule, 0, 6), std::memory_order_relaxed); }

// Rule 5's range in SSR pass pixels per frame (dgi-refl-test.txt "movefrom=" / "movefull=", test builds), in quarter
// pixels 0-63 (the shader's bits).
std::atomic<int> g_denoise_motion_from_q{4}, g_denoise_motion_full_q{12};

std::pair<float, float> ReflectionDenoiseMotionRange() {
  return {0.25f * static_cast<float>(g_denoise_motion_from_q.load(std::memory_order_relaxed)),
          0.25f * static_cast<float>(g_denoise_motion_full_q.load(std::memory_order_relaxed))};
}

void SetReflectionDenoiseMotionRangeLive(float from_px, float full_px) {
  const int from_q = std::clamp(static_cast<int>(std::lround(from_px * 4.f)), 0, 63);
  const int full_q = std::clamp(static_cast<int>(std::lround(full_px * 4.f)), 0, 63);
  g_denoise_motion_from_q.store(from_q, std::memory_order_relaxed);
  g_denoise_motion_full_q.store(std::max(full_q, std::min(from_q + 1, 63)), std::memory_order_relaxed);
}

bool ReflectionScreenTopFade() { return g_screen_top_fade_live.load(std::memory_order_relaxed); }

void SetReflectionScreenTopFadeLive(bool on) { g_screen_top_fade_live.store(on, std::memory_order_relaxed); }

// Lamp Views (Dec 9 2026, off-screen cameras): the game's perspective depth passes (lamp shadow views) also give
// Off-Screen Objects their live objects. The RT window's "Lamp Views" (RtPocLampViews, live, default 0 = off as every
// new feature); a test build's dgi-refl-test.txt "lamps=0|1" overrides it (-1 = back to the setting). Needs
// Off-Screen Objects on.
std::atomic<int> g_lamp_views_live{-1};

bool ReflectionLampViews() {
  const int live = g_lamp_views_live.load(std::memory_order_relaxed);
  const bool on = live >= 0 ? live != 0 : LiveOption(ReflectionOption::kLampViews, "RtPocLampViews", 0.f) >= 0.5f;
  return ReflectionShadowMapEnabled() && on;
}

void SetReflectionLampViewsLive(int on) { g_lamp_views_live.store(on, std::memory_order_relaxed); }
void SetReflectionLampHitsLive(int on) { g_lamp_hits_live.store(on, std::memory_order_relaxed); }
void SetReflectionBrdfLive(int on, int view) {
  g_brdf_live.store(on, std::memory_order_relaxed);
  g_brdf_view_live.store(view, std::memory_order_relaxed);
}
void SetReflectionLampGainLive(float gain) { g_lamp_gain_live.store(gain, std::memory_order_relaxed); }
void SetMaterialPartLive(int part) { g_mat_part_live.store(part, std::memory_order_relaxed); }
void SetMatLumOffLive(bool off) { g_mat_lum_off_live.store(off, std::memory_order_relaxed); }
void SetShineLive(bool on) { g_shine_live.store(on ? 1 : 0, std::memory_order_relaxed); }
void SetMatShareLive(int percent) { g_mat_share_live.store(std::clamp(percent, 0, 100), std::memory_order_relaxed); }
void SetMemLearnLive(bool on) { g_mem_learn_live.store(on ? 1 : 0, std::memory_order_relaxed); }
void SetOwnTexLive(bool on) { g_own_tex_live.store(on ? 1 : 0, std::memory_order_relaxed); }
void SetTexMirrorLive(bool on) { g_tex_mirror_live.store(on ? 1 : 0, std::memory_order_relaxed); }  // item 23 (Dec 12 2026)
void SetSameSerialLive(bool on) { g_same_serial_live.store(on ? 1 : 0, std::memory_order_relaxed); }
void SetTrustGuardLive(bool on) { g_trust_guard_live.store(on ? 1 : 0, std::memory_order_relaxed); }
void SetPrevAltLive(bool on) { g_prev_alt_live.store(on ? 1 : 0, std::memory_order_relaxed); }
void SetMirrorDirectLive(bool on) { g_mirror_direct_live.store(on ? 1 : 0, std::memory_order_relaxed); }
void SetMatPrimeLive(bool on) { g_mat_prime_live.store(on ? 1 : 0, std::memory_order_relaxed); }
void SetTexSlotsLive(bool on) { g_tex_slots_live.store(on ? 1 : 0, std::memory_order_relaxed); }
void SetRayConeLive(bool on) { g_ray_cone_live.store(on ? 1 : 0, std::memory_order_relaxed); }
void SetGhostExactCameraLive(bool on) { g_ghost_exact_camera_live.store(on ? 1 : 0, std::memory_order_relaxed); }
void SetShineCapsLive(bool on) { g_shine_caps_live.store(on ? 1 : 0, std::memory_order_relaxed); }
void SetSunThisFrameLive(bool on) { g_sun_this_frame_live.store(on ? 1 : 0, std::memory_order_relaxed); }
void SetAoThisFrameLive(bool on) { g_ao_this_frame_live.store(on ? 1 : 0, std::memory_order_relaxed); }
void SetSunGameModelLive(bool on) { g_sun_game_model_live.store(on ? 1 : 0, std::memory_order_relaxed); }
void SetSunSoftLive(int mode) { g_sun_soft_live.store(std::clamp(mode, -1, 1), std::memory_order_relaxed); }
void SetHitIblLive(int mode) { g_hit_ibl_live.store(std::clamp(mode, -1, 2), std::memory_order_relaxed); }
void SetPrevSetLive(bool on) { g_prev_set_live.store(on ? 1 : 0, std::memory_order_relaxed); }
void SetSunMaskOldLive(bool old) { g_sun_mask_old_live.store(old, std::memory_order_relaxed); }
void SetScreenMipLive(float mip) { g_screen_mip_live.store(mip, std::memory_order_relaxed); }
void SetFlickerProbeBox(unsigned x0, unsigned y0, unsigned x1, unsigned y1) {
  g_probe_box_a.store(std::min(x0, 65535u) | (std::min(y0, 65535u) << 16u), std::memory_order_relaxed);
  g_probe_box_b.store(std::min(x1, 65535u) | (std::min(y1, 65535u) << 16u), std::memory_order_relaxed);
}

void SetReflectionLampCheckLive(bool on) { g_lamp_check_live.store(on ? 1 : 0, std::memory_order_relaxed); }

// Mostly-reflection pixels teach no colours (Dec 4 2026, the Hostage elevator's mirror walls turned milky white:
// detroit_rt_common MostlyReflection). Percent of the game's specular weight (luminance) over which a pixel is
// left out; 0 = the rule off (as before). RtPocShinySkip, or a test build's dgi-refl-test.txt "shiny=".
std::atomic<int> g_shiny_skip_live{-1};

int ReflectionShinySkip() {
  static const int percent = static_cast<int>(std::lround(std::clamp(ReadPresetValue("RtPocShinySkip", 25.f), 0.f, 100.f)));
  const int live = g_shiny_skip_live.load(std::memory_order_relaxed);
  return live >= 0 ? live : percent;
}

void SetReflectionShinySkipLive(int percent) {
  const int before = ReflectionShinySkip();
  g_shiny_skip_live.store(std::clamp(percent, -1, 100), std::memory_order_relaxed);
  if (ReflectionShinySkip() != before) {
    // Cells and colours learned under the other rule would linger (a skipped wall's are never updated again).
    g_memory_reset.store(true, std::memory_order_release);
    g_object_colour_reset.store(true, std::memory_order_release);
  }
}

// The mirror rule's roughness cut-off (Dec 5 2026, rt_poc.hpp ReflectionShinyRough).
std::atomic<int> g_shiny_rough_live{-1};

int ReflectionShinyRough() {
  static const int steps = static_cast<int>(std::lround(std::clamp(ReadPresetValue("RtPocShinyRough", 2.f), 0.f, 15.f)));
  const int live = g_shiny_rough_live.load(std::memory_order_relaxed);
  return live >= 0 ? live : steps;
}

void SetReflectionShinyRoughLive(int steps) {
  const int before = ReflectionShinyRough();
  g_shiny_rough_live.store(std::clamp(steps, -1, 15), std::memory_order_relaxed);
  if (ReflectionShinyRough() != before) {
    // As SetReflectionShinySkipLive: what was learned (or marked) under the other rule would linger.
    g_memory_reset.store(true, std::memory_order_release);
    g_object_colour_reset.store(true, std::memory_order_release);
  }
}

// The proper mirror fix (Dec 5 2026, rt_poc.hpp ReflectionMirrorSubtract).
std::atomic<int> g_mirror_subtract_live{-1};

bool ReflectionMirrorSubtract() {
  static const bool on = ReadPresetValue("RtPocMirrorSubtract", 1.f) >= 0.5f;
  const int live = g_mirror_subtract_live.load(std::memory_order_relaxed);
  return live >= 0 ? live != 0 : on;
}

void SetPoolBudgetTestMb(std::uint32_t mb) { g_budget_test_mb.store(mb, std::memory_order_relaxed); }

void SetReflectionMirrorSubtractLive(int on) {
  const bool before = ReflectionMirrorSubtract();
  g_mirror_subtract_live.store(std::clamp(on, -1, 1), std::memory_order_relaxed);
  if (ReflectionMirrorSubtract() != before) {
    // As SetReflectionShinySkipLive: what was learned under the other way would linger.
    g_memory_reset.store(true, std::memory_order_release);
    g_object_colour_reset.store(true, std::memory_order_release);
  }
}

// Dec 4 2026 test (the white sheet over the Hostage hallway's ceiling, colour memory on only): reflection rays may
// skip the memory cells while the surface and object colours still answer (sp.extra.z bit 18).
std::atomic<bool> g_memory_cells_live{true};

bool ReflectionMemoryCells() { return g_memory_cells_live.load(std::memory_order_relaxed); }

void SetReflectionMemoryCellsLive(bool on) { g_memory_cells_live.store(on, std::memory_order_relaxed); }

// Dec 4 2026 (the elevator ceiling and hallway flicker): the object and surface colours average each frame's
// samples (sp.extra.z bit 19); false = the direct rule before it, where the last writer of a frame wins.
std::atomic<bool> g_colour_average_live{true};

bool ReflectionColourAverage() { return g_colour_average_live.load(std::memory_order_relaxed); }

void SetReflectionColourAverageLive(bool on) { g_colour_average_live.store(on, std::memory_order_relaxed); }

// Dec 4 2026 night (test builds' dgi-refl-test.txt "stability=" / "copies="; -1 = unset).
std::atomic<float> g_denoise_stability_live{-1.f};
std::atomic<int> g_copies_test_live{-1};

float ReflectionDenoiseStability(float fallback) {
  const float value = g_denoise_stability_live.load(std::memory_order_relaxed);
  return value >= 0.f ? value : fallback;
}

void SetReflectionDenoiseStabilityLive(float value) {
  g_denoise_stability_live.store(std::isfinite(value) ? std::clamp(value, 0.f, 10.f) : -1.f, std::memory_order_relaxed);
}

void SetReflectionGhostCopiesTestLive(int value) {
  g_copies_test_live.store(value < 0 ? -1 : (value != 0 ? 1 : 0), std::memory_order_relaxed);
}

int ReflectionGhostCopiesTest() { return g_copies_test_live.load(std::memory_order_relaxed); }

// The ghost append's wide check (rt_poc.hpp ReflectionGhostWide; frame bit 64).
std::atomic<bool> g_ghost_wide_live{true};
void SetGhostRulesLive(bool on) { g_ghost_rules_live.store(on, std::memory_order_relaxed); }
bool GhostWorkaroundsNeeded() {
  return !(g_ghost_rules_live.load(std::memory_order_relaxed) && g_last_fill_ghost_exact.load(std::memory_order_relaxed));
}

void SetReflectionGhostWideLive(bool on) { g_ghost_wide_live.store(on, std::memory_order_relaxed); }

bool ReflectionGhostWide() { return g_ghost_wide_live.load(std::memory_order_relaxed); }

void NoteAoProbe(const std::uint32_t* block, std::uint32_t words) {
  namespace xegtao = renodx::games::detroitbecomehuman::dlss::xegtao;
  if (block == nullptr || words < xegtao::kRtaoProbeWords) return;
  const auto as_float = [](std::uint32_t bits) {
    float value = 0.f;
    std::memcpy(&value, &bits, 4u);
    return value;
  };
  std::lock_guard lock(g_ao_ray_probe_mutex);
  auto& w = g_ao_ray_probe_window;
  const std::uint32_t fill = block[1];
  const std::vector<AoRayProbeInstance>* placed = nullptr;
  for (const auto& entry : g_ao_ray_probe_fills) {
    if (entry.first == fill) placed = &entry.second;
  }
  ++w.frames;
  if (placed == nullptr) ++w.fill_unknown;
  w.pixel = block[3];
  w.view_z = as_float(block[4]);
  w.point = {as_float(block[5]), as_float(block[6]), as_float(block[7])};
  w.normal = {as_float(block[8]), as_float(block[9]), as_float(block[10])};
  w.near_t = as_float(block[12]);
  w.radius = as_float(block[13]);
  w.moving_near_t = as_float(block[14]);
  w.mask = block[15];
  const std::uint32_t job_count = block[2];
  const std::uint32_t rays = std::min(block[11], xegtao::kRtaoProbeRays);
  const float span = std::max(w.radius - w.near_t, 1e-4f);
  for (std::uint32_t i = 0u; i < rays; ++i) {
    const std::uint32_t* ray = block + xegtao::kRtaoProbeHeaderWords + i * xegtao::kRtaoProbeRayWords;
    ++w.rays;
    if ((ray[2] & 0x10000000u) != 0u) ++w.moving_dropped;
    if (ray[0] == 0u) {
      ++w.misses;
      continue;
    }
    const std::uint32_t instance = ray[0] - 1u;
    const float t = as_float(ray[1]);
    const double darkening = 1.0 - std::clamp(static_cast<double>((t - w.near_t) / span), 0.0, 1.0);
    const bool remembered = instance >= job_count;
    std::uint32_t mesh = ray[3] & 0xFFFFFFu;  // remembered copies: the custom index is the mesh id
    AoRayProbeInstance info;
    if (!remembered) {
      if (placed != nullptr && instance < placed->size()) {
        info = (*placed)[instance];
        mesh = info.mesh;
      } else {
        mesh = (ray[7] & 0x80000000u) != 0u ? (ray[7] & 0xFFFFFFu) : 0xFFFFFFu;  // a static candidate's id, else unknown
      }
    }
    auto& o = w.objects[(remembered ? (1ull << 32u) : 0ull) | mesh];
    if ((info.kind & 16u) != 0u) o.info = info;
    ++o.rays;
    if (remembered) ++o.remembered;
    if ((ray[2] & 0x20000000u) != 0u) ++o.front;
    if (((ray[3] >> 24u) & (kMaskOpaqueStatic | kMaskOpaqueMoving)) == 0u) ++o.not_opaque;
    o.darkening += darkening;
    w.darkening += darkening;
    o.t_sum += t;
    o.nearest = std::min(o.nearest, t);
    o.origin = {as_float(ray[4]), as_float(ray[5]), as_float(ray[6])};
  }
}

// Dec 4 2026 night, later (every fourth frame while walking, a moving mesh's share of a tile jumped for one frame):
// test builds' dgi-refl-test.txt "mask=" (the F6 probe's ray mask) and "movers=" (moving instances left out by what
// this frame did to their structure).
std::atomic<std::uint32_t> g_movers_test_live{0u};

void SetReflectionRayMaskLive(std::uint32_t mask) { g_ray_mask.store(mask & 0xFFu, std::memory_order_relaxed); }

void SetReflectionMoversTestLive(std::uint32_t bits) { g_movers_test_live.store(bits & 7u, std::memory_order_relaxed); }

std::uint32_t ReflectionMoversTest() { return g_movers_test_live.load(std::memory_order_relaxed); }

bool ReflectionMemorySharp() {
  static const bool sharp = ReadPresetValue("RtPocMemorySharp", 1.f) >= 0.5f;
  return sharp && g_memory_sharp_live.load(std::memory_order_relaxed);
}

void SetReflectionMemorySharpLive(bool on) { g_memory_sharp_live.store(on, std::memory_order_relaxed); }

bool ReflectionSeeThrough() {
  static const bool see_through = ReadPresetValue("RtPocSeeThrough", 1.f) >= 0.5f;
  return see_through && g_see_through_live.load(std::memory_order_relaxed);
}

void SetReflectionSeeThroughLive(bool on) { g_see_through_live.store(on, std::memory_order_relaxed); }

bool ReflectionOldCells() { return g_old_cells_live.load(std::memory_order_relaxed); }

void SetReflectionOldCellsLive(bool on) { g_old_cells_live.store(on, std::memory_order_relaxed); }

bool ReflectionObjectColours() {
  static const bool on = ReadPresetValue("RtPocObjectColour", 1.f) >= 0.5f;
  return on && g_object_colour_live.load(std::memory_order_relaxed);
}

void SetReflectionObjectColoursLive(bool on) { g_object_colour_live.store(on, std::memory_order_relaxed); }

bool ReflectionMemoryAverage() {
  static const bool on = ReadPresetValue("RtPocMemoryAverage", 1.f) >= 0.5f;
  return on;
}

bool ReflectionMemorySides() {
  static const bool on = ReadPresetValue("RtPocMemorySides", 1.f) >= 0.5f;
  return on;
}

int ReflectionHoleHops() {
  static const int hops = std::clamp(static_cast<int>(ReadPresetValue("RtPocHoleHops", 2.f) + 0.5f), 0, 3);
  if (!g_holes_live.load(std::memory_order_relaxed)) return 0;
  // The time budget's first step: no extra hops (URTI: fewer hops before a shorter range).
  return g_budget_level.load(std::memory_order_relaxed) >= 1 ? 0 : hops;
}

void SetReflectionHolesLive(bool on) { g_holes_live.store(on, std::memory_order_relaxed); }

float ReflectionHighlightCap() {
  static const float cap = std::clamp(ReadPresetValue("RtPocHighlightCap", 32.f), 0.f, 10000.f);
  return g_cap_live.load(std::memory_order_relaxed) ? cap : 0.f;
}

void SetReflectionCapLive(bool on) { g_cap_live.store(on, std::memory_order_relaxed); }

float ReflectionRangeScale() {
  const int level = g_budget_level.load(std::memory_order_relaxed);
  const float budget = level >= 3 ? 0.5f : (level == 2 ? 0.75f : 1.f);
  return g_long_rays_live.load(std::memory_order_relaxed) ? budget * 2.5f : budget;
}

void SetReflectionLongRaysLive(bool on) { g_long_rays_live.store(on, std::memory_order_relaxed); }

bool ReflectionDistanceMap() {
  static const bool on = ReadPresetValue("RtPocDistanceMap", 1.f) >= 0.5f;
  return on && g_distance_live.load(std::memory_order_relaxed);
}

void SetReflectionDistanceMapLive(bool on) { g_distance_live.store(on, std::memory_order_relaxed); }

int ReflectionBudgetLevel() { return g_budget_level.load(std::memory_order_relaxed); }

std::uint32_t ReflectionGhostBudget() {
  // A fixed budget (RtPocGhostBudget, default 0 = none; the Dec 1 budget test: a fixed 2000 saved no time
  // in the pod hall), else the cost-driven one (RtPocGhostCostMs, NoteTraceTime; kGhostCells = none).
  static const std::uint32_t fixed =
      static_cast<std::uint32_t>(std::clamp(ReadPresetValue("RtPocGhostBudget", 0.f), 0.f, 32768.f) + 0.5f);
  if (!g_ghost_budget_live.load(std::memory_order_relaxed)) return 0u;
  if (fixed != 0u) return fixed;
  const std::uint32_t dynamic = g_ghost_budget_dynamic.load(std::memory_order_relaxed);
  return dynamic >= kGhostCells ? 0u : dynamic;
}

float ReflectionGhostReach() {
  // Remembered objects whose nearest point is further than this from the camera are left out: no
  // reflection reaches them (ours; RtPocGhostReachM, default 60, 0 = all).
  static const float reach = std::clamp(ReadPresetValue("RtPocGhostReachM", 60.f), 0.f, 10000.f);
  return reach;
}

void SetReflectionGhostBudgetLive(bool on) { g_ghost_budget_live.store(on, std::memory_order_relaxed); }

bool ReflectionGhostCopiesOut() {
  // Same-spot copies (Dec 1, after the cost-limit test; ours): a remembered object with the origin (2 cm),
  // box centre (5 cm) and box size (~9 %) of a placed object of another mesh, or of a remembered one placed
  // over 8 fills later, is most likely another level of detail of the same object (origin + radius alone,
  // the first try, also matched the walls of a room around a shared origin). Counted always; left out by
  // default (RtPocGhostCopies, default 1 since the copies-by-box test: coverage flat, trace -5 to -8 ms in the
  // penthouse; 0 = kept), except during the F7 set's "with same-spot copies" shot.
  static const bool on = ReadPresetValue("RtPocGhostCopies", 1.f) >= 0.5f;
  const int test = g_copies_test_live.load(std::memory_order_relaxed);  // dgi-refl-test.txt "copies=" (test builds)
  return (test >= 0 ? test == 1 : on) && !g_copies_keep_live.load(std::memory_order_relaxed);
}

void SetReflectionGhostCopiesKeepLive(bool keep) { g_copies_keep_live.store(keep, std::memory_order_relaxed); }

bool ReflectionSurfaceColours() {
  static const bool on = ReadPresetValue("RtPocSurfaceColour", 1.f) >= 0.5f;
  return on && g_surface_live.load(std::memory_order_relaxed);
}

void SetReflectionSurfaceColoursLive(bool on) { g_surface_live.store(on, std::memory_order_relaxed); }

std::uint32_t ReflectionGhostMinStable() {
  // Fills an object must be seen at the same spot before it is remembered (ours, against moving "static"
  // objects such as cars: an entry is keyed by a 2 cm grid, so a moving one starts over every frame).
  // 30 until the Dec 1 off-screen work: objects that left the view within a second were never
  // remembered.
  static const std::uint32_t fills =
      static_cast<std::uint32_t>(std::clamp(ReadPresetValue("RtPocGhostMinStable", 10.f), 1.f, 255.f) + 0.5f);
  return fills;
}

int ReflectionNearIgnoreCm() {
  static const int cm = std::clamp(static_cast<int>(ReadPresetValue("RtPocNearIgnoreCm", 5.f) + 0.5f), 0, 63);
  return g_near_live.load(std::memory_order_relaxed) ? cm : 0;
}

void SetReflectionNearIgnoreLive(bool on) { g_near_live.store(on, std::memory_order_relaxed); }

int ReflectionTestStep() { return g_test_step.load(std::memory_order_relaxed); }

const char* ReflectionTestStepText(int step) {
  switch (step) {
    case 0: return "everything on";
    case 1: return "baked reflection images OFF (cubemap aiming)";
    case 2: return "colour memory OFF";
    case 3: return "remembered scenery OFF";
    default: return "?";
  }
}

int ReflectionDebugView() { return g_pass_debug_view.load(std::memory_order_relaxed); }

int ReflectionWhyOverlay() {
  // The view the trace shows (sssr_runtime.cpp constants.trace[3]): the debug view, or the why map for
  // RtPocWhyAfterLoad seconds after a mission load (Dec 1 review S2: what the first seconds' reflections
  // are made of). Only the picture changes: the memory fill, denoiser and counters run as normal.
  const int view = ReflectionDebugView();
  if (view != 0) return view;
  const std::uint64_t until = g_why_until_ms.load(std::memory_order_relaxed);
  if (until == 0u) return 0;
  const std::uint64_t now = static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
  return now < until ? 3 : 0;
}

void SetReflectionDebugView(int view) {
  g_pass_debug_view.store(std::clamp(view, 0, 4), std::memory_order_relaxed);
}

VkPipelineLayout ReflectionPipelineLayout(const ReflectionTraceInfo& info) {
  if (!ReflectionsWanted() || info.set0_layout == VK_NULL_HANDLE || info.set1_layout == VK_NULL_HANDLE) {
    return VK_NULL_HANDLE;
  }
  try {
    const VkDevice device = g_device.load(std::memory_order_acquire);
    const std::lock_guard lock(g_scene_mutex);
    auto& sc = g_scene;
    if (!EnsureScene(device)) return VK_NULL_HANDLE;
    if (sc.layout != VK_NULL_HANDLE && sc.layout_set0 == info.set0_layout && sc.layout_set1 == info.set1_layout) {
      return sc.layout;
    }
    // (A new game layout: the old pipeline objects may still be in flight; they are kept.)
    const std::array<VkDescriptorSetLayout, 3> sets = {info.set0_layout, info.set1_layout, sc.set_layout};
    VkPipelineLayoutCreateInfo layout_info = {};
    layout_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layout_info.setLayoutCount = static_cast<std::uint32_t>(sets.size());
    layout_info.pSetLayouts = sets.data();
    layout_info.pushConstantRangeCount = info.push_ranges != nullptr ? info.push_range_count : 0u;
    layout_info.pPushConstantRanges = info.push_ranges;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    if (g_vk.create_pipeline_layout(device, &layout_info, nullptr, &layout) != VK_SUCCESS) {
      Log("reflections: could not create the trace's pipeline layout");
      return VK_NULL_HANDLE;
    }
    VkPipeline pipeline = VK_NULL_HANDLE;
    // Ghost scenery passes (not fatal: without them, no ghosts). Made with every new layout (Dec 13 2026, RT code skim
    // bug 7: they were made once, with the first layout, and then dispatched with a later layout's set 2, which Vulkan
    // does not allow for a layout that differs in sets 0-1). The old ones stay alive (frames in flight may use them).
    {  // also with the ghosts off: the menu can switch them on
      sc.ghost_clear_pipeline = VK_NULL_HANDLE;
      sc.ghost_append_pipeline = VK_NULL_HANDLE;
      sc.ghost_budget_pipeline = VK_NULL_HANDLE;
      VkPipeline clear = VK_NULL_HANDLE;
      VkPipeline append = VK_NULL_HANDLE;
      if (CreatePipeline(device, ToWords(__detroit_rt_scene_ghost_clear_base), layout, &clear)
          && CreatePipeline(device, ToWords(__detroit_rt_scene_ghost_append_base), layout, &append)) {
        sc.ghost_clear_pipeline = clear;
        sc.ghost_append_pipeline = append;
        VkPipeline budget = VK_NULL_HANDLE;
        if (CreatePipeline(device, ToWords(__detroit_rt_scene_ghost_budget_base), layout, &budget)) {
          sc.ghost_budget_pipeline = budget;
        } else {
          Log("reflections: could not create the ghost budget pipeline (no budget)");
        }
      } else {
        Log("reflections: could not create the ghost scenery pipelines (no ghosts)");
      }
    }
    if (!CreatePipeline(device, ToWords(__detroit_rt_scene_instances_base), layout, &pipeline)) {
      Log("reflections: could not create the instance pipeline");
      return VK_NULL_HANDLE;
    }
    {
      // RTAO history (Dec 2): the motion-vector copy (not fatal: the history then follows the camera only).
      VkPipeline motion = VK_NULL_HANDLE;
      if (CreatePipeline(device, ToWords(__detroit_rt_scene_motion_base), layout, &motion)) {
        sc.motion_pipeline = motion;
      } else {
        Log("reflections: could not create the motion-vector copy pipeline (RTAO history follows the camera only)");
      }
    }
    sc.layout = layout;
    sc.layout_set0 = info.set0_layout;
    sc.layout_set1 = info.set1_layout;
    sc.instances_pipeline = pipeline;
    Log(std::format("reflections: RT pass layout ready (SSR {}x{}, {} push-constant ranges, split {}%; "
                    "RT settings: rays {}, intensity {:.2f}, unflagged surfaces {}, denoiser {}, colour memory {}, "
                    "ghost scenery {}, memory jitter {}; {} instance slots)",
                    info.width, info.height, info.push_range_count, ReflectionSplitPercent(), ReflectionRays(),
                    ReflectionIntensity(), ReflectionUnflagged() ? "on" : "off",
                    ReflectionDenoise() ? "on" : "off", ReflectionMemoryEnabled() ? "on" : "off",
                    ReflectionGhostsEnabled() ? "on" : "off", ReflectionMemoryJitter() ? "on" : "off",
                    kInstanceCapacity));
    return layout;
  } catch (...) {
    return VK_NULL_HANDLE;
  }
}

bool ReflectionAimEnabled() {
  return AimAtStartup() && g_aim_live.load(std::memory_order_relaxed)
         && g_test_step.load(std::memory_order_relaxed) != 1;  // F10 test step 2
}

void SetReflectionAim(bool on) { g_aim_live.store(on, std::memory_order_relaxed); }

bool ReflectionAimForFrame(ReflectionAim* aim) {
  if (aim == nullptr || !ReflectionsWanted() || !ReflectionAimEnabled()) return false;
  AimCapture a;
  {
    const std::lock_guard lock(g_aim_mutex);
    a = g_aim_capture;
  }
  // Only this frame's: the game used that set (and its dynamic offsets) for this frame's cubemap
  // draw, which it records and submits before the SSR pass (cubemap probe, Dec 1).
  if (!a.valid || a.frame != g_probe_frame.load(std::memory_order_relaxed)) {
    g_aim_missing.fetch_add(1u, std::memory_order_relaxed);
    return false;
  }
  aim->set = FromOpaque<VkDescriptorSet>(a.set);
  aim->set_layout = FromOpaque<VkDescriptorSetLayout>(a.set_layout);
  for (std::size_t i = 0u; i < 3u; ++i) aim->dynamic[i] = a.dynamic[i];
  g_aim_used.fetch_add(1u, std::memory_order_relaxed);
  return true;
}

// Under g_scene_mutex: the aim trace's layout, rebuilt when the trace layout or the cubemap
// pass's set layout changes (old ones may be in flight: kept, as the trace layout's).
VkPipelineLayout g_aim_layout = VK_NULL_HANDLE;
VkPipelineLayout g_aim_layout_base = VK_NULL_HANDLE;
VkDescriptorSetLayout g_aim_layout_cube = VK_NULL_HANDLE;

VkPipelineLayout ReflectionAimPipelineLayout(const ReflectionTraceInfo& info, VkDescriptorSetLayout cube_layout) {
  if (!ReflectionsWanted() || cube_layout == VK_NULL_HANDLE) return VK_NULL_HANDLE;
  const VkPipelineLayout base = ReflectionPipelineLayout(info);
  if (base == VK_NULL_HANDLE) return VK_NULL_HANDLE;
  try {
    const VkDevice device = g_device.load(std::memory_order_acquire);
    const std::lock_guard lock(g_scene_mutex);
    auto& sc = g_scene;
    if (g_aim_layout != VK_NULL_HANDLE && g_aim_layout_base == base && g_aim_layout_cube == cube_layout) {
      return g_aim_layout;
    }
    // Sets 0-2 and the push constants exactly as the trace layout's, so sets bound with either stay
    // valid for the other.
    const std::array<VkDescriptorSetLayout, 4> sets = {info.set0_layout, info.set1_layout, sc.set_layout, cube_layout};
    VkPipelineLayoutCreateInfo layout_info = {};
    layout_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layout_info.setLayoutCount = static_cast<std::uint32_t>(sets.size());
    layout_info.pSetLayouts = sets.data();
    layout_info.pushConstantRangeCount = info.push_ranges != nullptr ? info.push_range_count : 0u;
    layout_info.pPushConstantRanges = info.push_ranges;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    if (g_vk.create_pipeline_layout(device, &layout_info, nullptr, &layout) != VK_SUCCESS) {
      Log("reflections: could not create the aim trace's pipeline layout");
      return VK_NULL_HANDLE;
    }
    g_aim_layout = layout;
    g_aim_layout_base = base;
    g_aim_layout_cube = cube_layout;
    Log(std::format("reflections: cubemap aiming ready (the cubemap pass's set layout 0x{:X} as set 3)",
                    Opaque(cube_layout)));
    return layout;
  } catch (...) {
    return VK_NULL_HANDLE;
  }
}

thread_local int t_leaf_fail = 0;  // LastLeafSetFailure (Dec 12 2026, band-aid item 42 probe)
int LastLeafSetFailure() { return t_leaf_fail; }

bool LeafSetForFrame(LeafBinding* leaf) {
  t_leaf_fail = 0;
  if (leaf == nullptr || !LeavesWanted()) return false;
  // Dec 8 2026 (bug skim): the set this frame's draws use, as RecordReflectionScene took it for the slot it just
  // recorded on this thread (until then the last fill's set was bound: the game's previous one).
  const std::uint64_t set = t_bound_set;
  const std::uint64_t layout = t_bound_set_layout;
  if (layout == 0u || set == 0u) {
    t_leaf_fail = 1;
    return false;
  }
  // RT review 2: still alive with the same allocation serial (checked again at the bind).
  if (g_set_lifetime_hooked.load(std::memory_order_acquire) && SetSerial(set) != t_bound_serial) {
    g_frame_set_rejected.fetch_add(1u, std::memory_order_relaxed);
    t_leaf_fail = 2;
    return false;
  }
  std::uint32_t dynamic = 0u;
  leaf->no_gi = false;
  {
    const std::shared_lock lock(g_leaf_layouts_mutex);
    const auto found = g_leaf_set_layouts.find(layout);
    if (found != g_leaf_set_layouts.end()) {
      dynamic = found->second;
    } else if (const auto cut = g_leaf_cut_layouts.find(layout); cut != g_leaf_cut_layouts.end()) {
      dynamic = cut->second;  // Dec 10 2026: a no-GI set 4 (g_nogi_set)
      leaf->no_gi = true;
      t_leaf_fail = 4;
    } else {
      t_leaf_fail = 3;
      return false;
    }
  }
  leaf->set = FromOpaque<VkDescriptorSet>(set);
  leaf->layout = FromOpaque<VkDescriptorSetLayout>(layout);
  leaf->dynamic_count = dynamic;
  leaf->offsets = t_bound_offsets;
  // Dec 9 2026: set 5 (the cut-out set), checked as set 4; else set 4 again.
  leaf->cut_set = leaf->set;
  leaf->cut_layout = leaf->layout;
  leaf->cut_dynamic_count = dynamic;
  leaf->cut_offsets = leaf->offsets;
  const std::uint64_t cut = t_bound_cut_set, cut_layout = t_bound_cut_layout;
  if (cut != 0u && cut_layout != 0u && cut != set
      && (!g_set_lifetime_hooked.load(std::memory_order_acquire) || SetSerial(cut) == t_bound_cut_serial)) {
    std::optional<std::uint32_t> cut_dynamic;
    {
      const std::shared_lock lock(g_leaf_layouts_mutex);
      if (const auto found = g_leaf_cut_layouts.find(cut_layout); found != g_leaf_cut_layouts.end()) {
        cut_dynamic = found->second;
      } else if (const auto full = g_leaf_set_layouts.find(cut_layout); full != g_leaf_set_layouts.end()) {
        cut_dynamic = full->second;
      }
    }
    if (cut_dynamic.has_value()) {
      leaf->cut_set = FromOpaque<VkDescriptorSet>(cut);
      leaf->cut_layout = FromOpaque<VkDescriptorSetLayout>(cut_layout);
      leaf->cut_dynamic_count = *cut_dynamic;
      leaf->cut_offsets = t_bound_cut_offsets;
    }
  }
  return true;
}

// Under g_scene_mutex: the leaf trace layouts (plain and aimed), rebuilt when a set layout changes (old ones may be in
// flight: kept), and the empty set 3 of the plain one.
struct LeafLayoutCache {
  VkPipelineLayout layout = VK_NULL_HANDLE;
  VkPipelineLayout base = VK_NULL_HANDLE;
  VkDescriptorSetLayout cube = VK_NULL_HANDLE;
  VkDescriptorSetLayout game = VK_NULL_HANDLE;
  VkDescriptorSetLayout cut = VK_NULL_HANDLE;  // set 5 (Dec 9 2026)
};
// RT review 10 (Dec 9 2026): one entry per (trace layout, cubemap layout, game layout), made once. It was one slot per
// plain / aimed, and the glass pass and the aimed leaf trace (different cubemap layouts) plus the game's several bindless
// layouts flipped it nearly every frame: a new layout (and pipeline in sssr_runtime) each time, never freed.
std::vector<LeafLayoutCache> g_leaf_layouts;
VkDescriptorSetLayout g_leaf_empty_set_layout = VK_NULL_HANDLE;

VkPipelineLayout ReflectionLeafPipelineLayout(const ReflectionTraceInfo& info, VkDescriptorSetLayout cube_layout,
                                              VkDescriptorSetLayout game_layout, VkDescriptorSetLayout cut_layout) {
  if (!LeavesWanted() || game_layout == VK_NULL_HANDLE) return VK_NULL_HANDLE;
  if (cut_layout == VK_NULL_HANDLE) cut_layout = game_layout;  // set 5 = set 4 without a cut-out set
  const VkPipelineLayout base = ReflectionPipelineLayout(info);
  if (base == VK_NULL_HANDLE) return VK_NULL_HANDLE;
  try {
    const VkDevice device = g_device.load(std::memory_order_acquire);
    const std::lock_guard lock(g_scene_mutex);
    auto& sc = g_scene;
    for (const auto& cache : g_leaf_layouts) {
      if (cache.base == base && cache.cube == cube_layout && cache.game == game_layout && cache.cut == cut_layout) {
        return cache.layout;
      }
    }
    // Never in practice (a handful of game layouts x trace layouts; a resize adds a few): refuse rather than churn.
    if (g_leaf_layouts.size() >= 256u) {
      static std::atomic<bool> logged{false};
      if (!logged.exchange(true)) Log("leaves: 256 leaf trace layouts made; no more (the plain trace runs for new ones)");
      return VK_NULL_HANDLE;
    }
    if (cube_layout == VK_NULL_HANDLE && g_leaf_empty_set_layout == VK_NULL_HANDLE) {
      VkDescriptorSetLayoutCreateInfo empty = {};
      empty.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
      if (g_vk.create_set_layout == nullptr
          || g_vk.create_set_layout(device, &empty, nullptr, &g_leaf_empty_set_layout) != VK_SUCCESS) {
        g_leaf_empty_set_layout = VK_NULL_HANDLE;
        Log("leaves: could not create the empty set layout");
        return VK_NULL_HANDLE;
      }
    }
    // Sets 0-2 and the push constants exactly as the trace layout's (sets bound with either stay valid for the other).
    const std::array<VkDescriptorSetLayout, 6> sets = {
        info.set0_layout, info.set1_layout, sc.set_layout,
        cube_layout != VK_NULL_HANDLE ? cube_layout : g_leaf_empty_set_layout, game_layout, cut_layout};
    VkPipelineLayoutCreateInfo layout_info = {};
    layout_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layout_info.setLayoutCount = static_cast<std::uint32_t>(sets.size());
    layout_info.pSetLayouts = sets.data();
    layout_info.pushConstantRangeCount = info.push_ranges != nullptr ? info.push_range_count : 0u;
    layout_info.pPushConstantRanges = info.push_ranges;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    if (g_vk.create_pipeline_layout(device, &layout_info, nullptr, &layout) != VK_SUCCESS) {
      Log("leaves: could not create the leaf trace's pipeline layout");
      return VK_NULL_HANDLE;
    }
    g_leaf_layouts.push_back({layout, base, cube_layout, game_layout, cut_layout});
    Log(std::format("leaves: see-through leaves trace ready ({}, the game's bindless set layout 0x{:X} as set 4, "
                    "cubemap layout 0x{:X}, cut-out layout 0x{:X} as set 5; {} made)",
                    cube_layout != VK_NULL_HANDLE ? "with cubemap aiming" : "plain", Opaque(game_layout),
                    Opaque(cube_layout), Opaque(cut_layout), g_leaf_layouts.size()));
    return layout;
  } catch (...) {
    return VK_NULL_HANDLE;
  }
}

// RTAO history (Dec 2), under g_scene_mutex at the SSR pass after the scene update: the game's motion vectors of
// this frame into this slot (detroit_rt_scene_motion), read by the next frame's RTAO history pass. The game's
// set 0 (its SSR set: constants, BaseMotionVectors) is still bound; sets 0-1 stay valid (same layout).
void RecordMotionCopy(VkCommandBuffer cb, std::uint32_t slot_index, const ReflectionTraceInfo& info) {
  const gpu_crash::Scope crash_mark(cb, gpu_crash::Pass::kRtMotionCopy);
  auto& sc = g_scene;
  auto& slot = sc.slots[slot_index];
  if (!AoMotionEnabled() || sc.motion_pipeline == VK_NULL_HANDLE || slot.motion.buffer == VK_NULL_HANDLE) return;
  // Dispatched over the larger of the motion vectors' size (RTAO probe 4) and the SSR pass's; the shader keeps
  // to the image's own size.
  const std::uint64_t desc = g_mv_image_desc.load(std::memory_order_relaxed);
  const std::uint32_t width = std::max(static_cast<std::uint32_t>(desc & 0xFFFFu), info.width);
  const std::uint32_t height = std::max(static_cast<std::uint32_t>((desc >> 16u) & 0xFFFFu), info.height);
  if (width == 0u || height == 0u) return;
  // This slot's buffer was last read by an AO pass two or more frames ago (ordered by the game's semaphores).
  g_vk.cmd_bind_pipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, sc.motion_pipeline);
  g_vk.cmd_bind_sets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, sc.layout, 2u, 1u, &slot.set, 0u, nullptr);
  g_vk.cmd_dispatch(cb, (width + 7u) / 8u, (height + 7u) / 8u, 1u);
  slot.motion_record = slot.record;
  ++g_motion_copies;
}

bool RecordReflectionScene(VkCommandBuffer command_buffer, const ReflectionTraceInfo& info, VkDescriptorSet* scene_set) {
  const gpu_crash::Scope crash_mark(command_buffer, gpu_crash::Pass::kRtReflections);
  if (!ReflectionsWanted() || command_buffer == VK_NULL_HANDLE || scene_set == nullptr) return false;
  try {
    const VkDevice device = g_device.load(std::memory_order_acquire);
    const std::lock_guard lock(g_scene_mutex);
    auto& sc = g_scene;
    if (!EnsureScene(device) || sc.layout == VK_NULL_HANDLE || sc.instances_pipeline == VK_NULL_HANDLE) return false;
    const auto slot_index = static_cast<std::uint32_t>(sc.frame++ % kSceneSlots);
    auto& slot = sc.slots[slot_index];
    slot.record = static_cast<std::uint32_t>(sc.frame & 0xFFFFFFFFull);
    slot.camera_kind = g_camera_kind_last.load(std::memory_order_relaxed);
    slot.camera_off_move = g_camera_off_move_last.load(std::memory_order_relaxed);
    slot.camera_off_turn = g_camera_off_turn_last.load(std::memory_order_relaxed);
    slot.camera_held = g_camera_held_last.load(std::memory_order_relaxed);
    slot.width = info.width;
    slot.height = info.height;
    slot.ghost_passes = false;
    slot.camera_valid = info.inv_view != nullptr && info.view != nullptr;
    if (slot.camera_valid) {
      std::memcpy(slot.camera_inv_view.data(), info.inv_view, 64u);
      std::memcpy(slot.camera_view.data(), info.view, 64u);
    }
    {
      const std::lock_guard ssr_lock(g_ssr_cbs_mutex);
      g_ssr_cbs[Opaque(command_buffer)] = slot_index;
    }
    std::uint64_t frame_set_serial = 0u, frame_set_frame = 0u;
    std::uint32_t bound_kind = 0u;  // Dec 10 2026 (pop lines): 0 this present's set, 1 the last present's, 2 no-GI, 3 none
    {
      const std::lock_guard set_lock(g_frame_set_mutex);
      slot.leaf_set = g_frame_set;
      slot.leaf_layout = g_frame_set_layout;
      t_bound_offsets = g_frame_set_offsets;
      frame_set_serial = g_frame_set_serial;
      frame_set_frame = g_frame_set_frame;
      {
        // Dec 11 2026 (prevset, default on): always the previous present's set when it is the last present's (alive:
        // checked below), whether or not this present's was published before this record.
        const std::uint64_t now_present = g_probe_frame.load(std::memory_order_relaxed);
        if (g_prev_set_live.load(std::memory_order_relaxed) != 0) {
          if (frame_set_frame >= now_present && g_prev_frame_set != 0u && g_prev_frame_set_frame + 1u >= now_present) {
            slot.leaf_set = g_prev_frame_set;
            slot.leaf_layout = g_prev_frame_set_layout;
            t_bound_offsets = g_prev_frame_set_offsets;
            frame_set_serial = g_prev_frame_set_serial;
            frame_set_frame = g_prev_frame_set_frame;
          }
        }
      }
      // Dec 10 2026 (the Hostage): no set with the GI bindings this present, but one without them: bind that (no-GI
      // variant). RtPocNoGiSet=0 turns it off.
      static const bool nogi_wanted = ReadPresetValue("RtPocNoGiSet", 1.f) >= 0.5f;
      const std::uint64_t present = g_probe_frame.load(std::memory_order_relaxed);
      // Dec 11 2026 (the author: the reflections still flicker with Object Materials on; the pop lines: bound set
      // this / noGI / this every other frame at the Eden Club, and on the noGI frames ~70,000-100,000 material reads per
      // frame out of bounds ("word past its buffer", "texture number") and the game's GI found 0 times): the GI set is
      // published by the main-view draws' flush, which on every other frame comes after this record. Only when no GI set
      // was seen this or the last present (a level without one: the Hostage) is the no-GI set bound; otherwise the last
      // present's GI set (same layout as the fill's material rows; the lifetime check below still applies).
      if (nogi_wanted && g_nogi_set != 0u && g_nogi_set_frame >= present
          && (slot.leaf_set == 0u || frame_set_frame + 1u < present)) {
        slot.leaf_set = g_nogi_set;
        slot.leaf_layout = g_nogi_set_layout;
        t_bound_offsets = g_nogi_set_offsets;
        frame_set_serial = g_nogi_set_serial;
        frame_set_frame = g_nogi_set_frame;
        g_nogi_bound.fetch_add(1u, std::memory_order_relaxed);
        bound_kind = 2u;
      }
    }
    // RT review 2 (Dec 9 2026): bind only a set published this or the last present and still alive with the serial it
    // was published with (not one freed, reset with its pool, or left over from before a load).
    if (slot.leaf_set != 0u) {
      // Dec 9 2026 (leaves never placed): the set bound here came from this present's draws or the last one's.
      (frame_set_frame >= g_probe_frame.load(std::memory_order_relaxed) ? g_bound_from_this : g_bound_from_last)
          .fetch_add(1u, std::memory_order_relaxed);
    }
    if (slot.leaf_set != 0u && g_set_lifetime_hooked.load(std::memory_order_acquire)) {
      const std::uint64_t now = g_probe_frame.load(std::memory_order_relaxed);
      if (frame_set_serial == 0u || frame_set_frame + 1u < now || SetSerial(slot.leaf_set) != frame_set_serial) {
        slot.leaf_set = 0u;
        slot.leaf_layout = 0u;
        frame_set_serial = 0u;
        g_frame_set_rejected.fetch_add(1u, std::memory_order_relaxed);
      }
    }
    if (bound_kind != 2u) {
      bound_kind = slot.leaf_set == 0u ? 3u
                   : (frame_set_frame >= g_probe_frame.load(std::memory_order_relaxed) ? 0u : 1u);
    }
    g_bound_kind_ring[slot.record & 63u].store(bound_kind | (slot.record << 2u), std::memory_order_relaxed);
    t_bound_set = slot.leaf_set;
    t_bound_set_layout = slot.leaf_layout;
    t_bound_serial = frame_set_serial;
    // Dec 9 2026: the cut-out set (set 5), with the same checks; without one (or when it fails them) set 5 = set 4.
    {
      std::uint64_t cut = 0u, cut_layout = 0u, cut_serial = 0u, cut_frame = 0u;
      std::array<std::uint32_t, 16> cut_offsets = {};
      {
        const std::lock_guard set_lock(g_frame_set_mutex);
        cut = g_cut_set;
        cut_layout = g_cut_set_layout;
        cut_serial = g_cut_set_serial;
        cut_frame = g_cut_set_frame;
        cut_offsets = g_cut_set_offsets;
      }
      const std::uint64_t now = g_probe_frame.load(std::memory_order_relaxed);
      const bool cut_ok = cut != 0u && cut_layout != 0u && slot.leaf_set != 0u && cut_frame + 1u >= now
                          && (!g_set_lifetime_hooked.load(std::memory_order_acquire)
                              || (cut_serial != 0u && SetSerial(cut) == cut_serial));
      if (cut_ok) {
        slot.cut_set = cut;
        slot.cut_layout = cut_layout;
        t_bound_cut_set = cut;
        t_bound_cut_layout = cut_layout;
        t_bound_cut_serial = cut_serial;
        t_bound_cut_offsets = cut_offsets;
        g_cut_bound.fetch_add(1u, std::memory_order_relaxed);
      } else {
        slot.cut_set = slot.leaf_set;
        slot.cut_layout = slot.leaf_layout;
        t_bound_cut_set = slot.leaf_set;
        t_bound_cut_layout = slot.leaf_layout;
        t_bound_cut_serial = frame_set_serial;
        t_bound_cut_offsets = t_bound_offsets;
      }
    }
    ++sc.stats.ssr_records;
    ProbeNoteSsrRecordLocked(Opaque(command_buffer));  // cubemap probe: CPU record order (counter only)
    // Nothing built yet, or this slot never filled: the screen-space trace this frame.
    if (sc.fills == 0u || !slot.initialised) return false;
    RecordSceneUpdate(command_buffer, slot_index, sc.layout, sc.instances_pipeline, sc.ghost_clear_pipeline,
                      sc.ghost_budget_pipeline, sc.ghost_append_pipeline);
    slot.update_record = slot.record;  // RTAO: this frame's build is in the game's command buffer
    RecordMotionCopy(command_buffer, slot_index, info);  // RTAO history: this frame's motion vectors
    *scene_set = slot.set;
    ++sc.stats.ssr_traced;
    return true;
  } catch (...) {
    return false;
  }
}

void OnDeviceCreated(VkInstance instance, VkPhysicalDevice physical_device,
                     PFN_vkGetInstanceProcAddr get_instance_proc_addr, VkDevice device,
                     PFN_vkGetDeviceProcAddr get_device_proc_addr, PFN_vkSetDeviceLoaderData set_loader_data,
                     const VkDeviceCreateInfo* create_info, bool ray_tracing_enabled, const std::string& device_text) {
  // Albedo probe (Dec 2, log only, RtPocAlbedoProbe=1): independent of RtPoc's mode.
  try {
    albedo_probe::OnDeviceCreated(instance, physical_device, get_instance_proc_addr, device, get_device_proc_addr);
  } catch (...) {
  }
  if (!EnabledAtStartup() || get_device_proc_addr == nullptr) return;
  g_set_loader_data = set_loader_data;
  g_get_device_proc_addr = get_device_proc_addr;  // for the saved pipeline cache (Dec 7 2026)
  const auto load = [&](const char* name) { return get_device_proc_addr(device, name); };
#define RT_POC_LOAD(member, type, name) g_vk.member = reinterpret_cast<type>(load(name))
  RT_POC_LOAD(create_buffer, PFN_vkCreateBuffer, "vkCreateBuffer");
  RT_POC_LOAD(device_wait_idle, PFN_vkDeviceWaitIdle, "vkDeviceWaitIdle");
  RT_POC_LOAD(destroy_buffer, PFN_vkDestroyBuffer, "vkDestroyBuffer");
  RT_POC_LOAD(buffer_requirements, PFN_vkGetBufferMemoryRequirements, "vkGetBufferMemoryRequirements");
  RT_POC_LOAD(allocate_memory, PFN_vkAllocateMemory, "vkAllocateMemory");
  RT_POC_LOAD(free_memory, PFN_vkFreeMemory, "vkFreeMemory");
  RT_POC_LOAD(bind_buffer_memory, PFN_vkBindBufferMemory, "vkBindBufferMemory");
  RT_POC_LOAD(map_memory, PFN_vkMapMemory, "vkMapMemory");
  RT_POC_LOAD(buffer_address, PFN_vkGetBufferDeviceAddress, "vkGetBufferDeviceAddress");
  if (g_vk.buffer_address == nullptr) RT_POC_LOAD(buffer_address, PFN_vkGetBufferDeviceAddress, "vkGetBufferDeviceAddressKHR");
  RT_POC_LOAD(create_image, PFN_vkCreateImage, "vkCreateImage");
  RT_POC_LOAD(destroy_image, PFN_vkDestroyImage, "vkDestroyImage");
  RT_POC_LOAD(image_requirements, PFN_vkGetImageMemoryRequirements, "vkGetImageMemoryRequirements");
  RT_POC_LOAD(bind_image_memory, PFN_vkBindImageMemory, "vkBindImageMemory");
  RT_POC_LOAD(create_image_view, PFN_vkCreateImageView, "vkCreateImageView");
  RT_POC_LOAD(destroy_image_view, PFN_vkDestroyImageView, "vkDestroyImageView");
  RT_POC_LOAD(create_sampler, PFN_vkCreateSampler, "vkCreateSampler");
  RT_POC_LOAD(create_shader_module, PFN_vkCreateShaderModule, "vkCreateShaderModule");
  RT_POC_LOAD(destroy_shader_module, PFN_vkDestroyShaderModule, "vkDestroyShaderModule");
  RT_POC_LOAD(create_set_layout, PFN_vkCreateDescriptorSetLayout, "vkCreateDescriptorSetLayout");
  RT_POC_LOAD(create_pipeline_layout, PFN_vkCreatePipelineLayout, "vkCreatePipelineLayout");
  RT_POC_LOAD(destroy_pipeline_layout, PFN_vkDestroyPipelineLayout, "vkDestroyPipelineLayout");
  RT_POC_LOAD(create_graphics_pipelines, PFN_vkCreateGraphicsPipelines, "vkCreateGraphicsPipelines");
  RT_POC_LOAD(destroy_pipeline, PFN_vkDestroyPipeline, "vkDestroyPipeline");
  RT_POC_LOAD(create_compute_pipelines, PFN_vkCreateComputePipelines, "vkCreateComputePipelines");
  RT_POC_LOAD(create_descriptor_pool, PFN_vkCreateDescriptorPool, "vkCreateDescriptorPool");
  RT_POC_LOAD(allocate_descriptor_sets, PFN_vkAllocateDescriptorSets, "vkAllocateDescriptorSets");
  RT_POC_LOAD(free_descriptor_sets, PFN_vkFreeDescriptorSets, "vkFreeDescriptorSets");
  RT_POC_LOAD(reset_descriptor_pool, PFN_vkResetDescriptorPool, "vkResetDescriptorPool");
  RT_POC_LOAD(destroy_descriptor_pool, PFN_vkDestroyDescriptorPool, "vkDestroyDescriptorPool");
  RT_POC_LOAD(update_descriptor_sets, PFN_vkUpdateDescriptorSets, "vkUpdateDescriptorSets");
  RT_POC_LOAD(create_query_pool, PFN_vkCreateQueryPool, "vkCreateQueryPool");
  RT_POC_LOAD(destroy_query_pool, PFN_vkDestroyQueryPool, "vkDestroyQueryPool");
  RT_POC_LOAD(cmd_write_as_properties, PFN_vkCmdWriteAccelerationStructuresPropertiesKHR,
              "vkCmdWriteAccelerationStructuresPropertiesKHR");
  RT_POC_LOAD(query_results, PFN_vkGetQueryPoolResults, "vkGetQueryPoolResults");
  RT_POC_LOAD(create_command_pool, PFN_vkCreateCommandPool, "vkCreateCommandPool");
  RT_POC_LOAD(allocate_command_buffers, PFN_vkAllocateCommandBuffers, "vkAllocateCommandBuffers");
  RT_POC_LOAD(reset_command_pool, PFN_vkResetCommandPool, "vkResetCommandPool");
  RT_POC_LOAD(begin_command_buffer, PFN_vkBeginCommandBuffer, "vkBeginCommandBuffer");
  RT_POC_LOAD(end_command_buffer, PFN_vkEndCommandBuffer, "vkEndCommandBuffer");
  RT_POC_LOAD(create_fence, PFN_vkCreateFence, "vkCreateFence");
  RT_POC_LOAD(fence_status, PFN_vkGetFenceStatus, "vkGetFenceStatus");
  RT_POC_LOAD(reset_fences, PFN_vkResetFences, "vkResetFences");
  RT_POC_LOAD(queue_submit, PFN_vkQueueSubmit, "vkQueueSubmit");
  RT_POC_LOAD(create_semaphore, PFN_vkCreateSemaphore, "vkCreateSemaphore");
  RT_POC_LOAD(destroy_semaphore, PFN_vkDestroySemaphore, "vkDestroySemaphore");
  RT_POC_LOAD(queue_wait_idle, PFN_vkQueueWaitIdle, "vkQueueWaitIdle");
  RT_POC_LOAD(queue_submit2, PFN_vkQueueSubmit2, "vkQueueSubmit2");
  if (g_vk.queue_submit2 == nullptr) RT_POC_LOAD(queue_submit2, PFN_vkQueueSubmit2, "vkQueueSubmit2KHR");
  RT_POC_LOAD(get_device_queue, PFN_vkGetDeviceQueue, "vkGetDeviceQueue");
  RT_POC_LOAD(cmd_barrier, PFN_vkCmdPipelineBarrier, "vkCmdPipelineBarrier");
  RT_POC_LOAD(cmd_bind_pipeline, PFN_vkCmdBindPipeline, "vkCmdBindPipeline");
  RT_POC_LOAD(cmd_bind_sets, PFN_vkCmdBindDescriptorSets, "vkCmdBindDescriptorSets");
  RT_POC_LOAD(cmd_dispatch, PFN_vkCmdDispatch, "vkCmdDispatch");
  RT_POC_LOAD(cmd_push_constants, PFN_vkCmdPushConstants, "vkCmdPushConstants");
  RT_POC_LOAD(cmd_fill_buffer, PFN_vkCmdFillBuffer, "vkCmdFillBuffer");
  RT_POC_LOAD(cmd_copy_buffer, PFN_vkCmdCopyBuffer, "vkCmdCopyBuffer");
  RT_POC_LOAD(cmd_reset_query_pool, PFN_vkCmdResetQueryPool, "vkCmdResetQueryPool");
  RT_POC_LOAD(cmd_timestamp, PFN_vkCmdWriteTimestamp, "vkCmdWriteTimestamp");
  RT_POC_LOAD(create_as, PFN_vkCreateAccelerationStructureKHR, "vkCreateAccelerationStructureKHR");
  RT_POC_LOAD(destroy_as, PFN_vkDestroyAccelerationStructureKHR, "vkDestroyAccelerationStructureKHR");
  RT_POC_LOAD(as_sizes, PFN_vkGetAccelerationStructureBuildSizesKHR, "vkGetAccelerationStructureBuildSizesKHR");
  RT_POC_LOAD(cmd_build_as, PFN_vkCmdBuildAccelerationStructuresKHR, "vkCmdBuildAccelerationStructuresKHR");
  RT_POC_LOAD(as_address, PFN_vkGetAccelerationStructureDeviceAddressKHR, "vkGetAccelerationStructureDeviceAddressKHR");
  RT_POC_LOAD(cmd_copy_as, PFN_vkCmdCopyAccelerationStructureKHR, "vkCmdCopyAccelerationStructureKHR");
#undef RT_POC_LOAD
  g_device.store(device, std::memory_order_release);
  if (ReflectionsWanted()) {
    try {
      ProbeLogDeviceFeatures(instance, physical_device, get_instance_proc_addr, create_info);  // cubemap probe
    } catch (...) {
    }
  }
  if (create_info != nullptr && create_info->pQueueCreateInfos != nullptr) {
    for (std::uint32_t i = 0u; i < create_info->queueCreateInfoCount; ++i) {
      g_queue_families.emplace_back(create_info->pQueueCreateInfos[i].queueFamilyIndex,
                                    create_info->pQueueCreateInfos[i].queueCount);
    }
  }
  if (get_instance_proc_addr != nullptr && physical_device != VK_NULL_HANDLE) {
    const auto memory = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(
        get_instance_proc_addr(instance, "vkGetPhysicalDeviceMemoryProperties"));
    const auto properties = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(
        get_instance_proc_addr(instance, "vkGetPhysicalDeviceProperties"));
    if (memory != nullptr) memory(physical_device, &g_memory_properties);
    g_memory_properties2 = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties2>(
        get_instance_proc_addr(instance, "vkGetPhysicalDeviceMemoryProperties2"));
    g_physical_device = physical_device;
    if (properties != nullptr) {
      VkPhysicalDeviceProperties p = {};
      properties(physical_device, &p);
      g_timestamp_period_ns = p.limits.timestampPeriod;
    }
  }
  if (!DeviceFeaturesWanted()) {
    Log("device created without ray tracing on purpose (RtPoc=" + std::to_string(ModeAtStartup())
        + ": draw records only)");
    return;
  }
  if (!ray_tracing_enabled) {
    Log("device created WITHOUT ray tracing: " + device_text);
    return;
  }
  const bool functions = g_vk.buffer_address != nullptr && g_vk.create_as != nullptr && g_vk.destroy_as != nullptr
                         && g_vk.as_sizes != nullptr && g_vk.cmd_build_as != nullptr && g_vk.as_address != nullptr;
  Log(std::format("device created with ray tracing ({}); ray-tracing functions {}; {} memory types, timestamp {:.2f} ns; "
                  "loader callback {}",
                  device_text, functions ? "loaded" : "MISSING", g_memory_properties.memoryTypeCount,
                  g_timestamp_period_ns, g_set_loader_data != nullptr ? "found" : "MISSING"));
  if (!functions) return;
  g_ray_tracing_ready.store(true, std::memory_order_release);
  // The game's buffers get device addresses only when the scene is going to be built.
  if (RecordsWanted()) g_buffer_hooks_ready.store(true, std::memory_order_release);
}

void OnDeviceDestroyed(VkDevice device) {
  if (!EnabledAtStartup() || g_device.load(std::memory_order_acquire) != device) return;
  g_ray_tracing_ready.store(false, std::memory_order_release);
  g_buffer_hooks_ready.store(false, std::memory_order_release);
  // Our own submits (scene builds, the RTAO-done signal) must be finished before what they use is freed; the game
  // waits for its own work, but Vulkan does not wait for ours (Dec 5 2026 overnight review). Dec 8 2026 (bug skim): not
  // vkDeviceWaitIdle any more (the layer's note: a device-idle wait at destroy stranded Detroit's shutdown thread in the
  // NVIDIA driver after Alt+F4). Our own fences only, polled for at most 2 s.
  try {
    std::vector<VkFence> ours;
    {
      const std::lock_guard lock(g_scene_mutex);
      for (const auto& build : g_scene.builds) {
        if (build.fence != VK_NULL_HANDLE) ours.push_back(build.fence);
      }
      for (const auto& slot : g_scene.slots) {
        if (slot.fence != VK_NULL_HANDLE && slot.fence_used) ours.push_back(slot.fence);
      }
    }
    if (g_vk.fence_status != nullptr && !ours.empty()) {
      const std::uint64_t start = NowMs();
      const std::uint64_t until = start + 2000u;
      std::uint32_t busy = 0u;
      for (const VkFence fence : ours) {
        while (g_vk.fence_status(device, fence) == VK_NOT_READY && NowMs() < until) Sleep(1);
        if (g_vk.fence_status(device, fence) == VK_NOT_READY) ++busy;
      }
      Log(std::format("device destroyed: waited {} ms for {} of DGI's own fences ({} still busy; no device-idle wait)",
                      NowMs() - start, ours.size(), busy));
    }
  } catch (...) {
  }
  // The scene's structures and pools (Dec 5 2026 code review, Dec 2 Worth 26). The game has finished all its work
  // before destroying the device (Vulkan requires it). Still left to the driver: the slots' small buffers, pipelines,
  // build contexts.
  try {
    const std::lock_guard lock(g_scene_mutex);
    auto& sc = g_scene;
    if (g_vk.destroy_as != nullptr) {
      FreeResetLeftovers(device, true);
      // As ResetScene: dead entries' structures were already freed (eviction), so only living ones and the
      // placeholder (entry 0).
      for (std::size_t i = 0u; i < sc.blas.size(); ++i) {
        auto& blas = sc.blas[i];
        if (blas.handle != VK_NULL_HANDLE && (i == 0u || blas.alive)) g_vk.destroy_as(device, blas.handle, nullptr);
        blas.handle = VK_NULL_HANDLE;
      }
      for (const auto& r : sc.retired_structures) {
        if (r.handle != VK_NULL_HANDLE) g_vk.destroy_as(device, r.handle, nullptr);
      }
      sc.retired_structures.clear();
      PoolDestroy(device, sc.structures);
      PoolDestroy(device, sc.index_pool);
    }
  } catch (...) {
  }
  {
    const std::lock_guard lock(g_ao_done_mutex);
    if (g_ao_done_semaphore != VK_NULL_HANDLE && g_vk.destroy_semaphore != nullptr) {
      g_vk.destroy_semaphore(device, g_ao_done_semaphore, nullptr);
    }
    g_ao_done_semaphore = VK_NULL_HANDLE;
    g_ao_done_pending.store(false, std::memory_order_release);
    if (g_build_done_semaphore != VK_NULL_HANDLE && g_vk.destroy_semaphore != nullptr) {
      g_vk.destroy_semaphore(device, g_build_done_semaphore, nullptr);
    }
    g_build_done_semaphore = VK_NULL_HANDLE;
    g_build_done_pending.store(false, std::memory_order_release);
  }
  {
    const std::lock_guard lock(g_built_mutex);  // RT review 1: the scene-built semaphores
    for (auto& b : g_scene_built) {
      const VkSemaphore semaphore = b.semaphore.exchange(VK_NULL_HANDLE, std::memory_order_acq_rel);
      if (semaphore != VK_NULL_HANDLE && g_vk.destroy_semaphore != nullptr) {
        g_vk.destroy_semaphore(device, semaphore, nullptr);
      }
      b.pending.store(false, std::memory_order_release);
      b.record.store(0u, std::memory_order_release);
    }
  }
  g_device.store(VK_NULL_HANDLE, std::memory_order_release);
}

void NoteBufferDestroyed(std::uint64_t buffer) {
  if (!RecordsWanted()) return;
  try {
    ForgetGameBuffer(buffer);
  } catch (...) {
  }
}

void NoteAoPassRecorded(std::uint64_t command_buffer) {
  if (command_buffer == 0u || !ReflectionsWanted() || !g_ray_tracing_ready.load(std::memory_order_acquire)) return;
  try {
    const std::uint64_t seq = g_probe_seq.fetch_add(1u, std::memory_order_relaxed) + 1u;
    g_ao_recorded_count.fetch_add(1u, std::memory_order_relaxed);
    const std::lock_guard lock(g_ao_probe_mutex);
    if (g_ao_recorded.size() >= 64u) {
      g_ao_recorded.erase(g_ao_recorded.begin());
      ++g_ao_unmatched;
    }
    g_ao_recorded.push_back({command_buffer, seq});
  } catch (...) {
  }
}

bool TakeAoScene(VkCommandBuffer command_buffer, void* params, AoSceneInfo* info) {
  if (info == nullptr) return false;
  *info = {};
  if (params != nullptr) std::memset(params, 0, kAoParamsBytes);  // invalid until the submit writes it
  if (command_buffer == VK_NULL_HANDLE || params == nullptr || !ReflectionsWanted()
      || !g_ray_tracing_ready.load(std::memory_order_acquire)) {
    return false;
  }
  try {
    const VkDevice device = g_device.load(std::memory_order_acquire);
    const std::lock_guard lock(g_scene_mutex);
    auto& sc = g_scene;
    if (!EnsureScene(device)) return false;
    info->set_layout = sc.set_layout;
    const auto& last = g_last_scene;
    // Test builds' "aoscene=1" (Dec 12 2026, root cause D): this frame's scene, as TakeSceneForPass; the submit's
    // scene-built check (AoSceneBuilt) leaves the frame untraced if its build signal is not submitted yet.
    if (g_ao_this_frame_live.load(std::memory_order_relaxed) != 0) {
      AoParams entry;
      bool found = false;
      {
        const std::lock_guard ssr_lock(g_ssr_cbs_mutex);
        std::uint32_t best = kSceneSlots;
        std::uint32_t best_record = 0u;
        for (const auto& [cb, slot_index] : g_ssr_cbs) {
          if (slot_index >= kSceneSlots || !sc.slots[slot_index].camera_valid) continue;
          const std::uint32_t record = sc.slots[slot_index].record;
          if (best == kSceneSlots || static_cast<std::int32_t>(record - best_record) > 0) {
            best = slot_index;
            best_record = record;
          }
        }
        if (best != kSceneSlots && (!last.valid || static_cast<std::int32_t>(best_record - last.record) > 0)) {
          entry.params = params;
          entry.slot = best;
          entry.record = best_record;
          entry.epoch = g_world_epoch.load(std::memory_order_acquire);
          entry.view = sc.slots[best].camera_view;
          entry.scene_held = sc.slots[best].camera_held;
          entry.this_frame = true;
          g_ao_param_cbs[Opaque(command_buffer)] = entry;
          found = true;
        }
      }
      if (found) {
        g_ao_scene_this_frame.fetch_add(1u, std::memory_order_relaxed);
        NoteStateChange(DiagState::kAo, 1, "RTAO: tracing the RT scene");
        ++g_ao_stats.taken;
        info->set = sc.slots[entry.slot].set;
        return true;
      }
    }
    // The last finished scene, unless its slot has been taken again since (its record changes at the SSR
    // record that takes it) or the RT world space restarted.
    if (!last.valid || sc.slots[last.slot].record != last.record
        || last.epoch != g_world_epoch.load(std::memory_order_acquire)) {
      ++g_ao_stats.no_scene;
      NoteStateChange(DiagState::kAo, 2, "RTAO: no finished RT scene (the game's AO is used)");
      if (SwitchReportOpen()) NoteSwitchEvent("AO: NOT traced (no finished scene; the game's AO)");
      return false;
    }
    // Nothing filled it lately (RT reflections off, Dec 4 2026): the game's AO, not a scene from long ago.
    const std::uint64_t now_ms = sssr::SteadyNowMs();
    if (now_ms > last.fill_ms && now_ms - last.fill_ms > sssr::GapLimitMs(kAoSceneMaxAgeMs)) {
      ++g_ao_stats.scene_too_old;
      NoteStateChange(DiagState::kAo, 3,
                      "RTAO: the last RT scene is too old (nothing filled it for over 250 ms; the game's AO is used)");
      if (SwitchReportOpen()) NoteSwitchEvent("AO: NOT traced (scene too old; the game's AO)");
      return false;
    }
    NoteStateChange(DiagState::kAo, 1, "RTAO: tracing the RT scene");
    AoParams entry;
    entry.params = params;
    entry.slot = last.slot;
    entry.record = last.record;
    entry.epoch = last.epoch;
    entry.view = last.view;
    entry.scene_held = sc.slots[last.slot].camera_held;
    {
      const std::lock_guard ssr_lock(g_ssr_cbs_mutex);
      g_ao_param_cbs[Opaque(command_buffer)] = entry;
#ifdef DETROIT_TEST_TOOLS
      // Root cause D probe for RT AO (Dec 12 2026): an SSR pass recorded and waiting for another slot than the last
      // scene's when this AO pass is recorded (as the contact pass's probe in TakeSceneForPass).
      bool newer_pending = false;
      for (const auto& [cb, slot_index] : g_ssr_cbs) {
        if (slot_index != last.slot) newer_pending = true;
      }
      (newer_pending ? g_ao_order_ssr_first : g_ao_order_ao_first).fetch_add(1u, std::memory_order_relaxed);
#endif
    }
    ++g_ao_stats.taken;
    if (g_ao_this_frame_live.load(std::memory_order_relaxed) != 0) g_ao_scene_last.fetch_add(1u, std::memory_order_relaxed);
    info->set = sc.slots[last.slot].set;
    return true;
  } catch (...) {
    return false;
  }
}

bool TakeSceneForPass(VkCommandBuffer command_buffer, void* params, AoSceneInfo* info) {
  if (info == nullptr) return false;
  *info = {};
  if (params != nullptr) std::memset(params, 0, 64u);  // invalid until the submit writes it
  if (command_buffer == VK_NULL_HANDLE || params == nullptr || !ReflectionsWanted()
      || !g_ray_tracing_ready.load(std::memory_order_acquire)) {
    return false;
  }
  try {
    const VkDevice device = g_device.load(std::memory_order_acquire);
    const std::lock_guard lock(g_scene_mutex);
    auto& sc = g_scene;
    if (!EnsureScene(device)) return false;
    info->set_layout = sc.set_layout;
    const auto& last = g_last_scene;
    const std::uint64_t epoch_now = g_world_epoch.load(std::memory_order_acquire);
    AoParams entry;
    entry.params = params;
    entry.history = false;
    bool this_frame = false;
    {
      const std::lock_guard ssr_lock(g_ssr_cbs_mutex);
      // Root cause D (Dec 12 2026, notes\Workflow\Band-aids.md): the RT sun shadows traced the LAST finished scene, so
      // moving objects were a frame behind there (hence the own-limbs gap in detroit_rt_sun_shadow). The final test
      // showed this frame's SSR pass recorded before this contact pass in 100 % of frames (probe below), and it is
      // submitted first on the same queue: so the contact pass binds the slot that SSR pass fills (its record and
      // camera are set when it is recorded). The submit still checks that slot's record and build signal
      // (WriteAoParams / AoSceneBuilt). Test builds' "sunscene=0": the last finished scene, as before.
      if (g_sun_this_frame_live.load(std::memory_order_relaxed) != 0) {
        std::uint32_t best = kSceneSlots;
        std::uint32_t best_record = 0u;
        for (const auto& [cb, slot_index] : g_ssr_cbs) {
          if (slot_index >= kSceneSlots || !sc.slots[slot_index].camera_valid) continue;
          const std::uint32_t record = sc.slots[slot_index].record;
          if (best == kSceneSlots || static_cast<std::int32_t>(record - best_record) > 0) {
            best = slot_index;
            best_record = record;
          }
        }
        if (best != kSceneSlots && (!last.valid || static_cast<std::int32_t>(best_record - last.record) > 0)) {
          entry.slot = best;
          entry.record = best_record;
          entry.epoch = epoch_now;
          entry.view = sc.slots[best].camera_view;
          entry.scene_held = sc.slots[best].camera_held;
          entry.this_frame = true;
          this_frame = true;
        }
      }
      if (!this_frame) {
        if (!last.valid || sc.slots[last.slot].record != last.record || last.epoch != epoch_now) return false;
        const std::uint64_t now_ms = sssr::SteadyNowMs();  // as TakeAoScene: no scene from long ago
        if (now_ms > last.fill_ms && now_ms - last.fill_ms > sssr::GapLimitMs(kAoSceneMaxAgeMs)) return false;
        entry.slot = last.slot;
        entry.record = last.record;
        entry.epoch = last.epoch;
        entry.view = last.view;
      }
      g_ao_param_cbs[Opaque(command_buffer)] = entry;
      (this_frame ? g_sun_scene_this_frame : g_sun_scene_last).fetch_add(1u, std::memory_order_relaxed);
#ifdef DETROIT_TEST_TOOLS
      // The probe that showed it (Dec 12 2026): an SSR pass recorded and waiting for another slot than the last
      // scene's when this contact pass is recorded.
      bool newer_pending = false;
      for (const auto& [cb, slot_index] : g_ssr_cbs) {
        if (slot_index != last.slot) newer_pending = true;
      }
      (newer_pending ? g_contact_order_ssr_first : g_contact_order_contact_first).fetch_add(1u, std::memory_order_relaxed);
#endif
    }
    info->set = sc.slots[entry.slot].set;
    return true;
  } catch (...) {
    return false;
  }
}

