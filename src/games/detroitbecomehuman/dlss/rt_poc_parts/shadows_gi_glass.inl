// RT sun shadows, specular occlusion, RT GI, the RT glass composite.
// Part of rt_poc.cpp: included at its original place inside it (rebuild Phase 2, Dec 11 2026: the code
// was moved unchanged, in the same order; not a standalone header).

// ---- RT sun shadows (Dec 2): settings, the axis probe and the log line -----------------------------------
std::atomic<int> g_shadow_live{-1};  // the F4 set: -1 by RtPocShadows, 0 off, 1 on
std::atomic<int> g_shadow_axes{-1};  // the conversion in use (0-3; -1 = not decided: the default, 0)
std::mutex g_shadow_stats_mutex;
std::array<std::uint64_t, kShadowStatWords> g_shadow_window = {};  // since the last log line
std::array<std::uint64_t, kShadowStatWords> g_shadow_total = {};   // since start (the axis choice)
std::uint64_t g_shadow_frames = 0u, g_shadow_no_scene = 0u, g_shadow_no_sun = 0u;

// ---- RT specular occlusion (Dec 2) ------------------------------------------------------------------------
std::atomic<int> g_spec_occ_live{-1};  // the F3 set: -1 by RtPocSpecOcc, 0 off, 1 on, 2 on + its debug view

int SpecularOcclusionMode() {
  static const bool on = ReadPresetValue("RtPocSpecOcc", 0.f) >= 0.5f;
  const int live = g_spec_occ_live.load(std::memory_order_relaxed);
  return live >= 0 ? live : (on ? 1 : 0);
}

void SetSpecularOcclusionLive(int mode) {
  g_spec_occ_live.store(std::clamp(mode, -1, 2), std::memory_order_relaxed);
}

std::atomic<float> g_spec_occ_radius_live{0.f};  // RT settings window (Dec 2 pm); 0 = the ini value

float SpecularOcclusionRadius() {
  static const float metres = std::clamp(ReadPresetValue("RtPocSpecOccRadius", 1.5f), 0.2f, 25.f);
  const float live = g_spec_occ_radius_live.load(std::memory_order_relaxed);
  return live > 0.f ? std::clamp(live, 0.2f, 25.f) : metres;
}

void SetSpecularOcclusionRadius(float metres) { g_spec_occ_radius_live.store(metres, std::memory_order_relaxed); }

bool GiProbeEnabled() {
  // Log only (its rays light nothing): test build only (Dec 3 2026).
  if constexpr (!renodx::games::detroitbecomehuman::kTestLogs) return false;
  static const bool on = ReadPresetValue("RtPocGiProbe", 1.f) >= 0.5f;
  return on;
}

// ---- RT GI (Dec 2) ----------------------------------------------------------------------------------------
std::atomic<int> g_gi_live{-1};  // the F2 set: -1 by RtPocGi, 0 off, 1 on

bool GiAvailable() {
  // Dec 2 pm (RT settings window): made whenever ray tracing runs, so the window can switch RT GI on live.
  // Dec 3 2026 (the author: ray tracing switched off must cost nothing): only when ray tracing starts at all, so a leftover
  // RtPocGi=1 with the switch off makes no RT GI image or pipeline.
  static const bool on = EnabledAtStartup() && (ReadPresetValue("RtPocGi", 0.f) >= 0.5f || ReflectionsWanted());
  return on;
}

bool GiEnabled() {
  if (!GiAvailable()) return false;
  const int live = g_gi_live.load(std::memory_order_relaxed);
  return live < 0 || live == 1;
}

void SetGiLive(int mode) { g_gi_live.store(std::clamp(mode, -1, 1), std::memory_order_relaxed); }

std::uint32_t GiRays() {
  static const auto rays = static_cast<std::uint32_t>(std::clamp(ReadPresetValue("RtPocGiRays", 2.f), 1.f, 8.f) + 0.5f);
  return rays;
}

std::uint32_t GiDivisor() {
  static const auto divisor =
      static_cast<std::uint32_t>(std::clamp(ReadPresetValue("RtPocGiDivisor", 2.f), 1.f, 4.f) + 0.5f);
  return divisor;
}

std::atomic<int> g_game_normals_live{-1};

bool GameNormalsEnabled() {
  static const bool on = ReadPresetValue("RtPocGameNormals", 1.f) >= 0.5f;
  const int live = g_game_normals_live.load(std::memory_order_relaxed);
  return live >= 0 ? live == 1 : on;
}

void SetGameNormalsLive(int mode) { g_game_normals_live.store(std::clamp(mode, -1, 1), std::memory_order_relaxed); }

// RT GI noise (Dec 2, the author: "the gi is really noisy"): Hilbert + R2 ray directions and a per-pixel frame count
// history (Microsoft's RTAO temporal supersampling) in place of white-noise rays and SSGI's 3x3-clipped blend.
std::atomic<int> g_gi_denoise_live{-1};

bool GiDenoiseEnabled() {
  // Default Old (0) since Dec 5 2026: with the seamless gather the author picked it ("i think we perfected it").
  static const bool on = ReadPresetValue("RtPocGiDenoise", 0.f) >= 0.5f;
  const int live = g_gi_denoise_live.load(std::memory_order_relaxed);
  return live >= 0 ? live == 1 : on;
}

void SetGiDenoiseLive(int mode) { g_gi_denoise_live.store(std::clamp(mode, -1, 1), std::memory_order_relaxed); }

// SVGF (DGI's GI denoiser, shared plumbing) on RT GI whatever the menu's "GI Denoiser" says: the test of Dec 2 pm
// showed the temporal pass alone leaves a few dark specks that SVGF removes (~0.6 ms).
std::atomic<int> g_gi_svgf_live{-1};

bool GiSvgfEnabled() {
  static const bool on = ReadPresetValue("RtPocGiSvgf", 1.f) >= 0.5f;
  const int live = g_gi_svgf_live.load(std::memory_order_relaxed);
  return live >= 0 ? live == 1 : on;
}

void SetGiSvgfLive(int mode) { g_gi_svgf_live.store(std::clamp(mode, -1, 1), std::memory_order_relaxed); }

// RT GI pre-blur (Dec 3, the author: "the GI is very noisy"): NRD's ReBLUR / ReLAX pre-pass in detroit_rt_gi_import.
std::atomic<int> g_gi_prefilter_live{-1};
std::atomic<float> g_gi_prefilter_radius_live{0.f};  // 0 = the ini value

bool GiPrefilterEnabled() {
  // Off by default (Dec 4): measured in the Hostage hallway it did not calm the GI (the same or more change per
  // frame, with or without history), and blurring long histories left cloudy patches.
  static const bool on = ReadPresetValue("RtPocGiPrefilter", 0.f) >= 0.5f;
  const int live = g_gi_prefilter_live.load(std::memory_order_relaxed);
  return live >= 0 ? live == 1 : on;
}

void SetGiPrefilterLive(int mode) { g_gi_prefilter_live.store(std::clamp(mode, -1, 1), std::memory_order_relaxed); }

float GiPrefilterRadius() {
  static const float radius = std::clamp(ReadPresetValue("RtPocGiPrefilterRadius", 3.f), 0.5f, 8.f);
  const float live = g_gi_prefilter_radius_live.load(std::memory_order_relaxed);
  return live > 0.f ? std::clamp(live, 0.5f, 8.f) : radius;
}

void SetGiPrefilterRadius(float radius) {
  g_gi_prefilter_radius_live.store(std::isfinite(radius) ? std::max(radius, 0.f) : 0.f, std::memory_order_relaxed);
}

// RT GI spike filter (Dec 4, the author: "fine grain / speckle", dark rooms): in detroit_rt_gi_import, each RT sample is
// held to its brightest neighbouring sample (RtPocGiSpikes, default 0). Measured Dec 4 (Hostage hallway and elevator,
// still, history reset every frame, and the author's own view): no less change from frame to frame, and the bounce light
// ~5 % darker. the author's grain was gone without it (likely the memory tidy-up fix, defrag_alias_fix.hpp), so it stays Off.
std::atomic<int> g_gi_spikes_live{-1};

bool GiSpikeFilterEnabled() {
  static const bool on = ReadPresetValue("RtPocGiSpikes", 0.f) >= 0.5f;
  const int live = g_gi_spikes_live.load(std::memory_order_relaxed);
  return live >= 0 ? live == 1 : on;
}

void SetGiSpikeFilterLive(int mode) { g_gi_spikes_live.store(std::clamp(mode, -1, 1), std::memory_order_relaxed); }

// RT GI unknown light (Dec 4 2026; the author: camera cuts show "Lighting shifts"): a GI pixel without any known colour
// keeps its history instead of taking black (detroit_rt_gi_import, detroit_ssgi_temporal). Default on;
// dgi-gi-test.txt "unknown=0|1" (test builds).
std::atomic<bool> g_gi_keep_unknown_live{true};

bool GiKeepUnknown() { return g_gi_keep_unknown_live.load(std::memory_order_relaxed); }

void SetGiKeepUnknownLive(bool on) { g_gi_keep_unknown_live.store(on, std::memory_order_relaxed); }

// RT GI seamless gather (Dec 5 2026; rt_poc.hpp). On by default (the author: "i think we perfected it"): RtPocGiGather
// (1) and its radius RtPocGiGatherRadius (5 RT samples, 0.5-8); test words "gather=0|1" and "radius=R".
std::atomic<int> g_gi_gather_live{-1};
bool GiGatherEnabled() {
  static const bool on = ReadPresetValue("RtPocGiGather", 1.f) >= 0.5f;
  const int live = g_gi_gather_live.load(std::memory_order_relaxed);
  return live >= 0 ? live == 1 : on;
}
void SetGiGatherLive(bool on) { g_gi_gather_live.store(on ? 1 : 0, std::memory_order_relaxed); }
float GiGatherRadius() {
  static const float radius = std::clamp(ReadPresetValue("RtPocGiGatherRadius", 5.f), 0.5f, 8.f);
  const float live = g_gi_prefilter_radius_live.load(std::memory_order_relaxed);
  return live > 0.f ? std::clamp(live, 0.5f, 8.f) : radius;
}

// The history length at which the pre-blur has faded out (ReLAX's history fix; RtPocGiFixFrames, 8, 1-64).
std::atomic<float> g_gi_fix_frames_live{0.f};  // 0 = the ini value

float GiPrefilterFixFrames() {
  static const float frames = std::clamp(ReadPresetValue("RtPocGiFixFrames", 8.f), 1.f, 64.f);
  const float live = g_gi_fix_frames_live.load(std::memory_order_relaxed);
  return live > 0.f ? std::clamp(live, 1.f, 64.f) : frames;
}

void SetGiPrefilterFixFrames(float frames) {
  g_gi_fix_frames_live.store(std::isfinite(frames) ? std::max(frames, 0.f) : 0.f, std::memory_order_relaxed);
}

// Test file only: a camera cut every N GI frames (the GI history dropped), so a recording shows what the GI looks
// like right after the game's many camera cuts. 0 = off (always, outside the test).
std::atomic<int> g_gi_cut_every{0};
std::atomic<std::uint32_t> g_gi_cut_counter{0u};

void SetGiCutEvery(int frames) { g_gi_cut_every.store(std::clamp(frames, 0, 1000), std::memory_order_relaxed); }
int GiCutEvery() { return g_gi_cut_every.load(std::memory_order_relaxed); }

bool GiHistoryCutNow() {
  const int every = g_gi_cut_every.load(std::memory_order_relaxed);
  if (every <= 0) return false;
  return g_gi_cut_counter.fetch_add(1u, std::memory_order_relaxed) % static_cast<std::uint32_t>(every) == 0u;
}

// Camera switches (Dec 4 2026, the author: "darkening is fixed, but reflections seem to bring it back"): the game confirms
// a camera jump one frame late (ssr_capture.hpp jump_held), so the RT GI traced at the held frame used the old
// camera's scene against the new view, and the game's own history reset (that same frame) kept it as the first
// sample. At the confirmed jump (kind 3) the GI history is dropped again, as the RT denoiser's late restart does.
// Test builds' dgi-refl-test.txt "gicut=0" turns it off.
std::atomic<bool> g_gi_cut_late_live{true};
std::atomic<std::uint32_t> g_gi_cuts_late{0u};  // for the log

bool GiCutLateNow() {
  if (!g_gi_cut_late_live.load(std::memory_order_relaxed)) return false;
  if (g_camera_kind_last.load(std::memory_order_relaxed) != 3u) return false;
  g_gi_cuts_late.fetch_add(1u, std::memory_order_relaxed);
  return true;
}

bool GiCutLate() { return g_gi_cut_late_live.load(std::memory_order_relaxed); }
void SetGiCutLateLive(bool on) { g_gi_cut_late_live.store(on, std::memory_order_relaxed); }

std::atomic<std::uint32_t> g_gi_frames_live{0u};  // RT settings window; 0 = the ini value

std::uint32_t GiMaxFrames() {
  static const auto frames =
      static_cast<std::uint32_t>(std::clamp(ReadPresetValue("RtPocGiFrames", 32.f), 4.f, 255.f) + 0.5f);
  const std::uint32_t live = g_gi_frames_live.load(std::memory_order_relaxed);
  return live != 0u ? std::clamp(live, 4u, 255u) : frames;
}

void SetGiMaxFrames(std::uint32_t frames) { g_gi_frames_live.store(frames, std::memory_order_relaxed); }

// RT GI's own composite values (Dec 2 pm, the author: RT options independent of the other DGI features): used by the GI
// composite while RT GI runs instead of the Global Illumination menu's (SSGI's) values.
std::atomic<float> g_gi_intensity{1.f};
std::atomic<float> g_gi_fade_distance{80.f};
std::atomic<float> g_gi_bounce_limit{2.f};
std::atomic<int> g_gi_view{0};

float GiIntensity() { return g_gi_intensity.load(std::memory_order_relaxed); }
float GiFadeDistance() { return g_gi_fade_distance.load(std::memory_order_relaxed); }
float GiBounceLimit() { return g_gi_bounce_limit.load(std::memory_order_relaxed); }
int GiView() { return g_gi_view.load(std::memory_order_relaxed); }
void SetGiComposite(float intensity, float fade_distance, float bounce_limit, int view) {
  g_gi_intensity.store(std::max(intensity, 0.f), std::memory_order_relaxed);
  g_gi_fade_distance.store(std::max(fade_distance, 0.f), std::memory_order_relaxed);
  g_gi_bounce_limit.store(std::max(bounce_limit, 0.f), std::memory_order_relaxed);
  g_gi_view.store(std::clamp(view, 0, 4), std::memory_order_relaxed);  // 4 Glass Show-Through (Dec 5 2026)
}

// RT sun shadows' own values (Dec 2 pm): strength, debug view and the flicker filter (detroit_contact_history).
std::atomic<float> g_shadow_strength{1.f};
std::atomic<int> g_shadow_view{0};
std::atomic<bool> g_shadow_filter{true};

float ShadowStrength() { return g_shadow_strength.load(std::memory_order_relaxed); }
int ShadowView() { return g_shadow_view.load(std::memory_order_relaxed); }
bool ShadowFilterEnabled() { return g_shadow_filter.load(std::memory_order_relaxed); }
void LogText(const std::string& text) { Log(text); }

void SetShadowOptions(float strength, int view, bool filter) {
  g_shadow_strength.store(std::clamp(strength, 0.f, 1.f), std::memory_order_relaxed);
  g_shadow_view.store(std::clamp(view, 0, 3), std::memory_order_relaxed);
  g_shadow_filter.store(filter, std::memory_order_relaxed);
}

void NoteGiTime(double ms) {
  if (!(ms >= 0.0) || ms > 100.0) return;
  g_gi_time_us.fetch_add(static_cast<std::uint64_t>(ms * 1000.0 + 0.5), std::memory_order_relaxed);
  g_gi_time_samples.fetch_add(1u, std::memory_order_relaxed);
}

bool ShadowsEnabled() {
  // Dec 3 2026 (the author: ray tracing switched off must cost nothing): without a ray-tracing device there is no RT scene
  // to trace, so a leftover RtPocShadows=1 must not run the contact-shadow passes and the sun capture for nothing.
  if (!ReflectionDeviceReady()) return false;
  static const bool on = ReadPresetValue("RtPocShadows", 0.f) >= 0.5f;
  const int live = g_shadow_live.load(std::memory_order_relaxed);
  return live >= 0 ? live == 1 : on;
}

void SetShadowsLive(int mode) { g_shadow_live.store(std::clamp(mode, -1, 1), std::memory_order_relaxed); }

bool SunTakeoverWanted() {
  static const bool on = RecordsWanted() && DeviceFeaturesWanted() && ReadPresetValue("RtPocSunTakeover", 0.f) >= 0.5f
                         && ReadPresetValue("RtPocShadows", 0.f) >= 0.5f;
  return on;
}

VkSampler SunTakeoverSampler(VkSampler game) {
  if (game == VK_NULL_HANDLE || !SunTakeoverWanted()) return VK_NULL_HANDLE;
  const std::uint64_t ours = g_takeover_sampler.load(std::memory_order_acquire);
  if (ours == 0u || ours == Opaque(game)) return VK_NULL_HANDLE;
  {
    const std::lock_guard lock(g_takeover_mutex);
    if (!g_compare_samplers.contains(Opaque(game))) return VK_NULL_HANDLE;
  }
  if (g_takeover_swaps.fetch_add(1u, std::memory_order_relaxed) == 0u) {
    Log("sun takeover: on: the game's sun shadow maps now read \"lit\" in its own shaders (first descriptor swapped); "
        "the RT sun shadows alone shadow the sun until the game restarts");
  }
  return FromOpaque<VkSampler>(ours);
}

bool SunTakeoverActive() { return g_takeover_swaps.load(std::memory_order_relaxed) != 0u; }

bool LeavesWanted() {
  static const bool on = ReflectionsWanted() && DeviceFeaturesWanted() && ReadPresetValue("RtPocLeaves", 1.f) >= 0.5f;
  return on;
}

// The reflection pass's shading constants (sssr_runtime RecordRt puts them in RtParams.view): [0..3] the sun's view-space
// direction (w 1: usable), [4..7] its colour (w the fitted scale), [8] 1 = shade hits with their materials.
void MaterialShadingConstants(float* out16) {
  for (int i = 0; i < 16; ++i) out16[i] = 0.f;
  if (!MaterialsWanted()) return;
  const std::lock_guard lock(g_sun_mutex);
  for (int i = 0; i < 4; ++i) out16[i] = g_sun_dir[i];
  for (int i = 0; i < 3; ++i) out16[4 + i] = g_sun_colour[i];
  // Dec 12 2026 (band-aid item 26): with the game's own sun term (default) the hits are in the screen's units: no fitted
  // scale (1); [9] keeps the fitted scale x exposure for the shader's fallback without light 0 and "sunmodel=0".
  const float fitted = g_sun_scale * (g_exposure > 0.f ? g_exposure : 1.f);
  out16[7] = g_sun_game_model_live.load(std::memory_order_relaxed) != 0 ? 1.f : fitted;
  out16[8] = LiveOption(ReflectionOption::kMaterials, "RtPocMaterialsLive", 1.f) >= 0.5f ? 1.f : 0.f;
  out16[9] = fitted;
}

bool MaterialsWanted() {
  // Native RT step 2 (Dec 8 2026): needs the leaves' table and bindless set (RtPocLeaves); read at start.
  static const bool on = LeavesWanted() && ReadPresetValue("RtPocMaterials", 1.f) >= 0.5f;
  return on;
}

float ShadowAngleDegrees() {
  static const float degrees = std::clamp(ReadPresetValue("RtPocShadowAngle", 0.53f), 0.f, 10.f);
  return degrees;
}

int ShadowAxes() {
  static const int forced = static_cast<int>(std::clamp(ReadPresetValue("RtPocShadowAxes", -1.f), -1.f, 3.f));
  if (forced >= 0) return forced;
  const int chosen = g_shadow_axes.load(std::memory_order_relaxed);
  return chosen >= 0 ? chosen : 0;
}

// Spike finder (Dec 2 pm; the author's park picture: "a big shadow popped in for a second on the ground"): per frame, the
// share of traced pixels in RT shadow (word 9 / 8); the window keeps its mean, lowest and highest, and the frames
// where it rose or fell by more than 5 points from the frame before. Until Dec 2 ~3:10 pm it also tracked word 10 / 8
// ("new shadows") per frame, but word 10 counts only on axis-probe frames (every 8th): its "spikes every 8th frame"
// were that schedule, not the shadows.
struct ShadowSpikes {
  double shadow_sum = 0.0, shadow_min = 101.0, shadow_max = 0.0, rise_max = 0.0, fall_max = 0.0;
  double last_shadow = -1.0;
  std::uint32_t frames = 0u, rises = 0u, falls = 0u;
};
ShadowSpikes g_shadow_spikes;
// Sun direction check (NoteSunDirection; logged with the "RT shadows:" line).
struct SunSteps {
  std::array<float, 3> prev1 = {}, prev2 = {};
  std::array<float, 3> accepted = {};  // the last sun not held
  std::uint32_t have = 0u;
  bool have_accepted = false;
  std::uint32_t held_run = 0u;  // frames held in a row
  std::uint32_t frames = 0u, turns = 0u, outliers = 0u, held = 0u;
  double turn_max = 0.0, outlier_max = 0.0;
  std::array<std::uint32_t, 5> camera = {};  // frames by camera state (NoteSunDirection)
  // The same in world space (Dec 5 2026, review Fix 20): the last frame's sun and the last accepted one, when known.
  std::array<float, 3> world_prev = {}, world_accepted = {};
  bool have_world_prev = false, have_world_accepted = false;
};
SunSteps g_sun_steps;  // under g_shadow_stats_mutex
// Hold (Dec 2 ~3:30 pm; ours): the sun turned more than this from both the last frame's and the last accepted one.
constexpr double kSunHoldDegrees = 10.0;
constexpr std::uint32_t kSunHoldMaxRun = 2u;

bool ShadowAxisTestEnabled() {
  static const bool enabled = ReadPresetValue("RtPocShadowAxisTest", 0.f) >= 0.5f;
  return enabled;
}

float ShadowFadeLimit() {
  // Dec 12 2026 (band-aid item 19): 1 = no limit by default (contact_state.hpp kFilterFadeLimit); 0.25 = the old one.
  static const float limit = std::clamp(ReadPresetValue("RtPocShadowFade", 1.f), 0.01f, 1.f);
  return limit;
}

bool NoteSunDirection(const float* direction, int camera_state, const float* world_direction) {
  if (direction == nullptr) return false;
  const std::array<float, 3> now = {direction[0], direction[1], direction[2]};
  if (!(std::isfinite(now[0]) && std::isfinite(now[1]) && std::isfinite(now[2]))) return false;
  const auto angle = [](const std::array<float, 3>& a, const std::array<float, 3>& b) {
    const double d = std::clamp(static_cast<double>(a[0]) * b[0] + static_cast<double>(a[1]) * b[1]
                                    + static_cast<double>(a[2]) * b[2],
                                -1.0, 1.0);
    return std::acos(d) * 57.29577951308232;
  };
  const std::lock_guard lock(g_shadow_stats_mutex);
  auto& s = g_sun_steps;
  ++s.frames;
  ++s.camera[static_cast<std::size_t>(std::clamp(camera_state, 0, 4))];
  if (s.have >= 1u) {
    const double step = angle(now, s.prev1);
    if (step > 2.0) {
      ++s.turns;
      s.turn_max = std::max(s.turn_max, step);
    }
    if (s.have >= 2u) {
      // The frame before was an outlier: it turned more than 2 deg away from the one before it, and this frame is
      // back within half of that.
      const double away = angle(s.prev1, s.prev2);
      const double back = angle(now, s.prev2);
      if (away > 2.0 && back < 0.5 * away) {
        ++s.outliers;
        s.outlier_max = std::max(s.outlier_max, away);
      }
    }
  }
  // Hold: the sun jumped away from both the last frame's and the last accepted one (a capture of another camera's
  // pass, see the check above; the Dec 2 3:18 pm park test logged one-frame outliers of 24-89 deg). Such a frame
  // keeps last frame's shadows (moved with the motion vectors). A real cut: the next frame agrees with this one and
  // is accepted; at most kSunHoldMaxRun frames are held in a row.
  // With the frame's own camera (camera_state 1-3, code review Dec 2) the sun is already in this frame's view: a jump
  // is a real cut or turn, never another camera's capture, so nothing is held.
  // In world space when this frame's and the stored suns' cameras are known (Dec 5 2026, review Fix 20): the view-space
  // directions also differ by the camera's own turn, so a fast turn without a frame camera was held as a jump.
  std::array<float, 3> world = {};
  bool world_known = false;
  if (world_direction != nullptr && std::isfinite(world_direction[0]) && std::isfinite(world_direction[1])
      && std::isfinite(world_direction[2])) {
    world = {world_direction[0], world_direction[1], world_direction[2]};
    world_known = true;
  }
  bool hold = false;
  if (camera_state == 0 && s.have >= 1u && s.have_accepted && s.held_run < kSunHoldMaxRun) {
    if (world_known && s.have_world_prev && s.have_world_accepted) {
      hold = angle(world, s.world_prev) > kSunHoldDegrees && angle(world, s.world_accepted) > kSunHoldDegrees;
    } else {
      hold = angle(now, s.prev1) > kSunHoldDegrees && angle(now, s.accepted) > kSunHoldDegrees;
    }
  }
  if (hold) {
    ++s.held_run;
    ++s.held;
  } else {
    s.held_run = 0u;
    s.accepted = now;
    s.have_accepted = true;
    s.world_accepted = world;
    s.have_world_accepted = world_known;
  }
  s.world_prev = world;
  s.have_world_prev = world_known;
  s.prev2 = s.prev1;
  s.prev1 = now;
  s.have = std::min(s.have + 1u, 2u);
  return hold;
}

void NoteShadowFrame(const std::uint32_t* deltas, bool traced, bool sun, bool scene) {
  // Test builds: the state, and the open camera switch report (before g_shadow_stats_mutex: g_diag_mutex goes last).
  if (!sun) {
    NoteStateChange(DiagState::kShadows, 2,
                    "RT sun shadows: no sun in this scene (indoors or night): nothing to trace, the game's shadows");
  } else if (!scene) {
    NoteStateChange(DiagState::kShadows, 3, "RT sun shadows: sun, but no finished RT scene: nothing traced");
  } else {
    NoteStateChange(DiagState::kShadows, 1, "RT sun shadows: tracing");
  }
  if (SwitchReportOpen()) {
    NoteSwitchEvent(!sun ? "shadows: no sun" : (!scene ? "shadows: NO finished scene" : "shadows: traced"));
  }
  const std::lock_guard lock(g_shadow_stats_mutex);
  ++g_shadow_frames;
  if (!sun) ++g_shadow_no_sun;
  if (sun && !scene) ++g_shadow_no_scene;
  if (!traced || deltas == nullptr) return;
  for (std::size_t i = 0u; i < kShadowStatWords; ++i) {
    g_shadow_window[i] += deltas[i];
    g_shadow_total[i] += deltas[i];
  }
  if (deltas[8] != 0u) {
    auto& s = g_shadow_spikes;
    const double shadow = std::min(100.0 * static_cast<double>(deltas[9]) / static_cast<double>(deltas[8]), 100.0);
    if (s.last_shadow >= 0.0) {
      const double change = shadow - s.last_shadow;
      if (change > 5.0) {
        ++s.rises;
        s.rise_max = std::max(s.rise_max, change);
      } else if (change < -5.0) {
        ++s.falls;
        s.fall_max = std::max(s.fall_max, -change);
      }
    }
    s.last_shadow = shadow;
    s.shadow_sum += shadow;
    s.shadow_min = std::min(s.shadow_min, shadow);
    s.shadow_max = std::max(s.shadow_max, shadow);
    ++s.frames;
  }
}

// At present (with the RTAO line): the 5-s "RT shadows:" line, and the axis choice (ours; the probe the author asked
// for): which of the 4 axis conversions between the contact-shadow pass's view space and the RT scene agrees best
// with the game's own sun shadow map, on pixels facing the sun where that map is clearly lit or clearly shadowed.
void LogShadowStats() {
  static std::uint64_t last_ms = 0u;
  const std::uint64_t now = NowMs();
  if (last_ms == 0u) last_ms = now;
  if (now - last_ms < 5000u) return;
  last_ms = now;
  std::array<std::uint64_t, kShadowStatWords> w = {};
  std::array<std::uint64_t, kShadowStatWords> t = {};
  std::uint64_t frames = 0u, no_scene = 0u, no_sun = 0u;
  ShadowSpikes spikes;
  SunSteps sun_steps;
  {
    const std::lock_guard lock(g_shadow_stats_mutex);
    w = g_shadow_window;
    t = g_shadow_total;
    frames = g_shadow_frames;
    no_scene = g_shadow_no_scene;
    no_sun = g_shadow_no_sun;
    g_shadow_window = {};
    g_shadow_frames = g_shadow_no_scene = g_shadow_no_sun = 0u;
    spikes = g_shadow_spikes;
    const double keep_shadow = g_shadow_spikes.last_shadow;
    g_shadow_spikes = {};
    g_shadow_spikes.last_shadow = keep_shadow;
    sun_steps = g_sun_steps;
    g_sun_steps.frames = g_sun_steps.turns = g_sun_steps.outliers = g_sun_steps.held = 0u;
    g_sun_steps.camera = {};
    g_sun_steps.turn_max = g_sun_steps.outlier_max = 0.0;
  }
  if (spikes.frames != 0u) {
    TestLog(std::format("RT shadows per frame ({} frames): pixels in RT shadow mean {:.1f} %, lowest {:.1f} %, highest "
                    "{:.1f} %; rose by more than 5 points from the frame before {} times (largest {:.1f}), fell {} "
                    "times (largest {:.1f})",
                    spikes.frames, spikes.shadow_sum / spikes.frames, spikes.shadow_min, spikes.shadow_max, spikes.rises,
                    spikes.rise_max, spikes.falls, spikes.fall_max));
  }
  if (sun_steps.frames != 0u) {
    TestLog(std::format("RT shadows sun check ({} frames): the sun's direction turned more than 2 deg from the frame before "
                    "{} times (largest {:.1f} deg); one-frame outliers (turned away, back the next frame) {} (largest "
                    "{:.1f} deg); frames held (kept last frame's shadows) {}; the sun: this frame's snapshot {}, the "
                    "last capture: this frame's camera {}, an older frame's {}, another view's {}, no frame camera {}",
                    sun_steps.frames, sun_steps.turns, sun_steps.turn_max, sun_steps.outliers, sun_steps.outlier_max,
                    sun_steps.held, sun_steps.camera[4], sun_steps.camera[1], sun_steps.camera[2], sun_steps.camera[3],
                    sun_steps.camera[0]));
  }
  {
    const std::uint64_t traced = g_spec_occ_traced.exchange(0u, std::memory_order_relaxed);
    const std::uint64_t dimmed = g_spec_occ_pixels.exchange(0u, std::memory_order_relaxed);
    const std::uint64_t share = g_spec_occ_share.exchange(0u, std::memory_order_relaxed);
    if (traced != 0u) {
      TestLog(std::format("RT specular occlusion: {} (radius {:.1f} m); dimmed {:.2f} % of the reflection pixels traced, by "
                      "{:.1f} % of their reflection on average",
                      SpecularOcclusionMode() == 0 ? "off" : "on", SpecularOcclusionRadius(),
                      100.0 * static_cast<double>(dimmed) / static_cast<double>(traced),
                      dimmed != 0u ? 100.0 * static_cast<double>(share) / 255.0 / static_cast<double>(dimmed) : 0.0));
    }
  }
  {
    std::array<std::uint64_t, 8> gi = {};
    for (std::size_t i = 0u; i < gi.size(); ++i) gi[i] = g_gi_probe[i].exchange(0u, std::memory_order_relaxed);
    if (gi[7] != 0u) {
      const double rays = static_cast<double>(gi[7]);
      const auto pct = [&](std::size_t i) { return 100.0 * static_cast<double>(gi[i]) / rays; };
      TestLog(std::format("RT GI probe: {} diffuse rays (one pixel in 64 per frame, any surface); coloured by the screen "
                      "{:.1f} %, the colour memory {:.1f} %, object / surface colours {:.1f} %, the sky and distance map "
                      "{:.1f} %, another source {:.1f} %; hit without colour {:.1f} %; nothing within reach {:.1f} %",
                      gi[7], pct(0), pct(1), pct(2), pct(3), pct(4), pct(5), pct(6)));
    }
  }
  {
    std::array<std::uint64_t, 12> gi = {};
    for (std::size_t i = 0u; i < gi.size(); ++i) gi[i] = g_gi_stats[i].exchange(0u, std::memory_order_relaxed);
    const std::uint64_t time_us = g_gi_time_us.exchange(0u, std::memory_order_relaxed);
    const std::uint64_t time_samples = g_gi_time_samples.exchange(0u, std::memory_order_relaxed);
    if (gi[0] != 0u) {
      const double rays = static_cast<double>(std::max<std::uint64_t>(gi[1] + gi[2] + gi[3], 1u));
      const auto pct = [&](std::size_t i) { return 100.0 * static_cast<double>(gi[i]) / rays; };
      TestLog(std::format("RT GI: {} ({} rays per sample, one sample per {}x{} reflection-pass pixels); {} samples in 5 s; "
                      "rays coloured {:.1f} % (held to the light cap {:.1f} %), hit without colour {:.1f} % (left out), "
                      "nothing within reach or sky {:.1f} % (no light); GPU time {:.2f} ms ({} frames); spike filter {}, pre-blur {} (radius {:.1f})",
                      GiEnabled() ? "on" : "off", GiRays(), GiDivisor(), GiDivisor(), gi[0], pct(1), pct(4), pct(2),
                      pct(3),
                      time_samples != 0u ? static_cast<double>(time_us) / 1000.0 / static_cast<double>(time_samples)
                                         : 0.0,
                      time_samples, GiSpikeFilterEnabled() ? "on" : "off", GiPrefilterEnabled() ? "on" : "off",
                      GiPrefilterRadius()));
      const auto share = [](std::uint64_t part, std::uint64_t whole) {
        return whole != 0u ? 100.0 * static_cast<double>(part) / static_cast<double>(whole) : 0.0;
      };
      TestLog(std::format("RT GI normals: the game's flagged {:.1f} %, the game's unflagged (has a specular colour) {:.1f} %, "
                      "depth-built {:.1f} % of samples; within 45 deg of the depth-built normal: flagged {:.1f} % of {}, "
                      "unflagged {:.1f} % of {}",
                      share(gi[5], gi[0]), share(gi[6], gi[0]), share(gi[7], gi[0]), share(gi[9], gi[8]), gi[8],
                      share(gi[11], gi[10]), gi[10]));
    } else if (time_samples != 0u) {
      // Dec 5 2026: the counters above come with the reflection pass's frame check, which reads nothing while no
      // reflection pixel is traced; the GI pass's own time still comes, so it is logged alone.
      TestLog(std::format("RT GI: GPU time {:.2f} ms ({} frames, {} rays per sample, seamless gather {})",
                          static_cast<double>(time_us) / 1000.0 / static_cast<double>(time_samples), time_samples,
                          GiRays(), GiGatherEnabled() ? "on" : "off"));
    }
    const std::uint32_t gi_cuts = g_gi_cuts_late.exchange(0u, std::memory_order_relaxed);
    if (gi_cuts != 0u || !g_gi_cut_late_live.load(std::memory_order_relaxed)) {
      TestLog(std::format("RT GI: history dropped again at {} confirmed camera jumps (one frame after the game's own "
                          "reset; gicut {})",
                          gi_cuts, g_gi_cut_late_live.load(std::memory_order_relaxed) ? "on" : "off"));
    }
  }
  if (frames == 0u) return;
  std::array<double, 4> total_agree = {};
  std::string agree_text;
  for (std::size_t v = 0u; v < 4u; ++v) {
    const double wa =
        w[v * 2u + 1u] != 0u ? 100.0 * static_cast<double>(w[v * 2u]) / static_cast<double>(w[v * 2u + 1u]) : 0.0;
    total_agree[v] =
        t[v * 2u + 1u] != 0u ? 100.0 * static_cast<double>(t[v * 2u]) / static_cast<double>(t[v * 2u + 1u]) : 0.0;
    agree_text += std::format("{}{}: {:.1f} % ({:.1f} % of {} since start)", v == 0u ? "" : ", ", v, wa,
                              total_agree[v], t[v * 2u + 1u]);
  }
  // Choose: every conversion has at least 200k test pixels and the best beats the second by 3 points.
  std::string choice = "not decided yet";
  bool enough = true;
  for (std::size_t v = 0u; v < 4u; ++v) enough = enough && t[v * 2u + 1u] >= 200000u;
  if (enough) {
    std::array<std::size_t, 4> order = {0u, 1u, 2u, 3u};
    std::sort(order.begin(), order.end(),
              [&](std::size_t a, std::size_t b) { return total_agree[a] > total_agree[b]; });
    if (total_agree[order[0]] - total_agree[order[1]] >= 3.0) {
      const int previous = g_shadow_axes.exchange(static_cast<int>(order[0]), std::memory_order_relaxed);
      choice = std::format("conversion {} chosen ({:.1f} % against {:.1f} %){}", order[0], total_agree[order[0]],
                           total_agree[order[1]], previous != static_cast<int>(order[0]) ? " - CHANGED" : "");
    } else {
      choice = std::format("too close to call ({:.1f} % against {:.1f} %)", total_agree[order[0]],
                           total_agree[order[1]]);
    }
  }
  const double traced = static_cast<double>(std::max<std::uint64_t>(w[8], 1u));
  // Words 10 and 11 count on probe frames, over the pixels the conversion in use was tested on.
  const auto in_use = static_cast<std::size_t>(std::clamp(ShadowAxes(), 0, 3));
  const double tested = static_cast<double>(std::max<std::uint64_t>(w[in_use * 2u + 1u], 1u));
  const std::uint64_t alpha_fills = g_alpha_fills.exchange(0u, std::memory_order_relaxed);
  const std::uint64_t alpha_instances = g_alpha_instances.exchange(0u, std::memory_order_relaxed);
  const double alpha_per_fill =
      alpha_fills != 0u ? static_cast<double>(alpha_instances) / static_cast<double>(alpha_fills) : 0.0;
  TestLog(std::format(
      "RT shadows: {} frames ({} without the game's sun, {} without a finished scene); in use {} (conversion {}, "
      "sun size {:.2f} deg); pixels traced {:.0f} per frame, RT says shadow on {:.1f} % of them; of the tested "
      "pixels: RT shadow where the game's shadow map says sun {:.1f} % (the new shadows), RT sun where the game's "
      "map says shadow {:.1f} %; axis probe agreement with the game's shadow map: {}; {}; world pipelines that "
      "discard (alpha-tested: left out of shadow rays) {}; main-pass copies of alpha-tested prepass draws (leaves) "
      "left out too {:.1f} per fill",
      frames, no_sun, no_scene, ShadowsEnabled() ? "on" : "off", ShadowAxes(), ShadowAngleDegrees(),
      static_cast<double>(w[8]) / static_cast<double>(frames), 100.0 * static_cast<double>(w[9]) / traced,
      100.0 * static_cast<double>(w[10]) / tested, 100.0 * static_cast<double>(w[11]) / tested, agree_text, choice,
      g_state_alpha_test.load(std::memory_order_relaxed), alpha_per_fill));
  {
    const double with_depth = static_cast<double>(std::max<std::uint64_t>(w[12] + w[13] + w[14] + w[15], 1u));
    const auto pct = [&](std::uint64_t part) { return 100.0 * static_cast<double>(part) / with_depth; };
    TestLog(std::format("RT shadows normals: the game's flagged {:.1f} %, the game's unflagged (agrees with depth) {:.1f} %, "
                    "depth-built (unflagged disagreed) {:.1f} %, depth-built (no game normal) {:.1f} % of pixels; within "
                    "45 deg of the depth-built normal: flagged {:.1f} %, unflagged used {:.1f} %",
                    pct(w[12]), pct(w[13]), pct(w[14]), pct(w[15]),
                    w[12] != 0u ? 100.0 * static_cast<double>(w[16]) / static_cast<double>(w[12]) : 0.0,
                    w[13] != 0u ? 100.0 * static_cast<double>(w[17]) / static_cast<double>(w[13]) : 0.0));
  }
  {
    // Dec 8 2026 (the author: tree shadows pop in and out as the camera turns, only with RT sun shadows on): what blocked
    // the sun, per frame, to tell on-screen objects from remembered copies.
    const double per_frame = static_cast<double>(std::max<std::uint64_t>(frames, 1u));
    // Shares the alpha counters' fill count (both summed per fill, read here; Dec 8 2026: see-through objects).
    const std::uint64_t see_through = g_see_through_instances.exchange(0u, std::memory_order_relaxed);
    TestLog(std::format("RT shadows blockers per frame: static objects {:.0f} (back faces from 0.75 m {:.0f}), moving "
                        "{:.0f}, remembered copies {:.0f}; pixels on moving objects (own limbs within 35 cm skipped; "
                        "only with the last scene, sunscene=0, since Dec 12) {:.0f}; moving hits within the old gaps "
                        "(this frame's scene: shadows the gaps used to drop) {:.0f}; see-through objects (glass) left "
                        "out of the shadow rays {:.1f} per fill",
                        static_cast<double>(w[18]) / per_frame, static_cast<double>(w[19]) / per_frame,
                        static_cast<double>(w[20]) / per_frame, static_cast<double>(w[21]) / per_frame,
                        static_cast<double>(w[22]) / per_frame, static_cast<double>(w[23]) / per_frame,
                        alpha_fills != 0u ? static_cast<double>(see_through) / static_cast<double>(alpha_fills) : 0.0));
  }
}

int AoRaysOverride() {
  static const int rays = std::clamp(static_cast<int>(ReadPresetValue("RtPocAoRays", 0.f) + 0.5f), 0, 16);
  return rays;
}

float AoNearIgnore() {
  static const float cm = std::clamp(ReadPresetValue("RtPocAoNearCm", 2.f), 0.f, 30.f);
  return cm * 0.01f;
}

float AoMovingNearIgnore() {
  static const float cm = std::clamp(ReadPresetValue("RtPocAoMovingNearCm", 10.f), 0.f, 50.f);
  return cm * 0.01f;
}

void NoteMotionVectorImage(std::uint64_t image, std::uint32_t width, std::uint32_t height, std::uint32_t format) {
  if (image == 0u) return;
  g_mv_image.store(image, std::memory_order_relaxed);
  const bool known = std::any_of(g_mv_images.begin(), g_mv_images.end(), [image](const std::atomic<std::uint64_t>& k) {
    return k.load(std::memory_order_relaxed) == image;
  });
  if (!known) {
    g_mv_images[g_mv_images_next.fetch_add(1u, std::memory_order_relaxed) % g_mv_images.size()].store(
        image, std::memory_order_relaxed);
    g_mv_image_changes.fetch_add(1u, std::memory_order_relaxed);
  }
  g_mv_image_desc.store(static_cast<std::uint64_t>(width & 0xFFFFu) | (static_cast<std::uint64_t>(height & 0xFFFFu) << 16u)
                            | (static_cast<std::uint64_t>(format) << 32u),
                        std::memory_order_relaxed);
}

bool AoMotionEnabled() {
  static const bool on = ReadPresetValue("RtPocAoMotion", 1.f) >= 0.5f;
  return on;
}

bool AoHistoryEnabled() {
  static const bool on = ReadPresetValue("RtPocAoHistory", 1.f) >= 0.5f;
  return on;
}

std::uint32_t AoHistoryFrames() {
  static const auto frames =
      static_cast<std::uint32_t>(std::clamp(ReadPresetValue("RtPocAoHistoryFrames", 33.f), 1.f, 255.f) + 0.5f);
  return frames;
}

PFN_vkVoidFunction FindDeviceFunction(const char* name) {
  // In-shader glass (Dec 12 2026) before Material Colors: its hooks chain to Material Colors' for the same name.
  if (const auto glass = glass_in_shader::FindDeviceFunction(name); glass != nullptr) return glass;
  if (const auto probe = albedo_probe::FindDeviceFunction(name); probe != nullptr) return probe;
  if (name == nullptr || !RecordsWanted()) return nullptr;
  if (std::strcmp(name, "vkCreateDescriptorSetLayout") == 0 && g_vk.create_set_layout != nullptr) {
    return reinterpret_cast<PFN_vkVoidFunction>(&HookCreateDescriptorSetLayout);
  }
  // The sun takeover test (Dec 8 2026; off by default): the game's depth-compare samplers.
  if (std::strcmp(name, "vkCreateSampler") == 0 && g_vk.create_sampler != nullptr && SunTakeoverWanted()) {
    return reinterpret_cast<PFN_vkVoidFunction>(&HookCreateSampler);
  }
  if (ReflectionsWanted() && g_ray_tracing_ready.load(std::memory_order_acquire)) {
    if (std::strcmp(name, "vkQueueSubmit") == 0 && g_vk.queue_submit != nullptr) {
      return reinterpret_cast<PFN_vkVoidFunction>(&HookQueueSubmit);
    }
    if ((std::strcmp(name, "vkQueueSubmit2") == 0 || std::strcmp(name, "vkQueueSubmit2KHR") == 0)
        && g_vk.queue_submit2 != nullptr) {
      return reinterpret_cast<PFN_vkVoidFunction>(&HookQueueSubmit2);
    }
    // RT review 11 (Dec 9 2026): the set hooks whenever RT reflections are on (they were installed only with the cubemap
    // probe, so the Dec 9 fog-view fix never ran in play). All four or none: the liveness check needs every one.
    const bool set_hooks = g_vk.allocate_descriptor_sets != nullptr && g_vk.free_descriptor_sets != nullptr
                           && g_vk.reset_descriptor_pool != nullptr && g_vk.destroy_descriptor_pool != nullptr;
    // Bug skim (vulkan) item 8: the game's compute pipeline, to bind it again after DGI's passes.
    if (std::strcmp(name, "vkCmdBindPipeline") == 0 && g_vk.cmd_bind_pipeline != nullptr) {
      return reinterpret_cast<PFN_vkVoidFunction>(&HookCmdBindPipeline);
    }
    if (set_hooks && std::strcmp(name, "vkAllocateDescriptorSets") == 0) {
      return reinterpret_cast<PFN_vkVoidFunction>(&HookAllocateDescriptorSets);
    }
    if (set_hooks && std::strcmp(name, "vkFreeDescriptorSets") == 0) {
      return reinterpret_cast<PFN_vkVoidFunction>(&HookFreeDescriptorSets);
    }
    if (set_hooks && std::strcmp(name, "vkResetDescriptorPool") == 0) {
      return reinterpret_cast<PFN_vkVoidFunction>(&HookResetDescriptorPool);
    }
    if (set_hooks && std::strcmp(name, "vkDestroyDescriptorPool") == 0) {
      return reinterpret_cast<PFN_vkVoidFunction>(&HookDestroyDescriptorPool);
    }
  }
  if (g_buffer_hooks_ready.load(std::memory_order_acquire)) {
    if (std::strcmp(name, "vkCreateBuffer") == 0 && g_vk.create_buffer != nullptr) {
      return reinterpret_cast<PFN_vkVoidFunction>(&HookCreateBuffer);
    }
    // (vkDestroyBuffer: the layer's own hook calls NoteBufferDestroyed; hooking it here would hide
    // the layer's, which keeps its mapped-buffer bookkeeping.)
    if (std::strcmp(name, "vkAllocateMemory") == 0 && g_vk.allocate_memory != nullptr) {
      return reinterpret_cast<PFN_vkVoidFunction>(&HookAllocateMemory);
    }
  }
  return nullptr;
}

void OnPipelineLayoutCreated(VkPipelineLayout layout, const VkPipelineLayoutCreateInfo* info) {
  GlassNoteLayout(layout, info);  // in-shader glass (Dec 12 2026)
  if (!RecordsWanted() || info == nullptr || layout == VK_NULL_HANDLE) return;
  try {
    std::vector<std::uint64_t> sets;
    for (std::uint32_t i = 0u; i < info->setLayoutCount && info->pSetLayouts != nullptr; ++i) {
      sets.push_back(Opaque(info->pSetLayouts[i]));
    }
    auto& layouts = Layouts();
    const std::unique_lock lock(layouts.mutex);
    layouts.pipeline_layouts[Opaque(layout)] = std::move(sets);
    if (ReflectionsWanted() && layouts.probe_push.size() < 65536u) {  // cubemap probe
      std::uint32_t bytes = 0u;
      for (std::uint32_t i = 0u; i < info->pushConstantRangeCount && info->pPushConstantRanges != nullptr; ++i) {
        bytes = std::max(bytes, info->pPushConstantRanges[i].offset + info->pPushConstantRanges[i].size);
      }
      layouts.probe_push[Opaque(layout)] = {info->pushConstantRangeCount, bytes};
    }
  } catch (...) {
  }
}

void OnGraphicsBind(VkCommandBuffer command_buffer, VkPipelineLayout layout, std::uint32_t first_set,
                    std::uint32_t set_count, const VkDescriptorSet* sets, std::uint32_t dynamic_offset_count,
                    const std::uint32_t* dynamic_offsets) {
  if (!RecordsWanted() || sets == nullptr || set_count == 0u) return;
  auto& s = StateFor(Opaque(command_buffer));
  if (first_set <= kBindlessSet && kBindlessSet - first_set < set_count) {
    s.set1 = Opaque(sets[kBindlessSet - first_set]);
    if (LeavesWanted()) {  // see-through leaves: is it one of the game's bindless layouts (with the compute stage)?
      s.set1_leaf = false;
      s.set1_full = false;
      s.set1_layout = 0u;
      std::uint64_t set_layout = 0u;
      {
        auto& layouts = Layouts();
        const std::shared_lock lock(layouts.mutex);
        const auto pipeline = layouts.pipeline_layouts.find(Opaque(layout));
        if (pipeline != layouts.pipeline_layouts.end() && pipeline->second.size() > kBindlessSet) {
          set_layout = pipeline->second[kBindlessSet];
        }
      }
      if (set_layout != 0u) {
        const std::shared_lock lock(g_leaf_layouts_mutex);
        if (g_leaf_set_layouts.contains(set_layout)) {
          s.set1_leaf = true;
          s.set1_full = true;
          s.set1_layout = set_layout;
        } else if (g_leaf_cut_layouts.contains(set_layout)) {  // Dec 9 2026: a cut-out layout (no GI bindings)
          s.set1_leaf = true;
          s.set1_layout = set_layout;
        }
      }
      // The game's dynamic offsets of set 1 (set order, then binding order; DynamicIndex's walk).
      s.set1_offsets = {};
      if (s.set1_leaf && dynamic_offsets != nullptr) {
        const auto first = SetDynamicStart(layout, first_set, kBindlessSet);
        if (first.has_value()) {
          for (std::uint32_t k = 0u; k < s.set1_offsets.size() && *first + k < dynamic_offset_count; ++k) {
            s.set1_offsets[k] = dynamic_offsets[*first + k];
          }
        }
      }
    }
  }
  if (first_set <= kPassSet && kPassSet - first_set < set_count) {
    s.set2 = Opaque(sets[kPassSet - first_set]);
    s.pass_known = false;
    const auto pass_index = DynamicIndex(layout, first_set, kPassSet, kPassBinding);
    if (pass_index.has_value() && dynamic_offsets != nullptr && *pass_index < dynamic_offset_count) {
      s.pass_dynamic = dynamic_offsets[*pass_index];
      s.pass_known = true;
    }
  }
  if (first_set != 0u) return;
  s.set0 = Opaque(sets[0]);
  s.per_draw_source = 0u;
  s.candidate_count = 0u;
  if (ReflectionsWanted()) {  // cubemap probe: the bind's layout and all its dynamic offsets
    s.set0_layout = Opaque(layout);
    s.set0_dynamic_total = dynamic_offsets != nullptr ? dynamic_offset_count : 0u;
    s.set0_dynamic_count = std::min<std::uint32_t>(s.set0_dynamic_total, static_cast<std::uint32_t>(s.set0_dynamic.size()));
    for (std::uint32_t i = 0u; i < s.set0_dynamic_count; ++i) s.set0_dynamic[i] = dynamic_offsets[i];
  }
  if (dynamic_offset_count == 0u || dynamic_offsets == nullptr) return;
  const auto index = PerDrawDynamicIndex(layout);
  if (index.has_value() && *index < dynamic_offset_count) {
    s.per_draw_dynamic = dynamic_offsets[*index];
    s.per_draw_source = 1u;
    return;
  }
  s.candidate_count = std::min<std::uint32_t>(dynamic_offset_count, static_cast<std::uint32_t>(s.candidates.size()));
  for (std::uint32_t i = 0u; i < s.candidate_count; ++i) s.candidates[i] = dynamic_offsets[i];
  s.per_draw_source = 2u;
}

void OnDescriptorWrites(std::uint32_t write_count, const VkWriteDescriptorSet* writes, std::uint32_t copy_count,
                        const VkCopyDescriptorSet* copies) {
  if (!RecordsWanted()) return;
  if (ReflectionsWanted()) {
    try {
      ProbeOnWrites(write_count, writes, copy_count, copies);  // cubemap probe (reads only)
    } catch (...) {
    }
  }
  if (ReflectionsWanted()) {
    try {
      // RT glass fog: the game's fog volume at b18 element 0.
      for (std::uint32_t i = 0u; i < write_count && writes != nullptr; ++i) {
        const auto& w = writes[i];
        if (w.dstBinding != kFogPassBinding || w.descriptorType != VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
            || w.dstArrayElement != 0u || w.descriptorCount == 0u || w.pImageInfo == nullptr) {
          continue;
        }
        const std::lock_guard lock(g_fog_view_mutex);
        if (g_fog_views.size() > kMaxTrackedSets) g_fog_views.clear();
        g_fog_views[Opaque(w.dstSet)] = {Opaque(w.pImageInfo[0].imageView), Opaque(w.pImageInfo[0].sampler),
                                         static_cast<std::uint32_t>(w.pImageInfo[0].imageLayout)};
      }
      for (std::uint32_t i = 0u; i < copy_count && copies != nullptr; ++i) {
        const auto& c = copies[i];
        if (c.dstBinding != kFogPassBinding || c.srcBinding != kFogPassBinding || c.dstArrayElement != 0u
            || c.srcArrayElement != 0u || c.descriptorCount == 0u) {
          continue;
        }
        const std::lock_guard lock(g_fog_view_mutex);
        const auto source = g_fog_views.find(Opaque(c.srcSet));
        if (source != g_fog_views.end()) {
          const FogView copied = source->second;
          g_fog_views[Opaque(c.dstSet)] = copied;
        }
      }
      MirrorOnWrites(write_count, writes, copy_count, copies);  // DGI's own texture array: all of b12 (item 23)
      // RT glass DFG: b12[5] per set (writes and copies; a copy from an element other than 5 makes it unknown).
      for (std::uint32_t i = 0u; i < write_count && writes != nullptr; ++i) {
        const auto& w = writes[i];
        if (w.dstBinding != kLeafTextureBinding || w.descriptorType != VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
            || w.pImageInfo == nullptr || w.dstArrayElement > kDfgElement
            || w.dstArrayElement + w.descriptorCount <= kDfgElement) {
          continue;
        }
        const std::lock_guard lock(g_fog_view_mutex);
        if (g_dfg_views.size() > kMaxTrackedSets) g_dfg_views.clear();
        const auto& image = w.pImageInfo[kDfgElement - w.dstArrayElement];
        g_dfg_views[Opaque(w.dstSet)] = {Opaque(image.imageView), Opaque(image.sampler),
                                          static_cast<std::uint32_t>(image.imageLayout)};
      }
      for (std::uint32_t i = 0u; i < copy_count && copies != nullptr; ++i) {
        const auto& c = copies[i];
        if (c.dstBinding != kLeafTextureBinding || c.dstArrayElement > kDfgElement
            || c.dstArrayElement + c.descriptorCount <= kDfgElement) {
          continue;
        }
        const std::lock_guard lock(g_fog_view_mutex);
        const std::uint32_t from = c.srcArrayElement + (kDfgElement - c.dstArrayElement);
        const auto source = c.srcBinding == kLeafTextureBinding && from == kDfgElement ? g_dfg_views.find(Opaque(c.srcSet))
                                                                                       : g_dfg_views.end();
        if (source != g_dfg_views.end()) {
          const FogView view = source->second;
          g_dfg_views[Opaque(c.dstSet)] = view;
        } else {
          g_dfg_views.erase(Opaque(c.dstSet));
        }
      }
    } catch (...) {
    }
  }
  try {
    bool any = false;
    for (std::uint32_t i = 0u; i < write_count && writes != nullptr && !any; ++i) {
      any = Interesting(writes[i].dstBinding) && IsBufferType(writes[i].descriptorType);
    }
    for (std::uint32_t i = 0u; i < copy_count && copies != nullptr && !any; ++i) {
      any = Interesting(copies[i].dstBinding);
    }
    if (!any) return;
    auto& d = Descriptors();
    // Dec 9 2026 (speed): the lock was held for the whole call (the game rewrites thousands of slots per frame), and the
    // draw threads' slot lookups waited behind it (single AddRecord calls of 5-7 M cycles in The Hostage). It is let go
    // every 64 elements so they get in between; every element is still written under it.
    std::unique_lock lock(d.mutex);
    std::uint32_t since_yield = 0u;
    const auto yield = [&lock, &since_yield]() {
      if (++since_yield < 64u) return;
      since_yield = 0u;
      lock.unlock();
      lock.lock();
    };
    for (std::uint32_t i = 0u; i < write_count && writes != nullptr; ++i) {
      const auto& w = writes[i];
      if (!Interesting(w.dstBinding) || !IsBufferType(w.descriptorType) || w.pBufferInfo == nullptr) continue;
      for (std::uint32_t k = 0u; k < w.descriptorCount; ++k) {
        RememberLocked(d, Opaque(w.dstSet), w.dstBinding, w.dstArrayElement + k, w.pBufferInfo[k]);
        yield();
      }
    }
    for (std::uint32_t i = 0u; i < copy_count && copies != nullptr; ++i) {
      yield();  // between copies only (a copy keeps its map iterators while it runs)
      const auto& c = copies[i];
      if (!Interesting(c.dstBinding) || c.srcBinding != c.dstBinding || c.dstBinding == kSkinOutputBinding) continue;
      const std::uint64_t src = Opaque(c.srcSet);
      const std::uint64_t dst = Opaque(c.dstSet);
      if (c.dstBinding == kPositionsBinding || c.dstBinding == kNormalsBinding) {
        auto& tables = c.dstBinding == kPositionsBinding ? d.positions : d.normals;
        const auto source = tables.find(src);
        if (source == tables.end()) continue;
        // RT review 12 (Dec 9 2026): only the copied elements (the whole map was copied under the write lock, thousands
        // of entries per copy); gathered first, since inserting may rehash the tables.
        thread_local std::vector<std::pair<std::uint32_t, BufferRange>> copied;
        copied.clear();
        for (std::uint32_t k = 0u; k < c.descriptorCount; ++k) {
          const auto entry = source->second.find(c.srcArrayElement + k);
          if (entry != source->second.end()) copied.emplace_back(c.dstArrayElement + k, entry->second);
        }
        if (copied.empty()) continue;
        auto& target = tables[dst];
        for (const auto& [element, range] : copied) target[element] = range;
      } else {
        auto& map = c.dstBinding == kPerDrawBinding ? d.per_draw
                    : c.dstBinding == kPassBinding  ? d.pass
                    : c.dstBinding == kLight1Binding ? d.light1
                    : c.dstBinding == kLight0Binding ? d.light0
                                                    : d.matrices;
        const auto source = map.find(src);
        if (source != map.end()) {
          const BufferRange range = source->second;
          map[dst] = range;
        }
      }
    }
  } catch (...) {
  }
}

void OnTemplateCreated(VkDescriptorUpdateTemplate update_template, const VkDescriptorUpdateTemplateCreateInfo* info) {
  if (!RecordsWanted() || info == nullptr || update_template == VK_NULL_HANDLE) return;
  if (ReflectionsWanted()) {
    try {
      ProbeOnTemplateCreated(update_template, info);  // cubemap probe
    } catch (...) {
    }
  }
  if (ReflectionsWanted()) {
    try {
      MirrorOnTemplateCreated(update_template, info);  // DGI's own texture array (item 23)
      // RT glass fog: a template that writes the fog volume (b18 element 0).
      const std::lock_guard lock(g_fog_view_mutex);
      g_fog_templates.erase(Opaque(update_template));
      g_dfg_templates.erase(Opaque(update_template));
      for (std::uint32_t i = 0u; i < info->descriptorUpdateEntryCount && info->pDescriptorUpdateEntries != nullptr;
           ++i) {
        const auto& e = info->pDescriptorUpdateEntries[i];
        if (e.dstBinding == kFogPassBinding && e.descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
            && e.dstArrayElement == 0u && e.descriptorCount != 0u) {
          g_fog_templates[Opaque(update_template)] = e.offset;
        }
        // RT glass DFG: b12[5].
        if (e.dstBinding == kLeafTextureBinding && e.descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
            && e.dstArrayElement <= kDfgElement && e.dstArrayElement + e.descriptorCount > kDfgElement) {
          g_dfg_templates[Opaque(update_template)] = e.offset + (kDfgElement - e.dstArrayElement) * e.stride;
        }
      }
    } catch (...) {
    }
  }
  try {
    std::vector<TemplateEntry> entries;
    for (std::uint32_t i = 0u; i < info->descriptorUpdateEntryCount && info->pDescriptorUpdateEntries != nullptr; ++i) {
      const auto& e = info->pDescriptorUpdateEntries[i];
      if (!Interesting(e.dstBinding) || !IsBufferType(e.descriptorType) || e.descriptorCount == 0u) continue;
      entries.push_back({e.dstBinding, e.dstArrayElement, e.descriptorCount, e.offset, e.stride});
    }
    auto& d = Descriptors();
    const std::unique_lock lock(d.mutex);
    if (entries.empty()) {
      d.templates.erase(Opaque(update_template));
    } else {
      d.templates[Opaque(update_template)] = std::move(entries);
    }
  } catch (...) {
  }
}

void OnTemplateDestroyed(VkDescriptorUpdateTemplate update_template) {
  if (!RecordsWanted()) return;
  if (ReflectionsWanted()) {
    try {
      ProbeOnTemplateDestroyed(update_template);  // cubemap probe
    } catch (...) {
    }
  }
  MirrorOnTemplateDestroyed(update_template);  // DGI's own texture array (item 23)
  {
    const std::lock_guard lock(g_fog_view_mutex);
    g_fog_templates.erase(Opaque(update_template));
    g_dfg_templates.erase(Opaque(update_template));
  }
  auto& d = Descriptors();
  const std::unique_lock lock(d.mutex);
  d.templates.erase(Opaque(update_template));
}

void OnTemplateUpdate(VkDescriptorSet set, VkDescriptorUpdateTemplate update_template, const void* data) {
  if (!RecordsWanted() || data == nullptr) return;
  if (ReflectionsWanted()) {
    try {
      ProbeOnTemplateUpdate(set, update_template, data);  // cubemap probe (reads only)
    } catch (...) {
    }
  }
  if (ReflectionsWanted()) {
    try {
      MirrorOnTemplateUpdate(set, update_template, data);  // DGI's own texture array (item 23)
      const std::lock_guard lock(g_fog_view_mutex);
      const auto fog = g_fog_templates.find(Opaque(update_template));
      if (fog != g_fog_templates.end()) {
        VkDescriptorImageInfo image = {};
        std::memcpy(&image, static_cast<const std::uint8_t*>(data) + fog->second, sizeof(image));
        if (g_fog_views.size() > kMaxTrackedSets) g_fog_views.clear();
        g_fog_views[Opaque(set)] = {Opaque(image.imageView), Opaque(image.sampler),
                                    static_cast<std::uint32_t>(image.imageLayout)};
      }
      const auto dfg = g_dfg_templates.find(Opaque(update_template));
      if (dfg != g_dfg_templates.end()) {
        VkDescriptorImageInfo image = {};
        std::memcpy(&image, static_cast<const std::uint8_t*>(data) + dfg->second, sizeof(image));
        if (g_dfg_views.size() > kMaxTrackedSets) g_dfg_views.clear();
        g_dfg_views[Opaque(set)] = {Opaque(image.imageView), Opaque(image.sampler),
                                    static_cast<std::uint32_t>(image.imageLayout)};
      }
    } catch (...) {
    }
  }
  try {
    auto& d = Descriptors();
    std::vector<TemplateEntry> entries;
    {
      const std::shared_lock lock(d.mutex);
      const auto found = d.templates.find(Opaque(update_template));
      if (found == d.templates.end()) return;
      entries = found->second;
    }
    std::unique_lock lock(d.mutex);
    std::uint32_t since_yield = 0u;  // let go every 64 elements (as OnDescriptorWrites, Dec 9 2026)
    for (const auto& e : entries) {
      for (std::uint32_t k = 0u; k < e.count; ++k) {
        VkDescriptorBufferInfo info = {};
        std::memcpy(&info, static_cast<const std::uint8_t*>(data) + e.offset + static_cast<std::size_t>(k) * e.stride,
                    sizeof(info));
        RememberLocked(d, Opaque(set), e.binding, e.first + k, info);
        if (++since_yield >= 64u) {
          since_yield = 0u;
          lock.unlock();
          lock.lock();
        }
      }
    }
  } catch (...) {
  }
}

void RecordPrepare(VkCommandBuffer command_buffer, VkImageView depth_view, VkImageLayout depth_layout,
                   std::uint32_t width, std::uint32_t height) {
  const gpu_crash::Scope crash_mark(command_buffer, gpu_crash::Pass::kRtPrepare);
  if (ReflectionsWanted()) {
    if (width != 0u && height != 0u) {
      g_taa_key.store((static_cast<std::uint64_t>(width) << 32u) | height, std::memory_order_relaxed);
    }
    return;
  }
  if (!g_recording.load(std::memory_order_relaxed) || !g_ray_tracing_ready.load(std::memory_order_acquire)) return;
  try {
    const VkDevice device = g_device.load(std::memory_order_acquire);
    const std::lock_guard lock(g_capture_mutex);
    if (g_stage != Stage::kRecording || g_depth_done || device == VK_NULL_HANDLE || command_buffer == VK_NULL_HANDLE
        || depth_view == VK_NULL_HANDLE || width == 0u || height == 0u) {
      return;
    }
    const float tan_x = ssgi_state::g_tan_half_fov_x.load(std::memory_order_relaxed);
    const float tan_y = ssgi_state::g_tan_half_fov_y.load(std::memory_order_relaxed);
    const float near_plane = ssgi_state::g_near.load(std::memory_order_relaxed);
    const float depth_c = ssgi_state::g_depth_c.load(std::memory_order_relaxed);
    if (!(tan_x > 0.f) || !(tan_y > 0.f) || !(near_plane > 0.f) || !(depth_c > 0.f)) {
      if (g_prepare_logs.fetch_add(1u) < 3u) Log("capture skipped: the game's camera is not known yet");
      return;
    }
    if (!EnsureDeviceObjects(device) || !EnsureViewZ(device, width, height)) {
      if (g_prepare_logs.fetch_add(1u) < 3u) Log("capture skipped: could not create the PoC's GPU objects");
      return;
    }
    auto& o = g_objects;
    const std::array<float, 16> params = {
        static_cast<float>(width), static_cast<float>(height), 1.f / static_cast<float>(width),
        1.f / static_cast<float>(height),
        2.f * tan_x, -2.f * tan_y, -tan_x, tan_y,
        -near_plane, -depth_c, 0.9f * near_plane / depth_c, 0.f,
        0.f, 0.f, 0.f, 0.f};
    std::memcpy(o.params.mapped, params.data(), sizeof(params));
    VkDescriptorImageInfo depth = {o.sampler, depth_view, depth_layout};
    VkDescriptorImageInfo view_z = {VK_NULL_HANDLE, o.view_z_view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorBufferInfo uniform = {o.params.buffer, 0u, o.params.size};
    std::array<VkWriteDescriptorSet, 3> writes = {};
    for (std::uint32_t i = 0u; i < 3u; ++i) {
      writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      writes[i].dstSet = o.depth_set;
      writes[i].dstBinding = i;
      writes[i].descriptorCount = 1u;
    }
    writes[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    writes[0].pImageInfo = &depth;
    writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    writes[1].pImageInfo = &view_z;
    writes[2].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    writes[2].pBufferInfo = &uniform;
    g_vk.update_descriptor_sets(device, static_cast<std::uint32_t>(writes.size()), writes.data(), 0u, nullptr);
    VkImageMemoryBarrier to_general = {};
    to_general.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    to_general.srcAccessMask = 0u;
    to_general.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    to_general.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    to_general.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    to_general.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    to_general.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    to_general.image = o.view_z;
    to_general.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
    g_vk.cmd_barrier(command_buffer, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0u, 0u,
                     nullptr, 0u, nullptr, 1u, &to_general);
    g_vk.cmd_bind_pipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, o.depth_pipeline);
    g_vk.cmd_bind_sets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, o.depth_pipeline_layout, 0u, 1u, &o.depth_set,
                       0u, nullptr);
    g_vk.cmd_dispatch(command_buffer, (width + 7u) / 8u, (height + 7u) / 8u, 1u);
    g_depth_done = true;
    g_render_width = width;
    g_render_height = height;
  } catch (...) {
  }
}

// ---- RT glass composite (Dec 8 2026, roadmap C1) --------------------------------------------------------------------
// The RT pass (sssr_runtime.cpp RecordRt) publishes its glass image (detroit_rt_glass: rgb = the change to the glass's
// reflection, a = 1 where glass was found; the SSR pass's size); the adapter's prepare takes it once and adds it onto
// the prepared colour where the game's glass layer shows glass (detroit_rt_glass_composite). Objects made on first use,
// kept for the session.
namespace {
struct GlassComposite {
  bool ready = false;
  bool failed = false;
  VkSampler sampler = VK_NULL_HANDLE;
  VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
  VkPipelineLayout layout = VK_NULL_HANDLE;
  VkPipeline pipeline = VK_NULL_HANDLE;
  VkDescriptorPool pool = VK_NULL_HANDLE;
  std::array<VkDescriptorSet, 16> sets = {};  // a ring: a set is rewritten 16 frames after its last use
  std::uint32_t next = 0u;
  // Counters (binding 3, host-visible; read and cleared with the 5-s glass line): 0 pixels where the glass pass found
  // glass, 1 where the game's layer shows glass, 2 both, 3 changed, 4 the summed |change| luminance x 10000, 5 the
  // composites that ran. Uncleared between a read and the clear (log only).
  GpuBuffer counts;
};
std::mutex g_glass_mutex;
GlassComposite g_glass;
std::atomic<std::uint64_t> g_glass_delta_view{0u};  // this frame's glass image (0: none since the last composite)
std::atomic<int> g_glass_debug_view{0};

// Under g_glass_mutex.
[[nodiscard]] bool EnsureGlassComposite(VkDevice device) {
  auto& g = g_glass;
  if (g.ready) return true;
  if (g.failed) return false;
  g.failed = true;  // until everything below worked
  VkSamplerCreateInfo sampler = {};
  sampler.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
  sampler.magFilter = VK_FILTER_LINEAR;
  sampler.minFilter = VK_FILTER_LINEAR;
  sampler.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
  sampler.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  sampler.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  sampler.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  if (g_vk.create_sampler(device, &sampler, nullptr, &g.sampler) != VK_SUCCESS) {
    Log("glass: could not create the composite's sampler (no RT glass)");
    return false;
  }
  if (!CreateGpuBuffer(device, kGlassCountBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, &g.counts,
                       "glass composite counters")
      || g.counts.mapped == nullptr) {
    Log("glass: could not create the composite's counters (no RT glass)");
    return false;
  }
  std::memset(g.counts.mapped, 0, kGlassCountBytes);
  g_glass_counts.store(static_cast<std::uint32_t*>(g.counts.mapped), std::memory_order_release);
  const std::array<VkDescriptorSetLayoutBinding, 6> bindings = {
      Binding(0u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE), Binding(1u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
      Binding(2u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER), Binding(3u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
      Binding(4u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE), Binding(5u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE)};  // match check
  VkDescriptorSetLayoutCreateInfo set_info = {};
  set_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  set_info.bindingCount = static_cast<std::uint32_t>(bindings.size());
  set_info.pBindings = bindings.data();
  const VkPushConstantRange push = {VK_SHADER_STAGE_COMPUTE_BIT, 0u, 16u};
  VkPipelineLayoutCreateInfo layout_info = {};
  layout_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  layout_info.setLayoutCount = 1u;
  layout_info.pSetLayouts = &g.set_layout;
  layout_info.pushConstantRangeCount = 1u;
  layout_info.pPushConstantRanges = &push;
  if (g_vk.create_set_layout(device, &set_info, nullptr, &g.set_layout) != VK_SUCCESS
      || g_vk.create_pipeline_layout(device, &layout_info, nullptr, &g.layout) != VK_SUCCESS
      || !CreatePipeline(device, ToWords(__detroit_rt_glass_composite_base), g.layout, &g.pipeline)) {
    Log("glass: could not create the composite's pipeline (no RT glass)");
    return false;
  }
  const std::array<VkDescriptorPoolSize, 3> sizes = {{
      {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 3u * static_cast<std::uint32_t>(g.sets.size())},
      {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 2u * static_cast<std::uint32_t>(g.sets.size())},
      {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, static_cast<std::uint32_t>(g.sets.size())},
  }};
  VkDescriptorPoolCreateInfo pool = {};
  pool.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
  pool.maxSets = static_cast<std::uint32_t>(g.sets.size());
  pool.poolSizeCount = static_cast<std::uint32_t>(sizes.size());
  pool.pPoolSizes = sizes.data();
  if (g_vk.create_descriptor_pool(device, &pool, nullptr, &g.pool) != VK_SUCCESS) {
    Log("glass: could not create the composite's descriptor pool (no RT glass)");
    return false;
  }
  std::array<VkDescriptorSetLayout, 16> layouts = {};
  layouts.fill(g.set_layout);
  VkDescriptorSetAllocateInfo allocate = {};
  allocate.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
  allocate.descriptorPool = g.pool;
  allocate.descriptorSetCount = static_cast<std::uint32_t>(layouts.size());
  allocate.pSetLayouts = layouts.data();
  if (g_vk.allocate_descriptor_sets(device, &allocate, g.sets.data()) != VK_SUCCESS) {
    Log("glass: could not allocate the composite's descriptor sets (no RT glass)");
    return false;
  }
  g.failed = false;
  g.ready = true;
  Log("glass: composite ready (RT reflections on glass: the glass change is added where the game's glass layer shows "
      "glass)");
  return true;
}
}  // namespace

void NoteGlassRecord(GlassRecordReason reason) {
  const auto i = static_cast<std::size_t>(reason);
  if (i < g_glass_records.size()) g_glass_records[i].fetch_add(1u, std::memory_order_relaxed);
}

void PublishGlass(VkImageView delta_view) {
  g_glass_delta_view.store(Opaque(delta_view), std::memory_order_release);
  g_glass_passes.fetch_add(1u, std::memory_order_relaxed);
}

void SetGlassDebugView(int view) { g_glass_debug_view.store(std::clamp(view, 0, 2), std::memory_order_relaxed); }

std::atomic<bool> g_glass_history{true};
bool ReflectionGlassHistory() { return g_glass_history.load(std::memory_order_relaxed); }
void SetGlassHistoryLive(bool on) { g_glass_history.store(on, std::memory_order_relaxed); }

void SetGlassTestAll(bool on) { g_glass_all.store(on, std::memory_order_relaxed); }

void SetGlassMovingRule(int rule) { g_glass_moving_rule.store(std::clamp(rule, 0, 2), std::memory_order_relaxed); }

void SetGlassFog(bool on) { g_glass_fog_on.store(on, std::memory_order_relaxed); }
void SetSetForget(bool on) { g_set_forget.store(on, std::memory_order_relaxed); }
void SetDeferSlots(bool on) { g_defer_slots.store(on, std::memory_order_relaxed); }

void RebindGameComputePipeline(VkCommandBuffer command_buffer) {
  if (command_buffer == VK_NULL_HANDLE || g_vk.cmd_bind_pipeline == nullptr) return;
  const std::uint64_t cb = Opaque(command_buffer);
  for (const auto& entry : t_game_compute) {
    if (entry.command_buffer == cb && entry.pipeline != VK_NULL_HANDLE) {
      g_vk.cmd_bind_pipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, entry.pipeline);
      g_compute_rebinds.fetch_add(1u, std::memory_order_relaxed);
      return;
    }
  }
}

bool GlassFogForFrame(VkImageView* view, VkSampler* sampler, VkImageLayout* layout, std::uint64_t* generation) {
  if (view == nullptr || sampler == nullptr || layout == nullptr || generation == nullptr) return false;
  if (!ReflectionGlassEnabled() || !g_glass_fog_on.load(std::memory_order_relaxed)) return false;
  const std::lock_guard lock(g_fog_view_mutex);
  if (g_glass_fog_published.view == 0u || g_glass_fog_published.sampler == 0u) return false;
  if (NowUs() - g_glass_fog_published_us > 100000) return false;  // only this frame's fill's
  *view = FromOpaque<VkImageView>(g_glass_fog_published.view);
  *sampler = FromOpaque<VkSampler>(g_glass_fog_published.sampler);
  *layout = static_cast<VkImageLayout>(g_glass_fog_published.layout);
  *generation = g_glass_fog_generation;
  return true;
}

bool GlassDfgForFrame(VkImageView* view, VkSampler* sampler, VkImageLayout* layout) {
  if (view == nullptr || sampler == nullptr || layout == nullptr || !ReflectionGlassEnabled()) return false;
  const std::lock_guard lock(g_fog_view_mutex);
  if (g_glass_dfg_published.view == 0u || g_glass_dfg_published.sampler == 0u) return false;
  if (NowUs() - g_glass_dfg_published_us > 100000) return false;  // only this frame's fill's (the view is in use now)
  *view = FromOpaque<VkImageView>(g_glass_dfg_published.view);
  *sampler = FromOpaque<VkSampler>(g_glass_dfg_published.sampler);
  *layout = static_cast<VkImageLayout>(g_glass_dfg_published.layout);
  return true;
}

void SetGlassShaderConstants(bool on) { g_glass_constants_on.store(on, std::memory_order_relaxed); }

void SetGlassCoarse(int rule) { g_glass_coarse.store(std::clamp(rule, 0, 2), std::memory_order_relaxed); }

void SetGlassVirtual(bool on) { g_glass_virtual.store(on, std::memory_order_relaxed); }
void SetGlassSmall(bool on) { g_glass_small.store(on, std::memory_order_relaxed); }
void SetGlassCorner(bool on) { g_glass_corner.store(on, std::memory_order_relaxed); }
void SetGlassDepthCheck(bool on) { g_glass_depth_check.store(on, std::memory_order_relaxed); }
void SetGlassJitterMode(int mode) { g_glass_jitter_mode.store(mode, std::memory_order_relaxed); }

void SetGlassStrong(bool on) { g_glass_strong.store(on, std::memory_order_relaxed); }

void RecordGlassComposite(VkCommandBuffer command_buffer, VkImageView color_view, std::uint32_t width,
                          std::uint32_t height) {
  g_glass_composite_size.store((static_cast<std::uint64_t>(width) << 32u) | height, std::memory_order_relaxed);
  if (!ReflectionGlassEnabled()) {
    g_glass_delta_view.store(0u, std::memory_order_relaxed);
    return;
  }
  std::uint64_t delta = g_glass_delta_view.exchange(0u, std::memory_order_acq_rel);
  // Dec 9 2026 evening (the author: "the glass reflections on the tubes appear and reappear"): about 1 frame in 7 had no glass
  // pass (log "without a glass pass" 21-22 per 5 s), and those frames added nothing, so the reflections blinked off. Up
  // to kGlassReuseFrames such frames in a row now add the last glass result again (the history image or the slot's
  // glass image: both stay alive for many records). Dec 12 2026 (saved logs, 3,049 five-second windows of play away
  // from captures and loads): ~4 frames per 5 s still have no glass pass in play (the capture tool's pauses add ~8);
  // why is not known, so this reuse is a workaround (notes\Workflow\Band-aids.md).
  constexpr std::uint32_t kGlassReuseFrames = 3u;
  static std::uint64_t last_delta = 0u;
  static std::uint32_t reused_in_a_row = 0u;
  if (delta != 0u) {
    last_delta = delta;
    reused_in_a_row = 0u;
  } else if (last_delta != 0u && reused_in_a_row < kGlassReuseFrames) {
    delta = last_delta;
    ++reused_in_a_row;
    g_glass_reused.fetch_add(1u, std::memory_order_relaxed);
  }
  if (delta == 0u) {
    g_glass_no_pass.fetch_add(1u, std::memory_order_relaxed);
    return;
  }
  const gpu_crash::Scope crash_mark(command_buffer, gpu_crash::Pass::kRtPrepare);
  try {
    const VkDevice device = g_device.load(std::memory_order_acquire);
    if (device == VK_NULL_HANDLE || command_buffer == VK_NULL_HANDLE || color_view == VK_NULL_HANDLE || width == 0u
        || height == 0u) {
      return;
    }
    const std::lock_guard lock(g_glass_mutex);
    if (!EnsureGlassComposite(device)) return;
    // The game's glass layer of this frame (a = how much of what is behind shows through): the change goes only where
    // it shows glass. Without it, nothing is added.
    glass_copy::FrameOpaque layer;
    if (!glass_copy::TakeLayerShared(command_buffer, width, height, &layer)) {
      g_glass_no_layer.fetch_add(1u, std::memory_order_relaxed);
      return;
    }
    auto& g = g_glass;
    const VkDescriptorSet set = g.sets[g.next++ % g.sets.size()];
    const VkDescriptorImageInfo color_info = {VK_NULL_HANDLE, color_view, VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo delta_info = {g.sampler, FromOpaque<VkImageView>(delta), VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo layer_info = {g.sampler, layer.view, VK_IMAGE_LAYOUT_GENERAL};
    // The glass match check's images (the glass pass's object per pixel, the game's marks): always bound (the shader
    // reads them); published by the SSR runtime with the glass pass.
    const std::uint64_t identity_view = g_glass_identity_view.load(std::memory_order_acquire);
    const std::uint64_t marks_view = g_glass_marks_view.load(std::memory_order_acquire);
    if (identity_view == 0u || marks_view == 0u) return;
    const VkDescriptorBufferInfo counts_info = {g.counts.buffer, 0u, kGlassCountBytes};
    const VkDescriptorImageInfo identity_info = {VK_NULL_HANDLE, FromOpaque<VkImageView>(identity_view),
                                                 VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo marks_info = {VK_NULL_HANDLE, FromOpaque<VkImageView>(marks_view), VK_IMAGE_LAYOUT_GENERAL};
    std::array<VkWriteDescriptorSet, 6> writes = {};
    for (std::uint32_t i = 4u; i < 6u; ++i) {
      writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      writes[i].dstSet = set;
      writes[i].dstBinding = i;
      writes[i].descriptorCount = 1u;
      writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
      writes[i].pImageInfo = i == 4u ? &identity_info : &marks_info;
    }
    const std::array<const VkDescriptorImageInfo*, 3> infos = {&color_info, &delta_info, &layer_info};
    for (std::uint32_t i = 0u; i < 4u; ++i) {
      writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      writes[i].dstSet = set;
      writes[i].dstBinding = i;
      writes[i].descriptorCount = 1u;
      if (i == 3u) {
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &counts_info;
      } else {
        writes[i].descriptorType =
            i == 0u ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        writes[i].pImageInfo = infos[i];
      }
    }
    g_vk.update_descriptor_sets(device, static_cast<std::uint32_t>(writes.size()), writes.data(), 0u, nullptr);
    // The glass pass's writes (earlier in the frame, at the SSR pass) and the passes before this one on the colour.
    VkMemoryBarrier before = {};
    before.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    before.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    before.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    // (+ the game's patched glass shaders' marks, written in the fragment stage: the glass match check.)
    g_vk.cmd_barrier(command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0u, 1u, &before, 0u, nullptr, 0u, nullptr);
    g_vk.cmd_bind_pipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, g.pipeline);
    g_vk.cmd_bind_sets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, g.layout, 0u, 1u, &set, 0u, nullptr);
    const std::array<std::int32_t, 4> push = {g_glass_debug_view.load(std::memory_order_relaxed), 0, 0, 0};
    g_vk.cmd_push_constants(command_buffer, g.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, 16u, push.data());
    g_vk.cmd_dispatch(command_buffer, (width + 7u) / 8u, (height + 7u) / 8u, 1u);
    // The marks were cleared here: next frame's glass draws write them again only after that.
    VkMemoryBarrier after = {};
    after.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    after.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT;
    after.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    g_vk.cmd_barrier(command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0u, 1u,
                     &after, 0u, nullptr, 0u, nullptr);
    g_glass_composites.fetch_add(1u, std::memory_order_relaxed);
  } catch (...) {
  }
}

void Use() {
  albedo_probe::Use();  // Dec 2, log only (RtPocAlbedoProbe=1)
  if (!EnabledAtStartup()) return;
  if (!RecordsWanted()) {
    Log(std::format("on (research build), RtPoc={}: ray-tracing device only; draw records off", ModeAtStartup()));
    return;
  }
  reshade::register_event<reshade::addon_event::init_pipeline>(OnInitPipeline);
  reshade::register_event<reshade::addon_event::destroy_pipeline>(OnDestroyPipeline);
  reshade::register_event<reshade::addon_event::reset_command_list>(OnResetCommandList);
  reshade::register_event<reshade::addon_event::destroy_command_list>(OnDestroyCommandList);
  reshade::register_event<reshade::addon_event::bind_pipeline>(OnBindPipeline);
  reshade::register_event<reshade::addon_event::bind_index_buffer>(OnBindIndexBuffer);
  if (LeavesWanted()) reshade::register_event<reshade::addon_event::bind_vertex_buffers>(OnBindVertexBuffers);
  reshade::register_event<reshade::addon_event::begin_render_pass>(OnBeginRenderPass);
  reshade::register_event<reshade::addon_event::end_render_pass>(OnEndRenderPass);
  reshade::register_event<reshade::addon_event::draw_indexed>(OnDrawIndexed);
  // Dec 13 2026 (RT code skim): Wanted() is always false here (it needs the device, created later), so this was never
  // registered and plain glass draws did not get set 7 again. Test builds only (the only builds with Glass
  // Reflections); the hook returns at once while no twin exists.
  if constexpr (kGlassReflectionsAllowed) reshade::register_event<reshade::addon_event::draw>(OnDrawForGlassTwin);
  reshade::register_event<reshade::addon_event::draw_or_dispatch_indirect>(OnDrawOrDispatchIndirect);
  reshade::register_event<reshade::addon_event::present>(OnPresent);
  if (ReflectionsWanted()) {
    reshade::register_event<reshade::addon_event::execute_secondary_command_list>(OnExecuteSecondary);
    reshade::register_event<reshade::addon_event::bind_viewports>(OnBindViewports);
    // Cubemap probe (log only): the game's cubemap draws, keyed on the original shader's hash (so
    // DGI's replacement of it is seen too), and destroyed views that were cubemap descriptors.
    // Registered before renodx::mods::shader::Use, which turns on command_action's draw events.
    command_action::Register(CubemapDrawCallback{},
                             {.shader_hash = kCubemapShaderHash, .command_types = command_action::COMMAND_TYPE_DIRECT_DRAW});
    // Band-aid item 10's check (Dec 12 2026): where the game's SSR composite runs relative to the cubemap draw.
    if (CubeProbeLogging()) {  // test builds with RtPocCubeProbe=1 only
      command_action::Register(SsrCompositeCallback{},
                               {.shader_hash = kSsrCompositeShaderHash, .command_types = command_action::COMMAND_TYPE_DISPATCH});
    }
    reshade::register_event<reshade::addon_event::destroy_resource_view>(ProbeOnDestroyView);
    Log("cubemap probe: on (log only): pixel shader 0x32EC9A05 draws, the cubemap pass's descriptor sets and "
        "constant buffers; lines every 5 s");
    g_recording.store(true, std::memory_order_relaxed);  // every frame
    Log(std::format("on (research build), RtPoc=4: ray-traced reflections (the scene every frame; the RT reflection "
                    "pass, SSSR on or off, right of {}% of the width in the split view); F8 cycles split / ray traced / "
                    "screen-space, start view {}",
                    ReflectionSplitPercent(), ReflectionViewMode()));
    return;
  }
  Log(std::format("on (research build), RtPoc={}: {}; one capture frame every {} s (first after {} s of gameplay, at "
                  "most {}); logs only, draws nothing on screen",
                  ModeAtStartup(),
                  DeviceFeaturesWanted() ? "ray-tracing scene from the game's buffers and a coverage test"
                                         : "draw records only (no ray tracing)",
                  kCaptureIntervalMs / 1000u, kFirstCaptureMs / 1000u, kMaxCaptures));
}

