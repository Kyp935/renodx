// Camera snapshots: this frame's view, projection and previous-frame matrices.
// Part of vulkan_layer.cpp: included at its original place inside it (rebuild Phase 2, Dec 11 2026: the code
// was moved unchanged, in the same order; not a standalone header).

#ifdef DETROIT_UPSCALER_FSR
// ---------------------------------------------------------------------------
// Frame generation, step 4d: the game's camera matrices, for Streamline (NVIDIA DLSS) and
// the camera position and axes for AMD FSR frame generation. The main camera's S_PASS is looked for at most every 250 us (ProbeCameraSnapshot; the
// SSGI capture's 2 ms missed about 60% of frames in the first test), and each one found
// keeps a snapshot of that frame's camera: view, inverse view, the previous frame's
// view-projection, view and inverse view, and the jitter of its jittered projection. S_PASS
// is read on the game's worker threads while the TAA is recorded on another, so the TAA
// frame (RecordFrameGenerationPrepare) takes the newest snapshot whose jitter matches its
// own (the jitter changes every frame), whose view is the render size, and that was taken
// during the last two TAA frames (the jitter pattern repeats, so an older snapshot can
// match a frame it doesn't belong to). Of those, one whose previous view is the last
// matched frame's view is preferred (the frame chain). Which signs S_PASS's jitter has
// against the TAA's is learnt from the first frames (the first test: the same signs). With
// no match, Streamline gets identity camera motion as before and AMD the last camera it got.
// Only with frame generation chosen (AMD FSR or NVIDIA DLSS); nothing runs otherwise.
// ---------------------------------------------------------------------------
constexpr std::size_t kPassViewProj = 64u;              // _mViewProj, eye 0 (unjittered)
constexpr std::size_t kPassInvView = 192u;              // _mInvView, eye 0
constexpr std::size_t kPassPrevViewProj = 704u;         // _mPreviousFrameMatrices[0]._mViewProj
constexpr std::size_t kPassPrevView = 768u;             // _mPreviousFrameMatrices[0]._mView
constexpr std::size_t kPassPrevInvView = 832u;          // _mPreviousFrameMatrices[0]._mInvView
constexpr std::size_t kPassJitteredProjection = 1280u;  // _mJitteredProjection[0]
constexpr std::size_t kPassCameraPosition = 1696u;      // _vWorldSpaceCameraPosition[0]
constexpr std::size_t kPassCameraBytes = kPassCameraPosition + 16u;  // read in one go from 0
// RT builds since Dec 4 2026, all builds since Dec 10 2026 (the author: "take what we've learned from the RT build"; the same
// ring feeds the camera cut check, frame generation's camera and the GI / contact shadows' sun): 32. The game's S_PASS views give about 4 new snapshots per frame (the main camera, other
// views of the same size, the main one again between them: 900-970 per 10 s at 22 fps), so 8 held about two frames.
// At the author's glass wall the frame's own camera was sometimes gone before its SSR pass, and the RT world took another
// still view's camera (46 m away) for that frame. The readers scan the ring newest first, so more entries only add
// older candidates.
constexpr std::size_t kCameraSnapshotCount = 32u;
constexpr std::uint64_t kCameraSnapshotMaxAgeMs = 250u;
constexpr std::uint64_t kCameraProbeIntervalUs = 250u;
constexpr float kCameraJitterTolerance = 0.01f;  // render pixels
constexpr std::uint32_t kCameraSignFrames = 16u;  // TAA frames per round of sign voting
constexpr std::uint64_t kCameraWindowMs = 10000u;

struct CameraSnapshot {
  std::uint64_t ms = 0u;   // last seen; 0 = empty
  std::uint64_t seq = 0u;  // CameraSnapshots::lookups when last seen
  // Capture order (CameraSnapshots::captures; Dec 4 2026 night, RT builds' other-view check): when this camera was
  // first kept and last seen again (a refresh of the newest entry moves only the second).
  std::uint64_t first_order = 0u;
  std::uint64_t last_order = 0u;
  float width = 0.f;       // the main view's target (the render size)
  float height = 0.f;
  // _mJitteredProjection[0] p8 * width / 2 and p9 * height / 2: render pixels, S_PASS's signs.
  float jitter_x = 0.f;
  float jitter_y = 0.f;
  fg_streamline::CameraMatrices matrices;
  // For the checks only.
  std::array<float, 16u> view_proj = {};
  std::array<float, 4u> world_position = {};
  // This frame's sun constants from the same S_PASS (Dec 2 2026 release test: the contact pass used the last
  // "main camera" capture, which misses most frames and is sometimes another view; the shadow cascades move with the
  // camera, so only this frame's own matrices fit the shadow map drawn this frame). No image views here.
  bool sun_valid = false;
  contact::Sun sun = {};
  // The same S_PASS's _fLocalSceneExposure (Dec 12 2026; 0 = not read or out of range): the matched frame's own
  // exposure for the Night Vision look (ssgi_state.hpp g_frame_exposure).
  float exposure = 0.f;
  // The game frame this camera was last seen in (Dec 12 2026, band-aid item 22; game_frame.hpp, exact during
  // recording): the SSR pass's camera is the snapshot of its own frame. False on exes game_frame does not support.
  bool game_frame_known = false;
  std::uint32_t game_frame = 0u;
};

struct CameraSnapshots {
  std::mutex mutex;
  std::array<CameraSnapshot, kCameraSnapshotCount> ring = {};
  std::size_t newest = 0u;
  std::uint64_t lookups = 0u;  // TAA frames that asked for a camera
  std::uint64_t captures = 0u;  // snapshots captured (kept or refreshed): CameraSnapshot's order
  // The view of the last matched frame and its lookup number: the next frame's snapshot
  // should have it as its previous view (the frame chain).
  std::array<float, 16u> last_view = {};
  std::uint64_t last_view_lookup = 0u;  // 0 = none
  // The jitter's signs (bit 0: x flipped, bit 1: y flipped); -1 until learnt.
  int signs = -1;
  std::array<std::uint32_t, 4u> sign_votes = {};
  std::uint32_t sign_frames = 0u;
  std::uint32_t sign_rounds_logged = 0u;
  std::uint32_t checks_logged = 0u;
  // The 10 s window (TAA frames asked for a camera).
  std::uint64_t window_start_ms = 0u;
  std::uint32_t frames = 0u;
  std::uint32_t matched = 0u;
  std::array<std::uint32_t, 4u> matched_age = {};  // 0 = the newest snapshot, 3 = 3 or more older
  std::uint32_t no_snapshot = 0u;
  std::uint32_t no_match = 0u;
  std::uint32_t old_skipped = 0u;  // no match, but an older snapshot had the same jitter
  std::uint32_t learning = 0u;
  std::uint32_t pushed = 0u;  // new snapshots kept
  std::uint32_t pushed_unjittered = 0u;  // of which without jitter (never match a TAA frame)
  std::uint32_t chain_ok = 0u;      // matched, and its previous view is the last frame's view
  std::uint32_t chain_broken = 0u;  // matched after a matched frame, but the chain didn't hold
  std::uint32_t chain_choices = 0u;  // the chain picked another snapshot than the newest match
};

// True when `previous_view` (a snapshot's previous-frame view) is `view` (the last frame's).
bool SameCameraView(const std::array<float, 16u>& previous_view, const std::array<float, 16u>& view) {
  for (std::size_t i = 0u; i < 16u; ++i) {
    if (std::abs(previous_view[i] - view[i]) > 1e-5f + 1e-5f * std::abs(view[i])) return false;
  }
  return true;
}

CameraSnapshots& GetCameraSnapshots() {
  static CameraSnapshots snapshots;
  return snapshots;
}

// With either frame generation method: NVIDIA's gets the matrices, AMD's the camera position
// and axes (fg_swapchain.cpp). Also while the reflection cache is on: it is anchored to the
// game's exact camera (GameCameraForSsrFrame). Nothing runs with both off.
bool CameraSnapshotsWanted() {
  const int choice = FrameGenerationChoiceAtStartup();
#ifdef DETROIT_RT_POC
  // Research builds: the RT reflection pass's colour memory is anchored to the game's camera too.
  if (rt_poc::ReflectionsWanted()) return true;
#endif
  // Also while DGI's GI or contact shadows run (Dec 2 2026 merge): they take this frame's camera from the matched
  // snapshot (BridgeEvaluate, contact::t_frame_camera), not from the last "main camera" capture, which is sometimes
  // another view of the same size.
  // And while the AO Temporal Filter runs (Dec 2 2026 evening): its camera step comes from them (AoCameraStep).
  return choice == 1 || choice == 2  // kFrameGenerationAmd, kFrameGenerationNvidia
         || renodx::games::detroitbecomehuman::dlss::sssr::g_cache_enabled.load(std::memory_order_relaxed)
         || ssgi::g_enabled.load(std::memory_order_relaxed) || contact::g_enabled.load(std::memory_order_relaxed)
         || contact::ExtrasWanted()  // Dec 3 2026: the contact pass's lamp / AO extras (this frame's light list)
         || (renodx::games::detroitbecomehuman::dlss::xegtao::g_history.load(std::memory_order_relaxed)
             && renodx::games::detroitbecomehuman::dlss::xegtao::g_enabled.load(std::memory_order_relaxed));
}

// One read cadence for both camera readers: ProbeCameraSnapshot skips the 250 us after any
// capture, including ProbePassConstants' (GI, contact shadows), so one frame's camera is not
// read twice.
std::atomic<std::uint64_t> g_camera_next_probe_us{0u};

std::uint64_t SteadyNowUs() {
  return static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch())
          .count());
}

// From ProbePassConstants, for an accepted main-camera capture (`projection` is its
// _mNoJitterProjection[0]; `width` x `height` its target).
void CaptureCameraSnapshot(
    std::uint64_t device, const PassDescriptor& pass, std::uint64_t dynamic,
    const std::array<float, 16u>& projection, float width, float height, std::uint64_t now) {
  std::array<float, kPassCameraBytes / 4u> words = {};
  if (!ReadPassRange(device, pass, dynamic, 0u, sizeof(words), words.data())) return;
  g_camera_next_probe_us.store(SteadyNowUs() + kCameraProbeIntervalUs, std::memory_order_relaxed);
  // Only the fields used must be finite (eye 1's are not).
  for (const std::size_t offset : {kPassViewProj, kPassView, kPassInvView, kPassPrevViewProj, kPassPrevView,
                                   kPassPrevInvView, kPassJitteredProjection}) {
    for (std::size_t i = 0u; i < 16u; ++i) {
      if (!std::isfinite(words[offset / 4u + i])) return;
    }
  }
  for (std::size_t i = 0u; i < 4u; ++i) {
    if (!std::isfinite(words[kPassCameraPosition / 4u + i])) return;
  }
  const auto matrix_at = [&words](std::size_t offset) {
    std::array<float, 16u> matrix = {};
    std::memcpy(matrix.data(), words.data() + offset / 4u, sizeof(matrix));
    return matrix;
  };
  CameraSnapshot snapshot;
  snapshot.ms = now;
  snapshot.width = width;
  snapshot.height = height;
  const auto jittered = matrix_at(kPassJitteredProjection);
  snapshot.jitter_x = jittered[8u] * width * 0.5f;
  snapshot.jitter_y = jittered[9u] * height * 0.5f;
  auto& matrices = snapshot.matrices;
  matrices.valid = true;
  matrices.projection = projection;
  matrices.view = matrix_at(kPassView);
  matrices.inv_view = matrix_at(kPassInvView);
  matrices.prev_view_proj = matrix_at(kPassPrevViewProj);
  matrices.prev_view = matrix_at(kPassPrevView);
  matrices.prev_inv_view = matrix_at(kPassPrevInvView);
  snapshot.view_proj = matrix_at(kPassViewProj);
  {
    float exposure = 0.f;
    if (ReadPassRange(device, pass, dynamic, kPassLocalSceneExposure, sizeof(exposure), &exposure)
        && std::isfinite(exposure) && exposure > 1.0e-7f && exposure < 100.f) {
      snapshot.exposure = exposure;
    }
  }
  std::memcpy(snapshot.world_position.data(), words.data() + kPassCameraPosition / 4u,
              sizeof(snapshot.world_position));
  // The sun (contact shadows, RT sun shadows): only while they run.
  // (Dec 3 2026: and the game's light list for Lamp Shadows / Micro-Shadows.)
#ifdef DETROIT_RT_POC
  const bool sun_wanted =
      contact::g_enabled.load(std::memory_order_relaxed) || rt_poc::ShadowsEnabled() || contact::ExtrasWanted();
#else
  const bool sun_wanted = contact::g_enabled.load(std::memory_order_relaxed) || contact::ExtrasWanted();
#endif
  if (sun_wanted && ReadSunConstants(device, pass, dynamic, &snapshot.sun)) {
    snapshot.sun_valid = true;
    std::copy(matrices.view.begin(), matrices.view.end(), snapshot.sun.capture_view);
    snapshot.sun.capture_view_known = true;
    snapshot.sun.capture_projection[0] = projection[0u];
    snapshot.sun.capture_projection[1] = projection[5u];
  }

  snapshot.game_frame_known = renodx::games::detroitbecomehuman::dlss::game_frame::Read(&snapshot.game_frame);
  snapshot.sun.frame_known = snapshot.game_frame_known;  // items 15, 18, 20: the light list's frame (the frame rule)
  snapshot.sun.capture_frame = snapshot.game_frame;
  auto& snapshots = GetCameraSnapshots();
  const std::lock_guard lock(snapshots.mutex);
  // The same frame's camera again (several draws per frame): only refresh its time.
  auto& newest = snapshots.ring[snapshots.newest];
  if (newest.ms != 0u && newest.width == snapshot.width && newest.height == snapshot.height
      && newest.jitter_x == snapshot.jitter_x && newest.jitter_y == snapshot.jitter_y
      && newest.matrices.view == matrices.view && newest.matrices.prev_view_proj == matrices.prev_view_proj
      && newest.matrices.projection == matrices.projection) {
    newest.ms = now;
    newest.seq = snapshots.lookups;
    newest.last_order = ++snapshots.captures;
    newest.game_frame_known = snapshot.game_frame_known;  // the latest frame it was seen in (same matrices)
    newest.game_frame = snapshot.game_frame;
    // The game's light list (Dec 3 2026): the frame's first capture is usually its depth pass, whose set 2 has no
    // light arrays or cluster buffers (test: the list known on 1 frame in 7); a later lit draw of the same frame adds
    // them here.
    if (snapshot.sun_valid && snapshot.sun.lights_known && !(newest.sun_valid && newest.sun.lights_known)) {
      if (!newest.sun_valid) {
        newest.sun = snapshot.sun;
        newest.sun_valid = true;
      } else {
        auto& sun = newest.sun;
        const auto& add = snapshot.sun;
        sun.lights_known = true;
        std::copy(std::begin(add.light_buffers), std::end(add.light_buffers), sun.light_buffers);
        std::copy(std::begin(add.light_offsets), std::end(add.light_offsets), sun.light_offsets);
        std::copy(std::begin(add.cluster_buffers), std::end(add.cluster_buffers), sun.cluster_buffers);
        std::copy(std::begin(add.cluster_offsets), std::end(add.cluster_offsets), sun.cluster_offsets);
        std::copy(std::begin(add.cluster_ranges), std::end(add.cluster_ranges), sun.cluster_ranges);
        std::copy(std::begin(add.cluster_matrix), std::end(add.cluster_matrix), sun.cluster_matrix);
        std::copy(std::begin(add.cluster_dims), std::end(add.cluster_dims), sun.cluster_dims);
        std::copy(std::begin(add.cluster_params), std::end(add.cluster_params), sun.cluster_params);
        // (A buffer destroyed between the two reads: the older generation, so neither is bound.)
        sun.lights_generation = std::min(sun.lights_generation, add.lights_generation);
      }
    }
    return;
  }
  snapshot.seq = snapshots.lookups;
  snapshot.first_order = ++snapshots.captures;
  snapshot.last_order = snapshot.first_order;
  snapshots.newest = (snapshots.newest + 1u) % kCameraSnapshotCount;
  snapshots.ring[snapshots.newest] = snapshot;
  ++snapshots.pushed;
  if (std::abs(snapshot.jitter_x) < 1e-4f && std::abs(snapshot.jitter_y) < 1e-4f) ++snapshots.pushed_unjittered;
}

// With frame generation chosen, from each graphics descriptor bind: looks for the main camera's S_PASS
// at most every 250 us (binds that repeat this thread's last checked sets and offsets
// within 2 ms are skipped first), with ProbePassConstants' main-camera test, and keeps a
// snapshot of it. ProbePassConstants itself (SSGI, contact shadows) is unchanged.
thread_local std::uint64_t t_camera_bind_key = 0u;
thread_local std::uint64_t t_camera_bind_us = 0u;

void ProbeCameraSnapshot(
    VkCommandBuffer command_buffer,
    std::uint32_t descriptor_set_count,
    const VkDescriptorSet* descriptor_sets,
    std::uint32_t dynamic_offset_count,
    const std::uint32_t* dynamic_offsets) {
  std::uint64_t key = 1469598103934665603ull;
  const auto mix = [&key](std::uint64_t value) { key = (key ^ value) * 1099511628211ull; };
  for (std::uint32_t index = 0u; index < descriptor_set_count; ++index) mix(ToOpaque(descriptor_sets[index]));
  for (std::uint32_t index = 0u; index < dynamic_offset_count; ++index) mix(dynamic_offsets[index]);
  const std::uint64_t now_us = SteadyNowUs();
  if (key == t_camera_bind_key && now_us - t_camera_bind_us < 2000u) return;
  std::uint64_t next = g_camera_next_probe_us.load(std::memory_order_relaxed);
  if (now_us < next) return;

  auto& probe = GetPassProbe();
  std::optional<PassDescriptor> found;
  {
    const std::shared_lock lock(probe.mutex);
    if (probe.sets.empty()) return;
    for (std::uint32_t index = 0u; index < descriptor_set_count; ++index) {
      const auto entry = probe.sets.find(ToOpaque(descriptor_sets[index]));
      if (entry != probe.sets.end()) {
        found = entry->second;
        // The same set's light 0 (the sun's scene zones; item 5).
        const auto light0 = probe.light0_sets.find(ToOpaque(descriptor_sets[index]));
        if (light0 != probe.light0_sets.end()) {
          found->light0 = light0->second.first;
          found->light0_offset = light0->second.second;
        }
        // The same set's light arrays and cluster buffers (Dec 3 2026: the game's light list).
        const auto lights = probe.game_light_sets.find(ToOpaque(descriptor_sets[index]));
        if (lights != probe.game_light_sets.end()) found->lights = lights->second;
        found->lights_generation = contact::g_light_buffers_generation.load(std::memory_order_acquire);
        break;
      }
    }
  }
  if (!found.has_value()) return;
  if (!g_camera_next_probe_us.compare_exchange_strong(
          next, now_us + kCameraProbeIntervalUs, std::memory_order_relaxed)) {
    return;
  }
  t_camera_bind_key = key;
  t_camera_bind_us = now_us;
  auto* state = FindDeviceFast(command_buffer);
  if (state == nullptr || state->device == VK_NULL_HANDLE) return;
  const auto device = ToOpaque(state->device);

  const std::uint32_t candidates = std::min(dynamic_offset_count, 16u);
  for (std::uint32_t index = 0u; index <= candidates; ++index) {
    if (index == candidates && candidates != 0u) break;
    const std::uint64_t dynamic = index < candidates ? dynamic_offsets[index] : 0u;
    std::array<float, 16u> p = {};  // _mNoJitterProjection[0], column-major
    std::array<float, 2u> target = {};  // _vFrameBufferViewportSize.xy
    if (!ReadPassRange(device, *found, dynamic, kPassNoJitterProjection, sizeof(p), p.data())
        || !ReadPassRange(device, *found, dynamic, kPassFrameBufferViewportSize, sizeof(target), target.data())) {
      continue;
    }
    bool finite = true;
    for (const float value : p) finite &= std::isfinite(value);
    const bool main_camera =
        finite && std::isfinite(target[0u]) && std::isfinite(target[1u]) && p[0u] > 0.f && p[5u] > 0.f
        && std::abs(p[11u] + 1.f) < 1e-4f && std::abs(p[15u]) < 1e-6f && std::abs(p[8u]) < 1e-4f
        && std::abs(p[9u]) < 1e-4f && p[14u] > 0.f && p[10u] > 0.f && target[0u] > 0.f && target[1u] > 0.f;
    if (!main_camera) continue;
    CaptureCameraSnapshot(device, *found, dynamic, p, target[0u], target[1u], ssgi::NowMs());
    return;
  }
}

// Column-major 4x4 helpers for the checks (double).
std::array<double, 16u> CameraMultiply(const std::array<float, 16u>& a, const std::array<float, 16u>& b) {
  std::array<double, 16u> result = {};
  for (std::size_t c = 0u; c < 4u; ++c) {
    for (std::size_t r = 0u; r < 4u; ++r) {
      double sum = 0.0;
      for (std::size_t k = 0u; k < 4u; ++k) {
        sum += static_cast<double>(a[k * 4u + r]) * static_cast<double>(b[c * 4u + k]);
      }
      result[c * 4u + r] = sum;
    }
  }
  return result;
}

// The first matched frames: are the matrices what their names say?
std::string DescribeCameraChecks(
    const CameraSnapshot& snapshot, float jitter_x, float jitter_y, std::size_t age, std::uint32_t check) {
  const auto& m = snapshot.matrices;
  const auto projected = CameraMultiply(m.projection, m.view);
  double view_proj_error = 0.0;
  double view_proj_largest = 0.0;
  for (std::size_t i = 0u; i < 16u; ++i) {
    view_proj_error = std::max(view_proj_error, std::abs(static_cast<double>(snapshot.view_proj[i]) - projected[i]));
    view_proj_largest = std::max(view_proj_largest, std::abs(static_cast<double>(snapshot.view_proj[i])));
  }
  const auto round_trip = CameraMultiply(m.inv_view, m.view);
  double inverse_error = 0.0;
  for (std::size_t i = 0u; i < 16u; ++i) {
    inverse_error = std::max(inverse_error, std::abs(round_trip[i] - (i % 5u == 0u ? 1.0 : 0.0)));
  }
  const double dx = static_cast<double>(m.inv_view[12u]) - snapshot.world_position[0u];
  const double dy = static_cast<double>(m.inv_view[13u]) - snapshot.world_position[1u];
  const double dz = static_cast<double>(m.inv_view[14u]) - snapshot.world_position[2u];
  return std::format(
      "Detroit FG: camera check {}: TAA jitter ({:.4f}, {:.4f}) px matched snapshot {} (0 = newest), "
      "its jitter ({:.4f}, {:.4f}) px at {}x{}; |view-projection - projection x view| {:.3g} (largest entry {:.3g}); "
      "|inverse view x view - I| {:.3g}; camera position ({:.3f}, {:.3f}, {:.3f}) vs the game's ({:.3f}, {:.3f}, "
      "{:.3f}): {:.4f} m apart.",
      check, jitter_x, jitter_y, age, snapshot.jitter_x, snapshot.jitter_y, snapshot.width, snapshot.height,
      view_proj_error, view_proj_largest, inverse_error, m.inv_view[12u], m.inv_view[13u], m.inv_view[14u],
      snapshot.world_position[0u], snapshot.world_position[1u], snapshot.world_position[2u],
      std::sqrt(dx * dx + dy * dy + dz * dz));
}

bool FindCameraSnapshot(
    float jitter_x, float jitter_y, std::uint32_t render_width, std::uint32_t render_height,
    fg_streamline::CameraMatrices* out, contact::Sun* sun_out) {
  if (out == nullptr) return false;
  if (sun_out != nullptr) *sun_out = {};
  const std::uint64_t now = ssgi::NowMs();
  std::vector<std::string> messages;
  bool found = false;
  {
    auto& s = GetCameraSnapshots();
    const std::lock_guard lock(s.mutex);
    if (s.window_start_ms == 0u) s.window_start_ms = now;
    ++s.frames;
    ++s.lookups;

    // Candidates, newest first: the render size, and seen since the TAA frame before the
    // previous one began (a snapshot pushed between TAA lookups i-1 and i has seq i; lookup i
    // runs with lookups = i + 1). Older ones in `old`, for the counts only.
    std::array<std::size_t, kCameraSnapshotCount> candidates = {};  // ring ages
    std::array<std::size_t, kCameraSnapshotCount> old = {};
    std::size_t count = 0u;
    std::size_t old_count = 0u;
    for (std::size_t age = 0u; age < kCameraSnapshotCount; ++age) {
      const auto& snapshot = s.ring[(s.newest + kCameraSnapshotCount - age) % kCameraSnapshotCount];
      if (snapshot.ms == 0u || (now > snapshot.ms && now - snapshot.ms > renodx::games::detroitbecomehuman::dlss::sssr::GapLimitMs(kCameraSnapshotMaxAgeMs))) continue;
      if (std::abs(snapshot.width - static_cast<float>(render_width)) >= 0.5f
          || std::abs(snapshot.height - static_cast<float>(render_height)) >= 0.5f) {
        continue;
      }
      if (snapshot.seq + 2u < s.lookups) {
        old[old_count++] = age;
        continue;
      }
      candidates[count++] = age;
    }
    const auto at_age = [&s](std::size_t age) -> const CameraSnapshot& {
      return s.ring[(s.newest + kCameraSnapshotCount - age) % kCameraSnapshotCount];
    };
    const auto matches = [jitter_x, jitter_y](const CameraSnapshot& snapshot, int signs) {
      const float sx = (signs & 1) != 0 ? -1.f : 1.f;
      const float sy = (signs & 2) != 0 ? -1.f : 1.f;
      return std::abs(sx * snapshot.jitter_x - jitter_x) < kCameraJitterTolerance
             && std::abs(sy * snapshot.jitter_y - jitter_y) < kCameraJitterTolerance;
    };

    if (count == 0u) {
      ++s.no_snapshot;
    } else if (s.signs < 0) {
      // Learning the signs: vote with the two newest candidates (the TAA's own frame is one of
      // them, or the game is recording the next one already). A wrong sign could only match a
      // frame two or more away.
      ++s.learning;
      for (int signs = 0; signs < 4; ++signs) {
        bool any = false;
        for (std::size_t i = 0u; i < std::min<std::size_t>(count, 2u); ++i) any |= matches(at_age(candidates[i]), signs);
        if (any) ++s.sign_votes[static_cast<std::size_t>(signs)];
      }
      if (++s.sign_frames >= kCameraSignFrames) {
        std::array<int, 4u> order = {0, 1, 2, 3};
        std::sort(order.begin(), order.end(), [&s](int a, int b) {
          return s.sign_votes[static_cast<std::size_t>(a)] > s.sign_votes[static_cast<std::size_t>(b)];
        });
        const std::uint32_t best = s.sign_votes[static_cast<std::size_t>(order[0u])];
        const std::uint32_t second = s.sign_votes[static_cast<std::size_t>(order[1u])];
        if (best >= kCameraSignFrames / 2u && best >= 2u * second) {
          s.signs = order[0u];
          messages.push_back(std::format(
              "Detroit FG: camera snapshots: S_PASS's jitter has the TAA's signs {} x, {} y ({} of {} "
              "frames matched; votes {} {} {} {}).",
              (s.signs & 1) != 0 ? "flipped" : "same", (s.signs & 2) != 0 ? "flipped" : "same", best,
              s.sign_frames, s.sign_votes[0u], s.sign_votes[1u], s.sign_votes[2u], s.sign_votes[3u]));
        } else {
          if (s.sign_rounds_logged < 3u) {
            ++s.sign_rounds_logged;
            const auto& newest = at_age(candidates[0u]);
            messages.push_back(std::format(
                "Detroit FG: camera snapshots: no clear jitter match in {} frames (votes same {}, x "
                "flipped {}, y flipped {}, both flipped {}); TAA jitter ({:.4f}, {:.4f}) px, newest snapshot "
                "({:.4f}, {:.4f}) px at {}x{}; trying again.",
                s.sign_frames, s.sign_votes[0u], s.sign_votes[1u], s.sign_votes[2u], s.sign_votes[3u], jitter_x,
                jitter_y, newest.jitter_x, newest.jitter_y, newest.width, newest.height));
          }
          s.sign_votes = {};
        }
        s.sign_frames = 0u;
      }
    } else {
      // The newest snapshot with this frame's jitter; when the last frame was matched, the
      // newest such snapshot that continues its chain is preferred (another view drawn at the
      // render size with the same jitter can't take the frame's place).
      const bool have_chain = s.last_view_lookup != 0u && s.last_view_lookup + 1u == s.lookups;
      std::size_t chosen = kCameraSnapshotCount;  // index into candidates
      std::size_t first_match = kCameraSnapshotCount;
      for (std::size_t i = 0u; i < count; ++i) {
        const auto& snapshot = at_age(candidates[i]);
        if (!matches(snapshot, s.signs)) continue;
        if (first_match == kCameraSnapshotCount) first_match = i;
        if (!have_chain || SameCameraView(snapshot.matrices.prev_view, s.last_view)) {
          chosen = i;
          break;
        }
      }
      if (chosen == kCameraSnapshotCount) chosen = first_match;
      if (chosen != kCameraSnapshotCount) {
        const auto& snapshot = at_age(candidates[chosen]);
        *out = snapshot.matrices;
        if (sun_out != nullptr && snapshot.sun_valid) *sun_out = snapshot.sun;  // sun_out->active marks it
        if (snapshot.exposure > 0.f) {
          ssgi::g_frame_exposure.store(snapshot.exposure, std::memory_order_relaxed);
          ssgi::g_frame_exposure_ms.store(now, std::memory_order_release);
        }
        found = true;
        ++s.matched;
        ++s.matched_age[std::min<std::size_t>(candidates[chosen], 3u)];
        if (have_chain) {
          if (SameCameraView(snapshot.matrices.prev_view, s.last_view)) {
            ++s.chain_ok;
            if (chosen != first_match) ++s.chain_choices;
          } else {
            ++s.chain_broken;
          }
        }
        s.last_view = snapshot.matrices.view;
        s.last_view_lookup = s.lookups;
        if (s.checks_logged < 3u) {
          messages.push_back(
              DescribeCameraChecks(snapshot, jitter_x, jitter_y, candidates[chosen], ++s.checks_logged));
        }
      }
      if (!found) {
        ++s.no_match;
        for (std::size_t i = 0u; i < old_count; ++i) {
          if (matches(at_age(old[i]), s.signs)) {
            ++s.old_skipped;
            break;
          }
        }
      }
    }

    if (now - s.window_start_ms >= kCameraWindowMs) {
      messages.push_back(std::format(
          "Detroit FG: camera matrices for {} of {} frames in the last {:.0f} s (matched snapshot: newest "
          "{}, 1 older {}, 2 older {}, 3+ older {}; no snapshot {}, no jitter match {} (of which only an older "
          "snapshot matched {}), still learning {}); frame chain held {} times, broke {}, chose another snapshot {}; "
          "{} new snapshots ({} without jitter).",
          s.matched, s.frames, static_cast<double>(now - s.window_start_ms) / 1000.0, s.matched_age[0u],
          s.matched_age[1u], s.matched_age[2u], s.matched_age[3u], s.no_snapshot, s.no_match, s.old_skipped,
          s.learning, s.chain_ok, s.chain_broken, s.chain_choices, s.pushed, s.pushed_unjittered));
      s.window_start_ms = now;
      s.frames = 0u;
      s.matched = 0u;
      s.matched_age = {};
      s.no_snapshot = 0u;
      s.no_match = 0u;
      s.old_skipped = 0u;
      s.learning = 0u;
      s.pushed = 0u;
      s.pushed_unjittered = 0u;
      s.chain_ok = 0u;
      s.chain_broken = 0u;
      s.chain_choices = 0u;
    }
  }
  for (const auto& message : messages) reshade::log::message(reshade::log::level::info, message.c_str());
  return found;
}
#endif

// Captures the main camera's projection for SSGI. S_PASS is bound for every
// view the game renders (main camera, shadow maps, UI), so a candidate is only
// accepted when it is Detroit's unjittered reverse-Z perspective with no
// off-centre shift and a framebuffer that matches its viewport.
void ProbePassConstants(
    VkCommandBuffer command_buffer,
    std::uint32_t descriptor_set_count,
    const VkDescriptorSet* descriptor_sets,
    std::uint32_t dynamic_offset_count,
    const std::uint32_t* dynamic_offsets) {
  auto& probe = GetPassProbe();
  const std::uint64_t now = ssgi::NowMs();
  std::uint64_t next = probe.next_probe_ms.load(std::memory_order_relaxed);
  if (now < next) return;

  std::optional<PassDescriptor> found;
  VkDescriptorSet found_set = VK_NULL_HANDLE;
  {
    const std::shared_lock lock(probe.mutex);
    if (probe.sets.empty()) return;
    for (std::uint32_t index = 0u; index < descriptor_set_count; ++index) {
      const auto entry = probe.sets.find(ToOpaque(descriptor_sets[index]));
      if (entry != probe.sets.end()) {
        found = entry->second;
        found_set = descriptor_sets[index];
        // The same set's light 0 (the sun's scene zones; item 5).
        const auto light0 = probe.light0_sets.find(ToOpaque(descriptor_sets[index]));
        if (light0 != probe.light0_sets.end()) {
          found->light0 = light0->second.first;
          found->light0_offset = light0->second.second;
        }
        // The same set's light arrays and cluster buffers (Dec 3 2026: the game's light list).
        const auto lights = probe.game_light_sets.find(ToOpaque(descriptor_sets[index]));
        if (lights != probe.game_light_sets.end()) found->lights = lights->second;
        found->lights_generation = contact::g_light_buffers_generation.load(std::memory_order_acquire);
        break;
      }
    }
  }
  if (!found.has_value()) return;
  // At most one capture attempt every 2 ms across all recording threads.
  if (!probe.next_probe_ms.compare_exchange_strong(
          next, now + 2u, std::memory_order_relaxed)) {
    return;
  }
  auto* state = FindDeviceFast(command_buffer);
  if (state == nullptr || state->device == VK_NULL_HANDLE) return;
  const auto device = ToOpaque(state->device);

  const std::uint32_t candidates = std::min(dynamic_offset_count, 16u);
  bool any_valid = false;
  for (std::uint32_t index = 0u; index <= candidates; ++index) {
    if (index == candidates && candidates != 0u) break;
    const std::uint64_t dynamic = index < candidates ? dynamic_offsets[index] : 0u;

    std::array<float, 3u> cluster = {};  // _fNearP, _fInvNearP, _fFarP
    if (!ReadPassRange(device, *found, dynamic, kPassClusterNearP, sizeof(cluster),
                       cluster.data())) {
      continue;
    }
    const float near_p = cluster[0u];
    const float inv_near_p = cluster[1u];
    const float far_p = cluster[2u];
    if (!std::isfinite(near_p) || !std::isfinite(inv_near_p) || !std::isfinite(far_p)
        || near_p <= 0.f || far_p <= near_p
        || std::abs(near_p * inv_near_p - 1.f) > 1e-3f) {
      continue;
    }
    any_valid = true;

    std::array<float, 16u> p = {};  // _mNoJitterProjection[0], column-major
    std::array<float, 12u> viewports = {};  // fb_viewport, one_on_fb, viewport
    if (!ReadPassRange(device, *found, dynamic, kPassNoJitterProjection, sizeof(p), p.data())
        || !ReadPassRange(device, *found, dynamic, kPassFrameBufferViewportSize,
                          sizeof(viewports), viewports.data())) {
      continue;
    }
    bool finite = true;
    for (const float value : p) finite &= std::isfinite(value);
    const float fb_width = viewports[0u];
    const float fb_height = viewports[1u];
    const float vp_width = viewports[8u];   // _vViewportSize at +32
    const float vp_height = viewports[9u];
    const bool main_camera =
        finite && p[0u] > 0.f && p[5u] > 0.f
        && std::abs(p[11u] + 1.f) < 1e-4f          // reverse-Z perspective
        && std::abs(p[15u]) < 1e-6f
        && std::abs(p[8u]) < 1e-4f && std::abs(p[9u]) < 1e-4f  // not off-centre
        && p[14u] > 0.f && p[10u] > 0.f            // near plane, depth constant
        && fb_width > 0.f && fb_height > 0.f;
    // Render target and viewport sizes are not compared: below 70% resolution
    // scale they differ for the main view (sizes are logged below).
    if (!main_camera) {
      const bool perspective = finite && std::abs(p[11u] + 1.f) < 1e-4f;
      if (perspective && probe.rejects_logged.fetch_add(1u, std::memory_order_relaxed) < 5u) {
        reshade::log::message(
            reshade::log::level::info,
            std::format("Detroit SSGI: perspective view rejected: p00={:.4g} p11={:.4g} "
                        "p8={:.4g} p9={:.4g} p10={:.4g} p14={:.4g} p15={:.4g} "
                        "target={}x{} viewport={}x{}",
                        p[0u], p[5u], p[8u], p[9u], p[10u], p[14u], p[15u], fb_width,
                        fb_height, vp_width, vp_height)
                .c_str());
      }
      continue;
    }
    if ((std::abs(fb_width - vp_width) >= 0.5f || std::abs(fb_height - vp_height) >= 0.5f)
        && probe.subrect_logged.fetch_add(1u, std::memory_order_relaxed) < 5u) {
      reshade::log::message(
          reshade::log::level::info,
          std::format("Detroit SSGI: main camera draws into a sub-area: viewport={}x{} "
                      "target={}x{}",
                      vp_width, vp_height, fb_width, fb_height)
              .c_str());
    }

    {
      // Skip auxiliary draws that are far smaller than the main view seen in
      // the last 500 ms; they can carry a different projection.
      const float area = fb_width * fb_height;
      const float best = probe.best_area.load(std::memory_order_relaxed);
      const std::uint64_t best_ms = probe.best_area_ms.load(std::memory_order_relaxed);
      if (best > 0.f && now - best_ms < 500u && area < 0.25f * best) continue;
      if (area >= best || now - best_ms >= 500u) {
        probe.best_area.store(area, std::memory_order_relaxed);
        probe.best_area_ms.store(now, std::memory_order_relaxed);
      }
    }

    const float tan_x = 1.f / p[0u];
    const float tan_y = 1.f / p[5u];
    ssgi::g_tan_half_fov_x.store(tan_x, std::memory_order_relaxed);
    ssgi::g_tan_half_fov_y.store(tan_y, std::memory_order_relaxed);
    ssgi::g_near.store(p[14u], std::memory_order_relaxed);
    ssgi::g_depth_c.store(p[10u], std::memory_order_relaxed);
    ssgi::g_camera_tick_ms.store(now, std::memory_order_release);
    {
      // The game's scene exposure, for the Night Vision look (real light = buffer / exposure).
      float scene_exposure = 0.f;
      if (ReadPassRange(device, *found, dynamic, kPassLocalSceneExposure, sizeof(scene_exposure),
                        &scene_exposure)
          // Sane range only: one read gave 3e-41 (a view whose pass leaves the field unset).
          && std::isfinite(scene_exposure) && scene_exposure > 1.0e-7f && scene_exposure < 100.f) {
        const float previous = ssgi::g_scene_exposure.exchange(scene_exposure, std::memory_order_relaxed);
        static std::atomic<std::uint32_t> exposure_logged{0u};
        static float exposure_last_logged = 0.f;
        const bool big_change = exposure_last_logged <= 0.f
                                || scene_exposure > exposure_last_logged * 2.f
                                || scene_exposure < exposure_last_logged * 0.5f;
        if (big_change && previous != scene_exposure
            && exposure_logged.fetch_add(1u, std::memory_order_relaxed) < 30u) {
          exposure_last_logged = scene_exposure;
          reshade::log::message(
              reshade::log::level::info,
              std::format("Detroit looks: game scene exposure {:.6g} (1 light unit = {:.4g} cd/m2)",
                          scene_exposure, 1.f / scene_exposure)
                  .c_str());
        }
      }
    }
#ifdef DETROIT_UPSCALER_FSR
    // NVIDIA DLSS frame generation: this frame's camera matrices (step 4d).
    if (CameraSnapshotsWanted()) CaptureCameraSnapshot(device, *found, dynamic, p, fb_width, fb_height, now);
#endif

    // Diagnostics: the first capture, then FOV changes (capped).
    const bool changed = std::abs(p[0u] - probe.last_p00) > 1e-2f * std::abs(p[0u])
                         || std::abs(p[5u] - probe.last_p11) > 1e-2f * std::abs(p[5u]);
    const auto logged = probe.logged.load(std::memory_order_relaxed);
    if (changed && logged < 20u) {
      probe.logged.store(logged + 1u, std::memory_order_relaxed);
      probe.last_p00 = p[0u];
      probe.last_p11 = p[5u];
      reshade::log::message(
          reshade::log::level::info,
          std::format(
              "Detroit SSGI: main camera fov_y={:.2f} fov_x={:.2f} near={:.6g} "
              "depth_c={:.6g} viewport={}x{}",
              2.f * std::atan(tan_y) * 57.2957795f, 2.f * std::atan(tan_x) * 57.2957795f,
              p[14u], p[10u], fb_width, fb_height)
              .c_str());
    }
    // The lit materials' set 1, bound on this thread for this command buffer: the last bind whose set holds the game's
    // shadow maps (Dec 12 2026, root cause A; ShadowSetForCapture).
    const VkDescriptorSet shadow_set = ShadowSetForCapture(command_buffer);
#ifdef DETROIT_TEST_TOOLS
    renodx::games::detroitbecomehuman::dlss::game_frame::NoteCapture();  // Dec 12 2026: the frame-number check
#endif
    ProbeContactShadowInputs(device, found_set, *found, dynamic, p, now, shadow_set);
    return;
  }
  if (!any_valid && probe.misses_logged.fetch_add(1u, std::memory_order_relaxed) < 3u) {
    reshade::log::message(
        reshade::log::level::warning,
        std::format("Detroit SSGI: binding-53 set bound but no dynamic offset "
                    "validated (offsets={}, buffer=0x{:X}, base={})",
                    dynamic_offset_count, ToOpaque(found->buffer), found->offset)
            .c_str());
  }
}

#ifdef DETROIT_RT_POC
// The RT sun shadow takeover test (Dec 8 2026, rt_poc::SunTakeoverWanted): writes of binding 19 elements 0 and 1 (the
// game's sun shadow maps) get rt_poc's compare-ALWAYS sampler in place of the game's depth-compare sampler. Returns the
// writes to pass on (a patched copy in out_writes / out_images, or the game's own when nothing matched).
const VkWriteDescriptorSet* TakeoverShadowWrites(std::uint32_t count, const VkWriteDescriptorSet* writes,
                                                 std::vector<VkWriteDescriptorSet>& out_writes,
                                                 std::vector<VkDescriptorImageInfo>& out_images) {
  if (writes == nullptr || count == 0u) return writes;
  const auto matches = [](const VkWriteDescriptorSet& w) {
    return w.dstBinding == kShadowTexturesBinding && w.pImageInfo != nullptr && w.dstArrayElement < 2u
           && w.descriptorCount != 0u && w.descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
  };
  std::size_t needed = 0u;
  for (std::uint32_t i = 0u; i < count; ++i) {
    if (matches(writes[i])) needed += writes[i].descriptorCount;
  }
  if (needed == 0u) return writes;
  try {
    out_writes.assign(writes, writes + count);
    out_images.reserve(needed);  // no reallocation below: the pointers into it stay valid
    bool changed = false;
    for (auto& w : out_writes) {
      if (!matches(w)) continue;
      const std::size_t start = out_images.size();
      out_images.insert(out_images.end(), w.pImageInfo, w.pImageInfo + w.descriptorCount);
      for (std::uint32_t element = w.dstArrayElement; element < 2u && element - w.dstArrayElement < w.descriptorCount;
           ++element) {
        auto& info = out_images[start + (element - w.dstArrayElement)];
        const VkSampler ours = rt_poc::SunTakeoverSampler(info.sampler);
        if (ours != VK_NULL_HANDLE) {
          info.sampler = ours;
          changed = true;
        }
      }
      w.pImageInfo = out_images.data() + start;
    }
    return changed ? out_writes.data() : writes;
  } catch (...) {
    return writes;
  }
}

// Bytes a descriptor update template reads from its data for one entry (Dec 8 2026, the takeover test's copy).
[[nodiscard]] std::size_t TemplateEntryEnd(const VkDescriptorUpdateTemplateEntry& entry) {
  if (entry.descriptorCount == 0u) return entry.offset;
  if (entry.descriptorType == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK) return entry.offset + entry.descriptorCount;
  std::size_t bytes = sizeof(VkDescriptorBufferInfo);
  switch (entry.descriptorType) {
    case VK_DESCRIPTOR_TYPE_SAMPLER:
    case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
    case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
    case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
    case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
      bytes = sizeof(VkDescriptorImageInfo);
      break;
    case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
    case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
      bytes = sizeof(VkBufferView);
      break;
    case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR:
      bytes = sizeof(VkAccelerationStructureKHR);
      break;
    default:
      break;
  }
  return entry.offset + static_cast<std::size_t>(entry.descriptorCount - 1u) * entry.stride + bytes;
}
#endif

VKAPI_ATTR VkResult VKAPI_CALL LayerCreateDynamicDescriptorUpdateTemplate(
    VkDevice device,
    const VkDescriptorUpdateTemplateCreateInfo* create_info,
    const VkAllocationCallbacks* allocator,
    VkDescriptorUpdateTemplate* descriptor_update_template) {
  auto* state = FindDeviceFast(device);
  if (state == nullptr || state->next_create_descriptor_update_template == nullptr) {
    return VK_ERROR_EXTENSION_NOT_PRESENT;
  }
  const VkResult result = state->next_create_descriptor_update_template(
      device, create_info, allocator, descriptor_update_template);
  if (result != VK_SUCCESS || create_info == nullptr
      || descriptor_update_template == nullptr) {
    return result;
  }

  {
    std::optional<std::size_t> pass_entry;
    std::array<std::optional<std::size_t>, 2u> light_entries = {};
    std::array<std::optional<std::size_t>, 2u> cluster_entries = {};  // bindings 27, 28 (Dec 3 2026)
    std::vector<ShadowTemplateEntry> shadow_entries;
    for (std::uint32_t index = 0u;
         index < create_info->descriptorUpdateEntryCount;
         ++index) {
      const auto& entry = create_info->pDescriptorUpdateEntries[index];
      if ((entry.dstBinding == kClusterCellsBinding || entry.dstBinding == kClusterIndicesBinding)
          && entry.dstArrayElement == 0u && entry.descriptorCount >= 1u
          && entry.descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER) {
        const std::size_t first = entry.dstBinding == kClusterCellsBinding ? 0u : 1u;
        cluster_entries[first] = entry.offset;
        if (first == 0u && entry.descriptorCount >= 2u) cluster_entries[1u] = entry.offset + entry.stride;
      }
      if (entry.dstBinding == kShadowTexturesBinding && entry.dstArrayElement < 2u
          && entry.descriptorCount != 0u && IsShadowTextureType(entry.descriptorType)) {
        shadow_entries.push_back({.offset = entry.offset,
                                  .stride = entry.stride,
                                  .first_element = entry.dstArrayElement,
                                  .count = entry.descriptorCount});
      }
      if (entry.dstBinding == kPassConstantsBinding && entry.dstArrayElement == 0u
          && entry.descriptorCount >= 1u && IsPassConstantsType(entry.descriptorType)) {
        pass_entry = entry.offset;
      }
      // (All builds since the Dec 2 2026 evening: light 0's buffer gives the sun's scene zones.)
      if (entry.dstArrayElement == 0u && entry.descriptorCount >= 1u
          && IsPassConstantsType(entry.descriptorType)) {
        if (entry.dstBinding == kLightArray0Binding) {
          light_entries[0u] = entry.offset;
          if (entry.descriptorCount >= 2u) light_entries[1u] = entry.offset + entry.stride;
        } else if (entry.dstBinding == kLightArray1Binding) {
          light_entries[1u] = entry.offset;
        }
      }
    }
    auto& probe = GetPassProbe();
    const std::unique_lock lock(probe.mutex);
    if (pass_entry.has_value()) {
      probe.templates[ToOpaque(*descriptor_update_template)] = *pass_entry;
    } else {
      probe.templates.erase(ToOpaque(*descriptor_update_template));
    }
    if (light_entries[0u].has_value() || light_entries[1u].has_value()) {
      probe.light_templates[ToOpaque(*descriptor_update_template)] = light_entries;
    } else {
      probe.light_templates.erase(ToOpaque(*descriptor_update_template));
    }
    if (cluster_entries[0u].has_value() || cluster_entries[1u].has_value()) {
      probe.cluster_templates[ToOpaque(*descriptor_update_template)] = cluster_entries;
    } else {
      probe.cluster_templates.erase(ToOpaque(*descriptor_update_template));
    }
    if (!shadow_entries.empty()) {
      probe.shadow_templates[ToOpaque(*descriptor_update_template)] = std::move(shadow_entries);
#ifdef DETROIT_RT_POC
      std::size_t bytes = 0u;
      for (std::uint32_t index = 0u; index < create_info->descriptorUpdateEntryCount; ++index) {
        bytes = std::max(bytes, TemplateEntryEnd(create_info->pDescriptorUpdateEntries[index]));
      }
      probe.shadow_template_bytes[ToOpaque(*descriptor_update_template)] = bytes;
#endif
    } else {
      probe.shadow_templates.erase(ToOpaque(*descriptor_update_template));
      probe.shadow_template_bytes.erase(ToOpaque(*descriptor_update_template));
    }
  }

  std::optional<DynamicDescriptorTemplateEntry> dynamic_entry;
  for (std::uint32_t index = 0u;
       index < create_info->descriptorUpdateEntryCount;
       ++index) {
    const auto& entry = create_info->pDescriptorUpdateEntries[index];
    if (entry.dstBinding == DETROIT_DLSS_TAA_CONSTANT_BINDING_52
        && entry.dstArrayElement == 0u && entry.descriptorCount == 1u
        && entry.descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC) {
      dynamic_entry = {.offset = entry.offset};
    }
  }
#ifdef DETROIT_RT_POC
  rt_poc::OnTemplateCreated(*descriptor_update_template, create_info);
#endif
  const std::unique_lock lock(state->descriptor_template_mutex);
  const auto key = ToOpaque(*descriptor_update_template);
  if (dynamic_entry.has_value()) {
    state->dynamic_descriptor_templates[key] = *dynamic_entry;
  } else {
    state->dynamic_descriptor_templates.erase(key);
  }
  return result;
}

VKAPI_ATTR void VKAPI_CALL LayerDestroyDynamicDescriptorUpdateTemplate(
    VkDevice device,
    VkDescriptorUpdateTemplate descriptor_update_template,
    const VkAllocationCallbacks* allocator) {
  auto* state = FindDeviceFast(device);
  if (state == nullptr) return;
  {
    const std::unique_lock lock(state->descriptor_template_mutex);
    state->dynamic_descriptor_templates.erase(
        ToOpaque(descriptor_update_template));
  }
  {
    auto& probe = GetPassProbe();
    const std::unique_lock lock(probe.mutex);
    probe.templates.erase(ToOpaque(descriptor_update_template));
    probe.light_templates.erase(ToOpaque(descriptor_update_template));
    probe.shadow_templates.erase(ToOpaque(descriptor_update_template));
    probe.shadow_template_bytes.erase(ToOpaque(descriptor_update_template));
  }
#ifdef DETROIT_RT_POC
  rt_poc::OnTemplateDestroyed(descriptor_update_template);
#endif
  if (state->next_destroy_descriptor_update_template != nullptr) {
    state->next_destroy_descriptor_update_template(
        device, descriptor_update_template, allocator);
  }
}

VKAPI_ATTR void VKAPI_CALL LayerUpdateDynamicDescriptorSetWithTemplate(
    VkDevice device,
    VkDescriptorSet descriptor_set,
    VkDescriptorUpdateTemplate descriptor_update_template,
    const void* descriptor_data) {
  auto* state = FindDeviceFast(device);
  if (state == nullptr
      || state->next_update_descriptor_set_with_template == nullptr) {
    return;
  }

#ifdef DETROIT_RT_POC
  rt_poc::OnTemplateUpdate(descriptor_set, descriptor_update_template, descriptor_data);
  std::size_t takeover_bytes = 0u;
  std::vector<std::byte> takeover_data;
#endif
  const void* passed_data = descriptor_data;  // the game's data, or the takeover test's patched copy
  if (descriptor_data != nullptr) {
    std::optional<std::size_t> pass_offset;
    std::array<std::optional<std::size_t>, 2u> light_offsets = {};
    std::array<std::optional<std::size_t>, 2u> cluster_offsets = {};
    std::vector<ShadowTemplateEntry> shadow_entries;
    {
      auto& probe = GetPassProbe();
      const std::shared_lock lock(probe.mutex);
      const auto entry = probe.templates.find(ToOpaque(descriptor_update_template));
      if (entry != probe.templates.end()) pass_offset = entry->second;
      const auto lights = probe.light_templates.find(ToOpaque(descriptor_update_template));
      if (lights != probe.light_templates.end()) light_offsets = lights->second;
      const auto cluster = probe.cluster_templates.find(ToOpaque(descriptor_update_template));
      if (cluster != probe.cluster_templates.end()) cluster_offsets = cluster->second;
      const auto shadows = probe.shadow_templates.find(ToOpaque(descriptor_update_template));
      if (shadows != probe.shadow_templates.end()) shadow_entries = shadows->second;
#ifdef DETROIT_RT_POC
      const auto bytes = probe.shadow_template_bytes.find(ToOpaque(descriptor_update_template));
      if (bytes != probe.shadow_template_bytes.end()) takeover_bytes = bytes->second;
#endif
    }
#ifdef DETROIT_RT_POC
    // The RT sun shadow takeover test (Dec 8 2026, off by default): a copy of the data with rt_poc's compare-ALWAYS
    // sampler for the sun shadow maps (binding 19, elements 0 and 1).
    if (!shadow_entries.empty() && takeover_bytes != 0u && rt_poc::SunTakeoverWanted()) {
      try {
        bool changed = false;
        for (const auto& shadow : shadow_entries) {
          for (std::uint32_t element = shadow.first_element;
               element < 2u && element - shadow.first_element < shadow.count; ++element) {
            const std::size_t at =
                shadow.offset + static_cast<std::size_t>(element - shadow.first_element) * shadow.stride;
            if (at + sizeof(VkDescriptorImageInfo) > takeover_bytes) continue;
            VkDescriptorImageInfo info = {};
            std::memcpy(&info, static_cast<const std::byte*>(descriptor_data) + at, sizeof(info));
            const VkSampler ours = rt_poc::SunTakeoverSampler(info.sampler);
            if (ours == VK_NULL_HANDLE) continue;
            if (!changed) {
              takeover_data.assign(static_cast<const std::byte*>(descriptor_data),
                                   static_cast<const std::byte*>(descriptor_data) + takeover_bytes);
              changed = true;
            }
            info.sampler = ours;
            std::memcpy(takeover_data.data() + at, &info, sizeof(info));
          }
        }
        if (changed) passed_data = takeover_data.data();
      } catch (...) {
        passed_data = descriptor_data;
      }
    }
#endif
    for (const auto& shadow : shadow_entries) {
      for (std::uint32_t element = 0u; element < 2u; ++element) {
        if (element < shadow.first_element || element - shadow.first_element >= shadow.count) {
          continue;
        }
        VkDescriptorImageInfo info = {};
        std::memcpy(&info,
                    static_cast<const std::byte*>(descriptor_data) + shadow.offset
                        + static_cast<std::size_t>(element - shadow.first_element)
                              * shadow.stride,
                    sizeof(info));
        RememberShadowTexture(descriptor_set, element, info);
      }
    }
    if (pass_offset.has_value()) {
      VkDescriptorBufferInfo info = {};
      std::memcpy(&info,
                  static_cast<const std::byte*>(descriptor_data) + *pass_offset,
                  sizeof(info));
      RememberPassDescriptor(descriptor_set, info);
    }
    for (std::size_t slot = 0u; slot < light_offsets.size(); ++slot) {
      if (!light_offsets[slot].has_value()) continue;
      VkDescriptorBufferInfo info = {};
      std::memcpy(&info,
                  static_cast<const std::byte*>(descriptor_data) + *light_offsets[slot],
                  sizeof(info));
      RememberLightArrayDescriptor(descriptor_set, slot, info);
    }
    for (std::size_t slot = 0u; slot < cluster_offsets.size(); ++slot) {
      if (!cluster_offsets[slot].has_value()) continue;
      VkDescriptorBufferInfo info = {};
      std::memcpy(&info, static_cast<const std::byte*>(descriptor_data) + *cluster_offsets[slot], sizeof(info));
      RememberClusterDescriptor(descriptor_set, slot, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, info);
    }
  }

  auto& current = GetCurrentDynamicDescriptorUpdateScope();
  const auto previous = current;
  current = {
      .device = device,
      .template_descriptor_set = descriptor_set,
      .descriptor_update_template = descriptor_update_template,
      .template_data = passed_data,
  };
  state->next_update_descriptor_set_with_template(
      device, descriptor_set, descriptor_update_template, passed_data);
  current = previous;
}

// Dec 10 2026 review: the buffer's memory size, to bound reads through a whole-memory mapping. 0 = unknown.
template <typename State>
