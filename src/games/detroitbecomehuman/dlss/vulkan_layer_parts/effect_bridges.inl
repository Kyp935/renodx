// Bridges to the effects: SSSR, SSR camera, AO history.
// Part of vulkan_layer.cpp: included at its original place inside it (rebuild Phase 2, Dec 11 2026: the code
// was moved unchanged, in the same order; not a standalone header).

bool RecordSssr(const SssrDispatchInfo& info) {
  // Each early exit logs its reason once (the caller falls back to the game's SSR).
  const auto refuse = [](const char* reason) {
    thread_local const char* last = nullptr;
    if (reason != last) {
      last = reason;
      Trace(std::string("SSSR: refused before recording: ") + reason);
    }
    return false;
  };
  if (info.command_buffer == 0u || info.game_pipeline_layout == 0u) {
    return refuse("no command buffer or pipeline layout handle");
  }
  const auto command_buffer = FromOpaque<VkCommandBuffer>(info.command_buffer);
  const auto state = FindDeviceSharedFast(command_buffer);
  if (state == nullptr) return refuse("command buffer has no tracked device");
  if (state->destroying.load(std::memory_order_acquire)) return refuse("device is being destroyed");
  if (!state->sssr_available) return refuse("SSSR runtime unavailable on this device");

  SssrGameLayout game_layout = {};
  {
    const std::lock_guard lock(state->tracking_mutex);
    const auto layout = state->sssr_layouts.find(info.game_pipeline_layout);
    if (layout == state->sssr_layouts.end()) {
      return refuse("game pipeline layout is not tracked by the layer");
    }
    if (layout->second.set_layouts.empty()) return refuse("game pipeline layout has no set layouts");
    if (layout->second.push_constant_ranges.size() > game_layout.push_constant_ranges.size()) {
      return refuse("game pipeline layout has more than 4 push-constant ranges");
    }
    game_layout.set0_layout = layout->second.set_layouts[0u];
    game_layout.push_constant_range_count =
        static_cast<std::uint32_t>(layout->second.push_constant_ranges.size());
    std::copy(
        layout->second.push_constant_ranges.begin(),
        layout->second.push_constant_ranges.end(),
        game_layout.push_constant_ranges.begin());
  }

  const SssrRecordInfo record_info = {
      .width = info.width,
      .height = info.height,
      .groups_x = info.groups_x,
      .groups_y = info.groups_y,
      .normal_width = info.normal_width,
      .normal_height = info.normal_height,
      .denoise = info.denoise,
      .constants = info.constants,
      .rt_mode = info.rt_mode,
  };
  const bool recorded =
      state->sssr_runtime.Record(command_buffer, game_layout, record_info);
  if (recorded
      && !RestoreGameComputeBindings(state->next_cmd_bind_descriptor_sets, command_buffer)) {
    thread_local bool restore_logged = false;
    if (!restore_logged) {
      restore_logged = true;
      Trace("SSSR: the game's compute bindings could not be restored after the SSR passes "
            "(binding history unavailable for this command buffer)");
    }
  }
  if (!recorded) {
    // Log each distinct failure once: the caller falls back to the game's SSR.
    thread_local const char* last_logged = nullptr;
    const char* error = state->sssr_runtime.LastError();
    if (error != last_logged) {
      last_logged = error;
      Trace(std::string(info.rt_mode != 0u ? "RT reflection pass: record refused: " : "SSSR: record refused: ")
            + error);
    }
  }
  return recorded;
}

bool GameCameraForSsrFrame(const float* view_to_prev, float* view, float* inv_view, const double* prefer_inv_view,
                           const std::uint32_t* game_frame, bool* frame_matched) {
#ifdef DETROIT_UPSCALER_FSR
  if (frame_matched != nullptr) *frame_matched = false;
  if (view_to_prev == nullptr || view == nullptr || inv_view == nullptr) return false;
  // A snapshot from this frame: newer than ~3 frames at 30 fps.
  constexpr std::uint64_t kMaxAgeMs = 100u;
  static constexpr float kRotationTolerance = 2e-3f;     // matrix entries
  static constexpr float kTranslationTolerance = 5e-3f;  // metres
  const std::uint64_t now = ssgi::NowMs();
  // This frame's view -> last frame's view = previous view (world -> previous view) x inverse view.
  const auto fits_motion = [view_to_prev](const CameraSnapshot& snapshot) {
    const auto product = CameraMultiply(snapshot.matrices.prev_view, snapshot.matrices.inv_view);
    for (std::size_t i = 0u; i < 16u; ++i) {
      const float tolerance = (i >= 12u && i < 15u) ? kTranslationTolerance : kRotationTolerance;
      if (std::abs(product[i] - static_cast<double>(view_to_prev[i])) > tolerance) return false;
    }
    return true;
  };
  // Distance from the preferred camera: metres, and |R_a - R_b| / sqrt(2) as an angle in degrees.
  const auto from_preferred = [prefer_inv_view](const CameraSnapshot& snapshot, double* move, double* turn) {
    const auto& m = snapshot.matrices.inv_view;
    const double dx = static_cast<double>(m[12]) - prefer_inv_view[12];
    const double dy = static_cast<double>(m[13]) - prefer_inv_view[13];
    const double dz = static_cast<double>(m[14]) - prefer_inv_view[14];
    double sum = 0.0;
    for (int column = 0; column < 3; ++column) {
      for (int row = 0; row < 3; ++row) {
        const double d = static_cast<double>(m[column * 4 + row]) - prefer_inv_view[column * 4 + row];
        sum += d * d;
      }
    }
    *move = std::sqrt(dx * dx + dy * dy + dz * dz);
    *turn = std::sqrt(sum * 0.5) * 57.29577951308232;
  };
  std::string dump;  // RT test builds: the ring when the preferred camera was missing (logged after the lock)
  {
    auto& snapshots = GetCameraSnapshots();
    const std::lock_guard lock(snapshots.mutex);
    const CameraSnapshot* newest_match = nullptr;
    bool preferred = false;
    for (std::size_t age = 0u; age < kCameraSnapshotCount; ++age) {
      const std::size_t index = (snapshots.newest + kCameraSnapshotCount - age) % kCameraSnapshotCount;
      const CameraSnapshot& snapshot = snapshots.ring[index];
      if (snapshot.ms == 0u) continue;
      // Band-aid item 22 (Dec 12 2026): with the SSR pass's game frame known, only that frame's snapshots count, at
      // any age (at low frame rates the frame's own snapshot was sometimes over the age limit). A neighbour frame's
      // snapshot that happens to fit the motion (2-22 % of frames before) can no longer be taken.
      if (game_frame != nullptr) {
        if (!snapshot.game_frame_known || snapshot.game_frame != *game_frame) continue;
      } else if (now < snapshot.ms || now - snapshot.ms > kMaxAgeMs) {
        continue;
      }
      if (!fits_motion(snapshot)) continue;
      if (newest_match == nullptr) newest_match = &snapshot;
      if (prefer_inv_view == nullptr) break;
      // The preferred camera (the one the caller already follows): the same test as ssr_capture.hpp's "same"
      // (0.3 mm, 0.002 deg).
      double move = 0.0;
      double turn = 0.0;
      from_preferred(snapshot, &move, &turn);
      if (move <= 0.0003 && turn <= 0.002) {
        newest_match = &snapshot;
        preferred = true;
        break;
      }
    }
    if (newest_match == nullptr) return false;
    if (frame_matched != nullptr) *frame_matched = game_frame != nullptr;
    std::memcpy(view, newest_match->matrices.view.data(), 16u * sizeof(float));
    std::memcpy(inv_view, newest_match->matrices.inv_view.data(), 16u * sizeof(float));
#ifdef DETROIT_RT_POC
    // Test builds (Dec 4 2026): when another view far from the followed camera (a cut's size: 0.5 m / 20 deg) is all
    // that matched, the whole ring once per case (capped): was the frame's own camera pushed out, too old, or there
    // but not fitting the frame's motion?
    if constexpr (renodx::games::detroitbecomehuman::kTestLogs) {
      static std::uint32_t dumps_logged = 0u;
      double move = 0.0;
      double turn = 0.0;
      if (prefer_inv_view != nullptr && !preferred) from_preferred(*newest_match, &move, &turn);
      if (prefer_inv_view != nullptr && !preferred && (move > 0.5 || turn > 20.0) && dumps_logged < 12u) {
        ++dumps_logged;
        dump = std::format(
            "Detroit RT PoC: reflections: camera snapshots: only another view matched ({:.2f} m, {:.1f} deg from the "
            "followed camera; dump {} of 12). Ring, newest first (age ms, size, jitter px, m / deg from the followed "
            "camera, fits the frame's motion):",
            move, turn, dumps_logged);
        for (std::size_t age = 0u; age < kCameraSnapshotCount; ++age) {
          const CameraSnapshot& snapshot =
              snapshots.ring[(snapshots.newest + kCameraSnapshotCount - age) % kCameraSnapshotCount];
          if (snapshot.ms == 0u) continue;
          double m = 0.0;
          double t = 0.0;
          from_preferred(snapshot, &m, &t);
          dump += std::format(" [{}: {} ms, {:.0f}x{:.0f}, ({:.3f}, {:.3f}), {:.2f} / {:.1f}, {}]", age,
                              now >= snapshot.ms ? static_cast<std::int64_t>(now - snapshot.ms)
                                                 : -static_cast<std::int64_t>(snapshot.ms - now),
                              snapshot.width, snapshot.height, snapshot.jitter_x, snapshot.jitter_y, m, t,
                              fits_motion(snapshot) ? "yes" : "no");
        }
      }
    }
#else
    (void)preferred;
#endif
  }
  if (!dump.empty()) reshade::log::message(reshade::log::level::info, dump.c_str());
  return true;
#else
  (void)view_to_prev;
  (void)view;
  (void)inv_view;
  (void)prefer_inv_view;
  (void)game_frame;
  if (frame_matched != nullptr) *frame_matched = false;
  return false;
#endif
}

bool CameraIsOtherView(const double* followed_inv_view, double followed_move, double followed_turn,
                       const float* candidate_inv_view, std::uint64_t followed_since, OtherViewCheck* check) {
#ifdef DETROIT_UPSCALER_FSR
  if (followed_inv_view == nullptr || candidate_inv_view == nullptr) return false;
  const std::uint64_t now = ssgi::NowMs();
  // Distance between a snapshot's camera and a camera: metres, and |R_a - R_b| / sqrt(2) as degrees (as
  // GameCameraForSsrFrame's).
  const auto distance = [](const CameraSnapshot& snapshot, const auto* other, double* move, double* turn) {
    const auto& m = snapshot.matrices.inv_view;
    const double dx = static_cast<double>(m[12]) - static_cast<double>(other[12]);
    const double dy = static_cast<double>(m[13]) - static_cast<double>(other[13]);
    const double dz = static_cast<double>(m[14]) - static_cast<double>(other[14]);
    double sum = 0.0;
    for (int column = 0; column < 3; ++column) {
      for (int row = 0; row < 3; ++row) {
        const double d = static_cast<double>(m[column * 4 + row]) - static_cast<double>(other[column * 4 + row]);
        sum += d * d;
      }
    }
    *move = std::sqrt(dx * dx + dy * dy + dz * dz);
    *turn = std::sqrt(sum * 0.5) * 57.29577951308232;
  };
  // Snapshots of the last 400 ms (slow frames: a capture's 230-390 ms ones still see the frame before).
  constexpr std::uint64_t kMaxAgeMs = 400u;
  // The candidate's own earlier snapshots: within 10 cm / 2 deg of it (a still or slow view).
  constexpr double kCandidateMove = 0.10;
  constexpr double kCandidateTurn = 2.0;
  std::uint64_t followed_last = 0u;     // the followed camera's latest sighting (capture order)
  std::uint64_t followed_last_ms = 0u;
  std::uint64_t candidate_first = 0u;   // the candidate camera's first sighting still in the ring
  std::uint64_t candidate_first_ms = 0u;
  std::uint32_t followed_count = 0u;
  std::uint32_t candidate_count = 0u;
  std::uint64_t captures = 0u;
  {
    auto& snapshots = GetCameraSnapshots();
    const std::lock_guard lock(snapshots.mutex);
    captures = snapshots.captures;
    for (const CameraSnapshot& snapshot : snapshots.ring) {
      if (snapshot.ms == 0u || now < snapshot.ms || now - snapshot.ms > kMaxAgeMs) continue;
      double move = 0.0;
      double turn = 0.0;
      distance(snapshot, followed_inv_view, &move, &turn);
      if (move <= followed_move && turn <= followed_turn) {
        ++followed_count;
        if (snapshot.last_order > followed_last) {
          followed_last = snapshot.last_order;
          followed_last_ms = snapshot.ms;
        }
        continue;
      }
      distance(snapshot, candidate_inv_view, &move, &turn);
      if (move <= kCandidateMove && turn <= kCandidateTurn) {
        ++candidate_count;
        if (candidate_first == 0u || snapshot.first_order < candidate_first) {
          candidate_first = snapshot.first_order;
          candidate_first_ms = snapshot.ms;
        }
      }
    }
  }
  const bool other = followed_last != 0u && candidate_first != 0u && candidate_first < followed_last
                     && followed_last > followed_since;
  if (check != nullptr) {
    check->captures_now = captures;
    check->followed_snapshots = followed_count;
    check->candidate_snapshots = candidate_count;
    check->followed_captures_ago =
        followed_last != 0u ? static_cast<std::uint32_t>(std::min<std::uint64_t>(captures - followed_last, 9999u))
                            : 0u;
    check->candidate_lead = (followed_last != 0u && candidate_first != 0u && candidate_first < followed_last)
                                ? static_cast<std::uint32_t>(std::min<std::uint64_t>(followed_last - candidate_first, 9999u))
                                : 0u;
    check->followed_age_ms =
        followed_last_ms != 0u ? static_cast<std::uint32_t>(std::min<std::uint64_t>(now - followed_last_ms, 9999u)) : 0u;
    check->candidate_age_ms =
        candidate_first_ms != 0u ? static_cast<std::uint32_t>(std::min<std::uint64_t>(now - candidate_first_ms, 9999u))
                                 : 0u;
  }
  return other;
#else
  (void)followed_inv_view;
  (void)followed_move;
  (void)followed_turn;
  (void)candidate_inv_view;
  (void)followed_since;
  (void)check;
  return false;
#endif
}

bool RecordSssrDenoise(const SssrDenoiseDispatchInfo& info) {
  // Each early exit logs its reason once (the caller keeps the game's filter).
  const auto refuse = [](const char* reason) {
    thread_local const char* last = nullptr;
    if (reason != last) {
      last = reason;
      Trace(std::string("SSSR denoiser: refused before recording: ") + reason);
    }
    return false;
  };
  if (info.command_buffer == 0u || info.game_pipeline_layout == 0u) {
    return refuse("no command buffer or pipeline layout handle");
  }
  const auto command_buffer = FromOpaque<VkCommandBuffer>(info.command_buffer);
  const auto state = FindDeviceSharedFast(command_buffer);
  if (state == nullptr) return refuse("command buffer has no tracked device");
  if (state->destroying.load(std::memory_order_acquire)) return refuse("device is being destroyed");
  if (!state->sssr_available) return refuse("SSSR runtime unavailable on this device");

  SssrGameLayout game_layout = {};
  {
    const std::lock_guard lock(state->tracking_mutex);
    // sssr_layouts holds every pipeline layout the game creates.
    const auto layout = state->sssr_layouts.find(info.game_pipeline_layout);
    if (layout == state->sssr_layouts.end()) {
      return refuse("game pipeline layout is not tracked by the layer");
    }
    if (layout->second.set_layouts.empty()) return refuse("game pipeline layout has no set layouts");
    if (layout->second.push_constant_ranges.size() > game_layout.push_constant_ranges.size()) {
      return refuse("game pipeline layout has more than 4 push-constant ranges");
    }
    game_layout.set0_layout = layout->second.set_layouts[0u];
    game_layout.push_constant_range_count =
        static_cast<std::uint32_t>(layout->second.push_constant_ranges.size());
    std::copy(
        layout->second.push_constant_ranges.begin(),
        layout->second.push_constant_ranges.end(),
        game_layout.push_constant_ranges.begin());
  }

  const SssrDenoiseRecordInfo record_info = {.width = info.width, .height = info.height};
  const bool recorded =
      state->sssr_runtime.RecordDenoise(command_buffer, game_layout, record_info);
  if (recorded
      && !RestoreGameComputeBindings(state->next_cmd_bind_descriptor_sets, command_buffer)) {
    thread_local bool restore_logged = false;
    if (!restore_logged) {
      restore_logged = true;
      Trace("SSSR denoiser: the game's compute bindings could not be restored afterwards "
            "(binding history unavailable for this command buffer)");
    }
  }
  if (!recorded) {
    // Log each distinct failure once: the caller falls back to the game's filter.
    thread_local const char* last_logged = nullptr;
    const char* error = state->sssr_runtime.LastError();
    if (error != last_logged) {
      last_logged = error;
      Trace(std::string("SSSR denoiser: record refused: ") + error);
    }
  }
  return recorded;
}

namespace {

// Shared by both XeGTAO recording points. Each early exit logs its reason once
// per call site (the caller keeps the game's HBAO result).
[[nodiscard]] std::shared_ptr<DeviceState> FindXegtaoDevice(
    std::uint64_t opaque_command_buffer, std::uint64_t pipeline_layout,
    XegtaoGameLayout* game_layout, const char** reason) {
  if (opaque_command_buffer == 0u || pipeline_layout == 0u) {
    *reason = "no command buffer or pipeline layout handle";
    return nullptr;
  }
  const auto command_buffer = FromOpaque<VkCommandBuffer>(opaque_command_buffer);
  auto state = FindDeviceSharedFast(command_buffer);
  if (state == nullptr) {
    *reason = "command buffer has no tracked device";
    return nullptr;
  }
  if (state->destroying.load(std::memory_order_acquire)) {
    *reason = "device is being destroyed";
    return nullptr;
  }
  if (!state->xegtao_available) {
    *reason = "XeGTAO runtime unavailable on this device";
    return nullptr;
  }
  const std::lock_guard lock(state->tracking_mutex);
  // sssr_layouts holds every pipeline layout the game creates.
  const auto layout = state->sssr_layouts.find(pipeline_layout);
  if (layout == state->sssr_layouts.end()) {
    *reason = "game pipeline layout is not tracked by the layer";
    return nullptr;
  }
  if (layout->second.set_layouts.empty()) {
    *reason = "game pipeline layout has no set layouts";
    return nullptr;
  }
  if (layout->second.push_constant_ranges.size() > game_layout->push_constant_ranges.size()) {
    *reason = "game pipeline layout has more than 4 push-constant ranges";
    return nullptr;
  }
  game_layout->set0_layout = layout->second.set_layouts[0u];
  game_layout->push_constant_range_count =
      static_cast<std::uint32_t>(layout->second.push_constant_ranges.size());
  std::copy(
      layout->second.push_constant_ranges.begin(),
      layout->second.push_constant_ranges.end(),
      game_layout->push_constant_ranges.begin());
  return state;
}

void TraceXegtaoOnce(const char* prefix, const char* reason) {
  thread_local const char* last = nullptr;
  if (reason != last) {
    last = reason;
    Trace(std::string("XeGTAO: ") + prefix + reason);
  }
}

// AO Temporal Filter (Dec 2 2026 evening; the author: item 4, "last frame's camera at the AO pass"; "I want all features to
// use as much information from the game as possible"): this frame's view -> the previous AO frame's view, from the
// game's own S_PASS (its _mView / _mInvView and _mPreviousFrameMatrices[0]._mView, kept by the camera snapshots).
// The AO's field of view (its HBAO projection) picks the main camera's snapshots (other views of the same size have
// other FOVs); the chain (the snapshot's previous view is the view the last AO frame used) proves the snapshot is this
// frame's. Without it the filter starts its history again this frame (never a wrong reprojection).
struct AoCameraState {
  std::mutex mutex;
  bool last_valid = false;
  std::array<float, 16u> last_view = {};
  // The 10 s log window.
  std::uint64_t window_start_ms = 0u;
  std::uint32_t frames = 0u;
  std::uint32_t chained = 0u;       // this frame's camera found (the chain holds)
  std::uint32_t not_captured = 0u;  // the newest main-camera snapshot is still the last AO frame's
  std::uint32_t restarted = 0u;     // a new camera without the chain (a cut, a skipped frame, the first frame)
  std::uint32_t no_snapshot = 0u;   // no recent snapshot with the AO's field of view
  double fov_ratio_sum = 0.0;       // the newest snapshot's FOV against the AO's (1 = the same camera)
  std::uint32_t fov_ratio_count = 0u;
};

AoCameraState& GetAoCameraState() {
  static AoCameraState state;
  return state;
}

bool AoCameraStep(const XegtaoTraceInfo& info, std::array<float, 12u>* rows) {
  // ndc_to_view = (2 tan_x, -2 tan_y, -tan_x, tan_y) (xegtao_runtime.cpp); the snapshot's projection [0] = 1 / tan_x,
  // [5] = 1 / tan_y.
  const float tan_x = 0.5f * std::abs(info.constants.ndc_to_view[0]);
  const float tan_y = 0.5f * std::abs(info.constants.ndc_to_view[1]);
  constexpr std::uint64_t kMaxAgeMs = 100u;
  constexpr float kFovTolerance = 0.01f;
  const std::uint64_t now = ssgi::NowMs();
  auto& ao = GetAoCameraState();
  const std::lock_guard ao_lock(ao.mutex);
  ++ao.frames;
  const CameraSnapshot* newest = nullptr;
  const CameraSnapshot* chained = nullptr;
  auto& snapshots = GetCameraSnapshots();
  const std::lock_guard lock(snapshots.mutex);
  bool first = true;
  for (std::size_t age = 0u; age < kCameraSnapshotCount; ++age) {
    const CameraSnapshot& s = snapshots.ring[(snapshots.newest + kCameraSnapshotCount - age) % kCameraSnapshotCount];
    if (s.ms == 0u || now < s.ms || now - s.ms > kMaxAgeMs || !s.matrices.valid) continue;
    const float p0 = std::abs(s.matrices.projection[0u]);
    const float p5 = std::abs(s.matrices.projection[5u]);
    if (!(p0 > 0.f) || !(p5 > 0.f)) continue;
    const float ratio_x = tan_x * p0;  // the AO's tan / the snapshot's
    const float ratio_y = tan_y * p5;
    if (first && std::isfinite(ratio_x)) {
      first = false;
      ao.fov_ratio_sum += ratio_x;
      ++ao.fov_ratio_count;
    }
    if (std::abs(ratio_x - 1.f) > kFovTolerance || std::abs(ratio_y - 1.f) > kFovTolerance) continue;
    if (newest == nullptr) newest = &s;
    if (ao.last_valid && SameCameraView(s.matrices.prev_view, ao.last_view)) {
      chained = &s;
      break;
    }
  }
  if (chained != nullptr) {
    // This frame's view -> last frame's view = previous view (world -> previous view) x inverse view, as rows of a
    // 3x4 (column-major source; the RT build's RigidRows layout).
    const auto m = CameraMultiply(chained->matrices.prev_view, chained->matrices.inv_view);
    bool finite = true;
    for (std::size_t r = 0u; r < 3u; ++r) {
      for (std::size_t c = 0u; c < 4u; ++c) {
        const auto value = static_cast<float>(m[c * 4u + r]);
        finite = finite && std::isfinite(value);
        (*rows)[r * 4u + c] = value;
      }
    }
    ao.last_view = chained->matrices.view;
    ao.last_valid = true;
    if (finite) {
      ++ao.chained;
      return true;
    }
    ++ao.restarted;
    return false;
  }
  if (newest != nullptr && ao.last_valid && SameCameraView(newest->matrices.view, ao.last_view)) {
    ++ao.not_captured;  // this frame's camera is not captured yet: keep the last view, start again
    return false;
  }
  if (newest != nullptr) {
    ++ao.restarted;
    ao.last_view = newest->matrices.view;
    ao.last_valid = true;
    return false;
  }
  ++ao.no_snapshot;
  ao.last_valid = false;
  return false;
}

// Every 10 s while the filter runs: where its camera came from, and what the history did (GPU counters).
void LogAoHistoryCheck() {
  auto& ao = GetAoCameraState();
  const std::uint64_t now = ssgi::NowMs();
  std::string text;
  {
    const std::lock_guard lock(ao.mutex);
    if (ao.window_start_ms == 0u) ao.window_start_ms = now;
    if (now < ao.window_start_ms + 10000u) return;
    namespace xs = renodx::games::detroitbecomehuman::dlss::xegtao;
    const std::uint64_t surface = xs::g_rtao_history_stats[0].exchange(0u, std::memory_order_relaxed);
    const std::uint64_t usable = xs::g_rtao_history_stats[1].exchange(0u, std::memory_order_relaxed);
    const std::uint64_t frame_sum = xs::g_rtao_history_stats[2].exchange(0u, std::memory_order_relaxed);
    const std::uint64_t few = xs::g_rtao_history_stats[3].exchange(0u, std::memory_order_relaxed);
    const std::uint64_t clamped = xs::g_rtao_history_stats[4].exchange(0u, std::memory_order_relaxed);
    for (std::size_t i = 5u; i < 8u; ++i) xs::g_rtao_history_stats[i].store(0u, std::memory_order_relaxed);
    const std::uint32_t runs = xs::g_history_runs.exchange(0u, std::memory_order_relaxed);
    const std::uint32_t restarts = xs::g_history_restarts.exchange(0u, std::memory_order_relaxed);
    const char* error = xs::g_history_error.exchange(nullptr, std::memory_order_relaxed);
    const auto pct = [](std::uint64_t part, std::uint64_t whole) {
      return whole != 0u ? 100.0 * static_cast<double>(part) / static_cast<double>(whole) : 0.0;
    };
    text = std::format(
        "Detroit AO temporal filter check ({} AO frames): the game's camera for this frame {} ({:.0f}%), not captured "
        "yet {}, restarted {} (cut, skipped or first frame), no snapshot {}; AO / camera field of view {:.4f}; filter "
        "passes with history {}, started again {}; pixels with usable history {:.1f}% (mean frames {:.2f}), few "
        "frames {:.1f}%, clamped {:.1f}%{}{}",
        ao.frames, ao.chained, pct(ao.chained, ao.frames), ao.not_captured, ao.restarted, ao.no_snapshot,
        ao.fov_ratio_count != 0u ? ao.fov_ratio_sum / ao.fov_ratio_count : 0.0, runs, restarts, pct(usable, surface),
        surface != 0u ? static_cast<double>(frame_sum) / static_cast<double>(surface) : 0.0, pct(few, surface),
        pct(clamped, surface), error != nullptr ? "; not run: " : "", error != nullptr ? error : "");
    ao.window_start_ms = now;
    ao.frames = ao.chained = ao.not_captured = ao.restarted = ao.no_snapshot = 0u;
    ao.fov_ratio_sum = 0.0;
    ao.fov_ratio_count = 0u;
  }
  if (contact::g_log_hook != nullptr) contact::g_log_hook(text.c_str());
}

}  // namespace

bool RecordXegtaoTrace(const XegtaoTraceInfo& info) {
  XegtaoGameLayout game_layout = {};
  const char* reason = "";
  const auto state = FindXegtaoDevice(
      info.command_buffer, info.game_pipeline_layout, &game_layout, &reason);
  if (state == nullptr) {
    TraceXegtaoOnce("trace refused before recording: ", reason);
    return false;
  }
  XegtaoTraceRecordInfo record_info = {
      .depth_width = info.depth_width,
      .depth_height = info.depth_height,
      .ao_width = info.ao_width,
      .ao_height = info.ao_height,
      .constants = info.constants,
  };
  // AO Temporal Filter (Dec 2 2026 evening, Off by default): the game's camera step for the screen-space methods
  // (RTAO, method 3 in research builds, has its own).
  if (xegtao::g_history.load(std::memory_order_relaxed) && xegtao::g_method.load(std::memory_order_relaxed) != 3) {
    record_info.camera_step_valid = AoCameraStep(info, &record_info.camera_step);
    LogAoHistoryCheck();
  }
  const bool recorded = state->xegtao_runtime.RecordTrace(
      FromOpaque<VkCommandBuffer>(info.command_buffer), game_layout, record_info);
  if (!recorded) TraceXegtaoOnce("trace refused: ", state->xegtao_runtime.LastError());
  // Put the game's compute bindings back (see RestoreGameComputeBindings).
  if (recorded
      && !RestoreGameComputeBindings(
          state->next_cmd_bind_descriptor_sets, FromOpaque<VkCommandBuffer>(info.command_buffer))) {
    TraceXegtaoOnce("trace: ", "the game's compute bindings could not be restored afterwards");
  }
  return recorded;
}

bool RecordXegtaoResolve(const XegtaoResolveInfo& info) {
  XegtaoGameLayout game_layout = {};
  const char* reason = "";
  const auto state = FindXegtaoDevice(
      info.command_buffer, info.game_pipeline_layout, &game_layout, &reason);
  if (state == nullptr) {
    TraceXegtaoOnce("resolve refused before recording: ", reason);
    return false;
  }
  const bool recorded = state->xegtao_runtime.RecordResolve(
      FromOpaque<VkCommandBuffer>(info.command_buffer), game_layout, info.ao_width,
      info.ao_height);
  if (!recorded) TraceXegtaoOnce("resolve refused: ", state->xegtao_runtime.LastError());
  // Put the game's compute bindings back (see RestoreGameComputeBindings).
  if (recorded
      && !RestoreGameComputeBindings(
          state->next_cmd_bind_descriptor_sets, FromOpaque<VkCommandBuffer>(info.command_buffer))) {
    TraceXegtaoOnce("resolve: ", "the game's compute bindings could not be restored afterwards");
  }
  return recorded;
}

bool InsertComputeWriteBarrier(std::uint64_t command_buffer) {
  if (command_buffer == 0u) return false;
  const auto vk_command_buffer =
      FromOpaque<VkCommandBuffer>(command_buffer);
  const auto state = FindDeviceSharedFast(vk_command_buffer);
  if (state == nullptr
      || state->destroying.load(std::memory_order_acquire)
      || state->next_cmd_pipeline_barrier == nullptr) {
    return false;
  }
  const VkMemoryBarrier barrier = {
      VK_STRUCTURE_TYPE_MEMORY_BARRIER,
      nullptr,
      VK_ACCESS_SHADER_WRITE_BIT,
      VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
  };
  state->next_cmd_pipeline_barrier(
      vk_command_buffer,
      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
      0u,
      1u,
      &barrier,
      0u,
      nullptr,
      0u,
      nullptr);
  return true;
}

DetroitDlssResultCode DETROIT_DLSS_CALL GetApi(
    std::uint32_t requested_version, DetroitDlssApiV2* api) {
  if (api == nullptr || api->struct_size < sizeof(*api)
      || requested_version != DETROIT_DLSS_ABI_VERSION
      || !executable_verified.load(std::memory_order_acquire)) {
    return DETROIT_DLSS_RESULT_ERROR;
  }
  const auto struct_size = api->struct_size;
  *api = {};
  api->struct_size = struct_size;
  api->abi_version = DETROIT_DLSS_ABI_VERSION;
  api->get_context = &BridgeGetContext;
  api->get_temporal_constants = &BridgeGetTemporalConstants;
  api->get_temporal_snapshot = &BridgeGetTemporalSnapshot;
  api->query_mode = &BridgeQueryMode;
  api->configure = &BridgeConfigure;
  api->evaluate = &BridgeEvaluate;
  api->shutdown = &BridgeShutdown;
  return DETROIT_DLSS_RESULT_SUCCESS;
}
