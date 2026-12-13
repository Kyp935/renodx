// ssr_capture.hpp part: RayMarchCallback: the reflection cache camera (UpdateCacheCamera). Included at its original place in ssr_capture.hpp (rebuild Phase 4, Dec 13
// 2026: moved unchanged, in the same order; not a standalone header).
  // Reflection cache: chain this frame's view -> last frame's view transform
  // into the cache-space camera and publish it for the runtime.
  static void UpdateCacheCamera(const float* view_to_prev) {
    static std::mutex mutex;
    static dlss::sssr::CameraChain chain;
    static std::uint32_t logged = 0u;
    static std::uint32_t status_logged = 0u;
    static std::uint32_t resets = 0u;
    static std::uint64_t next_status_ms = 0u;
    const std::uint64_t now = dlss::sssr::SteadyNowMs();
    const std::lock_guard lock(mutex);
#ifdef DETROIT_RT_POC
    dlss::rt_poc::BeginCameraCheck();
#endif
    const auto reset = chain.Update(view_to_prev, now);
    float view[16];
    float inv_view[16];
    chain.Get(view, inv_view);
    // While the reflection cache is on, its space is the game's world space where the game's
    // exact camera is known (WorldAnchor, sssr_state.hpp); the chain still spots the cuts.
    static dlss::sssr::WorldAnchor anchor;
    static bool anchor_was_active = false;
    static std::uint32_t anchor_logged = 0u;
    dlss::sssr::WorldAnchor::Result anchored;
#ifdef DETROIT_RT_POC
    // The RT pass's colour memory lives in world space too (RtPoc=4, whatever SSSR's cache does).
    const bool anchor_wanted = dlss::sssr::g_cache_enabled.load(std::memory_order_relaxed)
                               || dlss::rt_poc::ReflectionsWanted();
#else
    const bool anchor_wanted = dlss::sssr::g_cache_enabled.load(std::memory_order_relaxed);
#endif
    if (anchor_wanted) {
      float game_view[16];
      float game_inv_view[16];
      // RT builds since Dec 4 2026, all builds since Dec 10 2026 (the author: reflections "pop in/out", "everywhere"; the
      // reflection cache follows the same camera): of the matching snapshots, the one that is the chained camera wins. With a still camera the game's other views that hold still match too; the newest
      // was another view's camera on about a third of the frames at his glass wall (35-44 "jumps" per 5 s, frozen and
      // paused), and each moved the remembered scenery away for a frame.
      double prefer[16];
      const bool have_prefer = anchor.Predict(view_to_prev, prefer);
      // Band-aid item 22 (Dec 12 2026): the game frame this SSR pass is recorded in (exact: the game numbers its frames
      // at BeginFrame and records a frame's command lists before the next; verified Dec 12, every capture read
      // "last presented + 1"). The snapshot of that frame is this frame's own camera, not a neighbour frame's that
      // happens to fit the motion, so it is used as it is (below, `frame_matched`).
      std::uint32_t ssr_frame = 0u;
      const bool frame_known = dlss::sssr::g_frame_match.load(std::memory_order_relaxed)
                               && dlss::game_frame::Read(&ssr_frame);
      bool frame_matched = false;
      bool exact = dlss::embedded::GameCameraForSsrFrame(view_to_prev, game_view, game_inv_view,
                                                         have_prefer ? prefer : nullptr,
                                                         frame_known ? &ssr_frame : nullptr, &frame_matched);
      if constexpr (renodx::games::detroitbecomehuman::kTestLogs) {
        // Test builds: how often the frame's own snapshot was there (5 s windows).
        static std::uint32_t window_frames = 0u, window_matched = 0u, window_missing = 0u, window_unknown = 0u;
        static std::uint64_t window_start = 0u;
        ++window_frames;
        if (!frame_known) {
          ++window_unknown;
        } else if (frame_matched) {
          ++window_matched;
        } else {
          ++window_missing;
        }
        if (window_start == 0u) window_start = now;
        if (now - window_start >= 5000u) {
          Log(reshade::log::level::info,
              std::format("SSSR cache camera (5 s): {} SSR frames, the frame's own snapshot {}, none of that frame {} "
                          "(chained camera), frame number not used {} (framematch=0 or unsupported exe).",
                          window_frames, window_matched, window_missing, window_unknown));
          window_start = now;
          window_frames = window_matched = window_missing = window_unknown = 0u;
        }
      }
      // (Research builds until the Dec 2 2026 merge; all builds since, for the reflection cache too: the code review
      // found the release cache following a neighbour frame's camera. The counters and the RT memory resets stay
      // research-only.)
      // The RT world camera is CHAINED from this frame's own motion (Dec 1 flicker hunt: the ghost
      // scenery flickered). GameCameraForSsrFrame only compares the frame's motion with each
      // snapshot's (within 2e-3 / 5 mm) and returns the newest that fits, so with a still or smoothly
      // moving camera it returns a neighbour frame's snapshot (2-22 % of gameplay frames, up to 13 cm /
      // 1.1 deg off). Every such camera moved all ghosts for a frame and, through the 2 cm keys of
      // objects with far pivots, left displaced copies of on-screen objects. The chained camera (last
      // frame's x this view -> last view) is this frame's camera up to a fixed offset of the space,
      // which is harmless; snapping to a snapshot because it is "close" is not (a first check with
      // 2 mm / 0.02 deg still stepped the space while standing still). So a snapshot is used only
      // when there is no camera to chain from (first frame, gap) or it is a jump (over 0.5 m or
      // 20 deg from the chained one: a cut, a teleport), or as a re-sync: the game can move the camera
      // without saying so in the SSR constants (Dec 1: 26.5 cm after a pause, at one of its
      // reflection resets), and the chain is then off for good. A wrong (neighbour frame's) snapshot
      // is off for a frame; after such a move every snapshot is off by the same amount, i.e. the
      // snapshots follow the frame's motion from one to the next while the chain disagrees. Three
      // such frames in a row: the snapshot is taken. The counters say how often each case happened.
      static double last_snapshot[16] = {};  // the last frame's matched snapshot (view -> world)
      static bool last_snapshot_valid = false;
      // Frames since the chain last agreed with a snapshot (or took one): how long it may have been off.
      static std::uint32_t since_same = 0u;
      bool follows = false;  // this snapshot = the last one moved by this frame's motion
      const auto camera_difference = [](const double* a, const float* b, double* move, double* turn) {
        const double dx = static_cast<double>(b[12]) - a[12];
        const double dy = static_cast<double>(b[13]) - a[13];
        const double dz = static_cast<double>(b[14]) - a[14];
        *move = std::sqrt(dx * dx + dy * dy + dz * dz);
        // Rotation difference, linear in the angle (the acos of a trace has a floor of ~0.02 deg for
        // float32 matrices): |R_b - R_a| (Frobenius) = sqrt(2) x angle.
        double sum = 0.0;
        for (int column = 0; column < 3; ++column) {
          for (int row = 0; row < 3; ++row) {
            const double d = static_cast<double>(b[column * 4 + row]) - a[column * 4 + row];
            sum += d * d;
          }
        }
        *turn = std::sqrt(sum * 0.5) * 57.29577951308232;
      };
      if (exact && last_snapshot_valid && reset == dlss::sssr::CameraChain::Reset::kNone) {
        double motion[16];
        double expected[16];
        for (int i = 0; i < 16; ++i) motion[i] = static_cast<double>(view_to_prev[i]);
        dlss::sssr::CameraChain::Multiply(last_snapshot, motion, expected);
        double move = 0.0;
        double turn = 0.0;
        camera_difference(expected, game_inv_view, &move, &turn);
        follows = move <= 0.0003 && turn <= 0.002;
      }
      last_snapshot_valid = exact;
      if (exact) {
        for (int i = 0; i < 16; ++i) last_snapshot[i] = static_cast<double>(game_inv_view[i]);
      }
      if (reset == dlss::sssr::CameraChain::Reset::kNone) {
        static std::uint32_t chained_run = 0u;  // frames in a row chained
        static std::uint32_t resync_run = 0u;   // frames in a row: snapshots follow the motion, the chain is off
        double predicted[16];
        if (anchor.Predict(view_to_prev, predicted)) {
          if (!exact) {
            ++chained_run;
            ++since_same;
#ifdef DETROIT_RT_POC
            dlss::rt_poc::NoteCameraCheck(4u, 0.0, 0.0, chained_run);
#endif
          } else {
            double off_move = 0.0;
            double off_turn = 0.0;
            camera_difference(predicted, game_inv_view, &off_move, &off_turn);
            double frame_sum = 0.0;
            for (int column = 0; column < 3; ++column) {
              for (int row = 0; row < 3; ++row) {
                const double f = static_cast<double>(view_to_prev[column * 4 + row]) - (column == row ? 1.0 : 0.0);
                frame_sum += f * f;
              }
            }
            const double frame_turn = std::sqrt(frame_sum * 0.5) * 57.29577951308232;
            const double frame_move = chain.LastMove();
            const bool same = off_move <= 0.0003 && off_turn <= 0.002;
            // This frame's own snapshot (item 22, Dec 12 2026) and not far from the followed camera: it is the frame's
            // camera, taken as it is (no tolerance chain, no 3-frame re-sync wait). A far one may still be another view
            // the game draws in the same frame (Camera Freeze, menus), so it goes through the other-view and
            // confirmed-jump checks below as before.
            // RT builds since Dec 4 2026, all builds since Dec 10 2026: a jump is taken only when it is confirmed: the snapshot follows the last frame's,
            // which was far off too. A lone far snapshot is another view's camera (as a lone disagreeing one is a
            // wrong snapshot, below); that frame keeps the chain and stores nothing. A real cut waits one frame.
            static bool jump_waiting = false;
            // Dec 4 2026 night (the author's frozen camera: "jumps" of 15.87 m / 81 deg every 25-45 s, each confirmed one
            // restarting RTAO, RT GI and the RT denoiser and moving the RT world to that camera, while frame
            // generation's camera chain never broke; at 16 fps and in slow capture frames the followed camera's own
            // snapshot was often not taken yet or over 100 ms old): a far snapshot that the game kept before the
            // followed camera's latest one is another view it draws beside this camera (its own camera while frozen,
            // a menu's view), not a cut: the chain is kept, nothing is held or restarted. At a real cut the new camera
            // appears only after the old one's last snapshot, so it is held and confirmed as before. The followed
            // camera's snapshots of the last few frames: within 6 frames' motion (2 cm / 0.2 deg more), at most half
            // the jump threshold.
            // A second such frame in a row needs the followed camera seen again since the first: after a switch to a
            // view the game already drew beside it (leaving Camera Freeze, a menu) it is not, and that frame is held
            // and the next confirmed as at any cut (one frame later than a cut to a new camera).
            static std::uint64_t other_view_order = 0u;  // capture order at the last frame's other-view decision
            const bool far_raw = off_move > 0.5 || off_turn > 20.0;
            dlss::embedded::OtherViewCheck other_check = {};
            const bool other_view =
                far_raw
                && dlss::embedded::CameraIsOtherView(predicted, std::min(0.25, 6.0 * frame_move + 0.02),
                                                     std::min(10.0, 6.0 * frame_turn + 0.2), game_inv_view,
                                                     other_view_order, &other_check);
            other_view_order = other_view ? other_check.captures_now : 0u;
#ifdef DETROIT_RT_POC
            if (other_view) {
              dlss::rt_poc::NoteCameraOtherView(off_move, off_turn, other_check.followed_snapshots,
                                                other_check.candidate_snapshots, other_check.candidate_lead,
                                                other_check.followed_captures_ago, other_check.followed_age_ms,
                                                other_check.candidate_age_ms);
            }
#endif
            const bool far_off = far_raw && !other_view;
            const bool trusted = frame_matched && !far_raw;
            const bool jump = far_off && jump_waiting && follows;
            const bool jump_held = far_off && !jump;
            if (jump) dlss::sssr::g_jump_confirmed_ms.store(dlss::sssr::SteadyNowMs(), std::memory_order_release);
            jump_waiting = jump_held;
#ifdef DETROIT_RT_POC
            if (jump_held) {
              dlss::rt_poc::NoteCameraUncertain(off_move, off_turn);
              dlss::rt_poc::NoteCameraJumpHeld();  // RTAO: no trace with this camera (Dec 4 2026)
            }
#endif
            // Off by about one frame's motion: another frame's camera.
            const bool one_frame = std::abs(off_move - frame_move) <= 0.25 * frame_move + 0.0003
                                   && std::abs(off_turn - frame_turn) <= 0.25 * frame_turn + 0.002;
            // Re-sync after 3 such frames, or after 2 when the gap is far more than the frame's own motion
            // (over twice it + 1 cm / 0.1 deg): a snapshot one or two frames stale is off by about one or
            // two frames' motion, so only a real unreported move (or missed frames) passes. Our own rule
            // (the sources have no camera chain); it shortens the uncertain frames by one.
            static std::uint32_t resync_clear_run = 0u;
            // Another view's snapshot (RT builds) is no sign that the chain is off: it never leads to a re-sync.
            const bool candidate = !same && !trusted && !jump && follows && !other_view;
            const bool clear_gap = off_move > 2.0 * frame_move + 0.01 || off_turn > 2.0 * frame_turn + 0.1;
            resync_run = candidate ? resync_run + 1u : 0u;
            resync_clear_run = (candidate && clear_gap) ? resync_clear_run + 1u : 0u;
            const bool resync = resync_run >= 3u || resync_clear_run >= 2u;
            if (resync) {
              resync_run = 0u;
              resync_clear_run = 0u;
            }
            // The chained camera may be off only when the snapshot both disagrees and follows the last
            // one (a real move the frame's motion did not report); a lone disagreeing snapshot is a wrong
            // snapshot (Dec 1 source-check test: 4-16 per 5 s, never followed by a re-sync). The re-sync
            // frame itself takes the snapshot: not uncertain.
#ifdef DETROIT_RT_POC
            if (candidate && !resync) dlss::rt_poc::NoteCameraUncertain(off_move, off_turn);
#endif
            since_same = (same || trusted || jump) ? 0u : since_same + 1u;
            // What was stored while the chain agreed with the game's camera is in the game's world, and a
            // re-sync goes back to that world: it only ends the few frames the chain was off (the game
            // moved the camera without saying so, or the chain missed frames). Until Dec 1 (test 6) every
            // re-sync over 2 cm / 0.1 deg also cleared the colour memory and the remembered scenery; each
            // F7 set slipped the chain by up to 0.46 deg and so wiped both. They start again only when
            // the chain went unconfirmed for longer (kResyncWipeFrames): then much may have been stored
            // in a shifted world.
            constexpr std::uint32_t kResyncWipeFrames = 30u;
            if (resync && since_same > kResyncWipeFrames && (off_move > 0.02 || off_turn > 0.1)) {
#ifdef DETROIT_RT_POC
              dlss::rt_poc::RequestReflectionMemoryReset();
              dlss::rt_poc::RequestReflectionGhostReset();
#endif
              // SSSR's reflection cache holds positions of that shifted space too (Dec 2 2026 merge).
              dlss::sssr::g_cache_reset_request.store(true, std::memory_order_release);
            }
            if (resync) since_same = 0u;
            if (!jump && !resync && !trusted) {
              exact = false;
              ++chained_run;
            } else {
              chained_run = 0u;
            }
#ifdef DETROIT_RT_POC
            dlss::rt_poc::NoteCameraCheck(
                resync ? 5u : (same ? 0u : (trusted ? 7u : (jump ? 3u : (other_view ? 6u : (one_frame ? 1u : 2u))))),
                off_move,
                off_turn, chained_run);
#else
            (void)one_frame;
#endif
          }
        }
      } else if (exact) {
        since_same = 0u;  // a chain restart takes the snapshot
      }
      anchored = anchor.Update(exact ? game_inv_view : nullptr, view_to_prev, reset, now);
      if (anchored.active) anchor.Get(view, inv_view);
    } else {
      anchored = anchor.Update(nullptr, nullptr, dlss::sssr::CameraChain::Reset::kInvalid, now);
    }
#ifdef DETROIT_RT_POC
    // The RT world camera's own motion since the last frame (the anchor's: chained, or a snapshot at a
    // jump), for the RT denoiser at the game's reflection resets: a jump there is a real cut.
    NoteWorldMotion(anchored.active ? inv_view : nullptr, now);
#endif
    if (anchored.active != anchor_was_active && anchor_logged < 10u) {
      ++anchor_logged;
      Log(reshade::log::level::info,
          anchored.active ? "SSSR cache: anchored to the game's camera (world space); camera cuts keep the cache."
                          : "SSSR cache: no game camera match; the cache follows the camera chain (it restarts at cuts).");
    }
    const bool anchor_changed = anchored.active != anchor_was_active;
    anchor_was_active = anchored.active;
    if (reset != dlss::sssr::CameraChain::Reset::kNone) {
      ++resets;
      dlss::sssr::g_denoise_reset_request.store(true, std::memory_order_release);
    }
    // The cache restarts when its space changes: every chain restart in chain space; in world
    // space only after a gap, a teleport or when anchoring starts or ends.
    const bool cache_restart = anchored.active
                                   ? anchored.space_reset
                                   : (reset != dlss::sssr::CameraChain::Reset::kNone || anchored.space_reset);
    if (cache_restart) dlss::sssr::g_cache_reset_request.store(true, std::memory_order_release);
#ifdef DETROIT_RT_POC
    // The RT pass's colour memory is keyed by position in this space. In world space (anchored) a
    // gap, a camera cut or a teleport leaves positions valid: it restarts only when the space itself
    // changes (anchoring starts or ends) or, in chain space, at every chain restart.
    if (anchor_changed || (!anchored.active && (reset != dlss::sssr::CameraChain::Reset::kNone || anchored.space_reset))) {
      dlss::rt_poc::RequestReflectionMemoryReset();
      dlss::rt_poc::RequestReflectionGhostReset();  // ghost scenery: world matrices in the same space
    }
#endif
    dlss::sssr::g_cache_world_anchored.store(anchored.active, std::memory_order_release);
    if (reset == dlss::sssr::CameraChain::Reset::kCut) {
      // For the camera-cut check (log only; see sssr_state.hpp).
      dlss::sssr::g_cut_move_cm.store(
          static_cast<std::uint32_t>(std::min(chain.LastMove() * 100.0, 4.0e9)), std::memory_order_relaxed);
      dlss::sssr::g_cut_turn_deg10.store(
          static_cast<std::uint32_t>(std::min(chain.LastAngleDegrees() * 10.0, 4.0e9)), std::memory_order_relaxed);
      dlss::sssr::g_cut_source.store(0u, std::memory_order_relaxed);
      dlss::sssr::g_cut_seen_ms.store(now, std::memory_order_release);
    }
    // Every 2 s while the cache is on: is the camera motion actually arriving?
    // Capped at 5 lines per session for release (was 200: ~170 lines in a short session).
    if (renodx::games::detroitbecomehuman::kTestLogs  // test build only (Dec 3 2026)
        && dlss::sssr::g_cache_enabled.load(std::memory_order_relaxed) && now >= next_status_ms
        && status_logged < 5u) {
      next_status_ms = now + 2000u;
      ++status_logged;
      const double* m = chain.Matrix();
      std::uint32_t exact_frames = 0u;
      std::uint32_t chained_frames = 0u;
      std::uint32_t unanchored_frames = 0u;
      anchor.TakeCounts(&exact_frames, &chained_frames, &unanchored_frames);
      Log(reshade::log::level::info,
          std::format("SSSR cache chain: last frame move={:.4f} turn={:.3f} deg | since reset "
                      "offset=({:.2f},{:.2f},{:.2f}) turn={:.1f} deg | resets={} | world anchor: exact {}, "
                      "chained {}, not anchored {} frames",
                      chain.LastMove(), chain.LastAngleDegrees(), m[12], m[13], m[14],
                      chain.TotalAngleDegrees(), resets, exact_frames, chained_frames, unanchored_frames));
    }
    // Cache size in use / creation failures, logged whenever they change.
    {
      static std::uint32_t last_resolution = UINT32_MAX;
      static std::uint32_t last_layers = UINT32_MAX;
      static const char* last_error = nullptr;
      const auto resolution = dlss::sssr::g_cache_active_resolution.load(std::memory_order_relaxed);
      const auto layers = dlss::sssr::g_cache_active_layers.load(std::memory_order_relaxed);
      const char* error = dlss::sssr::g_cache_error.load(std::memory_order_relaxed);
      if (resolution != last_resolution || layers != last_layers || error != last_error) {
        last_resolution = resolution;
        last_layers = layers;
        last_error = error;
        Log(error != nullptr ? reshade::log::level::warning : reshade::log::level::info,
            std::format("SSSR cache: in use {}x{} with {} layer(s){}{}", resolution, resolution,
                        layers, error != nullptr ? "; the requested size failed: " : "",
                        error != nullptr ? error : ""));
      }
    }
    dlss::sssr::PublishCamera(view, inv_view, now);
    if (reset != dlss::sssr::CameraChain::Reset::kNone && logged < 10u) {
      ++logged;
      static constexpr const char* kReasons[] = {"none", "first frame", "gap", "invalid matrix", "camera cut"};
      const float* a = view_to_prev;
      Log(reshade::log::level::info,
          std::format("SSSR cache: camera chain reset ({}); view->prev translation=({:.3f},{:.3f},{:.3f}) "
                      "diag=({:.4f},{:.4f},{:.4f}) bottom=({:.3f},{:.3f},{:.3f},{:.3f})",
                      kReasons[static_cast<std::uint32_t>(reset)], a[12], a[13], a[14],
                      a[0], a[5], a[10], a[3], a[7], a[11], a[15]));
    }
  }

  // Offsets into sCB (std140, 1008 bytes), derived from the shader's struct.
  struct ConstantsHeader {
    float scale_bias_x = 0.f;
    float scale_bias_y = 0.f;
    std::int32_t origin_x = 0;
    std::int32_t origin_y = 0;
    std::int32_t input_size_x = 0;
    std::int32_t input_size_y = 0;
    std::uint32_t output_size_x = 0u;
    std::uint32_t output_size_y = 0u;
    std::int32_t neo_x = 0;
    std::int32_t neo_y = 0;
    std::uint32_t eye = 0u;
    // Diagnostics only (logged once; the tracer reads them from the constant buffer itself).
    std::int32_t checkerboarded = 0;
    float upscaling_factor = 0.f;
    std::int32_t handle_motion = 0;
    std::int32_t side_fringe = 0;
    std::int32_t top_fringe = 0;
    // _mVsPosToPrevVsPos[eye] (offset 512 + 64 * eye): this frame's view space -> last frame's.
    float view_to_prev[16] = {};
  };
