// fg_streamline.cpp part: the public functions. Included at its original place in fg_streamline.cpp (rebuild Phase 5,
// Dec 13 2026: moved unchanged, in the same order; not a standalone header).

void BeforeSwapchainChange() {
  if (!g_connected.load(std::memory_order_acquire)) return;
  const std::lock_guard lock(g_switch_mutex);
  if (g_switch.on) SetModeLocked(&g_switch, false, "the swapchain changes");
}

void OnSwapchainCreated(const SwapchainInfo& info) {
  if (!g_connected.load(std::memory_order_acquire)) return;
  {
    const std::lock_guard lock(g_switch_mutex);
    if (g_switch.on) SetModeLocked(&g_switch, false, "new swapchain");
    g_switch.swapchain = info;
    g_switch.fresh_streak = 0u;
    g_switch.blocked = false;
    g_switch.vk_memory_paused = false;
    g_switch.off_reason = "new swapchain";
    g_nv_fresh_streak.store(0u, std::memory_order_release);
    g_nv_blocked.store(false, std::memory_order_release);
    const std::int32_t api_error = g_api_error.exchange(0, std::memory_order_acq_rel);
    if (api_error != 0) LogInfo(std::format("Streamline's Vulkan error {} is cleared by the new swapchain.", api_error));
  }
  LogInfo(std::format(
      "Streamline swapchain {}x{} format {}, {} images.",
      info.width,
      info.height,
      static_cast<int>(info.format),
      info.image_count));
  if (g_frame_failed.load(std::memory_order_acquire)) return;
  if (g_frame_api.reflex_set_options == nullptr || g_frame_api.new_frame_token == nullptr
      || g_frame_api.set_constants == nullptr || g_frame_api.set_tag_for_frame == nullptr
      || g_frame_api.reflex_sleep == nullptr || g_frame_api.pcl_set_marker == nullptr) {
    LogWarning("Streamline's per-frame functions are missing; no frame inputs are given to it.");
    return;
  }
  sl::ReflexOptions options;
  options.mode = sl::ReflexMode::eLowLatency;
  options.frameLimitUs = 0u;
  options.useMarkersToOptimize = false;
  options.virtualKey = 0u;
  options.idThread = 0u;
  DWORD fault = 0u;
  const sl::Result result = GuardedReflexSetOptions(g_frame_api.reflex_set_options, options, &fault);
  LogInfo(std::format("Reflex low-latency mode for the new swapchain: {}{}", ResultName(result), FaultText(fault)));
  if (result == sl::Result::eOk) {
    g_reflex_set.store(true, std::memory_order_release);
  } else if (fault != 0u) {
    g_frame_failed.store(true, std::memory_order_release);
  }
}

bool InputsActive() {
  return g_connected.load(std::memory_order_acquire) && g_reflex_set.load(std::memory_order_acquire)
         && !g_frame_failed.load(std::memory_order_acquire);
}

bool SetFrameInputs(
    std::uint64_t id,
    const FrameCamera& camera,
    const TagImage& depth,
    const TagImage& motion,
    VkCommandBuffer command_buffer) {
  if (!InputsActive()) return false;
  const sl::FrameToken* token = Token(id, "slGetNewFrameToken");
  if (token == nullptr) return false;
  const sl::ViewportHandle viewport(0u);

  const sl::Constants constants = BuildConstants(camera, id);
  DWORD fault = 0u;
  sl::Result result = GuardedSetConstants(g_frame_api.set_constants, constants, *token, viewport, &fault);
  if (!NoteResult("slSetConstants", id, result, fault)) return false;
  {
    // (Dec 3 2026: kept for a gap frame, see kRideOutPresents.)
    const std::lock_guard lock(g_last_constants_mutex);
    g_last_constants = constants;
    g_last_constants_valid = true;
  }

  sl::Resource depth_resource = MakeResource(depth);
  sl::Resource motion_resource = MakeResource(motion);
  const sl::ResourceTag tags[2] = {
      sl::ResourceTag(&depth_resource, sl::kBufferTypeDepth, sl::ResourceLifecycle::eValidUntilPresent, nullptr),
      sl::ResourceTag(&motion_resource, sl::kBufferTypeMotionVectors, sl::ResourceLifecycle::eValidUntilPresent, nullptr),
  };
  fault = 0u;
  result = GuardedSetTags(g_frame_api.set_tag_for_frame, *token, viewport, tags, 2u, nullptr, &fault);
  if (result == sl::Result::eErrorMissingInputParameter && fault == 0u && command_buffer != VK_NULL_HANDLE) {
    // Streamline wants the command buffer after all (it records nothing for these tags).
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed)) {
      LogInfo("Streamline asked for the command buffer with the tags; it gets the game's.");
    }
    result = GuardedSetTags(
        g_frame_api.set_tag_for_frame, *token, viewport, tags, 2u, reinterpret_cast<sl::CommandBuffer*>(command_buffer),
        &fault);
  }
  if (!NoteResult("slSetTagForFrame", id, result, fault)) return false;

  g_inputs_window.fetch_add(1u, std::memory_order_relaxed);
  if (g_inputs_thread.exchange(GetCurrentThreadId(), std::memory_order_relaxed) == 0u
      && !g_logged_first_inputs.exchange(true, std::memory_order_relaxed)) {
    LogInfo(std::format(
        "first frame inputs (frame {}, thread {}): depth {}x{} format {} layout {}, motion vectors {}x{} format {} "
        "layout {}; jitter ({:.3f}, {:.3f}) px, motion vector scale ({:.6f}, {:.6f}), near {} far {}, vertical field "
        "of view {:.1f} degrees, aspect {:.3f}, tan(fov/2) ({:.4f}, {:.4f}), depth c {:.3g}, reset {}, jittered motion "
        "vectors {}.",
        id,
        GetCurrentThreadId(),
        depth.width,
        depth.height,
        static_cast<int>(depth.format),
        static_cast<int>(depth.layout),
        motion.width,
        motion.height,
        static_cast<int>(motion.format),
        static_cast<int>(motion.layout),
        constants.jitterOffset.x,
        constants.jitterOffset.y,
        constants.mvecScale.x,
        constants.mvecScale.y,
        constants.cameraNear,
        constants.cameraFar,
        constants.cameraFOV * 57.29578f,
        constants.cameraAspectRatio,
        camera.tan_half_fov_x,
        camera.tan_half_fov_y,
        camera.depth_c,
        camera.reset ? "yes" : "no",
        camera.motion_vectors_jittered ? "yes" : "no"));
  }
  return true;
}

// The picture's area for frame `id` (Dec 6 2026): a back buffer tag without an image, only its extent (Streamline's
// DLSS-G guide, "Backbuffer Subrect Support": the image pointer is optional, Streamline knows the back buffer). Its own
// call, so a refusal leaves the other tags alone; after one refusal it is not sent again this session.
std::atomic<bool> g_area_refused{false};

void TagPictureArea(const sl::FrameToken& token, std::uint64_t id, std::uint64_t packed) {
  if (packed == 0u || g_area_refused.load(std::memory_order_acquire)) return;
  const sl::Extent extent = AreaExtent(packed);
  const sl::ResourceTag tag(nullptr, sl::kBufferTypeBackbuffer, sl::ResourceLifecycle::eValidUntilPresent, &extent);
  DWORD fault = 0u;
  const sl::Result result =
      GuardedSetTags(g_frame_api.set_tag_for_frame, token, sl::ViewportHandle(0u), &tag, 1u, nullptr, &fault);
  if (fault != 0u) {
    (void)NoteResult("slSetTagForFrame (picture area)", id, result, fault);
    return;
  }
  if (result != sl::Result::eOk && !g_area_refused.exchange(true, std::memory_order_acq_rel)) {
    LogWarning(std::format(
        "the picture's area ({}x{} at {}, {}) was refused for frame {}: {}; DLSS-G works on the whole back buffer.",
        extent.width, extent.height, extent.left, extent.top, id, ResultName(result)));
  }
}

void SetHudLessTag(std::uint64_t id, const TagImage* hud_less, const PictureArea* area) {
  if (!InputsActive()) return;
  const sl::FrameToken* token = Token(id, "slGetNewFrameToken");
  if (token == nullptr) return;
  const sl::ViewportHandle viewport(0u);
  const std::uint64_t packed = PackArea(area);
  g_picture_area.store(packed, std::memory_order_release);
  if (g_logged_picture_area.exchange(packed, std::memory_order_acq_rel) != packed) {
    const sl::Extent extent = AreaExtent(packed);
    LogInfo(packed != 0u ? std::format("from frame {}, DLSS-G works on the picture's area of the back buffer: {}x{} at "
                                       "({}, {}) (the picture does not fill the screen).",
                                       id, extent.width, extent.height, extent.left, extent.top)
                         : std::format("from frame {}, the picture fills the screen again; DLSS-G works on the whole "
                                       "back buffer.",
                                       id));
  }
  TagPictureArea(*token, id, packed);
  sl::Resource resource;
  if (hud_less != nullptr) resource = MakeResource(*hud_less);
  const sl::ResourceTag tag(
      hud_less != nullptr ? &resource : nullptr, sl::kBufferTypeHUDLessColor, sl::ResourceLifecycle::eValidUntilPresent,
      nullptr);
  DWORD fault = 0u;
  const sl::Result result = GuardedSetTags(g_frame_api.set_tag_for_frame, *token, viewport, &tag, 1u, nullptr, &fault);
  if (!NoteResult("slSetTagForFrame (HUD-less)", id, result, fault)) return;
  static std::atomic<bool> logged{false};
  if (hud_less != nullptr && !logged.exchange(true, std::memory_order_relaxed)) {
    LogInfo(std::format(
        "first HUD-less image tagged (frame {}): {}x{} format {} layout {}, view 0x{:X}.",
        id,
        hud_less->width,
        hud_less->height,
        static_cast<int>(hud_less->format),
        static_cast<int>(hud_less->layout),
        reinterpret_cast<std::uintptr_t>(hud_less->view)));
  }
}

void SetMarker(Marker marker, std::uint64_t id) {
  if (!InputsActive()) return;
  const sl::FrameToken* token = Token(id, "slGetNewFrameToken");
  if (token == nullptr) return;
  DWORD fault = 0u;
  const sl::Result result = GuardedMarker(g_frame_api.pcl_set_marker, ToPclMarker(marker), *token, &fault);
  (void)NoteResult(MarkerName(marker), id, result, fault);
}

// A gap frame (a present without a new frame, generation on; see kRideOutPresents): last frame's constants marked as a
// reset and null depth, motion vector and HUD-less tags for its id. False if any call failed (then generation is
// switched off as before). The present thread, under g_switch_mutex.
bool RideOutLocked(std::uint64_t id) {
  sl::Constants constants;
  {
    const std::lock_guard lock(g_last_constants_mutex);
    if (!g_last_constants_valid) return false;
    constants = g_last_constants;
  }
  constants.reset = sl::Boolean::eTrue;
  const sl::FrameToken* token = Token(id, "slGetNewFrameToken");
  if (token == nullptr) return false;
  const sl::ViewportHandle viewport(0u);
  DWORD fault = 0u;
  sl::Result result = GuardedSetConstants(g_frame_api.set_constants, constants, *token, viewport, &fault);
  if (!NoteResult("slSetConstants (gap frame)", id, result, fault)) return false;
  const sl::ResourceTag tags[3] = {
      sl::ResourceTag(nullptr, sl::kBufferTypeDepth, sl::ResourceLifecycle::eValidUntilPresent, nullptr),
      sl::ResourceTag(nullptr, sl::kBufferTypeMotionVectors, sl::ResourceLifecycle::eValidUntilPresent, nullptr),
      sl::ResourceTag(nullptr, sl::kBufferTypeHUDLessColor, sl::ResourceLifecycle::eValidUntilPresent, nullptr),
  };
  fault = 0u;
  result = GuardedSetTags(g_frame_api.set_tag_for_frame, *token, viewport, tags, 3u, nullptr, &fault);
  if (!NoteResult("slSetTagForFrame (gap frame)", id, result, fault)) return false;
  // The last fresh frame's picture area (Dec 6 2026), as for that frame.
  TagPictureArea(*token, id, g_picture_area.load(std::memory_order_acquire));
  return true;
}

// Ends a pause after problems (see kRetryFirstWaitSeconds) when its wait is over and video memory has room. The present
// thread, under g_switch_mutex, while generation is off.
void TryResumeLocked(Switch* state) {
  const bool stopped = g_generation_stopped.load(std::memory_order_acquire);
  const bool vk_memory = g_api_error.load(std::memory_order_acquire) == VK_ERROR_OUT_OF_DEVICE_MEMORY;
  if (!stopped && !vk_memory) return;
  const auto now = std::chrono::steady_clock::now();
  if (vk_memory && !state->vk_memory_paused) {
    state->vk_memory_paused = true;
    if (!stopped) state->paused_at = now;
  }
  if (now - state->paused_at < RetryWait(state->retries)) return;
  if (!fg_swapchain::VideoMemoryHasRoom()) return;
  ++state->retries;
  state->set_failures = 0u;
  state->status_failures = 0u;
  if (vk_memory) {
    std::int32_t expected = VK_ERROR_OUT_OF_DEVICE_MEMORY;
    (void)g_api_error.compare_exchange_strong(expected, 0, std::memory_order_acq_rel);
    state->vk_memory_paused = false;
  }
  g_generation_stopped.store(false, std::memory_order_release);
  LogWarning(std::format("trying frame generation again after problems (time {}); {}.", state->retries,
                         fg_swapchain::VideoMemoryText()));
}

bool WantsResetForNextFrame() {
  if (!InputsActive() || g_nv_on.load(std::memory_order_acquire)) return false;
  return g_nv_fresh_streak.load(std::memory_order_acquire) + 1u >= kOnAfterFreshPresents && OffReason() == nullptr;
}

void BeforePresent(
    std::uint64_t id, bool fresh, bool frame_reset, std::uint32_t render_width, std::uint32_t render_height) {
  if (!InputsActive()) {
    // Dec 10 2026 review: after a Streamline crash or 10 errors in a row (g_frame_failed) the per-frame calls stop,
    // but DLSS-G itself was left on, fed no new inputs, and GeneratingNow() stayed true (frame limit halved, grain
    // off). Switch it off once here, as the log line promises.
    if (g_frame_failed.load(std::memory_order_acquire) && g_nv_on.load(std::memory_order_acquire)
        && g_connected.load(std::memory_order_acquire)) {
      const std::lock_guard lock(g_switch_mutex);
      if (g_switch.on && !OffRetryWaitsLocked(g_switch)) {
        SetModeLocked(&g_switch, false, "Streamline's per-frame calls stopped after errors");
      }
    }
    return;
  }
  const std::lock_guard lock(g_switch_mutex);
  Switch& state = g_switch;
  if (render_width != 0u && render_height != 0u) {
    state.render_width = render_width;
    state.render_height = render_height;
  }
  state.fresh_streak = fresh ? state.fresh_streak + 1u : 0u;
  g_nv_fresh_streak.store(state.fresh_streak, std::memory_order_release);
  if (fresh) ++state.status_fresh;

  if (!state.on) TryResumeLocked(&state);  // Dec 8 2026
  const char* reason = OffReason();
  if (state.on) {
    // Test build: one faked shortage after TestMemoryShortage seconds on: off now, the next 3 tries refused.
    if (const std::uint32_t test_seconds = fg_swapchain::TestMemoryShortageSeconds();
        test_seconds != 0u && !state.test_done) {
      const auto now = std::chrono::steady_clock::now();
      if (state.test_on_since == std::chrono::steady_clock::time_point{}) {
        state.test_on_since = now;
      } else if (now - state.test_on_since >= std::chrono::seconds(test_seconds)) {
        state.test_done = true;
        state.test_refusals = kStatusFailuresBeforeStop;
        LogWarning("test: faking a video memory shortage (DLSS-G refuses to switch on 3 times).");
        state.on_run = 0u;
        state.ride_out_streak = 0u;
        SetModeLocked(&state, false, "test: faked video memory shortage");
        return;
      }
    }
    ++state.on_presents;
    ++state.status_on;
    if (state.since_ride_out < 1000u) ++state.since_ride_out;
    if (fresh && reason == nullptr) {
      ++state.on_run;
      state.ride_out_streak = 0u;
      // Multi frame generation (Dec 13 2026): the player changed the multiplier, or DLSS-G's maximum changed (MFG
      // Unlocker can raise it once DLSS-G has started): send the new count while generating.
      if (g_multiplier_changed.exchange(false, std::memory_order_acq_rel)) state.refused_frames = 0u;
      if (const std::uint32_t frames = GeneratedFramesWanted();
          frames != state.applied_frames && frames != state.refused_frames) {
        SetModeLocked(&state, true, "multiplier changed");
      }
      return;
    }
    // A short gap during play (Dec 3 2026; see kRideOutPresents): keep generation on.
    if (!fresh && reason == nullptr && !g_ride_out_disabled.load(std::memory_order_acquire)
        && state.on_run >= kRideOutAfterOnPresents && state.ride_out_streak < kRideOutPresents && RideOutLocked(id)) {
      ++state.ride_out_streak;
      ++state.rode_out;
      state.since_ride_out = 0u;
      return;
    }
    if (OffRetryWaitsLocked(state)) return;  // a refused "off": retried once a second
    const char* why = reason != nullptr ? reason : "no new frame (menu, pause or loading)";
    if (reason != nullptr && StatusBad()) {
      if (state.since_ride_out <= kRideOutStatusWindow) {
        // Right after a gap frame: DLSS-G did not take it. Gaps switch generation off again (as before Dec 3 2026);
        // this is not counted as one of the problems that stop it for the session.
        if (!g_ride_out_disabled.exchange(true, std::memory_order_acq_rel)) {
          LogWarning(std::format(
              "DLSS-G reported status 0x{:X} right after a present without a new frame that kept generation on; "
              "such gaps switch generation off again for this session.",
              g_last_status.load(std::memory_order_acquire)));
        }
      } else if (++state.status_failures >= kStatusFailuresBeforeStop
                 && !g_generation_stopped.exchange(true, std::memory_order_acq_rel)) {
        state.paused_at = std::chrono::steady_clock::now();
        LogError(std::format(
            "DLSS-G reported a problem 3 times (status 0x{:X}); frame generation pauses and tries again in {} s or "
            "later, once video memory is under budget; {}.",
            g_last_status.load(std::memory_order_acquire), RetryWait(state.retries).count(),
            fg_swapchain::VideoMemoryText()));
      }
    }
    state.on_run = 0u;
    state.ride_out_streak = 0u;
    LogInfo(std::format("frame {}: switching off.", id));
    SetModeLocked(&state, false, why);
    return;
  }
  if (reason != nullptr) {
    state.off_reason = reason;
    return;
  }
  if (!fresh) {
    state.off_reason = "no new frames (menu, pause or loading)";
    return;
  }
  if (state.fresh_streak < kOnAfterFreshPresents || !frame_reset) return;
  if (state.swapchain.image_count == 0u || state.render_width == 0u) {
    state.off_reason = "the swapchain or render size is not known yet";
    return;
  }
  LogInfo(std::format("frame {}: switching on after {} presents with new frames.", id, state.fresh_streak));
  state.on_run = 0u;
  state.ride_out_streak = 0u;
  SetModeLocked(&state, true, "gameplay");
}

void AfterPresent(std::uint64_t next_id, VkResult present_result) {
  if (!InputsActive()) return;
  g_present_thread.store(GetCurrentThreadId(), std::memory_order_relaxed);
  auto& summary = g_frame_summary;
  ++summary.presents;
  std::uint32_t shown_now = 0u;
  if (present_result < 0) {
    const std::lock_guard lock(g_switch_mutex);
    if (!g_switch.blocked) {
      g_switch.blocked = true;
      g_nv_blocked.store(true, std::memory_order_release);
      LogInfo(std::format(
          "present failed ({}); frame generation waits for a new swapchain.", static_cast<int>(present_result)));
    }
  }

  // DLSS-G's state: its status, and how many frames it put on screen.
  if (g_frame_api.dlssg_get_state != nullptr) {
    sl::DLSSGState state;
    DWORD fault = 0u;
    const sl::ViewportHandle viewport(0u);
    const sl::Result result = GuardedDLSSGGetState(g_frame_api.dlssg_get_state, viewport, &state, &fault);
    if (NoteResult("slDLSSGGetState", next_id, result, fault)) {
      summary.frames_shown += state.numFramesActuallyPresented;
      shown_now = state.numFramesActuallyPresented;
      // Multi frame generation (Dec 13 2026, mfg.inl): what DLSS-G allows now.
      if (const std::uint32_t most = state.numFramesToGenerateMax;
          g_max_generated.exchange(most, std::memory_order_acq_rel) != most) {
        g_multiplier_changed.store(true, std::memory_order_release);
        LogInfo(std::format(
            "DLSS-G allows up to {}x ({} generated frame(s) per rendered frame){}; the multiplier chosen is {}x.",
            most + 1u, most,
            g_mfg_unlocker_loaded.load(std::memory_order_acquire) ? ", with MFG Unlocker loaded" : "",
            std::clamp(g_wanted_multiplier.load(std::memory_order_acquire), 2u, kMaxMultiplier)));
      }
      const auto status = static_cast<std::uint32_t>(state.status);
      if (g_last_status.exchange(status, std::memory_order_relaxed) != status) {
        LogInfo(std::format(
            "DLSS-G status 0x{:X} ({}); smallest supported size {}, at most {} generated frame(s) per rendered "
            "frame, VSync support {}.",
            status,
            status == 0u ? "ok" : "not ok: 1 resolution too low, 2 Reflex not detected, 4 HDR format, 8 constants, "
                                  "16 back buffer index",
            state.minWidthOrHeight,
            state.numFramesToGenerateMax,
            state.bIsVsyncSupportAvailable == sl::Boolean::eTrue ? "yes" : "no"));
      }
    }
  }

  // The frame limit waits here in NVIDIA mode: before Reflex's sleep and the simulation-start
  // marker, so neither counts the wait as game time (frame_limiter.hpp). Off: returns at once.
  renodx::games::detroitbecomehuman::frame_limiter::BeforeReflexSleep(
      g_nv_on.load(std::memory_order_acquire));

  // Reflex: wait for the best moment to start the next frame, then its start.
  if (const sl::FrameToken* token = Token(next_id, "slGetNewFrameToken"); token != nullptr) {
    const auto start = std::chrono::steady_clock::now();
    DWORD fault = 0u;
    const sl::Result result = GuardedReflexSleep(g_frame_api.reflex_sleep, *token, &fault);
    const double slept_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    if (NoteResult("slReflexSleep", next_id, result, fault)) {
      ++summary.sleeps;
      summary.sleep_ms_total += slept_ms;
      summary.sleep_ms_max = std::max(summary.sleep_ms_max, slept_ms);
    }
  }
  SetMarker(Marker::kSimulationStart, next_id);

  const auto now = std::chrono::steady_clock::now();
  std::uint32_t switched_on = 0u;
  std::uint32_t switched_off = 0u;
  std::uint32_t on_presents = 0u;
  std::uint32_t rode_out = 0u;
  {
    const std::lock_guard lock(g_switch_mutex);
    Switch& state = g_switch;
    state.status_shown += shown_now;
    if (!state.status_started) {
      state.status_started = true;
      state.status_start = now;
    } else if (const double window = std::chrono::duration<double>(now - state.status_start).count(); window >= 1.0) {
      if (state.on || state.status_on != 0u) {
        SetStatus(std::format(
            "NVIDIA DLSS frame generation on ({}x): {:.0f} fps rendered, {:.0f} fps shown",
            state.applied_frames + 1u,
            state.status_fresh / window,
            state.status_shown / window));
      } else {
        SetStatus(std::format("NVIDIA DLSS frame generation off: {}", state.off_reason));
      }
      state.status_start = now;
      fg_swapchain::CheckVideoMemory();  // new peaks, over / under budget (Dec 7 2026)
      state.status_fresh = 0u;
      state.status_shown = 0u;
      state.status_on = 0u;
    }
    switched_on = state.switched_on;
    switched_off = state.switched_off;
    on_presents = state.on_presents;
    rode_out = state.rode_out;
  }

  if (!summary.started) {
    summary.started = true;
    summary.start = now;
    return;
  }
  const double seconds = std::chrono::duration<double>(now - summary.start).count();
  if (seconds < 10.0) return;
  LogInfo(std::format(
      "last {:.1f} s: {} presents, {} frames given inputs, Reflex sleep {:.2f} ms average / {:.2f} ms longest, "
      "{} frame(s) shown by DLSS-G, {} Streamline error(s); threads: inputs {}, present {}; generation on for {} "
      "present(s), switched on {} / off {} time(s), kept on through {} present(s) without a new frame{}; {}.",
      seconds,
      summary.presents,
      g_inputs_window.exchange(0u, std::memory_order_relaxed),
      summary.sleeps != 0u ? summary.sleep_ms_total / summary.sleeps : 0.0,
      summary.sleep_ms_max,
      summary.frames_shown,
      g_errors_window.exchange(0u, std::memory_order_relaxed),
      g_inputs_thread.load(std::memory_order_relaxed),
      g_present_thread.load(std::memory_order_relaxed),
      on_presents,
      switched_on,
      switched_off,
      rode_out,
      g_ride_out_disabled.load(std::memory_order_acquire) ? " (riding out gaps is off: DLSS-G refused one)" : "",
      fg_swapchain::VideoMemoryText()));
  {
    const std::lock_guard lock(g_switch_mutex);
    g_switch.on_presents = 0u;
    g_switch.switched_on = 0u;
    g_switch.switched_off = 0u;
    g_switch.rode_out = 0u;
  }
  summary = FrameSummary{};
  summary.started = true;
  summary.start = now;
}

void OnDeviceDestroyed() {
  if (!g_initialized.exchange(false, std::memory_order_acq_rel)) return;
  DWORD fault = 0u;
  const sl::Result result = GuardedShutdown(g_shutdown, &fault);
  LogInfo(std::format("Streamline shut down: {}{}", ResultName(result), FaultText(fault)));
}

std::string StatusText() {
  const std::lock_guard lock(g_status_mutex);
  return g_status;
}

bool GeneratingNow() {
  return g_nv_on.load(std::memory_order_acquire);
}

void SetWantedMultiplier(std::uint32_t multiplier) {
  multiplier = std::clamp(multiplier, 2u, kMaxMultiplier);
  if (g_wanted_multiplier.exchange(multiplier, std::memory_order_acq_rel) == multiplier) return;
  g_multiplier_changed.store(true, std::memory_order_release);
  const std::uint32_t most = g_max_generated.load(std::memory_order_acquire);
  LogInfo(std::format(
      "frame generation multiplier set to {}x{}.", multiplier,
      most != 0u && multiplier - 1u > most
          ? std::format(" (DLSS-G allows {}x on this GPU{}; it runs at {}x)", most + 1u,
                        g_mfg_unlocker_loaded.load(std::memory_order_acquire) ? "" : " without MFG Unlocker", most + 1u)
          : std::string()));
}

std::uint64_t VramReserveBytes() {
  if (!g_connected.load(std::memory_order_acquire) || g_nv_on.load(std::memory_order_acquire)) return 0u;
  return g_vram_estimate_bytes.load(std::memory_order_relaxed);
}

