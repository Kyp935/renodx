// Impl: contact shadows, lamp shadows, coloured bounce and RT shadow recording.
// Part of adapter_runtime.cpp: included at its original place inside it (rebuild Phase 2, Dec 11 2026: the code
// was moved unchanged, in the same order; not a standalone header).

  // The Black and White AO view's 5-second check (Dec 5 2026, test builds; contact_state.hpp g_bw_check).
  static void NoteBwViewCall() {
    const std::uint64_t now = ssgi::NowMs();
    const std::uint64_t last = contact::g_bw_last_call_ms.exchange(now, std::memory_order_relaxed);
    if (last != 0u && now >= last) {
      const auto gap = static_cast<std::uint32_t>(std::min<std::uint64_t>(now - last, 0xFFFFFFFFu));
      if (gap > contact::g_bw_check[10].load(std::memory_order_relaxed)) {
        contact::g_bw_check[10].store(gap, std::memory_order_relaxed);
      }
      if (gap > 50u) contact::g_bw_check[11].fetch_add(1u, std::memory_order_relaxed);
    }
    contact::g_bw_check[0].fetch_add(1u, std::memory_order_relaxed);
    const std::uint64_t window = contact::g_bw_window_ms.load(std::memory_order_relaxed);
    if (window == 0u || now < window) {
      contact::g_bw_window_ms.store(now, std::memory_order_relaxed);
      return;
    }
    if (now - window < 5000u) return;
    contact::g_bw_window_ms.store(now, std::memory_order_relaxed);
    std::array<std::uint32_t, 12u> c = {};
    for (std::size_t i = 0u; i < c.size(); ++i) c[i] = contact::g_bw_check[i].exchange(0u, std::memory_order_relaxed);
    char text[512];
    std::snprintf(text, sizeof(text),
                  "Detroit AO view check (%.1f s): contact pass calls %u; apply passes %u (no material info: %u); "
                  "skipped: off %u, waiting for camera %u, no sun %u, unavailable %u, waiting for upscaler %u, "
                  "other %u; longest gap between calls %u ms, gaps over 50 ms %u",
                  static_cast<double>(now - window) / 1000.0, c[0], c[8], c[9], c[1], c[2], c[3], c[5], c[6],
                  c[4] + c[7], c[10], c[11]);
    if (contact::g_log_hook != nullptr) contact::g_log_hook(text);
  }

  // Records the contact-shadow passes on the prepared colour: clear the mask,
  // Bend's shadow pass toward the sun, then darken (or a debug view).
  // Preconditions: bundle->color is in GENERAL, last written by compute.
  void RecordContactShadows(ScratchBundle* bundle, const AdapterPrepareInfo& prepare_info) const {
    const gpu_crash::Scope crash_mark(bundle->command_buffer, gpu_crash::Pass::kContact);
    using contact::Status;
    const auto set_status = [](Status status) {
      contact::g_status.store(static_cast<std::uint32_t>(status), std::memory_order_relaxed);
      bug_watch::NoteStatus(static_cast<std::uint32_t>(status));  // test build only (Dec 7 2026)
      if (status != Status::kActive && status != Status::kActiveNoSun) {
        if (contact::g_rt_ao_bw_view.load(std::memory_order_relaxed)) {
          const auto index = 1u + std::min<std::uint32_t>(static_cast<std::uint32_t>(status), 6u);
          contact::g_bw_check[index].fetch_add(1u, std::memory_order_relaxed);
        }
        contact::g_gpu_time_ms.store(0.f, std::memory_order_relaxed);
        contact::g_shadow_map_used.store(false, std::memory_order_relaxed);
      }
    };
    const bool bend_wanted = contact::g_enabled.load(std::memory_order_relaxed);
    // Dec 3 2026 (the author: "1 2 and 3"): Lamp Shadows (with the contact shadows), Micro-Shadows and Coloured AO Bounce
    // (Ambient Occlusion menu) run in the apply pass, also with the contact shadows off or without a sun. All Off by
    // default; all need Material Colors (the game's lighting split and material info).
    const bool lamps_wanted = bend_wanted && contact::g_lamps.load(std::memory_order_relaxed);
    const bool micro_wanted = contact::g_micro_shadows.load(std::memory_order_relaxed);
    const bool bounce_wanted = contact::g_ao_bounce.load(std::memory_order_relaxed);
    // RT AO's Black and White AO view (Dec 5 2026, contact_state.hpp): runs the apply pass like the extras.
    const bool ao_bw_view = contact::g_rt_ao_bw_view.load(std::memory_order_relaxed);
    const bool extras_wanted = lamps_wanted || micro_wanted || bounce_wanted || ao_bw_view;
    if (kTestLogs && ao_bw_view) NoteBwViewCall();
#ifdef DETROIT_RT_POC
    // RT sun shadows (Dec 2): the same passes with the mask traced in the RT scene; they run with the contact
    // shadows off too (RT effects stand alone; this is shared plumbing).
    const bool rt_wanted = rt_poc::ShadowsEnabled() && contact_rt_stats != VK_NULL_HANDLE && !contact_rt_failed;
#else
    constexpr bool rt_wanted = false;
#endif
    if (!bend_wanted && !rt_wanted && !extras_wanted) {
      set_status(Status::kOff);
      return;
    }
    if (bundle->contact.failed && ssgi::NowMs() - bundle->contact.failed_at_ms >= kResourceRetryMs) {
      bundle->contact.failed = false;  // retry (Dec 10 2026 review)
      bundle->contact.ready = false;
    }
    if (!contact_available || bundle->contact.failed) {
      set_status(Status::kUnavailable);
      return;
    }
    // The main camera's projection (shared with SSGI) and the sun, both from
    // the layer's S_PASS capture.
    const auto camera_tick = ssgi::g_camera_tick_ms.load(std::memory_order_relaxed);
    const auto now = ssgi::NowMs();
    float tan_x = ssgi::g_tan_half_fov_x.load(std::memory_order_relaxed);
    float tan_y = ssgi::g_tan_half_fov_y.load(std::memory_order_relaxed);
    float near_plane = ssgi::g_near.load(std::memory_order_relaxed);
    float depth_c = ssgi::g_depth_c.load(std::memory_order_relaxed);
    // The frame's own camera when the layer matched one (Dec 2 2026 code review, all builds since the merge): the last
    // "main camera" capture is sometimes another view of the same size (logged: fov 27.87 / 24.37 / 27.87 deg within
    // 115 ms).
    const auto& frame_camera = contact::t_frame_camera;
    const bool frame_projection = frame_camera.valid && frame_camera.projection[0] > 0.f
                                  && frame_camera.projection[5] > 0.f && frame_camera.projection[14] > 0.f
                                  && frame_camera.projection[10] > 0.f && std::isfinite(frame_camera.projection[0])
                                  && std::isfinite(frame_camera.projection[5]);
    if (frame_projection) {
      tan_x = 1.f / frame_camera.projection[0];
      tan_y = 1.f / frame_camera.projection[5];
      near_plane = frame_camera.projection[14];
      depth_c = frame_camera.projection[10];
    }
    contact::Sun sun = {};
    // Slow frames (Dec 7 2026, contact_state.hpp CopySun): a capture since the previous pass is this frame's.
    const auto prev_pass_ms = contact::g_prev_pass_ms.exchange(now, std::memory_order_acq_rel);
    const bool camera_this_frame = prev_pass_ms != 0u && camera_tick >= prev_pass_ms && now >= camera_tick
                                   && now - camera_tick <= contact::kSunFrameMaxMs;
    if (camera_tick == 0u || now < camera_tick
        || (!camera_this_frame && now - camera_tick > ssgi::kCameraMaxAgeMs)
        || !(tan_x > 0.f) || !(tan_y > 0.f) || !(near_plane > 0.f) || !(depth_c > 0.f)
        || !std::isfinite(tan_x) || !std::isfinite(tan_y) || !contact::CopySun(&sun, now, prev_pass_ms)) {
      set_status(Status::kWaitingForCamera);
      return;
    }
    // Without a sun (indoors, night) the extras still run (Dec 3 2026); the sun's own passes do not.
    const bool sun_on = sun.active;
    if (!sun_on) {
#ifdef DETROIT_RT_POC
      if (rt_wanted) rt_poc::NoteShadowFrame(nullptr, false, false, false);
#endif
      if (!extras_wanted) {
        set_status(Status::kNoSun);
        return;
      }
    }
    // Which sun constants fit this frame (Dec 2 2026; release test at 17:31: the Sun Visibility view flickered). The
    // shadow cascades are fitted to the camera every frame, so only this frame's own S_PASS matrices match the shadow
    // map the game drew this frame. camera_state:
    //   4 this frame's own sun, from the camera snapshot matched by its jitter (the normal case; image views and
    //     layouts stay the last published capture's: the snapshots have none);
    //   1 the last capture was this frame's camera; 2 an older frame of it (moved into this frame: the cascades may be
    //     off by their snapping); 3 another view (another field of view or direction: its cascades fit another
    //     frustum, so the last capture of this frame's camera is used again, moved, when there is one);
    //   0 no frame camera (the last capture as it is).
    // (Until the merge the last capture was always used as it is; after it, moved into the frame camera but without
    // the field-of-view check.)
    int camera_state = 0;
    {
      static contact::Sun last_main = {};  // the last capture of the frame's own camera (one device, one recorder)
      static bool last_main_valid = false;
      if (frame_projection && frame_camera.sun.active) {
        contact::Sun own = frame_camera.sun;
        for (int i = 0; i < 2; ++i) {
          own.shadow_views[i] = sun.shadow_views[i];
          own.shadow_layouts[i] = sun.shadow_layouts[i];
        }
        own.shadow_generation = sun.shadow_generation;  // Dec 3 2026 review (item 7): it goes with the views
        sun = own;
        camera_state = 4;
      } else if (frame_projection && sun.capture_view_known) {
        float largest = 0.f;
        for (int i = 0; i < 16; ++i) largest = std::max(largest, std::abs(sun.capture_view[i] - frame_camera.view[i]));
        float turn = 0.f;  // the largest difference of the rotation part
        for (int column = 0; column < 3; ++column) {
          for (int row = 0; row < 3; ++row) {
            turn = std::max(turn, std::abs(sun.capture_view[column * 4 + row] - frame_camera.view[column * 4 + row]));
          }
        }
        const float p00 = sun.capture_projection[0];
        const float p11 = sun.capture_projection[1];
        const bool same_projection = p00 > 0.f && p11 > 0.f
                                     && std::abs(p00 - frame_camera.projection[0]) <= 0.005f * frame_camera.projection[0]
                                     && std::abs(p11 - frame_camera.projection[5]) <= 0.005f * frame_camera.projection[5];
        if (!same_projection || turn >= 0.05f) {
          camera_state = 3;
          contact::Sun again = last_main;
          if (last_main_valid && contact::FrameCameraSun(&again, frame_camera)) {
            for (int i = 0; i < 2; ++i) {
              again.shadow_views[i] = sun.shadow_views[i];
              again.shadow_layouts[i] = sun.shadow_layouts[i];
            }
            again.shadow_generation = sun.shadow_generation;  // Dec 3 2026 review (item 7): it goes with the views
            sun = again;
          } else {
            (void)contact::FrameCameraSun(&sun, frame_camera);
          }
        } else {
          last_main = sun;
          last_main_valid = true;
          if (contact::FrameCameraSun(&sun, frame_camera)) camera_state = largest <= 1e-4f ? 1 : 2;
        }
      }
    }
    {
      // The 10-second check line (all builds): where the sun came from, the game's shadow map, and how the sun turned.
      struct Check {
        std::uint64_t start_ms = 0u;
        std::uint32_t frames = 0u, turns = 0u, outliers = 0u, map_usable = 0u;
        std::uint32_t map_destroyed = 0u;  // Dec 3 2026 review (item 7): held views the game had destroyed since
        std::array<std::uint32_t, 5> states = {};
        float turn_max = 0.f, outlier_max = 0.f;
        std::array<float, 3> prev1 = {}, prev2 = {};
        std::uint32_t have = 0u;
      };
      static Check check;
      const auto angle = [](const float* a, const float* b) {
        const float d = std::clamp(a[0] * b[0] + a[1] * b[1] + a[2] * b[2], -1.f, 1.f);
        return std::acos(d) * 57.2957795f;
      };
      if (check.start_ms == 0u) check.start_ms = now;
      if (sun_on) {  // (Dec 3 2026: the extras also run without a sun)
        ++check.frames;
        ++check.states[static_cast<std::size_t>(std::clamp(camera_state, 0, 4))];
        if (sun.shadow_constants && sun.shadow_views[0] != 0u) {
          if (contact::ShadowMapsCurrent(sun)) {
            ++check.map_usable;
          } else {
            ++check.map_destroyed;
          }
        }
        if (check.have >= 1u) {
          const float step = angle(sun.direction, check.prev1.data());
          if (step > 2.f) {
            ++check.turns;
            check.turn_max = std::max(check.turn_max, step);
          }
          if (check.have >= 2u) {
            const float away = angle(check.prev1.data(), check.prev2.data());
            if (away > 2.f && angle(sun.direction, check.prev2.data()) < 0.5f * away) {
              ++check.outliers;
              check.outlier_max = std::max(check.outlier_max, away);
            }
          }
        }
        check.prev2 = check.prev1;
        check.prev1 = {sun.direction[0], sun.direction[1], sun.direction[2]};
        check.have = std::min(check.have + 1u, 2u);
      }
      if (now >= check.start_ms + 10000u) {
        if (contact::g_log_hook != nullptr && check.frames != 0u) {
          const std::string text = std::format(
              "Detroit contact check ({} frames): sun from this frame's snapshot {}, the last capture: same camera {}, "
              "an older frame {}, another view {} (the last of this camera reused when known), no frame camera {}; "
              "game shadow map usable {} (dropped: destroyed by the game {}); sun turned over 2 deg {} times (largest "
              "{:.1f}), one-frame outliers {} (largest {:.1f}); same-frame keep (removed Dec 12) "
              "{}, frames that held last frame's shadows for want of the map {}; sun moved under 3 deg on {} frames "
              "(world space, largest {:.2f} deg; not smoothed since Dec 12); the sun's zone entry: this frame's {}, kept from up to 250 ms "
              "ago {}, none {}; frames whose game light list was held back (the game switching or destroying its light "
              "buffers or shadow maps) {}",
              check.frames, check.states[4], check.states[1], check.states[2], check.states[3], check.states[0],
              check.map_usable, check.map_destroyed, check.turns, check.turn_max, check.outliers, check.outlier_max,
              contact::g_maps_kept.exchange(0u, std::memory_order_relaxed),
              contact::g_map_hold_frames.exchange(0u, std::memory_order_relaxed),
              contact::g_sun_steadied.exchange(0u, std::memory_order_relaxed),
              static_cast<float>(contact::g_sun_steadied_max_mdeg.exchange(0u, std::memory_order_relaxed)) / 1000.f,
              contact::g_light0_fresh.exchange(0u, std::memory_order_relaxed),
              contact::g_light0_kept.exchange(0u, std::memory_order_relaxed),
              contact::g_light0_none.exchange(0u, std::memory_order_relaxed),
              contact::g_light_list_unsettled.exchange(0u, std::memory_order_relaxed));
          contact::g_log_hook(text.c_str());
        }
        const auto keep1 = check.prev1;
        const auto keep2 = check.prev2;
        const auto keep_have = check.have;
        check = {};
        check.start_ms = now;
        check.prev1 = keep1;
        check.prev2 = keep2;
        check.have = keep_have;
      }
    }
    // The sun in world space (Dec 5 2026, review Fix 20): through the camera whose view space it is in (the frame
    // camera after FrameCameraSun, states 1-4; the capture's own camera as it is, state 0). All builds since Dec 10
    // 2026 (the steady sun below came from the RT build).
    const float* sun_basis = nullptr;
    if (camera_state != 0 && frame_camera.valid) {
      sun_basis = frame_camera.view;
    } else if (camera_state == 0 && sun.capture_view_known) {
      sun_basis = sun.capture_view;
    }
    float sun_world[3] = {0.f, 0.f, 0.f};
    if (sun_basis != nullptr) {
      for (int c = 0; c < 3; ++c) {
        sun_world[c] = sun_basis[c * 4 + 0] * sun.direction[0] + sun_basis[c * 4 + 1] * sun.direction[1]
                       + sun_basis[c * 4 + 2] * sun.direction[2];
      }
    }
#ifdef DETROIT_RT_POC
    // Sun direction check (research builds, Dec 2 ~3:10 pm; the author: black, then white flicker with RT sun shadows):
    // counts the frames whose sun turned from the frame before and the one-frame outliers. Without a frame camera a
    // jump holds this frame (the flicker filter keeps last frame's shadows; normal_info.z negative below).
    const bool sun_hold = rt_wanted && sun_on
                          && rt_poc::NoteSunDirection(sun.direction, camera_state,
                                                      sun_basis != nullptr ? sun_world : nullptr);
#endif
    // Steady sun (Dec 7 2026) removed Dec 12 2026 (band-aid item 17, notes\Workflow\Band-aids.md): it followed small
    // world-space changes of the sun (under 3 deg) at 5 % a frame, for a suspected wobble (a camera a frame off,
    // rounding). Since the sun comes from each frame's own camera snapshot (99.5 % of frames in the saved logs), the
    // largest such change in 513,337 logged frames was 0.03 deg: there is no wobble to steady, only a lag on real slow
    // changes. The sun is used as the game gives it; small changes are still measured for the contact check line.
    if (sun_on && sun_basis != nullptr) {
      static float last_world[3] = {0.f, 0.f, 0.f};
      static bool have_last = false;
      const float length = std::sqrt(sun_world[0] * sun_world[0] + sun_world[1] * sun_world[1]
                                     + sun_world[2] * sun_world[2]);
      if (std::isfinite(length) && length > 1e-6f) {
        const float world[3] = {sun_world[0] / length, sun_world[1] / length, sun_world[2] / length};
        if (have_last) {
          const float d = std::clamp(world[0] * last_world[0] + world[1] * last_world[1] + world[2] * last_world[2],
                                     -1.f, 1.f);
          const float degrees = std::acos(d) * 57.2957795f;
          if (degrees > 0.f && degrees < 3.f) {
            contact::g_sun_steadied.fetch_add(1u, std::memory_order_relaxed);
            const auto milli = static_cast<std::uint32_t>(degrees * 1000.f);
            auto seen = contact::g_sun_steadied_max_mdeg.load(std::memory_order_relaxed);
            while (milli > seen
                   && !contact::g_sun_steadied_max_mdeg.compare_exchange_weak(seen, milli, std::memory_order_relaxed)) {
            }
          }
        }
        for (int c = 0; c < 3; ++c) last_world[c] = world[c];
        have_last = true;
      }
    }

    const VkExtent2D extent = {prepare_info.render_width, prepare_info.render_height};
    auto& resources = bundle->contact;
    if (!resources.ready || resources.extent.width != extent.width
        || resources.extent.height != extent.height) {
      DestroyContactResources(&resources);
      if (const AdapterResult created = CreateContactResources(bundle, extent); !created.Succeeded()) {
        LogResourceFailure("contact pass", created.vk_result, extent);
        DestroyContactResources(&resources);
        resources.failed = true;
        resources.failed_at_ms = ssgi::NowMs();
        set_status(Status::kUnavailable);
        return;
      }
    }
    // RT sun shadows: the last finished RT scene (its view step is written when the game submits this command
    // buffer) and the trace pipeline; else Bend's pass when the contact shadows are on.
    bool use_rt = false;
    VkDescriptorSet rt_scene_set = VK_NULL_HANDLE;
#ifdef DETROIT_RT_POC
    bool rt_scene_ok = false;
    if (rt_wanted && sun_on) {
      rt_poc::AoSceneInfo scene_info;
      rt_scene_ok = rt_poc::TakeSceneForPass(
          prepare_info.command_buffer, static_cast<std::byte*>(resources.constants_mapped) + kContactRtFrameOffset,
          &scene_info);
      if (rt_scene_ok && scene_info.set != VK_NULL_HANDLE && EnsureContactRtPipeline(scene_info.set_layout)) {
        use_rt = true;
        rt_scene_set = scene_info.set;
      }
    }
    // The counters the GPU added since the last frame read (the frames before this one).
    const auto note_rt_frame = [&]() {
      if (!rt_wanted) return;
      std::array<std::uint32_t, rt_poc::kShadowStatWords> deltas = {};
      if (contact_rt_stats_mapped != nullptr) {
        for (std::size_t i = 0u; i < deltas.size(); ++i) {
          const std::uint32_t value = contact_rt_stats_mapped[i];
          deltas[i] = value - contact_rt_stats_last[i];
          contact_rt_stats_last[i] = value;
        }
      }
      // Without a sun this frame was counted already (the no-sun note above; until Dec 4 2026 it was counted a
      // second time here as "without a finished scene"): only the counters are taken.
      if (sun_on) rt_poc::NoteShadowFrame(deltas.data(), true, true, rt_scene_ok);
      if (sun_on && rt_scene_ok) bug_watch::NoteRtShare(deltas[8], deltas[9]);  // test build only (Dec 7 2026)
    };
#else
    const auto note_rt_frame = []() {};
#endif
    VkPipeline shadow_pipeline = VK_NULL_HANDLE;
    // RT shadows wanted, but no finished scene this frame (a scene change or a world restart): with the flicker filter
    // on, the history and apply passes still run in "hold" (last frame's shadows, moved with the motion vectors) and
    // no mask is traced. Until the Dec 2 2026 code review the pass stopped here, so RT shadows blinked off (white).
    bool no_scene_hold = false;
    bool bend_run = false;  // Bend's pass traces the sun's mask this frame (Dec 3 2026: named; the extras run without)
    // RT sun shadows wanted but no finished scene this frame, with the flicker filter on (Dec 7 2026, bug watch: with
    // the contact shadows also on, these frames switched to Bend's pass for 1-3 frames and back, 18 times in 43 min):
    // hold last frame's RT shadows instead, as with the contact shadows off.
#ifdef DETROIT_RT_POC
    const bool rt_hold_wanted = rt_wanted && sun_on && rt_poc::ShadowFilterEnabled();
#else
    constexpr bool rt_hold_wanted = false;
#endif
    if (!use_rt) {
      if (!bend_wanted || !sun_on || rt_hold_wanted) {
#ifdef DETROIT_RT_POC
        no_scene_hold = rt_hold_wanted;
#endif
        if (!no_scene_hold && !extras_wanted) {
          note_rt_frame();
          set_status(Status::kActive);  // RT shadows wanted, no finished scene yet: nothing this frame
          return;
        }
      } else {
        shadow_pipeline = EnsureContactShadowPipeline(contact::g_length.load(std::memory_order_relaxed));
        if (shadow_pipeline == VK_NULL_HANDLE) {
          set_status(Status::kUnavailable);
          return;
        }
        bend_run = true;
      }
    }

    // The sun's screen position: Detroit's projection times (direction, 0) in
    // the game's view space (the camera looks down -z): x' = x / tan_x,
    // y' = y / tan_y, z' = depth_c * z, w' = -z.
    // Detroit's images are stored bottom-up (row 0 = the bottom of the view;
    // only the final image is flipped for display), while Bend's formula maps
    // clip y up to row 0, so y' is negated. With y' as is, the light landed
    // mirrored below the horizon and all ground read as shadowed (seen in game
    // and reproduced in a CPU simulation of the shader).
    const float* to_sun = sun.direction;
    contact::DispatchList list = {};
    contact::FoldedDispatch folded = {};
    if (sun_on) {
      const float light_projection[4] = {to_sun[0] / tan_x, -to_sun[1] / tan_y,
                                         depth_c * to_sun[2], -to_sun[2]};
      const int viewport[2] = {static_cast<int>(extent.width), static_cast<int>(extent.height)};
      const int min_bounds[2] = {0, 0};
      list = contact::BuildDispatchList(light_projection, viewport, min_bounds, viewport);
      folded = contact::FoldDispatchList(list);
    }
    if (bend_run && (folded.count == 0 || folded.total_groups == 0u)) bend_run = false;
    if (!use_rt && !no_scene_hold && !bend_run && !extras_wanted) {
      set_status(Status::kActive);  // nothing on screen can be shadowed
      return;
    }

    // Debug views: 1 Shadow Mask, 2 Darkening, 3 Edge Mask, 4 Wave Index,
    // 5 Sun Visibility. Edge Mask and Wave Index are written into the mask by
    // Bend's shader. Apply views: 0 normal, 1 mask, 2 darkening, 3 sun visibility.
    int debug_view = std::clamp(contact::g_debug_view.load(std::memory_order_relaxed), 0,
                                contact::kDebugViewCount - 1);
#ifdef DETROIT_RT_POC
    // RT sun shadows use their own view (RT settings window, Dec 2 pm): 1 mask, 2 darkening, 3 sun visibility.
    if (use_rt || no_scene_hold) {
      const int rt_view = rt_poc::ShadowView();
      debug_view = rt_view == 1 ? 1 : (rt_view == 2 ? 2 : (rt_view == 3 ? 5 : 0));
    }
#endif
    // Contact shadows off (only Coloured Bounce runs): their Debug View is hidden in the menu, so a view left selected
    // there must not show (Dec 3 2026 review).
    if (!bend_wanted && !use_rt && !no_scene_hold) debug_view = 0;
    const std::int32_t shadow_debug = debug_view == 3 ? 1 : (debug_view == 4 ? 3 : 0);
    // (Dec 3 2026: 6 Lamp Shadows -> apply view 4, 7 AO Bounce / Micro-Shadows -> 5, 8 Glass Layer -> 6.)
    const float apply_view = ao_bw_view        ? 7.f  // Black and White AO (Dec 5 2026)
                             : debug_view == 2 ? 2.f
                             : debug_view == 5 ? 3.f
                             : debug_view == 6 ? 4.f
                             : debug_view == 7 ? 5.f
                             : debug_view == 8 ? 6.f
                             : debug_view != 0 ? 1.f
                                               : 0.f;

    // The game's sun shadow maps, when the layer found them for this view and
    // they are in a layout a shader may read (the one the game samples them in).
    const auto readable_layout = [](std::uint32_t layout) {
      switch (static_cast<VkImageLayout>(layout)) {
        case VK_IMAGE_LAYOUT_GENERAL:
        case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL:
        case VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL:
        case VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL:
        case VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL:
        case VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL:
          return true;
        default:
          return false;
      }
    };
    // And only while neither view nor its image was destroyed by the game since the layer looked the views up (Dec 3
    // 2026 review, item 7; contact::ShadowMapsCurrent, bumped by the layer's shadow-map guard): a destroyed one would
    // read freed memory on the GPU (a fault, the same kind as the Eden Club crash). Checked once here, at record time;
    // the frame then has no shadow map (the stand-in view below, no sun darkening this frame), as when none was found,
    // until the next capture publishes the game's new views (usually the next frame).
    const bool maps_current = contact::ShadowMapsCurrent(sun);
    // And only while the game is not switching its shadow maps (Dec 10 2026, the 23:29 crash; contact_state.hpp
    // ShadowViewsSettled): the guard above cannot help a pass already recorded with the old view, which the game may
    // destroy while that pass is still on the GPU. Read here, at record time, after the views were picked.
    // The frame rule (items 15, 20, Dec 12 2026): CopySun gave views captured this frame or the last, which the game's
    // destroy rule keeps alive through this pass; no time window then. Without a frame number: the 250 ms window.
    std::uint32_t frame_now = 0u;
    const bool frame_rule = contact::FrameNow(&frame_now);
    const bool maps_settled = frame_rule || contact::ShadowViewsSettled(now);
    const bool use_cascades = maps_current && maps_settled && sun.shadow_constants && sun.shadow_views[0] != 0u
                              && readable_layout(sun.shadow_layouts[0]);
    const bool use_static = use_cascades && sun.static_enabled && sun.shadow_views[1] != 0u
                            && readable_layout(sun.shadow_layouts[1]);
    contact::g_shadow_map_used.store(use_cascades, std::memory_order_relaxed);
    // Dec 7 2026 (the author: RT sun shadows flickered; the Sun Visibility view flickered over the whole screen): a frame
    // with the sun but without the game's shadow map has no sun share in the apply pass, so all sun darkening vanished
    // for that frame. With the Flicker Filter on, such a frame now holds last frame's darkening (moved with the motion
    // vectors), at most kMapHoldFrames in a row (longer: the game really dropped its sun shadows).
    constexpr std::uint32_t kMapHoldFrames = 6u;
    static std::uint32_t map_missing_run = 0u;
    const bool map_missing = sun_on && !use_cascades;
    map_missing_run = map_missing ? map_missing_run + 1u : 0u;
    const bool map_hold = map_missing && map_missing_run <= kMapHoldFrames;
    if (map_hold) contact::g_map_hold_frames.fetch_add(1u, std::memory_order_relaxed);
#ifdef DETROIT_RT_POC
    {
      // Shadow-map check (Dec 2 pm; the author's park picture: "a big shadow popped in for a second on the ground"):
      // frames where the game's sun shadow map was not usable here, and why; and how often its view changed. Without
      // it the apply pass used to treat the sun as reaching everywhere (now: no darkening that frame).
      static std::atomic<std::uint32_t> frames{0u}, used{0u}, no_constants{0u}, no_view{0u}, unreadable{0u},
          view_changes{0u}, static_used{0u}, destroyed{0u}, switching{0u};
      static std::atomic<std::uint64_t> last_view{0u};
      static std::atomic<std::uint32_t> last_unreadable_layout{0u};
      static std::atomic<std::uint64_t> last_log_ms{0u};
      frames.fetch_add(1u, std::memory_order_relaxed);
      if (use_cascades) used.fetch_add(1u, std::memory_order_relaxed);
      if (use_static) static_used.fetch_add(1u, std::memory_order_relaxed);
      if (!sun.shadow_constants) {
        no_constants.fetch_add(1u, std::memory_order_relaxed);
      } else if (sun.shadow_views[0] == 0u) {
        no_view.fetch_add(1u, std::memory_order_relaxed);
      } else if (!maps_current) {
        destroyed.fetch_add(1u, std::memory_order_relaxed);  // Dec 3 2026 review (item 7)
      } else if (!maps_settled) {
        switching.fetch_add(1u, std::memory_order_relaxed);  // Dec 10 2026: the game switching its shadow maps
      } else if (!readable_layout(sun.shadow_layouts[0])) {
        unreadable.fetch_add(1u, std::memory_order_relaxed);
        last_unreadable_layout.store(sun.shadow_layouts[0], std::memory_order_relaxed);
      }
      if (sun.shadow_views[0] != 0u && last_view.exchange(sun.shadow_views[0], std::memory_order_relaxed)
                                           != sun.shadow_views[0]) {
        view_changes.fetch_add(1u, std::memory_order_relaxed);
      }
      const auto log_now = ssgi::NowMs();
      const auto last = last_log_ms.load(std::memory_order_relaxed);
      if (last == 0u) {
        last_log_ms.store(log_now, std::memory_order_relaxed);
      } else if (log_now - last >= 5000u) {
        last_log_ms.store(log_now, std::memory_order_relaxed);
        // The counters reset every 5 s in every build; the line is test build only (Dec 3 2026).
        const std::string text =
            std::format("shadow map check: {} frames; the game's sun shadow map usable on {} (static map {}); "
                        "not usable: no constants {}, no view {}, destroyed by the game since it was found {}, the "
                        "game switching maps {}, in an unreadable layout {} (last {}); its view changed {} times",
                        frames.exchange(0u), used.exchange(0u), static_used.exchange(0u), no_constants.exchange(0u),
                        no_view.exchange(0u), destroyed.exchange(0u), switching.exchange(0u), unreadable.exchange(0u),
                        last_unreadable_layout.load(), view_changes.exchange(0u));
        if constexpr (renodx::games::detroitbecomehuman::kTestLogs) rt_poc::LogText(text);
      }
    }
#endif

    // Game normals captured at this frame's SSR pass (only while Replace Game
    // SSR runs); the depth-rebuilt normals are used otherwise.
    VkImageView game_normals_view = VK_NULL_HANDLE;
    {
      const auto normal_tick = sssr::g_normal_tick_ms.load(std::memory_order_acquire);
      const auto normal_view = sssr::g_normal_view.load(std::memory_order_relaxed);
      if (normal_view != 0u && normal_tick != 0u && now >= normal_tick
          && now - normal_tick <= sssr::GapLimitMs(ssgi::kHistoryMaxGapMs)) {
        game_normals_view = reinterpret_cast<VkImageView>(normal_view);
      }
    }
    const float width = static_cast<float>(extent.width);
    const int split_percent =
        std::clamp(ssgi::g_split_percent.load(std::memory_order_relaxed), 0, 95);
    const float split_pixels =
        split_percent > 0 ? std::floor(width * static_cast<float>(split_percent) * 0.01f) : 0.f;

    // Strength: RT sun shadows use their own (RT settings window, Dec 2 pm); contact shadows the menu's.
    float shadow_strength =
        bend_wanted ? std::clamp(contact::g_strength.load(std::memory_order_relaxed), 0.f, 1.f) : 1.f;
    // Shadow flicker filter (Dec 2 pm; detroit_contact_history): the mask's history over frames, and how fast the
    // darkening may change. RT sun shadows: the RT window's Flicker Filter (research builds). Bend's contact shadows:
    // the Contact Shadows menu's Flicker Filter (all builds since the Dec 2 2026 merge; Off by default).
    bool filter_wanted = contact::g_filter.load(std::memory_order_relaxed);
    float fade_limit = contact::kFilterFadeLimit;
    bool filter = false;
    bool filter_history_valid = false;
    // The history images always exist, in every build: the apply shader declares binding 11 (it writes the darkening
    // it used while the filter runs), so that descriptor must always be valid. Until the Dec 2 2026 code review they
    // were made in research builds only, so a release built from this tree would have run with binding 11 empty.
    // Dec 10 2026 review: retired history images (contact history replaced at a resize) were only freed by the GI pass,
    // so with GI off they stayed until GI was switched on. Count and free here too while GI is off (counting twice
    // a frame only frees sooner in real frames: 60 instead of 120, still far past any frame in flight).
    // Dec 10 2026 (base review item 6): with GI off its shared working images are retired too (freed 120 frames
    // later); the bundles' copies of their handles are rebuilt from a new set when GI comes back (generation).
    if (!ssgi::g_enabled.load(std::memory_order_relaxed) && ssgi_scratch.generation != 0u) RetireSsgiScratch();
    if (!ssgi::g_enabled.load(std::memory_order_relaxed)
        && (!ssgi_retired_images.empty() || !ssgi_retired_scratch.empty())) {
      ++ssgi_frame_counter;
      ReleaseRetiredSsgiImages();
    }
    const bool history_ready = EnsureContactHistory(extent);
    if (!history_ready) {
      set_status(Status::kUnavailable);
      return;
    }
#ifdef DETROIT_RT_POC
    if (use_rt || no_scene_hold) {
      shadow_strength = rt_poc::ShadowStrength();
      filter_wanted = rt_poc::ShadowFilterEnabled();
      fade_limit = rt_poc::ShadowFadeLimit();
    }
#endif
    filter = filter_wanted && contact_history_pipeline != VK_NULL_HANDLE
             && prepare_info.motion_vectors.image_view != 0u && debug_view != 3 && debug_view != 4
             && (bend_run || use_rt || no_scene_hold);  // (Dec 3 2026: no sun mask this frame, nothing to filter)
    if (filter) {
      const auto filter_now = ssgi::NowMs();
      filter_history_valid = contact_history.valid
                             && contact_history.initialized[contact_history.write_index ^ 1u]
                             && !prepare_info.history_reset && filter_now >= contact_history.last_tick_ms
                             && filter_now - contact_history.last_tick_ms <= sssr::GapLimitMs(ssgi::kHistoryMaxGapMs);
    }
    // The game's lighting split (Material Colors; Dec 2 2026 evening): with it the apply pass removes exactly the
    // game's own direct light where the mask says the sun is blocked.
    VkImageView lighting_view = VK_NULL_HANDLE;
    VkImageView info_view = VK_NULL_HANDLE;  // item 5: the game's material info (flags, scene zone)
    VkImageView albedo_view = VK_NULL_HANDLE;  // Dec 3 2026: Coloured AO Bounce
    {
      albedo_probe::FrameAlbedo extras;
      if (GbufferExtras(prepare_info.command_buffer, extent, &extras)) {
        lighting_view = extras.lighting_view;
        info_view = extras.info_view;
        albedo_view = extras.view;
      }
    }
    // Item 5 (Dec 2 2026 evening): pixels in scene zones the sun does not light get no sun contact shadow. Needs the
    // material info and the sun's light-array entry (light 0 of this frame's S_PASS set; read on the GPU).
    // (Dec 3 2026 review: and the game has not destroyed one of its light buffers since this sun was read.)
    // Dec 8 2026 (the author: the Sun Visibility view flashed every shadow dark green while the camera moved): some frames'
    // captures miss the sun's entry, so the zone check (and its green tint) came and went. A frame without it keeps the
    // last one for up to 250 ms, as the light list below does, while the game has destroyed none of its light buffers.
    std::uint64_t light0_buffer = 0u;
    std::uint64_t light0_offset = 0u;
    {
      static std::uint64_t last_buffer = 0u;
      static std::uint64_t last_offset = 0u;
      static std::uint32_t last_generation = 0u;
      static std::uint64_t last_ms = 0u;
      static std::uint32_t last_frame = 0u;  // the frame rule (item 18): the capture frame of the kept entry
      static bool last_frame_known = false;
      const std::uint64_t light0_now = ssgi::NowMs();
      // Dec 10 2026 (the 23:54 crash; contact_state.hpp LightListSettled): none while the game switches or destroys
      // its light buffers (this entry is in one of its light arrays). With the frame rule (items 18, 20): the sun's
      // capture is this frame's or the last, so its entry's buffer lives through this pass.
      const bool lights_settled = frame_rule || contact::LightListSettled(now);
      if (!lights_settled) {
        contact::g_light0_none.fetch_add(1u, std::memory_order_relaxed);
      } else if (sun.light0_known && sun.light0_buffer != 0u && contact::LightBuffersCurrent(sun)) {
        light0_buffer = sun.light0_buffer;
        light0_offset = sun.light0_offset;
        last_buffer = light0_buffer;
        last_offset = light0_offset;
        last_generation = sun.lights_generation;
        last_ms = light0_now;
        last_frame = sun.capture_frame;
        last_frame_known = sun.frame_known;
        contact::g_light0_fresh.fetch_add(1u, std::memory_order_relaxed);
      } else if (last_buffer != 0u
                 && (frame_rule ? contact::SeenThisOrLastFrame(last_frame_known, last_frame, frame_now)
                                : (light0_now >= last_ms && light0_now - last_ms <= 250u))
                 && last_generation == contact::g_light_buffers_generation.load(std::memory_order_acquire)) {
        light0_buffer = last_buffer;
        light0_offset = last_offset;
        contact::g_light0_kept.fetch_add(1u, std::memory_order_relaxed);
      } else {
        contact::g_light0_none.fetch_add(1u, std::memory_order_relaxed);
      }
    }
    const bool sun_zones = info_view != VK_NULL_HANDLE && lighting_view != VK_NULL_HANDLE && light0_buffer != 0u;
    // Dec 3 2026: the extras. All need the game's lighting split and material info (Material Colors); the bounce also
    // our albedo copy; Lamp Shadows and Micro-Shadows the game's light list of THIS frame's own S_PASS (the matched
    // camera snapshot: its lamp positions are in this frame's view space; without one the sun-only rules are used).
    const bool split_ok = lighting_view != VK_NULL_HANDLE && info_view != VK_NULL_HANDLE;
    const contact::Sun* light_list = frame_projection && frame_camera.sun.lights_known ? &frame_camera.sun : nullptr;
    {
      // A frame without its own list (test: about 1 in 25, the snapshot missed its lit draws) keeps the last one for up
      // to 250 ms rather than dropping the lamp shadows for a frame (a flicker). Its buffers are the same (the game
      // updates them in place: offset 0 every frame in the test), so only the cluster constants are a frame old; they
      // follow the projection, not the view.
      static contact::Sun last_list = {};
      static std::uint64_t last_list_ms = 0u;
      if (light_list != nullptr) {
        last_list = *light_list;
        last_list_ms = now;
      } else if (last_list.lights_known && last_list_ms != 0u
                 && (frame_rule ? contact::SeenThisOrLastFrame(last_list.frame_known, last_list.capture_frame, frame_now)
                                : (now >= last_list_ms && now - last_list_ms <= 250u))
                 && (lamps_wanted || micro_wanted)) {
        light_list = &last_list;  // the frame rule (item 18): last frame's list, whose buffers live through this pass
      }
      // (Dec 3 2026 review: never a list whose buffers the game has destroyed since, e.g. at a level change.)
      if (light_list != nullptr && !contact::LightBuffersCurrent(*light_list)) light_list = nullptr;
      // Dec 10 2026 (the 23:54 crash; contact_state.hpp LightListSettled): nor while the game switches or destroys its
      // light list: a capture may still name the old one, which the game frees while this pass is on the GPU.
      if (light_list != nullptr
          && !(frame_rule ? contact::SeenThisOrLastFrame(light_list->frame_known, light_list->capture_frame, frame_now)
                          : contact::LightListSettled(now))) {
        light_list = nullptr;
        contact::g_light_list_unsettled.fetch_add(1u, std::memory_order_relaxed);
      }
    }
    constexpr VkDeviceSize kLights0Bytes = 512u * 112u;
    constexpr VkDeviceSize kLights1Bytes = 512u * 128u;
    const bool lights_ok = split_ok && (lamps_wanted || micro_wanted) && light_list != nullptr
                           && physical_device_properties.limits.maxUniformBufferRange >= kLights1Bytes;
    const bool micro_on = micro_wanted && split_ok;
    const bool bounce_on = bounce_wanted && split_ok && albedo_view != VK_NULL_HANDLE;
    const bool lamps_on = lamps_wanted && lights_ok;
    // Dec 3 2026 (the author, Hostage penthouse: lamp shadows "still flickering ... in aquarium in some parts, and inside
    // connors jacket near tie, mostly happens with camera movement"; gone with contact shadows off): the upscaler's
    // sub-pixel jitter moves thin edges (a tie, a lapel, leaves) every frame, so a lamp ray flips between blocked and
    // clear. Lamp Shadows always smooth their own darkening over frames through the history pass (its motion vectors and
    // depth test, as the sun mask's), also without a sun and with the Flicker Filter off; that option still controls
    // the sun mask's history and the change limit. normal_info.w: bit 0 the Flicker Filter, bit 1 the lamp smoothing.
    const bool lamp_smooth = lamps_on && contact_history_pipeline != VK_NULL_HANDLE
                             && prepare_info.motion_vectors.image_view != 0u && debug_view != 3 && debug_view != 4;
    const bool history_run = filter || lamp_smooth;
    if (lamp_smooth && !filter) {
      const auto smooth_now = ssgi::NowMs();
      filter_history_valid = contact_history.valid && contact_history.initialized[contact_history.write_index ^ 1u]
                             && !prepare_info.history_reset && smooth_now >= contact_history.last_tick_ms
                             && smooth_now - contact_history.last_tick_ms <= sssr::GapLimitMs(ssgi::kHistoryMaxGapMs);
    }
    // Bit 2 (Dec 7 2026, stability review): RT sun shadows also blend with last frame's darkening (one ray per pixel
    // per frame leaves noisy edges; the Flicker Filter alone only limits how fast they change).
    const bool rt_smooth = filter && (use_rt || no_scene_hold);
    const float filter_modes = static_cast<float>((filter ? 1 : 0) + (lamp_smooth ? 2 : 0) + (rt_smooth ? 4 : 0));
    const bool stats_on = contact_extra_stats != VK_NULL_HANDLE && contact_extra_stats_mapped != nullptr;
    if (extras_wanted) {
      // The extras' 10-second check line: why they ran or not, and what the apply pass counted (1 pixel in 1024).
      static std::uint64_t extras_start_ms = 0u;
      static std::array<std::uint32_t, 6u> extras_frames = {};  // frames, split, light list, lamps, micro, bounce
      static std::array<std::uint64_t, 6u> last_grid = {};       // W, H, D, cells range, indices range, light offset
      if (extras_start_ms == 0u) extras_start_ms = now;
      if (light_list != nullptr) {
        last_grid = {light_list->cluster_dims[0], light_list->cluster_dims[1], light_list->cluster_dims[2],
                     light_list->cluster_ranges[0], light_list->cluster_ranges[1], light_list->light_offsets[0]};
      }
      ++extras_frames[0];
      if (split_ok) ++extras_frames[1];
      if (lights_ok) ++extras_frames[2];
      if (lamps_on) ++extras_frames[3];
      if (micro_on) ++extras_frames[4];
      if (bounce_on) ++extras_frames[5];
      if (now >= extras_start_ms + 10000u) {
        std::array<std::uint32_t, kContactExtraStatWords> added = {};
        if (stats_on) {
          for (std::size_t i = 0u; i < kContactExtrasLogged; ++i) {  // (15-18: the glass line below)
            const std::uint32_t value = contact_extra_stats_mapped[i];
            added[i] = value - contact_extra_stats_last[i];
            contact_extra_stats_last[i] = value;
          }
          const std::uint32_t shadowed = contact_extra_stats_mapped[kContactShadowedLampWord];
          added[kContactShadowedLampWord] = shadowed - contact_extra_stats_last[kContactShadowedLampWord];
          contact_extra_stats_last[kContactShadowedLampWord] = shadowed;
          for (std::size_t i = kContactGlassAlphaWord; i < kContactGlassAlphaWord + 4u; ++i) {
            const std::uint32_t value = contact_extra_stats_mapped[i];
            added[i] = value - contact_extra_stats_last[i];
            contact_extra_stats_last[i] = value;
          }
        }
        if (renodx::games::detroitbecomehuman::kTestLogs  // the 5-s check lines: test build only (Dec 3 2026)
            && contact::g_log_hook != nullptr) {
          const std::string text = std::format(
              "Detroit contact extras check ({} frames; wanted: lamps {}, micro-shadows {}, bounce {}): Material Colors "
              "split {}, this frame's light list {}, lamps on {}, micro on {}, bounce on {}, sun {} | 1 pixel in 1024: "
              "{} sampled, {} with the split, {} light list read, lights in their cells {} (cells over 32: {}), lamp-lit {}, lamp "
              "rays {} blocked {}, micro-darkened {}, bounce added {}, lights skipped by zone {}, the sun in the list {}, skin {}, "
              "opaque {} of them wet (TAA value < 15) {}, lit by a lamp the game shadows itself (no ray for it) {}"
              "{} | glass show-through (1 pixel in 1024): {} sampled, under 95 % {}, under 5 % {}, not a 0-1 value {}"
              " | last light list: grid {}x{}x{}, cells range {}, indices range {}, light array offset {} | contact "
              "pass GPU {:.2f} ms",
              extras_frames[0], lamps_wanted ? 1 : 0, micro_wanted ? 1 : 0, bounce_wanted ? 1 : 0, extras_frames[1],
              extras_frames[2], extras_frames[3], extras_frames[4], extras_frames[5], sun_on ? 1 : 0, added[0],
              added[1], added[2], added[3], added[4], added[5], added[6], added[7], added[8], added[9], added[10],
              added[11], added[12], added[13], added[14], added[kContactShadowedLampWord],
              stats_on ? "" : " (no counters)", added[kContactGlassAlphaWord], added[kContactGlassAlphaWord + 1u],
              added[kContactGlassAlphaWord + 2u], added[kContactGlassAlphaWord + 3u], last_grid[0], last_grid[1], last_grid[2], last_grid[3],
              last_grid[4], last_grid[5], contact::g_gpu_time_ms.load(std::memory_order_relaxed));
          contact::g_log_hook(text.c_str());
        }
        extras_frames = {};
        extras_start_ms = now;
      }
    }
    // Shadows Before Glass (Dec 3 2026; glass_copy.hpp): this frame's copy of the lit image from right before the game's
    // transparency pass (moved to GENERAL here). With it the apply pass darkens only what the solid surfaces put in each
    // pixel; light that glass, holograms, particles, fog and the game's reflections added later keeps its brightness.
    VkImageView opaque_view = VK_NULL_HANDLE;
    // The game's glass layer (Dec 5 2026; glass_copy::TakeLayer): what the pass adds or takes is scaled by its
    // show-through (alpha), so shadows and bounce light behind glass stay behind it.
    VkImageView contact_glass_view = VK_NULL_HANDLE;
    {
      // Dec 8 2026 (found in the RT glass work; the author: "fix contact shadows glass handling"): TakeLayer refused this
      // second reader whenever the game had begun its next G-buffer pass before this prepare (every frame in the Eden
      // Club log: "glass show-through ... not a 0-1 value" for all samples), so the Dec 5 glass fix never reached the
      // contact pass. TakeLayerShared returns the copy GI already took (still GENERAL), this frame's or the last one's.
      glass_copy::FrameOpaque layer;
      if (glass_copy::TakeLayerShared(prepare_info.command_buffer, extent.width, extent.height, &layer)) {
        contact_glass_view = layer.view;
      }
    }
    if (contact::g_before_glass.load(std::memory_order_relaxed) && glass_copy::Ready()) {
      glass_copy::FrameOpaque opaque;
      if (glass_copy::TakeOpaque(prepare_info.command_buffer, extent.width, extent.height, &opaque)) {
        opaque_view = opaque.view;
      }
      // Its 10-second check line: frames with the copy, and the apply pass's counters 15-18 (1 pixel in 1024).
      static std::uint64_t glass_start_ms = 0u;
      static std::uint32_t glass_frames = 0u;
      static std::uint32_t glass_used = 0u;
      if (glass_start_ms == 0u) glass_start_ms = now;
      ++glass_frames;
      if (opaque_view != VK_NULL_HANDLE) ++glass_used;
      if (now >= glass_start_ms + 10000u) {
        std::array<std::uint32_t, 4u> added = {};
        if (stats_on) {
          for (std::size_t i = 0u; i < added.size(); ++i) {
            const std::size_t word = kContactExtrasLogged + i;
            const std::uint32_t value = contact_extra_stats_mapped[word];
            added[i] = value - contact_extra_stats_last[word];
            contact_extra_stats_last[word] = value;
          }
        }
        if (renodx::games::detroitbecomehuman::kTestLogs  // the 5-s check lines: test build only (Dec 3 2026)
            && contact::g_log_hook != nullptr) {
          const std::string text = std::format(
              "Detroit contact glass check ({} frames, the copy from before the game's transparency pass used in {}) | "
              "1 pixel in 1024 with it: {} sampled, the later passes added light there (over 2 %) {}, dimmed it {}, "
              "darkened pixels whose added light was kept {}{}",
              glass_frames, glass_used, added[0], added[1], added[2], added[3], stats_on ? "" : " (no counters)");
          contact::g_log_hook(text.c_str());
        }
        glass_frames = 0u;
        glass_used = 0u;
        glass_start_ms = now;
      }
    }

    contact::Constants constants = {
        .light_coordinate = {list.light_coordinate[0], list.light_coordinate[1],
                             list.light_coordinate[2], list.light_coordinate[3]},
        // Detroit's reverse-Z depth: far (sky) = 0, near = 1.
        .depth_values = {0.f, 1.f, contact::kSurfaceThickness, contact::kBilinearThreshold},
        .shadow_values = {contact::kShadowContrast, 0.f, 0.f, 0.f},
        .info = {folded.count, shadow_debug, static_cast<std::int32_t>(extent.width),
                 static_cast<std::int32_t>(extent.height)},
        .dispatches = {},
        .apply = {shadow_strength, apply_view, split_pixels, (shadow_debug != 0 && !use_rt) ? 1.f : 0.f},
        // The apply pass rebuilds normals with z into the screen. w: how much a darkening may fade per frame
        // (the flicker filter; 1 = at once).
        .sun = {to_sun[0], to_sun[1], -to_sun[2], fade_limit},
        .camera = {tan_x, tan_y, near_plane, depth_c},
        // x: 2 = the RT sun shadow takeover test (RtPocSunTakeover): the game's sun shadow maps read "lit" in its own
        // shaders, so the apply pass treats them as lit too (no gate) and the RT mask alone shadows the sun.
#ifdef DETROIT_RT_POC
        .shadow_info = {use_cascades ? (rt_poc::SunTakeoverActive() ? 2.f : 1.f) : 0.f, use_static ? 1.f : 0.f,
                        sun.static_fade_start, contact::kSunToSkyRatio},
#else
        .shadow_info = {use_cascades ? 1.f : 0.f, use_static ? 1.f : 0.f, sun.static_fade_start,
                        contact::kSunToSkyRatio},
#endif
        // y-w: the shadow flicker filter (history valid, most frames (negative: hold this frame), on).
#ifdef DETROIT_RT_POC
        .normal_info = {game_normals_view != VK_NULL_HANDLE ? 1.f : 0.f, filter_history_valid ? 1.f : 0.f,
                        (sun_hold || no_scene_hold || map_hold) ? -16.f : 16.f, filter_modes},
#else
        .normal_info = {game_normals_view != VK_NULL_HANDLE ? 1.f : 0.f, filter_history_valid ? 1.f : 0.f,
                        map_hold ? -16.f : 16.f, filter_modes},
#endif
        .cascade_splits = {},
        .cascade_matrices = {},
        .static_matrix = {},
        .lighting_info = {lighting_view != VK_NULL_HANDLE ? 1.f : 0.f, opaque_view != VK_NULL_HANDLE ? 1.f : 0.f,
                          sun_zones ? 1.f : 0.f, ao_bw_view && info_view != VK_NULL_HANDLE ? 1.f : 0.f},
        .extras = {sun_on ? 1.f : 0.f, micro_on ? 1.f : 0.f, bounce_on ? 1.f : 0.f, lamps_on ? 1.f : 0.f},
        .lights_info = {lights_ok ? 1.f : 0.f,
                        static_cast<float>(contact::kSampleCounts[static_cast<std::size_t>(
                            std::clamp(contact::g_length.load(std::memory_order_relaxed), 0, contact::kLengthCount - 1))]),
                        static_cast<float>(contact_extra_frame++ & 1023u), static_cast<float>(contact::kLampsTraced)},
        .cluster_matrix = {},
        .cluster_dims = {},
        .cluster_params = {0.f, 0.f, stats_on ? 1.f : 0.f, contact_glass_view != VK_NULL_HANDLE ? 1.f : 0.f},
    };
    if (lights_ok) {
      std::memcpy(constants.cluster_matrix, light_list->cluster_matrix, sizeof(constants.cluster_matrix));
      std::memcpy(constants.cluster_dims, light_list->cluster_dims, sizeof(constants.cluster_dims));
      constants.cluster_params[0] = light_list->cluster_params[0];
      constants.cluster_params[1] = light_list->cluster_params[1];
    }
    std::memcpy(constants.cascade_splits, sun.cascade_splits, sizeof(constants.cascade_splits));
    std::memcpy(constants.cascade_matrices, sun.cascade_matrices,
                sizeof(constants.cascade_matrices));
    std::memcpy(constants.static_matrix, sun.static_matrix, sizeof(constants.static_matrix));
    for (std::size_t index = 0u; index < folded.entries.size(); ++index) {
      for (std::size_t component = 0u; component < 4u; ++component) {
        constants.dispatches[index][component] = folded.entries[index][component];
      }
    }
    std::memcpy(resources.constants_mapped, &constants, sizeof(constants));
#ifdef DETROIT_RT_POC
    if (use_rt) {
      // The pass's own words (bytes 64-95 of its block; rt_poc writes 0-63 at the submit).
      const float half_angle = rt_poc::ShadowAngleDegrees() * 0.5f * 0.01745329252f;
      const std::array<float, 4u> rt_params = {std::cos(half_angle), 150.f, 0.02f, 0.10f};
      const std::array<std::uint32_t, 4u> rt_control = {
          static_cast<std::uint32_t>(std::clamp(rt_poc::ShadowAxes(), 0, 3)),
          (rt_poc::ShadowAxisTestEnabled() && contact_rt_frame % 8u == 0u) ? 1u : 0u,
          contact_rt_frame, rt_poc::GameNormalsEnabled() ? 0u : 1u};  // w = 1: depth-built normals only
      ++contact_rt_frame;
      auto* block = static_cast<std::byte*>(resources.constants_mapped) + kContactRtFrameOffset;
      std::memcpy(block + 64, rt_params.data(), sizeof(rt_params));
      std::memcpy(block + 80, rt_control.data(), sizeof(rt_control));
    }
#endif

    // The game's depth view can change between frames; the prepared colour is
    // rewritten too, in case the bundle's image was replaced.
    using Bindings = adapter_shaders::ContactBindings;
    const VkDescriptorImageInfo depth_info = {
        contact_sampler,
        FromOpaque<VkImageView>(prepare_info.depth.image_view),
        static_cast<VkImageLayout>(prepare_info.depth.layout),
    };
    const VkDescriptorImageInfo color_info = {VK_NULL_HANDLE, bundle->color.view,
                                              VK_IMAGE_LAYOUT_GENERAL};
    // The game's shadow maps in the layout its own materials read them in.
    const VkDescriptorImageInfo cascades_info =
        use_cascades
            ? VkDescriptorImageInfo{contact_sampler,
                                    reinterpret_cast<VkImageView>(sun.shadow_views[0]),
                                    static_cast<VkImageLayout>(sun.shadow_layouts[0])}
            : VkDescriptorImageInfo{contact_sampler, resources.float_fallback.view,
                                    VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo static_info =
        use_static
            ? VkDescriptorImageInfo{contact_sampler,
                                    reinterpret_cast<VkImageView>(sun.shadow_views[1]),
                                    static_cast<VkImageLayout>(sun.shadow_layouts[1])}
            : VkDescriptorImageInfo{contact_sampler, resources.float_fallback.view,
                                    VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo normals_info = {
        contact_sampler,
        game_normals_view != VK_NULL_HANDLE ? game_normals_view : resources.uint_fallback.view,
        VK_IMAGE_LAYOUT_GENERAL};
    const std::array<VkWriteDescriptorSet, 5u> frame_writes = {{
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, resources.descriptor_set,
         Bindings::kDepth, 0u, 1u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &depth_info,
         nullptr, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, resources.descriptor_set,
         Bindings::kSceneColorRW, 0u, 1u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &color_info,
         nullptr, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, resources.descriptor_set,
         Bindings::kShadowCascades, 0u, 1u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
         &cascades_info, nullptr, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, resources.descriptor_set,
         Bindings::kShadowStatic, 0u, 1u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
         &static_info, nullptr, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, resources.descriptor_set,
         Bindings::kGameNormals, 0u, 1u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
         &normals_info, nullptr, nullptr},
    }};
    procedures.update_descriptor_sets(
        device, static_cast<std::uint32_t>(frame_writes.size()), frame_writes.data(), 0u,
        nullptr);
    {
      // The apply pass reads the filtered mask (the history written this frame) or the raw one; the filter's
      // own inputs when it runs (research builds, Dec 2 pm).
      const std::uint32_t history_write = contact_history.write_index;
      const std::uint32_t history_read = history_write ^ 1u;
      // (With the lamp smoothing alone the history's x is this frame's raw mask: the same values.)
      const VkDescriptorImageInfo mask_in_info = {
          contact_sampler, history_run ? contact_history.images[history_write].view : resources.mask.view,
          VK_IMAGE_LAYOUT_GENERAL};
      std::array<VkWriteDescriptorSet, 7u> filter_writes = {};
      std::uint32_t filter_write_count = 0u;
      // Item 5: the game's material info and the sun's light-array entry (light 0, 112 bytes), always written (the mask
      // and our constants stand in; read only when lighting_info.z = 1).
      const VkDescriptorImageInfo game_info = {
          contact_sampler, info_view != VK_NULL_HANDLE ? info_view : resources.mask.view, VK_IMAGE_LAYOUT_GENERAL};
      filter_writes[filter_write_count++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, resources.descriptor_set,
                                             Bindings::kGameInfo, 0u, 1u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                             &game_info, nullptr, nullptr};
      const VkDescriptorBufferInfo sun_light = sun_zones
                                                   ? VkDescriptorBufferInfo{FromOpaque<VkBuffer>(light0_buffer),
                                                                            light0_offset, 112u}
                                                   : VkDescriptorBufferInfo{resources.constants_buffer, 0u, 112u};
      filter_writes[filter_write_count++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, resources.descriptor_set,
                                             Bindings::kSunLight, 0u, 1u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr,
                                             &sun_light, nullptr};
      filter_writes[filter_write_count++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, resources.descriptor_set,
                                             Bindings::kMaskIn, 0u, 1u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                             &mask_in_info, nullptr, nullptr};
      // The game's lighting split, always written (the mask stands in; read only when lighting_info.x = 1).
      const VkDescriptorImageInfo lighting_info = {
          contact_sampler, lighting_view != VK_NULL_HANDLE ? lighting_view : resources.mask.view,
          VK_IMAGE_LAYOUT_GENERAL};
      filter_writes[filter_write_count++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, resources.descriptor_set,
                                             Bindings::kGameLighting, 0u, 1u,
                                             VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &lighting_info, nullptr,
                                             nullptr};
      VkDescriptorImageInfo history_in_info = {};
      VkDescriptorImageInfo history_out_info = {};
      VkDescriptorImageInfo motion_info = {};
      if (contact_history.images[history_write].view != VK_NULL_HANDLE) {
        // Always written (the apply shader declares it; it is used only while the filter runs).
        history_out_info = {VK_NULL_HANDLE, contact_history.images[history_write].view, VK_IMAGE_LAYOUT_GENERAL};
        filter_writes[filter_write_count++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr,
                                               resources.descriptor_set, Bindings::kHistoryOut, 0u, 1u,
                                               VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &history_out_info, nullptr, nullptr};
      }
      if (history_run) {
        history_in_info = {contact_sampler, contact_history.images[history_read].view, VK_IMAGE_LAYOUT_GENERAL};
        motion_info = {contact_sampler, FromOpaque<VkImageView>(prepare_info.motion_vectors.image_view),
                       static_cast<VkImageLayout>(prepare_info.motion_vectors.layout)};
        filter_writes[filter_write_count++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr,
                                               resources.descriptor_set, Bindings::kHistoryIn, 0u, 1u,
                                               VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &history_in_info, nullptr,
                                               nullptr};
        filter_writes[filter_write_count++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr,
                                               resources.descriptor_set, Bindings::kMotionVectors, 0u, 1u,
                                               VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &motion_info, nullptr,
                                               nullptr};
      }
      procedures.update_descriptor_sets(device, filter_write_count, filter_writes.data(), 0u, nullptr);
    }
    {
      // Dec 3 2026: the extras' inputs, always written (the mask / our constants buffer stand in; read only when the
      // constants say so) and the counters.
      const VkDescriptorImageInfo albedo_info = {
          contact_sampler, albedo_view != VK_NULL_HANDLE ? albedo_view : resources.mask.view, VK_IMAGE_LAYOUT_GENERAL};
      const VkDescriptorBufferInfo stand_in = {resources.constants_buffer, 0u, kContactConstantsBufferSize};
      const VkDescriptorBufferInfo lights0 =
          lights_ok ? VkDescriptorBufferInfo{FromOpaque<VkBuffer>(light_list->light_buffers[0]),
                                             light_list->light_offsets[0], kLights0Bytes}
                    : stand_in;
      const VkDescriptorBufferInfo lights1 =
          lights_ok ? VkDescriptorBufferInfo{FromOpaque<VkBuffer>(light_list->light_buffers[1]),
                                             light_list->light_offsets[1], kLights1Bytes}
                    : stand_in;
      const VkDescriptorBufferInfo cells =
          lights_ok ? VkDescriptorBufferInfo{FromOpaque<VkBuffer>(light_list->cluster_buffers[0]),
                                             light_list->cluster_offsets[0], light_list->cluster_ranges[0]}
                    : stand_in;
      const VkDescriptorBufferInfo indices =
          lights_ok ? VkDescriptorBufferInfo{FromOpaque<VkBuffer>(light_list->cluster_buffers[1]),
                                             light_list->cluster_offsets[1], light_list->cluster_ranges[1]}
                    : stand_in;
      const VkDescriptorBufferInfo stats =
          stats_on ? VkDescriptorBufferInfo{contact_extra_stats, 0u, VK_WHOLE_SIZE} : stand_in;
      // Shadows Before Glass: the copy, or the mask as a stand-in (read only when lighting_info.y = 1).
      const VkDescriptorImageInfo opaque_info = {
          contact_sampler, opaque_view != VK_NULL_HANDLE ? opaque_view : resources.mask.view, VK_IMAGE_LAYOUT_GENERAL};
      const VkDescriptorImageInfo glass_layer_info = {
          contact_sampler, contact_glass_view != VK_NULL_HANDLE ? contact_glass_view : resources.mask.view,
          VK_IMAGE_LAYOUT_GENERAL};
      const std::array<VkWriteDescriptorSet, 8u> extra_writes = {{
          {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, resources.descriptor_set, Bindings::kOpaqueColor, 0u, 1u,
           VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &opaque_info, nullptr, nullptr},
          {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, resources.descriptor_set, Bindings::kGlassLayer, 0u, 1u,
           VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &glass_layer_info, nullptr, nullptr},
          {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, resources.descriptor_set, Bindings::kGameAlbedo, 0u, 1u,
           VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &albedo_info, nullptr, nullptr},
          {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, resources.descriptor_set, Bindings::kLights0, 0u, 1u,
           VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &lights0, nullptr},
          {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, resources.descriptor_set, Bindings::kLights1, 0u, 1u,
           VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &lights1, nullptr},
          {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, resources.descriptor_set, Bindings::kClusterCells, 0u, 1u,
           VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &cells, nullptr},
          {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, resources.descriptor_set, Bindings::kClusterIndices, 0u,
           1u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &indices, nullptr},
          {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, resources.descriptor_set, Bindings::kExtraStats, 0u, 1u,
           VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &stats, nullptr},
      }};
      procedures.update_descriptor_sets(device, static_cast<std::uint32_t>(extra_writes.size()), extra_writes.data(),
                                        0u, nullptr);
      {
        // GPU crash reporter (test build only): the game's inputs written this frame.
        const auto note = [](std::size_t slot, const char* name, auto handle) {
          gpu_crash::NoteBound(slot, name, (std::uint64_t)(handle));
        };
        note(0u, "depth view", depth_info.imageView);
        note(1u, "normals view", game_normals_view);
        note(2u, "shadow cascades view", use_cascades ? cascades_info.imageView : VK_NULL_HANDLE);
        note(3u, "static shadow view", use_static ? static_info.imageView : VK_NULL_HANDLE);
        note(4u, "lighting split view", lighting_view);
        note(5u, "material info view", info_view);
        note(6u, "albedo view", albedo_view);
        note(7u, "sun light buffer", sun_zones ? FromOpaque<VkBuffer>(light0_buffer) : VK_NULL_HANDLE);
        note(8u, "light array 0 buffer", lights_ok ? lights0.buffer : VK_NULL_HANDLE);
        note(9u, "light array 1 buffer", lights_ok ? lights1.buffer : VK_NULL_HANDLE);
        note(10u, "cluster cells buffer", lights_ok ? cells.buffer : VK_NULL_HANDLE);
        note(11u, "cluster indices buffer", lights_ok ? indices.buffer : VK_NULL_HANDLE);
        note(12u, "motion vectors view", history_run ? (VkImageView)FromOpaque<VkImageView>(prepare_info.motion_vectors.image_view) : VK_NULL_HANDLE);
        note(13u, "opaque colour view", opaque_view);
        note(14u, "glass layer view", contact_glass_view);
      }
    }

    const auto command_buffer = prepare_info.command_buffer;

    // GPU time of the previous recording of this command buffer.
    const bool timing = resources.query_pool != VK_NULL_HANDLE;
    if (timing && resources.timing_pending) {
      std::array<std::uint64_t, 2u> timestamps = {};
      if (ssgi_procedures.get_query_pool_results(
              device, resources.query_pool, 0u, 2u, sizeof(timestamps), timestamps.data(),
              sizeof(std::uint64_t), VK_QUERY_RESULT_64_BIT)
              == VK_SUCCESS
          && timestamps[1u] > timestamps[0u]) {
        const double ms = static_cast<double>(timestamps[1u] - timestamps[0u])
                          * physical_device_properties.limits.timestampPeriod * 1e-6;
        if (ms < 100.0) {
          const float previous = contact::g_gpu_time_ms.load(std::memory_order_relaxed);
          const float smoothed = previous > 0.f
                                     ? previous * 0.9f + static_cast<float>(ms) * 0.1f
                                     : static_cast<float>(ms);
          contact::g_gpu_time_ms.store(smoothed, std::memory_order_relaxed);
          bug_watch::NoteGpu(ms);  // test build only (Dec 7 2026)
        }
      }
      resources.timing_pending = false;
    }
    if (timing) ssgi_procedures.cmd_reset_query_pool(command_buffer, resources.query_pool, 0u, 2u);

    constexpr VkAccessFlags kReadWrite = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    // Colour: the prepare / GI write -> our read/write. The mask is rebuilt
    // every frame, so its old contents are discarded.
    const std::array begin_barriers = {
        SsgiImageBarrier(bundle->color.image, 1u, VK_IMAGE_LAYOUT_GENERAL,
                         VK_ACCESS_SHADER_WRITE_BIT, kReadWrite),
        SsgiImageBarrier(resources.mask.image, 1u, VK_IMAGE_LAYOUT_UNDEFINED, 0u,
                         VK_ACCESS_SHADER_WRITE_BIT),
        // Stand-ins: never read, only kept in GENERAL.
        SsgiImageBarrier(resources.float_fallback.image, 1u, VK_IMAGE_LAYOUT_UNDEFINED, 0u,
                         VK_ACCESS_SHADER_READ_BIT),
        SsgiImageBarrier(resources.uint_fallback.image, 1u, VK_IMAGE_LAYOUT_UNDEFINED, 0u,
                         VK_ACCESS_SHADER_READ_BIT),
    };
    CmdComputeBarrier(command_buffer, begin_barriers);
    if (timing) {
      ssgi_procedures.cmd_write_timestamp(
          command_buffer, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, resources.query_pool, 0u);
    }

    procedures.cmd_bind_pipeline(
        command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, contact_clear_pipeline);
    procedures.cmd_bind_descriptor_sets(
        command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, contact_pipeline_layout, 0u, 1u,
        &resources.descriptor_set, 0u, nullptr);
    gpu_crash::Mark(command_buffer, gpu_crash::Pass::kContactClear, false);
    procedures.cmd_dispatch(
        command_buffer,
        DispatchCount(extent.width, adapter_shaders::kWorkgroupSize[0u]),
        DispatchCount(extent.height, adapter_shaders::kWorkgroupSize[1u]),
        1u);
    gpu_crash::Mark(command_buffer, gpu_crash::Pass::kContactClear, true);

    // Clear -> Bend's scattered writes (write after write).
    const std::array cleared = {
        SsgiImageBarrier(resources.mask.image, 1u, VK_IMAGE_LAYOUT_GENERAL,
                         VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_WRITE_BIT),
    };
    CmdComputeBarrier(command_buffer, cleared);
    if (use_rt) {
#ifdef DETROIT_RT_POC
      // RT sun shadows: the scene's top level was built earlier on this queue (last frame's SSR pass).
      const VkMemoryBarrier as_barrier = {
          VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
          VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_SHADER_READ_BIT};
      procedures.cmd_pipeline_barrier(
          command_buffer, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
          0u, 1u, &as_barrier, 0u, nullptr, 0u, nullptr);
      procedures.cmd_bind_pipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, contact_rt_pipeline);
      const std::array<VkDescriptorSet, 2u> rt_sets = {resources.descriptor_set, rt_scene_set};
      procedures.cmd_bind_descriptor_sets(
          command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, contact_rt_layout, 0u, 2u, rt_sets.data(), 0u, nullptr);
      gpu_crash::Mark(command_buffer, gpu_crash::Pass::kContactRtSun, false);
      procedures.cmd_dispatch(
          command_buffer,
          DispatchCount(extent.width, adapter_shaders::kWorkgroupSize[0u]),
          DispatchCount(extent.height, adapter_shaders::kWorkgroupSize[1u]),
          1u);
      gpu_crash::Mark(command_buffer, gpu_crash::Pass::kContactRtSun, true);
#endif
    } else if (bend_run) {
      procedures.cmd_bind_pipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, shadow_pipeline);
      // All of Bend's dispatches for the light, folded into one (the shader
      // unfolds gl_WorkGroupID.y with the table in the constants).
      gpu_crash::Mark(command_buffer, gpu_crash::Pass::kContactBend, false);
      procedures.cmd_dispatch(
          command_buffer, static_cast<std::uint32_t>(contact::kWaveSize), folded.total_groups, 1u);
      gpu_crash::Mark(command_buffer, gpu_crash::Pass::kContactBend, true);
    }

    const std::array mask_ready = {
        SsgiImageBarrier(resources.mask.image, 1u, VK_IMAGE_LAYOUT_GENERAL,
                         VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT),
    };
    CmdComputeBarrier(command_buffer, mask_ready);
    if (history_run) {
      // Shadow flicker filter (Dec 2 pm; all builds since the merge): this frame's mask + last frame's history -> the history written now, which
      // the apply pass reads in place of the raw mask. (Dec 3 2026: also for the lamp smoothing alone; the mask is then
      // passed through and only last frame's darkening is carried.)
      const std::uint32_t history_write = contact_history.write_index;
      const std::uint32_t history_read = history_write ^ 1u;
      const std::array history_begin = {
          SsgiImageBarrier(contact_history.images[history_write].image, 1u, VK_IMAGE_LAYOUT_UNDEFINED, 0u,
                           VK_ACCESS_SHADER_WRITE_BIT),
          SsgiImageBarrier(contact_history.images[history_read].image, 1u,
                           contact_history.initialized[history_read] ? VK_IMAGE_LAYOUT_GENERAL
                                                                     : VK_IMAGE_LAYOUT_UNDEFINED,
                           VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT),
      };
      CmdComputeBarrier(command_buffer, history_begin);
      procedures.cmd_bind_pipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, contact_history_pipeline);
      procedures.cmd_bind_descriptor_sets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, contact_pipeline_layout,
                                          0u, 1u, &resources.descriptor_set, 0u, nullptr);
      gpu_crash::Mark(command_buffer, gpu_crash::Pass::kContactHistory, false);
      procedures.cmd_dispatch(command_buffer, DispatchCount(extent.width, adapter_shaders::kWorkgroupSize[0u]),
                              DispatchCount(extent.height, adapter_shaders::kWorkgroupSize[1u]), 1u);
      gpu_crash::Mark(command_buffer, gpu_crash::Pass::kContactHistory, true);
      // (The apply pass reads it and writes back the darkening it used.)
      const std::array history_written = {
          SsgiImageBarrier(contact_history.images[history_write].image, 1u, VK_IMAGE_LAYOUT_GENERAL,
                           VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT),
      };
      CmdComputeBarrier(command_buffer, history_written);
      contact_history.initialized = {true, true};
      contact_history.valid = true;
      contact_history.last_tick_ms = ssgi::NowMs();
      contact_history.write_index = history_read;
    }
    if (ao_bw_view) {
      contact::g_bw_check[8].fetch_add(1u, std::memory_order_relaxed);
      if (info_view == VK_NULL_HANDLE) contact::g_bw_check[9].fetch_add(1u, std::memory_order_relaxed);
    }
    procedures.cmd_bind_pipeline(
        command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, contact_apply_pipeline);
    // (Set 0 again with the contact layout: the RT trace bound it with its own, compatible one.)
    procedures.cmd_bind_descriptor_sets(
        command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, contact_pipeline_layout, 0u, 1u,
        &resources.descriptor_set, 0u, nullptr);
    gpu_crash::Mark(command_buffer, gpu_crash::Pass::kContactApply, false);
    procedures.cmd_dispatch(
        command_buffer,
        DispatchCount(extent.width, adapter_shaders::kWorkgroupSize[0u]),
        DispatchCount(extent.height, adapter_shaders::kWorkgroupSize[1u]),
        1u);
    gpu_crash::Mark(command_buffer, gpu_crash::Pass::kContactApply, true);
    if (timing) {
      ssgi_procedures.cmd_write_timestamp(
          command_buffer, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, resources.query_pool, 1u);
      resources.timing_pending = true;
    }

    // bundle->color remains GENERAL / compute / shader-write, which is exactly
    // the state RecordPrepare's following barrier expects.
    bundle->color.state.layout = VK_IMAGE_LAYOUT_GENERAL;
    bundle->color.state.stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    bundle->color.state.access = VK_ACCESS_SHADER_WRITE_BIT;
    note_rt_frame();
    bug_watch::NoteRun(bend_run, use_rt, no_scene_hold, lamps_wanted);  // test build only (Dec 7 2026)
    set_status(sun_on ? Status::kActive : Status::kActiveNoSun);
  }

