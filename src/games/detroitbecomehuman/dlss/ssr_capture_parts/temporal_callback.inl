// ssr_capture.hpp part: TemporalCallback. Included at its original place in ssr_capture.hpp (rebuild Phase 4, Dec 13
// 2026: moved unchanged, in the same order; not a standalone header).
// The game's SSR temporal filter: replaced by the reflection denoiser when it is
// selected and this command buffer recording traced with the guide.
struct TemporalCallback {
  using Result = renodx::utils::command_action::CallbackResult<
      renodx::utils::command_action::CommandContext<
          renodx::utils::command_action::DispatchArguments>>;
  using Context = renodx::utils::command_action::CommandContext<
      renodx::utils::command_action::DispatchArguments>;

  [[nodiscard]] Result operator()(Context& context) const {
    using dlss::sssr::DenoiseState;
    if (context.cmd_list == nullptr) return {};
    auto* device = context.cmd_list->get_device();
    if (device == nullptr
        || device->get_api() != reshade::api::device_api::vulkan) {
      return {};
    }
#ifdef DETROIT_RT_POC
    // Research builds: ray traced everywhere = the RT pass's own denoise setting; otherwise SSSR's
    // (in the split view the left side's denoiser covers the whole image).
    const bool rt_denoise = dlss::rt_poc::ReflectionPassView() == 2;
    const bool denoise_wanted =
        rt_denoise ? dlss::rt_poc::ReflectionDenoise()
                   : (dlss::sssr::g_denoiser.load(std::memory_order_relaxed) == 1
                      && dlss::sssr::g_replace.load(std::memory_order_relaxed));
#else
    const bool rt_denoise = false;
    const bool denoise_wanted = dlss::sssr::g_denoiser.load(std::memory_order_relaxed) == 1
                                && dlss::sssr::g_replace.load(std::memory_order_relaxed);
#endif
    if (!denoise_wanted) {
      SetDenoiseState(DenoiseState::kOff);
      return {};
    }
    dlss::embedded::CommandRecordingMetadata metadata = {};
    const bool have_metadata =
        dlss::embedded::GetCommandRecordingMetadata(context.cmd_list->get_native(), &metadata)
        && metadata.descriptor_set != 0u && metadata.pipeline_layout != 0u;
    auto* data = renodx::utils::data::Get<DeviceData>(device);
    Table table = {};
    bool have_table = false;
    if (have_metadata && data != nullptr) {
      const std::shared_lock lock(data->mutex);
      const auto found = data->tables.find(metadata.descriptor_set);
      if (found != data->tables.end()) {
        table = found->second;
        have_table = true;
      }
    }
    // The game's own reflection reset: its filter drops last frame's reflection
    // (_fHistoryBlendFactor falls to 0). Our denoiser drops its history with it when the game also resets its TAA
    // (below); the upscaler follows only the game's TAA reset (Dec 12 2026: "Reset History at Camera Cuts" removed).
    const bool game_cut =
        have_table
        && NoteGameHistoryBlend(device, table.slots[*IndexOf(52u)], metadata.constants_dynamic_offset);
    if (!rt_denoise && dlss::sssr::g_split_percent.load(std::memory_order_relaxed) > 0) {
      SetDenoiseState(DenoiseState::kSplit);
      return {};
    }
    if (!have_metadata) {
      SetDenoiseState(DenoiseState::kUnsupported, "no command recording metadata");
      return {};
    }
    // Only directly after our own trace in this same recording.
    const auto traced_command_buffer =
        g_denoise_trace_command_buffer.exchange(0u, std::memory_order_relaxed);
    const auto traced_generation = g_denoise_trace_generation.exchange(0u, std::memory_order_relaxed);
    if (traced_command_buffer == 0u) {
      SetDenoiseState(DenoiseState::kNoTrace, "no SSSR trace with the guide before this pass");
      return {};
    }
    if (traced_command_buffer != metadata.command_buffer
        || traced_generation != metadata.recording_generation) {
      SetDenoiseState(DenoiseState::kNoTrace,
                      "the trace was recorded in another command buffer or recording");
      return {};
    }
    if (data == nullptr) {
      SetDenoiseState(DenoiseState::kUnsupported);
      return {};
    }
    if (!have_table) {
      SetDenoiseState(DenoiseState::kUnsupported, "the temporal pass's descriptor set is not tracked");
      return {};
    }
    // Binding 16 = OutSSRColorPass: its size must be the traced size.
    const auto& output = table.slots[*IndexOf(16u)];
    const auto output_resource =
        output.valid ? device->get_resource_from_view(output.view) : reshade::api::resource{0u};
    if (output_resource.handle == 0u) {
      SetDenoiseState(DenoiseState::kUnsupported, "the temporal pass's output is not tracked");
      return {};
    }
    const auto output_desc = device->get_resource_desc(output_resource);
    const std::uint32_t width = output_desc.texture.width;
    const std::uint32_t height = output_desc.texture.height;
    if (width == 0u || height == 0u
        || static_cast<std::uint64_t>(context.arguments.group_count_x) * 8u < width
        || static_cast<std::uint64_t>(context.arguments.group_count_y) * 8u < height) {
      SetDenoiseState(DenoiseState::kUnsupported, "the temporal pass does not cover its output");
      return {};
    }
    // The game's reflection reset (read above): our denoiser drops its history too.
    bool denoiser_reset = game_cut;
#ifdef DETROIT_RT_POC
    // Dec 4 2026 night (the author: after a camera switch with Ctrl, "areas of the room darken for a second before fixing
    // themselves"): the camera check confirms a jump only on the frame after the cut (UpdateCacheCamera, "a real cut
    // waits one frame"), so at the frame where the game dropped its reflection history the RT world camera had not
    // moved yet ("kept its history at 7 (no jump); moved at most 0.0 cm" for 7 Ctrl cuts in 5 s) and the old view's
    // reflections faded out over the new one. Such a reset now waits up to two frames for the confirmed jump and
    // restarts the denoiser then (one frame late). A false reset of the game (no jump follows) still keeps the history.
    static std::uint32_t rt_reset_wait_frames = 0u;
    static std::uint64_t rt_cut_ms = 0u;
    if (rt_denoise && (game_cut || rt_reset_wait_frames != 0u)) {
      // The RT pass's denoiser: the game drops its reflection history 1-3 times per 5 s during
      // normal play (Dec 1 tests, camera forward too), and each drop restarted the denoiser (a
      // few noisy frames: a flicker). On those frames the SSR constants report no camera motion,
      // so the camera chain called every one "still". The game's exact camera shows the real
      // motion: only a real jump restarts the denoiser; otherwise (or unknown) it keeps its history.
      const bool known = g_world_motion_known.load(std::memory_order_relaxed);
      const std::uint32_t move_um = g_world_move_um.load(std::memory_order_relaxed);
      const std::uint32_t turn_mdeg = g_world_turn_mdeg.load(std::memory_order_relaxed);
      const bool jumped = known && (move_um > kRtCutMoveUm || turn_mdeg > kRtCutTurnMdeg);  // for the log only
      // Dec 12 2026 (root cause B): the restart follows the game's own cut signal, its TAA reset, which the DLSS / FSR
      // evaluation reports after this pass (sssr_state.hpp g_frame_game_reset_ms), instead of the RT camera's motion
      // over 0.5 m / 20 deg. Without an evaluation in the last 200 ms (no DLSS / FSR, a long hitch) the game's
      // reflection reset is followed at once, as before with the camera unknown.
      const std::uint64_t now_ms = dlss::sssr::SteadyNowMs();
      const std::uint64_t evaluated_ms = dlss::sssr::g_frame_camera_ms.load(std::memory_order_acquire);
      const bool tracked = evaluated_ms != 0u && now_ms >= evaluated_ms && now_ms - evaluated_ms <= 200u;
      if (game_cut) {
        denoiser_reset = !tracked;
        dlss::rt_poc::NoteGameReflectionReset(jumped, known, move_um, turn_mdeg);
        rt_cut_ms = now_ms;
        rt_reset_wait_frames = (!denoiser_reset && dlss::rt_poc::ReflectionLateCutReset()) ? 2u : 0u;
      } else {
        --rt_reset_wait_frames;
        if (dlss::sssr::g_frame_game_reset_ms.load(std::memory_order_acquire) >= rt_cut_ms) {
          denoiser_reset = true;
          rt_reset_wait_frames = 0u;
          dlss::rt_poc::NoteGameReflectionResetLate(move_um, turn_mdeg);
        }
      }
    } else if (!rt_denoise) {
      rt_reset_wait_frames = 0u;
    }
#endif
    // The SSSR denoiser the same way (Dec 5 2026, the author: "can we change the reflection reset to be the same way?"):
    // the game drops its reflection history while walking with the camera barely moving, and each drop restarted the
    // denoiser and the reflection cache (a few noisy frames). When the DLSS / FSR evaluation runs (sssr_state.hpp
    // g_frame_*_ms; after this pass, so it reports the frame before), the restart waits up to two frames: it happens
    // only if the game also reset its TAA at the cut frame or the one after (Dec 12 2026, root cause B: the game's own
    // cut signal; it was a camera move over 0.5 m / 20 deg). Without an evaluation (no DLSS / FSR, or a long hitch) it
    // follows the game's reflection reset.
    static std::uint32_t sssr_reset_wait_frames = 0u;
    static std::uint64_t sssr_cut_ms = 0u;
    if (!rt_denoise) {
      namespace s = dlss::sssr;
      static std::uint32_t held = 0u;
      static std::uint32_t late = 0u;
      static std::uint32_t kept = 0u;
      static std::uint32_t followed = 0u;
      static std::uint32_t logged = 0u;
      const std::uint64_t now = s::SteadyNowMs();
      const std::uint64_t camera_ms = s::g_frame_camera_ms.load(std::memory_order_acquire);
      const bool tracked = camera_ms != 0u && now >= camera_ms && now - camera_ms <= 200u;
      const char* event = nullptr;
      if (game_cut) {
        if (tracked) {
          denoiser_reset = false;
          sssr_reset_wait_frames = 2u;
          sssr_cut_ms = now;
          ++held;
        } else {
          sssr_reset_wait_frames = 0u;
          ++followed;
          event = "camera not tracked: restarted with the game";
        }
      } else if (sssr_reset_wait_frames != 0u) {
        --sssr_reset_wait_frames;
        if (s::g_frame_game_reset_ms.load(std::memory_order_acquire) >= sssr_cut_ms) {
          denoiser_reset = true;
          sssr_reset_wait_frames = 0u;
          ++late;
          event = "the game reset its TAA too: restarted one or two frames late";
        } else if (sssr_reset_wait_frames == 0u) {
          ++kept;
          event = "no TAA reset from the game: history kept";
        }
      }
      if (renodx::games::detroitbecomehuman::kTestLogs && event != nullptr && logged < 40u) {
        ++logged;
        reshade::log::message(
            reshade::log::level::info,
            std::format("Detroit SSSR reset: the game dropped its reflection history; {} "
                        "(held {}, kept {}, late {}, followed the game {} so far).",
                        event, held, kept, late, followed)
                .c_str());
      }
    } else {
      sssr_reset_wait_frames = 0u;
    }
    dlss::sssr::g_game_reflection_reset_pending.store(denoiser_reset, std::memory_order_release);
    dlss::embedded::SssrDenoiseDispatchInfo info = {};
    info.command_buffer = metadata.command_buffer;
    info.game_pipeline_layout = metadata.pipeline_layout;
    info.width = width;
    info.height = height;
    const bool recorded = dlss::embedded::RecordSssrDenoise(info);
    // Consumed by the denoiser when it recorded; never carried to a later frame.
    dlss::sssr::g_game_reflection_reset_pending.store(false, std::memory_order_release);
    if (!recorded) {
      SetDenoiseState(DenoiseState::kRefused, "the reason is logged by the layer as 'SSSR denoiser:'");
      return {};
    }
    SetDenoiseState(DenoiseState::kActive);
    Result result = {};
    result.bypass = true;  // the game's temporal filter is replaced
    return result;
  }

 private:
  // Reads the game's _fHistoryBlendFactor (byte 56 of TEMPORAL_AA_FOR_SSR_CONSTANT_BUFFER,
  // binding 52; dumps\ssr\s_0x293BCBD8.glsl) and says whether the game drops its reflection
  // history this frame. Up to 3 frames in a row count; a value that stays 0 longer is ignored,
  // since it would never let the denoiser build up history. Logs the first value and each change
  // between 0 and not 0 (at most 20 lines).
  [[nodiscard]] static bool NoteGameHistoryBlend(
      reshade::api::device* device, const Slot& cb, std::uint64_t dynamic_offset) {
    static constexpr std::uint64_t kBlendOffset = 56u;
    static constexpr float kZero = 1e-4f;
    static std::mutex mutex;
    static float last = -1.f;
    static std::uint32_t zero_run = 0u;
    static std::uint32_t logged = 0u;
    if (!cb.valid || cb.buffer.buffer.handle == 0u) return false;
    float blend = -1.f;
    const auto effective = cb.buffer.offset + dynamic_offset + kBlendOffset;
    const bool read = dlss::mapped_read::ReadGameBuffer(device, cb.buffer.buffer, effective, sizeof(blend), &blend);
    if (!read || !std::isfinite(blend)) return false;
    const std::lock_guard lock(mutex);
    const bool zero = blend <= kZero;
    zero_run = zero ? zero_run + 1u : 0u;
    const bool reset = zero && zero_run <= 3u;
    if (reset && zero_run == 1u) {
      // A cut the camera chain can't see (the game reports no camera motion at a hard cut):
      // the camera-cut check (vulkan_layer.cpp CheckCameraCutReset) checks it too.
      dlss::sssr::g_cut_move_cm.store(0u, std::memory_order_relaxed);
      dlss::sssr::g_cut_turn_deg10.store(0u, std::memory_order_relaxed);
      dlss::sssr::g_cut_source.store(1u, std::memory_order_relaxed);
      dlss::sssr::g_cut_seen_ms.store(dlss::sssr::SteadyNowMs(), std::memory_order_release);
    }
    if (renodx::games::detroitbecomehuman::kTestLogs  // test build only (Dec 3 2026)
        && logged < 20u && (last < 0.f || zero != (last <= kZero))) {
      ++logged;
      Log(reshade::log::level::info,
          std::format("SSR temporal: the game's reflection history weight is {:.3f}{}",
                      blend,
                      reset  ? " (the game drops last frame's reflection: a camera cut)"
                      : zero ? " (stays 0; not used as a reset)"
                             : ""));
    }
    last = blend;
    return reset;
  }
};
