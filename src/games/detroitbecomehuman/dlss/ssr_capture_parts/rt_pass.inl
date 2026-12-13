// ssr_capture.hpp part: RayMarchCallback: the RT reflection pass and its probe. Included at its original place in ssr_capture.hpp (rebuild Phase 4, Dec 13
// 2026: moved unchanged, in the same order; not a standalone header).
#ifdef DETROIT_RT_POC
  // ---- The RT reflection pass (research builds, RtPoc=4) ------------------------------------
  // rt_view 2 (ray traced everywhere): the RT pass in place of the game's ray march; if it cannot
  // run this frame (no scene yet, any failure), SSSR (when on) or the game's ray march runs.
  // rt_view 1 (split): SSSR (when on) or the game's ray march fills the image, then the RT pass
  // redoes the part right of RtPocSplit. Nothing here depends on SSSR being on.
  [[nodiscard]] static Result RtFrame(Context& context, reshade::api::device* device, int rt_view,
                                      bool sssr_on) {
    if (rt_view == 1 && !sssr_on) {
      ClearDenoiseTrace();  // the game's filter keeps both halves comparable
      Result result = {};
      result.post_callback = &PostRt;
      return result;
    }
    Prepared prepared;
    dlss::sssr::FallbackReason reason = dlss::sssr::FallbackReason::kNoMetadata;
    if (!Prepare(context, device, &prepared, &reason)) {
      NoteRtState(0, dlss::sssr::StatusText(dlss::sssr::Status::kGameFallback, reason));
      if (sssr_on) return Fallback(reason);
      ClearDenoiseTrace();
      return {};
    }
    UpdateCacheCamera(prepared.header.view_to_prev);
    if (rt_view == 2) {
      if (RecordRtPass(context, device, prepared, 1u)) {
        Result result = {};
        result.bypass = true;  // the game's own ray march is replaced
        return result;
      }
      if (sssr_on) return RecordSssrPass(context, device, prepared, 0);
      return {};  // the game's ray march (RecordRtPass cleared the denoiser pairing)
    }
    // Split view with SSSR on: SSSR over the whole image (its own compare split is not used
    // here), then the RT pass on the right part. If SSSR refuses, the game's ray march runs alone.
    Result result = RecordSssrPass(context, device, prepared, 0);
    if (result.bypass) (void)RecordRtPass(context, device, prepared, 2u);
    return result;
  }

  // The support pass (Dec 4 2026): Reflections Shown is Game's Own, RT GI / RTAO / RT shadows are on. The reflections
  // are what this hook gives without ray tracing (SSSR's trace in place of the game's ray march, SSSR's compare mode,
  // or the game's ray march); the RT pass then records the scene update, RT GI and the colour memory after them
  // (never before a dispatch of the game's: it binds its own pipelines and sets) and writes no reflection output.
  [[nodiscard]] static Result SupportFrame(Context& context, reshade::api::device* device, bool sssr_on) {
    if (sssr_on && dlss::sssr::g_split_percent.load(std::memory_order_relaxed) <= 0) {
      Prepared prepared;
      dlss::sssr::FallbackReason reason = dlss::sssr::FallbackReason::kNoMetadata;
      if (!Prepare(context, device, &prepared, &reason)) {
        NoteRtState(0, dlss::sssr::StatusText(dlss::sssr::Status::kGameFallback, reason));
        dlss::rt_poc::NoteSupportFrame(0, false);
        return Fallback(reason);
      }
      UpdateCacheCamera(prepared.header.view_to_prev);
      Result result = RecordSssrPass(context, device, prepared, 0);
      if (result.bypass) {
        // The game's dispatch is skipped.
        dlss::rt_poc::NoteSupportFrame(0, RecordRtPass(context, device, prepared, 3u));
      } else {
        result.post_callback = &PostSupportOnly;  // SSSR refused: after the game's ray march (camera already taken)
      }
      return result;
    }
    // The game's ray march runs first (SSSR off, or SSSR's compare mode, which traces after it).
    ClearDenoiseTrace();
    if (!sssr_on) {
      dlss::sssr::g_status.store(static_cast<std::uint32_t>(dlss::sssr::Status::kOff), std::memory_order_relaxed);
    }
    Result result = {};
    result.post_callback = sssr_on ? &PostSupportCompare : &PostSupport;
    return result;
  }

  // After the game's ray march: this frame's camera, then the support pass.
  static void PostSupport(Context& context, const void* /*data*/) {
    if (context.cmd_list == nullptr) return;
    auto* device = context.cmd_list->get_device();
    if (device == nullptr) return;
    Prepared prepared;
    dlss::sssr::FallbackReason reason = dlss::sssr::FallbackReason::kNoMetadata;
    if (!Prepare(context, device, &prepared, &reason)) {
      NoteRtState(0, dlss::sssr::StatusText(dlss::sssr::Status::kGameFallback, reason));
      dlss::rt_poc::NoteSupportFrame(1, false);
      return;
    }
    UpdateCacheCamera(prepared.header.view_to_prev);
    dlss::rt_poc::NoteSupportFrame(1, RecordRtPass(context, device, prepared, 3u));
  }

  // SSSR's compare mode: as PostCompare (SSSR right of its split, after the game's ray march), then the support pass.
  static void PostSupportCompare(Context& context, const void* /*data*/) {
    if (context.cmd_list == nullptr) return;
    auto* device = context.cmd_list->get_device();
    if (device == nullptr) return;
    Prepared prepared;
    dlss::sssr::FallbackReason reason = dlss::sssr::FallbackReason::kNoMetadata;
    if (!Prepare(context, device, &prepared, &reason)) {
      (void)Fallback(reason);
      dlss::rt_poc::NoteSupportFrame(2, false);
      return;
    }
    UpdateCacheCamera(prepared.header.view_to_prev);
    (void)RecordSssrPass(context, device, prepared,
                         std::clamp(dlss::sssr::g_split_percent.load(std::memory_order_relaxed), 0, 95));
    dlss::rt_poc::NoteSupportFrame(2, RecordRtPass(context, device, prepared, 3u));
  }

  // SSSR refused this frame (the camera was taken before it): the support pass after the game's ray march.
  static void PostSupportOnly(Context& context, const void* /*data*/) {
    if (context.cmd_list == nullptr) return;
    auto* device = context.cmd_list->get_device();
    if (device == nullptr) return;
    Prepared prepared;
    dlss::sssr::FallbackReason reason = dlss::sssr::FallbackReason::kNoMetadata;
    dlss::rt_poc::NoteSupportFrame(
        3, Prepare(context, device, &prepared, &reason) && RecordRtPass(context, device, prepared, 3u));
  }

  // Only the RT world camera follows this frame (nothing is traced or replaced): the game's reflections
  // run, the camera chain does not miss the frame's motion.
  static void FollowCameraOnly(Context& context, reshade::api::device* device) {
    Prepared prepared;
    dlss::sssr::FallbackReason reason = dlss::sssr::FallbackReason::kNoMetadata;
    if (Prepare(context, device, &prepared, &reason)) UpdateCacheCamera(prepared.header.view_to_prev);
  }

  // Split view with SSSR off: after the game's ray march.
  static void PostRt(Context& context, const void* /*data*/) {
    if (context.cmd_list == nullptr) return;
    auto* device = context.cmd_list->get_device();
    if (device == nullptr) return;
    Prepared prepared;
    dlss::sssr::FallbackReason reason = dlss::sssr::FallbackReason::kNoMetadata;
    if (!Prepare(context, device, &prepared, &reason)) {
      NoteRtState(0, dlss::sssr::StatusText(dlss::sssr::Status::kGameFallback, reason));
      return;  // the game's full result stays
    }
    UpdateCacheCamera(prepared.header.view_to_prev);
    (void)RecordRtPass(context, device, prepared, 2u);
  }

  // Records the RT pass: mode 1 everywhere (with the RT pass's own denoise setting), mode 2 right of
  // the split (no denoiser of its own: the left side's, if any, covers the image). False = nothing
  // was recorded (the vulkan layer logs why, as "RT reflection pass: record refused").
  [[nodiscard]] static bool RecordRtPass(Context& context, reshade::api::device* device, const Prepared& p,
                                         std::uint32_t mode) {
    dlss::embedded::SssrDispatchInfo info = {};
    info.command_buffer = p.metadata.command_buffer;
    info.game_pipeline_layout = p.metadata.pipeline_layout;
    info.width = p.width;
    info.height = p.height;
    info.groups_x = context.arguments.group_count_x;
    info.groups_y = context.arguments.group_count_y;
    // Mode 1: in place of SSSR's capture (SSGI). Mode 2 (Dec 2): used only when SSSR did not capture this frame
    // (sssr_runtime RecordRt), so RT GI and RT shadows keep the game's normals with SSSR off.
    NormalTargetSize(device, p, &info);
    info.denoise = mode == 1u && dlss::rt_poc::ReflectionDenoise() && p.header.checkerboarded == 0;
    info.rt_mode = mode;
    const bool recorded = dlss::embedded::RecordSssr(info);
    if (mode == 1u) {
      if (recorded && info.denoise) {
        g_denoise_trace_command_buffer.store(p.metadata.command_buffer, std::memory_order_relaxed);
        g_denoise_trace_generation.store(p.metadata.recording_generation, std::memory_order_relaxed);
      } else {
        ClearDenoiseTrace();
      }
    }
    NoteRtState(recorded ? static_cast<int>(mode) : 0, recorded ? nullptr : "the RT pass refused this frame");
    return recorded;
  }

  // Logs each change of the RT pass's state (at most 60 lines): 0 not used, 1 everywhere, 2 split.
  static void NoteRtState(int state, const char* why) {
    static std::atomic_int last = -1;
    static std::atomic_uint32_t logged = 0u;
    if (last.exchange(state, std::memory_order_relaxed) == state
        || logged.fetch_add(1u, std::memory_order_relaxed) >= 60u) {
      return;
    }
    reshade::log::message(
        state == 0 ? reshade::log::level::warning : reshade::log::level::info,
        (std::string("Detroit RT PoC: reflections: RT pass ")
         + (state == 1   ? "running (ray traced everywhere)"
            : state == 2 ? "running (split view, right part)"
            : state == 3 ? "running as the support pass (RT GI / RTAO / RT shadows; the reflections are the game's own)"
                         : std::string("not used: ") + (why != nullptr ? why : "unknown")))
            .c_str());
  }
#endif  // DETROIT_RT_POC

  static void LogProbe(Context& context, reshade::api::device* device) {
    dlss::embedded::CommandRecordingMetadata metadata = {};
    if (!dlss::embedded::GetCommandRecordingMetadata(
            context.cmd_list->get_native(), &metadata)
        || metadata.descriptor_set == 0u) {
      Log(reshade::log::level::warning, "no command recording metadata");
      return;
    }
    auto* data = renodx::utils::data::Get<DeviceData>(device);
    if (data == nullptr) return;
    Table table = {};
    {
      const std::shared_lock lock(data->mutex);
      const auto found = data->tables.find(metadata.descriptor_set);
      if (found == data->tables.end()) {
        Log(reshade::log::level::warning,
            std::format("descriptor set 0x{:X} untracked", metadata.descriptor_set));
        return;
      }
      table = found->second;
    }
    const auto serial = log_count.fetch_add(1u, std::memory_order_relaxed);
    Log(reshade::log::level::info,
        std::format(
            "ray march #{} cmd=0x{:X} set=0x{:X} layout=0x{:X} b52 dyn offset={} "
            "groups={}x{}x{}",
            serial,
            metadata.command_buffer,
            metadata.descriptor_set,
            metadata.pipeline_layout,
            metadata.constants_dynamic_offset,
            context.arguments.group_count_x,
            context.arguments.group_count_y,
            context.arguments.group_count_z));
    for (std::size_t i = 0u; i < kBindings.size(); ++i) {
      Log(reshade::log::level::info,
          std::format(
              "  b{} {}: {}",
              kBindings[i],
              kLabels[i],
              Describe(device, table.slots[i])));
    }
    // Read the b52 header (first projection matrices) to confirm the layout.
    const auto& cb = table.slots[kBindings.size() - 1u];
    if (cb.valid && cb.buffer.buffer.handle != 0u) {
      const auto effective = cb.buffer.offset + metadata.constants_dynamic_offset;
      float values[16] = {};
      const bool read = dlss::mapped_read::ReadGameBuffer(device, cb.buffer.buffer, effective, sizeof(values), values);
      if (read) {
        Log(reshade::log::level::info,
            std::format(
                "  b52 first 16 floats: {} {} {} {} | {} {} {} {} | {} {} {} {} | {} {} {} {}",
                values[0], values[1], values[2], values[3],
                values[4], values[5], values[6], values[7],
                values[8], values[9], values[10], values[11],
                values[12], values[13], values[14], values[15]));
      } else {
        Log(reshade::log::level::info, "  b52 could not be mapped");
      }
    }
  }
