// xegtao_runtime.cpp part: XegtaoRuntime::RecordTrace. Included at its original place in xegtao_runtime.cpp (rebuild Phase 4, Dec 13
// 2026: moved unchanged, in the same order; not a standalone header).
bool XegtaoRuntime::RecordTrace(
    VkCommandBuffer command_buffer,
    const XegtaoGameLayout& game_layout,
    const XegtaoTraceRecordInfo& info) {
  auto& impl = *impl_;
  const std::lock_guard lock(impl.mutex);
  const auto& proc = impl.procedures;
  if (!impl.available || command_buffer == VK_NULL_HANDLE) {
    return impl.Fail("XeGTAO runtime unavailable");
  }
  if (info.depth_width == 0u || info.depth_height == 0u || info.ao_width == 0u
      || info.ao_height == 0u) {
    return impl.Fail("empty XeGTAO trace");
  }
  const int method = xegtao::g_method.load(std::memory_order_relaxed);
  const bool cortao = method == 1;
  const bool vbao = method == 2;
#ifdef DETROIT_RT_POC
  const bool rtao = method == 3;  // research builds: ray-traced AO
#else
  constexpr bool rtao = false;
#endif
  const int quality = std::clamp(xegtao::g_quality.load(std::memory_order_relaxed), 0, 3);
  // AO history (RTAO's since Dec 2; the Temporal Filter's since the Dec 2 2026 evening): usable only when the AO
  // record just before this one ran the history pass; any other record (another method, a declined frame) or a
  // failure below starts it again.
  const bool rtao_history_was_ready = impl.rtao_history_ready;
  impl.rtao_history_ready = false;
  impl.ReleaseRetiredHistory(false);
  // AO Temporal Filter (screen-space methods): its pipeline and images are made before anything is recorded; if
  // they cannot be, the AO runs without it this frame (the error is kept for the log).
  bool ss_history = !rtao && xegtao::g_history.load(std::memory_order_relaxed);
  bool ss_history_first_use = false;
  // CORTAO traces more samples per pixel below native render scale, where its noise
  // shows most (see ssgi::CortaoScaledSampleCount). If the pipeline for the raised
  // count cannot be created, the quality level's own count is used.
  std::uint32_t cortao_samples = 0u;
  if (cortao) {
    const std::uint32_t base_samples =
        std::clamp(xegtao::GetCortaoSampleCount(quality), 1u, ssgi::kCortaoMaxSamples);
    cortao_samples = ssgi::CortaoScaledSampleCount(base_samples, ssgi::FreshUpscalePixelRatio());
    if (!impl.EnsureTracePipelines(game_layout, cortao, vbao, cortao_samples)) {
      if (cortao_samples == base_samples) return false;
      cortao_samples = base_samples;
      if (!impl.EnsureTracePipelines(game_layout, cortao, vbao, cortao_samples)) return false;
    }
  } else if (!impl.EnsureTracePipelines(game_layout, cortao, vbao, 0u)) {
    return false;
  }
  xegtao::g_cortao_samples.store(cortao_samples, std::memory_order_relaxed);

  impl.ReleaseRetired(false);
  const std::size_t slot_index = static_cast<std::size_t>(impl.record_counter % kRingSize);
  auto& slot = impl.slots[slot_index];
  const VkExtent2D depth_extent = {info.depth_width, info.depth_height};
  const VkExtent2D ao_extent = {info.ao_width, info.ao_height};
  if (!slot.valid || slot.depth_extent.width != depth_extent.width
      || slot.depth_extent.height != depth_extent.height
      || slot.ao_extent.width != ao_extent.width || slot.ao_extent.height != ao_extent.height
      || (cortao && !slot.has_cortao) || (ss_history && !slot.ao_transfer)) {
    if (slot.valid) {
      // The old slot may still be read by frames in flight: retire, don't destroy.
      impl.retired.push_back({slot, impl.record_counter});
      slot = {};
    }
    if (!impl.CreateSlot(depth_extent, ao_extent, cortao, ss_history, &slot)) return false;
  }
  if (ss_history) {
    if (!impl.EnsureAoHistoryPipeline(game_layout) || !impl.EnsureRtaoHistory(ao_extent)) {
      ss_history = false;
      xegtao::g_history_error.store(impl.last_error, std::memory_order_relaxed);
    } else {
      ss_history_first_use = !impl.rtao_history.used;
    }
  }

#ifdef DETROIT_RT_POC
  // RTAO: this frame's ray-traced scene slot. Taken even when it cannot be traced yet (nothing built,
  // first frames), so the scene is built at this pass and the SSR pass of the frame reuses it.
  VkDescriptorSet rtao_scene = VK_NULL_HANDLE;
  bool rtao_history_on = false;
  bool rtao_history_first_use = false;
  if (rtao) {
    // The last finished ray-traced scene (the previous frame's: this pass runs on the async compute
    // queue, the scene is built on the graphics queue). Its per-frame block (binding 19, the CORTAO
    // constants' place) is zeroed now and filled when the game submits this command buffer.
    static_assert(rt_poc::kAoParamsBytes <= kBinding19Bytes);
    rt_poc::AoSceneInfo scene;
    const bool traceable = rt_poc::TakeAoScene(
        command_buffer, static_cast<std::byte*>(slot.params_mapped) + kCortaoParamsOffset, &scene);
    if (!impl.EnsureRtaoPipeline(game_layout, scene.set_layout)) return false;
    if (!traceable || scene.set == VK_NULL_HANDLE) {
      return impl.Fail("RTAO: no finished ray-traced scene yet (the game's AO is used)");
    }
    // The history images (set 3 is bound in every RTAO frame, history on or off).
    if (!impl.EnsureRtaoHistory(ao_extent)) return false;
    rtao_scene = scene.set;
    const int history_live = xegtao::g_rtao_history_live.load(std::memory_order_relaxed);
    rtao_history_on = history_live >= 0 ? history_live == 1 : rt_poc::AoHistoryEnabled();
    rtao_history_first_use = !impl.rtao_history.used;
  }
#endif

  // ---- Everything fallible is done; from here on only commands are recorded. ----
  const gpu_crash::Scope crash_mark(command_buffer, rtao ? gpu_crash::Pass::kRtAo : gpu_crash::Pass::kAoTrace);
  xegtao::Constants constants = info.constants;
  const auto frame_index = static_cast<std::uint32_t>(impl.record_counter % 64u);
  constants.quality[3] = static_cast<float>(frame_index);
  if (cortao || vbao || rtao) {
    // CORTAO, GT-VBAO and RTAO are physically based: Strength 100% is a power of 1, not XeGTAO's 2.2.
    constants.gtao[2] = xegtao::kCortaoFinalPower
                        * std::clamp(xegtao::g_strength.load(std::memory_order_relaxed), 0.f, 3.f);
  }
#ifdef DETROIT_RT_POC
  if (rtao) {
    // Rays per pixel (Low 1, Medium 2, High 3, Ultra 4; RtPocAoRays overrides; RTAO test 2: Ultra's 8 rays,
    // each traced twice, cost ~20 ms in the hallway) and the near distances (m) for static scenery and for
    // moving objects (a frame behind).
    // With the RTAO history (Dec 2) one ray per pixel at every level, as Microsoft's and Kickstart RT's RTAO;
    // the history averages the noise over frames.
    constexpr std::array<float, 4u> kRays = {1.f, 2.f, 3.f, 4.f};
    const int live_rays = std::clamp(xegtao::g_rtao_rays_live.load(std::memory_order_relaxed), 0, 16);
    const int override_rays = live_rays > 0 ? live_rays : rt_poc::AoRaysOverride();
    constants.quality[0] = override_rays > 0 ? static_cast<float>(override_rays)
                           : rtao_history_on ? 1.f
                                             : kRays[static_cast<std::size_t>(quality)];
    constants.quality[1] = rt_poc::AoNearIgnore();
    constants.split[2] = rt_poc::AoMovingNearIgnore();
    constants.split[3] = static_cast<float>(std::clamp(xegtao::g_rtao_test_mask.load(std::memory_order_relaxed), 0, 3));
    // The runtime's words of RtaoFrame's history (bytes 116-127; rt_poc writes 0-115 at the submit): the
    // history images hold the previous AO frame's output, the history is on, most frames accumulated.
    const std::array<std::uint32_t, 3u> history_words = {
        rtao_history_on && rtao_history_was_ready && impl.rtao_history.used ? 1u : 0u,
        rtao_history_on ? 1u : 0u, rt_poc::AoHistoryFrames()};
    std::memcpy(static_cast<std::byte*>(slot.params_mapped) + kCortaoParamsOffset + 116u, history_words.data(),
                sizeof(history_words));
    // The ray probe (RtaoFrame.probe, bytes 128-143; test builds): on, the AO pixel, this record's block. Always
    // written, so an earlier AO method's words there (the Temporal Filter's step) never read as a probe.
    std::array<std::uint32_t, 4u> probe_words = {};
#ifdef DETROIT_TEST_TOOLS
    const float probe_x = xegtao::g_rtao_probe_x.load(std::memory_order_relaxed);
    const float probe_y = xegtao::g_rtao_probe_y.load(std::memory_order_relaxed);
    if (probe_x >= 0.f && probe_y >= 0.f && ao_extent.width != 0u && ao_extent.height != 0u) {
      probe_words = {1u,
                     std::min(static_cast<std::uint32_t>(probe_x * static_cast<float>(ao_extent.width)),
                              ao_extent.width - 1u),
                     std::min(static_cast<std::uint32_t>(probe_y * static_cast<float>(ao_extent.height)),
                              ao_extent.height - 1u),
                     static_cast<std::uint32_t>(impl.record_counter % kRtaoStatsBlocks)};
    }
#endif
    static_assert(128u + sizeof(probe_words) <= kBinding19Bytes);
    std::memcpy(static_cast<std::byte*>(slot.params_mapped) + kCortaoParamsOffset + 128u, probe_words.data(),
                sizeof(probe_words));
    // RTAO options (RtaoFrame.options, bytes 144-159; Dec 5 2026): x = skip back-facing triangles (default 1; test
    // word "aoback"). Always written (0 = hits on either side occlude, the rule before). y = leave out remembered objects
    // (default 1; xegtao::g_rtao_ghosts 0, test word "aoghosts").
    const std::array<std::uint32_t, 4u> option_words = {
        xegtao::g_rtao_back_faces.load(std::memory_order_relaxed) == 1 ? 1u : 0u,
        // Item 28 (Dec 12 2026, root C): left out only while the remembered objects were placed with the chained camera.
        xegtao::g_rtao_ghosts.load(std::memory_order_relaxed) == 0 && rt_poc::GhostWorkaroundsNeeded() ? 1u : 0u,
        xegtao::g_rtao_screen_check.load(std::memory_order_relaxed) == 1 ? 1u : 0u, 0u};  // z: hidden-hit check
    static_assert(144u + sizeof(option_words) <= kBinding19Bytes);
    std::memcpy(static_cast<std::byte*>(slot.params_mapped) + kCortaoParamsOffset + 144u, option_words.data(),
                sizeof(option_words));
    impl.CollectRtaoStats(impl.record_counter);
  }
#endif
  std::memcpy(slot.params_mapped, &constants, sizeof(constants));
  if (cortao) {
    const auto cortao_constants = BuildCortaoConstants(constants, frame_index);
    std::memcpy(static_cast<std::byte*>(slot.params_mapped) + kCortaoParamsOffset,
                &cortao_constants, sizeof(cortao_constants));
  }
  if (ss_history) {
    // AO Temporal Filter: the camera step (detroit_ao_history AoStep at binding 19 + kAoStepOffset) and whether the
    // history images hold the previous AO frame (the record just before this one ran the filter, same images).
    const bool usable = info.camera_step_valid && rtao_history_was_ready && impl.rtao_history.used;
    const std::array<std::uint32_t, 4u> step_info = {usable ? 1u : 0u, 0u, 1u, xegtao::kHistoryMaxFrames};
    auto* step = static_cast<std::byte*>(slot.params_mapped) + kCortaoParamsOffset + kAoStepOffset;
    std::memcpy(step, info.camera_step.data(), sizeof(float) * 12u);
    std::memcpy(step + 48, step_info.data(), sizeof(step_info));
    (usable ? xegtao::g_history_runs : xegtao::g_history_restarts).fetch_add(1u, std::memory_order_relaxed);
    impl.CollectRtaoStats(impl.record_counter);
  }
  ++impl.record_counter;

  // GPU time of this slot's previous trace + resolve (read without waiting).
  const bool timing = slot.query_pool != VK_NULL_HANDLE;
  if (timing && slot.trace_timed && slot.resolve_timed) {
    std::array<std::uint64_t, 4u> timestamps = {};
    if (proc.get_query_pool_results(
            impl.device, slot.query_pool, 0u, 4u, sizeof(timestamps), timestamps.data(),
            sizeof(std::uint64_t), VK_QUERY_RESULT_64_BIT)
            == VK_SUCCESS
        && timestamps[1u] > timestamps[0u] && timestamps[3u] > timestamps[2u]) {
      const double ms =
          static_cast<double>((timestamps[1u] - timestamps[0u]) + (timestamps[3u] - timestamps[2u]))
          * impl.timestamp_period_ns * 1e-6;
      if (ms < 100.0) {
        const float previous = xegtao::g_gpu_time_ms.load(std::memory_order_relaxed);
        xegtao::g_gpu_time_ms.store(
            previous > 0.f ? previous * 0.9f + static_cast<float>(ms) * 0.1f
                           : static_cast<float>(ms),
            std::memory_order_relaxed);
      }
    }
  }
  slot.trace_timed = false;
  slot.resolve_timed = false;
  if (timing) proc.cmd_reset_query_pool(command_buffer, slot.query_pool, 0u, 4u);

  // All private images are rewritten in full: discard their old contents, and
  // wait for any earlier compute reads of them (previous frames' denoise).
  std::array<VkImageMemoryBarrier, 4u> acquire = {{
      {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
       VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
       VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
       VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
       VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, slot.depth.image,
       {VK_IMAGE_ASPECT_COLOR_BIT, 0u, kDepthMips, 0u, 1u}},
      {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
       VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
       VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
       VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
       VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, slot.ao.image,
       {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u}},
      {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
       VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
       VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
       VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
       VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, slot.edges.image,
       {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u}},
  }};
  std::uint32_t acquire_count = 3u;
  if (cortao) {
    acquire[acquire_count++] = {
        VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
        VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, slot.packed.image,
        {VK_IMAGE_ASPECT_COLOR_BIT, 0u, kPackedMips, 0u, 1u}};
  }
  const VkMemoryBarrier pass_barrier = {
      VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT,
      VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
  proc.cmd_pipeline_barrier(
      command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
      0u, 0u, nullptr, 0u, nullptr, acquire_count, acquire.data());
  if (timing) {
    proc.cmd_write_timestamp(
        command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, slot.query_pool, 0u);
  }
  const auto groups = [](std::uint32_t size, std::uint32_t tile) { return (size + tile - 1u) / tile; };

  // Depth MIPs <- the game's depth (read through the HBAO's still-bound set 0).
  proc.cmd_bind_pipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, impl.prefilter_pipeline);
  proc.cmd_bind_descriptor_sets(
      command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, impl.trace_layout.layout, 1u, 1u,
      &slot.set, 0u, nullptr);
  proc.cmd_dispatch(
      command_buffer, groups(info.depth_width, kPrefilterTile),
      groups(info.depth_height, kPrefilterTile), 1u);
  proc.cmd_pipeline_barrier(
      command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
      0u, 1u, &pass_barrier, 0u, nullptr, 0u, nullptr);

  if (cortao) {
    // CORTAO prepass (packed linear depth + normal chain), then its main pass. Both
    // run at the AO resolution; the main pass writes the same visibility and edge
    // images the XeGTAO main pass does, so the denoise below is shared.
    proc.cmd_bind_pipeline(
        command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, impl.cortao_prepass_pipeline);
    proc.cmd_dispatch(
        command_buffer, groups(info.ao_width, kGroupSize), groups(info.ao_height, kGroupSize), 1u);
    proc.cmd_pipeline_barrier(
        command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0u, 1u, &pass_barrier, 0u, nullptr, 0u, nullptr);
    proc.cmd_bind_pipeline(
        command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE,
        impl.cortao_main_pipelines[cortao_samples]);
    proc.cmd_dispatch(
        command_buffer, groups(info.ao_width, kCortaoGroupSize),
        groups(info.ao_height, kCortaoGroupSize), 1u);
  } else if (rtao) {
#ifdef DETROIT_RT_POC
    // RTAO main pass (same set-1 bindings and outputs as GT-VBAO). The scene's top level was built on the
    // graphics queue last frame (ordered before this compute work by the game's semaphore; the barrier
    // also covers a scene built on this queue).
    const VkMemoryBarrier as_barrier = {
        VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
        VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_SHADER_READ_BIT};
    proc.cmd_pipeline_barrier(
        command_buffer, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0u, 1u, &as_barrier, 0u, nullptr, 0u, nullptr);
    // RTAO history (Dec 2): the last AO pass's history writes (earlier on this queue) -> this pass; the
    // images' first use moves them out of UNDEFINED (their contents are never read before written: the
    // history counts as empty then).
    auto& history = impl.rtao_history;
    {
      const VkMemoryBarrier history_barrier = {
          VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT,
          VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
      std::array<VkImageMemoryBarrier, 3u> first_use = {};
      const std::array<VkImage, 3u> images = {history.raw.image, history.cache[0].image, history.cache[1].image};
      for (std::size_t i = 0u; i < images.size(); ++i) {
        first_use[i] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0u,
                        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                        VK_IMAGE_LAYOUT_GENERAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, images[i],
                        {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u}};
      }
      proc.cmd_pipeline_barrier(
          command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0u, 1u,
          &history_barrier, 0u, nullptr, rtao_history_first_use ? static_cast<std::uint32_t>(first_use.size()) : 0u,
          first_use.data());
      history.used = true;
    }
    proc.cmd_bind_pipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, impl.rtao_pipeline);
    const std::array<VkDescriptorSet, 3u> sets = {slot.set, rtao_scene, history.sets[impl.rtao_history_parity]};
    proc.cmd_bind_descriptor_sets(
        command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, impl.rtao_layout, 1u,
        static_cast<std::uint32_t>(sets.size()), sets.data(), 0u, nullptr);
    proc.cmd_dispatch(
        command_buffer, groups(info.ao_width, kGroupSize), groups(info.ao_height, kGroupSize), 1u);
    if (rtao_history_on) {
      // The raw visibility -> the history pass, which writes the AO (and the next frame's history).
      proc.cmd_pipeline_barrier(
          command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
          0u, 1u, &pass_barrier, 0u, nullptr, 0u, nullptr);
      proc.cmd_bind_pipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, impl.rtao_history_pipeline);
      proc.cmd_dispatch(
          command_buffer, groups(info.ao_width, kGroupSize), groups(info.ao_height, kGroupSize), 1u);
      impl.rtao_history_parity ^= 1u;
      impl.rtao_history_ready = true;
    }
#endif
  } else {
    // XeGTAO or GT-VBAO main pass at the AO resolution (same bindings and outputs).
    proc.cmd_bind_pipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                           vbao ? impl.vbao_pipeline : impl.main_pipeline);
    proc.cmd_dispatch(
        command_buffer, groups(info.ao_width, kGroupSize), groups(info.ao_height, kGroupSize), 1u);
  }

  if (ss_history) {
    // AO Temporal Filter (Dec 2 2026 evening): the main pass's AO is copied to the history's raw image (the filter
    // reads a 9x9 neighbourhood of it, so it cannot read and write one image), then the filter writes the slot's AO
    // image (which the denoise reads) and the next frame's history.
    auto& history = impl.rtao_history;
    std::array<VkImageMemoryBarrier, 4u> before = {};
    std::uint32_t before_count = 0u;
    before[before_count++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT,
                              VK_ACCESS_TRANSFER_READ_BIT, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
                              VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, slot.ao.image,
                              {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u}};
    if (ss_history_first_use) {
      // First use: out of UNDEFINED (never read before written: the history counts as empty then).
      for (const VkImage image : {history.raw.image, history.cache[0].image, history.cache[1].image}) {
        before[before_count++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0u,
                                  VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT
                                      | VK_ACCESS_SHADER_WRITE_BIT,
                                  VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, VK_QUEUE_FAMILY_IGNORED,
                                  VK_QUEUE_FAMILY_IGNORED, image, {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u}};
      }
      history.used = true;
    } else {
      // The last filter pass read the raw image (earlier on this queue) -> this copy writes it.
      before[before_count++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_READ_BIT,
                                VK_ACCESS_TRANSFER_WRITE_BIT, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
                                VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, history.raw.image,
                                {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u}};
    }
    proc.cmd_pipeline_barrier(
        command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0u, 0u, nullptr, 0u, nullptr,
        before_count, before.data());
    const VkImageCopy region = {{VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u}, {0, 0, 0},
                                {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u}, {0, 0, 0},
                                {info.ao_width, info.ao_height, 1u}};
    proc.cmd_copy_image(command_buffer, slot.ao.image, VK_IMAGE_LAYOUT_GENERAL, history.raw.image,
                        VK_IMAGE_LAYOUT_GENERAL, 1u, &region);
    // The copy (raw written, the slot's AO read) and the last filter pass's history writes -> the filter.
    const VkMemoryBarrier filter_barrier = {
        VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
    proc.cmd_pipeline_barrier(
        command_buffer, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0u, 1u, &filter_barrier, 0u, nullptr, 0u, nullptr);
    proc.cmd_bind_pipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, impl.ao_history_pipeline);
    const std::array<VkDescriptorSet, 2u> sets = {slot.set, history.sets[impl.rtao_history_parity]};
    proc.cmd_bind_descriptor_sets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, impl.ao_history_layout, 1u,
                                  static_cast<std::uint32_t>(sets.size()), sets.data(), 0u, nullptr);
    proc.cmd_dispatch(
        command_buffer, groups(info.ao_width, kGroupSize), groups(info.ao_height, kGroupSize), 1u);
    impl.rtao_history_parity ^= 1u;
    impl.rtao_history_ready = true;
  }

  if (timing) {
    proc.cmd_write_timestamp(
        command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, slot.query_pool, 1u);
    slot.trace_timed = true;
  }
  impl.pending = {command_buffer, slot_index, ao_extent, true};
  return true;
}

