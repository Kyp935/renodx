// Impl: denoiser views and the pass recording.
// Part of sssr_runtime.cpp: included at its original place inside it (rebuild Phase 2, Dec 11 2026: the code
// was moved unchanged, in the same order; not a standalone header).

  // This frame's denoiser images into the slot's set (bindings 9-21; see the Denoise comment for
  // which parity each binding gets). The slot is not in flight any more (ring of kRingSize
  // records), and its set is not bound yet in this command buffer.
  void WriteDenoiseViews(Slot& slot) {
    const auto& dn = denoise;
    const std::uint32_t p = dn.parity;
    const std::uint32_t q = 1u - p;
    const std::array<VkImageView, 13u> views = {
        dn.guide[p].view,    dn.depth[p].view,    dn.guide[q].view,  dn.depth[q].view,
        dn.radiance[q].view, dn.stats[q].view,    dn.reprojected.view, dn.average.view,
        dn.average.view,     dn.stats[p].view,    dn.radiance[q].view, dn.stats[q].view,
        dn.radiance[p].view};
    if (views == slot.denoise_views) return;
    constexpr VkDescriptorType kStorage = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    constexpr VkDescriptorType kSampled = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    // Float history is read bilinearly; the integer stats image with the nearest sampler.
    const std::array<VkDescriptorType, 13u> types = {
        kStorage, kStorage, kSampled, kSampled, kSampled, kSampled, kStorage,
        kStorage, kSampled, kStorage, kStorage, kStorage, kStorage};
    const std::array<VkSampler, 13u> samplers = {
        VK_NULL_HANDLE, VK_NULL_HANDLE, linear_sampler, linear_sampler,
        linear_sampler, sampler, VK_NULL_HANDLE, VK_NULL_HANDLE,
        linear_sampler, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
    std::array<VkDescriptorImageInfo, 13u> images = {};
    std::array<VkWriteDescriptorSet, 13u> writes = {};
    for (std::uint32_t index = 0u; index < 13u; ++index) {
      images[index] = {samplers[index], views[index], VK_IMAGE_LAYOUT_GENERAL};
      writes[index] = {
          VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, slot.trace_set, 9u + index, 0u, 1u,
          types[index], &images[index], nullptr, nullptr};
    }
    procedures.update_descriptor_sets(device, 13u, writes.data(), 0u, nullptr);
    slot.denoise_views = views;
  }

  // First use of the denoiser images: to GENERAL.
  void InitDenoiseLayouts(VkCommandBuffer command_buffer) {
    if (denoise.initialized) return;
    const auto& dn = denoise;
    const std::array<VkImage, 10u> denoise_images = {
        dn.guide[0].image, dn.guide[1].image, dn.depth[0].image, dn.depth[1].image,
        dn.radiance[0].image, dn.radiance[1].image, dn.stats[0].image, dn.stats[1].image,
        dn.reprojected.image, dn.average.image};
    std::array<VkImageMemoryBarrier, 10u> init = {};
    for (std::size_t index = 0u; index < init.size(); ++index) {
      init[index] = {
          VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0u,
          VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
          VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
          VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, denoise_images[index],
          {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u}};
    }
    procedures.cmd_pipeline_barrier(
        command_buffer, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0u, 0u, nullptr, 0u, nullptr, static_cast<std::uint32_t>(init.size()), init.data());
    denoise.initialized = true;
  }

#ifdef DETROIT_RT_POC
  // ---- The RT reflection pass (RtPoc=4) ----------------------------------------------
  // rt_mode 1: ray traced everywhere, in place of the game's SSR ray march. rt_mode 2: split view,
  // after SSSR's or the game's trace in this command buffer (pixels left of the split are kept).
  // Only RT parts run: no reflection cache, no hi-Z pyramid, no SSSR trace, none of SSSR's
  // settings. Shared plumbing: set 1's layout, the normal capture for SSGI (mode 1) and the
  // denoiser (mode 1, with the RT pass's own denoise setting; in split view the left side's
  // denoiser, if any, covers the whole image). Called under the mutex. False = nothing recorded
  // but a timestamp (no binding changed): the caller falls back.
  bool RecordRt(VkCommandBuffer command_buffer, const SssrGameLayout& game_layout, const SssrRecordInfo& info) {
    namespace rt = renodx::games::detroitbecomehuman::dlss::rt_poc;
    const auto& proc = procedures;
    const bool full = info.rt_mode == 1u;
    // rt_mode 3 (Dec 4 2026, the author: "all features need to run independent of each other"): the support pass. The
    // reflections show the game's own (or SSSR's), RT GI / RTAO / RT shadows are on: the scene update, RT GI and the
    // colour memory run, the reflection trace does not, and the reflection outputs and denoiser are left alone.
    const bool support = info.rt_mode == 3u;
    if (rt_trace_failed) return Fail("the RT reflection pass's pipeline could not be created");
    if (!EnsurePipelines(game_layout)) return false;
    ReleaseRetired(false);

    // The trace's layout (rt_poc's: game set 0, our set 1, the scene's set 2) and pipeline.
    rt::ReflectionTraceInfo rt_info;
    rt_info.set0_layout = game_layout.set0_layout;
    rt_info.set1_layout = set1_layout;
    rt_info.push_ranges = game_layout.push_constant_ranges.data();
    rt_info.push_range_count = game_layout.push_constant_range_count;
    rt_info.width = info.width;
    rt_info.height = info.height;
    const VkPipelineLayout rt_layout = rt::ReflectionPipelineLayout(rt_info);
    if (rt_layout == VK_NULL_HANDLE) return Fail("the RT reflection pass's layout is not available");
    const std::size_t variant = full ? 1u : 0u;
    const std::int32_t split = full ? 0 : std::clamp(rt::ReflectionSplitPercent(), 0, 100);
    auto& pipeline = rt_trace_pipelines[variant];
    if (!support && (pipeline == VK_NULL_HANDLE || rt_trace_layouts[variant] != rt_layout)) {
      pipeline = VK_NULL_HANDLE;  // an old one may be in flight: kept
      if (!CreatePipeline(kRtReflectSpirv, &pipeline, split, rt_layout)) {
        rt_trace_failed = true;
        pipeline = VK_NULL_HANDLE;
        return false;  // last_error says why
      }
      rt_trace_layouts[variant] = rt_layout;
    }
    // The colour memory: the reflections' option ("Colour Memory"), and always with RT GI on (Dec 4 2026: its rays take
    // colours from it, so RT GI does not depend on a reflections option).
    const bool memory_wanted = (rt::ReflectionMemoryEnabled() && !support) || rt::GiEnabled();
    // The colour memory fill. Not fatal: without it the pass runs and the memory stays as it is.
    if (memory_wanted && !rt_memory_failed
        && (rt_memory_pipeline == VK_NULL_HANDLE || rt_memory_layout != rt_layout)) {
      rt_memory_pipeline = VK_NULL_HANDLE;  // an old one may be in flight: kept
      if (CreatePipeline(kRtMemoryFillSpirv, &rt_memory_pipeline, -1, rt_layout)) {
        rt_memory_layout = rt_layout;
      } else {
        rt_memory_failed = true;
        rt_memory_pipeline = VK_NULL_HANDLE;
      }
    }
    // Its resolve (averaging). Not fatal either: without it the fill blends each sample directly.
    if (memory_wanted && rt::ReflectionMemoryAverage() && !rt_resolve_failed
        && (rt_resolve_pipeline == VK_NULL_HANDLE || rt_resolve_layout != rt_layout)) {
      rt_resolve_pipeline = VK_NULL_HANDLE;  // an old one may be in flight: kept
      if (CreatePipeline(kRtMemoryResolveSpirv, &rt_resolve_pipeline, -1, rt_layout)) {
        rt_resolve_layout = rt_layout;
      } else {
        rt_resolve_failed = true;
        rt_resolve_pipeline = VK_NULL_HANDLE;
      }
    }
    // RT GI (Dec 2). Not fatal: without it there is no RT GI. Specialization constant 0: rays | divisor << 8.
    if (rt::GiAvailable() && !rt_gi_failed && (rt_gi_pipeline == VK_NULL_HANDLE || rt_gi_layout != rt_layout)) {
      rt_gi_pipeline = VK_NULL_HANDLE;  // an old one may be in flight: kept
      const auto gi_spec = static_cast<std::int32_t>(rt::GiRays() | (rt::GiDivisor() << 8u));
      if (CreatePipeline(kRtGiSpirv, &rt_gi_pipeline, gi_spec, rt_layout)) {
        rt_gi_layout = rt_layout;
      } else {
        rt_gi_failed = true;
        rt_gi_pipeline = VK_NULL_HANDLE;
      }
    }

    const std::size_t slot_index = static_cast<std::size_t>(rt_slot_counter % kRingSize);
    auto& slot = rt_slots[slot_index];
    const VkExtent2D base = {info.width, info.height};
    if (!slot.valid || slot.base_extent.width != base.width || slot.base_extent.height != base.height) {
      if (slot.valid) {
        // The old slot may still be read by frames in flight: retire, don't destroy.
        retired.push_back({slot, record_counter});
        slot = {};
      }
      if (!CreateSlot(base, &slot, false)) return false;
    }
    const bool capture_normals =
        (full || !sssr_captured_normals) && PrepareNormalCapture(info.normal_width, info.normal_height);
    sssr_captured_normals = false;
    // Ray traced everywhere: the denoiser images as the RT pass's setting wants them. Split view:
    // whatever the left side set up this frame (the guide bindings only need valid images).
    if (full ? !PrepareDenoise(base, info.denoise) : (!denoise.valid && !PrepareDenoise(base, false))) {
      return false;
    }

    // ---- Fallible on the CPU is done. The scene update comes first: if there is no scene yet,
    // nothing but a timestamp has been recorded and the caller falls back. ----
    const bool timing = slot.query_pool != VK_NULL_HANDLE;
    if (timing && slot.timing_pending) {
      // 0 start, 1 after the scene update, 2 after the normal capture, 3 end of the trace.
      std::array<std::uint64_t, 4u> stamps = {};
      if (proc.get_query_pool_results(
              device, slot.query_pool, 0u, 4u, sizeof(stamps), stamps.data(), sizeof(std::uint64_t),
              VK_QUERY_RESULT_64_BIT)
              == VK_SUCCESS
          && stamps[3u] > stamps[0u]) {
        // The scene update and the trace, as the label has shown since the first tests.
        rt::NoteTraceTime(static_cast<double>(stamps[3u] - stamps[0u]) * timestamp_period_ns * 1e-6);
      }
      if (slot.gi_timed) {
        std::array<std::uint64_t, 2u> gi_stamps = {};
        if (proc.get_query_pool_results(
                device, slot.query_pool, 6u, 2u, sizeof(gi_stamps), gi_stamps.data(), sizeof(std::uint64_t),
                VK_QUERY_RESULT_64_BIT)
                == VK_SUCCESS
            && gi_stamps[1u] > gi_stamps[0u]) {
          rt::NoteGiTime(static_cast<double>(gi_stamps[1u] - gi_stamps[0u]) * timestamp_period_ns * 1e-6);
        }
      }
      slot.timing_pending = false;
      slot.denoise_timed = false;
      slot.gi_timed = false;
    }
    if (timing) {
      proc.cmd_reset_query_pool(command_buffer, slot.query_pool, 0u, kTimestampCount);
      proc.cmd_write_timestamp(command_buffer, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, slot.query_pool, 0u);
    }
    // This frame's camera (the RT world space): the scene's ghost scenery and the parameters below.
    const std::uint64_t now_ms = sssr::SteadyNowMs();
    sssr::CameraMatrices camera = {};
    const bool camera_valid = sssr::CopyCamera(&camera, now_ms);
    if (camera_valid) {
      rt_info.inv_view = camera.inv_view;
      rt_info.view = camera.view;
    }
    VkDescriptorSet scene_set = VK_NULL_HANDLE;
    if (!rt::RecordReflectionScene(command_buffer, rt_info, &scene_set) || scene_set == VK_NULL_HANDLE) {
      // This command buffer reset the slot's queries: the next record takes the next slot.
      ++rt_slot_counter;
      return Fail("no ray-tracing scene for this frame yet");
    }

    // Cubemap aiming: the aim variant with this frame's cubemap pass bound as set 3. Without it
    // (aiming off, no capture this frame, any failure) the plain pipeline runs.
    VkPipeline bound_pipeline = pipeline;
    VkPipelineLayout bound_layout = rt_layout;
    VkDescriptorSet aim_set = VK_NULL_HANDLE;
    std::array<std::uint32_t, 3> aim_dynamic = {};
    rt::ReflectionAim aim;
    if (!support && !rt_aim_failed && rt::ReflectionAimForFrame(&aim)) {
      const VkPipelineLayout aim_layout = rt::ReflectionAimPipelineLayout(rt_info, aim.set_layout);
      if (aim_layout != VK_NULL_HANDLE) {
        auto& aim_pipeline = rt_aim_pipelines[variant];
        if (aim_pipeline == VK_NULL_HANDLE || rt_aim_layouts[variant] != aim_layout) {
          aim_pipeline = VK_NULL_HANDLE;  // an old one may be in flight: kept
          if (CreatePipeline(kRtReflectAimSpirv, &aim_pipeline, split, aim_layout)) {
            rt_aim_layouts[variant] = aim_layout;
          } else {
            rt_aim_failed = true;
            aim_pipeline = VK_NULL_HANDLE;
          }
        }
        if (aim_pipeline != VK_NULL_HANDLE) {
          bound_pipeline = aim_pipeline;
          bound_layout = aim_layout;
          aim_set = aim.set;
          for (std::size_t i = 0u; i < 3u; ++i) aim_dynamic[i] = aim.dynamic[i];
        }
      }
    }

    // See-through leaves (Dec 8 2026): the same trace with the game's bindless set as set 4 (its alpha-tested objects
    // are non-opaque in the scene; the trace samples their cut-out textures). Without the game's set yet, or on any
    // failure, the trace above runs (it treats them as opaque).
    VkDescriptorSet leaf_set = VK_NULL_HANDLE;
    std::uint32_t leaf_dynamic = 0u;
    std::array<std::uint32_t, 16> leaf_offsets = {};
    rt::LeafBinding leaf;
    rt::LeafBinding leaf_cut;  // its set 5 part (cut_set / cut_layout / cut offsets), when the leaf trace runs
    if (!support && !rt_leaf_failed && rt::LeafSetForFrame(&leaf)) {
      const bool aimed = aim_set != VK_NULL_HANDLE;
      const VkPipelineLayout leaf_layout =
          rt::ReflectionLeafPipelineLayout(rt_info, aimed ? aim.set_layout : VK_NULL_HANDLE, leaf.layout, leaf.cut_layout);
      if (leaf_layout != VK_NULL_HANDLE) {
        // RT review 10: one pipeline per layout, made once.
        VkPipeline& leaf_pipeline =
            LayoutPipeline(leaf_layout, (aimed ? 1u : 0u) | (variant != 0u ? 8u : 0u) | (leaf.no_gi ? 16u : 0u));
        if (leaf_pipeline == VK_NULL_HANDLE) {
          // Dec 10 2026: a set 4 without the game's GI bindings takes the RT_NO_GAME_GI variant.
          const bool made =
              leaf.no_gi ? (aimed ? CreatePipeline(kRtReflectAimLeafNoGiSpirv, &leaf_pipeline, split, leaf_layout)
                                  : CreatePipeline(kRtReflectLeafNoGiSpirv, &leaf_pipeline, split, leaf_layout))
                         : (aimed ? CreatePipeline(kRtReflectAimLeafSpirv, &leaf_pipeline, split, leaf_layout)
                                  : CreatePipeline(kRtReflectLeafSpirv, &leaf_pipeline, split, leaf_layout));
          if (!made) {
            rt_leaf_failed = true;
            leaf_pipeline = VK_NULL_HANDLE;
            rt::LogText("leaves: the see-through leaves trace could not be created; the plain trace runs");
          }
        }
        if (leaf_pipeline != VK_NULL_HANDLE) {
          bound_pipeline = leaf_pipeline;
          bound_layout = leaf_layout;
          leaf_set = leaf.set;
          leaf_dynamic = leaf.dynamic_count;
          leaf_offsets = leaf.offsets;
          leaf_cut = leaf;  // set 5 (Dec 9 2026)
        }
      }
    }

    // Denoiser state (ray traced everywhere only). The history must be the RT pass's own.
    bool denoise_active = false;
    bool denoise_history = false;
    if (full) {
      // A trace with the guide whose denoiser never ran leaves the history more than a frame old.
      if (denoise_pending.valid) denoise_history_valid = false;
      denoise_pending = {};
      const bool denoise_reset = sssr::g_denoise_reset_request.exchange(false, std::memory_order_acq_rel);
      denoise_active = info.denoise && denoise.extent.width == base.width && denoise.extent.height == base.height;
      denoise_history = denoise_active && denoise_history_valid && denoise_history_rt && denoise.initialized
                        && !denoise_reset && now_ms - denoise_last_ms <= sssr::GapLimitMs(kDenoiseMaxGapMs)
                        && denoise_history_cache_space == camera_valid;
    }

    // Parameters: the RT pass's own settings, in sssr::Constants' layout (fields the RT shader and
    // the denoiser read; the rest stay 0).
    sssr::Constants constants = {};
    constants.trace[2] = static_cast<float>(rt::ReflectionRays());
    constants.trace[3] = static_cast<float>(rt::ReflectionWhyOverlay());  // debug view, or the why map after a load
    constants.extra[1] = rt::ReflectionIntensity();
    constants.extra[3] = rt::ReflectionUnflagged() ? 1.f : 0.f;
    std::memcpy(constants.inv_view, camera.inv_view, sizeof(constants.inv_view));
    std::memcpy(constants.view, camera.view, sizeof(constants.view));
    // Native RT step 2 (Dec 8 2026): the RT reflect shader never read .view; it now carries the material shading
    // constants (sun direction and colour, the fitted scale; rt::MaterialShadingConstants).
    rt::MaterialShadingConstants(constants.view);
    constants.denoise[0] = denoise_active ? 1.f : 0.f;
    constants.denoise[1] = denoise_history ? 1.f : 0.f;
    constants.denoise[2] = rt::ReflectionDenoiseStability(kRtDenoiseStability);  // test file "stability=" (Dec 4 night)
    // Bits 4-5: the reprojection rule (detroit_sssr_denoise ReprojectionRule; 0 = AMD's); bits 0-3: no debug view.
    // Bits 7-12 / 13-18 (Dec 4 2026): rule 5's motion range in quarter pixels (detroit_sssr_denoise).
    const std::pair<float, float> motion_range = rt::ReflectionDenoiseMotionRange();
    constants.denoise[3] = static_cast<float>(16 * rt::ReflectionDenoiseRule()
                                              + 128 * std::clamp(static_cast<int>(std::lround(motion_range.first * 4.f)), 0, 63)
                                              + 8192 * std::clamp(static_cast<int>(std::lround(motion_range.second * 4.f)), 0, 63));
    constants.denoise2[0] = camera_valid ? 1.f : 0.f;
    constants.denoise2[1] = kDenoiseMaxSamples;
    constants.denoise2[2] = kDenoiseRoughnessLimit;
    constants.denoise2[3] = kRtDenoiseSharpness;
    // Colour memory (world space: needs this frame's camera). No fill while a debug view is shown or an
    // F7 comparison set runs (the screen holds debug colours or test variants then), nor from a frame
    // whose camera disagreed with the game's (Dec 1 test 6: its colours would land off by that much).
    const std::uint32_t memory_record = ++rt_memory_record;
    const bool memory_fill = memory_wanted && camera_valid && rt_memory_pipeline != VK_NULL_HANDLE
                             && rt::ReflectionDebugView() == 0 && rt::ReflectionMemoryFillLive()
                             && !rt::CameraUncertain();
    const std::uint32_t fill_pixel = kRtMemoryFillOrder[memory_record % 16u];
    // Look-ups (Dec 4 2026): bit 0 the reflection trace (its option and test switches), bit 1 RT GI (whenever it runs;
    // detroit_rt_common.glsli MemoryLookupsOn).
    constants.cache[0] = camera_valid ? static_cast<float>((rt::ReflectionMemoryLookups() && !support ? 1u : 0u)
                                                           | (rt::GiEnabled() ? 2u : 0u))
                                      : 0.f;
    constants.cache[1] = memory_fill ? 1.f : 0.f;
    constants.cache[2] = kRtMemoryMaxAge;
    constants.cache[3] = static_cast<float>(memory_record & 0xFFFFFFu);  // exact as a float
    constants.cache2[0] = static_cast<float>(fill_pixel % 4u);
    constants.cache2[1] = static_cast<float>(fill_pixel / 4u);
    constants.cache2[2] = kRtMemoryMovingMaxAge;
    // Bit 0 lookup jitter, bit 1 the mirror fix (Dec 5 2026, detroit_rt_common WithoutOurReflection).
    constants.cache2[3] = static_cast<float>((rt::ReflectionMemoryJitter() ? 1u : 0u)
                                             | (rt::ReflectionMirrorSubtract() ? 2u : 0u));
    // RT pass only (detroit_rt_common.glsli RtParams.prev_centre): sharp memory lookups, look past
    // characters the trace cannot colour.
    constants.prev_centre[0] = rt::ReflectionMemorySharp() ? 1.f : 0.f;
    constants.prev_centre[1] = rt::ReflectionSeeThrough() ? 1.f : 0.f;
    constants.prev_centre[2] = rt::ReflectionOldCells() ? 1.f : 0.f;
    constants.prev_centre[3] = rt::ReflectionObjectColours() ? 1.f : 0.f;
    // Source check (Dec 1), fields the RT shaders did not use before: trace.x see-through hops (URTI),
    // trace.y the time budget's range scale, extra.x the highlight cap (x the screen's average),
    // extra.z the colour memory's flags (1 averaging with the resolve pass, 2 two sides per cell).
    const bool memory_average = rt::ReflectionMemoryAverage() && rt_resolve_pipeline != VK_NULL_HANDLE;
    constants.trace[0] = static_cast<float>(rt::ReflectionHoleHops());
    constants.trace[1] = rt::ReflectionRangeScale();
    constants.extra[0] = rt::ReflectionHighlightCap();
    // extra.z bits 2-7: hits closer than this many cm to a ray's start are ignored (URTI v56).
    // Bit 8: surface colours (inject in the fill, look up in the trace; detroit_rt_common.glsli kSurfaceFlag).
    constants.extra[2] = static_cast<float>((memory_average ? 1u : 0u) | (rt::ReflectionMemorySides() ? 2u : 0u)
                                            | (static_cast<std::uint32_t>(rt::ReflectionNearIgnoreCm()) << 2u)
                                            | (rt::ReflectionSurfaceColours() ? 256u : 0u)
                                            | (rt::ReflectionDistanceMap() ? 512u : 0u)  // bit 9: the map
                                            // bit 10: on-screen hits keep their full weight up to the screen top
                                            | (rt::ReflectionScreenTopFade() ? 0u : 1024u)
                                            // bits 11-17: mostly-reflection pixels teach no colours (percent)
                                            | (static_cast<std::uint32_t>(std::clamp(rt::ReflectionShinySkip(), 0, 100))
                                               << 11u)
                                            // bit 18 (test builds): look-ups skip the memory cells
                                            | (rt::ReflectionMemoryCells() ? 0u : 262144u)
                                            // bit 19: object and surface colours average this frame's samples
                                            // (the resolve below runs; detroit_rt_common kColourAverageFlag)
                                            | (memory_fill && memory_average && rt::ReflectionColourAverage()
                                                   ? 524288u
                                                   : 0u)
                                            // bits 20-23: the mostly-reflection rule's roughness cut-off (x 0.05)
                                            | (static_cast<std::uint32_t>(std::clamp(rt::ReflectionShinyRough(), 0, 15))
                                               << 20u));
    std::memcpy(slot.params_mapped, &constants, sizeof(constants));
    WriteDenoiseViews(slot);
#ifdef DETROIT_RT_POC
    WriteGlassFog(slot);
    // Dec 9 2026 (release skim): the glass image (binding 24) and the DFG copy (binding 26) are written here, before
    // the trace set is bound in this command buffer (Vulkan forbids writing a bound set without update-after-bind);
    // the DFG copy's commands run here too, before the trace.
    const bool glass_prepared = !support && rt::ReflectionGlassEnabled() && !rt_glass_failed
                                && EnsureGlassImage(&slot) && PrepareGlassDfg(slot, command_buffer)
                                && EnsureInShaderImages(slot.base_extent);  // in-shader glass (Dec 12 2026): binding 30
    if (glass_prepared) WriteInShaderDepth(slot);
    // The glass history (Dec 9 2026 evening): its images and bindings 28 / 29, also before the bind. Where the
    // reflection denoiser restarts (a camera cut, the game dropped its history), last frame's is cleared first, so
    // this frame takes its own change.
    bool glass_history_ready = false;
    if (glass_prepared && !glass_temporal_failed && rt::ReflectionGlassHistory() && EnsureGlassHistory(slot.base_extent)) {
      ClearGlassHistory(command_buffer);
      if (!denoise_history) {
        const VkImageMemoryBarrier to_transfer = {
            VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
            VK_ACCESS_TRANSFER_WRITE_BIT, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, VK_QUEUE_FAMILY_IGNORED,
            VK_QUEUE_FAMILY_IGNORED, glass_history[glass_history_parity ^ 1u].image,
            {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u}};
        proc.cmd_pipeline_barrier(command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                  0u, 0u, nullptr, 0u, nullptr, 1u, &to_transfer);
        const VkClearColorValue zero = {};
        const VkImageSubresourceRange range = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
        procedures.cmd_clear_color_image(command_buffer, glass_history[glass_history_parity ^ 1u].image,
                                         VK_IMAGE_LAYOUT_GENERAL, &zero, 1u, &range);
        const VkMemoryBarrier cleared = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT,
                                         VK_ACCESS_SHADER_READ_BIT};
        proc.cmd_pipeline_barrier(command_buffer, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                  0u, 1u, &cleared, 0u, nullptr, 0u, nullptr);
      }
      WriteGlassHistory(slot);
      glass_history_ready = true;
    }
#endif
    ++rt_slot_counter;
    ++record_counter;

    if (timing) {
      proc.cmd_write_timestamp(command_buffer, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, slot.query_pool, 1u);
    }
    InitDenoiseLayouts(command_buffer);
    if (capture_normals) RecordNormalCapture(command_buffer, info.normal_width, info.normal_height);
    // The game's (or SSSR's) writes to the outputs and the normal capture -> the trace.
    const VkMemoryBarrier pass_barrier = {
        VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT,
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
    proc.cmd_pipeline_barrier(
        command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0u, 1u, &pass_barrier, 0u, nullptr, 0u, nullptr);
    if (timing) {
      proc.cmd_write_timestamp(command_buffer, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, slot.query_pool, 2u);
    }
    if (!support) {  // the reflection trace (the support pass has none)
      proc.cmd_bind_pipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, bound_pipeline);
      proc.cmd_bind_descriptor_sets(
          command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, bound_layout, 1u, 1u, &slot.trace_set, 0u, nullptr);
      proc.cmd_bind_descriptor_sets(
          command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, bound_layout, 2u, 1u, &scene_set, 0u, nullptr);
      if (aim_set != VK_NULL_HANDLE) {
        proc.cmd_bind_descriptor_sets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, bound_layout, 3u, 1u,
                                      &aim_set, 3u, aim_dynamic.data());
      }
      if (leaf_set != VK_NULL_HANDLE) {  // the game's bindless set, with the game's own dynamic offsets of this frame
        std::vector<std::uint32_t> offsets(leaf_dynamic, 0u);
        for (std::size_t k = 0u; k < offsets.size() && k < leaf_offsets.size(); ++k) offsets[k] = leaf_offsets[k];
        proc.cmd_bind_descriptor_sets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, bound_layout, 4u, 1u, &leaf_set,
                                      leaf_dynamic, offsets.empty() ? nullptr : offsets.data());
        // Dec 9 2026: set 5, the cut-out set (the game's foliage set; set 4 again without one).
        std::vector<std::uint32_t> cut_offsets(leaf_cut.cut_dynamic_count, 0u);
        for (std::size_t k = 0u; k < cut_offsets.size() && k < leaf_cut.cut_offsets.size(); ++k) {
          cut_offsets[k] = leaf_cut.cut_offsets[k];
        }
        proc.cmd_bind_descriptor_sets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, bound_layout, 5u, 1u,
                                      &leaf_cut.cut_set, leaf_cut.cut_dynamic_count,
                                      cut_offsets.empty() ? nullptr : cut_offsets.data());
      }
      proc.cmd_dispatch(command_buffer, info.groups_x, info.groups_y, 1u);
    }
    // RT glass (Dec 8 2026, roadmap C1; RtPocGlass, Off by default): Control's method on the game's glass
    // (detroit_rt_glass): camera rays find the nearest glass (mask 0x08), one mirror ray each, the change to the game's
    // glass reflection into the slot's glass image; the adapter's prepare adds it (rt_poc RecordGlassComposite). Needs
    // this frame's cubemap pass (the game's cubemap term) and the game's bindless set (positions, its DFG LUT), so it
    // binds the aimed leaf layout itself (sets 0-2 stay compatible). Before the memory fill, as RT GI: it reads the
    // memory the trace read.
    // Dec 9 2026 evening (the tube reflections blinked: ~1 frame in 7 without a glass pass): why a record has no glass
    // pass, counted per reason (rt::NoteGlassRecord; log "glass records").
    if (rt::ReflectionGlassEnabled()) {
      if (support) rt::NoteGlassRecord(rt::GlassRecordReason::kSupportPass);
      else if (rt_glass_failed) rt::NoteGlassRecord(rt::GlassRecordReason::kFailed);
      else if (!glass_prepared) rt::NoteGlassRecord(rt::GlassRecordReason::kNotPrepared);
    }
    if (!support && rt::ReflectionGlassEnabled() && !rt_glass_failed) {
      rt::ReflectionAim glass_aim;
      rt::LeafBinding glass_leaf;
      const bool glass_aim_ok = rt::GlassAimForFrame(&glass_aim);
      // Dec 10 2026: glass reads the game's GI bindings, so it does not run with a no-GI set 4.
      const bool glass_leaf_ok = glass_aim_ok && rt::LeafSetForFrame(&glass_leaf) && !glass_leaf.no_gi;
      if (glass_prepared && !glass_aim_ok) rt::NoteGlassRecord(rt::GlassRecordReason::kNoAim);
      if (glass_prepared && glass_aim_ok && !glass_leaf_ok) {
        rt::NoteGlassRecord(rt::GlassRecordReason::kNoLeafSet);
        // Dec 12 2026 (band-aid item 42 probe): which of LeafSetForFrame's reasons.
        const int why = rt::LastLeafSetFailure();
        rt::NoteGlassRecord(why == 1   ? rt::GlassRecordReason::kLeafNoneTaken
                            : why == 2 ? rt::GlassRecordReason::kLeafFreed
                            : why == 3 ? rt::GlassRecordReason::kLeafLayoutUnknown
                                       : rt::GlassRecordReason::kLeafNoGi);
      }
      if (glass_aim_ok && glass_leaf_ok) {
        const VkPipelineLayout glass_layout =
            rt::ReflectionLeafPipelineLayout(rt_info, glass_aim.set_layout, glass_leaf.layout, glass_leaf.cut_layout);
        if (glass_layout == VK_NULL_HANDLE && glass_prepared) rt::NoteGlassRecord(rt::GlassRecordReason::kNoLayout);
        if (glass_layout != VK_NULL_HANDLE) {
          // RT review 10: one pipeline per (layout, fog variant), made once.
          VkPipeline& glass_pipeline = LayoutPipeline(
              glass_layout, 2u | (slot.glass_fog_ready ? 4u : 0u) | (variant != 0u ? 8u : 0u));
          if (glass_pipeline == VK_NULL_HANDLE) {
            if (!CreatePipeline(slot.glass_fog_ready ? std::span<const std::uint32_t>(kRtGlassFogSpirv)
                                                     : std::span<const std::uint32_t>(kRtGlassSpirv),
                                &glass_pipeline, split, glass_layout)) {
              rt_glass_failed = true;
              glass_pipeline = VK_NULL_HANDLE;
              rt::LogText("glass: the glass pass could not be created (no RT reflections on glass)");
            }
          }
          if (glass_pipeline != VK_NULL_HANDLE && glass_prepared) {
            rt::NoteGlassRecord(rt::GlassRecordReason::kRan);
            const gpu_crash::Scope glass_crash_mark(command_buffer, gpu_crash::Pass::kRtGlass);
            // Every pixel is written: the old contents (read by the composite frames ago) are discarded.
            const VkImageMemoryBarrier glass_begin = {
                VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0u, VK_ACCESS_SHADER_WRITE_BIT,
                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                slot.glass_image, {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u}};
            proc.cmd_pipeline_barrier(
                command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0u, 0u, nullptr, 0u, nullptr, 1u, &glass_begin);
            InShaderBeforeGlass(command_buffer);  // in-shader glass (Dec 12 2026)
            proc.cmd_bind_pipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, glass_pipeline);
            proc.cmd_bind_descriptor_sets(
                command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, glass_layout, 1u, 1u, &slot.trace_set, 0u, nullptr);
            proc.cmd_bind_descriptor_sets(
                command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, glass_layout, 2u, 1u, &scene_set, 0u, nullptr);
            const std::array<std::uint32_t, 3> glass_aim_dynamic = {glass_aim.dynamic[0], glass_aim.dynamic[1],
                                                                    glass_aim.dynamic[2]};
            proc.cmd_bind_descriptor_sets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, glass_layout, 3u, 1u,
                                          &glass_aim.set, 3u, glass_aim_dynamic.data());
            std::vector<std::uint32_t> glass_offsets(glass_leaf.dynamic_count, 0u);
            for (std::size_t k = 0u; k < glass_offsets.size() && k < glass_leaf.offsets.size(); ++k) {
              glass_offsets[k] = glass_leaf.offsets[k];
            }
            proc.cmd_bind_descriptor_sets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, glass_layout, 4u, 1u,
                                          &glass_leaf.set, glass_leaf.dynamic_count,
                                          glass_offsets.empty() ? nullptr : glass_offsets.data());
            std::vector<std::uint32_t> glass_cut_offsets(glass_leaf.cut_dynamic_count, 0u);  // set 5 (Dec 9 2026)
            for (std::size_t k = 0u; k < glass_cut_offsets.size() && k < glass_leaf.cut_offsets.size(); ++k) {
              glass_cut_offsets[k] = glass_leaf.cut_offsets[k];
            }
            proc.cmd_bind_descriptor_sets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, glass_layout, 5u, 1u,
                                          &glass_leaf.cut_set, glass_leaf.cut_dynamic_count,
                                          glass_cut_offsets.empty() ? nullptr : glass_cut_offsets.data());
            proc.cmd_dispatch(command_buffer, (base.width + 7u) / 8u, (base.height + 7u) / 8u, 1u);
            // The glass history (Dec 9 2026 evening): this frame's change blended with last frame's
            // (detroit_rt_glass_temporal, the base layout: sets 0-1 stay compatible); the composite reads the result.
            VkImageView published = slot.glass_view;
            VkImage published_image = slot.glass_image;  // in-shader glass (Dec 12 2026): copied for the game's shaders
            if (glass_history_ready && glass_temporal_pipeline == VK_NULL_HANDLE
                && !CreatePipeline(kRtGlassTemporalSpirv, &glass_temporal_pipeline)) {
              glass_temporal_pipeline = VK_NULL_HANDLE;
              glass_temporal_failed = true;
              rt::LogText("glass: the glass history pass could not be created (the glass reflections are not steadied)");
            }
            if (glass_history_ready && glass_temporal_pipeline != VK_NULL_HANDLE) {
              const VkMemoryBarrier glass_written = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                                     VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT
                                                                                     | VK_ACCESS_SHADER_WRITE_BIT};
              proc.cmd_pipeline_barrier(command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0u, 1u, &glass_written, 0u, nullptr, 0u,
                                        nullptr);
              proc.cmd_bind_pipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, glass_temporal_pipeline);
              proc.cmd_bind_descriptor_sets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout, 1u, 1u,
                                            &slot.trace_set, 0u, nullptr);
              proc.cmd_dispatch(command_buffer, (base.width + 7u) / 8u, (base.height + 7u) / 8u, 1u);
              published = glass_history[glass_history_parity].view;
              published_image = glass_history[glass_history_parity].image;
              glass_history_parity ^= 1u;
            }
            rt::PublishGlass(published);
            rt::PublishGlassViews(glass_identity.view, glass_marks.view);  // the glass match check (Dec 12 2026)
            InShaderAfterGlass(command_buffer, published_image);
          }
        }
      }
    }
    // RT GI (Dec 2): its own rays into the slot's GI image, before the memory fill (it reads the colour memory
    // as the reflection trace did; the fill's barrier below orders the two). Sets 1-2 bound again with the plain
    // layout (the aim variant's has a set 3). Published for the SSGI chain later in the frame (adapter_runtime).
    if (rt::GiEnabled() && rt_gi_pipeline != VK_NULL_HANDLE && slot.gi_view != VK_NULL_HANDLE) {
      if (timing) {
        proc.cmd_write_timestamp(command_buffer, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, slot.query_pool, 6u);
      }
      const VkImageMemoryBarrier gi_begin = {
          VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0u, VK_ACCESS_SHADER_WRITE_BIT,
          VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
          slot.gi_image, {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u}};
      proc.cmd_pipeline_barrier(
          command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
          0u, 0u, nullptr, 0u, nullptr, 1u, &gi_begin);
      proc.cmd_bind_pipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, rt_gi_pipeline);
      proc.cmd_bind_descriptor_sets(
          command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, rt_layout, 1u, 1u, &slot.trace_set, 0u, nullptr);
      proc.cmd_bind_descriptor_sets(
          command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, rt_layout, 2u, 1u, &scene_set, 0u, nullptr);
      // 8 x 8 groups (detroit_rt_gi). The Dec 5 tile ray sharing (16 x 16 groups, one more per axis) was removed the same
      // day: the author saw its tile edges, and its shared memory slowed the trace even with sharing off.
      proc.cmd_dispatch(command_buffer, (slot.gi_extent.width + 7u) / 8u, (slot.gi_extent.height + 7u) / 8u, 1u);
      if (timing) {
        proc.cmd_write_timestamp(command_buffer, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, slot.query_pool, 7u);
        slot.gi_timed = true;
      }
      sssr::g_rt_gi_view.store(reinterpret_cast<std::uint64_t>(slot.gi_view), std::memory_order_relaxed);
      sssr::g_rt_gi_tick_ms.store(now_ms, std::memory_order_release);
    }
    if (memory_fill) {
      // After the trace read the memory: this frame's screen goes in (one pixel per 4x4 block). The
      // sets bound above stay valid (the fill's layout is the plain trace's: sets 0-2 the same).
      proc.cmd_pipeline_barrier(
          command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
          0u, 1u, &pass_barrier, 0u, nullptr, 0u, nullptr);
      proc.cmd_bind_pipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, rt_memory_pipeline);
      const std::uint32_t fill_x = (info.width + 3u) / 4u;
      const std::uint32_t fill_y = (info.height + 3u) / 4u;
      proc.cmd_dispatch(command_buffer, (fill_x + kGroupSize - 1u) / kGroupSize, (fill_y + kGroupSize - 1u) / kGroupSize,
                        1u);
      if (memory_average) {
        // This frame's sums into the cells (every cell; those without samples return at once).
        proc.cmd_pipeline_barrier(
            command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0u, 1u, &pass_barrier, 0u, nullptr, 0u, nullptr);
        proc.cmd_bind_pipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, rt_resolve_pipeline);
        constexpr std::uint32_t kMemoryCellCount = 1u << 22u;  // detroit_rt_common.glsli kMemoryCells
        proc.cmd_dispatch(command_buffer, kMemoryCellCount / 256u, 1u, 1u);
      }
    }
    if (timing) {
      proc.cmd_write_timestamp(command_buffer, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, slot.query_pool, 3u);
      slot.timing_pending = true;
    }
    // The denoiser runs later in this command buffer, at the game's temporal pass.
    if (full) {
      if (denoise_active) {
        denoise_pending = {command_buffer, slot_index, base, camera_valid, true, true};
      } else {
        denoise_history_valid = false;
      }
    }
    if (rt::SwitchReportOpen()) {  // test builds: the camera switch report
      rt::NoteSwitchEvent(std::format(
          "RT pass {} (reflection rays {}, RT GI {}, colour memory fill {}, camera {}, denoiser {})",
          support ? "support" : (full ? "everywhere" : "split"), support ? "no" : "yes",
          rt::GiEnabled() && rt_gi_pipeline != VK_NULL_HANDLE && slot.gi_view != VK_NULL_HANDLE ? "traced" : "no",
          memory_fill ? "yes" : "no (camera uncertain, debug view or off)", camera_valid ? "known" : "UNKNOWN",
          !full ? "n/a" : (denoise_active ? (denoise_history ? "history kept" : "history RESTARTED") : "off")));
    }
    return true;
  }
#endif  // DETROIT_RT_POC

