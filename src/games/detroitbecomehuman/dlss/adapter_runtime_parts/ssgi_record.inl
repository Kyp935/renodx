// Impl: SSGI shared objects (CORTAO) and recording.
// Part of adapter_runtime.cpp: included at its original place inside it (rebuild Phase 2, Dec 11 2026: the code
// was moved unchanged, in the same order; not a standalone header).

  // Objects shared by every command buffer: the packed chain's border sampler,
  // the occluder table and the prepass pipeline.
  bool EnsureSsgiCortaoShared() const {
    if (ssgi_cortao_prepass_pipeline != VK_NULL_HANDLE) return true;
    constexpr VkFormatFeatureFlags kSampledStorage =
        VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT;
    if (!SupportsOptimalFormat(kSsgiPackedFormat, kSampledStorage)) return false;
    if (ssgi_border_sampler == VK_NULL_HANDLE) {
      // Samples that fall off screen read 0, which CORTAO treats as "no geometry".
      const VkSamplerCreateInfo sampler_info = {
          VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, nullptr, 0u, VK_FILTER_NEAREST,
          VK_FILTER_NEAREST, VK_SAMPLER_MIPMAP_MODE_NEAREST,
          VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
          VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER, 0.f, VK_FALSE, 1.f, VK_FALSE,
          VK_COMPARE_OP_ALWAYS, 0.f, VK_LOD_CLAMP_NONE, VK_BORDER_COLOR_INT_TRANSPARENT_BLACK,
          VK_FALSE};
      if (procedures.create_sampler(device, &sampler_info, nullptr, &ssgi_border_sampler)
          != VK_SUCCESS) {
        ssgi_border_sampler = VK_NULL_HANDLE;
        return false;
      }
    }
    if (ssgi_cortao_table_buffer == VK_NULL_HANDLE && !CreateSsgiCortaoTable()) return false;
    return CreateComputePipeline(
               adapter_shaders::GetSsgiCortaoPrepassSpirv(), ssgi_pipeline_layout,
               &ssgi_cortao_prepass_pipeline)
        .Succeeded();
  }

  // The main pass takes its sample count as a specialization constant, so each
  // count is its own pipeline, created when first used. The count follows the
  // quality level and the render scale (ssgi::CortaoScaledSampleCount).
  bool EnsureSsgiCortaoMainPipeline(std::uint32_t sample_count) const {
    sample_count = std::clamp(sample_count, 1u, ssgi::kCortaoMaxSamples);
    auto& pipeline = ssgi_cortao_main_pipelines[sample_count];
    if (pipeline != VK_NULL_HANDLE) return true;
    const VkSpecializationMapEntry entry = {0u, 0u, sizeof(sample_count)};
    const VkSpecializationInfo specialization = {1u, &entry, sizeof(sample_count), &sample_count};
    return CreateComputePipeline(
               adapter_shaders::GetSsgiCortaoMainSpirv(), ssgi_pipeline_layout, &pipeline,
               &specialization)
        .Succeeded();
  }

  void DestroySsgiPackedChain(PackedChain* chain) const {
    for (auto view : chain->mip_views) {
      if (view != VK_NULL_HANDLE) procedures.destroy_image_view(device, view, nullptr);
    }
    if (chain->view != VK_NULL_HANDLE) procedures.destroy_image_view(device, chain->view, nullptr);
    if (chain->image != VK_NULL_HANDLE) procedures.destroy_image(device, chain->image, nullptr);
    if (chain->memory != VK_NULL_HANDLE) procedures.free_memory(device, chain->memory, nullptr);
    *chain = {};
  }

  // CORTAO's packed depth + normal chain at the GI resolution: kPackedMipCount
  // levels, one storage view per level for the prepass and one sampled view of all.
  AdapterResult CreateSsgiPackedChain(VkExtent2D extent, PackedChain* chain) const {
    constexpr std::uint32_t kMips = adapter_shaders::SsgiBindings::kPackedMipCount;
    // The larger side must reach 2^(kMips - 1) for the image to have that many levels.
    if (std::max(extent.width, extent.height) < (1u << (kMips - 1u))) {
      return Fallback(AdapterDetail::kInvalidArgument);
    }
    const VkImageCreateInfo image_info = {
        VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        nullptr,
        0u,
        VK_IMAGE_TYPE_2D,
        kSsgiPackedFormat,
        {extent.width, extent.height, 1u},
        kMips,
        1u,
        VK_SAMPLE_COUNT_1_BIT,
        VK_IMAGE_TILING_OPTIMAL,
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT,
        VK_SHARING_MODE_EXCLUSIVE,
        0u,
        nullptr,
        VK_IMAGE_LAYOUT_UNDEFINED,
    };
    VkResult result = procedures.create_image(device, &image_info, nullptr, &chain->image);
    if (result != VK_SUCCESS) return VulkanError(result);
    VkMemoryRequirements requirements = {};
    procedures.get_image_memory_requirements(device, chain->image, &requirements);
    const auto memory_type =
        FindMemoryType(requirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (memory_type == std::numeric_limits<std::uint32_t>::max()) {
      return Fallback(AdapterDetail::kUnsupportedFormat);
    }
    const VkMemoryAllocateInfo memory_info = {
        VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, requirements.size, memory_type};
    result = procedures.allocate_memory(device, &memory_info, nullptr, &chain->memory);
    if (result != VK_SUCCESS) return VulkanError(result);
    result = procedures.bind_image_memory(device, chain->image, chain->memory, 0u);
    if (result != VK_SUCCESS) return VulkanError(result);

    for (std::uint32_t mip = 0u; mip <= kMips; ++mip) {
      const bool full_chain = mip == kMips;
      const VkImageViewCreateInfo view_info = {
          VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
          nullptr,
          0u,
          chain->image,
          VK_IMAGE_VIEW_TYPE_2D,
          kSsgiPackedFormat,
          {VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
           VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY},
          {VK_IMAGE_ASPECT_COLOR_BIT, full_chain ? 0u : mip, full_chain ? kMips : 1u, 0u, 1u},
      };
      VkImageView* target = full_chain ? &chain->view : &chain->mip_views[mip];
      result = procedures.create_image_view(device, &view_info, nullptr, target);
      if (result != VK_SUCCESS) return VulkanError(result);
    }
    return Success();
  }

  // Per command buffer: the packed chain and the descriptors that point at it
  // and at the occluder table. Needs EnsureSsgiCortaoShared() to have succeeded.
  bool EnsureSsgiCortaoResources(SsgiResources* resources) const {
    if (resources->packed.image != VK_NULL_HANDLE) return true;
    if (resources->cortao_failed) return false;
    if (!CreateSsgiPackedChain(resources->gi_extent, &resources->packed).Succeeded()) {
      DestroySsgiPackedChain(&resources->packed);
      resources->cortao_failed = true;
      return false;
    }
    using Bindings = adapter_shaders::SsgiBindings;
    std::array<VkDescriptorImageInfo, Bindings::kPackedMipCount + 1u> images = {};
    std::array<VkWriteDescriptorSet, Bindings::kPackedMipCount + 2u> writes = {};
    std::uint32_t write_count = 0u;
    for (std::uint32_t mip = 0u; mip < Bindings::kPackedMipCount; ++mip) {
      images[mip] = {VK_NULL_HANDLE, resources->packed.mip_views[mip], VK_IMAGE_LAYOUT_GENERAL};
      writes[write_count] = {
          VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, resources->descriptor_set,
          Bindings::kPackedMip0 + mip, 0u, 1u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &images[mip],
          nullptr, nullptr};
      ++write_count;
    }
    images[Bindings::kPackedMipCount] = {
        ssgi_border_sampler, resources->packed.view, VK_IMAGE_LAYOUT_GENERAL};
    writes[write_count] = {
        VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, resources->descriptor_set,
        Bindings::kPackedData, 0u, 1u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        &images[Bindings::kPackedMipCount], nullptr, nullptr};
    ++write_count;
    const VkDescriptorBufferInfo table = {ssgi_cortao_table_buffer, 0u, VK_WHOLE_SIZE};
    writes[write_count] = {
        VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, resources->descriptor_set,
        Bindings::kOccluderTable, 0u, 1u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &table,
        nullptr};
    ++write_count;
    procedures.update_descriptor_sets(device, write_count, writes.data(), 0u, nullptr);
    return true;
  }

  // Everything GI Method 2 needs for this command buffer and sample count.
  // *sample_count is the count wanted; if its pipeline cannot be created, the
  // quality level's own count (base_samples) is used and written back.
  // False = it cannot run (sticky for the shared objects, until the resolution
  // changes for the per-command-buffer ones).
  bool EnsureSsgiCortao(SsgiResources* resources, std::uint32_t base_samples,
                        std::uint32_t* sample_count) const {
    // Why GI Method 2 fell back to Method 0 (Dec 5 2026: the pass-time line showed method 0 with SSGIMethod=2 and
    // nothing in the log said why). Test build: logged once per reason.
    const auto why = [&](const char* reason) {
#ifdef DETROIT_RT_POC
      static std::array<const char*, 4u> logged = {};
      for (auto& entry : logged) {
        if (entry == reason) return;
        if (entry == nullptr) {
          entry = reason;
          rt_poc::LogText(std::format(
              "SSGI: GI Method CORTAO could not be set up ({}); Visibility Bitmask runs instead. Samples wanted {}, "
              "quality's own {}, GI size {}x{}.",
              reason, *sample_count, base_samples, resources->gi_extent.width, resources->gi_extent.height));
          return;
        }
      }
#else
      (void)reason;
#endif
    };
    if (ssgi_cortao_failed) return false;
    if (!EnsureSsgiCortaoShared()) {
      ssgi_cortao_failed = true;
      why("shared objects: packed format, border sampler, occluder table or prepass pipeline");
      return false;
    }
    if (!EnsureSsgiCortaoMainPipeline(*sample_count)) {
      if (*sample_count == base_samples || !EnsureSsgiCortaoMainPipeline(base_samples)) {
        ssgi_cortao_failed = true;
        why("main pipeline");
        return false;
      }
      *sample_count = base_samples;
    }
    if (!EnsureSsgiCortaoResources(resources)) {
      why("packed depth and normal chain for this size");
      return false;
    }
    return true;
  }

  // Records prefilter -> (CORTAO prepass) -> main -> temporal -> denoise/composite
  // on the prepared color.
  // Preconditions: bundle->color is in GENERAL, last written by compute.
  void RecordSsgi(ScratchBundle* bundle, const AdapterPrepareInfo& prepare_info) const {
    const gpu_crash::Scope crash_mark(bundle->command_buffer, gpu_crash::Pass::kSsgi);
    using ssgi::Status;
    // The render scale of this upscaled frame, for CORTAO's sample count here and in
    // the AO passes (which read it on the next frame). Published even with GI off.
    if (prepare_info.render_width > 0u && prepare_info.render_height > 0u
        && prepare_info.output_width > 0u && prepare_info.output_height > 0u) {
      const double pixel_ratio =
          (static_cast<double>(prepare_info.output_width) * prepare_info.output_height)
          / (static_cast<double>(prepare_info.render_width) * prepare_info.render_height);
      ssgi::g_upscale_pixel_ratio.store(static_cast<float>(pixel_ratio), std::memory_order_relaxed);
      ssgi::g_upscale_ratio_tick_ms.store(ssgi::NowMs(), std::memory_order_relaxed);
      ssgi::g_upscaled_frame_count.fetch_add(1u, std::memory_order_relaxed);
    }
    const auto set_status = [](Status status) {
      ssgi::g_status.store(static_cast<std::uint32_t>(status), std::memory_order_relaxed);
      if (status != Status::kActive) ssgi::g_gpu_time_ms.store(0.f, std::memory_order_relaxed);
    };
    // RT GI (research builds, Dec 2): the RT reflection pass's GI image of this frame takes the place of
    // SSGI's own trace; it runs with SSGI switched off too (shared plumbing).
    VkImageView rt_gi_view = VK_NULL_HANDLE;
#ifdef DETROIT_RT_POC
    std::uint64_t rt_gi_tick = 0u;  // the GI image's publish time (test-build diagnostics)
    if (rt_poc::GiEnabled() && ssgi_rt_gi_pipeline != VK_NULL_HANDLE) {
      const auto gi_tick = sssr::g_rt_gi_tick_ms.load(std::memory_order_acquire);
      const auto gi_view = sssr::g_rt_gi_view.load(std::memory_order_relaxed);
      const auto gi_now = ssgi::NowMs();
      if (gi_view != 0u && gi_tick != 0u && gi_now >= gi_tick && gi_now - gi_tick <= sssr::GapLimitMs(ssgi::kHistoryMaxGapMs)) {
        rt_gi_view = reinterpret_cast<VkImageView>(gi_view);
        rt_gi_tick = gi_tick;
      } else {
        rt_poc::NoteGiMissing();
      }
    }
#endif
    const bool rt_gi = rt_gi_view != VK_NULL_HANDLE;
    if (!ssgi::g_enabled.load(std::memory_order_relaxed) && !rt_gi) {
      set_status(Status::kOff);
      return;
    }
    if (bundle->ssgi.failed && ssgi::NowMs() - bundle->ssgi.failed_at_ms >= kResourceRetryMs) {
      bundle->ssgi.failed = false;  // retry (Dec 10 2026 review)
      bundle->ssgi.ready = false;
    }
    if (!ssgi_available || bundle->ssgi.failed) {
      set_status(Status::kUnavailable);
      return;
    }
    const auto camera_tick = ssgi::g_camera_tick_ms.load(std::memory_order_relaxed);
    const auto now = ssgi::NowMs();
    float tan_x = ssgi::g_tan_half_fov_x.load(std::memory_order_relaxed);
    float tan_y = ssgi::g_tan_half_fov_y.load(std::memory_order_relaxed);
    float near_plane = ssgi::g_near.load(std::memory_order_relaxed);
    float depth_c = ssgi::g_depth_c.load(std::memory_order_relaxed);
    // The frame's own camera when the layer matched one (Dec 2 2026 code review, all builds since the merge; see the
    // contact pass).
    if (const auto& frame_camera = contact::t_frame_camera;
        frame_camera.valid && frame_camera.projection[0] > 0.f && frame_camera.projection[5] > 0.f
        && frame_camera.projection[14] > 0.f && frame_camera.projection[10] > 0.f
        && std::isfinite(frame_camera.projection[0]) && std::isfinite(frame_camera.projection[5])) {
      tan_x = 1.f / frame_camera.projection[0];
      tan_y = 1.f / frame_camera.projection[5];
      near_plane = frame_camera.projection[14];
      depth_c = frame_camera.projection[10];
    }
    if (camera_tick == 0u || now < camera_tick || now - camera_tick > ssgi::kCameraMaxAgeMs
        || !(tan_x > 0.f) || !(tan_y > 0.f) || !(near_plane > 0.f) || !(depth_c > 0.f)
        || !std::isfinite(tan_x) || !std::isfinite(tan_y)) {
      set_status(Status::kWaitingForCamera);
      return;
    }

    const VkExtent2D extent = {prepare_info.render_width, prepare_info.render_height};
    // Half resolution traces one GI pixel per texel of view-depth MIP 1, whose
    // size Vulkan defines as max(1, size >> 1).
    // RT GI (research builds) always composes at full resolution (its samples are spaced already).
    const bool half_resolution =
        ssgi::g_half_resolution.load(std::memory_order_relaxed) && !rt_gi
        && extent.width >= 4u && extent.height >= 4u;
    const VkExtent2D gi_extent =
        half_resolution ? VkExtent2D{extent.width >> 1u, extent.height >> 1u} : extent;
    auto& resources = bundle->ssgi;
    // Which optional images must be full size this frame (the same choices as below; see SsgiResources::svgf_full).
    bool svgf_full_wanted = ssgi::g_svgf.load(std::memory_order_relaxed);
#ifdef DETROIT_RT_POC
    if (rt_gi && rt_poc::GiDenoiseEnabled()) svgf_full_wanted = rt_poc::GiSvgfEnabled();
#endif
    svgf_full_wanted = svgf_full_wanted && ssgi_svgf_available;
    const bool wet_full_wanted = ssgi::g_wet_mask.load(std::memory_order_relaxed);
    if (!EnsureSsgiScratch(extent, gi_extent, svgf_full_wanted, wet_full_wanted)) {
      LogResourceFailure("GI (shared scratch)", VK_ERROR_UNKNOWN, extent);
      resources.failed = true;
      resources.failed_at_ms = ssgi::NowMs();
      set_status(Status::kUnavailable);
      return;
    }
    if (!resources.ready || resources.scratch_generation != ssgi_scratch.generation
        || resources.extent.width != extent.width
        || resources.extent.height != extent.height
        || resources.gi_extent.width != gi_extent.width
        || resources.gi_extent.height != gi_extent.height
        || resources.svgf_full != svgf_full_wanted || resources.wet_full != wet_full_wanted) {
      DestroySsgiResources(&resources);
      if (const AdapterResult created =
              CreateSsgiResources(bundle, extent, gi_extent, svgf_full_wanted, wet_full_wanted);
          !created.Succeeded()) {
        LogResourceFailure("GI", created.vk_result, extent);
        DestroySsgiResources(&resources);
        resources.failed = true;
        resources.failed_at_ms = ssgi::NowMs();
        set_status(Status::kUnavailable);
        return;
      }
    }

    if (!EnsureSsgiHistory(gi_extent)) {
      LogResourceFailure("GI (history)", VK_ERROR_UNKNOWN, gi_extent);
      // The history is shared by all command buffers: retried later like a bundle's own failure.
      resources.failed = true;
      resources.failed_at_ms = ssgi::NowMs();
      set_status(Status::kUnavailable);
      return;
    }
    // GI Method 2 (CORTAO) needs extra GPU resources. They are created here, before
    // anything is recorded; if that fails, Method 0 runs this frame and the overlay
    // says so.
    const int quality = std::clamp(ssgi::g_quality.load(std::memory_order_relaxed), 0, 3);
    int gi_method = std::clamp(ssgi::g_gi_method.load(std::memory_order_relaxed), 0, 2);
    if (rt_gi) gi_method = 0;  // RT GI: its import runs in place of the trace (no CORTAO resources)
    bool cortao_fallback = false;
    // CORTAO traces more samples per pixel below native render scale, where its noise
    // shows most (ssgi::CortaoScaledSampleCount). Half resolution GI keeps its own
    // saving: the count follows the render scale only.
    std::uint32_t cortao_samples = 0u;
    if (gi_method == 2) {
      const std::uint32_t base_samples =
          std::clamp(ssgi::GetCortaoSampleCount(quality), 1u, ssgi::kCortaoMaxSamples);
      cortao_samples =
          ssgi::CortaoScaledSampleCount(base_samples, ssgi::FreshUpscalePixelRatio());
      if (!EnsureSsgiCortao(&resources, base_samples, &cortao_samples)) {
        gi_method = 0;
        cortao_fallback = true;
        cortao_samples = 0u;
      }
    }
    ssgi::g_cortao_samples.store(cortao_samples, std::memory_order_relaxed);

    // GI Denoiser: SVGF (variance-guided a-trous after the temporal pass) or Standard.
    bool svgf_wanted = ssgi::g_svgf.load(std::memory_order_relaxed);
#ifdef DETROIT_RT_POC
    // RT GI (Dec 2 pm): SVGF on it regardless of the menu's GI Denoiser (RtPocGiSvgf, default 1).
    if (rt_gi && rt_poc::GiDenoiseEnabled()) svgf_wanted = rt_poc::GiSvgfEnabled();
#endif
    const bool svgf = svgf_wanted && ssgi_svgf_available && resources.svgf_full;
    // RT GI may run fewer a-trous passes (test word "passes", ssgi::g_rt_gi_svgf_passes); SSGI always runs all four.
    const std::uint32_t svgf_passes =
        rt_gi ? static_cast<std::uint32_t>(std::clamp(ssgi::g_rt_gi_svgf_passes.load(std::memory_order_relaxed), 1,
                                                      static_cast<int>(ssgi::kSvgfIterations)))
              : static_cast<std::uint32_t>(std::clamp(ssgi::g_ssgi_svgf_passes.load(std::memory_order_relaxed), 1,
                                                      static_cast<int>(ssgi::kSvgfIterations)));

    ++ssgi_frame_counter;
    ReleaseRetiredSsgiImages();
    const std::uint32_t write_index = ssgi_history.write_index;
    const std::uint32_t read_index = write_index ^ 1u;
    // The game's own TAA reset (camera cut, new scene) drops the GI history too: at a cut the
    // game's motion vectors point back into the last shot, and its light would blend in for
    // several frames.
    // Dec 10 2026 review: switching GI Method, Quality or Denoiser blended ~6-10 frames of the old look (a smear while
    // comparing settings): the history restarts when any of them changes.
    const std::uint32_t look_key =
        (static_cast<std::uint32_t>(ssgi::g_gi_method.load(std::memory_order_relaxed)) & 0xFFu)
        | ((static_cast<std::uint32_t>(ssgi::g_quality.load(std::memory_order_relaxed)) & 0xFFu) << 8u)
        | ((static_cast<std::uint32_t>(ssgi::g_denoise_mode.load(std::memory_order_relaxed)) & 0xFFu) << 16u)
        | (svgf ? 1u << 24u : 0u);
    const bool look_changed = look_key != ssgi_history.look_key;
    ssgi_history.look_key = look_key;
    bool history_valid = ssgi_history.valid && ssgi_history.initialized[read_index] && !look_changed
                         && !prepare_info.history_reset
                         && now >= ssgi_history.last_tick_ms
                         && now - ssgi_history.last_tick_ms <= sssr::GapLimitMs(ssgi::kHistoryMaxGapMs);
#ifdef DETROIT_RT_POC
    // Test file only (dgi-gi-test.txt "cut=N"): a fake camera cut every N RT GI frames. Off (0) otherwise.
    bool gi_test_cut = false;
    bool gi_late_cut = false;
    if (rt_gi && rt_poc::GiHistoryCutNow()) {
      history_valid = false;
      gi_test_cut = true;
    }
    // Camera switches (Dec 4 2026): the held frame's RT GI used the old camera's scene; dropped again at the
    // confirmed jump, a frame after the game's own reset.
    if (rt_gi && history_valid && rt_poc::GiCutLateNow()) {
      history_valid = false;
      gi_late_cut = true;
    }
#endif
    if (prepare_info.history_reset) ssgi::g_history_resets.fetch_add(1u, std::memory_order_relaxed);
    // Frame capture test only ("cutto=N"): its camera jump drops the history as a camera cut would.
    if (const std::uint32_t left = ssgi::g_capture_cut_frames.load(std::memory_order_relaxed); left != 0u) {
      ssgi::g_capture_cut_frames.store(left - 1u, std::memory_order_relaxed);
      history_valid = false;
    }
#ifdef DETROIT_RT_POC
    // Test-build diagnostics: why the RT GI history was kept or restarted this frame.
    if (rt_gi) {
      rt_poc::NoteGiFrame(history_valid                  ? 0
                          : prepare_info.history_reset ? 1
                          : gi_late_cut                ? 2
                          : gi_test_cut                ? 4
                                                       : 3,
                          rt_gi_tick);
    }
#endif

    // Game normals captured at this frame's SSR pass (by the SSSR runtime).
    // Used only when fresh: SSR off in the game, Replace Game SSR off or a
    // loading screen leave the last capture stale.
    VkImageView game_normals_view = VK_NULL_HANDLE;
    bool normals_wanted = ssgi::g_use_game_normals.load(std::memory_order_relaxed);
#ifdef DETROIT_RT_POC
    if (rt_gi) normals_wanted = rt_poc::GameNormalsEnabled();  // RT GI's own setting (RT settings window)
#endif
    if (normals_wanted) {
      const auto normal_tick = sssr::g_normal_tick_ms.load(std::memory_order_acquire);
      const auto normal_view = sssr::g_normal_view.load(std::memory_order_relaxed);
      if (normal_view != 0u && normal_tick != 0u && now >= normal_tick
          && now - normal_tick <= sssr::GapLimitMs(ssgi::kHistoryMaxGapMs)) {
        game_normals_view = reinterpret_cast<VkImageView>(normal_view);
      }
    }
    ssgi::g_game_normals_active.store(game_normals_view != VK_NULL_HANDLE,
                                      std::memory_order_relaxed);

    // Per-frame constants.
    const auto preset = ssgi::GetQualityPreset(ssgi::g_quality.load(std::memory_order_relaxed));
    const float width = static_cast<float>(extent.width);
    const float height = static_cast<float>(extent.height);
    const int split_percent = std::clamp(ssgi::g_split_percent.load(std::memory_order_relaxed), 0, 95);
    const float split_pixels =
        split_percent > 0 ? std::floor(width * static_cast<float>(split_percent) * 0.01f) : 0.f;
    // The game's albedo (Material Colors; research builds Dec 2, all builds since the merge): our image written by the
    // patched material shaders this frame, when it matches the composite's size. It is moved to GENERAL once per
    // G-buffer begin.
    // The lighting split (Dec 2 2026 evening) comes with it, for the Game Lighting Check debug view.
    VkImageView albedo_view = VK_NULL_HANDLE;
    VkImageView lighting_view = VK_NULL_HANDLE;
    VkImageView info_view = VK_NULL_HANDLE;  // the material info (Dec 2 2026 evening, item 5), bound with the split
    // The game's glass layer (Dec 5 2026; the author: "RT GI is rendering through glass"): GI is scaled by its show-through.
    // Dec 9 2026 (the author: "GI Glass Show-Through view flickers in the hostage scene"): TakeLayerShared, as the contact
    // pass since Dec 8. TakeLayer refused ~1 frame in 10 (the game had begun its next G-buffer pass before this
    // prepare: log "none new" 21-53 per 10 s); GI then had no glass that frame and lit through it (the view: white).
    VkImageView glass_view = VK_NULL_HANDLE;
    {
      glass_copy::FrameOpaque layer;
      if (glass_copy::TakeLayerShared(prepare_info.command_buffer, extent.width, extent.height, &layer)) {
        glass_view = layer.view;
      }
    }
    {
      albedo_probe::FrameAlbedo extras;
      if (GbufferExtras(prepare_info.command_buffer, extent, &extras)) {
        if (albedo_probe::UseGameAlbedo()) albedo_view = extras.view;
        if (extras.info_view != VK_NULL_HANDLE) {
          lighting_view = extras.lighting_view;
          info_view = extras.info_view;
        }
      }
    }
    // Wet Surface Mask (item 5): the composite turns the game's TAA value into the DLSS / FSR mask this frame.
    const bool wet_mask = ssgi::g_wet_mask.load(std::memory_order_relaxed) && info_view != VK_NULL_HANDLE
                          && resources.wet_full;
    // RT GI temporal (research builds, Dec 2 pm): detroit_ssgi_temporal's RtGiTemporal while RT GI runs.
    float rt_gi_temporal = 0.f;
    float rt_gi_frames = 0.f;
    // RT GI import options (Dec 3-4; detroit_rt_gi_import): bits (1 pre-blur, 2 spike filter), the pre-blur's
    // radius in RT samples and its fade-out length.
    float rt_gi_prefilter = 0.f;
    float rt_gi_prefilter_radius = 0.f;
    float rt_gi_fix_frames = 8.f;  // ... and the history length at which it has faded out
#ifdef DETROIT_RT_POC
    if (rt_gi && rt_poc::GiDenoiseEnabled()) {
      rt_gi_temporal = 1.f;
      rt_gi_frames = static_cast<float>(rt_poc::GiMaxFrames());
    }
    // extra2.y bits: 1 the pre-blur, 2 the spike filter (detroit_rt_gi_import), 4 unknown light kept (Dec 4 2026:
    // pixels without any known colour keep their history; detroit_rt_gi_import, detroit_ssgi_temporal RtGiTemporal).
    if (rt_gi && rt_poc::GiSpikeFilterEnabled()) rt_gi_prefilter += 2.f;
    if (rt_gi && rt_gi_temporal > 0.5f && rt_poc::GiKeepUnknown()) rt_gi_prefilter += 4.f;
    // 8: the seamless gather (Dec 5 2026): the pre-blur always on at full radius (rt_poc::GiGatherEnabled).
    if (rt_gi && rt_poc::GiGatherEnabled()) {
      rt_gi_prefilter += 8.f;
      rt_gi_prefilter_radius = rt_poc::GiGatherRadius();
    } else if (rt_gi && rt_poc::GiPrefilterEnabled()) {
      rt_gi_prefilter += 1.f;
      rt_gi_prefilter_radius = rt_poc::GiPrefilterRadius();
      rt_gi_fix_frames = rt_poc::GiPrefilterFixFrames();
    }
#endif
    // The composite's values: the Global Illumination (SSGI) menu's, or RT GI's own while it runs (research builds,
    // Dec 2 pm; the author: RT options independent of the other DGI features). RT GI has no AO term and no second
    // bounce (its rays already see the game's lit image).
    float composite_intensity = std::max(ssgi::g_intensity.load(std::memory_order_relaxed), 0.f);
    float composite_ao = std::clamp(ssgi::g_ao_strength.load(std::memory_order_relaxed), 0.f, 1.f);
    float composite_view = static_cast<float>(ssgi::g_debug_view.load(std::memory_order_relaxed));
    float composite_fade = std::max(ssgi::g_fade_distance.load(std::memory_order_relaxed), 0.f);
    float composite_limit = std::max(ssgi::g_bounce_limit.load(std::memory_order_relaxed), 0.f);
    float second_bounce = std::clamp(ssgi::g_second_bounce.load(std::memory_order_relaxed), 0.f, 1.f)
                          * std::min(std::max(ssgi::g_intensity.load(std::memory_order_relaxed), 0.f), 1.f);
    float denoise_mode =
        static_cast<float>(std::clamp(ssgi::g_denoise_mode.load(std::memory_order_relaxed), 0, 2));
#ifdef DETROIT_RT_POC
    if (rt_gi) {
      composite_intensity = rt_poc::GiIntensity();
      composite_ao = 0.f;
      const int view = rt_poc::GiView();
      composite_view = view == 1 ? 1.f : (view == 2 ? 6.f : (view == 3 ? 7.f : (view == 4 ? 11.f : 0.f)));
      composite_fade = rt_poc::GiFadeDistance();
      composite_limit = rt_poc::GiBounceLimit();
      second_bounce = 0.f;
      denoise_mode = 0.f;  // Full (SVGF turns it to Off below)
    }
#endif
    const ssgi::Constants constants = {
        .viewport = {width, height, 1.f / width, 1.f / height},
        .ndc_to_view = {2.f * tan_x, -2.f * tan_y, -tan_x, tan_y},
        .camera = {-near_plane, -depth_c, 0.9f * near_plane / depth_c,
                   static_cast<float>(
                       ssgi::g_frame_index.fetch_add(1u, std::memory_order_relaxed) % 64u)},
        .gi = {std::max(ssgi::g_radius.load(std::memory_order_relaxed), 0.01f),
               std::max(ssgi::g_thickness.load(std::memory_order_relaxed), 0.001f),
               preset.slice_count, preset.steps_per_slice},
        .composite = {composite_intensity, composite_ao, composite_view, 3.3f},
        .temporal = {history_valid ? 1.f : 0.f,
                     1.f - std::clamp(ssgi::g_temporal_smoothing.load(std::memory_order_relaxed),
                                      0.f, 0.95f),
                     ssgi::kTemporalDepthTolerance, ssgi::kColorMipOffset},
        .resolution = {static_cast<float>(gi_extent.width),
                       static_cast<float>(gi_extent.height),
                       half_resolution ? 1.f : 0.f,
                       // Loop gain of the second bounce; intensity above 100%
                       // is not fed back, so the feedback always converges.
                       second_bounce},
        .method = {static_cast<float>(gi_method),
                   static_cast<float>(
                       std::clamp(ssgi::g_profile.load(std::memory_order_relaxed), 0, 4)),
                   game_normals_view != VK_NULL_HANDLE ? 1.f : 0.f,
                   // With SVGF the composite only upsamples (Denoise Mode Off): the
                   // a-trous passes already did the spatial filtering.
                   svgf ? 2.f : denoise_mode},
        .limits = {composite_fade, composite_limit, ssgi::kBounceLimitFloor,
                   // Compare split: first render-resolution pixel column that gets GI.
                   split_pixels},
        .svgf = {svgf ? 1.f : 0.f,
                 rt_gi && ssgi::g_rt_gi_luma_sigma.load(std::memory_order_relaxed) > 0.f
                     ? ssgi::g_rt_gi_luma_sigma.load(std::memory_order_relaxed)
                     : ssgi::kSvgfLumaSigma,
                 ssgi::kSvgfNormalPower,
                 ssgi::kSvgfDepthSigma},
        .extra = {albedo_view != VK_NULL_HANDLE ? 1.f : 0.f, rt_gi_temporal, rt_gi_frames,
                  lighting_view != VK_NULL_HANDLE ? 1.f : 0.f},
        .extra2 = {wet_mask ? 1.f : 0.f, rt_gi_prefilter, rt_gi_prefilter_radius, rt_gi_fix_frames},
        .extra3 = {std::clamp(ssgi::g_rt_gi_clamp_gamma.load(std::memory_order_relaxed), 0.1f, 8.f),
                   std::clamp(ssgi::g_rt_gi_clamp_drop.load(std::memory_order_relaxed), 0.f, 16.f),
                   glass_view != VK_NULL_HANDLE ? 1.f : 0.f, 0.f},
    };
    std::memcpy(resources.constants_mapped, &constants, sizeof(constants));

    // The game's depth view can change between frames.
    const VkDescriptorImageInfo depth_info = {
        ssgi_sampler,
        FromOpaque<VkImageView>(prepare_info.depth.image_view),
        static_cast<VkImageLayout>(prepare_info.depth.layout),
    };
    using Bindings = adapter_shaders::SsgiBindings;
    const std::array<VkDescriptorImageInfo, 12u> frame_images = {{
        depth_info,
        {ssgi_sampler, FromOpaque<VkImageView>(prepare_info.motion_vectors.image_view),
         static_cast<VkImageLayout>(prepare_info.motion_vectors.layout)},
        {ssgi_sampler, ssgi_history.gi[read_index].view, VK_IMAGE_LAYOUT_GENERAL},
        {ssgi_sampler, ssgi_history.depth[read_index].view, VK_IMAGE_LAYOUT_GENERAL},
        {VK_NULL_HANDLE, ssgi_history.gi[write_index].view, VK_IMAGE_LAYOUT_GENERAL},
        {VK_NULL_HANDLE, ssgi_history.depth[write_index].view, VK_IMAGE_LAYOUT_GENERAL},
        // The composite's GI: the SVGF output (the last pass's image: B after an even count) or the accumulated GI.
        {ssgi_sampler,
         svgf ? resources.svgf_color[(svgf_passes - 1u) & 1u].view : ssgi_history.gi[write_index].view,
         VK_IMAGE_LAYOUT_GENERAL},
        {ssgi_sampler,
         game_normals_view != VK_NULL_HANDLE ? game_normals_view : resources.normal_fallback.view,
         VK_IMAGE_LAYOUT_GENERAL},
        {ssgi_sampler, ssgi_history.moments[read_index].view, VK_IMAGE_LAYOUT_GENERAL},
        {VK_NULL_HANDLE, ssgi_history.moments[write_index].view, VK_IMAGE_LAYOUT_GENERAL},
        {ssgi_sampler, ssgi_history.gi[write_index].view, VK_IMAGE_LAYOUT_GENERAL},
        {ssgi_sampler, ssgi_history.moments[write_index].view, VK_IMAGE_LAYOUT_GENERAL},
    }};
    const std::array<std::pair<std::uint32_t, VkDescriptorType>, 12u> frame_bindings = {{
        {Bindings::kNativeDepth, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER},
        {Bindings::kMotionVectors, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER},
        {Bindings::kHistoryGI, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER},
        {Bindings::kHistoryDepth, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER},
        {Bindings::kOutHistoryGI, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
        {Bindings::kOutHistoryDepth, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
        {Bindings::kAccumulatedGI, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER},
        {Bindings::kGameNormals, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER},
        {Bindings::kMomentsHistory, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER},
        {Bindings::kOutMoments, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
        {Bindings::kSvgfSource, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER},
        {Bindings::kSvgfMoments, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER},
    }};
    std::array<VkWriteDescriptorSet, 12u> frame_writes = {};
    for (std::size_t index = 0u; index < frame_writes.size(); ++index) {
      frame_writes[index] = {
          VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, resources.descriptor_set,
          frame_bindings[index].first, 0u, 1u, frame_bindings[index].second,
          &frame_images[index], nullptr, nullptr};
    }
    procedures.update_descriptor_sets(
        device, static_cast<std::uint32_t>(frame_writes.size()), frame_writes.data(), 0u,
        nullptr);

    if (rt_gi) {
      const VkDescriptorImageInfo rt_gi_info = {ssgi_sampler, rt_gi_view, VK_IMAGE_LAYOUT_GENERAL};
      const VkWriteDescriptorSet rt_gi_write = {
          VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, resources.descriptor_set, Bindings::kRtGi, 0u, 1u,
          VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &rt_gi_info, nullptr, nullptr};
      procedures.update_descriptor_sets(device, 1u, &rt_gi_write, 0u, nullptr);
    }
    {
      // Always written (the composite reads it whenever extra.x = 1; the colour MIPs stand in otherwise).
      const VkDescriptorImageInfo albedo_info = {
          ssgi_sampler, albedo_view != VK_NULL_HANDLE ? albedo_view : resources.color.view, VK_IMAGE_LAYOUT_GENERAL};
      const VkWriteDescriptorSet albedo_write = {
          VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, resources.descriptor_set, Bindings::kGameAlbedo, 0u, 1u,
          VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &albedo_info, nullptr, nullptr};
      procedures.update_descriptor_sets(device, 1u, &albedo_write, 0u, nullptr);
    }
    {
      // The lighting split (Dec 2 2026 evening), always written (read only when extra.w = 1).
      const VkDescriptorImageInfo lighting_info = {
          ssgi_sampler, lighting_view != VK_NULL_HANDLE ? lighting_view : resources.color.view,
          VK_IMAGE_LAYOUT_GENERAL};
      const VkWriteDescriptorSet lighting_write = {
          VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, resources.descriptor_set, Bindings::kGameLighting, 0u, 1u,
          VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &lighting_info, nullptr, nullptr};
      procedures.update_descriptor_sets(device, 1u, &lighting_write, 0u, nullptr);
      // The material info (item 5), always written with it (read only when extra.w = 1).
      const VkDescriptorImageInfo game_info = {
          ssgi_sampler, info_view != VK_NULL_HANDLE ? info_view : resources.color.view, VK_IMAGE_LAYOUT_GENERAL};
      const VkWriteDescriptorSet info_write = {
          VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, resources.descriptor_set, Bindings::kGameInfo, 0u, 1u,
          VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &game_info, nullptr, nullptr};
      procedures.update_descriptor_sets(device, 1u, &info_write, 0u, nullptr);
      // The glass layer, always written (read only when extra3.z = 1).
      const VkDescriptorImageInfo glass_info = {
          ssgi_sampler, glass_view != VK_NULL_HANDLE ? glass_view : resources.color.view, VK_IMAGE_LAYOUT_GENERAL};
      const VkWriteDescriptorSet glass_write = {
          VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, resources.descriptor_set, Bindings::kGlassLayer, 0u, 1u,
          VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &glass_info, nullptr, nullptr};
      procedures.update_descriptor_sets(device, 1u, &glass_write, 0u, nullptr);
    }

    const auto command_buffer = prepare_info.command_buffer;
    // (The G-buffer extras were moved to GENERAL by GbufferExtras above, once per G-buffer begin.)
    if (albedo_view != VK_NULL_HANDLE) albedo_probe::NoteAlbedoRead();

    // GPU time of the previous recording of this command buffer.
    const bool timing = resources.query_pool != VK_NULL_HANDLE;
    if (timing && resources.timing_pending) {
      std::array<std::uint64_t, kSsgiTimestamps> timestamps = {};
      const std::uint32_t last = kSsgiTimestamps - 1u;
      if (ssgi_procedures.get_query_pool_results(
              device, resources.query_pool, 0u, kSsgiTimestamps, sizeof(timestamps), timestamps.data(),
              sizeof(std::uint64_t), VK_QUERY_RESULT_64_BIT)
              == VK_SUCCESS
          && timestamps[last] > timestamps[0u]) {
        const double tick_ms = physical_device_properties.limits.timestampPeriod * 1e-6;
        const double ms = static_cast<double>(timestamps[last] - timestamps[0u]) * tick_ms;
        if (ms < 100.0) {
          const float previous = ssgi::g_gpu_time_ms.load(std::memory_order_relaxed);
          const float smoothed = previous > 0.f
                                     ? previous * 0.9f + static_cast<float>(ms) * 0.1f
                                     : static_cast<float>(ms);
          ssgi::g_gpu_time_ms.store(smoothed, std::memory_order_relaxed);
#ifdef DETROIT_RT_POC
          // Per-pass times (Dec 5 2026, optimisation work): averaged and logged every 10 s, test build only.
          if constexpr (renodx::games::detroitbecomehuman::kTestLogs) {
            static std::array<double, kSsgiTimestamps> pass_ms = {};
            static std::uint32_t pass_frames = 0u;
            static std::uint64_t pass_log_ms = 0u;
            for (std::uint32_t index = 1u; index < kSsgiTimestamps; ++index) {
              if (timestamps[index] >= timestamps[index - 1u]) {
                pass_ms[index] += static_cast<double>(timestamps[index] - timestamps[index - 1u]) * tick_ms;
              }
            }
            pass_ms[0u] += ms;
            ++pass_frames;
            if (pass_log_ms == 0u) pass_log_ms = now;
            if (now >= pass_log_ms + 10000u && pass_frames != 0u) {
              const double n = static_cast<double>(pass_frames);
              rt_poc::LogText(std::format(
                  "SSGI pass times ({} frames, GI {}x{} of {}x{}, method {}, {} samples, {}): all {:.2f} ms = "
                  "prefilter {:.2f}, CORTAO prepass {:.2f}, trace {:.2f}, temporal {:.2f}, SVGF {:.2f}, "
                  "composite {:.2f}",
                  pass_frames, gi_extent.width, gi_extent.height, extent.width, extent.height, gi_method,
                  cortao_samples, svgf ? "SVGF" : "Standard denoiser", pass_ms[0u] / n, pass_ms[1u] / n,
                  pass_ms[2u] / n, pass_ms[3u] / n, pass_ms[4u] / n, pass_ms[5u] / n, pass_ms[6u] / n));
              pass_ms = {};
              pass_frames = 0u;
              pass_log_ms = now;
            }
          }
#endif
        }
      }
      resources.timing_pending = false;
    }
    if (timing) ssgi_procedures.cmd_reset_query_pool(command_buffer, resources.query_pool, 0u, kSsgiTimestamps);
    // A timestamp after a pass (1 prefilter, 2 CORTAO prepass, 3 trace, 4 temporal, 5 SVGF, 6 composite).
    const auto stamp = [&](std::uint32_t index) {
      if (timing) {
        ssgi_procedures.cmd_write_timestamp(
            command_buffer, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, resources.query_pool, index);
      }
    };

    constexpr VkAccessFlags kReadWrite = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    // Color: prepare's write -> our read/write. SSGI images: contents are fully
    // rewritten every frame, so they are discarded (UNDEFINED -> GENERAL).
    const std::array begin_barriers = {
        SsgiImageBarrier(bundle->color.image, 1u, VK_IMAGE_LAYOUT_GENERAL,
                         VK_ACCESS_SHADER_WRITE_BIT, kReadWrite),
        SsgiImageBarrier(resources.depth.image, resources.depth.mip_count,
                         VK_IMAGE_LAYOUT_UNDEFINED, 0u, VK_ACCESS_SHADER_WRITE_BIT),
        SsgiImageBarrier(resources.color.image, resources.color.mip_count,
                         VK_IMAGE_LAYOUT_UNDEFINED, 0u, VK_ACCESS_SHADER_WRITE_BIT),
        SsgiImageBarrier(resources.gi.image, 1u, VK_IMAGE_LAYOUT_UNDEFINED, 0u,
                         VK_ACCESS_SHADER_WRITE_BIT),
        SsgiImageBarrier(resources.edges.image, 1u, VK_IMAGE_LAYOUT_UNDEFINED, 0u,
                         VK_ACCESS_SHADER_WRITE_BIT),
        // Placeholder for absent game normals: never read, only kept in GENERAL.
        SsgiImageBarrier(resources.normal_fallback.image, 1u, VK_IMAGE_LAYOUT_UNDEFINED, 0u,
                         VK_ACCESS_SHADER_READ_BIT),
        // History written this frame: fully rewritten, so discard.
        SsgiImageBarrier(ssgi_history.gi[write_index].image, 1u, VK_IMAGE_LAYOUT_UNDEFINED, 0u,
                         VK_ACCESS_SHADER_WRITE_BIT),
        SsgiImageBarrier(ssgi_history.depth[write_index].image, 1u, VK_IMAGE_LAYOUT_UNDEFINED,
                         0u, VK_ACCESS_SHADER_WRITE_BIT),
        // History read this frame: last frame's compute writes -> reads.
        SsgiImageBarrier(ssgi_history.gi[read_index].image, 1u,
                         ssgi_history.initialized[read_index] ? VK_IMAGE_LAYOUT_GENERAL
                                                              : VK_IMAGE_LAYOUT_UNDEFINED,
                         VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT),
        SsgiImageBarrier(ssgi_history.depth[read_index].image, 1u,
                         ssgi_history.initialized[read_index] ? VK_IMAGE_LAYOUT_GENERAL
                                                              : VK_IMAGE_LAYOUT_UNDEFINED,
                         VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT),
        // SVGF moments: written every frame (discard), last frame's read.
        SsgiImageBarrier(ssgi_history.moments[write_index].image, 1u, VK_IMAGE_LAYOUT_UNDEFINED,
                         0u, VK_ACCESS_SHADER_WRITE_BIT),
        SsgiImageBarrier(ssgi_history.moments[read_index].image, 1u,
                         ssgi_history.initialized[read_index] ? VK_IMAGE_LAYOUT_GENERAL
                                                              : VK_IMAGE_LAYOUT_UNDEFINED,
                         VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT),
        // SVGF ping-pong images: rewritten every frame they are used (discard).
        SsgiImageBarrier(resources.svgf_color[0u].image, 1u, VK_IMAGE_LAYOUT_UNDEFINED, 0u,
                         VK_ACCESS_SHADER_WRITE_BIT),
        SsgiImageBarrier(resources.svgf_color[1u].image, 1u, VK_IMAGE_LAYOUT_UNDEFINED, 0u,
                         VK_ACCESS_SHADER_WRITE_BIT),
        SsgiImageBarrier(resources.svgf_variance[0u].image, 1u, VK_IMAGE_LAYOUT_UNDEFINED, 0u,
                         VK_ACCESS_SHADER_WRITE_BIT),
        SsgiImageBarrier(resources.svgf_variance[1u].image, 1u, VK_IMAGE_LAYOUT_UNDEFINED, 0u,
                         VK_ACCESS_SHADER_WRITE_BIT),
        // The wet-surface mask (item 5): rewritten every frame it is used (discard); kept in GENERAL otherwise.
        SsgiImageBarrier(resources.wet_mask.image, 1u, VK_IMAGE_LAYOUT_UNDEFINED, 0u, VK_ACCESS_SHADER_WRITE_BIT),
    };
    CmdComputeBarrier(command_buffer, begin_barriers);
    if (rt_gi) {
      // The RT pass's GI image (written earlier on this queue, at the game's SSR pass) -> the import.
      const VkMemoryBarrier rt_gi_ready = {
          VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT};
      procedures.cmd_pipeline_barrier(
          command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0u, 1u,
          &rt_gi_ready, 0u, nullptr, 0u, nullptr);
    }
    if (timing) {
      ssgi_procedures.cmd_write_timestamp(
          command_buffer, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, resources.query_pool, 0u);
    }

    procedures.cmd_bind_pipeline(
        command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, ssgi_prefilter_pipeline);
    procedures.cmd_bind_descriptor_sets(
        command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, ssgi_pipeline_layout, 0u, 1u,
        &resources.descriptor_set, 0u, nullptr);
    procedures.cmd_dispatch(
        command_buffer,
        DispatchCount(extent.width, adapter_shaders::kSsgiPrefilterTile[0u]),
        DispatchCount(extent.height, adapter_shaders::kSsgiPrefilterTile[1u]),
        1u);
    stamp(1u);

    const std::array depth_ready = {
        SsgiImageBarrier(resources.depth.image, resources.depth.mip_count,
                         VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_SHADER_WRITE_BIT,
                         VK_ACCESS_SHADER_READ_BIT),
        SsgiImageBarrier(resources.color.image, resources.color.mip_count,
                         VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_SHADER_WRITE_BIT,
                         VK_ACCESS_SHADER_READ_BIT),
    };
    CmdComputeBarrier(command_buffer, depth_ready);

    VkPipeline main_pipeline = ssgi_main_pipeline;
    if (gi_method == 2) {
      // CORTAO's packed depth + normal chain, rebuilt every frame (contents discarded).
      const std::array packed_begin = {
          SsgiImageBarrier(resources.packed.image, Bindings::kPackedMipCount,
                           VK_IMAGE_LAYOUT_UNDEFINED, 0u, VK_ACCESS_SHADER_WRITE_BIT),
      };
      CmdComputeBarrier(command_buffer, packed_begin);
      procedures.cmd_bind_pipeline(
          command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, ssgi_cortao_prepass_pipeline);
      procedures.cmd_dispatch(
          command_buffer,
          DispatchCount(gi_extent.width, adapter_shaders::kWorkgroupSize[0u]),
          DispatchCount(gi_extent.height, adapter_shaders::kWorkgroupSize[1u]),
          1u);
      const std::array packed_ready = {
          SsgiImageBarrier(resources.packed.image, Bindings::kPackedMipCount,
                           VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_SHADER_WRITE_BIT,
                           VK_ACCESS_SHADER_READ_BIT),
      };
      CmdComputeBarrier(command_buffer, packed_ready);
      main_pipeline = ssgi_cortao_main_pipelines[cortao_samples];
    }
    stamp(2u);
    if (rt_gi) main_pipeline = ssgi_rt_gi_pipeline;  // RT GI: the import in place of the trace
    procedures.cmd_bind_pipeline(
        command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, main_pipeline);
    procedures.cmd_dispatch(
        command_buffer,
        DispatchCount(gi_extent.width, adapter_shaders::kWorkgroupSize[0u]),
        DispatchCount(gi_extent.height, adapter_shaders::kWorkgroupSize[1u]),
        1u);
    stamp(3u);

    const std::array gi_ready = {
        SsgiImageBarrier(resources.gi.image, 1u, VK_IMAGE_LAYOUT_GENERAL,
                         VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT),
        SsgiImageBarrier(resources.edges.image, 1u, VK_IMAGE_LAYOUT_GENERAL,
                         VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT),
    };
    CmdComputeBarrier(command_buffer, gi_ready);

    procedures.cmd_bind_pipeline(
        command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, ssgi_temporal_pipeline);
    procedures.cmd_dispatch(
        command_buffer,
        DispatchCount(gi_extent.width, adapter_shaders::kWorkgroupSize[0u]),
        DispatchCount(gi_extent.height, adapter_shaders::kWorkgroupSize[1u]),
        1u);
    stamp(4u);

    const std::array history_ready = {
        SsgiImageBarrier(ssgi_history.gi[write_index].image, 1u, VK_IMAGE_LAYOUT_GENERAL,
                         VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT),
        SsgiImageBarrier(ssgi_history.moments[write_index].image, 1u, VK_IMAGE_LAYOUT_GENERAL,
                         VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT),
    };
    CmdComputeBarrier(command_buffer, history_ready);

    if (svgf) {
      // Four a-trous iterations at the GI resolution: 0 source -> A, 1 A -> B,
      // 2 B -> A, 3 A -> B. Each one's output is read by the next (and B by the
      // composite).
      for (std::uint32_t iteration = 0u; iteration < svgf_passes; ++iteration) {
        procedures.cmd_bind_pipeline(
            command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, ssgi_svgf_pipelines[iteration]);
        procedures.cmd_dispatch(
            command_buffer,
            DispatchCount(gi_extent.width, adapter_shaders::kWorkgroupSize[0u]),
            DispatchCount(gi_extent.height, adapter_shaders::kWorkgroupSize[1u]),
            1u);
        const std::uint32_t written = iteration & 1u;
        const std::array svgf_ready = {
            SsgiImageBarrier(resources.svgf_color[written].image, 1u, VK_IMAGE_LAYOUT_GENERAL,
                             VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT),
            SsgiImageBarrier(resources.svgf_variance[written].image, 1u,
                             VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_SHADER_WRITE_BIT,
                             VK_ACCESS_SHADER_READ_BIT),
        };
        CmdComputeBarrier(command_buffer, svgf_ready);
#ifdef DETROIT_RT_POC
        // RT GI grain (Dec 5 2026, test word "feedback=1"): the first pass's output becomes the history, as in the
        // SVGF paper (Schied et al. 2017, section 4.3) and NRD ReBLUR (recurrent). The later passes only feed the
        // composite. Iteration 0 has read the history by now (its barrier above).
        if (iteration == 0u && rt_gi && ssgi_procedures.cmd_copy_image != nullptr
            && ssgi::g_rt_gi_feedback.load(std::memory_order_relaxed) != 0) {
          std::array<VkImageMemoryBarrier, 2u> to_copy = {
              SsgiImageBarrier(resources.svgf_color[0u].image, 1u, VK_IMAGE_LAYOUT_GENERAL,
                               VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT),
              SsgiImageBarrier(ssgi_history.gi[write_index].image, 1u, VK_IMAGE_LAYOUT_GENERAL,
                               VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                               VK_ACCESS_TRANSFER_WRITE_BIT),
          };
          procedures.cmd_pipeline_barrier(
              command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0u, 0u,
              nullptr, 0u, nullptr, static_cast<std::uint32_t>(to_copy.size()), to_copy.data());
          VkImageCopy region = {};
          region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
          region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
          region.extent = {gi_extent.width, gi_extent.height, 1u};
          ssgi_procedures.cmd_copy_image(
              command_buffer, resources.svgf_color[0u].image, VK_IMAGE_LAYOUT_GENERAL,
              ssgi_history.gi[write_index].image, VK_IMAGE_LAYOUT_GENERAL, 1u, &region);
          std::array<VkImageMemoryBarrier, 2u> after_copy = {
              SsgiImageBarrier(resources.svgf_color[0u].image, 1u, VK_IMAGE_LAYOUT_GENERAL,
                               VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT),
              SsgiImageBarrier(ssgi_history.gi[write_index].image, 1u, VK_IMAGE_LAYOUT_GENERAL,
                               VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT),
          };
          procedures.cmd_pipeline_barrier(
              command_buffer, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0u, 0u,
              nullptr, 0u, nullptr, static_cast<std::uint32_t>(after_copy.size()), after_copy.data());
        }
#endif
      }
    }
    stamp(5u);

    procedures.cmd_bind_pipeline(
        command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, ssgi_denoise_pipeline);
    procedures.cmd_dispatch(
        command_buffer,
        DispatchCount(extent.width, adapter_shaders::kWorkgroupSize[0u]),
        DispatchCount(extent.height, adapter_shaders::kWorkgroupSize[1u]),
        1u);
    if (wet_mask) {
      // The wet-surface mask (item 5): the composite's writes -> the upscaler's reads (DLSS / FSR, compute), and the
      // hand-off to this thread's evaluate (vulkan_layer.cpp BridgeEvaluate).
      const std::array wet_ready = {SsgiImageBarrier(resources.wet_mask.image, 1u, VK_IMAGE_LAYOUT_GENERAL,
                                                     VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT)};
      CmdComputeBarrier(command_buffer, wet_ready);
      ssgi::t_wet_mask = {ToOpaque(resources.wet_mask.image), ToOpaque(resources.wet_mask.view), extent.width,
                          extent.height};
    }
    stamp(kSsgiTimestamps - 1u);
    if (timing) resources.timing_pending = true;

    // bundle->color remains GENERAL / compute / shader-write, which is exactly
    // the state RecordPrepare's following barrier expects.
    bundle->color.state.layout = VK_IMAGE_LAYOUT_GENERAL;
    bundle->color.state.stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    bundle->color.state.access = VK_ACCESS_SHADER_WRITE_BIT;

    // Both history images were transitioned to GENERAL above.
    ssgi_history.initialized = {true, true};
    ssgi_history.valid = true;
    ssgi_history.last_tick_ms = now;
    ssgi_history.write_index = read_index;
    set_status(cortao_fallback ? Status::kCortaoFallback : Status::kActive);
  }

  // ===========================================================================
  // Contact shadows (Bend Studio's screen-space shadows, for the sun)
  // ===========================================================================

