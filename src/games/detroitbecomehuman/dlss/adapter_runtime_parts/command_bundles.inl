// Impl: per-command-buffer bundles and their descriptor sets.
// Part of adapter_runtime.cpp: included at its original place inside it (rebuild Phase 2, Dec 11 2026: the code
// was moved unchanged, in the same order; not a standalone header).

  static bool BundleDimensionsMatch(
      const ScratchBundle& bundle,
      const AdapterPrepareInfo& prepare_info) {
    return bundle.color.extent.width == prepare_info.render_width
           && bundle.color.extent.height == prepare_info.render_height
           && bundle.dlss_output.extent.width == prepare_info.output_width
           && bundle.dlss_output.extent.height == prepare_info.output_height;
  }

  static void ResetBundleForDiscardedRecording(
      ScratchBundle* bundle,
      VkCommandBuffer command_buffer) {
    if (bundle == nullptr) return;
    bundle->command_buffer = command_buffer;
    bundle->native_motion_vectors = {};
    bundle->native_output = {};
    bundle->native_output_state = {};
    bundle->token = 0u;
    bundle->recording_generation = 1u;
    bundle->prepared_generation = 0u;
    bundle->pack_constants = {};
    bundle->active = false;
    bundle->tainted = false;
    bundle->completion_pending = false;
    bundle->one_time_submit = false;

    // An explicit command-buffer reset or a signaled one-time completion event
    // invalidates the old recording. Every private image is fully overwritten
    // on its next use, so UNDEFINED safely discards its prior contents without
    // requiring knowledge of a partially recorded NGX layout sequence.
    // SSGI images are transitioned from UNDEFINED every frame (their contents
    // are fully rewritten), so they need no state reset here.
    for (auto* allocation : {&bundle->color, &bundle->dlss_output}) {
      allocation->state.layout = VK_IMAGE_LAYOUT_UNDEFINED;
      allocation->state.stage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
      allocation->state.access = 0u;
      allocation->state.contents_valid = false;
    }
  }

  void RecycleBundle(VkCommandBuffer command_buffer) {
    const auto found = bundles.find(command_buffer);
    if (found == bundles.end()) return;

    ScratchBundle bundle = found->second;
    bundles.erase(found);
    if (bundle.completion_event != VK_NULL_HANDLE
        && procedures.reset_event(device, bundle.completion_event)
               != VK_SUCCESS) {
      DestroyBundle(&bundle);
      return;
    }
    ResetBundleForDiscardedRecording(&bundle, VK_NULL_HANDLE);
    // Initialize reserves maximum_scratch_bundles entries, and mapped + idle
    // can never exceed that limit. This push therefore performs no allocation
    // on a command-buffer reset hot path.
    idle_bundles.push_back(bundle);
  }

  void RecordCompletion(ScratchBundle* bundle) const {
    if (bundle == nullptr || bundle->completion_event == VK_NULL_HANDLE) return;
    procedures.cmd_set_event(
        bundle->command_buffer,
        bundle->completion_event,
        // NGX owns its internal command sequence, so completion must cover
        // every earlier stage before its private resources can be recycled.
        VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
    bundle->completion_pending = true;
  }

  bool ValidateDispatchDimensions(const AdapterPrepareInfo& prepare_info) const {
    if (prepare_info.render_width > physical_device_properties.limits.maxImageDimension2D
        || prepare_info.render_height > physical_device_properties.limits.maxImageDimension2D
        || prepare_info.output_width > physical_device_properties.limits.maxImageDimension2D
        || prepare_info.output_height > physical_device_properties.limits.maxImageDimension2D) {
      return false;
    }
    const auto render_groups_x = DispatchCount(
        prepare_info.render_width,
        adapter_shaders::kWorkgroupSize[0u]);
    const auto render_groups_y = DispatchCount(
        prepare_info.render_height,
        adapter_shaders::kWorkgroupSize[1u]);
    const auto output_groups_x = DispatchCount(
        prepare_info.output_width,
        adapter_shaders::kWorkgroupSize[0u]);
    const auto output_groups_y = DispatchCount(
        prepare_info.output_height,
        adapter_shaders::kWorkgroupSize[1u]);
    return render_groups_x <= physical_device_properties.limits.maxComputeWorkGroupCount[0u]
           && render_groups_y
                  <= physical_device_properties.limits.maxComputeWorkGroupCount[1u]
           && output_groups_x
                  <= physical_device_properties.limits.maxComputeWorkGroupCount[0u]
           && output_groups_y
                  <= physical_device_properties.limits.maxComputeWorkGroupCount[1u];
  }

  bool ValidatePrepareInfo(const AdapterPrepareInfo& prepare_info) const {
    if (prepare_info.command_buffer == VK_NULL_HANDLE || prepare_info.render_width == 0u
        || prepare_info.render_height == 0u || prepare_info.output_width == 0u
        || prepare_info.output_height == 0u) {
      return false;
    }
    const auto& color = prepare_info.current_color;
    const auto& depth = prepare_info.depth;
    const auto& motion = prepare_info.motion_vectors;
    const auto& output = prepare_info.output_color_pass;
    const auto& output_state = prepare_info.output_color_pass_state;
    const VkAccessFlags output_access =
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    const bool exact_output_state =
        output_state.image == FromOpaque<VkImage>(output.image)
        && output_state.image_view == FromOpaque<VkImageView>(output.image_view)
        && output_state.range.aspectMask == VK_IMAGE_ASPECT_COLOR_BIT
        && output_state.range.baseMipLevel == output.mip_level
        && output_state.range.levelCount == 1u
        && output_state.range.baseArrayLayer == output.array_layer
        && output_state.range.layerCount == 1u
        && output_state.format == kNativeOutputFormat
        && (output_state.usage & VK_IMAGE_USAGE_STORAGE_BIT) != 0u
        && output_state.layout == VK_IMAGE_LAYOUT_GENERAL
        && output_state.stage == VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
        && (output_state.access & output_access) != 0u
        && (output_state.access & ~output_access) == 0u
        && output_state.queue_family == VK_QUEUE_FAMILY_IGNORED
        && output_state.contents_valid;
    return color.image != 0u && color.image_view != 0u
           && color.format == kNativeCurrentColorFormat
           && color.width >= prepare_info.render_width
           && color.height >= prepare_info.render_height
           && IsSampledLayout(static_cast<VkImageLayout>(color.layout))
           && depth.image != 0u && depth.image_view != 0u
           && depth.format == kNativeDepthFormat
           && depth.width >= prepare_info.render_width
           && depth.height >= prepare_info.render_height
           && IsDepthReadLayout(static_cast<VkImageLayout>(depth.layout))
           && motion.image != 0u && motion.image_view != 0u
           && motion.format == kNativeMotionVectorFormat
           && motion.width >= prepare_info.render_width
           && motion.height >= prepare_info.render_height
           && IsSampledLayout(static_cast<VkImageLayout>(motion.layout))
           && output.image != 0u && output.image_view != 0u
           && output.format == kNativeOutputFormat
           && output.width >= prepare_info.output_width
           && output.height >= prepare_info.output_height
           && output.layout == VK_IMAGE_LAYOUT_GENERAL
           && exact_output_state
           && std::isfinite(prepare_info.dlaa_sharpening)
           && prepare_info.dlaa_sharpening >= 0.f
           && prepare_info.dlaa_sharpening <= 1.f
           && std::isfinite(prepare_info.dlaa_sharpening_normalization)
           && prepare_info.dlaa_sharpening_normalization >= 1.f
           && ValidateDispatchDimensions(prepare_info);
  }

  void UpdateFrameDescriptors(
      ScratchBundle* bundle,
      const AdapterPrepareInfo& prepare_info) const {
    const std::array<VkDescriptorImageInfo, 2u> images = {{
        {
            sampler,
            FromOpaque<VkImageView>(prepare_info.current_color.image_view),
            static_cast<VkImageLayout>(prepare_info.current_color.layout),
        },
        {
            VK_NULL_HANDLE,
            FromOpaque<VkImageView>(prepare_info.output_color_pass.image_view),
            VK_IMAGE_LAYOUT_GENERAL,
        },
    }};
    const std::array<VkWriteDescriptorSet, 2u> writes = {{
        {
            VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            nullptr,
            bundle->prepare_descriptor_set,
            adapter_shaders::PrepareColorMotionBindings::kCurrentColor,
            0u,
            1u,
            VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            &images[0u],
            nullptr,
            nullptr,
        },
        {
            VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            nullptr,
            bundle->pack_descriptor_set,
            adapter_shaders::PackColorBindings::kOutputColorPass,
            0u,
            1u,
            VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            &images[1u],
            nullptr,
            nullptr,
        },
    }};
    procedures.update_descriptor_sets(
        device,
        static_cast<std::uint32_t>(writes.size()),
        writes.data(),
        0u,
        nullptr);
  }

  void RecordPrepare(
      ScratchBundle* bundle,
      const AdapterPrepareInfo& prepare_info) const {
    const gpu_crash::Scope crash_mark(bundle->command_buffer, gpu_crash::Pass::kAdapterPrepare);
    const std::array before_prepare_plans = {
        renodx::utils::dlss::vulkan::PlanScratchStorageWrite(bundle->color.state),
        renodx::utils::dlss::vulkan::PlanScratchStorageWrite(
            bundle->dlss_output.state),
    };
    const std::array before_prepare = {
        before_prepare_plans[0u].barrier,
        before_prepare_plans[1u].barrier,
    };
    procedures.cmd_pipeline_barrier(
        prepare_info.command_buffer,
        before_prepare_plans[0u].source_stage
            | before_prepare_plans[1u].source_stage,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0u,
        0u,
        nullptr,
        0u,
        nullptr,
        static_cast<std::uint32_t>(before_prepare.size()),
        before_prepare.data());
    for (auto* state : {&bundle->color.state, &bundle->dlss_output.state}) {
      state->layout = VK_IMAGE_LAYOUT_GENERAL;
      state->stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
      state->access = VK_ACCESS_SHADER_WRITE_BIT;
    }

    procedures.cmd_bind_pipeline(
        prepare_info.command_buffer,
        VK_PIPELINE_BIND_POINT_COMPUTE,
        prepare_pipeline);
    procedures.cmd_bind_descriptor_sets(
        prepare_info.command_buffer,
        VK_PIPELINE_BIND_POINT_COMPUTE,
        prepare_pipeline_layout,
        0u,
        1u,
        &bundle->prepare_descriptor_set,
        0u,
        nullptr);
    procedures.cmd_dispatch(
        prepare_info.command_buffer,
        DispatchCount(prepare_info.render_width, adapter_shaders::kWorkgroupSize[0u]),
        DispatchCount(prepare_info.render_height, adapter_shaders::kWorkgroupSize[1u]),
        1u);
    bundle->color.state.contents_valid = true;
    // Detroit SSGI reads and rewrites the prepared color while it is still in
    // GENERAL/compute-write state; the barrier below then hands it to FSR/DLSS.
    RecordSsgi(bundle, prepare_info);
    // Contact shadows darken the result in the same state (after the GI, so
    // its debug views show the mask alone).
    RecordContactShadows(bundle, prepare_info);
#ifdef DETROIT_RT_POC
    // RT reflections on glass (Dec 8 2026, RtPocGlass, Off by default): this frame's change to the game's glass
    // reflection, added where its glass layer shows glass (the colour stays GENERAL / compute-written).
    rt_poc::RecordGlassComposite(prepare_info.command_buffer, bundle->color.view, prepare_info.render_width,
                                 prepare_info.render_height);
    // Ray-tracing proof of concept: on a capture frame, this frame's depth as view distance.
    rt_poc::RecordPrepare(
        prepare_info.command_buffer, FromOpaque<VkImageView>(prepare_info.depth.image_view),
        static_cast<VkImageLayout>(prepare_info.depth.layout), prepare_info.render_width,
        prepare_info.render_height);
#endif
    // Prepare does not write the NGX output, but its transition established the
    // exact GENERAL/storage state that Evaluate will consume and overwrite.
    bundle->dlss_output.state.contents_valid = false;

    const auto after_prepare_plan =
        renodx::utils::dlss::vulkan::PlanPreparedColorSampledRead(
            bundle->color.state);
    const std::array after_prepare = {after_prepare_plan.barrier};
    procedures.cmd_pipeline_barrier(
        prepare_info.command_buffer,
        after_prepare_plan.source_stage,
        after_prepare_plan.destination_stage,
        0u,
        0u,
        nullptr,
        0u,
        nullptr,
        static_cast<std::uint32_t>(after_prepare.size()),
        after_prepare.data());
    bundle->color.state.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    bundle->color.state.stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    bundle->color.state.access = VK_ACCESS_SHADER_READ_BIT;
  }

  // ===========================================================================
  // Detroit SSGI
  // ===========================================================================

  AdapterResult CreateSsgiObjects() {
    if (!LoadDeviceProcedure(&ssgi_procedures.create_buffer, "vkCreateBuffer")
        || !LoadDeviceProcedure(&ssgi_procedures.destroy_buffer, "vkDestroyBuffer")
        || !LoadDeviceProcedure(
            &ssgi_procedures.get_buffer_memory_requirements,
            "vkGetBufferMemoryRequirements")
        || !LoadDeviceProcedure(&ssgi_procedures.bind_buffer_memory, "vkBindBufferMemory")
        || !LoadDeviceProcedure(&ssgi_procedures.map_memory, "vkMapMemory")
        || !LoadDeviceProcedure(&ssgi_procedures.unmap_memory, "vkUnmapMemory")) {
      return Fallback(AdapterDetail::kMissingProcedure);
    }
    ssgi_timing_available =
        LoadDeviceProcedure(&ssgi_procedures.create_query_pool, "vkCreateQueryPool")
        && LoadDeviceProcedure(&ssgi_procedures.destroy_query_pool, "vkDestroyQueryPool")
        && LoadDeviceProcedure(&ssgi_procedures.get_query_pool_results, "vkGetQueryPoolResults")
        && LoadDeviceProcedure(&ssgi_procedures.cmd_reset_query_pool, "vkCmdResetQueryPool")
        && LoadDeviceProcedure(&ssgi_procedures.cmd_write_timestamp, "vkCmdWriteTimestamp")
        && physical_device_properties.limits.timestampComputeAndGraphics == VK_TRUE
        && physical_device_properties.limits.timestampPeriod > 0.f;
#ifdef DETROIT_RT_POC
    if (!LoadDeviceProcedure(&ssgi_procedures.cmd_copy_image, "vkCmdCopyImage")) {
      ssgi_procedures.cmd_copy_image = nullptr;
    }
#endif
    constexpr VkFormatFeatureFlags kSampledStorage =
        VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT;
    if (!SupportsOptimalFormat(kSsgiScalarFormat, kSampledStorage)
        || !SupportsOptimalFormat(kAdaptedColorFormat, kSampledStorage)) {
      return Fallback(AdapterDetail::kUnsupportedFormat);
    }

    const VkSamplerCreateInfo sampler_info = {
        VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        nullptr,
        0u,
        VK_FILTER_NEAREST,
        VK_FILTER_NEAREST,
        VK_SAMPLER_MIPMAP_MODE_NEAREST,
        VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        0.f,
        VK_FALSE,
        1.f,
        VK_FALSE,
        VK_COMPARE_OP_NEVER,
        0.f,
        16.f,
        VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK,
        VK_FALSE,
    };
    VkResult result =
        procedures.create_sampler(device, &sampler_info, nullptr, &ssgi_sampler);
    if (result != VK_SUCCESS) return VulkanError(result);
    VkSamplerCreateInfo linear_sampler_info = sampler_info;
    linear_sampler_info.magFilter = VK_FILTER_LINEAR;
    linear_sampler_info.minFilter = VK_FILTER_LINEAR;
    linear_sampler_info.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    result = procedures.create_sampler(
        device, &linear_sampler_info, nullptr, &ssgi_linear_sampler);
    if (result != VK_SUCCESS) return VulkanError(result);

    using Bindings = adapter_shaders::SsgiBindings;
    std::array<VkDescriptorSetLayoutBinding, Bindings::kCount> bindings = {};
    for (std::uint32_t index = 0u; index < Bindings::kCount; ++index) {
      bindings[index] = {index, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u,
                         VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    }
    for (const auto sampled : {Bindings::kNativeDepth, Bindings::kViewZ, Bindings::kSceneColor,
                               Bindings::kWorkingGI, Bindings::kWorkingEdges,
                               Bindings::kMotionVectors, Bindings::kHistoryGI,
                               Bindings::kHistoryDepth, Bindings::kAccumulatedGI,
                               Bindings::kColorMips, Bindings::kGameNormals,
                               Bindings::kMomentsHistory, Bindings::kSvgfSource,
                               Bindings::kSvgfMoments, Bindings::kSvgfColorA,
                               Bindings::kSvgfColorB, Bindings::kSvgfVarianceA,
                               Bindings::kSvgfVarianceB, Bindings::kRtGi, Bindings::kGameAlbedo,
                               Bindings::kGameLighting, Bindings::kGameInfo, Bindings::kGlassLayer}) {
      bindings[sampled].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    }
    bindings[Bindings::kConstants].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    bindings[Bindings::kPackedData].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    bindings[Bindings::kOccluderTable].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    const VkDescriptorSetLayoutCreateInfo layout_info = {
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        nullptr,
        0u,
        static_cast<std::uint32_t>(bindings.size()),
        bindings.data(),
    };
    result = procedures.create_descriptor_set_layout(
        device, &layout_info, nullptr, &ssgi_descriptor_set_layout);
    if (result != VK_SUCCESS) return VulkanError(result);

    const VkPipelineLayoutCreateInfo pipeline_layout_info = {
        VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        nullptr,
        0u,
        1u,
        &ssgi_descriptor_set_layout,
        0u,
        nullptr,
    };
    result = procedures.create_pipeline_layout(
        device, &pipeline_layout_info, nullptr, &ssgi_pipeline_layout);
    if (result != VK_SUCCESS) return VulkanError(result);

    auto pipeline_result = CreateComputePipeline(
        adapter_shaders::GetSsgiPrefilterSpirv(), ssgi_pipeline_layout,
        &ssgi_prefilter_pipeline);
    if (!pipeline_result.Succeeded()) return pipeline_result;
    pipeline_result = CreateComputePipeline(
        adapter_shaders::GetSsgiMainSpirv(), ssgi_pipeline_layout, &ssgi_main_pipeline);
    if (!pipeline_result.Succeeded()) return pipeline_result;
    pipeline_result = CreateComputePipeline(
        adapter_shaders::GetSsgiTemporalSpirv(), ssgi_pipeline_layout,
        &ssgi_temporal_pipeline);
    if (!pipeline_result.Succeeded()) return pipeline_result;
    pipeline_result = CreateComputePipeline(
        adapter_shaders::GetSsgiDenoiseSpirv(), ssgi_pipeline_layout,
        &ssgi_denoise_pipeline);
    if (!pipeline_result.Succeeded()) return pipeline_result;
    // SVGF GI denoiser (optional): spacing 1, 2, 4, 8 via the iteration constant.
    ssgi_svgf_available = true;
    for (std::uint32_t iteration = 0u; iteration < ssgi::kSvgfIterations; ++iteration) {
      const std::int32_t value = static_cast<std::int32_t>(iteration);
      const VkSpecializationMapEntry entry = {0u, 0u, sizeof(value)};
      const VkSpecializationInfo specialization = {1u, &entry, sizeof(value), &value};
      if (!CreateComputePipeline(adapter_shaders::GetSsgiSvgfSpirv(), ssgi_pipeline_layout,
                                 &ssgi_svgf_pipelines[iteration], &specialization)
               .Succeeded()) {
        ssgi_svgf_available = false;
        break;
      }
    }
#ifdef DETROIT_RT_POC
    // RT GI import (Dec 2). Not fatal: without it RT GI does not run.
    if (!CreateComputePipeline(adapter_shaders::GetRtGiImportSpirv(), ssgi_pipeline_layout, &ssgi_rt_gi_pipeline)
             .Succeeded()) {
      ssgi_rt_gi_pipeline = VK_NULL_HANDLE;
    }
#endif
    return Success();
  }

  void DestroySsgiObjects() {
    DestroySsgiHistory();
    DestroyContactHistory();  // (shares the retired list)
    for (auto& retired : ssgi_retired_images) DestroyImage(&retired.image);
    ssgi_retired_images.clear();
    DestroySsgiScratch(&ssgi_scratch);
    for (auto& retired : ssgi_retired_scratch) DestroySsgiScratch(&retired.scratch);
    ssgi_retired_scratch.clear();
    for (auto* pipeline : {&ssgi_prefilter_pipeline, &ssgi_main_pipeline,
                           &ssgi_temporal_pipeline, &ssgi_denoise_pipeline, &ssgi_rt_gi_pipeline}) {
      if (*pipeline != VK_NULL_HANDLE) {
        procedures.destroy_pipeline(device, *pipeline, nullptr);
        *pipeline = VK_NULL_HANDLE;
      }
    }
    for (auto& pipeline : ssgi_svgf_pipelines) {
      if (pipeline != VK_NULL_HANDLE) {
        procedures.destroy_pipeline(device, pipeline, nullptr);
        pipeline = VK_NULL_HANDLE;
      }
    }
    ssgi_svgf_available = false;
    for (auto* pipeline : {&ssgi_cortao_prepass_pipeline}) {
      if (*pipeline != VK_NULL_HANDLE) {
        procedures.destroy_pipeline(device, *pipeline, nullptr);
        *pipeline = VK_NULL_HANDLE;
      }
    }
    for (auto& pipeline : ssgi_cortao_main_pipelines) {
      if (pipeline != VK_NULL_HANDLE) {
        procedures.destroy_pipeline(device, pipeline, nullptr);
        pipeline = VK_NULL_HANDLE;
      }
    }
    if (ssgi_cortao_table_buffer != VK_NULL_HANDLE) {
      ssgi_procedures.destroy_buffer(device, ssgi_cortao_table_buffer, nullptr);
      ssgi_cortao_table_buffer = VK_NULL_HANDLE;
    }
    if (ssgi_cortao_table_memory != VK_NULL_HANDLE) {
      procedures.free_memory(device, ssgi_cortao_table_memory, nullptr);
      ssgi_cortao_table_memory = VK_NULL_HANDLE;
    }
    if (ssgi_border_sampler != VK_NULL_HANDLE) {
      procedures.destroy_sampler(device, ssgi_border_sampler, nullptr);
      ssgi_border_sampler = VK_NULL_HANDLE;
    }
    ssgi_cortao_failed = false;
    if (ssgi_pipeline_layout != VK_NULL_HANDLE) {
      procedures.destroy_pipeline_layout(device, ssgi_pipeline_layout, nullptr);
      ssgi_pipeline_layout = VK_NULL_HANDLE;
    }
    if (ssgi_descriptor_set_layout != VK_NULL_HANDLE) {
      procedures.destroy_descriptor_set_layout(device, ssgi_descriptor_set_layout, nullptr);
      ssgi_descriptor_set_layout = VK_NULL_HANDLE;
    }
    if (ssgi_sampler != VK_NULL_HANDLE) {
      procedures.destroy_sampler(device, ssgi_sampler, nullptr);
      ssgi_sampler = VK_NULL_HANDLE;
    }
    if (ssgi_linear_sampler != VK_NULL_HANDLE) {
      procedures.destroy_sampler(device, ssgi_linear_sampler, nullptr);
      ssgi_linear_sampler = VK_NULL_HANDLE;
    }
    ssgi_available = false;
  }

