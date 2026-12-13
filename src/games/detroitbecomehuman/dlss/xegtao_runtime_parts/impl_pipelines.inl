// xegtao_runtime.cpp part: Impl: pipelines, RT AO history and stats, DestroyAll. Included at its original place in xegtao_runtime.cpp (rebuild Phase 4, Dec 13
// 2026: moved unchanged, in the same order; not a standalone header).
  // ---- Pipelines -------------------------------------------------------------
  bool CreatePipeline(std::span<const std::uint32_t> spirv, VkPipelineLayout layout,
                      VkPipeline* pipeline,
                      const VkSpecializationInfo* specialization = nullptr) {
    const VkShaderModuleCreateInfo module_info = {
        VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0u, spirv.size_bytes(), spirv.data()};
    VkShaderModule module = VK_NULL_HANDLE;
    if (procedures.create_shader_module(device, &module_info, nullptr, &module) != VK_SUCCESS) {
      return Fail("vkCreateShaderModule failed for XeGTAO");
    }
    const VkPipelineShaderStageCreateInfo stage = {
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0u,
        VK_SHADER_STAGE_COMPUTE_BIT, module, "main", specialization};
    const VkComputePipelineCreateInfo pipeline_info = {
        VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0u, stage, layout,
        VK_NULL_HANDLE, 0};
    const VkResult result = procedures.create_compute_pipelines(
        device, pipeline_disk_cache::Get(device, get_device_proc_addr), 1u, &pipeline_info, nullptr, pipeline);
    procedures.destroy_shader_module(device, module, nullptr);
    if (result == VK_SUCCESS) pipeline_disk_cache::NoteCreated(spirv.data(), spirv.size_bytes());
    return result == VK_SUCCESS ? true : Fail("vkCreateComputePipelines failed for XeGTAO");
  }

  bool EnsureShared() {
    if (sampler == VK_NULL_HANDLE) {
      const VkSamplerCreateInfo sampler_info = {
          VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, nullptr, 0u, VK_FILTER_NEAREST, VK_FILTER_NEAREST,
          VK_SAMPLER_MIPMAP_MODE_NEAREST, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
          VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
          0.0f, VK_FALSE, 1.0f, VK_FALSE, VK_COMPARE_OP_ALWAYS, 0.0f, VK_LOD_CLAMP_NONE,
          VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK, VK_FALSE};
      if (procedures.create_sampler(device, &sampler_info, nullptr, &sampler) != VK_SUCCESS) {
        return Fail("vkCreateSampler failed for XeGTAO");
      }
    }
    if (set1_layout == VK_NULL_HANDLE) {
      std::array<VkDescriptorSetLayoutBinding, kBindingCount> bindings = {};
      for (std::uint32_t binding = 0u; binding < kBindingCount; ++binding) {
        VkDescriptorType type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        if (binding == kBindingViewZ || binding == kBindingWorkingAO
            || binding == kBindingWorkingEdges || binding == kBindingPackedSampled) {
          type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        } else if (binding == kBindingConstants || binding == kBindingCortaoConstants) {
          type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        } else if (binding == kBindingOccluderLut) {
          type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        }
        bindings[binding] = {binding, type, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
      }
      const VkDescriptorSetLayoutCreateInfo set_layout_info = {
          VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0u,
          static_cast<std::uint32_t>(bindings.size()), bindings.data()};
      if (procedures.create_descriptor_set_layout(device, &set_layout_info, nullptr, &set1_layout)
          != VK_SUCCESS) {
        return Fail("vkCreateDescriptorSetLayout failed for XeGTAO");
      }
    }
    return true;
  }

  static bool SameKey(const KeyedLayout& keyed, const XegtaoGameLayout& game) {
    if (keyed.set0 != game.set0_layout || keyed.push_range_count != game.push_constant_range_count) {
      return false;
    }
    for (std::uint32_t index = 0u; index < keyed.push_range_count; ++index) {
      const auto& a = keyed.push_ranges[index];
      const auto& b = game.push_constant_ranges[index];
      if (a.stageFlags != b.stageFlags || a.offset != b.offset || a.size != b.size) return false;
    }
    return true;
  }

  // Creates the pipeline layout for one hooked dispatch on first use. One game
  // layout per recording point is supported; a different one is refused (the
  // objects may still be referenced by command buffers in flight).
  bool EnsureLayout(const XegtaoGameLayout& game, KeyedLayout* keyed) {
    if (game.set0_layout == VK_NULL_HANDLE || game.push_constant_range_count > 4u) {
      return Fail("the game's AO pipeline layout is not tracked");
    }
    if (keyed->layout != VK_NULL_HANDLE) {
      return SameKey(*keyed, game) ? true : Fail("the game's AO pipeline layout changed");
    }
    if (!EnsureShared()) return false;
    // Set 0 is the game's own layout handle (identically defined = compatible);
    // the push constant ranges mirror the game's so push constants stay valid.
    const std::array<VkDescriptorSetLayout, 2u> set_layouts = {game.set0_layout, set1_layout};
    const VkPipelineLayoutCreateInfo layout_info = {
        VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0u,
        static_cast<std::uint32_t>(set_layouts.size()), set_layouts.data(),
        game.push_constant_range_count,
        game.push_constant_range_count != 0u ? game.push_constant_ranges.data() : nullptr};
    if (procedures.create_pipeline_layout(device, &layout_info, nullptr, &keyed->layout)
        != VK_SUCCESS) {
      keyed->layout = VK_NULL_HANDLE;
      return Fail("vkCreatePipelineLayout failed for XeGTAO");
    }
    keyed->set0 = game.set0_layout;
    keyed->push_ranges = game.push_constant_ranges;
    keyed->push_range_count = game.push_constant_range_count;
    return true;
  }

  // cortao_samples: CORTAO samples per pixel (1..32), ignored for the other methods.
  bool EnsureTracePipelines(const XegtaoGameLayout& game, bool cortao, bool vbao,
                            std::uint32_t cortao_samples) {
    if (!EnsureLayout(game, &trace_layout)) return false;
    if (prefilter_pipeline == VK_NULL_HANDLE
        && !CreatePipeline(kPrefilterSpirv, trace_layout.layout, &prefilter_pipeline)) {
      return false;
    }
    if (vbao) {
      if (vbao_pipeline == VK_NULL_HANDLE
          && !CreatePipeline(kVbaoSpirv, trace_layout.layout, &vbao_pipeline)) {
        return false;
      }
      return true;
    }
    if (!cortao) {
      if (main_pipeline == VK_NULL_HANDLE
          && !CreatePipeline(kMainSpirv, trace_layout.layout, &main_pipeline)) {
        return false;
      }
      return true;
    }
    if (!EnsureCortaoShared()) return false;
    if (cortao_prepass_pipeline == VK_NULL_HANDLE
        && !CreatePipeline(kCortaoPrepassSpirv, trace_layout.layout, &cortao_prepass_pipeline)) {
      return false;
    }
    const std::uint32_t sample_count = std::clamp(cortao_samples, 1u, ssgi::kCortaoMaxSamples);
    auto& main_for_count = cortao_main_pipelines[sample_count];
    if (main_for_count == VK_NULL_HANDLE) {
      // Specialization constant 0 = samples per pixel.
      const VkSpecializationMapEntry entry = {0u, 0u, sizeof(std::uint32_t)};
      const VkSpecializationInfo specialization = {1u, &entry, sizeof(sample_count), &sample_count};
      if (!CreatePipeline(
              kCortaoMainSpirv, trace_layout.layout, &main_for_count, &specialization)) {
        return false;
      }
    }
    return true;
  }

  bool EnsureResolvePipeline(const XegtaoGameLayout& game) {
    if (!EnsureLayout(game, &resolve_layout)) return false;
    if (denoise_pipeline == VK_NULL_HANDLE
        && !CreatePipeline(kDenoiseSpirv, resolve_layout.layout, &denoise_pipeline)) {
      return false;
    }
    return true;
  }

  // The AO history set's layout (shared by RTAO and the Temporal Filter).
  bool EnsureHistorySetLayout() {
    if (rtao_history_set_layout != VK_NULL_HANDLE) return true;
    std::array<VkDescriptorSetLayoutBinding, kRtaoHistoryBindings> bindings = {};
    for (std::uint32_t binding = 0u; binding < kRtaoHistoryBindings; ++binding) {
      bindings[binding] = {binding,
                           binding == 3u ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                           1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    }
    const VkDescriptorSetLayoutCreateInfo set_layout_info = {
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0u,
        static_cast<std::uint32_t>(bindings.size()), bindings.data()};
    if (procedures.create_descriptor_set_layout(device, &set_layout_info, nullptr, &rtao_history_set_layout)
        != VK_SUCCESS) {
      rtao_history_set_layout = VK_NULL_HANDLE;
      return Fail("vkCreateDescriptorSetLayout failed for the AO history");
    }
    return true;
  }

  // The AO Temporal Filter's layout (the HBAO dispatch's set 0 and push ranges, our set 1, the history set 2) and
  // pipeline (Dec 2 2026 evening). A failure turns the filter off for the session (the AO itself still runs).
  bool EnsureAoHistoryPipeline(const XegtaoGameLayout& game) {
    if (ao_history_failed) return Fail("the AO Temporal Filter pipeline could not be created");
    if (procedures.cmd_copy_image == nullptr) {
      ao_history_failed = true;
      return Fail("vkCmdCopyImage is missing (AO Temporal Filter)");
    }
    if (!EnsureLayout(game, &trace_layout)) return false;
    if (ao_history_layout != VK_NULL_HANDLE) {
      return ao_history_layout_set0 == game.set0_layout ? true
                                                        : Fail("AO Temporal Filter: the game's AO layout changed");
    }
    if (!EnsureHistorySetLayout()) {
      ao_history_failed = true;
      return false;
    }
    const std::array<VkDescriptorSetLayout, 3u> set_layouts = {game.set0_layout, set1_layout,
                                                               rtao_history_set_layout};
    const VkPipelineLayoutCreateInfo layout_info = {
        VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0u,
        static_cast<std::uint32_t>(set_layouts.size()), set_layouts.data(),
        game.push_constant_range_count,
        game.push_constant_range_count != 0u ? game.push_constant_ranges.data() : nullptr};
    if (procedures.create_pipeline_layout(device, &layout_info, nullptr, &ao_history_layout) != VK_SUCCESS) {
      ao_history_layout = VK_NULL_HANDLE;
      ao_history_failed = true;
      return Fail("vkCreatePipelineLayout failed for the AO Temporal Filter");
    }
    if (!CreatePipeline(kAoHistorySpirv, ao_history_layout, &ao_history_pipeline)) {
      ao_history_failed = true;
      return false;
    }
    ao_history_layout_set0 = game.set0_layout;
    return true;
  }

#ifdef DETROIT_RT_POC
  // RTAO: the trace's layout (the HBAO dispatch's set 0 and push ranges, our set 1, the RT scene's set
  // 2) and pipeline, created on first use. A failure is final for the session (nothing retries).
  // Set 3 (the RTAO history, Dec 2) is part of the layout of both RTAO pipelines (the trace writes the raw
  // visibility there), so it is bound in every RTAO frame, history on or off.
  bool EnsureRtaoPipeline(const XegtaoGameLayout& game, VkDescriptorSetLayout scene_layout) {
    if (rtao_failed) return Fail("the RTAO pipeline could not be created");
    if (scene_layout == VK_NULL_HANDLE) return Fail("RTAO: the ray-traced scene is not ready");
    if (!EnsureLayout(game, &trace_layout)) return false;
    if (rtao_layout != VK_NULL_HANDLE) {
      if (rtao_layout_set0 == game.set0_layout && rtao_layout_scene == scene_layout) return true;
      return Fail("RTAO: the game's AO layout or the scene layout changed");
    }
    if (!EnsureHistorySetLayout()) {
      rtao_failed = true;
      return false;
    }
    const std::array<VkDescriptorSetLayout, 4u> set_layouts = {game.set0_layout, set1_layout, scene_layout,
                                                               rtao_history_set_layout};
    const VkPipelineLayoutCreateInfo layout_info = {
        VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0u,
        static_cast<std::uint32_t>(set_layouts.size()), set_layouts.data(),
        game.push_constant_range_count,
        game.push_constant_range_count != 0u ? game.push_constant_ranges.data() : nullptr};
    if (procedures.create_pipeline_layout(device, &layout_info, nullptr, &rtao_layout) != VK_SUCCESS) {
      rtao_layout = VK_NULL_HANDLE;
      rtao_failed = true;
      return Fail("vkCreatePipelineLayout failed for RTAO");
    }
    if (!CreatePipeline(kRtaoSpirv, rtao_layout, &rtao_pipeline)
        || !CreatePipeline(kRtaoHistorySpirv, rtao_layout, &rtao_history_pipeline)) {
      rtao_failed = true;
      return false;
    }
    rtao_layout_set0 = game.set0_layout;
    rtao_layout_scene = scene_layout;
    return true;
  }
#endif

  void DestroyRtaoHistory(RtaoHistory* history) {
    // Destroying the pool frees its sets.
    if (history->pool != VK_NULL_HANDLE) procedures.destroy_descriptor_pool(device, history->pool, nullptr);
    DestroyImage(&history->raw);
    for (auto& image : history->cache) DestroyImage(&image);
    *history = {};
  }

  void ReleaseRetiredHistory(bool everything) {
    std::erase_if(rtao_history_retired, [&](std::pair<RtaoHistory, std::uint64_t>& entry) {
      if (!everything && record_counter - entry.second < kRetireRecords) return false;
      DestroyRtaoHistory(&entry.first);
      return true;
    });
  }

  // The counters buffer: video memory the CPU can map when there is some (the shader's atomics stay on
  // the GPU), else host memory.
  bool EnsureRtaoStats() {
    if (rtao_stats != VK_NULL_HANDLE) return true;
    constexpr VkDeviceSize kBytes = (kRtaoStatsBlocks * kRtaoStatsWords + kRtaoProbeBlocksWords) * sizeof(std::uint32_t);
    const VkBufferCreateInfo buffer_info = {
        VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0u, kBytes,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_SHARING_MODE_EXCLUSIVE, 0u, nullptr};
    VkBuffer buffer = VK_NULL_HANDLE;
    if (procedures.create_buffer(device, &buffer_info, nullptr, &buffer) != VK_SUCCESS) {
      return Fail("vkCreateBuffer failed for the RTAO history counters");
    }
    VkMemoryRequirements requirements = {};
    procedures.get_buffer_memory_requirements(device, buffer, &requirements);
    constexpr VkMemoryPropertyFlags kHostCoherent =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    auto memory_type = FindMemoryType(
        requirements.memoryTypeBits, kHostCoherent | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (memory_type == std::numeric_limits<std::uint32_t>::max()) {
      memory_type = FindMemoryType(requirements.memoryTypeBits, kHostCoherent);
    }
    VkDeviceMemory memory = VK_NULL_HANDLE;
    void* mapped = nullptr;
    const VkMemoryAllocateInfo allocate_info = {
        VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, requirements.size, memory_type};
    if (memory_type == std::numeric_limits<std::uint32_t>::max()
        || procedures.allocate_memory(device, &allocate_info, nullptr, &memory) != VK_SUCCESS
        || procedures.bind_buffer_memory(device, buffer, memory, 0u) != VK_SUCCESS
        || procedures.map_memory(device, memory, 0u, VK_WHOLE_SIZE, 0u, &mapped) != VK_SUCCESS) {
      if (memory != VK_NULL_HANDLE) procedures.free_memory(device, memory, nullptr);
      procedures.destroy_buffer(device, buffer, nullptr);
      return Fail("could not allocate or map the RTAO history counters");
    }
    std::memset(mapped, 0, static_cast<std::size_t>(kBytes));
    rtao_stats = buffer;
    rtao_stats_memory = memory;
    rtao_stats_mapped = static_cast<std::uint32_t*>(mapped);
    return true;
  }

  // The history images at the AO size (a new size retires the old ones: frames in flight may still read
  // them; the history starts again).
  bool EnsureRtaoHistory(VkExtent2D extent) {
    if (!EnsureRtaoStats()) return false;
    if (rtao_history.valid && rtao_history.extent.width == extent.width
        && rtao_history.extent.height == extent.height) {
      return true;
    }
    if (rtao_history.valid) {
      rtao_history_retired.emplace_back(rtao_history, record_counter);
      rtao_history = {};
    }
    rtao_history_ready = false;
    if (!SupportsFormat(kRtaoHistoryFormat)) {
      return Fail("R16G16B16A16_SFLOAT sampled+storage images are not supported (RTAO history)");
    }
    RtaoHistory history = {};
    history.extent = extent;
    // (raw: also a copy target, for the AO Temporal Filter: the screen-space main pass writes the slot's AO image.)
    if (!CreateImage(kAoFormat, extent, 1u, &history.raw, VK_IMAGE_USAGE_TRANSFER_DST_BIT)
        || !CreateImage(kRtaoHistoryFormat, extent, 1u, &history.cache[0])
        || !CreateImage(kRtaoHistoryFormat, extent, 1u, &history.cache[1])) {
      DestroyRtaoHistory(&history);
      return false;
    }
    const std::array<VkDescriptorPoolSize, 2u> pool_sizes = {{
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 6u},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2u},
    }};
    const VkDescriptorPoolCreateInfo pool_info = {
        VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0u, 2u,
        static_cast<std::uint32_t>(pool_sizes.size()), pool_sizes.data()};
    if (procedures.create_descriptor_pool(device, &pool_info, nullptr, &history.pool) != VK_SUCCESS) {
      DestroyRtaoHistory(&history);
      return Fail("vkCreateDescriptorPool failed for the RTAO history");
    }
    const std::array<VkDescriptorSetLayout, 2u> layouts = {rtao_history_set_layout, rtao_history_set_layout};
    const VkDescriptorSetAllocateInfo set_info = {
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, history.pool, 2u, layouts.data()};
    if (procedures.allocate_descriptor_sets(device, &set_info, history.sets.data()) != VK_SUCCESS) {
      DestroyRtaoHistory(&history);
      return Fail("vkAllocateDescriptorSets failed for the RTAO history");
    }
    std::array<VkDescriptorImageInfo, 6u> images = {};
    std::array<VkWriteDescriptorSet, 8u> writes = {};
    const VkDescriptorBufferInfo stats_descriptor = {rtao_stats, 0u, VK_WHOLE_SIZE};
    std::uint32_t count = 0u;
    for (std::uint32_t parity = 0u; parity < 2u; ++parity) {
      const std::array<VkImageView, 3u> views = {history.raw.view, history.cache[parity].view,
                                                 history.cache[parity ^ 1u].view};
      for (std::uint32_t binding = 0u; binding < 3u; ++binding) {
        images[parity * 3u + binding] = {VK_NULL_HANDLE, views[binding], VK_IMAGE_LAYOUT_GENERAL};
        writes[count++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, history.sets[parity], binding, 0u, 1u,
                           VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &images[parity * 3u + binding], nullptr, nullptr};
      }
      writes[count++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, history.sets[parity], 3u, 0u, 1u,
                         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &stats_descriptor, nullptr};
    }
    procedures.update_descriptor_sets(device, count, writes.data(), 0u, nullptr);
    history.valid = true;
    rtao_history = history;
    rtao_history_parity = 0u;
    return true;
  }

  // At an RTAO record (frame = this record's number): adds the counters of the frame kRtaoStatsLag records ago
  // to the log's sums and clears its block, then clears this frame's block.
  void CollectRtaoStats(std::uint64_t frame) {
    if (rtao_stats_mapped == nullptr) return;
    auto* old_block = rtao_stats_mapped + ((frame + kRtaoStatsBlocks - kRtaoStatsLag) % kRtaoStatsBlocks) * kRtaoStatsWords;
    if (old_block[0] != 0u) {
      for (std::uint32_t i = 0u; i < 7u; ++i) {
        xegtao::g_rtao_history_stats[i].fetch_add(old_block[i], std::memory_order_relaxed);
      }
      xegtao::g_rtao_history_stats[7].fetch_add(1u, std::memory_order_relaxed);
    }
    std::memset(old_block, 0, kRtaoStatsWords * sizeof(std::uint32_t));
    std::memset(rtao_stats_mapped + (frame % kRtaoStatsBlocks) * kRtaoStatsWords, 0,
                kRtaoStatsWords * sizeof(std::uint32_t));
#if defined(DETROIT_RT_POC) && defined(DETROIT_TEST_TOOLS)
    // The ray probe's block of the same frame (word 0 = 1 when the probe pixel was traced): to rt_poc's log, then
    // marked read.
    std::uint32_t* probe = rtao_stats_mapped + kRtaoStatsBlocks * kRtaoStatsWords
                           + ((frame + kRtaoStatsBlocks - kRtaoStatsLag) % kRtaoStatsBlocks) * xegtao::kRtaoProbeWords;
    if (probe[0] == 1u) {
      rt_poc::NoteAoProbe(probe, xegtao::kRtaoProbeWords);
      probe[0] = 0u;
    }
#endif
  }

  void DestroyAll() {
    pending = {};
    for (auto& slot : slots) {
      if (slot.valid || slot.depth.image != VK_NULL_HANDLE) DestroySlot(&slot);
    }
    ReleaseRetired(true);
    for (auto* pipeline : {&prefilter_pipeline, &main_pipeline, &vbao_pipeline, &denoise_pipeline,
                           &cortao_prepass_pipeline}) {
      if (*pipeline != VK_NULL_HANDLE) procedures.destroy_pipeline(device, *pipeline, nullptr);
      *pipeline = VK_NULL_HANDLE;
    }
    for (auto& pipeline : cortao_main_pipelines) {
      if (pipeline != VK_NULL_HANDLE) procedures.destroy_pipeline(device, pipeline, nullptr);
      pipeline = VK_NULL_HANDLE;
    }
    if (rtao_pipeline != VK_NULL_HANDLE) procedures.destroy_pipeline(device, rtao_pipeline, nullptr);
    rtao_pipeline = VK_NULL_HANDLE;
    if (rtao_layout != VK_NULL_HANDLE) procedures.destroy_pipeline_layout(device, rtao_layout, nullptr);
    rtao_layout = VK_NULL_HANDLE;
#ifdef DETROIT_RT_POC
    if (rtao_history_pipeline != VK_NULL_HANDLE) procedures.destroy_pipeline(device, rtao_history_pipeline, nullptr);
    rtao_history_pipeline = VK_NULL_HANDLE;
#endif
    if (ao_history_pipeline != VK_NULL_HANDLE) procedures.destroy_pipeline(device, ao_history_pipeline, nullptr);
    ao_history_pipeline = VK_NULL_HANDLE;
    if (ao_history_layout != VK_NULL_HANDLE) procedures.destroy_pipeline_layout(device, ao_history_layout, nullptr);
    ao_history_layout = VK_NULL_HANDLE;
    ao_history_layout_set0 = VK_NULL_HANDLE;
    if (rtao_history.valid || rtao_history.raw.image != VK_NULL_HANDLE) DestroyRtaoHistory(&rtao_history);
    ReleaseRetiredHistory(true);
    if (rtao_history_set_layout != VK_NULL_HANDLE) {
      procedures.destroy_descriptor_set_layout(device, rtao_history_set_layout, nullptr);
      rtao_history_set_layout = VK_NULL_HANDLE;
    }
    if (rtao_stats_mapped != nullptr) procedures.unmap_memory(device, rtao_stats_memory);
    rtao_stats_mapped = nullptr;
    if (rtao_stats != VK_NULL_HANDLE) procedures.destroy_buffer(device, rtao_stats, nullptr);
    rtao_stats = VK_NULL_HANDLE;
    if (rtao_stats_memory != VK_NULL_HANDLE) procedures.free_memory(device, rtao_stats_memory, nullptr);
    rtao_stats_memory = VK_NULL_HANDLE;
    rtao_history_ready = false;
    if (lut_buffer != VK_NULL_HANDLE) procedures.destroy_buffer(device, lut_buffer, nullptr);
    if (lut_memory != VK_NULL_HANDLE) procedures.free_memory(device, lut_memory, nullptr);
    lut_buffer = VK_NULL_HANDLE;
    lut_memory = VK_NULL_HANDLE;
    if (border_sampler != VK_NULL_HANDLE) {
      procedures.destroy_sampler(device, border_sampler, nullptr);
      border_sampler = VK_NULL_HANDLE;
    }
    for (auto* keyed : {&trace_layout, &resolve_layout}) {
      if (keyed->layout != VK_NULL_HANDLE) {
        procedures.destroy_pipeline_layout(device, keyed->layout, nullptr);
      }
      *keyed = {};
    }
    if (set1_layout != VK_NULL_HANDLE) {
      procedures.destroy_descriptor_set_layout(device, set1_layout, nullptr);
      set1_layout = VK_NULL_HANDLE;
    }
    if (sampler != VK_NULL_HANDLE) {
      procedures.destroy_sampler(device, sampler, nullptr);
      sampler = VK_NULL_HANDLE;
    }
  }
