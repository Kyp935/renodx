// Impl: contact shadow objects and settings.
// Part of adapter_runtime.cpp: included at its original place inside it (rebuild Phase 2, Dec 11 2026: the code
// was moved unchanged, in the same order; not a standalone header).

  AdapterResult CreateContactObjects() {
    constexpr VkFormatFeatureFlags kSampledStorage =
        VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT;
    if (!SupportsOptimalFormat(kSsgiScalarFormat, kSampledStorage)) {
      return Fallback(AdapterDetail::kUnsupportedFormat);
    }
    // Every image is read with texelFetch; the sampler only completes the
    // combined image-sampler descriptors.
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
        0.f,
        VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK,
        VK_FALSE,
    };
    VkResult result =
        procedures.create_sampler(device, &sampler_info, nullptr, &contact_sampler);
    if (result != VK_SUCCESS) return VulkanError(result);

    using Bindings = adapter_shaders::ContactBindings;
    const std::array<VkDescriptorSetLayoutBinding, Bindings::kCount> bindings = {{
        {Bindings::kDepth, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u,
         VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {Bindings::kMaskOut, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_COMPUTE_BIT,
         nullptr},
        {Bindings::kConstants, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1u,
         VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {Bindings::kMaskIn, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u,
         VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {Bindings::kSceneColorRW, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u,
         VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {Bindings::kShadowCascades, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u,
         VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {Bindings::kShadowStatic, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u,
         VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {Bindings::kGameNormals, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u,
         VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {Bindings::kRtFrame, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {Bindings::kRtStats, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        // Shadow flicker filter (research builds, Dec 2 pm): written only when it runs.
        {Bindings::kHistoryIn, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {Bindings::kHistoryOut, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {Bindings::kMotionVectors, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT,
         nullptr},
        // The game's lighting split (Material Colors; Dec 2 2026 evening): always written (a stand-in when absent).
        {Bindings::kGameLighting, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT,
         nullptr},
        // Item 5 (same evening): the game's material info and the sun's light-array entry; always written.
        {Bindings::kGameInfo, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {Bindings::kSunLight, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        // Dec 3 2026: the lamp / AO extras' inputs (always written; stand-ins when absent) and counters.
        {Bindings::kGameAlbedo, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {Bindings::kLights0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {Bindings::kLights1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {Bindings::kClusterCells, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {Bindings::kClusterIndices, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {Bindings::kExtraStats, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        // Shadows Before Glass (Dec 3 2026): the lit image from before the game's transparency pass (stand-in when
        // absent).
        {Bindings::kOpaqueColor, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {Bindings::kGlassLayer, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    }};
    const VkDescriptorSetLayoutCreateInfo layout_info = {
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        nullptr,
        0u,
        static_cast<std::uint32_t>(bindings.size()),
        bindings.data(),
    };
    result = procedures.create_descriptor_set_layout(
        device, &layout_info, nullptr, &contact_descriptor_set_layout);
    if (result != VK_SUCCESS) return VulkanError(result);

    const VkPipelineLayoutCreateInfo pipeline_layout_info = {
        VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        nullptr,
        0u,
        1u,
        &contact_descriptor_set_layout,
        0u,
        nullptr,
    };
    result = procedures.create_pipeline_layout(
        device, &pipeline_layout_info, nullptr, &contact_pipeline_layout);
    if (result != VK_SUCCESS) return VulkanError(result);

    // The clear and apply passes are one shader (specialization constant 0 = pass).
    for (std::int32_t pass = 0; pass < 2; ++pass) {
      const VkSpecializationMapEntry entry = {0u, 0u, sizeof(std::int32_t)};
      const VkSpecializationInfo specialization = {1u, &entry, sizeof(pass), &pass};
      const auto pipeline_result = CreateComputePipeline(
          adapter_shaders::GetContactApplySpirv(), contact_pipeline_layout,
          pass == 0 ? &contact_clear_pipeline : &contact_apply_pipeline, &specialization);
      if (!pipeline_result.Succeeded()) return pipeline_result;
    }
#ifdef DETROIT_RT_POC
    CreateContactRtStats();  // not fatal: without it, no RT sun shadows
#endif
    CreateContactExtraStats();  // not fatal: without it, the extras are not counted
    // Shadow flicker filter (Dec 2 pm; all builds since the merge): not fatal (the mask goes straight to the apply
    // pass then).
    if (!CreateComputePipeline(adapter_shaders::GetContactHistorySpirv(), contact_pipeline_layout,
                               &contact_history_pipeline)
             .Succeeded()) {
      contact_history_pipeline = VK_NULL_HANDLE;
    }
    return Success();
  }

  // Dec 3 2026: the lamp / AO extras' counters (host-visible, coherent; zeroed once).
  void CreateContactExtraStats() {
    constexpr VkDeviceSize kBytes = kContactExtraStatWords * 4u;
    const VkBufferCreateInfo buffer_info = {
        VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0u, kBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VK_SHARING_MODE_EXCLUSIVE, 0u, nullptr};
    if (ssgi_procedures.create_buffer(device, &buffer_info, nullptr, &contact_extra_stats) != VK_SUCCESS) {
      contact_extra_stats = VK_NULL_HANDLE;
      return;
    }
    VkMemoryRequirements requirements = {};
    ssgi_procedures.get_buffer_memory_requirements(device, contact_extra_stats, &requirements);
    constexpr VkMemoryPropertyFlags kHost = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    // Video memory the CPU can map when there is some (GPU atomics into host memory cross the bus), else host memory.
    auto memory_type = FindMemoryType(requirements.memoryTypeBits, kHost | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (memory_type == std::numeric_limits<std::uint32_t>::max()) {
      memory_type = FindMemoryType(requirements.memoryTypeBits, kHost);
    }
    void* mapped = nullptr;
    const VkMemoryAllocateInfo allocate_info = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, requirements.size,
                                                memory_type};
    if (memory_type == std::numeric_limits<std::uint32_t>::max()
        || procedures.allocate_memory(device, &allocate_info, nullptr, &contact_extra_stats_memory) != VK_SUCCESS
        || ssgi_procedures.bind_buffer_memory(device, contact_extra_stats, contact_extra_stats_memory, 0u)
               != VK_SUCCESS
        || ssgi_procedures.map_memory(device, contact_extra_stats_memory, 0u, VK_WHOLE_SIZE, 0u, &mapped)
               != VK_SUCCESS) {
      if (contact_extra_stats_memory != VK_NULL_HANDLE) {
        procedures.free_memory(device, contact_extra_stats_memory, nullptr);
      }
      ssgi_procedures.destroy_buffer(device, contact_extra_stats, nullptr);
      contact_extra_stats = VK_NULL_HANDLE;
      contact_extra_stats_memory = VK_NULL_HANDLE;
      return;
    }
    std::memset(mapped, 0, kBytes);
    contact_extra_stats_mapped = static_cast<std::uint32_t*>(mapped);
  }

#ifdef DETROIT_RT_POC
  // RT sun shadows (Dec 2): the counters buffer (video memory the CPU maps when there is some).
  void CreateContactRtStats() {
    const VkBufferCreateInfo buffer_info = {
        VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0u, 128u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VK_SHARING_MODE_EXCLUSIVE, 0u, nullptr};
    if (ssgi_procedures.create_buffer(device, &buffer_info, nullptr, &contact_rt_stats) != VK_SUCCESS) {
      contact_rt_stats = VK_NULL_HANDLE;
      return;
    }
    VkMemoryRequirements requirements = {};
    ssgi_procedures.get_buffer_memory_requirements(device, contact_rt_stats, &requirements);
    constexpr VkMemoryPropertyFlags kHost = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    auto memory_type = FindMemoryType(requirements.memoryTypeBits, kHost | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (memory_type == std::numeric_limits<std::uint32_t>::max()) {
      memory_type = FindMemoryType(requirements.memoryTypeBits, kHost);
    }
    void* mapped = nullptr;
    const VkMemoryAllocateInfo allocate_info = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, requirements.size,
                                                memory_type};
    if (memory_type == std::numeric_limits<std::uint32_t>::max()
        || procedures.allocate_memory(device, &allocate_info, nullptr, &contact_rt_stats_memory) != VK_SUCCESS
        || ssgi_procedures.bind_buffer_memory(device, contact_rt_stats, contact_rt_stats_memory, 0u) != VK_SUCCESS
        || ssgi_procedures.map_memory(device, contact_rt_stats_memory, 0u, VK_WHOLE_SIZE, 0u, &mapped) != VK_SUCCESS) {
      if (contact_rt_stats_memory != VK_NULL_HANDLE) procedures.free_memory(device, contact_rt_stats_memory, nullptr);
      ssgi_procedures.destroy_buffer(device, contact_rt_stats, nullptr);
      contact_rt_stats = VK_NULL_HANDLE;
      contact_rt_stats_memory = VK_NULL_HANDLE;
      return;
    }
    static_assert(rt_poc::kShadowStatWords * 4u <= 128u);
    std::memset(mapped, 0, 128u);
    contact_rt_stats_mapped = static_cast<std::uint32_t*>(mapped);
  }

  // The trace pipeline for the RT scene's set layout (created once; a failure is final).
  [[nodiscard]] bool EnsureContactRtPipeline(VkDescriptorSetLayout scene_layout) const {
    if (contact_rt_failed || scene_layout == VK_NULL_HANDLE) return false;
    if (contact_rt_pipeline != VK_NULL_HANDLE) return contact_rt_scene_layout == scene_layout;
    const std::array<VkDescriptorSetLayout, 2u> layouts = {contact_descriptor_set_layout, scene_layout};
    const VkPipelineLayoutCreateInfo layout_info = {
        VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0u, 2u, layouts.data(), 0u, nullptr};
    if (procedures.create_pipeline_layout(device, &layout_info, nullptr, &contact_rt_layout) != VK_SUCCESS) {
      contact_rt_layout = VK_NULL_HANDLE;
      contact_rt_failed = true;
      return false;
    }
    if (!CreateComputePipeline(adapter_shaders::GetRtSunShadowSpirv(), contact_rt_layout, &contact_rt_pipeline)
             .Succeeded()
        || contact_rt_pipeline == VK_NULL_HANDLE) {
      contact_rt_pipeline = VK_NULL_HANDLE;
      contact_rt_failed = true;
      return false;
    }
    contact_rt_scene_layout = scene_layout;
    return true;
  }
#endif

  void DestroyContactObjects() {
    if (contact_extra_stats_mapped != nullptr && ssgi_procedures.unmap_memory != nullptr) {
      ssgi_procedures.unmap_memory(device, contact_extra_stats_memory);
    }
    contact_extra_stats_mapped = nullptr;
    if (contact_extra_stats != VK_NULL_HANDLE && ssgi_procedures.destroy_buffer != nullptr) {
      ssgi_procedures.destroy_buffer(device, contact_extra_stats, nullptr);
    }
    contact_extra_stats = VK_NULL_HANDLE;
    if (contact_extra_stats_memory != VK_NULL_HANDLE) procedures.free_memory(device, contact_extra_stats_memory, nullptr);
    contact_extra_stats_memory = VK_NULL_HANDLE;
#ifdef DETROIT_RT_POC
    if (contact_rt_pipeline != VK_NULL_HANDLE) procedures.destroy_pipeline(device, contact_rt_pipeline, nullptr);
    contact_rt_pipeline = VK_NULL_HANDLE;
    if (contact_rt_layout != VK_NULL_HANDLE) procedures.destroy_pipeline_layout(device, contact_rt_layout, nullptr);
    contact_rt_layout = VK_NULL_HANDLE;
    contact_rt_scene_layout = VK_NULL_HANDLE;
    if (contact_rt_stats_mapped != nullptr && ssgi_procedures.unmap_memory != nullptr) {
      ssgi_procedures.unmap_memory(device, contact_rt_stats_memory);
    }
    contact_rt_stats_mapped = nullptr;
    if (contact_rt_stats != VK_NULL_HANDLE && ssgi_procedures.destroy_buffer != nullptr) {
      ssgi_procedures.destroy_buffer(device, contact_rt_stats, nullptr);
    }
    contact_rt_stats = VK_NULL_HANDLE;
    if (contact_rt_stats_memory != VK_NULL_HANDLE) procedures.free_memory(device, contact_rt_stats_memory, nullptr);
    contact_rt_stats_memory = VK_NULL_HANDLE;
#endif
    for (auto& pipeline : contact_shadow_pipelines) {
      if (pipeline != VK_NULL_HANDLE) {
        procedures.destroy_pipeline(device, pipeline, nullptr);
        pipeline = VK_NULL_HANDLE;
      }
    }
    contact_shadow_pipeline_failed = {};
    for (auto* pipeline : {&contact_clear_pipeline, &contact_apply_pipeline, &contact_history_pipeline}) {
      if (*pipeline != VK_NULL_HANDLE) {
        procedures.destroy_pipeline(device, *pipeline, nullptr);
        *pipeline = VK_NULL_HANDLE;
      }
    }
    if (contact_pipeline_layout != VK_NULL_HANDLE) {
      procedures.destroy_pipeline_layout(device, contact_pipeline_layout, nullptr);
      contact_pipeline_layout = VK_NULL_HANDLE;
    }
    if (contact_descriptor_set_layout != VK_NULL_HANDLE) {
      procedures.destroy_descriptor_set_layout(device, contact_descriptor_set_layout, nullptr);
      contact_descriptor_set_layout = VK_NULL_HANDLE;
    }
    if (contact_sampler != VK_NULL_HANDLE) {
      procedures.destroy_sampler(device, contact_sampler, nullptr);
      contact_sampler = VK_NULL_HANDLE;
    }
    contact_available = false;
  }

  // The shadow pass for a Length preset; created on first use. A failure is
  // remembered (no retry every frame) and only disables contact shadows.
  [[nodiscard]] VkPipeline EnsureContactShadowPipeline(int length) const {
    const auto index =
        static_cast<std::size_t>(std::clamp(length, 0, contact::kLengthCount - 1));
    if (contact_shadow_pipelines[index] != VK_NULL_HANDLE) return contact_shadow_pipelines[index];
    if (contact_shadow_pipeline_failed[index]) return VK_NULL_HANDLE;
    const std::int32_t sample_count = contact::kSampleCounts[index];
    const VkSpecializationMapEntry entry = {0u, 0u, sizeof(std::int32_t)};
    const VkSpecializationInfo specialization = {1u, &entry, sizeof(sample_count),
                                                 &sample_count};
    VkPipeline pipeline = VK_NULL_HANDLE;
    if (!CreateComputePipeline(adapter_shaders::GetContactShadowsSpirv(),
                               contact_pipeline_layout, &pipeline, &specialization)
             .Succeeded()
        || pipeline == VK_NULL_HANDLE) {
      contact_shadow_pipeline_failed[index] = true;
      return VK_NULL_HANDLE;
    }
    contact_shadow_pipelines[index] = pipeline;
    return pipeline;
  }

  // Shaders at start (Dec 8 2026; the author: "precompile as much of the mod as possible", then "Now"): the pipelines this
  // runtime otherwise makes the first time a feature runs are made here, at device creation (the game's loading), so a
  // shader that changed in an update compiles during loading instead of freezing play (Dec 8 test: the changed RT sun
  // shadow shader took 691 ms mid-play). With the saved cache each costs well under a millisecond. Only with the saved
  // pipeline cache on (PipelineCacheFile, default 1).
  // - Contact Shadows: all three Length presets (kept: the same pipelines the pass would make).
  // - SSGI CORTAO: the shared prepass and the main pass for every even sample count (kept).
  // - RT sun shadows: the real layout needs the RT scene's set layout, made later by rt_poc; a copy of that layout with
  //   the same bindings (rt_poc.cpp EnsureScene, 11 bindings) puts the pipeline in the cache, then everything is
  //   destroyed. If rt_poc's bindings ever change, the copy just misses the cache (no harm).
  void PrewarmPipelines() const {
    if (pipeline_disk_cache::Get(device, get_device_proc_addr) == VK_NULL_HANDLE) return;
    const auto started = pipeline_disk_cache::NowUs();
    std::uint32_t made = 0u;
    if (contact_available) {
      for (int length = 0; length < contact::kLengthCount; ++length) {
        if (EnsureContactShadowPipeline(length) != VK_NULL_HANDLE) ++made;
      }
    }
    if (ssgi_available && EnsureSsgiCortaoShared()) {
      ++made;
      for (std::uint32_t samples = 2u; samples <= ssgi::kCortaoMaxSamples; samples += 2u) {
        if (EnsureSsgiCortaoMainPipeline(samples)) ++made;
      }
    }
#ifdef DETROIT_RT_POC
    if (contact_available && rt_poc::ReflectionDeviceReady()) {
      std::array<VkDescriptorSetLayoutBinding, 11> bindings = {};
      for (std::uint32_t i = 0u; i < bindings.size(); ++i) {
        bindings[i] = {i, i == 0u ? VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u,
                       VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
      }
      const VkDescriptorSetLayoutCreateInfo set_info = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr,
                                                        0u, static_cast<std::uint32_t>(bindings.size()),
                                                        bindings.data()};
      VkDescriptorSetLayout scene_copy = VK_NULL_HANDLE;
      VkPipelineLayout layout_copy = VK_NULL_HANDLE;
      VkPipeline pipeline_copy = VK_NULL_HANDLE;
      if (procedures.create_descriptor_set_layout(device, &set_info, nullptr, &scene_copy) == VK_SUCCESS) {
        const std::array<VkDescriptorSetLayout, 2u> layouts = {contact_descriptor_set_layout, scene_copy};
        const VkPipelineLayoutCreateInfo layout_info = {
            VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0u, 2u, layouts.data(), 0u, nullptr};
        if (procedures.create_pipeline_layout(device, &layout_info, nullptr, &layout_copy) == VK_SUCCESS) {
          if (CreateComputePipeline(adapter_shaders::GetRtSunShadowSpirv(), layout_copy, &pipeline_copy).Succeeded()
              && pipeline_copy != VK_NULL_HANDLE) {
            ++made;
            procedures.destroy_pipeline(device, pipeline_copy, nullptr);
          }
          procedures.destroy_pipeline_layout(device, layout_copy, nullptr);
        }
        procedures.destroy_descriptor_set_layout(device, scene_copy, nullptr);
      }
    }
#endif
    if (contact::g_log_hook != nullptr) {
      const std::string text = std::format("Detroit pipeline cache: made {} pipelines at start in {:.1f} ms", made,
                                           static_cast<double>(pipeline_disk_cache::NowUs() - started) / 1000.0);
      contact::g_log_hook(text.c_str());
    }
  }

  void DestroyContactResources(ContactResources* resources) const {
    if (resources == nullptr) return;
    if (resources->descriptor_pool != VK_NULL_HANDLE) {
      procedures.destroy_descriptor_pool(device, resources->descriptor_pool, nullptr);
    }
    if (resources->query_pool != VK_NULL_HANDLE
        && ssgi_procedures.destroy_query_pool != nullptr) {
      ssgi_procedures.destroy_query_pool(device, resources->query_pool, nullptr);
    }
    if (resources->constants_mapped != nullptr && ssgi_procedures.unmap_memory != nullptr) {
      ssgi_procedures.unmap_memory(device, resources->constants_memory);
    }
    if (resources->constants_buffer != VK_NULL_HANDLE
        && ssgi_procedures.destroy_buffer != nullptr) {
      ssgi_procedures.destroy_buffer(device, resources->constants_buffer, nullptr);
    }
    if (resources->constants_memory != VK_NULL_HANDLE) {
      procedures.free_memory(device, resources->constants_memory, nullptr);
    }
    DestroyImage(&resources->mask);
    DestroyImage(&resources->float_fallback);
    DestroyImage(&resources->uint_fallback);
    const bool failed = resources->failed;
    const std::uint64_t failed_at_ms = resources->failed_at_ms;
    *resources = {};
    resources->failed = failed;
    resources->failed_at_ms = failed_at_ms;
  }

  AdapterResult CreateContactResources(ScratchBundle* bundle, VkExtent2D extent) const {
    auto& resources = bundle->contact;
    resources.extent = extent;
    auto result = CreateImage(kSsgiScalarFormat, extent, &resources.mask);
    if (!result.Succeeded()) return result;
    result = CreateImage(kSsgiScalarFormat, {1u, 1u}, &resources.float_fallback);
    if (!result.Succeeded()) return result;
    result = CreateImage(VK_FORMAT_R32_UINT, {1u, 1u}, &resources.uint_fallback);
    if (!result.Succeeded()) return result;

    const VkBufferCreateInfo buffer_info = {
        VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        nullptr,
        0u,
        kContactConstantsBufferSize,
        // (Dec 3 2026: also a stand-in for the storage buffers below; the shader then reads none and writes none.)
        VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VK_SHARING_MODE_EXCLUSIVE,
        0u,
        nullptr,
    };
    VkResult vk_result = ssgi_procedures.create_buffer(
        device, &buffer_info, nullptr, &resources.constants_buffer);
    if (vk_result != VK_SUCCESS) return VulkanError(vk_result);
    VkMemoryRequirements requirements = {};
    ssgi_procedures.get_buffer_memory_requirements(
        device, resources.constants_buffer, &requirements);
    const auto memory_type = FindMemoryType(
        requirements.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (memory_type == std::numeric_limits<std::uint32_t>::max()) {
      return Fallback(AdapterDetail::kUnsupportedFormat);
    }
    const VkMemoryAllocateInfo memory_info = {
        VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, requirements.size, memory_type};
    vk_result = procedures.allocate_memory(
        device, &memory_info, nullptr, &resources.constants_memory);
    if (vk_result != VK_SUCCESS) return VulkanError(vk_result);
    vk_result = ssgi_procedures.bind_buffer_memory(
        device, resources.constants_buffer, resources.constants_memory, 0u);
    if (vk_result != VK_SUCCESS) return VulkanError(vk_result);
    vk_result = ssgi_procedures.map_memory(
        device, resources.constants_memory, 0u, VK_WHOLE_SIZE, 0u,
        &resources.constants_mapped);
    if (vk_result != VK_SUCCESS) return VulkanError(vk_result);

    if (ssgi_timing_available) {
      const VkQueryPoolCreateInfo query_info = {
          VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, nullptr, 0u, VK_QUERY_TYPE_TIMESTAMP, 2u, 0u};
      if (ssgi_procedures.create_query_pool(device, &query_info, nullptr, &resources.query_pool)
          != VK_SUCCESS) {
        resources.query_pool = VK_NULL_HANDLE;  // timing is optional
      }
    }

    const std::array<VkDescriptorPoolSize, 4u> pool_sizes = {{
        // + the flicker filter's history and motion (Dec 2 pm), the game's lighting split (Dec 2 evening), its material
        // info and the sun's light-array entry (item 5, same evening), the albedo, the light arrays, the cluster
        // buffers and the extras' counters (Dec 3), the copy from before the game's transparency pass (Dec 3)
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 12u},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 3u},
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 5u},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4u},
    }};
    const VkDescriptorPoolCreateInfo pool_info = {
        VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        nullptr,
        0u,
        1u,
        static_cast<std::uint32_t>(pool_sizes.size()),
        pool_sizes.data(),
    };
    vk_result = procedures.create_descriptor_pool(
        device, &pool_info, nullptr, &resources.descriptor_pool);
    if (vk_result != VK_SUCCESS) return VulkanError(vk_result);
    const VkDescriptorSetAllocateInfo allocate_info = {
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        nullptr,
        resources.descriptor_pool,
        1u,
        &contact_descriptor_set_layout,
    };
    vk_result = procedures.allocate_descriptor_sets(
        device, &allocate_info, &resources.descriptor_set);
    if (vk_result != VK_SUCCESS) return VulkanError(vk_result);

    // Stable descriptors: the mask (both ways) and the constants. The game's
    // depth and the prepared colour are written every frame.
    using Bindings = adapter_shaders::ContactBindings;
    const VkDescriptorImageInfo mask_storage = {VK_NULL_HANDLE, resources.mask.view,
                                                VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo mask_sampled = {contact_sampler, resources.mask.view,
                                                VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorBufferInfo constants = {resources.constants_buffer, 0u,
                                              sizeof(contact::Constants)};
    const std::array<VkWriteDescriptorSet, 3u> writes = {{
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, resources.descriptor_set,
         Bindings::kMaskOut, 0u, 1u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &mask_storage, nullptr,
         nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, resources.descriptor_set,
         Bindings::kMaskIn, 0u, 1u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &mask_sampled,
         nullptr, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, resources.descriptor_set,
         Bindings::kConstants, 0u, 1u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &constants,
         nullptr},
    }};
    procedures.update_descriptor_sets(
        device, static_cast<std::uint32_t>(writes.size()), writes.data(), 0u, nullptr);
#ifdef DETROIT_RT_POC
    // RT sun shadows: its block in the constants buffer and the shared counters.
    if (contact_rt_stats != VK_NULL_HANDLE) {
      const VkDescriptorBufferInfo rt_frame = {resources.constants_buffer, kContactRtFrameOffset, kContactRtFrameBytes};
      const VkDescriptorBufferInfo rt_stats = {contact_rt_stats, 0u, VK_WHOLE_SIZE};
      const std::array<VkWriteDescriptorSet, 2u> rt_writes = {{
          {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, resources.descriptor_set, Bindings::kRtFrame, 0u, 1u,
           VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &rt_frame, nullptr},
          {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, resources.descriptor_set, Bindings::kRtStats, 0u, 1u,
           VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &rt_stats, nullptr},
      }};
      procedures.update_descriptor_sets(device, static_cast<std::uint32_t>(rt_writes.size()), rt_writes.data(), 0u,
                                        nullptr);
    }
#endif
    resources.ready = true;
    return Success();
  }

