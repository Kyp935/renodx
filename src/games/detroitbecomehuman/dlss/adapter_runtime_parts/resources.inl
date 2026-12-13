// Impl: formats, images, samplers and other shared resources.
// Part of adapter_runtime.cpp: included at its original place inside it (rebuild Phase 2, Dec 11 2026: the code
// was moved unchanged, in the same order; not a standalone header).

  bool SupportsOptimalFormat(VkFormat format, VkFormatFeatureFlags required) const {
    VkFormatProperties properties = {};
    procedures.get_physical_device_format_properties(
        physical_device,
        format,
        &properties);
    return (properties.optimalTilingFeatures & required) == required;
  }

  bool ValidateFormatSupport() const {
    constexpr VkFormatFeatureFlags kSampled = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
    constexpr VkFormatFeatureFlags kSampledStorage =
        VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT;
    return SupportsOptimalFormat(kNativeCurrentColorFormat, kSampled)
           && SupportsOptimalFormat(kNativeMotionVectorFormat, kSampled)
           && SupportsOptimalFormat(kNativeDepthFormat, kSampled)
           && SupportsOptimalFormat(kNativeOutputFormat, VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT)
           && SupportsOptimalFormat(kAdaptedColorFormat, kSampledStorage);
  }

  AdapterResult CreateComputePipeline(
      std::span<const std::uint32_t> spirv,
      VkPipelineLayout layout,
      VkPipeline* pipeline,
      const VkSpecializationInfo* specialization = nullptr) const {
    if (spirv.empty() || spirv.front() != UINT32_C(0x07230203) || layout == VK_NULL_HANDLE
        || pipeline == nullptr) {
      return Fallback(AdapterDetail::kInvalidArgument);
    }

    const VkShaderModuleCreateInfo module_info = {
        VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        nullptr,
        0u,
        spirv.size_bytes(),
        spirv.data(),
    };
    VkShaderModule shader_module = VK_NULL_HANDLE;
    VkResult result = procedures.create_shader_module(
        device,
        &module_info,
        nullptr,
        &shader_module);
    if (result != VK_SUCCESS) return VulkanError(result);

    const VkPipelineShaderStageCreateInfo stage_info = {
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        nullptr,
        0u,
        VK_SHADER_STAGE_COMPUTE_BIT,
        shader_module,
        "main",
        specialization,
    };
    const VkComputePipelineCreateInfo pipeline_info = {
        VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        nullptr,
        0u,
        stage_info,
        layout,
        VK_NULL_HANDLE,
        0,
    };
    result = procedures.create_compute_pipelines(
        device,
        pipeline_disk_cache::Get(device, get_device_proc_addr),
        1u,
        &pipeline_info,
        nullptr,
        pipeline);
    procedures.destroy_shader_module(device, shader_module, nullptr);
    if (result == VK_SUCCESS) pipeline_disk_cache::NoteCreated(spirv.data(), spirv.size_bytes());
    if (result != VK_SUCCESS) {
      if (*pipeline != VK_NULL_HANDLE) {
        procedures.destroy_pipeline(device, *pipeline, nullptr);
        *pipeline = VK_NULL_HANDLE;
      }
      return VulkanError(result);
    }
    return Success();
  }

  AdapterResult CreateSharedObjects() {
    const VkSamplerCreateInfo sampler_info = {
        VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        nullptr,
        0u,
        // Prepare uses texelFetch, so filtering is irrelevant there. The pack
        // shader uses this sampler only for the explicitly enabled spatial
        // diagnostic path; the regular DLSS path remains an exact texelFetch.
        VK_FILTER_LINEAR,
        VK_FILTER_LINEAR,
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
    VkResult result = procedures.create_sampler(device, &sampler_info, nullptr, &sampler);
    if (result != VK_SUCCESS) return VulkanError(result);

    const std::array<VkDescriptorSetLayoutBinding, 2u> prepare_bindings = {{
        {
            adapter_shaders::PrepareColorMotionBindings::kCurrentColor,
            VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            1u,
            VK_SHADER_STAGE_COMPUTE_BIT,
            nullptr,
        },
        {
            adapter_shaders::PrepareColorMotionBindings::kOutputColor,
            VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            1u,
            VK_SHADER_STAGE_COMPUTE_BIT,
            nullptr,
        },
    }};
    const VkDescriptorSetLayoutCreateInfo prepare_layout_info = {
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        nullptr,
        0u,
        static_cast<std::uint32_t>(prepare_bindings.size()),
        prepare_bindings.data(),
    };
    result = procedures.create_descriptor_set_layout(
        device,
        &prepare_layout_info,
        nullptr,
        &prepare_descriptor_set_layout);
    if (result != VK_SUCCESS) return VulkanError(result);

    const std::array<VkDescriptorSetLayoutBinding, 2u> pack_bindings = {{
        {
            adapter_shaders::PackColorBindings::kDlssColor,
            VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            1u,
            VK_SHADER_STAGE_COMPUTE_BIT,
            nullptr,
        },
        {
            adapter_shaders::PackColorBindings::kOutputColorPass,
            VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            1u,
            VK_SHADER_STAGE_COMPUTE_BIT,
            nullptr,
        },
    }};
    const VkDescriptorSetLayoutCreateInfo pack_layout_info = {
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        nullptr,
        0u,
        static_cast<std::uint32_t>(pack_bindings.size()),
        pack_bindings.data(),
    };
    result = procedures.create_descriptor_set_layout(
        device,
        &pack_layout_info,
        nullptr,
        &pack_descriptor_set_layout);
    if (result != VK_SUCCESS) return VulkanError(result);

    const VkPipelineLayoutCreateInfo prepare_pipeline_layout_info = {
        VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        nullptr,
        0u,
        1u,
        &prepare_descriptor_set_layout,
        0u,
        nullptr,
    };
    result = procedures.create_pipeline_layout(
        device,
        &prepare_pipeline_layout_info,
        nullptr,
        &prepare_pipeline_layout);
    if (result != VK_SUCCESS) return VulkanError(result);

    const VkPushConstantRange pack_push_constant_range = {
        VK_SHADER_STAGE_COMPUTE_BIT,
        0u,
        adapter_shaders::kPackPushConstantRangeSize,
    };
    const VkPipelineLayoutCreateInfo pack_pipeline_layout_info = {
        VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        nullptr,
        0u,
        1u,
        &pack_descriptor_set_layout,
        1u,
        &pack_push_constant_range,
    };
    result = procedures.create_pipeline_layout(
        device,
        &pack_pipeline_layout_info,
        nullptr,
        &pack_pipeline_layout);
    if (result != VK_SUCCESS) return VulkanError(result);

    auto pipeline_result = CreateComputePipeline(
        adapter_shaders::GetPrepareColorMotionSpirv(),
        prepare_pipeline_layout,
        &prepare_pipeline);
    if (!pipeline_result.Succeeded()) return pipeline_result;
    return CreateComputePipeline(
        adapter_shaders::GetPackColorSpirv(),
        pack_pipeline_layout,
        &pack_pipeline);
  }

  void DestroyImage(ImageAllocation* allocation) const {
    if (allocation == nullptr) return;
    if (allocation->view != VK_NULL_HANDLE) {
      procedures.destroy_image_view(device, allocation->view, nullptr);
    }
    if (allocation->image != VK_NULL_HANDLE) {
      procedures.destroy_image(device, allocation->image, nullptr);
    }
    if (allocation->memory != VK_NULL_HANDLE) {
      procedures.free_memory(device, allocation->memory, nullptr);
    }
    *allocation = {};
  }

  void DestroyBundle(ScratchBundle* bundle) const {
    if (bundle == nullptr) return;
    if (bundle->completion_event != VK_NULL_HANDLE) {
      procedures.destroy_event(device, bundle->completion_event, nullptr);
    }
    if (bundle->descriptor_pool != VK_NULL_HANDLE) {
      procedures.destroy_descriptor_pool(device, bundle->descriptor_pool, nullptr);
    }
    DestroySsgiResources(&bundle->ssgi);
    DestroyContactResources(&bundle->contact);
    DestroyImage(&bundle->dlss_output);
    DestroyImage(&bundle->color);
    *bundle = {};
  }

  void DestroySharedObjects() {
    for (auto& [command_buffer, bundle] : bundles) {
      (void)command_buffer;
      DestroyBundle(&bundle);
    }
    bundles.clear();
    for (auto& bundle : idle_bundles) {
      DestroyBundle(&bundle);
    }
    idle_bundles.clear();
    DestroyContactObjects();
    DestroySsgiObjects();
    if (pack_pipeline != VK_NULL_HANDLE) {
      procedures.destroy_pipeline(device, pack_pipeline, nullptr);
      pack_pipeline = VK_NULL_HANDLE;
    }
    if (prepare_pipeline != VK_NULL_HANDLE) {
      procedures.destroy_pipeline(device, prepare_pipeline, nullptr);
      prepare_pipeline = VK_NULL_HANDLE;
    }
    if (pack_pipeline_layout != VK_NULL_HANDLE) {
      procedures.destroy_pipeline_layout(device, pack_pipeline_layout, nullptr);
      pack_pipeline_layout = VK_NULL_HANDLE;
    }
    if (prepare_pipeline_layout != VK_NULL_HANDLE) {
      procedures.destroy_pipeline_layout(device, prepare_pipeline_layout, nullptr);
      prepare_pipeline_layout = VK_NULL_HANDLE;
    }
    if (pack_descriptor_set_layout != VK_NULL_HANDLE) {
      procedures.destroy_descriptor_set_layout(
          device,
          pack_descriptor_set_layout,
          nullptr);
      pack_descriptor_set_layout = VK_NULL_HANDLE;
    }
    if (prepare_descriptor_set_layout != VK_NULL_HANDLE) {
      procedures.destroy_descriptor_set_layout(
          device,
          prepare_descriptor_set_layout,
          nullptr);
      prepare_descriptor_set_layout = VK_NULL_HANDLE;
    }
    if (sampler != VK_NULL_HANDLE) {
      procedures.destroy_sampler(device, sampler, nullptr);
      sampler = VK_NULL_HANDLE;
    }
  }

  std::uint32_t FindMemoryType(
      std::uint32_t memory_type_bits,
      VkMemoryPropertyFlags required_flags) const {
    for (std::uint32_t index = 0u; index < memory_properties.memoryTypeCount; ++index) {
      const bool allowed = (memory_type_bits & (UINT32_C(1) << index)) != 0u;
      const auto flags = memory_properties.memoryTypes[index].propertyFlags;
      if (allowed && (flags & required_flags) == required_flags) return index;
    }
    return std::numeric_limits<std::uint32_t>::max();
  }

  AdapterResult CreateImage(
      VkFormat format,
      VkExtent2D extent,
      ImageAllocation* allocation,
      VkImageUsageFlags extra_usage = 0u) const {
    if (allocation == nullptr || extent.width == 0u || extent.height == 0u) {
      return Fallback(AdapterDetail::kInvalidArgument);
    }

    ImageAllocation created = {};
    created.format = format;
    created.extent = extent;
    const VkImageCreateInfo image_info = {
        VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        nullptr,
        0u,
        VK_IMAGE_TYPE_2D,
        format,
        {extent.width, extent.height, 1u},
        1u,
        1u,
        VK_SAMPLE_COUNT_1_BIT,
        VK_IMAGE_TILING_OPTIMAL,
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT
            | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | extra_usage,
        VK_SHARING_MODE_EXCLUSIVE,
        0u,
        nullptr,
        VK_IMAGE_LAYOUT_UNDEFINED,
    };
    VkResult result = procedures.create_image(device, &image_info, nullptr, &created.image);
    if (result != VK_SUCCESS) return VulkanError(result);

    VkMemoryRequirements memory_requirements = {};
    procedures.get_image_memory_requirements(
        device,
        created.image,
        &memory_requirements);
    const auto memory_type = FindMemoryType(
        memory_requirements.memoryTypeBits,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (memory_type == std::numeric_limits<std::uint32_t>::max()) {
      DestroyImage(&created);
      return Fallback(AdapterDetail::kUnsupportedFormat);
    }

    const VkMemoryAllocateInfo memory_info = {
        VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        nullptr,
        memory_requirements.size,
        memory_type,
    };
    result = procedures.allocate_memory(device, &memory_info, nullptr, &created.memory);
    if (result != VK_SUCCESS) {
      DestroyImage(&created);
      return VulkanError(result);
    }
    result = procedures.bind_image_memory(device, created.image, created.memory, 0u);
    if (result != VK_SUCCESS) {
      DestroyImage(&created);
      return VulkanError(result);
    }

    const VkImageViewCreateInfo view_info = {
        VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        nullptr,
        0u,
        created.image,
        VK_IMAGE_VIEW_TYPE_2D,
        format,
        {
            VK_COMPONENT_SWIZZLE_IDENTITY,
            VK_COMPONENT_SWIZZLE_IDENTITY,
            VK_COMPONENT_SWIZZLE_IDENTITY,
            VK_COMPONENT_SWIZZLE_IDENTITY,
        },
        ColorSubresourceRange(),
    };
    result = procedures.create_image_view(device, &view_info, nullptr, &created.view);
    if (result != VK_SUCCESS) {
      DestroyImage(&created);
      return VulkanError(result);
    }

    created.state = {
        .image = created.image,
        .image_view = created.view,
        .range = ColorSubresourceRange(),
        .format = format,
        .usage = image_info.usage,
        .layout = VK_IMAGE_LAYOUT_UNDEFINED,
        .stage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
        .access = 0u,
        .queue_family = VK_QUEUE_FAMILY_IGNORED,
        .contents_valid = false,
    };

    *allocation = created;
    return Success();
  }

  void UpdateStableDescriptors(ScratchBundle* bundle) const {
    const std::array<VkDescriptorImageInfo, 2u> images = {{
        {VK_NULL_HANDLE, bundle->color.view, VK_IMAGE_LAYOUT_GENERAL},
        {
            sampler,
            bundle->dlss_output.view,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        },
    }};
    const std::array<VkWriteDescriptorSet, 2u> writes = {{
        {
            VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            nullptr,
            bundle->prepare_descriptor_set,
            adapter_shaders::PrepareColorMotionBindings::kOutputColor,
            0u,
            1u,
            VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            &images[0u],
            nullptr,
            nullptr,
        },
        {
            VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            nullptr,
            bundle->pack_descriptor_set,
            adapter_shaders::PackColorBindings::kDlssColor,
            0u,
            1u,
            VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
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

  AdapterResult CreateBundle(
      VkCommandBuffer command_buffer,
      std::uint32_t render_width,
      std::uint32_t render_height,
      std::uint32_t output_width,
      std::uint32_t output_height,
      ScratchBundle* bundle) const {
    if (bundle == nullptr) return Fallback(AdapterDetail::kInvalidArgument);
    ScratchBundle created = {};
    created.command_buffer = command_buffer;
    const VkEventCreateInfo event_info = {
        VK_STRUCTURE_TYPE_EVENT_CREATE_INFO,
        nullptr,
        0u,
    };
    VkResult vk_result = procedures.create_event(
        device, &event_info, nullptr, &created.completion_event);
    if (vk_result != VK_SUCCESS) {
      DestroyBundle(&created);
      return VulkanError(vk_result);
    }
    auto result = CreateImage(
        kAdaptedColorFormat,
        {render_width, render_height},
        &created.color);
    if (!result.Succeeded()) {
      DestroyBundle(&created);
      return result;
    }
    result = CreateImage(
        kAdaptedColorFormat,
        {output_width, output_height},
        &created.dlss_output);
    if (!result.Succeeded()) {
      DestroyBundle(&created);
      return result;
    }

    const std::array<VkDescriptorPoolSize, 2u> pool_sizes = {{
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 2u},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 2u},
    }};
    const VkDescriptorPoolCreateInfo pool_info = {
        VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        nullptr,
        0u,
        2u,
        static_cast<std::uint32_t>(pool_sizes.size()),
        pool_sizes.data(),
    };
    vk_result = procedures.create_descriptor_pool(
        device,
        &pool_info,
        nullptr,
        &created.descriptor_pool);
    if (vk_result != VK_SUCCESS) {
      DestroyBundle(&created);
      return VulkanError(vk_result);
    }

    const std::array<VkDescriptorSetLayout, 2u> layouts = {
        prepare_descriptor_set_layout,
        pack_descriptor_set_layout,
    };
    const VkDescriptorSetAllocateInfo allocate_info = {
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        nullptr,
        created.descriptor_pool,
        static_cast<std::uint32_t>(layouts.size()),
        layouts.data(),
    };
    std::array<VkDescriptorSet, 2u> sets = {};
    vk_result = procedures.allocate_descriptor_sets(device, &allocate_info, sets.data());
    if (vk_result != VK_SUCCESS) {
      DestroyBundle(&created);
      return VulkanError(vk_result);
    }
    created.prepare_descriptor_set = sets[0u];
    created.pack_descriptor_set = sets[1u];
    UpdateStableDescriptors(&created);
    *bundle = created;
    return Success();
  }

