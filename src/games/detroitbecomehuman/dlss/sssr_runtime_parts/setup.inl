// Impl: device procedures, slots, images, the shared normals.
// Part of sssr_runtime.cpp: included at its original place inside it (rebuild Phase 2, Dec 11 2026: the code
// was moved unchanged, in the same order; not a standalone header).

  bool LoadDeviceProcedure(Procedure* procedure, const char* name) {
    *procedure = reinterpret_cast<Procedure>(get_device_proc_addr(device, name));
    return *procedure != nullptr;
  }

  bool LoadProcedures() {
    procedures.get_physical_device_format_properties =
        reinterpret_cast<PFN_vkGetPhysicalDeviceFormatProperties>(
            get_instance_proc_addr(instance, "vkGetPhysicalDeviceFormatProperties"));
    return procedures.get_physical_device_format_properties != nullptr
           && LoadDeviceProcedure(&procedures.create_shader_module, "vkCreateShaderModule")
           && LoadDeviceProcedure(&procedures.destroy_shader_module, "vkDestroyShaderModule")
           && LoadDeviceProcedure(&procedures.create_compute_pipelines, "vkCreateComputePipelines")
           && LoadDeviceProcedure(&procedures.destroy_pipeline, "vkDestroyPipeline")
           && LoadDeviceProcedure(
               &procedures.create_descriptor_set_layout, "vkCreateDescriptorSetLayout")
           && LoadDeviceProcedure(
               &procedures.destroy_descriptor_set_layout, "vkDestroyDescriptorSetLayout")
           && LoadDeviceProcedure(&procedures.create_pipeline_layout, "vkCreatePipelineLayout")
           && LoadDeviceProcedure(&procedures.destroy_pipeline_layout, "vkDestroyPipelineLayout")
           && LoadDeviceProcedure(&procedures.create_descriptor_pool, "vkCreateDescriptorPool")
           && LoadDeviceProcedure(&procedures.destroy_descriptor_pool, "vkDestroyDescriptorPool")
           && LoadDeviceProcedure(&procedures.allocate_descriptor_sets, "vkAllocateDescriptorSets")
           && LoadDeviceProcedure(&procedures.update_descriptor_sets, "vkUpdateDescriptorSets")
           && LoadDeviceProcedure(&procedures.create_sampler, "vkCreateSampler")
           && LoadDeviceProcedure(&procedures.destroy_sampler, "vkDestroySampler")
           && LoadDeviceProcedure(&procedures.create_image, "vkCreateImage")
           && LoadDeviceProcedure(&procedures.destroy_image, "vkDestroyImage")
           && LoadDeviceProcedure(
               &procedures.get_image_memory_requirements, "vkGetImageMemoryRequirements")
           && LoadDeviceProcedure(&procedures.create_image_view, "vkCreateImageView")
           && LoadDeviceProcedure(&procedures.destroy_image_view, "vkDestroyImageView")
           && LoadDeviceProcedure(&procedures.create_buffer, "vkCreateBuffer")
           && LoadDeviceProcedure(&procedures.destroy_buffer, "vkDestroyBuffer")
           && LoadDeviceProcedure(
               &procedures.get_buffer_memory_requirements, "vkGetBufferMemoryRequirements")
           && LoadDeviceProcedure(&procedures.allocate_memory, "vkAllocateMemory")
           && LoadDeviceProcedure(&procedures.free_memory, "vkFreeMemory")
           && LoadDeviceProcedure(&procedures.bind_image_memory, "vkBindImageMemory")
           && LoadDeviceProcedure(&procedures.bind_buffer_memory, "vkBindBufferMemory")
           && LoadDeviceProcedure(&procedures.map_memory, "vkMapMemory")
           && LoadDeviceProcedure(&procedures.unmap_memory, "vkUnmapMemory")
           && LoadDeviceProcedure(&procedures.cmd_bind_pipeline, "vkCmdBindPipeline")
           && LoadDeviceProcedure(&procedures.cmd_bind_descriptor_sets, "vkCmdBindDescriptorSets")
           && LoadDeviceProcedure(&procedures.cmd_dispatch, "vkCmdDispatch")
           && LoadDeviceProcedure(&procedures.cmd_pipeline_barrier, "vkCmdPipelineBarrier");
  }

  // Optional GPU timing: missing procedures or no timestamp support just leave it off.
  void LoadTimingProcedures() {
    // RT glass DFG copy (Dec 9 2026): optional, loaded here because this runs once with the others (without it, no
    // copy: the glass keeps Karis' fit).
    (void)LoadDeviceProcedure(&procedures.cmd_clear_color_image, "vkCmdClearColorImage");
    (void)LoadDeviceProcedure(&procedures.cmd_copy_image, "vkCmdCopyImage");
    (void)LoadDeviceProcedure(&procedures.cmd_blit_image, "vkCmdBlitImage");
    timing_available = false;
    const auto get_properties = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(
        get_instance_proc_addr(instance, "vkGetPhysicalDeviceProperties"));
    if (get_properties == nullptr) return;
    VkPhysicalDeviceProperties properties = {};
    get_properties(physical_device, &properties);
    if (properties.limits.timestampComputeAndGraphics != VK_TRUE
        || properties.limits.timestampPeriod <= 0.f) {
      return;
    }
    timestamp_period_ns = properties.limits.timestampPeriod;
    timing_available =
        LoadDeviceProcedure(&procedures.create_query_pool, "vkCreateQueryPool")
        && LoadDeviceProcedure(&procedures.destroy_query_pool, "vkDestroyQueryPool")
        && LoadDeviceProcedure(&procedures.get_query_pool_results, "vkGetQueryPoolResults")
        && LoadDeviceProcedure(&procedures.cmd_reset_query_pool, "vkCmdResetQueryPool")
        && LoadDeviceProcedure(&procedures.cmd_write_timestamp, "vkCmdWriteTimestamp");
  }

  std::uint32_t FindMemoryType(
      std::uint32_t type_bits, VkMemoryPropertyFlags required) const {
    for (std::uint32_t index = 0u; index < memory_properties.memoryTypeCount; ++index) {
      const bool allowed = (type_bits & (UINT32_C(1) << index)) != 0u;
      const auto flags = memory_properties.memoryTypes[index].propertyFlags;
      if (allowed && (flags & required) == required) return index;
    }
    return std::numeric_limits<std::uint32_t>::max();
  }

  [[nodiscard]] bool Fail(const char* message) {
    last_error = message;
    return false;
  }

  // ---- Slot lifetime ---------------------------------------------------------
  void DestroySlot(Slot* slot) const {
    if (slot->query_pool != VK_NULL_HANDLE && procedures.destroy_query_pool != nullptr) {
      procedures.destroy_query_pool(device, slot->query_pool, nullptr);
    }
    if (slot->params_mapped != nullptr) procedures.unmap_memory(device, slot->params_memory);
    if (slot->params != VK_NULL_HANDLE) procedures.destroy_buffer(device, slot->params, nullptr);
    if (slot->params_memory != VK_NULL_HANDLE) procedures.free_memory(device, slot->params_memory, nullptr);
    // Destroying the pool frees every set allocated from it.
    if (slot->pool != VK_NULL_HANDLE) procedures.destroy_descriptor_pool(device, slot->pool, nullptr);
    if (slot->all_view != VK_NULL_HANDLE) procedures.destroy_image_view(device, slot->all_view, nullptr);
    for (auto view : slot->level_views) {
      if (view != VK_NULL_HANDLE) procedures.destroy_image_view(device, view, nullptr);
    }
    if (slot->image != VK_NULL_HANDLE) procedures.destroy_image(device, slot->image, nullptr);
    if (slot->image_memory != VK_NULL_HANDLE) procedures.free_memory(device, slot->image_memory, nullptr);
    if (slot->gi_view != VK_NULL_HANDLE) procedures.destroy_image_view(device, slot->gi_view, nullptr);
    if (slot->gi_image != VK_NULL_HANDLE) procedures.destroy_image(device, slot->gi_image, nullptr);
    if (slot->gi_memory != VK_NULL_HANDLE) procedures.free_memory(device, slot->gi_memory, nullptr);
    if (slot->glass_view != VK_NULL_HANDLE) procedures.destroy_image_view(device, slot->glass_view, nullptr);
    if (slot->glass_image != VK_NULL_HANDLE) procedures.destroy_image(device, slot->glass_image, nullptr);
    if (slot->glass_memory != VK_NULL_HANDLE) procedures.free_memory(device, slot->glass_memory, nullptr);
    if (slot->glass_motion_view != VK_NULL_HANDLE) procedures.destroy_image_view(device, slot->glass_motion_view, nullptr);
    if (slot->glass_motion_image != VK_NULL_HANDLE) procedures.destroy_image(device, slot->glass_motion_image, nullptr);
    if (slot->glass_motion_memory != VK_NULL_HANDLE) procedures.free_memory(device, slot->glass_motion_memory, nullptr);
    *slot = {};
  }

  void ReleaseRetired(bool everything) {
    std::erase_if(retired, [&](RetiredSlot& entry) {
      if (!everything && record_counter - entry.retired_at < kRetireRecords) return false;
      DestroySlot(&entry.slot);
      return true;
    });
    std::erase_if(retired_normal_captures, [&](RetiredNormalCapture& entry) {
      if (!everything && record_counter - entry.retired_at < kRetireRecords) return false;
      DestroyNormalCapture(&entry.capture);
      return true;
    });
    std::erase_if(retired_caches, [&](RetiredCache& entry) {
      if (!everything && record_counter - entry.retired_at < kRetireRecords) return false;
      DestroyCache(&entry.cache);
      return true;
    });
    std::erase_if(retired_denoise, [&](RetiredDenoise& entry) {
      if (!everything && record_counter - entry.retired_at < kRetireRecords) return false;
      DestroyDenoise(&entry.denoise);
      return true;
    });
  }

  void DestroyCacheImage(CacheImage* image) const {
    if (image->view != VK_NULL_HANDLE) procedures.destroy_image_view(device, image->view, nullptr);
    if (image->image != VK_NULL_HANDLE) procedures.destroy_image(device, image->image, nullptr);
    if (image->memory != VK_NULL_HANDLE) procedures.free_memory(device, image->memory, nullptr);
    *image = {};
  }

  void DestroyCache(Cache* target) const {
    for (auto& image : target->color) DestroyCacheImage(&image);
    for (auto& image : target->position) DestroyCacheImage(&image);
    DestroyCacheImage(&target->key);
    *target = {};
  }

  bool CreateCacheImage(
      std::uint32_t resolution, std::uint32_t layers, VkFormat format, CacheImage* out) {
    const VkImageCreateInfo image_info = {
        VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, 0u, VK_IMAGE_TYPE_2D, format,
        {resolution, resolution, 1u}, 1u, layers, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL,
        VK_IMAGE_USAGE_STORAGE_BIT, VK_SHARING_MODE_EXCLUSIVE, 0u, nullptr,
        VK_IMAGE_LAYOUT_UNDEFINED};
    if (procedures.create_image(device, &image_info, nullptr, &out->image) != VK_SUCCESS) {
      return Fail("vkCreateImage failed for the reflection cache");
    }
    VkMemoryRequirements requirements = {};
    procedures.get_image_memory_requirements(device, out->image, &requirements);
    const auto memory_type =
        FindMemoryType(requirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (memory_type == std::numeric_limits<std::uint32_t>::max()) {
      return Fail("no device-local memory type for the reflection cache");
    }
    const VkMemoryAllocateInfo allocate_info = {
        VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, requirements.size, memory_type};
    if (procedures.allocate_memory(device, &allocate_info, nullptr, &out->memory) != VK_SUCCESS
        || procedures.bind_image_memory(device, out->image, out->memory, 0u) != VK_SUCCESS) {
      return Fail("could not allocate or bind reflection cache memory");
    }
    const VkImageViewCreateInfo view_info = {
        VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0u, out->image,
        VK_IMAGE_VIEW_TYPE_2D_ARRAY, format,
        {VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
         VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY},
        {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, layers}};
    if (procedures.create_image_view(device, &view_info, nullptr, &out->view) != VK_SUCCESS) {
      return Fail("could not create a reflection cache view");
    }
    return true;
  }

  bool CreateCache(std::uint32_t resolution, std::uint32_t layers, Cache* out) {
    Cache created = {};
    created.resolution = resolution;
    created.layers = layers;
    bool ok = true;
    for (std::uint32_t index = 0u; index < 2u && ok; ++index) {
      ok = CreateCacheImage(resolution, layers, kCacheColorFormat, &created.color[index])
           && CreateCacheImage(resolution, layers, kCachePositionFormat, &created.position[index]);
    }
    ok = ok && CreateCacheImage(resolution, layers, kCacheKeyFormat, &created.key);
    if (!ok) {
      DestroyCache(&created);
      return false;
    }
    created.valid = true;
    *out = created;
    return true;
  }

  void DestroyDenoise(Denoise* target) const {
    for (auto* group : {&target->guide, &target->depth, &target->radiance, &target->stats}) {
      for (auto& image : *group) DestroyCacheImage(&image);
    }
    DestroyCacheImage(&target->reprojected);
    DestroyCacheImage(&target->average);
    *target = {};
  }

  // A sampled + storage 2D image (GENERAL layout throughout) for the denoiser.
  bool CreateDenoiseImage(VkExtent2D extent, VkFormat format, CacheImage* out) {
    const VkImageCreateInfo image_info = {
        VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, 0u, VK_IMAGE_TYPE_2D, format,
        {extent.width, extent.height, 1u}, 1u, 1u, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL,
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT, VK_SHARING_MODE_EXCLUSIVE, 0u,
        nullptr, VK_IMAGE_LAYOUT_UNDEFINED};
    if (procedures.create_image(device, &image_info, nullptr, &out->image) != VK_SUCCESS) {
      return Fail("vkCreateImage failed for the reflection denoiser");
    }
    VkMemoryRequirements requirements = {};
    procedures.get_image_memory_requirements(device, out->image, &requirements);
    const auto memory_type =
        FindMemoryType(requirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (memory_type == std::numeric_limits<std::uint32_t>::max()) {
      return Fail("no device-local memory type for the reflection denoiser");
    }
    const VkMemoryAllocateInfo allocate_info = {
        VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, requirements.size, memory_type};
    if (procedures.allocate_memory(device, &allocate_info, nullptr, &out->memory) != VK_SUCCESS
        || procedures.bind_image_memory(device, out->image, out->memory, 0u) != VK_SUCCESS) {
      return Fail("could not allocate or bind reflection denoiser memory");
    }
    const VkImageViewCreateInfo view_info = {
        VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0u, out->image,
        VK_IMAGE_VIEW_TYPE_2D, format,
        {VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
         VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY},
        {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u}};
    if (procedures.create_image_view(device, &view_info, nullptr, &out->view) != VK_SUCCESS) {
      return Fail("could not create a reflection denoiser view");
    }
    return true;
  }

  bool CreateDenoise(VkExtent2D extent, Denoise* out) {
    Denoise created = {};
    created.extent = extent;
    const VkExtent2D average_extent = {
        std::max(1u, (extent.width + 7u) / 8u), std::max(1u, (extent.height + 7u) / 8u)};
    bool ok = true;
    for (std::uint32_t index = 0u; index < 2u && ok; ++index) {
      ok = CreateDenoiseImage(extent, kDenoiseGuideFormat, &created.guide[index])
           && CreateDenoiseImage(extent, kDenoiseDepthFormat, &created.depth[index])
           && CreateDenoiseImage(extent, kDenoiseRadianceFormat, &created.radiance[index])
           && CreateDenoiseImage(extent, kDenoiseStatsFormat, &created.stats[index]);
    }
    ok = ok && CreateDenoiseImage(extent, kDenoiseRadianceFormat, &created.reprojected)
         && CreateDenoiseImage(average_extent, kDenoiseRadianceFormat, &created.average);
    if (!ok) {
      DestroyDenoise(&created);
      return false;
    }
    created.valid = true;
    *out = created;
    return true;
  }

  void DestroyNormalCapture(NormalCapture* capture) const {
    if (capture->pool != VK_NULL_HANDLE) procedures.destroy_descriptor_pool(device, capture->pool, nullptr);
    if (capture->view != VK_NULL_HANDLE) procedures.destroy_image_view(device, capture->view, nullptr);
    if (capture->image != VK_NULL_HANDLE) procedures.destroy_image(device, capture->image, nullptr);
    if (capture->memory != VK_NULL_HANDLE) procedures.free_memory(device, capture->memory, nullptr);
    *capture = {};
  }

  // Creates the capture image (sampled by SSGI, written here as storage) and
  // the set 1 descriptor set the copy shader writes it through.
  bool CreateNormalCapture(VkExtent2D extent, NormalCapture* out) {
    NormalCapture capture = {};
    capture.extent = extent;
    const VkImageCreateInfo image_info = {
        VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, 0u, VK_IMAGE_TYPE_2D, kNormalFormat,
        {extent.width, extent.height, 1u}, 1u, 1u, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL,
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT,
        VK_SHARING_MODE_EXCLUSIVE, 0u, nullptr, VK_IMAGE_LAYOUT_UNDEFINED};
    if (procedures.create_image(device, &image_info, nullptr, &capture.image) != VK_SUCCESS) {
      return Fail("vkCreateImage failed for the normal capture");
    }
    VkMemoryRequirements requirements = {};
    procedures.get_image_memory_requirements(device, capture.image, &requirements);
    const auto memory_type =
        FindMemoryType(requirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (memory_type == std::numeric_limits<std::uint32_t>::max()) {
      DestroyNormalCapture(&capture);
      return Fail("no device-local memory type for the normal capture");
    }
    const VkMemoryAllocateInfo allocate_info = {
        VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, requirements.size, memory_type};
    if (procedures.allocate_memory(device, &allocate_info, nullptr, &capture.memory) != VK_SUCCESS
        || procedures.bind_image_memory(device, capture.image, capture.memory, 0u) != VK_SUCCESS) {
      DestroyNormalCapture(&capture);
      return Fail("could not allocate or bind normal capture memory");
    }
    const VkImageViewCreateInfo view_info = {
        VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0u, capture.image,
        VK_IMAGE_VIEW_TYPE_2D, kNormalFormat,
        {VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
         VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY},
        {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u}};
    if (procedures.create_image_view(device, &view_info, nullptr, &capture.view) != VK_SUCCESS) {
      DestroyNormalCapture(&capture);
      return Fail("could not create the normal capture view");
    }
    const VkDescriptorPoolSize pool_size = {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u};
    const VkDescriptorPoolCreateInfo pool_info = {
        VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0u, 1u, 1u, &pool_size};
    if (procedures.create_descriptor_pool(device, &pool_info, nullptr, &capture.pool) != VK_SUCCESS) {
      DestroyNormalCapture(&capture);
      return Fail("vkCreateDescriptorPool failed for the normal capture");
    }
    const VkDescriptorSetAllocateInfo set_info = {
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, capture.pool, 1u, &set1_layout};
    if (procedures.allocate_descriptor_sets(device, &set_info, &capture.set) != VK_SUCCESS) {
      DestroyNormalCapture(&capture);
      return Fail("vkAllocateDescriptorSets failed for the normal capture");
    }
    const VkDescriptorImageInfo image_descriptor = {VK_NULL_HANDLE, capture.view, VK_IMAGE_LAYOUT_GENERAL};
    const VkWriteDescriptorSet write = {
        VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, capture.set, 1u, 0u, 1u,
        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &image_descriptor, nullptr, nullptr};
    procedures.update_descriptor_sets(device, 1u, &write, 0u, nullptr);
    capture.valid = true;
    *out = capture;
    return true;
  }

  static void UnpublishNormals() {
    sssr::g_normal_view.store(0u, std::memory_order_relaxed);
    sssr::g_normal_tick_ms.store(0u, std::memory_order_relaxed);
  }

  // pyramid = false (the RT reflection pass): no hi-Z pyramid, no reduce sets, binding 2 unwritten
  // (the RT trace does not use it).
  bool CreateSlot(VkExtent2D base, Slot* out, bool pyramid = true) {
    Slot slot = {};
    slot.base_extent = base;

    // Pyramid level k holds depth level k + 1: sizes round up.
    VkExtent2D extent = base;
    while (pyramid && slot.level_count < kMaxLevels) {
      extent = {std::max(1u, (extent.width + 1u) / 2u), std::max(1u, (extent.height + 1u) / 2u)};
      slot.level_extents[slot.level_count++] = extent;
      if (extent.width == 1u && extent.height == 1u) break;
    }

    VkMemoryRequirements requirements = {};
    std::uint32_t memory_type = 0u;
    VkMemoryAllocateInfo allocate_info = {};
    if (pyramid) {
      const VkImageCreateInfo image_info = {
          VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, 0u, VK_IMAGE_TYPE_2D, kPyramidFormat,
          {slot.level_extents[0].width, slot.level_extents[0].height, 1u},
          slot.level_count, 1u, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL,
          VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT,
          VK_SHARING_MODE_EXCLUSIVE, 0u, nullptr, VK_IMAGE_LAYOUT_UNDEFINED};
      if (procedures.create_image(device, &image_info, nullptr, &slot.image) != VK_SUCCESS) {
        return Fail("vkCreateImage failed for the hi-Z pyramid");
      }
      procedures.get_image_memory_requirements(device, slot.image, &requirements);
      memory_type = FindMemoryType(requirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
      if (memory_type == std::numeric_limits<std::uint32_t>::max()) {
        DestroySlot(&slot);
        return Fail("no device-local memory type for the hi-Z pyramid");
      }
      allocate_info = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, requirements.size, memory_type};
      if (procedures.allocate_memory(device, &allocate_info, nullptr, &slot.image_memory) != VK_SUCCESS
          || procedures.bind_image_memory(device, slot.image, slot.image_memory, 0u) != VK_SUCCESS) {
        DestroySlot(&slot);
        return Fail("could not allocate or bind hi-Z pyramid memory");
      }

      const VkComponentMapping identity = {
          VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
          VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY};
      for (std::uint32_t level = 0u; level < slot.level_count; ++level) {
        const VkImageViewCreateInfo view_info = {
            VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0u, slot.image,
            VK_IMAGE_VIEW_TYPE_2D, kPyramidFormat, identity,
            {VK_IMAGE_ASPECT_COLOR_BIT, level, 1u, 0u, 1u}};
        if (procedures.create_image_view(device, &view_info, nullptr, &slot.level_views[level])
            != VK_SUCCESS) {
          DestroySlot(&slot);
          return Fail("could not create a hi-Z level view");
        }
      }
      const VkImageViewCreateInfo all_info = {
          VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0u, slot.image,
          VK_IMAGE_VIEW_TYPE_2D, kPyramidFormat, identity,
          {VK_IMAGE_ASPECT_COLOR_BIT, 0u, slot.level_count, 0u, 1u}};
      if (procedures.create_image_view(device, &all_info, nullptr, &slot.all_view) != VK_SUCCESS) {
        DestroySlot(&slot);
        return Fail("could not create the hi-Z pyramid view");
      }
    }

    // Parameter buffer (host visible, persistently mapped).
    const VkBufferCreateInfo buffer_info = {
        VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0u, kParamsSize,
        VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, VK_SHARING_MODE_EXCLUSIVE, 0u, nullptr};
    if (procedures.create_buffer(device, &buffer_info, nullptr, &slot.params) != VK_SUCCESS) {
      DestroySlot(&slot);
      return Fail("vkCreateBuffer failed for the SSSR parameters");
    }
    procedures.get_buffer_memory_requirements(device, slot.params, &requirements);
    memory_type = FindMemoryType(
        requirements.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (memory_type == std::numeric_limits<std::uint32_t>::max()) {
      DestroySlot(&slot);
      return Fail("no host-visible memory type for the SSSR parameters");
    }
    allocate_info = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, requirements.size, memory_type};
    if (procedures.allocate_memory(device, &allocate_info, nullptr, &slot.params_memory) != VK_SUCCESS
        || procedures.bind_buffer_memory(device, slot.params, slot.params_memory, 0u) != VK_SUCCESS
        || procedures.map_memory(device, slot.params_memory, 0u, VK_WHOLE_SIZE, 0u, &slot.params_mapped)
               != VK_SUCCESS) {
      DestroySlot(&slot);
      return Fail("could not allocate or map the SSSR parameters");
    }
    std::memset(slot.params_mapped, 0, static_cast<std::size_t>(kParamsSize));

    if (timing_available) {
      const VkQueryPoolCreateInfo query_info = {
          VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, nullptr, 0u, VK_QUERY_TYPE_TIMESTAMP,
          kTimestampCount, 0u};
      if (procedures.create_query_pool(device, &query_info, nullptr, &slot.query_pool)
          != VK_SUCCESS) {
        slot.query_pool = VK_NULL_HANDLE;  // timing is optional
      }
    }

#ifdef DETROIT_RT_POC
    // RT GI (Dec 2): the RT slot's GI image (rgba16f, the pass's size / divisor). Not fatal: without it there
    // is no RT GI.
    if (!pyramid && rt_poc::GiAvailable()) {
      const std::uint32_t divisor = rt_poc::GiDivisor();
      slot.gi_extent = {std::max(1u, (base.width + divisor - 1u) / divisor),
                        std::max(1u, (base.height + divisor - 1u) / divisor)};
      const VkImageCreateInfo gi_info = {
          VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, 0u, VK_IMAGE_TYPE_2D, VK_FORMAT_R16G16B16A16_SFLOAT,
          {slot.gi_extent.width, slot.gi_extent.height, 1u}, 1u, 1u, VK_SAMPLE_COUNT_1_BIT,
          VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT,
          VK_SHARING_MODE_EXCLUSIVE, 0u, nullptr, VK_IMAGE_LAYOUT_UNDEFINED};
      bool gi_ok = procedures.create_image(device, &gi_info, nullptr, &slot.gi_image) == VK_SUCCESS;
      if (gi_ok) {
        VkMemoryRequirements gi_requirements = {};
        procedures.get_image_memory_requirements(device, slot.gi_image, &gi_requirements);
        const std::uint32_t gi_type =
            FindMemoryType(gi_requirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        const VkMemoryAllocateInfo gi_allocate = {
            VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, gi_requirements.size, gi_type};
        gi_ok = gi_type != std::numeric_limits<std::uint32_t>::max()
                && procedures.allocate_memory(device, &gi_allocate, nullptr, &slot.gi_memory) == VK_SUCCESS
                && procedures.bind_image_memory(device, slot.gi_image, slot.gi_memory, 0u) == VK_SUCCESS;
      }
      if (gi_ok) {
        const VkImageViewCreateInfo gi_view_info = {
            VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0u, slot.gi_image, VK_IMAGE_VIEW_TYPE_2D,
            VK_FORMAT_R16G16B16A16_SFLOAT,
            {VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
             VK_COMPONENT_SWIZZLE_IDENTITY},
            {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u}};
        gi_ok = procedures.create_image_view(device, &gi_view_info, nullptr, &slot.gi_view) == VK_SUCCESS;
      }
      if (!gi_ok) {
        if (slot.gi_view != VK_NULL_HANDLE) procedures.destroy_image_view(device, slot.gi_view, nullptr);
        if (slot.gi_image != VK_NULL_HANDLE) procedures.destroy_image(device, slot.gi_image, nullptr);
        if (slot.gi_memory != VK_NULL_HANDLE) procedures.free_memory(device, slot.gi_memory, nullptr);
        slot.gi_view = VK_NULL_HANDLE;
        slot.gi_image = VK_NULL_HANDLE;
        slot.gi_memory = VK_NULL_HANDLE;
        slot.gi_extent = {0u, 0u};
      }
    }
#endif

    // Descriptor sets: one per reduce level plus the trace set.
    // Every set uses the full set 1 layout; only the trace set fills bindings 4-21.
    const std::array<VkDescriptorPoolSize, 3u> pool_sizes = {{
        // + 5 denoiser samplers (trace set)
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
         2u * (kMaxLevels + 1u) + 5u + (kGlassFogBindings + kGlassDfgBindings) * (kMaxLevels + 1u)},
        // + cache images, 8 denoiser images and the RT GI image (trace set); + the RT glass image (research builds)
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, kMaxLevels + 1u + 5u + 8u + 1u + kGlassBindings},
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, kMaxLevels + 1u},
    }};
    const VkDescriptorPoolCreateInfo pool_info = {
        VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0u, kMaxLevels + 1u,
        static_cast<std::uint32_t>(pool_sizes.size()), pool_sizes.data()};
    if (procedures.create_descriptor_pool(device, &pool_info, nullptr, &slot.pool) != VK_SUCCESS) {
      DestroySlot(&slot);
      return Fail("vkCreateDescriptorPool failed");
    }
    std::array<VkDescriptorSetLayout, kMaxLevels + 1u> layouts = {};
    layouts.fill(set1_layout);
    std::array<VkDescriptorSet, kMaxLevels + 1u> sets = {};
    const std::uint32_t set_count = slot.level_count + 1u;
    const VkDescriptorSetAllocateInfo allocate_sets = {
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, slot.pool, set_count, layouts.data()};
    if (procedures.allocate_descriptor_sets(device, &allocate_sets, sets.data()) != VK_SUCCESS) {
      DestroySlot(&slot);
      return Fail("vkAllocateDescriptorSets failed");
    }
    for (std::uint32_t level = 0u; level < slot.level_count; ++level) slot.reduce_sets[level] = sets[level];
    slot.trace_set = sets[slot.level_count];

    std::array<VkWriteDescriptorSet, 2u * kMaxLevels + 2u> writes = {};
    std::array<VkDescriptorImageInfo, 2u * kMaxLevels + 1u> images = {};
    VkDescriptorBufferInfo buffer_descriptor = {slot.params, 0u, sizeof(sssr::Constants)};
    std::uint32_t write_count = 0u;
    std::uint32_t image_count = 0u;
    for (std::uint32_t level = 0u; level < slot.level_count; ++level) {
      images[image_count] = {VK_NULL_HANDLE, slot.level_views[level], VK_IMAGE_LAYOUT_GENERAL};
      writes[write_count++] = {
          VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, slot.reduce_sets[level], 1u, 0u,
          1u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &images[image_count], nullptr, nullptr};
      ++image_count;
      if (level > 0u) {
        images[image_count] = {sampler, slot.level_views[level - 1u], VK_IMAGE_LAYOUT_GENERAL};
        writes[write_count++] = {
            VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, slot.reduce_sets[level], 0u, 0u,
            1u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &images[image_count], nullptr, nullptr};
        ++image_count;
      }
    }
    if (pyramid) {
      images[image_count] = {sampler, slot.all_view, VK_IMAGE_LAYOUT_GENERAL};
      writes[write_count++] = {
          VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, slot.trace_set, 2u, 0u,
          1u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &images[image_count], nullptr, nullptr};
      ++image_count;
    }
    writes[write_count++] = {
        VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, slot.trace_set, 3u, 0u,
        1u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &buffer_descriptor, nullptr};
    if (slot.gi_view != VK_NULL_HANDLE) {
      images[image_count] = {VK_NULL_HANDLE, slot.gi_view, VK_IMAGE_LAYOUT_GENERAL};
      writes[write_count++] = {
          VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, slot.trace_set, 22u, 0u,
          1u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &images[image_count], nullptr, nullptr};
      ++image_count;
    }
    procedures.update_descriptor_sets(device, write_count, writes.data(), 0u, nullptr);

    slot.valid = true;
    *out = slot;
    return true;
  }

