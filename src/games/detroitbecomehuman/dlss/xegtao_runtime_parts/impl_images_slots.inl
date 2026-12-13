// xegtao_runtime.cpp part: Impl: images and slot lifetime. Included at its original place in xegtao_runtime.cpp (rebuild Phase 4, Dec 13
// 2026: moved unchanged, in the same order; not a standalone header).
  // ---- Images ----------------------------------------------------------------
  void DestroyImage(Image* image) const {
    if (image->view != VK_NULL_HANDLE) procedures.destroy_image_view(device, image->view, nullptr);
    if (image->image != VK_NULL_HANDLE) procedures.destroy_image(device, image->image, nullptr);
    if (image->memory != VK_NULL_HANDLE) procedures.free_memory(device, image->memory, nullptr);
    *image = {};
  }

  // extra_usage: transfer bits for the AO Temporal Filter's copy (only on the images it copies, only while it is on).
  bool CreateImage(VkFormat format, VkExtent2D extent, std::uint32_t mips, Image* out,
                   VkImageUsageFlags extra_usage = 0u) {
    Image image = {};
    const VkImageCreateInfo image_info = {
        VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, 0u, VK_IMAGE_TYPE_2D, format,
        {extent.width, extent.height, 1u}, mips, 1u, VK_SAMPLE_COUNT_1_BIT,
        VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | extra_usage,
        VK_SHARING_MODE_EXCLUSIVE, 0u, nullptr, VK_IMAGE_LAYOUT_UNDEFINED};
    if (procedures.create_image(device, &image_info, nullptr, &image.image) != VK_SUCCESS) {
      return Fail("vkCreateImage failed for an XeGTAO image");
    }
    VkMemoryRequirements requirements = {};
    procedures.get_image_memory_requirements(device, image.image, &requirements);
    const auto memory_type =
        FindMemoryType(requirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (memory_type == std::numeric_limits<std::uint32_t>::max()) {
      DestroyImage(&image);
      return Fail("no device-local memory type for an XeGTAO image");
    }
    const VkMemoryAllocateInfo allocate_info = {
        VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, requirements.size, memory_type};
    if (procedures.allocate_memory(device, &allocate_info, nullptr, &image.memory) != VK_SUCCESS
        || procedures.bind_image_memory(device, image.image, image.memory, 0u) != VK_SUCCESS) {
      DestroyImage(&image);
      return Fail("could not allocate or bind XeGTAO image memory");
    }
    const VkImageViewCreateInfo view_info = {
        VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0u, image.image,
        VK_IMAGE_VIEW_TYPE_2D, format,
        {VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
         VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY},
        {VK_IMAGE_ASPECT_COLOR_BIT, 0u, mips, 0u, 1u}};
    if (procedures.create_image_view(device, &view_info, nullptr, &image.view) != VK_SUCCESS) {
      DestroyImage(&image);
      return Fail("could not create an XeGTAO image view");
    }
    *out = image;
    return true;
  }

  // ---- Slot lifetime ---------------------------------------------------------
  void DestroySlot(Slot* slot) const {
    if (slot->query_pool != VK_NULL_HANDLE && procedures.destroy_query_pool != nullptr) {
      procedures.destroy_query_pool(device, slot->query_pool, nullptr);
    }
    if (slot->params_mapped != nullptr) procedures.unmap_memory(device, slot->params_memory);
    if (slot->params != VK_NULL_HANDLE) procedures.destroy_buffer(device, slot->params, nullptr);
    if (slot->params_memory != VK_NULL_HANDLE) procedures.free_memory(device, slot->params_memory, nullptr);
    // Destroying the pool frees the set allocated from it.
    if (slot->pool != VK_NULL_HANDLE) procedures.destroy_descriptor_pool(device, slot->pool, nullptr);
    for (auto view : slot->depth_level_views) {
      if (view != VK_NULL_HANDLE) procedures.destroy_image_view(device, view, nullptr);
    }
    for (auto view : slot->packed_level_views) {
      if (view != VK_NULL_HANDLE) procedures.destroy_image_view(device, view, nullptr);
    }
    DestroyImage(&slot->packed);
    DestroyImage(&slot->depth);
    DestroyImage(&slot->ao);
    DestroyImage(&slot->edges);
    *slot = {};
  }

  void ReleaseRetired(bool everything) {
    std::erase_if(retired, [&](RetiredSlot& entry) {
      if (!everything && record_counter - entry.retired_at < kRetireRecords) return false;
      DestroySlot(&entry.slot);
      return true;
    });
  }

  // The parameter-buffer upload of the CORTAO table and its sampler are shared by
  // every slot; created on first use. False = CORTAO cannot run on this device.
  bool EnsureCortaoShared() {
    if (lut_buffer != VK_NULL_HANDLE) return true;
    if (!SupportsFormat(kPackedFormat)) {
      return Fail("R32_UINT sampled+storage images are not supported (CORTAO)");
    }
    if (border_sampler == VK_NULL_HANDLE) {
      const VkSamplerCreateInfo sampler_info = {
          VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, nullptr, 0u, VK_FILTER_NEAREST, VK_FILTER_NEAREST,
          VK_SAMPLER_MIPMAP_MODE_NEAREST, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
          VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
          0.0f, VK_FALSE, 1.0f, VK_FALSE, VK_COMPARE_OP_ALWAYS, 0.0f, VK_LOD_CLAMP_NONE,
          VK_BORDER_COLOR_INT_TRANSPARENT_BLACK, VK_FALSE};
      if (procedures.create_sampler(device, &sampler_info, nullptr, &border_sampler) != VK_SUCCESS) {
        border_sampler = VK_NULL_HANDLE;
        return Fail("vkCreateSampler failed for the CORTAO border sampler");
      }
    }
    constexpr VkDeviceSize kLutBytes = sizeof(cortao::kOccluderLut16);
    const VkBufferCreateInfo buffer_info = {
        VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0u, kLutBytes,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_SHARING_MODE_EXCLUSIVE, 0u, nullptr};
    VkBuffer buffer = VK_NULL_HANDLE;
    if (procedures.create_buffer(device, &buffer_info, nullptr, &buffer) != VK_SUCCESS) {
      return Fail("vkCreateBuffer failed for the CORTAO occluder table");
    }
    VkMemoryRequirements requirements = {};
    procedures.get_buffer_memory_requirements(device, buffer, &requirements);
    // Prefer memory the GPU reads without crossing the bus (ReBAR/BAR); fall back to host memory.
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
      return Fail("could not allocate or map the CORTAO occluder table");
    }
    std::memcpy(mapped, cortao::kOccluderLut16.data(), static_cast<std::size_t>(kLutBytes));
    procedures.unmap_memory(device, memory);
    lut_buffer = buffer;
    lut_memory = memory;
    return true;
  }

  bool CreateSlot(VkExtent2D depth_extent, VkExtent2D ao_extent, bool cortao, bool ao_transfer, Slot* out) {
    Slot slot = {};
    slot.depth_extent = depth_extent;
    slot.ao_extent = ao_extent;
    if (!CreateImage(kDepthFormat, depth_extent, kDepthMips, &slot.depth)
        || !CreateImage(kAoFormat, ao_extent, 1u, &slot.ao, ao_transfer ? VK_IMAGE_USAGE_TRANSFER_SRC_BIT : 0u)
        || !CreateImage(kEdgesFormat, ao_extent, 1u, &slot.edges)) {
      DestroySlot(&slot);
      return false;
    }
    slot.ao_transfer = ao_transfer;
    for (std::uint32_t level = 0u; level < kDepthMips; ++level) {
      const VkImageViewCreateInfo view_info = {
          VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0u, slot.depth.image,
          VK_IMAGE_VIEW_TYPE_2D, kDepthFormat,
          {VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
           VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY},
          {VK_IMAGE_ASPECT_COLOR_BIT, level, 1u, 0u, 1u}};
      if (procedures.create_image_view(device, &view_info, nullptr, &slot.depth_level_views[level])
          != VK_SUCCESS) {
        DestroySlot(&slot);
        return Fail("could not create an XeGTAO depth level view");
      }
    }

    if (cortao) {
      if (!EnsureCortaoShared()) {
        DestroySlot(&slot);
        return false;
      }
      if (!CreateImage(kPackedFormat, ao_extent, kPackedMips, &slot.packed)) {
        DestroySlot(&slot);
        return false;
      }
      for (std::uint32_t level = 0u; level < kPackedMips; ++level) {
        const VkImageViewCreateInfo view_info = {
            VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0u, slot.packed.image,
            VK_IMAGE_VIEW_TYPE_2D, kPackedFormat,
            {VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
             VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY},
            {VK_IMAGE_ASPECT_COLOR_BIT, level, 1u, 0u, 1u}};
        if (procedures.create_image_view(
                device, &view_info, nullptr, &slot.packed_level_views[level]) != VK_SUCCESS) {
          DestroySlot(&slot);
          return Fail("could not create a CORTAO packed level view");
        }
      }
      slot.has_cortao = true;
    }

    // Parameter buffer (host visible, persistently mapped).
    const VkBufferCreateInfo buffer_info = {
        VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0u, kParamsSize,
        VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, VK_SHARING_MODE_EXCLUSIVE, 0u, nullptr};
    if (procedures.create_buffer(device, &buffer_info, nullptr, &slot.params) != VK_SUCCESS) {
      DestroySlot(&slot);
      return Fail("vkCreateBuffer failed for the XeGTAO parameters");
    }
    VkMemoryRequirements requirements = {};
    procedures.get_buffer_memory_requirements(device, slot.params, &requirements);
    const auto memory_type = FindMemoryType(
        requirements.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (memory_type == std::numeric_limits<std::uint32_t>::max()) {
      DestroySlot(&slot);
      return Fail("no host-visible memory type for the XeGTAO parameters");
    }
    const VkMemoryAllocateInfo allocate_info = {
        VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, requirements.size, memory_type};
    if (procedures.allocate_memory(device, &allocate_info, nullptr, &slot.params_memory) != VK_SUCCESS
        || procedures.bind_buffer_memory(device, slot.params, slot.params_memory, 0u) != VK_SUCCESS
        || procedures.map_memory(device, slot.params_memory, 0u, VK_WHOLE_SIZE, 0u, &slot.params_mapped)
               != VK_SUCCESS) {
      DestroySlot(&slot);
      return Fail("could not allocate or map the XeGTAO parameters");
    }
    std::memset(slot.params_mapped, 0, static_cast<std::size_t>(kParamsSize));

    if (timing_available) {
      const VkQueryPoolCreateInfo query_info = {
          VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, nullptr, 0u, VK_QUERY_TYPE_TIMESTAMP, 4u, 0u};
      if (procedures.create_query_pool(device, &query_info, nullptr, &slot.query_pool)
          != VK_SUCCESS) {
        slot.query_pool = VK_NULL_HANDLE;  // timing is optional
      }
    }

    // One set holds everything; each shader declares only what it uses.
    // Budget the whole layout (bindings 0-19), not only what a slot writes:
    // storage images 0-4, 6, 7, 11-16; samplers 5, 8, 9, 17; uniforms 10, 19; storage buffer 18.
    const std::array<VkDescriptorPoolSize, 4u> pool_sizes = {{
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, kDepthMips + 2u + kPackedMips},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 4u},
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 2u},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u},
    }};
    const VkDescriptorPoolCreateInfo pool_info = {
        VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0u, 1u,
        static_cast<std::uint32_t>(pool_sizes.size()), pool_sizes.data()};
    if (procedures.create_descriptor_pool(device, &pool_info, nullptr, &slot.pool) != VK_SUCCESS) {
      DestroySlot(&slot);
      return Fail("vkCreateDescriptorPool failed for XeGTAO");
    }
    const VkDescriptorSetAllocateInfo set_info = {
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, slot.pool, 1u, &set1_layout};
    if (procedures.allocate_descriptor_sets(device, &set_info, &slot.set) != VK_SUCCESS) {
      DestroySlot(&slot);
      return Fail("vkAllocateDescriptorSets failed for XeGTAO");
    }

    std::array<VkDescriptorImageInfo, kDepthMips + 5u + kPackedMips + 1u> images = {};
    std::array<VkWriteDescriptorSet, kBindingCount> writes = {};
    std::uint32_t count = 0u;
    const auto add_image = [&](std::uint32_t binding, VkDescriptorType type, VkSampler image_sampler,
                               VkImageView view) {
      images[count] = {image_sampler, view, VK_IMAGE_LAYOUT_GENERAL};
      writes[count] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, slot.set, binding, 0u, 1u,
                       type, &images[count], nullptr, nullptr};
      ++count;
    };
    for (std::uint32_t level = 0u; level < kDepthMips; ++level) {
      add_image(kBindingDepthMip0 + level, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_NULL_HANDLE,
                slot.depth_level_views[level]);
    }
    add_image(kBindingViewZ, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, sampler, slot.depth.view);
    add_image(kBindingOutAO, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_NULL_HANDLE, slot.ao.view);
    add_image(kBindingOutEdges, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_NULL_HANDLE, slot.edges.view);
    add_image(kBindingWorkingAO, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, sampler, slot.ao.view);
    add_image(kBindingWorkingEdges, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, sampler,
              slot.edges.view);
    const VkDescriptorBufferInfo buffer_descriptor = {slot.params, 0u, sizeof(xegtao::Constants)};
    writes[count] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, slot.set, kBindingConstants,
                     0u, 1u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &buffer_descriptor,
                     nullptr};
    ++count;
    // CORTAO bindings. Slots without CORTAO resources leave them unwritten: the
    // XeGTAO shaders never use them. The constants at binding 19 are written for every slot: RTAO
    // (research builds) keeps its per-frame block there (detroit_ao_rt RtaoFrame).
    const VkDescriptorBufferInfo lut_descriptor = {lut_buffer, 0u, VK_WHOLE_SIZE};
    static_assert(sizeof(xegtao::CortaoConstants) <= kBinding19Bytes);
    const VkDescriptorBufferInfo cortao_descriptor = {slot.params, kCortaoParamsOffset, kBinding19Bytes};
    if (!slot.has_cortao) {
      writes[count] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, slot.set,
                       kBindingCortaoConstants, 0u, 1u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr,
                       &cortao_descriptor, nullptr};
      ++count;
    }
    if (slot.has_cortao) {
      for (std::uint32_t level = 0u; level < kPackedMips; ++level) {
        add_image(kBindingPackedMip0 + level, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_NULL_HANDLE,
                  slot.packed_level_views[level]);
      }
      add_image(kBindingPackedSampled, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, border_sampler,
                slot.packed.view);
      writes[count] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, slot.set,
                       kBindingOccluderLut, 0u, 1u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr,
                       &lut_descriptor, nullptr};
      ++count;
      writes[count] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, slot.set,
                       kBindingCortaoConstants, 0u, 1u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr,
                       &cortao_descriptor, nullptr};
      ++count;
    }
    procedures.update_descriptor_sets(device, count, writes.data(), 0u, nullptr);

    slot.valid = true;
    *out = slot;
    return true;
  }

