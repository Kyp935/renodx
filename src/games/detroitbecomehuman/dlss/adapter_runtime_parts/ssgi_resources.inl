// Impl: SSGI resources (mip chains, history, denoiser images).
// Part of adapter_runtime.cpp: included at its original place inside it (rebuild Phase 2, Dec 11 2026: the code
// was moved unchanged, in the same order; not a standalone header).

  void DestroySsgiResources(SsgiResources* resources) const {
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
    if (resources->constants_buffer != VK_NULL_HANDLE && ssgi_procedures.destroy_buffer != nullptr) {
      ssgi_procedures.destroy_buffer(device, resources->constants_buffer, nullptr);
    }
    if (resources->constants_memory != VK_NULL_HANDLE) {
      procedures.free_memory(device, resources->constants_memory, nullptr);
    }
    // The working images belong to the shared set (ssgi_scratch): not destroyed here.
    DestroySsgiPackedChain(&resources->packed);
    const bool failed = resources->failed;
    const std::uint64_t failed_at_ms = resources->failed_at_ms;
    *resources = {};
    resources->failed = failed;
    resources->failed_at_ms = failed_at_ms;
  }

  AdapterResult CreateSsgiMipChain(VkFormat format, VkExtent2D extent, MipChain* chain) const {
    std::uint32_t mip_count = 1u;
    for (std::uint32_t size = std::max(extent.width, extent.height);
         size > 1u && mip_count < adapter_shaders::SsgiBindings::kDepthMipCount;
         size >>= 1u) {
      ++mip_count;
    }
    chain->mip_count = mip_count;
    const VkImageCreateInfo image_info = {
        VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        nullptr,
        0u,
        VK_IMAGE_TYPE_2D,
        format,
        {extent.width, extent.height, 1u},
        mip_count,
        1u,
        VK_SAMPLE_COUNT_1_BIT,
        VK_IMAGE_TILING_OPTIMAL,
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT,
        VK_SHARING_MODE_EXCLUSIVE,
        0u,
        nullptr,
        VK_IMAGE_LAYOUT_UNDEFINED,
    };
    VkResult result =
        procedures.create_image(device, &image_info, nullptr, &chain->image);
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

    for (std::uint32_t mip = 0u; mip <= mip_count; ++mip) {
      const bool full_chain = mip == mip_count;
      const VkImageViewCreateInfo view_info = {
          VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
          nullptr,
          0u,
          chain->image,
          VK_IMAGE_VIEW_TYPE_2D,
          format,
          {VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
           VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY},
          {VK_IMAGE_ASPECT_COLOR_BIT, full_chain ? 0u : mip, full_chain ? mip_count : 1u, 0u, 1u},
      };
      VkImageView* target = full_chain ? &chain->view : &chain->mip_views[mip];
      result = procedures.create_image_view(device, &view_info, nullptr, target);
      if (result != VK_SUCCESS) return VulkanError(result);
    }
    return Success();
  }

  AdapterResult CreateSsgiConstantsBuffer(SsgiResources* resources) const {
    const VkBufferCreateInfo buffer_info = {
        VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        nullptr,
        0u,
        kSsgiConstantsBufferSize,
        VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
        VK_SHARING_MODE_EXCLUSIVE,
        0u,
        nullptr,
    };
    VkResult result = ssgi_procedures.create_buffer(
        device, &buffer_info, nullptr, &resources->constants_buffer);
    if (result != VK_SUCCESS) return VulkanError(result);
    VkMemoryRequirements requirements = {};
    ssgi_procedures.get_buffer_memory_requirements(
        device, resources->constants_buffer, &requirements);
    const auto memory_type = FindMemoryType(
        requirements.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (memory_type == std::numeric_limits<std::uint32_t>::max()) {
      return Fallback(AdapterDetail::kUnsupportedFormat);
    }
    const VkMemoryAllocateInfo memory_info = {
        VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, requirements.size, memory_type};
    result = procedures.allocate_memory(
        device, &memory_info, nullptr, &resources->constants_memory);
    if (result != VK_SUCCESS) return VulkanError(result);
    result = ssgi_procedures.bind_buffer_memory(
        device, resources->constants_buffer, resources->constants_memory, 0u);
    if (result != VK_SUCCESS) return VulkanError(result);
    result = ssgi_procedures.map_memory(
        device, resources->constants_memory, 0u, VK_WHOLE_SIZE, 0u,
        &resources->constants_mapped);
    if (result != VK_SUCCESS) return VulkanError(result);
    return Success();
  }

  AdapterResult CreateSsgiResources(
      ScratchBundle* bundle, VkExtent2D extent, VkExtent2D gi_extent, bool svgf_full, bool wet_full) const {
    auto& resources = bundle->ssgi;
    resources.extent = extent;
    resources.gi_extent = gi_extent;
    resources.svgf_full = svgf_full;
    resources.wet_full = wet_full;
    // The shared working images (EnsureSsgiScratch, called first with the same sizes and options).
    if (ssgi_scratch.generation == 0u || ssgi_scratch.extent.width != extent.width
        || ssgi_scratch.extent.height != extent.height || ssgi_scratch.gi_extent.width != gi_extent.width
        || ssgi_scratch.gi_extent.height != gi_extent.height || ssgi_scratch.svgf_full != svgf_full
        || ssgi_scratch.wet_full != wet_full) {
      return Fallback(AdapterDetail::kScratchCapacityExceeded);
    }
    resources.depth = ssgi_scratch.depth;
    resources.color = ssgi_scratch.color;
    resources.gi = ssgi_scratch.gi;
    resources.edges = ssgi_scratch.edges;
    resources.normal_fallback = ssgi_scratch.normal_fallback;
    resources.svgf_color = ssgi_scratch.svgf_color;
    resources.svgf_variance = ssgi_scratch.svgf_variance;
    resources.wet_mask = ssgi_scratch.wet_mask;
    resources.scratch_generation = ssgi_scratch.generation;
    auto result = CreateSsgiConstantsBuffer(&resources);
    if (!result.Succeeded()) return result;
    if (ssgi_timing_available) {
      // One timestamp before the passes and one after each (Dec 5 2026: per-pass times, kSsgiTimestamps).
      const VkQueryPoolCreateInfo query_info = {
          VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, nullptr, 0u, VK_QUERY_TYPE_TIMESTAMP, kSsgiTimestamps, 0u};
      if (ssgi_procedures.create_query_pool(device, &query_info, nullptr, &resources.query_pool)
          != VK_SUCCESS) {
        resources.query_pool = VK_NULL_HANDLE;  // timing is optional
      }
    }

    // Sized for every binding of the shared layout (see SsgiBindings): the
    // samplers, storage images and the CORTAO table are written only when used.
    const std::array<VkDescriptorPoolSize, 4u> pool_sizes = {{
        // + the RT GI image, the game's albedo, the game's lighting split, the material info (Dec 2 2026 evening)
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 24u},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 27u},  // + the wet-surface mask (item 5)
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1u},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u},
    }};
    const VkDescriptorPoolCreateInfo pool_info = {
        VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        nullptr,
        0u,
        1u,
        static_cast<std::uint32_t>(pool_sizes.size()),
        pool_sizes.data(),
    };
    VkResult vk_result = procedures.create_descriptor_pool(
        device, &pool_info, nullptr, &resources.descriptor_pool);
    if (vk_result != VK_SUCCESS) return VulkanError(vk_result);
    const VkDescriptorSetAllocateInfo allocate_info = {
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        nullptr,
        resources.descriptor_pool,
        1u,
        &ssgi_descriptor_set_layout,
    };
    vk_result = procedures.allocate_descriptor_sets(
        device, &allocate_info, &resources.descriptor_set);
    if (vk_result != VK_SUCCESS) return VulkanError(vk_result);

    // Stable descriptors: everything except the game's depth view.
    using Bindings = adapter_shaders::SsgiBindings;
    std::array<VkDescriptorImageInfo, Bindings::kCount> images = {};
    std::array<VkWriteDescriptorSet, Bindings::kCount> writes = {};
    std::uint32_t write_count = 0u;
    const auto add_image = [&](std::uint32_t binding, VkDescriptorType type, VkImageView view) {
      images[write_count] = {
          type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ? ssgi_sampler : VK_NULL_HANDLE,
          view,
          VK_IMAGE_LAYOUT_GENERAL,
      };
      writes[write_count] = {
          VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, resources.descriptor_set,
          binding, 0u, 1u, type, &images[write_count], nullptr, nullptr};
      ++write_count;
    };
    for (std::uint32_t mip = 0u; mip < Bindings::kDepthMipCount; ++mip) {
      // Tiny render targets have fewer MIPs; the shader bounds-checks with
      // imageSize, so repeating the last level is harmless.
      const auto level = std::min(mip, resources.depth.mip_count - 1u);
      add_image(Bindings::kDepthMip0 + mip, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                resources.depth.mip_views[level]);
      add_image(Bindings::kColorMip0 + mip, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                resources.color.mip_views[level]);
    }
    add_image(Bindings::kViewZ, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, resources.depth.view);
    add_image(Bindings::kColorMips, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, resources.color.view);
    images[write_count - 1u].sampler = ssgi_linear_sampler;
    add_image(Bindings::kSceneColor, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, bundle->color.view);
    add_image(Bindings::kOutGI, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, resources.gi.view);
    add_image(Bindings::kOutEdges, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, resources.edges.view);
    add_image(Bindings::kWorkingGI, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, resources.gi.view);
    add_image(Bindings::kWorkingEdges, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
              resources.edges.view);
    add_image(Bindings::kSceneColorRW, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, bundle->color.view);
    add_image(Bindings::kSvgfColorA, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
              resources.svgf_color[0u].view);
    add_image(Bindings::kSvgfColorB, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
              resources.svgf_color[1u].view);
    add_image(Bindings::kSvgfColorOutA, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
              resources.svgf_color[0u].view);
    add_image(Bindings::kSvgfColorOutB, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
              resources.svgf_color[1u].view);
    add_image(Bindings::kSvgfVarianceA, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
              resources.svgf_variance[0u].view);
    add_image(Bindings::kSvgfVarianceB, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
              resources.svgf_variance[1u].view);
    add_image(Bindings::kSvgfVarianceOutA, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
              resources.svgf_variance[0u].view);
    add_image(Bindings::kSvgfVarianceOutB, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
              resources.svgf_variance[1u].view);
    add_image(Bindings::kWetMaskOut, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, resources.wet_mask.view);
    const VkDescriptorBufferInfo buffer = {
        resources.constants_buffer, 0u, sizeof(ssgi::Constants)};
    writes[write_count] = {
        VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, resources.descriptor_set,
        Bindings::kConstants, 0u, 1u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &buffer,
        nullptr};
    ++write_count;
    procedures.update_descriptor_sets(device, write_count, writes.data(), 0u, nullptr);
    resources.ready = true;
    return Success();
  }

  void DestroySsgiHistory() const {
    for (auto& image : ssgi_history.gi) DestroyImage(&image);
    for (auto& image : ssgi_history.depth) DestroyImage(&image);
    for (auto& image : ssgi_history.moments) DestroyImage(&image);
    ssgi_history = {};
  }

  // Destroys retired history images that no in-flight frame can still use.
  void ReleaseRetiredSsgiImages() const {
    std::erase_if(ssgi_retired_images, [this](RetiredSsgiImage& retired) {
      if (ssgi_frame_counter - retired.retired_at < kSsgiRetireFrames) return false;
      DestroyImage(&retired.image);
      return true;
    });
    std::erase_if(ssgi_retired_scratch, [this](RetiredSsgiScratch& retired) {
      if (ssgi_frame_counter - retired.retired_at < kSsgiRetireFrames) return false;
      DestroySsgiScratch(&retired.scratch);
      return true;
    });
  }

  void DestroySsgiMipChain(MipChain* chain) const {
    for (auto view : chain->mip_views) {
      if (view != VK_NULL_HANDLE) procedures.destroy_image_view(device, view, nullptr);
    }
    if (chain->view != VK_NULL_HANDLE) procedures.destroy_image_view(device, chain->view, nullptr);
    if (chain->image != VK_NULL_HANDLE) procedures.destroy_image(device, chain->image, nullptr);
    if (chain->memory != VK_NULL_HANDLE) procedures.free_memory(device, chain->memory, nullptr);
    *chain = {};
  }

  void DestroySsgiScratch(SsgiScratch* scratch) const {
    DestroySsgiMipChain(&scratch->depth);
    DestroySsgiMipChain(&scratch->color);
    DestroyImage(&scratch->gi);
    DestroyImage(&scratch->edges);
    DestroyImage(&scratch->normal_fallback);
    for (auto& image : scratch->svgf_color) DestroyImage(&image);
    for (auto& image : scratch->svgf_variance) DestroyImage(&image);
    DestroyImage(&scratch->wet_mask);
    *scratch = {};
  }

  // The shared set out of use (a frame in flight may still read it): freed after kSsgiRetireFrames.
  void RetireSsgiScratch() const {
    if (ssgi_scratch.generation == 0u) return;
    ssgi_retired_scratch.push_back({ssgi_scratch, ssgi_frame_counter});
    ssgi_scratch = {};
  }

  // The shared working images at these sizes and options (a new generation when anything differs).
  bool EnsureSsgiScratch(VkExtent2D extent, VkExtent2D gi_extent, bool svgf_full, bool wet_full) const {
    if (ssgi_scratch.generation != 0u && ssgi_scratch.extent.width == extent.width
        && ssgi_scratch.extent.height == extent.height && ssgi_scratch.gi_extent.width == gi_extent.width
        && ssgi_scratch.gi_extent.height == gi_extent.height && ssgi_scratch.svgf_full == svgf_full
        && ssgi_scratch.wet_full == wet_full) {
      return true;
    }
    RetireSsgiScratch();
    SsgiScratch scratch;
    scratch.extent = extent;
    scratch.gi_extent = gi_extent;
    scratch.svgf_full = svgf_full;
    scratch.wet_full = wet_full;
    const VkExtent2D svgf_extent = svgf_full ? gi_extent : VkExtent2D{1u, 1u};
    const VkExtent2D wet_extent = wet_full ? extent : VkExtent2D{1u, 1u};
    bool ok = CreateSsgiMipChain(kSsgiScalarFormat, extent, &scratch.depth).Succeeded()
              && CreateSsgiMipChain(kAdaptedColorFormat, extent, &scratch.color).Succeeded()
              && CreateImage(kAdaptedColorFormat, gi_extent, &scratch.gi).Succeeded()
              && CreateImage(kSsgiScalarFormat, gi_extent, &scratch.edges).Succeeded()
              && CreateImage(VK_FORMAT_R32_UINT, {1u, 1u}, &scratch.normal_fallback).Succeeded();
    for (std::uint32_t index = 0u; ok && index < 2u; ++index) {
      ok = CreateImage(kAdaptedColorFormat, svgf_extent, &scratch.svgf_color[index]).Succeeded()
           && CreateImage(kSsgiScalarFormat, svgf_extent, &scratch.svgf_variance[index]).Succeeded();
    }
    // item 5 (r32f: no extended format)
    ok = ok && CreateImage(kSsgiScalarFormat, wet_extent, &scratch.wet_mask).Succeeded();
    if (!ok) {
      DestroySsgiScratch(&scratch);
      return false;
    }
    scratch.generation = ++ssgi_scratch_generations;
    ssgi_scratch = scratch;
    return true;
  }

  // The G-buffer extras of this frame (Material Colors; Dec 2 2026): our albedo and lighting-split images when they
  // match `extent`. The G-buffer passes leave them in COLOR_ATTACHMENT_OPTIMAL; the first reader after each
  // non-skin G-buffer begin moves both to GENERAL in its command buffer (the next frame's non-skin pass starts them
  // from UNDEFINED, so they can stay GENERAL until then). False = none (Material Colors off, another size).
  bool GbufferExtras(VkCommandBuffer command_buffer, VkExtent2D extent, albedo_probe::FrameAlbedo* out) const {
    albedo_probe::FrameAlbedo extras;
    if (!albedo_probe::LatestAlbedo(&extras) || extras.view == VK_NULL_HANDLE || extras.width != extent.width
        || extras.height != extent.height) {
      return false;
    }
    if (extras.serial != gbuffer_extras_serial) {
      gbuffer_extras_serial = extras.serial;
      std::array<VkImageMemoryBarrier, 3u> barriers = {};
      std::uint32_t count = 0u;
      for (const VkImage image : {extras.image, extras.lighting_image, extras.info_image}) {
        if (image == VK_NULL_HANDLE) continue;
        barriers[count++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,   nullptr,
                             VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,     VK_ACCESS_SHADER_READ_BIT,
                             VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                             VK_QUEUE_FAMILY_IGNORED,                  VK_QUEUE_FAMILY_IGNORED,
                             image,                                    {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u}};
      }
      procedures.cmd_pipeline_barrier(command_buffer, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0u, 0u, nullptr, 0u, nullptr, count,
                                      barriers.data());
    }
    *out = extras;
    return true;
  }

  // Shadow flicker filter (research builds, Dec 2 pm): the shared mask history for a render extent. Replaced
  // images retire like the GI history's.
  bool EnsureContactHistory(VkExtent2D extent) const {
    if (contact_history.extent.width == extent.width && contact_history.extent.height == extent.height
        && contact_history.images[0u].image != VK_NULL_HANDLE) {
      return true;
    }
    for (auto& image : contact_history.images) {
      if (image.image != VK_NULL_HANDLE) ssgi_retired_images.push_back({image, ssgi_frame_counter});
      image = {};
    }
    contact_history = {};
    contact_history.extent = extent;
    for (auto& image : contact_history.images) {
      if (!CreateImage(kAdaptedColorFormat, extent, &image).Succeeded()) {
        DestroyContactHistory();
        return false;
      }
    }
    return true;
  }

  void DestroyContactHistory() const {
    for (auto& image : contact_history.images) DestroyImage(&image);
    contact_history = {};
  }

  // (Re)creates the shared history for a new render extent.
  bool EnsureSsgiHistory(VkExtent2D extent) const {
    if (ssgi_history.extent.width == extent.width
        && ssgi_history.extent.height == extent.height
        && ssgi_history.gi[0u].image != VK_NULL_HANDLE) {
      return true;
    }
    for (auto* images : {&ssgi_history.gi, &ssgi_history.depth, &ssgi_history.moments}) {
      for (auto& image : *images) {
        if (image.image != VK_NULL_HANDLE) {
          ssgi_retired_images.push_back({image, ssgi_frame_counter});
        }
        image = {};
      }
    }
    ssgi_history = {};
    ssgi_history.extent = extent;
    for (std::uint32_t index = 0u; index < 2u; ++index) {
#ifdef DETROIT_RT_POC
      constexpr VkImageUsageFlags kHistoryUsage = VK_IMAGE_USAGE_TRANSFER_DST_BIT;  // RT GI feedback copy (Dec 5)
#else
      constexpr VkImageUsageFlags kHistoryUsage = 0u;
#endif
      if (!CreateImage(kAdaptedColorFormat, extent, &ssgi_history.gi[index], kHistoryUsage).Succeeded()
          || !CreateImage(kSsgiScalarFormat, extent, &ssgi_history.depth[index]).Succeeded()
          || !CreateImage(kAdaptedColorFormat, extent, &ssgi_history.moments[index])
                  .Succeeded()) {
        DestroySsgiHistory();
        return false;
      }
    }
    return true;
  }

  [[nodiscard]] static VkImageMemoryBarrier SsgiImageBarrier(
      VkImage image,
      std::uint32_t mip_count,
      VkImageLayout old_layout,
      VkAccessFlags source_access,
      VkAccessFlags destination_access) {
    return {
        VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        nullptr,
        source_access,
        destination_access,
        old_layout,
        VK_IMAGE_LAYOUT_GENERAL,
        VK_QUEUE_FAMILY_IGNORED,
        VK_QUEUE_FAMILY_IGNORED,
        image,
        {VK_IMAGE_ASPECT_COLOR_BIT, 0u, mip_count, 0u, 1u},
    };
  }

  void CmdComputeBarrier(VkCommandBuffer command_buffer,
                         std::span<const VkImageMemoryBarrier> barriers) const {
    procedures.cmd_pipeline_barrier(
        command_buffer,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0u, 0u, nullptr, 0u, nullptr,
        static_cast<std::uint32_t>(barriers.size()),
        barriers.data());
  }

  // ---- GI Method 2 (CORTAO) ----------------------------------------------------
  // Everything here is created the first time the method is selected, so sessions
  // that never use it pay nothing. A failure is reported to RecordSsgi, which then
  // runs Method 0 for the frame, before any command has been recorded.

  // The occluder table: 24 x 24 x 16 x 16-ray entries, read by the main pass.
  bool CreateSsgiCortaoTable() const {
    constexpr VkDeviceSize kTableBytes = sizeof(cortao::kOccluderLut16);
    const VkBufferCreateInfo buffer_info = {
        VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0u, kTableBytes,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_SHARING_MODE_EXCLUSIVE, 0u, nullptr};
    VkBuffer buffer = VK_NULL_HANDLE;
    if (ssgi_procedures.create_buffer(device, &buffer_info, nullptr, &buffer) != VK_SUCCESS) {
      return false;
    }
    VkMemoryRequirements requirements = {};
    ssgi_procedures.get_buffer_memory_requirements(device, buffer, &requirements);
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
    const VkMemoryAllocateInfo memory_info = {
        VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, requirements.size, memory_type};
    if (memory_type == std::numeric_limits<std::uint32_t>::max()
        || procedures.allocate_memory(device, &memory_info, nullptr, &memory) != VK_SUCCESS
        || ssgi_procedures.bind_buffer_memory(device, buffer, memory, 0u) != VK_SUCCESS
        || ssgi_procedures.map_memory(device, memory, 0u, VK_WHOLE_SIZE, 0u, &mapped)
               != VK_SUCCESS) {
      if (memory != VK_NULL_HANDLE) procedures.free_memory(device, memory, nullptr);
      ssgi_procedures.destroy_buffer(device, buffer, nullptr);
      return false;
    }
    std::memcpy(mapped, cortao::kOccluderLut16.data(), static_cast<std::size_t>(kTableBytes));
    ssgi_procedures.unmap_memory(device, memory);
    ssgi_cortao_table_buffer = buffer;
    ssgi_cortao_table_memory = memory;
    return true;
  }

