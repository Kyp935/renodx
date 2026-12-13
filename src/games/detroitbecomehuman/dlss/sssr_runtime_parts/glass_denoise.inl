// Impl: RT glass history and the denoiser pipelines.
// Part of sssr_runtime.cpp: included at its original place inside it (rebuild Phase 2, Dec 11 2026: the code
// was moved unchanged, in the same order; not a standalone header).

#ifdef DETROIT_RT_POC
  // RT glass (Dec 8 2026): the slot's glass image (rgba16f, the pass's size), made the first time glass runs in the
  // slot and written to its trace set's binding 24. False (and not tried again for this slot): no glass in it.
  // A device-local 2D image with one view. False: nothing is left made.
  bool MakeImage2D(VkFormat format, VkImageUsageFlags usage, VkExtent2D extent, VkImage* image, VkDeviceMemory* memory,
                   VkImageView* view) {
    *image = VK_NULL_HANDLE;
    *memory = VK_NULL_HANDLE;
    *view = VK_NULL_HANDLE;
    if (extent.width == 0u || extent.height == 0u) return false;
    const VkImageCreateInfo info = {
        VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, 0u, VK_IMAGE_TYPE_2D, format, {extent.width, extent.height, 1u},
        1u, 1u, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL, usage, VK_SHARING_MODE_EXCLUSIVE, 0u, nullptr,
        VK_IMAGE_LAYOUT_UNDEFINED};
    if (procedures.create_image(device, &info, nullptr, image) != VK_SUCCESS) {
      *image = VK_NULL_HANDLE;
      return false;
    }
    VkMemoryRequirements requirements = {};
    procedures.get_image_memory_requirements(device, *image, &requirements);
    const std::uint32_t type = FindMemoryType(requirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    const VkMemoryAllocateInfo allocate = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, requirements.size, type};
    bool ok = type != std::numeric_limits<std::uint32_t>::max()
              && procedures.allocate_memory(device, &allocate, nullptr, memory) == VK_SUCCESS
              && procedures.bind_image_memory(device, *image, *memory, 0u) == VK_SUCCESS;
    if (ok) {
      const VkImageViewCreateInfo view_info = {
          VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0u, *image, VK_IMAGE_VIEW_TYPE_2D, format,
          {VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
           VK_COMPONENT_SWIZZLE_IDENTITY},
          {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u}};
      ok = procedures.create_image_view(device, &view_info, nullptr, view) == VK_SUCCESS;
    }
    if (!ok) {
      if (*view != VK_NULL_HANDLE) procedures.destroy_image_view(device, *view, nullptr);
      if (*image != VK_NULL_HANDLE) procedures.destroy_image(device, *image, nullptr);
      if (*memory != VK_NULL_HANDLE) procedures.free_memory(device, *memory, nullptr);
      *view = VK_NULL_HANDLE;
      *image = VK_NULL_HANDLE;
      *memory = VK_NULL_HANDLE;
    }
    return ok;
  }

  bool EnsureGlassImage(Slot* slot) {
    if (slot->glass_view != VK_NULL_HANDLE) return true;
    if (slot->glass_failed || slot->trace_set == VK_NULL_HANDLE) return false;
    slot->glass_failed = true;  // until everything below worked
    if (!MakeImage2D(VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT,
                     slot->base_extent, &slot->glass_image, &slot->glass_memory, &slot->glass_view)) {
      return false;
    }
    // The glass history (Dec 9 2026 evening): where each glass pixel's glass point was on screen last frame.
    if (!MakeImage2D(VK_FORMAT_R16G16_SFLOAT, VK_IMAGE_USAGE_STORAGE_BIT, slot->base_extent,
                     &slot->glass_motion_image, &slot->glass_motion_memory, &slot->glass_motion_view)) {
      procedures.destroy_image_view(device, slot->glass_view, nullptr);
      procedures.destroy_image(device, slot->glass_image, nullptr);
      procedures.free_memory(device, slot->glass_memory, nullptr);
      slot->glass_view = VK_NULL_HANDLE;
      slot->glass_image = VK_NULL_HANDLE;
      slot->glass_memory = VK_NULL_HANDLE;
      return false;
    }
    const VkDescriptorImageInfo image = {VK_NULL_HANDLE, slot->glass_view, VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo motion = {VK_NULL_HANDLE, slot->glass_motion_view, VK_IMAGE_LAYOUT_GENERAL};
    const std::array<VkWriteDescriptorSet, 2> writes = {{
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, slot->trace_set, 24u, 0u, 1u,
         VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &image, nullptr, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, slot->trace_set, 27u, 0u, 1u,
         VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &motion, nullptr, nullptr},
    }};
    procedures.update_descriptor_sets(device, 2u, writes.data(), 0u, nullptr);
    slot->glass_failed = false;
    return true;
  }

  // ---- RT glass history (Dec 9 2026 evening; the author: "flickering of some objects in glass reflections, hair sometimes
  // appears dark for a moment through glass") --------------------------------------------------------------------------
  // The glass pass traces one mirror ray per pixel, with no history: whatever a ray hits differently from one frame to
  // the next (an object only some frames hold, a character it looks past, another colour source) showed at once. Two
  // images of the pass's size, used in turn: detroit_rt_glass_temporal blends this frame's change with last frame's
  // (taken where the glass point was last frame, clamped to this frame's 3x3 neighbourhood: the usual temporal filter),
  // and the composite reads the result. Shared by all RT slots (frames run in order on the queue).
  struct GlassHistory {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
  };
  std::array<GlassHistory, 2> glass_history = {};
  VkExtent2D glass_history_extent = {0u, 0u};
  bool glass_history_cleared = false;
  std::uint32_t glass_history_parity = 0u;
  bool glass_history_failed = false;
  struct RetiredGlassHistory {
    GlassHistory images;
    std::uint64_t retired_at = 0u;
  };
  std::vector<RetiredGlassHistory> retired_glass_history;
  VkPipeline glass_temporal_pipeline = VK_NULL_HANDLE;
  bool glass_temporal_failed = false;

  void DestroyGlassHistoryImages(GlassHistory* h) {
    if (h->view != VK_NULL_HANDLE) procedures.destroy_image_view(device, h->view, nullptr);
    if (h->image != VK_NULL_HANDLE) procedures.destroy_image(device, h->image, nullptr);
    if (h->memory != VK_NULL_HANDLE) procedures.free_memory(device, h->memory, nullptr);
    *h = {};
  }

  void ReleaseRetiredGlassHistory(bool everything) {
    std::erase_if(retired_glass_history, [&](RetiredGlassHistory& entry) {
      if (!everything && record_counter - entry.retired_at < kRetireRecords) return false;
      DestroyGlassHistoryImages(&entry.images);
      return true;
    });
  }

  // The two history images at this size (a new size retires the old ones; records in flight may still read them).
  bool EnsureGlassHistory(VkExtent2D extent) {
    ReleaseRetiredGlassHistory(false);
    if (glass_history_failed) return false;
    if (glass_history[0].view != VK_NULL_HANDLE && glass_history_extent.width == extent.width
        && glass_history_extent.height == extent.height) {
      return true;
    }
    for (auto& h : glass_history) {
      if (h.view != VK_NULL_HANDLE) retired_glass_history.push_back({h, record_counter});
      h = {};
    }
    glass_history_cleared = false;
    glass_history_extent = extent;
    for (auto& h : glass_history) {
      if (!MakeImage2D(VK_FORMAT_R16G16B16A16_SFLOAT,
                       VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                       extent, &h.image, &h.memory, &h.view)) {
        for (auto& made : glass_history) DestroyGlassHistoryImages(&made);
        glass_history_failed = true;  // not tried again: the composite then takes the glass pass's own change
        namespace rt = renodx::games::detroitbecomehuman::dlss::rt_poc;
        rt::LogText("glass: the glass history images could not be made (the glass reflections are not steadied)");
        return false;
      }
    }
    return true;
  }

  // ---- In-shader glass (Dec 12 2026; rt_poc_parts/glass_in_shader.inl) ------------------------------------------------
  // The fixed pair the game's patched glass shaders read through DGI's set 7: the steadied change, copied here after the
  // glass history every frame (rgba16f), and the glass depth the glass pass writes (r32f, set 1 binding 30: the device
  // depth of in-shader glass, 0 elsewhere). Shared by all slots; a new size retires the old pair (records in flight and
  // the game's glass draws may still read it). The depth image exists whenever the glass pass runs (binding 30 is
  // always written); the copy and the publish only while in-shader glass is active.
  GlassHistory in_shader_change = {};
  GlassHistory in_shader_depth = {};
  GlassHistory glass_identity = {};  // the glass match check (Dec 12 2026): the glass pass's object per pixel (r32ui)
  GlassHistory glass_marks = {};     // ... and where the game's patched glass shaders drew (r32ui; cleared by the composite)
  VkExtent2D in_shader_extent = {0u, 0u};
  VkExtent2D in_shader_change_extent = {0u, 0u};  // the change image: the game's glass target size (Dec 12 2026)
  bool in_shader_fresh = false;
  bool in_shader_failed = false;
  std::vector<RetiredGlassHistory> retired_in_shader;

  // Dec 12 2026 (glass sizes: the glass pass has the SSR pass's size, 1280x535, the game drew its glass at 1505x629 with
  // DLSS): the plane, identity and marks images have the glass pass's size; the change image the game's glass target's
  // (the composite's image last frame; the glass pass's until known), filled by a linear blit. The patched shaders read
  // the change at their own pixel and the plane at their pixel x plane size / change size.
  bool EnsureInShaderImages(VkExtent2D extent) {
    namespace rt_target = renodx::games::detroitbecomehuman::dlss::rt_poc;
    VkExtent2D target = extent;
    if (const auto t = rt_target::GlassTargetExtent(); t.first != 0u && t.second != 0u) target = {t.first, t.second};
    std::erase_if(retired_in_shader, [&](RetiredGlassHistory& entry) {
      if (record_counter - entry.retired_at < kRetireRecords) return false;
      DestroyGlassHistoryImages(&entry.images);
      return true;
    });
    if (in_shader_failed) return false;
    if (in_shader_depth.view != VK_NULL_HANDLE && in_shader_extent.width == extent.width
        && in_shader_extent.height == extent.height && in_shader_change_extent.width == target.width
        && in_shader_change_extent.height == target.height) {
      return true;
    }
    for (GlassHistory* h : {&in_shader_change, &in_shader_depth, &glass_identity, &glass_marks}) {
      if (h->view != VK_NULL_HANDLE) retired_in_shader.push_back({*h, record_counter});
      *h = {};
    }
    in_shader_extent = extent;
    in_shader_change_extent = target;
    renodx::games::detroitbecomehuman::dlss::rt_poc::NoteGlassInShaderExtent(extent.width, extent.height);
    if (!MakeImage2D(VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, target,
                     &in_shader_change.image, &in_shader_change.memory, &in_shader_change.view)
        || !MakeImage2D(VK_FORMAT_R32G32B32A32_SFLOAT, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, extent,
                        &in_shader_depth.image, &in_shader_depth.memory, &in_shader_depth.view)
        || !MakeImage2D(VK_FORMAT_R32_UINT, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, extent,
                        &glass_identity.image, &glass_identity.memory, &glass_identity.view)
        || !MakeImage2D(VK_FORMAT_R32_UINT, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, extent,
                        &glass_marks.image, &glass_marks.memory, &glass_marks.view)) {
      DestroyGlassHistoryImages(&in_shader_change);
      DestroyGlassHistoryImages(&in_shader_depth);
      DestroyGlassHistoryImages(&glass_identity);
      DestroyGlassHistoryImages(&glass_marks);
      in_shader_failed = true;  // the glass pass then does not run (its binding 30 would be empty)
      namespace rt = renodx::games::detroitbecomehuman::dlss::rt_poc;
      rt::LogText("glass: the in-shader glass images could not be made (no RT reflections on glass)");
      return false;
    }
    in_shader_fresh = true;
    return true;
  }

  // Binding 30 of the slot's trace set, before the set is bound.
  void WriteInShaderDepth(Slot& slot) {
    if (slot.in_shader_depth_written == in_shader_depth.view && slot.glass_identity_written == glass_identity.view) return;
    const VkDescriptorImageInfo info = {VK_NULL_HANDLE, in_shader_depth.view, VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo identity = {VK_NULL_HANDLE, glass_identity.view, VK_IMAGE_LAYOUT_GENERAL};
    const std::array<VkWriteDescriptorSet, 2> writes = {{
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, slot.trace_set, 30u, 0u, 1u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
         &info, nullptr, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, slot.trace_set, 31u, 0u, 1u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
         &identity, nullptr, nullptr},
    }};
    procedures.update_descriptor_sets(device, 2u, writes.data(), 0u, nullptr);
    slot.in_shader_depth_written = in_shader_depth.view;
    slot.glass_identity_written = glass_identity.view;
  }

  // Before the glass pass: a new pair goes UNDEFINED -> GENERAL (cleared); every frame, last frame's glass draws (the
  // patched shaders read both in the fragment stage) finish before this frame writes them.
  void InShaderBeforeGlass(VkCommandBuffer command_buffer) {
    if (in_shader_fresh) {
      std::array<VkImageMemoryBarrier, 4> to_general = {};
      const std::array<VkImage, 4> images = {in_shader_change.image, in_shader_depth.image, glass_identity.image,
                                             glass_marks.image};
      for (std::size_t i = 0u; i < 4u; ++i) {
        to_general[i] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0u, VK_ACCESS_TRANSFER_WRITE_BIT,
                         VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, VK_QUEUE_FAMILY_IGNORED,
                         VK_QUEUE_FAMILY_IGNORED, images[i], {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u}};
      }
      procedures.cmd_pipeline_barrier(command_buffer, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0u, 0u,
                                nullptr, 0u, nullptr, 4u, to_general.data());
      const VkClearColorValue zero = {};
      const VkImageSubresourceRange range = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
      if (procedures.cmd_clear_color_image != nullptr) {
        procedures.cmd_clear_color_image(command_buffer, in_shader_change.image, VK_IMAGE_LAYOUT_GENERAL, &zero, 1u, &range);
        procedures.cmd_clear_color_image(command_buffer, in_shader_depth.image, VK_IMAGE_LAYOUT_GENERAL, &zero, 1u, &range);
        procedures.cmd_clear_color_image(command_buffer, glass_identity.image, VK_IMAGE_LAYOUT_GENERAL, &zero, 1u, &range);
        procedures.cmd_clear_color_image(command_buffer, glass_marks.image, VK_IMAGE_LAYOUT_GENERAL, &zero, 1u, &range);
      }
      in_shader_fresh = false;
    }
    const VkMemoryBarrier before = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                    VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT,
                                    VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};
    procedures.cmd_pipeline_barrier(command_buffer,
                              VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT
                                  | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,  // + the composite's reads (match check)
                              VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, 0u, 1u, &before, 0u,
                              nullptr, 0u, nullptr);
  }

  // After the glass pass (and its history): the steadied change copied into the fixed image; both made visible to the
  // game's glass draws (fragment stage) later in the frame; published to the twins' set.
  void InShaderAfterGlass(VkCommandBuffer command_buffer, VkImage steadied) {
    namespace rt = renodx::games::detroitbecomehuman::dlss::rt_poc;
    if (!rt::GlassInShaderActive() || steadied == VK_NULL_HANDLE || in_shader_change.image == VK_NULL_HANDLE
        || procedures.cmd_blit_image == nullptr) {
      return;
    }
    const VkMemoryBarrier written = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT,
                                     VK_ACCESS_TRANSFER_READ_BIT};
    procedures.cmd_pipeline_barrier(command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0u,
                              1u, &written, 0u, nullptr, 0u, nullptr);
    // A linear blit to the game's glass target size (rgba16f: blit and linear filtering are required formats): the same
    // bilinear tap as the composite's, rgb / |a| taken by the shader.
    const VkImageBlit region = {{VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u},
                                {{0, 0, 0},
                                 {static_cast<std::int32_t>(in_shader_extent.width),
                                  static_cast<std::int32_t>(in_shader_extent.height), 1}},
                                {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u},
                                {{0, 0, 0},
                                 {static_cast<std::int32_t>(in_shader_change_extent.width),
                                  static_cast<std::int32_t>(in_shader_change_extent.height), 1}}};
    procedures.cmd_blit_image(command_buffer, steadied, VK_IMAGE_LAYOUT_GENERAL, in_shader_change.image,
                              VK_IMAGE_LAYOUT_GENERAL, 1u, &region, VK_FILTER_LINEAR);
    const VkMemoryBarrier visible = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                     VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                                     VK_ACCESS_SHADER_READ_BIT};
    procedures.cmd_pipeline_barrier(command_buffer, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                              VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0u, 1u, &visible, 0u, nullptr, 0u, nullptr);
    rt::PublishGlassInShader(device, in_shader_change.view, in_shader_depth.view, glass_marks.view);
  }

  // Bindings 28 (last frame's steadied change) and 29 (this frame's) of the slot's trace set, before the set is bound.
  void WriteGlassHistory(Slot& slot) {
    const VkImageView in = glass_history[glass_history_parity ^ 1u].view;
    const VkImageView out = glass_history[glass_history_parity].view;
    if (slot.glass_history_written[0] == in && slot.glass_history_written[1] == out) return;
    const VkDescriptorImageInfo in_info = {linear_sampler, in, VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo out_info = {VK_NULL_HANDLE, out, VK_IMAGE_LAYOUT_GENERAL};
    const std::array<VkWriteDescriptorSet, 2> writes = {{
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, slot.trace_set, 28u, 0u, 1u,
         VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &in_info, nullptr, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, slot.trace_set, 29u, 0u, 1u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
         &out_info, nullptr, nullptr},
    }};
    procedures.update_descriptor_sets(device, 2u, writes.data(), 0u, nullptr);
    slot.glass_history_written[0] = in;
    slot.glass_history_written[1] = out;
  }

  // First use of the history images: UNDEFINED -> GENERAL, cleared to 0 (no glass: the first frame takes its own).
  void ClearGlassHistory(VkCommandBuffer command_buffer) {
    if (glass_history_cleared) return;
    std::array<VkImageMemoryBarrier, 2> to_general = {};
    for (std::size_t i = 0u; i < 2u; ++i) {
      to_general[i] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0u, VK_ACCESS_TRANSFER_WRITE_BIT,
                       VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, VK_QUEUE_FAMILY_IGNORED,
                       VK_QUEUE_FAMILY_IGNORED, glass_history[i].image, {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u}};
    }
    procedures.cmd_pipeline_barrier(command_buffer, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                    0u, 0u, nullptr, 0u, nullptr, 2u, to_general.data());
    const VkClearColorValue zero = {};
    const VkImageSubresourceRange range = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
    for (const auto& h : glass_history) {
      procedures.cmd_clear_color_image(command_buffer, h.image, VK_IMAGE_LAYOUT_GENERAL, &zero, 1u, &range);
    }
    const VkMemoryBarrier cleared = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT,
                                     VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
    procedures.cmd_pipeline_barrier(command_buffer, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0u, 1u, &cleared, 0u, nullptr, 0u, nullptr);
    glass_history_cleared = true;
  }
#endif

  // ---- Objects tied to the game's pipeline layout ------------------------------
  // spec_value >= 0 sets specialization constant 0 (int). layout: VK_NULL_HANDLE = pipeline_layout.
  bool CreatePipeline(
      std::span<const std::uint32_t> spirv, VkPipeline* pipeline, std::int32_t spec_value = -1,
      VkPipelineLayout layout = VK_NULL_HANDLE) {
    const VkShaderModuleCreateInfo module_info = {
        VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0u, spirv.size_bytes(), spirv.data()};
    VkShaderModule module = VK_NULL_HANDLE;
    if (procedures.create_shader_module(device, &module_info, nullptr, &module) != VK_SUCCESS) {
      return Fail("vkCreateShaderModule failed");
    }
    const VkSpecializationMapEntry spec_entry = {0u, 0u, sizeof(std::int32_t)};
    const VkSpecializationInfo spec_info = {1u, &spec_entry, sizeof(spec_value), &spec_value};
    const VkPipelineShaderStageCreateInfo stage = {
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0u,
        VK_SHADER_STAGE_COMPUTE_BIT, module, "main", spec_value >= 0 ? &spec_info : nullptr};
    const VkComputePipelineCreateInfo pipeline_info = {
        VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0u, stage,
        layout != VK_NULL_HANDLE ? layout : pipeline_layout, VK_NULL_HANDLE, 0};
    const VkResult result = procedures.create_compute_pipelines(
        device, pipeline_disk_cache::Get(device, get_device_proc_addr), 1u, &pipeline_info, nullptr, pipeline);
    procedures.destroy_shader_module(device, module, nullptr);
    if (result == VK_SUCCESS) pipeline_disk_cache::NoteCreated(spirv.data(), spirv.size_bytes());
    return result == VK_SUCCESS ? true : Fail("vkCreateComputePipelines failed");
  }

  void DestroyPipelineObjects() {
    // The denoiser objects first: their layout may be pipeline_layout itself.
    for (auto& pipeline : denoise_pipelines) {
      if (pipeline != VK_NULL_HANDLE) procedures.destroy_pipeline(device, pipeline, nullptr);
      pipeline = VK_NULL_HANDLE;
    }
    if (denoise_layout_owned && denoise_layout != VK_NULL_HANDLE) {
      procedures.destroy_pipeline_layout(device, denoise_layout, nullptr);
    }
    denoise_layout = VK_NULL_HANDLE;
    denoise_layout_owned = false;
    denoise_key_set0 = VK_NULL_HANDLE;
    denoise_key_push_count = 0u;
    denoise_pipelines_failed = false;
    for (auto* pipeline : {&first_pipeline, &reduce_pipeline, &trace_pipeline, &normal_pipeline,
                           &cache_clear_pipeline, &cache_fill_pipeline,
                           &cache_reproject_pipelines[0],
                           &cache_reproject_pipelines[1], &cache_reproject_pipelines[2],
                           &cache_reproject_pipelines[3], &cache_splat_pipelines[0], &cache_splat_pipelines[1],
                           &cache_splat_pipelines[2]}) {
      if (*pipeline != VK_NULL_HANDLE) procedures.destroy_pipeline(device, *pipeline, nullptr);
      *pipeline = VK_NULL_HANDLE;
    }
#ifdef DETROIT_RT_POC
    // The current RT pass pipelines (their layouts belong to rt_poc). Ones replaced earlier were kept
    // for frames in flight and are not tracked.
    for (auto* list : {&rt_trace_pipelines, &rt_aim_pipelines, &rt_leaf_pipelines, &rt_leaf_aim_pipelines}) {
      for (auto& pipeline : *list) {
        if (pipeline != VK_NULL_HANDLE) procedures.destroy_pipeline(device, pipeline, nullptr);
        pipeline = VK_NULL_HANDLE;
      }
    }
    rt_trace_layouts = {};
    rt_aim_layouts = {};
    rt_leaf_layouts = {};
    rt_leaf_aim_layouts = {};
    if (rt_memory_pipeline != VK_NULL_HANDLE) procedures.destroy_pipeline(device, rt_memory_pipeline, nullptr);
    rt_memory_pipeline = VK_NULL_HANDLE;
    rt_memory_layout = VK_NULL_HANDLE;
    if (rt_resolve_pipeline != VK_NULL_HANDLE) procedures.destroy_pipeline(device, rt_resolve_pipeline, nullptr);
    rt_resolve_pipeline = VK_NULL_HANDLE;
    rt_resolve_layout = VK_NULL_HANDLE;
    if (rt_gi_pipeline != VK_NULL_HANDLE) procedures.destroy_pipeline(device, rt_gi_pipeline, nullptr);
    rt_gi_pipeline = VK_NULL_HANDLE;
    rt_gi_layout = VK_NULL_HANDLE;
    for (auto& pipeline : rt_glass_pipelines) {
      if (pipeline != VK_NULL_HANDLE) procedures.destroy_pipeline(device, pipeline, nullptr);
      pipeline = VK_NULL_HANDLE;
    }
    rt_glass_layouts = {};
    for (auto& entry : rt_layout_pipelines) {
      if (entry.second != VK_NULL_HANDLE) procedures.destroy_pipeline(device, entry.second, nullptr);
    }
    rt_layout_pipelines.clear();
    // RT glass history (Dec 9 2026 evening).
    if (glass_temporal_pipeline != VK_NULL_HANDLE) procedures.destroy_pipeline(device, glass_temporal_pipeline, nullptr);
    glass_temporal_pipeline = VK_NULL_HANDLE;
    glass_temporal_failed = false;
    for (auto& h : glass_history) DestroyGlassHistoryImages(&h);
    ReleaseRetiredGlassHistory(true);
    glass_history_extent = {0u, 0u};
    glass_history_cleared = false;
    glass_history_failed = false;
    // RT glass DFG copy (Dec 9 2026).
    if (dfg_pipeline != VK_NULL_HANDLE) procedures.destroy_pipeline(device, dfg_pipeline, nullptr);
    if (dfg_pipeline_layout != VK_NULL_HANDLE) procedures.destroy_pipeline_layout(device, dfg_pipeline_layout, nullptr);
    if (dfg_pool != VK_NULL_HANDLE) procedures.destroy_descriptor_pool(device, dfg_pool, nullptr);
    if (dfg_set_layout != VK_NULL_HANDLE) procedures.destroy_descriptor_set_layout(device, dfg_set_layout, nullptr);
    if (dfg_view != VK_NULL_HANDLE) procedures.destroy_image_view(device, dfg_view, nullptr);
    if (dfg_image != VK_NULL_HANDLE) procedures.destroy_image(device, dfg_image, nullptr);
    if (dfg_memory != VK_NULL_HANDLE) procedures.free_memory(device, dfg_memory, nullptr);
    dfg_pipeline = VK_NULL_HANDLE;
    dfg_pipeline_layout = VK_NULL_HANDLE;
    dfg_pool = VK_NULL_HANDLE;
    dfg_set_layout = VK_NULL_HANDLE;
    dfg_view = VK_NULL_HANDLE;
    dfg_image = VK_NULL_HANDLE;
    dfg_memory = VK_NULL_HANDLE;
    dfg_copies = 0u;
    dfg_copied_from = VK_NULL_HANDLE;
    dfg_cleared = false;
    dfg_failed = false;
    for (auto& s : slots) {  // binding 26 is written again with the next image
      s.glass_dfg_written = VK_NULL_HANDLE;
      s.glass_dfg_set = VK_NULL_HANDLE;
    }
#endif
    if (pipeline_layout != VK_NULL_HANDLE) {
      procedures.destroy_pipeline_layout(device, pipeline_layout, nullptr);
      pipeline_layout = VK_NULL_HANDLE;
    }
    if (set1_layout != VK_NULL_HANDLE) {
      procedures.destroy_descriptor_set_layout(device, set1_layout, nullptr);
      set1_layout = VK_NULL_HANDLE;
    }

    key_set0_layout = VK_NULL_HANDLE;
    key_push_range_count = 0u;
  }

  static bool SamePushRanges(
      const std::array<VkPushConstantRange, 4u>& a, std::uint32_t a_count,
      const std::array<VkPushConstantRange, 4u>& b, std::uint32_t b_count) {
    if (a_count != b_count) return false;
    for (std::uint32_t index = 0u; index < a_count; ++index) {
      if (a[index].stageFlags != b[index].stageFlags || a[index].offset != b[index].offset
          || a[index].size != b[index].size) {
        return false;
      }
    }
    return true;
  }

  bool EnsurePipelines(const SssrGameLayout& game) {
    if (game.set0_layout == VK_NULL_HANDLE || game.push_constant_range_count > 4u) {
      return Fail("the game's pipeline layout is not tracked");
    }
    if (pipeline_layout != VK_NULL_HANDLE) {
      // One game layout is supported; a different one is refused (the objects
      // may still be referenced by command buffers in flight).
      return key_set0_layout == game.set0_layout
                     && SamePushRanges(key_push_ranges, key_push_range_count,
                                       game.push_constant_ranges, game.push_constant_range_count)
                 ? true
                 : Fail("the game's SSR pipeline layout changed");
    }

    if (sampler == VK_NULL_HANDLE) {
      const VkSamplerCreateInfo sampler_info = {
          VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, nullptr, 0u, VK_FILTER_NEAREST, VK_FILTER_NEAREST,
          VK_SAMPLER_MIPMAP_MODE_NEAREST, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
          VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
          0.0f, VK_FALSE, 1.0f, VK_FALSE, VK_COMPARE_OP_ALWAYS, 0.0f, VK_LOD_CLAMP_NONE,
          VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK, VK_FALSE};
      if (procedures.create_sampler(device, &sampler_info, nullptr, &sampler) != VK_SUCCESS) {
        return Fail("vkCreateSampler failed");
      }
    }
    if (linear_sampler == VK_NULL_HANDLE) {
      // Bilinear history reads of the reflection denoiser (single-level images).
      const VkSamplerCreateInfo sampler_info = {
          VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, nullptr, 0u, VK_FILTER_LINEAR, VK_FILTER_LINEAR,
          VK_SAMPLER_MIPMAP_MODE_NEAREST, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
          VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
          0.0f, VK_FALSE, 1.0f, VK_FALSE, VK_COMPARE_OP_ALWAYS, 0.0f, 0.0f,
          VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK, VK_FALSE};
      if (procedures.create_sampler(device, &sampler_info, nullptr, &linear_sampler) != VK_SUCCESS) {
        return Fail("vkCreateSampler failed for the reflection denoiser");
      }
    }

    // 0-3: pyramid / trace / parameters; 4-8: reflection cache (this frame's
    // colour + position, last frame's colour + position, distance keys). The
    // cache lives in set 1 on purpose: binding a set 2 of our own on the
    // compute bind point replaced the game's set 2, which later compute passes
    // (skin subsurface scattering) still rely on - skin turned black or white.
    // 9-21: reflection denoiser (see detroit_sssr_denoise.comp.vk.glsl); the
    // trace writes 9-10 (the guide), the denoiser passes use all of them.
#ifdef DETROIT_RT_POC
    // + 22: the RT GI image (research builds, Dec 2); + 24: the RT glass image (Dec 8 2026; used only by detroit_rt_glass)
    // + 25: the game's fog volume for the glass pass (Dec 9 2026; used only by detroit_rt_glass_fog)
    // + 26: DGI's copy of the game's DFG LUT for the glass pass (Dec 9 2026)
    // + 27-29: the glass history (Dec 9 2026 evening; detroit_rt_glass_temporal): 27 where each glass pixel's glass
    //   point was on screen last frame (rg16f, pixels), 28 last frame's steadied change, 29 this frame's
    // + 30: the in-shader glass depth (Dec 12 2026; r32f, written by detroit_rt_glass)
    // + 31: the glass match check's object per pixel (Dec 12 2026; r32ui, written by detroit_rt_glass)
    constexpr std::size_t kSet1Bindings = 31u;
#else
    constexpr std::size_t kSet1Bindings = 22u;
#endif
    const std::array<VkDescriptorSetLayoutBinding, kSet1Bindings> bindings = {{
        {0u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {2u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {3u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {4u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {5u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {6u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {7u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {8u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {9u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {10u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {11u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {12u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {13u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {14u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {15u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {16u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {17u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {18u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {19u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {20u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {21u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
#ifdef DETROIT_RT_POC
        {22u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {24u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {25u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {26u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},  // DFG (Dec 9)
        {27u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},           // glass motion
        {28u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},  // glass history
        {29u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},           // glass steadied
        {30u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},           // in-shader depth
        {31u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},           // match: object
#endif
    }};
    const VkDescriptorSetLayoutCreateInfo set_layout_info = {
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0u,
        static_cast<std::uint32_t>(bindings.size()), bindings.data()};
    if (procedures.create_descriptor_set_layout(device, &set_layout_info, nullptr, &set1_layout)
        != VK_SUCCESS) {
      return Fail("vkCreateDescriptorSetLayout failed");
    }

    // Set 0 is the game's own layout handle (identically defined = compatible);
    // the push constant ranges mirror the game's so push constants stay valid.
    const std::array<VkDescriptorSetLayout, 2u> set_layouts = {game.set0_layout, set1_layout};
    const VkPipelineLayoutCreateInfo layout_info = {
        VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0u,
        static_cast<std::uint32_t>(set_layouts.size()), set_layouts.data(),
        game.push_constant_range_count,
        game.push_constant_range_count != 0u ? game.push_constant_ranges.data() : nullptr};
    if (procedures.create_pipeline_layout(device, &layout_info, nullptr, &pipeline_layout) != VK_SUCCESS) {
      DestroyPipelineObjects();
      return Fail("vkCreatePipelineLayout failed");
    }
    if (!CreatePipeline(kDepthFirstSpirv, &first_pipeline)
        || !CreatePipeline(kDepthReduceSpirv, &reduce_pipeline)
        || !CreatePipeline(kTraceSpirv, &trace_pipeline)
        || !CreatePipeline(kNormalCopySpirv, &normal_pipeline)
        || !CreatePipeline(kCacheClearSpirv, &cache_clear_pipeline)
        || !CreatePipeline(kCacheFillSpirv, &cache_fill_pipeline)
        || !CreatePipeline(kCacheReprojectSpirv, &cache_reproject_pipelines[0], 0)
        || !CreatePipeline(kCacheReprojectSpirv, &cache_reproject_pipelines[1], 1)
        || !CreatePipeline(kCacheReprojectSpirv, &cache_reproject_pipelines[2], 2)
        || !CreatePipeline(kCacheReprojectSpirv, &cache_reproject_pipelines[3], 3)
        || !CreatePipeline(kCacheSplatSpirv, &cache_splat_pipelines[0], 0)
        || !CreatePipeline(kCacheSplatSpirv, &cache_splat_pipelines[1], 1)
        || !CreatePipeline(kCacheSplatSpirv, &cache_splat_pipelines[2], 2)) {
      DestroyPipelineObjects();
      return false;
    }
    key_set0_layout = game.set0_layout;
    key_push_ranges = game.push_constant_ranges;
    key_push_range_count = game.push_constant_range_count;
    return true;
  }

  // Pipelines of the reflection denoiser, recorded at the game's SSR temporal
  // dispatch. Its set 0 layout is used as is (so the game's bound set 0, including
  // the dynamic b52 offset, stays valid); if it is the trace's layout, the trace's
  // pipeline layout is shared. One game layout is supported; a different one later
  // is refused (the objects may still be referenced by command buffers in flight).
  bool EnsureDenoisePipelines(const SssrGameLayout& game) {
    if (pipeline_layout == VK_NULL_HANDLE || set1_layout == VK_NULL_HANDLE
        || linear_sampler == VK_NULL_HANDLE) {
      return Fail("the SSSR passes are not set up yet");
    }
    if (game.set0_layout == VK_NULL_HANDLE || game.push_constant_range_count > 4u) {
      return Fail("the game's SSR temporal pipeline layout is not tracked");
    }
    if (denoise_layout != VK_NULL_HANDLE) {
      return denoise_key_set0 == game.set0_layout
                     && SamePushRanges(denoise_key_push_ranges, denoise_key_push_count,
                                       game.push_constant_ranges, game.push_constant_range_count)
                 ? true
                 : Fail("the game's SSR temporal pipeline layout changed");
    }
    if (denoise_pipelines_failed) return Fail(denoise_pipelines_error);
    VkPipelineLayout layout = VK_NULL_HANDLE;
    bool owned = false;
    if (game.set0_layout == key_set0_layout
        && SamePushRanges(key_push_ranges, key_push_range_count,
                          game.push_constant_ranges, game.push_constant_range_count)) {
      layout = pipeline_layout;
    } else {
      const std::array<VkDescriptorSetLayout, 2u> set_layouts = {game.set0_layout, set1_layout};
      const VkPipelineLayoutCreateInfo layout_info = {
          VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0u,
          static_cast<std::uint32_t>(set_layouts.size()), set_layouts.data(),
          game.push_constant_range_count,
          game.push_constant_range_count != 0u ? game.push_constant_ranges.data() : nullptr};
      if (procedures.create_pipeline_layout(device, &layout_info, nullptr, &layout) != VK_SUCCESS) {
        denoise_pipelines_failed = true;
        denoise_pipelines_error = "vkCreatePipelineLayout failed for the reflection denoiser";
        return Fail(denoise_pipelines_error);
      }
      owned = true;
    }
    std::array<VkPipeline, 3u> created = {};
    for (std::int32_t pass = 0; pass < 3; ++pass) {
      if (!CreatePipeline(kDenoiseSpirv, &created[static_cast<std::size_t>(pass)], pass, layout)) {
        for (auto pipeline : created) {
          if (pipeline != VK_NULL_HANDLE) procedures.destroy_pipeline(device, pipeline, nullptr);
        }
        if (owned) procedures.destroy_pipeline_layout(device, layout, nullptr);
        denoise_pipelines_failed = true;
        denoise_pipelines_error = "the reflection denoiser pipelines could not be created";
        return Fail(denoise_pipelines_error);
      }
    }
    denoise_pipelines = created;
    denoise_layout = layout;
    denoise_layout_owned = owned;
    denoise_key_set0 = game.set0_layout;
    denoise_key_push_ranges = game.push_constant_ranges;
    denoise_key_push_count = game.push_constant_range_count;
    return true;
  }

  // ---- Shared by the SSSR record and the RT reflection pass -------------------------
  // The game's SSR normal target, captured for the SSGI passes later in the frame. Failure here
  // only skips the capture (SSGI then keeps its depth-rebuilt normals). True = capture this record.
  bool PrepareNormalCapture(std::uint32_t normal_width, std::uint32_t normal_height) {
    const VkExtent2D normal_extent = {normal_width, normal_height};
    const bool blocked = normal_capture_failed
                         && normal_capture_failed_extent.width == normal_extent.width
                         && normal_capture_failed_extent.height == normal_extent.height;
    if (normal_width == 0u || normal_height == 0u || blocked) return false;
    if (!normal_capture.valid || normal_capture.extent.width != normal_extent.width
        || normal_capture.extent.height != normal_extent.height) {
      if (normal_capture.valid) {
        // SSGI may still read the old one in frames in flight: retire it.
        retired_normal_captures.push_back({normal_capture, record_counter});
        normal_capture = {};
        UnpublishNormals();
      }
      if (!CreateNormalCapture(normal_extent, &normal_capture)) {
        normal_capture_failed = true;  // last_error keeps the reason
        normal_capture_failed_extent = normal_extent;
      } else {
        normal_capture_failed = false;
      }
    }
    return normal_capture.valid;
  }

  void RecordNormalCapture(VkCommandBuffer command_buffer, std::uint32_t normal_width, std::uint32_t normal_height) {
    const auto& proc = procedures;
    // Discard the old contents; wait for last frame's SSGI reads (compute).
    const VkImageMemoryBarrier normal_acquire = {
        VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_READ_BIT,
        VK_ACCESS_SHADER_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
        VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, normal_capture.image,
        {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u}};
    proc.cmd_pipeline_barrier(
        command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0u, 0u, nullptr, 0u, nullptr, 1u, &normal_acquire);
    // Reads the game's normal target through the game's still-bound set 0.
    proc.cmd_bind_pipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, normal_pipeline);
    proc.cmd_bind_descriptor_sets(
        command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout, 1u, 1u,
        &normal_capture.set, 0u, nullptr);
    proc.cmd_dispatch(
        command_buffer, (normal_width + kGroupSize - 1u) / kGroupSize,
        (normal_height + kGroupSize - 1u) / kGroupSize, 1u);
    // Visibility for the SSGI reads comes from the compute write -> read memory barrier the
    // caller records next (it covers every compute write).
    sssr::g_normal_width.store(normal_width, std::memory_order_relaxed);
    sssr::g_normal_height.store(normal_height, std::memory_order_relaxed);
    sssr::g_normal_view.store(
        reinterpret_cast<std::uint64_t>(normal_capture.view), std::memory_order_relaxed);
    sssr::g_normal_tick_ms.store(
        static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
                                       std::chrono::steady_clock::now().time_since_epoch())
                                       .count()),
        std::memory_order_release);
  }

  // Reflection denoiser images: full size while the denoiser runs, else the 1x1 stand-in (also
  // after a failed creation at this size, until the size changes). False = not even the stand-in.
  bool PrepareDenoise(VkExtent2D base, bool wanted) {
    const bool blocked = denoise_failed && denoise_failed_extent.width == base.width
                         && denoise_failed_extent.height == base.height;
    const VkExtent2D extent = wanted && !blocked ? base : VkExtent2D{1u, 1u};
    if (!denoise.valid || denoise.extent.width != extent.width || denoise.extent.height != extent.height) {
      if (denoise.valid) {
        // Frames in flight may still use the old images: retire, don't destroy.
        retired_denoise.push_back({denoise, record_counter});
        denoise = {};
      }
      denoise_history_valid = false;
      if (!CreateDenoise(extent, &denoise)) {
        if (extent.width == 1u && extent.height == 1u) return false;  // last_error keeps the reason
        denoise_failed = true;
        denoise_failed_extent = extent;
        if (!CreateDenoise({1u, 1u}, &denoise)) return false;
      } else if (extent.width != 1u || extent.height != 1u) {
        denoise_failed = false;
      }
    }
    return true;
  }

#ifdef DETROIT_RT_POC
  // RT glass fog (Dec 9 2026): the game's fog volume of this frame (rt::GlassFogForFrame) into the trace set's binding
  // 25, before the set is bound in this command buffer (the slot is not in flight: ring of kRingSize records). Written
  // again when the view, sampler, layout or the destroy generation changes; without one, the glass pass runs without
  // fog (the plain variant never reads binding 25).
  void WriteGlassFog(Slot& slot) {
    slot.glass_fog_ready = false;
    VkImageView view = VK_NULL_HANDLE;
    VkSampler sampler = VK_NULL_HANDLE;
    VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
    std::uint64_t generation = 0u;
    namespace rt = renodx::games::detroitbecomehuman::dlss::rt_poc;
    if (slot.trace_set == VK_NULL_HANDLE || !rt::GlassFogForFrame(&view, &sampler, &layout, &generation)) return;
    if (view == VK_NULL_HANDLE || sampler == VK_NULL_HANDLE) return;
    if (view != slot.glass_fog_view || sampler != slot.glass_fog_sampler || layout != slot.glass_fog_layout
        || generation != slot.glass_fog_generation) {
      const VkDescriptorImageInfo image = {sampler, view, layout};
      const VkWriteDescriptorSet write = {
          VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, slot.trace_set, 25u, 0u,
          1u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &image, nullptr, nullptr};
      procedures.update_descriptor_sets(device, 1u, &write, 0u, nullptr);
      slot.glass_fog_view = view;
      slot.glass_fog_sampler = sampler;
      slot.glass_fog_layout = layout;
      slot.glass_fog_generation = generation;
    }
    slot.glass_fog_ready = true;
  }

  // RT glass DFG (Dec 9 2026): DGI's own copy of the game's DFG LUT (trace set binding 26), so the glass reads it whatever
  // game set is bound as set 4 (in The Hostage the glass draws' set and set 4 differ). Made and cleared to 0 once; the
  // game's LUT (rt::GlassDfgForFrame: the view this frame's glass draws use) is copied when a new view is seen (the LUT
  // is static; at most kDfgMaxCopies per session). Writes binding 26 of the slot's set (not in flight). False: no image
  // (the glass pass then does not run, as it reads binding 26).
  bool PrepareGlassDfg(Slot& slot, VkCommandBuffer command_buffer) {
    namespace rt = renodx::games::detroitbecomehuman::dlss::rt_poc;
    if (dfg_failed || procedures.cmd_clear_color_image == nullptr || linear_sampler == VK_NULL_HANDLE) return false;
    if (dfg_view == VK_NULL_HANDLE) {
      dfg_failed = true;  // until everything below worked
      const VkImageCreateInfo info = {
          VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, 0u, VK_IMAGE_TYPE_2D, VK_FORMAT_R16G16B16A16_SFLOAT,
          {kDfgSize, kDfgSize, 1u}, 1u, 1u, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL,
          VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
          VK_SHARING_MODE_EXCLUSIVE, 0u, nullptr, VK_IMAGE_LAYOUT_UNDEFINED};
      if (procedures.create_image(device, &info, nullptr, &dfg_image) != VK_SUCCESS) {
        dfg_image = VK_NULL_HANDLE;
        return false;
      }
      VkMemoryRequirements requirements = {};
      procedures.get_image_memory_requirements(device, dfg_image, &requirements);
      const std::uint32_t type = FindMemoryType(requirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
      const VkMemoryAllocateInfo allocate = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, requirements.size, type};
      bool ok = type != std::numeric_limits<std::uint32_t>::max()
                && procedures.allocate_memory(device, &allocate, nullptr, &dfg_memory) == VK_SUCCESS
                && procedures.bind_image_memory(device, dfg_image, dfg_memory, 0u) == VK_SUCCESS;
      if (ok) {
        const VkImageViewCreateInfo view_info = {
            VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0u, dfg_image, VK_IMAGE_VIEW_TYPE_2D,
            VK_FORMAT_R16G16B16A16_SFLOAT,
            {VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
             VK_COMPONENT_SWIZZLE_IDENTITY},
            {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u}};
        ok = procedures.create_image_view(device, &view_info, nullptr, &dfg_view) == VK_SUCCESS;
      }
      // The copy pass: b0 the game's LUT, b1 DGI's image.
      if (ok) {
        const std::array<VkDescriptorSetLayoutBinding, 2> bindings = {{
            {0u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }};
        const VkDescriptorSetLayoutCreateInfo layout_info = {
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0u, 2u, bindings.data()};
        ok = procedures.create_descriptor_set_layout(device, &layout_info, nullptr, &dfg_set_layout) == VK_SUCCESS;
      }
      // Dec 9 2026 (release skim): set 0 is the game's SSR set 0 layout with the game's push constant ranges (as
      // pipeline_layout), the copy set is set 1. Binding it then keeps the game's set 0 bound for the passes after
      // the copy (before: the copy set was bound as set 0 and the trace / glass / GI passes read it as the game's).
      const std::array<VkDescriptorSetLayout, 2u> dfg_layouts = {key_set0_layout, dfg_set_layout};
      if (ok) ok = key_set0_layout != VK_NULL_HANDLE;
      if (ok) {
        const VkPipelineLayoutCreateInfo pipeline_layout_info = {
            VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0u,
            static_cast<std::uint32_t>(dfg_layouts.size()), dfg_layouts.data(), key_push_range_count,
            key_push_range_count != 0u ? key_push_ranges.data() : nullptr};
        ok = procedures.create_pipeline_layout(device, &pipeline_layout_info, nullptr, &dfg_pipeline_layout)
             == VK_SUCCESS;
      }
      if (ok) {
        const std::array<VkDescriptorPoolSize, 2> sizes = {{
            {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kDfgMaxCopies},
            {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, kDfgMaxCopies},
        }};
        const VkDescriptorPoolCreateInfo pool_info = {
            VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0u, kDfgMaxCopies, 2u, sizes.data()};
        ok = procedures.create_descriptor_pool(device, &pool_info, nullptr, &dfg_pool) == VK_SUCCESS;
      }
      if (ok) ok = CreatePipeline(kRtDfgCopySpirv, &dfg_pipeline, -1, dfg_pipeline_layout);
      if (!ok) {
        rt::LogText("glass: DGI's copy of the game's DFG LUT could not be made (the glass keeps Karis' fit)");
        return false;  // (what was made is destroyed at teardown)
      }
      dfg_failed = false;
    }
    if (!dfg_cleared) {
      // UNDEFINED -> GENERAL, cleared to 0 ("not copied": the shader then uses Karis' fit).
      const VkImageMemoryBarrier to_general = {
          VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0u, VK_ACCESS_TRANSFER_WRITE_BIT,
          VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
          dfg_image, {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u}};
      procedures.cmd_pipeline_barrier(command_buffer, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                      0u, 0u, nullptr, 0u, nullptr, 1u, &to_general);
      const VkClearColorValue zero = {};
      const VkImageSubresourceRange range = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
      procedures.cmd_clear_color_image(command_buffer, dfg_image, VK_IMAGE_LAYOUT_GENERAL, &zero, 1u, &range);
      const VkImageMemoryBarrier cleared = {
          VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT,
          VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
          VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, dfg_image, {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u}};
      procedures.cmd_pipeline_barrier(command_buffer, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0u, 0u, nullptr, 0u, nullptr, 1u, &cleared);
      dfg_cleared = true;
    }
    // A new LUT view of this frame's glass draws: copy it (it is in use by this frame's draws, so alive now).
    VkImageView game_view = VK_NULL_HANDLE;
    VkSampler game_sampler = VK_NULL_HANDLE;
    VkImageLayout game_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (rt::GlassDfgForFrame(&game_view, &game_sampler, &game_layout) && game_view != dfg_copied_from
        && dfg_copies < kDfgMaxCopies) {
      VkDescriptorSet copy_set = VK_NULL_HANDLE;
      const VkDescriptorSetAllocateInfo allocate = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dfg_pool,
                                                    1u, &dfg_set_layout};
      if (procedures.allocate_descriptor_sets(device, &allocate, &copy_set) == VK_SUCCESS) {
        ++dfg_copies;
        const VkDescriptorImageInfo source = {game_sampler, game_view, game_layout};
        const VkDescriptorImageInfo target = {VK_NULL_HANDLE, dfg_view, VK_IMAGE_LAYOUT_GENERAL};
        const std::array<VkWriteDescriptorSet, 2> writes = {{
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, copy_set, 0u, 0u, 1u,
             VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &source, nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, copy_set, 1u, 0u, 1u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
             &target, nullptr, nullptr},
        }};
        procedures.update_descriptor_sets(device, 2u, writes.data(), 0u, nullptr);
        // Earlier glass passes read the image: their reads before this write.
        const VkImageMemoryBarrier before = {
            VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT,
            VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
            dfg_image, {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u}};
        procedures.cmd_pipeline_barrier(command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0u, 0u, nullptr, 0u, nullptr, 1u, &before);
        procedures.cmd_bind_pipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, dfg_pipeline);
        procedures.cmd_bind_descriptor_sets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, dfg_pipeline_layout, 1u, 1u,
                                            &copy_set, 0u, nullptr);
        procedures.cmd_dispatch(command_buffer, (kDfgSize + 7u) / 8u, (kDfgSize + 7u) / 8u, 1u);
        const VkImageMemoryBarrier after = {
            VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
            VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
            dfg_image, {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u}};
        procedures.cmd_pipeline_barrier(command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0u, 0u, nullptr, 0u, nullptr, 1u, &after);
        dfg_copied_from = game_view;
        rt::LogText(std::format("glass: copied the game's DFG LUT (view 0x{:X}) into DGI's own image ({} so far)",
                                reinterpret_cast<std::uintptr_t>(game_view), dfg_copies));
      }
    }
    if (slot.glass_dfg_written != dfg_view || slot.glass_dfg_set != slot.trace_set) {
      const VkDescriptorImageInfo image = {linear_sampler, dfg_view, VK_IMAGE_LAYOUT_GENERAL};
      const VkWriteDescriptorSet write = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, slot.trace_set, 26u, 0u, 1u,
                                          VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &image, nullptr, nullptr};
      procedures.update_descriptor_sets(device, 1u, &write, 0u, nullptr);
      slot.glass_dfg_written = dfg_view;
      slot.glass_dfg_set = slot.trace_set;
    }
    return true;
  }
#endif

