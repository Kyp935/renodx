// xegtao_runtime.cpp part: Impl: per-frame-slot resources, Vulkan procedures, helpers. Included at its original place in xegtao_runtime.cpp (rebuild Phase 4, Dec 13
// 2026: moved unchanged, in the same order; not a standalone header).
  // ---- Per-frame-slot resources --------------------------------------------
  struct Slot {
    Image depth;
    std::array<VkImageView, kDepthMips> depth_level_views = {};
    Image ao;
    Image edges;
    Image packed;  // CORTAO packed depth + normal chain (only when has_cortao)
    std::array<VkImageView, kPackedMips> packed_level_views = {};
    bool has_cortao = false;
    bool ao_transfer = false;  // `ao` may be copied (made while the AO Temporal Filter is on)
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkDescriptorSet set = VK_NULL_HANDLE;
    VkBuffer params = VK_NULL_HANDLE;
    VkDeviceMemory params_memory = VK_NULL_HANDLE;
    void* params_mapped = nullptr;
    VkExtent2D depth_extent = {0u, 0u};
    VkExtent2D ao_extent = {0u, 0u};
    bool valid = false;
    // GPU timing: 0/1 trace begin/end, 2/3 resolve begin/end.
    VkQueryPool query_pool = VK_NULL_HANDLE;
    bool trace_timed = false;
    bool resolve_timed = false;
  };
  std::array<Slot, kRingSize> slots = {};
  struct RetiredSlot {
    Slot slot;
    std::uint64_t retired_at = 0u;
  };
  std::vector<RetiredSlot> retired;
  std::uint64_t record_counter = 0u;

  // The trace a resolve may consume: same command buffer, same AO size.
  struct PendingTrace {
    VkCommandBuffer command_buffer = VK_NULL_HANDLE;
    std::size_t slot_index = 0u;
    VkExtent2D ao_extent = {0u, 0u};
    bool valid = false;
  };
  PendingTrace pending;

  template <typename Procedure>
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
           && LoadDeviceProcedure(&procedures.cmd_pipeline_barrier, "vkCmdPipelineBarrier")
           && (LoadDeviceProcedure(&procedures.cmd_copy_image, "vkCmdCopyImage") || true);
  }

  // Optional GPU timing: missing procedures or no timestamp support just leave it off.
  void LoadTimingProcedures() {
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

  std::uint32_t FindMemoryType(std::uint32_t type_bits, VkMemoryPropertyFlags required) const {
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

  bool SupportsFormat(VkFormat format) const {
    VkFormatProperties properties = {};
    procedures.get_physical_device_format_properties(physical_device, format, &properties);
    constexpr VkFormatFeatureFlags kRequired =
        VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT;
    return (properties.optimalTilingFeatures & kRequired) == kRequired;
  }

