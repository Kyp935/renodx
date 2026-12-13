// Bottom-up inputs, flip images, DLSS frame generation inputs and frame ids.
// Part of fg_swapchain.cpp: included at its original place inside it (rebuild Phase 2, Dec 11 2026: the code
// was moved unchanged, in the same order; not a standalone header).

// ---- Bottom-up inputs ----------------------------------------------------------------------
// Detroit stores its render targets bottom-up (row 0 is the bottom of the view; only the
// final image is flipped for display). The upscaler never notices, as everything it reads
// and writes is flipped the same way, but frame generation matches depth and motion
// vectors against the top-down back buffer. So each prepared frame first runs a small
// compute pass (shaders/detroit_fg_flip.comp.vk.glsl) that copies the render area of both
// upside down into private images, and the vertical motion and jitter change sign.
// Everything here is created below ReShade, on first use, with g_generation_mutex held,
// and lives until the device goes (images are replaced when the render size changes).

constexpr std::uint64_t kRetireAfterFrames = 16u;  // prepared frames before an old copy is freed

struct FlipImage {
  VkImage image = VK_NULL_HANDLE;
  VkDeviceMemory memory = VK_NULL_HANDLE;
  VkImageView view = VK_NULL_HANDLE;
};

struct RetiredFlip {
  FlipImage depth;
  FlipImage motion;
  std::uint64_t free_after = 0u;  // frame id
};

struct Flip {
  bool init_attempted = false;
  bool available = false;
  PFN_vkCreateImage create_image = nullptr;
  PFN_vkDestroyImage destroy_image = nullptr;
  PFN_vkGetImageMemoryRequirements image_requirements = nullptr;
  PFN_vkAllocateMemory allocate_memory = nullptr;
  PFN_vkFreeMemory free_memory = nullptr;
  PFN_vkBindImageMemory bind_image_memory = nullptr;
  PFN_vkCreateImageView create_view = nullptr;
  PFN_vkDestroyImageView destroy_view = nullptr;
  PFN_vkCreateSampler create_sampler = nullptr;
  PFN_vkDestroySampler destroy_sampler = nullptr;
  PFN_vkCreateDescriptorSetLayout create_set_layout = nullptr;
  PFN_vkDestroyDescriptorSetLayout destroy_set_layout = nullptr;
  PFN_vkCreatePipelineLayout create_pipeline_layout = nullptr;
  PFN_vkDestroyPipelineLayout destroy_pipeline_layout = nullptr;
  PFN_vkCreateShaderModule create_shader = nullptr;
  PFN_vkDestroyShaderModule destroy_shader = nullptr;
  PFN_vkCreateComputePipelines create_pipelines = nullptr;
  PFN_vkDestroyPipeline destroy_pipeline = nullptr;
  PFN_vkCmdBindPipeline bind_pipeline = nullptr;
  PFN_vkCmdPushDescriptorSetKHR push_descriptors = nullptr;
  PFN_vkCmdPushConstants push_constants = nullptr;
  PFN_vkCmdDispatch dispatch = nullptr;
  PFN_vkDeviceWaitIdle wait_idle = nullptr;
  VkPhysicalDeviceMemoryProperties memory_properties = {};
  VkSampler sampler = VK_NULL_HANDLE;
  VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
  VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
  VkPipeline pipeline = VK_NULL_HANDLE;
  std::uint32_t width = 0u;
  std::uint32_t height = 0u;
  FlipImage depth;
  FlipImage motion;
  std::vector<RetiredFlip> retired;
  bool logged_layout = false;
};

Flip g_flip;  // guarded by g_generation_mutex

template <typename T>
bool LoadDeviceFunction(const char* name, T* out) {
  *out = reinterpret_cast<T>(g_amd_get_device_proc_addr(g_setup.device, name));
  return *out != nullptr;
}

void DestroyFlipImage(FlipImage* image) {
  auto& flip = g_flip;
  if (image->view != VK_NULL_HANDLE) flip.destroy_view(g_setup.device, image->view, nullptr);
  if (image->image != VK_NULL_HANDLE) flip.destroy_image(g_setup.device, image->image, nullptr);
  if (image->memory != VK_NULL_HANDLE) flip.free_memory(g_setup.device, image->memory, nullptr);
  *image = {};
}

bool CreateFlipImage(VkFormat format, std::uint32_t width, std::uint32_t height, FlipImage* out) {
  auto& flip = g_flip;
  const VkDevice device = g_setup.device;
  VkImageCreateInfo info = {};
  info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
  info.imageType = VK_IMAGE_TYPE_2D;
  info.format = format;
  info.extent = {width, height, 1u};
  info.mipLevels = 1u;
  info.arrayLayers = 1u;
  info.samples = VK_SAMPLE_COUNT_1_BIT;
  info.tiling = VK_IMAGE_TILING_OPTIMAL;
  info.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
  info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
  FlipImage image;
  if (flip.create_image(device, &info, nullptr, &image.image) != VK_SUCCESS) return false;
  VkMemoryRequirements requirements = {};
  flip.image_requirements(device, image.image, &requirements);
  std::uint32_t type = UINT32_MAX;
  for (std::uint32_t i = 0u; i < flip.memory_properties.memoryTypeCount; ++i) {
    if ((requirements.memoryTypeBits & (1u << i)) != 0u
        && (flip.memory_properties.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0u) {
      type = i;
      break;
    }
  }
  VkMemoryAllocateInfo allocate = {};
  allocate.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
  allocate.allocationSize = requirements.size;
  allocate.memoryTypeIndex = type;
  if (type == UINT32_MAX || flip.allocate_memory(device, &allocate, nullptr, &image.memory) != VK_SUCCESS
      || flip.bind_image_memory(device, image.image, image.memory, 0u) != VK_SUCCESS) {
    DestroyFlipImage(&image);
    return false;
  }
  VkImageViewCreateInfo view = {};
  view.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
  view.image = image.image;
  view.viewType = VK_IMAGE_VIEW_TYPE_2D;
  view.format = format;
  view.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
  if (flip.create_view(device, &view, nullptr, &image.view) != VK_SUCCESS) {
    DestroyFlipImage(&image);
    return false;
  }
  *out = image;
  return true;
}

// The pipeline and its layout, once. Caller holds g_generation_mutex.
bool InitFlipLocked() {
  auto& flip = g_flip;
  if (flip.init_attempted) return flip.available;
  flip.init_attempted = true;
  const VkDevice device = g_setup.device;
  bool loaded = g_amd_get_device_proc_addr != nullptr
                && LoadDeviceFunction("vkCreateImage", &flip.create_image)
                && LoadDeviceFunction("vkDestroyImage", &flip.destroy_image)
                && LoadDeviceFunction("vkGetImageMemoryRequirements", &flip.image_requirements)
                && LoadDeviceFunction("vkAllocateMemory", &flip.allocate_memory)
                && LoadDeviceFunction("vkFreeMemory", &flip.free_memory)
                && LoadDeviceFunction("vkBindImageMemory", &flip.bind_image_memory)
                && LoadDeviceFunction("vkCreateImageView", &flip.create_view)
                && LoadDeviceFunction("vkDestroyImageView", &flip.destroy_view)
                && LoadDeviceFunction("vkCreateSampler", &flip.create_sampler)
                && LoadDeviceFunction("vkDestroySampler", &flip.destroy_sampler)
                && LoadDeviceFunction("vkCreateDescriptorSetLayout", &flip.create_set_layout)
                && LoadDeviceFunction("vkDestroyDescriptorSetLayout", &flip.destroy_set_layout)
                && LoadDeviceFunction("vkCreatePipelineLayout", &flip.create_pipeline_layout)
                && LoadDeviceFunction("vkDestroyPipelineLayout", &flip.destroy_pipeline_layout)
                && LoadDeviceFunction("vkCreateShaderModule", &flip.create_shader)
                && LoadDeviceFunction("vkDestroyShaderModule", &flip.destroy_shader)
                && LoadDeviceFunction("vkCreateComputePipelines", &flip.create_pipelines)
                && LoadDeviceFunction("vkDestroyPipeline", &flip.destroy_pipeline)
                && LoadDeviceFunction("vkCmdBindPipeline", &flip.bind_pipeline)
                && LoadDeviceFunction("vkCmdPushDescriptorSetKHR", &flip.push_descriptors)
                && LoadDeviceFunction("vkCmdPushConstants", &flip.push_constants)
                && LoadDeviceFunction("vkCmdDispatch", &flip.dispatch)
                && LoadDeviceFunction("vkDeviceWaitIdle", &flip.wait_idle);
  const auto memory_properties =
      g_setup.get_instance_proc_addr != nullptr
          ? reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(
                g_setup.get_instance_proc_addr(g_setup.instance, "vkGetPhysicalDeviceMemoryProperties"))
          : nullptr;
  if (!loaded || memory_properties == nullptr) {
    LogEvent(reshade::log::level::error,
             "the Vulkan functions for flipping the game's depth and motion vectors are missing "
             "(push descriptors?); frame generation stays off.");
    return false;
  }
  memory_properties(g_setup.physical_device, &flip.memory_properties);

  VkSamplerCreateInfo sampler = {};
  sampler.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
  sampler.magFilter = VK_FILTER_NEAREST;
  sampler.minFilter = VK_FILTER_NEAREST;
  sampler.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
  sampler.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  sampler.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  sampler.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  sampler.maxLod = 0.f;
  if (flip.create_sampler(device, &sampler, nullptr, &flip.sampler) != VK_SUCCESS) return false;

  const std::array<VkSampler, 1u> immutable = {flip.sampler};
  const std::array<VkDescriptorSetLayoutBinding, 4u> bindings = {{
      {0u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, immutable.data()},
      {1u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, immutable.data()},
      {2u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
      {3u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
  }};
  VkDescriptorSetLayoutCreateInfo set_layout = {};
  set_layout.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  set_layout.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
  set_layout.bindingCount = static_cast<std::uint32_t>(bindings.size());
  set_layout.pBindings = bindings.data();
  if (flip.create_set_layout(device, &set_layout, nullptr, &flip.set_layout) != VK_SUCCESS) return false;

  const VkPushConstantRange range = {VK_SHADER_STAGE_COMPUTE_BIT, 0u, 2u * sizeof(std::int32_t)};
  VkPipelineLayoutCreateInfo pipeline_layout = {};
  pipeline_layout.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  pipeline_layout.setLayoutCount = 1u;
  pipeline_layout.pSetLayouts = &flip.set_layout;
  pipeline_layout.pushConstantRangeCount = 1u;
  pipeline_layout.pPushConstantRanges = &range;
  if (flip.create_pipeline_layout(device, &pipeline_layout, nullptr, &flip.pipeline_layout) != VK_SUCCESS) {
    return false;
  }

  const auto spirv = adapter_shaders::GetFrameGenerationFlipSpirv();
  VkShaderModuleCreateInfo module_info = {};
  module_info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
  module_info.codeSize = spirv.size_bytes();
  module_info.pCode = spirv.data();
  VkShaderModule module = VK_NULL_HANDLE;
  if (flip.create_shader(device, &module_info, nullptr, &module) != VK_SUCCESS) return false;
  VkComputePipelineCreateInfo pipeline = {};
  pipeline.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
  pipeline.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  pipeline.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  pipeline.stage.module = module;
  pipeline.stage.pName = "main";
  pipeline.layout = flip.pipeline_layout;
  const VkResult created = flip.create_pipelines(
      device, pipeline_disk_cache::Get(device, g_amd_get_device_proc_addr), 1u, &pipeline, nullptr, &flip.pipeline);
  if (created == VK_SUCCESS) pipeline_disk_cache::NoteCreated(spirv.data(), spirv.size_bytes());
  flip.destroy_shader(device, module, nullptr);
  if (created != VK_SUCCESS) return false;
  flip.available = true;
  return true;
}

// Images at the render size; an old pair is freed kRetireAfterFrames frames later.
bool EnsureFlipImagesLocked(std::uint32_t width, std::uint32_t height, std::uint64_t frame_id) {
  auto& flip = g_flip;
  for (auto it = flip.retired.begin(); it != flip.retired.end();) {
    // Dec 10 2026 review: AMD's frame ids start again at 1 when its context is rebuilt; a pair retired before that
    // would then wait thousands of frames. Ids that went backwards restart the wait from now.
    if (it->free_after > frame_id + kRetireAfterFrames) it->free_after = frame_id + kRetireAfterFrames;
    if (it->free_after > frame_id) {
      ++it;
      continue;
    }
    DestroyFlipImage(&it->depth);
    DestroyFlipImage(&it->motion);
    it = flip.retired.erase(it);
  }
  if (flip.width == width && flip.height == height && flip.depth.image != VK_NULL_HANDLE) return true;
  if (flip.depth.image != VK_NULL_HANDLE || flip.motion.image != VK_NULL_HANDLE) {
    flip.retired.push_back({flip.depth, flip.motion, frame_id + kRetireAfterFrames});
    flip.depth = {};
    flip.motion = {};
  }
  flip.width = 0u;
  flip.height = 0u;
  if (!CreateFlipImage(VK_FORMAT_R32_SFLOAT, width, height, &flip.depth)
      || !CreateFlipImage(VK_FORMAT_R16G16B16A16_SFLOAT, width, height, &flip.motion)) {
    DestroyFlipImage(&flip.depth);
    DestroyFlipImage(&flip.motion);
    LogEvent(reshade::log::level::error,
             std::format("could not create the {}x{} images for flipped depth and motion vectors.", width, height));
    return false;
  }
  flip.width = width;
  flip.height = height;
  LogInfo(std::format("depth and motion vectors are flipped top-down for frame generation ({}x{}).", width, height));
  return true;
}

bool IsSampledLayout(VkImageLayout layout) {
  return layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL || layout == VK_IMAGE_LAYOUT_GENERAL
         || layout == VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL
         || layout == VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL;
}

// Records the flip into the game's command buffer. Caller holds g_generation_mutex.
bool RecordFlipLocked(const FrameInputs& inputs, std::uint64_t frame_id) {
  auto& flip = g_flip;
  if (!InitFlipLocked()) return false;
  if (inputs.depth.view == VK_NULL_HANDLE || inputs.motion_vectors.view == VK_NULL_HANDLE
      || !IsSampledLayout(inputs.depth.layout) || !IsSampledLayout(inputs.motion_vectors.layout)) {
    if (!flip.logged_layout) {
      flip.logged_layout = true;
      LogEvent(reshade::log::level::warning,
               std::format("a frame was skipped: depth (layout {}) or motion vectors (layout {}) cannot be "
                           "read here.",
                           static_cast<std::int32_t>(inputs.depth.layout),
                           static_cast<std::int32_t>(inputs.motion_vectors.layout)));
    }
    return false;
  }
  if (!EnsureFlipImagesLocked(inputs.render_width, inputs.render_height, frame_id)) return false;

  const VkCommandBuffer command_buffer = inputs.command_buffer;
  const auto barrier = [](VkImage image, VkAccessFlags from_access, VkAccessFlags to_access,
                          VkImageLayout from, VkImageLayout to) {
    VkImageMemoryBarrier entry = {};
    entry.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    entry.srcAccessMask = from_access;
    entry.dstAccessMask = to_access;
    entry.oldLayout = from;
    entry.newLayout = to;
    entry.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    entry.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    entry.image = image;
    entry.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
    return entry;
  };
  // The previous contents are not needed; the previous frame's reads finish first.
  const std::array<VkImageMemoryBarrier, 2u> to_write = {
      barrier(flip.depth.image, 0u, VK_ACCESS_SHADER_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL),
      barrier(flip.motion.image, 0u, VK_ACCESS_SHADER_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL),
  };
  g_next_cmd_pipeline_barrier(
      command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0u, 0u,
      nullptr, 0u, nullptr, static_cast<std::uint32_t>(to_write.size()), to_write.data());

  flip.bind_pipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, flip.pipeline);
  const VkDescriptorImageInfo depth_in = {VK_NULL_HANDLE, inputs.depth.view, inputs.depth.layout};
  const VkDescriptorImageInfo motion_in = {VK_NULL_HANDLE, inputs.motion_vectors.view, inputs.motion_vectors.layout};
  const VkDescriptorImageInfo depth_out = {VK_NULL_HANDLE, flip.depth.view, VK_IMAGE_LAYOUT_GENERAL};
  const VkDescriptorImageInfo motion_out = {VK_NULL_HANDLE, flip.motion.view, VK_IMAGE_LAYOUT_GENERAL};
  const auto write = [](std::uint32_t binding, VkDescriptorType type, const VkDescriptorImageInfo* info) {
    VkWriteDescriptorSet entry = {};
    entry.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    entry.dstBinding = binding;
    entry.descriptorCount = 1u;
    entry.descriptorType = type;
    entry.pImageInfo = info;
    return entry;
  };
  const std::array<VkWriteDescriptorSet, 4u> writes = {
      write(0u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &depth_in),
      write(1u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &motion_in),
      write(2u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &depth_out),
      write(3u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &motion_out),
  };
  flip.push_descriptors(
      command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, flip.pipeline_layout, 0u,
      static_cast<std::uint32_t>(writes.size()), writes.data());
  const std::array<std::int32_t, 2u> size = {
      static_cast<std::int32_t>(inputs.render_width), static_cast<std::int32_t>(inputs.render_height)};
  flip.push_constants(
      command_buffer, flip.pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u,
      static_cast<std::uint32_t>(sizeof(size)), size.data());
  flip.dispatch(command_buffer, (inputs.render_width + 7u) / 8u, (inputs.render_height + 7u) / 8u, 1u);

  const std::array<VkImageMemoryBarrier, 2u> to_read = {
      barrier(flip.depth.image, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
              VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
      barrier(flip.motion.image, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
              VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
  };
  g_next_cmd_pipeline_barrier(
      command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0u, 0u,
      nullptr, 0u, nullptr, static_cast<std::uint32_t>(to_read.size()), to_read.data());
  return true;
}

// The flipped copies as AMD reads them (top-down, in SHADER_READ_ONLY_OPTIMAL).
FrameImage FlippedImage(const FlipImage& image, VkFormat format) {
  FrameImage result;
  result.image = image.image;
  result.view = image.view;
  result.format = format;
  result.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
  result.range = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
  result.width = g_flip.width;
  result.height = g_flip.height;
  return result;
}

// At device destruction. Caller holds g_generation_mutex.
void DestroyFlipLocked() {
  auto& flip = g_flip;
  if (!flip.init_attempted) return;
  const VkDevice device = g_setup.device;
  // No wait here (Dec 9 2026 release skim): the only caller, OnDeviceDestroyed, waited per queue just before.
  if (flip.destroy_image != nullptr) {
    for (auto& retired : flip.retired) {
      DestroyFlipImage(&retired.depth);
      DestroyFlipImage(&retired.motion);
    }
    DestroyFlipImage(&flip.depth);
    DestroyFlipImage(&flip.motion);
  }
  if (flip.pipeline != VK_NULL_HANDLE) flip.destroy_pipeline(device, flip.pipeline, nullptr);
  if (flip.pipeline_layout != VK_NULL_HANDLE) flip.destroy_pipeline_layout(device, flip.pipeline_layout, nullptr);
  if (flip.set_layout != VK_NULL_HANDLE) flip.destroy_set_layout(device, flip.set_layout, nullptr);
  if (flip.sampler != VK_NULL_HANDLE) flip.destroy_sampler(device, flip.sampler, nullptr);
  g_flip = Flip{};
}

// ---- NVIDIA DLSS frame generation: per-frame inputs and frame ids ---------------------------
// With NVIDIA DLSS (step 4), every upscaled frame gets a frame id, Streamline's constants and
// the flipped depth and motion vector copies as tags (RecordFrameForStreamline, on the
// recording thread). At each present through Streamline, the newest of those frames whose
// command buffer the game has submitted is the one shown (as AMD's frames are picked); a
// present without one gets an id of its own. PC Latency markers carry these ids, so the
// present markers, the constants and the tags agree. Ids only go up.
struct StreamlineFrames {
  // Under g_pending_mutex:
  std::uint64_t next_id = 1u;
  std::uint64_t presented_id = 0u;
  bool reset_next = true;  // the next frame starts over (first frame, new swapchain, skipped frames)
  std::uint64_t last_reset_id = 0u;  // the newest frame whose constants started over
  std::uint32_t render_width = 0u;   // of the newest recorded frame
  std::uint32_t render_height = 0u;
  // Under g_generation_mutex (the recording thread):
  LARGE_INTEGER frequency = {};
  LARGE_INTEGER last_record = {};
  bool have_last_record = false;
  // The present thread's 10 s window:
  std::chrono::steady_clock::time_point window_start = {};
  bool window_started = false;
  std::uint32_t presents = 0u;
  std::uint32_t fresh = 0u;
  std::uint32_t stale = 0u;
  std::uint32_t ahead = 0u;
  std::uint32_t several = 0u;
  std::uint32_t late = 0u;
  std::uint32_t unsubmitted_presents = 0u;
};
StreamlineFrames g_sl_frames;
std::atomic<std::uint32_t> g_sl_recorded_window{0u};
std::atomic<std::uint32_t> g_sl_input_failures_window{0u};
std::atomic<bool> g_sl_record_order{false};  // no submits seen: recorded frames count as submitted
// The frame Reflex started after the last present (its SimulationStart), and whether the
// game's first submit for it (SimulationEnd, RenderSubmitStart) is still to come.
std::atomic<std::uint64_t> g_sl_simulation_id{0u};
std::atomic<bool> g_sl_frame_started{false};

bool StreamlineInputsReady() {
  return g_device_ready.load(std::memory_order_acquire) && g_setup.streamline
         && g_sl_swapchain_count.load(std::memory_order_acquire) != 0u && fg_streamline::InputsActive();
}

// A swapchain was made through Streamline: Reflex on, generation off, and the next frame
// starts over.
void OnStreamlineSwapchainCreated(const fg_streamline::SwapchainInfo& info) {
  fg_streamline::OnSwapchainCreated(info);
  const std::lock_guard lock(g_pending_mutex);
  g_sl_frames.reset_next = true;
}

// One upscaled frame for Streamline: the flipped copies (as for AMD), then its constants
// and tags. Called from RecordFrame on the recording thread.
void RecordFrameForStreamline(const FrameInputs& inputs) {
  auto& frames = g_sl_frames;
  std::uint64_t id = 0u;
  // The frame that may switch generation on starts over (see fg_streamline).
  bool reset = inputs.reset || fg_streamline::WantsResetForNextFrame();
  fg_streamline::TagImage depth;
  fg_streamline::TagImage motion;
  {
    const std::lock_guard lock(g_generation_mutex);
    if (g_next_cmd_pipeline_barrier == nullptr) return;
    LARGE_INTEGER now = {};
    if (frames.frequency.QuadPart == 0) (void)QueryPerformanceFrequency(&frames.frequency);
    if (frames.frequency.QuadPart != 0 && QueryPerformanceCounter(&now) != FALSE) {
      if (frames.have_last_record) {
        const double gap_ms = static_cast<double>(now.QuadPart - frames.last_record.QuadPart) * 1000.0
                              / static_cast<double>(frames.frequency.QuadPart);
        if (gap_ms > 200.0) reset = true;  // a long gap starts over, as for AMD
      }
      frames.last_record = now;
      frames.have_last_record = true;
    }
    {
      const std::lock_guard pending_lock(g_pending_mutex);
      id = frames.next_id++;
      if (frames.reset_next) {
        reset = true;
        frames.reset_next = false;
      }
      if (reset) frames.last_reset_id = id;
      // The HUD-less copy built later in this frame takes this id (as AMD's frame number).
      g_last_prepared_frame.store(id, std::memory_order_release);
      frames.render_width = inputs.render_width;
      frames.render_height = inputs.render_height;
    }
    if (!RecordFlipLocked(inputs, id)) return;
    const auto tag = [](const FlipImage& image, VkFormat format) {
      fg_streamline::TagImage result;
      result.image = image.image;
      result.view = image.view;
      result.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
      result.width = g_flip.width;
      result.height = g_flip.height;
      result.format = format;
      result.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
      result.flags = 0u;
      return result;
    };
    depth = tag(g_flip.depth, VK_FORMAT_R32_SFLOAT);
    motion = tag(g_flip.motion, VK_FORMAT_R16G16B16A16_SFLOAT);
  }

  // The copies are top-down: vertical motion and jitter change sign (as for AMD), and
  // Streamline wants the motion vectors scaled to -1..1.
  fg_streamline::FrameCamera camera;
  camera.jitter_x = inputs.jitter_x;
  camera.jitter_y = -inputs.jitter_y;
  camera.motion_vector_scale_x = inputs.motion_vector_scale_x / static_cast<float>(inputs.render_width);
  camera.motion_vector_scale_y = -inputs.motion_vector_scale_y / static_cast<float>(inputs.render_height);
  camera.camera_near = inputs.camera_near;
  camera.camera_far = inputs.camera_far;
  camera.fov_vertical = inputs.fov_vertical;
  camera.aspect = static_cast<float>(inputs.render_width) / static_cast<float>(inputs.render_height);
  camera.tan_half_fov_x = inputs.tan_half_fov_x;
  camera.tan_half_fov_y = inputs.tan_half_fov_y;
  camera.depth_c = inputs.depth_c;
  camera.reset = reset;
  camera.motion_vectors_jittered = inputs.motion_vectors_jittered;
  // The game's matrices (step 4d): Streamline gets the camera's real motion between frames.
  camera.matrices = inputs.camera;
  if (!fg_streamline::SetFrameInputs(id, camera, depth, motion, inputs.command_buffer)) {
    g_sl_input_failures_window.fetch_add(1u, std::memory_order_relaxed);
    return;
  }
  g_sl_recorded_window.fetch_add(1u, std::memory_order_relaxed);
  const std::lock_guard pending_lock(g_pending_mutex);
  g_pending[g_pending_next] = {inputs.command_buffer, id, false};
  g_pending_next = (g_pending_next + 1u) % g_pending.size();
}

// At a present through Streamline: the frame it shows. The newest frame whose command
// buffer was submitted, else (menus, loading) a new id of its own.
struct StreamlinePick {
  std::uint64_t id = 0u;
  bool fresh = false;        // a rendered frame with inputs
  bool reset = false;        // its constants started over
  std::uint32_t render_width = 0u;
  std::uint32_t render_height = 0u;
};

StreamlinePick PickStreamlineFrame() {
  auto& frames = g_sl_frames;
  std::uint64_t chosen = 0u;
  std::uint32_t ready = 0u;
  std::uint32_t late = 0u;
  bool waiting = false;
  bool fresh = false;
  StreamlinePick pick;
  const bool record_order = g_sl_record_order.load(std::memory_order_acquire);
  {
    const std::lock_guard lock(g_pending_mutex);
    for (auto& frame : g_pending) {
      if (frame.id == 0u) continue;
      if (frame.id <= frames.presented_id) {  // too late: a newer one is already on screen
        ++late;
        frame = {};
        continue;
      }
      if (frame.submitted || record_order) {
        ++ready;
        chosen = std::max(chosen, frame.id);
      }
    }
    for (auto& frame : g_pending) {
      if (frame.id == 0u) continue;
      if (frame.id > chosen) {
        if (!frame.submitted && !record_order) waiting = true;
        continue;
      }
      frame = {};  // shown now, or older than what is shown (skipped)
    }
    fresh = chosen != 0u;
    if (!fresh) chosen = frames.next_id++;
    if (ready > 1u) frames.reset_next = true;  // frames were skipped
    frames.presented_id = chosen;
    pick.id = chosen;
    pick.fresh = fresh;
    pick.reset = fresh && chosen == frames.last_reset_id;
    pick.render_width = frames.render_width;
    pick.render_height = frames.render_height;
  }
  ++frames.presents;
  if (fresh) {
    ++frames.fresh;
    frames.unsubmitted_presents = 0u;
  } else {
    ++frames.stale;
    if (waiting) ++frames.unsubmitted_presents;
  }
  if (waiting) ++frames.ahead;
  if (ready > 1u) ++frames.several;
  frames.late += late;
  if (!record_order && !g_submit_seen.load(std::memory_order_acquire) && frames.unsubmitted_presents >= 30u) {
    g_sl_record_order.store(true, std::memory_order_release);
    LogEvent(reshade::log::level::warning,
             "NVIDIA DLSS: no command buffer with a recorded frame was seen at submit; recorded frames now count as "
             "submitted.");
  }
  return pick;
}

// The next frame's id (Reflex's sleep and SimulationStart).
std::uint64_t PeekStreamlineNextId() {
  const std::lock_guard lock(g_pending_mutex);
  return g_sl_frames.next_id;
}

// The present thread's 10 s summary of the frames shown.
void LogStreamlineFrames() {
  auto& frames = g_sl_frames;
  const auto now = std::chrono::steady_clock::now();
  if (!frames.window_started) {
    frames.window_started = true;
    frames.window_start = now;
    return;
  }
  const double seconds = std::chrono::duration<double>(now - frames.window_start).count();
  if (seconds < 10.0) return;
  LogInfo(std::format(
      "NVIDIA DLSS: last {:.1f} s: {} presents through Streamline, {} with a new frame, {} without one; next frame "
      "already recorded at {} presents, several new frames at {}, {} late frame(s) dropped; {} frames given inputs, "
      "{} input failure(s).",
      seconds,
      frames.presents,
      frames.fresh,
      frames.stale,
      frames.ahead,
      frames.several,
      frames.late,
      g_sl_recorded_window.exchange(0u, std::memory_order_relaxed),
      g_sl_input_failures_window.exchange(0u, std::memory_order_relaxed)));
  LogHudLessSummary(seconds, "DLSS-G");
  frames.window_start = now;
  frames.presents = 0u;
  frames.fresh = 0u;
  frames.stale = 0u;
  frames.ahead = 0u;
  frames.several = 0u;
  frames.late = 0u;
}

