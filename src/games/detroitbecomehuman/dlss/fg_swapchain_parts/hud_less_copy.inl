// The HUD-less copy.
// Part of fg_swapchain.cpp: included at its original place inside it (rebuild Phase 2, Dec 11 2026: the code
// was moved unchanged, in the same order; not a standalone header).

// ---- HUD-less copy -------------------------------------------------------------------------
// AMD interpolates whatever it is given, the UI included, so subtitles, button prompts and
// menus smear in generated frames. Given HUDLessColor (the frame without the UI, in the back
// buffer's format and encoding), AMD interpolates that instead and puts the real frame's
// pixels back wherever the two differ (ffx_frameinterpolation_inpainting.h).
//
// How Detroit ends a frame: the core add-on's scene pass (a compute pass, which reports
// itself through OnHdrPass) tone-maps the scene into a shared RGBA16F image the size of the
// screen; Scaleform then draws the UI into that image in one or more render passes; one
// final render pass (with or without CAS) encodes it to PQ into the back buffer. So:
//   1. Right before the first render pass that draws over that image after the scene pass
//      (the UI), the image is copied (shaders/detroit_fg_hudless_snapshot.comp.vk.glsl).
//   2. Right after the render pass that writes the back buffer, the back buffer is copied
//      into one of two private images, and each pixel where the shared image changed while
//      the UI was drawn gets the scene from step 1 instead, encoded like the final pass
//      (shaders/detroit_fg_hudless_patch.comp.vk.glsl). Every other pixel is the screen
//      image bit for bit, which AMD reads as "no UI here".
// Both steps are recorded into the game's command buffer, below ReShade. The copies are
// double-buffered by frame number; a present whose frame did not get both steps gives AMD
// no copy (as before). The views, framebuffers and render passes needed to recognise these
// passes are tracked here; this layer only exists with FrameGeneration on.

constexpr VkFormat kSharedHdrFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
constexpr std::size_t kHudSlots = 2u;     // HUD-less copies, by frame number
constexpr std::size_t kStatsSlots = 8u;   // settings and statistics, by frame number
constexpr VkDeviceSize kStatsSlotSize = 512u;
constexpr std::size_t kStatsSlotWords = static_cast<std::size_t>(kStatsSlotSize / sizeof(std::uint32_t));
constexpr std::size_t kStatsWords = 96u;  // used words per slot (see the patch shader)
constexpr std::size_t kProbeWords = 72u;  // 9 probe pixels x 8 words, from word 24
constexpr std::uint64_t kStatsEvery = 4u;  // frames with statistics (the rest skip them)
constexpr std::uint64_t kStatsDelay = 4u;  // frames before a slot is read back
constexpr std::uint64_t kOrientationCheckEvery = 30u;  // copies built between checks
constexpr std::uint32_t kMinCheckedPixels = 2000u;
constexpr std::uint32_t kMaxHudLines = 24u;
constexpr VkImageSubresourceRange kHudColorRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};

std::atomic<std::uint32_t> g_hud_lines{0u};

// The copy is made while frame generation runs: AMD's, or NVIDIA's with its inputs going to
// Streamline.
bool HudReady() {
  return g_generation_ready.load(std::memory_order_acquire) || (g_setup.streamline && StreamlineInputsReady());
}

void LogHud(reshade::log::level level, std::string_view message) {
  const std::uint32_t line = g_hud_lines.fetch_add(1u, std::memory_order_relaxed);
  if (line < kMaxHudLines) Log(level, std::string("HUD-less copy: ") + std::string(message));
  if (line + 1u == kMaxHudLines) {
    LogInfo("HUD-less copy: further messages are not logged (the 10 s summaries continue).");
  }
}

std::uint64_t HandleBits(VkImage image) {
  return static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(image));
}

bool IsReadableLayout(VkImageLayout layout) {
  return layout == VK_IMAGE_LAYOUT_GENERAL || layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
}

// -- The game's views, framebuffers and render passes (below ReShade) --

struct TrackedView {
  VkImage image = VK_NULL_HANDLE;
  VkFormat format = VK_FORMAT_UNDEFINED;
  VkImageSubresourceRange range = {};
  VkImageViewType type = VK_IMAGE_VIEW_TYPE_2D;  // the shaders read plain 2D views only
};

struct TrackedFramebuffer {
  std::uint32_t width = 0u;
  std::uint32_t height = 0u;
  std::vector<VkImageView> views;
};

struct TrackedAttachment {
  VkFormat format = VK_FORMAT_UNDEFINED;
  VkAttachmentLoadOp load = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
  VkImageLayout initial = VK_IMAGE_LAYOUT_UNDEFINED;
  VkImageLayout final_layout = VK_IMAGE_LAYOUT_UNDEFINED;
  bool color = false;
};

struct BackBufferImage {
  VkSwapchainKHR swapchain = VK_NULL_HANDLE;
  VkImage image = VK_NULL_HANDLE;
  VkImageUsageFlags view_usage = 0u;  // Proxy::view_usage
};

std::shared_mutex g_track_mutex;  // never held while taking g_hud_mutex
std::unordered_map<VkImageView, TrackedView> g_tracked_views;  // RGBA16F and back buffer views
std::unordered_map<VkFramebuffer, TrackedFramebuffer> g_tracked_framebuffers;  // with such a view
std::unordered_map<VkRenderPass, std::vector<TrackedAttachment>> g_tracked_render_passes;
std::vector<BackBufferImage> g_back_buffers;  // AMD's stand-in images the game draws into
VkFormat g_back_buffer_format = VK_FORMAT_UNDEFINED;
VkExtent2D g_back_buffer_extent = {};

bool IsBackBufferLocked(VkImage image) {
  for (const auto& entry : g_back_buffers) {
    if (entry.image == image) return true;
  }
  return false;
}

VkImageUsageFlags BackBufferViewUsageLocked(VkImage image) {
  for (const auto& entry : g_back_buffers) {
    if (entry.image == image) return entry.view_usage;
  }
  return 0u;
}

void RememberBackBuffers(const Proxy& proxy, const VkImage* images, std::uint32_t count) {
  if (images == nullptr || count == 0u) return;
  const std::unique_lock lock(g_track_mutex);
  for (std::uint32_t i = 0u; i < count; ++i) {
    if (images[i] != VK_NULL_HANDLE && !IsBackBufferLocked(images[i])) {
      g_back_buffers.push_back({proxy.handle, images[i], proxy.view_usage});
    }
  }
  g_back_buffer_format = proxy.format;
  g_back_buffer_extent = proxy.extent;
}

// NVIDIA DLSS: the game draws straight into the images of the swapchain made through
// Streamline (the driver's own), so those are the back buffers here.
void RememberStreamlineBackBuffers(
    VkSwapchainKHR swapchain, const VkImage* images, std::uint32_t count, VkFormat format, VkExtent2D extent) {
  if (images == nullptr || count == 0u) return;
  const std::unique_lock lock(g_track_mutex);
  for (std::uint32_t i = 0u; i < count; ++i) {
    if (images[i] != VK_NULL_HANDLE && !IsBackBufferLocked(images[i])) {
      g_back_buffers.push_back({swapchain, images[i], 0u});  // views stay as the game asks
    }
  }
  g_back_buffer_format = format;
  g_back_buffer_extent = extent;
}

void ForgetBackBuffers(VkSwapchainKHR swapchain) {
  const std::unique_lock lock(g_track_mutex);
  std::erase_if(g_back_buffers, [swapchain](const BackBufferImage& entry) { return entry.swapchain == swapchain; });
}

void TrackView(VkImageView view, const VkImageViewCreateInfo& info) {
  const std::unique_lock lock(g_track_mutex);
  if (info.format == kSharedHdrFormat || IsBackBufferLocked(info.image)) {
    g_tracked_views[view] = {info.image, info.format, info.subresourceRange, info.viewType};
  } else {
    g_tracked_views.erase(view);  // a reused handle
  }
}

void TrackFramebuffer(VkFramebuffer framebuffer, const VkFramebufferCreateInfo& info) {
  const std::unique_lock lock(g_track_mutex);
  g_tracked_framebuffers.erase(framebuffer);
  if ((info.flags & VK_FRAMEBUFFER_CREATE_IMAGELESS_BIT) != 0u || info.pAttachments == nullptr) return;
  bool tracked = false;
  for (std::uint32_t i = 0u; i < info.attachmentCount; ++i) {
    tracked = tracked || g_tracked_views.contains(info.pAttachments[i]);
  }
  if (!tracked) return;
  g_tracked_framebuffers[framebuffer] = {
      info.width, info.height, std::vector<VkImageView>(info.pAttachments, info.pAttachments + info.attachmentCount)};
}

void TrackRenderPass(VkRenderPass render_pass, const VkRenderPassCreateInfo& info) {
  std::vector<TrackedAttachment> attachments(info.pAttachments != nullptr ? info.attachmentCount : 0u);
  for (std::size_t i = 0u; i < attachments.size(); ++i) {
    const auto& description = info.pAttachments[i];
    attachments[i] = {description.format, description.loadOp, description.initialLayout, description.finalLayout, false};
  }
  for (std::uint32_t s = 0u; s < info.subpassCount && info.pSubpasses != nullptr; ++s) {
    const auto& subpass = info.pSubpasses[s];
    for (std::uint32_t c = 0u; c < subpass.colorAttachmentCount && subpass.pColorAttachments != nullptr; ++c) {
      const std::uint32_t index = subpass.pColorAttachments[c].attachment;
      if (index < attachments.size()) attachments[index].color = true;
    }
  }
  const std::unique_lock lock(g_track_mutex);
  g_tracked_render_passes[render_pass] = std::move(attachments);
}

// -- The copies --

struct HudImage {
  VkImage image = VK_NULL_HANDLE;
  VkDeviceMemory memory = VK_NULL_HANDLE;
  VkImageView view = VK_NULL_HANDLE;  // the view the shaders use (R32_UINT for the copies)
  VkImageView tag_view = VK_NULL_HANDLE;  // NVIDIA: a sampled view in the back buffer's format
  VkImageCreateFlags flags = 0u;
  VkImageUsageFlags usage = 0u;
};

struct RetiredHudImage {
  HudImage image;
  std::uint64_t free_after = 0u;  // HudLess::sequence
};

enum class HudPassKind { kSharedImage, kBackBuffer };

struct HudActivePass {
  HudPassKind kind = HudPassKind::kSharedImage;
  VkImage image = VK_NULL_HANDLE;
  VkImageSubresourceRange range = {};
  VkImageLayout final_layout = VK_IMAGE_LAYOUT_UNDEFINED;
};

// Counts over one 10 s log summary.
struct HudWindow {
  std::uint32_t built = 0u;           // copies built
  std::uint32_t sent = 0u;            // presents that gave AMD a copy
  std::uint32_t missing = 0u;         // presents with a new frame but no copy for it
  std::uint32_t no_ui_pass = 0u;      // scene passes without a UI pass after them
  std::uint32_t no_final_pass = 0u;   // scene copies without the final pass after them
  std::uint32_t layout_unknown = 0u;  // final pass in another command buffer, or layout unknown
  std::uint32_t not_restored = 0u;    // the game's compute bindings could not be put back
  std::uint32_t new_scene_image = 0u; // the UI pass drew into a different image than before
};

// What the patch shader reported for one frame.
struct HudStats {
  bool valid = false;
  std::uint64_t frame = 0u;
  bool flip = true;
  std::uint64_t pixels = 0u;
  std::uint32_t ui_pixels = 0u;
  std::uint32_t sampled = 0u;
  std::uint32_t matched = 0u;
  std::uint32_t other_sampled = 0u;
  std::uint32_t other_matched = 0u;
  std::uint32_t grey = 0u;
  std::uint32_t gamma_sum = 0u;  // x 1000
  std::uint32_t coarse = 0u;        // within 25% (the same picture)
  std::uint32_t other_coarse = 0u;
  bool swap_red_blue = false;
  bool eight_bit = false;  // SDR: an 8-bit sRGB back buffer (else 10-bit PQ)
  std::array<std::uint32_t, kProbeWords> probes = {};
};

// Back buffer formats the HUD-less copy handles: HDR10 (10-bit PQ) and SDR (8-bit sRGB).
bool IsHudLessFormat(VkFormat format) {
  return format == VK_FORMAT_A2B10G10R10_UNORM_PACK32 || format == VK_FORMAT_A2R10G10B10_UNORM_PACK32
         || format == VK_FORMAT_B8G8R8A8_UNORM || format == VK_FORMAT_R8G8B8A8_UNORM;
}

bool IsEightBitFormat(VkFormat format) {
  return format == VK_FORMAT_B8G8R8A8_UNORM || format == VK_FORMAT_R8G8B8A8_UNORM;
}

// Red and blue are swapped against the shader's packing (red in the lowest bits).
bool SwapsRedBlue(VkFormat format) {
  return format == VK_FORMAT_A2R10G10B10_UNORM_PACK32 || format == VK_FORMAT_B8G8R8A8_UNORM;
}

struct HudLess {
  bool init_attempted = false;
  bool available = false;
  bool disabled = false;  // the copy did not match the screen image: AMD gets none
  PFN_vkCreateImage create_image = nullptr;
  PFN_vkDestroyImage destroy_image = nullptr;
  PFN_vkGetImageMemoryRequirements image_requirements = nullptr;
  PFN_vkAllocateMemory allocate_memory = nullptr;
  PFN_vkFreeMemory free_memory = nullptr;
  PFN_vkBindImageMemory bind_image_memory = nullptr;
  PFN_vkCreateImageView create_view = nullptr;
  PFN_vkDestroyImageView destroy_view = nullptr;
  PFN_vkCreateBuffer create_buffer = nullptr;
  PFN_vkDestroyBuffer destroy_buffer = nullptr;
  PFN_vkGetBufferMemoryRequirements buffer_requirements = nullptr;
  PFN_vkBindBufferMemory bind_buffer_memory = nullptr;
  PFN_vkMapMemory map_memory = nullptr;
  PFN_vkUnmapMemory unmap_memory = nullptr;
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
  PFN_vkCmdDispatch dispatch = nullptr;
  PFN_vkCmdCopyImage copy_image = nullptr;
  PFN_vkCmdUpdateBuffer update_buffer = nullptr;
  PFN_vkCmdCopyBuffer copy_buffer = nullptr;
  PFN_vkCmdBindDescriptorSets bind_descriptor_sets = nullptr;
  PFN_vkGetPhysicalDeviceFormatProperties format_properties = nullptr;
  VkPhysicalDeviceMemoryProperties memory_properties = {};
  VkSampler sampler = VK_NULL_HANDLE;
  VkDescriptorSetLayout snapshot_set_layout = VK_NULL_HANDLE;
  VkDescriptorSetLayout patch_set_layout = VK_NULL_HANDLE;
  VkPipelineLayout snapshot_layout = VK_NULL_HANDLE;
  VkPipelineLayout patch_layout = VK_NULL_HANDLE;
  VkPipeline snapshot_pipeline = VK_NULL_HANDLE;
  VkPipeline patch_pipeline = VK_NULL_HANDLE;
  VkBuffer frame_buffer = VK_NULL_HANDLE;  // video memory: what the patch shader reads and counts
  VkDeviceMemory frame_memory = VK_NULL_HANDLE;
  VkBuffer stats_buffer = VK_NULL_HANDLE;  // host memory: frame_buffer copied back for the log
  VkDeviceMemory stats_memory = VK_NULL_HANDLE;
  std::uint32_t* stats = nullptr;  // mapped: kStatsSlots slots of kStatsSlotSize bytes

  std::uint32_t width = 0u;
  std::uint32_t height = 0u;
  VkFormat format = VK_FORMAT_UNDEFINED;   // the back buffer's
  HudImage snapshot;                       // the scene before the UI (RGBA16F)
  std::array<HudImage, kHudSlots> copies;  // the HUD-less copies AMD reads
  std::array<std::uint64_t, kHudSlots> copy_frames = {};
  std::vector<RetiredHudImage> retired;
  std::uint64_t sequence = 0u;  // scene copies recorded

  // The frame being recorded.
  bool armed = false;                        // the scene pass was recorded; the UI comes next
  VkCommandBuffer armed_command_buffer = VK_NULL_HANDLE;
  std::uint64_t snapshot_frame = 0u;         // the scene was copied for this prepared frame
  VkImage scene_image = VK_NULL_HANDLE;      // the shared RGBA16F image (seen at the UI pass)
  VkImageView scene_view = VK_NULL_HANDLE;   // the game's view of it
  VkImageSubresourceRange scene_range = {};
  VkCommandBuffer layout_command_buffer = VK_NULL_HANDLE;  // scene_layout holds in this one
  VkImageLayout scene_layout = VK_IMAGE_LAYOUT_UNDEFINED;
  std::uint64_t last_built = 0u;
  std::unordered_map<VkCommandBuffer, HudActivePass> active;  // open render passes followed

  HudLessEncoding encoding;
  bool flip = true;  // Detroit's images are bottom-up; checked against the screen image
  std::uint64_t builds = 0u;
  HudWindow window;
  bool logged_ui_pass = false;
  bool logged_final_pass = false;
  bool logged_first_build = false;
  bool logged_first_check = false;
  bool logged_size = false;
  bool logged_layout = false;
  bool logged_not_restored = false;
  bool logged_format = false;
  std::uint32_t probe_logs = 0u;  // summaries that listed the probe pixels
  std::uint32_t failed_checks = 0u;  // checks in a row where the copy was not the screen's picture
  // The render passes of one frame in 256 (first 3 frames only), for the log.
  std::uint64_t record_frame = 0u;
  std::vector<std::string> frame_passes;
  std::vector<VkImage> seen_images;
  std::uint32_t pass_logs = 0u;
};

std::mutex g_hud_mutex;  // g_hud: taken alone, or inside g_generation_mutex
HudLess g_hud;
std::atomic<std::uint64_t> g_hud_scene_image{0u};    // g_hud.scene_image, for the barrier hook
std::atomic<std::uint32_t> g_hud_active_passes{0u};  // g_hud.active.size()

void DestroyHudImage(HudImage* image) {
  auto& hud = g_hud;
  const VkDevice device = g_setup.device;
  if (image->view != VK_NULL_HANDLE && hud.destroy_view != nullptr) hud.destroy_view(device, image->view, nullptr);
  if (image->tag_view != VK_NULL_HANDLE && hud.destroy_view != nullptr) {
    hud.destroy_view(device, image->tag_view, nullptr);
  }
  if (image->image != VK_NULL_HANDLE && hud.destroy_image != nullptr) hud.destroy_image(device, image->image, nullptr);
  if (image->memory != VK_NULL_HANDLE && hud.free_memory != nullptr) hud.free_memory(device, image->memory, nullptr);
  *image = {};
}

std::uint32_t FindHudMemoryType(std::uint32_t bits, VkMemoryPropertyFlags flags) {
  const auto& properties = g_hud.memory_properties;
  for (std::uint32_t i = 0u; i < properties.memoryTypeCount; ++i) {
    if ((bits & (1u << i)) != 0u && (properties.memoryTypes[i].propertyFlags & flags) == flags) return i;
  }
  return UINT32_MAX;
}

bool CreateHudImage(
    VkFormat format, VkFormat view_format, VkImageCreateFlags flags, VkImageUsageFlags usage,
    std::uint32_t width, std::uint32_t height, HudImage* out) {
  auto& hud = g_hud;
  const VkDevice device = g_setup.device;
  VkImageCreateInfo info = {};
  info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
  info.flags = flags;
  info.imageType = VK_IMAGE_TYPE_2D;
  info.format = format;
  info.extent = {width, height, 1u};
  info.mipLevels = 1u;
  info.arrayLayers = 1u;
  info.samples = VK_SAMPLE_COUNT_1_BIT;
  info.tiling = VK_IMAGE_TILING_OPTIMAL;
  info.usage = usage;
  info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
  HudImage image;
  if (hud.create_image(device, &info, nullptr, &image.image) != VK_SUCCESS) return false;
  VkMemoryRequirements requirements = {};
  hud.image_requirements(device, image.image, &requirements);
  VkMemoryAllocateInfo allocate = {};
  allocate.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
  allocate.allocationSize = requirements.size;
  allocate.memoryTypeIndex = FindHudMemoryType(requirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
  if (allocate.memoryTypeIndex == UINT32_MAX
      || hud.allocate_memory(device, &allocate, nullptr, &image.memory) != VK_SUCCESS
      || hud.bind_image_memory(device, image.image, image.memory, 0u) != VK_SUCCESS) {
    DestroyHudImage(&image);
    return false;
  }
  VkImageViewCreateInfo view = {};
  view.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
  view.image = image.image;
  view.viewType = VK_IMAGE_VIEW_TYPE_2D;
  view.format = view_format;
  view.subresourceRange = kHudColorRange;
  if (hud.create_view(device, &view, nullptr, &image.view) != VK_SUCCESS) {
    DestroyHudImage(&image);
    return false;
  }
  image.flags = flags;
  image.usage = usage;
  *out = image;
  return true;
}

bool CreateHudLayouts(
    std::span<const VkDescriptorSetLayoutBinding> bindings,
    VkDescriptorSetLayout* set_layout,
    VkPipelineLayout* pipeline_layout) {
  auto& hud = g_hud;
  VkDescriptorSetLayoutCreateInfo set_info = {};
  set_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  set_info.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
  set_info.bindingCount = static_cast<std::uint32_t>(bindings.size());
  set_info.pBindings = bindings.data();
  if (hud.create_set_layout(g_setup.device, &set_info, nullptr, set_layout) != VK_SUCCESS) return false;
  // No push constants, so the game's push constant state is not disturbed.
  VkPipelineLayoutCreateInfo layout_info = {};
  layout_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  layout_info.setLayoutCount = 1u;
  layout_info.pSetLayouts = set_layout;
  return hud.create_pipeline_layout(g_setup.device, &layout_info, nullptr, pipeline_layout) == VK_SUCCESS;
}

bool CreateHudPipeline(std::span<const std::uint32_t> spirv, VkPipelineLayout layout, VkPipeline* out) {
  auto& hud = g_hud;
  const VkDevice device = g_setup.device;
  VkShaderModuleCreateInfo module_info = {};
  module_info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
  module_info.codeSize = spirv.size_bytes();
  module_info.pCode = spirv.data();
  VkShaderModule module = VK_NULL_HANDLE;
  if (hud.create_shader(device, &module_info, nullptr, &module) != VK_SUCCESS) return false;
  VkComputePipelineCreateInfo pipeline = {};
  pipeline.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
  pipeline.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  pipeline.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  pipeline.stage.module = module;
  pipeline.stage.pName = "main";
  pipeline.layout = layout;
  const VkResult created = hud.create_pipelines(
      device, pipeline_disk_cache::Get(device, g_amd_get_device_proc_addr), 1u, &pipeline, nullptr, out);
  if (created == VK_SUCCESS) pipeline_disk_cache::NoteCreated(spirv.data(), spirv.size_bytes());
  hud.destroy_shader(device, module, nullptr);
  return created == VK_SUCCESS;
}

// Functions, pipelines and the settings buffer, once. Caller holds g_hud_mutex.
bool InitHudLocked() {
  auto& hud = g_hud;
  if (hud.init_attempted) return hud.available;
  hud.init_attempted = true;
  const VkDevice device = g_setup.device;
  const bool loaded = g_amd_get_device_proc_addr != nullptr && g_next_cmd_pipeline_barrier != nullptr
                      && LoadDeviceFunction("vkCreateImage", &hud.create_image)
                      && LoadDeviceFunction("vkDestroyImage", &hud.destroy_image)
                      && LoadDeviceFunction("vkGetImageMemoryRequirements", &hud.image_requirements)
                      && LoadDeviceFunction("vkAllocateMemory", &hud.allocate_memory)
                      && LoadDeviceFunction("vkFreeMemory", &hud.free_memory)
                      && LoadDeviceFunction("vkBindImageMemory", &hud.bind_image_memory)
                      && LoadDeviceFunction("vkCreateImageView", &hud.create_view)
                      && LoadDeviceFunction("vkDestroyImageView", &hud.destroy_view)
                      && LoadDeviceFunction("vkCreateBuffer", &hud.create_buffer)
                      && LoadDeviceFunction("vkDestroyBuffer", &hud.destroy_buffer)
                      && LoadDeviceFunction("vkGetBufferMemoryRequirements", &hud.buffer_requirements)
                      && LoadDeviceFunction("vkBindBufferMemory", &hud.bind_buffer_memory)
                      && LoadDeviceFunction("vkMapMemory", &hud.map_memory)
                      && LoadDeviceFunction("vkUnmapMemory", &hud.unmap_memory)
                      && LoadDeviceFunction("vkCreateSampler", &hud.create_sampler)
                      && LoadDeviceFunction("vkDestroySampler", &hud.destroy_sampler)
                      && LoadDeviceFunction("vkCreateDescriptorSetLayout", &hud.create_set_layout)
                      && LoadDeviceFunction("vkDestroyDescriptorSetLayout", &hud.destroy_set_layout)
                      && LoadDeviceFunction("vkCreatePipelineLayout", &hud.create_pipeline_layout)
                      && LoadDeviceFunction("vkDestroyPipelineLayout", &hud.destroy_pipeline_layout)
                      && LoadDeviceFunction("vkCreateShaderModule", &hud.create_shader)
                      && LoadDeviceFunction("vkDestroyShaderModule", &hud.destroy_shader)
                      && LoadDeviceFunction("vkCreateComputePipelines", &hud.create_pipelines)
                      && LoadDeviceFunction("vkDestroyPipeline", &hud.destroy_pipeline)
                      && LoadDeviceFunction("vkCmdBindPipeline", &hud.bind_pipeline)
                      && LoadDeviceFunction("vkCmdPushDescriptorSetKHR", &hud.push_descriptors)
                      && LoadDeviceFunction("vkCmdDispatch", &hud.dispatch)
                      && LoadDeviceFunction("vkCmdCopyImage", &hud.copy_image)
                      && LoadDeviceFunction("vkCmdUpdateBuffer", &hud.update_buffer)
                      && LoadDeviceFunction("vkCmdCopyBuffer", &hud.copy_buffer)
                      && LoadDeviceFunction("vkCmdBindDescriptorSets", &hud.bind_descriptor_sets);
  const auto memory_properties =
      g_setup.get_instance_proc_addr != nullptr
          ? reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(
                g_setup.get_instance_proc_addr(g_setup.instance, "vkGetPhysicalDeviceMemoryProperties"))
          : nullptr;
  hud.format_properties =
      g_setup.get_instance_proc_addr != nullptr
          ? reinterpret_cast<PFN_vkGetPhysicalDeviceFormatProperties>(
                g_setup.get_instance_proc_addr(g_setup.instance, "vkGetPhysicalDeviceFormatProperties"))
          : nullptr;
  if (!loaded || memory_properties == nullptr || hud.format_properties == nullptr) {
    LogHud(reshade::log::level::warning,
           "Vulkan functions are missing; frame generation gets no HUD-less copy (the UI may smear).");
    return false;
  }
  memory_properties(g_setup.physical_device, &hud.memory_properties);

  VkSamplerCreateInfo sampler = {};
  sampler.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
  sampler.magFilter = VK_FILTER_NEAREST;
  sampler.minFilter = VK_FILTER_NEAREST;
  sampler.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
  sampler.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  sampler.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  sampler.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  sampler.maxLod = 0.f;
  bool ready = hud.create_sampler(device, &sampler, nullptr, &hud.sampler) == VK_SUCCESS;
  const std::array<VkSampler, 1u> samplers = {hud.sampler};  // immutable, nearest
  const std::array<VkDescriptorSetLayoutBinding, 2u> snapshot_bindings = {{
      {0u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, samplers.data()},
      {1u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
  }};
  const std::array<VkDescriptorSetLayoutBinding, 4u> patch_bindings = {{
      {0u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, samplers.data()},
      {1u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, samplers.data()},
      {2u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
      {3u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
  }};
  ready = ready && CreateHudLayouts(snapshot_bindings, &hud.snapshot_set_layout, &hud.snapshot_layout)
          && CreateHudLayouts(patch_bindings, &hud.patch_set_layout, &hud.patch_layout)
          && CreateHudPipeline(
              adapter_shaders::GetFrameGenerationHudLessSnapshotSpirv(), hud.snapshot_layout, &hud.snapshot_pipeline)
          && CreateHudPipeline(
              adapter_shaders::GetFrameGenerationHudLessPatchSpirv(), hud.patch_layout, &hud.patch_pipeline);
  if (!ready) {
    LogHud(reshade::log::level::warning,
           "could not create its compute passes; frame generation gets no HUD-less copy (the UI may smear).");
    return false;
  }

  // Settings and statistics: written into the command buffer (vkCmdUpdateBuffer) into video
  // memory, where the patch shader reads and counts, then copied to host memory for the log.
  const auto create_buffer = [&](VkBufferUsageFlags usage, VkMemoryPropertyFlags memory_flags, VkBuffer* out,
                                 VkDeviceMemory* memory) {
    VkBufferCreateInfo buffer = {};
    buffer.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    buffer.size = kStatsSlots * kStatsSlotSize;
    buffer.usage = usage;
    buffer.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (hud.create_buffer(device, &buffer, nullptr, out) != VK_SUCCESS) return false;
    VkMemoryRequirements requirements = {};
    hud.buffer_requirements(device, *out, &requirements);
    VkMemoryAllocateInfo allocate = {};
    allocate.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    allocate.allocationSize = requirements.size;
    allocate.memoryTypeIndex = FindHudMemoryType(requirements.memoryTypeBits, memory_flags);
    return allocate.memoryTypeIndex != UINT32_MAX
           && hud.allocate_memory(device, &allocate, nullptr, memory) == VK_SUCCESS
           && hud.bind_buffer_memory(device, *out, *memory, 0u) == VK_SUCCESS;
  };
  void* mapped = nullptr;
  ready = create_buffer(
              VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
              VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &hud.frame_buffer, &hud.frame_memory)
          && create_buffer(
              VK_BUFFER_USAGE_TRANSFER_DST_BIT,
              VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
              &hud.stats_buffer, &hud.stats_memory)
          && hud.map_memory(device, hud.stats_memory, 0u, VK_WHOLE_SIZE, 0u, &mapped) == VK_SUCCESS
          && mapped != nullptr;
  if (!ready) {
    LogHud(reshade::log::level::warning,
           "could not create its settings buffer; frame generation gets no HUD-less copy (the UI may smear).");
    return false;
  }
  hud.stats = static_cast<std::uint32_t*>(mapped);
  std::memset(hud.stats, 0, static_cast<std::size_t>(kStatsSlots * kStatsSlotSize));
  hud.available = true;
  return true;
}

void RetireHudImage(HudImage* image, std::uint64_t free_after) {
  if (image->image == VK_NULL_HANDLE) return;
  g_hud.retired.push_back({*image, free_after});
  *image = {};
}

// The scene copy and the two HUD-less copies at the screen's size. Images replaced after a
// size change are freed kRetireAfterFrames scene copies later. Caller holds g_hud_mutex.
bool EnsureHudImagesLocked(std::uint32_t width, std::uint32_t height, VkFormat format) {
  auto& hud = g_hud;
  for (auto it = hud.retired.begin(); it != hud.retired.end();) {
    if (it->free_after > hud.sequence) {
      ++it;
      continue;
    }
    DestroyHudImage(&it->image);
    it = hud.retired.erase(it);
  }
  if (hud.width == width && hud.height == height && hud.format == format && hud.snapshot.image != VK_NULL_HANDLE) {
    return true;
  }
  RetireHudImage(&hud.snapshot, hud.sequence + kRetireAfterFrames);
  for (auto& copy : hud.copies) RetireHudImage(&copy, hud.sequence + kRetireAfterFrames);
  hud.copy_frames = {};
  hud.width = 0u;
  hud.height = 0u;
  hud.format = VK_FORMAT_UNDEFINED;

  // The copies are written through a 32-bit integer view (any GPU can store to that).
  VkFormatProperties properties = {};
  hud.format_properties(g_setup.physical_device, format, &properties);
  VkImageCreateFlags copy_flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
  if ((properties.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) == 0u) {
    copy_flags |= VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
  }
  bool created = CreateHudImage(
      kSharedHdrFormat, kSharedHdrFormat, 0u, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
      width, height, &hud.snapshot);
  for (auto& copy : hud.copies) {
    created = created
              && CreateHudImage(
                  format, VK_FORMAT_R32_UINT, copy_flags,
                  VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT
                      | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                  width, height, &copy);
  }
  if (!created) {
    DestroyHudImage(&hud.snapshot);
    for (auto& copy : hud.copies) DestroyHudImage(&copy);
    LogHud(reshade::log::level::error,
           std::format("could not create its {}x{} images; frame generation gets no HUD-less copy.", width, height));
    return false;
  }
  // NVIDIA DLSS: Streamline reads the copies through a view in their own format.
  if (g_setup.streamline) {
    for (auto& copy : hud.copies) {
      VkImageViewUsageCreateInfo usage = {};
      usage.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO;
      usage.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
      VkImageViewCreateInfo view = {};
      view.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
      view.pNext = &usage;
      view.image = copy.image;
      view.viewType = VK_IMAGE_VIEW_TYPE_2D;
      view.format = format;
      view.subresourceRange = kHudColorRange;
      if (hud.create_view(g_setup.device, &view, nullptr, &copy.tag_view) != VK_SUCCESS) {
        copy.tag_view = VK_NULL_HANDLE;
        LogHud(reshade::log::level::warning,
               std::format("could not create a format {} view of a copy; DLSS-G gets no HUD-less image.",
                           static_cast<std::uint32_t>(format)));
      }
    }
  }
  hud.width = width;
  hud.height = height;
  hud.format = format;
  LogHud(reshade::log::level::info,
         std::format(
             "images ready: {}x{}, a scene copy and {} HUD-less copies in format {} (about {} MB of video memory).",
             width,
             height,
             kHudSlots,
             static_cast<std::uint32_t>(format),
             (static_cast<std::uint64_t>(width) * height * (8u + 4u * kHudSlots)) >> 20u));
  return true;
}

VkImageMemoryBarrier HudImageBarrier(
    VkImage image, const VkImageSubresourceRange& range, VkAccessFlags from_access, VkAccessFlags to_access,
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
  entry.subresourceRange = range;
  return entry;
}

// One barrier between everything before and everything after (two of these per frame).
void HudBarrier(
    VkCommandBuffer command_buffer, VkAccessFlags memory_from, VkAccessFlags memory_to,
    const VkImageMemoryBarrier* images, std::uint32_t image_count,
    VkPipelineStageFlags extra_destination = 0u) {
  VkMemoryBarrier memory = {};
  memory.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  memory.srcAccessMask = memory_from;
  memory.dstAccessMask = memory_to;
  g_next_cmd_pipeline_barrier(
      command_buffer, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | extra_destination,
      0u, 1u, &memory, 0u, nullptr, image_count, images);
}

// Our compute pass replaced the game's compute bindings; the layer above ReShade replays
// the game's binding calls for this command buffer. Caller holds g_hud_mutex.
void ReplayGameBindingsLocked(VkCommandBuffer command_buffer) {
  auto& hud = g_hud;
  if (g_setup.replay_compute_bindings != nullptr && hud.bind_descriptor_sets != nullptr
      && g_setup.replay_compute_bindings(hud.bind_descriptor_sets, command_buffer)) {
    return;
  }
  ++hud.window.not_restored;
  if (!hud.logged_not_restored) {
    hud.logged_not_restored = true;
    LogHud(reshade::log::level::info,
           "the game's compute bindings were not known for a command buffer, so they were not put back "
           "after the copy (only matters if the game runs compute work after its UI).");
  }
}

// Step 1, right before the UI's first render pass: copies the scene. Caller holds g_hud_mutex.
void RecordSnapshotLocked(
    VkCommandBuffer command_buffer, VkImage image, VkImageView view, const VkImageSubresourceRange& range,
    VkImageLayout layout, std::uint64_t frame) {
  auto& hud = g_hud;
  const bool readable = IsReadableLayout(layout);
  const VkImageLayout read_layout = readable ? layout : VK_IMAGE_LAYOUT_GENERAL;
  Checkpoint(command_buffer, Mark::kHudSnapshotStart, frame);
  std::array<VkImageMemoryBarrier, 2u> before = {
      HudImageBarrier(hud.snapshot.image, kHudColorRange, 0u, VK_ACCESS_SHADER_WRITE_BIT,
                      VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL)};
  std::uint32_t count = 1u;
  if (!readable) {
    before[count++] = HudImageBarrier(image, range, VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, layout,
                                      VK_IMAGE_LAYOUT_GENERAL);
  }
  HudBarrier(command_buffer, VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, before.data(), count);

  hud.bind_pipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, hud.snapshot_pipeline);
  const VkDescriptorImageInfo scene = {VK_NULL_HANDLE, view, read_layout};
  const VkDescriptorImageInfo snapshot = {VK_NULL_HANDLE, hud.snapshot.view, VK_IMAGE_LAYOUT_GENERAL};
  std::array<VkWriteDescriptorSet, 2u> writes = {};
  for (auto& write : writes) {
    write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write.descriptorCount = 1u;
  }
  writes[0].dstBinding = 0u;
  writes[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
  writes[0].pImageInfo = &scene;
  writes[1].dstBinding = 1u;
  writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
  writes[1].pImageInfo = &snapshot;
  hud.push_descriptors(
      command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, hud.snapshot_layout, 0u,
      static_cast<std::uint32_t>(writes.size()), writes.data());
  hud.dispatch(command_buffer, (hud.width + 7u) / 8u, (hud.height + 7u) / 8u, 1u);

  // The copy is read at step 2; the UI pass must not write the image before it is read.
  std::array<VkImageMemoryBarrier, 1u> after = {};
  count = 0u;
  if (!readable) {
    after[count++] = HudImageBarrier(image, range, 0u, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
                                     VK_IMAGE_LAYOUT_GENERAL, layout);
  }
  HudBarrier(command_buffer, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT, after.data(), count);
  ReplayGameBindingsLocked(command_buffer);
  Checkpoint(command_buffer, Mark::kHudSnapshotDone, frame);
}

std::array<std::uint32_t, kStatsWords> MakeHudSettingsLocked(std::uint64_t frame) {
  const auto& hud = g_hud;
  std::array<std::uint32_t, kStatsWords> words = {};
  words[0] = static_cast<std::uint32_t>(frame);
  words[1] = hud.flip ? 1u : 0u;
  words[2] = SwapsRedBlue(hud.format) ? 1u : 0u;
  words[3] = hud.encoding.limiter ? 1u : 0u;
  words[4] = std::bit_cast<std::uint32_t>(std::max(hud.encoding.peak_display, 0.f));
  words[5] = hud.encoding.to_bt2020 ? 1u : 0u;
  words[6] = std::bit_cast<std::uint32_t>(1.f);  // 1 / gamma: the game's neutral gamma
  words[7] = hud.width;
  words[8] = hud.height;
  words[16] = frame % kStatsEvery == 0u ? 1u : 0u;  // collect statistics; 9-15 start at 0
  words[19] = IsEightBitFormat(hud.format) ? 1u : 0u;  // SDR: 8-bit sRGB instead of 10-bit PQ
  return words;
}

// The newest frame at or before `frame` that collected statistics.
std::uint64_t HudStatsFrame(std::uint64_t frame) {
  return frame - frame % kStatsEvery;
}

HudStats ReadHudStatsLocked(std::uint64_t frame) {
  HudStats stats;
  const auto& hud = g_hud;
  if (hud.stats == nullptr || frame == 0u) return stats;
  const volatile std::uint32_t* words = hud.stats + (frame % kStatsSlots) * kStatsSlotWords;
  if (words[0] != static_cast<std::uint32_t>(frame)) return stats;
  stats.valid = true;
  stats.frame = frame;
  stats.flip = words[1] != 0u;
  stats.pixels = static_cast<std::uint64_t>(words[7]) * words[8];
  stats.ui_pixels = words[9];
  stats.sampled = words[10];
  stats.matched = words[11];
  stats.other_sampled = words[12];
  stats.other_matched = words[13];
  stats.grey = words[14];
  stats.gamma_sum = words[15];
  stats.coarse = words[17];
  stats.other_coarse = words[18];
  stats.swap_red_blue = words[2] != 0u;
  stats.eight_bit = words[19] != 0u;
  for (std::size_t i = 0u; i < kProbeWords; ++i) stats.probes[i] = words[24u + i];
  return stats;
}

double Share(std::uint32_t part, std::uint32_t whole) {
  return whole != 0u ? 100.0 * part / whole : 0.0;
}

std::string DescribeHudStats(const HudStats& stats) {
  std::string text = std::format(
      "frame {}: UI on {:.1f}% of the screen; scene pixels encoded like the screen image within 1% / 25%: "
      "{:.1f}% / {:.1f}% with rows {}, {:.1f}% / {:.1f}% the other way ({} pixels sampled)",
      stats.frame,
      stats.pixels != 0u ? 100.0 * stats.ui_pixels / static_cast<double>(stats.pixels) : 0.0,
      Share(stats.matched, stats.sampled),
      Share(stats.coarse, stats.sampled),
      stats.flip ? "flipped" : "as stored",
      Share(stats.other_matched, stats.other_sampled),
      Share(stats.other_coarse, stats.other_sampled),
      stats.sampled);
  if (stats.grey >= 100u) {
    text += std::format(
        "; the game's gamma looks like {:.3f} ({} grey pixels; 1.000 assumed)",
        stats.gamma_sum / 1000.0 / stats.grey,
        stats.grey);
  }
  return text;
}

double PqCodeToNits(std::uint32_t code) {
  const double p = std::pow(static_cast<double>(code) / 1023.0, 1.0 / 78.84375);
  const double denominator = 18.8515625 - 18.6875 * p;
  if (denominator <= 0.0) return 10000.0;
  return 10000.0 * std::pow(std::max(p - 0.8359375, 0.0) / denominator, 1.0 / 0.1593017578125);
}

// A packed screen pixel: nits for 10-bit PQ, the 8-bit codes for SDR.
std::string DescribeNits(std::uint32_t packed, bool swap_red_blue, bool eight_bit) {
  if (eight_bit) {
    std::uint32_t red = packed & 255u;
    const std::uint32_t green = (packed >> 8u) & 255u;
    std::uint32_t blue = (packed >> 16u) & 255u;
    if (swap_red_blue) std::swap(red, blue);
    return std::format("{},{},{}", red, green, blue);
  }
  std::uint32_t red = packed & 1023u;
  const std::uint32_t green = (packed >> 10u) & 1023u;
  std::uint32_t blue = (packed >> 20u) & 1023u;
  if (swap_red_blue) std::swap(red, blue);
  return std::format("{:.1f},{:.1f},{:.1f}", PqCodeToNits(red), PqCodeToNits(green), PqCodeToNits(blue));
}

// The 9 probe pixels (a 3 x 3 grid): the shared image before and after the UI, the screen
// image, and the screen image this copy would give from the scene, in nits (SDR: 8-bit codes).
std::string DescribeHudProbes(const HudStats& stats) {
  std::string text = std::format(
      "frame {} probe pixels (screen position: scene before UI, after UI; screen, our encode in {}):",
      stats.frame,
      stats.eight_bit ? "8-bit codes" : "nits");
  for (std::size_t k = 0u; k < 9u; ++k) {
    const std::uint32_t* p = stats.probes.data() + k * 8u;
    const auto f = [](std::uint32_t bits) { return std::bit_cast<float>(bits); };
    const bool same = p[0] == p[3] && p[1] == p[4] && p[2] == p[5];
    text += std::format(
        " [{}/6,{}/6: {:.4f},{:.4f},{:.4f}; {}; {}; {}]",
        (k % 3u) * 2u + 1u,
        (k / 3u) * 2u + 1u,
        f(p[0]),
        f(p[1]),
        f(p[2]),
        same ? std::string("same") : std::format("{:.4f},{:.4f},{:.4f}", f(p[3]), f(p[4]), f(p[5])),
        DescribeNits(p[6], stats.swap_red_blue, stats.eight_bit),
        DescribeNits(p[7], stats.swap_red_blue, stats.eight_bit));
  }
  return text;
}

// Every kOrientationCheckEvery copies: the row order that matches the screen image is used,
// and a copy that is not the same picture as the screen image at all is switched off. How
// closely the encode matches only matters under the UI (the rest is copied bit for bit), so
// it is logged, not acted on. Caller holds g_hud_mutex.
void CheckHudLocked(std::uint64_t frame) {
  auto& hud = g_hud;
  if (hud.builds % kOrientationCheckEvery != 0u || frame <= kStatsDelay) return;
  const HudStats stats = ReadHudStatsLocked(HudStatsFrame(frame - kStatsDelay));
  if (!stats.valid || stats.flip != hud.flip || stats.sampled < kMinCheckedPixels
      || stats.other_sampled < kMinCheckedPixels) {
    return;
  }
  if (!hud.logged_first_check) {
    hud.logged_first_check = true;
    LogHud(reshade::log::level::info, "first check, " + DescribeHudStats(stats) + ".");
    LogHud(reshade::log::level::info, DescribeHudProbes(stats) + ".");
  }
  const double current = Share(stats.coarse, stats.sampled);
  const double other = Share(stats.other_coarse, stats.other_sampled);
  if (other > current + 25.0) {
    hud.flip = !hud.flip;
    LogHud(reshade::log::level::warning,
           std::format("the scene matches the screen image better with rows {} ({:.0f}% against {:.0f}%); "
                       "switched.",
                       hud.flip ? "flipped" : "as stored", other, current));
  } else if (current >= 5.0 || other >= 5.0) {
    hud.failed_checks = 0u;
  } else if (++hud.failed_checks >= 3u && !hud.disabled) {
    hud.disabled = true;
    LogHud(reshade::log::level::warning,
           "the copy does not match the screen image (wrong pass?); frame generation gets no HUD-less copy from now on.");
  }
}

// Step 2, right after the render pass that wrote the back buffer. Caller holds g_hud_mutex.
void RecordBuildLocked(
    VkCommandBuffer command_buffer, VkImage back_buffer, const VkImageSubresourceRange& back_buffer_range,
    VkImageLayout back_buffer_layout, std::uint64_t frame) {
  auto& hud = g_hud;
  const HudImage& copy = hud.copies[frame % kHudSlots];
  const bool readable = IsReadableLayout(hud.scene_layout);
  const VkImageLayout read_layout = readable ? hud.scene_layout : VK_IMAGE_LAYOUT_GENERAL;
  Checkpoint(command_buffer, Mark::kHudBuildStart, frame);

  // The screen image, bit for bit.
  const std::array<VkImageMemoryBarrier, 2u> to_copy = {
      HudImageBarrier(back_buffer, back_buffer_range, VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                      back_buffer_layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL),
      HudImageBarrier(copy.image, kHudColorRange, 0u, VK_ACCESS_TRANSFER_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                      VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL),
  };
  HudBarrier(command_buffer, VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT, to_copy.data(),
             static_cast<std::uint32_t>(to_copy.size()));
  VkImageCopy region = {};
  region.srcSubresource = {
      VK_IMAGE_ASPECT_COLOR_BIT, back_buffer_range.baseMipLevel, back_buffer_range.baseArrayLayer, 1u};
  region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
  region.extent = {hud.width, hud.height, 1u};
  hud.copy_image(command_buffer, back_buffer, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, copy.image,
                 VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1u, &region);
  const VkDeviceSize slot_offset = (frame % kStatsSlots) * kStatsSlotSize;
  const auto settings_words = MakeHudSettingsLocked(frame);
  hud.update_buffer(command_buffer, hud.frame_buffer, slot_offset, sizeof(settings_words), settings_words.data());

  // The UI pixels get the scene from before the UI.
  std::array<VkImageMemoryBarrier, 3u> to_patch = {
      HudImageBarrier(back_buffer, back_buffer_range, 0u, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
                      VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, back_buffer_layout),
      HudImageBarrier(copy.image, kHudColorRange, VK_ACCESS_TRANSFER_WRITE_BIT,
                      VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                      VK_IMAGE_LAYOUT_GENERAL),
  };
  std::uint32_t count = 2u;
  if (!readable) {
    to_patch[count++] = HudImageBarrier(hud.scene_image, hud.scene_range, VK_ACCESS_MEMORY_WRITE_BIT,
                                        VK_ACCESS_SHADER_READ_BIT, hud.scene_layout, VK_IMAGE_LAYOUT_GENERAL);
  }
  HudBarrier(command_buffer, VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
             to_patch.data(), count);

  hud.bind_pipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, hud.patch_pipeline);
  const VkDescriptorImageInfo before_ui = {VK_NULL_HANDLE, hud.snapshot.view, VK_IMAGE_LAYOUT_GENERAL};
  const VkDescriptorImageInfo after_ui = {VK_NULL_HANDLE, hud.scene_view, read_layout};
  const VkDescriptorImageInfo hud_less = {VK_NULL_HANDLE, copy.view, VK_IMAGE_LAYOUT_GENERAL};
  const VkDescriptorBufferInfo settings = {hud.frame_buffer, slot_offset, kStatsSlotSize};
  std::array<VkWriteDescriptorSet, 4u> writes = {};
  for (std::uint32_t i = 0u; i < writes.size(); ++i) {
    writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[i].dstBinding = i;
    writes[i].descriptorCount = 1u;
  }
  writes[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
  writes[0].pImageInfo = &before_ui;
  writes[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
  writes[1].pImageInfo = &after_ui;
  writes[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
  writes[2].pImageInfo = &hud_less;
  writes[3].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  writes[3].pBufferInfo = &settings;
  hud.push_descriptors(
      command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, hud.patch_layout, 0u,
      static_cast<std::uint32_t>(writes.size()), writes.data());
  hud.dispatch(command_buffer, (hud.width + 7u) / 8u, (hud.height + 7u) / 8u, 1u);

  // AMD reads the copy at the present (FFX_API_RESOURCE_STATE_PIXEL_COMPUTE_READ); the
  // statistics are read back on the CPU a few frames later.
  std::array<VkImageMemoryBarrier, 2u> done = {
      HudImageBarrier(copy.image, kHudColorRange, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                      VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
  };
  count = 1u;
  if (!readable) {
    done[count++] = HudImageBarrier(hud.scene_image, hud.scene_range, 0u,
                                    VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT, VK_IMAGE_LAYOUT_GENERAL,
                                    hud.scene_layout);
  }
  HudBarrier(command_buffer, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT,
             done.data(), count);
  const VkBufferCopy readback = {slot_offset, slot_offset, sizeof(settings_words)};
  hud.copy_buffer(command_buffer, hud.frame_buffer, hud.stats_buffer, 1u, &readback);
  HudBarrier(command_buffer, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT, nullptr, 0u,
             VK_PIPELINE_STAGE_HOST_BIT);
  ReplayGameBindingsLocked(command_buffer);
  Checkpoint(command_buffer, Mark::kHudBuildDone, frame);
  hud.copy_frames[frame % kHudSlots] = frame;
}

void FollowPassLocked(VkCommandBuffer command_buffer, const HudActivePass& pass) {
  g_hud.active[command_buffer] = pass;
  g_hud_active_passes.store(static_cast<std::uint32_t>(g_hud.active.size()), std::memory_order_release);
}

const char* DescribeLayout(VkImageLayout layout) {
  switch (layout) {
    case VK_IMAGE_LAYOUT_UNDEFINED: return "undefined";
    case VK_IMAGE_LAYOUT_GENERAL: return "general";
    case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL: return "color attachment";
    case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL: return "shader read";
    case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL: return "transfer source";
    case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL: return "transfer destination";
    case VK_IMAGE_LAYOUT_PRESENT_SRC_KHR: return "present";
    default: return "other";
  }
}

// A render pass is about to begin (below ReShade, before it is recorded).
void HudBeforeRenderPass(VkCommandBuffer command_buffer, const VkRenderPassBeginInfo& info) {
  struct Target {
    VkImage image = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkImageSubresourceRange range = {};
    TrackedAttachment attachment;
  };
  Target back_buffer;
  Target shared;
  std::uint32_t width = 0u;
  std::uint32_t height = 0u;
  VkExtent2D screen = {};
  VkFormat screen_format = VK_FORMAT_UNDEFINED;
  {
    const std::shared_lock lock(g_track_mutex);
    const auto framebuffer = g_tracked_framebuffers.find(info.framebuffer);
    if (framebuffer == g_tracked_framebuffers.end()) return;
    const auto render_pass = g_tracked_render_passes.find(info.renderPass);
    if (render_pass == g_tracked_render_passes.end()) return;
    const auto& views = framebuffer->second.views;
    const auto& attachments = render_pass->second;
    for (std::size_t i = 0u; i < std::min(views.size(), attachments.size()); ++i) {
      const auto view = g_tracked_views.find(views[i]);
      if (view == g_tracked_views.end()) continue;
      const Target target = {view->second.image, views[i], view->second.range, attachments[i]};
      if (IsBackBufferLocked(view->second.image)) {
        back_buffer = target;
      } else if (shared.image == VK_NULL_HANDLE && attachments[i].color && view->second.format == kSharedHdrFormat
                 && view->second.type == VK_IMAGE_VIEW_TYPE_2D) {
        shared = target;
      }
    }
    width = framebuffer->second.width;
    height = framebuffer->second.height;
    screen = g_back_buffer_extent;
    screen_format = g_back_buffer_format;
  }
  if (back_buffer.image == VK_NULL_HANDLE && shared.image == VK_NULL_HANDLE) return;

  const std::lock_guard lock(g_hud_mutex);
  auto& hud = g_hud;
  if (hud.record_frame != 0u && hud.frame_passes.size() < 24u) {
    const Target& target = back_buffer.image != VK_NULL_HANDLE ? back_buffer : shared;
    auto seen = std::find(hud.seen_images.begin(), hud.seen_images.end(), target.image);
    if (seen == hud.seen_images.end() && hud.seen_images.size() < 32u) {
      hud.seen_images.push_back(target.image);
      seen = hud.seen_images.end() - 1;
    }
    hud.frame_passes.push_back(std::format(
        "{}x{} {} #{} load {} {}->{}{}",
        width,
        height,
        back_buffer.image != VK_NULL_HANDLE ? "back buffer" : "RGBA16F",
        seen != hud.seen_images.end() ? std::distance(hud.seen_images.begin(), seen) : -1,
        static_cast<std::int32_t>(target.attachment.load),
        DescribeLayout(target.attachment.initial),
        DescribeLayout(target.attachment.final_layout),
        hud.armed ? " (armed)" : ""));
  }
  if (back_buffer.image != VK_NULL_HANDLE) {
    FollowPassLocked(command_buffer, {HudPassKind::kBackBuffer, back_buffer.image, back_buffer.range,
                                      back_buffer.attachment.final_layout});
    if (!hud.logged_final_pass && hud.snapshot_frame != 0u) {
      hud.logged_final_pass = true;
      LogHud(reshade::log::level::info,
             std::format("the final pass draws into the back buffer ({}x{}, load op {}, layout {} after it), {} "
                         "command buffer as the UI.",
                         width,
                         height,
                         static_cast<std::int32_t>(back_buffer.attachment.load),
                         DescribeLayout(back_buffer.attachment.final_layout),
                         command_buffer == hud.layout_command_buffer ? "the same" : "another"));
    }
    return;
  }
  if (width != screen.width || height != screen.height) {
    if (hud.armed && !hud.logged_size) {
      hud.logged_size = true;
      LogHud(reshade::log::level::info,
             std::format("a {}x{} RGBA16F render pass after the scene pass is not the screen's size ({}x{}); "
                         "not taken for the UI.",
                         width, height, screen.width, screen.height));
    }
    return;
  }
  if (!hud.armed) {
    if (shared.image == hud.scene_image) {  // more UI: its layout afterwards is followed
      FollowPassLocked(command_buffer, {HudPassKind::kSharedImage, shared.image, shared.range,
                                        shared.attachment.final_layout});
    }
    return;
  }
  if (shared.attachment.load != VK_ATTACHMENT_LOAD_OP_LOAD || shared.attachment.initial == VK_IMAGE_LAYOUT_UNDEFINED) {
    return;  // does not draw over the scene
  }

  // The first render pass over the tone-mapped scene: the UI starts here.
  hud.armed = false;
  hud.snapshot_frame = 0u;
  const std::uint64_t frame = g_last_prepared_frame.load(std::memory_order_acquire);
  if (frame == 0u || frame <= hud.last_built || hud.disabled) return;  // no new upscaled frame
  if (!IsHudLessFormat(screen_format)) {
    if (!hud.logged_format) {
      hud.logged_format = true;
      LogHud(reshade::log::level::info,
             std::format("the back buffer format {} is not handled; frame generation gets no HUD-less copy.",
                         static_cast<std::uint32_t>(screen_format)));
    }
    return;
  }
  if (!InitHudLocked() || !EnsureHudImagesLocked(screen.width, screen.height, screen_format)) return;
  if (hud.scene_image != VK_NULL_HANDLE && hud.scene_image != shared.image) ++hud.window.new_scene_image;
  hud.scene_image = shared.image;
  hud.scene_view = shared.view;
  hud.scene_range = shared.range;
  g_hud_scene_image.store(HandleBits(shared.image), std::memory_order_release);
  ++hud.sequence;
  RecordSnapshotLocked(command_buffer, shared.image, shared.view, shared.range, shared.attachment.initial, frame);
  if (hud.record_frame != 0u && !hud.frame_passes.empty()) hud.frame_passes.back() += " <- scene copied";
  hud.snapshot_frame = frame;
  hud.layout_command_buffer = VK_NULL_HANDLE;
  hud.scene_layout = VK_IMAGE_LAYOUT_UNDEFINED;
  FollowPassLocked(command_buffer, {HudPassKind::kSharedImage, shared.image, shared.range,
                                    shared.attachment.final_layout});
  if (!hud.logged_ui_pass) {
    hud.logged_ui_pass = true;
    LogHud(reshade::log::level::info,
           std::format("the UI pass was found (frame {}): {}x{} RGBA16F, layout {} before and {} after it, {} command "
                       "buffer as the scene pass; the scene is copied before it.",
                       frame,
                       width,
                       height,
                       DescribeLayout(shared.attachment.initial),
                       DescribeLayout(shared.attachment.final_layout),
                       command_buffer == hud.armed_command_buffer ? "the same" : "another"));
  }
}

// A render pass has just ended (below ReShade, after it was recorded).
void HudAfterRenderPass(VkCommandBuffer command_buffer) {
  const std::lock_guard lock(g_hud_mutex);
  auto& hud = g_hud;
  const auto found = hud.active.find(command_buffer);
  if (found == hud.active.end()) return;
  const HudActivePass pass = found->second;
  hud.active.erase(found);
  g_hud_active_passes.store(static_cast<std::uint32_t>(hud.active.size()), std::memory_order_release);
  if (!HudReady()) return;
  if (pass.kind == HudPassKind::kSharedImage) {
    if (pass.image == hud.scene_image) {
      hud.layout_command_buffer = command_buffer;
      hud.scene_layout = pass.final_layout;
    }
    return;
  }

  // The final pass has written the back buffer.
  const std::uint64_t frame = hud.snapshot_frame;
  if (frame == 0u) return;
  hud.snapshot_frame = 0u;
  if (frame != g_last_prepared_frame.load(std::memory_order_acquire)) {
    ++hud.window.no_final_pass;  // a newer frame was prepared in between
    return;
  }
  if (hud.layout_command_buffer != command_buffer || hud.scene_layout == VK_IMAGE_LAYOUT_UNDEFINED) {
    ++hud.window.layout_unknown;
    if (!hud.logged_layout) {
      hud.logged_layout = true;
      LogHud(reshade::log::level::info,
             "the final pass is in another command buffer than the UI, or the shared image's layout is not "
             "known there; no copy for that frame.");
    }
    return;
  }
  RecordBuildLocked(command_buffer, pass.image, pass.range, pass.final_layout, frame);
  hud.last_built = frame;
  ++hud.builds;
  ++hud.window.built;
  if (!hud.logged_first_build) {
    hud.logged_first_build = true;
    LogHud(reshade::log::level::info,
           std::format("first copy built (frame {}, shared image layout {} at the final pass); frame generation gets it with "
                       "that frame's present.",
                       frame,
                       DescribeLayout(hud.scene_layout)));
  }
  if (hud.record_frame == frame) {
    ++hud.pass_logs;
    std::string passes;
    for (const auto& pass : hud.frame_passes) passes += (passes.empty() ? "" : " | ") + pass;
    LogHud(reshade::log::level::info,
           std::format("render passes of frame {} with RGBA16F or back buffer targets: {}.", frame, passes));
    hud.record_frame = 0u;
  }
  CheckHudLocked(frame);
}

// A pipeline barrier was recorded; it may change the shared image's layout.
void HudAfterBarrier(VkCommandBuffer command_buffer, std::uint32_t count, const VkImageMemoryBarrier* barriers) {
  const std::uint64_t scene = g_hud_scene_image.load(std::memory_order_acquire);
  if (scene == 0u || barriers == nullptr) return;
  for (std::uint32_t i = 0u; i < count; ++i) {
    if (HandleBits(barriers[i].image) != scene) continue;
    const std::lock_guard lock(g_hud_mutex);
    if (g_hud.scene_image == barriers[i].image) {
      g_hud.layout_command_buffer = command_buffer;
      g_hud.scene_layout = barriers[i].newLayout;
    }
  }
}

// A command buffer starts over: render passes left open in it (reset while recording) end.
void HudCommandBufferBegun(VkCommandBuffer command_buffer) {
  if (g_hud_active_passes.load(std::memory_order_acquire) == 0u) return;
  const std::lock_guard lock(g_hud_mutex);
  g_hud.active.erase(command_buffer);
  g_hud_active_passes.store(static_cast<std::uint32_t>(g_hud.active.size()), std::memory_order_release);
}

// The copy for the frame being presented, if it was built. Caller holds g_generation_mutex.
FfxApiResource HudLessForPresentLocked(std::uint64_t frame_id, const Generation& generation) {
  const std::lock_guard lock(g_hud_mutex);
  auto& hud = g_hud;
  const std::size_t slot = frame_id % kHudSlots;
  if (hud.disabled || frame_id == 0u || hud.copy_frames[slot] != frame_id || hud.copies[slot].image == VK_NULL_HANDLE
      || hud.width != generation.width || hud.height != generation.height
      || ffxApiGetSurfaceFormatVK(hud.format) != generation.format) {
    ++hud.window.missing;
    return {};
  }
  ++hud.window.sent;
  FfxApiResourceDescription description = {};
  description.type = FFX_API_RESOURCE_TYPE_TEXTURE2D;
  description.format = generation.format;
  description.width = hud.width;
  description.height = hud.height;
  description.depth = 1u;
  description.mipCount = 1u;
  description.flags = FFX_API_RESOURCE_FLAGS_NONE;
  description.usage = FFX_API_RESOURCE_USAGE_READ_ONLY;
  return ffxApiGetResourceVK(
      reinterpret_cast<void*>(hud.copies[slot].image), description, FFX_API_RESOURCE_STATE_PIXEL_COMPUTE_READ);
}

// NVIDIA DLSS: the copy for the frame being presented through Streamline, if it was built
// for that frame and fits the swapchain. Ends in SHADER_READ_ONLY_OPTIMAL (RecordBuildLocked).
bool StreamlineHudLessForPresent(std::uint64_t frame_id, VkFormat format, VkExtent2D extent, fg_streamline::TagImage* out) {
  const std::lock_guard lock(g_hud_mutex);
  auto& hud = g_hud;
  const std::size_t slot = frame_id % kHudSlots;
  const HudImage& copy = hud.copies[slot];
  if (hud.disabled || frame_id == 0u || hud.copy_frames[slot] != frame_id || copy.image == VK_NULL_HANDLE
      || copy.tag_view == VK_NULL_HANDLE || hud.width != extent.width || hud.height != extent.height
      || hud.format != format) {
    ++hud.window.missing;
    return false;
  }
  ++hud.window.sent;
  out->image = copy.image;
  out->view = copy.tag_view;
  out->layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
  out->width = hud.width;
  out->height = hud.height;
  out->format = hud.format;
  out->usage = copy.usage;
  out->flags = copy.flags;
  return true;
}

// A new frame generation context numbers its frames from 1 again.
void ResetHudLessFrames() {
  const std::lock_guard lock(g_hud_mutex);
  g_hud.copy_frames = {};
  g_hud.last_built = 0u;
  g_hud.snapshot_frame = 0u;
  g_hud.armed = false;
}

// For the 10 s summary. Caller holds g_generation_mutex.
void LogHudLessSummary(double seconds, const char* user) {
  const std::lock_guard lock(g_hud_mutex);
  auto& hud = g_hud;
  const HudWindow window = hud.window;
  hud.window = {};
  if (!hud.init_attempted && window.no_ui_pass == 0u && window.missing == 0u) return;
  std::string text = std::format(
      "last {:.1f} s: HUD-less copy built for {} frames and given to {} at {} presents ({} presents of a new "
      "frame without one)",
      seconds,
      window.built,
      user,
      window.sent,
      window.missing);
  if (hud.disabled) text += "; switched off (it did not match the screen image)";
  if (window.no_ui_pass != 0u) text += std::format("; {} scene passes without a UI pass after them", window.no_ui_pass);
  if (window.no_final_pass != 0u) {
    text += std::format("; {} scene copies without the final pass after them", window.no_final_pass);
  }
  if (window.layout_unknown != 0u) {
    text += std::format("; {} final passes skipped (other command buffer or layout unknown)", window.layout_unknown);
  }
  if (window.new_scene_image != 0u) {
    text += std::format("; the UI went into a different image {} times", window.new_scene_image);
  }
  if (window.not_restored != 0u) {
    text += std::format("; game compute bindings not put back {} times", window.not_restored);
  }
  const HudStats stats =
      ReadHudStatsLocked(hud.last_built > kStatsDelay ? HudStatsFrame(hud.last_built - kStatsDelay) : 0u);
  if (stats.valid) text += "; " + DescribeHudStats(stats);
  LogInfo(text + ".");
  if (stats.valid && hud.probe_logs < 6u) {
    ++hud.probe_logs;
    LogInfo("HUD-less copy: " + DescribeHudProbes(stats) + ".");
  }
}

// At device destruction, with the GPU idle.
void DestroyHudLess() {
  const std::lock_guard lock(g_hud_mutex);
  auto& hud = g_hud;
  g_hud_scene_image.store(0u, std::memory_order_release);
  g_hud_active_passes.store(0u, std::memory_order_release);
  const VkDevice device = g_setup.device;
  for (auto& retired : hud.retired) DestroyHudImage(&retired.image);
  DestroyHudImage(&hud.snapshot);
  for (auto& copy : hud.copies) DestroyHudImage(&copy);
  if (hud.stats != nullptr && hud.unmap_memory != nullptr) hud.unmap_memory(device, hud.stats_memory);
  if (hud.stats_buffer != VK_NULL_HANDLE && hud.destroy_buffer != nullptr) {
    hud.destroy_buffer(device, hud.stats_buffer, nullptr);
  }
  if (hud.stats_memory != VK_NULL_HANDLE && hud.free_memory != nullptr) hud.free_memory(device, hud.stats_memory, nullptr);
  if (hud.frame_buffer != VK_NULL_HANDLE && hud.destroy_buffer != nullptr) {
    hud.destroy_buffer(device, hud.frame_buffer, nullptr);
  }
  if (hud.frame_memory != VK_NULL_HANDLE && hud.free_memory != nullptr) hud.free_memory(device, hud.frame_memory, nullptr);
  if (hud.snapshot_pipeline != VK_NULL_HANDLE) hud.destroy_pipeline(device, hud.snapshot_pipeline, nullptr);
  if (hud.patch_pipeline != VK_NULL_HANDLE) hud.destroy_pipeline(device, hud.patch_pipeline, nullptr);
  if (hud.snapshot_layout != VK_NULL_HANDLE) hud.destroy_pipeline_layout(device, hud.snapshot_layout, nullptr);
  if (hud.patch_layout != VK_NULL_HANDLE) hud.destroy_pipeline_layout(device, hud.patch_layout, nullptr);
  if (hud.snapshot_set_layout != VK_NULL_HANDLE) hud.destroy_set_layout(device, hud.snapshot_set_layout, nullptr);
  if (hud.patch_set_layout != VK_NULL_HANDLE) hud.destroy_set_layout(device, hud.patch_set_layout, nullptr);
  if (hud.sampler != VK_NULL_HANDLE) hud.destroy_sampler(device, hud.sampler, nullptr);
  hud = HudLess{};
  const std::unique_lock track_lock(g_track_mutex);
  g_tracked_views.clear();
  g_tracked_framebuffers.clear();
  g_tracked_render_passes.clear();
  g_back_buffers.clear();
}

// -- Entry points below ReShade (FrameGeneration on only) --

VKAPI_ATTR VkResult VKAPI_CALL LowerCreateImageView(
    VkDevice device, const VkImageViewCreateInfo* info, const VkAllocationCallbacks* allocator, VkImageView* view) {
  const auto next = NextFunction<PFN_vkCreateImageView>(Next::kCreateImageView);
  if (next == nullptr) return VK_ERROR_INITIALIZATION_FAILED;
  // A view of AMD's stand-in image for an SDR (mutable-format) swapchain: AMD's image also
  // allows storage, which a view format such as B8G8R8A8_SRGB does not support, so the view
  // gets the usage the game asked the swapchain for, as on a real swapchain image.
  const VkImageViewCreateInfo* use = info;
  VkImageViewCreateInfo limited = {};
  VkImageViewUsageCreateInfo view_usage = {};
  if (info != nullptr && info->image != VK_NULL_HANDLE) {
    VkImageUsageFlags usage = 0u;
    {
      const std::shared_lock lock(g_track_mutex);
      usage = BackBufferViewUsageLocked(info->image);
    }
    if (usage != 0u && !HasStructure(info->pNext, VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO)) {
      view_usage.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO;
      view_usage.pNext = info->pNext;
      view_usage.usage = usage;
      limited = *info;
      limited.pNext = &view_usage;
      use = &limited;
    }
  }
  const VkResult result = next(device, use, allocator, view);
  if (result == VK_SUCCESS && info != nullptr && view != nullptr && *view != VK_NULL_HANDLE) TrackView(*view, *info);
  return result;
}

VKAPI_ATTR void VKAPI_CALL LowerDestroyImageView(
    VkDevice device, VkImageView view, const VkAllocationCallbacks* allocator) {
  if (view != VK_NULL_HANDLE) {
    const std::unique_lock lock(g_track_mutex);
    g_tracked_views.erase(view);
  }
  const auto next = NextFunction<PFN_vkDestroyImageView>(Next::kDestroyImageView);
  if (next != nullptr) next(device, view, allocator);
}

VKAPI_ATTR VkResult VKAPI_CALL LowerCreateFramebuffer(
    VkDevice device, const VkFramebufferCreateInfo* info, const VkAllocationCallbacks* allocator,
    VkFramebuffer* framebuffer) {
  const auto next = NextFunction<PFN_vkCreateFramebuffer>(Next::kCreateFramebuffer);
  if (next == nullptr) return VK_ERROR_INITIALIZATION_FAILED;
  const VkResult result = next(device, info, allocator, framebuffer);
  if (result == VK_SUCCESS && info != nullptr && framebuffer != nullptr && *framebuffer != VK_NULL_HANDLE) {
    TrackFramebuffer(*framebuffer, *info);
  }
  return result;
}

VKAPI_ATTR void VKAPI_CALL LowerDestroyFramebuffer(
    VkDevice device, VkFramebuffer framebuffer, const VkAllocationCallbacks* allocator) {
  if (framebuffer != VK_NULL_HANDLE) {
    const std::unique_lock lock(g_track_mutex);
    g_tracked_framebuffers.erase(framebuffer);
  }
  const auto next = NextFunction<PFN_vkDestroyFramebuffer>(Next::kDestroyFramebuffer);
  if (next != nullptr) next(device, framebuffer, allocator);
}

VKAPI_ATTR VkResult VKAPI_CALL LowerCreateRenderPass(
    VkDevice device, const VkRenderPassCreateInfo* info, const VkAllocationCallbacks* allocator,
    VkRenderPass* render_pass) {
  const auto next = NextFunction<PFN_vkCreateRenderPass>(Next::kCreateRenderPass);
  if (next == nullptr) return VK_ERROR_INITIALIZATION_FAILED;
  const VkResult result = next(device, info, allocator, render_pass);
  if (result == VK_SUCCESS && info != nullptr && render_pass != nullptr && *render_pass != VK_NULL_HANDLE) {
    TrackRenderPass(*render_pass, *info);
  }
  return result;
}

VKAPI_ATTR void VKAPI_CALL LowerDestroyRenderPass(
    VkDevice device, VkRenderPass render_pass, const VkAllocationCallbacks* allocator) {
  if (render_pass != VK_NULL_HANDLE) {
    const std::unique_lock lock(g_track_mutex);
    g_tracked_render_passes.erase(render_pass);
  }
  const auto next = NextFunction<PFN_vkDestroyRenderPass>(Next::kDestroyRenderPass);
  if (next != nullptr) next(device, render_pass, allocator);
}

VKAPI_ATTR void VKAPI_CALL LowerCmdBeginRenderPass(
    VkCommandBuffer command_buffer, const VkRenderPassBeginInfo* info, VkSubpassContents contents) {
  if (info != nullptr && HudReady()) HudBeforeRenderPass(command_buffer, *info);
  const auto next = NextFunction<PFN_vkCmdBeginRenderPass>(Next::kCmdBeginRenderPass);
  if (next != nullptr) next(command_buffer, info, contents);
}

VKAPI_ATTR void VKAPI_CALL LowerCmdEndRenderPass(VkCommandBuffer command_buffer) {
  const auto next = NextFunction<PFN_vkCmdEndRenderPass>(Next::kCmdEndRenderPass);
  if (next != nullptr) next(command_buffer);
  if (g_hud_active_passes.load(std::memory_order_acquire) != 0u) HudAfterRenderPass(command_buffer);
}

VKAPI_ATTR void VKAPI_CALL LowerCmdPipelineBarrier(
    VkCommandBuffer command_buffer,
    VkPipelineStageFlags source_stages,
    VkPipelineStageFlags destination_stages,
    VkDependencyFlags dependency_flags,
    std::uint32_t memory_barrier_count,
    const VkMemoryBarrier* memory_barriers,
    std::uint32_t buffer_barrier_count,
    const VkBufferMemoryBarrier* buffer_barriers,
    std::uint32_t image_barrier_count,
    const VkImageMemoryBarrier* image_barriers) {
  const auto next = NextFunction<PFN_vkCmdPipelineBarrier>(Next::kCmdPipelineBarrier);
  if (next != nullptr) {
    next(command_buffer, source_stages, destination_stages, dependency_flags, memory_barrier_count,
         memory_barriers, buffer_barrier_count, buffer_barriers, image_barrier_count, image_barriers);
  }
  if (image_barrier_count != 0u && g_hud_scene_image.load(std::memory_order_relaxed) != 0u) {
    HudAfterBarrier(command_buffer, image_barrier_count, image_barriers);
  }
}

// Waits for AMD's presents, then destroys the context and the swapchain (AMD's order).
// Caller holds the runtime mutex.
void DestroyProxyLocked(Runtime* runtime, Proxy* proxy, const VkAllocationCallbacks* allocator) {
  ForgetBackBuffers(proxy->handle);
  DWORD fault = 0u;
  // Frame generation is switched off for this swapchain first (AMD's shutdown order);
  // the context is kept for the next swapchain.
  DetachGenerationFrom(runtime, proxy->handle);
  if (proxy->context != nullptr) {
    ffxDispatchDescFrameGenerationSwapChainWaitForPresentsVK wait = {};
    wait.header.type = FFX_API_DISPATCH_DESC_TYPE_FGSWAPCHAIN_WAIT_FOR_PRESENTS_VK;
    const auto waited = GuardedDispatch(runtime->dispatch, &proxy->context, &wait.header, &fault);
    if (waited != FFX_API_RETURN_OK) {
      LogWarning("waiting for the last presents before destroying returned " + DescribeResult(waited, fault));
    }
    const auto destroyed = GuardedDestroy(runtime->destroy, &proxy->context, &fault);
    if (destroyed != FFX_API_RETURN_OK) {
      LogWarning("destroying the swapchain context returned " + DescribeResult(destroyed, fault));
    }
    proxy->context = nullptr;
  }
  if (proxy->functions.pOutDestroySwapchainFFXAPI != nullptr
      && !GuardedDestroySwapchain(
          proxy->functions.pOutDestroySwapchainFFXAPI, proxy->device, proxy->handle, allocator, &fault)) {
    LogError(std::format("destroying the frame generation swapchain crashed (exception 0x{:08X})", fault));
  }
}

std::atomic<bool> g_logged_old_swapchain{false};

