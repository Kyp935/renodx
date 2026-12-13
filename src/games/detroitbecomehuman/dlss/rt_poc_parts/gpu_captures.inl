// GPU helpers and captures.
// Part of rt_poc.cpp: included at its original place inside it (rebuild Phase 2, Dec 11 2026: the code
// was moved unchanged, in the same order; not a standalone header).

// ---- GPU helpers ------------------------------------------------------------------------------
struct GpuBuffer {
  VkBuffer buffer = VK_NULL_HANDLE;
  VkDeviceMemory memory = VK_NULL_HANDLE;
  VkDeviceSize size = 0u;
  VkDeviceAddress address = 0u;
  void* mapped = nullptr;
};

[[nodiscard]] std::optional<std::uint32_t> FindMemoryType(std::uint32_t bits, VkMemoryPropertyFlags wanted) {
  for (std::uint32_t i = 0u; i < g_memory_properties.memoryTypeCount; ++i) {
    if ((bits & (1u << i)) != 0u && (g_memory_properties.memoryTypes[i].propertyFlags & wanted) == wanted) return i;
  }
  return std::nullopt;
}

void DestroyBuffer(VkDevice device, GpuBuffer* b) {
  gpu_crash::ForgetBuffer(b->address);  // GPU crash reporter (test build only)
  if (b->buffer != VK_NULL_HANDLE) g_vk.destroy_buffer(device, b->buffer, nullptr);
  if (b->memory != VK_NULL_HANDLE) g_vk.free_memory(device, b->memory, nullptr);
  *b = {};
}

// prefer_vram (host-visible buffers only; Dec 1 review R2): video memory the CPU can write (DEVICE_LOCAL |
// HOST_VISIBLE | HOST_COHERENT: on the RTX 4060 type 4, heap 0, Resizable BAR on), else the plain host type.
// For small buffers the CPU only WRITES every frame and the GPU reads a lot (the scene's instances, jobs,
// frame words and the ghost alive table): in system RAM (type 2, what host_visible alone picks) every
// reflection ray read them across PCIe. Never read such a buffer on the CPU (uncached, very slow).
// prefer_cached (host-visible buffers the CPU READS; review R1): HOST_CACHED system memory first.
[[nodiscard]] bool CreateGpuBuffer(VkDevice device, VkDeviceSize size, VkBufferUsageFlags usage, bool host_visible,
                                   GpuBuffer* out, const char* what, bool prefer_vram = false,
                                   bool prefer_cached = false) {
  *out = {};
  VkBufferCreateInfo info = {};
  info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  info.size = std::max<VkDeviceSize>(size, 16u);
  info.usage = usage;
  info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  // Dec 8 2026 (RT research S3, bug skim): our buffers are written on the graphics queue and read by RTAO / RT shadows
  // on the compute queue with no ownership transfer: with EXCLUSIVE that is undefined by the spec (worked on NVIDIA by
  // luck; RDNA2 untested). CONCURRENT over the game's queue families makes it valid (buffers only; the game's own
  // buffers are untouched).
  std::array<std::uint32_t, 8> families = {};
  std::uint32_t family_count = 0u;
  for (const auto& [family, count] : g_queue_families) {
    if (family_count < families.size()
        && std::find(families.begin(), families.begin() + family_count, family) == families.begin() + family_count) {
      families[family_count++] = family;
    }
  }
  if (family_count >= 2u) {
    info.sharingMode = VK_SHARING_MODE_CONCURRENT;
    info.queueFamilyIndexCount = family_count;
    info.pQueueFamilyIndices = families.data();
  }
  static std::atomic<bool> sharing_logged{false};
  if (!sharing_logged.exchange(true)) {
    Log(std::format("DGI's RT buffers: {} ({} queue families of the game)",
                    family_count >= 2u ? "CONCURRENT (shared by the graphics and compute queues)" : "EXCLUSIVE (one family)",
                    family_count));
  }
  if (g_vk.create_buffer(device, &info, nullptr, &out->buffer) != VK_SUCCESS) {
    Log(std::format("could not create the {} buffer ({:.1f} MB)", what, static_cast<double>(size) / 1048576.0));
    return false;
  }
  VkMemoryRequirements requirements = {};
  g_vk.buffer_requirements(device, out->buffer, &requirements);
  const VkMemoryPropertyFlags wanted = host_visible
                                           ? (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
                                           : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
  std::optional<std::uint32_t> type;
  if (host_visible && prefer_vram) {
    type = FindMemoryType(requirements.memoryTypeBits, wanted | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
  } else if (host_visible && prefer_cached) {
    type = FindMemoryType(requirements.memoryTypeBits, wanted | VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
  }
  if (!type.has_value()) type = FindMemoryType(requirements.memoryTypeBits, wanted);
  if (host_visible && prefer_vram && type.has_value()) {
    const bool vram = (g_memory_properties.memoryTypes[*type].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0u;
    Log(std::format("the {} buffer: memory type {} ({})", what, *type,
                    vram ? "video memory the CPU writes" : "system memory: no device-local host-visible type"));
  }
  if (!type.has_value()) {
    Log(std::format("no memory type for the {} buffer", what));
    DestroyBuffer(device, out);
    return false;
  }
  VkMemoryAllocateFlagsInfo flags = {};
  flags.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
  flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
  VkMemoryAllocateInfo allocate = {};
  allocate.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
  allocate.pNext = (usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) != 0u ? &flags : nullptr;
  allocate.allocationSize = requirements.size;
  allocate.memoryTypeIndex = *type;
  if (g_vk.allocate_memory(device, &allocate, nullptr, &out->memory) != VK_SUCCESS) {
    Log(std::format("could not allocate {:.1f} MB for the {} buffer", static_cast<double>(requirements.size) / 1048576.0,
                    what));
    DestroyBuffer(device, out);
    return false;
  }
  if (g_vk.bind_buffer_memory(device, out->buffer, out->memory, 0u) != VK_SUCCESS) {
    DestroyBuffer(device, out);
    return false;
  }
  out->size = info.size;
  gpu_crash::NameObject(VK_OBJECT_TYPE_BUFFER, reinterpret_cast<std::uint64_t>(out->buffer), what);  // test build only
  if ((usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) != 0u) {
    VkBufferDeviceAddressInfo address = {};
    address.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
    address.buffer = out->buffer;
    out->address = g_vk.buffer_address(device, &address);
    gpu_crash::NoteBuffer(out->address, out->size, what);  // GPU crash reporter (test build only)
  }
  if (host_visible && g_vk.map_memory(device, out->memory, 0u, VK_WHOLE_SIZE, 0u, &out->mapped) != VK_SUCCESS) {
    DestroyBuffer(device, out);
    return false;
  }
  return true;
}

void Barrier(VkCommandBuffer cb, VkPipelineStageFlags source, VkAccessFlags source_access, VkPipelineStageFlags target,
             VkAccessFlags target_access) {
  VkMemoryBarrier barrier = {};
  barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  barrier.srcAccessMask = source_access;
  barrier.dstAccessMask = target_access;
  g_vk.cmd_barrier(cb, source, target, 0u, 1u, &barrier, 0u, nullptr, 0u, nullptr);
}

// Timestamps: 0 start, 1 bottom-level builds, 2 refit of the moving meshes, 3 top level,
// 4 one ray per pixel without counting, 5 the coverage test (four variants, counting).
constexpr std::uint32_t kTimestamps = 6u;

// Long-lived objects, made at the first capture.
struct DeviceObjects {
  bool ready = false;
  bool failed = false;
  VkSampler sampler = VK_NULL_HANDLE;
  VkDescriptorSetLayout depth_layout = VK_NULL_HANDLE;
  VkDescriptorSetLayout trace_layout = VK_NULL_HANDLE;
  VkPipelineLayout depth_pipeline_layout = VK_NULL_HANDLE;
  VkPipelineLayout trace_pipeline_layout = VK_NULL_HANDLE;
  VkPipeline depth_pipeline = VK_NULL_HANDLE;
  VkPipeline trace_pipeline = VK_NULL_HANDLE;
  VkDescriptorSetLayout instances_layout = VK_NULL_HANDLE;
  VkPipelineLayout instances_pipeline_layout = VK_NULL_HANDLE;
  VkPipeline instances_pipeline = VK_NULL_HANDLE;
  VkDescriptorPool pool = VK_NULL_HANDLE;
  VkDescriptorSet depth_set = VK_NULL_HANDLE;
  VkDescriptorSet trace_set = VK_NULL_HANDLE;
  VkDescriptorSet instances_set = VK_NULL_HANDLE;
  GpuBuffer params;     // host-visible uniform buffer
  GpuBuffer counters;   // device-local storage buffer
  GpuBuffer readback;   // host-visible
  GpuBuffer trace_params;  // host-visible uniform buffer of the trace (the prepare's may still be in use)
  VkQueryPool queries = VK_NULL_HANDLE;
  VkCommandPool command_pool = VK_NULL_HANDLE;
  VkCommandBuffer command_buffer = VK_NULL_HANDLE;
  VkFence fence = VK_NULL_HANDLE;
  std::uint32_t command_family = UINT32_MAX;
  VkImage view_z = VK_NULL_HANDLE;
  VkDeviceMemory view_z_memory = VK_NULL_HANDLE;
  VkImageView view_z_view = VK_NULL_HANDLE;
  std::uint32_t view_z_width = 0u;
  std::uint32_t view_z_height = 0u;
};

DeviceObjects g_objects;
PFN_vkGetDeviceProcAddr g_get_device_proc_addr = nullptr;  // set in OnDeviceCreated (Dec 7 2026)

[[nodiscard]] bool CreatePipeline(VkDevice device, const std::vector<std::uint32_t>& words,
                                  VkPipelineLayout layout, VkPipeline* pipeline) {
  VkShaderModuleCreateInfo module_info = {};
  module_info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
  module_info.codeSize = words.size() * 4u;
  module_info.pCode = words.data();
  VkShaderModule module = VK_NULL_HANDLE;
  if (g_vk.create_shader_module(device, &module_info, nullptr, &module) != VK_SUCCESS) return false;
  VkComputePipelineCreateInfo info = {};
  info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
  info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  info.stage.module = module;
  info.stage.pName = "main";
  info.layout = layout;
  const VkResult result =
      g_vk.create_compute_pipelines(device, pipeline_disk_cache::Get(device, g_get_device_proc_addr), 1u, &info, nullptr, pipeline);
  g_vk.destroy_shader_module(device, module, nullptr);
  if (result == VK_SUCCESS) pipeline_disk_cache::NoteCreated(words.data(), words.size() * 4u);
  return result == VK_SUCCESS;
}

[[nodiscard]] bool CreateSetLayout(VkDevice device, const std::vector<VkDescriptorSetLayoutBinding>& bindings,
                                   VkDescriptorSetLayout* layout, VkPipelineLayout* pipeline_layout) {
  VkDescriptorSetLayoutCreateInfo info = {};
  info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  info.bindingCount = static_cast<std::uint32_t>(bindings.size());
  info.pBindings = bindings.data();
  if (g_vk.create_set_layout(device, &info, nullptr, layout) != VK_SUCCESS) return false;
  VkPipelineLayoutCreateInfo pipeline_info = {};
  pipeline_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  pipeline_info.setLayoutCount = 1u;
  pipeline_info.pSetLayouts = layout;
  return g_vk.create_pipeline_layout(device, &pipeline_info, nullptr, pipeline_layout) == VK_SUCCESS;
}

[[nodiscard]] VkDescriptorSetLayoutBinding Binding(std::uint32_t binding, VkDescriptorType type) {
  VkDescriptorSetLayoutBinding b = {};
  b.binding = binding;
  b.descriptorType = type;
  b.descriptorCount = 1u;
  b.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  return b;
}

// Under g_capture_mutex.
[[nodiscard]] bool EnsureDeviceObjects(VkDevice device) {
  auto& o = g_objects;
  if (o.ready) return true;
  if (o.failed) return false;
  o.failed = true;  // until everything below worked
  VkSamplerCreateInfo sampler = {};
  sampler.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
  sampler.magFilter = VK_FILTER_NEAREST;
  sampler.minFilter = VK_FILTER_NEAREST;
  sampler.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
  sampler.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  sampler.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  sampler.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  if (g_vk.create_sampler(device, &sampler, nullptr, &o.sampler) != VK_SUCCESS) return false;
  if (!CreateSetLayout(device,
                       {Binding(0u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
                        Binding(1u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE), Binding(2u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER)},
                       &o.depth_layout, &o.depth_pipeline_layout)
      || !CreateSetLayout(device,
                          {Binding(0u, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR),
                           Binding(1u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE),
                           Binding(2u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
                           Binding(3u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER),
                           Binding(4u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
                           Binding(5u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)},
                          &o.trace_layout, &o.trace_pipeline_layout)
      || !CreateSetLayout(device,
                          {Binding(0u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER), Binding(1u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)},
                          &o.instances_layout, &o.instances_pipeline_layout)) {
    Log("could not create the descriptor layouts");
    return false;
  }
  if (!CreatePipeline(device, ToWords(__detroit_rt_poc_depth_base), o.depth_pipeline_layout, &o.depth_pipeline)
      || !CreatePipeline(device, ToWords(__detroit_rt_poc_coverage_base), o.trace_pipeline_layout,
                         &o.trace_pipeline)
      || !CreatePipeline(device, ToWords(__detroit_rt_poc_instances_base), o.instances_pipeline_layout,
                         &o.instances_pipeline)) {
    Log("could not create the compute pipelines");
    return false;
  }
  const std::array<VkDescriptorPoolSize, 5> sizes = {{
      {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u},
      {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 2u},
      {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 2u},
      {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 5u},
      {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1u},
  }};
  VkDescriptorPoolCreateInfo pool = {};
  pool.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
  pool.maxSets = 3u;
  pool.poolSizeCount = static_cast<std::uint32_t>(sizes.size());
  pool.pPoolSizes = sizes.data();
  if (g_vk.create_descriptor_pool(device, &pool, nullptr, &o.pool) != VK_SUCCESS) return false;
  const std::array<VkDescriptorSetLayout, 3> layouts = {o.depth_layout, o.trace_layout, o.instances_layout};
  std::array<VkDescriptorSet, 3> sets = {};
  VkDescriptorSetAllocateInfo allocate = {};
  allocate.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
  allocate.descriptorPool = o.pool;
  allocate.descriptorSetCount = 3u;
  allocate.pSetLayouts = layouts.data();
  if (g_vk.allocate_descriptor_sets(device, &allocate, sets.data()) != VK_SUCCESS) return false;
  o.depth_set = sets[0];
  o.trace_set = sets[1];
  o.instances_set = sets[2];
  if (!CreateGpuBuffer(device, 64u, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, true, &o.params, "parameters")
      || !CreateGpuBuffer(device, 128u,
                          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT
                              | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                          false, &o.counters, "counters")
      || !CreateGpuBuffer(device, 128u, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, &o.readback, "readback")
      || !CreateGpuBuffer(device, 64u, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, true, &o.trace_params, "trace parameters")) {
    return false;
  }
  VkQueryPoolCreateInfo queries = {};
  queries.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
  queries.queryType = VK_QUERY_TYPE_TIMESTAMP;
  queries.queryCount = kTimestamps;
  if (g_vk.create_query_pool(device, &queries, nullptr, &o.queries) != VK_SUCCESS) return false;
  VkFenceCreateInfo fence = {};
  fence.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
  if (g_vk.create_fence(device, &fence, nullptr, &o.fence) != VK_SUCCESS) return false;
  o.ready = true;
  o.failed = false;
  return true;
}

// Under g_capture_mutex.
[[nodiscard]] bool EnsureViewZ(VkDevice device, std::uint32_t width, std::uint32_t height) {
  auto& o = g_objects;
  if (o.view_z != VK_NULL_HANDLE && o.view_z_width == width && o.view_z_height == height) return true;
  if (o.view_z_view != VK_NULL_HANDLE) g_vk.destroy_image_view(device, o.view_z_view, nullptr);
  if (o.view_z != VK_NULL_HANDLE) g_vk.destroy_image(device, o.view_z, nullptr);
  if (o.view_z_memory != VK_NULL_HANDLE) g_vk.free_memory(device, o.view_z_memory, nullptr);
  o.view_z_view = VK_NULL_HANDLE;
  o.view_z = VK_NULL_HANDLE;
  o.view_z_memory = VK_NULL_HANDLE;
  VkImageCreateInfo image = {};
  image.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
  image.imageType = VK_IMAGE_TYPE_2D;
  image.format = VK_FORMAT_R32_SFLOAT;
  image.extent = {width, height, 1u};
  image.mipLevels = 1u;
  image.arrayLayers = 1u;
  image.samples = VK_SAMPLE_COUNT_1_BIT;
  image.tiling = VK_IMAGE_TILING_OPTIMAL;
  image.usage = VK_IMAGE_USAGE_STORAGE_BIT;
  image.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
  if (g_vk.create_image(device, &image, nullptr, &o.view_z) != VK_SUCCESS) return false;
  VkMemoryRequirements requirements = {};
  g_vk.image_requirements(device, o.view_z, &requirements);
  const auto type = FindMemoryType(requirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
  VkMemoryAllocateInfo allocate = {};
  allocate.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
  allocate.allocationSize = requirements.size;
  allocate.memoryTypeIndex = type.value_or(0u);
  if (!type.has_value() || g_vk.allocate_memory(device, &allocate, nullptr, &o.view_z_memory) != VK_SUCCESS
      || g_vk.bind_image_memory(device, o.view_z, o.view_z_memory, 0u) != VK_SUCCESS) {
    return false;
  }
  VkImageViewCreateInfo view = {};
  view.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
  view.image = o.view_z;
  view.viewType = VK_IMAGE_VIEW_TYPE_2D;
  view.format = VK_FORMAT_R32_SFLOAT;
  view.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
  if (g_vk.create_image_view(device, &view, nullptr, &o.view_z_view) != VK_SUCCESS) return false;
  o.view_z_width = width;
  o.view_z_height = height;
  return true;
}

// ---- Captures ---------------------------------------------------------------------------------
enum class Stage { kIdle, kRecording, kPending };

// What each instance is, for the culprit list.
struct InstanceInfo {
  std::uint32_t vs_hash = 0u;
  std::uint32_t triangles = 0u;
  std::uint32_t stride = 0u;
  std::uint32_t object = 0u;
  bool cloth = false;
  bool indirect = false;
  std::uint8_t state = 0u;  // the pipeline's StateFlags
  std::uint8_t kind = 0u;   // 0 other, 1 character, 2 cloth (identity), 3 cloth (camera view)
};

struct BuiltCapture {
  GpuBuffer blas_storage;
  GpuBuffer scratch;
  GpuBuffer instances;
  GpuBuffer jobs;
  GpuBuffer tlas_storage;
  GpuBuffer pixels;    // host-visible: per pixel game distance, ray distance, kind, instance
  GpuBuffer culprits;  // host-visible: per instance hits in front / behind
  std::vector<VkAccelerationStructureKHR> blas;
  VkAccelerationStructureKHR tlas = VK_NULL_HANDLE;
  VkQueryPool compacted = VK_NULL_HANDLE;  // compacted size of each bottom-level structure
  std::uint64_t blas_bytes = 0u;
  std::uint32_t dynamic_blas = 0u;         // refit after the build (characters, cloth)
  std::uint64_t dynamic_triangles = 0u;
  std::vector<InstanceInfo> info;
  std::uint32_t width = 0u;
  std::uint32_t height = 0u;
  std::uint64_t submitted_ms = 0u;
  std::string summary;
};

std::mutex g_capture_mutex;
Stage g_stage = Stage::kIdle;
int g_capture_count = 0;
std::uint64_t g_first_gameplay_ms = 0u;
std::uint64_t g_last_capture_ms = 0u;
bool g_depth_done = false;
std::uint32_t g_render_width = 0u;
std::uint32_t g_render_height = 0u;
BuiltCapture g_built;
std::atomic<std::uint32_t> g_prepare_logs = 0u;

void DestroyBuilt(VkDevice device) {
  auto& b = g_built;
  for (auto as : b.blas) {
    if (as != VK_NULL_HANDLE) g_vk.destroy_as(device, as, nullptr);
  }
  b.blas.clear();
  b.blas_bytes = 0u;
  b.dynamic_blas = 0u;
  b.dynamic_triangles = 0u;
  if (b.compacted != VK_NULL_HANDLE && g_vk.destroy_query_pool != nullptr) {
    g_vk.destroy_query_pool(device, b.compacted, nullptr);
  }
  b.compacted = VK_NULL_HANDLE;
  if (b.tlas != VK_NULL_HANDLE) g_vk.destroy_as(device, b.tlas, nullptr);
  b.tlas = VK_NULL_HANDLE;
  DestroyBuffer(device, &b.blas_storage);
  DestroyBuffer(device, &b.scratch);
  DestroyBuffer(device, &b.instances);
  DestroyBuffer(device, &b.jobs);
  DestroyBuffer(device, &b.tlas_storage);
  DestroyBuffer(device, &b.pixels);
  DestroyBuffer(device, &b.culprits);
  b.info.clear();
  b.summary.clear();
}

[[nodiscard]] bool IsCharacter(const DrawRecord& r) { return r.skin_output || r.character_shader; }
// RT glass: may a draw be glass as far as motion and characters go (g_glass_moving_rule)? Rule 1 (default) leaves out
// every character mesh, still or moving (the author, Dec 8 2026: hair, and the main menu android's eyes, showed as glass),
// rule 0 every moving mesh too, rule 2 nothing.
[[nodiscard]] bool GlassMovingAllowed(const DrawRecord& r, bool dynamic) {
  const int rule = g_glass_moving_rule.load(std::memory_order_relaxed);
  // Review 9 (Dec 9 2026): skinned glass is refit in DGI's build submit, before the game's skinning of that frame runs:
  // its glass would sit one frame behind. Left out under every rule (rule 1, the default, already did).
  if (r.skin_output) return false;
  // Dec 9 2026 (the author: "flickering when glass reflections are on ... something stretching across the screen for a
  // moment", The Hostage): camera-space moving glass (cloth-like draws with no object matrix, positions written every
  // frame) has the same timing as skinned glass, so its triangles can stretch for a frame. Left out unless glassmove=2.
  if (r.matrix_buffer == 0u && rule < 2) return false;
  if (rule >= 2) return true;
  if (IsCharacter(r)) return false;
  return rule == 1 || !dynamic;
}

[[nodiscard]] std::uint32_t QueueFamilyOf(VkDevice device, VkQueue queue) {
  for (const auto& [family, count] : g_queue_families) {
    for (std::uint32_t index = 0u; index < count; ++index) {
      VkQueue candidate = VK_NULL_HANDLE;
      g_vk.get_device_queue(device, family, index, &candidate);
      if (candidate == queue) return family;
    }
  }
  return UINT32_MAX;
}

struct MeshKey {
  std::uint64_t position_buffer;
  std::uint64_t vertex_offset;
  std::uint64_t index_buffer;
  std::uint64_t index_offset;
  std::uint32_t index_count;
  std::uint32_t stride;
  bool operator==(const MeshKey&) const = default;
};

struct MeshKeyHash {
  std::size_t operator()(const MeshKey& k) const {
    std::uint64_t h = k.position_buffer * 0x9E3779B97F4A7C15ull;
    const auto mix = [&h](std::uint64_t v) { h ^= v + 0x7F4A7C159E3779B9ull + (h << 6u) + (h >> 2u); };
    mix(k.vertex_offset);
    mix(k.index_buffer);
    mix(k.index_offset);
    mix(k.index_count);
    mix(k.stride);
    return static_cast<std::size_t>(h);
  }
};

struct BlasJob {
  VkDeviceAddress index_source = 0u;  // RtPoc=4: the game's indices, copied (clamped) to the geometry's
  std::uint32_t index_source_size = 0u;
  VkBuildAccelerationStructureFlagsKHR flags = 0u;
  bool dynamic = false;  // characters and cloth: built with ALLOW_UPDATE and refit afterwards
  VkAccelerationStructureGeometryKHR geometry = {};
  VkAccelerationStructureBuildRangeInfoKHR range = {};
  VkAccelerationStructureBuildSizesInfoKHR sizes = {};
  VkDeviceSize storage_offset = 0u;
};

// Builds the scene from the capture frame's records and traces the coverage test, on the
// present queue right after the frame's own work. Under g_capture_mutex.
// Returns false when the frame had too few instances (loading): the caller retries soon.
[[nodiscard]] bool RunCapture(VkDevice device, VkQueue queue, std::vector<DrawRecord>&& records) {
  auto& o = g_objects;
  const std::uint64_t main_key = (static_cast<std::uint64_t>(g_render_width) << 32u) | g_render_height;
  std::size_t total = records.size();
  std::size_t main_view = 0u, no_transform = 0u, no_address = 0u, cloth = 0u, empty = 0u;
  std::unordered_map<MeshKey, std::uint32_t, MeshKeyHash> mesh_index;
  std::vector<BlasJob> jobs;
  struct InstanceSource {
    std::uint32_t blas = 0u;
    VkDeviceAddress matrix = 0u;  // 0: identity
    std::uint8_t mask = kMaskNormal;
    bool cpu_transform = false;     // the rows below (cloth with the camera view)
    std::array<float, 12> rows = {};  // 3x4, row-major
  };
  std::vector<InstanceSource> instances;
  std::size_t with_matrix = 0u;
  std::unordered_map<std::uint64_t, VkDeviceAddress> addresses;
  const auto address_of = [&](std::uint64_t buffer, std::uint64_t* size) -> VkDeviceAddress {
    const auto game = FindGameBuffer(buffer);
    if (!game.has_value() || !game->addressable) return 0u;
    *size = game->size;
    const auto found = addresses.find(buffer);
    if (found != addresses.end()) return found->second;
    VkBufferDeviceAddressInfo info = {};
    info.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
    info.buffer = FromOpaque<VkBuffer>(buffer);
    const VkDeviceAddress address = g_vk.buffer_address(device, &info);
    addresses.emplace(buffer, address);
    return address;
  };
  // One frame only: the records drawn with the most common matrices buffer and offset (another
  // frame's draws, recorded before this frame's present, use another part of the matrices ring).
  std::unordered_map<std::uint64_t, std::size_t> frame_keys;
  const auto frame_key = [](const DrawRecord& r) {
    return r.matrix_buffer * 0x9E3779B97F4A7C15ull ^ (r.matrix_base + 0x632BE59BD9B4E019ull);
  };
  for (const auto& r : records) {
    if (r.depth_key == main_key && r.matrix_buffer != 0u) ++frame_keys[frame_key(r)];
  }
  std::uint64_t chosen_frame = 0u;
  std::size_t chosen_count = 0u;
  for (const auto& [key, count] : frame_keys) {
    if (count > chosen_count) {
      chosen_frame = key;
      chosen_count = count;
    }
  }
  std::size_t other_frame = 0u;
  std::vector<InstanceInfo> info;
  std::uint64_t triangles = 0u, instance_triangles = 0u, blas_bytes = 0u, scratch_max = 0u;
  bool capped = false;
  std::size_t no_write_records = 0u, blend_write_records = 0u, characters = 0u, camera_space = 0u,
              camera_with_view = 0u;
  // One instance from a record: its object matrix, or for cloth identity or the camera's view.
  const auto add = [&](const DrawRecord& r, bool use_view, std::uint8_t mask, std::uint8_t kind) -> bool {
    VkDeviceAddress matrix_address = 0u;
    if (r.matrix_buffer != 0u) {
      std::uint64_t matrix_size = 0u;
      const VkDeviceAddress base = address_of(r.matrix_buffer, &matrix_size);
      if (base == 0u || r.matrix_offset_bytes + 64u > matrix_size) {
        ++no_address;
        return false;
      }
      matrix_address = base + r.matrix_offset_bytes;
    }
    const MeshKey key = {r.position_buffer, r.vertex_offset_bytes, r.index_buffer, r.index_offset_bytes,
                         r.index_count, r.vertex_stride};
    auto found = mesh_index.find(key);
    if (found == mesh_index.end()) {
      if (capped || jobs.size() >= kMaxBlasCount) {
        capped = true;
        return false;
      }
      std::uint64_t vertex_size = 0u, index_size_bytes = 0u;
      const VkDeviceAddress vertex_address = address_of(r.position_buffer, &vertex_size);
      const VkDeviceAddress index_address = address_of(r.index_buffer, &index_size_bytes);
      if (vertex_address == 0u || index_address == 0u || r.vertex_offset_bytes >= vertex_size
          || r.index_offset_bytes + static_cast<std::uint64_t>(r.index_count) * r.index_size > index_size_bytes) {
        ++no_address;
        return false;
      }
      const std::uint64_t vertices_left = (vertex_size - r.vertex_offset_bytes) / r.vertex_stride;
      if (vertices_left == 0u) {
        ++no_address;
        return false;
      }
      std::uint64_t max_vertex = vertices_left - 1u;
      if (r.index_size == 2u) max_vertex = std::min<std::uint64_t>(max_vertex, 65535u);
      BlasJob job;
      job.geometry.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
      job.geometry.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
      job.geometry.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
      auto& t = job.geometry.geometry.triangles;
      t.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
      t.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
      t.vertexData.deviceAddress = vertex_address + r.vertex_offset_bytes;
      t.vertexStride = r.vertex_stride;
      t.maxVertex = static_cast<std::uint32_t>(max_vertex);
      t.indexType = r.index_size == 2u ? VK_INDEX_TYPE_UINT16 : VK_INDEX_TYPE_UINT32;
      t.indexData.deviceAddress = index_address + r.index_offset_bytes;
      job.range.primitiveCount = r.index_count / 3u;
      VkAccelerationStructureBuildGeometryInfoKHR build = {};
      build.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
      build.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
      job.dynamic = IsCharacter(r) || r.matrix_buffer == 0u;
      job.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR
                  | VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR
                  | (job.dynamic ? VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR : 0u);
      build.flags = job.flags;
      build.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
      build.geometryCount = 1u;
      build.pGeometries = &job.geometry;
      job.sizes.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
      g_vk.as_sizes(device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &build, &job.range.primitiveCount,
                    &job.sizes);
      if (blas_bytes + AlignUp(job.sizes.accelerationStructureSize, kAsAlignment) > kMaxBlasBytes) {
        capped = true;
        return false;
      }
      job.storage_offset = blas_bytes;
      blas_bytes += AlignUp(job.sizes.accelerationStructureSize, kAsAlignment);
      scratch_max = std::max<std::uint64_t>(scratch_max, AlignUp(job.sizes.buildScratchSize, kAsAlignment));
      if (job.dynamic) {
        scratch_max = std::max<std::uint64_t>(scratch_max, AlignUp(job.sizes.updateScratchSize, kAsAlignment));
      }
      triangles += job.range.primitiveCount;
      found = mesh_index.emplace(key, static_cast<std::uint32_t>(jobs.size())).first;
      jobs.push_back(job);
    }
    if (r.cloth) ++cloth;
    if (matrix_address != 0u || use_view) ++with_matrix;
    instance_triangles += r.index_count / 3u;
    InstanceSource source;
    source.blas = found->second;
    source.matrix = matrix_address;
    source.mask = mask;
    if (use_view) {
      source.cpu_transform = true;
      for (std::size_t row = 0u; row < 3u; ++row) {
        for (std::size_t column = 0u; column < 4u; ++column) source.rows[row * 4u + column] = r.view[column * 4u + row];
      }
    }
    instances.push_back(source);
    info.push_back(
        {r.vs_hash, r.index_count / 3u, r.vertex_stride, r.object_index, r.cloth, r.indirect, r.state, kind});
    return true;
  };
  for (const auto& r : records) {
    if (r.depth_key != main_key) continue;
    ++main_view;
    if (r.matrix_buffer != 0u && frame_key(r) != chosen_frame) {
      ++other_frame;
      continue;
    }
    if (!r.has_transform) {
      ++no_transform;
      continue;
    }
    if (r.index_count < 3u || r.vertex_stride < 12u) {
      ++empty;
      continue;
    }
    const bool no_write = (r.state & kStateNoDepthWrite) != 0u && (r.state & kStateDepthEqual) == 0u;
    const bool blend_write = !no_write && (r.state & kStateBlend) != 0u;
    if (no_write) ++no_write_records;
    if (blend_write) ++blend_write_records;
    if (IsCharacter(r)) ++characters;
    if (r.matrix_buffer != 0u) {
      (void)add(r, false, no_write ? kMaskNoWrite : (blend_write ? kMaskBlendWrite : kMaskNormal),
                IsCharacter(r) ? 1u : 0u);
      continue;
    }
    // Cloth (camera space): identity as before, and the camera's view.
    ++camera_space;
    const std::uint8_t identity_mask = no_write ? kMaskClothIdentityNoWrite : kMaskClothIdentity;
    const std::uint8_t view_mask = no_write ? kMaskClothViewNoWrite : kMaskClothView;
    if (!r.has_view) {
      (void)add(r, false, static_cast<std::uint8_t>(identity_mask | view_mask), 2u);
      continue;
    }
    ++camera_with_view;
    (void)add(r, false, identity_mask, 2u);
    (void)add(r, true, view_mask, 3u);
  }
  // Read again at present: the per-draw entries (test 7: never changed) and the position slots
  // (is a slot pointed at another buffer after the draw was recorded?).
  std::size_t reread = 0u, reread_failed = 0u, changed = 0u, slots_checked = 0u, slots_changed = 0u,
              character_slots = 0u, character_slots_changed = 0u;
  std::string changes;
  for (const auto& r : records) {
    if (r.depth_key != main_key || r.entry.buffer == 0u) continue;
    if (r.matrix_buffer != 0u && frame_key(r) != chosen_frame) continue;
    Indices now;
    if (embedded::ReadPersistentlyMappedBufferRange(Opaque(device), r.entry.buffer, r.entry.offset, kEntrySize,
                                                    now.v)) {
      ++reread;
      if (std::memcmp(now.v, r.indices.v, sizeof(now.v)) != 0) ++changed;
    } else {
      ++reread_failed;
    }
    bool fallback = false;
    const auto slot = FindSlot(r.set1, r.indices.position_slot(), &fallback);
    if (!slot.has_value()) continue;
    ++slots_checked;
    const bool character = IsCharacter(r);
    if (character) ++character_slots;
    if (slot->buffer == r.slot_buffer && slot->offset == r.slot_offset) continue;
    ++slots_changed;
    if (character) ++character_slots_changed;
    if (slots_changed <= 3u) {
      changes += std::format("{}{}slot {}: 0x{:X} +{} -> 0x{:X} +{}", slots_changed == 1u ? "" : "; ",
                             character ? "character " : "", r.indices.position_slot(), r.slot_buffer, r.slot_offset,
                             slot->buffer, slot->offset);
    }
  }
  Log(std::format("capture {} read again at present: per-draw entries {} read ({} failed), {} changed; position slots "
                  "{} resolved, {} now point elsewhere (characters {} of {}){}{}",
                  g_capture_count, reread, reread_failed, changed, slots_checked, slots_changed,
                  character_slots_changed, character_slots, changes.empty() ? "" : "; e.g. ", changes));
  std::string head = std::format(
      "capture {}: {} records ({} in the main view {}x{}: {} from another frame ({} frame keys), {} without a "
      "transform, {} without device addresses, {} empty{}); {} instances ({} with the object's matrix, {} cloth with "
      "identity), {:.2f} M triangles drawn; {} distinct meshes, {:.2f} M triangles",
      g_capture_count, total, main_view, g_render_width, g_render_height, other_frame, frame_keys.size(),
      no_transform, no_address, empty, capped ? ", CAPPED" : "", instances.size(), with_matrix, cloth,
      static_cast<double>(instance_triangles) / 1e6, jobs.size(), static_cast<double>(triangles) / 1e6);
  head += std::format(
      "; no-depth-write records {} (left out of A and C), blended with depth writes {} (kept), cloth records {} ({} "
      "with the camera view, {} without), character records {}",
      no_write_records, blend_write_records, camera_space, camera_with_view, camera_space - camera_with_view,
      characters);
  if (instances.size() < kMinInstances) {
    Log(head + std::format("; fewer than {} instances (loading or a transitional frame): skipped, retried in 3 s",
                           kMinInstances));
    return false;
  }
  if (jobs.empty() || instances.empty()) {
    Log(head + "; nothing to build");
    return true;
  }

  // Top-level sizes first, so the shared scratch buffer fits both kinds of build.
  VkAccelerationStructureGeometryKHR tlas_geometry = {};
  tlas_geometry.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
  tlas_geometry.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
  tlas_geometry.geometry.instances.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
  VkAccelerationStructureBuildGeometryInfoKHR tlas_build = {};
  tlas_build.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
  tlas_build.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
  tlas_build.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
  tlas_build.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
  tlas_build.geometryCount = 1u;
  tlas_build.pGeometries = &tlas_geometry;
  const std::uint32_t instance_count = static_cast<std::uint32_t>(instances.size());
  VkAccelerationStructureBuildSizesInfoKHR tlas_sizes = {};
  tlas_sizes.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
  g_vk.as_sizes(device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &tlas_build, &instance_count, &tlas_sizes);

  // Resources.
  auto& b = g_built;
  scratch_max = std::max<std::uint64_t>(scratch_max, AlignUp(tlas_sizes.buildScratchSize, kAsAlignment));
  const std::uint64_t scratch_bytes =
      std::max<std::uint64_t>(scratch_max, std::min<std::uint64_t>(kScratchBatchBytes, AlignUp(scratch_max * 4u, kAsAlignment)));
  const VkBufferUsageFlags as_storage =
      VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
  const VkBufferUsageFlags scratch_usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
  if (!CreateGpuBuffer(device, blas_bytes, as_storage, false, &b.blas_storage, "BLAS storage")
      || !CreateGpuBuffer(device, scratch_bytes + kAsAlignment, scratch_usage, false, &b.scratch, "scratch")
      || !CreateGpuBuffer(device, instances.size() * sizeof(VkAccelerationStructureInstanceKHR),
                          VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR
                              | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                          true, &b.instances, "instances")
      || !CreateGpuBuffer(device, 16u + instances.size() * 16u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, &b.jobs,
                          "transform jobs")
      || !CreateGpuBuffer(device, static_cast<VkDeviceSize>(g_render_width) * g_render_height * 16u,
                          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, &b.pixels, "pixels")
      || !CreateGpuBuffer(device, instances.size() * 8u,
                          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, &b.culprits,
                          "culprits")) {
    DestroyBuilt(device);
    Log(head + "; resources failed");
    return true;
  }
  b.info = std::move(info);
  b.width = g_render_width;
  b.height = g_render_height;
  {
    // The trace's own copy of the parameters, with the instance count.
    std::array<float, 16> params = {};
    std::memcpy(params.data(), o.params.mapped, sizeof(params));
    params[12] = static_cast<float>(instances.size());
    std::memcpy(o.trace_params.mapped, params.data(), sizeof(params));
  }
  b.blas.assign(jobs.size(), VK_NULL_HANDLE);
  std::vector<VkDeviceAddress> blas_addresses(jobs.size(), 0u);
  for (std::size_t i = 0u; i < jobs.size(); ++i) {
    VkAccelerationStructureCreateInfoKHR info = {};
    info.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
    info.buffer = b.blas_storage.buffer;
    info.offset = jobs[i].storage_offset;
    info.size = jobs[i].sizes.accelerationStructureSize;
    info.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    if (g_vk.create_as(device, &info, nullptr, &b.blas[i]) != VK_SUCCESS) {
      DestroyBuilt(device);
      Log(head + "; creating a bottom-level structure failed");
      return true;
    }
    VkAccelerationStructureDeviceAddressInfoKHR address = {};
    address.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR;
    address.accelerationStructure = b.blas[i];
    blas_addresses[i] = g_vk.as_address(device, &address);
  }
  {
    VkQueryPoolCreateInfo compacted = {};
    compacted.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    compacted.queryType = VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR;
    compacted.queryCount = static_cast<std::uint32_t>(jobs.size());
    if (g_vk.cmd_write_as_properties == nullptr
        || g_vk.create_query_pool(device, &compacted, nullptr, &b.compacted) != VK_SUCCESS) {
      b.compacted = VK_NULL_HANDLE;  // measured only when it works
    }
  }
  b.blas_bytes = blas_bytes;
  // Scratch addresses must be multiples of 128 (minAccelerationStructureScratchOffsetAlignment).
  const VkDeviceAddress scratch_base = AlignUp(b.scratch.address, kAsAlignment);
  // Instances: identity transforms here; the instances shader writes each object's
  // _mModelView (read from the game's matrices on the GPU) over them before the top-level build.
  auto* instance_data = static_cast<VkAccelerationStructureInstanceKHR*>(b.instances.mapped);
  auto* job_data = static_cast<std::uint8_t*>(b.jobs.mapped);
  const std::uint32_t job_count = static_cast<std::uint32_t>(instances.size());
  std::memset(job_data, 0, 16u);
  std::memcpy(job_data, &job_count, sizeof(job_count));
  for (std::size_t i = 0u; i < instances.size(); ++i) {
    VkAccelerationStructureInstanceKHR instance = {};
    if (instances[i].cpu_transform) {
      for (std::size_t row = 0u; row < 3u; ++row) {
        for (std::size_t column = 0u; column < 4u; ++column) {
          instance.transform.matrix[row][column] = instances[i].rows[row * 4u + column];
        }
      }
    } else {
      instance.transform.matrix[0][0] = 1.f;
      instance.transform.matrix[1][1] = 1.f;
      instance.transform.matrix[2][2] = 1.f;
    }
    instance.instanceCustomIndex = static_cast<std::uint32_t>(i & 0xFFFFFFu);
    instance.mask = instances[i].mask;
    instance.instanceShaderBindingTableRecordOffset = 0u;
    instance.flags = 0u;  // facing culling allowed (Dec 5 2026; only RTAO's rays ask for it, see detroit_ao_rt AoRayFlags)
    instance.accelerationStructureReference = blas_addresses[instances[i].blas];
    instance_data[i] = instance;
    const std::uint64_t matrix = instances[i].matrix;
    const std::uint32_t target = static_cast<std::uint32_t>(i);
    const std::uint32_t flags = 0u;
    std::memcpy(job_data + 16u + i * 16u, &matrix, 8u);
    std::memcpy(job_data + 16u + i * 16u + 8u, &target, 4u);
    std::memcpy(job_data + 16u + i * 16u + 12u, &flags, 4u);
  }
  {
    VkDescriptorBufferInfo jobs_info = {b.jobs.buffer, 0u, b.jobs.size};
    VkDescriptorBufferInfo instances_info = {b.instances.buffer, 0u, b.instances.size};
    std::array<VkWriteDescriptorSet, 2> writes = {};
    for (std::uint32_t i = 0u; i < 2u; ++i) {
      writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      writes[i].dstSet = o.instances_set;
      writes[i].dstBinding = i;
      writes[i].descriptorCount = 1u;
      writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    }
    writes[0].pBufferInfo = &jobs_info;
    writes[1].pBufferInfo = &instances_info;
    g_vk.update_descriptor_sets(device, 2u, writes.data(), 0u, nullptr);
  }
  tlas_geometry.geometry.instances.data.deviceAddress = b.instances.address;
  if (!CreateGpuBuffer(device, tlas_sizes.accelerationStructureSize, as_storage, false, &b.tlas_storage,
                       "TLAS storage")) {
    DestroyBuilt(device);
    Log(head + "; top-level resources failed");
    return true;
  }
  VkAccelerationStructureCreateInfoKHR tlas_info = {};
  tlas_info.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
  tlas_info.buffer = b.tlas_storage.buffer;
  tlas_info.size = tlas_sizes.accelerationStructureSize;
  tlas_info.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
  if (g_vk.create_as(device, &tlas_info, nullptr, &b.tlas) != VK_SUCCESS) {
    DestroyBuilt(device);
    Log(head + "; creating the top-level structure failed");
    return true;
  }

  // Descriptors for the trace.
  VkWriteDescriptorSetAccelerationStructureKHR as_write = {};
  as_write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR;
  as_write.accelerationStructureCount = 1u;
  as_write.pAccelerationStructures = &b.tlas;
  VkDescriptorImageInfo view_z = {VK_NULL_HANDLE, o.view_z_view, VK_IMAGE_LAYOUT_GENERAL};
  VkDescriptorBufferInfo counters = {o.counters.buffer, 0u, o.counters.size};
  VkDescriptorBufferInfo params = {o.trace_params.buffer, 0u, o.trace_params.size};
  VkDescriptorBufferInfo pixels = {b.pixels.buffer, 0u, b.pixels.size};
  VkDescriptorBufferInfo culprits = {b.culprits.buffer, 0u, b.culprits.size};
  std::array<VkWriteDescriptorSet, 6> writes = {};
  for (std::uint32_t i = 0u; i < 6u; ++i) {
    writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[i].dstSet = o.trace_set;
    writes[i].dstBinding = i;
    writes[i].descriptorCount = 1u;
  }
  writes[0].descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
  writes[0].pNext = &as_write;
  writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
  writes[1].pImageInfo = &view_z;
  writes[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  writes[2].pBufferInfo = &counters;
  writes[3].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
  writes[3].pBufferInfo = &params;
  writes[4].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  writes[4].pBufferInfo = &pixels;
  writes[5].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  writes[5].pBufferInfo = &culprits;
  g_vk.update_descriptor_sets(device, static_cast<std::uint32_t>(writes.size()), writes.data(), 0u, nullptr);

  // Command buffer on the present queue's family.
  const std::uint32_t family = QueueFamilyOf(device, queue);
  if (family == UINT32_MAX) {
    DestroyBuilt(device);
    Log(head + "; the present queue's family was not found");
    return true;
  }
  if (o.command_pool == VK_NULL_HANDLE || o.command_family != family) {
    VkCommandPoolCreateInfo pool = {};
    pool.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pool.queueFamilyIndex = family;
    if (g_vk.create_command_pool(device, &pool, nullptr, &o.command_pool) != VK_SUCCESS) {
      DestroyBuilt(device);
      Log(head + "; command pool failed");
      return true;
    }
    VkCommandBufferAllocateInfo allocate = {};
    allocate.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    allocate.commandPool = o.command_pool;
    allocate.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocate.commandBufferCount = 1u;
    if (g_set_loader_data == nullptr
        || g_vk.allocate_command_buffers(device, &allocate, &o.command_buffer) != VK_SUCCESS) {
      DestroyBuilt(device);
      Log(head + "; command buffer failed (or no loader callback)");
      return true;
    }
    // As the loader does for the game's own command buffers (without this, ReShade's
    // functions cannot find the command buffer's device: test 4 crashed there).
    if (g_set_loader_data(device, o.command_buffer) != VK_SUCCESS) {
      DestroyBuilt(device);
      o.command_buffer = VK_NULL_HANDLE;
      Log(head + "; the loader's data could not be written into the command buffer");
      return true;
    }
    o.command_family = family;
  }
  g_vk.reset_command_pool(device, o.command_pool, 0u);
  VkCommandBufferBeginInfo begin = {};
  begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  VkCommandBuffer cb = o.command_buffer;
  if (g_vk.begin_command_buffer(cb, &begin) != VK_SUCCESS) {
    DestroyBuilt(device);
    Log(head + "; begin failed");
    return true;
  }
  g_vk.cmd_reset_query_pool(cb, o.queries, 0u, kTimestamps);
  if (b.compacted != VK_NULL_HANDLE) {
    g_vk.cmd_reset_query_pool(cb, b.compacted, 0u, static_cast<std::uint32_t>(jobs.size()));
  }
  // The frame's work (positions, skinning, the depth conversion at the TAA prepare) is done.
  Barrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_WRITE_BIT,
          VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
          VK_ACCESS_MEMORY_READ_BIT);
  g_vk.cmd_timestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, o.queries, 0u);
  // Bottom-level builds, in batches that share the scratch buffer.
  std::vector<VkAccelerationStructureBuildGeometryInfoKHR> infos;
  std::vector<const VkAccelerationStructureBuildRangeInfoKHR*> ranges;
  std::uint64_t scratch_used = 0u;
  std::uint32_t batches = 0u;
  const auto flush = [&]() {
    if (infos.empty()) return;
    g_vk.cmd_build_as(cb, static_cast<std::uint32_t>(infos.size()), infos.data(), ranges.data());
    Barrier(cb, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
            VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
            VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
            VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR);
    infos.clear();
    ranges.clear();
    scratch_used = 0u;
    ++batches;
  };
  infos.reserve(jobs.size());
  ranges.reserve(jobs.size());
  for (std::size_t i = 0u; i < jobs.size(); ++i) {
    const std::uint64_t need = AlignUp(jobs[i].sizes.buildScratchSize, kAsAlignment);
    if (scratch_used + need > scratch_bytes) flush();
    VkAccelerationStructureBuildGeometryInfoKHR build = {};
    build.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    build.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    build.flags = jobs[i].flags;
    build.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    build.dstAccelerationStructure = b.blas[i];
    build.geometryCount = 1u;
    build.pGeometries = &jobs[i].geometry;
    build.scratchData.deviceAddress = scratch_base + scratch_used;
    scratch_used += need;
    infos.push_back(build);
    ranges.push_back(&jobs[i].range);
  }
  flush();
  g_vk.cmd_timestamp(cb, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, o.queries, 1u);
  // Refit of the moving meshes in place, as a real feature would do every frame (same positions
  // here, so the result is unchanged; this measures its cost).
  for (std::size_t i = 0u; i < jobs.size(); ++i) {
    if (!jobs[i].dynamic) continue;
    const std::uint64_t need = AlignUp(jobs[i].sizes.updateScratchSize, kAsAlignment);
    if (scratch_used + need > scratch_bytes) flush();
    VkAccelerationStructureBuildGeometryInfoKHR build = {};
    build.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    build.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    build.flags = jobs[i].flags;
    build.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR;
    build.srcAccelerationStructure = b.blas[i];
    build.dstAccelerationStructure = b.blas[i];
    build.geometryCount = 1u;
    build.pGeometries = &jobs[i].geometry;
    build.scratchData.deviceAddress = scratch_base + scratch_used;
    scratch_used += need;
    infos.push_back(build);
    ranges.push_back(&jobs[i].range);
    ++b.dynamic_blas;
    b.dynamic_triangles += jobs[i].range.primitiveCount;
  }
  flush();
  g_vk.cmd_timestamp(cb, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, o.queries, 2u);
  if (b.compacted != VK_NULL_HANDLE) {
    g_vk.cmd_write_as_properties(cb, static_cast<std::uint32_t>(b.blas.size()), b.blas.data(),
                                 VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR, b.compacted, 0u);
  }
  // Transforms from the game's matrices (written by this frame), then the top-level build reads them.
  g_vk.cmd_bind_pipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, o.instances_pipeline);
  g_vk.cmd_bind_sets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, o.instances_pipeline_layout, 0u, 1u, &o.instances_set, 0u,
                     nullptr);
  g_vk.cmd_dispatch(cb, (job_count + 63u) / 64u, 1u, 1u);
  Barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
          VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
          VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR);
  // Top level.
  tlas_build.dstAccelerationStructure = b.tlas;
  tlas_build.scratchData.deviceAddress = scratch_base;
  VkAccelerationStructureBuildRangeInfoKHR tlas_range = {};
  tlas_range.primitiveCount = instance_count;
  const VkAccelerationStructureBuildRangeInfoKHR* tlas_ranges = &tlas_range;
  g_vk.cmd_build_as(cb, 1u, &tlas_build, &tlas_ranges);
  g_vk.cmd_timestamp(cb, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, o.queries, 3u);
  // One ray per pixel without counting (counts[31] = 1 tells the shader), for a clean trace time.
  g_vk.cmd_fill_buffer(cb, o.counters.buffer, 0u, VK_WHOLE_SIZE, 0u);
  g_vk.cmd_fill_buffer(cb, b.culprits.buffer, 0u, VK_WHOLE_SIZE, 0u);
  Barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
          VK_ACCESS_TRANSFER_WRITE_BIT);
  g_vk.cmd_fill_buffer(cb, o.counters.buffer, 124u, 4u, 1u);
  Barrier(cb, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR | VK_PIPELINE_STAGE_TRANSFER_BIT,
          VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR | VK_ACCESS_TRANSFER_WRITE_BIT,
          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
          VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
  g_vk.cmd_bind_pipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, o.trace_pipeline);
  g_vk.cmd_bind_sets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, o.trace_pipeline_layout, 0u, 1u, &o.trace_set, 0u, nullptr);
  g_vk.cmd_dispatch(cb, (g_render_width + 7u) / 8u, (g_render_height + 7u) / 8u, 1u);
  g_vk.cmd_timestamp(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, o.queries, 4u);
  // The coverage test (four variants, counting).
  Barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
          VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
  g_vk.cmd_fill_buffer(cb, o.counters.buffer, 0u, VK_WHOLE_SIZE, 0u);
  Barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
          VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
          VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
  g_vk.cmd_dispatch(cb, (g_render_width + 7u) / 8u, (g_render_height + 7u) / 8u, 1u);
  Barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
          VK_ACCESS_TRANSFER_READ_BIT);
  VkBufferCopy copy = {0u, 0u, 128u};
  g_vk.cmd_copy_buffer(cb, o.counters.buffer, o.readback.buffer, 1u, &copy);
  g_vk.cmd_timestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, o.queries, 5u);
  Barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
          VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT,
          VK_ACCESS_HOST_READ_BIT);
  if (g_vk.end_command_buffer(cb) != VK_SUCCESS) {
    DestroyBuilt(device);
    Log(head + "; end failed");
    return true;
  }
  g_vk.reset_fences(device, 1u, &o.fence);
  VkSubmitInfo submit = {};
  submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  submit.commandBufferCount = 1u;
  submit.pCommandBuffers = &cb;
  const VkResult submitted = g_vk.queue_submit(queue, 1u, &submit, o.fence);
  if (submitted != VK_SUCCESS) {
    DestroyBuilt(device);
    Log(head + std::format("; submit failed ({})", static_cast<int>(submitted)));
    return true;
  }
  b.submitted_ms = NowMs();
  b.summary = head + std::format("; {} build batches, BLAS {:.1f} MB before compaction, scratch {:.1f} MB, TLAS {:.2f} MB",
                                 batches, static_cast<double>(blas_bytes) / 1048576.0,
                                 static_cast<double>(b.scratch.size) / 1048576.0,
                                 static_cast<double>(tlas_sizes.accelerationStructureSize) / 1048576.0);
  g_stage = Stage::kPending;
  return true;
}

// The instances hit most often in front of (and behind) the game's surface. Under g_capture_mutex,
// after the capture's fence.
void LogCulprits() {
  const auto& b = g_built;
  const std::size_t count = b.info.size();
  if (count == 0u || b.culprits.mapped == nullptr || b.instances.mapped == nullptr) return;
  const auto* hits = static_cast<const std::uint32_t*>(b.culprits.mapped);
  const auto* instances = static_cast<const VkAccelerationStructureInstanceKHR*>(b.instances.mapped);
  for (int side = 0; side < 2; ++side) {
    std::vector<std::pair<std::uint32_t, std::uint32_t>> ranked;  // (hits, instance)
    for (std::size_t i = 0u; i < count; ++i) {
      const std::uint32_t n = hits[side * count + i];
      if (n != 0u) ranked.emplace_back(n, static_cast<std::uint32_t>(i));
    }
    std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b2) { return a.first > b2.first; });
    std::string text;
    for (std::size_t k = 0u; k < ranked.size() && k < (side == 0 ? 8u : 5u); ++k) {
      const auto i = ranked[k].second;
      const auto& m = instances[i].transform.matrix;
      const float scale = std::sqrt(m[0][0] * m[0][0] + m[1][0] * m[1][0] + m[2][0] * m[2][0]);
      const auto& n = b.info[i];
      std::string flags;
      if ((n.state & kStateKnown) == 0u) flags += ", state unknown";
      if ((n.state & kStateBlend) != 0u) flags += ", blend";
      if ((n.state & kStateNoDepthWrite) != 0u) flags += ", no depth write";
      if ((n.state & kStateDepthEqual) != 0u) flags += ", depth equal";
      constexpr std::array<const char*, 4> kKinds = {"", ", character", ", cloth (identity)",
                                                     ", cloth (camera view)"};
      flags += kKinds[std::min<std::size_t>(n.kind, 3u)];
      text += std::format(
          "{}#{} {} px: vs 0x{:08X}, {} triangles, stride {}{}{}{}, object {}, at ({:.1f}, {:.1f}, {:.1f}) scale {:.2f}",
          k == 0u ? "" : "; ", i, ranked[k].first, n.vs_hash, n.triangles, n.stride, n.cloth ? ", cloth" : "",
          n.indirect ? ", indirect" : "", flags, n.object, m[0][3], m[1][3], m[2][3], scale);
    }
    Log(std::format("capture {} objects hit most by variant-A rays {} the game's surface: {}", g_capture_count,
                    side == 0 ? "in front of" : "behind",
                    text.empty() ? std::string("none") : text));
  }
}

// game distance | ray distance | match map, side by side, as a 24-bit BMP next to the game.
void WriteCapturePicture() {
  const auto& b = g_built;
  if (b.pixels.mapped == nullptr || b.width == 0u || b.height == 0u) return;
  struct Pixel {
    float game_z;
    float ray_z;
    std::uint32_t kind;
    std::uint32_t instance;
  };
  const auto* pixels = static_cast<const Pixel*>(b.pixels.mapped);
  const std::uint32_t width = b.width * 3u;
  const std::uint32_t height = b.height;
  const std::uint32_t row_bytes = (width * 3u + 3u) & ~3u;
  std::vector<std::uint8_t> file(54u + static_cast<std::size_t>(row_bytes) * height, 0u);
  const auto put32 = [&file](std::size_t at, std::uint32_t v) { std::memcpy(file.data() + at, &v, 4u); };
  const auto put16 = [&file](std::size_t at, std::uint16_t v) { std::memcpy(file.data() + at, &v, 2u); };
  file[0] = 'B';
  file[1] = 'M';
  put32(2u, static_cast<std::uint32_t>(file.size()));
  put32(10u, 54u);
  put32(14u, 40u);
  put32(18u, width);
  put32(22u, static_cast<std::uint32_t>(-static_cast<std::int32_t>(height)));  // top-down rows
  put16(26u, 1u);
  put16(28u, 24u);
  put32(34u, static_cast<std::uint32_t>(row_bytes * height));
  const auto gray = [](float z) -> std::uint8_t {
    if (!(z > 0.f)) return 0u;
    const float v = std::log2(1.f + z) / std::log2(1.f + 200.f);
    return static_cast<std::uint8_t>(255.f * std::clamp(1.f - v, 0.f, 1.f));
  };
  // B, G, R per kind: within 1% green, within 5% yellow-green, nearer red, farther blue, no hit magenta,
  // sky dark grey, sky with a hit orange.
  constexpr std::array<std::array<std::uint8_t, 3>, 7> kColors = {{
      {0u, 190u, 0u}, {0u, 200u, 150u}, {0u, 0u, 230u}, {255u, 90u, 0u}, {255u, 0u, 255u}, {60u, 60u, 60u},
      {0u, 140u, 255u}}};
  for (std::uint32_t y = 0u; y < height; ++y) {
    std::uint8_t* row = file.data() + 54u + static_cast<std::size_t>(y) * row_bytes;
    for (std::uint32_t x = 0u; x < b.width; ++x) {
      const Pixel& p = pixels[static_cast<std::size_t>(y) * b.width + x];
      const std::uint8_t g = gray(p.game_z);
      const std::uint8_t r = gray(p.ray_z);
      std::uint8_t* a = row + static_cast<std::size_t>(x) * 3u;
      std::uint8_t* c2 = row + static_cast<std::size_t>(b.width + x) * 3u;
      std::uint8_t* d = row + static_cast<std::size_t>(2u * b.width + x) * 3u;
      if (p.game_z > 0.f) {
        a[0] = a[1] = a[2] = g;
      } else {
        a[0] = 90u;  // sky: dark blue
      }
      c2[0] = c2[1] = c2[2] = r;
      const auto& color = kColors[std::min<std::uint32_t>(p.kind, 6u)];
      d[0] = color[0];
      d[1] = color[1];
      d[2] = color[2];
    }
  }
  wchar_t exe[MAX_PATH] = {};
  if (GetModuleFileNameW(nullptr, exe, MAX_PATH) == 0u) return;
  std::wstring path(exe);
  const auto slash = path.find_last_of(L"\\/");
  if (slash == std::wstring::npos) return;
  path.resize(slash + 1u);
  path += std::format(L"rt-poc-capture-{}.bmp", g_capture_count);
  const HANDLE handle = CreateFileW(path.c_str(), GENERIC_WRITE, 0u, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (handle == INVALID_HANDLE_VALUE) return;
  DWORD written = 0u;
  const BOOL ok = WriteFile(handle, file.data(), static_cast<DWORD>(file.size()), &written, nullptr);
  CloseHandle(handle);
  Log(std::format("capture {} picture {} (game distance | ray distance | match: green within 1%, yellow-green within "
                  "5%, red in front, blue behind, magenta no hit)",
                  g_capture_count, ok != FALSE ? "saved as rt-poc-capture-" + std::to_string(g_capture_count) + ".bmp"
                                               : std::string("could not be written")));
}

// Logs and frees a submitted capture once the GPU is done. Under g_capture_mutex.
void PollCapture(VkDevice device) {
  auto& o = g_objects;
  const VkResult status = g_vk.fence_status(device, o.fence);
  if (status == VK_NOT_READY) {
    if (NowMs() - g_built.submitted_ms > 15000u && g_built.submitted_ms != 0u) {
      Log("capture result not ready after 15 s; giving up on it (resources kept)");
      g_built.submitted_ms = 0u;
      g_stage = Stage::kIdle;
    }
    return;
  }
  if (status != VK_SUCCESS) {
    Log(std::format("capture fence status {} (device lost?)", static_cast<int>(status)));
    g_stage = Stage::kIdle;
    return;
  }
  std::array<std::uint64_t, kTimestamps> stamps = {};
  const VkResult query = g_vk.query_results(device, o.queries, 0u, kTimestamps, sizeof(stamps), stamps.data(),
                                            sizeof(std::uint64_t), VK_QUERY_RESULT_64_BIT);
  std::array<std::uint32_t, 32> c = {};
  std::memcpy(c.data(), o.readback.mapped, sizeof(c));
  const auto ms = [&](int a, int b2) {
    return query == VK_SUCCESS ? static_cast<double>(stamps[b2] - stamps[a]) * g_timestamp_period_ns / 1e6 : -1.0;
  };
  const double pixels = std::max(1.0, static_cast<double>(c[0] - c[1]));
  const auto pct = [&](std::uint32_t v) { return 100.0 * static_cast<double>(v) / pixels; };
  Log(g_built.summary);
  std::string compacted = "not measured";
  if (g_built.compacted != VK_NULL_HANDLE && !g_built.blas.empty()) {
    std::vector<std::uint64_t> sizes(g_built.blas.size(), 0u);
    if (g_vk.query_results(device, g_built.compacted, 0u, static_cast<std::uint32_t>(sizes.size()),
                           sizes.size() * sizeof(std::uint64_t), sizes.data(), sizeof(std::uint64_t),
                           VK_QUERY_RESULT_64_BIT)
        == VK_SUCCESS) {
      std::uint64_t total = 0u;
      for (const auto size : sizes) total += AlignUp(size, kAsAlignment);
      compacted = std::format("{:.1f} MB ({:.0f}% of {:.1f} MB)", static_cast<double>(total) / 1048576.0,
                              g_built.blas_bytes != 0u ? 100.0 * static_cast<double>(total) / g_built.blas_bytes : 0.0,
                              static_cast<double>(g_built.blas_bytes) / 1048576.0);
    }
  }
  Log(std::format(
      "capture {} GPU: bottom-level builds {:.2f} ms, refit of the {} moving meshes ({:.2f} M triangles) {:.2f} ms, "
      "top level {:.2f} ms, one ray per pixel without counting {:.2f} ms, coverage test (4 variants, counting) {:.2f} "
      "ms; bottom level after compaction {}",
      g_capture_count, ms(0, 1), g_built.dynamic_blas, static_cast<double>(g_built.dynamic_triangles) / 1e6, ms(1, 2),
      ms(2, 3), ms(3, 4), ms(4, 5), compacted));
  constexpr std::array<const char*, 4> kVariants = {
      "A (no-depth-write left out, cloth with the camera view)", "B (everything, cloth identity: as test 6)",
      "C (no-depth-write left out only)", "D (cloth with the camera view only)"};
  for (std::uint32_t v = 0u; v < 4u; ++v) {
    const std::uint32_t base = 2u + 5u * v;
    Log(std::format(
        "capture {} coverage {}: {} pixels, {} sky; within 1% {:.1f}%, within 5% {:.1f}%, nearer {:.1f}%, farther "
        "{:.1f}%, no hit {:.1f}%",
        g_capture_count, kVariants[v], c[0], c[1], pct(c[base]), pct(c[base + 1u]), pct(c[base + 2u]),
        pct(c[base + 3u]), pct(c[base + 4u])));
  }
  LogCulprits();
  WriteCapturePicture();
  DestroyBuilt(device);
  g_stage = Stage::kIdle;
}

void LogRecordSummary(std::size_t records, double cpu_ms) {
  const auto get = [](const std::atomic<std::uint64_t>& v) { return v.load(std::memory_order_relaxed); };
  std::string failures;
  for (std::uint32_t f = 0u; f < kFailureCount; ++f) {
    const auto n = g_counters.failures[f].load(std::memory_order_relaxed);
    if (n == 0u) continue;
    if (!failures.empty()) failures += ", ";
    failures += std::format("{} {}", kFailureNames[f], n);
  }
  Log(std::format(
      "capture {} frame: world draws {} direct + {} indirect calls ({} meshes); {} records; cloth {} (camera view "
      "found {}, missing {}); slot from another "
      "set {}; failures: {}; CPU {:.1f} ms; game buffers made addressable {} (fallbacks {}), memory allocations flagged "
      "{} (fallbacks {}); world pipelines {}: see-through {} (blend {}, no depth write {}, depth equal {}, state "
      "unknown {})",
      g_capture_count, get(g_counters.direct), get(g_counters.indirect_calls), get(g_counters.indirect_meshes), records,
      get(g_counters.cloth), get(g_counters.view_found), get(g_counters.view_missing), get(g_counters.slot_fallback), failures.empty() ? std::string("none") : failures, cpu_ms,
      g_buffers_flagged.load(), g_buffer_flag_fallbacks.load(), g_memory_flagged.load(),
      g_memory_flag_fallbacks.load(), g_world_pipelines.load(), g_state_see_through.load(), g_state_blend.load(),
      g_state_no_depth_write.load(), g_state_equal.load(), g_state_unknown.load()));
}

