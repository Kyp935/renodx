// Reading the game's data: mapped per-draw reads, Vulkan functions, layout and descriptor tracking, buffer addresses, pipelines.
// Part of rt_poc.cpp: included at its original place inside it (rebuild Phase 2, Dec 11 2026: the code
// was moved unchanged, in the same order; not a standalone header).

// ---- Reading the game's mapped per-draw data (Dec 8 2026, speed) ---------------------------------------------------
// The game's per-draw entries are in host-visible memory mapped write-combined (or video memory seen through the PCI
// BAR): ordinary CPU loads from it are uncached, each one a separate trip over the bus. Streaming loads (MOVNTDQA)
// fetch a whole 64-byte line once. The two ways alternate per read and are timed (cycles) until each has 4,000
// samples; the faster one is then used for every read (log line "mapped reads").
std::atomic<std::uint64_t> g_mapped_read_cycles[2] = {}, g_mapped_read_count[2] = {};
std::atomic<int> g_mapped_read_choice{-1};  // -1 = still measuring, 0 = plain loads, 1 = streaming loads

__attribute__((target("sse4.1"))) void StreamingCopy(void* destination, const std::uint8_t* source, std::size_t bytes) {
  auto* out = static_cast<std::uint8_t*>(destination);
  // Streaming load buffers are not kept coherent with later writes (Intel's SSE4.1 streaming load guide): a fence
  // first, so a line read for an earlier draw is fetched again now that the game may have written it.
  _mm_mfence();
  for (std::size_t i = 0u; i < bytes; i += 16u) {
    const __m128i v = _mm_stream_load_si128(reinterpret_cast<__m128i*>(const_cast<std::uint8_t*>(source + i)));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out + i), v);
  }
}

[[nodiscard]] bool HasSse41() {
  static const bool has = [] {
    int info[4] = {};
    __cpuid(info, 1);
    return (info[2] & (1 << 19)) != 0;
  }();
  return has;
}

void ReadMapped(void* destination, const std::uint8_t* source, std::size_t bytes) {
  if ((reinterpret_cast<std::uintptr_t>(source) & 15u) != 0u || (bytes & 15u) != 0u || !HasSse41()) {
    std::memcpy(destination, source, bytes);
    return;
  }
  const int choice = g_mapped_read_choice.load(std::memory_order_relaxed);
  if (choice >= 0) {
    if (choice == 1) {
      StreamingCopy(destination, source, bytes);
    } else {
      std::memcpy(destination, source, bytes);
    }
    return;
  }
  thread_local std::uint32_t turn = 0u;
  const int way = static_cast<int>(++turn & 1u);
  _mm_lfence();
  const std::uint64_t start = __rdtsc();
  if (way == 1) {
    StreamingCopy(destination, source, bytes);
  } else {
    std::memcpy(destination, source, bytes);
  }
  _mm_lfence();
  const std::uint64_t cycles = __rdtsc() - start;
  g_mapped_read_cycles[way].fetch_add(cycles, std::memory_order_relaxed);
  const std::uint64_t count = g_mapped_read_count[way].fetch_add(1u, std::memory_order_relaxed) + 1u;
  if (count >= 4000u && g_mapped_read_count[1 - way].load(std::memory_order_relaxed) >= 4000u) {
    const double plain = static_cast<double>(g_mapped_read_cycles[0].load()) / static_cast<double>(g_mapped_read_count[0].load());
    const double streaming =
        static_cast<double>(g_mapped_read_cycles[1].load()) / static_cast<double>(g_mapped_read_count[1].load());
    int expected = -1;
    g_mapped_read_choice.compare_exchange_strong(expected, streaming < plain * 0.9 ? 1 : 0);
  }
}

template <std::size_t Size>
std::vector<std::uint32_t> ToWords(const std::uint8_t (&bytes)[Size]) {
  std::vector<std::uint32_t> words(Size / 4u);
  std::memcpy(words.data(), bytes, words.size() * 4u);
  return words;
}

// ---- Vulkan functions (ReShade's, so ReShade sees everything) ----------------------------------
struct VulkanFunctions {
  PFN_vkCreateBuffer create_buffer = nullptr;
  PFN_vkDestroyBuffer destroy_buffer = nullptr;
  PFN_vkGetBufferMemoryRequirements buffer_requirements = nullptr;
  PFN_vkAllocateMemory allocate_memory = nullptr;
  PFN_vkFreeMemory free_memory = nullptr;
  PFN_vkBindBufferMemory bind_buffer_memory = nullptr;
  PFN_vkMapMemory map_memory = nullptr;
  PFN_vkGetBufferDeviceAddress buffer_address = nullptr;
  PFN_vkCreateImage create_image = nullptr;
  PFN_vkDestroyImage destroy_image = nullptr;
  PFN_vkGetImageMemoryRequirements image_requirements = nullptr;
  PFN_vkBindImageMemory bind_image_memory = nullptr;
  PFN_vkCreateImageView create_image_view = nullptr;
  PFN_vkDestroyImageView destroy_image_view = nullptr;
  PFN_vkCreateSampler create_sampler = nullptr;
  PFN_vkCreateShaderModule create_shader_module = nullptr;
  PFN_vkDestroyShaderModule destroy_shader_module = nullptr;
  PFN_vkCreateDescriptorSetLayout create_set_layout = nullptr;
  PFN_vkCreatePipelineLayout create_pipeline_layout = nullptr;
  PFN_vkDestroyPipelineLayout destroy_pipeline_layout = nullptr;      // in-shader glass (Dec 12 2026)
  PFN_vkCreateGraphicsPipelines create_graphics_pipelines = nullptr;  // in-shader glass (Dec 12 2026)
  PFN_vkDestroyPipeline destroy_pipeline = nullptr;                   // in-shader glass (Dec 12 2026)
  PFN_vkCreateComputePipelines create_compute_pipelines = nullptr;
  PFN_vkCreateDescriptorPool create_descriptor_pool = nullptr;
  PFN_vkAllocateDescriptorSets allocate_descriptor_sets = nullptr;
  PFN_vkFreeDescriptorSets free_descriptor_sets = nullptr;          // set lifetime hooks (RT review 2, Dec 9 2026)
  PFN_vkResetDescriptorPool reset_descriptor_pool = nullptr;
  PFN_vkDestroyDescriptorPool destroy_descriptor_pool = nullptr;
  PFN_vkUpdateDescriptorSets update_descriptor_sets = nullptr;
  PFN_vkCreateQueryPool create_query_pool = nullptr;
  PFN_vkDestroyQueryPool destroy_query_pool = nullptr;
  PFN_vkCmdWriteAccelerationStructuresPropertiesKHR cmd_write_as_properties = nullptr;
  PFN_vkGetQueryPoolResults query_results = nullptr;
  PFN_vkCreateCommandPool create_command_pool = nullptr;
  PFN_vkAllocateCommandBuffers allocate_command_buffers = nullptr;
  PFN_vkResetCommandPool reset_command_pool = nullptr;
  PFN_vkBeginCommandBuffer begin_command_buffer = nullptr;
  PFN_vkEndCommandBuffer end_command_buffer = nullptr;
  PFN_vkCreateFence create_fence = nullptr;
  PFN_vkGetFenceStatus fence_status = nullptr;
  PFN_vkResetFences reset_fences = nullptr;
  PFN_vkQueueSubmit queue_submit = nullptr;
  PFN_vkCreateSemaphore create_semaphore = nullptr;    // the RTAO-done semaphore (Dec 5 2026, AoDoneSignal)
  PFN_vkDestroySemaphore destroy_semaphore = nullptr;
  PFN_vkQueueWaitIdle queue_wait_idle = nullptr;
  PFN_vkDeviceWaitIdle device_wait_idle = nullptr;  // device destroy (Dec 5 2026 overnight review)
  PFN_vkQueueSubmit2 queue_submit2 = nullptr;
  PFN_vkGetDeviceQueue get_device_queue = nullptr;
  PFN_vkCmdPipelineBarrier cmd_barrier = nullptr;
  PFN_vkCmdBindPipeline cmd_bind_pipeline = nullptr;
  PFN_vkCmdBindDescriptorSets cmd_bind_sets = nullptr;
  PFN_vkCmdDispatch cmd_dispatch = nullptr;
  PFN_vkCmdPushConstants cmd_push_constants = nullptr;
  PFN_vkCmdFillBuffer cmd_fill_buffer = nullptr;
  PFN_vkCmdCopyBuffer cmd_copy_buffer = nullptr;
  PFN_vkCmdResetQueryPool cmd_reset_query_pool = nullptr;
  PFN_vkCmdWriteTimestamp cmd_timestamp = nullptr;
  PFN_vkCreateAccelerationStructureKHR create_as = nullptr;
  PFN_vkDestroyAccelerationStructureKHR destroy_as = nullptr;
  PFN_vkGetAccelerationStructureBuildSizesKHR as_sizes = nullptr;
  PFN_vkCmdBuildAccelerationStructuresKHR cmd_build_as = nullptr;
  PFN_vkGetAccelerationStructureDeviceAddressKHR as_address = nullptr;
  PFN_vkCmdCopyAccelerationStructureKHR cmd_copy_as = nullptr;  // compaction (Dec 1)
};

VulkanFunctions g_vk;
std::atomic<VkDevice> g_device = VK_NULL_HANDLE;
// The loader's callback: dispatchable objects made by a layer (our command buffer) need the
// loader's data written into them, or ReShade cannot find their device (test 4's crash).
PFN_vkSetDeviceLoaderData g_set_loader_data = nullptr;
VkPhysicalDeviceMemoryProperties g_memory_properties = {};
float g_timestamp_period_ns = 1.f;
std::vector<std::pair<std::uint32_t, std::uint32_t>> g_queue_families;  // (family, queue count) of the device
std::atomic<bool> g_ray_tracing_ready = false;
std::atomic<bool> g_buffer_hooks_ready = false;

// ---- Layout tracking (which dynamic offset belongs to binding 52) -------------------------
struct DynamicBinding {
  std::uint32_t binding = 0u;
  std::uint32_t count = 0u;
};

// Cubemap probe (RtPoc=4, log only; see "Cubemap probe" below): the full bindings of the set
// layouts that may be the cubemap pass's set 0 (binding 54, or a descriptor array at binding 4).
struct ProbeBinding {
  std::uint32_t binding = 0u;
  VkDescriptorType type = VK_DESCRIPTOR_TYPE_MAX_ENUM;
  std::uint32_t count = 0u;
  VkShaderStageFlags stages = 0u;
  VkDescriptorBindingFlags flags = 0u;
};

struct ProbeSetLayout {
  VkDescriptorSetLayoutCreateFlags flags = 0u;
  std::vector<ProbeBinding> bindings;  // by binding number
  bool cube = false;                   // the cubemap pass's signature: an array at b4, b25 and b54
  bool cube_at_creation = false;       // ... seen at creation (false: marked at the first cubemap draw)
  std::uint32_t cube_capacity = 0u;    // b4's descriptorCount
};

struct LayoutTracking {
  std::shared_mutex mutex;
  std::unordered_map<std::uint64_t, std::vector<DynamicBinding>> set_layouts;
  std::unordered_map<std::uint64_t, std::vector<std::uint64_t>> pipeline_layouts;
  // Cubemap probe (filled only with RtPoc=4).
  std::unordered_map<std::uint64_t, ProbeSetLayout> probe_sets;
  std::unordered_map<std::uint64_t, std::pair<std::uint32_t, std::uint32_t>> probe_push;  // layout -> (ranges, bytes)
};

LayoutTracking& Layouts() {
  static LayoutTracking tracking;
  return tracking;
}

[[nodiscard]] bool IsDynamicBuffer(VkDescriptorType type) {
  return type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC || type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC;
}

[[nodiscard]] bool IsBufferType(VkDescriptorType type) {
  return type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER || type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
         || IsDynamicBuffer(type);
}

[[nodiscard]] bool IsImageType(VkDescriptorType type) {
  return type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER || type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE
         || type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
}

// Cubemap probe (RtPoc=4): keeps the bindings of set layouts with binding 54 or an array at
// binding 4, and flags the cubemap pass's signature (descriptor array at b4, b25 and b54).
// The cubemap probe's descriptor tracking and 5-s lines: [renodx-preset1] RtPocCubeProbe=1 only
// (they lock on the game's descriptor updates). Cubemap aiming does not need them.
[[nodiscard]] bool CubeProbeLogging() {
  // Dec 11 2026 (rebuild Phase 3 review): research logging, test builds only. Release builds read only player keys,
  // so RtPocCubeProbe was always off there; now the compiler can drop its paths too.
  if constexpr (!renodx::games::detroitbecomehuman::kTestLogs) return false;
  static const bool on = [] {
    float value = 0.f;
    (void)ReadConfig("RtPocCubeProbe", value);
    return value >= 0.5f;
  }();
  return on;
}

void ProbeNoteSetLayout(VkDescriptorSetLayout layout, const VkDescriptorSetLayoutCreateInfo* info) {
  if (!CubeProbeLogging()) return;
  if (info == nullptr || info->pBindings == nullptr || info->bindingCount == 0u) return;
  const VkDescriptorSetLayoutBindingFlagsCreateInfo* binding_flags = nullptr;
  for (auto* p = static_cast<const VkBaseInStructure*>(info->pNext); p != nullptr; p = p->pNext) {
    if (p->sType == VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO) {
      binding_flags = reinterpret_cast<const VkDescriptorSetLayoutBindingFlagsCreateInfo*>(p);
    }
  }
  bool has54 = false, has25 = false, array4 = false;
  std::uint32_t capacity = 0u;
  for (std::uint32_t i = 0u; i < info->bindingCount; ++i) {
    const auto& b = info->pBindings[i];
    if (b.binding == 54u) has54 = true;
    if (b.binding == 25u) has25 = true;
    if (b.binding == 4u && b.descriptorCount > 1u) {
      array4 = true;
      capacity = b.descriptorCount;
    }
  }
  if (!has54 && !array4) return;
  ProbeSetLayout entry;
  entry.flags = info->flags;
  for (std::uint32_t i = 0u; i < info->bindingCount; ++i) {
    const auto& b = info->pBindings[i];
    ProbeBinding pb;
    pb.binding = b.binding;
    pb.type = b.descriptorType;
    pb.count = b.descriptorCount;
    pb.stages = b.stageFlags;
    if (binding_flags != nullptr && binding_flags->pBindingFlags != nullptr && i < binding_flags->bindingCount) {
      pb.flags = binding_flags->pBindingFlags[i];
    }
    entry.bindings.push_back(pb);
  }
  std::sort(entry.bindings.begin(), entry.bindings.end(),
            [](const ProbeBinding& a, const ProbeBinding& b) { return a.binding < b.binding; });
  entry.cube = array4 && has25 && has54;
  entry.cube_at_creation = entry.cube;
  entry.cube_capacity = capacity;
  auto& layouts = Layouts();
  const std::unique_lock lock(layouts.mutex);
  if (layouts.probe_sets.size() >= 32768u) return;  // far more than the game makes
  layouts.probe_sets[Opaque(layout)] = std::move(entry);
}

// RT sun shadow takeover test (Dec 8 2026; rt_poc.hpp SunTakeoverWanted): the game's depth-compare samplers (its
// shadow-map samplers) and ours, which compares with ALWAYS, so a shadow-map read gives 1 (lit) everywhere.
std::mutex g_takeover_mutex;
std::unordered_set<std::uint64_t> g_compare_samplers;
std::atomic<std::uint64_t> g_takeover_sampler{0u};
std::atomic<std::uint64_t> g_takeover_swaps{0u};
std::atomic<std::uint32_t> g_takeover_logs{0u};
constexpr std::uint32_t kTakeoverBinding = 19u;  // the lit materials' g_rb2DShadowPassTextures[] (set 1)

// See-through leaves (Dec 8 2026; rt_poc.hpp LeavesWanted): the game's bindless set layout (set 1 of its draws:
// g_rb2DTextures b12, g_rbMaterials_Buffer b34, g_rbVertices b39), made with the compute stage added to b12 and b34
// so the reflection trace can read them, and its dynamic descriptor count.
constexpr std::uint32_t kLeafTextureBinding = 12u;
constexpr std::uint32_t kLeafMaterialBinding = 34u;
constexpr std::uint32_t kLeafVertexBinding = 39u;
// The game's baked GI (Dec 8 2026; game shader code research, reference 0x09CDCB92): SH textures (3D), octree hash
// tables, brick coords, per-object buffers (scene zone), and the per-zone S_LPV_ARRAY (dynamic uniform buffer).
constexpr std::uint32_t kGiTexturesBinding = 13u;
// RT glass fog (Dec 8 2026): the game's pass 3D textures (g_rb3DPassTextures; 0 = its froxel fog volume).
constexpr std::uint32_t kFogPassBinding = 18u;
constexpr std::uint32_t kGiHashBinding = 25u;
constexpr std::uint32_t kGiCoordsBinding = 26u;
constexpr std::uint32_t kGiObjectsBinding = 33u;
constexpr std::uint32_t kGiLpvBinding = 58u;
std::unordered_map<std::uint64_t, std::array<std::uint32_t, 4>> g_gi_layout_counts;  // b13, b25, b26, b33 counts
// Bug skim item 5 (Dec 9 2026): a bindless layout's variable-count binding (g_leaf_layouts_mutex), and per set its
// allocated count (g_leaf_layouts_mutex; set at allocation, dropped when the set is forgotten).
std::unordered_map<std::uint64_t, std::uint32_t> g_leaf_variable_binding;  // layout -> binding
std::unordered_map<std::uint64_t, std::uint32_t> g_set_variable_count;     // set -> its variable count
std::atomic<std::uint64_t> g_variable_sets{0u};                            // sets with a variable count (log)
// RT glass fog (Dec 9 2026, steady): the game's writes of its froxel fog volume (set 1 b18 element 0, combined image
// sampler) per set, from vkUpdateDescriptorSets and update templates; the fill publishes the one of the set its fog-
// reading glass draws used, and the glass pass gets it in DGI's own set 1 (b25, sssr_runtime WriteGlassFog). A view
// the game destroys is dropped at once (ReShade destroy_resource_view) and the generation bumped, so a slot rewrites.
struct FogView {
  std::uint64_t view = 0u;
  std::uint64_t sampler = 0u;
  std::uint32_t layout = 0u;
};
std::mutex g_fog_view_mutex;
std::unordered_map<std::uint64_t, FogView> g_fog_views;            // set -> its b18[0]
std::unordered_map<std::uint64_t, std::size_t> g_fog_templates;    // update template -> byte offset of b18[0]
// RT glass DFG (Dec 9 2026, after review fix 5): the game's DFG LUT is texture 5 of b12. Every glass draw uses another
// bindless set than the one the trace binds, so fix 5 left all glass on Karis' fit. The view written at b12[5] per set
// (same sources as the fog views, under g_fog_view_mutex): when the glass draw's set and the bound set hold the same view
// there, the glass pass may read it through the bound set.
constexpr std::uint32_t kDfgElement = 5u;
std::unordered_map<std::uint64_t, FogView> g_dfg_views;            // set -> its b12[5] (view, sampler, layout)
// Dec 9 2026: this fill's glass draws' DFG LUT (GlassDfgForFrame): sssr_runtime copies it once into DGI's own image.
FogView g_glass_dfg_published;
std::int64_t g_glass_dfg_published_us = 0;
std::unordered_map<std::uint64_t, std::size_t> g_dfg_templates;     // update template -> byte offset of b12[5]
std::atomic<std::uint64_t> g_glass_dfg_shared{0u};                  // glass entries of another set with the same LUT (log)
FogView g_glass_fog_published;                                      // this fill's (view 0: none)
std::int64_t g_glass_fog_published_us = 0;                          // when (GlassFogForFrame: only < 100 ms old)
// Dec 9 2026 (GPU crash 48 s into The Hostage with glass on: device lost, a read of a freed game resource, right as the
// RT pass ran again after the chapter load): after a pause of the glass fills (menus, loading) the fog view and the
// smooth normals stay off for 2 s, while the game swaps the level's buffers and images.
std::int64_t g_glass_last_fill_us = 0;
std::int64_t g_glass_warm_from_us = 0;
std::atomic<std::uint64_t> g_glass_warmups{0u};                     // (log)
std::uint64_t g_glass_fog_generation = 1u;                          // bumped when a tracked view is destroyed
std::atomic<std::uint64_t> g_fog_views_destroyed{0u};               // (log)
std::atomic<std::uint64_t> g_glass_fog_fills{0u};                   // fills that published a fog view (log)
// Dec 8 2026 (first test: 55 such layouts, one per pipeline family, and only the newest was accepted, so no draw had
// leaf data): every one is kept, with its dynamic descriptor count.
std::shared_mutex g_leaf_layouts_mutex;
std::unordered_map<std::uint64_t, std::uint32_t> g_leaf_set_layouts;  // layout -> dynamic descriptors
// Dec 9 2026: bindless layouts without the GI bindings (foliage), layout -> dynamic descriptors (g_leaf_layouts_mutex).
std::unordered_map<std::uint64_t, std::uint32_t> g_leaf_cut_layouts;
// Dec 8 2026 (GPU crash with leaves on): layout -> descriptors in its texture array (b12, high word) and material
// array (b34, low word); the trace never indexes past them.
std::unordered_map<std::uint64_t, std::uint64_t> g_leaf_layout_counts;
std::atomic<std::uint32_t> g_leaf_set_layouts_seen{0u};
std::atomic<std::uint32_t> g_gi_layouts_without{0u};  // bindless layouts left out: not all GI bindings (log)

VKAPI_ATTR VkResult VKAPI_CALL HookCreateSampler(VkDevice device, const VkSamplerCreateInfo* info,
                                                 const VkAllocationCallbacks* allocator, VkSampler* sampler) {
  const auto next = g_vk.create_sampler;
  if (next == nullptr) return VK_ERROR_INITIALIZATION_FAILED;  // never handed out without it
  const VkResult result = next(device, info, allocator, sampler);
  if (result != VK_SUCCESS || info == nullptr || sampler == nullptr || *sampler == VK_NULL_HANDLE
      || info->compareEnable != VK_TRUE) {
    return result;
  }
  try {
    const std::lock_guard lock(g_takeover_mutex);
    g_compare_samplers.insert(Opaque(*sampler));
    if (g_takeover_sampler.load(std::memory_order_acquire) == 0u) {
      VkSamplerCreateInfo ours = *info;
      ours.pNext = nullptr;
      ours.compareOp = VK_COMPARE_OP_ALWAYS;
      VkSampler made = VK_NULL_HANDLE;
      const VkResult made_result = next(device, &ours, nullptr, &made);
      if (made_result == VK_SUCCESS && made != VK_NULL_HANDLE) {
        g_takeover_sampler.store(Opaque(made), std::memory_order_release);
      }
      Log(std::format("sun takeover: the game's first depth-compare sampler (compare op {}, filter {}, address {}); "
                      "ours (compare ALWAYS = lit) {}",
                      static_cast<int>(info->compareOp), static_cast<int>(info->magFilter),
                      static_cast<int>(info->addressModeU),
                      made_result == VK_SUCCESS ? "made" : std::format("failed ({})", static_cast<int>(made_result))));
    }
  } catch (...) {
  }
  return result;
}

VKAPI_ATTR VkResult VKAPI_CALL HookCreateDescriptorSetLayout(
    VkDevice device,
    const VkDescriptorSetLayoutCreateInfo* info,
    const VkAllocationCallbacks* allocator,
    VkDescriptorSetLayout* layout) {
  const auto next = g_vk.create_set_layout;
  if (next == nullptr) return VK_ERROR_INITIALIZATION_FAILED;  // never handed out without it
  // The takeover test: a shadow-map binding with immutable samplers ignores the sampler of a descriptor write, so its
  // first two samplers are swapped here (a copy of the create info).
  const VkDescriptorSetLayoutCreateInfo* create_info = info;
  VkDescriptorSetLayoutCreateInfo takeover_info = {};
  std::vector<VkDescriptorSetLayoutBinding> takeover_bindings;
  std::vector<VkSampler> takeover_samplers;
  if (info != nullptr && info->pBindings != nullptr && SunTakeoverWanted()) {
    try {
      for (std::uint32_t i = 0u; i < info->bindingCount; ++i) {
        const auto& b = info->pBindings[i];
        if (b.binding != kTakeoverBinding || b.descriptorType != VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
            || b.pImmutableSamplers == nullptr || b.descriptorCount == 0u) {
          continue;
        }
        takeover_bindings.assign(info->pBindings, info->pBindings + info->bindingCount);
        takeover_samplers.assign(b.pImmutableSamplers, b.pImmutableSamplers + b.descriptorCount);
        std::uint32_t swapped = 0u;
        for (std::uint32_t k = 0u; k < 2u && k < b.descriptorCount; ++k) {
          const VkSampler ours = SunTakeoverSampler(takeover_samplers[k]);
          if (ours != VK_NULL_HANDLE) {
            takeover_samplers[k] = ours;
            ++swapped;
          }
        }
        takeover_bindings[i].pImmutableSamplers = takeover_samplers.data();
        takeover_info = *info;
        takeover_info.pBindings = takeover_bindings.data();
        if (swapped != 0u) create_info = &takeover_info;
        if (g_takeover_logs.fetch_add(1u, std::memory_order_relaxed) < 8u) {
          Log(std::format("sun takeover: a set layout with immutable samplers at binding 19 ({} of them): {} swapped",
                          b.descriptorCount, swapped));
        }
        break;
      }
    } catch (...) {
      create_info = info;
    }
  }
  // See-through leaves: the game's bindless layout gets the compute stage on its textures and materials (the
  // reflection trace binds the game's set as its set 4). Only the stage flags change.
  bool leaf_layout = false;
  std::uint32_t leaf_dynamic = 0u;
  std::uint32_t leaf_texture_count = 0u, leaf_material_count = 0u;
  std::array<std::uint32_t, 4> leaf_gi_counts = {};
  std::uint32_t leaf_variable_binding = UINT32_MAX;  // the layout's variable-count binding (none: UINT32_MAX)
  bool cut_layout = false;  // Dec 9 2026: a bindless layout without the GI bindings (set 5 of the leaf trace)
  std::uint32_t leaf_partial = 0u;                   // partially bound bindings (log)
  if (info != nullptr && info->pBindings != nullptr && LeavesWanted()) {
    try {
      bool textures = false, materials = false, vertices = false;
      std::uint32_t gi_found = 0u;  // bits: b13, b25, b26, b33, b58 with the expected types
      bool fog_binding = false;     // RT glass: b18 (the fog volume) as combined image samplers
      std::array<std::uint32_t, 4> gi_counts = {};
      for (std::uint32_t i = 0u; i < info->bindingCount; ++i) {
        const auto& b = info->pBindings[i];
        if (b.binding == kGiTexturesBinding && b.descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER) {
          gi_found |= 1u;
          gi_counts[0] = b.descriptorCount;
        }
        if (b.binding == kGiHashBinding && b.descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER) {
          gi_found |= 2u;
          gi_counts[1] = b.descriptorCount;
        }
        if (b.binding == kGiCoordsBinding && b.descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER) {
          gi_found |= 4u;
          gi_counts[2] = b.descriptorCount;
        }
        if (b.binding == kGiObjectsBinding && b.descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER) {
          gi_found |= 8u;
          gi_counts[3] = b.descriptorCount;
        }
        if (b.binding == kGiLpvBinding && b.descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC) gi_found |= 16u;
        if (b.binding == kLeafTextureBinding && b.descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER) textures = true;
        if (b.binding == kFogPassBinding && b.descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
            && b.descriptorCount >= 1u) {
          fog_binding = true;
        }
        if (b.binding == kLeafMaterialBinding && b.descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER) materials = true;
        if (b.binding == kLeafVertexBinding && b.descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER) vertices = true;
        if (IsDynamicBuffer(b.descriptorType)) leaf_dynamic += b.descriptorCount;
        if (b.binding == kLeafTextureBinding) leaf_texture_count = b.descriptorCount;
        if (b.binding == kLeafMaterialBinding) leaf_material_count = b.descriptorCount;
      }
      // Dec 8 2026: the reflection trace also reads the game's GI bindings, so only layouts that have all of them are
      // taken (the trace's pipeline is made per layout and declares them).
      if (textures && materials && vertices && gi_found != 31u) g_gi_layouts_without.fetch_add(1u, std::memory_order_relaxed);
      // Dec 9 2026 (leaves flat since Dec 8: 560,074 leaf draws with such a layout, 9,551 with data): the bindless layouts
      // without the GI bindings (the game's foliage draws use them) become cut-out layouts: compute stage on their
      // textures b12 and materials b34 only; the leaf trace binds one as its set 5 (the cut-out test reads it there).
      if (textures && materials && vertices && gi_found != 31u) {
        if (create_info != &takeover_info) {
          takeover_bindings.assign(info->pBindings, info->pBindings + info->bindingCount);
          takeover_info = *info;
          takeover_info.pBindings = takeover_bindings.data();
        }
        for (auto& b : takeover_bindings) {
          if ((b.binding == kLeafTextureBinding || b.binding == kLeafMaterialBinding)
              && (b.stageFlags & VK_SHADER_STAGE_COMPUTE_BIT) == 0u) {
            b.stageFlags |= VK_SHADER_STAGE_COMPUTE_BIT;
          }
        }
        create_info = &takeover_info;
        cut_layout = true;
      }
      if (textures && materials && vertices && gi_found == 31u) {
        if (create_info != &takeover_info) {
          takeover_bindings.assign(info->pBindings, info->pBindings + info->bindingCount);
          takeover_info = *info;
          takeover_info.pBindings = takeover_bindings.data();
        }
        std::uint32_t added = 0u;
        for (auto& b : takeover_bindings) {
          const bool ours = b.binding == kLeafTextureBinding || b.binding == kLeafMaterialBinding
                            || b.binding == kGiTexturesBinding || b.binding == kGiHashBinding
                            || b.binding == kGiCoordsBinding || b.binding == kGiObjectsBinding
                            || b.binding == kGiLpvBinding;
          if (ours && (b.stageFlags & VK_SHADER_STAGE_COMPUTE_BIT) == 0u) {
            b.stageFlags |= VK_SHADER_STAGE_COMPUTE_BIT;
            ++added;
          }
        }
        create_info = &takeover_info;
        leaf_layout = true;
        leaf_gi_counts = gi_counts;
        // Bug skim (Dec 8) item 5, done Dec 9: a variable-count binding among the ones the trace reads is bounded by the
        // set's own count (recorded at allocation, NoteVariableCounts), not the layout's maximum.
        for (auto* p = static_cast<const VkBaseInStructure*>(info->pNext); p != nullptr; p = p->pNext) {
          if (p->sType != VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO) continue;
          const auto* flags = reinterpret_cast<const VkDescriptorSetLayoutBindingFlagsCreateInfo*>(p);
          for (std::uint32_t i = 0u; i < flags->bindingCount && flags->pBindingFlags != nullptr && i < info->bindingCount;
               ++i) {
            if ((flags->pBindingFlags[i] & VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT) != 0u) {
              leaf_variable_binding = info->pBindings[i].binding;
            }
            if ((flags->pBindingFlags[i] & VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT) != 0u) ++leaf_partial;
          }
        }
        if (g_leaf_set_layouts_seen.load(std::memory_order_relaxed) < 4u) {
          Log(std::format("leaves: bindless layout binding flags: variable-count binding {}, partially bound bindings {}",
                          leaf_variable_binding == UINT32_MAX ? std::string("none")
                                                              : std::to_string(leaf_variable_binding),
                          leaf_partial));
        }
        if (g_leaf_set_layouts_seen.load(std::memory_order_relaxed) < 4u) {
          Log(std::format("leaves: the game's bindless set layout ({} bindings, flags 0x{:X}, {} dynamic descriptors, "
                          "{} textures, {} material buffers): compute stage added to {} of textures b12 / materials b34"
                          "{}",
                          info->bindingCount, static_cast<std::uint32_t>(info->flags), leaf_dynamic,
                          leaf_texture_count, leaf_material_count, added,
                          fog_binding ? " (the fog volume b18 is there)" : " (no fog volume b18)"));
        }
      }
    } catch (...) {
      create_info = info;
      leaf_layout = false;
      cut_layout = false;
    }
  }
  const VkResult result = next(device, create_info, allocator, layout);
  if (result != VK_SUCCESS || info == nullptr || layout == nullptr || *layout == VK_NULL_HANDLE) return result;
  if (cut_layout) {
    try {
      const std::unique_lock lock(g_leaf_layouts_mutex);
      g_leaf_cut_layouts[Opaque(*layout)] = leaf_dynamic;
      g_leaf_layout_counts[Opaque(*layout)] =
          (static_cast<std::uint64_t>(leaf_texture_count) << 32u) | leaf_material_count;
    } catch (...) {
    }
  }
  if (leaf_layout) {
    try {
      const std::unique_lock lock(g_leaf_layouts_mutex);
      g_leaf_set_layouts[Opaque(*layout)] = leaf_dynamic;
      g_leaf_layout_counts[Opaque(*layout)] =
          (static_cast<std::uint64_t>(leaf_texture_count) << 32u) | leaf_material_count;
      g_gi_layout_counts[Opaque(*layout)] = leaf_gi_counts;
      if (leaf_variable_binding != UINT32_MAX) {
        g_leaf_variable_binding[Opaque(*layout)] = leaf_variable_binding;
      } else {
        g_leaf_variable_binding.erase(Opaque(*layout));
      }
    } catch (...) {
    }
    g_leaf_set_layouts_seen.fetch_add(1u, std::memory_order_relaxed);
  }
  try {
    std::vector<DynamicBinding> dynamic;
    for (std::uint32_t i = 0u; i < info->bindingCount && info->pBindings != nullptr; ++i) {
      const auto& binding = info->pBindings[i];
      if (IsDynamicBuffer(binding.descriptorType) && binding.descriptorCount != 0u) {
        dynamic.push_back({binding.binding, binding.descriptorCount});
      }
    }
    std::sort(dynamic.begin(), dynamic.end(),
              [](const DynamicBinding& a, const DynamicBinding& b) { return a.binding < b.binding; });
    auto& layouts = Layouts();
    const std::unique_lock lock(layouts.mutex);
    layouts.set_layouts[Opaque(*layout)] = std::move(dynamic);
  } catch (...) {
  }
  if (ReflectionsWanted()) {
    try {
      ProbeNoteSetLayout(*layout, info);
    } catch (...) {
    }
  }
  return result;
}

// Position of binding 52's offset among a bind call's dynamic offsets (first_set == 0).
[[nodiscard]] std::optional<std::uint32_t> PerDrawDynamicIndex(VkPipelineLayout layout) {
  auto& layouts = Layouts();
  const std::shared_lock lock(layouts.mutex);
  const auto pipeline = layouts.pipeline_layouts.find(Opaque(layout));
  if (pipeline == layouts.pipeline_layouts.end() || pipeline->second.empty()) return std::nullopt;
  const auto set_layout = layouts.set_layouts.find(pipeline->second[0]);
  if (set_layout == layouts.set_layouts.end()) return std::nullopt;
  std::uint32_t index = 0u;
  for (const auto& binding : set_layout->second) {
    if (binding.binding == kPerDrawBinding) return index;
    index += binding.count;
  }
  return std::nullopt;
}

// Position of (target_set, binding)'s offset among the dynamic offsets of a bind call that
// starts at first_set (dynamic offsets follow set order, then binding order).
[[nodiscard]] std::optional<std::uint32_t> DynamicIndex(VkPipelineLayout layout, std::uint32_t first_set,
                                                        std::uint32_t target_set, std::uint32_t binding) {
  auto& layouts = Layouts();
  const std::shared_lock lock(layouts.mutex);
  const auto pipeline = layouts.pipeline_layouts.find(Opaque(layout));
  if (pipeline == layouts.pipeline_layouts.end() || target_set < first_set || pipeline->second.size() <= target_set) {
    return std::nullopt;
  }
  std::uint32_t index = 0u;
  for (std::uint32_t set = first_set; set <= target_set; ++set) {
    const auto set_layout = layouts.set_layouts.find(pipeline->second[set]);
    if (set_layout == layouts.set_layouts.end()) return std::nullopt;
    for (const auto& b : set_layout->second) {
      if (set == target_set && b.binding == binding) return index;
      index += b.count;
    }
  }
  return std::nullopt;
}

// Position of target_set's first dynamic offset in a bind call that starts at first_set.
[[nodiscard]] std::optional<std::uint32_t> SetDynamicStart(VkPipelineLayout layout, std::uint32_t first_set,
                                                           std::uint32_t target_set) {
  auto& layouts = Layouts();
  const std::shared_lock lock(layouts.mutex);
  const auto pipeline = layouts.pipeline_layouts.find(Opaque(layout));
  if (pipeline == layouts.pipeline_layouts.end() || target_set < first_set || pipeline->second.size() <= target_set) {
    return std::nullopt;
  }
  std::uint32_t index = 0u;
  for (std::uint32_t set = first_set; set < target_set; ++set) {
    const auto set_layout = layouts.set_layouts.find(pipeline->second[set]);
    if (set_layout == layouts.set_layouts.end()) return std::nullopt;
    for (const auto& b : set_layout->second) index += b.count;
  }
  return index;
}

// ---- The game's buffers: device addresses (RtPoc=3) -----------------------------------------
struct GameBuffer {
  std::uint64_t size = 0u;
  bool addressable = false;  // created with SHADER_DEVICE_ADDRESS and AS-build-input usage
  VkDeviceAddress address = 0u;  // its device address once asked for (GameBufferWithAddress)
};

std::shared_mutex g_buffer_mutex;
std::unordered_map<std::uint64_t, GameBuffer> g_game_buffers;
std::atomic<std::uint64_t> g_buffers_flagged = 0u;
std::atomic<std::uint64_t> g_buffer_flag_fallbacks = 0u;
std::atomic<std::uint64_t> g_memory_flagged = 0u;
std::atomic<std::uint64_t> g_memory_flag_fallbacks = 0u;

VKAPI_ATTR VkResult VKAPI_CALL HookCreateBuffer(
    VkDevice device, const VkBufferCreateInfo* info, const VkAllocationCallbacks* allocator, VkBuffer* buffer) {
  const auto next = g_vk.create_buffer;
  if (next == nullptr) return VK_ERROR_INITIALIZATION_FAILED;
  if (info == nullptr || buffer == nullptr) return next(device, info, allocator, buffer);
  constexpr VkBufferUsageFlags kWanted =
      VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
  // See-through leaves (Dec 8 2026): vertex buffers too (the reflection trace reads the leaves' UVs by address).
  // Dec 8 2026 (the sun's colour at hits): uniform buffers too with materials on (the trace reads the game's sun entry,
  // S_LIGHT_ARRAY1[0] at set 2 b56, by address).
  const VkBufferUsageFlags kinds = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT
                                   | (LeavesWanted() ? VK_BUFFER_USAGE_VERTEX_BUFFER_BIT : 0u)
                                   | (MaterialsWanted() ? VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT : 0u);
  const bool candidate = (info->usage & kinds) != 0u
                         && (info->flags & (VK_BUFFER_CREATE_SPARSE_BINDING_BIT | VK_BUFFER_CREATE_PROTECTED_BIT)) == 0u;
  VkResult result;
  bool addressable = false;
  if (candidate) {
    VkBufferCreateInfo amended = *info;
    amended.usage |= kWanted;
    result = next(device, &amended, allocator, buffer);
    if (result == VK_SUCCESS) {
      addressable = true;
      g_buffers_flagged.fetch_add(1u, std::memory_order_relaxed);
    } else {
      g_buffer_flag_fallbacks.fetch_add(1u, std::memory_order_relaxed);
      result = next(device, info, allocator, buffer);
    }
  } else {
    result = next(device, info, allocator, buffer);
  }
  if (result == VK_SUCCESS && *buffer != VK_NULL_HANDLE) {
    try {
      const std::unique_lock lock(g_buffer_mutex);
      if (g_game_buffers.size() > 400000u) g_game_buffers.clear();
      g_game_buffers[Opaque(*buffer)] = {info->size, addressable};
    } catch (...) {
    }
  }
  return result;
}

VKAPI_ATTR VkResult VKAPI_CALL HookAllocateMemory(
    VkDevice device, const VkMemoryAllocateInfo* info, const VkAllocationCallbacks* allocator, VkDeviceMemory* memory) {
  const auto next = g_vk.allocate_memory;
  if (next == nullptr) return VK_ERROR_INITIALIZATION_FAILED;
  if (info == nullptr) return next(device, info, allocator, memory);
  VkMemoryAllocateFlagsInfo* existing = nullptr;
  for (auto* p = static_cast<const VkBaseInStructure*>(info->pNext); p != nullptr; p = p->pNext) {
    switch (p->sType) {
      case VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO:
        existing = reinterpret_cast<VkMemoryAllocateFlagsInfo*>(const_cast<VkBaseInStructure*>(p));
        break;
      case VK_STRUCTURE_TYPE_IMPORT_MEMORY_WIN32_HANDLE_INFO_KHR:
      case VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT:
      case VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR:
        return next(device, info, allocator, memory);  // imported memory: leave as it is
      default:
        break;
    }
  }
  VkResult result;
  if (existing != nullptr && (existing->flags & VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT) != 0u) {
    // Bug skim (vulkan) item 7: already there: the game's struct is not written at all.
    result = next(device, info, allocator, memory);
  } else if (existing != nullptr) {
    // (Written in place and restored: a full chain copy needs every struct's size. Detroit never passes this struct.)
    const VkMemoryAllocateFlags old = existing->flags;
    existing->flags |= VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    result = next(device, info, allocator, memory);
    existing->flags = old;
  } else {
    VkMemoryAllocateFlagsInfo flags = {};
    flags.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
    flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    flags.pNext = info->pNext;
    VkMemoryAllocateInfo amended = *info;
    amended.pNext = &flags;
    result = next(device, &amended, allocator, memory);
  }
  if (result == VK_SUCCESS) {
    g_memory_flagged.fetch_add(1u, std::memory_order_relaxed);
  } else if (result != VK_ERROR_OUT_OF_DEVICE_MEMORY && result != VK_ERROR_OUT_OF_HOST_MEMORY) {
    g_memory_flag_fallbacks.fetch_add(1u, std::memory_order_relaxed);
    result = next(device, info, allocator, memory);
  }
  return result;
}

[[nodiscard]] std::optional<GameBuffer> FindGameBuffer(std::uint64_t buffer) {
  const std::shared_lock lock(g_buffer_mutex);
  const auto found = g_game_buffers.find(buffer);
  if (found == g_game_buffers.end()) return std::nullopt;
  return found->second;
}

// Dec 8 2026 (speed): the CPU address of a mapped game buffer and how many bytes from there may be read. The game maps
// its per-draw memory whole (VK_WHOLE_SIZE), where RtPocMappedBufferPointer gives up, so every 48-byte entry read took
// the checked path (a lock and two lookups each, ~15 ms per fill in a busy scene). Bounded here by the buffer's own size.
std::atomic<std::uint64_t> g_whole_map_pointers{0u};
// Dec 9 2026: ReadPassView's per-thread mapped pointer: the buffer it watches, and a generation bumped when that buffer
// is destroyed (ForgetGameBuffer) so every thread drops its pointer.
std::atomic<std::uint64_t> g_pass_buffer_watched{0u};
std::atomic<std::uint64_t> g_pass_buffer_generation{1u};
[[nodiscard]] bool MappedBufferPointer(std::uint64_t device, std::uint64_t buffer, const std::uint8_t** pointer,
                                       std::uint64_t* size) {
  if (embedded::RtPocMappedBufferPointer(device, buffer, pointer, size)) return true;
  const std::uint8_t* base = nullptr;
  std::uint64_t mapped = 0u;
  if (!embedded::RtPocMappedBufferBase(device, buffer, &base, &mapped) || base == nullptr) return false;
  const auto game = FindGameBuffer(buffer);
  if (!game.has_value() || game->size == 0u) return false;
  *pointer = base;
  *size = std::min(mapped, game->size);
  g_whole_map_pointers.fetch_add(1u, std::memory_order_relaxed);
  return true;
}

// A game buffer with its device address (0 when not addressable). The address is asked for once per
// buffer and kept (Dec 1 review: FillScene asked the driver, through ReShade, ~2,000 times per frame).
[[nodiscard]] std::optional<GameBuffer> GameBufferWithAddress(VkDevice device, std::uint64_t buffer) {
  std::optional<GameBuffer> game = FindGameBuffer(buffer);
  if (!game.has_value() || !game->addressable || game->address != 0u || g_vk.buffer_address == nullptr) return game;
  VkBufferDeviceAddressInfo info = {};
  info.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
  info.buffer = FromOpaque<VkBuffer>(buffer);
  {
    // Dec 13 2026 (RT code skim, bug 10): asked under the shared lock, with the buffer still known. The destroy path
    // (ForgetGameBuffer, before the driver's destroy) takes the lock exclusively, so the handle cannot be destroyed
    // during the call (before: a game thread could destroy it between the lookup and this query).
    const std::shared_lock lock(g_buffer_mutex);
    const auto known = g_game_buffers.find(buffer);
    if (known == g_game_buffers.end() || known->second.size != game->size) return game;
    game->address = g_vk.buffer_address(device, &info);
  }
  if (game->address != 0u) {
    const std::unique_lock lock(g_buffer_mutex);
    const auto found = g_game_buffers.find(buffer);
    if (found != g_game_buffers.end() && found->second.size == game->size) {
      found->second.address = game->address;
      gpu_crash::NoteGameBuffer(game->address, game->size);  // Dec 13 2026: test builds' crash report (else nothing)
    }
  }
  return game;
}

// Game buffers destroyed since the last fill (HookDestroyBuffer; only those DGI knew), for FillScene
// to drop the meshes keyed by them: a recycled handle would otherwise keep the old shape.
std::mutex g_destroyed_mutex;
std::vector<std::uint64_t> g_destroyed_buffers;
std::atomic<std::uint64_t> g_buffers_destroyed{0u};  // since the last log line

[[nodiscard]] std::size_t GameBufferCount() {
  const std::shared_lock lock(g_buffer_mutex);
  return g_game_buffers.size();
}

// Mission loads (Dec 1 off-screen test: the colour memory and the remembered scenery carried from the
// protest march into the penthouse). URTI (docs/JOURNAL.md v79) clears its cache when the camera is
// lost (loading); our signal: at a load the game destroys most of its buffers at once (13,077 tracked ->
// 3,260 in 5 s, 79 %; streaming stays under 20 %). Checked at most every 500 ms from the destroy hook
// (it runs during loading screens too): 400 or more destroyed within ~3 s AND at least half of what
// was tracked -> the colour memory, the ghost table and the sky and distance map start again (once per 10 s
// at most). The floor was 3,000 until the Kamski test (Dec 1): after a fresh game start the main menu has
// only ~800 game buffers, so the first load never reached it and the menu's colour memory and sky map
// carried into the mission (the author: "reflections bugged when loading from main menu into that first
// scene"). Gameplay streaming stays under ~30 % of what is tracked, so the share keeps it apart.
std::atomic<std::uint64_t> g_buffers_destroyed_total{0u};
std::atomic<std::uint64_t> g_load_next_check_ms{0u};
std::atomic<std::uint32_t> g_mission_loads{0u};  // since the last log line
std::mutex g_load_mutex;
std::array<std::pair<std::uint64_t, std::uint64_t>, 8> g_load_samples = {};  // (ms, destroyed total), ring
std::size_t g_load_sample_next = 0u;
std::uint64_t g_load_last_trigger_ms = 0u;
void ResetGhostBudgetAfterLoad();
void RequestDistanceMapResetAfterLoad();
void ForgetFrameSetAfterLoad();
// Why map after a mission load (Dec 1 review S2): until this steady-clock time (ms) the trace shows the why
// map (ReflectionWhyOverlay); 0 = not. RtPocWhyAfterLoad = seconds (default 0 = off).
std::atomic<std::uint64_t> g_why_until_ms{0u};

void CheckMissionLoad() {
  const std::uint64_t total = g_buffers_destroyed_total.fetch_add(1u, std::memory_order_relaxed) + 1u;
  const std::uint64_t now = static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
  std::uint64_t next = g_load_next_check_ms.load(std::memory_order_relaxed);
  if (now < next || !g_load_next_check_ms.compare_exchange_strong(next, now + 500u, std::memory_order_relaxed)) return;
  const std::size_t tracked = GameBufferCount();
  std::uint64_t destroyed = 0u;
  {
    const std::lock_guard lock(g_load_mutex);
    g_load_samples[g_load_sample_next % g_load_samples.size()] = {now, total};
    ++g_load_sample_next;
    // The oldest sample within the last ~3.5 s.
    std::uint64_t base = total;
    for (const auto& [ms, count] : g_load_samples) {
      if (ms != 0u && now - ms <= 3500u && count < base) base = count;
    }
    destroyed = total - base;
    if (destroyed < 400u || destroyed * 2u < static_cast<std::uint64_t>(tracked) + destroyed
        || (g_load_last_trigger_ms != 0u && now - g_load_last_trigger_ms < 10000u)) {
      return;
    }
    g_load_last_trigger_ms = now;
  }
  RequestReflectionMemoryReset();
  RequestReflectionGhostReset();
  ResetGhostBudgetAfterLoad();
  RequestDistanceMapResetAfterLoad();
  ForgetFrameSetAfterLoad();  // RT review 2: the last set from before the load is never bound
  static const float why_seconds = [] {
    float value = 0.f;
    (void)ReadConfig("RtPocWhyAfterLoad", value);
    return std::clamp(value, 0.f, 600.f);
  }();
  if (why_seconds > 0.f) {
    g_why_until_ms.store(now + static_cast<std::uint64_t>(why_seconds * 1000.f), std::memory_order_relaxed);
  }
  g_mission_loads.fetch_add(1u, std::memory_order_relaxed);
  Log(std::format("reflections: a mission load (the game destroyed {} of {} buffers within ~3 s): the colour memory, "
                  "the remembered scenery and the sky and distance map start again",
                  destroyed, static_cast<std::uint64_t>(tracked) + destroyed));
}

// A game buffer is being destroyed (NoteBufferDestroyed, from the layer's vkDestroyBuffer hook). Dec 1
// review: the map only grew and was cleared whole at 400,000 entries, after which every older buffer
// was unknown and its draws left the RT scene.
void ForgetGameBuffer(std::uint64_t buffer) {
  if (buffer == 0u) return;
  // Dec 9 2026: ReadPassView's cached pointer into this buffer is dropped (before the buffer goes). Dec 10 (release
  // skim item 10): on EVERY destroy, not only the last watched buffer: each thread caches its own pass buffer, and
  // g_pass_buffer_watched only holds the latest one, so another thread could keep a pointer into a freed mapping.
  // A bump only makes each thread look its buffer up again on its next read (game buffer destroys come in bursts at
  // loads, not every frame).
  g_pass_buffer_generation.fetch_add(1u, std::memory_order_acq_rel);
  bool known = false;
  {
    const std::unique_lock lock(g_buffer_mutex);
    const auto found = g_game_buffers.find(buffer);
    if (found != g_game_buffers.end()) {
      gpu_crash::ForgetGameBuffer(found->second.address);  // Dec 13 2026: test builds' crash report (else nothing)
      g_game_buffers.erase(found);
      known = true;
    }
  }
  if (!known) return;
  g_buffers_destroyed.fetch_add(1u, std::memory_order_relaxed);
  if (ReflectionsWanted()) {
    {
      const std::lock_guard lock(g_destroyed_mutex);
      if (g_destroyed_buffers.size() < 65536u) g_destroyed_buffers.push_back(buffer);
    }
    CheckMissionLoad();
  }
}

// ---- Descriptor tracking ------------------------------------------------------------------
struct BufferRange {
  std::uint64_t buffer = 0u;
  std::uint64_t offset = 0u;
  std::uint64_t range = 0u;
};

struct TemplateEntry {
  std::uint32_t binding = 0u;
  std::uint32_t first = 0u;
  std::uint32_t count = 0u;
  std::size_t offset = 0u;
  std::size_t stride = 0u;
};

struct DescriptorTracking {
  std::shared_mutex mutex;
  std::unordered_map<std::uint64_t, BufferRange> per_draw;   // set -> binding 52
  std::unordered_map<std::uint64_t, BufferRange> matrices;   // set -> binding 24
  std::unordered_map<std::uint64_t, BufferRange> pass;       // set -> binding 53 (S_PASS)
  std::unordered_map<std::uint64_t, BufferRange> light1;     // set -> binding 56 (S_LIGHT_ARRAY1; Dec 8 2026)
  std::unordered_map<std::uint64_t, BufferRange> light0;     // set -> binding 55 (S_LIGHT_ARRAY0; Dec 10 2026, lamps at hits)
  std::unordered_map<std::uint64_t, std::unordered_map<std::uint32_t, BufferRange>> positions;  // set -> slot
  std::unordered_map<std::uint32_t, BufferRange> positions_latest;  // slot -> last write in any set
  std::unordered_map<std::uint64_t, std::unordered_map<std::uint32_t, BufferRange>> normals;  // set -> slot (b40)
  std::unordered_map<std::uint32_t, BufferRange> normals_latest;
  std::unordered_map<std::uint64_t, std::vector<TemplateEntry>> templates;
  // Buffers written at binding 45 in any set: the skinning output (OutputPosition), and also
  // small atomic counters and coordinates of other compute shaders (harmless: never positions).
  std::unordered_set<std::uint64_t> skin_outputs;
};

DescriptorTracking& Descriptors() {
  static DescriptorTracking tracking;
  return tracking;
}

[[nodiscard]] bool Interesting(std::uint32_t binding) {
  return binding == kPerDrawBinding || binding == kPositionsBinding || binding == kNormalsBinding
         || binding == kMatricesBinding
         || binding == kSkinOutputBinding || binding == kPassBinding || binding == kLight1Binding
         || binding == kLight0Binding;
}

[[nodiscard]] bool IsSkinOutput(std::uint64_t buffer) {
  auto& d = Descriptors();
  const std::shared_lock lock(d.mutex);
  return d.skin_outputs.count(buffer) != 0u;
}

std::atomic<std::uint64_t> g_tracking_cap_clears{0u};  // whole-map clears at kMaxTrackedSets (RT review 9; log)

// Under the unique lock.
void RememberLocked(DescriptorTracking& d, std::uint64_t set, std::uint32_t binding, std::uint32_t element,
                    const VkDescriptorBufferInfo& info) {
  if (set == 0u || info.buffer == VK_NULL_HANDLE) return;
  const BufferRange range = {Opaque(info.buffer), info.offset, info.range};
  if (binding == kPerDrawBinding && element == 0u) {
    if (d.per_draw.size() > kMaxTrackedSets) { d.per_draw.clear(); g_tracking_cap_clears.fetch_add(1u, std::memory_order_relaxed); }
    d.per_draw[set] = range;
  } else if (binding == kMatricesBinding && element == 0u) {
    if (d.matrices.size() > kMaxTrackedSets) { d.matrices.clear(); g_tracking_cap_clears.fetch_add(1u, std::memory_order_relaxed); }
    d.matrices[set] = range;
  } else if (binding == kPassBinding && element == 0u) {
    if (d.pass.size() > kMaxTrackedSets) { d.pass.clear(); g_tracking_cap_clears.fetch_add(1u, std::memory_order_relaxed); }
    d.pass[set] = range;
  } else if (binding == kLight1Binding && element == 0u) {
    if (d.light1.size() > kMaxTrackedSets) { d.light1.clear(); g_tracking_cap_clears.fetch_add(1u, std::memory_order_relaxed); }
    d.light1[set] = range;
  } else if (binding == kLight0Binding && element == 0u) {
    if (d.light0.size() > kMaxTrackedSets) { d.light0.clear(); g_tracking_cap_clears.fetch_add(1u, std::memory_order_relaxed); }
    d.light0[set] = range;
  } else if (binding == kPositionsBinding) {
    if (d.positions.size() > kMaxTrackedSets) { d.positions.clear(); g_tracking_cap_clears.fetch_add(1u, std::memory_order_relaxed); }
    d.positions[set][element] = range;
    d.positions_latest[element] = range;
  } else if (binding == kNormalsBinding) {
    if (d.normals.size() > kMaxTrackedSets) { d.normals.clear(); g_tracking_cap_clears.fetch_add(1u, std::memory_order_relaxed); }
    d.normals[set][element] = range;
    d.normals_latest[element] = range;
  } else if (binding == kSkinOutputBinding) {
    if (d.skin_outputs.size() > kMaxTrackedSets) d.skin_outputs.clear();
    d.skin_outputs.insert(range.buffer);
  }
}

// ---- Cubemap probe (RtPoc=4, log only): the cubemap pass's descriptor sets ----------------------
// Research for aiming the game's cubemaps from the ray-traced trace (cubemap_research.json,
// design.unknowns_to_probe). The probe reads the game's descriptor writes and constant buffers
// and logs "cubemap probe:" lines: one-off lines (device features, the pass's layouts, the
// shader's struct offsets) and a few lines every 5 s. It never binds, dispatches, writes, frees
// or changes anything the game or the trace uses, and nothing of it runs unless RtPoc=4.
// The pass: pixel shader 0x32EC9A05, set 0 = b4 samplerCube[] (cubemaps), b9 zone IDs, b24/b25
// cluster cells and indices (storage), b52 S_CLUSTER_LIGHT_SETUP_INFO, b53 S_IBL_PASS, b54
// S_IBL_ARRAY (dynamic uniform buffers).
constexpr std::uint32_t kCubemapShaderHash = renodx::games::detroitbecomehuman::game_shaders::kCubemapPass;
constexpr std::uint32_t kCubeArrayBinding = 4u;
constexpr std::uint32_t kZoneBinding = 9u;
constexpr std::array<std::uint32_t, 5> kProbeBufferBindings = {24u, 25u, 52u, 53u, 54u};
constexpr std::size_t kProbeCells = 0u;    // b24 S_CLUSTER_CELL[] (8 bytes each)
constexpr std::size_t kProbeIndices = 1u;  // b25 uint[]
constexpr std::size_t kProbeSetup = 2u;    // b52 S_CLUSTER_LIGHT_SETUP_INFO
constexpr std::size_t kProbePass = 3u;     // b53 S_IBL_PASS
constexpr std::size_t kProbeArray = 4u;    // b54 S_IBL_ARRAY
constexpr std::uint32_t kMaxCubeElements = 16384u;
constexpr std::size_t kMaxProbeSets = 512u;
constexpr std::uint32_t kZoneIndex = UINT32_MAX;  // alive_views: a b9 view

struct ProbeSet {  // a descriptor set allocated with a cubemap-pass layout
  std::uint64_t layout = 0u;
  std::uint32_t capacity = 0u;        // b4's descriptorCount
  std::uint32_t variable_count = 0u;  // VkDescriptorSetVariableDescriptorCountAllocateInfo (0: none)
  std::array<BufferRange, 5> buffers = {};  // kProbeBufferBindings
  std::uint64_t zone_view = 0u;             // b9
  std::vector<std::pair<std::uint64_t, std::uint64_t>> cubes;  // b4: (view, sampler) per element
  std::uint32_t cube_elements = 0u;                            // b4 elements holding a view
  std::uint64_t allocated_frame = 0u;
  std::uint64_t last_write_frame = 0u;
  std::uint64_t last_draw_frame = 0u;
  std::uint32_t plain_writes = 0u, template_writes = 0u, copy_writes = 0u;
  bool from_draw = false;  // tracked since a cubemap draw (its layout lacked the signature)
};

struct ProbeTemplateEntry {
  std::uint32_t binding = 0u;
  std::uint32_t first = 0u;
  std::uint32_t count = 0u;
  VkDescriptorType type = VK_DESCRIPTOR_TYPE_MAX_ENUM;
  std::size_t offset = 0u;
  std::size_t stride = 0u;
};

struct ProbeWriteCounters {  // over all tracked cubemap sets, per 5 s
  std::uint64_t sets_allocated = 0u;
  std::uint64_t plain_elements = 0u, template_elements = 0u, copy_elements = 0u;  // b4 elements written
  std::uint64_t copy_unknown = 0u;     // copied elements from an untracked set or another binding
  std::uint64_t view_changes = 0u;     // a b4 index got another view than the last one written there
  std::uint64_t views_destroyed = 0u;  // destroyed image views that were written to b4
  std::uint64_t beyond = 0u;           // b4 elements at or past the layout's count (ignored)
  std::uint64_t buffer_writes = 0u;    // b24, b25, b52, b53, b54
  std::uint64_t zone_writes = 0u;      // b9
  std::uint64_t evicted = 0u;
  std::uint32_t max_index = 0u;
  bool any_index = false;
};

struct ProbeTracking {
  std::mutex mutex;
  std::unordered_map<std::uint64_t, ProbeSet> sets;
  std::unordered_map<std::uint64_t, std::vector<ProbeTemplateEntry>> templates;
  std::vector<std::uint64_t> latest;                             // b4 index -> last view written (any set)
  std::unordered_map<std::uint64_t, std::uint32_t> alive_views;  // written b4/b9 views not destroyed -> index
  std::unordered_set<std::uint64_t> samplers;                    // samplers written with b4 views
  std::unordered_map<std::uint64_t, std::uint64_t> pipeline_layouts;  // pipeline -> its creation layout
  ProbeWriteCounters window;
};

ProbeTracking& Probe() {
  static ProbeTracking tracking;
  return tracking;
}

std::atomic<std::uint64_t> g_probe_frame{1u};          // presents so far (mirrors g_frame_serial)
std::atomic<std::size_t> g_probe_tracked_sets{0u};     // Probe().sets.size()

// The camera's view (S_PASS _mView, eye 0) as last read for a draw record, for the probe's check
// of the probes' matrices when the cubemap draw's command buffer binds no S_PASS of its own.
struct ProbeView {
  std::mutex mutex;
  std::array<float, 16> view = {};
  std::uint64_t frame = 0u;
  bool ok = false;
};

ProbeView& LastPassView() {
  static ProbeView view;
  return view;
}

void ProbeNoteView(const std::array<float, 16>& view) {
  auto& v = LastPassView();
  const std::lock_guard lock(v.mutex);
  v.view = view;
  v.frame = g_probe_frame.load(std::memory_order_relaxed);
  v.ok = true;
}

// Set with each 5-s sample request: the next main-view world draw record reads its S_PASS view once.
std::atomic<bool> g_probe_want_view{false};

[[nodiscard]] int ProbeBufferSlot(std::uint32_t binding) {
  for (std::size_t i = 0u; i < kProbeBufferBindings.size(); ++i) {
    if (kProbeBufferBindings[i] == binding) return static_cast<int>(i);
  }
  return -1;
}

[[nodiscard]] bool ProbeRelevant(std::uint32_t binding) {
  return binding == kCubeArrayBinding || binding == kZoneBinding || ProbeBufferSlot(binding) >= 0;
}

// Under t.mutex. Sets unused (no write, no cubemap draw) for 240 frames go first; far too many, all.
void ProbeEvictLocked(ProbeTracking& t, std::uint64_t frame) {
  if (t.sets.size() < kMaxProbeSets) return;
  // At most once per frame (it scans every tracked set; allocations come many per frame).
  static std::uint64_t last_evict_frame = ~0ull;
  if (frame == last_evict_frame && t.sets.size() < kMaxProbeSets * 4u) return;
  last_evict_frame = frame;
  const std::size_t before = t.sets.size();
  std::erase_if(t.sets, [frame](const auto& entry) {
    const auto& s = entry.second;
    const std::uint64_t used = std::max({s.allocated_frame, s.last_write_frame, s.last_draw_frame});
    return used + 240u < frame;
  });
  if (t.sets.size() >= kMaxProbeSets * 4u) t.sets.clear();
  t.window.evicted += before - t.sets.size();
}

// Under t.mutex.
void ProbeBufferWriteLocked(ProbeTracking& t, ProbeSet& set, std::uint32_t binding, std::uint32_t element,
                            const VkDescriptorBufferInfo& info) {
  const int slot = ProbeBufferSlot(binding);
  if (slot < 0 || element != 0u) return;
  set.buffers[static_cast<std::size_t>(slot)] = {Opaque(info.buffer), info.offset, info.range};
  ++t.window.buffer_writes;
}

// Under t.mutex.
void ProbeImageWriteLocked(ProbeTracking& t, ProbeSet& set, std::uint32_t binding, std::uint32_t element,
                           std::uint64_t view, std::uint64_t sampler, std::uint64_t* counter) {
  if (binding == kZoneBinding) {
    if (element != 0u) return;
    set.zone_view = view;
    if (view != 0u && t.alive_views.size() < 65536u) t.alive_views[view] = kZoneIndex;
    ++t.window.zone_writes;
    return;
  }
  if (binding != kCubeArrayBinding) return;
  if (element >= set.capacity || element >= kMaxCubeElements) {
    ++t.window.beyond;
    return;
  }
  if (set.cubes.size() <= element) set.cubes.resize(static_cast<std::size_t>(element) + 1u);
  auto& slot = set.cubes[element];
  if (slot.first == 0u && view != 0u) ++set.cube_elements;
  if (slot.first != 0u && view == 0u && set.cube_elements > 0u) --set.cube_elements;
  slot = {view, sampler};
  ++*counter;
  if (!t.window.any_index || element > t.window.max_index) t.window.max_index = element;
  t.window.any_index = true;
  if (view == 0u) return;
  if (t.latest.size() <= element) t.latest.resize(static_cast<std::size_t>(element) + 1u, 0u);
  if (t.latest[element] != 0u && t.latest[element] != view) ++t.window.view_changes;
  t.latest[element] = view;
  if (t.alive_views.size() < 65536u) t.alive_views[view] = element;
  if (sampler != 0u && t.samplers.size() < 256u) t.samplers.insert(sampler);
}

// vkAllocateDescriptorSets (RtPoc=4): sets allocated with a cubemap-pass layout are tracked.
void ProbeOnAllocate(const VkDescriptorSetAllocateInfo* info, const VkDescriptorSet* sets) {
  if (info == nullptr || sets == nullptr || info->pSetLayouts == nullptr || info->descriptorSetCount == 0u) return;
  const VkDescriptorSetVariableDescriptorCountAllocateInfo* variable = nullptr;
  for (auto* p = static_cast<const VkBaseInStructure*>(info->pNext); p != nullptr; p = p->pNext) {
    if (p->sType == VK_STRUCTURE_TYPE_DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_ALLOCATE_INFO) {
      variable = reinterpret_cast<const VkDescriptorSetVariableDescriptorCountAllocateInfo*>(p);
    }
  }
  thread_local std::vector<std::uint32_t> capacities;  // 0: not a cubemap layout
  capacities.assign(info->descriptorSetCount, 0u);
  bool any = false;
  {
    auto& layouts = Layouts();
    const std::shared_lock lock(layouts.mutex);
    if (!layouts.probe_sets.empty()) {
      for (std::uint32_t i = 0u; i < info->descriptorSetCount; ++i) {
        const auto found = layouts.probe_sets.find(Opaque(info->pSetLayouts[i]));
        if (found == layouts.probe_sets.end() || !found->second.cube) continue;
        capacities[i] = std::max<std::uint32_t>(1u, found->second.cube_capacity);
        any = true;
      }
    }
  }
  if (!any && g_probe_tracked_sets.load(std::memory_order_relaxed) == 0u) return;
  auto& t = Probe();
  const std::lock_guard lock(t.mutex);
  const std::uint64_t frame = g_probe_frame.load(std::memory_order_relaxed);
  for (std::uint32_t i = 0u; i < info->descriptorSetCount; ++i) {
    const std::uint64_t set = Opaque(sets[i]);
    if (set == 0u) continue;
    if (capacities[i] == 0u) {
      t.sets.erase(set);  // a recycled handle
      continue;
    }
    ProbeEvictLocked(t, frame);
    ProbeSet fresh;
    fresh.layout = Opaque(info->pSetLayouts[i]);
    fresh.capacity = capacities[i];
    if (variable != nullptr && variable->pDescriptorCounts != nullptr && i < variable->descriptorSetCount) {
      fresh.variable_count = variable->pDescriptorCounts[i];
    }
    fresh.allocated_frame = frame;
    t.sets[set] = std::move(fresh);
    ++t.window.sets_allocated;
  }
  g_probe_tracked_sets.store(t.sets.size(), std::memory_order_relaxed);
}

std::atomic<bool> g_set_lifetime_hooked{false};  // RT review 2: the allocate hook has run (else no liveness check)
void NoteSetsAllocated(VkDescriptorPool pool, const VkDescriptorSet* sets, std::uint32_t count);
void NoteSetsFreed(VkDescriptorPool pool, const VkDescriptorSet* sets, std::uint32_t count);
void NotePoolEmptied(VkDescriptorPool pool, bool destroyed);
void NoteVariableCounts(const VkDescriptorSetAllocateInfo* info, const VkDescriptorSet* sets);

VKAPI_ATTR VkResult VKAPI_CALL HookAllocateDescriptorSets(VkDevice device, const VkDescriptorSetAllocateInfo* info,
                                                          VkDescriptorSet* sets) {
  const auto next = g_vk.allocate_descriptor_sets;
  if (next == nullptr) return VK_ERROR_INITIALIZATION_FAILED;  // never handed out without it
  const VkResult result = next(device, info, sets);
  if (result != VK_SUCCESS) return result;
  // Re-review: the liveness check starts only once this hook really runs (not when its pointer is handed out), so
  // allocations that bypass it can never make every set look dead.
  g_set_lifetime_hooked.store(true, std::memory_order_release);
  if (CubeProbeLogging()) {
    try {
      ProbeOnAllocate(info, sets);
    } catch (...) {
    }
  }
  try {
    // RT review 2 (Dec 9 2026): a new (or recycled) set has no slots, no fog view (the Dec 9 glass fog fix) and no
    // per-draw tracking until the game writes them; its pool and allocation serial are remembered.
    if (info != nullptr && sets != nullptr) NoteSetsAllocated(info->descriptorPool, sets, info->descriptorSetCount);
    NoteVariableCounts(info, sets);  // bug skim item 5
  } catch (...) {
  }
  return result;
}

// Bug skim (vulkan) item 8, Dec 9 2026: the game's last compute pipeline per command buffer (on its recording thread),
// re-bound after DGI's passes in its command buffers (RebindGameComputePipeline, called where vulkan_layer puts the
// game's descriptor sets back). Only with RT reflections on (the hook is handed out with the other RT hooks).
struct GameComputePipeline {
  std::uint64_t command_buffer = 0u;
  VkPipeline pipeline = VK_NULL_HANDLE;
};
thread_local std::array<GameComputePipeline, 8> t_game_compute = {};
thread_local std::uint32_t t_game_compute_next = 0u;
std::atomic<std::uint64_t> g_compute_rebinds{0u};  // (log)

VKAPI_ATTR void VKAPI_CALL HookCmdBindPipeline(VkCommandBuffer command_buffer, VkPipelineBindPoint bind_point,
                                               VkPipeline pipeline) {
  if (bind_point == VK_PIPELINE_BIND_POINT_COMPUTE) {
    const std::uint64_t cb = Opaque(command_buffer);
    auto* slot = &t_game_compute[t_game_compute_next % t_game_compute.size()];
    for (auto& entry : t_game_compute) {
      if (entry.command_buffer == cb) slot = &entry;
    }
    if (slot->command_buffer != cb) ++t_game_compute_next;
    *slot = {cb, pipeline};
  }
  // In-shader glass (Dec 12 2026): a glass pipeline's twin (patched shader + DGI's set 7) in its place when ready.
  if (bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS && GlassTwinBind(command_buffer, pipeline)) return;
  if (g_vk.cmd_bind_pipeline != nullptr) g_vk.cmd_bind_pipeline(command_buffer, bind_point, pipeline);
}

// RT review 2 (Dec 9 2026): freed sets, and every set of a reset or destroyed pool, are forgotten before the game's call.
VKAPI_ATTR VkResult VKAPI_CALL HookFreeDescriptorSets(VkDevice device, VkDescriptorPool pool, std::uint32_t count,
                                                      const VkDescriptorSet* sets) {
  try {
    NoteSetsFreed(pool, sets, count);
  } catch (...) {
  }
  const auto next = g_vk.free_descriptor_sets;
  return next != nullptr ? next(device, pool, count, sets) : VK_ERROR_INITIALIZATION_FAILED;
}

VKAPI_ATTR VkResult VKAPI_CALL HookResetDescriptorPool(VkDevice device, VkDescriptorPool pool,
                                                       VkDescriptorPoolResetFlags flags) {
  try {
    NotePoolEmptied(pool, false);
  } catch (...) {
  }
  const auto next = g_vk.reset_descriptor_pool;
  return next != nullptr ? next(device, pool, flags) : VK_ERROR_INITIALIZATION_FAILED;
}

VKAPI_ATTR void VKAPI_CALL HookDestroyDescriptorPool(VkDevice device, VkDescriptorPool pool,
                                                     const VkAllocationCallbacks* allocator) {
  try {
    NotePoolEmptied(pool, true);
  } catch (...) {
  }
  const auto next = g_vk.destroy_descriptor_pool;
  if (next != nullptr) next(device, pool, allocator);
}

// vkUpdateDescriptorSets (RtPoc=4): writes and copies into tracked cubemap sets.
void ProbeOnWrites(std::uint32_t write_count, const VkWriteDescriptorSet* writes, std::uint32_t copy_count,
                   const VkCopyDescriptorSet* copies) {
  if (g_probe_tracked_sets.load(std::memory_order_relaxed) == 0u) return;
  bool any = false;
  for (std::uint32_t i = 0u; i < write_count && writes != nullptr && !any; ++i) any = ProbeRelevant(writes[i].dstBinding);
  for (std::uint32_t i = 0u; i < copy_count && copies != nullptr && !any; ++i) any = ProbeRelevant(copies[i].dstBinding);
  if (!any) return;
  auto& t = Probe();
  const std::lock_guard lock(t.mutex);
  const std::uint64_t frame = g_probe_frame.load(std::memory_order_relaxed);
  for (std::uint32_t i = 0u; i < write_count && writes != nullptr; ++i) {
    const auto& w = writes[i];
    if (!ProbeRelevant(w.dstBinding)) continue;
    const auto found = t.sets.find(Opaque(w.dstSet));
    if (found == t.sets.end()) continue;
    auto& set = found->second;
    set.last_write_frame = frame;
    ++set.plain_writes;
    for (std::uint32_t k = 0u; k < w.descriptorCount; ++k) {
      const std::uint32_t element = w.dstArrayElement + k;
      if (IsBufferType(w.descriptorType)) {
        if (w.pBufferInfo != nullptr) ProbeBufferWriteLocked(t, set, w.dstBinding, element, w.pBufferInfo[k]);
      } else if (IsImageType(w.descriptorType) && w.pImageInfo != nullptr) {
        ProbeImageWriteLocked(t, set, w.dstBinding, element, Opaque(w.pImageInfo[k].imageView),
                              Opaque(w.pImageInfo[k].sampler), &t.window.plain_elements);
      }
    }
  }
  for (std::uint32_t i = 0u; i < copy_count && copies != nullptr; ++i) {
    const auto& c = copies[i];
    if (!ProbeRelevant(c.dstBinding)) continue;
    const auto dst = t.sets.find(Opaque(c.dstSet));
    if (dst == t.sets.end()) continue;
    dst->second.last_write_frame = frame;
    ++dst->second.copy_writes;
    const auto src = t.sets.find(Opaque(c.srcSet));
    if (src == t.sets.end() || c.srcBinding != c.dstBinding) {
      t.window.copy_unknown += c.descriptorCount;
      continue;
    }
    for (std::uint32_t k = 0u; k < c.descriptorCount; ++k) {
      const std::uint32_t from = c.srcArrayElement + k;
      const std::uint32_t to = c.dstArrayElement + k;
      if (c.dstBinding == kCubeArrayBinding) {
        const std::pair<std::uint64_t, std::uint64_t> value =
            from < src->second.cubes.size() ? src->second.cubes[from] : std::pair<std::uint64_t, std::uint64_t>{};
        ProbeImageWriteLocked(t, dst->second, kCubeArrayBinding, to, value.first, value.second,
                              &t.window.copy_elements);
      } else if (c.dstBinding == kZoneBinding) {
        if (from == 0u && to == 0u) {
          const std::uint64_t view = src->second.zone_view;
          ProbeImageWriteLocked(t, dst->second, kZoneBinding, 0u, view, 0u, &t.window.copy_elements);
        }
      } else if (from == 0u && to == 0u) {
        const int slot = ProbeBufferSlot(c.dstBinding);
        if (slot >= 0) {
          const BufferRange range = src->second.buffers[static_cast<std::size_t>(slot)];
          dst->second.buffers[static_cast<std::size_t>(slot)] = range;
          ++t.window.buffer_writes;
        }
      }
    }
  }
}

// vkCreateDescriptorUpdateTemplate (RtPoc=4): templates for the probe's candidate layouts.
void ProbeOnTemplateCreated(VkDescriptorUpdateTemplate update_template, const VkDescriptorUpdateTemplateCreateInfo* info) {
  if (info->templateType != VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_DESCRIPTOR_SET) return;
  {
    auto& layouts = Layouts();
    const std::shared_lock lock(layouts.mutex);
    if (layouts.probe_sets.count(Opaque(info->descriptorSetLayout)) == 0u) return;
  }
  std::vector<ProbeTemplateEntry> entries;
  for (std::uint32_t i = 0u; i < info->descriptorUpdateEntryCount && info->pDescriptorUpdateEntries != nullptr; ++i) {
    const auto& e = info->pDescriptorUpdateEntries[i];
    if (!ProbeRelevant(e.dstBinding) || e.descriptorCount == 0u) continue;
    if (!IsBufferType(e.descriptorType) && !IsImageType(e.descriptorType)) continue;
    entries.push_back({e.dstBinding, e.dstArrayElement, e.descriptorCount, e.descriptorType, e.offset, e.stride});
  }
  if (entries.empty()) return;
  auto& t = Probe();
  const std::lock_guard lock(t.mutex);
  if (t.templates.size() < 16384u) t.templates[Opaque(update_template)] = std::move(entries);
}

void ProbeOnTemplateDestroyed(VkDescriptorUpdateTemplate update_template) {
  auto& t = Probe();
  const std::lock_guard lock(t.mutex);
  t.templates.erase(Opaque(update_template));
}

// vkUpdateDescriptorSetWithTemplate (RtPoc=4): the update's data is the game's call argument.
void ProbeOnTemplateUpdate(VkDescriptorSet set, VkDescriptorUpdateTemplate update_template, const void* data) {
  if (data == nullptr || g_probe_tracked_sets.load(std::memory_order_relaxed) == 0u) return;
  auto& t = Probe();
  const std::lock_guard lock(t.mutex);
  const auto entries = t.templates.find(Opaque(update_template));
  if (entries == t.templates.end()) return;
  const auto found = t.sets.find(Opaque(set));
  if (found == t.sets.end()) return;
  auto& s = found->second;
  s.last_write_frame = g_probe_frame.load(std::memory_order_relaxed);
  ++s.template_writes;
  const auto* bytes = static_cast<const std::uint8_t*>(data);
  for (const auto& e : entries->second) {
    for (std::uint32_t k = 0u; k < e.count; ++k) {
      const std::uint8_t* at = bytes + e.offset + static_cast<std::size_t>(k) * e.stride;
      if (IsBufferType(e.type)) {
        VkDescriptorBufferInfo info = {};
        std::memcpy(&info, at, sizeof(info));
        ProbeBufferWriteLocked(t, s, e.binding, e.first + k, info);
      } else {
        VkDescriptorImageInfo info = {};
        std::memcpy(&info, at, sizeof(info));
        ProbeImageWriteLocked(t, s, e.binding, e.first + k, Opaque(info.imageView), Opaque(info.sampler),
                              &t.window.template_elements);
      }
    }
  }
}

void MirrorOnViewDestroyed(std::uint64_t view);  // texture_mirror.inl (item 23)

// ReShade destroy_resource_view (RtPoc=4): a written b4/b9 view is gone (level streaming?).
void ProbeOnDestroyView(reshade::api::device*, reshade::api::resource_view view) {
  try {
    if (view.handle == 0u) return;
    MirrorOnViewDestroyed(view.handle);  // DGI's own texture array (item 23, Dec 12 2026)
    {
      // RT glass fog: a fog view the game destroys is never bound again.
      const std::lock_guard lock(g_fog_view_mutex);
      for (auto it = g_fog_views.begin(); it != g_fog_views.end();) {
        if (it->second.view == view.handle) {
          it = g_fog_views.erase(it);
          g_fog_views_destroyed.fetch_add(1u, std::memory_order_relaxed);
        } else {
          ++it;
        }
      }
      if (g_glass_fog_published.view == view.handle) {
        g_glass_fog_published = {};
        ++g_glass_fog_generation;
      }
      // RT glass DFG LUT (Dec 10 2026, release skim item 9): the same for the DFG views, so a reused handle is never
      // copied from (same lock as the fog views).
      for (auto it = g_dfg_views.begin(); it != g_dfg_views.end();) {
        it = it->second.view == view.handle ? g_dfg_views.erase(it) : std::next(it);
      }
      if (g_glass_dfg_published.view == view.handle) g_glass_dfg_published = {};
    }
    auto& t = Probe();
    const std::lock_guard lock(t.mutex);
    const auto found = t.alive_views.find(view.handle);
    if (found == t.alive_views.end()) return;
    if (found->second != kZoneIndex) ++t.window.views_destroyed;
    t.alive_views.erase(found);
  } catch (...) {
  }
}

// ---- Pipelines: what their vertex shader reads ----------------------------------------------
enum PipeFlags : std::uint32_t {
  kWorld = 1u << 0,     // reads g_rbVertices (binding 39)
  kMatrices = 1u << 1,  // reads g_rbMatrices (object matrices)
  kCloth = 1u << 2,     // S_CLOTH_VERTEX
  // RT glass (Dec 8 2026; from the pixel shader, while GlassPossible()): the game's refractive glass (cubemap array +
  // an integer colour output, SpirvColourOutputIsInteger), drawn after the SSR pass.
  kGlassRefract = 1u << 3,
  // RT glass smooth normals (Dec 9 2026; the author: "strange artifacts" on The Hostage's plant case, crumpled-foil white
  // streaks): the vertex shader reads the game's normals stream (g_rbNormals_Buffer, b40) with the 10-bit decode (all
  // 33 such shaders of the Dec 5 dump). Only ~1 in 6 normal-writing vertex shaders do; for the others S_INDICES' normal
  // slot and offset point at nothing of theirs, and reading them gave garbage normals.
  kNormalsStream = 1u << 4,
  // In-shader glass (Dec 12 2026): a glass pipeline with a patched twin (rt_poc_parts/glass_in_shader.inl): its glass
  // entries get bit 30 and the glass pass writes their depth for the game's own shader to finish.
  kGlassInShader = 1u << 5,
};

// Output state of a pipeline (ReShade's init_pipeline blend and depth-stencil subobjects).
enum StateFlags : std::uint8_t {
  kStateKnown = 1u << 0,         // a depth-stencil subobject was seen
  kStateBlend = 1u << 1,         // blending on for render target 0
  kStateNoDepthWrite = 1u << 2,  // depth test off or depth writes off
  kStateDepthEqual = 1u << 3,    // depth test EQUAL (a main pass after a depth prepass: opaque)
  // RT sun shadows (Dec 2): the pixel shader can discard (OpKill / OpTerminateInvocation / OpDemoteToHelper-
  // Invocation): alpha-tested leaves, hair, fences. Solid in the RT scene, so shadow rays leave them out.
  kStateAlphaTest = 1u << 4,
  // RT glass (Dec 8 2026): the pixel shader declares the game's cubemap array (S_IBL_ARRAY, set 2 b57): a forward
  // shader that gathers the game's cubemaps itself (glass and other see-through surfaces). Read while GlassPossible().
  kStateIbl = 1u << 5,
  // RT glass (Dec 8 2026): render target 0 blends with source colour factor ONE (premultiplied: the shader's light lands
  // in the glass layer unscaled; the game's glass 0xFCAFB548 premultiplies its fog itself) or SRC_ALPHA (its light is
  // scaled by its opacity). Read while GlassPossible().
  kStateBlendOne = 1u << 6,
  kStateBlendAlpha = 1u << 7,
};

// Instance mask bits (Dec 2): 0x01 static, 0x02 moving as before; plus 0x10 / 0x20 on instances that are not
// alpha-tested (static / moving). Shadow rays ask for 0x10 / 0x20 only.
constexpr std::uint8_t kMaskOpaqueStatic = 0x10u;
constexpr std::uint8_t kMaskOpaqueMoving = 0x20u;
// 0x40 (Dec 5 2026): static objects placed this frame (on the game's screen). Remembered objects (detroit_rt_scene_ghost_
// append) carry 0x01 only, so RTAO's rays can leave them out (the author's bedroom: remembered copies a few cm off made dark
// bands, floor outlines and blocks under the bed; with them out the AO was right).
constexpr std::uint8_t kMaskPlacedStatic = 0x40u;
// 0x04 (Dec 8 2026, native RT step 1): objects from the sun shadow map (and the game's other orthographic depth passes),
// placed only for the reflection rays. Every other ray type leaves 0x04 out (RTAO, RT GI, the colour-memory trace;
// the sun shadow rays ask for 0x10 / 0x20 only). detroit_rt_scene_instances multiplies their matrix by the CPU's.
constexpr std::uint8_t kMaskShadowMap = 0x04u;
// 0x08 (Dec 8 2026, RT glass, roadmap C1): the game's glass (see-through, static, its pixel shader gathers the game's
// cubemaps, no cut-out test), only while RtPocGlass is on. Added to the instance's usual bits, so every other ray type
// sees it as before; the glass pass's camera rays ask for 0x08 only (detroit_rt_glass).
constexpr std::uint8_t kMaskGlass = 0x08u;

// The game's main camera (_mView, world -> view, column-major) per frame key (matrices buffer + base), noted while the
// main view's draws are recorded; the fill takes the chosen frame's to place shadow-map objects.
struct MainViewEntry {
  std::uint64_t key = 0u;
  std::array<float, 16> view = {};
  // Dec 12 2026: this frame's TAA jitter as an NDC offset (S_PASS _mJitteredProjection - _mNoJitterProjection, column 2,
  // over w), z = _mNoJitterProjection[1][1] (its y sign), w = 1 when read. The SSR constants the RT passes use have no
  // jitter (glass jitter probe: [2][0] = [2][1] = 0 every frame), the game's raster does.
  std::array<float, 4> jitter = {};
  // Dec 12 2026 (match check: the SSR constants' depth is ~1.7 % off the raster's): _mJitteredProjection's depth terms
  // [10], [14], [11], [15]: device depth = ([10] z + [14]) / ([11] z + [15]) for a view-space z.
  std::array<float, 4> depth = {};
  // ... and its x / y terms [0], [5], [8], [9] (the raster's exact camera ray, jitter included; Dec 12 2026).
  std::array<float, 4> xy = {};
};
std::mutex g_main_view_mutex;
std::array<MainViewEntry, 16> g_main_views = {};
std::size_t g_main_view_next = 0u;

void NoteMainViewFor(std::uint64_t key, const std::array<float, 16>& view, const std::array<float, 12>& jitter) {
  const std::array<float, 4> offsets = {jitter[0], jitter[1], jitter[2], jitter[3]};
  const std::array<float, 4> depth = {jitter[4], jitter[5], jitter[6], jitter[7]};
  const std::array<float, 4> xy = {jitter[8], jitter[9], jitter[10], jitter[11]};
  const std::lock_guard lock(g_main_view_mutex);
  for (auto& e : g_main_views) {
    if (e.key == key) {
      e.view = view;
      if (jitter[3] > 0.5f) {
        e.jitter = offsets;
        e.depth = depth;
        e.xy = xy;
      }
      return;
    }
  }
  g_main_views[g_main_view_next] = {key, view, offsets, depth, xy};
  g_main_view_next = (g_main_view_next + 1u) % g_main_views.size();
}

[[nodiscard]] bool MainJitterFor(std::uint64_t key, std::array<float, 4>* jitter, std::array<float, 4>* depth,
                                 std::array<float, 4>* xy) {
  const std::lock_guard lock(g_main_view_mutex);
  for (const auto& e : g_main_views) {
    if (e.key == key && key != 0u && e.jitter[3] > 0.5f) {
      *jitter = e.jitter;
      *depth = e.depth;
      *xy = e.xy;
      return true;
    }
  }
  return false;
}

[[nodiscard]] bool MainViewFor(std::uint64_t key, std::array<float, 16>* view) {
  const std::lock_guard lock(g_main_view_mutex);
  for (const auto& e : g_main_views) {
    if (e.key == key && key != 0u) {
      *view = e.view;
      return true;
    }
  }
  return false;
}

// Column-major 4x4 product a * b.
[[nodiscard]] std::array<float, 16> MatMul(const std::array<float, 16>& a, const std::array<float, 16>& b) {
  std::array<float, 16> out = {};
  for (int c = 0; c < 4; ++c) {
    for (int r = 0; r < 4; ++r) {
      float sum = 0.f;
      for (int k = 0; k < 4; ++k) sum += a[k * 4 + r] * b[c * 4 + k];
      out[c * 4 + r] = sum;
    }
  }
  return out;
}

// Inverse of a rigid column-major 4x4 (rotation + translation): R^T and -R^T t (RT glass, Dec 8 2026).
[[nodiscard]] std::array<float, 16> RigidInverse(const std::array<float, 16>& m) {
  std::array<float, 16> out = {};
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) out[c * 4 + r] = m[r * 4 + c];
  }
  for (int r = 0; r < 3; ++r) out[12 + r] = -(m[r * 4 + 0] * m[12] + m[r * 4 + 1] * m[13] + m[r * 4 + 2] * m[14]);
  out[15] = 1.f;
  return out;
}

// Native RT step 2: the sun for shading reflection hits, read from the main view's S_PASS with its camera (direction in
// that view space: row 2 of _mCascadeMatrix[0][0], toward the sun; _cSunColor; _uiCascadedUsed), and the brightness
// calibration (sun light scale, fitted to what the screen shows at hits it shows: NoteFrameCounters).
// The game's bindless set its main-view draws use now (Dec 8 2026 bug skim: the trace bound the LAST fill's set while
// this frame's draws index the game's new set; the game binds a new set every frame). Published from AddRecord,
// taken by RecordReflectionScene into the scene slot it records, and used by that slot's fill.
std::mutex g_frame_set_mutex;
std::uint64_t g_frame_set = 0u;
std::uint64_t g_frame_set_layout = 0u;
std::array<std::uint32_t, 16> g_frame_set_offsets = {};
thread_local std::array<std::uint32_t, 16> t_bound_offsets = {};
thread_local std::uint64_t t_bound_set = 0u;         // the set RecordReflectionScene took for the pass being recorded
thread_local std::uint64_t t_bound_set_layout = 0u;
std::atomic<std::uint64_t> g_set_not_this_frame{0u};  // fills whose bound set no draw of the frame used (no entries)

