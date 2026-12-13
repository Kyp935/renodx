// ---- In-shader glass (Dec 12 2026; notes\Features\RT glass.md "In-shader glass") -------------------------------------
// the author (The Hostage's broken glass): "there has to be a proper way to fix this instead of a bandaid fix". The RT glass
// change is added inside the game's own glass pixel shaders (glass_spirv.hpp), so coverage, TAA jitter, normal maps,
// fog and draw order are the game's. Here:
//  - vkCreateShaderModule: a patched copy of every glass pixel shader (SPIR-V names S_IBL_ARRAY);
//  - the game's pipeline layouts (from the layer's own layout tracking, NoteLayout): set layouts and push ranges, for an extended layout (the game's sets, empty set
//    layouts up to set 6, DGI's set 7: the change and glass depth images);
//  - vkCreateGraphicsPipelines: the game gets its own pipeline unchanged; for glass blending (ONE or SRC_ALPHA source,
//    not additive) with a patched shader a TWIN is made (patched shader + extended layout);
//  - vkCmdBindPipeline (HookCmdBindPipeline): the twin is bound in the original's place, with DGI's set, only while the
//    images exist and the glass pass published within the last 100 ms and Glass Reflections is on; otherwise the
//    game's own pipeline (no risk of a patched shader without its set); draws bind the set again (draw events);
//  - the glass pass writes the device depth of in-shader glass (set 1 binding 30), the SSR runtime copies the steadied
//    change into a fixed image and publishes both (PublishGlassInShader); the composite leaves those pixels alone.
// Only with RT reflections, see-through leaves and Glass Reflections on at start (pipelines are made at load), the bind
// hook installed (ray tracing ready), and the test ini key RtPocGlassInShader (default 1) not 0.
namespace glass_in_shader {

constexpr std::uint32_t kSet = 7u;  // DGI's set in the extended layouts (the game's glass layouts use sets 0-2)
constexpr std::uint64_t kPublishMaxAgeUs = 100000u;

struct LayoutInfo {
  std::vector<VkDescriptorSetLayout> sets;
  std::vector<VkPushConstantRange> push;
  VkPipelineLayout extended = VK_NULL_HANDLE;
  bool extended_failed = false;
};
struct Twin {
  VkPipeline pipeline = VK_NULL_HANDLE;
  VkPipelineLayout layout = VK_NULL_HANDLE;
};

std::shared_mutex g_mutex;
std::unordered_map<std::uint64_t, LayoutInfo> g_layouts;      // the game's pipeline layout -> its sets
std::unordered_map<std::uint64_t, VkShaderModule> g_modules;  // the game's glass module -> patched copy
// Dec 13 2026 (items 38 / 40): the game's refractive glass modules (integer output) patched inside the cubemap term
// (glass_spirv.hpp): their pipelines blend nothing, so they get a twin without the blend test.
std::unordered_set<std::uint64_t> g_refract_modules;
std::atomic<std::uint64_t> g_modules_refract{0u};
// Dec 13 2026 (the author: glass reflections vanish while the camera moves; the game draws this glass before DGI's glass
// pass, so it reads the previous frame's plane): the patched shaders reproject through the game's own S_PASS
// (glass_spirv.hpp `reproject`). Test ini key RtPocGlassReproject (default 1; 0 = as before), read once at start.
std::atomic<std::uint64_t> g_modules_reproj{0u};
[[nodiscard]] bool ReprojectWanted() {
  static const bool wanted = ReadPresetValue("RtPocGlassReproject", 1.f) >= 0.5f;
  return wanted;
}
std::unordered_map<std::uint64_t, Twin> g_twins;              // the game's glass pipeline -> its twin
std::atomic<bool> g_has_twins{false};
VkDescriptorSetLayout g_set_layout = VK_NULL_HANDLE;
VkDescriptorSetLayout g_empty_layout = VK_NULL_HANDLE;
VkDescriptorPool g_pool = VK_NULL_HANDLE;
std::uint32_t g_pool_sets_left = 0u;
std::atomic<std::uint64_t> g_set{0u};           // the current set (VkDescriptorSet), 0 = none
std::atomic<bool> g_fragment_stores{false};     // fragmentStoresAndAtomics enabled at device creation (rt_device.inl)
std::uint64_t g_set_marks_view = 0u;            // the marks view the current set holds (publisher thread)

// The glass match check (Dec 12 2026, test builds only; ini RtPocGlassCheck=1, read once; needs fragmentStoresAndAtomics):
// the patched shaders also write where they drew (glass_spirv.hpp marks, set 7 binding 2) for the composite to compare.
[[nodiscard]] bool MarksWanted() {
  static const bool wanted = renodx::games::detroitbecomehuman::kTestLogs
                             && g_fragment_stores.load(std::memory_order_acquire)
                             && ReadPresetValue("RtPocGlassCheck", 0.f) >= 0.5f;
  return wanted;
}
std::atomic<std::uint64_t> g_published_us{0u};  // the glass pass's last publish
std::uint64_t g_set_change_view = 0u, g_set_depth_view = 0u;  // the views the current set holds (publisher thread)

// Counts (test log, 5 s): modules patched / refused, twins made / failed, binds swapped / kept.
std::atomic<std::uint64_t> g_modules_patched{0u}, g_modules_refused{0u}, g_twins_made{0u}, g_twins_failed{0u};
std::atomic<std::uint64_t> g_binds_swapped{0u}, g_binds_kept{0u}, g_sets_made{0u};
std::mutex g_refused_mutex;
std::unordered_map<std::string, std::uint64_t> g_refused;  // PatchGlassModule's reason -> count

// The next functions (Material Colors' hooks when it has one for the name, else the next layer's).
PFN_vkCreateShaderModule g_next_create_module = nullptr;
PFN_vkDestroyShaderModule g_next_destroy_module = nullptr;
PFN_vkCreateGraphicsPipelines g_next_create_pipelines = nullptr;
PFN_vkDestroyPipeline g_next_destroy_pipeline = nullptr;

// Dec 12 2026 (first run: never on): only the settings are decided once; the Vulkan functions and "ray tracing ready"
// are checked on every call (the first call can come before RT has loaded its functions). The decision is logged once.
[[nodiscard]] bool Wanted() {
  static const int settings = [] {
    if (!ReflectionsWanted()) return 1;
    if (!LeavesWanted()) return 2;
    // The saved setting (the live option is not loaded yet when the hooks are set up: first run Dec 12 read "off").
    if (!kGlassReflectionsAllowed || (ReadPresetValue("RtPocGlass", 0.f) < 0.5f && !ReflectionGlassEnabled())) return 3;
    if (ReadPresetValue("RtPocGlassInShader", 1.f) < 0.5f) return 4;
    return 0;
  }();
  const bool functions = g_vk.create_graphics_pipelines != nullptr && g_vk.destroy_pipeline != nullptr
                         && g_vk.create_shader_module != nullptr && g_vk.destroy_shader_module != nullptr
                         && g_vk.create_pipeline_layout != nullptr && g_vk.destroy_pipeline_layout != nullptr
                         && g_vk.create_set_layout != nullptr && g_vk.create_descriptor_pool != nullptr
                         && g_vk.allocate_descriptor_sets != nullptr && g_vk.update_descriptor_sets != nullptr
                         && g_vk.cmd_bind_sets != nullptr && g_vk.cmd_bind_pipeline != nullptr;
  const bool ready = g_ray_tracing_ready.load(std::memory_order_acquire);
  const bool wanted = settings == 0 && functions && ready;
  static std::atomic<bool> logged{false};
  if ((wanted || (functions && ready)) && !logged.exchange(true)) {
    static constexpr const char* kWhy[] = {"on", "off: RT reflections off", "off: see-through leaves off",
                                           "off: Glass Reflections off at start", "off: RtPocGlassInShader=0"};
    LogText(std::format("in-shader glass: {}", kWhy[std::clamp(settings, 0, 4)]));
  }
  return wanted;
}

// DGI's set layout (binding 0: the change, rgba16f; 1: the glass plane, rgba32f; 2: the match marks, r32ui; fragment stage) and an empty one.
[[nodiscard]] bool EnsureSetLayouts(VkDevice device) {
  if (g_set_layout != VK_NULL_HANDLE && g_empty_layout != VK_NULL_HANDLE) return true;
  const std::array<VkDescriptorSetLayoutBinding, 3> bindings = {{
      {0u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
      {1u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
      {2u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},  // the match check's marks
  }};
  if (g_set_layout == VK_NULL_HANDLE) {
    const VkDescriptorSetLayoutCreateInfo info = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0u,
                                                  MarksWanted() ? 3u : 2u, bindings.data()};
    if (g_vk.create_set_layout(device, &info, nullptr, &g_set_layout) != VK_SUCCESS) {
      g_set_layout = VK_NULL_HANDLE;
      return false;
    }
  }
  if (g_empty_layout == VK_NULL_HANDLE) {
    const VkDescriptorSetLayoutCreateInfo info = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0u, 0u,
                                                  nullptr};
    if (g_vk.create_set_layout(device, &info, nullptr, &g_empty_layout) != VK_SUCCESS) {
      g_empty_layout = VK_NULL_HANDLE;
      return false;
    }
  }
  return true;
}

// The game's layout + empty sets + DGI's set 7 (identical sets 0..n-1 and push ranges: compatible with the game's
// own binds for those sets). Called with g_mutex held exclusively.
[[nodiscard]] VkPipelineLayout ExtendedLayout(VkDevice device, VkPipelineLayout game) {
  const auto found = g_layouts.find(Opaque(game));
  if (found == g_layouts.end()) return VK_NULL_HANDLE;
  LayoutInfo& info = found->second;
  if (info.extended != VK_NULL_HANDLE || info.extended_failed) return info.extended;
  info.extended_failed = true;
  if (info.sets.size() > kSet || !EnsureSetLayouts(device)) return VK_NULL_HANDLE;
  std::vector<VkDescriptorSetLayout> sets = info.sets;
  for (const VkDescriptorSetLayout s : sets) {
    if (s == VK_NULL_HANDLE) return VK_NULL_HANDLE;  // a hole the game left: not extended
  }
  while (sets.size() < kSet) sets.push_back(g_empty_layout);
  sets.push_back(g_set_layout);
  const VkPipelineLayoutCreateInfo create = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0u,
                                             static_cast<std::uint32_t>(sets.size()), sets.data(),
                                             static_cast<std::uint32_t>(info.push.size()),
                                             info.push.empty() ? nullptr : info.push.data()};
  VkPipelineLayout layout = VK_NULL_HANDLE;
  if (g_vk.create_pipeline_layout(device, &create, nullptr, &layout) != VK_SUCCESS) return VK_NULL_HANDLE;
  info.extended = layout;  // kept for the session: binds use it every frame
  info.extended_failed = false;
  return layout;
}

VKAPI_ATTR VkResult VKAPI_CALL HookCreateShaderModule(VkDevice device, const VkShaderModuleCreateInfo* info,
                                                      const VkAllocationCallbacks* allocator, VkShaderModule* module) {
  const VkResult result = g_next_create_module(device, info, allocator, module);
  if (result != VK_SUCCESS || info == nullptr || module == nullptr || info->pCode == nullptr || info->codeSize < 20u) {
    return result;
  }
  try {
    const std::string_view bytes(reinterpret_cast<const char*>(info->pCode), info->codeSize);
    if (bytes.find("S_IBL_ARRAY") == std::string_view::npos) return result;
    // Tolerance: 0.2 % of the fragment's distance from DGI's plane (the same triangle from the same data; the scene
    // depth check found the solid copy within 0.1 % of the game's depth on 91 % of pixels).
    const auto patched =
        glass_spirv::PatchGlassModule(info->pCode, info->codeSize / 4u, kSet, 0.002f, MarksWanted(), ReprojectWanted());
    if (patched.words.empty()) {
      g_modules_refused.fetch_add(1u, std::memory_order_relaxed);
      const std::lock_guard lock(g_refused_mutex);
      ++g_refused[patched.why];
      return result;
    }
    VkShaderModuleCreateInfo copy = *info;
    copy.pNext = nullptr;
    copy.codeSize = patched.words.size() * 4u;
    copy.pCode = patched.words.data();
    VkShaderModule ours = VK_NULL_HANDLE;
    if (g_vk.create_shader_module(device, &copy, nullptr, &ours) == VK_SUCCESS) {
      const std::unique_lock lock(g_mutex);
      g_modules[Opaque(*module)] = ours;
      if (patched.refractive) {
        g_refract_modules.insert(Opaque(*module));
        g_modules_refract.fetch_add(1u, std::memory_order_relaxed);
      } else {
        g_refract_modules.erase(Opaque(*module));
      }
      g_modules_patched.fetch_add(1u, std::memory_order_relaxed);
      if (patched.reprojected) g_modules_reproj.fetch_add(1u, std::memory_order_relaxed);
    }
  } catch (...) {
  }
  return result;
}

VKAPI_ATTR void VKAPI_CALL HookDestroyShaderModule(VkDevice device, VkShaderModule module,
                                                   const VkAllocationCallbacks* allocator) {
  VkShaderModule ours = VK_NULL_HANDLE;
  if (module != VK_NULL_HANDLE) {
    const std::unique_lock lock(g_mutex);
    const auto found = g_modules.find(Opaque(module));
    if (found != g_modules.end()) {
      ours = found->second;
      g_modules.erase(found);
    }
    g_refract_modules.erase(Opaque(module));
  }
  if (ours != VK_NULL_HANDLE) g_vk.destroy_shader_module(device, ours, nullptr);
  g_next_destroy_module(device, module, allocator);
}

// A new game pipeline layout (the layer's LayerObserveCreatePipelineLayout -> rt_poc::OnPipelineLayoutCreated): its set
// layouts and push ranges, for the extended layout. A reused handle starts over (its old extended layout is kept).
void NoteLayout(VkPipelineLayout layout, const VkPipelineLayoutCreateInfo* info) {
  if (layout == VK_NULL_HANDLE || info == nullptr || !Wanted()) return;
  try {
    LayoutInfo entry;
    if (info->pSetLayouts != nullptr) entry.sets.assign(info->pSetLayouts, info->pSetLayouts + info->setLayoutCount);
    if (info->pPushConstantRanges != nullptr) {
      entry.push.assign(info->pPushConstantRanges, info->pPushConstantRanges + info->pushConstantRangeCount);
    }
    const std::unique_lock lock(g_mutex);
    g_layouts[Opaque(layout)] = std::move(entry);
  } catch (...) {
  }
}

[[nodiscard]] bool GlassBlend(const VkGraphicsPipelineCreateInfo& info) {
  const auto* blend = info.pColorBlendState;
  if (blend == nullptr || blend->attachmentCount == 0u || blend->pAttachments == nullptr) return false;
  const auto& a = blend->pAttachments[0];
  if (a.blendEnable != VK_TRUE || a.dstColorBlendFactor == VK_BLEND_FACTOR_ONE) return false;  // additive: not glass
  return a.srcColorBlendFactor == VK_BLEND_FACTOR_ONE || a.srcColorBlendFactor == VK_BLEND_FACTOR_SRC_ALPHA;
}

VKAPI_ATTR VkResult VKAPI_CALL HookCreateGraphicsPipelines(VkDevice device, VkPipelineCache cache,
                                                           std::uint32_t count,
                                                           const VkGraphicsPipelineCreateInfo* infos,
                                                           const VkAllocationCallbacks* allocator,
                                                           VkPipeline* pipelines) {
  const VkResult result = g_next_create_pipelines(device, cache, count, infos, allocator, pipelines);
  if (result < VK_SUCCESS || infos == nullptr || pipelines == nullptr) return result;
  try {
    for (std::uint32_t i = 0u; i < count; ++i) {
      if (pipelines[i] == VK_NULL_HANDLE || infos[i].pStages == nullptr) continue;
      const bool blend = GlassBlend(infos[i]);
      std::vector<VkPipelineShaderStageCreateInfo> stages(infos[i].pStages, infos[i].pStages + infos[i].stageCount);
      VkPipelineLayout extended = VK_NULL_HANDLE;
      {
        const std::unique_lock lock(g_mutex);
        bool swapped = false;
        for (auto& stage : stages) {
          if (stage.stage != VK_SHADER_STAGE_FRAGMENT_BIT) continue;
          const auto m = g_modules.find(Opaque(stage.module));
          if (m == g_modules.end()) break;
          // Glass that blends (patched at its returns), or the refractive glass (patched inside, no blending).
          if (!blend && g_refract_modules.count(Opaque(stage.module)) == 0u) break;
          stage.module = m->second;
          swapped = true;
        }
        if (!swapped) continue;
        extended = ExtendedLayout(device, infos[i].layout);
      }
      if (extended == VK_NULL_HANDLE) {
        g_twins_failed.fetch_add(1u, std::memory_order_relaxed);
        continue;
      }
      VkGraphicsPipelineCreateInfo copy = infos[i];
      copy.stageCount = static_cast<std::uint32_t>(stages.size());
      copy.pStages = stages.data();
      copy.layout = extended;
      copy.flags &= ~static_cast<VkPipelineCreateFlags>(VK_PIPELINE_CREATE_DERIVATIVE_BIT);
      copy.basePipelineHandle = VK_NULL_HANDLE;
      copy.basePipelineIndex = -1;
      VkPipeline twin = VK_NULL_HANDLE;
      // Dec 12 2026: NOT the game's pipeline cache. After the twins (a new set with every patcher change) went into the
      // game's ShaderCache\VkPipelineCache.bin, the game crashed in the driver while saving it (vkGetPipelineCacheData;
      // four starts in a row, gone with the file moved away). Not the size (the game's own fresh cache is as large);
      // the exact mechanism is not proven (notes\Features\RT glass history.md), so this is a workaround. The driver's
      // own disk cache still keeps their compiled code between starts.
      (void)cache;
      if (g_vk.create_graphics_pipelines(device, VK_NULL_HANDLE, 1u, &copy, nullptr, &twin) == VK_SUCCESS
          && twin != VK_NULL_HANDLE) {
        const std::unique_lock lock(g_mutex);
        g_twins[Opaque(pipelines[i])] = {twin, extended};
        g_has_twins.store(true, std::memory_order_release);
        g_twins_made.fetch_add(1u, std::memory_order_relaxed);
      } else {
        g_twins_failed.fetch_add(1u, std::memory_order_relaxed);
      }
    }
  } catch (...) {
  }
  return result;
}

VKAPI_ATTR void VKAPI_CALL HookDestroyPipeline(VkDevice device, VkPipeline pipeline,
                                               const VkAllocationCallbacks* allocator) {
  VkPipeline twin = VK_NULL_HANDLE;
  if (pipeline != VK_NULL_HANDLE && g_has_twins.load(std::memory_order_acquire)) {
    const std::unique_lock lock(g_mutex);
    const auto found = g_twins.find(Opaque(pipeline));
    if (found != g_twins.end()) {
      twin = found->second.pipeline;
      g_twins.erase(found);
    }
  }
  // The game destroys its pipeline once the GPU is done with it; the twin was bound in its place, so it is done too.
  if (twin != VK_NULL_HANDLE) g_vk.destroy_pipeline(device, twin, nullptr);
  g_next_destroy_pipeline(device, pipeline, allocator);
}

// Is a glass pipeline's twin usable now? (The bind hook: the original is bound otherwise.)
[[nodiscard]] bool TwinFor(VkPipeline pipeline, Twin* twin, VkDescriptorSet* set) {
  if (!g_has_twins.load(std::memory_order_acquire)) return false;
  const std::uint64_t current = g_set.load(std::memory_order_acquire);
  if (current == 0u || !ReflectionGlassEnabled()) return false;
  const std::uint64_t published = g_published_us.load(std::memory_order_acquire);
  const auto now = static_cast<std::uint64_t>(NowUs());
  if (published == 0u || now < published || now - published > kPublishMaxAgeUs) return false;
  {
    const std::shared_lock lock(g_mutex);
    const auto found = g_twins.find(Opaque(pipeline));
    if (found == g_twins.end()) return false;
    *twin = found->second;
  }
  *set = reinterpret_cast<VkDescriptorSet>(current);
  return true;
}

// The game's own glass pipeline although it has a twin (not ready): counted for the log.
void NoteKept(VkPipeline pipeline) {
  if (!g_has_twins.load(std::memory_order_acquire)) return;
  const std::shared_lock lock(g_mutex);
  if (g_twins.count(Opaque(pipeline)) != 0u) g_binds_kept.fetch_add(1u, std::memory_order_relaxed);
}

// The SSR runtime, after the glass pass and the copy of its steadied change: the two images the twins read (GENERAL).
// A new pair of views gets a new set (the old one may still be in flight; sets are not freed, image pairs change only
// with the render size).
void Publish(VkDevice device, VkImageView change, VkImageView depth, VkImageView marks) {
  if (!Wanted() || change == VK_NULL_HANDLE || depth == VK_NULL_HANDLE || marks == VK_NULL_HANDLE) return;
  if (Opaque(change) != g_set_change_view || Opaque(depth) != g_set_depth_view || Opaque(marks) != g_set_marks_view) {
    {
      // Dec 13 2026 (RT code skim): under g_mutex, as ExtendedLayout calls it on the pipeline-creation threads (two
      // threads could both create the layouts).
      const std::unique_lock lock(g_mutex);
      if (!EnsureSetLayouts(device)) return;
    }
    if (g_pool == VK_NULL_HANDLE || g_pool_sets_left == 0u) {
      const VkDescriptorPoolSize size = {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 96u};
      const VkDescriptorPoolCreateInfo info = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0u, 32u, 1u,
                                               &size};
      VkDescriptorPool pool = VK_NULL_HANDLE;
      if (g_vk.create_descriptor_pool(device, &info, nullptr, &pool) != VK_SUCCESS) return;
      g_pool = pool;  // an old full pool stays alive (its sets may be in flight)
      g_pool_sets_left = 32u;
    }
    const VkDescriptorSetAllocateInfo allocate = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, g_pool, 1u,
                                                  &g_set_layout};
    VkDescriptorSet set = VK_NULL_HANDLE;
    if (g_vk.allocate_descriptor_sets(device, &allocate, &set) != VK_SUCCESS) return;
    --g_pool_sets_left;
    const VkDescriptorImageInfo change_info = {VK_NULL_HANDLE, change, VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo depth_info = {VK_NULL_HANDLE, depth, VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo marks_info = {VK_NULL_HANDLE, marks, VK_IMAGE_LAYOUT_GENERAL};
    const std::array<VkWriteDescriptorSet, 3> writes = {{
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 0u, 0u, 1u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
         &change_info, nullptr, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 1u, 0u, 1u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
         &depth_info, nullptr, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 2u, 0u, 1u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
         &marks_info, nullptr, nullptr},
    }};
    g_vk.update_descriptor_sets(device, MarksWanted() ? 3u : 2u, writes.data(), 0u, nullptr);
    g_set_change_view = Opaque(change);
    g_set_depth_view = Opaque(depth);
    g_set_marks_view = Opaque(marks);
    g_set.store(Opaque(set), std::memory_order_release);
    g_sets_made.fetch_add(1u, std::memory_order_relaxed);
  }
  g_published_us.store(static_cast<std::uint64_t>(NowUs()), std::memory_order_release);
}

// Is this game pipeline a glass pipeline with a twin? (OnInitPipeline: the glass entry's in-shader bit.)
[[nodiscard]] bool HasTwin(std::uint64_t pipeline) {
  if (!g_has_twins.load(std::memory_order_acquire)) return false;
  const std::shared_lock lock(g_mutex);
  return g_twins.count(pipeline) != 0u;
}

[[nodiscard]] bool Active() { return Wanted() && g_has_twins.load(std::memory_order_acquire); }

PFN_vkVoidFunction FindDeviceFunction(const char* name) {
  if (name == nullptr || !Wanted()) return nullptr;
  const auto next = [name](PFN_vkVoidFunction fallback) {
    const PFN_vkVoidFunction albedo = albedo_probe::FindDeviceFunction(name);
    return albedo != nullptr ? albedo : fallback;
  };
  if (std::strcmp(name, "vkCreateShaderModule") == 0) {
    g_next_create_module = reinterpret_cast<PFN_vkCreateShaderModule>(
        next(reinterpret_cast<PFN_vkVoidFunction>(g_vk.create_shader_module)));
    return reinterpret_cast<PFN_vkVoidFunction>(&HookCreateShaderModule);
  }
  if (std::strcmp(name, "vkDestroyShaderModule") == 0) {
    g_next_destroy_module = reinterpret_cast<PFN_vkDestroyShaderModule>(
        next(reinterpret_cast<PFN_vkVoidFunction>(g_vk.destroy_shader_module)));
    return reinterpret_cast<PFN_vkVoidFunction>(&HookDestroyShaderModule);
  }
  // Pipeline layouts: NOT hooked here (Dec 12 2026, second run: hooking them replaced the layer's own layout tracking,
  // LayerObserveCreatePipelineLayout, and the SSR pass stopped); the layer hands each layout to
  // rt_poc::OnPipelineLayoutCreated, which calls NoteLayout.
  if (std::strcmp(name, "vkCreateGraphicsPipelines") == 0) {
    g_next_create_pipelines = reinterpret_cast<PFN_vkCreateGraphicsPipelines>(
        next(reinterpret_cast<PFN_vkVoidFunction>(g_vk.create_graphics_pipelines)));
    return reinterpret_cast<PFN_vkVoidFunction>(&HookCreateGraphicsPipelines);
  }
  if (std::strcmp(name, "vkDestroyPipeline") == 0) {
    g_next_destroy_pipeline = reinterpret_cast<PFN_vkDestroyPipeline>(
        next(reinterpret_cast<PFN_vkVoidFunction>(g_vk.destroy_pipeline)));
    return reinterpret_cast<PFN_vkVoidFunction>(&HookDestroyPipeline);
  }
  return nullptr;
}

std::string StatusLine() {
  std::string refused;
  {
    const std::lock_guard lock(g_refused_mutex);
    for (const auto& [why, n] : g_refused) refused += std::format("{}{} {}", refused.empty() ? "" : ", ", why, n);
  }
  return std::format("in-shader glass: modules patched {} (refractive {}; reprojected {}{}; refused {}{}{}), twins "
                     "made {} (failed {}), sets {}; binds (5 s) twin {} / game's own {}",
                     g_modules_patched.load(), g_modules_refract.load(), g_modules_reproj.load(),
                     ReprojectWanted() ? "" : ", RtPocGlassReproject=0", g_modules_refused.load(),
                     refused.empty() ? "" : ": ", refused,
                     g_twins_made.load(), g_twins_failed.load(), g_sets_made.load(),
                     g_binds_swapped.exchange(0u), g_binds_kept.exchange(0u));
}

}  // namespace glass_in_shader

bool GlassTwinBind(VkCommandBuffer command_buffer, VkPipeline pipeline) {
  if (!glass_in_shader::g_has_twins.load(std::memory_order_acquire) || pipeline == VK_NULL_HANDLE) return false;
  glass_in_shader::Twin twin;
  VkDescriptorSet set = VK_NULL_HANDLE;
  auto& state = StateFor(Opaque(command_buffer));
  if (!glass_in_shader::TwinFor(pipeline, &twin, &set)) {
    state.glass_twin_layout = 0u;
    glass_in_shader::NoteKept(pipeline);
    return false;
  }
  g_vk.cmd_bind_pipeline(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, twin.pipeline);
  g_vk.cmd_bind_sets(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, twin.layout, glass_in_shader::kSet, 1u, &set, 0u,
                     nullptr);
  state.glass_twin_layout = Opaque(twin.layout);
  state.glass_twin_set = Opaque(set);
  glass_in_shader::g_binds_swapped.fetch_add(1u, std::memory_order_relaxed);
  return true;
}

// Before a draw (ReShade draw events, before the draw is recorded): set 7 again while a twin is bound.
void GlassTwinBeforeDraw(std::uint64_t command_buffer) {
  if (!glass_in_shader::g_has_twins.load(std::memory_order_relaxed)) return;
  const auto& state = StateFor(command_buffer);
  if (state.glass_twin_layout == 0u || state.glass_twin_set == 0u) return;
  const auto set = reinterpret_cast<VkDescriptorSet>(state.glass_twin_set);
  g_vk.cmd_bind_sets(reinterpret_cast<VkCommandBuffer>(command_buffer), VK_PIPELINE_BIND_POINT_GRAPHICS,
                     reinterpret_cast<VkPipelineLayout>(state.glass_twin_layout), glass_in_shader::kSet, 1u, &set, 0u,
                     nullptr);
}

bool OnDrawForGlassTwin(reshade::api::command_list* cmd_list, std::uint32_t, std::uint32_t, std::uint32_t,
                        std::uint32_t) {
  GlassTwinBeforeDraw(cmd_list->get_native());
  return false;
}

std::string GlassInShaderStatus() { return glass_in_shader::Wanted() ? glass_in_shader::StatusLine() : std::string(); }

bool GlassHasTwin(std::uint64_t pipeline) { return glass_in_shader::HasTwin(pipeline); }
bool GlassInShaderActive() { return glass_in_shader::Active(); }
void PublishGlassInShader(VkDevice device, VkImageView change, VkImageView depth, VkImageView marks) {
  glass_in_shader::Publish(device, change, depth, marks);
}
void PublishGlassViews(VkImageView identity, VkImageView marks) {
  g_glass_identity_view.store(Opaque(identity), std::memory_order_release);
  g_glass_marks_view.store(Opaque(marks), std::memory_order_release);
}
void NoteFragmentStores(bool on) { glass_in_shader::g_fragment_stores.store(on, std::memory_order_release); }

void GlassNoteLayout(VkPipelineLayout layout, const VkPipelineLayoutCreateInfo* info) {
  glass_in_shader::NoteLayout(layout, info);
}
bool GlassCheckOn() { return glass_in_shader::MarksWanted(); }
std::atomic<std::uint64_t> g_in_shader_extent{0u};
void NoteGlassInShaderExtent(std::uint32_t width, std::uint32_t height) {
  g_in_shader_extent.store((static_cast<std::uint64_t>(width) << 32u) | height, std::memory_order_relaxed);
}
std::pair<std::uint32_t, std::uint32_t> GlassTargetExtent() {
  const std::uint64_t e = g_glass_composite_size.load(std::memory_order_relaxed);
  return {static_cast<std::uint32_t>(e >> 32u), static_cast<std::uint32_t>(e & 0xFFFFFFFFu)};
}
std::string GlassInShaderExtentText() {
  const std::uint64_t e = g_in_shader_extent.load(std::memory_order_relaxed);
  return std::format("{}x{}", e >> 32u, e & 0xFFFFFFFFu);
}
bool GlassCheckRequested() {
  return renodx::games::detroitbecomehuman::kTestLogs && ReadPresetValue("RtPocGlassCheck", 0.f) >= 0.5f;
}
