// Frame context capture: S_PASS constants, light arrays, shadow-map guard, the sun.
// Part of vulkan_layer.cpp: included at its original place inside it (rebuild Phase 2, Dec 11 2026: the code
// was moved unchanged, in the same order; not a standalone header).

// ---------------------------------------------------------------------------
// SSGI groundwork: capture Detroit's per-view S_PASS constant buffer.
// Detroit binds it at set 2 / binding 53 (UNIFORM_BUFFER_DYNAMIC, 4096 bytes)
// for its forward material draws only, so no fixed shader hash carries it.
// Descriptor writes tell us which sets hold it; vkCmdBindDescriptorSets gives
// the dynamic offset. The dynamic-offset index is not assumed: each candidate
// offset is validated against S_PASS's own near-plane fields. The main
// camera's projection is published to ssgi_state.hpp for the SSGI passes.
// ---------------------------------------------------------------------------
constexpr std::uint32_t kPassConstantsBinding = 53u;
constexpr VkDeviceSize kPassConstantsSize = 4096u;
// Byte offsets inside S_PASS (from the reflected SPIR-V of the material passes).
constexpr std::size_t kPassNoJitterProjection = 1408u;  // mat4[2], eye 0 used
constexpr std::size_t kPassFrameBufferViewportSize = 1744u;  // + one_on_size, _vViewportSize
constexpr std::size_t kPassClusterNearP = 3888u;  // _fNearP, _fInvNearP, _fFarP
constexpr std::size_t kPassLocalSceneExposure = 3944u;  // _fLocalSceneExposure (float)

// Contact shadows, phase 0 (read-only, log only): what the game's lit
// materials know about the sun and their light list. Read from the same
// main-camera S_PASS as above, plus the two light arrays of the same
// descriptor set (set 2, bindings 55/56: static uniform buffers in the lit
// material shaders). In Detroit's volumetric shader light 0 is the
// cascaded-shadow (sun) light whenever _uiCascadedUsed != 0; light types
// 2 = point, 3 = spot, 4 = projector, anything else = directional. Logged at
// most every few seconds and capped; nothing is published or changed.
// Off for release (it wrote ~270 lines per session). The sun and shadow-map
// capture that contact shadows use does not depend on it.
constexpr bool kContactProbeEnabled = false;
constexpr std::uint32_t kLightArray0Binding = 55u;  // S_LIGHT0[512], stride 112
constexpr std::uint32_t kLightArray1Binding = 56u;  // S_LIGHT1[512], stride 128
constexpr std::size_t kLightCount = 512u;
constexpr std::size_t kLight0Stride = 112u;
constexpr std::size_t kLight1Stride = 128u;
constexpr std::array<VkDeviceSize, 2u> kLightArraySizes = {
    kLightCount * kLight0Stride, kLightCount * kLight1Stride};
constexpr std::size_t kPassView = 128u;            // _mView, eye 0
constexpr std::size_t kPassSunColor = 1952u;       // _cSunColor, then _vSunDir
constexpr std::size_t kPassCascadeMatrix = 2064u;  // _mCascadeMatrix[eye 0][cascade 0]
constexpr std::size_t kPassCascadedUsed = 3568u;   // _LightSetup._uiCascadedUsed
constexpr std::size_t kPassIntensities = 3904u;    // IBL, GI, AO direct, AO indirect
constexpr std::size_t kPassNearFarPlane = 4008u;   // _fNearPlane, _fFarPlane
// Contact shadows, phase 2: the game's sun shadow maps, so contact shadows only
// darken where the sun reaches (no second darkening inside the game's own
// shadows). Lit materials bind the bindless g_rb2DShadowPassTextures[] at set 1,
// binding 19 (combined image samplers; element 0 = the cascades, 1 = the static
// map); S_PASS holds the matrices (offsets from the fog shader's SPIR-V).
// Tracked whether or not the probe logging above is on.
constexpr std::uint32_t kShadowTexturesSet = 1u;
constexpr std::uint32_t kShadowTexturesBinding = 19u;
constexpr std::size_t kPassStaticShadowMatrix = 3088u;  // _mViewSpaceToStaticShadowMapSpace[0]
constexpr std::size_t kPassCascadeAttenuation = 3216u;  // _vfCascadeShadowAttenuation
constexpr std::size_t kPassStaticBlurRadius = 3248u;    // _vfStaticShadowBlurRadius
constexpr std::size_t kPassCascadeParams = 3392u;       // _vfCascadeParams[8]
constexpr std::uint32_t kShadowLogs = 20u;
constexpr std::uint64_t kContactSunIntervalMs = 4000u;
constexpr std::uint64_t kContactLightsIntervalMs = 10000u;
constexpr std::uint32_t kContactSunLogs = 150u;
constexpr std::uint32_t kContactLightLogs = 60u;
namespace bootstrap = renodx::games::detroitbecomehuman::dlss::embedded;

struct LightArrayDescriptors {
  std::array<VkBuffer, 2u> buffers = {VK_NULL_HANDLE, VK_NULL_HANDLE};
  std::array<VkDeviceSize, 2u> offsets = {0u, 0u};
};

// The game's clustered light list (Dec 3 2026: Lamp Shadows, Micro-Shadows): the lit materials' set 2 holds, next to
// S_PASS (53) and the light arrays (55, 56), the cluster cells (27: {LightCount, LightFirstIndex} per cell, 3 per
// cluster) and the light indices (28), both storage buffers.
constexpr std::uint32_t kClusterCellsBinding = 27u;
constexpr std::uint32_t kClusterIndicesBinding = 28u;
// S_PASS _ClusterInfo (offsets from the material shaders' S_PASS: S_CLUSTER_INFO starts at 3584).
constexpr std::size_t kPassClusterProjMatrix = 3712u;  // _mClusterProjMatrix (mat4)
constexpr std::size_t kPassClusterDims = 3856u;        // _uiFinestMipWidth, Height, Depth, WidthHeight (uints)
constexpr std::size_t kPassClusterFactors = 3872u;     // _fZSliceGeomFactor, _fRcpLogZSliceGeomFactor, 2 x dummy,
                                                       // _fNearP, _fInvNearP, _fFarP, _fClusterCoincidentWithCamera

// One descriptor set's light arrays and cluster buffers (Dec 3 2026).
struct GameLightSet {
  std::array<VkBuffer, 2u> arrays = {VK_NULL_HANDLE, VK_NULL_HANDLE};
  std::array<VkDeviceSize, 2u> array_offsets = {0u, 0u};
  std::array<VkBuffer, 2u> cluster = {VK_NULL_HANDLE, VK_NULL_HANDLE};  // cells, indices
  std::array<VkDeviceSize, 2u> cluster_offsets = {0u, 0u};
  std::array<VkDeviceSize, 2u> cluster_ranges = {0u, 0u};
  [[nodiscard]] bool Complete() const {
    return arrays[0u] != VK_NULL_HANDLE && arrays[1u] != VK_NULL_HANDLE && cluster[0u] != VK_NULL_HANDLE
           && cluster[1u] != VK_NULL_HANDLE;
  }
};

struct PassDescriptor {
  VkBuffer buffer = VK_NULL_HANDLE;
  VkDeviceSize offset = 0u;
  // The same descriptor set's g_cbLightArray0 (Dec 2 2026 evening, item 5): light 0 is the sun whenever
  // _uiCascadedUsed != 0; its _uiSceneZoneBits say which scene zones it lights. Filled at the lookup (light0_sets).
  VkBuffer light0 = VK_NULL_HANDLE;
  VkDeviceSize light0_offset = 0u;
  // The same set's light arrays and cluster buffers (Dec 3 2026; filled at the lookup from game_light_sets).
  GameLightSet lights;
  // contact::g_light_buffers_generation at that lookup (under the probe lock; Dec 3 2026 review).
  std::uint32_t lights_generation = 0u;
};

// g_rb2DShadowPassTextures elements 0 and 1 of one descriptor set.
struct ShadowTextureDescriptors {
  std::array<VkImageView, 2u> views = {VK_NULL_HANDLE, VK_NULL_HANDLE};
  std::array<VkImageLayout, 2u> layouts = {VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_UNDEFINED};
  bool used = false;  // seen with a main-camera capture (kept when the map is trimmed)
};

// The shadow-map guard (Dec 3 2026 review, item 7): a followed view whose image is not looked up yet.
constexpr std::uint64_t kShadowImageUnknown = ~0ull;
constexpr std::uint32_t kShadowGuardLogs = 12u;  // "Detroit shadow-map guard:" lines per session

// An update-template entry that writes binding 19 from element first_element.
struct ShadowTemplateEntry {
  std::size_t offset = 0u;
  std::size_t stride = 0u;
  std::uint32_t first_element = 0u;
  std::uint32_t count = 0u;
};

// The last graphics descriptor set bound at set index 1 on this thread (the lit
// materials' bindless set) and the command buffer it was bound in.
struct GraphicsSetOne {
  VkCommandBuffer command_buffer = VK_NULL_HANDLE;
  VkDescriptorSet set = VK_NULL_HANDLE;
  VkPipelineLayout layout = VK_NULL_HANDLE;  // Dec 12 2026: the bind's pipeline layout (census: lookups by layout)
};
thread_local GraphicsSetOne t_graphics_set_one = {};
// Dec 12 2026 (root cause A, contact::g_shadow_set_any_bind): the last set-1 bind on this thread whose set holds the
// game's shadow maps (seen written at binding 19 elements 0-1), and the last set checked (binds repeat the same set
// for many draws, so the shadow-set table is read only when the set changes).
thread_local GraphicsSetOne t_shadow_set_one = {};
thread_local VkDescriptorSet t_set_one_checked = VK_NULL_HANDLE;
thread_local bool t_set_one_has_maps = false;
// Test builds (Dec 12 2026 probe): the command buffer of this thread's last capture that had no set-1 bind holding the
// maps yet, to count whether the same command buffer binds one later (then the capture could be finished there).
#ifdef DETROIT_TEST_TOOLS
thread_local VkCommandBuffer t_capture_without_maps = VK_NULL_HANDLE;
#endif
// Dec 12 2026 (contact::g_shadow_defer): this thread's capture being made had no set-1 bind holding the maps on its
// command buffer (ShadowSetForCapture), and a capture waiting for that command buffer's first such bind.
thread_local VkCommandBuffer t_capture_cb_without_maps = VK_NULL_HANDLE;
struct PendingContactSun {
  VkCommandBuffer command_buffer = VK_NULL_HANDLE;
  contact::Sun sun = {};
  std::uint64_t now = 0u;
};
thread_local PendingContactSun t_pending_contact_sun = {};
void FinishPendingContactSun(VkCommandBuffer command_buffer, VkDescriptorSet set);

struct PassProbeState {
  std::shared_mutex mutex;
  std::unordered_map<std::uint64_t, PassDescriptor> sets;
  std::unordered_map<std::uint64_t, std::size_t> templates;
  std::atomic<std::uint64_t> next_probe_ms = 0u;
  std::atomic<std::uint32_t> logged = 0u;
  std::atomic<std::uint32_t> misses_logged = 0u;
  std::atomic<std::uint32_t> subrect_logged = 0u;
  std::atomic<std::uint32_t> rejects_logged = 0u;
  // Largest main-camera draw area seen recently. A much smaller perspective
  // draw (a quarter-size auxiliary pass) must not overwrite the main camera.
  std::atomic<float> best_area = 0.f;
  std::atomic<std::uint64_t> best_area_ms = 0u;
  float last_p00 = 0.f;
  float last_p11 = 0.f;
  // Light 0's buffer per descriptor set (all builds, Dec 2 2026 evening, item 5: the sun's scene zones).
  std::unordered_map<std::uint64_t, std::pair<VkBuffer, VkDeviceSize>> light0_sets;
  // The light arrays and cluster buffers per descriptor set (Dec 3 2026; only while contact::LightListWanted()), and
  // the update templates' entries for the cluster buffers (bindings 27, 28).
  std::unordered_map<std::uint64_t, GameLightSet> game_light_sets;
  std::unordered_map<std::uint64_t, std::array<std::optional<std::size_t>, 2u>> cluster_templates;
  std::atomic<std::uint32_t> cluster_logged = 0u;
  // Every buffer remembered as a light array or cluster buffer (Dec 3 2026 review; vkDestroyBuffer checks it).
  std::unordered_set<std::uint64_t> light_buffers;
  std::atomic<bool> any_light_buffer = false;
  // Contact-shadow probe (log only).
  std::unordered_map<std::uint64_t, LightArrayDescriptors> light_sets;
  std::unordered_map<std::uint64_t, std::array<std::optional<std::size_t>, 2u>>
      light_templates;
  std::atomic<std::uint64_t> next_sun_ms = 0u;
  std::atomic<std::uint64_t> next_lights_ms = 0u;
  std::atomic<std::uint32_t> sun_logged = 0u;
  std::atomic<std::uint32_t> lights_logged = 0u;
  // The game's sun shadow maps per descriptor set (from descriptor writes).
  std::unordered_map<std::uint64_t, ShadowTextureDescriptors> shadow_sets;
  std::unordered_map<std::uint64_t, std::vector<ShadowTemplateEntry>> shadow_templates;
  // The data size those templates read (all their entries), for the sun takeover test's copy (Dec 8 2026).
  std::unordered_map<std::uint64_t, std::size_t> shadow_template_bytes;
  std::atomic<std::uint32_t> shadow_logged = 0u;
  std::atomic<std::uint32_t> shadow_fallback_logged = 0u;
  std::array<std::uint64_t, 3u> last_shadow_logged = {};  // known, view 0, view 1 (under mutex)
  // The views last found in a set used by the main camera. The game records
  // on several threads, each with its own copy of the bindless set, and some
  // copies are never written where the layer sees it (seen in game: about 2 of
  // 8 sets unknown, all known ones holding the same views). A capture with
  // such a set uses these instead, or the shadow map would switch on and off
  // between frames (flicker). Updated whenever a used set is rewritten.
  ShadowTextureDescriptors last_known_shadows;  // under mutex
  // The last non-empty cascades / static view any lookup found (Dec 10 2026, under mutex): a different one is a switch
  // of the game's shadow maps (contact::g_shadow_views_changed_ms).
  std::array<std::uint64_t, 2u> last_found_views = {};
  // The shadow-map guard (Dec 3 2026 review, item 7; only while contact::g_shadow_guard, under mutex): every view the
  // game wrote as element 0 or 1 of binding 19 and has not destroyed since, with its image (kShadowImageUnknown until
  // looked up at the next destroy event), and those images. Only live views are here (each leaves at its destroy), so
  // it holds a handful of entries.
  std::unordered_map<std::uint64_t, std::uint64_t> shadow_view_images;
  std::unordered_set<std::uint64_t> shadow_images;
  std::atomic<bool> any_shadow_view = false;        // shadow_view_images was ever filled (the events' fast exit)
  std::atomic<bool> shadow_images_pending = false;  // a view's image is still kShadowImageUnknown
  std::atomic<std::uint32_t> shadow_guard_logged = 0u;
};

PassProbeState& GetPassProbe() {
  static PassProbeState probe;
  return probe;
}

[[nodiscard]] bool IsPassConstantsType(VkDescriptorType type) {
  return type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC
         || type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
}

void RememberPassDescriptor(VkDescriptorSet set, const VkDescriptorBufferInfo& info) {
  if (set == VK_NULL_HANDLE || info.buffer == VK_NULL_HANDLE) return;
  if (info.range != VK_WHOLE_SIZE && info.range != kPassConstantsSize) return;
  auto& probe = GetPassProbe();
  const std::unique_lock lock(probe.mutex);
  if (probe.sets.size() > 8192u) probe.sets.clear();
  probe.sets[ToOpaque(set)] = {.buffer = info.buffer, .offset = info.offset};
}

[[nodiscard]] bool IsShadowTextureType(VkDescriptorType type) {
  return type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
         || type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
}

void RememberShadowTexture(
    VkDescriptorSet set, std::uint32_t element, const VkDescriptorImageInfo& info) {
  if (set == VK_NULL_HANDLE || element >= 2u) return;
  auto& probe = GetPassProbe();
  const std::unique_lock lock(probe.mutex);
  if (probe.shadow_sets.size() > 16384u) {
    // Keep the sets a main-camera capture has used (the bindless set is
    // written when the shadow maps are created); forget the rest.
    std::erase_if(probe.shadow_sets, [](const auto& entry) { return !entry.second.used; });
  }
  auto& entry = probe.shadow_sets[ToOpaque(set)];
  entry.views[element] = info.imageView;
  entry.layouts[element] = info.imageLayout;
  if (entry.used) {
    probe.last_known_shadows.views[element] = info.imageView;
    probe.last_known_shadows.layouts[element] = info.imageLayout;
  }
  // The shadow-map guard (Dec 3 2026 review, item 7): from here on the view is followed until the game destroys it or
  // its image (see ForgetShadowMapViewsLocked). The view is valid now: the spec requires it for the game's write.
  if (info.imageView != VK_NULL_HANDLE && contact::g_shadow_guard.load(std::memory_order_acquire)
      && probe.shadow_view_images.emplace(ToOpaque(info.imageView), kShadowImageUnknown).second) {
    probe.shadow_images_pending.store(true, std::memory_order_release);
    probe.any_shadow_view.store(true, std::memory_order_release);
  }
}

// vkUpdateDescriptorSets copies: a set whose binding 19 is copied from a known
// set gets the same shadow-map views.
void ObserveShadowDescriptorCopies(std::uint32_t count, const VkCopyDescriptorSet* copies) {
  if (copies == nullptr) return;
  for (std::uint32_t index = 0u; index < count; ++index) {
    const auto& copy = copies[index];
    if (copy.srcBinding != kShadowTexturesBinding || copy.dstBinding != kShadowTexturesBinding
        || copy.srcSet == VK_NULL_HANDLE || copy.dstSet == VK_NULL_HANDLE) {
      continue;
    }
    for (std::uint32_t element = 0u; element < 2u; ++element) {
      if (element < copy.dstArrayElement || element - copy.dstArrayElement >= copy.descriptorCount) {
        continue;
      }
      const std::uint32_t source_element = copy.srcArrayElement + (element - copy.dstArrayElement);
      if (source_element >= 2u) continue;
      VkDescriptorImageInfo info = {};
      {
        auto& probe = GetPassProbe();
        const std::shared_lock lock(probe.mutex);
        const auto source = probe.shadow_sets.find(ToOpaque(copy.srcSet));
        if (source == probe.shadow_sets.end()
            || source->second.views[source_element] == VK_NULL_HANDLE) {
          continue;
        }
        info.imageView = source->second.views[source_element];
        info.imageLayout = source->second.layouts[source_element];
      }
      RememberShadowTexture(copy.dstSet, element, info);
    }
  }
}

#ifdef DETROIT_TEST_TOOLS
// Descriptor census (Dec 12 2026, test builds only; root cause A in notes\Workflow\Band-aids.md). The parsers here
// take a write or copy only when it starts at the binding they read (shadow maps 19, cluster buffers 27-28, pass
// constants 53, light arrays 55-56). A write or copy that starts at an earlier binding and runs past that binding's
// end continues into the next one (Vulkan spec, VkWriteDescriptorSet / VkCopyDescriptorSet: consecutive binding
// updates), and the game's own sizes leave room for it (VkRscArraySizes.txt: g_rb2DPassTextures 64 at b17,
// g_rb3DPassTextures 2 at b18, g_rb2DShadowPassTextures 32 at b19). Behind the contact pass's holds: "about 2 of 8 sets
// unknown" and "about 1 capture in 10 has no maps". This logs the exact shapes the game uses near those bindings and
// the shadow-map lookups' outcomes, every 30 s (10 reports a session): "Detroit descriptor census:". Measurement only.
struct DescriptorCensus {
  std::mutex mutex;
  // Packed shape -> times seen: kind (0 write, 1 copy) | dst binding | dst element | count | type (writes) or src
  // binding (copies) | src element (copies).
  std::unordered_map<std::uint64_t, std::uint64_t> shapes;
  std::uint64_t calls = 0u;
  std::uint64_t writes = 0u;
  std::uint64_t copies = 0u;
  std::atomic<std::uint64_t> next_ms{0u};  // read without the lock by the early exit
  std::uint32_t reports = 0u;
  std::atomic<std::uint64_t> lookup_known{0u};
  std::atomic<std::uint64_t> lookup_fallback{0u};
  std::atomic<std::uint64_t> lookup_without_maps{0u};
  std::atomic<std::uint64_t> lookup_unknown{0u};
  // Dec 12 2026 final test: 48 % of the lookups at the Eden Club met a set never recorded. Lookups by the pipeline layout
  // of the set-1 bind they used (up to 16 layouts, under the mutex): known / not known. If the unknown ones come only from
  // layouts no known lookup used, they are other passes' set 1, which never holds the shadow maps.
  std::array<std::uint64_t, 16> layouts = {};
  std::array<std::uint64_t, 16> layout_known = {};
  std::array<std::uint64_t, 16> layout_unknown = {};
  // Dec 12 2026 (root cause A fix): captures whose last set-1 bind was another pass's (the old rule would have looked up
  // that set) while an earlier bind on the command buffer held the maps; captures with no bind holding them yet.
  std::atomic<std::uint64_t> capture_other_pass_bind{0u};
  std::atomic<std::uint64_t> capture_no_shadow_bind{0u};
  std::atomic<std::uint64_t> capture_maps_bound_later{0u};  // ... of which the same command buffer bound the maps later
  std::atomic<std::uint64_t> pending_finished{0u};   // deferred captures finished at the later bind (g_shadow_defer)
  std::atomic<std::uint64_t> pending_dropped{0u};    // ... never finished (replaced, or their command buffer begun again)
};

DescriptorCensus& GetDescriptorCensus() {
  static DescriptorCensus census;
  return census;
}

// Dec 12 2026 final test: the game makes ~1 million vkUpdateDescriptorSets calls a second, nearly all single-element
// writes of b17 (2D pass textures) and b18 (3D pass textures), which cannot run into b19 (count 1). Those two are
// counted without a lock and left out of the shape list, so b19 and the light / cluster bindings show.
[[nodiscard]] bool CensusBinding(std::uint32_t binding) {
  return binding == 19u || binding == 20u || (binding >= 25u && binding <= 28u) || (binding >= 52u && binding <= 57u);
}
std::atomic<std::uint64_t> g_census_calls{0u};
std::atomic<std::uint64_t> g_census_writes{0u};
std::atomic<std::uint64_t> g_census_copies{0u};
std::atomic<std::uint64_t> g_census_b17_b18_single{0u};
std::atomic<std::uint64_t> g_census_b17_b18_other{0u};

[[nodiscard]] std::uint64_t PackCensusShape(std::uint32_t kind, std::uint32_t dst_binding, std::uint32_t dst_element,
                                            std::uint32_t count, std::uint32_t type_or_src, std::uint32_t src_element) {
  const auto field = [](std::uint32_t value, std::uint32_t bits) {
    return static_cast<std::uint64_t>(std::min(value, (1u << bits) - 1u));
  };
  return field(kind, 1u) | (field(dst_binding, 8u) << 1u) | (field(dst_element, 12u) << 9u)
         | (field(count, 16u) << 21u) | (field(type_or_src, 8u) << 37u) | (field(src_element, 12u) << 45u);
}

void CensusDescriptorUpdates(std::uint32_t write_count, const VkWriteDescriptorSet* writes, std::uint32_t copy_count,
                             const VkCopyDescriptorSet* copies) {
  auto& census = GetDescriptorCensus();
  const auto now = static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
                                                  std::chrono::steady_clock::now().time_since_epoch())
                                                  .count());
  std::string report;
  g_census_calls.fetch_add(1u, std::memory_order_relaxed);
  g_census_writes.fetch_add(write_count, std::memory_order_relaxed);
  g_census_copies.fetch_add(copy_count, std::memory_order_relaxed);
  bool interesting = copy_count != 0u;
  for (std::uint32_t i = 0u; writes != nullptr && i < write_count; ++i) {
    const auto& w = writes[i];
    if (w.dstBinding == 17u || w.dstBinding == 18u) {
      // A b17 / b18 write that could run past its binding (more than one element) is listed like the others.
      if (w.descriptorCount <= 1u) {
        g_census_b17_b18_single.fetch_add(1u, std::memory_order_relaxed);
      } else {
        g_census_b17_b18_other.fetch_add(1u, std::memory_order_relaxed);
        interesting = true;
      }
    } else if (CensusBinding(w.dstBinding)) {
      interesting = true;
    }
  }
  if (const std::uint64_t next = census.next_ms.load(std::memory_order_relaxed); !interesting && next != 0u && now < next) {
    return;
  }
  {
    const std::lock_guard lock(census.mutex);
    const auto note = [&census](std::uint64_t shape) {
      if (census.shapes.size() < 4096u || census.shapes.contains(shape)) ++census.shapes[shape];
    };
    for (std::uint32_t i = 0u; writes != nullptr && i < write_count; ++i) {
      const auto& w = writes[i];
      const bool multi_17_18 = (w.dstBinding == 17u || w.dstBinding == 18u) && w.descriptorCount > 1u;
      if (!CensusBinding(w.dstBinding) && !multi_17_18) continue;
      note(PackCensusShape(0u, w.dstBinding, w.dstArrayElement, w.descriptorCount,
                           static_cast<std::uint32_t>(w.descriptorType), 0u));
    }
    for (std::uint32_t i = 0u; copies != nullptr && i < copy_count; ++i) {
      const auto& c = copies[i];
      if (!CensusBinding(c.dstBinding) && !CensusBinding(c.srcBinding)) continue;
      note(PackCensusShape(1u, c.dstBinding, c.dstArrayElement, c.descriptorCount, c.srcBinding, c.srcArrayElement));
    }
    if (census.next_ms == 0u) census.next_ms = now + 30000u;
    if (now >= census.next_ms && census.reports < 10u) {
      ++census.reports;
      census.next_ms = now + 30000u;
      std::vector<std::pair<std::uint64_t, std::uint64_t>> sorted(census.shapes.begin(), census.shapes.end());
      std::sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
      std::string list;
      for (std::size_t i = 0u; i < sorted.size() && i < 32u; ++i) {
        const std::uint64_t v = sorted[i].first;
        const auto kind = static_cast<std::uint32_t>(v & 1u);
        const auto dst_binding = static_cast<std::uint32_t>((v >> 1u) & 0xFFu);
        const auto dst_element = static_cast<std::uint32_t>((v >> 9u) & 0xFFFu);
        const auto count = static_cast<std::uint32_t>((v >> 21u) & 0xFFFFu);
        const auto type_or_src = static_cast<std::uint32_t>((v >> 37u) & 0xFFu);
        const auto src_element = static_cast<std::uint32_t>((v >> 45u) & 0xFFFu);
        list += kind == 0u ? std::format(" [write b{} e{} n{} type {} x{}]", dst_binding, dst_element, count,
                                         type_or_src, sorted[i].second)
                           : std::format(" [copy b{} e{} <- b{} e{} n{} x{}]", dst_binding, dst_element, type_or_src,
                                         src_element, count, sorted[i].second);
      }
      report = std::format(
          "Detroit descriptor census (30 s, report {}): {} vkUpdateDescriptorSets calls, {} writes, {} copies; b17 / b18 "
          "writes of one element {}, of more {}; "
          "shadow-map lookups: {} known, {} last-known fallback, {} set seen without maps, {} unknown without a "
          "fallback; shapes near bindings 15-20 / 25-28 / 52-57 (type 1 combined image sampler, 2 sampled image, 6 "
          "uniform buffer, 7 storage buffer, 8 / 9 dynamic), most first:{}",
          census.reports, g_census_calls.exchange(0u, std::memory_order_relaxed),
          g_census_writes.exchange(0u, std::memory_order_relaxed), g_census_copies.exchange(0u, std::memory_order_relaxed),
          g_census_b17_b18_single.exchange(0u, std::memory_order_relaxed),
          g_census_b17_b18_other.exchange(0u, std::memory_order_relaxed),
          census.lookup_known.exchange(0u, std::memory_order_relaxed),
          census.lookup_fallback.exchange(0u, std::memory_order_relaxed),
          census.lookup_without_maps.exchange(0u, std::memory_order_relaxed),
          census.lookup_unknown.exchange(0u, std::memory_order_relaxed), list.empty() ? " none" : list);
      report += std::format(
          "; captures whose last set-1 bind was another pass's (the maps taken from the command buffer's last bind "
          "holding them; shadowset=0 = the old rule) {}, captures with no bind holding the maps yet on their command "
          "buffer {} (of which the same command buffer bound a set holding them later {}); with shadowdefer=1 those "
          "captures finished at that bind {}, never finished (not published) {}",
          census.capture_other_pass_bind.exchange(0u, std::memory_order_relaxed),
          census.capture_no_shadow_bind.exchange(0u, std::memory_order_relaxed),
          census.capture_maps_bound_later.exchange(0u, std::memory_order_relaxed),
          census.pending_finished.exchange(0u, std::memory_order_relaxed),
          census.pending_dropped.exchange(0u, std::memory_order_relaxed));
      std::string by_layout;
      for (std::size_t i = 0u; i < census.layouts.size(); ++i) {
        if (census.layout_known[i] + census.layout_unknown[i] == 0u) continue;
        by_layout += std::format(" [layout 0x{:X}: known {}, not {}]", census.layouts[i], census.layout_known[i],
                                 census.layout_unknown[i]);
      }
      report += "; shadow-map lookups by the set-1 bind's pipeline layout:" + (by_layout.empty() ? std::string(" none") : by_layout);
      census.layouts = {};
      census.layout_known = {};
      census.layout_unknown = {};
      census.shapes.clear();
      census.calls = 0u;
      census.writes = 0u;
      census.copies = 0u;
    }
  }
  if (!report.empty()) reshade::log::message(reshade::log::level::info, report.c_str());
}
#endif

// A graphics bind of set 1 (the layer's vkCmdBindDescriptorSets hook). Dec 12 2026 (root cause A,
// contact::g_shadow_set_any_bind): also kept as the command buffer's shadow-map set when the set holds the game's sun
// shadow maps (written at binding 19 elements 0-1). The table is read only when the bound set changes on this thread.
void NoteGraphicsSetOne(VkCommandBuffer command_buffer, VkDescriptorSet set, VkPipelineLayout layout) {
  t_graphics_set_one = {command_buffer, set, layout};
  if (set == VK_NULL_HANDLE) return;
  if (set != t_set_one_checked) {
    t_set_one_checked = set;
    t_set_one_has_maps = false;
    auto& probe = GetPassProbe();
    const std::shared_lock lock(probe.mutex);
    const auto entry = probe.shadow_sets.find(ToOpaque(set));
    t_set_one_has_maps = entry != probe.shadow_sets.end() && entry->second.views[0u] != VK_NULL_HANDLE;
  }
  if (t_set_one_has_maps) {
    t_shadow_set_one = {command_buffer, set, layout};
    if (t_pending_contact_sun.command_buffer == command_buffer) FinishPendingContactSun(command_buffer, set);
#ifdef DETROIT_TEST_TOOLS
    if (t_capture_without_maps == command_buffer) {
      t_capture_without_maps = VK_NULL_HANDLE;
      GetDescriptorCensus().capture_maps_bound_later.fetch_add(1u, std::memory_order_relaxed);
    }
#endif
  }
}

// The set the capture looks the shadow maps up in: the command buffer's last set-1 bind holding them (the old rule,
// test builds' "shadowset=0": the last set-1 bind of any draw).
VkDescriptorSet ShadowSetForCapture(VkCommandBuffer command_buffer) {
  const VkDescriptorSet any = t_graphics_set_one.command_buffer == command_buffer ? t_graphics_set_one.set
                                                                                  : VK_NULL_HANDLE;
  const VkDescriptorSet with_maps =
      t_shadow_set_one.command_buffer == command_buffer ? t_shadow_set_one.set : VK_NULL_HANDLE;
  t_capture_cb_without_maps = with_maps == VK_NULL_HANDLE ? command_buffer : VK_NULL_HANDLE;
#ifdef DETROIT_TEST_TOOLS
  {
    auto& census = GetDescriptorCensus();
    if (with_maps == VK_NULL_HANDLE) {
      census.capture_no_shadow_bind.fetch_add(1u, std::memory_order_relaxed);
      t_capture_without_maps = command_buffer;
    } else if (any != with_maps) {
      census.capture_other_pass_bind.fetch_add(1u, std::memory_order_relaxed);
    }
  }
#endif
  if (contact::g_shadow_set_any_bind.load(std::memory_order_relaxed)) return any;
  return with_maps != VK_NULL_HANDLE ? with_maps : any;
}

void RememberLightArrayDescriptor(
    VkDescriptorSet set, std::size_t slot, const VkDescriptorBufferInfo& info) {
  if (slot >= kLightArraySizes.size()) return;
  if (set == VK_NULL_HANDLE || info.buffer == VK_NULL_HANDLE) return;
  if (info.range != VK_WHOLE_SIZE && info.range < kLightArraySizes[slot]) return;
  auto& probe = GetPassProbe();
  // Light 0's buffer per set, for the sun's scene zones (all builds, Dec 2 2026 evening, item 5; ReadSunConstants).
  if (slot == 0u && contact::g_enabled.load(std::memory_order_relaxed)) {
    const std::unique_lock lock(probe.mutex);
    if (probe.light0_sets.size() > 8192u) probe.light0_sets.clear();
    probe.light0_sets[ToOpaque(set)] = {info.buffer, info.offset};
    probe.light_buffers.insert(ToOpaque(info.buffer));
    probe.any_light_buffer.store(true, std::memory_order_release);
  }
  // Both arrays for the game's light list (Dec 3 2026: Lamp Shadows, Micro-Shadows).
  if (contact::LightListWanted()) {
    const std::unique_lock lock(probe.mutex);
    if (probe.game_light_sets.size() > 8192u) probe.game_light_sets.clear();
    auto& entry = probe.game_light_sets[ToOpaque(set)];
    entry.arrays[slot] = info.buffer;
    entry.array_offsets[slot] = info.offset;
    probe.light_buffers.insert(ToOpaque(info.buffer));
    probe.any_light_buffer.store(true, std::memory_order_release);
  }
  if (!kContactProbeEnabled) return;
  // Stop tracking once the light log lines are used up (no cost afterwards).
  if (probe.lights_logged.load(std::memory_order_relaxed) >= kContactLightLogs) return;
  const std::unique_lock lock(probe.mutex);
  if (probe.light_sets.size() > 8192u) probe.light_sets.clear();
  auto& entry = probe.light_sets[ToOpaque(set)];
  entry.buffers[slot] = info.buffer;
  entry.offsets[slot] = info.offset;
}

// The cluster cells (slot 0, binding 27) or light indices (slot 1, binding 28) of one set (Dec 3 2026). Plain storage
// buffers only: a dynamic one would need the bind's offset (logged once if seen).
void RememberClusterDescriptor(
    VkDescriptorSet set, std::size_t slot, VkDescriptorType type, const VkDescriptorBufferInfo& info) {
  if (slot >= 2u || set == VK_NULL_HANDLE || info.buffer == VK_NULL_HANDLE) return;
  if (!contact::LightListWanted()) return;
  auto& probe = GetPassProbe();
  if (probe.cluster_logged.fetch_add(1u, std::memory_order_relaxed) < 2u) {
    reshade::log::message(
        reshade::log::level::info,
        std::format("Detroit lights: cluster {} buffer seen (descriptor type {}, offset {}, range {}){}",
                    slot == 0u ? "cells" : "indices", static_cast<int>(type), info.offset,
                    info.range == VK_WHOLE_SIZE ? std::string("whole") : std::to_string(info.range),
                    type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER ? "" : " - not a plain storage buffer: not used")
            .c_str());
  }
  if (type != VK_DESCRIPTOR_TYPE_STORAGE_BUFFER) return;
  const std::unique_lock lock(probe.mutex);
  if (probe.game_light_sets.size() > 8192u) probe.game_light_sets.clear();
  auto& entry = probe.game_light_sets[ToOpaque(set)];
  entry.cluster[slot] = info.buffer;
  entry.cluster_offsets[slot] = info.offset;
  entry.cluster_ranges[slot] = info.range;
  probe.light_buffers.insert(ToOpaque(info.buffer));
  probe.any_light_buffer.store(true, std::memory_order_release);
}

// vkDestroyBuffer (Dec 3 2026 review): when the game destroys a buffer it had bound as a light array or cluster buffer,
// forget every set entry that names it and bump contact::g_light_buffers_generation, so no older Sun copy (snapshots,
// the published sun, the contact pass's held list) binds it again. One hash lookup for any other buffer.
void ForgetLightBuffer(VkBuffer buffer) {
  auto& probe = GetPassProbe();
  if (!probe.any_light_buffer.load(std::memory_order_acquire) || buffer == VK_NULL_HANDLE) return;
  const auto key = ToOpaque(buffer);
  {
    const std::shared_lock lock(probe.mutex);
    if (probe.light_buffers.find(key) == probe.light_buffers.end()) return;
  }
  const std::unique_lock lock(probe.mutex);
  if (probe.light_buffers.erase(key) == 0u) return;
  std::erase_if(probe.game_light_sets, [buffer](const auto& entry) {
    const auto& set = entry.second;
    return set.arrays[0u] == buffer || set.arrays[1u] == buffer || set.cluster[0u] == buffer
           || set.cluster[1u] == buffer;
  });
  std::erase_if(probe.light0_sets, [buffer](const auto& entry) { return entry.second.first == buffer; });
  contact::g_light_buffers_generation.fetch_add(1u, std::memory_order_acq_rel);
  // Dec 10 2026 (23:54 crash at a level unload; contact_state.hpp NoteGameResourcesChanged): the next ones may go soon.
  contact::NoteGameResourcesChanged(ssgi::NowMs());
}

// A switch of the game's light list (Dec 10 2026, the 23:54 crash; contact_state.hpp LightListSettled): any capture,
// any thread, whose cluster cells buffer differs from the last one found.
void NoteLightListFound(std::uint64_t cluster_cells) {
  if (cluster_cells == 0u) return;
  static std::mutex mutex;
  static std::uint64_t last_cells = 0u;
  bool switched = false;
  {
    const std::lock_guard lock(mutex);
    if (cluster_cells == last_cells) return;
    switched = last_cells != 0u;
    last_cells = cluster_cells;
  }
  if (switched) contact::g_light_list_changed_ms.store(ssgi::NowMs(), std::memory_order_release);
}

// ---- The shadow-map guard (Dec 3 2026 review, item 7) -------------------------------------------------------------
// The review: the layer remembers the game's sun shadow-map views (shadow_sets, last_known_shadows, the published sun)
// and the contact pass binds them up to half a second later, but nothing checked whether the game had destroyed them
// meanwhile (a level or settings change): the GPU would read freed memory, the same kind of fault as the Eden Club
// crash. Its fix: listen to ReShade's destroy_resource_view event (an add-on event, not a new Vulkan hook), drop the
// view from shadow_sets, last_known_shadows and the published sun, and check before writing the descriptor. The image
// too: the Vulkan spec (descriptor set updates) says "Descriptors also become poison if the underlying resource or view
// object is destroyed", so ReShade's destroy_resource (the game's vkDestroyImage) counts as well. Built like
// ForgetLightBuffer above: the set entries lose the view and contact::g_shadow_maps_generation is bumped, so every Sun
// copy from before is dropped at the contact pass (contact::ShadowMapsCurrent). Only while contact::g_shadow_guard
// (chosen at start, UseShadowMapGuard).

void LogShadowGuard(PassProbeState& probe, const std::string& text) {
  if (probe.shadow_guard_logged.fetch_add(1u, std::memory_order_relaxed) >= kShadowGuardLogs) return;
  reshade::log::message(reshade::log::level::info, ("Detroit shadow-map guard: " + text).c_str());
}

// Drops these views (the caller holds probe.mutex uniquely): from the followed list, from every set entry and from the
// last known views; then bumps the generation, under the same lock as LookUpShadowTextures reads it with the views, so
// a Sun looked up before this carries the old value. Returns how many set entries held one of them.
std::size_t ForgetShadowMapViewsLocked(PassProbeState& probe, const std::vector<std::uint64_t>& views) {
  if (views.empty()) return 0u;
  const auto named = [&views](VkImageView view) {
    return view != VK_NULL_HANDLE && std::find(views.begin(), views.end(), ToOpaque(view)) != views.end();
  };
  std::size_t entries = 0u;
  for (auto& item : probe.shadow_sets) {
    auto& entry = item.second;
    bool held = false;
    for (std::size_t i = 0u; i < 2u; ++i) {
      if (!named(entry.views[i])) continue;
      entry.views[i] = VK_NULL_HANDLE;
      entry.layouts[i] = VK_IMAGE_LAYOUT_UNDEFINED;
      held = true;
    }
    if (held) ++entries;
  }
  for (std::size_t i = 0u; i < 2u; ++i) {
    if (!named(probe.last_known_shadows.views[i])) continue;
    probe.last_known_shadows.views[i] = VK_NULL_HANDLE;
    probe.last_known_shadows.layouts[i] = VK_IMAGE_LAYOUT_UNDEFINED;
  }
  for (const auto view : views) probe.shadow_view_images.erase(view);
  probe.shadow_images.clear();
  for (const auto& item : probe.shadow_view_images) {
    if (item.second != kShadowImageUnknown && item.second != 0u) probe.shadow_images.insert(item.second);
  }
  contact::g_shadow_maps_generation.fetch_add(1u, std::memory_order_acq_rel);
  // Dec 10 2026 (23:54 crash at a level unload; contact_state.hpp NoteGameResourcesChanged): the next ones may go soon.
  contact::NoteGameResourcesChanged(ssgi::NowMs());
  return entries;
}

// ReShade's destroy_resource_view: the game's vkDestroyImageView, called before the view goes. One flag test for any
// view until the game has written its shadow maps, then one hash lookup.
void OnShadowGuardDestroyView(reshade::api::device* /*device*/, reshade::api::resource_view view) {
  auto& probe = GetPassProbe();
  if (!probe.any_shadow_view.load(std::memory_order_acquire) || view.handle == 0u) return;
  {
    const std::shared_lock lock(probe.mutex);
    if (probe.shadow_view_images.find(view.handle) == probe.shadow_view_images.end()) return;
  }
  std::size_t entries = 0u;
  {
    const std::unique_lock lock(probe.mutex);
    if (probe.shadow_view_images.find(view.handle) == probe.shadow_view_images.end()) return;
    entries = ForgetShadowMapViewsLocked(probe, std::vector<std::uint64_t>{view.handle});
  }
  LogShadowGuard(probe, std::format("the game destroyed sun shadow-map view 0x{:X} ({} descriptor sets held it); "
                                    "every copy from before is dropped",
                                    view.handle, entries));
}

// ReShade's destroy_resource: the game's vkDestroyImage (and vkDestroyBuffer), called before the object goes. A view
// whose image is gone may not be bound either.
void OnShadowGuardDestroyResource(reshade::api::device* device, reshade::api::resource resource) {
  auto& probe = GetPassProbe();
  if (!probe.any_shadow_view.load(std::memory_order_acquire) || resource.handle == 0u) return;
  if (device != nullptr && probe.shadow_images_pending.load(std::memory_order_acquire)) {
    // The images of newly followed views, asked of ReShade, which keeps each view's image while the view lives (as
    // ssr_capture and ao_capture ask it). Every followed view is alive: the guard is registered before the game makes
    // its device, so it has seen every destroy, and a view's destroy waits for this lock before the view goes. Done at
    // the first destroy event after the view was written, so before any image of it can go.
    const std::unique_lock lock(probe.mutex);
    for (auto& item : probe.shadow_view_images) {
      if (item.second != kShadowImageUnknown) continue;
      item.second = device->get_resource_from_view(reshade::api::resource_view{item.first}).handle;
      if (item.second != 0u) probe.shadow_images.insert(item.second);
    }
    probe.shadow_images_pending.store(false, std::memory_order_release);
  }
  {
    const std::shared_lock lock(probe.mutex);
    if (probe.shadow_images.find(resource.handle) == probe.shadow_images.end()) return;
  }
  std::vector<std::uint64_t> views;
  std::size_t entries = 0u;
  {
    const std::unique_lock lock(probe.mutex);
    for (const auto& item : probe.shadow_view_images) {
      if (item.second == resource.handle) views.push_back(item.first);
    }
    if (views.empty()) return;
    entries = ForgetShadowMapViewsLocked(probe, views);
  }
  LogShadowGuard(probe, std::format("the game destroyed sun shadow-map image 0x{:X} before its view (views {}, {} "
                                    "descriptor sets held them); every copy from before is dropped",
                                    resource.handle, views.size(), entries));
}

// Whether a feature that binds the game's sun shadow maps was on at start ([renodx-preset1]): the contact pass runs for
// Contact Shadows (Lamp Shadows needs it) and Coloured AO Bounce. (Micro-Shadows is never set; GI does not read the
// shadow maps.) Research builds: also whenever the RT device is on, since RT sun shadows can be switched on at any time.
[[nodiscard]] bool ShadowMapGuardWantedAtStartup() {
  const auto on = [](const char* key) {
    float value = 0.f;
    (void)reshade::get_config_value(nullptr, "renodx-preset1", key, value);
    return value >= 0.5f;
  };
  if (on("ContactShadows") || on("AOColorBounce")) return true;
#ifdef DETROIT_RT_POC
  if (rt_poc::EnabledAtStartup()) return true;
#endif
  return false;
}

// Registers the guard's two ReShade events, once, from AttachEarlyHooks: before the game makes its Vulkan device, so
// the guard sees every destroy from before the first view is followed. At start only, as every other add-on event of
// DGI: ReShade's event lists are read by the game's threads without a lock, so they must not change while it runs.
// With every feature above off at start nothing is registered (the release rule: nothing new hooked); one switched on
// later in the session uses the shadow maps as before (unguarded) until the game is restarted.
void UseShadowMapGuard() {
  static std::atomic<bool> registered{false};
  if (registered.load(std::memory_order_acquire) || !ShadowMapGuardWantedAtStartup()) return;
  if (registered.exchange(true, std::memory_order_acq_rel)) return;
  reshade::register_event<reshade::addon_event::destroy_resource_view>(&OnShadowGuardDestroyView);
  reshade::register_event<reshade::addon_event::destroy_resource>(&OnShadowGuardDestroyResource);
  contact::g_shadow_guard.store(true, std::memory_order_release);
  reshade::log::message(reshade::log::level::info,
                        "Detroit shadow-map guard: on (a feature that uses the game's sun shadow maps was on at "
                        "start): a shadow map the game destroys is never bound again");
}

void ObservePassDescriptorWrites(
    std::uint32_t count, const VkWriteDescriptorSet* writes) {
  if (writes == nullptr) return;
  for (std::uint32_t index = 0u; index < count; ++index) {
    const auto& write = writes[index];
    // The cluster buffers (Dec 3 2026); one write may continue from binding 27 into 28 (one buffer each).
    if ((write.dstBinding == kClusterCellsBinding || write.dstBinding == kClusterIndicesBinding)
        && write.dstArrayElement == 0u && write.descriptorCount != 0u && write.pBufferInfo != nullptr
        && (write.descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
            || write.descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC)) {
      const std::size_t first = write.dstBinding == kClusterCellsBinding ? 0u : 1u;
      for (std::size_t slot = first; slot < 2u && slot - first < write.descriptorCount; ++slot) {
        RememberClusterDescriptor(write.dstSet, slot, write.descriptorType, write.pBufferInfo[slot - first]);
      }
      continue;
    }
    if (write.dstBinding == kShadowTexturesBinding && write.pImageInfo != nullptr
        && IsShadowTextureType(write.descriptorType)) {
      for (std::uint32_t element = 0u; element < 2u; ++element) {
        if (element >= write.dstArrayElement
            && element - write.dstArrayElement < write.descriptorCount) {
          RememberShadowTexture(write.dstSet, element,
                                write.pImageInfo[element - write.dstArrayElement]);
        }
      }
      continue;
    }
    if (write.dstArrayElement != 0u || write.descriptorCount == 0u
        || write.pBufferInfo == nullptr || !IsPassConstantsType(write.descriptorType)) {
      continue;
    }
    if (write.dstBinding == kPassConstantsBinding) {
      RememberPassDescriptor(write.dstSet, write.pBufferInfo[0u]);
    } else if (write.dstBinding == kLightArray0Binding) {
      RememberLightArrayDescriptor(write.dstSet, 0u, write.pBufferInfo[0u]);
      // One write may continue into the next binding (each holds one buffer).
      if (write.descriptorCount >= 2u) {
        RememberLightArrayDescriptor(write.dstSet, 1u, write.pBufferInfo[1u]);
      }
    } else if (write.dstBinding == kLightArray1Binding) {
      RememberLightArrayDescriptor(write.dstSet, 1u, write.pBufferInfo[0u]);
    }
  }
}

[[nodiscard]] bool ReadPassRange(
    std::uint64_t device, const PassDescriptor& descriptor, std::uint64_t dynamic_offset,
    std::size_t offset, std::size_t size, float* destination) {
  return renodx::games::detroitbecomehuman::dlss::embedded::ReadPersistentlyMappedBufferRange(
      device,
      ToOpaque(descriptor.buffer),
      descriptor.offset + dynamic_offset + offset,
      size,
      destination);
}

void LogContact(reshade::log::level level, const std::string& message) {
  reshade::log::message(level, ("Detroit contact probe: " + message).c_str());
}

[[nodiscard]] float HalfToFloat(std::uint32_t half) {
  const float sign = (half & 0x8000u) != 0u ? -1.f : 1.f;
  const int exponent = static_cast<int>((half >> 10u) & 0x1Fu);
  const int mantissa = static_cast<int>(half & 0x3FFu);
  if (exponent == 0) return sign * std::ldexp(static_cast<float>(mantissa), -24);
  if (exponent == 31) {
    return mantissa == 0 ? sign * std::numeric_limits<float>::infinity()
                         : std::numeric_limits<float>::quiet_NaN();
  }
  return sign * std::ldexp(static_cast<float>(mantissa + 1024), exponent - 25);
}

struct ProjectedDirection {
  float x = 0.f;  // NDC (clip / w); meaningless when w is ~0
  float y = 0.f;
  float w = 0.f;  // > 0: in front of the camera
};

// Projects a view-space direction (w = 0) with the column-major projection:
// where a light that far away in that direction appears on screen.
[[nodiscard]] ProjectedDirection ProjectDirection(
    const std::array<float, 16u>& p, const float* d) {
  const float cx = p[0u] * d[0u] + p[4u] * d[1u] + p[8u] * d[2u];
  const float cy = p[1u] * d[0u] + p[5u] * d[1u] + p[9u] * d[2u];
  const float cw = p[3u] * d[0u] + p[7u] * d[1u] + p[11u] * d[2u];
  const float inv = std::abs(cw) > 1e-6f ? 1.f / cw : 0.f;
  return {.x = cx * inv, .y = cy * inv, .w = cw};
}

[[nodiscard]] bool ReadLightArray(
    std::uint64_t device, VkBuffer buffer, VkDeviceSize offset, std::size_t size,
    void* destination, bootstrap::MappedBufferReadDetail* detail) {
  bootstrap::MappedBufferReadDiagnostics diagnostics = {};
  const bool read = bootstrap::ReadPersistentlyMappedBufferRange(
      device, ToOpaque(buffer), offset, size, destination, &diagnostics);
  *detail = diagnostics.detail;
  return read;
}

void LogContactSun(
    std::uint64_t device, const PassDescriptor& pass, std::uint64_t dynamic,
    const std::array<float, 16u>& p, std::uint32_t serial, bool set_has_lights,
    std::size_t light_sets) {
  std::array<float, 16u> view = {};
  std::array<float, 8u> sun = {};       // _cSunColor, _vSunDir
  std::array<float, 16u> cascade = {};  // _mCascadeMatrix[0][0], column-major
  std::array<float, 1u> used_bits = {};
  std::array<float, 4u> intensities = {};
  std::array<float, 2u> planes = {};
  if (!ReadPassRange(device, pass, dynamic, kPassView, sizeof(view), view.data())
      || !ReadPassRange(device, pass, dynamic, kPassSunColor, sizeof(sun), sun.data())
      || !ReadPassRange(device, pass, dynamic, kPassCascadeMatrix, sizeof(cascade),
                        cascade.data())
      || !ReadPassRange(device, pass, dynamic, kPassCascadedUsed, sizeof(used_bits),
                        used_bits.data())
      || !ReadPassRange(device, pass, dynamic, kPassIntensities, sizeof(intensities),
                        intensities.data())
      || !ReadPassRange(device, pass, dynamic, kPassNearFarPlane, sizeof(planes),
                        planes.data())) {
    LogContact(reshade::log::level::warning, std::format("sun #{}: S_PASS read failed", serial));
    return;
  }
  std::uint32_t cascaded_used = 0u;
  std::memcpy(&cascaded_used, used_bits.data(), sizeof(cascaded_used));
  float view_error = 0.f;
  for (std::size_t i = 0u; i < view.size(); ++i) {
    view_error = std::max(view_error, std::abs(view[i] - (i % 5u == 0u ? 1.f : 0.f)));
  }
  const float* sun_dir = sun.data() + 4u;
  const float sun_length = std::sqrt(
      sun_dir[0u] * sun_dir[0u] + sun_dir[1u] * sun_dir[1u] + sun_dir[2u] * sun_dir[2u]);
  // The cascade matrix maps view space to shadow-map space; for an orthographic
  // sun its depth row (row 2) is the light's view-space axis (sign unverified).
  std::array<float, 3u> axis = {cascade[2u], cascade[6u], cascade[10u]};
  const float axis_length =
      std::sqrt(axis[0u] * axis[0u] + axis[1u] * axis[1u] + axis[2u] * axis[2u]);
  if (axis_length > 0.f) {
    for (float& value : axis) value /= axis_length;
  }
  const float agreement =
      sun_length > 0.f && axis_length > 0.f
          ? (sun_dir[0u] * axis[0u] + sun_dir[1u] * axis[1u] + sun_dir[2u] * axis[2u])
                / sun_length
          : 0.f;
  const auto sun_ndc = ProjectDirection(p, sun_dir);
  const auto axis_ndc = ProjectDirection(p, axis.data());
  LogContact(
      reshade::log::level::info,
      std::format(
          "sun #{} cascades={} sunDir=({:.3f},{:.3f},{:.3f} w={:.3g} len={:.3f}) "
          "sunColor=({:.3g},{:.3g},{:.3g} a={:.3g}) cascadeAxis=({:.3f},{:.3f},{:.3f} "
          "len={:.3g}) cascadeRow3=({:.3g},{:.3g},{:.3g},{:.3g}) dot(sun,axis)={:.3f} "
          "sunNdc=({:.3f},{:.3f} w={:.3f}) axisNdc=({:.3f},{:.3f} w={:.3f}) "
          "ibl={:.3g} gi={:.3g} aoDirect={:.3g} aoIndirect={:.3g} near={:.4g} far={:.4g} "
          "viewErr={:.3g} setHasLights={} lightSets={}",
          serial, cascaded_used, sun_dir[0u], sun_dir[1u], sun_dir[2u], sun_dir[3u],
          sun_length, sun[0u], sun[1u], sun[2u], sun[3u], axis[0u], axis[1u], axis[2u],
          axis_length, cascade[3u], cascade[7u], cascade[11u], cascade[15u], agreement,
          sun_ndc.x, sun_ndc.y, sun_ndc.w, axis_ndc.x, axis_ndc.y, axis_ndc.w,
          intensities[0u], intensities[1u], intensities[2u], intensities[3u], planes[0u],
          planes[1u], view_error, set_has_lights ? 1 : 0, light_sets));
}

void LogContactLights(
    std::uint64_t device, const LightArrayDescriptors& lights,
    const std::array<float, 16u>& p, std::uint32_t serial) {
  std::vector<std::uint8_t> array0(kLightArraySizes[0u]);
  std::vector<std::uint8_t> array1(kLightArraySizes[1u]);
  bootstrap::MappedBufferReadDetail detail0 = {};
  bootstrap::MappedBufferReadDetail detail1 = {};
  const bool read0 = ReadLightArray(
      device, lights.buffers[0u], lights.offsets[0u], array0.size(), array0.data(), &detail0);
  const bool read1 = ReadLightArray(
      device, lights.buffers[1u], lights.offsets[1u], array1.size(), array1.data(), &detail1);
  if (!read0 || !read1) {
    LogContact(
        reshade::log::level::warning,
        std::format("lights #{}: light arrays not readable on the CPU (array0: {}, array1: {})",
                    serial, bootstrap::MappedBufferReadDetailName(detail0),
                    bootstrap::MappedBufferReadDetailName(detail1)));
    return;
  }
  struct Light {
    std::uint32_t index = 0u;
    std::uint32_t type = 0u;
    std::array<float, 4u> pos = {};
    std::array<float, 4u> dir = {};
    std::array<float, 4u> color = {};  // rgb, intensity
    std::uint32_t flags = 0u;
    std::uint32_t volumetric = 0u;
    float strength = 0.f;  // max(rgb) * intensity
    float distance = 0.f;  // from the camera (view space)
  };
  auto read_light = [&](std::uint32_t index) {
    Light light = {.index = index};
    const std::uint8_t* a = array0.data() + index * kLight0Stride;
    const std::uint8_t* b = array1.data() + index * kLight1Stride;
    std::array<std::uint32_t, 4u> packed = {};
    std::memcpy(light.pos.data(), a + 64u, sizeof(light.pos));
    std::memcpy(light.dir.data(), a + 80u, sizeof(light.dir));
    std::memcpy(&light.type, a + 96u, sizeof(light.type));
    std::memcpy(&light.volumetric, a + 100u, sizeof(light.volumetric));
    std::memcpy(packed.data(), b, sizeof(packed));
    light.color = {HalfToFloat(packed[0u] & 0xFFFFu), HalfToFloat(packed[0u] >> 16u),
                   HalfToFloat(packed[1u] & 0xFFFFu), HalfToFloat(packed[1u] >> 16u)};
    light.flags = packed[3u];
    light.strength =
        std::max({light.color[0u], light.color[1u], light.color[2u]}) * light.color[3u];
    light.distance = std::sqrt(light.pos[0u] * light.pos[0u] + light.pos[1u] * light.pos[1u]
                               + light.pos[2u] * light.pos[2u]);
    return light;
  };

  std::array<std::uint32_t, 6u> counts = {};  // types 0..4, other
  std::uint32_t used = 0u;
  int last_used = -1;
  std::array<Light, 4u> top = {};
  std::array<float, 4u> top_score = {};
  std::size_t top_count = 0u;
  for (std::uint32_t index = 0u; index < kLightCount; ++index) {
    const Light light = read_light(index);
    if (!std::isfinite(light.strength) || light.strength <= 0.f) continue;
    ++used;
    last_used = static_cast<int>(index);
    ++counts[std::min<std::uint32_t>(light.type, 5u)];
    if (index == 0u || light.type < 2u || light.type > 4u) continue;
    // Local lights: rank by brightness at the camera.
    const float score = light.strength / std::max(light.distance * light.distance, 0.25f);
    std::size_t slot = top_count;
    while (slot > 0u && top_score[slot - 1u] < score) --slot;
    if (slot >= top.size()) continue;
    for (std::size_t move = std::min(top_count, top.size() - 1u); move > slot; --move) {
      top[move] = top[move - 1u];
      top_score[move] = top_score[move - 1u];
    }
    top[slot] = light;
    top_score[slot] = score;
    top_count = std::min(top_count + 1u, top.size());
  }

  const Light first = read_light(0u);
  const auto first_ndc = ProjectDirection(p, first.dir.data());
  LogContact(
      reshade::log::level::info,
      std::format(
          "lights #{} used={} lastUsed={} types t0={} t1={} point(2)={} spot(3)={} "
          "proj(4)={} other={} | light0 type={} dir=({:.3f},{:.3f},{:.3f} w={:.3g}) "
          "pos=({:.3g},{:.3g},{:.3g}) rgb=({:.3g},{:.3g},{:.3g}) intensity={:.3g} "
          "flags=0x{:08X} volumetric=0x{:08X} dirNdc=({:.3f},{:.3f} w={:.3f})",
          serial, used, last_used, counts[0u], counts[1u], counts[2u], counts[3u], counts[4u],
          counts[5u], first.type, first.dir[0u], first.dir[1u], first.dir[2u], first.dir[3u],
          first.pos[0u], first.pos[1u], first.pos[2u], first.color[0u], first.color[1u],
          first.color[2u], first.color[3u], first.flags, first.volumetric, first_ndc.x,
          first_ndc.y, first_ndc.w));
  if (top_count == 0u) return;
  std::string nearby;
  for (std::size_t i = 0u; i < top_count; ++i) {
    const auto& light = top[i];
    nearby += std::format(
        " [#{} type={} dist={:.3g} strength={:.3g} pos=({:.3g},{:.3g},{:.3g})]", light.index,
        light.type, light.distance, light.strength, light.pos[0u], light.pos[1u],
        light.pos[2u]);
  }
  LogContact(reshade::log::level::info,
             std::format("lights #{} brightest local lights at the camera:{}", serial, nearby));
}

// The game's shadow-map views for the lit materials' set 1 (0 = not found),
// and a capped log line whenever they change.
void LookUpShadowTextures(VkDescriptorSet set, contact::Sun* sun, std::uint64_t now) {
  auto& probe = GetPassProbe();
  ShadowTextureDescriptors found = {};
  bool known = false;
  bool fallback = false;
  bool changed = false;
  std::size_t tracked = 0u;
  std::uint32_t generation = 0u;
  {
    const std::unique_lock lock(probe.mutex);
    // The views' generation (Dec 3 2026 review, item 7; see ForgetShadowMapViewsLocked), read under the same lock as
    // the views: a destroy after this bumps it, and the contact pass then drops these views.
    generation = contact::g_shadow_maps_generation.load(std::memory_order_acquire);
    tracked = probe.shadow_sets.size();
    bool seen_without_maps = false;
    if (set != VK_NULL_HANDLE) {
      const auto entry = probe.shadow_sets.find(ToOpaque(set));
      if (entry != probe.shadow_sets.end() && entry->second.views[0u] != VK_NULL_HANDLE) {
        entry->second.used = true;
        found = entry->second;
        known = true;
        probe.last_known_shadows = found;
      } else if (entry != probe.shadow_sets.end()) {
        // Eden Club crash (Dec 5 2026): the game's set this frame has no shadow maps, so the game may destroy the old
        // ones while this frame runs. Never fall back to them then (only for a set never seen being written).
        seen_without_maps = true;
      }
    }
    if (!known && !seen_without_maps && probe.last_known_shadows.views[0u] != VK_NULL_HANDLE) {
      found = probe.last_known_shadows;
      fallback = true;
    }
#ifdef DETROIT_TEST_TOOLS
    {
      auto& census = GetDescriptorCensus();
      (known ? census.lookup_known
             : fallback ? census.lookup_fallback
                        : seen_without_maps ? census.lookup_without_maps : census.lookup_unknown)
          .fetch_add(1u, std::memory_order_relaxed);
      const std::uint64_t layout = t_shadow_set_one.set == set    ? ToOpaque(t_shadow_set_one.layout)
                                   : t_graphics_set_one.set == set ? ToOpaque(t_graphics_set_one.layout)
                                                                   : 0u;
      const std::lock_guard census_lock(census.mutex);
      for (std::size_t i = 0u; i < census.layouts.size(); ++i) {
        if (census.layouts[i] != layout && census.layouts[i] != 0u) continue;
        census.layouts[i] = layout;
        ++(known ? census.layout_known[i] : census.layout_unknown[i]);
        break;
      }
    }
#endif
    // A switch of the game's shadow maps (Dec 10 2026, the 23:29 crash; contact_state.hpp ShadowViewsSettled): any
    // lookup, any thread, that finds another non-empty view than the last one found. A set without maps is no switch
    // (about 1 capture in 10 has none). The contact pass binds no game shadow map until the views settle again.
    bool views_switched = false;
    for (std::size_t i = 0u; i < 2u; ++i) {
      const std::uint64_t view = ToOpaque(found.views[i]);
      if (view == 0u || view == probe.last_found_views[i]) continue;
      if (probe.last_found_views[i] != 0u) views_switched = true;
      probe.last_found_views[i] = view;
    }
    if (views_switched) contact::g_shadow_views_changed_ms.store(now, std::memory_order_release);
    // Logged when the views change (not the set: the threads' sets alternate).
    const std::array<std::uint64_t, 3u> key = {
        (known || fallback) ? 1u : 0u, ToOpaque(found.views[0u]), ToOpaque(found.views[1u])};
    if (key != probe.last_shadow_logged) {
      probe.last_shadow_logged = key;
      changed = true;
    }
  }
  if (fallback
      && probe.shadow_fallback_logged.fetch_add(1u, std::memory_order_relaxed) < 3u) {
    LogContact(reshade::log::level::info,
               std::format("shadow maps: set1=0x{:X} has no known shadow maps; using the last "
                           "known ones (cascades view=0x{:X})",
                           ToOpaque(set), ToOpaque(found.views[0u])));
  }
  for (std::size_t i = 0u; i < 2u; ++i) {
    sun->shadow_views[i] = ToOpaque(found.views[i]);
    sun->shadow_layouts[i] = static_cast<std::uint32_t>(found.layouts[i]);
  }
  sun->shadow_generation = generation;
  // A feature that uses the shadow maps was switched on after the start, so the guard is not running (Dec 3 2026
  // review, item 7; UseShadowMapGuard): said once, so a test log shows it.
  if (found.views[0u] != VK_NULL_HANDLE && !contact::g_shadow_guard.load(std::memory_order_relaxed)) {
    static std::atomic<bool> unguarded_logged{false};
    if (!unguarded_logged.exchange(true, std::memory_order_relaxed)) {
      reshade::log::message(reshade::log::level::info,
                            "Detroit shadow-map guard: off this session (no feature that uses the game's sun shadow "
                            "maps was on at start); they are used as before until the game is restarted");
    }
  }
  if (changed && probe.shadow_logged.fetch_add(1u, std::memory_order_relaxed) < kShadowLogs) {
    LogContact(
        reshade::log::level::info,
        std::format(
            "shadow maps: set1=0x{:X} known={} cascades view=0x{:X} layout={} "
            "static view=0x{:X} layout={} constants={} splits=({:.3g},{:.3g},{:.3g},{:.3g},"
            "{:.3g},{:.3g},{:.3g},{:.3g}) staticFadeStart={:.3g} staticOn={} "
            "cascade0Row3=({:.3g},{:.3g},{:.3g},{:.3g}) tracked sets={}",
            ToOpaque(set), known ? 1 : 0, sun->shadow_views[0u], sun->shadow_layouts[0u],
            sun->shadow_views[1u], sun->shadow_layouts[1u], sun->shadow_constants ? 1 : 0,
            sun->cascade_splits[0u], sun->cascade_splits[1u], sun->cascade_splits[2u],
            sun->cascade_splits[3u], sun->cascade_splits[4u], sun->cascade_splits[5u],
            sun->cascade_splits[6u], sun->cascade_splits[7u], sun->static_fade_start,
            sun->static_enabled ? 1 : 0, sun->cascade_matrices[0][3u],
            sun->cascade_matrices[0][7u], sun->cascade_matrices[0][11u],
            sun->cascade_matrices[0][15u], tracked));
  }
}

// Publishes the sun for the contact-shadow pass (adapter_runtime.cpp) from
// every main-camera capture while contact shadows are on: the depth row of
// the first sun cascade, which points at the sun (confirmed in game with the
// probe below), whether the game uses sun shadows in this view at all, and
// the game's sun shadow maps (matrices, cascade splits, image views).
// The sun's constants of one S_PASS (direction, active, cascade and static matrices, splits): no image views.
// False = unreadable. Shared by PublishContactSun and the camera snapshots (Dec 2 2026 release test).
bool ReadSunConstants(std::uint64_t device, const PassDescriptor& pass, std::uint64_t dynamic, contact::Sun* out) {
  contact::Sun& sun = *out;
  std::array<float, 1u> used_bits = {};
  // _mCascadeMatrix[eye 0][0..7] are contiguous (stride 64), column-major.
  if (!ReadPassRange(device, pass, dynamic, kPassCascadeMatrix, sizeof(sun.cascade_matrices),
                     &sun.cascade_matrices[0][0])
      || !ReadPassRange(device, pass, dynamic, kPassCascadedUsed, sizeof(used_bits),
                        used_bits.data())) {
    return false;
  }
  std::uint32_t cascaded_used = 0u;
  std::memcpy(&cascaded_used, used_bits.data(), sizeof(cascaded_used));
  const float* cascade = sun.cascade_matrices[0];
  const float x = cascade[2u];
  const float y = cascade[6u];
  const float z = cascade[10u];
  const float length = std::sqrt(x * x + y * y + z * z);
  sun.active = cascaded_used != 0u && std::isfinite(length) && length > 1e-12f;
  if (sun.active) {
    sun.direction[0] = x / length;
    sun.direction[1] = y / length;
    sun.direction[2] = z / length;
    std::array<float, 4u> attenuation = {};
    std::array<float, 4u> blur_radius = {};
    std::array<float, 32u> params = {};
    sun.shadow_constants =
        ReadPassRange(device, pass, dynamic, kPassStaticShadowMatrix, sizeof(sun.static_matrix),
                      sun.static_matrix)
        && ReadPassRange(device, pass, dynamic, kPassCascadeAttenuation, sizeof(attenuation),
                         attenuation.data())
        && ReadPassRange(device, pass, dynamic, kPassStaticBlurRadius, sizeof(blur_radius),
                         blur_radius.data())
        && ReadPassRange(device, pass, dynamic, kPassCascadeParams, sizeof(params),
                         params.data());
    if (sun.shadow_constants) {
      for (std::size_t k = 0u; k < 8u; ++k) sun.cascade_splits[k] = params[k * 4u];
      sun.static_fade_start = attenuation[1u];
      sun.static_enabled = blur_radius[0u] != -1.f;
    }
    // The sun's scene zones (Dec 2 2026 evening, item 5): light 0 of the same set (S_LIGHT0 stride 112: _uiType at
    // 96, _uiVolumetricData 100, _uiSceneZoneBits 104). The light arrays are device-local (NEXT-AGENT-PROMPT-7: not
    // readable on the CPU), so the contact pass binds this range and reads it on the GPU (type check there too).
    if (pass.light0 != VK_NULL_HANDLE) {
      sun.light0_buffer = ToOpaque(pass.light0);
      sun.light0_offset = pass.light0_offset;
      sun.light0_known = true;
    }
  }
  // The generation these buffers belong to (Dec 3 2026 review; see ForgetLightBuffer): read at the set lookup.
  sun.lights_generation = pass.lights_generation;
  // The game's light list (Dec 3 2026: Lamp Shadows, Micro-Shadows), with or without the sun: the set's light arrays and
  // cluster buffers (read on the GPU) and the S_PASS cluster constants.
  if (pass.lights.Complete() && contact::LightListWanted()) {
    std::array<float, 16u> cluster_matrix = {};
    std::array<float, 4u> dims_words = {};
    std::array<float, 8u> factors = {};
    if (ReadPassRange(device, pass, dynamic, kPassClusterProjMatrix, sizeof(cluster_matrix), cluster_matrix.data())
        && ReadPassRange(device, pass, dynamic, kPassClusterDims, sizeof(dims_words), dims_words.data())
        && ReadPassRange(device, pass, dynamic, kPassClusterFactors, sizeof(factors), factors.data())) {
      std::array<std::uint32_t, 4u> dims = {};
      std::memcpy(dims.data(), dims_words.data(), sizeof(dims));
      bool finite = std::isfinite(factors[1u]) && std::isfinite(factors[5u]) && factors[5u] > 0.f;
      for (const float value : cluster_matrix) finite = finite && std::isfinite(value);
      if (finite && dims[0u] != 0u && dims[1u] != 0u && dims[2u] != 0u && dims[0u] <= 4096u && dims[1u] <= 4096u
          && dims[2u] <= 4096u && dims[3u] == dims[0u] * dims[1u]) {
        std::copy(cluster_matrix.begin(), cluster_matrix.end(), sun.cluster_matrix);
        std::copy(dims.begin(), dims.end(), sun.cluster_dims);
        sun.cluster_params[0] = factors[5u];  // _fInvNearP
        sun.cluster_params[1] = factors[1u];  // _fRcpLogZSliceGeomFactor
        for (std::size_t i = 0u; i < 2u; ++i) {
          sun.light_buffers[i] = ToOpaque(pass.lights.arrays[i]);
          sun.light_offsets[i] = pass.lights.array_offsets[i];
          sun.cluster_buffers[i] = ToOpaque(pass.lights.cluster[i]);
          sun.cluster_offsets[i] = pass.lights.cluster_offsets[i];
          sun.cluster_ranges[i] = pass.lights.cluster_ranges[i];
        }
        sun.lights_known = true;
        NoteLightListFound(sun.cluster_buffers[0]);  // Dec 10 2026: a switch holds the light buffers back
      }
    }
  }
  return true;
}

void PublishContactSun(
    std::uint64_t device, const PassDescriptor& pass, std::uint64_t dynamic,
    std::uint64_t now, VkDescriptorSet shadow_set, const std::array<float, 16u>& projection) {
  // (Dec 3 2026: also for Lamp Shadows, Micro-Shadows and Coloured AO Bounce, which run in the contact pass.)
#ifdef DETROIT_RT_POC
  // RT sun shadows (research builds, Dec 2) need the same sun with the contact shadows off.
  if (!contact::g_enabled.load(std::memory_order_relaxed) && !rt_poc::ShadowsEnabled() && !contact::ExtrasWanted()) {
    return;
  }
#else
  if (!contact::g_enabled.load(std::memory_order_relaxed) && !contact::ExtrasWanted()) return;
#endif
  contact::Sun sun = {};
  const VkCommandBuffer without_maps = t_capture_cb_without_maps;
  t_capture_cb_without_maps = VK_NULL_HANDLE;
  if (!ReadSunConstants(device, pass, dynamic, &sun)) return;
  if (sun.active) {
    // Dec 12 2026 (root cause A, contact::g_shadow_defer): no set holding the maps bound on this command buffer yet:
    // the capture waits for its first such bind (FinishPendingContactSun) instead of taking the last-known maps.
    const bool defer = without_maps != VK_NULL_HANDLE && contact::g_shadow_defer.load(std::memory_order_relaxed);
    if (!defer) LookUpShadowTextures(shadow_set, &sun, now);
    // The capture's own camera (_mView), so the contact pass can move the sun into the frame's camera when this
    // capture came from another view (Dec 2 2026 code review, all builds since the merge; contact_state.hpp
    // FrameCameraSun).
    sun.capture_view_known =
        ReadPassRange(device, pass, dynamic, kPassView, sizeof(sun.capture_view), sun.capture_view);
    if (sun.capture_view_known) {
      for (const float value : sun.capture_view) sun.capture_view_known &= std::isfinite(value);
    }
    // And its projection's scale (p00, p11): a second view with the same camera but another field of view has its
    // own cascade fit (Dec 2 2026 release test: Sun Visibility flickered; fov 27.87 / 24.37 deg 4 ms apart).
    sun.capture_projection[0] = projection[0u];
    sun.capture_projection[1] = projection[5u];
    if (defer) {
#ifdef DETROIT_TEST_TOOLS
      if (t_pending_contact_sun.command_buffer != VK_NULL_HANDLE) {
        GetDescriptorCensus().pending_dropped.fetch_add(1u, std::memory_order_relaxed);  // replaced by this one
      }
#endif
      t_pending_contact_sun = {without_maps, sun, now};
      return;
    }
  }
  contact::PublishSun(sun, now);
}

// A deferred capture's command buffer bound a set holding the maps (NoteGraphicsSetOne): look them up there and publish.
// Published with the later of its capture time and now, so the published tick never goes back.
void FinishPendingContactSun(VkCommandBuffer command_buffer, VkDescriptorSet set) {
  if (t_pending_contact_sun.command_buffer != command_buffer || command_buffer == VK_NULL_HANDLE) return;
  contact::Sun sun = t_pending_contact_sun.sun;
  const std::uint64_t now = std::max(t_pending_contact_sun.now, ssgi::NowMs());
  t_pending_contact_sun = {};
  LookUpShadowTextures(set, &sun, now);
  contact::PublishSun(sun, now);
#ifdef DETROIT_TEST_TOOLS
  GetDescriptorCensus().pending_finished.fetch_add(1u, std::memory_order_relaxed);
#endif
}

// Material probe (read-only, log only): the main camera's S_PASS settings that shape
// skin, eyes and highlights, to see what the game uses before any of them is changed:
// skin scattering on/off and width, the skin shadow offsets and skin Fresnel values, the
// specular anti-aliasing ("NDF filtering": widens highlights where normals vary inside a
// pixel) for materials and eyes, the eye roughness bias, the direct-specular clamp, and
// how much AO darkens direct / indirect light. Logged at start and whenever one of them
// changes (at most every 2 s, capped per session). Offsets from the reflected SPIR-V of
// the game's motion-vector pass 0xBB013DE1 (S_PASS struct; spvnames.py --structs).
// Lines start with "Detroit material probe".
constexpr bool kMaterialProbeEnabled = false;  // off for release (Nov 30): diagnostic only
constexpr std::uint32_t kMaterialProbeLogs = 30u;
constexpr std::uint64_t kMaterialProbeIntervalMs = 2000u;  // after a log line
constexpr std::uint64_t kMaterialProbeCheckMs = 500u;      // between checks
constexpr std::size_t kPassSkinLightSetup = 3520u;  // _LightSetup._vfSkinUVParamsAndNormalBias ..
constexpr std::size_t kPassMaterialFlags = 3904u;   // _fIBLIntensity .. _fTAADropsSharpness
constexpr std::size_t kPassSpecularFilter = 4000u;  // _fAARotation .. _fZero
constexpr std::size_t kPassEyeRoughnessBias = 4088u;

void LogMaterialConstants(
    std::uint64_t device, const PassDescriptor& pass, std::uint64_t dynamic, std::uint64_t now) {
  if (!kMaterialProbeEnabled) return;
  static std::atomic_uint32_t logged = 0u;
  static std::atomic_uint64_t next_ms = 0u;
  static std::mutex mutex;
  static std::array<float, 20u> last = {};
  static bool have_last = false;
  if (logged.load(std::memory_order_relaxed) >= kMaterialProbeLogs) return;
  std::uint64_t next = next_ms.load(std::memory_order_relaxed);
  if (now < next) return;
  // One check per interval across all recording threads.
  if (!next_ms.compare_exchange_strong(next, now + kMaterialProbeCheckMs,
                                       std::memory_order_relaxed)) {
    return;
  }
  std::array<float, 16u> skin = {};      // 3520..3583
  std::array<float, 14u> flags = {};     // 3904..3959
  std::array<float, 10u> specular = {};  // 4000..4039
  std::array<float, 1u> eye = {};        // 4088
  if (!ReadPassRange(device, pass, dynamic, kPassSkinLightSetup, sizeof(skin), skin.data())
      || !ReadPassRange(device, pass, dynamic, kPassMaterialFlags, sizeof(flags), flags.data())
      || !ReadPassRange(device, pass, dynamic, kPassSpecularFilter, sizeof(specular),
                        specular.data())
      || !ReadPassRange(device, pass, dynamic, kPassEyeRoughnessBias, sizeof(eye), eye.data())) {
    return;
  }
  const auto as_int = [](float value) {
    std::int32_t result = 0;
    std::memcpy(&result, &value, sizeof(result));
    return result;
  };
  // What counts as a change (exposure, near/far and the like move all the time).
  const std::array<float, 20u> watched = {
      skin[0u], skin[1u], skin[2u], skin[3u], skin[8u], skin[9u], skin[10u], skin[11u],
      skin[13u], flags[2u], flags[3u], static_cast<float>(as_int(flags[8u])),
      static_cast<float>(as_int(flags[9u])), specular[1u], specular[4u], specular[5u],
      specular[6u], specular[7u], specular[8u], eye[0u]};
  {
    const std::lock_guard lock(mutex);
    bool changed = !have_last;
    for (std::size_t index = 0u; index < watched.size() && !changed; ++index) {
      const float a = watched[index];
      const float b = last[index];
      changed = !(std::abs(a - b) <= 1e-4f * std::max(1.f, std::abs(a)));
    }
    if (!changed) return;
    last = watched;
    have_last = true;
  }
  next_ms.store(now + kMaterialProbeIntervalMs, std::memory_order_relaxed);
  logged.fetch_add(1u, std::memory_order_relaxed);
  reshade::log::message(
      reshade::log::level::info,
      std::format(
          "Detroit material probe: skinSSS={} hairPrepass={} SSSWidth={:.4g} "
          "skinUVParamsNormalBias=({:.4g},{:.4g},{:.4g},{:.4g}) skinF0F90=({:.4g},{:.4g},{:.4g},{:.4g}) "
          "offsetBias={:.4g} | NDF variance={:.4g} threshold={:.4g} eye variance={:.4g} "
          "threshold={:.4g} surfaceGradientFiltering={:.4g} eyeRoughnessBias={:.4g} "
          "clampDirectSpecular={:.4g} AArotation={:.4g} | AO direct={:.3g} indirect={:.3g} "
          "IBL={:.3g} GI={:.3g} emissive={:.3g} TAAdropsSharpness={:.3g} localExposure={:.3g}",
          as_int(flags[8u]), as_int(flags[9u]), skin[13u], skin[0u], skin[1u], skin[2u],
          skin[3u], skin[8u], skin[9u], skin[10u], skin[11u], skin[14u], specular[4u],
          specular[5u], specular[6u], specular[7u], specular[8u], eye[0u], specular[1u],
          specular[0u], flags[2u], flags[3u], flags[0u], flags[1u], flags[7u], flags[13u],
          flags[10u])
          .c_str());
}

// Called for each accepted main-camera S_PASS capture (at most every 2 ms).
void ProbeContactShadowInputs(
    std::uint64_t device, VkDescriptorSet set, const PassDescriptor& pass,
    std::uint64_t dynamic, const std::array<float, 16u>& p, std::uint64_t now,
    VkDescriptorSet shadow_set) {
  LogMaterialConstants(device, pass, dynamic, now);
  PublishContactSun(device, pass, dynamic, now, shadow_set, p);
  if (!kContactProbeEnabled) return;
  auto& probe = GetPassProbe();
  const bool sun_due =
      now >= probe.next_sun_ms.load(std::memory_order_relaxed)
      && probe.sun_logged.load(std::memory_order_relaxed) < kContactSunLogs;
  const bool lights_due =
      now >= probe.next_lights_ms.load(std::memory_order_relaxed)
      && probe.lights_logged.load(std::memory_order_relaxed) < kContactLightLogs;
  if (!sun_due && !lights_due) return;

  std::optional<LightArrayDescriptors> lights;
  std::size_t light_sets = 0u;
  {
    const std::shared_lock lock(probe.mutex);
    light_sets = probe.light_sets.size();
    const auto entry = probe.light_sets.find(ToOpaque(set));
    if (entry != probe.light_sets.end() && entry->second.buffers[0u] != VK_NULL_HANDLE
        && entry->second.buffers[1u] != VK_NULL_HANDLE) {
      lights = entry->second;
    }
  }

  if (sun_due) {
    std::uint64_t next = probe.next_sun_ms.load(std::memory_order_relaxed);
    if (now >= next
        && probe.next_sun_ms.compare_exchange_strong(
            next, now + kContactSunIntervalMs, std::memory_order_relaxed)) {
      LogContactSun(device, pass, dynamic, p,
                    probe.sun_logged.fetch_add(1u, std::memory_order_relaxed),
                    lights.has_value(), light_sets);
    }
  }
  // Sets without light arrays (unlit draws) just wait for the next lit one.
  if (lights_due && lights.has_value()) {
    std::uint64_t next = probe.next_lights_ms.load(std::memory_order_relaxed);
    if (now >= next
        && probe.next_lights_ms.compare_exchange_strong(
            next, now + kContactLightsIntervalMs, std::memory_order_relaxed)) {
      LogContactLights(device, *lights, p,
                       probe.lights_logged.fetch_add(1u, std::memory_order_relaxed));
    }
  }
}

