// Descriptor set lifetime, see-through leaves (cut-out test from SPIR-V), base colour materials and BRDF reads.
// Part of rt_poc.cpp: included at its original place inside it (rebuild Phase 2, Dec 11 2026: the code
// was moved unchanged, in the same order; not a standalone header).

// ---- Descriptor set lifetime (RT review 2 and 11, Dec 9 2026) ----------------------------------------------------
// The game allocates a new bindless set every frame and recycles handles. A recycled handle inherited the old set's slot
// maps, and the trace could bind g_frame_set after the game had freed it or reset / destroyed its pool (undefined). Now
// every allocate / free / pool reset / pool destroy forgets the sets in all tracking maps, and a set is bound only while
// it is known alive with the serial it was published with.
std::uint64_t g_frame_set_serial = 0u;  // g_frame_set's allocation serial (g_frame_set_mutex)
std::uint64_t g_frame_set_frame = 0u;   // the present count when it was published (g_probe_frame)
// Dec 11 2026 (Wider Culling flicker; the author: "lets try the other fix"): the last set chosen in the previous present
// (g_frame_set_mutex), so every SSR pass can bind the same kind of set: the previous present's. Mixing this present's
// (when published before the record) and the last one's (when not) is what flickered. "prevset=0": as before.
std::uint64_t g_prev_frame_set = 0u, g_prev_frame_set_layout = 0u, g_prev_frame_set_serial = 0u, g_prev_frame_set_frame = 0u;
std::array<std::uint32_t, 16> g_prev_frame_set_offsets = {};
std::atomic<int> g_prev_set_live{0};  // test builds' "prevset=0|1". Off by default since Dec 11 2026 ~04:00: on, NO instance got its material (auto test prevset-ab: 0 vs ~500 per fill), so Object Materials did nothing
// Dec 9 2026: main-view draws per bindless set and present (g_frame_set_mutex); g_frame_set is the one with the most
// draws this present (else the last present's).
struct FrameSetCandidate {
  std::uint64_t set = 0u, layout = 0u, serial = 0u, frame = 0u, count = 0u;
  std::array<std::uint32_t, 16> offsets = {};
};
std::array<FrameSetCandidate, 8> g_frame_set_candidates = {};
// Dec 9 2026: the same for the cut-out set (draws with a leaf cut-out): set 5 of the leaf trace (g_frame_set_mutex).
std::array<FrameSetCandidate, 8> g_cut_set_candidates = {};
std::uint64_t g_cut_set = 0u, g_cut_set_layout = 0u, g_cut_set_serial = 0u, g_cut_set_frame = 0u;
std::array<std::uint32_t, 16> g_cut_set_offsets = {};
thread_local std::uint64_t t_bound_cut_set = 0u, t_bound_cut_layout = 0u, t_bound_cut_serial = 0u;
thread_local std::array<std::uint32_t, 16> t_bound_cut_offsets = {};
std::atomic<std::uint64_t> g_cut_bound{0u};  // SSR passes binding a cut-out set of their own as set 5 (log)
// Dec 10 2026 (the Hostage: RT materials off): the set most main-view entry draws with a bindless layout WITHOUT the
// game's GI bindings use (g_frame_set_mutex). Taken as set 4 (no-GI trace variant) only when no set with the GI
// bindings was published this present.
std::array<FrameSetCandidate, 8> g_nogi_set_candidates = {};
std::uint64_t g_nogi_set = 0u, g_nogi_set_layout = 0u, g_nogi_set_serial = 0u, g_nogi_set_frame = 0u;
std::array<std::uint32_t, 16> g_nogi_set_offsets = {};
std::atomic<std::uint64_t> g_nogi_bound{0u};  // SSR passes that bound a no-GI set as set 4 (log)
std::atomic<std::uint64_t> g_frame_set_switches{0u};  // the chosen set changed within a present (log)
// Dec 9 2026 (leaves never placed): fills whose leaf draws' majority set is / is not the bound one; this frame's leaf
// draws in / not in the bound set (log).
std::atomic<std::uint64_t> g_leaf_majority_bound{0u}, g_leaf_majority_other{0u};
std::atomic<std::uint64_t> g_leaf_draws_bound{0u}, g_leaf_draws_other{0u};
// Dec 10 2026 (pop lines): per SSR record (record & 63), the set kind bound (bits 0-1) | record << 2.
std::array<std::atomic<std::uint32_t>, 64> g_bound_kind_ring = {};
std::atomic<std::uint64_t> g_bound_from_this{0u}, g_bound_from_last{0u};  // the SSR pass's set: this / last present's
std::atomic<std::uint64_t> g_leaf_merged{0u}, g_leaf_by_range{0u};  // leaf entries merged / matched by range (log)
// This frame's leaf draws: whose index range / object number a bound-set draw also has; with another frame key than
// the chosen one; drawn with depth test EQUAL (log, Dec 9).
std::atomic<std::uint64_t> g_leaf_range_in_bound{0u}, g_leaf_object_in_bound{0u}, g_leaf_other_key{0u},
    g_leaf_depth_equal{0u};
thread_local std::uint64_t t_bound_serial = 0u;  // t_bound_set's allocation serial
std::atomic<std::uint64_t> g_frame_set_rejected{0u};  // frame sets not bound: freed, unknown or too old (log)
std::atomic<std::uint64_t> g_sets_forgotten{0u};      // tracked sets forgotten at allocate / free / reset (log)
std::atomic<std::uint64_t> g_set_pool_resets{0u};     // pool resets and destroys seen (log)

struct SetLifetime {
  std::mutex mutex;
  std::unordered_map<std::uint64_t, std::pair<std::uint64_t, std::uint64_t>> sets;  // set -> (pool, serial)
  std::unordered_map<std::uint64_t, std::unordered_set<std::uint64_t>> pools;        // pool -> its live sets
  std::uint64_t next_serial = 1u;
};

SetLifetime& SetLife() {
  static SetLifetime life;
  return life;
}

// The set's allocation serial while it is alive, else 0.
[[nodiscard]] std::uint64_t SetSerial(std::uint64_t set) {
  if (set == 0u) return 0u;
  auto& life = SetLife();
  const std::lock_guard lock(life.mutex);
  const auto found = life.sets.find(set);
  return found != life.sets.end() ? found->second.second : 0u;
}

// Test builds' "setforget=0|1" (Dec 9 2026, speed A/B): 0 = allocations leave the slot maps alone (as before review fix 2).
std::atomic<bool> g_set_forget{true};
// Test builds' "deferslot=0|1" (Dec 9 2026): 1 (default) = draw records get their slot at submit, not when recorded.
std::atomic<bool> g_defer_slots{true};
std::atomic<std::uint64_t> g_deferred_resolved{0u}, g_deferred_unusable{0u};  // (log)

// Erases the sets from every tracking map and clears the frame set if it is one of them. No lock held by the caller.
// slot_maps (Dec 9, speed): only at allocation (the recycled-handle case). Pool resets and frees used to scan ~1000 sets
// under Descriptors().mutex ~30 times a second; a freed set is never bound (liveness serial) and its maps are cleared
// when the handle is allocated again.
void ForgetSetsTracking(const std::vector<std::uint64_t>& sets, bool slot_maps) {
  if (sets.empty()) return;
  // Re-review: the exclusive lock (which stalls the draw threads' lookups) only when a map holds one of the sets.
  bool tracked = false;
  if (slot_maps && g_set_forget.load(std::memory_order_relaxed)) {
    auto& d = Descriptors();
    const std::shared_lock lock(d.mutex);
    for (const std::uint64_t set : sets) {
      if (d.per_draw.count(set) != 0u || d.matrices.count(set) != 0u || d.pass.count(set) != 0u
          || d.light1.count(set) != 0u || d.light0.count(set) != 0u || d.positions.count(set) != 0u
          || d.normals.count(set) != 0u) {
        tracked = true;
        break;
      }
    }
  }
  if (tracked) {
    auto& d = Descriptors();
    const std::unique_lock lock(d.mutex);
    std::uint64_t forgotten = 0u;
    for (const std::uint64_t set : sets) {
      forgotten += d.per_draw.erase(set) + d.matrices.erase(set) + d.pass.erase(set) + d.light1.erase(set)
                   + d.light0.erase(set) + d.positions.erase(set) + d.normals.erase(set);
    }
    if (forgotten != 0u) g_sets_forgotten.fetch_add(forgotten, std::memory_order_relaxed);
  }
  {
    const std::lock_guard lock(g_fog_view_mutex);
    if (!g_fog_views.empty()) {
      for (const std::uint64_t set : sets) g_fog_views.erase(set);
    }
    if (!g_dfg_views.empty()) {
      for (const std::uint64_t set : sets) g_dfg_views.erase(set);
    }
  }
  MirrorForgetSets(sets);  // DGI's own texture array (item 23, Dec 12 2026)
  {
    const std::lock_guard lock(g_frame_set_mutex);
    if (g_frame_set != 0u && std::find(sets.begin(), sets.end(), g_frame_set) != sets.end()) {
      g_frame_set = 0u;
      g_frame_set_layout = 0u;
      g_frame_set_serial = 0u;
    }
    for (auto& c : g_frame_set_candidates) {
      if (c.set != 0u && std::find(sets.begin(), sets.end(), c.set) != sets.end()) c = {};
    }
    for (auto& c : g_cut_set_candidates) {
      if (c.set != 0u && std::find(sets.begin(), sets.end(), c.set) != sets.end()) c = {};
    }
    if (g_cut_set != 0u && std::find(sets.begin(), sets.end(), g_cut_set) != sets.end()) {
      g_cut_set = 0u;
      g_cut_set_layout = 0u;
      g_cut_set_serial = 0u;
    }
    for (auto& c : g_nogi_set_candidates) {
      if (c.set != 0u && std::find(sets.begin(), sets.end(), c.set) != sets.end()) c = {};
    }
    if (g_nogi_set != 0u && std::find(sets.begin(), sets.end(), g_nogi_set) != sets.end()) {
      g_nogi_set = 0u;
      g_nogi_set_layout = 0u;
      g_nogi_set_serial = 0u;
    }
  }
}

void NoteSetsAllocated(VkDescriptorPool pool, const VkDescriptorSet* sets, std::uint32_t count) {
  if (sets == nullptr || count == 0u) return;
  std::vector<std::uint64_t> handles;
  handles.reserve(count);
  {
    auto& life = SetLife();
    const std::lock_guard lock(life.mutex);
    auto& members = life.pools[Opaque(pool)];
    for (std::uint32_t i = 0u; i < count; ++i) {
      const std::uint64_t set = Opaque(sets[i]);
      if (set == 0u) continue;
      handles.push_back(set);
      // A recycled handle: drop it from its old pool's list first.
      const auto old = life.sets.find(set);
      if (old != life.sets.end() && old->second.first != Opaque(pool)) {
        const auto old_pool = life.pools.find(old->second.first);
        if (old_pool != life.pools.end()) old_pool->second.erase(set);
      }
      life.sets[set] = {Opaque(pool), life.next_serial++};
      members.insert(set);
    }
  }
  ForgetSetsTracking(handles, true);  // a new (or recycled) set has no slots until the game writes them
}

void NoteSetsFreed(VkDescriptorPool pool, const VkDescriptorSet* sets, std::uint32_t count) {
  if (sets == nullptr || count == 0u) return;
  std::vector<std::uint64_t> handles;
  handles.reserve(count);
  {
    auto& life = SetLife();
    const std::lock_guard lock(life.mutex);
    const auto members = life.pools.find(Opaque(pool));
    for (std::uint32_t i = 0u; i < count; ++i) {
      const std::uint64_t set = Opaque(sets[i]);
      if (set == 0u) continue;
      handles.push_back(set);
      life.sets.erase(set);
      if (members != life.pools.end()) members->second.erase(set);
    }
  }
  ForgetSetsTracking(handles, false);
}

// vkResetDescriptorPool / vkDestroyDescriptorPool: every set of the pool.
void NotePoolEmptied(VkDescriptorPool pool, bool destroyed) {
  std::vector<std::uint64_t> handles;
  {
    auto& life = SetLife();
    const std::lock_guard lock(life.mutex);
    const auto members = life.pools.find(Opaque(pool));
    if (members != life.pools.end()) {
      handles.assign(members->second.begin(), members->second.end());
      for (const std::uint64_t set : handles) life.sets.erase(set);
      if (destroyed) {
        life.pools.erase(members);
      } else {
        members->second.clear();
      }
    }
  }
  g_set_pool_resets.fetch_add(1u, std::memory_order_relaxed);
  ForgetSetsTracking(handles, false);
}

// Bug skim item 5 (Dec 9 2026): at allocation, the variable descriptor count of sets whose bindless layout has a
// variable-count binding (none known in Detroit so far: the layout's log line says). Without the allocate-info struct the
// count is 0 (Vulkan's rule).
void NoteVariableCounts(const VkDescriptorSetAllocateInfo* info, const VkDescriptorSet* sets) {
  if (info == nullptr || sets == nullptr || info->pSetLayouts == nullptr) return;
  {
    const std::shared_lock lock(g_leaf_layouts_mutex);
    if (g_leaf_variable_binding.empty() && g_set_variable_count.empty()) return;
  }
  const VkDescriptorSetVariableDescriptorCountAllocateInfo* variable = nullptr;
  for (auto* p = static_cast<const VkBaseInStructure*>(info->pNext); p != nullptr; p = p->pNext) {
    if (p->sType == VK_STRUCTURE_TYPE_DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_ALLOCATE_INFO) {
      variable = reinterpret_cast<const VkDescriptorSetVariableDescriptorCountAllocateInfo*>(p);
    }
  }
  const std::unique_lock lock(g_leaf_layouts_mutex);
  for (std::uint32_t i = 0u; i < info->descriptorSetCount; ++i) {
    const std::uint64_t set = Opaque(sets[i]);
    if (g_leaf_variable_binding.count(Opaque(info->pSetLayouts[i])) == 0u) {
      g_set_variable_count.erase(set);
      continue;
    }
    std::uint32_t count = 0u;
    if (variable != nullptr && variable->pDescriptorCounts != nullptr && i < variable->descriptorSetCount) {
      count = variable->pDescriptorCounts[i];
    }
    if (g_set_variable_count.size() > kMaxTrackedSets) g_set_variable_count.clear();
    g_set_variable_count[set] = count;
    g_variable_sets.fetch_add(1u, std::memory_order_relaxed);
  }
}

// A set's leaf counts (textures << 32 | materials) and GI counts (b13, b25, b26, b33), its layout's maximum clamped to
// its own variable count where that binding is variable (unknown set: 0, so nothing past the end is read).
void ClampedSetCounts(std::uint64_t set, std::uint64_t layout, std::uint64_t* leaf, std::array<std::uint32_t, 4>* gi) {
  *leaf = 0u;
  *gi = {};
  if (layout == 0u) return;
  const std::shared_lock lock(g_leaf_layouts_mutex);
  if (const auto found = g_leaf_layout_counts.find(layout); found != g_leaf_layout_counts.end()) *leaf = found->second;
  if (const auto found = g_gi_layout_counts.find(layout); found != g_gi_layout_counts.end()) *gi = found->second;
  const auto variable = g_leaf_variable_binding.find(layout);
  if (variable == g_leaf_variable_binding.end()) return;
  const auto own = g_set_variable_count.find(set);
  const std::uint32_t count = own != g_set_variable_count.end() ? own->second : 0u;
  std::uint32_t textures = static_cast<std::uint32_t>(*leaf >> 32u), materials = static_cast<std::uint32_t>(*leaf);
  switch (variable->second) {
    case kLeafTextureBinding: textures = std::min(textures, count); break;
    case kLeafMaterialBinding: materials = std::min(materials, count); break;
    case kGiTexturesBinding: (*gi)[0] = std::min((*gi)[0], count); break;
    case kGiHashBinding: (*gi)[1] = std::min((*gi)[1], count); break;
    case kGiCoordsBinding: (*gi)[2] = std::min((*gi)[2], count); break;
    case kGiObjectsBinding: (*gi)[3] = std::min((*gi)[3], count); break;
    default: break;
  }
  *leaf = (static_cast<std::uint64_t>(textures) << 32u) | materials;
}

// CheckMissionLoad: the frame set from before a load is never bound (the next main-view draw publishes a new one).
void ForgetFrameSetAfterLoad() {
  const std::lock_guard lock(g_frame_set_mutex);
  g_frame_set = 0u;
  g_frame_set_layout = 0u;
  g_frame_set_serial = 0u;
  g_frame_set_candidates = {};
  g_cut_set_candidates = {};
  g_cut_set = 0u;
  g_cut_set_layout = 0u;
  g_cut_set_serial = 0u;
  g_nogi_set_candidates = {};
  g_nogi_set = 0u;
  g_nogi_set_layout = 0u;
  g_nogi_set_serial = 0u;
}

std::mutex g_sun_mutex;
std::array<float, 4> g_sun_dir = {};    // view space, w 1 = usable
std::array<float, 4> g_sun_colour = {};
float g_sun_scale = 1.f;                // the fitted scale (g_sun_mutex), WITHOUT the game's exposure (Dec 8 evening)
// Dec 11 2026 (rebuild Phase 3, test builds' "sunsoft"): the game's sun shadow filter width per cascade, for header row 267:
// x / y = the split depths of cascades 1-4 (metres, halves), z / w = the filter radius of cascades 0-3 (metres, halves),
// from S_PASS _vfCascadeParams (.x split, .y blur radius in texels), _vfShadowCascadeTextureTexelSize and the cascade
// matrices (their first row's length = shadow-map UV per metre). Under g_sun_mutex.
std::array<std::uint32_t, 4> g_sun_soft_row = {};
std::array<float, 8> g_sun_soft_metres = {};  // log: splits 1-4, radii 0-3
std::atomic<int> g_sun_soft_live{-1};
std::atomic<int> g_trust_guard_live{1};
std::atomic<int> g_prev_alt_live{1};
// Dec 13 2026: test builds' "mirrordirect=0|1" (1 default): with DGI's texture array, a material taken under the very set
// the trace binds (sources 3 same set, 5 alt) is read from that set like this frame's own draws, not only through the
// mesh's cache (row 266 w bit 32).
// Dec 13 2026, auto test (mirrordirect-1 vs -0, Eden Club): ON read the alt / same-set numbers out of bounds 28.7 M /
// 0.84 M times (vs 1.05 M / 0.04 M off) and popped more (215 vs 126 per 46 windows): those numbers are NOT valid in the
// bound set as assumed. Off by default (as before); kept as a test word for later research.
std::atomic<int> g_mirror_direct_live{0};
// Dec 13 2026 (drop split: "no cache entry" was 100 % "never written": a mesh's entry is stored only when a ray happens
// to hit one of its instances while that instance is this frame's own draw): test builds' "matprime=0|1" (1 default):
// the trace's first threads store every fresh instance's material (DGI slots of base colour, roughness, metal) in its
// mesh's entry before tracing (row 266 w bit 64).
std::atomic<int> g_mat_prime_live{1};
// Dec 13 2026 (full ray cone, ChatGPT's research brief / RT Gems ch. 20): test builds' "raycone=0|1": material hits pick
// the texture level from the texture's own density on the triangle and the cone width over the hit's cosine (row 266 w
// bit 128); 0 = the fixed 2 mm texel as before. ON by default since Dec 13 ~06:30 (the author: "Can you turn it on by
// default"), before an on / off comparison in play.
std::atomic<int> g_ray_cone_live{1};
// Dec 12 2026 (root cause C): remembered objects stored and placed with the game's exact view of the fill's frame (1,
// default) or the RT pass's chained camera (0, test builds' "ghostcam=0": as before). Counters for the 5-s test log:
// fills with each, and how far the chained camera was from the exact one (position mm, rotation millidegrees).
std::atomic<int> g_ghost_exact_camera_live{1};
// Dec 12 2026 (band-aid item 36): test builds' "shinecaps=1" = Material Shine's old highlight floor and cap (row 266 w bit 4).
std::atomic<int> g_shine_caps_live{0};
// Dec 12 2026 (root cause D probe, test builds): contact passes recorded when this frame's SSR pass was already recorded
// (a newer pending slot) or not (TakeSceneForPass).
std::atomic<std::uint64_t> g_contact_order_ssr_first{0u};
std::atomic<std::uint64_t> g_contact_order_contact_first{0u};
// Dec 12 2026 (root cause D, RT AO's part; band-aid item 31): the same probe for the RT AO pass (TakeAoScene), to learn
// whether this frame's scene could be bound there too.
std::atomic<std::uint64_t> g_ao_order_ssr_first{0u};
std::atomic<std::uint64_t> g_ao_order_ao_first{0u};
// Test builds' "aoscene=1" (Dec 12 2026, root cause D for RT AO; off by default until measured): RT AO binds this
// frame's scene as the RT sun shadows do. Its pass runs on another submit: the scene-built counters ("build signal was
// not submitted yet") show whether its submit comes after this frame's build signal. Counters of the scene it took.
std::atomic<int> g_ao_this_frame_live{0};
std::atomic<std::uint64_t> g_ao_scene_this_frame{0u};
std::atomic<std::uint64_t> g_ao_scene_last{0u};
// Root cause D fix (Dec 12 2026): RT sun shadows bind this frame's scene (1, default) or the last finished one (0, test
// builds' "sunscene=0"); counters of which one each contact pass took.
std::atomic<int> g_sun_this_frame_live{1};
// Dec 12 2026 (band-aid item 26): material hits lit by the game's own sun term (1, default) or the fitted scale (0,
// test builds' "sunmodel=0"); row 266 w bit 8.
std::atomic<int> g_sun_game_model_live{1};
std::atomic<std::uint64_t> g_sun_scene_this_frame{0u};
std::atomic<std::uint64_t> g_sun_scene_last{0u};
std::atomic<std::uint64_t> g_ghost_cam_exact_fills{0u};
std::atomic<std::uint64_t> g_ghost_cam_chain_fills{0u};
std::atomic<std::uint64_t> g_ghost_cam_no_view_fills{0u};
std::atomic<std::uint64_t> g_ghost_cam_gap_um_sum{0u};
std::atomic<std::uint64_t> g_ghost_cam_gap_um_max{0u};
std::atomic<std::uint64_t> g_ghost_cam_step_um_max{0u};
std::atomic<std::uint64_t> g_ghost_cam_turn_mdeg_max{0u};
std::atomic<std::uint32_t> g_tex_cache_next{0u};  // Dec 11 2026 (S2): next texture-number cache slot
std::atomic<int> g_shine_live{0};  // Dec 11 2026: the window's "Material Shine" (RtPocShine): the game's BRDF + its cubemaps at hits
std::atomic<int> g_mat_share_live{0};  // Dec 11 2026: test builds' "matshare=N" (percent; 0 = the usual 75 %)
std::atomic<int> g_own_tex_live{0};
std::atomic<int> g_mem_learn_live{0};  // Dec 11 2026: test builds' "memlearn=0|1" (header row 266 w bit 1)  // OFF since Dec 11 ~05:57: both A/B orders showed MORE flicker with it on (+~1.3 points)  // Dec 11 2026 (S2): test builds' "owntex=0|1" (header row 266 w)
std::atomic<int> g_same_serial_live{0};  // Dec 11 2026: test builds' "sameserial=0|1" (0 default: no proven effect, auto test sameserial-ab)  // Dec 11 2026: test builds' "trustguard=0|1" (1 default: the material trust guard)  // -1: the ini's RtPocSunSoft (SunSoftWanted)
float g_exposure = 0.f;                 // the game's _fLocalSceneExposure (S_PASS +3944) of the main view, 0 = not read
float g_game_gi_intensity = 0.f;        // the game's _fGIIntensity (S_PASS +3908), 0 = not read
BufferRange g_sun_light = {};           // the main view's S_LIGHT_ARRAY1 (its [0] = the sun), g_sun_mutex
BufferRange g_lamp_light0 = {};         // the main view's S_LIGHT_ARRAY0 (Dec 10 2026: lamps at RT hits), g_sun_mutex
// IEEE half -> float (log only).
[[nodiscard]] float HalfToFloat(std::uint64_t bits16) {
  const std::uint32_t h = static_cast<std::uint32_t>(bits16 & 0xFFFFu);
  const std::uint32_t sign = (h >> 15u) & 1u, exponent = (h >> 10u) & 31u, mantissa = h & 1023u;
  float value;
  if (exponent == 0u) {
    value = std::ldexp(static_cast<float>(mantissa), -24);
  } else if (exponent == 31u) {
    value = mantissa != 0u ? std::numeric_limits<float>::quiet_NaN() : std::numeric_limits<float>::infinity();
  } else {
    value = std::ldexp(static_cast<float>(mantissa + 1024u), static_cast<int>(exponent) - 25);
  }
  return sign != 0u ? -value : value;
}

std::atomic<std::uint64_t> g_exposure_jumps{0u};  // exposure changes over 5 % between reads (scene zones; log)
std::uint64_t g_sun_fits = 0u;
std::atomic<std::uint64_t> g_mat_hits{0u}, g_mat_shaded{0u}, g_mat_lit{0u}, g_mat_bounds{0u}, g_mat_samples{0u};
// Dec 9 2026: which bound check failed (frame words 340-344): material number, UV vertex, position vertex, material word
// past its buffer, texture number past the array.
std::array<std::atomic<std::uint64_t>, 5> g_mat_bound_checks = {};
// Dec 10 2026: the glass flicker probe (frame words 363-370; detroit_rt_reflect.glsli ProbeRecord), summed per 5 s.
std::array<std::atomic<std::uint64_t>, 61> g_probe_counts = {};
std::array<std::atomic<std::uint64_t>, 3> g_leaf_test_counts = {};  // leaf test: tested, kept, passed (words 345-347)
// Rays behind the camera (Dec 9 2026; words 348-352, detroit_rt_reflect main, 1 pixel in 16): first rays heading
// behind the camera; they end on a live main-view object, an off-screen camera's object, a remembered one, nothing.
std::array<std::atomic<std::uint64_t>, 5> g_behind_counts = {};
// Lamps at hits (Dec 10 2026, words 353-358): groups with both arrays, lamps of type 2-4 seen, lamps listed, hits
// asking with lamps listed, hits lit, lamp contributions.
std::array<std::atomic<std::uint64_t>, 6> g_lamp_gpu_counts = {};
std::string g_word_fail_detail;  // Dec 10 2026: the last 'material word past its buffer' hit (g_sun_mutex; log)
[[nodiscard]] std::string PassFramesText();  // off-screen camera refresh (test builds), defined by RecordShadowDraw


// Shadow-map draws (log, summed per 5 s).
std::atomic<std::uint64_t> g_smap_recorded{0u};       // recorded with a usable pass
std::atomic<std::uint64_t> g_smap_pass_unusable{0u};  // draws in a perspective / unreadable pass (left out)
// Off-screen cameras (Dec 9 2026; the author's /goal "realtime offscreen camera information with RT reflections"): the
// game's perspective depth passes (lamp shadow views in the 11468² atlas, and its 287x120 view) are taken too with
// Lamp Views on (RtPocLampViews / test word "lamps="). Indoors and at night there is no sun pass, so before this
// the reflections had almost no live off-screen objects there (hallway: 911 lamp-view draws per fill left out).
std::atomic<std::uint64_t> g_smap_lamp_recorded{0u};   // perspective-pass draws recorded
std::atomic<std::uint64_t> g_smap_lamp_kept{0u};       // objects kept whose pick came from a perspective pass
std::atomic<std::uint64_t> g_smap_lamp_passes{0u};     // perspective passes accepted (pass reads, not draws)
// Placement proof (test word "lampcheck=0|1", test builds; off by default): see the fill.
std::atomic<int> g_lamp_check_live{0};
std::atomic<std::uint64_t> g_lamp_check_placed{0u};  // lamp-view copies of on-screen objects placed (per 5 s)
std::atomic<std::uint64_t> g_smap_fills = 0u;
std::atomic<std::uint64_t> g_smap_no_view = 0u;       // fills without the main camera of the chosen frame
std::atomic<std::uint64_t> g_smap_candidates = 0u;    // this frame's shadow-map draws
std::atomic<std::uint64_t> g_smap_other_frame = 0u;   // from another frame (left out)
std::atomic<std::uint64_t> g_smap_in_main = 0u;       // their object is drawn in the main view (left out)
std::atomic<std::uint64_t> g_smap_coarser = 0u;       // the object is also in a finer cascade (left out)
std::atomic<std::uint64_t> g_smap_over_cap = 0u;
std::atomic<std::uint64_t> g_smap_kept = 0u;          // handed to the placement
std::atomic<std::uint64_t> g_smap_placed = 0u;        // placed as instances
std::atomic<std::uint64_t> g_smap_frame_key_same = 0u;  // kept ones with the main view's matrices key
// Steadiness (Dec 8 2026, the author: flicker with Off-Screen Objects on): an object joins only when the shadow passes drew
// it in the fill before too (one-frame appearances never show); counted: new this fill (held back), gone since.
std::atomic<std::uint64_t> g_smap_held_back = 0u;  // held from their slot (not drawn with their mesh this fill)
std::atomic<std::uint64_t> g_smap_gone = 0u;       // holds ended (on screen again, or not drawn for kHoldFills)
std::atomic<std::uint64_t> g_smap_started = 0u;    // holds started
std::atomic<std::uint64_t> g_smap_active = 0u;     // holds at the last fill
std::atomic<bool> g_smap_reset{false};             // the hold slots were cleared: drop the CPU holds
std::atomic<std::uint64_t> g_smap_held_no_build{0u};  // held copies whose mesh was gone (not rebuilt from an old draw)
std::atomic<std::uint64_t> g_smap_resets{0u};         // hold resets (RT world restarts)

// True when a SPIR-V module contains a discard (OpKill 252, OpTerminateInvocation 4416,
// OpDemoteToHelperInvocation 5380).
[[nodiscard]] bool SpirvDiscards(const void* code, std::size_t size) {
  if (code == nullptr || size < 20u || (size % 4u) != 0u) return false;
  const auto* words = static_cast<const std::uint32_t*>(code);
  const std::size_t count = size / 4u;
  if (words[0] != 0x07230203u) return false;
  for (std::size_t i = 5u; i < count;) {
    const std::uint32_t word_count = words[i] >> 16u;
    const std::uint32_t opcode = words[i] & 0xFFFFu;
    if (opcode == 252u || opcode == 4416u || opcode == 5380u) return true;
    if (word_count == 0u) return false;
    i += word_count;
  }
  return false;
}
// RT glass (Dec 8 2026): the pixel shader's colour output at location 0 is an integer (the game's refractive glass,
// e.g. 0x177AF973 / 0x4C798996 / 0xC4B08D98 of the Dec 5 dump: it reads the scene colour, adds its reflection and
// writes the packed E5B9G9R9 result into the final image in the refraction pass after the SSR composite).
[[nodiscard]] bool SpirvColourOutputIsInteger(const void* code, std::size_t size) {
  if (code == nullptr || size < 20u || (size % 4u) != 0u) return false;
  const auto* words = static_cast<const std::uint32_t*>(code);
  const std::size_t count = size / 4u;
  if (words[0] != 0x07230203u) return false;
  std::unordered_map<std::uint32_t, std::uint32_t> location;      // id -> Location decoration
  std::unordered_set<std::uint32_t> int_types;                     // OpTypeInt and vectors of it
  std::unordered_map<std::uint32_t, std::uint32_t> output_pointee;  // OpTypePointer (Output) id -> pointee
  std::vector<std::pair<std::uint32_t, std::uint32_t>> outputs;    // (pointer type, variable id)
  for (std::size_t i = 5u; i < count;) {
    const std::uint32_t word_count = words[i] >> 16u;
    const std::uint32_t opcode = words[i] & 0xFFFFu;
    if (word_count == 0u || i + word_count > count) return false;
    if (opcode == 71u && word_count >= 4u && words[i + 2u] == 30u) {  // OpDecorate id Location n
      location[words[i + 1u]] = words[i + 3u];
    } else if (opcode == 21u && word_count >= 3u) {  // OpTypeInt
      int_types.insert(words[i + 1u]);
    } else if (opcode == 23u && word_count >= 4u && int_types.count(words[i + 2u]) != 0u) {  // OpTypeVector of int
      int_types.insert(words[i + 1u]);
    } else if (opcode == 32u && word_count >= 4u && words[i + 2u] == 3u) {  // OpTypePointer Output
      output_pointee[words[i + 1u]] = words[i + 3u];
    } else if (opcode == 59u && word_count >= 4u && words[i + 3u] == 3u) {  // OpVariable ... Output
      outputs.emplace_back(words[i + 1u], words[i + 2u]);
    }
    i += word_count;
  }
  for (const auto& [pointer, variable] : outputs) {
    const auto at = location.find(variable);
    if (at == location.end() || at->second != 0u) continue;
    const auto pointee = output_pointee.find(pointer);
    if (pointee != output_pointee.end() && int_types.count(pointee->second) != 0u) return true;
  }
  return false;
}
std::atomic<std::uint32_t> g_state_alpha_test = 0u;   // world pipelines that discard (log)
std::atomic<std::uint64_t> g_alpha_instances = 0u;    // placed instances without the opaque bit (log, summed)
std::atomic<std::uint64_t> g_alpha_fills = 0u;
std::atomic<std::uint64_t> g_see_through_instances = 0u;  // placed see-through instances, out of the shadow rays (log)

[[nodiscard]] bool SeeThrough(std::uint8_t state) {
  return (state & kStateBlend) != 0u || ((state & kStateNoDepthWrite) != 0u && (state & kStateDepthEqual) == 0u);
}

// RT glass (Dec 8 2026): a pipeline that draws the game's glass: see-through, gathers the game's cubemaps itself, no
// cut-out test (hair and leaves have one). Moving (skinned) meshes are left out where instances are placed (eyes,
// hair cards, clothing layers).
// Dec 8 2026 (second pass, the author's goal "all glass"): a cut-out test no longer rules a pipeline out (glass with a cut-out
// mask: its cut-out parts are skipped by the glass pass's camera rays with the leaf test); only moving cut-out draws
// (hair) are left out where instances are placed. The refractive glass (kGlassRefract) is the other kind.
[[nodiscard]] bool GlassCandidateState(std::uint8_t state) {
  return (state & kStateIbl) != 0u && SeeThrough(state) && (state & (kStateBlendOne | kStateBlendAlpha)) != 0u;
}
std::atomic<std::uint32_t> g_glass_pipes_refract{0u};  // world pipelines of the game's refractive glass (log)
std::atomic<std::uint32_t> g_glass_pipes_additive{0u};  // ... with the cubemap array but additive (flares; not glass)
std::atomic<std::uint64_t> g_glass_layer_only{0u};     // glass instances drawn without depth writes (glass-only, 0x08)
std::atomic<std::uint64_t> g_glass_refract_placed{0u}; // refractive glass placed from the last frame's draws
std::atomic<std::uint64_t> g_glass_refract_no_view{0u};  // ... left out: no camera for that frame
std::atomic<std::uint64_t> g_glass_cut_out_placed{0u};   // glass instances with a cut-out test (leaf test in the pass)
// Test builds' dgi-refl-test.txt "glassall=1" (Dec 8 2026): every static see-through object on screen counts as glass
// (to see, with "glassview=1", which see-through surfaces the rule above leaves out).
std::atomic<bool> g_glass_all{false};
// Moving glass (Dec 8 2026; the author: hair showed as glass): 0 none, 1 (default) not on characters (skinned positions or a
// character shader: hair, eyes, clothes), 2 all. Test builds' dgi-refl-test.txt "glassmove=".
std::atomic<int> g_glass_moving_rule{1};
std::atomic<std::uint64_t> g_glass_moving_character{0u};  // moving glass left out as on a character (per fill, summed)
std::atomic<std::uint64_t> g_glass_moving_skin{0u};       // placed moving glass with skinned positions
std::atomic<std::uint64_t> g_glass_moving_camera{0u};     // ... drawn in camera space (no object matrix)
// Refractive glass draws in the fill (per fill, summed; log): seen, with another depth target, without object matrices,
// with this frame's key (drawn before the SSR pass after all), with neither this nor the last frame's key.
std::atomic<std::uint64_t> g_glass_refract_seen{0u}, g_glass_refract_other_depth{0u}, g_glass_refract_no_matrix{0u},
    g_glass_refract_this_frame{0u}, g_glass_refract_other_key{0u}, g_glass_refract_in_main{0u};
// Moving glass meshes by vertex shader (log: which moving meshes carry glass; to tell car windows from hair). Key: vs
// hash; value: [count, cloth, character shader, skinned, SRC_ALPHA, left out by the moving rule].
std::mutex g_glass_moving_mutex;
std::unordered_map<std::uint32_t, std::array<std::uint32_t, 6>> g_glass_moving_meshes;
// Per fill (summed; log): this frame's static-or-moving see-through objects on screen by why they are not glass.
std::atomic<std::uint64_t> g_glass_seen{0u};        // see-through objects placed (main view, not held)
std::atomic<std::uint64_t> g_glass_no_ibl{0u};      // ... their pixel shader has no cubemap array
std::atomic<std::uint64_t> g_glass_cut_out{0u};     // ... it has a cut-out test and moves (hair cards)
std::atomic<std::uint64_t> g_glass_moving{0u};      // glass instances on moving meshes (car windows; placed)
std::atomic<std::uint64_t> g_glass_other_blend{0u}; // ... blending off or another source factor
std::atomic<std::uint64_t> g_glass_alpha_blend{0u}; // glass instances blending with SRC_ALPHA (scaled by opacity)
std::atomic<std::uint32_t> g_glass_pipes{0u};         // world pipelines that are glass candidates (log)
std::atomic<std::uint32_t> g_glass_pipes_premul{0u};  // ... blending with source factor ONE (premultiplied)
std::atomic<std::uint32_t> g_glass_pipes_alpha{0u};   // ... with SRC_ALPHA
std::atomic<std::uint64_t> g_glass_placed{0u};        // glass instances placed (mask 0x08), summed per fill
std::atomic<std::uint64_t> g_glass_entries{0u};       // ... with a positions entry (the glass pass's normal)
std::atomic<std::uint64_t> g_glass_fills{0u};         // fills with glass on
std::atomic<std::uint64_t> g_glass_passes{0u};        // glass passes recorded (sssr_runtime RecordRt)
std::atomic<std::uint64_t> g_glass_composites{0u};    // composites recorded (adapter prepare)
std::atomic<std::uint64_t> g_glass_no_layer{0u};      // ... skipped: no glass layer copy this frame
std::atomic<std::uint64_t> g_glass_no_pass{0u};       // ... skipped: no glass pass since the last composite
std::atomic<std::uint64_t> g_glass_reused{0u};        // ... none this frame: the last glass result added again (Dec 9 2026)
std::array<std::atomic<std::uint64_t>, static_cast<std::size_t>(GlassRecordReason::kCount)> g_glass_records = {};
std::mutex g_glass_jitter_mutex;                     // Dec 12 2026: the jitter written to glass row 262 (log)
std::array<std::atomic<std::uint64_t>, 264> g_scene_depth_counts = {};
std::array<std::atomic<std::uint32_t>, 8> g_glass_pass_sizes = {};  // Dec 12 2026: words 704-711 (last frame's)
std::array<std::atomic<std::uint64_t>, 2> g_glass_small_left = {};  // Dec 12 2026 (item 38): words 712-713, refractive / other
std::atomic<std::uint64_t> g_glass_composite_size{0u};             // the composite's image (width << 32 | height)  // Dec 12 2026: words 440-703 (scene depth check)
std::array<std::atomic<std::uint64_t>, 3> g_glass_raster_counts = {};  // words 437-439: depth glass found / confirmed / no depth
std::array<std::array<float, 4>, 8> g_glass_row_jitter = {};  // ... and the jitter written to glass row 262 (last 8 fills)
std::uint64_t g_glass_row_jitter_count = 0u;
std::atomic<std::uint64_t> g_glass_pixels{0u};        // frame word 338: glass pixels found (summed)
std::atomic<std::uint64_t> g_glass_traced{0u};        // frame word 339: ... with a ray-traced colour
float g_ibl_intensity = 0.f;                           // the game's _fIBLIntensity (S_PASS +3904), 0 = not read
// RT glass fog (Dec 8 2026, second pass; g_sun_mutex): the game's _vFogSetup (S_PASS +1936) and _vFogSubCrop (its
// S_EYE_DATA +1792), as its glass shaders find their place in the froxel fog volume: uv x crop (v flipped), slice =
// log(view depth x setup.x) x setup.y x setup.z. g_fog_read: both read and finite.
std::array<float, 4> g_fog_setup = {};
std::array<float, 4> g_fog_sub_crop = {};
bool g_fog_read = false;
// Dec 8 2026: with the fog read from the bound set (proven only in some fills) the change was fogged in some frames and
// not in others: glass-only flicker 0.08-0.10 % vs 0.02-0.03 % (frozen club front, twice), so it was off. Dec 9: the
// fog view now comes steadily from the game's descriptor writes into DGI's own set (GlassFogForFrame): on again.
std::atomic<bool> g_glass_fog_on{true};        // test builds' "glassfog=0|1"
std::atomic<bool> g_glass_constants_on{true};  // test builds' "glassconst=0|1": the shaders' F0 / roughness (else defaults)
std::atomic<int> g_glass_coarse{0};            // test builds' "glasscoarse=": 0 none (default since Dec 10), 1 capped, 2 full
std::atomic<bool> g_glass_depth_check{false};  // OFF (Dec 12 03:45 test: ~1 % confirmed whatever the sampling: the glass pass runs before the glass is drawn)   // Dec 12 2026: leave out depth-writing glass the depth buffer does not confirm ("glassdepth=0": count only)
std::atomic<int> g_glass_jitter_mode{0};  // 0 until proven (Dec 12)       // Dec 12 2026: glass camera rays take this frame's jitter (1), none (0, "glassjit=0"), negated (2)
std::atomic<bool> g_glass_corner{true};  // the old sampling until the redesign is proven (Dec 12)       // test builds' "glasscorner=1": glass camera rays through the pixel corner (before Dec 12)
std::atomic<bool> g_glass_small{false};        // test builds' "glasssmall=1": keep small glass (shards; Dec 11, the author: magenta specks)
std::atomic<bool> g_glass_virtual{true};       // test builds' "glassvirtual=0|1": glass history follows the reflection (Dec 10)
std::atomic<bool> g_glass_strong{false};       // test builds' "glassstrong=1": strong glass's ray-traced part in full
std::atomic<std::uint64_t> g_glass_fog_instances{0u};   // glass instances that get the fog flag (per fill, summed)
std::atomic<std::uint64_t> g_glass_fog_other_set{0u};   // ... left without: their draw used another set than the pass
std::atomic<std::uint64_t> g_glass_material_instances{0u};  // glass instances with the shader's F0 / roughness
std::atomic<std::uint64_t> g_glass_smooth{0u};  // glass instances with their smooth normals (per fill, summed; log)
std::atomic<std::uint64_t> g_glass_other_set{0u};  // RT review 5: glass entries of draws with another set (no DFG / zone)
// See-through draws on screen without the cubemap array, by pixel shader (log): [count, ONE, SRC_ALPHA, other blend,
// no blend (no depth write), moving].
std::mutex g_glass_no_ibl_mutex;
std::unordered_map<std::uint32_t, std::array<std::uint32_t, 6>> g_glass_no_ibl_shaders;
// The composite's counters (Dec 12 2026: + the glass match check: 8-11 matched / other depth / phantom / missed, from 16 a
// table of 1024 objects x {key, phantom, matched, other depth}).
constexpr std::uint32_t kGlassCountBytes = 64u + 1024u * 16u + 144u * 4u;  // + the depth-ratio histogram (Dec 12 2026)
std::atomic<std::uint64_t> g_glass_identity_view{0u};  // the glass pass's object per pixel (r32ui; the match check)
std::atomic<std::uint64_t> g_glass_marks_view{0u};     // where the game's patched glass shaders drew (r32ui)
std::atomic<std::uint32_t*> g_glass_counts{nullptr};
std::mutex g_glass_facts_mutex;                                 // the match check: glass object key -> what draw it is
std::unordered_map<std::uint32_t, std::string> g_glass_facts;  // the composite's 8 mapped counters (RecordGlassComposite)

struct PipelineInfo {
  std::uint32_t flags = 0u;
  std::uint32_t stride = 0u;           // bytes per vertex in the position buffer
  std::uint32_t position_offset = 0u;  // offset of the position inside one vertex
  std::uint32_t vs_hash = 0u;          // CRC-32 of the vertex shader (RenoDX's dump name)
  std::uint8_t state = 0u;             // StateFlags
  // See-through leaves (Dec 8 2026): the pixel shader's cut-out test as read from its SPIR-V (leaf_bits 0: none, or
  // not understood) and where its UV comes from (the vertex input the vertex shader passes through).
  std::uint32_t leaf_bits = 0u;   // kLeaf* bits below
  float leaf_cut = 0.f;           // the game discards where the channel is below this (constant factors folded in)
  std::uint32_t uv_offset = 0u;   // bytes from a vertex's start to the UV components the test reads
  std::uint32_t uv_stride = 0u;   // the vertex stride of that binding (0: from the vertex buffer bind)
  std::uint32_t uv_binding = 0u;  // its vertex buffer binding
  // Native RT step 2 (Dec 8 2026): the material's base colour texture, read from the pixel shader (albedo_bits 0: not
  // found). Bits 0-7 the texture index's word in S_MATERIAL, bit 24 valid, bit 25 v negated, bits 28-31 the UV format.
  std::uint32_t albedo_bits = 0u;
  std::uint32_t albedo_uv_offset = 0u;
  std::uint32_t albedo_uv_stride = 0u;
  std::uint32_t albedo_uv_binding = 0u;
  std::array<float, 2> albedo_uv_scale = {1.f, 1.f};  // Dec 10 2026: the base colour UV's tiling
  std::array<std::uint32_t, 8> brdf_row = {};  // Dec 10 2026 (RtPocBrdf): roughness / metal reads (ParseBrdfRow)
  // RT glass (Dec 8 2026, second pass): bits 0-7 GlassMaterialIndex, bit 8 the shader reads the fog volume.
  std::uint32_t glass_bits = 0u;
  std::uint32_t ps_hash = 0u;  // CRC-32 of a see-through pixel shader without the cubemap array (RT glass log), else 0
};
constexpr std::uint32_t kAlbedoValid = 1u << 24u;
constexpr std::uint32_t kAlbedoVNegated = 1u << 25u;

// PipelineInfo::leaf_bits (also the shader's table word, detroit_rt_reflect.glsli LeafPasses): bit 0 valid, bits 1-2
// the channel, bit 3 v negated, bits 4-7 the UV format (1 32-bit float, 2 16-bit float, 3 16-bit unorm, 4 16-bit
// snorm), bits 8-15 the texture index's offset in S_MATERIAL (4-byte words).
constexpr std::uint32_t kLeafValid = 1u;
constexpr std::uint32_t kLeafVNegated = 8u;

std::shared_mutex g_pipe_mutex;
std::unordered_map<std::uint64_t, PipelineInfo> g_pipes;
std::atomic<std::uint32_t> g_world_pipelines = 0u;
std::atomic<std::uint32_t> g_cloth_pipelines = 0u;
std::atomic<std::uint32_t> g_unparsed_world = 0u;
std::atomic<std::uint32_t> g_state_unknown = 0u;
std::atomic<std::uint32_t> g_state_blend = 0u;
std::atomic<std::uint32_t> g_state_no_depth_write = 0u;
std::atomic<std::uint32_t> g_state_equal = 0u;
std::atomic<std::uint32_t> g_state_see_through = 0u;

[[nodiscard]] std::string SpirvString(const std::uint32_t* words, std::size_t count) {
  std::string text;
  for (std::size_t i = 0u; i < count; ++i) {
    for (int b = 0; b < 4; ++b) {
      const char c = static_cast<char>((words[i] >> (8 * b)) & 0xFFu);
      if (c == '\0') return text;
      text.push_back(c);
    }
  }
  return text;
}

// RT glass (Dec 8 2026, second pass; per-shader values): what a glass pixel shader compiles in. The game weights its
// cubemap term on glass with (F0 x DFG.x + DFG.y), DFG = its split-sum LUT g_rb2DTextures[5] sampled at (N.V, roughness)
// (decompiled 0xFCAFB548): F0 = the constant vector (or scalar) multiplied by that sample's x; roughness = the constant
// (or max / clamp of constants: max(r, 1/255)) in the second component of its coordinate. Shaders that compute them
// (from textures) leave them unknown: the glass row's defaults are used there. fog: the shader reads the froxel fog
// volume (g_rb3DPassTextures, set 1 b18) and scales its light by the volume's alpha. Dec 5 dump: of 282 cubemap-
// gathering forward shaders with the LUT, F0 read in 221 (0.04 x 95, 0.05 x 76; colours too: the Eden Club tubes'
// refractive glass 0x177AF973 (3.98, 4.61, 4.95)), roughness in 117 (0.35, 0.08, 1/255, 0.1 ...); fog in 175 of 283.
struct GlassShaderInfo {
  bool dfg = false;                 // samples the DFG LUT
  bool f0_known = false;
  std::array<float, 3> f0 = {};
  float roughness = -1.f;           // < 0: unknown
  bool fog = false;                 // reads the fog volume
};
[[nodiscard]] GlassShaderInfo ParseGlassShader(const void* code, std::size_t size) {
  GlassShaderInfo out;
  if (code == nullptr || size < 20u || (size % 4u) != 0u) return out;
  const auto* words = static_cast<const std::uint32_t*>(code);
  const std::size_t count = size / 4u;
  if (words[0] != 0x07230203u) return out;
  std::unordered_set<std::uint32_t> float_types, int_types;
  std::unordered_map<std::uint32_t, float> float_const;
  std::unordered_map<std::uint32_t, std::uint32_t> int_const;
  std::unordered_map<std::uint32_t, std::vector<std::uint32_t>> composite_const, construct;
  std::unordered_map<std::uint32_t, std::pair<std::uint32_t, std::vector<std::uint32_t>>> ext;
  std::unordered_set<std::uint32_t> dfg_chain, dfg_image, dfg_x;
  std::uint32_t textures_2d = 0u, fog_textures = 0u, dfg_sample = 0u;
  const auto constant = [&](std::uint32_t id, float* v) {
    const auto at = float_const.find(id);
    if (at == float_const.end()) return false;
    *v = at->second;
    return true;
  };
  const auto vector3 = [&](std::uint32_t id, std::array<float, 3>* v) {
    float x = 0.f;
    if (constant(id, &x)) {
      *v = {x, x, x};
      return true;
    }
    const auto at = composite_const.find(id);
    if (at == composite_const.end() || at->second.size() < 3u) return false;
    return constant(at->second[0], &(*v)[0]) && constant(at->second[1], &(*v)[1]) && constant(at->second[2], &(*v)[2]);
  };
  for (std::size_t i = 5u; i < count;) {
    const std::uint32_t word_count = words[i] >> 16u;
    const std::uint32_t opcode = words[i] & 0xFFFFu;
    if (word_count == 0u || i + word_count > count) return GlassShaderInfo{};
    const std::uint32_t* a = words + i;
    if (opcode == 5u && word_count >= 3u) {  // OpName
      const std::string name = SpirvString(a + 2u, word_count - 2u);
      if (name == "g_rb2DTextures") textures_2d = a[1];
      if (name == "g_rb3DPassTextures") fog_textures = a[1];
    } else if (opcode == 21u && word_count >= 3u) {  // OpTypeInt
      int_types.insert(a[1]);
    } else if (opcode == 22u && word_count >= 3u && a[2] == 32u) {  // OpTypeFloat 32
      float_types.insert(a[1]);
    } else if (opcode == 43u && word_count >= 4u) {  // OpConstant
      if (float_types.count(a[1]) != 0u) {
        float v = 0.f;
        std::memcpy(&v, &a[3], 4u);
        float_const[a[2]] = v;
      } else if (int_types.count(a[1]) != 0u) {
        int_const[a[2]] = a[3];
      }
    } else if (opcode == 44u && word_count >= 3u) {  // OpConstantComposite
      composite_const[a[2]].assign(a + 3, a + word_count);
    } else if ((opcode == 65u || opcode == 66u) && word_count >= 5u) {  // Op(InBounds)AccessChain
      if (textures_2d != 0u && a[3] == textures_2d) {
        for (std::uint32_t k = 4u; k < word_count; ++k) {
          const auto index = int_const.find(a[k]);
          if (index != int_const.end() && index->second == 5u) dfg_chain.insert(a[2]);
        }
      }
      if (fog_textures != 0u && a[3] == fog_textures) out.fog = true;
    } else if (opcode == 61u && word_count >= 4u) {  // OpLoad
      if (dfg_chain.count(a[3]) != 0u) dfg_image.insert(a[2]);
    } else if (opcode == 86u && word_count >= 5u) {  // OpSampledImage
      if (dfg_image.count(a[3]) != 0u) dfg_image.insert(a[2]);
    } else if ((opcode == 87u || opcode == 88u) && word_count >= 5u) {  // OpImageSample(Implicit|Explicit)Lod
      if (dfg_sample == 0u && dfg_image.count(a[3]) != 0u) {
        dfg_sample = a[2];
        out.dfg = true;
        const auto coordinate = construct.find(a[4]);
        if (coordinate != construct.end() && coordinate->second.size() >= 2u) {
          const std::uint32_t r = coordinate->second[1];
          float v = 0.f, lo = 0.f, hi = 0.f;
          if (constant(r, &v)) {
            out.roughness = v;
          } else if (const auto op = ext.find(r); op != ext.end()) {
            const auto& [instruction, operands] = op->second;
            // GLSL.std.450: FMax 40, NMax 80, FClamp 43, NClamp 81.
            if ((instruction == 40u || instruction == 80u) && operands.size() >= 2u && constant(operands[0], &v)
                && constant(operands[1], &lo)) {
              out.roughness = std::max(v, lo);
            } else if ((instruction == 43u || instruction == 81u) && operands.size() >= 3u
                       && constant(operands[0], &v) && constant(operands[1], &lo) && constant(operands[2], &hi)) {
              out.roughness = std::min(std::max(v, lo), hi);
            }
          }
        }
      }
    } else if (opcode == 80u && word_count >= 3u) {  // OpCompositeConstruct
      construct[a[2]].assign(a + 3, a + word_count);
    } else if (opcode == 81u && word_count >= 5u) {  // OpCompositeExtract
      if (dfg_sample != 0u && a[3] == dfg_sample && a[4] == 0u) dfg_x.insert(a[2]);
    } else if (opcode == 12u && word_count >= 5u) {  // OpExtInst
      ext[a[2]] = {a[4], std::vector<std::uint32_t>(a + 5, a + word_count)};
    } else if (opcode == 142u && word_count >= 5u && !out.f0_known) {  // OpVectorTimesScalar
      if (dfg_x.count(a[4]) != 0u) out.f0_known = vector3(a[3], &out.f0);
    } else if (opcode == 133u && word_count >= 5u && !out.f0_known) {  // OpFMul
      if (dfg_x.count(a[3]) != 0u) out.f0_known = vector3(a[4], &out.f0);
      else if (dfg_x.count(a[4]) != 0u) out.f0_known = vector3(a[3], &out.f0);
    }
    i += word_count;
  }
  if (out.f0_known) {
    for (const float v : out.f0) {
      if (!std::isfinite(v) || v < 0.f || v > 16.f) out.f0_known = false;
    }
  }
  if (!std::isfinite(out.roughness) || out.roughness > 1.f) out.roughness = -1.f;
  return out;
}

// RT glass smooth normals (Dec 9 2026): does this vertex shader read the game's normals stream (g_rbNormals_Buffer)
// with the 10-bit decode (int constant 1023 and float 1/511)? See kNormalsStream.
[[nodiscard]] bool SpirvReadsNormalsStream(const void* code, std::size_t size) {
  if (code == nullptr || size < 20u || (size % 4u) != 0u) return false;
  const auto* words = static_cast<const std::uint32_t*>(code);
  const std::size_t count = size / 4u;
  if (words[0] != 0x07230203u) return false;
  if (std::string_view(static_cast<const char*>(code), size).find("g_rbNormals_Buffer") == std::string_view::npos) {
    return false;
  }
  std::unordered_set<std::uint32_t> int_types, float_types;
  bool mask = false, scale = false;
  for (std::size_t i = 5u; i < count;) {
    const std::uint32_t word_count = words[i] >> 16u;
    const std::uint32_t opcode = words[i] & 0xFFFFu;
    if (word_count == 0u || i + word_count > count) return false;
    if (opcode == 21u && word_count >= 3u) int_types.insert(words[i + 1u]);
    if (opcode == 22u && word_count >= 3u) float_types.insert(words[i + 1u]);
    if (opcode == 43u && word_count >= 4u) {
      if (int_types.count(words[i + 1u]) != 0u && words[i + 3u] == 1023u) mask = true;
      if (float_types.count(words[i + 1u]) != 0u) {
        float v = 0.f;
        std::memcpy(&v, &words[i + 3u], 4u);
        if (std::abs(v - 1.f / 511.f) < 1.0e-7f) scale = true;
      }
    }
    i += word_count;
  }
  return mask && scale;
}

// The glass shaders' (F0 rgb, roughness) seen so far (-1: unknown), in the scene buffer after the glass rows (rt_poc
// FillScene; detroit_rt_glass GlassMaterial); a glass instance's table entry word 6 bits 16-23 hold its index + 1.
constexpr std::uint32_t kGlassMaterialCapacity = 252u;  // 260: the raster's x / y terms (Dec 12 2026)  // 255 until Dec 12 2026: rows 261 / 262 hold the frame's raster depth terms / jitter
// Glass rows after the GI header: 5 the glass row, 6 the fog setup, 7 the fog crop + switches, then the materials
// (from row 8), then the raster's x / y terms, depth terms and jitter (3 rows); rows 263-267 are header rows; the
// per-instance rows start at row kFirstInstanceRow (the shaders' kRtFirstInstanceRow, detroit_rt_common.glsli).
// Dec 13 2026 (RT code skim, bug 1): this was 128 + capacity x 16, so when the capacity went 255 -> 252 on Dec 12 the
// per-instance rows moved to row 265 while the shaders read them at 268: every instance read instance i+3's rows,
// and instances 0-2's glass normals overwrote header rows 265-267 (the switch row 266: item 23's mirror bit). The
// block now ends at a fixed row, whatever the material capacity.
constexpr std::uint32_t kFirstInstanceRow = 268u;
static_assert(8u + kGlassMaterialCapacity + 3u <= 263u, "glass materials + raster rows run into header row 263");
constexpr std::uint32_t kGlassRowsBytes = (kFirstInstanceRow - 5u) * 16u;
std::mutex g_glass_material_mutex;
std::vector<std::array<float, 4>> g_glass_materials;
std::atomic<std::uint32_t> g_glass_shaders_f0{0u};     // glass pipelines whose F0 was read from the shader (log)
std::atomic<std::uint32_t> g_glass_shaders_rough{0u};  // ... roughness (log)
std::atomic<std::uint32_t> g_glass_shaders_fog{0u};    // ... that read the fog volume (log)
std::atomic<std::uint32_t> g_glass_shaders_full{0u};   // glass pipelines whose material table was full (log)
// Index + 1 of a glass shader's values in g_glass_materials (0: nothing known, or the table is full).
[[nodiscard]] std::uint32_t GlassMaterialIndex(const GlassShaderInfo& g) {
  if (!g.f0_known && !(g.roughness >= 0.f)) return 0u;
  const std::array<float, 4> value = {g.f0_known ? g.f0[0] : -1.f, g.f0_known ? g.f0[1] : -1.f,
                                      g.f0_known ? g.f0[2] : -1.f, g.roughness >= 0.f ? g.roughness : -1.f};
  const std::lock_guard lock(g_glass_material_mutex);
  for (std::size_t i = 0u; i < g_glass_materials.size(); ++i) {
    if (g_glass_materials[i] == value) return static_cast<std::uint32_t>(i + 1u);
  }
  if (g_glass_materials.size() >= kGlassMaterialCapacity) {
    g_glass_shaders_full.fetch_add(1u, std::memory_order_relaxed);
    return 0u;
  }
  g_glass_materials.push_back(value);
  return static_cast<std::uint32_t>(g_glass_materials.size());
}

// Finds the vertex stride and the position's offset of g_rbVertices (set 1, binding 39).
[[nodiscard]] PipelineInfo ParseVertexShader(const void* code, std::size_t size) {
  PipelineInfo info;
  if (code == nullptr || size < 20u || (size % 4u) != 0u) return info;
  const auto* words = static_cast<const std::uint32_t*>(code);
  const std::size_t count = size / 4u;
  if (words[0] != 0x07230203u) return info;
  std::unordered_map<std::uint32_t, std::string> names;
  std::unordered_map<std::uint32_t, std::uint32_t> array_strides;
  std::unordered_map<std::uint64_t, std::uint32_t> member_offsets;
  std::unordered_map<std::uint32_t, std::vector<std::uint32_t>> structs;
  std::unordered_map<std::uint32_t, std::uint32_t> runtime_arrays;
  for (std::size_t i = 5u; i < count;) {
    const std::uint32_t op = words[i] & 0xFFFFu;
    const std::uint32_t length = words[i] >> 16u;
    if (length == 0u || i + length > count) break;
    const std::uint32_t* args = words + i + 1u;
    const std::size_t argc = length - 1u;
    switch (op) {
      case 5u:  // OpName
        if (argc >= 2u) names[args[0]] = SpirvString(args + 1, argc - 1u);
        break;
      case 71u:  // OpDecorate
        if (argc >= 3u && args[1] == 6u) array_strides[args[0]] = args[2];  // ArrayStride
        break;
      case 72u:  // OpMemberDecorate
        if (argc >= 4u && args[2] == 35u) {  // Offset
          member_offsets[(static_cast<std::uint64_t>(args[0]) << 32u) | args[1]] = args[3];
        }
        break;
      case 29u:  // OpTypeRuntimeArray
        if (argc >= 2u) runtime_arrays[args[0]] = args[1];
        break;
      case 30u:  // OpTypeStruct
        if (argc >= 1u) structs[args[0]] = std::vector<std::uint32_t>(args + 1, args + argc);
        break;
      default:
        break;
    }
    i += length;
  }
  for (const auto& [id, name] : names) {
    if (name.find("g_rbMatrices") != std::string::npos) info.flags |= kMatrices;
  }
  for (const auto& [id, name] : names) {
    if (name != "g_rbVertices_Layout") continue;
    info.flags |= kWorld;
    const auto layout = structs.find(id);
    if (layout == structs.end() || layout->second.empty()) break;
    const std::uint32_t array = layout->second[0];
    const auto element = runtime_arrays.find(array);
    const auto stride = array_strides.find(array);
    if (element == runtime_arrays.end() || stride == array_strides.end()) break;
    info.stride = stride->second;
    const auto element_name = names.find(element->second);
    if (element_name != names.end() && element_name->second.find("CLOTH") != std::string::npos) info.flags |= kCloth;
    if (structs.count(element->second) != 0u) {
      const auto offset = member_offsets.find(static_cast<std::uint64_t>(element->second) << 32u);
      if (offset != member_offsets.end()) info.position_offset = offset->second;
    }
    break;
  }
  return info;
}

// ---- See-through leaves (Dec 8 2026): the game's cut-out test, read from SPIR-V ----------------------------
// The game's alpha-tested pixel shaders (355 in the Dec 5 dump) mostly do
//   if (texture(g_rb2DTextures[g_rbMaterials_Buffer[material].g_rbMaterials[0].sN], interp_uv0).w < 0.5) discard;
// with N 0-3, the channel .w / .x / .y, sometimes times a constant, the UV sometimes .zw or * vec2(1, -1), thresholds
// 0.08-0.9. ParseLeafTest finds that chain from a discard back to the texture read; anything else is not understood
// (the object stays opaque to the reflection rays, as before).
struct SpirvIndex {
  const std::uint32_t* words = nullptr;
  std::size_t count = 0u;
  std::unordered_map<std::uint32_t, std::size_t> defs;  // result id -> instruction start (the ops below only)
  std::unordered_map<std::uint32_t, std::string> names;
  std::unordered_map<std::uint32_t, std::uint32_t> locations;
  std::unordered_map<std::uint64_t, std::uint32_t> member_offsets;
  std::vector<std::uint32_t> kill_labels;  // the blocks that discard
  std::vector<std::size_t> branches;       // OpBranchConditional
  std::vector<std::size_t> stores;         // OpStore

  [[nodiscard]] std::uint32_t Op(std::size_t at) const { return words[at] & 0xFFFFu; }
  [[nodiscard]] std::uint32_t Length(std::size_t at) const { return words[at] >> 16u; }
  [[nodiscard]] std::uint32_t Arg(std::size_t at, std::uint32_t k) const {
    return k + 1u < Length(at) ? words[at + 1u + k] : 0u;
  }
  [[nodiscard]] std::size_t Def(std::uint32_t id) const {
    const auto found = defs.find(id);
    return found != defs.end() ? found->second : SIZE_MAX;
  }
  [[nodiscard]] std::uint32_t DefOp(std::uint32_t id) const {
    const std::size_t at = Def(id);
    return at != SIZE_MAX ? Op(at) : 0u;
  }
  // A 32-bit float constant's value.
  [[nodiscard]] bool FloatConstant(std::uint32_t id, float* value) const {
    const std::size_t at = Def(id);
    if (at == SIZE_MAX || Op(at) != 43u || Length(at) != 4u) return false;
    const std::size_t type = Def(Arg(at, 0u));
    if (type == SIZE_MAX || Op(type) != 22u || Arg(type, 1u) != 32u) return false;
    const std::uint32_t bits = Arg(at, 2u);
    std::memcpy(value, &bits, 4u);
    return std::isfinite(*value);
  }
  [[nodiscard]] bool IntConstant(std::uint32_t id, std::uint32_t* value) const {
    const std::size_t at = Def(id);
    if (at == SIZE_MAX || Op(at) != 43u || Length(at) != 4u) return false;
    const std::size_t type = Def(Arg(at, 0u));
    if (type == SIZE_MAX || Op(type) != 21u) return false;
    *value = Arg(at, 2u);
    return true;
  }
  // Components of a vector type (1 for scalars, 0 unknown).
  [[nodiscard]] std::uint32_t Components(std::uint32_t type_id) const {
    const std::size_t at = Def(type_id);
    if (at == SIZE_MAX) return 0u;
    if (Op(at) == 23u) return Arg(at, 2u);
    return (Op(at) == 22u || Op(at) == 21u) ? 1u : 0u;
  }
  // An OpVariable's storage class (UINT32_MAX: not a variable).
  [[nodiscard]] std::uint32_t Storage(std::uint32_t id) const {
    const std::size_t at = Def(id);
    return at != SIZE_MAX && Op(at) == 59u ? Arg(at, 2u) : UINT32_MAX;
  }
  [[nodiscard]] bool Named(std::uint32_t id, std::string_view name) const {
    const auto found = names.find(id);
    return found != names.end() && found->second == name;
  }
};

[[nodiscard]] bool IndexSpirv(const void* code, std::size_t size, SpirvIndex* m) {
  if (code == nullptr || size < 20u || (size % 4u) != 0u) return false;
  m->words = static_cast<const std::uint32_t*>(code);
  m->count = size / 4u;
  if (m->words[0] != 0x07230203u) return false;
  std::uint32_t label = 0u;
  for (std::size_t i = 5u; i < m->count;) {
    const std::uint32_t op = m->words[i] & 0xFFFFu;
    const std::uint32_t length = m->words[i] >> 16u;
    if (length == 0u || i + length > m->count) return false;
    const std::uint32_t* args = m->words + i + 1u;
    const std::size_t argc = length - 1u;
    switch (op) {
      case 5u:  // OpName
        if (argc >= 2u) m->names[args[0]] = SpirvString(args + 1, argc - 1u);
        break;
      case 71u:  // OpDecorate ... Location
        if (argc >= 3u && args[1] == 30u) m->locations[args[0]] = args[2];
        break;
      case 72u:  // OpMemberDecorate ... Offset
        if (argc >= 4u && args[2] == 35u) m->member_offsets[(static_cast<std::uint64_t>(args[0]) << 32u) | args[1]] = args[3];
        break;
      case 21u:   // OpTypeInt
      case 22u:   // OpTypeFloat
      case 23u:   // OpTypeVector
      case 30u:   // OpTypeStruct
      case 32u:   // OpTypePointer
        if (argc >= 1u) m->defs[args[0]] = i;
        break;
      case 248u:  // OpLabel
        if (argc >= 1u) label = args[0];
        break;
      case 252u:   // OpKill
      case 4416u:  // OpTerminateInvocation
      case 5380u:  // OpDemoteToHelperInvocation
        if (label != 0u) m->kill_labels.push_back(label);
        break;
      case 250u:  // OpBranchConditional
        m->branches.push_back(i);
        break;
      case 62u:  // OpStore
        m->stores.push_back(i);
        break;
      case 43u:   // OpConstant
      case 44u:   // OpConstantComposite
      case 59u:   // OpVariable
      case 61u:   // OpLoad
      case 65u:   // OpAccessChain
      case 66u:   // OpInBoundsAccessChain
      case 79u:   // OpVectorShuffle
      case 81u:   // OpCompositeExtract
      case 83u:   // OpCopyObject
      case 12u:   // OpExtInst (native RT step 2: the albedo's sources)
      case 80u:   // OpCompositeConstruct
      case 129u:  // OpFAdd
      case 131u:  // OpFSub
      case 136u:  // OpFDiv
      case 169u:  // OpSelect
      case 245u:  // OpPhi
      case 87u:   // OpImageSampleImplicitLod
      case 88u:   // OpImageSampleExplicitLod
      case 124u:  // OpBitcast
      case 133u:  // OpFMul
      case 142u:  // OpVectorTimesScalar
      case 184u: case 185u: case 186u: case 187u:  // OpF{Ord,Unord}{LessThan,GreaterThan}
      case 188u: case 189u: case 190u: case 191u:  // ... Equal
        if (argc >= 2u) m->defs[args[1]] = i;
        break;
      default:
        break;
    }
    i += length;
  }
  return true;
}

struct LeafTest {
  bool ok = false;
  std::uint32_t location = 0u;   // the pixel shader's UV input location
  std::uint32_t component = 0u;  // first UV component read (0, or 2 for .zw)
  bool v_negated = false;        // uv * vec2(1, -1)
  std::uint32_t channel = 3u;
  float cut = 0.5f;
  std::uint32_t member_offset = 0u;  // the texture index's byte offset in S_MATERIAL
  // Dec 10 2026 (UV tiling): uv x (scale_u, scale_v) by constants (base colour reads only; the leaf test keeps 1, 1).
  float scale_u = 1.f;
  float scale_v = 1.f;
};

// Pass-throughs that do not change a value.
[[nodiscard]] std::uint32_t SkipCopies(const SpirvIndex& m, std::uint32_t id) {
  for (int guard = 0; guard < 8; ++guard) {
    const std::size_t at = m.Def(id);
    if (at == SIZE_MAX || (m.Op(at) != 83u && m.Op(at) != 124u)) return id;
    id = m.Arg(at, 2u);
  }
  return id;
}

std::atomic<std::uint32_t> g_material_layer_rejects{0u};  // texture indices from g_rbMaterials[k], k != 0 (log)
constexpr std::uint32_t kAlbedoWordUnknown = 0xFFFFFFFFu;  // material reuse check (Dec 10 2026)
constexpr std::uint32_t kAlbedoWordMixed = 0xFFFFFFFEu;
// The texture index: g_rbMaterials_Buffer[material].g_rbMaterials[0].sN -> sN's byte offset in S_MATERIAL.
[[nodiscard]] bool LeafTextureIndex(const SpirvIndex& m, std::uint32_t id, std::uint32_t* member_offset) {
  id = SkipCopies(m, id);
  const std::size_t at = m.Def(id);
  if (at == SIZE_MAX) return false;
  std::uint32_t struct_id = 0u;
  std::uint32_t member = 0u;
  std::size_t chain = SIZE_MAX;
  if (m.Op(at) == 81u && m.Length(at) == 5u) {  // OpCompositeExtract(OpLoad(chain to S_MATERIAL), member)
    const std::size_t load = m.Def(m.Arg(at, 2u));
    if (load == SIZE_MAX || m.Op(load) != 61u) return false;
    struct_id = m.Arg(load, 0u);
    member = m.Arg(at, 3u);
    chain = m.Def(m.Arg(load, 2u));
    if (chain == SIZE_MAX || (m.Op(chain) != 65u && m.Op(chain) != 66u) || m.Length(chain) != 7u) return false;
  } else if (m.Op(at) == 61u) {  // OpLoad(chain to the member)
    chain = m.Def(m.Arg(at, 2u));
    if (chain == SIZE_MAX || (m.Op(chain) != 65u && m.Op(chain) != 66u) || m.Length(chain) != 8u) return false;
    if (!m.IntConstant(m.Arg(chain, 6u), &member)) return false;
    for (const auto& [name_id, name] : m.names) {
      if (name == "S_MATERIAL" && m.DefOp(name_id) == 30u) struct_id = name_id;
    }
  } else {
    return false;
  }
  if (!m.Named(m.Arg(chain, 2u), "g_rbMaterials_Buffer") || struct_id == 0u) return false;
  // Dec 10 2026: the chain's array index (g_rbMaterials[k]) must be the constant 0; another layer's member would read
  // the right member of the wrong material (the word below counts from the first one).
  std::uint32_t layer = 1u;
  if (!m.IntConstant(m.Arg(chain, 5u), &layer) || layer != 0u) {
    g_material_layer_rejects.fetch_add(1u, std::memory_order_relaxed);
    return false;
  }
  const auto offset = m.member_offsets.find((static_cast<std::uint64_t>(struct_id) << 32u) | member);
  if (offset == m.member_offsets.end() || (offset->second % 4u) != 0u || offset->second / 4u > 255u) return false;
  *member_offset = offset->second;
  return true;
}

// The UV: an input (location, first component), optionally .zw and / or * vec2(1, -1).
[[nodiscard]] bool LeafUv(const SpirvIndex& m, std::uint32_t id, LeafTest* t, bool allow_scale = false) {
  for (int guard = 0; guard < 6; ++guard) {
    id = SkipCopies(m, id);
    const std::size_t at = m.Def(id);
    if (at == SIZE_MAX) return false;
    switch (m.Op(at)) {
      case 61u: {  // OpLoad of an Input variable
        const std::uint32_t var = m.Arg(at, 2u);
        if (m.Storage(var) != 1u) return false;
        const auto location = m.locations.find(var);
        if (location == m.locations.end()) return false;
        t->location = location->second;
        return true;
      }
      case 79u: {  // OpVectorShuffle(v, v, a, a + 1)
        if (m.Length(at) != 7u) return false;
        const std::uint32_t v1 = m.Arg(at, 2u);
        const std::uint32_t a = m.Arg(at, 4u);
        const std::uint32_t b = m.Arg(at, 5u);
        const std::size_t v1_def = m.Def(v1);
        if (v1_def == SIZE_MAX || m.Op(v1_def) != 61u) return false;
        const std::uint32_t size1 = m.Components(m.Arg(v1_def, 0u));
        if (size1 == 0u || b != a + 1u || b >= size1 || t->component != 0u) return false;
        t->component = a;
        id = v1;
        break;
      }
      case 133u: {  // OpFMul(uv, vec2(1, +-1))
        std::uint32_t other = m.Arg(at, 3u);
        std::uint32_t value = m.Arg(at, 2u);
        if (m.DefOp(value) == 44u) std::swap(value, other);
        const std::size_t constant = m.Def(other);
        if (constant == SIZE_MAX || m.Op(constant) != 44u || m.Length(constant) != 5u) return false;
        float x = 0.f, y = 0.f;
        if (!m.FloatConstant(m.Arg(constant, 2u), &x) || !m.FloatConstant(m.Arg(constant, 3u), &y)) return false;
        if (x == 1.f && (y == 1.f || y == -1.f)) {
          if (y < 0.f) t->v_negated = !t->v_negated;
        } else {
          // Dec 10 2026: a tiling scale (~4,680 of the game's roughness reads; base colours too), kept as a factor.
          if (!allow_scale || x == 0.f || y == 0.f || std::abs(x) > 1024.f || std::abs(y) > 1024.f) return false;
          t->scale_u *= x;
          t->scale_v *= y;
        }
        id = value;
        break;
      }
      case 142u: {  // OpVectorTimesScalar(uv, s) (Dec 10 2026, tiling by one constant)
        float k = 0.f;
        if (!allow_scale || !m.FloatConstant(m.Arg(at, 3u), &k) || k == 0.f || std::abs(k) > 1024.f) return false;
        t->scale_u *= k;
        t->scale_v *= k;
        id = m.Arg(at, 2u);
        break;
      }
      default:
        return false;
    }
  }
  return false;
}

// One discard's condition: "channel of one texture read (times constants) below a constant".
[[nodiscard]] bool LeafCondition(const SpirvIndex& m, std::size_t compare, bool discard_when_true, LeafTest* t) {
  const std::uint32_t op = m.Op(compare);
  const bool less = op >= 184u && op <= 189u && op != 186u && op != 187u;  // 184, 185, 188, 189: a < b
  const bool greater = op == 186u || op == 187u || op == 190u || op == 191u;  // a > b
  if (!less && !greater) return false;
  const std::uint32_t a = m.Arg(compare, 2u);
  const std::uint32_t b = m.Arg(compare, 3u);
  // Discarded where x is below c: true branch of x < c or c > x; false branch of x > c / x >= c or c < x.
  const bool x_first = discard_when_true ? less : greater;
  std::uint32_t x = x_first ? a : b;
  float cut = 0.f;
  if (!m.FloatConstant(x_first ? b : a, &cut)) return false;
  for (int guard = 0; guard < 6; ++guard) {
    x = SkipCopies(m, x);
    const std::size_t at = m.Def(x);
    if (at == SIZE_MAX) return false;
    if (m.Op(at) == 133u) {  // times a constant: fold it into the threshold
      float k = 0.f;
      std::uint32_t value = m.Arg(at, 2u);
      if (!m.FloatConstant(m.Arg(at, 3u), &k)) {
        if (!m.FloatConstant(value, &k)) return false;
        value = m.Arg(at, 3u);
      }
      if (!(k > 1.0e-6f)) return false;
      cut /= k;
      x = value;
      continue;
    }
    if (m.Op(at) != 81u || m.Length(at) != 5u) return false;  // OpCompositeExtract(sample, channel)
    const std::uint32_t channel = m.Arg(at, 3u);
    const std::size_t sample = m.Def(m.Arg(at, 2u));
    if (channel > 3u || sample == SIZE_MAX || (m.Op(sample) != 87u && m.Op(sample) != 88u)) return false;
    // The image: OpLoad(OpAccessChain(g_rb2DTextures, index)).
    const std::size_t image = m.Def(m.Arg(sample, 2u));
    if (image == SIZE_MAX || m.Op(image) != 61u) return false;
    const std::size_t chain = m.Def(m.Arg(image, 2u));
    if (chain == SIZE_MAX || (m.Op(chain) != 65u && m.Op(chain) != 66u) || m.Length(chain) != 5u) return false;
    if (!m.Named(m.Arg(chain, 2u), "g_rb2DTextures")) return false;
    LeafTest found;
    found.channel = channel;
    found.cut = cut;
    if (!LeafTextureIndex(m, m.Arg(chain, 3u), &found.member_offset)) return false;
    if (!LeafUv(m, m.Arg(sample, 3u), &found)) return false;
    if (!(found.cut > 0.f && found.cut <= 1.f)) return false;
    found.ok = true;
    *t = found;
    return true;
  }
  return false;
}

// The first discard that is a texture cut-out (others, such as the LOD fades' dither, are ignored).
[[nodiscard]] LeafTest ParseLeafTest(const void* code, std::size_t size) {
  LeafTest t;
  SpirvIndex m;
  if (!IndexSpirv(code, size, &m)) return t;
  for (const std::uint32_t label : m.kill_labels) {
    for (const std::size_t branch : m.branches) {
      const std::uint32_t when_true = m.Arg(branch, 1u);
      const std::uint32_t when_false = m.Arg(branch, 2u);
      if (when_true != label && when_false != label) continue;
      const std::size_t compare = m.Def(SkipCopies(m, m.Arg(branch, 0u)));
      if (compare == SIZE_MAX) continue;
      if (LeafCondition(m, compare, when_true == label, &t)) return t;
    }
  }
  return t;
}

// The vertex shader's input that feeds its output at `location` unchanged (UINT32_MAX: none, or changed).
[[nodiscard]] std::uint32_t PassThroughInput(const void* code, std::size_t size, std::uint32_t location) {
  SpirvIndex m;
  if (!IndexSpirv(code, size, &m)) return UINT32_MAX;
  std::uint32_t found = UINT32_MAX;
  for (const std::size_t store : m.stores) {
    const std::uint32_t target = m.Arg(store, 0u);
    if (m.Storage(target) != 3u) continue;  // Output
    const auto out_location = m.locations.find(target);
    if (out_location == m.locations.end() || out_location->second != location) continue;
    std::uint32_t value = SkipCopies(m, m.Arg(store, 1u));
    std::size_t at = m.Def(value);
    if (at != SIZE_MAX && m.Op(at) == 79u && m.Length(at) >= 5u) {  // an identity shuffle (.xy, .xyzw)
      bool identity = true;
      for (std::uint32_t k = 4u; k + 1u < m.Length(at); ++k) identity = identity && m.Arg(at, k) == k - 4u;
      if (!identity) return UINT32_MAX;
      at = m.Def(m.Arg(at, 2u));
    }
    if (at == SIZE_MAX || m.Op(at) != 61u || m.Storage(m.Arg(at, 2u)) != 1u) return UINT32_MAX;
    const auto in_location = m.locations.find(m.Arg(at, 2u));
    if (in_location == m.locations.end()) return UINT32_MAX;
    if (found != UINT32_MAX && found != in_location->second) return UINT32_MAX;  // stored twice, differently
    found = in_location->second;
  }
  return found;
}

// The UV format code (kLeaf bits 4-7) and bytes per component of a vertex input format (0: not readable).
[[nodiscard]] std::pair<std::uint32_t, std::uint32_t> LeafUvFormat(reshade::api::format value,
                                                                   std::uint32_t* components) {
  using reshade::api::format;
  switch (value) {
    case format::r32g32_float: *components = 2u; return {1u, 4u};
    case format::r32g32b32_float: *components = 3u; return {1u, 4u};
    case format::r32g32b32a32_float: *components = 4u; return {1u, 4u};
    case format::r16g16_float: *components = 2u; return {2u, 2u};
    case format::r16g16b16a16_float: *components = 4u; return {2u, 2u};
    case format::r16g16_unorm: *components = 2u; return {3u, 2u};
    case format::r16g16b16a16_unorm: *components = 4u; return {3u, 2u};
    case format::r16g16_snorm: *components = 2u; return {4u, 2u};
    case format::r16g16b16a16_snorm: *components = 4u; return {4u, 2u};
    default: *components = 0u; return {0u, 0u};
  }
}

// Pipelines with a discard and the outcome of reading their cut-out test (the "leaves:" log line).
std::atomic<std::uint32_t> g_leaf_pipes_alpha{0u};
std::atomic<std::uint32_t> g_leaf_pipes_ok{0u};
std::atomic<std::uint32_t> g_leaf_pipes_no_test{0u};      // the pixel shader's discard is not a texture cut-out
std::atomic<std::uint32_t> g_leaf_pipes_no_pass{0u};      // the vertex shader changes the UV
std::atomic<std::uint32_t> g_leaf_pipes_no_element{0u};   // no vertex input / an unreadable format
// Draws of such pipelines (Dec 8 2026 second build): with leaf data, or why not.
std::atomic<std::uint64_t> g_leaf_rec_ok{0u};
std::atomic<std::uint64_t> g_leaf_rec_no_set{0u};     // set 1 not one of the game's bindless layouts
std::atomic<std::uint64_t> g_leaf_rec_no_vb{0u};      // no vertex buffer bound at the UV's binding
std::atomic<std::uint64_t> g_leaf_rec_no_stride{0u};  // no stride (neither the pipeline's nor the bind's)

// Fills info's leaf fields from the pixel shader's test and the pipeline's vertex input.
void ApplyLeafTest(PipelineInfo* info, const LeafTest& test, const void* vs_code, std::size_t vs_size,
                   const reshade::api::input_element* elements, std::uint32_t element_count) {
  g_leaf_pipes_alpha.fetch_add(1u, std::memory_order_relaxed);
  if (!test.ok) {
    g_leaf_pipes_no_test.fetch_add(1u, std::memory_order_relaxed);
    return;
  }
  const std::uint32_t input = PassThroughInput(vs_code, vs_size, test.location);
  if (input == UINT32_MAX) {
    g_leaf_pipes_no_pass.fetch_add(1u, std::memory_order_relaxed);
    return;
  }
  for (std::uint32_t i = 0u; i < element_count && elements != nullptr; ++i) {
    const auto& e = elements[i];
    if (e.location != input) continue;
    std::uint32_t components = 0u;
    const auto [code, bytes] = LeafUvFormat(e.format, &components);
    if (code == 0u || test.component + 2u > components) break;
    info->uv_offset = e.offset + test.component * bytes;
    info->uv_stride = e.stride;
    info->uv_binding = e.buffer_binding;
    info->leaf_cut = test.cut;
    info->leaf_bits = kLeafValid | (test.channel << 1u) | (test.v_negated ? kLeafVNegated : 0u) | (code << 4u)
                      | ((test.member_offset / 4u) << 8u);
    g_leaf_pipes_ok.fetch_add(1u, std::memory_order_relaxed);
    return;
  }
  g_leaf_pipes_no_element.fetch_add(1u, std::memory_order_relaxed);
}

// ---- Native RT step 2 (Dec 8 2026): the material's base colour texture ----------------------------------------------
// albedo_spirv::FindAlbedo finds the vec3 the game multiplies its GI light by (the albedo). Walking back from it, the
// nearest texture read of g_rb2DTextures[g_rbMaterials_Buffer[material].sN] with a plain vertex UV is taken as the base
// colour (tints, detail maps and vertex colours on the way are left out: a first approximation).
std::atomic<std::uint32_t> g_albedo_pipes{0u};          // world pipelines with a pixel shader looked at
std::atomic<std::uint32_t> g_albedo_pipes_ok{0u};       // ... base colour texture found and its UV readable
std::atomic<std::uint32_t> g_albedo_pipes_no_albedo{0u};  // FindAlbedo found no albedo
std::atomic<std::uint32_t> g_albedo_pipes_no_texture{0u};  // no texture read with a plain UV behind it
std::atomic<std::uint32_t> g_albedo_pipes_no_uv{0u};       // the UV is changed by the vertex shader / unreadable

// The nearest texture read of g_rb2DTextures[material word] with a plain vertex UV behind value id start (the walk
// ParseAlbedoTexture used; shared with the roughness count, Dec 10 2026).
[[nodiscard]] LeafTest WalkToMaterialTexture(const SpirvIndex& m, std::uint32_t start) {
  LeafTest t;
  std::vector<std::uint32_t> queue = {start};
  std::unordered_set<std::uint32_t> seen = {start};
  const auto push = [&](std::uint32_t id) {
    if (id != 0u && queue.size() < 256u && seen.insert(id).second) queue.push_back(id);
  };
  for (std::size_t q = 0u; q < queue.size(); ++q) {
    const std::size_t at = m.Def(queue[q]);
    if (at == SIZE_MAX) continue;
    const std::uint32_t op = m.Op(at);
    const std::uint32_t length = m.Length(at);
    if (op == 87u || op == 88u) {
      const std::size_t image = m.Def(m.Arg(at, 2u));
      if (image == SIZE_MAX || m.Op(image) != 61u) continue;
      const std::size_t chain = m.Def(m.Arg(image, 2u));
      if (chain == SIZE_MAX || (m.Op(chain) != 65u && m.Op(chain) != 66u) || m.Length(chain) != 5u) continue;
      if (!m.Named(m.Arg(chain, 2u), "g_rb2DTextures")) continue;
      LeafTest candidate;
      if (!LeafTextureIndex(m, m.Arg(chain, 3u), &candidate.member_offset)) continue;
      if (!LeafUv(m, m.Arg(at, 3u), &candidate, true)) continue;
      candidate.ok = true;
      return candidate;
    }
    switch (op) {
      case 61u:  // OpLoad: stop (a variable)
        break;
      case 79u:  // OpVectorShuffle
        push(m.Arg(at, 2u));
        push(m.Arg(at, 3u));
        break;
      case 81u: case 83u: case 124u:  // OpCompositeExtract, OpCopyObject, OpBitcast
        push(m.Arg(at, 2u));
        break;
      case 80u:  // OpCompositeConstruct
        for (std::uint32_t k = 2u; k + 1u < length; ++k) push(m.Arg(at, k));
        break;
      case 129u: case 131u: case 133u: case 136u: case 142u:  // FAdd FSub FMul FDiv VectorTimesScalar
        push(m.Arg(at, 2u));
        push(m.Arg(at, 3u));
        break;
      case 12u:  // OpExtInst: result type, id, set, instruction, operands
        for (std::uint32_t k = 4u; k + 1u < length; ++k) push(m.Arg(at, k));
        break;
      case 169u:  // OpSelect: condition, a, b
        push(m.Arg(at, 3u));
        push(m.Arg(at, 4u));
        break;
      case 245u:  // OpPhi: (value, parent) pairs
        for (std::uint32_t k = 2u; k + 1u < length; k += 2u) push(m.Arg(at, k));
        break;
      default:
        break;
    }
  }
  return t;
}


[[nodiscard]] LeafTest ParseAlbedoTexture(const void* code, std::size_t size, bool* albedo_found) {
  LeafTest t;
  *albedo_found = false;
  if (code == nullptr || size < 20u || (size % 4u) != 0u) return t;
  const auto found = albedo_spirv::FindAlbedo(static_cast<const std::uint32_t*>(code), size / 4u);
  if (!albedo_spirv::IsFound(found.kind) || found.albedo == 0u) return t;
  *albedo_found = true;
  SpirvIndex m;
  if (!IndexSpirv(code, size, &m)) return t;
  return WalkToMaterialTexture(m, found.albedo);
}

// RT step 2 (Dec 10 2026, full materials; log only): the material's ROUGHNESS. The game's BRDF uses alpha =
// (0.1 + 0.9 r)^3, so r is the x of an FAdd(0.1, FMul(0.9, x)) (or FAdd(FMul(x, 0.9), 0.1)). Offline
// (tools/game-data/brdf_inputs.py) 14,229 of the game's 18,881 pixel shaders with that term read r from a bindless texture. Counted
// here for the live pipelines: term found, and a texture with a plain UV behind it (what a roughness entry would need).
std::atomic<std::uint32_t> g_rough_pipes_term{0u};     // world pipelines whose pixel shader has the roughness term
std::atomic<std::uint32_t> g_rough_pipes_texture{0u};  // ... with a material texture and a plain UV behind it
std::atomic<std::uint32_t> g_rough_pipes_same{0u};     // ... the same material word as the base colour texture

// The x of the game's roughness term 0.1 + 0.9 x (0: none).
[[nodiscard]] std::uint32_t FindRoughnessInput(const SpirvIndex& m) {
  const auto is_constant = [&](std::uint32_t id, float want) {
    float v = 0.f;
    return m.FloatConstant(id, &v) && std::abs(v - want) < 1e-4f;
  };
  std::uint32_t x = 0u;
  for (const auto& [id, at] : m.defs) {
    if (m.Op(at) != 129u || m.Length(at) != 5u) continue;  // OpFAdd
    for (int side = 0; side < 2 && x == 0u; ++side) {
      const std::uint32_t c = m.Arg(at, side == 0 ? 2u : 3u);
      const std::uint32_t other = m.Arg(at, side == 0 ? 3u : 2u);
      if (!is_constant(c, 0.1f)) continue;
      const std::size_t mul = m.Def(other);
      if (mul == SIZE_MAX || m.Op(mul) != 133u || m.Length(mul) != 5u) continue;  // OpFMul
      if (is_constant(m.Arg(mul, 2u), 0.9f)) x = m.Arg(mul, 3u);
      else if (is_constant(m.Arg(mul, 3u), 0.9f)) x = m.Arg(mul, 2u);
    }
    if (x != 0u) break;
  }
  return x;
}

// The metal of the game's F0 mix(0.04, albedo, metal) (GLSL.std.450 FMix, first operand the constant 0.04 or a vector
// of it; 0: none).
[[nodiscard]] std::uint32_t FindMetalInput(const SpirvIndex& m) {
  const auto is_004 = [&](std::uint32_t id) {
    float v = 0.f;
    if (m.FloatConstant(id, &v)) return std::abs(v - 0.04f) < 1e-4f;
    const std::size_t at = m.Def(id);
    if (at == SIZE_MAX || m.Op(at) != 44u || m.Length(at) < 4u) return false;  // OpConstantComposite
    for (std::uint32_t k = 2u; k + 1u <= m.Length(at) - 1u; ++k) {
      if (!m.FloatConstant(m.Arg(at, k), &v) || std::abs(v - 0.04f) >= 1e-4f) return false;
    }
    return true;
  };
  for (const auto& [id, at] : m.defs) {
    if (m.Op(at) != 12u || m.Length(at) != 8u || m.Arg(at, 3u) != 46u) continue;  // OpExtInst FMix(a, b, t)
    if (is_004(m.Arg(at, 4u))) return m.Arg(at, 6u);
  }
  return 0u;
}

// A single channel of one material texture read behind id (or a constant): through copies, a splat (vec3(x)), clamp
// (x, 0, 1), max / min with a constant, 1 - x, and (Dec 10 2026, from an offline trace of the game's 18,881 shaders with
// the roughness term) one component of a vector (followed through shuffles, constructs and blends), blends
// mix(a, b, t) taken as their base layer a, and branch merges (OpPhi: the first incoming value that resolves). Fills t
// (texture word, UV, channel) or *constant (with *is_constant); false otherwise.
struct ChannelResult {
  LeafTest t;
  bool invert = false;  // (unused since the affine below; kept 0)
  bool is_constant = false;
  float constant = 0.f;
  // Dec 10 2026: value = scale x read + bias (the game's constant tweaks such as tex x 0.51 + 0.45, 1 - x, x x k).
  float scale = 1.f;
  float bias = 0.f;
};

// A float constant, or component `component` of a constant vector (UINT32_MAX: scalars only).
[[nodiscard]] bool ConstantAt(const SpirvIndex& m, std::uint32_t id, std::uint32_t component, float* value) {
  if (m.FloatConstant(id, value)) return true;
  const std::size_t at = m.Def(id);
  if (at == SIZE_MAX || m.Op(at) != 44u || component == UINT32_MAX || 2u + component + 1u >= m.Length(at)) return false;
  return m.FloatConstant(m.Arg(at, 2u + component), value);
}

[[nodiscard]] bool ChannelReadAt(const SpirvIndex& m, std::uint32_t id, std::uint32_t component, int depth,
                                 ChannelResult* out) {
  // component: UINT32_MAX = id is a scalar; else the component of the vector id we want.
  for (int guard = 0; guard < 16; ++guard) {
    id = SkipCopies(m, id);
    float c = 0.f;
    if (component == UINT32_MAX && m.FloatConstant(id, &c)) {
      out->is_constant = true;
      out->constant = out->scale * c + out->bias;
      return true;
    }
    const std::size_t at = m.Def(id);
    if (at == SIZE_MAX) return false;
    const std::uint32_t op = m.Op(at);
    const std::uint32_t length = m.Length(at);
    if (op == 87u || op == 88u) {  // the sample itself, with the wanted component
      if (component > 3u) return false;
      const std::size_t image = m.Def(m.Arg(at, 2u));
      if (image == SIZE_MAX || m.Op(image) != 61u) return false;
      const std::size_t chain = m.Def(m.Arg(image, 2u));
      if (chain == SIZE_MAX || (m.Op(chain) != 65u && m.Op(chain) != 66u) || m.Length(chain) != 5u) return false;
      if (!m.Named(m.Arg(chain, 2u), "g_rb2DTextures")) return false;
      LeafTest found;
      found.channel = component;
      if (!LeafTextureIndex(m, m.Arg(chain, 3u), &found.member_offset)) return false;
      if (!LeafUv(m, m.Arg(at, 3u), &found, true)) return false;
      found.ok = true;
      out->t = found;
      return true;
    }
    if (op == 81u && length == 5u) {  // OpCompositeExtract(v, k)
      if (component != UINT32_MAX) return false;  // nested extracts: not followed
      component = m.Arg(at, 3u);
      id = m.Arg(at, 2u);
      continue;
    }
    if (op == 79u && length >= 6u) {  // OpVectorShuffle(v1, v2, indices...)
      if (component == UINT32_MAX || 4u + component + 1u >= length) return false;
      const std::uint32_t pick = m.Arg(at, 4u + component);
      const std::size_t v1 = m.Def(m.Arg(at, 2u));
      if (v1 == SIZE_MAX) return false;
      const std::uint32_t n1 = m.Components(m.Arg(v1, 0u));
      if (n1 == 0u || pick == 0xFFFFFFFFu) return false;
      id = pick < n1 ? m.Arg(at, 2u) : m.Arg(at, 3u);
      component = pick < n1 ? pick : pick - n1;
      continue;
    }
    if (op == 80u && length >= 4u) {  // OpCompositeConstruct
      if (component == UINT32_MAX) {  // a splat used as a scalar: all the same
        const std::uint32_t first = m.Arg(at, 2u);
        for (std::uint32_t k = 3u; k + 1u <= length - 1u; ++k) {
          if (m.Arg(at, k) != first) return false;
        }
        id = first;
        continue;
      }
      // The constituent holding the component (scalars only, or a leading vector).
      std::uint32_t left = component;
      bool found = false;
      for (std::uint32_t k = 2u; k + 1u <= length - 1u; ++k) {
        const std::size_t part = m.Def(m.Arg(at, k));
        std::uint32_t n = 1u;
        if (part != SIZE_MAX && m.Op(part) != 43u) n = std::max(m.Components(m.Arg(part, 0u)), 1u);
        if (left < n) {
          id = m.Arg(at, k);
          component = n == 1u ? UINT32_MAX : left;
          found = true;
          break;
        }
        left -= n;
      }
      if (!found) return false;
      continue;
    }
    if (op == 12u && length == 8u && m.Arg(at, 3u) == 46u) {  // FMix(a, b, t): the base layer a
      id = m.Arg(at, 4u);
      continue;
    }
    if (op == 12u && length == 8u && m.Arg(at, 3u) == 43u) {  // FClamp(x, 0, 1)
      float lo = -1.f, hi = -1.f;
      if (!m.FloatConstant(m.Arg(at, 5u), &lo) || !m.FloatConstant(m.Arg(at, 6u), &hi) || lo != 0.f || hi != 1.f) {
        return false;
      }
      id = m.Arg(at, 4u);
      continue;
    }
    if (op == 12u && length == 7u && (m.Arg(at, 3u) == 40u || m.Arg(at, 3u) == 37u)) {  // FMax / FMin
      float ca = 0.f, cb = 0.f;
      const bool a_const = m.FloatConstant(m.Arg(at, 4u), &ca);
      const bool b_const = m.FloatConstant(m.Arg(at, 5u), &cb);
      if (a_const && b_const && component == UINT32_MAX) {  // both constants: the game's fixed roughness
        const float v = m.Arg(at, 3u) == 40u ? std::max(ca, cb) : std::min(ca, cb);
        out->is_constant = true;
        out->constant = out->scale * v + out->bias;
        return true;
      }
      if (b_const) {
        id = m.Arg(at, 4u);
      } else if (a_const) {
        id = m.Arg(at, 5u);
      } else {
        return false;
      }
      continue;
    }
    // Constant tweaks (Dec 10 2026): x * k, x + b, x - b, c - x (scalars or per component), vector * k.
    if ((op == 129u || op == 131u || op == 133u) && length == 5u) {
      float k = 0.f;
      const bool a_const = ConstantAt(m, m.Arg(at, 2u), component, &k);
      float k2 = 0.f;
      const bool b_const = !a_const && ConstantAt(m, m.Arg(at, 3u), component, &k2);
      if (!a_const && !b_const) return false;
      if (b_const) k = k2;
      if (op == 133u) {
        out->scale *= k;
      } else if (op == 129u) {
        out->bias += out->scale * k;
      } else if (b_const) {  // x - k
        out->bias -= out->scale * k;
      } else {  // k - x
        out->bias += out->scale * k;
        out->scale = -out->scale;
      }
      if (!(std::abs(out->scale) < 1024.f) || !(std::abs(out->bias) < 1024.f)) return false;
      id = a_const ? m.Arg(at, 3u) : m.Arg(at, 2u);
      continue;
    }
    if (op == 142u && length == 5u) {  // OpVectorTimesScalar(v, k)
      float k = 0.f;
      if (!m.FloatConstant(m.Arg(at, 3u), &k)) return false;
      out->scale *= k;
      id = m.Arg(at, 2u);
      continue;
    }
    if (op == 245u && depth < 3) {  // OpPhi: the first incoming value that resolves
      for (std::uint32_t k = 2u; k + 1u < length; k += 2u) {
        ChannelResult branch = *out;
        if (ChannelReadAt(m, m.Arg(at, k), component, depth + 1, &branch)) {
          *out = branch;
          return true;
        }
      }
      return false;
    }
    return false;
  }
  return false;
}

// RT step 2b (Dec 10 2026, RtPocBrdf): the material's roughness and metal reads, packed for the instance's BRDF row:
// x = roughness (bit 0 valid, 1-2 channel, 3 inverted, 4 fixed value, 8-15 texture word or value x 255) | metal (same, << 16); y / z = their UV scale
// (half floats u | v << 16). Only reads with the base colour's UV (same input, component and v sign): the trace reads
// one UV per instance. Returns the row's x (0: neither).
std::atomic<std::uint32_t> g_brdf_pipes_rough{0u};  // world pipelines with a usable roughness read (log)
std::atomic<std::uint32_t> g_brdf_pipes_metal{0u};  // ... metal read
std::atomic<std::uint32_t> g_brdf_pipes_other_uv{0u};  // (other UV)
std::atomic<std::uint32_t> g_brdf_pipes_affine{0u};  // ... texture reads with a constant scale / bias (2nd row)
std::atomic<std::uint32_t> g_brdf_pipes_constant{0u};  // ... reads that are a fixed value (counted in the two above too)  // ... a read found but with another UV than the base colour's

[[nodiscard]] std::uint32_t HalfBits(float value) {
  // Round-to-nearest float -> IEEE half (finite, normal range; the scales are 1/1024..1024).
  std::uint32_t f = 0u;
  std::memcpy(&f, &value, 4u);
  const std::uint32_t sign = (f >> 16u) & 0x8000u;
  const int exponent = static_cast<int>((f >> 23u) & 255u) - 127 + 15;
  std::uint32_t mantissa = f & 0x7FFFFFu;
  if (exponent <= 0) return sign;
  if (exponent >= 31) return sign | 0x7C00u;
  std::uint32_t h = sign | (static_cast<std::uint32_t>(exponent) << 10u) | (mantissa >> 13u);
  if ((mantissa & 0x1FFFu) > 0x1000u || ((mantissa & 0x1FFFu) == 0x1000u && (h & 1u) != 0u)) ++h;
  return h;
}

[[nodiscard]] std::array<std::uint32_t, 8> ParseBrdfRow(const void* code, std::size_t size, const LeafTest& albedo) {
  std::array<std::uint32_t, 8> row = {};
  if (code == nullptr || size < 20u || (size % 4u) != 0u || !albedo.ok) return row;
  SpirvIndex m;
  if (!IndexSpirv(code, size, &m)) return row;
  const auto take = [&](std::uint32_t input, std::uint32_t shift, std::uint32_t row_word,
                        std::atomic<std::uint32_t>* counter) {
    const std::uint32_t affine_word = 4u + (shift == 0u ? 0u : 1u);  // second row: x roughness, y metal
    if (input == 0u) return;
    ChannelResult res;
    if (!ChannelReadAt(m, input, UINT32_MAX, 0, &res)) return;
    if (res.is_constant) {  // bit 4: a fixed value, bits 8-15 = value x 255
      const float v = std::clamp(res.constant, 0.f, 1.f);
      row[0] |= (1u | 16u | (static_cast<std::uint32_t>(v * 255.f + 0.5f) << 8u)) << shift;
      g_brdf_pipes_constant.fetch_add(1u, std::memory_order_relaxed);
      counter->fetch_add(1u, std::memory_order_relaxed);
      return;
    }
    const LeafTest& t = res.t;
    if (t.location != albedo.location || t.component != albedo.component || t.v_negated != albedo.v_negated) {
      g_brdf_pipes_other_uv.fetch_add(1u, std::memory_order_relaxed);
      return;
    }
    row[0] |= (1u | (t.channel << 1u) | (res.invert ? 8u : 0u) | (((t.member_offset / 4u) & 255u) << 8u)) << shift;
    row[row_word] = HalfBits(t.scale_u) | (HalfBits(t.scale_v) << 16u);
    if (res.scale != 1.f || res.bias != 0.f) {
      row[affine_word] = HalfBits(res.scale) | (HalfBits(res.bias) << 16u);
      row[6] = 1u;  // the second row holds tweaks
      g_brdf_pipes_affine.fetch_add(1u, std::memory_order_relaxed);
    }
    counter->fetch_add(1u, std::memory_order_relaxed);
  };
  take(FindRoughnessInput(m), 0u, 1u, &g_brdf_pipes_rough);
  take(FindMetalInput(m), 16u, 2u, &g_brdf_pipes_metal);
  return row;
}

void CountRoughnessTexture(const void* code, std::size_t size, std::uint32_t albedo_member) {
  if (code == nullptr || size < 20u || (size % 4u) != 0u) return;
  SpirvIndex m;
  if (!IndexSpirv(code, size, &m)) return;
  const std::uint32_t x = FindRoughnessInput(m);
  if (x == 0u) return;
  g_rough_pipes_term.fetch_add(1u, std::memory_order_relaxed);
  const LeafTest t = WalkToMaterialTexture(m, x);
  if (!t.ok) return;
  g_rough_pipes_texture.fetch_add(1u, std::memory_order_relaxed);
  if (albedo_member != UINT32_MAX && t.member_offset == albedo_member) {
    g_rough_pipes_same.fetch_add(1u, std::memory_order_relaxed);
  }
}

// Fills info's albedo fields from the pixel shader's base colour texture and the pipeline's vertex input.
void ApplyAlbedoTexture(PipelineInfo* info, const void* ps_code, std::size_t ps_size, const void* vs_code,
                        std::size_t vs_size, const reshade::api::input_element* elements, std::uint32_t element_count) {
  g_albedo_pipes.fetch_add(1u, std::memory_order_relaxed);
  bool albedo_found = false;
  const LeafTest test = ParseAlbedoTexture(ps_code, ps_size, &albedo_found);
  if (!albedo_found) {
    g_albedo_pipes_no_albedo.fetch_add(1u, std::memory_order_relaxed);
    return;
  }
  if (!test.ok) {
    g_albedo_pipes_no_texture.fetch_add(1u, std::memory_order_relaxed);
    return;
  }
  const std::uint32_t input = PassThroughInput(vs_code, vs_size, test.location);
  for (std::uint32_t i = 0u; input != UINT32_MAX && i < element_count && elements != nullptr; ++i) {
    const auto& e = elements[i];
    if (e.location != input) continue;
    std::uint32_t components = 0u;
    const auto [code, bytes] = LeafUvFormat(e.format, &components);
    if (code == 0u || test.component + 2u > components) break;
    info->albedo_uv_offset = e.offset + test.component * bytes;
    info->albedo_uv_stride = e.stride;
    info->albedo_uv_binding = e.buffer_binding;
    info->albedo_uv_scale = {test.scale_u, test.scale_v};
    info->brdf_row = ParseBrdfRow(ps_code, ps_size, test);
    info->albedo_bits = kAlbedoValid | (test.v_negated ? kAlbedoVNegated : 0u) | (code << 28u)
                        | ((test.member_offset / 4u) & 255u);
    g_albedo_pipes_ok.fetch_add(1u, std::memory_order_relaxed);
    return;
  }
  g_albedo_pipes_no_uv.fetch_add(1u, std::memory_order_relaxed);
}

