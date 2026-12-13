// FillScene: building the ray-traced scene from the frame's draws.
// Part of rt_poc.cpp: included at its original place inside it (rebuild Phase 2, Dec 11 2026: the code
// was moved unchanged, in the same order; not a standalone header).

[[nodiscard]] bool FillScene(VkDevice device, VkQueue queue, std::uint32_t slot_index) {
  const FillTimer fill_timer;
  auto& sc = g_scene;
  auto& slot = sc.slots[slot_index];
  // The GPU may still read this slot's instances from its last use: keep them (stale but valid).
  if (slot.fence_used && g_vk.fence_status(device, slot.fence) != VK_SUCCESS) {
    ++sc.stats.slot_busy;
    return false;
  }
  // Last resort only: new meshes found no room for many fills in a row (the pools are fragmented or
  // everything is in use).
  if (sc.blas.size() > 1u && sc.blas[0].built && sc.no_room_fills > 240u) ResetScene(device, queue);
  ++sc.fill_serial;
  {
    const std::uint64_t fill_now = NowMs();
    sc.slow_frame = sc.last_fill_ms != 0u && fill_now > sc.last_fill_ms && fill_now - sc.last_fill_ms > kSlowFillGapMs;
    sc.last_fill_ms = fill_now;
    if (sc.slow_frame && sc.boost_fills != 0u) ++sc.boost_held;
  }
  if (g_cut_boost_request.exchange(false, std::memory_order_acq_rel) && g_cut_boost_live.load(std::memory_order_relaxed)) {
    sc.boost_fills = std::max(sc.boost_fills, kCutBoostFills);
    g_cut_boosts.fetch_add(1u, std::memory_order_relaxed);
  }
  // One-frame pop finder: this slot's part of the readback buffer was written by its last submit,
  // which has finished (fence above); this frame's submit, not yet made, writes it next.
  if (sc.memory_stats_readback.mapped != nullptr) {
    FrameSample sample;
    std::memcpy(sample.w.data(),
                static_cast<const std::uint8_t*>(sc.memory_stats_readback.mapped) + kReadbackFrameOffset
                    + static_cast<std::size_t>(slot_index) * kFrameRegionWords * 4u,
                sizeof(sample.w));
    NoteFrameCounters(sc, sample);
  }
  const std::uint64_t evictions_before = sc.stats.evictions;
  const std::uint64_t builds_before = sc.stats.builds;
  const std::uint64_t rebuilds_before = sc.stats.rebuilds;
  // This slot's previous instances are no longer read (its fence signalled): release their references.
  for (const std::uint32_t id : slot.ids) {
    if (id < sc.blas.size()) sc.blas[id].slot_refs &= static_cast<std::uint8_t>(~(1u << slot_index));
  }
  slot.ids.clear();
  // Refits by distance (Dec 1 review R1): this slot's last fill has finished (fence above), so its
  // instance pass wrote each moving instance's distance from the camera (NaN where it did not run).
  if (slot.distances.mapped != nullptr && !slot.movers.empty()) {
    const auto* distances = static_cast<const float*>(slot.distances.mapped);
    if (sc.mover_distance.size() < sc.blas.size()) sc.mover_distance.resize(sc.blas.size(), {-1.f, 0u});
    for (std::size_t i = 0u; i < slot.movers.size() && i < kInstanceCapacity; ++i) {
      const std::uint32_t id = slot.movers[i];
      if (id == 0u || id >= sc.mover_distance.size()) continue;
      const float distance = distances[i];
      if (!(distance >= 0.f) || distance > 1.0e6f) continue;
      auto& entry = sc.mover_distance[id];
      // The nearest of its instances in that fill (identical characters share a mesh slot's structure).
      if (entry.second == slot.movers_fill) {
        entry.first = std::min(entry.first, distance);
      } else {
        entry = {distance, slot.movers_fill};
      }
    }
  }
  // Worth 9 probe (Dec 5 2026, log only): this slot's last fill has finished, so its instances hold the transforms the
  // instances pass wrote (view space) and `frame` that fill's inverse view. Per moving structure: its world origin
  // against the fill before (consecutive fills only).
  // Dec 13 2026 (RT code skim): test builds only (its line is TestLog; it read uncached video memory every fill).
  if (renodx::games::detroitbecomehuman::kTestLogs && slot.instances.mapped != nullptr && slot.frame.mapped != nullptr
      && !slot.movers.empty()) {
    const auto* placed_now = static_cast<const VkAccelerationStructureInstanceKHR*>(slot.instances.mapped);
    std::array<float, 16> iv = {};
    std::memcpy(iv.data(), slot.frame.mapped, 64u);
    std::unordered_map<std::uint32_t, std::array<float, 3>> origins;
    for (std::size_t i = 0u; i < slot.movers.size() && i < kInstanceCapacity; ++i) {
      const std::uint32_t id = slot.movers[i];
      if (id == 0u || placed_now[i].accelerationStructureReference == 0u) continue;
      const auto& m = placed_now[i].transform.matrix;
      const float x = m[0][3];
      const float y = m[1][3];
      const float z = m[2][3];
      origins.try_emplace(id, std::array<float, 3>{iv[0] * x + iv[4] * y + iv[8] * z + iv[12],
                                                   iv[1] * x + iv[5] * y + iv[9] * z + iv[13],
                                                   iv[2] * x + iv[6] * y + iv[10] * z + iv[14]});
    }
    if (sc.mover_origin_fill != 0u && sc.mover_origin_fill + 1u == slot.movers_fill) {
      for (const auto& [id, o] : origins) {
        const auto before = sc.mover_origin.find(id);
        if (before == sc.mover_origin.end()) continue;
        const double dx = o[0] - before->second[0];
        const double dy = o[1] - before->second[1];
        const double dz = o[2] - before->second[2];
        const double moved = std::sqrt(dx * dx + dy * dy + dz * dz);
        if (!(moved < 1.0e6)) continue;
        ++sc.stats.follow_compared;
        if (moved > 0.5) ++sc.stats.follow_jumped;
        sc.stats.follow_jump_max = std::max(sc.stats.follow_jump_max, moved);
      }
    }
    sc.mover_origin.swap(origins);
    sc.mover_origin_fill = slot.movers_fill;
  }
  slot.movers.clear();
  DropMeshesOfDestroyedBuffers();
  DestroyRetired(device, false);
  DestroyRetiredStructures(device, false);
  FreeResetLeftovers(device, false);  // a scene reset's old structures and pools (Dec 5 2026)
  UpdatePoolBudget(device);           // the video-memory budget, once a second (Dec 5 2026)
  EvictLeastUsed(device);
  if (ReflectionGhostsEnabled() && sc.memory_stats_readback.mapped != nullptr) {
    // Ghost diagnostics: the GPU's ghost count (copied at each SSR pass) with the placed instances of
    // about the same frame. A sudden fall of their sum is what a flicker of the scene looks like.
    std::array<std::uint32_t, 8> ghost_words = {};
    // This slot's own copy (its submit has finished; see the pop finder above), not the shared words 8-15 that
    // every submit overwrites: a frame is then counted once (review Fix 21, Dec 5 2026).
    std::memcpy(ghost_words.data(),
                static_cast<const std::uint8_t*>(sc.memory_stats_readback.mapped) + kReadbackFrameOffset
                    + (static_cast<std::size_t>(slot_index) * kFrameRegionWords + kFrameStatsWords) * 4u,
                sizeof(ghost_words));
    const std::uint32_t ghosts = ghost_words[0];
    g_ghosts_last.store(ghosts, std::memory_order_relaxed);  // the cost-driven budget starts from it
    auto& st = sc.stats;
    st.ghost_store_failed += ghost_words[4];
    st.ghost_adopted += ghost_words[5];
    st.ghost_lost_max = std::max(st.ghost_lost_max, ghost_words[6]);
    st.ghost_singular += ghost_words[7];
    if (static_cast<std::uint64_t>(ghost_words[0]) + sc.placed_prev > kInstanceCapacity) {
      st.ghost_over_capacity += static_cast<std::uint64_t>(ghost_words[0]) + sc.placed_prev - kInstanceCapacity;
      ++st.ghost_over_capacity_fills;
    }
    st.ghost_dups += ghost_words[1];
    st.ghost_dups_max = std::max(st.ghost_dups_max, ghost_words[1]);
    st.ghost_claims += ghost_words[2];
    st.ghost_claims_max = std::max(st.ghost_claims_max, ghost_words[2]);
    st.ghost_shift_max_um = std::max(st.ghost_shift_max_um, ghost_words[3]);
    if (ghost_words[3] > 1000u) ++st.ghost_shift_fills_1mm;
    st.ghost_min = st.ghost_samples == 0u ? ghosts : std::min(st.ghost_min, ghosts);
    st.ghost_max = st.ghost_samples == 0u ? ghosts : std::max(st.ghost_max, ghosts);
    ++st.ghost_samples;
    const std::uint32_t total = ghosts + sc.placed_prev;
    if (sc.ghost_scene_prev >= 200u && static_cast<std::uint64_t>(total) * 4u < static_cast<std::uint64_t>(sc.ghost_scene_prev) * 3u) {
      ++st.scene_drops;
    }
    if (st.ghost_samples > 1u) {
      st.scene_change_max = std::max(st.scene_change_max,
                                     total > sc.ghost_scene_prev ? total - sc.ghost_scene_prev : sc.ghost_scene_prev - total);
    }
    sc.ghost_scene_prev = total;
  }
  const std::uint64_t taa_key = g_taa_key.load(std::memory_order_relaxed);
  const std::uint64_t main_key =
      taa_key != 0u ? taa_key : ((static_cast<std::uint64_t>(slot.width) << 32u) | slot.height);
  const auto frame_key = [](const DrawRecord& r) {
    return r.matrix_buffer * 0x9E3779B97F4A7C15ull ^ (r.matrix_base + 0x632BE59BD9B4E019ull);
  };
  const std::int64_t t_resolve = NowUs();
  ResolvePoolAtSubmit(device, main_key);
  const std::int64_t t_after_resolve = NowUs();
  g_fill_us_resolve.fetch_add(static_cast<std::uint64_t>(t_after_resolve - t_resolve), std::memory_order_relaxed);
  // Dec 8 2026 (bug skim, CPU crash): the hold appends held copies to g_pool after leaf_by_place took pointers into it;
  // room for every possible copy up front, so the vector never moves during this fill.
  g_pool.reserve(g_pool.size() + kSmapHoldSlots + 16u);
  g_pool_seq.reserve(g_pool_seq.size() + kSmapHoldSlots + 16u);
  sc.stats.pool_records += g_pool.size();
  if (sc.fill_serial % 32u == 0u || sc.stats.last_depth_keys.empty()) {
    // Diagnostics: the pool's depth targets (for the 5-s line; every 32nd fill, not every frame).
    std::unordered_map<std::uint64_t, std::uint32_t> depth_counts;
    for (const auto& r : g_pool) ++depth_counts[r.depth_key];
    std::vector<std::pair<std::uint32_t, std::uint64_t>> ranked;
    for (const auto& [key, n] : depth_counts) ranked.emplace_back(n, key);
    std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    std::string text;
    for (std::size_t i = 0u; i < ranked.size() && i < 4u; ++i) {
      text += std::format("{}{}x{}: {}", i == 0u ? "" : ", ", static_cast<std::uint32_t>(ranked[i].second >> 32u),
                          static_cast<std::uint32_t>(ranked[i].second & 0xFFFFFFFFu), ranked[i].first);
    }
    sc.stats.last_depth_keys = text;
  }
  // This frame's draws: the matrices key submitted last (a frame's tail submitted after its SSR
  // pass ends up in the next pool with the previous frame's key).
  auto& newest = sc.fill_newest;  // key -> highest submit number
  newest.clear();
  for (std::size_t i = 0u; i < g_pool.size(); ++i) {
    const auto& r = g_pool[i];
    if (r.depth_key != main_key || r.matrix_buffer == 0u) continue;
    auto& seq = newest[frame_key(r)];
    seq = std::max(seq, g_pool_seq[i]);
  }
  std::uint64_t chosen = 0u, chosen_seq = 0u;
  for (const auto& [key, seq] : newest) {
    if (seq >= chosen_seq) {
      chosen = key;
      chosen_seq = seq;
    }
  }
  sc.stats.last_keys = static_cast<std::uint32_t>(newest.size());
  // Room for new meshes this frame?
  bool can_build = EnsureBuildRing(device, queue);
  BuildContext* build_context = nullptr;
  if (can_build) {
    build_context = &sc.builds[sc.build_next];
    if (g_vk.fence_status(device, build_context->fence) != VK_SUCCESS) {
      can_build = false;
      build_context = nullptr;
    } else if (build_context->timed && build_context->queries != VK_NULL_HANDLE) {
      std::array<std::uint64_t, 2> stamps = {};
      if (g_vk.query_results(device, build_context->queries, 0u, 2u, sizeof(stamps), stamps.data(),
                             sizeof(std::uint64_t), VK_QUERY_RESULT_64_BIT)
          == VK_SUCCESS) {
        sc.stats.build_gpu_ms += static_cast<double>(stamps[1] - stamps[0]) * g_timestamp_period_ns / 1e6;
        ++sc.stats.build_gpu_count;
      }
      build_context->timed = false;
    }
  }
  // Compaction: this context's last measured sizes, then this fill's copies (planned BEFORE the
  // instances are placed, so they already point at the compacted structures).
  std::vector<CompactCopy> compact_copies;
  if (build_context != nullptr && build_context->compact_queries != VK_NULL_HANDLE) {
    ReadCompactedSizes(device, *build_context);
    PlanCompaction(device, &compact_copies);
  }
  std::vector<std::uint32_t> to_build;
  auto& building = sc.fill_building;
  building.clear();
  if (can_build && !sc.blas.empty() && !sc.blas[0].built) {
    to_build.push_back(0u);
    building.insert(0u);
  }
  const auto range_key = [](const DrawRecord& r) {
    std::uint64_t range = r.index_buffer * 0x9E3779B97F4A7C15ull;
    range ^= r.index_offset_bytes + 0x7F4A7C159E3779B9ull + (range << 6u) + (range >> 2u);
    range ^= (static_cast<std::uint64_t>(r.index_count) << 20u) ^ r.vertex_stride;
    return range;
  };
  {
    // Which index ranges of the skinning-output buffers move (offsets change, same object count).
    std::unordered_map<std::uint64_t, std::vector<std::uint64_t>> offsets;
    for (const auto& r : g_pool) {
      if (r.depth_key != main_key || !r.has_transform || !r.skin_output || r.character_shader
          || r.matrix_buffer == 0u || frame_key(r) != chosen || r.frame + 1u < g_frame_serial || r.entry_changed) {
        continue;
      }
      offsets[range_key(r)].push_back(r.position_buffer ^ (r.vertex_offset_bytes * 0x632BE59BD9B4E019ull));
    }
    for (auto& [range, list] : offsets) {
      std::sort(list.begin(), list.end());
      list.erase(std::unique(list.begin(), list.end()), list.end());
      auto& motion = sc.ranges[range];
      const bool changed = motion.previous_fill + 1u == sc.fill_serial && motion.previous.size() == list.size()
                           && motion.previous != list;
      if (changed) {
        motion.moving = true;
        motion.last_change_fill = sc.fill_serial;
      } else if (motion.moving && sc.fill_serial - motion.last_change_fill > kMovingDecayFills) {
        motion.moving = false;  // a culling swap or a slot re-point, not motion
      }
      motion.previous = std::move(list);
      motion.previous_fill = sc.fill_serial;
    }
    if (sc.ranges.size() > 200000u) sc.ranges.clear();
  }
  std::vector<std::uint32_t> refit;
  auto& refit_seen = sc.fill_refit_seen;
  refit_seen.clear();
  auto& placed = sc.fill_placed;
  placed.clear();
  struct MovingCandidate {
    std::uint32_t id = 0u;
    VkDeviceAddress vertex_address = 0u;
    std::uint64_t identity = 0u;
    bool identity_changed = false;
    std::uint32_t rebuild_rank = 4u;
  };
  std::vector<MovingCandidate> candidates;
  auto* instance_data = static_cast<VkAccelerationStructureInstanceKHR*>(slot.instances.mapped);
  auto* job_data = static_cast<std::uint8_t*>(slot.jobs.mapped);
  auto& pending = sc.fill_pending;  // this fill's instances, written sorted by flags after the loop
  pending.clear();
  std::uint64_t matrix_memo_buffer = 0u;
  std::optional<GameBuffer> matrix_memo;
  std::uint32_t count = 0u;
  std::uint64_t used_records = 0u;
  bool no_room = false;
  // Moving meshes: which object draws an index range. A matrix-drawn object is known by its matrix's
  // INDEX in this frame's block (the block moves through a ring every frame, so its address, used until
  // Dec 1, was new every frame: ~1,000 moving meshes per fill got "another object's positions", most only
  // refit with them, which slows rays and can show a wrong pose for a frame). Cloth: its positions.
  // Dec 1 test: the matrix index changed every frame too ("another object's positions" unchanged), so
  // the S_INDICES object number is used now; both are counted below (how often each is seen again in
  // the next fill) to show which one, if any, follows an object.
  const auto object_identity = [](const DrawRecord& r) -> std::uint64_t {
    if (r.matrix_buffer != 0u) {
      return 0x4F424A0000000000ull ^ (r.matrix_buffer * 0x9E3779B97F4A7C15ull) ^ r.object_index;
    }
    return r.position_buffer ^ (r.vertex_offset_bytes * 0x632BE59BD9B4E019ull);
  };
  auto& identity_now_object = sc.identity_now_object;
  auto& identity_now_matrix = sc.identity_now_matrix;
  identity_now_object.clear();
  identity_now_matrix.clear();
  sc.identity_now_positions.clear();
  // Each object keeps its structure slot from fill to fill (two passes of the same object share it,
  // identical characters get their own). A new object takes the slot unused the longest (not one used
  // in this fill), so a range never has more slots than objects drawn at once (as before Dec 1), even
  // if the game's matrix indices are not stable.
  if (sc.dynamic_ranges.size() > 50000u) sc.dynamic_ranges.clear();
  const auto dynamic_slot = [&sc, &range_key](const DrawRecord& r, std::uint64_t identity) -> std::uint64_t {
    auto& range = sc.dynamic_ranges[range_key(r)];
    std::size_t free_slot = range.identity.size();
    for (std::size_t i = 0u; i < range.identity.size(); ++i) {
      if (range.identity[i] == identity) {
        range.used_fill[i] = sc.fill_serial;
        return i;
      }
      if (range.used_fill[i] != sc.fill_serial
          && (free_slot == range.identity.size() || range.used_fill[i] < range.used_fill[free_slot])) {
        free_slot = i;
      }
    }
    if (free_slot == range.identity.size()) {
      range.identity.push_back(identity);
      range.used_fill.push_back(sc.fill_serial);
    } else {
      range.identity[free_slot] = identity;
      range.used_fill[free_slot] = sc.fill_serial;
    }
    return free_slot;
  };
  // RTAO probe 2 (log only): would a fill at the game's AO submit have this frame's objects?
  const std::uint64_t probe_ao_seq = g_ao_probe.frame.ao_submit != 0u ? g_ao_probe.frame.ao_submit_seq : 0u;
  std::unordered_set<std::uint64_t> probe_early_objects;
  std::unordered_set<std::uint64_t> probe_early_matrices;
  // Probe 3 (Dec 2): the mesh of each early object, by its matrix (several parts can share one).
  struct ProbeMesh {
    std::uint64_t index_buffer;
    std::uint64_t index_offset;
    std::uint64_t position_buffer;
    std::uint64_t vertex_offset;
    std::uint32_t index_count;
    std::uint32_t stride;
    std::uint8_t state;
  };
  std::unordered_map<std::uint64_t, std::vector<ProbeMesh>> probe_early_meshes;
  struct ProbeLate {
    std::uint64_t object;
    std::uint64_t matrix;
    std::uint32_t vs_hash;
    bool moving;
    ProbeMesh mesh;
  };
  std::vector<ProbeLate> probe_late_objects;
  // RTAO tests 3-4 (Dec 2): the depth prepass and the main pass (depth test EQUAL) draw with the same matrix
  // entry and index range, from another vertex range. Keeping the prepass's copy alone (test 4) left 26 % of
  // the reflection rays without a hit (0.1 % before) at the same spot: the prepass copy is not the geometry
  // the screen shows. So per matrix entry and index range the main pass's copy is kept and the prepass's is
  // left out; other repeats keep the first placed. RtPocPassCopies=1: both, as before.
  const bool drop_copies = !PassCopiesKept();
  const auto pass_key = [](const DrawRecord& r) {
    return 0x5A5A000000000000ull ^ (r.matrix_buffer * 0x9E3779B97F4A7C15ull)
           ^ ((r.matrix_offset_bytes + 1u) * 0xC2B2AE3D27D4EB4Full) ^ (r.index_buffer * 0x632BE59BD9B4E019ull)
           ^ (r.index_offset_bytes * 0xD6E8FEB86659FD93ull) ^ static_cast<std::uint64_t>(r.index_count);
  };
  auto& equal_places = sc.fill_static_places;  // the main pass's places (depth test EQUAL)
  equal_places.clear();
  // RT sun shadows, leaves (Dec 2 ~3:25 pm; the author: "blocky tree shadow"): index ranges drawn with an alpha test
  // (a discarding pixel shader) without depth test EQUAL, i.e. the depth prepass of leaves, fences and hair. The main
  // pass draws the same triangles again with EQUAL and a shader that does not discard (the prepass already cut the
  // holes), and that copy is the one placed (below, or the only one for meshes without an object matrix): it was
  // solid for shadow rays, so tree tops cast hard, blocky shadows. Such a copy now takes the prepass's alpha test.
  static std::unordered_set<std::uint64_t> alpha_ranges;  // under g_scene_mutex
  alpha_ranges.clear();
  const auto range_of = [](const DrawRecord& r) {
    return 0xA1FA000000000000ull ^ (r.index_buffer * 0x632BE59BD9B4E019ull)
           ^ (r.index_offset_bytes * 0xD6E8FEB86659FD93ull) ^ static_cast<std::uint64_t>(r.index_count);
  };
  // Review 9 (Dec 9 2026): one walk for the alpha-tested ranges, the leaf frame, whether a draw of this frame used the
  // slot's bindless set, and the materials of those draws (they were four walks over the ~450-byte records).
  const std::uint64_t slot_set = LeavesWanted() ? slot.leaf_set : 0u;
  bool slot_set_used = false;
  // Dec 10 2026 (the Hostage: reused materials read past their buffer): material number -> the base colour texture word
  // this frame's draws read from it (kAlbedoWordUnknown: no draw with a base colour; kAlbedoWordMixed: several).
  std::unordered_map<std::uint32_t, std::uint32_t> slot_set_materials;
  std::uint64_t pool_leaf_frame = 0u;
  for (const auto& r : g_pool) {
    const bool recent = r.frame + 1u >= g_frame_serial;
    if (slot_set != 0u && r.set1 == slot_set && recent && !r.shadow_map) {
      slot_set_used = true;
      if (r.depth_key == main_key && MaterialsWanted()) {
        const std::uint32_t word = (r.albedo_bits & kAlbedoValid) != 0u ? (r.albedo_bits & 255u) : kAlbedoWordUnknown;
        const auto [it, added] = slot_set_materials.try_emplace(r.indices.material(), word);
        if (!added && it->second != word && word != kAlbedoWordUnknown) {
          it->second = it->second == kAlbedoWordUnknown ? word : kAlbedoWordMixed;
        }
      }
    }
    if ((r.leaf_bits != 0u || r.albedo_bits != 0u) && r.set1 != 0u && r.depth_key == main_key && recent) {
      pool_leaf_frame = std::max(pool_leaf_frame, r.frame);
    }
    if (r.depth_key != main_key || r.index_count < 3u || !recent) continue;
    if ((r.state & kStateAlphaTest) != 0u && (r.state & kStateDepthEqual) == 0u) alpha_ranges.insert(range_of(r));
  }
  std::uint64_t alpha_from_prepass = 0u;
  std::uint64_t see_through_placed = 0u;  // glass and other see-through draws (Dec 8 2026; log)
  // See-through leaves: the game's bindless set of the draws with an entry, and its layout. The last fill's stays while
  // draws use it (the trace's pipeline is made per layout; switching every fill would remake it every frame).
  std::uint64_t leaf_set = 0u;
  std::uint64_t leaf_layout = 0u;
  std::unordered_map<std::uint64_t, const DrawRecord*> leaf_by_place;  // place -> the prepass's leaf draw (below)
  std::unordered_map<std::uint64_t, const DrawRecord*> leaf_by_range;  // index range + object -> leaf draw (Dec 9)
  const auto leaf_range_key = [](const DrawRecord& r) {
    return 0x1EAF000000000000ull ^ (r.index_buffer * 0x632BE59BD9B4E019ull)
           ^ (r.index_offset_bytes * 0xD6E8FEB86659FD93ull) ^ (static_cast<std::uint64_t>(r.index_count) << 20u)
           ^ (static_cast<std::uint64_t>(r.indices.object()) * 0x9E3779B97F4A7C15ull);
  };
  // Dec 8 2026 (play test: "the game's set changed" on 1199 of 1200 fills, 0 leaf instances): the game binds a new
  // set every frame, so a set kept from the last fill never matched. Each fill now takes the set most of its own leaf
  // draws were recorded with.
  if (LeavesWanted()) {
    std::unordered_map<std::uint64_t, std::pair<std::uint32_t, std::uint64_t>> leaf_sets;  // set -> draws, layout
    g_leaf_frame = pool_leaf_frame;  // (the walk above)
    // Dec 9 2026: the prepass's leaf draws by index range + object number (no matrix: the prepass may draw with another
    // matrix buffer than the main pass, and then never matched pass_key nor the chosen frame key).
    for (const auto& r : g_pool) {
      if (r.leaf_bits == 0u || r.depth_key != main_key || r.frame != g_leaf_frame || r.shadow_map) continue;
      leaf_by_range.try_emplace(leaf_range_key(r), &r);
    }
    for (const auto& r : g_pool) {
      if ((r.leaf_bits == 0u && r.albedo_bits == 0u) || r.set1 == 0u || r.depth_key != main_key || !r.has_transform) {
        continue;
      }
      if (r.frame != g_leaf_frame || (r.matrix_buffer != 0u && frame_key(r) != chosen)) continue;
      // Dec 8 2026 (counters: 195 leaf draws per fill in the pool, 0 reached placement): the leaf draw with the cut-out
      // test is the depth prepass, which is dropped for the main pass's depth-equal copy (no discard, no leaf bits).
      // The kept copy takes the prepass's leaf data by their shared place.
      if (r.leaf_bits != 0u && r.matrix_buffer != 0u) leaf_by_place.try_emplace(pass_key(r), &r);
      auto& entry = leaf_sets[r.set1];
      ++entry.first;
      entry.second = r.set1_layout;
    }
    std::uint32_t most = 0u;
    std::uint64_t all = 0u;
    for (const auto& [set, entry] : leaf_sets) all += entry.first;
    g_leaf_pool_draws.fetch_add(all, std::memory_order_relaxed);
    g_leaf_pool_sets.fetch_add(leaf_sets.size(), std::memory_order_relaxed);
    for (const auto& [set, entry] : leaf_sets) {
      if (entry.first > most && entry.second != 0u) {
        most = entry.first;
        leaf_set = set;
        leaf_layout = entry.second;
      }
    }
    g_leaf_chosen_draws.fetch_add(most, std::memory_order_relaxed);
  }
  if (LeavesWanted()) {
    // Dec 8 2026 (bug skim): the trace binds the slot's set (RecordReflectionScene), so entries are made for that set.
    // If no draw of this frame used it (the trace was recorded before this frame's draws published theirs), none are
    // made: the trace then reads no table entry (hits fall back to the colour memory for this frame).
    // Dec 9 2026 (leaves never placed): is the leaf draws' own majority set the one the trace binds?
    (leaf_set != 0u && leaf_set == slot.leaf_set ? g_leaf_majority_bound : g_leaf_majority_other)
        .fetch_add(1u, std::memory_order_relaxed);
    // Dec 13 2026 (RT code skim): these two pool walks only feed the "leaves: leaf test" TestLog line: test builds only.
    if constexpr (renodx::games::detroitbecomehuman::kTestLogs) {
    std::unordered_set<std::uint64_t> bound_ranges, bound_objects;
    for (const auto& r : g_pool) {
      if (r.set1 != slot.leaf_set || r.depth_key != main_key || r.frame != g_leaf_frame || r.shadow_map) continue;
      bound_ranges.insert((r.index_buffer * 0x632BE59BD9B4E019ull) ^ (r.index_offset_bytes * 0xD6E8FEB86659FD93ull)
                          ^ r.index_count);
      bound_objects.insert(r.indices.object());
    }
    for (const auto& r : g_pool) {
      if (r.leaf_bits == 0u || r.depth_key != main_key || r.frame != g_leaf_frame) continue;
      (r.set1 == slot.leaf_set ? g_leaf_draws_bound : g_leaf_draws_other).fetch_add(1u, std::memory_order_relaxed);
      const std::uint64_t range = (r.index_buffer * 0x632BE59BD9B4E019ull)
                                  ^ (r.index_offset_bytes * 0xD6E8FEB86659FD93ull) ^ r.index_count;
      if (bound_ranges.count(range) != 0u) g_leaf_range_in_bound.fetch_add(1u, std::memory_order_relaxed);
      if (bound_objects.count(r.indices.object()) != 0u) g_leaf_object_in_bound.fetch_add(1u, std::memory_order_relaxed);
      if (r.matrix_buffer != 0u && frame_key(r) != chosen) g_leaf_other_key.fetch_add(1u, std::memory_order_relaxed);
      if ((r.state & kStateDepthEqual) != 0u) g_leaf_depth_equal.fetch_add(1u, std::memory_order_relaxed);
    }
    }  // test builds only
    const std::uint64_t majority_set = leaf_set;  // Dec 13 2026: the pool's own majority set (the no-entry probe below)
    leaf_set = slot.leaf_set;
    leaf_layout = slot.leaf_layout;
    // Dec 11 2026 (Wider Culling flicker; pop lines: "hits with an entry" 0 on every frame binding the last present's
    // set): such a frame's draws are all in this present's set, so none "used" the bound one and the whole fill made no
    // entries (no materials, no game GI header) for that frame. The set the previous fills bound and used is accepted
    // too (within 2 fills): the materials taken under it (SceneBlas::material_set) stay valid there.
    static std::uint64_t s_last_used_set = 0u, s_last_used_fill = 0u;
    // ... and any set the previous fill's main-view draws were in (two such frames in a row: the second binds the
    // set of draws the first fill saw but did not bind; their materials are in SceneBlas::alt_*).
    static std::unordered_set<std::uint64_t> s_prev_sets;
    static std::uint64_t s_prev_sets_fill = 0u;
    const bool prev_draw_set = leaf_set != 0u && sc.fill_serial - s_prev_sets_fill <= 1u && s_prev_sets.count(leaf_set) != 0u;
    // Dec 13 2026 (the pops of the author's 01:47 play: "hits with an entry" 528,644 -> 0 -> 527,143, bound set last / last /
    // this): what the rule below saw on a fill that ends with no entries (test builds; first 16 per session, then
    // counts in the 5-s line).
    const bool probe_prev_in = leaf_set != 0u && s_prev_sets.count(leaf_set) != 0u;
    const std::uint64_t probe_prev_age = sc.fill_serial - s_prev_sets_fill;
    const std::size_t probe_prev_size = s_prev_sets.size();
    {
      std::unordered_set<std::uint64_t> sets_now;
      for (const auto& r : g_pool) {
        if (!r.shadow_map && r.set1 != 0u && r.albedo_bits != 0u && r.depth_key == main_key && r.frame + 1u >= g_frame_serial) {
          sets_now.insert(r.set1);
        }
      }
      s_prev_sets = std::move(sets_now);
      s_prev_sets_fill = sc.fill_serial;
    }
    const bool recent_set = leaf_set != 0u
                            && ((leaf_set == s_last_used_set && sc.fill_serial - s_last_used_fill <= 2u) || prev_draw_set);
    const bool used = slot_set_used || recent_set;  // (the walk above)
    if (slot_set_used && leaf_set != 0u) {
      s_last_used_set = leaf_set;
      s_last_used_fill = sc.fill_serial;
    }
    // Dec 13 2026 (second probe: the drops had NO recent main-view draws at all): per fill, what the pool held, so a
    // drop can be printed next to the fill before it (test builds).
    struct PoolSummary {
      std::uint64_t fill = 0u, frame_serial = 0u, submit_seq = 0u, total = 0u, main_any = 0u, main_this = 0u,
                    main_last = 0u, main_older = 0u, shadow = 0u, other_target = 0u;
    };
    static PoolSummary s_prev_summary;
    PoolSummary summary;
    if constexpr (renodx::games::detroitbecomehuman::kTestLogs) {
      summary.fill = sc.fill_serial;
      summary.frame_serial = g_frame_serial;
      summary.submit_seq = g_submit_seq;
      summary.total = g_pool.size();
      for (const auto& r : g_pool) {
        if (r.shadow_map) {
          ++summary.shadow;
        } else if (r.depth_key != main_key) {
          ++summary.other_target;
        } else {
          ++summary.main_any;
          if (r.frame >= g_frame_serial) ++summary.main_this;
          else if (r.frame + 1u == g_frame_serial) ++summary.main_last;
          else ++summary.main_older;
        }
      }
    }
    const auto summary_text = [](const PoolSummary& p) {
      return std::format("fill {} at frame {} / submit {}: pool {} (main view: this frame {}, last {}, older {}; "
                         "shadow maps {}, other targets {})",
                         p.fill, p.frame_serial, p.submit_seq, p.total, p.main_this, p.main_last, p.main_older,
                         p.shadow, p.other_target);
    };
    // Only a fill right after one WITH entries (a one-frame drop, the pop), not a scene that never has any.
    static bool s_last_fill_had_entries = false;
    const bool had_entries_before = s_last_fill_had_entries;
    s_last_fill_had_entries = used && leaf_set != 0u;
    if (!used || leaf_set == 0u) {
      if constexpr (renodx::games::detroitbecomehuman::kTestLogs) {
        static std::uint32_t logged = 0u;
        // Not before the main view is known (taa_key 0: menus and loading; the first probe run spent all 16 there).
        if (leaf_set != 0u && had_entries_before && taa_key != 0u && logged < 16u) {
          ++logged;
          std::uint64_t in_bound_any = 0u, in_bound_old = 0u, main_recent = 0u, in_majority = 0u, newest_frame = 0u;
          for (const auto& r : g_pool) {
            newest_frame = std::max(newest_frame, r.frame);
            if (r.shadow_map) continue;
            if (r.set1 == leaf_set) (r.frame + 1u >= g_frame_serial ? in_bound_any : in_bound_old) += 1u;
            if (r.depth_key == main_key && r.frame + 1u >= g_frame_serial) {
              ++main_recent;
              if (r.set1 == majority_set) ++in_majority;
            }
          }
          const std::uint32_t ring = g_bound_kind_ring[slot.record & 63u].load(std::memory_order_relaxed);
          const bool ring_ok = (ring >> 2u) == (slot.record & 0x3FFFFFFFu);
          TestLog(std::format(
              "materials: NO ENTRIES this fill (#{} of 16; fill {}, SSR record {}, slot {}): the trace binds set 0x{:X} "
              "({}); this fill's draws in it: recent {} / older {}; the pool's own majority set 0x{:X} ({} of {} recent "
              "main-view draws){}; last used set {} ({} fills ago); the previous fill's draw sets: {} (that fill {} ago, "
              "{} sets); frame serial {} (newest draw's frame {})",
              logged, sc.fill_serial, slot.record, slot_index, leaf_set,
              !ring_ok ? "kind unknown" : ((ring & 3u) == 0u ? "this present's" : (ring & 3u) == 1u ? "the last present's"
                                                                  : (ring & 3u) == 2u ? "the no-GI set" : "none"),
              in_bound_any, in_bound_old, majority_set, in_majority, main_recent,
              majority_set == leaf_set ? " = the bound one" : "", leaf_set == s_last_used_set ? "the same" : "another",
              sc.fill_serial - s_last_used_fill, probe_prev_in ? "has it" : "has NOT", probe_prev_age, probe_prev_size,
              g_frame_serial, newest_frame));
          TestLog(std::format("materials: NO ENTRIES #{} pools: before {}; this {}", logged, summary_text(s_prev_summary),
                              summary_text(summary)));
        }
      }
      leaf_set = 0u;
      leaf_layout = 0u;
      g_set_not_this_frame.fetch_add(1u, std::memory_order_relaxed);
    }
    if constexpr (renodx::games::detroitbecomehuman::kTestLogs) s_prev_summary = summary;
  }
  // RT review 3 (Dec 9 2026): the set the trace binds, fixed for the whole fill. Zero means NO entries (not "any set"):
  // leaf, material, glass and GI-header entries all need r.set1 == bound_set != 0.
  const std::uint64_t bound_set = LeavesWanted() ? leaf_set : 0u;
  const std::uint64_t bound_layout = bound_set != 0u ? leaf_layout : 0u;
  const std::uint64_t bound_serial = bound_set != 0u ? SetSerial(bound_set) : 0u;  // Dec 11 2026 (same-set rule)
  std::uint64_t bound_leaf_counts = 0u;               // textures << 32 | materials, clamped to the set's own count
  std::array<std::uint32_t, 4> bound_gi_counts = {};  // b13, b25, b26, b33, clamped likewise
  ClampedSetCounts(bound_set, bound_layout, &bound_leaf_counts, &bound_gi_counts);
  // Dec 9 2026: leaf entries are made for the cut-out set the trace binds as set 5 (= bound_set without one).
  const std::uint64_t cut_set = bound_set != 0u ? (slot.cut_set != 0u ? slot.cut_set : bound_set) : 0u;
  const std::uint64_t cut_layout = cut_set == bound_set ? bound_layout : slot.cut_layout;
  std::uint64_t cut_leaf_counts = bound_leaf_counts;
  if (cut_set != bound_set) {
    std::array<std::uint32_t, 4> unused_gi = {};
    ClampedSetCounts(cut_set, cut_layout, &cut_leaf_counts, &unused_gi);
  }
  bool leaf_matched = false;              // ... a draw of this fill used it
  std::uint64_t mat_entries = 0u, mat_from_mesh = 0u, mat_no_source = 0u, mat_unusable = 0u;  // native RT step 2
  std::uint64_t mat_scaled = 0u;  // Dec 10 2026: ... of them with a UV tiling scale
  std::uint64_t mat_brdf = 0u;    // Dec 10 2026: ... of them with a BRDF row (RtPocBrdf)
  const bool brdf_wanted = BrdfWanted();
  // RT glass (Dec 8 2026, roadmap C1): read once per fill, so the mask, the entries and the glass row agree.
  // Dec 9 2026 (GPU crash 45-48 s into The Hostage with glass on, twice; RTAO, the first pass to trace each new scene,
  // faulted on a game address right as the RT pass ran again after the chapter load; with glass off, or RTAO off, no
  // crash): after a pause of the fills (menus, loading) the scene has no glass for 2 s, so while the game swaps the
  // level's buffers the scene is the glass-off one. glass_warm: the warm-up is over. (Fixed with it, the same evening:
  // smooth normals only for meshes whose vertex shader reads the normals stream, kNormalsStream.)
  const bool glass_wanted = ReflectionGlassEnabled() && LeavesWanted();
  bool glass_warm = true;
  if (glass_wanted) {
    const std::int64_t now = NowUs();
    // (A pause over 3 s: menus and loading; the capture tool's camera freeze, ~1 s, and hitches stay below.)
    if (g_glass_last_fill_us == 0 || now - g_glass_last_fill_us > 3000000) {
      // Dec 9 2026 (fix plan 1): no warm-up any more. It hid the level-start crash, whose cause (RTAO tracing a scene
      // whose top-level build had not run) the scene-built semaphore fixes; kept off after 5 crash-free Hostage runs
      // with glass + RTAO. The pause is still counted (log).
      g_glass_warm_from_us = now;
      g_glass_warmups.fetch_add(1u, std::memory_order_relaxed);
    }
    g_glass_last_fill_us = now;
    glass_warm = now >= g_glass_warm_from_us;
  }
  const bool glass_fill = glass_wanted && glass_warm;
  const bool glass_all = glass_fill && g_glass_all.load(std::memory_order_relaxed);
  std::uint64_t glass_placed = 0u, glass_entries = 0u, glass_seen = 0u, glass_no_ibl = 0u, glass_cut_out = 0u,
                glass_moving = 0u, glass_other_blend = 0u, glass_alpha_blend = 0u, glass_layer_only = 0u,
                glass_refract_placed = 0u, glass_refract_no_view = 0u, glass_cut_out_placed = 0u,
                glass_moving_character = 0u, glass_moving_skin = 0u, glass_moving_camera = 0u, glass_refract_seen = 0u,
                glass_refract_other_depth = 0u, glass_refract_no_matrix = 0u, glass_refract_this_frame = 0u,
                glass_refract_other_key = 0u, glass_refract_in_main = 0u, glass_fog_instances = 0u,
                glass_fog_other_set = 0u, glass_material_instances = 0u, glass_smooth = 0u, glass_other_set = 0u,
                glass_dfg_shared = 0u;
  bool glass_dfg_this_fill = false;  // Dec 9 2026: a glass draw's DFG LUT was published by this fill
  // Dec 8 2026 (RT research + bug skim): the game keeps textures in its bindless arrays by visibility (GPUOpen "Porting
  // Detroit"), so a remembered material of an off-screen object may point at a slot the game emptied or reused. Only
  // materials a main-view draw of THIS frame uses are taken (their textures are in place now).
  // RT review 3: and through the set the trace binds (another set's material numbers mean nothing in this one). From the
  // first walk: bound_set is the slot's set when a draw of this frame used it, else 0 (then none).
  std::unordered_map<std::uint32_t, std::uint32_t> resident_materials;
  if (MaterialsWanted() && bound_set != 0u && bound_set == slot_set) resident_materials = std::move(slot_set_materials);
  std::uint64_t mat_not_resident = 0u;
  std::uint64_t mat_no_object = 0u;  // RT review 6
  std::uint64_t leaf_other_set = 0u;      // ... leaf draws left opaque: recorded with another set
  std::uint64_t leaf_merged = 0u;         // ... prepass leaf data with the main copy's material in the bound set (Dec 9)
  std::uint64_t leaf_by_range_hits = 0u;  // ... main copies matched to their prepass by index range + object (Dec 9)
  std::uint64_t leaf_next_set = 0u;       // ... the first other set seen (taken next fill if none used this one)
  std::uint64_t leaf_next_layout = 0u;
  if (drop_copies) {
    ++g_pass_copies.fills;
    for (const auto& r : g_pool) {
      if (r.depth_key != main_key || !r.has_transform || r.index_count < 3u || r.vertex_stride < 12u) continue;
      if (r.matrix_buffer == 0u || frame_key(r) != chosen || r.frame + 1u < g_frame_serial) continue;
      if ((r.state & kStateDepthEqual) != 0u) equal_places.insert(pass_key(r));
    }
  }
  // Native RT step 1 (Dec 8 2026): this frame's shadow-map draws whose object the main view does not draw, each object
  // from its finest pass only (the cascades and the other maps draw it again, often a coarser level of detail), placed
  // after every main-view draw (they never take an on-screen object's room) with main camera x inverse pass camera.
  std::vector<std::uint32_t> fill_order;
  fill_order.reserve(g_pool.size());
  std::array<float, 16> fill_main_view = {};
  bool smap_on = false;
  {
    std::vector<std::uint32_t> smap_kept;
    for (std::uint32_t i = 0u; i < static_cast<std::uint32_t>(g_pool.size()); ++i) {
      if (!g_pool[i].shadow_map) fill_order.push_back(i);
    }
    if (ReflectionShadowMapEnabled()) {
      g_smap_fills.fetch_add(1u, std::memory_order_relaxed);
      if (!MainViewFor(chosen, &fill_main_view)) {
        g_smap_no_view.fetch_add(1u, std::memory_order_relaxed);
      } else {
        smap_on = true;
        std::unordered_set<std::uint32_t> main_objects;
        std::uint64_t main_frame = 0u;
        for (const auto& r : g_pool) {
          if (r.shadow_map || r.depth_key != main_key || r.matrix_buffer == 0u || frame_key(r) != chosen) continue;
          main_objects.insert(r.object_index);
          main_frame = std::max(main_frame, r.frame);
        }
        std::unordered_map<std::uint32_t, float> finest;  // object -> the largest pass scale it was drawn with
        std::vector<std::uint32_t> check_copies;                          // "lampcheck=1" (placement proof)
        std::unordered_set<std::uint32_t> check_objects;
        std::vector<std::uint32_t> candidates;
        std::uint64_t other_frame = 0u, in_main = 0u;
        for (std::uint32_t i = 0u; i < static_cast<std::uint32_t>(g_pool.size()); ++i) {
          const auto& r = g_pool[i];
          if (!r.shadow_map || !r.has_transform || r.matrix_buffer == 0u || r.index_count < 3u || r.vertex_stride < 12u) {
            continue;
          }
          if (r.frame != main_frame) {
            ++other_frame;
            continue;
          }
          if (main_objects.count(r.object_index) != 0u) {
            ++in_main;
            // Placement proof (test word "lampcheck=1"): lamp-view copies of objects the main view draws are placed
            // too (one per object, no hold); placed right they sit exactly on the object and change nothing.
            if (r.pass_perspective && g_lamp_check_live.load(std::memory_order_relaxed) != 0 && check_copies.size() < 1024u
                && check_objects.insert(r.object_index).second) {
              check_copies.push_back(i);
            }
            continue;
          }
          candidates.push_back(i);
          auto& best = finest[r.object_index];
          best = std::max(best, r.pass_scale);
        }
        // Hold (Dec 8 2026; the author: flicker; frozen captures: ~525 objects new and ~515 gone every fill): the game draws its
        // cascades on alternate frames and an object comes from a different cascade (another level of detail) from
        // frame to frame. As RTX Remix's anti-culling keeps objects the game stopped drawing, each object keeps ONE mesh
        // (the first it was taken with) and a hold slot: drawn with that mesh, it is placed with this frame's matrix
        // and its world matrix is stored (detroit_rt_scene_instances); not drawn with it, it is placed from the slot,
        // for up to kHoldFills fills. On screen again (the main view draws it): the hold ends.
        constexpr std::size_t kMaxShadowMapRecords = 4096u;
        constexpr std::uint64_t kHoldFills = 12u;
        const std::uint64_t fill_now = sc.fill_serial;
        if (g_smap_reset.exchange(false, std::memory_order_acq_rel)) {
          g_smap_holds.clear();
          g_smap_free_slots.clear();
          g_smap_resets.fetch_add(1u, std::memory_order_relaxed);
        }
        if (g_smap_free_slots.empty() && g_smap_holds.empty()) {
          for (std::uint32_t slot = kSmapHoldSlots; slot > 0u; --slot) g_smap_free_slots.push_back(slot - 1u);
        }
        const auto mesh_of = [](const DrawRecord& r) {
          return (r.position_buffer * 0xD6E8FEB86659FD93ull) ^ (r.vertex_offset_bytes * 0x632BE59BD9B4E019ull)
                 ^ (r.index_buffer * 0x9E3779B97F4A7C15ull) ^ (r.index_offset_bytes * 0xC2B2AE3D27D4EB4Full)
                 ^ (static_cast<std::uint64_t>(r.index_count) << 40u);
        };
        const auto holdable = [](const DrawRecord& r) {
          return r.matrix_buffer != 0u && !r.character_shader && !r.skin_output;
        };
        const auto release = [](std::uint32_t slot) { g_smap_free_slots.push_back(slot); };
        std::unordered_map<std::uint32_t, std::vector<std::uint32_t>> by_object;
        for (const std::uint32_t i : candidates) by_object[g_pool[i].object_index].push_back(i);
        std::uint64_t coarser = 0u, over_cap = 0u, same_key = 0u, held_count = 0u, started = 0u, ended = 0u;
        for (auto& [object, list] : by_object) {
          auto hold = g_smap_holds.find(object);
          std::uint32_t pick = UINT32_MAX;
          if (hold != g_smap_holds.end()) {
            for (const std::uint32_t i : list) {
              if (mesh_of(g_pool[i]) == hold->second.mesh) {
                pick = i;
                break;
              }
            }
            if (pick == UINT32_MAX) {
              if (hold->second.stored != 0u && fill_now - hold->second.stored <= kHoldFills) {
                coarser += list.size();  // held below with its own mesh
                continue;
              }
              release(hold->second.slot);
              g_smap_holds.erase(hold);
              hold = g_smap_holds.end();
              ++ended;
            }
          }
          if (pick == UINT32_MAX) {
            for (const std::uint32_t i : list) {
              if (pick == UINT32_MAX || g_pool[i].pass_scale > g_pool[pick].pass_scale) pick = i;
            }
          }
          coarser += list.size() - 1u;
          if (smap_kept.size() >= kMaxShadowMapRecords) {
            ++over_cap;
            continue;
          }
          auto& r = g_pool[pick];
          if (holdable(r)) {
            if (hold == g_smap_holds.end() && !g_smap_free_slots.empty()) {
              SmapHold h;
              h.mesh = mesh_of(r);
              h.slot = g_smap_free_slots.back();
              g_smap_free_slots.pop_back();
              hold = g_smap_holds.emplace(object, h).first;
              ++started;
            }
            if (hold != g_smap_holds.end()) {
              hold->second.refreshed = fill_now;
              hold->second.record = r;
              r.hold_slot = static_cast<std::int32_t>(hold->second.slot);
              r.hold_store = true;
            }
          }
          if (frame_key(r) == chosen) ++same_key;
          if (r.pass_perspective) g_smap_lamp_kept.fetch_add(1u, std::memory_order_relaxed);
          smap_kept.push_back(pick);
        }
        // Held: objects with a slot not drawn with their mesh this fill.
        std::vector<DrawRecord> held_copies;
        for (auto it = g_smap_holds.begin(); it != g_smap_holds.end();) {
          if (it->second.refreshed == fill_now) {
            ++it;
            continue;
          }
          // Dec 8 2026 (bug skim): held only after its slot was really written (the instance was placed), and counted
          // from that, not from when a draw was picked (the build budget may skip it).
          // Dec 10 2026 (flicker review): on screen this fill (the main view draws it), the hold is kept, not ended,
          // and no copy is placed. Ending it there made an object at the screen edge (or one Wider Culling / the
          // game's occlusion test drops now and then) lose its hold every on-screen frame, so the next off-screen
          // frames placed it only when that frame's cascade drew it: on / off at the cascade rhythm. The hold still
          // ends kHoldFills fills after its slot was last written (no stale matrix for long).
          if (main_objects.count(it->first) != 0u && it->second.stored != 0u
              && fill_now - it->second.stored <= kHoldFills) {
            ++it;
            continue;
          }
          if (main_objects.count(it->first) != 0u || it->second.stored == 0u
              || fill_now - it->second.stored > kHoldFills) {
            release(it->second.slot);
            it = g_smap_holds.erase(it);
            ++ended;
            continue;
          }
          if (smap_kept.size() + held_copies.size() >= kMaxShadowMapRecords) {
            ++over_cap;
            ++it;
            continue;
          }
          DrawRecord copy = it->second.record;
          copy.held = true;
          copy.hold_store = false;
          copy.hold_slot = static_cast<std::int32_t>(it->second.slot);
          copy.hold_first = it->second.first_stored;
          copy.frame = main_frame;
          copy.entry_changed = false;
          held_copies.push_back(copy);
          ++held_count;
          ++it;
        }
        for (const std::uint32_t i : check_copies) {
          if (smap_kept.size() + held_copies.size() >= kMaxShadowMapRecords) break;
          smap_kept.push_back(i);
          g_lamp_check_placed.fetch_add(1u, std::memory_order_relaxed);
        }
        const std::uint64_t seq = g_pool_seq.empty() ? 0u : g_pool_seq.back();
        for (const auto& copy : held_copies) {
          smap_kept.push_back(static_cast<std::uint32_t>(g_pool.size()));
          g_pool.push_back(copy);
          g_pool_seq.push_back(seq);
        }
        g_smap_candidates.fetch_add(candidates.size() + other_frame + in_main, std::memory_order_relaxed);
        g_smap_other_frame.fetch_add(other_frame, std::memory_order_relaxed);
        g_smap_in_main.fetch_add(in_main, std::memory_order_relaxed);
        g_smap_coarser.fetch_add(coarser, std::memory_order_relaxed);
        g_smap_over_cap.fetch_add(over_cap, std::memory_order_relaxed);
        g_smap_kept.fetch_add(smap_kept.size(), std::memory_order_relaxed);
        g_smap_frame_key_same.fetch_add(same_key, std::memory_order_relaxed);
        g_smap_held_back.fetch_add(held_count, std::memory_order_relaxed);
        g_smap_gone.fetch_add(ended, std::memory_order_relaxed);
        g_smap_started.fetch_add(started, std::memory_order_relaxed);
        g_smap_active.store(g_smap_holds.size(), std::memory_order_relaxed);
      }
    }
    fill_order.insert(fill_order.end(), smap_kept.begin(), smap_kept.end());
  }
  // RT glass (Dec 8 2026, the author's goal "all glass"): the game's refractive glass (the Eden Club's display tubes) is drawn
  // in the refraction pass after the SSR composite, so its draws arrive in this pool with the LAST frame's key: placed
  // (glass-only) with this view x the inverse of that frame's view, as the shadow-map objects (job flag bit 28).
  std::uint64_t glass_last_key = 0u;
  std::array<float, 16> glass_last_to_now = {};
  bool glass_last_ok = false;
  if (glass_fill) {
    std::uint64_t best_seq = 0u;
    for (const auto& [key, seq] : newest) {
      if (key != chosen && seq < chosen_seq && seq >= best_seq) {
        glass_last_key = key;
        best_seq = seq;
      }
    }
    std::array<float, 16> now_view = {};
    std::array<float, 16> last_view = {};
    if (glass_last_key != 0u && MainViewFor(chosen, &now_view) && MainViewFor(glass_last_key, &last_view)) {
      glass_last_to_now = MatMul(now_view, RigidInverse(last_view));
      glass_last_ok = true;
    }
  }
  // RT glass fog (second pass): the game's glass draws mostly use another descriptor set than the one the glass pass
  // binds (its transparent pass's; Eden Club front: ~62 of ~79 glass instances per fill). The bound set's b18[0] is
  // known to hold the fog volume only when a fog-reading glass draw of this frame used that set itself (the game's
  // shader read it there: the descriptor is written and valid). Then every fog-reading glass gets the fog (the frame
  // has one froxel fog volume); otherwise none does this fill.
  // Dec 9 2026 (steady fog): the fog volume comes from the set the game's own fog-reading glass draws of this frame used
  // (their b18[0], tracked from its descriptor writes), into DGI's own set; every fog-reading glass gets it.
  bool glass_fog_proven = false;
  if (glass_wanted && !glass_fill) {
    const std::lock_guard lock(g_fog_view_mutex);
    g_glass_fog_published = {};
  }
  if (glass_fill) {
    std::unordered_map<std::uint64_t, std::uint32_t> fog_sets;
    for (const auto& r : g_pool) {
      if ((r.glass_bits & 0x100u) != 0u && (r.state & kStateIbl) != 0u && r.set1 != 0u && !r.shadow_map
          && r.frame + 1u >= g_frame_serial) {
        ++fog_sets[r.set1];
      }
    }
    const std::lock_guard lock(g_fog_view_mutex);
    FogView best = {};
    std::uint32_t most = 0u;
    for (const auto& [set, draws] : fog_sets) {
      const auto found = g_fog_views.find(set);
      if (found != g_fog_views.end() && found->second.view != 0u && draws > most) {
        most = draws;
        best = found->second;
      }
    }
    g_glass_fog_published = best;
    g_glass_fog_published_us = NowUs();
    glass_fog_proven = best.view != 0u;
    if (glass_fog_proven) g_glass_fog_fills.fetch_add(1u, std::memory_order_relaxed);
  }
  const std::int64_t t_loop = NowUs();
  g_fill_us_pre.fetch_add(static_cast<std::uint64_t>(t_loop - t_after_resolve), std::memory_order_relaxed);
  for (const std::uint32_t pool_index : fill_order) {
    const auto& r = g_pool[pool_index];
    if (count >= kInstanceCapacity) break;
    if (glass_fill && r.glass_refract && !r.shadow_map) {
      // RT glass diagnostics (Dec 8 2026): where the refractive glass's draws go.
      ++glass_refract_seen;
      if (r.depth_key != main_key) ++glass_refract_other_depth;
      else if (r.matrix_buffer == 0u) ++glass_refract_no_matrix;
      else if (frame_key(r) == chosen) ++glass_refract_this_frame;
      else if (frame_key(r) != glass_last_key) ++glass_refract_other_key;
    }
    if ((!r.shadow_map && r.depth_key != main_key) || !r.has_transform || r.index_count < 3u || r.vertex_stride < 12u) {
      continue;
    }
    if (r.shadow_map && !smap_on) continue;
    // RT glass: what kind of glass-only instance this draw may become (0x08 alone; no other ray type sees it).
    //  - glass_last: the refractive glass from the last frame's tail (see above);
    //  - glass_layer: glass drawn without depth writes (into the game's transparency layer), left out of the scene before.
    bool glass_last = false;
    if (r.matrix_buffer != 0u && !r.shadow_map && frame_key(r) != chosen) {
      if (!(glass_fill && r.glass_refract && (r.state & kStateIbl) != 0u && frame_key(r) == glass_last_key
            && glass_last_key != 0u)) {
        continue;
      }
      if (!glass_last_ok) {
        ++glass_refract_no_view;
        continue;
      }
      glass_last = true;
    }
    if (r.frame + 1u < g_frame_serial) {
      ++sc.stats.stale_skipped;
      continue;
    }
    const bool glass_layer = (r.state & kStateNoDepthWrite) != 0u && (r.state & kStateDepthEqual) == 0u;
    // (The refractive glass drawn in this frame's main pass counts too: it writes an integer colour, so no blending.)
    if (glass_layer && !glass_last
        && !(glass_fill && !r.shadow_map && !r.held
             && (glass_all || GlassCandidateState(r.state) || (r.glass_refract && (r.state & kStateIbl) != 0u)))) {
      continue;  // see-through (and not glass)
    }
    const bool glass_only = glass_last || glass_layer;
    if (r.matrix_buffer == 0u && !r.has_view) continue;  // cloth without the camera's view
    ++used_records;
    // Moving meshes (characters, cloth) get new positions every frame, often at a new place in a
    // ring: one structure per object and index range, refit below with this frame's positions.
    bool dynamic = r.matrix_buffer == 0u || r.character_shader;
    if (!dynamic && r.skin_output) {
      const auto motion = sc.ranges.find(range_key(r));
      dynamic = motion != sc.ranges.end() && motion->second.moving;
    }
    // RT glass: a moving draw with a cut-out test (hair cards) is never glass; glass-only draws of the last frame are
    // static objects only (their placement uses that frame's matrix).
    if (glass_only && (((r.state & kStateAlphaTest) != 0u && dynamic) || (glass_last && dynamic)
                       || (!glass_all && !GlassMovingAllowed(r, dynamic)))) {
      continue;
    }
    if (drop_copies && r.matrix_buffer != 0u && (r.state & kStateDepthEqual) == 0u
        && equal_places.count(pass_key(r)) != 0u) {
      ++g_pass_copies.prepass;  // the main pass's copy (depth test EQUAL) is placed instead
      continue;
    }
    if (dynamic && r.matrix_buffer != 0u) {
      // Identity test: is this object's number (or matrix index) in this range also in the last fill?
      const std::uint64_t range = range_key(r);
      const std::uint64_t by_object = range ^ (static_cast<std::uint64_t>(r.object_index) * 0x9E3779B97F4A7C15ull);
      const std::uint64_t by_matrix = range ^ (static_cast<std::uint64_t>(r.matrix_index) * 0x632BE59BD9B4E019ull);
      if (identity_now_object.insert(by_object).second) {
        ++sc.stats.identity_records;
        if (sc.identity_last_object.count(by_object) != 0u) ++sc.stats.identity_kept_object;
      }
      if (identity_now_matrix.insert(by_matrix).second && sc.identity_last_matrix.count(by_matrix) != 0u) {
        ++sc.stats.identity_kept_matrix;
      }
      const std::uint64_t by_positions =
          range ^ (r.position_buffer * 0xD6E8FEB86659FD93ull) ^ (r.vertex_offset_bytes * 0x9E3779B97F4A7C15ull);
      if (sc.identity_now_positions.insert(by_positions).second
          && sc.identity_last_positions.count(by_positions) != 0u) {
        ++sc.stats.identity_kept_positions;
      }
    }
    const std::uint64_t moving_slot = dynamic ? dynamic_slot(r, object_identity(r)) : 0u;
    if (dynamic && r.matrix_buffer != 0u && moving_slot != 0u) ++sc.stats.identity_shared;
    const MeshKey key = dynamic ? MeshKey{0xD1A0000000000000ull ^ moving_slot, 0u,
                                          r.index_buffer, r.index_offset_bytes, r.index_count, r.vertex_stride}
                                : MeshKey{r.position_buffer, r.vertex_offset_bytes, r.index_buffer,
                                          r.index_offset_bytes, r.index_count, r.vertex_stride};
    std::uint32_t id;
    const auto found = sc.meshes.find(key);
    if (found != sc.meshes.end()) {
      id = found->second;
    } else {
      if (r.held) {  // a held copy's draw is old: never build a mesh from it (Dec 8 2026 bug skim)
        g_smap_held_no_build.fetch_add(1u, std::memory_order_relaxed);
        continue;
      }
      if (!can_build
          || to_build.size() >= ((sc.boost_fills != 0u && !sc.slow_frame) ? kMaxBuildsPerFill * 5u : kMaxBuildsPerFill)) {
        ++sc.stats.fill_skipped_budget;
        continue;
      }
      if (r.entry_changed) continue;  // never build a mesh (static or moving) from a changed entry
      SceneBlas blas;
      int why = kRejectNone;
      if (!MakeBlasJob(device, r, dynamic, &blas.job, &why)) {
        ++sc.stats.rejected;
        ++sc.stats.rejected_why[static_cast<std::size_t>(std::clamp(why, 0, kRejectCount - 1))];
        continue;
      }
      blas.dynamic = blas.job.dynamic;
      if (blas.job.sizes.buildScratchSize > kBuildScratchBytes) {
        ++sc.stats.fill_skipped_budget;
        continue;
      }
      if (!PoolAllocate(device, sc.index_pool, static_cast<std::uint64_t>(blas.job.range.primitiveCount) * 12u,
                        &blas.indices)) {
        ++sc.stats.no_room;
        no_room = true;
        continue;
      }
      if (!PoolAllocate(device, sc.structures, blas.job.sizes.accelerationStructureSize, &blas.storage)) {
        PoolFree(sc.index_pool, blas.indices);
        ++sc.stats.no_room;
        no_room = true;
        continue;
      }
      blas.job.geometry.geometry.triangles.indexData.deviceAddress = BlockAddress(sc.index_pool, blas.indices);
      const auto& chunk = sc.structures.chunks[blas.storage.chunk];
      VkAccelerationStructureCreateInfoKHR create = {};
      create.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
      create.buffer = chunk.buffer.buffer;
      create.offset = chunk.base + blas.storage.offset;
      create.size = blas.job.sizes.accelerationStructureSize;
      create.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
      if (g_vk.create_as(device, &create, nullptr, &blas.handle) != VK_SUCCESS) {
        PoolFree(sc.index_pool, blas.indices);
        PoolFree(sc.structures, blas.storage);
        continue;
      }
      VkAccelerationStructureDeviceAddressInfoKHR address = {};
      address.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR;
      address.accelerationStructure = blas.handle;
      blas.address = g_vk.as_address(device, &address);
      blas.key = key;
      blas.alive = true;
      blas.vs_hash = r.vs_hash;
      blas.state = r.state;
      blas.identity = object_identity(r);
      blas.built_fill = sc.fill_serial;
      blas.last_refit_fill = sc.fill_serial;
      blas.needs_rebuild = dynamic;  // one rebuild at first use (it may predate this frame's skinning)
      if (!sc.free_ids.empty()) {
        id = sc.free_ids.back();
        sc.free_ids.pop_back();
        sc.blas[id] = blas;
      } else {
        id = static_cast<std::uint32_t>(sc.blas.size());
        sc.blas.push_back(blas);
      }
      sc.meshes.emplace(key, id);
      if (id < sc.mover_distance.size()) sc.mover_distance[id] = {-1.f, 0u};  // a reused id: no old distance
      if (!dynamic) NoteBufferMesh(r.position_buffer, id);
      NoteBufferMesh(r.index_buffer, id);
      to_build.push_back(id);
      building.insert(id);
      if (dynamic) {
        ++sc.stats.dynamic_created;
      } else {
        ++sc.stats.static_created;
        if (sc.stats.new_static_shaders.size() < 256u || sc.stats.new_static_shaders.count(r.vs_hash) != 0u) {
          ++sc.stats.new_static_shaders[r.vs_hash];
        }
      }
    }
    auto& blas = sc.blas[id];
    const bool building_now = !blas.built && building.count(id) != 0u;
    if (!blas.built && !building_now) continue;
    if (r.held && blas.dynamic) continue;  // held copies are static meshes only
    // Instance transform: the object's matrix (read on the GPU), or the camera's view (cloth).
    VkDeviceAddress matrix_address = 0u;
    bool held_now = r.held;         // Dec 10 2026: may become true below (placed from its hold slot)
    bool store_now = r.hold_store;
    if (r.held) matrix_address = r.hold_first;  // the instance pass reads the slot; this is its first valid fill
    if (r.matrix_buffer != 0u && !r.held) {  // a held copy's matrix is old: the instance pass reads its hold slot
      // Nearly every record uses the same matrices buffer: looked up once per fill, not per record.
      if (r.matrix_buffer != matrix_memo_buffer) {
        matrix_memo_buffer = r.matrix_buffer;
        matrix_memo = GameBufferWithAddress(device, r.matrix_buffer);
      }
      if (!matrix_memo.has_value() || !matrix_memo->addressable || matrix_memo->address == 0u
          || r.matrix_offset_bytes + 64u > matrix_memo->size) {
        // Dec 10 2026 (flicker review): a shadow-map object whose hold was refreshed this fill skipped the held-copy
        // list; with its matrix unreadable it would vanish for the fill. Placed from its hold slot instead when that
        // slot was written (the instance pass checks the slot's age).
        const auto hold = r.shadow_map && r.hold_store && r.hold_slot >= 0 ? g_smap_holds.find(r.object_index)
                                                                           : g_smap_holds.end();
        if (hold == g_smap_holds.end() || hold->second.stored == 0u || blas.dynamic
            || hold->second.slot != static_cast<std::uint32_t>(r.hold_slot)) {
          continue;
        }
        held_now = true;
        store_now = false;
        matrix_address = hold->second.first_stored;
      } else {
        matrix_address = matrix_memo->address + r.matrix_offset_bytes;
      }
    }
    // The same mesh drawn twice in the same place (depth prepass and main pass) is one instance.
    std::uint64_t place = (static_cast<std::uint64_t>(id) << 40u) ^ matrix_address;
    if (r.matrix_buffer == 0u) {
      std::uint32_t view_bits = 0u;
      std::memcpy(&view_bits, &r.view[12], 4u);
      place ^= 0xC107000000000000ull ^ view_bits;
    }
    // RTAO probe 3 (Dec 2): the main pass draws the depth prepass's triangles again (same matrix, same index
    // buffer, offset and count, another vertex range; depth test EQUAL): ~40 % of the placed objects were such
    // copies, overlapping exactly (NVIDIA: overlapping instances cost every ray in the overlap). One instance
    // per matrix and index range for static meshes: the first placed (the prepass's). RtPocPassCopies=1 keeps
    // both, as before.
    // Shadow-map objects: one instance per object (its hold slot, or its matrix); never merged with main-view draws.
    if (r.shadow_map && r.hold_slot >= 0) place ^= 0x5A0D000000000000ull ^ static_cast<std::uint64_t>(r.hold_slot);
    const bool pass_place = drop_copies && r.matrix_buffer != 0u && !r.shadow_map;
    if (pass_place) place = pass_key(r);
    const bool probe_late = probe_ao_seq != 0u && g_pool_seq[static_cast<std::size_t>(&r - g_pool.data())] > probe_ao_seq;
    if (const auto [kept, inserted] = placed.try_emplace(place, pending.size()); !inserted) {
      // RT sun shadows: a dropped copy that discards (a prepass with the alpha test) makes the kept one alpha-tested.
      if ((r.state & kStateAlphaTest) != 0u && kept->second < pending.size()) {
        pending[kept->second].instance.mask &= static_cast<std::uint8_t>(~(kMaskOpaqueStatic | kMaskOpaqueMoving));
      }
      // See-through leaves: the dropped copy's cut-out test (the prepass's), with the kept one's index copy (same
      // index range).
      // RT review 3 (Dec 9 2026): only for the set the trace binds (bound_set 0 = no entries; it was "any set" and the
      // first duplicate re-seeded the fill's set with its own).
      if (r.leaf_bits != 0u && kept->second < pending.size() && pending[kept->second].leaf[6] == 0u
          && cut_set != 0u && r.set1 == cut_set && (cut_set == bound_set || pending[kept->second].leaf[11] == 0u)) {
        auto& kept_one = pending[kept->second];
        const auto& kept_blas = sc.blas[kept_one.mesh];
        if (kept_blas.indices.size != 0u
            && LeafEntry(device, r, BlockAddress(sc.index_pool, kept_blas.indices), cut_leaf_counts, &kept_one.leaf)) {
          kept_one.instance.flags |= VK_GEOMETRY_INSTANCE_FORCE_NO_OPAQUE_BIT_KHR;
          leaf_matched = true;
        }
      }
      ++sc.stats.fill_duplicates;
      if (pass_place) ++(blas.dynamic ? g_pass_copies.moving_copies : g_pass_copies.static_copies);
      if (probe_ao_seq != 0u) ++(probe_late ? g_ao_probe.window.late_duplicates : g_ao_probe.window.early_duplicates);
      continue;
    }
    if (probe_ao_seq != 0u) {
      // RTAO probe 2 (log only): placed from a draw submitted by the AO submit, or only later.
      const std::uint64_t object = r.matrix_buffer != 0u ? (r.matrix_buffer * 0x9E3779B97F4A7C15ull) ^ r.object_index : 0u;
      const ProbeMesh mesh = {r.index_buffer, r.index_offset_bytes, r.position_buffer, r.vertex_offset_bytes,
                              r.index_count, r.vertex_stride, r.state};
      if (!probe_late) {
        ++g_ao_probe.window.early;
        if ((r.state & kStateDepthEqual) != 0u) ++g_ao_probe.window.early_equal;
        if (object != 0u) probe_early_objects.insert(object);
        if (matrix_address != 0u) {
          probe_early_matrices.insert(matrix_address);
          probe_early_meshes[matrix_address].push_back(mesh);
        }
      } else {
        ++g_ao_probe.window.late;
        if ((r.state & kStateDepthEqual) != 0u) ++g_ao_probe.window.late_equal;
        probe_late_objects.push_back({object, matrix_address, r.vs_hash, blas.dynamic, mesh});
      }
    }
    VkAccelerationStructureInstanceKHR instance = {};
    if (r.matrix_buffer == 0u) {
      for (std::size_t row = 0u; row < 3u; ++row) {
        for (std::size_t column = 0u; column < 4u; ++column) instance.transform.matrix[row][column] = r.view[column * 4u + row];
      }
    } else {
      instance.transform.matrix[0][0] = 1.f;
      instance.transform.matrix[1][1] = 1.f;
      instance.transform.matrix[2][2] = 1.f;
    }
    instance.instanceCustomIndex = count & 0xFFFFFFu;  // set again after sorting
    instance.mask = blas.dynamic ? 0x02u : (0x01u | kMaskPlacedStatic);  // F9 probe: rays can leave out either kind
    bool alpha_tested = (r.state & kStateAlphaTest) != 0u;
    if (!alpha_tested && (r.state & kStateDepthEqual) != 0u && alpha_ranges.count(range_of(r)) != 0u) {
      alpha_tested = true;  // the main pass's copy of an alpha-tested prepass draw (see alpha_ranges)
      ++alpha_from_prepass;
    }
    // Dec 8 2026 (the author, Plaza glass roof, marks 8 and 9: "the sun goes through the glass" in the game, but with RT
    // sun shadows on the area under it was dark): see-through draws (blending on, or no depth write outside a depth-
    // equal main pass: glass, haze, decals) never block the sun and never count toward a mesh being solid.
    const bool see_through = SeeThrough(r.state);
    if (see_through) ++see_through_placed;
    // Remembered copies of solid meshes cast RT sun shadows (Dec 7 2026; the author: "shadows disappear and reappear
    // depending on the direction the camera is pointing": trees off screen are only remembered copies, mask 0x01, which
    // the shadow rays (0x10) never hit). The mesh's alive entry says whether it is solid (bit 1).
    if (!blas.dynamic && id < kGhostIds && !see_through && !r.shadow_map && !glass_only) {
      const bool was_solid = BlasSolid(blas);
      if (alpha_tested) {
        if (blas.seen_alpha < 0xFFFFu) ++blas.seen_alpha;
      } else {
        if (blas.seen_opaque < 0xFFFFu) ++blas.seen_opaque;
      }
      if (BlasSolid(blas) != was_solid) SetAliveAddress(id);
    }
    // Dec 8 2026 (the author: tree branches' shadows still pop a little): a solid mesh drawn dithered while it fades between
    // levels of detail was left out of the shadow rays for those frames (and its remembered copy too: it was placed),
    // so its shadow dropped out during every fade. A mesh that is solid by its counts stays solid through a fade.
    if (!see_through && !glass_only && (!alpha_tested || (!blas.dynamic && id < kGhostIds && BlasSolid(blas)))) {
      instance.mask |= blas.dynamic ? kMaskOpaqueMoving : kMaskOpaqueStatic;
    }
    if (r.shadow_map) {
      // Native RT step 1: reflection rays only; the GPU multiplies its pass-space matrix by this (pass view -> main view).
      instance.mask = kMaskShadowMap;
      const std::array<float, 16> to_main = MatMul(fill_main_view, r.pass_inv_view);
      for (std::size_t row = 0u; row < 3u; ++row) {
        for (std::size_t column = 0u; column < 4u; ++column) instance.transform.matrix[row][column] = to_main[column * 4u + row];
      }
      g_smap_placed.fetch_add(1u, std::memory_order_relaxed);
    }
    // Facing culling allowed (Dec 5 2026): only RTAO's rays ask for it (back faces skipped in hardware, detroit_ao_rt
    // AoRayFlags); every other ray type hits both sides as before.
    instance.flags = 0u;
    // See-through leaves (Dec 8 2026): with a table entry the instance is non-opaque; only the reflection trace's
    // rays (no Opaque flag) see that, every other ray type still forces opaque.
    std::array<std::uint32_t, 16> leaf = {};
    std::array<std::uint32_t, 4> glass_normals = {};  // RT glass smooth normals (GlassEntry)
    std::array<std::uint32_t, 4> material_row = {};   // Dec 10 2026: the UV tiling of its base colour (PendingInstance)
    std::array<std::uint32_t, 8> brdf_row = {};       // Dec 10 2026 (RtPocBrdf): its roughness / metal reads
    // The draw with the leaf data: this one, or the dropped prepass at the same place (Dec 8 2026).
    const DrawRecord* lr = &r;
    if (r.leaf_bits == 0u && r.matrix_buffer != 0u && !r.shadow_map && !leaf_by_place.empty()) {
      const auto pre = leaf_by_place.find(pass_key(r));
      if (pre != leaf_by_place.end() && pre->second->index_count == r.index_count
          && pre->second->index_offset_bytes == r.index_offset_bytes) {
        lr = pre->second;
      }
    }
    // Dec 9 2026: else by index range + object number (the prepass with another matrix buffer).
    if (lr == &r && r.leaf_bits == 0u && !r.shadow_map && !leaf_by_range.empty()) {
      const auto pre = leaf_by_range.find(leaf_range_key(r));
      if (pre != leaf_by_range.end() && pre->second->index_count == r.index_count
          && pre->second->index_offset_bytes == r.index_offset_bytes
          && pre->second->index_buffer == r.index_buffer) {
        lr = pre->second;
        ++leaf_by_range_hits;
      }
    }
    // One bindless set per fill (the trace binds one): draws recorded with another set stay opaque (counted).
    // Dec 9 2026 (leaves never placed since Dec 8 evening; park: 0 of ~900 leaf draws in the bound set): the cut-out
    // data comes from the depth prepass, which draws with a third bindless set; the main pass's copy at the same place
    // (same index range) draws with the bound one. The entry then takes the prepass's UV stream and cut-out rule (not set
    // dependent) with the main copy's material number, which is valid in the bound set (the same object's material).
    DrawRecord merged_leaf;
    if (lr != &r && lr->leaf_bits != 0u && cut_set != 0u && lr->set1 != cut_set && r.set1 == cut_set) {
      merged_leaf = *lr;
      merged_leaf.set1 = r.set1;
      merged_leaf.set1_layout = r.set1_layout;
      merged_leaf.indices.v[1] = r.indices.material();
      lr = &merged_leaf;
      ++leaf_merged;
    }
    if (lr->leaf_bits != 0u && cut_set != 0u && lr->set1 != cut_set) {
      ++leaf_other_set;
      if (leaf_next_set == 0u) {
        leaf_next_set = lr->set1;
        leaf_next_layout = lr->set1_layout;
      }
    } else if (lr->leaf_bits != 0u && blas.indices.size != 0u && cut_set != 0u
               && LeafEntry(device, *lr, BlockAddress(sc.index_pool, blas.indices), cut_leaf_counts, &leaf)) {
      instance.flags |= VK_GEOMETRY_INSTANCE_FORCE_NO_OPAQUE_BIT_KHR;
      leaf_matched = true;
    }
    // Native RT step 2: the base colour texture (this draw's, or for a shadow-map instance its mesh's from the main
    // view). Read with the fill's bound set and its layout's bounds (RT review 3: never another set).
    // Dec 9 2026: a leaf entry of the cut-out set (set 5) keeps its material number in that set: no material entry on top
    // (the material read would use it in set 4).
    const bool leaf_from_cut = (leaf[6] & kLeafValid) != 0u && cut_set != bound_set;
    if (MaterialsWanted() && blas.indices.size != 0u && bound_layout != 0u && !leaf_from_cut) {
      MaterialSource src;
      bool own = false;
      bool via_same_set = false;  // Dec 11 2026: the material came from the mesh under the same bound set
      bool via_alt = false;       // Dec 11 2026: ... from an earlier fill's draw in the set now bound (alt_*)
      std::uint32_t src_kind = 0u;  // Dec 11 2026 (log): 1 its draw, 2 confirmed, 3 same set, 4 trusted, 5 alt
      // Dec 11 2026: this draw's own material under its own set, for a later fill that binds that set (see alt_set).
      if (!r.shadow_map && !r.held && r.albedo_bits != 0u && r.set1 != 0u && r.depth_key == main_key
          && r.frame + 1u >= g_frame_serial) {
        if (blas.alt_fill != sc.fill_serial || blas.alt_set != r.set1) {
          if (blas.alt_fill != sc.fill_serial && blas.alt_fill != 0u) {
            // Dec 13 2026: the previous fill's alt_* kept (see SceneBlas::prev_alt_set) before this fill's replace it.
            blas.prev_alt_set = blas.alt_set;
            blas.prev_alt_fill = blas.alt_fill;
            blas.prev_alt_albedo_bits = blas.alt_albedo_bits;
            blas.prev_alt_uv_buffer = blas.alt_uv_buffer;
            blas.prev_alt_uv_offset = blas.alt_uv_offset;
            blas.prev_alt_uv_stride = blas.alt_uv_stride;
            blas.prev_alt_material = blas.alt_material;
            blas.prev_alt_uv_scale = blas.alt_uv_scale;
            blas.prev_alt_brdf_row = blas.alt_brdf_row;
            blas.prev_alt_object = blas.alt_object;
            blas.prev_alt_object_multi = blas.alt_object_multi;
          }
          blas.alt_set = r.set1;
          blas.alt_fill = sc.fill_serial;
          blas.alt_albedo_bits = r.albedo_bits;
          blas.alt_uv_buffer = r.albedo_uv_buffer;
          blas.alt_uv_offset = r.albedo_uv_offset_bytes;
          blas.alt_uv_stride = r.albedo_uv_stride;
          blas.alt_material = r.indices.material();
          blas.alt_uv_scale = r.albedo_uv_scale;
          blas.alt_brdf_row = r.brdf_row;
          blas.alt_object = r.object_index;
          blas.alt_object_multi = r.object_index >= 65536u;
        } else if (blas.alt_object != r.object_index) {
          blas.alt_object_multi = true;
        }
      }
      const bool alt_now_ok = bound_set != 0u && blas.alt_set == bound_set && blas.alt_fill != sc.fill_serial
                              && sc.fill_serial - blas.alt_fill <= 2u && blas.alt_albedo_bits != 0u;
      // Dec 13 2026: or the previous fill's (this fill's draws already replaced alt_* above).
      const bool alt_prev_ok = !alt_now_ok && bound_set != 0u && blas.prev_alt_set == bound_set
                               && blas.prev_alt_fill != sc.fill_serial && sc.fill_serial - blas.prev_alt_fill <= 2u
                               && blas.prev_alt_albedo_bits != 0u && g_prev_alt_live.load(std::memory_order_relaxed) != 0;
      const bool alt_ok = alt_now_ok || alt_prev_ok;
      if (!r.shadow_map && r.albedo_bits != 0u && r.set1 == bound_set) {
        src = {r.albedo_bits, r.albedo_uv_buffer, r.albedo_uv_offset_bytes, r.albedo_uv_stride, r.indices.material(),
               r.albedo_uv_scale, r.brdf_row};
        own = true;
        src_kind = 1u;
      } else if (blas.material_albedo_bits != 0u) {
        // Dec 10 2026: and only when this frame's draws read the same texture word from that material number (the
        // game rebuilds its sets each frame in some levels, so a number can name another kind of material now).
        // Dec 10 2026 (flicker review: off-screen objects flipped material <-> memory as on-screen objects sharing
        // their material number came and went): a number confirmed within the last kMaterialTrustFills fills is kept
        // while no draw of this frame contradicts it (the same number with another texture word); only a
        // contradiction, or no confirmation for that long, drops it.
        constexpr std::uint64_t kMaterialTrustFills = 60u;
        const auto resident = resident_materials.find(blas.material_index);
        const bool confirmed =
            resident != resident_materials.end() && resident->second == (blas.material_albedo_bits & 255u);
        const bool contradicted = resident != resident_materials.end() && !confirmed;
        if (confirmed) blas.material_verified = sc.fill_serial;
        // Dec 11 2026 (materials flicker, auto test matflicker-probe: every failing material read was "its mesh's from
        // another draw", e.g. word 18 of a 12-word buffer): on a fill binding a set no draw of this frame used (the
        // last present's), nothing can contradict a number, and a number verified in another set names another
        // material here. Then only a number taken under this very set is trusted (test builds' "trustguard=0": as before).
        // Dec 11 2026 (second run: pops remained on this / last / this frames; with Wider Culling some of this frame's
        // draws can use the last present's set too): the record's own bound kind decides (ring entry of this slot's
        // record: kind 1 = the last present's set).
        const std::uint32_t ring = g_bound_kind_ring[slot.record & 63u].load(std::memory_order_relaxed);
        const bool bound_last = (ring >> 2u) == (slot.record & 0x3FFFFFFFu) && (ring & 3u) == 1u;
        const bool trust_set_ok = (slot_set_used && !bound_last) || blas.material_set == bound_set
                                  || g_trust_guard_live.load(std::memory_order_relaxed) == 0;
        const bool trusted = trust_set_ok && !contradicted && !resident_materials.empty() && blas.material_verified != 0u
                             && sc.fill_serial - blas.material_verified <= kMaterialTrustFills;
        // Dec 11 2026 (the author: Wider Culling makes reflections flicker; pop lines with it on: mostly this / last /
        // this, i.e. a frame binding the LAST present's set because this present's was published after the record;
        // Wider Culling's extra draws make that more frequent): such a frame accepted no material (its records are in
        // this present's set), so objects behind the camera, which have nothing but their material, lost it every
        // other frame. A material taken under exactly the bound set is valid in it: kept while recent.
        // Only from the last two fills: a set handle the game frees and reuses later could hold other materials.
        // Dec 11 2026 (per-source counter, auto test oob-source: this path gave 120,000-4,200,000 out-of-bounds reads per
        // 5 s, every other source a few thousand): the game reuses a set handle with new contents, so the same handle is
        // not the same set. Also the same allocation serial (test builds' "sameserial=0": as before).
        const bool same_set = blas.material_set != 0u && blas.material_set == bound_set && blas.material_verified != 0u
                              && sc.fill_serial - blas.material_verified <= 2u
                              && (blas.material_set_serial == bound_serial
                                  || g_same_serial_live.load(std::memory_order_relaxed) == 0);
        via_same_set = same_set && !confirmed && !trusted;
        if (confirmed || trusted || same_set) {
          src_kind = confirmed ? 2u : (trusted ? 4u : 3u);
          src = {blas.material_albedo_bits, blas.material_uv_buffer, blas.material_uv_offset, blas.material_uv_stride,
                 blas.material_index, blas.material_uv_scale, blas.material_brdf_row};
        } else if (!alt_ok) {
          ++mat_not_resident;
        }
      }
      if (src.albedo_bits == 0u && alt_ok) {
        src = alt_prev_ok ? MaterialSource{blas.prev_alt_albedo_bits, blas.prev_alt_uv_buffer, blas.prev_alt_uv_offset,
                                           blas.prev_alt_uv_stride, blas.prev_alt_material, blas.prev_alt_uv_scale,
                                           blas.prev_alt_brdf_row}
                          : MaterialSource{blas.alt_albedo_bits, blas.alt_uv_buffer, blas.alt_uv_offset,
                                           blas.alt_uv_stride, blas.alt_material, blas.alt_uv_scale, blas.alt_brdf_row};
        via_alt = true;
        src_kind = 5u;
      }
      if (src.albedo_bits == 0u) {
        ++mat_no_source;
      } else {
        const std::uint64_t counts = bound_leaf_counts;  // bug skim item 5: clamped to the set's own count
        // RT review 6 (Dec 9 2026): the object number (the game's GI zone at the hit) only for this frame's main-view
        // draws in the bound set; the set's object slot of anything else may be stale or empty.
        const bool object_ok = !r.shadow_map && !r.held && r.set1 == bound_set && r.depth_key == main_key
                               && r.frame + 1u >= g_frame_serial;
        if (!object_ok) ++mat_no_object;
        const std::int64_t t_mat = NowUs();
        const bool mat_ok =
            MaterialEntry(device, src, r, BlockAddress(sc.index_pool, blas.indices), counts, object_ok, &leaf);
        g_fill_us_material.fetch_add(static_cast<std::uint64_t>(NowUs() - t_mat), std::memory_order_relaxed);
        if (mat_ok) {
          ++mat_entries;
          // Dec 11 2026 (Wider Culling flicker: on frames binding the last present's set the game's GI was found 0 times,
          // as no draw gave an object number): the mesh's object number from the fill that took its material under
          // this set, when exactly one object drew the mesh then. MaterialEntry's rule (bits 8-23, bit 26 valid).
          if (own && object_ok && r.object_index < 65536u) {
            if (blas.material_object_fill != sc.fill_serial) {
              blas.material_object_fill = sc.fill_serial;
              blas.material_object = r.object_index;
              blas.material_object_multi = false;
            } else if (blas.material_object != r.object_index) {
              blas.material_object_multi = true;
            }
          } else if (via_same_set && !object_ok && !r.held && !blas.material_object_multi
                     && blas.material_object_fill != 0u && sc.fill_serial - blas.material_object_fill <= 2u) {
            leaf[11] = (leaf[11] & ~0x00FFFF00u) | (blas.material_object << 8u) | (1u << 26u);
          } else if (via_alt && !object_ok && !r.held
                     && !(alt_prev_ok ? blas.prev_alt_object_multi : blas.alt_object_multi)) {
            leaf[11] = (leaf[11] & ~0x00FFFF00u) | ((alt_prev_ok ? blas.prev_alt_object : blas.alt_object) << 8u)
                       | (1u << 26u);
          }
          // Dec 11 2026 (S2): the mesh's texture-number cache slot in bits 8-31 (the trace stores the number its own draw
          // gives and later fills that reuse a cached material number read it there, not from the game's rewritten set).
          if (blas.tex_cache_slot == 0u) {
            blas.tex_cache_slot = 1u + g_tex_cache_next.fetch_add(1u, std::memory_order_relaxed) % (kMeshTexSlots - 1u);
          }
          material_row[3] = src_kind | (blas.tex_cache_slot << 8u);  // where the material came from (Dec 11 2026: 1 its draw, 2 confirmed, 3 same set, 4 trusted, 5 alt; log)
          if (src.uv_scale[0] != 1.f || src.uv_scale[1] != 1.f) {
            std::memcpy(&material_row[0], &src.uv_scale[0], 4u);
            std::memcpy(&material_row[1], &src.uv_scale[1], 4u);
            material_row[2] = 1u;
            ++mat_scaled;
          }
          if (brdf_wanted && src.brdf_row[0] != 0u) {
            brdf_row = src.brdf_row;
            brdf_row[3] = 1u + static_cast<std::uint32_t>(std::clamp(g_brdf_view_live.load(std::memory_order_relaxed), 0, 2));
            ++mat_brdf;
          }
          if (own) {
            blas.material_brdf_row = src.brdf_row;
            blas.material_uv_scale = src.uv_scale;
            blas.material_albedo_bits = src.albedo_bits;
            blas.material_uv_buffer = src.uv_buffer;
            blas.material_uv_offset = src.uv_offset_bytes;
            blas.material_uv_stride = src.uv_stride;
            blas.material_index = src.material;
            blas.material_verified = sc.fill_serial;
            blas.material_set = bound_set;
            blas.material_set_serial = bound_serial;
            leaf_matched = true;
          } else {
            ++mat_from_mesh;
          }
        } else {
          ++mat_unusable;
        }
      }
    }
    // RT glass (Dec 8 2026): this frame's glass on screen (not held, remembered or shadow-map copies; not skinned
    // meshes: eyes, hair and clothing layers). It keeps its usual bits; 0x08 lets the glass pass's camera rays find it.
    // Its positions (and object number) go into the table for the hit's normal and scene zone.
    // Dec 8 2026 second pass ("all glass"): glass with a cut-out test (its cut-out parts are skipped by the camera rays'
    // leaf test) and moving glass (car windows; only moving CUT-OUT draws, hair, stay out) count too; glass drawn
    // without depth writes and the refractive glass of the last frame are glass-only instances (0x08 alone).
    bool glass_here = false;
    // The refractive glass drawn in the main pass (the Eden Club's tubes arrive with this frame's key, Dec 8 2026
    // test): solid in the scene as before (its usual bits), plus 0x08.
    const bool refract_here = r.glass_refract && (r.state & kStateIbl) != 0u;
    if (glass_fill && (see_through || glass_last || refract_here) && !r.shadow_map && !r.held) {
      ++glass_seen;
      if (glass_last || (refract_here && GlassMovingAllowed(r, blas.dynamic))) {
        glass_here = true;
        if (!glass_last) ++glass_refract_in_main;
      } else if (glass_all) {
        glass_here = !(alpha_tested && blas.dynamic);
      } else if ((r.state & kStateIbl) == 0u) {
        ++glass_no_ibl;
        if (r.ps_hash != 0u) {
          const std::lock_guard lock(g_glass_no_ibl_mutex);
          if (g_glass_no_ibl_shaders.size() < 512u || g_glass_no_ibl_shaders.count(r.ps_hash) != 0u) {
            auto& m = g_glass_no_ibl_shaders[r.ps_hash];
            ++m[0];
            if ((r.state & kStateBlendOne) != 0u) ++m[1];
            else if ((r.state & kStateBlendAlpha) != 0u) ++m[2];
            else if ((r.state & kStateBlend) != 0u) ++m[3];
            else ++m[4];
            if (blas.dynamic) ++m[5];
          }
        }
      } else if (alpha_tested && blas.dynamic) {
        ++glass_cut_out;
      } else if (!GlassMovingAllowed(r, blas.dynamic)) {
        ++glass_moving_character;  // hair, eyes, clothes (the author, Dec 8: hair and eyes showed as glass)
      } else if ((r.state & (kStateBlendOne | kStateBlendAlpha)) == 0u) {
        ++glass_other_blend;
      } else {
        glass_here = GlassCandidateState(r.state);
      }
    }
    if (glass_fill && (blas.dynamic || IsCharacter(r)) && (see_through || refract_here) && !r.shadow_map && !r.held
        && (r.state & kStateIbl) != 0u && !(alpha_tested && blas.dynamic)) {
      const std::lock_guard lock(g_glass_moving_mutex);
      if (g_glass_moving_meshes.size() < 256u || g_glass_moving_meshes.count(r.vs_hash) != 0u) {
        auto& m = g_glass_moving_meshes[r.vs_hash];
        ++m[0];
        if (r.cloth) ++m[1];
        if (r.character_shader) ++m[2];
        if (r.skin_output) ++m[3];
        if ((r.state & kStateBlendAlpha) != 0u) ++m[4];
        if (!glass_here) ++m[5];
      }
    }
    if (glass_only) {
      // Never seen by another ray type (they all leave 0x08 out); a glass-only draw that is not glass is not placed.
      instance.mask = glass_here ? kMaskGlass : 0u;
      if (glass_layer) ++glass_layer_only;
    }
    if (glass_last) {
      // The refractive glass of the last frame: the GPU multiplies its matrix (that frame's view) by this.
      for (std::size_t row = 0u; row < 3u; ++row) {
        for (std::size_t column = 0u; column < 4u; ++column) {
          instance.transform.matrix[row][column] = glass_last_to_now[column * 4u + row];
        }
      }
      ++glass_refract_placed;
    }
    if (glass_here) {
      instance.mask |= kMaskGlass;
      ++glass_placed;
      if (blas.dynamic) {
        ++glass_moving;
        if (r.skin_output) ++glass_moving_skin;
        if (r.matrix_buffer == 0u) ++glass_moving_camera;
      }
      if (alpha_tested) ++glass_cut_out_placed;
      // The refractive glass writes its whole result (scene behind + its reflection) unscaled: as premultiplied glass.
      const bool alpha_blended = !glass_last && (r.state & kStateBlendAlpha) != 0u;
      if (alpha_blended) ++glass_alpha_blend;
      if (blas.indices.size != 0u) {
        // RT review 5: the counts of the bound set's layout, and only for a draw that used that set, or (DFG, Dec 9)
        // whose set holds the same view at b12[5] as the bound set (the LUT then reads the same through either).
        const bool same_set = bound_set != 0u && r.set1 == bound_set;
        bool dfg_ok = same_set;
        {
          const std::lock_guard lock(g_fog_view_mutex);
          const auto own_view = g_dfg_views.find(r.set1);
          if (!same_set && bound_set != 0u) {
            const auto bound_view = g_dfg_views.find(bound_set);
            dfg_ok = bound_view != g_dfg_views.end() && own_view != g_dfg_views.end() && bound_view->second.view != 0u
                     && bound_view->second.view == own_view->second.view;
            if (dfg_ok) ++glass_dfg_shared;
          }
          // Dec 9 2026: publish this glass draw's own DFG LUT (the first of the fill with one): the glass pass reads
          // DGI's copy of it (sssr_runtime CopyGlassDfg), whatever set 4 is.
          if (!glass_dfg_this_fill && own_view != g_dfg_views.end() && own_view->second.view != 0u
              && own_view->second.sampler != 0u) {
            g_glass_dfg_published = own_view->second;
            g_glass_dfg_published_us = NowUs();
            glass_dfg_this_fill = true;
          }
        }
        if (!same_set) ++glass_other_set;
        const std::uint64_t counts = dfg_ok ? bound_leaf_counts : 0u;  // bug skim item 5: clamped
        // Fog where this fill proved the bound set's fog volume (glass_fog_proven above).
        const bool fog_ok = glass_fog_proven;
        if ((r.glass_bits & 0x100u) != 0u) {
          if (fog_ok) ++glass_fog_instances;
          else ++glass_fog_other_set;
        }
        if ((r.glass_bits & 0xFFu) != 0u) ++glass_material_instances;
        if (GlassEntry(device, r, BlockAddress(sc.index_pool, blas.indices), counts, alpha_blended, fog_ok, same_set,
                       dfg_ok, &leaf,
                       glass_warm ? &glass_normals : nullptr)) {
          ++glass_entries;
          if (glass_normals[3] != 0u) ++glass_smooth;
        }
      }
    }
    instance.accelerationStructureReference = blas.address;
    blas.last_used = sc.fill_serial;
    if ((blas.slot_refs & (1u << slot_index)) == 0u) {
      blas.slot_refs = static_cast<std::uint8_t>(blas.slot_refs | (1u << slot_index));
      slot.ids.push_back(id);
    }
    // Ghost scenery: a static mesh with an object matrix may be kept after it leaves the view.
    const std::uint32_t flags =
        glass_last ? 0x10000000u  // RT glass: multiply by the CPU transform (detroit_rt_scene_instances), no ghost
        : glass_only ? 0u        // RT glass: glass-only instances are never remembered
        : (!blas.dynamic && matrix_address != 0u && id < kGhostIds && !r.shadow_map) ? (0x80000000u | (id & 0xFFFFFFu))
        : (r.shadow_map && r.hold_slot >= 0 && !blas.dynamic)
            // Native RT step 1 hold (detroit_rt_scene_instances): bit 29 placed from the slot, bit 30 stored to it.
            // Dec 10 2026 (flicker review): bits 12-25 = the mesh id, so the instance pass notes its spot and a
            // remembered copy of the same object (another level of detail) is not placed over it (ghost append).
            ? ((held_now ? 0x20000000u : 0x40000000u) | (static_cast<std::uint32_t>(r.hold_slot) & 4095u)
               | (id < kGhostIds ? (id & 0x3FFFu) << 12u : 0u))
            : 0u;
    // Dec 10 2026 (flicker review): not in a fill whose camera disagreed with the game's (the instance pass skips the
    // store then: ghosts_on bit 8, set below from the same values), or the slot would count as written when it is not
    // and the held copy would vanish (written < first) on the next fill.
    const bool store_skipped = slot.camera_off_move > 0.f || slot.camera_off_turn > 0.f;
    if (r.shadow_map && store_now && r.hold_slot >= 0 && !blas.dynamic && !store_skipped) {
      const auto hold = g_smap_holds.find(r.object_index);
      if (hold != g_smap_holds.end() && hold->second.slot == static_cast<std::uint32_t>(r.hold_slot)) {
        hold->second.stored = sc.fill_serial;
        if (hold->second.first_stored == 0u) hold->second.first_stored = sc.fill_serial;
      }
    }
    pending.push_back({instance, matrix_address, flags, blas.dynamic && matrix_address != 0u && !held_now ? id : 0u,
                       blas.dynamic ? id : 0u, static_cast<std::uint32_t>(&r - g_pool.data()),
                       id, leaf});  // written sorted after the loop
    pending.back().glass_normals = glass_normals;
    pending.back().material_row = material_row;
    pending.back().brdf_row = brdf_row;
    ++count;
    // This frame's positions for a moving mesh built earlier: a candidate for a rebuild or a refit
    // (same vertex count; chosen after the loop). Never from a changed entry.
    if (blas.dynamic && blas.built && !r.entry_changed && refit_seen.insert(id).second) {
      const auto positions = GameBufferWithAddress(device, r.position_buffer);
      if (positions.has_value() && positions->addressable && r.vertex_offset_bytes < positions->size) {
        const std::uint64_t vertices_left = (positions->size - r.vertex_offset_bytes) / r.vertex_stride;
        if (vertices_left >= static_cast<std::uint64_t>(blas.job.geometry.geometry.triangles.maxVertex) + 1u) {
          const VkDeviceAddress base = positions->address;
          if (base != 0u) {
            MovingCandidate candidate;
            candidate.id = id;
            candidate.vertex_address = base + r.vertex_offset_bytes;
            candidate.identity = object_identity(r);
            candidates.push_back(candidate);
          }
        } else {
          ++sc.stats.refit_vertex_skip;
        }
      }
    }
  }
  g_alpha_instances.fetch_add(alpha_from_prepass, std::memory_order_relaxed);
  g_see_through_instances.fetch_add(see_through_placed, std::memory_order_relaxed);
  if (glass_fill) {
    g_glass_placed.fetch_add(glass_placed, std::memory_order_relaxed);
    g_glass_entries.fetch_add(glass_entries, std::memory_order_relaxed);
    g_glass_seen.fetch_add(glass_seen, std::memory_order_relaxed);
    g_glass_no_ibl.fetch_add(glass_no_ibl, std::memory_order_relaxed);
    g_glass_cut_out.fetch_add(glass_cut_out, std::memory_order_relaxed);
    g_glass_moving.fetch_add(glass_moving, std::memory_order_relaxed);
    g_glass_other_blend.fetch_add(glass_other_blend, std::memory_order_relaxed);
    g_glass_alpha_blend.fetch_add(glass_alpha_blend, std::memory_order_relaxed);
    g_glass_layer_only.fetch_add(glass_layer_only, std::memory_order_relaxed);
    g_glass_refract_placed.fetch_add(glass_refract_placed, std::memory_order_relaxed);
    g_glass_refract_no_view.fetch_add(glass_refract_no_view, std::memory_order_relaxed);
    g_glass_cut_out_placed.fetch_add(glass_cut_out_placed, std::memory_order_relaxed);
    g_glass_moving_character.fetch_add(glass_moving_character, std::memory_order_relaxed);
    g_glass_moving_skin.fetch_add(glass_moving_skin, std::memory_order_relaxed);
    g_glass_moving_camera.fetch_add(glass_moving_camera, std::memory_order_relaxed);
    g_glass_refract_seen.fetch_add(glass_refract_seen, std::memory_order_relaxed);
    g_glass_refract_other_depth.fetch_add(glass_refract_other_depth, std::memory_order_relaxed);
    g_glass_refract_no_matrix.fetch_add(glass_refract_no_matrix, std::memory_order_relaxed);
    g_glass_refract_this_frame.fetch_add(glass_refract_this_frame, std::memory_order_relaxed);
    g_glass_refract_other_key.fetch_add(glass_refract_other_key, std::memory_order_relaxed);
    g_glass_refract_in_main.fetch_add(glass_refract_in_main, std::memory_order_relaxed);
    g_glass_fog_instances.fetch_add(glass_fog_instances, std::memory_order_relaxed);
    g_glass_fog_other_set.fetch_add(glass_fog_other_set, std::memory_order_relaxed);
    g_glass_material_instances.fetch_add(glass_material_instances, std::memory_order_relaxed);
    g_glass_smooth.fetch_add(glass_smooth, std::memory_order_relaxed);
    g_glass_other_set.fetch_add(glass_other_set, std::memory_order_relaxed);
    g_glass_dfg_shared.fetch_add(glass_dfg_shared, std::memory_order_relaxed);
    g_glass_fills.fetch_add(1u, std::memory_order_relaxed);
  }
  (void)leaf_next_layout;
  if (leaf_matched && bound_set != 0u && bound_layout != 0u) {
    const std::lock_guard lock(g_leaf_set_mutex);
    if (g_leaf_set != bound_set) g_leaf_set_changes.fetch_add(1u, std::memory_order_relaxed);
    g_leaf_set = bound_set;
    g_leaf_layout = bound_layout;
  }
  g_leaf_other_set.fetch_add(leaf_other_set, std::memory_order_relaxed);
  g_leaf_merged.fetch_add(leaf_merged, std::memory_order_relaxed);
  g_leaf_by_range.fetch_add(leaf_by_range_hits, std::memory_order_relaxed);
  if (MaterialsWanted()) {
    g_mat_entries.fetch_add(mat_entries, std::memory_order_relaxed);
    g_mat_from_mesh.fetch_add(mat_from_mesh, std::memory_order_relaxed);
    g_mat_scaled.fetch_add(mat_scaled, std::memory_order_relaxed);
    g_mat_brdf.fetch_add(mat_brdf, std::memory_order_relaxed);
    g_mat_no_source.fetch_add(mat_no_source, std::memory_order_relaxed);
    g_mat_unusable.fetch_add(mat_unusable, std::memory_order_relaxed);
    g_mat_not_resident.fetch_add(mat_not_resident, std::memory_order_relaxed);
    g_mat_no_object.fetch_add(mat_no_object, std::memory_order_relaxed);
    g_mat_fills.fetch_add(1u, std::memory_order_relaxed);
  }
  if (LeavesWanted() && (g_leaf_fills.fetch_add(1u, std::memory_order_relaxed) + 1u) % 1200u == 0u) {
    const double fills = 1200.0;
    Log(std::format(
        "leaves: alpha-tested world pipelines {}: cut-out test read {}, not a texture cut-out {}, UV changed in the "
        "vertex shader {}, no readable UV input {}; bindless layouts seen {}; per fill (last 1200): see-through leaf "
        "instances {:.1f}, left opaque (UV buffer without address) {:.1f}, (another set) {:.1f}; the game's set changed {} "
        "times; leaf draws recorded: with data {}, set 1 not a bindless layout {}, no vertex buffer {}, no stride {}; per "
        "fill: leaf draws in the pool {:.1f} in {:.1f} sets ({:.1f} with the chosen set), reached placement {:.1f}, "
        "of them no UV {:.1f}, no index copy {:.1f}, outside the bounds (left solid) {:.1f}",
        g_leaf_pipes_alpha.load(std::memory_order_relaxed), g_leaf_pipes_ok.load(std::memory_order_relaxed),
        g_leaf_pipes_no_test.load(std::memory_order_relaxed), g_leaf_pipes_no_pass.load(std::memory_order_relaxed),
        g_leaf_pipes_no_element.load(std::memory_order_relaxed),
        g_leaf_set_layouts_seen.load(std::memory_order_relaxed),
        static_cast<double>(g_leaf_instances.exchange(0u, std::memory_order_relaxed)) / fills,
        static_cast<double>(g_leaf_unaddressable.exchange(0u, std::memory_order_relaxed)) / fills,
        static_cast<double>(g_leaf_other_set.exchange(0u, std::memory_order_relaxed)) / fills,
        g_leaf_set_changes.exchange(0u, std::memory_order_relaxed), g_leaf_rec_ok.exchange(0u, std::memory_order_relaxed),
        g_leaf_rec_no_set.exchange(0u, std::memory_order_relaxed), g_leaf_rec_no_vb.exchange(0u, std::memory_order_relaxed),
        g_leaf_rec_no_stride.exchange(0u, std::memory_order_relaxed),
        static_cast<double>(g_leaf_pool_draws.exchange(0u, std::memory_order_relaxed)) / fills,
        static_cast<double>(g_leaf_pool_sets.exchange(0u, std::memory_order_relaxed)) / fills,
        static_cast<double>(g_leaf_chosen_draws.exchange(0u, std::memory_order_relaxed)) / fills,
        static_cast<double>(g_leaf_tries.exchange(0u, std::memory_order_relaxed)) / fills,
        static_cast<double>(g_leaf_no_uv.exchange(0u, std::memory_order_relaxed)) / fills,
        static_cast<double>(g_leaf_no_index_copy.exchange(0u, std::memory_order_relaxed)) / fills,
        static_cast<double>(g_leaf_guarded.exchange(0u, std::memory_order_relaxed)) / fills));
  }
  g_alpha_fills.fetch_add(1u, std::memory_order_relaxed);
  if (probe_ao_seq != 0u) {
    auto& w = g_ao_probe.window;
    ++w.fills;
    for (const auto& late : probe_late_objects) {
      if (late.moving) ++w.late_moving;
      if (late.object != 0u && probe_early_objects.count(late.object) != 0u) ++w.late_same_object;
      if (late.matrix != 0u && probe_early_matrices.count(late.matrix) != 0u) ++w.late_same_matrix;
      if (w.late_shaders.size() < 512u || w.late_shaders.count(late.vs_hash) != 0u) ++w.late_shaders[late.vs_hash];
      // Probe 3: is it the same triangles as an early mesh of the same matrix (another position stream),
      // or another part of the object?
      const auto found = late.matrix != 0u ? probe_early_meshes.find(late.matrix) : probe_early_meshes.end();
      if (found == probe_early_meshes.end()) {
        ++w.late_no_early_mesh;
        continue;
      }
      const ProbeMesh* same_indices = nullptr;
      const ProbeMesh* same_count = nullptr;
      for (const auto& e : found->second) {
        if (e.index_buffer == late.mesh.index_buffer && e.index_offset == late.mesh.index_offset
            && e.index_count == late.mesh.index_count) {
          same_indices = &e;
          break;
        }
        if (same_count == nullptr && e.index_count == late.mesh.index_count) same_count = &e;
      }
      if (same_indices != nullptr) {
        ++w.late_same_indices;
        if (same_indices->position_buffer == late.mesh.position_buffer) ++w.late_same_indices_same_positions;
        const std::uint64_t pair = (static_cast<std::uint64_t>(same_indices->stride) << 32u) | late.mesh.stride;
        if (w.stride_pairs.size() < 64u || w.stride_pairs.count(pair) != 0u) ++w.stride_pairs[pair];
      } else if (same_count != nullptr) {
        ++w.late_same_count;
      } else {
        ++w.late_other_part;
      }
    }
  }
  sc.identity_last_object.swap(identity_now_object);
  sc.identity_last_matrix.swap(identity_now_matrix);
  sc.identity_last_positions.swap(sc.identity_now_positions);
  // Moving meshes: rebuild (BUILD in place) the most needy, refit the rest oldest first.
  std::vector<std::uint32_t> rebuild;
  if (build_context == nullptr) {
    sc.stats.dynamic_stale += candidates.size();  // the build ring is busy: no refit or rebuild this fill
    candidates.clear();
  }
  {
    for (auto& c : candidates) {
      const auto& blas = sc.blas[c.id];
      c.identity_changed = c.identity != blas.identity;
      if (c.identity_changed) ++sc.stats.identity_changed;
      // Priority: first use after creation (one-shot flag), another object's positions, then age;
      // rank 3 is not rebuilt (refit only).
      if (blas.needs_rebuild) {
        c.rebuild_rank = 0u;
      } else if (c.identity_changed) {
        c.rebuild_rank = 1u;
      } else if (sc.fill_serial - blas.built_fill > kRebuildAfterFills) {
        c.rebuild_rank = 2u;
      } else {
        c.rebuild_rank = 3u;
      }
    }
    // Refits by distance (Dec 1 review R1; NVIDIA RTX best practices: update BLASes only for objects that
    // matter): reflection rays stop at ~10 m, so a moving mesh further than RtPocRefitNearM (default 25 m,
    // 0 = off) from the camera at its last measured placement is refit or rebuilt only every 8th fill, past
    // the ghost reach (60 m) every 32nd; it keeps the pose it had meanwhile. First builds always run.
    // (The park: ~1,000 refits per fill drove the 10-18 ms submit hook.)
    static const float refit_near_m = [] {
      float value = 25.f;
      (void)ReadConfig("RtPocRefitNearM", value);
      return std::clamp(value, 0.f, 10000.f);
    }();
    if (refit_near_m > 0.f) {
      const float reach = ReflectionGhostReach();
      std::erase_if(candidates, [&sc, reach](const MovingCandidate& c) {
        if (c.id >= sc.mover_distance.size() || c.id >= sc.blas.size()) return false;
        const auto& blas = sc.blas[c.id];
        if (blas.needs_rebuild) return false;
        const auto [distance, fill] = sc.mover_distance[c.id];
        if (!(distance > refit_near_m) || sc.fill_serial > fill + 30u) return false;  // near, unknown or old
        const std::uint64_t every = reach > 0.f && distance > reach ? 32u : 8u;
        if (sc.fill_serial >= std::max(blas.last_refit_fill, blas.built_fill) + every) return false;
        ++sc.stats.refits_far_later;
        return true;
      });
    }
    std::stable_sort(candidates.begin(), candidates.end(), [this_sc = &sc](const MovingCandidate& a, const MovingCandidate& b) {
      if (a.rebuild_rank != b.rebuild_rank) return a.rebuild_rank < b.rebuild_rank;
      return this_sc->blas[a.id].built_fill < this_sc->blas[b.id].built_fill;
    });
    std::vector<MovingCandidate> refit_candidates;
    for (const auto& c : candidates) {
      if (c.rebuild_rank < 3u && rebuild.size() < kMaxRebuildsPerFill) {
        auto& blas = sc.blas[c.id];
        blas.job.geometry.geometry.triangles.vertexData.deviceAddress = c.vertex_address;
        blas.identity = c.identity;
        blas.built_fill = sc.fill_serial;
        blas.last_refit_fill = sc.fill_serial;
        blas.needs_rebuild = false;
        rebuild.push_back(c.id);
      } else {
        refit_candidates.push_back(c);
      }
    }
    // Refits: another object's positions first, then the longest without one.
    std::stable_sort(refit_candidates.begin(), refit_candidates.end(),
                     [this_sc = &sc](const MovingCandidate& a, const MovingCandidate& b) {
                       if (a.identity_changed != b.identity_changed) return a.identity_changed;
                       return this_sc->blas[a.id].last_refit_fill < this_sc->blas[b.id].last_refit_fill;
                     });
    for (const auto& c : refit_candidates) {
      if (refit.size() >= kMaxRefitsPerFill) {
        ++sc.stats.refits_capped;
        ++sc.stats.dynamic_stale;  // placed with the positions it last had
        continue;
      }
      auto& blas = sc.blas[c.id];
      blas.job.geometry.geometry.triangles.vertexData.deviceAddress = c.vertex_address;
      blas.identity = c.identity;
      blas.last_refit_fill = sc.fill_serial;
      refit.push_back(c.id);
    }
  }
  // New meshes built, moving ones refit, in DGI's command buffer submitted before the game's (this
  // frame's skinning was submitted earlier in the frame; if not, the pose is a frame old).
  bool builds_submitted = false;  // Dec 4 2026 night: what this fill did to the moving meshes (below)
  if ((!to_build.empty() || !refit.empty() || !rebuild.empty() || !compact_copies.empty()) && build_context != nullptr) {
    VkCommandBuffer cb = build_context->command_buffer;
    // Dec 13 2026 (RT code skim, bug 4): the fence is reset just before the submit (below), not here: a failed begin /
    // end left it unsignalled for good, and every later fill found this context busy (no new meshes for the session).
    VkCommandBufferBeginInfo begin = {};
    begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    bool submitted = false;
    bool clear_radius = false;  // this command buffer clears the ghost budget's radius array (once)
    // Compaction: the static meshes built now get their compacted size measured (read at this context's
    // next use).
    std::vector<std::pair<std::uint32_t, VkDeviceAddress>> compact_measured;
    std::vector<VkAccelerationStructureKHR> compact_handles;
    if (build_context->compact_queries != VK_NULL_HANDLE) {
      for (const std::uint32_t id : to_build) {
        const auto& blas = sc.blas[id];
        if (id == 0u || blas.dynamic || (blas.job.flags & VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR) == 0u) {
          continue;
        }
        if (compact_measured.size() >= kMaxCompactQueries) break;
        compact_measured.emplace_back(id, blas.address);
        compact_handles.push_back(blas.handle);
      }
    }
    if (g_vk.begin_command_buffer(cb, &begin) == VK_SUCCESS) {
      if (build_context->queries != VK_NULL_HANDLE) {
        g_vk.cmd_reset_query_pool(cb, build_context->queries, 0u, 2u);
        g_vk.cmd_timestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, build_context->queries, 0u);
      }
      if (!compact_measured.empty()) {
        g_vk.cmd_reset_query_pool(cb, build_context->compact_queries, 0u,
                                  static_cast<std::uint32_t>(compact_measured.size()));
      }
      // Ghost budget: the mesh radius array starts at 0 ("not measured": kept) once, before any size
      // pass writes it (the SSR pass's table clears leave it alone).
      clear_radius = !sc.ghost_radius_cleared && sc.ghost_state.buffer != VK_NULL_HANDLE;
      if (clear_radius) {
        g_vk.cmd_fill_buffer(cb, sc.ghost_state.buffer, kGhostRadiusOffset, kGhostRadiusBytes, 0u);
        g_vk.cmd_fill_buffer(cb, sc.ghost_state.buffer, kGhostBoxOffset, kGhostBoxBytes, 0u);  // boxes: none yet
        g_vk.cmd_fill_buffer(cb, sc.ghost_state.buffer, kGhostUsedOffset, kGhostUsedBytes, 0u);  // never a ghost yet
        g_vk.cmd_fill_buffer(cb, sc.ghost_state.buffer, kSmapHoldOffset, kSmapHoldBytes, 0u);  // no held objects
        Barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
      }
      Barrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_WRITE_BIT,
              VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
              VK_ACCESS_MEMORY_READ_BIT);
      if (!compact_copies.empty()) {
        // Compacted copies (the meshes already point at the new structures; the old ones stay until no
        // frame can use them).
        for (const auto& copy : compact_copies) {
          VkCopyAccelerationStructureInfoKHR info = {};
          info.sType = VK_STRUCTURE_TYPE_COPY_ACCELERATION_STRUCTURE_INFO_KHR;
          info.src = copy.source;
          info.dst = sc.blas[copy.id].handle;
          info.mode = VK_COPY_ACCELERATION_STRUCTURE_MODE_COMPACT_KHR;
          g_vk.cmd_copy_as(cb, &info);
        }
        Barrier(cb, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
                VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR);
      }
      if (!to_build.empty()) {
        // New meshes' indices, clamped into DGI's copies, then the builds read those.
        g_vk.cmd_bind_pipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, sc.copy_pipeline);
        for (const std::uint32_t id : to_build) {
          const auto& job = sc.blas[id].job;
          if (job.index_source == 0u) continue;  // the placeholder: already DGI's indices
          struct {
            std::uint64_t source;
            std::uint64_t target;
            std::uint32_t count;
            std::uint32_t index_size;
            std::uint32_t max_vertex;
            std::uint32_t pad;
          } copy = {job.index_source, job.geometry.geometry.triangles.indexData.deviceAddress,
                    job.range.primitiveCount * 3u, job.index_source_size, job.geometry.geometry.triangles.maxVertex, 0u};
          static_assert(sizeof(copy) == 32u);
          g_vk.cmd_push_constants(cb, sc.copy_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(copy), &copy);
          g_vk.cmd_dispatch(cb, (copy.count + 63u) / 64u, 1u, 1u);
        }
        Barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR);
        // Ghost budget: each new static mesh's radius (detroit_rt_scene_bounds), from the same index copy.
        if (sc.bounds_pipeline != VK_NULL_HANDLE && sc.ghost_state.address != 0u
            && (sc.ghost_radius_cleared || clear_radius)) {
          g_vk.cmd_bind_pipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, sc.bounds_pipeline);
          for (const std::uint32_t id : to_build) {
            const auto& blas = sc.blas[id];
            if (id == 0u || id >= kGhostIds || blas.dynamic || blas.job.index_source == 0u) continue;
            struct {
              std::uint64_t vertices;
              std::uint64_t indices;
              std::uint64_t target;
              std::uint32_t count;
              std::uint32_t stride;
              std::uint64_t box;  // the mesh's object-space box (same-spot copies, Dec 1)
              std::uint64_t pad;
            } bounds = {blas.job.geometry.geometry.triangles.vertexData.deviceAddress,
                        blas.job.geometry.geometry.triangles.indexData.deviceAddress,
                        sc.ghost_state.address + kGhostRadiusOffset + static_cast<std::uint64_t>(id) * 4u,
                        blas.job.range.primitiveCount * 3u,
                        static_cast<std::uint32_t>(blas.job.geometry.geometry.triangles.vertexStride),
                        sc.ghost_state.address + kGhostBoxOffset + static_cast<std::uint64_t>(id) * 16u,
                        0u};
            static_assert(sizeof(bounds) == 48u);
            g_vk.cmd_push_constants(cb, sc.copy_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(bounds), &bounds);
            g_vk.cmd_dispatch(cb, 1u, 1u, 1u);
          }
        }
        RecordBlasBatch(cb, to_build, false, build_context->scratch, kBuildScratchBytes);
        // (RecordBlasBatch ends with a build-to-read barrier: the sizes can be written now.)
        if (!compact_handles.empty()) {
          g_vk.cmd_write_as_properties(cb, static_cast<std::uint32_t>(compact_handles.size()), compact_handles.data(),
                                       VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
                                       build_context->compact_queries, 0u);
        }
      }
      // Rebuilds: BUILD into the same structure (same sizes: primitive count, maxVertex, flags and
      // formats unchanged; DGI's clamped indices unchanged), so its address and later refits stay valid.
      if (!rebuild.empty()) RecordBlasBatch(cb, rebuild, false, build_context->scratch, kBuildScratchBytes);
      if (!refit.empty()) RecordBlasBatch(cb, refit, true, build_context->scratch, kBuildScratchBytes);
      if (build_context->queries != VK_NULL_HANDLE) {
        g_vk.cmd_timestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, build_context->queries, 1u);
      }
      if (g_vk.end_command_buffer(cb) == VK_SUCCESS) {
        VkSubmitInfo submit = {};
        submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submit.commandBufferCount = 1u;
        submit.pCommandBuffers = &cb;
        // This frame's RTAO pass first (Dec 5 2026, AoDoneSignal): the refits and rebuilds below write structures
        // it may still trace.
        const VkPipelineStageFlags ao_wait_stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        bool ao_wait = false;
        {
          const std::lock_guard ao_lock(g_ao_done_mutex);
          ao_wait = g_ao_done_semaphore != VK_NULL_HANDLE
                    && g_ao_done_pending.exchange(false, std::memory_order_acq_rel);
          const bool build_signal = ao_wait && g_build_done_semaphore != VK_NULL_HANDLE
                                    && !g_build_done_pending.load(std::memory_order_acquire);
          if (ao_wait) {
            submit.waitSemaphoreCount = 1u;
            submit.pWaitSemaphores = &g_ao_done_semaphore;
            submit.pWaitDstStageMask = &ao_wait_stage;
          }
          if (build_signal) {
            submit.signalSemaphoreCount = 1u;
            submit.pSignalSemaphores = &g_build_done_semaphore;
          }
          g_vk.reset_fences(device, 1u, &build_context->fence);
          submitted = g_vk.queue_submit(queue, 1u, &submit, build_context->fence) == VK_SUCCESS;
          // A failed submit: signal the fence with an empty one, so this context is usable again next fill.
          if (!submitted) (void)g_vk.queue_submit(queue, 0u, nullptr, build_context->fence);
          if (!submitted && ao_wait) g_ao_done_pending.store(true, std::memory_order_release);
          if (submitted && build_signal) g_build_done_pending.store(true, std::memory_order_release);
        }
      }
    }
    if (submitted) {
      builds_submitted = true;
      if (clear_radius) sc.ghost_radius_cleared = true;
      build_context->timed = build_context->queries != VK_NULL_HANDLE;
      ++build_context->serial;
      build_context->compact_ids = std::move(compact_measured);
      for (const auto& copy : compact_copies) {
        // The old structure goes once no frame can place it and this copy has read it; the mesh waits
        // for this submit before it may be dropped (eviction checks its build context).
        sc.retired_structures.push_back({copy.source, copy.source_storage, sc.fill_serial, sc.build_next,
                                         build_context->serial, copy.id, sc.blas[copy.id].address,
                                         copy.id < sc.blas_gen.size() ? sc.blas_gen[copy.id] : 0u, false});
        sc.blas[copy.id].build_context = sc.build_next;
        sc.blas[copy.id].build_serial = build_context->serial;
        ++sc.stats.compacted;
      }
      for (const std::uint32_t id : to_build) {
        sc.blas[id].build_context = sc.build_next;
        sc.blas[id].build_serial = build_context->serial;
      }
      for (const std::uint32_t id : refit) {
        sc.blas[id].build_context = sc.build_next;
        sc.blas[id].build_serial = build_context->serial;
      }
      for (const std::uint32_t id : rebuild) {
        sc.blas[id].build_context = sc.build_next;
        sc.blas[id].build_serial = build_context->serial;
      }
      sc.stats.rebuilds += rebuild.size();
      sc.build_next = (sc.build_next + 1u) % kBuildRing;
      for (const std::uint32_t id : to_build) {
        sc.blas[id].built = true;
        SetAlive(id, !sc.blas[id].dynamic);  // ghost scenery: static meshes only
        ++sc.stats.builds;
        sc.stats.build_triangles += sc.blas[id].job.range.primitiveCount;
      }
      sc.stats.refits += refit.size();
    } else {
      // Not built: drop the instances that used them (inactive below) and forget the meshes.
      Log("reflections: the build of new meshes could not be submitted");
      // Moving meshes keep their last positions; a dropped rebuild is asked for again.
      sc.stats.dynamic_stale += refit.size() + rebuild.size();
      for (const std::uint32_t id : rebuild) sc.blas[id].needs_rebuild = true;
      // The compacted copies did not happen: those meshes go back to their old structures, and this
      // fill's instances with them.
      if (!compact_copies.empty()) {
        std::unordered_map<VkDeviceAddress, VkDeviceAddress> back;
        for (const auto& copy : compact_copies) back.emplace(sc.blas[copy.id].address, copy.source_address);
        UndoCompaction(device, compact_copies);
        for (std::uint32_t i = 0u; i < count; ++i) {
          const auto found = back.find(pending[i].instance.accelerationStructureReference);
          if (found != back.end()) pending[i].instance.accelerationStructureReference = found->second;
        }
      }
      build_context->compact_ids.clear();
      // Inactive (reference 0): a top-level build must never reference a structure that was not built
      // (until Dec 1 only the mask was cleared, so the reference to the unbuilt structure stayed).
      std::unordered_set<VkDeviceAddress> unbuilt;
      for (const std::uint32_t id : to_build) unbuilt.insert(sc.blas[id].address);
      for (std::uint32_t i = 0u; i < count; ++i) {
        if (unbuilt.count(pending[i].instance.accelerationStructureReference) != 0u) {
          pending[i].instance.mask = 0u;
          pending[i].instance.accelerationStructureReference = 0u;
          pending[i].flags = 0u;  // not a ghost candidate either
        }
      }
      for (const std::uint32_t id : to_build) {
        for (auto it = sc.meshes.begin(); it != sc.meshes.end();) {
          it = it->second == id ? sc.meshes.erase(it) : std::next(it);
        }
      }
    }
  }
  if (sc.fallback_reference == 0u && !sc.blas.empty() && sc.blas[0].built) sc.fallback_reference = sc.blas[0].address;
  // Dec 4 2026 night (every fourth frame while walking, the share of a tile's first rays ending on a moving mesh jumped
  // from ~2 % to ~30 % for one frame): what this fill did to each moving mesh's structure, for the pop lines (job flag
  // bits 24-26, read by the trace) and the test switch "movers=" (dgi-refl-test.txt; such instances left out): 1 first
  // built (from this frame's vertex address, maybe before the game's skinning wrote it), 2 refit or rebuilt with
  // another object's positions, 3 refit or rebuilt, none: left with earlier positions (4).
  auto& moving_kind = sc.fill_moving_kind;
  moving_kind.clear();
  if (builds_submitted) {
    for (const std::uint32_t id : rebuild) moving_kind[id] = 3u;
    for (const std::uint32_t id : refit) moving_kind[id] = 3u;
    for (const auto& c : candidates) {
      if (!c.identity_changed) continue;
      const auto found = moving_kind.find(c.id);
      if (found != moving_kind.end()) found->second = 2u;
    }
    for (const std::uint32_t id : to_build) {
      if (id < sc.blas.size() && sc.blas[id].dynamic) moving_kind[id] = 1u;
    }
  }
  // This fill's instances and jobs, sorted by the job flags: static ghost candidates by mesh id, so the
  // ghost append pass finds a mesh's placed instances by binary search (detroit_rt_scene_ghost_append).
  // Instance index = job index; the order does not matter to the top-level structure.
  const std::int64_t t_post = NowUs();
  g_fill_us_loop.fetch_add(static_cast<std::uint64_t>(t_post - t_loop), std::memory_order_relaxed);
  struct PostTimer {
    std::int64_t start;
    ~PostTimer() { g_fill_us_post.fetch_add(static_cast<std::uint64_t>(NowUs() - start), std::memory_order_relaxed); }
  } const post_timer{t_post};
  std::stable_sort(pending.begin(), pending.end(),
                   [](const PendingInstance& a, const PendingInstance& b) { return a.flags < b.flags; });
  // Refits by distance: which moving mesh each instance is (read at this slot's next fill); the distances
  // start unknown (NaN), the instance pass writes the moving ones.
  if (slot.distances.mapped != nullptr) {
    std::memset(slot.distances.mapped, 0xFF, static_cast<std::size_t>(slot.distances.size));
    slot.movers.resize(count);
    for (std::uint32_t i = 0u; i < count; ++i) slot.movers[i] = pending[i].mover;
    slot.movers_fill = sc.fill_serial;
  }
  const std::uint32_t movers_out = ReflectionMoversTest();  // test builds' "movers=" (0: none left out)
  // See-through leaves: the table after the job entries (instance index = job index; ghosts stay opaque).
  std::uint8_t* const leaf_table =
      LeavesWanted() && slot.jobs.size >= 16u + static_cast<VkDeviceSize>(kInstanceCapacity) * 80u
          ? job_data + 16u + static_cast<std::size_t>(kInstanceCapacity) * 16u
          : nullptr;
  // RT glass smooth normals (Dec 9 2026): one row per instance after the glass rows (GiHeaderBase() + 268 + instance).
  std::uint8_t* const glass_normal_rows =
      LeavesWanted() && slot.jobs.size >= 16u + static_cast<VkDeviceSize>(kInstanceCapacity) * 80u + 80u + kGlassRowsBytes
                                              + static_cast<VkDeviceSize>(kInstanceCapacity) * 16u
          ? job_data + 16u + static_cast<std::size_t>(kInstanceCapacity) * 80u + 80u + kGlassRowsBytes
          : nullptr;
  // Dec 10 2026: the material rows, one per instance after the glass normal rows (GiHeaderBase() + 268 + capacity +
  // instance): (UV scale u, v, 1 = valid, 0). Zero rows (no scale) when not written.
  std::uint8_t* const material_rows =
      LeavesWanted() && slot.jobs.size >= 16u + static_cast<VkDeviceSize>(kInstanceCapacity) * 80u + 80u + kGlassRowsBytes
                                              + static_cast<VkDeviceSize>(kInstanceCapacity) * 32u
          ? job_data + 16u + static_cast<std::size_t>(kInstanceCapacity) * 96u + 80u + kGlassRowsBytes
          : nullptr;
  // Dec 10 2026 (RtPocBrdf): the BRDF rows, one per instance after the material rows (GiHeaderBase() + 268 +
  // 2 x capacity + instance): ParseBrdfRow's (bits, roughness UV scale, metal UV scale) + w (0 off, 1 on, 2 / 3 views).
  std::uint8_t* const brdf_rows =
      LeavesWanted() && slot.jobs.size >= 16u + static_cast<VkDeviceSize>(kInstanceCapacity) * 80u + 80u + kGlassRowsBytes
                                              + static_cast<VkDeviceSize>(kInstanceCapacity) * 64u
          ? job_data + 16u + static_cast<std::size_t>(kInstanceCapacity) * 112u + 80u + kGlassRowsBytes
          : nullptr;
  // ... and their second rows (GiHeaderBase() + 268 + 3 x capacity + instance): the reads' constant scale / bias as
  // halves (x roughness, y metal), z 1 = used.
  std::uint8_t* const brdf_rows2 = brdf_rows != nullptr ? brdf_rows + static_cast<std::size_t>(kInstanceCapacity) * 16u
                                                        : nullptr;
  // The game's GI at hits (Dec 8 2026): after the leaf table, 4 uvec4: rows 0-2 = the game's view -> world (this fill's
  // camera: the instances are in its view space), row 3 = (_fGIIntensity, on, -, -) as float bits; then the layout's
  // counts of b13 / b25 / b26 / b33 in the 5th... (row 3 .zw and a 5th row would not fit: counts go in row 3 .z/.w as
  // b33 / b13, the hash and coords buffers are bounded by their own lengths in the shader).
  if (leaf_table != nullptr && slot.jobs.size >= 16u + static_cast<VkDeviceSize>(kInstanceCapacity) * 80u + 64u) {
    std::array<float, 16> header = {};
    std::array<float, 16> view = {};
    std::array<std::uint32_t, 4> counts = {};
    float gi_intensity = 0.f;
    {
      const std::lock_guard lock(g_sun_mutex);
      gi_intensity = g_game_gi_intensity;
    }
    counts = bound_gi_counts;  // RT review 3: the bound set's layout only (bug skim item 5: clamped to the set)
    const bool on = MainViewFor(chosen, &view) && gi_intensity > 0.f && bound_layout != 0u && counts[0] != 0u
                    && counts[3] != 0u;
    if (on) {
      // Inverse of a rigid world -> view (column-major): rotation transposed, translation -R^T t.
      for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) header[r * 4 + c] = view[r * 4 + c];  // row r of R^T = column r of R
        header[r * 4 + 3] = -(view[r * 4 + 0] * view[12] + view[r * 4 + 1] * view[13] + view[r * 4 + 2] * view[14]);
      }
      header[12] = gi_intensity;
      header[13] = 1.f;
      std::uint32_t objects = counts[3], textures = counts[0];
      std::memcpy(&header[14], &objects, 4u);
      std::memcpy(&header[15], &textures, 4u);
    }
    std::memcpy(job_data + 16u + static_cast<std::size_t>(kInstanceCapacity) * 80u, header.data(), 64u);
    // Row 4: the game's sun entry by address (lo, hi, 1 = usable), read by the trace (its colour as halves).
    std::array<std::uint32_t, 4> sun_row = {};
    if (slot.jobs.size >= 16u + static_cast<VkDeviceSize>(kInstanceCapacity) * 80u + 80u) {
      BufferRange light = {};
      {
        const std::lock_guard lock(g_sun_mutex);
        light = g_sun_light;
      }
      BufferRange light0 = {};
      {
        const std::lock_guard lock(g_sun_mutex);
        light0 = g_lamp_light0;
      }
      // Dec 10 2026 (the author: "object materials is causing the flickering"): test builds' "matpart=0-3" in row 265
      // (free in the glass block): which part of the material shading a flicker test leaves out (0 none).
      if (slot.jobs.size >= 16u + static_cast<VkDeviceSize>(kInstanceCapacity) * 80u + 266u * 16u) {
        const std::array<std::uint32_t, 4> part_row = {
            static_cast<std::uint32_t>(std::clamp(g_mat_part_live.load(std::memory_order_relaxed), 0, 5))
                | (static_cast<std::uint32_t>(std::clamp(g_mat_share_live.load(std::memory_order_relaxed), 0, 100)) << 8u),
            g_probe_box_a.load(std::memory_order_relaxed), g_probe_box_b.load(std::memory_order_relaxed),
            std::bit_cast<std::uint32_t>(g_screen_mip_live.load(std::memory_order_relaxed))};
        std::memcpy(job_data + 16u + static_cast<std::size_t>(kInstanceCapacity) * 80u + 265u * 16u, part_row.data(), 16u);
        // DGI's own texture array (item 23, Dec 12 2026, texture_mirror.inl): this fill's translation table for the set
        // it binds as set 4, and the slots this scene set lacks. Row 266 w bit 4 tells the trace to use it.
        const bool mirror_on =
            slot.texmap.mapped != nullptr
            && MirrorFillSlot(device, slot.leaf_set, g_frame_serial, slot.set, static_cast<std::uint32_t*>(slot.texmap.mapped),
                              &slot.mirror_written);
        // Row 266 x (Dec 10 2026): 1 = the sun ray at material hits leaves out the shadow-map objects ("sunmask=0").
        if (slot.jobs.size >= 16u + static_cast<VkDeviceSize>(kInstanceCapacity) * 80u + 267u * 16u) {
          const std::array<std::uint32_t, 4> mask_row = {g_sun_mask_old_live.load(std::memory_order_relaxed) ? 1u : 0u,
                                                         g_mat_lum_off_live.load(std::memory_order_relaxed) ? 1u : 0u,
                                                         HitIblMode(),
                                                         (g_own_tex_live.load(std::memory_order_relaxed) != 0 ? 1u : 0u)
                                                             | (g_mem_learn_live.load(std::memory_order_relaxed) != 0 ? 2u : 0u)
                                                             | (g_shine_caps_live.load(std::memory_order_relaxed) != 0 ? 4u : 0u)
                                                             | (g_sun_game_model_live.load(std::memory_order_relaxed) != 0 ? 8u : 0u)
                                                             | (mirror_on ? 16u : 0u)
                                                             | (g_mirror_direct_live.load(std::memory_order_relaxed) != 0 ? 32u : 0u)
                                                             | (g_mat_prime_live.load(std::memory_order_relaxed) != 0 ? 64u : 0u)
                                                             | (g_ray_cone_live.load(std::memory_order_relaxed) != 0 ? 128u : 0u)};
          std::memcpy(job_data + 16u + static_cast<std::size_t>(kInstanceCapacity) * 80u + 266u * 16u, mask_row.data(), 16u);
          // Row 267 (Dec 11 2026, sunsoft): the game's sun shadow filter widths, zero = a plain shadow ray (as before).
          if (slot.jobs.size >= 16u + static_cast<VkDeviceSize>(kInstanceCapacity) * 80u + 268u * 16u) {
            std::array<std::uint32_t, 4> soft_row = {};
            if (SunSoftWanted()) {
              const std::lock_guard sun_lock(g_sun_mutex);
              soft_row = g_sun_soft_row;
            }
            std::memcpy(job_data + 16u + static_cast<std::size_t>(kInstanceCapacity) * 80u + 267u * 16u, soft_row.data(), 16u);
          }
        }
      }
      if (light.buffer != 0u) {
        const auto game = GameBufferWithAddress(device, light.buffer);
        if (game.has_value() && game->addressable && game->address != 0u && light.offset + 16u <= game->size
            && ((game->address + light.offset) % 16u) == 0u) {
          const VkDeviceAddress at = game->address + light.offset;
          sun_row = {static_cast<std::uint32_t>(at), static_cast<std::uint32_t>(at >> 32u), 1u, 0u};
          // Lamps at hits (Dec 10 2026, RtPocLampHits, Off by default): z bit 1 = on; S_LIGHT_ARRAY0 (512 x 112 bytes,
          // its own buffer: the Hostage log of Dec 10 showed array 0 and array 1 in two buffers) by address in row 264
          // (rows 264-267 of the glass block are free). The trace reads both arrays by address for every lamp.
          const bool lamps_wanted = LampHitsWanted();
          bool lamps_ok = false;
          if (lamps_wanted && light0.buffer != 0u && light.offset + 512u * 128u <= game->size
              && slot.jobs.size >= 16u + static_cast<VkDeviceSize>(kInstanceCapacity) * 80u + 265u * 16u) {
            const auto game0 = GameBufferWithAddress(device, light0.buffer);
            if (game0.has_value() && game0->addressable && game0->address != 0u
                && light0.offset + 512u * 112u <= game0->size && ((game0->address + light0.offset) % 16u) == 0u) {
              const VkDeviceAddress at0 = game0->address + light0.offset;
              const std::array<std::uint32_t, 4> lamp_row = {static_cast<std::uint32_t>(at0),
                                                             static_cast<std::uint32_t>(at0 >> 32u), 1u, 0u};
              std::memcpy(job_data + 16u + static_cast<std::size_t>(kInstanceCapacity) * 80u + 264u * 16u,
                          lamp_row.data(), 16u);
              sun_row[2] |= 2u;
              const float lamp_gain = g_lamp_gain_live.load(std::memory_order_relaxed);
              std::memcpy(&sun_row[3], &lamp_gain, 4u);
              lamps_ok = true;
              g_lamp_rows_on.fetch_add(1u, std::memory_order_relaxed);
            }
          }
          if (lamps_wanted && !lamps_ok) {
            g_lamp_rows_off.fetch_add(1u, std::memory_order_relaxed);
            if (light0.buffer == 0u) g_lamp_rows_unknown.fetch_add(1u, std::memory_order_relaxed);
            if (g_lamp_seen.exchange(1u, std::memory_order_relaxed) == 0u) {
              const std::lock_guard lock(g_sun_mutex);
              g_lamp_detail = std::format("array 1 buffer 0x{:X} offset {} range {} (buffer size {}); array 0 buffer 0x{:X} "
                                          "offset {} range {}",
                                          light.buffer, light.offset, light.range, game->size, light0.buffer,
                                          light0.offset, light0.range);
            }
          }
        }
      }
      std::memcpy(job_data + 16u + static_cast<std::size_t>(kInstanceCapacity) * 80u + 64u, sun_row.data(), 16u);
    }
    // Row 5 (RT glass, Dec 8 2026): (_fIBLIntensity, F0, roughness, 1 = on) as floats, read by detroit_rt_glass. F0 and
    // roughness are the game's glass shaders' compiled constants, which differ per shader: 95 of the 283 cubemap-gathering
    // forward shaders in the Dec 5 dump use F0 0.04, roughness mostly 0.08-0.1 (0.35 on some). Hidden ini keys
    // RtPocGlassF0 / RtPocGlassRoughness (defaults 0.04 / 0.1).
    if (slot.jobs.size >= 16u + static_cast<VkDeviceSize>(kInstanceCapacity) * 80u + 96u) {
      std::array<float, 4> glass_row = {};
      if (glass_fill) {
        float ibl = 0.f;
        {
          const std::lock_guard lock(g_sun_mutex);
          ibl = g_ibl_intensity;
        }
        static const float f0 = std::clamp(ReadPresetValue("RtPocGlassF0", 0.04f), 0.f, 1.f);
        static const float roughness = std::clamp(ReadPresetValue("RtPocGlassRoughness", 0.1f), 0.f, 1.f);
        glass_row = {ibl > 0.f ? ibl : 1.f, f0, roughness, 1.f};
      }
      std::memcpy(job_data + 16u + static_cast<std::size_t>(kInstanceCapacity) * 80u + 80u, glass_row.data(), 16u);
    }
    // Rows 6-7 (RT glass fog, second pass): _vFogSetup; (_vFogSubCrop.xy, 1 = fog on, 1 = the shaders' own F0 /
    // roughness); then from row 8 the glass shaders' (F0 rgb, roughness) (g_glass_materials).
    if (slot.jobs.size >= 16u + static_cast<VkDeviceSize>(kInstanceCapacity) * 80u + 80u + kGlassRowsBytes) {
      std::array<float, 8> fog_rows = {};
      std::vector<std::array<float, 4>> materials;
      if (glass_fill) {
        bool fog_read = false;
        {
          const std::lock_guard lock(g_sun_mutex);
          fog_read = g_fog_read;
          std::copy(g_fog_setup.begin(), g_fog_setup.end(), fog_rows.begin());
          fog_rows[4] = g_fog_sub_crop[0];
          fog_rows[5] = g_fog_sub_crop[1];
        }
        fog_rows[6] = fog_read && g_glass_fog_on.load(std::memory_order_relaxed) ? 1.f : 0.f;
        const int coarse = g_glass_coarse.load(std::memory_order_relaxed);
        fog_rows[7] = (g_glass_constants_on.load(std::memory_order_relaxed) ? 1.f : 0.f) + (coarse >= 2 ? 2.f : 0.f)
                      + (coarse <= 0 ? 4.f : 0.f) + (coarse == 1 ? 16.f : 0.f) + (g_glass_virtual.load(std::memory_order_relaxed) ? 0.f : 32.f) + (g_glass_small.load(std::memory_order_relaxed) ? 64.f : 0.f) + (g_glass_corner.load(std::memory_order_relaxed) && !GlassInShaderActive() ? 128.f : 0.f) + (g_glass_depth_check.load(std::memory_order_relaxed) ? 0.f : 256.f) + (g_glass_jitter_mode.load(std::memory_order_relaxed) == 0 && !GlassInShaderActive() ? 512.f : 0.f) + (g_glass_jitter_mode.load(std::memory_order_relaxed) == 2 ? 1024.f : 0.f) + (GlassInShaderActive() ? 2048.f : 0.f) + (GlassCheckOn() ? 8192.f : 0.f) + (g_glass_strong.load(std::memory_order_relaxed) ? 8.f : 0.f);
        const std::lock_guard lock(g_glass_material_mutex);
        materials = g_glass_materials;
      }
      std::uint8_t* rows = job_data + 16u + static_cast<std::size_t>(kInstanceCapacity) * 80u + 96u;
      std::memcpy(rows, fog_rows.data(), 32u);
      if (!materials.empty()) {
        std::memcpy(rows + 32u, materials.data(), std::min<std::size_t>(materials.size(), kGlassMaterialCapacity) * 16u);
      }
      // Dec 12 2026: row 262 (after the 254 materials) = this frame's TAA jitter (MainViewEntry::jitter; w 0 = unknown).
      std::array<float, 4> jitter = {};
      std::array<float, 4> depth_terms = {};
      std::array<float, 4> xy_terms = {};
      if (!MainJitterFor(chosen, &jitter, &depth_terms, &xy_terms)) {
        jitter = {};
        depth_terms = {};
        xy_terms = {};
      }
      if constexpr (renodx::games::detroitbecomehuman::kTestLogs) {
        const std::lock_guard lock(g_glass_jitter_mutex);
        g_glass_row_jitter[g_glass_row_jitter_count % g_glass_row_jitter.size()] = jitter;
        ++g_glass_row_jitter_count;
      }
      // Rows 260 / 261 / 262 (after the 252 materials): the raster's x / y terms, its depth terms, the frame's jitter.
      std::memcpy(rows + 32u + static_cast<std::size_t>(kGlassMaterialCapacity) * 16u, xy_terms.data(), 16u);
      std::memcpy(rows + 32u + static_cast<std::size_t>(kGlassMaterialCapacity + 1u) * 16u, depth_terms.data(), 16u);
      std::memcpy(rows + 32u + static_cast<std::size_t>(kGlassMaterialCapacity + 2u) * 16u, jitter.data(), 16u);
    }
    // Row 263 (RT review 4, Dec 9 2026): the bound layout's b25 / b26 storage-buffer counts, w 1 = valid; GiZone returns
    // black for a zone whose hash / coords buffer number is out of range.
    if (slot.jobs.size >= 16u + static_cast<VkDeviceSize>(kInstanceCapacity) * 80u + 263u * 16u + 16u) {
      const std::array<std::uint32_t, 4> limits = {counts[1], counts[2], 0u, on ? 1u : 0u};
      std::memcpy(job_data + 16u + static_cast<std::size_t>(kInstanceCapacity) * 80u + 263u * 16u, limits.data(), 16u);
    }
    g_gi_fills.fetch_add(on ? 1u : 0u, std::memory_order_relaxed);
  }
  std::array<std::uint32_t, 5> moving_counts = {};  // [0] all moving instances, [1..4] by kind
  std::uint32_t moving_left_out = 0u;
  for (std::uint32_t i = 0u; i < count; ++i) {
    pending[i].instance.instanceCustomIndex = i & 0xFFFFFFu;
    // Moving meshes carry what this fill did to their structure (bits 24-26; their flags are 0 otherwise, so the
    // jobs stay sorted for the ghost append's search: every value below bit 31 sorts before its candidates).
    std::uint32_t job_flags = pending[i].flags;
    if (pending[i].dyn_id != 0u && (job_flags & 0x80000000u) == 0u) {
      const auto found = moving_kind.find(pending[i].dyn_id);
      const std::uint32_t kind = found != moving_kind.end() ? found->second : 4u;
      job_flags |= kind << 24u;
      ++moving_counts[0];
      ++moving_counts[kind];
      // Switch bits: 1 first built, 2 another object's positions, 4 left with earlier positions (kind 4); kind 3
      // (refit or rebuilt with its own positions) is never left out. (Until the next build, bit 4 meant kind 3.)
      const std::uint32_t kind_bit = kind == 1u ? 1u : (kind == 2u ? 2u : (kind == 4u ? 4u : 0u));
      if ((movers_out & kind_bit) != 0u && pending[i].instance.mask != 0u) {
        pending[i].instance.mask = 0u;  // no ray hits it this frame
        ++moving_left_out;
      }
    }
    instance_data[i] = pending[i].instance;
    if (leaf_table != nullptr) std::memcpy(leaf_table + i * 64u, pending[i].leaf.data(), 64u);
    if (glass_normal_rows != nullptr) std::memcpy(glass_normal_rows + i * 16u, pending[i].glass_normals.data(), 16u);
    if (material_rows != nullptr) std::memcpy(material_rows + i * 16u, pending[i].material_row.data(), 16u);
    if (brdf_rows != nullptr) std::memcpy(brdf_rows + i * 16u, pending[i].brdf_row.data(), 16u);
    if (brdf_rows2 != nullptr) std::memcpy(brdf_rows2 + i * 16u, pending[i].brdf_row.data() + 4, 16u);
    std::memcpy(job_data + 16u + i * 16u, &pending[i].matrix, 8u);
    std::memcpy(job_data + 16u + i * 16u + 8u, &i, 4u);
    std::memcpy(job_data + 16u + i * 16u + 12u, &job_flags, 4u);
  }
  if (AoRayProbeOn()) {
    // The AO ray probe (test builds): what each placed instance of this fill is (instance index = job index).
    std::vector<AoRayProbeInstance> infos(count);
    for (std::uint32_t i = 0u; i < count; ++i) {
      const auto& p = pending[i];
      auto& info = infos[i];
      info.mesh = p.mesh;
      if (p.record >= g_pool.size()) continue;
      const auto& r = g_pool[p.record];
      info.vs_hash = r.vs_hash;
      info.triangles = r.index_count / 3u;
      info.object = r.object_index;
      info.state = r.state;
      const bool moving = p.mesh < sc.blas.size() && sc.blas[p.mesh].dynamic;
      info.kind = static_cast<std::uint8_t>((moving ? 1u : 0u) | (r.matrix_buffer == 0u ? 2u : 0u)
                                            | (r.character_shader ? 4u : 0u) | (r.skin_output ? 8u : 0u) | 16u);
    }
    NoteAoRayProbeFill(static_cast<std::uint32_t>(sc.fill_serial & 0xFFFFFFFFull), std::move(infos));
  }
  // The rest are inactive: structure reference 0 (Vulkan leaves such instances out of the build).
  // Until Dec 1 they pointed at the placeholder with the identity transform, i.e. thousands of
  // overlapping instances at the camera (view-space origin) that rays from the camera stepped through.
  // Slots never filled yet get inactive instances everywhere first (their top-level build may be
  // recorded before their first fill).
  if (sc.fallback_reference != 0u) {
    for (std::uint32_t s = 0u; s < kSceneSlots; ++s) {
      auto& other = sc.slots[s];
      if (other.initialised || s == slot_index) continue;
      auto* other_data = static_cast<VkAccelerationStructureInstanceKHR*>(other.instances.mapped);
      for (std::uint32_t i = 0u; i < kInstanceCapacity; ++i) other_data[i] = InactiveInstance();
      const std::uint32_t zero = 0u;
      std::memcpy(other.jobs.mapped, &zero, 4u);
      other.initialised = true;
    }
  }
  // (With the ghost passes the GPU makes every slot from `count` on inactive before the top-level
  // build; reading back ghosts here would only cost time. Without them, the slots this fill no longer
  // uses: up to last fill's count, tracked on the CPU instead of read back from mapped GPU memory.)
  if (!slot.ghost_passes) {
    const std::uint32_t used_before = std::min(std::max(slot.last_count, count), kInstanceCapacity);
    for (std::uint32_t i = count; i < used_before; ++i) instance_data[i] = InactiveInstance();
  }
  slot.last_count = slot.ghost_passes ? kInstanceCapacity : count;
  slot.initialised = sc.fallback_reference != 0u;
  sc.placed_prev = count;
  {
    // The frame (detroit_rt_scene_ghosts.glsli RtSceneFrame): camera, fill number, ghost settings.
    // The slot's last frame has finished (fence above), so nothing reads it now.
    std::array<std::uint32_t, 8> words = {};
    words[0] = static_cast<std::uint32_t>(sc.fill_serial & 0xFFFFFFFFull);
    // Bit 0: ghosts this frame (bit 1 would freeze them, bit 2 would append copies of on-screen
    // objects as before Dec 1; both unused). F10 test step 4 (index 3) switches the ghosts off, as "no
    // camera" does; the passes still run.
    words[1] = (ReflectionGhostsEnabled() && g_ghosts_live.load(std::memory_order_relaxed)
                && g_test_step.load(std::memory_order_relaxed) != 3 && slot.camera_valid && sc.fallback_reference != 0u)
                   ? 1u
                   : 0u;
    words[2] = kGhostLifetimeFills;
    words[3] = ReflectionGhostMinStable();
    words[4] = static_cast<std::uint32_t>(sc.fallback_reference & 0xFFFFFFFFull);
    words[5] = static_cast<std::uint32_t>(sc.fallback_reference >> 32u);
    // The frame's camera disagreed with the game's (Dec 1 test 6: the frames before a re-sync had
    // 1.5 M ray starts inside copies of on-screen objects): bit 3 = store no ghost this frame (the
    // world matrices would be off), words 6/7 = how far the camera may be off (metres, radians), by
    // which the append pass widens its duplicate check.
    // Same-spot copies (Dec 1): bit 5 = the spot tables are kept (the budget pass clears them), so the
    // passes note and count copies; bit 4 = copies are left out (RtPocGhostCopies or the F7 shot).
    if ((words[1] & 1u) != 0u && sc.ghost_budget_pipeline != VK_NULL_HANDLE) {
      words[1] |= 32u;
      if (ReflectionGhostCopiesOut()) words[1] |= 16u;
    }
    // Bit 6 (Dec 4 2026 night): the append pass's wide check (rt_poc.hpp ReflectionGhostWide).
    if ((words[1] & 1u) != 0u && ReflectionGhostWide()) words[1] |= 64u;
    // Bit 7 (Dec 8 2026): remembered copies cast no RT sun shadow (RtPocShadowGhosts=0; default 1).
    {
      static const bool shadow_ghosts = ReadPresetValue("RtPocShadowGhosts", 1.f) >= 0.5f;
      if (!shadow_ghosts) words[1] |= 128u;
      // Bit 8 (Dec 8 2026): remembered copies the view reaches are kept for every ray (RtPocGhostsInView=1; default 0).
      static const bool in_view_ghosts = ReadPresetValue("RtPocGhostsInView", 0.f) >= 0.5f;
      if (in_view_ghosts) words[1] |= 256u;
    }
    if ((words[1] & 1u) != 0u && (slot.camera_off_move > 0.f || slot.camera_off_turn > 0.f)) {
      words[1] |= 8u;
      std::memcpy(&words[6], &slot.camera_off_move, 4u);
      std::memcpy(&words[7], &slot.camera_off_turn, 4u);
      ++sc.stats.uncertain_fills;
    }
    // Ghost budget (RtPocGhostBudget; 0 = none): ghosts kept by importance (detroit_rt_scene_ghost_budget).
    // Word 1: how far remembered objects may be (metres, float bits; RtPocGhostReachM).
    const float reach = ReflectionGhostReach();
    std::uint32_t reach_bits = 0u;
    std::memcpy(&reach_bits, &reach, 4u);
    // The ghost budget: the set one (RtPocGhostBudget / cost-driven; 0 = none), but never more than the
    // instance slots this fill leaves free (Dec 1 review R3): past the capacity the append used to drop
    // ghosts in thread order; the budget pass leaves out the least important ones instead (from last
    // frame's counts, so a few may still not fit; counted as "over the instance capacity").
    std::uint32_t ghost_budget = ReflectionGhostBudget();
    const std::uint32_t room =
        kInstanceCapacity > count + kGhostCapacityMargin ? kInstanceCapacity - count - kGhostCapacityMargin : 1u;
    if (ghost_budget == 0u || ghost_budget > room) ghost_budget = room;
    g_ghost_budget_effective.store(ghost_budget, std::memory_order_relaxed);
    // Words 2-3 (Dec 8 2026): the camera's tan of half the field of view, for the append pass's in-view test.
    const float tan_x = ssgi_state::g_tan_half_fov_x.load(std::memory_order_relaxed);
    const float tan_y = ssgi_state::g_tan_half_fov_y.load(std::memory_order_relaxed);
    std::uint32_t tan_x_bits = 0u, tan_y_bits = 0u;
    if (tan_x > 0.f && tan_y > 0.f && tan_x < 100.f && tan_y < 100.f) {
      std::memcpy(&tan_x_bits, &tan_x, 4u);
      std::memcpy(&tan_y_bits, &tan_y, 4u);
    }
    {
      static std::atomic<std::uint32_t> view_logs{0u};
      if ((sc.fill_serial % 3000u) == 0u && view_logs.fetch_add(1u, std::memory_order_relaxed) < 20u) {
        Log(std::format("RT shadows: remembered copies cast sun shadows only wholly outside the view (tan half fov "
                        "{:.3f} x {:.3f}{}); RtPocShadowGhosts {}",
                        tan_x, tan_y, tan_x_bits == 0u ? ", not known: all cast" : "",
                        (words[1] & 128u) != 0u ? "0 (none cast)" : "1"));
      }
    }
    const std::array<std::uint32_t, 4> budget_words = {ghost_budget, reach_bits, tan_x_bits, tan_y_bits};
    // Root cause C (Dec 12 2026, notes\Workflow\Band-aids.md): remembered objects are stored (world = inverse view x
    // the draw's _mModelView) and placed back (view x world) with the game's exact view of this fill's frame: its own
    // S_PASS _mView, read at that frame's main-view draws (NoteMainViewFor), the same frame as the on-screen
    // instances' _mModelView. The RT pass's chained camera (slot.camera_*: last frame's x the SSR pass's
    // view-to-previous motion) drifts while walking, and copies stored with it sat a few cm off their objects (the
    // band-aids: the wide check, RT AO and sun shadows leaving remembered copies out). Without that view, or with test
    // builds' "ghostcam=0", the chained camera (as before).
    std::array<float, 16> ghost_view = slot.camera_view;
    std::array<float, 16> ghost_inv_view = slot.camera_inv_view;
    slot.ghost_exact = false;
    {
      std::array<float, 16> exact_view = {};
      const bool have_exact = chosen != 0u && MainViewFor(chosen, &exact_view);
      if (have_exact) {
        const std::array<float, 16> exact_inv = RigidInverse(exact_view);
        // How far the chained camera is from the exact one (both map view -> world): position and rotation.
        static std::array<float, 3> last_gap = {};
        const std::array<float, 3> gap = {slot.camera_inv_view[12] - exact_inv[12], slot.camera_inv_view[13] - exact_inv[13],
                                          slot.camera_inv_view[14] - exact_inv[14]};
        const double gap_m = std::sqrt(static_cast<double>(gap[0]) * gap[0] + static_cast<double>(gap[1]) * gap[1]
                                       + static_cast<double>(gap[2]) * gap[2]);
        const double step_m = std::sqrt(static_cast<double>(gap[0] - last_gap[0]) * (gap[0] - last_gap[0])
                                        + static_cast<double>(gap[1] - last_gap[1]) * (gap[1] - last_gap[1])
                                        + static_cast<double>(gap[2] - last_gap[2]) * (gap[2] - last_gap[2]));
        last_gap = gap;
        double trace = 0.0;
        for (int column = 0; column < 3; ++column) {
          for (int row = 0; row < 3; ++row) {
            trace += static_cast<double>(slot.camera_inv_view[column * 4 + row]) * exact_inv[column * 4 + row];
          }
        }
        const double turn_deg = std::acos(std::clamp((trace - 1.0) * 0.5, -1.0, 1.0)) * 57.29577951308232;
        if (std::isfinite(gap_m) && std::isfinite(step_m) && std::isfinite(turn_deg) && gap_m < 1000.0) {
          const auto um = static_cast<std::uint64_t>(gap_m * 1.0e6);
          const auto step_um = static_cast<std::uint64_t>(step_m * 1.0e6);
          const auto mdeg = static_cast<std::uint64_t>(turn_deg * 1000.0);
          g_ghost_cam_gap_um_sum.fetch_add(um, std::memory_order_relaxed);
          for (auto* m : {&g_ghost_cam_gap_um_max, &g_ghost_cam_step_um_max, &g_ghost_cam_turn_mdeg_max}) {
            const std::uint64_t v = m == &g_ghost_cam_gap_um_max ? um : (m == &g_ghost_cam_step_um_max ? step_um : mdeg);
            std::uint64_t old = m->load(std::memory_order_relaxed);
            while (v > old && !m->compare_exchange_weak(old, v, std::memory_order_relaxed)) {
            }
          }
        }
        if (g_ghost_exact_camera_live.load(std::memory_order_relaxed) != 0) {
          ghost_view = exact_view;
          ghost_inv_view = exact_inv;
          slot.ghost_exact = true;
          g_ghost_cam_exact_fills.fetch_add(1u, std::memory_order_relaxed);
        } else {
          g_ghost_cam_chain_fills.fetch_add(1u, std::memory_order_relaxed);
        }
      } else {
        g_ghost_cam_no_view_fills.fetch_add(1u, std::memory_order_relaxed);
      }
    }
    // Items 27, 28, 32 (Dec 12 2026, root C): with this fill's remembered objects placed by the exact view, no wide check
    // (bit 6). The last fill's choice also goes to RT AO (GhostWorkaroundsNeeded).
    if (slot.ghost_exact && g_ghost_rules_live.load(std::memory_order_relaxed)) words[1] &= ~64u;
    g_last_fill_ghost_exact.store(slot.ghost_exact, std::memory_order_relaxed);
    auto* frame = static_cast<std::uint8_t*>(slot.frame.mapped);
    if (frame != nullptr) {
      std::memcpy(frame, slot.camera_inv_view.data(), 64u);
      std::memcpy(frame + 64u, slot.camera_view.data(), 64u);
      std::memcpy(frame + 128u, words.data(), sizeof(words));
      std::memcpy(frame + 160u, budget_words.data(), sizeof(budget_words));
      std::memcpy(frame + 176u, ghost_inv_view.data(), 64u);
      std::memcpy(frame + 240u, ghost_view.data(), 64u);
    }
  }
  std::memcpy(job_data, &count, 4u);
  {
    const std::uint32_t ray_mask = g_ray_mask.load(std::memory_order_relaxed);
    std::memcpy(job_data + 8u, &ray_mask, 4u);
    // Header word 3: bit 1 "aim everything" (RtPocAimDebug, the aim trace only); bit 2 RT specular occlusion
    // (Dec 2), bit 3 its debug view, bits 8-15 its radius in decimetres.
    const int spec_occ = SpecularOcclusionMode();
    const auto radius_dm =
        static_cast<std::uint32_t>(std::clamp(SpecularOcclusionRadius() * 10.f + 0.5f, 1.f, 255.f));
    const std::uint32_t flags = (AimDebugAtStartup() ? 2u : 0u) | (spec_occ >= 1 ? 4u : 0u)
                                | (spec_occ == 2 ? 8u : 0u) | (radius_dm << 8u) | (GiProbeEnabled() ? 16u : 0u)
                                | (GameNormalsEnabled() ? 0u : 32u)   // bit 5: RT GI without unflagged game normals
                                | (GiDenoiseEnabled() ? 0u : 64u);    // bit 6: RT GI white-noise rays (before Dec 2 pm)
    std::memcpy(job_data + 12u, &flags, 4u);
  }
  if (sc.boost_fills != 0u) --sc.boost_fills;
  sc.no_room_fills = no_room ? sc.no_room_fills + 1u : 0u;
  if (count > 0u && sc.fallback_reference != 0u) ++sc.fills;
  ++sc.stats.fills;
  sc.stats.fill_instances += count;
  sc.stats.fill_records += used_records;
  sc.stats.last_instances = count;
  {
    // What this fill did, for the pop lines (the trace of this pass is read a few fills later).
    FillInfo& info = sc.fill_info[slot.record % sc.fill_info.size()];
    info.record = slot.record;
    info.placed = count;
    info.built = static_cast<std::uint32_t>(sc.stats.builds - builds_before);
    info.dropped = static_cast<std::uint32_t>(sc.stats.evictions - evictions_before);
    info.rebuilt = static_cast<std::uint32_t>(sc.stats.rebuilds - rebuilds_before);
    info.camera = slot.camera_kind;
    info.slot = slot_index;
    info.refit = builds_submitted ? static_cast<std::uint32_t>(refit.size()) : 0u;
    info.moving = moving_counts[0];
    info.moving_new = moving_counts[1];
    info.moving_other = moving_counts[2];
    info.moving_stale = moving_counts[4];
    info.moving_out = moving_left_out;
  }
  if (SwitchReportOpen()) {
    // Test builds: how fast the new view's meshes came in (camera switch report).
    NoteSwitchEvent(std::format("scene fill: {} objects placed, {} new meshes built, {} rebuilt, {} moving left with "
                                "earlier positions{}{}",
                                count, sc.stats.builds - builds_before, sc.stats.rebuilds - rebuilds_before,
                                moving_counts[4], sc.boost_fills != 0u ? " (build boost on)" : "",
                                no_room ? " (NO ROOM for some)" : ""));
  }
  return true;
}

