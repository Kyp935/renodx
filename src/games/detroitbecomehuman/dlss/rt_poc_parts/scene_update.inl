// Recording the scene update, submit handling, block pools, the shadow probe.
// Part of rt_poc.cpp: included at its original place inside it (rebuild Phase 2, Dec 11 2026: the code
// was moved unchanged, in the same order; not a standalone header).

// Records a frame's scene update for slot `slot_index` (under g_scene_mutex): the colour memory and ghost
// counters to the readback copy and the clears asked for, the instance transforms, the remembered objects
// (ghost passes) and the top-level build, then a build -> trace barrier. At the SSR pass it goes into the
// game's command buffer with the RT pass's layout (set 2 only: the game's sets 0-1 and push constants stay
// valid).
void RecordSceneUpdate(VkCommandBuffer cb, std::uint32_t slot_index, VkPipelineLayout layout, VkPipeline instances,
                       VkPipeline ghost_clear, VkPipeline ghost_budget, VkPipeline ghost_append) {
  const gpu_crash::Scope crash_mark(cb, gpu_crash::Pass::kRtSceneUpdate);
  auto& sc = g_scene;
  auto& slot = sc.slots[slot_index];
  // This frame's skinning and earlier traces of the moving meshes are done.
  Barrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_WRITE_BIT,
          VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
          VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR
              | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
  // Colour memory: the counters so far go to the host-visible copy (read by the 5-s log line); the
  // cells are cleared when asked (start, camera space restart, after the F7 why map).
  if (sc.memory.buffer != VK_NULL_HANDLE && g_vk.cmd_copy_buffer != nullptr && g_vk.cmd_fill_buffer != nullptr) {
    Barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
    // First the copies to the host-visible buffer, then (after a barrier) the clears.
    const bool first_use = !sc.memory_stats_zeroed;
    const bool ghost_table = sc.ghost_state.buffer != VK_NULL_HANDLE;
    // The last SSR pass's frame counters and ghost counters go to THIS slot's part of the readback
    // buffer: the CPU reads it at this slot's next fill, after this submit has finished.
    const VkDeviceSize frame_region =
        kReadbackFrameOffset + static_cast<VkDeviceSize>(slot_index) * kFrameRegionWords * 4u;
    if (!first_use) {
      VkBufferCopy region = {};
      region.size = kMemoryStatsCount * 4u;
      g_vk.cmd_copy_buffer(cb, sc.memory_stats.buffer, sc.memory_stats_readback.buffer, 1u, &region);
      VkBufferCopy frame_copy = {};
      frame_copy.srcOffset = kMemoryStatsCount * 4u;
      frame_copy.dstOffset = frame_region;
      frame_copy.size = kFrameStatsWords * 4u;
      g_vk.cmd_copy_buffer(cb, sc.memory_stats.buffer, sc.memory_stats_readback.buffer, 1u, &frame_copy);
    }
    // Ghost scenery: last frame's eight counters to the readback copy (words 8-15, and the frame
    // region), then they restart; the whole table is cleared at the first use and when the RT world
    // space restarts.
    if (ghost_table && sc.ghost_state_cleared) {
      VkBufferCopy ghost_region = {};
      ghost_region.srcOffset = 0u;
      ghost_region.dstOffset = 8u * 4u;
      ghost_region.size = kGhostCounterBytes;
      g_vk.cmd_copy_buffer(cb, sc.ghost_state.buffer, sc.memory_stats_readback.buffer, 1u, &ghost_region);
      ghost_region.dstOffset = frame_region + kFrameStatsWords * 4u;
      g_vk.cmd_copy_buffer(cb, sc.ghost_state.buffer, sc.memory_stats_readback.buffer, 1u, &ghost_region);
      // Which meshes the remembered objects use (Dec 8 2026; read by EvictLeastUsed, a frame or two late).
      if (sc.ghost_radius_cleared) {
        VkBufferCopy used_region = {};
        used_region.srcOffset = kGhostUsedOffset;
        used_region.dstOffset = kReadbackGhostUsedOffset;
        used_region.size = kGhostUsedBytes;
        g_vk.cmd_copy_buffer(cb, sc.ghost_state.buffer, sc.memory_stats_readback.buffer, 1u, &used_region);
      }
    }
    Barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
    if (first_use) {
      g_vk.cmd_fill_buffer(cb, sc.memory_stats.buffer, 0u, VK_WHOLE_SIZE, 0u);
      sc.memory_stats_zeroed = true;
    } else {
      // This pass's frame counters start at 0, labelled with its number.
      g_vk.cmd_fill_buffer(cb, sc.memory_stats.buffer, (kMemoryStatsCount + 1u) * 4u, (kFrameStatsWords - 1u) * 4u, 0u);
      g_vk.cmd_fill_buffer(cb, sc.memory_stats.buffer, kMemoryStatsCount * 4u, 4u, slot.record);
    }
    if (g_memory_reset.exchange(false, std::memory_order_acq_rel)) {
      g_vk.cmd_fill_buffer(cb, sc.memory.buffer, 0u, VK_WHOLE_SIZE, 0u);
      ++sc.memory_clears;
    }
    if ((!sc.object_colour_cleared || g_object_colour_reset.exchange(false, std::memory_order_acq_rel))
        && sc.object_colour.buffer != VK_NULL_HANDLE) {
      // Each entry carries its mesh's generation, so reused mesh ids never take an old colour; only
      // the first use (garbage memory) needs a clear.
      g_vk.cmd_fill_buffer(cb, sc.object_colour.buffer, 0u, VK_WHOLE_SIZE, 0u);
      sc.object_colour_cleared = true;
    }
    if (sc.object_colour.buffer != VK_NULL_HANDLE && g_distance_map_reset.exchange(false, std::memory_order_acq_rel)) {
      // After a mission load: the sky and distance map (after the object and surface colours, which carry
      // their mesh's generation and need no clear).
      const VkDeviceSize map_offset =
          static_cast<VkDeviceSize>(kGhostIds) * 16u + (VkDeviceSize{1} << 20u) * 16u;
      g_vk.cmd_fill_buffer(cb, sc.object_colour.buffer, map_offset, VK_WHOLE_SIZE, 0u);
    }
    if (ghost_table) {
      const bool clear_all = !sc.ghost_state_cleared || g_ghost_reset.exchange(false, std::memory_order_acq_rel);
      // Everything but the meshes' radius array (written when meshes are built; the ghost budget).
      g_vk.cmd_fill_buffer(cb, sc.ghost_state.buffer, 0u, clear_all ? kGhostRadiusOffset : kGhostCounterBytes, 0u);
      if (clear_all) {
        g_vk.cmd_fill_buffer(cb, sc.ghost_state.buffer, kGhostRadiusOffset + kGhostRadiusBytes,
                             kGhostBudgetBytes + kGhostSpotBytes, 0u);
        // The hold slots too (Dec 8 2026 bug skim: held objects kept old-world matrices after a restart / load).
        g_vk.cmd_fill_buffer(cb, sc.ghost_state.buffer, kSmapHoldOffset, kSmapHoldBytes, 0u);
        g_smap_reset.store(true, std::memory_order_release);
      }
      sc.ghost_state_cleared = true;
    }
    Barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_HOST_BIT,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_HOST_READ_BIT);
  }
  // Instance transforms (set 2 only: the game's sets 0-1 and push constants stay valid).
  g_vk.cmd_bind_pipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, instances);
  g_vk.cmd_bind_sets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 2u, 1u, &slot.set, 0u, nullptr);
  g_vk.cmd_dispatch(cb, (kInstanceCapacity + 63u) / 64u, 1u, 1u);
  if (ReflectionGhostsEnabled() && ghost_clear != VK_NULL_HANDLE
      && ghost_append != VK_NULL_HANDLE && sc.ghost_state.buffer != VK_NULL_HANDLE) {
    // Ghost scenery: every free slot inactive (it writes other slots than the instance pass), then
    // the ghosts into the free slots (they read the ghost table the instance pass wrote).
    g_vk.cmd_bind_pipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ghost_clear);
    g_vk.cmd_dispatch(cb, (kInstanceCapacity + 63u) / 64u, 1u, 1u);
    // Ghost budget: this frame's threshold from last frame's importance counts (workgroup 0); all 32
    // workgroups clear the same-spot tables (the next fill's placed spots, this fill's remembered ones).
    if (ghost_budget != VK_NULL_HANDLE) {
      g_vk.cmd_bind_pipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ghost_budget);
      g_vk.cmd_dispatch(cb, 32u, 1u, 1u);
    }
    Barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    g_vk.cmd_bind_pipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ghost_append);
    g_vk.cmd_dispatch(cb, (kGhostCells + 63u) / 64u, 1u, 1u);
    slot.ghost_passes = true;
  }
  Barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
          VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
          VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR);
  VkAccelerationStructureGeometryKHR geometry;
  VkAccelerationStructureBuildGeometryInfoKHR build = TlasBuildInfo(slot, &geometry);
  build.scratchData.deviceAddress = AlignUp(slot.tlas_scratch.address, kAsAlignment);
  VkAccelerationStructureBuildRangeInfoKHR range = {};
  range.primitiveCount = kInstanceCapacity;
  const VkAccelerationStructureBuildRangeInfoKHR* ranges = &range;
  g_vk.cmd_build_as(cb, 1u, &build, &ranges);
  Barrier(cb, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR);
  slot.tlas_built = true;
}



// Under g_scene_mutex, at present: the RTAO line every 5 s while anything happened.
// Test builds (Dec 4 2026, the author: "detailed logging to catch as much issues as we can"): every 5 s, the support pass,
// RT GI's history and images, and how many state changes there were (the "state:" lines say which).
void LogDiagOverview() {
  if constexpr (renodx::games::detroitbecomehuman::kTestLogs) {
    static std::uint64_t last_ms = 0u;
    const std::uint64_t now = NowMs();
    if (last_ms == 0u) last_ms = now;
    if (now - last_ms < 5000u) return;
    const double seconds = static_cast<double>(now - last_ms) / 1000.0;
    last_ms = now;
    std::array<std::uint32_t, 4> support = {};
    for (std::size_t i = 0u; i < support.size(); ++i) support[i] = g_support_frames[i].exchange(0u, std::memory_order_relaxed);
    const std::uint32_t refused = g_support_refused.exchange(0u, std::memory_order_relaxed);
    std::array<std::uint32_t, 5> gi = {};
    for (std::size_t i = 0u; i < gi.size(); ++i) gi[i] = g_gi_history_by[i].exchange(0u, std::memory_order_relaxed);
    const std::uint32_t gi_new = g_gi_image_new.exchange(0u, std::memory_order_relaxed);
    const std::uint32_t gi_reused = g_gi_image_reused.exchange(0u, std::memory_order_relaxed);
    const std::uint32_t gi_missing = g_gi_missing.exchange(0u, std::memory_order_relaxed);
    std::array<std::uint32_t, static_cast<std::size_t>(DiagState::kCount)> changes = {};
    std::array<std::uint32_t, static_cast<std::size_t>(DiagState::kCount)> suppressed = {};
    {
      const std::lock_guard lock(g_diag_mutex);
      for (std::size_t i = 0u; i < changes.size(); ++i) {
        changes[i] = g_diag_states[i].changes_window;
        suppressed[i] = g_diag_states[i].suppressed_window;
        g_diag_states[i].changes_window = g_diag_states[i].logged_window = g_diag_states[i].suppressed_window = 0u;
      }
    }
    const std::uint32_t support_total = support[0] + support[1] + support[2] + support[3];
    const std::uint32_t gi_total = gi_new + gi_reused;
    if (support_total == 0u && gi_total == 0u && gi_missing == 0u && changes[0] + changes[1] + changes[2] + changes[3] == 0u) {
      return;
    }
    TestLog(std::format(
        "overview: over {:.1f} s: support pass (Reflections Shown = Game's Own with RT GI / RTAO / RT shadows) {} frames: "
        "after SSSR's trace {}, after the game's ray march {}, after SSSR's compare trace {}, after SSSR refused {}; "
        "REFUSED {}; RT GI in the GI composite {} frames: on this frame's GI image {}, on the SAME image as the frame "
        "before {} (the RT pass did not run that frame), RT GI on but NO fresh image {}; GI history kept {}, restarted "
        "by the game's reset {}, at confirmed camera jumps {}, at a gap or the first frame {}, by the test cut {}; state "
        "changes: RT effects {}, RTAO {}, RT GI {}, RT sun shadows {} (lines left out as too many: {}, {}, {}, {})",
        seconds, support_total, support[0], support[1], support[2], support[3], refused, gi_total, gi_new, gi_reused,
        gi_missing, gi[0], gi[1], gi[2], gi[3], gi[4], changes[0], changes[1], changes[2], changes[3], suppressed[0],
        suppressed[1], suppressed[2], suppressed[3]));
  }
}

void LogAoStats() {
  static std::uint64_t last_ms = 0u;
  const std::uint64_t now = NowMs();
  if (last_ms == 0u) last_ms = now;
  if (now - last_ms < 5000u) return;
  auto& s = g_ao_stats;
  const double seconds = static_cast<double>(now - last_ms) / 1000.0;
  last_ms = now;
  if (s.taken == 0u && s.no_scene == 0u) {
    s = {};
    return;
  }
  namespace xegtao = renodx::games::detroitbecomehuman::dlss::xegtao;
  const auto copies_per = [](std::uint64_t n) {
    return g_pass_copies.fills != 0u ? static_cast<double>(n) / static_cast<double>(g_pass_copies.fills) : 0.0;
  };
  // RTAO history (Dec 2): the history pass's counters, summed per frame by xegtao_runtime.cpp.
  std::array<std::uint64_t, 8> h = {};
  for (std::size_t i = 0u; i < h.size(); ++i) h[i] = xegtao::g_rtao_history_stats[i].exchange(0u, std::memory_order_relaxed);
  const double pixels = static_cast<double>(std::max<std::uint64_t>(h[0], 1u));
  const int history_live = xegtao::g_rtao_history_live.load(std::memory_order_relaxed);
  const bool history_on = history_live >= 0 ? history_live == 1 : AoHistoryEnabled();
  TestLog(std::format(
      "RTAO: over {:.1f} s: AO passes tracing the last finished scene {} (no finished scene {}, scene too old: nothing "
      "filled it lately {}); at camera cuts (aocut {}): frames not traced {}, history restarts {}; camera written at "
      "the submit {} (the scene changed before the submit {}, no fresh camera {}); camera move from that scene's "
      "frame {:.1f} mm mean, {:.1f} mm max; AO trace + denoise GPU time (smoothed) {:.2f} ms; AO status {}; "
      "left out per fill: depth prepass copies of a main-pass draw {:.0f}, other repeats of a static mesh {:.0f}, "
      "of a moving mesh {:.0f}; history {} (up to {} frames): step to the previous AO frame's camera written {}, "
      "{} frames counted, surface pixels with a usable history {:.1f} % (found through last frame's motion vectors "
      "{:.2f} %; motion vectors {}, copies recorded {}), frames per pixel {:.1f} mean, pixels with under 4 frames "
      "{:.1f} %, history pulled toward this frame (moving things, light changes) {:.2f} %, history shown without a "
      "scene {:.0f} pixels per frame",
      seconds, s.taken, s.no_scene, s.scene_too_old, g_ao_cut_skip_live.load(std::memory_order_relaxed) ? "on" : "off", s.cut_trace_skipped,
      s.cut_history_dropped, s.written, s.stale_at_submit, s.no_camera,
      s.written != 0u ? s.move_sum_m * 1000.0 / static_cast<double>(s.written) : 0.0, s.move_max_m * 1000.0,
      xegtao::g_gpu_time_ms.load(std::memory_order_relaxed),
      xegtao::StatusText(static_cast<xegtao::Status>(xegtao::g_status.load(std::memory_order_relaxed)),
                         static_cast<xegtao::FallbackReason>(xegtao::g_fallback_reason.load(std::memory_order_relaxed))),
      copies_per(g_pass_copies.prepass), copies_per(g_pass_copies.static_copies),
      copies_per(g_pass_copies.moving_copies), history_on ? "on" : "off", AoHistoryFrames(), s.history_written, h[7],
      100.0 * static_cast<double>(h[1]) / pixels, 100.0 * static_cast<double>(h[6]) / pixels,
      AoMotionEnabled() ? "on" : "off (RtPocAoMotion=0)", g_motion_copies, static_cast<double>(h[2]) / pixels,
      100.0 * static_cast<double>(h[3]) / pixels, 100.0 * static_cast<double>(h[4]) / pixels,
      h[7] != 0u ? static_cast<double>(h[5]) / static_cast<double>(h[7]) : 0.0));
  g_motion_copies = 0u;
  s = {};
  g_pass_copies = {};
}

#ifdef DETROIT_TEST_TOOLS
// The AO ray probe's 5-s line (test builds; under g_scene_mutex: remembered copies are named from sc.blas).
void LogAoRayProbeLocked() {
  static std::uint64_t last_ms = 0u;
  const std::uint64_t now = NowMs();
  if (last_ms == 0u) last_ms = now;
  if (now - last_ms < 5000u) return;
  last_ms = now;
  AoRayProbeWindow w;
  {
    std::lock_guard lock(g_ao_ray_probe_mutex);
    w = std::move(g_ao_ray_probe_window);
    g_ao_ray_probe_window = {};
    if (!AoRayProbeOn()) g_ao_ray_probe_fills.clear();
  }
  if (w.frames == 0u) {
    if (AoRayProbeOn()) TestLog("AO probe: on, but its pixel was not traced in the last 5 s (sky, no scene, or RTAO off)");
    return;
  }
  const auto state_text = [](std::uint8_t state) {
    std::string text;
    if ((state & kStateKnown) == 0u) text += "state unknown ";
    if ((state & kStateBlend) != 0u) text += "BLEND ";
    if ((state & kStateNoDepthWrite) != 0u) text += "NO-DEPTH-WRITE ";
    if ((state & kStateDepthEqual) != 0u) text += "depth-equal ";
    if ((state & kStateAlphaTest) != 0u) text += "ALPHA-TEST ";
    if (text.empty()) text = "opaque ";
    text.pop_back();
    return text;
  };
  std::vector<std::pair<std::uint64_t, AoRayProbeObject*>> ranked;
  for (auto& [key, object] : w.objects) {
    // Remembered copies and placed meshes this probe has no draw for: named from the mesh's structure.
    const std::uint32_t mesh = static_cast<std::uint32_t>(key & 0xFFFFFFFFull);
    if ((object.info.kind & 16u) == 0u && mesh < g_scene.blas.size()) {
      const auto& blas = g_scene.blas[mesh];
      object.info.mesh = mesh;
      object.info.vs_hash = blas.vs_hash;
      object.info.state = blas.state;
      object.info.triangles = blas.job.range.primitiveCount;
      object.info.kind = static_cast<std::uint8_t>(blas.dynamic ? 1u : 0u);
    }
    ranked.emplace_back(key, &object);
  }
  std::sort(ranked.begin(), ranked.end(),
            [](const auto& a, const auto& b) { return a.second->darkening > b.second->darkening; });
  const double rays = static_cast<double>(std::max<std::uint32_t>(w.rays, 1u));
  std::string list;
  for (std::size_t k = 0u; k < ranked.size() && k < 8u; ++k) {
    const auto& o = *ranked[k].second;
    const bool remembered = (ranked[k].first >> 32u) != 0u;
    const double distance = std::sqrt(static_cast<double>(o.origin[0]) * o.origin[0]
                                      + static_cast<double>(o.origin[1]) * o.origin[1]
                                      + static_cast<double>(o.origin[2]) * o.origin[2]);
    std::string kind = (o.info.kind & 1u) != 0u ? "moving" : "static";
    if ((o.info.kind & 2u) != 0u) kind += ", cloth (camera view)";
    if ((o.info.kind & 4u) != 0u) kind += ", character shader";
    if ((o.info.kind & 8u) != 0u) kind += ", skinning output";
    list += std::format(
        "{}{}) {} mesh {} vs {:08X} {}, {} triangles, object {}, {}{}: {:.1f} % of the darkening, rays {:.1f} %, nearest "
        "{:.1f} cm, mean {:.1f} cm, front faces {:.0f} %, origin {:.2f} m away ({:.2f}, {:.2f}, {:.2f})",
        k == 0u ? "" : "; ", k + 1u, remembered ? "REMEMBERED copy of" : "placed", ranked[k].first & 0xFFFFFFFFull,
        o.info.vs_hash, kind, o.info.triangles, o.info.object, state_text(o.info.state),
        o.not_opaque != 0u ? ", no opaque bit (alpha-tested)" : "",
        w.darkening > 0.0 ? 100.0 * o.darkening / w.darkening : 0.0, 100.0 * o.rays / rays, o.nearest * 100.0,
        o.rays != 0u ? o.t_sum * 100.0 / o.rays : 0.0, o.rays != 0u ? 100.0 * o.front / o.rays : 0.0, distance,
        o.origin[0], o.origin[1], o.origin[2]);
  }
  TestLog(std::format(
      "AO probe: AO pixel ({}, {}), view z {:.3f} m, surface point ({:.3f}, {:.3f}, {:.3f}) normal ({:.2f}, {:.2f}, "
      "{:.2f}) in the traced view; radius {:.2f} m, near {:.1f} cm (moving {:.1f} cm), ray mask {}; {} frames x 64 "
      "rays: darkening {:.1f} % (misses {:.1f} %, moving near hits dropped {}, frames whose fill was not known {}); "
      "objects by their share of the darkening: {}",
      w.pixel & 0xFFFFu, w.pixel >> 16u, w.view_z, w.point[0], w.point[1], w.point[2], w.normal[0], w.normal[1],
      w.normal[2], w.radius, w.near_t * 100.f, w.moving_near_t * 100.f, w.mask, w.frames,
      100.0 * w.darkening / rays, 100.0 * w.misses / rays, w.moving_dropped, w.fill_unknown,
      list.empty() ? std::string("none") : list));
}
#endif  // DETROIT_TEST_TOOLS

// M = to_view x inv_view (column-major: element (r, c) at [c * 4 + r]) as the rows 0-2 of a 3x4 (std140
// vec4s), in doubles (the views can be far from the world origin). False when not finite. `move`: the length
// of its translation (how far the camera moved between the two views).
bool RigidRows(const float* to_view, const float* inv_view, std::array<float, 12>* rows, double* move) {
  std::array<double, 16> m = {};
  for (int r = 0; r < 4; ++r) {
    for (int c = 0; c < 4; ++c) {
      double sum = 0.0;
      for (int k = 0; k < 4; ++k) {
        sum += static_cast<double>(to_view[k * 4 + r]) * static_cast<double>(inv_view[c * 4 + k]);
      }
      m[static_cast<std::size_t>(c * 4 + r)] = sum;
    }
  }
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 4; ++c) {
      (*rows)[static_cast<std::size_t>(r * 4 + c)] = static_cast<float>(m[static_cast<std::size_t>(c * 4 + r)]);
    }
  }
  for (const float v : *rows) {
    if (!std::isfinite(v)) return false;
  }
  *move = std::sqrt(m[12] * m[12] + m[13] * m[13] + m[14] * m[14]);
  return true;
}

// RTAO, under g_scene_mutex at the AO pass's submit: this frame's view -> the traced scene's view (rows 0-2
// of a 3x4, std140 vec4s) and info.x = 1, or info.x = 0 (no occlusion this frame) when the scene's slot was
// taken again, the RT world restarted or no fresh camera exists. RTAO history (Dec 2): also this frame's view
// -> the previous AO frame's view (byte 64) and the word at byte 112 = 1 when that frame's camera is known
// (same RT world); the history pass otherwise starts again from this frame.
// scene_built (RT review 1, Dec 9 2026): the scene's build signal is submitted and the game's submit waits for it; false:
// the history step is kept, info.x stays 0 (nothing traced this frame).
void WriteAoParams(const AoParams& entry, bool scene_built) {
  auto& sc = g_scene;
  auto* out = static_cast<std::uint8_t*>(entry.params);
  if (out == nullptr) return;
  const std::uint64_t epoch = g_world_epoch.load(std::memory_order_acquire);
  sssr::CameraMatrices camera = {};
  // Test builds: what this AO frame did, for the open camera switch report (rt_poc.hpp NoteSwitchEvent).
  const bool report = entry.history && SwitchReportOpen();
  if (!sssr::CopyCamera(&camera, sssr::SteadyNowMs())) {
    if (!entry.history) return;
    ++g_ao_stats.no_camera;
    g_prev_ao_view.valid = false;  // this frame's history is placed in an unknown view
    if (report) NoteSwitchEvent("AO: NOT traced (no fresh camera)");
    return;
  }
  // Camera cuts (Dec 4 2026, the author: after a Ctrl camera switch "areas of the room darken for a second before
  // fixing themselves", and turning RTAO off stopped it). The camera check holds a jump one frame before taking
  // it (ssr_capture.hpp), so at a real cut this frame's camera is still the old one; the next frame's camera is
  // right, but the scene it traces was filled with the held one. Both frames placed this frame's pixels several
  // metres off in the traced scene, and the history kept that occlusion for about a second (1/n blending). Those
  // frames trace nothing (the history pass shows its history), and the history restarts at the confirmed jump,
  // as Microsoft's RTAO and Kickstart RT restart theirs at a camera cut. A lone far snapshot that the next
  // frame does not confirm costs two frames without a new sample.
  const bool cut_rule = entry.history && g_ao_cut_skip_live.load(std::memory_order_relaxed);
  const bool held_now = g_camera_held_last.load(std::memory_order_relaxed);
  const bool jump_now = g_camera_kind_last.load(std::memory_order_relaxed) == 3u;
  if (entry.history) {
    std::array<float, 12> rows = {};
    double move = 0.0;
    if (cut_rule && jump_now) {
      ++g_ao_stats.cut_history_dropped;  // the step stays unknown: the history pass starts again
      if (report) NoteSwitchEvent("AO history RESTARTED (confirmed jump)");
    } else if (g_prev_ao_view.valid && g_prev_ao_view.epoch == epoch
               && RigidRows(g_prev_ao_view.view.data(), camera.inv_view, &rows, &move)) {
      const std::uint32_t known = 1u;
      std::memcpy(out + 64, rows.data(), sizeof(rows));
      std::memcpy(out + 64 + sizeof(rows), &known, sizeof(known));
      ++g_ao_stats.history_written;
      if (report) NoteSwitchEvent(std::format("AO history kept (camera {:.2f} m from the last AO frame's)", move));
    } else if (report) {
      NoteSwitchEvent("AO history restarted (the last AO frame's camera unknown, or the RT world restarted)");
    }
    g_prev_ao_view.valid = true;
    g_prev_ao_view.epoch = epoch;
    std::memcpy(g_prev_ao_view.view.data(), camera.view, sizeof(camera.view));
  }
  if (sc.slots[entry.slot].record != entry.record || entry.epoch != epoch) {
    if (entry.history) ++g_ao_stats.stale_at_submit;
    if (report) NoteSwitchEvent("AO: NOT traced (its scene changed before the submit)");
    return;
  }
  if (!scene_built) {
    if (report) NoteSwitchEvent("AO: NOT traced (its scene's build signal not submitted yet)");
    return;  // counted in AoSceneBuilt
  }
  if (cut_rule && (held_now || entry.scene_held)) {
    ++g_ao_stats.cut_trace_skipped;  // info.x stays 0: no new value this frame
    if (report) {
      NoteSwitchEvent(std::string("AO: NOT traced (held camera: ")
                      + (held_now && entry.scene_held ? "this frame's and the scene's" : held_now ? "this frame's" : "the traced scene's")
                      + "; the history is shown)");
    }
    return;
  }
  std::array<float, 12> rows = {};
  double move = 0.0;
  if (!RigidRows(entry.view.data(), camera.inv_view, &rows, &move)) {
    if (entry.history) ++g_ao_stats.no_camera;
    if (report) NoteSwitchEvent("AO: NOT traced (no camera step to the scene)");
    return;
  }
  if (report) {
    // Darkening check: a traced scene far from this frame's camera puts occlusion in the wrong places.
    NoteSwitchEvent(std::format("AO: traced; its scene's camera {:.2f} m from this frame's{}", move,
                                move > 0.5 ? " (FAR: wrong occlusion likely)" : ""));
  }
  if (!entry.history) {
    // RT sun shadows: the scene step only (rows 0-2, info.x = 1); info.z = 1: the scene is this frame's (Dec 12 2026,
    // root cause D), so moving objects are current and the shader drops its moving-object gaps.
    // info.w (Dec 12 2026, item 32, root C): the traced slot's remembered copies were placed with the exact view, so
    // they cast shadows from the normal static gap, not from 25 cm.
    const bool ghosts_exact = entry.slot < sc.slots.size() && sc.slots[entry.slot].ghost_exact
                              && g_ghost_rules_live.load(std::memory_order_relaxed);
    const std::array<std::uint32_t, 4> info = {1u, entry.record, entry.this_frame ? 1u : 0u, ghosts_exact ? 1u : 0u};
    std::memcpy(out, rows.data(), sizeof(rows));
    std::memcpy(out + sizeof(rows), info.data(), sizeof(info));
    return;
  }
  g_ao_stats.move_sum_m += move;
  g_ao_stats.move_max_m = std::max(g_ao_stats.move_max_m, move);
  ++g_ao_stats.written;
  // info.z (RTAO history, Dec 2): the traced slot holds its frame's motion vectors (RecordMotionCopy).
  const bool motion = AoMotionEnabled() && sc.slots[entry.slot].motion_record == entry.record;
  // info.w (Dec 12 2026, "aoscene=1"): the scene is this frame's, so moving objects are current (no moving near gap).
  const std::array<std::uint32_t, 4> info = {1u, entry.record, motion ? 1u : 0u, entry.this_frame ? 1u : 0u};
  std::memcpy(out, rows.data(), sizeof(rows));
  std::memcpy(out + sizeof(rows), info.data(), sizeof(info));
}

// The submitted command buffers' draws go to the pool; the one with the SSR pass fills its slot. Returns the
// scene slot it filled in [0] (the caller fences it after the game's submit; [1] unused), or -1.
[[nodiscard]] std::array<std::int32_t, 2> OnSubmit(VkQueue queue, const std::vector<std::uint64_t>& command_buffers,
                                                   const SubmitSync& sync) {
  const VkDevice device = g_device.load(std::memory_order_acquire);
  if (device == VK_NULL_HANDLE) return {-1, -1};
  const std::int64_t start = NowUs();
  std::vector<std::pair<std::shared_ptr<CbRecords>, std::uint64_t>> lists;  // list, inherited depth target
  std::vector<ProbeSubmitted> probe_lists;  // cubemap probe: the lists holding cubemap draws
  std::vector<std::uint64_t> expanded;      // RTAO probe: every command buffer of the submit (secondaries too)
  std::vector<std::uint64_t> roots;         // the submitted primary each one belongs to
  std::uint64_t submitted_records = 0u;
  {
    // The lists of the submitted command buffers and the secondaries they execute.
    std::vector<std::pair<std::uint64_t, std::uint64_t>> pending;
    for (const auto cb : command_buffers) {
      pending.emplace_back(cb, 0u);
      roots.push_back(cb);
    }
    for (std::size_t i = 0u; i < pending.size() && i < 8192u; ++i) {
      auto list = ListFor(pending[i].first);
      const std::uint64_t root = roots[i];
      for (const auto& [secondary, depth_key] : list->secondaries) {
        pending.emplace_back(secondary, depth_key != 0u ? depth_key : pending[i].second);
        roots.push_back(root);
      }
      if (!list->cubemaps.empty()) probe_lists.push_back({list, pending[i].first, root});
      submitted_records += list->records.size();
      lists.emplace_back(std::move(list), pending[i].second);
    }
    expanded.reserve(pending.size());
    for (const auto& entry : pending) expanded.push_back(entry.first);
    roots.resize(expanded.size());
  }
  const std::lock_guard lock(g_scene_mutex);
  ++g_submit_seq;
  ++g_scene.stats.submits;
  try {
    if (CubeProbeLogging()) ProbeOnSubmitLocked(device, command_buffers, probe_lists);
  } catch (...) {
  }
  try {
    // Dec 13 2026 (RT code skim): log-only (their lines are TestLog, empty in release): test builds only.
    if constexpr (renodx::games::detroitbecomehuman::kTestLogs) {
      const std::uint32_t queue_id = QueueIdLocked(queue);
      MvProbeOnSubmitLocked(expanded, queue_id);  // RTAO probe 4 (log only)
      AoProbeOnSubmitLocked(command_buffers, expanded, roots, submitted_records, queue_id, sync);  // RTAO probe (log only)
      RecordSignalsLocked(queue_id, sync);  // RTAO probe 4
    }
  } catch (...) {
  }
  std::array<std::int32_t, 2> fences = {-1, -1};
  // RTAO: the AO pass's command buffer is submitted (compute queue): its parameters get this frame's view ->
  // the traced scene's view, now that the frame's camera is known (its SSR pass was recorded before).
  {
    std::vector<std::pair<std::uint64_t, AoParams>> due;
    {
      const std::lock_guard ssr_lock(g_ssr_cbs_mutex);
      if (!g_ao_param_cbs.empty()) {
        for (const auto cb : command_buffers) {
          if (const auto found = g_ao_param_cbs.find(cb); found != g_ao_param_cbs.end()) {
            due.emplace_back(cb, found->second);
            g_ao_param_cbs.erase(found);
          }
        }
        if (!due.empty()) t_submit_has_ao = true;  // the hook signals g_ao_done_semaphore after it (Dec 5 2026)
      }
    }
    // RT review 1: trace only a scene whose build signal is submitted; the hook adds the wait for it.
    for (const auto& [cb, entry] : due) WriteAoParams(entry, AoSceneBuilt(cb, entry));
  }
  if (ReflectionViewMode() == 0 && !RtSupportPassWanted()) {
    // Screen-space view: nothing is filled, so nothing is kept (old records would reach the next fill). With RT GI,
    // RTAO or RT shadows on, the support pass fills the scene as the reflection pass does (Dec 4 2026).
    g_pool.clear();
    g_pool_seq.clear();
    g_scene.stats.submit_us += static_cast<std::uint64_t>(NowUs() - start);
    return fences;
  }
  for (const auto& [list, inherited] : lists) {
    const std::size_t first = g_pool.size();
    g_pool.insert(g_pool.end(), list->records.begin(), list->records.end());
    g_pool_seq.insert(g_pool_seq.end(), list->records.size(), g_submit_seq);
    for (std::size_t i = first; i < g_pool.size(); ++i) {
      g_pool[i].frame = g_frame_serial;
      g_pool[i].entry_changed = false;
    }
    if (inherited != 0u) {
      for (std::size_t i = first; i < g_pool.size(); ++i) {
        if (g_pool[i].depth_key == 0u) g_pool[i].depth_key = inherited;
      }
    }
  }
  std::int32_t slot = -1;
  {
    const std::lock_guard ssr_lock(g_ssr_cbs_mutex);
    for (const auto cb : command_buffers) {
      const auto found = g_ssr_cbs.find(cb);
      if (found != g_ssr_cbs.end()) slot = static_cast<std::int32_t>(found->second);
    }
  }
  if (slot >= 0 && g_scene.ready) {
    if (FillScene(device, queue, static_cast<std::uint32_t>(slot))) {
      fences[0] = slot;
      t_filled_record = g_scene.slots[static_cast<std::uint32_t>(slot)].record;  // RT review 1 (BuiltSignal)
      // RTAO: a scene filled and built for this frame is the next AO pass's (the next frame's).
      const auto& filled = g_scene.slots[static_cast<std::uint32_t>(slot)];
      if (filled.update_record == filled.record && filled.camera_valid && filled.tlas_built) {
        g_last_scene.valid = true;
        g_last_scene.slot = static_cast<std::uint32_t>(slot);
        g_last_scene.record = filled.record;
        g_last_scene.epoch = g_world_epoch.load(std::memory_order_acquire);
        g_last_scene.view = filled.camera_view;
        g_last_scene.fill_ms = sssr::SteadyNowMs();
      }
    }
    g_filled_since_present = true;
    g_pool.clear();
    g_pool_seq.clear();
  } else if (g_pool.size() > kMaxPoolRecords) {
    g_pool.clear();
    g_pool_seq.clear();
  }
  g_scene.stats.submit_us += static_cast<std::uint64_t>(NowUs() - start);
  return fences;
}

// After the game's submit that holds a filled slot: an empty submit signals the slot's fence when
// everything before it on the queue (that submit included) has finished.
void FenceSlot(VkQueue queue, std::int32_t slot_index) {
  if (slot_index < 0) return;
  const VkDevice device = g_device.load(std::memory_order_acquire);
  if (device == VK_NULL_HANDLE) return;
  const std::lock_guard lock(g_scene_mutex);
  auto& slot = g_scene.slots[static_cast<std::uint32_t>(slot_index)];
  if (slot.fence_used && g_vk.fence_status(device, slot.fence) != VK_SUCCESS) return;
  g_vk.reset_fences(device, 1u, &slot.fence);
  slot.fence_used = g_vk.queue_submit(queue, 0u, nullptr, slot.fence) == VK_SUCCESS;
}

// RTAO probe 4 (Dec 2): a submit without command buffers still signals semaphores (cross-queue syncs).
void OnEmptySubmit(VkQueue queue, const SubmitSync& sync) {
  if (sync.signals.empty()) return;
  const std::lock_guard lock(g_scene_mutex);
  ++g_submit_seq;
  if constexpr (renodx::games::detroitbecomehuman::kTestLogs) RecordSignalsLocked(QueueIdLocked(queue), sync);  // log only
}

#ifdef DETROIT_TEST_TOOLS
// Dec 12 2026 (notes\Reference\Exe Vulkan back end.md "Async compute sections", the RT AO deadlock check): the game
// submits all of a frame's lists back to back at its EndFrame. This logs, every 5 s, one frame's submits in order (by
// the game's own frame number): queue (g = the first queue seen, a = another), command buffers, waits, signals, and
// which one holds DGI's scene fill (the SSR pass, "SSR"), an RT AO pass ("AO") or an RT sun shadow pass ("SUN").
struct SubmitLayoutProbe {
  std::mutex mutex;
  std::uint32_t frame = 0u;
  bool have_frame = false;
  std::string layout;
  std::uint32_t submits = 0u;
  std::uint64_t first_queue = 0u;
  std::uint64_t next_log_ms = 0u;
  std::uint64_t frames = 0u, frames_ao_before_ssr = 0u, frames_ao_after_ssr = 0u, frames_both = 0u;
  bool saw_ssr = false, saw_ao = false, ao_before_ssr = false;
  // DGI's draw records (main-view and other passes) per frame: all, and those submitted before the AO submit.
  std::uint64_t frame_records = 0u, records_before_ao = 0u;
  std::uint64_t sum_records = 0u, sum_before_ao = 0u, frames_with_ao = 0u;
};
SubmitLayoutProbe& GetSubmitLayoutProbe() {
  static SubmitLayoutProbe probe;
  return probe;
}
void NoteSubmitLayout(VkQueue queue, std::uint32_t count, const VkSubmitInfo* submits) {
  std::uint32_t frame = 0u;
  if (!game_frame::Read(&frame)) return;
  bool ssr = false, ao = false, sun = false;
  std::uint32_t buffers = 0u, waits = 0u, signals = 0u;
  std::uint64_t records = 0u;  // DGI's draw records in this submit's command buffers and their secondaries
  {
    std::vector<std::uint64_t> pending;
    for (std::uint32_t i = 0u; i < count && submits != nullptr; ++i) {
      for (std::uint32_t k = 0u; k < submits[i].commandBufferCount && submits[i].pCommandBuffers != nullptr; ++k) {
        pending.push_back(Opaque(submits[i].pCommandBuffers[k]));
      }
    }
    const std::lock_guard cb_lock(g_cb_mutex);
    for (std::size_t i = 0u; i < pending.size() && i < 4096u; ++i) {
      const auto it = g_cb_lists.find(pending[i]);
      if (it == g_cb_lists.end() || !it->second) continue;
      records += it->second->records.size();
      for (const auto& [secondary, depth_key] : it->second->secondaries) pending.push_back(secondary);
    }
  }
  {
    const std::lock_guard ssr_lock(g_ssr_cbs_mutex);
    for (std::uint32_t i = 0u; i < count && submits != nullptr; ++i) {
      waits += submits[i].waitSemaphoreCount;
      signals += submits[i].signalSemaphoreCount;
      for (std::uint32_t k = 0u; k < submits[i].commandBufferCount && submits[i].pCommandBuffers != nullptr; ++k) {
        ++buffers;
        const std::uint64_t cb = Opaque(submits[i].pCommandBuffers[k]);
        if (g_ssr_cbs.count(cb) != 0u) ssr = true;
        if (const auto it = g_ao_param_cbs.find(cb); it != g_ao_param_cbs.end()) (it->second.history ? ao : sun) = true;
      }
    }
  }
  auto& p = GetSubmitLayoutProbe();
  const std::lock_guard lock(p.mutex);
  const std::uint64_t now = sssr::SteadyNowMs();
  if (!p.have_frame || frame != p.frame) {
    if (p.have_frame) {
      ++p.frames;
      if (p.saw_ssr && p.saw_ao) {
        ++p.frames_both;
        ++(p.ao_before_ssr ? p.frames_ao_before_ssr : p.frames_ao_after_ssr);
      }
      if (p.saw_ao) {
        ++p.frames_with_ao;
        p.sum_records += p.frame_records;
        p.sum_before_ao += p.records_before_ao;
      }
      if (now >= p.next_log_ms && !p.layout.empty()) {
        p.next_log_ms = now + 5000u;
        TestLog(std::format("submit layout (game frame {}, {} submits): {}; frames {} (with SSR and AO {}: AO "
                            "submitted before the SSR one {}, after {}); DGI draw records per frame with AO {:.0f}, of "
                            "them submitted before the AO submit {:.0f} ({:.1f} %)",
                            p.frame, p.submits, p.layout, p.frames, p.frames_both, p.frames_ao_before_ssr,
                            p.frames_ao_after_ssr,
                            p.frames_with_ao != 0u ? static_cast<double>(p.sum_records) / p.frames_with_ao : 0.0,
                            p.frames_with_ao != 0u ? static_cast<double>(p.sum_before_ao) / p.frames_with_ao : 0.0,
                            p.sum_records != 0u ? 100.0 * static_cast<double>(p.sum_before_ao) / p.sum_records : 0.0));
        p.frames = p.frames_both = p.frames_ao_before_ssr = p.frames_ao_after_ssr = 0u;
        p.sum_records = p.sum_before_ao = p.frames_with_ao = 0u;
      }
    }
    p.have_frame = true;
    p.frame = frame;
    p.layout.clear();
    p.submits = 0u;
    p.saw_ssr = p.saw_ao = p.ao_before_ssr = false;
    p.frame_records = p.records_before_ao = 0u;
  }
  if (p.first_queue == 0u) p.first_queue = Opaque(queue);
  if (ao && !p.saw_ssr) p.ao_before_ssr = true;
  if (ao && !p.saw_ao) p.records_before_ao = p.frame_records;  // records of the submits before this one
  p.frame_records += records;
  p.saw_ssr = p.saw_ssr || ssr;
  p.saw_ao = p.saw_ao || ao;
  ++p.submits;
  if (p.layout.size() < 900u) {
    p.layout += std::format("{}[{}{} cb{} w{} s{} r{}{}{}{}]", p.layout.empty() ? "" : " ",
                            Opaque(queue) == p.first_queue ? "g" : "a", p.submits, buffers, waits, signals, records,
                            ssr ? " SSR" : "", ao ? " AO" : "", sun ? " SUN" : "");
  }
}
#endif

VKAPI_ATTR VkResult VKAPI_CALL HookQueueSubmit(VkQueue queue, std::uint32_t count, const VkSubmitInfo* submits,
                                               VkFence fence) {
  const auto next = g_vk.queue_submit;
  if (next == nullptr) return VK_ERROR_INITIALIZATION_FAILED;  // never handed out without it
  std::array<std::int32_t, 2> filled = {-1, -1};
  t_submit_has_ao = false;
  t_ao_waits.clear();
#ifdef DETROIT_TEST_TOOLS
  try {
    NoteSubmitLayout(queue, count, submits);  // Dec 12 2026: the frame's submit layout (before OnSubmit takes entries)
  } catch (...) {
  }
#endif
  // RT review 1: the waits can be appended only when every batch's pNext chain is empty or a timeline-values struct
  // (its arrays are extended); anything else with counts would no longer match.
  t_submit_patchable = true;
  for (std::uint32_t i = 0u; i < count && submits != nullptr; ++i) {
    for (auto* p = static_cast<const VkBaseInStructure*>(submits[i].pNext); p != nullptr; p = p->pNext) {
      if (p->sType != VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO || p->pNext != nullptr
          || p != static_cast<const void*>(submits[i].pNext)) {
        t_submit_patchable = false;
      }
    }
  }
  try {
    std::vector<std::uint64_t> buffers;
    SubmitSync sync;  // RTAO probe 4
    for (std::uint32_t i = 0u; i < count && submits != nullptr; ++i) {
      for (std::uint32_t k = 0u; k < submits[i].commandBufferCount && submits[i].pCommandBuffers != nullptr; ++k) {
        buffers.push_back(Opaque(submits[i].pCommandBuffers[k]));
      }
      const VkTimelineSemaphoreSubmitInfo* timeline = nullptr;
      for (auto* next_info = static_cast<const VkBaseInStructure*>(submits[i].pNext); next_info != nullptr;
           next_info = next_info->pNext) {
        if (next_info->sType == VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO) {
          timeline = reinterpret_cast<const VkTimelineSemaphoreSubmitInfo*>(next_info);
          break;
        }
      }
      for (std::uint32_t k = 0u; k < submits[i].waitSemaphoreCount && submits[i].pWaitSemaphores != nullptr; ++k) {
        const std::uint64_t value = timeline != nullptr && timeline->pWaitSemaphoreValues != nullptr
                                            && k < timeline->waitSemaphoreValueCount
                                        ? timeline->pWaitSemaphoreValues[k]
                                        : 0u;
        sync.waits.emplace_back(reinterpret_cast<std::uint64_t>(submits[i].pWaitSemaphores[k]), value);
      }
      for (std::uint32_t k = 0u; k < submits[i].signalSemaphoreCount && submits[i].pSignalSemaphores != nullptr; ++k) {
        const std::uint64_t value = timeline != nullptr && timeline->pSignalSemaphoreValues != nullptr
                                            && k < timeline->signalSemaphoreValueCount
                                        ? timeline->pSignalSemaphoreValues[k]
                                        : 0u;
        sync.signals.emplace_back(reinterpret_cast<std::uint64_t>(submits[i].pSignalSemaphores[k]), value);
      }
    }
    if (!buffers.empty()) {
      filled = OnSubmit(queue, buffers, sync);
    } else {
      OnEmptySubmit(queue, sync);
    }
  } catch (...) {
  }
  t_submit_patchable = false;
  VkResult result = VK_SUCCESS;
  if (t_ao_waits.empty()) {
    result = next(queue, count, submits, fence);
  } else {
    // RT review 1: the batches holding a traced RTAO / RT sun shadow pass also wait for (and signal again) their scene
    // slot's "built" semaphore. Under g_built_mutex, so no other submit waits on the same signal meanwhile.
    std::vector<VkSubmitInfo> patched(submits, submits + count);
    std::vector<std::vector<VkSemaphore>> waits(count), signals(count);
    std::vector<std::vector<VkPipelineStageFlags>> stages(count);
    std::vector<std::vector<std::uint64_t>> wait_values(count), signal_values(count);
    std::vector<VkTimelineSemaphoreSubmitInfo> timelines(count);
    const std::lock_guard built_lock(g_built_mutex);
    bool any = false;
    for (std::uint32_t i = 0u; i < count; ++i) {
      std::vector<VkSemaphore> extra;
      for (std::uint32_t k = 0u; k < submits[i].commandBufferCount && submits[i].pCommandBuffers != nullptr; ++k) {
        const std::uint64_t cb = Opaque(submits[i].pCommandBuffers[k]);
        for (const auto& [wait_cb, slot] : t_ao_waits) {
          if (wait_cb != cb || slot >= kSceneSlots) continue;
          const VkSemaphore semaphore = g_scene_built[slot].semaphore.load(std::memory_order_acquire);
          if (semaphore != VK_NULL_HANDLE && std::find(extra.begin(), extra.end(), semaphore) == extra.end()) {
            extra.push_back(semaphore);
          }
        }
      }
      if (extra.empty()) continue;
      any = true;
      const auto& s = submits[i];
      waits[i].assign(s.pWaitSemaphores, s.pWaitSemaphores + (s.pWaitSemaphores != nullptr ? s.waitSemaphoreCount : 0u));
      stages[i].assign(s.pWaitDstStageMask,
                       s.pWaitDstStageMask + (s.pWaitDstStageMask != nullptr ? s.waitSemaphoreCount : 0u));
      stages[i].resize(waits[i].size(), VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
      signals[i].assign(s.pSignalSemaphores,
                        s.pSignalSemaphores + (s.pSignalSemaphores != nullptr ? s.signalSemaphoreCount : 0u));
      for (const VkSemaphore semaphore : extra) {
        waits[i].push_back(semaphore);
        stages[i].push_back(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        signals[i].push_back(semaphore);
      }
      auto& p = patched[i];
      p.waitSemaphoreCount = static_cast<std::uint32_t>(waits[i].size());
      p.pWaitSemaphores = waits[i].data();
      p.pWaitDstStageMask = stages[i].data();
      p.signalSemaphoreCount = static_cast<std::uint32_t>(signals[i].size());
      p.pSignalSemaphores = signals[i].data();
      if (s.pNext != nullptr) {  // a timeline-values struct (checked above): its arrays get a 0 for each binary one
        const auto& t = *static_cast<const VkTimelineSemaphoreSubmitInfo*>(s.pNext);
        timelines[i] = t;
        timelines[i].pNext = nullptr;
        if (t.pWaitSemaphoreValues != nullptr && t.waitSemaphoreValueCount != 0u) {
          wait_values[i].assign(t.pWaitSemaphoreValues, t.pWaitSemaphoreValues + t.waitSemaphoreValueCount);
          wait_values[i].resize(waits[i].size(), 0u);
          timelines[i].waitSemaphoreValueCount = static_cast<std::uint32_t>(wait_values[i].size());
          timelines[i].pWaitSemaphoreValues = wait_values[i].data();
        }
        if (t.pSignalSemaphoreValues != nullptr && t.signalSemaphoreValueCount != 0u) {
          signal_values[i].assign(t.pSignalSemaphoreValues, t.pSignalSemaphoreValues + t.signalSemaphoreValueCount);
          signal_values[i].resize(signals[i].size(), 0u);
          timelines[i].signalSemaphoreValueCount = static_cast<std::uint32_t>(signal_values[i].size());
          timelines[i].pSignalSemaphoreValues = signal_values[i].data();
        }
        p.pNext = &timelines[i];
      }
    }
    if (any) g_ao_built_waits.fetch_add(1u, std::memory_order_relaxed);
    result = next(queue, count, any ? patched.data() : submits, fence);
  }
  t_ao_waits.clear();
  if (result == VK_SUCCESS) {
    try {
      FenceSlot(queue, filled[0]);
      if (filled[1] != filled[0]) FenceSlot(queue, filled[1]);
      // RT review 1: the scene-built signal after the build's submit (the record OnSubmit filled).
      if (filled[0] >= 0) BuiltSignal(queue, filled[0], t_filled_record);
      if (t_submit_has_ao) AoDoneSignal(queue);  // Dec 5 2026: our next build waits for this RTAO pass
    } catch (...) {
    }
  }
  t_submit_has_ao = false;
  return result;
}

VKAPI_ATTR VkResult VKAPI_CALL HookQueueSubmit2(VkQueue queue, std::uint32_t count, const VkSubmitInfo2* submits,
                                                VkFence fence) {
  const auto next = g_vk.queue_submit2;
  if (next == nullptr) return VK_ERROR_INITIALIZATION_FAILED;
  std::array<std::int32_t, 2> filled = {-1, -1};
  // RT review 8 (Dec 9 2026): as HookQueueSubmit. The scene-built wait is not appended here (RT review 1): passes in a
  // vkQueueSubmit2 trace nothing (counted; Detroit uses vkQueueSubmit).
  t_submit_has_ao = false;
  t_submit_patchable = false;
  t_ao_waits.clear();
  try {
    std::vector<std::uint64_t> buffers;
    SubmitSync sync;  // RTAO probe 4
    for (std::uint32_t i = 0u; i < count && submits != nullptr; ++i) {
      for (std::uint32_t k = 0u; k < submits[i].commandBufferInfoCount && submits[i].pCommandBufferInfos != nullptr;
           ++k) {
        buffers.push_back(Opaque(submits[i].pCommandBufferInfos[k].commandBuffer));
      }
      for (std::uint32_t k = 0u; k < submits[i].waitSemaphoreInfoCount && submits[i].pWaitSemaphoreInfos != nullptr;
           ++k) {
        sync.waits.emplace_back(reinterpret_cast<std::uint64_t>(submits[i].pWaitSemaphoreInfos[k].semaphore),
                                submits[i].pWaitSemaphoreInfos[k].value);
      }
      for (std::uint32_t k = 0u;
           k < submits[i].signalSemaphoreInfoCount && submits[i].pSignalSemaphoreInfos != nullptr; ++k) {
        sync.signals.emplace_back(reinterpret_cast<std::uint64_t>(submits[i].pSignalSemaphoreInfos[k].semaphore),
                                  submits[i].pSignalSemaphoreInfos[k].value);
      }
    }
    g_submit2_seen.fetch_add(1u, std::memory_order_relaxed);
    if (!buffers.empty()) {
      filled = OnSubmit(queue, buffers, sync);
    } else {
      OnEmptySubmit(queue, sync);
    }
  } catch (...) {
  }
  t_ao_waits.clear();
  const VkResult result = next(queue, count, submits, fence);
  if (result == VK_SUCCESS) {
    try {
      FenceSlot(queue, filled[0]);
      if (filled[1] != filled[0]) FenceSlot(queue, filled[1]);
      if (filled[0] >= 0) BuiltSignal(queue, filled[0], t_filled_record);  // RT review 1 (a vkQueueSubmit of ours)
      if (t_submit_has_ao) AoDoneSignal(queue);  // RT review 8: the Dec 5 "refit waits for AO" protection
    } catch (...) {
    }
  }
  t_submit_has_ao = false;
  return result;
}

// Device-local memory in use and the budget Windows gives the game (VK_EXT_memory_budget).
PFN_vkGetPhysicalDeviceMemoryProperties2 g_memory_properties2 = nullptr;
VkPhysicalDevice g_physical_device = VK_NULL_HANDLE;

[[nodiscard]] std::string MemoryBudgetText() {
  if (g_memory_properties2 == nullptr || g_physical_device == VK_NULL_HANDLE) return "not measured";
  VkPhysicalDeviceMemoryBudgetPropertiesEXT budget = {};
  budget.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
  VkPhysicalDeviceMemoryProperties2 properties = {};
  properties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
  properties.pNext = &budget;
  g_memory_properties2(g_physical_device, &properties);
  std::uint64_t used = 0u, allowed = 0u;
  for (std::uint32_t h = 0u; h < properties.memoryProperties.memoryHeapCount; ++h) {
    if ((properties.memoryProperties.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) == 0u) continue;
    used += budget.heapUsage[h];
    allowed += budget.heapBudget[h];
  }
  if (allowed == 0u) return "not reported";
  return std::format("{:.0f} of {:.0f} MB", static_cast<double>(used) / 1048576.0,
                     static_cast<double>(allowed) / 1048576.0);
}

// RT pools and the video-memory budget (Dec 5 2026, Dec 2 review Worth 8). Detroit's device does not ask Windows for
// a budget, and going over it can end in a device lost (AMD's guidance: stay well inside it, read it now and then,
// not every frame). Once a second (under g_scene_mutex, from the fill): with the device-local heaps' use under
// kBudgetUsePercent of their budget, the pools may grow into 4/5 (structures) and 1/5 (index copies) of the room
// left; over it, the overshoot is taken from them the same way: least used meshes are dropped (EvictLeastUsed, at
// most kMaxEvictionsPerFill per fill) and chunks left empty are released after kRetireFills fills (rare: the Dec 5
// test showed the meshes left spread over every chunk, so mostly the limit only stops growth). Never below
// kMinSceneBytes / kMinIndexBytes. Without a reported budget, nothing changes.
constexpr std::uint64_t kBudgetUsePercent = 90u;
constexpr std::uint64_t kMinSceneBytes = 192ull << 20u;
// 64 (not 32): the Dec 5 02:49 test (pretend budget) at 32 MB dropped ~1,300 meshes per 5 s for the index copies alone,
// with the structures well under their floor (index copies run at ~30 % of the structures' size).
constexpr std::uint64_t kMinIndexBytes = 64ull << 20u;
std::uint64_t g_budget_checked_ms = 0u;
std::atomic<std::uint32_t> g_budget_test_mb{0u};  // test builds' "budgetmb=N" (0 = the real budget)
std::uint64_t g_budget_tight_checks = 0u;    // checks over the budget (since the last log line)
std::uint64_t g_budget_released_chunks = 0u;
std::uint64_t g_budget_released_bytes = 0u;

[[nodiscard]] bool ReadDeviceLocalBudget(std::uint64_t* used, std::uint64_t* allowed) {
  *used = 0u;
  *allowed = 0u;
  if (g_memory_properties2 == nullptr || g_physical_device == VK_NULL_HANDLE) return false;
  VkPhysicalDeviceMemoryBudgetPropertiesEXT budget = {};
  budget.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
  VkPhysicalDeviceMemoryProperties2 properties = {};
  properties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
  properties.pNext = &budget;
  g_memory_properties2(g_physical_device, &properties);
  for (std::uint32_t h = 0u; h < properties.memoryProperties.memoryHeapCount; ++h) {
    if ((properties.memoryProperties.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) == 0u) continue;
    *used += budget.heapUsage[h];
    *allowed += budget.heapBudget[h];
  }
  if (const std::uint32_t test_mb = g_budget_test_mb.load(std::memory_order_relaxed); test_mb != 0u) {
    *allowed = static_cast<std::uint64_t>(test_mb) << 20u;
  }
  return *allowed != 0u;
}

// Empty chunks (one free block covering the whole chunk) go to the reset leftovers list, destroyed kRetireFills fills
// later like any retired structure; their slot in pool.chunks stays (bytes 0) and is used again by PoolAllocate.
void ReleaseEmptyChunks(BlockPool& pool) {
  if (pool.reserved <= pool.evict_limit) return;
  ResetLeftovers leftovers;
  leftovers.fill = g_scene.fill_serial;
  for (auto& chunk : pool.chunks) {
    if (pool.reserved <= pool.evict_limit) break;
    if (chunk.bytes == 0u || chunk.free.size() != 1u || chunk.free.begin()->first != 0u
        || chunk.free.begin()->second != (chunk.bytes - chunk.base) / pool.alignment * pool.alignment) {
      continue;
    }
    leftovers.buffers.push_back(chunk.buffer);
    pool.reserved -= std::min(pool.reserved, chunk.bytes);
    ++g_budget_released_chunks;
    g_budget_released_bytes += chunk.bytes;
    chunk = {};
  }
  if (!leftovers.buffers.empty()) g_reset_leftovers.push_back(std::move(leftovers));
}

void UpdatePoolBudget(VkDevice /*device*/) {
  auto& sc = g_scene;
  const std::uint64_t now = NowMs();
  if (g_budget_checked_ms != 0u && now >= g_budget_checked_ms && now - g_budget_checked_ms < 1000u) return;
  g_budget_checked_ms = now;
  std::uint64_t used = 0u, allowed = 0u;
  if (!ReadDeviceLocalBudget(&used, &allowed)) {
    for (auto* pool : {&sc.structures, &sc.index_pool}) pool->grow_limit = pool->evict_limit = UINT64_MAX;
    return;
  }
  std::int64_t room = static_cast<std::int64_t>(allowed / 100u * kBudgetUsePercent) - static_cast<std::int64_t>(used);
#ifdef DETROIT_UPSCALER_FSR
  // Dec 12 2026 (band-aid item 9): DLSS-G paused or restarting gets its memory back first (its own estimate; 0 while it
  // runs, its memory then being in "used"): the RT pools do not grow into it.
  room -= static_cast<std::int64_t>(fg_streamline::VramReserveBytes());
#endif
  const auto limit = [](const BlockPool& pool, std::int64_t share, std::uint64_t floor) {
    const std::int64_t target = static_cast<std::int64_t>(pool.reserved) + share;
    return std::clamp<std::uint64_t>(target > 0 ? static_cast<std::uint64_t>(target) : 0u, std::min(floor, pool.cap),
                                     pool.cap);
  };
  sc.structures.grow_limit = limit(sc.structures, room / 5 * 4, kMinSceneBytes);
  sc.index_pool.grow_limit = limit(sc.index_pool, room / 5, kMinIndexBytes);
  // Drops follow the same limit (a pool that may not grow makes room by dropping least used meshes, as it does at its
  // cap; otherwise "no room" would pile up to a full scene reset). With plenty of room both are the cap, as before.
  sc.structures.evict_limit = sc.structures.grow_limit;
  sc.index_pool.evict_limit = sc.index_pool.grow_limit;
  if (room >= 0) return;
  ++g_budget_tight_checks;
  // Over the budget: the limits sit below what is reserved now; chunks emptied by the drops are given back.
  ReleaseEmptyChunks(sc.structures);
  ReleaseEmptyChunks(sc.index_pool);
}

[[nodiscard]] std::string PoolBudgetText() {
  std::string text = std::format("; RT pools over the budget {} of the checks, chunks released {} ({:.0f} MB)",
                                 g_budget_tight_checks, g_budget_released_chunks,
                                 static_cast<double>(g_budget_released_bytes) / 1048576.0);
  g_budget_tight_checks = 0u;
  g_budget_released_chunks = 0u;
  g_budget_released_bytes = 0u;
  return text;
}

namespace shadow_probe {
void LogWindow();  // below, before OnDrawIndexed (native RT step 1 probe)
}  // namespace shadow_probe

void LogSceneStats() {
  auto& sc = g_scene;
  const std::uint64_t now = NowMs();
  if (sc.last_log_ms == 0u) {
    sc.last_log_ms = now;
    return;
  }
  if (now - sc.last_log_ms < 5000u) return;
  double trace_mean = 0.0, trace_max = 0.0;
  std::uint64_t trace_count = 0u, trace_slow = 0u;
  {
    const std::lock_guard trace_lock(g_trace_mutex);
    trace_count = g_trace_count;
    trace_mean = g_trace_count != 0u ? g_trace_sum_ms / static_cast<double>(g_trace_count) : 0.0;
    trace_max = g_trace_max_ms;
    trace_slow = g_trace_slow;
    g_trace_sum_ms = 0.0;
    g_trace_max_ms = 0.0;
    g_trace_count = 0u;
    g_trace_slow = 0u;
  }
  auto& st = sc.stats;
  st.secondaries += g_secondaries_seen.exchange(0u, std::memory_order_relaxed);
  st.submit2 += g_submit2_seen.exchange(0u, std::memory_order_relaxed);
  const double frames = std::max<double>(1.0, static_cast<double>(st.frames));
  const double fills = std::max<double>(1.0, static_cast<double>(st.fills));
  TestLog(std::format(
      "reflections: {} frames in {:.1f} s; SSR passes {} ({} ray traced), submits {} (Submit2 {}), fills {}: {:.0f} "
      "instances ({:.0f} records, {:.0f} duplicates dropped) per fill, last {} instances from {} matrices keys; new "
      "meshes built {} ({:.2f} M triangles; moving ones created {}), {} left for later (budget or busy); refits {:.0f} "
      "per fill; view {}; scene "
      "{} structures, {:.1f} MB; draw following {:.2f} ms CPU per frame, submit hook {:.2f} ms per frame; secondary "
      "command buffers {}; pool {:.0f} records per fill, depth targets at the last fill: {} (main view {}x{}); new "
      "static meshes {} (most by vertex shader: {}), records rejected {}, refits over the cap {}, far moving meshes refit later {}, fills skipped "
      "(slot busy) {}; indices {:.1f} MB; scene resets {}; trace with the scene update per frame {:.2f} ms mean, {:.1f} ms max, {} frames of "
      "30 ms or more ({} measured); video memory {}; stale records skipped {}, dropped {}, changed kept {}; moving: "
      "rebuilt {}, refit skipped (vertex range) {}, another object's positions {}, placed without refit {}; ray mask "
      "0x{:02X}; dropped (least used) {}, no room {}, alive {} of {} "
      "slots, pools {:.0f}/{:.0f} MB structures and {:.0f}/{:.0f} MB indices, moving index ranges {}; resolved again at submit {} (entry changed {}, implausible "
      "{}; positions changed {}; slot only in another set {} (dropped), slot missing {}); rejected: not addressable {}, "
      "vertex offset {}, index range {}, alignment {}, other {}; GPU: SSSR {:.2f} ms (trace with the scene update {:.2f}, "
      "pyramid {:.2f}, cache {:.2f}), new meshes and refits {:.2f} ms per submit ({} measured)",
      st.frames, static_cast<double>(now - sc.last_log_ms) / 1000.0, st.ssr_records, st.ssr_traced, st.submits,
      st.submit2, st.fills, static_cast<double>(st.fill_instances) / fills, static_cast<double>(st.fill_records) / fills,
      static_cast<double>(st.fill_duplicates) / fills, st.last_instances, st.last_keys, st.builds,
      static_cast<double>(st.build_triangles) / 1e6, st.dynamic_created, st.fill_skipped_budget,
      static_cast<double>(st.refits) / fills,
      std::array<const char*, 3>{"screen-space", "split", "ray traced"}[static_cast<std::size_t>(ReflectionViewMode())],
      sc.blas.size(),
      static_cast<double>(sc.structures.used) / 1048576.0,
      static_cast<double>(g_counters.cpu_us.exchange(0u)) / 1000.0 / frames,
      static_cast<double>(st.submit_us) / 1000.0 / frames, st.secondaries,
      static_cast<double>(st.pool_records) / fills, st.last_depth_keys,
      static_cast<std::uint32_t>(g_taa_key.load() >> 32u), static_cast<std::uint32_t>(g_taa_key.load() & 0xFFFFFFFFu),
      st.static_created,
      [&st] {
        std::vector<std::pair<std::uint32_t, std::uint32_t>> ranked;
        for (const auto& [vs, n] : st.new_static_shaders) ranked.emplace_back(n, vs);
        std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        std::string text;
        for (std::size_t i = 0u; i < ranked.size() && i < 4u; ++i) {
          text += std::format("{}0x{:08X} {}", i == 0u ? "" : ", ", ranked[i].second, ranked[i].first);
        }
        return text.empty() ? std::string("none") : text;
      }(),
      st.rejected, st.refits_capped, st.refits_far_later, st.slot_busy, static_cast<double>(sc.index_pool.used) / 1048576.0, st.resets,
      trace_mean, trace_max, trace_slow, trace_count, MemoryBudgetText() + PoolBudgetText(), st.stale_skipped, st.stale_dropped,
      st.changed_kept, st.rebuilds, st.refit_vertex_skip, st.identity_changed, st.dynamic_stale,
      g_ray_mask.load(std::memory_order_relaxed),
      st.evictions, st.no_room, sc.blas.size() - sc.free_ids.size(), sc.blas.size(),
      static_cast<double>(sc.structures.used) / 1048576.0, static_cast<double>(sc.structures.reserved) / 1048576.0,
      static_cast<double>(sc.index_pool.used) / 1048576.0, static_cast<double>(sc.index_pool.reserved) / 1048576.0,
      [&sc] {
        std::size_t moving = 0u;
        for (const auto& [range, motion] : sc.ranges) moving += motion.moving ? 1u : 0u;
        return moving;
      }(),
      st.resolved, st.entries_changed, st.entries_implausible, st.slots_changed, st.slot_fallback, st.slot_missing,
      st.rejected_why[kRejectNotAddressable], st.rejected_why[kRejectVertexOffset], st.rejected_why[kRejectIndexRange],
      st.rejected_why[kRejectAlignment], st.rejected_why[kRejectOther],
      sssr::g_gpu_time_ms.load(), sssr::g_gpu_trace_ms.load(), sssr::g_gpu_pyramid_ms.load(),
      sssr::g_gpu_cache_ms.load(),
      st.build_gpu_count != 0u ? st.build_gpu_ms / static_cast<double>(st.build_gpu_count) : 0.0, st.build_gpu_count));
  const std::uint32_t last_instances = st.last_instances;
  const std::uint32_t last_keys = st.last_keys;
  std::string depth_keys = st.last_depth_keys;
  struct {
    std::uint32_t ghost_min, ghost_max;
    std::uint64_t ghost_samples, scene_drops, evict_batch_max;
    std::uint32_t scene_change_max;
    std::uint64_t dups, claims;
    std::uint32_t dups_max, claims_max, shift_max_um, shift_fills_1mm;
  } const ghost_stats = {st.ghost_min,      st.ghost_max,        st.ghost_samples,      st.scene_drops,
                         st.evict_batch_max, st.scene_change_max, st.ghost_dups,         st.ghost_claims,
                         st.ghost_dups_max,  st.ghost_claims_max, st.ghost_shift_max_um, st.ghost_shift_fills_1mm};
  // Dec 8 2026: the meshes remembered objects used in the last 64 fills, as the CPU reads them (0 would mean the
  // readback of ghost_used_fill does not arrive and the eviction rule has no effect).
  std::uint32_t ghost_used_recent = 0u;
  if (sc.memory_stats_readback.mapped != nullptr
      && sc.memory_stats_readback.size >= kReadbackGhostUsedOffset + kGhostUsedBytes) {
    const auto* used = reinterpret_cast<const std::uint32_t*>(
        static_cast<const std::uint8_t*>(sc.memory_stats_readback.mapped) + kReadbackGhostUsedOffset);
    const auto fill32 = static_cast<std::uint32_t>(sc.fill_serial & 0xFFFFFFFFull);
    for (std::uint32_t id = 1u; id < kGhostIds; ++id) {
      if (used[id] != 0u && fill32 - used[id] < 64u) ++ghost_used_recent;
    }
  }
  const std::string ghost_review_text =
      std::format("; placed objects that found no ghost cell {}, older entries kept for their object {}, most "
                  "remembered objects skipped in one frame because their mesh was dropped {}; placed objects with a "
                  "flat or zero-size matrix (left out) {}; remembered objects over the instance capacity ({}): {} in "
                  "{} fills; meshes dropped from the full store {}, of them used by remembered objects in the last 64 "
                  "fills {} (Dec 8 2026: those now go last); meshes in use by remembered objects (read back) {}",
                  st.ghost_store_failed, st.ghost_adopted, st.ghost_lost_max, st.ghost_singular, kInstanceCapacity,
                  st.ghost_over_capacity, st.ghost_over_capacity_fills, st.evictions, st.evicted_ghost_meshes,
                  ghost_used_recent);
  // Dec 1 second batch: one line with what each new fix did.
  const auto percent = [](std::uint64_t part, std::uint64_t whole) {
    return whole == 0u ? 0.0 : 100.0 * static_cast<double>(part) / static_cast<double>(whole);
  };
  const std::string batch_text = std::format(
      "reflections: fix check: moving objects drawn {} (with the same object number in the last fill {:.1f}%, "
      "same matrix index {:.1f}%, same skinned positions {:.1f}%; records on a second or later slot of their mesh "
      "{}; moving structures placed in two fills in a row {}, moved over 0.5 m between them {} (largest {:.1f})); "
      "compacted {} meshes ({:.1f} MB -> {:.1f} MB), not worth it {}, waiting {}, "
      "replaced structures waiting to go {}; for destroyed game buffers: static meshes kept for ghosts only {}, "
      "moving meshes dropped {}; fills with an uncertain camera (nothing remembered, wider copy check) {}",
      st.identity_records, percent(st.identity_kept_object, st.identity_records),
      percent(st.identity_kept_matrix, st.identity_records),
      percent(st.identity_kept_positions, st.identity_records), st.identity_shared, st.follow_compared,
      st.follow_jumped, st.follow_jump_max, st.compacted,
      static_cast<double>(st.compact_before_bytes) / 1048576.0, static_cast<double>(st.compact_after_bytes) / 1048576.0,
      st.compact_skipped, sc.compact_ready.size(), sc.retired_structures.size(), sc.destroyed_buffer_unkeyed,
      sc.destroyed_buffer_meshes, st.uncertain_fills);
  sc.destroyed_buffer_unkeyed = 0u;
  st = {};
  st.last_instances = last_instances;
  st.last_keys = last_keys;
  st.last_depth_keys = std::move(depth_keys);
  sc.last_log_ms = now;
  if (AimAtStartup()) {
    const std::uint64_t used = g_aim_used.exchange(0u, std::memory_order_relaxed);
    const std::uint64_t missing = g_aim_missing.exchange(0u, std::memory_order_relaxed);
    TestLog(std::format("reflections: cubemap aiming {}: aimed traces {}, without this frame's cubemap pass {}{}",
                    g_aim_live.load(std::memory_order_relaxed) ? "on" : "off (F7 shot)", used, missing,
                    AimDebugAtStartup() ? "; aim everything (RtPocAimDebug)" : ""));
  }
  if (ReflectionMemoryEnabled() && sc.memory_stats_readback.mapped != nullptr) {
    // Cumulative GPU counters (copied at each SSR pass): the differences since the last line.
    std::array<std::uint32_t, 8> now_counts = {};
    std::memcpy(now_counts.data(), sc.memory_stats_readback.mapped, sizeof(now_counts));
    std::array<std::uint32_t, 8> d = {};
    for (std::size_t i = 0u; i < d.size(); ++i) d[i] = now_counts[i] - sc.memory_stats_last[i];
    sc.memory_stats_last = now_counts;
    const double looked = std::max(1.0, static_cast<double>(d[4]));
    const std::uint64_t mirror_rays = g_mirror_first_rays.exchange(0u, std::memory_order_relaxed);
    const std::uint64_t mirror_traced = g_mirror_traced.exchange(0u, std::memory_order_relaxed);
    const double mirror_share =
        mirror_traced != 0u ? 100.0 * static_cast<double>(mirror_rays) / static_cast<double>(mirror_traced) : 0.0;
    TestLog(std::format("reflections: colour memory {}: cells new {}, updated {}; samples skipped on moving objects {}, "
                    "without room {}, as mostly reflection {} (over {}% of the game's specular weight; 0 = rule off); "
                    "first rays on surfaces marked mostly reflection {:.1f}% (left to the game's cubemap); "
                    "hits looked up {}, found {} ({:.0f}%), memory gave most of the colour {} "
                    "({:.0f}%), found but facing away {}; cleared {} times so far",
                    g_memory_live.load(std::memory_order_relaxed) ? "on" : "lookups off (F7 shot)", d[0], d[1], d[2],
                    d[3], g_memory_shiny_skipped.exchange(0u, std::memory_order_relaxed), ReflectionShinySkip(),
                    mirror_share, d[4], d[5], 100.0 * d[5] / looked, d[6], 100.0 * d[6] / looked, d[7],
                    sc.memory_clears));
    std::array<std::uint64_t, 4> motion = {};
    std::uint64_t motion_total = 0u;
    for (std::size_t i = 0u; i < motion.size(); ++i) {
      motion[i] = g_fill_motion[i].exchange(0u, std::memory_order_relaxed);
      motion_total += motion[i];
    }
    const double motion_scale = motion_total != 0u ? 100.0 / static_cast<double>(motion_total) : 0.0;
    const std::pair<float, float> range = ReflectionDenoiseMotionRange();
    TestLog(std::format("reflections: motion of static surfaces (memory fill pixels, SSR pass pixels per frame): under "
                        "0.25 {:.1f}%, 0.25-1 {:.1f}%, 1-4 {:.1f}%, 4 and more {:.1f}% ({} pixels); filter rule {}, "
                        "rule 5 range {:.2f}-{:.2f}",
                        motion_scale * static_cast<double>(motion[0]), motion_scale * static_cast<double>(motion[1]),
                        motion_scale * static_cast<double>(motion[2]), motion_scale * static_cast<double>(motion[3]),
                        motion_total, ReflectionDenoiseRule(), range.first, range.second));
  }
  if (ReflectionGhostsEnabled()) {
    std::uint32_t ghosts_last = 0u;
    if (sc.memory_stats_readback.mapped != nullptr) {
      std::memcpy(&ghosts_last, static_cast<const std::uint8_t*>(sc.memory_stats_readback.mapped) + 32u, 4u);
    }
    TestLog(std::format("reflections: ghost scenery {}: {} ghosts in the last frame (free instance slots {}), dropped meshes "
                    "waiting {} ({:.1f} MB), destroyed after the wait {}; per fill: ghosts min {} max {}, placed + "
                    "ghost objects fell by over a quarter in {} of {} fills, largest eviction batch {}, largest change of "
                    "placed + ghost objects between two fills {}; copies of on-screen objects ended {} (most in "
                    "one fill {}), new entries {} (most in one fill {}), largest move of a stored origin between "
                    "two fills {:.2f} mm (over 1 mm in {} fills){}",
                    sc.ghost_clear_pipeline != VK_NULL_HANDLE ? "on" : "off (no pipelines)", ghosts_last,
                    kInstanceCapacity - std::min<std::uint32_t>(st.last_instances, kInstanceCapacity), sc.retiring.size(),
                    static_cast<double>(sc.retiring_structure_bytes + sc.retiring_index_bytes) / 1048576.0,
                    sc.retired_destroyed, ghost_stats.ghost_min, ghost_stats.ghost_max, ghost_stats.scene_drops,
                    ghost_stats.ghost_samples, ghost_stats.evict_batch_max, ghost_stats.scene_change_max,
                    ghost_stats.dups, ghost_stats.dups_max, ghost_stats.claims, ghost_stats.claims_max,
                    ghost_stats.shift_max_um / 1000.0, ghost_stats.shift_fills_1mm,
                    ghost_review_text));
    sc.retired_destroyed = 0u;
  }
  {
    // One-frame pop finder (CheckPop): per 5 s.
    const auto& p = sc.pops;
    const double traced = std::max(1.0, static_cast<double>(p.traced));
    const auto share = [traced](std::uint64_t n) { return 100.0 * static_cast<double>(n) / traced; };
    const std::uint64_t offview_world = g_offview_world_draws.exchange(0u, std::memory_order_relaxed);
    const std::uint64_t offview_other = g_offview_other_draws.exchange(0u, std::memory_order_relaxed);
    const std::uint64_t offview_key = g_offview_last_key.load(std::memory_order_relaxed);
    TestLog(std::format("reflections: frame check: {} SSR passes read ({} not read, {} without a traced pixel), {} "
                    "compared with both neighbours ({} not: an F7 shot or F10 step); one-frame pops {} (in the "
                    "reflecting pixels {}, {} logged); largest one-frame change that came back: reflecting pixels "
                    "{:.1f}% (tile row {} col "
                    "{}), brightness {:.1f}% (tile row {} col {}); first ray: screen {:.1f}%, borrowed {:.1f}%, "
                    "memory {:.1f}%, object colour {:.1f}%, aimed cubemap {:.1f}%, hit without colour {:.1f}%, "
                    "nothing within reach {:.1f}%; hit a ghost {:.1f}% (within 2 cm of the start {}); ended on a "
                    "character {:.2f}%, traced again past a character {:.2f}%; stepped through a see-through hit "
                    "{:.2f}%, highlight held to the cap {:.2f}%, time budget step {}; remembered objects left out "
                    "by the ghost budget ({}) {:.0f} per pass; surface colour {:.1f}% of first rays, surface colours "
                    "written {:.0f} per pass, fill camera rays without a hit {:.0f} per pass, objects waiting to be "
                    "remembered (seen in fewer than {} fills) {:.0f} per pass; sky and distance map {:.1f}% of first "
                    "rays; draws into other depth targets (left out, e.g. shadow maps) per pass: world {:.0f} (last "
                    "target {}x{}), other {:.0f}; remembered objects out of reach ({:.0f} m) {:.0f} per pass, cost-driven "
                    "ghost budget {} (target {:.0f} ms), mission loads {}; same-spot copies (remembered objects with the "
                    "origin and box of another: LOD copies?) of a placed object {:.0f} per pass, of a remembered object "
                    "placed later {:.0f} per pass, left out: {}; game buffers tracked {}, destroyed {}",
                    p.frames, p.missing, p.untraced, p.checked, p.skipped, p.pops, p.alpha_pops, p.lines,
                    100.0 * p.alpha_max,
                    p.alpha_tile / 4u, p.alpha_tile % 4u, 100.0 * p.bright_max, p.bright_tile / 4u,
                    p.bright_tile % 4u, share(p.outcome[0]), share(p.outcome[1]), share(p.outcome[2]),
                    share(p.object_coloured), share(p.outcome[3]), share(p.outcome[4]), share(p.outcome[5]),
                    share(p.ghost_hits), p.near_hits, share(p.moving_hits), share(p.retraced), share(p.holes),
                    share(p.capped), ReflectionBudgetLevel(), g_ghost_budget_effective.load(std::memory_order_relaxed),
                    p.frames != 0u ? static_cast<double>(p.budget_out) / static_cast<double>(p.frames) : 0.0,
                    share(p.surface_coloured),
                    p.frames != 0u ? static_cast<double>(p.surface_written) / static_cast<double>(p.frames) : 0.0,
                    p.frames != 0u ? static_cast<double>(p.surface_missed) / static_cast<double>(p.frames) : 0.0,
                    ReflectionGhostMinStable(),
                    p.frames != 0u ? static_cast<double>(p.ghosts_waiting) / static_cast<double>(p.frames) : 0.0,
                    share(p.map_coloured),
                    p.frames != 0u ? static_cast<double>(offview_world) / static_cast<double>(p.frames) : 0.0,
                    static_cast<std::uint32_t>(offview_key >> 32u), static_cast<std::uint32_t>(offview_key & 0xFFFFFFFFu),
                    p.frames != 0u ? static_cast<double>(offview_other) / static_cast<double>(p.frames) : 0.0,
                    ReflectionGhostReach(),
                    p.frames != 0u ? static_cast<double>(p.out_of_reach) / static_cast<double>(p.frames) : 0.0,
                    g_ghost_budget_dynamic.load(std::memory_order_relaxed) >= kGhostCells
                        ? std::string("none")
                        : std::to_string(g_ghost_budget_dynamic.load(std::memory_order_relaxed)),
                    [] {
                      float value = 0.f;
                      (void)ReadConfig("RtPocGhostCostMs", value);
                      return static_cast<double>(value);
                    }(),
                    g_mission_loads.exchange(0u, std::memory_order_relaxed),
                    p.frames != 0u ? static_cast<double>(p.copies_placed) / static_cast<double>(p.frames) : 0.0,
                    p.frames != 0u ? static_cast<double>(p.copies_older) / static_cast<double>(p.frames) : 0.0,
                    ReflectionGhostCopiesOut() ? "yes" : "no",
                    GameBufferCount(),
                    g_buffers_destroyed.exchange(0u, std::memory_order_relaxed)));
    // The ghost append's wide check (Dec 4 2026 night; the author's AO "big shadow going right through it vertically").
    TestLog(std::format(
        "reflections: wide check ({}): remembered copies a few cm off an object on screen (stored with a camera that "
        "was a little off, e.g. while walking) tied to it instead of shown as a second copy: {} (largest gap {:.1f} "
        "cm); remembered objects shown within 50 cm of a placed one of their mesh turned the same way (a copy further "
        "off, or a real neighbour): {:.1f} per pass",
        ReflectionGhostWide() ? "on" : "off (test file wide=0)", p.wide_tied,
        static_cast<double>(p.wide_gap_max_mm) * 0.1,
        p.frames != 0u ? static_cast<double>(p.wide_left) / static_cast<double>(p.frames) : 0.0));
    sc.pops = {};
    shadow_probe::LogWindow();  // native RT step 1 probe (test build only)
    {
      const double fills = std::max(1.0, static_cast<double>(g_fill_count.exchange(0u, std::memory_order_relaxed)));
      const auto ms = [fills](std::atomic<std::uint64_t>& us) {
        return static_cast<double>(us.exchange(0u, std::memory_order_relaxed)) / 1000.0 / fills;
      };
      const double total = ms(g_fill_us_total), resolve = ms(g_fill_us_resolve), pre = ms(g_fill_us_pre),
                   loop = ms(g_fill_us_loop), post = ms(g_fill_us_post), material = ms(g_fill_us_material);
      const double read = ms(g_resolve_us_read), slot = ms(g_resolve_us_slot);
      const double slow = static_cast<double>(g_resolve_slow_reads.exchange(0u, std::memory_order_relaxed)) / fills;
      const double buffers = static_cast<double>(g_resolve_mapped_buffers.exchange(0u, std::memory_order_relaxed)) / fills;
      const double keys = static_cast<double>(g_resolve_slot_keys.exchange(0u, std::memory_order_relaxed)) / fills;
      TestLog(std::format("fill timing per fill: total {:.2f} ms = resolve at submit {:.2f} (entry reads {:.2f}, slow "
                          "reads {:.0f}, entry buffers {:.0f}; slot lookups {:.2f}, slot keys {:.0f}) + before the loop "
                          "{:.2f} + placement loop {:.2f} (of it material entries {:.2f}) + after the loop {:.2f}; "
                          "entries not read back (sampled) {:.0f} per fill, full reading for {} more fills",
                          total, resolve, read, slow, buffers, slot, keys, pre, loop, material, post,
                          static_cast<double>(g_resolve_skipped.exchange(0u, std::memory_order_relaxed)) / fills,
                          g_resolve_full_fills));
      const auto per = [](int way) {
        const double n = static_cast<double>(g_mapped_read_count[way].load(std::memory_order_relaxed));
        return n > 0.0 ? static_cast<double>(g_mapped_read_cycles[way].load(std::memory_order_relaxed)) / n : 0.0;
      };
      const int choice = g_mapped_read_choice.load(std::memory_order_relaxed);
      TestLog(std::format("mapped reads (48 bytes): plain loads {:.0f} cycles ({} timed), streaming loads {:.0f} cycles "
                          "({} timed); using {}; whole-mapped buffers given a pointer {}",
                          per(0), g_mapped_read_count[0].load(), per(1), g_mapped_read_count[1].load(),
                          choice < 0 ? "both (still measuring)" : (choice == 1 ? "streaming" : "plain"),
                          g_whole_map_pointers.load(std::memory_order_relaxed)));
      const double timed = std::max(1.0, static_cast<double>(g_draw_cycles[3].exchange(0u)));
      TestLog(std::format("draw hook cycles per main-view draw ({:.0f} per fill): entry read {:.0f}, record {:.0f} (RT "
                          "review 7 parts, main view: slot lookup {:.0f}, skin check {:.0f}, view / sun reads {:.0f}, "
                          "the rest {:.0f}; slowest record {} cycles, slowest by part: slot {}, skin {}, view / sun {}, rest {}); shadow-map draws {:.0f} M cycles per fill in all",
                          timed / fills, static_cast<double>(g_draw_cycles[0].exchange(0u)) / timed,
                          static_cast<double>(g_draw_cycles[1].exchange(0u)) / timed,
                          static_cast<double>(g_record_cycles[0].exchange(0u)) / timed,
                          static_cast<double>(g_record_cycles[1].exchange(0u)) / timed,
                          static_cast<double>(g_record_cycles[2].exchange(0u)) / timed,
                          static_cast<double>(g_record_cycles[3].exchange(0u)) / timed, g_record_max.exchange(0u), g_record_part_max[0].exchange(0u), g_record_part_max[1].exchange(0u),
                          g_record_part_max[2].exchange(0u), g_record_part_max[3].exchange(0u),
                          static_cast<double>(g_draw_cycles[2].exchange(0u)) / 1e6 / fills));
    }
    {
      // Native RT step 1: off-screen objects from the shadow map (per fill).
      const double fills = std::max(1.0, static_cast<double>(g_smap_fills.exchange(0u, std::memory_order_relaxed)));
      const auto per = [fills](std::atomic<std::uint64_t>& n) {
        return static_cast<double>(n.exchange(0u, std::memory_order_relaxed)) / fills;
      };
      const double recorded = per(g_smap_recorded);
      const double unusable = per(g_smap_pass_unusable);
      const double no_view = per(g_smap_no_view);
      const double candidates = per(g_smap_candidates);
      const double other_frame = per(g_smap_other_frame);
      const double in_main = per(g_smap_in_main);
      const double coarser = per(g_smap_coarser);
      const double over_cap = per(g_smap_over_cap);
      const double kept = per(g_smap_kept);
      const double same_key = per(g_smap_frame_key_same);
      const double placed = per(g_smap_placed);
      const double held_back = per(g_smap_held_back);
      const double gone = per(g_smap_gone);
      TestLog(std::format(
          "shadow map objects ({}): per fill: draws recorded {:.0f} (in perspective / unreadable passes, left out {:.0f}), "
          "fills without the main camera {:.2f}; this frame's {:.0f}: from another frame {:.0f}, object in the main view "
          "{:.0f}, also in a finer pass {:.0f}, over the cap {:.0f}; kept {:.0f} (with the main view's matrices key "
          "{:.0f}), placed {:.0f}; hold: placed from their slot {:.1f}, holds started {:.1f}, ended {:.1f}, active {}; "
          "held copies whose mesh was gone (not rebuilt) {}, hold resets {}",
          ReflectionShadowMapEnabled() ? "on" : "off", recorded, unusable, no_view, candidates, other_frame, in_main,
          coarser, over_cap, kept, same_key, placed, held_back, per(g_smap_started), gone,
          g_smap_active.load(std::memory_order_relaxed), g_smap_held_no_build.exchange(0u, std::memory_order_relaxed),
          g_smap_resets.exchange(0u, std::memory_order_relaxed)));
      const double lamp_recorded = per(g_smap_lamp_recorded);
      const double lamp_kept = per(g_smap_lamp_kept);
      TestLog(std::format("lamp views ({}): per fill: perspective-pass draws recorded {:.0f}, objects kept from them "
                          "{:.0f}; perspective pass reads {}; placement proof (lampcheck={}): lamp-view copies of "
                          "on-screen objects placed {:.0f} per fill",
                          ReflectionLampViews() ? "on" : "off", lamp_recorded, lamp_kept,
                          g_smap_lamp_passes.exchange(0u, std::memory_order_relaxed),
                          g_lamp_check_live.load(std::memory_order_relaxed), per(g_lamp_check_placed)));
      {
        const double rays = std::max(1.0, static_cast<double>(g_behind_counts[0].exchange(0u)));
        const auto pct = [rays](std::atomic<std::uint64_t>& n) { return 100.0 * static_cast<double>(n.exchange(0u)) / rays; };
        const double live = pct(g_behind_counts[1]), cams = pct(g_behind_counts[2]), remembered = pct(g_behind_counts[3]),
                     nothing = pct(g_behind_counts[4]);
        TestLog("off-screen camera refresh (5 s): " + PassFramesText());
        TestLog(cull_widen::WidenText());
        TestLog(std::format("rays behind the camera (5 s, 1 pixel in 16): {:.0f}; they end on a live main-view object "
                            "{:.1f} %, an off-screen camera's object {:.1f} %, a remembered object {:.1f} %, nothing "
                            "{:.1f} %",
                            rays, live, cams, remembered, nothing));
      }
      if (MaterialsWanted()) {
        // Native RT step 2: materials.
        const double mfills = std::max(1.0, static_cast<double>(g_mat_fills.exchange(0u, std::memory_order_relaxed)));
        std::array<float, 4> sun_dir = {};
        std::array<float, 4> sun_colour = {};
        const std::uint64_t sun_words = g_sun_words.load(std::memory_order_relaxed);
        float scale = 0.f;
        float exposure = 0.f;
        std::uint64_t fits = 0u;
        {
          const std::lock_guard lock(g_sun_mutex);
          sun_dir = g_sun_dir;
          sun_colour = g_sun_colour;
          scale = g_sun_scale;
          exposure = g_exposure;
          fits = g_sun_fits;
        }
        // Lamps at hits (Dec 10 2026, RtPocLampHits): fills that passed both light arrays to the trace, and fills where
        // it was on but S_LIGHT_ARRAY0 was unknown or in another buffer (then the hits get no lamps).
        // Dec 11 2026 (materials flicker): material reads out of bounds by where the material came from.
        {
          std::array<std::uint64_t, 8> o = {};
          std::uint64_t all = 0u;
          for (std::size_t k = 0u; k < o.size(); ++k) all += (o[k] = g_mat_oob_src[k].exchange(0u, std::memory_order_relaxed));
          const std::uint64_t cached = g_own_tex_hits.exchange(0u, std::memory_order_relaxed);
          const std::uint64_t learned = g_mem_learned.exchange(0u, std::memory_order_relaxed);
          {
            // DGI's own texture array (item 23, Dec 12 2026).
            std::array<std::uint64_t, 4> mc = {};
            for (std::size_t k = 0u; k < mc.size(); ++k) mc[k] = g_mirror_counts[k].exchange(0u, std::memory_order_relaxed);
            if (renodx::games::detroitbecomehuman::kTestLogs && TexMirrorWanted()) {  // Dec 13: MirrorLogText locks + scans
              TestLog(std::format("{}; trace (5 s): this frame's materials stored as DGI slots {}, remembered materials read "
                                  "through DGI's array {}, dropped (texture gone or never stored) {}, no DGI slot for the "
                                  "texture {}",
                                  MirrorLogText(), mc[0], mc[1], mc[2], mc[3]));
              std::array<std::uint64_t, 9> dw = {};
              for (std::size_t k = 0u; k < dw.size(); ++k) dw[k] = g_mirror_drop_why[k].exchange(0u, std::memory_order_relaxed);
              TestLog(std::format("texture mirror drops by cause (5 s): no cache entry for the word {} (no cache slot {}, "
                                  "never written {}, holds another word {}), DGI slot free (view destroyed or evicted) {}, "
                                  "slot reassigned {}, held but not live: 2 frames {}, 3 frames {}, 4+ frames {}; fresh "
                                  "instances primed (matprime) {}",
                                  dw[0], dw[6], dw[7], dw[8], dw[1], dw[2], dw[3], dw[4], dw[5],
                                  g_mat_primed.exchange(0u, std::memory_order_relaxed)));
              TestLog(std::format("broken values (NaN / Inf) written (5 s): reflections {}, glass {}, RT GI {}; hits with "
                                  "the full ray cone's texture level (raycone={}) {}",
                                  g_broken_values[0].exchange(0u, std::memory_order_relaxed),
                                  g_broken_values[1].exchange(0u, std::memory_order_relaxed),
                                  g_broken_values[2].exchange(0u, std::memory_order_relaxed),
                                  g_ray_cone_live.load(std::memory_order_relaxed),
                                  g_ray_cone_hits.exchange(0u, std::memory_order_relaxed)));
            }
          }
          if (learned != 0u) TestLog(std::format("colour memory taught by material-shaded hits (memlearn, 5 s): {} samples", learned));
          {
            // Root cause C (Dec 12 2026): the remembered objects' camera, and the chained camera's distance from it.
            const std::uint64_t exact = g_ghost_cam_exact_fills.exchange(0u, std::memory_order_relaxed);
            const std::uint64_t chain = g_ghost_cam_chain_fills.exchange(0u, std::memory_order_relaxed);
            const std::uint64_t none = g_ghost_cam_no_view_fills.exchange(0u, std::memory_order_relaxed);
            const std::uint64_t sum = g_ghost_cam_gap_um_sum.exchange(0u, std::memory_order_relaxed);
            const std::uint64_t gap_max = g_ghost_cam_gap_um_max.exchange(0u, std::memory_order_relaxed);
            const std::uint64_t step_max = g_ghost_cam_step_um_max.exchange(0u, std::memory_order_relaxed);
            const std::uint64_t turn_max = g_ghost_cam_turn_mdeg_max.exchange(0u, std::memory_order_relaxed);
            const std::uint64_t measured = exact + chain;
            const std::uint64_t ssr_first = g_contact_order_ssr_first.exchange(0u, std::memory_order_relaxed);
            const std::uint64_t contact_first = g_contact_order_contact_first.exchange(0u, std::memory_order_relaxed);
            const std::uint64_t sun_this = g_sun_scene_this_frame.exchange(0u, std::memory_order_relaxed);
            const std::uint64_t sun_last = g_sun_scene_last.exchange(0u, std::memory_order_relaxed);
            const std::uint64_t ao_ssr_first = g_ao_order_ssr_first.exchange(0u, std::memory_order_relaxed);
            const std::uint64_t ao_first = g_ao_order_ao_first.exchange(0u, std::memory_order_relaxed);
            const std::uint64_t ao_this = g_ao_scene_this_frame.exchange(0u, std::memory_order_relaxed);
            const std::uint64_t ao_last = g_ao_scene_last.exchange(0u, std::memory_order_relaxed);
            if (ao_ssr_first + ao_first + ao_this + ao_last != 0u) {
              TestLog(std::format("RT AO's scene (5 s, root cause D probe): this frame's SSR pass already recorded when "
                                  "the AO pass was recorded {} times, not yet {} times; with aoscene=1 the scene taken: "
                                  "this frame's {}, the last finished {} (a this-frame scene whose build signal was not "
                                  "submitted before AO's submit shows as \"build signal was not submitted yet\")",
                                  ao_ssr_first, ao_first, ao_this, ao_last));
            }
            if (ssr_first + contact_first + sun_this + sun_last != 0u) {
              TestLog(std::format("RT sun shadows' scene (5 s, root cause D): this frame's SSR pass already recorded "
                                  "when the contact pass was recorded {} times, not yet {} times; the scene traced: "
                                  "this frame's {}, the last finished {}",
                                  ssr_first, contact_first, sun_this, sun_last));
            }
            if (measured + none != 0u) {
              TestLog(std::format("remembered objects' camera (5 s): game's exact view {} fills, chained (ghostcam=0) {}, "
                                  "no exact view (chained used) {}; chained camera vs exact: mean {:.1f} mm, max {:.1f} mm, "
                                  "largest change between fills {:.1f} mm, largest turn {:.3f} deg",
                                  exact, chain, none, measured != 0u ? static_cast<double>(sum) / measured / 1000.0 : 0.0,
                                  gap_max / 1000.0, step_max / 1000.0, turn_max / 1000.0));
            }
          }
          if (all != 0u || cached != 0u) {
            TestLog(std::format("materials out of bounds by source (5 s): its draw {}, confirmed {}, same set {}, trusted {}, "
                                "alt {}, no source row {}, texture number \"none\" (no texture) {}; hits using DGI's own "
                                "texture number (owntex) {}", o[1], o[2], o[3], o[4], o[5], o[0] + o[6], o[7], cached));
          }
        }
        // Dec 11 2026 (sunsoft): the game's sun shadow filter widths as read from the main view's S_PASS.
        if (SunSoftWanted()) {
          std::array<float, 8> m = {};
          {
            const std::lock_guard lock(g_sun_mutex);
            m = g_sun_soft_metres;
          }
          TestLog(std::format("soft sun shadow (sunsoft): cascade splits {:.1f} / {:.1f} / {:.1f} / {:.1f} m, filter radius "
                              "{:.3f} / {:.3f} / {:.3f} / {:.3f} m", m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7]));
        }
        // Dec 11 2026 (rebuild Phase 3, hitibl): material hits that took the game's cubemaps as their shiny ambient.
        if (HitIblMode() != 0u) {
          std::array<std::uint64_t, 3> ibl = {};
          for (std::size_t k = 0u; k < ibl.size(); ++k) ibl[k] = g_hit_ibl_counts[k].exchange(0u, std::memory_order_relaxed);
          TestLog(std::format("hits with the game's cubemaps (hitibl {}): hits asking {}, held by a probe {} ({:.1f} %), "
                              "average coverage {:.2f}",
                              HitIblMode(), ibl[0], ibl[1],
                              ibl[0] != 0u ? 100.0 * static_cast<double>(ibl[1]) / static_cast<double>(ibl[0]) : 0.0,
                              ibl[0] != 0u ? static_cast<double>(ibl[2]) / 255.0 / static_cast<double>(ibl[0]) : 0.0));
        }
        if (g_lamp_rows_on.load(std::memory_order_relaxed) != 0u || g_lamp_rows_off.load(std::memory_order_relaxed) != 0u) {
          std::string detail;
          {
            const std::lock_guard lock(g_sun_mutex);
            detail = g_lamp_detail;
          }
          std::array<std::uint64_t, 6> gpu = {};
          for (std::size_t k = 0u; k < gpu.size(); ++k) gpu[k] = g_lamp_gpu_counts[k].exchange(0u, std::memory_order_relaxed);
          TestLog(std::format("lamps at hits GPU: groups {}, lamps seen (type 2-4) {}, listed {}, hits asking {}, lit {}, "
                              "lamp contributions {}", gpu[0], gpu[1], gpu[2], gpu[3], gpu[4], gpu[5]));
          TestLog(std::format("lamps at hits: fills with both light arrays {}, without {} (array 0 never seen {}); {}",
                              g_lamp_rows_on.exchange(0u, std::memory_order_relaxed),
                              g_lamp_rows_off.exchange(0u, std::memory_order_relaxed),
                              g_lamp_rows_unknown.exchange(0u, std::memory_order_relaxed), detail));
        }
        {
          std::string fail;
          {
            const std::lock_guard lock(g_sun_mutex);
            fail.swap(g_word_fail_detail);
          }
          if (!fail.empty()) TestLog("materials: last hit with its texture word past the material buffer: " + fail);
        }
        TestLog(std::format("materials: roughness (RT step 2, log only): pipelines with the game's roughness term {}, "
                            "with a material texture and plain UV behind it {}, the same texture word as the base colour {}; "
                            "base colour entries with a UV tiling scale (all fills since the last line) {}; BRDF (RtPocBrdf "
                            "{}): pipelines with a usable roughness read {}, metal read {} (fixed values {}, texture reads with a constant tweak {}), a read on another UV {}; "
                            "instances with a BRDF row (fills since the last line) {}",
                            g_rough_pipes_term.load(std::memory_order_relaxed),
                            g_rough_pipes_texture.load(std::memory_order_relaxed),
                            g_rough_pipes_same.load(std::memory_order_relaxed),
                            g_mat_scaled.exchange(0u, std::memory_order_relaxed), BrdfWanted() ? "on" : "off",
                            g_brdf_pipes_rough.load(std::memory_order_relaxed),
                            g_brdf_pipes_metal.load(std::memory_order_relaxed),
                            g_brdf_pipes_constant.load(std::memory_order_relaxed),
                            g_brdf_pipes_affine.load(std::memory_order_relaxed),
                            g_brdf_pipes_other_uv.load(std::memory_order_relaxed),
                            g_mat_brdf.exchange(0u, std::memory_order_relaxed)));
        TestLog(std::format(
            "materials: pipelines {}: base colour found {}, no albedo {}, no texture with a plain UV {}, UV not readable {}; "
            "per fill: instances with a base colour {:.0f} (shadow-map instances with their mesh's {:.0f}), without "
            "{:.0f}, unusable {:.0f}; per 5 s: hits with an entry {}, shaded {} (sunlit {}), outside the bounds {}, fit "
            "samples {}; sun {:.3f} {:.3f} {:.3f} (usable {}), colour {:.3g} {:.3g} {:.3g}, fitted scale {:.4g} ({} fits); "
            "fills whose bound set no draw of the frame used (no entries) {}; remembered materials not in use this frame "
            "(left out, per fill) {:.1f}, tried without an object number (not this frame's main view in the bound set) {:.1f}; exposure {:.5g} (EV100 {:.2f}), jumps {}, sun scale without exposure {:.4g}; "
            "the game's GI: fills with it {}, hits lit by it {}, bindless layouts without its bindings {}; the game's sun "
            "(light 0) colour {:.3g} {:.3g} {:.3g}, diffuse intensity {:.4g}",
            g_albedo_pipes.load(std::memory_order_relaxed), g_albedo_pipes_ok.load(std::memory_order_relaxed),
            g_albedo_pipes_no_albedo.load(std::memory_order_relaxed),
            g_albedo_pipes_no_texture.load(std::memory_order_relaxed), g_albedo_pipes_no_uv.load(std::memory_order_relaxed),
            static_cast<double>(g_mat_entries.exchange(0u, std::memory_order_relaxed)) / mfills,
            static_cast<double>(g_mat_from_mesh.exchange(0u, std::memory_order_relaxed)) / mfills,
            static_cast<double>(g_mat_no_source.exchange(0u, std::memory_order_relaxed)) / mfills,
            static_cast<double>(g_mat_unusable.exchange(0u, std::memory_order_relaxed)) / mfills,
            g_mat_hits.exchange(0u, std::memory_order_relaxed), g_mat_shaded.exchange(0u, std::memory_order_relaxed),
            g_mat_lit.exchange(0u, std::memory_order_relaxed), g_mat_bounds.exchange(0u, std::memory_order_relaxed),
            g_mat_samples.exchange(0u, std::memory_order_relaxed), sun_dir[0], sun_dir[1], sun_dir[2],
            sun_dir[3] > 0.5f ? "yes" : "no", sun_colour[0], sun_colour[1], sun_colour[2], scale, fits,
            g_set_not_this_frame.exchange(0u, std::memory_order_relaxed),
            static_cast<double>(g_mat_not_resident.exchange(0u, std::memory_order_relaxed)) / mfills,
            static_cast<double>(g_mat_no_object.exchange(0u, std::memory_order_relaxed)) / mfills, exposure,
            exposure > 0.f ? std::log2(1.f / (1.2f * exposure)) : 0.f,
            g_exposure_jumps.exchange(0u, std::memory_order_relaxed), scale,
            g_gi_fills.exchange(0u, std::memory_order_relaxed), g_gi_hits.exchange(0u, std::memory_order_relaxed),
            g_gi_layouts_without.load(std::memory_order_relaxed), HalfToFloat(sun_words & 0xFFFFu),
            HalfToFloat((sun_words >> 16u) & 0xFFFFu), HalfToFloat((sun_words >> 32u) & 0xFFFFu),
            HalfToFloat((sun_words >> 48u) & 0xFFFFu)));
      }
      {
        {
          // Dec 10 2026 (the author: "add logging that shows these kinds of flickers"): what changed at the same glass pixel
          // from one frame to the next (every 8th pixel; detroit_rt_reflect.glsli ProbeRecord).
          std::array<std::uint64_t, 61> p = {};
          for (std::size_t k = 0u; k < p.size(); ++k) p[k] = g_probe_counts[k].exchange(0u, std::memory_order_relaxed);
          const double compared = static_cast<double>(std::max<std::uint64_t>(p[0], 1u));
          const auto pct = [compared](std::uint64_t v) { return 100.0 * static_cast<double>(v) / compared; };
          TestLog(std::format("flicker probe (glass reflections, 5 s): probes recorded {}, compared with the frame before {}; "
                          "changed: another object hit {:.2f} % (plus the same spot renumbered {:.2f} %), screen colour <-> shaded {:.2f} %, material found <-> "
                          "not {:.2f} %, sunlit <-> shadow {:.2f} %, material <-> colour memory {:.2f} %, brightness "
                          "jump x1.7+ with nothing else changed: screen-coloured {:.2f} %, material-shaded {:.2f} %",
                          p[6], p[0], pct(p[1]), pct(p[8]), pct(p[2]), pct(p[3]), pct(p[4]), pct(p[7]), pct(p[5]), pct(p[9])));
          // The colour source changes by reason (trace reason - 40: 0 on screen, 1 not shown by the screen, 2 no hit,
          // 4 borrowed, 5 aimed, 6 colour memory, 7 object colour, 8 surface colour, 9 distance map, 10 material).
          std::string from_text, to_text;
          for (std::size_t k = 0u; k < 16u; ++k) {
            if (p[10u + k] != 0u) from_text += std::format(" r{}: {:.2f} %", 40u + k, pct(p[10u + k]));
            if (p[26u + k] != 0u) to_text += std::format(" r{}: {:.2f} %", 40u + k, pct(p[26u + k]));
          }
          TestLog(std::format("flicker probe: colour source changes from{}; to{}", from_text.empty() ? " none" : from_text,
                          to_text.empty() ? " none" : to_text));
          // Real object changes by scene kind (the hit instance's mask bit; 0x01 normal, 0x02 blend + depth write,
          // 0x04 shadow-map objects, 0x08 glass, 0x10 opaque static, 0x20 opaque moving, 0x40 placed static).
          std::string went, came;
          for (std::size_t b = 0u; b < 8u; ++b) {
            if (p[42u + b] != 0u) went += std::format(" 0x{:02X}: {:.2f} %", 1u << b, pct(p[42u + b]));
            if (p[51u + b] != 0u) came += std::format(" 0x{:02X}: {:.2f} %", 1u << b, pct(p[51u + b]));
          }
          if (p[50] != 0u) went += std::format(" no hit: {:.2f} %", pct(p[50]));
          if (p[59] != 0u) came += std::format(" no hit: {:.2f} %", pct(p[59]));
          TestLog(std::format("flicker probe: objects that went{}; came{}; came back after one frame (on, off, on) {:.2f} % (box {})", went.empty() ? " none" : went,
                          came.empty() ? " none" : came, pct(p[60]),
                          g_probe_box_b.load(std::memory_order_relaxed) != 0u
                              ? std::format("{},{} - {},{}", g_probe_box_a.load() & 0xFFFFu, g_probe_box_a.load() >> 16u,
                                            g_probe_box_b.load() & 0xFFFFu, g_probe_box_b.load() >> 16u)
                              : std::string("whole screen")));
        }
        // Dec 9 2026: the material bound checks, per 5 s.
        TestLog(std::format("materials: hits outside the bounds by check: material number {}, UV vertex {}, position "
                            "vertex {}, material word past its buffer {}, texture number past the array or none {}",
                            g_mat_bound_checks[0].exchange(0u), g_mat_bound_checks[1].exchange(0u),
                            g_mat_bound_checks[2].exchange(0u), g_mat_bound_checks[3].exchange(0u),
                            g_mat_bound_checks[4].exchange(0u)));
        TestLog(std::format("leaves: leaf test over 5 s (1 pixel in 256): candidates {}, kept as leaf {}, passed through a "
                            "gap {}; fills whose leaf draws' majority set is the bound one {} / another {}; this frame's "
                            "leaf draws in the bound set {} / another {}; SSR passes binding this present's set {} / "
                            "the last present's {} (of them a set without the game's GI bindings {}); main copies matched to their prepass by index range {}, leaf entries "
                            "with the main copy's material {}; this frame's leaf draws whose index range a bound-set draw "
                            "has {}, whose object number {}, with another frame key {}, depth-equal {}",
                            g_leaf_test_counts[0].exchange(0u), g_leaf_test_counts[1].exchange(0u),
                            g_leaf_test_counts[2].exchange(0u), g_leaf_majority_bound.exchange(0u),
                            g_leaf_majority_other.exchange(0u), g_leaf_draws_bound.exchange(0u),
                            g_leaf_draws_other.exchange(0u), g_bound_from_this.exchange(0u),
                            g_bound_from_last.exchange(0u), g_nogi_bound.exchange(0u), g_leaf_by_range.exchange(0u), g_leaf_merged.exchange(0u),
                            g_leaf_range_in_bound.exchange(0u), g_leaf_object_in_bound.exchange(0u),
                            g_leaf_other_key.exchange(0u), g_leaf_depth_equal.exchange(0u)));
        // RT review fixes (Dec 9 2026): per 5 s.
        std::size_t live_sets = 0u, pools = 0u;
        {
          auto& life = SetLife();
          const std::lock_guard lock(life.mutex);
          live_sets = life.sets.size();
          pools = life.pools.size();
        }
        TestLog(std::format(
            "review fixes: RTAO / RT shadow passes NOT traced because the scene's build signal was not submitted yet {}, "
            "because the submit could not take the wait {}; game submits given the scene-built wait {}; build signals "
            "{} (failed {}); frame sets not bound (freed, unknown or too old) {}; set hooks {}, live sets {} in {} pools, "
            "tracking entries forgotten {}, pool resets / destroys {}, whole-map clears at the cap {}; the game's compute "
            "pipeline bound again after DGI passes {}; sets with a variable texture count {} (so far); records with the "
            "slot taken at submit {} (unusable: no slot in their set {}), deferslot {}; the frame's set (most main-view "
            "draws) changed within a present {}",
            g_ao_not_built.exchange(0u, std::memory_order_relaxed),
            g_ao_not_patchable.exchange(0u, std::memory_order_relaxed),
            g_ao_built_waits.exchange(0u, std::memory_order_relaxed), g_built_signals.exchange(0u, std::memory_order_relaxed),
            g_built_signal_failed.exchange(0u, std::memory_order_relaxed),
            g_frame_set_rejected.exchange(0u, std::memory_order_relaxed),
            g_set_lifetime_hooked.load(std::memory_order_relaxed) ? "on" : "OFF", live_sets, pools,
            g_sets_forgotten.exchange(0u, std::memory_order_relaxed),
            g_set_pool_resets.exchange(0u, std::memory_order_relaxed),
            g_tracking_cap_clears.exchange(0u, std::memory_order_relaxed),
            g_compute_rebinds.exchange(0u, std::memory_order_relaxed), g_variable_sets.load(std::memory_order_relaxed),
            g_deferred_resolved.exchange(0u, std::memory_order_relaxed),
            g_deferred_unusable.exchange(0u, std::memory_order_relaxed),
            g_defer_slots.load(std::memory_order_relaxed) ? "on" : "off",
            g_frame_set_switches.exchange(0u, std::memory_order_relaxed)));
      }
      if (GlassPossible()) {
        // RT glass (Dec 8 2026, roadmap C1).
        const double gfills = std::max(1.0, static_cast<double>(g_glass_fills.exchange(0u, std::memory_order_relaxed)));
        float ibl = 0.f;
        {
          const std::lock_guard lock(g_sun_mutex);
          ibl = g_ibl_intensity;
        }
        std::array<std::uint32_t, 8> composite = {};
        if (std::uint32_t* counts = g_glass_counts.load(std::memory_order_acquire); counts != nullptr) {
          std::memcpy(composite.data(), counts, sizeof(composite));
          std::memset(counts, 0, sizeof(composite));
          // The glass match check (Dec 12 2026, test builds; RtPocGlassCheck=1): DGI's copy vs where the game's patched
          // glass shaders drew, per pixel (words 8-11) and per glass object (the table from word 16), then cleared.
          const std::uint64_t matched = counts[8], other = counts[9], phantom = counts[10], missed = counts[11];
          if (GlassCheckOn() && matched + other + phantom + missed != 0u) {
            struct Row {
              std::uint32_t key, phantom, matched, other;
            };
            std::vector<Row> rows;
            for (std::uint32_t slot = 0u; slot < 1024u; ++slot) {
              const std::uint32_t* t = counts + 16u + slot * 4u;
              if (t[0] != 0u && t[1] != 0u) rows.push_back({t[0], t[1], t[2], t[3]});
            }
            std::sort(rows.begin(), rows.end(), [](const Row& a, const Row& b) { return a.phantom > b.phantom; });
            std::string worst;
            {
              const std::lock_guard lock(g_glass_facts_mutex);
              for (std::size_t k = 0u; k < rows.size() && k < 8u; ++k) {
                const auto f = g_glass_facts.find(rows[k].key);
                worst += std::format("{}  [{:08X}] phantom {} matched {} other depth {}: {}", "\n", rows[k].key,
                                     rows[k].phantom, rows[k].matched, rows[k].other,
                                     f != g_glass_facts.end() ? f->second : std::string("(not in this run's glass entries)"));
              }
            }
            // The depth relation: the busiest ratio buckets (fragment depth / stored glass depth where they differ).
            std::string hist;
            {
              const std::uint32_t* h = counts + 16u + 1024u * 4u;
              std::vector<std::pair<std::uint32_t, std::uint32_t>> coarse, fine;
              for (std::uint32_t b = 0u; b < 80u; ++b) if (h[b] != 0u) coarse.push_back({h[b], b});
              for (std::uint32_t b = 0u; b < 64u; ++b) if (h[80u + b] != 0u) fine.push_back({h[80u + b], b});
              std::sort(coarse.rbegin(), coarse.rend());
              std::sort(fine.rbegin(), fine.rend());
              hist = "; not matched: 1 + the closest fragment's distance from DGI's glass plane / its depth (> 1 behind it), busiest 0.05 buckets:";
              for (std::size_t k = 0u; k < coarse.size() && k < 5u; ++k) {
                hist += std::format(" {:.2f}-{:.2f} x{}", coarse[k].second * 0.05, coarse[k].second * 0.05 + 0.05, coarse[k].first);
              }
              hist += "; in 0.9-1.1:";
              for (std::size_t k = 0u; k < fine.size() && k < 5u; ++k) {
                hist += std::format(" {:.4f} x{}", 0.9 + fine[k].second * 0.003125, fine[k].first);
              }
            }
            const double all = static_cast<double>(matched + other + phantom);
            TestLog(std::format("glass match check (5 s, pixels): DGI's glass {}: drawn by the game at its depth {:.1f} %, "
                                "at another depth {:.1f} %, NOT drawn (phantom) {:.1f} %; drawn by the game where DGI has none "
                                "{}; objects with phantom pixels {} (worst first):{}",
                                matched + other + phantom, all > 0.0 ? 100.0 * matched / all : 0.0,
                                all > 0.0 ? 100.0 * other / all : 0.0, all > 0.0 ? 100.0 * phantom / all : 0.0, missed,
                                rows.size(), worst + hist));
          }
          std::memset(counts + 8u, 0, (kGlassCountBytes / 4u - 8u) * 4u);
        }
        const double cframes = std::max(1.0, static_cast<double>(composite[5]));
        {
          const double gf = gfills;
          TestLog(std::format(
              "glass: refractive glass draws per fill {:.1f}: another depth target {:.1f}, no object matrix {:.1f}, this "
              "frame's key {:.1f} (placed as glass in the main pass {:.1f}), neither this nor the last frame's key {:.1f} "
              "(the rest is placed from the last frame)",
              static_cast<double>(g_glass_refract_seen.exchange(0u, std::memory_order_relaxed)) / gf,
              static_cast<double>(g_glass_refract_other_depth.exchange(0u, std::memory_order_relaxed)) / gf,
              static_cast<double>(g_glass_refract_no_matrix.exchange(0u, std::memory_order_relaxed)) / gf,
              static_cast<double>(g_glass_refract_this_frame.exchange(0u, std::memory_order_relaxed)) / gf,
              static_cast<double>(g_glass_refract_in_main.exchange(0u, std::memory_order_relaxed)) / gf,
              static_cast<double>(g_glass_refract_other_key.exchange(0u, std::memory_order_relaxed)) / gf));
        }
        {
          std::vector<std::pair<std::uint32_t, std::array<std::uint32_t, 6>>> meshes;
          {
            const std::lock_guard lock(g_glass_moving_mutex);
            meshes.assign(g_glass_moving_meshes.begin(), g_glass_moving_meshes.end());
            g_glass_moving_meshes.clear();
          }
          std::sort(meshes.begin(), meshes.end(), [](const auto& a, const auto& b) { return a.second[0] > b.second[0]; });
          std::string text;
          for (std::size_t i = 0u; i < meshes.size() && i < 8u; ++i) {
            const auto& m = meshes[i].second;
            text += std::format("{}vs 0x{:08X}: {} (cloth {}, character shader {}, skinned {}, SRC_ALPHA {}, left out {})",
                                i == 0u ? "" : "; ", meshes[i].first, m[0], m[1], m[2], m[3], m[4], m[5]);
          }
          if (!meshes.empty()) TestLog("glass: moving or character glass meshes over 5 s by vertex shader: " + text);
        }
        {
          // Second pass (Dec 8 2026): the shaders' own F0 / roughness and the fog.
          std::size_t materials = 0u;
          {
            const std::lock_guard lock(g_glass_material_mutex);
            materials = g_glass_materials.size();
          }
          std::array<float, 4> setup = {}, crop = {};
          bool fog_read = false;
          {
            const std::lock_guard lock(g_sun_mutex);
            setup = g_fog_setup;
            crop = g_fog_sub_crop;
            fog_read = g_fog_read;
          }
          TestLog(std::format(
              "glass: shader values: glass pipelines with F0 read {}, roughness read {}, reading the fog volume {} (of "
              "{}); {} distinct values (table full {}); per fill: glass instances with the shader's values {:.1f}, with "
              "smooth normals {:.1f}, drawn with another set than the bound one (no zone; RT review 5) {:.1f} (of them "
              "with the same DFG texture, so it is used {:.1f}), with fog {:.1f}, fog left out (no fog view known for the fill) {:.1f}; fog {} (setup {:.4g} {:.4g} {:.4g} {:.4g}, crop "
              "{:.4g} {:.4g}{}); shader values {}; coarse colours {}; strong glass {}; warm-ups after a pause {}",
              g_glass_shaders_f0.load(std::memory_order_relaxed), g_glass_shaders_rough.load(std::memory_order_relaxed),
              g_glass_shaders_fog.load(std::memory_order_relaxed), g_glass_pipes.load(std::memory_order_relaxed),
              materials, g_glass_shaders_full.load(std::memory_order_relaxed),
              static_cast<double>(g_glass_material_instances.exchange(0u, std::memory_order_relaxed)) / gfills,
              static_cast<double>(g_glass_smooth.exchange(0u, std::memory_order_relaxed)) / gfills,
              static_cast<double>(g_glass_other_set.exchange(0u, std::memory_order_relaxed)) / gfills,
              static_cast<double>(g_glass_dfg_shared.exchange(0u, std::memory_order_relaxed)) / gfills,
              static_cast<double>(g_glass_fog_instances.exchange(0u, std::memory_order_relaxed)) / gfills,
              static_cast<double>(g_glass_fog_other_set.exchange(0u, std::memory_order_relaxed)) / gfills,
              g_glass_fog_on.load(std::memory_order_relaxed) ? "on" : "off (test word)", setup[0], setup[1], setup[2],
              setup[3], crop[0], crop[1], fog_read ? "" : ", NOT read", 
              g_glass_constants_on.load(std::memory_order_relaxed) ? "on" : "off (defaults; test word)",
              g_glass_coarse.load(std::memory_order_relaxed) >= 2   ? "in full (test word)"
              : g_glass_coarse.load(std::memory_order_relaxed) <= 0 ? "none (default; the cells flickered while moving)"
                                                                    : "capped (Fresnel weight <= 0.15; test word)",
              g_glass_strong.load(std::memory_order_relaxed) ? "in full (test word)" : "ray-traced up to plain glass",
              g_glass_warmups.load(std::memory_order_relaxed)));
          std::vector<std::pair<std::uint32_t, std::array<std::uint32_t, 6>>> shaders;
          {
            const std::lock_guard lock(g_glass_no_ibl_mutex);
            shaders.assign(g_glass_no_ibl_shaders.begin(), g_glass_no_ibl_shaders.end());
            g_glass_no_ibl_shaders.clear();
          }
          std::sort(shaders.begin(), shaders.end(), [](const auto& a, const auto& b) { return a.second[0] > b.second[0]; });
          std::string text;
          for (std::size_t i = 0u; i < shaders.size() && i < 10u; ++i) {
            const auto& m = shaders[i].second;
            text += std::format("{}ps 0x{:08X}: {} (ONE {}, SRC_ALPHA {}, other blend {}, no blend {}, moving {})",
                                i == 0u ? "" : "; ", shaders[i].first, m[0], m[1], m[2], m[3], m[4], m[5]);
          }
          if (!shaders.empty()) {
            TestLog(std::format("glass: see-through draws without the cubemap array over 5 s by pixel shader ({} "
                                "shaders): {}", shaders.size(), text));
          }
        }
        TestLog(std::format(
            "glass composite per frame (render pixels): the glass pass found glass {:.0f}, the game's layer shows glass "
            "{:.0f}, both {:.0f}, changed {:.0f}, average |change| luminance there {:.5f} ({} composites counted)",
            composite[0] / cframes, composite[1] / cframes, composite[2] / cframes, composite[3] / cframes,
            composite[3] != 0u ? static_cast<double>(composite[4]) * 1.0e-4 / static_cast<double>(composite[3]) : 0.0,
            composite[5]));
        TestLog(std::format(
            "glass ({}{}): glass pipelines {} (blending ONE x source {}, SRC_ALPHA {}; refractive {}); per fill: "
            "see-through objects on screen {:.1f}: not glass as no cubemap array {:.1f}, moving with a cut-out test "
            "{:.1f}, on a character (moving rule {}) {:.1f}, another blend (additive pipelines {}) {:.1f}; glass instances {:.1f} (SRC_ALPHA "
            "{:.1f}; moving {:.1f}: skinned {:.1f}, camera-space {:.1f}; with a cut-out test {:.1f}; drawn without depth "
            "writes {:.1f}; refractive from the last frame {:.1f}, left out without that frame's camera {:.1f}), with "
            "positions {:.1f}; per 5 s: glass passes {}, composites {}, skipped without the glass layer {}, without a "
            "glass pass {} (the last glass result added again {}); glass pixels found {}, with a ray-traced colour {}; the game's _fIBLIntensity {:.4g}",
            ReflectionGlassEnabled() ? "on" : "off",
            g_glass_all.load(std::memory_order_relaxed) ? ", every see-through object (glassall)" : "",
            g_glass_pipes.load(std::memory_order_relaxed),
            g_glass_pipes_premul.load(std::memory_order_relaxed), g_glass_pipes_alpha.load(std::memory_order_relaxed),
            g_glass_pipes_refract.load(std::memory_order_relaxed),
            static_cast<double>(g_glass_seen.exchange(0u, std::memory_order_relaxed)) / gfills,
            static_cast<double>(g_glass_no_ibl.exchange(0u, std::memory_order_relaxed)) / gfills,
            static_cast<double>(g_glass_cut_out.exchange(0u, std::memory_order_relaxed)) / gfills,
            g_glass_moving_rule.load(std::memory_order_relaxed),
            static_cast<double>(g_glass_moving_character.exchange(0u, std::memory_order_relaxed)) / gfills,
            g_glass_pipes_additive.load(std::memory_order_relaxed),
            static_cast<double>(g_glass_other_blend.exchange(0u, std::memory_order_relaxed)) / gfills,
            static_cast<double>(g_glass_placed.exchange(0u, std::memory_order_relaxed)) / gfills,
            static_cast<double>(g_glass_alpha_blend.exchange(0u, std::memory_order_relaxed)) / gfills,
            static_cast<double>(g_glass_moving.exchange(0u, std::memory_order_relaxed)) / gfills,
            static_cast<double>(g_glass_moving_skin.exchange(0u, std::memory_order_relaxed)) / gfills,
            static_cast<double>(g_glass_moving_camera.exchange(0u, std::memory_order_relaxed)) / gfills,
            static_cast<double>(g_glass_cut_out_placed.exchange(0u, std::memory_order_relaxed)) / gfills,
            static_cast<double>(g_glass_layer_only.exchange(0u, std::memory_order_relaxed)) / gfills,
            static_cast<double>(g_glass_refract_placed.exchange(0u, std::memory_order_relaxed)) / gfills,
            static_cast<double>(g_glass_refract_no_view.exchange(0u, std::memory_order_relaxed)) / gfills,
            static_cast<double>(g_glass_entries.exchange(0u, std::memory_order_relaxed)) / gfills,
            g_glass_passes.exchange(0u, std::memory_order_relaxed),
            g_glass_composites.exchange(0u, std::memory_order_relaxed),
            g_glass_no_layer.exchange(0u, std::memory_order_relaxed), g_glass_no_pass.exchange(0u, std::memory_order_relaxed),
            g_glass_reused.exchange(0u, std::memory_order_relaxed),
            g_glass_pixels.exchange(0u, std::memory_order_relaxed), g_glass_traced.exchange(0u, std::memory_order_relaxed),
            ibl));
        {
          std::string jit;
          {
            const std::lock_guard lock(g_glass_jitter_mutex);
            jit += std::format("glass row 262 (this frame's jitter in NDC, last 8 fills of {}):", g_glass_row_jitter_count);
            for (std::size_t k = 0u; k < g_glass_row_jitter.size(); ++k) {
              const auto& v = g_glass_row_jitter[(g_glass_row_jitter_count + k) % g_glass_row_jitter.size()];
              jit += std::format(" ({:.5f}, {:.5f}{})", v[0], v[1], v[3] > 0.5f ? "" : " unknown");
            }
          }
          const std::uint64_t found = g_glass_raster_counts[0].exchange(0u, std::memory_order_relaxed);
          const std::uint64_t confirmed = g_glass_raster_counts[1].exchange(0u, std::memory_order_relaxed);
          const std::uint64_t no_depth = g_glass_raster_counts[2].exchange(0u, std::memory_order_relaxed);
          if (const std::string in_shader = GlassInShaderStatus(); !in_shader.empty()) TestLog(in_shader);
          {
            // Dec 12 2026: the scene depth check (detroit_rt_glass SceneDepthCheck, words 440-703).
            std::array<std::uint64_t, 264> c = {};
            for (std::size_t k = 0u; k < c.size(); ++k) c[k] = g_scene_depth_counts[k].exchange(0u, std::memory_order_relaxed);
            const auto peaks = [&](std::size_t base) {
              std::array<std::pair<std::uint64_t, std::size_t>, 64> v = {};
              std::uint64_t total = 0u;
              for (std::size_t k = 0u; k < 64u; ++k) {
                v[k] = {c[base + k], k};
                total += c[base + k];
              }
              std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
              std::string text = std::format("{} in 0.9-1.1:", total);
              for (std::size_t k = 0u; k < 5u && v[k].first != 0u; ++k) {
                text += std::format(" {:.4f} x{}", 0.9 + 0.003125 * static_cast<double>(v[k].second), v[k].first);
              }
              return text;
            };
            const std::uint64_t hits = c[0] + c[1] + c[2];
            {
              std::array<std::uint32_t, 8> z = {};
              for (std::size_t k = 0u; k < z.size(); ++k) z[k] = g_glass_pass_sizes[k].load(std::memory_order_relaxed);
              float inv_x = 0.f, inv_y = 0.f;
              std::memcpy(&inv_x, &z[6], 4u);
              std::memcpy(&inv_y, &z[7], 4u);
              const std::uint64_t comp = g_glass_composite_size.load(std::memory_order_relaxed);
              TestLog(std::format("glass sizes: SSR constants' output viewport {}x{} (1 / inverse size {:.1f}x{:.1f}), glass "
                                  "pass image {}x{}, its depth input {}x{}, the composite's image (the game's glass "
                                  "target) {}x{}, in-shader images {}",
                                  z[0], z[1], inv_x > 0.f ? 1.f / inv_x : 0.f, inv_y > 0.f ? 1.f / inv_y : 0.f, z[2], z[3],
                                  z[4], z[5], comp >> 32u, comp & 0xFFFFFFFFu, GlassInShaderExtentText()));
              TestLog(std::format("glass left out by the small-glass limit (5 s, band-aid item 38): refractive {} pixels, "
                                  "other glass without a twin {} pixels",
                                  g_glass_small_left[0].exchange(0u, std::memory_order_relaxed),
                                  g_glass_small_left[1].exchange(0u, std::memory_order_relaxed)));
            }
            if (c[6] != 0u) {
              TestLog(std::format("scene depth check (5 s, solid objects, ratio = game depth / DGI hit along the same camera "
                                  "ray): pixels {}, hits {} (under 2 m {}, 2-6 m {}, further {}), no hit {}, within 0.1 % "
                                  "{:.2f} %, under 0.9 {}, from 1.1 {}; buckets of 0.003125 (start), SSR convention: under 2 m "
                                  "{}; 2-6 m {}; further {}; full inverse projection, all: {}",
                                  c[6], hits, c[0], c[1], c[2], c[3],
                                  hits != 0u ? 100.0 * static_cast<double>(c[7]) / static_cast<double>(hits) : 0.0, c[4],
                                  c[5], peaks(8u), peaks(72u), peaks(136u), peaks(200u)));
            }
          }
          TestLog(std::format("glass raster check (5 s): depth-writing glass pixels {}, confirmed by the game's depth {:.2f} %, "
                              "glass without depth writes {}; {}",
                              found, found != 0u ? 100.0 * static_cast<double>(confirmed) / static_cast<double>(found) : 0.0,
                              no_depth, jit));
        }
        const auto take = [](GlassRecordReason r) {
          return g_glass_records[static_cast<std::size_t>(r)].exchange(0u, std::memory_order_relaxed);
        };
        TestLog(std::format("glass records (5 s): glass pass ran {}; none because: support pass {}, glass pass failed {}, "
                            "glass image / DFG not ready {}, no cubemap pass set this frame {}, no bindless set this "
                            "frame {} (none taken on this thread yet {}, set freed since {}, layout not a known "
                            "bindless layout {}, a no-GI set 4 {}), no layout {}",
                            take(GlassRecordReason::kRan), take(GlassRecordReason::kSupportPass),
                            take(GlassRecordReason::kFailed), take(GlassRecordReason::kNotPrepared),
                            take(GlassRecordReason::kNoAim), take(GlassRecordReason::kNoLeafSet),
                            take(GlassRecordReason::kLeafNoneTaken), take(GlassRecordReason::kLeafFreed),
                            take(GlassRecordReason::kLeafLayoutUnknown), take(GlassRecordReason::kLeafNoGi),
                            take(GlassRecordReason::kNoLayout)));
      }
    }
    TestLog(batch_text);
    sc.destroyed_buffer_meshes = 0u;
  }
  {
    const std::uint32_t used = g_game_resets_used.exchange(0u, std::memory_order_relaxed);
    const std::uint32_t ignored = g_game_resets_ignored.exchange(0u, std::memory_order_relaxed);
    const std::uint32_t unknown = g_game_resets_unknown.exchange(0u, std::memory_order_relaxed);
    const std::uint32_t move_max = g_game_reset_move_max_um.exchange(0u, std::memory_order_relaxed);
    const std::uint32_t turn_max = g_game_reset_turn_max_mdeg.exchange(0u, std::memory_order_relaxed);
    const std::uint32_t late = g_game_resets_late.exchange(0u, std::memory_order_relaxed);
    if (used != 0u || ignored != 0u || unknown != 0u || late != 0u) {
      TestLog(std::format("reflections: the game dropped its reflection history in {} frames: the RT denoiser restarted "
                      "at {} (the game's camera jumped), kept its history at {} (no jump), also restarted at {} (camera motion "
                      "unknown); at those frames the game's camera moved at most {:.1f} cm and turned at most "
                      "{:.2f} deg; restarted one or two frames later, when the jump was confirmed, {} times (late "
                      "restart {})",
                      used + ignored + unknown, used, ignored, unknown, move_max / 10000.0, turn_max / 1000.0, late,
                      ReflectionLateCutReset() ? "on" : "off"));
    }
    const std::uint32_t boosts = g_cut_boosts.exchange(0u, std::memory_order_relaxed);
    const std::uint32_t boost_held = sc.boost_held;
    sc.boost_held = 0u;
    if (boosts != 0u || boost_held != 0u || !g_cut_boost_live.load(std::memory_order_relaxed)) {
      TestLog(std::format("reflections: camera switches (held camera jumps) {}: the next {} fills could build up to {} "
                          "new meshes each instead of {} (cutboost {}); boosted fills held to {} by a slow frame "
                          "(over {} ms): {}",
                          boosts, kCutBoostFills, kMaxBuildsPerFill * 5u, kMaxBuildsPerFill,
                          g_cut_boost_live.load(std::memory_order_relaxed) ? "on" : "off", kMaxBuildsPerFill,
                          kSlowFillGapMs, boost_held));
    }
    std::uint32_t kinds[8] = {};
    std::uint32_t checked = 0u;
    for (int i = 0; i < 8; ++i) {
      kinds[i] = g_camera_check_kinds[i].exchange(0u, std::memory_order_relaxed);
      checked += kinds[i];
    }
    const std::uint32_t check_move = g_camera_check_move_max.exchange(0u, std::memory_order_relaxed);
    const std::uint32_t check_turn = g_camera_check_turn_max.exchange(0u, std::memory_order_relaxed);
    const std::uint32_t check_run = g_camera_check_run_max.exchange(0u, std::memory_order_relaxed);
    if (checked != 0u) {
      TestLog(std::format("reflections: camera check: {} frames; the matched snapshot was this frame's camera (within "
                      "0.3 mm / 0.002 deg of the chained one) in {}, off by about one frame's motion in {} (another "
                      "frame's camera) and off otherwise in {} (largest {:.2f} cm, {:.3f} deg); jumps (cuts, the "
                      "snapshot was used) {}; no match {}; longest run of chained frames {}; re-synced to the "
                      "snapshots {} times (the game moved the camera without saying so); far snapshots of another "
                      "view the game drew beside this camera {} (ignored: not a jump); taken as the frame's own camera by the game's "
                      "frame number {} (item 22)",
                      checked, kinds[0], kinds[1], kinds[2], check_move / 100.0, check_turn / 1000.0, kinds[3],
                      kinds[4], check_run, kinds[5], kinds[6], kinds[7]));
    }
  }
}

