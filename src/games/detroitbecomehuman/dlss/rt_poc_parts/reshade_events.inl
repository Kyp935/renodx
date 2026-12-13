// ReShade events and the native RT step 1 probe.
// Part of rt_poc.cpp: included at its original place inside it (rebuild Phase 2, Dec 11 2026: the code
// was moved unchanged, in the same order; not a standalone header).

// ---- ReShade events ---------------------------------------------------------------------------
// Cubemap probe (RtPoc=4): each pipeline's creation layout, and the IBL structs' offsets in pixel shaders.
void ProbeOnInitPipeline(reshade::api::pipeline_layout layout, std::uint32_t subobject_count,
                         const reshade::api::pipeline_subobject* subobjects, reshade::api::pipeline pipeline) {
  try {
    {
      auto& t = Probe();
      const std::lock_guard lock(t.mutex);
      if (t.pipeline_layouts.size() >= 65536u) t.pipeline_layouts.clear();
      t.pipeline_layouts[pipeline.handle] = layout.handle;
    }
    for (std::uint32_t i = 0u; i < subobject_count && subobjects != nullptr; ++i) {
      const auto& sub = subobjects[i];
      if (sub.type != reshade::api::pipeline_subobject_type::pixel_shader || sub.data == nullptr || sub.count == 0u) {
        continue;
      }
      const auto& desc = static_cast<const reshade::api::shader_desc*>(sub.data)[0];
      // Dec 11 2026 (rebuild Phase 3 review): test builds only. Its answer is settled (98 test runs: every struct offset
      // and the S_IBL_ARRAY stride match the game's sources); release RT builds no longer parse each cubemap shader for it.
      if constexpr (renodx::games::detroitbecomehuman::kTestLogs) ProbeCheckIblSpirv(desc.code, desc.code_size, pipeline.handle);
    }
  } catch (...) {
  }
}

void OnInitPipeline(reshade::api::device*, reshade::api::pipeline_layout layout, std::uint32_t subobject_count,
                    const reshade::api::pipeline_subobject* subobjects, reshade::api::pipeline pipeline) {
  if (ReflectionsWanted()) ProbeOnInitPipeline(layout, subobject_count, subobjects, pipeline);
  try {
    // Output state first (blend and depth-stencil subobjects), then the vertex shader.
    std::uint8_t state = 0u;
    int blend_src = -1;  // render target 0's source colour blend factor (-1: blending off; RT glass log)
    bool glass_refract = false;  // RT glass: the game's refractive glass (kGlassRefract)
    std::uint32_t glass_bits = 0u;   // RT glass: PipelineInfo::glass_bits
    std::uint32_t glass_known = 0u;  // RT glass (log): bit 0 F0 read, bit 1 roughness read, bit 2 fog
    LeafTest leaf;  // see-through leaves (Dec 8 2026): the pixel shader's cut-out test
    const void* ps_code = nullptr;  // native RT step 2: the pixel shader (its base colour texture)
    std::size_t ps_size = 0u;
    const reshade::api::input_element* elements = nullptr;
    std::uint32_t element_count = 0u;
    for (std::uint32_t i = 0u; i < subobject_count; ++i) {
      const auto& sub = subobjects[i];
      if (sub.data == nullptr || sub.count == 0u) continue;
      if (sub.type == reshade::api::pipeline_subobject_type::input_layout) {
        elements = static_cast<const reshade::api::input_element*>(sub.data);
        element_count = sub.count;
      } else if (sub.type == reshade::api::pipeline_subobject_type::blend_state) {
        const auto& blend = static_cast<const reshade::api::blend_desc*>(sub.data)[0];
        if (blend.blend_enable[0]) state |= kStateBlend;
        blend_src = blend.blend_enable[0] ? static_cast<int>(blend.source_color_blend_factor[0]) : -1;
        // RT glass (Dec 8 2026; the author: police car light flares showed as glass): additive draws (destination factor
        // ONE: flares, glows, light shafts) only add light and never hide what is behind them: not glass.
        const bool additive = blend.dest_color_blend_factor[0] == reshade::api::blend_factor::one;
        if (GlassPossible() && blend.blend_enable[0] && !additive) {
          if (blend.source_color_blend_factor[0] == reshade::api::blend_factor::one) state |= kStateBlendOne;
          if (blend.source_color_blend_factor[0] == reshade::api::blend_factor::source_alpha) state |= kStateBlendAlpha;
        }
        if (GlassPossible() && blend.blend_enable[0] && additive) blend_src = -2;
      } else if (sub.type == reshade::api::pipeline_subobject_type::depth_stencil_state) {
        const auto& depth = static_cast<const reshade::api::depth_stencil_desc*>(sub.data)[0];
        state |= kStateKnown;
        if (!depth.depth_enable || !depth.depth_write_mask) state |= kStateNoDepthWrite;
        if (depth.depth_enable && depth.depth_func == reshade::api::compare_op::equal) state |= kStateDepthEqual;
      } else if (sub.type == reshade::api::pipeline_subobject_type::pixel_shader) {
        const auto& ps = static_cast<const reshade::api::shader_desc*>(sub.data)[0];
        ps_code = ps.code;
        ps_size = ps.code_size;
        // RT glass (Dec 8 2026): a forward shader with the game's cubemap array (its SPIR-V keeps the block's name).
        if (GlassPossible() && ps.code != nullptr && ps.code_size >= 20u
            && std::string_view(static_cast<const char*>(ps.code), ps.code_size).find("S_IBL_ARRAY")
                   != std::string_view::npos) {
          state |= kStateIbl;
          glass_refract = SpirvColourOutputIsInteger(ps.code, ps.code_size);
          const GlassShaderInfo glass_shader = ParseGlassShader(ps.code, ps.code_size);
          glass_bits = GlassMaterialIndex(glass_shader) | (glass_shader.fog ? 0x100u : 0u);
          glass_known = (glass_shader.f0_known ? 1u : 0u) | (glass_shader.roughness >= 0.f ? 2u : 0u)
                        | (glass_shader.fog ? 4u : 0u);
        }
        if (SpirvDiscards(ps.code, ps.code_size)) {
          state |= kStateAlphaTest;
          if (LeavesWanted()) leaf = ParseLeafTest(ps.code, ps.code_size);
        }
      }
    }
    for (std::uint32_t i = 0u; i < subobject_count; ++i) {
      const auto& sub = subobjects[i];
      if (sub.type != reshade::api::pipeline_subobject_type::vertex_shader || sub.data == nullptr || sub.count == 0u) {
        continue;
      }
      const auto& desc = static_cast<const reshade::api::shader_desc*>(sub.data)[0];
      PipelineInfo info = ParseVertexShader(desc.code, desc.code_size);
      if (GlassPossible() && SpirvReadsNormalsStream(desc.code, desc.code_size)) info.flags |= kNormalsStream;
      if ((info.flags & kWorld) == 0u) return;  // Dec 7 2026 (precompile work): hash only the pipelines kept
      if (desc.code != nullptr && desc.code_size != 0u) {
        info.vs_hash = renodx::utils::hash::ComputeCRC32(static_cast<const std::uint8_t*>(desc.code), desc.code_size);
      }
      info.state = state;
      info.glass_bits = glass_bits;
      // RT glass log: which see-through pixel shaders without the cubemap array are on screen (by their dump name).
      if (GlassPossible() && (state & kStateIbl) == 0u && SeeThrough(state) && ps_code != nullptr && ps_size != 0u) {
        info.ps_hash = renodx::utils::hash::ComputeCRC32(static_cast<const std::uint8_t*>(ps_code), ps_size);
      }
      if ((state & kStateIbl) != 0u && GlassHasTwin(pipeline.handle)) info.flags |= kGlassInShader;  // Dec 12 2026
      if (glass_refract) {
        info.flags |= kGlassRefract;
        g_glass_pipes_refract.fetch_add(1u, std::memory_order_relaxed);
      }
      if ((state & kStateKnown) == 0u) g_state_unknown.fetch_add(1u, std::memory_order_relaxed);
      if ((state & kStateBlend) != 0u) g_state_blend.fetch_add(1u, std::memory_order_relaxed);
      if ((state & kStateNoDepthWrite) != 0u) g_state_no_depth_write.fetch_add(1u, std::memory_order_relaxed);
      if ((state & kStateDepthEqual) != 0u) g_state_equal.fetch_add(1u, std::memory_order_relaxed);
      if (SeeThrough(state)) g_state_see_through.fetch_add(1u, std::memory_order_relaxed);
      if ((state & kStateAlphaTest) != 0u) g_state_alpha_test.fetch_add(1u, std::memory_order_relaxed);
      if (blend_src == -2 && (state & kStateIbl) != 0u) g_glass_pipes_additive.fetch_add(1u, std::memory_order_relaxed);
      if (GlassCandidateState(state)) {
        // RT glass (log): how the game blends its glass into the layer. The glass change is added as is, which is
        // right for premultiplied light (ONE: the layer holds the shader's light unscaled, the composite 0x20593E9D
        // adds it); with SRC_ALPHA the game's reflection would be scaled by the opacity.
        g_glass_pipes.fetch_add(1u, std::memory_order_relaxed);
        if ((glass_known & 1u) != 0u) g_glass_shaders_f0.fetch_add(1u, std::memory_order_relaxed);
        if ((glass_known & 2u) != 0u) g_glass_shaders_rough.fetch_add(1u, std::memory_order_relaxed);
        if ((glass_known & 4u) != 0u) g_glass_shaders_fog.fetch_add(1u, std::memory_order_relaxed);
        if (blend_src == static_cast<int>(reshade::api::blend_factor::one)) {
          g_glass_pipes_premul.fetch_add(1u, std::memory_order_relaxed);
        } else if (blend_src == static_cast<int>(reshade::api::blend_factor::source_alpha)) {
          g_glass_pipes_alpha.fetch_add(1u, std::memory_order_relaxed);
        }
      }
      if (info.stride == 0u) {
        if (g_unparsed_world.fetch_add(1u, std::memory_order_relaxed) < 3u) {
          Log(std::format("world pipeline 0x{:X}: vertex stride not found in its SPIR-V", pipeline.handle));
        }
        return;
      }
      g_world_pipelines.fetch_add(1u, std::memory_order_relaxed);
      if ((info.flags & kCloth) != 0u) g_cloth_pipelines.fetch_add(1u, std::memory_order_relaxed);
      if ((state & kStateAlphaTest) != 0u && LeavesWanted()) {
        ApplyLeafTest(&info, leaf, desc.code, desc.code_size, elements, element_count);
      }
      if (MaterialsWanted() && ps_code != nullptr && (info.flags & kMatrices) != 0u) {
        ApplyAlbedoTexture(&info, ps_code, ps_size, desc.code, desc.code_size, elements, element_count);
#ifdef DETROIT_TEST_TOOLS
        // RT step 2 (Dec 10 2026): how many live pipelines have a readable roughness texture (log only).
        CountRoughnessTexture(ps_code, ps_size,
                              (info.albedo_bits & kAlbedoValid) != 0u ? (info.albedo_bits & 255u) * 4u : UINT32_MAX);
#endif
      }
      const std::unique_lock lock(g_pipe_mutex);
      g_pipes[pipeline.handle] = info;
      return;
    }
  } catch (...) {
  }
}

void OnDestroyPipeline(reshade::api::device*, reshade::api::pipeline pipeline) {
  if (ReflectionsWanted()) {
    try {
      auto& t = Probe();
      const std::lock_guard lock(t.mutex);
      t.pipeline_layouts.erase(pipeline.handle);
    } catch (...) {
    }
  }
  const std::unique_lock lock(g_pipe_mutex);
  g_pipes.erase(pipeline.handle);
}

void OnResetCommandList(reshade::api::command_list* cmd_list) {
  const std::uint64_t buffer = cmd_list->get_native();
  auto& s = StateFor(buffer);
  FlushThreadCpu(s);
  s.Reset(buffer);
  if (!ReflectionsWanted()) return;
  try {
    s.list = ListFor(buffer);
    s.list->records.clear();
    s.list->secondaries.clear();
    s.list->cubemaps.clear();
    const std::lock_guard lock(g_ssr_cbs_mutex);
    g_ssr_cbs.erase(buffer);
    g_ao_param_cbs.erase(buffer);  // RTAO
  } catch (...) {
  }
}

// The game freed a command buffer (Dec 5 2026 code review): its draw list and slots are dropped. They used to stay
// for the whole session, one per command buffer the game ever made.
void OnDestroyCommandList(reshade::api::command_list* cmd_list) {
  if (cmd_list == nullptr) return;
  try {
    const std::uint64_t buffer = cmd_list->get_native();
    {
      const std::lock_guard lock(g_cb_mutex);
      g_cb_lists.erase(buffer);
    }
    const std::lock_guard lock(g_ssr_cbs_mutex);
    g_ssr_cbs.erase(buffer);
    g_ao_param_cbs.erase(buffer);  // RTAO
  } catch (...) {
  }
}

void OnExecuteSecondary(reshade::api::command_list* cmd_list, reshade::api::command_list* secondary) {
  if (cmd_list == nullptr || secondary == nullptr) return;
  try {
    const std::uint64_t primary = cmd_list->get_native();
    const std::uint64_t depth_key = StateFor(primary).depth_key;
    auto list = ListFor(primary);
    list->secondaries.emplace_back(secondary->get_native(), depth_key);
    g_secondaries_seen.fetch_add(1u, std::memory_order_relaxed);
  } catch (...) {
  }
}

void OnBindPipeline(reshade::api::command_list* cmd_list, reshade::api::pipeline_stage stages,
                    reshade::api::pipeline pipeline) {
  if (static_cast<std::uint32_t>(stages & reshade::api::pipeline_stage::all_graphics) == 0u) return;
  auto& s = StateFor(cmd_list->get_native());
  s.graphics_pipeline = pipeline.handle;  // cubemap probe
  const std::shared_lock lock(g_pipe_mutex);
  const auto found = g_pipes.find(pipeline.handle);
  s.pipe = found != g_pipes.end() ? found->second : PipelineInfo{};
}

// See-through leaves (Dec 8 2026; registered with LeavesWanted): the leaves' UV streams.
void OnBindVertexBuffers(reshade::api::command_list* cmd_list, std::uint32_t first, std::uint32_t count,
                         const reshade::api::resource* buffers, const std::uint64_t* offsets,
                         const std::uint32_t* strides) {
  if (buffers == nullptr) return;
  auto& s = StateFor(cmd_list->get_native());
  for (std::uint32_t i = 0u; i < count; ++i) {
    const std::uint32_t b = first + i;
    if (b >= s.vertex_buffers.size()) break;
    s.vertex_buffers[b] = buffers[i].handle;
    s.vertex_offsets[b] = offsets != nullptr ? offsets[i] : 0u;
    s.vertex_strides[b] = strides != nullptr ? strides[i] : 0u;
  }
}

void OnBindIndexBuffer(reshade::api::command_list* cmd_list, reshade::api::resource buffer, std::uint64_t offset,
                       std::uint32_t index_size) {
  auto& s = StateFor(cmd_list->get_native());
  s.index_buffer = buffer.handle;
  s.index_offset = offset;
  s.index_size = index_size;
}

void OnBeginRenderPass(reshade::api::command_list* cmd_list, std::uint32_t count,
                       const reshade::api::render_pass_render_target_desc* rts,
                       const reshade::api::render_pass_depth_stencil_desc* ds) {
  auto& s = StateFor(cmd_list->get_native());
  s.depth_key = 0u;
  s.mv_pass = false;
  auto* device = cmd_list->get_device();
  if (device == nullptr) return;
  if (ds != nullptr && ds->view.handle != 0u) {
    const auto resource = device->get_resource_from_view(ds->view);
    if (resource.handle != 0u) {
      const auto desc = device->get_resource_desc(resource);
      s.depth_key = (static_cast<std::uint64_t>(desc.texture.width) << 32u) | desc.texture.height;
    }
  }
  // RTAO probe 4 (Dec 2, log only): does this render pass draw into the game's motion vectors?
  if (g_mv_image.load(std::memory_order_relaxed) == 0u || rts == nullptr || count == 0u || !ReflectionsWanted()) return;
  try {
    for (std::uint32_t i = 0u; i < count; ++i) {
      if (rts[i].view.handle == 0u) continue;
      const std::uint64_t image = device->get_resource_from_view(rts[i].view).handle;
      if (image == 0u
          || std::none_of(g_mv_images.begin(), g_mv_images.end(),
                          [image](const std::atomic<std::uint64_t>& known) { return known.load(std::memory_order_relaxed) == image; })) {
        continue;
      }
      if (!s.list) s.list = ListFor(s.command_buffer);
      s.mv_pass = true;
      s.mv_main_depth = s.depth_key != 0u && s.depth_key == g_taa_key.load(std::memory_order_relaxed);
      s.mv_records_at_begin = s.list->records.size();
      s.mv_secondaries_at_begin = s.list->secondaries.size();
      break;
    }
  } catch (...) {
  }
}

void OnEndRenderPass(reshade::api::command_list* cmd_list) {
  auto& s = StateFor(cmd_list->get_native());
  s.depth_key = 0u;
  if (!s.mv_pass) return;
  // RTAO probe 4: the motion-vector pass ended; its world draws (its secondaries' included) and command buffer
  // wait for the submit.
  s.mv_pass = false;
  try {
    MvProbeRecord record;
    record.command_buffer = s.command_buffer;
    record.main_depth = s.mv_main_depth;
    if (s.list) {
      const std::size_t records = s.list->records.size();
      record.world_draws = records > s.mv_records_at_begin ? records - s.mv_records_at_begin : 0u;
      for (std::size_t i = s.mv_secondaries_at_begin; i < s.list->secondaries.size(); ++i) {
        record.world_draws += ListFor(s.list->secondaries[i].first)->records.size();
      }
    }
    const std::lock_guard lock(g_ao_probe_mutex);
    if (g_mv_recorded.size() >= 256u) g_mv_recorded.erase(g_mv_recorded.begin());
    g_mv_recorded.push_back(record);
  } catch (...) {
  }
}

// RtPoc=4: only the main view's draws are kept (the depth target, or in a secondary command
// buffer the viewport, must be the TAA input's size; unknown sizes are kept).
[[nodiscard]] bool OutsideMainView(const ThreadState& s) {
  const std::uint64_t key = s.depth_key != 0u ? s.depth_key : s.viewport_key;
  const std::uint64_t main_view = g_taa_key.load(std::memory_order_relaxed);
  return key != 0u && main_view != 0u && key != main_view;
}

// Off-screen work (Dec 1): counts the draws the capture leaves out because they go to another depth
// target (shadow maps and the like), world draws apart, for the 5-s log line. Counting only.
void NoteOffViewDraw(const ThreadState& s, bool world, std::uint64_t count) {
  if (world) {
    g_offview_world_draws.fetch_add(count, std::memory_order_relaxed);
    g_offview_last_key.store(s.depth_key != 0u ? s.depth_key : s.viewport_key, std::memory_order_relaxed);
  } else {
    g_offview_other_draws.fetch_add(count, std::memory_order_relaxed);
  }
}

// ---- Native RT step 1 probe (Dec 8 2026, test build only, log only) ----------------------------
// Before the sun shadow map's draws join the RT scene: which depth targets they go to, the cameras of those
// passes (S_PASS _mViewProj / _mView / _mInvView, near plane, depth clamp) next to the main camera's and its
// cascade matrices, and how many of their meshes the main view also draws (same position slot + offset, first
// index, index count; with the same object / matrix index). Nothing here changes what is drawn or traced.
namespace shadow_probe {
constexpr std::uint64_t kViewProjOffset = 64u;
constexpr std::uint64_t kInvViewOffset = 192u;
constexpr std::uint64_t kCascadeOffset = 2064u;        // _mCascadeMatrix[eye 0][0..7]
constexpr std::uint64_t kCascadeParamsOffset = 3392u;  // _vfCascadeParams[8] (.x = split)
constexpr std::uint64_t kCascadedUsedOffset = 3568u;
constexpr std::uint64_t kNearPlaneOffset = 4008u;
constexpr std::uint64_t kDepthClampOffset = 4040u;
constexpr std::size_t kMaxPasses = 16u;

struct PassSample {
  std::uint64_t key = 0u;  // depth target w << 32 | h
  std::uint64_t set2 = 0u;
  std::uint32_t dynamic = 0u;
  std::uint32_t draws = 0u;
  std::uint32_t matrix_draws = 0u;  // pipelines that read g_rbMatrices
  bool read = false;
  std::array<float, 16> view_proj = {};
  std::array<float, 16> view = {};
  std::array<float, 16> inv_view = {};
  float near_plane = 0.f;
  std::uint32_t depth_clamp = 0u;
};

struct MeshNote {
  std::uint32_t object = 0u;
  std::uint32_t matrix = 0u;
};

std::mutex g_mutex;
std::vector<PassSample> g_passes;  // per (depth target, S_PASS set, dynamic offset) in this 5-s window
bool g_main_read = false;
std::array<float, 16> g_main_view_proj = {};
std::array<float, 16> g_main_view = {};
std::array<float, 16> g_main_inv_view = {};
std::array<float, 16 * 8> g_main_cascades = {};
std::array<float, 4 * 8> g_main_cascade_params = {};
std::uint32_t g_main_cascaded_used = 0u;
std::unordered_map<std::uint64_t, MeshNote> g_main_meshes;          // this window, main view
std::unordered_map<std::uint64_t, std::uint64_t> g_shadow_meshes;   // mesh -> depth target key
std::uint64_t g_shadow_entries_unread = 0u;
std::uint64_t g_shadow_same_object = 0u;   // shadow draws of a main-view mesh with the same object index
std::uint64_t g_shadow_same_matrix = 0u;   // ... and the same matrix index
std::uint64_t g_shadow_other_object = 0u;  // ... with another object index

[[nodiscard]] bool Wanted() {
  if constexpr (!renodx::games::detroitbecomehuman::kTestLogs) return false;
  // Done Dec 8 (park run); costly (a lock and two maps per draw): only with RtPocShadowProbe=1 now.
  static const bool on = ReadPresetValue("RtPocShadowProbe", 0.f) >= 0.5f;
  return on && ReflectionsWanted();
}

[[nodiscard]] std::uint64_t MeshKey(const Indices& ix, std::uint32_t first_index, std::uint32_t index_count) {
  std::uint64_t h = 1469598103934665603ull;
  for (const std::uint32_t v : {ix.position_slot(), ix.position_offset(), first_index, index_count}) {
    h ^= v;
    h *= 1099511628211ull;
  }
  return h;
}

[[nodiscard]] bool ReadPassBytes(std::uint64_t device, const ThreadState& s, std::uint64_t offset, std::size_t bytes,
                                 void* out) {
  if (s.set2 == 0u || !s.pass_known) return false;
  BufferRange pass;
  {
    auto& d = Descriptors();
    const std::shared_lock lock(d.mutex);
    const auto found = d.pass.find(s.set2);
    if (found == d.pass.end()) return false;
    pass = found->second;
  }
  return embedded::ReadPersistentlyMappedBufferRange(device, pass.buffer, pass.offset + s.pass_dynamic + offset, bytes,
                                                     out);
}

// A draw into another depth target with a world pipeline.
void NoteShadowDraw(std::uint64_t device, ThreadState& s, std::uint32_t count, const Indices* ix,
                    std::uint32_t first_index, std::uint32_t index_count) {
  const std::uint64_t key = s.depth_key != 0u ? s.depth_key : s.viewport_key;
  const std::lock_guard lock(g_mutex);
  PassSample* sample = nullptr;
  for (auto& p : g_passes) {
    if (p.key == key && p.set2 == s.set2 && p.dynamic == s.pass_dynamic) {
      sample = &p;
      break;
    }
  }
  if (sample == nullptr && g_passes.size() < kMaxPasses) {
    g_passes.emplace_back();
    sample = &g_passes.back();
    sample->key = key;
    sample->set2 = s.set2;
    sample->dynamic = s.pass_dynamic;
    sample->read = ReadPassBytes(device, s, kViewProjOffset, 64u, sample->view_proj.data())
                   && ReadPassBytes(device, s, kPassViewOffset, 64u, sample->view.data())
                   && ReadPassBytes(device, s, kInvViewOffset, 64u, sample->inv_view.data())
                   && ReadPassBytes(device, s, kNearPlaneOffset, 4u, &sample->near_plane)
                   && ReadPassBytes(device, s, kDepthClampOffset, 4u, &sample->depth_clamp);
  }
  if (sample != nullptr) {
    sample->draws += count;
    if ((s.pipe.flags & kMatrices) != 0u) sample->matrix_draws += count;
  }
  if (ix == nullptr) {
    ++g_shadow_entries_unread;
    return;
  }
  const std::uint64_t mesh = MeshKey(*ix, first_index, index_count);
  g_shadow_meshes.emplace(mesh, key);
  const auto main = g_main_meshes.find(mesh);
  if (main != g_main_meshes.end()) {
    if (main->second.object == ix->object()) {
      ++g_shadow_same_object;
      if (main->second.matrix == ix->matrix()) ++g_shadow_same_matrix;
    } else {
      ++g_shadow_other_object;
    }
  }
}

// A main-view world draw: its mesh, and once per window the main camera.
void NoteMainDraw(std::uint64_t device, const ThreadState& s, const Indices& ix, std::uint32_t first_index,
                  std::uint32_t index_count) {
  const std::lock_guard lock(g_mutex);
  if (g_main_meshes.size() < 200000u) g_main_meshes[MeshKey(ix, first_index, index_count)] = {ix.object(), ix.matrix()};
  if (!g_main_read && (s.pipe.flags & kMatrices) != 0u) {
    g_main_read = ReadPassBytes(device, s, kViewProjOffset, 64u, g_main_view_proj.data())
                  && ReadPassBytes(device, s, kPassViewOffset, 64u, g_main_view.data())
                  && ReadPassBytes(device, s, kInvViewOffset, 64u, g_main_inv_view.data())
                  && ReadPassBytes(device, s, kCascadeOffset, sizeof(float) * 16u * 8u, g_main_cascades.data())
                  && ReadPassBytes(device, s, kCascadeParamsOffset, sizeof(float) * 4u * 8u, g_main_cascade_params.data())
                  && ReadPassBytes(device, s, kCascadedUsedOffset, 4u, &g_main_cascaded_used);
  }
}

[[nodiscard]] std::string MatrixText(const float* m) {
  // column-major as stored; printed as rows
  return std::format("[{:.4g} {:.4g} {:.4g} {:.4g} | {:.4g} {:.4g} {:.4g} {:.4g} | {:.4g} {:.4g} {:.4g} {:.4g} | "
                     "{:.4g} {:.4g} {:.4g} {:.4g}]",
                     m[0], m[4], m[8], m[12], m[1], m[5], m[9], m[13], m[2], m[6], m[10], m[14], m[3], m[7], m[11],
                     m[15]);
}

void LogWindow() {
  if (!Wanted()) return;
  std::vector<PassSample> passes;
  std::string main_text;
  std::uint64_t shadow_meshes = 0u, shadow_in_main = 0u, unread = 0u, same_object = 0u, same_matrix = 0u,
                other_object = 0u;
  std::size_t main_meshes = 0u;
  {
    const std::lock_guard lock(g_mutex);
    passes.swap(g_passes);
    for (const auto& [mesh, key] : g_shadow_meshes) {
      ++shadow_meshes;
      if (g_main_meshes.count(mesh) != 0u) ++shadow_in_main;
    }
    main_meshes = g_main_meshes.size();
    unread = g_shadow_entries_unread;
    same_object = g_shadow_same_object;
    same_matrix = g_shadow_same_matrix;
    other_object = g_shadow_other_object;
    if (g_main_read) {
      main_text = std::format("viewproj {} view {} invview {} cascaded used {}", MatrixText(g_main_view_proj.data()),
                              MatrixText(g_main_view.data()), MatrixText(g_main_inv_view.data()), g_main_cascaded_used);
      for (int c = 0; c < 8; ++c) {
        main_text += std::format("; cascade {} split {:.4g} {}", c, g_main_cascade_params[c * 4],
                                 MatrixText(g_main_cascades.data() + c * 16));
      }
    } else {
      main_text = "not read";
    }
    g_main_meshes.clear();
    g_shadow_meshes.clear();
    g_main_read = false;
    g_shadow_entries_unread = g_shadow_same_object = g_shadow_same_matrix = g_shadow_other_object = 0u;
  }
  Log(std::format("shadow probe: main view meshes {}, shadow-pass meshes {} (also drawn in the main view {}), shadow "
                  "draws of a main-view mesh with the same object {} (same matrix index {}), with another object {}, "
                  "entries not read {}; passes {}",
                  main_meshes, shadow_meshes, shadow_in_main, same_object, same_matrix, other_object, unread,
                  passes.size()));
  Log("shadow probe: main camera " + main_text);
  for (const auto& p : passes) {
    Log(std::format("shadow probe: pass {}x{} set 0x{:X} +{}: draws {} (with matrices {}), read {}, near {:.4g}, "
                    "depth clamp 0x{:X}, viewproj {} view {} invview {}",
                    static_cast<std::uint32_t>(p.key >> 32u), static_cast<std::uint32_t>(p.key & 0xFFFFFFFFu), p.set2,
                    p.dynamic, p.draws, p.matrix_draws, p.read ? "yes" : "no", p.near_plane, p.depth_clamp,
                    MatrixText(p.view_proj.data()), MatrixText(p.view.data()), MatrixText(p.inv_view.data())));
  }
}
}  // namespace shadow_probe

// Native RT step 1 (Dec 8 2026; the author: reflections should see off-screen objects without relying on memory): is the
// bound S_PASS an orthographic pass with a usable camera? The probe (Dec 8, park) found the sun cascades (1444x7220),
// the static sun map (11468x11468) and two top-down maps (1024x2048, 512x512) orthographic, each with its own world ->
// view _mView / _mInvView; the 287x120 pass (the main camera again) and spot-light maps are perspective.
// Off-screen cameras (Dec 9 2026): perspective passes with a rigid _mInvView are usable too, with Lamp Views on
// (ReflectionLampViews). Their draws' S_MATRICES entries are made with the pass's own camera like the sun passes'
// (Game internals: every depth pass), so the same pass view -> main view transform places them. They get pass scale
// 0: an object the sun passes also draw is taken from the sun pass.
// Read once per set and dynamic offset per command buffer.
[[nodiscard]] bool ShadowPassUsable(std::uint64_t device, ThreadState& s) {
  if (s.set2 == 0u || !s.pass_known) return false;
  if (s.set2 == s.shadow_pass_set2 && s.pass_dynamic == s.shadow_pass_dynamic) {
    return s.shadow_pass_ok && (!s.shadow_pass_perspective || ReflectionLampViews());
  }
  s.shadow_pass_set2 = s.set2;
  s.shadow_pass_dynamic = s.pass_dynamic;
  s.shadow_pass_ok = false;
  s.shadow_pass_perspective = false;
  std::array<float, 16> view_proj = {};
  std::array<float, 16> inv_view = {};
  if (!shadow_probe::ReadPassBytes(device, s, shadow_probe::kViewProjOffset, 64u, view_proj.data())
      || !shadow_probe::ReadPassBytes(device, s, shadow_probe::kInvViewOffset, 64u, inv_view.data())) {
    return false;
  }
  for (int i = 0; i < 16; ++i) {
    if (!std::isfinite(view_proj[i]) || !std::isfinite(inv_view[i])) return false;
  }
  // Orthographic: the projection's last row is (0, 0, 0, 1). Perspective: that row is (a view axis, w), a direction
  // of about unit length (projection row 0, 0, -1, 0 times a rigid view).
  bool perspective = false;
  if (std::abs(view_proj[3]) > 1e-6f || std::abs(view_proj[7]) > 1e-6f || std::abs(view_proj[11]) > 1e-6f
      || std::abs(view_proj[15] - 1.f) > 1e-4f) {
    const float w_axis = std::sqrt(view_proj[3] * view_proj[3] + view_proj[7] * view_proj[7] + view_proj[11] * view_proj[11]);
    if (!(w_axis > 0.5f && w_axis < 2.f)) return false;
    perspective = true;
  }
  // A rotation and a translation.
  for (int c = 0; c < 3; ++c) {
    const float* column = inv_view.data() + c * 4;
    const float length = std::sqrt(column[0] * column[0] + column[1] * column[1] + column[2] * column[2]);
    if (std::abs(length - 1.f) > 0.02f || std::abs(column[3]) > 1e-4f) return false;
  }
  if (std::abs(inv_view[15] - 1.f) > 1e-3f) return false;
  // Dec 10 2026 (release skim, low list): a proper rotation only (determinant > 0). A mirrored camera (planar
  // reflection passes) has unit axes too but flips the scene, so its draws would land mirrored in the RT scene.
  {
    const float* a = inv_view.data();
    const float det = a[0] * (a[5] * a[10] - a[6] * a[9]) - a[4] * (a[1] * a[10] - a[2] * a[9])
                      + a[8] * (a[1] * a[6] - a[2] * a[5]);
    if (!(det > 0.5f)) return false;
  }
  s.shadow_pass_scale =
      perspective ? 0.f : std::sqrt(view_proj[0] * view_proj[0] + view_proj[4] * view_proj[4] + view_proj[8] * view_proj[8]);
  s.shadow_pass_perspective = perspective;
  s.shadow_pass_inv_view = inv_view;
  s.shadow_pass_ok = true;
  if (perspective) g_smap_lamp_passes.fetch_add(1u, std::memory_order_relaxed);
  return !perspective || ReflectionLampViews();
}

void NoteMainSun(std::uint64_t device, const ThreadState& s) {
  // The sun's entry (S_LIGHT_ARRAY1[0], set 2 b56) of the main view's pass set (game shader code research: the sun is
  // light 0; _cSunColor is read by no shader).
  if (s.set2 != 0u) {
    BufferRange light = {};
    {
      auto& d = Descriptors();
      const std::shared_lock lock(d.mutex);
      const auto found = d.light1.find(s.set2);
      if (found != d.light1.end()) light = found->second;
    }
    BufferRange light0 = {};
    {
      auto& d = Descriptors();
      const std::shared_lock lock(d.mutex);
      const auto found = d.light0.find(s.set2);
      if (found != d.light0.end()) light0 = found->second;
    }
    if (light.buffer != 0u) {
      const std::lock_guard lock(g_sun_mutex);
      g_sun_light = light;
      g_lamp_light0 = light0;  // may be empty (then no lamps at hits)
    }
  }
  std::array<float, 16> cascade = {};
  std::array<float, 4> colour = {};
  std::uint32_t used = 0u;
  // The game's exposure (game shader code research: _fLocalSceneExposure = 1 / (1.2 x 2^EV100), S_PASS +3944; the
  // screen colour is pre-exposed by it, a scene zone's EV jumps with no transition).
  float exposure = 0.f;
  if (shadow_probe::ReadPassBytes(device, s, 3944u, 4u, &exposure) && std::isfinite(exposure) && exposure > 1e-8f
      && exposure < 1e4f) {
    const std::lock_guard lock(g_sun_mutex);
    if (g_exposure > 0.f && std::abs(exposure / g_exposure - 1.f) > 0.05f) {
      g_exposure_jumps.fetch_add(1u, std::memory_order_relaxed);
    }
    g_exposure = exposure;
  }
  float gi_intensity = 0.f;  // _fGIIntensity (S_PASS +3908): the game's GI x this in its materials
  if (shadow_probe::ReadPassBytes(device, s, 3908u, 4u, &gi_intensity) && std::isfinite(gi_intensity)
      && gi_intensity >= 0.f && gi_intensity < 1e6f) {
    const std::lock_guard lock(g_sun_mutex);
    g_game_gi_intensity = gi_intensity;
  }
  // RT glass (Dec 8 2026): _fIBLIntensity (S_PASS +3904), the game's weight on its cubemaps and SSR (and on glass).
  float ibl_intensity = 0.f;
  if (shadow_probe::ReadPassBytes(device, s, 3904u, 4u, &ibl_intensity) && std::isfinite(ibl_intensity)
      && ibl_intensity >= 0.f && ibl_intensity < 1e6f) {
    const std::lock_guard lock(g_sun_mutex);
    g_ibl_intensity = ibl_intensity;
  }
  // RT glass fog (Dec 8 2026, second pass): _vFogSetup (+1936) and _vFogSubCrop (+1792).
  if (ReflectionGlassEnabled()) {
    std::array<float, 4> fog_setup = {}, fog_crop = {};
    const bool read = shadow_probe::ReadPassBytes(device, s, 1936u, 16u, fog_setup.data())
                      && shadow_probe::ReadPassBytes(device, s, 1792u, 16u, fog_crop.data());
    bool finite = read;
    for (const float v : fog_setup) finite = finite && std::isfinite(v);
    for (const float v : fog_crop) finite = finite && std::isfinite(v);
    const std::lock_guard lock(g_sun_mutex);
    g_fog_read = finite && fog_setup[0] > 0.f && fog_crop[0] > 0.f && fog_crop[1] > 0.f;
    if (finite) {
      g_fog_setup = fog_setup;
      g_fog_sub_crop = fog_crop;
    }
  }
  if (!shadow_probe::ReadPassBytes(device, s, shadow_probe::kCascadeOffset, 64u, cascade.data())
      || !shadow_probe::ReadPassBytes(device, s, 1952u, 16u, colour.data())
      || !shadow_probe::ReadPassBytes(device, s, shadow_probe::kCascadedUsedOffset, 4u, &used)) {
    return;
  }
  // Dec 11 2026 (sunsoft): the game's shadow filter width per cascade (see g_sun_soft_row).
  {
    std::array<float, 64> matrices = {};
    std::array<float, 4> texel = {};
    std::array<float, 16> params = {};
    if (shadow_probe::ReadPassBytes(device, s, shadow_probe::kCascadeOffset, sizeof(float) * 64u, matrices.data())
        && shadow_probe::ReadPassBytes(device, s, 3232u, 16u, texel.data())
        && shadow_probe::ReadPassBytes(device, s, 3392u, 64u, params.data())) {
      std::array<float, 8> metres = {};
      bool ok = std::isfinite(texel[0]) && texel[0] > 0.f && texel[0] < 1.f;
      for (std::size_t c = 0u; ok && c < 4u; ++c) {
        const float* m = matrices.data() + c * 16u;
        const float uv_per_metre = std::sqrt(m[0] * m[0] + m[4] * m[4] + m[8] * m[8]);  // row 0 (column-major)
        const float blur = params[c * 4u + 1u];
        const float split = c + 1u < 4u ? params[(c + 1u) * 4u] : 0.f;
        ok = std::isfinite(uv_per_metre) && uv_per_metre > 1e-6f && std::isfinite(blur) && blur >= 0.f && blur < 64.f;
        if (!ok) break;
        metres[4u + c] = std::min(blur * texel[0] / uv_per_metre, 2.f);
        metres[c] = std::isfinite(split) ? std::clamp(split, 0.f, 60000.f) : 0.f;
      }
      // The split of cascade 4 (params[4].x) for the last range.
      if (ok) {
        std::array<float, 4> p4 = {};
        if (shadow_probe::ReadPassBytes(device, s, 3392u + 64u, 16u, p4.data()) && std::isfinite(p4[0])) {
          metres[3] = std::clamp(p4[0], 0.f, 60000.f);
        }
        const std::lock_guard lock(g_sun_mutex);
        g_sun_soft_metres = metres;
        g_sun_soft_row = {HalfBits(metres[0]) | (HalfBits(metres[1]) << 16u), HalfBits(metres[2]) | (HalfBits(metres[3]) << 16u),
                          HalfBits(metres[4]) | (HalfBits(metres[5]) << 16u), HalfBits(metres[6]) | (HalfBits(metres[7]) << 16u)};
      }
    }
  }
  // Row 2 of the column-major matrix: elements 2, 6, 10.
  std::array<float, 4> dir = {cascade[2], cascade[6], cascade[10], 0.f};
  const float length = std::sqrt(dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]);
  if (!std::isfinite(length) || length < 1e-8f) return;
  for (int i = 0; i < 3; ++i) dir[i] /= length;
  dir[3] = used != 0u ? 1.f : 0.f;
  for (float& c : colour) {
    if (!std::isfinite(c)) c = 0.f;
  }
  const std::lock_guard lock(g_sun_mutex);
  g_sun_dir = dir;
  g_sun_colour = colour;
}

// Off-screen camera refresh (Dec 9 2026, test builds): per depth target size and kind (orthographic / perspective),
// in how many frames of the 5 s it drew, and how many draws. Cached maps (drawn now and then) lose their objects
// between refreshes (the fill keeps only this frame's draws, plus the 12-fill hold).
struct PassFrames {
  std::uint64_t last_frame = 0u;
  std::uint64_t frames = 0u;
  std::uint64_t draws = 0u;
};
std::mutex g_pass_frames_mutex;
std::map<std::pair<std::uint64_t, bool>, PassFrames> g_pass_frames;

void NotePassFrame(const ThreadState& s) {
  const std::uint64_t key = s.depth_key != 0u ? s.depth_key : s.viewport_key;
  const std::uint64_t frame = g_probe_frame.load(std::memory_order_relaxed);
  const std::lock_guard lock(g_pass_frames_mutex);
  auto& p = g_pass_frames[{key, s.shadow_pass_perspective}];
  ++p.draws;
  if (p.last_frame != frame) {
    p.last_frame = frame;
    ++p.frames;
  }
}

[[nodiscard]] std::string PassFramesText() {
  const std::lock_guard lock(g_pass_frames_mutex);
  std::string text;
  for (const auto& [k, p] : g_pass_frames) {
    text += std::format("{}{}x{} {}: {} frames, {} draws", text.empty() ? "" : "; ",
                        static_cast<std::uint32_t>(k.first >> 32u), static_cast<std::uint32_t>(k.first & 0xFFFFFFFFu),
                        k.second ? "persp" : "ortho", p.frames, p.draws);
  }
  g_pass_frames.clear();
  return text.empty() ? "none" : text;
}

// Records one shadow-map draw (a world pipeline with object matrices into another depth target).
void RecordShadowDraw(std::uint64_t device, ThreadState& s, std::uint32_t entry, std::uint32_t index_count,
                      std::uint32_t first_index, std::int32_t vertex_offset, bool indirect) {
  if ((s.pipe.flags & kMatrices) == 0u) return;
  if (!ShadowPassUsable(device, s)) {
    g_smap_pass_unusable.fetch_add(1u, std::memory_order_relaxed);
    return;
  }
  if constexpr (renodx::games::detroitbecomehuman::kTestLogs) NotePassFrame(s);
  Indices ix;
  EntryLocation where;
  if (!ReadEntry(device, s, entry, &ix, &where)) return;
  s.recording_shadow = true;
  AddRecord(device, s, ix, where, index_count, first_index, vertex_offset, indirect);
  s.recording_shadow = false;
  g_smap_recorded.fetch_add(1u, std::memory_order_relaxed);
  if (s.shadow_pass_perspective) g_smap_lamp_recorded.fetch_add(1u, std::memory_order_relaxed);
}

[[nodiscard]] bool ShadowMapRecording() {
  return g_recording.load(std::memory_order_relaxed) && ReflectionShadowMapEnabled();
}

bool OnDrawIndexed(reshade::api::command_list* cmd_list, std::uint32_t index_count, std::uint32_t,
                   std::uint32_t first_index, std::int32_t vertex_offset, std::uint32_t first_instance) {
  GlassTwinBeforeDraw(cmd_list->get_native());  // in-shader glass (Dec 12 2026)
  auto& s = StateFor(cmd_list->get_native());
  if ((s.pipe.flags & kWorld) == 0u) {
    if (ReflectionsWanted() && OutsideMainView(s)) NoteOffViewDraw(s, false, 1u);
    return false;
  }
  const bool reflections = ReflectionsWanted();
  if (reflections) {
    if (OutsideMainView(s)) {
      NoteOffViewDraw(s, true, 1u);
      if (shadow_probe::Wanted() && g_recording.load(std::memory_order_relaxed)) {
        try {
          const std::uint64_t device = DeviceOf(cmd_list);
          Indices ix;
          EntryLocation where;
          const bool read = ReadEntry(device, s, first_instance, &ix, &where);
          shadow_probe::NoteShadowDraw(device, s, 1u, read ? &ix : nullptr, first_index, index_count);
        } catch (...) {
        }
      }
      if (ShadowMapRecording()) {
        const std::int64_t start = NowUs();
        const std::uint64_t c0 = __rdtsc();
        try {
          RecordShadowDraw(DeviceOf(cmd_list), s, first_instance, index_count, first_index, vertex_offset, false);
        } catch (...) {
          s.recording_shadow = false;
        }
        s.draw_cycles[2] += __rdtsc() - c0;
        s.cpu_us += static_cast<std::uint64_t>(NowUs() - start);
      }
      return false;
    }
  } else {
    g_world_draws_this_frame.fetch_add(1u, std::memory_order_relaxed);
  }
  if (!g_recording.load(std::memory_order_relaxed)) return false;
  const std::int64_t start = NowUs();
  try {
    if (!reflections) g_counters.direct.fetch_add(1u, std::memory_order_relaxed);
    Indices ix;
    EntryLocation where;
    const std::uint64_t device = DeviceOf(cmd_list);
    const std::uint64_t c0 = __rdtsc();
    const bool entry_read = ReadEntry(device, s, first_instance, &ix, &where);
    const std::uint64_t c1 = __rdtsc();
    s.draw_cycles[0] += c1 - c0;
    ++s.draw_cycles[3];
    if (entry_read) {
      AddRecord(device, s, ix, where, index_count, first_index, vertex_offset, false);
      s.draw_cycles[1] += __rdtsc() - c1;
      if (reflections && shadow_probe::Wanted()) shadow_probe::NoteMainDraw(device, s, ix, first_index, index_count);
    }
  } catch (...) {
  }
  s.cpu_us += static_cast<std::uint64_t>(NowUs() - start);
  return false;
}

bool OnDrawOrDispatchIndirect(reshade::api::command_list* cmd_list, reshade::api::indirect_command type,
                              reshade::api::resource buffer, std::uint64_t offset, std::uint32_t draw_count,
                              std::uint32_t stride) {
  if (type != reshade::api::indirect_command::dispatch) GlassTwinBeforeDraw(cmd_list->get_native());  // Dec 12 2026
  if (type != reshade::api::indirect_command::draw_indexed) return false;
  auto& s = StateFor(cmd_list->get_native());
  if ((s.pipe.flags & kWorld) == 0u) {
    if (ReflectionsWanted() && OutsideMainView(s)) NoteOffViewDraw(s, false, draw_count);
    return false;
  }
  const bool reflections = ReflectionsWanted();
  if (reflections) {
    if (OutsideMainView(s)) {
      NoteOffViewDraw(s, true, draw_count);
      if (shadow_probe::Wanted() && g_recording.load(std::memory_order_relaxed) && draw_count != 0u
          && draw_count <= 1024u) {
        try {
          const std::uint32_t step =
              stride != 0u ? stride : static_cast<std::uint32_t>(sizeof(VkDrawIndexedIndirectCommand));
          const std::uint64_t bytes =
              static_cast<std::uint64_t>(draw_count - 1u) * step + sizeof(VkDrawIndexedIndirectCommand);
          thread_local std::vector<std::uint8_t> probe_args;
          probe_args.resize(static_cast<std::size_t>(bytes));
          const std::uint64_t device = DeviceOf(cmd_list);
          if (!embedded::ReadPersistentlyMappedBufferRange(device, buffer.handle, offset, bytes, probe_args.data())) {
            shadow_probe::NoteShadowDraw(device, s, draw_count, nullptr, 0u, 0u);
          } else {
            for (std::uint32_t k = 0u; k < draw_count; ++k) {
              VkDrawIndexedIndirectCommand command = {};
              std::memcpy(&command, probe_args.data() + static_cast<std::size_t>(k) * step, sizeof(command));
              if (command.indexCount == 0u || command.instanceCount == 0u) continue;
              Indices ix;
              EntryLocation where;
              const bool read = ReadEntry(device, s, command.firstInstance + k, &ix, &where);
              shadow_probe::NoteShadowDraw(device, s, 1u, read ? &ix : nullptr, command.firstIndex, command.indexCount);
            }
          }
        } catch (...) {
        }
      }
      if (ShadowMapRecording() && draw_count != 0u && draw_count <= 1024u) {
        const std::int64_t start = NowUs();
        try {
          const std::uint32_t step =
              stride != 0u ? stride : static_cast<std::uint32_t>(sizeof(VkDrawIndexedIndirectCommand));
          const std::uint64_t bytes =
              static_cast<std::uint64_t>(draw_count - 1u) * step + sizeof(VkDrawIndexedIndirectCommand);
          thread_local std::vector<std::uint8_t> smap_args;
          smap_args.resize(static_cast<std::size_t>(bytes));
          const std::uint64_t device = DeviceOf(cmd_list);
          if (embedded::ReadPersistentlyMappedBufferRange(device, buffer.handle, offset, bytes, smap_args.data())) {
            for (std::uint32_t k = 0u; k < draw_count; ++k) {
              VkDrawIndexedIndirectCommand command = {};
              std::memcpy(&command, smap_args.data() + static_cast<std::size_t>(k) * step, sizeof(command));
              if (command.indexCount == 0u || command.instanceCount == 0u) continue;
              RecordShadowDraw(device, s, command.firstInstance + k, command.indexCount, command.firstIndex,
                               command.vertexOffset, true);
            }
          }
        } catch (...) {
          s.recording_shadow = false;
        }
        s.cpu_us += static_cast<std::uint64_t>(NowUs() - start);
      }
      return false;
    }
  } else {
    g_world_draws_this_frame.fetch_add(draw_count, std::memory_order_relaxed);
  }
  if (!g_recording.load(std::memory_order_relaxed)) return false;
  const std::int64_t start = NowUs();
  try {
    if (!reflections) {
      g_counters.indirect_calls.fetch_add(1u, std::memory_order_relaxed);
      g_counters.indirect_meshes.fetch_add(draw_count, std::memory_order_relaxed);
    }
    if (draw_count != 0u && draw_count <= 1024u) {
      const std::uint32_t step = stride != 0u ? stride : static_cast<std::uint32_t>(sizeof(VkDrawIndexedIndirectCommand));
      const std::uint64_t bytes = static_cast<std::uint64_t>(draw_count - 1u) * step + sizeof(VkDrawIndexedIndirectCommand);
      thread_local std::vector<std::uint8_t> args;
      args.resize(static_cast<std::size_t>(bytes));
      embedded::MappedBufferReadDiagnostics diagnostics = {};
      const std::uint64_t device = DeviceOf(cmd_list);
      if (!embedded::ReadPersistentlyMappedBufferRange(device, buffer.handle, offset, bytes, args.data(), &diagnostics)) {
        RT_POC_FAIL(kArgsRead, std::format("args buffer 0x{:X} +{}: {}", buffer.handle, offset,
                                           embedded::MappedBufferReadDetailName(diagnostics.detail)));
      } else {
        for (std::uint32_t k = 0u; k < draw_count; ++k) {
          VkDrawIndexedIndirectCommand command = {};
          std::memcpy(&command, args.data() + static_cast<std::size_t>(k) * step, sizeof(command));
          if (command.indexCount == 0u || command.instanceCount == 0u) continue;
          Indices ix;
          EntryLocation where;
          if (ReadEntry(device, s, command.firstInstance + k, &ix, &where)) {
            AddRecord(device, s, ix, where, command.indexCount, command.firstIndex, command.vertexOffset, true);
            if (reflections && shadow_probe::Wanted()) {
              shadow_probe::NoteMainDraw(device, s, ix, command.firstIndex, command.indexCount);
            }
          }
        }
      }
    }
  } catch (...) {
  }
  s.cpu_us += static_cast<std::uint64_t>(NowUs() - start);
  return false;
}

void OnBindViewports(reshade::api::command_list* cmd_list, std::uint32_t first, std::uint32_t count,
                     const reshade::api::viewport* viewports) {
  if (first != 0u || count == 0u || viewports == nullptr) return;
  auto& s = StateFor(cmd_list->get_native());
  const auto width = static_cast<std::uint32_t>(std::abs(viewports[0].width) + 0.5f);
  const auto height = static_cast<std::uint32_t>(std::abs(viewports[0].height) + 0.5f);
  s.viewport_key = (static_cast<std::uint64_t>(width) << 32u) | height;
}

void OnPresent(reshade::api::command_queue* queue, reshade::api::swapchain*, const reshade::api::rect*,
               const reshade::api::rect*, std::uint32_t, const reshade::api::rect*) {
  if (ReflectionsWanted()) {
    try {
      // The test keys F8, F6 and F10 only work with "Test Label and Keys" Shown (RtPocLabel; Hidden by
      // default since Dec 3, when the RT build started shipping to players).
      const bool test_keys = ReflectionLabel();
      static bool f8_was_down = false;
      const bool f8_down = test_keys && (GetAsyncKeyState(VK_F8) & 0x8000) != 0;
      if (f8_down && !f8_was_down) {
        DWORD process = 0u;
        const HWND foreground = GetForegroundWindow();
        if (foreground != nullptr) GetWindowThreadProcessId(foreground, &process);
        if (process == GetCurrentProcessId()) {
          const int next = (ReflectionViewMode() + 1) % 3;  // split -> ray traced -> screen-space -> split
          SetReflectionViewMode(next);
          constexpr std::array<const char*, 3> kNames = {"screen-space everywhere (ray tracing off)",
                                                         "split (right half ray traced)", "ray traced everywhere"};
          Log(std::format("reflections view (F8): {}", kNames[static_cast<std::size_t>(next)]));
        }
      }
      f8_was_down = f8_down;
      // F6 probe: which instances rays may hit (static are 0x01, moving 0x02). Not F9: DGI's
      // Compare-shot key defaults to F9.
      static bool f9_was_down = false;
      const bool f9_down = test_keys && (GetAsyncKeyState(VK_F6) & 0x8000) != 0;
      if (f9_down && !f9_was_down) {
        DWORD process = 0u;
        const HWND foreground = GetForegroundWindow();
        if (foreground != nullptr) GetWindowThreadProcessId(foreground, &process);
        if (process == GetCurrentProcessId()) {
          const std::uint32_t current = g_ray_mask.load(std::memory_order_relaxed);
          const std::uint32_t next = current == 0xFFu ? 0x01u : (current == 0x01u ? 0x02u : (current == 0x02u ? 0x00u : 0xFFu));
          g_ray_mask.store(next, std::memory_order_relaxed);
          Log(std::format("reflections probe (F6): rays hit {}",
                          next == 0xFFu ? "everything" : (next == 0x01u ? "static meshes only"
                                                          : (next == 0x02u ? "moving meshes only" : "nothing"))));
        }
      }
      f9_was_down = f9_down;
      // F10 test key: the next test step (rt_poc.hpp ReflectionTestStep).
      static bool f10_was_down = false;
      const bool f10_down = test_keys && (GetAsyncKeyState(VK_F10) & 0x8000) != 0;
      if (f10_down && !f10_was_down) {
        DWORD process = 0u;
        const HWND foreground = GetForegroundWindow();
        if (foreground != nullptr) GetWindowThreadProcessId(foreground, &process);
        if (process == GetCurrentProcessId()) {
          const int next = (g_test_step.load(std::memory_order_relaxed) + 1) % kReflectionTestSteps;
          g_test_step.store(next, std::memory_order_relaxed);
          Log(std::format("reflections test (F10): step {} of {}: {}", next + 1, kReflectionTestSteps,
                          ReflectionTestStepText(next)));
        }
      }
      f10_was_down = f10_down;
      g_world_draws_this_frame.store(0u, std::memory_order_relaxed);
      const std::lock_guard lock(g_scene_mutex);
      ++g_scene.stats.frames;
      // A frame that filled nothing leaves nothing for the next fill.
      if (!g_filled_since_present) {
        g_pool.clear();
        g_pool_seq.clear();
      }
      g_filled_since_present = false;
      ++g_frame_serial;
      g_probe_frame.store(g_frame_serial, std::memory_order_relaxed);
      try {
        if (CubeProbeLogging()) ProbeOnPresentLocked();  // cubemap probe (log only)
      } catch (...) {
      }
      try {
        AoProbeOnPresentLocked();  // RTAO probe (log only)
      } catch (...) {
      }
      LogAoStats();  // RTAO
#ifdef DETROIT_TEST_TOOLS
      LogAoRayProbeLocked();  // RTAO ray probe (dgi-refl-test.txt aoprobe=x,y)
#endif
      LogShadowStats();  // RT sun shadows
      LogDiagOverview();  // test builds: support pass, RT GI history, state changes
      LogSceneStats();
    } catch (...) {
    }
    return;
  }
  try {
    const std::uint64_t world = g_world_draws_this_frame.exchange(0u, std::memory_order_relaxed);
    const std::uint64_t now = NowMs();
    const VkDevice device = g_device.load(std::memory_order_acquire);
    const std::lock_guard lock(g_capture_mutex);
    switch (g_stage) {
      case Stage::kRecording: {
        g_recording.store(false, std::memory_order_relaxed);
        std::vector<DrawRecord> records;
        {
          const std::lock_guard frame_lock(g_frame_mutex);
          records.swap(g_current);
        }
        LogRecordSummary(records.size(), static_cast<double>(g_counters.cpu_us.load()) / 1000.0);
        g_stage = Stage::kIdle;
        if (!DeviceFeaturesWanted() || !g_ray_tracing_ready.load() || device == VK_NULL_HANDLE) break;
        if (!g_depth_done) {
          Log(std::format("capture {}: no TAA prepare this frame (DLSS/FSR off?); nothing built", g_capture_count));
          break;
        }
        if (!RunCapture(device, reinterpret_cast<VkQueue>(queue->get_native()), std::move(records))) {
          // A loading frame: try again in 3 s without using up a capture.
          --g_capture_count;
          g_last_capture_ms = now - kCaptureIntervalMs + 3000u;
        }
        break;
      }
      case Stage::kPending:
        if (device != VK_NULL_HANDLE) PollCapture(device);
        break;
      case Stage::kIdle:
        if (world < 100u) break;
        if (g_first_gameplay_ms == 0u) g_first_gameplay_ms = now;
        if (g_capture_count >= kMaxCaptures || now - g_first_gameplay_ms < kFirstCaptureMs
            || (g_last_capture_ms != 0u && now - g_last_capture_ms < kCaptureIntervalMs)) {
          break;
        }
        ++g_capture_count;
        g_last_capture_ms = now;
        g_depth_done = false;
        g_counters.Reset();
        {
          const std::lock_guard frame_lock(g_frame_mutex);
          g_current.clear();
        }
        g_stage = Stage::kRecording;
        g_recording.store(true, std::memory_order_relaxed);
        break;
    }
  } catch (...) {
  }
}
