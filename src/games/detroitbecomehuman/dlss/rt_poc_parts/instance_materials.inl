// Each instance's base colour and positions, destroyed buffers' meshes, the one-frame pop finder, the AO ray probe.
// Part of rt_poc.cpp: included at its original place inside it (rebuild Phase 2, Dec 11 2026: the code
// was moved unchanged, in the same order; not a standalone header).

// ---- Native RT step 2 (Dec 8 2026): each instance's base colour texture and positions ------------------------------
// Where a mesh's base colour comes from (its last main-view draw with one); shadow-map instances of the mesh use it.
struct MaterialSource {
  std::uint32_t albedo_bits = 0u;  // PipelineInfo::albedo_bits (0: none)
  std::uint64_t uv_buffer = 0u;
  std::uint64_t uv_offset_bytes = 0u;
  std::uint32_t uv_stride = 0u;
  std::uint32_t material = 0u;
  std::array<float, 2> uv_scale = {1.f, 1.f};  // Dec 10 2026: the UV's tiling (the instance's material row)
  std::array<std::uint32_t, 8> brdf_row = {};  // Dec 10 2026 (RtPocBrdf): roughness / metal (the instance's BRDF row)
};
std::atomic<std::uint64_t> g_mat_entries{0u};        // instances with a base colour entry (summed per fill)
std::atomic<std::uint64_t> g_mat_from_mesh{0u};      // ... of them shadow-map instances using their mesh's
std::atomic<std::uint64_t> g_mat_brdf{0u};           // Dec 10 2026: ... with a BRDF row (RtPocBrdf; summed per fill)
std::atomic<std::uint64_t> g_mat_scaled{0u};         // Dec 10 2026: ... of them with a UV tiling scale (summed per fill)
std::atomic<std::uint64_t> g_mat_no_source{0u};      // instances without one (no texture found / never on screen)
std::atomic<std::uint64_t> g_mat_unusable{0u};       // a source that failed the checks (buffer gone, bounds, UV clash)
std::atomic<std::uint64_t> g_mat_fills{0u};
std::atomic<std::uint64_t> g_mat_not_resident{0u};
std::atomic<std::uint64_t> g_mat_no_object{0u};  // RT review 6: material entries without an object number (per fill)
std::atomic<std::uint64_t> g_gi_fills{0u};            // fills with the game's GI header written (log)
std::atomic<std::uint64_t> g_gi_hits{0u};             // material hits lit by the game's GI (frame word 335; log)
std::atomic<std::uint64_t> g_lamp_rows_on{0u};   // lamps at hits (Dec 10 2026): fills with both light arrays by address
std::atomic<std::uint64_t> g_lamp_rows_off{0u};  // fills where RtPocLampHits is on but array 0 was missing / elsewhere
std::atomic<std::uint64_t> g_lamp_rows_unknown{0u};  // ... of them: array 0 never seen for the main view's set
std::atomic<std::uint64_t> g_lamp_seen{0u};          // (lo 32 bits of) array 0 / array 1 buffers + offsets, once (log)
std::string g_lamp_detail;                            // g_sun_mutex
// RtPocLampHits (ini, read once), or a test build's live "lamphits=0|1" (-1 = the ini's value).
std::atomic<int> g_lamp_hits_live{-1};
std::atomic<float> g_lamp_gain_live{1.f};  // test builds' "lampgain=" (1 = the game's own lamp strength)
// Test builds' "matpart=" (Dec 10 2026, flicker hunt): 1 grey instead of the texture, 2 no sun at hits, 3 materials in
// full (no blend with the colour memory); 0 = normal.
std::atomic<int> g_mat_part_live{0};
// Test builds' "probebox=" (Dec 10 2026): the flicker probe's box, x | y << 16 (a: top left, b: bottom right; 0 = all).
std::atomic<std::uint32_t> g_probe_box_a{0u};
std::atomic<std::uint32_t> g_probe_box_b{0u};
// Test builds' "screenmip=" (Dec 10 2026): the lowest mip the RT trace reads the screen's colour at (0 = as before).
// Test builds' "sunmask=0" (Dec 10 2026): the sun ray at material hits without the shadow-map objects, as before.
std::atomic<bool> g_sun_mask_old_live{false};
// Test builds' "matlum=0" (Dec 10 2026): material hits keep their own brightness (row 266 y = 1), as before.
// Dec 12 2026 (band-aid item 24): ON by default now (material hits keep their own brightness): the memory-brightness
// rule fought a "materials flicker" the Dec 11 A/B measured as not there, and the swinging fitted sun scale (item 26,
// replaced by the game's own sun term) was the likely cause of wrong material brightness. Test builds' "matlum=1" = the rule.
std::atomic<bool> g_mat_lum_off_live{true};
// Test builds' "hitibl=" (Dec 11 2026, rebuild Phase 3): the game's cubemaps as material hits' shiny ambient (row
// 266 z: 0 off = as before, 1 on, 2 the cubemap light alone; needs the aimed-cubemap shader, RtPocAim).
std::atomic<int> g_hit_ibl_live{-1};  // -1: the ini's RtPocHitIbl (0 off, default)
std::array<std::atomic<std::uint64_t>, 3> g_hit_ibl_counts{};
std::array<std::atomic<std::uint64_t>, 8> g_mat_oob_src{};
std::atomic<std::uint64_t> g_own_tex_hits{0u};
// DGI's own texture array (item 23, Dec 12 2026), trace words 714-717: this frame's materials stored as DGI slots,
// remembered materials read through it, remembered materials dropped (texture gone or never stored), no DGI slot.
std::array<std::atomic<std::uint64_t>, 4> g_mirror_counts = {};
std::array<std::atomic<std::uint64_t>, 9> g_mirror_drop_why = {};  // Dec 13 2026: words 718-726
std::atomic<std::uint64_t> g_mat_primed{0u};  // Dec 13 2026: word 727, fresh instances primed (matprime)
std::array<std::atomic<std::uint64_t>, 3> g_broken_values = {};  // Dec 13 2026: words 728-730, NaN / Inf written
std::atomic<std::uint64_t> g_ray_cone_hits{0u};                 // Dec 13 2026: word 731, hits with the full cone's level
std::atomic<std::uint64_t> g_mem_learned{0u};  // Dec 11 2026: memlearn samples (word 436)  // Dec 11 2026 (S2): hits that took the cached texture number (word 427)  // Dec 11 2026: material reads out of bounds by source (words 428-435)
const char* MatSourceName(std::uint32_t source) {
  switch (source) {
    case 1u: return "its own draw's";
    case 2u: return "its mesh's, confirmed this frame";
    case 3u: return "its mesh's, same set";
    case 4u: return "its mesh's, trusted";
    case 5u: return "an earlier draw's in this set (alt)";
    default: return "?";
  }
}  // words 424-426: hits asking, covered, coverage x 255
std::atomic<float> g_screen_mip_live{1.5f};  // 1.5 default since Dec 10 2026 (flicker probe)
float ReadPresetValue(const char* key, float fallback);  // below
// RT step 2b (Dec 10 2026): hits shaded with the game's BRDF from their roughness / metal (RtPocBrdf, Off), or a test
// build's live "brdf=0|1"; "brdfview=1|2" shows the roughness / metal read as grey (0 = shaded).
std::atomic<int> g_brdf_live{-1};
std::atomic<int> g_brdf_view_live{0};
bool BrdfWanted() {
  static const bool ini = ReadPresetValue("RtPocBrdf", 0.f) >= 0.5f;
  const int live = g_brdf_live.load(std::memory_order_relaxed);
  return live >= 0 ? live != 0 : (ini || g_shine_live.load(std::memory_order_relaxed) != 0);
}
// Dec 11 2026 (rebuild Phase 3): ini RtPocHitIbl (0 off, 1 on) and RtPocSunSoft (0 off, 1 on), both Off by default;
// test builds' "hitibl" / "sunsoft" words override them while given.
std::uint32_t HitIblMode() {
  static const int ini = ReadPresetValue("RtPocHitIbl", 0.f) >= 0.5f ? 1 : 0;
  const int live = g_hit_ibl_live.load(std::memory_order_relaxed);
  return static_cast<std::uint32_t>(live >= 0 ? live : ((ini != 0 || g_shine_live.load(std::memory_order_relaxed) != 0) ? 1 : 0));
}
bool SunSoftWanted() {
  static const bool ini = ReadPresetValue("RtPocSunSoft", 0.f) >= 0.5f;
  const int live = g_sun_soft_live.load(std::memory_order_relaxed);
  return live >= 0 ? live != 0 : ini;
}
bool LampHitsWanted() {
  static const bool ini = ReadPresetValue("RtPocLampHits", 0.f) >= 0.5f;
  const int live = g_lamp_hits_live.load(std::memory_order_relaxed);
  return live >= 0 ? live != 0 : ini;
}
std::atomic<std::uint64_t> g_sun_words{0u};           // the game's sun entry words the trace read (frame words 336-337)   // remembered materials no draw of this frame uses (left out)

// Adds the base colour texture (word 11) and the positions (12-15) to an instance's table entry. With a leaf entry
// already there the UV must be the same stream (the shader reads one UV per instance).
bool MaterialEntry(VkDevice device, const MaterialSource& src, const DrawRecord& positions_of, VkDeviceAddress index_copy,
                   std::uint64_t layout_counts, bool object_ok, std::array<std::uint32_t, 16>* entry) {
  if ((src.albedo_bits & kAlbedoValid) == 0u || src.uv_buffer == 0u || src.uv_stride == 0u || index_copy == 0u) return false;
  const std::uint32_t texture_count = static_cast<std::uint32_t>(layout_counts >> 32u);
  const std::uint32_t material_count = static_cast<std::uint32_t>(layout_counts & 0xFFFFFFFFull);
  if (texture_count == 0u || material_count == 0u || src.material >= material_count) return false;
  const auto uv = GameBufferWithAddress(device, src.uv_buffer);
  if (!uv.has_value() || !uv->addressable || uv->address == 0u || src.uv_offset_bytes >= uv->size
      || ((uv->address + src.uv_offset_bytes) % 4u) != 0u || (src.uv_stride % 4u) != 0u) {
    return false;
  }
  const auto positions = GameBufferWithAddress(device, positions_of.position_buffer);
  if (!positions.has_value() || !positions->addressable || positions->address == 0u
      || positions_of.vertex_offset_bytes >= positions->size || positions_of.vertex_stride < 12u
      || ((positions->address + positions_of.vertex_offset_bytes) % 4u) != 0u || (positions_of.vertex_stride % 4u) != 0u) {
    return false;
  }
  const VkDeviceAddress uv_address = uv->address + src.uv_offset_bytes;
  const std::uint64_t uv_vertices = (uv->size - src.uv_offset_bytes) / src.uv_stride;
  const VkDeviceAddress position_address = positions->address + positions_of.vertex_offset_bytes;
  // A float3 read stays inside the buffer for these vertices.
  const std::uint64_t position_vertices =
      (positions->size - positions_of.vertex_offset_bytes) >= 12u
          ? (positions->size - positions_of.vertex_offset_bytes - 12u) / positions_of.vertex_stride + 1u
          : 0u;
  if (uv_vertices == 0u || position_vertices == 0u) return false;
  auto& e = *entry;
  const std::uint32_t format = (src.albedo_bits >> 28u) & 15u;
  if ((e[6] & kLeafValid) != 0u) {
    // A leaf entry: same UV stream and format, or no base colour (one UV per instance in the shader).
    const std::uint64_t leaf_uv = (static_cast<std::uint64_t>(e[1]) << 32u) | e[0];
    if (leaf_uv != uv_address || e[5] != src.uv_stride || ((e[6] >> 4u) & 15u) != format) return false;
  } else {
    e[0] = static_cast<std::uint32_t>(uv_address);
    e[1] = static_cast<std::uint32_t>(uv_address >> 32u);
    e[2] = static_cast<std::uint32_t>(index_copy);
    e[3] = static_cast<std::uint32_t>(index_copy >> 32u);
    e[4] = src.material;
    e[5] = src.uv_stride;
    e[6] = format << 4u;  // no leaf test (bit 0 clear)
    e[7] = 0u;
    e[8] = static_cast<std::uint32_t>(std::min<std::uint64_t>(uv_vertices, 0xFFFFFFFFull));
    e[9] = texture_count;
    e[10] = material_count;
  }
  e[11] = src.albedo_bits & (kAlbedoValid | kAlbedoVNegated | 255u);
  // The object's number (its S_MESH_OBJECT: scene zone for the game's GI at the hit), bits 8-23, bit 26 = valid.
  // Not for held copies: their object was not drawn this frame, so its slot in the game's object array may be stale.
  // RT review 6 (Dec 9 2026): and only for this frame's main-view draws in the bound set (object_ok, the caller's).
  if (object_ok && !positions_of.held && positions_of.object_index < 65536u) {
    e[11] |= (positions_of.object_index << 8u) | (1u << 26u);
  }
  e[12] = static_cast<std::uint32_t>(position_address);
  e[13] = static_cast<std::uint32_t>(position_address >> 32u);
  e[14] = positions_of.vertex_stride;
  e[15] = static_cast<std::uint32_t>(std::min<std::uint64_t>(position_vertices, 0xFFFFFFFFull));
  return true;
}

// RT glass (Dec 8 2026): a glass instance's table entry for the glass pass (detroit_rt_glass GlassSurface): the index
// copy (words 2-3), the texture count of its set layout (word 9; the game's DFG LUT is texture 5), word 11 bit 27 =
// glass positions valid, bits 8-23 + bit 26 its object number (scene zone, as MaterialEntry), and the positions (12-15).
// Bit 24 (a base colour) stays as it was: a glass entry alone gives no material shading. An entry that already has
// positions (a material entry) only gets bit 27 and the texture count.
// Bit 28: the glass blends with SRC_ALPHA (its light reaches the layer x its opacity; the composite scales the change).
// Word 6 bits 16-23 (Dec 8 2026, second pass): the shader's index + 1 in g_glass_materials (0: defaults); bit 24: the
// shader reads the fog volume and its draw used the set the glass pass binds (fog_ok).
// normals (Dec 9 2026): the draw's smooth normals for the glass pass (its row after the glass table): the game's normals
// stream at (_uiNormalOffset + the draw's vertexOffset) words, as its vertex shaders read it with gl_VertexIndex. Rigid
// meshes only (skinned positions have no matching normals here).
// RT review 5 (Dec 9 2026): same_set = the draw used the set the trace and the glass pass bind; otherwise no texture
// count (the glass pass then uses Karis' fit instead of the game's DFG texture) and no object number.
bool GlassEntry(VkDevice device, const DrawRecord& r, VkDeviceAddress index_copy, std::uint64_t layout_counts,
                bool alpha_blended, bool fog_ok, bool same_set, bool dfg_ok, std::array<std::uint32_t, 16>* entry,
                std::array<std::uint32_t, 4>* normals) {
  if (normals != nullptr) {
    *normals = {};
    const std::int64_t first = static_cast<std::int64_t>(r.indices.normal_offset()) + r.draw_vertex_offset;
    if (r.normals_stream && !r.skin_output && !r.cloth && r.matrix_buffer != 0u && first >= 0) {
      const auto range = FindNormals(r.set1, r.indices.normal_slot());
      if (range.has_value() && range->buffer != 0u) {
        const auto buffer = GameBufferWithAddress(device, range->buffer);
        if (buffer.has_value() && buffer->addressable && buffer->address != 0u && range->offset < buffer->size) {
          const std::uint64_t end = (range->range == VK_WHOLE_SIZE || range->range == 0u)
                                        ? buffer->size
                                        : std::min<std::uint64_t>(buffer->size, range->offset + range->range);
          const std::uint64_t at = range->offset + static_cast<std::uint64_t>(first) * 4u;
          if (at + 4u <= end && ((buffer->address + at) % 4u) == 0u) {
            const VkDeviceAddress address = buffer->address + at;
            const std::uint64_t vertices = (end - at) / 4u;
            *normals = {static_cast<std::uint32_t>(address), static_cast<std::uint32_t>(address >> 32u),
                        static_cast<std::uint32_t>(std::min<std::uint64_t>(vertices, 0xFFFFFFFFull)), 1u};
          }
        }
      }
    }
  }
  if (index_copy == 0u || entry == nullptr) return false;
  auto& e = *entry;
  // dfg_ok: same set, or the same view at b12[5] (the DFG LUT) as the bound set.
  const std::uint32_t texture_count = dfg_ok ? static_cast<std::uint32_t>(layout_counts >> 32u) : 0u;
  if (e[12] == 0u && e[13] == 0u) {
    const auto positions = GameBufferWithAddress(device, r.position_buffer);
    if (!positions.has_value() || !positions->addressable || positions->address == 0u
        || r.vertex_offset_bytes >= positions->size || r.vertex_stride < 12u
        || ((positions->address + r.vertex_offset_bytes) % 4u) != 0u || (r.vertex_stride % 4u) != 0u) {
      return false;
    }
    const std::uint64_t vertices = (positions->size - r.vertex_offset_bytes) >= 12u
                                       ? (positions->size - r.vertex_offset_bytes - 12u) / r.vertex_stride + 1u
                                       : 0u;
    if (vertices == 0u) return false;
    const VkDeviceAddress position_address = positions->address + r.vertex_offset_bytes;
    if (e[2] == 0u && e[3] == 0u) {
      e[2] = static_cast<std::uint32_t>(index_copy);
      e[3] = static_cast<std::uint32_t>(index_copy >> 32u);
    }
    e[12] = static_cast<std::uint32_t>(position_address);
    e[13] = static_cast<std::uint32_t>(position_address >> 32u);
    e[14] = r.vertex_stride;
    e[15] = static_cast<std::uint32_t>(std::min<std::uint64_t>(vertices, 0xFFFFFFFFull));
    if (same_set && !r.held && r.object_index < 65536u) e[11] |= (r.object_index << 8u) | (1u << 26u);
  }
  if (e[9] == 0u) e[9] = texture_count;
  e[11] |= 1u << 27u;
  if (alpha_blended) e[11] |= 1u << 28u;
  if ((r.state & kStateNoDepthWrite) == 0u) e[11] |= 1u << 29u;  // Dec 12 2026: writes depth (raster check)
  if (r.glass_in_shader) e[11] |= 1u << 30u;  // Dec 12 2026: in-shader glass (detroit_rt_glass writes its depth)
  if (r.glass_refract) e[11] |= 1u << 31u;    // Dec 12 2026: refractive glass (integer output: never in-shader)
  // The glass match check (Dec 12 2026, test builds): what kind of draw this glass object is, under the key the glass
  // pass writes per pixel (detroit_rt_glass GlassKey: index and position buffer addresses).
  if constexpr (renodx::games::detroitbecomehuman::kTestLogs) {
    std::uint32_t key = 2166136261u;
    for (const std::uint32_t w : {e[2], e[3], e[12], e[13]}) key = (key ^ w) * 16777619u;
    if (key == 0u) key = 1u;
    const std::lock_guard lock(g_glass_facts_mutex);
    if (g_glass_facts.size() > 16384u) g_glass_facts.clear();
    auto& facts = g_glass_facts[key];
    facts = std::format(
        "vs {:08X} ps {:08X} indices {} vertices {} stride {}{}{}{}{}{}{}{}{}", r.vs_hash, r.ps_hash, r.index_count,
        e[15], r.vertex_stride, r.matrix_buffer == 0u ? ", no object matrix (camera space)" : "",
        r.skin_output ? ", skinned" : "", r.character_shader ? ", character" : "", r.cloth ? ", cloth" : "",
        r.glass_refract ? ", refractive" : "", r.glass_in_shader ? ", in-shader" : ", composite",
        (r.state & kStateNoDepthWrite) != 0u ? ", no depth writes" : ", writes depth",
        r.indirect ? ", indirect draw" : "", r.entry_changed ? ", entry changed before submit" : "");
  }
  const std::uint32_t material = g_glass_constants_on.load(std::memory_order_relaxed) ? (r.glass_bits & 0xFFu) : 0u;
  const std::uint32_t fog = fog_ok && (r.glass_bits & 0x100u) != 0u ? 1u : 0u;
  e[6] = (e[6] & 0x0000FFFFu) | (material << 16u) | (fog << 24u);
  return true;
}

[[nodiscard]] bool MakeBlasJob(VkDevice device, const DrawRecord& r, bool dynamic, BlasJob* job,
                               int* reason = nullptr) {
  const auto reject = [reason](int why) {
    if (reason != nullptr) *reason = why;
    return false;
  };
  const auto positions = GameBufferWithAddress(device, r.position_buffer);
  const auto indices = GameBufferWithAddress(device, r.index_buffer);
  if (!positions.has_value() || !positions->addressable || !indices.has_value() || !indices->addressable) {
    return reject(kRejectNotAddressable);
  }
  if (r.vertex_offset_bytes >= positions->size) return reject(kRejectVertexOffset);
  if (r.index_offset_bytes + static_cast<std::uint64_t>(r.index_count) * r.index_size > indices->size) {
    return reject(kRejectIndexRange);
  }
  const std::uint64_t vertices_left = (positions->size - r.vertex_offset_bytes) / r.vertex_stride;
  if (vertices_left == 0u) return reject(kRejectVertexOffset);
  const VkDeviceAddress vertex_address = positions->address;
  const VkDeviceAddress index_address = indices->address;
  if (vertex_address == 0u || index_address == 0u) return reject(kRejectNotAddressable);
  std::uint64_t max_vertex = vertices_left - 1u;
  if (r.index_size == 2u) max_vertex = std::min<std::uint64_t>(max_vertex, 65535u);
  *job = {};
  job->dynamic = dynamic;
  job->flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR
               | (dynamic ? VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR
                          : (CompactionWanted() ? VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR : 0u));
  job->geometry.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
  job->geometry.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
  job->geometry.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
  auto& t = job->geometry.geometry.triangles;
  t.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
  t.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
  t.vertexData.deviceAddress = vertex_address + r.vertex_offset_bytes;
  t.vertexStride = r.vertex_stride;
  t.maxVertex = static_cast<std::uint32_t>(max_vertex);
  // DGI's clamped 32-bit copy of the indices (address set by the caller); the copy reads the game's.
  t.indexType = VK_INDEX_TYPE_UINT32;
  t.indexData.deviceAddress = 0u;
  job->index_source = index_address + r.index_offset_bytes;
  job->index_source_size = r.index_size;
  if (r.index_size == 4u && (job->index_source % 4u) != 0u) return reject(kRejectAlignment);
  if ((t.vertexData.deviceAddress % 4u) != 0u) return reject(kRejectAlignment);
  job->range.primitiveCount = r.index_count / 3u;
  // 16-bit indices (Dec 5 2026 code review, Dec 2 item 27): the copy shader (detroit_rt_scene_indices) reads whole
  // 4-byte words, so when the range ends 2 bytes into a word that is the game buffer's last, it would read 2 bytes past
  // the buffer. Such a mesh (only one that ends at its buffer's very end) leaves out its last triangle.
  if (r.index_size == 2u && job->range.primitiveCount != 0u) {
    const VkDeviceAddress buffer_end = index_address + indices->size;
    const VkDeviceAddress words_end =
        (job->index_source + static_cast<std::uint64_t>(job->range.primitiveCount) * 6u + 3u) & ~VkDeviceAddress{3};
    if (words_end > buffer_end) --job->range.primitiveCount;
  }
  if (job->range.primitiveCount == 0u) return reject(kRejectIndexRange);
  VkAccelerationStructureBuildGeometryInfoKHR build = {};
  build.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
  build.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
  build.flags = job->flags;
  build.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
  build.geometryCount = 1u;
  build.pGeometries = &job->geometry;
  job->sizes.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
  g_vk.as_sizes(device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &build, &job->range.primitiveCount,
                &job->sizes);
  return job->sizes.accelerationStructureSize != 0u ? true : reject(kRejectOther);
}

// Batched bottom-level builds or refits into `cb`, sharing `scratch`.
void RecordBlasBatch(VkCommandBuffer cb, const std::vector<std::uint32_t>& ids, bool update, const GpuBuffer& scratch,
                     std::uint64_t scratch_bytes) {
  const gpu_crash::Scope crash_mark(cb, gpu_crash::Pass::kRtBlasBuild);
  auto& sc = g_scene;
  const VkDeviceAddress base = AlignUp(scratch.address, kAsAlignment);
  std::vector<VkAccelerationStructureBuildGeometryInfoKHR> infos;
  std::vector<const VkAccelerationStructureBuildRangeInfoKHR*> ranges;
  std::uint64_t used = 0u;
  const auto flush = [&]() {
    if (infos.empty()) return;
    g_vk.cmd_build_as(cb, static_cast<std::uint32_t>(infos.size()), infos.data(), ranges.data());
    Barrier(cb, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
            VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
            VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR);
    infos.clear();
    ranges.clear();
    used = 0u;
  };
  infos.reserve(ids.size());
  ranges.reserve(ids.size());
  for (const std::uint32_t id : ids) {
    auto& blas = sc.blas[id];
    const std::uint64_t need =
        AlignUp(update ? blas.job.sizes.updateScratchSize : blas.job.sizes.buildScratchSize, kAsAlignment);
    if (need > scratch_bytes) continue;
    if (used + need > scratch_bytes) flush();
    VkAccelerationStructureBuildGeometryInfoKHR build = {};
    build.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    build.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    build.flags = blas.job.flags;
    build.mode = update ? VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR : VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    build.srcAccelerationStructure = update ? blas.handle : VK_NULL_HANDLE;
    build.dstAccelerationStructure = blas.handle;
    build.geometryCount = 1u;
    build.pGeometries = &blas.job.geometry;
    build.scratchData.deviceAddress = base + used;
    used += need;
    infos.push_back(build);
    ranges.push_back(&blas.job.range);
  }
  flush();
}

// What a scene reset leaves behind (Dec 5 2026 code review, Dec 2 Fix 3). ResetScene waits only for its own queue;
// an RTAO pass already running on the game's compute queue may still trace the old structures and read the old index
// pool. So they are freed kRetireFills fills later (the rule compaction's retired structures use), not at the reset.
// Under g_scene_mutex.
struct ResetLeftovers {
  std::vector<VkAccelerationStructureKHR> structures;
  std::vector<GpuBuffer> buffers;
  std::uint64_t fill = 0u;  // g_scene.fill_serial at the reset
};
std::vector<ResetLeftovers> g_reset_leftovers;

void PoolHandOver(BlockPool& pool, ResetLeftovers& leftovers) {
  for (auto& chunk : pool.chunks) {
    if (chunk.buffer.buffer != VK_NULL_HANDLE || chunk.buffer.memory != VK_NULL_HANDLE) {
      leftovers.buffers.push_back(chunk.buffer);
    }
  }
  pool.chunks.clear();
  pool.used = 0u;
  pool.reserved = 0u;
}

// `everything`: free all of them now (only where nothing can trace any more).
void UpdatePoolBudget(VkDevice device);  // after MemoryBudgetText

void FreeResetLeftovers(VkDevice device, bool everything) {
  std::erase_if(g_reset_leftovers, [&](ResetLeftovers& l) {
    if (!everything && g_scene.fill_serial < l.fill + kRetireFills) return false;
    for (const auto handle : l.structures) {
      if (handle != VK_NULL_HANDLE) g_vk.destroy_as(device, handle, nullptr);
    }
    for (auto& buffer : l.buffers) DestroyBuffer(device, &buffer);
    return true;
  });
}

// Under g_scene_mutex, in the vkQueueSubmit hook (this queue is ours to use): the scene is nearly
// full, so everything but the placeholder goes. The queue is waited idle first, so nothing still
// uses the structures; every slot's instances then point at the placeholder (inactive) until the
// next fills, which rebuild the scene a few dozen meshes per frame.
void ResetScene(VkDevice device, VkQueue queue) {
  auto& sc = g_scene;
  const std::uint64_t bytes = sc.structures.used;
  const std::size_t structures = sc.blas.size();
  if (g_vk.queue_wait_idle == nullptr || g_vk.queue_wait_idle(queue) != VK_SUCCESS) return;
  // The old scene is unusable from here on (Dec 2 2026 code review): RT shadow, RTAO and RT GI passes recorded earlier
  // but submitted after this point find another epoch at their submit and leave their parameters zero (no tracing),
  // and no pass takes the last scene until the next fill. An RTAO pass already running on the compute
  // queue is not waited for here (only this queue is ours to wait on): the old scene is freed later instead (Dec 5
  // 2026, ResetLeftovers).
  g_last_scene.valid = false;
  g_world_epoch.fetch_add(1u, std::memory_order_acq_rel);
  ResetLeftovers leftovers;  // freed kRetireFills fills from now (FreeResetLeftovers), not here
  leftovers.fill = sc.fill_serial;
  for (std::size_t i = 1u; i < sc.blas.size(); ++i) {
    if (sc.blas[i].alive && sc.blas[i].handle != VK_NULL_HANDLE) leftovers.structures.push_back(sc.blas[i].handle);
  }
  // Ghost scenery: no mesh is alive any more (the queue is idle, so no frame still reads the table).
  for (std::uint32_t id = 1u; id < kGhostIds; ++id) SetAlive(id, false);
  // Compaction: replaced structures go with the rest (their storage is in the pool handed over below), measured sizes
  // are stale.
  for (const auto& r : sc.retired_structures) {
    if (r.handle != VK_NULL_HANDLE) leftovers.structures.push_back(r.handle);
  }
  sc.retired_structures.clear();
  sc.compact_ready.clear();
  for (auto& build : sc.builds) build.compact_ids.clear();
  sc.retiring.clear();
  sc.retiring_structure_bytes = 0u;
  sc.retiring_index_bytes = 0u;
  sc.blas.resize(1u);
  sc.blas[0].slot_refs = 0u;
  sc.meshes.clear();
  sc.free_ids.clear();
  PoolHandOver(sc.structures, leftovers);
  PoolHandOver(sc.index_pool, leftovers);
  g_reset_leftovers.push_back(std::move(leftovers));
  for (auto& slot : sc.slots) slot.ids.clear();
  sc.no_room_fills = 0u;
  sc.fallback_reference = sc.blas[0].address;
  sc.dynamic_ranges.clear();  // their structures are gone
  sc.buffer_meshes.clear();
  for (auto& slot : sc.slots) {
    auto* data = static_cast<VkAccelerationStructureInstanceKHR*>(slot.instances.mapped);
    for (std::uint32_t i = 0u; i < kInstanceCapacity; ++i) data[i] = InactiveInstance();
    const std::uint32_t zero = 0u;
    std::memcpy(slot.jobs.mapped, &zero, 4u);
    slot.initialised = true;
    slot.last_count = 0u;
  }
  ++sc.stats.resets;
  sc.boost_fills = 12u;
  Log(std::format("reflections: scene nearly full ({:.1f} MB, {} structures): cleared, rebuilt over the next frames",
                  static_cast<double>(bytes) / 1048576.0, structures));
}

// Under g_scene_mutex: every main-view draw resolved again now, as the GPU will read it for this
// submit: the per-draw entry (Detroit may write it after recording the draw) and the bindless
// position slot (streaming may point it elsewhere). Draws whose slot is not in their own set are
// dropped (the fallback to another set's slot gave junk meshes in the street).
std::atomic<std::uint64_t> g_resolve_us_read{0u}, g_resolve_us_slot{0u}, g_resolve_slow_reads{0u};
std::atomic<std::uint64_t> g_resolve_mapped_buffers{0u}, g_resolve_slot_keys{0u};
std::atomic<std::uint64_t> g_resolve_skipped{0u};  // this frame's entries not read back (sampled 1 in 16)
std::uint64_t g_resolve_rotation = 0u;              // (the fill thread only)
std::uint32_t g_resolve_full_fills = 0u;            // fills left reading every entry (a change was seen)

void ResolvePoolAtSubmit(VkDevice device, std::uint64_t main_key) {
  auto& st = g_scene.stats;
  auto& mapped = g_scene.resolve_mapped;
  auto& slots = g_scene.resolve_slots;
  auto& skin = g_scene.resolve_skin;
  mapped.clear();
  slots.clear();
  skin.clear();
  // Dec 8 2026 (speed: this loop was 16 of 23 ms per fill in a heavy scene, ~4,400 draws): the descriptor tracking's
  // lock is taken ONCE for the whole loop instead of per slot / skin lookup (the game's threads take it for every
  // descriptor write, so thousands of short shared locks kept waiting on them).
  ++g_resolve_rotation;
  if (g_resolve_full_fills > 0u) --g_resolve_full_fills;
  auto& d = Descriptors();
  const std::shared_lock descriptors_lock(d.mutex);
  const auto find_slot = [&d](std::uint64_t set1, std::uint32_t slot, bool* fallback) -> std::optional<BufferRange> {
    if (set1 != 0u) {
      const auto set = d.positions.find(set1);
      if (set != d.positions.end()) {
        const auto entry = set->second.find(slot);
        if (entry != set->second.end()) return entry->second;
      }
    }
    const auto latest = d.positions_latest.find(slot);
    if (latest != d.positions_latest.end()) {
      *fallback = true;
      return latest->second;
    }
    return std::nullopt;
  };
  for (auto& r : g_pool) {
    // Shadow-map draws too (Dec 8 2026 bug skim: they were never resolved again, so a changed entry was not caught).
    const bool full = !((r.depth_key != main_key && !r.shadow_map) || r.entry.buffer == 0u || !r.has_transform);
    // Dec 9 2026: records whose slot was deferred (AddRecord) get it here even outside the filter (slot only).
    if (!full && !(r.slot_deferred && r.has_transform)) continue;
    std::int64_t t_slot = NowUs();
    if (full) {
    ++st.resolved;
    const std::int64_t t_read = NowUs();
    // Dec 8 2026 (speed): reading an entry back from the game's mapped (write-combined) buffer is slow on the CPU, and
    // in every run no entry of THIS frame had changed by its submit ("entry changed 0"). This frame's draws are read
    // back one in 16 (rotating); any change seen switches back to reading all of them for 600 fills. Draws of an
    // earlier frame are always read (their ring slot may now hold another draw).
    const bool this_frame = r.frame >= g_frame_serial;
    const bool sample = !this_frame || g_resolve_full_fills > 0u
                        || ((static_cast<std::uint64_t>(&r - g_pool.data()) + g_resolve_rotation) & 15u) == 0u;
    if (!sample) {
      g_resolve_skipped.fetch_add(1u, std::memory_order_relaxed);
    }
    auto m = sample ? mapped.find(r.entry.buffer) : mapped.end();
    if (sample && m == mapped.end()) {
      const std::uint8_t* pointer = nullptr;
      std::uint64_t size = 0u;
      if (!MappedBufferPointer(Opaque(device), r.entry.buffer, &pointer, &size)) {
        pointer = nullptr;
        size = 0u;
      }
      m = mapped.emplace(r.entry.buffer, std::make_pair(pointer, size)).first;
    }
    Indices now = r.indices;
    bool read = false;
    if (!sample) {
      // not read back this fill (see above): kept as recorded
    } else if (m->second.first != nullptr && r.entry.offset + kEntrySize <= m->second.second) {
      ReadMapped(now.v, m->second.first + r.entry.offset, kEntrySize);
      read = true;
    } else {
      read = embedded::ReadPersistentlyMappedBufferRange(Opaque(device), r.entry.buffer, r.entry.offset, kEntrySize,
                                                         now.v);
      g_resolve_slow_reads.fetch_add(1u, std::memory_order_relaxed);
    }
    if (read && this_frame && std::memcmp(now.v, r.indices.v, sizeof(now.v)) != 0) g_resolve_full_fills = 600u;
    t_slot = NowUs();
    g_resolve_us_read.fetch_add(static_cast<std::uint64_t>(t_slot - t_read), std::memory_order_relaxed);
    if (read && std::memcmp(now.v, r.indices.v, sizeof(now.v)) != 0) {
      ++st.entries_changed;
      if (r.frame < g_frame_serial) {
        // A draw from an earlier frame: its entry now holds another draw's data (a chimera of two
        // draws). Dropped (the corridor spike, Dec 1 00:14:42: 43,466 such entries in one fill).
        ++st.stale_dropped;
        r.has_transform = false;
        continue;
      }
      if (Plausible(now, r.matrix_buffer != 0u)) {
        r.indices = now;
        r.entry_changed = true;
        ++st.changed_kept;
      } else {
        ++st.entries_implausible;
      }
    }
    }  // full
    const std::uint32_t slot_index = r.indices.position_slot();
    const std::uint64_t key = (r.set1 * 0x9E3779B97F4A7C15ull) ^ slot_index;
    auto found = slots.find(key);
    if (found == slots.end()) {
      bool fallback = false;
      std::optional<BufferRange> range = find_slot(r.set1, slot_index, &fallback);
      if (fallback) {
        ++st.slot_fallback;
        range = std::nullopt;
      } else if (!range.has_value()) {
        ++st.slot_missing;
      }
      found = slots.emplace(key, range).first;
    }
    if (!found->second.has_value()) {
      r.has_transform = false;  // unusable
      if (r.slot_deferred) g_deferred_unusable.fetch_add(1u, std::memory_order_relaxed);
      continue;
    }
    g_resolve_us_slot.fetch_add(static_cast<std::uint64_t>(NowUs() - t_slot), std::memory_order_relaxed);
    const BufferRange& range = *found->second;
    const std::int64_t base_vertex = static_cast<std::int64_t>(r.draw_vertex_offset) + r.indices.position_offset();
    if (base_vertex < 0) {
      r.has_transform = false;
      continue;
    }
    const std::uint64_t vertex_offset =
        range.offset + static_cast<std::uint64_t>(base_vertex) * r.vertex_stride + r.position_in_vertex;
    if (r.slot_deferred) {
      g_deferred_resolved.fetch_add(1u, std::memory_order_relaxed);
      r.slot_deferred = false;
      r.slot_buffer = range.buffer;
      r.slot_offset = range.offset;
    } else if (range.buffer != r.position_buffer || vertex_offset != r.vertex_offset_bytes) {
      ++st.slots_changed;
    }
    r.position_buffer = range.buffer;
    r.vertex_offset_bytes = vertex_offset;
    auto is_skin = skin.find(range.buffer);
    if (is_skin == skin.end()) is_skin = skin.emplace(range.buffer, d.skin_outputs.count(range.buffer) != 0u).first;
    r.skin_output = is_skin->second;
    r.object_index = r.indices.object();
    if (r.matrix_buffer != 0u) {
      r.matrix_index = r.indices.matrix();
      r.matrix_offset_bytes =
          r.matrix_base + static_cast<std::uint64_t>(r.indices.matrix()) * kMatrixStride + kModelViewOffset;
    }
  }
  g_resolve_mapped_buffers.fetch_add(mapped.size(), std::memory_order_relaxed);
  g_resolve_slot_keys.fetch_add(slots.size(), std::memory_order_relaxed);
}

// ---- Meshes of destroyed game buffers ---------------------------------------------------------------
// Under g_scene_mutex. A mesh is keyed by its game buffers' handles; once the game destroys one, a new
// buffer may get the same handle with other contents, and the old structure would be used for it.
void NoteBufferMesh(std::uint64_t buffer, std::uint32_t id) {
  auto& sc = g_scene;
  if (buffer == 0u) return;
  if (sc.buffer_meshes.size() > 200000u) sc.buffer_meshes.clear();  // a safety cap (handles are then not tracked)
  auto& ids = sc.buffer_meshes[buffer];
  if (ids.size() >= 64u) {
    // Drop ids whose mesh no longer uses this buffer (dropped and rebuilt meshes leave old ids).
    std::erase_if(ids, [&sc, buffer](std::uint32_t old) {
      if (old >= sc.blas.size()) return true;
      const auto& blas = sc.blas[old];
      return !blas.alive || blas.retiring || (blas.key.position_buffer != buffer && blas.key.index_buffer != buffer);
    });
  }
  ids.push_back(id);
}

// Dec 1 test: the game frees 300-4,000 buffers per 5 s while streaming; retiring their meshes dropped
// 50-730 per 5 s and with them remembered scenery that was still right (a structure keeps its own
// geometry). So a STATIC mesh is only un-keyed: no new draw can find it under a recycled handle, but
// it stays alive for the ghost scenery until the usual least-used eviction. A MOVING mesh is retired
// (it is never a ghost, and without its key it would only take room).
void DropMeshesOfDestroyedBuffers() {
  auto& sc = g_scene;
  std::vector<std::uint64_t> destroyed;
  {
    const std::lock_guard lock(g_destroyed_mutex);
    destroyed.swap(g_destroyed_buffers);
  }
  for (const std::uint64_t buffer : destroyed) {
    const auto found = sc.buffer_meshes.find(buffer);
    if (found == sc.buffer_meshes.end()) continue;
    for (const std::uint32_t id : found->second) {
      if (id == 0u || id >= sc.blas.size()) continue;
      auto& blas = sc.blas[id];
      if (!blas.alive || blas.retiring) continue;
      if (blas.key.position_buffer != buffer && blas.key.index_buffer != buffer) continue;
      if (blas.dynamic) {
        RetireBlas(id);
        ++sc.destroyed_buffer_meshes;
        continue;
      }
      if (const auto key = sc.meshes.find(blas.key); key != sc.meshes.end() && key->second == id) {
        sc.meshes.erase(key);
        ++sc.destroyed_buffer_unkeyed;
      }
    }
    sc.buffer_meshes.erase(found);
  }
}

// ---- One-frame pop finder ------------------------------------------------------------------------
// A flicker the eye catches is one frame whose reflection differs from the frames before and after.
// The trace sums alpha and brightness per screen tile (4 x 4) per SSR pass; a pass whose tile differs
// from both neighbours by over kPopShare, in the same direction, while the two passes before it and the
// one after agree (a steady baseline), is a pop. Dec 1 test 1 compared with the two neighbours only:
// 118 of 138 "pops" were brightness noise, often a frame-to-frame alternation (ray jitter on thin
// bright lights, which the denoiser smooths); the steady baseline rules that out.
// Each pop gets one log line with what the scene did around it (capped per 5 s).

const FillInfo* FillInfoFor(const Scene& sc, std::uint32_t record) {
  const FillInfo& info = sc.fill_info[record % sc.fill_info.size()];
  return info.record == record ? &info : nullptr;
}

void CheckPop(Scene& sc, const FrameSample& a2, const FrameSample& a, const FrameSample& m, const FrameSample& b) {
  auto& p = sc.pops;
  // A switch an F7 shot or F10 step turns off changes the reflection on purpose.
  if (!g_memory_live.load(std::memory_order_relaxed) || !g_ghosts_live.load(std::memory_order_relaxed)
      || !g_aim_live.load(std::memory_order_relaxed) || !g_memory_sharp_live.load(std::memory_order_relaxed)
      || !g_see_through_live.load(std::memory_order_relaxed) || g_old_cells_live.load(std::memory_order_relaxed)
      || !g_object_colour_live.load(std::memory_order_relaxed) || !g_holes_live.load(std::memory_order_relaxed)
      || !g_cap_live.load(std::memory_order_relaxed) || !g_ghost_budget_live.load(std::memory_order_relaxed)
      || !g_near_live.load(std::memory_order_relaxed) || !g_surface_live.load(std::memory_order_relaxed)
      || !g_distance_live.load(std::memory_order_relaxed) || g_long_rays_live.load(std::memory_order_relaxed)
      || g_copies_keep_live.load(std::memory_order_relaxed) || ReflectionDebugView() != 0
      || g_test_step.load(std::memory_order_relaxed) != 0) {
    ++p.skipped;
    return;
  }
  ++p.checked;
  double best = 0.0;
  std::uint32_t best_tile = 0u;
  bool best_bright = false;
  double best_alpha = 0.0;  // the largest change in the reflecting pixels alone (alpha pops)
  for (std::uint32_t kind = 0u; kind < 2u; ++kind) {
    const std::uint32_t base = kind == 0u ? 12u : 28u;
    // Tiles with little reflection are left out: 2,000 fully reflecting pixels; brightness 1,500 as
    // logged (was 100 until Dec 1 test 6, when a dark tile at 600-1,050 "popped" by 20 % every 8-16
    // passes with nothing else changing: the game's repeating ray pattern on a few bright samples).
    const double floor = kind == 0u ? 255.0 * 2000.0 : 64.0 * 1500.0;
    for (std::uint32_t t = 0u; t < kPopTiles; ++t) {
      const double va2 = a2.w[base + t];
      const double va = a.w[base + t];
      const double vm = m.w[base + t];
      const double vb = b.w[base + t];
      const double ref = std::max(va, vb);
      if (ref < floor) continue;
      const double da = vm - va;
      const double db = vm - vb;
      if ((da > 0.0) != (db > 0.0) || da == 0.0 || db == 0.0) continue;
      const double change = std::min(std::abs(da), std::abs(db));
      // The baseline must be steady: the neighbours agree, and so does the pass before.
      if (std::abs(va - vb) > 0.4 * change || std::abs(va2 - va) > 0.4 * change) continue;
      const double share = change / ref;
      if (kind == 0u) best_alpha = std::max(best_alpha, share);
      if (kind == 0u && share > p.alpha_max) {
        p.alpha_max = share;
        p.alpha_tile = t;
      }
      if (kind == 1u && share > p.bright_max) {
        p.bright_max = share;
        p.bright_tile = t;
      }
      if (share > best) {
        best = share;
        best_tile = t;
        best_bright = kind == 1u;
      }
    }
  }
  if (best < kPopShare) return;
  ++p.pops;
  if (best_alpha >= kPopShare) ++p.alpha_pops;  // also when the brightness change was the larger one
  if (p.lines >= 6u) return;
  ++p.lines;
  const std::uint32_t base = best_bright ? 28u : 12u;
  const auto pct = [](const FrameSample& s, std::uint32_t word) {
    return s.w[1] == 0u ? 0.0 : 100.0 * static_cast<double>(s.w[word]) / static_cast<double>(s.w[1]);
  };
  const auto three = [&](std::uint32_t word) {
    return std::format("{:.0f}/{:.0f}/{:.0f}", pct(a, word), pct(m, word), pct(b, word));
  };
  const auto fill_text = [&](const FrameSample& s) {
    const FillInfo* f = FillInfoFor(sc, s.w[0]);
    if (f == nullptr) return std::string("?");
    return std::format("placed {} built {} dropped {} rebuilt {} camera {}", f->placed, f->built, f->dropped,
                       f->rebuilt, f->camera);
  };
  const double scale = best_bright ? 64.0 : 255.0;
  TestLog(std::format("reflections: POP at SSR pass {}: tile row {} col {} {} {:.0f} -> {:.0f} -> {:.0f} ({:+.0f}%); "
                  "first ray in % before/pop/after: screen {}, memory {}, hit without colour {}, nothing within "
                  "reach {}, ghost hits {} (within 2 cm: {}/{}/{} rays), ended on a character {}, traced again past "
                  "a character {}; ghosts {}/{}/{}, copies ended {}/{}/{}, new "
                  "entries {}/{}/{}; fills: before [{}], pop [{}], after [{}]",
                  m.w[0], best_tile / 4u, best_tile % 4u, best_bright ? "brightness" : "reflecting pixels",
                  a.w[base + best_tile] / scale, m.w[base + best_tile] / scale, b.w[base + best_tile] / scale,
                  100.0 * (static_cast<double>(m.w[base + best_tile]) - static_cast<double>(a.w[base + best_tile]))
                      / std::max(1.0, static_cast<double>(a.w[base + best_tile])),
                  three(2u), three(4u), three(6u), three(7u), three(8u), a.w[9], m.w[9], b.w[9], three(10u),
                  three(11u),
                  a.w[kFrameStatsWords + 0u], m.w[kFrameStatsWords + 0u], b.w[kFrameStatsWords + 0u],
                  a.w[kFrameStatsWords + 1u], m.w[kFrameStatsWords + 1u], b.w[kFrameStatsWords + 1u],
                  a.w[kFrameStatsWords + 2u], m.w[kFrameStatsWords + 2u], b.w[kFrameStatsWords + 2u], fill_text(a),
                  fill_text(m), fill_text(b)));
  // Dec 10 2026 (the author: Object Materials + Off-Screen Objects make the reflections flicker; the pops show the memory's
  // share of first rays falling 68 % -> 27 % for one frame): the material shading's own counters (frame words 328-344,
  // whole screen) before / pop / after, to see which of its checks flips.
  const auto abs_three = [&](std::uint32_t word) { return std::format("{}/{}/{}", a.w[word], m.w[word], b.w[word]); };
  const auto bound_of = [&](const FrameSample& s) -> std::string {
    const std::uint32_t v = g_bound_kind_ring[s.w[0] & 63u].load(std::memory_order_relaxed);
    if ((v >> 2u) != (s.w[0] & 0x3FFFFFFFu)) return "?";
    static constexpr const char* kNames[4] = {"this", "last", "noGI", "none"};
    return kNames[v & 3u];
  };
  const auto slot_of = [&](const FrameSample& s) {
    const FillInfo* f = FillInfoFor(sc, s.w[0]);
    return f != nullptr ? f->slot : 99u;
  };
  TestLog(std::format("reflections: POP at SSR pass {}, material shading before/pop/after: hits with an entry {}, shaded {}, "
                      "sunlit {}, the game's GI found {}, outside the bounds {} (material number {}, UV vertex {}, "
                      "position vertex {}, word past its buffer {}, texture number {}); scene slot {}/{}/{}; bound set {}/{}/{}",
                      m.w[0], abs_three(328u), abs_three(329u), abs_three(332u), abs_three(335u), abs_three(333u),
                      abs_three(340u), abs_three(341u), abs_three(342u), abs_three(343u), abs_three(344u),
                      slot_of(a), slot_of(m), slot_of(b), bound_of(a), bound_of(m), bound_of(b)));
  // The popping tile's own rays (Dec 4 2026; the shares above are the whole screen's): before / pop / after.
  const std::uint32_t tw = kFrameTileWords + kFrameTileStride * best_tile;
  const auto tile_pct = [&](const FrameSample& s, std::uint32_t c) {
    return s.w[tw] == 0u ? 0.0 : 100.0 * static_cast<double>(s.w[tw + c]) / static_cast<double>(s.w[tw]);
  };
  const auto tile_three = [&](std::uint32_t c) {
    return std::format("{:.1f}/{:.1f}/{:.1f}", tile_pct(a, c), tile_pct(m, c), tile_pct(b, c));
  };
  const auto bright_three = [&](std::uint32_t c) {
    return std::format("{:.0f}/{:.0f}/{:.0f}", a.w[tw + c] / 64.0, m.w[tw + c] / 64.0, b.w[tw + c] / 64.0);
  };
  TestLog(std::format("reflections: POP tile row {} col {} at SSR pass {}, its own rays before/pop/after: traced pixels "
                      "{}/{}/{}; first ray in %: screen {}, memory {}, hit without colour or nothing within reach {}, ended on a moving mesh "
                      "{}; brightness of the pixels whose first ray took the screen {}, the memory {}, ended on a moving "
                      "mesh {} (all {:.0f}/{:.0f}/{:.0f})",
                      best_tile / 4u, best_tile % 4u, m.w[0], a.w[tw], m.w[tw], b.w[tw], tile_three(1u), tile_three(2u),
                      tile_three(3u), tile_three(4u), bright_three(5u), bright_three(6u), bright_three(7u),
                      a.w[28u + best_tile] / 64.0, m.w[28u + best_tile] / 64.0, b.w[28u + best_tile] / 64.0));
  // Dec 4 2026 night (the frozen-camera pops: same hits, brighter screen colour): did the game's own image change
  // (under this tile, and over the whole screen), did the depth check flip, and did the highlight cap's base move?
  // And the whole screen's reflection, to tell a local pop from a global one.
  const auto screen_sum = [&](const FrameSample& s, std::uint32_t first, std::uint32_t stride, std::uint32_t c) {
    double sum = 0.0;
    for (std::uint32_t t = 0u; t < kPopTiles; ++t) sum += static_cast<double>(s.w[first + stride * t + c]);
    return sum / 64.0;
  };
  TestLog(std::format("reflections: POP tile row {} col {} at SSR pass {}, before/pop/after: the game's own image under its "
                      "traced pixels {}, under the whole screen's {:.0f}/{:.0f}/{:.0f}; whole screen's reflection "
                      "brightness {:.0f}/{:.0f}/{:.0f}; first rays in %: whose hit the depth check called hidden {}, that "
                      "hit remembered scenery {}, coloured by the object / surface colours or the sky map {}; the colour "
                      "pyramid's smallest level {:.4f}/{:.4f}/{:.4f}",
                      best_tile / 4u, best_tile % 4u, m.w[0], bright_three(8u),
                      screen_sum(a, kFrameTileWords, kFrameTileStride, 8u), screen_sum(m, kFrameTileWords, kFrameTileStride, 8u),
                      screen_sum(b, kFrameTileWords, kFrameTileStride, 8u), screen_sum(a, 28u, 1u, 0u),
                      screen_sum(m, 28u, 1u, 0u), screen_sum(b, 28u, 1u, 0u), tile_three(9u), tile_three(10u),
                      tile_three(11u), a.w[kFramePyramidWord] / 4096.0, m.w[kFramePyramidWord] / 4096.0,
                      b.w[kFramePyramidWord] / 4096.0));
  // Which rule changed the remembered scenery (the frozen pops of Dec 4 night: whole-screen ghost hits 47 -> 40 % for
  // one frame, same ghost count): the whole screen's other colour sources, the ghost passes' leave-outs and the ghost
  // table's counters (detroit_rt_scene_ghosts.glsli), before/pop/after.
  const auto raw_three = [&](std::uint32_t word) { return std::format("{}/{}/{}", a.w[word], m.w[word], b.w[word]); };
  TestLog(std::format("reflections: POP at SSR pass {}, whole screen before/pop/after: first rays in % borrowed {}, "
                      "object colour {}, surface colour {}, sky map {}, aimed cubemap {}; remembered objects left out by "
                      "the ghost budget {}, out of reach {}, as copies of a placed object {}, as copies of one placed "
                      "later {}, waiting to be remembered {}; ghost table: appended {}, not appended (placed this "
                      "frame) {}, new entries {}, largest origin move {} um, no cell {}, adopted {}, mesh gone {}, flat "
                      "matrix {}",
                      m.w[0], three(3u), three(44u), three(48u), three(52u), three(5u), raw_three(47u), raw_three(53u),
                      raw_three(54u), raw_three(55u), raw_three(49u), raw_three(kFrameStatsWords + 0u),
                      raw_three(kFrameStatsWords + 1u), raw_three(kFrameStatsWords + 2u), raw_three(kFrameStatsWords + 3u),
                      raw_three(kFrameStatsWords + 4u), raw_three(kFrameStatsWords + 5u), raw_three(kFrameStatsWords + 6u),
                      raw_three(kFrameStatsWords + 7u)));
  // Dec 4 2026 night, later (every fourth frame while walking, the tile's first rays ending on a moving mesh jumped from
  // ~2 % to ~30 % for one frame): what each frame did to the moving meshes those rays ended on, and the fills' counts.
  const auto fill_three = [&](std::uint32_t FillInfo::*member) {
    const FillInfo* fa = FillInfoFor(sc, a.w[0]);
    const FillInfo* fm = FillInfoFor(sc, m.w[0]);
    const FillInfo* fb = FillInfoFor(sc, b.w[0]);
    const auto one = [member](const FillInfo* f) { return f == nullptr ? std::string("?") : std::to_string(f->*member); };
    return one(fa) + "/" + one(fm) + "/" + one(fb);
  };
  TestLog(std::format("reflections: POP tile row {} col {} at SSR pass {}, moving meshes before/pop/after: first rays in % "
                      "that ended on one first built that frame (its positions maybe from before the game's skinning) {}, "
                      "refit or rebuilt with another object's positions {}, left with earlier positions {} (all moving "
                      "{}); fills: scene slot {}, moving instances placed {}, of them first built {}, with another "
                      "object's positions {}, left with earlier positions {}, left out by the test switch {}; moving "
                      "meshes rebuilt {}, refit {}",
                      best_tile / 4u, best_tile % 4u, m.w[0], tile_three(12u), tile_three(13u), tile_three(14u),
                      tile_three(4u), fill_three(&FillInfo::slot), fill_three(&FillInfo::moving),
                      fill_three(&FillInfo::moving_new), fill_three(&FillInfo::moving_other),
                      fill_three(&FillInfo::moving_stale), fill_three(&FillInfo::moving_out),
                      fill_three(&FillInfo::rebuilt), fill_three(&FillInfo::refit)));
}

// One SSR pass's counters (read at a fill, five passes late): into the 5-s window, and the pass
// before it is checked against its two neighbours.
void NoteFrameCounters(Scene& sc, const FrameSample& now) {
  const std::uint32_t id = now.w[0];
  if (id == 0u) return;
  auto& p = sc.pops;
  if (sc.frame_read != 0u) {
    const std::uint32_t step = id - sc.frame_read;  // unsigned: wraps like the pass numbers
    if (step == 0u || step > 0x80000000u) return;  // read already (or older)
    if (step > 1u) {
      p.missing += step - 1u;
      sc.frame_hist_count = 0u;
    }
  }
  sc.frame_read = id;
  ++p.frames;
  if (now.w[1] == 0u) {
    ++p.untraced;
    sc.frame_hist_count = 0u;
    return;
  }
  p.traced += now.w[1];
  for (std::size_t i = 0u; i < p.outcome.size(); ++i) p.outcome[i] += now.w[2u + i];
  p.ghost_hits += now.w[8];
  p.near_hits += now.w[9];
  p.moving_hits += now.w[10];
  p.retraced += now.w[11];
  p.object_coloured += now.w[44];
  p.holes += now.w[45];
  p.capped += now.w[46];
  p.budget_out += now.w[47];
  p.surface_coloured += now.w[48];
  p.ghosts_waiting += now.w[49];
  p.surface_written += now.w[50];
  p.surface_missed += now.w[51];
  p.map_coloured += now.w[52];
  p.out_of_reach += now.w[53];
  p.copies_placed += now.w[54];
  p.copies_older += now.w[55];
  p.wide_tied += now.w[325];
  // Native RT step 2 (words 328-335, detroit_rt_reflect MaterialShade): hits shaded, ... and the sun scale fit.
  g_mat_hits.fetch_add(now.w[328], std::memory_order_relaxed);
  g_mat_shaded.fetch_add(now.w[329], std::memory_order_relaxed);
  g_mat_lit.fetch_add(now.w[332], std::memory_order_relaxed);
  g_mat_bounds.fetch_add(now.w[333], std::memory_order_relaxed);
  g_own_tex_hits.fetch_add(now.w[427u], std::memory_order_relaxed);
  for (std::size_t k = 0u; k < g_mirror_counts.size(); ++k) {  // Dec 12 2026: words 714-717 (item 23)
    g_mirror_counts[k].fetch_add(now.w[714u + k], std::memory_order_relaxed);
  }
  for (std::size_t k = 0u; k < g_mirror_drop_why.size(); ++k) {  // Dec 13 2026: words 718-726 (drops by cause)
    g_mirror_drop_why[k].fetch_add(now.w[718u + k], std::memory_order_relaxed);
  }
  g_mem_learned.fetch_add(now.w[436u], std::memory_order_relaxed);
  g_mat_primed.fetch_add(now.w[727u], std::memory_order_relaxed);
  for (std::size_t k = 0u; k < g_broken_values.size(); ++k) {
    g_broken_values[k].fetch_add(now.w[728u + k], std::memory_order_relaxed);
  }
  g_ray_cone_hits.fetch_add(now.w[731u], std::memory_order_relaxed);
  for (std::size_t k = 0u; k < g_mat_oob_src.size(); ++k) {  // Dec 11 2026: words 428-435 (out of bounds by source)
    g_mat_oob_src[k].fetch_add(now.w[428u + k], std::memory_order_relaxed);
  }
  for (std::size_t k = 0u; k < g_hit_ibl_counts.size(); ++k) {  // Dec 11 2026: words 424-426 (hitibl)
    g_hit_ibl_counts[k].fetch_add(now.w[424u + k], std::memory_order_relaxed);
  }
  for (std::size_t k = 0u; k < g_probe_counts.size(); ++k) {
    g_probe_counts[k].fetch_add(now.w[363u + k], std::memory_order_relaxed);
  }
  for (std::size_t k = 0u; k < g_mat_bound_checks.size(); ++k) {
    g_mat_bound_checks[k].fetch_add(now.w[340u + k], std::memory_order_relaxed);
  }
  for (std::size_t k = 0u; k < g_leaf_test_counts.size(); ++k) {
    g_leaf_test_counts[k].fetch_add(now.w[345u + k], std::memory_order_relaxed);
  }
  for (std::size_t k = 0u; k < g_behind_counts.size(); ++k) {
    g_behind_counts[k].fetch_add(now.w[348u + k], std::memory_order_relaxed);
  }
  for (std::size_t k = 0u; k < g_lamp_gpu_counts.size(); ++k) {
    g_lamp_gpu_counts[k].fetch_add(now.w[353u + k], std::memory_order_relaxed);
  }
  if (now.w[359u] != 0u) {  // Dec 10 2026: the last material-word failure of this frame
    const std::lock_guard lock(g_sun_mutex);
    const std::uint32_t source = (now.w[359u] >> 24u) & 7u;
    g_word_fail_detail = std::format("instance {}, material {} ({}), word {}, material buffer {} words",
                                     (now.w[359u] & 0xFFFFFFu) - 1u, now.w[360u],
                                     MatSourceName(source),
                                     now.w[361u], now.w[362u]);
  }
  g_gi_hits.fetch_add(now.w[335], std::memory_order_relaxed);
  // RT glass (Dec 8 2026, detroit_rt_glass): 338 glass pixels found, 339 of them with a ray-traced colour.
  g_glass_pixels.fetch_add(now.w[338], std::memory_order_relaxed);
  g_glass_traced.fetch_add(now.w[339], std::memory_order_relaxed);
  for (std::size_t k = 0u; k < g_scene_depth_counts.size(); ++k) {  // Dec 12 2026: words 440-703 (scene depth check)
    if (now.w[440u + k] != 0u) g_scene_depth_counts[k].fetch_add(now.w[440u + k], std::memory_order_relaxed);
  }
  if (now.w[706u] != 0u) {
    for (std::size_t k = 0u; k < g_glass_pass_sizes.size(); ++k) g_glass_pass_sizes[k].store(now.w[704u + k], std::memory_order_relaxed);
  }
  for (std::size_t k = 0u; k < g_glass_small_left.size(); ++k) {  // Dec 12 2026 (item 38): words 712-713
    if (now.w[712u + k] != 0u) g_glass_small_left[k].fetch_add(now.w[712u + k], std::memory_order_relaxed);
  }
  for (std::size_t k = 0u; k < g_glass_raster_counts.size(); ++k) {  // Dec 12 2026: words 437-439 (glass raster check)
    g_glass_raster_counts[k].fetch_add(now.w[437u + k], std::memory_order_relaxed);
  }
  if (now.w[336] != 0u || now.w[337] != 0u) {
    g_sun_words.store((static_cast<std::uint64_t>(now.w[337]) << 32u) | now.w[336], std::memory_order_relaxed);
  }
  if (now.w[334] != 0u) {
    // Dec 8 2026 (flicker): ~13 samples per pass made the scale wobble a few % every frame. The sums are gathered over
    // passes until 512 samples, then the scale moves 20 % of the way (log domain: exposure changes are ratios).
    static double sum_num = 0.0, sum_den = 0.0;
    static std::uint64_t sum_samples = 0u;
    float num = 0.f, den = 0.f;
    std::memcpy(&num, &now.w[330], 4u);
    std::memcpy(&den, &now.w[331], 4u);
    if (std::isfinite(num) && std::isfinite(den) && num >= 0.f && den >= 0.f) {
      sum_num += num;
      sum_den += den;
      sum_samples += now.w[334];
    }
    if (sum_samples >= 512u) {
      if (sum_den > 1e-6 && sum_num > 0.0) {
        const std::lock_guard lock(g_sun_mutex);
        // Fitted without the exposure (Dec 8 evening): the shader's sun term is multiplied by scale x exposure, so a
        // scene zone's exposure jump changes the sun's brightness at once, as it does the game's screen.
        const float exposure = g_exposure > 0.f ? g_exposure : 1.f;
        const float fit = std::clamp(static_cast<float>(sum_num / sum_den) / exposure, 1e-6f, 1e8f);
        if (g_sun_fits == 0u) g_sun_scale = fit;
        g_sun_scale = std::exp(std::log(g_sun_scale) * 0.8f + std::log(fit) * 0.2f);
        ++g_sun_fits;
      }
      sum_num = 0.0;
      sum_den = 0.0;
      sum_samples = 0u;
    }
    g_mat_samples.fetch_add(now.w[334], std::memory_order_relaxed);
  }
  p.wide_gap_max_mm = std::max(p.wide_gap_max_mm, now.w[326]);
  p.wide_left += now.w[327];
  g_spec_occ_traced.fetch_add(now.w[1], std::memory_order_relaxed);
  g_spec_occ_pixels.fetch_add(now.w[56], std::memory_order_relaxed);
  g_memory_shiny_skipped.fetch_add(now.w[78], std::memory_order_relaxed);
  g_mirror_first_rays.fetch_add(now.w[79], std::memory_order_relaxed);
  g_mirror_traced.fetch_add(now.w[1], std::memory_order_relaxed);
  for (std::size_t i = 0u; i < g_fill_motion.size(); ++i) {
    g_fill_motion[i].fetch_add(now.w[80u + i], std::memory_order_relaxed);
  }
  g_spec_occ_share.fetch_add(now.w[57], std::memory_order_relaxed);
  for (std::size_t i = 0u; i < g_gi_probe.size(); ++i) g_gi_probe[i].fetch_add(now.w[58u + i], std::memory_order_relaxed);
  for (std::size_t i = 0u; i < g_gi_stats.size(); ++i) g_gi_stats[i].fetch_add(now.w[66u + i], std::memory_order_relaxed);
  if (sc.frame_hist_count >= 3u) CheckPop(sc, sc.frame_hist[0], sc.frame_hist[1], sc.frame_hist[2], now);
  sc.frame_hist[0] = sc.frame_hist[1];
  sc.frame_hist[1] = sc.frame_hist[2];
  sc.frame_hist[2] = now;
  sc.frame_hist_count = std::min(sc.frame_hist_count + 1u, 3u);
}

float ReadPresetValue(const char* key, float fallback);  // below ([renodx-preset1] values)

// RtPocPassCopies (read at startup, default 0): keep the main pass's copies of the depth prepass's triangles
// as instances of their own (as before Dec 2).
[[nodiscard]] bool PassCopiesKept() {
  static const bool keep = ReadPresetValue("RtPocPassCopies", 0.f) >= 0.5f;
  return keep;
}

// Copies left out (under g_scene_mutex; the RTAO 5-s line): fills, prepass copies of a main-pass draw, other
// repeats of a placed static / moving mesh at the same matrix entry and index range.
struct PassCopyStats {
  std::uint64_t fills = 0u, prepass = 0u, static_copies = 0u, moving_copies = 0u;
};
PassCopyStats g_pass_copies;

// ---- AO ray probe (test builds, Dec 4 2026 night: the dark strip over the bedroom's framed picture) -----------
// dgi-refl-test.txt "aoprobe=x,y" (xegtao::g_rtao_probe_x / _y): the RTAO trace sends 64 extra rays from that screen
// spot each frame and records each closest hit (detroit_ao_rt ProbeRay); xegtao_runtime.cpp hands the block to
// NoteAoProbe 8 records later. The fills keep what each placed instance was (its draw), so the log names the objects.
// Lock order: g_scene_mutex, then g_ao_ray_probe_mutex (NoteAoProbe takes only the latter).
struct AoRayProbeInstance {
  std::uint32_t mesh = 0u;
  std::uint32_t vs_hash = 0u;
  std::uint32_t triangles = 0u;
  std::uint32_t object = 0u;  // the draw's object index
  std::uint8_t state = 0u;    // StateFlags
  std::uint8_t kind = 0u;     // bit 0 moving, 1 cloth in the camera's view (no object matrix), 2 character
                              // shader, 3 skinning output, 4 known (from this fill's draw)
};
struct AoRayProbeObject {
  AoRayProbeInstance info;
  std::uint32_t rays = 0u;        // rays whose closest hit it was
  std::uint32_t remembered = 0u;  // ... on a remembered copy
  std::uint32_t front = 0u;       // ... on a front face
  std::uint32_t not_opaque = 0u;  // ... on an instance without the opaque bit (alpha-tested: AO still hits it)
  double darkening = 0.0;         // sum of each ray's darkening (1 at the ray's start, 0 at the radius)
  double t_sum = 0.0;
  float nearest = 1e9f;
  std::array<float, 3> origin = {};  // the object's origin in the traced view (last seen)
};
struct AoRayProbeWindow {
  std::uint32_t frames = 0u, rays = 0u, misses = 0u, moving_dropped = 0u, fill_unknown = 0u;
  double darkening = 0.0;
  std::uint32_t pixel = 0u, mask = 0u;
  float view_z = 0.f, near_t = 0.f, radius = 0.f, moving_near_t = 0.f;
  std::array<float, 3> point = {}, normal = {};
  std::unordered_map<std::uint64_t, AoRayProbeObject> objects;  // key: mesh id, + 1 << 32 for remembered copies
};
std::mutex g_ao_ray_probe_mutex;
std::vector<std::pair<std::uint32_t, std::vector<AoRayProbeInstance>>> g_ao_ray_probe_fills;  // last 16 fills
AoRayProbeWindow g_ao_ray_probe_window;

[[nodiscard]] bool AoRayProbeOn() {
#ifdef DETROIT_TEST_TOOLS
  namespace xegtao = renodx::games::detroitbecomehuman::dlss::xegtao;
  return xegtao::g_rtao_probe_x.load(std::memory_order_relaxed) >= 0.f;
#else
  return false;
#endif
}

void NoteAoRayProbeFill(std::uint32_t fill, std::vector<AoRayProbeInstance>&& instances) {
  std::lock_guard lock(g_ao_ray_probe_mutex);
  if (g_ao_ray_probe_fills.size() >= 16u) g_ao_ray_probe_fills.erase(g_ao_ray_probe_fills.begin());
  g_ao_ray_probe_fills.emplace_back(fill, std::move(instances));
}

// Under g_scene_mutex, from the vkQueueSubmit hook: this frame's draws (the pool) become the
// instances of `slot_index`, whose top-level build the game's command buffer is about to run.
// Fill phase timers (Dec 8 2026, speed work: the submit hook cost ~21 ms per frame in a heavy scene; µs, summed).
std::atomic<std::uint64_t> g_fill_count{0u}, g_fill_us_total{0u}, g_fill_us_resolve{0u}, g_fill_us_pre{0u},
    g_fill_us_loop{0u}, g_fill_us_post{0u}, g_fill_us_material{0u};
struct FillTimer {
  std::int64_t start = NowUs();
  ~FillTimer() {
    g_fill_us_total.fetch_add(static_cast<std::uint64_t>(NowUs() - start), std::memory_order_relaxed);
    g_fill_count.fetch_add(1u, std::memory_order_relaxed);
  }
};

