// The ray-traced reflection pass, test-build diagnostics, scene-built checks.
// Part of rt_poc.cpp: included at its original place inside it (rebuild Phase 2, Dec 11 2026: the code
// was moved unchanged, in the same order; not a standalone header).

// ---- Ray-traced reflections (RtPoc=4) -----------------------------------------------------------
// Every frame: draws are kept per command buffer. When the game submits the command buffer that
// holds its SSR pass, all draws submitted since the last one become that frame's instances
// (vkQueueSubmit hook, below); meshes seen for the first time are built in DGI's own command
// buffer, submitted just before the game's. Recorded into the game's command buffer at the SSR
// pass (RecordReflectionScene, from sssr_runtime.cpp): refits of the moving meshes, the instance
// transforms from the game's matrices, and the top-level build, right before the trace.
constexpr std::uint32_t kSceneSlots = 4u;
// 8192 (4096 before the ghost scenery): placed instances (up to ~2,600 seen) plus ghosts.
constexpr std::uint32_t kInstanceCapacity = 8192u;
// RTAO history (Dec 2): texels of the per-slot motion-vector copy (detroit_rt_scene_motion kMaxTexels; 8 MB).
constexpr std::uint32_t kMotionMaxTexels = 1u << 21u;
// Ghost scenery (detroit_rt_scene_ghosts.glsli): static objects kept in the scene after they leave
// the view. Must match the shader's kGhostCells / kGhostIds.
constexpr std::uint32_t kGhostCells = 32768u;  // detroit_rt_scene_ghosts.glsli (16384 until the off-screen work)
constexpr std::uint32_t kGhostIds = 16384u;   // mesh ids with an alive-table entry
// A ghost stays this many fills (~10 min) after its object was last placed. It was 3600 (~2 min)
// until Dec 1: looking down for two minutes, the scenery then popped out object by object.
constexpr std::uint32_t kGhostLifetimeFills = 18000u;
// ... once seen at the same spot in ReflectionGhostMinStable() fills (RtPocGhostMinStable; 30 until the
// Dec 1 off-screen work, 10 now).
// The table: 8 counters (32 bytes, detroit_rt_scene_ghosts.glsli RtGhostState; 4 until Dec 1), the
// entries, then per mesh id the last fill that placed it (placed_fill).
constexpr std::uint64_t kGhostCounterBytes = 32u;
// ... then (ghost budget, Dec 1) per mesh id its radius, per entry an "in last frame" bit, the importance
// histograms (2 x 64) and 4 budget words (detroit_rt_scene_ghosts.glsli). The radius array is written
// when meshes are built (detroit_rt_scene_bounds) and survives the table's clears.
constexpr std::uint64_t kGhostRadiusOffset = kGhostCounterBytes + static_cast<std::uint64_t>(kGhostCells) * 64u
                                             + static_cast<std::uint64_t>(kGhostIds) * 4u;
constexpr std::uint64_t kGhostRadiusBytes = static_cast<std::uint64_t>(kGhostIds) * 4u;
constexpr std::uint64_t kGhostBudgetBytes = static_cast<std::uint64_t>(kGhostCells) / 32u * 4u + 128u * 4u + 16u;
// ... then (same-spot copies, Dec 1 after the cost-limit test) per fill parity the spots of the placed static
// objects (16384 keys) and of the remembered objects (32768 x key + newest last fill;
// detroit_rt_scene_ghosts.glsli spot_placed / spot_ghost). The budget pass clears them as it goes.
constexpr std::uint64_t kGhostSpotBytes = 2u * 16384u * 4u + 2u * 32768u * 8u;
// ... then (since the box, Dec 1) per mesh id its object-space box (centre, half diagonal; vec4), written by
// detroit_rt_scene_bounds with the radius and, like it, never cleared with the table.
constexpr std::uint64_t kGhostBoxOffset = kGhostRadiusOffset + kGhostRadiusBytes + kGhostBudgetBytes + kGhostSpotBytes;
constexpr std::uint64_t kGhostBoxBytes = static_cast<std::uint64_t>(kGhostIds) * 16u;
static_assert(kGhostBoxOffset % 16u == 0u);
// ... then (Dec 8 2026) per mesh id the last fill that appended it as a ghost (ghost_used_fill), copied to the readback
// buffer at each SSR pass for EvictLeastUsed; never cleared with the table.
constexpr std::uint64_t kGhostUsedOffset = kGhostBoxOffset + kGhostBoxBytes;
constexpr std::uint64_t kGhostUsedBytes = static_cast<std::uint64_t>(kGhostIds) * 4u;
// ... then (Dec 8 2026, native RT step 1 hold) per hold slot an off-screen object's world matrix (3 rows) and the fill
// that wrote it (detroit_rt_scene_ghosts.glsli smap_hold): the game draws its shadow cascades on alternate frames, so an
// object is held where it was for the frames it is not drawn. Cleared once at the start.
constexpr std::uint32_t kSmapHoldSlots = 4096u;
constexpr std::uint64_t kSmapHoldOffset = kGhostUsedOffset + kGhostUsedBytes;
constexpr std::uint64_t kSmapHoldBytes = static_cast<std::uint64_t>(kSmapHoldSlots) * 64u;
static_assert(kSmapHoldOffset % 16u == 0u);
constexpr std::uint64_t kGhostStateBytes = kSmapHoldOffset + kSmapHoldBytes;
// The CPU side of the hold (FillScene, one thread): per object number its mesh, slot, last fill drawn with that mesh,
// and that draw (the held copy's structure, material and positions).
struct SmapHold {
  std::uint64_t mesh = 0u;
  std::uint32_t slot = 0u;
  std::uint64_t refreshed = 0u;    // the last fill it was drawn with its mesh
  std::uint64_t first_stored = 0u;  // the first fill its slot was really written (placed); 0 = not yet
  std::uint64_t stored = 0u;        // the last such fill
  DrawRecord record;
};
std::unordered_map<std::uint32_t, SmapHold> g_smap_holds;
std::vector<std::uint32_t> g_smap_free_slots;
constexpr std::uint64_t kSceneFrameBytes = 304u;  // RtSceneFrame (160 until the ghost budget; 176 until Dec 12 2026: + the remembered objects' exact camera)
// A dropped mesh is destroyed this many fills after it was marked dead in the alive table: every
// frame that could have placed it as a ghost has finished by then (each fill waits for its slot's
// previous frame, and there are kSceneSlots slots).
constexpr std::uint64_t kRetireFills = kSceneSlots + 2u;
constexpr std::uint64_t kStructureChunkBytes = 32ull << 20u;
// Structures (320 MB before Dec 1 ghost test 1: the pools sat at the eviction trigger all the time,
// and each burst dropped the off-screen meshes the ghosts use). 576 MB until the Dec 1 re-sync
// test: the club level still sat at the trigger (~458 MB, ~5,500 meshes) and dropped 128-1,400
// meshes per 5 s, the ghost-only ones first; looking back at them meant 1,600 rebuilds in 5 s (a
// rare flicker of the floor when looking up). Video memory then: 5.3-5.6 of 6.8 GB allowed. The pool
// grows in chunks, so this is a limit, not a reservation.
constexpr std::uint64_t kMaxSceneBytes = 896ull << 20u;
constexpr std::uint64_t kIndexChunkBytes = 16ull << 20u;
// DGI's clamped index copies (96 MB before Dec 1, then 160): ~17 % of the structures' size.
constexpr std::uint64_t kMaxIndexBytes = 224ull << 20u;
// Least-recently-used meshes are dropped above this share of a cap, down to the lower one.
constexpr std::uint64_t kEvictAbovePercent = 80u;
// Down to 75 % (65 % before), at most 128 per fill (512 before): small batches, so a burst never drops
// a whole room's worth of off-screen meshes (and their ghosts) at once.
constexpr std::uint64_t kEvictToPercent = 75u;
constexpr std::size_t kMaxEvictionsPerFill = 128u;
constexpr std::uint32_t kMaxBuildsPerFill = 50u;
constexpr std::size_t kMaxRefitsPerFill = 1024u;
constexpr std::uint64_t kBuildScratchBytes = 32ull << 20u;
// Moving meshes: rebuilt in place (not only refit) when first used after creation, when another
// object's positions reach them, or every kRebuildAfterFills fills; refits go to the oldest first.
constexpr std::size_t kMaxRebuildsPerFill = 48u;
constexpr std::uint64_t kRebuildAfterFills = 120u;
constexpr std::uint64_t kMovingDecayFills = 60u;  // a "moving" index range goes back to static
constexpr std::size_t kMaxPoolRecords = 12000u;   // about 3 frames of main-view draws
constexpr std::uint32_t kBuildRing = 3u;

// GPU memory carved into blocks (first fit; a freed block merges with its free neighbours), so a
// single mesh can be dropped. Test 7: clearing the whole scene when it was full made the
// street's reflections flicker every time the camera turned.
struct PoolChunk {
  GpuBuffer buffer;
  VkDeviceSize base = 0u;                       // first aligned byte inside the buffer
  std::uint64_t bytes = 0u;                     // the buffer's size (0: released, see ReleaseEmptyChunks)
  std::map<std::uint64_t, std::uint64_t> free;  // offset from base -> size
};

struct Block {
  std::uint32_t chunk = UINT32_MAX;
  std::uint64_t offset = 0u;
  std::uint64_t size = 0u;
};

struct BlockPool {
  std::vector<PoolChunk> chunks;
  VkBufferUsageFlags usage = 0u;
  std::uint64_t chunk_bytes = 0u;
  std::uint64_t cap = 0u;
  // Video-memory budget (Dec 5 2026, review Worth 8; UpdatePoolBudget): new chunks only up to grow_limit, and least
  // used meshes are dropped above kEvictAbovePercent of evict_limit. Both are cap while the game has room.
  std::uint64_t grow_limit = UINT64_MAX;
  std::uint64_t evict_limit = UINT64_MAX;
  std::uint64_t alignment = 256u;
  std::uint64_t used = 0u;      // bytes in blocks handed out
  std::uint64_t reserved = 0u;  // bytes in chunks
  const char* what = "";
};

[[nodiscard]] bool PoolAllocate(VkDevice device, BlockPool& pool, std::uint64_t size, Block* out) {
  size = AlignUp(std::max<std::uint64_t>(size, 1u), pool.alignment);
  const auto take = [&pool, size, out](std::uint32_t c) {
    auto& free = pool.chunks[c].free;
    for (auto it = free.begin(); it != free.end(); ++it) {
      if (it->second < size) continue;
      const std::uint64_t offset = it->first;
      const std::uint64_t left = it->second - size;
      free.erase(it);
      if (left != 0u) free.emplace(offset + size, left);
      *out = {c, offset, size};
      pool.used += size;
      return true;
    }
    return false;
  };
  for (std::uint32_t c = 0u; c < pool.chunks.size(); ++c) {
    if (take(c)) return true;
  }
  const std::uint64_t bytes = std::max<std::uint64_t>(pool.chunk_bytes, size + pool.alignment);
  if (pool.reserved + bytes > std::min(pool.cap, pool.grow_limit)) return false;
  PoolChunk chunk;
  if (!CreateGpuBuffer(device, bytes, pool.usage, false, &chunk.buffer, pool.what)) return false;
  chunk.base = AlignUp(chunk.buffer.address, pool.alignment) - chunk.buffer.address;
  chunk.bytes = bytes;
  chunk.free.emplace(0u, (bytes - chunk.base) / pool.alignment * pool.alignment);
  pool.reserved += bytes;
  // A released chunk's slot is used again (blocks name their chunk by index, so indexes never move).
  for (std::uint32_t c = 0u; c < pool.chunks.size(); ++c) {
    if (pool.chunks[c].bytes == 0u) {
      pool.chunks[c] = std::move(chunk);
      return take(c);
    }
  }
  pool.chunks.push_back(std::move(chunk));
  return take(static_cast<std::uint32_t>(pool.chunks.size() - 1u));
}

void PoolFree(BlockPool& pool, Block& block) {
  if (block.chunk >= pool.chunks.size() || block.size == 0u) return;
  auto& free = pool.chunks[block.chunk].free;
  std::uint64_t offset = block.offset;
  std::uint64_t size = block.size;
  if (const auto next = free.find(offset + size); next != free.end()) {
    size += next->second;
    free.erase(next);
  }
  if (auto after = free.lower_bound(offset); after != free.begin()) {
    const auto previous = std::prev(after);
    if (previous->first + previous->second == offset) {
      offset = previous->first;
      size += previous->second;
      free.erase(previous);
    }
  }
  free.emplace(offset, size);
  pool.used -= block.size;
  block = {};
}

void PoolDestroy(VkDevice device, BlockPool& pool) {
  for (auto& chunk : pool.chunks) DestroyBuffer(device, &chunk.buffer);
  pool.chunks.clear();
  pool.used = 0u;
  pool.reserved = 0u;
}

[[nodiscard]] VkDeviceAddress BlockAddress(const BlockPool& pool, const Block& block) {
  const auto& chunk = pool.chunks[block.chunk];
  return chunk.buffer.address + chunk.base + block.offset;
}

// See-through leaves (Dec 8 2026): a placed draw's table entry (detroit_rt_reflect.glsli LeafPasses): x/y the UV of
// index 0, z/w the mesh's 32-bit index copy; then the material index, the UV stride, PipelineInfo::leaf_bits and the
// threshold's bits. False (entry left 0, the instance opaque) without a cut-out test or an addressable UV buffer.
std::mutex g_leaf_set_mutex;
std::uint64_t g_leaf_set = 0u;     // the game's bindless set of the last fill with leaf entries (g_leaf_set_mutex)
std::uint64_t g_leaf_layout = 0u;  // ... its layout
std::atomic<std::uint64_t> g_leaf_other_set{0u};  // leaf draws left opaque: another set than the fill's (log)
std::atomic<std::uint64_t> g_leaf_instances{0u};   // placed instances with an entry (log)
std::atomic<std::uint64_t> g_leaf_pool_draws{0u};    // Dec 8 2026: this fill's leaf draws in the pool (log)
std::atomic<std::uint64_t> g_leaf_pool_sets{0u};     // ... the different sets they use (log)
std::atomic<std::uint64_t> g_leaf_chosen_draws{0u};  // ... of them with the chosen set (log)
std::atomic<std::uint64_t> g_leaf_tries{0u};         // leaf draws that reached placement (new or dropped copy) (log)
std::atomic<std::uint64_t> g_leaf_no_index_copy{0u}; // ... with no index copy of their mesh (log)
std::atomic<std::uint64_t> g_leaf_no_uv{0u};         // ... with no UV buffer or stride (log)
std::atomic<std::uint64_t> g_leaf_guarded{0u};       // ... left opaque by the bounds (Dec 8 2026) (log)
std::uint64_t g_leaf_frame = 0u;  // the newest frame with leaf draws in this fill (under g_scene_mutex; Dec 8 2026)
std::atomic<std::uint64_t> g_leaf_unaddressable{0u};  // ... left opaque: the UV buffer has no address (log)
std::atomic<std::uint64_t> g_leaf_fills{0u};
std::atomic<std::uint64_t> g_leaf_set_changes{0u};  // the set differed from the last fill's (log)

[[nodiscard]] bool LeafEntry(VkDevice device, const DrawRecord& r, VkDeviceAddress index_copy,
                             std::uint64_t layout_counts, std::array<std::uint32_t, 16>* entry);

struct MaterialSource;
struct SceneBlas {
  VkAccelerationStructureKHR handle = VK_NULL_HANDLE;
  // Native RT step 2: where this mesh's base colour came from last (main view); its shadow-map instances use it.
  std::uint32_t material_albedo_bits = 0u;
  std::uint64_t material_uv_buffer = 0u;
  std::uint64_t material_uv_offset = 0u;
  std::uint32_t material_uv_stride = 0u;
  std::uint32_t material_index = 0u;
  // Dec 10 2026 (flicker review): the last fill whose draws confirmed material_index still names this texture word.
  std::uint64_t material_verified = 0u;
  // Dec 11 2026 (Wider Culling flicker): the bound set the material above was taken under (its numbers are valid there).
  std::uint64_t material_set = 0u;
  std::uint64_t material_set_serial = 0u;
  std::uint32_t tex_cache_slot = 0u;  // Dec 11 2026 (S2): this mesh's slot in the texture-number cache (0 = none yet)  // Dec 11 2026: that set's allocation serial (a reused handle is another set)
  // Dec 11 2026: the game's object number (S_MESH_OBJECT, the GI scene zone) of this mesh's draw in the fill that set
  // material_set; multi = several objects drew this mesh in that fill (then none is reused).
  std::uint32_t material_object = 0u;
  std::uint64_t material_object_fill = 0u;
  bool material_object_multi = false;
  std::array<float, 2> material_uv_scale = {1.f, 1.f};
  std::array<std::uint32_t, 8> material_brdf_row = {};  // Dec 10 2026 (RtPocBrdf)
  // Dec 11 2026 (Wider Culling flicker, two frames in a row binding the last present's set): this mesh's material and
  // object number as its main-view draw had them under ITS OWN set (alt_set) in fill alt_fill, whichever set was bound
  // then; a later fill binding exactly alt_set (the "last present's" set) can use them.
  std::uint64_t alt_set = 0u;
  std::uint64_t alt_fill = 0u;
  std::uint32_t alt_albedo_bits = 0u;
  std::uint64_t alt_uv_buffer = 0u;
  std::uint64_t alt_uv_offset = 0u;
  std::uint32_t alt_uv_stride = 0u;
  std::uint32_t alt_material = 0u;
  std::array<float, 2> alt_uv_scale = {1.f, 1.f};
  std::array<std::uint32_t, 8> alt_brdf_row = {};
  std::uint32_t alt_object = 0u;
  bool alt_object_multi = false;
  // Dec 13 2026 (the pops of the author's Eden Club plays: last / last / this frames with no material at all on the second
  // "last" one): the alt_* of the fill BEFORE the current one. A fill's own draws replace alt_* (their set) before the
  // same record checks it, so a fill binding the last present's set could never use the alt_* its previous fill saved
  // for exactly that set; it reads this copy instead.
  std::uint64_t prev_alt_set = 0u;
  std::uint64_t prev_alt_fill = 0u;
  std::uint32_t prev_alt_albedo_bits = 0u;
  std::uint64_t prev_alt_uv_buffer = 0u;
  std::uint64_t prev_alt_uv_offset = 0u;
  std::uint32_t prev_alt_uv_stride = 0u;
  std::uint32_t prev_alt_material = 0u;
  std::array<float, 2> prev_alt_uv_scale = {1.f, 1.f};
  std::array<std::uint32_t, 8> prev_alt_brdf_row = {};
  std::uint32_t prev_alt_object = 0u;
  bool prev_alt_object_multi = false;
  VkDeviceAddress address = 0u;
  BlasJob job;  // geometry (fixed device addresses), for the build and the refits
  bool dynamic = false;
  bool built = false;
  bool alive = true;
  MeshKey key = {};
  Block storage;        // in the structure pool
  Block indices;        // DGI's clamped index copy, in the index pool
  std::uint64_t last_used = 0u;    // the last fill that placed an instance of it
  std::uint8_t slot_refs = 0u;     // slots whose current instances point at it (bit per slot)
  std::uint32_t build_context = UINT32_MAX;  // the build ring entry that last built or refit it
  std::uint64_t build_serial = 0u;           // ... and that entry's submit number then
  // Moving meshes: which object's positions it holds, when it was last built (BUILD) and refit.
  std::uint64_t identity = 0u;
  std::uint64_t built_fill = 0u;
  std::uint64_t last_refit_fill = 0u;
  bool needs_rebuild = false;
  // Dropped (evicted) but not destroyed yet: marked dead in the ghost alive table at retire_fill,
  // destroyed kRetireFills later (RetireBlas, DestroyRetired).
  bool retiring = false;
  std::uint64_t retire_fill = 0u;
  bool compacted = false;  // copied into a compacted structure (static meshes, Dec 1)
  // The draw it was made from (Dec 4 2026 night, the AO ray probe's names for remembered copies).
  std::uint32_t vs_hash = 0u;
  std::uint8_t state = 0u;  // StateFlags
  // Remembered copies cast RT sun shadows (Dec 7 2026): placed without alpha testing at least once, and never with it.
  // Dec 8 2026: counts instead (saturating), solid when placed without alpha testing at least 4 times as often as with it:
  // Detroit fades trees between levels of detail with a dithered (alpha-tested) draw, so a trunk seen fading once was
  // never solid again and cast no shadow once off screen (the author: tree shadows popped in and out as the camera turned).
  std::uint16_t seen_opaque = 0u;
  std::uint16_t seen_alpha = 0u;
};

// Index ranges drawn from skinning-output buffers: "moving" once their vertex offsets change from
// one frame to the next with the same number of objects (characters skinned into a ring). Props
// in the same buffers keep their offsets and stay static (test 7: half the street was "moving").
struct RangeMotion {
  std::vector<std::uint64_t> previous;
  std::uint64_t previous_fill = 0u;
  std::uint64_t last_change_fill = 0u;
  bool moving = false;
};

// Items 27, 28, 32 (Dec 12 2026, root C): the drifting-camera workarounds only for fills without the exact view (1, the
// default) or always (0, test builds' "ghostrules=0"). g_last_fill_ghost_exact: the last fill's choice (RT AO).
std::atomic<bool> g_ghost_rules_live{true};
std::atomic<bool> g_last_fill_ghost_exact{false};

struct SceneSlot {
  GpuBuffer instances;  // host-visible: kInstanceCapacity VkAccelerationStructureInstanceKHR
  GpuBuffer jobs;       // host-visible: header (count, capacity) + one job per instance
  GpuBuffer frame;      // host-visible: RtSceneFrame (camera, fill number, ghost settings), set 2 b5
  // Refits by distance (Dec 1 review R1): per instance, a moving instance's distance from the camera
  // (metres; -1 unknown), written by the instance pass (set 2 b9), read at this slot's next fill
  // (host-visible, cached), with the moving mesh id of each instance of that fill.
  GpuBuffer distances;
  // RTAO history (Dec 2): the game's motion vectors of the frame that filled this slot (set 2 b10; header +
  // half2 per texel, detroit_rt_scene_motion), read by the next frame's RTAO history pass.
  GpuBuffer motion;
  std::vector<std::uint32_t> movers;
  std::uint64_t movers_fill = 0u;  // the fill that wrote `movers`
  // The RT pass's camera at its SSR pass (RecordReflectionScene), written into `frame` at the fill.
  std::array<float, 16> camera_inv_view = {};
  std::array<float, 16> camera_view = {};
  bool camera_valid = false;
  // Its last SSR-pass record has the ghost passes: they make every free instance slot inactive on
  // the GPU before the top-level build, so the CPU need not (FillScene).
  bool ghost_passes = false;
  // DGI's own texture array (item 23, Dec 12 2026, texture_mirror.inl): this fill's translation table (set 2 b12,
  // host-visible, kTexMapWords words) and the generation each element of this slot's b11 holds.
  GpuBuffer texmap;
  std::vector<std::uint16_t> mirror_written;
  // Root cause C (Dec 12 2026, band-aid items 27, 28, 32): this fill stored and placed its remembered objects with the
  // game's exact view, so they sit where their objects are drawn and the three workarounds for a drifting camera (the
  // append's wide check, RT AO leaving them out, the sun shadows' 25 cm gap) are not needed for it.
  bool ghost_exact = false;
  GpuBuffer tlas_storage;
  GpuBuffer tlas_scratch;
  VkAccelerationStructureKHR tlas = VK_NULL_HANDLE;
  VkDescriptorSet set = VK_NULL_HANDLE;
  std::vector<std::uint32_t> ids;  // structures its current instances point at
  std::uint32_t width = 0u;
  std::uint32_t height = 0u;
  bool initialised = false;  // every instance written once (inactive ones point at a real structure)
  // Signalled when the game's submit that last used this slot has finished (an empty submit with
  // this fence follows it), so the CPU never rewrites instances the GPU still reads.
  VkFence fence = VK_NULL_HANDLE;
  // The game's bindless set (and layout) the trace recorded with this slot binds as set 4 (Dec 8 2026): the fill writes
  // leaf / material entries for this set only.
  std::uint64_t leaf_set = 0u;
  std::uint64_t leaf_layout = 0u;
  // Dec 9 2026: the cut-out set bound as set 5 (the set most leaf cut-out draws use; = leaf_set when none): the fill
  // writes leaf entries for this set.
  std::uint64_t cut_set = 0u;
  std::uint64_t cut_layout = 0u;
  bool fence_used = false;
  // Instance slots that may be active from this slot's last fill (the CPU's count, or all of them
  // when the ghost passes ran): a fill without the ghost passes makes these inactive again.
  std::uint32_t last_count = kInstanceCapacity;
  // The SSR pass that last recorded this slot (Scene::frame after it, low 32 bits) and the camera
  // check of that frame (NoteCameraCheck kind, 99 unknown): the pop finder's labels.
  std::uint32_t record = 0u;
  std::uint32_t camera_kind = 99u;
  // That frame's camera disagreed with the game's by this much (kinds 1 and 2; metres, radians): the
  // ghost passes widen their duplicate check by it and store nothing (FillScene, words 1, 6 and 7).
  float camera_off_move = 0.f;
  float camera_off_turn = 0.f;
  // That frame's camera was a held jump (g_camera_held_last): RTAO does not trace this scene (Dec 4 2026).
  bool camera_held = false;
  // A top-level build has been recorded for this slot at least once (RecordSceneUpdate), and the record
  // it was last recorded for (RTAO, Dec 2: the scene it traces must be a finished frame's).
  bool tlas_built = false;
  // RTAO history (Dec 2): the record whose SSR pass copied its motion vectors into `motion` (0 = none).
  std::uint32_t motion_record = 0u;
  std::uint32_t update_record = 0u;
};

// One-frame pop finder (detroit_rt_common.glsli kRtFrameStats): the trace counts per SSR pass (words
// 8 on of the colour memory counters), copied with that pass's ghost table counters into this
// slot's part of the readback buffer by the next SSR pass, and read at the slot's next fill.
// Dec 10 2026: the flicker probe's per-pixel state after the frame words (kRtProbeWords; never copied or cleared).
constexpr std::uint32_t kProbeWords = 393216u;  // 3 words a probe
// Dec 11 2026 (roadmap S2 'own the bytes', materials flicker): after the probe words, a per-mesh cache of the base colour's
// texture number (4 words a slot: slot, material number, word, texture number; never cleared). Slot 0 = none.
constexpr std::uint32_t kMeshTexSlots = 32768u;
constexpr std::uint32_t kMeshTexWords = kMeshTexSlots * 8u;  // 8 words per mesh since Dec 12 2026 (item 23: base colour, roughness, metal)
constexpr std::uint32_t kFrameStatsWords = 732u;  // 728-730 (Dec 13 2026): NaN / Inf written by the reflection / glass / RT GI passes; 731 spare;  // 724-726 (Dec 13 2026): word 718 split (no cache slot / never written / another word); 727 spare;  // 718-723 (Dec 13 2026): DGI texture-array drops by cause (cache miss, slot free, reassigned, not live 2 / 3 / 4+ frames);  // 714-717 (Dec 12 2026, item 23): DGI's texture array: fresh reads stored, remembered reads through it, dropped (texture gone), no DGI slot;  // 712-713 (Dec 12 2026): small glass left out (refractive / other);  // 704-711 (Dec 12 2026): the glass pass's sizes; 440-703 (Dec 12 2026): the scene depth check;  // 436 (Dec 11 2026): memlearn samples;  // 428-435 (Dec 11 2026): material reads out of bounds by source;  // 424-426 (Dec 11 2026): hitibl hits asking / held by a probe / coverage x 255; 423 probe hits that came back; 405-422 probe scene kinds; 373-404 probe reason changes; 363-372 the glass flicker probe (Dec 10)  // 359-362 the last material-word failure (Dec 10)  // 353-358 lamps at hits (Dec 10); 348-352 rays behind the camera (Dec 9); 328-335: native RT step 2 (Dec 8 2026); 340-344 bound checks,
                                                   // 345-347 leaf test tested / kept / passed (Dec 9)
// was 328  // kRtFrameStatsWords (52 until the distance map, 84 until the tiles, 212 until Dec 4 night, 280 until the moving split)
constexpr std::uint32_t kFrameTileWords = 84u;     // kRtFrameTileWords: kFrameTileStride per screen tile from here (Dec 4 2026)
constexpr std::uint32_t kFrameTileStride = 15u;    // kRtFrameTileStride (8 until Dec 4 night, 12 until the moving split)
constexpr std::uint32_t kFramePyramidWord = 324u;  // kRtFramePyramidWord: the colour pyramid's smallest level x 4096
constexpr std::uint32_t kFrameRegionWords = kFrameStatsWords + 8u;  // + the ghost table's 8 counters
constexpr std::uint64_t kReadbackFrameOffset = 64u;                 // bytes: after the 16 memory / ghost words
// ... then per slot its frame region, then (Dec 8 2026) the ghost table's ghost_used_fill (kGhostIds words).
constexpr std::uint64_t kReadbackGhostUsedOffset =
    kReadbackFrameOffset + static_cast<std::uint64_t>(kSceneSlots) * kFrameRegionWords * 4u;
constexpr std::uint32_t kPopTiles = 16u;                            // 4 x 4 screen tiles
constexpr double kPopShare = 0.12;  // a tile's reflection differs this much from both neighbours

// What one fill put into the scene (for the pop lines), by SSR pass number.
struct FillInfo {
  std::uint32_t record = 0u;
  std::uint32_t placed = 0u;   // instances placed
  std::uint32_t built = 0u;    // new meshes built
  std::uint32_t dropped = 0u;  // meshes dropped (least used)
  std::uint32_t rebuilt = 0u;  // moving meshes rebuilt
  std::uint32_t camera = 99u;  // camera check kind
  // Dec 4 2026 night (every fourth frame while walking, a moving mesh's share of a tile jumps for one frame):
  std::uint32_t slot = 99u;         // the scene slot this fill wrote
  std::uint32_t refit = 0u;         // moving meshes refit
  std::uint32_t moving = 0u;        // moving instances placed; of them, structures that this fill:
  std::uint32_t moving_new = 0u;    // first built (positions maybe from before the game's skinning)
  std::uint32_t moving_other = 0u;  // refit or rebuilt with another object's positions
  std::uint32_t moving_stale = 0u;  // left with earlier positions
  std::uint32_t moving_out = 0u;    // left out by the test switch (dgi-refl-test.txt "movers=")
};

struct FrameSample {
  std::array<std::uint32_t, kFrameRegionWords> w = {};  // w[0]: the SSR pass's number
};

// One placed instance of a fill, before the fill writes them sorted by `flags` (FillScene).
struct PendingInstance {
  VkAccelerationStructureInstanceKHR instance = {};
  std::uint64_t matrix = 0u;  // the job's matrix address (0: keep the CPU's transform)
  std::uint32_t flags = 0u;   // bit 31: static ghost candidate; bits 0-23: mesh id
  std::uint32_t mover = 0u;   // a moving mesh's id (refits by distance, review R1); 0 otherwise
  std::uint32_t dyn_id = 0u;  // any moving mesh's id (with or without an object matrix; Dec 4 2026 night); 0 otherwise
  std::uint32_t record = UINT32_MAX;  // its draw in g_pool (the AO ray probe, test builds)
  std::uint32_t mesh = 0u;            // its mesh id (sc.blas)
  // See-through leaves (Dec 8 2026): its table entry (detroit_rt_reflect.glsli LeafPasses; all 0: opaque). 16 words
  // since native RT step 2: word 11 the base colour texture (MaterialEntry), 12-15 the positions.
  std::array<std::uint32_t, 16> leaf = {};
  // RT glass smooth normals (Dec 9 2026): (address lo, hi, vertex count, 1) of the glass draw's normals, 0: none.
  std::array<std::uint32_t, 4> glass_normals = {};
  // Dec 10 2026: the instance's material row (after the glass normal rows): (UV scale u, v as float bits, 1 = valid, 0).
  std::array<std::uint32_t, 4> material_row = {};
  std::array<std::uint32_t, 8> brdf_row = {};  // Dec 10 2026 (RtPocBrdf): after the material rows (ParseBrdfRow + w)
};

// An unused instance slot: structure reference 0 makes it inactive (left out of the build).
[[nodiscard]] VkAccelerationStructureInstanceKHR InactiveInstance() {
  VkAccelerationStructureInstanceKHR inactive = {};
  inactive.transform.matrix[0][0] = 1.f;
  inactive.transform.matrix[1][1] = 1.f;
  inactive.transform.matrix[2][2] = 1.f;
  inactive.mask = 0u;
  inactive.accelerationStructureReference = 0u;
  return inactive;
}

// Moving meshes of one index range: which object (identity) each structure slot held last, and the
// fill that last placed it, so an object keeps its structure from frame to frame (FillScene).
struct DynamicRange {
  std::vector<std::uint64_t> identity;
  std::vector<std::uint64_t> used_fill;
};

// The pop finder's 5-s window.
struct PopWindow {
  std::uint64_t frames = 0u;    // SSR passes read
  std::uint64_t missing = 0u;   // passes never read (no RT trace that frame, or a fill skipped)
  std::uint64_t untraced = 0u;  // passes without a traced pixel
  std::uint64_t traced = 0u;    // traced pixels
  std::array<std::uint64_t, 6> outcome = {};  // first ray: screen, borrowed, memory, aimed, no colour, miss
  std::uint64_t ghost_hits = 0u;
  std::uint64_t near_hits = 0u;
  std::uint64_t moving_hits = 0u;  // first rays that ended on a moving mesh (character, cloth)
  std::uint64_t retraced = 0u;     // first rays traced again past a character
  std::uint64_t object_coloured = 0u;  // first rays coloured by the object colour (reason 47)
  std::uint64_t holes = 0u;     // first rays that stepped through a see-through hit (source check)
  std::uint64_t capped = 0u;    // first rays held to the highlight cap
  std::uint64_t budget_out = 0u;  // remembered objects the ghost budget left out (summed per pass)
  // Off-screen work (Dec 1): first rays coloured by surface colours, ghost entries waiting to be
  // remembered, surface colours written, fill camera rays without a hit (all summed per pass).
  std::uint64_t surface_coloured = 0u;
  std::uint64_t ghosts_waiting = 0u;
  std::uint64_t surface_written = 0u;
  std::uint64_t surface_missed = 0u;
  std::uint64_t map_coloured = 0u;  // first rays coloured by the sky and distance map (reason 49)
  std::uint64_t out_of_reach = 0u;  // remembered objects left out as out of reach (summed per pass)
  std::uint64_t copies_placed = 0u;  // remembered objects at the spot and size of a placed one (per pass)
  std::uint64_t copies_older = 0u;   // ... of a remembered one placed later (summed per pass)
  // The ghost append's wide check (frame words 325-327, Dec 4 2026 night): remembered entries tied to a placed
  // object of their mesh a few cm off (summed), the largest gap (mm), remembered objects appended within 50 cm of a
  // placed one of their mesh turned the same way (summed per pass).
  std::uint64_t wide_tied = 0u;
  std::uint32_t wide_gap_max_mm = 0u;
  std::uint64_t wide_left = 0u;
  std::uint64_t checked = 0u;   // passes compared with both neighbours
  std::uint64_t skipped = 0u;   // ... not compared: an F7 shot or F10 step had a switch off
  std::uint64_t pops = 0u;
  std::uint64_t alpha_pops = 0u;  // ... of which in the reflecting pixels (the rest: brightness only)
  std::uint32_t lines = 0u;     // pop lines logged
  double alpha_max = 0.0;       // the largest one-frame change that came back (share of the tile)
  std::uint32_t alpha_tile = 0u;
  double bright_max = 0.0;
  std::uint32_t bright_tile = 0u;
};

struct BuildContext {
  VkCommandBuffer command_buffer = VK_NULL_HANDLE;
  VkFence fence = VK_NULL_HANDLE;
  GpuBuffer scratch;
  VkQueryPool queries = VK_NULL_HANDLE;  // start / end timestamps of its last submit
  bool timed = false;
  std::uint64_t serial = 0u;  // submits so far
  // Compaction (Dec 1): the compacted sizes of the static meshes its last submit built, read back once
  // its fence has signalled (mesh id and its structure address then, to check it is still the same).
  VkQueryPool compact_queries = VK_NULL_HANDLE;
  std::vector<std::pair<std::uint32_t, VkDeviceAddress>> compact_ids;
};

// BLAS compaction (Dec 1; research: NVIDIA RTX best practices, Kickstart RT compacts static geometry):
// static meshes are built with ALLOW_COMPACTION, their compacted size is read back after the build,
// and they are copied into a structure of that size (about half: the PoC measured it in test 8). The
// old structure is destroyed once no frame can still use it. RtPocCompact=0 turns it off.
constexpr std::uint32_t kMaxCompactQueries = 256u;     // per build submit
constexpr std::size_t kMaxCompactsPerFill = 32u;
constexpr std::uint64_t kCompactWorthPercent = 90u;   // only when the compacted size is at most this share

[[nodiscard]] bool CompactionWanted() {
  static const bool on = [] {
    float value = 1.f;
    (void)ReadConfig("RtPocCompact", value);
    return value >= 0.5f;
  }();
  return on;
}

struct CompactCandidate {
  std::uint32_t id = 0u;
  VkDeviceAddress address = 0u;  // the structure the size was measured for
  VkDeviceSize size = 0u;        // its compacted size
};

// A structure replaced by its compacted copy: destroyed kRetireFills fills later, once the copy (in
// build context `context`, submit `serial`) has finished.
struct RetiredStructure {
  VkAccelerationStructureKHR handle = VK_NULL_HANDLE;
  Block storage;
  std::uint64_t fill = 0u;  // since this fill no frame can place it (counted from `switched`)
  std::uint32_t context = UINT32_MAX;
  std::uint64_t serial = 0u;
  // Compaction (source check, Dec 1): the ghost alive table still names this OLD structure until the
  // copy into the compacted one (`id`'s `new_address`, generation `gen`) has run on the GPU; frames
  // already queued read the table when they execute (Vulkan: a referenced structure must be valid
  // whenever the top level is used). `switched`: the table names the new one since `fill`.
  std::uint32_t id = 0u;
  VkDeviceAddress new_address = 0u;
  std::uint32_t gen = 0u;
  bool switched = false;
};

struct SceneStats {
  std::uint64_t ssr_records = 0u;      // SSR passes that recorded the scene
  std::uint64_t ssr_traced = 0u;       // ... of which handed the ray-traced trace a scene
  std::uint64_t submits = 0u;
  std::uint64_t submit_us = 0u;
  std::uint64_t fills = 0u;
  std::uint64_t fill_instances = 0u;
  std::uint64_t fill_records = 0u;
  std::uint64_t fill_duplicates = 0u;
  std::uint64_t fill_skipped_budget = 0u;
  std::uint64_t builds = 0u;
  std::uint64_t build_triangles = 0u;
  std::uint64_t builds_deferred = 0u;  // the build ring was busy
  std::uint64_t refits = 0u;
  std::uint64_t dynamic_created = 0u;
  std::uint64_t static_created = 0u;
  std::uint64_t slot_busy = 0u;       // fills skipped: the slot's last submit was still running
  std::uint64_t resets = 0u;
  std::uint64_t stale_skipped = 0u;    // records from frames before the previous one (not used)
  std::uint64_t stale_dropped = 0u;    // older records whose per-draw entry changed (dropped)
  std::uint64_t changed_kept = 0u;     // this frame's records whose entry changed (placed, never built from)
  std::uint64_t rebuilds = 0u;
  std::uint64_t identity_changed = 0u; // moving meshes that got another object's positions
  std::uint64_t refit_vertex_skip = 0u;
  std::uint64_t dynamic_stale = 0u;    // moving meshes placed without a refit or rebuild this fill
  std::uint64_t evictions = 0u;
  std::uint64_t evict_batch_max = 0u;  // the most meshes dropped in one fill
  std::uint64_t evicted_ghost_meshes = 0u;  // ... of them used by a remembered object in the last 64 fills (Dec 8 2026)
  // Ghost scenery, per fill (the count is the GPU's from a frame or two before): min / max ghosts,
  // and fills where placed + ghost objects fell by more than a quarter (from 200 or more).
  std::uint32_t ghost_min = 0u;
  std::uint32_t ghost_max = 0u;
  std::uint64_t ghost_samples = 0u;
  std::uint64_t scene_drops = 0u;
  std::uint32_t scene_change_max = 0u;  // the largest change of placed + ghost objects between two fills
  // The ghost table's own counters, sampled per fill (a frame or two late; a frame can be read twice
  // or missed): copies of on-screen objects ended, new entries, the largest origin move (um).
  std::uint64_t ghost_dups = 0u;
  std::uint32_t ghost_dups_max = 0u;
  std::uint64_t ghost_claims = 0u;
  std::uint32_t ghost_claims_max = 0u;
  std::uint32_t ghost_shift_max_um = 0u;
  std::uint32_t ghost_shift_fills_1mm = 0u;  // fills with a move of over 1 mm
  // Dec 1 review: placed static objects that found no ghost cell, older entries adopted (matrix
  // refreshed), and the most remembered objects skipped in one frame because their mesh was dropped.
  std::uint64_t ghost_store_failed = 0u;
  std::uint64_t ghost_adopted = 0u;
  std::uint32_t ghost_lost_max = 0u;
  // Source check (Dec 1): placed objects with a non-invertible matrix (left inactive), summed per fill.
  std::uint64_t ghost_singular = 0u;
  // Remembered objects that did not fit the instance capacity (kInstanceCapacity) with the placed ones,
  // summed per fill, and the fills that had any (Dec 1 review R3: they used to be dropped in thread order).
  std::uint64_t ghost_over_capacity = 0u;
  std::uint64_t ghost_over_capacity_fills = 0u;
  // Dec 1 test 6: fills whose camera disagreed with the game's (nothing stored, wider duplicate check).
  std::uint64_t uncertain_fills = 0u;
  // Moving-mesh identity test (per 5 s): matrix-drawn moving objects, and how many of them had the same
  // object number / matrix index in their index range in the previous fill.
  std::uint64_t identity_records = 0u;
  std::uint64_t identity_kept_object = 0u;
  std::uint64_t identity_kept_matrix = 0u;
  // Worth 9 probe (Dec 5 2026): the same with the object's skinned positions (buffer and offset) as its identity, and
  // records that took a second (or later) structure slot of their index range (several objects share the mesh).
  std::uint64_t identity_kept_positions = 0u;
  std::uint64_t identity_shared = 0u;
  // Worth 9 probe, the real check: moving structures placed in two fills in a row, and how many of them moved their
  // world origin more than 0.5 m between those fills (refit with another object's positions), largest move.
  std::uint64_t follow_compared = 0u;
  std::uint64_t follow_jumped = 0u;
  double follow_jump_max = 0.0;
  // BLAS compaction (static meshes): compacted, bytes before and after, skipped (not worth it).
  std::uint64_t compacted = 0u;
  std::uint64_t compact_before_bytes = 0u;
  std::uint64_t compact_after_bytes = 0u;
  std::uint64_t compact_skipped = 0u;
  std::uint64_t no_room = 0u;
  double build_gpu_ms = 0.0;  // DGI's build/refit command buffers, summed
  std::uint64_t build_gpu_count = 0u;
  std::uint64_t refits_capped = 0u;
  std::uint64_t refits_far_later = 0u;  // far moving meshes not refit or rebuilt this fill (review R1)
  std::uint64_t rejected = 0u;        // records whose geometry could not be used
  std::array<std::uint64_t, 6> rejected_why = {};  // RejectReason
  std::uint64_t resolved = 0u;          // records resolved again at submit
  std::uint64_t entries_changed = 0u;   // ... whose per-draw entry differed from the draw's time
  std::uint64_t entries_implausible = 0u;
  std::uint64_t slots_changed = 0u;     // ... whose positions (buffer or offset) differed
  std::uint64_t slot_fallback = 0u;     // ... whose slot is not in their set (dropped)
  std::uint64_t slot_missing = 0u;
  std::unordered_map<std::uint32_t, std::uint32_t> new_static_shaders;  // vertex shader -> new meshes
  std::uint64_t secondaries = 0u;
  std::uint64_t submit2 = 0u;
  std::uint64_t frames = 0u;
  std::uint32_t last_instances = 0u;
  std::uint32_t last_keys = 0u;
  std::uint64_t pool_records = 0u;  // records in the pool at the fills
  std::string last_depth_keys;      // the pool's most common depth targets at the last fill
};

struct Scene {
  bool ready = false;
  bool failed = false;
  VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
  VkDescriptorPool pool = VK_NULL_HANDLE;
  VkPipelineLayout layout = VK_NULL_HANDLE;  // game set 0, SSSR set 1, scene set 2
  VkDescriptorSetLayout layout_set0 = VK_NULL_HANDLE;
  VkDescriptorSetLayout layout_set1 = VK_NULL_HANDLE;
  VkPipeline instances_pipeline = VK_NULL_HANDLE;
  VkCommandPool command_pool = VK_NULL_HANDLE;
  std::uint32_t command_family = UINT32_MAX;
  std::array<SceneSlot, kSceneSlots> slots;
  std::array<BuildContext, kBuildRing> builds;
  std::uint32_t build_next = 0u;
  bool builds_ready = false;
  BlockPool structures;  // bottom-level structures
  BlockPool index_pool;  // DGI's clamped 32-bit copies of the meshes' indices
  std::vector<std::uint32_t> free_ids;
  std::uint64_t fill_serial = 0u;
  std::uint32_t no_room_fills = 0u;  // consecutive fills where new meshes found no room
  std::unordered_map<std::uint64_t, RangeMotion> ranges;
  VkPipelineLayout copy_layout = VK_NULL_HANDLE;
  VkPipeline copy_pipeline = VK_NULL_HANDLE;
  // Ghost budget (Dec 1): new static meshes' radius (same push-only layout), and whether the radius
  // array has been cleared once (in a build command buffer, before the first one is measured).
  VkPipeline bounds_pipeline = VK_NULL_HANDLE;
  bool ghost_radius_cleared = false;
  // Structure 0: one tiny triangle in DGI's own buffers, never destroyed. Inactive instances
  // (mask 0) point at it, so a top-level build never meets a freed structure, even right after a
  // reset.
  GpuBuffer placeholder_vertices;
  GpuBuffer placeholder_indices;
  GpuBuffer placeholder_storage;
  std::vector<SceneBlas> blas;
  std::unordered_map<MeshKey, std::uint32_t, MeshKeyHash> meshes;
  std::vector<std::uint32_t> refit;  // moving meshes of the latest fill, refit at the next SSR pass
  std::uint64_t frame = 0u;
  std::uint64_t fills = 0u;
  VkDeviceAddress fallback_reference = 0u;  // a built structure, for inactive instances
  std::uint32_t boost_fills = 0u;  // fills left with a bigger build budget (after a reset)
  // Slow frames (Dec 7 2026, bug watch: 10-15 s of 0.2-1.5 s frames in cutscenes with many cuts in new areas, while
  // the boost built up to 546 meshes per 5 s): the boosted budget only while frames are not already slow.
  std::uint64_t last_fill_ms = 0u;
  bool slow_frame = false;
  std::uint32_t boost_held = 0u;  // fills whose boost was held back by a slow frame (for the log)
  std::uint64_t tlas_scratch_size = 0u;
  SceneStats stats;
  std::uint64_t last_log_ms = 0u;
  // Colour memory of the RT reflection pass (set 2 bindings 3 and 4; detroit_rt_common.glsli): a
  // world-space hash grid of surface colours seen on screen, and its counters (cumulative, copied
  // to a host-visible buffer at each SSR pass; the 5-s log line shows the differences).
  GpuBuffer memory;
  GpuBuffer memory_stats;
  // 16 uints: the 8 memory counters, [8-15] the ghost table's 8 counters of a frame; then per scene
  // slot the pop finder's region (kReadbackFrameOffset, kFrameRegionWords).
  GpuBuffer memory_stats_readback;
  bool memory_stats_zeroed = false;
  std::array<std::uint32_t, 8> memory_stats_last = {};
  std::uint64_t memory_clears = 0u;
  // Ghost scenery (set 2 b6 ghost table, b7 alive table; detroit_rt_scene_ghosts.glsli).
  GpuBuffer ghost_state;  // device local: count + kGhostCells entries
  GpuBuffer alive;        // host visible: kGhostIds x uvec4 (address, generation, alive)
  // Object colours (set 2 b8, detroit_rt_common.glsli RtObjectColour): per mesh id, the running average
  // of its on-screen colour and the mesh generation it belongs to. Cleared at the first SSR pass.
  GpuBuffer object_colour;
  bool object_colour_cleared = false;
  std::vector<std::uint32_t> blas_gen;  // per mesh id: its alive-table generation
  bool ghost_state_cleared = false;
  VkPipeline ghost_clear_pipeline = VK_NULL_HANDLE;
  VkPipeline ghost_append_pipeline = VK_NULL_HANDLE;
  VkPipeline ghost_budget_pipeline = VK_NULL_HANDLE;  // not fatal: without it, no budget
  VkPipeline motion_pipeline = VK_NULL_HANDLE;  // RTAO history: the motion-vector copy (not fatal)
  std::vector<std::uint32_t> retiring;  // dropped meshes waiting for DestroyRetired
  std::uint64_t retiring_structure_bytes = 0u;
  std::uint64_t retiring_index_bytes = 0u;
  std::uint64_t retired_destroyed = 0u;  // since the last log line
  std::uint32_t ghost_scene_prev = 0u;  // placed + ghost objects at the previous fill (scene_drops)
  std::uint32_t placed_prev = 0u;       // the previous fill's placed instances
  // One-frame pop finder: what the recent fills did, the newest pass read, its two predecessors.
  std::array<FillInfo, 16> fill_info = {};
  std::uint32_t frame_read = 0u;
  std::array<FrameSample, 3> frame_hist = {};  // [0] three passes back, [1] two back, [2] the previous one
  std::uint32_t frame_hist_count = 0u;
  PopWindow pops;
  // FillScene's working sets, kept between fills so they are not allocated again every frame.
  std::vector<PendingInstance> fill_pending;
  // Refits by distance (review R1): per mesh id, its distance from the camera (m) at its last placement
  // that the GPU measured, and the fill that placed it.
  std::vector<std::pair<float, std::uint64_t>> mover_distance;
  std::unordered_map<std::uint64_t, std::size_t> fill_placed;  // place -> its index in fill_pending
  std::unordered_set<std::uint32_t> fill_refit_seen;
  std::unordered_set<std::uint32_t> fill_building;
  std::unordered_map<std::uint32_t, std::uint32_t> fill_moving_kind;  // moving mesh id -> this fill's kind (Dec 4 night)
  // RTAO test 3 (Dec 2): this fill's static places (matrix entry + index range), see FillScene.
  std::unordered_set<std::uint64_t> fill_static_places;
  std::unordered_map<std::uint64_t, std::uint64_t> fill_newest;
  std::unordered_map<std::uint64_t, std::pair<const std::uint8_t*, std::uint64_t>> resolve_mapped;
  std::unordered_map<std::uint64_t, std::optional<BufferRange>> resolve_slots;
  std::unordered_map<std::uint64_t, bool> resolve_skin;
  // Moving meshes: per index range, which object each structure slot holds (DynamicRange).
  std::unordered_map<std::uint64_t, DynamicRange> dynamic_ranges;
  // Game buffers destroyed since the last fill (HookDestroyBuffer): meshes keyed by them are dropped.
  // Per buffer, the meshes built from it (checked against the mesh's key when used).
  std::unordered_map<std::uint64_t, std::vector<std::uint32_t>> buffer_meshes;
  std::uint64_t destroyed_buffer_meshes = 0u;  // moving meshes retired for them, since the last log line
  std::uint64_t destroyed_buffer_unkeyed = 0u;  // static meshes un-keyed (kept for ghosts), since the last log line
  // Moving-mesh identity test: (index range, object number) and (index range, matrix index) of this
  // and the last fill.
  std::unordered_set<std::uint64_t> identity_now_object;
  std::unordered_set<std::uint64_t> identity_now_matrix;
  std::unordered_set<std::uint64_t> identity_last_object;
  std::unordered_set<std::uint64_t> identity_last_matrix;
  std::unordered_set<std::uint64_t> identity_now_positions;
  std::unordered_set<std::uint64_t> identity_last_positions;
  std::unordered_map<std::uint32_t, std::array<float, 3>> mover_origin;  // Worth 9 probe: per structure, last fill
  std::uint64_t mover_origin_fill = 0u;
  // Compaction: measured meshes waiting for their copy, and replaced structures waiting to be destroyed.
  std::vector<CompactCandidate> compact_ready;
  std::vector<RetiredStructure> retired_structures;
};

// Colour memory cells (16 bytes each); must match kMemoryCells in detroit_rt_common.glsli.
constexpr std::uint64_t kMemoryCells = 1ull << 22u;  // 64 MB (2^20 until Dec 1)
constexpr std::uint64_t kMemoryStatsCount = 8u;
// Set: clear the colour memory at the next SSR pass (start, camera space restarts, after a why map).
std::atomic<bool> g_memory_reset{true};
// Set: clear the object and surface colours (and the sky and distance map) at the next SSR pass (Dec 4 2026: a
// test build's "shiny=" change, so colours learned under the other rule do not linger).
std::atomic<bool> g_object_colour_reset{false};
std::atomic<bool> g_memory_live{true};  // false for the F7 set's "no memory" shot (lookups off)
std::atomic<bool> g_memory_fill_live{true};  // false during an F7 set (the screen shows test variants)
std::atomic<bool> g_ghosts_live{true};  // false for the F7 set's "no remembered scenery" shot
std::atomic<bool> g_memory_sharp_live{true};  // false for the F7 set's "old memory" shot
std::atomic<bool> g_see_through_live{true};   // false for the F7 set's "old characters" shot
std::atomic<bool> g_old_cells_live{false};    // true for the F7 set's "old cells" shot
std::atomic<bool> g_object_colour_live{true}; // false for the F7 set's "no object colours" shot
std::atomic<bool> g_holes_live{true};         // false for the F7 set's "no see-through" shot
std::atomic<bool> g_cap_live{true};           // false for the F7 set's "no highlight cap" shot
std::atomic<bool> g_ghost_budget_live{true};  // false for the F7 set's "no ghost budget" shot
// Cost-driven ghost budget (Dec 1, after URTI docs/JOURNAL.md v67: "every 30 frames, -15 % if the rebuild
// exceeds the target by 10 %, +8 % under 75 % of the target"; URTI measures its geometry rebuild, we the
// reflection pass, target RtPocGhostCostMs). kGhostCells = no limit. NoteTraceTime adjusts it. Default 0 (off)
// since the cost-limit test (Dec 1 12:16): the pass also holds the scene update and the trace of what is on
// screen (12 ms+ in the penthouse with no ghosts at all), so the budget sat at its floor and only removed
// off-screen data (colour missing ~1 % -> ~10 %) for ~3 fps; URTI times only what its budget controls.
constexpr std::uint32_t kGhostBudgetMin = 500u;
std::atomic<std::uint32_t> g_ghost_budget_dynamic{kGhostCells};
std::atomic<std::uint32_t> g_ghosts_last{0u};  // ghosts appended in the latest frame read back
// The budget the GPU got in the latest fill (FillScene): the set one, or the room left in the instance
// capacity when that is smaller (Dec 1 review R3); 0 = none.
std::atomic<std::uint32_t> g_ghost_budget_effective{0u};
constexpr std::uint32_t kGhostCapacityMargin = 64u;  // instance slots kept free of ghosts
void ResetGhostBudgetAfterLoad() { g_ghost_budget_dynamic.store(kGhostCells, std::memory_order_relaxed); }
// The sky and distance map is cleared at the next SSR pass after a mission load (Kamski test, Dec 1: it was
// never cleared, so the white menus' "sky" stayed in the first ~20 s of a mission).
std::atomic<bool> g_distance_map_reset{false};
void RequestDistanceMapResetAfterLoad() { g_distance_map_reset.store(true, std::memory_order_release); }
std::atomic<bool> g_near_live{true};          // false for the F7 set's "near hits" shot (5 cm rule off)
std::atomic<bool> g_surface_live{true};       // false for the F7 set's "no surface colours" shot
std::atomic<bool> g_distance_live{true};      // false for the F7 set's "no distance map" shot
std::atomic<bool> g_long_rays_live{false};    // true for the F7 set's "long rays" shot (range x 2.5)
std::atomic<bool> g_copies_keep_live{false};  // true for the F7 set's "with same-spot copies" shot
// World draws (and other draws) into depth targets other than the main view's, which the capture leaves
// out (OutsideMainView): shadow maps and the like. Off-screen work: do they carry objects we could use?
std::atomic<std::uint64_t> g_offview_world_draws{0u};
std::atomic<std::uint64_t> g_offview_other_draws{0u};
std::atomic<std::uint64_t> g_offview_last_key{0u};  // the last such world draw's depth target (w << 32 | h)
// Time budget (RtPocBudgetMs, URTI's refl_ms): 0 full quality, 1 no extra hops, 2 range x 0.75,
// 3 range x 0.5 (NoteTraceTime regulates it).
std::atomic<int> g_budget_level{0};
// F10 test key: the current test step (rt_poc.hpp ReflectionTestStep); 0 = everything on.
std::atomic<int> g_test_step{0};
// Set: clear the ghost table at the next SSR pass (the RT world space restarted).
std::atomic<bool> g_ghost_reset{false};
// The game's reflection resets seen by the RT pass's denoiser (NoteGameReflectionReset), per 5 s:
// restarted (real camera jump), kept with the camera's motion known, kept with it unknown, and the
// largest real move / turn at those frames.
std::atomic<std::uint32_t> g_game_resets_used{0u};
std::atomic<std::uint32_t> g_game_resets_late{0u};   // restarted when the jump was confirmed later (Dec 4 night)
// Camera switches (Dec 4 2026 night, the author: after a Ctrl switch "the reflections are incorrect for a second before
// fixing"; the log showed hundreds of new meshes per switch, 50 built per fill): a held camera jump (NoteCameraJumpHeld)
// gives the next fills the bigger build budget a scene reset gets (5x for 12 fills), so the new view's meshes are in
// the scene within a few frames. Test builds' dgi-refl-test.txt "cutboost=0" turns it off.
std::atomic<bool> g_cut_boost_request{false};
std::atomic<bool> g_cut_boost_live{true};
std::atomic<std::uint32_t> g_cut_boosts{0u};  // for the log
constexpr std::uint32_t kCutBoostFills = 12u;
// A fill this long after the previous one is a slow frame: no boosted build budget for it (Dec 7 2026).
constexpr std::uint64_t kSlowFillGapMs = 60u;
std::atomic<bool> g_late_cut_reset_live{true};       // "cutlate=" (test builds), on by default
std::atomic<std::uint32_t> g_game_resets_ignored{0u};
std::atomic<std::uint32_t> g_game_resets_unknown{0u};
std::atomic<std::uint32_t> g_game_reset_move_max_um{0u};
std::atomic<std::uint32_t> g_game_reset_turn_max_mdeg{0u};
// The matched camera against the predicted one (NoteCameraCheck), per 5 s: frames by kind, and the
// largest offsets of the matches that did not agree (kinds 1 and 2; 0.01 cm and 0.001 deg).
std::atomic<std::uint32_t> g_camera_check_kinds[8] = {};  // kind 7: the frame's own snapshot (item 22, Dec 12 2026)
std::atomic<std::uint32_t> g_camera_check_move_max{0u};
std::atomic<std::uint32_t> g_camera_check_turn_max{0u};
std::atomic<std::uint32_t> g_camera_check_run_max{0u};  // the longest run of predicted frames
std::atomic<std::uint32_t> g_camera_kind_last{99u};     // the latest frame's kind (the pop finder)
// The latest frame's disagreement between the chained camera and the game's (kinds 1 and 2 only, else
// 0): metres and radians. Such a frame's camera may be off by that much (RecordReflectionScene).
std::atomic<float> g_camera_off_move_last{0.f};
std::atomic<float> g_camera_off_turn_last{0.f};
// The latest frame's camera is a held jump (Dec 4 2026, ssr_capture.hpp jump_held): the game's camera was far
// from the chained one and the jump waits a frame to be confirmed, so at a real cut (Ctrl camera switch) this
// frame's camera is still the old one. RTAO traces nothing with it (WriteAoParams).
std::atomic<bool> g_camera_held_last{false};

// ---- Test-build diagnostics (Dec 4 2026, the author: "for the next test, can you make sure we have detailed logging to
// catch as much issues as we can"; rt_poc.hpp NoteStateChange / NoteSwitchEvent). Nothing runs outside the test
// builds. Lock order: g_diag_mutex is taken last (never held while taking g_scene_mutex or another lock).
struct DiagStateTrack {
  int last = -1;
  std::uint64_t since_ms = 0u;
  std::uint32_t logged_window = 0u;      // "state:" lines this 5-s window (at most kDiagStateLines)
  std::uint32_t suppressed_window = 0u;  // changes past that, for the overview line
  std::uint32_t changes_window = 0u;
};
constexpr std::uint32_t kDiagStateLines = 12u;
std::mutex g_diag_mutex;
std::array<DiagStateTrack, static_cast<std::size_t>(DiagState::kCount)> g_diag_states;
std::atomic<int> g_diag_state_fast[static_cast<std::size_t>(DiagState::kCount)] = {-1, -1, -1, -1};
// Camera switch reports (under g_diag_mutex; g_switch_open read without it first).
// Camera switches: 8 SSR passes; RT settings changes (Reflections Shown, RT GI / RTAO / shadows on or off): 20.
constexpr int kSwitchReportFrames = 8;
constexpr int kSettingsReportFrames = 20;
constexpr std::size_t kSwitchReportMaxChars = 12000u;
std::atomic<bool> g_switch_open{false};
std::uint32_t g_switch_id = 0u;
int g_switch_frame = 0;
int g_switch_frames_target = kSwitchReportFrames;
const char* g_switch_label = "camera switch";
std::uint64_t g_switch_start_ms = 0u;
std::string g_switch_text;
// The support pass: frames by path (rt_poc.hpp NoteSupportFrame), refusals.
std::atomic<std::uint32_t> g_support_frames[4] = {0u, 0u, 0u, 0u};
std::atomic<std::uint32_t> g_support_refused{0u};
// RT GI in the composite: history kept / restarted by reason (0-4), on this frame's image / an earlier one, on but no
// image (NoteGiFrame, NoteGiMissing).
std::atomic<std::uint32_t> g_gi_history_by[5] = {0u, 0u, 0u, 0u, 0u};
std::atomic<std::uint32_t> g_gi_image_new{0u}, g_gi_image_reused{0u}, g_gi_missing{0u};
std::uint64_t g_gi_last_image_tick = 0u;  // under g_diag_mutex

std::mutex g_scene_mutex;  // the scene, the pool and the SSR command buffers
Scene g_scene;
std::vector<DrawRecord> g_pool;
std::vector<std::uint64_t> g_pool_seq;
std::uint64_t g_submit_seq = 0u;
std::unordered_map<std::uint64_t, std::uint32_t> g_ssr_cbs;  // command buffer -> scene slot
// g_ssr_cbs has its own lock (taken inside g_scene_mutex where both are needed): resetting a command
// buffer no longer waits for a fill, which holds g_scene_mutex for milliseconds (Dec 1 review).
std::mutex g_ssr_cbs_mutex;
// RTAO (Dec 2). The game's AO pass runs on the async compute queue (family 2; RTAO test 1), in an earlier
// submit than the SSR pass that builds the scene on the graphics queue. RTAO therefore traces the last
// FINISHED scene (the previous frame's, built at its SSR pass), with its rays moved from this frame's view
// into that frame's (rt_poc TakeAoScene). The compute queue's AO waits for this frame's depth prepass on the
// graphics queue (a semaphore), whose signal covers all earlier graphics work: last frame's top-level build.
// The last scene filled and built at an SSR pass (under g_scene_mutex):
struct LastScene {
  bool valid = false;
  std::uint32_t slot = 0u;
  std::uint32_t record = 0u;
  std::uint64_t epoch = 0u;           // g_world_epoch when it was filled
  std::array<float, 16> view = {};    // its camera, RT world -> its view (column-major)
  std::uint64_t fill_ms = 0u;         // SteadyNowMs() of its fill (Dec 4 2026: RTAO takes no older scene)
};
LastScene g_last_scene;
// Restarts of the RT world space (RequestReflectionGhostReset): matrices of two epochs do not combine.
std::atomic<std::uint64_t> g_world_epoch{1u};
// The AO pass's command buffer -> where its submit writes the frame's view -> scene view matrix (under
// g_ssr_cbs_mutex, cleared when the command buffer is begun again).
struct AoParams {
  void* params = nullptr;  // 64 bytes in the AO pass's host-visible parameters: rows 0-2, then uvec4 info
  bool history = true;     // the RTAO history's camera step too (false: RT sun shadows, Dec 2: the scene step only)
  std::uint32_t slot = 0u;
  std::uint32_t record = 0u;
  std::uint64_t epoch = 0u;
  std::array<float, 16> view = {};
  bool scene_held = false;  // the traced scene's camera was a held jump (SceneSlot::camera_held)
  bool this_frame = false;  // RT sun shadows (Dec 12 2026, root cause D): the scene is this frame's (info.z = 1)
};
std::unordered_map<std::uint64_t, AoParams> g_ao_param_cbs;

// Moving meshes are refit and rebuilt IN PLACE at the SSR pass (graphics queue), while this frame's RTAO pass (compute
// queue, submitted earlier) may still trace the last scene, which holds the same structures (Dec 2 code review Fix 8;
// Vulkan: a structure must not be written while a ray query reads it; a likely cause of MMU faults). Dec 5 2026:
// after the game's AO submit our hook signals a binary semaphore on the compute queue (its signal covers everything
// submitted earlier on that queue), and our next build submit waits for it before it writes any structure. The game's
// AO submit only waits for semaphores signalled before it (RTAO probe 4: "a wait never seen signalled in 0 frames"), so
// the wait cannot deadlock. A signal that no build consumed is consumed before the next one (binary semaphore rule).
// Dec 5 overnight review: a binary semaphore must also be unsignalled when its next signal EXECUTES, so a build that
// waits on "AO done" signals "build done", and the next "AO done" signal first waits for that (the GPU has then passed
// the build's wait). Neither chain can deadlock: each wait's signal was submitted before it.
VkSemaphore g_ao_done_semaphore = VK_NULL_HANDLE;     // made on first use, under g_ao_done_mutex
VkSemaphore g_build_done_semaphore = VK_NULL_HANDLE;  // signalled by a build that waited on g_ao_done_semaphore
std::mutex g_ao_done_mutex;
std::atomic<bool> g_ao_done_pending{false};     // a signal was submitted and no wait has taken it yet
std::atomic<bool> g_build_done_pending{false};  // the same for g_build_done_semaphore
thread_local bool t_submit_has_ao = false;   // this vkQueueSubmit holds an RTAO pass (OnSubmit)

// After a successful submit holding the game's AO pass, on its queue (ours to use inside the hook).
void AoDoneSignal(VkQueue queue) {
  const VkDevice device = g_device.load(std::memory_order_acquire);
  if (device == VK_NULL_HANDLE || g_vk.create_semaphore == nullptr || g_vk.queue_submit == nullptr) return;
  const std::lock_guard lock(g_ao_done_mutex);
  VkSemaphoreCreateInfo info = {};
  info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
  if (g_ao_done_semaphore == VK_NULL_HANDLE
      && g_vk.create_semaphore(device, &info, nullptr, &g_ao_done_semaphore) != VK_SUCCESS) {
    g_ao_done_semaphore = VK_NULL_HANDLE;
    return;
  }
  if (g_build_done_semaphore == VK_NULL_HANDLE
      && g_vk.create_semaphore(device, &info, nullptr, &g_build_done_semaphore) != VK_SUCCESS) {
    g_build_done_semaphore = VK_NULL_HANDLE;
    return;
  }
  // Batch 0 waits for what must be over before "AO done" may be signalled again (a binary semaphore must be unsignalled
  // when its signal executes, Dec 5 2026 overnight review): a signal no build waited for (taken here), and the last
  // build that did wait (its "build done" signal follows its wait, so the GPU has passed that wait). Batch 1 signals.
  const bool consume = g_ao_done_pending.exchange(false, std::memory_order_acq_rel);
  const bool after_build = g_build_done_pending.exchange(false, std::memory_order_acq_rel);
  const std::array<VkPipelineStageFlags, 2> stages = {VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                                      VK_PIPELINE_STAGE_ALL_COMMANDS_BIT};
  std::array<VkSemaphore, 2> waits = {};
  std::uint32_t wait_count = 0u;
  if (consume) waits[wait_count++] = g_ao_done_semaphore;
  if (after_build) waits[wait_count++] = g_build_done_semaphore;
  std::array<VkSubmitInfo, 2> batches = {};
  for (auto& b : batches) b.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  batches[0].waitSemaphoreCount = wait_count;
  batches[0].pWaitSemaphores = waits.data();
  batches[0].pWaitDstStageMask = stages.data();
  batches[1].signalSemaphoreCount = 1u;
  batches[1].pSignalSemaphores = &g_ao_done_semaphore;
  const VkSubmitInfo* first = wait_count != 0u ? &batches[0] : &batches[1];
  const std::uint32_t count = wait_count != 0u ? 2u : 1u;
  if (g_vk.queue_submit(queue, count, first, VK_NULL_HANDLE) == VK_SUCCESS) {
    g_ao_done_pending.store(true, std::memory_order_release);
  } else {
    // Nothing was submitted: the waits were not taken.
    if (consume) g_ao_done_pending.store(true, std::memory_order_release);
    if (after_build) g_build_done_pending.store(true, std::memory_order_release);
  }
}

// ---- Scene built (RT review 1, Dec 9 2026) -------------------------------------------------------------------------
// Nothing on the GPU made RTAO (compute queue) wait for the top-level build of the scene it traces (recorded in the
// game's graphics command buffer at its SSR pass); safety rested on the game's AO waiting for this frame's depth
// prepass, probed in steady play only. Now, per scene slot, one binary semaphore: after the graphics submit that holds
// a filled slot, an empty submit on that queue signals it (first consuming the earlier signal, as AoDoneSignal). The
// game's submit holding an RTAO / RT sun shadow pass gets one more wait on its slot's semaphore (compute shader stage)
// and signals it again in the same batch, so it stays signalled for the next user. Each wait therefore always has
// exactly one signal before it. g_built_mutex is held across every submit that waits on or signals these semaphores, so
// two queues never submit waits for the same signal at once. A pass whose scene's signal is not submitted yet (or in a
// submit we cannot patch) traces nothing that frame (counted).
// Lock order: g_built_mutex is never taken while g_scene_mutex is held (AoSceneBuilt reads the atomics only); it may be
// held across a submit whose layers below take g_scene_mutex.
struct SceneBuilt {
  std::atomic<VkSemaphore> semaphore{VK_NULL_HANDLE};  // written once under g_built_mutex
  std::atomic<bool> pending{false};       // a signal was submitted (stays true: every wait re-signals)
  std::atomic<std::uint32_t> record{0u};  // the slot record whose build that signal follows
};
std::mutex g_built_mutex;
std::array<SceneBuilt, kSceneSlots> g_scene_built;
std::atomic<std::uint64_t> g_ao_not_built{0u};       // passes not traced: the scene's build signal not submitted yet
std::atomic<std::uint64_t> g_ao_not_patchable{0u};   // ... the game's submit could not get the wait (vkQueueSubmit2 /
                                                     //     an unknown pNext struct)
std::atomic<std::uint64_t> g_ao_built_waits{0u};     // game submits that got the wait
std::atomic<std::uint64_t> g_built_signals{0u};      // build signals submitted
std::atomic<std::uint64_t> g_built_signal_failed{0u};
thread_local bool t_submit_patchable = false;  // set by HookQueueSubmit before OnSubmit: the waits can be appended
thread_local std::uint32_t t_filled_record = 0u;  // the record of the slot OnSubmit filled (BuiltSignal)
thread_local std::vector<std::pair<std::uint64_t, std::uint32_t>> t_ao_waits;  // (command buffer, slot) to wait for

// After the game's submit that holds the filled slot (next to FenceSlot), on its queue.
void BuiltSignal(VkQueue queue, std::int32_t slot_index, std::uint32_t record) {
  if (slot_index < 0 || static_cast<std::uint32_t>(slot_index) >= kSceneSlots) return;
  const VkDevice device = g_device.load(std::memory_order_acquire);
  if (device == VK_NULL_HANDLE || g_vk.create_semaphore == nullptr || g_vk.queue_submit == nullptr) return;
  const std::lock_guard lock(g_built_mutex);
  auto& b = g_scene_built[static_cast<std::uint32_t>(slot_index)];
  VkSemaphore semaphore = b.semaphore.load(std::memory_order_acquire);
  if (semaphore == VK_NULL_HANDLE) {
    VkSemaphoreCreateInfo info = {};
    info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    if (g_vk.create_semaphore(device, &info, nullptr, &semaphore) != VK_SUCCESS || semaphore == VK_NULL_HANDLE) {
      g_built_signal_failed.fetch_add(1u, std::memory_order_relaxed);
      return;
    }
    b.semaphore.store(semaphore, std::memory_order_release);
  }
  // Batch 0 takes the earlier signal (a binary semaphore must be unsignalled when its next signal executes); batch 1
  // signals once everything before it on this queue, the build included, is done.
  const bool pending = b.pending.load(std::memory_order_acquire);
  const VkPipelineStageFlags stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
  std::array<VkSubmitInfo, 2> batches = {};
  for (auto& batch : batches) batch.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  batches[0].waitSemaphoreCount = 1u;
  batches[0].pWaitSemaphores = &semaphore;
  batches[0].pWaitDstStageMask = &stage;
  batches[1].signalSemaphoreCount = 1u;
  batches[1].pSignalSemaphores = &semaphore;
  const VkSubmitInfo* first = pending ? &batches[0] : &batches[1];
  const std::uint32_t count = pending ? 2u : 1u;
  if (g_vk.queue_submit(queue, count, first, VK_NULL_HANDLE) == VK_SUCCESS) {
    b.record.store(record, std::memory_order_release);
    b.pending.store(true, std::memory_order_release);
    g_built_signals.fetch_add(1u, std::memory_order_relaxed);
  } else {
    g_built_signal_failed.fetch_add(1u, std::memory_order_relaxed);  // nothing submitted: the state is as before
  }
}

// Whether the pass of this slot / record may trace (its build's signal is submitted) and the submit can carry the wait.
// Records the wait for HookQueueSubmit. Called under g_scene_mutex: atomics only (see the lock order above). Once a slot's
// signal is pending it stays pending, so the wait added later always has a signal before it.
[[nodiscard]] bool AoSceneBuilt(std::uint64_t command_buffer, const AoParams& entry) {
  if (!t_submit_patchable) {
    g_ao_not_patchable.fetch_add(1u, std::memory_order_relaxed);
    return false;
  }
  if (entry.slot >= kSceneSlots) return false;
  const auto& b = g_scene_built[entry.slot];
  if (!b.pending.load(std::memory_order_acquire) || b.record.load(std::memory_order_acquire) != entry.record
      || b.semaphore.load(std::memory_order_acquire) == VK_NULL_HANDLE) {
    g_ao_not_built.fetch_add(1u, std::memory_order_relaxed);
    return false;
  }
  t_ao_waits.emplace_back(command_buffer, entry.slot);
  return true;
}
// RTAO at camera cuts (Dec 4 2026; test builds' dgi-refl-test.txt "aocut=0" turns it off): no trace with a held
// jump's camera (that frame's, or the traced scene's), and the history restarts at a confirmed jump.
std::atomic<bool> g_ao_cut_skip_live{true};
// RTAO traces no scene older than this (Dec 4 2026: with RT reflections turned off nothing fills the scene, and
// the last one stayed in use for minutes, from wherever the camera was then).
constexpr std::uint64_t kAoSceneMaxAgeMs = 250u;
// (kAoParamsBytes: rt_poc.hpp, 128 since the RTAO history, Dec 2.)
// RTAO history (Dec 2): the camera of the last AO pass whose submit knew its camera (under g_scene_mutex), so
// the next one can move its pixels into that frame's view (detroit_ao_rt_history).
struct PrevAoView {
  bool valid = false;
  std::uint64_t epoch = 0u;
  std::array<float, 16> view = {};  // RT world -> that frame's view (column-major)
};
PrevAoView g_prev_ao_view;
struct AoStats {
  std::uint64_t taken = 0u, no_scene = 0u, written = 0u, stale_at_submit = 0u, no_camera = 0u;
  std::uint64_t history_written = 0u;  // submits that got the step to the previous AO frame's view
  double move_sum_m = 0.0, move_max_m = 0.0;  // how far the camera moved between the scene and the frame
  // Camera cuts (Dec 4 2026): frames not traced (held jump, or the scene's own camera was one), history
  // restarts at a confirmed jump; last finished scenes too old to trace (RT reflections turned off).
  std::uint64_t cut_trace_skipped = 0u, cut_history_dropped = 0u, scene_too_old = 0u;
};
AoStats g_ao_stats;  // under g_scene_mutex; logged and reset every 5 s
std::uint64_t g_motion_copies = 0u;
// RT specular occlusion (Dec 2): traced pixels, pixels it dimmed, their dimmed share x 255 (summed; logged and
// cleared with the "RT shadows:" line).
std::atomic<std::uint64_t> g_spec_occ_traced{0u}, g_spec_occ_pixels{0u}, g_spec_occ_share{0u};
// Memory fill samples left out as mostly reflection (Dec 4 2026, frame word 78; logged and cleared with the
// "colour memory" line).
std::atomic<std::uint64_t> g_memory_shiny_skipped{0u};
// First rays whose hit is marked mostly reflection (frame word 79), and first rays traced (word 1), for its share.
std::atomic<std::uint64_t> g_mirror_first_rays{0u}, g_mirror_traced{0u};
// Memory fill pixels on static surfaces by their motion (Dec 4 2026, frame words 80-83: under 0.25, 0.25-1, 1-4, 4+
// pixels of the SSR pass per frame; logged and cleared with the "colour memory" line), for rule 5's cut-off.
std::array<std::atomic<std::uint64_t>, 4> g_fill_motion{};
// RT GI probe (Dec 2): frame words 58-65 summed (logged and cleared with the "RT shadows:" line).
std::array<std::atomic<std::uint64_t>, 8> g_gi_probe{};
// RT GI (Dec 2): frame words 66-70 summed, and its GPU time (us) per traced frame (logged and cleared with the
// "RT shadows:" line).
std::array<std::atomic<std::uint64_t>, 12> g_gi_stats{};
std::atomic<std::uint64_t> g_gi_time_us{0u}, g_gi_time_samples{0u};  // RTAO history, under g_scene_mutex: motion-vector copies recorded (log)
std::atomic<std::uint64_t> g_secondaries_seen{0u};  // secondary command buffers executed (log)
std::atomic<std::uint64_t> g_submit2_seen{0u};      // vkQueueSubmit2 calls (log)

