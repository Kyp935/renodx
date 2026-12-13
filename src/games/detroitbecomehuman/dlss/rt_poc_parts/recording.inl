// Per-thread recording state, draw records, the cubemap probe's draws, cubemap aiming.
// Part of rt_poc.cpp: included at its original place inside it (rebuild Phase 2, Dec 11 2026: the code
// was moved unchanged, in the same order; not a standalone header).

// ---- Per-thread recording state ---------------------------------------------------------------
struct CbRecords;

struct ThreadState {
  std::uint64_t command_buffer = 0u;
  // In-shader glass (Dec 12 2026): the twin bound in this command buffer (its extended layout and DGI's set), bound
  // again before each draw (the game's own set binds must not leave set 7 disturbed); 0 = the game's own pipeline.
  std::uint64_t glass_twin_layout = 0u;
  std::uint64_t glass_twin_set = 0u;
  std::shared_ptr<CbRecords> list;  // RtPoc=4: this command buffer's draws
  std::uint64_t set0 = 0u;
  std::uint64_t set1 = 0u;
  std::uint64_t set2 = 0u;            // S_PASS's set
  std::uint32_t pass_dynamic = 0u;    // its dynamic offset
  bool pass_known = false;
  std::uint64_t per_draw_dynamic = 0u;
  std::uint8_t per_draw_source = 0u;  // 0 none, 1 from the layout, 2 candidates checked by content
  std::array<std::uint32_t, 8> candidates = {};
  std::uint32_t candidate_count = 0u;
  PipelineInfo pipe;
  std::uint64_t index_buffer = 0u;
  std::uint64_t index_offset = 0u;
  std::uint32_t index_size = 0u;
  // See-through leaves (Dec 8 2026): the bound vertex buffers (bindings 0-7) and whether set 1 is the game's bindless
  // set with the compute stage (its pipeline layout's set 1 is g_leaf_set_layout).
  std::array<std::uint64_t, 8> vertex_buffers = {};
  std::array<std::uint64_t, 8> vertex_offsets = {};
  std::array<std::uint32_t, 8> vertex_strides = {};
  bool set1_leaf = false;
  std::uint64_t set1_layout = 0u;  // that layout (see-through leaves)
  std::uint64_t depth_key = 0u;
  std::uint64_t viewport_key = 0u;  // viewport 0's size (secondaries never see the render pass)
  // Native RT step 1 (Dec 8 2026): the shadow pass's camera, read once per S_PASS set / dynamic offset.
  std::uint64_t shadow_pass_set2 = 0u;
  std::uint32_t shadow_pass_dynamic = 0xFFFFFFFFu;
  bool shadow_pass_ok = false;       // an orthographic pass with a usable _mInvView
  bool shadow_pass_perspective = false;  // Dec 9 2026: a perspective off-screen camera (lamp shadow views)
  float shadow_pass_scale = 0.f;     // |_mViewProj x axis|: larger = a finer cascade (0 for perspective passes)
  std::array<float, 16> shadow_pass_inv_view = {};
  bool recording_shadow = false;     // AddRecord is recording a shadow-pass draw
  std::uint64_t published_set = 0u;  // the bindless set this command buffer last published as the frame's (Dec 8)
  // Dec 9 2026: main-view draws counted for published_set since the last flush, and that set's layout, dynamic offsets
  // and allocation serial when counting began (FlushFrameSetCount).
  std::uint32_t published_count = 0u;
  std::uint64_t published_layout = 0u;
  std::uint64_t published_serial = 0u;
  std::array<std::uint32_t, 16> published_offsets = {};
  bool set1_full = false;  // Dec 9 2026: set1's layout has the GI bindings (else a cut-out layout, or none)
  // The same counting for the cut-out set (draws with a leaf cut-out; any bindless layout): set 5 of the leaf trace.
  std::uint64_t cut_published_set = 0u;
  std::uint32_t cut_published_count = 0u;
  // Dec 13 2026 (RT code skim, bug 8): the present each count started in. Counts under 16 were dropped at the state's
  // reset; they are now flushed then, and added to THEIR present's entry (a late flush must not count as this one's).
  std::uint64_t published_frame = 0u;
  std::uint64_t cut_published_frame = 0u;
  std::uint64_t nogi_published_frame = 0u;
  std::uint64_t cut_published_layout = 0u;
  std::uint64_t cut_published_serial = 0u;
  std::array<std::uint32_t, 16> cut_published_offsets = {};
  // Dec 10 2026: the same for main-view entry draws whose layout lacks the GI bindings (g_nogi_set).
  std::uint64_t nogi_published_set = 0u;
  std::uint32_t nogi_published_count = 0u;
  std::uint64_t nogi_published_layout = 0u;
  std::uint64_t nogi_published_serial = 0u;
  std::array<std::uint32_t, 16> nogi_published_offsets = {};
  std::array<std::uint32_t, 16> set1_offsets = {};  // the game's dynamic offsets of set 1 at its last bind (Dec 8)
  std::uint64_t main_view_key = 0u;  // the frame key whose main camera this thread noted last
  // RtPoc=4: caches for one command buffer's recording (cleared with the state).
  std::uint64_t cpu_us = 0u;
  std::uint64_t draw_cycles[4] = {};  // Dec 8 2026 speed: entry read, record, shadow-map draws, draws timed
  std::uint64_t cached_set0 = 0u;
  BufferRange cached_per_draw;
  std::uint64_t mapped_buffer = 0u;
  const std::uint8_t* mapped_pointer = nullptr;
  std::uint64_t mapped_size = 0u;
  // RT review 7 (Dec 9 2026): AddRecord's parts in cycles (slot lookup, skin check, view / sun reads, the rest) and its
  // slowest call; added up at flush.
  std::uint64_t record_cycles[4] = {};
  std::uint64_t record_max = 0u;
  std::uint64_t record_part_max[4] = {};  // Dec 9 2026: the slowest call per part (which part stalls)
  std::uint64_t leaf_rec[4] = {};  // review 7: leaf records ok / no set / no vertex buffer / no stride (flushed)
  std::uint64_t slots_set1 = 0u;
  std::unordered_map<std::uint32_t, std::pair<BufferRange, bool>> slots;  // slot -> (range, from the fallback)
  std::uint64_t matrices_set1 = 0u;
  bool matrices_found = false;
  BufferRange matrices;
  std::unordered_map<std::uint64_t, bool> skin;
  std::uint64_t view_set2 = 0u;
  std::uint32_t view_dynamic = 0u;
  bool view_ok = false;
  std::array<float, 16> view = {};
  // Cubemap probe (RtPoc=4): the last graphics pipeline and set-0 bind (layout, all dynamic offsets).
  std::uint64_t graphics_pipeline = 0u;
  std::uint64_t set0_layout = 0u;
  std::array<std::uint32_t, 8> set0_dynamic = {};
  std::uint32_t set0_dynamic_count = 0u;  // kept (at most 8)
  std::uint32_t set0_dynamic_total = 0u;  // in the bind call
  // RTAO probe 4 (Dec 2, log only): a render pass drawing into the game's motion vectors is open.
  bool mv_pass = false;
  bool mv_main_depth = false;               // with the main view's depth target
  std::size_t mv_records_at_begin = 0u;     // this command buffer's draw records when it began
  std::size_t mv_secondaries_at_begin = 0u;  // ... and the secondaries it had executed

  void Reset(std::uint64_t buffer) {
    // RT review 7: the two caches keep their storage (emptied, not freed and grown again for every command buffer).
    auto keep_slots = std::move(slots);
    auto keep_skin = std::move(skin);
    *this = {};
    keep_slots.clear();
    keep_skin.clear();
    slots = std::move(keep_slots);
    skin = std::move(keep_skin);
    command_buffer = buffer;
  }
};

// One state per command buffer, up to kThreadStates per thread (the least recently used goes): a
// thread may record several command buffers interleaved. Until Dec 1 a single state was reset on
// every switch, so draws recorded after switching back had lost their pipeline, index buffer and sets.
constexpr std::size_t kThreadStates = 4u;
thread_local std::array<ThreadState, kThreadStates> t_states;
thread_local std::array<std::uint64_t, kThreadStates> t_state_used = {};
thread_local std::uint64_t t_state_clock = 0u;
thread_local std::size_t t_state_last = 0u;

void FlushThreadCpu(ThreadState& s);

ThreadState& StateFor(std::uint64_t command_buffer) {
  if (t_states[t_state_last].command_buffer == command_buffer) {
    t_state_used[t_state_last] = ++t_state_clock;
    return t_states[t_state_last];
  }
  std::size_t lru = 0u;
  for (std::size_t i = 0u; i < kThreadStates; ++i) {
    if (t_states[i].command_buffer == command_buffer) {
      t_state_last = i;
      t_state_used[i] = ++t_state_clock;
      return t_states[i];
    }
    if (t_state_used[i] < t_state_used[lru]) lru = i;
  }
  FlushThreadCpu(t_states[lru]);
  t_states[lru].Reset(command_buffer);
  t_state_used[lru] = ++t_state_clock;
  t_state_last = lru;
  return t_states[lru];
}

// ---- Records ---------------------------------------------------------------------------------
struct Indices {
  std::uint32_t v[12] = {};
  [[nodiscard]] std::uint32_t object() const { return v[0]; }
  [[nodiscard]] std::uint32_t material() const { return v[1]; }
  [[nodiscard]] std::uint32_t position_slot() const { return v[5]; }
  [[nodiscard]] std::uint32_t position_offset() const { return v[8]; }
  [[nodiscard]] std::uint32_t normal_slot() const { return v[7]; }     // _uiNormalsBufferIndex
  [[nodiscard]] std::uint32_t normal_offset() const { return v[10]; }  // _uiNormalOffset
  [[nodiscard]] std::uint32_t matrix() const { return v[11]; }
};
static_assert(sizeof(Indices) == kEntrySize);

// Where a draw's S_INDICES entry was read (to read it again at present).
struct EntryLocation {
  std::uint64_t buffer = 0u;
  std::uint64_t offset = 0u;
};

struct CbRecords;  // the draws recorded into one command buffer (RtPoc=4)

struct DrawRecord {
  Indices indices;                  // the S_INDICES entry as read when the draw was recorded
  EntryLocation entry;
  std::uint64_t set1 = 0u;          // to resolve the position slot again at present
  std::uint64_t slot_buffer = 0u;   // the slot's buffer and offset when the draw was recorded
  std::uint64_t slot_offset = 0u;
  std::array<float, 16> view = {};  // camera-space (cloth) draws: S_PASS _mView, column-major
  bool has_view = false;
  bool slot_deferred = false;  // Dec 9 2026: the slot is resolved at submit (ResolvePoolAtSubmit), not when recorded
  std::int32_t draw_vertex_offset = 0;    // the draw's vertexOffset (to resolve the positions again)
  std::uint32_t position_in_vertex = 0u;  // the position's offset inside one vertex
  std::uint64_t matrix_range = 0u;  // the matrices descriptor's range (bytes; VK_WHOLE_SIZE possible)
  std::uint64_t position_buffer = 0u;
  std::uint64_t vertex_offset_bytes = 0u;
  std::uint64_t index_buffer = 0u;
  std::uint64_t index_offset_bytes = 0u;
  std::uint64_t depth_key = 0u;
  std::uint64_t matrix_buffer = 0u;        // the object's S_MATRICES buffer (0: identity, e.g. cloth)
  std::uint64_t matrix_offset_bytes = 0u;  // _mModelView of this object inside it
  std::uint64_t matrix_base = 0u;          // the descriptor's offset into the matrices buffer (frame key)
  std::uint32_t vs_hash = 0u;
  std::uint32_t vertex_stride = 0u;
  std::uint32_t index_count = 0u;
  std::uint32_t matrix_index = 0u;
  std::uint32_t object_index = 0u;
  std::uint8_t index_size = 0u;
  std::uint8_t state = 0u;  // the pipeline's StateFlags
  bool has_transform = false;
  bool cloth = false;
  bool glass_refract = false;  // RT glass (Dec 8 2026): the pipeline is the game's refractive glass (kGlassRefract)
  bool glass_in_shader = false;  // in-shader glass (Dec 12 2026): the pipeline has a patched twin (kGlassInShader)
  bool normals_stream = false;  // RT glass (Dec 9 2026): its vertex shader reads the normals stream (kNormalsStream)
  std::uint32_t glass_bits = 0u;  // PipelineInfo::glass_bits
  std::uint32_t ps_hash = 0u;     // PipelineInfo::ps_hash
  bool indirect = false;
  bool skin_output = false;       // positions in a buffer the skinning shaders write
  bool character_shader = false;  // one of kCharacterShaders
  bool entry_changed = false;     // RtPoc=4: its per-draw entry changed between the draw and the submit
  std::uint64_t frame = 0u;       // RtPoc=4: the frame (presents so far) it was submitted in
  // See-through leaves (Dec 8 2026): the draw's UV stream and its pixel shader's cut-out test (leaf_bits 0: none).
  std::uint64_t uv_buffer = 0u;
  std::uint64_t uv_offset_bytes = 0u;  // the UV of index 0 (the draw's vertexOffset included)
  std::uint32_t uv_stride = 0u;
  std::uint32_t leaf_bits = 0u;        // PipelineInfo::leaf_bits
  float leaf_cut = 0.f;
  std::uint64_t set1_layout = 0u;      // set1's layout (one of g_leaf_set_layouts)
  // Native RT step 1 (Dec 8 2026): a draw into the sun shadow map (or another orthographic depth pass). Its
  // _mModelView is in that pass's view space; pass_inv_view takes it to the world.
  bool shadow_map = false;
  // Native RT step 1 hold (Dec 8 2026): its hold slot (-1: none); held = placed from the slot (its matrix is old),
  // hold_store = drawn now, its world matrix is stored to the slot.
  std::int32_t hold_slot = -1;
  bool held = false;
  bool hold_store = false;
  std::uint64_t hold_first = 0u;  // held copies: the first fill its slot was written (older slot data is another's)
  // Native RT step 2: the base colour texture's UV stream (albedo_bits 0: none).
  std::uint32_t albedo_bits = 0u;
  std::uint64_t albedo_uv_buffer = 0u;
  std::uint64_t albedo_uv_offset_bytes = 0u;
  std::uint32_t albedo_uv_stride = 0u;
  std::array<float, 2> albedo_uv_scale = {1.f, 1.f};  // Dec 10 2026: PipelineInfo::albedo_uv_scale
  std::array<std::uint32_t, 8> brdf_row = {};  // Dec 10 2026: PipelineInfo::brdf_row
  float pass_scale = 0.f;
  bool pass_perspective = false;  // Dec 9 2026: drawn by a perspective off-screen camera (a lamp's shadow view)
  std::array<float, 16> pass_inv_view = {};
};

std::atomic<std::uint64_t> g_taa_key = 0u;
std::atomic<int> g_view_mode{-1};  // RtPoc=4: 0 screen-space, 1 split, 2 ray traced (F8)
std::atomic<std::uint32_t> g_ray_mask{0xFFu};  // F6 probe: 0xFF all, 0x01 static, 0x02 moving, 0x00 none
std::uint64_t g_frame_serial = 1u;          // presents so far (under g_scene_mutex)
bool g_filled_since_present = false;        // (under g_scene_mutex)
std::mutex g_trace_mutex;
double g_trace_sum_ms = 0.0;
double g_trace_max_ms = 0.0;
std::uint64_t g_trace_count = 0u;
std::uint64_t g_trace_slow = 0u;  // frames of 30 ms or more
// The on-screen label's numbers (under g_trace_mutex): ~1 s average, the highest of the current
// and the previous 2 s window, frames of 30 ms or more since the view last changed.
double g_live_average_ms = 0.0;
double g_live_window_peak_ms = 0.0;
double g_live_previous_peak_ms = 0.0;
std::uint64_t g_live_window_start_ms = 0u;
std::uint64_t g_live_slow_since_change = 0u;
// F7 set (addon.cpp): the reflection pass's GPU time per shot, so each set says what each part costs
// (Dec 1 test 6: the trace rose 9.1 -> 10.5 ms with several changes at once). Timestamps arrive a few
// frames late, so the first kShotTimingSkip samples after a change still count for nobody.
constexpr int kShotTimingSlots = 8;
constexpr std::uint32_t kShotTimingSkip = 6u;
std::atomic<int> g_shot_label{0};
int g_shot_label_seen = 0;           // (under g_trace_mutex)
std::uint32_t g_shot_skip = 0u;      // (under g_trace_mutex)
std::array<double, kShotTimingSlots> g_shot_sum_ms = {};
std::array<std::uint32_t, kShotTimingSlots> g_shot_samples = {};
// Time budget (NoteTraceTime): the reflection pass's last 9 GPU times (under g_trace_mutex).
std::array<double, 9> g_budget_ring = {};
std::uint64_t g_budget_samples = 0u;
// Cost-driven ghost budget (NoteTraceTime): this 30-frame window's sum (under g_trace_mutex).
double g_cost_sum_ms = 0.0;
std::uint32_t g_cost_samples = 0u;

// RtPoc=4: every frame's draws, per command buffer (cleared when it is begun again).
constexpr std::size_t kMaxListRecords = 20000u;

// Cubemap probe (RtPoc=4, log only): one of the game's cubemap draws (pixel shader 0x32EC9A05).
struct CubemapCapture {
  std::uint64_t command_buffer = 0u;
  std::uint64_t set0 = 0u;
  std::uint64_t layout = 0u;        // the pipeline layout of the set-0 bind
  std::uint64_t pipeline = 0u;      // the bound graphics pipeline
  std::uint64_t record_seq = 0u;    // CPU record order (shared with the SSR scene records)
  std::uint64_t record_frame = 0u;  // presents so far when it was recorded
  std::uint64_t size_key = 0u;      // depth target or viewport, width << 32 | height
  bool in_render_pass = false;      // the render pass was begun in this command buffer (a primary)
  bool sampled = false;             // the 5-s sample was taken at this draw
};

struct CbRecords {
  std::vector<DrawRecord> records;
  // Secondary command buffers it executes, with the primary's depth target at that point (a
  // secondary's draws run inside the primary's render pass, which its own recording never sees).
  std::vector<std::pair<std::uint64_t, std::uint64_t>> secondaries;
  std::vector<CubemapCapture> cubemaps;  // cubemap probe (RtPoc=4)
};

std::mutex g_cb_mutex;
std::unordered_map<std::uint64_t, std::shared_ptr<CbRecords>> g_cb_lists;

[[nodiscard]] std::shared_ptr<CbRecords> ListFor(std::uint64_t command_buffer) {
  const std::lock_guard lock(g_cb_mutex);
  auto& list = g_cb_lists[command_buffer];
  if (!list) list = std::make_shared<CbRecords>();
  return list;
}


enum Failure : std::uint32_t {
  kNoSetZero,
  kNoPerDrawDescriptor,
  kPerDrawRead,
  kImplausible,
  kEntryRange,
  kNoSetOne,
  kSlotUnknown,
  kNoIndexBuffer,
  kArgsRead,
  kBadVertex,
  kNonIndexed,
  kNoMatrices,
  kMatrixRead,
  kFailureCount
};

constexpr std::array<const char*, kFailureCount> kFailureNames = {
    "no set 0",        "no binding 52",   "per-draw read",   "implausible",
    "entry >= 32",     "no set 1",        "slot unknown",    "no index buffer",
    "indirect args",   "bad base vertex", "non-indexed",     "no matrices binding",
    "matrix read"};

struct Counters {
  std::atomic<std::uint64_t> direct = 0u, indirect_calls = 0u, indirect_meshes = 0u;
  std::atomic<std::uint64_t> complete = 0u, cloth = 0u, slot_fallback = 0u, cpu_us = 0u;
  std::atomic<std::uint64_t> view_found = 0u, view_missing = 0u;
  std::array<std::atomic<std::uint64_t>, kFailureCount> failures = {};
  void Reset() {
    direct = 0u;
    indirect_calls = 0u;
    indirect_meshes = 0u;
    complete = 0u;
    cloth = 0u;
    slot_fallback = 0u;
    cpu_us = 0u;
    view_found = 0u;
    view_missing = 0u;
    for (auto& f : failures) f = 0u;
  }
};

Counters g_counters;

std::atomic<std::uint64_t> g_draw_cycles[4] = {};
std::atomic<std::uint64_t> g_record_cycles[4] = {};  // RT review 7: AddRecord's parts (ThreadState::record_cycles)
std::atomic<std::uint64_t> g_record_max{0u};         // ... its slowest call since the last log line
std::atomic<std::uint64_t> g_record_part_max[4] = {};  // ... the slowest per part (Dec 9 2026)
void FlushFrameSetCount(ThreadState& s);
void FlushCutSetCount(ThreadState& s);
void FlushNogiSetCount(ThreadState& s);
void FlushThreadCpu(ThreadState& s) {
  // Dec 13 2026 (RT code skim, bug 8): the set counts below 16 too (before a reset or an eviction drops them).
  FlushFrameSetCount(s);
  FlushCutSetCount(s);
  FlushNogiSetCount(s);
  if (s.cpu_us != 0u) g_counters.cpu_us.fetch_add(s.cpu_us, std::memory_order_relaxed);
  s.cpu_us = 0u;
  for (int i = 0; i < 4; ++i) {
    if (s.draw_cycles[i] != 0u) g_draw_cycles[i].fetch_add(s.draw_cycles[i], std::memory_order_relaxed);
    s.draw_cycles[i] = 0u;
    if (s.record_cycles[i] != 0u) g_record_cycles[i].fetch_add(s.record_cycles[i], std::memory_order_relaxed);
    s.record_cycles[i] = 0u;
  }
  if (s.record_max != 0u) {
    std::uint64_t seen = g_record_max.load(std::memory_order_relaxed);
    while (s.record_max > seen && !g_record_max.compare_exchange_weak(seen, s.record_max, std::memory_order_relaxed)) {
    }
    s.record_max = 0u;
  }
  {  // review 7 (Dec 9 2026): the leaf record counters, per thread until here
    std::atomic<std::uint64_t>* const totals[4] = {&g_leaf_rec_ok, &g_leaf_rec_no_set, &g_leaf_rec_no_vb,
                                                   &g_leaf_rec_no_stride};
    for (int k = 0; k < 4; ++k) {
      if (s.leaf_rec[k] != 0u) totals[k]->fetch_add(s.leaf_rec[k], std::memory_order_relaxed);
      s.leaf_rec[k] = 0u;
    }
  }
  for (int k = 0; k < 4; ++k) {
    std::uint64_t seen = g_record_part_max[k].load(std::memory_order_relaxed);
    while (s.record_part_max[k] > seen
           && !g_record_part_max[k].compare_exchange_weak(seen, s.record_part_max[k], std::memory_order_relaxed)) {
    }
    s.record_part_max[k] = 0u;
  }
}
std::array<std::atomic<std::uint32_t>, kFailureCount> g_failure_logs = {};
std::atomic<std::uint32_t> g_record_logs = 0u;

// Draws are recorded only while this is set (one frame per capture).
std::atomic<bool> g_recording = false;
std::atomic<std::uint64_t> g_world_draws_this_frame = 0u;
std::mutex g_frame_mutex;
std::vector<DrawRecord> g_current;

// The text is only built for the first few failures of a kind (formatting per draw cost a lot).
#define RT_POC_FAIL(failure, text)                                                    \
  do {                                                                                \
    if (g_failure_logs[failure].load(std::memory_order_relaxed) < 3u) {               \
      NoteFailure(failure, text);                                                     \
    } else {                                                                          \
      g_counters.failures[failure].fetch_add(1u, std::memory_order_relaxed);          \
    }                                                                                 \
  } while (false)

void NoteFailure(Failure failure, const std::string& detail) {
  g_counters.failures[failure].fetch_add(1u, std::memory_order_relaxed);
  if (g_failure_logs[failure].fetch_add(1u, std::memory_order_relaxed) < 3u) {
    Log(std::format("record failed ({}): {}", kFailureNames[failure], detail));
  }
}

[[nodiscard]] bool Plausible(const Indices& ix, bool uses_matrices) {
  return ix.position_slot() < 4096u && ix.position_offset() < (1u << 28u) && ix.object() < (1u << 24u)
         && (!uses_matrices || ix.matrix() < (1u << 22u));
}

[[nodiscard]] std::optional<BufferRange> FindSlot(std::uint64_t set1, std::uint32_t slot, bool* fallback) {
  auto& d = Descriptors();
  const std::shared_lock lock(d.mutex);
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
}

// RT glass smooth normals: a draw's normals buffer (set 1 b40, its S_INDICES _uiNormalsBufferIndex), as FindSlot.
[[nodiscard]] std::optional<BufferRange> FindNormals(std::uint64_t set1, std::uint32_t slot) {
  auto& d = Descriptors();
  const std::shared_lock lock(d.mutex);
  if (set1 != 0u) {
    const auto set = d.normals.find(set1);
    if (set != d.normals.end()) {
      const auto entry = set->second.find(slot);
      if (entry != set->second.end()) return entry->second;
    }
  }
  // (No fallback to the slot's last write in another set, Dec 9 2026: after a level change that can be the old
  // level's buffer.)
  return std::nullopt;
}

[[nodiscard]] std::optional<BufferRange> FindMatrices(std::uint64_t set1) {
  auto& d = Descriptors();
  const std::shared_lock lock(d.mutex);
  const auto found = d.matrices.find(set1);
  if (found == d.matrices.end()) return std::nullopt;
  return found->second;
}

// Reads _aMain[entry] for the current draw.
[[nodiscard]] bool ReadEntry(std::uint64_t device, ThreadState& s, std::uint32_t entry, Indices* out,
                             EntryLocation* where) {
  if (s.per_draw_source == 0u || s.set0 == 0u) {
    RT_POC_FAIL(kNoSetZero, "no graphics bind of set 0 seen in this command buffer");
    return false;
  }
  if (entry >= kEntryCount) {
    RT_POC_FAIL(kEntryRange, std::format("entry {}", entry));
    return false;
  }
  BufferRange per_draw;
  if (s.cached_set0 == s.set0 && s.cached_per_draw.buffer != 0u) {
    per_draw = s.cached_per_draw;
  } else {
    auto& d = Descriptors();
    const std::shared_lock lock(d.mutex);
    const auto found = d.per_draw.find(s.set0);
    if (found == d.per_draw.end()) {
      RT_POC_FAIL(kNoPerDrawDescriptor, std::format("set 0x{:X}", s.set0));
      return false;
    }
    per_draw = found->second;
    s.cached_set0 = s.set0;
    s.cached_per_draw = per_draw;
  }
  const auto entry_offset = [&](std::uint64_t dynamic) {
    return per_draw.offset + dynamic + static_cast<std::uint64_t>(entry) * kEntrySize;
  };
  // The mapped pointer, looked up once per command buffer.
  if (s.mapped_buffer != per_draw.buffer) {
    s.mapped_buffer = per_draw.buffer;
    s.mapped_pointer = nullptr;
    s.mapped_size = 0u;
    const std::uint8_t* pointer = nullptr;
    std::uint64_t size = 0u;
    if (MappedBufferPointer(device, per_draw.buffer, &pointer, &size)) {
      s.mapped_pointer = pointer;
      s.mapped_size = size;
    }
  }
  const auto read_at = [&](std::uint64_t dynamic, Indices* indices, embedded::MappedBufferReadDetail* detail) {
    const std::uint64_t at = entry_offset(dynamic);
    if (s.mapped_pointer != nullptr && at + kEntrySize <= s.mapped_size) {
      ReadMapped(indices->v, s.mapped_pointer + at, kEntrySize);
      *detail = {};
      return true;
    }
    embedded::MappedBufferReadDiagnostics diagnostics = {};
    const bool read = embedded::ReadPersistentlyMappedBufferRange(device, per_draw.buffer, entry_offset(dynamic),
                                                                  kEntrySize, indices->v, &diagnostics);
    *detail = diagnostics.detail;
    return read;
  };
  const bool matrices = (s.pipe.flags & kMatrices) != 0u;
  if (s.per_draw_source == 1u) {
    embedded::MappedBufferReadDetail detail = {};
    if (!read_at(s.per_draw_dynamic, out, &detail)) {
      RT_POC_FAIL(kPerDrawRead, std::format("buffer 0x{:X} +{} dynamic {}: {}", per_draw.buffer, per_draw.offset,
                                            s.per_draw_dynamic, embedded::MappedBufferReadDetailName(detail)));
      return false;
    }
    if (!Plausible(*out, matrices)) {
      RT_POC_FAIL(kImplausible, std::format("slot {} offset {} object {} matrix {}", out->position_slot(),
                                            out->position_offset(), out->object(), out->matrix()));
      return false;
    }
    *where = {per_draw.buffer, entry_offset(s.per_draw_dynamic)};
    return true;
  }
  std::optional<Indices> chosen;
  embedded::MappedBufferReadDetail last_detail = {};
  for (std::uint32_t c = 0u; c < s.candidate_count; ++c) {
    Indices candidate;
    if (!read_at(s.candidates[c], &candidate, &last_detail)) continue;
    if (!Plausible(candidate, matrices)) continue;
    chosen = candidate;
    *where = {per_draw.buffer, entry_offset(s.candidates[c])};
    break;
  }
  if (!chosen.has_value()) {
    RT_POC_FAIL(kPerDrawRead, std::format("{} candidate offsets, none readable and plausible (last: {})",
                                          s.candidate_count, embedded::MappedBufferReadDetailName(last_detail)));
    return false;
  }
  *out = *chosen;
  return true;
}

// Where the draw's _mModelView is (the matrices buffer is GPU-only: test 4 found it not mapped,
// so the transform is read on the GPU after the frame, through the buffer's device address).
[[nodiscard]] bool FindTransform(ThreadState& s, std::uint32_t matrix, DrawRecord* record) {
  if (s.matrices_set1 != s.set1) {
    s.matrices_set1 = s.set1;
    const auto found = FindMatrices(s.set1);
    s.matrices_found = found.has_value();
    if (found.has_value()) s.matrices = *found;
  }
  const std::optional<BufferRange> matrices =
      s.matrices_found ? std::optional<BufferRange>(s.matrices) : std::nullopt;
  if (!matrices.has_value()) {
    RT_POC_FAIL(kNoMatrices, std::format("set 0x{:X}", s.set1));
    return false;
  }
  record->matrix_buffer = matrices->buffer;
  record->matrix_base = matrices->offset;
  record->matrix_range = matrices->range;
  record->matrix_offset_bytes =
      matrices->offset + static_cast<std::uint64_t>(matrix) * kMatrixStride + kModelViewOffset;
  return true;
}

// Where the last ReadPassView read its matrix in the mapped S_PASS (culling probe, test builds).
thread_local const std::uint8_t* t_last_view_mapped = nullptr;

// The camera's view matrix from the draw's S_PASS (eye 0), checked to be a rotation and translation.
[[nodiscard]] bool ReadPassView(std::uint64_t device, const ThreadState& s, std::array<float, 16>* view) {
  if (s.set2 == 0u || !s.pass_known) return false;
  BufferRange pass;
  {
    auto& d = Descriptors();
    const std::shared_lock lock(d.mutex);
    const auto found = d.pass.find(s.set2);
    if (found == d.pass.end()) return false;
    pass = found->second;
  }
  // Dec 9 2026 (speed, review 7): the pass buffer's mapped pointer, kept per thread (the checked read took a lock and
  // two lookups per call; ~8,000 cycles per main-view draw went to view / sun reads). Dropped when that buffer is
  // destroyed (g_pass_buffer_generation, ForgetGameBuffer), so a freed mapping is never read.
  thread_local std::uint64_t t_pass_buffer = 0u, t_pass_generation = 0u, t_pass_size = 0u;
  thread_local const std::uint8_t* t_pass_pointer = nullptr;
  const std::uint64_t at = pass.offset + s.pass_dynamic + kPassViewOffset;
  const std::uint64_t generation = g_pass_buffer_generation.load(std::memory_order_acquire);
  if (t_pass_buffer != pass.buffer || t_pass_generation != generation || t_pass_pointer == nullptr) {
    t_pass_pointer = nullptr;
    const std::uint8_t* pointer = nullptr;
    std::uint64_t size = 0u;
    if (MappedBufferPointer(device, pass.buffer, &pointer, &size) && pointer != nullptr) {
      t_pass_pointer = pointer;
      t_pass_size = size;
      t_pass_buffer = pass.buffer;
      t_pass_generation = generation;
      g_pass_buffer_watched.store(pass.buffer, std::memory_order_release);
    }
  }
  t_last_view_mapped = nullptr;
  if (t_pass_pointer != nullptr && at + sizeof(float) * 16u <= t_pass_size) {
    std::memcpy(view->data(), t_pass_pointer + at, sizeof(float) * 16u);
    t_last_view_mapped = t_pass_pointer + at;
  } else if (!embedded::ReadPersistentlyMappedBufferRange(device, pass.buffer, at, sizeof(float) * 16u, view->data())) {
    return false;
  }
  for (const float v : *view) {
    if (!std::isfinite(v)) return false;
  }
  for (int c = 0; c < 3; ++c) {
    const float* column = view->data() + c * 4;
    const float length = std::sqrt(column[0] * column[0] + column[1] * column[1] + column[2] * column[2]);
    if (std::abs(length - 1.f) > 0.02f) return false;
  }
  return std::abs((*view)[15] - 1.f) < 1e-3f;
}

void NoteMainSun(std::uint64_t device, const ThreadState& s);  // below (native RT step 2; needs the pass reader)
namespace shadow_probe {
[[nodiscard]] bool ReadPassBytes(std::uint64_t device, const ThreadState& s, std::uint64_t offset, std::size_t bytes,
                                 void* out);  // reshade_events.inl
}  // namespace shadow_probe

// Dec 12 2026 (RT glass sampling): this frame's TAA jitter from S_PASS as an NDC offset (MainViewEntry::jitter).
// [4..7]: _mJitteredProjection's depth terms [10], [14], [11], [15] (MainViewEntry::depth).
// [8..11]: its x / y terms [0], [5], [8], [9] (MainViewEntry::xy).
[[nodiscard]] std::array<float, 12> ReadPassJitter(std::uint64_t device, const ThreadState& s) {
  std::array<float, 16> jittered = {};
  std::array<float, 16> plain = {};
  if (!shadow_probe::ReadPassBytes(device, s, 1280u, 64u, jittered.data())    // _mJitteredProjection[0]
      || !shadow_probe::ReadPassBytes(device, s, 1408u, 64u, plain.data())) {  // _mNoJitterProjection[0]
    return {};
  }
  const float w = jittered[11];
  if (!std::isfinite(w) || std::abs(w) < 1.0e-6f) return {};
  const std::array<float, 12> out = {(jittered[8] - plain[8]) / w, (jittered[9] - plain[9]) / w, plain[5], 1.f,
                                     jittered[10], jittered[14], jittered[11], jittered[15],
                                     jittered[0], jittered[5], jittered[8], jittered[9]};
  for (const float v : out) {
    if (!std::isfinite(v)) return {};
  }
  if (std::abs(out[0]) > 0.05f || std::abs(out[1]) > 0.05f) return {};  // over ~20 render pixels: not a jitter
  return out;
}

// Dec 9 2026: adds this command buffer's counted main-view draws to its set's entry for this present and makes the set
// with the most draws (this present, else the last) the frame's set (g_frame_set, taken by RecordReflectionScene).
// Under g_frame_set_mutex: adds count draws of set to its entry for this present; returns the entry with the most draws
// this present (else the last), or nullptr.
const FrameSetCandidate* AddSetCountLocked(std::array<FrameSetCandidate, 8>& candidates, std::uint64_t set,
                                           std::uint64_t layout, std::uint64_t serial,
                                           const std::array<std::uint32_t, 16>& offsets, std::uint32_t count,
                                           std::uint64_t counted_frame) {
  const std::uint64_t now = g_probe_frame.load(std::memory_order_relaxed);
  // The present the draws were counted in (Dec 13 2026); a count older than the last present is not added.
  const std::uint64_t frame = counted_frame != 0u ? counted_frame : now;
  if (frame + 1u >= now) {
    FrameSetCandidate* entry = nullptr;
    for (auto& c : candidates) {
      if (c.set == set && c.frame == frame) entry = &c;
    }
    if (entry == nullptr) {  // the oldest (then the smallest) entry goes
      entry = &candidates[0];
      for (auto& c : candidates) {
        if (c.frame < entry->frame || (c.frame == entry->frame && c.count < entry->count)) entry = &c;
      }
      *entry = {set, layout, serial, frame, 0u, offsets};
    }
    entry->count += count;
  }
  const FrameSetCandidate* best = nullptr;
  for (const std::uint64_t want : {now, now - 1u}) {
    for (const auto& c : candidates) {
      if (c.set != 0u && c.frame == want && (best == nullptr || c.count > best->count)) best = &c;
    }
    if (best != nullptr) break;
  }
  return best;
}

void FlushFrameSetCount(ThreadState& s) {
  if (s.published_count == 0u || s.published_set == 0u) {
    s.published_count = 0u;
    return;
  }
  const std::lock_guard lock(g_frame_set_mutex);
  const FrameSetCandidate* best = AddSetCountLocked(g_frame_set_candidates, s.published_set, s.published_layout,
                                                    s.published_serial, s.published_offsets, s.published_count,
                                                    s.published_frame);
  s.published_count = 0u;
  if (best == nullptr) return;
  if (g_frame_set != best->set && g_frame_set_frame == best->frame) {
    g_frame_set_switches.fetch_add(1u, std::memory_order_relaxed);
  }
  // Dec 11 2026: a new present's set replaces the last present's final choice: keep that one (prevset).
  if (g_frame_set != 0u && best->frame > g_frame_set_frame) {
    g_prev_frame_set = g_frame_set;
    g_prev_frame_set_layout = g_frame_set_layout;
    g_prev_frame_set_offsets = g_frame_set_offsets;
    g_prev_frame_set_serial = g_frame_set_serial;
    g_prev_frame_set_frame = g_frame_set_frame;
  }
  g_frame_set = best->set;
  g_frame_set_layout = best->layout;
  g_frame_set_offsets = best->offsets;
  g_frame_set_serial = best->serial;
  g_frame_set_frame = best->frame;
}

// Dec 9 2026: the cut-out set (set 5 of the leaf trace): the set most leaf cut-out draws of this present use.
void FlushCutSetCount(ThreadState& s) {
  if (s.cut_published_count == 0u || s.cut_published_set == 0u) {
    s.cut_published_count = 0u;
    return;
  }
  const std::lock_guard lock(g_frame_set_mutex);
  const FrameSetCandidate* best =
      AddSetCountLocked(g_cut_set_candidates, s.cut_published_set, s.cut_published_layout, s.cut_published_serial,
                        s.cut_published_offsets, s.cut_published_count, s.cut_published_frame);
  s.cut_published_count = 0u;
  if (best == nullptr) return;
  g_cut_set = best->set;
  g_cut_set_layout = best->layout;
  g_cut_set_offsets = best->offsets;
  g_cut_set_serial = best->serial;
  g_cut_set_frame = best->frame;
}

// Dec 10 2026: the no-GI set (see g_nogi_set).
void FlushNogiSetCount(ThreadState& s) {
  if (s.nogi_published_count == 0u || s.nogi_published_set == 0u) {
    s.nogi_published_count = 0u;
    return;
  }
  const std::lock_guard lock(g_frame_set_mutex);
  const FrameSetCandidate* best =
      AddSetCountLocked(g_nogi_set_candidates, s.nogi_published_set, s.nogi_published_layout, s.nogi_published_serial,
                        s.nogi_published_offsets, s.nogi_published_count, s.nogi_published_frame);
  s.nogi_published_count = 0u;
  if (best == nullptr) return;
  g_nogi_set = best->set;
  g_nogi_set_layout = best->layout;
  g_nogi_set_offsets = best->offsets;
  g_nogi_set_serial = best->serial;
  g_nogi_set_frame = best->frame;
}

void AddRecord(std::uint64_t device, ThreadState& s, const Indices& ix, const EntryLocation& where,
               std::uint32_t index_count, std::uint32_t first_index, std::int32_t vertex_offset, bool indirect) {
  if (s.index_buffer == 0u || (s.index_size != 2u && s.index_size != 4u)) {
    RT_POC_FAIL(kNoIndexBuffer, "no index buffer bound");
    return;
  }
  if (s.set1 == 0u) {
    RT_POC_FAIL(kNoSetOne, "no bindless set 1 bound");
    return;
  }
  // RT review 7: timed in parts (t0 start, then slot, skin, view / sun; the rest at the end).
  const std::uint64_t t0 = __rdtsc();
  std::uint64_t t_view = 0u;  // cycles in the view / sun reads
  struct RecordTimer {
    ThreadState& s;
    std::uint64_t t0;
    std::uint64_t* t_view;
    std::uint64_t t_slot = 0u, t_skin = 0u;
    ~RecordTimer() {
      if (s.recording_shadow) return;  // main-view draws only (as the "record" figure they split)
      const std::uint64_t total = __rdtsc() - t0;
      s.record_cycles[0] += t_slot;
      s.record_cycles[1] += t_skin;
      s.record_cycles[2] += *t_view;
      const std::uint64_t parts = t_slot + t_skin + *t_view;
      s.record_cycles[3] += total > parts ? total - parts : 0u;
      if (total > s.record_max) s.record_max = total;
      const std::uint64_t part_cycles[4] = {t_slot, t_skin, *t_view, total > parts ? total - parts : 0u};
      for (int k = 0; k < 4; ++k) s.record_part_max[k] = std::max(s.record_part_max[k], part_cycles[k]);
    }
  } timer{s, t0, &t_view};
  bool fallback = false;
  std::optional<BufferRange> slot;
  // Dec 9 2026 (speed): the slot lookup was ~26,000 of ~28,000 cycles per main-view draw in The Hostage (the same before
  // the review fixes: 25,000-27,000 in the Dec 9 crash logs). The cache was emptied for every command buffer although
  // the game draws a whole frame with one bindless set. Now it lives per thread as long as the same set is alive with the
  // same allocation serial (a recycled handle has another serial); without a serial (set hooks not running) it is per
  // command buffer as before.
  // Checked at each command buffer's first draw with a set, and whenever the thread's cache holds another set (command
  // buffers recorded interleaved on one thread).
  thread_local std::uint64_t t_slots_set = 0u, t_slots_serial = 0u;
  thread_local std::unordered_map<std::uint32_t, std::pair<BufferRange, bool>> t_slots;
  if (s.slots_set1 != s.set1 || t_slots_set != s.set1) {
    s.slots_set1 = s.set1;
    const std::uint64_t serial = SetSerial(s.set1);
    if (serial == 0u || s.set1 != t_slots_set || serial != t_slots_serial) t_slots.clear();
    t_slots_set = s.set1;
    t_slots_serial = serial;
  }
  auto& slot_cache = t_slots;
  // Dec 9 2026 (speed, review 7's design): with RT reflections the slot is NOT looked up here: ResolvePoolAtSubmit
  // resolves every record's slot (and skin flag) at submit under one lock, as it already did for main-view and
  // shadow-map draws. The lookup here (~22,000 + ~5,000 cycles per draw, mostly lock waits on the game's recording
  // threads) was done twice. Test word "deferslot=0" brings the old path back (A/B).
  const bool defer = ReflectionsWanted() && g_defer_slots.load(std::memory_order_relaxed);
  if (defer) {
    slot = BufferRange{};  // placeholder: position_buffer 0 until the submit resolves it
  } else if (const auto cached = slot_cache.find(ix.position_slot()); cached != slot_cache.end()) {
    slot = cached->second.first;
    fallback = cached->second.second;
  } else {
    slot = FindSlot(s.set1, ix.position_slot(), &fallback);
    // Not fallback slots (re-review): the game may write this set's slot after recording starts; the fallback is
    // looked up again until then, as before.
    if (slot.has_value() && !fallback) slot_cache.emplace(ix.position_slot(), std::make_pair(*slot, false));
  }
  timer.t_slot = __rdtsc() - t0;
  if (!slot.has_value()) {
    RT_POC_FAIL(kSlotUnknown, std::format("set 0x{:X} slot {}", s.set1, ix.position_slot()));
    return;
  }
  const std::int64_t base_vertex = static_cast<std::int64_t>(vertex_offset) + ix.position_offset();
  if (base_vertex < 0) {
    RT_POC_FAIL(kBadVertex, std::format("vertex offset {} + {}", vertex_offset, ix.position_offset()));
    return;
  }
  if (fallback) g_counters.slot_fallback.fetch_add(1u, std::memory_order_relaxed);
  DrawRecord record;
  record.indices = ix;
  record.entry = where;
  record.set1 = s.set1;
  record.slot_buffer = slot->buffer;
  record.slot_offset = slot->offset;
  record.state = s.pipe.state;
  const std::uint64_t t_skin0 = __rdtsc();
  record.slot_deferred = defer;
  if (defer) {
    record.skin_output = false;  // set at submit with the slot
  } else if (const auto cached = s.skin.find(slot->buffer); cached != s.skin.end()) {
    record.skin_output = cached->second;
  } else {
    record.skin_output = IsSkinOutput(slot->buffer);
    s.skin.emplace(slot->buffer, record.skin_output);
  }
  timer.t_skin = __rdtsc() - t_skin0;
  record.character_shader =
      std::find(kCharacterShaders.begin(), kCharacterShaders.end(), s.pipe.vs_hash) != kCharacterShaders.end();
  record.position_buffer = slot->buffer;
  record.draw_vertex_offset = vertex_offset;
  record.position_in_vertex = s.pipe.position_offset;
  record.vertex_stride = s.pipe.stride;
  record.vertex_offset_bytes =
      slot->offset + static_cast<std::uint64_t>(base_vertex) * s.pipe.stride + s.pipe.position_offset;
  record.index_buffer = s.index_buffer;
  record.index_size = static_cast<std::uint8_t>(s.index_size);
  record.index_offset_bytes = s.index_offset + static_cast<std::uint64_t>(first_index) * s.index_size;
  record.index_count = index_count;
  record.matrix_index = ix.matrix();
  record.object_index = ix.object();
  record.indirect = indirect;
  record.depth_key = s.depth_key != 0u ? s.depth_key : s.viewport_key;
  record.cloth = (s.pipe.flags & kCloth) != 0u;
  record.glass_refract = (s.pipe.flags & kGlassRefract) != 0u;
  // Dec 12 2026 (third run: no entry had the bit): the pipeline info is made inside the creation call, before the twin
  // exists; the bind hook knows whether this command buffer drew with a twin.
  record.glass_in_shader = (s.pipe.flags & kGlassInShader) != 0u || s.glass_twin_layout != 0u;
  record.normals_stream = (s.pipe.flags & kNormalsStream) != 0u;
  record.glass_bits = s.pipe.glass_bits;
  record.ps_hash = s.pipe.ps_hash;
  record.vs_hash = s.pipe.vs_hash;
  if ((s.pipe.leaf_bits & kLeafValid) != 0u) {
    const std::size_t b = std::min<std::size_t>(s.pipe.uv_binding, s.vertex_buffers.size() - 1u);
    const std::uint32_t stride = s.pipe.uv_stride != 0u ? s.pipe.uv_stride : s.vertex_strides[b];
    const std::int64_t uv_start = static_cast<std::int64_t>(s.vertex_offsets[b])
                                  + static_cast<std::int64_t>(vertex_offset) * stride + s.pipe.uv_offset;
    if (!s.set1_leaf) {
      ++s.leaf_rec[1];  // review 7: per-thread counters (added up at flush)
    } else if (s.pipe.uv_binding >= s.vertex_buffers.size() || s.vertex_buffers[b] == 0u) {
      ++s.leaf_rec[2];
    } else if (stride == 0u || uv_start < 0) {
      ++s.leaf_rec[3];
    } else {
      record.uv_buffer = s.vertex_buffers[b];
      record.uv_offset_bytes = static_cast<std::uint64_t>(uv_start);
      record.uv_stride = stride;
      record.leaf_bits = s.pipe.leaf_bits;
      record.leaf_cut = s.pipe.leaf_cut;
      record.set1_layout = s.set1_layout;
      ++s.leaf_rec[0];
    }
  }
  // The frame's bindless set (main-view draws only), when this command buffer starts using another one.
  // Dec 9 2026 (leaves 0 since the Dec 8 evening fix, glass and materials mostly "another set"): the game draws a frame
  // with two bindless sets (main geometry; its later forward pass), and the LAST one published was bound: the minor one.
  // Now main-view draws are counted per set and the set most of this frame's draws use is bound (FlushFrameSetCount).
  // Counted: only draws the table entries are made for (a leaf cut-out or a base colour texture). Park test (Dec 9): the
  // set with the most main-view draws held 0 of 968 leaf draws; those (and the material and glass draws) use the other.
  const bool entry_draw = (s.pipe.leaf_bits & kLeafValid) != 0u || (s.pipe.albedo_bits & kAlbedoValid) != 0u;
  // Dec 9 2026: the cut-out set (set 5): draws with a leaf cut-out, any bindless layout.
  if (!s.recording_shadow && s.set1_leaf && s.set1 != 0u && (s.pipe.leaf_bits & kLeafValid) != 0u && LeavesWanted()) {
    if (s.set1 != s.cut_published_set) {
      FlushCutSetCount(s);
      s.cut_published_set = s.set1;
      s.cut_published_layout = s.set1_layout;
      s.cut_published_offsets = s.set1_offsets;
      s.cut_published_serial = SetSerial(s.set1);
    }
    if (s.cut_published_count == 0u) s.cut_published_frame = g_probe_frame.load(std::memory_order_relaxed);
    if (++s.cut_published_count >= 16u) FlushCutSetCount(s);
  }
  // The frame's set (set 4: materials, GI, glass): only layouts with the GI bindings.
  if (!s.recording_shadow && s.set1_full && s.set1 != 0u && entry_draw && LeavesWanted()) {
    const bool new_set = s.set1 != s.published_set;
    if (new_set) {
      FlushFrameSetCount(s);
      s.published_set = s.set1;
      s.published_layout = s.set1_layout;
      s.published_offsets = s.set1_offsets;
      s.published_serial = SetSerial(s.set1);
    }
    // Dec 11 2026 (Wider Culling flicker: the reflection pass bound the LAST present's set on many frames because this
    // present's was published only after 16 of its draws; Wider Culling's extra draws made that later still): the first
    // draw in a new set publishes it at once, so a reflection pass recorded after the main view started sees it.
    if (s.published_count == 0u) s.published_frame = g_probe_frame.load(std::memory_order_relaxed);
    if (++s.published_count >= 16u || new_set) FlushFrameSetCount(s);
  }
  // Dec 10 2026: entry draws whose bindless layout lacks the GI bindings (the no-GI set 4).
  if (!s.recording_shadow && s.set1_leaf && !s.set1_full && s.set1 != 0u && entry_draw && LeavesWanted()) {
    if (s.set1 != s.nogi_published_set) {
      FlushNogiSetCount(s);
      s.nogi_published_set = s.set1;
      s.nogi_published_layout = s.set1_layout;
      s.nogi_published_offsets = s.set1_offsets;
      s.nogi_published_serial = SetSerial(s.set1);
    }
    if (s.nogi_published_count == 0u) s.nogi_published_frame = g_probe_frame.load(std::memory_order_relaxed);
    if (++s.nogi_published_count >= 16u) FlushNogiSetCount(s);
  }
  // Native RT step 2: the base colour texture's UV stream (the same rules as the leaves' UV).
  if ((s.pipe.albedo_bits & kAlbedoValid) != 0u && s.set1_leaf && s.pipe.albedo_uv_binding < s.vertex_buffers.size()) {
    const std::size_t b = s.pipe.albedo_uv_binding;
    const std::uint32_t stride = s.pipe.albedo_uv_stride != 0u ? s.pipe.albedo_uv_stride : s.vertex_strides[b];
    const std::int64_t uv_start = static_cast<std::int64_t>(s.vertex_offsets[b])
                                  + static_cast<std::int64_t>(vertex_offset) * stride + s.pipe.albedo_uv_offset;
    if (s.vertex_buffers[b] != 0u && stride != 0u && uv_start >= 0) {
      record.albedo_bits = s.pipe.albedo_bits;
      record.albedo_uv_buffer = s.vertex_buffers[b];
      record.albedo_uv_offset_bytes = static_cast<std::uint64_t>(uv_start);
      record.albedo_uv_stride = stride;
      record.albedo_uv_scale = s.pipe.albedo_uv_scale;
      record.brdf_row = s.pipe.brdf_row;
      record.set1_layout = s.set1_layout;
    }
  }
  // Cubemap probe: once per 5-s sample, the main view's camera (records are main-view draws).
  if (s.set2 != 0u && s.pass_known && g_probe_want_view.load(std::memory_order_relaxed) && ReflectionsWanted()) {
    std::array<float, 16> camera = {};
    if (ReadPassView(device, s, &camera)) {
      ProbeNoteView(camera);
      g_probe_want_view.store(false, std::memory_order_relaxed);
    }
  }
  if ((s.pipe.flags & kMatrices) != 0u) {
    record.has_transform = FindTransform(s, ix.matrix(), &record);
    // Native RT step 1: the main camera of this frame key (once per key and command buffer).
    if (record.has_transform && !s.recording_shadow && ReflectionsWanted()) {
      const std::uint64_t key = record.matrix_buffer * 0x9E3779B97F4A7C15ull ^ (record.matrix_base + 0x632BE59BD9B4E019ull);
      if (key != s.main_view_key) {
        const std::uint64_t t_view0 = __rdtsc();
        std::array<float, 16> main_view = {};
        if (ReadPassView(device, s, &main_view)) {
          NoteMainViewFor(key, main_view, ReflectionGlassEnabled() ? ReadPassJitter(device, s) : std::array<float, 12>{});
          s.main_view_key = key;
#ifdef DETROIT_TEST_TOOLS
          if constexpr (renodx::games::detroitbecomehuman::kTestLogs) cull_probe::NoteMainView(main_view, t_last_view_mapped);
#endif
          // Review 7 (Dec 9 2026): once per present and pass (the same S_PASS gives the same sun, exposure and fog; it
          // was read again for every frame key of every command buffer, ~8 reads through the slow path each).
          if (MaterialsWanted() || ReflectionGlassEnabled()) {  // RT glass: _fIBLIntensity
            static std::atomic<std::uint64_t> noted_frame{0u}, noted_pass{0u};
            const std::uint64_t frame = g_probe_frame.load(std::memory_order_relaxed);
            const std::uint64_t pass = (s.set2 * 0x9E3779B97F4A7C15ull) ^ s.pass_dynamic ^ (s.pass_known ? 1u : 0u);
            if (noted_frame.load(std::memory_order_relaxed) != frame
                || noted_pass.load(std::memory_order_relaxed) != pass) {
              noted_pass.store(pass, std::memory_order_relaxed);
              noted_frame.store(frame, std::memory_order_relaxed);
              NoteMainSun(device, s);
            }
          }
        }
        t_view += __rdtsc() - t_view0;
      }
    }
  } else {
    // Cloth: world space, drawn with the pass's _mView (identity is kept as the test-6 variant).
    record.has_transform = true;
    if (s.view_set2 == s.set2 && s.view_dynamic == s.pass_dynamic && s.view_set2 != 0u) {
      record.has_view = s.view_ok;
      record.view = s.view;
    } else {
      const std::uint64_t t_view0 = __rdtsc();
      record.has_view = ReadPassView(device, s, &record.view);
      t_view += __rdtsc() - t_view0;
      if (record.has_view && ReflectionsWanted()) ProbeNoteView(record.view);  // cubemap probe
      s.view_set2 = s.set2;
      s.view_dynamic = s.pass_dynamic;
      s.view_ok = record.has_view;
      s.view = record.view;
    }
    (record.has_view ? g_counters.view_found : g_counters.view_missing).fetch_add(1u, std::memory_order_relaxed);
  }
  if (s.recording_shadow) {
    record.shadow_map = true;
    record.pass_scale = s.shadow_pass_scale;
    record.pass_perspective = s.shadow_pass_perspective;
    record.pass_inv_view = s.shadow_pass_inv_view;
    record.leaf_bits = 0u;  // reflections test leaves only on the main view's draws
    record.uv_buffer = 0u;
    record.albedo_bits = 0u;  // its mesh's base colour comes from the main view
  }
  if (!ReflectionsWanted()) {
    g_counters.complete.fetch_add(1u, std::memory_order_relaxed);
    if (record.cloth) g_counters.cloth.fetch_add(1u, std::memory_order_relaxed);
  }
  if (g_record_logs.load(std::memory_order_relaxed) < 6u && g_record_logs.fetch_add(1u, std::memory_order_relaxed) < 6u) {
    Log(std::format(
        "record: {} draw, depth {}x{}, positions 0x{:X} (+{} bytes, stride {}{}), indices 0x{:X} +{} count {} "
        "({}-bit), matrix {} (buffer 0x{:X} +{})",
        indirect ? "indirect" : "direct", static_cast<std::uint32_t>(record.depth_key >> 32u),
        static_cast<std::uint32_t>(record.depth_key & 0xFFFFFFFFu), record.position_buffer, record.vertex_offset_bytes,
        record.vertex_stride, record.cloth ? ", cloth" : "", record.index_buffer, record.index_offset_bytes,
        record.index_count, record.index_size * 8u, record.has_transform ? "found" : "missing", record.matrix_buffer,
        record.matrix_offset_bytes));
  }
  if (ReflectionsWanted()) {
    if (!s.list) s.list = ListFor(s.command_buffer);
    if (s.list->records.size() < kMaxListRecords) s.list->records.push_back(record);
    return;
  }
  const std::lock_guard lock(g_frame_mutex);
  if (g_current.size() < 200000u) g_current.push_back(record);
}

[[nodiscard]] std::uint64_t DeviceOf(reshade::api::command_list* cmd_list) {
  auto* device = cmd_list->get_device();
  return device != nullptr ? device->get_native() : 0u;
}

// ---- Cubemap probe (RtPoc=4, log only): the cubemap draw and its constant buffers ---------------
// std140 layouts from the decompiled shader (effects\cubemap_occlusion_0x32EC9A05.frag.vk.glsl);
// ProbeCheckIblSpirv compares them with the SPIR-V's own member offsets at pipeline creation.
struct IblEntry {          // S_IBL, 272 bytes
  float vs_to_ls[2][16];   // _mVsToLs[eye] (column-major)
  float ls_to_ws[16];      // _mLsToWs
  float extent_zone[4];    // _vfExtentSceneZone: xyz influence extent, w zone mask (a float)
  float parameters[4];     // _vfParameters: x fade start, y mip range, z > 0 skips the rotation, w intensity
  float box_min[4];        // _vfLsBoxMin
  float box_max[4];        // _vfLsBoxMax
  std::uint32_t uv_enable;  // _uUVSpecularEnable
  float uv_blend;           // _fUVSpecularBlend
  std::uint32_t specular0;  // _uiSpecular0TextureIndex
  std::uint32_t specular1;  // _uiSpecular1TextureIndex
};
static_assert(sizeof(IblEntry) == 272u);
static_assert(offsetof(IblEntry, ls_to_ws) == 128u && offsetof(IblEntry, extent_zone) == 192u
              && offsetof(IblEntry, parameters) == 208u && offsetof(IblEntry, box_min) == 224u
              && offsetof(IblEntry, box_max) == 240u && offsetof(IblEntry, uv_enable) == 256u
              && offsetof(IblEntry, specular1) == 268u);

struct IblPass {            // S_IBL_PASS, 192 bytes
  float inv_proj[2][16];    // _mInvProjMatrix[eye]
  float proj_setup[4];      // _vfProjSetup
  float viewport[4];        // _vfViewportTranslationScaling
  std::int32_t noise[4];    // _viNoiseOffset
  std::uint32_t eye;        // _uEyeIndex
  std::uint32_t eye_alignment;
  std::uint32_t debug_display;
  float far_plane;          // _fFarPlaneZ
};
static_assert(sizeof(IblPass) == 192u);
static_assert(offsetof(IblPass, proj_setup) == 128u && offsetof(IblPass, noise) == 160u
              && offsetof(IblPass, eye) == 176u && offsetof(IblPass, far_plane) == 188u);

constexpr std::uint32_t kIblCount = 128u;
constexpr std::uint64_t kIblArraySize = kIblCount * sizeof(IblEntry);  // 34,816
constexpr std::uint64_t kIblPassSize = sizeof(IblPass);
constexpr std::uint64_t kClusterSetupSize = 1840u;   // S_CLUSTER_LIGHT_SETUP_INFO (std140)
constexpr std::uint64_t kClusterInfoOffset = 1520u;  // its _ClusterInfo (S_CLUSTER_INFO, 320 bytes)
constexpr std::array<std::uint64_t, 3> kProbeUboSizes = {kClusterSetupSize, kIblPassSize, kIblArraySize};
constexpr std::array<const char*, 3> kProbeUboNames = {"b52 S_CLUSTER_LIGHT_SETUP_INFO", "b53 S_IBL_PASS",
                                                       "b54 S_IBL_ARRAY"};

using ProbeMat = std::array<double, 16>;  // column-major

[[nodiscard]] ProbeMat ProbeMatrix(const float* m) {
  ProbeMat r = {};
  for (std::size_t i = 0u; i < 16u; ++i) r[i] = m[i];
  return r;
}

[[nodiscard]] ProbeMat ProbeMultiply(const ProbeMat& a, const ProbeMat& b) {
  ProbeMat r = {};
  for (int c = 0; c < 4; ++c) {
    for (int row = 0; row < 4; ++row) {
      double sum = 0.0;
      for (int k = 0; k < 4; ++k) sum += a[k * 4 + row] * b[c * 4 + k];
      r[c * 4 + row] = sum;
    }
  }
  return r;
}

// Inverse of a rotation and translation (S_PASS _mView): R^T and -R^T t.
[[nodiscard]] ProbeMat ProbeRigidInverse(const ProbeMat& m) {
  ProbeMat r = {};
  for (int c = 0; c < 3; ++c) {
    for (int row = 0; row < 3; ++row) r[c * 4 + row] = m[row * 4 + c];
  }
  for (int row = 0; row < 3; ++row) {
    r[12 + row] = -(m[row * 4 + 0] * m[12] + m[row * 4 + 1] * m[13] + m[row * 4 + 2] * m[14]);
  }
  r[15] = 1.0;
  return r;
}

[[nodiscard]] double ProbeColumnLength(const ProbeMat& m, int c) {
  return std::sqrt(m[c * 4] * m[c * 4] + m[c * 4 + 1] * m[c * 4 + 1] + m[c * 4 + 2] * m[c * 4 + 2]);
}

[[nodiscard]] double ProbeDeterminant3(const ProbeMat& m) {
  const double* a = m.data();
  const double* b = m.data() + 4;
  const double* c = m.data() + 8;
  return a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0]);
}

[[nodiscard]] double ProbeSmoothstep(double edge0, double edge1, double x) {
  if (!(edge1 > edge0)) return x >= edge1 ? 1.0 : 0.0;
  const double t = std::clamp((x - edge0) / (edge1 - edge0), 0.0, 1.0);
  return t * t * (3.0 - 2.0 * t);
}

[[nodiscard]] std::string RangeText(std::uint64_t range) {
  return range == VK_WHOLE_SIZE ? std::string("whole") : std::to_string(range);
}

[[nodiscard]] const char* OnOff(bool value) { return value ? "on" : "off"; }

[[nodiscard]] const char* DescriptorTypeName(VkDescriptorType type) {
  switch (type) {
    case VK_DESCRIPTOR_TYPE_SAMPLER: return "sampler";
    case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER: return "combined image sampler";
    case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE: return "sampled image";
    case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE: return "storage image";
    case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER: return "uniform texel buffer";
    case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER: return "storage texel buffer";
    case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER: return "uniform buffer";
    case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: return "storage buffer";
    case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC: return "uniform buffer dynamic";
    case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC: return "storage buffer dynamic";
    case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT: return "input attachment";
    case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR: return "acceleration structure";
    default: return "other";
  }
}

// Reads of the game's constant buffers: only inside the descriptor's range, the buffer's size
// (when known) and its persistent mapping; a failure is counted and logged once per kind.
enum ProbeRead : std::uint8_t {
  kProbeReadOk,
  kProbeNoDescriptor,
  kProbeRangeSmall,
  kProbeNotMapped,
  kProbeOutside,
  kProbeReadKinds
};
constexpr std::array<const char*, kProbeReadKinds> kProbeReadNames = {
    "read", "no descriptor tracked", "descriptor range smaller than the struct",
    "not persistently mapped (or the buffer's size is unknown)", "outside the mapped range or the buffer"};
std::array<std::atomic<std::uint64_t>, kProbeReadKinds> g_probe_read_counts = {};
std::array<std::atomic<bool>, kProbeReadKinds> g_probe_read_logged = {};

ProbeRead ProbeReadGame(std::uint64_t device, const BufferRange& range, std::uint64_t dynamic, std::uint64_t size,
                        void* out, std::uint64_t* mapped_size, const char* what) {
  *mapped_size = 0u;
  ProbeRead result = kProbeReadOk;
  std::uint64_t at = 0u;
  const std::optional<GameBuffer> game = range.buffer != 0u ? FindGameBuffer(range.buffer) : std::nullopt;
  if (range.buffer == 0u || device == 0u) {
    result = kProbeNoDescriptor;
  } else if (range.range != VK_WHOLE_SIZE && range.range < size) {
    result = kProbeRangeSmall;
  } else if (range.offset > UINT64_MAX - dynamic) {
    result = kProbeOutside;
  } else {
    at = range.offset + dynamic;
    if (game.has_value() && (at > game->size || size > game->size - at)) result = kProbeOutside;
  }
  if (result == kProbeReadOk) {
    const std::uint8_t* pointer = nullptr;
    std::uint64_t mapped = 0u;
    if (embedded::RtPocMappedBufferPointer(device, range.buffer, &pointer, &mapped) && pointer != nullptr) {
      *mapped_size = mapped;
      if (at > mapped || size > mapped - at) {
        result = kProbeOutside;
      } else {
        std::memcpy(out, pointer + at, static_cast<std::size_t>(size));
      }
    } else if (game.has_value()) {
      // Mapped to the end of its memory (no known extent): the layer's checked read, and only
      // inside the buffer (checked above against its creation size).
      if (!embedded::ReadPersistentlyMappedBufferRange(device, range.buffer, at, size, out)) result = kProbeNotMapped;
    } else {
      result = kProbeNotMapped;
    }
  }
  if (result != kProbeReadOk) {
    g_probe_read_counts[result].fetch_add(1u, std::memory_order_relaxed);
    if (!g_probe_read_logged[result].exchange(true)) {
      Log(std::format("cubemap probe: {} not read ({}): buffer 0x{:X} +{} dynamic {} size {} range {} mapped {} "
                      "(logged once per kind, counted)",
                      what, kProbeReadNames[result], range.buffer, range.offset, dynamic, size, RangeText(range.range),
                      *mapped_size));
    }
  }
  return result;
}

[[nodiscard]] std::string ProbeViewText(reshade::api::device* device, std::uint64_t view) {
  if (device == nullptr || view == 0u) return "none";
  const reshade::api::resource_view handle = {view};
  const auto resource = device->get_resource_from_view(handle);
  if (resource.handle == 0u) return std::format("0x{:X} (no image known)", view);
  const auto desc = device->get_resource_desc(resource);
  const auto view_desc = device->get_resource_view_desc(handle);
  const bool cube = (desc.flags & reshade::api::resource_flags::cube_compatible) != reshade::api::resource_flags::none;
  return std::format("0x{:X} {}x{}, {} layers, {} mips, format {} (view format {}, mips {}+{}){}", view,
                     desc.texture.width, desc.texture.height, static_cast<std::uint32_t>(desc.texture.depth_or_layers),
                     static_cast<std::uint32_t>(desc.texture.levels), static_cast<std::uint32_t>(desc.texture.format),
                     static_cast<std::uint32_t>(view_desc.format), view_desc.texture.first_level,
                     view_desc.texture.level_count, cube ? ", cube-compatible" : "");
}

// The 5-s sample: one cubemap draw's descriptors and constant buffers, decoded when it is recorded
// (the text is logged at the next 5-s log); its command buffer's submit reads b52-b54 again.
struct ProbeSample {
  bool valid = false;
  std::uint64_t record_seq = 0u;
  std::uint64_t frame = 0u;
  std::array<BufferRange, 3> ubo = {};  // b52, b53, b54
  std::array<std::uint32_t, 3> dynamic = {};
  std::array<std::uint8_t, 3> read = {};  // ProbeRead
  std::vector<std::uint8_t> setup, pass, array;
  bool submit_checked = false;
  std::string submit_text;
  std::string capture_text, b4_text, ibl_text, probes_text;
};
std::mutex g_probe_sample_mutex;  // after g_scene_mutex, before Probe().mutex
ProbeSample g_probe_sample;
std::atomic<bool> g_probe_want_sample{false};
std::atomic<std::uint64_t> g_probe_seq{0u};             // CPU record order: cubemap draws and SSR scene records
std::atomic<std::uint32_t> g_probe_frame_draws{0u};     // cubemap draws since the last present
std::atomic<std::uint64_t> g_probe_frame_first_seq{0u};  // ... the first one's record order
std::atomic<std::uint64_t> g_probe_layout_seen{0u};      // the last set-0 bind layout looked at
std::atomic<std::uint32_t> g_probe_layout_logs{0u};

void ProbeTakeSampleLocked(reshade::api::command_list* cmd_list, const ThreadState& s, const CubemapCapture& c) {
  auto& sm = g_probe_sample;
  sm.valid = true;
  sm.record_seq = c.record_seq;
  sm.frame = c.record_frame;
  sm.submit_checked = false;
  sm.submit_text.clear();
  sm.probes_text.clear();
  auto* rdevice = cmd_list->get_device();
  const std::uint64_t device = rdevice != nullptr ? rdevice->get_native() : 0u;
  // The set's tracked descriptors, copied so the reads below run without the probe's lock.
  ProbeSet set;
  bool tracked = false;
  {
    auto& t = Probe();
    const std::lock_guard lock(t.mutex);
    const auto found = t.sets.find(c.set0);
    if (found != t.sets.end()) {
      set = found->second;
      tracked = true;
    }
  }
  // Fallback for b24/b52/b53: rt_poc's own descriptor tracking (keyed by set handle, any set).
  std::string fallback_text;
  {
    auto& d = Descriptors();
    const std::shared_lock lock(d.mutex);
    const std::array<std::pair<std::size_t, const std::unordered_map<std::uint64_t, BufferRange>*>, 3> maps = {{
        {kProbeCells, &d.matrices}, {kProbeSetup, &d.per_draw}, {kProbePass, &d.pass}}};
    for (const auto& [slot, map] : maps) {
      if (set.buffers[slot].buffer != 0u) continue;
      const auto found = map->find(c.set0);
      if (found == map->end()) continue;
      set.buffers[slot] = found->second;
      fallback_text += std::format("{}b{}", fallback_text.empty() ? "" : ", ", kProbeBufferBindings[slot]);
    }
  }
  // b52..b54: dynamic offsets follow binding order within set 0.
  std::string dynamic_text;
  for (std::size_t i = 0u; i < 3u; ++i) {
    const std::uint32_t binding = kProbeBufferBindings[kProbeSetup + i];
    const auto index = DynamicIndex(FromOpaque<VkPipelineLayout>(c.layout), 0u, 0u, binding);
    const bool known = index.has_value() && *index < s.set0_dynamic_count;
    sm.dynamic[i] = known ? s.set0_dynamic[*index] : 0u;
    sm.ubo[i] = set.buffers[kProbeSetup + i];
    dynamic_text += std::format("{}b{} {}", i == 0u ? "" : ", ", binding,
                                known ? std::format("#{} = {}", *index, sm.dynamic[i]) : std::string("unknown (0 used)"));
  }
  sm.setup.assign(static_cast<std::size_t>(kClusterSetupSize), 0u);
  sm.pass.assign(static_cast<std::size_t>(kIblPassSize), 0u);
  sm.array.assign(static_cast<std::size_t>(kIblArraySize), 0u);
  const std::array<std::uint8_t*, 3> outs = {sm.setup.data(), sm.pass.data(), sm.array.data()};
  std::string ubo_text;
  for (std::size_t i = 0u; i < 3u; ++i) {
    std::uint64_t mapped = 0u;
    sm.read[i] = ProbeReadGame(device, sm.ubo[i], sm.dynamic[i], kProbeUboSizes[i], outs[i], &mapped, kProbeUboNames[i]);
    const auto& r = sm.ubo[i];
    ubo_text += std::format("; {}: buffer 0x{:X} +{} range {} (struct {} bytes{}), mapped {}: {}", kProbeUboNames[i],
                            r.buffer, r.offset, RangeText(r.range), kProbeUboSizes[i],
                            r.range == VK_WHOLE_SIZE || r.buffer == 0u ? ""
                            : r.range == kProbeUboSizes[i]            ? ", equal"
                            : r.range > kProbeUboSizes[i]             ? ", range larger"
                                                                      : ", RANGE SMALLER",
                            mapped != 0u ? std::format("{} bytes from the buffer's start", mapped) : std::string("no pointer"),
                            kProbeReadNames[sm.read[i]]);
  }
  // b24 / b25: what an aimed trace would read through device addresses (not read here).
  std::string storage_text;
  std::array<std::uint64_t, 2> storage_elements = {};
  for (std::size_t slot : {kProbeCells, kProbeIndices}) {
    const auto& r = set.buffers[slot];
    const auto game = r.buffer != 0u ? FindGameBuffer(r.buffer) : std::nullopt;
    const std::uint8_t* pointer = nullptr;
    std::uint64_t mapped = 0u;
    const bool is_mapped =
        r.buffer != 0u && device != 0u && embedded::RtPocMappedBufferPointer(device, r.buffer, &pointer, &mapped);
    const std::uint64_t bytes = r.range != VK_WHOLE_SIZE         ? r.range
                                : game.has_value() && game->size > r.offset ? game->size - r.offset
                                                                             : 0u;
    const std::uint64_t element_size = slot == kProbeCells ? 8u : 4u;
    storage_elements[slot] = bytes / element_size;
    storage_text += std::format("; b{} {}: buffer 0x{:X} +{} range {} ({} {}), buffer size {}, device address {}, mapped {}",
                                kProbeBufferBindings[slot], slot == kProbeCells ? "cluster cells" : "cluster indices",
                                r.buffer, r.offset, RangeText(r.range), storage_elements[slot],
                                slot == kProbeCells ? "cells" : "indices",
                                game.has_value() ? std::to_string(game->size) : std::string("unknown"),
                                game.has_value() ? (game->addressable ? "yes" : "NO") : "unknown (not created via the hook)",
                                is_mapped ? std::format("yes ({} bytes)", mapped) : std::string("no"));
  }
  // The camera's view, for the matrices check: the main view's S_PASS read at a world draw record
  // (asked for together with this sample), else the S_PASS last bound in this command buffer.
  std::array<float, 16> view_f = {};
  bool view_ok = false;
  std::string view_source = "no S_PASS view known";
  std::array<float, 16> record_view = {};
  bool record_ok = false;
  std::uint64_t record_age = 0u;
  {
    auto& v = LastPassView();
    const std::lock_guard lock(v.mutex);
    if (v.ok) {
      record_view = v.view;
      record_ok = true;
      record_age = c.record_frame >= v.frame ? c.record_frame - v.frame : 0u;
    }
  }
  if (record_ok && record_age <= 1u) {
    view_f = record_view;
    view_ok = true;
    view_source = std::format("the main view's S_PASS at a draw record, {} frame(s) earlier", record_age);
  } else if (ReadPassView(device, s, &view_f)) {
    view_ok = true;
    view_source = "the S_PASS last bound in this command buffer (maybe not the main view)";
  } else if (record_ok) {
    view_f = record_view;
    view_ok = true;
    view_source = std::format("the main view's S_PASS at a draw record, {} frame(s) earlier (camera may have moved)",
                              record_age);
  }
  // Decode b53 and b54.
  IblPass pass = {};
  const bool pass_ok = sm.read[1] == kProbeReadOk;
  if (pass_ok) std::memcpy(&pass, sm.pass.data(), sizeof(pass));
  const std::uint32_t eye = pass_ok && pass.eye < 2u ? pass.eye : 0u;
  struct Candidate {
    std::uint32_t index = 0u;
    double outside = 0.0;  // the camera's max |local / extent|: below 1 = inside the influence box
  };
  std::vector<Candidate> candidates;
  std::uint32_t nonzero = 0u, nonfinite = 0u, zoned = 0u, blended = 0u, skip_rotation = 0u, holds_origin = 0u;
  std::uint32_t rigid = 0u, mono_same = 0u, missing_view = 0u, max_spec0 = 0u, max_spec1 = 0u, uv_enabled = 0u;
  double col_min = 1e30, col_max = 0.0, det_min = 1e30, det_max = -1e30, rot_err_max = 0.0, trans_err_max = 0.0;
  std::array<double, 4> param_min = {1e30, 1e30, 1e30, 1e30}, param_max = {-1e30, -1e30, -1e30, -1e30};
  const ProbeMat inv_view = view_ok ? ProbeRigidInverse(ProbeMatrix(view_f.data())) : ProbeMat{};
  const auto has_view = [&set](std::uint32_t index) {
    return index < set.cubes.size() && set.cubes[index].first != 0u;
  };
  if (sm.read[2] == kProbeReadOk) {
    candidates.reserve(kIblCount);
    for (std::uint32_t i = 0u; i < kIblCount; ++i) {
      IblEntry e = {};
      std::memcpy(&e, sm.array.data() + static_cast<std::size_t>(i) * sizeof(IblEntry), sizeof(IblEntry));
      if (!std::isfinite(e.extent_zone[0]) || !std::isfinite(e.extent_zone[1]) || !std::isfinite(e.extent_zone[2])) {
        ++nonfinite;
        continue;
      }
      if (e.extent_zone[0] == 0.f && e.extent_zone[1] == 0.f && e.extent_zone[2] == 0.f) continue;
      ++nonzero;
      if (std::isfinite(e.extent_zone[3]) && e.extent_zone[3] >= 1.f) ++zoned;
      if (e.uv_blend != 0.f) ++blended;
      if (e.uv_enable != 0u) ++uv_enabled;
      if (e.parameters[2] > 0.f) ++skip_rotation;
      if (e.box_min[0] <= 0.f && e.box_min[1] <= 0.f && e.box_min[2] <= 0.f && e.box_max[0] >= 0.f
          && e.box_max[1] >= 0.f && e.box_max[2] >= 0.f) {
        ++holds_origin;
      }
      if (std::memcmp(e.vs_to_ls[0], e.vs_to_ls[1], sizeof(e.vs_to_ls[0])) == 0) ++mono_same;
      const ProbeMat m = ProbeMatrix(e.vs_to_ls[eye]);
      for (int col = 0; col < 3; ++col) {
        const double length = ProbeColumnLength(m, col);
        col_min = std::min(col_min, length);
        col_max = std::max(col_max, length);
      }
      const double det = ProbeDeterminant3(m);
      det_min = std::min(det_min, det);
      det_max = std::max(det_max, det);
      if (std::abs(std::abs(det) - 1.0) < 0.01) ++rigid;
      for (std::size_t k = 0u; k < 4u; ++k) {
        param_min[k] = std::min(param_min[k], static_cast<double>(e.parameters[k]));
        param_max[k] = std::max(param_max[k], static_cast<double>(e.parameters[k]));
      }
      if (view_ok) {
        const ProbeMat product = ProbeMultiply(ProbeMatrix(e.ls_to_ws), m);
        for (int col = 0; col < 3; ++col) {
          for (int row = 0; row < 3; ++row) {
            rot_err_max = std::max(rot_err_max, std::abs(product[col * 4 + row] - inv_view[col * 4 + row]));
          }
        }
        const double dx = product[12] - inv_view[12], dy = product[13] - inv_view[13], dz = product[14] - inv_view[14];
        trans_err_max = std::max(trans_err_max, std::sqrt(dx * dx + dy * dy + dz * dz));
      }
      max_spec0 = std::max(max_spec0, e.specular0);
      if (e.uv_blend != 0.f) max_spec1 = std::max(max_spec1, e.specular1);
      if (!has_view(e.specular0) || (e.uv_blend != 0.f && !has_view(e.specular1))) ++missing_view;
      double outside = 0.0;
      for (int k = 0; k < 3; ++k) {
        outside = std::max(outside, std::abs(m[12 + k] / static_cast<double>(e.extent_zone[k])));
      }
      candidates.push_back({i, std::isfinite(outside) ? outside : 1e30});
    }
    std::sort(candidates.begin(), candidates.end(),
              [](const Candidate& a, const Candidate& b) { return a.outside < b.outside; });
    if (candidates.size() > 3u) candidates.resize(3u);
  }
  // Views to describe (b9 and the chosen probes' cubes), only while they are known to be alive.
  std::unordered_set<std::uint64_t> alive;
  {
    std::vector<std::uint64_t> wanted = {set.zone_view};
    for (const auto& cand : candidates) {
      IblEntry e = {};
      std::memcpy(&e, sm.array.data() + static_cast<std::size_t>(cand.index) * sizeof(IblEntry), sizeof(IblEntry));
      if (has_view(e.specular0)) wanted.push_back(set.cubes[e.specular0].first);
      if (has_view(e.specular1)) wanted.push_back(set.cubes[e.specular1].first);
    }
    auto& t = Probe();
    const std::lock_guard lock(t.mutex);
    for (const auto view : wanted) {
      if (view != 0u && t.alive_views.count(view) != 0u) alive.insert(view);
    }
  }
  const auto describe = [&](std::uint64_t view) {
    if (view == 0u) return std::string("none");
    if (alive.count(view) == 0u) return std::format("0x{:X} (not described: not known alive)", view);
    return ProbeViewText(rdevice, view);
  };
  sm.capture_text = std::format(
      "cubemap probe: capture (frame {}, command buffer 0x{:X}, {}x{}{}): pipeline 0x{:X}, set 0 0x{:X} ({}{}), "
      "dynamic offsets {} (of {} in the set-0 bind){}{}; b9 zone IDs {}",
      c.record_frame, c.command_buffer, static_cast<std::uint32_t>(c.size_key >> 32u),
      static_cast<std::uint32_t>(c.size_key & 0xFFFFFFFFu), c.in_render_pass ? ", render pass begun in it" : "",
      c.pipeline, c.set0,
      tracked ? (set.from_draw ? "tracked since the first cubemap draw only" : "tracked since its allocation")
              : "NOT tracked: not allocated with a cubemap layout while the probe watched",
      fallback_text.empty() ? std::string() : "; " + fallback_text + " from rt_poc's older descriptor tracking",
      dynamic_text, s.set0_dynamic_total, ubo_text, storage_text, describe(set.zone_view));
  std::uint32_t highest = 0u;
  for (std::uint32_t i = 0u; i < set.cubes.size(); ++i) {
    if (set.cubes[i].first != 0u) highest = i;
  }
  const std::uint64_t frame_now = c.record_frame;
  const auto ago = [frame_now](std::uint64_t f) { return f == 0u ? std::string("never") : std::to_string(frame_now >= f ? frame_now - f : 0u); };
  sm.b4_text = std::format(
      "cubemap probe: b4 cube array of set 0x{:X}: layout count {}{}, {} elements hold a view (highest index {}); "
      "updates since allocation: plain {}, template {}, copy {}; allocated {} and last written {} frames ago",
      c.set0, set.capacity,
      set.variable_count != 0u ? std::format(" (variable count {})", set.variable_count) : std::string(),
      set.cube_elements, highest, set.plain_writes, set.template_writes, set.copy_writes, ago(set.allocated_frame),
      ago(set.last_write_frame));
  if (sm.read[2] != kProbeReadOk) {
    sm.ibl_text = std::format("cubemap probe: IBL array (b54) not decoded: {}", kProbeReadNames[sm.read[2]]);
  } else {
    // Corner rays of the IBL pass's inverse projection, as tan(half FOV).
    std::string pass_text = "S_IBL_PASS (b53) not read";
    if (pass_ok) {
      const ProbeMat inv_proj = ProbeMatrix(pass.inv_proj[eye]);
      double tan_x = 0.0, tan_y = 0.0;
      for (const double x : {-1.0, 1.0}) {
        for (const double y : {-1.0, 1.0}) {
          const double rx = inv_proj[0] * x + inv_proj[4] * y + inv_proj[8] + inv_proj[12];
          const double ry = inv_proj[1] * x + inv_proj[5] * y + inv_proj[9] + inv_proj[13];
          const double rz = inv_proj[2] * x + inv_proj[6] * y + inv_proj[10] + inv_proj[14];
          if (rz != 0.0) {
            tan_x += std::abs(rx / rz) * 0.25;
            tan_y += std::abs(ry / rz) * 0.25;
          }
        }
      }
      pass_text = std::format(
          "S_IBL_PASS (b53): _uEyeIndex {} (alignment {}), debug display {}, far plane {:.3f}, proj setup ({:.5f}, "
          "{:.5f}, {:.5f}, {:.5f}), viewport ({:.4f}, {:.4f}, {:.4f}, {:.4f}), noise ({}, {}, {}, {}); corner rays of "
          "_mInvProjMatrix[eye]: tan(half FOV) {:.4f} x {:.4f} vs DGI's camera (ssgi_state) {:.4f} x {:.4f}; the SSR "
          "pass's own constants (its eye, _mInvProjection) are not reachable from rt_poc",
          pass.eye, pass.eye_alignment, pass.debug_display, pass.far_plane, pass.proj_setup[0], pass.proj_setup[1],
          pass.proj_setup[2], pass.proj_setup[3], pass.viewport[0], pass.viewport[1], pass.viewport[2],
          pass.viewport[3], pass.noise[0], pass.noise[1], pass.noise[2], pass.noise[3], tan_x, tan_y,
          ssgi_state::g_tan_half_fov_x.load(std::memory_order_relaxed),
          ssgi_state::g_tan_half_fov_y.load(std::memory_order_relaxed));
    }
    std::string cluster_text = "cluster info (b52) not read";
    if (sm.read[0] == kProbeReadOk) {
      std::uint32_t mip[4] = {};
      float near_far[4] = {};
      float slices[2] = {};
      std::memcpy(mip, sm.setup.data() + kClusterInfoOffset + 272u, sizeof(mip));
      std::memcpy(slices, sm.setup.data() + kClusterInfoOffset + 288u, sizeof(slices));
      std::memcpy(near_far, sm.setup.data() + kClusterInfoOffset + 304u, sizeof(near_far));
      const std::uint64_t needed = static_cast<std::uint64_t>(mip[3]) * mip[2] * 3u;
      cluster_text = std::format(
          "cluster info (b52 _ClusterInfo): finest {}x{}x{} (width*height {}), so cells[] needs {} entries and b24 holds "
          "{}{}; z slice factor {:.5f} (1/log {:.5f}), near {:.4f}, far {:.2f}, coincident with camera {:.1f}",
          mip[0], mip[1], mip[2], mip[3], needed, storage_elements[kProbeCells],
          needed > storage_elements[kProbeCells] ? " (TOO FEW)" : "", slices[0], slices[1], near_far[0], near_far[2],
          near_far[3]);
    }
    sm.ibl_text = std::format(
        "cubemap probe: IBL array (b54, eye {}): {} of {} probes with nonzero extents ({} entries not finite); {} with a "
        "zone mask, {} blend two cubemaps (_fUVSpecularBlend != 0; _uUVSpecularEnable set in {}), {} skip the LsToWs "
        "rotation (_vfParameters.z > 0), {} have a parallax box holding the local origin, eye 0 and 1 matrices equal in "
        "{}; mat3(_mVsToLs[eye]) column lengths {:.4f}..{:.4f}, det {:.4f}..{:.4f} ({} within 1% of +-1); "
        "_mLsToWs * _mVsToLs[eye] vs the inverse camera view ({}): {}; _vfParameters x {:.3f}..{:.3f}, y {:.3f}..{:.3f}, "
        "z {:.3f}..{:.3f}, w {:.3f}..{:.3f}; texture indices up to {} (Specular0) and {} (Specular1 of blended probes), "
        "{} probes name a b4 element this set holds no view for. {}. {}",
        eye, nonzero, kIblCount, nonfinite, zoned, blended, uv_enabled, skip_rotation, holds_origin, mono_same,
        nonzero != 0u ? col_min : 0.0, col_max, nonzero != 0u ? det_min : 0.0, nonzero != 0u ? det_max : 0.0, rigid,
        view_source,
        view_ok && nonzero != 0u
            ? std::format("largest rotation entry error {:.5f}, largest translation error {:.4f}", rot_err_max,
                          trans_err_max)
            : std::string("not computed"),
        nonzero != 0u ? param_min[0] : 0.0, nonzero != 0u ? param_max[0] : 0.0, nonzero != 0u ? param_min[1] : 0.0,
        nonzero != 0u ? param_max[1] : 0.0, nonzero != 0u ? param_min[2] : 0.0, nonzero != 0u ? param_max[2] : 0.0,
        nonzero != 0u ? param_min[3] : 0.0, nonzero != 0u ? param_max[3] : 0.0, max_spec0, max_spec1, missing_view,
        pass_text, cluster_text);
    std::string probes;
    for (const auto& cand : candidates) {
      IblEntry e = {};
      std::memcpy(&e, sm.array.data() + static_cast<std::size_t>(cand.index) * sizeof(IblEntry), sizeof(IblEntry));
      const ProbeMat m = ProbeMatrix(e.vs_to_ls[eye]);
      double weight = 1.0;
      for (int k = 0; k < 3; ++k) {
        const double ratio = std::abs(m[12 + k] / static_cast<double>(e.extent_zone[k]));
        weight *= 1.0 - ProbeSmoothstep(e.parameters[0], 1.0, ratio);
      }
      std::string error = "not computed";
      if (view_ok) {
        const ProbeMat product = ProbeMultiply(ProbeMatrix(e.ls_to_ws), m);
        double rot = 0.0;
        for (int col = 0; col < 3; ++col) {
          for (int row = 0; row < 3; ++row) rot = std::max(rot, std::abs(product[col * 4 + row] - inv_view[col * 4 + row]));
        }
        const double dx = product[12] - inv_view[12], dy = product[13] - inv_view[13], dz = product[14] - inv_view[14];
        error = std::format("rotation {:.5f}, translation {:.4f}", rot, std::sqrt(dx * dx + dy * dy + dz * dz));
      }
      const auto zone = std::isfinite(e.extent_zone[3]) && e.extent_zone[3] >= 0.f && e.extent_zone[3] < 4.2e9f
                            ? static_cast<std::uint32_t>(e.extent_zone[3])
                            : 0u;
      const bool origin = e.box_min[0] <= 0.f && e.box_min[1] <= 0.f && e.box_min[2] <= 0.f && e.box_max[0] >= 0.f
                          && e.box_max[1] >= 0.f && e.box_max[2] >= 0.f;
      probes += std::format(
          "{}#{}: camera at ({:.2f}, {:.2f}, {:.2f}) local = {:.2f} of the extent (game weight {:.3f}); "
          "mat3(VsToLs) columns {:.4f}/{:.4f}/{:.4f}, det {:.4f}; LsToWs*VsToLs vs inverse view: {}; LsToWs column 3 "
          "({:.2f}, {:.2f}, {:.2f}); params ({:.3f}, {:.3f}, {:.3f}, {:.3f}); extent ({:.2f}, {:.2f}, {:.2f}), zones "
          "0x{:X}; box ({:.2f}, {:.2f}, {:.2f})..({:.2f}, {:.2f}, {:.2f}), holds the origin {}; textures {}/{} (uv "
          "enable {}, blend {:.3f}); cube {}{}",
          probes.empty() ? "cubemap probe: probes nearest the camera: " : " | ", cand.index, m[12], m[13], m[14],
          cand.outside, weight, ProbeColumnLength(m, 0), ProbeColumnLength(m, 1), ProbeColumnLength(m, 2),
          ProbeDeterminant3(m), error, e.ls_to_ws[12], e.ls_to_ws[13], e.ls_to_ws[14], e.parameters[0],
          e.parameters[1], e.parameters[2], e.parameters[3], e.extent_zone[0], e.extent_zone[1], e.extent_zone[2], zone,
          e.box_min[0], e.box_min[1], e.box_min[2], e.box_max[0], e.box_max[1], e.box_max[2], origin ? "yes" : "no",
          e.specular0, e.specular1, e.uv_enable, e.uv_blend,
          describe(has_view(e.specular0) ? set.cubes[e.specular0].first : 0u),
          e.uv_blend != 0.f ? std::format("; second cube {}", describe(has_view(e.specular1) ? set.cubes[e.specular1].first : 0u))
                            : std::string());
    }
    sm.probes_text = std::move(probes);
  }
}

// Once per pipeline layout seen at a cubemap draw: the pass's layouts (logged for the first 4).
// A set-0 layout without the signature is marked here, so later sets of it are tracked.
void ProbeNoteLayout(const CubemapCapture& c, const ThreadState& s) {
  if (g_probe_layout_seen.exchange(c.layout, std::memory_order_relaxed) == c.layout) return;
  std::vector<std::uint64_t> set_layouts;
  std::optional<ProbeSetLayout> set0;
  std::optional<std::pair<std::uint32_t, std::uint32_t>> push;
  bool marked = false;
  {
    auto& layouts = Layouts();
    const std::unique_lock lock(layouts.mutex);
    const auto pipeline = layouts.pipeline_layouts.find(c.layout);
    if (pipeline != layouts.pipeline_layouts.end()) set_layouts = pipeline->second;
    if (!set_layouts.empty()) {
      const auto found = layouts.probe_sets.find(set_layouts[0]);
      if (found != layouts.probe_sets.end()) {
        if (!found->second.cube) {
          found->second.cube = true;
          if (found->second.cube_capacity == 0u) found->second.cube_capacity = kMaxCubeElements;
          marked = true;
        }
        set0 = found->second;
      }
    }
    const auto found_push = layouts.probe_push.find(c.layout);
    if (found_push != layouts.probe_push.end()) push = found_push->second;
  }
  std::uint64_t created_with = 0u;
  {
    auto& t = Probe();
    const std::lock_guard lock(t.mutex);
    const auto found = t.pipeline_layouts.find(c.pipeline);
    if (found != t.pipeline_layouts.end()) created_with = found->second;
    if (marked && c.set0 != 0u && t.sets.count(c.set0) == 0u) {
      const std::uint64_t frame = g_probe_frame.load(std::memory_order_relaxed);
      ProbeEvictLocked(t, frame);
      ProbeSet fresh;
      fresh.layout = set_layouts[0];
      fresh.capacity = set0->cube_capacity;
      fresh.allocated_frame = frame;
      fresh.from_draw = true;
      t.sets[c.set0] = std::move(fresh);
      g_probe_tracked_sets.store(t.sets.size(), std::memory_order_relaxed);
    }
  }
  if (g_probe_layout_logs.fetch_add(1u, std::memory_order_relaxed) >= 4u) return;
  std::string sets_text;
  for (std::size_t i = 0u; i < set_layouts.size(); ++i) {
    sets_text += std::format("{}0x{:X}", i == 0u ? "" : ", ", set_layouts[i]);
  }
  std::string bindings_text = "not recorded (no binding 54 and no array at binding 4)";
  if (set0.has_value()) {
    bindings_text.clear();
    for (const auto& b : set0->bindings) {
      bindings_text += std::format("{}b{} {} x{} stages 0x{:X} flags 0x{:X}", bindings_text.empty() ? "" : ", ", b.binding,
                                   DescriptorTypeName(b.type), b.count, b.stages, b.flags);
    }
  }
  std::string dynamic_text;
  for (const std::uint32_t binding : {52u, 53u, 54u}) {
    const auto index = DynamicIndex(FromOpaque<VkPipelineLayout>(c.layout), 0u, 0u, binding);
    dynamic_text += std::format("{}b{} {}", dynamic_text.empty() ? "" : ", ", binding,
                                index.has_value() ? std::format("#{}", *index) : std::string("-"));
  }
  Log(std::format(
      "cubemap probe: cubemap pass (pixel shader 0x{:08X}) pipeline 0x{:X} (created with layout {}), bound with "
      "pipeline layout 0x{:X}: {} sets ({}), push constants {}; set 0 layout {} (flags 0x{:X}{}; {}): {}; dynamic "
      "offsets in the set-0 bind: {} ({})",
      kCubemapShaderHash, c.pipeline, created_with != 0u ? std::format("0x{:X}", created_with) : std::string("unknown"),
      c.layout, set_layouts.size(), sets_text,
      push.has_value() ? std::format("{} ranges, {} bytes", push->first, push->second) : std::string("unknown"),
      set_layouts.empty() ? std::string("unknown") : std::format("0x{:X}", set_layouts[0]),
      set0.has_value() ? set0->flags : 0u,
      set0.has_value() && (set0->flags & VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT) != 0u
          ? ", update-after-bind pool"
          : "",
      !set0.has_value()      ? "not a probe candidate"
      : set0->cube_at_creation ? "cubemap signature seen at creation"
                               : "marked as the cubemap layout at this draw",
      bindings_text, s.set0_dynamic_total, dynamic_text));
}

// ---- Cubemap aiming (RtPocAim=1): this frame's cubemap pass, for the aim trace's set 3 ----------
struct AimCapture {
  std::uint64_t set = 0u;
  std::uint64_t set_layout = 0u;
  std::array<std::uint32_t, 3> dynamic = {};
  std::uint64_t frame = 0u;  // g_probe_frame (presents so far) when it was recorded
  bool valid = false;        // set 0 of a layout whose only dynamic bindings are b52, b53, b54, with 3 offsets
};
std::mutex g_aim_mutex;
AimCapture g_aim_capture;
std::atomic<bool> g_aim_live{true};
std::atomic<std::uint64_t> g_aim_used{0u};     // aim traces recorded (5-s window)
std::atomic<std::uint64_t> g_aim_missing{0u};  // aiming on, but no capture of this frame (plain trace)

[[nodiscard]] bool AimAtStartup() {
  static const bool on = [] {
    float value = 0.f;
    (void)ReadConfig("RtPocAim", value);
    return value >= 0.5f;
  }();
  return on;
}

[[nodiscard]] bool AimDebugAtStartup() {  // "aim everything" (rt_jobs.flags bit 1)
  static const bool on = [] {
    float value = 0.f;
    (void)ReadConfig("RtPocAimDebug", value);
    return value >= 0.5f;
  }();
  return on;
}

// The cubemap pass's set 0: its set layout, if its dynamic bindings are exactly b52, b53, b54.
[[nodiscard]] std::uint64_t AimSetLayout(std::uint64_t pipeline_layout) {
  auto& layouts = Layouts();
  const std::shared_lock lock(layouts.mutex);
  const auto pipeline = layouts.pipeline_layouts.find(pipeline_layout);
  if (pipeline == layouts.pipeline_layouts.end() || pipeline->second.empty()) return 0u;
  const auto set_layout = layouts.set_layouts.find(pipeline->second[0]);
  if (set_layout == layouts.set_layouts.end() || set_layout->second.size() != 3u) return 0u;
  constexpr std::array<std::uint32_t, 3> kBindings = {52u, 53u, 54u};
  for (std::size_t i = 0u; i < 3u; ++i) {
    if (set_layout->second[i].binding != kBindings[i] || set_layout->second[i].count != 1u) return 0u;
  }
  return pipeline->second[0];
}

// Band-aid item 10 (Dec 12 2026, test builds with the cubemap probe, RtPocCubeProbe=1): the planned Cubemap Occlusion
// pass would run before the game's SSR composite (compute 0x9FAEC0C2), which reads the cubemap pass's image. Counted:
// composites dispatched in the same command buffer as the last cubemap draw (the pass can be recorded there), in
// another one, and with no cubemap draw seen yet. Logged with the cubemap probe's 5-s line.
constexpr std::uint32_t kSsrCompositeShaderHash = game_shaders::kSsrComposite;
std::atomic<std::uint64_t> g_last_cubemap_cb{0u};
std::atomic<std::uint64_t> g_composite_same_cb{0u};
std::atomic<std::uint64_t> g_composite_other_cb{0u};
std::atomic<std::uint64_t> g_composite_no_cubemap{0u};

// The game's cubemap draw (command_action callback on pixel shader 0x32EC9A05).
void OnCubemapDraw(reshade::api::command_list* cmd_list) {
  if (cmd_list == nullptr) return;
  const std::uint64_t cb = cmd_list->get_native();
  g_last_cubemap_cb.store(cb, std::memory_order_relaxed);
  auto& s = StateFor(cb);
  if (AimAtStartup() || ReflectionGlassEnabled()) {  // RT glass (Dec 8 2026): the game's cubemap term on glass
    AimCapture a;
    a.set = s.set0;
    a.set_layout = s.set0_layout != 0u ? AimSetLayout(s.set0_layout) : 0u;
    a.frame = g_probe_frame.load(std::memory_order_relaxed);
    a.valid = a.set != 0u && a.set_layout != 0u && s.set0_dynamic_total == 3u && s.set0_dynamic_count == 3u;
    for (std::size_t i = 0u; i < 3u; ++i) a.dynamic[i] = s.set0_dynamic[i];
    const std::lock_guard lock(g_aim_mutex);
    g_aim_capture = a;
  }
  if (!CubeProbeLogging()) return;  // the rest is the probe's log only
  CubemapCapture c;
  c.command_buffer = cb;
  c.set0 = s.set0;
  c.layout = s.set0_layout;
  c.pipeline = s.graphics_pipeline;
  c.record_seq = g_probe_seq.fetch_add(1u, std::memory_order_relaxed) + 1u;
  c.record_frame = g_probe_frame.load(std::memory_order_relaxed);
  c.size_key = s.depth_key != 0u ? s.depth_key : s.viewport_key;
  c.in_render_pass = s.depth_key != 0u;
  g_probe_frame_draws.fetch_add(1u, std::memory_order_relaxed);
  std::uint64_t none = 0u;
  g_probe_frame_first_seq.compare_exchange_strong(none, c.record_seq, std::memory_order_relaxed);
  if (c.layout != 0u) ProbeNoteLayout(c, s);
  if (c.set0 != 0u) {
    auto& t = Probe();
    const std::lock_guard lock(t.mutex);
    const auto found = t.sets.find(c.set0);
    if (found != t.sets.end()) found->second.last_draw_frame = c.record_frame;
  }
  if (g_probe_want_sample.exchange(false, std::memory_order_acq_rel)) {
    const std::lock_guard lock(g_probe_sample_mutex);
    ProbeTakeSampleLocked(cmd_list, s, c);
    c.sampled = true;
  }
  if (!s.list) s.list = ListFor(cb);
  if (s.list->cubemaps.size() < 64u) s.list->cubemaps.push_back(c);
}

namespace command_action = renodx::utils::command_action;

struct CubemapDrawCallback {
  template <typename Arguments>
    requires(std::is_same_v<Arguments, command_action::DrawArguments>
             || std::is_same_v<Arguments, command_action::DrawIndexedArguments>)
  [[nodiscard]] command_action::CallbackResult<command_action::CommandContext<Arguments>> operator()(
      command_action::CommandContext<Arguments>& context) const {
    try {
      OnCubemapDraw(context.cmd_list);
    } catch (...) {
    }
    return {};  // the draw runs unchanged
  }
};

struct SsrCompositeCallback {
  template <typename Arguments>
    requires(std::is_same_v<Arguments, command_action::DispatchArguments>)
  [[nodiscard]] command_action::CallbackResult<command_action::CommandContext<Arguments>> operator()(
      command_action::CommandContext<Arguments>& context) const {
    if (context.cmd_list != nullptr) {
      const std::uint64_t cb = context.cmd_list->get_native();
      const std::uint64_t cubemap_cb = g_last_cubemap_cb.load(std::memory_order_relaxed);
      (cubemap_cb == 0u     ? g_composite_no_cubemap
       : cubemap_cb == cb   ? g_composite_same_cb
                            : g_composite_other_cb)
          .fetch_add(1u, std::memory_order_relaxed);
    }
    return {};  // the dispatch runs unchanged
  }
};

// One-off: the member offsets of the IBL structs in a pixel shader's SPIR-V (when it carries
// names), against the std140 layout the probe decodes.
std::atomic<std::uint32_t> g_probe_spirv_logs{0u};
std::atomic<std::uint32_t> g_probe_spirv_shaders{0u};

void ProbeCheckIblSpirv(const void* code, std::size_t size, std::uint64_t pipeline) {
  if (code == nullptr || size < 20u || (size % 4u) != 0u) return;
  const std::string_view text(static_cast<const char*>(code), size);
  if (text.find("S_IBL") == std::string_view::npos) return;
  const auto* words = static_cast<const std::uint32_t*>(code);
  const std::size_t count = size / 4u;
  if (words[0] != 0x07230203u) return;
  struct Expected {
    const char* name;
    std::vector<std::uint32_t> offsets;
  };
  const std::array<Expected, 4> expected = {{
      {"S_IBL", {0u, 128u, 192u, 208u, 224u, 240u, 256u, 260u, 264u, 268u}},
      {"S_IBL_PASS", {0u, 128u, 144u, 160u, 176u, 180u, 184u, 188u}},
      {"S_CLUSTER_INFO",
       {0u, 128u, 192u, 256u, 272u, 276u, 280u, 284u, 288u, 292u, 296u, 300u, 304u, 308u, 312u, 316u}},
      {"S_CLUSTER_LIGHT_SETUP_INFO", {0u, 1520u}},
  }};
  std::unordered_map<std::uint32_t, std::string> names;
  std::unordered_map<std::uint64_t, std::uint32_t> offsets;
  std::unordered_map<std::uint32_t, std::uint32_t> strides;
  std::unordered_map<std::uint32_t, std::vector<std::uint32_t>> structs;
  for (std::size_t i = 5u; i < count;) {
    const std::uint32_t op = words[i] & 0xFFFFu;
    const std::uint32_t length = words[i] >> 16u;
    if (length == 0u || i + length > count) break;
    const std::uint32_t* args = words + i + 1u;
    const std::size_t argc = length - 1u;
    switch (op) {
      case 5u:  // OpName
        if (argc >= 2u) {
          std::string name = SpirvString(args + 1, argc - 1u);
          if (name.rfind("S_", 0) == 0) names[args[0]] = std::move(name);
        }
        break;
      case 71u:  // OpDecorate ArrayStride
        if (argc >= 3u && args[1] == 6u) strides[args[0]] = args[2];
        break;
      case 72u:  // OpMemberDecorate Offset
        if (argc >= 4u && args[2] == 35u) offsets[(static_cast<std::uint64_t>(args[0]) << 32u) | args[1]] = args[3];
        break;
      case 30u:  // OpTypeStruct
        if (argc >= 1u) structs[args[0]] = std::vector<std::uint32_t>(args + 1, args + argc);
        break;
      default:
        break;
    }
    i += length;
  }
  std::string result;
  bool all_match = true;
  bool found_any = false;
  for (const auto& want : expected) {
    for (const auto& [id, name] : names) {
      if (name != want.name || offsets.count(static_cast<std::uint64_t>(id) << 32u) == 0u) continue;
      found_any = true;
      std::string got;
      bool match = true;
      for (std::uint32_t member = 0u; member < want.offsets.size(); ++member) {
        const auto found = offsets.find((static_cast<std::uint64_t>(id) << 32u) | member);
        const std::uint32_t value = found != offsets.end() ? found->second : UINT32_MAX;
        if (value != want.offsets[member]) match = false;
        got += std::format("{}{}", member == 0u ? "" : "/", value == UINT32_MAX ? std::string("?") : std::to_string(value));
      }
      all_match = all_match && match;
      result += std::format("{}{} {}{}", result.empty() ? "" : "; ", name, match ? "matches" : "DIFFERS:", match ? "" : " " + got);
      break;
    }
  }
  for (const auto& [id, name] : names) {
    if (name != "S_IBL_ARRAY") continue;
    const auto members = structs.find(id);
    if (members == structs.end() || members->second.empty()) continue;
    const auto stride = strides.find(members->second[0]);
    if (stride == strides.end()) continue;
    const bool match = stride->second == sizeof(IblEntry);
    all_match = all_match && match;
    found_any = true;
    result += std::format("; S_IBL_ARRAY stride {}{}", stride->second, match ? " matches" : " DIFFERS");
    break;
  }
  if (!found_any) {
    if (g_probe_spirv_shaders.fetch_add(1u, std::memory_order_relaxed) == 0u) {
      Log("cubemap probe: a pixel shader names S_IBL but its SPIR-V has no member offsets to compare");
    }
    return;
  }
  // The first shader with offsets, and up to 3 that differ.
  static std::atomic<bool> logged_first{false};
  if (!logged_first.exchange(true) || (!all_match && g_probe_spirv_logs.fetch_add(1u, std::memory_order_relaxed) < 3u)) {
    Log(std::format("cubemap probe: IBL struct offsets in the SPIR-V of pipeline 0x{:X}'s pixel shader vs the probe's "
                    "std140 layout: {}",
                    pipeline, result));
  }
}

// One-off (device creation): the descriptor-indexing features the game enabled and the GPU's support.
void ProbeLogDeviceFeatures(VkInstance instance, VkPhysicalDevice physical_device,
                            PFN_vkGetInstanceProcAddr get_instance_proc_addr, const VkDeviceCreateInfo* info) {
  struct Features {
    bool runtime_array = false, partially_bound = false, sampled_nonuniform = false, storage_nonuniform = false;
    bool ubo_uab = false, sampled_uab = false, storage_uab = false, unused_pending = false, variable_count = false;
  };
  const auto take = [](Features* f, const auto& s) {
    f->runtime_array |= s.runtimeDescriptorArray != VK_FALSE;
    f->partially_bound |= s.descriptorBindingPartiallyBound != VK_FALSE;
    f->sampled_nonuniform |= s.shaderSampledImageArrayNonUniformIndexing != VK_FALSE;
    f->storage_nonuniform |= s.shaderStorageBufferArrayNonUniformIndexing != VK_FALSE;
    f->ubo_uab |= s.descriptorBindingUniformBufferUpdateAfterBind != VK_FALSE;
    f->sampled_uab |= s.descriptorBindingSampledImageUpdateAfterBind != VK_FALSE;
    f->storage_uab |= s.descriptorBindingStorageBufferUpdateAfterBind != VK_FALSE;
    f->unused_pending |= s.descriptorBindingUpdateUnusedWhilePending != VK_FALSE;
    f->variable_count |= s.descriptorBindingVariableDescriptorCount != VK_FALSE;
  };
  const auto text = [](const Features& f) {
    return std::format(
        "runtimeDescriptorArray {}, descriptorBindingPartiallyBound {}, shaderSampledImageArrayNonUniformIndexing {}, "
        "shaderStorageBufferArrayNonUniformIndexing {}, update after bind: uniform buffers {}, sampled images {}, "
        "storage buffers {}, descriptorBindingUpdateUnusedWhilePending {}, descriptorBindingVariableDescriptorCount {}",
        OnOff(f.runtime_array), OnOff(f.partially_bound), OnOff(f.sampled_nonuniform), OnOff(f.storage_nonuniform),
        OnOff(f.ubo_uab), OnOff(f.sampled_uab), OnOff(f.storage_uab), OnOff(f.unused_pending),
        OnOff(f.variable_count));
  };
  Features enabled;
  bool dynamic_indexing = false, indexing12 = false, extension = false;
  std::string sources;
  if (info != nullptr) {
    if (info->pEnabledFeatures != nullptr) {
      dynamic_indexing = info->pEnabledFeatures->shaderSampledImageArrayDynamicIndexing != VK_FALSE;
    }
    for (auto* p = static_cast<const VkBaseInStructure*>(info->pNext); p != nullptr; p = p->pNext) {
      if (p->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES) {
        const auto& f = *reinterpret_cast<const VkPhysicalDeviceVulkan12Features*>(p);
        take(&enabled, f);
        indexing12 |= f.descriptorIndexing != VK_FALSE;
        sources += sources.empty() ? "Vulkan 1.2 features" : ", Vulkan 1.2 features";
      } else if (p->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES) {
        take(&enabled, *reinterpret_cast<const VkPhysicalDeviceDescriptorIndexingFeatures*>(p));
        sources += sources.empty() ? "descriptor-indexing features" : ", descriptor-indexing features";
      } else if (p->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2) {
        dynamic_indexing |=
            reinterpret_cast<const VkPhysicalDeviceFeatures2*>(p)->features.shaderSampledImageArrayDynamicIndexing
            != VK_FALSE;
      }
    }
    for (std::uint32_t i = 0u; i < info->enabledExtensionCount && info->ppEnabledExtensionNames != nullptr; ++i) {
      const char* name = info->ppEnabledExtensionNames[i];
      if (name != nullptr && std::strcmp(name, VK_EXT_DESCRIPTOR_INDEXING_EXTENSION_NAME) == 0) extension = true;
    }
  }
  std::string supported_text = "not queried";
  std::string limits_text = "not queried";
  if (get_instance_proc_addr != nullptr && physical_device != VK_NULL_HANDLE) {
    auto features2 = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(
        get_instance_proc_addr(instance, "vkGetPhysicalDeviceFeatures2"));
    if (features2 == nullptr) {
      features2 = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(
          get_instance_proc_addr(instance, "vkGetPhysicalDeviceFeatures2KHR"));
    }
    if (features2 != nullptr) {
      VkPhysicalDeviceDescriptorIndexingFeatures indexing = {};
      indexing.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES;
      VkPhysicalDeviceFeatures2 all = {};
      all.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
      all.pNext = &indexing;
      features2(physical_device, &all);
      Features supported;
      take(&supported, indexing);
      supported_text = text(supported);
    }
    auto properties2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
        get_instance_proc_addr(instance, "vkGetPhysicalDeviceProperties2"));
    if (properties2 == nullptr) {
      properties2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
          get_instance_proc_addr(instance, "vkGetPhysicalDeviceProperties2KHR"));
    }
    if (properties2 != nullptr) {
      VkPhysicalDeviceDescriptorIndexingProperties indexing = {};
      indexing.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_PROPERTIES;
      VkPhysicalDeviceProperties2 all = {};
      all.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
      all.pNext = &indexing;
      properties2(physical_device, &all);
      const auto& l = all.properties.limits;
      limits_text = std::format(
          "API {}.{}, per stage: samplers {}, sampled images {}; per set: sampled images {}; bound sets {}; update after "
          "bind: per-stage sampled images {}, per-set sampled images {}, descriptors in all pools {}",
          VK_API_VERSION_MAJOR(all.properties.apiVersion), VK_API_VERSION_MINOR(all.properties.apiVersion),
          l.maxPerStageDescriptorSamplers, l.maxPerStageDescriptorSampledImages, l.maxDescriptorSetSampledImages,
          l.maxBoundDescriptorSets, indexing.maxPerStageDescriptorUpdateAfterBindSampledImages,
          indexing.maxDescriptorSetUpdateAfterBindSampledImages, indexing.maxUpdateAfterBindDescriptorsInAllPools);
    }
  }
  Log(std::format("cubemap probe: device features the game enabled (from {}): {}; shaderSampledImageArrayDynamicIndexing "
                  "{}; descriptorIndexing (1.2) {}; VK_EXT_descriptor_indexing {}",
                  sources.empty() ? std::string("no Vulkan 1.2 or descriptor-indexing struct") : sources, text(enabled),
                  OnOff(dynamic_indexing), OnOff(indexing12), extension ? "enabled" : "not enabled"));
  Log(std::format("cubemap probe: the GPU supports: {}; limits: {}", supported_text, limits_text));
}

