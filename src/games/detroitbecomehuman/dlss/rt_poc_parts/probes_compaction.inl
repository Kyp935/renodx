// Cubemap probe frame order, the RTAO probe, compaction.
// Part of rt_poc.cpp: included at its original place inside it (rebuild Phase 2, Dec 11 2026: the code
// was moved unchanged, in the same order; not a standalone header).

// ---- Cubemap probe (RtPoc=4, log only): frame order (under g_scene_mutex) ------------------------
// Per frame (present to present): the cubemap draws' CPU record order against the SSR pass's scene
// record, and their submits against the SSR command buffer's.
enum ProbeSsrState : std::uint8_t {
  kSsrEarlierSubmit,     // a cubemap draw was submitted in an earlier vkQueueSubmit this frame
  kSsrSameSubmitBefore,  // same vkQueueSubmit, its command buffer earlier in the list
  kSsrSameSubmitAfter,   // same vkQueueSubmit, later in the list
  kSsrInsideBefore,      // inside the SSR command buffer (or one it executes), recorded before the SSR pass
  kSsrInsideAfter,       // ... recorded after it
  kSsrNotSubmitted,      // recorded this frame, not submitted yet
  kSsrNone,              // no cubemap draw recorded this frame yet
  kSsrStates
};
constexpr std::array<const char*, kSsrStates> kSsrStateNames = {
    "earlier submit",         "same submit, earlier command buffer", "same submit, later command buffer",
    "inside it, before SSR",  "inside it, after SSR",                "recorded, not submitted yet",
    "none recorded yet"};

struct ProbeFrame {
  std::uint32_t submits = 0u;
  std::uint32_t capture_submits = 0u;  // cubemap draws submitted
  std::uint32_t capture_submit = 0u;   // the submit (1-based) of the first
  std::uint32_t capture_cb_index = UINT32_MAX;
  std::uint32_t capture_cb_count = 0u;
  bool capture_secondary = false;
  bool capture_in_ssr_cb = false;
  std::uint64_t capture_seq = 0u;
  std::uint64_t capture_record_frame = 0u;
  std::uint32_t ssr_records = 0u;
  std::uint64_t ssr_record_seq = 0u;  // the first SSR scene record's record order
  std::uint32_t ssr_submit = 0u;      // the submit (1-based) holding the first SSR command buffer
  std::uint32_t ssr_cb_index = 0u;
  std::uint32_t ssr_cb_count = 0u;
  int ssr_state = -1;
};

struct ProbeOrderWindow {
  std::uint64_t frames = 0u, draws = 0u;
  std::array<std::uint64_t, 4> frames_by_draws = {};  // 0, 1, 2, 3+ draws
  std::uint64_t submitted = 0u, primary = 0u, secondary = 0u, secondary_of_ssr = 0u, in_render_pass = 0u;
  std::uint64_t record_before = 0u, record_after = 0u, no_ssr_record = 0u;
  std::array<std::uint64_t, kSsrStates> ssr_states = {};
  std::uint64_t ssr_submits = 0u, recorded_by_ssr = 0u, submitted_by_ssr = 0u;
};

struct ProbeOrder {
  ProbeFrame frame;
  ProbeFrame last;
  std::uint32_t last_draws = 0u;
  std::uint64_t last_first_seq = 0u;
  ProbeOrderWindow window;
  std::uint64_t last_ssr_cb = 0u;
  std::uint64_t last_ssr_seq = 0u;
  std::uint64_t last_log_ms = 0u;
};

ProbeOrder g_probe_order;

struct ProbeSubmitted {
  std::shared_ptr<CbRecords> list;
  std::uint64_t command_buffer = 0u;
  std::uint64_t root = 0u;  // the submitted primary it belongs to (itself for a primary)
};

// RecordReflectionScene (under g_scene_mutex).
void ProbeNoteSsrRecordLocked(std::uint64_t command_buffer) {
  auto& p = g_probe_order;
  const std::uint64_t seq = g_probe_seq.fetch_add(1u, std::memory_order_relaxed) + 1u;
  if (p.frame.ssr_records++ == 0u) p.frame.ssr_record_seq = seq;
  p.last_ssr_cb = command_buffer;
  p.last_ssr_seq = seq;
}

// At the sampled draw's submit: do b52-b54 still hold what they held when the draw was recorded?
void ProbeCompareAtSubmit(std::uint64_t device, const CubemapCapture& c) {
  const std::lock_guard lock(g_probe_sample_mutex);
  auto& sm = g_probe_sample;
  if (!sm.valid || sm.submit_checked || sm.record_seq != c.record_seq) return;
  sm.submit_checked = true;
  std::string text = "; at its command buffer's submit:";
  const std::array<const std::vector<std::uint8_t>*, 3> before = {&sm.setup, &sm.pass, &sm.array};
  std::vector<std::uint8_t> now;
  for (std::size_t i = 0u; i < 3u; ++i) {
    if (sm.read[i] != kProbeReadOk) {
      text += std::format(" b{} not read at the draw;", 52u + i);
      continue;
    }
    now.assign(before[i]->size(), 0u);
    std::uint64_t mapped = 0u;
    const ProbeRead read = ProbeReadGame(device, sm.ubo[i], sm.dynamic[i], before[i]->size(), now.data(), &mapped,
                                         kProbeUboNames[i]);
    if (read != kProbeReadOk) {
      text += std::format(" b{} {};", 52u + i, kProbeReadNames[read]);
      continue;
    }
    std::size_t changed = 0u;
    for (std::size_t k = 0u; k < now.size(); ++k) changed += now[k] != (*before[i])[k] ? 1u : 0u;
    text += changed == 0u ? std::format(" b{} unchanged;", 52u + i)
                          : std::format(" b{} {} of {} bytes changed;", 52u + i, changed, now.size());
  }
  sm.submit_text = std::move(text);
}

// OnSubmit (under g_scene_mutex): `captured` are the submitted lists holding cubemap draws.
void ProbeOnSubmitLocked(VkDevice device, const std::vector<std::uint64_t>& command_buffers,
                         const std::vector<ProbeSubmitted>& captured) {
  auto& p = g_probe_order;
  ++p.frame.submits;
  std::uint32_t ssr_index = UINT32_MAX;
  std::uint64_t ssr_cb = 0u;
  const std::lock_guard ssr_lock(g_ssr_cbs_mutex);
  for (std::size_t i = 0u; i < command_buffers.size(); ++i) {
    if (g_ssr_cbs.count(command_buffers[i]) != 0u) {
      ssr_index = static_cast<std::uint32_t>(i);
      ssr_cb = command_buffers[i];
      break;
    }
  }
  const auto index_of = [&command_buffers](std::uint64_t cb) {
    for (std::size_t i = 0u; i < command_buffers.size(); ++i) {
      if (command_buffers[i] == cb) return static_cast<std::uint32_t>(i);
    }
    return UINT32_MAX;
  };
  std::uint32_t here = 0u;
  std::uint32_t first_index = UINT32_MAX;
  bool inside_before = false, inside_after = false;
  for (const auto& entry : captured) {
    const bool primary = entry.root == entry.command_buffer;
    const std::uint32_t root_index = index_of(entry.root);
    for (const auto& c : entry.list->cubemaps) {
      ++here;
      auto& w = p.window;
      ++w.submitted;
      ++(primary ? w.primary : w.secondary);
      if (!primary && ssr_cb != 0u && entry.root == ssr_cb) ++w.secondary_of_ssr;
      if (c.in_render_pass) ++w.in_render_pass;
      first_index = std::min(first_index, root_index);
      if (p.frame.capture_submits++ == 0u) {
        p.frame.capture_submit = p.frame.submits;
        p.frame.capture_cb_index = root_index;
        p.frame.capture_cb_count = static_cast<std::uint32_t>(command_buffers.size());
        p.frame.capture_secondary = !primary;
        p.frame.capture_in_ssr_cb = ssr_cb != 0u && entry.root == ssr_cb;
        p.frame.capture_seq = c.record_seq;
        p.frame.capture_record_frame = c.record_frame;
      }
      if (ssr_cb != 0u && entry.root == ssr_cb) {
        if (p.last_ssr_cb == ssr_cb && c.record_seq < p.last_ssr_seq) {
          inside_before = true;
        } else {
          inside_after = true;
        }
      }
      if (c.sampled) ProbeCompareAtSubmit(Opaque(device), c);
    }
  }
  if (ssr_index == UINT32_MAX || p.frame.ssr_submit != 0u) return;
  p.frame.ssr_submit = p.frame.submits;
  p.frame.ssr_cb_index = ssr_index;
  p.frame.ssr_cb_count = static_cast<std::uint32_t>(command_buffers.size());
  ProbeSsrState state = kSsrNone;
  if (p.frame.capture_submits > here) {
    state = kSsrEarlierSubmit;
  } else if (inside_before) {
    state = kSsrInsideBefore;
  } else if (inside_after) {
    state = kSsrInsideAfter;
  } else if (here > 0u) {
    state = first_index < ssr_index ? kSsrSameSubmitBefore : kSsrSameSubmitAfter;
  } else if (g_probe_frame_draws.load(std::memory_order_relaxed) > 0u) {
    state = kSsrNotSubmitted;
  }
  p.frame.ssr_state = state;
  auto& w = p.window;
  ++w.ssr_submits;
  ++w.ssr_states[state];
  if (state != kSsrNone) ++w.recorded_by_ssr;
  if (state <= kSsrInsideAfter) ++w.submitted_by_ssr;
}

void ProbeLogWindowLocked(std::uint64_t now) {
  auto& p = g_probe_order;
  const auto& w = p.window;
  const auto& f = p.last;
  std::string states;
  for (std::size_t i = 0u; i < kSsrStates; ++i) {
    states += std::format("{}{} {}", i == 0u ? "" : ", ", kSsrStateNames[i], w.ssr_states[i]);
  }
  std::string last = std::format("{} cubemap draw(s){}, {} SSR scene record(s){}, {} submits", p.last_draws,
                                 p.last_first_seq != 0u ? std::format(" (first at record #{})", p.last_first_seq)
                                                        : std::string(),
                                 f.ssr_records,
                                 f.ssr_record_seq != 0u ? std::format(" (first at record #{})", f.ssr_record_seq)
                                                        : std::string(),
                                 f.submits);
  if (f.capture_submits != 0u) {
    last += std::format("; cubemap draw #{} (recorded in frame {}) submitted in submit {} ({} command buffer {} of {}{})",
                        f.capture_seq, f.capture_record_frame, f.capture_submit,
                        f.capture_secondary ? "secondary of" : "primary",
                        f.capture_cb_index != UINT32_MAX ? std::to_string(f.capture_cb_index + 1u) : std::string("?"),
                        f.capture_cb_count, f.capture_in_ssr_cb ? ", the SSR command buffer" : "");
  } else {
    last += "; no cubemap draw submitted";
  }
  if (f.ssr_submit != 0u) {
    last += std::format("; SSR command buffer in submit {} (command buffer {} of {}): {}", f.ssr_submit,
                        f.ssr_cb_index + 1u, f.ssr_cb_count,
                        f.ssr_state >= 0 ? kSsrStateNames[static_cast<std::size_t>(f.ssr_state)] : "?");
  } else {
    last += "; no SSR command buffer submitted (screen-space view, or the trace not recorded)";
  }
  std::string failures;
  for (std::size_t i = 1u; i < kProbeReadKinds; ++i) {
    const std::uint64_t n = g_probe_read_counts[i].load(std::memory_order_relaxed);
    if (n != 0u) failures += std::format("{}{} {}", failures.empty() ? "" : ", ", kProbeReadNames[i], n);
  }
  Log(std::format(
      "cubemap probe: order over {} frames ({:.1f} s): cubemap draws {} (frames with 0/1/2/3+: {}/{}/{}/{}); "
      "submitted {}: primary {} ({} in a render pass begun there), secondary {} ({} executed by the SSR command "
      "buffer); CPU record order vs the SSR scene record of the frame: before {}, after {}, frames with a cubemap draw "
      "but no SSR record {}; at the SSR command buffer's submit ({} frames): {}; so this frame's cubemap draw was "
      "recorded by then in {} and submitted by then in {} of them; last frame: {}; constant-buffer read failures since "
      "start: {}",
      w.frames, static_cast<double>(now - p.last_log_ms) / 1000.0, w.draws, w.frames_by_draws[0], w.frames_by_draws[1],
      w.frames_by_draws[2], w.frames_by_draws[3], w.submitted, w.primary, w.in_render_pass, w.secondary,
      w.secondary_of_ssr, w.record_before, w.record_after, w.no_ssr_record, w.ssr_submits, states, w.recorded_by_ssr,
      w.submitted_by_ssr, last, failures.empty() ? std::string("none") : failures));
  // Descriptor writes over all tracked cubemap sets.
  ProbeWriteCounters wc;
  std::size_t tracked = 0u, templates = 0u, samplers = 0u, alive = 0u;
  {
    auto& t = Probe();
    const std::lock_guard lock(t.mutex);
    wc = t.window;
    t.window = {};
    tracked = t.sets.size();
    templates = t.templates.size();
    samplers = t.samplers.size();
    alive = t.alive_views.size();
  }
  const std::string writes = std::format(
      "; all cubemap sets over the 5 s: {} allocated (tracked now {}, evicted {}), b4 elements written plain {} / "
      "template {} / copy {} (copied from untracked sets or other bindings {}), highest index {}, an index got another "
      "view {} times, b4 views destroyed {}, elements past the layout's count {} (ignored); buffer descriptors {}, zone "
      "descriptors {}; samplers seen {}, views known alive {}, templates for candidate layouts {}",
      wc.sets_allocated, tracked, wc.evicted, wc.plain_elements, wc.template_elements, wc.copy_elements,
      wc.copy_unknown, wc.any_index ? std::to_string(wc.max_index) : std::string("-"), wc.view_changes,
      wc.views_destroyed, wc.beyond, wc.buffer_writes, wc.zone_writes, samplers, alive, templates);
  Log(std::format("cubemap probe: the game's SSR composite 0x9FAEC0C2 (5 s): in the cubemap draw's command buffer {}, "
                  "in another {}, before any cubemap draw {} (band-aid item 10)",
                  g_composite_same_cb.exchange(0u, std::memory_order_relaxed),
                  g_composite_other_cb.exchange(0u, std::memory_order_relaxed),
                  g_composite_no_cubemap.exchange(0u, std::memory_order_relaxed)));
  const std::lock_guard lock(g_probe_sample_mutex);
  auto& sm = g_probe_sample;
  if (!sm.valid) {
    Log("cubemap probe: no cubemap draw (pixel shader 0x32EC9A05) since the last sample" + writes);
    return;
  }
  Log(sm.capture_text + (sm.submit_checked ? sm.submit_text : std::string("; its command buffer was not seen at a submit")));
  Log(sm.b4_text + writes);
  Log(sm.ibl_text);
  if (!sm.probes_text.empty()) Log(sm.probes_text);
  sm.valid = false;
}

// OnPresent (under g_scene_mutex): ends the frame; logs every 5 s, then asks for a new sample.
void ProbeOnPresentLocked() {
  auto& p = g_probe_order;
  const std::uint32_t draws = g_probe_frame_draws.exchange(0u, std::memory_order_relaxed);
  const std::uint64_t first_seq = g_probe_frame_first_seq.exchange(0u, std::memory_order_relaxed);
  auto& w = p.window;
  ++w.frames;
  w.draws += draws;
  ++w.frames_by_draws[std::min<std::uint32_t>(draws, 3u)];
  if (draws > 0u) {
    if (p.frame.ssr_records == 0u) {
      ++w.no_ssr_record;
    } else if (first_seq != 0u && first_seq < p.frame.ssr_record_seq) {
      ++w.record_before;
    } else {
      ++w.record_after;
    }
  }
  p.last = p.frame;
  p.last_draws = draws;
  p.last_first_seq = first_seq;
  p.frame = {};
  const std::uint64_t now = NowMs();
  if (p.last_log_ms == 0u) {
    p.last_log_ms = now;
    g_probe_want_view.store(true, std::memory_order_relaxed);
    g_probe_want_sample.store(true, std::memory_order_release);
    return;
  }
  if (now - p.last_log_ms < 5000u) return;
  ProbeLogWindowLocked(now);
  p.window = {};
  p.last_log_ms = now;
  g_probe_want_view.store(true, std::memory_order_relaxed);
  g_probe_want_sample.store(true, std::memory_order_release);
}

// ---- RTAO probe (Dec 1 evening, log only) ---------------------------------------------------------
// Where the game's AO pass (HBAO dispatch 0x2D2071B2, ao_capture.hpp) sits in each frame against the SSR
// pass that builds the RT scene today: same command buffer, same submit, an earlier submit... and how
// many of the frame's draw records were submitted by then. Decides which scene RTAO can trace (handoff 8,
// section 9: build the scene at the AO pass, or trace last frame's).
enum AoRelation : std::uint8_t {
  kAoInsideBefore,       // inside the SSR command buffer (or a secondary it executes), recorded before the SSR pass
  kAoInsideAfter,        // ... recorded after it
  kAoSameSubmitEarlier,  // same vkQueueSubmit, its command buffer earlier in the list
  kAoSameSubmitLater,    // same vkQueueSubmit, later in the list
  kAoEarlierSubmit,      // an earlier vkQueueSubmit of the frame
  kAoLaterSubmit,        // a later vkQueueSubmit of the frame
  kAoWithoutSsr,         // an AO pass submitted, no SSR command buffer this frame
  kSsrWithoutAo,         // an SSR command buffer submitted, no AO pass this frame
  kAoRelations
};
constexpr std::array<const char*, kAoRelations> kAoRelationNames = {
    "in the SSR command buffer before the SSR pass", "in the SSR command buffer after it",
    "same submit, earlier command buffer",           "same submit, later command buffer",
    "an earlier submit",                             "a later submit",
    "AO without an SSR submit",                      "SSR without an AO pass"};

struct AoProbeRecord {
  std::uint64_t command_buffer = 0u;
  std::uint64_t seq = 0u;  // CPU record order (g_probe_seq, shared with the SSR scene records)
};
std::mutex g_ao_probe_mutex;                // the record side (the game's recording threads)
std::vector<AoProbeRecord> g_ao_recorded;   // AO dispatches recorded, not yet seen at a submit
std::uint64_t g_ao_unmatched = 0u;          // dropped from g_ao_recorded without a submit (log)
std::atomic<std::uint64_t> g_ao_recorded_count{0u};

// RTAO probe 4 (Dec 2, log only): would the AO pass (async compute) have this frame's motion vectors? The
// game's motion-vector image as bound at its SSR pass (binding 10), the render passes that draw into it (ended,
// not yet submitted; under g_ao_probe_mutex), and the semaphores of every submit (under g_scene_mutex): the AO
// submit waits for a graphics submit, whose signal covers everything submitted before it on that queue.
std::atomic<std::uint64_t> g_mv_image{0u};  // the last one seen
// The last 4 different ones (a game that alternates two images per frame is still caught).
std::array<std::atomic<std::uint64_t>, 4> g_mv_images{};
std::atomic<std::uint32_t> g_mv_images_next{0u};
std::atomic<std::uint64_t> g_mv_image_desc{0u};  // width | height << 16 | format << 32
std::atomic<std::uint64_t> g_mv_image_changes{0u};  // images not among the last 4
struct MvProbeRecord {
  std::uint64_t command_buffer = 0u;
  std::uint64_t world_draws = 0u;  // the world draw records inside it (its secondaries' included)
  bool main_depth = false;
};
std::vector<MvProbeRecord> g_mv_recorded;
struct SubmitSync {  // one vkQueueSubmit(2) call's semaphores
  std::vector<std::pair<std::uint64_t, std::uint64_t>> waits;    // semaphore, value (0: binary / none given)
  std::vector<std::pair<std::uint64_t, std::uint64_t>> signals;
};
struct SemaphoreSignal {
  std::uint64_t value = 0u;
  std::uint64_t seq = 0u;    // g_submit_seq of the signalling submit
  std::uint32_t queue = 0u;  // its queue id
};
std::unordered_map<std::uint64_t, std::vector<SemaphoreSignal>> g_semaphore_signals;  // last 8 per semaphore
std::unordered_map<std::uint64_t, std::uint32_t> g_queue_ids;                         // VkQueue -> 1, 2, ...

struct AoProbeFrame {
  std::uint32_t submits = 0u;
  std::uint64_t records = 0u;            // draw records submitted this frame so far
  std::uint32_t ao_dispatches = 0u;      // AO dispatches submitted this frame
  std::uint32_t ao_submit = 0u;          // 1-based submit holding the first one
  std::uint32_t ao_index = 0u, ao_count = 0u;  // its submitted (primary) command buffer, of how many
  bool ao_secondary = false;
  std::uint64_t ao_root = 0u, ao_seq = 0u;
  bool ssr_recorded_by_ao_submit = false;  // the SSR scene record (CPU) came after the AO record and before its submit
  std::uint64_t records_at_ao = 0u;
  std::uint32_t ssr_submit = 0u, ssr_index = 0u, ssr_count = 0u;
  std::uint64_t ssr_root = 0u, ssr_seq = 0u;
  std::uint64_t records_at_ssr = 0u;
  std::uint64_t ao_submit_seq = 0u;  // g_submit_seq of the AO submit (the fill sorts its records by it)
  // Probe 4 (Dec 2): the motion-vector passes submitted this frame, and what the AO submit waits for.
  std::uint32_t mv_passes = 0u;
  std::uint64_t mv_world_draws = 0u;
  std::uint32_t mv_main_depth = 0u;
  std::uint64_t mv_last_seq = 0u;    // g_submit_seq of the last submit holding one
  std::uint32_t mv_last_queue = 0u;
  bool mv_after_ao_submit = false;   // one came in a later submit than the AO's
  std::uint32_t ao_queue = 0u;
  std::uint32_t ao_waits = 0u;       // semaphores the AO submit waits for
  bool ao_wait_unresolved = false;   // one of them was never seen signalled
  std::uint64_t ao_wait_seq = 0u;    // the latest submit that signalled one of them
  std::uint32_t ao_wait_queue = 0u;
};
// Probe 4 per-frame outcomes.
enum MvRelation : std::uint8_t {
  kMvReadyEarlier,  // drawn in an earlier submit (same queue) than the one the AO waits for
  kMvReadySame,     // drawn in the submit the AO waits for
  kMvNotReady,      // drawn after it
  kMvOtherQueue,    // drawn on another queue than the AO's wait
  kMvWaitUnknown,   // the AO submit waits for nothing traced
  kMvNone,          // no motion-vector pass seen this frame
  kMvNoAo,          // no AO pass this frame
  kMvRelations
};

struct AoProbeWindow {
  std::uint64_t frames = 0u, recorded = 0u, submitted = 0u, secondary = 0u, frames_with_two_or_more = 0u;
  std::array<std::uint64_t, kAoRelations> relations = {};
  std::uint64_t both = 0u, ssr_recorded_by_ao_submit = 0u, submit_gap = 0u;
  std::uint64_t records_at_ao = 0u, records_at_ssr = 0u, submits = 0u;
  // Probe 2 (Dec 2): the fill's placed objects (FillScene) by where their draw was submitted. "early" =
  // by the AO submit (a fill there would have them), "late" = only after it; of the late ones: moving,
  // the same object (matrices buffer + object number) or the same matrix as an early one (another mesh
  // of an object already there, e.g. a prepass stream), and later draws dropped as duplicates.
  std::uint64_t fills = 0u, early = 0u, late = 0u, late_moving = 0u, late_same_object = 0u, late_same_matrix = 0u,
                late_duplicates = 0u, early_duplicates = 0u;
  std::unordered_map<std::uint32_t, std::uint64_t> late_shaders;  // vertex shader -> late-only objects
  // Probe 3 (Dec 2): of the late objects, how their mesh compares with the early meshes of the same matrix:
  // the same indices (buffer, offset, count: the same triangles, another position stream: a duplicate),
  // only the same index count, or another part of the object; no early mesh of that matrix at all. Depth
  // test EQUAL (a main pass after a prepass) among early / late; stride pairs (early -> late) of the same-
  // indices ones.
  std::uint64_t late_same_indices = 0u, late_same_indices_same_positions = 0u, late_same_count = 0u,
                late_other_part = 0u, late_no_early_mesh = 0u, early_equal = 0u, late_equal = 0u;
  std::unordered_map<std::uint64_t, std::uint64_t> stride_pairs;
  // Probe 4 (Dec 2): motion vectors against the AO pass.
  std::uint64_t mv_frames = 0u, mv_passes = 0u, mv_world_draws = 0u, mv_main_depth = 0u, mv_after_ao_submit = 0u;
  std::array<std::uint64_t, kMvRelations> mv_relations = {};
  std::uint64_t ao_wait_frames = 0u, ao_wait_gap = 0u, ao_waits = 0u, ao_wait_unresolved = 0u, ao_frames = 0u;
  std::uint64_t mv_queue = 0u, ao_queue = 0u, ao_wait_queue = 0u;  // the last ones seen
};

struct AoProbe {
  AoProbeFrame frame;
  AoProbeFrame last;
  int last_relation = -1;
  AoProbeWindow window;
  std::uint64_t last_log_ms = 0u;
};
AoProbe g_ao_probe;  // under g_scene_mutex

// Probe 4 (under g_scene_mutex): a small id per queue, in the order they first submit.
std::uint32_t QueueIdLocked(VkQueue queue) {
  auto& id = g_queue_ids[reinterpret_cast<std::uint64_t>(queue)];
  if (id == 0u) id = static_cast<std::uint32_t>(g_queue_ids.size());
  return id;
}

// Probe 4 (OnSubmit, under g_scene_mutex, before AoProbeOnSubmitLocked): the motion-vector passes in this submit.
void MvProbeOnSubmitLocked(const std::vector<std::uint64_t>& expanded, std::uint32_t queue_id) {
  std::vector<MvProbeRecord> matched;
  {
    const std::lock_guard lock(g_ao_probe_mutex);
    if (g_mv_recorded.empty()) return;
    for (auto it = g_mv_recorded.begin(); it != g_mv_recorded.end();) {
      if (std::find(expanded.begin(), expanded.end(), it->command_buffer) != expanded.end()) {
        matched.push_back(*it);
        it = g_mv_recorded.erase(it);
      } else {
        ++it;
      }
    }
  }
  auto& f = g_ao_probe.frame;
  for (const auto& m : matched) {
    ++f.mv_passes;
    f.mv_world_draws += m.world_draws;
    if (m.main_depth) ++f.mv_main_depth;
    f.mv_last_seq = g_submit_seq;
    f.mv_last_queue = queue_id;
    if (f.ao_submit != 0u) f.mv_after_ao_submit = true;
  }
}

// Probe 4 (OnSubmit, under g_scene_mutex, after the probes): this submit's semaphore signals.
void RecordSignalsLocked(std::uint32_t queue_id, const SubmitSync& sync) {
  if (g_semaphore_signals.size() > 4096u) g_semaphore_signals.clear();
  for (const auto& [semaphore, value] : sync.signals) {
    auto& list = g_semaphore_signals[semaphore];
    list.push_back({value, g_submit_seq, queue_id});
    if (list.size() > 8u) list.erase(list.begin());
  }
}

// OnSubmit (under g_scene_mutex), before anything else: `expanded` are the submitted command buffers and
// the secondaries they execute, `roots` the submitted primary each belongs to (same order). Probe 4: the
// submit's queue id and semaphores.
void AoProbeOnSubmitLocked(const std::vector<std::uint64_t>& command_buffers, const std::vector<std::uint64_t>& expanded,
                           const std::vector<std::uint64_t>& roots, std::uint64_t records, std::uint32_t queue_id,
                           const SubmitSync& sync) {
  auto& f = g_ao_probe.frame;
  ++f.submits;
  f.records += records;
  const auto primary_index = [&command_buffers](std::uint64_t cb) {
    for (std::size_t i = 0u; i < command_buffers.size(); ++i) {
      if (command_buffers[i] == cb) return static_cast<std::uint32_t>(i);
    }
    return UINT32_MAX;
  };
  // The SSR command buffer (a primary: the fill looks it up among the submitted ones).
  const auto& order = g_probe_order;
  if (f.ssr_submit == 0u) {
    const std::lock_guard ssr_lock(g_ssr_cbs_mutex);
    for (std::size_t i = 0u; i < command_buffers.size(); ++i) {
      if (g_ssr_cbs.count(command_buffers[i]) == 0u) continue;
      f.ssr_submit = f.submits;
      f.ssr_index = static_cast<std::uint32_t>(i);
      f.ssr_count = static_cast<std::uint32_t>(command_buffers.size());
      f.ssr_root = command_buffers[i];
      f.ssr_seq = order.last_ssr_cb == command_buffers[i] ? order.last_ssr_seq : 0u;
      f.records_at_ssr = f.records;
      break;
    }
  }
  std::vector<AoProbeRecord> matched;
  {
    const std::lock_guard lock(g_ao_probe_mutex);
    if (g_ao_recorded.empty()) return;
    for (auto it = g_ao_recorded.begin(); it != g_ao_recorded.end();) {
      if (std::find(expanded.begin(), expanded.end(), it->command_buffer) != expanded.end()) {
        matched.push_back(*it);
        it = g_ao_recorded.erase(it);
      } else {
        ++it;
      }
    }
  }
  for (const auto& m : matched) {
    ++g_ao_probe.window.submitted;
    ++f.ao_dispatches;
    std::uint64_t root = m.command_buffer;
    for (std::size_t i = 0u; i < expanded.size(); ++i) {
      if (expanded[i] == m.command_buffer) {
        root = roots[i];
        break;
      }
    }
    const bool secondary = root != m.command_buffer;
    if (secondary) ++g_ao_probe.window.secondary;
    if (f.ao_submit != 0u) continue;
    f.ao_submit = f.submits;
    f.ao_index = primary_index(root);
    f.ao_count = static_cast<std::uint32_t>(command_buffers.size());
    f.ao_secondary = secondary;
    f.ao_root = root;
    f.ao_seq = m.seq;
    f.ssr_recorded_by_ao_submit = order.last_ssr_seq > m.seq;
    f.records_at_ao = f.records;
    f.ao_submit_seq = g_submit_seq;
    // Probe 4: the submits whose signals this one waits for (binary: the last signal; timeline: the first
    // signal reaching the value).
    f.ao_queue = queue_id;
    f.ao_waits = static_cast<std::uint32_t>(sync.waits.size());
    for (const auto& [semaphore, value] : sync.waits) {
      const auto found = g_semaphore_signals.find(semaphore);
      const SemaphoreSignal* hit = nullptr;
      if (found != g_semaphore_signals.end() && !found->second.empty()) {
        const auto& list = found->second;
        const bool timeline = std::any_of(list.begin(), list.end(), [](const SemaphoreSignal& s) { return s.value != 0u; });
        if (!timeline || value == 0u) {
          hit = &list.back();
        } else {
          for (const auto& s : list) {
            if (s.value >= value) {
              hit = &s;
              break;
            }
          }
        }
      }
      if (hit == nullptr) {
        f.ao_wait_unresolved = true;
        continue;
      }
      if (hit->seq > f.ao_wait_seq) {
        f.ao_wait_seq = hit->seq;
        f.ao_wait_queue = hit->queue;
      }
    }
  }
}

// OnPresent (under g_scene_mutex): ends the frame; logs every 5 s.
void AoProbeOnPresentLocked() {
  auto& probe = g_ao_probe;
  const auto& f = probe.frame;
  auto& w = probe.window;
  ++w.frames;
  w.submits += f.submits;
  if (f.ao_dispatches >= 2u) ++w.frames_with_two_or_more;
  int relation = -1;
  if (f.ao_submit != 0u && f.ssr_submit != 0u) {
    if (f.ao_submit == f.ssr_submit) {
      if (f.ao_root == f.ssr_root) {
        relation = f.ssr_seq != 0u && f.ao_seq < f.ssr_seq ? kAoInsideBefore : kAoInsideAfter;
      } else {
        relation = f.ao_index < f.ssr_index ? kAoSameSubmitEarlier : kAoSameSubmitLater;
      }
    } else {
      relation = f.ao_submit < f.ssr_submit ? kAoEarlierSubmit : kAoLaterSubmit;
    }
    ++w.both;
    if (f.ssr_recorded_by_ao_submit) ++w.ssr_recorded_by_ao_submit;
    if (f.ssr_submit > f.ao_submit) w.submit_gap += f.ssr_submit - f.ao_submit;
    w.records_at_ao += f.records_at_ao;
    w.records_at_ssr += f.records_at_ssr;
  } else if (f.ao_submit != 0u) {
    relation = kAoWithoutSsr;
  } else if (f.ssr_submit != 0u) {
    relation = kSsrWithoutAo;
  }
  if (relation >= 0) ++w.relations[static_cast<std::size_t>(relation)];
  {
    // Probe 4: were this frame's motion vectors drawn before what the AO submit waits for?
    MvRelation mv = kMvNoAo;
    if (f.ao_submit != 0u) {
      ++w.ao_frames;
      if (f.mv_passes == 0u) {
        mv = kMvNone;
      } else if (f.ao_wait_seq == 0u) {
        mv = kMvWaitUnknown;
      } else if (f.mv_last_queue != f.ao_wait_queue) {
        mv = kMvOtherQueue;
      } else if (f.mv_last_seq < f.ao_wait_seq) {
        mv = kMvReadyEarlier;
      } else if (f.mv_last_seq == f.ao_wait_seq) {
        mv = kMvReadySame;
      } else {
        mv = kMvNotReady;
      }
      w.ao_waits += f.ao_waits;
      if (f.ao_wait_unresolved) ++w.ao_wait_unresolved;
      if (f.ao_wait_seq != 0u) {
        ++w.ao_wait_frames;
        w.ao_wait_gap += f.ao_submit_seq - f.ao_wait_seq;
        w.ao_wait_queue = f.ao_wait_queue;
      }
      w.ao_queue = f.ao_queue;
    }
    ++w.mv_relations[mv];
    if (f.mv_passes != 0u) {
      ++w.mv_frames;
      w.mv_passes += f.mv_passes;
      w.mv_world_draws += f.mv_world_draws;
      w.mv_main_depth += f.mv_main_depth;
      if (f.mv_after_ao_submit) ++w.mv_after_ao_submit;
      w.mv_queue = f.mv_last_queue;
    }
  }
  probe.last = f;
  probe.last_relation = relation;
  probe.frame = {};
  const std::uint64_t now = NowMs();
  if (probe.last_log_ms == 0u) {
    probe.last_log_ms = now;
    w = {};
    return;
  }
  if (now - probe.last_log_ms < 5000u) return;
  w.recorded = g_ao_recorded_count.exchange(0u, std::memory_order_relaxed);
  std::uint64_t unmatched = 0u;
  std::size_t waiting = 0u;
  {
    const std::lock_guard lock(g_ao_probe_mutex);
    unmatched = g_ao_unmatched;
    g_ao_unmatched = 0u;
    waiting = g_ao_recorded.size();
  }
  std::string relations;
  for (std::size_t i = 0u; i < kAoRelations; ++i) {
    relations += std::format("{}{} {}", i == 0u ? "" : ", ", kAoRelationNames[i], w.relations[i]);
  }
  const double both = static_cast<double>(std::max<std::uint64_t>(w.both, 1u));
  const auto& l = probe.last;
  std::string last = "no AO pass submitted";
  if (l.ao_submit != 0u) {
    last = std::format("AO in submit {} of {} ({} command buffer {} of {})", l.ao_submit, l.submits,
                       l.ao_secondary ? "a secondary of" : "primary", l.ao_index != UINT32_MAX ? l.ao_index + 1u : 0u,
                       l.ao_count);
  }
  last += l.ssr_submit != 0u ? std::format(", SSR in submit {} (command buffer {} of {})", l.ssr_submit,
                                           l.ssr_index + 1u, l.ssr_count)
                             : std::string(", no SSR submit");
  if (probe.last_relation >= 0) last += std::format(": {}", kAoRelationNames[static_cast<std::size_t>(probe.last_relation)]);
  {
    // Probe 2: would a fill at the AO submit have the scene?
    const double fills = static_cast<double>(std::max<std::uint64_t>(w.fills, 1u));
    std::vector<std::pair<std::uint64_t, std::uint32_t>> shaders;
    for (const auto& [hash, n] : w.late_shaders) shaders.emplace_back(n, hash);
    std::sort(shaders.begin(), shaders.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    std::string top;
    for (std::size_t i = 0u; i < shaders.size() && i < 6u; ++i) {
      top += std::format("{}0x{:08X} {:.0f}", i == 0u ? "" : ", ", shaders[i].second,
                         static_cast<double>(shaders[i].first) / fills);
    }
    TestLog(std::format(
        "RTAO probe 2: placed objects per fill over {} fills: {:.0f} from draws submitted by the AO submit, {:.0f} only "
        "from later draws ({:.0f} moving; {:.0f} the same object as an earlier one, {:.0f} the same matrix as an "
        "earlier one); draws dropped as the same mesh at the same place: {:.0f} later, {:.0f} earlier; later-only "
        "objects by vertex shader (per fill): {}",
        w.fills, static_cast<double>(w.early) / fills, static_cast<double>(w.late) / fills,
        static_cast<double>(w.late_moving) / fills, static_cast<double>(w.late_same_object) / fills,
        static_cast<double>(w.late_same_matrix) / fills, static_cast<double>(w.late_duplicates) / fills,
        static_cast<double>(w.early_duplicates) / fills, top.empty() ? std::string("none") : top));
    std::vector<std::pair<std::uint64_t, std::uint64_t>> strides;
    for (const auto& [pair, n] : w.stride_pairs) strides.emplace_back(n, pair);
    std::sort(strides.begin(), strides.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    std::string stride_text;
    for (std::size_t i = 0u; i < strides.size() && i < 4u; ++i) {
      stride_text += std::format("{}{} -> {} bytes {:.0f}", i == 0u ? "" : ", ", strides[i].second >> 32u,
                                 strides[i].second & 0xFFFFFFFFu, static_cast<double>(strides[i].first) / fills);
    }
    TestLog(std::format(
        "RTAO probe 3: the later-only objects per fill against the earlier meshes of the same matrix: the same "
        "indices (the same triangles) {:.0f} (of them the same position buffer {:.0f}), only the same index count "
        "{:.0f}, another part {:.0f}, no earlier mesh with that matrix {:.0f}; depth test EQUAL: earlier {:.0f} of "
        "{:.0f}, later-only {:.0f} of {:.0f}; vertex sizes of the same-indices ones (earlier -> later): {}",
        static_cast<double>(w.late_same_indices) / fills, static_cast<double>(w.late_same_indices_same_positions) / fills,
        static_cast<double>(w.late_same_count) / fills, static_cast<double>(w.late_other_part) / fills,
        static_cast<double>(w.late_no_early_mesh) / fills, static_cast<double>(w.early_equal) / fills,
        static_cast<double>(w.early) / fills, static_cast<double>(w.late_equal) / fills,
        static_cast<double>(w.late) / fills, stride_text.empty() ? std::string("none") : stride_text));
  }
  {
    // Probe 4 (Dec 2): the game's motion vectors against the AO pass.
    const std::uint64_t desc = g_mv_image_desc.load(std::memory_order_relaxed);
    const double mv_frames = static_cast<double>(std::max<std::uint64_t>(w.mv_frames, 1u));
    const double ao_frames = static_cast<double>(std::max<std::uint64_t>(w.ao_frames, 1u));
    std::string queues = std::format("queues seen {}", g_queue_ids.size());
    TestLog(std::format(
        "RTAO probe 4: the game's motion vectors (its SSR pass's binding 10: image 0x{:X}, {}x{}, format {}, an image "
        "not among the last 4 seen {} times): drawn into in {} of {} frames ({:.2f} render passes per such frame, {:.0f} world "
        "draws in them, with the main depth target {:.2f}), some submitted after the AO pass's submit in {} frames; "
        "the AO submit (queue {}) waits for {:.2f} semaphores per frame, the latest signalled {:.1f} submits before it "
        "(queue {}; a wait never seen signalled in {} frames); motion vectors READY for the AO pass: drawn in an "
        "earlier submit than the one it waits for {}, in that very submit {}; NOT READY (drawn after it) {}; drawn on "
        "another queue (motion vectors on queue {}) {}; AO wait not traced {}; no motion-vector pass seen {}; no AO "
        "pass {}; {}",
        g_mv_image.load(std::memory_order_relaxed), desc & 0xFFFFu, (desc >> 16u) & 0xFFFFu, desc >> 32u,
        g_mv_image_changes.exchange(0u, std::memory_order_relaxed), w.mv_frames, w.frames,
        static_cast<double>(w.mv_passes) / mv_frames, static_cast<double>(w.mv_world_draws) / mv_frames,
        static_cast<double>(w.mv_main_depth) / mv_frames, w.mv_after_ao_submit, w.ao_queue,
        static_cast<double>(w.ao_waits) / ao_frames,
        w.ao_wait_frames != 0u ? static_cast<double>(w.ao_wait_gap) / static_cast<double>(w.ao_wait_frames) : 0.0,
        w.ao_wait_queue, w.ao_wait_unresolved, w.mv_relations[kMvReadyEarlier], w.mv_relations[kMvReadySame],
        w.mv_relations[kMvNotReady], w.mv_queue, w.mv_relations[kMvOtherQueue], w.mv_relations[kMvWaitUnknown],
        w.mv_relations[kMvNone], w.mv_relations[kMvNoAo], queues));
  }
  TestLog(std::format(
      "RTAO probe: the game's AO pass over {} frames ({:.1f} s): AO dispatches recorded {}, submitted {} ({} in "
      "secondary command buffers), frames with 2 or more {}, recorded but never submitted {} (waiting now {}); "
      "against the SSR pass: {}; in the {} frames with both: the SSR scene record was already recorded when the AO "
      "command buffer was submitted in {}, the SSR submit came {:.2f} submits later on average, draw records "
      "submitted by the AO submit {:.0f} vs by the SSR submit {:.0f} ({:.0f} %); submits per frame {:.2f}; last "
      "frame: {}",
      w.frames, static_cast<double>(now - probe.last_log_ms) / 1000.0, w.recorded, w.submitted, w.secondary,
      w.frames_with_two_or_more, unmatched, waiting, relations, w.both, w.ssr_recorded_by_ao_submit,
      static_cast<double>(w.submit_gap) / both, static_cast<double>(w.records_at_ao) / both,
      static_cast<double>(w.records_at_ssr) / both,
      w.records_at_ssr != 0u ? 100.0 * static_cast<double>(w.records_at_ao) / static_cast<double>(w.records_at_ssr) : 0.0,
      w.frames != 0u ? static_cast<double>(w.submits) / static_cast<double>(w.frames) : 0.0, last));
  w = {};
  probe.last_log_ms = now;
}

[[nodiscard]] VkAccelerationStructureBuildGeometryInfoKHR TlasBuildInfo(const SceneSlot& slot,
                                                                      VkAccelerationStructureGeometryKHR* geometry) {
  *geometry = {};
  geometry->sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
  geometry->geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
  geometry->geometry.instances.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
  geometry->geometry.instances.data.deviceAddress = slot.instances.address;
  VkAccelerationStructureBuildGeometryInfoKHR build = {};
  build.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
  build.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
  build.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
  build.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
  build.geometryCount = 1u;
  build.pGeometries = geometry;
  build.dstAccelerationStructure = slot.tlas;
  return build;
}

// Under g_scene_mutex. The parts that do not depend on the game's SSR layout.
[[nodiscard]] bool EnsureScene(VkDevice device) {
  auto& sc = g_scene;
  if (sc.ready) return true;
  if (sc.failed || device == VK_NULL_HANDLE || !g_ray_tracing_ready.load(std::memory_order_acquire)) return false;
  sc.failed = true;  // until everything below worked
  sc.structures.usage = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
  sc.structures.chunk_bytes = kStructureChunkBytes;
  sc.structures.cap = kMaxSceneBytes;
  sc.structures.alignment = kAsAlignment;
  sc.structures.what = "scene structures";
  sc.index_pool.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT
                        | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
  sc.index_pool.chunk_bytes = kIndexChunkBytes;
  sc.index_pool.cap = kMaxIndexBytes;
  sc.index_pool.alignment = 16u;
  sc.index_pool.what = "scene indices";
  // 0 top level, 1 jobs, 2 instances, 3 colour memory, 4 its counters, 5 the frame (camera, ghost
  // settings), 6 the ghost table, 7 the alive table, 8 the object colours (Dec 1), 9 the moving
  // instances' distances (review R1), 10 the frame's motion vectors (RTAO history, Dec 2), 11 DGI's own texture array
  // and 12 its translation table (item 23, Dec 12 2026, texture_mirror.inl).
  const std::array<VkDescriptorSetLayoutBinding, 13> bindings = {{
      {0u, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
      {1u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
      {2u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
      {3u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
      {4u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
      {5u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
      {6u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
      {7u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
      {8u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
      {9u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
      {10u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
      {kSceneTexMirrorBinding, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kTexMirrorSlots, VK_SHADER_STAGE_COMPUTE_BIT,
       nullptr},
      {kSceneTexMapBinding, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
  }};
  // b11 is written at each fill, after the trace that binds this set was recorded and before its submit
  // (update-after-bind), and holds only the slots in use (partially bound). The game enabled both features
  // (descriptorBindingSampledImageUpdateAfterBind, descriptorBindingPartiallyBound: the device feature probe's log).
  std::array<VkDescriptorBindingFlags, 13> binding_flags = {};
  binding_flags[kSceneTexMirrorBinding] =
      VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT | VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT;
  VkDescriptorSetLayoutBindingFlagsCreateInfo flags_info = {};
  flags_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO;
  flags_info.bindingCount = static_cast<std::uint32_t>(binding_flags.size());
  flags_info.pBindingFlags = binding_flags.data();
  VkDescriptorSetLayoutCreateInfo set_info = {};
  set_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  set_info.pNext = &flags_info;
  set_info.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT;
  set_info.bindingCount = static_cast<std::uint32_t>(bindings.size());
  set_info.pBindings = bindings.data();
  if (g_vk.create_set_layout(device, &set_info, nullptr, &sc.set_layout) != VK_SUCCESS) {
    Log("reflections: could not create the scene's descriptor layout");
    return false;
  }
  const std::array<VkDescriptorPoolSize, 3> sizes = {{
      {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, kSceneSlots},
      {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 11u * kSceneSlots},
      {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kTexMirrorSlots * kSceneSlots},
  }};
  VkDescriptorPoolCreateInfo pool = {};
  pool.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
  pool.flags = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT;
  pool.maxSets = kSceneSlots;
  pool.poolSizeCount = static_cast<std::uint32_t>(sizes.size());
  pool.pPoolSizes = sizes.data();
  if (g_vk.create_descriptor_pool(device, &pool, nullptr, &sc.pool) != VK_SUCCESS) return false;
  // Colour memory (cleared on the GPU at the first SSR pass: g_memory_reset starts set).
  // Cells, then this frame's sums per cell (SHaRC-style averaging, detroit_rt_common.glsli RtMemory):
  // 2 x 64 MB = 128 MiB, Vulkan's guaranteed maxStorageBufferRange.
  if (!CreateGpuBuffer(device, kMemoryCells * 32u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                       false, &sc.memory, "colour memory")
      || !CreateGpuBuffer(device, (kMemoryStatsCount + kFrameStatsWords + kProbeWords + kMeshTexWords) * 4u,
                          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT
                              | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                          false, &sc.memory_stats, "colour memory counters")
      || !CreateGpuBuffer(device, kReadbackGhostUsedOffset + kGhostUsedBytes,
                          VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, &sc.memory_stats_readback,
                          "colour memory counters (readback)")
      || !CreateGpuBuffer(device, kGhostStateBytes,
                          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT
                              | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                          false, &sc.ghost_state, "ghost scenery")
      || !CreateGpuBuffer(device, static_cast<VkDeviceSize>(kGhostIds) * 16u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true,
                          &sc.alive, "ghost alive table", true)
      // Object colours, then the surface colours (2^20 x 16 bytes), then the sky and distance map (512^2 +
      // 64^2 texels x 16 bytes), then (Dec 4 2026) the object and surface colours' sums of a frame, 16 bytes per
      // entry (detroit_rt_common.glsli RtObjectColour, rt_colour_accum).
      || !CreateGpuBuffer(device,
                          static_cast<VkDeviceSize>(kGhostIds) * 16u + (VkDeviceSize{1} << 20u) * 16u
                              + (VkDeviceSize{512u} * 512u + VkDeviceSize{64u} * 64u) * 16u
                              + (static_cast<VkDeviceSize>(kGhostIds) + (VkDeviceSize{1} << 20u)) * 16u,
                          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, false, &sc.object_colour,
                          "object and surface colours")) {
    return false;
  }
  std::memset(sc.memory_stats_readback.mapped, 0, static_cast<std::size_t>(sc.memory_stats_readback.size));
  std::memset(sc.alive.mapped, 0, static_cast<std::size_t>(sc.alive.size));
  sc.blas_gen.assign(kGhostIds, 0u);
  sc.ghost_state_cleared = false;  // cleared on the GPU at the first SSR pass
  g_memory_reset.store(true, std::memory_order_release);
  // Top-level size for the full capacity (unused slots are inactive instances).
  {
    SceneSlot probe;
    VkAccelerationStructureGeometryKHR geometry;
    VkAccelerationStructureBuildGeometryInfoKHR build = TlasBuildInfo(probe, &geometry);
    VkAccelerationStructureBuildSizesInfoKHR sizes_info = {};
    sizes_info.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
    const std::uint32_t capacity = kInstanceCapacity;
    g_vk.as_sizes(device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &build, &capacity, &sizes_info);
    sc.tlas_scratch_size = sizes_info.buildScratchSize;
    const VkBufferUsageFlags as_storage =
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    const VkBufferUsageFlags scratch_usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    for (auto& slot : sc.slots) {
      if (!CreateGpuBuffer(device, static_cast<VkDeviceSize>(kInstanceCapacity) * sizeof(VkAccelerationStructureInstanceKHR),
                           VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR
                               | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                           true, &slot.instances, "scene instances", true)
          // See-through leaves (Dec 8 2026): 32 more bytes per instance after the job entries (LeafEntry).
          // + the GI header (4 rows), the sun row and the RT glass row (Dec 8 2026).
          || !CreateGpuBuffer(device, 16u + static_cast<VkDeviceSize>(kInstanceCapacity) * (LeavesWanted() ? 80u : 16u) + (LeavesWanted() ? 80u + kGlassRowsBytes + static_cast<VkDeviceSize>(kInstanceCapacity) * 64u : 0u),
                              VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, &slot.jobs, "scene jobs", true)
          || !CreateGpuBuffer(device, sizes_info.accelerationStructureSize, as_storage, false, &slot.tlas_storage,
                              "scene top level")
          || !CreateGpuBuffer(device, sc.tlas_scratch_size + kAsAlignment, scratch_usage, false, &slot.tlas_scratch,
                              "scene top-level scratch")
          || !CreateGpuBuffer(device, kSceneFrameBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, &slot.frame,
                              "scene frame", true)
          || !CreateGpuBuffer(device, static_cast<VkDeviceSize>(kTexMapWords) * 4u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                              true, &slot.texmap, "texture mirror map", true)
          || !CreateGpuBuffer(device, static_cast<VkDeviceSize>(kInstanceCapacity) * 4u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                              true, &slot.distances, "moving distances", false, true)
          || !CreateGpuBuffer(device, 16u + static_cast<VkDeviceSize>(kMotionMaxTexels) * 4u,
                              VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false, &slot.motion, "motion vectors")) {
        return false;
      }
      std::memset(slot.frame.mapped, 0, static_cast<std::size_t>(slot.frame.size));  // ghosts off until a fill
      slot.movers.clear();
      VkFenceCreateInfo fence_info = {};
      fence_info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
      fence_info.flags = VK_FENCE_CREATE_SIGNALED_BIT;
      if (g_vk.create_fence(device, &fence_info, nullptr, &slot.fence) != VK_SUCCESS) return false;
      std::memset(slot.instances.mapped, 0, static_cast<std::size_t>(slot.instances.size));
      std::memset(slot.jobs.mapped, 0, 16u);
      const std::uint32_t capacity_value = kInstanceCapacity;
      std::memcpy(static_cast<std::uint8_t*>(slot.jobs.mapped) + 4u, &capacity_value, 4u);
      const std::uint32_t all_rays = 0xFFu;
      std::memcpy(static_cast<std::uint8_t*>(slot.jobs.mapped) + 8u, &all_rays, 4u);
      VkAccelerationStructureCreateInfoKHR tlas = {};
      tlas.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
      tlas.buffer = slot.tlas_storage.buffer;
      tlas.size = sizes_info.accelerationStructureSize;
      tlas.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
      if (g_vk.create_as(device, &tlas, nullptr, &slot.tlas) != VK_SUCCESS) return false;
      VkDescriptorSetAllocateInfo allocate = {};
      allocate.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
      allocate.descriptorPool = sc.pool;
      allocate.descriptorSetCount = 1u;
      allocate.pSetLayouts = &sc.set_layout;
      if (g_vk.allocate_descriptor_sets(device, &allocate, &slot.set) != VK_SUCCESS) return false;
      VkWriteDescriptorSetAccelerationStructureKHR as_write = {};
      as_write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR;
      as_write.accelerationStructureCount = 1u;
      as_write.pAccelerationStructures = &slot.tlas;
      const VkDescriptorBufferInfo jobs_info = {slot.jobs.buffer, 0u, slot.jobs.size};
      const VkDescriptorBufferInfo instances_info = {slot.instances.buffer, 0u, slot.instances.size};
      const VkDescriptorBufferInfo memory_info = {sc.memory.buffer, 0u, sc.memory.size};
      const VkDescriptorBufferInfo memory_stats_info = {sc.memory_stats.buffer, 0u, sc.memory_stats.size};
      const VkDescriptorBufferInfo frame_info = {slot.frame.buffer, 0u, slot.frame.size};
      const VkDescriptorBufferInfo ghost_info = {sc.ghost_state.buffer, 0u, sc.ghost_state.size};
      const VkDescriptorBufferInfo alive_info = {sc.alive.buffer, 0u, sc.alive.size};
      const VkDescriptorBufferInfo object_colour_info = {sc.object_colour.buffer, 0u, sc.object_colour.size};
      const VkDescriptorBufferInfo distances_info = {slot.distances.buffer, 0u, slot.distances.size};
      const VkDescriptorBufferInfo motion_info = {slot.motion.buffer, 0u, slot.motion.size};
      std::array<VkWriteDescriptorSet, 11> writes = {};
      for (std::uint32_t i = 0u; i < 11u; ++i) {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = slot.set;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1u;
      }
      writes[0].descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
      writes[0].pNext = &as_write;
      writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      writes[1].pBufferInfo = &jobs_info;
      writes[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      writes[2].pBufferInfo = &instances_info;
      writes[3].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      writes[3].pBufferInfo = &memory_info;
      writes[4].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      writes[4].pBufferInfo = &memory_stats_info;
      writes[5].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      writes[5].pBufferInfo = &frame_info;
      writes[6].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      writes[6].pBufferInfo = &ghost_info;
      writes[7].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      writes[7].pBufferInfo = &alive_info;
      writes[8].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      writes[8].pBufferInfo = &object_colour_info;
      writes[9].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      writes[9].pBufferInfo = &distances_info;
      writes[10].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      writes[10].pBufferInfo = &motion_info;
      g_vk.update_descriptor_sets(device, 11u, writes.data(), 0u, nullptr);
      // b12: DGI's texture array's translation table (item 23); b11 is filled at each fill (texture_mirror.inl).
      const VkDescriptorBufferInfo texmap_info = {slot.texmap.buffer, 0u, slot.texmap.size};
      VkWriteDescriptorSet texmap_write = {};
      texmap_write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      texmap_write.dstSet = slot.set;
      texmap_write.dstBinding = kSceneTexMapBinding;
      texmap_write.descriptorCount = 1u;
      texmap_write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      texmap_write.pBufferInfo = &texmap_info;
      g_vk.update_descriptor_sets(device, 1u, &texmap_write, 0u, nullptr);
      if (slot.texmap.mapped != nullptr) std::memset(slot.texmap.mapped, 0, static_cast<std::size_t>(slot.texmap.size));
      slot.mirror_written.assign(kTexMirrorSlots, 0u);
    }
  }
  {
    // The index copy: push constants only (it runs in DGI's own command buffer). 48 bytes since the mesh
    // box (detroit_rt_scene_bounds; the index copy uses 32).
    VkPushConstantRange range = {VK_SHADER_STAGE_COMPUTE_BIT, 0u, 48u};
    VkPipelineLayoutCreateInfo layout_info = {};
    layout_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layout_info.pushConstantRangeCount = 1u;
    layout_info.pPushConstantRanges = &range;
    if (g_vk.create_pipeline_layout(device, &layout_info, nullptr, &sc.copy_layout) != VK_SUCCESS
        || !CreatePipeline(device, ToWords(__detroit_rt_scene_indices_base), sc.copy_layout, &sc.copy_pipeline)) {
      Log("reflections: could not create the index copy pipeline");
      return false;
    }
    // The ghost budget's mesh sizes (not fatal: without it every mesh counts as important).
    if (!CreatePipeline(device, ToWords(__detroit_rt_scene_bounds_base), sc.copy_layout, &sc.bounds_pipeline)) {
      sc.bounds_pipeline = VK_NULL_HANDLE;
      Log("reflections: could not create the mesh size pipeline (the ghost budget keeps every mesh)");
    }
  }
  {
    const VkBufferUsageFlags input = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR
                                     | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    if (!CreateGpuBuffer(device, 64u, input, true, &sc.placeholder_vertices, "placeholder vertices")
        || !CreateGpuBuffer(device, 64u, input, true, &sc.placeholder_indices, "placeholder indices")) {
      return false;
    }
    const std::array<float, 9> vertices = {0.f, 0.f, 0.f, 1e-3f, 0.f, 0.f, 0.f, 1e-3f, 0.f};
    const std::array<std::uint32_t, 3> indices = {0u, 1u, 2u};
    std::memcpy(sc.placeholder_vertices.mapped, vertices.data(), sizeof(vertices));
    std::memcpy(sc.placeholder_indices.mapped, indices.data(), sizeof(indices));
    SceneBlas placeholder;
    auto& job = placeholder.job;
    job.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    job.geometry.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
    job.geometry.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
    job.geometry.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
    auto& t = job.geometry.geometry.triangles;
    t.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
    t.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
    t.vertexData.deviceAddress = sc.placeholder_vertices.address;
    t.vertexStride = 12u;
    t.maxVertex = 2u;
    t.indexType = VK_INDEX_TYPE_UINT32;
    t.indexData.deviceAddress = sc.placeholder_indices.address;
    job.range.primitiveCount = 1u;
    job.index_source = 0u;  // no copy: already DGI's
    VkAccelerationStructureBuildGeometryInfoKHR build = {};
    build.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    build.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    build.flags = job.flags;
    build.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    build.geometryCount = 1u;
    build.pGeometries = &job.geometry;
    job.sizes.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
    g_vk.as_sizes(device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &build, &job.range.primitiveCount,
                  &job.sizes);
    if (!CreateGpuBuffer(device, job.sizes.accelerationStructureSize,
                         VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                         false, &sc.placeholder_storage, "placeholder structure")) {
      return false;
    }
    VkAccelerationStructureCreateInfoKHR create = {};
    create.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
    create.buffer = sc.placeholder_storage.buffer;
    create.size = job.sizes.accelerationStructureSize;
    create.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    if (g_vk.create_as(device, &create, nullptr, &placeholder.handle) != VK_SUCCESS) return false;
    VkAccelerationStructureDeviceAddressInfoKHR address = {};
    address.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR;
    address.accelerationStructure = placeholder.handle;
    placeholder.address = g_vk.as_address(device, &address);
    sc.blas.push_back(placeholder);  // id 0
  }
  sc.ready = true;
  sc.failed = false;
  Log(std::format("reflections: scene ready ({} slots of {} instances, top level {:.2f} MB each)", kSceneSlots,
                  kInstanceCapacity, static_cast<double>(sc.slots[0].tlas_storage.size) / 1048576.0));
  return true;
}

// Under g_scene_mutex: DGI's own command buffers for new meshes, on the game's queue family.
[[nodiscard]] bool EnsureBuildRing(VkDevice device, VkQueue queue) {
  auto& sc = g_scene;
  const std::uint32_t family = QueueFamilyOf(device, queue);
  if (family == UINT32_MAX) return false;
  if (sc.builds_ready) return sc.command_family == family;
  if (g_set_loader_data == nullptr) return false;
  VkCommandPoolCreateInfo pool = {};
  pool.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
  pool.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  pool.queueFamilyIndex = family;
  if (g_vk.create_command_pool(device, &pool, nullptr, &sc.command_pool) != VK_SUCCESS) return false;
  for (auto& build : sc.builds) {
    VkCommandBufferAllocateInfo allocate = {};
    allocate.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    allocate.commandPool = sc.command_pool;
    allocate.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocate.commandBufferCount = 1u;
    if (g_vk.allocate_command_buffers(device, &allocate, &build.command_buffer) != VK_SUCCESS
        || g_set_loader_data(device, build.command_buffer) != VK_SUCCESS) {
      return false;
    }
    VkFenceCreateInfo fence = {};
    fence.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    fence.flags = VK_FENCE_CREATE_SIGNALED_BIT;
    if (g_vk.create_fence(device, &fence, nullptr, &build.fence) != VK_SUCCESS) return false;
    if (!CreateGpuBuffer(device, kBuildScratchBytes + kAsAlignment,
                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, false,
                         &build.scratch, "scene build scratch")) {
      return false;
    }
    VkQueryPoolCreateInfo queries = {};
    queries.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    queries.queryType = VK_QUERY_TYPE_TIMESTAMP;
    queries.queryCount = 2u;
    if (g_vk.create_query_pool(device, &queries, nullptr, &build.queries) != VK_SUCCESS) build.queries = VK_NULL_HANDLE;
    if (CompactionWanted() && g_vk.cmd_write_as_properties != nullptr && g_vk.cmd_copy_as != nullptr) {
      VkQueryPoolCreateInfo compact = {};
      compact.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
      compact.queryType = VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR;
      compact.queryCount = kMaxCompactQueries;
      if (g_vk.create_query_pool(device, &compact, nullptr, &build.compact_queries) != VK_SUCCESS) {
        build.compact_queries = VK_NULL_HANDLE;  // no compaction then
      }
    }
  }
  sc.command_family = family;
  sc.builds_ready = true;
  return true;
}

// Under g_scene_mutex: a mesh's ghost alive-table entry (detroit_rt_scene_ghosts.glsli). Ghosts place
// a mesh only while its entry says alive with the generation they stored; every change bumps the
// generation. Torn GPU reads are harmless: a new address with an old flag or generation is skipped,
// and a dead entry has address 0.
// w = 1 | check << 8, check = (low ^ high address word) & 0xFFFFFF: the ghost append pass skips an entry
// whose check does not fit its address (a torn read while the CPU rewrites it, e.g. after compaction
// moved the structure without a new generation).
// w bit 1 (Dec 7 2026): the mesh is solid (never alpha-tested), so its remembered copies cast RT sun shadows.
[[nodiscard]] std::array<std::uint32_t, 4> AliveEntry(VkDeviceAddress address, std::uint32_t generation,
                                                     bool solid = false) {
  const auto low = static_cast<std::uint32_t>(address & 0xFFFFFFFFull);
  const auto high = static_cast<std::uint32_t>(address >> 32u);
  return {low, high, generation, 1u | (solid ? 2u : 0u) | (((low ^ high) & 0xFFFFFFu) << 8u)};
}

[[nodiscard]] bool BlasSolid(const SceneBlas& blas) {
  return blas.seen_opaque != 0u && blas.seen_opaque >= 4u * static_cast<std::uint32_t>(blas.seen_alpha);
}

void SetAlive(std::uint32_t id, bool alive) {
  auto& sc = g_scene;
  if (id == 0u || id >= kGhostIds || sc.alive.mapped == nullptr || sc.blas_gen.size() != kGhostIds) return;
  ++sc.blas_gen[id];
  std::array<std::uint32_t, 4> entry = {0u, 0u, sc.blas_gen[id], 0u};
  if (alive && id < sc.blas.size() && sc.blas[id].address != 0u) {
    entry = AliveEntry(sc.blas[id].address, sc.blas_gen[id], BlasSolid(sc.blas[id]));
  }
  std::memcpy(static_cast<std::uint8_t*>(sc.alive.mapped) + static_cast<std::size_t>(id) * 16u, entry.data(), 16u);
}

// Under g_scene_mutex: a live mesh's structure moved (compaction): the new address, SAME generation, so
// its ghost entries and object colour stay valid. Called once the copy has run on the GPU
// (DestroyRetiredStructures; frames queued earlier still read the old address, which lives
// kRetireFills fills longer), or with the old address again when the copy's submit failed.
void SetAliveAddress(std::uint32_t id) {
  auto& sc = g_scene;
  if (id == 0u || id >= kGhostIds || sc.alive.mapped == nullptr || sc.blas_gen.size() != kGhostIds) return;
  if (id >= sc.blas.size() || sc.blas[id].address == 0u || sc.blas[id].dynamic || !sc.blas[id].built) return;
  const auto entry = AliveEntry(sc.blas[id].address, sc.blas_gen[id], BlasSolid(sc.blas[id]));
  std::memcpy(static_cast<std::uint8_t*>(sc.alive.mapped) + static_cast<std::size_t>(id) * 16u, entry.data(), 16u);
}

// Under g_scene_mutex: one mesh's structure and index copy go back to their pools. Only for meshes
// no slot's current instances point at, no unfinished build or refit touches and (ghost scenery) no
// running frame can have placed as a ghost (RetireBlas / DestroyRetired).
void DestroyBlas(VkDevice device, std::uint32_t id) {
  auto& sc = g_scene;
  auto& blas = sc.blas[id];
  if (!blas.alive || id == 0u) return;
  SetAlive(id, false);
  if (blas.handle != VK_NULL_HANDLE) g_vk.destroy_as(device, blas.handle, nullptr);
  PoolFree(sc.structures, blas.storage);
  PoolFree(sc.index_pool, blas.indices);
  if (const auto found = sc.meshes.find(blas.key); found != sc.meshes.end() && found->second == id) {
    sc.meshes.erase(found);
  }
  blas = {};
  blas.alive = false;
  sc.free_ids.push_back(id);
}

// Under g_scene_mutex: a dropped mesh is marked dead in the ghost alive table now (frames submitted
// from here on never place it as a ghost) and leaves the mesh map (no new placements); it is
// destroyed kRetireFills later (DestroyRetired), when no frame that read it as alive still runs.
void RetireBlas(std::uint32_t id) {
  auto& sc = g_scene;
  auto& blas = sc.blas[id];
  if (!blas.alive || blas.retiring || id == 0u) return;
  SetAlive(id, false);
  if (const auto found = sc.meshes.find(blas.key); found != sc.meshes.end() && found->second == id) {
    sc.meshes.erase(found);
  }
  blas.retiring = true;
  blas.retire_fill = sc.fill_serial;
  sc.retiring_structure_bytes += blas.storage.size;
  sc.retiring_index_bytes += blas.indices.size;
  sc.retiring.push_back(id);
}

// Under g_scene_mutex: destroys the retired meshes whose wait is over (all of them: only after the
// queue went idle).
void DestroyRetired(VkDevice device, bool everything) {
  auto& sc = g_scene;
  std::erase_if(sc.retiring, [&](std::uint32_t id) {
    if (id >= sc.blas.size()) return true;
    auto& blas = sc.blas[id];
    if (!blas.retiring) return true;
    if (!everything) {
      if (sc.fill_serial < blas.retire_fill + kRetireFills) return false;
      // Also never while a slot's instances still point at it (a mesh dropped while placed: its game
      // buffer was destroyed; that slot's next fill releases it) or its last build may still run.
      if (blas.slot_refs != 0u) return false;
      if (blas.build_context < kBuildRing) {
        const auto& context = sc.builds[blas.build_context];
        if (context.serial == blas.build_serial && g_vk.fence_status(device, context.fence) != VK_SUCCESS) return false;
      }
    }
    sc.retiring_structure_bytes -= std::min(sc.retiring_structure_bytes, blas.storage.size);
    sc.retiring_index_bytes -= std::min(sc.retiring_index_bytes, blas.indices.size);
    DestroyBlas(device, id);
    ++sc.retired_destroyed;
    return true;
  });
}

// ---- Compaction -------------------------------------------------------------------------------------
// Under g_scene_mutex: structures replaced by their compacted copies are destroyed once kRetireFills
// fills have passed (no frame still places them) and the copy reading them has finished.
void DestroyRetiredStructures(VkDevice device, bool everything) {
  auto& sc = g_scene;
  std::erase_if(sc.retired_structures, [&](RetiredStructure& r) {
    // The copy has run (its build context's fence, or a later submit of that context, which waited
    // for it): ghosts may use the compacted structure from now on; the old one goes kRetireFills
    // fills later, when no frame that read the old address can still run. (`everything` = ResetScene:
    // the queue is idle and every mesh was just marked dead: no switch, everything goes.)
    if (!r.switched && !everything) {
      bool copied = r.context >= kBuildRing;
      if (!copied) {
        const auto& context = sc.builds[r.context];
        copied = context.serial != r.serial || g_vk.fence_status(device, context.fence) == VK_SUCCESS;
      }
      if (!copied) return false;
      if (r.id != 0u && r.id < sc.blas.size() && r.id < sc.blas_gen.size()) {
        const auto& blas = sc.blas[r.id];
        if (blas.alive && !blas.retiring && blas.compacted && blas.address == r.new_address
            && sc.blas_gen[r.id] == r.gen) {
          SetAliveAddress(r.id);
        }
      }
      r.switched = true;
      r.fill = sc.fill_serial;
      return false;
    }
    if (!everything) {
      if (sc.fill_serial < r.fill + kRetireFills) return false;
      if (r.context < kBuildRing) {
        const auto& context = sc.builds[r.context];
        if (context.serial == r.serial && g_vk.fence_status(device, context.fence) != VK_SUCCESS) return false;
      }
    }
    if (r.handle != VK_NULL_HANDLE) g_vk.destroy_as(device, r.handle, nullptr);
    PoolFree(sc.structures, r.storage);
    return true;
  });
}

// Under g_scene_mutex, with a build context whose last submit has finished: its measured compacted
// sizes become candidates (when worth it: at most kCompactWorthPercent of the current size).
void ReadCompactedSizes(VkDevice device, BuildContext& context) {
  auto& sc = g_scene;
  if (context.compact_ids.empty() || context.compact_queries == VK_NULL_HANDLE) return;
  std::vector<std::uint64_t> sizes(context.compact_ids.size(), 0u);
  const VkResult result = g_vk.query_results(device, context.compact_queries, 0u,
                                             static_cast<std::uint32_t>(sizes.size()),
                                             sizes.size() * sizeof(std::uint64_t), sizes.data(),
                                             sizeof(std::uint64_t), VK_QUERY_RESULT_64_BIT);
  if (result == VK_SUCCESS) {
    for (std::size_t i = 0u; i < sizes.size(); ++i) {
      const auto [id, address] = context.compact_ids[i];
      if (id == 0u || id >= sc.blas.size()) continue;
      const auto& blas = sc.blas[id];
      if (!blas.alive || blas.retiring || !blas.built || blas.dynamic || blas.compacted || blas.address != address) continue;
      const std::uint64_t size = AlignUp(sizes[i], kAsAlignment);
      if (size == 0u || size * 100u > blas.storage.size * kCompactWorthPercent) {
        ++sc.stats.compact_skipped;
        continue;
      }
      if (sc.compact_ready.size() < 8192u) sc.compact_ready.push_back({id, address, size});
    }
  }
  context.compact_ids.clear();
}

// One planned copy into a compacted structure (FillScene): the mesh already points at `handle`.
struct CompactCopy {
  std::uint32_t id = 0u;
  VkAccelerationStructureKHR source = VK_NULL_HANDLE;  // the old structure
  Block source_storage;
  VkDeviceAddress source_address = 0u;
};

// Under g_scene_mutex, before a fill places its instances: up to kMaxCompactsPerFill measured meshes
// get a compacted structure; the mesh points at it from now on (the copy is recorded in this fill's
// build command buffer, submitted before the game's).
void PlanCompaction(VkDevice device, std::vector<CompactCopy>* copies) {
  auto& sc = g_scene;
  std::size_t used = 0u;
  while (used < sc.compact_ready.size() && copies->size() < kMaxCompactsPerFill) {
    const CompactCandidate candidate = sc.compact_ready[used++];
    if (candidate.id >= sc.blas.size()) continue;
    auto& blas = sc.blas[candidate.id];
    if (!blas.alive || blas.retiring || !blas.built || blas.dynamic || blas.compacted || blas.address != candidate.address) {
      continue;
    }
    Block storage;
    if (!PoolAllocate(device, sc.structures, candidate.size, &storage)) {
      --used;  // no room: this candidate stays for a later fill (Dec 13 2026, RT code skim bug 5: it was erased)
      break;
    }
    const auto& chunk = sc.structures.chunks[storage.chunk];
    VkAccelerationStructureCreateInfoKHR create = {};
    create.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
    create.buffer = chunk.buffer.buffer;
    create.offset = chunk.base + storage.offset;
    create.size = candidate.size;
    create.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    VkAccelerationStructureKHR handle = VK_NULL_HANDLE;
    if (g_vk.create_as(device, &create, nullptr, &handle) != VK_SUCCESS) {
      PoolFree(sc.structures, storage);
      continue;
    }
    VkAccelerationStructureDeviceAddressInfoKHR address_info = {};
    address_info.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR;
    address_info.accelerationStructure = handle;
    const VkDeviceAddress address = g_vk.as_address(device, &address_info);
    if (address == 0u) {
      g_vk.destroy_as(device, handle, nullptr);
      PoolFree(sc.structures, storage);
      continue;
    }
    copies->push_back({candidate.id, blas.handle, blas.storage, blas.address});
    sc.stats.compact_before_bytes += blas.storage.size;
    sc.stats.compact_after_bytes += storage.size;
    blas.handle = handle;
    blas.address = address;
    blas.storage = storage;
    blas.compacted = true;
    // Not yet in the alive table: frames already queued would place ghosts on it before the copy
    // runs. DestroyRetiredStructures switches the table once the copy's submit has finished.
  }
  sc.compact_ready.erase(sc.compact_ready.begin(), sc.compact_ready.begin() + static_cast<std::ptrdiff_t>(used));
}

// The build submit failed: the planned copies did not happen, so each mesh goes back to its old structure.
void UndoCompaction(VkDevice device, const std::vector<CompactCopy>& copies) {
  auto& sc = g_scene;
  for (const auto& copy : copies) {
    if (copy.id >= sc.blas.size()) continue;
    auto& blas = sc.blas[copy.id];
    sc.stats.compact_before_bytes -= std::min(sc.stats.compact_before_bytes, copy.source_storage.size);
    sc.stats.compact_after_bytes -= std::min(sc.stats.compact_after_bytes, blas.storage.size);
    g_vk.destroy_as(device, blas.handle, nullptr);
    PoolFree(sc.structures, blas.storage);
    blas.handle = copy.source;
    blas.address = copy.source_address;
    blas.storage = copy.source_storage;
    blas.compacted = false;
    SetAliveAddress(copy.id);
  }
}

// Under g_scene_mutex: above kEvictAbovePercent of a cap, the least recently used meshes (not used
// in the last two fills, not in any slot, not in an unfinished build) are dropped down to
// kEvictToPercent, at most kMaxEvictionsPerFill per fill. Retired meshes not destroyed yet count as
// already gone.
void EvictLeastUsed(VkDevice device) {
  auto& sc = g_scene;
  const auto above = [&sc](std::uint64_t percent) {
    const std::uint64_t structures = sc.structures.used - std::min(sc.structures.used, sc.retiring_structure_bytes);
    const std::uint64_t indices = sc.index_pool.used - std::min(sc.index_pool.used, sc.retiring_index_bytes);
    const std::uint64_t structure_limit = std::min(sc.structures.cap, sc.structures.evict_limit);
    const std::uint64_t index_limit = std::min(sc.index_pool.cap, sc.index_pool.evict_limit);
    return structures * 100u > structure_limit * percent || indices * 100u > index_limit * percent;
  };
  if (!above(kEvictAbovePercent)) return;
  std::vector<std::pair<std::uint64_t, std::uint32_t>> candidates;
  const auto* ghost_used =
      ReflectionGhostsEnabled() && sc.memory_stats_readback.mapped != nullptr
              && sc.memory_stats_readback.size >= kReadbackGhostUsedOffset + kGhostUsedBytes
          ? reinterpret_cast<const std::uint32_t*>(static_cast<const std::uint8_t*>(sc.memory_stats_readback.mapped)
                                                   + kReadbackGhostUsedOffset)
          : nullptr;
  const auto fill32 = static_cast<std::uint32_t>(sc.fill_serial & 0xFFFFFFFFull);
  std::uint64_t ghost_kept_candidates = 0u;
  for (std::uint32_t id = 1u; id < sc.blas.size(); ++id) {
    const auto& blas = sc.blas[id];
    if (!blas.alive || blas.retiring || blas.slot_refs != 0u || blas.last_used + 2u > sc.fill_serial) continue;
    if (blas.build_context < kBuildRing) {
      const auto& context = sc.builds[blas.build_context];
      if (context.serial == blas.build_serial && g_vk.fence_status(device, context.fence) != VK_SUCCESS) continue;
    }
    // Dec 8 2026 (the author: "when I look away from an object or I look down too fast, the remembered scenery ... disappear
    // too fast"): a mesh a remembered object used as a ghost counts as used then, so meshes nothing uses go first and
    // remembered scenery in reach (appended) goes last. Before, only placing counted: ghost-only meshes went first.
    std::uint64_t last = blas.last_used;
    if (ghost_used != nullptr && id < kGhostIds && ghost_used[id] != 0u) {
      const std::uint32_t since = fill32 - ghost_used[id];  // fills since its last append (wraps safely)
      if (since < kGhostLifetimeFills && since <= sc.fill_serial) {
        last = std::max<std::uint64_t>(last, sc.fill_serial - since);
        ++ghost_kept_candidates;
      }
    }
    candidates.emplace_back(last, id);
  }
  std::sort(candidates.begin(), candidates.end());
  std::size_t evicted = 0u;
  for (const auto& [last_used, id] : candidates) {
    if (evicted >= kMaxEvictionsPerFill || !above(kEvictToPercent)) break;
    RetireBlas(id);
    ++evicted;
  }
  sc.stats.evictions += evicted;
  sc.stats.evict_batch_max = std::max<std::uint64_t>(sc.stats.evict_batch_max, evicted);
  // How many of the dropped meshes remembered objects had used (log: "evicted while in use as ghosts").
  for (std::size_t i = 0u; i < evicted && i < candidates.size(); ++i) {
    const std::uint32_t id = candidates[i].second;
    if (ghost_used != nullptr && id < kGhostIds && ghost_used[id] != 0u
        && fill32 - ghost_used[id] < 64u) {
      ++sc.stats.evicted_ghost_meshes;
    }
  }
  (void)ghost_kept_candidates;
}

// The geometry of a record as a bottom-level build (the game's own buffers, by device address).
// Why a record's geometry could not be used (MakeBlasJob).
enum RejectReason : int {
  kRejectNone,
  kRejectNotAddressable,  // the positions or indices are not in a buffer DGI flagged
  kRejectVertexOffset,    // the first vertex lies past the end of the position buffer
  kRejectIndexRange,      // the index range runs past the end of the index buffer
  kRejectAlignment,
  kRejectOther,
  kRejectCount
};

bool LeafEntry(VkDevice device, const DrawRecord& r, VkDeviceAddress index_copy, std::uint64_t layout_counts,
               std::array<std::uint32_t, 16>* entry) {
  g_leaf_tries.fetch_add(1u, std::memory_order_relaxed);
  if ((r.leaf_bits & kLeafValid) == 0u || r.uv_buffer == 0u || r.uv_stride == 0u) {
    g_leaf_no_uv.fetch_add(1u, std::memory_order_relaxed);
    return false;
  }
  if (index_copy == 0u) {
    g_leaf_no_index_copy.fetch_add(1u, std::memory_order_relaxed);
    return false;
  }
  const auto uv = GameBufferWithAddress(device, r.uv_buffer);
  if (!uv.has_value() || !uv->addressable || uv->address == 0u || r.uv_offset_bytes >= uv->size
      || ((uv->address + r.uv_offset_bytes) % 4u) != 0u || (r.uv_stride % 4u) != 0u) {
    g_leaf_unaddressable.fetch_add(1u, std::memory_order_relaxed);
    return false;
  }
  const VkDeviceAddress uv_address = uv->address + r.uv_offset_bytes;
  // Dec 8 2026 (GPU crash at 02:07 with leaves on): every read the trace makes is bounded. The UV buffer's vertices
  // from this draw's first one (a 4-byte read past a vertex's UV stays inside the stride), the layout's texture and
  // material counts, and only this frame's draws (an older one's set may already be rewritten).
  const std::uint64_t counts = layout_counts;  // the bound set's (ClampedSetCounts; bug skim item 5)
  const std::uint32_t texture_count = static_cast<std::uint32_t>(counts >> 32u);
  const std::uint32_t material_count = static_cast<std::uint32_t>(counts & 0xFFFFFFFFull);
  const std::uint64_t uv_vertices = (uv->size - r.uv_offset_bytes) / r.uv_stride;
  if (r.frame != g_leaf_frame || texture_count == 0u || material_count == 0u || uv_vertices == 0u
      || r.indices.material() >= material_count) {
    g_leaf_guarded.fetch_add(1u, std::memory_order_relaxed);
    return false;
  }
  std::uint32_t cut_bits = 0u;
  std::memcpy(&cut_bits, &r.leaf_cut, 4u);
  *entry = {static_cast<std::uint32_t>(uv_address), static_cast<std::uint32_t>(uv_address >> 32u),
            static_cast<std::uint32_t>(index_copy), static_cast<std::uint32_t>(index_copy >> 32u),
            r.indices.material(), r.uv_stride, r.leaf_bits, cut_bits,
            static_cast<std::uint32_t>(std::min<std::uint64_t>(uv_vertices, 0xFFFFFFFFull)), texture_count,
            material_count, 0u, 0u, 0u, 0u, 0u};
  g_leaf_instances.fetch_add(1u, std::memory_order_relaxed);
  return true;
}

