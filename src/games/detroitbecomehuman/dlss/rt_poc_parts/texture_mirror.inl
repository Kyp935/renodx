// DGI's own texture array (band-aid item 23, Dec 12 2026; notes\Workflow\Band-aids research.md "Object Materials and
// glass sets"). Part of rt_poc.cpp: included at its place inside it (not a standalone header).
//
// The game's material textures are slots in its bindless array (set 1 b12, combined image samplers). A slot is freed
// when its texture leaves and handed to another texture, and the game patches its sets in place
// (notes\Reference\Exe\Exe descriptor sets.md). So a texture number kept from another frame can name another
// texture: the cause of the Object Materials out-of-bounds reads and wrong textures on remembered objects.
// Here DGI mirrors the game's writes to b12 (plain writes, copies, update templates) per game set, gives every texture
// (image view) a DGI slot that stays with it, and each fill writes for its scene slot:
//  - the translation table (set 2 b12): game slot -> DGI slot | generation << 16 (0 = none), for the game set this fill
//    binds as set 4, then per DGI slot its generation while it is live (else 0);
//  - DGI's array (set 2 b11, update-after-bind, partially bound): every live slot this scene set does not have yet.
// The trace stores the DGI slot a fresh material read translates to; a remembered object samples DGI's array with it
// while the generation matches. Lifetime follows the game's destroy rule (a view released in frame N is destroyed at
// the start of N + 4, after the GPU finished frame N + 1): a slot is live while its view was in the bound set this frame
// or the last; it is reused only after vkDestroyImageView (ReShade destroy_resource_view) or, when full, for a view
// not seen for 3 frames.

constexpr std::uint32_t kSceneTexMirrorBinding = 11u;  // set 2: DGI's own texture array
constexpr std::uint32_t kSceneTexMapBinding = 12u;     // set 2: this fill's translation table
constexpr std::uint32_t kGameTexSlots = 8192u;    // game slots translated (g_rb2DTextures holds up to 8,000)
constexpr std::uint32_t kTexMirrorSlots = 16384u;  // DGI's own array (set 2 b11)
constexpr std::uint32_t kTexMapWords = kGameTexSlots + kTexMirrorSlots;  // the translation table (set 2 b12)
constexpr std::size_t kMaxMirrorSets = 1024u;      // tracked game sets; past this the map starts again (counted)

struct MirrorElement {
  std::uint64_t view = 0u;
  std::uint64_t sampler = 0u;
  std::uint32_t layout = 0u;
};
struct MirrorTemplateEntry {
  std::uint32_t first = 0u, count = 0u;
  std::size_t offset = 0u, stride = 0u;
};
struct MirrorSlot {
  std::uint64_t key = 0u;         // Dec 13 2026: by_key's key (the view, or view + sampler + layout with texslots)
  std::uint64_t view = 0u;
  std::uint64_t sampler = 0u;
  std::uint32_t layout = 0u;
  std::uint16_t gen = 0u;         // bumped at every new content; 0 never used
  std::uint64_t last_seen = 0u;   // the frame (present count) it was last in a bound set
  bool used = false;
};
struct TexMirror {
  std::mutex mutex;
  std::unordered_map<std::uint64_t, std::vector<MirrorElement>> sets;               // game set -> its b12
  std::unordered_map<std::uint64_t, std::vector<MirrorTemplateEntry>> templates;    // update template -> b12 entries
  std::vector<MirrorSlot> slots = std::vector<MirrorSlot>(kTexMirrorSlots);
  // Dec 13 2026 (texslots, drop split: "slot reassigned" was almost all the same view met with another sampler, i.e.
  // the game binds one texture with different samplers in different sets, and each switch bumped the slot's generation
  // and dropped every stored reference): slots are found by key. texslots=1: one slot per (view, sampler, layout), so
  // each combination keeps a steady generation; texslots=0: one slot per view, re-assigned on a change (as before).
  std::unordered_map<std::uint64_t, std::uint32_t> by_key;                          // key -> DGI slot
  std::unordered_map<std::uint64_t, std::vector<std::uint32_t>> by_view;            // view -> its DGI slots
  int keyed_mode = -1;                                                              // the texslots value by_key was built with
  // Dec 13 2026 (Gemini's review, G4): freed slots are reused oldest first (FIFO), so a destroyed view's slot is not the
  // very next one handed out; reuse spreads over the array (clearer debugging; generations still guard every read).
  std::deque<std::uint32_t> free_slots;
  // Views the game destroyed (a write naming the handle again, a new view, takes it out): never written into DGI's
  // array, even if a tracked set still names one (a set the game will not bind again, or a write the mirror missed).
  std::unordered_set<std::uint64_t> dead_views;
  std::deque<std::uint64_t> dead_order;  // Dec 13 2026: destroy order, so the cap drops the oldest, not all of them
  std::uint32_t next_never_used = 0u;
  // Counters since the last log (under the mutex).
  std::uint64_t writes = 0u, copies = 0u, template_writes = 0u, sets_cleared = 0u, views_destroyed = 0u;
  std::uint64_t slots_new = 0u, slots_evicted = 0u, full = 0u, unknown_set = 0u, descriptors_written = 0u;
  // Dec 13 2026 (material record design, Gemini's split): why a slot's generation changed: the same view met with
  // another sampler / another layout (a set binding it differently), or a freed slot handed to a new view.
  std::uint64_t gen_sampler = 0u, gen_layout = 0u, slots_reused = 0u;
};
TexMirror& Mirror() {
  static TexMirror mirror;
  return mirror;
}
std::atomic<int> g_tex_mirror_live{1};  // test builds' "texmirror=0|1" (default 1); 0 = the old cached numbers
std::atomic<int> g_tex_slots_live{1};   // Dec 13 2026: test builds' "texslots=0|1" (default 1): a slot per view + sampler
bool TexMirrorWanted() { return g_tex_mirror_live.load(std::memory_order_relaxed) != 0 && ReflectionsWanted(); }
// The game's writes are tracked whenever RT reflections run, whatever the switch: a mirror that missed writes while it
// was off could name a view the game has since destroyed.
bool TexMirrorTracking() { return ReflectionsWanted(); }

void MirrorSetElementsLocked(TexMirror& m, std::uint64_t set, std::uint32_t first, std::uint32_t count,
                             const auto& element_at) {
  if (first >= kGameTexSlots || count == 0u) return;
  if (m.sets.size() > kMaxMirrorSets && m.sets.find(set) == m.sets.end()) {
    m.sets.clear();
    ++m.sets_cleared;
  }
  auto& elements = m.sets[set];
  const std::uint32_t end = std::min(kGameTexSlots, first + count);
  if (elements.size() < end) elements.resize(end);
  for (std::uint32_t i = first; i < end; ++i) {
    elements[i] = element_at(i - first);
    if (!m.dead_views.empty() && elements[i].view != 0u) m.dead_views.erase(elements[i].view);  // a new view, same handle
  }
}

// vkUpdateDescriptorSets: writes and copies into b12 (combined image samplers).
void MirrorOnWrites(std::uint32_t write_count, const VkWriteDescriptorSet* writes, std::uint32_t copy_count,
                    const VkCopyDescriptorSet* copies) {
  if (!TexMirrorTracking()) return;
  bool any = false;
  for (std::uint32_t i = 0u; i < write_count && writes != nullptr && !any; ++i) {
    any = writes[i].dstBinding == kLeafTextureBinding
          && writes[i].descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER && writes[i].pImageInfo != nullptr;
  }
  for (std::uint32_t i = 0u; i < copy_count && copies != nullptr && !any; ++i) {
    any = copies[i].dstBinding == kLeafTextureBinding;
  }
  if (!any) return;
  auto& m = Mirror();
  const std::lock_guard lock(m.mutex);
  for (std::uint32_t i = 0u; i < write_count && writes != nullptr; ++i) {
    const auto& w = writes[i];
    if (w.dstBinding != kLeafTextureBinding || w.descriptorType != VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
        || w.pImageInfo == nullptr) {
      continue;
    }
    ++m.writes;
    MirrorSetElementsLocked(m, Opaque(w.dstSet), w.dstArrayElement, w.descriptorCount, [&w](std::uint32_t k) {
      return MirrorElement{Opaque(w.pImageInfo[k].imageView), Opaque(w.pImageInfo[k].sampler),
                           static_cast<std::uint32_t>(w.pImageInfo[k].imageLayout)};
    });
  }
  for (std::uint32_t i = 0u; i < copy_count && copies != nullptr; ++i) {
    const auto& c = copies[i];
    if (c.dstBinding != kLeafTextureBinding) continue;
    ++m.copies;
    // Gathered first (the destination may be the source's map entry, and inserting may rehash).
    std::vector<MirrorElement> copied(c.descriptorCount);
    const auto source = c.srcBinding == kLeafTextureBinding ? m.sets.find(Opaque(c.srcSet)) : m.sets.end();
    for (std::uint32_t k = 0u; k < c.descriptorCount; ++k) {
      const std::uint32_t from = c.srcArrayElement + k;
      if (source != m.sets.end() && from < source->second.size()) copied[k] = source->second[from];
    }
    MirrorSetElementsLocked(m, Opaque(c.dstSet), c.dstArrayElement, c.descriptorCount,
                            [&copied](std::uint32_t k) { return copied[k]; });
  }
}

void MirrorOnTemplateCreated(VkDescriptorUpdateTemplate update_template, const VkDescriptorUpdateTemplateCreateInfo* info) {
  if (info == nullptr) return;
  std::vector<MirrorTemplateEntry> entries;
  for (std::uint32_t i = 0u; i < info->descriptorUpdateEntryCount && info->pDescriptorUpdateEntries != nullptr; ++i) {
    const auto& e = info->pDescriptorUpdateEntries[i];
    if (e.dstBinding == kLeafTextureBinding && e.descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
        && e.descriptorCount != 0u) {
      entries.push_back({e.dstArrayElement, e.descriptorCount, e.offset, e.stride});
    }
  }
  auto& m = Mirror();
  const std::lock_guard lock(m.mutex);
  if (entries.empty()) {
    m.templates.erase(Opaque(update_template));
  } else {
    m.templates[Opaque(update_template)] = std::move(entries);
  }
}

void MirrorOnTemplateDestroyed(VkDescriptorUpdateTemplate update_template) {
  auto& m = Mirror();
  const std::lock_guard lock(m.mutex);
  m.templates.erase(Opaque(update_template));
}

void MirrorOnTemplateUpdate(VkDescriptorSet set, VkDescriptorUpdateTemplate update_template, const void* data) {
  if (data == nullptr || !TexMirrorTracking()) return;
  auto& m = Mirror();
  const std::lock_guard lock(m.mutex);
  const auto found = m.templates.find(Opaque(update_template));
  if (found == m.templates.end()) return;
  ++m.template_writes;
  const auto* bytes = static_cast<const std::uint8_t*>(data);
  for (const auto& e : found->second) {
    MirrorSetElementsLocked(m, Opaque(set), e.first, e.count, [bytes, &e](std::uint32_t k) {
      VkDescriptorImageInfo info = {};
      std::memcpy(&info, bytes + e.offset + static_cast<std::size_t>(k) * e.stride, sizeof(info));
      return MirrorElement{Opaque(info.imageView), Opaque(info.sampler), static_cast<std::uint32_t>(info.imageLayout)};
    });
  }
}

// Sets the game freed or whose pool it reset.
void MirrorForgetSets(const std::vector<std::uint64_t>& sets) {
  auto& m = Mirror();
  const std::lock_guard lock(m.mutex);
  if (m.sets.empty()) return;
  for (const std::uint64_t set : sets) m.sets.erase(set);
}

// ReShade destroy_resource_view (before the view goes): its DGI slot is freed. The game destroys a view only after its
// own work of the frames that could use it has finished (the destroy rule), and DGI uses a slot only while its view was
// in the bound set this frame or the last, so no DGI work still reads it. Its descriptor stays in DGI's sets until the
// slot is reused (partially bound: never read meanwhile, the generation check sees to that).
void MirrorOnViewDestroyed(std::uint64_t view) {
  if (view == 0u) return;
  auto& m = Mirror();
  const std::lock_guard lock(m.mutex);
  // Bounded (Dec 13 2026, RT code skim bug 9): the oldest 8,192 go when over 65,536, not the whole set (a full clear
  // let a missed element naming a just-destroyed view be written into DGI's array again). A handle in the order list
  // that was taken out by a new write is simply not found.
  if (m.dead_views.size() > 65536u) {
    for (std::uint32_t k = 0u; k < 8192u && !m.dead_order.empty(); ++k) {
      m.dead_views.erase(m.dead_order.front());
      m.dead_order.pop_front();
    }
  }
  if (m.dead_order.size() > 131072u) m.dead_order.pop_front();  // stale order entries of handles written again
  if (m.dead_views.insert(view).second) m.dead_order.push_back(view);
  const auto found = m.by_view.find(view);
  if (found != m.by_view.end()) {
    for (const std::uint32_t index : found->second) {
      auto& slot = m.slots[index];
      m.by_key.erase(slot.key);
      slot.used = false;
      slot.view = 0u;
      slot.key = 0u;
      m.free_slots.push_back(index);
    }
    m.by_view.erase(found);
    ++m.views_destroyed;
  }
  // Elements of tracked sets that name it are left: a set still naming a destroyed view is never bound again.
}

// The key a view's element is found by (texslots: view + sampler + layout mixed; else the view).
std::uint64_t MirrorKey(const MirrorElement& e, bool per_sampler) {
  if (!per_sampler) return e.view;
  std::uint64_t h = e.view * 0x9E3779B97F4A7C15ull;
  h ^= (e.sampler + 0x632BE59BD9B4E019ull + (h << 6u) + (h >> 2u));
  h ^= (static_cast<std::uint64_t>(e.layout) + 0x85EBCA77C2B2AE63ull + (h << 6u) + (h >> 2u));
  return h != 0u ? h : 1u;
}

void MirrorForgetSlotLocked(TexMirror& m, std::uint32_t index) {
  auto& slot = m.slots[index];
  m.by_key.erase(slot.key);
  const auto views = m.by_view.find(slot.view);
  if (views != m.by_view.end()) {
    auto& list = views->second;
    list.erase(std::remove(list.begin(), list.end(), index), list.end());
    if (list.empty()) m.by_view.erase(views);
  }
}

// Under the mutex: the DGI slot for an element (assigned, or with texslots=0 re-assigned when its sampler / layout
// changed), or kTexMirrorSlots when none is free. Every slot of the element's view counts as seen: liveness follows the
// view's lifetime (the game's destroy rule), whichever sampler it came with.
std::uint32_t MirrorSlotForLocked(TexMirror& m, const MirrorElement& e, std::uint64_t frame) {
  const int mode = g_tex_slots_live.load(std::memory_order_relaxed) != 0 ? 1 : 0;
  if (m.keyed_mode != mode) {
    // The keying changed (a test word): every slot is let go once, so no key of the other kind is left.
    for (std::uint32_t i = 0u; i < kTexMirrorSlots; ++i) {
      auto& slot = m.slots[i];
      if (!slot.used) continue;
      slot.used = false;
      slot.view = 0u;
      slot.key = 0u;
      m.free_slots.push_back(i);
    }
    m.by_key.clear();
    m.by_view.clear();
    m.keyed_mode = mode;
  }
  const std::uint64_t key = MirrorKey(e, mode != 0);
  const auto mark_view_seen = [&m, &e, frame]() {
    const auto views = m.by_view.find(e.view);
    if (views != m.by_view.end()) {
      for (const std::uint32_t index : views->second) m.slots[index].last_seen = frame;
    }
  };
  const auto found = m.by_key.find(key);
  if (found != m.by_key.end()) {
    auto& slot = m.slots[found->second];
    if (slot.view == e.view && (slot.sampler != e.sampler || slot.layout != e.layout)) {
      // texslots=0 (or a key collision): the same slot re-assigned to the new combination.
      if (slot.sampler != e.sampler) {
        ++m.gen_sampler;
      } else {
        ++m.gen_layout;
      }
      slot.sampler = e.sampler;
      slot.layout = e.layout;
      slot.gen = static_cast<std::uint16_t>(slot.gen == 0xFFFFu ? 1u : slot.gen + 1u);
    }
    if (slot.view == e.view) {
      mark_view_seen();
      return found->second;
    }
    // A key collision with another view (practically never): that slot is let go and a new one taken below.
    MirrorForgetSlotLocked(m, found->second);
    slot.used = false;
    slot.view = 0u;
    slot.key = 0u;
    m.free_slots.push_back(found->second);
  }
  std::uint32_t index = kTexMirrorSlots;
  if (!m.free_slots.empty()) {
    index = m.free_slots.front();
    m.free_slots.pop_front();
    ++m.slots_reused;
  } else if (m.next_never_used < kTexMirrorSlots) {
    index = m.next_never_used++;
  } else {
    // Full: the slot seen longest ago, if not live for any frame DGI's work may still read (3 frames).
    std::uint64_t oldest = frame;
    for (std::uint32_t i = 0u; i < kTexMirrorSlots; ++i) {
      const auto& slot = m.slots[i];
      if (slot.used && slot.last_seen + 3u < frame && slot.last_seen < oldest) {
        oldest = slot.last_seen;
        index = i;
      }
    }
    if (index == kTexMirrorSlots) {
      ++m.full;
      return kTexMirrorSlots;
    }
    MirrorForgetSlotLocked(m, index);
    ++m.slots_evicted;
  }
  auto& slot = m.slots[index];
  slot.key = key;
  slot.view = e.view;
  slot.sampler = e.sampler;
  slot.layout = e.layout;
  slot.gen = static_cast<std::uint16_t>(slot.gen == 0xFFFFu ? 1u : slot.gen + 1u);
  slot.used = true;
  m.by_key[key] = index;
  m.by_view[e.view].push_back(index);
  ++m.slots_new;
  mark_view_seen();
  return index;
}

// The fill of one scene slot: the translation table for `game_set` (the set this fill binds as set 4) into `map`
// (kTexMapWords words, host-visible), and DGI's array (b11) of `scene_set` brought up to date, `written` holding the
// generation each of its elements has (kTexMirrorSlots). The scene set is bound in the trace's recorded but not yet
// submitted command buffer and its slot's last submit has finished (FillScene's fence check): b11 is update-after-bind.
// Returns false (map all zero) when the game set is not tracked.
bool MirrorFillSlot(VkDevice device, std::uint64_t game_set, std::uint64_t frame, VkDescriptorSet scene_set,
                    std::uint32_t* map, std::vector<std::uint16_t>* written) {
  if (map == nullptr || written == nullptr) return false;
  std::memset(map, 0, static_cast<std::size_t>(kTexMapWords) * 4u);
  if (!TexMirrorWanted() || scene_set == VK_NULL_HANDLE || g_vk.update_descriptor_sets == nullptr) return false;
  if (written->size() != kTexMirrorSlots) written->assign(kTexMirrorSlots, 0u);
  auto& m = Mirror();
  const std::lock_guard lock(m.mutex);  // also held by the destroy hook: no view goes while it is written below
  const auto found = game_set != 0u ? m.sets.find(game_set) : m.sets.end();
  if (found == m.sets.end()) {
    ++m.unknown_set;
    return false;
  }
  const auto& elements = found->second;
  for (std::uint32_t i = 0u; i < elements.size() && i < kGameTexSlots; ++i) {
    const auto& e = elements[i];
    if (e.view == 0u || m.dead_views.count(e.view) != 0u) continue;
    const std::uint32_t index = MirrorSlotForLocked(m, e, frame);
    if (index < kTexMirrorSlots) map[i] = index | (static_cast<std::uint32_t>(m.slots[index].gen) << 16u);
  }
  // Live generations, and the elements this scene set lacks.
  thread_local std::vector<VkDescriptorImageInfo> infos;
  thread_local std::vector<VkWriteDescriptorSet> writes;
  infos.clear();
  writes.clear();
  for (std::uint32_t i = 0u; i < kTexMirrorSlots; ++i) {
    const auto& slot = m.slots[i];
    // Dec 13 2026 (drop counters, Gemini's question): a used slot that is NOT live gets bit 30 + its age in frames
    // (bits 24-27, up to 15) + its generation, so the trace can say why a remembered read dropped. It never equals a
    // generation (bit 30), so MirrorLiveSlot still treats it as not live: nothing reads its descriptor.
    if (slot.used && slot.last_seen + 1u < frame) {
      const std::uint64_t age = std::min<std::uint64_t>(frame - slot.last_seen, 15u);
      map[kGameTexSlots + i] = 0x40000000u | (static_cast<std::uint32_t>(age) << 24u) | slot.gen;
    }
    if (!slot.used || slot.last_seen + 1u < frame) continue;
    map[kGameTexSlots + i] = slot.gen;
    if ((*written)[i] != slot.gen) infos.push_back({reinterpret_cast<VkSampler>(slot.sampler),
                                                    reinterpret_cast<VkImageView>(slot.view),
                                                    static_cast<VkImageLayout>(slot.layout)});
  }
  // (The image infos are complete before the writes point into them: no reallocation after this.)
  std::size_t at = 0u;
  for (std::uint32_t i = 0u; i < kTexMirrorSlots; ++i) {
    const auto& slot = m.slots[i];
    if (!slot.used || slot.last_seen + 1u < frame || (*written)[i] == slot.gen) continue;
    VkWriteDescriptorSet w = {};
    w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w.dstSet = scene_set;
    w.dstBinding = kSceneTexMirrorBinding;
    w.dstArrayElement = i;
    w.descriptorCount = 1u;
    w.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    w.pImageInfo = &infos[at++];
    writes.push_back(w);
    (*written)[i] = slot.gen;
  }
  if (!writes.empty()) {
    g_vk.update_descriptor_sets(device, static_cast<std::uint32_t>(writes.size()), writes.data(), 0u, nullptr);
    m.descriptors_written += writes.size();
  }
  return true;
}

// The 5 s log line (test builds): the mirror's own counters.
std::string MirrorLogText() {
  auto& m = Mirror();
  const std::lock_guard lock(m.mutex);
  std::uint32_t used = 0u;
  for (const auto& slot : m.slots) used += slot.used ? 1u : 0u;
  std::string text = std::format(
      "texture mirror (item 23, 5 s): game sets tracked {} (map restarted {}), b12 writes {} / copies {} / template "
      "updates {}; DGI slots used {} of {}, new {}, evicted {}, full {}; views destroyed {}; fills whose set was not "
      "tracked {}; descriptors written {}; generation changes: same view, other sampler {} / other layout {}, freed "
      "slot reused for a new view {}",
      m.sets.size(), m.sets_cleared, m.writes, m.copies, m.template_writes, used, kTexMirrorSlots, m.slots_new,
      m.slots_evicted, m.full, m.views_destroyed, m.unknown_set, m.descriptors_written, m.gen_sampler, m.gen_layout,
      m.slots_reused);
  m.gen_sampler = m.gen_layout = m.slots_reused = 0u;
  m.writes = m.copies = m.template_writes = m.sets_cleared = m.views_destroyed = 0u;
  m.slots_new = m.slots_evicted = m.full = m.unknown_set = m.descriptors_written = 0u;
  return text;
}
