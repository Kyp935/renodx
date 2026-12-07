#ifndef SRC_GAMES_DETROITBECOMEHUMAN_DLSS_MAPPED_READ_HPP_
#define SRC_GAMES_DETROITBECOMEHUMAN_DLSS_MAPPED_READ_HPP_

// Reading a few bytes of a game buffer on the CPU (Dec 5 2026, Dec 2 review Fix 28).
//
// First through the game's own persistent mapping (the layer tracks vkBindBufferMemory and vkMapMemory). Only when
// the game has NOT mapped that memory (or the layer does not know the buffer) does DGI map it itself: Vulkan forbids
// mapping memory that is already mapped, and our unmap would end the game's own mapping. When the game has mapped the
// memory but the read failed for another reason (the bytes lie outside the mapped range), nothing is read.

#include <cstdint>
#include <cstring>

#include <include/reshade.hpp>

#include "embedded_bootstrap.hpp"

namespace renodx::games::detroitbecomehuman::dlss::mapped_read {

// True when DGI may map the memory itself: the game never mapped it, unmapped it again (the layer keeps the entry with
// no pointer: kMappedPointerMissing, seen once at the first TAA capture on Dec 5), or the layer does not know the
// buffer. False when the game holds a mapping that does not cover the bytes (range details).
[[nodiscard]] inline bool GameHoldsNoMapping(dlss::embedded::MappedBufferReadDetail detail) {
  using Detail = dlss::embedded::MappedBufferReadDetail;
  return detail == Detail::kMappedMemoryMissing || detail == Detail::kMappedPointerMissing
         || detail == Detail::kBufferBindingMissing || detail == Detail::kDeviceUnavailable;
}

[[nodiscard]] inline bool ReadGameBuffer(reshade::api::device* device, reshade::api::resource buffer,
                                         std::uint64_t offset, std::uint64_t size, void* destination) {
  if (device == nullptr || buffer.handle == 0u || size == 0u || destination == nullptr) return false;
  dlss::embedded::MappedBufferReadDiagnostics diagnostics = {};
  if (dlss::embedded::ReadPersistentlyMappedBufferRange(device->get_native(), buffer.handle, offset, size,
                                                        destination, &diagnostics)) {
    return true;
  }
  if (!GameHoldsNoMapping(diagnostics.detail)) return false;
  void* mapped = nullptr;
  if (!device->map_buffer_region(buffer, offset, size, reshade::api::map_access::read_only, &mapped)
      || mapped == nullptr) {
    return false;
  }
  std::memcpy(destination, mapped, static_cast<std::size_t>(size));
  device->unmap_buffer_region(buffer);
  return true;
}

}  // namespace renodx::games::detroitbecomehuman::dlss::mapped_read

#endif  // SRC_GAMES_DETROITBECOMEHUMAN_DLSS_MAPPED_READ_HPP_
