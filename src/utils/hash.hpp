/*
 * Copyright (C) 2024 Carlos Lopez
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <array>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <utility>

namespace renodx::utils::hash {

struct HashPair {
  /// https://chromium.googlesource.com/chromium/+/02456cb7f063e2d2f6ee3c7cbacbfc239b171ac3/cc/hash_pair.h
  template <class T1, class T2>
  size_t operator()(const std::pair<T1, T2> value) const {
    const uint32_t short_random1 = 842304669U;
    const uint32_t short_random2 = 619063811U;
    const uint32_t short_random3 = 937041849U;
    const uint32_t short_random4 = 3309708029U;

    const auto value1 = static_cast<uint64_t>(value.first);
    const auto value2 = static_cast<uint64_t>(value.second);
    const auto value1a = static_cast<uint32_t>(value1 & 0xffffffff);
    const auto value1b = static_cast<uint32_t>((value1 >> 32) & 0xffffffff);
    const auto value2a = static_cast<uint32_t>(value2 & 0xffffffff);
    const auto value2b = static_cast<uint32_t>((value2 >> 32) & 0xffffffff);

    const uint64_t product1 = static_cast<uint64_t>(value1a) * short_random1;
    const uint64_t product2 = static_cast<uint64_t>(value1b) * short_random2;
    const uint64_t product3 = static_cast<uint64_t>(value2a) * short_random3;
    const uint64_t product4 = static_cast<uint64_t>(value2b) * short_random4;

    uint64_t hash64 = product1 + product2 + product3 + product4;

    if (sizeof(std::size_t) >= sizeof(uint64_t)) {
      return static_cast<std::size_t>(hash64);
    }

    const uint64_t odd_random = 1578233944LL << 32 | 194370989LL;
    const uint32_t shift_random = 20591U << 16;

    hash64 = hash64 * odd_random + shift_random;
    const auto high_bits = static_cast<std::size_t>(hash64 >> (sizeof(uint64_t) - sizeof(std::size_t)));
    return high_bits;
  }
};

// DGI override (fsr-patch/src/utils/hash.hpp, Dec 7 2026, precompile work): the same CRC-32 (polynomial 0xEDB88320,
// same values as RenoDX's byte-at-a-time loop) computed eight bytes at a time ("slicing-by-8"), about 4-5x faster.
// Every game pipeline's shaders are hashed several times when the game creates them, so this shortens that work.
namespace detail {
constexpr std::array<std::array<uint32_t, 256>, 8> MakeCrc32Tables() {
  std::array<std::array<uint32_t, 256>, 8> t = {};
  for (uint32_t i = 0; i < 256; ++i) {
    uint32_t c = i;
    for (int k = 0; k < 8; ++k) c = (c & 1u) != 0u ? 0xEDB88320u ^ (c >> 1u) : c >> 1u;
    t[0][i] = c;
  }
  for (uint32_t i = 0; i < 256; ++i) {
    for (size_t s = 1; s < 8; ++s) t[s][i] = (t[s - 1][i] >> 8u) ^ t[0][t[s - 1][i] & 0xFFu];
  }
  return t;
}
inline constexpr auto kCrc32Tables = MakeCrc32Tables();
}  // namespace detail

inline uint32_t UpdateCRC32(uint32_t crc, const uint8_t* data, size_t size) {
  const auto& t = detail::kCrc32Tables;
  while (size >= 8) {
    uint32_t one = 0;
    uint32_t two = 0;
    std::memcpy(&one, data, 4);  // little-endian (x64)
    std::memcpy(&two, data + 4, 4);
    one ^= crc;
    crc = t[7][one & 0xFFu] ^ t[6][(one >> 8u) & 0xFFu] ^ t[5][(one >> 16u) & 0xFFu] ^ t[4][one >> 24u]
          ^ t[3][two & 0xFFu] ^ t[2][(two >> 8u) & 0xFFu] ^ t[1][(two >> 16u) & 0xFFu] ^ t[0][two >> 24u];
    data += 8;
    size -= 8;
  }
  for (; size != 0; --size, ++data) {
    crc = (crc >> 8u) ^ t[0][(crc ^ (*data)) & 0xFFu];
  }
  return crc;
}

inline uint32_t FinalizeCRC32(uint32_t crc) {
  return ~crc;
}

inline uint32_t ComputeCRC32(const uint8_t* data, size_t size) {
  return FinalizeCRC32(UpdateCRC32(0xFFFFFFFFu, data, size));
}

}  // namespace renodx::utils::hash
