// The game's shaders DGI recognises, by hash (CRC32 of the SPIR-V, the RenoDX hash), in one place (Rebuild plan Phase 2,
// Dec 10 2026: "one table of the game's passes by hash with the game's own names"). The names in the comments are the
// game's own constant-buffer names from its shader table (old-game-files\shadercode-exe\catalogue.tsv); passes without
// one are described. The constants elsewhere (supported_build.hpp, ao_capture.hpp, ...) are aliases of these.
//
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>

namespace renodx::games::detroitbecomehuman::game_shaders {

// Ambient occlusion (compute).
inline constexpr std::uint32_t kHbao = 0x2D2071B2u;          // POST_PROCESSING_HBAO_COMPUTE
inline constexpr std::uint32_t kHbaoBlur = 0xE9DF0773u;      // POST_PROCESSING_HBAO_GRAINY_BLUR
inline constexpr std::uint32_t kDilateTiles = 0x94C0FAD2u;   // DILATE_TILES (the AO tile pass)
inline constexpr std::uint32_t kDepthMin4x = 0x3716A34Fu;    // POST_PROCESSING_DOWN_SAMPLE_4X_DEPTH_MIN

// Reflections.
inline constexpr std::uint32_t kSsrRayMarch = 0xBDD97306u;   // the game's SSR ray march (compute)
inline constexpr std::uint32_t kSsrTemporal = 0x293BCBD8u;   // TEMPORAL_AA_FOR_SSR (the SSR temporal filter)
inline constexpr std::uint32_t kCubemapPass = 0x32EC9A05u;   // the cubemap gather pass (fragment)
inline constexpr std::uint32_t kSsrComposite = 0x9FAEC0C2u;  // SSRBilateralUpSampling (SSR upsample / composite, compute)

// Characters (Dec 13 2026, rebuild Phase 4: moved here from rt_poc.cpp): two character vertex shaders RT treats as
// characters (RT test 6's "behind" culprits).
inline constexpr std::uint32_t kCharacterVertexA = 0x62F30790u;
inline constexpr std::uint32_t kCharacterVertexB = 0x2AB605E9u;

// Skin.
inline constexpr std::uint32_t kSkinPass = 0x64C6F05Cu;      // the skin pass (fragment; second half of its scattering)
inline constexpr std::uint32_t kSkinFirstPass = 0xA1794E98u; // the skin scattering's first half (fragment)

// Temporal AA (compute).
inline constexpr std::uint32_t kTemporalAa = 0xB5506A45u;         // TEMPORAL_AA
inline constexpr std::uint32_t kTemporalAaUpscale = 0x114B112Cu;  // TEMPORAL_AA, render scale below 100 %

// Motion blur (compute).
inline constexpr std::uint32_t kMotionBlur = 0xC03380A0u;         // POST_PROCESSING_MOTION_BLUR (final pass)
inline constexpr std::uint32_t kMotionBlurPrepare = 0x1AD796FEu;  // POST_PROCESSING_MOTION_BLUR (half-res prepare)
inline constexpr std::uint32_t kMotionBlurTiles = 0x72A4817Au;    // POST_PROCESSING_MOTION_BLUR (32x32 tile maximum)

// Depth of field (compute).
inline constexpr std::uint32_t kDofSplit = 0xE9907978u;      // POST_PROCESS_DOF
inline constexpr std::uint32_t kDofGather = 0x747E19D2u;     // POST_PROCESS_DOF
inline constexpr std::uint32_t kDofFill = 0x508514FBu;       // POST_PROCESS_DOF
inline constexpr std::uint32_t kDofComposite = 0xAC7A8193u;  // POST_PROCESS_DOF

}  // namespace renodx::games::detroitbecomehuman::game_shaders
