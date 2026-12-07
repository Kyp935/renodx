/*
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <array>
#include <cstdint>
#include <span>

namespace renodx::games::detroitbecomehuman::dlss::adapter_shaders {

inline constexpr std::array<std::uint32_t, 3u> kWorkgroupSize = {8u, 8u, 1u};

struct PrepareColorMotionBindings {
  static constexpr std::uint32_t kCurrentColor = 0u;
  static constexpr std::uint32_t kOutputColor = 1u;
};

struct PackColorBindings {
  static constexpr std::uint32_t kDlssColor = 0u;
  static constexpr std::uint32_t kOutputColorPass = 1u;
};

inline constexpr std::uint32_t kPackPushConstantOffset = 120u;
inline constexpr std::uint32_t kPackPushConstantSize = 8u;
inline constexpr std::uint32_t kPackPushConstantRangeSize = 128u;
static_assert(
    kPackPushConstantOffset + kPackPushConstantSize
    == kPackPushConstantRangeSize);

// Detroit SSGI: one descriptor set shared by the prefilter, main and
// denoise/composite passes (each shader declares only what it uses).
struct SsgiBindings {
  static constexpr std::uint32_t kNativeDepth = 0u;      // sampler2D
  static constexpr std::uint32_t kDepthMip0 = 1u;        // storage r32f, mips 0..4
  static constexpr std::uint32_t kDepthMipCount = 5u;
  static constexpr std::uint32_t kViewZ = 6u;            // sampler2D, all mips
  static constexpr std::uint32_t kSceneColor = 7u;       // sampler2D (GENERAL)
  static constexpr std::uint32_t kOutGI = 8u;            // storage rgba16f
  static constexpr std::uint32_t kOutEdges = 9u;         // storage r32f
  static constexpr std::uint32_t kWorkingGI = 10u;       // sampler2D
  static constexpr std::uint32_t kWorkingEdges = 11u;    // sampler2D
  static constexpr std::uint32_t kSceneColorRW = 12u;    // storage rgba16f
  static constexpr std::uint32_t kConstants = 13u;       // uniform buffer
  static constexpr std::uint32_t kMotionVectors = 14u;   // sampler2D (native)
  static constexpr std::uint32_t kHistoryGI = 15u;       // sampler2D (previous frame)
  static constexpr std::uint32_t kHistoryDepth = 16u;    // sampler2D (previous frame)
  static constexpr std::uint32_t kOutHistoryGI = 17u;    // storage rgba16f
  static constexpr std::uint32_t kOutHistoryDepth = 18u; // storage r32f
  static constexpr std::uint32_t kAccumulatedGI = 19u;   // sampler2D (this frame's output)
  static constexpr std::uint32_t kColorMip0 = 20u;       // storage rgba16f, mips 0..4
  static constexpr std::uint32_t kColorMips = 25u;       // sampler2D, all mips
  static constexpr std::uint32_t kGameNormals = 26u;     // usampler2D r32ui (captured at SSR)
  // GI Method 2 (CORTAO), bound only while that method runs.
  static constexpr std::uint32_t kPackedMip0 = 27u;      // storage r32ui, mips 0..5 (prepass out)
  static constexpr std::uint32_t kPackedMipCount = 6u;
  static constexpr std::uint32_t kPackedData = 33u;      // usampler2D, all mips, border sampler
  static constexpr std::uint32_t kOccluderTable = 34u;   // storage buffer (16-ray table)
  // SVGF GI denoiser ("GI Denoiser: SVGF"). The moment history is written every frame
  // by the temporal pass (empty while the denoiser is off).
  static constexpr std::uint32_t kMomentsHistory = 35u;  // sampler2D (previous frame)
  static constexpr std::uint32_t kOutMoments = 36u;      // storage rgba16f
  static constexpr std::uint32_t kSvgfSource = 37u;      // sampler2D (this frame's accumulated GI)
  static constexpr std::uint32_t kSvgfMoments = 38u;     // sampler2D (this frame's moments)
  static constexpr std::uint32_t kSvgfColorA = 39u;      // sampler2D
  static constexpr std::uint32_t kSvgfColorB = 40u;      // sampler2D
  static constexpr std::uint32_t kSvgfColorOutA = 41u;   // storage rgba16f
  static constexpr std::uint32_t kSvgfColorOutB = 42u;   // storage rgba16f
  static constexpr std::uint32_t kSvgfVarianceA = 43u;   // sampler2D
  static constexpr std::uint32_t kSvgfVarianceB = 44u;   // sampler2D
  static constexpr std::uint32_t kSvgfVarianceOutA = 45u;  // storage r32f
  static constexpr std::uint32_t kSvgfVarianceOutB = 46u;  // storage r32f
  // RT GI (research builds, Dec 2): the RT reflection pass's GI image (detroit_rt_gi), read by
  // detroit_rt_gi_import in place of SSGI's own trace. Written only while RT GI runs.
  static constexpr std::uint32_t kRtGi = 47u;              // sampler2D
  // The game's albedo (research builds, Dec 2; albedo_probe.hpp): our R8G8B8A8_SRGB image written by the
  // patched material shaders, read by the composite (detroit_ssgi_denoise). Always written: the colour MIPs
  // stand in when there is none (constants extra.x = 0).
  static constexpr std::uint32_t kGameAlbedo = 48u;        // sampler2D
  // The game's lighting split (Dec 2 2026 evening; Material Colors): rgb = its indirect light, a = its direct
  // light's luminance (Location 0's units; -1 unknown). For the GI's "Game Lighting Check" debug view (constants
  // extra.w = 1 when bound; the colour MIPs stand in otherwise).
  static constexpr std::uint32_t kGameLighting = 49u;      // sampler2D
  // The game's material info (Dec 2 2026 evening, item 5; Material Colors): r = its flags byte / 255, g = its scene
  // zone / 255 (albedo_probe.hpp FrameAlbedo::info_view), for the Material Flags / Scene Zones debug views. Bound with
  // the lighting split (extra.w); a stand-in otherwise.
  static constexpr std::uint32_t kGameInfo = 50u;          // sampler2D
  // The wet-surface mask for DLSS / FSR (item 5; ssgi_state.hpp g_wet_mask), written by the composite when extra2.x = 1.
  static constexpr std::uint32_t kWetMaskOut = 51u;        // storage r32f
  static constexpr std::uint32_t kGlassLayer = 52u;        // sampler2D: the game's glass layer (a = show-through)
  static constexpr std::uint32_t kCount = 53u;
};
inline constexpr std::array<std::uint32_t, 2u> kSsgiPrefilterTile = {16u, 16u};

// Contact shadows (Bend Studio's screen-space shadows): one descriptor set
// shared by the shadow pass and the clear / apply pass.
struct ContactBindings {
  static constexpr std::uint32_t kDepth = 0u;         // sampler2D (the game's depth)
  static constexpr std::uint32_t kMaskOut = 1u;       // storage r32f
  static constexpr std::uint32_t kConstants = 2u;     // uniform buffer
  static constexpr std::uint32_t kMaskIn = 3u;        // sampler2D
  static constexpr std::uint32_t kSceneColorRW = 4u;  // storage rgba16f
  // The game's sun shadow maps (depth; read with textureGather) and the game
  // normals captured at the SSR pass; 1x1 stand-ins when absent.
  static constexpr std::uint32_t kShadowCascades = 5u;  // sampler2D
  static constexpr std::uint32_t kShadowStatic = 6u;    // sampler2D
  static constexpr std::uint32_t kGameNormals = 7u;     // usampler2D (R32_UINT)
  // RT sun shadows (research builds, Dec 2; detroit_rt_sun_shadow): its per-frame block (uniform, at
  // adapter_runtime.cpp kContactRtFrameOffset of the constants buffer) and its counters (storage buffer).
  static constexpr std::uint32_t kRtFrame = 8u;
  static constexpr std::uint32_t kRtStats = 9u;
  // Shadow flicker filter (research builds, Dec 2 pm; detroit_contact_history): the mask's history over frames
  // (value, unused, frames, view z) read / written (ping-pong), and the game's motion vectors.
  static constexpr std::uint32_t kHistoryIn = 10u;      // sampler2D rgba16f
  static constexpr std::uint32_t kHistoryOut = 11u;     // storage rgba16f
  static constexpr std::uint32_t kMotionVectors = 12u;  // sampler2D
  // The game's lighting split (Dec 2 2026 evening; Material Colors; constants lighting_info.x = 1 when bound): the
  // sun's share of each pixel from the game's own direct / indirect light. A stand-in when absent.
  static constexpr std::uint32_t kGameLighting = 13u;   // sampler2D rgba16f
  // Item 5 (Dec 2 2026 evening; constants lighting_info.z = 1 when both are bound): the game's material info (r = its
  // flags byte, g = its scene zone; Material Colors) and the sun's entry of its light array (light 0, 112 bytes,
  // _uiSceneZoneBits at 104: device-local, so read here). Stand-ins when absent.
  static constexpr std::uint32_t kGameInfo = 14u;       // sampler2D rgba8 (r8g8 until Dec 3 2026)
  static constexpr std::uint32_t kSunLight = 15u;       // uniform buffer
  // Dec 3 2026 (Lamp Shadows, Micro-Shadows, Coloured AO Bounce; constants extras / lights_info): our copy of the
  // game's albedo (Material Colors), the game's light arrays (g_cbLightArray0 / 1, 57344 / 65536 bytes) and cluster
  // buffers (cells, indices) from this frame's S_PASS set, and the extras' counters. Stand-ins when absent.
  static constexpr std::uint32_t kGameAlbedo = 16u;     // sampler2D (R8G8B8A8_SRGB)
  static constexpr std::uint32_t kLights0 = 17u;        // uniform buffer
  static constexpr std::uint32_t kLights1 = 18u;        // uniform buffer
  static constexpr std::uint32_t kClusterCells = 19u;   // storage buffer
  static constexpr std::uint32_t kClusterIndices = 20u; // storage buffer
  static constexpr std::uint32_t kExtraStats = 21u;     // storage buffer (counters, host-visible)
  // Shadows Before Glass (Dec 3 2026; glass_copy.hpp; constants lighting_info.y = 1 when bound): the lit image as it
  // was right before the game's transparency pass. A stand-in when absent.
  static constexpr std::uint32_t kOpaqueColor = 22u;    // sampler2D (R16G16B16A16_SFLOAT)
  static constexpr std::uint32_t kGlassLayer = 23u;     // sampler2D: the game's glass layer (a = show-through)
  static constexpr std::uint32_t kCount = 24u;
};

// SPIR-V is materialized as aligned words instead of casting the generated
// byte-array embed. The returned spans can be assigned directly to
// VkShaderModuleCreateInfo::{codeSize,pCode}.
[[nodiscard]] std::span<const std::uint32_t> GetPrepareColorMotionSpirv() noexcept;
[[nodiscard]] std::span<const std::uint32_t> GetPackColorSpirv() noexcept;
[[nodiscard]] std::span<const std::uint32_t> GetSsgiPrefilterSpirv() noexcept;
[[nodiscard]] std::span<const std::uint32_t> GetSsgiMainSpirv() noexcept;
[[nodiscard]] std::span<const std::uint32_t> GetSsgiDenoiseSpirv() noexcept;
[[nodiscard]] std::span<const std::uint32_t> GetSsgiTemporalSpirv() noexcept;
[[nodiscard]] std::span<const std::uint32_t> GetSsgiCortaoPrepassSpirv() noexcept;
[[nodiscard]] std::span<const std::uint32_t> GetSsgiCortaoMainSpirv() noexcept;
[[nodiscard]] std::span<const std::uint32_t> GetSsgiSvgfSpirv() noexcept;
[[nodiscard]] std::span<const std::uint32_t> GetContactShadowsSpirv() noexcept;
[[nodiscard]] std::span<const std::uint32_t> GetContactApplySpirv() noexcept;
// The shadow flicker filter (Dec 2 pm; all builds since the Dec 2 2026 merge).
[[nodiscard]] std::span<const std::uint32_t> GetContactHistorySpirv() noexcept;
#ifdef DETROIT_RT_POC
[[nodiscard]] std::span<const std::uint32_t> GetRtSunShadowSpirv() noexcept;  // research builds (Dec 2)
[[nodiscard]] std::span<const std::uint32_t> GetRtGiImportSpirv() noexcept;   // research builds (Dec 2)
#endif
// Frame generation: flips Detroit's bottom-up depth and motion vectors (fg_swapchain).
[[nodiscard]] std::span<const std::uint32_t> GetFrameGenerationFlipSpirv() noexcept;
// Frame generation: the HUD-less copy for AMD (scene before the UI, then the UI patch).
[[nodiscard]] std::span<const std::uint32_t> GetFrameGenerationHudLessSnapshotSpirv() noexcept;
[[nodiscard]] std::span<const std::uint32_t> GetFrameGenerationHudLessPatchSpirv() noexcept;

}  // namespace renodx::games::detroitbecomehuman::dlss::adapter_shaders
