/*
 * SPDX-License-Identifier: MIT
 *
 * Detroit Texture Sharpness (Dec 3 2026; the author: "do all" for the upscaler list): a negative texture LOD bias on the
 * game's material samplers while DLSS / FSR upscale, so textures are sampled for the screen's resolution instead of
 * the lower render resolution.
 *
 * Sources: NVIDIA DLSS Programming Guide 3.5 "Mip-Map Bias": "DlssMipLevelBias = NativeBias + log2(Render
 * XResolution / Display XResolution) - 1.0 + epsilon"; flicker / moire: "adjust the LOD bias to be less aggressive
 * ... but without going above log2(Render XResolution / Display XResolution)". AMD FSR 3.1 upscaler docs "Mipmap
 * biasing": "mipBias = log2(renderResolution/displayResolution) - 1.0" (Ultra Performance -2.58); the SDK 2.4
 * framework's CalculateMipBias is the same plus epsilon. The game's own bias is kept (NativeBias): ours is added.
 *
 * Which samplers: Vulkan adds the sampler's bias to explicit-LOD lookups too (textureLod), so screen-space chains
 * (depth pyramids, bloom, the game's own blurs) must not get it. Taken: anisotropic samplers, and linear-mip samplers
 * that repeat (wrap / mirror) in U or V: the materials' textures. Left: compare (shadow) samplers, clamp-only
 * non-anisotropic samplers, samplers without mips. ReShade's create_sampler event (an add-on event), registered at
 * start only when the option is on (restart to change).
 */

#pragma once

#include <atomic>
#include <cmath>
#include <cstdint>
#include <format>
#include <limits>
#include <string>

#include <include/reshade.hpp>

namespace renodx::games::detroitbecomehuman::dlss::texture_bias {

inline std::atomic<float> g_bias{0.f};
// log2(render scale). The game's own "Texture bias correction" (render settings, photo-mode info "Texture bias
// correction") already gives its main material samplers about this bias (seen Dec 3 2026: anisotropic x16 samplers
// created with -1.58 at the 0.334 scale, others with 0): for those only the rest of the target is added.
inline std::atomic<float> g_scale_bias{0.f};
inline std::atomic<std::uint32_t> g_biased{0u};
inline std::atomic<std::uint32_t> g_left{0u};
inline std::atomic<std::uint32_t> g_logged{0u};
inline constexpr std::uint32_t kCensusLines = 40u;  // the first samplers, one line each (log only)

// The total bias for a render scale (render / screen, 0..1): mode 1 = AMD's / NVIDIA's value (log2(scale) - 1),
// mode 2 = half a step past the game's own correction (log2(scale) - 0.5). Applied only to the samplers the game
// already corrects with log2(scale), so they get -1 or -0.5 more.
[[nodiscard]] inline float BiasFor(float render_scale, int mode) {
  if (!(render_scale > 0.05f) || !(render_scale < 0.95f)) return 0.f;
  const float base = std::log2(render_scale);
  return mode == 1 ? base - 1.f + std::numeric_limits<float>::epsilon() : base - 0.5f;
}

[[nodiscard]] inline bool IsMaterialSampler(const reshade::api::sampler_desc& desc) {
  using reshade::api::filter_mode;
  using reshade::api::texture_address_mode;
  const auto filter = static_cast<std::uint32_t>(desc.filter);
  if ((filter & 0x80u) != 0u) return false;                 // compare (shadow-map) samplers
  if (desc.max_lod <= desc.min_lod) return false;            // a single mip level
  const bool anisotropic =
      desc.filter == filter_mode::anisotropic || desc.filter == filter_mode::min_mag_anisotropic_mip_point;
  const bool linear_mips = (filter & 0x1u) != 0u;
  const auto repeats = [](texture_address_mode mode) {
    return mode == texture_address_mode::wrap || mode == texture_address_mode::mirror
           || mode == texture_address_mode::mirror_once;
  };
  return anisotropic || (linear_mips && (repeats(desc.address_u) || repeats(desc.address_v)));
}

inline bool OnCreateSampler(reshade::api::device* /*device*/, reshade::api::sampler_desc& desc) {
  const bool material = IsMaterialSampler(desc);
  // NVIDIA: NativeBias + log2(render / display) - 1. A sampler the game already corrected for the render scale (its
  // bias at or below log2(scale)) only gets the part beyond that correction (-1 for Recommended, -0.5 for Softer).
  const float target = g_bias.load(std::memory_order_relaxed);
  const float scale_bias = g_scale_bias.load(std::memory_order_relaxed);
  // Dec 3 2026 12:50 (the author, watching the main menu with every material sampler at -2.58: "already seems wrong, you
  // can tell by the metallic textures on chloe"): only the samplers the game itself corrects for the render scale are
  // touched; the ones it leaves at 0 (anisotropic x2 / x4 and linear samplers, likely metal / detail maps) stay as the
  // game made them. With the game's 8 jitter positions, sharper metal sparkles.
  const bool game_corrected = scale_bias < -0.05f && desc.mip_lod_bias <= scale_bias + 0.05f;
  const float bias = game_corrected ? target - scale_bias : 0.f;
  if (g_logged.fetch_add(1u, std::memory_order_relaxed) < kCensusLines) {
    reshade::log::message(
        reshade::log::level::info,
        std::format("Detroit texture sharpness: sampler filter 0x{:X} address {}/{}/{} aniso {:.0f} lod {:.2f}..{:.2f} "
                    "game bias {:.2f}: {}",
                    static_cast<std::uint32_t>(desc.filter), static_cast<std::uint32_t>(desc.address_u),
                    static_cast<std::uint32_t>(desc.address_v), static_cast<std::uint32_t>(desc.address_w),
                    desc.max_anisotropy, desc.min_lod, desc.max_lod, desc.mip_lod_bias,
                    material && bias != 0.f
                        ? std::format("biased to {:.2f}{}", desc.mip_lod_bias + bias,
                                      game_corrected ? " (the game had corrected it for the scale)" : "")
                        : std::string("left"))
            .c_str());
  }
  if (!material || bias == 0.f) {
    g_left.fetch_add(1u, std::memory_order_relaxed);
    return false;
  }
  desc.mip_lod_bias += bias;
  const std::uint32_t biased = g_biased.fetch_add(1u, std::memory_order_relaxed) + 1u;
  if ((biased & (biased - 1u)) == 0u && biased >= 64u) {  // 64, 128, 256 ...: a running count
    reshade::log::message(
        reshade::log::level::info,
        std::format("Detroit texture sharpness: {} samplers biased, {} left as they were", biased,
                    g_left.load(std::memory_order_relaxed))
            .c_str());
  }
  return true;
}

// Registers the event once (from the add-on's start, before the game makes its device). bias 0 = nothing.
inline void Use(float bias, float render_scale, int mode) {
  static std::atomic<bool> registered{false};
  if (bias == 0.f || registered.exchange(true)) return;
  g_bias.store(bias, std::memory_order_relaxed);
  g_scale_bias.store(render_scale > 0.05f && render_scale <= 1.f ? std::log2(render_scale) : 0.f,
                     std::memory_order_relaxed);
  reshade::register_event<reshade::addon_event::create_sampler>(&OnCreateSampler);
  reshade::log::message(
      reshade::log::level::info,
      std::format("Detroit texture sharpness: on ({}): render scale {:.3f}, texture LOD bias {:.2f} added to the "
                  "game's material samplers",
                  mode == 1 ? "Recommended" : "Softer", render_scale, bias)
          .c_str());
}

}  // namespace renodx::games::detroitbecomehuman::dlss::texture_bias
