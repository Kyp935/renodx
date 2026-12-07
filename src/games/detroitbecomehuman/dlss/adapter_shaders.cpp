/*
 * SPDX-License-Identifier: MIT
 */

#include "adapter_shaders.hpp"

#include <array>
#include <cstddef>
#include <cstdint>

#include "embed/detroit_contact_apply.h"
#include "embed/detroit_contact_shadows.h"
// The shadow flicker filter: all builds since the Dec 2 2026 merge (release: Contact Shadows' Flicker Filter).
#include "embed/detroit_contact_history.h"
#ifdef DETROIT_RT_POC
#include "embed/detroit_rt_gi_import.h"
#include "embed/detroit_rt_sun_shadow.h"
#endif
#include "embed/detroit_dlss_pack_color.h"
#include "embed/detroit_dlss_prepare_color_motion.h"
#include "embed/detroit_fg_flip.h"
#include "embed/detroit_fg_hudless_patch.h"
#include "embed/detroit_fg_hudless_snapshot.h"
#include "embed/detroit_ssgi_cortao_main.h"
#include "embed/detroit_ssgi_cortao_prepass.h"
#include "embed/detroit_ssgi_denoise.h"
#include "embed/detroit_ssgi_main.h"
#include "embed/detroit_ssgi_prefilter.h"
#include "embed/detroit_ssgi_svgf.h"
#include "embed/detroit_ssgi_temporal.h"

namespace renodx::games::detroitbecomehuman::dlss::adapter_shaders {
namespace {

template <std::size_t Size>
consteval auto ToSpirvWords(const std::uint8_t (&bytes)[Size]) {
  static_assert(Size != 0u);
  static_assert(Size % sizeof(std::uint32_t) == 0u);

  std::array<std::uint32_t, Size / sizeof(std::uint32_t)> words = {};
  for (std::size_t index = 0u; index < words.size(); ++index) {
    const auto byte_index = index * sizeof(std::uint32_t);
    words[index] = static_cast<std::uint32_t>(bytes[byte_index])
                   | (static_cast<std::uint32_t>(bytes[byte_index + 1u]) << 8u)
                   | (static_cast<std::uint32_t>(bytes[byte_index + 2u]) << 16u)
                   | (static_cast<std::uint32_t>(bytes[byte_index + 3u]) << 24u);
  }
  return words;
}

alignas(std::uint32_t) constexpr auto kPrepareColorMotionSpirv =
    ToSpirvWords(__detroit_dlss_prepare_color_motion_base);
alignas(std::uint32_t) constexpr auto kPackColorSpirv =
    ToSpirvWords(__detroit_dlss_pack_color_base);

alignas(std::uint32_t) constexpr auto kSsgiPrefilterSpirv =
    ToSpirvWords(__detroit_ssgi_prefilter_base);
alignas(std::uint32_t) constexpr auto kSsgiMainSpirv =
    ToSpirvWords(__detroit_ssgi_main_base);
alignas(std::uint32_t) constexpr auto kSsgiDenoiseSpirv =
    ToSpirvWords(__detroit_ssgi_denoise_base);
alignas(std::uint32_t) constexpr auto kSsgiCortaoPrepassSpirv =
    ToSpirvWords(__detroit_ssgi_cortao_prepass_base);
alignas(std::uint32_t) constexpr auto kSsgiCortaoMainSpirv =
    ToSpirvWords(__detroit_ssgi_cortao_main_base);

static_assert(kPrepareColorMotionSpirv.front() == UINT32_C(0x07230203));
static_assert(kSsgiPrefilterSpirv.front() == UINT32_C(0x07230203));
static_assert(kSsgiMainSpirv.front() == UINT32_C(0x07230203));
alignas(std::uint32_t) constexpr auto kSsgiTemporalSpirv =
    ToSpirvWords(__detroit_ssgi_temporal_base);
static_assert(kSsgiDenoiseSpirv.front() == UINT32_C(0x07230203));
static_assert(kSsgiTemporalSpirv.front() == UINT32_C(0x07230203));
static_assert(kPackColorSpirv.front() == UINT32_C(0x07230203));
static_assert(kSsgiCortaoPrepassSpirv.front() == UINT32_C(0x07230203));
static_assert(kSsgiCortaoMainSpirv.front() == UINT32_C(0x07230203));
alignas(std::uint32_t) constexpr auto kSsgiSvgfSpirv =
    ToSpirvWords(__detroit_ssgi_svgf_base);
static_assert(kSsgiSvgfSpirv.front() == UINT32_C(0x07230203));

alignas(std::uint32_t) constexpr auto kContactShadowsSpirv =
    ToSpirvWords(__detroit_contact_shadows_base);
alignas(std::uint32_t) constexpr auto kContactApplySpirv =
    ToSpirvWords(__detroit_contact_apply_base);
static_assert(kContactShadowsSpirv.front() == UINT32_C(0x07230203));
static_assert(kContactApplySpirv.front() == UINT32_C(0x07230203));

alignas(std::uint32_t) constexpr auto kFrameGenerationFlipSpirv =
    ToSpirvWords(__detroit_fg_flip_base);
static_assert(kFrameGenerationFlipSpirv.front() == UINT32_C(0x07230203));
alignas(std::uint32_t) constexpr auto kFrameGenerationHudLessSnapshotSpirv =
    ToSpirvWords(__detroit_fg_hudless_snapshot_base);
alignas(std::uint32_t) constexpr auto kFrameGenerationHudLessPatchSpirv =
    ToSpirvWords(__detroit_fg_hudless_patch_base);
static_assert(kFrameGenerationHudLessSnapshotSpirv.front() == UINT32_C(0x07230203));
static_assert(kFrameGenerationHudLessPatchSpirv.front() == UINT32_C(0x07230203));

}  // namespace

std::span<const std::uint32_t> GetPrepareColorMotionSpirv() noexcept {
  return kPrepareColorMotionSpirv;
}

std::span<const std::uint32_t> GetPackColorSpirv() noexcept {
  return kPackColorSpirv;
}

std::span<const std::uint32_t> GetSsgiPrefilterSpirv() noexcept {
  return kSsgiPrefilterSpirv;
}

std::span<const std::uint32_t> GetSsgiMainSpirv() noexcept {
  return kSsgiMainSpirv;
}

std::span<const std::uint32_t> GetSsgiDenoiseSpirv() noexcept {
  return kSsgiDenoiseSpirv;
}

std::span<const std::uint32_t> GetSsgiTemporalSpirv() noexcept {
  return kSsgiTemporalSpirv;
}

std::span<const std::uint32_t> GetSsgiCortaoPrepassSpirv() noexcept {
  return kSsgiCortaoPrepassSpirv;
}

std::span<const std::uint32_t> GetSsgiCortaoMainSpirv() noexcept {
  return kSsgiCortaoMainSpirv;
}

std::span<const std::uint32_t> GetSsgiSvgfSpirv() noexcept {
  return kSsgiSvgfSpirv;
}

std::span<const std::uint32_t> GetContactShadowsSpirv() noexcept {
  return kContactShadowsSpirv;
}

std::span<const std::uint32_t> GetContactApplySpirv() noexcept {
  return kContactApplySpirv;
}

#ifdef DETROIT_RT_POC
alignas(std::uint32_t) constexpr auto kRtSunShadowSpirv = ToSpirvWords(__detroit_rt_sun_shadow_base);
static_assert(kRtSunShadowSpirv.front() == UINT32_C(0x07230203));
std::span<const std::uint32_t> GetRtSunShadowSpirv() noexcept { return kRtSunShadowSpirv; }
alignas(std::uint32_t) constexpr auto kRtGiImportSpirv = ToSpirvWords(__detroit_rt_gi_import_base);
static_assert(kRtGiImportSpirv.front() == UINT32_C(0x07230203));
std::span<const std::uint32_t> GetRtGiImportSpirv() noexcept { return kRtGiImportSpirv; }
#endif
alignas(std::uint32_t) constexpr auto kContactHistorySpirv = ToSpirvWords(__detroit_contact_history_base);
static_assert(kContactHistorySpirv.front() == UINT32_C(0x07230203));
std::span<const std::uint32_t> GetContactHistorySpirv() noexcept { return kContactHistorySpirv; }

std::span<const std::uint32_t> GetFrameGenerationFlipSpirv() noexcept {
  return kFrameGenerationFlipSpirv;
}

std::span<const std::uint32_t> GetFrameGenerationHudLessSnapshotSpirv() noexcept {
  return kFrameGenerationHudLessSnapshotSpirv;
}

std::span<const std::uint32_t> GetFrameGenerationHudLessPatchSpirv() noexcept {
  return kFrameGenerationHudLessPatchSpirv;
}

}  // namespace renodx::games::detroitbecomehuman::dlss::adapter_shaders
