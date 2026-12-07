/*
 * SPDX-License-Identifier: MIT
 *
 * Albedo probe (RT research, Dec 2 2026; RT-NEXT-AGENT-PROMPT-11 section 3d, step 1 of "option 1": make the
 * game's material shaders also write their albedo). Log only: draws nothing and changes nothing.
 * Built only with DETROIT_RT_POC; active only with [renodx-preset1] RtPocAlbedoProbe=1 at startup.
 *
 * It records, through the Vulkan layer (game -> our layer -> ReShade):
 *  - every render pass with a subpass of 4+ colour targets: attachments (format, load / store, layouts),
 *    subpasses, dependencies. "G-buffer" = a subpass whose 5 or 6 colour targets have R32_UINT at
 *    location 1 (the game's packed normal);
 *  - framebuffers made for those passes; pipelines made for them (count per subpass, blend targets,
 *    cache, flags, extension structures) and, for each pixel shader, the albedo finder's verdict
 *    (albedo_spirv.hpp, the same rule as the offline test);
 *  - per frame: begins of those passes, subpass steps, inline / secondary contents, draws and pipeline
 *    binds inside them, and which images they write (ReShade's begin_render_pass, first begins only).
 * Log lines start with "Detroit albedo probe:"; a summary every 10 s.
 * All builds since the Dec 2 2026 merge: the albedo output is the release GI's Material Colors (SSGIGameAlbedo,
 * Off by default, restart to apply). Release builds call OnDeviceCreated / FindDeviceFunction / Use from the Vulkan
 * layer and the add-on directly; research builds through rt_poc.
 */

#pragma once

#include <vulkan/vulkan.h>

#include <cstdint>

namespace renodx::games::detroitbecomehuman::dlss::albedo_probe {

// [renodx-preset1] RtPocAlbedoProbe, read once (default 0 = off).
[[nodiscard]] bool Enabled();

// ---- Albedo output (step 2 of option 1, Dec 2) ------------------------------------------------
// [renodx-preset1] RtPocAlbedo=1 (read once, default 0): the game's G-buffer render passes get one more
// colour target, our R8G8B8A8_SRGB image (one per framebuffer size), and the material pixel shaders write
// their albedo into it (albedo_spirv.hpp PatchModule): rgb = albedo (linear through the sRGB view),
// a = 1 albedo, 0.5 no diffuse (metals, unlit), 0 unknown (cleared; unpatched shaders and the sky).
// Skin / SSS shaders copy the albedo they already write. Nothing is hooked with both keys at 0.
[[nodiscard]] bool OutputEnabled();
// Whether the GI composite uses it: RtPocAlbedoUse (default 1), or the live value (F2 comparison set).
[[nodiscard]] bool UseGameAlbedo();
void SetUseGameAlbedoLive(int value);  // 0 / 1; -1 = back to RtPocAlbedoUse
struct FrameAlbedo {
  VkImage image = VK_NULL_HANDLE;
  VkImageView view = VK_NULL_HANDLE;
  // The lighting split (Dec 2 2026 evening), same size and layouts as the albedo image: R16G16B16A16_SFLOAT,
  // rgb = the game's indirect light (probe GI x albedo, after AO), a = its direct light's luminance (after AO), both
  // in Location 0's units (the lit colour = indirect + direct); -1 = unknown (skin, metals, unmatched shaders).
  VkImage lighting_image = VK_NULL_HANDLE;
  VkImageView lighting_view = VK_NULL_HANDLE;
  // The material info (Dec 2 2026 evening, item 5), same size and layouts: R8G8B8A8_UNORM (R8G8 until Dec 3), r = the
  // game's flags byte / 255 (bits 0-3 TAA value, 5 display flag, 6 skin, 7 opaque), g = its scene zone / 255; b / a
  // (Dec 3) = the AO factors the game applied to its indirect / direct light where the split is known; written by the
  // non-skin pass only (0 = unknown; skin pixels keep what was behind them: tell them by albedo a = 1 with the split
  // unknown).
  VkImage info_image = VK_NULL_HANDLE;
  VkImageView info_view = VK_NULL_HANDLE;
  std::uint32_t width = 0u;
  std::uint32_t height = 0u;
  std::uint64_t serial = 0u;  // counts begins of the non-skin G-buffer pass: a new value = written again
};
// The image the last non-skin G-buffer pass wrote (after both passes it is in COLOR_ATTACHMENT_OPTIMAL;
// the next frame's non-skin pass starts it from UNDEFINED, so a reader may leave it in its own layout).
[[nodiscard]] bool LatestAlbedo(FrameAlbedo* out);
void NoteAlbedoRead();  // the GI composite read it (log counter)

// Called by rt_poc::OnDeviceCreated (before anything else there): keeps the next functions.
void OnDeviceCreated(VkInstance instance, VkPhysicalDevice physical_device,
                     PFN_vkGetInstanceProcAddr get_instance_proc_addr, VkDevice device,
                     PFN_vkGetDeviceProcAddr get_device_proc_addr);
// Called by rt_poc::FindDeviceFunction first: the probe's hooks, or nullptr.
[[nodiscard]] PFN_vkVoidFunction FindDeviceFunction(const char* name);
// Called by rt_poc::Use first: ReShade events (begin_render_pass, bind_pipeline, draws, present).
void Use();

}  // namespace renodx::games::detroitbecomehuman::dlss::albedo_probe
