/*
 * SPDX-License-Identifier: MIT
 *
 * Shadows Before Glass (Dec 3 2026; the author picked "Shadows before glass"; review 2026-12-02 Worth 12).
 *
 * The contact pass (contact shadows, Lamp Shadows, RT sun shadows) darkens the lit image right before DLSS / FSR, after
 * the game has drawn glass, holograms, particles, decals, its reflections (SSR + cubemaps) and fog over it, so those
 * were darkened too (a shadow behind a window darkened the window's own reflection). Detroit's frame (Moniem,
 * "Behind the Pretty Frames: Detroit Become Human", contents): clustered forward lighting (all geometry, skin / eyes,
 * emissive, sky, IBL, skin scattering, volumetric scatter), then Transparency (full-resolution translucency with decals,
 * flares, half-resolution translucency, combine), then SSR, SSR composite, refraction, then TAA.
 *
 * This keeps a copy of the lit image as the solid surfaces left it: recorded in our layer right after the game's
 * vkCmdEndRenderPass of the last pass that draws into it before the transparency pass (outside any render pass, in that
 * pass's final layout). The contact pass
 * then darkens only what the solid surfaces put in each pixel: result = F - min(P, F) x darkening (per channel; F the
 * final colour, P the copy). Light the later passes added (F > P) stays; where they dimmed the pixel (F < P: tinted glass,
 * smoke) it is today's F x (1 - darkening), which is exact for absorption. The result is always between today's and the
 * unshadowed colour, so a wrong copy can never make a pixel darker than before.
 *
 * The game's order (traced in game, Dec 3 2026, main menu): after the G-buffer passes come emissive (into the lit image,
 * secondary), the cubemap specular (R32U), the skin scattering (its own RGBA16F, then its composite into the lit image,
 * inline), then the transparency pass: secondary command buffers, the G-buffer depth, and a SEPARATE RGBA16F layer (a
 * copy of it was zero everywhere: see-through things only), then motion vectors, half-resolution passes, and in
 * compute the upscaler's input (a third image: the lit image + that layer + fog + reflections). The lit image is not
 * drawn into again before the upscaler. The transparency pass = the first render pass after this frame's non-skin
 * G-buffer pass recorded in secondary command buffers, with the G-buffer depth and a loaded RGBA16F colour target of
 * the frame's size other than the lit image. The copy follows lit-image pass N, N = how many came before the
 * transparency pass last frame (until known: after each; a later copy replaces an earlier one). With [renodx-preset1]
 * ContactBeforeGlassPass = N (N >= 1): after lit-image pass N, counting the skin G-buffer pass as 1 (tests). A trace of
 * every render pass begun after the G-buffer pass is logged for some frames ("Detroit glass copy: trace").
 *
 * Off by default ([renodx-preset1] ContactShadowsBeforeGlass, read once at start: the hooks are chosen when the device is
 * made). Nothing is hooked or made while it is off. Its hooks share the albedo output's (albedo_probe.cpp), which calls
 * the functions below; it does not need Material Colors.
 */

#pragma once

#include <vulkan/vulkan.h>

#include <cstdint>

namespace renodx::games::detroitbecomehuman::dlss::glass_copy {

// Contact Shadows, GI, Coloured Bounce, RT GI or RT glass (research builds) on at start (the glass layer copy), read
// once (restart to apply).
// The lit-image copy also needs ContactShadowsBeforeGlass.
[[nodiscard]] bool Wanted();
// The next functions were found (OnDeviceCreated) and Wanted().
[[nodiscard]] bool Ready();

// Called by albedo_probe::OnDeviceCreated (our layer; next = ReShade).
void OnDeviceCreated(VkDevice device, PFN_vkGetDeviceProcAddr get_device_proc_addr,
                     const VkPhysicalDeviceMemoryProperties& memory_properties);

// From albedo_probe's hooks (cheap no-ops while not Ready()).
void NoteRenderPass(VkRenderPass pass, const VkRenderPassCreateInfo& info);
void NoteRenderPass2(VkRenderPass pass, const VkRenderPassCreateInfo2& info);
void ForgetRenderPass(VkRenderPass pass);
void NoteFramebuffer(VkFramebuffer framebuffer, const VkFramebufferCreateInfo& info);  // the game's own create info
void ForgetFramebuffer(VkFramebuffer framebuffer);
// vkCreateImage (Dec 5 2026 code review): the copy reads the game's lit image with vkCmdCopyImage, which needs the
// image made with "transfer source" use. While Ready(), the game's 2D RGBA16F colour targets get that use added.
// Returns true when `info` needs it (the caller adds the bit and reports success with NoteCopySourceAdded).
[[nodiscard]] bool WantsCopySource(const VkImageCreateInfo& info);
void NoteCopySourceAdded(const VkImageCreateInfo& info);
void NoteImageView(VkImageView view, const VkImageViewCreateInfo& info);
void ForgetImageView(VkImageView view);
// Before the next layer's vkCmdBeginRenderPass(2): notes the lit-image passes and the transparency pass.
void BeforeBegin(VkCommandBuffer command_buffer, const VkRenderPassBeginInfo* info, bool secondary_contents);
// After the next layer's vkCmdEndRenderPass(2): records the copy when that pass was the one it follows.
void AfterEnd(VkCommandBuffer command_buffer);

// The bridge, right before the adapter's Prepare (the game's TAA point): ends this frame's trace and notes whether the
// upscaler's colour input is the image the copy was taken from.
void NoteUpscaler(VkCommandBuffer command_buffer, std::uint64_t color_image);

struct FrameOpaque {
  VkImage image = VK_NULL_HANDLE;
  VkImageView view = VK_NULL_HANDLE;  // R16G16B16A16_SFLOAT, GENERAL after TakeOpaque
  std::uint32_t width = 0u;
  std::uint32_t height = 0u;
};
// The contact pass: the copy taken this frame (a copy newer than the last one taken here), moved from
// TRANSFER_DST_OPTIMAL to GENERAL for compute reads in `command_buffer`. False: none this frame (no copy since the last
// take, another size, or not Ready()); the pass then works as before.
[[nodiscard]] bool TakeOpaque(VkCommandBuffer command_buffer, std::uint32_t width, std::uint32_t height,
                              FrameOpaque* out);
// The glass layer (Dec 5 2026; the author: "RT GI is rendering through glass"): a copy of the transparency pass's own
// RGBA16F layer, taken at the end of the last pass that draws into it. Its alpha is how much of what is behind shows
// through (1 = no glass). The GI composite and the contact pass scale what they add or take by it. Can be taken by
// both in one frame (the second take records no barrier). False: none this frame, another size, or not Ready().
[[nodiscard]] bool TakeLayer(VkCommandBuffer command_buffer, std::uint32_t width, std::uint32_t height,
                             FrameOpaque* out);
// RT glass (Dec 8 2026) and, since Dec 9, the GI composite and the contact pass: as TakeLayer, but a copy already taken (GENERAL) is returned
// even when the game has begun its next frame's G-buffer pass meanwhile (TakeLayer then refuses a second reader: the
// Eden Club log showed 2 of 3 readers per frame refused). Safe because a taken copy stays GENERAL until the next copy,
// which is recorded into a later frame's command buffer. TakeLayer's own readers (GI, the contact pass) are unchanged.
[[nodiscard]] bool TakeLayerShared(VkCommandBuffer command_buffer, std::uint32_t width, std::uint32_t height,
                                   FrameOpaque* out);

}  // namespace renodx::games::detroitbecomehuman::dlss::glass_copy
