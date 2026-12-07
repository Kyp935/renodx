#version 450

// Detroit frame generation, HUD-less copy (1 of 2) - part of the RenoDX Detroit add-on.
//
// Detroit tone-maps the scene into a shared RGBA16F image, then Scaleform draws the UI
// into that same image, and one final pass encodes it to PQ for the screen. Right before
// the first UI render pass begins, this copies the finished scene (no UI yet) into a
// private image. detroit_fg_hudless_patch.comp.vk.glsl later compares it with the same
// image after the UI to find the UI pixels.
//
// No push constants: the size comes from the output image, so the game's push constant
// state is left alone.
//
// SPDX-License-Identifier: MIT

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(set = 0, binding = 0) uniform sampler2D SceneBeforeUi;  // the game's RGBA16F image
layout(set = 0, binding = 1, rgba16f) uniform writeonly image2D Snapshot;

void main() {
  ivec2 pixel = ivec2(gl_GlobalInvocationID.xy);
  if (any(greaterThanEqual(pixel, imageSize(Snapshot)))) return;
  imageStore(Snapshot, pixel, texelFetch(SceneBeforeUi, pixel, 0));
}
