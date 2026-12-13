# DGI - Detroit Graphical Improvements 1.0.3

This branch is the source of DGI 1.0.3 (branch `dgi-1.0.3`; the download is on Nexus Mods,
https://www.nexusmods.com/detroitbecomehuman/mods/159, and on GitHub, https://github.com/Kyp935/detroit-graphical-improvements/releases).

Changes since 1.0.2 (full list: the mod page's CHANGELOG.md):
- Frame generation: NVIDIA multi frame generation (DLSS Frame Generation Multiplier 2x-6x, `dlss/fg_streamline_parts/mfg.inl`)
  and optional loading of the player's own MFG Unlocker; DLSS upscaling starts NGX on the application's own GPU
  handle, matched by device UUID (`dlss/vulkan_layer_parts/ngx_dlss.inl`).
- Steam Build 12158144: the patches that used fixed Epic addresses (game frame number, Wider Culling, the defrag alias
  fix, the jitter pattern, the resolution-scale check) have Steam addresses too (`dlss/exe_build.hpp`).
- Camera cuts follow the game's own TAA reset; GI faster and lighter; contact shadows on frame-number rules; Early
  Exit for reflections; Cubemap Occlusion steadier.
- Ray tracing (experimental): reflection materials reworked (texture mirror, materials stored before tracing, one
  slot per texture + sampler), full ray cone texture level, Glass Reflections (experimental, Off) reprojected through
  the game's own camera constants (`dlss/glass_spirv.hpp`), Material Shine and Soft Sun Shadows.
- Code layout: the big files are split into included parts (`*_parts/`), test-only tools live in `dlss/test_only/`.
- Launcher: version 1.0.3; every in-game player option has a control; all-or-nothing installs with rollback.

It is decoded-brain's RenoDX fork at commit `94a51004` (https://github.com/decoded-brain/renodx) with the DGI changes
on top. RenoDX is by Carlos Lopez Jr. (clshortfuse) and contributors, MIT licence.

## Where things are
- `src/games/detroitbecomehuman/`: the two ReShade add-ons. `addon.cpp` is the core (HDR) add-on and also the start
  of the effects add-on. `dlss/` holds upscaling (DLSS, FSR), frame generation, GI, AO, reflections and ray tracing.
- `tools/detroit-launcher/`: the launcher (one C# file), the exe patch script, and the text files from the release
  zip (`package/`).

## Build the add-ons
1. Get the source with its submodules (they include NVIDIA's DLSS SDK, Streamline, Detours and ReShade):
   `git clone --recurse-submodules -b dgi-next https://github.com/Kyp935/renodx.git`
2. Tools: Visual Studio 2022 C++ build tools with the Windows SDK, LLVM (clang-cl), CMake, Ninja, the Vulkan SDK.
3. AMD's runtime DLLs are not stored here. The build copies `amd_fidelityfx_loader_vk.dll` and
   `amd_fidelityfx_upscaler_vk.dll` from `src/games/detroitbecomehuman/dlss/ffx/bin/`, so put them there first. They
   are AMD's signed, unmodified files from the AMD FidelityFX SDK 2.4.0 (also in the release zip's `mod` folder). The
   `.sha256` files there give the expected hashes of the two large DLLs.
4. From a "x64 Native Tools" prompt with LLVM on the PATH, in the repository folder:
   ```
   cmake --preset clang-x64 -DDETROIT_RT_POC=OFF -DDETROIT_TEST_TOOLS=OFF
   cmake --build build --config Release --target detroitbecomehuman detroitbecomehuman-effects
   ```
   The add-ons (`renodx-detroitbecomehuman.addon64`, `renodx-detroitbecomehuman-effects.addon64`) are under `build\`.
5. The ray-tracing copy of the effects add-on (the release zip's `mod\rt\`) is the same source built in a separate
   copy of the folder with `-DDETROIT_RT_POC=ON` and only the `detroitbecomehuman-effects` target.

## Build the launcher
Run `tools/detroit-launcher/build.cmd` (it uses the C# compiler that ships with Windows). See
`tools/detroit-launcher/README.md`.
