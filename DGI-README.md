# DGI - Detroit Graphical Improvements: work for the next version (not released yet)

This branch is DGI 1.0.1 (branch `dgi-1.0.1`, the source of the current download on Nexus Mods,
https://www.nexusmods.com/detroitbecomehuman/mods/159) plus changes for the next version that are not in a download
yet. For the released source, use `dgi-1.0.1`.

Changes since 1.0.1:
- Launcher and `patch-detroit-exe.ps1`: the exe patch for resolution presets below 70% now also supports the Steam
  version (Build 12158144), as well as the Epic version.
- Launcher: version 1.0.2; "Make bug report" (one zip with ReShade.log, settings and recent crash dumps); a
  suggested preset from the graphics card's video memory; a note when ray tracing and frame generation may run
  short of video memory; an icon (`dgi.ico`, built in with `/win32icon` in `build.cmd`) and file version details.
- NVIDIA DLSS frame generation (`fg_streamline.cpp`, `fg_swapchain.*`): video memory use in its log lines.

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
