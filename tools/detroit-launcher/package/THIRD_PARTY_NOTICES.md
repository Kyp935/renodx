# Third-party notices and credits

## decoded-brain (Detroit: Become Human RenoDX mod)

This mod is built on the Detroit: Become Human RenoDX mod from [decoded-brain/game-graphical-mods](https://github.com/decoded-brain/game-graphical-mods), Copyright (c) 2026 decoded-brain, licensed under the MIT License (see [`LICENSE`](LICENSE)).

## RenoDX

This mod is built on [RenoDX](https://github.com/clshortfuse/renodx), created and maintained by Carlos Lopez Jr. (`clshortfuse`) and RenoDX contributors. RenoDX is licensed under the MIT License; the preserved license text is in [`licenses/RenoDX-MIT.txt`](licenses/RenoDX-MIT.txt).

## ReShade

The compiled addons use the [ReShade](https://reshade.me/) Add-on API. ReShade is authored by crosire and contributors. ReShade itself and `dxgi.dll` are not included; users must obtain the Full Add-On build from the official project.

## Detroit: Become Human Vulkan base and ultrawide research

The Detroit Vulkan work is based on RenoDX Vulkan support from [RenoDX PR #564](https://github.com/clshortfuse/renodx/pull/564). Ultrawide signatures and scaling were independently implemented using research published by Rose and documented on [PCGamingWiki](https://community.pcgamingwiki.com/files/file/1721-detroit-become-human-ultrawide-multimonitor-mod/). No trainer or Cheat Engine payload is included.

## HDR and tone mapping (RenoDX shader library)

The HDR output, tone mapping (PsychoV and RenoDRT) and colour grading use the RenoDX shader library, Copyright (c) 2025-2026 Carlos Lopez Jr. and RenoDX contributors, under the MIT License ([`licenses/RenoDX-MIT.txt`](licenses/RenoDX-MIT.txt)).

The RenoDX colour-correction code used by this mod includes the darktable Uniform Color Space (darktable UCS), which is released under the MIT license with additional conditions:

- Copyright 2022 - Aurélien Pierre / darktable project.
- Source: https://eng.aurelienpierre.com/2022/02/color-saturation-control-for-the-21th-century/
- Any reuse of this code shall include the names of the author and of the project, as well as the source URL.
- Any implementation of this colour space must call it "darktable Uniform Color Space" or "darktable UCS" in the end-user interface of the software.

MIT License

Copyright 2022 - Aurélien Pierre / darktable project

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

## Global illumination (GT-VBGI / visibility bitmask)

The second SSGI method is based on a modified GT-VBGI implementation shared by Musa (`mqhaji`) in his RenoDX fork ([`mqhaji/renodx`, branch `mgsv`, `src/games/mgsv/lighting/indirect`](https://github.com/mqhaji/renodx/tree/mgsv/src/games/mgsv/lighting/indirect)). Musa also suggested the GT-VBGI approach. The GT-VBAO ambient occlusion method uses the same visibility-bitmask code, for occlusion only.

The GT-VBGI core in those files is adapted from [Mirko Salm (TinyTexel)'s reference](https://www.shadertoy.com/view/lfdBWn), using its MIT license option. The occluder thickness heuristic is adapted from [bjornornorn's GT-VBAO thickness heuristic](https://www.shadertoy.com/view/3clGWB), also under its MIT license option. The files in that directory use the MIT license below. The visibility-bitmask method is described by Therrien, Levesque, and Gilet in [Screen Space Indirect Lighting with Visibility Bitmask](https://arxiv.org/abs/2301.11376).

The upstream README (and the source headers, which refer to it) publish this MIT text without a named copyright holder, so none is added here.

MIT License

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

## AMD FidelityFX SSSR

The reflections feature uses AMD FidelityFX Stochastic Screen-Space Reflections ([GPUOpen-Effects/FidelityFX-SSSR](https://github.com/GPUOpen-Effects/FidelityFX-SSSR)), licensed under the MIT License:

Copyright (c) 2021 Advanced Micro Devices, Inc. All rights reserved.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.

## AMD FidelityFX Reflection Denoiser

The optional reflection denoiser (Reflections, "Reflection Denoiser: FidelityFX") is a port of the AMD FidelityFX Reflection Denoiser ([GPUOpen-Effects/FidelityFX-Denoiser](https://github.com/GPUOpen-Effects/FidelityFX-Denoiser)) to Vulkan GLSL, licensed under the MIT License:

Copyright (c) 2021 Advanced Micro Devices, Inc. All rights reserved.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.

It includes the history clipping (ClipAABB) from "Temporal Reprojection Anti-Aliasing" by Playdead ([playdeadgames/temporal](https://github.com/playdeadgames/temporal)), licensed under the MIT License:

Copyright (c) [2015] [Playdead]

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## AMD FidelityFX SDK (FSR 3.1 upscaling and frame generation)

AMD FSR 3.1 upscaling and AMD FSR frame generation use AMD's signed FidelityFX SDK runtime DLLs (`amd_fidelityfx_loader_vk.dll`, `amd_fidelityfx_upscaler_vk.dll` and `amd_fidelityfx_framegeneration_vk.dll`, in the `mod` folder), built against the FidelityFX API headers from the same SDK. The DLLs are distributed unmodified and in binary form only, under AMD's FidelityFX SDK licence, which is included as [`LICENSE-FidelityFX.md`](LICENSE-FidelityFX.md). AMD, FidelityFX and FSR are trademarks of Advanced Micro Devices, Inc.

## Intel XeGTAO

The ambient occlusion feature uses Intel XeGTAO ([GameTechDev/XeGTAO](https://github.com/GameTechDev/XeGTAO)), and parts of it are also used in the global illumination passes. XeGTAO is licensed under the MIT License:

MIT License

Copyright (C) 2016-2021, Intel Corporation 

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## CORTAO

The optional CORTAO ambient occlusion and CORTAO global illumination methods use the [CORTAO reference implementation](https://github.com/theagentd/CORTAO) (Circular Occluder Ray-Traced Ambient Occlusion) by Daniel Isheden. The CORTAO shader code and its 16-ray occluder lookup table are included in adapted form, licensed under the MIT License:

MIT License

Copyright (c) 2026 Daniel Isheden

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## Bend Studio screen-space shadows (contact shadows)

The optional Contact Shadows effect is a modified port of Bend Studio's screen-space shadow code ([Inside Bend: Screen Space Shadows](https://www.bendstudio.com/blog/inside-bend-screen-space-shadows), files `bend_sss_cpu.h` and `bend_sss_gpu.h`). It was ported from HLSL to GLSL for Vulkan and adapted to Detroit: Become Human; the changes are listed at the top of `detroit_contact_shadows.comp.vk.glsl` and `contact_dispatch.hpp`.

Copyright 2023 Sony Interactive Entertainment.

Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with the License. You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0 (a copy is included as `licenses/Bend-SSS-Apache-2.0.txt`).

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the specific language governing permissions and limitations under the License.

## Published techniques

Some effects are our own implementations of published techniques; no code from these papers is included:

- SVGF denoising for global illumination: Schied et al., "Spatiotemporal Variance-Guided Filtering" (2017).
- Coloured AO bounce: the multi-bounce approximation from Jimenez et al., "Practical Real-Time Strategies for Accurate Indirect Occlusion" (2016).
- Cubemap contact hardening: the distance-based roughness idea from Lagarde and de Rousiers, "Moving Frostbite to Physically Based Rendering" (2014).
- Visibility-bitmask global illumination: Therrien, Levesque and Gilet, "Screen Space Indirect Lighting with Visibility Bitmask" (2023).

## NVIDIA DLSS / NGX

NVIDIA DLSS and NGX are NVIDIA technologies. No NVIDIA runtime DLL or proprietary SDK header is distributed in this repository or its release archives. Users must use a legally obtained compatible runtime.

## NVIDIA Streamline (DLSS Frame Generation)

The optional NVIDIA DLSS frame generation is built with header files from NVIDIA's [Streamline SDK](https://github.com/NVIDIA-RTX/Streamline) 2.14.16 (`sl.h`, `sl_dlss_g.h`, `sl_reflex.h`, `sl_pcl.h` and the core headers they use), licensed under the MIT License (see [`licenses/Streamline-MIT.txt`](licenses/Streamline-MIT.txt)):

Copyright (c) 2023 NVIDIA CORPORATION. All rights reserved

No Streamline or NGX runtime file is included. Users who choose NVIDIA DLSS frame generation copy NVIDIA's signed `sl.interposer.dll`, `sl.common.dll`, `sl.dlss_g.dll`, `sl.reflex.dll`, `sl.pcl.dll` and `nvngx_dlssg.dll` into the game folder themselves. The mod never changes these files. NVIDIA, DLSS, Reflex and Streamline are trademarks of NVIDIA Corporation.

## Trademarks and game assets

Detroit: Become Human, together with its associated trademarks and game assets, belongs to its respective owners. This mod is unofficial and includes no game assets.
