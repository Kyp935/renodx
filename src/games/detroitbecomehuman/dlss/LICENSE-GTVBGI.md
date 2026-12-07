# GT-VBGI tracer

GI Method "GT-VBGI" in `shaders/detroit_ssgi_main.comp.vk.glsl` is adapted from the MGSV RenoDX add-on's
GT-VBGI trace (https://github.com/mqhaji/renodx/tree/mgsv/src/games/mgsv/lighting/indirect).
That code adapts Mirko Salm (TinyTexel)'s GT-VBGI reference (https://www.shadertoy.com/view/lfdBWn)
and bjornornorn's GT-VBAO thickness heuristic (https://www.shadertoy.com/view/3clGWB), both used under
their MIT license option. The visibility-bitmask method is described by Therrien, Levesque and Gilet,
"Screen Space Indirect Lighting with Visibility Bitmask" (https://arxiv.org/abs/2301.11376).

MIT License

Copyright (c) 2025 Carlos Lopez Jr.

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
