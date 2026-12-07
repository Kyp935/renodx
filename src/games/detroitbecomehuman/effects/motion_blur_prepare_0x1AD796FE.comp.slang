#version 450

#include "../shared.h"
#include "./motion_blur_even.h"
#include "./motion_blur_shutter.h"

// Detroit's motion blur, pass 1 (half resolution): picks the nearest of each 2x4 block's
// depths, averages the colours at that depth and stores the block's motion in pixels.
// Decompiled from the game (spirv-cross); the DGI changes are DgiEvenMotionScale on
// the motion vector (see motion_blur_even.h) and the Motion Blur Shutter's velocity
// factor and clamp (see motion_blur_shutter.h). With Even Motion Blur off and the
// shutter at Game it is the game's own math.

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

struct POST_PROCESSING_MOTION_BLUR_CONSTANT_BUFFER
{
    vec4 _vfProjSetup;
    ivec2 _viWorkSizes;
    ivec2 _viWorkHalfSizes;
    vec2 _vfFbSizes;
    vec2 _vfFbHalfSizes;
    vec4 _vfMbParams;
    vec2 _vfNeoScale;
    ivec2 _viNeoScale;
    ivec2 _vi2xNeoScale;
    ivec2 _viTileSizes;
    float _fUpsamplingFactor;
    float _fInvUpsamplingFactor;
    float _fPadding0;
    float _fPadding1;
};

layout(set = 0, binding = 52, std140) uniform dyn_CONSTANT_BUFFER_BLOCK_0
{
    POST_PROCESSING_MOTION_BLUR_CONSTANT_BUFFER g_cbMb;
} _47;

layout(set = 0, binding = 3) uniform sampler2D AvgLumMap;
layout(set = 0, binding = 1) uniform sampler2D depthMap;
layout(set = 0, binding = 2) uniform sampler2D colorMap;
layout(set = 0, binding = 0) uniform sampler2D motionVectorsTex;
layout(set = 0, binding = 18, r11f_g11f_b10f) uniform writeonly image2D OutputColorTex0;
layout(set = 0, binding = 19, r11f_g11f_b10f) uniform writeonly image2D OutputColorTex1;
layout(set = 0, binding = 17, rg16f) uniform writeonly image2D OutputVelHalfTex;
layout(set = 0, binding = 16, rg16f) uniform writeonly image2D OutputDepthVelTex;

void main()
{
    ivec2 halfPixel = ivec2(gl_GlobalInvocationID.xy);
    ivec2 fullPixel = halfPixel * _47.g_cbMb._vi2xNeoScale;
    if (!(halfPixel.x < _47.g_cbMb._viWorkHalfSizes.x
          && halfPixel.y < _47.g_cbMb._viWorkHalfSizes.y))
    {
        return;
    }

    vec2 fullPixelF = vec2(fullPixel);
    vec4 depthTop = textureGather(
        depthMap, (fullPixelF + vec2(0.5)) / _47.g_cbMb._vfFbSizes);
    vec4 depthBottom = textureGather(
        depthMap, (fullPixelF + vec2(0.5, 2.5)) / _47.g_cbMb._vfFbSizes);
    float d00 = depthTop.x;
    float d01 = depthTop.y;
    float d02 = depthTop.z;
    float d03 = depthTop.w;
    float d10 = depthBottom.x;
    float d11 = depthBottom.y;
    float d12 = depthBottom.z;
    float d13 = depthBottom.w;
    float nearest = min(
        min(min(min(d10, d11), d12), d13),
        min(min(min(min(d00, d01), d02), d03), d03));
    float w03 = step(d03 - nearest, 0.001000000047497451305389404296875);
    float w00 = step(d00 - nearest, 0.001000000047497451305389404296875);
    float w02 = step(d02 - nearest, 0.001000000047497451305389404296875);
    float w01 = step(d01 - nearest, 0.001000000047497451305389404296875);
    float w13 = step(d13 - nearest, 0.001000000047497451305389404296875);
    float w10 = step(d10 - nearest, 0.001000000047497451305389404296875);
    float w12 = step(d12 - nearest, 0.001000000047497451305389404296875);
    float w11 = step(d11 - nearest, 0.001000000047497451305389404296875);
    vec3 color = (((((((((texelFetch(colorMap, fullPixel, 0).xyz * w03)
                         + (texelFetch(colorMap, fullPixel + ivec2(0, 1), 0).xyz * w00))
                        + (texelFetch(colorMap, fullPixel + ivec2(1, 0), 0).xyz * w02))
                       + (texelFetch(colorMap, fullPixel + ivec2(1), 0).xyz * w01))
                      + (texelFetch(colorMap, fullPixel + ivec2(0, 2), 0).xyz * w13))
                     + (texelFetch(colorMap, fullPixel + ivec2(0, 3), 0).xyz * w10))
                    + (texelFetch(colorMap, fullPixel + ivec2(1, 2), 0).xyz * w12))
                   + (texelFetch(colorMap, fullPixel + ivec2(1, 3), 0).xyz * w11))
                  / vec3(((((((w03 + w00) + w02) + w01) + w13) + w10) + w12) + w11))
                 * max(_47.g_cbMb._vfMbParams.w, texelFetch(AvgLumMap, ivec2(0), 0).y);

    // The motion vector of the last block texel at the nearest depth (the game's order).
    ivec2 nearestOffset = ivec2(0);
    if (w00 > 0.0) nearestOffset = ivec2(0, 1);
    if (w02 > 0.0) nearestOffset = ivec2(1, 0);
    if (w01 > 0.0) nearestOffset = ivec2(1);
    if (w13 > 0.0) nearestOffset = ivec2(0, 2);
    if (w10 > 0.0) nearestOffset = ivec2(0, 3);
    if (w12 > 0.0) nearestOffset = ivec2(1, 2);
    if (w11 > 0.0) nearestOffset = ivec2(1, 3);
    ivec2 motionPixel = min(
        ivec2(uvec2(textureSize(motionVectorsTex, 0)) - uvec2(1u)),
        ivec2(vec2(fullPixel + nearestOffset) * _47.g_cbMb._fUpsamplingFactor));
    vec2 evenScale = DgiEvenMotionScale(
        fullPixelF + vec2(_47.g_cbMb._vi2xNeoScale) * 0.5,
        vec2(_47.g_cbMb._viWorkSizes));
    vec2 velocity = DgiClampMotion(
        texelFetch(motionVectorsTex, motionPixel, 0).xy
            * (_47.g_cbMb._vfFbHalfSizes
               * DgiMotionBlurVelocityFactor(0.25 * _47.g_cbMb._vfMbParams.y))
            * evenScale,
        16.0);

    vec4 colorOut = vec4(color, 0.0);
    imageStore(OutputColorTex0, halfPixel, colorOut);
    imageStore(OutputColorTex1, halfPixel, colorOut);
    imageStore(OutputVelHalfTex, halfPixel, vec4(velocity, 0.0, 0.0));
    imageStore(OutputDepthVelTex, halfPixel,
               vec4(clamp(length(velocity), 0.5, 16.0), -nearest, 0.0, 0.0));
}
