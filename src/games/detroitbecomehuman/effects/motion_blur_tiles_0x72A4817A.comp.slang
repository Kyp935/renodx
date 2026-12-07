#version 450

#include "../shared.h"
#include "./motion_blur_even.h"
#include "./motion_blur_shutter.h"

// Detroit's motion blur, pass 2: the fastest motion of each 32x32 block (one 16x16
// group of half-resolution texels), in pixels. Decompiled from the game (spirv-cross);
// the DGI changes are DgiEvenMotionScale on the motion vector (see motion_blur_even.h)
// and the Motion Blur Shutter's velocity factor and clamp (see motion_blur_shutter.h;
// one factor for every slot, so the reduction's order is unchanged). With Even Motion
// Blur off and the shutter at Game it is the game's own math, including its reduction,
// which compares each slot's starting length.

layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;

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

layout(set = 0, binding = 0) uniform sampler2D motionVectorsTex;
layout(set = 0, binding = 16, rg16f) uniform writeonly image2D MaxTileTexture;

shared vec2 sharedMem[256];
shared float sharedMemLen[256];

vec2 FetchMotion(ivec2 fullPixel)
{
    return texelFetch(
        motionVectorsTex,
        min(ivec2(uvec2(textureSize(motionVectorsTex, 0)) - uvec2(1u)),
            ivec2(vec2(fullPixel) * _47.g_cbMb._fUpsamplingFactor)),
        0).xy;
}

void main()
{
    ivec2 halfPixel = ivec2(gl_GlobalInvocationID.xy);
    bool inside = halfPixel.x < _47.g_cbMb._viWorkHalfSizes.x
                  && halfPixel.y < _47.g_cbMb._viWorkHalfSizes.y;
    ivec2 fullPixel = halfPixel * _47.g_cbMb._vi2xNeoScale;
    vec2 m00 = FetchMotion(fullPixel);
    vec2 m10 = FetchMotion(fullPixel + ivec2(1, 0));
    vec2 m01 = FetchMotion(fullPixel + ivec2(0, 1));
    vec2 m11 = FetchMotion(fullPixel + ivec2(1));
    vec2 topMax = length(m00) > length(m10) ? m00 : m10;
    vec2 bottomMax = length(m01) > length(m11) ? m01 : m11;
    vec2 motion = length(topMax) > length(bottomMax) ? topMax : bottomMax;
    motion *= DgiEvenMotionScale(
        vec2(fullPixel) + vec2(_47.g_cbMb._vi2xNeoScale) * 0.5,
        vec2(_47.g_cbMb._viWorkSizes));

    sharedMem[gl_LocalInvocationIndex] = inside
        ? DgiClampMotion(
              motion * (_47.g_cbMb._vfFbHalfSizes
                        * DgiMotionBlurVelocityFactor(0.25 * _47.g_cbMb._vfMbParams.y)),
              16.0)
        : vec2(0.0);
    sharedMemLen[gl_LocalInvocationIndex] = inside ? length(motion) : 0.0;
    barrier();
    memoryBarrierShared();
    for (uint stride = 128u; stride > 0u; stride = stride >> 1u)
    {
        if (gl_LocalInvocationIndex < stride)
        {
            uint other = gl_LocalInvocationIndex + stride;
            sharedMem[gl_LocalInvocationIndex] =
                sharedMemLen[gl_LocalInvocationIndex] > sharedMemLen[other]
                    ? sharedMem[gl_LocalInvocationIndex]
                    : sharedMem[other];
        }
        barrier();
        memoryBarrierShared();
    }
    if (gl_LocalInvocationIndex == 0u)
    {
        imageStore(MaxTileTexture, ivec2(gl_WorkGroupID.xy), vec4(sharedMem[0], 0.0, 0.0));
    }
}
