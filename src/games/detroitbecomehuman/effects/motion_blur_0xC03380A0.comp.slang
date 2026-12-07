#version 450

#include "../shared.h"
#include "./motion_blur_even.h"
#include "./motion_blur_shutter.h"

// Detroit's motion blur, final pass (full resolution). ResolveMotionBlurVanilla is the game's own pass (spirv-cross);
// its DGI changes are Even Motion Blur (motion_blur_even.h) and the Motion Blur Shutter's velocity factor and clamp
// (motion_blur_shutter.h). Motion Blur Quality "Improved" runs ResolveMotionBlurImproved instead (below). With Even
// Motion Blur off and both Motion Blur settings at Game it is the game's own math.

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

const ivec2 kBilinearOffsets[4] = ivec2[](
    ivec2(0),
    ivec2(1, 0),
    ivec2(0, 1),
    ivec2(1));

const ivec2 kCoverageSearchDirections[8] = ivec2[](
    ivec2(1, 0),
    ivec2(-1, 0),
    ivec2(0, 1),
    ivec2(0, -1),
    ivec2(1, 1),
    ivec2(-1, 1),
    ivec2(1, -1),
    ivec2(-1, -1));

const int kBalancedDirectionalSamples = 7;
const int kHighDirectionalSamples = 9;
const int kBalancedCoverageFeatherSteps = 3;
const int kHighCoverageFeatherSteps = 4;
const float kBalancedCameraVelocityScale = 0.24;
const float kHighCameraVelocityScale = 0.32;
const float kBalancedMaximumReach = 8.0;
const float kHighMaximumReach = 12.0;
const float kMinimumLocalVelocityRatio = 0.45;
const float kMaximumMotionMaskBlend = 0.65;
const float kMaximumCoverageFade = 0.75;
const float kMinimumParallelEdgeFade = 0.15;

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
} _116;

layout(set = 0, binding = 0) uniform sampler2D colorMap;
layout(set = 0, binding = 1) uniform sampler2D blurMap;
layout(set = 0, binding = 2) uniform sampler2D velMaxTileMap;
layout(set = 0, binding = 3) uniform sampler2D alphaMap;
layout(set = 0, binding = 4) uniform sampler2D AvgLumMap;
layout(set = 0, binding = 5) uniform sampler2D velMap;
layout(set = 0, binding = 6) uniform sampler2D depthMap;
layout(set = 0, binding = 16, rgba16f) uniform writeonly image2D OutputTex;

vec4 ResolveBlurMap(ivec2 pixel)
{
    ivec2 previousPixel = pixel - ivec2(1);
    ivec2 basePixel = ivec2(
        vec2(previousPixel) / vec2(_116.g_cbMb._vi2xNeoScale));
    vec4 colors[4];
    for (int i = 0; i < 4; ++i)
    {
        colors[i] = texelFetch(
            blurMap,
            clamp(
                basePixel + kBilinearOffsets[i],
                ivec2(0),
                _116.g_cbMb._viWorkHalfSizes - ivec2(1)),
            0);
    }
    ivec2 remainder = previousPixel % _116.g_cbMb._vi2xNeoScale;
    vec4 horizontalWeight = vec4((0.5 + float(remainder.x)) * 0.5);
    return mix(
        mix(colors[0], colors[1], horizontalWeight),
        mix(colors[2], colors[3], horizontalWeight),
        vec4((0.5 + float(remainder.y))
            / (2.0 * _116.g_cbMb._vfNeoScale.y)));
}

struct NativeMotionBlurResult
{
    vec3 color;
    vec3 resolvedBlur;
    float tileVelocity;
};

NativeMotionBlurResult ResolveMotionBlurVanilla(ivec2 pixel)
{
    float exposure = max(
        _116.g_cbMb._vfMbParams.w,
        texelFetch(AvgLumMap, ivec2(0), 0).y);
    vec2 pixelF = vec2(pixel);
    ivec2 tilePixel = ivec2(
        (pixelF * _116.g_cbMb._vfMbParams.xx)
            / _116.g_cbMb._vfNeoScale);
    ivec2 maximumTilePixel = _116.g_cbMb._viTileSizes - ivec2(1);
    vec3 sharpColor = texelFetch(colorMap, pixel, 0).xyz * exposure;
    float tileVelocity = length(texelFetch(
        velMaxTileMap,
        clamp(tilePixel, ivec2(0), maximumTilePixel),
        0).xy);
    if (tileVelocity <= 2.0)
    {
        return NativeMotionBlurResult(sharpColor, sharpColor, tileVelocity);
    }

    float randomValue = fract(sin(dot(
        pixelF / _116.g_cbMb._vfFbSizes,
        vec2(12.98980045318603515625, 78.233001708984375)))
        * 43758.546875);
    int randomTile = (2 * int(4.0 * randomValue)) + 1;
    vec2 maximumVelocity = texelFetch(
        velMaxTileMap,
        clamp(
            tilePixel
                + (ivec2(randomTile / 3, randomTile % 3) - ivec2(1)),
            ivec2(0),
            maximumTilePixel),
        0).xy;
    vec4 resolvedBlur = ResolveBlurMap(pixel);
    vec3 outputColor = resolvedBlur.xyz;
    ivec2 halfPixel = ivec2(
        vec2(pixel - ivec2(1))
            / vec2(_116.g_cbMb._vi2xNeoScale));
    if (texelFetch(alphaMap, halfPixel, 0).x > 0.100000001490116119384765625)
    {
        // DGI Even Motion Blur and Motion Blur Shutter: the tile maps already carry them
        // (passes 1 and 2).
        vec2 velocityScale = _116.g_cbMb._vfFbHalfSizes
            * DgiMotionBlurVelocityFactor(0.25 * _116.g_cbMb._vfMbParams.y)
            * DgiEvenMotionScale(
                vec2(pixel) + vec2(0.5), vec2(_116.g_cbMb._viWorkSizes));
        vec2 localVelocity = DgiClampMotion(
            texelFetch(velMap, pixel, 0).xy * velocityScale,
            32.0);
        vec2 pixelCenter = vec2(pixel) + vec2(0.5);
        float centerDepth = -texelFetch(
            depthMap, ivec2(pixelCenter), 0).x;
        float centerVelocityLength = clamp(
            length(localVelocity), 0.5, 32.0);
        float sampleJitter = _116.g_cbMb._vfMbParams.z
            * (randomValue - 0.5);
        vec3 colorSum = sharpColor;
        float weightSum = 1.0;
        for (int i = 0; i < 8; ++i)
        {
            float sampleScale = mix(
                -1.0,
                1.0,
                (float(i) + sampleJitter)
                    * 0.14285700023174285888671875);
            float sampleDistance = abs(sampleScale * tileVelocity);
            ivec2 samplePixel = clamp(
                ivec2(pixelCenter
                    + mix(
                        maximumVelocity,
                        localVelocity,
                        bvec2((i % 2) == 0))
                        * sampleScale),
                ivec2(0),
                _116.g_cbMb._viWorkSizes - ivec2(1));
            float sampleDepth = -texelFetch(depthMap, samplePixel, 0).x;
            float sampleVelocityLength = clamp(
                length(texelFetch(velMap, samplePixel, 0).xy
                    * velocityScale),
                0.5,
                32.0);
            float sampleWeight =
                (clamp(
                    (centerDepth - sampleDepth)
                        * 999.99993896484375,
                    0.0,
                    1.0)
                    * clamp(
                        1.0 - sampleDistance / sampleVelocityLength,
                        0.0,
                        1.0))
                + (clamp(
                    (sampleDepth - centerDepth)
                        * 999.99993896484375,
                    0.0,
                    1.0)
                    * clamp(
                        1.0 - sampleDistance / centerVelocityLength,
                        0.0,
                        1.0))
                + ((2.0 * (1.0 - clamp(
                    (sampleDistance
                        - 0.89999997615814208984375
                            * sampleVelocityLength)
                        / (0.100000001490116119384765625
                            * sampleVelocityLength),
                    0.0,
                    1.0)))
                    * (1.0 - clamp(
                        (sampleDistance
                            - 0.89999997615814208984375
                                * centerVelocityLength)
                            / (0.100000001490116119384765625
                                * centerVelocityLength),
                        0.0,
                        1.0)));
            colorSum += texelFetch(colorMap, samplePixel, 0).xyz
                * exposure * sampleWeight;
            weightSum += sampleWeight;
        }
        float useMotionSamples = floor(
            1.89999997615814208984375
                - clamp(
                    weightSum * 0.14285700023174285888671875,
                    0.0,
                    1.0));
        outputColor = mix(
            resolvedBlur.xyz,
            colorSum / vec3(weightSum),
            vec3(useMotionSamples));
    }
    return NativeMotionBlurResult(
        outputColor, resolvedBlur.xyz, tileVelocity);
}

bool UseExperimentalMotionFeather(out bool highQuality)
{
    highQuality = true;
    return CUSTOM_EXPERIMENTAL_MOTION_BLUR;
}

float ResolveStableMotionMask(ivec2 halfPixel)
{
    // alphaMap is half resolution and contains small coverage discontinuities
    // inside animated characters. A separable 1-2-1 kernel prevents one mask
    // texel from being interpreted as an exterior silhouette.
    float coverageSum = 0.0;
    for (int y = -1; y <= 1; ++y)
    {
        float yWeight = y == 0 ? 2.0 : 1.0;
        for (int x = -1; x <= 1; ++x)
        {
            float xWeight = x == 0 ? 2.0 : 1.0;
            ivec2 samplePixel = clamp(
                halfPixel + ivec2(x, y),
                ivec2(0),
                _116.g_cbMb._viWorkHalfSizes - ivec2(1));
            coverageSum += smoothstep(
                0.05,
                0.2,
                texelFetch(alphaMap, samplePixel, 0).x)
                * xWeight * yWeight;
        }
    }
    return coverageSum * 0.0625;
}

struct MotionEdgeGatherResult
{
    vec3 color;
    float depthOppositeSupport;
};

MotionEdgeGatherResult ResolveMotionEdgeGather(
    ivec2 pixel,
    vec2 gatherVector,
    int sampleCount,
    bool centerIsForeground,
    float centerDepth,
    float exposure)
{
    vec2 pixelCenter = vec2(pixel) + vec2(0.5);
    vec3 colorSum = vec3(0.0);
    float weightSum = 0.0;
    float depthOppositeWeightSum = 0.0;
    for (int sampleIndex = 0;
         sampleIndex < kHighDirectionalSamples;
         ++sampleIndex)
    {
        if (sampleIndex >= sampleCount)
        {
            break;
        }
        float sampleScale = mix(
            -1.0,
            1.0,
            float(sampleIndex) / float(sampleCount - 1));
        float gaussianWeight = exp(
            -2.5 * sampleScale * sampleScale);
        ivec2 samplePixel = clamp(
            ivec2(pixelCenter + gatherVector * sampleScale),
            ivec2(0),
            _116.g_cbMb._viWorkSizes - ivec2(1));
        ivec2 sampleHalfPixel = clamp(
            ivec2(vec2(samplePixel - ivec2(1))
                / vec2(_116.g_cbMb._vi2xNeoScale)),
            ivec2(0),
            _116.g_cbMb._viWorkHalfSizes - ivec2(1));
        float sampleMaskCoverage = ResolveStableMotionMask(sampleHalfPixel);
        float sampleDepth = -texelFetch(depthMap, samplePixel, 0).x;
        float depthDiscontinuity = smoothstep(
            0.00025,
            0.002,
            abs(sampleDepth - centerDepth));
        float oppositeSideCoverage = centerIsForeground
            ? 1.0 - sampleMaskCoverage
            : sampleMaskCoverage;
        vec3 sharpSample = texelFetch(
            colorMap, samplePixel, 0).xyz * exposure;
        vec3 blurredBackground = ResolveBlurMap(samplePixel).xyz;
        colorSum += mix(
            blurredBackground,
            sharpSample,
            vec3(sampleMaskCoverage)) * gaussianWeight;
        weightSum += gaussianWeight;
        depthOppositeWeightSum += oppositeSideCoverage
            * depthDiscontinuity * gaussianWeight;
    }
    return MotionEdgeGatherResult(
        colorSum / vec3(max(weightSum, 0.0001)),
        clamp(depthOppositeWeightSum / max(weightSum, 0.0001), 0.0, 1.0));
}

struct InwardSilhouetteFadeResult
{
    vec3 exteriorColor;
    float amount;
};

InwardSilhouetteFadeResult ResolveInwardSilhouetteFade(
    ivec2 pixel,
    float centerDepth,
    vec2 motionVector,
    bool highQuality)
{
    int directionCount = highQuality ? 8 : 4;
    int maximumSearchSteps = highQuality
        ? kHighCoverageFeatherSteps
        : kBalancedCoverageFeatherSteps;
    float nearestExteriorDistance = float(maximumSearchSteps) + 1.0;
    vec2 nearestExteriorDirection = vec2(0.0);
    ivec2 nearestExteriorPixel = pixel;
    for (int directionIndex = 0;
         directionIndex < directionCount;
         ++directionIndex)
    {
        for (int step = 1; step <= kHighCoverageFeatherSteps; ++step)
        {
            if (step > maximumSearchSteps)
            {
                break;
            }
            ivec2 samplePixel = clamp(
                pixel + kCoverageSearchDirections[directionIndex] * step,
                ivec2(0),
                _116.g_cbMb._viWorkSizes - ivec2(1));
            float sampleDepth = -texelFetch(depthMap, samplePixel, 0).x;
            float depthEdgeEvidence = smoothstep(
                0.00025, 0.002, abs(sampleDepth - centerDepth));
            if (depthEdgeEvidence <= 0.5)
            {
                continue;
            }

            ivec2 sampleHalfPixel = clamp(
                ivec2(vec2(samplePixel - ivec2(1))
                    / vec2(_116.g_cbMb._vi2xNeoScale)),
                ivec2(0),
                _116.g_cbMb._viWorkHalfSizes - ivec2(1));
            float exteriorCoverage = 1.0 - smoothstep(
                0.2, 0.55, ResolveStableMotionMask(sampleHalfPixel));
            float exteriorEvidence = depthEdgeEvidence * exteriorCoverage;
            if (exteriorEvidence <= 0.5)
            {
                continue;
            }

            float directionScale = directionIndex >= 4
                ? 1.41421356237
                : 1.0;
            float candidateDistance =
                (float(step) - 0.5 * exteriorEvidence)
                * directionScale;
            if (candidateDistance < nearestExteriorDistance)
            {
                nearestExteriorDistance = candidateDistance;
                nearestExteriorDirection = vec2(
                    kCoverageSearchDirections[directionIndex]);
                nearestExteriorPixel = samplePixel;
            }
            break;
        }
    }
    if (nearestExteriorDistance > float(maximumSearchSteps))
    {
        return InwardSilhouetteFadeResult(vec3(0.0), 0.0);
    }

    float distanceFade = 1.0 - smoothstep(
        0.5,
        float(maximumSearchSteps) + 0.5,
        nearestExteriorDistance);
    float motionAlignment = abs(dot(
        normalize(motionVector),
        normalize(nearestExteriorDirection)));
    float orientationFade = mix(
        kMinimumParallelEdgeFade,
        1.0,
        smoothstep(0.15, 0.85, motionAlignment));
    ivec2 exteriorColorPixel = clamp(
        nearestExteriorPixel + ivec2(nearestExteriorDirection) * 2,
        ivec2(0),
        _116.g_cbMb._viWorkSizes - ivec2(1));
    return InwardSilhouetteFadeResult(
        ResolveBlurMap(exteriorColorPixel).xyz,
        distanceFade * orientationFade);
}

vec3 ResolveMotionMaskFeather(
    ivec2 pixel,
    NativeMotionBlurResult nativeResult,
    bool highQuality)
{
    ivec2 halfPixel = clamp(
        ivec2(vec2(pixel - ivec2(1))
            / vec2(_116.g_cbMb._vi2xNeoScale)),
        ivec2(0),
        _116.g_cbMb._viWorkHalfSizes - ivec2(1));
    float centerMaskCoverage = ResolveStableMotionMask(halfPixel);
    bool centerIsForeground = centerMaskCoverage >= 0.5;

    // The protected character can have almost no local velocity during a fast
    // camera pan. Borrow a bounded amount of the deterministic center-tile
    // velocity, without the native random neighboring-tile selection.
    vec2 pixelF = vec2(pixel);
    ivec2 tilePixel = clamp(
        ivec2((pixelF * _116.g_cbMb._vfMbParams.xx)
            / _116.g_cbMb._vfNeoScale),
        ivec2(0),
        _116.g_cbMb._viTileSizes - ivec2(1));
    vec2 tileVelocityVector = texelFetch(
        velMaxTileMap, tilePixel, 0).xy;
    vec2 velocityScale = _116.g_cbMb._vfFbHalfSizes
        * DgiMotionBlurVelocityFactor(0.25 * _116.g_cbMb._vfMbParams.y)
        * DgiEvenMotionScale(
            vec2(pixel) + vec2(0.5), vec2(_116.g_cbMb._viWorkSizes));
    vec2 localVelocity = DgiClampMotion(
        texelFetch(velMap, pixel, 0).xy * velocityScale,
        32.0);
    float localVelocityLength = length(localVelocity);
    float cameraVelocityScale = highQuality
        ? kHighCameraVelocityScale
        : kBalancedCameraVelocityScale;
    vec2 assistedVelocity = localVelocityLength
            < nativeResult.tileVelocity * kMinimumLocalVelocityRatio
        ? tileVelocityVector * cameraVelocityScale
        : localVelocity;
    float assistedVelocityLength = length(assistedVelocity);
    float maximumReach = highQuality
        ? kHighMaximumReach
        : kBalancedMaximumReach;
    assistedVelocity *= min(
        1.0,
        maximumReach / max(assistedVelocityLength, 0.0001));
    if (length(assistedVelocity) < 0.5)
    {
        return nativeResult.color;
    }

    // Convolve both sides of the character boundary only along camera motion.
    // A screen-space pass across the depth normal creates a distinct bright or
    // dark outline against high-contrast backgrounds, so the depth edge is
    // used only as continuous support for the directional blend.
    float exposure = max(
        _116.g_cbMb._vfMbParams.w,
        texelFetch(AvgLumMap, ivec2(0), 0).y);
    float centerDepth = -texelFetch(depthMap, pixel, 0).x;
    MotionEdgeGatherResult directionalGather = ResolveMotionEdgeGather(
        pixel,
        assistedVelocity,
        highQuality
            ? kHighDirectionalSamples
            : kBalancedDirectionalSamples,
        centerIsForeground,
        centerDepth,
        exposure);
    float motionStrength = smoothstep(
        2.0, 16.0, nativeResult.tileVelocity);
    float transitionControl = motionStrength;
    vec3 outputColor = mix(
        nativeResult.color,
        directionalGather.color,
        vec3(transitionControl
            * kMaximumMotionMaskBlend
            * smoothstep(
                0.01, 0.45, directionalGather.depthOppositeSupport)));
    if (centerIsForeground)
    {
        InwardSilhouetteFadeResult inwardSilhouetteFade =
            ResolveInwardSilhouetteFade(
            pixel,
            centerDepth,
            assistedVelocity,
            highQuality);
        outputColor = mix(
            outputColor,
            inwardSilhouetteFade.exteriorColor,
            vec3(transitionControl
                * kMaximumCoverageFade
                * inwardSilhouetteFade.amount));
    }
    return outputColor;
}

// ---------------------------------------------------------------------------------------------------------------------
// DGI Motion Blur Quality "Improved" (Dec 3 2026): a reconstruction filter at full resolution, after
//   [MHBO12] M. McGuire, P. Hennessy, M. Bukowski, B. Osman, "A Reconstruction Filter for Plausible Motion Blur",
//            I3D 2012: tile maximum and neighbour maximum velocity, a gather along the neighbourhood's fastest motion,
//            each sample sorted by depth into "a nearer moving thing blurs over the pixel" and "the pixel's own blur
//            shows what is behind it". (The game's own passes are this filter at half resolution with 8 samples.)
//   [GMN14]  J.-P. Guertin, M. McGuire, D. Nowrouzezahrai, "A Fast and Stable Feature-Aware Motion Blur Filter",
//            HPG 2014: samples split between the fastest nearby motion and the pixel's own direction (across the
//            fastest one when the pixel barely moves, eq. 1, gamma 1.5); weights that count only motion along the
//            sampling line (4.1); a depth compare relative to distance, so it works at any scale; the centre sample
//            treated like any other (4.3); the neighbour-maximum lookup jittered near tile borders (4.2).
//   [Jim14]  J. Jimenez, "Next Generation Post Processing in Call of Duty: Advanced Warfare", SIGGRAPH 2014 Advances
//            in Real-Time Rendering: a two-sided depth compare (0.5 at equal depth) times a spread compare (does the
//            streak reach this far, 1 px soft edge); mirrored sample pairs with the mirror filter (a nearer, faster
//            sample's weight is copied to the sample on the other side, so a moving silhouette blurs inward and
//            outward evenly instead of the background smearing over it or a sharp halo staying around it);
//            normalisation by the number of samples with the unclaimed weight filled in; interleaved gradient noise.
// Where: only tiles the game itself blurs (tile velocity > 2, its own test), every pixel of them at full resolution.
// The game blurs at half resolution and re-gathers 8 full-resolution samples only where its alpha mask flags trouble,
// and those 8 samples use half-resolution units unscaled, so near edges its streaks are half as long as elsewhere.
// Noise: motion blur runs after the upscaler (it reads the TAA pass's AA depth and HalfResContours outputs, the pass
// DLSS / FSR replace), so nothing smooths its noise afterwards: 8 to 20 stratified samples (about one per 3 px of
// streak) with a fixed per-pixel interleaved gradient noise, which does not flicker from frame to frame.
// Units: the game's velocities (tile maps, v) are half-resolution pixels; here everything is full-resolution pixels.

const int kImprovedMaxPairs = 5;             // mirrored pairs per sampling line (2 lines): 8 to 20 samples a pixel
const float kImprovedPixelsPerPair = 6.0;    // one more pair per line for every 6 px of the fastest nearby half-streak
const float kImprovedReach = 32.0;           // full-resolution px per axis: one tile ring, what the neighbour max covers
const float kImprovedDepthScale = 10.0;      // a 5% difference in distance counts as fully in front / behind
const float kImprovedHalfToFull = 2.0;       // the game's half-resolution pixels to full-resolution pixels

// [Jim14] interleaved gradient noise, 0..1.
float DgiInterleavedGradientNoise(vec2 pixel)
{
    return fract(52.9829189 * fract(dot(pixel, vec2(0.06711056, 0.00583715))));
}

// Shortens a velocity as a whole to fit +-limit on each axis (keeps its direction).
vec2 DgiFitMotion(vec2 velocity, float limit)
{
    float largest = max(abs(velocity.x), abs(velocity.y));
    return largest > limit ? velocity * (limit / largest) : velocity;
}

// velMap holds the raw motion vectors at render resolution, the same texture passes 1 and 2 read: address it as they
// do. (The game's own full-resolution samples use the output pixel directly, which matches only at 100% render scale.)
ivec2 DgiVelocityTexel(ivec2 pixel, ivec2 velocitySize)
{
    return min(velocitySize - ivec2(1), ivec2(vec2(pixel) * _116.g_cbMb._fUpsamplingFactor));
}

struct ImprovedSample
{
    vec3 color;
    float depth;  // the game's depth: reverse-Z, larger = nearer
    float speed;  // half-streak length, full-resolution px
    float along;  // [GMN14] |cos| between its motion and the sampling line (1 when it barely moves)
    vec2 velocity;  // full-resolution px
};

// How differently a sample moves from the centre pixel: 0 = the same motion, 1 = completely different.
float ImprovedMotionDifference(ImprovedSample sampleData, vec2 centerVelocity, float centerSpeed)
{
    return length(sampleData.velocity - centerVelocity) / max(max(sampleData.speed, centerSpeed), 2.0);
}

ImprovedSample FetchImprovedSample(
    vec2 position, vec2 lineDirection, vec2 velocityScale, ivec2 velocitySize)
{
    ivec2 samplePixel = clamp(
        ivec2(position), ivec2(0), _116.g_cbMb._viWorkSizes - ivec2(1));
    ImprovedSample result;
    result.color = texelFetch(colorMap, samplePixel, 0).xyz;
    result.depth = texelFetch(depthMap, samplePixel, 0).x;
    vec2 velocity = DgiFitMotion(
        texelFetch(velMap, DgiVelocityTexel(samplePixel, velocitySize), 0).xy * velocityScale,
        kImprovedReach);
    result.speed = length(velocity);
    result.along = result.speed > 0.5 ? abs(dot(velocity, lineDirection)) / result.speed : 1.0;
    result.velocity = velocity;
    return result;
}

// x: the sample's weight; y: the part of it where the pixel's own blur shows the sample (behind or beside it).
vec2 ImprovedSampleWeight(
    ImprovedSample sampleData, float centerDepth, float centerSpeed, float centerAlong, float sampleDistance)
{
    // [GMN14] relative depth compare, (distance_s - distance_c) / min(distances); with reverse-Z depth
    // (depth ~ near / distance) that is (depth_c - depth_s) / min(depths). Positive: the sample is farther.
    // [Jim14] two-sided around 0.5, so samples at the same depth count half as "behind", half as "in front".
    float relative = (centerDepth - sampleData.depth)
        / max(min(centerDepth, sampleData.depth), 1e-7);
    float behind = clamp(0.5 + kImprovedDepthScale * relative, 0.0, 1.0);
    float inFront = clamp(0.5 - kImprovedDepthScale * relative, 0.0, 1.0);
    // [Jim14] spread compare: does a streak with this half-length reach this far (1 px soft edge)? For a pixel that
    // moves less than 1 px the edge narrows to half a pixel (review, Dec 3 2026), so a still pixel never takes colour
    // from a still neighbour and still detail in a moving tile stays sharp (CPU check, scenes 1-7 of
    // wip\mb-better-2026-12-03\review\sim\sim_adapt.py: the still checker square's error 0.013 -> 0.000; every moving
    // case unchanged).
    float centerReach = clamp(centerSpeed - sampleDistance + clamp(centerSpeed, 0.5, 1.0), 0.0, 1.0);
    float sampleReach = clamp(sampleData.speed - sampleDistance + clamp(sampleData.speed, 0.5, 1.0), 0.0, 1.0);
    // [GMN14] 4.1: only motion along the sampling line carries colour along it.
    float reveal = behind * centerReach * centerAlong;
    float cover = inFront * sampleReach * sampleData.along;
    return vec2(reveal + cover, reveal);
}

// gameColor: the game's own result for this pixel (ResolveMotionBlurVanilla, exposure applied), used where everything
// near the pixel moves the same way (see the end of this function).
vec3 ResolveMotionBlurImproved(ivec2 pixel, bool debugInternals, vec3 gameColor)
{
    float exposure = max(
        _116.g_cbMb._vfMbParams.w,
        texelFetch(AvgLumMap, ivec2(0), 0).y);
    vec2 pixelF = vec2(pixel);
    vec2 pixelCenter = pixelF + vec2(0.5);
    vec3 centerColor = texelFetch(colorMap, pixel, 0).xyz;
    ivec2 maximumTilePixel = _116.g_cbMb._viTileSizes - ivec2(1);
    ivec2 tilePixel = clamp(
        ivec2((pixelF * _116.g_cbMb._vfMbParams.xx) / _116.g_cbMb._vfNeoScale),
        ivec2(0),
        maximumTilePixel);
    vec2 ownTileVelocity = texelFetch(velMaxTileMap, tilePixel, 0).xy;
    // The game's own test (ResolveMotionBlurVanilla): a tile that barely moves stays sharp.
    if (length(ownTileVelocity) <= 2.0)
    {
        return debugInternals ? vec3(0.0) : centerColor * exposure;
    }

    // [GMN14] 4.2: within a quarter tile of a border, sometimes read the neighbouring tile's maximum (a linear
    // fall-off), so tile edges turn into fine noise instead of visible steps.
    float noise = DgiInterleavedGradientNoise(pixelF);
    vec2 borderNoise = vec2(
        DgiInterleavedGradientNoise(pixelF + vec2(83.0, 29.0)),
        DgiInterleavedGradientNoise(pixelF.yx + vec2(17.0, 59.0)));
    vec2 tilePixels = _116.g_cbMb._vfNeoScale
        / max(_116.g_cbMb._vfMbParams.xx, vec2(1e-6));
    ivec2 jitteredTile = clamp(
        ivec2(((pixelF + (borderNoise - vec2(0.5)) * 0.5 * tilePixels) * _116.g_cbMb._vfMbParams.xx)
            / _116.g_cbMb._vfNeoScale),
        ivec2(0),
        maximumTilePixel);
    vec2 maxVelocity = texelFetch(velMaxTileMap, jitteredTile, 0).xy * kImprovedHalfToFull;

    // The pixel's own motion, with the same factor as the tile maps (Even Motion Blur, Motion Blur Shutter).
    ivec2 velocitySize = textureSize(velMap, 0);
    vec2 velocityScale = _116.g_cbMb._vfFbHalfSizes
        * DgiMotionBlurVelocityFactor(0.25 * _116.g_cbMb._vfMbParams.y)
        * DgiEvenMotionScale(pixelCenter, vec2(_116.g_cbMb._viWorkSizes))
        * kImprovedHalfToFull;
    vec2 centerVelocity = DgiFitMotion(
        texelFetch(velMap, DgiVelocityTexel(pixel, velocitySize), 0).xy * velocityScale,
        kImprovedReach);
    float centerSpeed = length(centerVelocity);
    // A pixel never moves faster than its own tile neighbourhood (the same motion vectors built the tile maps);
    // this keeps one stray value from stretching the gather.
    float ownSpeed = length(ownTileVelocity) * kImprovedHalfToFull;
    if (centerSpeed > ownSpeed)
    {
        centerVelocity *= ownSpeed / centerSpeed;
        centerSpeed = ownSpeed;
    }
    // A jittered lookup can land on a slower tile: never gather a shorter line than the pixel's own streak.
    float reach = length(maxVelocity);
    if (reach < centerSpeed)
    {
        maxVelocity = centerVelocity;
        reach = centerSpeed;
    }
    if (reach < 0.5)
    {
        return centerColor * exposure;
    }

    vec2 maxDirection = maxVelocity / reach;
    // [GMN14] eq. 1: the second line follows the pixel's own motion, or runs across the fastest one when the pixel
    // barely moves (turned towards the pixel's motion, so the blend never cancels out).
    vec2 across = vec2(-maxDirection.y, maxDirection.x);
    if (dot(across, centerVelocity) < 0.0)
    {
        across = -across;
    }
    vec2 ownDirection = centerSpeed > 1e-4 ? centerVelocity / centerSpeed : across;
    float ownBlend = clamp((centerSpeed - 0.5) / 1.5, 0.0, 1.0);
    vec2 centerDirection = normalize(mix(across, ownDirection, ownBlend));
    // How far the second line turns away from the first: 0 = the same line, 1 = square to it.
    float sideways = 1.0 - abs(dot(maxDirection, centerDirection));
    // [GMN14] the samples along the pixel's own motion reach only as far as that motion (S = t vc + p). When that is
    // also the first line's direction, both lines keep the full reach and form one evenly spread set (below).
    float centerLineReach = mix(reach, centerSpeed, ownBlend * sideways);
    float centerDepth = texelFetch(depthMap, pixel, 0).x;
    int pairs = clamp(int(ceil(reach / kImprovedPixelsPerPair)), 2, kImprovedMaxPairs);

    vec3 firstColor = vec3(0.0);
    float firstWeight = 0.0;
    vec3 secondColor = vec3(0.0);
    float secondWeight = 0.0;
    vec3 revealSum = vec3(0.0);
    float revealWeight = 0.0;
    float motionDifference = 0.0;  // the largest difference in motion between a sample and this pixel
    for (int lineIndex = 0; lineIndex < 2; ++lineIndex)
    {
        vec2 lineDirection = lineIndex == 0 ? maxDirection : centerDirection;
        float lineReach = lineIndex == 0 ? reach : centerLineReach;
        float centerAlong = abs(dot(centerDirection, lineDirection));
        // The two lines' samples sit half a step apart: when the pixel moves with its neighbourhood (both lines the
        // same) they form one evenly spread set of 4 x pairs samples.
        float lineNoise = fract(noise + 0.5 * float(lineIndex));
        vec3 lineColor = vec3(0.0);
        float lineWeight = 0.0;
        for (int pairIndex = 0; pairIndex < kImprovedMaxPairs; ++pairIndex)
        {
            if (pairIndex >= pairs)
            {
                break;
            }
            float sampleDistance = (float(pairIndex) + lineNoise) / float(pairs) * lineReach;
            vec2 offset = lineDirection * sampleDistance;
            ImprovedSample before = FetchImprovedSample(
                pixelCenter - offset, lineDirection, velocityScale, velocitySize);
            ImprovedSample after = FetchImprovedSample(
                pixelCenter + offset, lineDirection, velocityScale, velocitySize);
            motionDifference = max(motionDifference, max(
                ImprovedMotionDifference(before, centerVelocity, centerSpeed),
                ImprovedMotionDifference(after, centerVelocity, centerSpeed)));
            vec2 beforeWeight = ImprovedSampleWeight(
                before, centerDepth, centerSpeed, centerAlong, sampleDistance);
            vec2 afterWeight = ImprovedSampleWeight(
                after, centerDepth, centerSpeed, centerAlong, sampleDistance);
            // [Jim14] mirror filter. Nothing is known about what hides behind a moving foreground, so when one side
            // of the pair is nearer and faster, the other side gets its weight: the background beyond the edge shows
            // through the blurred silhouette as much as the silhouette blurs over the background.
            float beforeTotal = beforeWeight.x;
            float afterTotal = afterWeight.x;
            bool beforeIsFarther = before.depth < after.depth;
            bool afterIsFaster = after.speed > before.speed;
            if (beforeIsFarther && afterIsFaster)
            {
                beforeTotal = afterTotal;
            }
            else if (!beforeIsFarther && !afterIsFaster)
            {
                afterTotal = beforeTotal;
            }
            lineColor += before.color * beforeTotal + after.color * afterTotal;
            lineWeight += beforeTotal + afterTotal;
            revealSum += before.color * beforeWeight.y + after.color * afterWeight.y;
            revealWeight += beforeWeight.y + afterWeight.y;
        }
        if (lineIndex == 0)
        {
            firstColor = lineColor;
            firstWeight = lineWeight;
        }
        else
        {
            secondColor = lineColor;
            secondWeight = lineWeight;
        }
    }
    // [Jim14] normalised by the number of samples; the weight no sample claimed is filled in. Jimenez fills it with
    // the centre colour, which is right for a pixel that does not move (no smear of its neighbours over it). A
    // moving pixel is filled with what its own blur shows (the idea of Blender EEVEE's background fill; no code
    // taken), so a pixel slower than the fastest thing nearby still gets its whole streak, not a sharp copy on top.
    float samplesPerLine = 2.0 * float(pairs);
    vec3 revealAverage = (revealSum + centerColor * 1e-3) / (revealWeight + 1e-3);
    vec3 fill = mix(centerColor, revealAverage, ownBlend);
    // Both lines on the same line: one set of samples, normalised together (Jimenez as written). Lines at an angle
    // look for different things (what crosses the pixel along the fastest nearby motion, and the pixel's own blur or
    // what crosses it sideways), and a line that finds nothing would only water the other down: use the line whose
    // result differs most from the fill. Checked on the CPU against a 64-step shutter average
    // (wip\mb-better-2026-12-03\sim2d_variants3.py, variant E): 30 to 40% less error than averaging both lines next
    // to moving edges, and a still pixel's own detail stays sharp.
    vec3 bothResult = (firstColor + secondColor) / (2.0 * samplesPerLine)
        + fill * (1.0 - min((firstWeight + secondWeight) / (2.0 * samplesPerLine), 1.0));
    vec3 firstResult = firstColor / samplesPerLine + fill * (1.0 - min(firstWeight / samplesPerLine, 1.0));
    vec3 secondResult = secondColor / samplesPerLine + fill * (1.0 - min(secondWeight / samplesPerLine, 1.0));
    vec3 firstChange = abs(firstResult - fill);
    vec3 secondChange = abs(secondResult - fill);
    vec3 pickedResult = (firstChange.x + firstChange.y + firstChange.z)
            >= (secondChange.x + secondChange.y + secondChange.z)
        ? firstResult
        : secondResult;
    // Where everything near the pixel moves the same way (a camera turn, a wall sliding past), there is no edge to
    // reconstruct: the game's own blur is the same length and smoother (its half-resolution average has less grain
    // than 8-20 full-resolution samples), so it is used there. Where near and far things move differently (a person
    // against the background, parallax while the camera moves sideways), the game's half-resolution blur lets the
    // background smear over the foreground, so this filter is used. Found in game, Dec 3 2026: in a fast camera turn
    // the filter alone read 17 % flickering pixels against the game's 6 %, while with sideways camera motion it kept
    // Connor solid where the game's blur showed the background through his jacket.
    float useImproved = smoothstep(0.15, 0.35, motionDifference);
    if (debugInternals)
    {
        // Test view 2 (Dec 3 2026): nine bands, each a bar chart: in every 256-row block, the share of white rows is
        // the value (0..1). 0 reach / 64 px, 1 centre speed / 64 px, 2 line 1 weight / samples, 3 line 2 weight /
        // samples, 4 centre depth clamped 0..1, 5 motion difference, 6 the share of this filter (the rest is the
        // game's blur), 7 sideways, 8 pairs / 8.
        int debugBand = (pixel.x * 9) / max(_116.g_cbMb._viWorkSizes.x, 1);
        float debugValue;
        if (debugBand == 0) debugValue = reach / 64.0;
        else if (debugBand == 1) debugValue = centerSpeed / 64.0;
        else if (debugBand == 2) debugValue = firstWeight / samplesPerLine;
        else if (debugBand == 3) debugValue = secondWeight / samplesPerLine;
        else if (debugBand == 4) debugValue = centerDepth;
        else if (debugBand == 5) debugValue = motionDifference;
        else if (debugBand == 6) debugValue = useImproved;
        else if (debugBand == 7) debugValue = sideways;
        else debugValue = float(pairs) / 8.0;
        float debugRow = float(pixel.y % 256) / 256.0;
        return vec3(debugRow < clamp(debugValue, 0.0, 1.0) ? 1.0 : 0.0);
    }
    if (useImproved <= 0.0)
    {
        return gameColor;
    }
    return mix(gameColor, mix(bothResult, pickedResult, sideways) * exposure, useImproved);
}

void main()
{
    ivec2 pixel = ivec2(gl_GlobalInvocationID.xy);
    if (any(greaterThanEqual(pixel, _116.g_cbMb._viWorkSizes)))
    {
        return;
    }

    if (DgiMotionBlurDebug())
    {
        // Test view (Dec 3 2026): what velMap holds. Top strip: velMap's size as bits (row 0..63: width, 64..127:
        // height; block i = 128 px wide, white = bit i set). Below, three bands, grey = speed / 32 full-res px:
        // left = velMap read at the render-resolution texel (Improved's DgiVelocityTexel), middle = velMap read at the
        // output pixel (the game's own addressing; black where that is outside velMap), right = the tile maximum x 2.
        ivec2 debugSize = textureSize(velMap, 0);
        float debugValue = 0.0;
        if (pixel.y < 128)
        {
            int debugBit = pixel.x / 128;
            int debugNumber = pixel.y < 64 ? debugSize.x : debugSize.y;
            debugValue = (debugBit < 16 && ((debugNumber >> debugBit) & 1) != 0) ? 1.0 : 0.0;
        }
        else
        {
            vec2 debugScale = _116.g_cbMb._vfFbHalfSizes
                * DgiMotionBlurVelocityFactor(0.25 * _116.g_cbMb._vfMbParams.y) * kImprovedHalfToFull;
            int debugBand = (pixel.x * 3) / max(_116.g_cbMb._viWorkSizes.x, 1);
            if (debugBand == 0)
            {
                debugValue = length(texelFetch(velMap, DgiVelocityTexel(pixel, debugSize), 0).xy * debugScale) / 32.0;
            }
            else if (debugBand == 1)
            {
                debugValue = all(lessThan(pixel, debugSize))
                    ? length(texelFetch(velMap, pixel, 0).xy * debugScale) / 32.0
                    : 0.0;
            }
            else
            {
                ivec2 debugTile = clamp(
                    ivec2((vec2(pixel) * _116.g_cbMb._vfMbParams.xx) / _116.g_cbMb._vfNeoScale),
                    ivec2(0),
                    _116.g_cbMb._viTileSizes - ivec2(1));
                debugValue = length(texelFetch(velMaxTileMap, debugTile, 0).xy) * kImprovedHalfToFull / 32.0;
            }
        }
        imageStore(OutputTex, pixel, vec4(vec3(clamp(debugValue, 0.0, 4.0)), 1.0));
        return;
    }

    NativeMotionBlurResult nativeResult = ResolveMotionBlurVanilla(pixel);

    if (DgiMotionBlurDebugInternals())
    {
        imageStore(OutputTex, pixel, vec4(ResolveMotionBlurImproved(pixel, true, nativeResult.color), 1.0));
        return;
    }

    if (DgiMotionBlurImproved())
    {
        // Improved: the game's blur where everything near the pixel moves together, the reconstruction filter where
        // near and far things move differently (the hidden experimental feather below is not used with it).
        imageStore(OutputTex, pixel, vec4(ResolveMotionBlurImproved(pixel, false, nativeResult.color), 1.0));
        return;
    }

    bool highQuality;
    vec3 outputColor = UseExperimentalMotionFeather(highQuality)
        && nativeResult.tileVelocity > 2.0
        ? ResolveMotionMaskFeather(pixel, nativeResult, highQuality)
        : nativeResult.color;
    imageStore(OutputTex, pixel, vec4(outputColor, 1.0));
}
