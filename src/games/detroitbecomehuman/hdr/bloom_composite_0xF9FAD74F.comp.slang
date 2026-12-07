#version 450
#extension GL_EXT_samplerless_texture_functions : require
#include "../shared.h"
#include "dgi_looks.h"

// DGI bloom controls from the core add-on. In the core add-on the DOF field of the push
// constants is unused by every shader, so it carries an integer (exact below 2^24):
// bits 0..8 strength, 9..15 threshold, 16..23 size. Each field: 0 = unset (the game's
// own value), otherwise percent + 1.
float DgiBloomScale(uint shift, uint mask)
{
    uint packed = uint(max(shader_injection.dof_runtime_mode, 0.0));
    uint code = (packed >> shift) & mask;
    return code == 0u ? 1.0 : float(code - 1u) / 100.0;
}
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

struct POST_PROCESSING_BLOOM_COMPOSITING_CONSTANT_BUFFER
{
    vec4 _vfFragCoordToBloomUV;
    vec4 _vfUVRect;
    ivec4 _viViewportOffsetSize;
    vec4 _vfMinAvgLum;
};

layout(set = 0, binding = 52, std140) uniform dyn_CONSTANT_BUFFER_BLOCK_0
{
    POST_PROCESSING_BLOOM_COMPOSITING_CONSTANT_BUFFER g_cbBloom;
} _26;

layout(set = 0, binding = 1) uniform sampler2D AvgLumMap;
layout(set = 0, binding = 0) uniform sampler2D InputMap;
layout(set = 0, binding = 2) uniform sampler2D BloomMap;
layout(set = 0, binding = 16, rgba16f) uniform writeonly image2D OutputTex;

// ---------------------------------------------------------------------------------------
// DGI looks that need the game's own light levels (Dec 3 2026; settings in dgi_looks.h).
// This is the pass where the game multiplies the scene (InputMap, still in the game's
// light units) by its auto exposure (AvgLumMap.y) and adds the bloom, so both the real
// brightness of every pixel and the exposure are known here.
// ---------------------------------------------------------------------------------------

// Game light units -> cd/m^2: the game's lighting buffers hold real light times its scene
// exposure (S_PASS _fLocalSceneExposure; materials multiply their emissive light by it), so
// real light = buffer / exposure. 0 = unknown: Night Vision then does nothing. (The first try,
// 1 unit = 1 cd/m^2, read the sunlit park at 0.1-1 cd/m^2 and wrongly greyed its shadows.)
float DgiNitsPerSceneUnit()
{
    float exposure = DgiSceneExposure();
    return exposure > 1.0e-12 ? 1.0 / exposure : 0.0;
}
// Krawczyk, Myszkowski and Seidel 2005: the colour of rod (night) vision.
const vec3 kDgiNightTint = vec3(1.05, 0.97, 1.27) / 1.0086;
// Halation: film's red-orange glow (light bouncing off the film base into the red layer).
const vec3 kDgiHalationTint = vec3(1.0, 0.3, 0.08);

// Night Vision: below a few cd/m^2 the eye's rods take over from the cones; colour fades
// and what is left shifts blue-grey (the Purkinje effect: reds go dark first, blues and
// greens stay). Per pixel, from the game's own light level, so a lamp in a dark street
// keeps its colour while the shadows around it lose theirs. Scotopic luminance from
// Durand and Dorsey 2000, rod share from Krawczyk et al. 2005.
vec3 DgiNightVision(vec3 sceneLight, float strength, float nitsPerUnit)
{
    float luma = dot(sceneLight, kDgiLumaBt709);
    if (strength <= 0.0 || luma <= 0.0 || nitsPerUnit <= 0.0)
    {
        return sceneLight;
    }
    float x = dot(sceneLight, vec3(0.4124, 0.3576, 0.1805));
    float z = dot(sceneLight, vec3(0.0193, 0.1192, 0.9505));
    // Normalised so a white light keeps its brightness (2.573 = the D65 white value).
    float scotopic = x > 1.0e-9
        ? max(luma * (1.33 * (1.0 + (luma + z) / x) - 1.68), 0.0) / 2.573
        : luma;
    float nits = luma * nitsPerUnit;
    float rodShare = 0.04 / (0.04 + nits);
    return mix(sceneLight, kDgiNightTint * scotopic, rodShare * strength);
}

// The light-level view: each pixel coloured by its cd/m^2 decade, the top-left square by
// the light level the game's exposure adapts to (mid grey / exposure).
vec3 DgiLightLevelColor(float nits)
{
    float decade = floor(log10(max(nits, 1.0e-6)));
    if (decade < -3.0) return vec3(0.25, 0.0, 0.35);   // below 0.001
    if (decade < -2.0) return vec3(1.0, 0.0, 1.0);     // 0.001 - 0.01  magenta
    if (decade < -1.0) return vec3(0.0, 0.0, 1.0);     // 0.01 - 0.1    blue
    if (decade < 0.0) return vec3(0.0, 1.0, 1.0);      // 0.1 - 1       cyan
    if (decade < 1.0) return vec3(0.0, 1.0, 0.0);      // 1 - 10        green
    if (decade < 2.0) return vec3(1.0, 1.0, 0.0);      // 10 - 100      yellow
    if (decade < 3.0) return vec3(1.0, 0.45, 0.0);     // 100 - 1000    orange
    if (decade < 4.0) return vec3(1.0, 0.0, 0.0);      // 1000 - 10000  red
    return vec3(1.0);                                  // above         white
}

// Halation: a thin warm glow hugging bright edges (from just below diffuse white up; the
// first try started at 1.5x and showed nothing in a sunny park), from a 16-tap spiral of the
// exposed scene within ~0.4% of the picture height (6 px at 1440p). Driven mostly by red light:
// it is the light that reaches the film base (blue and green are absorbed by the upper layers),
// so a pink or red neon halates and a blue one hardly does (plain luminance missed pink neon).
const float kDgiHalationStart = 0.9;
const vec3 kDgiHalationDrive = vec3(0.6, 0.3, 0.1);
vec3 DgiHalation(ivec2 pixel, float exposure, float strength, ivec4 viewport)
{
    float radius = max(2.0, float(viewport.w - viewport.y) * 0.004);
    float excessSum = 0.0;
    float weightSum = 0.0;
    for (int i = 0; i < 16; ++i)
    {
        float angle = float(i) * 2.39996323;
        float sampleDistance = radius * 1.6 * sqrt((float(i) + 0.5) / 16.0);
        ivec2 samplePixel = clamp(
            pixel + ivec2(round(vec2(cos(angle), sin(angle)) * sampleDistance)),
            viewport.xy,
            viewport.zw - ivec2(1));
        float drive = dot(texelFetch(InputMap, samplePixel, 0).xyz * exposure, kDgiHalationDrive);
        float weight = exp(-(sampleDistance * sampleDistance) / (2.0 * radius * radius));
        excessSum += weight * max(drive - kDgiHalationStart, 0.0);
        weightSum += weight;
    }
    float excess = excessSum / max(weightSum, 1.0e-6);
    excess = excess / (1.0 + 0.15 * excess);
    return kDgiHalationTint * (excess * strength * 0.4);
}

void main()
{
    for (;;)
    {
        ivec2 _68 = ivec2(gl_GlobalInvocationID.xy);
        int _81 = _68.x;
        bool _86 = _81 < _26.g_cbBloom._viViewportOffsetSize.x;
        bool _96;
        if (!_86)
        {
            _96 = _81 >= _26.g_cbBloom._viViewportOffsetSize.z;
        }
        else
        {
            _96 = _86;
        }
        bool _106;
        if (!_96)
        {
            _106 = _68.y < _26.g_cbBloom._viViewportOffsetSize.y;
        }
        else
        {
            _106 = _96;
        }
        bool _116;
        if (!_106)
        {
            _116 = _68.y >= _26.g_cbBloom._viViewportOffsetSize.w;
        }
        else
        {
            _116 = _106;
        }
        if (_116)
        {
            break;
        }
        float dgiExposure = max(_26.g_cbBloom._vfMinAvgLum.x, texelFetch(AvgLumMap, ivec2(0), 0).y);
        vec3 dgiSceneLight = texelFetch(InputMap, _68, 0).xyz;
        float dgiNitsPerUnit = DgiNitsPerSceneUnit();
        if (DgiNightVisionDebug())
        {
            bool dgiCorner = _68.x < _26.g_cbBloom._viViewportOffsetSize.x + 96
                             && _68.y < _26.g_cbBloom._viViewportOffsetSize.y + 96;
            float dgiNits = dgiCorner
                ? (0.18 / max(dgiExposure, 1.0e-9)) * dgiNitsPerUnit
                : dot(dgiSceneLight, kDgiLumaBt709) * dgiNitsPerUnit;
            float dgiShade = 0.4 + 0.6 * clamp(dot(dgiSceneLight * dgiExposure, kDgiLumaBt709), 0.0, 1.0);
            // Brightness scale unknown (no effects add-on): plain grey, so the view shows it.
            vec3 dgiBand = dgiNitsPerUnit > 0.0 ? DgiLightLevelColor(dgiNits) : vec3(0.5);
            imageStore(OutputTex, _68, vec4(dgiBand * (dgiCorner ? 1.0 : dgiShade), 1.0));
            break;
        }
        vec3 dgiScene = DgiNightVision(dgiSceneLight, DgiNightVisionStrength(), dgiNitsPerUnit) * dgiExposure;
        float dgiHalationStrength = DgiHalationStrength();
        if (dgiHalationStrength > 0.0)
        {
            dgiScene += DgiHalation(_68, dgiExposure, dgiHalationStrength, _26.g_cbBloom._viViewportOffsetSize);
        }
        vec3 dgiBloom = textureLod(BloomMap, clamp((_26.g_cbBloom._vfFragCoordToBloomUV.xy * vec2(_68)) + _26.g_cbBloom._vfFragCoordToBloomUV.zw, _26.g_cbBloom._vfUVRect.xy, _26.g_cbBloom._vfUVRect.zw), 0.0).xyz * DgiBloomScale(0u, 0x1FFu);
        // Bloom Debug View (runtime flag bit 3, core add-on): show only the bloom, 8x brighter.
        vec3 dgiOut = ((CUSTOM_RUNTIME_FLAGS & 0x8u) != 0u) ? (dgiBloom * 8.0) : (dgiScene + dgiBloom);
        imageStore(OutputTex, _68, vec4(dgiOut, 1.0));
        break;
    }
}

