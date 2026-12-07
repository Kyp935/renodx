#version 450
// DGI skin controls, first half of the game's skin scattering (fragment shader 0xA1794E98).
// See the DGI comment block below.
#extension GL_EXT_samplerless_texture_functions : require

struct S_SSSSS_PASS
{
    vec4 _vfSSSWidth;
    vec4 _vfFrameID;
    vec4 _vfCamParam;
};

vec2 _655;

layout(set = 0, binding = 24, std430) readonly buffer stc_g_rbKernel_Layout
{
    vec4 g_rbKernel[];
} _63;

layout(set = 0, binding = 53, std140) uniform dyn_CONSTANT_BUFFER_BLOCK_1
{
    S_SSSSS_PASS g_cbPass;
} _192;

layout(set = 0, binding = 2) uniform sampler2D g_tsfDepthMapLinear;
layout(set = 0, binding = 5) uniform sampler2D g_tsDiffuseMapHPass;
layout(set = 0, binding = 3) uniform sampler2D g_tsAlbedoMap;
layout(set = 0, binding = 7) uniform sampler3D g_tsBlueNoise;

layout(location = 8) in vec2 in_vfTexCoord;
layout(location = 0) out vec4 out_vfColor;

// ---------------------------------------------------------------------------------------
// DGI (Detroit Graphical Improvements): skin controls.
//
// Replacement for one half of the game's screen-space skin scattering (subsurface
// scattering, SSS). The game blurs the light on skin in two passes along two
// perpendicular directions, rotated randomly per pixel and per frame: the first pass
// (fragment shader 0xA1794E98) along one direction, the second (0x64C6F05C) along the other,
// and the second also multiplies by the skin colour and adds the skin's highlights. Each
// pass takes 7 samples, weighted per colour channel by the game's own kernel.
// main() is the game's own shader (decompiled with spirv-cross), unchanged except for
// the marked DGI steps.
//
// Settings (all relative to the game's own look):
//  - Skin Softness: scales the blur width of both passes (100% = the game's).
//  - Skin Detail: brings back part of the unblurred light, more in green and blue than in
//    red. Real skin keeps fine detail because a large part of the light leaves it close to
//    where it entered; in the measured skin profile of d'Eon & Luebke ("Advanced Techniques
//    for Realistic Real-Time Skin Rendering", GPU Gems 3, 2007) the narrowest component
//    carries 0.233 / 0.455 / 0.649 of red / green / blue. Skin Detail 100% keeps that share
//    of the light unblurred. The game's wide settings blend its kernel towards an equal blur
//    of all three channels, which is where the waxy look comes from.
//  - Skin Shine: scales the skin's highlights (second pass only).
//  - Skin Quality High: each pass also takes 6 samples half-way between the game's 7, with
//    the kernel re-weighted the way it was built (DgiSkinScatter). Same blur width and shape,
//    twice the samples: less grain from the per-frame rotation and no ghost copies of edges
//    at wide blur widths.
//  - Skin Color Bleed: lets part of the skin colour scatter with the light (pre- and
//    post-scatter texturing, d'Eon & Luebke above): the first pass multiplies each sample's
//    light by its skin colour to the power p, the second multiplies the result by this pixel's
//    colour to the power 1 - p instead of the full colour. p = Color Bleed / 2 (100% = the
//    square-root split they recommend). 0% is the game's look (all colour applied after).
//
// They arrive in the RenoDX push constants (ShaderInjectData, 112 bytes, see shared.h) as
// two integers (no effects-add-on shader reads the PsychoV fields):
// psychov_cone_response:
//   bits 0..6   Skin Detail, percent (0..100)
//   bits 7..14  Skin Softness, percent (25..200; 100 = the game's)
//   bits 15..21 Compare Split, percent of the width kept as the game's own look
//   bit  22     1 = the settings are in use (0 = the game's look everywhere)
// psychov_exposure_match:
//   bits 0..7   Skin Shine, percent (0..200; 100 = the game's)
//   bit  8      Skin Quality High
//   bits 9..15  Skin Color Bleed, percent (0..100)
// The add-on only uses this shader while one of the settings differs from the game's.
// ---------------------------------------------------------------------------------------
struct DgiShaderInjectData
{
    float peak_white_nits;
    float diffuse_white_nits;
    float graphics_white_nits;
    float tone_map_type;
    float output_mode;
    float output_is_hdr;
    float tone_map_exposure;
    float tone_map_highlights;
    float tone_map_shadows;
    float tone_map_contrast;
    float tone_map_saturation;
    float tone_map_highlight_saturation;
    float tone_map_blowout;
    float tone_map_flare;
    float color_grade_strength;
    float cas_mode;
    float cas_strength;
    float scene_path_active;
    float ui_path_active;
    float runtime_flags;
    float psychov_cone_response;
    float psychov_exposure_match;
    float psychov_vanilla_slope;
    float psychov_gamut_mode;
    float psychov17_bleaching;
    float psychov17_hue_restore;
    float psychov22_compression;
    float dof_runtime_mode;
};

layout(push_constant, std430) uniform DgiPushData
{
    DgiShaderInjectData shader_injection;
} dgi_push;

struct DgiSkinSettings
{
    float detail;    // 0..1
    float softness;  // blur width scale, 1 = the game's
    float shine;     // highlight scale, 1 = the game's
    float quality;   // 1 = Skin Quality High
    float bleed;     // Skin Color Bleed, 0..1
};

// u: this pixel's horizontal screen position (0 = left edge), for Compare Split.
DgiSkinSettings DgiReadSkinSettings(float u)
{
    DgiSkinSettings s;
    s.detail = 0.0;
    s.softness = 1.0;
    s.shine = 1.0;
    s.quality = 0.0;
    s.bleed = 0.0;
    uint code = uint(max(dgi_push.shader_injection.psychov_cone_response, 0.0));
    uint shine_code = uint(max(dgi_push.shader_injection.psychov_exposure_match, 0.0));
    if (((code >> 22u) & 1u) == 0u) return s;
    float split = float((code >> 15u) & 0x7Fu) * 0.01;
    if (split > 0.0 && u < split) return s;  // the game's own look on the left
    s.detail = clamp(float(code & 0x7Fu) * 0.01, 0.0, 1.0);
    s.softness = clamp(float((code >> 7u) & 0xFFu) * 0.01, 0.25, 2.0);
    s.shine = clamp(float(shine_code & 0xFFu) * 0.01, 0.0, 2.0);
    s.quality = float((shine_code >> 8u) & 1u);
    s.bleed = clamp(float((shine_code >> 9u) & 0x7Fu) * 0.01, 0.0, 1.0);
    return s;
}

// Share of the light kept unblurred at Skin Detail 100%, per channel (see above).
const vec3 kDgiSkinDetailWeights = vec3(0.233, 0.455, 0.649);

// One sample of the game's blur at kernel offset `offset` along `dir`, with the game's own
// rejection (more than 2 cm off in depth, or another skin object: this pixel's light instead).
// bleed_p > 0: the sample's light is first multiplied by its skin colour to the power bleed_p.
vec3 DgiSkinTap(vec2 dir, float offset, float depth_c, vec3 center, float material, float bleed_p)
{
    vec2 uv = in_vfTexCoord + ((dir * offset) * 0.800000011920928955078125);
    float dz = 50.0 * abs(depth_c - (textureLod(g_tsfDepthMapLinear, uv, 0.0).x * _192.g_cbPass._vfCamParam.z));
    if (dz >= 1.0) return center;
    vec4 s = textureLod(g_tsDiffuseMapHPass, uv, 0.0);
    vec3 light = s.xyz;
    if (bleed_p > 0.0) light *= pow(max(textureLod(g_tsAlbedoMap, uv, 0.0).xyz, vec3(0.0)), vec3(bleed_p));
    return mix(light, center, vec3(clamp(dz + ((material == trunc(s.w)) ? 0.0 : 1.0), 0.0, 1.0)));
}

// The game's 7-sample weighted blur (kernel `base`, weights blended towards equal by
// `uniform_mix` as the game does). With `high`, the kernel is refined to 13 samples the way it
// was built (Jimenez's separable SSS: weight = the sample's share of the offset axis x the
// profile there): sorted by offset, each of the 7 keeps half its weight (its share of the axis
// halves), and a sample half-way between each neighbouring pair gets half their gap x the mean of
// their profile values (weight / share). Scaled to the game's total weight per channel, so the
// blur keeps the game's width and shape, only with twice the samples.
vec3 DgiSkinScatter(vec2 dir, int base, vec3 uniform_mix, float depth_c, vec3 center, float material,
                    float bleed_p, bool high)
{
    const vec3 kUniform = vec3(0.14285714924335479736328125);
    float o[7];
    vec3 w[7];
    vec3 c[7];
    o[0] = 0.0;  // the centre (the game uses this pixel's own light there)
    w[0] = mix(_63.g_rbKernel[base].xyz, kUniform, uniform_mix);
    c[0] = center;
    vec3 sum = center * w[0];
    vec3 wsum = w[0];
    for (int i = 1; i < 7; i++)
    {
        vec4 k = _63.g_rbKernel[base + i];
        o[i] = k.w;
        w[i] = mix(k.xyz, kUniform, uniform_mix);
        c[i] = DgiSkinTap(dir, k.w, depth_c, center, material, bleed_p);
        sum += c[i] * w[i];
        wsum += w[i];
    }
    if (!high) return sum;
    int order[7];
    for (int i = 0; i < 7; i++) order[i] = i;
    for (int i = 1; i < 7; i++)
    {
        int v = order[i];
        int j = i - 1;
        while (j >= 0 && o[order[j]] > o[v])
        {
            order[j + 1] = order[j];
            j--;
        }
        order[j + 1] = v;
    }
    vec3 profile[7];  // by sorted position
    for (int s = 0; s < 7; s++)
    {
        float below = s > 0 ? o[order[s]] - o[order[s - 1]] : 0.0;
        float above = s < 6 ? o[order[s + 1]] - o[order[s]] : 0.0;
        profile[s] = w[order[s]] / max(0.5 * (below + above), 1e-4);
    }
    vec3 rsum = vec3(0.0);
    vec3 rwsum = vec3(0.0);
    for (int s = 0; s < 7; s++)
    {
        vec3 wk = 0.5 * w[order[s]];
        rsum += c[order[s]] * wk;
        rwsum += wk;
    }
    for (int s = 0; s < 6; s++)
    {
        float a = o[order[s]];
        float b = o[order[s + 1]];
        vec3 wm = (0.5 * (b - a)) * (0.5 * (profile[s] + profile[s + 1]));
        rsum += DgiSkinTap(dir, 0.5 * (a + b), depth_c, center, material, bleed_p) * wm;
        rwsum += wm;
    }
    return rsum * (wsum / max(rwsum, vec3(1e-6)));
}
// ------------------------------------------------------------------------- end of DGI part


void main()
{
    vec4 _153 = textureLod(g_tsDiffuseMapHPass, in_vfTexCoord, 0.0);
    float _159 = trunc(textureLod(g_tsDiffuseMapHPass, in_vfTexCoord, 0.0).w);
    vec3 _165 = _153.xyz;
    vec4 _170 = texture(g_tsAlbedoMap, in_vfTexCoord);
    uint _415 = uint(_170.w * 255.0);
    float _418 = float(_415 & 63u);
    int _183 = int((_415 & 192u) >> uint(6)) * 7;
    vec4 _187 = texture(g_tsfDepthMapLinear, in_vfTexCoord);
    float _199 = _187.x * _192.g_cbPass._vfCamParam.z;
    float _217 = ((_192.g_cbPass._vfSSSWidth.x * min(_192.g_cbPass._vfCamParam.w / _199, 9.0)) * (_418 * 0.01587301678955554962158203125)) * 0.5;
    // DGI: Skin Softness scales the blur width.
    DgiSkinSettings dgi_skin = DgiReadSkinSettings(in_vfTexCoord.x);
    _217 *= dgi_skin.softness;
    float _251 = texelFetch(g_tsBlueNoise, ivec3(ivec2(gl_FragCoord.xy) % ivec2(128), int(_192.g_cbPass._vfFrameID.x)), 0).x * 6.283185482025146484375;
    vec2 _635;
    _635.x = _217 * cos(_251);
    _635.y = _217 * sin(_251);
    vec3 _295 = vec3(_418 * 0.00952381081879138946533203125);
    // DGI: Skin Quality High or Skin Color Bleed: the DGI version of this pass (same blur; more
    // samples and/or the skin colour carried with the light). The game's code below otherwise.
    if (dgi_skin.quality > 0.5 || dgi_skin.bleed > 0.0)
    {
        float dgi_p = 0.5 * dgi_skin.bleed;
        vec3 dgi_center = _165;
        if (dgi_p > 0.0) dgi_center *= pow(max(_170.xyz, vec3(0.0)), vec3(dgi_p));
        vec3 dgi_r = DgiSkinScatter(_635, _183, _295, _199, dgi_center, _159, dgi_p, dgi_skin.quality > 0.5);
        out_vfColor = vec4(any(isnan(dgi_r)) ? vec3(0.0) : dgi_r, _153.w);
        return;
    }
    int _436 = _183 + 1;
    vec2 _447 = in_vfTexCoord + ((_635 * _63.g_rbKernel[_436].w) * 0.800000011920928955078125);
    float _458 = 50.0 * abs(_199 - (textureLod(g_tsfDepthMapLinear, _447, 0.0).x * _192.g_cbPass._vfCamParam.z));
    vec3 _656;
    if (_458 < 1.0)
    {
        vec4 _465 = texture(g_tsDiffuseMapHPass, _447);
        _656 = mix(_465.xyz, _165, vec3(clamp(_458 + ((_159 == trunc(_465.w)) ? 0.0 : 1.0), 0.0, 1.0)));
    }
    else
    {
        _656 = _165;
    }
    int _503 = _183 + 6;
    vec2 _514 = in_vfTexCoord + ((_635 * _63.g_rbKernel[_503].w) * 0.800000011920928955078125);
    float _525 = 50.0 * abs(_199 - (textureLod(g_tsfDepthMapLinear, _514, 0.0).x * _192.g_cbPass._vfCamParam.z));
    vec3 _658;
    if (_525 < 1.0)
    {
        vec4 _532 = texture(g_tsDiffuseMapHPass, _514);
        _658 = mix(_532.xyz, _165, vec3(clamp(_525 + ((_159 == trunc(_532.w)) ? 0.0 : 1.0), 0.0, 1.0)));
    }
    else
    {
        _658 = _165;
    }
    vec3 _661;
    _661 = ((_165 * mix(_63.g_rbKernel[_183].xyz, vec3(0.14285714924335479736328125), _295)) + (_656 * mix(_63.g_rbKernel[_436].xyz, vec3(0.14285714924335479736328125), _295))) + (_658 * mix(_63.g_rbKernel[_503].xyz, vec3(0.14285714924335479736328125), _295));
    vec4 _572;
    vec3 _665;
    for (int _660 = 2; _660 <= 5; _661 += (_665 * mix(_572.xyz, vec3(0.14285714924335479736328125), _295)), _660++)
    {
        _572 = _63.g_rbKernel[_183 + _660];
        vec2 _581 = in_vfTexCoord + ((_635 * _572.w) * 0.800000011920928955078125);
        float _592 = 50.0 * abs(_199 - (textureLod(g_tsfDepthMapLinear, _581, 0.0).x * _192.g_cbPass._vfCamParam.z));
        if (_592 < 1.0)
        {
            vec4 _599 = texture(g_tsDiffuseMapHPass, _581);
            _665 = mix(_599.xyz, _165, vec3(clamp(_592 + ((_159 == trunc(_599.w)) ? 0.0 : 1.0), 0.0, 1.0)));
        }
        else
        {
            _665 = _165;
        }
    }
    bool _382 = isnan(_661.x);
    bool _389;
    if (!_382)
    {
        _389 = isnan(_661.y);
    }
    else
    {
        _389 = _382;
    }
    bool _396;
    if (!_389)
    {
        _396 = isnan(_661.z);
    }
    else
    {
        _396 = _389;
    }
    out_vfColor = vec4(mix(_661, vec3(0.0), bvec3(_396)), _153.w);
}

