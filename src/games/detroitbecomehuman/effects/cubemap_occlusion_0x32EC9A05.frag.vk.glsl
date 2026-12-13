#version 450
#extension GL_EXT_nonuniform_qualifier : require
#extension GL_EXT_samplerless_texture_functions : require
#extension GL_KHR_shader_subgroup_arithmetic : require

// DGI cubemap specular occlusion: see the comment above DgiCubemapVisibility() below.

struct S_CLUSTER_CELL
{
    uint LightCount;
    uint LightFirstIndex;
};

struct S_IBL
{
    mat4 _mVsToLs[2];
    mat4 _mLsToWs;
    vec4 _vfExtentSceneZone;
    vec4 _vfParameters;
    vec4 _vfLsBoxMin;
    vec4 _vfLsBoxMax;
    uint _uUVSpecularEnable;
    float _fUVSpecularBlend;
    uint _uiSpecular0TextureIndex;
    uint _uiSpecular1TextureIndex;
};

struct S_IBL_ARRAY
{
    S_IBL _aArray[128];
};

struct S_IBL_PASS
{
    mat4 _mInvProjMatrix[2];
    vec4 _vfProjSetup;
    vec4 _vfViewportTranslationScaling;
    ivec4 _viNoiseOffset;
    uint _uEyeIndex;
    uint _uEyeIndexAlignment;
    uint _uDebugDisplay;
    float _fFarPlaneZ;
};

struct S_CASCADED_SHADOW
{
    mat4 _mCascadeMatrix[2][8];
    mat4 _mViewSpaceToStaticShadowMapSpace[2];
    vec4 _vfCascadeShadowAttenuation;
    vec4 _vfShadowCascadeTextureTexelSize;
    vec4 _vfStaticShadowBlurRadius;
    vec4 _vfCascadeLinearZProjFactors[8];
    vec4 _vfCascadeParams[8];
};

struct S_CLUSTER_LIGHT_SETUP
{
    S_CASCADED_SHADOW _CascadedShadow;
    vec4 _vfSkinUVParamsAndNormalBias;
    vec4 _vfShadowTextureTexelSize;
    vec4 _vfDummy_SkinFresnelF0AndF90;
    uint _uiCascadedUsed;
    float _fSSSWidth;
    float _fOffsetBias;
    float _fDummy;
};

struct S_CLUSTER_INFO
{
    mat4 _mViewToClusterView[2];
    mat4 _mClusterProjMatrix;
    mat4 _mClusterInvProjMatrix;
    vec4 _vfLeftEyeToCombinedEyeVsDeltaXZ;
    uint _uiFinestMipWidth;
    uint _uiFinestMipHeight;
    uint _uiFinestMipDepth;
    uint _uiFinestMipWidthHeight;
    float _fZSliceGeomFactor;
    float _fRcpLogZSliceGeomFactor;
    float _fDummy0;
    float _fDummy1;
    float _fNearP;
    float _fInvNearP;
    float _fFarP;
    float _fClusterCoincidentWithCamera;
};

struct S_CLUSTER_LIGHT_SETUP_INFO
{
    S_CLUSTER_LIGHT_SETUP _LightSetup;
    S_CLUSTER_INFO _ClusterInfo;
};

vec3 _2403;

layout(set = 0, binding = 24, std430) readonly buffer stc_g_rbClusterCells_Layout
{
    S_CLUSTER_CELL g_rbClusterCells[];
} _481;

layout(set = 0, binding = 25, std430) readonly buffer stc_g_rbClusterIndices_Layout
{
    uint g_rbClusterIndices[];
} _509;

layout(set = 0, binding = 54, std140) uniform dyn_CONSTANT_BUFFER_BLOCK_2
{
    S_IBL_ARRAY g_cbIBLArray;
} _538;

layout(set = 0, binding = 53, std140) uniform dyn_CONSTANT_BUFFER_BLOCK_1
{
    S_IBL_PASS g_cbIBLPass;
} _836;

layout(set = 0, binding = 52, std140) uniform dyn_CONSTANT_BUFFER_BLOCK_0
{
    S_CLUSTER_LIGHT_SETUP_INFO g_cbClusterLightSetupInfo;
} _989;

layout(set = 0, binding = 4) uniform samplerCube g_rbCubeTextures[];
layout(set = 0, binding = 5) uniform usampler2D g_tsNormalRoughness;
layout(set = 0, binding = 6) uniform sampler2D g_tsDepth;
layout(set = 0, binding = 7) uniform sampler2D g_tsGISpecular;
layout(set = 0, binding = 8) uniform sampler2D g_tsTAAFlags;
layout(set = 0, binding = 9) uniform sampler2D g_tsSceneZoneID;

layout(location = 8) in vec2 CsFrag;
layout(location = 0) out uint OutSpecularColor;

// ---------------------------------------------------------------------------------------
// DGI (Detroit Graphical Improvements): cubemap specular occlusion and contact hardening.
//
// Replacement for the game's cubemap / IBL specular pass (fragment shader 0x32EC9A05).
// main() is the game's own shader (decompiled with spirv-cross), unchanged except for the
// marked DGI steps (settings, the cubemap mip, and a step just before the result is
// packed). The occlusion part darkens the cubemap
// reflection where nearby
// geometry blocks the reflected direction: a baked cubemap knows nothing about people,
// furniture or creases, so without this their surroundings "leak" into reflections
// (bright reflections under cars, behind feet, in folds).
//
// Method (our own, after the horizon idea of GTAO / GTSO, Jimenez et al. 2016): march a few
// depth samples along the reflection's direction on screen, find how high nearby geometry
// rises above the surface in that direction (a horizon), and compare it with the
// reflection lobe (a cone whose width follows the roughness). Only geometry closer than
// Radius counts: farther things are what the cubemap itself shows.
//
// It also does cubemap contact hardening (see DgiContactRoughness below): a sharper cubemap
// mip where a surface is close to the wall it reflects.
//
// The add-on only uses this shader while Cubemap Occlusion or Contact Hardening is on;
// otherwise the game's own shader runs. Settings arrive in the RenoDX push constants
// (ShaderInjectData, 112 bytes, see shared.h) as two integers (no effects-add-on shader
// reads the PsychoV fields):
// psychov22_compression:
//   bits 0..6   occlusion strength, percent (0..100; 0 = occlusion off)
//   bits 7..13  occlusion radius in 0.05 m steps (1..100)
//   bit  14     debug view: show only the light the occlusion removes, 8x brighter
//   bits 15..21 Compare Split, percent of the width kept as the game's own look
// psychov17_hue_restore:
//   bits 0..6   contact hardening strength, percent (0..100; 0 = hardening off)
//   bit  7      debug view: show where the cubemap is sharpened (green, brighter = more)
// Both 0 = no change.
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

const int kDgiOcclusionSteps = 12;  // Dec 11 2026: was 8 (thin blockers were missed on some frames)
const float kDgiHorizonBias = 0.05;  // radians: ignores depth noise on flat surfaces
// Something more than this (times Radius) in front of the reflected ray, seen from the camera,
// is a thin object the ray passes behind (legs in front of the floor behind them): not a blocker.
const float kDgiThickness = 0.15;

float DgiDepthScale(float depth)
{
    return (_836.g_cbIBLPass._vfProjSetup.y / (depth + _836.g_cbIBLPass._vfProjSetup.x)) * _836.g_cbIBLPass._fFarPlaneZ;
}

// Clip-space xy of a texel centre (inverse of the game's CsFrag -> uv mapping).
vec2 DgiPixelToCs(vec2 pixel_centre, vec2 size)
{
    vec4 vp = _836.g_cbIBLPass._vfViewportTranslationScaling;
    return (((pixel_centre / size) - vp.xy) / vp.zw) * 2.0 - vec2(1.0);
}

vec3 DgiPositionAtPixel(ivec2 pixel, ivec2 size, mat3 cs_to_view)
{
    pixel = clamp(pixel, ivec2(0), size - ivec2(1));
    float depth = texelFetch(g_tsDepth, pixel, 0).x;
    vec2 cs = DgiPixelToCs(vec2(pixel) + vec2(0.5), vec2(size));
    return (cs_to_view * vec3(cs, 1.0)) * DgiDepthScale(depth);
}

// Fraction of the cubemap reflection lobe that nearby geometry leaves visible (1 = nothing
// blocks it). cs0 / P: this pixel in clip space / view space (the game's own values), R: the
// game's reflection direction, roughness: the game's roughness (0..1), radius: metres.
float DgiCubemapVisibility(vec2 cs0, vec3 P, vec3 R, float roughness, float radius)
{
    mat4 inv_proj = _836.g_cbIBLPass._mInvProjMatrix[_836.g_cbIBLPass._uEyeIndex];
    // The game rebuilds view positions as (inv_proj * vec4(cs, 1, 1)).xyz * scale(depth).
    mat3 cs_to_view = mat3(inv_proj[0].xyz, inv_proj[1].xyz, inv_proj[2].xyz + inv_proj[3].xyz);
    mat3 view_to_cs = inverse(cs_to_view);
    ivec2 size = textureSize(g_tsDepth, 0);
    vec2 size_f = vec2(size);
    vec4 vp = _836.g_cbIBLPass._vfViewportTranslationScaling;

    vec3 V = normalize(-P);
    float rv = dot(R, V);
    vec3 r_perp = R - V * rv;
    float r_perp_len = length(r_perp);
    // A reflection pointing (almost) straight back at the camera cannot be blocked by what
    // the camera sees.
    if (r_perp_len < 0.02) return 1.0;
    vec3 T = r_perp / r_perp_len;

    // Geometric surface normal from depth (the shading normal includes normal maps; using
    // it as the "ground" would make bumpy floors occlude themselves). For each axis the
    // neighbour with the smaller depth step is used, so edges do not bend the normal.
    ivec2 p0 = ivec2(gl_FragCoord.xy);
    vec3 pc = DgiPositionAtPixel(p0, size, cs_to_view);
    vec3 pl = DgiPositionAtPixel(p0 + ivec2(-1, 0), size, cs_to_view);
    vec3 pr = DgiPositionAtPixel(p0 + ivec2(1, 0), size, cs_to_view);
    vec3 pd = DgiPositionAtPixel(p0 + ivec2(0, -1), size, cs_to_view);
    vec3 pu = DgiPositionAtPixel(p0 + ivec2(0, 1), size, cs_to_view);
    vec3 dx = (abs(pr.z - pc.z) < abs(pc.z - pl.z)) ? (pr - pc) : (pc - pl);
    vec3 dy = (abs(pu.z - pc.z) < abs(pc.z - pd.z)) ? (pu - pc) : (pc - pd);
    vec3 ng = cross(dx, dy);
    float ng_len = length(ng);
    if (ng_len < 1e-12) return 1.0;
    ng /= ng_len;
    if (dot(ng, V) < 0.0) ng = -ng;

    // Work in the plane through the camera that holds V and R (the "slice"); every depth
    // sample along R's direction on screen lies in it. Angles are measured from V towards
    // R's side.
    vec3 slice_normal = cross(V, T);
    vec3 L = cross(slice_normal, ng);  // the surface's own direction within the slice
    float l_len = length(L);
    if (l_len < 1e-3) return 1.0;
    L /= l_len;
    if (dot(L, T) < 0.0) L = -L;
    float theta_surface = atan(dot(L, T), dot(L, V));
    float theta_reflect = atan(r_perp_len, rv);
    float rise_reflect = theta_surface - theta_reflect;  // the reflection's height above the surface

    // Reflection lobe as a cone: GGX alpha = roughness^2, reflected lobe about twice as wide.
    float a2 = roughness * roughness;
    float cone = clamp(2.0 * atan(a2), 0.05, 1.2);
    float lobe_low = max(rise_reflect - cone, 0.0);
    float lobe_high = rise_reflect + cone;
    if (lobe_high <= 1e-3) return 1.0;

    // Screen-space segment from this pixel towards P + R * radius (kept in front of the camera).
    float march = radius;
    if (R.z > 1e-4) march = min(march, 0.9 * (-P.z) / R.z);
    vec3 q0 = view_to_cs * P;
    vec3 q1 = view_to_cs * (P + R * march);
    if (q1.z * q0.z <= 0.0 || abs(q1.z) < 1e-6) return 1.0;
    vec2 delta = (q1.xy / q1.z) - cs0;
    float delta_len = length(delta);
    const float kMaxScreenLength = 0.5;  // clip-space units: a quarter of the screen width
    float delta_scale = 1.0;
    if (delta_len > kMaxScreenLength) delta_scale = kMaxScreenLength / delta_len;
    delta *= delta_scale;
    float length_px = length(delta * 0.5 * abs(vp.zw) * size_f);
    if (length_px < 2.0) return 1.0;

    // Interleaved gradient noise per pixel, the same every frame (Dec 11 2026, the author: "cubemap
    // occlusion is causing strange flickering shadows" on a dark wall behind a sculpture's thin
    // branches): moved each frame by the game's noise offset, a sample landed on a thin branch on
    // some frames and missed it on others, and DLSS cannot steady that (the pattern does not
    // follow its jitter). A fixed pattern with more steps keeps each pixel's answer steady.
    vec2 noise_px = gl_FragCoord.xy;
    float noise = fract(52.9829189 * fract(dot(noise_px, vec2(0.06711056, 0.00583715))));
    float min_t = 1.5 / length_px;

    float horizon = 0.0;  // highest rise above the surface, weighted by distance
    for (int i = 0; i < kDgiOcclusionSteps; ++i)
    {
        float f = (float(i) + noise) / float(kDgiOcclusionSteps);
        float t = max(f * f, min_t);  // denser near the pixel, where contact matters most
        vec2 cs = cs0 + delta * t;
        if (any(greaterThan(abs(cs), vec2(1.0)))) break;
        vec2 uv = ((cs * 0.5) + vec2(0.5)) * vp.zw + vp.xy;
        ivec2 pixel = clamp(ivec2(uv * size_f), ivec2(0), size - ivec2(1));
        if (pixel == p0) continue;
        // Rebuild the sample at its texel centre, where its depth belongs: an off-centre
        // position would lift flat ground by up to half a texel and make it occlude itself.
        float depth = texelFetch(g_tsDepth, pixel, 0).x;
        vec2 cs_texel = DgiPixelToCs(vec2(pixel) + vec2(0.5), size_f);
        vec3 texel_dir = cs_to_view * vec3(cs_texel, 1.0);
        vec3 S = texel_dir * DgiDepthScale(depth);
        // Where the reflected ray is at this point of the screen (1/scale is linear on screen).
        float ray_scale = 1.0 / mix(1.0 / q0.z, 1.0 / q1.z, t * delta_scale);
        if (length(S) < length(texel_dir * ray_scale) - kDgiThickness * radius) continue;
        vec3 D = S - P;
        // Thin-occluder heuristic: separation towards the camera counts double, so a person
        // standing in front of a surface does not darken a halo around them.
        float toward_camera = max(dot(D, V), 0.0);
        float dist = length(D + V * toward_camera);
        float weight = clamp((radius - dist) / (0.5 * radius), 0.0, 1.0);
        if (weight <= 0.0) continue;
        float theta = atan(max(dot(D, T), 0.0), dot(D, V));
        horizon = max(horizon, (theta_surface - theta - kDgiHorizonBias) * weight);
    }

    float occluded = clamp((horizon - lobe_low) / max(lobe_high - lobe_low, 1e-3), 0.0, 1.0);
    return 1.0 - occluded;
}

// Contact hardening: the roughness to choose the cubemap mip with.
//
// A cubemap mip is blurred as seen from the point where the cubemap was taken (the origin
// of the probe's local space; the game's box projection looks up the direction from there
// to where the reflected ray meets the probe's box). The real reflection is seen from the
// surface instead. A blur of angle w seen from the probe covers w * to_probe on the wall;
// seen from the surface, the same patch of wall would only need w * to_surface. So where a
// surface is closer to the wall than the probe is, its reflection should be sharper.
//
// Our own version of the distance-based roughness idea from "Moving Frostbite to PBR"
// (Lagarde & de Rousiers, SIGGRAPH 2014), written for this shader: the GGX blur angle grows
// with alpha = roughness^2, so scaling alpha by to_surface / to_probe gives the same
// patch of wall, which is roughness * sqrt(ratio). The ratio is capped at 1 (never blurrier
// than the game), and the effect fades out exactly as the game fades out its box projection
// (smoothstep 0.2..0.6 of roughness): where the game treats the room as infinitely far
// away, distance means nothing.
//
// roughness: the game's (0..1, the cubemap mip is roughness * max mip). ls_position: the
// shaded point in the probe's local space. ls_dir: the normalized reflection direction in
// that space. hit_t: the game's distance along ls_dir to the box. strength: 0..1.
// box_min / box_max: the probe's box in local space.
float DgiContactRoughness(float roughness, vec3 ls_position, vec3 ls_dir, float hit_t, float strength,
                          vec3 box_min, vec3 box_max)
{
    float parallax = 1.0 - smoothstep(0.2, 0.6, roughness);  // same blend as the game's lookup
    float amount = parallax * strength;
    if (amount <= 0.0 || roughness <= 0.0) return roughness;
    // A probe can light points outside its own box (its fade-out area is larger). There the
    // ray does not leave the box in front of the point (hit_t <= 0), and the ratio below
    // would be 0: the sharpest mip, a mirror. Keep the game's blur there.
    if (!(hit_t > 0.0) || any(lessThan(ls_position, box_min)) || any(greaterThan(ls_position, box_max)))
        return roughness;
    float to_surface = max(hit_t, 0.0);
    float to_probe = length(ls_position + ls_dir * to_surface);
    if (to_probe < 1e-3) return roughness;
    float ratio = clamp(to_surface / to_probe, 0.0, 1.0);
    return mix(roughness, roughness * sqrt(ratio), amount);
}
// ------------------------------------------------------------------------- end of DGI part


void main()
{
    mat4 _2015[2];
    for (;;)
    {
        vec2 _1298 = (((CsFrag * 0.5) + vec2(0.5)) * _836.g_cbIBLPass._vfViewportTranslationScaling.zw) + _836.g_cbIBLPass._vfViewportTranslationScaling.xy;
        vec4 _871 = texture(g_tsGISpecular, _1298);
        OutSpecularColor = 0u;
        bool _876 = _871.x > 0.0;
        bool _883;
        if (!_876)
        {
            _883 = _871.y > 0.0;
        }
        else
        {
            _883 = _876;
        }
        bool _890;
        if (!_883)
        {
            _890 = _871.z > 0.0;
        }
        else
        {
            _890 = _883;
        }
        bool _897;
        if (_890)
        {
            _897 = _836.g_cbIBLPass._uDebugDisplay != 1u;
        }
        else
        {
            _897 = _890;
        }
        if (_897)
        {
            if ((int(texture(g_tsTAAFlags, _1298).x * 255.0) & 128) == 0)
            {
                break;
            }
            vec4 _1305 = texture(g_tsDepth, _1298);
            float _949 = _871.w;
            ivec2 _955 = ivec2(gl_FragCoord.xy);
            uvec4 _1329 = texelFetch(g_tsNormalRoughness, _955, 0);
            uint _1330 = _1329.x;
            vec3 _1363 = vec3((vec2(float((_1330 >> uint(0)) & 32767u) * 3.0518509447574615478515625e-05, float((_1330 >> uint(15)) & 32767u) * 3.0518509447574615478515625e-05) * 3.55539989471435546875) - vec2(1.777699947357177734375), 1.0);
            float _1367 = 2.0 / dot(_1363, _1363);
            vec2 _1371 = _1363.xy * _1367;
            vec3 _1373 = vec3(_1371.x, _1371.y, _2403.z);
            _1373.z = _1367 - 1.0;
            vec3 _975 = (_836.g_cbIBLPass._mInvProjMatrix[_836.g_cbIBLPass._uEyeIndex] * vec4(CsFrag, 1.0, 1.0)).xyz * ((_836.g_cbIBLPass._vfProjSetup.y / (_1305.x + _836.g_cbIBLPass._vfProjSetup.x)) * _836.g_cbIBLPass._fFarPlaneZ);
            vec4 _1389 = vec4(_975, 1.0);
            vec4 _1390 = _989.g_cbClusterLightSetupInfo._ClusterInfo._mClusterProjMatrix * _1389;
            vec3 _1396 = _1390.xyz / vec3(_1390.w);
            uint _1080 = uint((clamp(int(float(_989.g_cbClusterLightSetupInfo._ClusterInfo._uiFinestMipWidth) * ((_1396.x * 0.5) + 0.5)), 0, int(_989.g_cbClusterLightSetupInfo._ClusterInfo._uiFinestMipWidth - 1u)) + (clamp(int(float(_989.g_cbClusterLightSetupInfo._ClusterInfo._uiFinestMipHeight) * ((_1396.y * 0.5) + 0.5)), 0, int(_989.g_cbClusterLightSetupInfo._ClusterInfo._uiFinestMipHeight - 1u)) * int(_989.g_cbClusterLightSetupInfo._ClusterInfo._uiFinestMipWidth))) + (clamp(int(log((-_975.z) * _989.g_cbClusterLightSetupInfo._ClusterInfo._fInvNearP) * _989.g_cbClusterLightSetupInfo._ClusterInfo._fRcpLogZSliceGeomFactor), 0, int(_989.g_cbClusterLightSetupInfo._ClusterInfo._uiFinestMipDepth - 1u)) * int(_989.g_cbClusterLightSetupInfo._ClusterInfo._uiFinestMipWidthHeight))) * 3u;
            vec3 _1085 = normalize(-_975);
            vec3 _1098 = normalize((_1373 * (2.0 * clamp(dot(_1373, _1085), 0.0, 1.0))) - _1085);
            // DGI: settings (see the comments above DgiCubemapVisibility / DgiContactRoughness).
            uint dgi_code = uint(max(dgi_push.shader_injection.psychov22_compression, 0.0));
            uint dgi_hard_code = uint(max(dgi_push.shader_injection.psychov17_hue_restore, 0.0));
            float dgi_split = float((dgi_code >> 15u) & 0x7Fu) * 0.01;
            bool dgi_game_side = dgi_split > 0.0 && ((CsFrag.x * 0.5) + 0.5) < dgi_split;
            float dgi_harden = dgi_game_side ? 0.0 : float(dgi_hard_code & 0x7Fu) * 0.01;
            bool dgi_harden_debug = ((dgi_hard_code >> 7u) & 1u) != 0u;
            float dgi_sharpened_mips = 0.0;  // weighted like the probes' light (debug view)
            uint _1113 = uint((texelFetch(g_tsSceneZoneID, _955, 0).x * 255.0) + 0.100000001490116119384765625);
            uint _1131 = uint(1 << int(_1113));
            int _2675;
            vec3 _2681;
            float _2689;
            vec3 _2714;
            uint _1487;
            for (;;)
            {
                uint _1482 = _1080 + 1u;
                _1487 = _481.g_rbClusterCells[_1482].LightFirstIndex;
                _2689 = 1.0;
                _2681 = vec3(0.0);
                _2675 = int(_481.g_rbClusterCells[_1482].LightCount) - 1;
                bool _2700;
                vec3 _2710;
                vec3 _2715;
                int _2774;
                vec3 _2781;
                float _2787;
                for (;;)
                {
                    if (_2675 >= 0)
                    {
                        int _1505 = int(_1487) + _2675;
                        uint _1509 = subgroupMax(_509.g_rbClusterIndices[_1505]);
                        if (_509.g_rbClusterIndices[_1505] == _1509)
                        {
                            _2015[0] = _538.g_cbIBLArray._aArray[_1509]._mVsToLs[0];
                            _2015[1] = _538.g_cbIBLArray._aArray[_1509]._mVsToLs[1];
                            uint _1546 = uint(_538.g_cbIBLArray._aArray[_1509]._vfExtentSceneZone.w);
                            bool _1552 = (_1113 >= 32u) || (_1546 == 0u);
                            bool _1561;
                            if (!_1552)
                            {
                                _1561 = (_1131 & _1546) != 0u;
                            }
                            else
                            {
                                _1561 = _1552;
                            }
                            vec3 _2782;
                            float _2788;
                            if (_1561)
                            {
                                vec3 _1583 = (_2015[_836.g_cbIBLPass._uEyeIndex] * _1389).xyz;
                                vec3 _1592 = smoothstep(vec3(_538.g_cbIBLArray._aArray[_1509]._vfParameters.x), vec3(1.0), abs(_1583 / _538.g_cbIBLArray._aArray[_1509]._vfExtentSceneZone.xyz));
                                float _1603 = ((1.0 - _1592.x) * (1.0 - _1592.z)) * (1.0 - _1592.y);
                                vec3 _2783;
                                float _2789;
                                if (_1603 > 0.0)
                                {
                                    vec3 _1626 = mat3(_2015[_836.g_cbIBLPass._uEyeIndex][0].xyz, _2015[_836.g_cbIBLPass._uEyeIndex][1].xyz, _2015[_836.g_cbIBLPass._uEyeIndex][2].xyz) * _1098;
                                    vec3 _1628 = normalize(_1626);
                                    vec3 _1750 = max((_538.g_cbIBLArray._aArray[_1509]._vfLsBoxMax.xyz - _1583) / _1628, (_538.g_cbIBLArray._aArray[_1509]._vfLsBoxMin.xyz - _1583) / _1628);
                                    vec3 _1648 = mix(normalize(_1583 + (_1628 * min(min(_1750.x, _1750.y), _1750.z))), _1626, vec3(smoothstep(0.20000000298023223876953125, 0.60000002384185791015625, _949)));
                                    vec3 _2676;
                                    if ((_538.g_cbIBLArray._aArray[_1509]._vfParameters.z > 0.0) == false)
                                    {
                                        _2676 = mat3(_538.g_cbIBLArray._aArray[_1509]._mLsToWs[0].xyz, _538.g_cbIBLArray._aArray[_1509]._mLsToWs[1].xyz, _538.g_cbIBLArray._aArray[_1509]._mLsToWs[2].xyz) * _1648;
                                    }
                                    else
                                    {
                                        _2676 = _1648;
                                    }
                                    vec3 _2368 = _2676;
                                    _2368.y = -_2676.y;
                                    // DGI: contact hardening picks a sharper mip near the reflected wall.
                                    float dgi_mip_roughness = _949;
                                    if (dgi_harden > 0.0)
                                    {
                                        dgi_mip_roughness = DgiContactRoughness(_949, _1583, _1628, min(min(_1750.x, _1750.y), _1750.z), dgi_harden,
                                                                                _538.g_cbIBLArray._aArray[_1509]._vfLsBoxMin.xyz,
                                                                                _538.g_cbIBLArray._aArray[_1509]._vfLsBoxMax.xyz);
                                    }
                                    float _1672 = mix(0.0, _538.g_cbIBLArray._aArray[_1509]._vfParameters.y, dgi_mip_roughness);
                                    vec3 _1680 = textureLod(g_rbCubeTextures[_538.g_cbIBLArray._aArray[_1509]._uiSpecular0TextureIndex], _2368, _1672).xyz;
                                    vec3 _2677;
                                    if (_538.g_cbIBLArray._aArray[_1509]._fUVSpecularBlend != 0.0)
                                    {
                                        _2677 = mix(_1680, textureLod(g_rbCubeTextures[_538.g_cbIBLArray._aArray[_1509]._uiSpecular1TextureIndex], _2368, _1672).xyz, vec3(_538.g_cbIBLArray._aArray[_1509]._fUVSpecularBlend));
                                    }
                                    else
                                    {
                                        _2677 = _1680;
                                    }
                                    vec3 _1798 = _2681 + ((_2677 * _538.g_cbIBLArray._aArray[_1509]._vfParameters.w) * (_2689 * _1603));
                                    dgi_sharpened_mips += (_949 - dgi_mip_roughness) * _538.g_cbIBLArray._aArray[_1509]._vfParameters.y * (_2689 * _1603);
                                    float _1805 = _2689 * (1.0 - _1603);
                                    if (_1805 < 9.9999997473787516355514526367188e-05)
                                    {
                                        _2715 = _1798;
                                        _2710 = _1798;
                                        _2700 = true;
                                        break;
                                    }
                                    _2789 = _1805;
                                    _2783 = _1798;
                                }
                                else
                                {
                                    _2789 = _2689;
                                    _2783 = _2681;
                                }
                                _2788 = _2789;
                                _2782 = _2783;
                            }
                            else
                            {
                                _2788 = _2689;
                                _2782 = _2681;
                            }
                            _2787 = _2788;
                            _2781 = _2782;
                            _2774 = _2675 - 1;
                        }
                        else
                        {
                            _2787 = _2689;
                            _2781 = _2681;
                            _2774 = _2675;
                        }
                        _2689 = _2787;
                        _2681 = _2781;
                        _2675 = _2774;
                        continue;
                    }
                    else
                    {
                        _2715 = _2403;
                        _2710 = _2681;
                        _2700 = false;
                        break;
                    }
                }
                if (_2700)
                {
                    _2714 = _2715;
                    break;
                }
                _2714 = _2710;
                break;
            }
            vec3 _1824 = max(vec3(0.0), _2714);
            // DGI: cubemap specular occlusion (see DgiCubemapVisibility).
            if (dgi_code != 0u && max(max(_1824.x, _1824.y), _1824.z) > 0.0)
            {
                float dgi_strength = float(dgi_code & 0x7Fu) * 0.01;
                float dgi_radius = float((dgi_code >> 7u) & 0x7Fu) * 0.05;
                bool dgi_debug = ((dgi_code >> 14u) & 1u) != 0u;
                float dgi_keep = 1.0;
                if (!dgi_game_side && dgi_strength > 0.0 && dgi_radius > 0.0)
                {
                    float dgi_visible = DgiCubemapVisibility(CsFrag, _975, _1098, _949, dgi_radius);
                    if (!(dgi_visible >= 0.0)) dgi_visible = 1.0;  // NaN guard: never pack a NaN
                    dgi_keep = mix(1.0, dgi_visible, dgi_strength);
                }
                _1824 = dgi_debug ? _1824 * ((1.0 - dgi_keep) * 8.0) : _1824 * dgi_keep;
            }
            // DGI: contact hardening debug view: the cubemap light, green and 8x brighter,
            // scaled by how many mips sharper it was picked (full at 2 mips). Black = unchanged.
            if (dgi_harden_debug)
            {
                float dgi_light = dot(_1824, vec3(0.2126, 0.7152, 0.0722));
                float dgi_amount = clamp(dgi_sharpened_mips * 0.5, 0.0, 1.0);
                _1824 = vec3(0.25, 1.0, 0.25) * (dgi_light * 8.0 * dgi_amount);
            }
            float _1826 = _1824.x;
            float _1828 = _1824.y;
            float _1831 = _1824.z;
            int _1837 = max(931135488, (floatBitsToInt(max(max(_1826, _1828), _1831)) & 2139095040));
            float _1842 = uintBitsToFloat(uint(_1837 + 125829120));
            OutSpecularColor = uint((((floatBitsToInt(uintBitsToFloat(uint(floatBitsToInt(_1826) & (-32768))) + _1842) | (floatBitsToInt(uintBitsToFloat(uint(floatBitsToInt(_1828) & (-32768))) + _1842) << 9)) & 262143) | (floatBitsToInt(uintBitsToFloat(uint(floatBitsToInt(_1831) & (-32768))) + _1842) << 18)) | ((_1837 + (-931135488)) << 4));
        }
        break;
    }
}

