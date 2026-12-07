#version 450
#extension GL_EXT_samplerless_texture_functions : require
#include "../shared.h"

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
layout(local_size_x = 4, local_size_y = 4, local_size_z = 1) in;

struct POST_PROCESSING_BLOOM_BRIGHT_PASS_CONSTANT_BUFFER
{
    vec4 _vfBloomParams;
    ivec4 _vuViewportIn;
    ivec4 _vuViewportOut;
    vec4 _vfPixelOutToPixelInScaleBias;
};

layout(set = 0, binding = 52, std140) uniform dyn_CONSTANT_BUFFER_BLOCK_0
{
    POST_PROCESSING_BLOOM_BRIGHT_PASS_CONSTANT_BUFFER g_cbBloom;
} _111;

layout(set = 0, binding = 0) uniform sampler2D diffuseMap;
layout(set = 0, binding = 1) uniform sampler2D avgLumMap;
layout(set = 0, binding = 16, rgba16f) uniform writeonly image2D OutputTex;

void main()
{
    vec3 vfBufferedColors[4];
    for (;;)
    {
        float _198 = max(_111.g_cbBloom._vfBloomParams.x, texelFetch(avgLumMap, ivec2(0), 0).y);
        float dgiThresholdScale = DgiBloomScale(9u, 0x7Fu);
        float dgiThreshold = dgiThresholdScale == 1.0 ? _111.g_cbBloom._vfBloomParams.y : max(_111.g_cbBloom._vfBloomParams.y * dgiThresholdScale, 1e-4);
        ivec2 _206 = ivec2(gl_GlobalInvocationID.xy);
        bool _215 = _206.x >= _111.g_cbBloom._vuViewportOut.z;
        bool _225;
        if (!_215)
        {
            _225 = _206.y >= _111.g_cbBloom._vuViewportOut.w;
        }
        else
        {
            _225 = _215;
        }
        if (_225)
        {
            break;
        }
        ivec2 _233 = _206 + _111.g_cbBloom._vuViewportOut.xy;
        ivec2 _243 = max(_111.g_cbBloom._vuViewportIn.xy, ivec2((vec2(_233) * _111.g_cbBloom._vfPixelOutToPixelInScaleBias.xy) + _111.g_cbBloom._vfPixelOutToPixelInScaleBias.zw));
        ivec2 _260 = min((_111.g_cbBloom._vuViewportIn.xy + _111.g_cbBloom._vuViewportIn.zw), ivec2(ceil((vec2(_233 + ivec2(1)) * _111.g_cbBloom._vfPixelOutToPixelInScaleBias.xy) + _111.g_cbBloom._vfPixelOutToPixelInScaleBias.zw)));
        int _269 = _260.x - _243.x;
        float _270 = float(_269);
        float _485 = 1.0 / _270;
        int _289 = (((_260.y - _243.y) * _269) + 1) / 2;
        int _591;
        vec3 _593;
        float _594;
        _594 = 0.0;
        _593 = vec3(0.0);
        _591 = 0;
        vec3 _599;
        float _601;
        for (; _591 < _289; _594 = _601, _593 = _599, _591 += 4)
        {
            for (int _595 = 0; _595 < 4; )
            {
                int _311 = 2 * (_591 + _595);
                float _319 = float(_311) * _485;
                vec2 _504 = vec2(uvec2(textureSize(diffuseMap, 0)));
                vfBufferedColors[_595] = textureLod(diffuseMap, (min(vec2(ivec2(_311 - int(_270 * floor(_319)), int(_319)) + _243) + vec2(0.5, 0.0), vec2(_111.g_cbBloom._vuViewportIn.zw - ivec2(1))) + vec2(0.5)) * vec2(1.0 / _504.x, 1.0 / _504.y), 0.0).xyz;
                _595++;
                continue;
            }
            _601 = _594;
            _599 = _593;
            for (int _596 = 0; _596 < 4; )
            {
                int _364 = 2 * (_591 + _596);
                float _372 = float(_364) * _485;
                ivec2 _387 = ivec2(_364 - int(_270 * floor(_372)), int(_372)) + _243;
                int _390 = _387.x;
                int _393 = _387.y;
                vec2 _415 = min(vec2(_260), vec2(float(_390 + 2), float(_393 + 1))) - max(vec2(_243), vec2(float(_390), float(_393)));
                float _527 = max(0.0, _415.x) * max(0.0, _415.y);
                vec3 _539 = vfBufferedColors[_596] * _198;
                float _546 = max(dot(_539, vec3(0.2125999927520751953125, 0.715200006961822509765625, 0.072200000286102294921875)), dgiThreshold);
                vec3 _560 = vec3(clamp((_546 - dgiThreshold) * _111.g_cbBloom._vfBloomParams.z, 0.0, 1.0) / _546) * _539;
                _601 += _527;
                _599 += (mix(vec3(dot(_560, vec3(0.29890000820159912109375, 0.58700001239776611328125, 0.114000000059604644775390625))), _560, _111.g_cbBloom._vfBloomParams.www) * _527);
                _596++;
                continue;
            }
        }
        imageStore(OutputTex, _233, vec4(_593 / vec3(_594), 1.0));
        break;
    }
}

