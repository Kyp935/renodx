#version 450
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
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

struct POST_PROCESSING_BLOOM_WITH_SUMMED_AREA_TABLE_CONSTANT_BUFFER
{
    vec4 _vfFragCoordToBloomSATUV;
    vec4 _vfMaxFragCoordAndUV;
    vec4 _vfBloomColor;
    vec2 _vfBloomRadius;
    int _iPadding0;
    int _iPadding1;
};

layout(set = 0, binding = 52, std140) uniform dyn_CONSTANT_BUFFER_BLOCK_0
{
    POST_PROCESSING_BLOOM_WITH_SUMMED_AREA_TABLE_CONSTANT_BUFFER g_cbBloom;
} _42;

layout(set = 0, binding = 0) uniform sampler2D SumAreaTable;
layout(set = 0, binding = 16, rgba16f) uniform writeonly image2D OutputTex;

void main()
{
    for (;;)
    {
        ivec2 _67 = ivec2(gl_GlobalInvocationID.xy);
        bool _77 = float(_67.x) >= _42.g_cbBloom._vfMaxFragCoordAndUV.x;
        bool _88;
        if (!_77)
        {
            _88 = float(_67.y) >= _42.g_cbBloom._vfMaxFragCoordAndUV.y;
        }
        else
        {
            _88 = _77;
        }
        if (_88)
        {
            break;
        }
        vec2 _98 = vec2(uvec2(textureSize(SumAreaTable, 0)));
        vec2 _101 = vec2(_67);
        vec2 dgiBloomRadius = _42.g_cbBloom._vfBloomRadius * DgiBloomScale(16u, 0xFFu);
        vec2 _114 = clamp((_42.g_cbBloom._vfFragCoordToBloomSATUV.xy * (_101 - dgiBloomRadius)) + _42.g_cbBloom._vfFragCoordToBloomSATUV.zw, vec2(0.0), _42.g_cbBloom._vfMaxFragCoordAndUV.zw);
        vec2 _126 = clamp((_42.g_cbBloom._vfFragCoordToBloomSATUV.xy * (_101 + dgiBloomRadius)) + _42.g_cbBloom._vfFragCoordToBloomSATUV.zw, vec2(0.0), _42.g_cbBloom._vfMaxFragCoordAndUV.zw);
        float _136 = _126.x;
        float _138 = _114.y;
        float _145 = _114.x;
        float _147 = _126.y;
        float _181 = (((_136 - _145) * (_147 - _138)) * _98.x) * _98.y;
        vec3 _265;
        if (_181 > 1.0)
        {
            _265 = (_42.g_cbBloom._vfBloomColor.xyz * (((textureLod(SumAreaTable, _114, 0.0).xyz - textureLod(SumAreaTable, vec2(_136, _138), 0.0).xyz) - textureLod(SumAreaTable, vec2(_145, _147), 0.0).xyz) + textureLod(SumAreaTable, _126, 0.0).xyz)) / vec3(_181);
        }
        else
        {
            _265 = vec3(0.0);
        }
        imageStore(OutputTex, _67, vec4(_265, 1.0));
        break;
    }
}

