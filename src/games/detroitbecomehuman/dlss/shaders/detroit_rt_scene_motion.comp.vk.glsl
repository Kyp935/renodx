#version 460

// Detroit RTAO history (research builds only, DETROIT_RT_POC; Dec 2): the game's motion vectors of this frame,
// copied at its SSR pass into the scene slot filled this frame (set 2 binding 10, rt_poc.cpp SceneSlot::motion).
// The RTAO history pass of the NEXT frame reads them (it traces this slot as the last finished scene): the game
// draws its motion vectors only after the async-compute AO pass has started (RTAO probe 4, Dec 2: in 100 % of
// frames), so the AO pass can only have the previous frame's.
//
// Stored as half2 per texel at the motion-vector image's size (halved until it fits kMaxTexels), in the SSR
// pass's uv units: previous uv = uv - motion (detroit_rt_reflect.glsli: hit_uv - BaseMotionVectors x
// _vInputViewportInvScale, sampled at the input viewport's scale and bias). Header: width, height, valid (the
// game's _iHandleMotion), 0.
//
// SPDX-License-Identifier: MIT

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

// The game's SSR constants (detroit_rt_common.glsli sCB).
struct sCB {
  mat4 _mProjection[2];
  mat4 _mPrevProjection[2];
  mat4 _mInvProjection[2];
  mat4 _mInvPrevProjection[2];
  mat4 _mVsPosToPrevVsPos[2];
  mat4 _mVsPosToPrevCsPos[2];
  vec4 _vProjSetup;
  vec4 _vInputViewportScaleBias;
  vec2 _vInputViewportInvScale;
  ivec2 _iInputViewportOrigin;
  ivec2 _iInputViewportSize;
  vec2 _fInputTexelSize;
  uvec2 _uiOutputViewportSize;
  vec2 _fOutputViewportInverseSize;
  float _fNearPlaneZ;
  float _fMaxDistance;
  int _iEnableSSR;
  float _fPowSSRRoughness;
  float _fMinExposure;
  int _iFrameIndex;
  ivec2 _iMousePos;
  ivec4 _iScaleNeo4k;
  float _fFarPlaneZ;
  int _iTopFringe;
  int _iTopFringeTransitionDist;
  float _fInvTopFringeTransitionDist;
  int _iSideFringe;
  int _iSideFringeTransitionDist;
  float _fInvSideFringeTransitionDist;
  int _iVisualizeFringe;
  int _iHandleMotion;
  int _iDisplaySSROnly;
  int _iDisplaySSRAlpha;
  float _fBlurFactor;
  int _iAllowOriginJitter;
  int _iAllowGGXJitter;
  float _fBlendReflectedScreenTop_Scale;
  float _fBlendReflectedScreenTop_Bias;
  float _fHaltonX_GGX;
  float _fHaltonY_GGX;
  float _fHaltonX_JitterStart;
  int _iCheckerBoarded;
  float _fUpscalingFactor;
  float _fUpscalingInvFactor;
  uint _uEyeIndex;
  float _fRaySizeFactor;
  float _fCoderTest0;
  float _fCoderTest1;
  float _fCoderTest2;
  float _fCoderTest3;
};
layout(set = 0, binding = 52, std140) uniform stc_CONSTANT_BUFFER_BLOCK_0 {
  sCB CB0;
} cbuf;
#define CB cbuf.CB0

layout(set = 0, binding = 10) uniform sampler2D BaseMotionVectors;

const uint kMaxTexels = 1u << 21u;  // rt_poc.cpp kMotionMaxTexels
layout(set = 2, binding = 10, std430) writeonly buffer RtMotion {
  uvec4 header;
  uint packed_motion[];
} motion;

void main() {
  ivec2 size = textureSize(BaseMotionVectors, 0);
  while (size.x * size.y > int(kMaxTexels)) size = max(size / 2, ivec2(1));
  const ivec2 p = ivec2(gl_GlobalInvocationID.xy);
  if (p == ivec2(0)) motion.header = uvec4(uvec2(size), CB._iHandleMotion != 0 ? 1u : 0u, 0u);
  if (any(greaterThanEqual(p, size))) return;
  const vec2 uv = (vec2(p) + 0.5) / vec2(size);
  const vec2 sample_uv = fma(uv, CB._vInputViewportScaleBias.xy, CB._vInputViewportScaleBias.zw);
  vec2 mv = textureLod(BaseMotionVectors, sample_uv, 0.0).xy * CB._vInputViewportInvScale;
  if (any(isnan(mv)) || any(isinf(mv))) mv = vec2(0.0);
  motion.packed_motion[uint(p.y) * uint(size.x) + uint(p.x)] = packHalf2x16(mv);
}
