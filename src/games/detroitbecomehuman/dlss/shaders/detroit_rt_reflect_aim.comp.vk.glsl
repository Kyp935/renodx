#version 460
#extension GL_EXT_ray_query : require
#extension GL_EXT_nonuniform_qualifier : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_GOOGLE_include_directive : require

// Detroit RT reflections (research only; DETROIT_RT_POC, RtPoc=4, RtPocAim=1): the ray-traced
// reflection pass with cubemap aiming (set 3 = the game's cubemap pass's set 0). The body is in
// detroit_rt_reflect.glsli.
//
// SPDX-License-Identifier: MIT

#define RT_AIM 1
#include "detroit_rt_reflect.glsli"
