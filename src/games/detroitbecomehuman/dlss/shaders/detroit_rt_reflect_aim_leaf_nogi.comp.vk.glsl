#version 460
#extension GL_EXT_ray_query : require
#extension GL_EXT_nonuniform_qualifier : require
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_GOOGLE_include_directive : require

// No-GI variant (RT_NO_GAME_GI). Detroit RT reflections with see-through leaves (Dec 8 2026; DETROIT_RT_POC, RtPocLeaves=1): the ray-traced
// reflection pass with cubemap aiming (set 3 = the game's cubemap pass's set 0), whose rays skip the cut-out parts of alpha-tested objects (leaves, fences) as the game's own
// shaders do. Set 4 is the game's bindless set. The body is in detroit_rt_reflect.glsli.
//
// SPDX-License-Identifier: MIT

#define RT_AIM 1
#define RT_LEAF_ALPHA 1
#define RT_NO_GAME_GI 1  // Dec 10 2026: for the game's bindless layouts without its GI bindings
#include "detroit_rt_reflect.glsli"
