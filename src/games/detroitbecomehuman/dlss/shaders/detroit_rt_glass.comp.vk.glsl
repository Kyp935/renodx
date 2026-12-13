#version 460
#extension GL_EXT_ray_query : require
#extension GL_EXT_nonuniform_qualifier : require
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_GOOGLE_include_directive : require

// Detroit RT reflections on glass (research only; DETROIT_RT_POC, Dec 8 2026, roadmap C1; RtPocGlass): the glass pass
// for set layouts without the game's fog volume binding. The body and the method are in detroit_rt_glass.glsli.
//
// SPDX-License-Identifier: MIT

#include "detroit_rt_glass.glsli"
