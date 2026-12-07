/*
 * SPDX-License-Identifier: MIT
 *
 * AMD FidelityFX Super Resolution backend for the Detroit temporal integration.
 *
 * The Detroit layer drives its temporal upscaler through
 * renodx::utils::dlss::vulkan::NgxDispatchTable. These functions implement
 * that table with the AMD FidelityFX API (ffx_api, Vulkan backend), so the
 * existing TAA capture/adapter path feeds FSR instead of NVIDIA NGX/DLSS.
 *
 * NGX handle/parameter pointers handed back to the caller are opaque objects
 * owned by this backend; the caller never dereferences them.
 */

#pragma once

#include <vulkan/vulkan.h>

#include <nvsdk_ngx_helpers_vk.h>

#include <string>

#include "utils/dlss/ngx_vulkan.hpp"

namespace renodx::games::detroitbecomehuman::dlss::fsr {

NVSDK_NGX_Result InitializeProject(
    void* context,
    const char* project_id,
    NVSDK_NGX_EngineType engine_type,
    const char* engine_version,
    const wchar_t* application_data_path,
    VkInstance instance,
    VkPhysicalDevice physical_device,
    VkDevice device,
    PFN_vkGetInstanceProcAddr get_instance_proc_addr,
    PFN_vkGetDeviceProcAddr get_device_proc_addr,
    const NVSDK_NGX_FeatureCommonInfo* feature_info,
    NVSDK_NGX_Version sdk_version);

NVSDK_NGX_Result GetCapabilityParameters(
    void* context, NVSDK_NGX_Parameter** parameters);

NVSDK_NGX_Result GetParameterI(
    void* context, NVSDK_NGX_Parameter* parameters, const char* name, int* value);

NVSDK_NGX_Result QueryMode(
    void* context,
    NVSDK_NGX_Parameter* parameters,
    const renodx::utils::dlss::vulkan::ModeQuery* query,
    renodx::utils::dlss::vulkan::ModeSettings* settings);

NVSDK_NGX_Result AllocateParameters(
    void* context, NVSDK_NGX_Parameter** parameters);

NVSDK_NGX_Result DestroyParameters(
    void* context, NVSDK_NGX_Parameter* parameters);

NVSDK_NGX_Result CreateFeature(
    void* context,
    VkDevice device,
    VkCommandBuffer command_buffer,
    NVSDK_NGX_Handle** feature,
    NVSDK_NGX_Parameter* parameters,
    const renodx::utils::dlss::vulkan::FeatureConfig* config);

NVSDK_NGX_Result EvaluateFeature(
    void* context,
    VkCommandBuffer command_buffer,
    NVSDK_NGX_Handle* feature,
    NVSDK_NGX_Parameter* parameters,
    const renodx::utils::dlss::vulkan::EvaluateInfo* info);

NVSDK_NGX_Result ReleaseFeature(void* context, NVSDK_NGX_Handle* feature);

NVSDK_NGX_Result Shutdown(void* context, VkDevice device);

// Human-readable backend state for the RenoDX settings panel, e.g.
// "FSR ready (FSR 3.1.5)" or "FSR runtime DLL missing".
std::string GetStatusText();

// Which backend this session uses (decided once at startup by the add-on).
void SetActive(bool active);
bool IsActive();

// The jitter, motion-vector scale and camera values exactly as this backend hands them
// to AMD's upscaler (jitter mode and the ReShade.ini sign settings applied), for AMD's
// frame generation, which uses the same conventions. Works with DLSS sessions too.
// Dec 3 2026: the camera values here are the fixed fallbacks (0.1, 10000, 60 degrees). Both
// AMD paths put in the game's own field of view when they know it: the upscaler through
// t_upscaler_camera below (fsr_backend.cpp EvaluateFeature; [renodx-preset1] FSRGameCamera,
// On by default, 0 = the old fixed camera), frame generation in
// vulkan_layer.cpp RecordFrameGenerationPrepare and fg_swapchain.cpp RecordFrame.
struct FfxConvention {
  float jitter_x = 0.f;
  float jitter_y = 0.f;
  float motion_vector_scale_x = 0.f;
  float motion_vector_scale_y = 0.f;
  float camera_near = 0.f;
  float camera_far = 0.f;
  float camera_fov_vertical = 0.f;
};
FfxConvention ToFfxConvention(
    float jitter_x, float jitter_y, float motion_vector_scale_x, float motion_vector_scale_y);

// The camera of the frame being upscaled, as AMD's upscaler wants it (Dec 3 2026, review-2026-12-02
// "Worth doing" 4 and "Ideas from research" 16): the vertical field of view in radians and the near
// and far plane distances. AMD builds its depth-to-distance transform from near / far (Detroit's
// depth is inverted and finite, so both are used) and its view-space positions and tan(fov / 2)
// constant from the field of view (AMD's public FSR 2 / 3.1 source, setupDeviceDepthToViewSpaceDepthParams).
// It was always 60 degrees; Detroit's real vertical field of view runs from about 12 to 58 degrees.
// FSR 2's depth clip scaled the depth gap it asks for with the field of view (about 1.7x too much at
// 12 degrees ultrawide); AMD's public FSR 3.1 disocclusion test no longer does, so with the analytic
// FSR 3.1.6 the visible change may be small. The ML upscaler's use is not documented.
struct UpscalerCamera {
  bool valid = false;
  float fov_vertical = 0.f;  // radians
  float camera_near = 0.f;
  float camera_far = 0.f;
};

// This frame's own camera: set by the layer (vulkan_layer.cpp BridgeEvaluate) from the camera
// snapshot matched by this frame's jitter, on the thread that records the upscaler, right before
// the evaluate that reaches EvaluateFeature, and cleared right after it (the same hand-off as
// ssgi::t_wet_mask). valid = false: EvaluateFeature uses the last "main camera" capture
// (ssgi_state.hpp), then the old fixed values.
inline thread_local UpscalerCamera t_upscaler_camera = {};

// Detroit's unjittered reverse-Z projection -> AMD's camera values. tan_half_fov_y = 1 / p[5];
// near_term = p[14] and depth_c = p[10] (column-major), so that view distance =
// near_term / (depth + depth_c) (ssgi_state.hpp). AMD's transform for inverted, finite depth
// is distance = e / (depth + c) with c = near / (far - near) and e = near * far / (far - near),
// so far = near_term / depth_c and near = near_term / (1 + depth_c) give exactly the game's
// transform. False (out untouched) when the field of view is not usable; near / far keep the
// fixed values when only they are not.
bool UpscalerCameraFromProjection(
    float tan_half_fov_y, float near_term, float depth_c, UpscalerCamera* out);

}  // namespace renodx::games::detroitbecomehuman::dlss::fsr
