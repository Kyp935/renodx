find_package(Vulkan REQUIRED)

set(DETROIT_DLSS_SDK_ROOT "${PROJECT_SOURCE_DIR}/external/DLSS")
set(DETROIT_DLSS_NGX_LIB_DIR "${DETROIT_DLSS_SDK_ROOT}/lib/Windows_x86_64/khr/x64")
set(DETROIT_DLSS_NGX_DLL "${DETROIT_DLSS_SDK_ROOT}/lib/Windows_x86_64/rel/nvngx_dlss.dll")

foreach(DETROIT_DLSS_REQUIRED_FILE IN ITEMS
    "${DETROIT_DLSS_SDK_ROOT}/include/nvsdk_ngx_vk.h"
    "${DETROIT_DLSS_NGX_LIB_DIR}/nvsdk_ngx_khr_s.lib"
    "${DETROIT_DLSS_NGX_LIB_DIR}/nvsdk_ngx_khr_s_dbg.lib"
    "${DETROIT_DLSS_NGX_DLL}")
  if(NOT EXISTS "${DETROIT_DLSS_REQUIRED_FILE}")
    message(FATAL_ERROR "Embedded Detroit DLSS bootstrap requires ${DETROIT_DLSS_REQUIRED_FILE}")
  endif()
endforeach()

build_shader_target(
  detroitbecomehuman_dlss_embedded
  "${CMAKE_CURRENT_SOURCE_DIR}/shaders"
)
if(TARGET renodx_test_suites)
  add_dependencies(renodx_test_suites detroitbecomehuman_dlss_embedded-shaders)
endif()

target_sources(detroitbecomehuman-effects PRIVATE
  vulkan_layer.cpp
  extension_probe.cpp
  embedded_bootstrap.hpp
  evaluation_trace.hpp
  adapter_runtime.cpp
  adapter_runtime.hpp
  adapter_shaders.cpp
  adapter_shaders.hpp
  feature_recording_registry.hpp
  sssr_runtime.cpp
  sssr_runtime.hpp
  sssr_bridge.hpp
  sssr_state.hpp
  xegtao_runtime.cpp
  xegtao_runtime.hpp
  xegtao_bridge.hpp
  xegtao_state.hpp
  # The game's albedo for the GI (Dec 2 2026 merge, from the RT build; Global Illumination's Material Colors, Off by
  # default, restart to apply): patches the material shaders to also write their albedo.
  albedo_probe.cpp
  albedo_probe.hpp
  albedo_spirv.hpp
  # Shadows Before Glass (Dec 3 2026; Off by default, restart to apply): a copy of the lit image from before the game's
  # transparency pass, through the albedo output's hooks.
  glass_copy.cpp
  glass_copy.hpp
  # Texture Sharpness (Dec 3 2026; Off by default, restart to apply): a texture LOD bias on the game's material samplers.
  texture_bias.hpp
  # Jitter Pattern (Dec 3 2026; Off by default, restart to apply): AMD's / NVIDIA's Halton jitter in the game's picker.
  jitter_patch.hpp
  # Frame Capture (Dec 3 2026; test tool, does nothing until its key or request file): pictures + flicker report.
  frame_capture.hpp
  # Camera Freeze (Dec 3 2026; test tool, Off by default, restart to apply): the game's developer free camera.
  camera_freeze.hpp
)
add_dependencies(
  detroitbecomehuman-effects
  detroitbecomehuman_dlss_embedded-shaders
)
# Reproducible builds (Dec 10 2026, the author: "same source, same hashes"): the same source now gives a byte-identical
# effects add-on (release, RT and test), so a hash in the notes proves what is installed and an unchanged hash proves
# an unchanged build. The core add-on still differs per build ON PURPOSE: its menu shows "Build: <date> <time>"
# (addon.cpp, RenoDX utils/date.hpp from __DATE__ / __TIME__).
# - RenoDX's resource.rc stamps the configure time as the file version (0.YYYY.MMDD.HHMM) unless VER_FILEVERSION is
#   defined: use DGI's version instead (keep it equal to the launcher's AssemblyVersion at each release).
# - Linker /Brepro: no timestamp in the PE header, PDB GUID from a hash. NOT the compiler's /Brepro: clang then blanks
#   __DATE__, and date.hpp's constants stop compiling (tried Dec 10).
set(DGI_FILE_VERSION "1,0,3,0")
set(DGI_FILE_VERSION_STR "1.0.3.0")
foreach(dgi_target detroitbecomehuman detroitbecomehuman-effects)
  target_compile_definitions(${dgi_target} PRIVATE
    "VER_FILEVERSION=${DGI_FILE_VERSION}"
    "VER_FILEVERSION_STR=\"${DGI_FILE_VERSION_STR}\"")
  target_link_options(${dgi_target} PRIVATE /Brepro)
endforeach()
target_compile_definitions(
  detroitbecomehuman-effects PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN
)
target_include_directories(detroitbecomehuman-effects PRIVATE
  "${DETROIT_DLSS_SDK_ROOT}/include"
  "${CMAKE_CURRENT_SOURCE_DIR}/.."
  "${CMAKE_CURRENT_BINARY_DIR}/detroitbecomehuman_dlss_embedded.include"
)
target_link_libraries(detroitbecomehuman-effects PRIVATE
  renodx_dlss_vulkan
  Vulkan::Vulkan
  bcrypt
  "$<$<CONFIG:Debug>:${DETROIT_DLSS_NGX_LIB_DIR}/nvsdk_ngx_khr_s_dbg.lib>"
  "$<$<NOT:$<CONFIG:Debug>>:${DETROIT_DLSS_NGX_LIB_DIR}/nvsdk_ngx_khr_s.lib>"
)

target_include_directories(detroitbecomehuman-effects BEFORE PRIVATE
  "${CMAKE_BINARY_DIR}/detroitbecomehuman.include"
)
add_dependencies(detroitbecomehuman-effects detroitbecomehuman-shaders)

add_custom_target(detroitbecomehuman_dlss_runtime_copy
  COMMAND ${CMAKE_COMMAND} -E copy_if_different
    "${DETROIT_DLSS_NGX_DLL}"
    "$<TARGET_FILE_DIR:detroitbecomehuman-effects>/nvngx_dlss.dll"
)
add_dependencies(
  detroitbecomehuman-effects
  detroitbecomehuman_dlss_runtime_copy
)

if(TARGET detroitbecomehuman_rgb9e5_adapter_tests)
  target_sources(detroitbecomehuman_rgb9e5_adapter_tests PRIVATE adapter_shaders.cpp)
  target_include_directories(detroitbecomehuman_rgb9e5_adapter_tests PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/detroitbecomehuman_dlss_embedded.include"
  )
  add_dependencies(
    detroitbecomehuman_rgb9e5_adapter_tests
    detroitbecomehuman_dlss_embedded-shaders
  )
endif()

# ---------------------------------------------------------------------------
# AMD FidelityFX Super Resolution backend (replaces NGX calls at runtime).
# Headers live in ffx/api, ffx/upscalers; signed runtime DLLs in ffx/bin.
# ---------------------------------------------------------------------------
set(DETROIT_FFX_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/ffx")
if(EXISTS "${DETROIT_FFX_ROOT}/api/include/ffx_api.h")
  option(DETROIT_UPSCALER_FSR "Build the Detroit temporal integration with AMD FSR" ON)
else()
  set(DETROIT_UPSCALER_FSR OFF)
endif()

if(DETROIT_UPSCALER_FSR)
  message(STATUS "Detroit: building with the AMD FSR backend")
  target_sources(detroitbecomehuman-effects PRIVATE
    fsr_backend.cpp
    fsr_backend.hpp
    fg_swapchain.cpp
    fg_swapchain.hpp
    # NVIDIA DLSS frame generation through Streamline (headers in sl/, MIT).
    fg_streamline.cpp
    fg_streamline.hpp
  )
  target_compile_definitions(detroitbecomehuman-effects PRIVATE DETROIT_UPSCALER_FSR=1)
  target_include_directories(detroitbecomehuman-effects PRIVATE
    "${DETROIT_FFX_ROOT}/api/include"
    "${DETROIT_FFX_ROOT}/upscalers/include"
  )
  add_custom_target(detroitbecomehuman_fsr_runtime_copy
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
      "${DETROIT_FFX_ROOT}/bin/amd_fidelityfx_loader_vk.dll"
      "${DETROIT_FFX_ROOT}/bin/amd_fidelityfx_upscaler_vk.dll"
      "$<TARGET_FILE_DIR:detroitbecomehuman-effects>"
  )
  add_dependencies(detroitbecomehuman-effects detroitbecomehuman_fsr_runtime_copy)
endif()

# Ray-tracing proof of concept (research only; never in a release build).
option(DETROIT_RT_POC "Build the ray-tracing proof of concept (research only)" OFF)
if(DETROIT_RT_POC)
  message(STATUS "Detroit: building the ray-tracing proof of concept (DETROIT_RT_POC)")
  target_sources(detroitbecomehuman-effects PRIVATE
    rt_poc.cpp
    rt_poc.hpp
  )
  target_compile_definitions(detroitbecomehuman-effects PRIVATE DETROIT_RT_POC=1)
endif()

# Testing tools (Dec 3 2026, the author: anything players don't need goes in a testing-only build): the debug views, Frame
# Capture / Camera Freeze, the RT test label and keys, the looks / motion blur test files, the probes and the test-only
# ray-tracing ini keys. Off in every release build; on only in the test build (wip\test-build\build-test.cmd, which
# uses its own build folder because CMake keeps option values).
option(DETROIT_TEST_TOOLS "Build the testing tools (test build only, never a release)" OFF)
if(DETROIT_TEST_TOOLS)
  message(STATUS "Detroit: building the testing tools (DETROIT_TEST_TOOLS)")
  target_compile_definitions(detroitbecomehuman-effects PRIVATE DETROIT_TEST_TOOLS=1)
  if(TARGET detroitbecomehuman)
    target_compile_definitions(detroitbecomehuman PRIVATE DETROIT_TEST_TOOLS=1)
  endif()
endif()
