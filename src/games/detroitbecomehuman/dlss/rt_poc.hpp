/*
 * SPDX-License-Identifier: MIT
 *
 * Ray-tracing proof of concept (research only). Compiled only with the CMake option
 * DETROIT_RT_POC (off by default; never in a release build), and inactive unless
 * [renodx-preset1] RtPoc=1 at startup.
 *
 * Step 1: the game's device is created with ray tracing (acceleration structures, ray
 * queries, buffer device addresses).
 * Step 2: every world-mesh draw is turned into a record (position buffer and offset,
 * index buffer and range, matrix index), read from the game's own descriptors and
 * per-draw constants. Log only; nothing is drawn.
 * Log lines start with "Detroit RT PoC:".
 */

#pragma once

#ifdef DETROIT_RT_POC

#include <vulkan/vulkan.h>
#include <vulkan/vk_layer.h>

#include <array>
#include <cstdint>
#include <string>
#include <utility>

namespace renodx::games::detroitbecomehuman::dlss::rt_poc {

// [renodx-preset1] RtPoc, read once (the device must be created with ray tracing):
// 0 off, 1 ray-tracing device only, 2 draw records only, 3 both.
[[nodiscard]] int ModeAtStartup();
[[nodiscard]] bool EnabledAtStartup();
[[nodiscard]] bool DeviceFeaturesWanted();
[[nodiscard]] bool RecordsWanted();

// ---- Called by the Vulkan layer (vulkan_layer.cpp) ----------------------------------
void OnDeviceCreated(
    VkInstance instance,
    VkPhysicalDevice physical_device,
    PFN_vkGetInstanceProcAddr get_instance_proc_addr,
    VkDevice device,
    PFN_vkGetDeviceProcAddr get_device_proc_addr,
    PFN_vkSetDeviceLoaderData set_loader_data,
    const VkDeviceCreateInfo* create_info,
    bool ray_tracing_enabled,
    const std::string& device_text);
void OnDeviceDestroyed(VkDevice device);
// The PoC's own device hooks (descriptor set layouts), or nullptr.
[[nodiscard]] PFN_vkVoidFunction FindDeviceFunction(const char* name);
// The game destroys a buffer (vulkan_layer.cpp LayerObserveDestroyBuffer): it leaves the PoC's buffer
// map, and the RT scene drops meshes keyed by it at the next fill.
void NoteBufferDestroyed(std::uint64_t buffer);
// RTAO probe (Dec 1, log only): the game's AO pass (HBAO dispatch 0x2D2071B2, ao_capture.hpp) was recorded
// into this command buffer. The 5-s line "RTAO probe:" says where it sits against the SSR pass's.
void NoteAoPassRecorded(std::uint64_t command_buffer);
// RTAO probe 4 (Dec 2, log only): the game's motion vectors as bound at its SSR pass (binding 10,
// BaseMotionVectors; ssr_capture.hpp NoteGameMotionVectors). Render passes drawing into that image are
// matched with their submits and compared with the AO pass's compute submit and the graphics submit it
// waits for (5-s line "RTAO probe 4:"): would the AO pass have this frame's motion vectors?
void NoteMotionVectorImage(std::uint64_t image, std::uint32_t width, std::uint32_t height, std::uint32_t format);
void OnPipelineLayoutCreated(VkPipelineLayout layout, const VkPipelineLayoutCreateInfo* info);
void OnGraphicsBind(
    VkCommandBuffer command_buffer,
    VkPipelineLayout layout,
    std::uint32_t first_set,
    std::uint32_t set_count,
    const VkDescriptorSet* sets,
    std::uint32_t dynamic_offset_count,
    const std::uint32_t* dynamic_offsets);
void OnDescriptorWrites(
    std::uint32_t write_count,
    const VkWriteDescriptorSet* writes,
    std::uint32_t copy_count,
    const VkCopyDescriptorSet* copies);
void OnTemplateCreated(VkDescriptorUpdateTemplate update_template, const VkDescriptorUpdateTemplateCreateInfo* info);
void OnTemplateDestroyed(VkDescriptorUpdateTemplate update_template);
void OnTemplateUpdate(VkDescriptorSet set, VkDescriptorUpdateTemplate update_template, const void* data);

// ---- Called by the DLSS/FSR adapter (adapter_runtime.cpp RecordPrepare) ---------------
// On a capture frame: this frame's depth (the TAA input) becomes view distance for the
// coverage test. Binds a private compute pipeline (the layer restores the game's state).
void RecordPrepare(
    VkCommandBuffer command_buffer,
    VkImageView depth_view,
    VkImageLayout depth_layout,
    std::uint32_t width,
    std::uint32_t height);

// ---- Ray-traced reflections (RtPoc=4): the RT reflection pass ----------------------------
// An RT-owned pass at the game's SSR ray march (ssr_capture.hpp), recorded by the SSSR runtime's RT
// mode (sssr_runtime.cpp RecordRt, shaders detroit_rt_reflect*): it runs whether DGI's SSSR is on or
// off and uses none of SSSR's settings, cache or hi-Z pyramid (the denoiser is shared plumbing).
// RtPoc=4: the scene is kept every frame for it.
[[nodiscard]] bool ReflectionsWanted();
// DGI's mod effects switch (ModEffects, set by addon.cpp SyncSssrSettings): off = no RT pass.
void SetEffectsOn(bool on);
// The RT pass this frame: 0 none (the game's SSR, or DGI's SSSR when it is on), 1 split (right of
// ReflectionSplitPercent() ray traced, the left keeps SSSR's or the game's result), 2 ray traced everywhere.
[[nodiscard]] int ReflectionPassView();
// Dec 4 2026 (the author: "can we make sure all RT options are independent of one another?"): Reflections Shown is Game's
// Own (ReflectionPassView() 0) while RT GI, RTAO or RT shadows are on. The RT pass then runs as a support pass
// (SssrRecordInfo rt_mode 3): the scene update, RT GI and the colour memory, no reflection rays, and the reflection
// outputs stay the game's or SSSR's. Before, Game's Own stopped the scene, so RTAO / RT shadows fell back to the
// game's and RT GI to SSGI.
[[nodiscard]] bool RtSupportPassWanted();
// The RT pass's own settings ([renodx-preset1], read at startup):
// RtPocRays (rays per pixel, 2-16, default 2), RtPocIntensity (percent, default 100),
// RtPocUnflagged (also reflect on surfaces the game did not flag for SSR, default 1),
// RtPocDenoise (AMD's reflection denoiser on the ray-traced view, default 1).
[[nodiscard]] int ReflectionRays();
[[nodiscard]] float ReflectionIntensity();
[[nodiscard]] bool ReflectionUnflagged();
// The options the in-game menu ("Ray Tracing (Experimental)", addon.cpp) can change while playing.
// Each starts as its [renodx-preset1] value (RtPocRays, RtPocIntensity, RtPocUnflagged, RtPocDenoise,
// RtPocMemory, RtPocGhosts, RtPocShadowMap) and follows SetReflectionOption after that.
enum class ReflectionOption : int {
  kRays = 0, kIntensity, kUnflagged, kDenoise, kMemory, kGhosts, kShadowMap, kMaterials, kGlass, kLampViews, kCount
};
void SetReflectionOption(ReflectionOption option, float value);
// True when the session's ray tracing was switched on by the test key RtPoc (install-test.ps1), not
// by the menu's / launcher's "RayTracing" switch.
[[nodiscard]] bool ReflectionsStartedByTestKey();
// The game's device was created with ray tracing (false: the GPU or driver has none, or it is off).
[[nodiscard]] bool ReflectionDeviceReady();
// The test label at the top left (RtPocLabel, default 0 = hidden since Dec 3; it also switches the test keys F6, F8, F10 on).
[[nodiscard]] bool ReflectionLabel();
void SetReflectionLabel(bool on);
[[nodiscard]] bool ReflectionDenoise();  // the live value (the F7 why map switches it off)
void SetReflectionDenoiseLive(bool on);  // false = off; true = back to RtPocDenoise
// The pass's debug view, live only (the F7 why map): 0 off, 1 alpha, 3 why map, 4 hit position.
[[nodiscard]] int ReflectionDebugView();
// The view the trace shows: the debug view, or the why map for RtPocWhyAfterLoad seconds after a mission
// load (review S2; default off). Only the picture: everything else runs as normal.
[[nodiscard]] int ReflectionWhyOverlay();
void SetReflectionDebugView(int view);
// Colour memory (RtPocMemory, read at startup, default 1): a world-space grid of the colours surfaces
// had on screen (scene set 2 bindings 3-4), filled by the RT pass and used for hidden / off-screen hits.
[[nodiscard]] bool ReflectionMemoryEnabled();
// The pass looks the memory up (RtPocMemory and the live switch: the F7 set's "no memory" shot).
[[nodiscard]] bool ReflectionMemoryLookups();
void SetReflectionMemoryLive(bool on);
// The memory fill (live): off during an F7 comparison set and a few frames after it, while the screen
// shows test variants and the why map's colours (instead of clearing the memory afterwards).
[[nodiscard]] bool ReflectionMemoryFillLive();
void SetReflectionMemoryFillLive(bool on);
// Ghost scenery (live): off for the F7 set's "no remembered scenery" shot. The table stays as it is.
void SetReflectionGhostsLive(bool on);
// Clears the memory at the next SSR pass (camera space restarts, after the F7 why map).
void RequestReflectionMemoryReset();
// Ghost scenery (RtPocGhosts, read at startup, default 1): static objects stay in the scene for a few
// seconds after they leave the view (rt_poc.cpp, detroit_rt_scene_ghosts.glsli).
[[nodiscard]] bool ReflectionGhostsEnabled();
// RtPocShadowMap (Dec 8 2026, default 1; live): the sun shadow map's draws join the RT scene for reflection rays only
// (instance mask 0x04), placed with main camera x inverse shadow camera x their shadow-pass matrix.
[[nodiscard]] bool ReflectionShadowMapEnabled();
// Clears the ghost table at the next SSR pass (the RT world space restarted).
void RequestReflectionGhostReset();
// RtPocMemoryJitter (read at startup, default 1): memory lookups move the point by up to half a cell
// per ray and frame (smooths the cells; 0 = exact point, to rule out shimmer).
[[nodiscard]] bool ReflectionMemoryJitter();
// Test builds' dgi-refl-test.txt "jitter=0|1" (Dec 4 2026): -1 = back to RtPocMemoryJitter.
void SetReflectionMemoryJitterLive(int mode);
// On-screen hits fade towards the screen top by the game's SSR rule (_fBlendReflectedScreenTop_*; the colour memory
// fills the rest). On (true) unless dgi-refl-test.txt "topfade=0" (Dec 4 2026, the floor "smoke" test).
[[nodiscard]] bool ReflectionScreenTopFade();
void SetReflectionScreenTopFadeLive(bool on);
// Lamp Views (Dec 9 2026): Off-Screen Objects also take the game's perspective off-screen cameras (lamp shadow views).
// The RT window's "Lamp Views" (RtPocLampViews, ReflectionOption::kLampViews, live, default 0); test builds'
// dgi-refl-test.txt "lamps=0|1" overrides it (-1 = back to the setting).
[[nodiscard]] bool ReflectionLampViews();
void SetReflectionLampViewsLive(int on);
// Lamps at hits (Dec 10 2026): a test build's dgi-refl-test.txt "lamphits=0|1" overrides RtPocLampHits (-1 = the ini).
void SetReflectionLampHitsLive(int on);
// RT step 2b (Dec 10 2026): a test build's "brdf=0|1" overrides RtPocBrdf (-1 = the ini); view 1 / 2 shows the
// roughness / metal read at hits as grey.
void SetReflectionBrdfLive(int on, int view);
// "lampgain=N" (test builds): lamp light at hits times N, to see where it lands (1 = the game's strength).
void SetReflectionLampGainLive(float gain);
// Test builds' "matpart=0-3" (Dec 10 2026, flicker hunt): leaves one part of the material shading out at hits: 1 the
// texture (grey instead), 2 the sun, 3 the blend with the colour memory (materials in full); 0 = normal.
void SetMaterialPartLive(int part);
// Test builds' "probebox=x0,y0,x1,y1" (Dec 10 2026): the flicker probe counts only inside this box (all 0 = everywhere).
void SetFlickerProbeBox(unsigned x0, unsigned y0, unsigned x1, unsigned y1);
// Test builds' "screenmip=0-4" (Dec 10 2026): the lowest mip the RT trace reads the screen's colour at (0 = as before).
void SetScreenMipLive(float mip);
// Test builds' "sunmask=0" (Dec 10 2026): the sun ray at material hits leaves out the shadow-map objects (as before).
void SetSunMaskOldLive(bool old);
// Test builds' "prevset=0|1" (Dec 11 2026): the RT trace always binds the previous present's bindless set (1, default).
void SetPrevSetLive(bool on);
// Test builds' "matlum=0" (Dec 10 2026): material hits keep their own brightness instead of the memory's.
void SetMatLumOffLive(bool off);
void SetHitIblLive(int mode);
void SetSunSoftLive(int mode);
void SetTrustGuardLive(bool on);
void SetPrevAltLive(bool on);  // test builds' "prevalt=0|1" (Dec 13 2026; 1 default)
void SetMirrorDirectLive(bool on);  // test builds' "mirrordirect=0|1" (Dec 13 2026; 0 default)
void SetMatPrimeLive(bool on);  // test builds' "matprime=0|1" (Dec 13 2026; 1 default): fresh materials stored before the trace
void SetTexSlotsLive(bool on);  // test builds' "texslots=0|1" (Dec 13 2026; 1 default): one DGI texture slot per view + sampler
void SetRayConeLive(bool on);   // test builds' "raycone=0|1" (Dec 13 2026; 1 default): full ray cone texture level at hits
void SetAoThisFrameLive(bool on);  // test builds' "aoscene=0|1" (Dec 12 2026, root cause D for RT AO; default 0)
void SetSunGameModelLive(bool on);  // test builds' "sunmodel=0|1" (Dec 12 2026, item 26: the game's sun term at material hits)
void SetSunThisFrameLive(bool on);  // test builds' "sunscene=0|1" (Dec 12 2026, root cause D: RT sun shadows trace this frame's scene)
void SetShineCapsLive(bool on);  // test builds' "shinecaps=0|1" (Dec 12 2026, item 36: the old highlight floor / cap)
void SetGhostExactCameraLive(bool on);  // test builds' "ghostcam=0|1" (Dec 12 2026, root cause C)
void SetSameSerialLive(bool on);
void SetOwnTexLive(bool on);
void SetTexMirrorLive(bool on);  // test builds' "texmirror=0|1" (Dec 12 2026, item 23): DGI's own texture array for remembered materials (1, default) or the old cached numbers (0)
void SetGhostRulesLive(bool on);  // test builds' "ghostrules=0|1" (Dec 12 2026, items 27, 28, 32): the drifting-camera workarounds only for fills without the exact view (1) or always (0)
[[nodiscard]] bool GhostWorkaroundsNeeded();  // the last fill placed its remembered objects without the exact view (or ghostrules=0)
void SetMemLearnLive(bool on);  // test builds' "memlearn=0|1" (Dec 11 2026)
void SetMatShareLive(int percent);
void SetShineLive(bool on);  // the window's "Material Shine" (RtPocShine, Dec 11 2026)  // test builds' "matshare=N" (Dec 11 2026)  // test builds' "owntex=0|1" (Dec 11 2026, roadmap S2)  // test builds' "sameserial=0|1" (Dec 11 2026)  // test builds' "trustguard=0|1" (Dec 11 2026)  // -1 = the ini's RtPocSunSoft  // test builds' "sunsoft=0|1" (Dec 11 2026)  // test builds' "hitibl=0|1|2" (Dec 11 2026)
// Test builds' "lampcheck=0|1": lamp-view copies of on-screen objects are placed too (placement proof; off by default).
void SetReflectionLampCheckLive(bool on);
// The RT denoiser's history reprojection (Dec 4 2026, the floor "smoke"): 0 AMD's rule (before), 1 the surface's
// motion only (the default Dec 4 until the evening), 2 less of the hit's motion the rougher the surface, 3 AMD's with
// the hit motion averaged over 5x5 pixels, 4 rule 3's only as far as the camera moves (NRD's slowMotionFactor: none
// under a quarter pixel per frame), 5 rule 4 above a motion range, 6 rule 1 keeping a history that failed its
// distance test for up to 4 frames instead of dropping it (the default since Dec 4 2026 evening).
// dgi-refl-test.txt "reproj=0-6" (test builds).
[[nodiscard]] int ReflectionDenoiseRule();
void SetReflectionDenoiseRuleLive(int rule);
// Rule 5 (Dec 4 2026 test): rule 1 under `first` SSR pass pixels of motion per frame, rule 4's hit motion fully from
// `second` (smoothstep between; default 1 and 3; quarter-pixel steps up to 15.75). dgi-refl-test.txt "movefrom=" and
// "movefull=" (test builds); the "motion of static surfaces" log line shows the motion the memory fill sees.
[[nodiscard]] std::pair<float, float> ReflectionDenoiseMotionRange();
void SetReflectionDenoiseMotionRangeLive(float from_px, float full_px);
// Pixels that are mostly reflection teach the colour memory, surface and object colours nothing (Dec 4 2026, the
// Hostage elevator's mirror walls fed each other white and flickered); they mark their triangle group instead, and
// rays that hit a marked group take nothing learned (the game's cubemap). The percent of the game's specular weight
// times the RT reflection intensity (the loop's gain) over which a pixel counts as mostly reflection, 0 = off.
// RtPocShinySkip (read at startup, default 25); dgi-refl-test.txt "shiny=0-100" (test builds; -1 = back to the ini).
[[nodiscard]] int ReflectionShinySkip();
void SetReflectionShinySkipLive(int percent);
// Dec 5 2026 (the author: in a glossy LED-wall corridor the off-screen reflections vanished; the rule marked the walls):
// only pixels smoother than this count as mostly reflection, in steps of 0.05 roughness (2 = under 0.10, real
// mirrors); 0 = any roughness under 0.8 (the Dec 4 rule). RtPocShinyRough (default 2); dgi-refl-test.txt
// "shinyrough=0-15" (test builds; -1 = back to the ini). sp.extra.z bits 20-23.
[[nodiscard]] int ReflectionShinyRough();
void SetReflectionShinyRoughLive(int steps);
// The proper mirror fix (Dec 5 2026, detroit_rt_common WithoutOurReflection): the colour memory learns the screen
// colour minus our last reflection there, so the mirror rule above only decides while the denoiser has no history.
// RtPocMirrorSubtract (default 1); dgi-refl-test.txt "subtract=0/1" live.
[[nodiscard]] bool ReflectionMirrorSubtract();
void SetReflectionMirrorSubtractLive(int on);
// Test builds (dgi-refl-test.txt "budgetmb=N", Dec 5 2026): pretend the video-memory budget is N MB (0 = the real one),
// to try the RT pools' budget limits (UpdatePoolBudget) on a card with room to spare.
void SetPoolBudgetTestMb(std::uint32_t mb);
// Dec 4 2026 test (dgi-refl-test.txt "cells=0|1", test builds): false = reflection rays look up no colour memory
// cells; the surface and object colours still answer (sp.extra.z bit 18, detroit_rt_common kNoMemoryCellsFlag).
[[nodiscard]] bool ReflectionMemoryCells();
void SetReflectionMemoryCellsLive(bool on);
// Dec 4 2026 (the elevator ceiling and hallway flicker): the object and surface colours sum each frame's samples and
// the memory resolve averages them, as the memory cells (sp.extra.z bit 19, detroit_rt_common kColourAverageFlag;
// only on frames the resolve runs). Default true; dgi-refl-test.txt "cavg=0|1" (test builds) for the rule before.
[[nodiscard]] bool ReflectionColourAverage();
void SetReflectionColourAverageLive(bool on);
// Dec 4 2026 night (the one-frame pops; NVIDIA RELAX clamps to a short "fast history", ours to this frame's
// neighbourhood, so a one-frame change passes): test builds' dgi-refl-test.txt "stability=N" sets the RT denoiser's
// temporal stability in percent (how far its history may stay from this frame's neighbourhood). Unset (the default):
// `fallback`, the value before (sssr_runtime.cpp kRtDenoiseStability).
[[nodiscard]] float ReflectionDenoiseStability(float fallback);
void SetReflectionDenoiseStabilityLive(float value);
// Test builds' dgi-refl-test.txt "copies=0|1" (Dec 4 2026 night): same-spot copies of remembered objects kept (0) or
// left out (1); unset = RtPocGhostCopies. Unlike the F7 shot's switch, the pop finder keeps running.
void SetReflectionGhostCopiesTestLive(int value);
[[nodiscard]] int ReflectionGhostCopiesTest();
// The ghost append's wide check (Dec 4 2026 night; the author: RTAO showed "a big shadow going right through it vertically",
// gone with the remembered objects off): a remembered copy of a static object that sits a few cm from that object on
// screen (stored while walking with a camera a few cm off) is that object, not a second copy in front of it. Within
// a quarter of the object's size, at most 25 cm (detroit_rt_scene_ghost_append). On by default; test builds'
// dgi-refl-test.txt "wide=0|1".
void SetReflectionGhostWideLive(bool on);
[[nodiscard]] bool ReflectionGhostWide();
// The AO ray probe (test builds, Dec 4 2026 night; dgi-refl-test.txt "aoprobe=x,y"): one frame's probe block from the
// RTAO trace (xegtao::kRtaoProbeWords words, read by xegtao_runtime.cpp 8 records after its frame). Summed and logged
// every 5 s ("AO probe:"): each object the probe's rays hit, with its draw (vertex shader, kind, blend / depth state).
void NoteAoProbe(const std::uint32_t* block, std::uint32_t words);
// Test builds' dgi-refl-test.txt (Dec 4 2026 night, later; every fourth frame while walking, a moving mesh's share of
// a tile jumped for one frame): "mask=N" what the rays may hit (the F6 probe's mask: 255 everything, 1 static meshes,
// 2 moving meshes, 0 nothing); "movers=N" moving instances left out of this frame's scene by what this frame did to
// their structure, bits: 1 first built (its positions maybe from before the game's skinning), 2 refit or rebuilt with
// another object's positions, 4 left with earlier positions. 0 (the default): none.
void SetReflectionRayMaskLive(std::uint32_t mask);
void SetReflectionMoversTestLive(std::uint32_t bits);
[[nodiscard]] std::uint32_t ReflectionMoversTest();
// Dec 1 test 2. Sharp memory lookups (RtPocMemorySharp, read at startup, default 1, and a live switch
// for the F7 set's "old memory" shot): finer cells first. Look past characters (RtPocSeeThrough,
// default 1, live switch for the "old characters" shot): a hidden / off-screen hit on a moving mesh the
// memory cannot colour is traced again against the static scene instead of leaving a hole.
[[nodiscard]] bool ReflectionMemorySharp();
void SetReflectionMemorySharpLive(bool on);
[[nodiscard]] bool ReflectionSeeThrough();
void SetReflectionSeeThroughLive(bool on);
// Dec 1 (second batch). Old cells (live only, the F7 set's "old cells" shot): colour memory lookups at
// the cell size before Dec 1. Object colours (RtPocObjectColour, default 1, live switch for the "no
// object colours" shot): a static mesh's learned average colour where the memory has none.
[[nodiscard]] bool ReflectionOldCells();
void SetReflectionOldCellsLive(bool on);
[[nodiscard]] bool ReflectionObjectColours();
void SetReflectionObjectColoursLive(bool on);
// Source check (Dec 1). Colour memory averaging after NVIDIA SHaRC (RtPocMemoryAverage, default 1):
// the fill sums every sample of a frame per cell, a resolve pass blends the frame's mean in (over up to
// 16 frames). Two sides per cell (RtPocMemorySides, default 1): a surface facing away from a cell's
// owner gets its own key (SHaRC keys cells by surface direction too).
[[nodiscard]] bool ReflectionMemoryAverage();
[[nodiscard]] bool ReflectionMemorySides();
// Step through see-through hits (URTI; RtPocHoleHops 0-3, default 2; live switch for the F7 "no
// see-through" shot): a hit where the screen shows something further behind (hair, fences, glass, the
// sky) lets the ray go on, up to this many times.
[[nodiscard]] int ReflectionHoleHops();
void SetReflectionHolesLive(bool on);
// Highlight cap (URTI caps reflected luminance; the value is ours): on rough surfaces a ray's luminance
// is held to RtPocHighlightCap (default 32, 0 = off) x the screen's average; live switch for the F7
// "no highlight cap" shot.
[[nodiscard]] float ReflectionHighlightCap();
void SetReflectionCapLive(bool on);
// Time budget (URTI's refl_ms; RtPocBudgetMs, default 0 = off): level 0 full, 1 no extra hops, 2 ray
// range x 0.75, 3 x 0.5.
[[nodiscard]] float ReflectionRangeScale();
[[nodiscard]] int ReflectionBudgetLevel();
// Ghost budget (Dec 1, URTI's geometry budget: the most important by apparent size = size / distance,
// 30 % bonus for those already in): at most RtPocGhostBudget remembered objects per frame (default
// 2000, 0 = all); live switch for the F7 "no budget" shot.
[[nodiscard]] std::uint32_t ReflectionGhostBudget();
void SetReflectionGhostBudgetLive(bool on);
// Remembered objects further than this from the camera (metres, nearest point) are left out
// (RtPocGhostReachM, default 60, 0 = all).
[[nodiscard]] float ReflectionGhostReach();
// Same-spot copies (Dec 1): remembered objects with the origin and box of a placed object of another mesh,
// or of a remembered one placed later (other levels of detail), are counted and left out (RtPocGhostCopies,
// default 1; 0 = kept); kept for the F7 "with same-spot copies" shot (live switch).
[[nodiscard]] bool ReflectionGhostCopiesOut();
void SetReflectionGhostCopiesKeepLive(bool keep);
// Surface colours (Dec 1 off-screen work; URTI per-triangle colours, Kickstart RT injection): the
// fill's camera rays store the screen colour per group of 8 triangles; hidden / off-screen hits without
// a memory cell use it before the flat object colour. RtPocSurfaceColour (default 1); live switch for
// the F7 "no surface colours" shot.
[[nodiscard]] bool ReflectionSurfaceColours();
void SetReflectionSurfaceColoursLive(bool on);
// Fills an object must be seen at one spot before it is remembered (RtPocGhostMinStable, default 10;
// 30 before the off-screen work).
[[nodiscard]] std::uint32_t ReflectionGhostMinStable();
// Sky and distance map (URTI v84; RtPocDistanceMap, default 1; live switch for the F7 "no distance map"
// shot): rays that hit nothing take the colour the screen showed far away in their direction.
[[nodiscard]] bool ReflectionDistanceMap();
void SetReflectionDistanceMapLive(bool on);
// The F7 set's "long rays" shot: reflection rays reach 2.5 x as far (ReflectionRangeScale).
void SetReflectionLongRaysLive(bool on);
// URTI v56 "Occluders closer than 6 cm ignored (5 cm for reflections)": reflection rays ignore hits
// closer than RtPocNearIgnoreCm (default 5, 0-63) to their start; live switch for the F7 "near hits" shot.
[[nodiscard]] int ReflectionNearIgnoreCm();
void SetReflectionNearIgnoreLive(bool on);
// The frame's chained camera might be off (the snapshot disagrees AND follows the last one: a real
// camera move is likely, ssr_capture.hpp): metres / degrees of the disagreement.
void NoteCameraUncertain(double off_move, double off_turn);
// F10 test key (Dec 1; now for "off-screen reflections look misaligned or stretched"). Step 0:
// everything on; 1: cubemap aiming off (ghost hits without a memory colour show nothing: the game's
// own cubemap); 2: colour memory lookups off (ghost hits take the aimed cubemap only); 3: ghost scenery
// off (the reference).
inline constexpr int kReflectionTestSteps = 4;
[[nodiscard]] int ReflectionTestStep();
[[nodiscard]] const char* ReflectionTestStepText(int step);
// The matched camera snapshot against the chained camera, per frame, for the 5-s log line. kind 0:
// the same camera (within 0.3 mm / 0.002 deg); 1: off by about one frame's motion (another frame's
// camera); 2: off otherwise; 3: a jump (cut, teleport; the snapshot is used); 4: no match; 5: a
// re-sync (the snapshots followed the motion for 3 frames while the chain was off; snapshot used); 6: another view's
// camera (a far snapshot the game drew beside the followed camera, embedded::CameraIsOtherView; the chain is kept).
// `off_move` in metres, `off_turn` in degrees; `run`: frames in a row so far that were chained.
void NoteCameraCheck(std::uint32_t kind, double off_move, double off_turn, std::uint32_t run);
// Test builds' detail for kind 6 (the first 16 per session): how the other view was told apart.
void NoteCameraOtherView(double off_move, double off_turn, std::uint32_t followed_snapshots,
                         std::uint32_t candidate_snapshots, std::uint32_t candidate_lead,
                         std::uint32_t followed_captures_ago, std::uint32_t followed_age_ms,
                         std::uint32_t candidate_age_ms);
// Called first for every frame's camera (ssr_capture.hpp UpdateCacheCamera): no check yet (kind 99).
void BeginCameraCheck();
// This frame's chained camera may be off (NoteCameraUncertain: the snapshot disagrees and follows the
// last one; until the source-check test, any disagreeing snapshot). The colour memory is not filled
// from such a frame, the ghost passes store nothing and widen their duplicate check (Dec 1 test 6).
[[nodiscard]] bool CameraUncertain();
// F7 set: which shot the RT pass's GPU times belong to (1..8; 0 = none; 1 starts the sums again),
// and each shot's average (ms; -1 without samples) and sample count, for the set's log line.
void SetShotTimingLabel(int label);
void TakeShotTimings(double* average_ms, std::uint32_t* samples, int count);
// The game dropped its reflection history (ssr_capture.hpp) while the RT pass's denoiser runs:
// restarted (the game's exact camera jumped) or kept; `known` = the exact camera's motion was
// available (move in micrometres, turn in millidegrees). Counted for the 5-s log line.
void NoteGameReflectionReset(bool restarted, bool known, std::uint32_t move_um, std::uint32_t turn_mdeg);
// Dec 4 2026 night (the author: after a camera switch "areas of the room darken for a second"): a game reflection reset
// whose camera jump was confirmed only on a following frame restarts the RT denoiser then (ssr_capture.hpp). On unless
// the test builds' dgi-refl-test.txt says "cutlate=0".
void NoteGameReflectionResetLate(std::uint32_t move_um, std::uint32_t turn_mdeg);
[[nodiscard]] bool ReflectionLateCutReset();
void SetReflectionLateCutResetLive(bool on);
// Dec 4 2026 (the same darkening, found to be RTAO): this frame's camera is a held jump (ssr_capture.hpp jump_held:
// far from the chained camera, confirmed only by the next frame; at a real cut still the old camera). RTAO traces
// nothing with such a camera (this frame's, or the traced scene's) and restarts its history at the confirmed jump.
// On unless the test builds' dgi-refl-test.txt says "aocut=0".
void NoteCameraJumpHeld();
[[nodiscard]] bool AoCutSkip();
void SetAoCutSkipLive(bool on);
// Dec 4 2026 night: a held camera jump also gives the next 12 fills 5x the new-mesh build budget (the new view's
// meshes; a scene reset's boost). On unless dgi-refl-test.txt says "cutboost=0".
[[nodiscard]] bool ReflectionCutBoost();
void SetReflectionCutBoostLive(bool on);

// ---- Test-build diagnostics (Dec 4 2026, the author: "for the next test, can you make sure we have detailed logging to
// catch as much issues as we can"). Every function here does nothing outside the test builds (kTestLogs). ----
// State changes, logged the moment they happen ("state: ..."): which RT effects run, and why one does not.
enum class DiagState : int { kEffects = 0, kAo, kGi, kShadows, kCount };
// `text` is only read when `state` differs from the last one of `which` (pass a literal or a short-lived string).
void NoteStateChange(DiagState which, int state, const char* text);
// Camera switch reports: a held camera jump opens one; the next 8 SSR passes add what each RT part did (these
// calls), then it is logged as one "camera switch #N" line. SwitchReportOpen() is cheap: check it before formatting.
[[nodiscard]] bool SwitchReportOpen();
void NoteSwitchEvent(const std::string& text);
// The support pass (ssr_capture.hpp SupportFrame): path 0 after SSSR's trace, 1 after the game's ray march, 2 after
// SSSR's compare trace, 3 after SSSR refused; recorded = the RT pass recorded it.
void NoteSupportFrame(int path, bool recorded);
// RT GI in the GI composite (adapter_runtime.cpp), once per composite: history 0 kept, 1 restarted by the game's
// reset, 2 at a confirmed camera jump, 3 at a gap or the first frame, 4 by the test file's cut; image_tick = the GI
// image's publish time. NoteGiMissing: RT GI is on but no fresh GI image exists (the RT pass did not run lately).
void NoteGiFrame(int history, std::uint64_t image_tick);
void NoteGiMissing();
// [renodx-preset1] RtPocSplit (0-100, read at startup): pixels left of this percentage of the
// width keep the screen-space trace, for side-by-side comparisons.
[[nodiscard]] int ReflectionSplitPercent();
// The view, switched live with F8 (start: [renodx-preset1] RtPocView, default 1):
// 0 = DGI's screen-space trace everywhere (no scene work), 1 = split (right of
// ReflectionSplitPercent() ray traced), 2 = ray traced everywhere.
[[nodiscard]] int ReflectionViewMode();
// Each measured frame's reflection time (ms, unsmoothed, slow frames included): the RT pass's (scene
// update + trace) while it runs, else DGI's SSSR trace's (view 0, for comparison).
void NoteTraceTime(double ms);
// Sets the view as F8 does (addon.cpp's F7 comparison set switches it for each shot).
void SetReflectionViewMode(int mode);
// The F6 probe's ray mask: 0xFF everything, 0x01 static meshes, 0x02 moving meshes, 0x00 nothing.
[[nodiscard]] std::uint32_t ReflectionRayMask();
struct LiveTraceInfo {
  double average_ms = 0.0;        // ~1 s average
  double peak_ms = 0.0;           // the highest of the last 2-4 s
  std::uint64_t slow_frames = 0u; // frames of 30 ms or more since the view last changed
};
// The trace time for the on-screen label (the scene update included when ray traced).
[[nodiscard]] LiveTraceInfo LiveTrace();

struct ReflectionTraceInfo {
  VkDescriptorSetLayout set0_layout = VK_NULL_HANDLE;  // the game's SSR set 0
  VkDescriptorSetLayout set1_layout = VK_NULL_HANDLE;  // the runtime's set 1 (parameters, denoiser guide)
  const VkPushConstantRange* push_ranges = nullptr;    // the game's
  std::uint32_t push_range_count = 0u;
  std::uint32_t width = 0u;  // the SSR pass's size (the game's depth)
  std::uint32_t height = 0u;
  // This frame's camera (column-major view -> world and world -> view, the RT pass's world space), or
  // nullptr when unknown (no ghost scenery that frame). Read by RecordReflectionScene.
  const float* inv_view = nullptr;
  const float* view = nullptr;
};

// The pipeline layout of the ray-traced trace: sets 0 and 1 as the runtime's, set 2 the
// scene. VK_NULL_HANDLE when ray tracing is not available.
[[nodiscard]] VkPipelineLayout ReflectionPipelineLayout(const ReflectionTraceInfo& info);
// Records this frame's scene update (refits, instance transforms, top-level build) into the
// game's command buffer at its SSR pass; the instances are filled when the game submits it.
// Leaves the game's sets 0-1 and push constants valid. On true, bind *scene_set at set 2 with
// ReflectionPipelineLayout() and dispatch the ray-traced trace.
[[nodiscard]] bool RecordReflectionScene(VkCommandBuffer command_buffer, const ReflectionTraceInfo& info,
                                         VkDescriptorSet* scene_set);

// ---- RTAO (Dec 2): ray-traced ambient occlusion at the game's AO pass ---------------------------------
// The RTAO probes (Dec 1-2) found the game's AO pass in an earlier vkQueueSubmit than its SSR pass in every
// frame, and RTAO test 1 found it on the ASYNC COMPUTE queue (family 2), while the scene is built on the
// graphics queue at the SSR pass. So RTAO traces the last finished scene (the previous frame's), its rays
// moved from this frame's view into that frame's view; moving objects are a frame behind (the shader keeps
// a larger near gap for them). The compute AO waits for this frame's depth prepass (a semaphore from the
// graphics queue), whose signal covers all earlier graphics work, last frame's top-level build included.
struct AoSceneInfo {
  VkDescriptorSet set = VK_NULL_HANDLE;               // set 2 of the RTAO trace (the last scene's set)
  VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;  // its layout (VK_NULL_HANDLE: no scene machinery)
};
// At the game's AO pass (xegtao_runtime.cpp RecordTrace, RTAO selected). `params`: kAoParamsBytes of the
// pass's host-visible parameters (detroit_ao_rt RtaoFrame): zeroed now (no occlusion); when the game submits
// `command_buffer`, this frame's view -> the scene's view (rows 0-2 of a 3x4) and info.x = 1 are written,
// and (Dec 2, the RTAO history) this frame's view -> the previous AO frame's view at byte 64 (rows 0-2) with
// the word at byte 112 = 1 when known. The caller writes the words at bytes 116-127 itself (after this call).
// False: no finished scene (the caller uses the game's AO this frame).
inline constexpr std::size_t kAoParamsBytes = 128u;
[[nodiscard]] bool TakeAoScene(VkCommandBuffer command_buffer, void* params, AoSceneInfo* info);
// [renodx-preset1] RtPocAoHistory (Dec 2; default 1: one ray per pixel plus a per-pixel history over frames,
// Microsoft's RTAO temporal cache; 0: rays by the AO quality every frame, as before) and RtPocAoHistoryFrames
// (most frames accumulated, default 33 as Microsoft's MaxTspp), read at startup.
[[nodiscard]] bool AoHistoryEnabled();
[[nodiscard]] std::uint32_t AoHistoryFrames();
// [renodx-preset1] RtPocAoMotion (Dec 2; default 1): the game's motion vectors are copied into each scene slot at
// the SSR pass (detroit_rt_scene_motion), and the next frame's RTAO history pass uses them where the camera-only
// step loses a pixel's history (things that move themselves, e.g. Connor while the camera follows him).
[[nodiscard]] bool AoMotionEnabled();
// [renodx-preset1] RtPocAoRays (rays per pixel, 0 = by the AO quality: 1/2/4/8; default 0), RtPocAoNearCm
// (hits on static scenery closer than this to a ray's start are ignored, default 2) and RtPocAoMovingNearCm
// (the same for moving objects, a frame behind: default 10), read at startup.
[[nodiscard]] int AoRaysOverride();
[[nodiscard]] float AoNearIgnore();        // metres
[[nodiscard]] float AoMovingNearIgnore();  // metres

// ---- RT sun shadows (Dec 2): ray-traced sun shadows before DLSS/FSR ------------------------------------------
// DGI's contact-shadow passes (adapter_runtime.cpp: the mask, then darken only the sun's share where the game's own
// sun shadow map lets the sun in) with the mask traced in the RT scene instead of Bend's screen-space march. The
// pass traces the last finished scene (as RTAO), its rays moved from this frame's view into that scene's view.
inline constexpr std::size_t kShadowStatWords = 24u;  // detroit_rt_sun_shadow RtShadowStats (18 until Dec 8 2026)
// At the pass: `params` = 64 bytes (rows 0-2 of this view -> the scene's view, uvec4 info; zeroed now, written
// when the game submits `command_buffer`). False: no finished scene.
[[nodiscard]] bool TakeSceneForPass(VkCommandBuffer command_buffer, void* params, AoSceneInfo* info);
// [renodx-preset1] RtPocShadows (default 0), RtPocShadowAngle (the sun's size in degrees, default 0.53),
// RtPocShadowAxes (-1 = chosen by the probe, 0-3 forced).
[[nodiscard]] bool ShadowsEnabled();
void SetShadowsLive(int mode);  // the F4 set: -1 by the setting, 0 off, 1 on
// RT sun shadow takeover test (Dec 8 2026, the author: "Can we take over completely?"): RtPocSunTakeover=1 with
// RtPocShadows=1, both at start (default 0). The game's sun shadow maps (g_rb2DShadowPassTextures elements 0 and 1)
// are written with a compare-ALWAYS sampler, so every game shader reads them as "lit"; the RT mask alone shadows the
// sun. Also the game's light shafts in fog. Until the game restarts, also in Vanilla.
[[nodiscard]] bool SunTakeoverWanted();
// The sampler to write in place of the game's sampler for a sun shadow map, or VK_NULL_HANDLE (keep the game's).
[[nodiscard]] VkSampler SunTakeoverSampler(VkSampler game);
// True once at least one game sun shadow map descriptor was written with the takeover sampler.
[[nodiscard]] bool SunTakeoverActive();
[[nodiscard]] float ShadowAngleDegrees();
[[nodiscard]] int ShadowAxes();
// The axis test (3 extra shadow rays per pixel on every 8th frame, against the game's shadow map): off unless
// [renodx-preset1] RtPocShadowAxisTest=1 (Dec 2 2026 code review: settled at conversion 0, it only added a frame-time
// spike every 8th frame).
[[nodiscard]] bool ShadowAxisTestEnabled();
// The flicker filter: how much a darkening may fade per frame. [renodx-preset1] RtPocShadowFade (default 0.25;
// 1 = at once, as until Dec 2 ~3:10 pm).
[[nodiscard]] float ShadowFadeLimit();
// Each frame the pass runs: the counters' increase since the last frame (kShadowStatWords words, or nullptr).
void NoteShadowFrame(const std::uint32_t* deltas, bool traced, bool sun, bool scene);
// Each frame the pass runs with a sun: its direction (this frame's view space), for the sun direction check. True:
// hold this frame (the sun jumped, likely another camera's capture): keep last frame's shadows.
// camera_state: 0 no frame camera (the hold may fire), 1-3 the sun was moved into the frame's own camera (no hold;
// 1 the capture was this frame's camera, 2 an older frame's, 3 another view's).
// world_direction: the same sun in world space (nullptr: its camera is unknown). The hold compares world directions
// when it has them, so a fast camera turn is not taken for a jump of the sun (Dec 5 2026, review Fix 20).
bool NoteSunDirection(const float* direction, int camera_state, const float* world_direction = nullptr);
// The 5-s "RT shadows:" log line (rt_poc.cpp, at present).
void LogShadowStats();

// ---- RT specular occlusion (Dec 2): reflection rays that hit something near without a colour dim the game's
// cubemap (detroit_rt_reflect.glsli). [renodx-preset1] RtPocSpecOcc (default 0), RtPocSpecOccRadius (m, 1.5).
[[nodiscard]] int SpecularOcclusionMode();  // 0 off, 1 on, 2 on + debug view
void SetSpecularOcclusionLive(int mode);    // the F3 set: -1 by the setting
[[nodiscard]] float SpecularOcclusionRadius();
// [renodx-preset1] RtPocGiProbe (Dec 2; default 1, log only): the RT reflection pass traces one diffuse ray per
// 64 pixels and logs which colour source would light it ("RT GI probe:").
[[nodiscard]] bool GiProbeEnabled();

// ---- RT GI (Dec 2): one diffuse bounce traced at the RT reflection pass (detroit_rt_gi, sssr_runtime RecordRt)
// into a GI image, taken by DGI's SSGI chain in place of its own trace (adapter_runtime RecordSsgi,
// detroit_rt_gi_import), also with SSGI off. [renodx-preset1] RtPocGi (default 0), RtPocGiRays (2, 1-8),
// RtPocGiDivisor (2, 1-4: one sample per divisor x divisor reflection-pass pixels).
[[nodiscard]] bool GiAvailable();  // RtPocGi at startup: the GI image and pipelines are made
[[nodiscard]] bool GiEnabled();    // ... and not switched off live
void SetGiLive(int mode);          // the F2 set: -1 by the setting, 0 off, 1 on
[[nodiscard]] std::uint32_t GiRays();
[[nodiscard]] std::uint32_t GiDivisor();
void NoteGiTime(double ms);

// ---- Game normals in RT GI / RT shadows (Dec 2): on = the game's normals first, depth-built ones as a fallback;
// off = the earlier behaviour (RT GI: the game's only where flagged; RT shadows: depth-built only).
// [renodx-preset1] RtPocGameNormals (default 1); the F2 / F4 sets switch it live for their comparison shots.
[[nodiscard]] bool GameNormalsEnabled();
void SetGameNormalsLive(int mode);  // -1 by the setting, 0 off, 1 on
// ---- RT GI noise (Dec 2 pm): on = Hilbert + R2 ray directions (XeGTAO's sequence, as RTAO) and the RT GI temporal
// pass after Microsoft's RTAO temporal supersampling (detroit_ssgi_temporal, constants extra.y / extra.z); off =
// white-noise rays and SSGI's own blend. [renodx-preset1] RtPocGiDenoise (default 1), RtPocGiFrames (32, 4-255).
[[nodiscard]] bool GiDenoiseEnabled();
void SetGiDenoiseLive(int mode);  // the F2 set: -1 by the setting, 0 off, 1 on
[[nodiscard]] std::uint32_t GiMaxFrames();
// SVGF on RT GI regardless of the menu's GI Denoiser ([renodx-preset1] RtPocGiSvgf, default 1).
[[nodiscard]] bool GiSvgfEnabled();
void SetGiSvgfLive(int mode);  // the F2 set: -1 by the setting, 0 off, 1 on
// RT GI pre-blur (Dec 3; NRD's ReBLUR / ReLAX pre-pass / history fix, in detroit_rt_gi_import; constants extra2.y
// bit 0 / extra2.z / extra2.w): [renodx-preset1] RtPocGiPrefilter (default 0: it did not help) and its radius in RT
// samples (RtPocGiPrefilterRadius, 3, 0.5-8).
[[nodiscard]] bool GiPrefilterEnabled();
void SetGiPrefilterLive(int mode);  // test file: -1 by the setting, 0 off, 1 on
[[nodiscard]] float GiPrefilterRadius();
void SetGiPrefilterRadius(float radius);  // test file: 0 = the ini value
// RT GI spike filter (Dec 4; constants extra2.y bit 1): each RT sample held to its brightest neighbouring sample.
// [renodx-preset1] RtPocGiSpikes (default 0: measured no help, Dec 4).
[[nodiscard]] bool GiSpikeFilterEnabled();
void SetGiSpikeFilterLive(int mode);  // test file: -1 by the setting, 0 off, 1 on
// Dec 4 2026: RT GI pixels without any known colour keep their history (else their known neighbours' mean) instead of
// taking black (the light shift after camera cuts). Default on; dgi-gi-test.txt "unknown=0|1" (test builds).
[[nodiscard]] bool GiKeepUnknown();
void SetGiKeepUnknownLive(bool on);
// RT GI seamless gather (Dec 5 2026, test word "gather=0|1"; replaced the same day's tile ray sharing, whose tile
// edges showed): detroit_rt_gi_import's pre-blur always on at full radius (RtPocGiPrefilterRadius / "radius=").
// On by default (RtPocGiGather 1); its radius RtPocGiGatherRadius (5 RT samples) or the test word "radius=".
[[nodiscard]] bool GiGatherEnabled();
void SetGiGatherLive(bool on);
[[nodiscard]] float GiGatherRadius();
// It fades out as the pixel's history grows: gone at this many frames (RtPocGiFixFrames, 8, 1-64).
[[nodiscard]] float GiPrefilterFixFrames();
void SetGiPrefilterFixFrames(float frames);  // test file: 0 = the ini value
// Test file only: drop the GI history every N GI frames (a fake camera cut; 0 = off). GiHistoryCutNow is asked
// once per GI frame.
void SetGiCutEvery(int frames);
[[nodiscard]] int GiCutEvery();
[[nodiscard]] bool GiHistoryCutNow();
// True at a confirmed camera jump (the frame after the held one, ssr_capture.hpp): the GI history is dropped again
// there (Dec 4 2026). Asked once per GI frame (counts for the log). SetGiCutLateLive: test file "gicut=0|1".
[[nodiscard]] bool GiCutLateNow();
[[nodiscard]] bool GiCutLate();
void SetGiCutLateLive(bool on);
// ---- The RT settings window (Dec 2 pm; the author: "all RT options ... their own settings window ... independent of
// other DGI features"). Live values the window sets (addon.cpp SyncRtSettings); the ini keys stay the same.
void SetGiMaxFrames(std::uint32_t frames);  // 0 = the ini value (RtPocGiFrames)
void SetSpecularOcclusionRadius(float metres);  // 0 = the ini value (RtPocSpecOccRadius)
// RT GI's own composite values, used instead of the Global Illumination (SSGI) menu's while RT GI runs:
// intensity (1 = 100 %), fade distance (m, 0 = off), bounce limit (x pixel luminance, 0 = off), view (0 off,
// 1 bounce light only, 2 albedo, 3 albedo source).
[[nodiscard]] float GiIntensity();
[[nodiscard]] float GiFadeDistance();
[[nodiscard]] float GiBounceLimit();
[[nodiscard]] int GiView();
void SetGiComposite(float intensity, float fade_distance, float bounce_limit, int view);
// RT sun shadows' own values: strength (0-1), view (0 off, 1 shadow mask, 2 darkening, 3 sun visibility) and the
// flicker filter (the mask's history over frames, detroit_contact_history).
[[nodiscard]] float ShadowStrength();
[[nodiscard]] int ShadowView();
[[nodiscard]] bool ShadowFilterEnabled();
void SetShadowOptions(float strength, int view, bool filter);
// A line in ReShade.log with the "Detroit RT PoC: " prefix (for code without ReShade's headers, e.g. the adapter).
void LogText(const std::string& text);        // the GI trace's GPU time (logged with the "RT GI:" line)

// ---- Cubemap aiming (RtPocAim=1): the game's baked cubemaps looked up towards ray-traced hits ----
// The game's cubemap pass (pixel shader 0x32EC9A05) of this frame: its set 0 and dynamic offsets
// (b52, b53, b54), bound as set 3 of the aim trace (detroit_rt_reflect_aim).
struct ReflectionAim {
  VkDescriptorSet set = VK_NULL_HANDLE;
  VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
  std::uint32_t dynamic[3] = {};
};
// [renodx-preset1] RtPocAim (read at startup, default 0) and the live switch (the F7 set's
// "not aimed" shot).
[[nodiscard]] bool ReflectionAimEnabled();
void SetReflectionAim(bool on);
// True with this frame's capture when aiming is on; false (the plain ray-traced trace) otherwise.
[[nodiscard]] bool ReflectionAimForFrame(ReflectionAim* aim);
// Sets 0-2 as ReflectionPipelineLayout() (compatible with it), set 3 the cubemap pass's set-0 layout.
[[nodiscard]] VkPipelineLayout ReflectionAimPipelineLayout(const ReflectionTraceInfo& info,
                                                           VkDescriptorSetLayout cube_layout);

// ---- See-through leaves in RT reflections (Dec 8 2026; the author: leaves in RT puddle reflections were flat cards) ----
// [renodx-preset1] RtPocLeaves (read at start, default 1; with RT reflections). Alpha-tested objects (leaves, fences,
// hair cards) whose pixel shader's cut-out test was read at pipeline creation get a table entry and are non-opaque in
// the scene; the reflection trace (detroit_rt_reflect_leaf*) samples the game's own texture at each candidate hit and
// skips the cut-out parts, as the game's shader does. Every other ray type still treats them as opaque.
[[nodiscard]] bool LeavesWanted();
// RtPocMaterials (Dec 8 2026, read at start, default 1; needs RtPocLeaves): reflection hits read the object's own base
// colour texture and are lit by the sun (native RT step 2).
[[nodiscard]] bool MaterialsWanted();
void MaterialShadingConstants(float* out16);
// The game's bindless set (set 1 of its draws: materials b34, textures b12) of the last scene fill, and its layout.
struct LeafBinding {
  VkDescriptorSet set = VK_NULL_HANDLE;
  VkDescriptorSetLayout layout = VK_NULL_HANDLE;
  std::uint32_t dynamic_count = 0u;  // dynamic descriptors in that layout
  // Dec 8 2026 (the game's GI at hits): the game's own dynamic offsets of that set, from this frame's draws (its
  // S_LPV_ARRAY at b58 is a dynamic uniform buffer); 0 where unknown.
  std::array<std::uint32_t, 16> offsets = {};
  // Dec 9 2026: set 5, the cut-out set (the set most of the frame's leaf cut-out draws use; the game's foliage draws use
  // bindless layouts without the GI bindings). The same as set 4 when there is none.
  VkDescriptorSet cut_set = VK_NULL_HANDLE;
  VkDescriptorSetLayout cut_layout = VK_NULL_HANDLE;
  std::uint32_t cut_dynamic_count = 0u;
  std::array<std::uint32_t, 16> cut_offsets = {};
  // Dec 10 2026: set 4 is a bindless layout WITHOUT the game's GI bindings (levels whose main draws use only those,
  // e.g. the Hostage): the trace uses its RT_NO_GAME_GI variant; glass (which needs them) does not run.
  bool no_gi = false;
};
// True when this frame's trace can use the leaf variant (a fill with the game's set and at least one leaf entry).
[[nodiscard]] bool LeafSetForFrame(LeafBinding* leaf);
// Sets 0-2 as ReflectionPipelineLayout(), set 3 the cubemap pass's set-0 layout (or an empty one without aiming),
// set 4 the game's bindless set layout, set 5 the cut-out set's layout (Dec 9 2026).
[[nodiscard]] VkPipelineLayout ReflectionLeafPipelineLayout(const ReflectionTraceInfo& info,
                                                            VkDescriptorSetLayout cube_layout,
                                                            VkDescriptorSetLayout game_layout,
                                                            VkDescriptorSetLayout cut_layout);

// ---- RT reflections on glass (Dec 8 2026, roadmap C1; RtPocGlass, live, default 0 = Off) ----------------------------
// Control's method (RT Gems II ch. 46): the game's own glass (see-through draws whose pixel shader gathers the game's
// cubemaps, S_IBL_ARRAY; static, no cut-out test) gets instance mask 0x08 and a table entry with its positions. At the
// RT reflection pass a glass pass (detroit_rt_glass) finds the nearest glass in front of each pixel's solid surface
// with a camera ray against 0x08 only, traces one mirror ray from it (colours as the reflection rays), and writes
// (RT colour - the game's own cubemap term) x the game's Fresnel weight (DFG LUT, F0) x _fIBLIntensity; the adapter's
// prepare adds it onto the image where the game's glass layer shows glass (detroit_rt_glass_composite). Needs RT
// reflections, the leaf / material set (RtPocLeaves) and this frame's cubemap pass. Nothing changes while it is off.
// Dec 12 2026 (the author: "Glass Reflections should remain hidden in all builds except test build for now, it's too
// buggy"): only test builds show the option and run it; every other build treats RtPocGlass as Off (the default),
// whatever the ini says. Used by ReflectionGlassEnabled, the in-shader set-up, the glass copy and the RT window.
// Dec 13 2026 (the author: "glass reflections should also be added to the release build labeled experimental"): shown in
// every ray-tracing build again, labelled experimental, Off by default (after the in-shader reprojection fix).
inline constexpr bool kGlassReflectionsAllowed = true;
[[nodiscard]] bool ReflectionGlassEnabled();
// RT reflections are wanted (the session's switch): the cheap set-up the glass pass needs (pipeline flags, the
// cubemap pass's set) runs whenever this is true, so the menu can switch glass on live.
[[nodiscard]] bool GlassPossible();
// This frame's cubemap pass set for the glass pass (whether or not RtPocAim aims the reflection rays).
[[nodiscard]] bool GlassAimForFrame(ReflectionAim* aim);
// Test builds: the glass composite's debug view (dgi-refl-test.txt "glassview=": 0 off, 1 tints the pixels it changed,
// 2 shows only the change, x4 around grey).
void SetGlassDebugView(int view);
// The glass history (Dec 9 2026 evening; sssr_runtime, detroit_rt_glass_temporal): on unless test builds'
// dgi-refl-test.txt "glasshist=0" (for flicker comparisons).
[[nodiscard]] bool ReflectionGlassHistory();
// Dec 9 2026 evening: what each RT record did about glass (log "glass records" every 5 s).
// Dec 12 2026 (band-aid item 42): "no bindless set this frame" split by LeafSetForFrame's reason (LastLeafSetFailure):
// none taken on this thread yet, the set freed since, its layout not a known bindless layout, a no-GI set 4.
enum class GlassRecordReason {
  kRan, kSupportPass, kFailed, kNotPrepared, kNoAim, kNoLeafSet, kNoLayout,
  kLeafNoneTaken, kLeafFreed, kLeafLayoutUnknown, kLeafNoGi, kCount
};
// Why the calling thread's last LeafSetForFrame failed (1 none taken, 2 freed, 3 layout unknown; 4 = it succeeded with
// a no-GI set 4; 0 = no failure).
[[nodiscard]] int LastLeafSetFailure();
void NoteGlassRecord(GlassRecordReason reason);
void SetGlassHistoryLive(bool on);
// Test builds: dgi-refl-test.txt "glassall=1" treats every static see-through object on screen as glass (diagnosis).
void SetGlassTestAll(bool on);
// Moving glass rule (Dec 8 2026; test builds' "glassmove="): 0 none, 1 not on characters (default: hair stays out), 2 all.
void SetGlassMovingRule(int rule);
// RT glass second pass (test builds' "glassfog=", "glassconst="): the game's fog on the glass change; the glass shaders'
// own F0 / roughness (off: the RtPocGlassF0 / RtPocGlassRoughness defaults for all).
void SetGlassFog(bool on);
// Test builds' "setforget=0|1" (Dec 9 2026): allocations forget the sets' slot maps (1, default) or not (0; speed A/B).
void SetSetForget(bool on);
// Test builds' "deferslot=0|1" (Dec 9 2026): draw records get their position slot at submit (1, default) or when recorded.
void SetDeferSlots(bool on);
// Bug skim (vulkan) item 8 (Dec 9 2026): binds the game's last compute pipeline of this command buffer again (recorded by
// the RT layer's vkCmdBindPipeline hook on this thread; nothing when unknown). Called after DGI's compute passes.
void RebindGameComputePipeline(VkCommandBuffer command_buffer);
// RT glass fog (Dec 9 2026): the game's froxel fog volume for this frame's glass pass (the view its own fog-reading glass
// draws use, tracked from its descriptor writes), and a generation that changes when a tracked view is destroyed.
// False: none known (or fog off): the glass pass runs without fog.
// Dec 9 2026: the game's DFG LUT (texture 5 of the bindless array) of this frame's glass draws, published by the fill
// (< 100 ms old). sssr_runtime copies it into DGI's own image, which the glass pass reads (any set 4).
[[nodiscard]] bool GlassDfgForFrame(VkImageView* view, VkSampler* sampler, VkImageLayout* layout);
[[nodiscard]] bool GlassFogForFrame(VkImageView* view, VkSampler* sampler, VkImageLayout* layout,
                                    std::uint64_t* generation);
void SetGlassShaderConstants(bool on);
// Test builds' "glasscoarse=0|1|2": coarse colours (colour memory, object / surface averages) on glass: none, capped
// to a Fresnel weight of 0.15, in full. None is the default since Dec 10 2026 (the cells flickered while moving).
void SetGlassCoarse(int rule);
// Test builds' "glassvirtual=0|1" (Dec 10 2026): the glass history reprojects with the reflection's virtual point (1, default)
// or the glass point (0, as before).
void SetGlassVirtual(bool on);
void SetGlassSmall(bool on);
void SetGlassCorner(bool on);
void SetGlassDepthCheck(bool on);
void SetGlassJitterMode(int mode);
// In-shader glass (Dec 12 2026; rt_poc_parts/glass_in_shader.inl): glass pipelines have patched twins (the glass pass
// then writes the glass depth and samples where the game rasterised), and the SSR runtime's publish of the fixed change
// and glass depth images the twins read (both GENERAL, written earlier in the frame than the game's glass draws).
[[nodiscard]] bool GlassInShaderActive();
void PublishGlassInShader(VkDevice device, VkImageView change, VkImageView depth, VkImageView marks);
// The glass match check (Dec 12 2026, test builds): the glass pass's object per pixel and the marks image the game's
// patched glass shaders write (both r32ui, GENERAL), for the composite; published whenever the glass pass ran.
void PublishGlassViews(VkImageView identity, VkImageView marks);
// RT device creation (vulkan_layer rt_device.inl): fragmentStoresAndAtomics was enabled (the match check's marks).
void NoteFragmentStores(bool on);
// Test builds with RtPocGlassCheck=1 (read at device creation): only then is fragmentStoresAndAtomics asked for.
[[nodiscard]] bool GlassCheckRequested();
// Dec 12 2026: the in-shader glass images' size (the glass match check's size line).
void NoteGlassInShaderExtent(std::uint32_t width, std::uint32_t height);
// Dec 12 2026: the game's glass target size (the glass composite's image, last frame); {0, 0} until known.
[[nodiscard]] std::pair<std::uint32_t, std::uint32_t> GlassTargetExtent();
// Test builds' "glassstrong=1": strong glass (F0 above the default, e.g. the Eden Club tubes) gets its ray-traced part in
// full (default: up to plain glass's weight; flat triangle normals make curved strong glass stepped).
void SetGlassStrong(bool on);
// The RT pass (sssr_runtime.cpp RecordRt) after its glass dispatch: this frame's glass image (GENERAL, written by
// compute), taken once by the next RecordGlassComposite.
void PublishGlass(VkImageView delta_view);
// The glass pass's frame words (338 glass pixels found, 339 with a ray-traced colour) are logged with the others.
// Called by the adapter right after the contact pass (adapter_runtime.cpp RecordPrepare): adds this frame's glass
// change (published by the RT pass) onto the prepared colour (rgba16f, GENERAL, compute) where the game's glass layer
// shows glass. Binds its own compute pipeline (the layer restores the game's state). No-op while glass is off.
void RecordGlassComposite(VkCommandBuffer command_buffer, VkImageView color_view, std::uint32_t width,
                          std::uint32_t height);

// ---- Called by the add-on (addon.cpp) -----------------------------------------------
// Registers the ReShade events (pipelines, draws, index buffers, render passes, present).
void Use();

}  // namespace renodx::games::detroitbecomehuman::dlss::rt_poc

#endif  // DETROIT_RT_POC
