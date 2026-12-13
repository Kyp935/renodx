// Detroit RT glass in the game's own glass shaders (Dec 12 2026; notes\Features\RT glass.md "In-shader glass").
//
// the author (The Hostage's broken glass): "there has to be a proper way to fix this instead of a bandaid fix". The glass
// pass used to add its reflection change after the fact, wherever its own camera ray found glass in DGI's copy of the
// scene: half a pixel and a TAA jitter away from where the game drew the glass, and before the glass was drawn at all.
// Here the change goes INTO the game's glass pixel shaders instead: before each return of the entry function, the
// shader reads DGI's change image and glass depth image at its own pixel and adds the change to its colour output when
// the stored glass depth is its own fragment's depth. Coverage, jitter, normal maps, fog and draw order are then the
// game's by construction.
//
// Dec 12 2026: the stored "depth" (binding 1) is the glass point's VIEW-SPACE z, compared with the fragment's own
// interp_vfVsPosition.z (the game's vertex shaders bias the clip z per material, so gl_FragCoord.z never matched).
// PatchGlassModule (read-only on the input; returns the patched words or the reason it did not patch):
//   - a fragment entry point, an Output vec4 float at Location 0, a gl_FragCoord Input variable;
//   - adds two read-only storage images at descriptor set `set`, bindings 0 (rgba16f: the change, rgb / |a| =
//     coverage-normalised, as the composite read it) and 1 (rgba32f: the glass plane, view-space normal + n.P; 0 = none);
//   - before every OpReturn of the entry function:
//       pix = ivec2(gl_FragCoord.xy); size = imageSize(depth); inside = all(pix < size)
//       d = imageLoad(depth, inside ? pix : 0).x; c = imageLoad(change, ...)
//       ok = inside && d > 0 && |gl_FragCoord.z - d| <= tolerance * d && |c.a| > 0.01
//       out_color0.rgb += (ok ? 1 : 0) * c.rgb / max(|c.a|, 0.01)
//     (scalar OpSelect times the vector: SPIR-V before 1.4 has no vector select with a scalar condition; no GLSL.std.450
//     instructions, so no import is needed).
// Types the module already declares are reused (SPIR-V forbids duplicate non-aggregate types); new types, constants and
// the two variables go just before the first function, the decorations at the end of the annotations.
//
// Dec 13 2026 (band-aid items 38 and 40): the game's REFRACTIVE glass (the Eden Club tubes, 0x177AF973 / 0x1A0A5C66:
// the only shaders with the strong F0 and the cavity term) packs its colour into an integer output (RGB9E5), so the
// change cannot be added at the end. For a module with an integer output at Location 0 the patch goes inside instead:
// the shader's own cubemap term X (the probe gather) is multiplied once by its Fresnel (F0 x DFG.x + DFG.y, DFG = the
// split-sum LUT g_rb2DTextures[5]); just before that multiply, X becomes X + the change (DGI's ray-traced colour minus the
// cubemap, in the cubemap's own units: the glass pass writes it without Fresnel, intensity or fog for these pixels).
// The game's shader then applies its own F0, DFG, cavity term (material constant c0 and texture s1 at uv1) and
// _fIBLIntensity, which DGI did not have, so the "strong glass capped at plain glass's weight" limit is not needed there.
// Refused unless exactly one such multiply exists. Refractive glass is drawn after the SSR pass ([[Exe materials and
// transparents]] "Refraction"), so the change it reads is this frame's.
//
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <cstring>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace renodx::games::detroitbecomehuman::dlss::glass_spirv {

struct Patched {
  std::vector<std::uint32_t> words;  // empty = not patched
  const char* why = "";              // reason when not patched
  std::uint32_t returns = 0u;        // returns patched
  bool refractive = false;           // Dec 13 2026: integer output, the change added to the cubemap term inside
  bool reprojected = false;          // Dec 13 2026: the plane / change are read where the previous frame saw this glass
};

namespace detail {
constexpr std::uint32_t kMagic = 0x07230203u;
constexpr std::uint32_t kOpName = 5u;  // (+ <cstring> strnlen)
constexpr std::uint32_t kOpString = 7u;
constexpr std::uint32_t kOpCapability = 17u;
constexpr std::uint32_t kOpEntryPoint = 15u;
constexpr std::uint32_t kOpTypeBool = 20u;
constexpr std::uint32_t kOpTypeInt = 21u;
constexpr std::uint32_t kOpTypeFloat = 22u;
constexpr std::uint32_t kOpTypeVector = 23u;
constexpr std::uint32_t kOpTypeImage = 25u;
constexpr std::uint32_t kOpTypePointer = 32u;
constexpr std::uint32_t kOpTypeMatrix = 24u;
constexpr std::uint32_t kOpTypeArray = 28u;
constexpr std::uint32_t kOpTypeStruct = 30u;
constexpr std::uint32_t kOpMatrixTimesVector = 145u;
constexpr std::uint32_t kOpCopyObject = 83u;
constexpr std::uint32_t kOpLogicalOr = 166u;
constexpr std::uint32_t kOpSGreaterThanEqual = 175u;
constexpr std::uint32_t kOpFOrdGreaterThanEqual = 190u;
constexpr std::uint32_t kStorageUniform = 2u;
constexpr std::uint32_t kDecorationOffset = 35u;
constexpr std::uint32_t kOpConstant = 43u;
constexpr std::uint32_t kOpConstantComposite = 44u;
constexpr std::uint32_t kOpFunction = 54u;
constexpr std::uint32_t kOpFunctionEnd = 56u;
constexpr std::uint32_t kOpVariable = 59u;
constexpr std::uint32_t kOpLoad = 61u;
constexpr std::uint32_t kOpStore = 62u;
constexpr std::uint32_t kOpDecorate = 71u;
constexpr std::uint32_t kOpMemberDecorate = 72u;
constexpr std::uint32_t kOpDecorationGroup = 73u;
constexpr std::uint32_t kOpGroupDecorate = 74u;
constexpr std::uint32_t kOpGroupMemberDecorate = 75u;
constexpr std::uint32_t kOpVectorShuffle = 79u;
constexpr std::uint32_t kOpAccessChain = 65u;
constexpr std::uint32_t kOpInBoundsAccessChain = 66u;
constexpr std::uint32_t kOpSampledImage = 86u;
constexpr std::uint32_t kOpImageSampleImplicitLod = 87u;
constexpr std::uint32_t kOpImageSampleExplicitLod = 88u;
constexpr std::uint32_t kOpCompositeExtract = 81u;
constexpr std::uint32_t kOpImageRead = 98u;
constexpr std::uint32_t kOpImageWrite = 99u;
constexpr std::uint32_t kOpCompositeConstruct = 80u;
constexpr std::uint32_t kOpConvertFToU = 109u;
constexpr std::uint32_t kOpImageTexelPointer = 60u;
constexpr std::uint32_t kOpAtomicUMax = 239u;
constexpr std::uint32_t kStorageImage = 11u;
constexpr std::uint32_t kMarkMatched = 0xFFFFFFFEu;  // the largest mark: a match is never replaced (atomic max)
// Not matched, with a stored depth (Dec 12 2026, closest fragment wins): 3 + ((kMarkCloseTop - q) * 2 + farther), q =
// |fragment z / stored z - 1| x 100000 (up to kMarkCloseTop), farther = 1 when the fragment is further than the stored
// point. The atomic max keeps the fragment CLOSEST to the stored depth (before: the furthest, which hid near misses).
constexpr std::uint32_t kMarkCloseTop = 399999u;
constexpr std::uint32_t kOpIAdd = 128u;
constexpr std::uint32_t kOpImageQuerySize = 104u;
constexpr std::uint32_t kOpConvertFToS = 110u;
constexpr std::uint32_t kOpConvertSToF = 111u;
constexpr std::uint32_t kOpDot = 148u;
constexpr std::uint32_t kOpFNegate = 127u;
constexpr std::uint32_t kOpFAdd = 129u;
constexpr std::uint32_t kOpISub = 130u;
constexpr std::uint32_t kOpFSub = 131u;
constexpr std::uint32_t kOpFMul = 133u;
constexpr std::uint32_t kOpFDiv = 136u;
constexpr std::uint32_t kOpVectorTimesScalar = 142u;
constexpr std::uint32_t kOpAll = 155u;
constexpr std::uint32_t kOpLogicalAnd = 167u;
constexpr std::uint32_t kOpSelect = 169u;
constexpr std::uint32_t kOpSLessThan = 177u;
constexpr std::uint32_t kOpFOrdLessThan = 184u;
constexpr std::uint32_t kOpFOrdGreaterThan = 186u;
constexpr std::uint32_t kOpFOrdLessThanEqual = 188u;
constexpr std::uint32_t kOpReturn = 253u;
constexpr std::uint32_t kOpDecorateId = 332u;
constexpr std::uint32_t kOpDecorateString = 5632u;
constexpr std::uint32_t kOpMemberDecorateString = 5633u;

constexpr std::uint32_t kCapabilityImageQuery = 50u;
constexpr std::uint32_t kExecutionFragment = 4u;
constexpr std::uint32_t kStorageUniformConstant = 0u;
constexpr std::uint32_t kStorageInput = 1u;
constexpr std::uint32_t kStorageOutput = 3u;
constexpr std::uint32_t kDecorationBuiltIn = 11u;
constexpr std::uint32_t kDecorationNonWritable = 24u;
constexpr std::uint32_t kDecorationLocation = 30u;
constexpr std::uint32_t kDecorationBinding = 33u;
constexpr std::uint32_t kDecorationDescriptorSet = 34u;
constexpr std::uint32_t kBuiltInFragCoord = 15u;
constexpr std::uint32_t kDim2D = 1u;
constexpr std::uint32_t kFormatRgba32f = 1u;
constexpr std::uint32_t kFormatRgba16f = 2u;
constexpr std::uint32_t kFormatR32f = 3u;
constexpr std::uint32_t kFormatR32ui = 33u;

[[nodiscard]] inline std::uint32_t Op(std::uint32_t opcode, std::uint32_t word_count) {
  return (word_count << 16u) | opcode;
}
[[nodiscard]] inline std::uint32_t FloatBits(float f) {
  std::uint32_t u = 0u;
  std::memcpy(&u, &f, 4u);
  return u;
}
[[nodiscard]] inline bool IsAnnotation(std::uint32_t op) {
  return op == kOpDecorate || op == kOpMemberDecorate || op == kOpDecorationGroup || op == kOpGroupDecorate
         || op == kOpGroupMemberDecorate || op == kOpDecorateId || op == kOpDecorateString
         || op == kOpMemberDecorateString;
}
}  // namespace detail

// `set`: the descriptor set index of DGI's two images. `tolerance`: the relative depth difference still counted as the
// same glass (device depth; reverse-Z depth ~ 1 / distance, so this is the relative distance difference).
// `marks` (Dec 12 2026, the glass match check, test builds; needs fragmentStoresAndAtomics): a third image at binding 2
// (r32ui) where every drawn fragment writes 2 (the stored glass depth is its own) or 1 (another depth / none): where the
// game drew glass, for the composite to compare with DGI's copy. Written with an atomic max: a match (0xFFFFFFFE) is
// never replaced by another fragment of the same pixel (a pane's back face).
// `reproject` (Dec 13 2026, the author: glass reflections vanish while the camera moves): the game draws this (non-refractive)
// glass BEFORE DGI's glass pass of the same frame, so the plane and change it reads are the previous frame's, the plane
// in the previous frame's view space. With `reproject`, the fragment's view position goes through the game's own
// S_PASS (set 2 b53, in every glass shader): this frame's _mInvView to world, the previous frame's _mView (plane test)
// and _mViewJitteredProj (where the previous frame drew it), so the change is read at the previous frame's pixel and
// the plane at the 2x2 texels around it (any match counts: TAA jitter, the plane's half size, edges). Where nothing
// matches nothing is added (the game's own cubemap reflection is there). Refractive glass is drawn after the glass pass
// (this frame's data) and is not reprojected. Without S_PASS in the expected layout the module is patched as before.
[[nodiscard]] inline Patched PatchGlassModule(const std::uint32_t* words, std::size_t count, std::uint32_t set,
                                              float tolerance = 0.002f, bool marks = false, bool reproject = false) {
  using namespace detail;
  Patched p;
  if (words == nullptr || count < 5u || words[0] != kMagic) {
    p.why = "not SPIR-V";
    return p;
  }
  // SPIR-V 1.4+ lists every global an entry point uses in OpEntryPoint (ours too): not handled (the game's are 1.3).
  if (words[1] >= 0x00010400u) {
    p.why = "SPIR-V 1.4 or newer";
    return p;
  }
  std::uint32_t bound = words[3];
  // ---- Pass 1: what the module has.
  std::size_t capability_end = 0u;      // just after the last OpCapability
  std::size_t first_declaration = 0u;   // the first type / constant / global variable (end of the annotations)
  std::size_t first_function = 0u;
  std::uint32_t entry_id = 0u;
  bool has_image_query = false;
  std::uint32_t t_bool = 0u, t_int = 0u, t_float = 0u, t_uint = 0u;
  std::unordered_map<std::uint64_t, std::uint32_t> vectors;   // (component << 32 | count) -> id
  std::unordered_map<std::uint64_t, std::uint32_t> pointers;  // (storage << 32 | pointee) -> id
  std::unordered_map<std::uint32_t, std::uint32_t> var_pointer;  // variable -> pointer type
  std::unordered_map<std::uint32_t, std::uint32_t> var_storage;  // variable -> storage class
  std::unordered_map<std::uint32_t, std::uint32_t> pointer_pointee;
  std::unordered_map<std::uint32_t, std::uint32_t> locations;
  std::unordered_map<std::uint32_t, std::uint32_t> builtins;
  std::unordered_map<std::uint32_t, std::string> names;  // OpName (the game's shaders keep them)
  std::unordered_map<std::uint32_t, std::pair<std::uint32_t, std::uint32_t>> vector_of;  // id -> (component, count)
  struct ImageKey {
    std::uint32_t sampled_type, dim, depth, arrayed, ms, sampled, format;
  };
  std::vector<std::pair<ImageKey, std::uint32_t>> images;
  std::vector<std::size_t> returns;
  bool in_entry = false;
  // Dec 13 2026 (refractive glass): the cubemap term's multiply by its Fresnel. The DFG LUT (g_rb2DTextures[5]) ->
  // its sample -> .x -> F0 x .x (OpVectorTimesScalar) -> + .y (OpFAdd) -> X x that (OpFMul, vec3).
  std::unordered_map<std::uint32_t, std::uint32_t> int_value;  // 32-bit integer constants
  std::unordered_set<std::uint32_t> dfg_ids, dfg_samples, dfg_x, f0_terms, fresnels;
  struct CubeUse {
    std::size_t at = 0u;      // the OpFMul's word index
    std::uint32_t slot = 0u;  // the word holding X (3 or 4)
    std::uint32_t cube = 0u;  // X
  };
  std::vector<CubeUse> cube_uses;
  // Dec 13 2026 (reproject): structs, arrays, member offsets and matrix types, to find the game's S_PASS block.
  std::unordered_map<std::uint32_t, std::vector<std::uint32_t>> struct_members;
  std::unordered_map<std::uint64_t, std::uint32_t> member_offset;  // (struct << 32 | member) -> byte offset
  std::unordered_map<std::uint32_t, std::uint32_t> array_element;
  std::unordered_set<std::uint32_t> matrix_types;
  for (std::size_t i = 5u; i < count;) {
    const std::uint32_t wc = words[i] >> 16u;
    const std::uint32_t op = words[i] & 0xFFFFu;
    if (wc == 0u || i + wc > count) {
      p.why = "bad instruction stream";
      return p;
    }
    const std::uint32_t* w = words + i;
    const bool declaration = (op >= 19u && op <= 39u) || (op >= 41u && op <= 52u)
                             || (op == kOpVariable && first_function == 0u);  // 19-39 types, 41-52 constants
    if (op == kOpName && wc >= 3u) {
      names[w[1]] = std::string(reinterpret_cast<const char*>(w + 2), strnlen(reinterpret_cast<const char*>(w + 2), (wc - 2u) * 4u));
    }
    if (op == kOpCapability) {
      capability_end = i + wc;
      if (wc >= 2u && w[1] == kCapabilityImageQuery) has_image_query = true;
    } else if (op == kOpEntryPoint) {
      if (wc >= 3u && w[1] == kExecutionFragment && entry_id == 0u) entry_id = w[2];
    } else if (op == kOpDecorate && wc >= 4u) {
      if (w[2] == kDecorationLocation) locations[w[1]] = w[3];
      if (w[2] == kDecorationBuiltIn) builtins[w[1]] = w[3];
    } else if (op == kOpMemberDecorate && wc >= 5u && w[3] == kDecorationOffset) {
      member_offset[(static_cast<std::uint64_t>(w[1]) << 32u) | w[2]] = w[4];
    }
    if (op == kOpTypeStruct && wc >= 2u) {
      struct_members[w[1]] = std::vector<std::uint32_t>(w + 2, w + wc);
    } else if (op == kOpTypeArray && wc >= 4u) {
      array_element[w[1]] = w[2];
    } else if (op == kOpTypeMatrix && wc >= 4u && w[3] == 4u) {
      matrix_types.insert(w[1]);
    }
    if (declaration && first_declaration == 0u && first_function == 0u) first_declaration = i;
    switch (op) {
      case kOpTypeBool:
        if (wc >= 2u && t_bool == 0u) t_bool = w[1];
        break;
      case kOpTypeInt:
        if (wc >= 4u && w[2] == 32u && w[3] == 1u && t_int == 0u) t_int = w[1];
        if (wc >= 4u && w[2] == 32u && w[3] == 0u && t_uint == 0u) t_uint = w[1];
        break;
      case kOpTypeFloat:
        if (wc >= 3u && w[2] == 32u && t_float == 0u) t_float = w[1];
        break;
      case kOpTypeVector:
        if (wc >= 4u) {
          vectors.emplace((static_cast<std::uint64_t>(w[2]) << 32u) | w[3], w[1]);
          vector_of[w[1]] = {w[2], w[3]};
        }
        break;
      case kOpTypeImage:
        if (wc >= 9u) images.push_back({{w[2], w[3], w[4], w[5], w[6], w[7], w[8]}, w[1]});
        break;
      case kOpTypePointer:
        if (wc >= 4u) {
          pointers.emplace((static_cast<std::uint64_t>(w[2]) << 32u) | w[3], w[1]);
          pointer_pointee[w[1]] = w[3];
        }
        break;
      case kOpVariable:
        if (wc >= 4u && first_function == 0u) {
          var_pointer[w[2]] = w[1];
          var_storage[w[2]] = w[3];
        }
        break;
      case kOpFunction:
        if (first_function == 0u) first_function = i;
        in_entry = wc >= 3u && w[2] == entry_id && entry_id != 0u;
        break;
      case kOpFunctionEnd:
        in_entry = false;
        break;
      case kOpReturn:
        if (in_entry) returns.push_back(i);
        break;
      default:
        break;
    }
    if (op == kOpConstant && wc >= 4u && (w[1] == t_int || w[1] == t_uint) && w[1] != 0u) {
      int_value[w[2]] = w[3];
    } else if ((op == kOpAccessChain || op == kOpInBoundsAccessChain) && wc >= 5u) {
      const auto n = names.find(w[3]);
      if (n != names.end() && n->second == "g_rb2DTextures") {
        for (std::uint32_t k = 4u; k < wc; ++k) {
          const auto v = int_value.find(w[k]);
          if (v != int_value.end() && v->second == 5u) dfg_ids.insert(w[2]);
        }
      }
    } else if ((op == kOpLoad || op == kOpSampledImage) && wc >= 4u && dfg_ids.count(w[3]) != 0u) {
      dfg_ids.insert(w[2]);
    } else if ((op == kOpImageSampleImplicitLod || op == kOpImageSampleExplicitLod) && wc >= 5u
               && dfg_ids.count(w[3]) != 0u) {
      dfg_samples.insert(w[2]);
    } else if (op == kOpCompositeExtract && wc == 5u && dfg_samples.count(w[3]) != 0u && w[4] == 0u) {
      dfg_x.insert(w[2]);
    } else if (op == kOpVectorTimesScalar && wc >= 5u && dfg_x.count(w[4]) != 0u) {
      f0_terms.insert(w[2]);
    } else if (op == kOpFAdd && wc >= 5u && (f0_terms.count(w[3]) != 0u || f0_terms.count(w[4]) != 0u)) {
      fresnels.insert(w[2]);
    } else if (op == kOpFMul && wc >= 5u) {
      const auto v = vector_of.find(w[1]);
      if (v != vector_of.end() && v->second.first == t_float && v->second.second == 3u) {
        if (fresnels.count(w[4]) != 0u) cube_uses.push_back({i, 3u, w[3]});
        else if (fresnels.count(w[3]) != 0u) cube_uses.push_back({i, 4u, w[4]});
      }
    }
    i += wc;
  }
  if (entry_id == 0u) {
    p.why = "no fragment entry point";
    return p;
  }
  if (first_function == 0u || first_declaration == 0u || capability_end == 0u) {
    p.why = "unexpected module layout";
    return p;
  }
  if (returns.empty()) {
    p.why = "no return in the entry function";
    return p;
  }
  if (t_float == 0u) {
    p.why = "no 32-bit float type";
    return p;
  }
  // The colour output (Location 0, vec4 float), gl_FragCoord and (Dec 12 2026) the game's own view-space position input
  // interp_vfVsPosition (vec3, Location 21 in all 2,057 glass shaders): unbiased by the vertex shaders' ComputeDepthBias
  // (which scales the clip z per material), so the glass match is done in view space, not on gl_FragCoord.z.
  std::uint32_t out_var = 0u, frag_coord = 0u, vs_position = 0u, int_out = 0u;
  for (const auto& [var, storage] : var_storage) {
    const auto ptr = var_pointer.find(var);
    if (ptr == var_pointer.end()) continue;
    const auto pointee = pointer_pointee.find(ptr->second);
    if (pointee == pointer_pointee.end()) continue;
    if (storage == kStorageOutput && pointee->second != 0u
        && (pointee->second == t_uint || pointee->second == t_int)) {
      const auto loc = locations.find(var);
      if (loc != locations.end() && loc->second == 0u) int_out = var;
    }
    const auto vec = vector_of.find(pointee->second);
    const bool float4 = vec != vector_of.end() && vec->second.first == t_float && vec->second.second == 4u;
    if (storage == kStorageOutput && float4) {
      const auto loc = locations.find(var);
      if (loc != locations.end() && loc->second == 0u) out_var = var;
    }
    if (storage == kStorageInput && float4) {
      const auto b = builtins.find(var);
      if (b != builtins.end() && b->second == kBuiltInFragCoord) frag_coord = var;
    }
    const bool float3 = vec != vector_of.end() && vec->second.first == t_float && vec->second.second == 3u;
    if (storage == kStorageInput && float3) {
      const auto n = names.find(var);
      if (n != names.end() && n->second == "interp_vfVsPosition") vs_position = var;
    }
  }
  // Refractive glass (Dec 13 2026): an integer output at Location 0 and exactly one cubemap x Fresnel multiply.
  const bool refract = out_var == 0u && int_out != 0u;
  if (out_var == 0u && !refract) {
    p.why = "no float vec4 output at Location 0";
    return p;
  }
  if (refract && cube_uses.size() != 1u) {
    p.why = cube_uses.empty() ? "integer output, no cubemap x Fresnel term" : "integer output, several cubemap terms";
    return p;
  }
  if (refract) marks = false;  // the match check reads only the composite glass
  if (frag_coord == 0u) {
    p.why = "no gl_FragCoord";
    return p;
  }
  if (vs_position == 0u) {
    p.why = "no interp_vfVsPosition";
    return p;
  }
  // Dec 13 2026 (reproject): the game's S_PASS block variable and its layout (the offsets DGI's camera snapshots read:
  // _EyeData at 0; _mCurrentFrameMatrices at 0, _mPreviousFrameMatrices at 640; in each: _mViewJitteredProj 0, _mView
  // 128, _mInvView 192; mat4 members).
  std::uint32_t pass_var = 0u, t_mat4 = 0u;
  if (reproject && !refract) {
    const auto offset_of = [&](std::uint32_t st, std::uint32_t m) -> std::int64_t {
      const auto it = member_offset.find((static_cast<std::uint64_t>(st) << 32u) | m);
      return it != member_offset.end() ? static_cast<std::int64_t>(it->second) : -1;
    };
    std::uint32_t s_pass = 0u;
    for (const auto& [id, name] : names) {
      if (name == "S_PASS" && struct_members.count(id) != 0u) s_pass = id;
    }
    const auto members = [&](std::uint32_t st) -> const std::vector<std::uint32_t>* {
      const auto it = struct_members.find(st);
      return it != struct_members.end() ? &it->second : nullptr;
    };
    const auto* pass_m = s_pass != 0u ? members(s_pass) : nullptr;
    const auto* eye_m = pass_m != nullptr && !pass_m->empty() ? members((*pass_m)[0]) : nullptr;
    std::uint32_t mats = 0u;
    if (eye_m != nullptr && eye_m->size() >= 2u) {
      const auto a0 = array_element.find((*eye_m)[0]);
      const auto a1 = array_element.find((*eye_m)[1]);
      if (a0 != array_element.end() && a1 != array_element.end() && a0->second == a1->second) mats = a0->second;
    }
    const auto* mat_m = mats != 0u ? members(mats) : nullptr;
    const bool layout_ok = pass_m != nullptr && eye_m != nullptr && mat_m != nullptr && mat_m->size() >= 4u
                           && offset_of(s_pass, 0u) == 0 && offset_of((*pass_m)[0], 0u) == 0
                           && offset_of((*pass_m)[0], 1u) == 640 && offset_of(mats, 0u) == 0
                           && offset_of(mats, 2u) == 128 && offset_of(mats, 3u) == 192
                           && matrix_types.count((*mat_m)[0]) != 0u && (*mat_m)[0] == (*mat_m)[2]
                           && (*mat_m)[0] == (*mat_m)[3];
    if (layout_ok) {
      t_mat4 = (*mat_m)[0];
      for (const auto& [var, storage] : var_storage) {
        if (storage != kStorageUniform) continue;
        const auto ptr = var_pointer.find(var);
        if (ptr == var_pointer.end()) continue;
        const auto pointee = pointer_pointee.find(ptr->second);
        if (pointee == pointer_pointee.end()) continue;
        const auto* block = members(pointee->second);
        if (block != nullptr && !block->empty() && (*block)[0] == s_pass && offset_of(pointee->second, 0u) == 0) {
          pass_var = var;
        }
      }
    }
  }
  const bool reproj = pass_var != 0u && t_mat4 != 0u;

  // ---- New declarations (types reused where they exist).
  std::vector<std::uint32_t> decls;
  const auto fresh = [&bound]() { return bound++; };
  const auto type_vector = [&](std::uint32_t component, std::uint32_t n) {
    const auto key = (static_cast<std::uint64_t>(component) << 32u) | n;
    const auto it = vectors.find(key);
    if (it != vectors.end()) return it->second;
    const std::uint32_t id = fresh();
    decls.insert(decls.end(), {Op(kOpTypeVector, 4u), id, component, n});
    vectors.emplace(key, id);
    return id;
  };
  const auto type_pointer = [&](std::uint32_t storage, std::uint32_t pointee) {
    const auto key = (static_cast<std::uint64_t>(storage) << 32u) | pointee;
    const auto it = pointers.find(key);
    if (it != pointers.end()) return it->second;
    const std::uint32_t id = fresh();
    decls.insert(decls.end(), {Op(kOpTypePointer, 4u), id, storage, pointee});
    pointers.emplace(key, id);
    return id;
  };
  const auto type_image = [&](std::uint32_t format, std::uint32_t sampled_type) {
    const ImageKey key = {sampled_type, kDim2D, 0u, 0u, 0u, 2u, format};
    for (const auto& [k, id] : images) {
      if (k.sampled_type == key.sampled_type && k.dim == key.dim && k.depth == key.depth && k.arrayed == key.arrayed
          && k.ms == key.ms && k.sampled == key.sampled && k.format == key.format) {
        return id;
      }
    }
    const std::uint32_t id = fresh();
    decls.insert(decls.end(), {Op(kOpTypeImage, 9u), id, sampled_type, kDim2D, 0u, 0u, 0u, 2u, format});
    images.push_back({key, id});
    return id;
  };
  const auto constant = [&](std::uint32_t type, std::uint32_t bits) {
    const std::uint32_t id = fresh();
    decls.insert(decls.end(), {Op(kOpConstant, 4u), type, id, bits});
    return id;
  };
  if (t_bool == 0u) {
    t_bool = fresh();
    decls.insert(decls.end(), {Op(kOpTypeBool, 2u), t_bool});
  }
  if (t_int == 0u) {
    t_int = fresh();
    decls.insert(decls.end(), {Op(kOpTypeInt, 4u), t_int, 32u, 1u});
  }
  const std::uint32_t t_vec2 = type_vector(t_float, 2u);
  const std::uint32_t t_vec3 = type_vector(t_float, 3u);
  const std::uint32_t t_vec4 = type_vector(t_float, 4u);
  const std::uint32_t t_ivec2 = type_vector(t_int, 2u);
  const std::uint32_t t_bvec2 = type_vector(t_bool, 2u);
  if (marks && t_uint == 0u) {
    t_uint = fresh();
    decls.insert(decls.end(), {Op(kOpTypeInt, 4u), t_uint, 32u, 0u});
  }
  const std::uint32_t t_change = type_image(kFormatRgba16f, t_float);
  const std::uint32_t t_depth = type_image(kFormatRgba32f, t_float);  // the glass plane (Dec 12 2026; was r32f depth)
  const std::uint32_t p_change = type_pointer(kStorageUniformConstant, t_change);
  const std::uint32_t p_depth = type_pointer(kStorageUniformConstant, t_depth);
  const std::uint32_t c_zero = constant(t_float, 0u);
  const std::uint32_t c_one = constant(t_float, FloatBits(1.f));
  const std::uint32_t c_cover = constant(t_float, FloatBits(0.01f));
  const std::uint32_t c_tolerance = constant(t_float, FloatBits(tolerance));
  const std::uint32_t c_quarter = constant(t_float, FloatBits(0.25f));
  const std::uint32_t c_int_zero = constant(t_int, 0u);
  const std::uint32_t c_ivec2_zero = fresh();
  decls.insert(decls.end(), {Op(kOpConstantComposite, 5u), t_ivec2, c_ivec2_zero, c_int_zero, c_int_zero});
  // Reprojection constants (Dec 13 2026).
  std::uint32_t p_umat4 = 0u, c_i1 = 0u, c_i2 = 0u, c_i3 = 0u, c_half = 0u, c_neg_half = 0u, c_wmin = 0u;
  std::uint32_t c_off10 = 0u, c_off01 = 0u, c_off11 = 0u, c_vec2_half = 0u, c_vec2_zero = 0u;
  if (reproj) {
    p_umat4 = type_pointer(kStorageUniform, t_mat4);
    c_i1 = constant(t_int, 1u);
    c_i2 = constant(t_int, 2u);
    c_i3 = constant(t_int, 3u);
    c_half = constant(t_float, FloatBits(0.5f));
    c_neg_half = constant(t_float, FloatBits(-0.5f));
    c_wmin = constant(t_float, FloatBits(1.0e-6f));
    c_off10 = fresh();
    c_off01 = fresh();
    c_off11 = fresh();
    c_vec2_half = fresh();
    decls.insert(decls.end(), {Op(kOpConstantComposite, 5u), t_ivec2, c_off10, c_i1, c_int_zero});
    decls.insert(decls.end(), {Op(kOpConstantComposite, 5u), t_ivec2, c_off01, c_int_zero, c_i1});
    decls.insert(decls.end(), {Op(kOpConstantComposite, 5u), t_ivec2, c_off11, c_i1, c_i1});
    decls.insert(decls.end(), {Op(kOpConstantComposite, 5u), t_vec2, c_vec2_half, c_half, c_half});
    c_vec2_zero = fresh();
    decls.insert(decls.end(), {Op(kOpConstantComposite, 5u), t_vec2, c_vec2_zero, c_zero, c_zero});
  }
  const std::uint32_t v_change = fresh();
  const std::uint32_t v_depth = fresh();
  decls.insert(decls.end(), {Op(kOpVariable, 4u), p_change, v_change, kStorageUniformConstant});
  decls.insert(decls.end(), {Op(kOpVariable, 4u), p_depth, v_depth, kStorageUniformConstant});
  // The match marks (binding 2).
  std::uint32_t t_marks = 0u, v_marks = 0u, t_uvec4 = 0u, c_uint_zero = 0u, c_uint_one = 0u, c_uint_two = 0u;
  std::uint32_t c_uint_three = 0u, c_ratio_max = 0u, c_ratio_scale = 0u, c_q_top = 0u, c_matched = 0u, p_image_uint = 0u,
                c_scope_device = 0u;
  if (marks) {
    t_uvec4 = type_vector(t_uint, 4u);
    t_marks = type_image(kFormatR32ui, t_uint);
    const std::uint32_t p_marks = type_pointer(kStorageUniformConstant, t_marks);
    c_uint_zero = constant(t_uint, 0u);
    c_uint_one = constant(t_uint, 1u);
    c_uint_two = constant(t_uint, 2u);
    c_uint_three = constant(t_uint, 3u);
    c_matched = constant(t_uint, kMarkMatched);
    c_scope_device = constant(t_uint, 1u);  // Scope Device (semantics: c_uint_zero = relaxed)
    p_image_uint = type_pointer(kStorageImage, t_uint);
    c_ratio_max = constant(t_float, FloatBits(3.99999f));  // |ratio - 1| kept up to this
    c_ratio_scale = constant(t_float, FloatBits(100000.f));
    c_q_top = constant(t_uint, kMarkCloseTop);
    v_marks = fresh();
    decls.insert(decls.end(), {Op(kOpVariable, 4u), p_marks, v_marks, kStorageUniformConstant});
  }
  std::vector<std::uint32_t> annotations = {
      Op(kOpDecorate, 4u), v_change, kDecorationDescriptorSet, set,
      Op(kOpDecorate, 4u), v_change, kDecorationBinding, 0u,
      Op(kOpDecorate, 3u), v_change, kDecorationNonWritable,
      Op(kOpDecorate, 4u), v_depth, kDecorationDescriptorSet, set,
      Op(kOpDecorate, 4u), v_depth, kDecorationBinding, 1u,
      Op(kOpDecorate, 3u), v_depth, kDecorationNonWritable,
  };
  if (marks) {
    annotations.insert(annotations.end(), {Op(kOpDecorate, 4u), v_marks, kDecorationDescriptorSet, set,
                                           Op(kOpDecorate, 4u), v_marks, kDecorationBinding, 2u});
  }

  // ---- The code before each return (new ids every time); refractive glass: once, before the cubemap's Fresnel multiply.
  const std::uint32_t cube_new = refract ? fresh() : 0u;
  const auto code = [&]() {
    std::vector<std::uint32_t> c;
    const auto emit = [&c](std::initializer_list<std::uint32_t> ws) { c.insert(c.end(), ws); };
    // Dec 12 2026 (glass sizes: DGI's glass pass runs at the SSR pass's size, 1280x535, while the game drew its glass at
    // 1505x629 with DLSS; until this no fragment ever matched): the change image has the game's glass target size and
    // is read at this pixel; the plane image has the glass pass's size and is read at this pixel x plane size / change
    // size (the factor changes with the upscaler).
    const std::uint32_t fc = fresh(), fcxy = fresh(), pix = fresh(), vsp = fresh();
    emit({Op(kOpLoad, 4u), t_vec4, fc, frag_coord});
    emit({Op(kOpVectorShuffle, 7u), t_vec2, fcxy, fc, fc, 0u, 1u});
    emit({Op(kOpConvertFToS, 4u), t_ivec2, pix, fcxy});
    emit({Op(kOpLoad, 4u), t_vec3, vsp, vs_position});  // the fragment's view-space position (the game's own)
    const std::uint32_t dimg = fresh(), cimg = fresh(), dsize = fresh(), csize = fresh(), dsize_f = fresh(),
                        csize_f = fresh(), to_plane = fresh(), gxy = fresh(), gpix = fresh();
    emit({Op(kOpLoad, 4u), t_depth, dimg, v_depth});
    emit({Op(kOpLoad, 4u), t_change, cimg, v_change});
    emit({Op(kOpImageQuerySize, 4u), t_ivec2, dsize, dimg});
    emit({Op(kOpImageQuerySize, 4u), t_ivec2, csize, cimg});
    emit({Op(kOpConvertSToF, 4u), t_vec2, dsize_f, dsize});
    emit({Op(kOpConvertSToF, 4u), t_vec2, csize_f, csize});
    emit({Op(kOpFDiv, 5u), t_vec2, to_plane, dsize_f, csize_f});
    emit({Op(kOpFMul, 5u), t_vec2, gxy, fcxy, to_plane});
    emit({Op(kOpConvertFToS, 4u), t_ivec2, gpix, gxy});
    struct MatchResult {
      std::uint32_t ctex, cov, ok3, near_ok, has_depth, ad, adiff, dist, pixc;
    };
    // As before (Dec 12): the change at this pixel, the plane at this pixel x plane size / change size.
    const auto plain_match = [&]() -> MatchResult {
      const std::uint32_t lt_c = fresh(), in_c = fresh(), cpix = fresh(), lt_g = fresh(), in_g = fresh(), pixc = fresh(),
                          inside = fresh();
      emit({Op(kOpSLessThan, 5u), t_bvec2, lt_c, pix, csize});
      emit({Op(kOpAll, 4u), t_bool, in_c, lt_c});
      emit({Op(kOpSelect, 6u), t_ivec2, cpix, lt_c, pix, c_ivec2_zero});
      emit({Op(kOpSLessThan, 5u), t_bvec2, lt_g, gpix, dsize});
      emit({Op(kOpAll, 4u), t_bool, in_g, lt_g});
      emit({Op(kOpSelect, 6u), t_ivec2, pixc, lt_g, gpix, c_ivec2_zero});  // the plane (and marks) texel
      emit({Op(kOpLogicalAnd, 5u), t_bool, inside, in_c, in_g});
      const std::uint32_t plane = fresh(), pn = fresh(), pw = fresh(), ndotp = fresh(), dist = fresh(), nn = fresh(),
                          vz = fresh(), ctex = fresh(), ca = fresh();
      emit({Op(kOpImageRead, 5u), t_vec4, plane, dimg, pixc});
      emit({Op(kOpVectorShuffle, 8u), t_vec3, pn, plane, plane, 0u, 1u, 2u});
      emit({Op(kOpCompositeExtract, 5u), t_float, pw, plane, 3u});
      emit({Op(kOpDot, 5u), t_float, ndotp, pn, vsp});
      emit({Op(kOpFSub, 5u), t_float, dist, ndotp, pw});  // the fragment's distance from DGI's glass plane (< 0: behind it)
      emit({Op(kOpDot, 5u), t_float, nn, pn, pn});
      emit({Op(kOpCompositeExtract, 5u), t_float, vz, vsp, 2u});
      emit({Op(kOpImageRead, 5u), t_vec4, ctex, cimg, cpix});
      emit({Op(kOpCompositeExtract, 5u), t_float, ca, ctex, 3u});
      // |a| and |z - d| without GLSL.std.450: x < 0 ? -x : x.
      const auto abs_of = [&](std::uint32_t x) {
        const std::uint32_t neg = fresh(), is_neg = fresh(), r = fresh();
        emit({Op(kOpFNegate, 4u), t_float, neg, x});
        emit({Op(kOpFOrdLessThan, 5u), t_bool, is_neg, x, c_zero});
        emit({Op(kOpSelect, 6u), t_float, r, is_neg, neg, x});
        return r;
      };
      const std::uint32_t cov = abs_of(ca);
      const std::uint32_t adiff = abs_of(dist);
      const std::uint32_t limit = fresh(), near_ok = fresh(), has_depth = fresh(), has_cover = fresh();
      const std::uint32_t ad = abs_of(vz);  // the fragment's distance along the view (view-space z is negative ahead)
      emit({Op(kOpFMul, 5u), t_float, limit, ad, c_tolerance});
      emit({Op(kOpFOrdLessThanEqual, 5u), t_bool, near_ok, adiff, limit});
      emit({Op(kOpFOrdGreaterThan, 5u), t_bool, has_depth, nn, c_quarter});  // a plane was stored (unit normal)
      emit({Op(kOpFOrdGreaterThan, 5u), t_bool, has_cover, cov, c_cover});
      const std::uint32_t ok1 = fresh(), ok2 = fresh(), ok3 = fresh();
      emit({Op(kOpLogicalAnd, 5u), t_bool, ok1, inside, near_ok});
      emit({Op(kOpLogicalAnd, 5u), t_bool, ok2, ok1, has_depth});
      emit({Op(kOpLogicalAnd, 5u), t_bool, ok3, ok2, has_cover});
      return {ctex, cov, ok3, near_ok, has_depth, ad, adiff, dist, pixc};
    };
    // Dec 13 2026 (reproject): where the previous frame saw this glass. world = this frame's _mInvView x vsp; the plane
    // test in the previous frame's view (_mView); its pixel from the previous and this frame's _mViewJitteredProj (the
    // difference added to gl_FragCoord, so the viewport origin and the y direction are this frame's own: the y sign is
    // the one whose absolute guess lands nearer gl_FragCoord).
    const auto reproj_match = [&]() -> MatchResult {
      const auto abs_of = [&](std::uint32_t x) {
        const std::uint32_t neg = fresh(), is_neg = fresh(), r = fresh();
        emit({Op(kOpFNegate, 4u), t_float, neg, x});
        emit({Op(kOpFOrdLessThan, 5u), t_bool, is_neg, x, c_zero});
        emit({Op(kOpSelect, 6u), t_float, r, is_neg, neg, x});
        return r;
      };
      const auto matrix = [&](std::uint32_t frame, std::uint32_t member) {
        const std::uint32_t ptr = fresh(), m = fresh();
        emit({Op(kOpAccessChain, 9u), p_umat4, ptr, pass_var, c_int_zero, c_int_zero, frame, c_int_zero, member});
        emit({Op(kOpLoad, 4u), t_mat4, m, ptr});
        return m;
      };
      const std::uint32_t inv_view = matrix(c_int_zero, c_i3);
      const std::uint32_t cur_vp = matrix(c_int_zero, c_int_zero);
      const std::uint32_t prev_view = matrix(c_i1, c_i2);
      const std::uint32_t prev_vp = matrix(c_i1, c_int_zero);
      const std::uint32_t v4 = fresh(), world = fresh(), pvs4 = fresh(), pvs = fresh(), pclip = fresh(), cclip = fresh();
      emit({Op(kOpCompositeConstruct, 5u), t_vec4, v4, vsp, c_one});
      emit({Op(kOpMatrixTimesVector, 5u), t_vec4, world, inv_view, v4});
      emit({Op(kOpMatrixTimesVector, 5u), t_vec4, pvs4, prev_view, world});
      emit({Op(kOpVectorShuffle, 8u), t_vec3, pvs, pvs4, pvs4, 0u, 1u, 2u});
      emit({Op(kOpMatrixTimesVector, 5u), t_vec4, pclip, prev_vp, world});
      emit({Op(kOpMatrixTimesVector, 5u), t_vec4, cclip, cur_vp, world});
      // NDC (w guarded: behind the camera or degenerate = no match).
      const std::uint32_t pw4 = fresh(), cw4 = fresh();
      emit({Op(kOpCompositeExtract, 5u), t_float, pw4, pclip, 3u});
      emit({Op(kOpCompositeExtract, 5u), t_float, cw4, cclip, 3u});
      const std::uint32_t w_ok_p = fresh(), w_ok_c = fresh(), w_ok = fresh();
      emit({Op(kOpFOrdGreaterThan, 5u), t_bool, w_ok_p, pw4, c_wmin});
      emit({Op(kOpFOrdGreaterThan, 5u), t_bool, w_ok_c, cw4, c_wmin});
      emit({Op(kOpLogicalAnd, 5u), t_bool, w_ok, w_ok_p, w_ok_c});
      const std::uint32_t pw_s = fresh(), cw_s = fresh(), pxy = fresh(), cxy = fresh(), pndc = fresh(), cndc = fresh();
      emit({Op(kOpSelect, 6u), t_float, pw_s, w_ok_p, pw4, c_one});
      emit({Op(kOpSelect, 6u), t_float, cw_s, w_ok_c, cw4, c_one});
      emit({Op(kOpVectorShuffle, 7u), t_vec2, pxy, pclip, pclip, 0u, 1u});
      emit({Op(kOpVectorShuffle, 7u), t_vec2, cxy, cclip, cclip, 0u, 1u});
      const std::uint32_t pinv = fresh(), cinv = fresh();
      emit({Op(kOpFDiv, 5u), t_float, pinv, c_one, pw_s});
      emit({Op(kOpFDiv, 5u), t_float, cinv, c_one, cw_s});
      emit({Op(kOpVectorTimesScalar, 5u), t_vec2, pndc, pxy, pinv});
      emit({Op(kOpVectorTimesScalar, 5u), t_vec2, cndc, cxy, cinv});
      // The y sign: |(0.5 + 0.5 y) H - fc.y| vs |(0.5 - 0.5 y) H - fc.y|.
      const std::uint32_t cy = fresh(), hy = fresh(), fy = fresh(), ty = fresh(), down = fresh(), up = fresh(),
                          gd0 = fresh(), gu0 = fresh(), ed0 = fresh(), eu0 = fresh();
      emit({Op(kOpCompositeExtract, 5u), t_float, cy, cndc, 1u});
      emit({Op(kOpCompositeExtract, 5u), t_float, hy, csize_f, 1u});
      emit({Op(kOpCompositeExtract, 5u), t_float, fy, fcxy, 1u});
      emit({Op(kOpFMul, 5u), t_float, ty, cy, c_half});
      emit({Op(kOpFAdd, 5u), t_float, down, c_half, ty});
      emit({Op(kOpFSub, 5u), t_float, up, c_half, ty});
      emit({Op(kOpFMul, 5u), t_float, gd0, down, hy});
      emit({Op(kOpFMul, 5u), t_float, gu0, up, hy});
      emit({Op(kOpFSub, 5u), t_float, ed0, gd0, fy});
      emit({Op(kOpFSub, 5u), t_float, eu0, gu0, fy});
      const std::uint32_t ed = abs_of(ed0), eu = abs_of(eu0);
      const std::uint32_t flip = fresh(), sy = fresh(), sv = fresh();
      emit({Op(kOpFOrdLessThan, 5u), t_bool, flip, eu, ed});
      emit({Op(kOpSelect, 6u), t_float, sy, flip, c_neg_half, c_half});
      emit({Op(kOpCompositeConstruct, 5u), t_vec2, sv, c_half, sy});
      // The previous pixel (change image space) and the plane position.
      const std::uint32_t dndc = fresh(), dscaled = fresh(), dpix = fresh(), ppix = fresh(), pg = fresh(), pgm = fresh();
      emit({Op(kOpFSub, 5u), t_vec2, dndc, pndc, cndc});
      emit({Op(kOpFMul, 5u), t_vec2, dscaled, dndc, sv});
      emit({Op(kOpFMul, 5u), t_vec2, dpix, dscaled, csize_f});
      emit({Op(kOpFAdd, 5u), t_vec2, ppix, fcxy, dpix});
      emit({Op(kOpFMul, 5u), t_vec2, pg, ppix, to_plane});
      emit({Op(kOpFSub, 5u), t_vec2, pgm, pg, c_vec2_half});
      // The change texel (inside, not negative).
      const std::uint32_t cpi = fresh(), lt_c = fresh(), ge_c = fresh(), in_c0 = fresh(), in_c1 = fresh(), in_c = fresh(),
                          cpix = fresh(), ctex = fresh(), ca = fresh();
      emit({Op(kOpConvertFToS, 4u), t_ivec2, cpi, ppix});
      emit({Op(kOpSLessThan, 5u), t_bvec2, lt_c, cpi, csize});
      emit({Op(kOpFOrdGreaterThanEqual, 5u), t_bvec2, ge_c, ppix, c_vec2_zero});
      emit({Op(kOpAll, 4u), t_bool, in_c0, lt_c});
      const std::uint32_t ge_all_c = fresh(), in_cw = fresh();
      emit({Op(kOpAll, 4u), t_bool, ge_all_c, ge_c});
      emit({Op(kOpLogicalAnd, 5u), t_bool, in_c1, in_c0, ge_all_c});
      emit({Op(kOpLogicalAnd, 5u), t_bool, in_cw, in_c1, w_ok});
      emit({Op(kOpCopyObject, 4u), t_bool, in_c, in_cw});
      emit({Op(kOpSelect, 6u), t_ivec2, cpix, lt_c, cpi, c_ivec2_zero});
      emit({Op(kOpImageRead, 5u), t_vec4, ctex, cimg, cpix});
      emit({Op(kOpCompositeExtract, 5u), t_float, ca, ctex, 3u});
      const std::uint32_t cov = abs_of(ca);
      // The plane at the 2x2 texels around the previous position: a match on any.
      const std::uint32_t base = fresh(), pz = fresh();
      emit({Op(kOpConvertFToS, 4u), t_ivec2, base, pgm});
      emit({Op(kOpCompositeExtract, 5u), t_float, pz, pvs, 2u});
      const std::uint32_t ad = abs_of(pz);
      const std::uint32_t limit = fresh();
      emit({Op(kOpFMul, 5u), t_float, limit, ad, c_tolerance});
      std::uint32_t any = 0u, first_dist = 0u, first_adiff = 0u, first_depth = 0u, first_near = 0u, first_texel = 0u;
      for (const std::uint32_t off : {0u, c_off10, c_off01, c_off11}) {
        std::uint32_t tp = base;
        if (off != 0u) {
          tp = fresh();
          emit({Op(kOpIAdd, 5u), t_ivec2, tp, base, off});
        }
        const std::uint32_t lt = fresh(), ge = fresh(), lt_all = fresh(), ge_all = fresh(), in_t = fresh(), tpc = fresh();
        emit({Op(kOpSLessThan, 5u), t_bvec2, lt, tp, dsize});
        emit({Op(kOpSGreaterThanEqual, 5u), t_bvec2, ge, tp, c_ivec2_zero});
        emit({Op(kOpAll, 4u), t_bool, lt_all, lt});
        emit({Op(kOpAll, 4u), t_bool, ge_all, ge});
        emit({Op(kOpLogicalAnd, 5u), t_bool, in_t, lt_all, ge_all});
        const std::uint32_t in_t2 = fresh();  // a vector condition (SPIR-V before 1.4: no scalar one for vectors)
        emit({Op(kOpCompositeConstruct, 5u), t_bvec2, in_t2, in_t, in_t});
        emit({Op(kOpSelect, 6u), t_ivec2, tpc, in_t2, tp, c_ivec2_zero});
        const std::uint32_t plane = fresh(), pn = fresh(), pwp = fresh(), ndotp = fresh(), dist = fresh(), nn = fresh();
        emit({Op(kOpImageRead, 5u), t_vec4, plane, dimg, tpc});
        emit({Op(kOpVectorShuffle, 8u), t_vec3, pn, plane, plane, 0u, 1u, 2u});
        emit({Op(kOpCompositeExtract, 5u), t_float, pwp, plane, 3u});
        emit({Op(kOpDot, 5u), t_float, ndotp, pn, pvs});
        emit({Op(kOpFSub, 5u), t_float, dist, ndotp, pwp});
        emit({Op(kOpDot, 5u), t_float, nn, pn, pn});
        const std::uint32_t adiff = abs_of(dist);
        const std::uint32_t near_ok = fresh(), has_depth = fresh(), t1 = fresh(), t2 = fresh();
        emit({Op(kOpFOrdLessThanEqual, 5u), t_bool, near_ok, adiff, limit});
        emit({Op(kOpFOrdGreaterThan, 5u), t_bool, has_depth, nn, c_quarter});
        emit({Op(kOpLogicalAnd, 5u), t_bool, t1, near_ok, has_depth});
        emit({Op(kOpLogicalAnd, 5u), t_bool, t2, t1, in_t});
        if (any == 0u) {
          any = t2;
          first_dist = dist;
          first_adiff = adiff;
          first_depth = has_depth;
          first_near = near_ok;
          first_texel = tpc;
        } else {
          const std::uint32_t merged = fresh();
          emit({Op(kOpLogicalOr, 5u), t_bool, merged, any, t2});
          any = merged;
        }
      }
      const std::uint32_t has_cover = fresh(), ok1 = fresh(), ok3 = fresh();
      emit({Op(kOpFOrdGreaterThan, 5u), t_bool, has_cover, cov, c_cover});
      emit({Op(kOpLogicalAnd, 5u), t_bool, ok1, in_c, any});
      emit({Op(kOpLogicalAnd, 5u), t_bool, ok3, ok1, has_cover});
      return {ctex, cov, ok3, first_near, first_depth, ad, first_adiff, first_dist, first_texel};
    };
    const MatchResult mr = reproj ? reproj_match() : plain_match();
    const std::uint32_t ctex = mr.ctex, cov = mr.cov, ok3 = mr.ok3, near_ok = mr.near_ok, has_depth = mr.has_depth,
                        ad = mr.ad, adiff = mr.adiff, dist = mr.dist, pixc = mr.pixc;
    const std::uint32_t cov_big = fresh(), cov_safe = fresh(), inv = fresh(), on = fresh(), scale = fresh();
    emit({Op(kOpFOrdGreaterThan, 5u), t_bool, cov_big, cov, c_cover});
    emit({Op(kOpSelect, 6u), t_float, cov_safe, cov_big, cov, c_cover});
    emit({Op(kOpFDiv, 5u), t_float, inv, c_one, cov_safe});
    emit({Op(kOpSelect, 6u), t_float, on, ok3, c_one, c_zero});
    emit({Op(kOpFMul, 5u), t_float, scale, inv, on});
    const std::uint32_t crgb = fresh(), delta = fresh();
    emit({Op(kOpVectorShuffle, 8u), t_vec3, crgb, ctex, ctex, 0u, 1u, 2u});
    emit({Op(kOpVectorTimesScalar, 5u), t_vec3, delta, crgb, scale});
    if (refract) {
      // X + the change, used by the Fresnel multiply in X's place (the assembly below swaps the operand).
      emit({Op(kOpFAdd, 5u), t_vec3, cube_new, cube_uses.front().cube, delta});
      return c;
    }
    const std::uint32_t out = fresh(), orgb = fresh(), sum = fresh(), result = fresh();
    emit({Op(kOpLoad, 4u), t_vec4, out, out_var});
    emit({Op(kOpVectorShuffle, 8u), t_vec3, orgb, out, out, 0u, 1u, 2u});
    emit({Op(kOpFAdd, 5u), t_vec3, sum, orgb, delta});
    emit({Op(kOpVectorShuffle, 9u), t_vec4, result, sum, out, 0u, 1u, 2u, 6u});
    emit({Op(kOpStore, 3u), out_var, result});
    if (marks) {
      // kMarkMatched where the stored glass depth is this fragment's own; with a stored depth that is not its own, the
      // closeness code (kMarkCloseTop); 1 without a stored depth: "the game drew glass here".
      // Closeness = the plane distance / the fragment's distance; further = behind DGI's plane.
      const std::uint32_t same = fresh(), safe_ad = fresh(), rel = fresh(), ad_ok = fresh(),
                          r_high = fresh(), r_cl = fresh(), r_scaled = fresh(), r_u = fresh(), inv_q = fresh(),
                          twice = fresh(), farther = fresh(), sbit = fresh(), coded0 = fresh(), coded = fresh(),
                          other = fresh(), mark = fresh(), texel = fresh(), mimg = fresh();
      emit({Op(kOpLogicalAnd, 5u), t_bool, same, near_ok, has_depth});
      emit({Op(kOpFOrdGreaterThan, 5u), t_bool, ad_ok, ad, c_zero});
      emit({Op(kOpSelect, 6u), t_float, safe_ad, ad_ok, ad, c_one});
      emit({Op(kOpFDiv, 5u), t_float, rel, adiff, safe_ad});
      emit({Op(kOpFOrdLessThan, 5u), t_bool, r_high, rel, c_ratio_max});
      emit({Op(kOpSelect, 6u), t_float, r_cl, r_high, rel, c_ratio_max});
      emit({Op(kOpFMul, 5u), t_float, r_scaled, r_cl, c_ratio_scale});
      emit({Op(kOpConvertFToU, 4u), t_uint, r_u, r_scaled});
      emit({Op(kOpISub, 5u), t_uint, inv_q, c_q_top, r_u});
      emit({Op(kOpIAdd, 5u), t_uint, twice, inv_q, inv_q});
      emit({Op(kOpFOrdLessThan, 5u), t_bool, farther, dist, c_zero});
      emit({Op(kOpSelect, 6u), t_uint, sbit, farther, c_uint_one, c_uint_zero});
      emit({Op(kOpIAdd, 5u), t_uint, coded0, twice, sbit});
      emit({Op(kOpIAdd, 5u), t_uint, coded, coded0, c_uint_three});
      emit({Op(kOpSelect, 6u), t_uint, other, has_depth, coded, c_uint_one});
      // An atomic max (Dec 12 2026, fourth run: a pane's back face, drawn after its front face, overwrote the front
      // face's match): a match (the largest value) stays; else the closest fragment's code; else 1.
      emit({Op(kOpSelect, 6u), t_uint, mark, same, c_matched, other});
      (void)texel;
      (void)mimg;
      const std::uint32_t texel_ptr = fresh(), old_mark = fresh();
      emit({Op(kOpImageTexelPointer, 6u), p_image_uint, texel_ptr, v_marks, pixc, c_uint_zero});
      emit({Op(kOpAtomicUMax, 7u), t_uint, old_mark, texel_ptr, c_scope_device, c_uint_zero, mark});
    }
    return c;
  };
  std::vector<std::vector<std::uint32_t>> inserts;
  std::vector<std::uint32_t> cube_insert;
  if (refract) {
    cube_insert = code();
  } else {
    inserts.reserve(returns.size());
    for (std::size_t r = 0u; r < returns.size(); ++r) inserts.push_back(code());
  }

  // ---- Assemble: header, capabilities (+ ImageQuery), ..., annotations + ours, declarations, ours before the first
  // function, functions with the code before each entry return.
  std::vector<std::uint32_t> outw;
  outw.reserve(count + decls.size() + annotations.size() + cube_insert.size()
               + (inserts.empty() ? 0u : inserts.size() * inserts.front().size()) + 8u);
  outw.insert(outw.end(), words, words + 5);
  outw[3] = bound;
  std::size_t next_return = 0u;
  for (std::size_t i = 5u; i < count;) {
    const std::uint32_t wc = words[i] >> 16u;
    if (i == first_declaration) outw.insert(outw.end(), annotations.begin(), annotations.end());
    if (i == first_function) outw.insert(outw.end(), decls.begin(), decls.end());
    if (!refract && next_return < returns.size() && i == returns[next_return]) {
      outw.insert(outw.end(), inserts[next_return].begin(), inserts[next_return].end());
      ++next_return;
    }
    if (refract && i == cube_uses.front().at) {
      outw.insert(outw.end(), cube_insert.begin(), cube_insert.end());
      const std::size_t at = outw.size();
      outw.insert(outw.end(), words + i, words + i + wc);
      outw[at + cube_uses.front().slot] = cube_new;
      i += wc;
      continue;
    }
    outw.insert(outw.end(), words + i, words + i + wc);
    if (i + wc == capability_end && !has_image_query) {
      outw.insert(outw.end(), {Op(kOpCapability, 2u), kCapabilityImageQuery});
    }
    i += wc;
  }
  p.words = std::move(outw);
  p.returns = refract ? 0u : static_cast<std::uint32_t>(returns.size());
  p.refractive = refract;
  p.reprojected = reproj;
  p.why = "patched";
  return p;
}

}  // namespace renodx::games::detroitbecomehuman::dlss::glass_spirv
