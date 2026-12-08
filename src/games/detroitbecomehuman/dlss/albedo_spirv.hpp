/*
 * SPDX-License-Identifier: MIT
 *
 * Albedo finder for Detroit's forward material shaders (RT research, Dec 2 2026; RT-NEXT-AGENT-PROMPT-11
 * section 3d). Header-only and free of Vulkan / ReShade so an offline test can run it over the shader dump.
 *
 * The game lights every surface inside its material pixel shader and never stores the albedo. The albedo
 * is the vec3 that scales the LPV GI term:
 *   (GI * vec3(g_cbPass._fGIIntensity)) * ((ALBEDO * fresnel) * 1.0)
 * In SPIR-V: _fGIIntensity is a named member (OpMemberName) of the pass constants; its value comes from
 * OpCompositeExtract of the loaded block or an OpAccessChain + OpLoad; then OpCompositeConstruct vec3,
 * OpFMul with the GI vector ("scaled GI"), then OpFMul(scaled GI, Y) with
 * Y = OpVectorTimesScalar(OpVectorTimesScalar(ALBEDO, fresnel), 1.0).
 * FindAlbedo returns ALBEDO's id and the word offset just after that last multiply (where a store of
 * the albedo to a new output could go: same block, ALBEDO dominates it). Read-only.
 */

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace renodx::games::detroitbecomehuman::dlss::albedo_spirv {

enum class Kind : std::uint8_t {
  kNotSpirv = 0,     // not a SPIR-V module (or too large to parse)
  kNotFragment,      // no fragment entry point
  kNoGi,             // never reads _fGIIntensity (metals without diffuse, unlit, post-process...)
  kNoChain,          // reads it, but no "scaled GI x Y" multiply was found
  kFoundScalar,      // Y = ALBEDO * scalar (the usual case)
  kFoundVector,      // Y = A * B (two vectors: A is taken; ambiguous)
  kFoundPlain,       // Y has no Fresnel factor: Y is taken as the albedo
  kBadType,          // found, but the value is not a float vec3
  kCount,
};

[[nodiscard]] inline const char* KindName(Kind kind) {
  switch (kind) {
    case Kind::kNotSpirv: return "not SPIR-V";
    case Kind::kNotFragment: return "not a pixel shader";
    case Kind::kNoGi: return "no GI term";
    case Kind::kNoChain: return "GI read without the albedo multiply";
    case Kind::kFoundScalar: return "found";
    case Kind::kFoundVector: return "found (vector factor)";
    case Kind::kFoundPlain: return "found (no Fresnel factor)";
    case Kind::kBadType: return "found, not a vec3";
    default: return "?";
  }
}

[[nodiscard]] inline bool IsFound(Kind kind) {
  return kind == Kind::kFoundScalar || kind == Kind::kFoundVector || kind == Kind::kFoundPlain;
}

struct Result {
  Kind kind = Kind::kNotSpirv;
  std::uint32_t albedo = 0u;      // SPIR-V id of the albedo vec3
  std::uint32_t multiply = 0u;    // id of the "scaled GI x Y" multiply
  std::uint32_t after_word = 0u;  // word offset just after that multiply
  std::uint32_t outputs = 0u;     // fragment outputs with a Location
  std::uint32_t gi_values = 0u;   // values of _fGIIntensity read
};

namespace detail {
constexpr std::uint32_t kOpMemberName = 6u;
constexpr std::uint32_t kOpEntryPoint = 15u;
constexpr std::uint32_t kOpTypeFloat = 22u;
constexpr std::uint32_t kOpTypeVector = 23u;
constexpr std::uint32_t kOpTypeArray = 28u;
constexpr std::uint32_t kOpTypeRuntimeArray = 29u;
constexpr std::uint32_t kOpTypeStruct = 30u;
constexpr std::uint32_t kOpTypePointer = 32u;
constexpr std::uint32_t kOpConstant = 43u;
constexpr std::uint32_t kOpVariable = 59u;
constexpr std::uint32_t kOpLoad = 61u;
constexpr std::uint32_t kOpAccessChain = 65u;
constexpr std::uint32_t kOpInBoundsAccessChain = 66u;
constexpr std::uint32_t kOpDecorate = 71u;
constexpr std::uint32_t kOpCompositeConstruct = 80u;
constexpr std::uint32_t kOpCompositeExtract = 81u;
constexpr std::uint32_t kOpFMul = 133u;
constexpr std::uint32_t kOpVectorTimesScalar = 142u;
constexpr std::uint32_t kDecorationBuiltIn = 11u;
constexpr std::uint32_t kDecorationLocation = 30u;
constexpr std::uint32_t kStorageOutput = 3u;
constexpr std::uint32_t kExecutionFragment = 4u;
constexpr std::uint32_t kFloatOne = 0x3F800000u;

enum TypeKind : std::uint8_t { kTypeOther = 0, kTypeFloat, kTypeVector, kTypeStruct, kTypeArray };
}  // namespace detail

// flags_out (Dec 3 2026, skin lighting): when given, receives the per-id flags (bit 8 = "scaled GI": the GI vector x
// _fGIIntensity, or a value multiplied from it).
[[nodiscard]] inline Result FindAlbedo(const std::uint32_t* words, std::size_t count,
                                       std::vector<std::uint8_t>* flags_out = nullptr) {
  using namespace detail;
  Result r;
  if (words == nullptr || count < 5u || words[0] != 0x07230203u) return r;
  const std::uint32_t bound = words[3];
  if (bound == 0u || bound > (1u << 22u)) return r;

  std::vector<std::uint32_t> type_of(bound, 0u);
  std::vector<std::uint32_t> pointee(bound, 0u);
  std::vector<std::uint8_t> type_kind(bound, kTypeOther);
  std::vector<std::uint32_t> element(bound, 0u);
  std::vector<std::uint32_t> vector_size(bound, 0u);
  std::vector<std::uint8_t> flags(bound, 0u);  // 1 GI value, 2 GI pointer, 4 GI vec3, 8 scaled GI, 16 location, 32 builtin
  std::unordered_map<std::uint32_t, std::vector<std::uint32_t>> members;
  std::unordered_map<std::uint32_t, std::uint32_t> constants;
  std::vector<std::pair<std::uint32_t, std::uint32_t>> gi_members;  // (struct type, member)
  std::vector<std::uint32_t> output_vars;
  struct Def {
    std::uint32_t op;
    std::uint32_t a;
    std::uint32_t b;
  };
  std::unordered_map<std::uint32_t, Def> defs;  // OpFMul / OpVectorTimesScalar
  bool fragment = false;
  std::uint32_t y = 0u;
  std::uint32_t multiply_type = 0u;

  const auto valid = [bound](std::uint32_t id) { return id != 0u && id < bound; };
  const auto is_gi_member = [&gi_members](std::uint32_t type, std::uint32_t member) {
    for (const auto& [t, m] : gi_members) {
      if (t == type && m == member) return true;
    }
    return false;
  };
  // Walks a type through struct / array / vector indexes; true when the last index is _fGIIntensity.
  const auto walk = [&](std::uint32_t type, const std::uint32_t* indexes, std::uint32_t index_count,
                        bool literal) {
    for (std::uint32_t k = 0u; k < index_count; ++k) {
      if (!valid(type)) return false;
      std::uint32_t index = indexes[k];
      if (type_kind[type] == kTypeStruct) {
        if (!literal) {
          const auto c = constants.find(index);
          if (c == constants.end()) return false;
          index = c->second;
        }
        if (k + 1u == index_count && is_gi_member(type, index)) return true;
        const auto m = members.find(type);
        if (m == members.end() || index >= m->second.size()) return false;
        type = m->second[index];
      } else if (type_kind[type] == kTypeArray || type_kind[type] == kTypeVector) {
        type = element[type];
      } else {
        return false;
      }
    }
    return false;
  };

  for (std::size_t i = 5u; i < count;) {
    const std::uint32_t word_count = words[i] >> 16u;
    const std::uint32_t op = words[i] & 0xFFFFu;
    if (word_count == 0u || i + word_count > count) break;
    const std::uint32_t* w = words + i;
    switch (op) {
      case kOpEntryPoint:
        if (word_count >= 3u && w[1] == kExecutionFragment) fragment = true;
        break;
      case kOpMemberName:
        if (word_count >= 4u) {
          const auto* text = reinterpret_cast<const char*>(w + 3);
          const std::size_t limit = (word_count - 3u) * 4u;
          const std::string_view name(text, strnlen(text, limit));
          if (name == "_fGIIntensity") gi_members.emplace_back(w[1], w[2]);
        }
        break;
      case kOpDecorate:
        if (word_count >= 3u && valid(w[1])) {
          if (w[2] == kDecorationLocation) flags[w[1]] |= 16u;
          if (w[2] == kDecorationBuiltIn) flags[w[1]] |= 32u;
        }
        break;
      case kOpTypeFloat:
        if (word_count >= 3u && valid(w[1]) && w[2] == 32u) type_kind[w[1]] = kTypeFloat;
        break;
      case kOpTypeVector:
        if (word_count >= 4u && valid(w[1])) {
          type_kind[w[1]] = kTypeVector;
          element[w[1]] = w[2];
          vector_size[w[1]] = w[3];
        }
        break;
      case kOpTypeArray:
      case kOpTypeRuntimeArray:
        if (word_count >= 3u && valid(w[1])) {
          type_kind[w[1]] = kTypeArray;
          element[w[1]] = w[2];
        }
        break;
      case kOpTypeStruct:
        if (word_count >= 2u && valid(w[1])) {
          type_kind[w[1]] = kTypeStruct;
          members[w[1]].assign(w + 2, w + word_count);
        }
        break;
      case kOpTypePointer:
        if (word_count >= 4u && valid(w[1])) pointee[w[1]] = w[3];
        break;
      case kOpConstant:
        if (word_count >= 4u && valid(w[2])) {
          type_of[w[2]] = w[1];
          constants[w[2]] = w[3];
        }
        break;
      case kOpVariable:
        if (word_count >= 4u && valid(w[2])) {
          type_of[w[2]] = w[1];
          if (w[3] == kStorageOutput) output_vars.push_back(w[2]);
        }
        break;
      case kOpLoad:
        if (word_count >= 4u && valid(w[2])) {
          type_of[w[2]] = w[1];
          if (valid(w[3]) && (flags[w[3]] & 2u) != 0u) {
            flags[w[2]] |= 1u;
            ++r.gi_values;
          }
        }
        break;
      case kOpAccessChain:
      case kOpInBoundsAccessChain:
        if (word_count >= 4u && valid(w[2])) {
          type_of[w[2]] = w[1];
          if (!gi_members.empty() && valid(w[3]) && valid(type_of[w[3]])) {
            if (walk(pointee[type_of[w[3]]], w + 4, word_count - 4u, false)) flags[w[2]] |= 2u;
          }
        }
        break;
      case kOpCompositeExtract:
        if (word_count >= 5u && valid(w[2])) {
          type_of[w[2]] = w[1];
          if (!gi_members.empty() && valid(w[3]) && walk(type_of[w[3]], w + 4, word_count - 4u, true)) {
            flags[w[2]] |= 1u;
            ++r.gi_values;
          }
        }
        break;
      case kOpCompositeConstruct:
        if (word_count >= 4u && valid(w[2])) {
          type_of[w[2]] = w[1];
          bool all = true;
          for (std::uint32_t k = 3u; k < word_count; ++k) all = all && valid(w[k]) && (flags[w[k]] & 1u) != 0u;
          if (all) flags[w[2]] |= 4u;
        }
        break;
      case kOpFMul:
        if (word_count >= 5u && valid(w[2]) && valid(w[3]) && valid(w[4])) {
          type_of[w[2]] = w[1];
          defs[w[2]] = {op, w[3], w[4]};
          const bool gi3 = ((flags[w[3]] | flags[w[4]]) & 4u) != 0u;
          const bool scaled_a = (flags[w[3]] & 8u) != 0u;
          const bool scaled_b = (flags[w[4]] & 8u) != 0u;
          if (gi3) {
            flags[w[2]] |= 8u;
          } else if ((scaled_a != scaled_b) && r.multiply == 0u) {
            r.multiply = w[2];
            r.after_word = static_cast<std::uint32_t>(i + word_count);
            y = scaled_a ? w[4] : w[3];
            multiply_type = w[1];
          }
        }
        break;
      case kOpVectorTimesScalar:
        if (word_count >= 5u && valid(w[2]) && valid(w[3]) && valid(w[4])) {
          type_of[w[2]] = w[1];
          defs[w[2]] = {op, w[3], w[4]};
          // GI vector x _fGIIntensity, or a scaled GI vector times any scalar: still "scaled GI".
          if ((flags[w[4]] & 1u) != 0u || (flags[w[3]] & 8u) != 0u) flags[w[2]] |= 8u;
        }
        break;
      default:
        break;
    }
    i += word_count;
  }

  for (const std::uint32_t v : output_vars) {
    if ((flags[v] & 16u) != 0u && (flags[v] & 32u) == 0u) ++r.outputs;
  }
  if (flags_out != nullptr) *flags_out = flags;
  if (!fragment) {
    r.kind = Kind::kNotFragment;
    return r;
  }
  if (r.gi_values == 0u) {
    r.kind = Kind::kNoGi;
    return r;
  }
  if (r.multiply == 0u) {
    r.kind = Kind::kNoChain;
    return r;
  }
  const auto is_one = [&](std::uint32_t id) {
    const auto c = constants.find(id);
    return c != constants.end() && c->second == kFloatOne && valid(type_of[id]) && type_kind[type_of[id]] == kTypeFloat;
  };
  // Strip "x 1.0" (OpVectorTimesScalar with a constant 1.0).
  for (int k = 0; k < 4; ++k) {
    const auto d = defs.find(y);
    if (d == defs.end() || d->second.op != kOpVectorTimesScalar || !is_one(d->second.b)) break;
    y = d->second.a;
  }
  std::uint32_t value_type = multiply_type;
  const auto d = defs.find(y);
  if (d != defs.end() && d->second.op == kOpVectorTimesScalar) {
    r.albedo = d->second.a;
    r.kind = Kind::kFoundScalar;
    value_type = type_of[y];
  } else if (d != defs.end() && d->second.op == kOpFMul) {
    r.albedo = d->second.a;
    r.kind = Kind::kFoundVector;
    value_type = type_of[y];
  } else {
    r.albedo = y;
    r.kind = Kind::kFoundPlain;
  }
  const bool vec3 = valid(value_type) && type_kind[value_type] == kTypeVector && vector_size[value_type] == 3u
                    && valid(element[value_type]) && type_kind[element[value_type]] == kTypeFloat;
  if (!vec3) r.kind = Kind::kBadType;
  return r;
}

// ---- The game's lighting split (Dec 2 2026 evening, the author: "lets do all of them") ------------------------
// A non-skin material shader writes Location 0 = DIRECT + INDIRECT (0xD5A99586, decompiled):
//   _15074 = mix(vec3(0), DIRECT, vec3(1 - AO * _fAmbiantOcclusionDirectIntensity))
//          + mix(vec3(0), (GI * _fGIIntensity) * ((ALBEDO * fresnel) * 1.0), vec3(1 - AO * _fAmbiantOcclusionIndirectIntensity))
//   out_color0 = vec4(_15074.xyz, 0)
// DIRECT is the light-list loop's sum (the sun is light 0 of the clustered list; lamps too); INDIRECT the baked
// probe GI x albedo. In SPIR-V both mixes are OpExtInst GLSL.std.450 FMix (46); the indirect one's y operand is
// FindAlbedo's "scaled GI x Y" multiply; an OpFAdd adds the two. FindLighting returns those ids and the word offset
// just after the add (where a store of both can go: same block, both dominate it). Read-only.
struct Lighting {
  bool found = false;
  const char* why = "";
  std::uint32_t indirect = 0u;    // id: the indirect (probe GI) mix, vec3, after AO
  std::uint32_t direct = 0u;      // id: the direct mix, vec3, after AO
  // Dec 3 2026 (coloured AO bounce, micro-shadows): the mixes' third operands, vec3s of the factor the game multiplied
  // each by: indirect 1 - AO x _fAmbiantOcclusionIndirectIntensity (1.0 in game: the AO visibility), direct
  // 1 - AO x _fAmbiantOcclusionDirectIntensity (0.33 in game).
  std::uint32_t indirect_ao = 0u;
  std::uint32_t direct_ao = 0u;
  std::uint32_t sum = 0u;         // id: their sum (Location 0's rgb)
  std::uint32_t after_word = 0u;  // word offset just after the add
  std::uint32_t glsl = 0u;        // id of the GLSL.std.450 import
};

[[nodiscard]] inline Lighting FindLighting(const std::uint32_t* words, std::size_t count, const Result& albedo) {
  constexpr std::uint32_t kOpExtInstImport = 11u;
  constexpr std::uint32_t kOpExtInst = 12u;
  constexpr std::uint32_t kOpFAdd = 129u;
  constexpr std::uint32_t kGlslFMix = 46u;
  Lighting l;
  if (!IsFound(albedo.kind) || albedo.multiply == 0u) {
    l.why = "no albedo multiply";
    return l;
  }
  if (words == nullptr || count < 5u || words[0] != 0x07230203u) {
    l.why = "not SPIR-V";
    return l;
  }
  std::unordered_map<std::uint32_t, std::uint32_t> mix_y;     // FMix result -> its y operand
  std::unordered_map<std::uint32_t, std::uint32_t> mix_type;  // FMix result -> its type
  std::unordered_map<std::uint32_t, std::uint32_t> mix_a;     // FMix result -> its a operand (the factor)
  std::unordered_map<std::uint32_t, std::pair<std::uint32_t, std::uint32_t>> vectors;  // type -> (component, size)
  std::uint32_t float32 = 0u;  // the 32-bit float type
  std::uint32_t sum_type = 0u;
  for (std::size_t i = 5u; i < count;) {
    const std::uint32_t word_count = words[i] >> 16u;
    const std::uint32_t op = words[i] & 0xFFFFu;
    if (word_count == 0u || i + word_count > count) break;
    const std::uint32_t* w = words + i;
    if (op == kOpExtInstImport && word_count >= 3u) {
      const auto* text = reinterpret_cast<const char*>(w + 2);
      const std::string_view name(text, strnlen(text, (word_count - 2u) * 4u));
      if (name == "GLSL.std.450") l.glsl = w[1];
    } else if (op == detail::kOpTypeFloat && word_count >= 3u) {
      if (w[2] == 32u && float32 == 0u) float32 = w[1];
    } else if (op == detail::kOpTypeVector && word_count >= 4u) {
      vectors[w[1]] = {w[2], w[3]};
    } else if (op == kOpExtInst && word_count >= 8u && w[3] == l.glsl && w[4] == kGlslFMix) {
      mix_y[w[2]] = w[6];
      mix_type[w[2]] = w[1];
      mix_a[w[2]] = w[7];
      if (w[6] == albedo.multiply && l.indirect == 0u) l.indirect = w[2];
    } else if (op == kOpFAdd && word_count >= 5u && l.indirect != 0u && l.sum == 0u) {
      const bool a = w[3] == l.indirect;
      const bool b = w[4] == l.indirect;
      if (a != b) {
        const std::uint32_t other = a ? w[4] : w[3];
        if (mix_y.count(other) != 0u) {
          l.direct = other;
          l.sum = w[2];
          sum_type = w[1];
          l.after_word = static_cast<std::uint32_t>(i + word_count);
        }
      }
    }
    i += word_count;
  }
  // The patch stores vec4(indirect, dot(direct, vec3 weights)): both must be 32-bit float vec3s (Dec 2 2026 review:
  // a differently shaped shader is left "unknown" rather than given an invalid module).
  const auto is_float3 = [&](std::uint32_t type) {
    const auto v = vectors.find(type);
    return float32 != 0u && v != vectors.end() && v->second.first == float32 && v->second.second == 3u;
  };
  if (l.glsl == 0u) {
    l.why = "no GLSL.std.450";
  } else if (l.indirect == 0u) {
    l.why = "no indirect mix";
  } else if (l.sum == 0u) {
    l.why = "no direct + indirect add";
  } else if (!is_float3(mix_type[l.indirect]) || mix_type[l.direct] != mix_type[l.indirect]
             || sum_type != mix_type[l.indirect]) {
    l.why = "not float vec3s";
  } else {
    l.found = true;
    l.why = "found";
    // (GLSL.std.450 FMix: x, y and a all have the result's type, so both are float vec3s too.)
    l.indirect_ao = mix_a[l.indirect];
    l.direct_ao = mix_a[l.direct];
  }
  return l;
}

// ---- Skin / SSS shaders (Dec 3 2026: lamp contact shadows on faces) ----------------------------------------------
// A skin shader writes Location 0 = the diffuse light before albedo (the game's screen-space SSS blurs it, then
// multiplies by the albedo it writes to Location 2), 0x03D81554 decompiled:
//   _19741 = mix(DIRECT * TINT, DIRECT, vec3(1 - AO * _fAmbiantOcclusionDirectIntensity))
//          + mix(INDIRECT * TINT, INDIRECT, vec3(1 - AO * _fAmbiantOcclusionIndirectIntensity))
//   out_color0 = vec4(_19741.xyz, ...)        TINT = (0.6848, 0.4065, 0.4065): the game's own reddish skin AO
// with INDIRECT = scaled GI x (1 - fresnel) (OpVectorTimesScalar). FindSkinLighting returns the same fields as
// FindLighting: the OpFAdd of two FMix results (float vec3s) that reaches a store to the Location 0 output, the mix
// whose y operand is "scaled GI" (FindAlbedo's flag 8) being the indirect one. Read-only.
[[nodiscard]] inline Lighting FindSkinLighting(const std::uint32_t* words, std::size_t count) {
  constexpr std::uint32_t kOpExtInstImport = 11u;
  constexpr std::uint32_t kOpExtInst = 12u;
  constexpr std::uint32_t kOpFAdd = 129u;
  constexpr std::uint32_t kOpStore = 62u;
  constexpr std::uint32_t kOpVectorShuffle = 79u;
  constexpr std::uint32_t kGlslFMix = 46u;
  Lighting l;
  std::vector<std::uint8_t> gi_flags;
  const Result albedo = FindAlbedo(words, count, &gi_flags);
  if (albedo.kind == Kind::kNotSpirv || albedo.kind == Kind::kNotFragment) {
    l.why = KindName(albedo.kind);
    return l;
  }
  if (albedo.gi_values == 0u) {
    l.why = "no GI term";
    return l;
  }
  const std::uint32_t bound = words[3];
  const auto scaled_gi = [&](std::uint32_t id) { return id < gi_flags.size() && (gi_flags[id] & 8u) != 0u; };
  std::unordered_map<std::uint32_t, std::uint32_t> mix_y, mix_type, mix_a;
  std::unordered_map<std::uint32_t, std::pair<std::uint32_t, std::uint32_t>> vectors;
  std::unordered_map<std::uint32_t, std::uint32_t> location_of;  // decorated id -> Location
  std::unordered_map<std::uint32_t, std::vector<std::uint32_t>> uses;  // value -> shuffles / constructs / extracts
  struct Add {
    std::uint32_t result, a, b, type, after;
  };
  std::vector<Add> adds;
  std::vector<std::pair<std::uint32_t, std::uint32_t>> stores;  // (pointer, value)
  std::uint32_t float32 = 0u;
  for (std::size_t i = 5u; i < count;) {
    const std::uint32_t word_count = words[i] >> 16u;
    const std::uint32_t op = words[i] & 0xFFFFu;
    if (word_count == 0u || i + word_count > count) break;
    const std::uint32_t* w = words + i;
    if (op == kOpExtInstImport && word_count >= 3u) {
      const auto* text = reinterpret_cast<const char*>(w + 2);
      const std::string_view name(text, strnlen(text, (word_count - 2u) * 4u));
      if (name == "GLSL.std.450") l.glsl = w[1];
    } else if (op == detail::kOpDecorate && word_count >= 4u && w[2] == detail::kDecorationLocation) {
      location_of[w[1]] = w[3];
    } else if (op == detail::kOpTypeFloat && word_count >= 3u) {
      if (w[2] == 32u && float32 == 0u) float32 = w[1];
    } else if (op == detail::kOpTypeVector && word_count >= 4u) {
      vectors[w[1]] = {w[2], w[3]};
    } else if (op == kOpExtInst && word_count >= 8u && w[3] == l.glsl && w[4] == kGlslFMix) {
      mix_y[w[2]] = w[6];
      mix_type[w[2]] = w[1];
      mix_a[w[2]] = w[7];
    } else if (op == kOpFAdd && word_count >= 5u && mix_y.count(w[3]) != 0u && mix_y.count(w[4]) != 0u) {
      adds.push_back({w[2], w[3], w[4], w[1], static_cast<std::uint32_t>(i + word_count)});
    } else if (op == kOpVectorShuffle && word_count >= 5u) {
      uses[w[3]].push_back(w[2]);
      uses[w[4]].push_back(w[2]);
    } else if (op == detail::kOpCompositeConstruct && word_count >= 4u) {
      for (std::uint32_t k = 3u; k < word_count; ++k) uses[w[k]].push_back(w[2]);
    } else if (op == detail::kOpCompositeExtract && word_count >= 5u) {
      uses[w[3]].push_back(w[2]);
    } else if (op == kOpStore && word_count >= 3u) {
      stores.emplace_back(w[1], w[2]);
    }
    i += word_count;
  }
  (void)bound;
  const auto is_float3 = [&](std::uint32_t type) {
    const auto v = vectors.find(type);
    return float32 != 0u && v != vectors.end() && v->second.first == float32 && v->second.second == 3u;
  };
  // Values stored to the Location 0 output.
  std::unordered_map<std::uint32_t, bool> stored_to_zero;
  for (const auto& [pointer, value] : stores) {
    const auto loc = location_of.find(pointer);
    if (loc != location_of.end() && loc->second == 0u) stored_to_zero[value] = true;
  }
  // Whether a value reaches such a store through at most 3 shuffles / constructs / extracts.
  const auto reaches_zero = [&](std::uint32_t start) {
    std::vector<std::uint32_t> frontier = {start};
    for (int depth = 0; depth <= 3 && !frontier.empty(); ++depth) {
      std::vector<std::uint32_t> next;
      for (const std::uint32_t id : frontier) {
        if (stored_to_zero.count(id) != 0u) return true;
        const auto u = uses.find(id);
        if (u != uses.end()) next.insert(next.end(), u->second.begin(), u->second.end());
      }
      frontier.swap(next);
    }
    return false;
  };
  if (l.glsl == 0u) {
    l.why = "no GLSL.std.450";
    return l;
  }
  bool any_pair = false;
  for (const Add& add : adds) {
    const bool a_gi = scaled_gi(mix_y[add.a]);
    const bool b_gi = scaled_gi(mix_y[add.b]);
    if (a_gi == b_gi) continue;
    any_pair = true;
    if (!reaches_zero(add.result)) continue;
    if (!is_float3(add.type) || mix_type[add.a] != add.type || mix_type[add.b] != add.type) {
      l.why = "not float vec3s";
      return l;
    }
    l.indirect = a_gi ? add.a : add.b;
    l.direct = a_gi ? add.b : add.a;
    l.indirect_ao = mix_a[l.indirect];
    l.direct_ao = mix_a[l.direct];
    l.sum = add.result;
    l.after_word = add.after;
    l.found = true;
    l.why = "found";
    return l;
  }
  l.why = any_pair ? "direct + indirect add not stored to Location 0" : "no direct + indirect add";
  return l;
}

// ---- Patching (Dec 2, step 2 of option 1) ------------------------------------------------------
// Adds one output (vec4, Location `location`) to a G-buffer pixel shader:
//  - non-skin (5 outputs): at the entry, store (0, 0, 0, a) with a = 0.5 when the shader has no GI term
//    (metals, unlit: no diffuse, so albedo 0 is right) or 0 when the albedo was not found; when found, store
//    (ALBEDO, 1) right after the "scaled GI x Y" multiply. Not-found shaders are not patched (the caller
//    masks the output instead), so `found or no GI` is required.
//  - skin / SSS (6 outputs): the shader already writes its albedo to Location 2 (rgb; alpha = SSS
//    parameters): before each return of the entry function, store (Location 2's rgb, 1).
// Alpha: 1 = albedo, 0.5 = no diffuse, 0 = unknown (also the clear value).
struct Patch {
  bool ok = false;
  const char* why = "";
  std::vector<std::uint32_t> words;
};

namespace detail {
constexpr std::uint32_t kOpFunction = 54u;
constexpr std::uint32_t kOpFunctionEnd = 56u;
constexpr std::uint32_t kOpStore = 62u;
constexpr std::uint32_t kOpConstantComposite = 44u;
constexpr std::uint32_t kOpCompositeInsert = 82u;
constexpr std::uint32_t kOpLabel = 248u;
constexpr std::uint32_t kOpReturn = 253u;
constexpr std::uint32_t kFloatHalf = 0x3F000000u;

[[nodiscard]] inline std::uint32_t Op(std::uint32_t opcode, std::uint32_t word_count) {
  return (word_count << 16u) | opcode;
}
}  // namespace detail

// lighting_location (0 = none; Dec 2 2026 evening): a second added output (vec4) for the lighting split. Every
// patched shader stores (-1, -1, -1, -1) = unknown at its entry; a non-skin shader whose split FindLighting finds
// then stores (INDIRECT rgb, luminance of DIRECT) right after the add (Rec. 709 weights; same units as Location 0).
// info_location (0 = none; Dec 2 2026 evening, item 5): a third added output (vec4; our R8G8B8A8 image): a copy
// of the game's own flags (.r) and scene zone (.g) outputs, exactly as the shader writes them (non-skin: Locations 3
// and 4, both floats = byte / 255). Stored (0, 0, 0, 0) at the entry; after each of the shader's stores to those
// outputs, the value is inserted into ours (OpLoad ours, OpCompositeInsert, OpStore). Copied only when both are float
// outputs; otherwise ours stays 0 = unknown. Dec 3 2026: where the lighting split is found, .b / .a = the AO factors
// the game multiplied its indirect / direct light by (Lighting::indirect_ao / direct_ao, component 0).
[[nodiscard]] inline Patch PatchModule(const std::uint32_t* words, std::size_t count, std::uint32_t location,
                                       bool skin, std::uint32_t lighting_location = 0u,
                                       std::uint32_t info_location = 0u) {
  using namespace detail;
  Patch p;
  if (words == nullptr || count < 5u || words[0] != 0x07230203u) {
    p.why = "not SPIR-V";
    return p;
  }
  Result found;
  Lighting lighting;
  if (!skin) {
    found = FindAlbedo(words, count);
    if (!IsFound(found.kind) && found.kind != Kind::kNoGi) {
      p.why = KindName(found.kind);
      return p;
    }
    if (lighting_location != 0u) lighting = FindLighting(words, count, found);
  } else if (lighting_location != 0u) {
    // Dec 3 2026: the skin shaders' split too (FindSkinLighting), stored with a = -1 - luminance(DIRECT) so every older
    // reader still sees "unknown" (a < 0) and only the contact pass's lamp shadows decode it.
    lighting = FindSkinLighting(words, count);
  }
  std::uint32_t bound = words[3];

  // Pass 1: what the module already has.
  std::size_t entry_offset = 0u, first_decorate_end = 0u, first_function = 0u;
  std::uint32_t entry_id = 0u;
  std::uint32_t float_type = 0u, vec4_type = 0u, out_vec4_pointer = 0u;
  std::uint32_t const_one = 0u, const_half = 0u, const_zero = 0u;
  std::unordered_map<std::uint32_t, std::uint32_t> locations;  // id -> Location
  std::unordered_map<std::uint32_t, std::uint32_t> var_type;   // Output variable -> pointer type
  std::unordered_map<std::uint32_t, std::uint32_t> pointer_storage, pointer_pointee;
  std::unordered_map<std::uint32_t, std::pair<std::uint32_t, std::uint32_t>> vectors;  // id -> (component, size)
  bool in_entry = false;
  bool entry_label_seen = false;
  std::size_t init_offset = 0u;
  std::vector<std::size_t> returns;
  struct OutputStore {
    std::size_t after = 0u;      // word offset just after the store
    std::uint32_t pointer = 0u;  // the output variable
    std::uint32_t value = 0u;
  };
  std::vector<OutputStore> output_stores;  // every OpStore to an Output variable (info_location)
  for (std::size_t i = 5u; i < count;) {
    const std::uint32_t wc = words[i] >> 16u;
    const std::uint32_t op = words[i] & 0xFFFFu;
    if (wc == 0u || i + wc > count) {
      p.why = "bad instruction stream";
      return p;
    }
    const std::uint32_t* w = words + i;
    switch (op) {
      case kOpEntryPoint:
        if (wc >= 3u && w[1] == kExecutionFragment && entry_offset == 0u) {
          entry_offset = i;
          entry_id = w[2];
        }
        break;
      case kOpDecorate:
        if (first_decorate_end == 0u) first_decorate_end = i + wc;
        if (wc >= 4u && w[2] == kDecorationLocation) locations[w[1]] = w[3];
        break;
      case kOpTypeFloat:
        if (wc >= 3u && w[2] == 32u && float_type == 0u) float_type = w[1];
        break;
      case kOpTypeVector:
        if (wc >= 4u) vectors[w[1]] = {w[2], w[3]};
        break;
      case kOpTypePointer:
        if (wc >= 4u) {
          pointer_storage[w[1]] = w[2];
          pointer_pointee[w[1]] = w[3];
        }
        break;
      case kOpConstant:
        if (wc == 4u && w[1] == float_type && float_type != 0u) {
          if (w[3] == kFloatOne && const_one == 0u) const_one = w[2];
          if (w[3] == kFloatHalf && const_half == 0u) const_half = w[2];
          if (w[3] == 0u && const_zero == 0u) const_zero = w[2];
        }
        break;
      case kOpVariable:
        if (wc >= 4u && w[3] == kStorageOutput) var_type[w[2]] = w[1];
        break;
      case kOpFunction:
        if (first_function == 0u) first_function = i;
        if (wc >= 3u && w[2] == entry_id && entry_id != 0u) in_entry = true;
        break;
      case kOpFunctionEnd:
        in_entry = false;
        break;
      case kOpLabel:
        if (in_entry && !entry_label_seen) entry_label_seen = true;
        break;
      case kOpReturn:
        if (in_entry) returns.push_back(i);
        break;
      case kOpStore:
        if (info_location != 0u && wc >= 3u) output_stores.push_back({i + wc, w[1], w[2]});
        break;
      default:
        break;
    }
    // The init store: before the entry block's first instruction that is not an OpLabel / OpVariable.
    if (in_entry && entry_label_seen && init_offset == 0u && op != kOpLabel && op != kOpVariable
        && op != kOpFunction) {
      init_offset = i;
    }
    i += wc;
  }
  if (entry_offset == 0u || first_decorate_end == 0u || first_function == 0u || init_offset == 0u
      || float_type == 0u) {
    p.why = "module layout not understood";
    return p;
  }
  for (const auto& [id, loc] : locations) {
    if ((loc == location || (lighting_location != 0u && loc == lighting_location)
         || (info_location != 0u && loc == info_location))
        && var_type.count(id) != 0u) {
      p.why = "location already used";
      return p;
    }
  }
  for (const auto& [id, v] : vectors) {
    if (v.first == float_type && v.second == 4u) {
      vec4_type = id;
      break;
    }
  }
  if (vec4_type != 0u) {
    for (const auto& [id, storage] : pointer_storage) {
      if (storage == kStorageOutput && pointer_pointee[id] == vec4_type) {
        out_vec4_pointer = id;
        break;
      }
    }
  }
  std::uint32_t skin_source = 0u;  // the Location 2 output variable (vec4)
  if (skin) {
    for (const auto& [id, loc] : locations) {
      if (loc != 2u) continue;
      const auto t = var_type.find(id);
      if (t != var_type.end() && pointer_pointee[t->second] == vec4_type && vec4_type != 0u) skin_source = id;
    }
    if (skin_source == 0u || returns.empty()) {
      p.why = "no vec4 Location 2 output / no return";
      return p;
    }
  }

  // New ids and global declarations (before the first function: types, constants, the variable).
  std::vector<std::uint32_t> globals;
  if (vec4_type == 0u) {
    vec4_type = bound++;
    globals.insert(globals.end(), {Op(kOpTypeVector, 4u), vec4_type, float_type, 4u});
  }
  if (out_vec4_pointer == 0u) {
    out_vec4_pointer = bound++;
    globals.insert(globals.end(), {Op(kOpTypePointer, 4u), out_vec4_pointer, kStorageOutput, vec4_type});
  }
  const auto constant = [&](std::uint32_t& id, std::uint32_t bits) {
    if (id != 0u) return;
    id = bound++;
    globals.insert(globals.end(), {Op(kOpConstant, 4u), float_type, id, bits});
  };
  constant(const_one, kFloatOne);
  constant(const_zero, 0u);
  const bool no_gi = !skin && found.kind == Kind::kNoGi;
  if (no_gi) constant(const_half, kFloatHalf);
  const std::uint32_t init_value = bound++;
  globals.insert(globals.end(), {Op(kOpConstantComposite, 7u), vec4_type, init_value, const_zero, const_zero,
                                 const_zero, no_gi ? const_half : const_zero});
  const std::uint32_t out_var = bound++;
  globals.insert(globals.end(), {Op(kOpVariable, 4u), out_vec4_pointer, out_var, kStorageOutput});
  // The lighting split's output: its unknown value, and (when found) the luminance weights.
  std::uint32_t light_var = 0u, light_unknown = 0u, luma_weights = 0u, const_minus_one = 0u;
  if (lighting_location != 0u) {
    const_minus_one = bound++;
    globals.insert(globals.end(), {Op(kOpConstant, 4u), float_type, const_minus_one, 0xBF800000u});
    light_unknown = bound++;
    globals.insert(globals.end(), {Op(kOpConstantComposite, 7u), vec4_type, light_unknown, const_minus_one,
                                   const_minus_one, const_minus_one, const_minus_one});
    light_var = bound++;
    globals.insert(globals.end(), {Op(kOpVariable, 4u), out_vec4_pointer, light_var, kStorageOutput});
    if (lighting.found) {
      std::uint32_t vec3_type = 0u;
      for (const auto& [id, v] : vectors) {
        if (v.first == float_type && v.second == 3u) {
          vec3_type = id;
          break;
        }
      }
      if (vec3_type == 0u) {
        vec3_type = bound++;
        globals.insert(globals.end(), {Op(kOpTypeVector, 4u), vec3_type, float_type, 3u});
      }
      const std::uint32_t r_weight = bound++;
      const std::uint32_t g_weight = bound++;
      const std::uint32_t b_weight = bound++;
      globals.insert(globals.end(), {Op(kOpConstant, 4u), float_type, r_weight, 0x3E59B3D0u});  // 0.2126
      globals.insert(globals.end(), {Op(kOpConstant, 4u), float_type, g_weight, 0x3F371759u});  // 0.7152
      globals.insert(globals.end(), {Op(kOpConstant, 4u), float_type, b_weight, 0x3D93DD98u});  // 0.0722
      luma_weights = bound++;
      globals.insert(globals.end(),
                     {Op(kOpConstantComposite, 6u), vec3_type, luma_weights, r_weight, g_weight, b_weight});
    }
  }
  // The material info output (item 5): the game's flags and scene zone outputs (non-skin Locations 3 and 4), both
  // float outputs, copied into .r / .g of ours.
  std::uint32_t info_var = 0u, info_zero = 0u, flags_var = 0u, zone_var = 0u;
  if (info_location != 0u) {
    const std::uint32_t flags_location = skin ? 4u : 3u;
    const std::uint32_t zone_location = skin ? 5u : 4u;
    for (const auto& [id, loc] : locations) {
      const auto t = var_type.find(id);
      if (t == var_type.end() || pointer_pointee[t->second] != float_type) continue;
      if (loc == flags_location) flags_var = id;
      if (loc == zone_location) zone_var = id;
    }
    info_zero = bound++;
    globals.insert(globals.end(), {Op(kOpConstantComposite, 7u), vec4_type, info_zero, const_zero, const_zero,
                                   const_zero, const_zero});
    info_var = bound++;
    globals.insert(globals.end(), {Op(kOpVariable, 4u), out_vec4_pointer, info_var, kStorageOutput});
  }

  // Insertions, each before the instruction at an offset (stable order for equal offsets).
  struct Insert {
    std::size_t offset;
    int order;
    std::vector<std::uint32_t> words;
  };
  std::vector<Insert> inserts;
  inserts.push_back({first_decorate_end, 0, {Op(kOpDecorate, 4u), out_var, kDecorationLocation, location}});
  inserts.push_back({first_function, 0, globals});
  inserts.push_back({init_offset, 0, {Op(kOpStore, 3u), out_var, init_value}});
  if (light_var != 0u) {
    inserts.push_back({first_decorate_end, 0, {Op(kOpDecorate, 4u), light_var, kDecorationLocation, lighting_location}});
    inserts.push_back({init_offset, 0, {Op(kOpStore, 3u), light_var, light_unknown}});
    if (lighting.found && luma_weights != 0u) {
      constexpr std::uint32_t kOpDot = 148u;
      const std::uint32_t luma = bound++;
      const std::uint32_t value = bound++;
      if (!skin) {
        inserts.push_back({lighting.after_word, 2,
                           {Op(kOpDot, 5u), float_type, luma, lighting.direct, luma_weights,
                            Op(kOpCompositeConstruct, 5u), vec4_type, value, lighting.indirect, luma,
                            Op(kOpStore, 3u), light_var, value}});
      } else {
        // Skin (Dec 3 2026): a = -1 - luminance(DIRECT).
        constexpr std::uint32_t kOpFSub = 131u;
        const std::uint32_t encoded = bound++;
        inserts.push_back({lighting.after_word, 2,
                           {Op(kOpDot, 5u), float_type, luma, lighting.direct, luma_weights,
                            Op(kOpFSub, 5u), float_type, encoded, const_minus_one, luma,
                            Op(kOpCompositeConstruct, 5u), vec4_type, value, lighting.indirect, encoded,
                            Op(kOpStore, 3u), light_var, value}});
      }
    }
  }
  if (info_var != 0u) {
    inserts.push_back({first_decorate_end, 0, {Op(kOpDecorate, 4u), info_var, kDecorationLocation, info_location}});
    inserts.push_back({init_offset, 0, {Op(kOpStore, 3u), info_var, info_zero}});
    if (flags_var != 0u && zone_var != 0u) {
      for (const auto& store : output_stores) {
        if (store.pointer != flags_var && store.pointer != zone_var) continue;
        const std::uint32_t old_value = bound++;
        const std::uint32_t new_value = bound++;
        inserts.push_back({store.after, 3,
                           {Op(kOpLoad, 4u), vec4_type, old_value, info_var, Op(kOpCompositeInsert, 6u), vec4_type,
                            new_value, store.value, old_value, store.pointer == flags_var ? 0u : 1u,
                            Op(kOpStore, 3u), info_var, new_value}});
      }
    }
    // Dec 3 2026: the AO factors the game applied (the mixes' a operands, component 0) into .b (indirect) and .a
    // (direct), at the split's store (the factors dominate it: they feed the mixes before the add).
    if (lighting.found && lighting.indirect_ao != 0u && lighting.direct_ao != 0u) {
      const std::uint32_t indirect_factor = bound++;
      const std::uint32_t direct_factor = bound++;
      const std::uint32_t old_value = bound++;
      const std::uint32_t with_indirect = bound++;
      const std::uint32_t new_value = bound++;
      inserts.push_back({lighting.after_word, 4,
                         {Op(kOpCompositeExtract, 5u), float_type, indirect_factor, lighting.indirect_ao, 0u,
                          Op(kOpCompositeExtract, 5u), float_type, direct_factor, lighting.direct_ao, 0u,
                          Op(kOpLoad, 4u), vec4_type, old_value, info_var,
                          Op(kOpCompositeInsert, 6u), vec4_type, with_indirect, indirect_factor, old_value, 2u,
                          Op(kOpCompositeInsert, 6u), vec4_type, new_value, direct_factor, with_indirect, 3u,
                          Op(kOpStore, 3u), info_var, new_value}});
    }
  }
  if (!skin && IsFound(found.kind)) {
    const std::uint32_t value = bound++;
    inserts.push_back({found.after_word, 1,
                       {Op(kOpCompositeConstruct, 5u), vec4_type, value, found.albedo, const_one, Op(kOpStore, 3u),
                        out_var, value}});
  }
  if (skin) {
    for (const std::size_t r : returns) {
      const std::uint32_t loaded = bound++;
      const std::uint32_t value = bound++;
      inserts.push_back({r, 1,
                         {Op(kOpLoad, 4u), vec4_type, loaded, skin_source, Op(kOpCompositeInsert, 6u), vec4_type, value,
                          const_one, loaded, 3u, Op(kOpStore, 3u), out_var, value}});
    }
  }
  std::sort(inserts.begin(), inserts.end(), [](const Insert& a, const Insert& b) {
    return a.offset != b.offset ? a.offset < b.offset : a.order < b.order;
  });

  // Copy with the insertions; the entry point gains the new interface variable.
  p.words.reserve(count + 64u);
  p.words.insert(p.words.end(), words, words + 5);
  p.words[3] = bound;
  std::size_t next = 0u;
  for (std::size_t i = 5u; i <= count;) {
    while (next < inserts.size() && inserts[next].offset == i) {
      p.words.insert(p.words.end(), inserts[next].words.begin(), inserts[next].words.end());
      ++next;
    }
    if (i == count) break;
    const std::uint32_t wc = words[i] >> 16u;
    if (i == entry_offset) {
      p.words.push_back(Op(kOpEntryPoint, wc + 1u + (light_var != 0u ? 1u : 0u) + (info_var != 0u ? 1u : 0u)));
      p.words.insert(p.words.end(), words + i + 1, words + i + wc);
      p.words.push_back(out_var);
      if (light_var != 0u) p.words.push_back(light_var);
      if (info_var != 0u) p.words.push_back(info_var);
    } else {
      p.words.insert(p.words.end(), words + i, words + i + wc);
    }
    i += wc;
  }
  if (next != inserts.size()) {
    p.words.clear();
    p.why = "insertion point not on an instruction boundary";
    return p;
  }
  p.ok = true;
  return p;
}

}  // namespace renodx::games::detroitbecomehuman::dlss::albedo_spirv
