#ifndef SRC_DETROITBECOMEHUMAN_HDR_DGI_LOOKS_H_
#define SRC_DETROITBECOMEHUMAN_HDR_DGI_LOOKS_H_

// DGI colour looks (Dec 3 2026, the author: "different color grading options for more
// cinematic/lifelike"). Core add-on only. Each look has a strength (0 = off) and works on
// scene-linear BT.709 light AFTER the game's own per-scene grade and BEFORE the tone
// mapper, so HDR brightness and the peak stay correct. Mid grey (0.18) is never moved, so
// the picture's exposure stays the game's.
//
// Push constants (the core add-on's PsychoV-17 fields are read by no core shader):
//   psychov17_bleaching:   bits 0..6 Film Print %, bits 7..13 Natural %
//   psychov17_hue_restore: bits 0..6 Night Vision %, bit 7 Night Vision light-level view,
//                          bits 8..14 Halation %   (both used in bloom_composite)
//   psychov22_compression: the game's scene exposure, a plain float (Night Vision only)
// An integer below 2^24 is exact in a float. Everything 0 = the game's look.

const vec3 kDgiLumaBt709 = vec3(0.2126, 0.7152, 0.0722);

uint DgiLookCodeA()
{
    return uint(max(shader_injection.psychov17_bleaching, 0.0));
}

uint DgiLookCodeB()
{
    return uint(max(shader_injection.psychov17_hue_restore, 0.0));
}

float DgiFilmPrintStrength() { return float(DgiLookCodeA() & 0x7Fu) * 0.01; }
float DgiNaturalStrength() { return float((DgiLookCodeA() >> 7u) & 0x7Fu) * 0.01; }
float DgiNightVisionStrength() { return float(DgiLookCodeB() & 0x7Fu) * 0.01; }
bool DgiNightVisionDebug() { return ((DgiLookCodeB() >> 7u) & 0x1u) != 0u; }
float DgiHalationStrength() { return float((DgiLookCodeB() >> 8u) & 0x7Fu) * 0.01; }

// The game's scene exposure (core add-on, psychov22_compression; from the effects add-on's camera
// capture, only while Night Vision or its view is on). The game's lighting buffers hold real light
// in cd/m^2 times this value. 0 = unknown.
// Rebuild Phase 7 (Dec 11 2026): a value outside the game's whole exposure range counts as unknown. Every zone and
// cutscene of the game lies within EV ~1-12.5 (notes: Game data scenes), i.e. exposure = 1 / (1.2 x 2^EV) between
// ~0.00015 and ~0.42; with a margin, anything outside 0.0001-0.5 is a bad read, and the looks then do nothing
// instead of judging the light level from it. Inside the range nothing changes.
float DgiSceneExposure()
{
    float exposure = max(shader_injection.psychov22_compression, 0.0);
    return (exposure >= 1.0e-4 && exposure <= 0.5) ? exposure : 0.0;
}

bool DgiSceneLooksActive() { return (DgiLookCodeA() & 0x3FFFu) != 0u; }

// Film Print: a cinema print film's response (modelled on Kodak VISION 2383 as described
// by Kodak's data sheets and print-emulation tools: deep blacks, a shoulder in the
// highlights, cool-leaning shadows and warm highlights, dye ("subtractive") colour that
// gets darker as it gets richer, greens leaning olive). Our own curves, no copied LUT.
vec3 DgiFilmPrint(vec3 color, float strength)
{
    float luma = dot(color, kDgiLumaBt709);
    if (strength <= 0.0 || luma <= 1.0e-6)
    {
        return color;
    }
    float ev = log2(luma / 0.18);

    // 1) Colour balance: cooler shadows, warmer highlights; luminance kept.
    float shadowWeight = 1.0 - smoothstep(-5.0, 0.0, ev);
    float highlightWeight = smoothstep(0.5, 4.5, ev);
    vec3 tint = mix(vec3(1.0), vec3(0.96, 1.0, 1.06), shadowWeight * strength * 0.8)
              * mix(vec3(1.0), vec3(1.05, 1.0, 0.92), highlightWeight * strength * 0.8);
    tint /= dot(tint, kDgiLumaBt709);
    vec3 result = color * tint;

    // 2) Greens lean yellow-olive.
    float greenWeight = clamp(
        (result.g - max(result.r, result.b)) / max(result.g, 1.0e-6), 0.0, 1.0);
    result.r += greenWeight * 0.18 * strength * max(result.g - result.r, 0.0);
    result.b -= greenWeight * 0.10 * strength * result.b;

    // 3) Dye colour: a little richer, and darker where it is strong.
    float resultLuma = dot(result, kDgiLumaBt709);
    float maximum = max(result.r, max(result.g, result.b));
    float minimum = min(result.r, min(result.g, result.b));
    float chroma = maximum > 1.0e-6 ? (maximum - minimum) / maximum : 0.0;
    result = vec3(resultLuma) + (result - vec3(resultLuma)) * (1.0 + 0.12 * strength);
    result *= 1.0 - 0.22 * strength * chroma * chroma;
    result = max(result, vec3(0.0));

    // 4) Print tone: a gentle S in log space around mid grey (slope 1.125 there), deeper
    // shadows (at most -0.5 stop) and a shoulder (at most +0.3 stop) in the highlights.
    float evShift = ev < 0.0 ? 0.5 * tanh(ev / 4.0) : 0.3 * tanh(ev / 2.4);
    return result * exp2(evShift * strength);
}

// Natural: what a good camera or the eye shows. Very bright coloured light fades towards
// white as it gets brighter (the "path to white" of AgX and of real sensors) instead of
// staying neon, and the deepest shadows lose a little colour. Mid-tones (skin) untouched.
vec3 DgiNatural(vec3 color, float strength)
{
    float maximum = max(color.r, max(color.g, color.b));
    if (strength <= 0.0 || maximum <= 1.0e-6)
    {
        return color;
    }
    float luma = dot(color, kDgiLumaBt709);

    // Starts at diffuse white (about 200 nits at the default 203), strongest from ~16x. (The
    // first try started at 1.5x and changed nothing visible in a sunny park or a neon city.)
    float evMaximum = log2(maximum / 0.18);
    float toWhite = strength * 0.9 * smoothstep(2.5, 6.5, evMaximum);
    float whiteLevel = luma + (maximum - luma) * 0.35;
    vec3 result = mix(color, vec3(whiteLevel), toWhite);

    float ev = log2(max(luma, 1.0e-6) / 0.18);
    float shadowFade = strength * 0.3 * (1.0 - smoothstep(-7.0, -3.0, ev));
    float resultLuma = dot(result, kDgiLumaBt709);
    return mix(result, vec3(resultLuma), shadowFade);
}

vec3 DgiApplySceneLooks(vec3 color)
{
    if (!DgiSceneLooksActive())
    {
        return color;
    }
    vec3 result = max(color, vec3(0.0));
    result = DgiNatural(result, DgiNaturalStrength());
    result = DgiFilmPrint(result, DgiFilmPrintStrength());
    return result;
}

#endif  // SRC_DETROITBECOMEHUMAN_HDR_DGI_LOOKS_H_
