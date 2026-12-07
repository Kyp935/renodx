#ifndef SRC_DETROITBECOMEHUMAN_EFFECTS_MOTION_BLUR_EVEN_H_
#define SRC_DETROITBECOMEHUMAN_EFFECTS_MOTION_BLUR_EVEN_H_

// DGI, Dec 3 2026: "Even Motion Blur" (Ultrawide section).
// Detroit's motion blur measures motion in screen pixels. A flat (rectilinear) view
// stretches the picture toward its sides by 1 + tan^2 of the angle off centre, so when
// the camera turns, the sides of a 21:9 picture move up to ~1.4x faster than the middle:
// they cross the blur threshold first and blur longer. Dividing each axis of a motion
// vector by that stretch measures motion as the middle of the screen would see it, so
// the whole picture blurs evenly; the middle itself is unchanged (factor 1 there).
//
// Bits 12..23 of runtime_flags carry tan(half vertical FOV) x 2048 from the main
// camera's projection (0 = off: the factor is exactly 1 and the game's math is kept).
// Used by the three motion-blur passes that read raw motion vectors:
// 0x1AD796FE (half-res prepare), 0x72A4817A (tile max) and 0xC03380A0 (final).
vec2 DgiEvenMotionScale(vec2 pixelCenter, vec2 workSize)
{
    uint code = (CUSTOM_RUNTIME_FLAGS >> 12u) & 0xFFFu;
    if (code == 0u || workSize.x < 1.0 || workSize.y < 1.0)
    {
        return vec2(1.0);
    }
    float tanHalfY = float(code) * (1.0 / 2048.0);
    vec2 tanHalf = vec2(tanHalfY * (workSize.x / workSize.y), tanHalfY);
    vec2 viewPos = (pixelCenter / workSize * 2.0 - vec2(1.0)) * tanHalf;
    return vec2(1.0) / (vec2(1.0) + viewPos * viewPos);
}

#endif  // SRC_DETROITBECOMEHUMAN_EFFECTS_MOTION_BLUR_EVEN_H_
