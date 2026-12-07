#ifndef SRC_DETROITBECOMEHUMAN_EFFECTS_MOTION_BLUR_SHUTTER_H_
#define SRC_DETROITBECOMEHUMAN_EFFECTS_MOTION_BLUR_SHUTTER_H_

// DGI, Dec 3 2026: "Motion Blur Shutter" and "Motion Blur Quality" (effects add-on, Motion Blur section).
//
// The settings ride in the EFFECTS add-on's ShaderInjectData::psychov17_bleaching. The two add-ons have separate push
// constants and no effects-add-on shader reads the PsychoV fields (the core add-on's own copy carries its colour looks
// in this field). An integer below 2^24, exact in a float (addon.cpp, MotionBlurCode()):
//   bits 0..12  shutter: the part of one rendered frame's motion a streak covers, x 1024. 0 = the game's own length.
//   bit  13     Motion Blur Quality "Improved" (the reconstruction filter in the final pass, 0xC03380A0).
//   bits 14..23 unused (0).
// 0 = the game's motion blur, bit for bit (both settings at Game, or the mod switched off).
//
// Units. The raw motion vectors are the fraction of the screen something moved during one rendered frame (the
// upscalers get them with a scale of minus the render size: dlss/taa_contract.hpp GetNgxMotionVectorScale). The game
// turns them into half-resolution pixels, v = mv x _vfFbHalfSizes x (0.25 x _vfMbParams.y), and samples from -v to +v,
// so its streak is 2|v| = 0.5 x _vfMbParams.y x the motion of one frame: a 180-degree shutter times the game's own
// strength y. A DGI shutter replaces the factor 0.25 x y by shutter / 2, in the three passes that read raw motion
// vectors (prepare 0x1AD796FE, tile max 0x72A4817A, final 0xC03380A0) and before their clamps, so the tile maps and the
// per-pixel values agree (the same pattern as Even Motion Blur, motion_blur_even.h). Camera (0.5, code 512) gives
// exactly 0.25: the game's own factor when y = 1.

#define DGI_MOTION_BLUR_CODE uint(max(shader_injection.psychov17_bleaching, 0.0))

// The game's velocity factor (0.25 x _vfMbParams.y), or the DGI shutter's. When the game's own factor is 0 (its
// strength y at 0, for example if it switches the blur off for a frame or a camera cut), a DGI shutter keeps it 0 too
// (review, Dec 3 2026): the shutter changes how long the game's blur is, never whether there is any.
float DgiMotionBlurVelocityFactor(float gameFactor)
{
    uint shutter = DGI_MOTION_BLUR_CODE & 0x1FFFu;
    return (shutter == 0u || !(abs(gameFactor) > 0.0)) ? gameFactor : float(shutter) * (0.5 / 1024.0);
}

// The game clamps each axis on its own (+-16 half-resolution pixels = one 32 px tile, the reach of its neighbour max;
// +-32 in the final pass). With a DGI shutter, longer streaks reach that box more often, so the vector is first
// shortened as a whole to fit it and keeps its direction. With the game's shutter this is the game's clamp alone.
vec2 DgiClampMotion(vec2 velocity, float limit)
{
    if ((DGI_MOTION_BLUR_CODE & 0x1FFFu) != 0u)
    {
        float largest = max(abs(velocity.x), abs(velocity.y));
        if (largest > limit)
        {
            velocity *= limit / largest;
        }
    }
    return clamp(velocity, vec2(-limit), vec2(limit));
}

bool DgiMotionBlurImproved()
{
    return (DGI_MOTION_BLUR_CODE & 0x2000u) != 0u;
}

// bit 14: test-only view of the velocities the final pass can read (dgi-motion-blur-test.txt "debug=1"; no menu).
bool DgiMotionBlurDebug()
{
    return (DGI_MOTION_BLUR_CODE & 0x4000u) != 0u;
}

// bit 15: test-only view of Improved's own values ("debug=2").
bool DgiMotionBlurDebugInternals()
{
    return (DGI_MOTION_BLUR_CODE & 0x8000u) != 0u;
}

#endif  // SRC_DETROITBECOMEHUMAN_EFFECTS_MOTION_BLUR_SHUTTER_H_
