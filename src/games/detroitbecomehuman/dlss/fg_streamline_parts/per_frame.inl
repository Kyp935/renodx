// fg_streamline.cpp part: per frame: guarded calls, the game's camera, switching DLSS-G on and off, gap frames. Included at its original place in fg_streamline.cpp (rebuild Phase 5,
// Dec 13 2026: moved unchanged, in the same order; not a standalone header).
// ---- Per frame (step 4) --------------------------------------------------------------------
namespace {

sl::Result GuardedNewFrameToken(
    PFun_slGetNewFrameToken* fn, sl::FrameToken** token, const std::uint32_t* index, DWORD* fault) {
  __try {
    return fn(*token, index);
  } __except (EXCEPTION_EXECUTE_HANDLER) {
    *fault = GetExceptionCode();
    return sl::Result::eErrorExceptionHandler;
  }
}

sl::Result GuardedSetConstants(
    PFun_slSetConstants* fn, const sl::Constants& constants, const sl::FrameToken& token,
    const sl::ViewportHandle& viewport, DWORD* fault) {
  __try {
    return fn(constants, token, viewport);
  } __except (EXCEPTION_EXECUTE_HANDLER) {
    *fault = GetExceptionCode();
    return sl::Result::eErrorExceptionHandler;
  }
}

sl::Result GuardedSetTags(
    PFun_slSetTagForFrame* fn, const sl::FrameToken& token, const sl::ViewportHandle& viewport,
    const sl::ResourceTag* tags, std::uint32_t count, sl::CommandBuffer* command_buffer, DWORD* fault) {
  __try {
    return fn(token, viewport, tags, count, command_buffer);
  } __except (EXCEPTION_EXECUTE_HANDLER) {
    *fault = GetExceptionCode();
    return sl::Result::eErrorExceptionHandler;
  }
}

sl::Result GuardedReflexSetOptions(PFun_slReflexSetOptions* fn, const sl::ReflexOptions& options, DWORD* fault) {
  __try {
    return fn(options);
  } __except (EXCEPTION_EXECUTE_HANDLER) {
    *fault = GetExceptionCode();
    return sl::Result::eErrorExceptionHandler;
  }
}

sl::Result GuardedReflexSleep(PFun_slReflexSleep* fn, const sl::FrameToken& token, DWORD* fault) {
  __try {
    return fn(token);
  } __except (EXCEPTION_EXECUTE_HANDLER) {
    *fault = GetExceptionCode();
    return sl::Result::eErrorExceptionHandler;
  }
}

sl::Result GuardedMarker(PFun_slPCLSetMarker* fn, sl::PCLMarker marker, const sl::FrameToken& token, DWORD* fault) {
  __try {
    return fn(marker, token);
  } __except (EXCEPTION_EXECUTE_HANDLER) {
    *fault = GetExceptionCode();
    return sl::Result::eErrorExceptionHandler;
  }
}

sl::Result GuardedDLSSGGetState(
    PFun_slDLSSGGetState* fn, const sl::ViewportHandle& viewport, sl::DLSSGState* state, DWORD* fault) {
  __try {
    return fn(viewport, *state, nullptr);
  } __except (EXCEPTION_EXECUTE_HANDLER) {
    *fault = GetExceptionCode();
    return sl::Result::eErrorExceptionHandler;
  }
}

// Failures: a crash inside Streamline, or 10 errors in a row, stop the per-frame calls for
// the session (the game keeps running; frame generation stays off).
std::atomic<bool> g_reflex_set{false};
std::atomic<bool> g_frame_failed{false};
std::atomic<std::uint32_t> g_errors_in_row{0u};
std::atomic<std::uint32_t> g_errors_logged{0u};
std::atomic<std::uint32_t> g_errors_window{0u};

// Notes a per-frame call's result. False when it failed.
bool NoteResult(const char* call, std::uint64_t id, sl::Result result, DWORD fault) {
  if (result == sl::Result::eOk) {
    g_errors_in_row.store(0u, std::memory_order_relaxed);
    return true;
  }
  g_errors_window.fetch_add(1u, std::memory_order_relaxed);
  const std::uint32_t in_row = g_errors_in_row.fetch_add(1u, std::memory_order_relaxed) + 1u;
  if (g_errors_logged.fetch_add(1u, std::memory_order_relaxed) < 20u) {
    LogWarning(std::format(
        "{} for frame {}: {}{}; {}.", call, id, ResultName(result), FaultText(fault), fg_swapchain::VideoMemoryText()));
  }
  if ((fault != 0u || in_row >= 10u) && !g_frame_failed.exchange(true, std::memory_order_acq_rel)) {
    LogError(std::format(
        "{}; the per-frame calls to Streamline stop for this session (frame generation stays off); {}.",
        fault != 0u ? "Streamline crashed in a per-frame call" : "10 Streamline errors in a row",
        fg_swapchain::VideoMemoryText()));
    SetStatus("NVIDIA DLSS: stopped after Streamline errors (see ReShade.log)");
  }
  return false;
}

// The frame token for frame `id` (Streamline keeps a few; get it right before each use).
const sl::FrameToken* Token(std::uint64_t id, const char* call) {
  if (g_frame_api.new_frame_token == nullptr) return nullptr;
  sl::FrameToken* token = nullptr;
  const std::uint32_t index = static_cast<std::uint32_t>(id);
  DWORD fault = 0u;
  const sl::Result result = GuardedNewFrameToken(g_frame_api.new_frame_token, &token, &index, &fault);
  if (!NoteResult(call, id, result, fault) || token == nullptr) return nullptr;
  return token;
}

sl::float4x4 Matrix(const std::array<float, 16>& rows) {
  sl::float4x4 matrix;
  for (std::uint32_t r = 0u; r < 4u; ++r) {
    matrix.setRow(r, sl::float4(rows[r * 4u], rows[r * 4u + 1u], rows[r * 4u + 2u], rows[r * 4u + 3u]));
  }
  return matrix;
}

const std::array<float, 16> kIdentity = {1.f, 0.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 0.f, 1.f};

// ---- The game's camera (step 4d) ------------------------------------------------------------
// Detroit's matrices are column-major for column vectors (GLSL). Byte for byte that is
// Streamline's row-major matrix for row vectors: the same transform, so they are copied as is.
// Products are worked out in double, in Detroit's order.
using Matrix4d = std::array<double, 16>;

Matrix4d ToDouble(const std::array<float, 16>& matrix) {
  Matrix4d result = {};
  for (std::size_t i = 0u; i < 16u; ++i) result[i] = static_cast<double>(matrix[i]);
  return result;
}

// Column-major: a * b.
Matrix4d Multiply(const Matrix4d& a, const Matrix4d& b) {
  Matrix4d result = {};
  for (std::size_t c = 0u; c < 4u; ++c) {
    for (std::size_t r = 0u; r < 4u; ++r) {
      double sum = 0.0;
      for (std::size_t k = 0u; k < 4u; ++k) sum += a[k * 4u + r] * b[c * 4u + k];
      result[c * 4u + r] = sum;
    }
  }
  return result;
}

// A general 4x4 inverse (cofactors). False when singular or not finite.
bool Invert(const Matrix4d& m, Matrix4d* out) {
  Matrix4d inv = {};
  inv[0] = m[5] * m[10] * m[15] - m[5] * m[11] * m[14] - m[9] * m[6] * m[15] + m[9] * m[7] * m[14]
           + m[13] * m[6] * m[11] - m[13] * m[7] * m[10];
  inv[4] = -m[4] * m[10] * m[15] + m[4] * m[11] * m[14] + m[8] * m[6] * m[15] - m[8] * m[7] * m[14]
           - m[12] * m[6] * m[11] + m[12] * m[7] * m[10];
  inv[8] = m[4] * m[9] * m[15] - m[4] * m[11] * m[13] - m[8] * m[5] * m[15] + m[8] * m[7] * m[13]
           + m[12] * m[5] * m[11] - m[12] * m[7] * m[9];
  inv[12] = -m[4] * m[9] * m[14] + m[4] * m[10] * m[13] + m[8] * m[5] * m[14] - m[8] * m[6] * m[13]
            - m[12] * m[5] * m[10] + m[12] * m[6] * m[9];
  inv[1] = -m[1] * m[10] * m[15] + m[1] * m[11] * m[14] + m[9] * m[2] * m[15] - m[9] * m[3] * m[14]
           - m[13] * m[2] * m[11] + m[13] * m[3] * m[10];
  inv[5] = m[0] * m[10] * m[15] - m[0] * m[11] * m[14] - m[8] * m[2] * m[15] + m[8] * m[3] * m[14]
           + m[12] * m[2] * m[11] - m[12] * m[3] * m[10];
  inv[9] = -m[0] * m[9] * m[15] + m[0] * m[11] * m[13] + m[8] * m[1] * m[15] - m[8] * m[3] * m[13]
           - m[12] * m[1] * m[11] + m[12] * m[3] * m[9];
  inv[13] = m[0] * m[9] * m[14] - m[0] * m[10] * m[13] - m[8] * m[1] * m[14] + m[8] * m[2] * m[13]
            + m[12] * m[1] * m[10] - m[12] * m[2] * m[9];
  inv[2] = m[1] * m[6] * m[15] - m[1] * m[7] * m[14] - m[5] * m[2] * m[15] + m[5] * m[3] * m[14]
           + m[13] * m[2] * m[7] - m[13] * m[3] * m[6];
  inv[6] = -m[0] * m[6] * m[15] + m[0] * m[7] * m[14] + m[4] * m[2] * m[15] - m[4] * m[3] * m[14]
           - m[12] * m[2] * m[7] + m[12] * m[3] * m[6];
  inv[10] = m[0] * m[5] * m[15] - m[0] * m[7] * m[13] - m[4] * m[1] * m[15] + m[4] * m[3] * m[13]
            + m[12] * m[1] * m[7] - m[12] * m[3] * m[5];
  inv[14] = -m[0] * m[5] * m[14] + m[0] * m[6] * m[13] + m[4] * m[1] * m[14] - m[4] * m[2] * m[13]
            - m[12] * m[1] * m[6] + m[12] * m[2] * m[5];
  inv[3] = -m[1] * m[6] * m[11] + m[1] * m[7] * m[10] + m[5] * m[2] * m[11] - m[5] * m[3] * m[10]
           - m[9] * m[2] * m[7] + m[9] * m[3] * m[6];
  inv[7] = m[0] * m[6] * m[11] - m[0] * m[7] * m[10] - m[4] * m[2] * m[11] + m[4] * m[3] * m[10]
           + m[8] * m[2] * m[7] - m[8] * m[3] * m[6];
  inv[11] = -m[0] * m[5] * m[11] + m[0] * m[7] * m[9] + m[4] * m[1] * m[11] - m[4] * m[3] * m[9]
            - m[8] * m[1] * m[7] + m[8] * m[3] * m[5];
  inv[15] = m[0] * m[5] * m[10] - m[0] * m[6] * m[9] - m[4] * m[1] * m[10] + m[4] * m[2] * m[9]
            + m[8] * m[1] * m[6] - m[8] * m[2] * m[5];
  const double determinant = m[0] * inv[0] + m[1] * inv[4] + m[2] * inv[8] + m[3] * inv[12];
  if (!std::isfinite(determinant) || std::abs(determinant) < 1e-30) return false;
  for (std::size_t i = 0u; i < 16u; ++i) {
    inv[i] /= determinant;
    if (!std::isfinite(inv[i])) return false;
  }
  *out = inv;
  return true;
}

sl::float4x4 ToStreamline(const Matrix4d& matrix) {
  std::array<float, 16> rows = {};
  for (std::size_t i = 0u; i < 16u; ++i) rows[i] = static_cast<float>(matrix[i]);
  return Matrix(rows);
}

// The camera's motion from one frame to the next, from the game's matrices.
struct CameraMotion {
  bool valid = false;
  Matrix4d projection = {};
  Matrix4d inv_projection = {};
  Matrix4d clip_to_prev_clip = {};
  Matrix4d prev_clip_to_clip = {};
  std::array<double, 3> position = {};
  std::array<double, 3> right = {};
  std::array<double, 3> up = {};
  std::array<double, 3> forward = {};
  // Diagnostics: how far the camera moved and turned since the previous frame, and
  // max |clipToPrevClip * prevClipToClip - I|.
  double moved = 0.0;
  double turned_degrees = 0.0;
  double inverse_error = 0.0;
};

std::atomic<std::uint32_t> g_camera_rejected{0u};
std::atomic<std::uint32_t> g_camera_logged{0u};

// clipToPrevClip = previous projection * (previous view * inverse current view) * inverse
// current projection: Streamline's order (clipToView, viewToViewPrev, viewToClipPrev) for
// column vectors. The previous projection is taken camera-centred (previous view-projection
// * previous inverse view), as Streamline's matrix helpers do, so the world positions'
// large numbers cancel in double. Camera axes from the inverse view: right = column 0, up =
// column 1, forward = -column 2 (view space looks down -z), position = column 3.
CameraMotion ComputeCameraMotion(const CameraMatrices& matrices) {
  CameraMotion motion;
  if (!matrices.valid) return motion;
  const auto reject = [](const char* why) {
    if (g_camera_rejected.fetch_add(1u, std::memory_order_relaxed) < 3u) {
      LogWarning(std::format("camera matrices not used for a frame: {}; identity camera motion instead.", why));
    }
  };
  motion.projection = ToDouble(matrices.projection);
  if (!Invert(motion.projection, &motion.inv_projection)) {
    reject("the projection has no inverse");
    return motion;
  }
  const Matrix4d inv_view = ToDouble(matrices.inv_view);
  const Matrix4d prev_projection = Multiply(ToDouble(matrices.prev_view_proj), ToDouble(matrices.prev_inv_view));
  const Matrix4d view_to_prev_view = Multiply(ToDouble(matrices.prev_view), inv_view);
  motion.clip_to_prev_clip = Multiply(Multiply(prev_projection, view_to_prev_view), motion.inv_projection);
  if (!Invert(motion.clip_to_prev_clip, &motion.prev_clip_to_clip)) {
    reject("clip-to-previous-clip has no inverse");
    return motion;
  }
  const Matrix4d round_trip = Multiply(motion.clip_to_prev_clip, motion.prev_clip_to_clip);
  for (std::size_t i = 0u; i < 16u; ++i) {
    if (!std::isfinite(motion.clip_to_prev_clip[i])) {
      reject("clip-to-previous-clip is not finite");
      return motion;
    }
    motion.inverse_error = std::max(motion.inverse_error, std::abs(round_trip[i] - (i % 5u == 0u ? 1.0 : 0.0)));
  }
  const auto axis = [&](std::size_t column, double sign, std::array<double, 3>* out) {
    const double x = inv_view[column * 4u] * sign;
    const double y = inv_view[column * 4u + 1u] * sign;
    const double z = inv_view[column * 4u + 2u] * sign;
    const double length = std::sqrt(x * x + y * y + z * z);
    if (!std::isfinite(length) || length < 1e-6) return false;
    *out = {x / length, y / length, z / length};
    return true;
  };
  if (!axis(0u, 1.0, &motion.right) || !axis(1u, 1.0, &motion.up) || !axis(2u, -1.0, &motion.forward)) {
    reject("the view matrix has no usable axes");
    return motion;
  }
  motion.position = {inv_view[12], inv_view[13], inv_view[14]};
  for (const double value : motion.position) {
    if (!std::isfinite(value)) {
      reject("the camera position is not finite");
      return motion;
    }
  }
  const double dx = motion.position[0] - static_cast<double>(matrices.prev_inv_view[12]);
  const double dy = motion.position[1] - static_cast<double>(matrices.prev_inv_view[13]);
  const double dz = motion.position[2] - static_cast<double>(matrices.prev_inv_view[14]);
  motion.moved = std::sqrt(dx * dx + dy * dy + dz * dz);
  const double trace = view_to_prev_view[0] + view_to_prev_view[5] + view_to_prev_view[10];
  motion.turned_degrees = std::acos(std::clamp((trace - 1.0) * 0.5, -1.0, 1.0)) * 57.29577951308232;
  motion.valid = true;
  return motion;
}

void LogCameraMotion(std::uint64_t id, const CameraMotion& motion) {
  const auto& c = motion.clip_to_prev_clip;
  LogInfo(std::format(
      "camera matrices (frame {}): position ({:.3f}, {:.3f}, {:.3f}), forward ({:.3f}, {:.3f}, {:.3f}), up ({:.3f}, "
      "{:.3f}, {:.3f}); moved {:.4f} m and turned {:.3f} degrees since the previous frame; clipToPrevClip rows "
      "[{:.5f} {:.5f} {:.5f} {:.5f}] [{:.5f} {:.5f} {:.5f} {:.5f}] [{:.5f} {:.5f} {:.6g} {:.5f}] [{:.5f} {:.5f} {:.6g} "
      "{:.5f}], inverse check {:.2g}.",
      id, motion.position[0], motion.position[1], motion.position[2], motion.forward[0], motion.forward[1],
      motion.forward[2], motion.up[0], motion.up[1], motion.up[2], motion.moved, motion.turned_degrees,
      c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8], c[9], c[10], c[11], c[12], c[13], c[14], c[15],
      motion.inverse_error));
}

// Streamline's common constants for one frame. Every field is set (Streamline checks for
// unset values only once). Matrices are row-major for row vectors, without jitter.
// Detroit's projection is reverse-Z with a finite far plane: clip z = depth_c * z + near,
// clip w = -z (view z is negative in front of the camera), so depth = near / d - depth_c.
// With the game's matrices for the frame (step 4d), Streamline gets the camera's real
// motion (clipToPrevClip), position and axes; without them (no capture matched the frame),
// identity motion and axes as before, and the camera's motion is only in the motion vectors
// (cameraMotionIncluded).
sl::Constants BuildConstants(const FrameCamera& camera, std::uint64_t id) {
  const float aspect = camera.aspect > 0.f ? camera.aspect : 1.f;
  float tan_y = camera.tan_half_fov_y;
  if (!(tan_y > 0.f) || !std::isfinite(tan_y)) tan_y = std::tan(camera.fov_vertical * 0.5f);
  float tan_x = camera.tan_half_fov_x;
  if (!(tan_x > 0.f) || !std::isfinite(tan_x)) tan_x = tan_y * aspect;
  float near_plane = camera.camera_near > 0.f ? camera.camera_near : 0.1f;
  float depth_c = camera.depth_c > 0.f && std::isfinite(camera.depth_c) ? camera.depth_c : 1e-5f;

  const CameraMotion motion = ComputeCameraMotion(camera.matrices);
  if (motion.valid) {
    // This frame's own projection (the newest SSGI capture may belong to another frame).
    const auto& p = camera.matrices.projection;
    if (p[0] > 0.f && p[5] > 0.f && p[10] > 0.f && p[14] > 0.f) {
      tan_x = 1.f / p[0];
      tan_y = 1.f / p[5];
      depth_c = p[10];
      near_plane = p[14];
    }
    if (g_camera_logged.fetch_add(1u, std::memory_order_relaxed) < 3u) LogCameraMotion(id, motion);
  }

  sl::Constants constants;
  if (motion.valid) {
    constants.cameraViewToClip = ToStreamline(motion.projection);
    constants.clipToCameraView = ToStreamline(motion.inv_projection);
  } else {
    constants.cameraViewToClip = Matrix({1.f / tan_x, 0.f, 0.f, 0.f,
                                         0.f, 1.f / tan_y, 0.f, 0.f,
                                         0.f, 0.f, depth_c, -1.f,
                                         0.f, 0.f, near_plane, 0.f});
    constants.clipToCameraView = Matrix({tan_x, 0.f, 0.f, 0.f,
                                         0.f, tan_y, 0.f, 0.f,
                                         0.f, 0.f, 0.f, 1.f / near_plane,
                                         0.f, 0.f, -1.f, depth_c / near_plane});
  }
  constants.clipToLensClip = Matrix(kIdentity);
  constants.clipToPrevClip = motion.valid ? ToStreamline(motion.clip_to_prev_clip) : Matrix(kIdentity);
  constants.prevClipToClip = motion.valid ? ToStreamline(motion.prev_clip_to_clip) : Matrix(kIdentity);
  constants.jitterOffset = sl::float2(camera.jitter_x, camera.jitter_y);
  constants.mvecScale = sl::float2(camera.motion_vector_scale_x, camera.motion_vector_scale_y);
  constants.cameraPinholeOffset = sl::float2(0.f, 0.f);
  if (motion.valid) {
    const auto vector = [](const std::array<double, 3>& v) {
      return sl::float3(static_cast<float>(v[0]), static_cast<float>(v[1]), static_cast<float>(v[2]));
    };
    constants.cameraPos = vector(motion.position);
    constants.cameraUp = vector(motion.up);
    constants.cameraRight = vector(motion.right);
    constants.cameraFwd = vector(motion.forward);
  } else {
    constants.cameraPos = sl::float3(0.f, 0.f, 0.f);
    constants.cameraUp = sl::float3(0.f, 1.f, 0.f);
    constants.cameraRight = sl::float3(1.f, 0.f, 0.f);
    constants.cameraFwd = sl::float3(0.f, 0.f, -1.f);
  }
  constants.cameraNear = near_plane;
  constants.cameraFar = camera.camera_far > near_plane ? camera.camera_far : 10000.f;
  constants.cameraFOV = 2.f * std::atan(tan_y);
  constants.cameraAspectRatio = tan_x / tan_y;
  constants.motionVectorsInvalidValue = 0.f;
  constants.depthInverted = sl::Boolean::eTrue;
  constants.cameraMotionIncluded = sl::Boolean::eTrue;
  constants.motionVectors3D = sl::Boolean::eFalse;
  constants.reset = camera.reset ? sl::Boolean::eTrue : sl::Boolean::eFalse;
  constants.orthographicProjection = sl::Boolean::eFalse;
  constants.motionVectorsDilated = sl::Boolean::eFalse;
  constants.motionVectorsJittered = camera.motion_vectors_jittered ? sl::Boolean::eTrue : sl::Boolean::eFalse;
  constants.minRelativeLinearDepthObjectSeparation = 40.f;
  return constants;
}

sl::Resource MakeResource(const TagImage& image) {
  sl::Resource resource(sl::ResourceType::eTex2d, reinterpret_cast<void*>(image.image), nullptr,
                        reinterpret_cast<void*>(image.view), static_cast<std::uint32_t>(image.layout));
  resource.width = image.width;
  resource.height = image.height;
  resource.nativeFormat = static_cast<std::uint32_t>(image.format);
  resource.mipLevels = 1u;
  resource.arrayLayers = 1u;
  resource.flags = image.flags;
  resource.usage = image.usage;
  return resource;
}

sl::PCLMarker ToPclMarker(Marker marker) {
  switch (marker) {
    case Marker::kSimulationStart: return sl::PCLMarker::eSimulationStart;
    case Marker::kSimulationEnd: return sl::PCLMarker::eSimulationEnd;
    case Marker::kRenderSubmitStart: return sl::PCLMarker::eRenderSubmitStart;
    case Marker::kRenderSubmitEnd: return sl::PCLMarker::eRenderSubmitEnd;
    case Marker::kPresentStart: return sl::PCLMarker::ePresentStart;
    case Marker::kPresentEnd: return sl::PCLMarker::ePresentEnd;
  }
  return sl::PCLMarker::eSimulationStart;
}

const char* MarkerName(Marker marker) {
  switch (marker) {
    case Marker::kSimulationStart: return "SimulationStart";
    case Marker::kSimulationEnd: return "SimulationEnd";
    case Marker::kRenderSubmitStart: return "RenderSubmitStart";
    case Marker::kRenderSubmitEnd: return "RenderSubmitEnd";
    case Marker::kPresentStart: return "PresentStart";
    case Marker::kPresentEnd: return "PresentEnd";
  }
  return "?";
}

// The 10 s summary (written on the present thread).
struct FrameSummary {
  std::chrono::steady_clock::time_point start = {};
  bool started = false;
  std::uint32_t presents = 0u;
  std::uint32_t sleeps = 0u;
  double sleep_ms_total = 0.0;
  double sleep_ms_max = 0.0;
  std::uint64_t frames_shown = 0u;
  std::uint32_t inputs = 0u;  // frames given constants and tags (atomic below)
};
FrameSummary g_frame_summary;
std::atomic<std::uint32_t> g_inputs_window{0u};
std::atomic<std::uint32_t> g_last_status{0xFFFFFFFFu};
std::atomic<bool> g_logged_first_inputs{false};
std::atomic<DWORD> g_inputs_thread{0u};
std::atomic<DWORD> g_present_thread{0u};

// ---- Switching DLSS Frame Generation on and off (step 4b) ----
sl::Result GuardedSetOptions(
    PFun_slDLSSGSetOptions* fn, const sl::ViewportHandle& viewport, const sl::DLSSGOptions& options, DWORD* fault) {
  __try {
    return fn(viewport, options);
  } __except (EXCEPTION_EXECUTE_HANDLER) {
    *fault = GetExceptionCode();
    return sl::Result::eErrorExceptionHandler;
  }
}

sl::Result GuardedEstimate(
    PFun_slDLSSGGetState* fn, const sl::ViewportHandle& viewport, sl::DLSSGState* state,
    const sl::DLSSGOptions* options, DWORD* fault) {
  __try {
    return fn(viewport, *state, options);
  } __except (EXCEPTION_EXECUTE_HANDLER) {
    *fault = GetExceptionCode();
    return sl::Result::eErrorExceptionHandler;
  }
}

// Streamline's API error callback (its present thread): only stored; the next present
// switches generation off.
std::atomic<std::int32_t> g_api_error{0};
void OnApiError(const sl::APIError& error) {
  std::int32_t expected = 0;
  if (g_api_error.compare_exchange_strong(expected, static_cast<std::int32_t>(error.vkRes), std::memory_order_acq_rel)) {
    // Dec 7 2026 (low-VRAM investigation): which Vulkan error, and how full the card was. -2 is
    // VK_ERROR_OUT_OF_DEVICE_MEMORY.
    LogWarning(std::format("Streamline reported Vulkan error {}; frame generation pauses until the next swapchain (-2: "
                           "or until video memory is back under budget); {}.",
                           static_cast<std::int32_t>(error.vkRes), fg_swapchain::VideoMemoryText()));
  }
}

constexpr std::uint32_t kOnAfterFreshPresents = 3u;
constexpr std::uint32_t kStatusFailuresBeforeStop = 3u;
// Pauses instead of a stop for the session (Dec 8 2026, for 1.0.2). Dec 8 01:57 DLSS-G answered eWarnOutOfVRAM 3 times
// at 6.66 GB of a 6.63 GB budget, and the 3-strikes rules below kept frame generation off until the game was restarted.
// Now those rules (and Streamline's Vulkan error -2, out of video memory) pause it: it tries again after
// kRetryFirstWaitSeconds (doubled each time, at most kRetryLongestWaitSeconds), once video memory is at least 256 MB
// under Windows' budget (fg_swapchain::VideoMemoryHasRoom). Nothing changes before DLSS-G has had problems.
constexpr std::uint32_t kRetryFirstWaitSeconds = 15u;
constexpr std::uint32_t kRetryLongestWaitSeconds = 300u;
std::chrono::seconds RetryWait(std::uint32_t retries_so_far) {
  std::uint32_t seconds = kRetryFirstWaitSeconds;
  for (std::uint32_t i = 0u; i < retries_so_far && seconds < kRetryLongestWaitSeconds; ++i) seconds *= 2u;
  return std::chrono::seconds(std::min(seconds, kRetryLongestWaitSeconds));
}
// Riding out short gaps (Dec 3 2026; review Fix 6; the author picked "Frame gen hitches"). A present without a new frame
// during play (log: every time the capture learns a new main-view command buffer, its first frame stays native: bursts of
// ~17 a minute at scene starts) used to switch generation off at once, and on again 3 frames later with a reset: ~100 ms
// at half the shown frame rate and two mode changes each time. Now, after at least kRideOutAfterOnPresents presents with
// generation on, up to kRideOutPresents such presents in a row keep it on: that frame gets last frame's constants marked
// as a reset and null tags (Streamline's DLSS-G guide, "If validity of tagged resources cannot be guaranteed ... all tags
// should be set to null pointers"), so DLSS-G shows it without a generated frame and goes on. Longer gaps (menus,
// pauses, loading) switch it off as before. If DLSS-G reports a problem within kRideOutStatusWindow presents of a gap
// frame, gaps switch it off again for the session (not counted toward kStatusFailuresBeforeStop).
// (First test, 10:37: 2 and 30 rode out single gaps, but the capture learns several new command buffers on consecutive
// frames at a scene start (3-4 in a row), and some bursts came right after a switch on.)
constexpr std::uint32_t kRideOutPresents = 6u;
constexpr std::uint32_t kRideOutAfterOnPresents = 10u;
constexpr std::uint32_t kRideOutStatusWindow = 3u;
std::atomic<bool> g_ride_out_disabled{false};
// The last frame's constants (SetFrameInputs), for a gap frame.
std::mutex g_last_constants_mutex;
sl::Constants g_last_constants = {};
bool g_last_constants_valid = false;

// The picture's area in the back buffer at the last fresh present (SetHudLessTag), for the gap frames after it: left,
// top, width and height in 16 bits each (width 0 = the picture fills the screen). Dec 6 2026.
std::atomic<std::uint64_t> g_picture_area{0u};
std::atomic<std::uint64_t> g_logged_picture_area{0u};

std::uint64_t PackArea(const PictureArea* area) {
  if (area == nullptr || area->width == 0u || area->height == 0u) return 0u;
  return static_cast<std::uint64_t>(area->left & 0xFFFFu) | (static_cast<std::uint64_t>(area->top & 0xFFFFu) << 16u)
         | (static_cast<std::uint64_t>(area->width & 0xFFFFu) << 32u)
         | (static_cast<std::uint64_t>(area->height & 0xFFFFu) << 48u);
}

// Streamline's back buffer extent for a packed area (top first).
sl::Extent AreaExtent(std::uint64_t packed) {
  return sl::Extent{static_cast<std::uint32_t>((packed >> 16u) & 0xFFFFu), static_cast<std::uint32_t>(packed & 0xFFFFu),
                    static_cast<std::uint32_t>((packed >> 32u) & 0xFFFFu),
                    static_cast<std::uint32_t>((packed >> 48u) & 0xFFFFu)};
}

// The present thread's view of DLSS-G (and the overlay line), under g_switch_mutex.
struct Switch {
  bool on = false;
  std::uint32_t fresh_streak = 0u;
  bool blocked = false;  // a present failed: off until the next swapchain
  std::uint32_t status_failures = 0u;
  std::uint32_t set_failures = 0u;
  // Dec 10 2026 review: a refused "off" left `on` true and was retried (and logged twice) on every present.
  // Now it is retried at most once a second, and logged for the first few only.
  std::chrono::steady_clock::time_point off_refused_at = {};
  std::uint32_t off_refusals = 0u;
  bool vram_logged = false;
  // A pause after problems (Dec 8 2026; see kRetryFirstWaitSeconds): since when, how often it tried again, and whether
  // Streamline's out-of-video-memory error is part of it.
  std::chrono::steady_clock::time_point paused_at = {};
  std::uint32_t retries = 0u;
  bool vk_memory_paused = false;
  // Test build: one faked shortage (fg_swapchain::TestMemoryShortageSeconds): on since, done, refusals left to fake.
  std::chrono::steady_clock::time_point test_on_since = {};
  bool test_done = false;
  std::uint32_t test_refusals = 0u;
  SwapchainInfo swapchain = {};
  std::uint32_t render_width = 0u;
  std::uint32_t render_height = 0u;
  const char* off_reason = "starting";
  // Multi frame generation (Dec 13 2026, mfg.inl): generated frames per rendered frame DLSS-G took (0 = off), and a
  // count it refused (not asked again until the player changes the multiplier or DLSS-G's maximum changes).
  std::uint32_t applied_frames = 0u;
  std::uint32_t refused_frames = 0u;
  // The overlay's 1 s window.
  std::chrono::steady_clock::time_point status_start = {};
  bool status_started = false;
  std::uint32_t status_fresh = 0u;
  std::uint64_t status_shown = 0u;
  std::uint32_t status_on = 0u;
  // The 10 s summary.
  std::uint32_t switched_on = 0u;
  std::uint32_t switched_off = 0u;
  std::uint32_t on_presents = 0u;
  std::uint32_t rode_out = 0u;  // presents without a new frame that kept generation on (10 s window)
  // Riding out gaps (Dec 3 2026): presents with generation on since it was switched on, gap presents in a row now, and
  // presents since the last one.
  std::uint32_t on_run = 0u;
  std::uint32_t ride_out_streak = 0u;
  std::uint32_t since_ride_out = 1000u;
};
std::mutex g_switch_mutex;
Switch g_switch;
std::atomic<bool> g_nv_on{false};
std::atomic<std::uint64_t> g_vram_estimate_bytes{0u};  // DLSS-G's own estimate (Dec 12 2026, VramReserveBytes)
std::atomic<std::uint32_t> g_nv_fresh_streak{0u};
std::atomic<bool> g_nv_blocked{false};
std::atomic<bool> g_generation_stopped{false};  // bad status kept coming back: paused (TryResumeLocked)

bool WindowActive() {
  const auto window = reinterpret_cast<HWND>(g_window.load(std::memory_order_acquire));
  if (window == nullptr || IsWindow(window) == FALSE) return true;
  const HWND root = GetAncestor(window, GA_ROOT);
  if (IsIconic(root != nullptr ? root : window) != FALSE) return false;
  const HWND foreground = GetForegroundWindow();
  if (foreground == nullptr) return false;
  const HWND foreground_root = GetAncestor(foreground, GA_ROOT);
  return foreground == window || (root != nullptr && foreground_root == root);
}

bool StatusBad() {
  const std::uint32_t status = g_last_status.load(std::memory_order_acquire);
  return status != 0u && status != 0xFFFFFFFFu;
}

// Why generation must stay off now (nullptr: it may run). Any thread.
const char* OffReason() {
  if (g_generation_stopped.load(std::memory_order_acquire)) {
    return "paused after DLSS-G reported problems (tries again when video memory allows)";
  }
  if (g_nv_blocked.load(std::memory_order_acquire)) return "a present failed (waiting for a new swapchain)";
  if (g_api_error.load(std::memory_order_acquire) != 0) return "Streamline reported a Vulkan error";
  if (StatusBad()) return "DLSS-G reports a problem";
  if (!WindowActive()) return "the game window is minimized or in the background";
  return nullptr;
}

sl::DLSSGOptions MakeOptions(const Switch& state, bool on) {
  sl::DLSSGOptions options;
  options.mode = on ? sl::DLSSGMode::eOn : sl::DLSSGMode::eOff;
  options.numFramesToGenerate = on ? GeneratedFramesWanted() : 1u;  // Dec 13 2026: multi frame generation
  options.flags = sl::DLSSGFlags::eRetainResourcesWhenOff;
  options.numBackBuffers = state.swapchain.image_count;
  options.mvecDepthWidth = state.render_width;
  options.mvecDepthHeight = state.render_height;
  options.colorWidth = state.swapchain.width;
  options.colorHeight = state.swapchain.height;
  options.colorBufferFormat = static_cast<std::uint32_t>(state.swapchain.format);
  options.mvecBufferFormat = static_cast<std::uint32_t>(VK_FORMAT_R16G16B16A16_SFLOAT);
  options.depthBufferFormat = static_cast<std::uint32_t>(VK_FORMAT_R32_SFLOAT);
  options.hudLessBufferFormat = static_cast<std::uint32_t>(state.swapchain.format);  // SetHudLessTag
  options.onErrorCallback = &OnApiError;
  options.queueParallelismMode = sl::DLSSGQueueParallelismMode::eBlockPresentingClientQueue;
  return options;
}

// Switches DLSS-G on or off. Caller holds g_switch_mutex; the present thread.
void SetModeLocked(Switch* state, bool on, const char* reason) {
  if (g_frame_api.dlssg_set_options == nullptr) return;
  const sl::ViewportHandle viewport(0u);
  const sl::DLSSGOptions options = MakeOptions(*state, on);
  DWORD fault = 0u;
  sl::Result result = sl::Result::eWarnOutOfVRAM;
  if (on && state->test_refusals != 0u) {
    --state->test_refusals;  // test build: the faked shortage answers as DLSS-G did on Dec 8
  } else {
    result = GuardedSetOptions(g_frame_api.dlssg_set_options, viewport, options, &fault);
  }
  const bool ok = NoteResult("slDLSSGSetOptions", 0u, result, fault);
  if (on && !ok && state->on && options.numFramesToGenerate != state->applied_frames) {
    // A multiplier change while generating (Dec 13 2026): DLSS-G keeps the old count; do not ask again each present.
    state->refused_frames = options.numFramesToGenerate;
    LogWarning(std::format(
        "DLSS-G refused {}x ({}{}); it stays at {}x.", options.numFramesToGenerate + 1u, ResultName(result),
        FaultText(fault), state->applied_frames + 1u));
    return;
  }
  if (!on && !ok) {
    state->off_refused_at = std::chrono::steady_clock::now();
    ++state->off_refusals;
  } else if (!on) {
    state->off_refusals = 0u;
  }
  if (state->off_refusals <= 5u || on || ok) LogInfo(std::format(
      "DLSS Frame Generation {}{} ({}): {}{}; rendering {}x{}, screen {}x{} format {}.",
      on ? "ON" : "off",
      on ? std::format(" {}x", options.numFramesToGenerate + 1u) : std::string(),
      reason,
      ResultName(result),
      FaultText(fault),
      state->render_width,
      state->render_height,
      state->swapchain.width,
      state->swapchain.height,
      static_cast<int>(state->swapchain.format)));
  if (!ok) {
    if (++state->set_failures >= kStatusFailuresBeforeStop
        && !g_generation_stopped.exchange(true, std::memory_order_acq_rel)) {
      state->paused_at = std::chrono::steady_clock::now();
      LogError(std::format(
          "DLSS-G refused its options 3 times; frame generation pauses and tries again in {} s or later, once video "
          "memory is under budget; {}.",
          RetryWait(state->retries).count(), fg_swapchain::VideoMemoryText()));
    }
    return;
  }
  state->set_failures = 0u;
  state->applied_frames = on ? options.numFramesToGenerate : 0u;
  state->refused_frames = 0u;
  if (on) {
    // The frame limit holds the game to the limit / multiplier (frame_limiter.hpp).
    renodx::games::detroitbecomehuman::frame_limiter::SetFramesPerGameFrame(options.numFramesToGenerate + 1u);
  }
  state->on = on;
  g_nv_on.store(on, std::memory_order_release);
  if (on) {
    ++state->switched_on;
  } else {
    ++state->switched_off;
    state->off_reason = reason;
  }
  if (on && !state->vram_logged && g_frame_api.dlssg_get_state != nullptr) {
    state->vram_logged = true;
    sl::DLSSGOptions estimate = options;
    estimate.flags = options.flags | sl::DLSSGFlags::eRequestVRAMEstimate;
    sl::DLSSGState estimated;
    DWORD estimate_fault = 0u;
    const sl::Result read =
        GuardedEstimate(g_frame_api.dlssg_get_state, viewport, &estimated, &estimate, &estimate_fault);
    if (read == sl::Result::eOk && estimated.estimatedVRAMUsageInBytes != 0u) {
      g_vram_estimate_bytes.store(estimated.estimatedVRAMUsageInBytes, std::memory_order_relaxed);
    }
    LogInfo(std::format(
        "DLSS-G video memory estimate: {} MB ({}{}).",
        estimated.estimatedVRAMUsageInBytes / (1024u * 1024u),
        ResultName(read),
        FaultText(estimate_fault)));
  }
}

// True while a refused "off" waits for its once-a-second retry.
bool OffRetryWaitsLocked(const Switch& state) {
  return state.off_refusals != 0u
         && std::chrono::steady_clock::now() - state.off_refused_at < std::chrono::seconds(1);
}

}  // namespace
