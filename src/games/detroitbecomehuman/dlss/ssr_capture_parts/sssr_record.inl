// ssr_capture.hpp part: RayMarchCallback: reading the constants, preparing and recording the SSSR pass. Included at its original place in ssr_capture.hpp (rebuild Phase 4, Dec 13
// 2026: moved unchanged, in the same order; not a standalone header).
  static constexpr std::uint64_t kConstantsSize = 1008u;

  template <typename T>
  [[nodiscard]] static T ReadAt(const std::uint8_t* bytes, std::size_t offset) {
    T value = {};
    std::memcpy(&value, bytes + offset, sizeof(T));
    return value;
  }

  [[nodiscard]] static bool ReadConstants(
      reshade::api::device* device,
      const Slot& cb,
      std::uint64_t dynamic_offset,
      ConstantsHeader* header) {
    std::array<std::uint8_t, kConstantsSize> bytes = {};
    const auto effective = cb.buffer.offset + dynamic_offset;
    // The game's own persistent mapping; our own map only where the game has none (mapped_read.hpp, Dec 5 2026).
    if (!dlss::mapped_read::ReadGameBuffer(device, cb.buffer.buffer, effective, kConstantsSize, bytes.data())) {
      return false;
    }
    header->scale_bias_x = ReadAt<float>(bytes.data(), 784u);
    header->scale_bias_y = ReadAt<float>(bytes.data(), 788u);
    header->origin_x = ReadAt<std::int32_t>(bytes.data(), 808u);
    header->origin_y = ReadAt<std::int32_t>(bytes.data(), 812u);
    header->input_size_x = ReadAt<std::int32_t>(bytes.data(), 816u);
    header->input_size_y = ReadAt<std::int32_t>(bytes.data(), 820u);
    header->output_size_x = ReadAt<std::uint32_t>(bytes.data(), 832u);
    header->output_size_y = ReadAt<std::uint32_t>(bytes.data(), 836u);
    header->neo_x = ReadAt<std::int32_t>(bytes.data(), 880u);
    header->neo_y = ReadAt<std::int32_t>(bytes.data(), 884u);
    header->eye = ReadAt<std::uint32_t>(bytes.data(), 984u);
    header->top_fringe = ReadAt<std::int32_t>(bytes.data(), 900u);
    header->side_fringe = ReadAt<std::int32_t>(bytes.data(), 912u);
    header->handle_motion = ReadAt<std::int32_t>(bytes.data(), 928u);
    header->checkerboarded = ReadAt<std::int32_t>(bytes.data(), 972u);
    header->upscaling_factor = ReadAt<float>(bytes.data(), 976u);
    if (header->eye < 2u) {
      std::memcpy(header->view_to_prev, bytes.data() + 512u + 64u * header->eye,
                  sizeof(header->view_to_prev));
    }
    return true;
  }

  // What a trace in place of the game's ray march needs (SSSR's or the RT reflection pass's).
  struct Prepared {
    dlss::embedded::CommandRecordingMetadata metadata = {};
    Table table = {};
    std::uint32_t width = 0u;
    std::uint32_t height = 0u;
    ConstantsHeader header = {};
  };

  [[nodiscard]] static Result Replace(Context& context, reshade::api::device* device) {
    Prepared prepared;
    dlss::sssr::FallbackReason reason = dlss::sssr::FallbackReason::kNoMetadata;
    if (!Prepare(context, device, &prepared, &reason)) return Fallback(reason);
    UpdateCacheCamera(prepared.header.view_to_prev);
    return RecordSssrPass(context, device, prepared,
                          std::clamp(dlss::sssr::g_split_percent.load(std::memory_order_relaxed), 0, 95));
  }

  // The game's bindings, sizes and constants for this dispatch, checked. False = no trace can
  // replace the game's here (`reason` says why).
  [[nodiscard]] static bool Prepare(Context& context, reshade::api::device* device, Prepared* out,
                                    dlss::sssr::FallbackReason* reason) {
    using dlss::sssr::FallbackReason;
    const auto fail = [reason](FallbackReason why) {
      *reason = why;
      return false;
    };
    auto& metadata = out->metadata;
    if (!dlss::embedded::GetCommandRecordingMetadata(
            context.cmd_list->get_native(), &metadata)
        || metadata.descriptor_set == 0u || metadata.pipeline_layout == 0u) {
      return fail(FallbackReason::kNoMetadata);
    }
    auto* data = renodx::utils::data::Get<DeviceData>(device);
    if (data == nullptr) return fail(FallbackReason::kBindingsMissing);
    auto& table = out->table;
    {
      const std::shared_lock lock(data->mutex);
      const auto found = data->tables.find(metadata.descriptor_set);
      if (found == data->tables.end()) return fail(FallbackReason::kBindingsMissing);
      table = found->second;
    }
    // Everything the trace shaders read or write (binding 6 is unused by them).
    for (const std::uint32_t binding : {0u, 1u, 2u, 3u, 5u, 10u, 16u, 17u, 52u}) {
      if (!table.slots[*IndexOf(binding)].valid) return fail(FallbackReason::kBindingsMissing);
    }

    const auto& depth_slot = table.slots[*IndexOf(2u)];
    const auto depth_resource = device->get_resource_from_view(depth_slot.view);
    if (depth_resource.handle == 0u) return fail(FallbackReason::kBindingsMissing);
    const auto depth_desc = device->get_resource_desc(depth_resource);
    const std::uint32_t width = depth_desc.texture.width;
    const std::uint32_t height = depth_desc.texture.height;
    out->width = width;
    out->height = height;

    auto& header = out->header;
    if (!ReadConstants(
            device, table.slots[*IndexOf(52u)], metadata.constants_dynamic_offset, &header)) {
      return fail(FallbackReason::kConstantsUnreadable);
    }
    {
      static std::atomic_uint32_t logged = 0u;
      if (logged.fetch_add(1u, std::memory_order_relaxed) < 3u) {
        Log(reshade::log::level::info,
            std::format(
                "SSSR constants: depth={}x{} groups={}x{} scale_bias={},{} origin={},{} "
                "input_size={}x{} output_size={}x{} neo={},{} eye={} checkerboarded={} "
                "upscaling_factor={} handle_motion={} side_fringe={} top_fringe={}",
                width, height, context.arguments.group_count_x, context.arguments.group_count_y,
                header.scale_bias_x, header.scale_bias_y, header.origin_x, header.origin_y,
                header.input_size_x, header.input_size_y, header.output_size_x,
                header.output_size_y, header.neo_x, header.neo_y, header.eye,
                header.checkerboarded, header.upscaling_factor, header.handle_motion,
                header.side_fringe, header.top_fringe));
      }
    }
    // The trace addresses the depth image directly as uv * size; that equals the
    // game's addressing only for a plain, full-viewport, single-eye setup.
    const bool plain_viewport =
        header.eye < 2u && header.origin_x == 0 && header.origin_y == 0
        && header.neo_x >= 0 && header.neo_x < 8 && header.neo_y >= 0 && header.neo_y < 8
        && header.scale_bias_x == 1.0f && header.scale_bias_y == 1.0f
        && (header.input_size_x >> header.neo_x) == static_cast<std::int32_t>(width)
        && (header.input_size_y >> header.neo_y) == static_cast<std::int32_t>(height)
        && header.output_size_x == width && header.output_size_y == height
        && static_cast<std::uint64_t>(context.arguments.group_count_x) * 8u >= width
        && static_cast<std::uint64_t>(context.arguments.group_count_y) * 8u >= height
        && width > 0u && height > 0u && width <= 8192u && height <= 8192u;
    if (!plain_viewport) return fail(FallbackReason::kViewportMismatch);
    return true;
  }

  // The game's normal target (binding 1) size: captured for the SSGI passes.
  static void NormalTargetSize(reshade::api::device* device, const Prepared& p,
                               dlss::embedded::SssrDispatchInfo* info) {
    if (const auto normal_resource = device->get_resource_from_view(p.table.slots[*IndexOf(1u)].view);
        normal_resource.handle != 0u) {
      const auto normal_desc = device->get_resource_desc(normal_resource);
      info->normal_width = normal_desc.texture.width;
      info->normal_height = normal_desc.texture.height;
    }
  }

  // DGI's SSSR passes in place of the game's ray march. split_percent > 0: compare mode (recorded
  // after the game's dispatch, which keeps the left part).
  [[nodiscard]] static Result RecordSssrPass(Context& context, reshade::api::device* device,
                                             const Prepared& p, int split_percent) {
    using dlss::sssr::FallbackReason;
    const std::uint32_t width = p.width;
    const auto& metadata = p.metadata;
    const auto& header = p.header;
    dlss::embedded::SssrDispatchInfo info = {};
    info.command_buffer = metadata.command_buffer;
    info.game_pipeline_layout = metadata.pipeline_layout;
    info.width = p.width;
    info.height = p.height;
    info.groups_x = context.arguments.group_count_x;
    info.groups_y = context.arguments.group_count_y;
    NormalTargetSize(device, p, &info);
    info.constants.trace[0] = std::clamp(dlss::sssr::g_thickness.load(std::memory_order_relaxed), 0.01f, 2.0f);
    info.constants.trace[1] = static_cast<float>(
        std::clamp(dlss::sssr::g_max_iterations.load(std::memory_order_relaxed), 8, 256));
    info.constants.trace[2] = static_cast<float>(
        std::clamp(dlss::sssr::g_rays_per_pixel.load(std::memory_order_relaxed), 1, 16));
    info.constants.trace[3] = static_cast<float>(
        std::clamp(dlss::sssr::g_debug_view.load(std::memory_order_relaxed), 0, 5));
    info.constants.extra[1] = std::max(dlss::sssr::g_intensity.load(std::memory_order_relaxed), 0.f);
    info.constants.extra[2] = split_percent > 0
                                  ? std::floor(static_cast<float>(width) * split_percent * 0.01f)
                                  : 0.f;
    // Reflection denoiser: needs the plain (non-checkerboarded, unsplit) trace.
    info.denoise = dlss::sssr::g_denoiser.load(std::memory_order_relaxed) == 1
                   && split_percent == 0 && header.checkerboarded == 0;

    if (!dlss::embedded::RecordSssr(info)) return Fallback(FallbackReason::kRuntimeRefused);
    if (info.denoise) {
      g_denoise_trace_command_buffer.store(metadata.command_buffer, std::memory_order_relaxed);
      g_denoise_trace_generation.store(metadata.recording_generation, std::memory_order_relaxed);
    } else {
      ClearDenoiseTrace();
    }

    dlss::sssr::g_fallback_reason.store(0u, std::memory_order_relaxed);
    dlss::sssr::g_status.store(
        static_cast<std::uint32_t>(dlss::sssr::Status::kActive), std::memory_order_relaxed);
    Result result = {};
    result.bypass = true;  // the game's own ray march is replaced
    return result;
  }

