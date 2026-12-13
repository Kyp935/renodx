// temporal_capture.hpp part: the TAA dispatch's descriptors, resolving and capturing its images and constants. Included at its original place in temporal_capture.hpp (rebuild
// Phase 5, Dec 13 2026: moved unchanged, in the same order; not a standalone header).
inline void OnInitSparseDescriptorDevice(reshade::api::device* device) {
  renodx::utils::data::Create<SparseDescriptorDeviceData>(device);
}

inline void OnDestroySparseDescriptorDevice(reshade::api::device* device) {
  renodx::utils::data::Delete<SparseDescriptorDeviceData>(device);
}

inline bool OnUpdateSparseDescriptorTables(
    reshade::api::device* device,
    std::uint32_t count,
    const reshade::api::descriptor_table_update* updates) {
  if (device == nullptr || count == 0u || updates == nullptr) return false;
  bool relevant = false;
  for (std::uint32_t index = 0u; index < count; ++index) {
    relevant |= updates[index].array_offset == 0u
                && GetSparseBindingIndex(updates[index].binding).has_value();
  }
  if (!relevant) return false;

  auto* data = renodx::utils::data::Get<SparseDescriptorDeviceData>(device);
  if (data == nullptr) return false;
  const std::unique_lock lock(data->mutex);
  auto epoch = data->next_epoch++;
  if (epoch == 0u) epoch = data->next_epoch++;
  for (std::uint32_t index = 0u; index < count; ++index) {
    const auto& update = updates[index];
    const auto slot_index = update.array_offset == 0u
                                ? GetSparseBindingIndex(update.binding)
                                : std::nullopt;
    if (!slot_index.has_value() || update.table.handle == 0u) continue;
    auto& table = data->tables[update.table.handle];
    // Vulkan descriptor updates preserve bindings not named by the write.
    table.epoch = epoch;
    table.slots[*slot_index] = ReadSparseDescriptor(device, update);
  }
  return false;
}

inline bool OnCopySparseDescriptorTables(
    reshade::api::device* device,
    std::uint32_t count,
    const reshade::api::descriptor_table_copy* copies) {
  if (device == nullptr || count == 0u || copies == nullptr) return false;
  struct CopyOperation {
    std::uint64_t destination = 0u;
    std::size_t destination_index = 0u;
    SparseDescriptorSlot slot = {};
  };
  std::vector<CopyOperation> operations;
  operations.reserve(count);

  auto* data = renodx::utils::data::Get<SparseDescriptorDeviceData>(device);
  if (data == nullptr) return false;
  const std::unique_lock lock(data->mutex);
  for (std::uint32_t index = 0u; index < count; ++index) {
    const auto& copy = copies[index];
    if (copy.source_array_offset != 0u || copy.dest_array_offset != 0u
        || copy.count == 0u) {
      continue;
    }
    const auto source_index = GetSparseBindingIndex(copy.source_binding);
    const auto destination_index = GetSparseBindingIndex(copy.dest_binding);
    if (!source_index.has_value() || !destination_index.has_value()
        || copy.source_table.handle == 0u || copy.dest_table.handle == 0u) {
      continue;
    }
    const auto source = data->tables.find(copy.source_table.handle);
    operations.push_back({
        .destination = copy.dest_table.handle,
        .destination_index = *destination_index,
        .slot = source != data->tables.end()
                    ? source->second.slots[*source_index]
                    : SparseDescriptorSlot{},
    });
  }
  if (operations.empty()) return false;

  auto epoch = data->next_epoch++;
  if (epoch == 0u) epoch = data->next_epoch++;
  for (const auto& operation : operations) {
    auto& table = data->tables[operation.destination];
    table.epoch = epoch;
    table.slots[operation.destination_index] = operation.slot;
  }
  return false;
}

[[nodiscard]] inline bool ResolveSparseBindings(
    reshade::api::device* device,
    reshade::api::descriptor_table table,
    ResolvedBindings* output,
    std::uint64_t* epoch = nullptr) {
  if (device == nullptr || table.handle == 0u || output == nullptr) return false;
  auto* data = renodx::utils::data::Get<SparseDescriptorDeviceData>(device);
  if (data == nullptr) return false;

  SparseDescriptorTable snapshot = {};
  {
    const std::shared_lock lock(data->mutex);
    const auto found = data->tables.find(table.handle);
    if (found == data->tables.end()) return false;
    snapshot = found->second;
  }
  const bool complete =
      snapshot.epoch != 0u
      && std::all_of(
          snapshot.slots.begin(),
          snapshot.slots.end(),
          [](const SparseDescriptorSlot& slot) { return slot.valid; });
  if (epoch != nullptr) *epoch = snapshot.epoch;

  const auto assign = [&](std::uint32_t binding, ResolvedSlot* destination) {
    const auto sparse_index = GetSparseBindingIndex(binding);
    if (!sparse_index.has_value() || destination == nullptr) return;
    const auto& source = snapshot.slots[*sparse_index];
    destination->type = source.type;
    destination->view = source.view;
    destination->buffer = source.buffer;
    destination->table = table;
    destination->set_index = DETROIT_DLSS_TAA_DESCRIPTOR_SET;
    destination->found = source.valid;
  };
  assign(1u, &output->sampled[1u]);
  assign(3u, &output->sampled[3u]);
  assign(4u, &output->sampled[4u]);
  assign(5u, &output->sampled[5u]);
  assign(7u, &output->sampled[7u]);
  assign(16u, &output->storage[0u]);
  assign(52u, &output->constants);
  output->constants_descriptor_type =
      static_cast<std::uint32_t>(output->constants.type);
  return complete;
}

[[nodiscard]] inline std::uint32_t ToVulkanFormat(
    reshade::api::format format) noexcept {
  switch (format) {
    case reshade::api::format::r16g16_float:
      return kVkFormatRg16Float;
    case reshade::api::format::r16g16b16a16_float:
      return kVkFormatRgba16Float;
    case reshade::api::format::r32_uint:
      return kVkFormatR32Uint;
    case reshade::api::format::r9g9b9e5:
      return kVkFormatRgb9e5;
    case reshade::api::format::d32_float_s8_uint:
      return kVkFormatD32FloatS8Uint;
    default:
      return 0u;
  }
}

[[nodiscard]] inline CapturedImage CaptureImage(
    reshade::api::device* device,
    const ResolvedSlot& slot,
    std::uint32_t layout) {
  if (device == nullptr || !slot.found || slot.view.handle == 0u) return {};

  const auto resource = device->get_resource_from_view(slot.view);
  if (resource.handle == 0u) return {};
  const auto resource_desc = device->get_resource_desc(resource);
  const auto view_desc = device->get_resource_view_desc(slot.view);
  if (resource_desc.type != reshade::api::resource_type::texture_2d
      || view_desc.type != reshade::api::resource_view_type::texture_2d
      || resource_desc.texture.width == 0u || resource_desc.texture.height == 0u
      || view_desc.texture.first_level >= resource_desc.texture.levels
      || view_desc.texture.first_layer >= resource_desc.texture.depth_or_layers) {
    return {};
  }
  const auto reshade_format =
      view_desc.format != reshade::api::format::unknown
          ? view_desc.format
          : reshade::api::format_to_default_typed(resource_desc.texture.format);
  const auto format = ToVulkanFormat(reshade_format);
  if (format == 0u) return {};
  const auto mip = std::min(view_desc.texture.first_level, 31u);

  return {
      .image = resource.handle,
      .image_view = slot.view.handle,
      .format = format,
      .width = std::max(resource_desc.texture.width >> mip, 1u),
      .height = std::max(resource_desc.texture.height >> mip, 1u),
      .mip_level = view_desc.texture.first_level,
      .array_layer = view_desc.texture.first_layer,
      .layout = layout,
      .valid = true,
  };
}

[[nodiscard]] inline bool CaptureTemporalConstants(
    reshade::api::device* device,
    const ResolvedSlot& slot,
    const dlss::embedded::CommandRecordingMetadata& metadata,
    DetroitDlssTemporalConstantsSnapshot* snapshot,
    TemporalConstantsCaptureDiagnostics* diagnostics) {
  static_assert(
      kReflectedTemporalConstantsSize
      <= DETROIT_DLSS_TEMPORAL_CONSTANTS_CAPACITY);
  if (diagnostics != nullptr) {
    *diagnostics = {
        .buffer = slot.buffer.buffer.handle,
        .descriptor_offset = slot.buffer.offset,
        .descriptor_range = slot.buffer.size,
        .dynamic_offset = metadata.constants_dynamic_offset,
        .descriptor_type = static_cast<std::uint32_t>(slot.type),
        .slot_found = slot.found,
    };
  }
  const auto fail = [diagnostics](const char* detail) {
    if (diagnostics != nullptr) diagnostics->detail = detail;
    return false;
  };
  if (device == nullptr) return fail("device_missing");
  if (snapshot == nullptr) return fail("snapshot_missing");
  if (!slot.found) return fail("slot_missing");
  if (slot.buffer.buffer.handle == 0u) return fail("buffer_missing");
  if (slot.type != reshade::api::descriptor_type::constant_buffer
      && static_cast<std::uint32_t>(slot.type) != 8u) {
    return fail("descriptor_type_mismatch");
  }
  const auto desc = device->get_resource_desc(slot.buffer.buffer);
  if (diagnostics != nullptr) {
    diagnostics->resource_type = static_cast<std::uint32_t>(desc.type);
    diagnostics->heap = static_cast<std::uint32_t>(desc.heap);
    diagnostics->usage = static_cast<std::uint32_t>(desc.usage);
  }
  if (desc.type != reshade::api::resource_type::buffer) {
    return fail("resource_not_buffer");
  }
  if (diagnostics != nullptr) diagnostics->resource_size = desc.buffer.size;
  if (slot.buffer.offset > desc.buffer.size) {
    return fail("descriptor_offset_out_of_range");
  }
  if (metadata.constants_dynamic_offset
      > desc.buffer.size - slot.buffer.offset) {
    return fail("dynamic_offset_out_of_range");
  }
  const auto effective_offset =
      slot.buffer.offset + metadata.constants_dynamic_offset;
  const auto available = desc.buffer.size - effective_offset;
  const auto range = slot.buffer.size == UINT64_MAX
                         ? available
                         : slot.buffer.size;
  if (diagnostics != nullptr) {
    diagnostics->effective_offset = effective_offset;
    diagnostics->descriptor_range = range;
  }
  if (range < kReflectedTemporalConstantsSize) {
    return fail("descriptor_range_too_small");
  }
  if (range > available) return fail("descriptor_range_out_of_range");

  *snapshot = {
      .struct_size = sizeof(*snapshot),
      .abi_version = DETROIT_DLSS_ABI_VERSION,
      .descriptor_set_index = DETROIT_DLSS_TAA_DESCRIPTOR_SET,
      .binding = DETROIT_DLSS_TAA_CONSTANT_BINDING_52,
      .command_buffer = metadata.command_buffer,
      .descriptor_set = metadata.descriptor_set,
      .pipeline_layout = metadata.pipeline_layout,
      .buffer = slot.buffer.buffer.handle,
      .descriptor_offset = slot.buffer.offset,
      .dynamic_offset = metadata.constants_dynamic_offset,
      .effective_offset = effective_offset,
      .descriptor_range = range,
      .descriptor_type = static_cast<std::uint32_t>(slot.type),
      .valid_flags = DETROIT_DLSS_CONSTANTS_DESCRIPTOR_VALID
                     | DETROIT_DLSS_CONSTANTS_DYNAMIC_OFFSET_VALID
                     | DETROIT_DLSS_CONSTANTS_EFFECTIVE_OFFSET_VALID
                     | DETROIT_DLSS_CONSTANTS_RANGE_VALID,
  };
  dlss::embedded::MappedBufferReadDiagnostics local_read = {};
  auto* read_diagnostics = diagnostics != nullptr ? &diagnostics->persistent_read : &local_read;
  const bool persistent_read =
      dlss::embedded::ReadPersistentlyMappedBufferRange(
          device->get_native(),
          slot.buffer.buffer.handle,
          effective_offset,
          kReflectedTemporalConstantsSize,
          snapshot->constants,
          read_diagnostics);
  // Our own map only where the game holds no mapping of that memory (mapped_read.hpp, Dec 5 2026, review Fix 28:
  // mapping memory twice is invalid Vulkan and our unmap would end the game's mapping).
  if (!persistent_read && !dlss::mapped_read::GameHoldsNoMapping(read_diagnostics->detail)) {
    return fail("game_mapping_does_not_cover");
  }
  if (!persistent_read) {
    void* mapped = nullptr;
    if (diagnostics != nullptr) diagnostics->remap_attempted = true;
    const bool remap_succeeded = device->map_buffer_region(
        slot.buffer.buffer,
        effective_offset,
        kReflectedTemporalConstantsSize,
        reshade::api::map_access::read_only,
        &mapped);
    if (diagnostics != nullptr) {
      diagnostics->remap_succeeded = remap_succeeded;
      diagnostics->remap_pointer_valid = mapped != nullptr;
    }
    if (!remap_succeeded) return fail("remap_failed");
    if (mapped == nullptr) return fail("remap_pointer_missing");
    std::memcpy(
        snapshot->constants,
        mapped,
        static_cast<std::size_t>(kReflectedTemporalConstantsSize));
    device->unmap_buffer_region(slot.buffer.buffer);
  }
  snapshot->bytes_written =
      static_cast<std::uint32_t>(kReflectedTemporalConstantsSize);
  snapshot->valid_flags |= DETROIT_DLSS_CONSTANTS_PAYLOAD_VALID;
  snapshot->source_flags = DETROIT_DLSS_CONSTANTS_SOURCE_MAPPED_MEMORY;
  if (diagnostics != nullptr) {
    diagnostics->detail = persistent_read ? "persistent_mapping" : "temporary_remap";
  }
  return true;
}

[[nodiscard]] inline DetroitDlssResource ToResource(const CapturedImage& image) {
  return {
      .image = image.image,
      .image_view = image.image_view,
      .format = image.format,
      .layout = image.layout,
      .width = image.width,
      .height = image.height,
      .mip_level = image.mip_level,
      .array_layer = image.array_layer,
  };
}

[[nodiscard]] inline ImageShape GetShape(const CapturedImage& image) {
  return {
      .format = image.format,
      .width = image.width,
      .height = image.height,
      .mip_level = image.mip_level,
      .array_layer = image.array_layer,
      .layout = image.layout,
  };
}
