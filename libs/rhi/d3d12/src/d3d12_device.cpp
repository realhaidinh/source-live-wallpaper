#include "d3d12_device_internal.hpp"

#include <format>

namespace slw::rhi::d3d12 {

namespace {

std::string hr_hex(HRESULT hr) {
    return std::format("0x{:08X}", static_cast<uint32_t>(hr));
}

bool is_device_removed_hr(HRESULT hr) noexcept {
    return hr == DXGI_ERROR_DEVICE_REMOVED || hr == DXGI_ERROR_DEVICE_RESET || hr == DXGI_ERROR_DEVICE_HUNG;
}

} // namespace

uint32_t D3D12DeviceContext::Impl::allocate_bindless_index() {
    if (!free_bindless_indices.empty()) {
        const uint32_t idx = free_bindless_indices.back();
        free_bindless_indices.pop_back();
        return idx;
    }
    if (next_bindless_index >= k_max_bindless_textures) return k_invalid_bindless_index;
    return next_bindless_index++;
}

uint32_t D3D12DeviceContext::Impl::allocate_cubemap_index() {
    if (!free_cubemap_indices.empty()) {
        const uint32_t idx = free_cubemap_indices.back();
        free_cubemap_indices.pop_back();
        return idx;
    }
    if (next_cubemap_index >= k_max_bindless_cubemaps) return k_invalid_bindless_index;
    return next_cubemap_index++;
}

uint32_t D3D12DeviceContext::Impl::allocate_rtv_index() {
    if (!free_rtv_indices.empty()) {
        const uint32_t idx = free_rtv_indices.back();
        free_rtv_indices.pop_back();
        return idx;
    }
    if (next_rtv_index >= k_rtv_heap_capacity) return UINT32_MAX;
    return next_rtv_index++;
}

void D3D12DeviceContext::Impl::free_rtv_index(uint32_t idx) {
    if (idx != UINT32_MAX) free_rtv_indices.push_back(idx);
}

uint32_t D3D12DeviceContext::Impl::allocate_dsv_index() {
    if (!free_dsv_indices.empty()) {
        const uint32_t idx = free_dsv_indices.back();
        free_dsv_indices.pop_back();
        return idx;
    }
    if (next_dsv_index >= k_dsv_heap_capacity) return UINT32_MAX;
    return next_dsv_index++;
}

void D3D12DeviceContext::Impl::free_dsv_index(uint32_t idx) {
    if (idx != UINT32_MAX) free_dsv_indices.push_back(idx);
}

BufferSlot* D3D12DeviceContext::Impl::lookup_buffer(BufferHandle handle) noexcept {
    if (!handle.is_valid() || handle.index >= buffers.size()) return nullptr;
    BufferSlot& s = buffers[handle.index];
    return (s.alive && s.generation == handle.generation) ? &s : nullptr;
}

const BufferSlot* D3D12DeviceContext::Impl::lookup_buffer(BufferHandle handle) const noexcept {
    if (!handle.is_valid() || handle.index >= buffers.size()) return nullptr;
    const BufferSlot& s = buffers[handle.index];
    return (s.alive && s.generation == handle.generation) ? &s : nullptr;
}

TextureSlot* D3D12DeviceContext::Impl::lookup_texture(TextureHandle handle) noexcept {
    if (!handle.is_valid() || handle.index >= textures.size()) return nullptr;
    TextureSlot& s = textures[handle.index];
    return (s.alive && s.generation == handle.generation) ? &s : nullptr;
}

const TextureSlot* D3D12DeviceContext::Impl::lookup_texture(TextureHandle handle) const noexcept {
    if (!handle.is_valid() || handle.index >= textures.size()) return nullptr;
    const TextureSlot& s = textures[handle.index];
    return (s.alive && s.generation == handle.generation) ? &s : nullptr;
}

PipelineSlot* D3D12DeviceContext::Impl::lookup_pipeline(PipelineHandle handle) noexcept {
    if (!handle.is_valid() || handle.index >= pipelines.size()) return nullptr;
    PipelineSlot& s = pipelines[handle.index];
    return (s.alive && s.generation == handle.generation) ? &s : nullptr;
}

const PipelineSlot* D3D12DeviceContext::Impl::lookup_pipeline(PipelineHandle handle) const noexcept {
    if (!handle.is_valid() || handle.index >= pipelines.size()) return nullptr;
    const PipelineSlot& s = pipelines[handle.index];
    return (s.alive && s.generation == handle.generation) ? &s : nullptr;
}

AccelerationStructureSlot* D3D12DeviceContext::Impl::lookup_as(AccelerationStructureHandle handle) noexcept {
    if (!handle.is_valid() || handle.index >= accel_structs.size()) return nullptr;
    AccelerationStructureSlot& s = accel_structs[handle.index];
    return (s.alive && s.generation == handle.generation) ? &s : nullptr;
}

const AccelerationStructureSlot* D3D12DeviceContext::Impl::lookup_as(AccelerationStructureHandle handle) const noexcept {
    if (!handle.is_valid() || handle.index >= accel_structs.size()) return nullptr;
    const AccelerationStructureSlot& s = accel_structs[handle.index];
    return (s.alive && s.generation == handle.generation) ? &s : nullptr;
}

QueryPoolSlot* D3D12DeviceContext::Impl::lookup_query_pool(QueryPoolHandle handle) noexcept {
    if (!handle.is_valid() || handle.index >= query_pools.size()) return nullptr;
    QueryPoolSlot& s = query_pools[handle.index];
    return (s.alive && s.generation == handle.generation) ? &s : nullptr;
}

const QueryPoolSlot* D3D12DeviceContext::Impl::lookup_query_pool(QueryPoolHandle handle) const noexcept {
    if (!handle.is_valid() || handle.index >= query_pools.size()) return nullptr;
    const QueryPoolSlot& s = query_pools[handle.index];
    return (s.alive && s.generation == handle.generation) ? &s : nullptr;
}

void D3D12DeviceContext::Impl::flush_debug_messages() const noexcept {
    if (!info_queue) return;
    const UINT64 count = info_queue->GetNumStoredMessages();
    for (UINT64 i = 0; i < count; ++i) {
        SIZE_T len = 0;
        if (FAILED(info_queue->GetMessage(i, nullptr, &len)) || len == 0) continue;
        std::vector<std::byte> storage(len);
        auto* msg = reinterpret_cast<D3D12_MESSAGE*>(storage.data());
        if (FAILED(info_queue->GetMessage(i, msg, &len)) || !msg->pDescription) continue;
        if (msg->Severity == D3D12_MESSAGE_SEVERITY_CORRUPTION || msg->Severity == D3D12_MESSAGE_SEVERITY_ERROR) {
            log::error("[D3D12 Validation] (id={}) {}", static_cast<int>(msg->ID), msg->pDescription);
        } else if (msg->Severity == D3D12_MESSAGE_SEVERITY_WARNING) {
            log::warn("[D3D12 Validation] (id={}) {}", static_cast<int>(msg->ID), msg->pDescription);
        }
    }
    info_queue->ClearStoredMessages();
}

VoidResult D3D12DeviceContext::Impl::wait_for_fence(uint64_t value) const {
    if (!fence) return {};
    const uint64_t completed = fence->GetCompletedValue();
    if (completed == UINT64_MAX) {
        return make_error(ErrorCode::DeviceLost, "D3D12 device lost before waiting on fence");
    }
    if (completed >= value) return {};
    const HRESULT hr = fence->SetEventOnCompletion(value, fence_event);
    if (FAILED(hr)) {
        return make_error(is_device_removed_hr(hr) ? ErrorCode::DeviceLost : ErrorCode::RhiError,
                          "ID3D12Fence::SetEventOnCompletion failed ({})", hr_hex(hr));
    }
    if (WaitForSingleObject(fence_event, INFINITE) != WAIT_OBJECT_0) {
        return make_error(ErrorCode::RhiError, "D3D12 fence wait failed (Win32 error {})", GetLastError());
    }
    if (fence->GetCompletedValue() == UINT64_MAX) {
        return make_error(ErrorCode::DeviceLost, "D3D12 device lost while waiting on fence");
    }
    return {};
}

VoidResult D3D12DeviceContext::Impl::wait_idle_internal() const {
    if (!queue || !fence) return {};
    const uint64_t val = const_cast<Impl*>(this)->next_fence_value++;
    const HRESULT hr = queue->Signal(fence.get(), val);
    if (FAILED(hr)) {
        return make_error(is_device_removed_hr(hr) ? ErrorCode::DeviceLost : ErrorCode::RhiError,
                          "ID3D12CommandQueue::Signal failed ({})", hr_hex(hr));
    }
    return wait_for_fence(val);
}

VoidResult D3D12DeviceContext::Impl::create_root_signatures() {
    std::array<D3D12_DESCRIPTOR_RANGE1, 5u> cbv_srv_uav_ranges{};
    // Range 0: b1, space0 (FrameGlobals CBV)
    cbv_srv_uav_ranges[0].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_CBV;
    cbv_srv_uav_ranges[0].NumDescriptors = 1u;
    cbv_srv_uav_ranges[0].BaseShaderRegister = 1u;
    cbv_srv_uav_ranges[0].RegisterSpace = 0u;
    cbv_srv_uav_ranges[0].Flags = D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE;
    cbv_srv_uav_ranges[0].OffsetInDescriptorsFromTableStart = k_desc_cbv_frame;

    // Range 1: t0..t32, space0 (global SRVs)
    cbv_srv_uav_ranges[1].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
    cbv_srv_uav_ranges[1].NumDescriptors = k_desc_srv_count;
    cbv_srv_uav_ranges[1].BaseShaderRegister = 0u;
    cbv_srv_uav_ranges[1].RegisterSpace = 0u;
    cbv_srv_uav_ranges[1].Flags = D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE;
    cbv_srv_uav_ranges[1].OffsetInDescriptorsFromTableStart = k_desc_srv_base;

    // Range 2: u0..u41, space0 (global UAVs)
    cbv_srv_uav_ranges[2].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
    cbv_srv_uav_ranges[2].NumDescriptors = k_desc_uav_count;
    cbv_srv_uav_ranges[2].BaseShaderRegister = 0u;
    cbv_srv_uav_ranges[2].RegisterSpace = 0u;
    cbv_srv_uav_ranges[2].Flags = D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE;
    cbv_srv_uav_ranges[2].OffsetInDescriptorsFromTableStart = k_desc_uav_base;

    // Range 3: t0..t2047, space1 (bindless 2D textures)
    cbv_srv_uav_ranges[3].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
    cbv_srv_uav_ranges[3].NumDescriptors = k_max_bindless_textures;
    cbv_srv_uav_ranges[3].BaseShaderRegister = 0u;
    cbv_srv_uav_ranges[3].RegisterSpace = 1u;
    cbv_srv_uav_ranges[3].Flags =
        D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE | D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE;
    cbv_srv_uav_ranges[3].OffsetInDescriptorsFromTableStart = k_desc_bindless_tex_base;

    // Range 4: t0..t255, space2 (bindless cubemaps)
    cbv_srv_uav_ranges[4].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
    cbv_srv_uav_ranges[4].NumDescriptors = k_max_bindless_cubemaps;
    cbv_srv_uav_ranges[4].BaseShaderRegister = 0u;
    cbv_srv_uav_ranges[4].RegisterSpace = 2u;
    cbv_srv_uav_ranges[4].Flags =
        D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE | D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE;
    cbv_srv_uav_ranges[4].OffsetInDescriptorsFromTableStart = k_desc_bindless_cube_base;

    std::array<D3D12_DESCRIPTOR_RANGE1, 2u> sampler_ranges{};
    sampler_ranges[0].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER;
    sampler_ranges[0].NumDescriptors = 4u;
    sampler_ranges[0].BaseShaderRegister = 0u;
    sampler_ranges[0].RegisterSpace = 0u;
    sampler_ranges[0].Flags = D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE;
    sampler_ranges[0].OffsetInDescriptorsFromTableStart = 0u;

    sampler_ranges[1].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER;
    sampler_ranges[1].NumDescriptors = 4u;
    sampler_ranges[1].BaseShaderRegister = 0u;
    sampler_ranges[1].RegisterSpace = 1u;
    sampler_ranges[1].Flags = D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE;
    sampler_ranges[1].OffsetInDescriptorsFromTableStart = 4u;

    std::array<D3D12_ROOT_PARAMETER1, 3u> params{};
    // Param 0: 128 bytes of 32-bit root constants at b0, space0
    params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    params[0].Constants.ShaderRegister = 0u;
    params[0].Constants.RegisterSpace = 0u;
    params[0].Constants.Num32BitValues = k_max_push_constant_bytes / 4u;
    params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    // Param 1: Global CBV/SRV/UAV descriptor table
    params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    params[1].DescriptorTable.NumDescriptorRanges = static_cast<UINT>(cbv_srv_uav_ranges.size());
    params[1].DescriptorTable.pDescriptorRanges = cbv_srv_uav_ranges.data();
    params[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    // Param 2: Global Sampler descriptor table
    params[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    params[2].DescriptorTable.NumDescriptorRanges = static_cast<UINT>(sampler_ranges.size());
    params[2].DescriptorTable.pDescriptorRanges = sampler_ranges.data();
    params[2].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    auto build_sig = [&](D3D12_ROOT_SIGNATURE_FLAGS flags, ComPtr<ID3D12RootSignature>& out_sig) -> VoidResult {
        D3D12_VERSIONED_ROOT_SIGNATURE_DESC desc{};
        desc.Version = D3D_ROOT_SIGNATURE_VERSION_1_1;
        desc.Desc_1_1.NumParameters = static_cast<UINT>(params.size());
        desc.Desc_1_1.pParameters = params.data();
        desc.Desc_1_1.Flags = flags;

        ComPtr<ID3DBlob> blob;
        ComPtr<ID3DBlob> err;
        HRESULT hr = D3D12SerializeVersionedRootSignature(&desc, blob.put(), err.put());
        if (FAILED(hr)) {
            const char* msg = err ? static_cast<const char*>(err->GetBufferPointer()) : "unknown";
            return make_error(ErrorCode::RhiError, "D3D12SerializeVersionedRootSignature failed ({}): {}", hr_hex(hr),
                              msg);
        }
        hr = device->CreateRootSignature(0u, blob->GetBufferPointer(), blob->GetBufferSize(),
                                         IID_PPV_ARGS(out_sig.put()));
        if (FAILED(hr)) {
            return make_error(ErrorCode::RhiError, "CreateRootSignature failed ({})", hr_hex(hr));
        }
        return {};
    };

    if (auto r = build_sig(D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT, shared_root_sig); !r) {
        return r;
    }
    if (auto r = build_sig(D3D12_ROOT_SIGNATURE_FLAG_NONE, rt_root_sig); !r) {
        return r;
    }
    return {};
}

void D3D12DeviceContext::Impl::init_null_descriptors() {
    // FrameGlobals CBV (null)
    D3D12_CONSTANT_BUFFER_VIEW_DESC cbv{};
    device->CreateConstantBufferView(&cbv, cbv_srv_uav_cpu(k_desc_cbv_frame));

    auto make_null_buf_srv = [&](uint32_t srv_offset, uint32_t stride) {
        D3D12_SHADER_RESOURCE_VIEW_DESC d{};
        d.Format = (stride == 0u) ? DXGI_FORMAT_R32_TYPELESS : DXGI_FORMAT_UNKNOWN;
        d.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
        d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        d.Buffer.NumElements = 1u;
        d.Buffer.StructureByteStride = stride;
        d.Buffer.Flags = (stride == 0u) ? D3D12_BUFFER_SRV_FLAG_RAW : D3D12_BUFFER_SRV_FLAG_NONE;
        device->CreateShaderResourceView(nullptr, &d, cbv_srv_uav_cpu(k_desc_srv_base + srv_offset));
    };

    auto make_null_tex2d_srv = [&](uint32_t desc_idx, DXGI_FORMAT fmt = DXGI_FORMAT_R8G8B8A8_UNORM) {
        D3D12_SHADER_RESOURCE_VIEW_DESC d{};
        d.Format = fmt;
        d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        d.Texture2D.MipLevels = 1u;
        device->CreateShaderResourceView(nullptr, &d, cbv_srv_uav_cpu(desc_idx));
    };

    auto make_null_tex2dms_srv = [&](uint32_t desc_idx) {
        D3D12_SHADER_RESOURCE_VIEW_DESC d{};
        d.Format = DXGI_FORMAT_R32_FLOAT;
        d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DMS;
        d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        device->CreateShaderResourceView(nullptr, &d, cbv_srv_uav_cpu(desc_idx));
    };

    auto make_null_tex3d_srv = [&](uint32_t desc_idx) {
        D3D12_SHADER_RESOURCE_VIEW_DESC d{};
        d.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
        d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE3D;
        d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        d.Texture3D.MipLevels = 1u;
        device->CreateShaderResourceView(nullptr, &d, cbv_srv_uav_cpu(desc_idx));
    };

    auto make_null_cube_srv = [&](uint32_t desc_idx) {
        D3D12_SHADER_RESOURCE_VIEW_DESC d{};
        d.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURECUBE;
        d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        d.TextureCube.MipLevels = 1u;
        device->CreateShaderResourceView(nullptr, &d, cbv_srv_uav_cpu(desc_idx));
    };

    auto make_null_buf_uav = [&](uint32_t uav_offset, uint32_t stride) {
        D3D12_UNORDERED_ACCESS_VIEW_DESC d{};
        d.Format = (stride == 0u) ? DXGI_FORMAT_R32_TYPELESS : DXGI_FORMAT_UNKNOWN;
        d.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
        d.Buffer.NumElements = 1u;
        d.Buffer.StructureByteStride = stride;
        d.Buffer.Flags = (stride == 0u) ? D3D12_BUFFER_UAV_FLAG_RAW : D3D12_BUFFER_UAV_FLAG_NONE;
        device->CreateUnorderedAccessView(nullptr, nullptr, &d, cbv_srv_uav_cpu(k_desc_uav_base + uav_offset));
    };

    auto make_null_tex2d_uav = [&](uint32_t uav_offset, DXGI_FORMAT fmt) {
        D3D12_UNORDERED_ACCESS_VIEW_DESC d{};
        d.Format = fmt;
        d.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
        device->CreateUnorderedAccessView(nullptr, nullptr, &d, cbv_srv_uav_cpu(k_desc_uav_base + uav_offset));
    };

    auto make_null_tex3d_uav = [&](uint32_t uav_offset) {
        D3D12_UNORDERED_ACCESS_VIEW_DESC d{};
        d.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
        d.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE3D;
        d.Texture3D.WSize = 1u;
        device->CreateUnorderedAccessView(nullptr, nullptr, &d, cbv_srv_uav_cpu(k_desc_uav_base + uav_offset));
    };

    // Global SRVs
    make_null_buf_srv(k_srv_prop_lights, k_stride_prop_lights);
    make_null_buf_srv(k_srv_exposure, k_stride_exposure);
    make_null_buf_srv(k_srv_water_mats, k_stride_water_mats);
    make_null_tex2dms_srv(k_desc_srv_base + k_srv_depth_msaa);
    make_null_buf_srv(k_srv_lights, k_stride_lights);
    make_null_buf_srv(k_srv_cluster_aabbs, k_stride_cluster_aabbs);
    make_null_buf_srv(k_srv_cluster_grid, k_stride_cluster_grid);
    make_null_buf_srv(k_srv_cluster_indices, k_stride_cluster_indices);
    make_null_buf_srv(k_srv_bone_matrices, k_stride_bone_matrices);
    make_null_buf_srv(k_srv_world_draws, k_stride_world_draws);
    make_null_buf_srv(k_srv_prop_draws, k_stride_prop_draws);
    make_null_buf_srv(k_srv_shadow_slots, k_stride_shadow_slots);
    make_null_tex2d_srv(k_desc_srv_base + k_srv_shadow_atlas, DXGI_FORMAT_R32_FLOAT);
    make_null_tex3d_srv(k_desc_srv_base + k_srv_froxel_integrated);
    make_null_tex3d_srv(k_desc_srv_base + k_srv_froxel_scatter_0 + 0u);
    make_null_tex3d_srv(k_desc_srv_base + k_srv_froxel_scatter_0 + 1u);
    make_null_buf_srv(k_srv_cubemap_probes, k_stride_cubemap_probes);
    for (uint32_t i = 0; i < k_rt_tlas_slots; ++i) {
        if (supports_ray_query || supports_ray_tracing) {
            D3D12_SHADER_RESOURCE_VIEW_DESC d{};
            d.ViewDimension = D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE;
            d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            d.RaytracingAccelerationStructure.Location = 0u;
            device->CreateShaderResourceView(nullptr, &d, cbv_srv_uav_cpu(k_desc_srv_base + k_srv_tlas_0 + i));
        } else {
            make_null_buf_srv(k_srv_tlas_0 + i, 0u);
        }
    }
    make_null_buf_srv(k_srv_rt_skinned_src, 0u);
    for (uint32_t i = 0; i < k_rt_ring_slots; ++i) {
        make_null_buf_srv(k_srv_rt_skinned_pos_0 + i, 0u);
    }
    make_null_buf_srv(k_srv_rt_instances, k_stride_rt_instances);
    make_null_buf_srv(k_srv_rt_geometries, k_stride_rt_geometries);
    for (uint32_t i = 0; i < k_rt_geo_buffer_count; ++i) {
        make_null_buf_srv(k_srv_rt_geo_buf_0 + i, 0u);
    }

    // Global UAVs
    make_null_buf_uav(k_uav_exposure, k_stride_exposure);
    make_null_buf_uav(k_uav_cluster_aabbs, k_stride_cluster_aabbs);
    make_null_buf_uav(k_uav_cluster_grid, k_stride_cluster_grid);
    make_null_buf_uav(k_uav_cluster_indices, k_stride_cluster_indices);
    make_null_tex3d_uav(k_uav_froxel_scatter_0 + 0u);
    make_null_tex3d_uav(k_uav_froxel_scatter_0 + 1u);
    make_null_tex3d_uav(k_uav_froxel_integrated);
    for (uint32_t i = 0; i < k_rw_tex2d_slots; ++i) {
        make_null_tex2d_uav(k_uav_rw_tex2d_0 + i, DXGI_FORMAT_R16G16B16A16_FLOAT);
    }
    for (uint32_t i = 0; i < k_rw_tex2d_float_slots; ++i) {
        make_null_tex2d_uav(k_uav_rw_tex2d_float_0 + i, DXGI_FORMAT_R16_FLOAT);
    }
    for (uint32_t i = 0; i < k_rt_ring_slots; ++i) {
        make_null_buf_uav(k_uav_rt_skinned_dst_0 + i, 0u);
    }

    // Bindless 2D textures & cubemaps
    for (uint32_t i = 0; i < k_max_bindless_textures; ++i) {
        make_null_tex2d_srv(k_desc_bindless_tex_base + i);
    }
    for (uint32_t i = 0; i < k_max_bindless_cubemaps; ++i) {
        make_null_cube_srv(k_desc_bindless_cube_base + i);
    }
}

void D3D12DeviceContext::Impl::init_samplers(TextureFilter filter) {
    // Slot 0: LinearWrapAniso (configurable via set_texture_filter)
    D3D12_SAMPLER_DESC s0{};
    s0.AddressU = D3D12_TEXTURE_ADDRESS_MODE_WRAP;
    s0.AddressV = D3D12_TEXTURE_ADDRESS_MODE_WRAP;
    s0.AddressW = D3D12_TEXTURE_ADDRESS_MODE_WRAP;
    s0.MinLOD = 0.0f;
    s0.MaxLOD = D3D12_FLOAT32_MAX;
    s0.ComparisonFunc = D3D12_COMPARISON_FUNC_NEVER;
    switch (filter) {
    case TextureFilter::Bilinear:
        s0.Filter = D3D12_FILTER_MIN_MAG_LINEAR_MIP_POINT;
        s0.MaxAnisotropy = 1u;
        break;
    case TextureFilter::Trilinear:
        s0.Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR;
        s0.MaxAnisotropy = 1u;
        break;
    case TextureFilter::Aniso4x:
        s0.Filter = D3D12_FILTER_ANISOTROPIC;
        s0.MaxAnisotropy = 4u;
        break;
    case TextureFilter::Aniso8x:
        s0.Filter = D3D12_FILTER_ANISOTROPIC;
        s0.MaxAnisotropy = 8u;
        break;
    case TextureFilter::Aniso16x:
        s0.Filter = D3D12_FILTER_ANISOTROPIC;
        s0.MaxAnisotropy = 16u;
        break;
    }
    device->CreateSampler(&s0, sampler_cpu(0u));

    // Slot 1: LinearClamp
    D3D12_SAMPLER_DESC s1{};
    s1.Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR;
    s1.AddressU = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
    s1.AddressV = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
    s1.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
    s1.MaxAnisotropy = 1u;
    s1.MinLOD = 0.0f;
    s1.MaxLOD = D3D12_FLOAT32_MAX;
    s1.ComparisonFunc = D3D12_COMPARISON_FUNC_NEVER;
    device->CreateSampler(&s1, sampler_cpu(1u));

    // Slot 2: PointClamp
    D3D12_SAMPLER_DESC s2 = s1;
    s2.Filter = D3D12_FILTER_MIN_MAG_MIP_POINT;
    device->CreateSampler(&s2, sampler_cpu(2u));

    // Slot 3 (space0): LinearClamp fallback
    device->CreateSampler(&s1, sampler_cpu(3u));

    // Slots 4..7 (space1): ShadowCompare comparison sampler
    D3D12_SAMPLER_DESC s_cmp{};
    s_cmp.Filter = D3D12_FILTER_COMPARISON_MIN_MAG_LINEAR_MIP_POINT;
    s_cmp.AddressU = D3D12_TEXTURE_ADDRESS_MODE_BORDER;
    s_cmp.AddressV = D3D12_TEXTURE_ADDRESS_MODE_BORDER;
    s_cmp.AddressW = D3D12_TEXTURE_ADDRESS_MODE_BORDER;
    s_cmp.BorderColor[0] = 1.0f;
    s_cmp.BorderColor[1] = 1.0f;
    s_cmp.BorderColor[2] = 1.0f;
    s_cmp.BorderColor[3] = 1.0f;
    s_cmp.MaxAnisotropy = 1u;
    s_cmp.ComparisonFunc = D3D12_COMPARISON_FUNC_LESS_EQUAL;
    s_cmp.MinLOD = 0.0f;
    s_cmp.MaxLOD = D3D12_FLOAT32_MAX;
    for (uint32_t i = 4u; i < 8u; ++i) {
        device->CreateSampler(&s_cmp, sampler_cpu(i));
    }
}

ID3D12CommandSignature* D3D12DeviceContext::Impl::get_or_create_draw_indirect_sig(uint32_t stride) noexcept {
    if (auto it = draw_indirect_sigs.find(stride); it != draw_indirect_sigs.end()) {
        return it->second.get();
    }
    D3D12_INDIRECT_ARGUMENT_DESC arg{};
    arg.Type = D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED;
    D3D12_COMMAND_SIGNATURE_DESC desc{};
    desc.ByteStride = stride;
    desc.NumArgumentDescs = 1u;
    desc.pArgumentDescs = &arg;
    ComPtr<ID3D12CommandSignature> sig;
    if (FAILED(device->CreateCommandSignature(&desc, nullptr, IID_PPV_ARGS(sig.put())))) {
        return nullptr;
    }
    ID3D12CommandSignature* raw = sig.get();
    draw_indirect_sigs.emplace(stride, std::move(sig));
    return raw;
}

void D3D12DeviceContext::Impl::release_swapchain_resources() {
    for (TextureHandle& h : swapchain_textures) {
        if (h.is_valid() && h.index < textures.size()) {
            TextureSlot& slot = textures[h.index];
            if (slot.alive && slot.generation == h.generation) {
                free_rtv_index(slot.rtv_index);
                slot.rtv_index = UINT32_MAX;
                slot.resource.reset();
                slot.alive = false;
            }
        }
        h = {};
    }
    swapchain_width = 0u;
    swapchain_height = 0u;
}

VoidResult D3D12DeviceContext::Impl::create_swapchain_resources(uint32_t width, uint32_t height) {
    for (uint32_t i = 0; i < k_swapchain_buffer_count; ++i) {
        ComPtr<ID3D12Resource> backbuf;
        const HRESULT hr = swapchain->GetBuffer(i, IID_PPV_ARGS(backbuf.put()));
        if (FAILED(hr)) {
            release_swapchain_resources();
            return make_error(is_device_removed_hr(hr) ? ErrorCode::DeviceLost : ErrorCode::SurfaceLost,
                              "IDXGISwapChain::GetBuffer({}) failed ({})", i, hr_hex(hr));
        }

        const uint32_t rtv_idx = allocate_rtv_index();
        if (rtv_idx == UINT32_MAX) {
            release_swapchain_resources();
            return make_error(ErrorCode::SurfaceLost, "RTV descriptor heap exhausted for swapchain");
        }

        D3D12_RENDER_TARGET_VIEW_DESC rtv_desc{};
        rtv_desc.Format = DXGI_FORMAT_B8G8R8A8_UNORM_SRGB;
        rtv_desc.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2D;
        device->CreateRenderTargetView(backbuf.get(), &rtv_desc, rtv_cpu(rtv_idx));

        uint32_t idx = 0;
        for (; idx < textures.size(); ++idx) {
            if (!textures[idx].alive) break;
        }
        if (idx == textures.size()) textures.push_back(TextureSlot{});
        TextureSlot& slot = textures[idx];
        slot.generation += 1u;
        slot.alive = true;
        slot.is_cubemap = false;
        slot.is_3d = false;
        slot.is_swapchain = true;
        slot.resource = std::move(backbuf);
        slot.dxgi_format = DXGI_FORMAT_B8G8R8A8_UNORM_SRGB;
        slot.resource_format = DXGI_FORMAT_B8G8R8A8_UNORM;
        slot.rhi_format = TextureFormat::Bgra8Srgb;
        slot.usage = k_texture_usage_color_attachment | k_texture_usage_transfer_src;
        slot.samples = SampleCount::Count1;
        slot.width = width;
        slot.height = height;
        slot.depth = 1u;
        slot.mip_levels = 1u;
        slot.array_layers = 1u;
        slot.bindless_index = k_invalid_bindless_index;
        slot.rtv_index = rtv_idx;
        slot.dsv_index = UINT32_MAX;
        slot.read_only_dsv_index = UINT32_MAX;
        slot.subresource_states.assign(1u, D3D12_RESOURCE_STATE_PRESENT);

        swapchain_textures[i] = TextureHandle{ idx, slot.generation };
    }
    swapchain_width = width;
    swapchain_height = height;
    return {};
}

D3D12DeviceContext::D3D12DeviceContext() : m_impl(std::make_unique<Impl>()) {}
D3D12DeviceContext::~D3D12DeviceContext() {
    shutdown();
}

VoidResult D3D12DeviceContext::initialize(const rhi::DeviceCreateInfo& info) {
    shutdown();

    m_impl->hwnd = static_cast<HWND>(info.native_window_handle);
    m_impl->gpu_based_validation = info.enable_gpu_based_validation;
    m_impl->prefer_mailbox_present = info.prefer_mailbox_present;

    if (m_impl->hwnd == nullptr) {
        return make_error(ErrorCode::InvalidFormat, "D3D12DeviceContext requires a non-null HWND");
    }

    UINT dxgi_flags = 0u;
    if (info.enable_validation || info.enable_gpu_based_validation) {
        ComPtr<ID3D12Debug> debug_ctrl;
        if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(debug_ctrl.put())))) {
            debug_ctrl->EnableDebugLayer();
            if (info.enable_gpu_based_validation) {
                ComPtr<ID3D12Debug1> gpu_debug;
                if (FAILED(debug_ctrl->QueryInterface(IID_PPV_ARGS(gpu_debug.put())))) {
                    return make_error(ErrorCode::RhiError, "D3D12 GPU-based validation interface is unavailable");
                }
                gpu_debug->SetEnableGPUBasedValidation(TRUE);
                log::info("D3D12 GPU-based validation enabled");
            }
            dxgi_flags |= DXGI_CREATE_FACTORY_DEBUG;
            log::info("D3D12 Debug Layer enabled");
        } else if (info.enable_gpu_based_validation) {
            return make_error(ErrorCode::RhiError, "D3D12 GPU-based validation requires Windows Graphics Tools");
        } else {
            log::warn("D3D12 Debug Layer requested but unavailable (Graphics Tools optional feature not installed)");
        }
    }

    HRESULT hr = CreateDXGIFactory2(dxgi_flags, IID_PPV_ARGS(m_impl->factory.put()));
    if (FAILED(hr)) {
        return make_error(ErrorCode::RhiError, "CreateDXGIFactory2 failed ({})", hr_hex(hr));
    }

    // Check tearing support (for non-blocking / mailbox-like present)
    {
        BOOL tearing = FALSE;
        if (SUCCEEDED(m_impl->factory->CheckFeatureSupport(DXGI_FEATURE_PRESENT_ALLOW_TEARING, &tearing,
                                                           sizeof(tearing)))) {
            m_impl->allow_tearing = (tearing != FALSE);
        }
    }

    // Select best hardware adapter (prefer high-performance GPU)
    for (UINT i = 0;; ++i) {
        ComPtr<IDXGIAdapter1> cand;
        hr = m_impl->factory->EnumAdapterByGpuPreference(i, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,
                                                         IID_PPV_ARGS(cand.put()));
        if (hr == DXGI_ERROR_NOT_FOUND) break;
        if (FAILED(hr)) return make_error(ErrorCode::RhiError, "EnumAdapterByGpuPreference failed ({})", hr_hex(hr));
        DXGI_ADAPTER_DESC1 adesc{};
        hr = cand->GetDesc1(&adesc);
        if (FAILED(hr)) return make_error(ErrorCode::RhiError, "IDXGIAdapter1::GetDesc1 failed ({})", hr_hex(hr));
        if ((adesc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0u) continue;
        ComPtr<ID3D12Device5> candidate_device;
        hr = D3D12CreateDevice(cand.get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(candidate_device.put()));
        if (hr == DXGI_ERROR_UNSUPPORTED) continue;
        if (FAILED(hr)) {
            return make_error(is_device_removed_hr(hr) ? ErrorCode::DeviceLost : ErrorCode::RhiError,
                              "D3D12CreateDevice failed ({})", hr_hex(hr));
        }
        D3D12_FEATURE_DATA_SHADER_MODEL sm{ D3D_SHADER_MODEL_6_5 };
        hr = candidate_device->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof(sm));
        if (hr == E_INVALIDARG) continue; // The runtime does not recognize Shader Model 6.5.
        if (FAILED(hr)) return make_error(ErrorCode::RhiError, "D3D12 shader model query failed ({})", hr_hex(hr));
        if (sm.HighestShaderModel < D3D_SHADER_MODEL_6_5) continue;

        m_impl->device = std::move(candidate_device);
        m_impl->adapter = std::move(cand);
        char name_utf8[256]{};
        WideCharToMultiByte(CP_UTF8, 0, adesc.Description, -1, name_utf8, sizeof(name_utf8), nullptr, nullptr);
        log::info("D3D12 selected GPU: {} (VRAM: {} MB)", name_utf8, adesc.DedicatedVideoMemory / (1024ull * 1024ull));
        log::info("D3D12 highest shader model: 0x{:X}", static_cast<uint32_t>(sm.HighestShaderModel));
        break;
    }
    if (!m_impl->device) {
        return make_error(ErrorCode::UnsupportedFeature, "No hardware adapter supports D3D12 with Shader Model 6.5");
    }

    if (info.enable_validation || info.enable_gpu_based_validation) {
        hr = m_impl->device->QueryInterface(IID_PPV_ARGS(m_impl->info_queue.put()));
        if (FAILED(hr) && info.enable_gpu_based_validation) {
            return make_error(ErrorCode::RhiError, "D3D12 validation message queue unavailable ({})", hr_hex(hr));
        }
    }

    // Check DXR capabilities
    {
        D3D12_FEATURE_DATA_D3D12_OPTIONS5 opts5{};
        if (SUCCEEDED(m_impl->device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS5, &opts5, sizeof(opts5)))) {
            if (opts5.RaytracingTier >= D3D12_RAYTRACING_TIER_1_1) {
                m_impl->supports_ray_query = true;
                m_impl->supports_ray_tracing = true;
            } else if (opts5.RaytracingTier >= D3D12_RAYTRACING_TIER_1_0) {
                m_impl->supports_ray_tracing = true;
            }
        }
        m_impl->rt_pipeline_props.shader_group_handle_size = D3D12_SHADER_IDENTIFIER_SIZE_IN_BYTES;
        m_impl->rt_pipeline_props.shader_group_handle_alignment = D3D12_RAYTRACING_SHADER_RECORD_BYTE_ALIGNMENT;
        m_impl->rt_pipeline_props.shader_group_base_alignment = D3D12_RAYTRACING_SHADER_TABLE_BYTE_ALIGNMENT;
        m_impl->rt_pipeline_props.max_ray_recursion_depth = D3D12_RAYTRACING_MAX_DECLARABLE_TRACE_RECURSION_DEPTH;
        log::info("D3D12 capabilities: RayQuery={}, RayTracing(DXR)={}, Tearing={}", m_impl->supports_ray_query,
                  m_impl->supports_ray_tracing, m_impl->allow_tearing);
    }

    // Command queue
    {
        D3D12_COMMAND_QUEUE_DESC qdesc{};
        qdesc.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
        qdesc.Priority = info.low_priority_queue ? D3D12_COMMAND_QUEUE_PRIORITY_NORMAL : D3D12_COMMAND_QUEUE_PRIORITY_NORMAL;
        qdesc.Flags = D3D12_COMMAND_QUEUE_FLAG_NONE;
        hr = m_impl->device->CreateCommandQueue(&qdesc, IID_PPV_ARGS(m_impl->queue.put()));
        if (FAILED(hr)) {
            return make_error(ErrorCode::RhiError, "CreateCommandQueue failed ({})", hr_hex(hr));
        }

        UINT64 freq = 0u;
        if (SUCCEEDED(m_impl->queue->GetTimestampFrequency(&freq)) && freq > 0u) {
            m_impl->timestamp_period_ns = 1e9f / static_cast<float>(freq);
        }
    }

    // Fence & event
    hr = m_impl->device->CreateFence(0u, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(m_impl->fence.put()));
    if (FAILED(hr)) {
        return make_error(ErrorCode::RhiError, "CreateFence failed ({})", hr_hex(hr));
    }
    m_impl->fence_event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (!m_impl->fence_event) {
        return make_error(ErrorCode::RhiError, "CreateEventW failed for D3D12 fence");
    }

    // Descriptor heaps
    {
        D3D12_DESCRIPTOR_HEAP_DESC hd{};
        hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        hd.NumDescriptors = k_desc_total_count;
        hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
        hr = m_impl->device->CreateDescriptorHeap(&hd, IID_PPV_ARGS(m_impl->cbv_srv_uav_heap.put()));
        if (FAILED(hr)) return make_error(ErrorCode::RhiError, "CreateDescriptorHeap(CBV/SRV/UAV) failed");
        m_impl->cbv_srv_uav_inc = m_impl->device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);

        hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER;
        hd.NumDescriptors = k_sampler_heap_capacity;
        hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
        hr = m_impl->device->CreateDescriptorHeap(&hd, IID_PPV_ARGS(m_impl->sampler_heap.put()));
        if (FAILED(hr)) return make_error(ErrorCode::RhiError, "CreateDescriptorHeap(SAMPLER) failed");
        m_impl->sampler_inc = m_impl->device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER);

        hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_RTV;
        hd.NumDescriptors = k_rtv_heap_capacity;
        hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_NONE;
        hr = m_impl->device->CreateDescriptorHeap(&hd, IID_PPV_ARGS(m_impl->rtv_heap.put()));
        if (FAILED(hr)) return make_error(ErrorCode::RhiError, "CreateDescriptorHeap(RTV) failed");
        m_impl->rtv_inc = m_impl->device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);

        hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_DSV;
        hd.NumDescriptors = k_dsv_heap_capacity;
        hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_NONE;
        hr = m_impl->device->CreateDescriptorHeap(&hd, IID_PPV_ARGS(m_impl->dsv_heap.put()));
        if (FAILED(hr)) return make_error(ErrorCode::RhiError, "CreateDescriptorHeap(DSV) failed");
        m_impl->dsv_inc = m_impl->device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_DSV);
    }

    if (auto r = m_impl->create_root_signatures(); !r) {
        return r;
    }
    m_impl->init_null_descriptors();
    m_impl->init_samplers(TextureFilter::Aniso8x);

    // Upload command allocator & command list
    hr = m_impl->device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT,
                                                IID_PPV_ARGS(m_impl->upload_allocator.put()));
    if (FAILED(hr)) return make_error(ErrorCode::RhiError, "CreateCommandAllocator(upload) failed");
    hr = m_impl->device->CreateCommandList(0u, D3D12_COMMAND_LIST_TYPE_DIRECT, m_impl->upload_allocator.get(), nullptr,
                                           IID_PPV_ARGS(m_impl->upload_cmd_list.put()));
    if (FAILED(hr)) return make_error(ErrorCode::RhiError, "CreateCommandList(upload) failed");
    m_impl->upload_cmd_list->Close();

    // Per-frame command allocators, lists, and inline upload rings
    constexpr uint64_t k_initial_frame_ring = 4ull * 1024ull * 1024ull;
    for (uint32_t i = 0; i < k_frames_in_flight; ++i) {
        auto& f = m_impl->frames[i];
        hr = m_impl->device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT,
                                                    IID_PPV_ARGS(f.cmd_allocator.put()));
        if (FAILED(hr)) return make_error(ErrorCode::RhiError, "CreateCommandAllocator(frame {}) failed", i);
        hr = m_impl->device->CreateCommandList(0u, D3D12_COMMAND_LIST_TYPE_DIRECT, f.cmd_allocator.get(), nullptr,
                                               IID_PPV_ARGS(f.cmd_list.put()));
        if (FAILED(hr)) return make_error(ErrorCode::RhiError, "CreateCommandList(frame {}) failed", i);
        f.cmd_list->Close();

        D3D12_HEAP_PROPERTIES hp{};
        hp.Type = D3D12_HEAP_TYPE_UPLOAD;
        D3D12_RESOURCE_DESC rd{};
        rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        rd.Width = k_initial_frame_ring;
        rd.Height = 1u;
        rd.DepthOrArraySize = 1u;
        rd.MipLevels = 1u;
        rd.SampleDesc.Count = 1u;
        rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        hr = m_impl->device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_GENERIC_READ,
                                                     nullptr, IID_PPV_ARGS(f.upload_ring.put()));
        if (FAILED(hr)) return make_error(ErrorCode::RhiError, "CreateCommittedResource(frame upload ring) failed");
        D3D12_RANGE read_range{ 0u, 0u };
        hr = f.upload_ring->Map(0u, &read_range, &f.upload_ring_mapped);
        if (FAILED(hr)) return make_error(ErrorCode::RhiError, "Map(frame upload ring) failed");
        f.upload_ring_size = k_initial_frame_ring;
        f.upload_ring_offset = 0u;
    }

    // Create BaseInstance identity VB ({0, 1, ..., 65535})
    {
        const uint64_t byte_size = static_cast<uint64_t>(k_base_instance_capacity) * sizeof(uint32_t);
        D3D12_HEAP_PROPERTIES hp{};
        hp.Type = D3D12_HEAP_TYPE_DEFAULT;
        D3D12_RESOURCE_DESC rd{};
        rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        rd.Width = byte_size;
        rd.Height = 1u;
        rd.DepthOrArraySize = 1u;
        rd.MipLevels = 1u;
        rd.SampleDesc.Count = 1u;
        rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        hr = m_impl->device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COMMON,
                                                     nullptr, IID_PPV_ARGS(m_impl->base_instance_vb.put()));
        if (FAILED(hr)) return make_error(ErrorCode::RhiError, "CreateCommittedResource(base_instance_vb) failed");

        if (!m_impl->ensure_staging_capacity(byte_size)) {
            return make_error(ErrorCode::RhiError, "Failed to allocate staging for base_instance_vb");
        }
        auto* dst = static_cast<uint32_t*>(m_impl->staging_mapped);
        for (uint32_t i = 0; i < k_base_instance_capacity; ++i) {
            dst[i] = i;
        }
        auto up_res = m_impl->submit_upload_immediate([&](ID3D12GraphicsCommandList4* cmd) {
            D3D12_RESOURCE_BARRIER b{};
            b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            b.Transition.pResource = m_impl->base_instance_vb.get();
            b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
            b.Transition.StateBefore = D3D12_RESOURCE_STATE_COMMON;
            b.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_DEST;
            cmd->ResourceBarrier(1u, &b);

            cmd->CopyBufferRegion(m_impl->base_instance_vb.get(), 0u, m_impl->staging_buf.get(), 0u, byte_size);

            b.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
            b.Transition.StateAfter = D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER;
            cmd->ResourceBarrier(1u, &b);
        });
        if (!up_res) return up_res;

        m_impl->base_instance_vbv.BufferLocation = m_impl->base_instance_vb->GetGPUVirtualAddress();
        m_impl->base_instance_vbv.SizeInBytes = static_cast<UINT>(byte_size);
        m_impl->base_instance_vbv.StrideInBytes = sizeof(uint32_t);
    }

    // Create DXGI swapchain
    {
        const uint32_t sw = std::max(1u, info.width);
        const uint32_t sh = std::max(1u, info.height);
        DXGI_SWAP_CHAIN_DESC1 sc_desc{};
        sc_desc.Width = sw;
        sc_desc.Height = sh;
        sc_desc.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
        sc_desc.SampleDesc.Count = 1u;
        sc_desc.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
        sc_desc.BufferCount = k_swapchain_buffer_count;
        sc_desc.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
        sc_desc.Flags = m_impl->allow_tearing ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0u;

        ComPtr<IDXGISwapChain1> sc1;
        hr = m_impl->factory->CreateSwapChainForHwnd(m_impl->queue.get(), m_impl->hwnd, &sc_desc, nullptr, nullptr,
                                                     sc1.put());
        if (FAILED(hr)) {
            return make_error(ErrorCode::RhiError, "CreateSwapChainForHwnd failed ({})", hr_hex(hr));
        }
        m_impl->factory->MakeWindowAssociation(m_impl->hwnd, DXGI_MWA_NO_ALT_ENTER);
        hr = sc1->QueryInterface(IID_PPV_ARGS(m_impl->swapchain.put()));
        if (FAILED(hr)) {
            return make_error(ErrorCode::RhiError, "QueryInterface(IDXGISwapChain4) failed ({})", hr_hex(hr));
        }
        if (auto r = m_impl->create_swapchain_resources(sw, sh); !r) {
            return r;
        }
    }

    return {};
}

void D3D12DeviceContext::shutdown() {
    if (!m_impl) return;
    if (m_impl->device) {
        (void)m_impl->wait_idle_internal();
        m_impl->flush_debug_messages();
    }
    m_impl->info_queue.reset();
    m_impl->release_staging();
    m_impl->release_swapchain_resources();
    m_impl->buffers.clear();
    m_impl->textures.clear();
    m_impl->pipelines.clear();
    m_impl->accel_structs.clear();
    m_impl->query_pools.clear();
    m_impl->draw_indirect_sigs.clear();
    m_impl->base_instance_vb.reset();
    for (auto& f : m_impl->frames) {
        if (f.upload_ring && f.upload_ring_mapped) {
            f.upload_ring->Unmap(0u, nullptr);
            f.upload_ring_mapped = nullptr;
        }
        f.upload_ring.reset();
        f.cmd_list.reset();
        f.cmd_allocator.reset();
        f.fence_value = 0u;
    }
    m_impl->upload_cmd_list.reset();
    m_impl->upload_allocator.reset();
    m_impl->shared_root_sig.reset();
    m_impl->rt_root_sig.reset();
    m_impl->cbv_srv_uav_heap.reset();
    m_impl->sampler_heap.reset();
    m_impl->rtv_heap.reset();
    m_impl->dsv_heap.reset();
    m_impl->swapchain.reset();
    m_impl->fence.reset();
    if (m_impl->fence_event) {
        CloseHandle(m_impl->fence_event);
        m_impl->fence_event = nullptr;
    }
    m_impl->queue.reset();
    m_impl->device.reset();
    m_impl->adapter.reset();
    m_impl->factory.reset();
    m_impl->free_bindless_indices.clear();
    m_impl->next_bindless_index = 0u;
    m_impl->free_cubemap_indices.clear();
    m_impl->next_cubemap_index = 0u;
    m_impl->free_rtv_indices.clear();
    m_impl->next_rtv_index = 0u;
    m_impl->free_dsv_indices.clear();
    m_impl->next_dsv_index = 0u;
    m_impl->swapchain_width = 0u;
    m_impl->swapchain_height = 0u;
}

void D3D12DeviceContext::save_pipeline_cache() const {
    // D3D12 driver caches compiled PSOs automatically; no explicit file flush required.
}

VoidResult D3D12DeviceContext::resize_swapchain(uint32_t width, uint32_t height) {
    if (!m_impl || !m_impl->swapchain) return {};
    if (width == 0u || height == 0u) return {};
    if (width == m_impl->swapchain_width && height == m_impl->swapchain_height) return {};

    if (auto r = m_impl->wait_idle_internal(); !r) return r;
    m_impl->release_swapchain_resources();

    const UINT flags = m_impl->allow_tearing ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0u;
    const HRESULT hr =
        m_impl->swapchain->ResizeBuffers(k_swapchain_buffer_count, width, height, DXGI_FORMAT_B8G8R8A8_UNORM, flags);
    if (FAILED(hr)) {
        return make_error(is_device_removed_hr(hr) ? ErrorCode::DeviceLost : ErrorCode::SurfaceLost,
                          "IDXGISwapChain::ResizeBuffers({}x{}) failed ({})", width, height, hr_hex(hr));
    }
    return m_impl->create_swapchain_resources(width, height);
}

VoidResult D3D12DeviceContext::set_prefer_mailbox_present(bool enable) {
    if (m_impl) {
        m_impl->prefer_mailbox_present = enable;
    }
    return {};
}

void D3D12DeviceContext::wait_idle() const {
    if (m_impl) {
        (void)m_impl->wait_idle_internal();
        m_impl->flush_debug_messages();
    }
}

Result<bool> D3D12DeviceContext::begin_frame(FrameContext& out_frame) {
    out_frame = {};
    if (!m_impl || !m_impl->device || !m_impl->swapchain) {
        return make_error(ErrorCode::RhiError, "D3D12DeviceContext not initialized");
    }
    if (m_impl->swapchain_width == 0u || m_impl->swapchain_height == 0u) {
        return false;
    }

    const uint32_t slot = m_impl->current_frame_slot;
    FrameSync& f = m_impl->frames[slot];
    if (auto r = m_impl->wait_for_fence(f.fence_value); !r) {
        return std::unexpected(r.error());
    }

    f.upload_ring_offset = 0u;
    HRESULT hr = f.cmd_allocator->Reset();
    if (FAILED(hr)) {
        return make_error(is_device_removed_hr(hr) ? ErrorCode::DeviceLost : ErrorCode::RhiError,
                          "CommandAllocator::Reset failed ({})", hr_hex(hr));
    }
    hr = f.cmd_list->Reset(f.cmd_allocator.get(), nullptr);
    if (FAILED(hr)) {
        return make_error(is_device_removed_hr(hr) ? ErrorCode::DeviceLost : ErrorCode::RhiError,
                          "CommandList::Reset failed ({})", hr_hex(hr));
    }

    ID3D12DescriptorHeap* heaps[2] = { m_impl->cbv_srv_uav_heap.get(), m_impl->sampler_heap.get() };
    f.cmd_list->SetDescriptorHeaps(2u, heaps);

    m_impl->frame_cmd_list.reset(m_impl.get(), f.cmd_list.get(), slot);

    const uint32_t bb_index = m_impl->swapchain->GetCurrentBackBufferIndex();
    out_frame.cmd = &m_impl->frame_cmd_list;
    out_frame.swapchain_texture = m_impl->swapchain_textures[bb_index];
    out_frame.swapchain_image_index = bb_index;
    out_frame.frame_slot = slot;
    out_frame.width = m_impl->swapchain_width;
    out_frame.height = m_impl->swapchain_height;
    return true;
}

VoidResult D3D12DeviceContext::end_frame_and_present(const FrameContext& frame) {
    if (!m_impl || !m_impl->device || !m_impl->swapchain) {
        return make_error(ErrorCode::RhiError, "D3D12DeviceContext not initialized");
    }

    FrameSync& f = m_impl->frames[frame.frame_slot];
    const HRESULT close_hr = f.cmd_list->Close();
    if (FAILED(close_hr)) {
        return make_error(ErrorCode::RhiError, "CommandList::Close failed ({})", hr_hex(close_hr));
    }

    ID3D12CommandList* lists[1] = { f.cmd_list.get() };
    m_impl->queue->ExecuteCommandLists(1u, lists);

    const UINT sync_interval = (m_impl->prefer_mailbox_present && m_impl->allow_tearing) ? 0u : 1u;
    const UINT present_flags = (sync_interval == 0u) ? DXGI_PRESENT_ALLOW_TEARING : 0u;
    const HRESULT present_hr = m_impl->swapchain->Present(sync_interval, present_flags);
    if (FAILED(present_hr)) {
        return make_error(is_device_removed_hr(present_hr) ? ErrorCode::DeviceLost : ErrorCode::RhiError,
                          "IDXGISwapChain::Present failed ({})", hr_hex(present_hr));
    }

    const uint64_t signal_val = m_impl->next_fence_value++;
    const HRESULT sig_hr = m_impl->queue->Signal(m_impl->fence.get(), signal_val);
    if (FAILED(sig_hr)) {
        return make_error(is_device_removed_hr(sig_hr) ? ErrorCode::DeviceLost : ErrorCode::RhiError,
                          "CommandQueue::Signal failed ({})", hr_hex(sig_hr));
    }
    f.fence_value = signal_val;
    m_impl->current_frame_slot = (m_impl->current_frame_slot + 1u) % k_frames_in_flight;
    if (m_impl->gpu_based_validation) {
        // GPU validation messages become available only after execution finishes.
        auto result = m_impl->wait_for_fence(signal_val);
        m_impl->flush_debug_messages();
        return result;
    }
    m_impl->flush_debug_messages();
    return {};
}

VoidResult D3D12DeviceContext::submit_one_shot(const std::function<void(ICommandList&)>& record_fn) {
    if (!m_impl || !m_impl->device || !record_fn) return {};
    if (m_impl->upload_batch_recording) {
        if (auto r = m_impl->flush_upload_batch(); !r) return r;
    }

    // Use frame slot 0's upload ring safely after idling the GPU
    if (auto r = m_impl->wait_idle_internal(); !r) return r;
    m_impl->frames[0].upload_ring_offset = 0u;

    HRESULT hr = m_impl->upload_allocator->Reset();
    if (FAILED(hr)) return make_error(ErrorCode::RhiError, "upload_allocator->Reset failed ({})", hr_hex(hr));
    hr = m_impl->upload_cmd_list->Reset(m_impl->upload_allocator.get(), nullptr);
    if (FAILED(hr)) return make_error(ErrorCode::RhiError, "upload_cmd_list->Reset failed ({})", hr_hex(hr));

    ID3D12DescriptorHeap* heaps[2] = { m_impl->cbv_srv_uav_heap.get(), m_impl->sampler_heap.get() };
    m_impl->upload_cmd_list->SetDescriptorHeaps(2u, heaps);

    D3D12CommandList one_shot_cmd{};
    one_shot_cmd.reset(m_impl.get(), m_impl->upload_cmd_list.get(), 0u);
    record_fn(one_shot_cmd);

    hr = m_impl->upload_cmd_list->Close();
    if (FAILED(hr)) return make_error(ErrorCode::RhiError, "upload_cmd_list->Close failed ({})", hr_hex(hr));

    ID3D12CommandList* lists[1] = { m_impl->upload_cmd_list.get() };
    m_impl->queue->ExecuteCommandLists(1u, lists);
    auto wait_res = m_impl->wait_idle_internal();
    m_impl->flush_debug_messages();
    return wait_res;
}

Result<QueryPoolHandle> D3D12DeviceContext::create_query_pool(const QueryPoolDesc& desc) {
    if (!m_impl || !m_impl->device || desc.count == 0u) {
        return make_error(ErrorCode::InvalidFormat, "Invalid create_query_pool parameters");
    }

    D3D12_QUERY_HEAP_DESC qh{};
    qh.Count = desc.count;
    qh.Type = (desc.type == QueryType::PipelineStatistics) ? D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS
                                                           : D3D12_QUERY_HEAP_TYPE_TIMESTAMP;

    ComPtr<ID3D12QueryHeap> heap;
    HRESULT hr = m_impl->device->CreateQueryHeap(&qh, IID_PPV_ARGS(heap.put()));
    if (FAILED(hr)) {
        return make_error(ErrorCode::RhiError, "CreateQueryHeap failed ({})", hr_hex(hr));
    }

    const uint64_t elem_size = (desc.type == QueryType::PipelineStatistics)
                                   ? sizeof(D3D12_QUERY_DATA_PIPELINE_STATISTICS)
                                   : sizeof(uint64_t);
    const uint64_t buf_size = static_cast<uint64_t>(desc.count) * elem_size;

    D3D12_HEAP_PROPERTIES hp{};
    hp.Type = D3D12_HEAP_TYPE_READBACK;
    D3D12_RESOURCE_DESC rd{};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width = buf_size;
    rd.Height = 1u;
    rd.DepthOrArraySize = 1u;
    rd.MipLevels = 1u;
    rd.SampleDesc.Count = 1u;
    rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;

    ComPtr<ID3D12Resource> rb;
    hr = m_impl->device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COPY_DEST,
                                                 nullptr, IID_PPV_ARGS(rb.put()));
    if (FAILED(hr)) {
        return make_error(ErrorCode::RhiError, "CreateCommittedResource(query readback) failed ({})", hr_hex(hr));
    }

    void* mapped = nullptr;
    hr = rb->Map(0u, nullptr, &mapped);
    if (FAILED(hr)) {
        return make_error(ErrorCode::RhiError, "Map(query readback) failed ({})", hr_hex(hr));
    }
    std::memset(mapped, 0, static_cast<size_t>(buf_size));

    uint32_t idx = 0;
    for (; idx < m_impl->query_pools.size(); ++idx) {
        if (!m_impl->query_pools[idx].alive) break;
    }
    if (idx == m_impl->query_pools.size()) m_impl->query_pools.push_back(QueryPoolSlot{});
    QueryPoolSlot& slot = m_impl->query_pools[idx];
    slot.generation += 1u;
    slot.alive = true;
    slot.type = desc.type;
    slot.count = desc.count;
    slot.heap = std::move(heap);
    slot.readback_buf = std::move(rb);
    slot.readback_mapped = mapped;
    return QueryPoolHandle{ idx, slot.generation };
}

void D3D12DeviceContext::destroy_query_pool(QueryPoolHandle handle) {
    if (!m_impl) return;
    QueryPoolSlot* slot = m_impl->lookup_query_pool(handle);
    if (!slot) return;
    if (slot->readback_buf && slot->readback_mapped) {
        slot->readback_buf->Unmap(0u, nullptr);
    }
    slot->readback_mapped = nullptr;
    slot->readback_buf.reset();
    slot->heap.reset();
    slot->alive = false;
}

bool D3D12DeviceContext::get_query_pool_results(QueryPoolHandle handle, uint32_t first_query, uint32_t query_count,
                                                std::span<uint64_t> out_values) const {
    if (!m_impl || query_count == 0u) return false;
    const QueryPoolSlot* slot = m_impl->lookup_query_pool(handle);
    if (!slot || !slot->readback_mapped || first_query + query_count > slot->count) return false;

    if (slot->type == QueryType::PipelineStatistics) {
        if (out_values.size() < static_cast<size_t>(query_count) * 3u) return false;
        const auto* src = static_cast<const D3D12_QUERY_DATA_PIPELINE_STATISTICS*>(slot->readback_mapped);
        for (uint32_t i = 0; i < query_count; ++i) {
            const auto& s = src[first_query + i];
            out_values[i * 3u + 0u] = s.IAPrimitives;
            out_values[i * 3u + 1u] = s.VSInvocations;
            out_values[i * 3u + 2u] = s.PSInvocations;
        }
        return true;
    }

    if (out_values.size() < query_count) return false;
    const auto* src = static_cast<const uint64_t*>(slot->readback_mapped);
    std::memcpy(out_values.data(), src + first_query, static_cast<size_t>(query_count) * sizeof(uint64_t));
    return true;
}

TextureFormat D3D12DeviceContext::swapchain_format() const noexcept {
    return m_impl ? m_impl->swapchain_format : TextureFormat::Bgra8Srgb;
}
uint32_t D3D12DeviceContext::swapchain_width() const noexcept {
    return m_impl ? m_impl->swapchain_width : 0u;
}
uint32_t D3D12DeviceContext::swapchain_height() const noexcept {
    return m_impl ? m_impl->swapchain_height : 0u;
}

bool D3D12DeviceContext::supports_format_as_hdr_color_target(TextureFormat format) const noexcept {
    if (!m_impl || !m_impl->device) return false;
    D3D12_FEATURE_DATA_FORMAT_SUPPORT fs{};
    fs.Format = to_dxgi_format(format);
    if (fs.Format == DXGI_FORMAT_UNKNOWN) return false;
    if (FAILED(m_impl->device->CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, &fs, sizeof(fs)))) return false;
    const D3D12_FORMAT_SUPPORT1 req = D3D12_FORMAT_SUPPORT1_RENDER_TARGET | D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE;
    return (fs.Support1 & req) == req;
}

bool D3D12DeviceContext::supports_format_as_storage_image(TextureFormat format) const noexcept {
    if (!m_impl || !m_impl->device) return false;
    D3D12_FEATURE_DATA_FORMAT_SUPPORT fs{};
    fs.Format = to_dxgi_format(format);
    if (fs.Format == DXGI_FORMAT_UNKNOWN) return false;
    if (FAILED(m_impl->device->CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, &fs, sizeof(fs)))) return false;
    const auto required = D3D12_FORMAT_SUPPORT2_UAV_TYPED_LOAD | D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE;
    return (fs.Support1 & D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW) != 0u &&
           (fs.Support2 & required) == required;
}

SampleCount D3D12DeviceContext::clamp_supported_msaa(SampleCount requested, TextureFormat color_fmt) const noexcept {
    if (!m_impl || !m_impl->device || requested == SampleCount::Count1) return SampleCount::Count1;
    const DXGI_FORMAT dxgi_color = to_dxgi_format(color_fmt);
    if (dxgi_color == DXGI_FORMAT_UNKNOWN) return SampleCount::Count1;

    auto supports_count = [&](UINT count) -> bool {
        D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS mc{ dxgi_color, count, D3D12_MULTISAMPLE_QUALITY_LEVELS_FLAG_NONE,
                                                          0u };
        D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS md{ DXGI_FORMAT_D32_FLOAT, count,
                                                          D3D12_MULTISAMPLE_QUALITY_LEVELS_FLAG_NONE, 0u };
        if (FAILED(m_impl->device->CheckFeatureSupport(D3D12_FEATURE_MULTISAMPLE_QUALITY_LEVELS, &mc, sizeof(mc))) ||
            mc.NumQualityLevels == 0u) {
            return false;
        }
        if (FAILED(m_impl->device->CheckFeatureSupport(D3D12_FEATURE_MULTISAMPLE_QUALITY_LEVELS, &md, sizeof(md))) ||
            md.NumQualityLevels == 0u) {
            return false;
        }
        return true;
    };

    if (requested == SampleCount::Count4) {
        if (supports_count(4u)) return SampleCount::Count4;
        if (supports_count(2u)) return SampleCount::Count2;
        return SampleCount::Count1;
    }
    if (requested == SampleCount::Count2 && supports_count(2u)) {
        return SampleCount::Count2;
    }
    return SampleCount::Count1;
}

bool D3D12DeviceContext::supports_sampled_depth(SampleCount samples) const noexcept {
    if (!m_impl || !m_impl->device) return false;
    if (samples == SampleCount::Count1) return true;
    D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS md{ DXGI_FORMAT_R32_FLOAT, static_cast<UINT>(samples),
                                                      D3D12_MULTISAMPLE_QUALITY_LEVELS_FLAG_NONE, 0u };
    return SUCCEEDED(m_impl->device->CheckFeatureSupport(D3D12_FEATURE_MULTISAMPLE_QUALITY_LEVELS, &md, sizeof(md))) &&
           md.NumQualityLevels > 0u;
}

bool D3D12DeviceContext::supports_sampled_msaa_depth() const noexcept {
    return supports_sampled_depth(SampleCount::Count4);
}
bool D3D12DeviceContext::supports_demote_to_helper_invocation() const noexcept {
    return true; // HLSL clip/discard in SM 6.6 preserves quad derivatives in D3D12.
}
bool D3D12DeviceContext::supports_multi_draw_indirect() const noexcept {
    return true;
}
bool D3D12DeviceContext::supports_ray_query() const noexcept {
    return m_impl && m_impl->supports_ray_query;
}
bool D3D12DeviceContext::supports_ray_tracing() const noexcept {
    return m_impl && m_impl->supports_ray_tracing;
}
RtPipelineProperties D3D12DeviceContext::rt_pipeline_properties() const noexcept {
    return m_impl ? m_impl->rt_pipeline_props : RtPipelineProperties{};
}
uint32_t D3D12DeviceContext::min_as_scratch_alignment() const noexcept {
    return D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BYTE_ALIGNMENT;
}
float D3D12DeviceContext::timestamp_period_ns() const noexcept {
    return m_impl ? m_impl->timestamp_period_ns : 0.0f;
}
uint32_t D3D12DeviceContext::timestamp_valid_bits() const noexcept {
    return m_impl ? m_impl->timestamp_valid_bits : 0u;
}

} // namespace slw::rhi::d3d12
