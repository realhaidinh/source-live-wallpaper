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

uint32_t calc_subresource(uint32_t mip, uint32_t array_slice, uint32_t mip_levels) noexcept {
    return mip + array_slice * mip_levels;
}

void create_buffer_srv(ID3D12Device* device, const BufferSlot& slot, uint32_t stride,
                       D3D12_CPU_DESCRIPTOR_HANDLE dst) noexcept {
    D3D12_SHADER_RESOURCE_VIEW_DESC d{};
    d.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
    d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    if (stride == 0u) {
        d.Format = DXGI_FORMAT_R32_TYPELESS;
        d.Buffer.NumElements = static_cast<UINT>(std::max<uint64_t>(1ull, slot.size_bytes / 4ull));
        d.Buffer.StructureByteStride = 0u;
        d.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW;
    } else {
        d.Format = DXGI_FORMAT_UNKNOWN;
        d.Buffer.NumElements = static_cast<UINT>(std::max<uint64_t>(1ull, slot.size_bytes / stride));
        d.Buffer.StructureByteStride = stride;
        d.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_NONE;
    }
    device->CreateShaderResourceView(slot.resource.get(), &d, dst);
}

void create_buffer_uav(ID3D12Device* device, const BufferSlot& slot, uint32_t stride,
                       D3D12_CPU_DESCRIPTOR_HANDLE dst) noexcept {
    if (slot.host_visible || !slot.resource) return;
    D3D12_UNORDERED_ACCESS_VIEW_DESC d{};
    d.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
    if (stride == 0u) {
        d.Format = DXGI_FORMAT_R32_TYPELESS;
        d.Buffer.NumElements = static_cast<UINT>(std::max<uint64_t>(1ull, slot.size_bytes / 4ull));
        d.Buffer.StructureByteStride = 0u;
        d.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
    } else {
        d.Format = DXGI_FORMAT_UNKNOWN;
        d.Buffer.NumElements = static_cast<UINT>(std::max<uint64_t>(1ull, slot.size_bytes / stride));
        d.Buffer.StructureByteStride = stride;
        d.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_NONE;
    }
    device->CreateUnorderedAccessView(slot.resource.get(), nullptr, &d, dst);
}

D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS to_d3d12_as_flags(uint32_t flags,
                                                                      AccelerationStructureBuildMode mode) noexcept {
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS out = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_NONE;
    if (flags & k_as_build_allow_update) out |= D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE;
    if (flags & k_as_build_prefer_fast_trace)
        out |= D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE;
    if (flags & k_as_build_prefer_fast_build)
        out |= D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD;
    if (mode == AccelerationStructureBuildMode::Update)
        out |= D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE;
    return out;
}

} // namespace

void D3D12DeviceContext::Impl::release_staging() noexcept {
    if (staging_buf && staging_mapped) {
        staging_buf->Unmap(0u, nullptr);
    }
    staging_mapped = nullptr;
    staging_buf.reset();
    staging_size_bytes = 0u;
}

bool D3D12DeviceContext::Impl::ensure_staging_capacity(uint64_t min_bytes) {
    if (staging_buf && staging_size_bytes >= min_bytes && staging_mapped != nullptr) {
        return true;
    }
    release_staging();
    const uint64_t alloc_bytes = std::max<uint64_t>(min_bytes, 4ull * 1024ull * 1024ull);

    D3D12_HEAP_PROPERTIES hp{};
    hp.Type = D3D12_HEAP_TYPE_UPLOAD;
    D3D12_RESOURCE_DESC rd{};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width = alloc_bytes;
    rd.Height = 1u;
    rd.DepthOrArraySize = 1u;
    rd.MipLevels = 1u;
    rd.SampleDesc.Count = 1u;
    rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;

    if (FAILED(device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_GENERIC_READ,
                                               nullptr, IID_PPV_ARGS(staging_buf.put())))) {
        release_staging();
        return false;
    }
    D3D12_RANGE read_range{ 0u, 0u };
    if (FAILED(staging_buf->Map(0u, &read_range, &staging_mapped)) || staging_mapped == nullptr) {
        release_staging();
        return false;
    }
    staging_size_bytes = alloc_bytes;
    return true;
}

VoidResult
D3D12DeviceContext::Impl::submit_upload_immediate(const std::function<void(ID3D12GraphicsCommandList4*)>& record_fn) {
    if (upload_batch_recording) {
        if (auto r = flush_upload_batch(); !r) return r;
    }
    HRESULT hr = upload_allocator->Reset();
    if (FAILED(hr)) return make_error(ErrorCode::RhiError, "upload_allocator->Reset failed ({})", hr_hex(hr));
    hr = upload_cmd_list->Reset(upload_allocator.get(), nullptr);
    if (FAILED(hr)) return make_error(ErrorCode::RhiError, "upload_cmd_list->Reset failed ({})", hr_hex(hr));

    record_fn(upload_cmd_list.get());

    hr = upload_cmd_list->Close();
    if (FAILED(hr)) return make_error(ErrorCode::RhiError, "upload_cmd_list->Close failed ({})", hr_hex(hr));

    ID3D12CommandList* lists[1] = { upload_cmd_list.get() };
    queue->ExecuteCommandLists(1u, lists);
    return wait_idle_internal();
}

VoidResult D3D12DeviceContext::Impl::flush_upload_batch() {
    if (!upload_batch_recording) {
        upload_batch_offset = 0u;
        upload_batch_ops = 0u;
        return {};
    }
    upload_batch_recording = false;
    upload_batch_offset = 0u;
    upload_batch_ops = 0u;

    const HRESULT hr = upload_cmd_list->Close();
    if (FAILED(hr)) {
        return make_error(ErrorCode::RhiError, "upload_cmd_list->Close (batch) failed ({})", hr_hex(hr));
    }
    ID3D12CommandList* lists[1] = { upload_cmd_list.get() };
    queue->ExecuteCommandLists(1u, lists);
    return wait_idle_internal();
}

Result<uint64_t> D3D12DeviceContext::Impl::reserve_upload_batch_space(uint64_t needed_bytes, uint64_t alignment) {
    constexpr uint64_t k_batch_staging_budget = 64ull * 1024ull * 1024ull;
    uint64_t aligned_off = align_up_u64(upload_batch_offset, alignment);

    if (upload_batch_ops > 0u &&
        (aligned_off + needed_bytes > staging_size_bytes || aligned_off + needed_bytes > k_batch_staging_budget)) {
        if (auto flush_res = flush_upload_batch(); !flush_res) {
            return std::unexpected(flush_res.error());
        }
        aligned_off = 0u;
    }

    if (staging_size_bytes < aligned_off + needed_bytes) {
        if (upload_batch_ops > 0u) {
            if (auto flush_res = flush_upload_batch(); !flush_res) {
                return std::unexpected(flush_res.error());
            }
            aligned_off = 0u;
        }
        const uint64_t target_cap = std::max(needed_bytes, std::min(k_batch_staging_budget, 32ull * 1024ull * 1024ull));
        if (!ensure_staging_capacity(target_cap)) {
            return make_error(ErrorCode::RhiError, "Failed to allocate batched upload staging buffer ({} bytes)",
                              target_cap);
        }
    }

    if (!upload_batch_recording) {
        HRESULT hr = upload_allocator->Reset();
        if (FAILED(hr)) return make_error(ErrorCode::RhiError, "upload_allocator->Reset (batch) failed ({})", hr_hex(hr));
        hr = upload_cmd_list->Reset(upload_allocator.get(), nullptr);
        if (FAILED(hr)) return make_error(ErrorCode::RhiError, "upload_cmd_list->Reset (batch) failed ({})", hr_hex(hr));
        upload_batch_recording = true;
    }

    return aligned_off;
}

Result<BufferHandle> D3D12DeviceContext::create_buffer(const BufferDesc& desc, std::span<const std::byte> initial_data) {
    if (!m_impl || !m_impl->device) {
        return make_error(ErrorCode::RhiError, "D3D12DeviceContext not initialized");
    }
    if (desc.size_bytes == 0u) {
        return make_error(ErrorCode::InvalidFormat, "create_buffer size_bytes cannot be 0");
    }

    const bool is_uniform = (desc.usage & k_buffer_usage_uniform) != 0u;
    const bool is_accel_storage = (desc.usage & k_buffer_usage_accel_storage) != 0u;
    const uint64_t alloc_bytes = is_uniform ? align_up_u64(desc.size_bytes, 256ull) : align_up_u64(desc.size_bytes, 16ull);

    D3D12_HEAP_PROPERTIES hp{};
    hp.Type = desc.host_visible ? D3D12_HEAP_TYPE_UPLOAD : D3D12_HEAP_TYPE_DEFAULT;

    D3D12_RESOURCE_FLAGS rflags = D3D12_RESOURCE_FLAG_NONE;
    if (!desc.host_visible && ((desc.usage & k_buffer_usage_storage) != 0u || is_accel_storage)) {
        rflags |= D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    }

    D3D12_RESOURCE_STATES initial_state = D3D12_RESOURCE_STATE_COMMON;
    if (desc.host_visible) {
        initial_state = D3D12_RESOURCE_STATE_GENERIC_READ;
    } else if (is_accel_storage) {
        initial_state = D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE;
    }

    D3D12_RESOURCE_DESC rd{};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width = alloc_bytes;
    rd.Height = 1u;
    rd.DepthOrArraySize = 1u;
    rd.MipLevels = 1u;
    rd.SampleDesc.Count = 1u;
    rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    rd.Flags = rflags;

    ComPtr<ID3D12Resource> res;
    const HRESULT hr = m_impl->device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, initial_state, nullptr,
                                                               IID_PPV_ARGS(res.put()));
    if (FAILED(hr)) {
        return make_error(is_device_removed_hr(hr) ? ErrorCode::DeviceLost : ErrorCode::RhiError,
                          "CreateCommittedResource(buffer {} bytes) failed ({})", alloc_bytes, hr_hex(hr));
    }

    void* mapped = nullptr;
    if (desc.host_visible) {
        D3D12_RANGE read_range{ 0u, 0u };
        const HRESULT map_hr = res->Map(0u, &read_range, &mapped);
        if (FAILED(map_hr) || mapped == nullptr) {
            return make_error(ErrorCode::RhiError, "Buffer Map failed ({})", hr_hex(map_hr));
        }
    }

    D3D12_RESOURCE_STATES final_state = initial_state;
    if (!initial_data.empty()) {
        const size_t copy_bytes = std::min<size_t>(initial_data.size(), static_cast<size_t>(desc.size_bytes));
        if (desc.host_visible) {
            std::memcpy(mapped, initial_data.data(), copy_bytes);
        } else {
            auto record_copy = [&](ID3D12GraphicsCommandList4* cmd, uint64_t stg_off) {
                if (final_state != D3D12_RESOURCE_STATE_COPY_DEST) {
                    D3D12_RESOURCE_BARRIER b{};
                    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
                    b.Transition.pResource = res.get();
                    b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
                    b.Transition.StateBefore = final_state;
                    b.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_DEST;
                    cmd->ResourceBarrier(1u, &b);
                }
                cmd->CopyBufferRegion(res.get(), 0u, m_impl->staging_buf.get(), stg_off, copy_bytes);

                D3D12_RESOURCE_STATES post_state = D3D12_RESOURCE_STATE_GENERIC_READ;
                if ((desc.usage & k_buffer_usage_storage) != 0u &&
                    (desc.usage & (k_buffer_usage_vertex | k_buffer_usage_index | k_buffer_usage_uniform)) == 0u) {
                    post_state =
                        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
                }
                D3D12_RESOURCE_BARRIER b{};
                b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
                b.Transition.pResource = res.get();
                b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
                b.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
                b.Transition.StateAfter = post_state;
                cmd->ResourceBarrier(1u, &b);
                final_state = post_state;
            };

            if (m_impl->upload_batch_active) {
                auto off_res = m_impl->reserve_upload_batch_space(copy_bytes, 16ull);
                if (!off_res) return std::unexpected(off_res.error());
                const uint64_t stg_off = *off_res;
                std::memcpy(static_cast<std::byte*>(m_impl->staging_mapped) + stg_off, initial_data.data(), copy_bytes);
                record_copy(m_impl->upload_cmd_list.get(), stg_off);
                m_impl->upload_batch_offset = stg_off + copy_bytes;
                m_impl->upload_batch_ops += 1u;
            } else {
                if (!m_impl->ensure_staging_capacity(copy_bytes)) {
                    return make_error(ErrorCode::RhiError, "Failed to allocate staging buffer");
                }
                std::memcpy(m_impl->staging_mapped, initial_data.data(), copy_bytes);
                auto up_res = m_impl->submit_upload_immediate(
                    [&](ID3D12GraphicsCommandList4* cmd) { record_copy(cmd, 0u); });
                if (!up_res) return std::unexpected(up_res.error());
            }
        }
    }

    uint32_t idx = 0;
    for (; idx < m_impl->buffers.size(); ++idx) {
        if (!m_impl->buffers[idx].alive) break;
    }
    if (idx == m_impl->buffers.size()) m_impl->buffers.push_back(BufferSlot{});
    BufferSlot& slot = m_impl->buffers[idx];
    slot.generation += 1u;
    slot.alive = true;
    slot.host_visible = desc.host_visible;
    slot.is_accel_storage = is_accel_storage;
    slot.gpu_va = res->GetGPUVirtualAddress();
    slot.resource = std::move(res);
    slot.size_bytes = desc.size_bytes;
    slot.allocated_bytes = alloc_bytes;
    slot.usage = desc.usage;
    slot.mapped_ptr = mapped;
    slot.current_state = final_state;
    return BufferHandle{ idx, slot.generation };
}

void D3D12DeviceContext::destroy_buffer(BufferHandle handle) {
    if (!m_impl) return;
    BufferSlot* slot = m_impl->lookup_buffer(handle);
    if (!slot) return;
    if (slot->resource && slot->mapped_ptr) {
        slot->resource->Unmap(0u, nullptr);
    }
    slot->mapped_ptr = nullptr;
    slot->gpu_va = 0u;
    slot->resource.reset();
    slot->alive = false;
}

Result<TextureHandle> D3D12DeviceContext::create_texture(const TextureDesc& desc,
                                                         std::span<const TextureSubresourceUpload> uploads) {
    if (!m_impl || !m_impl->device) {
        return make_error(ErrorCode::RhiError, "D3D12DeviceContext not initialized");
    }

    const DXGI_FORMAT dxgi_fmt = to_dxgi_format(desc.format);
    if (dxgi_fmt == DXGI_FORMAT_UNKNOWN) {
        return make_error(ErrorCode::InvalidFormat, "Unsupported TextureFormat in create_texture");
    }
    if (desc.is_cubemap && (desc.array_layers != 6u || desc.width == 0u || desc.width != desc.height)) {
        return make_error(ErrorCode::InvalidFormat, "Cubemap requires 6 square array layers");
    }
    if (desc.is_3d && desc.is_cubemap) {
        return make_error(ErrorCode::InvalidFormat, "3D texture cannot also be a cubemap");
    }

    const uint32_t w = std::max(1u, desc.width);
    const uint32_t h = std::max(1u, desc.height);
    const uint32_t d = desc.is_3d ? std::max(1u, desc.depth) : 1u;
    const uint32_t mips = std::max(1u, desc.mip_levels);
    const uint32_t layers = desc.is_3d ? 1u : std::max(1u, desc.array_layers);
    const DXGI_FORMAT res_fmt = to_dxgi_resource_format(desc.format, desc.usage);

    D3D12_RESOURCE_FLAGS rflags = D3D12_RESOURCE_FLAG_NONE;
    if ((desc.usage & k_texture_usage_color_attachment) != 0u) rflags |= D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
    if ((desc.usage & k_texture_usage_depth_attachment) != 0u) rflags |= D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
    if ((desc.usage & k_texture_usage_storage) != 0u) rflags |= D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;

    D3D12_RESOURCE_DESC rd{};
    rd.Dimension = desc.is_3d ? D3D12_RESOURCE_DIMENSION_TEXTURE3D : D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    rd.Width = w;
    rd.Height = h;
    rd.DepthOrArraySize = static_cast<UINT16>(desc.is_3d ? d : layers);
    rd.MipLevels = static_cast<UINT16>(mips);
    rd.Format = res_fmt;
    rd.SampleDesc.Count = static_cast<UINT>(desc.samples);
    rd.SampleDesc.Quality = 0u;
    rd.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
    rd.Flags = rflags;

    D3D12_CLEAR_VALUE clear_val{};
    const D3D12_CLEAR_VALUE* p_clear = nullptr;
    if ((desc.usage & k_texture_usage_depth_attachment) != 0u) {
        clear_val.Format = DXGI_FORMAT_D32_FLOAT;
        clear_val.DepthStencil.Depth = 1.0f;
        clear_val.DepthStencil.Stencil = 0u;
        p_clear = &clear_val;
    } else if ((desc.usage & k_texture_usage_color_attachment) != 0u) {
        clear_val.Format = dxgi_fmt;
        clear_val.Color[0] = 0.0f;
        clear_val.Color[1] = 0.0f;
        clear_val.Color[2] = 0.0f;
        clear_val.Color[3] = 1.0f;
        p_clear = &clear_val;
    }

    D3D12_HEAP_PROPERTIES hp{};
    hp.Type = D3D12_HEAP_TYPE_DEFAULT;

    ComPtr<ID3D12Resource> res;
    const HRESULT hr = m_impl->device->CreateCommittedResource(
        &hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COMMON, p_clear, IID_PPV_ARGS(res.put()));
    if (FAILED(hr)) {
        return make_error(is_device_removed_hr(hr) ? ErrorCode::DeviceLost : ErrorCode::RhiError,
                          "CreateCommittedResource(texture {}x{} fmt={}) failed ({})", w, h,
                          static_cast<int>(desc.format), hr_hex(hr));
    }

    uint32_t rtv_idx = UINT32_MAX;
    uint32_t dsv_idx = UINT32_MAX;
    uint32_t read_only_dsv_idx = UINT32_MAX;
    if ((desc.usage & k_texture_usage_color_attachment) != 0u) {
        rtv_idx = m_impl->allocate_rtv_index();
        if (rtv_idx == UINT32_MAX) {
            return make_error(ErrorCode::RhiError, "RTV descriptor heap exhausted");
        }
        D3D12_RENDER_TARGET_VIEW_DESC rtv_desc{};
        rtv_desc.Format = dxgi_fmt;
        rtv_desc.ViewDimension = (desc.samples != SampleCount::Count1) ? D3D12_RTV_DIMENSION_TEXTURE2DMS
                                                                       : D3D12_RTV_DIMENSION_TEXTURE2D;
        m_impl->device->CreateRenderTargetView(res.get(), &rtv_desc, m_impl->rtv_cpu(rtv_idx));
    }
    if ((desc.usage & k_texture_usage_depth_attachment) != 0u) {
        dsv_idx = m_impl->allocate_dsv_index();
        read_only_dsv_idx = m_impl->allocate_dsv_index();
        if (dsv_idx == UINT32_MAX || read_only_dsv_idx == UINT32_MAX) {
            m_impl->free_rtv_index(rtv_idx);
            m_impl->free_dsv_index(dsv_idx);
            m_impl->free_dsv_index(read_only_dsv_idx);
            return make_error(ErrorCode::RhiError, "DSV descriptor heap exhausted");
        }
        D3D12_DEPTH_STENCIL_VIEW_DESC dsv_desc{};
        dsv_desc.Format = DXGI_FORMAT_D32_FLOAT;
        dsv_desc.ViewDimension = (desc.samples != SampleCount::Count1) ? D3D12_DSV_DIMENSION_TEXTURE2DMS
                                                                       : D3D12_DSV_DIMENSION_TEXTURE2D;
        m_impl->device->CreateDepthStencilView(res.get(), &dsv_desc, m_impl->dsv_cpu(dsv_idx));
        dsv_desc.Flags = D3D12_DSV_FLAG_READ_ONLY_DEPTH;
        m_impl->device->CreateDepthStencilView(res.get(), &dsv_desc, m_impl->dsv_cpu(read_only_dsv_idx));
    }

    uint32_t bindless_idx = k_invalid_bindless_index;
    if (desc.register_bindless && (desc.usage & k_texture_usage_sampled) != 0u && desc.samples == SampleCount::Count1 &&
        !desc.is_3d) {
        bindless_idx = desc.is_cubemap ? m_impl->allocate_cubemap_index() : m_impl->allocate_bindless_index();
        if (bindless_idx == k_invalid_bindless_index) {
            m_impl->free_rtv_index(rtv_idx);
            m_impl->free_dsv_index(dsv_idx);
            m_impl->free_dsv_index(read_only_dsv_idx);
            return make_error(ErrorCode::RhiError, "Bindless texture/cubemap descriptor array exhausted");
        }
    }

    auto cleanup_on_fail = [&]() {
        m_impl->free_rtv_index(rtv_idx);
        m_impl->free_dsv_index(dsv_idx);
        m_impl->free_dsv_index(read_only_dsv_idx);
        if (bindless_idx != k_invalid_bindless_index) {
            if (desc.is_cubemap) {
                m_impl->free_cubemap_indices.push_back(bindless_idx);
            } else {
                m_impl->free_bindless_indices.push_back(bindless_idx);
            }
        }
    };

    const uint32_t total_subresources = mips * layers;
    D3D12_RESOURCE_STATES initial_tracked_state = D3D12_RESOURCE_STATE_COMMON;

    if (!uploads.empty()) {
        const bool bc = is_bc_format(desc.format);
        const uint32_t bpb = format_bytes_per_block_or_pixel(desc.format);

        struct SubUploadPlan {
            uint32_t subresource = 0u;
            uint32_t footprint_w = 1u;
            uint32_t footprint_h = 1u;
            uint32_t src_row_bytes = 0u;
            uint32_t dst_row_pitch = 0u;
            uint32_t num_rows = 0u;
            uint64_t rel_offset = 0u;
            std::span<const std::byte> data;
        };

        std::vector<SubUploadPlan> plans;
        plans.reserve(uploads.size());
        uint64_t total_bytes = 0u;

        for (const auto& u : uploads) {
            if (u.data.empty()) continue;
            total_bytes = align_up_u64(total_bytes, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT);
            const uint32_t uw = std::max(1u, u.width);
            const uint32_t uh = std::max(1u, u.height);
            SubUploadPlan p{};
            p.subresource = calc_subresource(u.mip_level, u.array_layer, mips);
            if (bc) {
                const uint32_t bx = (uw + 3u) / 4u;
                const uint32_t by = (uh + 3u) / 4u;
                p.footprint_w = std::max(4u, bx * 4u);
                p.footprint_h = std::max(4u, by * 4u);
                p.src_row_bytes = bx * bpb;
                p.num_rows = by;
            } else {
                p.footprint_w = uw;
                p.footprint_h = uh;
                p.src_row_bytes = uw * bpb;
                p.num_rows = uh;
            }
            p.dst_row_pitch = static_cast<uint32_t>(align_up_u64(p.src_row_bytes, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT));
            p.rel_offset = total_bytes;
            p.data = u.data;
            total_bytes += static_cast<uint64_t>(p.dst_row_pitch) * static_cast<uint64_t>(p.num_rows);
            plans.push_back(p);
        }

        if (total_bytes > 0u) {
            auto copy_to_staging_and_record = [&](ID3D12GraphicsCommandList4* cmd, uint64_t base_off) {
                auto* dst_base = static_cast<std::byte*>(m_impl->staging_mapped) + base_off;

                D3D12_RESOURCE_BARRIER b{};
                b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
                b.Transition.pResource = res.get();
                b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
                b.Transition.StateBefore = D3D12_RESOURCE_STATE_COMMON;
                b.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_DEST;
                cmd->ResourceBarrier(1u, &b);

                for (const auto& p : plans) {
                    const std::byte* src_ptr = p.data.data();
                    std::byte* dst_ptr = dst_base + p.rel_offset;
                    for (uint32_t r = 0; r < p.num_rows; ++r) {
                        const size_t src_off = static_cast<size_t>(r) * p.src_row_bytes;
                        const size_t avail = (src_off < p.data.size()) ? std::min<size_t>(p.src_row_bytes, p.data.size() - src_off) : 0u;
                        if (avail > 0u) {
                            std::memcpy(dst_ptr + static_cast<size_t>(r) * p.dst_row_pitch, src_ptr + src_off, avail);
                        }
                    }

                    D3D12_TEXTURE_COPY_LOCATION src_loc{};
                    src_loc.pResource = m_impl->staging_buf.get();
                    src_loc.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
                    src_loc.PlacedFootprint.Offset = base_off + p.rel_offset;
                    src_loc.PlacedFootprint.Footprint.Format = res_fmt;
                    src_loc.PlacedFootprint.Footprint.Width = p.footprint_w;
                    src_loc.PlacedFootprint.Footprint.Height = p.footprint_h;
                    src_loc.PlacedFootprint.Footprint.Depth = 1u;
                    src_loc.PlacedFootprint.Footprint.RowPitch = p.dst_row_pitch;

                    D3D12_TEXTURE_COPY_LOCATION dst_loc{};
                    dst_loc.pResource = res.get();
                    dst_loc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
                    dst_loc.SubresourceIndex = p.subresource;

                    cmd->CopyTextureRegion(&dst_loc, 0u, 0u, 0u, &src_loc, nullptr);
                }

                b.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
                b.Transition.StateAfter =
                    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
                cmd->ResourceBarrier(1u, &b);
            };

            if (m_impl->upload_batch_active) {
                auto off_res = m_impl->reserve_upload_batch_space(total_bytes, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT);
                if (!off_res) {
                    cleanup_on_fail();
                    return std::unexpected(off_res.error());
                }
                const uint64_t base_off = *off_res;
                copy_to_staging_and_record(m_impl->upload_cmd_list.get(), base_off);
                m_impl->upload_batch_offset = base_off + total_bytes;
                m_impl->upload_batch_ops += 1u;
            } else {
                if (!m_impl->ensure_staging_capacity(total_bytes)) {
                    cleanup_on_fail();
                    return make_error(ErrorCode::RhiError, "Failed to allocate texture staging buffer");
                }
                auto up_res = m_impl->submit_upload_immediate(
                    [&](ID3D12GraphicsCommandList4* cmd) { copy_to_staging_and_record(cmd, 0u); });
                if (!up_res) {
                    cleanup_on_fail();
                    return std::unexpected(up_res.error());
                }
            }
            initial_tracked_state =
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        }
    }

    if (bindless_idx != k_invalid_bindless_index) {
        D3D12_SHADER_RESOURCE_VIEW_DESC srv{};
        srv.Format = to_dxgi_srv_format(desc.format);
        srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        if (desc.format == TextureFormat::Bc1RgbUnorm || desc.format == TextureFormat::Bc1RgbSrgb) {
            srv.Shader4ComponentMapping = D3D12_ENCODE_SHADER_4_COMPONENT_MAPPING(
                D3D12_SHADER_COMPONENT_MAPPING_FROM_MEMORY_COMPONENT_0,
                D3D12_SHADER_COMPONENT_MAPPING_FROM_MEMORY_COMPONENT_1,
                D3D12_SHADER_COMPONENT_MAPPING_FROM_MEMORY_COMPONENT_2, D3D12_SHADER_COMPONENT_MAPPING_FORCE_VALUE_1);
        }
        if (desc.is_cubemap) {
            srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURECUBE;
            srv.TextureCube.MipLevels = mips;
            m_impl->device->CreateShaderResourceView(
                res.get(), &srv, m_impl->cbv_srv_uav_cpu(k_desc_bindless_cube_base + bindless_idx));
        } else {
            srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
            srv.Texture2D.MipLevels = mips;
            m_impl->device->CreateShaderResourceView(
                res.get(), &srv, m_impl->cbv_srv_uav_cpu(k_desc_bindless_tex_base + bindless_idx));
        }
    }

    uint32_t idx = 0;
    for (; idx < m_impl->textures.size(); ++idx) {
        if (!m_impl->textures[idx].alive) break;
    }
    if (idx == m_impl->textures.size()) m_impl->textures.push_back(TextureSlot{});
    TextureSlot& slot = m_impl->textures[idx];
    slot.generation += 1u;
    slot.alive = true;
    slot.is_cubemap = desc.is_cubemap;
    slot.is_3d = desc.is_3d;
    slot.is_swapchain = false;
    slot.resource = std::move(res);
    slot.dxgi_format = dxgi_fmt;
    slot.resource_format = res_fmt;
    slot.rhi_format = desc.format;
    slot.usage = desc.usage;
    slot.samples = desc.samples;
    slot.width = w;
    slot.height = h;
    slot.depth = d;
    slot.mip_levels = mips;
    slot.array_layers = layers;
    slot.bindless_index = bindless_idx;
    slot.rtv_index = rtv_idx;
    slot.dsv_index = dsv_idx;
    slot.read_only_dsv_index = read_only_dsv_idx;
    slot.subresource_states.assign(total_subresources, initial_tracked_state);
    return TextureHandle{ idx, slot.generation };
}

void D3D12DeviceContext::destroy_texture(TextureHandle handle) {
    if (!m_impl) return;
    TextureSlot* slot = m_impl->lookup_texture(handle);
    if (!slot || slot->is_swapchain) return;

    if (slot->bindless_index != k_invalid_bindless_index) {
        if (slot->is_cubemap) {
            m_impl->free_cubemap_indices.push_back(slot->bindless_index);
        } else {
            m_impl->free_bindless_indices.push_back(slot->bindless_index);
        }
        slot->bindless_index = k_invalid_bindless_index;
    }
    m_impl->free_rtv_index(slot->rtv_index);
    m_impl->free_dsv_index(slot->dsv_index);
    m_impl->free_dsv_index(slot->read_only_dsv_index);
    slot->rtv_index = UINT32_MAX;
    slot->dsv_index = UINT32_MAX;
    slot->read_only_dsv_index = UINT32_MAX;
    slot->resource.reset();
    slot->subresource_states.clear();
    slot->alive = false;
}

VoidResult D3D12DeviceContext::readback_texture_bgra8(TextureHandle handle, ImageLayout /*current_layout*/,
                                                      std::vector<uint8_t>& out_bgra8, uint32_t& out_width,
                                                      uint32_t& out_height) {
    if (!m_impl || !m_impl->device) {
        return make_error(ErrorCode::RhiError, "D3D12DeviceContext not initialized");
    }
    TextureSlot* slot = m_impl->lookup_texture(handle);
    if (!slot || !slot->resource || slot->width == 0u || slot->height == 0u) {
        return make_error(ErrorCode::InvalidFormat, "readback_texture_bgra8 received invalid texture handle");
    }
    if (slot->samples != SampleCount::Count1) {
        return make_error(ErrorCode::InvalidFormat, "readback_texture_bgra8 requires a 1x texture");
    }

    bool needs_rgba_swizzle = false;
    switch (slot->rhi_format) {
    case TextureFormat::Bgra8Unorm:
    case TextureFormat::Bgra8Srgb:
        needs_rgba_swizzle = false;
        break;
    case TextureFormat::Rgba8Unorm:
    case TextureFormat::Rgba8Srgb:
        needs_rgba_swizzle = true;
        break;
    default:
        return make_error(ErrorCode::InvalidFormat, "readback_texture_bgra8 only supports BGRA8/RGBA8 formats");
    }

    const uint32_t row_bytes = slot->width * 4u;
    const uint32_t row_pitch = static_cast<uint32_t>(align_up_u64(row_bytes, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT));
    const uint64_t total_bytes = static_cast<uint64_t>(row_pitch) * static_cast<uint64_t>(slot->height);

    D3D12_HEAP_PROPERTIES hp{};
    hp.Type = D3D12_HEAP_TYPE_READBACK;
    D3D12_RESOURCE_DESC rd{};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width = total_bytes;
    rd.Height = 1u;
    rd.DepthOrArraySize = 1u;
    rd.MipLevels = 1u;
    rd.SampleDesc.Count = 1u;
    rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;

    ComPtr<ID3D12Resource> rb_buf;
    HRESULT hr = m_impl->device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COPY_DEST,
                                                         nullptr, IID_PPV_ARGS(rb_buf.put()));
    if (FAILED(hr)) {
        return make_error(ErrorCode::RhiError, "Failed to allocate readback buffer ({})", hr_hex(hr));
    }

    const D3D12_RESOURCE_STATES prev_state =
        slot->subresource_states.empty() ? D3D12_RESOURCE_STATE_COMMON : slot->subresource_states[0];

    auto copy_res = m_impl->submit_upload_immediate([&](ID3D12GraphicsCommandList4* cmd) {
        if (prev_state != D3D12_RESOURCE_STATE_COPY_SOURCE) {
            D3D12_RESOURCE_BARRIER b{};
            b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            b.Transition.pResource = slot->resource.get();
            b.Transition.Subresource = 0u;
            b.Transition.StateBefore = prev_state;
            b.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
            cmd->ResourceBarrier(1u, &b);
        }

        D3D12_TEXTURE_COPY_LOCATION src_loc{};
        src_loc.pResource = slot->resource.get();
        src_loc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        src_loc.SubresourceIndex = 0u;

        D3D12_TEXTURE_COPY_LOCATION dst_loc{};
        dst_loc.pResource = rb_buf.get();
        dst_loc.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        dst_loc.PlacedFootprint.Offset = 0u;
        dst_loc.PlacedFootprint.Footprint.Format = slot->resource_format;
        dst_loc.PlacedFootprint.Footprint.Width = slot->width;
        dst_loc.PlacedFootprint.Footprint.Height = slot->height;
        dst_loc.PlacedFootprint.Footprint.Depth = 1u;
        dst_loc.PlacedFootprint.Footprint.RowPitch = row_pitch;

        cmd->CopyTextureRegion(&dst_loc, 0u, 0u, 0u, &src_loc, nullptr);

        if (prev_state != D3D12_RESOURCE_STATE_COPY_SOURCE) {
            D3D12_RESOURCE_BARRIER b{};
            b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            b.Transition.pResource = slot->resource.get();
            b.Transition.Subresource = 0u;
            b.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE;
            b.Transition.StateAfter = prev_state;
            cmd->ResourceBarrier(1u, &b);
        }
    });
    if (!copy_res) return copy_res;

    void* mapped = nullptr;
    D3D12_RANGE read_range{ 0u, static_cast<SIZE_T>(total_bytes) };
    hr = rb_buf->Map(0u, &read_range, &mapped);
    if (FAILED(hr) || !mapped) {
        return make_error(ErrorCode::RhiError, "Map(readback) failed ({})", hr_hex(hr));
    }

    out_bgra8.resize(static_cast<size_t>(slot->width) * static_cast<size_t>(slot->height) * 4u);
    const auto* src_bytes = static_cast<const uint8_t*>(mapped);
    for (uint32_t y = 0; y < slot->height; ++y) {
        std::memcpy(out_bgra8.data() + static_cast<size_t>(y) * row_bytes,
                    src_bytes + static_cast<size_t>(y) * row_pitch, row_bytes);
    }
    D3D12_RANGE write_range{ 0u, 0u };
    rb_buf->Unmap(0u, &write_range);

    if (needs_rgba_swizzle) {
        for (size_t i = 0; i < out_bgra8.size(); i += 4u) {
            std::swap(out_bgra8[i + 0u], out_bgra8[i + 2u]);
        }
    }

    out_width = slot->width;
    out_height = slot->height;
    return {};
}

Result<AccelerationStructureHandle>
D3D12DeviceContext::create_acceleration_structure(AccelerationStructureType type, uint64_t size_bytes,
                                                  std::string_view /*debug_name*/) {
    if (!m_impl || !m_impl->device || (!m_impl->supports_ray_query && !m_impl->supports_ray_tracing)) {
        return make_error(ErrorCode::RhiError, "DXR acceleration structures not supported on this device");
    }
    if (size_bytes == 0u) {
        return make_error(ErrorCode::InvalidFormat, "Acceleration structure size_bytes cannot be 0");
    }

    const uint64_t aligned_size = align_up_u64(size_bytes, D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BYTE_ALIGNMENT);
    D3D12_HEAP_PROPERTIES hp{};
    hp.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC rd{};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width = aligned_size;
    rd.Height = 1u;
    rd.DepthOrArraySize = 1u;
    rd.MipLevels = 1u;
    rd.SampleDesc.Count = 1u;
    rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    rd.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;

    ComPtr<ID3D12Resource> res;
    const HRESULT hr = m_impl->device->CreateCommittedResource(
        &hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE, nullptr,
        IID_PPV_ARGS(res.put()));
    if (FAILED(hr)) {
        return make_error(ErrorCode::RhiError, "CreateCommittedResource(AS {} bytes) failed ({})", aligned_size,
                          hr_hex(hr));
    }

    uint32_t idx = 0;
    for (; idx < m_impl->accel_structs.size(); ++idx) {
        if (!m_impl->accel_structs[idx].alive) break;
    }
    if (idx == m_impl->accel_structs.size()) m_impl->accel_structs.push_back(AccelerationStructureSlot{});
    AccelerationStructureSlot& slot = m_impl->accel_structs[idx];
    slot.generation += 1u;
    slot.alive = true;
    slot.type = type;
    slot.gpu_va = res->GetGPUVirtualAddress();
    slot.resource = std::move(res);
    slot.size_bytes = aligned_size;
    return AccelerationStructureHandle{ idx, slot.generation };
}

void D3D12DeviceContext::destroy_acceleration_structure(AccelerationStructureHandle handle) {
    if (!m_impl) return;
    AccelerationStructureSlot* slot = m_impl->lookup_as(handle);
    if (!slot) return;
    slot->resource.reset();
    slot->gpu_va = 0u;
    slot->size_bytes = 0u;
    slot->alive = false;
}

AccelerationStructureBuildSizes
D3D12DeviceContext::get_acceleration_structure_build_sizes(const AccelerationStructureBuildDesc& desc,
                                                           std::span<const uint32_t> max_primitive_counts) const noexcept {
    if (!m_impl || !m_impl->device || (!m_impl->supports_ray_query && !m_impl->supports_ray_tracing) ||
        desc.geometries.empty() || desc.geometries.size() != max_primitive_counts.size()) {
        return {};
    }

    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS inputs{};
    inputs.Flags = to_d3d12_as_flags(desc.flags, desc.mode);
    inputs.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;

    std::vector<D3D12_RAYTRACING_GEOMETRY_DESC> geoms;
    if (desc.type == AccelerationStructureType::TopLevel) {
        inputs.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;
        inputs.NumDescs = max_primitive_counts[0];
        inputs.InstanceDescs = desc.geometries[0].instances.data;
    } else {
        inputs.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL;
        geoms.resize(desc.geometries.size());
        for (size_t i = 0; i < desc.geometries.size(); ++i) {
            const auto& g = desc.geometries[i];
            auto& dg = geoms[i];
            dg.Type = D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES;
            dg.Flags = (g.flags & k_as_geom_opaque) ? D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE
                                                    : D3D12_RAYTRACING_GEOMETRY_FLAG_NONE;
            dg.Triangles.VertexFormat = DXGI_FORMAT_R32G32B32_FLOAT;
            dg.Triangles.VertexCount = g.triangles.max_vertex + 1u;
            dg.Triangles.VertexBuffer.StartAddress = g.triangles.vertex_data;
            dg.Triangles.VertexBuffer.StrideInBytes = g.triangles.vertex_stride;
            dg.Triangles.IndexFormat =
                (g.triangles.index_type == IndexType::Uint16) ? DXGI_FORMAT_R16_UINT : DXGI_FORMAT_R32_UINT;
            dg.Triangles.IndexCount = max_primitive_counts[i] * 3u;
            dg.Triangles.IndexBuffer = g.triangles.index_data;
        }
        inputs.NumDescs = static_cast<UINT>(geoms.size());
        inputs.pGeometryDescs = geoms.data();
    }

    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO info{};
    m_impl->device->GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &info);
    return AccelerationStructureBuildSizes{
        info.ResultDataMaxSizeInBytes,
        info.UpdateScratchDataSizeInBytes,
        info.ScratchDataSizeInBytes,
    };
}

void* D3D12DeviceContext::get_buffer_mapped_ptr(BufferHandle handle) const noexcept {
    if (!m_impl) return nullptr;
    const BufferSlot* s = m_impl->lookup_buffer(handle);
    return s ? s->mapped_ptr : nullptr;
}

DeviceAddress D3D12DeviceContext::get_buffer_device_address(BufferHandle handle) const noexcept {
    if (!m_impl) return 0u;
    const BufferSlot* s = m_impl->lookup_buffer(handle);
    return s ? s->gpu_va : 0u;
}

DeviceAddress D3D12DeviceContext::get_as_device_address(AccelerationStructureHandle handle) const noexcept {
    if (!m_impl) return 0u;
    const AccelerationStructureSlot* s = m_impl->lookup_as(handle);
    return s ? s->gpu_va : 0u;
}

TextureInfo D3D12DeviceContext::get_texture_info(TextureHandle handle) const noexcept {
    if (!m_impl) return {};
    const TextureSlot* s = m_impl->lookup_texture(handle);
    if (!s) return {};
    return TextureInfo{ s->width, s->height, s->mip_levels, s->rhi_format, s->bindless_index };
}

uint32_t D3D12DeviceContext::get_bindless_index(TextureHandle handle) const noexcept {
    return get_texture_info(handle).bindless_index;
}

void D3D12DeviceContext::bind_global_storage_buffer(BufferHandle handle) {
    if (!m_impl || !m_impl->device) return;
    if (const BufferSlot* s = m_impl->lookup_buffer(handle)) {
        create_buffer_srv(m_impl->device.get(), *s, k_stride_prop_lights,
                          m_impl->cbv_srv_uav_cpu(k_desc_srv_base + k_srv_prop_lights));
    }
}

void D3D12DeviceContext::bind_global_uniform_buffer(BufferHandle handle) {
    if (!m_impl || !m_impl->device) return;
    if (const BufferSlot* s = m_impl->lookup_buffer(handle)) {
        D3D12_CONSTANT_BUFFER_VIEW_DESC cbv{};
        cbv.BufferLocation = s->gpu_va;
        cbv.SizeInBytes = static_cast<UINT>(align_up_u64(s->size_bytes, 256ull));
        m_impl->device->CreateConstantBufferView(&cbv, m_impl->cbv_srv_uav_cpu(k_desc_cbv_frame));
    }
}

void D3D12DeviceContext::bind_global_exposure_buffer(BufferHandle handle) {
    if (!m_impl || !m_impl->device) return;
    if (const BufferSlot* s = m_impl->lookup_buffer(handle)) {
        create_buffer_srv(m_impl->device.get(), *s, k_stride_exposure,
                          m_impl->cbv_srv_uav_cpu(k_desc_srv_base + k_srv_exposure));
        create_buffer_uav(m_impl->device.get(), *s, k_stride_exposure,
                          m_impl->cbv_srv_uav_cpu(k_desc_uav_base + k_uav_exposure));
    }
}

void D3D12DeviceContext::bind_global_water_materials_buffer(BufferHandle handle) {
    if (!m_impl || !m_impl->device) return;
    if (const BufferSlot* s = m_impl->lookup_buffer(handle)) {
        create_buffer_srv(m_impl->device.get(), *s, k_stride_water_mats,
                          m_impl->cbv_srv_uav_cpu(k_desc_srv_base + k_srv_water_mats));
    }
}

void D3D12DeviceContext::bind_global_depth_msaa(TextureHandle handle) {
    if (!m_impl || !m_impl->device) return;
    const TextureSlot* s = m_impl->lookup_texture(handle);
    if (!s || !s->resource) return;
    D3D12_SHADER_RESOURCE_VIEW_DESC srv{};
    srv.Format = DXGI_FORMAT_R32_FLOAT;
    srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    srv.ViewDimension = (s->samples != SampleCount::Count1) ? D3D12_SRV_DIMENSION_TEXTURE2DMS
                                                            : D3D12_SRV_DIMENSION_TEXTURE2D;
    if (srv.ViewDimension == D3D12_SRV_DIMENSION_TEXTURE2D) {
        srv.Texture2D.MipLevels = s->mip_levels;
    }
    m_impl->device->CreateShaderResourceView(s->resource.get(), &srv,
                                             m_impl->cbv_srv_uav_cpu(k_desc_srv_base + k_srv_depth_msaa));
}

VoidResult D3D12DeviceContext::set_texture_filter(TextureFilter filter) {
    if (!m_impl || !m_impl->device) {
        return make_error(ErrorCode::RhiError, "D3D12DeviceContext not initialized for set_texture_filter");
    }
    m_impl->init_samplers(filter);
    return {};
}

void D3D12DeviceContext::bind_global_lights_buffer(BufferHandle handle) {
    if (!m_impl || !m_impl->device) return;
    if (const BufferSlot* s = m_impl->lookup_buffer(handle)) {
        create_buffer_srv(m_impl->device.get(), *s, k_stride_lights,
                          m_impl->cbv_srv_uav_cpu(k_desc_srv_base + k_srv_lights));
    }
}

void D3D12DeviceContext::bind_global_cluster_buffers(BufferHandle aabbs, BufferHandle grid, BufferHandle indices) {
    if (!m_impl || !m_impl->device) return;
    if (const BufferSlot* s = m_impl->lookup_buffer(aabbs)) {
        create_buffer_srv(m_impl->device.get(), *s, k_stride_cluster_aabbs,
                          m_impl->cbv_srv_uav_cpu(k_desc_srv_base + k_srv_cluster_aabbs));
        create_buffer_uav(m_impl->device.get(), *s, k_stride_cluster_aabbs,
                          m_impl->cbv_srv_uav_cpu(k_desc_uav_base + k_uav_cluster_aabbs));
    }
    if (const BufferSlot* s = m_impl->lookup_buffer(grid)) {
        create_buffer_srv(m_impl->device.get(), *s, k_stride_cluster_grid,
                          m_impl->cbv_srv_uav_cpu(k_desc_srv_base + k_srv_cluster_grid));
        create_buffer_uav(m_impl->device.get(), *s, k_stride_cluster_grid,
                          m_impl->cbv_srv_uav_cpu(k_desc_uav_base + k_uav_cluster_grid));
    }
    if (const BufferSlot* s = m_impl->lookup_buffer(indices)) {
        create_buffer_srv(m_impl->device.get(), *s, k_stride_cluster_indices,
                          m_impl->cbv_srv_uav_cpu(k_desc_srv_base + k_srv_cluster_indices));
        create_buffer_uav(m_impl->device.get(), *s, k_stride_cluster_indices,
                          m_impl->cbv_srv_uav_cpu(k_desc_uav_base + k_uav_cluster_indices));
    }
}

void D3D12DeviceContext::bind_global_bone_matrices_buffer(BufferHandle handle) {
    if (!m_impl || !m_impl->device) return;
    if (const BufferSlot* s = m_impl->lookup_buffer(handle)) {
        create_buffer_srv(m_impl->device.get(), *s, k_stride_bone_matrices,
                          m_impl->cbv_srv_uav_cpu(k_desc_srv_base + k_srv_bone_matrices));
    }
}

void D3D12DeviceContext::bind_global_cubemap_probes_buffer(BufferHandle handle) {
    if (!m_impl || !m_impl->device) return;
    if (const BufferSlot* s = m_impl->lookup_buffer(handle)) {
        create_buffer_srv(m_impl->device.get(), *s, k_stride_cubemap_probes,
                          m_impl->cbv_srv_uav_cpu(k_desc_srv_base + k_srv_cubemap_probes));
    }
}

void D3D12DeviceContext::bind_global_draw_data_buffers(BufferHandle world_draws, BufferHandle prop_draws) {
    if (!m_impl || !m_impl->device) return;
    if (const BufferSlot* s = m_impl->lookup_buffer(world_draws)) {
        create_buffer_srv(m_impl->device.get(), *s, k_stride_world_draws,
                          m_impl->cbv_srv_uav_cpu(k_desc_srv_base + k_srv_world_draws));
    }
    if (const BufferSlot* s = m_impl->lookup_buffer(prop_draws)) {
        create_buffer_srv(m_impl->device.get(), *s, k_stride_prop_draws,
                          m_impl->cbv_srv_uav_cpu(k_desc_srv_base + k_srv_prop_draws));
    }
}

void D3D12DeviceContext::bind_global_shadow_resources(BufferHandle slots_buf, TextureHandle atlas_tex) {
    if (!m_impl || !m_impl->device) return;
    if (const BufferSlot* s = m_impl->lookup_buffer(slots_buf)) {
        create_buffer_srv(m_impl->device.get(), *s, k_stride_shadow_slots,
                          m_impl->cbv_srv_uav_cpu(k_desc_srv_base + k_srv_shadow_slots));
    }
    if (const TextureSlot* t = m_impl->lookup_texture(atlas_tex)) {
        if (t->resource) {
            D3D12_SHADER_RESOURCE_VIEW_DESC srv{};
            srv.Format = DXGI_FORMAT_R32_FLOAT;
            srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
            srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            srv.Texture2D.MipLevels = t->mip_levels;
            m_impl->device->CreateShaderResourceView(t->resource.get(), &srv,
                                                     m_impl->cbv_srv_uav_cpu(k_desc_srv_base + k_srv_shadow_atlas));
        }
    }
}

void D3D12DeviceContext::bind_global_froxel_textures(TextureHandle scatter_a, TextureHandle scatter_b,
                                                     TextureHandle integrated) {
    if (!m_impl || !m_impl->device) return;
    auto bind_3d = [&](TextureHandle h, uint32_t srv_off, uint32_t uav_off) {
        const TextureSlot* t = m_impl->lookup_texture(h);
        if (!t || !t->resource) return;
        D3D12_SHADER_RESOURCE_VIEW_DESC srv{};
        srv.Format = t->dxgi_format;
        srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE3D;
        srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        srv.Texture3D.MipLevels = t->mip_levels;
        m_impl->device->CreateShaderResourceView(t->resource.get(), &srv,
                                                 m_impl->cbv_srv_uav_cpu(k_desc_srv_base + srv_off));

        D3D12_UNORDERED_ACCESS_VIEW_DESC uav{};
        uav.Format = t->dxgi_format;
        uav.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE3D;
        uav.Texture3D.WSize = t->depth;
        m_impl->device->CreateUnorderedAccessView(t->resource.get(), nullptr, &uav,
                                                  m_impl->cbv_srv_uav_cpu(k_desc_uav_base + uav_off));
    };

    bind_3d(scatter_a, k_srv_froxel_scatter_0 + 0u, k_uav_froxel_scatter_0 + 0u);
    bind_3d(scatter_b, k_srv_froxel_scatter_0 + 1u, k_uav_froxel_scatter_0 + 1u);
    bind_3d(integrated, k_srv_froxel_integrated, k_uav_froxel_integrated);
}

void D3D12DeviceContext::bind_global_rw_texture_2d(uint32_t slot, TextureHandle handle) {
    if (!m_impl || !m_impl->device || slot >= k_rw_tex2d_slots) return;
    const TextureSlot* t = m_impl->lookup_texture(handle);
    if (!t || !t->resource) return;
    D3D12_UNORDERED_ACCESS_VIEW_DESC uav{};
    uav.Format = t->dxgi_format;
    uav.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
    m_impl->device->CreateUnorderedAccessView(t->resource.get(), nullptr, &uav,
                                              m_impl->cbv_srv_uav_cpu(k_desc_uav_base + k_uav_rw_tex2d_0 + slot));
}

void D3D12DeviceContext::bind_global_rw_texture_2d_float(uint32_t slot, TextureHandle handle) {
    if (!m_impl || !m_impl->device || slot >= k_rw_tex2d_float_slots) return;
    const TextureSlot* t = m_impl->lookup_texture(handle);
    if (!t || !t->resource) return;
    D3D12_UNORDERED_ACCESS_VIEW_DESC uav{};
    uav.Format = t->dxgi_format;
    uav.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
    m_impl->device->CreateUnorderedAccessView(
        t->resource.get(), nullptr, &uav, m_impl->cbv_srv_uav_cpu(k_desc_uav_base + k_uav_rw_tex2d_float_0 + slot));
}

void D3D12DeviceContext::bind_global_tlas(uint32_t slot, AccelerationStructureHandle handle) {
    if (!m_impl || !m_impl->device || (!m_impl->supports_ray_query && !m_impl->supports_ray_tracing) ||
        slot >= k_rt_tlas_slots) {
        return;
    }
    const AccelerationStructureSlot* as = m_impl->lookup_as(handle);
    if (!as || as->gpu_va == 0u) return;
    D3D12_SHADER_RESOURCE_VIEW_DESC srv{};
    srv.ViewDimension = D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE;
    srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    srv.RaytracingAccelerationStructure.Location = as->gpu_va;
    m_impl->device->CreateShaderResourceView(nullptr, &srv,
                                             m_impl->cbv_srv_uav_cpu(k_desc_srv_base + k_srv_tlas_0 + slot));
}

void D3D12DeviceContext::bind_global_rt_skin_buffers(BufferHandle src_skinned_vb,
                                                     std::span<const BufferHandle, k_rt_ring_slots> dst_pos_buffers) {
    if (!m_impl || !m_impl->device) return;
    if (const BufferSlot* s = m_impl->lookup_buffer(src_skinned_vb)) {
        create_buffer_srv(m_impl->device.get(), *s, 0u,
                          m_impl->cbv_srv_uav_cpu(k_desc_srv_base + k_srv_rt_skinned_src));
    }
    for (uint32_t i = 0; i < k_rt_ring_slots; ++i) {
        if (const BufferSlot* s = m_impl->lookup_buffer(dst_pos_buffers[i])) {
            create_buffer_srv(m_impl->device.get(), *s, 0u,
                              m_impl->cbv_srv_uav_cpu(k_desc_srv_base + k_srv_rt_skinned_pos_0 + i));
            create_buffer_uav(m_impl->device.get(), *s, 0u,
                              m_impl->cbv_srv_uav_cpu(k_desc_uav_base + k_uav_rt_skinned_dst_0 + i));
        }
    }
}

void D3D12DeviceContext::bind_global_rt_scene_buffers(
    BufferHandle instances_buf, BufferHandle geoms_buf,
    std::span<const BufferHandle, k_rt_geo_buffer_count> geo_buffers) {
    if (!m_impl || !m_impl->device) return;
    if (const BufferSlot* s = m_impl->lookup_buffer(instances_buf)) {
        create_buffer_srv(m_impl->device.get(), *s, k_stride_rt_instances,
                          m_impl->cbv_srv_uav_cpu(k_desc_srv_base + k_srv_rt_instances));
    }
    if (const BufferSlot* s = m_impl->lookup_buffer(geoms_buf)) {
        create_buffer_srv(m_impl->device.get(), *s, k_stride_rt_geometries,
                          m_impl->cbv_srv_uav_cpu(k_desc_srv_base + k_srv_rt_geometries));
    }
    for (uint32_t i = 0; i < k_rt_geo_buffer_count; ++i) {
        if (const BufferSlot* s = m_impl->lookup_buffer(geo_buffers[i])) {
            create_buffer_srv(m_impl->device.get(), *s, 0u,
                              m_impl->cbv_srv_uav_cpu(k_desc_srv_base + k_srv_rt_geo_buf_0 + i));
        }
    }
}

void D3D12DeviceContext::begin_upload_batch() {
    if (m_impl) m_impl->upload_batch_active = true;
}

VoidResult D3D12DeviceContext::end_upload_batch() {
    if (!m_impl) return {};
    m_impl->upload_batch_active = false;
    return m_impl->flush_upload_batch();
}

void D3D12DeviceContext::trim_upload_staging() {
    if (!m_impl) return;
    if (m_impl->upload_batch_active || m_impl->upload_batch_recording) {
        m_impl->upload_batch_active = false;
        (void)m_impl->flush_upload_batch();
    }
    m_impl->release_staging();
}

} // namespace slw::rhi::d3d12
