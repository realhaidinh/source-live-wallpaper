#include "d3d12_device_internal.hpp"

namespace slw::rhi::d3d12 {

namespace {

uint32_t calc_subresource(uint32_t mip, uint32_t array_slice, uint32_t mip_levels) noexcept {
    return mip + array_slice * mip_levels;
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

void D3D12CommandList::reset(D3D12DeviceContext::Impl* impl, ID3D12GraphicsCommandList4* cmd,
                             uint32_t frame_slot) noexcept {
    m_impl = impl;
    m_cmd = cmd;
    m_frame_slot = frame_slot;
    m_bound_graphics_pipeline = {};
    m_bound_vb_handles = {};
    m_bound_vb_offsets = {};
    m_bound_vb_mask = 0u;
    m_vb_dirty = false;
    m_base_instance_vb_bound = false;
    m_graphics_root_bound = false;
    m_compute_root_bound = false;
    m_rt_root_bound = false;
    m_pending_resolve_count = 0u;
}

void D3D12CommandList::transition_buffer_if_needed(BufferSlot& slot, D3D12_RESOURCE_STATES target_state) noexcept {
    if (!m_cmd || !slot.resource || slot.host_visible || slot.is_accel_storage) return;
    if (slot.current_state == target_state) return;
    D3D12_RESOURCE_BARRIER b{};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition.pResource = slot.resource.get();
    b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    b.Transition.StateBefore = slot.current_state;
    b.Transition.StateAfter = target_state;
    m_cmd->ResourceBarrier(1u, &b);
    slot.current_state = target_state;
}

void D3D12CommandList::transition_texture_subresource_if_needed(TextureSlot& slot, uint32_t subresource,
                                                                D3D12_RESOURCE_STATES target_state) noexcept {
    if (!m_cmd || !slot.resource || subresource >= slot.subresource_states.size()) return;
    const D3D12_RESOURCE_STATES before = slot.subresource_states[subresource];
    if (before == target_state) return;
    D3D12_RESOURCE_BARRIER b{};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition.pResource = slot.resource.get();
    b.Transition.Subresource = subresource;
    b.Transition.StateBefore = before;
    b.Transition.StateAfter = target_state;
    m_cmd->ResourceBarrier(1u, &b);
    slot.subresource_states[subresource] = target_state;
}

ID3D12Resource* D3D12CommandList::allocate_frame_upload(uint64_t size_bytes, uint64_t alignment, uint64_t& out_offset,
                                                        void*& out_ptr) noexcept {
    if (!m_impl || m_frame_slot >= k_frames_in_flight) return nullptr;
    FrameSync& f = m_impl->frames[m_frame_slot];
    const uint64_t aligned_off = align_up_u64(f.upload_ring_offset, alignment);
    if (aligned_off + size_bytes > f.upload_ring_size || !f.upload_ring_mapped) {
        return nullptr;
    }
    out_offset = aligned_off;
    out_ptr = static_cast<std::byte*>(f.upload_ring_mapped) + aligned_off;
    f.upload_ring_offset = aligned_off + size_bytes;
    return f.upload_ring.get();
}

void D3D12CommandList::pipeline_barrier(const BarrierBatch& batch) noexcept {
    if (!m_impl || !m_cmd) return;

    std::array<D3D12_RESOURCE_BARRIER, 32u> stack_barriers{};
    std::vector<D3D12_RESOURCE_BARRIER> heap_barriers;
    uint32_t count = 0u;
    auto push_barrier = [&](const D3D12_RESOURCE_BARRIER& b) {
        if (!heap_barriers.empty()) {
            heap_barriers.push_back(b);
            return;
        }
        if (count < stack_barriers.size()) {
            stack_barriers[count++] = b;
            return;
        }
        heap_barriers.assign(stack_barriers.begin(), stack_barriers.end());
        heap_barriers.push_back(b);
    };

    bool emitted_global_uav = false;
    for (const auto& mb : batch.memory_barriers) {
        if ((mb.src_access & (k_access_shader_storage_write | k_access_accel_struct_write)) != 0ull &&
            !emitted_global_uav) {
            D3D12_RESOURCE_BARRIER b{};
            b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
            b.UAV.pResource = nullptr;
            push_barrier(b);
            emitted_global_uav = true;
        }
    }

    for (const auto& bb : batch.buffer_barriers) {
        BufferSlot* slot = m_impl->lookup_buffer(bb.buffer);
        if (!slot || !slot->resource || slot->host_visible) continue;

        if (slot->is_accel_storage) {
            if (!emitted_global_uav) {
                D3D12_RESOURCE_BARRIER b{};
                b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
                b.UAV.pResource = slot->resource.get();
                push_barrier(b);
            }
            continue;
        }

        const D3D12_RESOURCE_STATES target = to_d3d12_buffer_state(bb.dst_access);
        if (slot->current_state == D3D12_RESOURCE_STATE_UNORDERED_ACCESS &&
            target == D3D12_RESOURCE_STATE_UNORDERED_ACCESS) {
            if (!emitted_global_uav) {
                D3D12_RESOURCE_BARRIER b{};
                b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
                b.UAV.pResource = slot->resource.get();
                push_barrier(b);
            }
        } else if (target != D3D12_RESOURCE_STATE_COMMON && slot->current_state != target) {
            D3D12_RESOURCE_BARRIER b{};
            b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            b.Transition.pResource = slot->resource.get();
            b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
            b.Transition.StateBefore = slot->current_state;
            b.Transition.StateAfter = target;
            push_barrier(b);
            slot->current_state = target;
        }
    }

    for (const auto& ib : batch.image_barriers) {
        TextureSlot* slot = m_impl->lookup_texture(ib.texture);
        if (!slot || !slot->resource || slot->subresource_states.empty()) continue;

        const D3D12_RESOURCE_STATES target = to_d3d12_image_state(ib.new_layout);
        const uint32_t mip_end = std::min(slot->mip_levels, ib.base_mip + ib.mip_count);
        const uint32_t layer_end = std::min(slot->array_layers, ib.base_layer + ib.layer_count);

        const bool covers_all =
            (ib.base_mip == 0u && mip_end == slot->mip_levels && ib.base_layer == 0u && layer_end == slot->array_layers);
        if (covers_all) {
            const D3D12_RESOURCE_STATES first_state = slot->subresource_states[0];
            bool all_same = true;
            for (const auto s : slot->subresource_states) {
                if (s != first_state) {
                    all_same = false;
                    break;
                }
            }
            if (all_same) {
                if (first_state == D3D12_RESOURCE_STATE_UNORDERED_ACCESS &&
                    target == D3D12_RESOURCE_STATE_UNORDERED_ACCESS) {
                    if (!emitted_global_uav) {
                        D3D12_RESOURCE_BARRIER b{};
                        b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
                        b.UAV.pResource = slot->resource.get();
                        push_barrier(b);
                    }
                } else if (first_state != target) {
                    D3D12_RESOURCE_BARRIER b{};
                    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
                    b.Transition.pResource = slot->resource.get();
                    b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
                    b.Transition.StateBefore = first_state;
                    b.Transition.StateAfter = target;
                    push_barrier(b);
                    std::fill(slot->subresource_states.begin(), slot->subresource_states.end(), target);
                }
                continue;
            }
        }

        for (uint32_t layer = ib.base_layer; layer < layer_end; ++layer) {
            for (uint32_t mip = ib.base_mip; mip < mip_end; ++mip) {
                const uint32_t sub = calc_subresource(mip, layer, slot->mip_levels);
                const D3D12_RESOURCE_STATES before = slot->subresource_states[sub];
                if (before == D3D12_RESOURCE_STATE_UNORDERED_ACCESS && target == D3D12_RESOURCE_STATE_UNORDERED_ACCESS) {
                    if (!emitted_global_uav) {
                        D3D12_RESOURCE_BARRIER b{};
                        b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
                        b.UAV.pResource = slot->resource.get();
                        push_barrier(b);
                    }
                } else if (before != target) {
                    D3D12_RESOURCE_BARRIER b{};
                    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
                    b.Transition.pResource = slot->resource.get();
                    b.Transition.Subresource = sub;
                    b.Transition.StateBefore = before;
                    b.Transition.StateAfter = target;
                    push_barrier(b);
                    slot->subresource_states[sub] = target;
                }
            }
        }
    }

    if (!heap_barriers.empty()) {
        m_cmd->ResourceBarrier(static_cast<UINT>(heap_barriers.size()), heap_barriers.data());
    } else if (count > 0u) {
        m_cmd->ResourceBarrier(count, stack_barriers.data());
    }
}

void D3D12CommandList::begin_rendering(const RenderingInfo& info) noexcept {
    if (!m_impl || !m_cmd) return;

    m_pending_resolve_count = 0u;
    std::array<D3D12_CPU_DESCRIPTOR_HANDLE, 8u> rtvs{};
    const uint32_t color_count = static_cast<uint32_t>(std::min<size_t>(info.color_attachments.size(), rtvs.size()));

    for (uint32_t i = 0; i < color_count; ++i) {
        const auto& att = info.color_attachments[i];
        TextureSlot* slot = m_impl->lookup_texture(att.texture);
        if (!slot || slot->rtv_index == UINT32_MAX) continue;
        transition_texture_subresource_if_needed(*slot, 0u, D3D12_RESOURCE_STATE_RENDER_TARGET);
        rtvs[i] = m_impl->rtv_cpu(slot->rtv_index);
        if (att.load_op == LoadOp::Clear) {
            m_cmd->ClearRenderTargetView(rtvs[i], att.clear_color.f32.data(), 0u, nullptr);
        }
        if (att.resolve_mode != ResolveMode::None && att.resolve_texture.is_valid() &&
            m_pending_resolve_count < m_pending_resolves.size()) {
            m_pending_resolves[m_pending_resolve_count++] =
                PendingResolve{ att.texture, att.resolve_texture, att.resolve_layout, slot->dxgi_format };
        }
    }

    D3D12_CPU_DESCRIPTOR_HANDLE dsv{};
    const D3D12_CPU_DESCRIPTOR_HANDLE* p_dsv = nullptr;
    if (info.depth_attachment != nullptr) {
        const auto& datt = *info.depth_attachment;
        if (TextureSlot* dslot = m_impl->lookup_texture(datt.texture); dslot && dslot->dsv_index != UINT32_MAX) {
            const bool read_only = datt.layout == ImageLayout::DepthReadOnly;
            transition_texture_subresource_if_needed(*dslot, 0u, to_d3d12_image_state(datt.layout));
            dsv = m_impl->dsv_cpu(read_only ? dslot->read_only_dsv_index : dslot->dsv_index);
            p_dsv = &dsv;
            if (datt.load_op == LoadOp::Clear) {
                m_cmd->ClearDepthStencilView(dsv, D3D12_CLEAR_FLAG_DEPTH, datt.clear_depth, 0u, 0u, nullptr);
            }
        }
    }

    m_cmd->OMSetRenderTargets(color_count, color_count ? rtvs.data() : nullptr, FALSE, p_dsv);
}

void D3D12CommandList::end_rendering() noexcept {
    if (!m_impl || !m_cmd) return;
    for (uint32_t i = 0; i < m_pending_resolve_count; ++i) {
        const PendingResolve& pr = m_pending_resolves[i];
        TextureSlot* src = m_impl->lookup_texture(pr.src);
        TextureSlot* dst = m_impl->lookup_texture(pr.dst);
        if (!src || !dst || !src->resource || !dst->resource) continue;

        transition_texture_subresource_if_needed(*src, 0u, D3D12_RESOURCE_STATE_RESOLVE_SOURCE);
        transition_texture_subresource_if_needed(*dst, 0u, D3D12_RESOURCE_STATE_RESOLVE_DEST);

        m_cmd->ResolveSubresource(dst->resource.get(), 0u, src->resource.get(), 0u, pr.format);

        transition_texture_subresource_if_needed(*src, 0u, D3D12_RESOURCE_STATE_RENDER_TARGET);
        transition_texture_subresource_if_needed(*dst, 0u, to_d3d12_image_state(pr.dst_layout));
    }
    m_pending_resolve_count = 0u;
}

void D3D12CommandList::set_viewport(const Viewport& viewport) noexcept {
    if (!m_cmd) return;
    D3D12_VIEWPORT vp{};
    vp.TopLeftX = viewport.x;
    if (viewport.height < 0.0f) {
        vp.TopLeftY = viewport.y + viewport.height;
        vp.Height = -viewport.height;
    } else {
        vp.TopLeftY = viewport.y;
        vp.Height = viewport.height;
    }
    vp.Width = viewport.width;
    vp.MinDepth = viewport.min_depth;
    vp.MaxDepth = viewport.max_depth;
    m_cmd->RSSetViewports(1u, &vp);
}

void D3D12CommandList::set_scissor(const Rect2D& scissor) noexcept {
    if (!m_cmd) return;
    D3D12_RECT sc{};
    sc.left = scissor.x;
    sc.top = scissor.y;
    sc.right = scissor.x + static_cast<LONG>(scissor.width);
    sc.bottom = scissor.y + static_cast<LONG>(scissor.height);
    m_cmd->RSSetScissorRects(1u, &sc);
}

void D3D12CommandList::set_negative_y_viewport_and_scissor(uint32_t width, uint32_t height) noexcept {
    if (!m_cmd) return;
    D3D12_VIEWPORT vp{};
    vp.TopLeftX = 0.0f;
    vp.TopLeftY = 0.0f;
    vp.Width = static_cast<float>(width);
    vp.Height = static_cast<float>(height);
    vp.MinDepth = 0.0f;
    vp.MaxDepth = 1.0f;
    m_cmd->RSSetViewports(1u, &vp);

    D3D12_RECT sc{};
    sc.left = 0;
    sc.top = 0;
    sc.right = static_cast<LONG>(width);
    sc.bottom = static_cast<LONG>(height);
    m_cmd->RSSetScissorRects(1u, &sc);
}

void D3D12CommandList::bind_pipeline(PipelineBindPoint bind_point, PipelineHandle pipeline) noexcept {
    if (!m_impl || !m_cmd) return;
    const PipelineSlot* slot = m_impl->lookup_pipeline(pipeline);
    if (!slot) return;

    if (bind_point == PipelineBindPoint::RayTracing) {
        if (slot->rt_state_object) {
            m_cmd->SetPipelineState1(slot->rt_state_object.get());
        }
        return;
    }

    if (slot->pso) {
        m_cmd->SetPipelineState(slot->pso.get());
    }
    if (bind_point == PipelineBindPoint::Graphics) {
        m_bound_graphics_pipeline = pipeline;
        m_cmd->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        if (!m_base_instance_vb_bound && m_impl->base_instance_vb) {
            m_cmd->IASetVertexBuffers(k_base_instance_vb_slot, 1u, &m_impl->base_instance_vbv);
            m_base_instance_vb_bound = true;
        }
        m_vb_dirty = true;
    }
}

void D3D12CommandList::bind_global_descriptors(PipelineBindPoint bind_point) noexcept {
    if (!m_impl || !m_cmd) return;
    if (bind_point == PipelineBindPoint::Graphics) {
        if (!m_graphics_root_bound) {
            m_cmd->SetGraphicsRootSignature(m_impl->shared_root_sig.get());
            m_graphics_root_bound = true;
        }
        m_cmd->SetGraphicsRootDescriptorTable(1u, m_impl->cbv_srv_uav_gpu(0u));
        m_cmd->SetGraphicsRootDescriptorTable(2u, m_impl->sampler_gpu(0u));
    } else if (bind_point == PipelineBindPoint::Compute) {
        if (!m_compute_root_bound || m_rt_root_bound) {
            m_cmd->SetComputeRootSignature(m_impl->shared_root_sig.get());
            m_compute_root_bound = true;
            m_rt_root_bound = false;
        }
        m_cmd->SetComputeRootDescriptorTable(1u, m_impl->cbv_srv_uav_gpu(0u));
        m_cmd->SetComputeRootDescriptorTable(2u, m_impl->sampler_gpu(0u));
    } else {
        if (!m_rt_root_bound) {
            m_cmd->SetComputeRootSignature(m_impl->rt_root_sig.get());
            m_rt_root_bound = true;
            m_compute_root_bound = false;
        }
        m_cmd->SetComputeRootDescriptorTable(1u, m_impl->cbv_srv_uav_gpu(0u));
        m_cmd->SetComputeRootDescriptorTable(2u, m_impl->sampler_gpu(0u));
    }
}

void D3D12CommandList::push_constants(PipelineBindPoint bind_point, uint32_t /*stages*/, uint32_t offset, uint32_t size,
                                      const void* data) noexcept {
    if (!m_impl || !m_cmd || !data || size == 0u) return;
    const UINT num_dwords = size / 4u;
    const UINT dest_dword = offset / 4u;
    if (bind_point == PipelineBindPoint::Graphics) {
        if (!m_graphics_root_bound) {
            bind_global_descriptors(PipelineBindPoint::Graphics);
        }
        m_cmd->SetGraphicsRoot32BitConstants(0u, num_dwords, data, dest_dword);
    } else if (bind_point == PipelineBindPoint::Compute) {
        if (!m_compute_root_bound) {
            bind_global_descriptors(PipelineBindPoint::Compute);
        }
        m_cmd->SetComputeRoot32BitConstants(0u, num_dwords, data, dest_dword);
    } else {
        if (!m_rt_root_bound) {
            bind_global_descriptors(PipelineBindPoint::RayTracing);
        }
        m_cmd->SetComputeRoot32BitConstants(0u, num_dwords, data, dest_dword);
    }
}

void D3D12CommandList::bind_vertex_buffer(uint32_t binding, BufferHandle buffer, uint64_t offset) noexcept {
    if (binding >= 15u) return;
    m_bound_vb_handles[binding] = buffer;
    m_bound_vb_offsets[binding] = offset;
    m_bound_vb_mask |= (1u << binding);
    m_vb_dirty = true;
}

void D3D12CommandList::flush_vertex_buffers() noexcept {
    if (!m_vb_dirty || !m_impl || !m_cmd) return;
    m_vb_dirty = false;
    const PipelineSlot* pipe = m_impl->lookup_pipeline(m_bound_graphics_pipeline);
    if (!pipe || pipe->vertex_binding_mask == 0u) return;

    const uint32_t active_mask = pipe->vertex_binding_mask & m_bound_vb_mask;
    for (uint32_t slot_idx = 0u; slot_idx < 15u; ++slot_idx) {
        if ((active_mask & (1u << slot_idx)) == 0u) continue;
        BufferSlot* bslot = m_impl->lookup_buffer(m_bound_vb_handles[slot_idx]);
        if (!bslot || !bslot->resource) continue;
        const uint64_t off = m_bound_vb_offsets[slot_idx];
        D3D12_VERTEX_BUFFER_VIEW vbv{};
        vbv.BufferLocation = bslot->gpu_va + off;
        vbv.SizeInBytes = static_cast<UINT>(bslot->size_bytes > off ? (bslot->size_bytes - off) : 0u);
        vbv.StrideInBytes = pipe->vertex_strides[slot_idx];
        m_cmd->IASetVertexBuffers(slot_idx, 1u, &vbv);
    }
}

void D3D12CommandList::bind_index_buffer(BufferHandle buffer, uint64_t offset, IndexType index_type) noexcept {
    if (!m_impl || !m_cmd) return;
    const BufferSlot* bslot = m_impl->lookup_buffer(buffer);
    if (!bslot || !bslot->resource) return;
    D3D12_INDEX_BUFFER_VIEW ibv{};
    ibv.BufferLocation = bslot->gpu_va + offset;
    ibv.SizeInBytes = static_cast<UINT>(bslot->size_bytes > offset ? (bslot->size_bytes - offset) : 0u);
    ibv.Format = (index_type == IndexType::Uint16) ? DXGI_FORMAT_R16_UINT : DXGI_FORMAT_R32_UINT;
    m_cmd->IASetIndexBuffer(&ibv);
}

void D3D12CommandList::draw(uint32_t vertex_count, uint32_t instance_count, uint32_t first_vertex,
                            uint32_t first_instance) noexcept {
    if (!m_cmd) return;
    flush_vertex_buffers();
    m_cmd->DrawInstanced(vertex_count, instance_count, first_vertex, first_instance);
}

void D3D12CommandList::draw_indexed(uint32_t index_count, uint32_t instance_count, uint32_t first_index,
                                    int32_t vertex_offset, uint32_t first_instance) noexcept {
    if (!m_cmd) return;
    flush_vertex_buffers();
    m_cmd->DrawIndexedInstanced(index_count, instance_count, first_index, vertex_offset, first_instance);
}

void D3D12CommandList::draw_indexed_indirect(BufferHandle buffer, uint64_t offset, uint32_t draw_count,
                                             uint32_t stride) noexcept {
    if (!m_impl || !m_cmd || draw_count == 0u) return;
    BufferSlot* bslot = m_impl->lookup_buffer(buffer);
    if (!bslot || !bslot->resource) return;
    ID3D12CommandSignature* sig = m_impl->get_or_create_draw_indirect_sig(stride);
    if (!sig) return;
    flush_vertex_buffers();
    transition_buffer_if_needed(*bslot, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT);
    m_cmd->ExecuteIndirect(sig, draw_count, bslot->resource.get(), offset, nullptr, 0u);
}

void D3D12CommandList::dispatch(uint32_t group_count_x, uint32_t group_count_y, uint32_t group_count_z) noexcept {
    if (!m_cmd) return;
    m_cmd->Dispatch(group_count_x, group_count_y, group_count_z);
}

void D3D12CommandList::update_buffer(BufferHandle dst_buffer, uint64_t dst_offset, uint64_t data_size,
                                     const void* data) noexcept {
    if (!m_impl || !m_cmd || !data || data_size == 0u) return;
    BufferSlot* dst = m_impl->lookup_buffer(dst_buffer);
    if (!dst || !dst->resource) return;

    if (dst->host_visible && dst->mapped_ptr != nullptr) {
        std::memcpy(static_cast<std::byte*>(dst->mapped_ptr) + dst_offset, data, static_cast<size_t>(data_size));
        return;
    }

    uint64_t ring_off = 0u;
    void* ring_ptr = nullptr;
    ID3D12Resource* ring = allocate_frame_upload(data_size, 16ull, ring_off, ring_ptr);
    if (!ring || !ring_ptr) return;

    std::memcpy(ring_ptr, data, static_cast<size_t>(data_size));
    transition_buffer_if_needed(*dst, D3D12_RESOURCE_STATE_COPY_DEST);
    m_cmd->CopyBufferRegion(dst->resource.get(), dst_offset, ring, ring_off, data_size);
}

void D3D12CommandList::fill_buffer(BufferHandle dst_buffer, uint64_t dst_offset, uint64_t size,
                                   uint32_t data) noexcept {
    if (!m_impl || !m_cmd) return;
    BufferSlot* dst = m_impl->lookup_buffer(dst_buffer);
    if (!dst || !dst->resource) return;

    const uint64_t byte_size = (size == UINT64_MAX) ? (dst->size_bytes - dst_offset) : size;
    if (byte_size == 0u) return;

    uint64_t ring_off = 0u;
    void* ring_ptr = nullptr;
    ID3D12Resource* ring = allocate_frame_upload(byte_size, 16ull, ring_off, ring_ptr);
    if (!ring || !ring_ptr) return;

    const uint64_t word_count = byte_size / 4ull;
    auto* words = static_cast<uint32_t*>(ring_ptr);
    for (uint64_t i = 0; i < word_count; ++i) {
        words[i] = data;
    }

    transition_buffer_if_needed(*dst, D3D12_RESOURCE_STATE_COPY_DEST);
    m_cmd->CopyBufferRegion(dst->resource.get(), dst_offset, ring, ring_off, word_count * 4ull);
}

void D3D12CommandList::copy_image(TextureHandle src, ImageLayout /*src_layout*/, TextureHandle dst,
                                  ImageLayout /*dst_layout*/, const ImageCopyRegion& region) noexcept {
    if (!m_impl || !m_cmd) return;
    TextureSlot* src_slot = m_impl->lookup_texture(src);
    TextureSlot* dst_slot = m_impl->lookup_texture(dst);
    if (!src_slot || !dst_slot || !src_slot->resource || !dst_slot->resource) return;

    for (uint32_t layer = 0u; layer < region.layer_count; ++layer) {
        const uint32_t src_sub = calc_subresource(region.src_mip, region.src_layer + layer, src_slot->mip_levels);
        const uint32_t dst_sub = calc_subresource(region.dst_mip, region.dst_layer + layer, dst_slot->mip_levels);

        transition_texture_subresource_if_needed(*src_slot, src_sub, D3D12_RESOURCE_STATE_COPY_SOURCE);
        transition_texture_subresource_if_needed(*dst_slot, dst_sub, D3D12_RESOURCE_STATE_COPY_DEST);

        D3D12_TEXTURE_COPY_LOCATION src_loc{};
        src_loc.pResource = src_slot->resource.get();
        src_loc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        src_loc.SubresourceIndex = src_sub;

        D3D12_TEXTURE_COPY_LOCATION dst_loc{};
        dst_loc.pResource = dst_slot->resource.get();
        dst_loc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        dst_loc.SubresourceIndex = dst_sub;

        D3D12_BOX box{};
        box.left = static_cast<UINT>(region.src_x);
        box.top = static_cast<UINT>(region.src_y);
        box.front = static_cast<UINT>(region.src_z);
        box.right = static_cast<UINT>(region.src_x) + region.width;
        box.bottom = static_cast<UINT>(region.src_y) + region.height;
        box.back = static_cast<UINT>(region.src_z) + region.depth;

        m_cmd->CopyTextureRegion(&dst_loc, static_cast<UINT>(region.dst_x), static_cast<UINT>(region.dst_y),
                                 static_cast<UINT>(region.dst_z), &src_loc, &box);
    }
}

void D3D12CommandList::reset_query_pool(QueryPoolHandle /*pool*/, uint32_t /*first_query*/,
                                        uint32_t /*query_count*/) noexcept {
    // D3D12 query heaps do not require explicit command-list reset.
}

void D3D12CommandList::write_timestamp(uint64_t /*stage*/, QueryPoolHandle pool, uint32_t query) noexcept {
    if (!m_impl || !m_cmd) return;
    const QueryPoolSlot* slot = m_impl->lookup_query_pool(pool);
    if (!slot || !slot->heap || !slot->readback_buf || query >= slot->count) return;
    m_cmd->EndQuery(slot->heap.get(), D3D12_QUERY_TYPE_TIMESTAMP, query);
    m_cmd->ResolveQueryData(slot->heap.get(), D3D12_QUERY_TYPE_TIMESTAMP, query, 1u, slot->readback_buf.get(),
                            static_cast<UINT64>(query) * sizeof(uint64_t));
}

void D3D12CommandList::begin_query(QueryPoolHandle pool, uint32_t query) noexcept {
    if (!m_impl || !m_cmd) return;
    const QueryPoolSlot* slot = m_impl->lookup_query_pool(pool);
    if (!slot || !slot->heap || query >= slot->count) return;
    m_cmd->BeginQuery(slot->heap.get(), D3D12_QUERY_TYPE_PIPELINE_STATISTICS, query);
}

void D3D12CommandList::end_query(QueryPoolHandle pool, uint32_t query) noexcept {
    if (!m_impl || !m_cmd) return;
    const QueryPoolSlot* slot = m_impl->lookup_query_pool(pool);
    if (!slot || !slot->heap || !slot->readback_buf || query >= slot->count) return;
    m_cmd->EndQuery(slot->heap.get(), D3D12_QUERY_TYPE_PIPELINE_STATISTICS, query);
    m_cmd->ResolveQueryData(slot->heap.get(), D3D12_QUERY_TYPE_PIPELINE_STATISTICS, query, 1u, slot->readback_buf.get(),
                            static_cast<UINT64>(query) * sizeof(D3D12_QUERY_DATA_PIPELINE_STATISTICS));
}

void D3D12CommandList::build_acceleration_structure(const AccelerationStructureBuildDesc& desc,
                                                    std::span<const AccelerationStructureBuildRange> ranges) noexcept {
    if (!m_impl || !m_cmd || desc.geometries.empty() || desc.geometries.size() != ranges.size()) return;
    const AccelerationStructureSlot* dst_as = m_impl->lookup_as(desc.dst);
    if (!dst_as || dst_as->gpu_va == 0u) return;

    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC build_desc{};
    build_desc.DestAccelerationStructureData = dst_as->gpu_va;
    build_desc.ScratchAccelerationStructureData = desc.scratch_address;
    if (desc.mode == AccelerationStructureBuildMode::Update && desc.src.is_valid()) {
        if (const AccelerationStructureSlot* src_as = m_impl->lookup_as(desc.src)) {
            build_desc.SourceAccelerationStructureData = src_as->gpu_va;
        }
    }

    build_desc.Inputs.Flags = to_d3d12_as_flags(desc.flags, desc.mode);
    build_desc.Inputs.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;

    std::vector<D3D12_RAYTRACING_GEOMETRY_DESC> geoms;
    if (desc.type == AccelerationStructureType::TopLevel) {
        build_desc.Inputs.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;
        build_desc.Inputs.NumDescs = ranges[0].primitive_count;
        build_desc.Inputs.InstanceDescs = desc.geometries[0].instances.data + ranges[0].primitive_offset;
    } else {
        build_desc.Inputs.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL;
        geoms.resize(desc.geometries.size());
        for (size_t i = 0; i < desc.geometries.size(); ++i) {
            const auto& g = desc.geometries[i];
            const auto& r = ranges[i];
            auto& dg = geoms[i];
            dg.Type = D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES;
            dg.Flags = (g.flags & k_as_geom_opaque) ? D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE
                                                    : D3D12_RAYTRACING_GEOMETRY_FLAG_NONE;
            dg.Triangles.VertexFormat = DXGI_FORMAT_R32G32B32_FLOAT;
            const uint32_t vcount = (g.triangles.max_vertex + 1u > r.first_vertex)
                                        ? (g.triangles.max_vertex + 1u - r.first_vertex)
                                        : 1u;
            dg.Triangles.VertexCount = vcount;
            dg.Triangles.VertexBuffer.StartAddress =
                g.triangles.vertex_data + static_cast<uint64_t>(r.first_vertex) * g.triangles.vertex_stride;
            dg.Triangles.VertexBuffer.StrideInBytes = g.triangles.vertex_stride;
            dg.Triangles.IndexFormat =
                (g.triangles.index_type == IndexType::Uint16) ? DXGI_FORMAT_R16_UINT : DXGI_FORMAT_R32_UINT;
            dg.Triangles.IndexCount = r.primitive_count * 3u;
            dg.Triangles.IndexBuffer = g.triangles.index_data + r.primitive_offset;
        }
        build_desc.Inputs.NumDescs = static_cast<UINT>(geoms.size());
        build_desc.Inputs.pGeometryDescs = geoms.data();
    }

    m_cmd->BuildRaytracingAccelerationStructure(&build_desc, 0u, nullptr);
}

void D3D12CommandList::trace_rays(const StridedDeviceAddressRegion& raygen, const StridedDeviceAddressRegion& miss,
                                  const StridedDeviceAddressRegion& hit, const StridedDeviceAddressRegion& callable,
                                  uint32_t width, uint32_t height, uint32_t depth) noexcept {
    if (!m_cmd) return;
    D3D12_DISPATCH_RAYS_DESC d{};
    d.RayGenerationShaderRecord.StartAddress = raygen.device_address;
    d.RayGenerationShaderRecord.SizeInBytes = raygen.size;
    d.MissShaderTable.StartAddress = miss.device_address;
    d.MissShaderTable.SizeInBytes = miss.size;
    d.MissShaderTable.StrideInBytes = miss.stride;
    d.HitGroupTable.StartAddress = hit.device_address;
    d.HitGroupTable.SizeInBytes = hit.size;
    d.HitGroupTable.StrideInBytes = hit.stride;
    d.CallableShaderTable.StartAddress = callable.device_address;
    d.CallableShaderTable.SizeInBytes = callable.size;
    d.CallableShaderTable.StrideInBytes = callable.stride;
    d.Width = width;
    d.Height = height;
    d.Depth = depth;
    m_cmd->DispatchRays(&d);
}

} // namespace slw::rhi::d3d12
