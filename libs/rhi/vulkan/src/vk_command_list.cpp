#include "vk_device_internal.hpp"

#include <array>
#include <vector>

namespace slw::rhi::vk {

namespace {

VkBuffer lookup_buffer(const VkDeviceContext::Impl* impl, BufferHandle handle) noexcept {
    if (!impl || !handle.is_valid() || handle.index >= impl->buffers.size()) return VK_NULL_HANDLE;
    const auto& s = impl->buffers[handle.index];
    return (s.alive && s.generation == handle.generation) ? s.buffer : VK_NULL_HANDLE;
}

const TextureSlot* lookup_texture(const VkDeviceContext::Impl* impl, TextureHandle handle) noexcept {
    if (!impl || !handle.is_valid() || handle.index >= impl->textures.size()) return nullptr;
    const auto& s = impl->textures[handle.index];
    return (s.alive && s.generation == handle.generation) ? &s : nullptr;
}

VkPipeline lookup_pipeline(const VkDeviceContext::Impl* impl, PipelineHandle handle) noexcept {
    if (!impl || !handle.is_valid() || handle.index >= impl->pipelines.size()) return VK_NULL_HANDLE;
    const auto& s = impl->pipelines[handle.index];
    return (s.alive && s.generation == handle.generation) ? s.pipeline : VK_NULL_HANDLE;
}

VkAccelerationStructureKHR lookup_as(const VkDeviceContext::Impl* impl, AccelerationStructureHandle handle) noexcept {
    if (!impl || !handle.is_valid() || handle.index >= impl->accel_structs.size()) return VK_NULL_HANDLE;
    const auto& s = impl->accel_structs[handle.index];
    return (s.alive && s.generation == handle.generation) ? s.accel : VK_NULL_HANDLE;
}

VkQueryPool lookup_query_pool(const VkDeviceContext::Impl* impl, QueryPoolHandle handle) noexcept {
    if (!impl || !handle.is_valid() || handle.index >= impl->query_pools.size()) return VK_NULL_HANDLE;
    const auto& s = impl->query_pools[handle.index];
    return (s.alive && s.generation == handle.generation) ? s.pool : VK_NULL_HANDLE;
}

VkPipelineLayout layout_for_bind_point(const VkDeviceContext::Impl* impl, PipelineBindPoint bp) noexcept {
    if (!impl) return VK_NULL_HANDLE;
    if (bp == PipelineBindPoint::RayTracing) return impl->rt_pipeline_layout;
    return impl->shared_pipeline_layout;
}

} // namespace

void VkCommandList::pipeline_barrier(const BarrierBatch& batch) noexcept {
    if (!m_impl || m_cmd == VK_NULL_HANDLE) return;

    constexpr size_t k_stack_cap = 16u;
    std::array<VkMemoryBarrier2, k_stack_cap> mem_stack{};
    std::array<VkBufferMemoryBarrier2, k_stack_cap> buf_stack{};
    std::array<VkImageMemoryBarrier2, k_stack_cap> img_stack{};

    std::vector<VkMemoryBarrier2> mem_heap;
    std::vector<VkBufferMemoryBarrier2> buf_heap;
    std::vector<VkImageMemoryBarrier2> img_heap;

    VkMemoryBarrier2* mem_ptr = mem_stack.data();
    if (batch.memory_barriers.size() > k_stack_cap) {
        mem_heap.resize(batch.memory_barriers.size());
        mem_ptr = mem_heap.data();
    }
    uint32_t mem_count = 0u;
    for (const auto& mb : batch.memory_barriers) {
        VkMemoryBarrier2 b{ VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
        b.srcStageMask = to_vk_stage_flags2(mb.src_stage);
        b.srcAccessMask = to_vk_access_flags2(mb.src_access);
        b.dstStageMask = to_vk_stage_flags2(mb.dst_stage);
        b.dstAccessMask = to_vk_access_flags2(mb.dst_access);
        mem_ptr[mem_count++] = b;
    }

    VkBufferMemoryBarrier2* buf_ptr = buf_stack.data();
    if (batch.buffer_barriers.size() > k_stack_cap) {
        buf_heap.resize(batch.buffer_barriers.size());
        buf_ptr = buf_heap.data();
    }
    uint32_t buf_count = 0u;
    for (const auto& bb : batch.buffer_barriers) {
        const VkBuffer vk_buf = lookup_buffer(m_impl, bb.buffer);
        if (vk_buf == VK_NULL_HANDLE) continue;
        VkBufferMemoryBarrier2 b{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2 };
        b.srcStageMask = to_vk_stage_flags2(bb.src_stage);
        b.srcAccessMask = to_vk_access_flags2(bb.src_access);
        b.dstStageMask = to_vk_stage_flags2(bb.dst_stage);
        b.dstAccessMask = to_vk_access_flags2(bb.dst_access);
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.buffer = vk_buf;
        b.offset = bb.offset;
        b.size = (bb.size == UINT64_MAX) ? VK_WHOLE_SIZE : bb.size;
        buf_ptr[buf_count++] = b;
    }

    VkImageMemoryBarrier2* img_ptr = img_stack.data();
    if (batch.image_barriers.size() > k_stack_cap) {
        img_heap.resize(batch.image_barriers.size());
        img_ptr = img_heap.data();
    }
    uint32_t img_count = 0u;
    for (const auto& ib : batch.image_barriers) {
        const TextureSlot* tex = lookup_texture(m_impl, ib.texture);
        if (!tex || tex->image == VK_NULL_HANDLE) continue;
        VkImageMemoryBarrier2 b{ VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2 };
        b.srcStageMask = to_vk_stage_flags2(ib.src_stage);
        b.srcAccessMask = to_vk_access_flags2(ib.src_access);
        b.dstStageMask = to_vk_stage_flags2(ib.dst_stage);
        b.dstAccessMask = to_vk_access_flags2(ib.dst_access);
        b.oldLayout = to_vk_image_layout(ib.old_layout);
        b.newLayout = to_vk_image_layout(ib.new_layout);
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = tex->image;
        b.subresourceRange = { to_vk_image_aspect(ib.aspect), ib.base_mip, ib.mip_count, ib.base_layer,
                               ib.layer_count };
        img_ptr[img_count++] = b;
    }

    if (mem_count == 0u && buf_count == 0u && img_count == 0u) return;

    VkDependencyInfo dep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
    dep.memoryBarrierCount = mem_count;
    dep.pMemoryBarriers = mem_count ? mem_ptr : nullptr;
    dep.bufferMemoryBarrierCount = buf_count;
    dep.pBufferMemoryBarriers = buf_count ? buf_ptr : nullptr;
    dep.imageMemoryBarrierCount = img_count;
    dep.pImageMemoryBarriers = img_count ? img_ptr : nullptr;
    vkCmdPipelineBarrier2(m_cmd, &dep);
}

void VkCommandList::begin_rendering(const RenderingInfo& info) noexcept {
    if (!m_impl || m_cmd == VK_NULL_HANDLE) return;

    std::array<VkRenderingAttachmentInfo, 8u> color_atts{};
    const uint32_t color_count = static_cast<uint32_t>(std::min<size_t>(info.color_attachments.size(), color_atts.size()));
    for (uint32_t i = 0; i < color_count; ++i) {
        const auto& src = info.color_attachments[i];
        VkRenderingAttachmentInfo& dst = color_atts[i];
        dst = VkRenderingAttachmentInfo{ VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
        if (const TextureSlot* tex = lookup_texture(m_impl, src.texture)) {
            dst.imageView = tex->view;
        }
        dst.imageLayout = to_vk_image_layout(src.layout);
        dst.loadOp = to_vk_load_op(src.load_op);
        dst.storeOp = to_vk_store_op(src.store_op);
        dst.clearValue.color.float32[0] = src.clear_color.f32[0];
        dst.clearValue.color.float32[1] = src.clear_color.f32[1];
        dst.clearValue.color.float32[2] = src.clear_color.f32[2];
        dst.clearValue.color.float32[3] = src.clear_color.f32[3];
        if (src.resolve_mode != ResolveMode::None && src.resolve_texture.is_valid()) {
            if (const TextureSlot* rtex = lookup_texture(m_impl, src.resolve_texture)) {
                dst.resolveMode = to_vk_resolve_mode(src.resolve_mode);
                dst.resolveImageView = rtex->view;
                dst.resolveImageLayout = to_vk_image_layout(src.resolve_layout);
            }
        }
    }

    VkRenderingAttachmentInfo depth_att{ VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
    const VkRenderingAttachmentInfo* depth_ptr = nullptr;
    if (info.depth_attachment != nullptr) {
        const auto& src = *info.depth_attachment;
        if (const TextureSlot* tex = lookup_texture(m_impl, src.texture)) {
            depth_att.imageView = tex->view;
        }
        depth_att.imageLayout = to_vk_image_layout(src.layout);
        depth_att.loadOp = to_vk_load_op(src.load_op);
        depth_att.storeOp = to_vk_store_op(src.store_op);
        depth_att.clearValue.depthStencil = { src.clear_depth, 0u };
        depth_ptr = &depth_att;
    }

    VkRenderingInfo ri{ VK_STRUCTURE_TYPE_RENDERING_INFO };
    ri.renderArea.offset = { info.render_area.x, info.render_area.y };
    ri.renderArea.extent = { info.render_area.width, info.render_area.height };
    ri.layerCount = 1u;
    ri.colorAttachmentCount = color_count;
    ri.pColorAttachments = color_count ? color_atts.data() : nullptr;
    ri.pDepthAttachment = depth_ptr;
    vkCmdBeginRendering(m_cmd, &ri);
}

void VkCommandList::end_rendering() noexcept {
    if (m_cmd != VK_NULL_HANDLE) {
        vkCmdEndRendering(m_cmd);
    }
}

void VkCommandList::set_viewport(const Viewport& viewport) noexcept {
    if (m_cmd == VK_NULL_HANDLE) return;
    VkViewport vp{};
    vp.x = viewport.x;
    vp.y = viewport.y;
    vp.width = viewport.width;
    vp.height = viewport.height;
    vp.minDepth = viewport.min_depth;
    vp.maxDepth = viewport.max_depth;
    vkCmdSetViewport(m_cmd, 0u, 1u, &vp);
}

void VkCommandList::set_scissor(const Rect2D& scissor) noexcept {
    if (m_cmd == VK_NULL_HANDLE) return;
    VkRect2D sc{};
    sc.offset = { scissor.x, scissor.y };
    sc.extent = { scissor.width, scissor.height };
    vkCmdSetScissor(m_cmd, 0u, 1u, &sc);
}

void VkCommandList::set_negative_y_viewport_and_scissor(uint32_t width, uint32_t height) noexcept {
    if (m_cmd == VK_NULL_HANDLE) return;
    VkDeviceContext::cmd_set_negative_y_viewport_and_scissor(m_cmd, width, height);
}

void VkCommandList::bind_pipeline(PipelineBindPoint bind_point, PipelineHandle pipeline) noexcept {
    if (!m_impl || m_cmd == VK_NULL_HANDLE) return;
    const VkPipeline vk_pipe = lookup_pipeline(m_impl, pipeline);
    if (vk_pipe == VK_NULL_HANDLE) return;
    vkCmdBindPipeline(m_cmd, to_vk_bind_point(bind_point), vk_pipe);
}

void VkCommandList::bind_global_descriptors(PipelineBindPoint bind_point) noexcept {
    if (!m_impl || m_cmd == VK_NULL_HANDLE) return;
    const VkPipelineLayout layout = layout_for_bind_point(m_impl, bind_point);
    if (layout == VK_NULL_HANDLE || m_impl->bindless_set == VK_NULL_HANDLE) return;
    vkCmdBindDescriptorSets(m_cmd, to_vk_bind_point(bind_point), layout, 0u, 1u, &m_impl->bindless_set, 0u, nullptr);
}

void VkCommandList::push_constants(PipelineBindPoint bind_point, uint32_t stages, uint32_t offset, uint32_t size,
                                   const void* data) noexcept {
    if (!m_impl || m_cmd == VK_NULL_HANDLE || !data || size == 0u) return;
    const VkPipelineLayout layout = layout_for_bind_point(m_impl, bind_point);
    if (layout == VK_NULL_HANDLE) return;
    vkCmdPushConstants(m_cmd, layout, to_vk_shader_stages(stages), offset, size, data);
}

void VkCommandList::bind_vertex_buffer(uint32_t binding, BufferHandle buffer, uint64_t offset) noexcept {
    if (!m_impl || m_cmd == VK_NULL_HANDLE) return;
    const VkBuffer vk_buf = lookup_buffer(m_impl, buffer);
    if (vk_buf == VK_NULL_HANDLE) return;
    const VkDeviceSize vk_off = offset;
    vkCmdBindVertexBuffers(m_cmd, binding, 1u, &vk_buf, &vk_off);
}

void VkCommandList::bind_index_buffer(BufferHandle buffer, uint64_t offset, IndexType index_type) noexcept {
    if (!m_impl || m_cmd == VK_NULL_HANDLE) return;
    const VkBuffer vk_buf = lookup_buffer(m_impl, buffer);
    if (vk_buf == VK_NULL_HANDLE) return;
    vkCmdBindIndexBuffer(m_cmd, vk_buf, offset, to_vk_index_type(index_type));
}

void VkCommandList::draw(uint32_t vertex_count, uint32_t instance_count, uint32_t first_vertex,
                         uint32_t first_instance) noexcept {
    if (m_cmd == VK_NULL_HANDLE) return;
    vkCmdDraw(m_cmd, vertex_count, instance_count, first_vertex, first_instance);
}

void VkCommandList::draw_indexed(uint32_t index_count, uint32_t instance_count, uint32_t first_index,
                                 int32_t vertex_offset, uint32_t first_instance) noexcept {
    if (m_cmd == VK_NULL_HANDLE) return;
    vkCmdDrawIndexed(m_cmd, index_count, instance_count, first_index, vertex_offset, first_instance);
}

void VkCommandList::draw_indexed_indirect(BufferHandle buffer, uint64_t offset, uint32_t draw_count,
                                          uint32_t stride) noexcept {
    if (!m_impl || m_cmd == VK_NULL_HANDLE || draw_count == 0u) return;
    const VkBuffer vk_buf = lookup_buffer(m_impl, buffer);
    if (vk_buf == VK_NULL_HANDLE) return;
    vkCmdDrawIndexedIndirect(m_cmd, vk_buf, offset, draw_count, stride);
}

void VkCommandList::dispatch(uint32_t group_count_x, uint32_t group_count_y, uint32_t group_count_z) noexcept {
    if (m_cmd == VK_NULL_HANDLE) return;
    vkCmdDispatch(m_cmd, group_count_x, group_count_y, group_count_z);
}

void VkCommandList::update_buffer(BufferHandle dst_buffer, uint64_t dst_offset, uint64_t data_size,
                                  const void* data) noexcept {
    if (!m_impl || m_cmd == VK_NULL_HANDLE || !data || data_size == 0u) return;
    const VkBuffer vk_buf = lookup_buffer(m_impl, dst_buffer);
    if (vk_buf == VK_NULL_HANDLE) return;
    vkCmdUpdateBuffer(m_cmd, vk_buf, dst_offset, data_size, data);
}

void VkCommandList::fill_buffer(BufferHandle dst_buffer, uint64_t dst_offset, uint64_t size, uint32_t data) noexcept {
    if (!m_impl || m_cmd == VK_NULL_HANDLE) return;
    const VkBuffer vk_buf = lookup_buffer(m_impl, dst_buffer);
    if (vk_buf == VK_NULL_HANDLE) return;
    vkCmdFillBuffer(m_cmd, vk_buf, dst_offset, (size == UINT64_MAX) ? VK_WHOLE_SIZE : size, data);
}

void VkCommandList::copy_image(TextureHandle src, ImageLayout src_layout, TextureHandle dst, ImageLayout dst_layout,
                               const ImageCopyRegion& region) noexcept {
    if (!m_impl || m_cmd == VK_NULL_HANDLE) return;
    const TextureSlot* src_tex = lookup_texture(m_impl, src);
    const TextureSlot* dst_tex = lookup_texture(m_impl, dst);
    if (!src_tex || !dst_tex || src_tex->image == VK_NULL_HANDLE || dst_tex->image == VK_NULL_HANDLE) return;

    VkImageCopy copy{};
    copy.srcSubresource = { to_vk_image_aspect(region.aspect), region.src_mip, region.src_layer, region.layer_count };
    copy.srcOffset = { region.src_x, region.src_y, region.src_z };
    copy.dstSubresource = { to_vk_image_aspect(region.aspect), region.dst_mip, region.dst_layer, region.layer_count };
    copy.dstOffset = { region.dst_x, region.dst_y, region.dst_z };
    copy.extent = { region.width, region.height, region.depth };
    vkCmdCopyImage(m_cmd, src_tex->image, to_vk_image_layout(src_layout), dst_tex->image,
                   to_vk_image_layout(dst_layout), 1u, &copy);
}

void VkCommandList::reset_query_pool(QueryPoolHandle pool, uint32_t first_query, uint32_t query_count) noexcept {
    if (!m_impl || m_cmd == VK_NULL_HANDLE) return;
    const VkQueryPool vk_pool = lookup_query_pool(m_impl, pool);
    if (vk_pool == VK_NULL_HANDLE) return;
    vkCmdResetQueryPool(m_cmd, vk_pool, first_query, query_count);
}

void VkCommandList::write_timestamp(uint64_t stage, QueryPoolHandle pool, uint32_t query) noexcept {
    if (!m_impl || m_cmd == VK_NULL_HANDLE) return;
    const VkQueryPool vk_pool = lookup_query_pool(m_impl, pool);
    if (vk_pool == VK_NULL_HANDLE) return;
    vkCmdWriteTimestamp2(m_cmd, to_vk_stage_flags2(stage), vk_pool, query);
}

void VkCommandList::begin_query(QueryPoolHandle pool, uint32_t query) noexcept {
    if (!m_impl || m_cmd == VK_NULL_HANDLE) return;
    const VkQueryPool vk_pool = lookup_query_pool(m_impl, pool);
    if (vk_pool == VK_NULL_HANDLE) return;
    vkCmdBeginQuery(m_cmd, vk_pool, query, 0u);
}

void VkCommandList::end_query(QueryPoolHandle pool, uint32_t query) noexcept {
    if (!m_impl || m_cmd == VK_NULL_HANDLE) return;
    const VkQueryPool vk_pool = lookup_query_pool(m_impl, pool);
    if (vk_pool == VK_NULL_HANDLE) return;
    vkCmdEndQuery(m_cmd, vk_pool, query);
}

void VkCommandList::build_acceleration_structure(const AccelerationStructureBuildDesc& desc,
                                                 std::span<const AccelerationStructureBuildRange> ranges) noexcept {
    if (!m_impl || m_cmd == VK_NULL_HANDLE || !vkCmdBuildAccelerationStructuresKHR) return;
    if (desc.geometries.empty() || desc.geometries.size() != ranges.size()) return;

    constexpr size_t k_stack_cap = 32u;
    std::array<VkAccelerationStructureGeometryKHR, k_stack_cap> geom_stack{};
    std::array<VkAccelerationStructureBuildRangeInfoKHR, k_stack_cap> range_stack{};
    std::vector<VkAccelerationStructureGeometryKHR> geom_heap;
    std::vector<VkAccelerationStructureBuildRangeInfoKHR> range_heap;

    VkAccelerationStructureGeometryKHR* geom_ptr = geom_stack.data();
    VkAccelerationStructureBuildRangeInfoKHR* range_ptr = range_stack.data();
    if (desc.geometries.size() > k_stack_cap) {
        geom_heap.resize(desc.geometries.size());
        range_heap.resize(ranges.size());
        geom_ptr = geom_heap.data();
        range_ptr = range_heap.data();
    }

    for (size_t i = 0; i < desc.geometries.size(); ++i) {
        geom_ptr[i] = to_vk_as_geometry(desc.geometries[i]);
        range_ptr[i].primitiveCount = ranges[i].primitive_count;
        range_ptr[i].primitiveOffset = ranges[i].primitive_offset;
        range_ptr[i].firstVertex = ranges[i].first_vertex;
        range_ptr[i].transformOffset = ranges[i].transform_offset;
    }

    VkAccelerationStructureBuildGeometryInfoKHR binfo{
        VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR
    };
    binfo.type = to_vk_as_type(desc.type);
    binfo.flags = to_vk_as_build_flags(desc.flags);
    binfo.mode = to_vk_as_build_mode(desc.mode);
    binfo.srcAccelerationStructure = desc.src.is_valid() ? lookup_as(m_impl, desc.src) : VK_NULL_HANDLE;
    binfo.dstAccelerationStructure = lookup_as(m_impl, desc.dst);
    binfo.geometryCount = static_cast<uint32_t>(desc.geometries.size());
    binfo.pGeometries = geom_ptr;
    binfo.scratchData.deviceAddress = desc.scratch_address;

    const VkAccelerationStructureBuildRangeInfoKHR* p_range = range_ptr;
    vkCmdBuildAccelerationStructuresKHR(m_cmd, 1u, &binfo, &p_range);
}

void VkCommandList::trace_rays(const StridedDeviceAddressRegion& raygen, const StridedDeviceAddressRegion& miss,
                               const StridedDeviceAddressRegion& hit, const StridedDeviceAddressRegion& callable,
                               uint32_t width, uint32_t height, uint32_t depth) noexcept {
    if (!m_impl || m_cmd == VK_NULL_HANDLE || !vkCmdTraceRaysKHR) return;
    const VkStridedDeviceAddressRegionKHR rg{ raygen.device_address, raygen.stride, raygen.size };
    const VkStridedDeviceAddressRegionKHR ms{ miss.device_address, miss.stride, miss.size };
    const VkStridedDeviceAddressRegionKHR ht{ hit.device_address, hit.stride, hit.size };
    const VkStridedDeviceAddressRegionKHR cb{ callable.device_address, callable.stride, callable.size };
    vkCmdTraceRaysKHR(m_cmd, &rg, &ms, &ht, &cb, width, height, depth);
}

} // namespace slw::rhi::vk
