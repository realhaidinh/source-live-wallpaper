#pragma once

#include "slw/rhi/handles.hpp"
#include "slw/rhi/types.hpp"

#include <cstdint>
#include <span>

namespace slw::rhi {

// Abstract GPU command recorder implemented by concrete RHI backends (e.g. Vulkan).
// All methods operate on backend-agnostic handles and descriptors with zero API-specific types.
class ICommandList {
public:
    virtual ~ICommandList() = default;

    // Synchronization
    virtual void pipeline_barrier(const BarrierBatch& batch) noexcept = 0;

    virtual void transition_image(TextureHandle texture, uint32_t aspect, ImageLayout old_layout,
                                  ImageLayout new_layout, uint64_t src_stage, uint64_t src_access, uint64_t dst_stage,
                                  uint64_t dst_access, uint32_t base_mip = 0u, uint32_t mip_count = 1u,
                                  uint32_t base_layer = 0u, uint32_t layer_count = 1u) noexcept {
        ImageBarrier ib{};
        ib.texture = texture;
        ib.aspect = aspect;
        ib.old_layout = old_layout;
        ib.new_layout = new_layout;
        ib.src_stage = src_stage;
        ib.src_access = src_access;
        ib.dst_stage = dst_stage;
        ib.dst_access = dst_access;
        ib.base_mip = base_mip;
        ib.mip_count = mip_count;
        ib.base_layer = base_layer;
        ib.layer_count = layer_count;
        BarrierBatch batch{};
        batch.image_barriers = std::span<const ImageBarrier>(&ib, 1u);
        pipeline_barrier(batch);
    }

    // Dynamic rendering
    virtual void begin_rendering(const RenderingInfo& info) noexcept = 0;
    virtual void end_rendering() noexcept = 0;

    // Dynamic viewport / scissor state
    virtual void set_viewport(const Viewport& viewport) noexcept = 0;
    virtual void set_scissor(const Rect2D& scissor) noexcept = 0;
    virtual void set_negative_y_viewport_and_scissor(uint32_t width, uint32_t height) noexcept = 0;

    // Pipeline & descriptor binding
    virtual void bind_pipeline(PipelineBindPoint bind_point, PipelineHandle pipeline) noexcept = 0;
    virtual void bind_global_descriptors(PipelineBindPoint bind_point) noexcept = 0;
    virtual void push_constants(PipelineBindPoint bind_point, uint32_t stages, uint32_t offset, uint32_t size,
                                const void* data) noexcept = 0;

    // Vertex / index buffers
    virtual void bind_vertex_buffer(uint32_t binding, BufferHandle buffer, uint64_t offset = 0u) noexcept = 0;
    virtual void bind_index_buffer(BufferHandle buffer, uint64_t offset, IndexType index_type) noexcept = 0;

    // Draw & dispatch
    virtual void draw(uint32_t vertex_count, uint32_t instance_count = 1u, uint32_t first_vertex = 0u,
                      uint32_t first_instance = 0u) noexcept = 0;
    virtual void draw_indexed(uint32_t index_count, uint32_t instance_count = 1u, uint32_t first_index = 0u,
                              int32_t vertex_offset = 0, uint32_t first_instance = 0u) noexcept = 0;
    virtual void draw_indexed_indirect(BufferHandle buffer, uint64_t offset, uint32_t draw_count,
                                       uint32_t stride) noexcept = 0;
    virtual void dispatch(uint32_t group_count_x, uint32_t group_count_y, uint32_t group_count_z) noexcept = 0;

    // Buffer & image transfers
    virtual void update_buffer(BufferHandle dst_buffer, uint64_t dst_offset, uint64_t data_size,
                               const void* data) noexcept = 0;
    virtual void fill_buffer(BufferHandle dst_buffer, uint64_t dst_offset, uint64_t size, uint32_t data) noexcept = 0;
    virtual void copy_image(TextureHandle src, ImageLayout src_layout, TextureHandle dst, ImageLayout dst_layout,
                            const ImageCopyRegion& region) noexcept = 0;

    // Queries
    virtual void reset_query_pool(QueryPoolHandle pool, uint32_t first_query, uint32_t query_count) noexcept = 0;
    virtual void write_timestamp(uint64_t stage, QueryPoolHandle pool, uint32_t query) noexcept = 0;
    virtual void begin_query(QueryPoolHandle pool, uint32_t query) noexcept = 0;
    virtual void end_query(QueryPoolHandle pool, uint32_t query) noexcept = 0;

    // Ray tracing
    virtual void build_acceleration_structure(const AccelerationStructureBuildDesc& desc,
                                              std::span<const AccelerationStructureBuildRange> ranges) noexcept = 0;
    virtual void trace_rays(const StridedDeviceAddressRegion& raygen, const StridedDeviceAddressRegion& miss,
                            const StridedDeviceAddressRegion& hit, const StridedDeviceAddressRegion& callable,
                            uint32_t width, uint32_t height, uint32_t depth = 1u) noexcept = 0;
};

} // namespace slw::rhi
