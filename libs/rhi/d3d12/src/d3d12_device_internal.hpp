#pragma once

#include "slw/core/log.hpp"
#include "slw/rhi/d3d12/d3d12_device.hpp"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <d3d12.h>
#include <dxgi1_6.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace slw::rhi::d3d12 {

// Lightweight zero-exception COM smart pointer (works identically on MSVC and Clang GNU driver).
template <typename T>
class ComPtr {
public:
    ComPtr() noexcept = default;
    ComPtr(std::nullptr_t) noexcept {}
    explicit ComPtr(T* ptr) noexcept : m_ptr(ptr) {}
    ComPtr(const ComPtr& other) noexcept : m_ptr(other.m_ptr) {
        if (m_ptr) m_ptr->AddRef();
    }
    ComPtr(ComPtr&& other) noexcept : m_ptr(std::exchange(other.m_ptr, nullptr)) {}
    ~ComPtr() noexcept { reset(); }

    ComPtr& operator=(const ComPtr& other) noexcept {
        if (this != &other) {
            reset();
            m_ptr = other.m_ptr;
            if (m_ptr) m_ptr->AddRef();
        }
        return *this;
    }
    ComPtr& operator=(ComPtr&& other) noexcept {
        if (this != &other) {
            reset();
            m_ptr = std::exchange(other.m_ptr, nullptr);
        }
        return *this;
    }
    ComPtr& operator=(std::nullptr_t) noexcept {
        reset();
        return *this;
    }

    void reset() noexcept {
        if (m_ptr) {
            m_ptr->Release();
            m_ptr = nullptr;
        }
    }

    [[nodiscard]] T* get() const noexcept { return m_ptr; }
    [[nodiscard]] T** put() noexcept {
        reset();
        return &m_ptr;
    }
    [[nodiscard]] void** put_void() noexcept {
        reset();
        return reinterpret_cast<void**>(&m_ptr);
    }
    T* operator->() const noexcept { return m_ptr; }
    explicit operator bool() const noexcept { return m_ptr != nullptr; }

private:
    T* m_ptr = nullptr;
};

// Static checks against DXR / D3D12 binary-compatible structs in slw/rhi/types.hpp
static_assert(sizeof(DrawIndexedIndirectCommand) == sizeof(D3D12_DRAW_INDEXED_ARGUMENTS));
static_assert(sizeof(TransformMatrix3x4) == 48);
static_assert(sizeof(AccelerationStructureInstance) == sizeof(D3D12_RAYTRACING_INSTANCE_DESC));

// Reserved IA vertex slot for BaseInstance identity buffer ({0, 1, ..., 65535}).
inline constexpr uint32_t k_base_instance_vb_slot = 15u;
inline constexpr uint32_t k_base_instance_capacity = 65536u;
inline constexpr uint32_t k_swapchain_buffer_count = 3u;
inline constexpr uint32_t k_rtv_heap_capacity = 256u;
inline constexpr uint32_t k_dsv_heap_capacity = 128u;
inline constexpr uint32_t k_sampler_heap_capacity = 8u; // 0..3 space0, 4..7 space1

// Shader-visible CBV/SRV/UAV descriptor heap layout (matches shaders/common/types.hlsli #ifdef SLW_DX12):
inline constexpr uint32_t k_desc_cbv_frame = 0u; // b1, space0
inline constexpr uint32_t k_desc_srv_base = 1u;  // t0..t32, space0 (33 slots)
inline constexpr uint32_t k_desc_srv_count = 33u;
inline constexpr uint32_t k_desc_uav_base = k_desc_srv_base + k_desc_srv_count; // u0..u41, space0 (42 slots)
inline constexpr uint32_t k_desc_uav_count = 42u;
inline constexpr uint32_t k_desc_bindless_tex_base = k_desc_uav_base + k_desc_uav_count; // t0..t2047, space1
inline constexpr uint32_t k_desc_bindless_cube_base =
    k_desc_bindless_tex_base + k_max_bindless_textures; // t0..t255, space2
inline constexpr uint32_t k_desc_total_count = k_desc_bindless_cube_base + k_max_bindless_cubemaps;

// Global SRV offsets relative to k_desc_srv_base (t0..t32, space0)
inline constexpr uint32_t k_srv_prop_lights = 0u;
inline constexpr uint32_t k_srv_exposure = 1u;
inline constexpr uint32_t k_srv_water_mats = 2u;
inline constexpr uint32_t k_srv_depth_msaa = 3u;
inline constexpr uint32_t k_srv_lights = 4u;
inline constexpr uint32_t k_srv_cluster_aabbs = 5u;
inline constexpr uint32_t k_srv_cluster_grid = 6u;
inline constexpr uint32_t k_srv_cluster_indices = 7u;
inline constexpr uint32_t k_srv_bone_matrices = 8u;
inline constexpr uint32_t k_srv_world_draws = 9u;
inline constexpr uint32_t k_srv_prop_draws = 10u;
inline constexpr uint32_t k_srv_shadow_slots = 11u;
inline constexpr uint32_t k_srv_shadow_atlas = 12u;
inline constexpr uint32_t k_srv_froxel_integrated = 13u;
inline constexpr uint32_t k_srv_froxel_scatter_0 = 14u; // 14..15
inline constexpr uint32_t k_srv_cubemap_probes = 16u;
inline constexpr uint32_t k_srv_tlas_0 = 17u; // 17..20
inline constexpr uint32_t k_srv_rt_skinned_src = 21u;
inline constexpr uint32_t k_srv_rt_skinned_pos_0 = 22u; // 22..24
inline constexpr uint32_t k_srv_rt_instances = 25u;
inline constexpr uint32_t k_srv_rt_geometries = 26u;
inline constexpr uint32_t k_srv_rt_geo_buf_0 = 27u; // 27..32

// Global UAV offsets relative to k_desc_uav_base (u0..u41, space0)
inline constexpr uint32_t k_uav_exposure = 0u;
inline constexpr uint32_t k_uav_cluster_aabbs = 1u;
inline constexpr uint32_t k_uav_cluster_grid = 2u;
inline constexpr uint32_t k_uav_cluster_indices = 3u;
inline constexpr uint32_t k_uav_froxel_scatter_0 = 4u; // 4..5
inline constexpr uint32_t k_uav_froxel_integrated = 6u;
inline constexpr uint32_t k_uav_rw_tex2d_0 = 7u;        // 7..30 (24 slots)
inline constexpr uint32_t k_uav_rw_tex2d_float_0 = 31u; // 31..38 (8 slots)
inline constexpr uint32_t k_uav_rt_skinned_dst_0 = 39u; // 39..41 (3 slots)

// Exact StructuredBuffer element strides matching shaders/common/types.hlsli
inline constexpr uint32_t k_stride_prop_lights = 96u;
inline constexpr uint32_t k_stride_exposure = 4u;
inline constexpr uint32_t k_stride_water_mats = 96u;
inline constexpr uint32_t k_stride_lights = 64u;
inline constexpr uint32_t k_stride_cluster_aabbs = 32u;
inline constexpr uint32_t k_stride_cluster_grid = 8u;
inline constexpr uint32_t k_stride_cluster_indices = 4u;
inline constexpr uint32_t k_stride_bone_matrices = 16u;
inline constexpr uint32_t k_stride_world_draws = 144u;
inline constexpr uint32_t k_stride_prop_draws = 192u;
inline constexpr uint32_t k_stride_shadow_slots = 96u;
inline constexpr uint32_t k_stride_cubemap_probes = 48u;
inline constexpr uint32_t k_stride_rt_instances = 16u;
inline constexpr uint32_t k_stride_rt_geometries = 64u;

inline constexpr uint64_t align_up_u64(uint64_t v, uint64_t a) noexcept {
    return (v + (a - 1ull)) & ~(a - 1ull);
}

inline bool is_depth_format(TextureFormat fmt) noexcept {
    return fmt == TextureFormat::D32Float;
}

inline bool is_bc_format(TextureFormat fmt) noexcept {
    switch (fmt) {
    case TextureFormat::Bc1RgbUnorm:
    case TextureFormat::Bc1RgbSrgb:
    case TextureFormat::Bc1RgbaUnorm:
    case TextureFormat::Bc1RgbaSrgb:
    case TextureFormat::Bc2Unorm:
    case TextureFormat::Bc2Srgb:
    case TextureFormat::Bc3Unorm:
    case TextureFormat::Bc3Srgb:
    case TextureFormat::Bc4Unorm:
    case TextureFormat::Bc5Unorm:
        return true;
    default:
        return false;
    }
}

inline uint32_t format_bytes_per_block_or_pixel(TextureFormat fmt) noexcept {
    switch (fmt) {
    case TextureFormat::R8Unorm:
        return 1u;
    case TextureFormat::Rg8Snorm:
    case TextureFormat::R16Float:
        return 2u;
    case TextureFormat::Rgba8Unorm:
    case TextureFormat::Rgba8Srgb:
    case TextureFormat::Bgra8Unorm:
    case TextureFormat::Bgra8Srgb:
    case TextureFormat::B10G11R11Float:
    case TextureFormat::Rg16Float:
    case TextureFormat::R32Float:
    case TextureFormat::D32Float:
        return 4u;
    case TextureFormat::Rgba16Float:
        return 8u;
    case TextureFormat::Bc1RgbUnorm:
    case TextureFormat::Bc1RgbSrgb:
    case TextureFormat::Bc1RgbaUnorm:
    case TextureFormat::Bc1RgbaSrgb:
    case TextureFormat::Bc4Unorm:
        return 8u;
    case TextureFormat::Bc2Unorm:
    case TextureFormat::Bc2Srgb:
    case TextureFormat::Bc3Unorm:
    case TextureFormat::Bc3Srgb:
    case TextureFormat::Bc5Unorm:
        return 16u;
    default:
        return 4u;
    }
}

inline DXGI_FORMAT to_dxgi_format(TextureFormat fmt) noexcept {
    switch (fmt) {
    case TextureFormat::Unknown:
        return DXGI_FORMAT_UNKNOWN;
    case TextureFormat::Rgba8Unorm:
        return DXGI_FORMAT_R8G8B8A8_UNORM;
    case TextureFormat::Rgba8Srgb:
        return DXGI_FORMAT_R8G8B8A8_UNORM_SRGB;
    case TextureFormat::Bgra8Unorm:
        return DXGI_FORMAT_B8G8R8A8_UNORM;
    case TextureFormat::Bgra8Srgb:
        return DXGI_FORMAT_B8G8R8A8_UNORM_SRGB;
    case TextureFormat::R8Unorm:
        return DXGI_FORMAT_R8_UNORM;
    case TextureFormat::Rg8Snorm:
        return DXGI_FORMAT_R8G8_SNORM;
    case TextureFormat::B10G11R11Float:
        return DXGI_FORMAT_R11G11B10_FLOAT;
    case TextureFormat::Rgba16Float:
        return DXGI_FORMAT_R16G16B16A16_FLOAT;
    case TextureFormat::Rg16Float:
        return DXGI_FORMAT_R16G16_FLOAT;
    case TextureFormat::R16Float:
        return DXGI_FORMAT_R16_FLOAT;
    case TextureFormat::R32Float:
        return DXGI_FORMAT_R32_FLOAT;
    case TextureFormat::Bc1RgbUnorm:
    case TextureFormat::Bc1RgbaUnorm:
        return DXGI_FORMAT_BC1_UNORM;
    case TextureFormat::Bc1RgbSrgb:
    case TextureFormat::Bc1RgbaSrgb:
        return DXGI_FORMAT_BC1_UNORM_SRGB;
    case TextureFormat::Bc2Unorm:
        return DXGI_FORMAT_BC2_UNORM;
    case TextureFormat::Bc2Srgb:
        return DXGI_FORMAT_BC2_UNORM_SRGB;
    case TextureFormat::Bc3Unorm:
        return DXGI_FORMAT_BC3_UNORM;
    case TextureFormat::Bc3Srgb:
        return DXGI_FORMAT_BC3_UNORM_SRGB;
    case TextureFormat::Bc4Unorm:
        return DXGI_FORMAT_BC4_UNORM;
    case TextureFormat::Bc5Unorm:
        return DXGI_FORMAT_BC5_UNORM;
    case TextureFormat::D32Float:
        return DXGI_FORMAT_D32_FLOAT;
    }
    return DXGI_FORMAT_UNKNOWN;
}

inline DXGI_FORMAT to_dxgi_resource_format(TextureFormat fmt, uint32_t usage) noexcept {
    if (fmt == TextureFormat::D32Float && (usage & k_texture_usage_sampled) != 0u) {
        return DXGI_FORMAT_R32_TYPELESS;
    }
    return to_dxgi_format(fmt);
}

inline DXGI_FORMAT to_dxgi_srv_format(TextureFormat fmt) noexcept {
    if (fmt == TextureFormat::D32Float) {
        return DXGI_FORMAT_R32_FLOAT;
    }
    return to_dxgi_format(fmt);
}

inline DXGI_FORMAT to_dxgi_vertex_format(VertexFormat f) noexcept {
    switch (f) {
    case VertexFormat::Float1:
        return DXGI_FORMAT_R32_FLOAT;
    case VertexFormat::Float2:
        return DXGI_FORMAT_R32G32_FLOAT;
    case VertexFormat::Float3:
        return DXGI_FORMAT_R32G32B32_FLOAT;
    case VertexFormat::Float4:
        return DXGI_FORMAT_R32G32B32A32_FLOAT;
    case VertexFormat::Uint4:
        return DXGI_FORMAT_R32G32B32A32_UINT;
    case VertexFormat::Snorm16x2:
        return DXGI_FORMAT_R16G16_SNORM;
    case VertexFormat::Unorm16x2:
        return DXGI_FORMAT_R16G16_UNORM;
    case VertexFormat::Unorm16x1:
        return DXGI_FORMAT_R16_UNORM;
    case VertexFormat::Float16x1:
        return DXGI_FORMAT_R16_FLOAT;
    case VertexFormat::Float16x2:
        return DXGI_FORMAT_R16G16_FLOAT;
    case VertexFormat::Unorm8x4:
        return DXGI_FORMAT_R8G8B8A8_UNORM;
    case VertexFormat::Uint8x4:
        return DXGI_FORMAT_R8G8B8A8_UINT;
    case VertexFormat::Snorm8x2:
        return DXGI_FORMAT_R8G8_SNORM;
    case VertexFormat::Uint1:
        return DXGI_FORMAT_R32_UINT;
    }
    return DXGI_FORMAT_R32G32B32_FLOAT;
}

inline D3D12_CULL_MODE to_d3d12_cull_mode(CullMode c) noexcept {
    switch (c) {
    case CullMode::None:
        return D3D12_CULL_MODE_NONE;
    case CullMode::Back:
        return D3D12_CULL_MODE_BACK;
    case CullMode::Front:
        return D3D12_CULL_MODE_FRONT;
    }
    return D3D12_CULL_MODE_BACK;
}

inline D3D12_COMPARISON_FUNC to_d3d12_compare_func(DepthCompare c) noexcept {
    switch (c) {
    case DepthCompare::Always:
        return D3D12_COMPARISON_FUNC_ALWAYS;
    case DepthCompare::Less:
        return D3D12_COMPARISON_FUNC_LESS;
    case DepthCompare::LessEqual:
        return D3D12_COMPARISON_FUNC_LESS_EQUAL;
    }
    return D3D12_COMPARISON_FUNC_LESS_EQUAL;
}

inline D3D12_RESOURCE_STATES to_d3d12_image_state(ImageLayout layout) noexcept {
    switch (layout) {
    case ImageLayout::Undefined:
        return D3D12_RESOURCE_STATE_COMMON;
    case ImageLayout::General:
        return D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    case ImageLayout::ColorAttachment:
        return D3D12_RESOURCE_STATE_RENDER_TARGET;
    case ImageLayout::DepthAttachment:
        return D3D12_RESOURCE_STATE_DEPTH_WRITE;
    case ImageLayout::DepthReadOnly:
        return D3D12_RESOURCE_STATE_DEPTH_READ | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE |
               D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    case ImageLayout::ShaderReadOnly:
        return D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    case ImageLayout::TransferSrc:
        return D3D12_RESOURCE_STATE_COPY_SOURCE;
    case ImageLayout::TransferDst:
        return D3D12_RESOURCE_STATE_COPY_DEST;
    case ImageLayout::PresentSrc:
        return D3D12_RESOURCE_STATE_PRESENT;
    }
    return D3D12_RESOURCE_STATE_COMMON;
}

inline D3D12_RESOURCE_STATES to_d3d12_buffer_state(uint64_t access) noexcept {
    if ((access & k_access_accel_struct_write) != 0ull) return D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE;
    if ((access & k_access_transfer_write) != 0ull) return D3D12_RESOURCE_STATE_COPY_DEST;
    if ((access & k_access_shader_storage_write) != 0ull) return D3D12_RESOURCE_STATE_UNORDERED_ACCESS;

    D3D12_RESOURCE_STATES st = D3D12_RESOURCE_STATE_COMMON;
    if ((access & k_access_transfer_read) != 0ull) st |= D3D12_RESOURCE_STATE_COPY_SOURCE;
    if ((access & k_access_indirect_command_read) != 0ull) st |= D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT;
    if ((access & (k_access_uniform_read | k_access_vertex_attribute_read)) != 0ull)
        st |= D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER;
    if ((access & k_access_index_read) != 0ull) st |= D3D12_RESOURCE_STATE_INDEX_BUFFER;
    if ((access & (k_access_shader_read | k_access_shader_sampled_read | k_access_shader_storage_read)) != 0ull)
        st |= D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    if ((access & k_access_accel_struct_read) != 0ull) st |= D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    return st;
}

struct BufferSlot {
    uint32_t generation = 0u;
    bool alive = false;
    bool host_visible = false;
    bool is_accel_storage = false;
    ComPtr<ID3D12Resource> resource;
    uint64_t size_bytes = 0u;
    uint64_t allocated_bytes = 0u;
    uint32_t usage = 0u;
    void* mapped_ptr = nullptr;
    D3D12_GPU_VIRTUAL_ADDRESS gpu_va = 0u;
    D3D12_RESOURCE_STATES current_state = D3D12_RESOURCE_STATE_COMMON;
};

struct TextureSlot {
    uint32_t generation = 0u;
    bool alive = false;
    bool is_cubemap = false;
    bool is_3d = false;
    bool is_swapchain = false;
    ComPtr<ID3D12Resource> resource;
    DXGI_FORMAT dxgi_format = DXGI_FORMAT_UNKNOWN;
    DXGI_FORMAT resource_format = DXGI_FORMAT_UNKNOWN;
    TextureFormat rhi_format = TextureFormat::Unknown;
    uint32_t usage = 0u;
    SampleCount samples = SampleCount::Count1;
    uint32_t width = 0u;
    uint32_t height = 0u;
    uint32_t depth = 1u;
    uint32_t mip_levels = 1u;
    uint32_t array_layers = 1u;
    uint32_t bindless_index = k_invalid_bindless_index;
    uint32_t rtv_index = UINT32_MAX;
    uint32_t dsv_index = UINT32_MAX;
    uint32_t read_only_dsv_index = UINT32_MAX;
    std::vector<D3D12_RESOURCE_STATES> subresource_states;
};

struct PipelineSlot {
    uint32_t generation = 0u;
    bool alive = false;
    PipelineBindPoint bind_point = PipelineBindPoint::Graphics;
    ComPtr<ID3D12PipelineState> pso;
    ComPtr<ID3D12StateObject> rt_state_object;
    std::array<uint32_t, 16u> vertex_strides{};
    uint32_t vertex_binding_mask = 0u;
    std::vector<std::wstring> rt_group_names;
};

struct AccelerationStructureSlot {
    uint32_t generation = 0u;
    bool alive = false;
    AccelerationStructureType type = AccelerationStructureType::BottomLevel;
    ComPtr<ID3D12Resource> resource;
    D3D12_GPU_VIRTUAL_ADDRESS gpu_va = 0u;
    uint64_t size_bytes = 0u;
};

struct QueryPoolSlot {
    uint32_t generation = 0u;
    bool alive = false;
    QueryType type = QueryType::Timestamp;
    uint32_t count = 0u;
    ComPtr<ID3D12QueryHeap> heap;
    ComPtr<ID3D12Resource> readback_buf;
    void* readback_mapped = nullptr;
};

struct PendingResolve {
    TextureHandle src{};
    TextureHandle dst{};
    ImageLayout dst_layout = ImageLayout::ColorAttachment;
    DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN;
};

struct FrameSync {
    ComPtr<ID3D12CommandAllocator> cmd_allocator;
    ComPtr<ID3D12GraphicsCommandList4> cmd_list;
    uint64_t fence_value = 0u;
    // Per-frame upload ring buffer for inline update_buffer / fill_buffer
    ComPtr<ID3D12Resource> upload_ring;
    void* upload_ring_mapped = nullptr;
    uint64_t upload_ring_size = 0u;
    uint64_t upload_ring_offset = 0u;
};

class D3D12CommandList final : public ICommandList {
public:
    D3D12CommandList() = default;

    void reset(D3D12DeviceContext::Impl* impl, ID3D12GraphicsCommandList4* cmd, uint32_t frame_slot) noexcept;

    void pipeline_barrier(const BarrierBatch& batch) noexcept override;
    void begin_rendering(const RenderingInfo& info) noexcept override;
    void end_rendering() noexcept override;
    void set_viewport(const Viewport& viewport) noexcept override;
    void set_scissor(const Rect2D& scissor) noexcept override;
    void set_negative_y_viewport_and_scissor(uint32_t width, uint32_t height) noexcept override;
    void bind_pipeline(PipelineBindPoint bind_point, PipelineHandle pipeline) noexcept override;
    void bind_global_descriptors(PipelineBindPoint bind_point) noexcept override;
    void push_constants(PipelineBindPoint bind_point, uint32_t stages, uint32_t offset, uint32_t size,
                        const void* data) noexcept override;
    void bind_vertex_buffer(uint32_t binding, BufferHandle buffer, uint64_t offset) noexcept override;
    void bind_index_buffer(BufferHandle buffer, uint64_t offset, IndexType index_type) noexcept override;
    void draw(uint32_t vertex_count, uint32_t instance_count, uint32_t first_vertex,
              uint32_t first_instance) noexcept override;
    void draw_indexed(uint32_t index_count, uint32_t instance_count, uint32_t first_index, int32_t vertex_offset,
                      uint32_t first_instance) noexcept override;
    void draw_indexed_indirect(BufferHandle buffer, uint64_t offset, uint32_t draw_count,
                               uint32_t stride) noexcept override;
    void dispatch(uint32_t group_count_x, uint32_t group_count_y, uint32_t group_count_z) noexcept override;
    void update_buffer(BufferHandle dst_buffer, uint64_t dst_offset, uint64_t data_size,
                       const void* data) noexcept override;
    void fill_buffer(BufferHandle dst_buffer, uint64_t dst_offset, uint64_t size, uint32_t data) noexcept override;
    void copy_image(TextureHandle src, ImageLayout src_layout, TextureHandle dst, ImageLayout dst_layout,
                    const ImageCopyRegion& region) noexcept override;
    void reset_query_pool(QueryPoolHandle pool, uint32_t first_query, uint32_t query_count) noexcept override;
    void write_timestamp(uint64_t stage, QueryPoolHandle pool, uint32_t query) noexcept override;
    void begin_query(QueryPoolHandle pool, uint32_t query) noexcept override;
    void end_query(QueryPoolHandle pool, uint32_t query) noexcept override;
    void build_acceleration_structure(const AccelerationStructureBuildDesc& desc,
                                      std::span<const AccelerationStructureBuildRange> ranges) noexcept override;
    void trace_rays(const StridedDeviceAddressRegion& raygen, const StridedDeviceAddressRegion& miss,
                    const StridedDeviceAddressRegion& hit, const StridedDeviceAddressRegion& callable, uint32_t width,
                    uint32_t height, uint32_t depth) noexcept override;

private:
    void flush_vertex_buffers() noexcept;
    void transition_buffer_if_needed(BufferSlot& slot, D3D12_RESOURCE_STATES target_state) noexcept;
    void transition_texture_subresource_if_needed(TextureSlot& slot, uint32_t subresource,
                                                  D3D12_RESOURCE_STATES target_state) noexcept;
    ID3D12Resource* allocate_frame_upload(uint64_t size_bytes, uint64_t alignment, uint64_t& out_offset,
                                          void*& out_ptr) noexcept;

    D3D12DeviceContext::Impl* m_impl = nullptr;
    ID3D12GraphicsCommandList4* m_cmd = nullptr;
    uint32_t m_frame_slot = 0u;
    PipelineHandle m_bound_graphics_pipeline{};
    std::array<BufferHandle, 15u> m_bound_vb_handles{};
    std::array<uint64_t, 15u> m_bound_vb_offsets{};
    uint32_t m_bound_vb_mask = 0u;
    bool m_vb_dirty = false;
    bool m_base_instance_vb_bound = false;
    bool m_graphics_root_bound = false;
    bool m_compute_root_bound = false;
    bool m_rt_root_bound = false;
    std::array<PendingResolve, 8u> m_pending_resolves{};
    uint32_t m_pending_resolve_count = 0u;
};

struct D3D12DeviceContext::Impl {
    HWND hwnd = nullptr;
    bool gpu_based_validation = false;
    bool prefer_mailbox_present = false;
    bool allow_tearing = false;

    ComPtr<IDXGIFactory6> factory;
    ComPtr<IDXGIAdapter1> adapter;
    ComPtr<ID3D12Device5> device;
    ComPtr<ID3D12InfoQueue> info_queue;
    ComPtr<ID3D12CommandQueue> queue;
    ComPtr<IDXGISwapChain4> swapchain;

    // Capabilities
    float timestamp_period_ns = 0.0f;
    uint32_t timestamp_valid_bits = 64u;
    bool supports_ray_query = false;
    bool supports_ray_tracing = false;
    RtPipelineProperties rt_pipeline_props{};

    // Swapchain
    TextureFormat swapchain_format = TextureFormat::Bgra8Srgb;
    uint32_t swapchain_width = 0u;
    uint32_t swapchain_height = 0u;
    std::array<TextureHandle, k_swapchain_buffer_count> swapchain_textures{};

    // Synchronization
    ComPtr<ID3D12Fence> fence;
    HANDLE fence_event = nullptr;
    uint64_t next_fence_value = 1u;

    // Per-frame command recording
    std::array<FrameSync, k_frames_in_flight> frames{};
    D3D12CommandList frame_cmd_list{};
    uint32_t current_frame_slot = 0u;

    // Immediate / batched upload command recording
    ComPtr<ID3D12CommandAllocator> upload_allocator;
    ComPtr<ID3D12GraphicsCommandList4> upload_cmd_list;
    ComPtr<ID3D12Resource> staging_buf;
    void* staging_mapped = nullptr;
    uint64_t staging_size_bytes = 0u;
    bool upload_batch_active = false;
    bool upload_batch_recording = false;
    uint64_t upload_batch_offset = 0u;
    uint32_t upload_batch_ops = 0u;

    // Descriptor heaps
    ComPtr<ID3D12DescriptorHeap> cbv_srv_uav_heap;
    ComPtr<ID3D12DescriptorHeap> sampler_heap;
    ComPtr<ID3D12DescriptorHeap> rtv_heap;
    ComPtr<ID3D12DescriptorHeap> dsv_heap;
    uint32_t cbv_srv_uav_inc = 0u;
    uint32_t sampler_inc = 0u;
    uint32_t rtv_inc = 0u;
    uint32_t dsv_inc = 0u;

    std::vector<uint32_t> free_bindless_indices;
    uint32_t next_bindless_index = 0u;
    std::vector<uint32_t> free_cubemap_indices;
    uint32_t next_cubemap_index = 0u;
    std::vector<uint32_t> free_rtv_indices;
    uint32_t next_rtv_index = 0u;
    std::vector<uint32_t> free_dsv_indices;
    uint32_t next_dsv_index = 0u;

    // Root signatures & indirect command signatures
    ComPtr<ID3D12RootSignature> shared_root_sig;
    ComPtr<ID3D12RootSignature> rt_root_sig;
    std::unordered_map<uint32_t, ComPtr<ID3D12CommandSignature>> draw_indirect_sigs;

    // BaseInstance identity VB ({0..65535})
    ComPtr<ID3D12Resource> base_instance_vb;
    D3D12_VERTEX_BUFFER_VIEW base_instance_vbv{};

    // Resource pools
    std::vector<BufferSlot> buffers;
    std::vector<TextureSlot> textures;
    std::vector<PipelineSlot> pipelines;
    std::vector<AccelerationStructureSlot> accel_structs;
    std::vector<QueryPoolSlot> query_pools;

    // Helpers
    D3D12_CPU_DESCRIPTOR_HANDLE cbv_srv_uav_cpu(uint32_t index) const noexcept {
        D3D12_CPU_DESCRIPTOR_HANDLE h = cbv_srv_uav_heap->GetCPUDescriptorHandleForHeapStart();
        h.ptr += static_cast<SIZE_T>(index) * cbv_srv_uav_inc;
        return h;
    }
    D3D12_GPU_DESCRIPTOR_HANDLE cbv_srv_uav_gpu(uint32_t index) const noexcept {
        D3D12_GPU_DESCRIPTOR_HANDLE h = cbv_srv_uav_heap->GetGPUDescriptorHandleForHeapStart();
        h.ptr += static_cast<UINT64>(index) * cbv_srv_uav_inc;
        return h;
    }
    D3D12_CPU_DESCRIPTOR_HANDLE sampler_cpu(uint32_t index) const noexcept {
        D3D12_CPU_DESCRIPTOR_HANDLE h = sampler_heap->GetCPUDescriptorHandleForHeapStart();
        h.ptr += static_cast<SIZE_T>(index) * sampler_inc;
        return h;
    }
    D3D12_GPU_DESCRIPTOR_HANDLE sampler_gpu(uint32_t index) const noexcept {
        D3D12_GPU_DESCRIPTOR_HANDLE h = sampler_heap->GetGPUDescriptorHandleForHeapStart();
        h.ptr += static_cast<UINT64>(index) * sampler_inc;
        return h;
    }
    D3D12_CPU_DESCRIPTOR_HANDLE rtv_cpu(uint32_t index) const noexcept {
        D3D12_CPU_DESCRIPTOR_HANDLE h = rtv_heap->GetCPUDescriptorHandleForHeapStart();
        h.ptr += static_cast<SIZE_T>(index) * rtv_inc;
        return h;
    }
    D3D12_CPU_DESCRIPTOR_HANDLE dsv_cpu(uint32_t index) const noexcept {
        D3D12_CPU_DESCRIPTOR_HANDLE h = dsv_heap->GetCPUDescriptorHandleForHeapStart();
        h.ptr += static_cast<SIZE_T>(index) * dsv_inc;
        return h;
    }

    uint32_t allocate_bindless_index();
    uint32_t allocate_cubemap_index();
    uint32_t allocate_rtv_index();
    void free_rtv_index(uint32_t idx);
    uint32_t allocate_dsv_index();
    void free_dsv_index(uint32_t idx);

    void flush_debug_messages() const noexcept;
    VoidResult wait_for_fence(uint64_t value) const;
    VoidResult wait_idle_internal() const;
    VoidResult create_swapchain_resources(uint32_t width, uint32_t height);
    void release_swapchain_resources();
    VoidResult create_root_signatures();
    void init_null_descriptors();
    void init_samplers(TextureFilter filter);
    ID3D12CommandSignature* get_or_create_draw_indirect_sig(uint32_t stride) noexcept;

    void release_staging() noexcept;
    bool ensure_staging_capacity(uint64_t min_bytes);
    VoidResult flush_upload_batch();
    Result<uint64_t> reserve_upload_batch_space(uint64_t needed_bytes, uint64_t alignment = 512ull);
    VoidResult submit_upload_immediate(const std::function<void(ID3D12GraphicsCommandList4*)>& record_fn);

    BufferSlot* lookup_buffer(BufferHandle handle) noexcept;
    const BufferSlot* lookup_buffer(BufferHandle handle) const noexcept;
    TextureSlot* lookup_texture(TextureHandle handle) noexcept;
    const TextureSlot* lookup_texture(TextureHandle handle) const noexcept;
    PipelineSlot* lookup_pipeline(PipelineHandle handle) noexcept;
    const PipelineSlot* lookup_pipeline(PipelineHandle handle) const noexcept;
    AccelerationStructureSlot* lookup_as(AccelerationStructureHandle handle) noexcept;
    const AccelerationStructureSlot* lookup_as(AccelerationStructureHandle handle) const noexcept;
    QueryPoolSlot* lookup_query_pool(QueryPoolHandle handle) noexcept;
    const QueryPoolSlot* lookup_query_pool(QueryPoolHandle handle) const noexcept;
};

} // namespace slw::rhi::d3d12
