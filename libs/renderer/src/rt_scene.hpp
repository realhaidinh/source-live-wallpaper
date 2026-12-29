#pragma once

#include "slw/core/error.hpp"
#include "slw/rhi/vulkan/vk_device.hpp"

#include <glm/gtc/quaternion.hpp>
#include <glm/mat4x4.hpp>
#include <glm/vec3.hpp>
#include <volk.h>

#include <array>
#include <cstdint>
#include <filesystem>
#include <span>
#include <unordered_map>
#include <vector>

namespace slw::renderer {

namespace rt_detail {

inline constexpr uint32_t k_rt_class_world = 0u;
inline constexpr uint32_t k_rt_class_rigid_prop = 1u;
inline constexpr uint32_t k_rt_class_skinned_prop = 2u;
inline constexpr uint32_t k_rt_class_sky3d_world = 3u;
inline constexpr uint32_t k_rt_class_sky3d_prop = 4u;

inline constexpr uint32_t k_rt_geom_flag_index_u16 = 1u << 0u;
inline constexpr uint32_t k_rt_geom_flag_alpha_test = 1u << 1u;

inline constexpr uint32_t k_rt_inst_flag_dynamic = 1u << 0u;

inline constexpr uint32_t k_rt_mask_static = 0x01u;
inline constexpr uint32_t k_rt_mask_dynamic = 0x02u;
inline constexpr uint32_t k_rt_mask_all = 0xFFu;

// 16 bytes exact (matches RtInstanceMeta in shaders/common/types.hlsli)
struct RtInstanceMetaGpu {
    uint32_t geom_base = 0u;
    uint32_t geom_class = 0u;
    uint32_t extra_index = 0u;
    uint32_t flags = 0u;
};
static_assert(sizeof(RtInstanceMetaGpu) == 16);

[[nodiscard]] inline RtInstanceMetaGpu make_rt_instance_meta(uint32_t geom_base, uint32_t geom_class,
                                                             uint32_t extra_index, bool is_dynamic) noexcept {
    return RtInstanceMetaGpu{
        geom_base,
        geom_class,
        extra_index,
        is_dynamic ? k_rt_inst_flag_dynamic : 0u,
    };
}

// 64 bytes exact (matches RtGeometryMeta in shaders/common/types.hlsli)
struct RtGeometryMetaGpu {
    uint32_t first_index = 0u;
    uint32_t vertex_offset = 0u;
    uint32_t base_tex_index = 0u;
    uint32_t base_tex2_index = 0u;
    uint32_t lightmap_or_light_entry = 0u;
    uint32_t mat_flags = 0u;
    uint32_t flags = 0u; // bit 0 = 16-bit index, bit 1 = alpha-test
    float alpha_test_ref = 0.5f;
    glm::vec4 tint_and_alpha{ 1.0f, 1.0f, 1.0f, 1.0f };
    glm::vec4 self_illum_tint{ 1.0f, 1.0f, 1.0f, 0.0f };
};
static_assert(sizeof(RtGeometryMetaGpu) == 64);

[[nodiscard]] inline VkGeometryFlagsKHR make_rt_geometry_flags(bool alpha_test) noexcept {
    return alpha_test ? VkGeometryFlagsKHR{ 0u } : VK_GEOMETRY_OPAQUE_BIT_KHR;
}

[[nodiscard]] inline RtGeometryMetaGpu pack_rt_geometry_meta(uint32_t first_index, uint32_t vertex_offset,
                                                             uint32_t base_tex_index, VkIndexType index_type,
                                                             bool alpha_test, uint32_t base_tex2_index = 0u,
                                                             uint32_t lightmap_or_light_entry = 0u,
                                                             uint32_t mat_flags = 0u, float alpha_test_ref = 0.5f,
                                                             glm::vec4 tint_and_alpha = glm::vec4(1.0f),
                                                             glm::vec4 self_illum_tint = glm::vec4(1.0f, 1.0f, 1.0f,
                                                                                                   0.0f)) noexcept {
    uint32_t flags = 0u;
    if (index_type == VK_INDEX_TYPE_UINT16) flags |= k_rt_geom_flag_index_u16;
    if (alpha_test) flags |= k_rt_geom_flag_alpha_test;
    return RtGeometryMetaGpu{
        first_index, vertex_offset, base_tex_index, base_tex2_index, lightmap_or_light_entry,
        mat_flags,   flags,         alpha_test_ref, tint_and_alpha,  self_illum_tint,
    };
}

[[nodiscard]] inline VkMemoryBarrier2 make_tlas_to_rt_shader_barrier() noexcept {
    VkMemoryBarrier2 barrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
    barrier.srcStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
    barrier.srcAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
    barrier.dstStageMask = VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR;
    barrier.dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR;
    return barrier;
}

[[nodiscard]] inline VkTransformMatrixKHR build_tlas_transform(const glm::vec3& pos, const glm::quat& rot) noexcept {
    const glm::mat3 r = glm::mat3_cast(rot);
    VkTransformMatrixKHR out{};
    // glm::mat3 is column-major (r[col][row]); VkTransformMatrixKHR is row-major 3x4.
    out.matrix[0][0] = r[0][0];
    out.matrix[0][1] = r[1][0];
    out.matrix[0][2] = r[2][0];
    out.matrix[0][3] = pos.x;

    out.matrix[1][0] = r[0][1];
    out.matrix[1][1] = r[1][1];
    out.matrix[1][2] = r[2][1];
    out.matrix[1][3] = pos.y;

    out.matrix[2][0] = r[0][2];
    out.matrix[2][1] = r[1][2];
    out.matrix[2][2] = r[2][2];
    out.matrix[2][3] = pos.z;
    return out;
}

[[nodiscard]] inline VkTransformMatrixKHR build_tlas_transform(const glm::mat4& m) noexcept {
    VkTransformMatrixKHR out{};
    // glm::mat4 is column-major (m[col][row]); VkTransformMatrixKHR is row-major 3x4.
    for (int row = 0; row < 3; ++row) {
        for (int col = 0; col < 4; ++col) {
            out.matrix[row][col] = m[col][row];
        }
    }
    return out;
}

[[nodiscard]] inline VkAccelerationStructureBuildRangeInfoKHR
compute_as_range_info(uint32_t first_index, uint32_t index_count, uint32_t vertex_offset,
                      VkIndexType index_type) noexcept {
    const uint32_t index_stride = (index_type == VK_INDEX_TYPE_UINT16) ? 2u : 4u;
    VkAccelerationStructureBuildRangeInfoKHR range{};
    range.primitiveCount = index_count / 3u;
    range.primitiveOffset = first_index * index_stride;
    range.firstVertex = vertex_offset;
    range.transformOffset = 0u;
    return range;
}

[[nodiscard]] inline bool should_rebuild_skinned_blas(uint64_t prev_topology_hash,
                                                      uint64_t curr_topology_hash) noexcept {
    return prev_topology_hash == 0u || prev_topology_hash != curr_topology_hash;
}

[[nodiscard]] inline uint64_t align_up(uint64_t value, uint64_t alignment) noexcept {
    if (alignment <= 1u) return value;
    return (value + alignment - 1u) & ~(alignment - 1u);
}

[[nodiscard]] inline std::pair<uint32_t, uint32_t> compute_half_res_extent(uint32_t width, uint32_t height) noexcept {
    return { width > 1u ? ((width + 1u) / 2u) : 1u, height > 1u ? ((height + 1u) / 2u) : 1u };
}

[[nodiscard]] inline VkMemoryBarrier2 make_skin_to_blas_barrier() noexcept {
    VkMemoryBarrier2 barrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
    barrier.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    barrier.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    barrier.dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
    // vertexData build input reads require SHADER_READ_BIT; AS update reads require ACCELERATION_STRUCTURE_READ_BIT_KHR.
    barrier.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR;
    return barrier;
}

[[nodiscard]] inline bool is_body_group_batch_active(uint32_t body_part_index, uint32_t sub_model_index,
                                                     uint32_t body_part_base, uint32_t body_part_model_count,
                                                     uint32_t body_group) noexcept {
    if (body_part_index == UINT32_MAX || body_part_model_count <= 1u || body_part_base == 0u) {
        return true;
    }
    const uint32_t selected = (body_group / body_part_base) % body_part_model_count;
    return selected == sub_model_index;
}

[[nodiscard]] inline bool append_rebased_skinned_indices(std::span<const uint32_t> src_indices, uint32_t first_index,
                                                         uint32_t index_count, uint32_t min_vertex,
                                                         uint32_t vertex_count, std::vector<uint32_t>& dst) {
    if (index_count < 3u || first_index >= src_indices.size()) return false;
    if (static_cast<size_t>(index_count) > src_indices.size() - first_index) return false;
    const size_t start_size = dst.size();
    dst.reserve(start_size + index_count);
    for (uint32_t k = 0u; k < index_count; ++k) {
        const uint32_t v = src_indices[first_index + k];
        if (v < min_vertex || v >= vertex_count) {
            dst.resize(start_size);
            return false;
        }
        dst.push_back(v - min_vertex);
    }
    return true;
}

    // Deduplicates rigid prop BLASes strictly by geometry + alpha-test flag (per-instance material/lighting lives in RtGeometryMeta).
    struct RigidPropBlasKey {
        uint32_t first_index = 0u;
        uint32_t index_count = 0u;
        uint32_t vertex_offset = 0u;
        bool alpha_test = false;
        bool operator==(const RigidPropBlasKey&) const noexcept = default;
    };

    struct RigidPropBlasKeyHash {
        size_t operator()(const RigidPropBlasKey& k) const noexcept {
            uint64_t h = static_cast<uint64_t>(k.first_index) * 0x9E3779B97F4A7C15ull;
            h ^= static_cast<uint64_t>(k.index_count) * 0xBF58476D1CE4E5B9ull;
            h ^= static_cast<uint64_t>(k.vertex_offset) * 0x94D049BB133111EBull;
            h ^= k.alpha_test ? 0xA5A5A5A5A5A5A5A5ull : 0ull;
            return static_cast<size_t>(h ^ (h >> 32u));
        }
    };

} // namespace rt_detail

struct RtMaterialDesc {
    uint32_t base_tex_index = 0u;
    uint32_t base_tex2_index = 0u;
    uint32_t lightmap_or_light_entry = 0u;
    uint32_t mat_flags = 0u;
    float alpha_test_ref = 0.5f;
    glm::vec4 tint_and_alpha{ 1.0f, 1.0f, 1.0f, 1.0f };
    glm::vec4 self_illum_tint{ 1.0f, 1.0f, 1.0f, 0.0f };
    bool alpha_test = false;
};

struct RtBatchRange {
    uint32_t first_index = 0u;
    uint32_t index_count = 0u;
    uint32_t vertex_offset = 0u;
    RtMaterialDesc mat{};
};

struct RtDynamicBrushInput {
    uint32_t entity_id = 0u;
    std::vector<RtBatchRange> batches;
};

struct RtRigidPropInstanceInput {
    uint32_t entity_id = UINT32_MAX; // UINT32_MAX = static prop, otherwise dynamic prop entity_id
    glm::vec3 model_pos{ 0.0f };
    glm::quat model_quat{ 1.0f, 0.0f, 0.0f, 0.0f };
    RtBatchRange batch{};
    uint32_t body_part_index = UINT32_MAX;
    uint32_t sub_model_index = 0u;
    uint32_t body_part_base = 1u;
    uint32_t body_part_model_count = 1u;
};

struct RtSkinnedSubBatch {
    uint32_t first_index = 0u;
    uint32_t index_count = 0u;
    uint32_t vertex_offset = 0u;
    RtMaterialDesc mat{};
    uint32_t body_part_index = UINT32_MAX;
    uint32_t sub_model_index = 0u;
    uint32_t body_part_base = 1u;
    uint32_t body_part_model_count = 1u;
};

namespace rt_detail {
[[nodiscard]] inline std::vector<RtSkinnedSubBatch>
filter_valid_skinned_batches(std::span<const RtSkinnedSubBatch> src) {
    std::vector<RtSkinnedSubBatch> out;
    out.reserve(src.size());
    for (const auto& b : src) {
        if (b.index_count >= 3u) out.push_back(b);
    }
    return out;
}
} // namespace rt_detail

struct RtSkinnedEntityInput {
    uint32_t entity_id = 0u;
    uint32_t src_vertex_offset = 0u;
    uint32_t vertex_count = 0u;
    std::vector<RtSkinnedSubBatch> batches; // first_index indexes into local_indices; vertex_offset ignored
    std::vector<uint32_t> local_indices;    // 0-based vertex indices in [0, vertex_count)
};

struct RtStaticSceneInput {
    rhi::BufferHandle world_vb{};
    rhi::BufferHandle world_ib{};
    uint32_t world_vertex_count = 0u;
    VkIndexType world_index_type = VK_INDEX_TYPE_UINT32;
    std::vector<RtBatchRange> static_world_batches;
    std::vector<RtDynamicBrushInput> dynamic_brushes;

    rhi::BufferHandle prop_vb{};
    rhi::BufferHandle prop_ib{};
    uint32_t prop_vertex_count = 0u;
    VkIndexType prop_index_type = VK_INDEX_TYPE_UINT32;
    std::vector<RtRigidPropInstanceInput> rigid_props;

    rhi::BufferHandle skinned_vb{};
    uint32_t skinned_vertex_count = 0u;
    std::vector<RtSkinnedEntityInput> skinned_entities;

    // Optional static 3D skybox geometry (built into static TLAS slot 3)
    std::vector<RtBatchRange> sky3d_world_batches;
    std::vector<RtRigidPropInstanceInput> sky3d_rigid_props;
};

struct RtDynamicBrushFrameState {
    uint32_t entity_id = 0u;
    glm::mat4 model_matrix{ 1.0f };
    bool visible = true;
};

struct RtDynamicPropFrameState {
    uint32_t entity_id = 0u;
    glm::vec3 model_pos{ 0.0f };
    glm::quat model_quat{ 1.0f, 0.0f, 0.0f, 0.0f };
    uint32_t body_group = 0u;
    bool visible = true;
};

struct RtSkinnedFrameState {
    uint32_t entity_id = 0u;
    glm::vec3 model_pos{ 0.0f };
    glm::quat model_quat{ 1.0f, 0.0f, 0.0f, 0.0f };
    uint32_t bone_offset = 0u;
    uint32_t body_group = 0u;
    bool visible = true;
};

struct RtFrameUpdateInput {
    std::span<const RtDynamicBrushFrameState> dynamic_brushes;
    std::span<const RtDynamicPropFrameState> dynamic_props;
    std::span<const RtSkinnedFrameState> skinned_entities;
};

// Manages Vulkan ray-query acceleration structures (static BLASes, 3-slot dynamic skinned BLASes
// with compute skinning, and 3-slot ring-buffered TLAS) for inline RT contact shadows.
class RtScene {
public:
    RtScene() = default;
    ~RtScene();

    RtScene(const RtScene&) = delete;
    RtScene& operator=(const RtScene&) = delete;

    [[nodiscard]] VoidResult initialize(rhi::vk::VkDeviceContext& rhi, const std::filesystem::path& shader_dir);
    void shutdown();

    [[nodiscard]] VoidResult build_static(const RtStaticSceneInput& input);
    void unload_scene();

    [[nodiscard]] bool has_valid_tlas() const noexcept { return m_has_valid_tlas; }
    [[nodiscard]] bool has_sky3d_tlas() const noexcept { return m_has_sky3d_tlas; }

    // Records rt_skin_cs, dynamic skinned BLAS builds/refits, TLAS build, and Sync2 barriers.
    // Returns false if no valid TLAS instances were built for this frame.
    [[nodiscard]] bool record_frame_update(VkCommandBuffer cmd, uint32_t ring_slot, const RtFrameUpdateInput& input);

private:
    static constexpr uint32_t k_ring_slots = rhi::vk::k_rt_ring_slots;

    struct DynamicBrushBlas {
        uint32_t entity_id = 0u;
        rhi::AccelerationStructureHandle blas{};
        VkDeviceAddress address = 0;
        uint32_t instance_meta_index = 0u;
    };

    struct DynamicRigidPropRef {
        uint32_t entity_id = 0u;
        VkDeviceAddress blas_address = 0;
        uint32_t instance_meta_index = 0u;
        uint32_t body_part_index = UINT32_MAX;
        uint32_t sub_model_index = 0u;
        uint32_t body_part_base = 1u;
        uint32_t body_part_model_count = 1u;
    };

    struct SkinnedEntityRt {
        uint32_t entity_id = 0u;
        uint32_t src_vertex_offset = 0u;
        uint32_t dst_vertex_offset = 0u;
        uint32_t vertex_count = 0u;
        uint32_t instance_meta_index = 0u;
        std::vector<RtSkinnedSubBatch> batches;
        std::array<rhi::AccelerationStructureHandle, k_ring_slots> blas{};
        std::array<VkDeviceAddress, k_ring_slots> blas_address{};
        std::array<uint64_t, k_ring_slots> built_topo_hash{};
        uint64_t build_scratch_size = 0u;
        uint64_t update_scratch_size = 0u;
    };

    rhi::vk::VkDeviceContext* m_rhi = nullptr;
    rhi::PipelineHandle m_rt_skin_pipe{};
    VkPipeline m_vk_rt_skin_pipe = VK_NULL_HANDLE;

    // Static BLASes (built once per scene)
    rhi::AccelerationStructureHandle m_static_world_blas{};
    std::vector<rhi::AccelerationStructureHandle> m_rigid_prop_blases;
    std::vector<DynamicBrushBlas> m_dynamic_brush_blases;
    std::unordered_map<uint32_t, size_t> m_dynamic_brush_lookup;
    std::vector<DynamicRigidPropRef> m_dynamic_rigid_props;
    std::unordered_map<uint32_t, std::vector<DynamicRigidPropRef>> m_dynamic_prop_lookup;

    // Precomputed static TLAS instances (world + static rigid props)
    std::vector<VkAccelerationStructureInstanceKHR> m_static_instances;

    // Skinned character RT state (3-slot ring buffered)
    rhi::BufferHandle m_skinned_rt_ib{};
    VkDeviceAddress m_skinned_ib_addr = 0;
    uint32_t m_total_rt_skinned_vertices = 0u;
    std::array<rhi::BufferHandle, k_ring_slots> m_skinned_rt_pos_buffers{};
    std::array<VkDeviceAddress, k_ring_slots> m_skinned_rt_pos_addrs{};
    std::vector<SkinnedEntityRt> m_skinned_entities;
    std::unordered_map<uint32_t, size_t> m_skinned_lookup;

    // 3-slot ring-buffered TLAS + instance + scratch buffers
    uint32_t m_max_tlas_instances = 0u;
    std::array<rhi::AccelerationStructureHandle, k_ring_slots> m_tlas{};
    std::array<rhi::BufferHandle, k_ring_slots> m_tlas_instance_buffers{};
    std::array<VkAccelerationStructureInstanceKHR*, k_ring_slots> m_tlas_instance_mapped{};
    std::array<VkDeviceAddress, k_ring_slots> m_tlas_instance_addrs{};
    std::array<rhi::BufferHandle, k_ring_slots> m_scratch_buffers{};
    std::array<VkDeviceAddress, k_ring_slots> m_scratch_addrs{};
    uint64_t m_scratch_buffer_size = 0u;

    // Reusable per-frame scratch vectors (zero per-frame heap allocations)
    std::vector<VkAccelerationStructureGeometryKHR> m_scratch_geoms;
    std::vector<VkAccelerationStructureBuildRangeInfoKHR> m_scratch_ranges;
    std::vector<VkAccelerationStructureInstanceKHR> m_scratch_instances;

    // Static 3D skybox BLAS/TLAS (bound at g_tlas[3])
    rhi::AccelerationStructureHandle m_sky3d_world_blas{};
    rhi::AccelerationStructureHandle m_sky3d_tlas{};
    rhi::BufferHandle m_sky3d_instance_buffer{};

    // GPU hit-shading metadata buffers (Set 0 bindings 27..28)
    rhi::BufferHandle m_instance_meta_buffer{};
    rhi::BufferHandle m_geometry_meta_buffer{};

    bool m_has_valid_tlas = false;
    bool m_has_sky3d_tlas = false;
};

} // namespace slw::renderer
