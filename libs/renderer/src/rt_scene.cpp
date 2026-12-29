#include "rt_scene.hpp"

#include "slw/core/hash.hpp"
#include "slw/core/log.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>

namespace slw::renderer {

namespace {

// 32 bytes (matches RtSkinPushConstants in shaders/common/types.hlsli)
struct RtSkinPushConstantsGpu {
    uint32_t src_vertex_offset = 0u;
    uint32_t dst_vertex_offset = 0u;
    uint32_t vertex_count = 0u;
    uint32_t bone_offset = 0u;
    uint32_t ring_slot = 0u;
    uint32_t pad0 = 0u;
    uint32_t pad1 = 0u;
    uint32_t pad2 = 0u;
};
static_assert(sizeof(RtSkinPushConstantsGpu) == 32);

constexpr uint32_t k_gpu_world_vertex_stride = 32u;
constexpr uint32_t k_gpu_prop_vertex_stride = 28u;
constexpr uint32_t k_rt_skinned_pos_stride = 12u;

VkTransformMatrixKHR identity_tlas_transform() noexcept {
    VkTransformMatrixKHR m{};
    m.matrix[0][0] = 1.0f;
    m.matrix[1][1] = 1.0f;
    m.matrix[2][2] = 1.0f;
    return m;
}

bool is_sub_batch_active(const RtSkinnedSubBatch& b, uint32_t body_group) noexcept {
    return rt_detail::is_body_group_batch_active(b.body_part_index, b.sub_model_index, b.body_part_base,
                                                 b.body_part_model_count, body_group);
}

} // namespace

RtScene::~RtScene() {
    shutdown();
}

VoidResult RtScene::initialize(rhi::vk::VkDeviceContext& rhi, const std::filesystem::path& shader_dir) {
    m_rhi = &rhi;
    if (!rhi.supports_ray_query() && !rhi.supports_ray_tracing()) {
        return {};
    }

    auto spv = rhi::vk::load_spirv_file(shader_dir / "rt_skin_cs.spv");
    if (!spv) {
        return std::unexpected(spv.error());
    }
    rhi::ComputePipelineDesc cdesc{};
    cdesc.compute_spirv = *spv;
    cdesc.debug_name = "rt_skin_cs";
    auto pipe = rhi.create_compute_pipeline(cdesc);
    if (!pipe) {
        return std::unexpected(pipe.error());
    }
    m_rt_skin_pipe = *pipe;
    m_vk_rt_skin_pipe = rhi.get_vk_pipeline(m_rt_skin_pipe);
    return {};
}

void RtScene::shutdown() {
    unload_scene();
    if (m_rhi && m_rt_skin_pipe.is_valid()) {
        m_rhi->destroy_pipeline(m_rt_skin_pipe);
        m_rt_skin_pipe = {};
        m_vk_rt_skin_pipe = VK_NULL_HANDLE;
    }
    m_rhi = nullptr;
}

void RtScene::unload_scene() {
    m_has_valid_tlas = false;
    m_has_sky3d_tlas = false;
    if (!m_rhi) {
        return;
    }

    if (m_sky3d_tlas.is_valid()) {
        m_rhi->destroy_acceleration_structure(m_sky3d_tlas);
        m_sky3d_tlas = {};
    }
    if (m_sky3d_world_blas.is_valid()) {
        m_rhi->destroy_acceleration_structure(m_sky3d_world_blas);
        m_sky3d_world_blas = {};
    }
    if (m_sky3d_instance_buffer.is_valid()) {
        m_rhi->destroy_buffer(m_sky3d_instance_buffer);
        m_sky3d_instance_buffer = {};
    }
    if (m_instance_meta_buffer.is_valid()) {
        m_rhi->destroy_buffer(m_instance_meta_buffer);
        m_instance_meta_buffer = {};
    }
    if (m_geometry_meta_buffer.is_valid()) {
        m_rhi->destroy_buffer(m_geometry_meta_buffer);
        m_geometry_meta_buffer = {};
    }

    if (m_static_world_blas.is_valid()) {
        m_rhi->destroy_acceleration_structure(m_static_world_blas);
        m_static_world_blas = {};
    }
    for (auto h : m_rigid_prop_blases) {
        if (h.is_valid()) m_rhi->destroy_acceleration_structure(h);
    }
    m_rigid_prop_blases.clear();

    for (auto& db : m_dynamic_brush_blases) {
        if (db.blas.is_valid()) m_rhi->destroy_acceleration_structure(db.blas);
    }
    m_dynamic_brush_blases.clear();
    m_dynamic_brush_lookup.clear();
    m_dynamic_rigid_props.clear();
    m_dynamic_prop_lookup.clear();
    m_static_instances.clear();

    for (auto& se : m_skinned_entities) {
        for (uint32_t s = 0; s < k_ring_slots; ++s) {
            if (se.blas[s].is_valid()) {
                m_rhi->destroy_acceleration_structure(se.blas[s]);
            }
        }
    }
    m_skinned_entities.clear();
    m_skinned_lookup.clear();

    for (uint32_t s = 0; s < k_ring_slots; ++s) {
        if (m_skinned_rt_pos_buffers[s].is_valid()) {
            m_rhi->destroy_buffer(m_skinned_rt_pos_buffers[s]);
            m_skinned_rt_pos_buffers[s] = {};
            m_skinned_rt_pos_addrs[s] = 0;
        }
        if (m_tlas[s].is_valid()) {
            m_rhi->destroy_acceleration_structure(m_tlas[s]);
            m_tlas[s] = {};
        }
        if (m_tlas_instance_buffers[s].is_valid()) {
            m_rhi->destroy_buffer(m_tlas_instance_buffers[s]);
            m_tlas_instance_buffers[s] = {};
            m_tlas_instance_mapped[s] = nullptr;
            m_tlas_instance_addrs[s] = 0;
        }
        if (m_scratch_buffers[s].is_valid()) {
            m_rhi->destroy_buffer(m_scratch_buffers[s]);
            m_scratch_buffers[s] = {};
            m_scratch_addrs[s] = 0;
        }
    }

    if (m_skinned_rt_ib.is_valid()) {
        m_rhi->destroy_buffer(m_skinned_rt_ib);
        m_skinned_rt_ib = {};
    }
    m_skinned_ib_addr = 0;
    m_total_rt_skinned_vertices = 0u;
    m_max_tlas_instances = 0u;
    m_scratch_buffer_size = 0u;
}

VoidResult RtScene::build_static(const RtStaticSceneInput& input) {
    const auto load_start = std::chrono::steady_clock::now();
    unload_scene();
    if (!m_rhi || (!m_rhi->supports_ray_query() && !m_rhi->supports_ray_tracing())) {
        return {};
    }

    const VkDevice device = m_rhi->raw_device();
    const uint64_t scratch_align = m_rhi->min_as_scratch_alignment();

    std::vector<rt_detail::RtInstanceMetaGpu> instance_metas;
    std::vector<rt_detail::RtGeometryMetaGpu> geometry_metas;

    // Independent static BLASes share one bounded temporary allocation, with
    // disjoint scratch ranges within each batch so the GPU can build them together.
    constexpr uint64_t k_static_scratch_budget = 32u * 1024u * 1024u;
    struct PendingBlasBuild {
        rhi::AccelerationStructureHandle handle{};
        std::vector<VkAccelerationStructureGeometryKHR> geoms;
        std::vector<VkAccelerationStructureBuildRangeInfoKHR> ranges;
        uint64_t scratch_size = 0u;
    };
    std::vector<PendingBlasBuild> pending_builds;
    uint64_t max_static_scratch = 0u;
    uint64_t static_scratch_bytes = 0u;
    double static_blas_ms = 0.0;

    auto enqueue_static_blas = [&](VkDeviceAddress vb_addr, uint32_t vb_stride, uint32_t max_vertex,
                                   VkDeviceAddress ib_addr, VkIndexType index_type,
                                   std::span<const RtBatchRange> batches, uint32_t& out_geom_base,
                                   std::string_view debug_name) -> Result<rhi::AccelerationStructureHandle> {
        std::vector<VkAccelerationStructureGeometryKHR> geoms;
        std::vector<VkAccelerationStructureBuildRangeInfoKHR> ranges;
        std::vector<uint32_t> max_prims;
        geoms.reserve(batches.size());
        ranges.reserve(batches.size());
        max_prims.reserve(batches.size());

        out_geom_base = static_cast<uint32_t>(geometry_metas.size());
        for (const auto& b : batches) {
            if (b.index_count < 3u) continue;
            VkAccelerationStructureGeometryKHR g{ VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR };
            g.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
            g.flags = rt_detail::make_rt_geometry_flags(b.mat.alpha_test);
            g.geometry.triangles.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
            g.geometry.triangles.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
            g.geometry.triangles.vertexData.deviceAddress = vb_addr;
            g.geometry.triangles.vertexStride = vb_stride;
            g.geometry.triangles.maxVertex = max_vertex;
            g.geometry.triangles.indexType = index_type;
            g.geometry.triangles.indexData.deviceAddress = ib_addr;
            geoms.push_back(g);

            const auto range =
                rt_detail::compute_as_range_info(b.first_index, b.index_count, b.vertex_offset, index_type);
            ranges.push_back(range);
            max_prims.push_back(range.primitiveCount);
            geometry_metas.push_back(rt_detail::pack_rt_geometry_meta(
                b.first_index, b.vertex_offset, b.mat.base_tex_index, index_type, b.mat.alpha_test,
                b.mat.base_tex2_index, b.mat.lightmap_or_light_entry, b.mat.mat_flags, b.mat.alpha_test_ref,
                b.mat.tint_and_alpha, b.mat.self_illum_tint));
        }
        if (geoms.empty()) {
            return rhi::AccelerationStructureHandle{};
        }

        VkAccelerationStructureBuildGeometryInfoKHR binfo{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR
        };
        binfo.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
        binfo.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
        binfo.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
        binfo.geometryCount = static_cast<uint32_t>(geoms.size());
        binfo.pGeometries = geoms.data();

        VkAccelerationStructureBuildSizesInfoKHR sizes{ VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR };
        vkGetAccelerationStructureBuildSizesKHR(device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &binfo,
                                                max_prims.data(), &sizes);

        auto as_res = m_rhi->create_acceleration_structure(VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
                                                           sizes.accelerationStructureSize, debug_name);
        if (!as_res) {
            return std::unexpected(as_res.error());
        }

        max_static_scratch = std::max(max_static_scratch, sizes.buildScratchSize);
        static_scratch_bytes += std::min(rt_detail::align_up(sizes.buildScratchSize, scratch_align),
                                         k_static_scratch_budget - static_scratch_bytes);
        pending_builds.push_back(PendingBlasBuild{
            .handle = *as_res,
            .geoms = std::move(geoms),
            .ranges = std::move(ranges),
            .scratch_size = sizes.buildScratchSize,
        });
        return *as_res;
    };

    // 1. Static world BLAS (opaque + alpha-test)
    if (!input.static_world_batches.empty() && input.world_vb.is_valid() && input.world_ib.is_valid() &&
        input.world_vertex_count > 0u) {
        const VkDeviceAddress wvb = m_rhi->get_buffer_device_address(input.world_vb);
        const VkDeviceAddress wib = m_rhi->get_buffer_device_address(input.world_ib);
        uint32_t geom_base = 0u;
        auto res =
            enqueue_static_blas(wvb, k_gpu_world_vertex_stride, input.world_vertex_count - 1u, wib,
                                input.world_index_type, input.static_world_batches, geom_base, "rt_static_world_blas");
        if (!res) {
            unload_scene();
            return std::unexpected(res.error());
        }
        m_static_world_blas = *res;
        if (m_static_world_blas.is_valid()) {
            const uint32_t inst_meta_idx = static_cast<uint32_t>(instance_metas.size());
            instance_metas.push_back(
                rt_detail::make_rt_instance_meta(geom_base, rt_detail::k_rt_class_world, 0u, false));
            VkAccelerationStructureInstanceKHR inst{};
            inst.transform = identity_tlas_transform();
            inst.instanceCustomIndex = inst_meta_idx & 0xFFFFFFu;
            inst.mask = rt_detail::k_rt_mask_static;
            inst.instanceShaderBindingTableRecordOffset = 0u; // World hit group
            inst.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
            inst.accelerationStructureReference = m_rhi->get_as_device_address(m_static_world_blas);
            m_static_instances.push_back(inst);
        }
    }

    // 2. Dynamic brush entity BLASes
    if (!input.dynamic_brushes.empty() && input.world_vb.is_valid() && input.world_ib.is_valid() &&
        input.world_vertex_count > 0u) {
        const VkDeviceAddress wvb = m_rhi->get_buffer_device_address(input.world_vb);
        const VkDeviceAddress wib = m_rhi->get_buffer_device_address(input.world_ib);
        for (const auto& db : input.dynamic_brushes) {
            uint32_t geom_base = 0u;
            auto res = enqueue_static_blas(wvb, k_gpu_world_vertex_stride, input.world_vertex_count - 1u, wib,
                                           input.world_index_type, db.batches, geom_base, "rt_dyn_brush_blas");
            if (!res) {
                unload_scene();
                return std::unexpected(res.error());
            }
            if (res->is_valid()) {
                const uint32_t inst_meta_idx = static_cast<uint32_t>(instance_metas.size());
                instance_metas.push_back(
                    rt_detail::make_rt_instance_meta(geom_base, rt_detail::k_rt_class_world, 0u, true));
                m_dynamic_brush_lookup[db.entity_id] = m_dynamic_brush_blases.size();
                m_dynamic_brush_blases.push_back(DynamicBrushBlas{
                    .entity_id = db.entity_id,
                    .blas = *res,
                    .address = m_rhi->get_as_device_address(*res),
                    .instance_meta_index = inst_meta_idx,
                });
            }
        }
    }

    // 3. Static & dynamic rigid prop BLASes (deduplicated strictly by geometry + alpha_test;
    // each instance gets its own RtGeometryMeta entry for per-instance material/lighting).
    std::unordered_map<rt_detail::RigidPropBlasKey, VkDeviceAddress, rt_detail::RigidPropBlasKeyHash> prop_blas_cache;

    auto add_rigid_prop = [&](const RtRigidPropInstanceInput& rp, uint32_t geom_class,
                              std::vector<VkAccelerationStructureInstanceKHR>& dst_static_instances,
                              bool allow_dynamic) -> VoidResult {
        if (rp.batch.index_count < 3u) return {};
        const VkDeviceAddress pvb = m_rhi->get_buffer_device_address(input.prop_vb);
        const VkDeviceAddress pib = m_rhi->get_buffer_device_address(input.prop_ib);
        const rt_detail::RigidPropBlasKey key{ rp.batch.first_index, rp.batch.index_count, rp.batch.vertex_offset,
                                               rp.batch.mat.alpha_test };
        VkDeviceAddress blas_addr = 0;
        uint32_t gbase = 0u;
        if (auto it = prop_blas_cache.find(key); it != prop_blas_cache.end()) {
            blas_addr = it->second;
            gbase = static_cast<uint32_t>(geometry_metas.size());
            geometry_metas.push_back(rt_detail::pack_rt_geometry_meta(
                rp.batch.first_index, rp.batch.vertex_offset, rp.batch.mat.base_tex_index, input.prop_index_type,
                rp.batch.mat.alpha_test, rp.batch.mat.base_tex2_index, rp.batch.mat.lightmap_or_light_entry,
                rp.batch.mat.mat_flags, rp.batch.mat.alpha_test_ref, rp.batch.mat.tint_and_alpha,
                rp.batch.mat.self_illum_tint));
        } else {
            const RtBatchRange single[1] = { rp.batch };
            auto res = enqueue_static_blas(pvb, k_gpu_prop_vertex_stride, input.prop_vertex_count - 1u, pib,
                                           input.prop_index_type, single, gbase, "rt_rigid_prop_blas");
            if (!res) return std::unexpected(res.error());
            if (res->is_valid()) {
                m_rigid_prop_blases.push_back(*res);
                blas_addr = m_rhi->get_as_device_address(*res);
            }
            prop_blas_cache.emplace(key, blas_addr);
        }
        if (blas_addr == 0) return {};

        const bool is_dynamic = allow_dynamic && rp.entity_id != UINT32_MAX;
        const uint32_t inst_meta_idx = static_cast<uint32_t>(instance_metas.size());
        instance_metas.push_back(rt_detail::make_rt_instance_meta(gbase, geom_class, 0u, is_dynamic));

        if (!is_dynamic) {
            VkAccelerationStructureInstanceKHR inst{};
            inst.transform = rt_detail::build_tlas_transform(rp.model_pos, rp.model_quat);
            inst.instanceCustomIndex = inst_meta_idx & 0xFFFFFFu;
            inst.mask = rt_detail::k_rt_mask_static;
            inst.instanceShaderBindingTableRecordOffset = 1u; // RigidProp hit group
            inst.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
            inst.accelerationStructureReference = blas_addr;
            dst_static_instances.push_back(inst);
        } else {
            const DynamicRigidPropRef ref{
                .entity_id = rp.entity_id,
                .blas_address = blas_addr,
                .instance_meta_index = inst_meta_idx,
                .body_part_index = rp.body_part_index,
                .sub_model_index = rp.sub_model_index,
                .body_part_base = rp.body_part_base,
                .body_part_model_count = rp.body_part_model_count,
            };
            m_dynamic_rigid_props.push_back(ref);
            m_dynamic_prop_lookup[rp.entity_id].push_back(ref);
        }
        return {};
    };

    if (!input.rigid_props.empty() && input.prop_vb.is_valid() && input.prop_ib.is_valid() &&
        input.prop_vertex_count > 0u) {
        for (const auto& rp : input.rigid_props) {
            if (auto r = add_rigid_prop(rp, rt_detail::k_rt_class_rigid_prop, m_static_instances, true); !r) {
                unload_scene();
                return std::unexpected(r.error());
            }
        }
    }

    // 3b. Optional static 3D skybox BLASes (world + rigid props)
    std::vector<VkAccelerationStructureInstanceKHR> sky3d_instances;
    if (!input.sky3d_world_batches.empty() && input.world_vb.is_valid() && input.world_ib.is_valid() &&
        input.world_vertex_count > 0u) {
        const VkDeviceAddress wvb = m_rhi->get_buffer_device_address(input.world_vb);
        const VkDeviceAddress wib = m_rhi->get_buffer_device_address(input.world_ib);
        uint32_t geom_base = 0u;
        auto res =
            enqueue_static_blas(wvb, k_gpu_world_vertex_stride, input.world_vertex_count - 1u, wib,
                                input.world_index_type, input.sky3d_world_batches, geom_base, "rt_sky3d_world_blas");
        if (!res) {
            unload_scene();
            return std::unexpected(res.error());
        }
        m_sky3d_world_blas = *res;
        if (m_sky3d_world_blas.is_valid()) {
            const uint32_t inst_meta_idx = static_cast<uint32_t>(instance_metas.size());
            instance_metas.push_back(
                rt_detail::make_rt_instance_meta(geom_base, rt_detail::k_rt_class_sky3d_world, 0u, false));
            VkAccelerationStructureInstanceKHR inst{};
            inst.transform = identity_tlas_transform();
            inst.instanceCustomIndex = inst_meta_idx & 0xFFFFFFu;
            inst.mask = rt_detail::k_rt_mask_static;
            inst.instanceShaderBindingTableRecordOffset = 0u; // World hit group
            inst.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
            inst.accelerationStructureReference = m_rhi->get_as_device_address(m_sky3d_world_blas);
            sky3d_instances.push_back(inst);
        }
    }
    if (!input.sky3d_rigid_props.empty() && input.prop_vb.is_valid() && input.prop_ib.is_valid() &&
        input.prop_vertex_count > 0u) {
        for (const auto& rp : input.sky3d_rigid_props) {
            if (auto r = add_rigid_prop(rp, rt_detail::k_rt_class_sky3d_prop, sky3d_instances, false); !r) {
                unload_scene();
                return std::unexpected(r.error());
            }
        }
    }

    // Execute all static BLAS builds in a single one-shot command buffer.
    if (!pending_builds.empty()) {
        const auto blas_start = std::chrono::steady_clock::now();
        rhi::BufferDesc scratch_desc{};
        const uint64_t scratch_capacity =
            std::max(static_scratch_bytes, rt_detail::align_up(max_static_scratch, scratch_align));
        scratch_desc.size_bytes = scratch_capacity + scratch_align;
        scratch_desc.usage = rhi::k_buffer_usage_storage | rhi::k_buffer_usage_device_address;
        scratch_desc.debug_name = "rt_static_blas_scratch";
        auto scratch_res = m_rhi->create_buffer(scratch_desc);
        if (!scratch_res) {
            unload_scene();
            return std::unexpected(scratch_res.error());
        }
        const VkDeviceAddress scratch_base =
            rt_detail::align_up(m_rhi->get_buffer_device_address(*scratch_res), scratch_align);

        auto submit_res = m_rhi->submit_one_shot([&](VkCommandBuffer cmd) {
            std::vector<VkAccelerationStructureBuildGeometryInfoKHR> infos;
            std::vector<const VkAccelerationStructureBuildRangeInfoKHR*> ranges;
            infos.reserve(pending_builds.size());
            ranges.reserve(pending_builds.size());
            size_t next_build = 0u;
            while (next_build < pending_builds.size()) {
                infos.clear();
                ranges.clear();
                uint64_t used_scratch = 0u;
                while (next_build < pending_builds.size()) {
                    const auto& pb = pending_builds[next_build];
                    const uint64_t bytes = rt_detail::align_up(pb.scratch_size, scratch_align);
                    if (bytes > scratch_capacity - used_scratch) break;
                    VkAccelerationStructureBuildGeometryInfoKHR binfo{
                        VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR
                    };
                    binfo.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
                    binfo.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
                    binfo.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
                    binfo.dstAccelerationStructure = m_rhi->get_vk_acceleration_structure(pb.handle);
                    binfo.geometryCount = static_cast<uint32_t>(pb.geoms.size());
                    binfo.pGeometries = pb.geoms.data();
                    binfo.scratchData.deviceAddress = scratch_base + used_scratch;
                    infos.push_back(binfo);
                    ranges.push_back(pb.ranges.data());
                    used_scratch += bytes;
                    ++next_build;
                }
                vkCmdBuildAccelerationStructuresKHR(cmd, static_cast<uint32_t>(infos.size()), infos.data(),
                                                    ranges.data());

                // Make the results visible and permit scratch reuse by the next batch.
                VkMemoryBarrier2 barrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
                barrier.srcStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
                barrier.srcAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
                barrier.dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
                barrier.dstAccessMask =
                    VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
                VkDependencyInfo dep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
                dep.memoryBarrierCount = 1u;
                dep.pMemoryBarriers = &barrier;
                vkCmdPipelineBarrier2(cmd, &dep);
            }
        });
        m_rhi->destroy_buffer(*scratch_res);
        if (!submit_res) {
            unload_scene();
            return std::unexpected(submit_res.error());
        }
        static_blas_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - blas_start).count();
    }

    // 3c. Build static 3D skybox TLAS (bound to g_tlas[3]) if 3D skybox geometry exists
    if (!sky3d_instances.empty()) {
        const uint32_t sky_inst_count = static_cast<uint32_t>(sky3d_instances.size());
        rhi::BufferDesc sky_idesc{};
        sky_idesc.size_bytes = static_cast<uint64_t>(sky_inst_count) * sizeof(VkAccelerationStructureInstanceKHR);
        sky_idesc.usage = rhi::k_buffer_usage_device_address | rhi::k_buffer_usage_accel_input;
        sky_idesc.host_visible = true;
        sky_idesc.debug_name = "rt_sky3d_tlas_instances";
        auto sky_ires = m_rhi->create_buffer(
            sky_idesc, std::as_bytes(std::span<const VkAccelerationStructureInstanceKHR>(sky3d_instances)));
        if (!sky_ires) {
            unload_scene();
            return std::unexpected(sky_ires.error());
        }
        m_sky3d_instance_buffer = *sky_ires;

        VkAccelerationStructureGeometryKHR sky_geom{ VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR };
        sky_geom.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
        sky_geom.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
        sky_geom.geometry.instances.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
        sky_geom.geometry.instances.arrayOfPointers = VK_FALSE;
        sky_geom.geometry.instances.data.deviceAddress = m_rhi->get_buffer_device_address(m_sky3d_instance_buffer);

        VkAccelerationStructureBuildGeometryInfoKHR sky_binfo{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR
        };
        sky_binfo.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
        sky_binfo.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
        sky_binfo.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
        sky_binfo.geometryCount = 1u;
        sky_binfo.pGeometries = &sky_geom;

        VkAccelerationStructureBuildSizesInfoKHR sky_sizes{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR
        };
        vkGetAccelerationStructureBuildSizesKHR(device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &sky_binfo,
                                                &sky_inst_count, &sky_sizes);

        auto sky_tlas_res = m_rhi->create_acceleration_structure(VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
                                                                 sky_sizes.accelerationStructureSize, "rt_sky3d_tlas");
        if (!sky_tlas_res) {
            unload_scene();
            return std::unexpected(sky_tlas_res.error());
        }
        m_sky3d_tlas = *sky_tlas_res;

        rhi::BufferDesc sky_sdesc{};
        sky_sdesc.size_bytes = rt_detail::align_up(sky_sizes.buildScratchSize, scratch_align) + scratch_align;
        sky_sdesc.usage = rhi::k_buffer_usage_storage | rhi::k_buffer_usage_device_address;
        sky_sdesc.debug_name = "rt_sky3d_tlas_scratch";
        auto sky_sres = m_rhi->create_buffer(sky_sdesc);
        if (!sky_sres) {
            unload_scene();
            return std::unexpected(sky_sres.error());
        }
        const VkDeviceAddress sky_scratch =
            rt_detail::align_up(m_rhi->get_buffer_device_address(*sky_sres), scratch_align);

        auto sky_sub = m_rhi->submit_one_shot([&](VkCommandBuffer cmd) {
            sky_binfo.dstAccelerationStructure = m_rhi->get_vk_acceleration_structure(m_sky3d_tlas);
            sky_binfo.scratchData.deviceAddress = sky_scratch;
            VkAccelerationStructureBuildRangeInfoKHR sky_range{};
            sky_range.primitiveCount = sky_inst_count;
            const VkAccelerationStructureBuildRangeInfoKHR* p_range = &sky_range;
            vkCmdBuildAccelerationStructuresKHR(cmd, 1u, &sky_binfo, &p_range);
        });
        m_rhi->destroy_buffer(*sky_sres);
        if (!sky_sub) {
            unload_scene();
            return std::unexpected(sky_sub.error());
        }
        m_rhi->bind_global_tlas(3u, m_sky3d_tlas);
        m_has_sky3d_tlas = true;
    }

    // 4. Allocate 3-slot ring buffers & dynamic BLASes for animated skinned characters
    uint64_t total_skinned_scratch_per_frame = 0u;
    if (!input.skinned_entities.empty() && input.skinned_vb.is_valid() && input.skinned_vertex_count > 0u) {
        std::vector<uint32_t> merged_skinned_indices;
        uint32_t dst_cursor = 0u;
        for (const auto& se : input.skinned_entities) {
            if (se.vertex_count == 0u || se.batches.empty() || se.local_indices.empty()) continue;
            const uint32_t idx_base = static_cast<uint32_t>(merged_skinned_indices.size());
            merged_skinned_indices.insert(merged_skinned_indices.end(), se.local_indices.begin(),
                                          se.local_indices.end());

            auto valid_batches = rt_detail::filter_valid_skinned_batches(se.batches);
            if (valid_batches.empty()) continue;

            SkinnedEntityRt entry{};
            entry.entity_id = se.entity_id;
            entry.src_vertex_offset = se.src_vertex_offset;
            entry.dst_vertex_offset = dst_cursor;
            entry.vertex_count = se.vertex_count;
            const uint32_t skinned_geom_base = static_cast<uint32_t>(geometry_metas.size());
            entry.instance_meta_index = static_cast<uint32_t>(instance_metas.size());
            instance_metas.push_back(rt_detail::make_rt_instance_meta(
                skinned_geom_base, rt_detail::k_rt_class_skinned_prop, se.src_vertex_offset, true));
            entry.batches = std::move(valid_batches);
            for (auto& b : entry.batches) {
                b.first_index += idx_base;
                b.vertex_offset = dst_cursor;
                geometry_metas.push_back(rt_detail::pack_rt_geometry_meta(
                    b.first_index, se.src_vertex_offset, b.mat.base_tex_index, VK_INDEX_TYPE_UINT32, b.mat.alpha_test,
                    b.mat.base_tex2_index, b.mat.lightmap_or_light_entry, b.mat.mat_flags, b.mat.alpha_test_ref,
                    b.mat.tint_and_alpha, b.mat.self_illum_tint));
            }
            dst_cursor += se.vertex_count;
            m_skinned_lookup[se.entity_id] = m_skinned_entities.size();
            m_skinned_entities.push_back(std::move(entry));
        }
        m_total_rt_skinned_vertices = dst_cursor;

        if (m_total_rt_skinned_vertices > 0u && !merged_skinned_indices.empty()) {
            rhi::BufferDesc sib_desc{};
            sib_desc.size_bytes = static_cast<uint64_t>(merged_skinned_indices.size()) * sizeof(uint32_t);
            sib_desc.usage = rhi::k_buffer_usage_index | rhi::k_buffer_usage_storage |
                             rhi::k_buffer_usage_device_address | rhi::k_buffer_usage_accel_input;
            sib_desc.debug_name = "rt_skinned_ib";
            auto sib_res =
                m_rhi->create_buffer(sib_desc, std::as_bytes(std::span<const uint32_t>(merged_skinned_indices)));
            if (!sib_res) {
                unload_scene();
                return std::unexpected(sib_res.error());
            }
            m_skinned_rt_ib = *sib_res;
            m_skinned_ib_addr = m_rhi->get_buffer_device_address(m_skinned_rt_ib);

            const uint64_t pos_buf_bytes = static_cast<uint64_t>(m_total_rt_skinned_vertices) * k_rt_skinned_pos_stride;
            for (uint32_t s = 0; s < k_ring_slots; ++s) {
                rhi::BufferDesc bdesc{};
                bdesc.size_bytes = pos_buf_bytes;
                bdesc.usage =
                    rhi::k_buffer_usage_storage | rhi::k_buffer_usage_device_address | rhi::k_buffer_usage_accel_input;
                bdesc.debug_name = "rt_skinned_pos";
                auto bres = m_rhi->create_buffer(bdesc);
                if (!bres) {
                    unload_scene();
                    return std::unexpected(bres.error());
                }
                m_skinned_rt_pos_buffers[s] = *bres;
                m_skinned_rt_pos_addrs[s] = m_rhi->get_buffer_device_address(*bres);
            }
            m_rhi->bind_global_rt_skin_buffers(input.skinned_vb, m_skinned_rt_pos_buffers);

            // Size & allocate 3-slot dynamic BLASes for each skinned entity
            for (auto& se : m_skinned_entities) {
                std::vector<VkAccelerationStructureGeometryKHR> geoms;
                std::vector<uint32_t> max_prims;
                geoms.reserve(se.batches.size());
                max_prims.reserve(se.batches.size());
                for (const auto& b : se.batches) {
                    if (b.index_count < 3u) continue;
                    VkAccelerationStructureGeometryKHR g{ VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR };
                    g.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
                    g.flags = rt_detail::make_rt_geometry_flags(b.mat.alpha_test);
                    g.geometry.triangles.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
                    g.geometry.triangles.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
                    g.geometry.triangles.vertexData.deviceAddress = m_skinned_rt_pos_addrs[0];
                    g.geometry.triangles.vertexStride = k_rt_skinned_pos_stride;
                    g.geometry.triangles.maxVertex = m_total_rt_skinned_vertices - 1u;
                    g.geometry.triangles.indexType = VK_INDEX_TYPE_UINT32;
                    g.geometry.triangles.indexData.deviceAddress = m_skinned_ib_addr;
                    geoms.push_back(g);
                    max_prims.push_back(b.index_count / 3u);
                }
                if (geoms.empty()) continue;

                VkAccelerationStructureBuildGeometryInfoKHR binfo{
                    VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR
                };
                binfo.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
                binfo.flags = VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR |
                              VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR;
                binfo.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
                binfo.geometryCount = static_cast<uint32_t>(geoms.size());
                binfo.pGeometries = geoms.data();

                VkAccelerationStructureBuildSizesInfoKHR sizes{
                    VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR
                };
                vkGetAccelerationStructureBuildSizesKHR(device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &binfo,
                                                        max_prims.data(), &sizes);
                se.build_scratch_size = rt_detail::align_up(sizes.buildScratchSize, scratch_align);
                se.update_scratch_size = rt_detail::align_up(sizes.updateScratchSize, scratch_align);
                total_skinned_scratch_per_frame += std::max(se.build_scratch_size, se.update_scratch_size);

                for (uint32_t s = 0; s < k_ring_slots; ++s) {
                    auto as_res =
                        m_rhi->create_acceleration_structure(VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
                                                             sizes.accelerationStructureSize, "rt_skinned_blas");
                    if (!as_res) {
                        unload_scene();
                        return std::unexpected(as_res.error());
                    }
                    se.blas[s] = *as_res;
                    se.blas_address[s] = m_rhi->get_as_device_address(*as_res);
                    se.built_topo_hash[s] = 0u;
                }
            }
        }
    }

    // 5. Allocate 3-slot TLAS, instance buffers, and per-frame scratch buffers
    const uint32_t max_instances = static_cast<uint32_t>(m_static_instances.size() + m_dynamic_brush_blases.size() +
                                                         m_dynamic_rigid_props.size() + m_skinned_entities.size());
    if (max_instances == 0u) {
        return {}; // Empty scene: no TLAS needed (Review Focus #1)
    }
    m_max_tlas_instances = max_instances;

    VkAccelerationStructureGeometryKHR tlas_geom{ VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR };
    tlas_geom.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    tlas_geom.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
    tlas_geom.geometry.instances.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
    tlas_geom.geometry.instances.arrayOfPointers = VK_FALSE;

    VkAccelerationStructureBuildGeometryInfoKHR tlas_binfo{
        VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR
    };
    tlas_binfo.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    tlas_binfo.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    tlas_binfo.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    tlas_binfo.geometryCount = 1u;
    tlas_binfo.pGeometries = &tlas_geom;

    VkAccelerationStructureBuildSizesInfoKHR tlas_sizes{ VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR };
    vkGetAccelerationStructureBuildSizesKHR(device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &tlas_binfo,
                                            &max_instances, &tlas_sizes);

    const uint64_t tlas_scratch = rt_detail::align_up(tlas_sizes.buildScratchSize, scratch_align);
    m_scratch_buffer_size = std::max(total_skinned_scratch_per_frame, tlas_scratch) + scratch_align;

    for (uint32_t s = 0; s < k_ring_slots; ++s) {
        auto tlas_res = m_rhi->create_acceleration_structure(VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
                                                             tlas_sizes.accelerationStructureSize, "rt_tlas");
        if (!tlas_res) {
            unload_scene();
            return std::unexpected(tlas_res.error());
        }
        m_tlas[s] = *tlas_res;
        m_rhi->bind_global_tlas(s, m_tlas[s]);

        rhi::BufferDesc idesc{};
        idesc.size_bytes = static_cast<uint64_t>(max_instances) * sizeof(VkAccelerationStructureInstanceKHR);
        idesc.usage = rhi::k_buffer_usage_device_address | rhi::k_buffer_usage_accel_input;
        idesc.host_visible = true;
        idesc.debug_name = "rt_tlas_instances";
        auto ires = m_rhi->create_buffer(idesc);
        if (!ires) {
            unload_scene();
            return std::unexpected(ires.error());
        }
        m_tlas_instance_buffers[s] = *ires;
        m_tlas_instance_mapped[s] =
            static_cast<VkAccelerationStructureInstanceKHR*>(m_rhi->get_buffer_mapped_ptr(*ires));
        m_tlas_instance_addrs[s] = m_rhi->get_buffer_device_address(*ires);

        rhi::BufferDesc sdesc{};
        sdesc.size_bytes = m_scratch_buffer_size;
        sdesc.usage = rhi::k_buffer_usage_storage | rhi::k_buffer_usage_device_address;
        sdesc.debug_name = "rt_frame_scratch";
        auto sres = m_rhi->create_buffer(sdesc);
        if (!sres) {
            unload_scene();
            return std::unexpected(sres.error());
        }
        m_scratch_buffers[s] = *sres;
        m_scratch_addrs[s] = rt_detail::align_up(m_rhi->get_buffer_device_address(*sres), scratch_align);
    }

    // Upload GPU hit-shading metadata buffers & bind scene VB/IB read-only buffers (Set 0 bindings 27..29)
    if (instance_metas.empty()) instance_metas.push_back(rt_detail::RtInstanceMetaGpu{});
    if (geometry_metas.empty()) geometry_metas.push_back(rt_detail::RtGeometryMetaGpu{});
    {
        rhi::BufferDesc im_desc{};
        im_desc.size_bytes = static_cast<uint64_t>(instance_metas.size()) * sizeof(rt_detail::RtInstanceMetaGpu);
        im_desc.usage = rhi::k_buffer_usage_storage | rhi::k_buffer_usage_transfer_dst;
        im_desc.debug_name = "rt_instance_meta";
        auto im_res =
            m_rhi->create_buffer(im_desc, std::as_bytes(std::span<const rt_detail::RtInstanceMetaGpu>(instance_metas)));
        if (!im_res) {
            unload_scene();
            return std::unexpected(im_res.error());
        }
        m_instance_meta_buffer = *im_res;

        rhi::BufferDesc gm_desc{};
        gm_desc.size_bytes = static_cast<uint64_t>(geometry_metas.size()) * sizeof(rt_detail::RtGeometryMetaGpu);
        gm_desc.usage = rhi::k_buffer_usage_storage | rhi::k_buffer_usage_transfer_dst;
        gm_desc.debug_name = "rt_geometry_meta";
        auto gm_res =
            m_rhi->create_buffer(gm_desc, std::as_bytes(std::span<const rt_detail::RtGeometryMetaGpu>(geometry_metas)));
        if (!gm_res) {
            unload_scene();
            return std::unexpected(gm_res.error());
        }
        m_geometry_meta_buffer = *gm_res;

        const std::array<rhi::BufferHandle, rhi::vk::k_rt_geo_buffer_count> geo_bufs = {
            input.world_vb, input.world_ib, input.prop_vb, input.prop_ib, input.skinned_vb, m_skinned_rt_ib,
        };
        m_rhi->bind_global_rt_scene_buffers(m_instance_meta_buffer, m_geometry_meta_buffer, geo_bufs);
    }

    // Bind fallback TLAS at slot 3 if map has no 3D skybox so descriptor slot 3 is always valid
    if (!m_has_sky3d_tlas && m_tlas[0].is_valid()) {
        m_rhi->bind_global_tlas(3u, m_tlas[0]);
    }

    m_has_valid_tlas = true;
    log::info("RtScene built: static_instances={}, dyn_brushes={}, rigid_prop_blases={}, skinned_entities={} "
              "({} verts), sky3d={}, max_tlas_instances={}, load={:.1f} ms (static BLAS={:.1f} ms)",
              m_static_instances.size(), m_dynamic_brush_blases.size(), m_rigid_prop_blases.size(),
              m_skinned_entities.size(), m_total_rt_skinned_vertices, m_has_sky3d_tlas, m_max_tlas_instances,
              std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - load_start).count(),
              static_blas_ms);
    return {};
}

bool RtScene::record_frame_update(VkCommandBuffer cmd, uint32_t ring_slot, const RtFrameUpdateInput& input) {
    if (!m_has_valid_tlas || !m_rhi || cmd == VK_NULL_HANDLE || ring_slot >= k_ring_slots) {
        return false;
    }

    const uint64_t scratch_align = m_rhi->min_as_scratch_alignment();
    m_scratch_instances.clear();
    m_scratch_instances.insert(m_scratch_instances.end(), m_static_instances.begin(), m_static_instances.end());

    // 1. Dynamic brush entities
    for (const auto& db : input.dynamic_brushes) {
        if (!db.visible) continue;
        auto it = m_dynamic_brush_lookup.find(db.entity_id);
        if (it == m_dynamic_brush_lookup.end()) continue;
        VkAccelerationStructureInstanceKHR inst{};
        inst.transform = rt_detail::build_tlas_transform(db.model_matrix);
        inst.instanceCustomIndex = m_dynamic_brush_blases[it->second].instance_meta_index & 0xFFFFFFu;
        inst.mask = rt_detail::k_rt_mask_dynamic;
        inst.instanceShaderBindingTableRecordOffset = 0u; // World hit group
        inst.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
        inst.accelerationStructureReference = m_dynamic_brush_blases[it->second].address;
        m_scratch_instances.push_back(inst);
    }

    // 2. Dynamic rigid props
    for (const auto& dp : input.dynamic_props) {
        if (!dp.visible) continue;
        auto it = m_dynamic_prop_lookup.find(dp.entity_id);
        if (it == m_dynamic_prop_lookup.end()) continue;
        const VkTransformMatrixKHR tm = rt_detail::build_tlas_transform(dp.model_pos, dp.model_quat);
        for (const auto& ref : it->second) {
            if (!rt_detail::is_body_group_batch_active(ref.body_part_index, ref.sub_model_index, ref.body_part_base,
                                                       ref.body_part_model_count, dp.body_group)) {
                continue;
            }
            VkAccelerationStructureInstanceKHR inst{};
            inst.transform = tm;
            inst.instanceCustomIndex = ref.instance_meta_index & 0xFFFFFFu;
            inst.mask = rt_detail::k_rt_mask_dynamic;
            inst.instanceShaderBindingTableRecordOffset = 1u; // RigidProp hit group
            inst.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
            inst.accelerationStructureReference = ref.blas_address;
            m_scratch_instances.push_back(inst);
        }
    }

    // 3. Compute skinning + dynamic BLAS build/refit for visible skinned characters
    bool dispatched_skinning = false;
    if (!input.skinned_entities.empty() && m_vk_rt_skin_pipe != VK_NULL_HANDLE && m_total_rt_skinned_vertices > 0u) {
        const VkDescriptorSet set0 = m_rhi->bindless_descriptor_set();
        const VkPipelineLayout layout = m_rhi->shared_pipeline_layout();

        for (const auto& sf : input.skinned_entities) {
            if (!sf.visible) continue;
            auto it = m_skinned_lookup.find(sf.entity_id);
            if (it == m_skinned_lookup.end()) continue;
            const auto& se = m_skinned_entities[it->second];
            if (se.vertex_count == 0u || !se.blas[ring_slot].is_valid()) continue;

            if (!dispatched_skinning) {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_vk_rt_skin_pipe);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0u, 1u, &set0, 0u, nullptr);
                dispatched_skinning = true;
            }

            RtSkinPushConstantsGpu pc{};
            pc.src_vertex_offset = se.src_vertex_offset;
            pc.dst_vertex_offset = se.dst_vertex_offset;
            pc.vertex_count = se.vertex_count;
            pc.bone_offset = sf.bone_offset;
            pc.ring_slot = ring_slot;
            vkCmdPushConstants(cmd, layout,
                               VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT,
                               0u, sizeof(pc), &pc);
            vkCmdDispatch(cmd, (se.vertex_count + 63u) / 64u, 1u, 1u);
        }

        if (dispatched_skinning) {
            // COMPUTE_SHADER (SHADER_WRITE) -> ACCELERATION_STRUCTURE_BUILD (SHADER_READ | AS_READ)
            const VkMemoryBarrier2 skin_to_blas = rt_detail::make_skin_to_blas_barrier();
            VkDependencyInfo dep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
            dep.memoryBarrierCount = 1u;
            dep.pMemoryBarriers = &skin_to_blas;
            vkCmdPipelineBarrier2(cmd, &dep);

            uint64_t scratch_cursor = 0u;
            bool built_any_skinned_blas = false;
            const VkDeviceAddress pos_addr = m_skinned_rt_pos_addrs[ring_slot];

            for (const auto& sf : input.skinned_entities) {
                if (!sf.visible) continue;
                auto it = m_skinned_lookup.find(sf.entity_id);
                if (it == m_skinned_lookup.end()) continue;
                auto& se = m_skinned_entities[it->second];
                if (!se.blas[ring_slot].is_valid()) continue;

                m_scratch_geoms.clear();
                m_scratch_ranges.clear();
                uint64_t topo_hash = 14695981039346656037ull;

                uint32_t active_geom_count = 0u;
                for (const auto& b : se.batches) {
                    const bool active = (b.index_count >= 3u) && is_sub_batch_active(b, sf.body_group);

                    VkAccelerationStructureGeometryKHR g{ VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR };
                    g.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
                    g.flags = rt_detail::make_rt_geometry_flags(b.mat.alpha_test);
                    g.geometry.triangles.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
                    g.geometry.triangles.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
                    g.geometry.triangles.vertexData.deviceAddress = pos_addr;
                    g.geometry.triangles.vertexStride = k_rt_skinned_pos_stride;
                    g.geometry.triangles.maxVertex = m_total_rt_skinned_vertices - 1u;
                    g.geometry.triangles.indexType = VK_INDEX_TYPE_UINT32;
                    g.geometry.triangles.indexData.deviceAddress = m_skinned_ib_addr;
                    m_scratch_geoms.push_back(g);

                    auto range = rt_detail::compute_as_range_info(b.first_index, b.index_count, se.dst_vertex_offset,
                                                                  VK_INDEX_TYPE_UINT32);
                    if (!active) {
                        range.primitiveCount = 0u;
                    } else {
                        ++active_geom_count;
                    }
                    m_scratch_ranges.push_back(range);
                    topo_hash = util::fnv1a_64_update_u64(topo_hash, (static_cast<uint64_t>(b.first_index) << 32u) |
                                                                         range.primitiveCount);
                    topo_hash = util::fnv1a_64_update_u64(topo_hash, se.dst_vertex_offset);
                }
                if (active_geom_count == 0u) continue;

                const bool do_build = rt_detail::should_rebuild_skinned_blas(se.built_topo_hash[ring_slot], topo_hash);
                const uint64_t need_scratch = do_build ? se.build_scratch_size : se.update_scratch_size;
                const VkAccelerationStructureKHR vk_blas = m_rhi->get_vk_acceleration_structure(se.blas[ring_slot]);

                VkAccelerationStructureBuildGeometryInfoKHR binfo{
                    VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR
                };
                binfo.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
                binfo.flags = VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR |
                              VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR;
                binfo.mode = do_build ? VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR
                                      : VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR;
                binfo.srcAccelerationStructure = do_build ? VK_NULL_HANDLE : vk_blas;
                binfo.dstAccelerationStructure = vk_blas;
                binfo.geometryCount = static_cast<uint32_t>(m_scratch_geoms.size());
                binfo.pGeometries = m_scratch_geoms.data();
                binfo.scratchData.deviceAddress = m_scratch_addrs[ring_slot] + scratch_cursor;

                const VkAccelerationStructureBuildRangeInfoKHR* p_range = m_scratch_ranges.data();
                vkCmdBuildAccelerationStructuresKHR(cmd, 1u, &binfo, &p_range);
                scratch_cursor += rt_detail::align_up(need_scratch, scratch_align);
                se.built_topo_hash[ring_slot] = topo_hash;
                built_any_skinned_blas = true;

                VkAccelerationStructureInstanceKHR inst{};
                inst.transform = rt_detail::build_tlas_transform(sf.model_pos, sf.model_quat);
                inst.instanceCustomIndex = se.instance_meta_index & 0xFFFFFFu;
                inst.mask = rt_detail::k_rt_mask_dynamic;
                inst.instanceShaderBindingTableRecordOffset = 2u; // SkinnedProp hit group
                inst.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
                inst.accelerationStructureReference = se.blas_address[ring_slot];
                m_scratch_instances.push_back(inst);
            }

            if (built_any_skinned_blas) {
                // ACCELERATION_STRUCTURE_BUILD (WRITE) -> ACCELERATION_STRUCTURE_BUILD (READ)
                VkMemoryBarrier2 blas_to_tlas{ VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
                blas_to_tlas.srcStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
                blas_to_tlas.srcAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
                blas_to_tlas.dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
                blas_to_tlas.dstAccessMask =
                    VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
                VkDependencyInfo dep2{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
                dep2.memoryBarrierCount = 1u;
                dep2.pMemoryBarriers = &blas_to_tlas;
                vkCmdPipelineBarrier2(cmd, &dep2);
            }
        }
    }

    if (m_scratch_instances.empty()) {
        return false;
    }

    const uint32_t instance_count = std::min(static_cast<uint32_t>(m_scratch_instances.size()), m_max_tlas_instances);
    std::memcpy(m_tlas_instance_mapped[ring_slot], m_scratch_instances.data(),
                static_cast<size_t>(instance_count) * sizeof(VkAccelerationStructureInstanceKHR));

    VkAccelerationStructureGeometryKHR tlas_geom{ VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR };
    tlas_geom.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    tlas_geom.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
    tlas_geom.geometry.instances.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
    tlas_geom.geometry.instances.arrayOfPointers = VK_FALSE;
    tlas_geom.geometry.instances.data.deviceAddress = m_tlas_instance_addrs[ring_slot];

    VkAccelerationStructureBuildGeometryInfoKHR tlas_binfo{
        VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR
    };
    tlas_binfo.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    tlas_binfo.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    tlas_binfo.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    tlas_binfo.dstAccelerationStructure = m_rhi->get_vk_acceleration_structure(m_tlas[ring_slot]);
    tlas_binfo.geometryCount = 1u;
    tlas_binfo.pGeometries = &tlas_geom;
    tlas_binfo.scratchData.deviceAddress = m_scratch_addrs[ring_slot];

    VkAccelerationStructureBuildRangeInfoKHR tlas_range{};
    tlas_range.primitiveCount = instance_count;
    const VkAccelerationStructureBuildRangeInfoKHR* p_tlas_range = &tlas_range;
    vkCmdBuildAccelerationStructuresKHR(cmd, 1u, &tlas_binfo, &p_tlas_range);

    // ACCELERATION_STRUCTURE_BUILD (WRITE) -> RAY_TRACING_SHADER (and FRAGMENT_SHADER while ray-query still active)
    VkMemoryBarrier2 tlas_to_rt = rt_detail::make_tlas_to_rt_shader_barrier();
    tlas_to_rt.dstStageMask |= VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
    VkDependencyInfo dep_final{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
    dep_final.memoryBarrierCount = 1u;
    dep_final.pMemoryBarriers = &tlas_to_rt;
    vkCmdPipelineBarrier2(cmd, &dep_final);

    return true;
}

} // namespace slw::renderer
