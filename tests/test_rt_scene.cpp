#include <doctest/doctest.h>

#include "prop_tint.hpp"
#include "rt_scene.hpp"
#include "world_renderer_internal.hpp"

#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>

TEST_CASE("Unlit rope draw tint preserves cable darkness and alpha without changing shared materials") {
    const glm::vec4 material(0.5f, 0.25f, 1.0f, 0.4f);
    const auto rope = slw::renderer::prop_draw_tint(material, true, true);
    CHECK(rope.r == doctest::Approx(0.015f));
    CHECK(rope.g == doctest::Approx(0.0075f));
    CHECK(rope.b == doctest::Approx(0.03f));
    CHECK(rope.a == doctest::Approx(0.4f));
    CHECK(slw::renderer::prop_draw_tint(material, false, true) == material);
    CHECK(slw::renderer::prop_draw_tint(material, true, false) == material);
}

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

TEST_CASE("RtScene pure math and AS range helpers") {
    // 1. Row-major 3x4 TLAS transform from pos + quat
    const glm::vec3 pos(10.0f, -20.0f, 30.0f);
    const glm::quat rot = glm::angleAxis(glm::radians(90.0f), glm::vec3(0.0f, 0.0f, 1.0f));
    const slw::rhi::TransformMatrix3x4 tm = slw::renderer::rt_detail::build_tlas_transform(pos, rot);
    // Rotating (1, 0, 0) by +90 deg around Z gives (0, 1, 0), plus pos -> (10, -19, 30)
    const glm::vec3 p(1.0f, 0.0f, 0.0f);
    const glm::vec3 transformed(tm.matrix[0][0] * p.x + tm.matrix[0][1] * p.y + tm.matrix[0][2] * p.z + tm.matrix[0][3],
                                tm.matrix[1][0] * p.x + tm.matrix[1][1] * p.y + tm.matrix[1][2] * p.z + tm.matrix[1][3],
                                tm.matrix[2][0] * p.x + tm.matrix[2][1] * p.y + tm.matrix[2][2] * p.z + tm.matrix[2][3]);
    CHECK(transformed.x == doctest::Approx(10.0f).epsilon(1e-4f));
    CHECK(transformed.y == doctest::Approx(-19.0f).epsilon(1e-4f));
    CHECK(transformed.z == doctest::Approx(30.0f).epsilon(1e-4f));

    // 2. Row-major 3x4 TLAS transform from glm::mat4
    const glm::mat4 m = glm::translate(glm::mat4(1.0f), glm::vec3(3.0f, 4.0f, 5.0f));
    const slw::rhi::TransformMatrix3x4 tm2 = slw::renderer::rt_detail::build_tlas_transform(m);
    CHECK(tm2.matrix[0][3] == doctest::Approx(3.0f));
    CHECK(tm2.matrix[1][3] == doctest::Approx(4.0f));
    CHECK(tm2.matrix[2][3] == doctest::Approx(5.0f));
    CHECK(tm2.matrix[0][0] == doctest::Approx(1.0f));
    CHECK(tm2.matrix[1][1] == doctest::Approx(1.0f));
    CHECK(tm2.matrix[2][2] == doctest::Approx(1.0f));

    // 3. AS range info for 16-bit vs 32-bit packed indices (Review Focus #5)
    const auto r16 = slw::renderer::rt_detail::compute_as_range_info(12u, 36u, 500u, slw::rhi::IndexType::Uint16);
    CHECK(r16.primitive_count == 12u);
    CHECK(r16.primitive_offset == 24u);
    CHECK(r16.first_vertex == 500u);
    CHECK(r16.transform_offset == 0u);

    const auto r32 = slw::renderer::rt_detail::compute_as_range_info(12u, 36u, 500u, slw::rhi::IndexType::Uint32);
    CHECK(r32.primitive_count == 12u);
    CHECK(r32.primitive_offset == 48u);
    CHECK(r32.first_vertex == 500u);

    // 4. Skinned BLAS topology change forces BUILD (Review Focus #2)
    CHECK(slw::renderer::rt_detail::should_rebuild_skinned_blas(0u, 12345u) == true);
    CHECK(slw::renderer::rt_detail::should_rebuild_skinned_blas(12345u, 12345u) == false);
    CHECK(slw::renderer::rt_detail::should_rebuild_skinned_blas(12345u, 67890u) == true);

    // 5. Sync2 skin-to-BLAS barrier includes shader read for vertexData input (Review Important #1)
    const slw::rhi::BufferHandle positions{ 5u, 1u };
    const auto skin_barrier = slw::renderer::rt_detail::make_skin_to_blas_barrier(positions, true);
    CHECK(skin_barrier.buffer == positions);
    CHECK((skin_barrier.src_stage & slw::rhi::k_stage_compute_shader) != 0u);
    CHECK((skin_barrier.src_access & slw::rhi::k_access_shader_storage_write) != 0u);
    CHECK((skin_barrier.dst_stage & slw::rhi::k_stage_accel_struct_build) != 0u);
    CHECK((skin_barrier.dst_stage & slw::rhi::k_stage_compute_shader) != 0u);
    CHECK((skin_barrier.dst_stage & slw::rhi::k_stage_ray_tracing_shader) != 0u);
    CHECK((skin_barrier.dst_access & slw::rhi::k_access_shader_read) != 0u);

    // 6. Body-group filtering helper for rigid & skinned sub-batches (Review Important #3)
    CHECK(slw::renderer::rt_detail::is_body_group_batch_active(UINT32_MAX, 0u, 1u, 1u, 5u) == true);
    CHECK(slw::renderer::rt_detail::is_body_group_batch_active(0u, 1u, 1u, 3u, 1u) == true);
    CHECK(slw::renderer::rt_detail::is_body_group_batch_active(0u, 1u, 1u, 3u, 2u) == false);

    // 7. Bounds-safe skinned index rebasing rejects OOB first_index and OOB vertex index (Review Important #5)
    const uint32_t sample_indices[] = { 10u, 11u, 12u, 999u, 10u, 11u };
    std::vector<uint32_t> out_local;
    CHECK(slw::renderer::rt_detail::append_rebased_skinned_indices(sample_indices, 100u, 3u, 10u, 20u, out_local) ==
          false);
    CHECK(out_local.empty());
    CHECK(slw::renderer::rt_detail::append_rebased_skinned_indices(sample_indices, 3u, 3u, 10u, 20u, out_local) ==
          false);
    CHECK(out_local.empty());
    CHECK(slw::renderer::rt_detail::append_rebased_skinned_indices(sample_indices, 0u, 3u, 10u, 20u, out_local) ==
          true);
    REQUIRE(out_local.size() == 3u);
    CHECK(out_local[0] == 0u);
    CHECK(out_local[1] == 1u);
    CHECK(out_local[2] == 2u);
}

TEST_CASE("RtScene empty scene handling (Review Focus #1)") {
    slw::renderer::RtScene rt_scene;
    CHECK(!rt_scene.has_valid_tlas());

    slw::renderer::RtStaticSceneInput empty_input{};
    auto build_res = rt_scene.build_static(empty_input);
    CHECK(build_res.has_value());
    CHECK(!rt_scene.has_valid_tlas());

    struct DummyCmdList final : slw::rhi::ICommandList {
        void pipeline_barrier(const slw::rhi::BarrierBatch&) noexcept override {}
        void begin_rendering(const slw::rhi::RenderingInfo&) noexcept override {}
        void end_rendering() noexcept override {}
        void set_viewport(const slw::rhi::Viewport&) noexcept override {}
        void set_scissor(const slw::rhi::Rect2D&) noexcept override {}
        void set_negative_y_viewport_and_scissor(uint32_t, uint32_t) noexcept override {}
        void bind_pipeline(slw::rhi::PipelineBindPoint, slw::rhi::PipelineHandle) noexcept override {}
        void bind_global_descriptors(slw::rhi::PipelineBindPoint) noexcept override {}
        void push_constants(slw::rhi::PipelineBindPoint, uint32_t, uint32_t, uint32_t, const void*) noexcept override {}
        void bind_vertex_buffer(uint32_t, slw::rhi::BufferHandle, uint64_t) noexcept override {}
        void bind_index_buffer(slw::rhi::BufferHandle, uint64_t, slw::rhi::IndexType) noexcept override {}
        void draw(uint32_t, uint32_t, uint32_t, uint32_t) noexcept override {}
        void draw_indexed(uint32_t, uint32_t, uint32_t, int32_t, uint32_t) noexcept override {}
        void draw_indexed_indirect(slw::rhi::BufferHandle, uint64_t, uint32_t, uint32_t) noexcept override {}
        void dispatch(uint32_t, uint32_t, uint32_t) noexcept override {}
        void update_buffer(slw::rhi::BufferHandle, uint64_t, uint64_t, const void*) noexcept override {}
        void fill_buffer(slw::rhi::BufferHandle, uint64_t, uint64_t, uint32_t) noexcept override {}
        void copy_image(slw::rhi::TextureHandle, slw::rhi::ImageLayout, slw::rhi::TextureHandle, slw::rhi::ImageLayout,
                        const slw::rhi::ImageCopyRegion&) noexcept override {}
        void reset_query_pool(slw::rhi::QueryPoolHandle, uint32_t, uint32_t) noexcept override {}
        void write_timestamp(uint64_t, slw::rhi::QueryPoolHandle, uint32_t) noexcept override {}
        void begin_query(slw::rhi::QueryPoolHandle, uint32_t) noexcept override {}
        void end_query(slw::rhi::QueryPoolHandle, uint32_t) noexcept override {}
        void build_acceleration_structure(const slw::rhi::AccelerationStructureBuildDesc&,
                                          std::span<const slw::rhi::AccelerationStructureBuildRange>) noexcept override {}
        void trace_rays(const slw::rhi::StridedDeviceAddressRegion&, const slw::rhi::StridedDeviceAddressRegion&,
                        const slw::rhi::StridedDeviceAddressRegion&, const slw::rhi::StridedDeviceAddressRegion&,
                        uint32_t, uint32_t, uint32_t) noexcept override {}
    } dummy_cmd;
    slw::renderer::RtFrameUpdateInput frame_input{};
    CHECK(rt_scene.record_frame_update(dummy_cmd, 0u, frame_input) == false);
    CHECK(!rt_scene.has_sky3d_tlas());
}

TEST_CASE("RtScene alpha-test flags, geometry metadata packing, and Sync2 RT barrier (Review Focus #3)") {
    CHECK((slw::renderer::rt_detail::make_rt_geometry_flags(false) & slw::rhi::k_as_geom_opaque) != 0u);
    CHECK((slw::renderer::rt_detail::make_rt_geometry_flags(true) & slw::rhi::k_as_geom_opaque) == 0u);

    const auto meta = slw::renderer::rt_detail::pack_rt_geometry_meta(120u, 40u, 7u, slw::rhi::IndexType::Uint16, true);
    CHECK(meta.first_index == 120u);
    CHECK(meta.vertex_offset == 40u);
    CHECK(meta.base_tex_index == 7u);
    CHECK((meta.flags & slw::renderer::rt_detail::k_rt_geom_flag_index_u16) != 0u);
    CHECK((meta.flags & slw::renderer::rt_detail::k_rt_geom_flag_alpha_test) != 0u);

    const slw::rhi::GlobalMemoryBarrier b = slw::renderer::rt_detail::make_tlas_to_rt_shader_barrier();
    CHECK((b.src_stage & slw::rhi::k_stage_accel_struct_build) != 0u);
    CHECK((b.dst_stage & slw::rhi::k_stage_ray_tracing_shader) != 0u);

    CHECK((slw::renderer::rt_detail::k_rt_mask_static & slw::renderer::rt_detail::k_rt_mask_dynamic) == 0u);
    CHECK((slw::renderer::rt_detail::k_rt_mask_static & slw::renderer::rt_detail::k_rt_mask_all) ==
          slw::renderer::rt_detail::k_rt_mask_static);
    CHECK((slw::renderer::rt_detail::k_rt_mask_dynamic & slw::renderer::rt_detail::k_rt_mask_all) ==
          slw::renderer::rt_detail::k_rt_mask_dynamic);
}

TEST_CASE("RtPipeline half-res extent rounds up for odd viewports (Review Focus #5)") {
    const auto e1 = slw::renderer::rt_detail::compute_half_res_extent(1920u, 1080u);
    CHECK(e1.first == 960u);
    CHECK(e1.second == 540u);

    const auto e2 = slw::renderer::rt_detail::compute_half_res_extent(1281u, 721u);
    CHECK(e2.first == 641u);
    CHECK(e2.second == 361u);

    const auto e3 = slw::renderer::rt_detail::compute_half_res_extent(1u, 1u);
    CHECK(e3.first == 1u);
    CHECK(e3.second == 1u);
}

TEST_CASE("RtScene rigid prop BLAS key deduplicates across light entries and filters degenerate skinned sub-batches") {
    // Review Important #5: identical geometry with different light_entry shares BLAS
    const slw::renderer::rt_detail::RigidPropBlasKey k1{ 0u, 36u, 100u, false };
    const slw::renderer::rt_detail::RigidPropBlasKey k2{ 0u, 36u, 100u, false };
    const slw::renderer::rt_detail::RigidPropBlasKey k3{ 0u, 36u, 100u, true };
    CHECK(k1 == k2);
    CHECK(!(k1 == k3));

    // Review Important #7: degenerate skinned sub-batches (< 3 indices) filtered consistently
    std::vector<slw::renderer::RtSkinnedSubBatch> raw_batches;
    raw_batches.push_back(slw::renderer::RtSkinnedSubBatch{ .first_index = 0u, .index_count = 0u });
    raw_batches.push_back(slw::renderer::RtSkinnedSubBatch{ .first_index = 0u, .index_count = 2u });
    raw_batches.push_back(slw::renderer::RtSkinnedSubBatch{ .first_index = 3u, .index_count = 9u });
    const auto filtered = slw::renderer::rt_detail::filter_valid_skinned_batches(raw_batches);
    REQUIRE(filtered.size() == 1u);
    CHECK(filtered[0].first_index == 3u);
    CHECK(filtered[0].index_count == 9u);
}

TEST_CASE("GpuWorldVertex unorm8x4 blend weight packing and GPU struct sizes") {
    CHECK(sizeof(slw::renderer::GpuWorldVertex) == 32u);
    CHECK(sizeof(slw::renderer::WorldDrawDataGpu) == 144u);
    CHECK(sizeof(slw::renderer::PropDrawDataGpu) == 192u);
    CHECK(sizeof(slw::renderer::rt_detail::RtGeometryMetaGpu) == 64u);

    constexpr float k_eps = 1.0f / 255.0f + 1e-5f;

    // 2-way blend: (1-a, a, 0, 0)
    const glm::vec4 w2(0.25f, 0.75f, 0.0f, 0.0f);
    const uint32_t p2 = slw::renderer::pack_unorm8x4(w2);
    const glm::vec4 u2 = slw::renderer::unpack_unorm8x4(p2);
    CHECK(u2.x == doctest::Approx(0.25f).epsilon(k_eps));
    CHECK(u2.y == doctest::Approx(0.75f).epsilon(k_eps));
    CHECK(u2.z == doctest::Approx(0.0f).epsilon(k_eps));
    CHECK(u2.w == doctest::Approx(0.0f).epsilon(k_eps));
    // RT ClosestHitWorld extracts layer-2 weight from byte 1
    CHECK(static_cast<float>((p2 >> 8u) & 0xFFu) / 255.0f == doctest::Approx(0.75f).epsilon(k_eps));

    // 4-way blend: (0.4, 0.3, 0.2, 0.1)
    const glm::vec4 w4(0.4f, 0.3f, 0.2f, 0.1f);
    const uint32_t p4 = slw::renderer::pack_unorm8x4(w4);
    const glm::vec4 u4 = slw::renderer::unpack_unorm8x4(p4);
    CHECK(u4.x == doctest::Approx(0.4f).epsilon(k_eps));
    CHECK(u4.y == doctest::Approx(0.3f).epsilon(k_eps));
    CHECK(u4.z == doctest::Approx(0.2f).epsilon(k_eps));
    CHECK(u4.w == doctest::Approx(0.1f).epsilon(k_eps));

    // Clamping out-of-range inputs
    const uint32_t p_clamp = slw::renderer::pack_unorm8x4(glm::vec4(-0.5f, 1.5f, 0.0f, 1.0f));
    const glm::vec4 u_clamp = slw::renderer::unpack_unorm8x4(p_clamp);
    CHECK(u_clamp.x == doctest::Approx(0.0f));
    CHECK(u_clamp.y == doctest::Approx(1.0f));
    CHECK(u_clamp.z == doctest::Approx(0.0f));
    CHECK(u_clamp.w == doctest::Approx(1.0f));

    // pack_world_vertex packs blend_weights into packed_blend_weights at offset 28
    CHECK(offsetof(slw::renderer::GpuWorldVertex, packed_blend_weights) == 28u);
    slw::scene::WorldVertex v{};
    v.position = glm::vec3(1.0f, 2.0f, 3.0f);
    v.normal = glm::vec3(0.0f, 0.0f, 1.0f);
    v.blend_weights = w4;
    v.bump_lm_stride_u = 0.015625f;
    const slw::renderer::GpuWorldVertex gv = slw::renderer::pack_world_vertex(v);
    const glm::vec4 gv_w = slw::renderer::unpack_unorm8x4(gv.packed_blend_weights);
    CHECK(gv_w.x == doctest::Approx(0.4f).epsilon(k_eps));
    CHECK(gv_w.y == doctest::Approx(0.3f).epsilon(k_eps));
    CHECK(gv_w.z == doctest::Approx(0.2f).epsilon(k_eps));
    CHECK(gv_w.w == doctest::Approx(0.1f).epsilon(k_eps));
    CHECK(gv.bump_lm_stride_u == slw::scene::float_to_half(v.bump_lm_stride_u));
    v.normal = glm::normalize(glm::vec3(1, 1, 0));
    v.blend_weights = glm::vec4(0.75f, 0.25f, 0, 0);
    const auto hl2 = slw::renderer::pack_world_vertex(v);
    CHECK((hl2.bump_lm_stride_u & 0x8000u) != 0u);
    CHECK((hl2.bump_lm_stride_u & 0x7FFFu) == gv.bump_lm_stride_u);
    CHECK(hl2.oct_normal == 16384u);
    CHECK((hl2.packed_blend_weights >> 16u) == 16384u);
    CHECK((hl2.packed_blend_weights & 0xFFFFu) == 16384u);
}

TEST_CASE("RHI storage image slot count and RT dynamic instance metadata flag") {
    using namespace slw::renderer::rt_detail;

    CHECK(slw::rhi::k_rw_tex2d_slots == 24u);
    CHECK(k_rt_inst_flag_dynamic == (1u << 0u));

    const auto static_world = make_rt_instance_meta(10u, k_rt_class_world, 0u, false);
    CHECK(static_world.geom_base == 10u);
    CHECK(static_world.geom_class == k_rt_class_world);
    CHECK(static_world.extra_index == 0u);
    CHECK(static_world.flags == 0u);

    const auto dyn_brush = make_rt_instance_meta(10u, k_rt_class_world, 0u, true);
    CHECK(dyn_brush.geom_base == 10u);
    CHECK(dyn_brush.geom_class == k_rt_class_world);
    CHECK(dyn_brush.extra_index == 0u);
    CHECK(dyn_brush.flags == k_rt_inst_flag_dynamic);

    const auto static_prop = make_rt_instance_meta(20u, k_rt_class_rigid_prop, 0u, false);
    CHECK(static_prop.geom_base == 20u);
    CHECK(static_prop.geom_class == k_rt_class_rigid_prop);
    CHECK(static_prop.extra_index == 0u);
    CHECK(static_prop.flags == 0u);

    const auto dyn_prop = make_rt_instance_meta(20u, k_rt_class_rigid_prop, 0u, true);
    CHECK(dyn_prop.geom_base == 20u);
    CHECK(dyn_prop.geom_class == k_rt_class_rigid_prop);
    CHECK(dyn_prop.extra_index == 0u);
    CHECK(dyn_prop.flags == k_rt_inst_flag_dynamic);

    const auto skinned = make_rt_instance_meta(30u, k_rt_class_skinned_prop, 5u, true);
    CHECK(skinned.geom_base == 30u);
    CHECK(skinned.geom_class == k_rt_class_skinned_prop);
    CHECK(skinned.extra_index == 5u);
    CHECK(skinned.flags == k_rt_inst_flag_dynamic);
}
#endif
