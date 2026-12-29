#include "world_renderer_internal.hpp"

namespace slw::renderer {

void WorldRenderer::Impl::destroy_msaa_pipelines() {
    if (!rhi) return;
    auto kill = [&](rhi::PipelineHandle& p, VkPipeline& raw) {
        if (p.is_valid()) {
            rhi->destroy_pipeline(p);
            p = {};
        }
        raw = VK_NULL_HANDLE;
    };
    kill(skybox_pipe, vk_skybox_pipe);
    kill(world_opaque_cull_back_pipe, vk_world_opaque_cull_back_pipe);
    kill(world_baked_opaque_cull_back_pipe, vk_world_baked_opaque_cull_back_pipe);
    kill(world_local_opaque_cull_back_pipe, vk_world_local_opaque_cull_back_pipe);
    kill(world_terrain_opaque_cull_back_pipe, vk_world_terrain_opaque_cull_back_pipe);
    kill(world_local_terrain_opaque_cull_back_pipe, vk_world_local_terrain_opaque_cull_back_pipe);
    kill(world_simple_opaque_cull_back_pipe, vk_world_simple_opaque_cull_back_pipe);
    kill(world_simple_baked_opaque_cull_back_pipe, vk_world_simple_baked_opaque_cull_back_pipe);
    kill(world_simple_local_opaque_cull_back_pipe, vk_world_simple_local_opaque_cull_back_pipe);
    kill(world_opaque_no_cull_pipe, vk_world_opaque_no_cull_pipe);
    kill(world_alpha_test_cull_back_pipe, vk_world_alpha_test_cull_back_pipe);
    kill(world_alpha_test_no_cull_pipe, vk_world_alpha_test_no_cull_pipe);
    kill(world_translucent_cull_back_pipe, vk_world_translucent_cull_back_pipe);
    kill(world_translucent_no_cull_pipe, vk_world_translucent_no_cull_pipe);
    kill(world_additive_cull_back_pipe, vk_world_additive_cull_back_pipe);
    kill(world_additive_no_cull_pipe, vk_world_additive_no_cull_pipe);
    kill(world_decal_modulate_pipe, vk_world_decal_modulate_pipe);
    kill(prop_opaque_cull_back_pipe, vk_prop_opaque_cull_back_pipe);
    kill(prop_simple_cull_back_pipe, vk_prop_simple_cull_back_pipe);
    kill(prop_simple_no_cull_pipe, vk_prop_simple_no_cull_pipe);
    kill(prop_simple_alpha_test_cull_back_pipe, vk_prop_simple_alpha_test_cull_back_pipe);
    kill(prop_simple_alpha_test_no_cull_pipe, vk_prop_simple_alpha_test_no_cull_pipe);
    for (size_t i = 0; i < prop_baked_coverage_pipes.size(); ++i) {
        kill(prop_baked_coverage_pipes[i], vk_prop_baked_coverage_pipes[i]);
    }
    kill(prop_opaque_no_cull_pipe, vk_prop_opaque_no_cull_pipe);
    kill(prop_alpha_test_cull_back_pipe, vk_prop_alpha_test_cull_back_pipe);
    kill(prop_alpha_test_no_cull_pipe, vk_prop_alpha_test_no_cull_pipe);
    kill(prop_translucent_pipe, vk_prop_translucent_pipe);
    kill(prop_additive_pipe, vk_prop_additive_pipe);
    kill(prop_decal_modulate_pipe, vk_prop_decal_modulate_pipe);
    kill(skinned_prop_opaque_cull_back_pipe, vk_skinned_prop_opaque_cull_back_pipe);
    kill(skinned_prop_opaque_no_cull_pipe, vk_skinned_prop_opaque_no_cull_pipe);
    kill(skinned_prop_alpha_test_cull_back_pipe, vk_skinned_prop_alpha_test_cull_back_pipe);
    kill(skinned_prop_alpha_test_no_cull_pipe, vk_skinned_prop_alpha_test_no_cull_pipe);
    kill(skinned_prop_translucent_pipe, vk_skinned_prop_translucent_pipe);
    kill(skinned_prop_additive_pipe, vk_skinned_prop_additive_pipe);
    kill(skinned_prop_decal_modulate_pipe, vk_skinned_prop_decal_modulate_pipe);
    kill(teeth_opaque_pipe, vk_teeth_opaque_pipe);
    kill(teeth_opaque_no_cull_pipe, vk_teeth_opaque_no_cull_pipe);
    kill(teeth_skinned_opaque_pipe, vk_teeth_skinned_opaque_pipe);
    kill(teeth_skinned_opaque_no_cull_pipe, vk_teeth_skinned_opaque_no_cull_pipe);
    kill(eyes_opaque_pipe, vk_eyes_opaque_pipe);
    kill(eyes_opaque_no_cull_pipe, vk_eyes_opaque_no_cull_pipe);
    kill(eyes_skinned_opaque_pipe, vk_eyes_skinned_opaque_pipe);
    kill(eyes_skinned_opaque_no_cull_pipe, vk_eyes_skinned_opaque_no_cull_pipe);
    kill(eye_refract_opaque_pipe, vk_eye_refract_opaque_pipe);
    kill(eye_refract_opaque_no_cull_pipe, vk_eye_refract_opaque_no_cull_pipe);
    kill(eye_refract_skinned_opaque_pipe, vk_eye_refract_skinned_opaque_pipe);
    kill(eye_refract_skinned_opaque_no_cull_pipe, vk_eye_refract_skinned_opaque_no_cull_pipe);
    kill(water_pipe, vk_water_pipe);
    kill(water_depth_only_pipe, vk_water_depth_only_pipe);
    kill(sprite_alpha_pipe, vk_sprite_alpha_pipe);
    kill(sprite_additive_pipe, vk_sprite_additive_pipe);
    kill(particle_alpha_pipe, vk_particle_alpha_pipe);
    kill(particle_additive_pipe, vk_particle_additive_pipe);
}

VoidResult WorldRenderer::Impl::rebuild_msaa_pipelines(rhi::SampleCount samples) {
    if (!rhi) return make_error(ErrorCode::Internal, "WorldRenderer not initialized");
    destroy_msaa_pipelines();

    const bool use_msaa = (samples != rhi::SampleCount::Count1);
    const std::vector<rhi::VertexBindingDesc> world_bindings = { { 0, static_cast<uint32_t>(sizeof(GpuWorldVertex)) } };
    const std::vector<rhi::VertexAttributeDesc> world_attrs = {
        { 0, 0, static_cast<uint32_t>(offsetof(GpuWorldVertex, position)), rhi::VertexFormat::Float3 },
        { 1, 0, static_cast<uint32_t>(offsetof(GpuWorldVertex, oct_normal)), rhi::VertexFormat::Uint1 },
        { 2, 0, static_cast<uint32_t>(offsetof(GpuWorldVertex, base_uv)), rhi::VertexFormat::Float2 },
        { 3, 0, static_cast<uint32_t>(offsetof(GpuWorldVertex, lightmap_uv)), rhi::VertexFormat::Unorm16x2 },
        { 4, 0, static_cast<uint32_t>(offsetof(GpuWorldVertex, packed_blend_weights)), rhi::VertexFormat::Uint1 },
    };
    const std::vector<rhi::VertexBindingDesc> water_bindings = { { 0, static_cast<uint32_t>(sizeof(GpuWaterVertex)) } };
    const std::vector<rhi::VertexAttributeDesc> water_attrs = {
        { 0, 0, static_cast<uint32_t>(offsetof(GpuWaterVertex, position)), rhi::VertexFormat::Float3 },
        { 1, 0, static_cast<uint32_t>(offsetof(GpuWaterVertex, oct_normal)), rhi::VertexFormat::Snorm16x2 },
        { 2, 0, static_cast<uint32_t>(offsetof(GpuWaterVertex, base_uv)), rhi::VertexFormat::Float2 },
        { 3, 0, static_cast<uint32_t>(offsetof(GpuWaterVertex, oct_tangent)), rhi::VertexFormat::Snorm16x2 },
        { 4, 0, static_cast<uint32_t>(offsetof(GpuWaterVertex, tangent_sign)), rhi::VertexFormat::Float1 },
    };
    const std::vector<rhi::VertexBindingDesc> prop_bindings = { { 0, static_cast<uint32_t>(sizeof(GpuPropVertex)) } };
    const std::vector<rhi::VertexAttributeDesc> prop_attrs = {
        { 0, 0, static_cast<uint32_t>(offsetof(GpuPropVertex, position)), rhi::VertexFormat::Float3 },
        { 1, 0, static_cast<uint32_t>(offsetof(GpuPropVertex, oct_normal)), rhi::VertexFormat::Snorm16x2 },
        { 2, 0, static_cast<uint32_t>(offsetof(GpuPropVertex, uv)), rhi::VertexFormat::Float2 },
        { 3, 0, static_cast<uint32_t>(offsetof(GpuPropVertex, rgb9e5_color)), rhi::VertexFormat::Uint1 },
    };
    const std::vector<rhi::VertexBindingDesc> skinned_prop_bindings = { { 0, static_cast<uint32_t>(
                                                                                 sizeof(GpuSkinnedVertex)) } };
    const std::vector<rhi::VertexAttributeDesc> skinned_prop_attrs = {
        { 0, 0, static_cast<uint32_t>(offsetof(GpuSkinnedVertex, position)), rhi::VertexFormat::Float3 },
        { 1, 0, static_cast<uint32_t>(offsetof(GpuSkinnedVertex, oct_normal)), rhi::VertexFormat::Snorm16x2 },
        { 2, 0, static_cast<uint32_t>(offsetof(GpuSkinnedVertex, uv)), rhi::VertexFormat::Float2 },
        { 3, 0, static_cast<uint32_t>(offsetof(GpuSkinnedVertex, bone_weights)), rhi::VertexFormat::Unorm8x4 },
        { 4, 0, static_cast<uint32_t>(offsetof(GpuSkinnedVertex, bone_indices)), rhi::VertexFormat::Uint8x4 },
    };

    auto assign_pipe = [&](rhi::PipelineHandle& dst, VkPipeline& raw_dst,
                           Result<rhi::PipelineHandle> res) -> VoidResult {
        if (!res) return std::unexpected(res.error());
        dst = *res;
        raw_dst = rhi->get_vk_pipeline(*res);
        return {};
    };

    auto make_world_pipe = [&](rhi::CullMode cull, bool depth_write, rhi::BlendMode blend,
                               bool alpha_test) -> Result<rhi::PipelineHandle> {
        rhi::GraphicsPipelineDesc d{};
        d.vertex_spirv = world_vs_spv;
        d.fragment_spirv = (alpha_test && !use_msaa) ? world_alphatest_ps_spv : world_ps_spv;
        d.vertex_bindings = world_bindings;
        d.vertex_attributes = world_attrs;
        d.color_format = hdr_format;
        d.depth_format = rhi::TextureFormat::D32Float;
        d.samples = samples;
        d.cull_mode = cull;
        d.front_face_ccw = true;
        d.depth_test_enable = true;
        d.depth_write_enable = depth_write;
        d.depth_compare = rhi::DepthCompare::LessEqual;
        d.blend_mode = blend;
        d.alpha_to_coverage = alpha_test && use_msaa;
        return rhi->create_graphics_pipeline(d);
    };

    auto make_prop_pipe = [&](rhi::CullMode cull, bool depth_write, rhi::BlendMode blend, bool alpha_test,
                              bool simple = false,
                              std::span<const std::byte> fragment_override = {}) -> Result<rhi::PipelineHandle> {
        rhi::GraphicsPipelineDesc d{};
        d.vertex_spirv = prop_vs_spv;
        d.fragment_spirv = alpha_test ? (use_msaa ? prop_coverage_ps_spv : prop_alphatest_ps_spv) : prop_ps_spv;
        if (simple) {
            d.fragment_spirv = alpha_test ? (use_msaa ? prop_simple_coverage_ps_spv : prop_simple_alphatest_ps_spv)
                                          : prop_simple_ps_spv;
        }
        if (!fragment_override.empty()) d.fragment_spirv = fragment_override;
        d.vertex_bindings = prop_bindings;
        d.vertex_attributes = prop_attrs;
        d.color_format = hdr_format;
        d.depth_format = rhi::TextureFormat::D32Float;
        d.samples = samples;
        d.cull_mode = cull;
        d.front_face_ccw = true;
        d.depth_test_enable = true;
        d.depth_write_enable = depth_write;
        d.depth_compare = rhi::DepthCompare::LessEqual;
        d.blend_mode = blend;
        d.alpha_to_coverage = alpha_test && use_msaa;
        return rhi->create_graphics_pipeline(d);
    };

    auto make_skinned_prop_pipe = [&](rhi::CullMode cull, bool depth_write, rhi::BlendMode blend,
                                      bool alpha_test) -> Result<rhi::PipelineHandle> {
        rhi::GraphicsPipelineDesc d{};
        d.vertex_spirv = prop_skinned_vs_spv;
        d.fragment_spirv = alpha_test ? (use_msaa ? prop_coverage_ps_spv : prop_alphatest_ps_spv) : prop_ps_spv;
        d.vertex_bindings = skinned_prop_bindings;
        d.vertex_attributes = skinned_prop_attrs;
        d.color_format = hdr_format;
        d.depth_format = rhi::TextureFormat::D32Float;
        d.samples = samples;
        d.cull_mode = cull;
        d.front_face_ccw = true;
        d.depth_test_enable = true;
        d.depth_write_enable = depth_write;
        d.depth_compare = rhi::DepthCompare::LessEqual;
        d.blend_mode = blend;
        d.alpha_to_coverage = alpha_test && use_msaa;
        return rhi->create_graphics_pipeline(d);
    };

    if (auto r = assign_pipe(world_opaque_cull_back_pipe, vk_world_opaque_cull_back_pipe,
                             make_world_pipe(rhi::CullMode::Back, true, rhi::BlendMode::Opaque, false));
        !r)
        return r;
    {
        rhi::GraphicsPipelineDesc sd{};
        sd.vertex_spirv = world_vs_spv;
        sd.vertex_bindings = world_bindings;
        sd.vertex_attributes = world_attrs;
        sd.color_format = hdr_format;
        sd.depth_format = rhi::TextureFormat::D32Float;
        sd.samples = samples;
        sd.cull_mode = rhi::CullMode::Back;
        sd.front_face_ccw = true;
        sd.depth_test_enable = true;
        sd.depth_write_enable = true;
        sd.depth_compare = rhi::DepthCompare::LessEqual;
        sd.blend_mode = rhi::BlendMode::Opaque;
        sd.fragment_spirv = world_baked_ps_spv;
        if (auto r = assign_pipe(world_baked_opaque_cull_back_pipe, vk_world_baked_opaque_cull_back_pipe,
                                 rhi->create_graphics_pipeline(sd));
            !r)
            return r;
        sd.fragment_spirv = world_local_ps_spv;
        if (auto r = assign_pipe(world_local_opaque_cull_back_pipe, vk_world_local_opaque_cull_back_pipe,
                                 rhi->create_graphics_pipeline(sd));
            !r)
            return r;
        sd.fragment_spirv = world_terrain_ps_spv;
        if (auto r = assign_pipe(world_terrain_opaque_cull_back_pipe, vk_world_terrain_opaque_cull_back_pipe,
                                 rhi->create_graphics_pipeline(sd));
            !r)
            return r;
        sd.fragment_spirv = world_local_terrain_ps_spv;
        if (auto r = assign_pipe(world_local_terrain_opaque_cull_back_pipe,
                                 vk_world_local_terrain_opaque_cull_back_pipe, rhi->create_graphics_pipeline(sd));
            !r)
            return r;
        sd.fragment_spirv = world_simple_ps_spv;
        if (auto r = assign_pipe(world_simple_opaque_cull_back_pipe, vk_world_simple_opaque_cull_back_pipe,
                                 rhi->create_graphics_pipeline(sd));
            !r)
            return r;
        sd.fragment_spirv = world_simple_baked_ps_spv;
        if (auto r = assign_pipe(world_simple_baked_opaque_cull_back_pipe, vk_world_simple_baked_opaque_cull_back_pipe,
                                 rhi->create_graphics_pipeline(sd));
            !r)
            return r;
        sd.fragment_spirv = world_simple_local_ps_spv;
        if (auto r = assign_pipe(world_simple_local_opaque_cull_back_pipe, vk_world_simple_local_opaque_cull_back_pipe,
                                 rhi->create_graphics_pipeline(sd));
            !r)
            return r;
    }
    if (auto r = assign_pipe(world_opaque_no_cull_pipe, vk_world_opaque_no_cull_pipe,
                             make_world_pipe(rhi::CullMode::None, true, rhi::BlendMode::Opaque, false));
        !r)
        return r;
    if (auto r = assign_pipe(world_alpha_test_cull_back_pipe, vk_world_alpha_test_cull_back_pipe,
                             make_world_pipe(rhi::CullMode::Back, true, rhi::BlendMode::Opaque, true));
        !r)
        return r;
    if (auto r = assign_pipe(world_alpha_test_no_cull_pipe, vk_world_alpha_test_no_cull_pipe,
                             make_world_pipe(rhi::CullMode::None, true, rhi::BlendMode::Opaque, true));
        !r)
        return r;
    if (auto r = assign_pipe(world_translucent_cull_back_pipe, vk_world_translucent_cull_back_pipe,
                             make_world_pipe(rhi::CullMode::Back, false, rhi::BlendMode::AlphaBlend, false));
        !r)
        return r;
    if (auto r = assign_pipe(world_translucent_no_cull_pipe, vk_world_translucent_no_cull_pipe,
                             make_world_pipe(rhi::CullMode::None, false, rhi::BlendMode::AlphaBlend, false));
        !r)
        return r;
    if (auto r = assign_pipe(world_additive_cull_back_pipe, vk_world_additive_cull_back_pipe,
                             make_world_pipe(rhi::CullMode::Back, false, rhi::BlendMode::Additive, false));
        !r)
        return r;
    if (auto r = assign_pipe(world_additive_no_cull_pipe, vk_world_additive_no_cull_pipe,
                             make_world_pipe(rhi::CullMode::None, false, rhi::BlendMode::Additive, false));
        !r)
        return r;
    if (auto r = assign_pipe(world_decal_modulate_pipe, vk_world_decal_modulate_pipe,
                             make_world_pipe(rhi::CullMode::None, false, rhi::BlendMode::Modulate2x, false));
        !r)
        return r;

    if (auto r = assign_pipe(prop_opaque_cull_back_pipe, vk_prop_opaque_cull_back_pipe,
                             make_prop_pipe(rhi::CullMode::Back, true, rhi::BlendMode::Opaque, false));
        !r)
        return r;
    if (auto r = assign_pipe(prop_simple_cull_back_pipe, vk_prop_simple_cull_back_pipe,
                             make_prop_pipe(rhi::CullMode::Back, true, rhi::BlendMode::Opaque, false, true));
        !r)
        return r;
    if (auto r = assign_pipe(prop_simple_no_cull_pipe, vk_prop_simple_no_cull_pipe,
                             make_prop_pipe(rhi::CullMode::None, true, rhi::BlendMode::Opaque, false, true));
        !r)
        return r;
    if (auto r = assign_pipe(prop_simple_alpha_test_cull_back_pipe, vk_prop_simple_alpha_test_cull_back_pipe,
                             make_prop_pipe(rhi::CullMode::Back, true, rhi::BlendMode::Opaque, true, true));
        !r)
        return r;
    if (auto r = assign_pipe(prop_simple_alpha_test_no_cull_pipe, vk_prop_simple_alpha_test_no_cull_pipe,
                             make_prop_pipe(rhi::CullMode::None, true, rhi::BlendMode::Opaque, true, true));
        !r)
        return r;
    if (use_msaa) {
        for (size_t i = 0; i < prop_baked_coverage_pipes.size(); ++i) {
            const auto cull = i == 0u ? rhi::CullMode::Back : rhi::CullMode::None;
            if (auto r = assign_pipe(
                    prop_baked_coverage_pipes[i], vk_prop_baked_coverage_pipes[i],
                    make_prop_pipe(cull, true, rhi::BlendMode::Opaque, true, false, prop_baked_coverage_ps_spv));
                !r)
                return r;
        }
    }
    if (auto r = assign_pipe(prop_opaque_no_cull_pipe, vk_prop_opaque_no_cull_pipe,
                             make_prop_pipe(rhi::CullMode::None, true, rhi::BlendMode::Opaque, false));
        !r)
        return r;
    if (auto r = assign_pipe(prop_alpha_test_cull_back_pipe, vk_prop_alpha_test_cull_back_pipe,
                             make_prop_pipe(rhi::CullMode::Back, true, rhi::BlendMode::Opaque, true));
        !r)
        return r;
    if (auto r = assign_pipe(prop_alpha_test_no_cull_pipe, vk_prop_alpha_test_no_cull_pipe,
                             make_prop_pipe(rhi::CullMode::None, true, rhi::BlendMode::Opaque, true));
        !r)
        return r;
    if (auto r = assign_pipe(prop_translucent_pipe, vk_prop_translucent_pipe,
                             make_prop_pipe(rhi::CullMode::None, false, rhi::BlendMode::AlphaBlend, false));
        !r)
        return r;
    if (auto r = assign_pipe(prop_additive_pipe, vk_prop_additive_pipe,
                             make_prop_pipe(rhi::CullMode::None, false, rhi::BlendMode::Additive, false));
        !r)
        return r;
    if (auto r = assign_pipe(prop_decal_modulate_pipe, vk_prop_decal_modulate_pipe,
                             make_prop_pipe(rhi::CullMode::None, false, rhi::BlendMode::Modulate2x, false));
        !r)
        return r;

    if (auto r = assign_pipe(skinned_prop_opaque_cull_back_pipe, vk_skinned_prop_opaque_cull_back_pipe,
                             make_skinned_prop_pipe(rhi::CullMode::Back, true, rhi::BlendMode::Opaque, false));
        !r)
        return r;
    if (auto r = assign_pipe(skinned_prop_opaque_no_cull_pipe, vk_skinned_prop_opaque_no_cull_pipe,
                             make_skinned_prop_pipe(rhi::CullMode::None, true, rhi::BlendMode::Opaque, false));
        !r)
        return r;
    if (auto r = assign_pipe(skinned_prop_alpha_test_cull_back_pipe, vk_skinned_prop_alpha_test_cull_back_pipe,
                             make_skinned_prop_pipe(rhi::CullMode::Back, true, rhi::BlendMode::Opaque, true));
        !r)
        return r;
    if (auto r = assign_pipe(skinned_prop_alpha_test_no_cull_pipe, vk_skinned_prop_alpha_test_no_cull_pipe,
                             make_skinned_prop_pipe(rhi::CullMode::None, true, rhi::BlendMode::Opaque, true));
        !r)
        return r;
    if (auto r = assign_pipe(skinned_prop_translucent_pipe, vk_skinned_prop_translucent_pipe,
                             make_skinned_prop_pipe(rhi::CullMode::None, false, rhi::BlendMode::AlphaBlend, false));
        !r)
        return r;
    if (auto r = assign_pipe(skinned_prop_additive_pipe, vk_skinned_prop_additive_pipe,
                             make_skinned_prop_pipe(rhi::CullMode::None, false, rhi::BlendMode::Additive, false));
        !r)
        return r;
    if (auto r = assign_pipe(skinned_prop_decal_modulate_pipe, vk_skinned_prop_decal_modulate_pipe,
                             make_skinned_prop_pipe(rhi::CullMode::None, false, rhi::BlendMode::Modulate2x, false));
        !r)
        return r;

    auto make_special_prop_pipe = [&](const std::vector<std::byte>& frag_spv, bool skinned,
                                      rhi::CullMode cull) -> Result<rhi::PipelineHandle> {
        rhi::GraphicsPipelineDesc d{};
        d.vertex_spirv = skinned ? prop_skinned_vs_spv : prop_vs_spv;
        d.fragment_spirv = frag_spv;
        d.vertex_bindings = skinned ? skinned_prop_bindings : prop_bindings;
        d.vertex_attributes = skinned ? skinned_prop_attrs : prop_attrs;
        d.color_format = hdr_format;
        d.depth_format = rhi::TextureFormat::D32Float;
        d.samples = samples;
        d.cull_mode = cull;
        d.front_face_ccw = true;
        d.depth_test_enable = true;
        d.depth_write_enable = true;
        d.depth_compare = rhi::DepthCompare::LessEqual;
        d.blend_mode = rhi::BlendMode::Opaque;
        return rhi->create_graphics_pipeline(d);
    };
    if (auto r = assign_pipe(teeth_opaque_pipe, vk_teeth_opaque_pipe,
                             make_special_prop_pipe(teeth_ps_spv, false, rhi::CullMode::Back));
        !r)
        return r;
    if (auto r = assign_pipe(teeth_opaque_no_cull_pipe, vk_teeth_opaque_no_cull_pipe,
                             make_special_prop_pipe(teeth_ps_spv, false, rhi::CullMode::None));
        !r)
        return r;
    if (auto r = assign_pipe(teeth_skinned_opaque_pipe, vk_teeth_skinned_opaque_pipe,
                             make_special_prop_pipe(teeth_ps_spv, true, rhi::CullMode::Back));
        !r)
        return r;
    if (auto r = assign_pipe(teeth_skinned_opaque_no_cull_pipe, vk_teeth_skinned_opaque_no_cull_pipe,
                             make_special_prop_pipe(teeth_ps_spv, true, rhi::CullMode::None));
        !r)
        return r;
    if (auto r = assign_pipe(eyes_opaque_pipe, vk_eyes_opaque_pipe,
                             make_special_prop_pipe(eyes_ps_spv, false, rhi::CullMode::Back));
        !r)
        return r;
    if (auto r = assign_pipe(eyes_opaque_no_cull_pipe, vk_eyes_opaque_no_cull_pipe,
                             make_special_prop_pipe(eyes_ps_spv, false, rhi::CullMode::None));
        !r)
        return r;
    if (auto r = assign_pipe(eyes_skinned_opaque_pipe, vk_eyes_skinned_opaque_pipe,
                             make_special_prop_pipe(eyes_ps_spv, true, rhi::CullMode::Back));
        !r)
        return r;
    if (auto r = assign_pipe(eyes_skinned_opaque_no_cull_pipe, vk_eyes_skinned_opaque_no_cull_pipe,
                             make_special_prop_pipe(eyes_ps_spv, true, rhi::CullMode::None));
        !r)
        return r;
    if (auto r = assign_pipe(eye_refract_opaque_pipe, vk_eye_refract_opaque_pipe,
                             make_special_prop_pipe(eye_refract_ps_spv, false, rhi::CullMode::Back));
        !r)
        return r;
    if (auto r = assign_pipe(eye_refract_opaque_no_cull_pipe, vk_eye_refract_opaque_no_cull_pipe,
                             make_special_prop_pipe(eye_refract_ps_spv, false, rhi::CullMode::None));
        !r)
        return r;
    if (auto r = assign_pipe(eye_refract_skinned_opaque_pipe, vk_eye_refract_skinned_opaque_pipe,
                             make_special_prop_pipe(eye_refract_ps_spv, true, rhi::CullMode::Back));
        !r)
        return r;
    if (auto r = assign_pipe(eye_refract_skinned_opaque_no_cull_pipe, vk_eye_refract_skinned_opaque_no_cull_pipe,
                             make_special_prop_pipe(eye_refract_ps_spv, true, rhi::CullMode::None));
        !r)
        return r;

    {
        rhi::GraphicsPipelineDesc d{};
        d.vertex_spirv = sky_vs_spv;
        d.fragment_spirv = sky_ps_spv;
        d.color_format = hdr_format;
        d.depth_format = rhi::TextureFormat::D32Float;
        d.samples = samples;
        d.cull_mode = rhi::CullMode::None;
        d.depth_test_enable = true;
        d.depth_write_enable = false;
        d.depth_compare = rhi::DepthCompare::LessEqual;
        if (auto r = assign_pipe(skybox_pipe, vk_skybox_pipe, rhi->create_graphics_pipeline(d)); !r) return r;
    }

    {
        rhi::GraphicsPipelineDesc d{};
        d.vertex_spirv = water_vs_spv;
        d.fragment_spirv = use_msaa ? water_ps_spv : water_1x_ps_spv;
        d.vertex_bindings = water_bindings;
        d.vertex_attributes = water_attrs;
        d.color_format = hdr_format;
        d.depth_format = rhi::TextureFormat::D32Float;
        d.samples = samples;
        d.cull_mode = rhi::CullMode::Back;
        d.front_face_ccw = true;
        d.depth_test_enable = true;
        d.depth_write_enable = false;
        d.depth_compare = rhi::DepthCompare::LessEqual;
        d.blend_mode = rhi::BlendMode::Opaque;
        if (auto r = assign_pipe(water_pipe, vk_water_pipe, rhi->create_graphics_pipeline(d)); !r) return r;

        rhi::GraphicsPipelineDesc dd{};
        dd.vertex_spirv = water_vs_spv;
        dd.vertex_bindings = water_bindings;
        dd.vertex_attributes = water_attrs;
        dd.color_format = rhi::TextureFormat::Unknown;
        dd.depth_format = rhi::TextureFormat::D32Float;
        dd.samples = samples;
        dd.cull_mode = rhi::CullMode::Back;
        dd.front_face_ccw = true;
        dd.depth_test_enable = true;
        dd.depth_write_enable = true;
        dd.depth_compare = rhi::DepthCompare::LessEqual;
        if (auto r = assign_pipe(water_depth_only_pipe, vk_water_depth_only_pipe, rhi->create_graphics_pipeline(dd));
            !r)
            return r;
    }

    {
        auto make_sprite_pipe = [&](rhi::BlendMode blend) -> Result<rhi::PipelineHandle> {
            rhi::GraphicsPipelineDesc d{};
            d.vertex_spirv = sprite_vs_spv;
            d.fragment_spirv = sprite_ps_spv;
            d.color_format = hdr_format;
            d.depth_format = rhi::TextureFormat::D32Float;
            d.samples = samples;
            d.cull_mode = rhi::CullMode::None;
            d.depth_test_enable = true;
            d.depth_write_enable = false;
            d.depth_compare = rhi::DepthCompare::LessEqual;
            d.blend_mode = blend;
            return rhi->create_graphics_pipeline(d);
        };
        if (auto r = assign_pipe(sprite_alpha_pipe, vk_sprite_alpha_pipe, make_sprite_pipe(rhi::BlendMode::AlphaBlend));
            !r)
            return r;
        if (auto r =
                assign_pipe(sprite_additive_pipe, vk_sprite_additive_pipe, make_sprite_pipe(rhi::BlendMode::Additive));
            !r)
            return r;
    }

    {
        const std::vector<rhi::VertexBindingDesc> particle_bindings = {
            { 0, static_cast<uint32_t>(sizeof(GpuParticleInstance)), true }
        };
        const std::vector<rhi::VertexAttributeDesc> particle_attrs = {
            { 0, 0, static_cast<uint32_t>(offsetof(GpuParticleInstance, pos)), rhi::VertexFormat::Float4 },
            { 1, 0, static_cast<uint32_t>(offsetof(GpuParticleInstance, axis)), rhi::VertexFormat::Float4 },
            { 2, 0, static_cast<uint32_t>(offsetof(GpuParticleInstance, packed_color_rg)), rhi::VertexFormat::Uint4 },
            { 3, 0, static_cast<uint32_t>(offsetof(GpuParticleInstance, tex_index)), rhi::VertexFormat::Uint1 },
            { 4, 0, static_cast<uint32_t>(offsetof(GpuParticleInstance, flags)), rhi::VertexFormat::Uint1 },
            { 5, 0, static_cast<uint32_t>(offsetof(GpuParticleInstance, overbright)), rhi::VertexFormat::Float2 },
        };
        auto make_particle_pipe = [&](std::span<const std::byte> frag_spv,
                                      rhi::BlendMode blend) -> Result<rhi::PipelineHandle> {
            rhi::GraphicsPipelineDesc d{};
            d.vertex_spirv = particle_vs_spv;
            d.fragment_spirv = frag_spv;
            d.vertex_bindings = particle_bindings;
            d.vertex_attributes = particle_attrs;
            d.color_format = hdr_format;
            d.depth_format = rhi::TextureFormat::D32Float;
            d.samples = samples;
            d.cull_mode = rhi::CullMode::None;
            d.depth_test_enable = true;
            d.depth_write_enable = false;
            d.depth_compare = rhi::DepthCompare::LessEqual;
            d.blend_mode = blend;
            return rhi->create_graphics_pipeline(d);
        };
        if (auto r = assign_pipe(particle_alpha_pipe, vk_particle_alpha_pipe,
                                 make_particle_pipe(particle_alpha_ps_spv, rhi::BlendMode::PremultAlpha));
            !r)
            return r;
        if (auto r = assign_pipe(particle_additive_pipe, vk_particle_additive_pipe,
                                 make_particle_pipe(particle_additive_ps_spv, rhi::BlendMode::Additive));
            !r)
            return r;
    }

    active_samples = samples;
    return {};
}

void WorldRenderer::Impl::destroy_pipelines() {
    if (!rhi) return;
    ddgi_volume.shutdown();
    destroy_rt_resources(false);
    rt_pipeline.shutdown();
    rt_scene.shutdown();
    destroy_msaa_pipelines();
    auto kill = [&](rhi::PipelineHandle& p, VkPipeline& raw) {
        if (p.is_valid()) {
            rhi->destroy_pipeline(p);
            p = {};
        }
        raw = VK_NULL_HANDLE;
    };
    kill(exposure_pipe, vk_exposure_pipe);
    kill(cluster_build_pipe, vk_cluster_build_pipe);
    kill(cluster_cull_pipe, vk_cluster_cull_pipe);
    kill(tonemap_pipe, vk_tonemap_pipe);
    kill(tonemap_1x_pipe, vk_tonemap_1x_pipe);
    kill(post_aa_pipe, vk_post_aa_pipe);
    kill(bloom_prefilter_pipe, vk_bloom_prefilter_pipe);
    kill(bloom_downsample_pipe, vk_bloom_downsample_pipe);
    kill(bloom_upsample_pipe, vk_bloom_upsample_pipe);
    kill(bloom_spd_cs_pipe, vk_bloom_spd_cs_pipe);
    kill(bloom_prefilter_cs_pipe, vk_bloom_prefilter_cs_pipe);
    kill(bloom_downsample_cs_pipe, vk_bloom_downsample_cs_pipe);
    kill(bloom_upsample_cs_pipe, vk_bloom_upsample_cs_pipe);
    kill(refl_world_cull_back_pipe, vk_refl_world_cull_back_pipe);
    kill(monitor_world_pipe, vk_monitor_world_pipe);
    kill(monitor_prop_pipe, vk_monitor_prop_pipe);
    kill(monitor_skinned_prop_pipe, vk_monitor_skinned_prop_pipe);
    for (size_t i = 0; i < monitor_special_prop_pipe.size(); ++i) {
        for (size_t j = 0; j < monitor_special_prop_pipe[i].size(); ++j)
            kill(monitor_special_prop_pipe[i][j], vk_monitor_special_prop_pipe[i][j]);
    }
    for (size_t i = 0; i < monitor_world_translucent_pipe.size(); ++i) {
        kill(monitor_world_translucent_pipe[i], vk_monitor_world_translucent_pipe[i]);
    }
    for (size_t i = 0; i < monitor_world_translucent_cull_back_pipe.size(); ++i) {
        kill(monitor_world_translucent_cull_back_pipe[i], vk_monitor_world_translucent_cull_back_pipe[i]);
    }
    for (size_t i = 0; i < monitor_prop_translucent_pipe.size(); ++i) {
        kill(monitor_prop_translucent_pipe[i], vk_monitor_prop_translucent_pipe[i]);
        kill(monitor_skinned_translucent_pipe[i], vk_monitor_skinned_translucent_pipe[i]);
    }
    kill(refl_world_no_cull_pipe, vk_refl_world_no_cull_pipe);
    kill(refl_prop_cull_back_pipe, vk_refl_prop_cull_back_pipe);
    kill(refl_prop_no_cull_pipe, vk_refl_prop_no_cull_pipe);
    kill(refl_skinned_prop_cull_back_pipe, vk_refl_skinned_prop_cull_back_pipe);
    kill(refl_skinned_prop_no_cull_pipe, vk_refl_skinned_prop_no_cull_pipe);
    kill(refl_teeth_pipe, vk_refl_teeth_pipe);
    kill(refl_teeth_no_cull_pipe, vk_refl_teeth_no_cull_pipe);
    kill(refl_teeth_skinned_pipe, vk_refl_teeth_skinned_pipe);
    kill(refl_teeth_skinned_no_cull_pipe, vk_refl_teeth_skinned_no_cull_pipe);
    kill(refl_eyes_pipe, vk_refl_eyes_pipe);
    kill(refl_eyes_no_cull_pipe, vk_refl_eyes_no_cull_pipe);
    kill(refl_eyes_skinned_pipe, vk_refl_eyes_skinned_pipe);
    kill(refl_eyes_skinned_no_cull_pipe, vk_refl_eyes_skinned_no_cull_pipe);
    kill(refl_eye_refract_pipe, vk_refl_eye_refract_pipe);
    kill(refl_eye_refract_no_cull_pipe, vk_refl_eye_refract_no_cull_pipe);
    kill(refl_eye_refract_skinned_pipe, vk_refl_eye_refract_skinned_pipe);
    kill(refl_eye_refract_skinned_no_cull_pipe, vk_refl_eye_refract_skinned_no_cull_pipe);
    kill(refl_skybox_pipe, vk_refl_skybox_pipe);
    kill(shadow_world_pipe, vk_shadow_world_pipe);
    kill(shadow_world_at_pipe, vk_shadow_world_at_pipe);
    kill(shadow_prop_pipe, vk_shadow_prop_pipe);
    kill(shadow_prop_at_pipe, vk_shadow_prop_at_pipe);
    kill(shadow_prop_skinned_pipe, vk_shadow_prop_skinned_pipe);
    kill(shadow_prop_skinned_at_pipe, vk_shadow_prop_skinned_at_pipe);
    kill(froxel_inject_pipe, vk_froxel_inject_pipe);
    kill(froxel_integrate_pipe, vk_froxel_integrate_pipe);
    kill(godray_screen_pipe, vk_godray_screen_pipe);
    kill(godray_screen_1x_pipe, vk_godray_screen_1x_pipe);
    kill(godray_composite_pipe, vk_godray_composite_pipe);
    kill(vol_composite_pipe, vk_vol_composite_pipe);
    kill(vol_composite_1x_pipe, vk_vol_composite_1x_pipe);
    kill(depth_froxel_max_pipe, vk_depth_froxel_max_pipe);
    kill(depth_froxel_max_1x_pipe, vk_depth_froxel_max_1x_pipe);
}

WorldRenderer::WorldRenderer() : m_impl(std::make_unique<Impl>()) {}
WorldRenderer::~WorldRenderer() {
    shutdown();
}

VoidResult WorldRenderer::initialize(rhi::vk::VkDeviceContext& rhi, const std::filesystem::path& shader_dir,
                                     const GraphicsConfig* initial_graphics) {

    shutdown();
    m_impl->rhi = &rhi;
    if (initial_graphics != nullptr) {
        m_impl->graphics = *initial_graphics;
        if (auto r = rhi.set_texture_filter(to_rhi_texture_filter(m_impl->graphics.texture_filtering)); !r) {
            log::warn("Failed to apply initial texture filter: {}", r.error().message);
        }
    }

    // Prefer packed B10G11R11_UFLOAT_PACK32 (4 B/sample vs 8 B/sample for RGBA16F) when supported;
    // halves HDR 4x MSAA + resolve target memory (~39.6 MiB saved at 1080p).
    if (rhi.supports_format_as_hdr_color_target(rhi::TextureFormat::B10G11R11Float)) {
        m_impl->hdr_format = rhi::TextureFormat::B10G11R11Float;
    } else {
        m_impl->hdr_format = rhi::TextureFormat::Rgba16Float;
    }

    // 1. Create 1x1 white fallback texture (linear RGBA8)
    {
        const std::array<uint8_t, 4> white_px = { 255, 255, 255, 255 };
        rhi::TextureDesc td{};
        td.width = 1;
        td.height = 1;
        td.mip_levels = 1;
        td.format = rhi::TextureFormat::Rgba8Unorm;
        td.usage = rhi::k_texture_usage_sampled | rhi::k_texture_usage_transfer_dst;
        td.register_bindless = true;

        rhi::TextureSubresourceUpload up{};
        up.width = 1;
        up.height = 1;
        up.data = std::as_bytes(std::span<const uint8_t>(white_px));

        auto tex_res = rhi.create_texture(td, std::span<const rhi::TextureSubresourceUpload>(&up, 1));
        if (!tex_res) {
            shutdown();
            return std::unexpected(tex_res.error());
        }
        m_impl->white_fallback_tex = *tex_res;
        m_impl->white_fallback_bindless = rhi.get_bindless_index(*tex_res);
        if (m_impl->white_fallback_bindless == rhi::k_invalid_bindless_index) {
            shutdown();
            return make_error(ErrorCode::RhiError, "Fallback white texture missing bindless slot");
        }
        m_impl->lightmap_bindless = m_impl->white_fallback_bindless;
        m_impl->sky_face_bindless.fill(m_impl->white_fallback_bindless);
    }

    // 1b. Persistent 1-entry dummy prop light storage buffer so Set 0 binding 2 is never dangling.
    {
        const PropLightingEntryGpu dummy{};
        rhi::BufferDesc d_desc{};
        d_desc.size_bytes = sizeof(PropLightingEntryGpu);
        d_desc.usage = rhi::k_buffer_usage_storage;
        d_desc.host_visible = false;
        auto d_res = rhi.create_buffer(d_desc, std::as_bytes(std::span<const PropLightingEntryGpu>(&dummy, 1)));
        if (!d_res) {
            shutdown();
            return std::unexpected(d_res.error());
        }
        m_impl->dummy_prop_light_buffer = *d_res;
        rhi.bind_global_storage_buffer(m_impl->dummy_prop_light_buffer);

        CubemapProbeGpu dummy_probe{};
        const uint32_t invalid_tex = 0xFFFFFFFFu;
        std::memcpy(&dummy_probe.origin_and_tex_idx.w, &invalid_tex, sizeof(uint32_t));
        rhi::BufferDesc cp_desc{};
        cp_desc.size_bytes = sizeof(CubemapProbeGpu);
        cp_desc.usage = rhi::k_buffer_usage_storage;
        cp_desc.host_visible = false;
        auto cp_res = rhi.create_buffer(cp_desc, std::as_bytes(std::span<const CubemapProbeGpu>(&dummy_probe, 1)));
        if (!cp_res) {
            shutdown();
            return std::unexpected(cp_res.error());
        }
        m_impl->dummy_cubemap_probes_buffer = *cp_res;
        rhi.bind_global_cubemap_probes_buffer(m_impl->dummy_cubemap_probes_buffer);

        const WaterMaterialGpu dummy_water{};
        rhi::BufferDesc w_desc{};
        w_desc.size_bytes = sizeof(WaterMaterialGpu);
        w_desc.usage = rhi::k_buffer_usage_storage | rhi::k_buffer_usage_transfer_dst;
        w_desc.host_visible = false;
        auto w_res = rhi.create_buffer(w_desc, std::as_bytes(std::span<const WaterMaterialGpu>(&dummy_water, 1)));
        if (!w_res) {
            shutdown();
            return std::unexpected(w_res.error());
        }
        m_impl->dummy_water_mat_buffer = *w_res;
        rhi.bind_global_water_materials_buffer(m_impl->dummy_water_mat_buffer);
    }

    // 1c. Persistent global FrameGlobals uniform buffer (Set 0 binding 4) & auto-exposure SSBO (binding 5)
    {
        const FrameGlobalsGpu init_globals{};
        rhi::BufferDesc fg_desc{};
        fg_desc.size_bytes = sizeof(FrameGlobalsGpu);
        fg_desc.usage = rhi::k_buffer_usage_uniform | rhi::k_buffer_usage_transfer_dst;
        fg_desc.host_visible = false;
        auto fg_res = rhi.create_buffer(fg_desc, std::as_bytes(std::span<const FrameGlobalsGpu>(&init_globals, 1)));
        if (!fg_res) {
            shutdown();
            return std::unexpected(fg_res.error());
        }
        m_impl->frame_globals_buffer = *fg_res;
        rhi.bind_global_uniform_buffer(m_impl->frame_globals_buffer);

        const float init_exp[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
        rhi::BufferDesc exp_desc{};
        exp_desc.size_bytes = sizeof(init_exp);
        exp_desc.usage = rhi::k_buffer_usage_storage;
        exp_desc.host_visible = false;
        auto exp_res = rhi.create_buffer(exp_desc, std::as_bytes(std::span<const float>(init_exp)));
        if (!exp_res) {
            shutdown();
            return std::unexpected(exp_res.error());
        }
        m_impl->exposure_buffer = *exp_res;
        rhi.bind_global_exposure_buffer(m_impl->exposure_buffer);
        m_impl->exposure_needs_reset = true;
    }

    // 1d. Persistent clustered forward buffers (Set 0 bindings 8..11)
    {
        rhi::BufferDesc l_desc{};
        l_desc.size_bytes = static_cast<uint64_t>(k_max_gpu_lights) * sizeof(GpuLightDataGpu);
        l_desc.usage = rhi::k_buffer_usage_storage | rhi::k_buffer_usage_transfer_dst;
        l_desc.host_visible = false;
        auto l_res = rhi.create_buffer(l_desc);
        if (!l_res) {
            shutdown();
            return std::unexpected(l_res.error());
        }
        m_impl->lights_buffer = *l_res;
        rhi.bind_global_lights_buffer(m_impl->lights_buffer);

        rhi::BufferDesc a_desc{};
        a_desc.size_bytes = static_cast<uint64_t>(k_cluster_count) * sizeof(ClusterAabbGpu);
        a_desc.usage = rhi::k_buffer_usage_storage;
        a_desc.host_visible = false;
        auto a_res = rhi.create_buffer(a_desc);
        if (!a_res) {
            shutdown();
            return std::unexpected(a_res.error());
        }
        m_impl->cluster_aabb_buffer = *a_res;

        rhi::BufferDesc g_desc{};
        g_desc.size_bytes = static_cast<uint64_t>(k_cluster_count) * sizeof(ClusterGridEntryGpu);
        g_desc.usage = rhi::k_buffer_usage_storage;
        g_desc.host_visible = false;
        auto g_res = rhi.create_buffer(g_desc);
        if (!g_res) {
            shutdown();
            return std::unexpected(g_res.error());
        }
        m_impl->cluster_grid_buffer = *g_res;

        rhi::BufferDesc i_desc{};
        // Keep a disjoint tail for the monitor camera's frustum-filtered light list.
        i_desc.size_bytes = static_cast<uint64_t>(k_cluster_index_pool_capacity + k_max_gpu_lights) * sizeof(uint32_t);
        i_desc.usage = rhi::k_buffer_usage_storage | rhi::k_buffer_usage_transfer_dst;
        i_desc.host_visible = false;
        auto i_res = rhi.create_buffer(i_desc);
        if (!i_res) {
            shutdown();
            return std::unexpected(i_res.error());
        }
        m_impl->cluster_indices_buffer = *i_res;

        rhi.bind_global_cluster_buffers(m_impl->cluster_aabb_buffer, m_impl->cluster_grid_buffer,
                                        m_impl->cluster_indices_buffer);
        m_impl->cluster_aabbs_dirty = true;
        m_impl->cluster_buffers_initialized = false;
        m_impl->scratch_gpu_lights.reserve(k_max_gpu_lights);
        m_impl->scratch_dir_lights.reserve(k_max_directional_lights);

        // 1d-2. Persistent shadow slot SSBO (Set 0 binding 15)
        rhi::BufferDesc sh_desc{};
        sh_desc.size_bytes = static_cast<uint64_t>(k_max_shadow_slots) * sizeof(ShadowSlotDataGpu);
        sh_desc.usage = rhi::k_buffer_usage_storage | rhi::k_buffer_usage_transfer_dst;
        sh_desc.host_visible = false;
        std::vector<ShadowSlotDataGpu> init_slots(k_max_shadow_slots);
        auto sh_res = rhi.create_buffer(sh_desc, std::as_bytes(std::span<const ShadowSlotDataGpu>(init_slots)));
        if (!sh_res) {
            shutdown();
            return std::unexpected(sh_res.error());
        }
        m_impl->shadow_slots_buffer = *sh_res;
        m_impl->scratch_shadow_slots.reserve(k_max_shadow_slots);
        rhi.bind_global_shadow_resources(m_impl->shadow_slots_buffer, {});
    }

    // 1e. Persistent 3-slot mapped GPU skinning bone matrices buffer (Set 0 binding 12)
    //     and per-draw SSBO + indirect command ring buffers (Set 0 bindings 13..14).
    {
        std::vector<scene::SkinMatrix3x4> init_bones(static_cast<size_t>(k_max_bone_matrices) * k_draw_ring_slots);
        rhi::BufferDesc b_desc{};
        b_desc.size_bytes = static_cast<uint64_t>(init_bones.size()) * sizeof(scene::SkinMatrix3x4);
        b_desc.usage = rhi::k_buffer_usage_storage;
        b_desc.host_visible = true;
        auto b_res = rhi.create_buffer(b_desc, std::as_bytes(std::span<const scene::SkinMatrix3x4>(init_bones)));
        if (!b_res) {
            shutdown();
            return std::unexpected(b_res.error());
        }
        m_impl->bone_matrices_buffer = *b_res;
        m_impl->bone_matrices_mapped =
            static_cast<scene::SkinMatrix3x4*>(rhi.get_buffer_mapped_ptr(m_impl->bone_matrices_buffer));
        m_impl->bone_matrices_initialized = true;
        rhi.bind_global_bone_matrices_buffer(m_impl->bone_matrices_buffer);

        rhi::BufferDesc wd_desc{};
        wd_desc.size_bytes =
            static_cast<uint64_t>(k_max_world_draws_per_frame) * k_draw_ring_slots * sizeof(WorldDrawDataGpu);
        wd_desc.usage = rhi::k_buffer_usage_storage;
        wd_desc.host_visible = true;
        auto wd_res = rhi.create_buffer(wd_desc);
        if (!wd_res) {
            shutdown();
            return std::unexpected(wd_res.error());
        }
        m_impl->world_draws_buffer = *wd_res;
        m_impl->world_draws_mapped =
            static_cast<WorldDrawDataGpu*>(rhi.get_buffer_mapped_ptr(m_impl->world_draws_buffer));

        rhi::BufferDesc pd_desc{};
        pd_desc.size_bytes =
            static_cast<uint64_t>(k_max_prop_draws_per_frame) * k_draw_ring_slots * sizeof(PropDrawDataGpu);
        pd_desc.usage = rhi::k_buffer_usage_storage;
        pd_desc.host_visible = true;
        auto pd_res = rhi.create_buffer(pd_desc);
        if (!pd_res) {
            shutdown();
            return std::unexpected(pd_res.error());
        }
        m_impl->prop_draws_buffer = *pd_res;
        m_impl->prop_draws_mapped = static_cast<PropDrawDataGpu*>(rhi.get_buffer_mapped_ptr(m_impl->prop_draws_buffer));

        rhi::BufferDesc ic_desc{};
        ic_desc.size_bytes = static_cast<uint64_t>(k_max_indirect_cmds_per_frame) * k_draw_ring_slots *
                             sizeof(VkDrawIndexedIndirectCommand);
        ic_desc.usage = rhi::k_buffer_usage_indirect;
        ic_desc.host_visible = true;
        auto ic_res = rhi.create_buffer(ic_desc);
        if (!ic_res) {
            shutdown();
            return std::unexpected(ic_res.error());
        }
        m_impl->indirect_cmds_buffer = *ic_res;
        m_impl->indirect_cmds_mapped =
            static_cast<VkDrawIndexedIndirectCommand*>(rhi.get_buffer_mapped_ptr(m_impl->indirect_cmds_buffer));
        m_impl->vk_indirect_cmds_buf = rhi.get_vk_buffer(m_impl->indirect_cmds_buffer);

        rhi::BufferDesc pi_desc{};
        pi_desc.size_bytes =
            static_cast<uint64_t>(k_max_gpu_particles_per_frame) * k_draw_ring_slots * sizeof(GpuParticleInstance);
        pi_desc.usage = rhi::k_buffer_usage_vertex;
        pi_desc.host_visible = true;
        auto pi_res = rhi.create_buffer(pi_desc);
        if (!pi_res) {
            shutdown();
            return std::unexpected(pi_res.error());
        }
        m_impl->particle_instances_buffer = *pi_res;
        m_impl->particle_instances_mapped =
            static_cast<GpuParticleInstance*>(rhi.get_buffer_mapped_ptr(m_impl->particle_instances_buffer));
        m_impl->vk_particle_instances_buf = rhi.get_vk_buffer(m_impl->particle_instances_buffer);

        m_impl->use_mdi = rhi.supports_multi_draw_indirect();
        rhi.bind_global_draw_data_buffers(m_impl->world_draws_buffer, m_impl->prop_draws_buffer);
        log::info("Draw ring buffers initialized (MDI={})", m_impl->use_mdi ? "enabled" : "fallback");
    }

    // 2. Load compiled SPIR-V shaders
    auto world_vs = rhi::vk::load_spirv_file(shader_dir / "world_vs.spv");
    auto world_ps = rhi::vk::load_spirv_file(shader_dir / "world_ps.spv");
    auto world_baked_ps = rhi::vk::load_spirv_file(shader_dir / "world_baked_ps.spv");
    auto world_local_ps = rhi::vk::load_spirv_file(shader_dir / "world_local_ps.spv");
    auto world_terrain_ps = rhi::vk::load_spirv_file(shader_dir / "world_terrain_ps.spv");
    auto world_local_terrain_ps = rhi::vk::load_spirv_file(shader_dir / "world_local_terrain_ps.spv");
    auto world_simple_ps = rhi::vk::load_spirv_file(shader_dir / "world_simple_ps.spv");
    auto world_simple_baked_ps = rhi::vk::load_spirv_file(shader_dir / "world_simple_baked_ps.spv");
    auto world_simple_local_ps = rhi::vk::load_spirv_file(shader_dir / "world_simple_local_ps.spv");
    auto world_alphatest_ps = rhi::vk::load_spirv_file(shader_dir / "world_alphatest_ps.spv");
    auto prop_vs = rhi::vk::load_spirv_file(shader_dir / "prop_vs.spv");
    auto prop_skinned_vs = rhi::vk::load_spirv_file(shader_dir / "prop_skinned_vs.spv");
    auto prop_ps = rhi::vk::load_spirv_file(shader_dir / "prop_ps.spv");
    auto prop_simple_ps = rhi::vk::load_spirv_file(shader_dir / "prop_simple_ps.spv");
    auto prop_simple_alphatest_ps = rhi::vk::load_spirv_file(shader_dir / "prop_simple_alphatest_ps.spv");
    auto prop_coverage_ps = rhi::vk::load_spirv_file(shader_dir / "prop_coverage_ps.spv");
    auto prop_simple_coverage_ps = rhi::vk::load_spirv_file(shader_dir / "prop_simple_coverage_ps.spv");
    auto prop_baked_coverage_ps = rhi::vk::load_spirv_file(shader_dir / "prop_baked_coverage_ps.spv");
    auto prop_alphatest_ps = rhi::vk::load_spirv_file(shader_dir / "prop_alphatest_ps.spv");
    auto teeth_ps = rhi::vk::load_spirv_file(shader_dir / "teeth_ps.spv");
    auto eyes_ps = rhi::vk::load_spirv_file(shader_dir / "eyes_ps.spv");
    auto eye_refract_ps = rhi::vk::load_spirv_file(shader_dir / "eyerefract_ps.spv");
    auto sky_vs = rhi::vk::load_spirv_file(shader_dir / "skybox_vs.spv");
    auto sky_ps = rhi::vk::load_spirv_file(shader_dir / "skybox_ps.spv");
    auto water_vs = rhi::vk::load_spirv_file(shader_dir / "water_vs.spv");
    auto water_ps = rhi::vk::load_spirv_file(shader_dir / "water_ps.spv");
    auto water_1x_ps = rhi::vk::load_spirv_file(shader_dir / "water_1x_ps.spv");
    auto sprite_vs = rhi::vk::load_spirv_file(shader_dir / "sprite_vs.spv");
    auto sprite_ps = rhi::vk::load_spirv_file(shader_dir / "sprite_ps.spv");
    auto particle_vs = rhi::vk::load_spirv_file(shader_dir / "particle_vs.spv");
    auto particle_alpha_ps = rhi::vk::load_spirv_file(shader_dir / "particle_alpha_ps.spv");
    auto particle_additive_ps = rhi::vk::load_spirv_file(shader_dir / "particle_additive_ps.spv");
    auto exp_cs = rhi::vk::load_spirv_file(shader_dir / "exposure_cs.spv");
    auto cluster_build_cs = rhi::vk::load_spirv_file(shader_dir / "cluster_build_cs.spv");
    auto cluster_cull_cs = rhi::vk::load_spirv_file(shader_dir / "cluster_cull_cs.spv");
    auto tone_vs = rhi::vk::load_spirv_file(shader_dir / "tonemap_vs.spv");
    auto tone_ps = rhi::vk::load_spirv_file(shader_dir / "tonemap_ps.spv");
    auto tone_1x_ps = rhi::vk::load_spirv_file(shader_dir / "tonemap_1x_ps.spv");
    auto post_aa_ps = rhi::vk::load_spirv_file(shader_dir / "post_aa_ps.spv");
    auto bloom_prefilter_ps = rhi::vk::load_spirv_file(shader_dir / "bloom_prefilter_ps.spv");
    auto bloom_downsample_ps = rhi::vk::load_spirv_file(shader_dir / "bloom_downsample_ps.spv");
    auto bloom_upsample_ps = rhi::vk::load_spirv_file(shader_dir / "bloom_upsample_ps.spv");
    auto bloom_spd_cs = rhi::vk::load_spirv_file(shader_dir / "bloom_spd_cs.spv");
    if (!bloom_spd_cs) {
        log::warn("Optional bloom_spd_cs.spv unavailable ({}); falling back to multi-pass compute bloom",
                  bloom_spd_cs.error().message);
    }
    auto bloom_prefilter_cs = rhi::vk::load_spirv_file(shader_dir / "bloom_prefilter_cs.spv");
    auto bloom_downsample_cs = rhi::vk::load_spirv_file(shader_dir / "bloom_downsample_cs.spv");
    auto bloom_upsample_cs = rhi::vk::load_spirv_file(shader_dir / "bloom_upsample_cs.spv");
    auto shadow_world_vs = rhi::vk::load_spirv_file(shader_dir / "shadow_world_vs.spv");
    auto shadow_prop_vs = rhi::vk::load_spirv_file(shader_dir / "shadow_prop_vs.spv");
    auto shadow_prop_skinned_vs = rhi::vk::load_spirv_file(shader_dir / "shadow_prop_skinned_vs.spv");
    auto shadow_at_world_ps = rhi::vk::load_spirv_file(shader_dir / "shadow_alphatest_world_ps.spv");
    auto shadow_at_prop_ps = rhi::vk::load_spirv_file(shader_dir / "shadow_alphatest_prop_ps.spv");
    auto froxel_inject_cs = rhi::vk::load_spirv_file(shader_dir / "froxel_inject_cs.spv");
    auto froxel_integrate_cs = rhi::vk::load_spirv_file(shader_dir / "froxel_integrate_cs.spv");
    auto godray_screen_ps = rhi::vk::load_spirv_file(shader_dir / "godray_screen_ps.spv");
    auto godray_screen_1x_ps = rhi::vk::load_spirv_file(shader_dir / "godray_screen_1x_ps.spv");
    auto vol_composite_ps = rhi::vk::load_spirv_file(shader_dir / "volumetric_composite_ps.spv");
    auto vol_composite_1x_ps = rhi::vk::load_spirv_file(shader_dir / "volumetric_composite_1x_ps.spv");
    auto depth_froxel_max_cs = rhi::vk::load_spirv_file(shader_dir / "depth_froxel_max_cs.spv");
    auto depth_froxel_max_1x_cs = rhi::vk::load_spirv_file(shader_dir / "depth_froxel_max_1x_cs.spv");

    if (!world_vs || !world_ps || !world_baked_ps || !world_local_ps || !world_terrain_ps || !world_local_terrain_ps ||
        !world_simple_ps || !world_simple_baked_ps || !world_simple_local_ps || !world_alphatest_ps || !prop_vs ||
        !prop_skinned_vs || !prop_ps || !prop_simple_ps || !prop_simple_alphatest_ps || !prop_coverage_ps ||
        !prop_simple_coverage_ps || !prop_baked_coverage_ps || !prop_alphatest_ps || !teeth_ps || !eyes_ps ||
        !eye_refract_ps || !sky_vs || !sky_ps || !water_vs || !water_ps || !water_1x_ps || !sprite_vs || !sprite_ps ||
        !particle_vs || !particle_alpha_ps || !particle_additive_ps ||
        !exp_cs || !cluster_build_cs || !cluster_cull_cs || !tone_vs || !tone_ps || !tone_1x_ps || !post_aa_ps ||
        !bloom_prefilter_ps || !bloom_downsample_ps || !bloom_upsample_ps || !bloom_prefilter_cs ||
        !bloom_downsample_cs || !bloom_upsample_cs || !shadow_world_vs || !shadow_prop_vs || !shadow_prop_skinned_vs ||
        !shadow_at_world_ps || !shadow_at_prop_ps || !froxel_inject_cs || !froxel_integrate_cs || !godray_screen_ps ||
        !vol_composite_ps || !godray_screen_1x_ps || !vol_composite_1x_ps || !depth_froxel_max_cs ||
        !depth_froxel_max_1x_cs) {
        shutdown();
        return make_error(ErrorCode::IoError, "Missing compiled SPIR-V shaders in '{}'", shader_dir.string());
    }

    m_impl->world_vs_spv = std::move(*world_vs);
    m_impl->world_ps_spv = std::move(*world_ps);
    m_impl->world_baked_ps_spv = std::move(*world_baked_ps);
    m_impl->world_local_ps_spv = std::move(*world_local_ps);
    m_impl->world_terrain_ps_spv = std::move(*world_terrain_ps);
    m_impl->world_local_terrain_ps_spv = std::move(*world_local_terrain_ps);
    m_impl->world_simple_ps_spv = std::move(*world_simple_ps);
    m_impl->world_simple_baked_ps_spv = std::move(*world_simple_baked_ps);
    m_impl->world_simple_local_ps_spv = std::move(*world_simple_local_ps);
    m_impl->world_alphatest_ps_spv = std::move(*world_alphatest_ps);
    m_impl->prop_vs_spv = std::move(*prop_vs);
    m_impl->prop_skinned_vs_spv = std::move(*prop_skinned_vs);
    m_impl->prop_ps_spv = std::move(*prop_ps);
    m_impl->prop_simple_ps_spv = std::move(*prop_simple_ps);
    m_impl->prop_simple_alphatest_ps_spv = std::move(*prop_simple_alphatest_ps);
    m_impl->prop_coverage_ps_spv = std::move(*prop_coverage_ps);
    m_impl->prop_simple_coverage_ps_spv = std::move(*prop_simple_coverage_ps);
    m_impl->prop_baked_coverage_ps_spv = std::move(*prop_baked_coverage_ps);
    m_impl->prop_alphatest_ps_spv = std::move(*prop_alphatest_ps);
    m_impl->teeth_ps_spv = std::move(*teeth_ps);
    m_impl->eyes_ps_spv = std::move(*eyes_ps);
    m_impl->eye_refract_ps_spv = std::move(*eye_refract_ps);
    m_impl->sky_vs_spv = std::move(*sky_vs);
    m_impl->sky_ps_spv = std::move(*sky_ps);
    m_impl->water_vs_spv = std::move(*water_vs);
    m_impl->water_ps_spv = std::move(*water_ps);
    m_impl->water_1x_ps_spv = std::move(*water_1x_ps);
    m_impl->sprite_vs_spv = std::move(*sprite_vs);
    m_impl->sprite_ps_spv = std::move(*sprite_ps);
    m_impl->particle_vs_spv = std::move(*particle_vs);
    m_impl->particle_alpha_ps_spv = std::move(*particle_alpha_ps);
    m_impl->particle_additive_ps_spv = std::move(*particle_additive_ps);
    m_impl->shadow_world_vs_spv = std::move(*shadow_world_vs);
    m_impl->shadow_prop_vs_spv = std::move(*shadow_prop_vs);
    m_impl->shadow_prop_skinned_vs_spv = std::move(*shadow_prop_skinned_vs);
    m_impl->shadow_at_world_ps_spv = std::move(*shadow_at_world_ps);
    m_impl->shadow_at_prop_ps_spv = std::move(*shadow_at_prop_ps);

    m_impl->rt_shader_dir = shader_dir;
    if (rhi.supports_ray_tracing()) {
        if (auto rt_init = m_impl->rt_scene.initialize(rhi, shader_dir); !rt_init) {
            shutdown();
            return rt_init;
        }
        if (auto ddgi_init = m_impl->ddgi_volume.initialize(rhi, shader_dir); !ddgi_init) {
            shutdown();
            return ddgi_init;
        }
        auto load_rt_spv = [&](const char* name, std::vector<std::byte>& dst) -> VoidResult {
            auto r = rhi::vk::load_spirv_file(shader_dir / name);
            if (!r) return std::unexpected(r.error());
            dst = std::move(*r);
            return {};
        };
        if (auto r = load_rt_spv("rt_prepass_world_vs.spv", m_impl->rt_prepass_world_vs_spv); !r) {
            shutdown();
            return r;
        }
        if (auto r = load_rt_spv("rt_prepass_world_ps.spv", m_impl->rt_prepass_world_ps_spv); !r) {
            shutdown();
            return r;
        }
        if (auto r = load_rt_spv("rt_prepass_prop_vs.spv", m_impl->rt_prepass_prop_vs_spv); !r) {
            shutdown();
            return r;
        }
        if (auto r = load_rt_spv("rt_prepass_prop_skinned_vs.spv", m_impl->rt_prepass_prop_skinned_vs_spv); !r) {
            shutdown();
            return r;
        }
        if (auto r = load_rt_spv("rt_prepass_prop_ps.spv", m_impl->rt_prepass_prop_ps_spv); !r) {
            shutdown();
            return r;
        }
        if (auto r = load_rt_spv("rt_water_prepass_ps.spv", m_impl->rt_water_prepass_ps_spv); !r) {
            shutdown();
            return r;
        }
    }

    // 3. Build MSAA-dependent graphics pipelines (world, prop, skinned prop, skybox, water, sprites)
    const rhi::SampleCount initial_samples =
        rhi.clamp_supported_msaa(to_rhi_sample_count(m_impl->graphics.anti_aliasing), m_impl->hdr_format);
    if (auto r = m_impl->rebuild_msaa_pipelines(initial_samples); !r) {
        shutdown();
        return r;
    }

    const std::vector<rhi::VertexBindingDesc> world_bindings = { { 0, static_cast<uint32_t>(sizeof(GpuWorldVertex)) } };
    const std::vector<rhi::VertexAttributeDesc> world_attrs = {
        { 0, 0, static_cast<uint32_t>(offsetof(GpuWorldVertex, position)), rhi::VertexFormat::Float3 },
        { 1, 0, static_cast<uint32_t>(offsetof(GpuWorldVertex, oct_normal)), rhi::VertexFormat::Uint1 },
        { 2, 0, static_cast<uint32_t>(offsetof(GpuWorldVertex, base_uv)), rhi::VertexFormat::Float2 },
        { 3, 0, static_cast<uint32_t>(offsetof(GpuWorldVertex, lightmap_uv)), rhi::VertexFormat::Unorm16x2 },
        { 4, 0, static_cast<uint32_t>(offsetof(GpuWorldVertex, packed_blend_weights)), rhi::VertexFormat::Uint1 },
    };
    const std::vector<rhi::VertexBindingDesc> prop_bindings = { { 0, static_cast<uint32_t>(sizeof(GpuPropVertex)) } };
    const std::vector<rhi::VertexAttributeDesc> prop_attrs = {
        { 0, 0, static_cast<uint32_t>(offsetof(GpuPropVertex, position)), rhi::VertexFormat::Float3 },
        { 1, 0, static_cast<uint32_t>(offsetof(GpuPropVertex, oct_normal)), rhi::VertexFormat::Snorm16x2 },
        { 2, 0, static_cast<uint32_t>(offsetof(GpuPropVertex, uv)), rhi::VertexFormat::Float2 },
        { 3, 0, static_cast<uint32_t>(offsetof(GpuPropVertex, rgb9e5_color)), rhi::VertexFormat::Uint1 },
    };
    const std::vector<rhi::VertexBindingDesc> skinned_prop_bindings = { { 0, static_cast<uint32_t>(
                                                                                 sizeof(GpuSkinnedVertex)) } };
    const std::vector<rhi::VertexAttributeDesc> skinned_prop_attrs = {
        { 0, 0, static_cast<uint32_t>(offsetof(GpuSkinnedVertex, position)), rhi::VertexFormat::Float3 },
        { 1, 0, static_cast<uint32_t>(offsetof(GpuSkinnedVertex, oct_normal)), rhi::VertexFormat::Snorm16x2 },
        { 2, 0, static_cast<uint32_t>(offsetof(GpuSkinnedVertex, uv)), rhi::VertexFormat::Float2 },
        { 3, 0, static_cast<uint32_t>(offsetof(GpuSkinnedVertex, bone_weights)), rhi::VertexFormat::Unorm8x4 },
        { 4, 0, static_cast<uint32_t>(offsetof(GpuSkinnedVertex, bone_indices)), rhi::VertexFormat::Uint8x4 },
    };

    auto assign_pipe = [&](rhi::PipelineHandle& dst, VkPipeline& raw_dst,
                           Result<rhi::PipelineHandle> res) -> VoidResult {
        if (!res) return std::unexpected(res.error());
        dst = *res;
        raw_dst = rhi.get_vk_pipeline(*res);
        return {};
    };

    // 4d. Auto-exposure compute pipeline (144 threads x 4 taps) & clustered forward compute pipelines
    {
        rhi::ComputePipelineDesc cd{};
        cd.compute_spirv = *exp_cs;
        if (auto r = assign_pipe(m_impl->exposure_pipe, m_impl->vk_exposure_pipe, rhi.create_compute_pipeline(cd));
            !r) {
            shutdown();
            return r;
        }

        rhi::ComputePipelineDesc cb_desc{};
        cb_desc.compute_spirv = *cluster_build_cs;
        if (auto r = assign_pipe(m_impl->cluster_build_pipe, m_impl->vk_cluster_build_pipe,
                                 rhi.create_compute_pipeline(cb_desc));
            !r) {
            shutdown();
            return r;
        }

        rhi::ComputePipelineDesc cc_desc{};
        cc_desc.compute_spirv = *cluster_cull_cs;
        if (auto r = assign_pipe(m_impl->cluster_cull_pipe, m_impl->vk_cluster_cull_pipe,
                                 rhi.create_compute_pipeline(cc_desc));
            !r) {
            shutdown();
            return r;
        }
    }

    // Camera feeds use their own single-sample pipelines and do not share the mirrored winding of water reflections.
    {
        auto world_monitor_ps = rhi::vk::load_spirv_file(shader_dir / "world_monitor_ps.spv");
        auto prop_monitor_ps = rhi::vk::load_spirv_file(shader_dir / "prop_monitor_ps.spv");
        auto teeth_monitor_ps = rhi::vk::load_spirv_file(shader_dir / "teeth_monitor_ps.spv");
        auto eyes_monitor_ps = rhi::vk::load_spirv_file(shader_dir / "eyes_monitor_ps.spv");
        auto eyerefract_monitor_ps = rhi::vk::load_spirv_file(shader_dir / "eyerefract_monitor_ps.spv");
        if (!world_monitor_ps || !prop_monitor_ps || !teeth_monitor_ps || !eyes_monitor_ps || !eyerefract_monitor_ps) {
            shutdown();
            return make_error(ErrorCode::IoError, "Missing compiled monitor SPIR-V shaders in '{}'",
                              shader_dir.string());
        }
        rhi::GraphicsPipelineDesc d{};
        d.vertex_spirv = m_impl->world_vs_spv;
        d.fragment_spirv = *world_monitor_ps;
        d.vertex_bindings = world_bindings;
        d.vertex_attributes = world_attrs;
        d.color_format = m_impl->hdr_format;
        d.depth_format = rhi::TextureFormat::D32Float;
        d.samples = rhi::SampleCount::Count1;
        d.cull_mode = rhi::CullMode::None;
        d.depth_test_enable = true;
        d.depth_write_enable = true;
        d.depth_compare = rhi::DepthCompare::LessEqual;
        if (auto r =
                assign_pipe(m_impl->monitor_world_pipe, m_impl->vk_monitor_world_pipe, rhi.create_graphics_pipeline(d));
            !r) {
            shutdown();
            return r;
        }
        d.vertex_spirv = m_impl->prop_vs_spv;
        d.fragment_spirv = *prop_monitor_ps;
        d.vertex_bindings = prop_bindings;
        d.vertex_attributes = prop_attrs;
        if (auto r =
                assign_pipe(m_impl->monitor_prop_pipe, m_impl->vk_monitor_prop_pipe, rhi.create_graphics_pipeline(d));
            !r) {
            shutdown();
            return r;
        }
        d.vertex_spirv = m_impl->prop_skinned_vs_spv;
        d.vertex_bindings = skinned_prop_bindings;
        d.vertex_attributes = skinned_prop_attrs;
        if (auto r = assign_pipe(m_impl->monitor_skinned_prop_pipe, m_impl->vk_monitor_skinned_prop_pipe,
                                 rhi.create_graphics_pipeline(d));
            !r) {
            shutdown();
            return r;
        }
        const std::array special_shaders{ &*teeth_monitor_ps, &*eyes_monitor_ps, &*eyerefract_monitor_ps };
        for (size_t i = 0; i < special_shaders.size(); ++i) {
            d.fragment_spirv = *special_shaders[i];
            for (size_t skinned = 0; skinned < 2; ++skinned) {
                d.vertex_spirv = skinned ? m_impl->prop_skinned_vs_spv : m_impl->prop_vs_spv;
                d.vertex_bindings = skinned ? skinned_prop_bindings : prop_bindings;
                d.vertex_attributes = skinned ? skinned_prop_attrs : prop_attrs;
                if (auto r =
                        assign_pipe(m_impl->monitor_special_prop_pipe[i][skinned],
                                    m_impl->vk_monitor_special_prop_pipe[i][skinned], rhi.create_graphics_pipeline(d));
                    !r) {
                    shutdown();
                    return r;
                }
            }
        }
        d.depth_write_enable = false;
        const std::array world_mon_blends{ rhi::BlendMode::AlphaBlend, rhi::BlendMode::Additive,
                                           rhi::BlendMode::Modulate2x };
        for (size_t i = 0; i < world_mon_blends.size(); ++i) {
            d.blend_mode = world_mon_blends[i];
            d.vertex_spirv = m_impl->world_vs_spv;
            d.fragment_spirv = *world_monitor_ps;
            d.vertex_bindings = world_bindings;
            d.vertex_attributes = world_attrs;
            if (auto r = assign_pipe(m_impl->monitor_world_translucent_pipe[i],
                                     m_impl->vk_monitor_world_translucent_pipe[i], rhi.create_graphics_pipeline(d));
                !r) {
                shutdown();
                return r;
            }
            // As in the main pass, decals stay two-sided. Alpha and additive brushes honor $nocull.
            if (i < m_impl->monitor_world_translucent_cull_back_pipe.size()) {
                d.cull_mode = rhi::CullMode::Back;
                if (auto r = assign_pipe(m_impl->monitor_world_translucent_cull_back_pipe[i],
                                         m_impl->vk_monitor_world_translucent_cull_back_pipe[i],
                                         rhi.create_graphics_pipeline(d));
                    !r) {
                    shutdown();
                    return r;
                }
                d.cull_mode = rhi::CullMode::None;
            }
        }
        for (size_t i = 0; i < world_mon_blends.size(); ++i) {
            d.blend_mode = world_mon_blends[i];
            d.vertex_spirv = m_impl->prop_vs_spv;
            d.fragment_spirv = *prop_monitor_ps;
            d.vertex_bindings = prop_bindings;
            d.vertex_attributes = prop_attrs;
            if (auto r = assign_pipe(m_impl->monitor_prop_translucent_pipe[i],
                                     m_impl->vk_monitor_prop_translucent_pipe[i], rhi.create_graphics_pipeline(d));
                !r) {
                shutdown();
                return r;
            }
            d.vertex_spirv = m_impl->prop_skinned_vs_spv;
            d.vertex_bindings = skinned_prop_bindings;
            d.vertex_attributes = skinned_prop_attrs;
            if (auto r = assign_pipe(m_impl->monitor_skinned_translucent_pipe[i],
                                     m_impl->vk_monitor_skinned_translucent_pipe[i], rhi.create_graphics_pipeline(d));
                !r) {
                shutdown();
                return r;
            }
        }
    }

    // 4e. 1x planar reflection pipelines (full- or half-res per water_reflection_quality; dedicated SLW_PLANAR_CLIP shaders with discard;
    // main world_ps/prop_ps stay discard-free to preserve hardware Early-Z/HiZ on 4x MSAA passes).
    // CullMode::Back + frontFaceCCW = false matches handedness flip from make_reflect_z_matrix.
    if (rhi.supports_demote_to_helper_invocation()) {
        auto world_refl_ps = rhi::vk::load_spirv_file(shader_dir / "world_refl_ps.spv");
        auto prop_refl_ps = rhi::vk::load_spirv_file(shader_dir / "prop_refl_ps.spv");
        auto teeth_refl_ps = rhi::vk::load_spirv_file(shader_dir / "teeth_refl_ps.spv");
        auto eyes_refl_ps = rhi::vk::load_spirv_file(shader_dir / "eyes_refl_ps.spv");
        auto eye_refract_refl_ps = rhi::vk::load_spirv_file(shader_dir / "eyerefract_refl_ps.spv");
        if (!world_refl_ps || !prop_refl_ps || !teeth_refl_ps || !eyes_refl_ps || !eye_refract_refl_ps) {
            shutdown();
            return make_error(ErrorCode::IoError, "Missing compiled reflection SPIR-V shaders in '{}'",
                              shader_dir.string());
        }
        auto make_refl_world_pipe = [&](rhi::CullMode cull) -> Result<rhi::PipelineHandle> {
            rhi::GraphicsPipelineDesc d{};
            d.vertex_spirv = m_impl->world_vs_spv;
            d.fragment_spirv = *world_refl_ps;
            d.vertex_bindings = world_bindings;
            d.vertex_attributes = world_attrs;
            d.color_format = m_impl->hdr_format;
            d.depth_format = rhi::TextureFormat::D32Float;
            d.samples = rhi::SampleCount::Count1;
            d.cull_mode = cull;
            d.front_face_ccw = false;
            d.depth_test_enable = true;
            d.depth_write_enable = true;
            d.depth_compare = rhi::DepthCompare::LessEqual;
            d.blend_mode = rhi::BlendMode::Opaque;
            d.alpha_to_coverage = false;
            return rhi.create_graphics_pipeline(d);
        };
        auto make_refl_prop_pipe = [&](rhi::CullMode cull) -> Result<rhi::PipelineHandle> {
            rhi::GraphicsPipelineDesc d{};
            d.vertex_spirv = m_impl->prop_vs_spv;
            d.fragment_spirv = *prop_refl_ps;
            d.vertex_bindings = prop_bindings;
            d.vertex_attributes = prop_attrs;
            d.color_format = m_impl->hdr_format;
            d.depth_format = rhi::TextureFormat::D32Float;
            d.samples = rhi::SampleCount::Count1;
            d.cull_mode = cull;
            d.front_face_ccw = false;
            d.depth_test_enable = true;
            d.depth_write_enable = true;
            d.depth_compare = rhi::DepthCompare::LessEqual;
            d.blend_mode = rhi::BlendMode::Opaque;
            d.alpha_to_coverage = false;
            return rhi.create_graphics_pipeline(d);
        };
        auto make_refl_skinned_prop_pipe = [&](rhi::CullMode cull) -> Result<rhi::PipelineHandle> {
            rhi::GraphicsPipelineDesc d{};
            d.vertex_spirv = m_impl->prop_skinned_vs_spv;
            d.fragment_spirv = *prop_refl_ps;
            d.vertex_bindings = skinned_prop_bindings;
            d.vertex_attributes = skinned_prop_attrs;
            d.color_format = m_impl->hdr_format;
            d.depth_format = rhi::TextureFormat::D32Float;
            d.samples = rhi::SampleCount::Count1;
            d.cull_mode = cull;
            d.front_face_ccw = false;
            d.depth_test_enable = true;
            d.depth_write_enable = true;
            d.depth_compare = rhi::DepthCompare::LessEqual;
            d.blend_mode = rhi::BlendMode::Opaque;
            d.alpha_to_coverage = false;
            return rhi.create_graphics_pipeline(d);
        };
        if (auto r = assign_pipe(m_impl->refl_world_cull_back_pipe, m_impl->vk_refl_world_cull_back_pipe,
                                 make_refl_world_pipe(rhi::CullMode::Back));
            !r) {
            shutdown();
            return r;
        }
        if (auto r = assign_pipe(m_impl->refl_world_no_cull_pipe, m_impl->vk_refl_world_no_cull_pipe,
                                 make_refl_world_pipe(rhi::CullMode::None));
            !r) {
            shutdown();
            return r;
        }
        if (auto r = assign_pipe(m_impl->refl_prop_cull_back_pipe, m_impl->vk_refl_prop_cull_back_pipe,
                                 make_refl_prop_pipe(rhi::CullMode::Back));
            !r) {
            shutdown();
            return r;
        }
        if (auto r = assign_pipe(m_impl->refl_prop_no_cull_pipe, m_impl->vk_refl_prop_no_cull_pipe,
                                 make_refl_prop_pipe(rhi::CullMode::None));
            !r) {
            shutdown();
            return r;
        }
        if (auto r = assign_pipe(m_impl->refl_skinned_prop_cull_back_pipe, m_impl->vk_refl_skinned_prop_cull_back_pipe,
                                 make_refl_skinned_prop_pipe(rhi::CullMode::Back));
            !r) {
            shutdown();
            return r;
        }
        if (auto r = assign_pipe(m_impl->refl_skinned_prop_no_cull_pipe, m_impl->vk_refl_skinned_prop_no_cull_pipe,
                                 make_refl_skinned_prop_pipe(rhi::CullMode::None));
            !r) {
            shutdown();
            return r;
        }

        auto make_refl_special_prop_pipe = [&](const std::vector<std::byte>& frag_spv, bool skinned,
                                               rhi::CullMode cull) -> Result<rhi::PipelineHandle> {
            rhi::GraphicsPipelineDesc d{};
            d.vertex_spirv = skinned ? m_impl->prop_skinned_vs_spv : m_impl->prop_vs_spv;
            d.fragment_spirv = frag_spv;
            d.vertex_bindings = skinned ? skinned_prop_bindings : prop_bindings;
            d.vertex_attributes = skinned ? skinned_prop_attrs : prop_attrs;
            d.color_format = m_impl->hdr_format;
            d.depth_format = rhi::TextureFormat::D32Float;
            d.samples = rhi::SampleCount::Count1;
            d.cull_mode = cull;
            d.front_face_ccw = false;
            d.depth_test_enable = true;
            d.depth_write_enable = true;
            d.depth_compare = rhi::DepthCompare::LessEqual;
            d.blend_mode = rhi::BlendMode::Opaque;
            d.alpha_to_coverage = false;
            return rhi.create_graphics_pipeline(d);
        };
        if (auto r = assign_pipe(m_impl->refl_teeth_pipe, m_impl->vk_refl_teeth_pipe,
                                 make_refl_special_prop_pipe(*teeth_refl_ps, false, rhi::CullMode::Back));
            !r) {
            shutdown();
            return r;
        }
        if (auto r = assign_pipe(m_impl->refl_teeth_no_cull_pipe, m_impl->vk_refl_teeth_no_cull_pipe,
                                 make_refl_special_prop_pipe(*teeth_refl_ps, false, rhi::CullMode::None));
            !r) {
            shutdown();
            return r;
        }
        if (auto r = assign_pipe(m_impl->refl_teeth_skinned_pipe, m_impl->vk_refl_teeth_skinned_pipe,
                                 make_refl_special_prop_pipe(*teeth_refl_ps, true, rhi::CullMode::Back));
            !r) {
            shutdown();
            return r;
        }
        if (auto r = assign_pipe(m_impl->refl_teeth_skinned_no_cull_pipe, m_impl->vk_refl_teeth_skinned_no_cull_pipe,
                                 make_refl_special_prop_pipe(*teeth_refl_ps, true, rhi::CullMode::None));
            !r) {
            shutdown();
            return r;
        }
        if (auto r = assign_pipe(m_impl->refl_eyes_pipe, m_impl->vk_refl_eyes_pipe,
                                 make_refl_special_prop_pipe(*eyes_refl_ps, false, rhi::CullMode::Back));
            !r) {
            shutdown();
            return r;
        }
        if (auto r = assign_pipe(m_impl->refl_eyes_no_cull_pipe, m_impl->vk_refl_eyes_no_cull_pipe,
                                 make_refl_special_prop_pipe(*eyes_refl_ps, false, rhi::CullMode::None));
            !r) {
            shutdown();
            return r;
        }
        if (auto r = assign_pipe(m_impl->refl_eyes_skinned_pipe, m_impl->vk_refl_eyes_skinned_pipe,
                                 make_refl_special_prop_pipe(*eyes_refl_ps, true, rhi::CullMode::Back));
            !r) {
            shutdown();
            return r;
        }
        if (auto r = assign_pipe(m_impl->refl_eyes_skinned_no_cull_pipe, m_impl->vk_refl_eyes_skinned_no_cull_pipe,
                                 make_refl_special_prop_pipe(*eyes_refl_ps, true, rhi::CullMode::None));
            !r) {
            shutdown();
            return r;
        }
        if (auto r = assign_pipe(m_impl->refl_eye_refract_pipe, m_impl->vk_refl_eye_refract_pipe,
                                 make_refl_special_prop_pipe(*eye_refract_refl_ps, false, rhi::CullMode::Back));
            !r) {
            shutdown();
            return r;
        }
        if (auto r = assign_pipe(m_impl->refl_eye_refract_no_cull_pipe, m_impl->vk_refl_eye_refract_no_cull_pipe,
                                 make_refl_special_prop_pipe(*eye_refract_refl_ps, false, rhi::CullMode::None));
            !r) {
            shutdown();
            return r;
        }
        if (auto r = assign_pipe(m_impl->refl_eye_refract_skinned_pipe, m_impl->vk_refl_eye_refract_skinned_pipe,
                                 make_refl_special_prop_pipe(*eye_refract_refl_ps, true, rhi::CullMode::Back));
            !r) {
            shutdown();
            return r;
        }
        if (auto r = assign_pipe(m_impl->refl_eye_refract_skinned_no_cull_pipe,
                                 m_impl->vk_refl_eye_refract_skinned_no_cull_pipe,
                                 make_refl_special_prop_pipe(*eye_refract_refl_ps, true, rhi::CullMode::None));
            !r) {
            shutdown();
            return r;
        }

        rhi::GraphicsPipelineDesc sd{};
        sd.vertex_spirv = m_impl->sky_vs_spv;
        sd.fragment_spirv = m_impl->sky_ps_spv;
        sd.color_format = m_impl->hdr_format;
        sd.depth_format = rhi::TextureFormat::D32Float;
        sd.samples = rhi::SampleCount::Count1;
        sd.cull_mode = rhi::CullMode::None;
        sd.depth_test_enable = true;
        sd.depth_write_enable = false;
        sd.depth_compare = rhi::DepthCompare::LessEqual;
        if (auto r =
                assign_pipe(m_impl->refl_skybox_pipe, m_impl->vk_refl_skybox_pipe, rhi.create_graphics_pipeline(sd));
            !r) {
            shutdown();
            return r;
        }
    } else {
        log::warn(
            "GPU lacks shaderDemoteToHelperInvocation; planar water reflections disabled (using env_cubemap fallback)");
    }

    // 5. Tonemap + optional Post-AA pipelines (1x swapchain sRGB format)
    {
        rhi::GraphicsPipelineDesc d{};
        d.vertex_spirv = *tone_vs;
        d.fragment_spirv = *tone_ps;
        d.color_format = rhi.swapchain_format();
        d.depth_format = rhi::TextureFormat::Unknown;
        d.samples = rhi::SampleCount::Count1;
        d.cull_mode = rhi::CullMode::None;
        if (auto r = assign_pipe(m_impl->tonemap_pipe, m_impl->vk_tonemap_pipe, rhi.create_graphics_pipeline(d)); !r) {
            shutdown();
            return r;
        }
        d.fragment_spirv = *tone_1x_ps;
        if (auto r = assign_pipe(m_impl->tonemap_1x_pipe, m_impl->vk_tonemap_1x_pipe, rhi.create_graphics_pipeline(d));
            !r) {
            shutdown();
            return r;
        }
        d.fragment_spirv = *post_aa_ps;
        if (auto r = assign_pipe(m_impl->post_aa_pipe, m_impl->vk_post_aa_pipe, rhi.create_graphics_pipeline(d)); !r) {
            shutdown();
            return r;
        }

        // Bloom pyramid pipelines (Rgba16Float 1x)
        rhi::GraphicsPipelineDesc bd{};
        bd.vertex_spirv = *tone_vs;
        bd.color_format = rhi::TextureFormat::Rgba16Float;
        bd.depth_format = rhi::TextureFormat::Unknown;
        bd.samples = rhi::SampleCount::Count1;
        bd.cull_mode = rhi::CullMode::None;
        bd.blend_mode = rhi::BlendMode::Opaque;
        bd.fragment_spirv = *bloom_prefilter_ps;
        if (auto r = assign_pipe(m_impl->bloom_prefilter_pipe, m_impl->vk_bloom_prefilter_pipe,
                                 rhi.create_graphics_pipeline(bd));
            !r) {
            shutdown();
            return r;
        }
        bd.fragment_spirv = *bloom_downsample_ps;
        if (auto r = assign_pipe(m_impl->bloom_downsample_pipe, m_impl->vk_bloom_downsample_pipe,
                                 rhi.create_graphics_pipeline(bd));
            !r) {
            shutdown();
            return r;
        }
        bd.blend_mode = rhi::BlendMode::Additive;
        bd.fragment_spirv = *bloom_upsample_ps;
        if (auto r = assign_pipe(m_impl->bloom_upsample_pipe, m_impl->vk_bloom_upsample_pipe,
                                 rhi.create_graphics_pipeline(bd));
            !r) {
            shutdown();
            return r;
        }

        // Depth-only shadow atlas pipelines (D32Float, no color attachment, sloped depth bias)
        auto make_shadow_pipe = [&](std::span<const std::byte> vs_spv, std::span<const std::byte> ps_spv,
                                    const std::vector<rhi::VertexBindingDesc>& bindings,
                                    const std::vector<rhi::VertexAttributeDesc>& attrs,
                                    rhi::CullMode cull) -> Result<rhi::PipelineHandle> {
            rhi::GraphicsPipelineDesc sd{};
            sd.vertex_spirv = vs_spv;
            sd.fragment_spirv = ps_spv;
            sd.vertex_bindings = bindings;
            sd.vertex_attributes = attrs;
            sd.color_format = rhi::TextureFormat::Unknown;
            sd.depth_format = rhi::TextureFormat::D32Float;
            sd.samples = rhi::SampleCount::Count1;
            sd.cull_mode = cull;
            sd.front_face_ccw = true;
            sd.depth_test_enable = true;
            sd.depth_write_enable = true;
            sd.depth_compare = rhi::DepthCompare::LessEqual;
            sd.depth_bias_enable = true;
            sd.depth_bias_constant = 1.25f;
            sd.depth_bias_slope = 1.75f;
            return rhi.create_graphics_pipeline(sd);
        };
        if (auto r = assign_pipe(
                m_impl->shadow_world_pipe, m_impl->vk_shadow_world_pipe,
                make_shadow_pipe(m_impl->shadow_world_vs_spv, {}, world_bindings, world_attrs, rhi::CullMode::Back));
            !r) {
            shutdown();
            return r;
        }
        if (auto r = assign_pipe(m_impl->shadow_world_at_pipe, m_impl->vk_shadow_world_at_pipe,
                                 make_shadow_pipe(m_impl->shadow_world_vs_spv, m_impl->shadow_at_world_ps_spv,
                                                  world_bindings, world_attrs, rhi::CullMode::None));
            !r) {
            shutdown();
            return r;
        }
        if (auto r = assign_pipe(
                m_impl->shadow_prop_pipe, m_impl->vk_shadow_prop_pipe,
                make_shadow_pipe(m_impl->shadow_prop_vs_spv, {}, prop_bindings, prop_attrs, rhi::CullMode::Back));
            !r) {
            shutdown();
            return r;
        }
        if (auto r = assign_pipe(m_impl->shadow_prop_at_pipe, m_impl->vk_shadow_prop_at_pipe,
                                 make_shadow_pipe(m_impl->shadow_prop_vs_spv, m_impl->shadow_at_prop_ps_spv,
                                                  prop_bindings, prop_attrs, rhi::CullMode::None));
            !r) {
            shutdown();
            return r;
        }
        if (auto r = assign_pipe(m_impl->shadow_prop_skinned_pipe, m_impl->vk_shadow_prop_skinned_pipe,
                                 make_shadow_pipe(m_impl->shadow_prop_skinned_vs_spv, {}, skinned_prop_bindings,
                                                  skinned_prop_attrs, rhi::CullMode::Back));
            !r) {
            shutdown();
            return r;
        }
        if (auto r = assign_pipe(m_impl->shadow_prop_skinned_at_pipe, m_impl->vk_shadow_prop_skinned_at_pipe,
                                 make_shadow_pipe(m_impl->shadow_prop_skinned_vs_spv, m_impl->shadow_at_prop_ps_spv,
                                                  skinned_prop_bindings, skinned_prop_attrs, rhi::CullMode::None));
            !r) {
            shutdown();
            return r;
        }

        // Froxel volumetric compute pipelines
        rhi::ComputePipelineDesc fi_desc{};
        fi_desc.compute_spirv = *froxel_inject_cs;
        if (auto r = assign_pipe(m_impl->froxel_inject_pipe, m_impl->vk_froxel_inject_pipe,
                                 rhi.create_compute_pipeline(fi_desc));
            !r) {
            shutdown();
            return r;
        }
        rhi::ComputePipelineDesc fn_desc{};
        fn_desc.compute_spirv = *froxel_integrate_cs;
        if (auto r = assign_pipe(m_impl->froxel_integrate_pipe, m_impl->vk_froxel_integrate_pipe,
                                 rhi.create_compute_pipeline(fn_desc));
            !r) {
            shutdown();
            return r;
        }
        rhi::ComputePipelineDesc dfm_desc{};
        dfm_desc.compute_spirv = *depth_froxel_max_cs;
        if (auto r = assign_pipe(m_impl->depth_froxel_max_pipe, m_impl->vk_depth_froxel_max_pipe,
                                 rhi.create_compute_pipeline(dfm_desc));
            !r) {
            shutdown();
            return r;
        }
        rhi::ComputePipelineDesc dfm1x_desc{};
        dfm1x_desc.compute_spirv = *depth_froxel_max_1x_cs;
        if (auto r = assign_pipe(m_impl->depth_froxel_max_1x_pipe, m_impl->vk_depth_froxel_max_1x_pipe,
                                 rhi.create_compute_pipeline(dfm1x_desc));
            !r) {
            shutdown();
            return r;
        }
        if (bloom_spd_cs) {
            rhi::ComputePipelineDesc bspd_cs{};
            bspd_cs.compute_spirv = *bloom_spd_cs;
            if (auto r = assign_pipe(m_impl->bloom_spd_cs_pipe, m_impl->vk_bloom_spd_cs_pipe,
                                     rhi.create_compute_pipeline(bspd_cs));
                !r) {
                log::warn("Failed to create bloom_spd_cs pipeline ({}); falling back to multi-pass compute bloom",
                          r.error().message);
                m_impl->bloom_spd_cs_pipe = {};
                m_impl->vk_bloom_spd_cs_pipe = VK_NULL_HANDLE;
            }
        }
        rhi::ComputePipelineDesc bp_cs{};
        bp_cs.compute_spirv = *bloom_prefilter_cs;
        if (auto r = assign_pipe(m_impl->bloom_prefilter_cs_pipe, m_impl->vk_bloom_prefilter_cs_pipe,
                                 rhi.create_compute_pipeline(bp_cs));
            !r) {
            shutdown();
            return r;
        }
        rhi::ComputePipelineDesc bd_cs{};
        bd_cs.compute_spirv = *bloom_downsample_cs;
        if (auto r = assign_pipe(m_impl->bloom_downsample_cs_pipe, m_impl->vk_bloom_downsample_cs_pipe,
                                 rhi.create_compute_pipeline(bd_cs));
            !r) {
            shutdown();
            return r;
        }
        rhi::ComputePipelineDesc bu_cs{};
        bu_cs.compute_spirv = *bloom_upsample_cs;
        if (auto r = assign_pipe(m_impl->bloom_upsample_cs_pipe, m_impl->vk_bloom_upsample_cs_pipe,
                                 rhi.create_compute_pipeline(bu_cs));
            !r) {
            shutdown();
            return r;
        }

        // Screen-space godray & volumetric composite pipelines
        rhi::GraphicsPipelineDesc gd{};
        gd.vertex_spirv = *tone_vs;
        gd.fragment_spirv = *godray_screen_ps;
        gd.color_format = rhi::TextureFormat::Rgba16Float;
        gd.depth_format = rhi::TextureFormat::Unknown;
        gd.samples = rhi::SampleCount::Count1;
        gd.cull_mode = rhi::CullMode::None;
        gd.blend_mode = rhi::BlendMode::Opaque;
        if (auto r = assign_pipe(m_impl->godray_screen_pipe, m_impl->vk_godray_screen_pipe,
                                 rhi.create_graphics_pipeline(gd));
            !r) {
            shutdown();
            return r;
        }
        gd.fragment_spirv = *godray_screen_1x_ps;
        if (auto r = assign_pipe(m_impl->godray_screen_1x_pipe, m_impl->vk_godray_screen_1x_pipe,
                                 rhi.create_graphics_pipeline(gd));
            !r) {
            shutdown();
            return r;
        }
        rhi::GraphicsPipelineDesc gc{};
        gc.vertex_spirv = *tone_vs;
        gc.fragment_spirv = *bloom_upsample_ps;
        gc.color_format = m_impl->hdr_format;
        gc.depth_format = rhi::TextureFormat::Unknown;
        gc.samples = rhi::SampleCount::Count1;
        gc.cull_mode = rhi::CullMode::None;
        gc.blend_mode = rhi::BlendMode::Additive;
        if (auto r = assign_pipe(m_impl->godray_composite_pipe, m_impl->vk_godray_composite_pipe,
                                 rhi.create_graphics_pipeline(gc));
            !r) {
            shutdown();
            return r;
        }
        rhi::GraphicsPipelineDesc vc{};
        vc.vertex_spirv = *tone_vs;
        vc.fragment_spirv = *vol_composite_ps;
        vc.color_format = m_impl->hdr_format;
        vc.depth_format = rhi::TextureFormat::Unknown;
        vc.samples = rhi::SampleCount::Count1;
        vc.cull_mode = rhi::CullMode::None;
        vc.blend_mode = rhi::BlendMode::PremultVolumetric;
        if (auto r = assign_pipe(m_impl->vol_composite_pipe, m_impl->vk_vol_composite_pipe,
                                 rhi.create_graphics_pipeline(vc));
            !r) {
            shutdown();
            return r;
        }
        vc.fragment_spirv = *vol_composite_1x_ps;
        if (auto r = assign_pipe(m_impl->vol_composite_1x_pipe, m_impl->vk_vol_composite_1x_pipe,
                                 rhi.create_graphics_pipeline(vc));
            !r) {
            shutdown();
            return r;
        }
    }

    // Create initial targets matching current swapchain size (if non-zero)
    if (auto sr = m_impl->ensure_shadow_resources(); !sr) {
        shutdown();
        return sr;
    }
    if (rhi.swapchain_width() > 0 && rhi.swapchain_height() > 0) {
        if (auto r = resize_targets(rhi.swapchain_width(), rhi.swapchain_height()); !r) {
            shutdown();
            return r;
        }
    }

    log::info("WorldRenderer initialized (HDR {}, {}x MSAA)",
              m_impl->hdr_format == rhi::TextureFormat::B10G11R11Float ? "B10G11R11F" : "RGBA16F",
              static_cast<uint32_t>(m_impl->active_samples));
    return {};
}

VoidResult WorldRenderer::apply_graphics_config(const GraphicsConfig& cfg) {
    if (!m_impl || !m_impl->rhi) {
        return make_error(ErrorCode::Internal, "WorldRenderer not initialized");
    }

    bool waited_idle = false;
    auto ensure_idle = [&]() {
        if (!waited_idle) {
            m_impl->rhi->wait_idle();
            waited_idle = true;
        }
    };

    if (cfg.texture_filtering != m_impl->graphics.texture_filtering) {
        ensure_idle();
        if (auto r = m_impl->rhi->set_texture_filter(to_rhi_texture_filter(cfg.texture_filtering)); !r) {
            return r;
        }
    }

    const rhi::SampleCount requested = to_rhi_sample_count(cfg.anti_aliasing);
    const rhi::SampleCount effective = m_impl->rhi->clamp_supported_msaa(requested, m_impl->hdr_format);
    if (effective != requested) {
        log::warn("Requested {}x MSAA unsupported on GPU; clamped to {}x MSAA", static_cast<uint32_t>(requested),
                  static_cast<uint32_t>(effective));
    }

    if (effective != m_impl->active_samples) {
        ensure_idle();
        const uint32_t cur_w = m_impl->target_width;
        const uint32_t cur_h = m_impl->target_height;
        if (auto r = m_impl->rebuild_msaa_pipelines(effective); !r) {
            return r;
        }
        m_impl->rhi->save_pipeline_cache();
        if (cur_w > 0 && cur_h > 0) {
            if (auto r = m_impl->recreate_targets_locked(cur_w, cur_h); !r) {
                return r;
            }
        }
        log::info("WorldRenderer switched AA in-place to {}x MSAA", static_cast<uint32_t>(effective));
    }

    if (cfg.anti_aliasing == AntiAliasingMode::EdgeAa) {
        const uint32_t out_w = m_impl->rhi->swapchain_width();
        const uint32_t out_h = m_impl->rhi->swapchain_height();
        if (out_w > 0 && out_h > 0) {
            ensure_idle();
            if (auto r = m_impl->ensure_post_aa_target(out_w, out_h); !r) {
                log::warn("Failed to allocate Edge AA target ({}x{}): {}", out_w, out_h, r.error().message);
                return r;
            }
        }
    } else if (m_impl->post_aa_tex.is_valid()) {
        ensure_idle();
        m_impl->destroy_post_aa_target();
    }

    const bool shadows_changed = cfg.shadow_quality != m_impl->graphics.shadow_quality;
    const bool ddgi_changed = cfg.ddgi_quality != m_impl->graphics.ddgi_quality;
    m_impl->graphics = cfg;
    m_impl->froxel_history_reset_pending = true;
    m_impl->rt_history_reset_pending = true;
    if (ddgi_changed) {
        m_impl->ddgi_failed_quality.reset();
    }

    if (shadows_changed) {
        ensure_idle();
        if (auto sr = m_impl->ensure_shadow_resources(); !sr) {
            return sr;
        }
    }
    const bool ddgi_latched_failed =
        m_impl->ddgi_failed_quality.has_value() && *m_impl->ddgi_failed_quality == cfg.ddgi_quality;
    if (ddgi_changed ||
        (cfg.ddgi_quality != DdgiQuality::Off && !ddgi_latched_failed && m_impl->rhi->supports_ray_tracing() &&
         !m_impl->ddgi_volume.is_ready())) {
        ensure_idle();
        if (auto dr = m_impl->ensure_ddgi_resources(); !dr) {
            m_impl->ddgi_failed_quality = cfg.ddgi_quality;
            return dr;
        }
        m_impl->ddgi_failed_quality.reset();
    }
    if (m_impl->target_width > 0 && m_impl->target_height > 0) {
        ensure_idle();
        if (auto vr = m_impl->ensure_volumetric_resources(m_impl->target_width, m_impl->target_height); !vr) {
            return vr;
        }
    }

    if ((m_impl->scene_has_water || m_impl->scene_has_refract) && m_impl->target_width > 0 &&
        m_impl->target_height > 0) {
        const uint32_t want_rw = (cfg.water_reflection_quality == WaterReflectionQuality::High)
                                     ? m_impl->target_width
                                     : std::max(1u, m_impl->target_width / 2u);
        const uint32_t want_rh = (cfg.water_reflection_quality == WaterReflectionQuality::High)
                                     ? m_impl->target_height
                                     : std::max(1u, m_impl->target_height / 2u);
        if (m_impl->refl_width != want_rw || m_impl->refl_height != want_rh) {
            ensure_idle();
            if (auto r = m_impl->ensure_water_targets(); !r) {
                return r;
            }
            log::info("WorldRenderer switched water reflection target to {}x{} ({})", m_impl->refl_width,
                      m_impl->refl_height,
                      cfg.water_reflection_quality == WaterReflectionQuality::High ? "full-res" : "half-res");
        }
    }
    if (m_impl->lut_cached_preset != m_impl->graphics.color_grade ||
        m_impl->lut_cached_path != m_impl->graphics.lut_path) {
        ensure_idle();
        m_impl->ensure_lut_texture();
    }
    return {};
}

const GraphicsConfig& WorldRenderer::graphics_config() const noexcept {
    static const GraphicsConfig k_default{};
    return m_impl ? m_impl->graphics : k_default;
}

rhi::SampleCount WorldRenderer::effective_sample_count() const noexcept {
    return m_impl ? m_impl->active_samples : rhi::SampleCount::Count4;
}

void WorldRenderer::set_thread_pool(ThreadPool* pool) noexcept {
    if (m_impl) {
        m_impl->thread_pool = pool;
    }
}

void WorldRenderer::set_map_override(std::optional<MapVisualOverride> ov) {
    if (m_impl) {
        m_impl->map_override = std::move(ov);
        m_impl->froxel_history_reset_pending = true;
    }
}

void WorldRenderer::shutdown() {
    if (!m_impl || !m_impl->rhi) return;
    m_impl->rhi->wait_idle();
    m_impl->destroy_scene_resources();
    m_impl->destroy_shadow_resources();
    m_impl->destroy_volumetric_resources();
    m_impl->destroy_targets();
    m_impl->destroy_pipelines();
    if (m_impl->lut_tex.is_valid()) {
        m_impl->rhi->destroy_texture(m_impl->lut_tex);
        m_impl->lut_tex = {};
        m_impl->lut_bindless = 0xFFFFFFFFu;
        m_impl->lut_size = 0.0f;
    }
    if (m_impl->cubemap_probes_buffer.is_valid()) {
        m_impl->rhi->destroy_buffer(m_impl->cubemap_probes_buffer);
        m_impl->cubemap_probes_buffer = {};
    }
    if (m_impl->dummy_cubemap_probes_buffer.is_valid()) {
        m_impl->rhi->destroy_buffer(m_impl->dummy_cubemap_probes_buffer);
        m_impl->dummy_cubemap_probes_buffer = {};
    }
    if (m_impl->shadow_slots_buffer.is_valid()) {
        m_impl->rhi->destroy_buffer(m_impl->shadow_slots_buffer);
        m_impl->shadow_slots_buffer = {};
    }
    if (m_impl->particle_instances_buffer.is_valid()) {
        m_impl->rhi->destroy_buffer(m_impl->particle_instances_buffer);
        m_impl->particle_instances_buffer = {};
    }
    m_impl->particle_instances_mapped = nullptr;
    m_impl->vk_particle_instances_buf = VK_NULL_HANDLE;
    if (m_impl->indirect_cmds_buffer.is_valid()) {
        m_impl->rhi->destroy_buffer(m_impl->indirect_cmds_buffer);
        m_impl->indirect_cmds_buffer = {};
    }
    m_impl->indirect_cmds_mapped = nullptr;
    m_impl->vk_indirect_cmds_buf = VK_NULL_HANDLE;
    if (m_impl->prop_draws_buffer.is_valid()) {
        m_impl->rhi->destroy_buffer(m_impl->prop_draws_buffer);
        m_impl->prop_draws_buffer = {};
    }
    m_impl->prop_draws_mapped = nullptr;
    if (m_impl->world_draws_buffer.is_valid()) {
        m_impl->rhi->destroy_buffer(m_impl->world_draws_buffer);
        m_impl->world_draws_buffer = {};
    }
    m_impl->world_draws_mapped = nullptr;
    if (m_impl->bone_matrices_buffer.is_valid()) {
        m_impl->rhi->destroy_buffer(m_impl->bone_matrices_buffer);
        m_impl->bone_matrices_buffer = {};
    }
    m_impl->bone_matrices_mapped = nullptr;
    if (m_impl->cluster_indices_buffer.is_valid()) {
        m_impl->rhi->destroy_buffer(m_impl->cluster_indices_buffer);
        m_impl->cluster_indices_buffer = {};
    }
    if (m_impl->cluster_grid_buffer.is_valid()) {
        m_impl->rhi->destroy_buffer(m_impl->cluster_grid_buffer);
        m_impl->cluster_grid_buffer = {};
    }
    if (m_impl->cluster_aabb_buffer.is_valid()) {
        m_impl->rhi->destroy_buffer(m_impl->cluster_aabb_buffer);
        m_impl->cluster_aabb_buffer = {};
    }
    if (m_impl->lights_buffer.is_valid()) {
        m_impl->rhi->destroy_buffer(m_impl->lights_buffer);
        m_impl->lights_buffer = {};
    }
    if (m_impl->exposure_buffer.is_valid()) {
        m_impl->rhi->destroy_buffer(m_impl->exposure_buffer);
        m_impl->exposure_buffer = {};
    }
    if (m_impl->frame_globals_buffer.is_valid()) {
        m_impl->rhi->destroy_buffer(m_impl->frame_globals_buffer);
        m_impl->frame_globals_buffer = {};
    }
    if (m_impl->dummy_water_mat_buffer.is_valid()) {
        m_impl->rhi->destroy_buffer(m_impl->dummy_water_mat_buffer);
        m_impl->dummy_water_mat_buffer = {};
    }
    if (m_impl->dummy_prop_light_buffer.is_valid()) {
        m_impl->rhi->destroy_buffer(m_impl->dummy_prop_light_buffer);
        m_impl->dummy_prop_light_buffer = {};
    }
    if (m_impl->white_fallback_tex.is_valid()) {
        m_impl->rhi->destroy_texture(m_impl->white_fallback_tex);
        m_impl->white_fallback_tex = {};
    }
    m_impl->ddgi_failed_quality.reset();
    m_impl->rhi = nullptr;
    m_initial_camera.reset();
    m_stats = {};
}

VoidResult WorldRenderer::resize_targets(uint32_t width, uint32_t height) {
    if (!m_impl || !m_impl->rhi) {
        return make_error(ErrorCode::Internal, "WorldRenderer not initialized");
    }
    if (width == 0 || height == 0) return {};
    if (width == m_impl->target_width && height == m_impl->target_height) return {};

    m_impl->rhi->wait_idle();
    return m_impl->recreate_targets_locked(width, height);
}

VoidResult WorldRenderer::prepare_output_target(uint32_t width, uint32_t height) {
    if (!m_impl || !m_impl->rhi) {
        return make_error(ErrorCode::Internal, "WorldRenderer not initialized");
    }
    if (m_impl->graphics.anti_aliasing != AntiAliasingMode::EdgeAa) {
        if (m_impl->post_aa_tex.is_valid()) {
            m_impl->rhi->wait_idle();
            m_impl->destroy_post_aa_target();
        }
        return {};
    }
    if (width == 0 || height == 0) return {};
    if (m_impl->post_aa_tex.is_valid() && m_impl->post_aa_width == width && m_impl->post_aa_height == height) {
        return {};
    }
    return m_impl->ensure_post_aa_target(width, height);
}

} // namespace slw::renderer
