#include "world_renderer_internal.hpp"

namespace slw::renderer {

namespace {

inline uint32_t pack_unorm16x2(float u, float v) noexcept {
    return static_cast<uint32_t>(pack_unorm16(u)) | (static_cast<uint32_t>(pack_unorm16(v)) << 16u);
}

} // namespace

void WorldRenderer::Impl::upload_and_draw_particles(VkCommandBuffer cmd,
                                                    std::span<const DynamicParticleState> particles, bool is_sky3d,
                                                    const glm::mat4& view_proj, const glm::vec3& cam_pos,
                                                    const glm::vec3& cam_right, const glm::vec3& cam_up,
                                                    uint32_t& io_draw_calls, uint32_t& io_pipe_binds,
                                                    uint32_t& io_push_bytes) {
    if (particles.empty() || !particle_instances_mapped || vk_particle_instances_buf == VK_NULL_HANDLE) {
        return;
    }
    if (particle_instance_cursor >= k_max_gpu_particles_per_frame) {
        return;
    }

    scratch_particle_alpha_sort.clear();
    scratch_particle_alpha_gpu.clear();
    scratch_particle_additive_gpu.clear();

    for (const DynamicParticleState& p : particles) {
        const bool p_sky3d = (p.flags & k_particle_render_flag_sky3d) != 0u;
        if (p_sky3d != is_sky3d) continue;
        if (!(p.alpha > 1e-4f) || !(p.size > 1e-5f)) continue;
        if (!std::isfinite(p.pos.x) || !std::isfinite(p.pos.y) || !std::isfinite(p.pos.z)) continue;
        if ((p.flags & (k_particle_render_flag_ribbon | k_particle_render_flag_world_aligned)) != 0u &&
            (!std::isfinite(p.end.x) || !std::isfinite(p.end.y) || !std::isfinite(p.end.z))) {
            continue;
        }

        uint32_t tex_index = 0xFFFFFFFFu;
        float overbright = 1.0f;
        float add_self = 0.0f;
        bool mat_additive = false;
        if (p.material_index < gpu_materials.size()) {
            const GpuMaterial& gm = gpu_materials[p.material_index];
            overbright = gm.overbright_factor;
            add_self = gm.add_self;
            mat_additive = gm.additive;
            if (!gm.base_frame_bindless.empty()) {
                tex_index = gm.base_frame_bindless[static_cast<size_t>(p.frame_index) % gm.base_frame_bindless.size()];
            } else if (gm.has_base_tex) {
                tex_index = gm.base_tex_bindless;
            }
        }

        const bool is_additive = ((p.flags & k_particle_render_flag_additive) != 0u) || mat_additive;
        const bool is_ribbon = (p.flags & k_particle_render_flag_ribbon) != 0u;
        const bool is_world_aligned = (p.flags & k_particle_render_flag_world_aligned) != 0u;

        uint32_t gpu_flags = 0u;
        if (is_additive) gpu_flags |= k_particle_render_flag_additive;
        if (is_ribbon) gpu_flags |= k_particle_render_flag_ribbon;
        if (is_world_aligned) gpu_flags |= k_particle_render_flag_world_aligned;
        if (is_sky3d) gpu_flags |= k_particle_render_flag_sky3d;

        GpuParticleInstance inst{};
        inst.pos = p.pos;
        inst.size = p.size;
        inst.axis = is_ribbon ? (p.end - p.pos) : (is_world_aligned ? p.end : glm::vec3(0.0f));
        inst.rot_or_mode = p.rot;
        inst.packed_color_rg = pack_half2(p.color.r, p.color.g);
        inst.packed_color_ba = pack_half2(p.color.b, p.alpha);
        inst.packed_uv_min = pack_unorm16x2(p.uv_rect.x, p.uv_rect.y);
        inst.packed_uv_max = pack_unorm16x2(p.uv_rect.z, p.uv_rect.w);
        inst.tex_index = tex_index;
        inst.flags = gpu_flags;
        inst.overbright = overbright;
        inst.add_self = add_self;

        if (is_additive) {
            scratch_particle_additive_gpu.push_back(inst);
        } else {
            const glm::vec3 sort_pos = is_ribbon ? (0.5f * (p.pos + p.end)) : p.pos;
            const glm::vec3 d = sort_pos - cam_pos;
            const uint32_t idx = static_cast<uint32_t>(scratch_particle_alpha_gpu.size());
            scratch_particle_alpha_gpu.push_back(inst);
            scratch_particle_alpha_sort.push_back(ParticleSortItem{ glm::dot(d, d), idx });
        }
    }

    if (scratch_particle_alpha_gpu.empty() && scratch_particle_additive_gpu.empty()) {
        return;
    }

    // Sort alpha-blended particles back-to-front by squared distance to camera.
    std::sort(scratch_particle_alpha_sort.begin(), scratch_particle_alpha_sort.end(),
              [](const ParticleSortItem& a, const ParticleSortItem& b) noexcept { return a.dist_sq > b.dist_sq; });

    const uint32_t slot_base = draw_ring_slot * k_max_gpu_particles_per_frame;
    const uint32_t remaining = k_max_gpu_particles_per_frame - particle_instance_cursor;
    const uint32_t alpha_count =
        std::min<uint32_t>(static_cast<uint32_t>(scratch_particle_alpha_sort.size()), remaining);
    const uint32_t alpha_first = slot_base + particle_instance_cursor;
    for (uint32_t i = 0u; i < alpha_count; ++i) {
        particle_instances_mapped[alpha_first + i] = scratch_particle_alpha_gpu[scratch_particle_alpha_sort[i].index];
    }
    particle_instance_cursor += alpha_count;

    const uint32_t remaining_add = k_max_gpu_particles_per_frame - particle_instance_cursor;
    const uint32_t additive_count =
        std::min<uint32_t>(static_cast<uint32_t>(scratch_particle_additive_gpu.size()), remaining_add);
    const uint32_t additive_first = slot_base + particle_instance_cursor;
    if (additive_count > 0u) {
        std::memcpy(particle_instances_mapped + additive_first, scratch_particle_additive_gpu.data(),
                    static_cast<size_t>(additive_count) * sizeof(GpuParticleInstance));
        particle_instance_cursor += additive_count;
    }

    if (alpha_count == 0u && additive_count == 0u) {
        return;
    }

    const VkPipelineLayout layout = rhi->shared_pipeline_layout();
    ParticlePushConstants pc{};
    pc.view_proj = view_proj;
    pc.cam_right_and_pad = glm::vec4(cam_right, 0.0f);
    pc.cam_up_and_pad = glm::vec4(cam_up, 0.0f);
    pc.cam_pos_and_flags = glm::vec4(cam_pos, is_sky3d ? 1.0f : 0.0f);

    vkCmdPushConstants(cmd, layout,
                       VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT, 0,
                       sizeof(pc), &pc);
    io_push_bytes += static_cast<uint32_t>(sizeof(pc));

    const VkDeviceSize vb_offset = 0;
    vkCmdBindVertexBuffers(cmd, 0u, 1u, &vk_particle_instances_buf, &vb_offset);

    if (alpha_count > 0u && vk_particle_alpha_pipe != VK_NULL_HANDLE) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, vk_particle_alpha_pipe);
        io_pipe_binds += 1u;
        vkCmdDraw(cmd, 6u, alpha_count, 0u, alpha_first);
        io_draw_calls += 1u;
    }

    if (additive_count > 0u && vk_particle_additive_pipe != VK_NULL_HANDLE) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, vk_particle_additive_pipe);
        io_pipe_binds += 1u;
        vkCmdDraw(cmd, 6u, additive_count, 0u, additive_first);
        io_draw_calls += 1u;
    }
}

} // namespace slw::renderer
