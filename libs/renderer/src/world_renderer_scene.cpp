#include "world_renderer_internal.hpp"
#include "compact_indices.hpp"
#include "prop_tint.hpp"
#include "slw/core/binary_reader.hpp"

namespace slw::renderer {

VoidResult WorldRenderer::upload_scene(const scene::WorldScene& scene) {
    if (!m_impl || !m_impl->rhi) {
        return make_error(ErrorCode::Internal, "WorldRenderer not initialized");
    }

    m_impl->destroy_scene_resources();
    m_initial_camera.reset();
    m_stats = {};

    auto fail_cleanup = [&]() {
        (void)m_impl->rhi->end_upload_batch();
        m_impl->rhi->trim_upload_staging();
        m_impl->destroy_scene_resources();
        m_initial_camera.reset();
        m_stats = {};
    };

    m_impl->rhi->begin_upload_batch();

    m_impl->monitor_cameras = formats::resolve_monitor_cameras(scene.entities);
    if (!m_impl->monitor_cameras.empty() &&
        std::ranges::any_of(scene.materials, [](const auto& material) { return material.monitor_slate; })) {
        if (auto target_result = m_impl->create_monitor_targets(m_impl->monitor_cameras.front().resolution);
            !target_result) {
            const auto error = target_result.error();
            fail_cleanup();
            return std::unexpected(error);
        }
    }

    const uint32_t rt_as_input_flags =
        m_impl->rhi->supports_ray_tracing()
            ? (rhi::k_buffer_usage_device_address | rhi::k_buffer_usage_accel_input | rhi::k_buffer_usage_storage)
            : 0u;
    std::vector<int32_t> prop_offsets(scene.prop_batches.size());
    size_t original_bytes = 0;
    size_t uploaded_bytes = 0;
    auto upload_index_buffer = [&](std::span<const uint32_t> src, rhi::IndexType& type, bool props = false,
                                   bool skinned = false) {
        auto packed = props ? detail::compact_indices(src, scene.prop_batches, skinned) : detail::compact_indices(src);
        auto data = std::as_bytes(src);
        type = rhi::IndexType::Uint32;
        if (!packed.indices.empty()) {
            type = rhi::IndexType::Uint16;
            data = std::as_bytes(std::span<const uint16_t>(packed.indices));
            for (size_t i = 0; i < packed.vertex_offsets.size(); ++i) {
                if (scene.prop_batches[i].is_skinned == skinned) prop_offsets[i] = packed.vertex_offsets[i];
            }
        }
        original_bytes += src.size_bytes();
        uploaded_bytes += data.size();
        rhi::BufferDesc desc{};
        desc.size_bytes = data.size();
        desc.usage = rhi::k_buffer_usage_index | rt_as_input_flags;
        desc.host_visible = false;
        return m_impl->rhi->create_buffer(desc, data);
    };

    // 1. Pack & upload compact GpuWorldVertex buffer (64 B -> 32 B)
    if (!scene.vertices.empty()) {
        std::vector<GpuWorldVertex> gpu_verts;
        gpu_verts.reserve(scene.vertices.size());
        for (const auto& v : scene.vertices) {
            gpu_verts.push_back(pack_world_vertex(v));
        }
        rhi::BufferDesc vb_desc{};
        vb_desc.size_bytes = static_cast<uint64_t>(gpu_verts.size()) * sizeof(GpuWorldVertex);
        vb_desc.usage = rhi::k_buffer_usage_vertex | rt_as_input_flags;
        vb_desc.host_visible = false;
        auto vb_res = m_impl->rhi->create_buffer(vb_desc, std::as_bytes(std::span<const GpuWorldVertex>(gpu_verts)));
        if (!vb_res) {
            fail_cleanup();
            return std::unexpected(vb_res.error());
        }
        m_impl->vertex_buffer = *vb_res;
    }

    // 1b. Merge static coplanar water batches at GPU upload time (zero SLWC disk-cache changes).
    std::vector<scene::DrawBatch> merged_batches;
    std::vector<uint32_t> merged_indices_storage;
    std::span<const scene::DrawBatch> upload_batches = scene.batches;
    std::span<const uint32_t> upload_indices = scene.indices;
    uint32_t merged_water_before = 0u;
    uint32_t merged_water_after = 0u;
    if (scene.has_water && !scene.batches.empty() && !scene.indices.empty()) {
        struct WaterMergeKey {
            uint32_t material_index = 0u;
            uint32_t env_cubemap_idx = scene::k_invalid_index;
            int32_t plane_z_q4 = 0;
            bool is_3d_skybox = false;
            bool is_horizontal_water = false;

            bool operator==(const WaterMergeKey&) const noexcept = default;
        };
        struct WaterMergeKeyHash {
            size_t operator()(const WaterMergeKey& k) const noexcept {
                size_t h = util::fnv1a_32_update(util::k_fnv1a_32_basis, k.material_index);
                h = util::fnv1a_32_update(static_cast<uint32_t>(h), k.env_cubemap_idx);
                h = util::fnv1a_32_update(static_cast<uint32_t>(h), static_cast<uint32_t>(k.plane_z_q4));
                h = util::fnv1a_32_update(static_cast<uint32_t>(h),
                                          (k.is_3d_skybox ? 1u : 0u) | (k.is_horizontal_water ? 2u : 0u));
                return h;
            }
        };

        std::unordered_map<WaterMergeKey, std::vector<size_t>, WaterMergeKeyHash> water_groups;
        merged_batches.reserve(scene.batches.size());
        for (size_t i = 0; i < scene.batches.size(); ++i) {
            const auto& b = scene.batches[i];
            if (b.is_water && b.entity_id == scene::k_invalid_index && b.index_count > 0u &&
                static_cast<uint64_t>(b.first_index) + b.index_count <= scene.indices.size()) {
                WaterMergeKey key{};
                key.material_index = b.material_index;
                key.env_cubemap_idx = b.env_map_cubemap_idx;
                key.plane_z_q4 = static_cast<int32_t>(std::lround(b.water_plane_z * 4.0f));
                key.is_3d_skybox = b.is_3d_skybox;
                key.is_horizontal_water = b.is_horizontal_water;
                water_groups[key].push_back(i);
                merged_water_before += 1u;
            } else {
                merged_batches.push_back(b);
            }
        }

        if (!water_groups.empty()) {
            merged_indices_storage.assign(scene.indices.begin(), scene.indices.end());
            for (const auto& [key, indices_list] : water_groups) {
                if (indices_list.size() == 1u) {
                    merged_batches.push_back(scene.batches[indices_list[0]]);
                    merged_water_after += 1u;
                    continue;
                }
                scene::DrawBatch mb = scene.batches[indices_list[0]];
                mb.first_index = static_cast<uint32_t>(merged_indices_storage.size());
                mb.index_count = 0u;
                mb.cluster = -1; // Merged coplanar sheet spans multiple BSP clusters; frustum cull handles visibility.
                mb.water_approx_area = 0.0f;
                for (size_t bi : indices_list) {
                    const auto& src = scene.batches[bi];
                    merged_indices_storage.insert(merged_indices_storage.end(), scene.indices.begin() + src.first_index,
                                                  scene.indices.begin() + src.first_index + src.index_count);
                    mb.index_count += src.index_count;
                    mb.bounds_min = glm::min(mb.bounds_min, src.bounds_min);
                    mb.bounds_max = glm::max(mb.bounds_max, src.bounds_max);
                    mb.water_approx_area += src.water_approx_area;
                }
                mb.sort_center = 0.5f * (mb.bounds_min + mb.bounds_max);
                merged_batches.push_back(mb);
                merged_water_after += 1u;
            }
            upload_batches = merged_batches;
            upload_indices = merged_indices_storage;
        }
    }

    // 2. Upload index buffer (+ dedicated compact water VB/IB with octahedral tangents)
    if (scene.has_water && !scene.vertices.empty() && !upload_indices.empty()) {
        if (merged_batches.empty()) {
            merged_batches.assign(upload_batches.begin(), upload_batches.end());
            upload_batches = merged_batches;
        }
        std::vector<GpuWaterVertex> water_verts;
        std::vector<uint32_t> water_indices;
        std::unordered_map<uint32_t, uint32_t> water_remap;
        for (auto& b : merged_batches) {
            if (!b.is_water || b.index_count == 0u) continue;
            if (static_cast<uint64_t>(b.first_index) + b.index_count > upload_indices.size()) continue;
            const uint32_t new_first = static_cast<uint32_t>(water_indices.size());
            for (uint32_t k = 0; k < b.index_count; ++k) {
                const uint32_t old_vi = upload_indices[b.first_index + k];
                auto [it, inserted] = water_remap.emplace(old_vi, static_cast<uint32_t>(water_verts.size()));
                if (inserted && old_vi < scene.vertices.size()) {
                    water_verts.push_back(pack_water_vertex(scene.vertices[old_vi]));
                } else if (inserted) {
                    water_verts.push_back(GpuWaterVertex{});
                }
                water_indices.push_back(it->second);
            }
            b.first_index = new_first;
        }
        if (!water_verts.empty() && !water_indices.empty()) {
            rhi::BufferDesc wvb_desc{};
            wvb_desc.size_bytes = static_cast<uint64_t>(water_verts.size()) * sizeof(GpuWaterVertex);
            wvb_desc.usage = rhi::k_buffer_usage_vertex;
            wvb_desc.host_visible = false;
            auto wvb_res =
                m_impl->rhi->create_buffer(wvb_desc, std::as_bytes(std::span<const GpuWaterVertex>(water_verts)));
            if (!wvb_res) {
                fail_cleanup();
                return std::unexpected(wvb_res.error());
            }
            m_impl->water_vertex_buffer = *wvb_res;

            auto wib_res = upload_index_buffer(water_indices, m_impl->water_index_type);
            if (!wib_res) {
                fail_cleanup();
                return std::unexpected(wib_res.error());
            }
            m_impl->water_index_buffer = *wib_res;
        }
    }

    if (!upload_indices.empty()) {
        auto ib_res = upload_index_buffer(upload_indices, m_impl->world_index_type);
        if (!ib_res) {
            fail_cleanup();
            return std::unexpected(ib_res.error());
        }
        m_impl->index_buffer = *ib_res;
        m_impl->index_count = static_cast<uint32_t>(upload_indices.size());
    }

    // 2b. Pack & upload compact static prop vertex/index buffers (44 B -> 28 B) and lighting storage buffer (Set 0, binding 2)
    if (!scene.prop_vertices.empty()) {
        std::vector<GpuPropVertex> gpu_prop_verts;
        gpu_prop_verts.reserve(scene.prop_vertices.size());
        for (const auto& v : scene.prop_vertices) {
            gpu_prop_verts.push_back(pack_prop_vertex(v));
        }
        rhi::BufferDesc pvb_desc{};
        pvb_desc.size_bytes = static_cast<uint64_t>(gpu_prop_verts.size()) * sizeof(GpuPropVertex);
        pvb_desc.usage = rhi::k_buffer_usage_vertex | rt_as_input_flags;
        pvb_desc.host_visible = false;
        auto pvb_res =
            m_impl->rhi->create_buffer(pvb_desc, std::as_bytes(std::span<const GpuPropVertex>(gpu_prop_verts)));
        if (!pvb_res) {
            fail_cleanup();
            return std::unexpected(pvb_res.error());
        }
        m_impl->prop_vertex_buffer = *pvb_res;
    }

    if (!scene.prop_indices.empty()) {
        auto pib_res = upload_index_buffer(scene.prop_indices, m_impl->prop_index_type, true);
        if (!pib_res) {
            fail_cleanup();
            return std::unexpected(pib_res.error());
        }
        m_impl->prop_index_buffer = *pib_res;
    }

    // 2c. Pack & upload compact GPU-skinned prop vertex/index buffers (64 B -> 32 B)
    if (!scene.skinned_vertices.empty()) {
        std::vector<GpuSkinnedVertex> gpu_skinned_verts;
        gpu_skinned_verts.reserve(scene.skinned_vertices.size());
        for (const auto& v : scene.skinned_vertices) {
            gpu_skinned_verts.push_back(pack_skinned_vertex(v));
        }
        rhi::BufferDesc svb_desc{};
        svb_desc.size_bytes = static_cast<uint64_t>(gpu_skinned_verts.size()) * sizeof(GpuSkinnedVertex);
        svb_desc.usage =
            rhi::k_buffer_usage_vertex | (m_impl->rhi->supports_ray_tracing() ? rhi::k_buffer_usage_storage : 0u);
        svb_desc.host_visible = false;
        auto svb_res =
            m_impl->rhi->create_buffer(svb_desc, std::as_bytes(std::span<const GpuSkinnedVertex>(gpu_skinned_verts)));
        if (!svb_res) {
            fail_cleanup();
            return std::unexpected(svb_res.error());
        }
        m_impl->skinned_vertex_buffer = *svb_res;
    }
    if (!scene.skinned_indices.empty()) {
        auto sib_res = upload_index_buffer(scene.skinned_indices, m_impl->skinned_index_type, true, true);
        if (!sib_res) {
            fail_cleanup();
            return std::unexpected(sib_res.error());
        }
        m_impl->skinned_index_buffer = *sib_res;
    }
    log::info("Index buffers: {} bytes uploaded ({} bytes before packing)", uploaded_bytes, original_bytes);
    m_impl->skeletons = scene.skeletons;

    if (scene.prop_batches.empty()) {
        m_impl->rhi->bind_global_storage_buffer(m_impl->dummy_prop_light_buffer);
    } else {
        std::vector<PropLightingEntryGpu> light_entries;
        light_entries.reserve(scene.prop_batches.size());
        for (const scene::PropBatch& pb : scene.prop_batches) {
            PropLightingEntryGpu entry{};
            for (size_t c = 0; c < 6; ++c) {
                entry.ambient_cube[c] = glm::vec4(pb.ambient_cube[c], 0.0f);
            }
            light_entries.push_back(entry);
        }
        rhi::BufferDesc plb_desc{};
        plb_desc.size_bytes = static_cast<uint64_t>(light_entries.size()) * sizeof(PropLightingEntryGpu);
        plb_desc.usage = rhi::k_buffer_usage_storage;
        plb_desc.host_visible = false;
        auto plb_res =
            m_impl->rhi->create_buffer(plb_desc, std::as_bytes(std::span<const PropLightingEntryGpu>(light_entries)));
        if (!plb_res) {
            fail_cleanup();
            return std::unexpected(plb_res.error());
        }
        m_impl->prop_light_buffer = *plb_res;
        m_impl->rhi->bind_global_storage_buffer(m_impl->prop_light_buffer);
    }

    // 3. Upload HDR RGBA16F lightmap atlas
    if (scene.lightmap_atlas.width > 0 && scene.lightmap_atlas.height > 0 &&
        !scene.lightmap_atlas.rgba16f_data.empty()) {
        rhi::TextureDesc lm_desc{};
        lm_desc.width = scene.lightmap_atlas.width;
        lm_desc.height = scene.lightmap_atlas.height;
        lm_desc.mip_levels = 1;
        lm_desc.format = rhi::TextureFormat::Rgba16Float;
        lm_desc.usage = rhi::k_texture_usage_sampled | rhi::k_texture_usage_transfer_dst;
        lm_desc.register_bindless = true;

        rhi::TextureSubresourceUpload up{};
        up.mip_level = 0;
        up.array_layer = 0;
        up.width = lm_desc.width;
        up.height = lm_desc.height;
        up.data = std::as_bytes(std::span<const uint16_t>(scene.lightmap_atlas.rgba16f_data));

        auto lm_res = m_impl->rhi->create_texture(lm_desc, std::span<const rhi::TextureSubresourceUpload>(&up, 1));
        if (!lm_res) {
            fail_cleanup();
            return std::unexpected(lm_res.error());
        }
        const uint32_t lm_idx = m_impl->rhi->get_bindless_index(*lm_res);
        if (lm_idx == rhi::k_invalid_bindless_index) {
            m_impl->rhi->destroy_texture(*lm_res);
            fail_cleanup();
            return make_error(ErrorCode::RhiError, "Lightmap atlas missing bindless slot");
        }
        m_impl->lightmap_tex = *lm_res;
        m_impl->lightmap_bindless = lm_idx;
    }

    // 4. Upload all decoded scene textures (2D + cubemaps, preserving full mip chain for frame 0)
    m_impl->scene_textures.resize(scene.textures.size());
    std::vector<uint32_t> tex_bindless(scene.textures.size(), m_impl->white_fallback_bindless);
    uint32_t uploaded_count = 0;
    uint32_t uploaded_cubemaps = 0;

    for (size_t i = 0; i < scene.textures.size(); ++i) {
        const scene::SceneTexture& st = scene.textures[i];
        if (!st.decoded || st.texture.slices.empty() || st.texture.pixel_data.empty()) {
            continue;
        }

        const rhi::TextureFormat vk_fmt = map_gpu_format(st.texture.gpu_format, st.is_srgb);
        std::vector<rhi::TextureSubresourceUpload> uploads;
        uint32_t max_mip = 0;
        const bool is_cube = st.is_cubemap && st.texture.header.is_cubemap();
        const uint32_t max_face = is_cube ? 6u : 1u;

        for (const auto& slice : st.texture.slices) {
            if (slice.frame != 0 || slice.face >= max_face) continue;
            if (slice.data_size == 0 || slice.data_offset + slice.data_size > st.texture.pixel_data.size()) continue;
            rhi::TextureSubresourceUpload u{};
            u.mip_level = slice.mip_level;
            u.array_layer = slice.face;
            u.width = std::max(1u, slice.width);
            u.height = std::max(1u, slice.height);
            u.data = std::span<const std::byte>(st.texture.pixel_data.data() + slice.data_offset, slice.data_size);
            uploads.push_back(u);
            max_mip = std::max(max_mip, slice.mip_level);
        }

        if (uploads.empty()) continue;

        rhi::TextureDesc td{};
        td.width = std::max<uint32_t>(1u, st.texture.header.width);
        td.height = std::max<uint32_t>(1u, st.texture.header.height);
        td.mip_levels = max_mip + 1u;
        td.array_layers = max_face;
        td.is_cubemap = is_cube;
        td.format = vk_fmt;
        td.usage = rhi::k_texture_usage_sampled | rhi::k_texture_usage_transfer_dst;
        td.register_bindless = true;

        auto tex_res = m_impl->rhi->create_texture(td, uploads);
        if (!tex_res) {
            log::warn("Skipping GPU upload for texture '{}': {}", st.vtf_path, tex_res.error().message);
            continue;
        }

        const uint32_t b_idx = m_impl->rhi->get_bindless_index(*tex_res);
        if (b_idx == rhi::k_invalid_bindless_index) {
            m_impl->rhi->destroy_texture(*tex_res);
            log::warn("Skipping texture '{}' due to invalid bindless slot", st.vtf_path);
            continue;
        }
        m_impl->scene_textures[i] = *tex_res;
        tex_bindless[i] = b_idx;
        if (is_cube) {
            uploaded_cubemaps += 1u;
        } else {
            uploaded_count += 1u;
        }
    }

    // 5. Build GPU material table (+ full fp32 water material SSBO table)
    m_impl->gpu_materials.reserve(scene.materials.size());
    m_impl->cpu_water_materials.clear();
    std::unordered_map<uint32_t, std::vector<uint32_t>> anim_frame_cache;
    for (const scene::SceneMaterial& m : scene.materials) {
        GpuMaterial gm{};
        const bool has_base_tex = m.base_texture_idx != scene::k_invalid_index &&
                                  m.base_texture_idx < m_impl->scene_textures.size() &&
                                  m_impl->scene_textures[m.base_texture_idx].is_valid();
        // A translucent LightmappedReflective sheet without albedo adds only the
        // masked reflection over a separately drawn floor.
        const bool reflection_overlay = m.shader == formats::ShaderKind::LightmappedReflective &&
                                        m.pass_kind == scene::RenderPassKind::Translucent && !has_base_tex;
        const bool screen_refract = m.shader == formats::ShaderKind::Refract && !has_base_tex;
        gm.has_base_tex = has_base_tex;
        gm.base_tex_bindless = has_base_tex ? tex_bindless[m.base_texture_idx] : m_impl->white_fallback_bindless;
        if (!has_base_tex && !reflection_overlay && !screen_refract && m.shader != formats::ShaderKind::Water &&
            m.shader != formats::ShaderKind::EyeRefract) {
            log::info("Material without baseTexture: '{}' (shader={})", m.vmt_path,
                      formats::shader_kind_name(m.shader));
        }
        if (m.base_texture2_idx != scene::k_invalid_index && m.base_texture2_idx < m_impl->scene_textures.size() &&
            m_impl->scene_textures[m.base_texture2_idx].is_valid()) {
            gm.base_tex2_bindless = tex_bindless[m.base_texture2_idx];
            gm.base_flags |= k_mat_flag_has_base2;
        } else {
            gm.base_tex2_bindless = gm.base_tex_bindless;
        }

        if (m.base_texture3_idx != scene::k_invalid_index && m.base_texture3_idx < m_impl->scene_textures.size() &&
            m_impl->scene_textures[m.base_texture3_idx].is_valid()) {
            gm.base_tex3_bindless = tex_bindless[m.base_texture3_idx];
        }
        if (m.base_texture4_idx != scene::k_invalid_index && m.base_texture4_idx < m_impl->scene_textures.size() &&
            m_impl->scene_textures[m.base_texture4_idx].is_valid()) {
            gm.base_tex4_bindless = tex_bindless[m.base_texture4_idx];
        }

        if (m.bump_texture_idx != scene::k_invalid_index && m.bump_texture_idx < m_impl->scene_textures.size() &&
            m_impl->scene_textures[m.bump_texture_idx].is_valid()) {
            gm.bump_tex_bindless = tex_bindless[m.bump_texture_idx];
            gm.base_flags |= k_mat_flag_has_bump;
            const auto b_fmt = scene.textures[m.bump_texture_idx].texture.gpu_format;
            // Only Rg8Snorm samples signed [-1, 1]; Bc5 maps to Bc5Unorm ([0, 1]) and must be decoded via * 2 - 1.
            if (b_fmt == formats::GpuTextureFormat::Rg8Snorm) {
                gm.base_flags |= k_mat_flag_bump_snorm;
            }
            if (m.ss_bump) {
                gm.base_flags |= k_mat_flag_ss_bump;
            }
        } else {
            gm.bump_tex_bindless = m_impl->white_fallback_bindless;
        }

        if (m.bump_texture2_idx != scene::k_invalid_index && m.bump_texture2_idx < m_impl->scene_textures.size() &&
            m_impl->scene_textures[m.bump_texture2_idx].is_valid()) {
            gm.bump_tex2_bindless = tex_bindless[m.bump_texture2_idx];
        }
        if (m.bump_texture3_idx != scene::k_invalid_index && m.bump_texture3_idx < m_impl->scene_textures.size() &&
            m_impl->scene_textures[m.bump_texture3_idx].is_valid()) {
            gm.bump_tex3_bindless = tex_bindless[m.bump_texture3_idx];
        }
        if (m.bump_texture4_idx != scene::k_invalid_index && m.bump_texture4_idx < m_impl->scene_textures.size() &&
            m_impl->scene_textures[m.bump_texture4_idx].is_valid()) {
            gm.bump_tex4_bindless = tex_bindless[m.bump_texture4_idx];
        }

        if (m.normal_texture_idx != scene::k_invalid_index && m.normal_texture_idx < m_impl->scene_textures.size() &&
            m_impl->scene_textures[m.normal_texture_idx].is_valid()) {
            gm.normal_tex_bindless = tex_bindless[m.normal_texture_idx];
            gm.base_flags |= k_mat_flag_has_normal;
            const auto n_fmt = scene.textures[m.normal_texture_idx].texture.gpu_format;
            if (n_fmt == formats::GpuTextureFormat::Rg8Snorm) {
                gm.base_flags |= k_mat_flag_normal_snorm;
            }
        } else {
            gm.normal_tex_bindless = gm.bump_tex_bindless;
        }

        if (m.env_map_cubemap_idx != scene::k_invalid_index && m.env_map_cubemap_idx < m_impl->scene_textures.size() &&
            m_impl->scene_textures[m.env_map_cubemap_idx].is_valid() &&
            scene.textures[m.env_map_cubemap_idx].is_cubemap) {
            gm.env_cubemap_bindless = tex_bindless[m.env_map_cubemap_idx];
            gm.base_flags |= k_mat_flag_has_env_map;
        } else {
            gm.env_cubemap_bindless = 0u;
        }

        if (m.env_map_mask_idx != scene::k_invalid_index && m.env_map_mask_idx < m_impl->scene_textures.size() &&
            m_impl->scene_textures[m.env_map_mask_idx].is_valid()) {
            gm.env_mask_bindless = tex_bindless[m.env_map_mask_idx];
            gm.base_flags |= k_mat_flag_env_map_mask;
        } else {
            gm.env_mask_bindless = 0u;
        }
        if (m.blend_modulate_idx != scene::k_invalid_index && m.blend_modulate_idx < m_impl->scene_textures.size() &&
            m_impl->scene_textures[m.blend_modulate_idx].is_valid()) {
            gm.blend_modulate_bindless = tex_bindless[m.blend_modulate_idx];
            gm.base_flags |= k_mat_flag_blend_modulate;
        } else {
            gm.blend_modulate_bindless = 0u;
        }
        if (m.phong_exponent_idx != scene::k_invalid_index && m.phong_exponent_idx < m_impl->scene_textures.size() &&
            m_impl->scene_textures[m.phong_exponent_idx].is_valid()) {
            gm.phong_exp_bindless = tex_bindless[m.phong_exponent_idx];
            gm.prop_extra_flags |= k_prop_flag_phong_exp_tex;
        } else {
            gm.phong_exp_bindless = 0u;
        }
        if (m.detail_texture_idx != scene::k_invalid_index && m.detail_texture_idx < m_impl->scene_textures.size() &&
            m_impl->scene_textures[m.detail_texture_idx].is_valid()) {
            gm.detail_tex_bindless = tex_bindless[m.detail_texture_idx];
            gm.base_flags |= k_mat_flag_has_detail;
        } else {
            gm.detail_tex_bindless = 0u;
        }
        if (m.roughness_texture_idx != scene::k_invalid_index &&
            m.roughness_texture_idx < m_impl->scene_textures.size() &&
            m_impl->scene_textures[m.roughness_texture_idx].is_valid()) {
            gm.roughness_tex_bindless = tex_bindless[m.roughness_texture_idx];
        } else {
            gm.roughness_tex_bindless = rhi::k_invalid_bindless_index;
        }
        gm.base_roughness = m.base_roughness;
        gm.detail_scale = m.detail_scale;
        gm.detail_blend_factor = m.detail_blend_factor;
        gm.detail_blend_mode = static_cast<uint32_t>(std::max(0, m.detail_blend_mode));
        if (m.env_map_fresnel) {
            gm.base_flags |= k_mat_flag_env_fresnel;
        }
        gm.packed_env_fresnel_rg = pack_half2(m.env_map_fresnel_minmax_exp.x, m.env_map_fresnel_minmax_exp.y);
        gm.env_fresnel_exp = m.env_map_fresnel_minmax_exp.z;
        gm.packed_env_contrast_sat = pack_half2(std::clamp(m.env_map_contrast, 0.0f, 1.0f),
                                                std::clamp(m.env_map_saturation, 0.0f, 2.0f));
        if (m.half_lambert) {
            gm.base_flags |= k_mat_flag_half_lambert;
        }
        if (m.shader == formats::ShaderKind::Refract) {
            gm.base_flags |= k_mat_flag_refract;
        }
        if (m.seamless_scale > 0.0f) {
            gm.base_flags |= k_mat_flag_seamless;
        }
        if (m.phong) gm.prop_extra_flags |= k_prop_flag_phong;
        if (m.phong_albedo_tint) gm.prop_extra_flags |= k_prop_flag_phong_albedo_tint;
        if (m.rim_light) gm.prop_extra_flags |= k_prop_flag_rim_light;
        if (m.self_illum_fresnel) gm.prop_extra_flags |= k_prop_flag_self_illum_fresnel;
        if (m.shader != formats::ShaderKind::Water && m.pass_kind == scene::RenderPassKind::Opaque &&
            (std::abs(m.base_tex_scroll.x) > 1e-6f || std::abs(m.base_tex_scroll.y) > 1e-6f)) {
            const std::string lower_vmt = util::to_lower_ascii(m.vmt_path);
            if (lower_vmt.find("slimeriver") != std::string::npos) {
                gm.prop_extra_flags |= k_prop_flag_chemical_slime;
                if ((gm.base_flags & k_mat_flag_has_env_map) == 0u) {
                    gm.env_map_tint = glm::vec3(0.42f, 0.56f, 0.34f);
                }
            }
        }

        if (m.iris_texture_idx != scene::k_invalid_index && m.iris_texture_idx < m_impl->scene_textures.size() &&
            m_impl->scene_textures[m.iris_texture_idx].is_valid()) {
            gm.iris_tex_bindless = tex_bindless[m.iris_texture_idx];
            gm.has_iris_tex = true;
        } else {
            gm.iris_tex_bindless = gm.base_tex_bindless;
        }
        if (m.cornea_texture_idx != scene::k_invalid_index && m.cornea_texture_idx < m_impl->scene_textures.size() &&
            m_impl->scene_textures[m.cornea_texture_idx].is_valid()) {
            gm.cornea_tex_bindless = tex_bindless[m.cornea_texture_idx];
            gm.prop_extra_flags |= k_prop_flag_eye_has_cornea;
        }
        if (m.ambient_occl_texture_idx != scene::k_invalid_index &&
            m.ambient_occl_texture_idx < m_impl->scene_textures.size() &&
            m_impl->scene_textures[m.ambient_occl_texture_idx].is_valid()) {
            gm.ambient_occl_tex_bindless = tex_bindless[m.ambient_occl_texture_idx];
            gm.prop_extra_flags |= k_prop_flag_eye_has_ao;
        }
        gm.ambient_occl_color = m.ambient_occl_color;
        gm.dilation = m.dilation;
        gm.parallax_strength = m.parallax_strength;
        gm.cornea_bump_strength = m.cornea_bump_strength;
        if (m.pass_kind == scene::RenderPassKind::Opaque) {
            if (m.shader == formats::ShaderKind::Teeth) {
                gm.prop_extra_flags |= k_prop_flag_shader_teeth;
            } else if (m.shader == formats::ShaderKind::EyeRefract && gm.has_iris_tex) {
                gm.prop_extra_flags |= k_prop_flag_shader_eye_refract;
                if (m.raytrace_sphere) gm.prop_extra_flags |= k_prop_flag_eye_raytrace;
                if (m.sphere_texkill) gm.prop_extra_flags |= k_prop_flag_eye_sphere_kill;
            } else if (m.shader == formats::ShaderKind::Eyes && gm.has_iris_tex) {
                gm.prop_extra_flags |= k_prop_flag_shader_eyes;
            }
        }
        if (m.normal_map_alpha_env_map_mask) gm.base_flags |= k_mat_flag_normal_alpha_mask;
        if (m.base_alpha_env_map_mask) gm.base_flags |= k_mat_flag_base_alpha_mask;

        if (m.shader == formats::ShaderKind::UnlitGeneric || m.shader == formats::ShaderKind::UnlitTwoTexture ||
            m.shader == formats::ShaderKind::Sky || m.shader == formats::ShaderKind::Sprite ||
            m.shader == formats::ShaderKind::SpriteCard) {
            gm.base_flags |= k_mat_flag_unlit;
        }
        if (m.shader == formats::ShaderKind::UnlitTwoTexture) {
            gm.base_flags |= k_mat_flag_unlit_two_tex;
        }
        if (m.mod2x) {
            gm.base_flags |= k_mat_flag_mod2x;
        }
        const bool monitor = m.monitor_slate && has_base_tex && (gm.base_flags & k_mat_flag_has_base2) != 0u;
        if (monitor) {
            gm.base_flags |= k_mat_flag_world_monitor;
            if (m_impl->monitor_color_bindless != rhi::k_invalid_bindless_index) {
                gm.base_tex_bindless = m_impl->monitor_color_bindless;
            }
        } else if (m.additive || reflection_overlay) {
            gm.base_flags |= k_mat_flag_additive;
        }
        if (m.alpha_test && m.pass_kind == scene::RenderPassKind::AlphaTest) {
            gm.base_flags |= k_mat_flag_alpha_test;
        }
        if (m.pass_kind == scene::RenderPassKind::Translucent) {
            gm.base_flags |= k_mat_flag_translucent;
        }
        if (m.self_illum) {
            gm.base_flags |= k_mat_flag_self_illum;
        }
        if (m.no_fog) {
            gm.base_flags |= k_mat_flag_no_fog;
        }
        if (m.shader == formats::ShaderKind::Water) {
            gm.is_water = true;
            if (m.is_water_above) gm.base_flags |= k_mat_flag_water_above;
            if (m.water_fog_enable) gm.base_flags |= k_mat_flag_water_fog;
        } else if (m.shader == formats::ShaderKind::Lightmapped4WayBlend) {
            gm.base_flags |= k_mat_flag_4way_blend;
            // Two bits per layer in the high byte of the world detail mode.
            const uint32_t indices[] = { m.bump_texture_idx, m.bump_texture2_idx, m.bump_texture3_idx,
                                         m.bump_texture4_idx };
            for (uint32_t layer = 0; layer < 4; ++layer) {
                if (indices[layer] >= scene.textures.size()) continue;
                const auto fmt = scene.textures[indices[layer]].texture.gpu_format;
                const uint32_t encoding = fmt == formats::GpuTextureFormat::Rg8Snorm ? 1u
                                          : fmt == formats::GpuTextureFormat::Bc5    ? 2u
                                                                                     : 0u;
                gm.bump_encodings |= encoding << (2u * layer);
            }
            if (m.ss_bump) gm.base_flags |= k_mat_flag_ss_bump;
        } else if (m.shader == formats::ShaderKind::DecalModulate) {
            gm.decal_modulate = true;
            gm.base_flags |= k_mat_flag_decal_modulate | k_mat_flag_no_fog;
        } else if (m.shader == formats::ShaderKind::LightmappedReflective) {
            gm.base_flags |= k_mat_flag_lightmapped_reflective | k_mat_flag_env_fresnel;
            if ((gm.base_flags & k_mat_flag_has_bump) == 0u && (gm.base_flags & k_mat_flag_has_normal) != 0u) {
                gm.bump_tex_bindless = gm.normal_tex_bindless;
                gm.base_flags |= k_mat_flag_has_bump;
                if ((gm.base_flags & k_mat_flag_normal_snorm) != 0u) {
                    gm.base_flags |= k_mat_flag_bump_snorm;
                }
            }
            gm.packed_env_fresnel_rg = pack_half2(m.min_reflectivity, m.max_reflectivity);
            gm.env_fresnel_exp = m.fresnel_power;
        } else if (m.shader == formats::ShaderKind::SolidEnergy) {
            gm.base_flags |= k_mat_flag_solid_energy | k_mat_flag_unlit;
        }

        gm.tint_and_alpha =
            (m.shader == formats::ShaderKind::SolidEnergy) ? glm::vec4(m.flow_color * m.color, m.alpha)
                                                           : glm::vec4(m.color, m.alpha);
        if (screen_refract) {
            // The opaque scene supplies the color. No diffuse texture is required.
            gm.base_flags |= k_mat_flag_screen_refract;
            gm.tint_and_alpha = glm::vec4(m.water_refract_tint, m.alpha);
        } else if (reflection_overlay) {
            gm.tint_and_alpha = glm::vec4(0.0f, 0.0f, 0.0f, m.alpha);
        } else if (!has_base_tex && m.shader != formats::ShaderKind::Water &&
                   m.shader != formats::ShaderKind::EyeRefract) {
            // Dynamic render targets (e.g. _rt_Camera / dev_combinemonitor) have no VTF on disk.
            gm.tint_and_alpha = glm::vec4(0.06f, 0.09f, 0.11f, m.alpha);
        }
        // Refract is always translucent, so it can reuse the alpha-test slot.
        gm.alpha_test_ref = screen_refract ? m.water_refract_amount : m.alpha_test_reference;
        gm.seamless_scale = m.seamless_scale;
        const glm::vec3 effective_env_tint = (m.shader == formats::ShaderKind::LightmappedReflective)
                                                 ? (m.reflect_tint * m.reflect_amount)
                                                 : m.env_map_tint;
        gm.env_map_tint = effective_env_tint;
        gm.phong_params = glm::vec4(m.phong_exponent, m.phong_boost, m.rim_light_exponent, m.rim_light_boost);
        gm.phong_fresnel_and_si_min = glm::vec4(m.phong_fresnel_ranges, m.self_illum_fresnel_minmax_exp.x);
        gm.self_illum_tint_and_max = glm::vec4(m.self_illum_tint, m.self_illum_fresnel_minmax_exp.y);
        gm.self_illum_fresnel_exp = m.self_illum_fresnel_minmax_exp.z;
        gm.no_cull = m.no_cull;
        gm.additive = (m.additive || reflection_overlay) && !monitor && !gm.decal_modulate;
        gm.pass_kind = m.pass_kind;
        gm.overbright_factor = m.overbright_factor;
        gm.add_self = m.add_self;
        gm.packed_env_tint_rg = pack_half2(effective_env_tint.r, effective_env_tint.g);
        gm.packed_env_tint_b_mod = static_cast<uint32_t>(scene::float_to_half(effective_env_tint.b)) |
                                   ((gm.blend_modulate_bindless & 0xFFFFu) << 16u);
        gm.packed_base_scroll = pack_half2(m.base_tex_scroll.x, m.base_tex_scroll.y);
        const auto scale_or_scroll =
            m.shader == formats::ShaderKind::Lightmapped4WayBlend ? m.layer_uv_scale[0] : m.tex2_scroll;
        gm.packed_tex2_scroll = pack_half2(scale_or_scroll.x, scale_or_scroll.y);
        gm.packed_uv_scale2 = pack_half2(m.layer_uv_scale[1].x, m.layer_uv_scale[1].y);
        gm.packed_uv_scale3 = pack_half2(m.layer_uv_scale[2].x, m.layer_uv_scale[2].y);
        gm.packed_uv_scale4 = pack_half2(m.layer_uv_scale[3].x, m.layer_uv_scale[3].y);
        auto upload_anim_frames = [&](uint32_t tex_idx, float fps, const char* label,
                                      bool force_all_frames = false) -> std::vector<uint32_t> {
            if ((!force_all_frames && fps <= 0.0f) || tex_idx == scene::k_invalid_index ||
                tex_idx >= scene.textures.size()) {
                return {};
            }
            auto cache_it = anim_frame_cache.find(tex_idx);
            if (cache_it != anim_frame_cache.end()) {
                return cache_it->second;
            }
            std::vector<uint32_t> frame_slots;
            const scene::SceneTexture& st = scene.textures[tex_idx];
            if (st.decoded && !st.is_cubemap && st.texture.header.frames > 1u &&
                m_impl->scene_textures[tex_idx].is_valid()) {
                const uint32_t frame_count = std::min<uint32_t>(st.texture.header.frames, 64u);
                frame_slots.reserve(frame_count);
                frame_slots.push_back(tex_bindless[tex_idx]);
                const rhi::TextureFormat vk_fmt = map_gpu_format(st.texture.gpu_format, st.is_srgb);
                for (uint32_t fi = 1u; fi < frame_count; ++fi) {
                    std::vector<rhi::TextureSubresourceUpload> f_uploads;
                    uint32_t f_max_mip = 0u;
                    for (const auto& slice : st.texture.slices) {
                        if (slice.frame != fi || slice.face != 0u) continue;
                        if (slice.data_size == 0 ||
                            !util::has_range(st.texture.pixel_data.size(), slice.data_offset, slice.data_size)) {
                            continue;
                        }
                        rhi::TextureSubresourceUpload u{};
                        u.mip_level = slice.mip_level;
                        u.array_layer = 0u;
                        u.width = std::max(1u, slice.width);
                        u.height = std::max(1u, slice.height);
                        u.data = std::span<const std::byte>(st.texture.pixel_data.data() + slice.data_offset,
                                                            slice.data_size);
                        f_uploads.push_back(u);
                        f_max_mip = std::max(f_max_mip, slice.mip_level);
                    }
                    if (f_uploads.empty()) break;
                    rhi::TextureDesc td{};
                    td.width = std::max<uint32_t>(1u, st.texture.header.width);
                    td.height = std::max<uint32_t>(1u, st.texture.header.height);
                    td.mip_levels = f_max_mip + 1u;
                    td.array_layers = 1u;
                    td.is_cubemap = false;
                    td.format = vk_fmt;
                    td.usage = rhi::k_texture_usage_sampled | rhi::k_texture_usage_transfer_dst;
                    td.register_bindless = true;
                    auto ft_res = m_impl->rhi->create_texture(td, f_uploads);
                    if (!ft_res) {
                        log::warn("Failed uploading animated {} frame {} for '{}': {}", label, fi, st.vtf_path,
                                  ft_res.error().message);
                        break;
                    }
                    const uint32_t fb_idx = m_impl->rhi->get_bindless_index(*ft_res);
                    if (fb_idx == rhi::k_invalid_bindless_index) {
                        log::warn("Animated {} frame {} for '{}' ran out of bindless slots", label, fi, st.vtf_path);
                        m_impl->rhi->destroy_texture(*ft_res);
                        break;
                    }
                    m_impl->extra_anim_frame_textures.push_back(*ft_res);
                    frame_slots.push_back(fb_idx);
                }
                if (frame_slots.size() > 1u) {
                    log::info("Uploaded {} animated {} frames for '{}' ({:.1f} fps)", frame_slots.size(), label,
                              st.vtf_path, fps);
                }
            }
            cache_it = anim_frame_cache.emplace(tex_idx, std::move(frame_slots)).first;
            return cache_it->second;
        };

        const bool want_multi_frame_base =
            m.shader != formats::ShaderKind::Water &&
            (m.base_tex_fps > 0.0f || m.shader == formats::ShaderKind::SpriteCard ||
             (m.base_texture_idx != scene::k_invalid_index && m.base_texture_idx < scene.textures.size() &&
              scene.textures[m.base_texture_idx].texture.header.frames > 1u));
        if (want_multi_frame_base) {
            gm.base_frame_bindless = upload_anim_frames(m.base_texture_idx, m.base_tex_fps, "base texture", true);
            gm.base_tex_fps = m.base_tex_fps;
        }

        if (m.shader == formats::ShaderKind::Water) {
            if (m_impl->cpu_water_materials.size() < k_max_water_materials) {
                CpuWaterMaterial cwm{};
                const glm::vec3 lin_water_fog = math::srgb_to_linear(m.water_fog_color);
                const glm::vec3 lin_refr_tint = math::srgb_to_linear(m.water_refract_tint);
                const glm::vec3 lin_refl_tint = math::srgb_to_linear(m.water_reflect_tint);
                cwm.static_gpu.fog_color_and_start = glm::vec4(lin_water_fog, m.water_fog_start);
                cwm.static_gpu.refract_tint_and_end = glm::vec4(lin_refr_tint, m.water_fog_end);
                cwm.static_gpu.reflect_tint_and_refl_amt = glm::vec4(lin_refl_tint, m.water_reflect_amount);
                cwm.static_gpu.uv_offset0_and_offset1 = glm::vec4(0.0f);
                cwm.static_gpu.bump_tex_index = gm.bump_tex_bindless;
                cwm.static_gpu.normal_tex_index = gm.normal_tex_bindless;
                cwm.static_gpu.refract_amount = m.water_refract_amount;
                cwm.static_gpu.flags =
                    gm.base_flags & (k_mat_flag_has_bump | k_mat_flag_bump_snorm | k_mat_flag_has_normal |
                                     k_mat_flag_normal_snorm | k_mat_flag_water_above | k_mat_flag_water_fog);
                cwm.scroll1 = glm::dvec2(m.water_scroll1.x, m.water_scroll1.y);
                cwm.scroll2 = glm::dvec2(m.water_scroll2.x, m.water_scroll2.y);
                if (m.is_chemical_water) {
                    cwm.static_gpu.flags |= k_mat_flag_water_chemical;
                    if (cwm.scroll1 == glm::dvec2(0.0) && cwm.scroll2 == glm::dvec2(0.0)) {
                        cwm.scroll1 = glm::dvec2(0.015, 0.012);
                        cwm.scroll2 = glm::dvec2(-0.020, 0.018);
                    }
                }
                cwm.normal_fps = m.water_normal_fps;
                cwm.normal_frame_bindless =
                    upload_anim_frames(m.normal_texture_idx, m.water_normal_fps, "water normal");
                gm.water_mat_index = static_cast<uint32_t>(m_impl->cpu_water_materials.size());
                m_impl->cpu_water_materials.push_back(cwm);
            } else {
                log::warn("Water material limit ({}) reached; '{}' reuses slot 0", k_max_water_materials, m.vmt_path);
                gm.water_mat_index = 0u;
            }
        }
        m_impl->gpu_materials.push_back(gm);
    }

    // 5b. Create and bind global water material storage buffer (Set 0 binding 6)
    if (m_impl->cpu_water_materials.empty()) {
        m_impl->rhi->bind_global_water_materials_buffer(m_impl->dummy_water_mat_buffer);
    } else {
        m_impl->scratch_water_mats_gpu.resize(m_impl->cpu_water_materials.size());
        for (size_t i = 0; i < m_impl->cpu_water_materials.size(); ++i) {
            m_impl->scratch_water_mats_gpu[i] = m_impl->cpu_water_materials[i].static_gpu;
        }
        rhi::BufferDesc wm_desc{};
        wm_desc.size_bytes = static_cast<uint64_t>(m_impl->scratch_water_mats_gpu.size()) * sizeof(WaterMaterialGpu);
        wm_desc.usage = rhi::k_buffer_usage_storage | rhi::k_buffer_usage_transfer_dst;
        wm_desc.host_visible = false;
        auto wm_res = m_impl->rhi->create_buffer(
            wm_desc, std::as_bytes(std::span<const WaterMaterialGpu>(m_impl->scratch_water_mats_gpu)));
        if (!wm_res) {
            fail_cleanup();
            return std::unexpected(wm_res.error());
        }
        m_impl->water_materials_buffer = *wm_res;
        m_impl->rhi->bind_global_water_materials_buffer(m_impl->water_materials_buffer);
    }

    // 6. Bind 2D skybox face textures
    m_impl->sky_is_hdr = scene.skybox_2d.is_hdr;
    log::info("2D Skybox: '{}' (isHdr={})", scene.skybox_2d.sky_name, scene.skybox_2d.is_hdr ? "true" : "false");
    for (size_t i = 0; i < 6; ++i) {
        const uint32_t t_idx = scene.skybox_2d.face_texture_indices[i];
        if (t_idx != scene::k_invalid_index && t_idx < tex_bindless.size() &&
            m_impl->scene_textures[t_idx].is_valid()) {
            const auto& st = scene.textures[t_idx];
            m_impl->sky_face_bindless[i] = tex_bindless[t_idx];
            m_impl->sky_face_present[i] = true;
            if (!scene.skybox_2d.is_hdr) {
                m_impl->sky_face_hdr_mode[i] = 0u;
            } else if (st.texture.gpu_format == formats::GpuTextureFormat::Rgba16Float) {
                m_impl->sky_face_hdr_mode[i] = 1u;
            } else if (st.texture.gpu_format == formats::GpuTextureFormat::Rgba8 && !st.is_srgb) {
                m_impl->sky_face_hdr_mode[i] = 2u; // Source compressed HDR (BGRA8 RGBM)
            } else {
                m_impl->sky_face_hdr_mode[i] = 0u;
            }
            const bool is_side_face = (i != 1 && i != 5);
            m_impl->sky_face_v_scale[i] =
                (is_side_face && st.texture.header.width == st.texture.header.height * 2u) ? 2.0f : 1.0f;
            log::info("  Sky face[{}]: '{}' ({}x{}, fmt={}, hdrMode={}, vScale={:.1f})", i, st.vtf_path,
                      st.texture.header.width, st.texture.header.height,
                      formats::gpu_texture_format_name(st.texture.gpu_format), m_impl->sky_face_hdr_mode[i],
                      m_impl->sky_face_v_scale[i]);
        } else {
            m_impl->sky_face_bindless[i] = m_impl->white_fallback_bindless;
            m_impl->sky_face_present[i] = false;
            m_impl->sky_face_hdr_mode[i] = 0u;
            m_impl->sky_face_v_scale[i] = 1.0f;
        }
    }

    // 7. Populate pure EnTT RenderRegistry (zero duplicated batch/prop/sprite/light arrays in cullScene)
    m_impl->cull_scene.map_name = scene.map_name;
    m_impl->cull_scene.using_hdr = scene.using_hdr;
    m_impl->cull_scene.skybox_3d = scene.skybox_3d;
    m_impl->cull_scene.fog_controller = scene.fog_controller;
    m_impl->cull_scene.sun_light = scene.sun_light;
    m_impl->cull_scene.has_water = scene.has_water;
    m_impl->cull_scene.bsp_planes = scene.bsp_planes;
    m_impl->cull_scene.bsp_nodes = scene.bsp_nodes;
    m_impl->cull_scene.leaf_clusters = scene.leaf_clusters;
    m_impl->cull_scene.world_head_node = scene.world_head_node;
    m_impl->cull_scene.visibility = scene.visibility;

    m_impl->render_registry.clear();
    m_impl->static_world_cull.clear();
    m_impl->static_sky3d_world_cull.clear();
    m_impl->static_prop_cull.clear();
    m_impl->static_sky3d_prop_cull.clear();
    m_impl->dynamic_entity_map.clear();
    m_impl->dirty_dynamic_entities.clear();
    m_impl->dirty_dynamic_entities.reserve(scene.dynamic_entities.size());
    for (const auto& de : scene.dynamic_entities) {
        if (de.entity_id == scene::k_invalid_index) continue;
        const math::BasisVectors b = math::qangle_to_basis(de.initial_angles);
        glm::mat4 m(1.0f);
        m[0] = glm::vec4(b.forward, 0.0f);
        m[1] = glm::vec4(b.left, 0.0f);
        m[2] = glm::vec4(b.up, 0.0f);
        m[3] = glm::vec4(de.initial_origin, 1.0f);
        const glm::quat q = glm::normalize(glm::quat_cast(glm::mat3(m)));
        const glm::vec4 qv(q.x, q.y, q.z, q.w);

        const entt::entity state_ent = m_impl->render_registry.create();
        DynamicEntityStateComponent st{};
        st.entity_id = de.entity_id;
        st.active_model = m;
        st.active_pos = de.initial_origin;
        st.active_quat = qv;
        st.active_visible = de.initial_visible;
        st.active_body_group = de.initial_body_group;
        st.skeleton_index = de.skeleton_index;
        st.is_rope = de.is_rope;
        st.active_bone_offset = 0u;
        DynamicEntityDefaultsComponent def{};
        def.default_model = m;
        def.default_pos = de.initial_origin;
        def.default_quat = qv;
        def.default_visible = de.initial_visible;
        def.default_body_group = de.initial_body_group;
        def.default_sequence = de.initial_sequence;
        m_impl->render_registry.emplace<DynamicEntityStateComponent>(state_ent, st);
        m_impl->render_registry.emplace<DynamicEntityDefaultsComponent>(state_ent, def);
        m_impl->dynamic_entity_map.set(de.entity_id, state_ent);
    }

    for (const scene::DrawBatch& b : upload_batches) {
        const entt::entity e = m_impl->render_registry.create();
        RenderWorldBatchComponent wb{};
        wb.first_index = b.first_index;
        wb.index_count = b.index_count;
        wb.material_index = b.material_index;
        wb.pass_kind = b.pass_kind;
        wb.is_displacement = b.is_displacement;
        wb.is_water = b.is_water;
        wb.is_horizontal_water = b.is_horizontal_water;
        wb.water_plane_z = b.water_plane_z;
        wb.water_approx_area = b.water_approx_area;
        const uint32_t t_idx = b.env_map_cubemap_idx;
        if (t_idx != scene::k_invalid_index && t_idx < m_impl->scene_textures.size() &&
            m_impl->scene_textures[t_idx].is_valid() && scene.textures[t_idx].is_cubemap) {
            wb.env_cubemap_bindless = tex_bindless[t_idx];
        }
        const uint32_t t_idx2 = b.env_map_cubemap_idx2;
        if (t_idx2 != scene::k_invalid_index && t_idx2 < m_impl->scene_textures.size() &&
            m_impl->scene_textures[t_idx2].is_valid() && scene.textures[t_idx2].is_cubemap) {
            wb.env_cubemap2_bindless = tex_bindless[t_idx2];
            wb.env_map_blend = b.env_map_blend;
        }
        if (wb.env_cubemap_bindless == rhi::k_invalid_bindless_index &&
            b.material_index < m_impl->gpu_materials.size() &&
            (m_impl->gpu_materials[b.material_index].base_flags & k_mat_flag_lightmapped_reflective) != 0u &&
            !scene.cubemap_probes.empty()) {
            uint32_t best1 = rhi::k_invalid_bindless_index;
            uint32_t best2 = rhi::k_invalid_bindless_index;
            float dist1_sq = std::numeric_limits<float>::max();
            float dist2_sq = std::numeric_limits<float>::max();
            for (const scene::CubemapProbe& probe : scene.cubemap_probes) {
                const uint32_t p_idx = probe.texture_idx;
                if (p_idx == scene::k_invalid_index || p_idx >= m_impl->scene_textures.size() ||
                    !m_impl->scene_textures[p_idx].is_valid() || !scene.textures[p_idx].is_cubemap) {
                    continue;
                }
                const uint32_t bindless = tex_bindless[p_idx];
                const glm::vec3 d = probe.origin - b.sort_center;
                const float d_sq = glm::dot(d, d);
                if (d_sq < dist1_sq) {
                    if (bindless != best1) {
                        best2 = best1;
                        dist2_sq = dist1_sq;
                    }
                    best1 = bindless;
                    dist1_sq = d_sq;
                } else if (bindless != best1 && d_sq < dist2_sq) {
                    best2 = bindless;
                    dist2_sq = d_sq;
                }
            }
            if (best1 != rhi::k_invalid_bindless_index) {
                wb.env_cubemap_bindless = best1;
                if (best2 != rhi::k_invalid_bindless_index) {
                    const float d1 = std::sqrt(std::max(dist1_sq, 0.0f));
                    const float d2 = std::sqrt(std::max(dist2_sq, 0.0f));
                    if ((d1 + d2) > 1e-3f) {
                        wb.env_cubemap2_bindless = best2;
                        wb.env_map_blend = std::clamp((d1 / (d1 + d2) - 0.25f) * 2.0f, 0.0f, 0.5f);
                    }
                }
            }
        }
        m_impl->render_registry.emplace<RenderWorldBatchComponent>(e, wb);
        m_impl->render_registry.emplace<CullBoundsComponent>(
            e, CullBoundsComponent{ b.bounds_min, b.bounds_max, b.sort_center, b.cluster, b.is_3d_skybox });
        bool is_dynamic_world = false;
        if (b.entity_id != scene::k_invalid_index) {
            const entt::entity state_ent = m_impl->dynamic_entity_map.find(b.entity_id);
            if (state_ent != entt::null) {
                m_impl->render_registry.emplace<DynamicEntityLinkComponent>(e, state_ent);
                is_dynamic_world = true;
            }
        }
        if (!is_dynamic_world && b.index_count > 0) {
            const uint8_t kind = b.is_water ? 3u
                                 : (b.pass_kind == scene::RenderPassKind::Opaque)
                                     ? 0u
                                     : (b.pass_kind == scene::RenderPassKind::AlphaTest ? 1u : 2u);
            if (b.is_3d_skybox) {
                m_impl->static_sky3d_world_cull.push(e, b.bounds_min, b.bounds_max, b.cluster, kind);
            } else {
                m_impl->static_world_cull.push(e, b.bounds_min, b.bounds_max, b.cluster, kind);
                if (b.material_index < m_impl->gpu_materials.size()) {
                    if (kind == 0u) {
                        m_impl->static_shadow_world.push_back(
                            { b.bounds_min, b.bounds_max, b.first_index, b.index_count });
                    } else if (kind == 1u) {
                        m_impl->static_shadow_cutouts.push_back(e);
                    }
                }
            }
        }
    }
    std::ranges::sort(m_impl->static_shadow_world, {}, &Impl::ShadowRange::first_index);
    m_impl->static_world_cull.finalize();
    m_impl->static_sky3d_world_cull.finalize();

    for (uint32_t i = 0; i < static_cast<uint32_t>(scene.prop_batches.size()); ++i) {
        const scene::PropBatch& pb = scene.prop_batches[i];
        const entt::entity e = m_impl->render_registry.create();
        RenderPropBatchComponent pc{};
        pc.first_index = pb.first_index;
        pc.vertex_offset = prop_offsets[i];
        pc.index_count = pb.index_count;
        pc.material_index = pb.material_index;
        pc.light_entry_index = i;
        pc.pass_kind = pb.pass_kind;
        pc.use_vhv = pb.use_vhv;
        pc.is_skinned = pb.is_skinned;
        pc.body_part_index = pb.body_part_index;
        pc.sub_model_index = pb.sub_model_index;
        pc.body_part_base = pb.body_part_base;
        pc.body_part_model_count = pb.body_part_model_count;
        pc.has_eyeball_meta = pb.has_eyeball_meta;
        if (pb.env_map_cubemap_idx != scene::k_invalid_index &&
            pb.env_map_cubemap_idx < m_impl->scene_textures.size() &&
            m_impl->scene_textures[pb.env_map_cubemap_idx].is_valid() &&
            scene.textures[pb.env_map_cubemap_idx].is_cubemap) {
            pc.env_cubemap_bindless = tex_bindless[pb.env_map_cubemap_idx];
        }
        if (pb.env_map_cubemap_idx2 != scene::k_invalid_index &&
            pb.env_map_cubemap_idx2 < m_impl->scene_textures.size() &&
            m_impl->scene_textures[pb.env_map_cubemap_idx2].is_valid() &&
            scene.textures[pb.env_map_cubemap_idx2].is_cubemap) {
            pc.env_cubemap2_bindless = tex_bindless[pb.env_map_cubemap_idx2];
            pc.env_map_blend = pb.env_map_blend;
        }
        if (pc.env_cubemap_bindless == rhi::k_invalid_bindless_index &&
            pb.material_index < m_impl->gpu_materials.size() &&
            (m_impl->gpu_materials[pb.material_index].prop_extra_flags & k_prop_flag_chemical_slime) != 0u &&
            !scene.cubemap_probes.empty()) {
            uint32_t best1 = rhi::k_invalid_bindless_index;
            uint32_t best2 = rhi::k_invalid_bindless_index;
            float dist1_sq = std::numeric_limits<float>::max();
            float dist2_sq = std::numeric_limits<float>::max();
            for (const scene::CubemapProbe& probe : scene.cubemap_probes) {
                const uint32_t p_idx = probe.texture_idx;
                if (p_idx == scene::k_invalid_index || p_idx >= m_impl->scene_textures.size() ||
                    !m_impl->scene_textures[p_idx].is_valid() || !scene.textures[p_idx].is_cubemap) {
                    continue;
                }
                const uint32_t bindless = tex_bindless[p_idx];
                const glm::vec3 d = probe.origin - pb.sort_center;
                const float d_sq = glm::dot(d, d);
                if (d_sq < dist1_sq) {
                    if (bindless != best1) {
                        best2 = best1;
                        dist2_sq = dist1_sq;
                    }
                    best1 = bindless;
                    dist1_sq = d_sq;
                } else if (bindless != best1 && d_sq < dist2_sq) {
                    best2 = bindless;
                    dist2_sq = d_sq;
                }
            }
            if (best1 != rhi::k_invalid_bindless_index) {
                pc.env_cubemap_bindless = best1;
                if (best2 != rhi::k_invalid_bindless_index) {
                    const float d1 = std::sqrt(std::max(dist1_sq, 0.0f));
                    const float d2 = std::sqrt(std::max(dist2_sq, 0.0f));
                    if ((d1 + d2) > 1e-3f) {
                        pc.env_cubemap2_bindless = best2;
                        pc.env_map_blend = std::clamp((d1 / (d1 + d2) - 0.25f) * 2.0f, 0.0f, 0.5f);
                    }
                }
            }
        }
        m_impl->render_registry.emplace<RenderPropBatchComponent>(e, pc);
        if (pb.has_eyeball_meta || pb.eye_bone_index >= 0) {
            m_impl->render_registry.emplace<RenderPropEyeComponent>(
                e, RenderPropEyeComponent{ pb.eye_origin_local, pb.eye_up_local, pb.eye_forward_local, pb.eye_radius,
                                           pb.eye_iris_scale, pb.eye_bone_index });
        }
        m_impl->render_registry.emplace<CullBoundsComponent>(
            e, CullBoundsComponent{ pb.bounds_min, pb.bounds_max, pb.sort_center, pb.cluster, pb.is_3d_skybox });
        bool is_dynamic_prop = false;
        if (pb.entity_id != scene::k_invalid_index) {
            const entt::entity state_ent = m_impl->dynamic_entity_map.find(pb.entity_id);
            if (state_ent != entt::null) {
                m_impl->render_registry.emplace<DynamicEntityLinkComponent>(e, state_ent);
                m_impl->template_prop_batches[pb.entity_id].push_back(e);
                is_dynamic_prop = true;
            }
        }
        if (!is_dynamic_prop && pb.index_count > 0) {
            const uint8_t kind = (pb.pass_kind == scene::RenderPassKind::Opaque)
                                     ? 0u
                                     : (pb.pass_kind == scene::RenderPassKind::AlphaTest ? 1u : 2u);
            if (pb.is_3d_skybox) {
                m_impl->static_sky3d_prop_cull.push(e, pb.bounds_min, pb.bounds_max, pb.cluster, kind);
            } else {
                m_impl->static_prop_cull.push(e, pb.bounds_min, pb.bounds_max, pb.cluster, kind);
            }
        }
    }
    m_impl->static_prop_cull.finalize();
    m_impl->static_sky3d_prop_cull.finalize();

    m_impl->sprite_entity_map.clear();
    m_impl->dirty_sprites.clear();
    m_impl->dirty_sprites.reserve(scene.sprites.size());
    for (const auto& s : scene.sprites) {
        const entt::entity e = m_impl->render_registry.create();
        RenderSpriteComponent sc{};
        sc.material_index = s.material_index;
        sc.base_width = s.base_width;
        sc.base_height = s.base_height;
        sc.hdr_color_scale = s.hdr_color_scale;
        sc.default_pos = s.origin;
        sc.default_color = s.color;
        sc.default_alpha = s.alpha;
        sc.default_scale = s.scale;
        sc.default_visible = s.initial_visible;
        sc.default_render_mode = s.render_mode;
        sc.active_pos = s.origin;
        sc.active_color = s.color;
        sc.active_alpha = s.alpha;
        sc.active_scale = s.scale;
        sc.active_visible = s.initial_visible;
        sc.active_render_mode = s.render_mode;
        sc.drift_dir = s.drift_dir;
        sc.drift_speed = s.drift_speed;
        sc.drift_amplitude = s.drift_amplitude;
        sc.drift_phase = s.drift_phase;
        sc.rotation_speed = s.rotation_speed;
        m_impl->render_registry.emplace<RenderSpriteComponent>(e, sc);
        m_impl->render_registry.emplace<CullBoundsComponent>(
            e, CullBoundsComponent{ s.origin, s.origin, s.origin, s.cluster, s.is_3d_skybox });
        if (s.entity_id != scene::k_invalid_index) {
            m_impl->sprite_entity_map[s.entity_id] = e;
        }
    }

    auto emplace_scene_light = [&](const scene::SceneLight& sl, bool is_static) {
        const entt::entity e = m_impl->render_registry.create();
        RenderLightComponent rl{};
        rl.starts_on = sl.starts_on;
        rl.is_directional = (sl.kind == ecs::LightKind::Directional);
        rl.gpu.position = rl.is_directional ? sl.dir : sl.origin;
        rl.gpu.radius = rl.is_directional ? 0.0f : sl.radius;
        rl.gpu.color = sl.linear_color * sl.intensity;
        rl.gpu.type = static_cast<uint32_t>(sl.kind);
        rl.gpu.spot_dir = sl.dir;
        rl.gpu.flags = sl.flags;
        rl.gpu.constant_attn = sl.constant_attn;
        rl.gpu.linear_attn = sl.linear_attn;
        rl.gpu.quadratic_attn = sl.quadratic_attn;
        rl.gpu.packed_spot_dots = pack_half2(sl.stop_dot, sl.stop_dot2);
        m_impl->render_registry.emplace<RenderLightComponent>(e, rl);
        if (is_static) {
            m_impl->render_registry.emplace<StaticLightTag>(e);
        } else {
            m_impl->render_registry.emplace<DynamicLightTag>(e);
        }
    };
    for (const auto& sl : scene.static_lights)
        emplace_scene_light(sl, true);
    for (const auto& dl : scene.dynamic_lights)
        emplace_scene_light(dl, false);

    m_impl->sky_is_complete = true;
    for (bool present : m_impl->sky_face_present) {
        if (!present) {
            m_impl->sky_is_complete = false;
            break;
        }
    }
    m_impl->scene_has_water = scene.has_water;
    m_impl->scene_has_refract = scene.has_refract;
    if (m_impl->scene_has_water || m_impl->scene_has_refract) {
        if (auto rr = m_impl->ensure_water_targets(); !rr) {
            fail_cleanup();
            return rr;
        }
    }

    // Upload O(1) parallax-corrected env_cubemap probe lookup table indexed by cubemap bindless slot (Set 0 binding 22).
    m_impl->cubemap_probe_count = 0u;
    if (!scene.cubemap_probes.empty()) {
        std::vector<CubemapProbeGpu> gpu_probes;
        CubemapProbeGpu missing{};
        const uint32_t invalid_tex = 0xFFFFFFFFu;
        std::memcpy(&missing.origin_and_tex_idx.w, &invalid_tex, sizeof(uint32_t));
        for (const auto& p : scene.cubemap_probes) {
            if (p.texture_idx == scene::k_invalid_index || p.texture_idx >= tex_bindless.size()) continue;
            const uint32_t bidx = tex_bindless[p.texture_idx];
            if (bidx == rhi::k_invalid_bindless_index) continue;
            if (bidx >= gpu_probes.size()) gpu_probes.resize(bidx + 1u, missing);
            CubemapProbeGpu& gp = gpu_probes[bidx];
            gp.origin_and_tex_idx = glm::vec4(p.origin, 0.0f);
            std::memcpy(&gp.origin_and_tex_idx.w, &bidx, sizeof(uint32_t));
            gp.box_min = glm::vec4(p.box_min, 0.0f);
            gp.box_max = glm::vec4(p.box_max, 0.0f);
        }
        if (!gpu_probes.empty()) {
            rhi::BufferDesc pb_desc{};
            pb_desc.size_bytes = static_cast<uint64_t>(gpu_probes.size()) * sizeof(CubemapProbeGpu);
            pb_desc.usage = rhi::k_buffer_usage_storage | rhi::k_buffer_usage_transfer_dst;
            pb_desc.host_visible = false;
            const auto span = std::as_bytes(std::span<const CubemapProbeGpu>(gpu_probes));
            if (auto pr = m_impl->rhi->create_buffer(pb_desc, span)) {
                m_impl->cubemap_probes_buffer = *pr;
                m_impl->rhi->bind_global_cubemap_probes_buffer(*pr);
                m_impl->cubemap_probe_count = static_cast<uint32_t>(gpu_probes.size());
            } else {
                log::warn("Failed to create cubemap probes buffer: {}", pr.error().message);
            }
        }
    }

    // Store env_projectedtexture spotlights (clustered forward + bindless cookie).
    m_impl->projected_textures.clear();
    m_impl->projected_textures.reserve(scene.projected_textures.size());
    for (const auto& pt : scene.projected_textures) {
        ProjectedTextureGpu gpt{};
        gpt.origin = pt.info.origin;
        gpt.direction = math::qangle_to_basis(pt.info.angles).forward;
        gpt.linear_color = pt.info.linear_color;
        gpt.intensity = pt.info.intensity;
        gpt.range = pt.info.far_z;
        const float half_fov_rad = glm::radians(std::clamp(pt.info.light_fov * 0.5f, 5.0f, 80.0f));
        gpt.cos_half_outer = std::cos(half_fov_rad);
        gpt.cos_half_inner = std::cos(half_fov_rad * 0.78f);
        gpt.enable_shadows = pt.info.enable_shadows;
        gpt.starts_on = pt.info.starts_on;
        if (pt.cookie_texture_idx != scene::k_invalid_index && pt.cookie_texture_idx < tex_bindless.size() &&
            tex_bindless[pt.cookie_texture_idx] != rhi::k_invalid_bindless_index) {
            gpt.cookie_bindless = tex_bindless[pt.cookie_texture_idx] & 0xFFFFu;
        }
        m_impl->projected_textures.push_back(gpt);
    }

    // Flush all batched scene buffer and texture uploads before RT BLAS construction reads them.
    if (auto batch_res = m_impl->rhi->end_upload_batch(); !batch_res) {
        fail_cleanup();
        return std::unexpected(batch_res.error());
    }

    // Build Vulkan RT static BLASes, 3D skybox TLAS, hit-shading metadata, and 3-slot main TLAS.
    if (m_impl->rhi->supports_ray_tracing()) {
        RtStaticSceneInput rt_in{};
        rt_in.world_vb = m_impl->vertex_buffer;
        rt_in.world_ib = m_impl->index_buffer;
        rt_in.world_vertex_count = static_cast<uint32_t>(scene.vertices.size());
        rt_in.world_index_type = m_impl->world_index_type;

        const uint32_t lm_bindless = m_impl->lightmap_tex.is_valid()
                                         ? m_impl->rhi->get_bindless_index(m_impl->lightmap_tex)
                                         : m_impl->white_fallback_bindless;

        auto make_world_rt_mat = [&](const scene::DrawBatch& b) -> RtMaterialDesc {
            RtMaterialDesc md{};
            md.alpha_test = (b.pass_kind == scene::RenderPassKind::AlphaTest);
            md.lightmap_or_light_entry = lm_bindless;
            if (b.material_index < m_impl->gpu_materials.size()) {
                const auto& m = m_impl->gpu_materials[b.material_index];
                md.base_tex_index = m.base_tex_bindless;
                md.base_tex2_index = m.base_tex2_bindless;
                md.mat_flags = m.base_flags | (b.is_3d_skybox ? k_mat_flag_sky3d : 0u);
                md.alpha_test_ref = m.alpha_test_ref;
                md.tint_and_alpha = m.tint_and_alpha;
            }
            return md;
        };

        auto make_prop_rt_mat = [&](const scene::PropBatch& pb, uint32_t light_idx) -> RtMaterialDesc {
            RtMaterialDesc md{};
            md.alpha_test = (pb.pass_kind == scene::RenderPassKind::AlphaTest);
            md.lightmap_or_light_entry = light_idx;
            if (pb.material_index < m_impl->gpu_materials.size()) {
                const auto& m = m_impl->gpu_materials[pb.material_index];
                md.base_tex_index = m.base_tex_bindless;
                md.base_tex2_index = m.base_tex2_bindless;
                md.mat_flags =
                    m.base_flags | (pb.is_3d_skybox ? k_mat_flag_sky3d : 0u) | (pb.use_vhv ? k_mat_flag_prop_vhv : 0u);
                md.alpha_test_ref = m.alpha_test_ref;
                md.tint_and_alpha = m.tint_and_alpha;
                md.self_illum_tint = glm::vec4(glm::vec3(m.self_illum_tint_and_max), 0.0f);
            }
            const auto state = m_impl->dynamic_entity_map.find(pb.entity_id);
            const bool is_rope =
                state != entt::null && m_impl->render_registry.get<DynamicEntityStateComponent>(state).is_rope;
            md.tint_and_alpha = prop_draw_tint(md.tint_and_alpha, is_rope, (md.mat_flags & k_mat_flag_unlit) != 0u);
            return md;
        };

        std::unordered_map<uint32_t, size_t> dyn_brush_map;
        for (const auto& b : upload_batches) {
            if (b.index_count < 3u || b.is_water) continue;
            if (b.pass_kind != scene::RenderPassKind::Opaque && b.pass_kind != scene::RenderPassKind::AlphaTest)
                continue;
            const RtBatchRange br{ b.first_index, b.index_count, 0u, make_world_rt_mat(b) };
            if (b.is_3d_skybox) {
                rt_in.sky3d_world_batches.push_back(br);
                continue;
            }
            const bool is_dyn_brush =
                (b.entity_id != scene::k_invalid_index) && (m_impl->dynamic_entity_map.find(b.entity_id) != entt::null);
            if (!is_dyn_brush) {
                rt_in.static_world_batches.push_back(br);
            } else {
                auto [it, inserted] = dyn_brush_map.emplace(b.entity_id, rt_in.dynamic_brushes.size());
                if (inserted) {
                    rt_in.dynamic_brushes.push_back(RtDynamicBrushInput{ b.entity_id, {} });
                }
                rt_in.dynamic_brushes[it->second].batches.push_back(br);
            }
        }

        rt_in.prop_vb = m_impl->prop_vertex_buffer;
        rt_in.prop_ib = m_impl->prop_index_buffer;
        rt_in.prop_vertex_count = static_cast<uint32_t>(scene.prop_vertices.size());
        rt_in.prop_index_type = m_impl->prop_index_type;

        rt_in.skinned_vb = m_impl->skinned_vertex_buffer;
        rt_in.skinned_vertex_count = static_cast<uint32_t>(scene.skinned_vertices.size());

        struct SkinnedRangeAccum {
            uint32_t min_v = UINT32_MAX;
            uint32_t max_v = 0u;
            std::vector<RtSkinnedSubBatch> batches;
        };
        std::unordered_map<uint32_t, SkinnedRangeAccum> skinned_accum;

        const uint32_t skinned_vcount = static_cast<uint32_t>(scene.skinned_vertices.size());
        for (size_t i = 0; i < scene.prop_batches.size(); ++i) {
            const auto& pb = scene.prop_batches[i];
            if (pb.index_count < 3u) continue;
            if (pb.pass_kind != scene::RenderPassKind::Opaque && pb.pass_kind != scene::RenderPassKind::AlphaTest)
                continue;
            const uint32_t voff = static_cast<uint32_t>(std::max(prop_offsets[i], 0));
            const RtMaterialDesc pmat = make_prop_rt_mat(pb, static_cast<uint32_t>(i));
            const bool is_dyn_prop = (pb.entity_id != scene::k_invalid_index) &&
                                     (m_impl->dynamic_entity_map.find(pb.entity_id) != entt::null);
            if (!pb.is_skinned) {
                RtRigidPropInstanceInput rpi{};
                rpi.entity_id = (is_dyn_prop && !pb.is_3d_skybox) ? pb.entity_id : UINT32_MAX;
                rpi.model_pos = glm::vec3(0.0f);
                rpi.model_quat = glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
                rpi.batch = RtBatchRange{ pb.first_index, pb.index_count, voff, pmat };
                rpi.body_part_index = (pb.body_part_index == scene::k_invalid_index) ? UINT32_MAX : pb.body_part_index;
                rpi.sub_model_index = pb.sub_model_index;
                rpi.body_part_base = pb.body_part_base;
                rpi.body_part_model_count = pb.body_part_model_count;
                if (pb.is_3d_skybox) {
                    rt_in.sky3d_rigid_props.push_back(rpi);
                } else {
                    rt_in.rigid_props.push_back(rpi);
                }
            } else if (is_dyn_prop && !pb.is_3d_skybox) {
                if (pb.first_index >= scene.skinned_indices.size() ||
                    static_cast<size_t>(pb.index_count) > scene.skinned_indices.size() - pb.first_index) {
                    continue;
                }
                uint32_t batch_min_v = UINT32_MAX;
                uint32_t batch_max_v = 0u;
                bool valid_batch = true;
                for (uint32_t k = 0u; k < pb.index_count; ++k) {
                    const uint32_t v = scene.skinned_indices[pb.first_index + k];
                    if (v >= skinned_vcount) {
                        valid_batch = false;
                        break;
                    }
                    batch_min_v = std::min(batch_min_v, v);
                    batch_max_v = std::max(batch_max_v, v);
                }
                if (!valid_batch || batch_min_v > batch_max_v) continue;
                auto& acc = skinned_accum[pb.entity_id];
                acc.min_v = std::min(acc.min_v, batch_min_v);
                acc.max_v = std::max(acc.max_v, batch_max_v);
                acc.batches.push_back(RtSkinnedSubBatch{
                    .first_index = pb.first_index,
                    .index_count = pb.index_count,
                    .vertex_offset = 0u,
                    .mat = pmat,
                    .body_part_index = (pb.body_part_index == scene::k_invalid_index) ? UINT32_MAX : pb.body_part_index,
                    .sub_model_index = pb.sub_model_index,
                    .body_part_base = pb.body_part_base,
                    .body_part_model_count = pb.body_part_model_count,
                });
            }
        }
        for (auto& [eid, acc] : skinned_accum) {
            if (acc.min_v <= acc.max_v && acc.max_v < skinned_vcount && !acc.batches.empty()) {
                std::vector<uint32_t> local_indices;
                std::vector<RtSkinnedSubBatch> valid_batches;
                valid_batches.reserve(acc.batches.size());
                for (auto b : acc.batches) {
                    const uint32_t local_first = static_cast<uint32_t>(local_indices.size());
                    if (!rt_detail::append_rebased_skinned_indices(scene.skinned_indices, b.first_index, b.index_count,
                                                                   acc.min_v, skinned_vcount, local_indices)) {
                        continue;
                    }
                    b.first_index = local_first;
                    valid_batches.push_back(b);
                }
                if (!valid_batches.empty() && !local_indices.empty()) {
                    rt_in.skinned_entities.push_back(RtSkinnedEntityInput{
                        .entity_id = eid,
                        .src_vertex_offset = acc.min_v,
                        .vertex_count = acc.max_v - acc.min_v + 1u,
                        .batches = std::move(valid_batches),
                        .local_indices = std::move(local_indices),
                    });
                }
            }
        }
        if (auto rt_res = m_impl->rt_scene.build_static(rt_in); !rt_res) {
            log::warn("RtScene::build_static failed ({}); RT pipeline features will be unavailable for this map",
                      rt_res.error().message);
        }
    }

    // Copy VFS-loaded Source color_correction 32^3 .raw LUT bytes (if present).
    m_impl->scene_cc_raw_lut = scene.color_correction_raw_lut;
    m_impl->exposure_needs_reset = true;
    m_impl->froxel_history_reset_pending = true;
    m_impl->rt_history_reset_pending = true;
    m_impl->has_prev_frame_camera = false;
    m_impl->ddgi_volume.reset_volume();
    m_impl->ddgi_failed_quality.reset();
    m_impl->has_scene = true;
    m_impl->ensure_lut_texture();
    m_initial_camera = scene.initial_camera;

    m_impl->rhi->trim_upload_staging();
    m_stats.total_batches = static_cast<uint32_t>(upload_batches.size() + scene.prop_batches.size());
    m_stats.uploaded_textures = uploaded_count;
    m_stats.uploaded_cubemaps = uploaded_cubemaps;
    log::info("Uploaded scene '{}' to GPU: {} textures, {} cubemaps, {} sprites, {} water batches ({} merged -> {}), "
              "{} materials, {} world batches, {} prop batches ({} vhv, {} bumped faces), lightmap={}x{}",
              scene.map_name, uploaded_count, uploaded_cubemaps, scene.sprites.size(), scene.water_batch_count,
              merged_water_before, merged_water_after, m_impl->gpu_materials.size(), upload_batches.size(),
              scene.prop_batches.size(), scene.static_prop_vhv_count, scene.bumped_lightmap_face_count,
              scene.lightmap_atlas.width, scene.lightmap_atlas.height);
    return {};
}

void WorldRenderer::unload_scene() {
    if (!m_impl) return;
    m_impl->destroy_scene_resources();
    m_impl->ddgi_volume.reset_volume();
    m_impl->froxel_history_reset_pending = true;
    m_impl->rt_history_reset_pending = true;
    m_impl->has_prev_frame_camera = false;
    m_initial_camera.reset();
    m_stats = {};
}

} // namespace slw::renderer
