#include "scene_builder_internal.hpp"
#include "slw/core/log.hpp"
#include "slw/core/string_util.hpp"
#include "slw/formats/ain.hpp"

#include <algorithm>
#include <cstring>

namespace slw::scene {

namespace detail {

BuilderContext::BuilderContext(const formats::BspFile& b, const vfs::FileSystem& v, const SceneBuildOptions& o, WorldScene& s)
    : bsp(b), vfs(v), options(o), scene(s), lm_packer(o.initial_lightmap_atlas_size, o.max_lightmap_atlas_size),
      pool((o.thread_pool != nullptr && !ThreadPool::is_current_thread_worker()) ? o.thread_pool : nullptr),
      disp_multiblend_offsets(b.disp_infos.size(), k_invalid_index) {
    // Precompute running cursor into bsp.disp_multiblends in disp_infos index order for flagged displacements.
    uint64_t mb_cursor = 0;
    for (size_t di = 0; di < b.disp_infos.size(); ++di) {
        if (!b.disp_infos[di].has_multiblend) continue;
        const uint32_t vcount = b.disp_infos[di].vertex_count();
        if (vcount > 0u && mb_cursor + vcount <= b.disp_multiblends.size()) {
            disp_multiblend_offsets[di] = static_cast<uint32_t>(mb_cursor);
        }
        mb_cursor += vcount;
    }
}

} // namespace detail

Result<WorldScene> build_world_scene(const formats::BspFile& bsp, const vfs::FileSystem& vfs, std::string_view map_name,
                                     const SceneBuildOptions& options) {

    WorldScene scene{};
    scene.map_name = std::string(map_name);
    scene.using_hdr = bsp.using_hdr;
    scene.initial_camera = formats::resolve_initial_camera(bsp.entities);
    scene.skybox_3d = formats::extract_sky_camera(bsp.entities);
    scene.fog_controller = formats::extract_fog_controller(bsp.entities);
    scene.cubemap_origins = formats::extract_env_cubemaps(bsp.entities);
    scene.color_corrections = formats::extract_color_corrections(bsp.entities);
    for (const auto& cc : scene.color_corrections) {
        if (cc.start_disabled || cc.filename.empty()) continue;
        if (auto norm = vfs::normalize_virtual_path(cc.filename)) {
            if (auto bytes = vfs.read_file(*norm)) {
                constexpr size_t k_source_cc_raw_bytes = 32u * 32u * 32u * 3u;
                if (bytes->data.size() == k_source_cc_raw_bytes) {
                    scene.color_correction_raw_lut.resize(k_source_cc_raw_bytes);
                    std::memcpy(scene.color_correction_raw_lut.data(), bytes->data.data(), k_source_cc_raw_bytes);
                    break;
                }
                log::warn("color_correction LUT '{}' has unexpected size {} (expected {})", *norm, bytes->data.size(),
                          k_source_cc_raw_bytes);
            }
        }
    }
    scene.entities = bsp.entities;

    // Copy BSP visibility tree data for runtime CPU PVS culling
    scene.bsp_planes = bsp.planes;
    scene.bsp_nodes = bsp.nodes;
    scene.leaf_clusters.resize(bsp.leafs.size());
    for (size_t i = 0; i < bsp.leafs.size(); ++i) {
        scene.leaf_clusters[i] = bsp.leafs[i].cluster;
    }
    scene.world_head_node = bsp.models.empty() ? 0 : bsp.models[0].head_node;
    scene.visibility = bsp.visibility;

    // Identify 3D skybox clusters (visible from sky_camera leaf)
    int32_t sky_cluster = -1;
    if (scene.skybox_3d.has_value()) {
        const int32_t sky_leaf = bsp.find_leaf_for_point(scene.skybox_3d->origin);
        if (sky_leaf >= 0 && static_cast<size_t>(sky_leaf) < bsp.leafs.size()) {
            sky_cluster = bsp.leafs[static_cast<size_t>(sky_leaf)].cluster;
        }
    }

    // Map each world face to its primary cluster (first leaf with valid cluster referencing it)
    std::vector<int32_t> face_cluster(bsp.faces.size(), -1);
    for (const auto& leaf : bsp.leafs) {
        if (leaf.cluster < 0) continue;
        const size_t start = leaf.first_leaf_face;
        const size_t end = std::min(bsp.leaf_faces.size(), start + static_cast<size_t>(leaf.num_leaf_faces));
        for (size_t lf = start; lf < end; ++lf) {
            const uint16_t face_idx = bsp.leaf_faces[lf];
            if (face_idx < face_cluster.size() && face_cluster[face_idx] < 0) {
                face_cluster[face_idx] = leaf.cluster;
            }
        }
    }

    detail::BuilderContext ctx(bsp, vfs, options, scene);
    if (!bsp.vert_normals.empty() && !bsp.vert_normal_indices.empty()) {
        const size_t vn_limit = bsp.vert_normal_indices.size();
        ctx.face_vert_normal_offsets.resize(bsp.faces.size(), vn_limit + 1u);
        size_t vn_cursor = 0u;
        for (size_t fi = 0; fi < bsp.faces.size(); ++fi) {
            ctx.face_vert_normal_offsets[fi] = vn_cursor;
            if (bsp.faces[fi].num_edges > 0) {
                const size_t n = static_cast<size_t>(bsp.faces[fi].num_edges);
                vn_cursor =
                    (vn_cursor <= vn_limit && n <= vn_limit - vn_cursor) ? (vn_cursor + n) : (vn_limit + 1u);
            }
        }
    }
    ctx.resolve_2d_skybox();


    detail::build_world_geometry(ctx, sky_cluster, face_cluster);
    detail::build_static_props(ctx, sky_cluster);
    detail::build_dynamic_props_and_npcs(ctx, sky_cluster);
    detail::build_sprites_and_effects(ctx, sky_cluster);
    detail::build_collision(bsp, vfs, scene, ctx.pool);
    build_cubemap_probes(scene, options.solid_world_bvh);

    // 8. Load M10 navigation nodegraph (.ain from VFS, or fallback from BSP info_node* entities)
    {
        auto ain_res = formats::load_ain_from_vfs(vfs, map_name);
        if (ain_res) {
            scene.nav_graph = std::move(*ain_res);
            log::info("Loaded AIN nodegraph for '{}': {} nodes, {} links (v{}, mapRev={})", scene.map_name,
                      scene.nav_graph.nodes.size(), scene.nav_graph.links.size(), scene.nav_graph.version,
                      scene.nav_graph.map_version);
        } else {
            scene.nav_graph = formats::build_fallback_ain_from_entities(bsp.entities);
            if (!scene.nav_graph.empty()) {
                log::info("Built fallback entity nodegraph for '{}': {} nodes, {} links", scene.map_name,
                          scene.nav_graph.nodes.size(), scene.nav_graph.links.size());
            }
        }
    }

    log::info("Built WorldScene '{}': verts={}, tris={}, batches={}, bumpedFaces={}, waterBatches={}, cubemaps={}, "
              "sprites={}, npcs={}, navNodes={}, props={} (vhv={}, batches={}), mats={}, textures={}, lightmap={}x{} "
              "({} faces)",
              scene.map_name, scene.vertices.size(), scene.indices.size() / 3u, scene.batches.size(),
              scene.bumped_lightmap_face_count, scene.water_batch_count, scene.cubemap_count, scene.sprite_count,
              scene.npc_count, scene.nav_graph.nodes.size(), scene.static_prop_count, scene.static_prop_vhv_count,
              scene.prop_batches.size(), scene.materials.size(), scene.textures.size(), scene.lightmap_atlas.width,
              scene.lightmap_atlas.height, scene.lightmap_atlas.packed_face_count);

    return scene;
}

Result<WorldScene> load_world_scene_from_vfs(vfs::FileSystem& vfs, std::string_view map_name_or_path,
                                             const SceneBuildOptions& options) {

    const std::string map_path = util::normalize_map_virtual_path(map_name_or_path, false);

    auto raw_bsp = vfs.read_file(map_path);
    if (!raw_bsp) return std::unexpected(raw_bsp.error());

    auto bsp_res = formats::parse_bsp(raw_bsp->data);
    if (!bsp_res) return std::unexpected(bsp_res.error());

    bool pak_mounted = false;
    auto pak_res = formats::extract_bsp_pakfile(raw_bsp->data);
    if (pak_res && !pak_res->empty()) {
        if (auto m = vfs.mount_pakfile(std::move(*pak_res)); !m) {
            return std::unexpected(m.error());
        }
        pak_mounted = true;
    } else {
        vfs.unmount_pakfile();
    }

    // Release raw BSP bytes before building textures, lightmaps, and props.
    std::vector<std::byte>().swap(raw_bsp->data);

    auto scene_res = build_world_scene(*bsp_res, vfs, map_name_or_path, options);
    if (!scene_res && pak_mounted) {
        vfs.unmount_pakfile();
    }
    return scene_res;
}

} // namespace slw::scene
