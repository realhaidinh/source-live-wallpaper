#include <doctest/doctest.h>

#include "slw/core/hash.hpp"
#include "slw/core/math.hpp"
#include "slw/core/thread_pool.hpp"
#include "slw/core/triangle_bvh.hpp"
#include "slw/formats/mdl.hpp"
#include "slw/scene/lightmap_atlas.hpp"
#include "slw/scene/scene_builder.hpp"
#include "slw/scene/scene_cache.hpp"
#include "slw/scene/scene_ir.hpp"
#include "slw/sim/sim_world.hpp"
#include "slw/vfs/steam.hpp"
#include "slw/vfs/vfs.hpp"

#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <span>
#include <vector>

namespace {

struct TempDirGuard {
    std::filesystem::path path;
    explicit TempDirGuard(std::string_view tag) {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        path = std::filesystem::temp_directory_path() / ("slw_scene_" + std::string(tag) + "_" + std::to_string(stamp));
        std::filesystem::create_directories(path);
    }
    ~TempDirGuard() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

void write_text_file(const std::filesystem::path& path, std::string_view text) {
    std::filesystem::create_directories(path.parent_path());
    std::ofstream ofs(path, std::ios::out | std::ios::binary);
    REQUIRE(ofs.is_open());
    ofs.write(text.data(), static_cast<std::streamsize>(text.size()));
}

} // namespace

TEST_CASE("Half-float conversion and LightmapAtlasPacker border clamping + dynamic resize") {
    CHECK(slw::scene::half_to_float(slw::scene::float_to_half(0.0f)) == doctest::Approx(0.0f));
    CHECK(slw::scene::half_to_float(slw::scene::float_to_half(1.0f)) == doctest::Approx(1.0f));
    CHECK(slw::scene::half_to_float(slw::scene::float_to_half(4.5f)) == doctest::Approx(4.5f));
    CHECK(slw::scene::half_to_float(slw::scene::float_to_half(100.0f)) == doctest::Approx(100.0f));

    // Start tiny (64x64) and force resize to 128x64 / 128x128
    slw::scene::LightmapAtlasPacker packer(64, 512);
    std::vector<slw::formats::ColorRGBExp32> block(32 * 32, { 255, 128, 0, 2 }); // linear R=4.0, G~2.0

    std::vector<uint32_t> ids;
    for (int i = 0; i < 5; ++i) {
        auto id = packer.add_lightmap(32, 32, block);
        REQUIRE(id.has_value());
        ids.push_back(*id);
    }

    const auto atlas = packer.finalize();
    const auto rect0 = packer.final_rect(ids[0]);
    CHECK(atlas.width >= 128);
    CHECK(atlas.packed_face_count == 5);
    REQUIRE(atlas.rgba16f_data.size() == static_cast<size_t>(atlas.width) * atlas.height * 4u);

    // Check default fallback white texel at (1, 1)
    const size_t white_idx = (1u * atlas.width + 1u) * 4u;
    CHECK(slw::scene::half_to_float(atlas.rgba16f_data[white_idx + 0u]) == doctest::Approx(1.0f));
    CHECK(slw::scene::half_to_float(atlas.rgba16f_data[white_idx + 3u]) == doctest::Approx(1.0f));

    // Check 1-px clamped border around first packed rect (top-left border corner at x-1, y-1)
    const uint32_t bx = rect0.x - 1u;
    const uint32_t by = rect0.y - 1u;
    const size_t border_idx = (static_cast<size_t>(by) * atlas.width + bx) * 4u;
    CHECK(slw::scene::half_to_float(atlas.rgba16f_data[border_idx + 0u]) == doctest::Approx(4.0f).epsilon(0.02));
    CHECK(slw::scene::half_to_float(atlas.rgba16f_data[border_idx + 1u]) == doctest::Approx(2.0f).epsilon(0.02));
}

TEST_CASE("Synthetic displacement tessellation (power=2) and CCW outward winding") {
    TempDirGuard tmp("disp");
    write_text_file(tmp.path / "materials" / "nature" / "blendgrass.vmt", R"(
        "WorldVertexTransition"
        {
            "$basetexture" "nature/grass01"
            "$basetexture2" "nature/dirt01"
        }
    )");

    slw::vfs::FileSystem vfs;
    vfs.add_game_loose_dir(tmp.path);

    slw::formats::BspFile bsp{};
    bsp.version = 20;
    bsp.using_hdr = true;

    // Single flat quad on Z = 0, normal = +Z
    bsp.planes.push_back(slw::formats::BspPlane{ glm::vec3(0.0f, 0.0f, 1.0f), 0.0f, 2 });
    bsp.vertices = {
        glm::vec3(0.0f, 0.0f, 0.0f),
        glm::vec3(0.0f, 128.0f, 0.0f),
        glm::vec3(128.0f, 128.0f, 0.0f),
        glm::vec3(128.0f, 0.0f, 0.0f),
    };
    bsp.edges = { { 0, 1 }, { 1, 2 }, { 2, 3 }, { 3, 0 } };
    bsp.surf_edges = { 0, 1, 2, 3 };

    bsp.tex_data_strings = { "nature/blendgrass" };
    bsp.tex_data.push_back(slw::formats::BspTexData{ glm::vec3(1.0f), 0, 128, 128, 128, 128 });

    slw::formats::BspTexInfo ti{};
    ti.texture_vecs[0] = glm::vec4(1.0f, 0.0f, 0.0f, 0.0f);
    ti.texture_vecs[1] = glm::vec4(0.0f, 1.0f, 0.0f, 0.0f);
    ti.tex_data = 0;
    bsp.tex_info.push_back(ti);

    slw::formats::BspFace face{};
    face.plane_num = 0;
    face.side = 0;
    face.first_edge = 0;
    face.num_edges = 4;
    face.tex_info = 0;
    face.disp_info = 0;
    bsp.faces.push_back(face);

    slw::formats::BspModel world{};
    world.first_face = 0;
    world.num_faces = 1;
    bsp.models.push_back(world);

    slw::formats::BspDispInfo disp{};
    disp.start_position = glm::vec3(0.0f, 0.0f, 0.0f);
    disp.disp_vert_start = 0;
    disp.power = 2; // 5x5 grid = 25 vertices, 16 quads = 32 triangles
    bsp.disp_infos.push_back(disp);

    bsp.disp_verts.resize(25);
    for (size_t i = 0; i < 25; ++i) {
        bsp.disp_verts[i].vec = glm::vec3(0.0f, 0.0f, 1.0f);
        bsp.disp_verts[i].dist = (i == 12) ? 24.0f : 0.0f; // Center vertex raised by +24
        bsp.disp_verts[i].alpha = (i == 12) ? 255.0f : 0.0f;
    }

    slw::scene::SceneBuildOptions opt{};
    opt.decode_textures = false; // Textures aren't on disk in this unit test
    auto scene_res = slw::scene::build_world_scene(bsp, vfs, "synthetic_disp", opt);
    REQUIRE(scene_res.has_value());

    CHECK(scene_res->displacement_count == 1);
    CHECK(scene_res->vertices.size() == 25);
    CHECK(scene_res->indices.size() == 32 * 3);
    CHECK(scene_res->vertices[12].position.z == doctest::Approx(24.0f));
    CHECK(scene_res->vertices[12].blend_weights.x == doctest::Approx(0.0f));
    CHECK(scene_res->vertices[12].blend_weights.y == doctest::Approx(1.0f));
    CHECK(scene_res->vertices[12].blend_weights.z == doctest::Approx(0.0f));
    CHECK(scene_res->vertices[12].blend_weights.w == doctest::Approx(0.0f));

    // Verify every triangle has positive Z cross product (outward CCW winding)
    for (size_t t = 0; t < scene_res->indices.size(); t += 3) {
        const glm::vec3& p0 = scene_res->vertices[scene_res->indices[t + 0]].position;
        const glm::vec3& p1 = scene_res->vertices[scene_res->indices[t + 1]].position;
        const glm::vec3& p2 = scene_res->vertices[scene_res->indices[t + 2]].position;
        CHECK(glm::cross(p1 - p0, p2 - p0).z > 0.0f);
    }
}

TEST_CASE("VBSP face.side=1 keeps plane normal and produces outward CCW winding") {
    TempDirGuard tmp("side1");
    write_text_file(tmp.path / "materials" / "brick" / "wall.vmt", R"(
        "LightmappedGeneric"
        {
            "$basetexture" "brick/wall01"
        }
    )");

    slw::vfs::FileSystem vfs;
    vfs.add_game_loose_dir(tmp.path);

    slw::formats::BspFile bsp{};
    bsp.version = 20;
    bsp.using_hdr = true;

    // Outward plane normal is +Z; surf_edges are wound CW relative to +Z (Source VBSP convention).
    bsp.planes.push_back(slw::formats::BspPlane{ glm::vec3(0.0f, 0.0f, 1.0f), 0.0f, 2 });
    bsp.vertices = {
        glm::vec3(0.0f, 0.0f, 0.0f),
        glm::vec3(0.0f, 128.0f, 0.0f),
        glm::vec3(128.0f, 128.0f, 0.0f),
        glm::vec3(128.0f, 0.0f, 0.0f),
    };
    bsp.edges = { { 0, 1 }, { 1, 2 }, { 2, 3 }, { 3, 0 } };
    bsp.surf_edges = { 0, 1, 2, 3 };
    bsp.tex_data_strings = { "brick/wall" };
    bsp.tex_data.push_back(slw::formats::BspTexData{ glm::vec3(1.0f), 0, 128, 128, 128, 128 });

    slw::formats::BspTexInfo ti{};
    ti.texture_vecs[0] = glm::vec4(1.0f, 0.0f, 0.0f, 0.0f);
    ti.texture_vecs[1] = glm::vec4(0.0f, 1.0f, 0.0f, 0.0f);
    ti.tex_data = 0;
    bsp.tex_info.push_back(ti);

    slw::formats::BspFace face{};
    face.plane_num = 0;
    face.side = 1; // Must NOT invert plane.normal!
    face.first_edge = 0;
    face.num_edges = 4;
    face.tex_info = 0;
    bsp.faces.push_back(face);

    slw::formats::BspModel world{};
    world.first_face = 0;
    world.num_faces = 1;
    bsp.models.push_back(world);

    slw::scene::SceneBuildOptions opt{};
    opt.decode_textures = false;
    auto scene_res = slw::scene::build_world_scene(bsp, vfs, "synthetic_side1", opt);
    REQUIRE(scene_res.has_value());
    REQUIRE(scene_res->indices.size() == 6);

    for (const auto& v : scene_res->vertices) {
        CHECK(v.normal.z == doctest::Approx(1.0f));
    }
    for (size_t t = 0; t < scene_res->indices.size(); t += 3) {
        const glm::vec3& p0 = scene_res->vertices[scene_res->indices[t + 0]].position;
        const glm::vec3& p1 = scene_res->vertices[scene_res->indices[t + 1]].position;
        const glm::vec3& p2 = scene_res->vertices[scene_res->indices[t + 2]].position;
        CHECK(glm::cross(p1 - p0, p2 - p0).z > 0.0f);
    }
}

TEST_CASE("CollectVisibleBatches guards zero skybox3D.scale") {
    slw::scene::WorldScene scene{};
    slw::formats::SkyCameraInfo sky{};
    sky.origin = glm::vec3(0.0f);
    sky.scale = 0.0f; // Must fall back to 16.0 instead of dividing by zero
    scene.skybox_3d = sky;

    slw::scene::DrawBatch b0{};
    b0.index_count = 3;
    b0.is_3d_skybox = true;
    b0.pass_kind = slw::scene::RenderPassKind::Translucent;
    b0.bounds_min = glm::vec3(-10.0f);
    b0.bounds_max = glm::vec3(10.0f);
    b0.sort_center = glm::vec3(50.0f, 0.0f, 0.0f);

    slw::scene::DrawBatch b1 = b0;
    b1.sort_center = glm::vec3(200.0f, 0.0f, 0.0f);
    scene.batches = { b0, b1 };

    const glm::mat4 view = glm::lookAtRH(glm::vec3(0.0f), glm::vec3(1.0f, 0.0f, 0.0f), glm::vec3(0.0f, 0.0f, 1.0f));
    const glm::mat4 proj = slw::math::make_perspective_vulkan_zo(75.0f, 16.0f / 9.0f, 4.0f, 4000.0f);
    const auto frustum = slw::scene::FrustumPlanes::from_view_proj_vulkan_zo(proj * view);

    const auto vis = scene.collect_visible_batches(glm::vec3(0.0f), frustum, nullptr);
    REQUIRE(vis.sky3d_translucent.size() == 2);
    CHECK(vis.sky3d_translucent[0] == 1);
    CHECK(vis.sky3d_translucent[1] == 0);
}

TEST_CASE("FrustumPlanes Vulkan ZO culling and translucent back-to-front sorting") {
    slw::scene::WorldScene scene{};

    // Camera at origin looking +X, up +Z
    const glm::mat4 view = glm::lookAtRH(glm::vec3(0.0f), glm::vec3(1.0f, 0.0f, 0.0f), glm::vec3(0.0f, 0.0f, 1.0f));
    const glm::mat4 proj = slw::math::make_perspective_vulkan_zo(75.0f, 16.0f / 9.0f, 4.0f, 4000.0f);
    const auto frustum = slw::scene::FrustumPlanes::from_view_proj_vulkan_zo(proj * view);

    // Batch 0: opaque in front (+X = 100) -> visible
    slw::scene::DrawBatch b0{};
    b0.index_count = 3;
    b0.pass_kind = slw::scene::RenderPassKind::Opaque;
    b0.bounds_min = glm::vec3(90.0f, -10.0f, -10.0f);
    b0.bounds_max = glm::vec3(110.0f, 10.0f, 10.0f);

    // Batch 1: opaque behind camera (-X = -100) -> culled
    slw::scene::DrawBatch b1{};
    b1.index_count = 3;
    b1.pass_kind = slw::scene::RenderPassKind::Opaque;
    b1.bounds_min = glm::vec3(-110.0f, -10.0f, -10.0f);
    b1.bounds_max = glm::vec3(-90.0f, 10.0f, 10.0f);

    // Batch 2 (near translucent, x=50) & Batch 3 (far translucent, x=300)
    slw::scene::DrawBatch b2{};
    b2.index_count = 3;
    b2.pass_kind = slw::scene::RenderPassKind::Translucent;
    b2.bounds_min = glm::vec3(45.0f, -5.0f, -5.0f);
    b2.bounds_max = glm::vec3(55.0f, 5.0f, 5.0f);
    b2.sort_center = glm::vec3(50.0f, 0.0f, 0.0f);

    slw::scene::DrawBatch b3{};
    b3.index_count = 3;
    b3.pass_kind = slw::scene::RenderPassKind::Translucent;
    b3.bounds_min = glm::vec3(295.0f, -5.0f, -5.0f);
    b3.bounds_max = glm::vec3(305.0f, 5.0f, 5.0f);
    b3.sort_center = glm::vec3(300.0f, 0.0f, 0.0f);

    scene.batches = { b0, b1, b2, b3 };

    const auto vis = scene.collect_visible_batches(glm::vec3(0.0f), frustum);
    REQUIRE(vis.world_opaque.size() == 1);
    CHECK(vis.world_opaque[0] == 0);
    REQUIRE(vis.world_translucent.size() == 2);
    CHECK(vis.world_translucent[0] == 3); // Farther batch first!
    CHECK(vis.world_translucent[1] == 2);
}

TEST_CASE("Optional real HL2 WorldScene build: background05, background01, background02") {
    auto hl2_dir = slw::vfs::find_hl2_game_dir();
    if (!hl2_dir) {
        return; // Clean skip if HL2 is not installed
    }

    slw::vfs::FileSystem vfs;
    REQUIRE(vfs.mount_game_directory(*hl2_dir).has_value());

    // 1. background05 (smoke test: 0 displacements, no 3D skybox, 1 StartDisabled brush skipped)
    {
        auto res = slw::scene::load_world_scene_from_vfs(vfs, "background05");
        REQUIRE(res.has_value());
        CHECK(res->using_hdr == true);
        CHECK(res->vertices.size() > 1000);
        CHECK(res->indices.size() > 1000);
        CHECK(!res->batches.empty());
        CHECK(res->lightmap_atlas.packed_face_count > 100);
        CHECK(res->skipped_disabled_brush_count >= 1);
        CHECK(!res->skybox_3d.has_value());
        CHECK(res->skybox_2d.is_complete());
        REQUIRE(res->initial_camera.has_value());

        const auto basis = slw::math::qangle_to_basis(res->initial_camera->angles);
        const glm::mat4 view =
            glm::lookAtRH(res->initial_camera->origin, res->initial_camera->origin + basis.forward, basis.up);
        const glm::mat4 proj =
            slw::math::make_perspective_vulkan_zo(res->initial_camera->fov43, 16.0f / 9.0f, 4.0f, 16384.0f);
        const auto vis = res->collect_visible_batches(res->initial_camera->origin,
                                                      slw::scene::FrustumPlanes::from_view_proj_vulkan_zo(proj * view));
        CHECK(!vis.world_opaque.empty());
    }

    // 2. background01 (v0.1 primary acceptance map: 3D skybox Citadel + 2D skybox + brushes)
    {
        auto res = slw::scene::load_world_scene_from_vfs(vfs, "background01");
        REQUIRE(res.has_value());
        const auto monitors = slw::formats::resolve_monitor_cameras(res->entities);
        REQUIRE(monitors.size() == 3);
        for (const auto& monitor : monitors) {
            CHECK(monitor.camera_entity_index == monitors.front().camera_entity_index);
            CHECK(monitor.origin.x == doctest::Approx(914.0f));
            CHECK(monitor.origin.y == doctest::Approx(7605.0f));
            CHECK(monitor.fov == doctest::Approx(20.0f));
            CHECK(monitor.resolution == 256);
        }
        CHECK(res->skybox_3d.has_value());
        CHECK(res->skybox_2d.is_complete());
        CHECK(res->lightmap_atlas.packed_face_count > 500);
        CHECK(res->static_prop_count > 50);
        CHECK(!res->prop_vertices.empty());
        CHECK(!res->prop_indices.empty());
        CHECK(!res->prop_batches.empty());

        size_t monitor_materials = 0;
        for (const auto& mat : res->materials) {
            if (!mat.monitor_slate) continue;
            ++monitor_materials;
            CHECK(mat.pass_kind == slw::scene::RenderPassKind::Translucent);
            REQUIRE(mat.base_texture_idx < res->textures.size());
            REQUIRE(mat.base_texture2_idx < res->textures.size());
            CHECK(res->textures[mat.base_texture_idx].vtf_path == "materials/props/paperposter003a.vtf");
            CHECK(res->textures[mat.base_texture2_idx].vtf_path == "materials/dev/dev_combinescanline.vtf");
        }
        CHECK(monitor_materials == 2);

        size_t sky3d_batch_count = 0;
        for (const auto& b : res->batches) {
            if (b.is_3d_skybox) ++sky3d_batch_count;
        }
        CHECK(sky3d_batch_count > 0);

        size_t sky3d_prop_count = 0;
        for (const auto& pb : res->prop_batches) {
            if (pb.is_3d_skybox) ++sky3d_prop_count;
        }
        CHECK(sky3d_prop_count > 0);
    }

    // 3. background02 (91 displacements + WorldVertexTransition + 3D skybox)
    {
        auto res = slw::scene::load_world_scene_from_vfs(vfs, "background02");
        REQUIRE(res.has_value());
        CHECK(res->displacement_count == 91);
        CHECK(res->static_prop_count > 50);
        // Includes prop_dynamic (15) + prop_physics (31)
        CHECK(res->dynamic_prop_count >= 40);
        CHECK(res->skybox_3d.has_value());
        CHECK(res->skybox_2d.is_complete());
    }

    // 4. background06 & background07 (.vhv per-vertex-lit static props)
    {
        auto res6 = slw::scene::load_world_scene_from_vfs(vfs, "background06");
        REQUIRE(res6.has_value());
        CHECK(res6->static_prop_count > 100);
        CHECK(res6->static_prop_vhv_count > 0);

        auto res7 = slw::scene::load_world_scene_from_vfs(vfs, "background07");
        REQUIRE(res7.has_value());
        CHECK(res7->static_prop_count > 100);
        CHECK(res7->static_prop_vhv_count > 0);
    }

    vfs.unmount_pakfile();
}

TEST_CASE("Monitor cameras resolve targets case insensitively and ignore missing cameras") {
    const auto entities = slw::formats::parse_entity_lump(R"(
        { "classname" "func_monitor" "target" "CAMERA" "StartDisabled" "1" }
        { "classname" "func_monitor" "target" "absent" }
        { "classname" "point_camera" "targetname" "camera" "origin" "1 2 3"
          "angles" "10 20 30" "fov" "45" "resolution" "512" }
    )");
    REQUIRE(entities);
    const auto monitors = slw::formats::resolve_monitor_cameras(*entities);
    REQUIRE(monitors.size() == 1);
    CHECK(monitors[0].monitor_entity_index == 0);
    CHECK(monitors[0].camera_entity_index == 2);
    CHECK(monitors[0].origin == glm::vec3(1.0f, 2.0f, 3.0f));
    CHECK(monitors[0].angles == glm::vec3(10.0f, 20.0f, 30.0f));
    CHECK(monitors[0].fov == doctest::Approx(45.0f));
    CHECK(monitors[0].resolution == 512);
    CHECK(monitors[0].start_disabled);
}

TEST_CASE("AddBumpedLightmap packs 4 side-by-side blocks with clamped borders") {
    slw::scene::LightmapAtlasPacker packer(64, 512);
    const std::vector<slw::formats::ColorRGBExp32> flat(4 * 4, { 128, 128, 128, 0 });
    const std::vector<slw::formats::ColorRGBExp32> b1(4 * 4, { 255, 0, 0, 1 }); // linear R ~ 2
    const std::vector<slw::formats::ColorRGBExp32> b2(4 * 4, { 0, 255, 0, 1 }); // linear G ~ 2
    const std::vector<slw::formats::ColorRGBExp32> b3(4 * 4, { 0, 0, 255, 1 }); // linear B ~ 2

    auto id = packer.add_bumped_lightmap(4, 4, flat, b1, b2, b3);
    REQUIRE(id.has_value());

    const auto atlas = packer.finalize();
    const auto r = packer.final_rect(*id);
    CHECK(r.w == 4);
    CHECK(r.h == 4);

    // Offset +1*(w+2) should sample b1 (red), +2*(w+2) b2 (green), +3*(w+2) b3 (blue)
    const uint32_t stride = 4u + 2u;
    auto sample_r = [&](uint32_t x, uint32_t y) {
        return slw::scene::half_to_float(atlas.rgba16f_data[(static_cast<size_t>(y) * atlas.width + x) * 4u + 0u]);
    };
    auto sample_g = [&](uint32_t x, uint32_t y) {
        return slw::scene::half_to_float(atlas.rgba16f_data[(static_cast<size_t>(y) * atlas.width + x) * 4u + 1u]);
    };
    auto sample_b = [&](uint32_t x, uint32_t y) {
        return slw::scene::half_to_float(atlas.rgba16f_data[(static_cast<size_t>(y) * atlas.width + x) * 4u + 2u]);
    };
    CHECK(sample_r(r.x + stride * 1u, r.y) > 1.5f);
    CHECK(sample_g(r.x + stride * 2u, r.y) > 1.5f);
    CHECK(sample_b(r.x + stride * 3u, r.y) > 1.5f);
    // Border clamp on b1 left border (x - 1)
    CHECK(sample_r(r.x + stride * 1u - 1u, r.y) > 1.5f);
}

TEST_CASE("ParseVhv decodes valid v2 BGRA8888 colors and rejects truncated input") {
    auto write_u32 = [](std::vector<std::byte>& buf, size_t off, uint32_t v) {
        std::memcpy(buf.data() + off, &v, sizeof(v));
    };

    // Valid synthetic VHV v2: 40-byte header + 28-byte mesh header + 2 BGRA8888 vertices
    std::vector<std::byte> buf(40 + 28 + 8, std::byte{ 0 });
    write_u32(buf, 0, 2u);          // version
    write_u32(buf, 4, 0x12345678u); // checksum
    write_u32(buf, 8, 0x04u);       // vertex_flags (compressed/BGRA8888)
    write_u32(buf, 12, 4u);         // vertex_size
    write_u32(buf, 16, 2u);         // total_verts
    write_u32(buf, 20, 1u);         // num_meshes
    // MeshHeader_t at offset 40: lod=0, num_verts=2, offset=68
    write_u32(buf, 40 + 0, 0u);
    write_u32(buf, 40 + 4, 2u);
    write_u32(buf, 40 + 8, 68u);
    // Vertex 0: B=0, G=128, R=255, A=255
    buf[68 + 0] = std::byte{ 0 };
    buf[68 + 1] = std::byte{ 128 };
    buf[68 + 2] = std::byte{ 255 };
    buf[68 + 3] = std::byte{ 255 };
    // Vertex 1: B=255, G=0, R=0, A=255
    buf[72 + 0] = std::byte{ 255 };
    buf[72 + 1] = std::byte{ 0 };
    buf[72 + 2] = std::byte{ 0 };
    buf[72 + 3] = std::byte{ 255 };

    auto res = slw::formats::parse_vhv(buf);
    REQUIRE(res.has_value());
    CHECK(res->version == 2);
    CHECK(res->checksum == 0x12345678);
    REQUIRE(res->mesh_colors.size() == 1);
    REQUIRE(res->mesh_colors[0].size() == 2);
    constexpr float k_overbright = 4.5947934f;
    CHECK(res->mesh_colors[0][0].r == doctest::Approx(1.0f * k_overbright).epsilon(0.005));
    CHECK(res->mesh_colors[0][0].g == doctest::Approx(std::pow(128.0f / 255.0f, 2.2f) * k_overbright).epsilon(0.005));
    CHECK(res->mesh_colors[0][0].b == doctest::Approx(0.0f));
    CHECK(res->mesh_colors[0][1].b == doctest::Approx(1.0f * k_overbright).epsilon(0.005));

    // Truncated input must fail cleanly
    auto bad = slw::formats::parse_vhv(std::span<const std::byte>(buf.data(), 20));
    CHECK(!bad.has_value());

    // Invalid vertex flags
    auto bad_flags = buf;
    write_u32(bad_flags, 8, 0x00u);
    CHECK(!slw::formats::parse_vhv(bad_flags).has_value());

    // Invalid vertex size
    auto bad_size = buf;
    write_u32(bad_size, 12, 8u);
    CHECK(!slw::formats::parse_vhv(bad_size).has_value());

    // OOB mesh color offset
    auto bad_off = buf;
    write_u32(bad_off, 40 + 8, 9999u);
    CHECK(!slw::formats::parse_vhv(bad_off).has_value());

    // Non-zero LOD mesh should be skipped
    auto non_zero_lod = buf;
    write_u32(non_zero_lod, 40 + 0, 1u);
    auto nz_res = slw::formats::parse_vhv(non_zero_lod);
    REQUIRE(nz_res.has_value());
    CHECK(nz_res->mesh_colors.empty());
}

TEST_CASE("ParseStaticModel checks offsets, tristrip/trilist, VVD fixups, and OOB verts") {
    auto put_i32 = [](std::vector<std::byte>& b, size_t off, int32_t v) {
        std::memcpy(b.data() + off, &v, 4);
    };
    auto put_i16 = [](std::vector<std::byte>& b, size_t off, int16_t v) {
        std::memcpy(b.data() + off, &v, 2);
    };
    auto put_f32 = [](std::vector<std::byte>& b, size_t off, float v) {
        std::memcpy(b.data() + off, &v, 4);
    };

    const int32_t k_chk = 0x55AA1234;

    auto make_triad = [&](int16_t num_bones, uint8_t strip_flags, bool is_strip, uint16_t bad_vert_id,
                          int32_t vvd_checksum, bool with_fixup, bool overflow_fixup) {
        // Minimal MDL v44
        const size_t mdl_tex_off = 256;
        const size_t mdl_tex_name_off = 320;
        const size_t mdl_bp_off = 352;
        const size_t mdl_model_off = 368;
        const size_t mdl_mesh_off = 520;
        const size_t mdl_skin_off = 640;
        std::vector<std::byte> mdl(660, std::byte{ 0 });
        std::memcpy(mdl.data(), "IDST", 4);
        put_i32(mdl, 4, 44);
        put_i32(mdl, 8, k_chk);
        put_i32(mdl, 152, 0x00000042); // studiohdr_t::flags at offset 152
        put_i32(mdl, 156, 7);          // numbones at offset 156 (must NOT be read as flags)
        put_i32(mdl, 204, 2);          // numtextures
        put_i32(mdl, 208, static_cast<int32_t>(mdl_tex_off));
        put_i32(mdl, 220, 1);          // numskinref
        put_i32(mdl, 224, 2);          // numskinfamilies
        put_i32(mdl, 228, static_cast<int32_t>(mdl_skin_off));
        put_i32(mdl, 232, 1);          // numbodyparts
        put_i32(mdl, 236, static_cast<int32_t>(mdl_bp_off));
        // texture 0 -> "tex0", texture 1 -> "tex1"
        put_i32(mdl, mdl_tex_off + 0, static_cast<int32_t>(mdl_tex_name_off - mdl_tex_off));
        put_i32(mdl, mdl_tex_off + 64, static_cast<int32_t>(mdl_tex_name_off + 8 - (mdl_tex_off + 64)));
        std::memcpy(mdl.data() + mdl_tex_name_off, "tex0", 4);
        std::memcpy(mdl.data() + mdl_tex_name_off + 8, "tex1", 4);
        // skin table: family 0 -> tex 0, family 1 -> tex 1
        put_i16(mdl, mdl_skin_off + 0, 0);
        put_i16(mdl, mdl_skin_off + 2, 1);
        // bodypart 0
        put_i32(mdl, mdl_bp_off + 4, 1);
        put_i32(mdl, mdl_bp_off + 12, static_cast<int32_t>(mdl_model_off - mdl_bp_off));
        // model 0
        put_i32(mdl, mdl_model_off + 72, 1);
        put_i32(mdl, mdl_model_off + 76, static_cast<int32_t>(mdl_mesh_off - mdl_model_off));
        put_i32(mdl, mdl_model_off + 84, 0);
        // mesh 0
        put_i32(mdl, mdl_mesh_off + 0, 0); // skin_ref_index = 0
        put_i32(mdl, mdl_mesh_off + 12, 0);

        // Minimal VVD v4 with 4 vertices (quad corners)
        const int32_t num_verts = 4;
        const size_t fixup_start = 64;
        const int32_t num_fixups = overflow_fixup ? 2 : (with_fixup ? 1 : 0);
        const size_t vert_start = 64 + static_cast<size_t>(num_fixups) * 12;
        std::vector<std::byte> vvd(vert_start + static_cast<size_t>(num_verts) * 48, std::byte{ 0 });
        std::memcpy(vvd.data(), "IDSV", 4);
        put_i32(vvd, 4, 4);
        put_i32(vvd, 8, vvd_checksum);
        put_i32(vvd, 16, num_verts);
        put_i32(vvd, 48, num_fixups);
        put_i32(vvd, 52, static_cast<int32_t>(fixup_start));
        put_i32(vvd, 56, static_cast<int32_t>(vert_start));
        if (with_fixup || overflow_fixup) {
            put_i32(vvd, fixup_start + 0, 0);
            put_i32(vvd, fixup_start + 4, 0);
            put_i32(vvd, fixup_start + 8, num_verts);
            if (overflow_fixup) {
                // Second fixup pushes cumulative count beyond num_verts!
                put_i32(vvd, fixup_start + 12 + 0, 0);
                put_i32(vvd, fixup_start + 12 + 4, 0);
                put_i32(vvd, fixup_start + 12 + 8, 1);
            }
        }
        const float pos[4][3] = { { 0, 0, 0 }, { 1, 0, 0 }, { 0, 1, 0 }, { 1, 1, 0 } };
        for (int i = 0; i < 4; ++i) {
            const size_t vo = vert_start + static_cast<size_t>(i) * 48;
            put_f32(vvd, vo + 16, pos[i][0]);
            put_f32(vvd, vo + 20, pos[i][1]);
            put_f32(vvd, vo + 24, pos[i][2]);
            put_f32(vvd, vo + 28, 0.0f);
            put_f32(vvd, vo + 32, 0.0f);
            put_f32(vvd, vo + 36, 1.0f);
        }

        // Minimal VTX v7 hierarchy
        const int32_t num_idx = is_strip ? 4 : 3;
        const size_t bp_off = 36;
        const size_t model_off = bp_off + 8;
        const size_t lod_off = model_off + 8;
        const size_t mesh_off = lod_off + 12;
        const size_t sg_off = mesh_off + 9;
        const size_t verts_off = sg_off + 25;
        const size_t idx_off = verts_off + 4 * 9;
        const size_t strip_off = idx_off + static_cast<size_t>(num_idx) * 2;
        std::vector<std::byte> vtx(strip_off + 27, std::byte{ 0 });
        put_i32(vtx, 0, 7);
        put_i32(vtx, 16, k_chk);
        put_i32(vtx, 28, 1);
        put_i32(vtx, 32, static_cast<int32_t>(bp_off));
        put_i32(vtx, bp_off + 0, 1);
        put_i32(vtx, bp_off + 4, static_cast<int32_t>(model_off - bp_off));
        put_i32(vtx, model_off + 0, 1);
        put_i32(vtx, model_off + 4, static_cast<int32_t>(lod_off - model_off));
        put_i32(vtx, lod_off + 0, 1);
        put_i32(vtx, lod_off + 4, static_cast<int32_t>(mesh_off - lod_off));
        put_i32(vtx, mesh_off + 0, 1);
        put_i32(vtx, mesh_off + 4, static_cast<int32_t>(sg_off - mesh_off));
        put_i32(vtx, sg_off + 0, 4);
        put_i32(vtx, sg_off + 4, static_cast<int32_t>(verts_off - sg_off));
        put_i32(vtx, sg_off + 8, num_idx);
        put_i32(vtx, sg_off + 12, static_cast<int32_t>(idx_off - sg_off));
        put_i32(vtx, sg_off + 16, 1);
        put_i32(vtx, sg_off + 20, static_cast<int32_t>(strip_off - sg_off));
        for (uint16_t vi = 0; vi < 4; ++vi) {
            const uint16_t orig_id = (vi == 3 && bad_vert_id != 0) ? bad_vert_id : vi;
            put_i16(vtx, verts_off + vi * 9 + 4, static_cast<int16_t>(orig_id));
        }
        if (is_strip) {
            put_i16(vtx, idx_off + 0, 0);
            put_i16(vtx, idx_off + 2, 1);
            put_i16(vtx, idx_off + 4, 2);
            put_i16(vtx, idx_off + 6, 3);
        } else {
            put_i16(vtx, idx_off + 0, 0);
            put_i16(vtx, idx_off + 2, 1);
            put_i16(vtx, idx_off + 4, 2);
        }
        put_i32(vtx, strip_off + 0, num_idx);
        put_i32(vtx, strip_off + 4, 0);
        put_i16(vtx, strip_off + 16, num_bones); // num_bones at 16..17
        vtx[strip_off + 18] = static_cast<std::byte>(strip_flags); // flags at 18

        return slw::formats::parse_static_model("synthetic.mdl", mdl, vvd, vtx);
    };

    // 1. TRISTRIP with num_bones=1 (would have broken at old offset 16)
    auto s_res = make_triad(1, 0x02u, true, 0, k_chk, true, false);
    REQUIRE(s_res.has_value());
    CHECK(s_res->flags == 0x00000042u); // studiohdr_t::flags at offset 152
    CHECK(s_res->resolve_texture_index(0, 0) == 0);
    CHECK(s_res->resolve_texture_index(1, 0) == 1);
    REQUIRE(s_res->meshes.size() == 1);
    CHECK(s_res->meshes[0].indices.size() == 6); // 2 triangles from 4-vert strip

    // 2. TRILIST with num_bones=2 (bit 1 set in num_bones must NOT trigger tristrip!)
    auto l_res = make_triad(2, 0x01u, false, 0, k_chk, false, false);
    REQUIRE(l_res.has_value());
    REQUIRE(l_res->meshes.size() == 1);
    CHECK(l_res->meshes[0].indices.size() == 3);

    // 3. Checksum mismatch rejected
    CHECK(!make_triad(1, 0x01u, false, 0, 0x11111111, false, false).has_value());

    // 4. Cumulative VVD fixup overflow rejected
    CHECK(!make_triad(1, 0x02u, true, 0, k_chk, true, true).has_value());

    // 5. Out-of-range VVD vertex skips triangle instead of emitting origin vertex;
    //    vhv_vertex_index still tracks sequential VTX strip-group order (0..3), NOT orig_mesh_vert_id (999).
    auto bad_vert_res = make_triad(1, 0x02u, true, 999, k_chk, false, false);
    REQUIRE(bad_vert_res.has_value());
    REQUIRE(bad_vert_res->meshes.size() == 1);
    CHECK(bad_vert_res->meshes[0].indices.size() == 3); // Only tri (0,1,2) kept; tri with vert 3 dropped
    REQUIRE(bad_vert_res->meshes[0].vertices.size() == 4);
    for (uint32_t vi = 0; vi < 4; ++vi) {
        CHECK(bad_vert_res->meshes[0].vertices[vi].vhv_mesh_index == 0u);
        CHECK(bad_vert_res->meshes[0].vertices[vi].vhv_vertex_index == vi);
    }
}

TEST_CASE("LightmapAtlasPacker grows height at max width and fails atomically") {
    slw::scene::LightmapAtlasPacker packer(64, 128);
    const std::vector<slw::formats::ColorRGBExp32> block(40 * 40, { 255, 255, 255, 0 });
    auto r0 = packer.add_lightmap(40, 40, block);
    REQUIRE(r0.has_value());
    auto r1 = packer.add_lightmap(40, 40, block);
    REQUIRE(r1.has_value());
    // Atlas should have grown width to 128 and height to 64, then grow height to 128 for more entries.
    auto r2 = packer.add_lightmap(40, 40, block);
    REQUIRE(r2.has_value());
    CHECK(packer.width() == 128);
    CHECK(packer.height() == 128);

    // Oversized bumped lightmap (4 * (40 + 2) = 168 > 128) must fail without corrupting prior state
    auto bad = packer.add_bumped_lightmap(40, 40, block, block, block, block);
    CHECK(!bad.has_value());
    const auto atlas = packer.finalize();
    CHECK(atlas.width == 128);
    CHECK(atlas.height == 128);
    CHECK(atlas.packed_face_count == 3);
}

TEST_CASE("SampleAmbientCube decodes CompressedLightCube without /255 scale") {
    slw::formats::BspFile bsp{};
    slw::formats::BspLeaf leaf{};
    leaf.cluster = 0;
    leaf.mins = glm::vec3(-64.0f);
    leaf.maxs = glm::vec3(64.0f);
    leaf.has_embedded_ambient = true;
    for (size_t f = 0; f < 6; ++f) {
        leaf.embedded_ambient_cube[f] = { 128, 64, 0, -10 }; // 128 * 2^-10 = 0.125, 64 * 2^-10 = 0.0625
    }
    bsp.leafs.push_back(leaf);
    const auto cube = bsp.sample_ambient_cube(glm::vec3(0.0f));
    CHECK(cube[0].r == doctest::Approx(0.125f));
    CHECK(cube[0].g == doctest::Approx(0.0625f));
    CHECK(cube[0].b == doctest::Approx(0.0f));
}

TEST_CASE("Baked cubemap proxies measure asymmetric walls and ignore water and isolated obstructions") {
    slw::scene::WorldScene scene{};
    scene.map_name = "maps/Room.bsp";
    auto add_cube = [&](std::string path) {
        auto& tex = scene.textures.emplace_back();
        tex.is_cubemap = true;
        tex.vtf_path = std::move(path);
    };
    add_cube("materials/maps/room/c-10_0_0.hdr.vtf");
    add_cube("materials/maps/room/c290_0_0.vtf");
    add_cube("materials/maps/room/c1_2_3_4.vtf");
    add_cube("materials/maps/other/c1_2_3.vtf");
    add_cube("materials/cubemaps/default.vtf");
    auto wall = [&](float x, float radius, bool water) {
        auto& batch = scene.batches.emplace_back();
        batch.first_index = static_cast<uint32_t>(scene.indices.size());
        batch.index_count = 3;
        batch.is_water = water;
        for (const auto& yz : { glm::vec2(-radius, -radius), glm::vec2(radius, -radius), glm::vec2(0, radius) }) {
            scene.indices.push_back(static_cast<uint32_t>(scene.vertices.size()));
            scene.vertices.emplace_back().position = glm::vec3(x, yz);
        }
    };
    wall(-50, 100, false);
    wall(120, 100, false);
    wall(20, 1, false);
    wall(10, 100, true);
    slw::scene::build_cubemap_probes(scene);
    REQUIRE(scene.cubemap_probes.size() == 2);
    const auto& probe = scene.cubemap_probes.front();
    CHECK(probe.origin.x == -10.0f);
    CHECK(probe.box_min.x == doctest::Approx(-50.0f));
    CHECK(probe.box_max.x == doctest::Approx(120.0f));
    CHECK(probe.box_max.y == doctest::Approx(225.0f));
    CHECK(probe.box_min.z == doctest::Approx(-123.75f));
}

TEST_CASE("Cubemap probe collection preserves sparse texture indices beyond 128") {
    slw::scene::WorldScene scene{};
    scene.map_name = "room";
    scene.textures.resize(200);
    for (size_t i = 1; i < scene.textures.size(); ++i) {
        scene.textures[i].is_cubemap = true;
        scene.textures[i].vtf_path = "materials/maps/room/c" + std::to_string(i) + "_0_0.vtf";
    }
    slw::scene::build_cubemap_probes(scene);
    REQUIRE(scene.cubemap_probes.size() == 199);
    CHECK(scene.cubemap_probes.back().texture_idx == 199);
}

TEST_CASE("Optional real HL2 M7 scene checks: water, cubemaps, fog, sprites") {
    auto hl2_dir = slw::vfs::find_hl2_game_dir();
    if (!hl2_dir) return;

    slw::vfs::FileSystem vfs;
    REQUIRE(vfs.mount_game_directory(*hl2_dir).has_value());

    // background02: has water, cubemaps, and env_fog_controller
    {
        auto s_res = slw::scene::load_world_scene_from_vfs(vfs, "background02");
        REQUIRE(s_res.has_value());
        CHECK(s_res->has_water);
        CHECK(s_res->water_batch_count > 0);
        CHECK(s_res->cubemap_count > 0);
        CHECK_FALSE(s_res->cubemap_probes.empty());
        CHECK(s_res->fog_controller.has_value());
        CHECK(s_res->fog_controller->enabled);
        for (const auto& tex : s_res->textures) {
            if (!tex.is_cubemap) continue;
            CHECK(tex.texture.header.width > 0);
            CHECK(tex.texture.header.width == tex.texture.header.height);
            CHECK(tex.texture.header.depth == 1);
            CHECK(tex.texture.header.faces >= 6);
        }
        bool saw_water_with_cube = false;
        bool saw_horiz_water = false;
        for (const auto& b : s_res->batches) {
            if (b.is_water && b.env_map_cubemap_idx != slw::scene::k_invalid_index) {
                saw_water_with_cube = true;
                CHECK(b.env_map_cubemap_idx < s_res->textures.size());
                CHECK(s_res->textures[b.env_map_cubemap_idx].is_cubemap);
                CHECK(std::any_of(s_res->cubemap_probes.begin(), s_res->cubemap_probes.end(),
                                  [&](const auto& p) { return p.texture_idx == b.env_map_cubemap_idx; }));
            }
            if (b.is_water && b.is_horizontal_water && b.water_approx_area > 1.0f) {
                saw_horiz_water = true;
                CHECK(b.water_plane_z == doctest::Approx(-480.0f).epsilon(2.0));
            }
        }
        CHECK(saw_water_with_cube);
        CHECK(saw_horiz_water);
        bool saw_water_mat_fields = false;
        for (const auto& mat : s_res->materials) {
            if (mat.shader == slw::formats::ShaderKind::Water && mat.is_water_above) {
                if (mat.normal_texture_idx != slw::scene::k_invalid_index) {
                    saw_water_mat_fields = true;
                    CHECK(mat.water_fog_enable);
                    CHECK(mat.water_fog_end > mat.water_fog_start);
                }
            }
        }
        CHECK(saw_water_mat_fields);
        if (s_res->sun_light.has_value()) {
            CHECK(glm::length(s_res->sun_light->dir_to_sun) == doctest::Approx(1.0f).epsilon(0.01));
            CHECK(s_res->sun_light->intensity > 0.0f);
        }
    }
    // background04: has water, cubemaps, fog, and sprites
    {
        auto s_res = slw::scene::load_world_scene_from_vfs(vfs, "background04");
        REQUIRE(s_res.has_value());
        CHECK(s_res->has_water);
        CHECK(s_res->water_batch_count > 0);
        CHECK(s_res->cubemap_count > 0);
        CHECK(s_res->sprite_count > 0);
        CHECK(s_res->fog_controller.has_value());
        bool saw_horiz_water = false;
        for (const auto& b : s_res->batches) {
            if (b.is_water && b.is_horizontal_water && b.water_approx_area > 1.0f) {
                saw_horiz_water = true;
            }
        }
        CHECK(saw_horiz_water);
    }
    // background05: has env_sprite lights
    {
        auto s_res = slw::scene::load_world_scene_from_vfs(vfs, "background05");
        REQUIRE(s_res.has_value());
        CHECK(s_res->sprite_count >= 5);
        // Verify WorldLights populated static_lights (all flagged k_light_flag_baked_in_lightmap)
        // and no baked unnamed static light entity is duplicated into dynamic_lights.
        CHECK(!s_res->static_lights.empty());
        for (const auto& sl : s_res->static_lights) {
            CHECK((sl.flags & slw::ecs::k_light_flag_baked_in_lightmap) != 0u);
        }
        for (const auto& dl : s_res->dynamic_lights) {
            CHECK((dl.flags & slw::ecs::k_light_flag_baked_in_lightmap) == 0u);
        }
    }
}

TEST_CASE("Planar reflection matrix preserves exact screen projection on z == planeZ") {
    constexpr float k_plane_z = -480.0f;
    glm::mat4 reflect_z(1.0f);
    reflect_z[2][2] = -1.0f;
    reflect_z[3][2] = 2.0f * k_plane_z;

    const glm::mat4 view = glm::lookAtRH(glm::vec3(100.0f, -250.0f, -320.0f), glm::vec3(400.0f, 120.0f, -430.0f),
                                         glm::vec3(0.0f, 0.0f, 1.0f));
    const glm::mat4 proj = slw::math::make_perspective_vulkan_zo(75.0f, 16.0f / 9.0f, 4.0f, 16384.0f);
    const glm::mat4 world_vp = proj * view;
    const glm::mat4 refl_vp = proj * (view * reflect_z);

    const glm::vec4 on_plane(320.0f, 64.0f, k_plane_z, 1.0f);
    const glm::vec4 wc = world_vp * on_plane;
    const glm::vec4 rc = refl_vp * on_plane;
    CHECK(rc.x == doctest::Approx(wc.x).epsilon(1e-3));
    CHECK(rc.y == doctest::Approx(wc.y).epsilon(1e-3));
    CHECK(rc.z == doctest::Approx(wc.z).epsilon(1e-3));
    CHECK(rc.w == doctest::Approx(wc.w).epsilon(1e-3));
}

TEST_CASE("Multi-height or sloped water batch is rejected from isHorizontalWater") {
    TempDirGuard tmp("multi_z_water");
    write_text_file(tmp.path / "materials" / "test" / "pool.vmt", R"(
        "Water"
        {
            "$abovewater" "1"
            "$normalmap" "dev/water_normal"
        }
    )");
    slw::vfs::FileSystem vfs;
    vfs.add_game_loose_dir(tmp.path);

    slw::formats::BspFile bsp{};
    bsp.version = 20;
    bsp.using_hdr = true;
    bsp.planes.push_back(slw::formats::BspPlane{ glm::vec3(0.0f, 0.0f, 1.0f), 0.0f, 2 });
    bsp.planes.push_back(slw::formats::BspPlane{ glm::normalize(glm::vec3(-8.0f, 0.0f, 64.0f)), 0.0f, 5 });
    bsp.vertices = {
        glm::vec3(0, 0, 0), glm::vec3(0, 64, 0), glm::vec3(64, 64, 0), glm::vec3(64, 0, 0),
        glm::vec3(0, 0, 0), glm::vec3(0, 64, 0), glm::vec3(64, 64, 8), glm::vec3(64, 0, 8),
    };
    bsp.edges = { { 0, 1 }, { 1, 2 }, { 2, 3 }, { 3, 0 }, { 4, 5 }, { 5, 6 }, { 6, 7 }, { 7, 4 } };
    bsp.surf_edges = { 0, 1, 2, 3, 4, 5, 6, 7 };
    bsp.tex_data_strings = { "test/pool" };
    bsp.tex_data.push_back(slw::formats::BspTexData{ glm::vec3(1.0f), 0, 64, 64, 64, 64 });
    slw::formats::BspTexInfo ti{};
    ti.texture_vecs[0] = glm::vec4(1, 0, 0, 0);
    ti.texture_vecs[1] = glm::vec4(0, 1, 0, 0);
    ti.tex_data = 0;
    bsp.tex_info.push_back(ti);

    slw::formats::BspFace f_flat{};
    f_flat.plane_num = 0;
    f_flat.first_edge = 0;
    f_flat.num_edges = 4;
    f_flat.tex_info = 0;
    slw::formats::BspFace f_sloped{};
    f_sloped.plane_num = 1;
    f_sloped.first_edge = 4;
    f_sloped.num_edges = 4;
    f_sloped.tex_info = 0;
    bsp.faces = { f_flat, f_sloped };
    slw::formats::BspModel world{};
    world.first_face = 0;
    world.num_faces = 2;
    bsp.models.push_back(world);

    slw::scene::SceneBuildOptions opt{};
    opt.decode_textures = false;
    auto s_res = slw::scene::build_world_scene(bsp, vfs, "multi_z_water", opt);
    REQUIRE(s_res.has_value());
    REQUIRE(s_res->batches.size() == 2);
    size_t horiz_count = 0;
    size_t rejected_count = 0;
    for (const auto& b : s_res->batches) {
        CHECK(b.is_water);
        if (b.is_horizontal_water)
            ++horiz_count;
        else
            ++rejected_count;
    }
    CHECK(horiz_count == 1);
    CHECK(rejected_count == 1);
}

TEST_CASE("Double-precision wrapped UV offset stays in [0, 1) for negative scroll and large time") {
    auto wrap = [](double scroll, double time_sec) {
        if (scroll == 0.0) return 0.0;
        double v = std::fmod(scroll * time_sec, 1.0);
        if (v < 0.0) v += 1.0;
        return v;
    };
    const double u_pos = wrap(0.0125, 1000000.25);
    const double u_neg = wrap(-0.025, 1000000.5);
    CHECK(u_pos >= 0.0);
    CHECK(u_pos < 1.0);
    CHECK(u_neg >= 0.0);
    CHECK(u_neg < 1.0);
    CHECK(wrap(0.0, 99999.0) == 0.0);
}

TEST_CASE("Clustered forward log-Z slicing and sphere-AABB culling edge cases") {
    constexpr uint32_t k_z = 24u;
    const float z_near = 4.0f;
    const float z_far = 16384.0f;
    const float log_ratio = std::log(z_far / z_near);
    const float scale = static_cast<float>(k_z) / log_ratio;
    const float bias = -static_cast<float>(k_z) * std::log(z_near) / log_ratio;

    auto z_to_slice = [&](float view_depth) -> uint32_t {
        const float f = std::log(std::max(view_depth, z_near)) * scale + bias;
        return std::min(static_cast<uint32_t>(std::max(f, 0.0f)), k_z - 1u);
    };

    // Endpoints and monotonicity
    CHECK(z_to_slice(z_near) == 0u);
    CHECK(z_to_slice(z_near * 0.5f) == 0u);
    CHECK(z_to_slice(z_far) == k_z - 1u);
    CHECK(z_to_slice(z_far * 2.0f) == k_z - 1u);
    uint32_t prev = 0u;
    for (uint32_t k = 0; k < k_z; ++k) {
        const float mid = z_near * std::pow(z_far / z_near, (static_cast<float>(k) + 0.5f) / static_cast<float>(k_z));
        const uint32_t s = z_to_slice(mid);
        CHECK(s == k);
        CHECK(s >= prev);
        prev = s;
    }

    auto sphere_aabb = [](const glm::vec3& c, float r, const glm::vec3& b_min, const glm::vec3& b_max) {
        const glm::vec3 closest = glm::clamp(c, b_min, b_max);
        const glm::vec3 d = closest - c;
        return glm::dot(d, d) <= r * r;
    };
    const glm::vec3 b_min(-10.0f, -10.0f, -100.0f);
    const glm::vec3 b_max(10.0f, 10.0f, -10.0f);
    CHECK(sphere_aabb(glm::vec3(0.0f, 0.0f, -50.0f), 1.0f, b_min, b_max));     // inside
    CHECK(sphere_aabb(glm::vec3(15.0f, 0.0f, -50.0f), 5.0f, b_min, b_max));    // exact tangent
    CHECK(!sphere_aabb(glm::vec3(15.1f, 0.0f, -50.0f), 5.0f, b_min, b_max));   // just outside
    CHECK(!sphere_aabb(glm::vec3(0.0f, 0.0f, 50.0f), 20.0f, b_min, b_max));    // behind camera
    CHECK(sphere_aabb(glm::vec3(0.0f, 0.0f, -50.0f), 0.0f, b_min, b_max));     // zero radius inside
}

TEST_CASE("Scene IR disk cache round-trip, invalidation, and corruption rejection (M8)") {
    slw::scene::WorldScene orig{};
    orig.map_name = "test_cache_map";
    orig.collision.points = { { 1, 2, 3 }, { 2, 3, 4 }, { 0, 0, 0 }, { 0, 1, 0 } };
    orig.collision.hulls.push_back({ 0, 4 });
    orig.collision.bodies.push_back({ { 0, 1, 7.0f } });
    orig.using_hdr = true;
    orig.has_water = true;
    orig.vertices.push_back(slw::scene::WorldVertex{ glm::vec3(1.0f, 2.0f, 3.0f), glm::vec3(0.0f, 0.0f, 1.0f),
                                                     glm::vec2(0.25f, 0.75f), glm::vec2(0.5f, 0.5f),
                                                     glm::vec4(0.6f, 0.4f, 0.0f, 0.0f),
                                                     glm::vec4(1.0f, 0.0f, 0.0f, 1.0f), 0.01f });
    orig.indices = { 0u, 0u, 0u };
    orig.lightmap_atlas.width = 2;
    orig.lightmap_atlas.height = 2;
    orig.lightmap_atlas.rgba16f_data.assign(2 * 2 * 4, 0x3C00u);
    orig.skybox_2d.sky_name = "sky_day01_01";
    orig.skybox_2d.is_hdr = true;
    orig.cubemap_origins.push_back(glm::vec3(10.0f, 20.0f, 30.0f));
    slw::scene::SceneMaterial ssbump_mat{};
    ssbump_mat.vmt_path = "materials/nature/blendrockslime02a.vmt";
    ssbump_mat.ss_bump = true;
    orig.materials.push_back(ssbump_mat);
    orig.world_face_count = 42;

    const auto tmp_dir = std::filesystem::temp_directory_path() / "slw_scene_cache_test";
    const auto cache_path = slw::scene::scene_cache_path_for_map(tmp_dir, "test_cache_map");
    constexpr uint64_t k_fp = 0x123456789ABCDEF0ull;
    const slw::scene::SceneBuildOptions opts{};

    REQUIRE(slw::scene::save_scene_cache(cache_path, orig, k_fp, opts).has_value());

    // Valid load
    auto loaded = slw::scene::load_scene_cache(cache_path, k_fp, opts);
    REQUIRE(loaded.has_value());
    CHECK(loaded->map_name == orig.map_name);
    CHECK(loaded->collision.points == orig.collision.points);
    REQUIRE(loaded->collision.hulls.size() == 1);
    REQUIRE(loaded->collision.bodies.size() == 1);
    CHECK(loaded->collision.bodies.front().solid.mass == 7.0f);
    CHECK(loaded->using_hdr == orig.using_hdr);
    CHECK(loaded->has_water == orig.has_water);
    REQUIRE(loaded->vertices.size() == 1);
    CHECK(loaded->vertices[0].position.z == doctest::Approx(3.0f));
    CHECK(loaded->lightmap_atlas.rgba16f_data.size() == 16);
    CHECK(loaded->skybox_2d.sky_name == "sky_day01_01");
    REQUIRE(loaded->materials.size() == 1);
    CHECK(loaded->materials[0].ss_bump == true);
    CHECK(loaded->world_face_count == 42);

    // Fingerprint mismatch rejected
    CHECK(!slw::scene::load_scene_cache(cache_path, k_fp ^ 1ull, opts).has_value());

    // Options mismatch rejected
    slw::scene::SceneBuildOptions other_opts = opts;
    other_opts.hide_window_imposter = !opts.hide_window_imposter;
    CHECK(!slw::scene::load_scene_cache(cache_path, k_fp, other_opts).has_value());

    // Corruption (flip 1 bit in payload) rejected by checksum
    {
        std::fstream fs(cache_path, std::ios::in | std::ios::out | std::ios::binary);
        REQUIRE(fs.is_open());
        fs.seekg(48, std::ios::beg);
        char b = 0;
        fs.read(&b, 1);
        b ^= 0x55;
        fs.seekp(48, std::ios::beg);
        fs.write(&b, 1);
    }
    CHECK(!slw::scene::load_scene_cache(cache_path, k_fp, opts).has_value());

    // Multi-chunk LZ4 compression + incompressible chunk bypass round-trip (> 1 MiB)
    {
        slw::scene::WorldScene big{};
        big.map_name = "test_lz4_multichunk";
        // Compressible 1 MiB lightmap (512x256 RGBA16F)
        big.lightmap_atlas.width = 512;
        big.lightmap_atlas.height = 256;
        big.lightmap_atlas.rgba16f_data.assign(512u * 256u * 4u, 0x3C00u);

        // Incompressible ~384 KiB pseudo-random texture payload (forces stored_len == raw_len raw bypass)
        slw::scene::SceneTexture rand_tex{};
        rand_tex.vtf_path = "materials/test/random.vtf";
        rand_tex.decoded = true;
        rand_tex.texture.pixel_data.resize(384u * 1024u);
        uint64_t rng = 0x9E3779B97F4A7C15ull;
        for (size_t i = 0; i < rand_tex.texture.pixel_data.size(); ++i) {
            rng ^= rng >> 12u;
            rng ^= rng << 25u;
            rng ^= rng >> 27u;
            rand_tex.texture.pixel_data[i] = static_cast<std::byte>((rng * 0x2545F4914F6CDD1Dull) >> 56u);
        }
        big.textures.push_back(std::move(rand_tex));

        const auto big_path = slw::scene::scene_cache_path_for_map(tmp_dir, "test_lz4_multichunk");
        REQUIRE(slw::scene::save_scene_cache(big_path, big, k_fp, opts).has_value());
        std::error_code sz_ec;
        const auto disk_bytes = std::filesystem::file_size(big_path, sz_ec);
        REQUIRE(!sz_ec);
        // 1 MiB lightmap + 384 KiB random (~1.4 MiB raw) must compress well under 600 KiB on disk
        CHECK(disk_bytes < 600u * 1024u);

        auto big_loaded = slw::scene::load_scene_cache(big_path, k_fp, opts);
        REQUIRE(big_loaded.has_value());
        CHECK(big_loaded->lightmap_atlas.rgba16f_data == big.lightmap_atlas.rgba16f_data);
        REQUIRE(big_loaded->textures.size() == 1u);
        CHECK(big_loaded->textures[0].texture.pixel_data == big.textures[0].texture.pixel_data);

        // Read valid v6 file bytes to test header/chunk/LZ4 tampering cases.
        std::vector<std::byte> valid_bytes(static_cast<size_t>(disk_bytes));
        {
            std::ifstream ifs(big_path, std::ios::binary);
            REQUIRE(ifs.is_open());
            ifs.read(reinterpret_cast<char*>(valid_bytes.data()), static_cast<std::streamsize>(valid_bytes.size()));
            REQUIRE(ifs.gcount() == static_cast<std::streamsize>(valid_bytes.size()));
        }
        auto write_tampered = [&](const std::filesystem::path& p, const std::vector<std::byte>& data) {
            std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
            REQUIRE(ofs.is_open());
            ofs.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
            REQUIRE(ofs.good());
        };
        auto recompute_payload_checksum = [](std::vector<std::byte>& data) {
            const uint64_t chk = slw::util::fnv1a_64(std::span<const std::byte>(data.data() + 48u, data.size() - 48u));
            std::memcpy(data.data() + 40u, &chk, sizeof(chk));
        };
        const auto bad_path = slw::scene::scene_cache_path_for_map(tmp_dir, "test_lz4_tampered");

        // 1. Unsupported flags rejected
        {
            auto data = valid_bytes;
            const uint32_t bad_flags = 0u;
            std::memcpy(data.data() + 20u, &bad_flags, sizeof(bad_flags));
            write_tampered(bad_path, data);
            CHECK(!slw::scene::load_scene_cache(bad_path, k_fp, opts).has_value());
        }
        // 2. Uncompressed size exceeding safety cap (600 MiB) rejected
        {
            auto data = valid_bytes;
            const uint64_t huge_uncomp = 600ull * 1024ull * 1024ull;
            std::memcpy(data.data() + 32u, &huge_uncomp, sizeof(huge_uncomp));
            write_tampered(bad_path, data);
            CHECK(!slw::scene::load_scene_cache(bad_path, k_fp, opts).has_value());
        }
        // 3. Truncated file rejected
        {
            auto data = valid_bytes;
            data.pop_back();
            write_tampered(bad_path, data);
            CHECK(!slw::scene::load_scene_cache(bad_path, k_fp, opts).has_value());
        }
        // Walk chunk headers in valid_bytes to confirm both raw-bypass and LZ4-compressed chunks exist.
        bool saw_raw_chunk = false;
        size_t first_comp_chunk_off = 0u;
        uint32_t first_comp_stored_len = 0u;
        {
            size_t pos = 48u;
            while (pos + 8u <= valid_bytes.size()) {
                uint32_t raw_len = 0u;
                uint32_t stored_len = 0u;
                std::memcpy(&raw_len, valid_bytes.data() + pos, sizeof(raw_len));
                std::memcpy(&stored_len, valid_bytes.data() + pos + 4u, sizeof(stored_len));
                REQUIRE(raw_len > 0u);
                REQUIRE(stored_len > 0u);
                REQUIRE(stored_len <= raw_len);
                if (stored_len == raw_len) {
                    saw_raw_chunk = true;
                } else if (first_comp_chunk_off == 0u) {
                    first_comp_chunk_off = pos;
                    first_comp_stored_len = stored_len;
                }
                pos += 8u + stored_len;
            }
            CHECK(pos == valid_bytes.size());
        }
        CHECK(saw_raw_chunk);
        REQUIRE(first_comp_chunk_off >= 48u);

        // 4. Corrupted LZ4 compressed chunk WITH valid recomputed checksum rejected by LZ4_decompress_safe
        {
            auto data = valid_bytes;
            // Corrupt compressed LZ4 tokens/offsets inside the compressed chunk
            for (size_t i = 0; i < std::min<size_t>(first_comp_stored_len, 32u); ++i) {
                data[first_comp_chunk_off + 8u + i] ^= std::byte{ 0xFFu };
            }
            recompute_payload_checksum(data);
            write_tampered(bad_path, data);
            CHECK(!slw::scene::load_scene_cache(bad_path, k_fp, opts).has_value());
        }
        // 5. Malformed Lz4ChunkHeader (stored_len > raw_len) WITH valid recomputed checksum rejected
        {
            auto data = valid_bytes;
            uint32_t raw_len = 0u;
            std::memcpy(&raw_len, data.data() + 48u, sizeof(raw_len));
            const uint32_t bad_stored = raw_len + 1u;
            std::memcpy(data.data() + 52u, &bad_stored, sizeof(bad_stored));
            recompute_payload_checksum(data);
            write_tampered(bad_path, data);
            CHECK(!slw::scene::load_scene_cache(bad_path, k_fp, opts).has_value());
        }
    }

    auto cleared = slw::scene::clear_disk_cache(tmp_dir);
    REQUIRE(cleared.has_value());
    CHECK(*cleared >= 1u);
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
}

TEST_CASE("Real HL2 cached map load SLO (< 1.5 s) and all 7 background maps (M8)") {
    auto hl2_dir = slw::vfs::find_hl2_game_dir();
    if (!hl2_dir) return;

    slw::vfs::FileSystem vfs;
    REQUIRE(vfs.mount_game_directory(*hl2_dir).has_value());

    const auto tmp_cache = std::filesystem::temp_directory_path() / "slw_hl2_cache_test";
    (void)slw::scene::clear_disk_cache(tmp_cache);

    // Cold load -> saves cache
    slw::scene::SceneCacheStats cold_stats{};
    slw::geometry::TriangleBvh cold_bvh;
    slw::scene::SceneBuildOptions opts{};
    opts.solid_world_bvh = &cold_bvh;
    auto cold_scene = slw::scene::load_world_scene_cached(vfs, "background01", tmp_cache, opts, &cold_stats);
    REQUIRE(cold_scene.has_value());
    REQUIRE_FALSE(cold_bvh.empty());
    REQUIRE_FALSE(cold_scene->cubemap_probes.empty());
    CHECK(!cold_stats.cache_hit);
    CHECK(cold_stats.cache_bytes > 0);
    vfs.unmount_pakfile();

    // Warm load -> hits cache and must be < 1.5 s (v0.2 DoD SLO)
    const auto t0 = std::chrono::steady_clock::now();
    slw::scene::SceneCacheStats warm_stats{};
    slw::geometry::TriangleBvh warm_bvh;
    opts.solid_world_bvh = &warm_bvh;
    auto warm_scene = slw::scene::load_world_scene_cached(vfs, "background01", tmp_cache, opts, &warm_stats);
    const double warm_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    REQUIRE(warm_scene.has_value());
    CHECK(warm_stats.cache_hit);
    CHECK(warm_bvh.triangle_count() == cold_bvh.triangle_count());
    CHECK(warm_bvh.node_count() == cold_bvh.node_count());
    for (const auto& probe : cold_scene->cubemap_probes) {
        const auto from_bsp = cold_bvh.trace_segment(probe.origin, probe.box_min);
        const auto from_cache = warm_bvh.trace_segment(probe.origin, probe.box_min);
        REQUIRE(from_bsp.has_value() == from_cache.has_value());
        if (from_bsp) CHECK(from_bsp->t == from_cache->t);
    }
    CHECK(warm_scene->vertices.size() == cold_scene->vertices.size());
    CHECK(warm_scene->prop_batches.size() == cold_scene->prop_batches.size());
    CHECK(warm_scene->materials.size() == cold_scene->materials.size());
    CHECK(std::ranges::count(warm_scene->materials, true, &slw::scene::SceneMaterial::monitor_slate) == 2);
    CHECK(warm_ms < 1500.0);

    (void)slw::scene::clear_disk_cache(tmp_cache);
    std::error_code ec;
    std::filesystem::remove_all(tmp_cache, ec);
}

TEST_CASE("Real HL2 ThreadPool scene build matches single-threaded output") {
    auto hl2_dir = slw::vfs::find_hl2_game_dir();
    if (!hl2_dir) return;

    slw::vfs::FileSystem vfs;
    REQUIRE(vfs.mount_game_directory(*hl2_dir).has_value());
    slw::ThreadPool pool(4);

    for (std::string_view map : { std::string_view("background01"), std::string_view("background06") }) {
        slw::scene::SceneBuildOptions serial_opts{};
        auto serial_res = slw::scene::load_world_scene_from_vfs(vfs, map, serial_opts);
        REQUIRE(serial_res.has_value());
        vfs.unmount_pakfile();

        slw::scene::SceneBuildOptions parallel_opts{};
        parallel_opts.thread_pool = &pool;
        auto parallel_res = slw::scene::load_world_scene_from_vfs(vfs, map, parallel_opts);
        REQUIRE(parallel_res.has_value());
        vfs.unmount_pakfile();

        CHECK(parallel_res->vertices.size() == serial_res->vertices.size());
        CHECK(parallel_res->indices.size() == serial_res->indices.size());
        CHECK(parallel_res->batches.size() == serial_res->batches.size());
        CHECK(parallel_res->materials.size() == serial_res->materials.size());
        CHECK(parallel_res->textures.size() == serial_res->textures.size());
        CHECK(parallel_res->cubemap_count == serial_res->cubemap_count);
        CHECK(parallel_res->static_prop_count == serial_res->static_prop_count);
        CHECK(parallel_res->static_prop_vhv_count == serial_res->static_prop_vhv_count);
        CHECK(parallel_res->prop_batches.size() == serial_res->prop_batches.size());
        CHECK(parallel_res->prop_vertices.size() == serial_res->prop_vertices.size());
        CHECK(parallel_res->skinned_vertices.size() == serial_res->skinned_vertices.size());
        CHECK(parallel_res->dynamic_entities.size() == serial_res->dynamic_entities.size());
        CHECK(parallel_res->skeletons.size() == serial_res->skeletons.size());
        CHECK(parallel_res->sprites.size() == serial_res->sprites.size());

        // Verify sprite base dimensions and texture decoded flags match identically.
        for (size_t i = 0; i < serial_res->sprites.size(); ++i) {
            CHECK(parallel_res->sprites[i].base_width == serial_res->sprites[i].base_width);
            CHECK(parallel_res->sprites[i].base_height == serial_res->sprites[i].base_height);
        }
        size_t serial_decoded = 0;
        size_t parallel_decoded = 0;
        for (const auto& t : serial_res->textures) {
            if (t.decoded) ++serial_decoded;
        }
        for (const auto& t : parallel_res->textures) {
            if (t.decoded) ++parallel_decoded;
        }
        CHECK(parallel_decoded == serial_decoded);
    }
}

TEST_CASE("Curved overhang displacement preserves consistent winding without per-triangle inversion") {
    TempDirGuard tmp("disp_overhang");
    write_text_file(tmp.path / "materials" / "nature" / "cave.vmt", R"(
        "WorldVertexTransition"
        {
            "$basetexture" "nature/rockwall_cave02a"
            "$basetexture2" "nature/rockwall_cave03a"
            "$ssbump" "1"
        }
    )");

    slw::vfs::FileSystem vfs;
    vfs.add_game_loose_dir(tmp.path);

    slw::formats::BspFile bsp{};
    bsp.version = 20;
    bsp.using_hdr = true;
    bsp.planes.push_back(slw::formats::BspPlane{ glm::vec3(0.0f, 0.0f, 1.0f), 0.0f, 2 });
    bsp.vertices = {
        glm::vec3(0.0f, 0.0f, 0.0f),
        glm::vec3(0.0f, 128.0f, 0.0f),
        glm::vec3(128.0f, 128.0f, 0.0f),
        glm::vec3(128.0f, 0.0f, 0.0f),
    };
    bsp.edges = { { 0, 1 }, { 1, 2 }, { 2, 3 }, { 3, 0 } };
    bsp.surf_edges = { 0, 1, 2, 3 };
    bsp.tex_data_strings = { "nature/cave" };
    bsp.tex_data.push_back(slw::formats::BspTexData{ glm::vec3(1.0f), 0, 128, 128, 128, 128 });
    slw::formats::BspTexInfo ti{};
    ti.texture_vecs[0] = glm::vec4(1.0f, 0.0f, 0.0f, 0.0f);
    ti.texture_vecs[1] = glm::vec4(0.0f, 1.0f, 0.0f, 0.0f);
    ti.tex_data = 0;
    bsp.tex_info.push_back(ti);

    slw::formats::BspFace face{};
    face.plane_num = 0;
    face.first_edge = 0;
    face.num_edges = 4;
    face.tex_info = 0;
    face.disp_info = 0;
    bsp.faces.push_back(face);
    bsp.models.push_back(slw::formats::BspModel{ glm::vec3(0.0f), glm::vec3(128.0f), glm::vec3(0.0f), 0, 0, 1 });

    // Power=2 (5x5) displacement folded past 90 degrees into a cave overhang:
    // Row x=4 curls back underneath x=3 so the triangles between x=3 and x=4 face -Z (overhanging).
    slw::formats::BspDispInfo disp{};
    disp.start_position = glm::vec3(0.0f, 0.0f, 0.0f);
    disp.disp_vert_start = 0;
    disp.power = 2;
    bsp.disp_infos.push_back(disp);
    bsp.disp_verts.resize(25);
    for (uint32_t y = 0; y < 5; ++y) {
        for (uint32_t x = 0; x < 5; ++x) {
            auto& dv = bsp.disp_verts[y * 5 + x];
            if (x == 4) {
                // Curl backwards in -X and down in -Z so the overhang faces -Z
                dv.vec = glm::normalize(glm::vec3(-1.0f, 0.0f, -0.5f));
                dv.dist = 96.0f;
            } else {
                dv.vec = glm::vec3(0.0f, 0.0f, 1.0f);
                dv.dist = 0.0f;
            }
        }
    }

    slw::scene::SceneBuildOptions opt{};
    opt.decode_textures = false;
    auto scene_res = slw::scene::build_world_scene(bsp, vfs, "overhang_disp", opt);
    REQUIRE(scene_res.has_value());
    REQUIRE(scene_res->materials.size() == 1);
    CHECK(scene_res->materials[0].ss_bump == true);

    // Every overhang triangle (between column x=3 and curled column x=4) must keep negative Z
    // outward normal instead of being inverted back toward +Z by the flat base plane normal.
    size_t overhang_tris = 0;
    for (size_t t = 0; t < scene_res->indices.size(); t += 3) {
        const uint32_t i0 = scene_res->indices[t + 0];
        const uint32_t i1 = scene_res->indices[t + 1];
        const uint32_t i2 = scene_res->indices[t + 2];
        const bool touches_col4 = (i0 % 5 == 4) || (i1 % 5 == 4) || (i2 % 5 == 4);
        if (!touches_col4) continue;
        const glm::vec3& p0 = scene_res->vertices[i0].position;
        const glm::vec3& p1 = scene_res->vertices[i1].position;
        const glm::vec3& p2 = scene_res->vertices[i2].position;
        CHECK(glm::cross(p1 - p0, p2 - p0).z < 0.0f);
        ++overhang_tris;
    }
    CHECK(overhang_tris == 8);
}

TEST_CASE("func_smokevolume is excluded from renderable brush entities") {
    constexpr std::string_view k_ents = R"(
{
"classname" "worldspawn"
}
{
"classname" "func_smokevolume"
"model" "*2"
"origin" "0 0 0"
}
{
"classname" "func_brush"
"model" "*3"
"origin" "0 0 0"
}
)";
    auto ents = slw::formats::parse_entity_lump(k_ents);
    REQUIRE(ents.has_value());
    const auto brushes = slw::formats::collect_renderable_brush_entities(*ents);
    REQUIRE(brushes.size() == 1);
    CHECK(brushes[0].class_name == "func_brush");
    CHECK(brushes[0].model_index == 3u);
}

TEST_CASE("Optional real EP2 ep2_background02 scene build: VHV, ssbump, toolsfog skip, and antlion grubs") {
    auto hl2_dir = slw::vfs::find_hl2_game_dir();
    if (!hl2_dir) return;
    const auto ep2_dir = hl2_dir->parent_path() / "ep2";
    if (!std::filesystem::exists(ep2_dir / "maps" / "ep2_background02.bsp")) return;

    slw::vfs::FileSystem vfs;
    REQUIRE(vfs.mount_game_directory(ep2_dir).has_value());

    slw::scene::SceneBuildOptions opts{};
    opts.decode_textures = false;
    auto scene_res = slw::scene::load_world_scene_from_vfs(vfs, "ep2_background02", opts);
    REQUIRE(scene_res.has_value());

    // All 26 static props loaded their VHV lighting
    CHECK(scene_res->static_prop_count == 26u);
    CHECK(scene_res->static_prop_vhv_count == 26u);

    // No tools/toolsfog translucent world batches should be emitted
    for (const auto& batch : scene_res->batches) {
        CHECK(batch.pass_kind != slw::scene::RenderPassKind::Translucent);
        if (batch.material_index < scene_res->materials.size()) {
            CHECK(scene_res->materials[batch.material_index].vmt_path.find("toolsfog") == std::string::npos);
        }
    }

    // At least one cave displacement material has $ssbump = true, $seamless_scale > 0, and $blendmodulatetexture
    bool found_ssbump = false;
    bool found_seamless = false;
    bool found_blend_mod = false;
    bool found_prop_envmap = false;
    for (const auto& m : scene_res->materials) {
        if (m.ss_bump) found_ssbump = true;
        if (m.seamless_scale > 0.0f) found_seamless = true;
        if (m.blend_modulate_idx != slw::scene::k_invalid_index) found_blend_mod = true;
    }
    for (const auto& pb : scene_res->prop_batches) {
        if (pb.env_map_cubemap_idx != slw::scene::k_invalid_index) found_prop_envmap = true;
    }
    CHECK(found_ssbump);
    CHECK(found_seamless);
    CHECK(found_blend_mod);
    CHECK(found_prop_envmap);

    // Foreground npc_antlion_grub entities are spawned, and procedural mist/glow sprites are emitted
    CHECK(scene_res->npc_count >= 3u);
    CHECK(scene_res->sprites.size() >= 10u);
}

TEST_CASE("SLWC v8 scene cache preserves extended material, prop cubemap, and sprite drift fields") {
    TempDirGuard tmp("slwc_v8_ext");

    slw::scene::WorldScene src{};
    src.map_name = "slwc_v8_test";
    slw::scene::SceneMaterial sm{};
    sm.vmt_path = "materials/test/grub.vmt";
    sm.shader = slw::formats::ShaderKind::VertexLitGeneric;
    sm.blend_modulate_idx = 2u;
    sm.phong_exponent_idx = 3u;
    sm.ss_bump = true;
    sm.seamless_scale = 0.005f;
    sm.self_illum = true;
    sm.self_illum_fresnel = true;
    sm.self_illum_tint = glm::vec3(1.0f, 0.9f, 0.7f);
    sm.self_illum_fresnel_minmax_exp = glm::vec3(0.1f, 0.8f, 5.0f);
    sm.phong = true;
    sm.phong_albedo_tint = true;
    sm.phong_exponent = 15.0f;
    sm.phong_boost = 3.0f;
    sm.phong_fresnel_ranges = glm::vec3(0.1f, 0.5f, 1.0f);
    sm.phong_tint = glm::vec3(0.8f, 0.9f, 1.0f);
    sm.rim_light = true;
    sm.rim_light_exponent = 8.0f;
    sm.rim_light_boost = 6.0f;
    sm.env_map_contrast = 0.25f;
    sm.env_map_saturation = 0.75f;
    src.materials.push_back(sm);

    slw::scene::PropBatch pb{};
    pb.env_map_cubemap_idx = 4u;
    src.prop_batches.push_back(pb);

    slw::scene::SpriteInstanceMeta sp{};
    sp.drift_dir = glm::vec3(0.0f, 0.0f, 1.0f);
    sp.drift_speed = 0.2f;
    sp.drift_amplitude = 15.0f;
    sp.drift_phase = 1.25f;
    sp.rotation_speed = -3.0f;
    src.sprites.push_back(sp);

    const auto cache_path = tmp.path / "test.slwcache";
    REQUIRE(slw::scene::save_scene_cache(cache_path, src, 0xCAFEBABE12345678ull).has_value());
    auto loaded = slw::scene::load_scene_cache(cache_path, 0xCAFEBABE12345678ull);
    REQUIRE(loaded.has_value());
    REQUIRE(loaded->materials.size() == 1u);
    const auto& dm = loaded->materials[0];
    CHECK(dm.blend_modulate_idx == 2u);
    CHECK(dm.phong_exponent_idx == 3u);
    CHECK(dm.seamless_scale == doctest::Approx(0.005f));
    CHECK(dm.self_illum_fresnel == true);
    CHECK(dm.self_illum_tint.b == doctest::Approx(0.7f));
    CHECK(dm.self_illum_fresnel_minmax_exp.z == doctest::Approx(5.0f));
    CHECK(dm.phong == true);
    CHECK(dm.phong_albedo_tint == true);
    CHECK(dm.phong_exponent == doctest::Approx(15.0f));
    CHECK(dm.phong_boost == doctest::Approx(3.0f));
    CHECK(dm.rim_light == true);
    CHECK(dm.rim_light_exponent == doctest::Approx(8.0f));
    CHECK(dm.rim_light_boost == doctest::Approx(6.0f));
    CHECK(dm.env_map_contrast == doctest::Approx(0.25f));
    CHECK(dm.env_map_saturation == doctest::Approx(0.75f));
    REQUIRE(loaded->prop_batches.size() == 1u);
    CHECK(loaded->prop_batches[0].env_map_cubemap_idx == 4u);
    REQUIRE(loaded->sprites.size() == 1u);
    CHECK(loaded->sprites[0].drift_amplitude == doctest::Approx(15.0f));
    CHECK(loaded->sprites[0].rotation_speed == doctest::Approx(-3.0f));
}

TEST_CASE("SLWC v9 scene cache preserves detail, fresnel, halflambert, probes, color_correction, and projected_textures") {
    TempDirGuard tmp("slwc_v9_ext");

    slw::scene::WorldScene src{};
    src.map_name = "slwc_v9_test";
    src.has_refract = true;

    slw::scene::SceneMaterial sm{};
    sm.vmt_path = "materials/test/refract.vmt";
    sm.shader = slw::formats::ShaderKind::Refract;
    sm.detail_texture_idx = 7u;
    sm.detail_scale = 5.5f;
    sm.detail_blend_factor = 0.6f;
    sm.detail_blend_mode = 3;
    sm.half_lambert = true;
    sm.env_map_fresnel = true;
    sm.env_map_fresnel_minmax_exp = glm::vec3(0.2f, 0.9f, 4.5f);
    src.materials.push_back(sm);

    slw::scene::CubemapProbe probe{};
    probe.origin = glm::vec3(1.0f, 2.0f, 3.0f);
    probe.box_min = glm::vec3(-100.0f);
    probe.box_max = glm::vec3(100.0f);
    probe.texture_idx = 9u;
    src.cubemap_probes.push_back(probe);

    slw::formats::ColorCorrectionInfo cc{};
    cc.target_name = "cc1";
    cc.filename = "materials/correction/test.raw";
    cc.max_weight = 0.7f;
    src.color_corrections.push_back(cc);
    src.color_correction_raw_lut.assign(32u * 32u * 32u * 3u, 128u);

    slw::scene::ProjectedTextureScene pt{};
    pt.info.target_name = "pt1";
    pt.info.light_fov = 55.0f;
    pt.info.starts_on = true;
    pt.cookie_texture_idx = 11u;
    src.projected_textures.push_back(pt);

    const auto cache_path = tmp.path / "test_v9.slwcache";
    REQUIRE(slw::scene::save_scene_cache(cache_path, src, 0xDEADBEEF12345678ull).has_value());
    auto loaded = slw::scene::load_scene_cache(cache_path, 0xDEADBEEF12345678ull);
    REQUIRE(loaded.has_value());
    CHECK(loaded->has_refract == true);
    REQUIRE(loaded->materials.size() == 1u);
    CHECK(loaded->materials[0].detail_texture_idx == 7u);
    CHECK(loaded->materials[0].detail_scale == doctest::Approx(5.5f));
    CHECK(loaded->materials[0].detail_blend_factor == doctest::Approx(0.6f));
    CHECK(loaded->materials[0].detail_blend_mode == 3);
    CHECK(loaded->materials[0].half_lambert == true);
    CHECK(loaded->materials[0].env_map_fresnel == true);
    CHECK(loaded->materials[0].env_map_fresnel_minmax_exp.z == doctest::Approx(4.5f));
    REQUIRE(loaded->cubemap_probes.size() == 1u);
    CHECK(loaded->cubemap_probes[0].texture_idx == 9u);
    REQUIRE(loaded->color_corrections.size() == 1u);
    CHECK(loaded->color_corrections[0].target_name == "cc1");
    CHECK(loaded->color_correction_raw_lut.size() == 32u * 32u * 32u * 3u);
    REQUIRE(loaded->projected_textures.size() == 1u);
    CHECK(loaded->projected_textures[0].cookie_texture_idx == 11u);
    CHECK(loaded->projected_textures[0].info.light_fov == doctest::Approx(55.0f));
}

TEST_CASE("func_smokevolume synthesizes bounded drifting mist billboards offline") {
    TempDirGuard tmp("smokevolume_sprites");
    write_text_file(tmp.path / "materials" / "particle" / "particle_smokegrenade.vmt", R"(
        "UnlitGeneric"
        {
            "$basetexture" "particle/particle_smokegrenade"
            "$translucent" "1"
            "$alpha" "0.27"
        }
    )");

    slw::vfs::FileSystem vfs;
    vfs.add_game_loose_dir(tmp.path);

    slw::formats::BspFile bsp{};
    bsp.version = 20;
    bsp.models.push_back(slw::formats::BspModel{ glm::vec3(0.0f), glm::vec3(1024.0f), glm::vec3(0.0f), 0, 0, 0 });
    bsp.models.push_back(
        slw::formats::BspModel{ glm::vec3(0.0f), glm::vec3(600.0f, 400.0f, 200.0f), glm::vec3(0.0f), 0, 0, 0 });

    auto ents = slw::formats::parse_entity_lump(R"(
{
"classname" "worldspawn"
}
{
"classname" "func_smokevolume"
"model" "*1"
"origin" "100 200 300"
"material" "particle/particle_smokegrenade"
"ParticleSpacingDistance" "125"
"ParticleDrawWidth" "200"
"MovementSpeed" "3"
"RotationSpeed" "4"
"density" "0.2"
"Color1" "150 160 170"
"Color2" "190 200 210"
}
)");
    REQUIRE(ents.has_value());
    bsp.entities = std::move(*ents);

    slw::scene::SceneBuildOptions opt{};
    opt.decode_textures = false;
    auto scene_res = slw::scene::build_world_scene(bsp, vfs, "smoke_test", opt);
    REQUIRE(scene_res.has_value());
    CHECK(scene_res->sprites.size() > 0u);
    CHECK(scene_res->sprites.size() <= 72u);
    for (const auto& sp : scene_res->sprites) {
        CHECK(sp.entity_id == slw::scene::k_invalid_index);
        CHECK(sp.render_mode == 2);
        CHECK(sp.origin.x >= 100.0f);
        CHECK(sp.origin.x <= 700.0f);
        CHECK(sp.origin.y >= 200.0f);
        CHECK(sp.origin.y <= 600.0f);
        CHECK(sp.origin.z >= 300.0f);
        CHECK(sp.origin.z <= 500.0f);
        CHECK(sp.drift_amplitude > 0.0f);
        CHECK(sp.base_width > 200.0f);
    }
}

TEST_CASE("move_rope emits outward CCW catenary tube geometry and sanitizes NaN keyvalues") {
    TempDirGuard tmp("rope");
    write_text_file(tmp.path / "materials" / "cable" / "cable.vmt", R"(
        "Cable"
        {
            "$basetexture" "cable/black"
            "$vertexcolor" "1"
            "$nocull" "1"
        }
    )");
    slw::vfs::FileSystem vfs;
    vfs.add_game_loose_dir(tmp.path);

    slw::formats::BspFile bsp{};
    bsp.version = 20;
    bsp.using_hdr = true;
    auto ents = slw::formats::parse_entity_lump(R"(
{
"classname" "move_rope"
"targetname" "r0"
"NextKey" "r1"
"origin" "0 0 200"
"Width" "nan"
"Slack" "nan"
"TextureScale" "nan"
"Subdiv" "2"
"RopeMaterial" "cable/cable"
}
{
"classname" "keyframe_rope"
"targetname" "r1"
"origin" "100 0 200"
"RopeMaterial" "cable/cable"
}
)");
    REQUIRE(ents.has_value());
    bsp.entities = std::move(*ents);

    slw::scene::SceneBuildOptions opt{};
    opt.decode_textures = false;
    auto scene_res = slw::scene::build_world_scene(bsp, vfs, "rope_test", opt);
    REQUIRE(scene_res.has_value());
    REQUIRE(scene_res->prop_batches.size() == 1u);
    const auto& pb = scene_res->prop_batches[0];
    REQUIRE(pb.index_count > 0u);
    CHECK(pb.entity_id == slw::scene::k_invalid_index);
    CHECK(pb.material_index < scene_res->materials.size());
    CHECK(!scene_res->materials[pb.material_index].used_fallback);

    // Every emitted vertex must be finite and every triangle must have outward CCW winding.
    for (const auto& v : scene_res->prop_vertices) {
        CHECK(std::isfinite(v.position.x));
        CHECK(std::isfinite(v.position.y));
        CHECK(std::isfinite(v.position.z));
        CHECK(std::isfinite(v.normal.x));
        CHECK(std::isfinite(v.uv.x));
    }
    uint32_t outward_count = 0u;
    for (uint32_t i = pb.first_index; i + 2u < pb.first_index + pb.index_count; i += 3u) {
        const auto& v0 = scene_res->prop_vertices[scene_res->prop_indices[i + 0u]];
        const auto& v1 = scene_res->prop_vertices[scene_res->prop_indices[i + 1u]];
        const auto& v2 = scene_res->prop_vertices[scene_res->prop_indices[i + 2u]];
        const glm::vec3 face_n = glm::cross(v1.position - v0.position, v2.position - v0.position);
        const glm::vec3 avg_n = v0.normal + v1.normal + v2.normal;
        if (glm::dot(face_n, avg_n) > 0.0f) {
            outward_count += 1u;
        }
    }
    CHECK(outward_count == pb.index_count / 3u);
}

TEST_CASE("Parented crane ropes use deformable geometry instead of a baked world-space cable") {
    TempDirGuard tmp("moving_rope");
    write_text_file(tmp.path / "materials/cable/cable.vmt", R"("Cable" { "$nocull" "1" })");
    slw::vfs::FileSystem vfs;
    vfs.add_game_loose_dir(tmp.path);
    slw::formats::BspFile bsp{};
    auto ents = slw::formats::parse_entity_lump(R"(
{ "classname" "info_target" "targetname" "load" "origin" "0 0 0" }
{ "classname" "move_rope" "origin" "0 0 200" "NextKey" "end" "Slack" "0" }
{ "classname" "keyframe_rope" "targetname" "end" "origin" "0 0 20" "parentname" "load" }
)");
    REQUIRE(ents.has_value());
    bsp.entities = std::move(*ents);
    slw::scene::SceneBuildOptions opt{};
    opt.decode_textures = false;
    auto scene = slw::scene::build_world_scene(bsp, vfs, "moving_rope", opt);
    REQUIRE(scene.has_value());
    REQUIRE(scene->prop_batches.size() == 1u);
    const auto& cable = scene->prop_batches.front();
    CHECK(cable.is_skinned);
    CHECK(cable.entity_id == 1u);
    CHECK(cable.skeleton_index < scene->skeletons.size());
    CHECK(!scene->skinned_vertices.empty());
    REQUIRE(scene->dynamic_entities.size() == 1u);
    CHECK(scene->dynamic_entities[0].is_rope);
    const auto cache_path = tmp.path / "rope.slwcache";
    REQUIRE(slw::scene::save_scene_cache(cache_path, *scene, 42u, opt).has_value());
    auto cached = slw::scene::load_scene_cache(cache_path, 42u, opt);
    REQUIRE(cached.has_value());
    REQUIRE(cached->dynamic_entities.size() == 1u);
    CHECK(cached->dynamic_entities[0].is_rope);
    CHECK(cached->prop_batches[0].is_skinned);
    CHECK(cached->skeletons[cable.skeleton_index].bones.size() == 7u);
}

TEST_CASE("FrustumCullSoa matches FrustumPlanes::intersects_aabb across sizes, boundaries, and NaN") {
    const glm::mat4 proj = slw::math::make_perspective_vulkan_zo(75.0f, 16.0f / 9.0f, 4.0f, 2000.0f);
    const glm::mat4 view =
        glm::lookAtRH(glm::vec3(0.0f, 0.0f, 0.0f), glm::vec3(1.0f, 0.0f, 0.0f), glm::vec3(0.0f, 0.0f, 1.0f));
    const slw::scene::FrustumPlanes frustum = slw::scene::FrustumPlanes::from_view_proj_vulkan_zo(proj * view);

    // Empty input
    {
        slw::scene::FrustumCullSoa soa;
        soa.finalize();
        std::vector<uint8_t> bits;
        soa.cull(frustum, bits);
        CHECK(bits.empty());
    }

    const float nan = std::numeric_limits<float>::quiet_NaN();
    const std::array<size_t, 8> test_counts = { 1u, 2u, 7u, 8u, 9u, 15u, 16u, 17u };
    for (size_t n : test_counts) {
        slw::scene::FrustumCullSoa soa;
        std::vector<std::pair<glm::vec3, glm::vec3>> boxes;
        boxes.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            glm::vec3 b_min{};
            glm::vec3 b_max{};
            switch (i % 6u) {
            case 0: // clearly inside
                b_min = glm::vec3(50.0f, -10.0f, -10.0f);
                b_max = glm::vec3(80.0f, 10.0f, 10.0f);
                break;
            case 1: // behind camera
                b_min = glm::vec3(-100.0f, -10.0f, -10.0f);
                b_max = glm::vec3(-20.0f, 10.0f, 10.0f);
                break;
            case 2: // far beyond z_far
                b_min = glm::vec3(2100.0f, -10.0f, -10.0f);
                b_max = glm::vec3(2200.0f, 10.0f, 10.0f);
                break;
            case 3: // straddling near plane
                b_min = glm::vec3(1.0f, -5.0f, -5.0f);
                b_max = glm::vec3(10.0f, 5.0f, 5.0f);
                break;
            case 4: // off to the side
                b_min = glm::vec3(20.0f, 500.0f, -10.0f);
                b_max = glm::vec3(30.0f, 600.0f, 10.0f);
                break;
            default: // NaN parity (must match intersects_aabb: visible)
                b_min = glm::vec3(nan, -10.0f, -10.0f);
                b_max = glm::vec3(nan, 10.0f, 10.0f);
                break;
            }
            boxes.emplace_back(b_min, b_max);
            soa.push(b_min, b_max);
        }
        soa.finalize();

        std::vector<uint8_t> bits;
        soa.cull(frustum, bits);
        REQUIRE(bits.size() == ((n + 7u) >> 3u));

        for (size_t i = 0; i < n; ++i) {
            const bool expected = frustum.intersects_aabb(boxes[i].first, boxes[i].second);
            const bool actual = ((bits[i >> 3u] >> (i & 7u)) & 1u) != 0u;
            CHECK(actual == expected);
        }
        // Tail padding bits must be zeroed.
        if (const size_t tail = n & 7u; tail != 0u) {
            CHECK((bits.back() & static_cast<uint8_t>(~((1u << tail) - 1u))) == 0u);
        }
    }
}

TEST_CASE("SLWC v18 round-trip preserves 4-way blend weights and Black Mesa material fields and rejects v17") {
    TempDirGuard tmp("slwc_v18");
    CHECK(slw::scene::k_scene_cache_version == 20u);

    slw::scene::WorldScene src{};
    src.map_name = "bms_test_v18";
    src.using_hdr = true;

    slw::scene::WorldVertex v{};
    v.position = glm::vec3(10.0f, 20.0f, 30.0f);
    v.blend_weights = glm::vec4(0.1f, 0.2f, 0.3f, 0.4f);
    src.vertices.push_back(v);

    slw::scene::SceneMaterial mat{};
    mat.vmt_path = "materials/bms/xen_4way.vmt";
    mat.shader = slw::formats::ShaderKind::Lightmapped4WayBlend;
    mat.base_texture_idx = 0u;
    mat.base_texture2_idx = 1u;
    mat.base_texture3_idx = 2u;
    mat.base_texture4_idx = 3u;
    mat.bump_texture_idx = 4u;
    mat.bump_texture2_idx = 5u;
    mat.bump_texture3_idx = 6u;
    mat.bump_texture4_idx = 7u;
    mat.layer_uv_scale = { glm::vec2(1.0f, 1.0f), glm::vec2(2.0f, 2.5f), glm::vec2(0.5f, 0.75f),
                           glm::vec2(4.0f, 3.0f) };
    mat.fresnel_power = 3.5f;
    mat.min_reflectivity = 0.05f;
    mat.max_reflectivity = 0.45f;
    mat.reflect_amount = 0.25f;
    mat.reflect_tint = glm::vec3(0.8f, 0.9f, 1.0f);
    mat.flow_color = glm::vec3(0.2f, 0.95f, 0.7f);
    src.materials.push_back(mat);

    const std::filesystem::path cache_path = tmp.path / "v18.slwcache";
    constexpr uint64_t k_fp = 0x123456789ABCDEF0ull;
    REQUIRE(slw::scene::save_scene_cache(cache_path, src, k_fp).has_value());

    auto loaded = slw::scene::load_scene_cache(cache_path, k_fp);
    REQUIRE(loaded.has_value());
    REQUIRE(loaded->vertices.size() == 1u);
    CHECK(loaded->vertices[0].blend_weights.x == doctest::Approx(0.1f));
    CHECK(loaded->vertices[0].blend_weights.y == doctest::Approx(0.2f));
    CHECK(loaded->vertices[0].blend_weights.z == doctest::Approx(0.3f));
    CHECK(loaded->vertices[0].blend_weights.w == doctest::Approx(0.4f));

    REQUIRE(loaded->materials.size() == 1u);
    const auto& lm = loaded->materials[0];
    CHECK(lm.base_texture3_idx == 2u);
    CHECK(lm.base_texture4_idx == 3u);
    CHECK(lm.bump_texture2_idx == 5u);
    CHECK(lm.bump_texture3_idx == 6u);
    CHECK(lm.bump_texture4_idx == 7u);
    CHECK(lm.layer_uv_scale[1].x == doctest::Approx(2.0f));
    CHECK(lm.layer_uv_scale[1].y == doctest::Approx(2.5f));
    CHECK(lm.layer_uv_scale[2].x == doctest::Approx(0.5f));
    CHECK(lm.layer_uv_scale[3].y == doctest::Approx(3.0f));
    CHECK(lm.fresnel_power == doctest::Approx(3.5f));
    CHECK(lm.min_reflectivity == doctest::Approx(0.05f));
    CHECK(lm.max_reflectivity == doctest::Approx(0.45f));
    CHECK(lm.reflect_amount == doctest::Approx(0.25f));
    CHECK(lm.reflect_tint.x == doctest::Approx(0.8f));
    CHECK(lm.reflect_tint.y == doctest::Approx(0.9f));
    CHECK(lm.reflect_tint.z == doctest::Approx(1.0f));
    CHECK(lm.flow_color.x == doctest::Approx(0.2f));
    CHECK(lm.flow_color.y == doctest::Approx(0.95f));
    CHECK(lm.flow_color.z == doctest::Approx(0.7f));

    // Patch version field in header from 18 to 17 and confirm rejection
    {
        std::fstream fs(cache_path, std::ios::in | std::ios::out | std::ios::binary);
        REQUIRE(fs.is_open());
        const uint32_t v17 = 17u;
        fs.seekp(4, std::ios::beg);
        fs.write(reinterpret_cast<const char*>(&v17), sizeof(v17));
    }
    auto rejected = slw::scene::load_scene_cache(cache_path, k_fp);
    CHECK(!rejected.has_value());
}

TEST_CASE("4-way blend weight normalization clamps missing layers and handles zero-sum") {
    // Arbitrary weights normalize to sum 1.0
    const glm::vec4 norm = slw::scene::normalize_4way_blend_weights(glm::vec4(2.0f, 3.0f, 1.0f, 4.0f), true, true);
    CHECK(norm.x == doctest::Approx(0.2f));
    CHECK(norm.y == doctest::Approx(0.3f));
    CHECK(norm.z == doctest::Approx(0.1f));
    CHECK(norm.w == doctest::Approx(0.4f));

    // Missing layer 4 clamps w to 0 before renormalizing
    const glm::vec4 no_l4 = slw::scene::normalize_4way_blend_weights(glm::vec4(1.0f, 2.0f, 1.0f, 4.0f), true, false);
    CHECK(no_l4.x == doctest::Approx(0.25f));
    CHECK(no_l4.y == doctest::Approx(0.50f));
    CHECK(no_l4.z == doctest::Approx(0.25f));
    CHECK(no_l4.w == doctest::Approx(0.0f));

    // Zero-sum (or all weights on missing layers) falls back to {1, 0, 0, 0}
    const glm::vec4 zero = slw::scene::normalize_4way_blend_weights(glm::vec4(0.0f, 0.0f, 0.0f, 0.0f), true, true);
    CHECK(zero.x == doctest::Approx(1.0f));
    CHECK(zero.y == doctest::Approx(0.0f));
    CHECK(zero.z == doctest::Approx(0.0f));
    CHECK(zero.w == doctest::Approx(0.0f));

    const glm::vec4 only_missing =
        slw::scene::normalize_4way_blend_weights(glm::vec4(0.0f, 0.0f, 0.0f, 1.0f), true, false);
    CHECK(only_missing.x == doctest::Approx(1.0f));
    CHECK(only_missing.w == doctest::Approx(0.0f));
}

TEST_CASE("Black Mesa dynamic lights newLight_Point, newLight_Spot, newLight_Dir, and env_cascade_light ingestion") {
    TempDirGuard tmp("bms_lights");
    slw::vfs::FileSystem vfs;
    vfs.add_game_loose_dir(tmp.path);

    const std::string ent_text = R"(
{
"classname" "newLight_Point"
"targetname" "pt_lamp"
"origin" "100 200 300"
"LightColor" "184 200 226 1"
"Intensity" "250"
"Range" "500"
"Weight" "1.0"
"style" "2"
"Enabled" "1"
}
{
"classname" "newLight_Spot"
"targetname" "sp_lamp"
"origin" "10 20 30"
"angles" "-45 90 0"
"LightColor" "255 128 0 1"
"Intensity" "6500"
"Range" "400"
"Weight" "1.0"
"theta" "30"
"phi" "60"
"angularFallOff" "2"
"style" "0"
"Enabled" "1"
}
{
"classname" "env_cascade_light"
"origin" "0 0 1000"
"angles" "45 180 0"
"color" "247 203 138 325"
"StartDisabled" "0"
}
{
"classname" "newLight_Dir"
"origin" "0 0 900"
"angles" "30 90 0"
"ColorRays" "255 215 179 255"
"Weight" "1.0"
"Exposure" "2.0"
}
)";
    auto ents = slw::formats::parse_entity_lump(ent_text);
    REQUIRE(ents.has_value());

    slw::formats::BspFile bsp{};
    bsp.version = 20;
    bsp.using_hdr = true;
    bsp.entities = std::move(*ents);

    slw::scene::SceneBuildOptions opt{};
    opt.decode_textures = false;
    auto scene_res = slw::scene::build_world_scene(bsp, vfs, "bms_lights_test", opt);
    REQUIRE(scene_res.has_value());

    // Both newLight_Point and newLight_Spot must appear in dynamic_lights as non-baked dynamic lights
    REQUIRE(scene_res->dynamic_lights.size() == 2u);
    const auto& pt = scene_res->dynamic_lights[0];
    CHECK(pt.kind == slw::ecs::LightKind::Point);
    CHECK(pt.origin.x == doctest::Approx(100.0f));
    CHECK(pt.origin.y == doctest::Approx(200.0f));
    CHECK(pt.origin.z == doctest::Approx(300.0f));
    CHECK(pt.radius == doctest::Approx(500.0f));
    CHECK(pt.style_index == 2);
    CHECK(pt.intensity > 0.0f);
    CHECK((pt.flags & slw::ecs::k_light_flag_dynamic) != 0u);
    CHECK((pt.flags & slw::ecs::k_light_flag_baked_in_lightmap) == 0u);
    CHECK((pt.flags & slw::ecs::k_light_flag_enabled) != 0u);

    const auto& sp = scene_res->dynamic_lights[1];
    CHECK(sp.kind == slw::ecs::LightKind::Spot);
    CHECK(sp.origin.x == doctest::Approx(10.0f));
    CHECK(sp.radius == doctest::Approx(400.0f));
    CHECK(sp.stop_dot == doctest::Approx(std::cos(glm::radians(15.0f))).epsilon(0.01));
    CHECK(sp.stop_dot2 == doctest::Approx(std::cos(glm::radians(30.0f))).epsilon(0.01));
    CHECK(sp.spot_exponent == doctest::Approx(2.0f));
    CHECK(((sp.flags >> 8u) & 255u) == 32u);
    CHECK((sp.flags & slw::ecs::k_light_flag_dynamic) != 0u);
    CHECK((sp.flags & slw::ecs::k_light_flag_baked_in_lightmap) == 0u);

    // env_cascade_light populates sun_light when no BSP Skylight is present
    REQUIRE(scene_res->sun_light.has_value());
    CHECK(scene_res->sun_light->intensity > 0.0f);
    CHECK(glm::length(scene_res->sun_light->dir_to_sun) == doctest::Approx(1.0f));
    // Positive Source pitch (45 deg) shines downward (-Z), so dir_to_sun has +Z
    CHECK(scene_res->sun_light->dir_to_sun.z > 0.5f);

    // Also verify newLight_Dir alone populates sun_light when no env_cascade_light is present,
    // including LightColor with 4th component = 1 (newLight_* convention, must not scale by 1/255).
    const std::string dir_only_text = R"(
{
"classname" "newLight_Dir"
"origin" "0 0 900"
"angles" "35 45 0"
"LightColor" "255 215 179 1"
"Weight" "1.0"
"Exposure" "1.0"
}
)";
    auto dir_ents = slw::formats::parse_entity_lump(dir_only_text);
    REQUIRE(dir_ents.has_value());
    slw::formats::BspFile dir_bsp{};
    dir_bsp.version = 20;
    dir_bsp.entities = std::move(*dir_ents);
    auto dir_scene = slw::scene::build_world_scene(dir_bsp, vfs, "bms_dir_only", opt);
    REQUIRE(dir_scene.has_value());
    REQUIRE(dir_scene->sun_light.has_value());
    CHECK(dir_scene->sun_light->intensity > 0.5f);
    CHECK(dir_scene->sun_light->dir_to_sun.z > 0.4f);
    REQUIRE(dir_scene->static_lights.size() == 1);
    CHECK(dir_scene->static_lights.front().kind == slw::ecs::LightKind::Directional);
    CHECK(dir_scene->static_lights.front().dir == dir_scene->sun_light->dir_to_sun);

    auto& sky = bsp.world_lights.emplace_back();
    sky.type = slw::formats::WorldLightType::Skylight;
    sky.normal = glm::vec3(1, 0, 0);
    sky.intensity = glm::vec3(1);
    auto paired = slw::scene::build_world_scene(bsp, vfs, "paired", opt);
    REQUIRE(paired.has_value());
    REQUIRE(paired->sun_light.has_value());
    CHECK(paired->sun_light->dir_to_sun == scene_res->sun_light->dir_to_sun);
    REQUIRE(paired->static_lights.size() == 1);
    CHECK(paired->static_lights.front().dir == paired->sun_light->dir_to_sun);
}

TEST_CASE("Black Mesa point lights accept _light and preserve zero intensity") {
    auto ents = slw::formats::parse_entity_lump(R"(
    { "classname" "newLight_Point" "_light" "255 0 0 128" }
    { "classname" "newLight_Point" "Intensity" "0" }
    { "classname" "newLight_Point" "_light" "255 255 255 1" }
    )");
    REQUIRE(ents.has_value());
    const auto lights = slw::formats::extract_map_lights(*ents);
    REQUIRE(lights.size() == 3);
    CHECK(lights[2].intensity == doctest::Approx(1.0f / 255.0f));
    CHECK(lights[0].linear_color == glm::vec3(1, 0, 0));
    CHECK(lights[0].intensity == doctest::Approx(128.0f / 255.0f));
    CHECK(lights[1].intensity == 0.0f);
}

TEST_CASE("4-way displacement re-normalizes blend_weights when deferred layer 4 texture decode fails") {
    TempDirGuard tmp("disp4way_defer");
    write_text_file(tmp.path / "materials" / "xen" / "ground4way.vmt", R"(
        "Lightmapped_4WayBlend"
        {
            "$basetexture" "xen/l1"
            "$basetexture2" "xen/l2"
            "$basetexture3" "xen/l3"
            "$basetexture4" "xen/l4_missing"
        }
    )");
    // Write minimal valid VTF headers (no real textures needed if we use decode_textures=false,
    // except missing l4_missing.vtf fails VFS read inside flush_pending_textures!)
    auto make_minimal_vtf = []() {
        std::vector<uint8_t> buf(80u + 4u, 0u);
        buf[0] = 'V';
        buf[1] = 'T';
        buf[2] = 'F';
        buf[3] = 0;
        const uint32_t ver_major = 7u, ver_minor = 2u, hdr_size = 80u;
        const uint16_t w = 1u, h = 1u, frames = 1u, depth = 1u;
        const uint32_t fmt = 0u; // RGBA8888
        const uint8_t mips = 1u;
        std::memcpy(buf.data() + 4, &ver_major, 4);
        std::memcpy(buf.data() + 8, &ver_minor, 4);
        std::memcpy(buf.data() + 12, &hdr_size, 4);
        std::memcpy(buf.data() + 16, &w, 2);
        std::memcpy(buf.data() + 18, &h, 2);
        std::memcpy(buf.data() + 24, &frames, 2);
        std::memcpy(buf.data() + 52, &fmt, 4);
        buf[56] = mips;
        std::memcpy(buf.data() + 62, &depth, 2);
        return buf;
    };
    const auto vtf_bytes = make_minimal_vtf();
    for (const char* name : { "l1.vtf", "l2.vtf", "l3.vtf" }) {
        const auto p = tmp.path / "materials" / "xen" / name;
        std::filesystem::create_directories(p.parent_path());
        std::ofstream ofs(p, std::ios::out | std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(vtf_bytes.data()), static_cast<std::streamsize>(vtf_bytes.size()));
    }

    slw::vfs::FileSystem vfs;
    vfs.add_game_loose_dir(tmp.path);

    slw::formats::BspFile bsp{};
    bsp.version = 20;
    bsp.using_hdr = true;
    bsp.planes.push_back(slw::formats::BspPlane{ glm::vec3(0.0f, 0.0f, 1.0f), 0.0f, 2 });
    bsp.vertices = {
        glm::vec3(0.0f, 0.0f, 0.0f),
        glm::vec3(0.0f, 128.0f, 0.0f),
        glm::vec3(128.0f, 128.0f, 0.0f),
        glm::vec3(128.0f, 0.0f, 0.0f),
    };
    bsp.edges = { { 0, 1 }, { 1, 2 }, { 2, 3 }, { 3, 0 } };
    bsp.surf_edges = { 0, 1, 2, 3 };
    bsp.tex_data_strings = { "xen/ground4way" };
    bsp.tex_data.push_back(slw::formats::BspTexData{ glm::vec3(1.0f), 0, 128, 128, 128, 128 });

    slw::formats::BspTexInfo ti{};
    ti.texture_vecs[0] = glm::vec4(1.0f, 0.0f, 0.0f, 0.0f);
    ti.texture_vecs[1] = glm::vec4(0.0f, 1.0f, 0.0f, 0.0f);
    ti.tex_data = 0;
    bsp.tex_info.push_back(ti);

    slw::formats::BspFace face{};
    face.plane_num = 0;
    face.first_edge = 0;
    face.num_edges = 4;
    face.tex_info = 0;
    face.disp_info = 0;
    bsp.faces.push_back(face);

    slw::formats::BspModel world{};
    world.first_face = 0;
    world.num_faces = 1;
    bsp.models.push_back(world);

    slw::formats::BspDispInfo disp{};
    disp.start_position = glm::vec3(0.0f, 0.0f, 0.0f);
    disp.disp_vert_start = 0;
    disp.power = 2; // 5x5 = 25 verts
    disp.has_multiblend = true;
    bsp.disp_infos.push_back(disp);
    bsp.disp_verts.resize(25);
    bsp.disp_multiblends.resize(25);
    for (auto& mb : bsp.disp_multiblends) {
        mb.multiblend = glm::vec4(1.0f, 2.0f, 1.0f, 4.0f);
    }

    slw::ThreadPool pool(2);
    slw::scene::SceneBuildOptions opt{};
    opt.decode_textures = false;
    opt.thread_pool = &pool;
    auto scene_res = slw::scene::build_world_scene(bsp, vfs, "disp4way_defer", opt);
    REQUIRE(scene_res.has_value());
    REQUIRE(scene_res->materials.size() == 1u);
    CHECK(scene_res->materials[0].base_texture3_idx != slw::scene::k_invalid_index);
    CHECK(scene_res->materials[0].base_texture4_idx == slw::scene::k_invalid_index);
    REQUIRE(scene_res->vertices.size() == 25u);
    CHECK(scene_res->vertices[0].blend_weights.x == doctest::Approx(0.25f));
    CHECK(scene_res->vertices[0].blend_weights.y == doctest::Approx(0.50f));
    CHECK(scene_res->vertices[0].blend_weights.z == doctest::Approx(0.25f));
    CHECK(scene_res->vertices[0].blend_weights.w == doctest::Approx(0.0f));
}

TEST_CASE("Optional real Black Mesa seated lobby guard and HECU weapon geometry") {
    auto game_dir = slw::vfs::find_game_dir("bms");
    if (!game_dir) return;
    slw::vfs::FileSystem vfs;
    REQUIRE(vfs.mount_game_directory(*game_dir).has_value());
    slw::scene::SceneBuildOptions options;
    options.decode_textures = false;
    SUBCASE("Scripted seats align at runtime") {
        slw::sim::NavCollisionBvh collision;
        options.solid_world_bvh = &collision;
        auto scene = slw::scene::load_world_scene_from_vfs(vfs, "background02", options);
        REQUIRE(scene.has_value());
        std::vector<slw::sim::EntitySkeletonBinding> bindings;
        std::vector<slw::sim::EntityBounds> bounds;
        for (const auto& entity : scene->dynamic_entities) {
            bounds.push_back({ entity.entity_id, entity.local_mins, entity.local_maxs });
            if (entity.skeleton_index < scene->skeletons.size())
                bindings.push_back({ entity.entity_id, entity.skeleton_index, entity.initial_sequence,
                                     entity.hold_animation, entity.random_animation, entity.playback_rate });
        }
        slw::sim::SimWorld world;
        world.load(scene->entities, bounds, scene->collision);
        world.set_skeleton_data(scene->skeletons, bindings);
        world.set_navigation_data(scene->nav_graph, std::move(collision));
        for (int i = 0; i < 600; ++i)
            world.step();
        const auto actor = world.find_first_handle_by_target("Sci03_Lobby");
        const auto script = world.find_first_handle_by_target("seq_Sci03_sit");
        REQUIRE((actor != entt::null));
        REQUIRE((script != entt::null));
        const auto& actual = world.registry().get<slw::ecs::WorldTransform>(actor).pos;
        const auto& expected = world.registry().get<slw::ecs::WorldTransform>(script).pos;
        CHECK(actual.x == doctest::Approx(expected.x));
        CHECK(actual.y == doctest::Approx(expected.y));
        CHECK(actual.z == doctest::Approx(expected.z));
        const auto guard = world.find_first_handle_by_target("Grd02_Lobby");
        REQUIRE((guard != entt::null));
        const auto& guard_pos = world.registry().get<slw::ecs::WorldTransform>(guard).pos;
        CHECK(guard_pos.x == doctest::Approx(384.0f));
        CHECK(guard_pos.y == doctest::Approx(679.0f));
        CHECK(guard_pos.z == doctest::Approx(512.0f));
    }
    SUBCASE("Lobby guard starts in the map-authored seated idle") {
        auto scene = slw::scene::load_world_scene_from_vfs(vfs, "background02", options);
        REQUIRE(scene.has_value());
        bool found = false;
        for (const auto& entity : scene->dynamic_entities) {
            if (scene->entities.entities[entity.entity_id].target_name() != "Grd02_Lobby") continue;
            found = true;
            REQUIRE(entity.skeleton_index < scene->skeletons.size());
            const auto& skeleton = scene->skeletons[entity.skeleton_index];
            CHECK(skeleton.sequences[static_cast<size_t>(entity.initial_sequence)].name == "Sit_Typing");
        }
        CHECK(found);
    }
    SUBCASE("Each equipped marine has a skinned MP5 batch attached to its hand") {
        auto scene = slw::scene::load_world_scene_from_vfs(vfs, "background05", options);
        REQUIRE(scene.has_value());
        uint32_t equipped_count = 0;
        for (const auto& entity : scene->dynamic_entities) {
            const auto& source = scene->entities.entities[entity.entity_id];
            if (source.find_string("additionalequipment").value_or("") != "weapon_mp5") continue;
            ++equipped_count;
            uint32_t weapon_batches = 0;
            for (const auto& batch : scene->prop_batches) {
                if (batch.entity_id != entity.entity_id ||
                    scene->materials[batch.material_index].vmt_path.find("w_mp5") == std::string::npos)
                    continue;
                ++weapon_batches;
                CHECK(batch.is_skinned);
                CHECK(batch.skeleton_index == entity.skeleton_index);
                const auto hand = scene->skeletons[entity.skeleton_index].find_bone("ValveBiped.Bip01_R_Hand");
                REQUIRE(hand >= 0);
                for (uint32_t i = 0; i < batch.index_count; ++i) {
                    const auto& vertex = scene->skinned_vertices[scene->skinned_indices[batch.first_index + i]];
                    REQUIRE(vertex.bone_indices[0] == static_cast<uint32_t>(hand));
                    REQUIRE(vertex.bone_weights[0] == 1.0f);
                }
            }
            CHECK(weapon_batches > 0);
        }
        CHECK(equipped_count > 0);
    }
    SUBCASE("background17 loads chemical storage static props despite sprp bit 0x04") {
        auto scene = slw::scene::load_world_scene_from_vfs(vfs, "background17", options);
        REQUIRE(scene.has_value());
        CHECK(scene->static_prop_count >= 250u);
    }
    SUBCASE("background02 curved labmap wall preserves smooth BSP vertex normals") {
        auto scene = slw::scene::load_world_scene_from_vfs(vfs, "background02", options);
        REQUIRE(scene.has_value());
        uint32_t labmap_batches = 0;
        uint32_t smooth_quads = 0;
        for (const auto& batch : scene->batches) {
            if (batch.material_index >= scene->materials.size()) continue;
            const auto& vmt = scene->materials[batch.material_index].vmt_path;
            if (vmt.find("labmap") == std::string::npos) continue;
            ++labmap_batches;
            for (uint32_t t = 0; t + 2u < batch.index_count; t += 3u) {
                const glm::vec3 n0 = scene->vertices[scene->indices[batch.first_index + t + 0u]].normal;
                const glm::vec3 n1 = scene->vertices[scene->indices[batch.first_index + t + 1u]].normal;
                const glm::vec3 n2 = scene->vertices[scene->indices[batch.first_index + t + 2u]].normal;
                if (glm::length(n0 - n1) > 1e-3f || glm::length(n1 - n2) > 1e-3f) {
                    ++smooth_quads;
                }
            }
        }
        CHECK(labmap_batches > 0u);
        CHECK(smooth_quads > 0u);
    }
}

TEST_CASE("Black Mesa newLight_Point uses inverse-square falloff unless bUseOldFallOff is enabled") {
    const auto ents = slw::formats::parse_entity_lump(R"(
{
"classname" "newLight_Point"
"LightColor" "255 159 0 1"
"Intensity" "17500"
"Range" "750"
"bUseOldFallOff" "0"
"falloffConstant" "1"
"falloffLinear" "0"
"falloffQuadratic" "0"
}
{
"classname" "newLight_Point"
"LightColor" "255 255 255 1"
"Intensity" "500"
"Range" "500"
"bUseOldFallOff" "1"
"falloffConstant" "1"
"falloffLinear" "0.25"
"falloffQuadratic" "0"
}
)");
    REQUIRE(ents.has_value());
    const auto lights = slw::formats::extract_map_lights(*ents);
    REQUIRE(lights.size() == 2u);
    CHECK(lights[0].constant_attn == doctest::Approx(0.0f));
    CHECK(lights[0].linear_attn == doctest::Approx(0.0f));
    CHECK(lights[0].quadratic_attn == doctest::Approx(1.0f));
    CHECK(lights[1].constant_attn == doctest::Approx(1.0f));
    CHECK(lights[1].linear_attn == doctest::Approx(0.25f));
    CHECK(lights[1].quadratic_attn == doctest::Approx(0.0f));
}

TEST_CASE("SceneCache v19 round-trips base_tex_fps and is_chemical_water") {
    const auto tmp_dir = std::filesystem::temp_directory_path() / "slw_test_scene_cache_v19";
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    std::filesystem::create_directories(tmp_dir, ec);
    REQUIRE(!ec);

    slw::scene::WorldScene src{};
    src.map_name = "maps/test_chemical.bsp";

    slw::scene::SceneMaterial chem{};
    chem.vmt_path = "materials/liquids/slime.vmt";
    chem.shader = slw::formats::ShaderKind::Water;
    chem.is_chemical_water = true;
    chem.base_tex_fps = -5.0f; // Invalid negative value should sanitize to 0.0f on load

    slw::scene::SceneMaterial anim{};
    anim.vmt_path = "materials/liquids/rp_model_slime.vmt";
    anim.shader = slw::formats::ShaderKind::UnlitTwoTexture;
    anim.is_chemical_water = false;
    anim.base_tex_fps = 8.0f;

    slw::scene::SceneMaterial clamped{};
    clamped.vmt_path = "materials/liquids/fast.vmt";
    clamped.shader = slw::formats::ShaderKind::UnlitGeneric;
    clamped.is_chemical_water = false;
    clamped.base_tex_fps = 999.0f; // Above max should sanitize to 120.0f on load

    src.materials.push_back(chem);
    src.materials.push_back(anim);
    src.materials.push_back(clamped);

    const auto cache_path = slw::scene::scene_cache_path_for_map(tmp_dir, "test_chemical");
    constexpr uint64_t k_fp = 0xCAFEBABE12345678ull;
    const slw::scene::SceneBuildOptions opts{};
    REQUIRE(slw::scene::save_scene_cache(cache_path, src, k_fp, opts).has_value());

    auto loaded = slw::scene::load_scene_cache(cache_path, k_fp, opts);
    REQUIRE(loaded.has_value());
    REQUIRE(loaded->materials.size() == 3u);
    CHECK(loaded->materials[0].is_chemical_water == true);
    CHECK(loaded->materials[0].base_tex_fps == doctest::Approx(0.0f));
    CHECK(loaded->materials[1].is_chemical_water == false);
    CHECK(loaded->materials[1].base_tex_fps == doctest::Approx(8.0f));
    CHECK(loaded->materials[2].is_chemical_water == false);
    CHECK(loaded->materials[2].base_tex_fps == doctest::Approx(120.0f));

    std::filesystem::remove_all(tmp_dir, ec);
}

TEST_CASE("SLWC v20 round-trips particle systems, sheet sequences, effect metadata, and rejects v19") {
    TempDirGuard tmp("slwc_v20");
    CHECK(slw::scene::k_scene_cache_version == 20u);

    slw::scene::WorldScene src{};
    src.map_name = "maps/test_effects_v20.bsp";

    slw::scene::SceneMaterial sm{};
    sm.vmt_path = "materials/particle/smoke.vmt";
    sm.shader = slw::formats::ShaderKind::SpriteCard;
    sm.pass_kind = slw::scene::RenderPassKind::Translucent;
    sm.overbright_factor = 2.5f;
    sm.add_self = 0.75f;
    src.materials.push_back(sm);

    slw::scene::SceneMaterial bad_sm{};
    bad_sm.vmt_path = "materials/particle/bad.vmt";
    bad_sm.overbright_factor = std::numeric_limits<float>::quiet_NaN();
    bad_sm.add_self = std::numeric_limits<float>::infinity();
    src.materials.push_back(bad_sm);

    slw::scene::SceneTexture st{};
    st.vtf_path = "materials/particle/smoke.vtf";
    st.is_srgb = true;
    st.decoded = false;
    slw::formats::VtfSheetSequence seq0{};
    seq0.sequence_id = 0u;
    seq0.clamp = true;
    seq0.frames.push_back({ glm::vec4(0.0f, 0.0f, 0.5f, 0.5f), 0.1f });
    seq0.frames.push_back({ glm::vec4(0.5f, 0.0f, 1.0f, 0.5f), 0.2f });
    st.sheet_sequences.push_back(seq0);
    src.textures.push_back(st);

    slw::scene::SceneParticleSystem ps{};
    ps.material_index = 0u;
    ps.frame_count = 4u;
    ps.def.name = "test_fog_system";
    ps.def.material = "particle/smoke";
    ps.def.max_particles = 512;
    ps.def.initial_particles = 16;
    ps.def.base_color = glm::vec4(0.8f, 0.9f, 1.0f, 0.6f);
    ps.def.base_radius = 18.0f;
    ps.def.bbox_min = glm::vec3(-64.0f, -64.0f, -32.0f);
    ps.def.bbox_max = glm::vec3(64.0f, 64.0f, 32.0f);
    ps.def.view_model_effect = false;
    ps.def.children.push_back({ "test_fog_child", 0.5f, true });

    slw::formats::PcfEmitter em{};
    em.kind = slw::formats::PcfEmitterKind::Continuously;
    em.emit_rate = 25.0f;
    em.num_to_emit = 50;
    em.start_time = 0.1f;
    em.duration = 10.0f;
    ps.def.emitters.push_back(em);

    slw::formats::PcfInitializer init{};
    init.kind = slw::formats::PcfInitKind::LifetimeRandom;
    init.min_f = 1.0f;
    init.max_f = 3.0f;
    init.min_v = glm::vec3(-5.0f);
    init.max_v = glm::vec3(5.0f);
    init.color1 = glm::vec4(1.0f, 0.5f, 0.25f, 1.0f);
    init.color2 = glm::vec4(0.25f, 0.5f, 1.0f, 0.8f);
    init.int_min = 0;
    init.int_max = 3;
    init.cp_index = 1;
    ps.def.initializers.push_back(init);

    slw::formats::PcfOperator op{};
    op.kind = slw::formats::PcfOpKind::MovementBasic;
    op.gravity = glm::vec3(0.0f, 0.0f, -200.0f);
    op.drag = 0.05f;
    op.start_time = 0.2f;
    op.end_time = 0.9f;
    op.start_scale = 1.0f;
    op.end_scale = 2.0f;
    op.color_fade = glm::vec4(0.1f, 0.2f, 0.3f, 0.4f);
    op.spin_rate_deg = 45.0f;
    op.cp_index = 2;
    op.field_id = 3;
    op.rate_min = 0.5f;
    op.rate_max = 1.5f;
    op.freq_min = 1.0f;
    op.freq_max = 2.0f;
    ps.def.operators.push_back(op);

    slw::formats::PcfForce force{};
    force.kind = slw::formats::PcfForceKind::PullTowardsCp;
    force.min_force = glm::vec3(-1.0f);
    force.max_force = glm::vec3(1.0f);
    force.amount = 150.0f;
    force.cp_index = 0;
    ps.def.forces.push_back(force);

    slw::formats::PcfRenderer rend{};
    rend.kind = slw::formats::PcfRendererKind::AnimatedSprites;
    rend.orientation_type = 2;
    rend.animation_rate = 0.25f;
    rend.max_length = 1000.0f;
    rend.min_length = 10.0f;
    rend.radius_scale = 1.5f;
    rend.subdivision_count = 4;
    ps.def.renderers.push_back(rend);
    src.particle_systems.push_back(ps);

    src.effect_defaults.tesla_mat = 0u;
    src.effect_defaults.fire_mat = 1u;
    src.effect_defaults.steam_mat = slw::scene::k_invalid_index;
    src.effect_defaults.spark_mat = 0u;

    src.effect_ambients.push_back({ 7u, glm::vec3(0.35f, 0.45f, 0.55f) });
    src.tesla_entity_materials.push_back({ 12u, 0u });

    const auto cache_path = tmp.path / "v20.slwcache";
    constexpr uint64_t k_fp = 0x20202020AABBCCDDull;
    REQUIRE(slw::scene::save_scene_cache(cache_path, src, k_fp).has_value());

    auto loaded = slw::scene::load_scene_cache(cache_path, k_fp);
    REQUIRE(loaded.has_value());

    REQUIRE(loaded->materials.size() == 2u);
    CHECK(loaded->materials[0].overbright_factor == doctest::Approx(2.5f));
    CHECK(loaded->materials[0].add_self == doctest::Approx(0.75f));
    CHECK(std::isfinite(loaded->materials[1].overbright_factor));
    CHECK(loaded->materials[1].overbright_factor == doctest::Approx(1.0f));
    CHECK(std::isfinite(loaded->materials[1].add_self));
    CHECK(loaded->materials[1].add_self == doctest::Approx(0.0f));

    REQUIRE(loaded->textures.size() == 1u);
    REQUIRE(loaded->textures[0].sheet_sequences.size() == 1u);
    CHECK(loaded->textures[0].sheet_sequences[0].sequence_id == 0u);
    CHECK(loaded->textures[0].sheet_sequences[0].clamp == true);
    REQUIRE(loaded->textures[0].sheet_sequences[0].frames.size() == 2u);
    CHECK(loaded->textures[0].sheet_sequences[0].frames[1].uv_min_max.x == doctest::Approx(0.5f));
    CHECK(loaded->textures[0].sheet_sequences[0].frames[1].duration == doctest::Approx(0.2f));

    REQUIRE(loaded->particle_systems.size() == 1u);
    const auto& lps = loaded->particle_systems[0];
    CHECK(lps.material_index == 0u);
    CHECK(lps.frame_count == 4u);
    CHECK(lps.def.name == "test_fog_system");
    CHECK(lps.def.material == "particle/smoke");
    CHECK(lps.def.max_particles == 512);
    CHECK(lps.def.initial_particles == 16);
    CHECK(lps.def.base_radius == doctest::Approx(18.0f));
    REQUIRE(lps.def.children.size() == 1u);
    CHECK(lps.def.children[0].name == "test_fog_child");
    CHECK(lps.def.children[0].delay == doctest::Approx(0.5f));
    CHECK(lps.def.children[0].end_cap == true);
    REQUIRE(lps.def.emitters.size() == 1u);
    CHECK(lps.def.emitters[0].kind == slw::formats::PcfEmitterKind::Continuously);
    CHECK(lps.def.emitters[0].emit_rate == doctest::Approx(25.0f));
    REQUIRE(lps.def.initializers.size() == 1u);
    CHECK(lps.def.initializers[0].kind == slw::formats::PcfInitKind::LifetimeRandom);
    CHECK(lps.def.initializers[0].max_f == doctest::Approx(3.0f));
    REQUIRE(lps.def.operators.size() == 1u);
    CHECK(lps.def.operators[0].kind == slw::formats::PcfOpKind::MovementBasic);
    CHECK(lps.def.operators[0].gravity.z == doctest::Approx(-200.0f));
    REQUIRE(lps.def.forces.size() == 1u);
    CHECK(lps.def.forces[0].kind == slw::formats::PcfForceKind::PullTowardsCp);
    CHECK(lps.def.forces[0].amount == doctest::Approx(150.0f));
    REQUIRE(lps.def.renderers.size() == 1u);
    CHECK(lps.def.renderers[0].kind == slw::formats::PcfRendererKind::AnimatedSprites);
    CHECK(lps.def.renderers[0].orientation_type == 2);

    CHECK(loaded->effect_defaults.tesla_mat == 0u);
    CHECK(loaded->effect_defaults.fire_mat == 1u);
    CHECK(loaded->effect_defaults.steam_mat == slw::scene::k_invalid_index);
    CHECK(loaded->effect_defaults.spark_mat == 0u);

    REQUIRE(loaded->effect_ambients.size() == 1u);
    CHECK(loaded->effect_ambients[0].entity_id == 7u);
    CHECK(loaded->effect_ambients[0].ambient_rgb.y == doctest::Approx(0.45f));

    REQUIRE(loaded->tesla_entity_materials.size() == 1u);
    CHECK(loaded->tesla_entity_materials[0].entity_id == 12u);
    CHECK(loaded->tesla_entity_materials[0].material_index == 0u);

    // Patch version field in header from 20 to 19 and confirm rejection
    {
        std::fstream fs(cache_path, std::ios::in | std::ios::out | std::ios::binary);
        REQUIRE(fs.is_open());
        const uint32_t v19 = 19u;
        fs.seekp(4, std::ios::beg);
        fs.write(reinterpret_cast<const char*>(&v19), sizeof(v19));
    }
    auto rejected = slw::scene::load_scene_cache(cache_path, k_fp);
    CHECK(!rejected.has_value());
}

TEST_CASE("Optional real Black Mesa background03 resolves .pcf particle systems and effect metadata") {
    auto game_dir = slw::vfs::find_game_dir("bms");
    if (!game_dir) return;

    slw::vfs::FileSystem vfs;
    REQUIRE(vfs.mount_game_directory(*game_dir).has_value());

    slw::scene::SceneBuildOptions options{};
    options.decode_textures = false;
    auto scene = slw::scene::load_world_scene_from_vfs(vfs, "background03", options);
    REQUIRE(scene.has_value());

    bool found_fog = false;
    for (const auto& ps : scene->particle_systems) {
        if (ps.def.name == "c1a1a_testroom_fog") {
            found_fog = true;
            CHECK(ps.material_index != slw::scene::k_invalid_index);
            CHECK(ps.frame_count >= 1u);
        }
    }
    CHECK(found_fog);
    CHECK(scene->effect_defaults.tesla_mat != slw::scene::k_invalid_index);
    CHECK(!scene->tesla_entity_materials.empty());
    CHECK(!scene->effect_ambients.empty());
    for (const auto& amb : scene->effect_ambients) {
        CHECK(amb.ambient_rgb.r >= 0.08f);
        CHECK(amb.ambient_rgb.r <= 2.0f);
        CHECK(amb.ambient_rgb.g >= 0.08f);
        CHECK(amb.ambient_rgb.g <= 2.0f);
        CHECK(amb.ambient_rgb.b >= 0.08f);
        CHECK(amb.ambient_rgb.b <= 2.0f);
    }

    vfs.unmount_pakfile();
}
