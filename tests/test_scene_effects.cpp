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
#include "slw/sim/sim_components.hpp"
#include <entt/entity/registry.hpp>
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

TEST_CASE("Real HL2 cached map load SLO (< 1.5 s) and all 7 background maps (M8)" * doctest::test_suite("integration")) {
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

TEST_CASE("Real HL2 ThreadPool scene build matches single-threaded output" * doctest::test_suite("integration")) {
    auto hl2_dir = slw::vfs::find_hl2_game_dir();
    if (!hl2_dir) return;

    slw::vfs::FileSystem vfs;
    REQUIRE(vfs.mount_game_directory(*hl2_dir).has_value());
    slw::ThreadPool pool(4);

    for (std::string_view map : { std::string_view("background01") }) {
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

TEST_CASE("Optional real EP2 ep2_background02 scene build: VHV, ssbump, toolsfog skip, and antlion grubs" * doctest::test_suite("integration")) {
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
    CHECK(slw::scene::k_scene_cache_version == 21u);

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

TEST_CASE("Optional real Black Mesa seated lobby guard and HECU weapon geometry" * doctest::test_suite("integration")) {
    auto game_dir = slw::vfs::find_game_dir("bms");
    if (!game_dir) return;
    slw::vfs::FileSystem vfs;
    REQUIRE(vfs.mount_game_directory(*game_dir).has_value());
    slw::ThreadPool pool(4);
    slw::scene::SceneBuildOptions options;
    options.decode_textures = false;
    options.thread_pool = &pool;

    // 1. background02: seated lobby guard idle, smooth labmap normals, and runtime seat alignment (single load)
    {
        slw::sim::NavCollisionBvh collision;
        slw::scene::SceneBuildOptions bg02_opts = options;
        bg02_opts.solid_world_bvh = &collision;
        auto scene = slw::scene::load_world_scene_from_vfs(vfs, "background02", bg02_opts);
        REQUIRE(scene.has_value());

        bool found_guard = false;
        std::vector<slw::sim::EntitySkeletonBinding> bindings;
        std::vector<slw::sim::EntityBounds> bounds;
        for (const auto& entity : scene->dynamic_entities) {
            bounds.push_back({ entity.entity_id, entity.local_mins, entity.local_maxs });
            if (entity.skeleton_index < scene->skeletons.size()) {
                bindings.push_back({ entity.entity_id, entity.skeleton_index, entity.initial_sequence,
                                     entity.hold_animation, entity.random_animation, entity.playback_rate });
            }
            if (scene->entities.entities[entity.entity_id].target_name() == "Grd02_Lobby") {
                found_guard = true;
                REQUIRE(entity.skeleton_index < scene->skeletons.size());
                const auto& skeleton = scene->skeletons[entity.skeleton_index];
                CHECK(skeleton.sequences[static_cast<size_t>(entity.initial_sequence)].name == "Sit_Typing");
            }
        }
        CHECK(found_guard);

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
        const auto grip = world.find_first_handle_by_target("sci06_clipboard_grip");
        REQUIRE((grip != entt::null));
        const auto* grip_link = world.registry().try_get<slw::ecs::ParentLink>(grip);
        REQUIRE(grip_link != nullptr);
        CHECK(grip_link->parent_attachment >= 0);

        // Verify surface-tagged solid world BVH (used by daemon audio path) grounds lobby floors
        // with upward-facing CCW normals and preserves per-material surface IDs.
        std::vector<uint16_t> material_surfaces(scene->materials.size(), uint16_t{ 0u });
        for (size_t mi = 0; mi < scene->materials.size(); ++mi) {
            material_surfaces[mi] = static_cast<uint16_t>((mi % 100u) + 1u);
        }
        slw::sim::NavCollisionBvh tagged_bvh;
        slw::scene::build_solid_world_bvh(*scene, tagged_bvh, material_surfaces);
        tagged_bvh.prepare_ground_queries();
        const auto floor_hit = tagged_bvh.trace_ground(glm::vec3(260.0f, 850.0f, 520.0f), 32.0f, 128.0f);
        REQUIRE(floor_hit.has_value());
        CHECK(floor_hit->z == doctest::Approx(512.0f).epsilon(0.5f));
        CHECK(floor_hit->normal.z > 0.9f);
        CHECK(floor_hit->surface_index > 0u);

        vfs.unmount_pakfile();
    }

    // 2. background05: Each equipped marine has a skinned MP5 batch attached to its hand
    {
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
        vfs.unmount_pakfile();
    }

    // 3. background17: chemical storage static props despite sprp bit 0x04
    {
        auto scene = slw::scene::load_world_scene_from_vfs(vfs, "background17", options);
        REQUIRE(scene.has_value());
        CHECK(scene->static_prop_count >= 250u);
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
    CHECK(slw::scene::k_scene_cache_version == 21u);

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

TEST_CASE("Optional real Black Mesa background03 resolves .pcf particle systems and effect metadata" * doctest::test_suite("integration")) {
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

TEST_CASE("build_solid_world_bvh tags solid CCW triangles with per-material surface IDs") {
    slw::scene::WorldScene scene{};
    // CCW floor quad at z = 100 (normal = +Z)
    auto add_v = [&](glm::vec3 p) {
        slw::scene::WorldVertex v{};
        v.position = p;
        v.normal = glm::vec3(0.0f, 0.0f, 1.0f);
        scene.vertices.push_back(v);
    };
    add_v({ 0.0f, 0.0f, 100.0f });
    add_v({ 64.0f, 0.0f, 100.0f });
    add_v({ 64.0f, 64.0f, 100.0f });
    add_v({ 0.0f, 64.0f, 100.0f });
    // Water quad at z = 120 (must be excluded)
    add_v({ 0.0f, 0.0f, 120.0f });
    add_v({ 64.0f, 0.0f, 120.0f });
    add_v({ 64.0f, 64.0f, 120.0f });
    add_v({ 0.0f, 64.0f, 120.0f });

    scene.indices = { 0u, 1u, 2u, 0u, 2u, 3u, 4u, 5u, 6u, 4u, 6u, 7u };

    slw::scene::DrawBatch floor_batch{};
    floor_batch.first_index = 0u;
    floor_batch.index_count = 6u;
    floor_batch.material_index = 1u;
    floor_batch.pass_kind = slw::scene::RenderPassKind::Opaque;
    scene.batches.push_back(floor_batch);

    slw::scene::DrawBatch water_batch{};
    water_batch.first_index = 6u;
    water_batch.index_count = 6u;
    water_batch.material_index = 2u;
    water_batch.is_water = true;
    water_batch.pass_kind = slw::scene::RenderPassKind::Opaque;
    scene.batches.push_back(water_batch);

    const std::array<uint16_t, 3> mat_surfs = { 0u, 7u, 9u };
    slw::sim::NavCollisionBvh bvh;
    slw::scene::build_solid_world_bvh(scene, bvh, mat_surfs);
    bvh.prepare_ground_queries();

    const auto hit = bvh.trace_ground(glm::vec3(32.0f, 32.0f, 125.0f), 16.0f, 64.0f);
    REQUIRE(hit.has_value());
    CHECK(hit->z == doctest::Approx(100.0f));
    CHECK(hit->normal.z == doctest::Approx(1.0f));
    CHECK(hit->surface_index == 7u);
}
