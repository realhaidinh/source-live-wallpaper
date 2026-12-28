#include <doctest/doctest.h>

#include "slw/core/map_override.hpp"
#include "slw/scene/scene_cache.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <string>

TEST_CASE("map_override_path sanitizes map names and rejects traversal") {
    const std::filesystem::path dir("C:/slw/overrides");
    CHECK(slw::map_override_path(dir, "background01") == dir / "background01.toml");
    CHECK(slw::map_override_path(dir, "maps/background01.bsp") == dir / "background01.toml");
    CHECK(slw::map_override_path(dir, "Maps\\BG02.BSP") == dir / "bg02.toml");

    // Traversal and absolute paths return empty path (safe rejection)
    CHECK(slw::map_override_path(dir, "../evil").empty());
    CHECK(slw::map_override_path(dir, "maps/../../evil.bsp").empty());
    CHECK(slw::map_override_path(dir, "C:/Windows/evil").empty());
    CHECK(slw::map_override_path(dir, "").empty());
}

TEST_CASE("map_override_path_for_game and resolve_map_override_path per-game isolation and legacy fallback") {
    const std::filesystem::path virtual_dir("C:/slw/overrides");
    CHECK(slw::map_override_path_for_game(virtual_dir, "bms", "background01") ==
          virtual_dir / "bms" / "background01.toml");
    CHECK(slw::map_override_path_for_game(virtual_dir, "BMS", "maps/Background01.BSP") ==
          virtual_dir / "bms" / "background01.toml");
    CHECK(slw::map_override_path_for_game(virtual_dir, "hl2_ep2", "ep2_background01") ==
          virtual_dir / "hl2_ep2" / "ep2_background01.toml");

    // Invalid game_id or map_name rejected cleanly
    CHECK(slw::map_override_path_for_game(virtual_dir, "", "background01").empty());
    CHECK(slw::map_override_path_for_game(virtual_dir, ".", "background01").empty());
    CHECK(slw::map_override_path_for_game(virtual_dir, "..", "background01").empty());
    CHECK(slw::map_override_path_for_game(virtual_dir, "../evil", "background01").empty());
    CHECK(slw::map_override_path_for_game(virtual_dir, "a/b", "background01").empty());
    CHECK(slw::map_override_path_for_game(virtual_dir, "a\\b", "background01").empty());
    CHECK(slw::map_override_path_for_game(virtual_dir, "C:", "background01").empty());
    CHECK(slw::map_override_path_for_game(virtual_dir, "bms", "../evil").empty());

    const auto tmp_dir = std::filesystem::temp_directory_path() / "slw_test_per_game_overrides";
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    std::filesystem::create_directories(tmp_dir / "bms", ec);

    const auto flat_bg01 = tmp_dir / "background01.toml";
    const auto bms_bg01 = tmp_dir / "bms" / "background01.toml";
    {
        std::ofstream(flat_bg01) << "[bloom]\nscale = 0.5\n";
        std::ofstream(bms_bg01) << "[bloom]\nscale = 0.8\n";
    }

    // HL2 falls back to legacy flat overrides/background01.toml when overrides/hl2/background01.toml is absent
    CHECK(slw::resolve_map_override_path(tmp_dir, "hl2", "background01") == flat_bg01);
    CHECK(slw::resolve_map_override_path(tmp_dir, "HL2", "background01") == flat_bg01);
    CHECK(slw::resolve_map_override_path(tmp_dir, "", "background01") == flat_bg01);

    // HL2 prefers overrides/hl2/background01.toml when present
    std::filesystem::create_directories(tmp_dir / "hl2", ec);
    const auto hl2_bg01 = tmp_dir / "hl2" / "background01.toml";
    { std::ofstream(hl2_bg01) << "[bloom]\nscale = 0.6\n"; }
    CHECK(slw::resolve_map_override_path(tmp_dir, "hl2", "background01") == hl2_bg01);

    // BMS resolves overrides/bms/background01.toml when present
    CHECK(slw::resolve_map_override_path(tmp_dir, "bms", "background01") == bms_bg01);

    // BMS returns empty path (NOT flat overrides/background01.toml!) when overrides/bms/background01.toml is absent
    std::filesystem::remove(bms_bg01, ec);
    CHECK(slw::resolve_map_override_path(tmp_dir, "bms", "background01").empty());

    // Traversal in game_id rejected even when flat file exists
    CHECK(slw::resolve_map_override_path(tmp_dir, "../evil", "background01").empty());

    std::filesystem::remove_all(tmp_dir, ec);
}

TEST_CASE("load_map_override_file returns nullopt when missing") {
    const auto missing = std::filesystem::temp_directory_path() / "slw_nonexistent_override_12345.toml";
    std::error_code ec;
    std::filesystem::remove(missing, ec);

    auto res = slw::load_map_override_file(missing);
    REQUIRE(res.has_value());
    CHECK(!res->has_value());
}

TEST_CASE("parse_map_override parses valid TOML and hashes deterministically") {
    constexpr std::string_view k_toml = R"(
        [sun]
        dir_to_sun = [0.3, -0.4, 0.866]
        color_srgb = [1.0, 0.9, 0.75]
        intensity = 2.5

        [volumetrics]
        density = 0.0012
        anisotropy = 0.7
        max_distance = 6000.0
        godray_strength = 1.1
        enable_static_light_volumetrics = false

        [shadows]
        bias = 0.0025
        max_shadow_lights = 8
        csm_max_distance = 4096.0

        [bloom]
        scale = 0.45

        [[extra_lights]]
        kind = "spot"
        origin = [100.0, 200.0, 300.0]
        direction = [0.0, 0.0, -1.0]
        color_srgb = [1.0, 0.8, 0.6]
        intensity = 4.0
        radius = 512.0
        inner_cone_deg = 20.0
        outer_cone_deg = 35.0
        casts_shadow = true
    )";

    auto ov = slw::parse_map_override(k_toml);
    REQUIRE(ov.has_value());
    REQUIRE(ov->sun_dir_to_sun.has_value());
    CHECK(ov->sun_dir_to_sun->x == doctest::Approx(0.3f));
    CHECK(ov->sun_dir_to_sun->z == doctest::Approx(0.866f));
    REQUIRE(ov->sun_color_srgb.has_value());
    CHECK(ov->sun_color_srgb->g == doctest::Approx(0.9f));
    REQUIRE(ov->sun_intensity.has_value());
    CHECK(*ov->sun_intensity == doctest::Approx(2.5f));
    CHECK(ov->volumetric_density == doctest::Approx(0.0012f));
    CHECK(ov->volumetric_anisotropy == doctest::Approx(0.7f));
    CHECK(ov->volumetric_max_distance == doctest::Approx(6000.0f));
    CHECK(ov->godray_strength == doctest::Approx(1.1f));
    CHECK(ov->enable_static_light_volumetrics == false);
    CHECK(ov->shadow_bias == doctest::Approx(0.0025f));
    CHECK(ov->max_shadow_lights == 8u);
    CHECK(ov->csm_max_distance == doctest::Approx(4096.0f));
    REQUIRE(ov->bloom_scale.has_value());
    CHECK(*ov->bloom_scale == doctest::Approx(0.45f));
    REQUIRE(ov->extra_lights.size() == 1u);
    CHECK(ov->extra_lights[0].kind == slw::OverrideLightKind::Spot);
    CHECK(ov->extra_lights[0].casts_shadow == true);
    CHECK(ov->extra_lights[0].radius == doctest::Approx(512.0f));
    CHECK(ov->extra_lights[0].inner_cone_deg == doctest::Approx(20.0f));
    CHECK(ov->extra_lights[0].outer_cone_deg == doctest::Approx(35.0f));

    const uint64_t h1 = slw::hash_map_override(*ov);
    auto ov2 = slw::parse_map_override(k_toml);
    REQUIRE(ov2.has_value());
    CHECK(h1 == slw::hash_map_override(*ov2));

    // Mutating any field changes the hash
    ov2->godray_strength += 0.1f;
    CHECK(h1 != slw::hash_map_override(*ov2));

    ov2 = *ov;
    ov2->extra_lights[0].casts_shadow = false;
    CHECK(h1 != slw::hash_map_override(*ov2));
}

TEST_CASE("parse_map_override rejects malformed, non-finite, and out-of-range inputs") {
    const std::string_view bad_cases[] = {
        "[volumetrics\n",
        "[volumetrics]\ndensity = nan\n",
        "[volumetrics]\ndensity = inf\n",
        "[volumetrics]\ndensity = -0.1\n",
        "[volumetrics]\ndensity = 0.2\n",
        "[volumetrics]\nanisotropy = 1.1\n",
        "[volumetrics]\nmax_distance = 10.0\n",
        "[shadows]\nmax_shadow_lights = 17\n",
        "[shadows]\nmax_shadow_lights = -1\n",
        "[shadows]\nbias = -0.01\n",
        "[shadows]\ncsm_max_distance = 50.0\n",
        "[bloom]\nscale = 3.0\n",
        "[[extra_lights]]\nkind = \"laser\"\norigin = [0, 0, 0]\n",
        "[[extra_lights]]\nkind = \"point\"\norigin = [0, 0]\n",
    };
    for (const auto bad : bad_cases) {
        auto r = slw::parse_map_override(bad);
        CHECK(!r.has_value());
        if (!r.has_value()) {
            CHECK(r.error().code == slw::ErrorCode::ConfigError);
        }
    }

    // > 64 extra lights rejected
    std::string too_many;
    for (int i = 0; i < 65; ++i) {
        too_many += "[[extra_lights]]\nkind = \"point\"\norigin = [0, 0, 0]\n";
    }
    auto r_many = slw::parse_map_override(too_many);
    CHECK(!r_many.has_value());
    if (!r_many.has_value()) {
        CHECK(r_many.error().code == slw::ErrorCode::ConfigError);
    }
}

TEST_CASE("enhancement_cache_path_for_map and clear_disk_cache remove .enh.slwcache") {
    const auto tmp_dir = std::filesystem::temp_directory_path() / "slw_test_enh_cache";
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    std::filesystem::create_directories(tmp_dir, ec);

    const auto enh_path = slw::scene::enhancement_cache_path_for_map(tmp_dir, "maps/background01.bsp");
    CHECK(enh_path.filename() == "background01.enh.slwcache");

    const auto base_path = slw::scene::scene_cache_path_for_map(tmp_dir, "background01");
    {
        std::ofstream(enh_path) << "enh";
        std::ofstream(base_path) << "base";
    }

    auto removed = slw::scene::clear_disk_cache(tmp_dir);
    REQUIRE(removed.has_value());
    CHECK(*removed == 2u);
    CHECK(!std::filesystem::exists(enh_path));
    CHECK(!std::filesystem::exists(base_path));

    std::filesystem::remove_all(tmp_dir, ec);
}
