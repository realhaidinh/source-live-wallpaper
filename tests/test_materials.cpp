#include <doctest/doctest.h>

#include "slw/formats/bsp.hpp"
#include "slw/formats/keyvalues.hpp"
#include "slw/formats/mdl.hpp"
#include "slw/formats/vmt.hpp"
#include "slw/formats/vtf.hpp"
#include "slw/scene/roughness_synth.hpp"
#include "slw/scene/scene_cache.hpp"
#include "slw/scene/scene_ir.hpp"
#include "slw/vfs/steam.hpp"
#include "slw/vfs/vfs.hpp"

#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <string>
#include <string_view>
#include <vector>

namespace {

struct TempDirGuard {
    std::filesystem::path path;
    explicit TempDirGuard(std::string_view tag) {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        path = std::filesystem::temp_directory_path() / ("slw_mat_" + std::string(tag) + "_" + std::to_string(stamp));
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

// Builds a minimal valid VTF v7.1 or v7.3 binary buffer in memory.
std::vector<std::byte> build_synthetic_vtf(uint32_t minor_ver, uint16_t width, uint16_t height, uint8_t mip_count,
                                           slw::formats::VtfImageFormat fmt,
                                           const std::vector<std::byte>& high_res_smallest_first) {

    const uint32_t header_size = (minor_ver >= 3u) ? 88u : 64u;
    std::vector<std::byte> out(header_size, std::byte{ 0 });

    std::memcpy(out.data() + 0, "VTF\0", 4);
    const uint32_t major = 7u;
    std::memcpy(out.data() + 4, &major, 4);
    std::memcpy(out.data() + 8, &minor_ver, 4);
    std::memcpy(out.data() + 12, &header_size, 4);
    std::memcpy(out.data() + 16, &width, 2);
    std::memcpy(out.data() + 18, &height, 2);
    const uint32_t flags = slw::formats::k_vtf_srgb;
    std::memcpy(out.data() + 20, &flags, 4);
    const uint16_t frames = 1u;
    std::memcpy(out.data() + 24, &frames, 2);
    const int32_t hi_fmt = static_cast<int32_t>(fmt);
    std::memcpy(out.data() + 52, &hi_fmt, 4);
    out[56] = static_cast<std::byte>(mip_count);
    const int32_t lo_fmt = static_cast<int32_t>(slw::formats::VtfImageFormat::None);
    std::memcpy(out.data() + 57, &lo_fmt, 4);

    if (minor_ver >= 2u) {
        const uint16_t depth = 1u;
        std::memcpy(out.data() + 63, &depth, 2);
    }
    if (minor_ver >= 3u) {
        const uint32_t num_res = 1u;
        std::memcpy(out.data() + 68, &num_res, 4);
        // Resource 0: tag 0x30 0x00 0x00 (high-res image), flags 0, offset = header_size
        out[80] = std::byte{ 0x30 };
        out[81] = std::byte{ 0x00 };
        out[82] = std::byte{ 0x00 };
        out[83] = std::byte{ 0x00 };
        std::memcpy(out.data() + 84, &header_size, 4);
    }

    out.insert(out.end(), high_res_smallest_first.begin(), high_res_smallest_first.end());
    return out;
}

} // namespace

TEST_CASE("KeyValues1 parser: comments, Windows backslashes, colors, conditionals, nesting cap") {
    constexpr std::string_view k_vmt = R"(
        // Leading comment
        "LightmappedGeneric"
        {
            "$basetexture" "Brick\BrickWall001a" // inline comment
            "$alphatest" 1
            "$alphatestreference" .35
            "$color" "{255 128 0}"
            "$x360_only" "bad" [$X360]
            "$pc_only" "good" [!$X360]
            "Proxies"
            {
                "AnimatedTexture"
                {
                    "animatedTextureVar" "$basetexture"
                }
            }
        }
    )";

    auto kv = slw::formats::parse_key_values(k_vmt);
    REQUIRE(kv.has_value());
    CHECK(kv->key == "LightmappedGeneric");
    CHECK(kv->find_string("$basetexture").value_or("") == R"(Brick\BrickWall001a)");
    CHECK(kv->find_bool("$alphatest").value_or(false) == true);
    CHECK(kv->find_float("$alphatestreference").value_or(0.0f) == doctest::Approx(0.35f));
    CHECK(!kv->find_string("$x360_only").has_value());
    CHECK(kv->find_string("$pc_only").value_or("") == "good");

    auto col = kv->find_color_or_vec3("$color");
    REQUIRE(col.has_value());
    CHECK(col->r == doctest::Approx(1.0f));
    CHECK(col->g == doctest::Approx(128.0f / 255.0f));
    CHECK(col->b == doctest::Approx(0.0f));

    // Deep nesting guard
    std::string deep = "A { ";
    for (int i = 0; i < 80; ++i)
        deep += "B { ";
    for (int i = 0; i < 81; ++i)
        deep += "} ";
    auto deep_res = slw::formats::parse_key_values(deep, 32);
    CHECK(!deep_res.has_value());
    CHECK(deep_res.error().code == slw::ErrorCode::InvalidFormat);
}

TEST_CASE("VMT recursive Patch resolution (include/replace/insert), cycle detection, and shader fallback") {
    TempDirGuard tmp("vmt_patch");
    write_text_file(tmp.path / "materials" / "brick" / "base.vmt", R"(
        "LightmappedGeneric"
        {
            "$basetexture" "brick/base_albedo"
            "$bumpmap" "brick/base_normal"
            "$envmap" "env_cubemap"
        }
    )");

    // Layer 1 patch: replaces $envmap (exists), tries to replace $nonexistent (ignored), inserts $alphatest
    write_text_file(tmp.path / "materials" / "maps" / "m1" / "brick" / "base_patch1.vmt", R"(
        "patch"
        {
            "include" "materials/brick/base.vmt"
            "replace"
            {
                "$envmap" "maps/m1/c0_0_0"
                "$translucent" "1"
            }
            "insert"
            {
                "$alphatest" "1"
                "$alphatestreference" "0.6"
            }
        }
    )");

    // Layer 2 patch: patches patch1 and overrides $basetexture via insert
    write_text_file(tmp.path / "materials" / "maps" / "m1" / "brick" / "base_patch2.vmt", R"(
        "Patch"
        {
            "include" "materials/maps/m1/brick/base_patch1.vmt"
            "insert"
            {
                "$basetexture" "brick/override_albedo"
            }
        }
    )");

    // Circular patch A -> B -> A
    write_text_file(tmp.path / "materials" / "cycle_a.vmt", R"("patch" { "include" "materials/cycle_b.vmt" })");
    write_text_file(tmp.path / "materials" / "cycle_b.vmt", R"("patch" { "include" "materials/cycle_a.vmt" })");

    // Unsupported shader -> fallback to LightmappedGeneric
    write_text_file(tmp.path / "materials" / "custom_shader.vmt", R"(
        "RefractFancyCustom"
        {
            "$basetexture" "dev/graygrid"
        }
    )");

    slw::vfs::FileSystem vfs;
    vfs.add_game_loose_dir(tmp.path);

    auto mat = slw::formats::load_and_resolve_vmt(vfs, "maps/m1/brick/base_patch2");
    REQUIRE(mat.has_value());
    CHECK(mat->was_patched == true);
    CHECK(mat->patch_depth == 2);
    CHECK(mat->shader == slw::formats::ShaderKind::LightmappedGeneric);
    CHECK(mat->used_fallback == false);
    CHECK(mat->base_texture == "materials/brick/override_albedo.vtf");
    CHECK(mat->bump_map == "materials/brick/base_normal.vtf");
    CHECK(mat->env_map == "maps/m1/c0_0_0");
    CHECK(mat->alpha_test == true);
    CHECK(mat->alpha_test_reference == doctest::Approx(0.6f));
    CHECK(mat->translucent == false); // replace must NOT insert keys missing in base

    auto cycle_res = slw::formats::load_and_resolve_vmt(vfs, "cycle_a");
    CHECK(!cycle_res.has_value());
    CHECK(cycle_res.error().code == slw::ErrorCode::InvalidFormat);

    auto fallback_mat = slw::formats::load_and_resolve_vmt(vfs, "custom_shader");
    REQUIRE(fallback_mat.has_value());
    CHECK(fallback_mat->used_fallback == true);
    CHECK(fallback_mat->shader == slw::formats::ShaderKind::LightmappedGeneric);
    CHECK(fallback_mat->raw_shader_name == "refractfancycustom");
    CHECK(fallback_mat->base_texture == "materials/dev/graygrid.vtf");
}

TEST_CASE("VTF v7.1 & v7.3 decoding: DXT1 mip reversal, BGR888/BGRA8888 conversion, UV88, RGBA16F") {
    // 1. VTF v7.1 DXT1 8x8 with 3 mips (8x8=32B, 4x4=8B, 2x2=8B -> stored smallest first: 2x2, 4x4, 8x8)
    std::vector<std::byte> dxt_payload;
    dxt_payload.insert(dxt_payload.end(), 8, std::byte{ 0x22 });  // mip 2 (2x2)
    dxt_payload.insert(dxt_payload.end(), 8, std::byte{ 0x44 });  // mip 1 (4x4)
    dxt_payload.insert(dxt_payload.end(), 32, std::byte{ 0x88 }); // mip 0 (8x8)

    auto vtf_dxt = build_synthetic_vtf(1, 8, 8, 3, slw::formats::VtfImageFormat::Dxt1, dxt_payload);
    auto parsed_dxt = slw::formats::parse_vtf(vtf_dxt);
    REQUIRE(parsed_dxt.has_value());
    CHECK(parsed_dxt->gpu_format == slw::formats::GpuTextureFormat::Bc1Rgb);
    REQUIRE(parsed_dxt->slices.size() == 3);
    // Verify GPU order: mip 0 is 8x8 filled with 0x88, mip 2 is 2x2 filled with 0x22
    auto m0 = parsed_dxt->slice_data(0);
    auto m1 = parsed_dxt->slice_data(1);
    auto m2 = parsed_dxt->slice_data(2);
    REQUIRE(m0.size() == 32);
    REQUIRE(m1.size() == 8);
    REQUIRE(m2.size() == 8);
    CHECK(m0[0] == std::byte{ 0x88 });
    CHECK(m1[0] == std::byte{ 0x44 });
    CHECK(m2[0] == std::byte{ 0x22 });

    // 2. VTF v7.3 BGR888 2x1 -> RGBA8 expansion
    std::vector<std::byte> bgr_pixels = {
        std::byte{ 10 }, std::byte{ 20 }, std::byte{ 30 }, // B=10, G=20, R=30
        std::byte{ 40 }, std::byte{ 50 }, std::byte{ 60 },
    };
    auto vtf_bgr = build_synthetic_vtf(3, 2, 1, 1, slw::formats::VtfImageFormat::Bgr888, bgr_pixels);
    auto parsed_bgr = slw::formats::parse_vtf(vtf_bgr);
    REQUIRE(parsed_bgr.has_value());
    CHECK(parsed_bgr->gpu_format == slw::formats::GpuTextureFormat::Rgba8);
    auto rgba = parsed_bgr->slice_data(0);
    REQUIRE(rgba.size() == 8);
    CHECK(rgba[0] == std::byte{ 30 });
    CHECK(rgba[1] == std::byte{ 20 });
    CHECK(rgba[2] == std::byte{ 10 });
    CHECK(rgba[3] == std::byte{ 255 });

    // 3. VTF v7.3 UV88 2x2 -> RG8_SNORM pass-through
    std::vector<std::byte> uv_pixels(2 * 2 * 2, std::byte{ 0x7F });
    auto vtf_uv = build_synthetic_vtf(3, 2, 2, 1, slw::formats::VtfImageFormat::Uv88, uv_pixels);
    auto parsed_uv = slw::formats::parse_vtf(vtf_uv);
    REQUIRE(parsed_uv.has_value());
    CHECK(parsed_uv->gpu_format == slw::formats::GpuTextureFormat::Rg8Snorm);
    CHECK(parsed_uv->slice_data(0).size() == 8);

    // 4. Truncated VTF rejected cleanly
    std::vector<std::byte> truncated(vtf_dxt.begin(), vtf_dxt.end() - 5);
    CHECK(!slw::formats::parse_vtf(truncated).has_value());
}

TEST_CASE("M7 VMT parsing: Water parameters, UnlitTwoTexture $texture2/$mod2x, TextureScroll proxies") {
    const std::string water_vmt = R"(
        "Water"
        {
            "$abovewater" "1"
            "$bumpmap" "dev/water_dudv"
            "$normalmap" "dev/water_normal"
            "$refractamount" "0.75"
            "$reflectamount" "0.4"
            "$fogenable" "1"
            "$fogcolor" "{10 20 30}"
            "$fogstart" "4"
            "$fogend" "250"
            "Proxies"
            {
                "TextureScroll"
                {
                    "texturescrollvar" "$bumptransform"
                    "texturescrollrate" "0.1"
                    "texturescrollangle" "90"
                }
            }
        }
    )";
    auto wm = slw::formats::parse_vmt_raw(water_vmt, "materials/test/water.vmt");
    REQUIRE(wm.has_value());
    CHECK(wm->shader == slw::formats::ShaderKind::Water);
    CHECK(wm->is_water_above);
    CHECK(wm->water_fog_enable);
    CHECK(wm->bump_map == "materials/dev/water_dudv.vtf");
    CHECK(wm->normal_map == "materials/dev/water_normal.vtf");
    CHECK(wm->water_refract_amount == doctest::Approx(0.75f));
    CHECK(wm->water_reflect_amount == doctest::Approx(0.4f));
    CHECK(wm->water_fog_start == doctest::Approx(4.0f));
    CHECK(wm->water_fog_end == doctest::Approx(250.0f));
    CHECK(wm->water_fog_color.r == doctest::Approx(10.0f / 255.0f).epsilon(0.01));
    CHECK(wm->bump_tex_scroll.x == doctest::Approx(0.0f).epsilon(0.001));
    CHECK(wm->bump_tex_scroll.y == doctest::Approx(0.1f).epsilon(0.001));

    const std::string two_tex_vmt = R"(
        "UnlitTwoTexture"
        {
            "$basetexture" "effects/combinedisplay002a"
            "$texture2" "models/props_combine/combinescanline"
            "$mod2x" "1"
            "Proxies"
            {
                "TextureScroll"
                {
                    "texturescrollvar" "$texture2transform"
                    "texturescrollrate" "1.0"
                    "texturescrollangle" "-90"
                }
            }
        }
    )";
    auto tm = slw::formats::parse_vmt_raw(two_tex_vmt, "materials/effects/display.vmt");
    REQUIRE(tm.has_value());
    CHECK(tm->shader == slw::formats::ShaderKind::UnlitTwoTexture);
    CHECK(tm->base_texture2 == "materials/models/props_combine/combinescanline.vtf");
    CHECK(tm->mod2x);
    CHECK(tm->tex2_scroll.y == doctest::Approx(-1.0f).epsilon(0.001));

    const std::string env_vmt = R"(
        "LightmappedGeneric"
        {
            "$basetexture" "metal/panel01"
            "$envmap" "env_cubemap"
            "$envmaptint" "[0.5 0.75 1.0]"
            "$envmapmask" "metal/panel01_mask"
            "$basealphaenvmapmask" "1"
            "$normalmapalphaenvmapmask" "1"
            "$nosrgb" "1"
            "Proxies"
            {
                "TextureScroll"
                {
                    "texturescrollvar" "$basetexturetransform"
                    "texturescrollrate" "0.25"
                    "texturescrollangle" "0"
                }
            }
        }
    )";
    auto em = slw::formats::parse_vmt_raw(env_vmt, "materials/metal/panel01.vmt");
    REQUIRE(em.has_value());
    CHECK(em->env_map == "env_cubemap");
    CHECK(em->env_map_tint.r == doctest::Approx(0.5f));
    CHECK(em->env_map_tint.g == doctest::Approx(0.75f));
    CHECK(em->env_map_tint.b == doctest::Approx(1.0f));
    CHECK(em->env_map_mask == "materials/metal/panel01_mask.vtf");
    CHECK(em->base_alpha_env_map_mask);
    CHECK(em->normal_map_alpha_env_map_mask);
    CHECK(em->no_srgb);
    CHECK(em->base_tex_scroll.x == doctest::Approx(0.25f).epsilon(0.001));
    CHECK(em->base_tex_scroll.y == doctest::Approx(0.0f).epsilon(0.001));

    // Phase 1-3: srgb?$fogcolor preference, $scroll1/$scroll2 parsing, and zero default scroll on still water
    const std::string srgb_scroll_water_vmt = R"(
        "Water"
        {
            "$abovewater" "1"
            "$normalmap" "nature/water_coast01_normal"
            "$fogenable" "1"
            "$fogcolor" "{7 16 18}"
            "srgb?$fogcolor" "{74 93 102}"
            "$scroll1" "[.01 -.02 .05]"
            "$scroll2" "[-.025 .025 .075]"
        }
    )";
    auto swm = slw::formats::parse_vmt_raw(srgb_scroll_water_vmt, "materials/nature/water_coast03.vmt");
    REQUIRE(swm.has_value());
    CHECK(swm->water_fog_color.r == doctest::Approx(74.0f / 255.0f).epsilon(0.005));
    CHECK(swm->water_fog_color.g == doctest::Approx(93.0f / 255.0f).epsilon(0.005));
    CHECK(swm->water_fog_color.b == doctest::Approx(102.0f / 255.0f).epsilon(0.005));
    CHECK(swm->has_water_scroll);
    CHECK(swm->water_scroll1.x == doctest::Approx(0.01f).epsilon(0.0001));
    CHECK(swm->water_scroll1.y == doctest::Approx(-0.02f).epsilon(0.0001));
    CHECK(swm->water_scroll2.x == doctest::Approx(-0.025f).epsilon(0.0001));
    CHECK(swm->water_scroll2.y == doctest::Approx(0.025f).epsilon(0.0001));

    const std::string still_water_vmt = R"(
        "Water"
        {
            "$abovewater" "1"
            "$normalmap" "dev/water_normal"
        }
    )";
    auto still_wm = slw::formats::parse_vmt_raw(still_water_vmt, "materials/test/still_water.vmt");
    REQUIRE(still_wm.has_value());
    CHECK(!still_wm->has_water_scroll);
    CHECK(still_wm->water_scroll1.x == doctest::Approx(0.0f));
    CHECK(still_wm->water_scroll1.y == doctest::Approx(0.0f));
    CHECK(still_wm->water_scroll2.x == doctest::Approx(0.0f));
    CHECK(still_wm->water_scroll2.y == doctest::Approx(0.0f));

    // Explicit $scroll1/$scroll2 take precedence over TextureScroll proxy on $bumptransform
    const std::string precedence_water_vmt = R"(
        "Water"
        {
            "$abovewater" "1"
            "$normalmap" "dev/water_normal"
            "$scroll1" "[0.03 0.04 0.0]"
            "$scroll2" "[-0.05 0.06 0.0]"
            "Proxies"
            {
                "TextureScroll"
                {
                    "texturescrollvar" "$bumptransform"
                    "texturescrollrate" "0.9"
                    "texturescrollangle" "0"
                }
            }
        }
    )";
    auto pwm = slw::formats::parse_vmt_raw(precedence_water_vmt, "materials/test/prec_water.vmt");
    REQUIRE(pwm.has_value());
    CHECK(pwm->has_water_scroll);
    CHECK(pwm->water_scroll1.x == doctest::Approx(0.03f).epsilon(0.0001));
    CHECK(pwm->water_scroll1.y == doctest::Approx(0.04f).epsilon(0.0001));
    CHECK(pwm->water_scroll2.x == doctest::Approx(-0.05f).epsilon(0.0001));
    CHECK(pwm->water_scroll2.y == doctest::Approx(0.06f).epsilon(0.0001));
}

TEST_CASE("ExtractMapLights parses light, light_spot, light_dynamic, point_spotlight safely") {
    constexpr std::string_view k_ents = R"(
    {
        "classname" "light"
        "origin" "10 20 30"
        "_light" "255 128 0 510"
        "style" "0"
    }
    {
        "classname" "light"
        "targetname" "blink_light"
        "origin" "0 0 100"
        "_light" "255 255 255 255"
        "style" "1"
        "_constant_attn" "0"
        "_linear_attn" "0"
        "_quadratic_attn" "0"
        "spawnflags" "1"
    }
    {
        "classname" "light_spot"
        "origin" "0 0 200"
        "angles" "0 90 0"
        "pitch" "-90"
        "_light" "200 220 255 400"
        "_inner_cone" "60"
        "_cone" "45"
        "_exponent" "2"
    }
    {
        "classname" "light_dynamic"
        "targetname" "dyn_lamp"
        "origin" "50 50 50"
        "rendercolor" "0 255 128"
        "brightness" "2"
        "distance" "320"
        "_cone" "0"
    }
    {
        "classname" "point_spotlight"
        "targetname" "pspot"
        "origin" "10 0 80"
        "rendercolor" "255 200 100"
        "spotlightlength" "400"
        "spawnflags" "1"
    }
    )";
    auto list = slw::formats::parse_entity_lump(k_ents);
    REQUIRE(list.has_value());
    auto lights = slw::formats::extract_map_lights(*list);
    REQUIRE(lights.size() == 5);

    // Unnamed style==0 light is baked into lightmap
    CHECK(lights[0].kind == 0);
    CHECK(lights[0].baked_in_lightmap);
    CHECK(lights[0].starts_on);
    CHECK(lights[0].intensity == doctest::Approx(2.0f).epsilon(0.01));
    CHECK(lights[0].radius >= 64.0f);
    CHECK(lights[0].radius <= 4096.0f);

    // Named style==1 light with SF_START_OFF=1 and zero-attenuation default
    CHECK(!lights[1].baked_in_lightmap);
    CHECK(!lights[1].starts_on);
    CHECK(lights[1].style_index == 1);
    CHECK(lights[1].quadratic_attn == doctest::Approx(1.0f));

    // Spotlight with _inner_cone (60) >= _cone (45) guarded so stop_dot > stop_dot2
    CHECK(lights[2].kind == 1);
    CHECK(lights[2].stop_dot > lights[2].stop_dot2);
    CHECK(lights[2].dir.z == doctest::Approx(-1.0f).epsilon(0.01)); // pitch=-90 => straight down

    // light_dynamic never baked
    CHECK(!lights[3].baked_in_lightmap);
    CHECK(lights[3].kind == 0);
    CHECK(lights[3].radius == doctest::Approx(320.0f));

    // point_spotlight SF_START_ON=1
    CHECK(!lights[4].baked_in_lightmap);
    CHECK(lights[4].kind == 1);
    CHECK(lights[4].starts_on);
    CHECK(lights[4].radius == doctest::Approx(400.0f));
}

TEST_CASE("Optional real HL2 background05 & background01 full material + Patch + VTF decode check" * doctest::test_suite("integration")) {
    auto hl2_dir = slw::vfs::find_hl2_game_dir();
    if (!hl2_dir) {
        return; // Clean skip if HL2 is not installed
    }

    slw::vfs::FileSystem vfs;
    REQUIRE(vfs.mount_game_directory(*hl2_dir).has_value());

    for (std::string_view map_path : { "maps/background05.bsp", "maps/background01.bsp" }) {
        CAPTURE(map_path);
        auto bsp_raw = vfs.read_file(map_path);
        REQUIRE(bsp_raw.has_value());
        auto bsp = slw::formats::parse_bsp(bsp_raw->data);
        REQUIRE(bsp.has_value());

        auto pak = slw::formats::extract_bsp_pakfile(bsp_raw->data);
        REQUIRE(pak.has_value());
        REQUIRE(vfs.mount_pakfile(std::move(*pak)).has_value());

        std::set<std::string> unique_mats(bsp->tex_data_strings.begin(), bsp->tex_data_strings.end());
        size_t resolved_patch_count = 0;
        std::set<std::string> vtf_paths;

        for (const auto& mat_name : unique_mats) {
            if (mat_name.empty()) continue;
            auto mat = slw::formats::load_and_resolve_vmt(vfs, mat_name);
            REQUIRE(mat.has_value());
            CHECK(mat->shader != slw::formats::ShaderKind::Patch);
            if (mat->was_patched) ++resolved_patch_count;
            if (!mat->base_texture.empty()) vtf_paths.insert(mat->base_texture);
            if (!mat->bump_map.empty()) vtf_paths.insert(mat->bump_map);
        }

        // Phase 0 S3 found 43 Patch VMTs in background05 and 199 Patch VMTs in background01
        CHECK(resolved_patch_count > 30);

        size_t decoded_vtfs = 0;
        for (const auto& vtf_path : vtf_paths) {
            auto raw_vtf = vfs.read_file(vtf_path);
            if (!raw_vtf) continue; // Some tool/fallback textures may not exist on disk
            auto parsed = slw::formats::parse_vtf(raw_vtf->data);
            REQUIRE(parsed.has_value());
            CHECK(!parsed->slices.empty());
            CHECK(!parsed->pixel_data.empty());
            ++decoded_vtfs;
        }
        CHECK(decoded_vtfs >= 20);

        vfs.unmount_pakfile();
    }
}

TEST_CASE("VMT parses $nofog flag (Citadel 3D skybox regression)") {
    constexpr std::string_view k_citadel_vmt = R"(
"VertexLitGeneric"
{
    "$basetexture" "Models/props_combine/Combine_Citadel001b"
    "$translucent" 1
    "$nofog" 1
}
)";
    auto mat = slw::formats::parse_vmt_raw(k_citadel_vmt);
    REQUIRE(mat.has_value());
    CHECK(mat->translucent == true);
    CHECK(mat->no_fog == true);

    constexpr std::string_view k_default_vmt = R"(
"LightmappedGeneric"
{
    "$basetexture" "brick/brickwall001a"
}
)";
    auto mat2 = slw::formats::parse_vmt_raw(k_default_vmt);
    REQUIRE(mat2.has_value());
    CHECK(mat2->no_fog == false);
}

TEST_CASE("VMT parses $ssbump and %compilefog/%compileclip tool flags (EP2 cave regression)") {
    constexpr std::string_view k_ssbump_vmt = R"(
"WorldVertexTransition"
{
    "$basetexture" "nature/rockwall_cave02a"
    "$basetexture2" "nature/rockwall_antlion01a"
    "$bumpmap" "nature/rockwall_cave_02a_height-ssbump"
    "$ssbump" "1"
    "$normalmapalphaenvmapmask" "1"
}
)";
    auto ssm = slw::formats::parse_vmt_raw(k_ssbump_vmt, "materials/nature/blendrockslime02a.vmt");
    REQUIRE(ssm.has_value());
    CHECK(ssm->shader == slw::formats::ShaderKind::WorldVertexTransition);
    CHECK(ssm->ss_bump == true);
    CHECK(ssm->no_draw == false);

    constexpr std::string_view k_fog_tool_vmt = R"(
"LightmappedGeneric"
{
    "$translucent" 1
    "$basetexture" "Tools/toolsfog"
    "%compilefog" 1
}
)";
    auto fog_mat = slw::formats::parse_vmt_raw(k_fog_tool_vmt, "materials/tools/toolsfog.vmt");
    REQUIRE(fog_mat.has_value());
    CHECK(fog_mat->no_draw == true);

    constexpr std::string_view k_clip_tool_vmt = R"(
"LightmappedGeneric"
{
    "$basetexture" "Tools/toolsclip"
    "%compileclip" 1
}
)";
    auto clip_mat = slw::formats::parse_vmt_raw(k_clip_tool_vmt, "materials/tools/toolsclip.vmt");
    REQUIRE(clip_mat.has_value());
    CHECK(clip_mat->no_draw == true);
}

TEST_CASE("VMT parses seamless scale, blendmodulate, phong, rimlight, and selfillumfresnel parameters") {
    constexpr std::string_view k_cave_vmt = R"(
"WorldVertexTransition"
{
    "$basetexture" "nature/rockwall_cave02a"
    "$basetexture2" "nature/rockwall_antlion01a"
    "$blendmodulatetexture" "nature/webblendtexture"
    "$bumpmap" "nature/rockwall_cave_02a_height-ssbump"
    "$ssbump" "1"
    "$seamless_scale" ".005"
    "$envmap" "cubemaps/cubemap_cave01"
    "$envmaptint" "[ .2 .2 .2 ]"
    "$envmapcontrast" "0.3"
    "$envmapsaturation" "0.8"
}
)";
    auto cave = slw::formats::parse_vmt_raw(k_cave_vmt, "materials/nature/blendrockslime02a.vmt");
    REQUIRE(cave.has_value());
    CHECK(cave->seamless_scale == doctest::Approx(0.005f));
    CHECK(cave->blend_modulate_texture == "materials/nature/webblendtexture.vtf");
    CHECK(cave->env_map_contrast == doctest::Approx(0.3f));
    CHECK(cave->env_map_saturation == doctest::Approx(0.8f));

    constexpr std::string_view k_grub_vmt = R"(
"VertexLitGeneric"
{
    "$basetexture" "Models/antlion_grub/Antlion_grub"
    "$bumpmap" "Models/antlion_grub/Antlion_grub_normal"
    "$selfillum" 1
    "$selfIllumFresnel" "1"
    "$selfIllumFresnelMinMaxExp" "[.1 .8 5]"
    "$selfillumtint" "[1.0 0.9 0.8]"
    "$phong" "1"
    "$phongexponenttexture" "Models/antlion_grub/Antlion_grub_exponent"
    "$phongboost" "2"
    "$phongfresnelranges" "[.1 .5 1]"
    "$phongalbedotint" "1"
    "$rimlight" "1"
    "$rimlightexponent" "8"
    "$rimlightboost" "6"
}
)";
    auto grub = slw::formats::parse_vmt_raw(k_grub_vmt, "materials/models/antlion_grub/antlion_grub.vmt");
    REQUIRE(grub.has_value());
    CHECK(grub->shader == slw::formats::ShaderKind::VertexLitGeneric);
    CHECK(grub->self_illum == true);
    CHECK(grub->self_illum_fresnel == true);
    CHECK(grub->self_illum_fresnel_minmax_exp.x == doctest::Approx(0.1f));
    CHECK(grub->self_illum_fresnel_minmax_exp.y == doctest::Approx(0.8f));
    CHECK(grub->self_illum_fresnel_minmax_exp.z == doctest::Approx(5.0f));
    CHECK(grub->self_illum_tint.g == doctest::Approx(0.9f));
    CHECK(grub->phong == true);
    CHECK(grub->phong_albedo_tint == true);
    CHECK(grub->phong_exponent_texture == "materials/models/antlion_grub/antlion_grub_exponent.vtf");
    CHECK(grub->phong_boost == doctest::Approx(2.0f));
    CHECK(grub->phong_fresnel_ranges.x == doctest::Approx(0.1f));
    CHECK(grub->phong_fresnel_ranges.y == doctest::Approx(0.5f));
    CHECK(grub->phong_fresnel_ranges.z == doctest::Approx(1.0f));
    CHECK(grub->rim_light == true);
    CHECK(grub->rim_light_exponent == doctest::Approx(8.0f));
    CHECK(grub->rim_light_boost == doctest::Approx(6.0f));
}

TEST_CASE("VMT parses Refract shader, $detail, $halflambert, and $envmapfresnel parameters") {
    constexpr std::string_view k_refract_vmt = R"(
"Refract"
{
    "$normalmap" "effects/combine_binocoverlay_normal"
    "$detail" "detail/metal_detail_01"
    "$detailscale" "6.5"
    "$detailblendfactor" "0.75"
    "$detailblendmode" "2"
    "$halflambert" "1"
    "$envmapfresnel" "1"
    "$envmapfresnelminmaxexp" "[0.15 0.95 4.0]"
}
)";
    auto mat = slw::formats::parse_vmt_raw(k_refract_vmt, "materials/effects/test_refract.vmt");
    REQUIRE(mat.has_value());
    CHECK(mat->shader == slw::formats::ShaderKind::Refract);
    CHECK(mat->detail_texture == "materials/detail/metal_detail_01.vtf");
    CHECK(mat->detail_scale == doctest::Approx(6.5f));
    CHECK(mat->detail_blend_factor == doctest::Approx(0.75f));
    CHECK(mat->detail_blend_mode == 2);
    CHECK(mat->half_lambert == true);
    CHECK(mat->env_map_fresnel == true);
    CHECK(mat->env_map_fresnel_minmax_exp.x == doctest::Approx(0.15f));
    CHECK(mat->env_map_fresnel_minmax_exp.y == doctest::Approx(0.95f));
    CHECK(mat->env_map_fresnel_minmax_exp.z == doctest::Approx(4.0f));
}

TEST_CASE("Entity parser extracts color_correction and env_projectedtexture (respects STARTON spawnflag)") {
    constexpr std::string_view k_ent_text = R"(
{
"classname" "color_correction"
"targetname" "cc_outdoor"
"filename" "materials/correction/outdoor.raw"
"origin" "10 20 30"
"minfalloff" "100"
"maxfalloff" "500"
"maxweight" "0.8"
"startdisabled" "0"
}
{
"classname" "env_projectedtexture"
"targetname" "pt_off"
"origin" "0 0 128"
"angles" "45 90 0"
"lightfov" "60"
"farz" "1024"
"lightcolor" "255 128 64 200"
"texturename" "effects/flashlight001"
"enableshadows" "0"
"lightworld" "1"
"spawnflags" "0"
}
{
"classname" "env_projectedtexture"
"targetname" "pt_on"
"origin" "0 0 64"
"spawnflags" "1"
}
)";
    auto list = slw::formats::parse_entity_lump(k_ent_text);
    REQUIRE(list.has_value());

    const auto ccs = slw::formats::extract_color_corrections(*list);
    REQUIRE(ccs.size() == 1u);
    CHECK(ccs[0].target_name == "cc_outdoor");
    CHECK(ccs[0].filename == "materials/correction/outdoor.raw");
    CHECK(ccs[0].min_falloff == doctest::Approx(100.0f));
    CHECK(ccs[0].max_falloff == doctest::Approx(500.0f));
    CHECK(ccs[0].max_weight == doctest::Approx(0.8f));
    CHECK(ccs[0].start_disabled == false);

    const auto pts = slw::formats::extract_projected_textures(*list);
    REQUIRE(pts.size() == 2u);
    CHECK(pts[0].target_name == "pt_off");
    CHECK(pts[0].starts_on == false);
    CHECK(pts[0].enable_shadows == false);
    CHECK(pts[0].light_fov == doctest::Approx(60.0f));
    CHECK(pts[0].far_z == doctest::Approx(1024.0f));
    CHECK(pts[0].texture_name == "effects/flashlight001");
    CHECK(pts[1].target_name == "pt_on");
    CHECK(pts[1].starts_on == true);
    CHECK(pts[1].enable_shadows == true);
}

TEST_CASE("VMT parses Eyes, EyeRefract, and Teeth shader parameters") {
    constexpr std::string_view k_eyes_vmt = R"(
"eyes"
{
    "$basetexture" "models/Alyx/eyeball_l"
    "$iris" "models/alyx/pupil_l"
    "$halflambert" 1
}
)";
    auto eyes = slw::formats::parse_vmt_raw(k_eyes_vmt, "materials/models/alyx/eyeball_l.vmt");
    REQUIRE(eyes.has_value());
    CHECK(eyes->shader == slw::formats::ShaderKind::Eyes);
    CHECK(!eyes->used_fallback);
    CHECK(eyes->base_texture == "materials/models/alyx/eyeball_l.vtf");
    CHECK(eyes->iris_texture == "materials/models/alyx/pupil_l.vtf");
    CHECK(eyes->half_lambert == true);

    constexpr std::string_view k_eye_refract_vmt = R"(
"EyeRefract"
{
    "$Iris" "models/vortigaunt/new_vort_eye"
    "$AmbientOcclTexture" "Engine/eye-extra"
    "$Envmap" "Engine/eye-reflection-cubemap-"
    "$CorneaTexture" "Engine/eye-cornea"
    "$EyeballRadius" "3.25"
    "$AmbientOcclColor" "[0.3 0.3 0.3]"
    "$Dilation" ".75"
    "$ParallaxStrength" ".4"
    "$CorneaBumpStrength" "0.75"
    "$halflambert" "1"
    "$RaytraceSphere" "1"
    "$SphereTexkillCombo" "0"
    "Eyes_dx8"
    {
        "$basetexture" "models/vortigaunt/eyeball"
    }
}
)";
    auto er = slw::formats::parse_vmt_raw(k_eye_refract_vmt, "materials/models/vortigaunt/vort_eye.vmt");
    REQUIRE(er.has_value());
    CHECK(er->shader == slw::formats::ShaderKind::EyeRefract);
    CHECK(!er->used_fallback);
    CHECK(er->iris_texture == "materials/models/vortigaunt/new_vort_eye.vtf");
    CHECK(er->cornea_texture == "materials/engine/eye-cornea.vtf");
    CHECK(er->ambient_occl_texture == "materials/engine/eye-extra.vtf");
    CHECK(er->env_map == "Engine/eye-reflection-cubemap-");
    CHECK(er->eyeball_radius == doctest::Approx(3.25f));
    CHECK(er->ambient_occl_color.r == doctest::Approx(0.3f));
    CHECK(er->dilation == doctest::Approx(0.75f));
    CHECK(er->parallax_strength == doctest::Approx(0.4f));
    CHECK(er->cornea_bump_strength == doctest::Approx(0.75f));
    CHECK(er->raytrace_sphere == true);
    CHECK(er->sphere_texkill == false);
    CHECK(er->base_texture.empty()); // DX8 fallback block must be ignored

    constexpr std::string_view k_teeth_vmt = R"(
"Teeth"
{
    "$basetexture" "models/alyx/fmouth"
    "$bumpmap" "models/alyx/alyx_teeth_normal"
    "$phongexponent" "100"
    "$halflambert" 1
}
)";
    auto teeth = slw::formats::parse_vmt_raw(k_teeth_vmt, "materials/models/alyx/fmouth.vmt");
    REQUIRE(teeth.has_value());
    CHECK(teeth->shader == slw::formats::ShaderKind::Teeth);
    CHECK(!teeth->used_fallback);
    CHECK(teeth->base_texture == "materials/models/alyx/fmouth.vtf");
    CHECK(teeth->bump_map == "materials/models/alyx/alyx_teeth_normal.vtf");
    CHECK(teeth->phong_exponent == doctest::Approx(100.0f));
    CHECK(teeth->half_lambert == true);
}

TEST_CASE("Optional real HL2 MDL eyeball and mouth metadata parsing" * doctest::test_suite("integration")) {
    auto hl2_dir = slw::vfs::find_hl2_game_dir();
    if (!hl2_dir) return;

    slw::vfs::FileSystem vfs;
    REQUIRE(vfs.mount_game_directory(*hl2_dir).has_value());

    // G-Man: 2 eyeballs, 1 mouth, 2 eyeball meshes
    if (auto gman = slw::formats::load_static_model_from_vfs(vfs, "models/gman.mdl")) {
        REQUIRE(gman->eyeballs.size() == 2u);
        REQUIRE(gman->mouths.size() == 1u);
        CHECK(gman->eyeballs[0].bone >= 0);
        CHECK(gman->eyeballs[0].radius == doctest::Approx(0.5f));
        CHECK(gman->eyeballs[0].iris_scale == doctest::Approx(1.5873f).epsilon(0.01));
        CHECK(gman->eyeballs[0].forward_model.y == doctest::Approx(-1.0f).epsilon(0.05));
        CHECK(gman->eyeballs[0].up_model.z == doctest::Approx(1.0f).epsilon(0.05));
        CHECK(gman->eyeballs[0].org_model.z > 55.0f);
        CHECK(gman->mouths[0].bone >= 0);
        int eyeball_mesh_count = 0;
        for (const auto& m : gman->meshes) {
            if (m.eyeball_index >= 0) eyeball_mesh_count += 1;
        }
        CHECK(eyeball_mesh_count == 2);
    }

    // Dr. Breen (MDL v44): forward_model must be oriented outward (not inverted)
    if (auto breen = slw::formats::load_static_model_from_vfs(vfs, "models/breen.mdl")) {
        REQUIRE(breen->eyeballs.size() == 2u);
        CHECK(breen->eyeballs[0].forward_model.y < -0.5f);
        CHECK(breen->eyeballs[1].forward_model.y < -0.5f);
        CHECK(breen->mouths.size() == 1u);
    }

    // Vortigaunt: 4 EyeRefract eyeballs
    if (auto vort = slw::formats::load_static_model_from_vfs(vfs, "models/vortigaunt.mdl")) {
        REQUIRE(vort->eyeballs.size() == 4u);
        CHECK(vort->eyeballs[0].radius == doctest::Approx(3.3f).epsilon(0.05));
        int eyeball_mesh_count = 0;
        for (const auto& m : vort->meshes) {
            if (m.eyeball_index >= 0) eyeball_mesh_count += 1;
        }
        CHECK(eyeball_mesh_count == 4);
    }
}

TEST_CASE(
    "Synthetic EyeRefract/Teeth VMT Patch, NaN sanitization, MDL poseToBone inverse, and scene_cache v10 round-trip") {
    // 1. Patch override on EyeRefract + NaN sanitization
    TempDirGuard tmp("eye_patch_cache");
    write_text_file(tmp.path / "materials" / "eye_base.vmt", R"(
        "EyeRefract"
        {
            "$iris" "models/test/iris_base"
            "$eyeballradius" "1.0"
            "$dilation" "0.5"
        }
    )");
    write_text_file(tmp.path / "materials" / "eye_patched.vmt", R"(
        "Patch"
        {
            "include" "materials/eye_base.vmt"
            "replace"
            {
                "$dilation" "0.8"
            }
            "insert"
            {
                "$corneatexture" "engine/eye-cornea"
                "$parallaxstrength" "0.35"
            }
        }
    )");
    slw::vfs::FileSystem vfs;
    vfs.add_game_loose_dir(tmp.path);
    auto patched = slw::formats::load_and_resolve_vmt(vfs, "eye_patched");
    REQUIRE(patched.has_value());
    CHECK(patched->shader == slw::formats::ShaderKind::EyeRefract);
    CHECK(patched->was_patched);
    CHECK(patched->iris_texture == "materials/models/test/iris_base.vtf");
    CHECK(patched->cornea_texture == "materials/engine/eye-cornea.vtf");
    CHECK(patched->dilation == doctest::Approx(0.8f));
    CHECK(patched->parallax_strength == doctest::Approx(0.35f));

    auto nan_vmt = slw::formats::parse_vmt_raw(R"(
        "EyeRefract"
        {
            "$eyeballradius" "nan"
            "$dilation" "inf"
            "$parallaxstrength" "-nan"
            "$corneabumpstrength" "nan"
            "$ambientocclcolor" "[nan 0.5 inf]"
        }
    )");
    REQUIRE(nan_vmt.has_value());
    CHECK(nan_vmt->eyeball_radius == doctest::Approx(0.5f));
    CHECK(nan_vmt->dilation == doctest::Approx(0.5f));
    CHECK(nan_vmt->parallax_strength == doctest::Approx(0.25f));
    CHECK(nan_vmt->cornea_bump_strength == doctest::Approx(1.0f));
    CHECK(nan_vmt->ambient_occl_color.r == doctest::Approx(0.33f));
    CHECK(nan_vmt->ambient_occl_color.g == doctest::Approx(0.33f));
    CHECK(nan_vmt->ambient_occl_color.b == doctest::Approx(0.33f));

    // 2. Synthetic MDL+VVD+VTX eyeball/mouth builder (non-trivial 90-deg Z-rotated translated bone)
    auto build_synth_eye_mdl = [](int32_t version, int32_t mat_param, bool flip_raw_fwd, bool corrupt_offsets) {
        auto write_pod = [](std::vector<std::byte>& buf, size_t off, const auto& val) {
            REQUIRE(off + sizeof(val) <= buf.size());
            std::memcpy(buf.data() + off, &val, sizeof(val));
        };

        // MDL layout: header(312) + bone(216) + tex(64) + bp(16) + model(148) + mesh(116) + mouth(20) + eyeball(172) + str(32)
        constexpr size_t k_bone_off = 320;
        constexpr size_t k_tex_off = k_bone_off + 216;
        constexpr size_t k_bp_off = k_tex_off + 64;
        constexpr size_t k_model_off = k_bp_off + 16;
        constexpr size_t k_mesh_off = k_model_off + 148;
        constexpr size_t k_mouth_off = k_mesh_off + 116;
        constexpr size_t k_eye_off = k_mouth_off + 20;
        constexpr size_t k_str_off = k_eye_off + 172;
        std::vector<std::byte> mdl(k_str_off + 32, std::byte{ 0 });
        std::memcpy(mdl.data(), "IDST", 4);
        write_pod(mdl, 4, version);
        write_pod(mdl, 8, int32_t{ 1234 }); // checksum
        write_pod(mdl, 156, int32_t{ 1 });  // num_bones
        write_pod(mdl, 160, static_cast<int32_t>(k_bone_off));
        write_pod(mdl, 204, int32_t{ 1 });  // num_textures
        write_pod(mdl, 208, static_cast<int32_t>(k_tex_off));
        write_pod(mdl, 232, int32_t{ 1 });  // num_body_parts
        write_pod(mdl, 236, static_cast<int32_t>(k_bp_off));
        write_pod(mdl, 292, int32_t{ 1 });  // num_mouths
        write_pod(mdl, 296, corrupt_offsets ? int32_t{ 999999 } : static_cast<int32_t>(k_mouth_off));

        // Bone 0: world = Rz(+90 deg) * p + (10, 20, 30) => poseToBone = Rz(-90) * (p - (10,20,30))
        // row0 = (0, 1, 0, -20), row1 = (-1, 0, 0, 10), row2 = (0, 0, 1, -30)
        const float p2b[12] = { 0.0f, 1.0f, 0.0f, -20.0f, -1.0f, 0.0f, 0.0f, 10.0f, 0.0f, 0.0f, 1.0f, -30.0f };
        for (size_t i = 0; i < 12; ++i)
            write_pod(mdl, k_bone_off + 96 + i * 4, p2b[i]);

        // Bodypart 0 -> Model 0
        write_pod(mdl, k_bp_off + 4, int32_t{ 1 });
        write_pod(mdl, k_bp_off + 8, int32_t{ 1 });
        write_pod(mdl, k_bp_off + 12, static_cast<int32_t>(k_model_off - k_bp_off));
        write_pod(mdl, k_model_off + 72, int32_t{ 1 }); // num_meshes
        write_pod(mdl, k_model_off + 76, static_cast<int32_t>(k_mesh_off - k_model_off));
        write_pod(mdl, k_model_off + 100, int32_t{ 1 }); // num_eyeballs
        write_pod(mdl, k_model_off + 104,
                  corrupt_offsets ? int32_t{ 999999 } : static_cast<int32_t>(k_eye_off - k_model_off));

        // Mesh 0 (materialtype=1 eyeball, materialparam=mat_param)
        write_pod(mdl, k_mesh_off + 0, int32_t{ 0 });
        write_pod(mdl, k_mesh_off + 12, int32_t{ 0 });
        write_pod(mdl, k_mesh_off + 24, int32_t{ 1 });
        write_pod(mdl, k_mesh_off + 28, mat_param);

        // Mouth 0: bone=0, fwd_bone=(0,1,0) -> model_fwd=(-1,0,0)
        write_pod(mdl, k_mouth_off + 0, int32_t{ 0 });
        write_pod(mdl, k_mouth_off + 4, 0.0f);
        write_pod(mdl, k_mouth_off + 8, 1.0f);
        write_pod(mdl, k_mouth_off + 12, 0.0f);
        write_pod(mdl, k_mouth_off + 16, int32_t{ 5 });

        // Eyeball 0: bone=0, p_model=(12, 17, 35) => p_bone = poseToBone * (12,17,35) = (-3, -2, 5)
        // up_bone=(0,0,1) -> model_up=(0,0,1); fwd_bone=(1,0,0) -> model_fwd=(0,-1,0) (or negated if flip_raw_fwd)
        write_pod(mdl, k_eye_off + 4, int32_t{ 0 });
        write_pod(mdl, k_eye_off + 8, -3.0f);
        write_pod(mdl, k_eye_off + 12, -2.0f);
        write_pod(mdl, k_eye_off + 16, 5.0f);
        write_pod(mdl, k_eye_off + 24, 0.75f);
        write_pod(mdl, k_eye_off + 28, 0.0f);
        write_pod(mdl, k_eye_off + 32, 0.0f);
        write_pod(mdl, k_eye_off + 36, 1.0f);
        const float raw_fx = flip_raw_fwd ? -1.0f : 1.0f;
        write_pod(mdl, k_eye_off + 40, raw_fx);
        write_pod(mdl, k_eye_off + 44, 0.0f);
        write_pod(mdl, k_eye_off + 48, 0.0f);
        write_pod(mdl, k_eye_off + 60, 1.5f);

        // VVD with 3 vertices whose normals face (0, -1, 0)
        std::vector<std::byte> vvd(64 + 3 * 48, std::byte{ 0 });
        std::memcpy(vvd.data(), "IDSV", 4);
        write_pod(vvd, 4, int32_t{ 4 });
        write_pod(vvd, 8, int32_t{ 1234 });
        write_pod(vvd, 16, int32_t{ 3 });
        write_pod(vvd, 56, int32_t{ 64 });
        const float pos[3][3] = { { 11.0f, 16.0f, 35.0f }, { 13.0f, 16.0f, 35.0f }, { 12.0f, 16.0f, 36.0f } };
        for (size_t i = 0; i < 3; ++i) {
            const size_t vo = 64 + i * 48;
            write_pod(vvd, vo + 16, pos[i][0]);
            write_pod(vvd, vo + 20, pos[i][1]);
            write_pod(vvd, vo + 24, pos[i][2]);
            write_pod(vvd, vo + 28, 0.0f);
            write_pod(vvd, vo + 32, -1.0f);
            write_pod(vvd, vo + 36, 0.0f);
        }

        // VTX v7 minimal single trilist
        constexpr size_t k_vtx_bp = 36;
        constexpr size_t k_vtx_m = k_vtx_bp + 8;
        constexpr size_t k_vtx_l = k_vtx_m + 8;
        constexpr size_t k_vtx_me = k_vtx_l + 12;
        constexpr size_t k_vtx_sg = k_vtx_me + 9;
        constexpr size_t k_vtx_st = k_vtx_sg + 25;
        constexpr size_t k_vtx_v = k_vtx_st + 27;
        constexpr size_t k_vtx_i = k_vtx_v + 27;
        std::vector<std::byte> vtx(k_vtx_i + 6, std::byte{ 0 });
        write_pod(vtx, 0, int32_t{ 7 });
        write_pod(vtx, 16, int32_t{ 1234 });
        write_pod(vtx, 28, int32_t{ 1 });
        write_pod(vtx, 32, static_cast<int32_t>(k_vtx_bp));
        write_pod(vtx, k_vtx_bp + 0, int32_t{ 1 });
        write_pod(vtx, k_vtx_bp + 4, static_cast<int32_t>(k_vtx_m - k_vtx_bp));
        write_pod(vtx, k_vtx_m + 0, int32_t{ 1 });
        write_pod(vtx, k_vtx_m + 4, static_cast<int32_t>(k_vtx_l - k_vtx_m));
        write_pod(vtx, k_vtx_l + 0, int32_t{ 1 });
        write_pod(vtx, k_vtx_l + 4, static_cast<int32_t>(k_vtx_me - k_vtx_l));
        write_pod(vtx, k_vtx_me + 0, int32_t{ 1 });
        write_pod(vtx, k_vtx_me + 4, static_cast<int32_t>(k_vtx_sg - k_vtx_me));
        write_pod(vtx, k_vtx_sg + 0, int32_t{ 3 });
        write_pod(vtx, k_vtx_sg + 4, static_cast<int32_t>(k_vtx_v - k_vtx_sg));
        write_pod(vtx, k_vtx_sg + 8, int32_t{ 3 });
        write_pod(vtx, k_vtx_sg + 12, static_cast<int32_t>(k_vtx_i - k_vtx_sg));
        write_pod(vtx, k_vtx_sg + 16, int32_t{ 1 });
        write_pod(vtx, k_vtx_sg + 20, static_cast<int32_t>(k_vtx_st - k_vtx_sg));
        write_pod(vtx, k_vtx_st + 0, int32_t{ 3 });
        vtx[k_vtx_st + 18] = std::byte{ 0x01 }; // STRIP_IS_TRILIST
        for (uint16_t k = 0; k < 3; ++k) {
            write_pod(vtx, k_vtx_v + static_cast<size_t>(k) * 9 + 4, k);
            write_pod(vtx, k_vtx_i + static_cast<size_t>(k) * 2, k);
        }

        return slw::formats::parse_static_model("models/synth.mdl", mdl, vvd, vtx);
    };

    // v44 negated forward (raw=(1,0,0) -> model=(0,+1,0)) flips to match outward normal (0, -1, 0)
    auto m_v44 = build_synth_eye_mdl(44, 0, false, false);
    REQUIRE(m_v44.has_value());
    REQUIRE(m_v44->eyeballs.size() == 1u);
    REQUIRE(m_v44->mouths.size() == 1u);
    REQUIRE(m_v44->meshes.size() == 1u);
    CHECK(m_v44->meshes[0].eyeball_index == 0);
    CHECK(m_v44->eyeballs[0].org_model.x == doctest::Approx(12.0f));
    CHECK(m_v44->eyeballs[0].org_model.y == doctest::Approx(17.0f));
    CHECK(m_v44->eyeballs[0].org_model.z == doctest::Approx(35.0f));
    CHECK(m_v44->eyeballs[0].forward_model.y == doctest::Approx(-1.0f));
    CHECK(m_v44->eyeballs[0].up_model.z == doctest::Approx(1.0f));
    CHECK(m_v44->mouths[0].forward_model.x == doctest::Approx(-1.0f));

    // v48 does NOT flip raw forward (raw=(1,0,0) -> model=(0,+1,0) stays +1)
    auto m_v48 = build_synth_eye_mdl(48, 0, false, false);
    REQUIRE(m_v48.has_value());
    CHECK(m_v48->eyeballs[0].forward_model.y == doctest::Approx(1.0f));

    // Out-of-range mat_param leaves eyeball_index = -1; corrupt offsets safely ignored
    auto m_bad_param = build_synth_eye_mdl(48, 99, false, false);
    REQUIRE(m_bad_param.has_value());
    CHECK(m_bad_param->meshes[0].eyeball_index == -1);
    auto m_corrupt = build_synth_eye_mdl(48, 0, false, true);
    REQUIRE(m_corrupt.has_value());
    CHECK(m_corrupt->eyeballs.empty());
    CHECK(m_corrupt->mouths.empty());

    // 3. scene_cache v10 round-trip for new SceneMaterial & PropBatch fields
    slw::scene::WorldScene src{};
    src.map_name = "synth_eye_cache";
    src.lightmap_atlas.width = 4;
    src.lightmap_atlas.height = 4;
    slw::scene::SceneMaterial sm{};
    sm.vmt_path = "materials/test/eye.vmt";
    sm.shader = slw::formats::ShaderKind::EyeRefract;
    sm.iris_texture_idx = 3u;
    sm.cornea_texture_idx = 4u;
    sm.ambient_occl_texture_idx = 5u;
    sm.ambient_occl_color = glm::vec3(0.25f, 0.35f, 0.45f);
    sm.eyeball_radius = 2.5f;
    sm.dilation = 0.72f;
    sm.parallax_strength = 0.41f;
    sm.cornea_bump_strength = 0.85f;
    sm.raytrace_sphere = true;
    sm.sphere_texkill = false;
    src.materials.push_back(sm);

    slw::scene::PropBatch pb{};
    pb.has_eyeball_meta = true;
    pb.eye_bone_index = 6;
    pb.eye_origin_local = glm::vec3(1.0f, -2.0f, 3.0f);
    pb.eye_up_local = glm::vec3(0.0f, 0.0f, 1.0f);
    pb.eye_forward_local = glm::vec3(0.0f, -1.0f, 0.0f);
    pb.eye_radius = 2.5f;
    pb.eye_iris_scale = 1.4f;
    src.prop_batches.push_back(pb);

    const auto cache_file = tmp.path / "synth_eye.slwcache";
    REQUIRE(slw::scene::save_scene_cache(cache_file, src, 0xCAFEBABEull).has_value());
    auto loaded = slw::scene::load_scene_cache(cache_file, 0xCAFEBABEull);
    REQUIRE(loaded.has_value());
    REQUIRE(loaded->materials.size() == 1u);
    REQUIRE(loaded->prop_batches.size() == 1u);
    const auto& lm = loaded->materials[0];
    CHECK(lm.shader == slw::formats::ShaderKind::EyeRefract);
    CHECK(lm.iris_texture_idx == 3u);
    CHECK(lm.cornea_texture_idx == 4u);
    CHECK(lm.ambient_occl_texture_idx == 5u);
    CHECK(lm.ambient_occl_color.g == doctest::Approx(0.35f));
    CHECK(lm.eyeball_radius == doctest::Approx(2.5f));
    CHECK(lm.dilation == doctest::Approx(0.72f));
    CHECK(lm.parallax_strength == doctest::Approx(0.41f));
    CHECK(lm.cornea_bump_strength == doctest::Approx(0.85f));
    CHECK(lm.raytrace_sphere == true);
    CHECK(lm.sphere_texkill == false);
    const auto& lp = loaded->prop_batches[0];
    CHECK(lp.has_eyeball_meta == true);
    CHECK(lp.eye_bone_index == 6);
    CHECK(lp.eye_origin_local.y == doctest::Approx(-2.0f));
    CHECK(lp.eye_forward_local.y == doctest::Approx(-1.0f));
    CHECK(lp.eye_radius == doctest::Approx(2.5f));
    CHECK(lp.eye_iris_scale == doctest::Approx(1.4f));
}

TEST_CASE("VMT parses Black Mesa shaders: Lightmapped_4WayBlend, DecalModulate, LightmappedReflective, SolidEnergy") {
    // 1. 4-layer Lightmapped_4WayBlend with $BASENORMALMAP2..4, scalar and 2-component $textureN_uvscale, $ssbump, $color2
    constexpr std::string_view k_4way_vmt = R"(
"Lightmapped_4WayBlend"
{
    "$basetexture" "xen/terrain_rock01"
    "$basetexture2" "xen/terrain_moss01"
    "$basetexture3" "xen/terrain_crystal01"
    "$basetexture4" "xen/terrain_dirt01"
    "$bumpmap" "xen/terrain_rock01_ssbump"
    "$BASENORMALMAP2" "xen/terrain_moss01_ssbump"
    "$BASENORMALMAP3" "xen/terrain_crystal01_ssbump"
    "$BASENORMALMAP4" "xen/terrain_dirt01_ssbump"
    "$texture2_uvscale" "[2.0 1.5]"
    "$texture3_uvscale" "0.5"
    "$ssbump" "1"
    "$color2" "[3.2 3.2 3.2]"
}
)";
    auto mat4 = slw::formats::parse_vmt_raw(k_4way_vmt, "materials/xen/blend_4way.vmt");
    REQUIRE(mat4.has_value());
    CHECK(mat4->shader == slw::formats::ShaderKind::Lightmapped4WayBlend);
    CHECK(slw::formats::shader_kind_name(mat4->shader) == "Lightmapped4WayBlend");
    CHECK(mat4->used_fallback == false);
    CHECK(mat4->base_texture == "materials/xen/terrain_rock01.vtf");
    CHECK(mat4->base_texture2 == "materials/xen/terrain_moss01.vtf");
    CHECK(mat4->base_texture3 == "materials/xen/terrain_crystal01.vtf");
    CHECK(mat4->base_texture4 == "materials/xen/terrain_dirt01.vtf");
    CHECK(mat4->bump_map == "materials/xen/terrain_rock01_ssbump.vtf");
    CHECK(mat4->bump_map2 == "materials/xen/terrain_moss01_ssbump.vtf");
    CHECK(mat4->bump_map3 == "materials/xen/terrain_crystal01_ssbump.vtf");
    CHECK(mat4->bump_map4 == "materials/xen/terrain_dirt01_ssbump.vtf");
    CHECK(mat4->layer_uv_scale[0].x == doctest::Approx(1.0f));
    CHECK(mat4->layer_uv_scale[0].y == doctest::Approx(1.0f));
    CHECK(mat4->layer_uv_scale[1].x == doctest::Approx(2.0f));
    CHECK(mat4->layer_uv_scale[1].y == doctest::Approx(1.5f));
    CHECK(mat4->layer_uv_scale[2].x == doctest::Approx(0.5f));
    CHECK(mat4->layer_uv_scale[2].y == doctest::Approx(0.5f));
    CHECK(mat4->layer_uv_scale[3].x == doctest::Approx(1.0f));
    CHECK(mat4->layer_uv_scale[3].y == doctest::Approx(1.0f));
    CHECK(mat4->ss_bump == true);
    CHECK(mat4->color.r == doctest::Approx(3.2f));
    CHECK(mat4->color.g == doctest::Approx(3.2f));
    CHECK(mat4->color.b == doctest::Approx(3.2f));

    // 2. 3-layer Lightmapped_4WayBlend omitting $basetexture4
    constexpr std::string_view k_3way_vmt = R"(
"Lightmapped_4WayBlend"
{
    "$basetexture" "xen/layer1"
    "$basetexture2" "xen/layer2"
    "$basetexture3" "xen/layer3"
}
)";
    auto mat3 = slw::formats::parse_vmt_raw(k_3way_vmt, "materials/xen/blend_3way.vmt");
    REQUIRE(mat3.has_value());
    CHECK(mat3->shader == slw::formats::ShaderKind::Lightmapped4WayBlend);
    CHECK(mat3->used_fallback == false);
    CHECK(mat3->base_texture3 == "materials/xen/layer3.vtf");
    CHECK(mat3->base_texture4.empty());

    // 3. DecalModulate
    constexpr std::string_view k_decal_vmt = R"(
"DecalModulate"
{
    "$basetexture" "decals/scorch01"
}
)";
    auto decal = slw::formats::parse_vmt_raw(k_decal_vmt, "materials/decals/scorch01.vmt");
    REQUIRE(decal.has_value());
    CHECK(decal->shader == slw::formats::ShaderKind::DecalModulate);
    CHECK(slw::formats::shader_kind_name(decal->shader) == "DecalModulate");
    CHECK(decal->used_fallback == false);
    CHECK(decal->mod2x == true);
    CHECK(decal->base_texture == "materials/decals/scorch01.vtf");

    // 3b. Modulate (e.g. ep1_background01 cit_cloud003.vmt)
    constexpr std::string_view k_modulate_vmt = R"(
"Modulate"
{
    "$basetexture" "Models/props_combine/cit_cloud003"
    "$mod2x" "1"
    "$model" "1"
    "$nofog" "1"
    "$translucent" "1"
}
)";
    auto mod_mat = slw::formats::parse_vmt_raw(k_modulate_vmt, "materials/models/props_combine/cit_cloud003.vmt");
    REQUIRE(mod_mat.has_value());
    CHECK(mod_mat->shader == slw::formats::ShaderKind::DecalModulate);
    CHECK(mod_mat->used_fallback == false);
    CHECK(mod_mat->mod2x == true);
    CHECK(mod_mat->no_fog == true);
    CHECK(mod_mat->translucent == true);
    CHECK(mod_mat->base_texture == "materials/models/props_combine/cit_cloud003.vtf");

    // 4. LightmappedReflective
    constexpr std::string_view k_refl_vmt = R"(
"LightmappedReflective"
{
    "$normalmap" "glass/reflective_normal"
    "$envmapmask" "glass/reflective_mask"
    "$reflecttint" "[0.8 0.9 1.0]"
    "$reflectamount" "0.65"
    "$fresnelpower" "3.5"
    "$minreflectivity" "0.05"
    "$maxreflectivity" "0.85"
    "$translucent" "1"
}
)";
    auto refl = slw::formats::parse_vmt_raw(k_refl_vmt, "materials/glass/reflective.vmt");
    REQUIRE(refl.has_value());
    CHECK(refl->shader == slw::formats::ShaderKind::LightmappedReflective);
    CHECK(slw::formats::shader_kind_name(refl->shader) == "LightmappedReflective");
    CHECK(refl->used_fallback == false);
    CHECK(refl->normal_map == "materials/glass/reflective_normal.vtf");
    CHECK(refl->env_map_mask == "materials/glass/reflective_mask.vtf");
    CHECK(refl->water_reflect_tint.r == doctest::Approx(0.8f));
    CHECK(refl->water_reflect_tint.g == doctest::Approx(0.9f));
    CHECK(refl->water_reflect_tint.b == doctest::Approx(1.0f));
    CHECK(refl->water_reflect_amount == doctest::Approx(0.65f));
    CHECK(refl->fresnel_power == doctest::Approx(3.5f));
    CHECK(refl->min_reflectivity == doctest::Approx(0.05f));
    CHECK(refl->max_reflectivity == doctest::Approx(0.85f));
    CHECK(refl->translucent == true);

    // 5. SolidEnergy
    constexpr std::string_view k_energy_vmt = R"(
"SolidEnergy"
{
    "$basetexture" "effects/energy_field"
    "$flowmap" "effects/energy_flow"
    "$flow_color" "[.75 .025 .025]"
    "$additive" 1
    "$translucent" 1
    "$nocull" 1
    "Proxies"
    {
        "TextureScroll"
        {
            "texturescrollvar" "$basetexturetransform"
            "texturescrollrate" "0.5"
            "texturescrollangle" "90"
        }
    }
}
)";
    auto energy = slw::formats::parse_vmt_raw(k_energy_vmt, "materials/effects/energy_field.vmt");
    REQUIRE(energy.has_value());
    CHECK(energy->shader == slw::formats::ShaderKind::SolidEnergy);
    CHECK(slw::formats::shader_kind_name(energy->shader) == "SolidEnergy");
    CHECK(energy->used_fallback == false);
    CHECK(energy->base_texture == "materials/effects/energy_field.vtf");
    CHECK(energy->flow_map == "materials/effects/energy_flow.vtf");
    CHECK(energy->flow_color.r == doctest::Approx(0.75f));
    CHECK(energy->flow_color.g == doctest::Approx(0.025f));
    CHECK(energy->flow_color.b == doctest::Approx(0.025f));
    CHECK(energy->additive == true);
    CHECK(energy->translucent == true);
    CHECK(energy->no_cull == true);
    CHECK(energy->base_tex_scroll.x == doctest::Approx(0.0f).epsilon(0.001));
    CHECK(energy->base_tex_scroll.y == doctest::Approx(0.5f).epsilon(0.001));
}

TEST_CASE("Xen socket variants resolve the shipped exponent texture only when the authored path is missing") {
    TempDirGuard tmp("xen_socket");
    constexpr std::string_view k_authored = "materials/models/props_xen/power_socket_emissive.vtf";
    constexpr std::string_view k_shipped = "materials/models/props_xen/xen_power_socket_emissive.vtf";
    constexpr std::string_view k_material = R"(
        "VertexLitGeneric" { "$phongexponenttexture" "models/props_xen/power_socket_emissive" }
    )";
    const auto dir = tmp.path / "materials/models/props_xen";
    write_text_file(dir / "xen_power_socket_on.vmt", k_material);
    write_text_file(dir / "xen_power_socket_error.vmt", k_material);
    write_text_file(dir / "other.vmt", k_material);

    SUBCASE("both socket variants use the installed texture") {
        write_text_file(tmp.path / k_shipped, "shipped");
        slw::vfs::FileSystem vfs;
        vfs.add_game_loose_dir(tmp.path);
        for (const auto* name : { "models/props_xen/xen_power_socket_on", "models/props_xen/xen_power_socket_error" }) {
            auto mat = slw::formats::load_and_resolve_vmt(vfs, name);
            REQUIRE(mat.has_value());
            CHECK(mat->phong_exponent_texture == k_shipped);
        }
        auto other = slw::formats::load_and_resolve_vmt(vfs, "models/props_xen/other");
        REQUIRE(other.has_value());
        CHECK(other->phong_exponent_texture == k_authored);
    }
    SUBCASE("an existing authored path wins") {
        write_text_file(tmp.path / k_shipped, "shipped");
        write_text_file(tmp.path / k_authored, "override");
        slw::vfs::FileSystem vfs;
        vfs.add_game_loose_dir(tmp.path);
        auto mat = slw::formats::load_and_resolve_vmt(vfs, "models/props_xen/xen_power_socket_on");
        REQUIRE(mat.has_value());
        CHECK(mat->phong_exponent_texture == k_authored);
    }
    SUBCASE("keep the original diagnostic path when neither exists") {
        slw::vfs::FileSystem vfs;
        vfs.add_game_loose_dir(tmp.path);
        auto mat = slw::formats::load_and_resolve_vmt(vfs, "models/props_xen/xen_power_socket_error");
        REQUIRE(mat.has_value());
        CHECK(mat->phong_exponent_texture == k_authored);
    }
}

TEST_CASE("VMT AnimatedTexture basetexture and LinearRamp+TextureTransform proxies") {
    const std::string rp_slime_vmt = R"(
        "UnlitTwoTexture"
        {
            "$basetexture" "liquids/Toxic_Slime_Anim"
            "$texture2" "liquids/Toxic_Slime_Base"
            "$tex2offset" "[0 0]"
            "Proxies"
            {
                "LinearRamp"
                {
                    "resultVar" "$tex2offset[0]"
                    "rate" "0.001"
                }
                "LinearRamp"
                {
                    "resultVar" "$tex2offset[1]"
                    "rate" "-0.01"
                }
                "TextureTransform"
                {
                    "translateVar" "$tex2offset"
                    "resultVar" "$texture2transform"
                }
                "AnimatedTexture"
                {
                    "animatedtexturevar" "$basetexture"
                    "animatedtextureframenumvar" "$frame"
                    "animatedtextureframerate" "8"
                }
            }
        }
    )";
    auto slime = slw::formats::parse_vmt_raw(rp_slime_vmt, "materials/liquids/rp_model_slime.vmt");
    REQUIRE(slime.has_value());
    CHECK(slime->shader == slw::formats::ShaderKind::UnlitTwoTexture);
    CHECK(slime->base_tex_fps == doctest::Approx(8.0f));
    CHECK(slime->tex2_scroll.x == doctest::Approx(0.001f).epsilon(0.0001));
    CHECK(slime->tex2_scroll.y == doctest::Approx(-0.01f).epsilon(0.0001));

    const std::string partial_ramp_vmt = R"(
        "UnlitGeneric"
        {
            "$basetexture" "liquids/toxic_flow"
            "Proxies"
            {
                "LinearRamp"
                {
                    "resultVar" "$offset[1]"
                    "rate" "0.05"
                }
                "TextureTransform"
                {
                    "translateVar" "$offset"
                    "resultVar" "$basetexturetransform"
                }
            }
        }
    )";
    auto partial = slw::formats::parse_vmt_raw(partial_ramp_vmt, "materials/liquids/partial.vmt");
    REQUIRE(partial.has_value());
    CHECK(partial->base_tex_scroll.x == doctest::Approx(0.0f));
    CHECK(partial->base_tex_scroll.y == doctest::Approx(0.05f).epsilon(0.0001));

    const std::string invalid_proxy_vmt = R"(
        "UnlitGeneric"
        {
            "$basetexture" "liquids/toxic_bad"
            "Proxies"
            {
                "TextureTransform"
                {
                    "translateVar" "$missing"
                    "resultVar" "$basetexturetransform"
                }
                "AnimatedTexture"
                {
                    "animatedtexturevar" "$basetexture"
                    "animatedtextureframerate" "-5.0"
                }
            }
        }
    )";
    auto invalid = slw::formats::parse_vmt_raw(invalid_proxy_vmt, "materials/liquids/bad.vmt");
    REQUIRE(invalid.has_value());
    CHECK(invalid->base_tex_fps == doctest::Approx(0.0f));
    CHECK(invalid->base_tex_scroll.x == doctest::Approx(0.0f));
    CHECK(invalid->base_tex_scroll.y == doctest::Approx(0.0f));

    const std::string precedence_vmt = R"(
        "UnlitTwoTexture"
        {
            "$basetexture" "liquids/a"
            "$texture2" "liquids/b"
            "Proxies"
            {
                "LinearRamp"
                {
                    "resultVar" "$tex2offset[1]"
                    "rate" "-0.01"
                }
                "TextureTransform"
                {
                    "translateVar" "$tex2offset"
                    "resultVar" "$texture2transform"
                }
                "TextureScroll"
                {
                    "texturescrollvar" "$texture2transform"
                    "texturescrollrate" "0.5"
                    "texturescrollangle" "0"
                }
            }
        }
    )";
    auto prec = slw::formats::parse_vmt_raw(precedence_vmt, "materials/liquids/prec.vmt");
    REQUIRE(prec.has_value());
    CHECK(prec->tex2_scroll.x == doctest::Approx(0.5f).epsilon(0.001));
    CHECK(prec->tex2_scroll.y == doctest::Approx(0.0f).epsilon(0.001));
}

TEST_CASE("VMT parses SpriteCard shader, $overbrightfactor, and $addself with clamping") {
    constexpr std::string_view k_spritecard_vmt = R"(
        "SpriteCard"
        {
            "$basetexture" "particle/fire"
            "$overbrightfactor" "2.5"
            "$addself" "0.6"
            "$translucent" "1"
        }
    )";
    auto mat = slw::formats::parse_vmt_raw(k_spritecard_vmt, "materials/particle/fire.vmt");
    REQUIRE(mat.has_value());
    CHECK(mat->shader == slw::formats::ShaderKind::SpriteCard);
    CHECK(slw::formats::shader_kind_name(mat->shader) == "SpriteCard");
    CHECK(!mat->used_fallback);
    CHECK(mat->base_texture == "materials/particle/fire.vtf");
    CHECK(mat->translucent == true);
    CHECK(mat->overbright_factor == doctest::Approx(2.5f));
    CHECK(mat->add_self == doctest::Approx(0.6f));

    // Defaults when omitted
    constexpr std::string_view k_defaults_vmt = R"(
        "SpriteCard"
        {
            "$basetexture" "particle/smoke"
        }
    )";
    auto def_mat = slw::formats::parse_vmt_raw(k_defaults_vmt, "materials/particle/smoke.vmt");
    REQUIRE(def_mat.has_value());
    CHECK(def_mat->shader == slw::formats::ShaderKind::SpriteCard);
    CHECK(def_mat->overbright_factor == doctest::Approx(1.0f));
    CHECK(def_mat->add_self == doctest::Approx(0.0f));

    // Negative values clamped to 0
    constexpr std::string_view k_neg_vmt = R"(
        "SpriteCard"
        {
            "$overbrightfactor" "-3.0"
            "$addself" "-0.5"
        }
    )";
    auto neg_mat = slw::formats::parse_vmt_raw(k_neg_vmt);
    REQUIRE(neg_mat.has_value());
    CHECK(neg_mat->overbright_factor == doctest::Approx(0.0f));
    CHECK(neg_mat->add_self == doctest::Approx(0.0f));

    // Out-of-range high values clamped to [0, 16] and [0, 1]
    constexpr std::string_view k_high_vmt = R"(
        "SpriteCard"
        {
            "$overbrightfactor" "42.0"
            "$addself" "2.5"
        }
    )";
    auto high_mat = slw::formats::parse_vmt_raw(k_high_vmt);
    REQUIRE(high_mat.has_value());
    CHECK(high_mat->overbright_factor == doctest::Approx(16.0f));
    CHECK(high_mat->add_self == doctest::Approx(1.0f));

    // NaN / Inf values sanitized to defaults
    constexpr std::string_view k_nan_vmt = R"(
        "SpriteCard"
        {
            "$overbrightfactor" "nan"
            "$addself" "inf"
        }
    )";
    auto nan_mat = slw::formats::parse_vmt_raw(k_nan_vmt);
    REQUIRE(nan_mat.has_value());
    CHECK(nan_mat->overbright_factor == doctest::Approx(1.0f));
    CHECK(nan_mat->add_self == doctest::Approx(0.0f));
}

TEST_CASE("VTF v7.3+ RSRC_SHEET sprite-sheet parsing (v0, v1, and malformed fallback)") {
    auto append_pod = [](std::vector<std::byte>& buf, const auto& val) {
        const size_t pos = buf.size();
        buf.resize(pos + sizeof(val));
        std::memcpy(buf.data() + pos, &val, sizeof(val));
    };

    auto build_vtf_with_sheet = [&](const std::vector<std::byte>& sheet_payload,
                                    uint32_t override_sheet_ofs = 0u) -> std::vector<std::byte> {
        const uint32_t header_size = 96u; // 80 + 2 resources * 8
        const uint16_t width = 2u;
        const uint16_t height = 2u;
        const std::vector<std::byte> pixels(width * height * 4u, std::byte{ 0xAA });
        const uint32_t sheet_ofs =
            (override_sheet_ofs != 0u) ? override_sheet_ofs : static_cast<uint32_t>(header_size + pixels.size());

        std::vector<std::byte> out(header_size, std::byte{ 0 });
        std::memcpy(out.data() + 0, "VTF\0", 4);
        const uint32_t major = 7u;
        const uint32_t minor = 3u;
        std::memcpy(out.data() + 4, &major, 4);
        std::memcpy(out.data() + 8, &minor, 4);
        std::memcpy(out.data() + 12, &header_size, 4);
        std::memcpy(out.data() + 16, &width, 2);
        std::memcpy(out.data() + 18, &height, 2);
        const uint32_t flags = slw::formats::k_vtf_srgb;
        std::memcpy(out.data() + 20, &flags, 4);
        const uint16_t frames = 1u;
        std::memcpy(out.data() + 24, &frames, 2);
        const int32_t hi_fmt = static_cast<int32_t>(slw::formats::VtfImageFormat::Rgba8888);
        std::memcpy(out.data() + 52, &hi_fmt, 4);
        out[56] = std::byte{ 1 };
        const int32_t lo_fmt = static_cast<int32_t>(slw::formats::VtfImageFormat::None);
        std::memcpy(out.data() + 57, &lo_fmt, 4);
        const uint16_t depth = 1u;
        std::memcpy(out.data() + 63, &depth, 2);

        const uint32_t num_res = 2u;
        std::memcpy(out.data() + 68, &num_res, 4);
        // Resource 0: high-res image (0x30, 0x00, 0x00)
        out[80] = std::byte{ 0x30 };
        std::memcpy(out.data() + 84, &header_size, 4);
        // Resource 1: RSRC_SHEET (0x10, 0x00, 0x00)
        out[88] = std::byte{ 0x10 };
        std::memcpy(out.data() + 92, &sheet_ofs, 4);

        out.insert(out.end(), pixels.begin(), pixels.end());
        if (override_sheet_ofs == 0u) {
            const uint32_t payload_size = static_cast<uint32_t>(sheet_payload.size());
            append_pod(out, payload_size);
            out.insert(out.end(), sheet_payload.begin(), sheet_payload.end());
        }
        return out;
    };

    // 1. Version 0 RSRC_SHEET (1 vec4 per frame)
    {
        std::vector<std::byte> sheet;
        append_pod(sheet, int32_t{ 0 }); // version 0
        append_pod(sheet, int32_t{ 2 }); // 2 sequences

        // Sequence 0: id=0, clamp=false, 2 frames
        append_pod(sheet, uint32_t{ 0 });
        append_pod(sheet, uint32_t{ 0 });
        append_pod(sheet, uint32_t{ 2 });
        append_pod(sheet, 1.5f);
        append_pod(sheet, 0.5f);
        append_pod(sheet, 0.0f);
        append_pod(sheet, 0.0f);
        append_pod(sheet, 0.5f);
        append_pod(sheet, 0.5f);
        append_pod(sheet, 1.0f);
        append_pod(sheet, 0.5f);
        append_pod(sheet, 0.0f);
        append_pod(sheet, 1.0f);
        append_pod(sheet, 0.5f);

        // Sequence 1: id=3, clamp=true, 1 frame
        append_pod(sheet, uint32_t{ 3 });
        append_pod(sheet, uint32_t{ 1 });
        append_pod(sheet, uint32_t{ 1 });
        append_pod(sheet, 0.25f);
        append_pod(sheet, 0.25f);
        append_pod(sheet, 0.0f);
        append_pod(sheet, 0.5f);
        append_pod(sheet, 0.5f);
        append_pod(sheet, 1.0f);

        auto vtf = build_vtf_with_sheet(sheet);
        auto parsed = slw::formats::parse_vtf(vtf);
        REQUIRE(parsed.has_value());
        REQUIRE(parsed->sheet_sequences.size() == 2u);

        CHECK(parsed->sheet_sequences[0].sequence_id == 0u);
        CHECK(parsed->sheet_sequences[0].clamp == false);
        REQUIRE(parsed->sheet_sequences[0].frames.size() == 2u);
        CHECK(parsed->sheet_sequences[0].frames[0].duration == doctest::Approx(0.5f));
        CHECK(parsed->sheet_sequences[0].frames[0].uv_min_max.x == doctest::Approx(0.0f));
        CHECK(parsed->sheet_sequences[0].frames[0].uv_min_max.y == doctest::Approx(0.0f));
        CHECK(parsed->sheet_sequences[0].frames[0].uv_min_max.z == doctest::Approx(0.5f));
        CHECK(parsed->sheet_sequences[0].frames[0].uv_min_max.w == doctest::Approx(0.5f));
        CHECK(parsed->sheet_sequences[0].frames[1].duration == doctest::Approx(1.0f));
        CHECK(parsed->sheet_sequences[0].frames[1].uv_min_max.x == doctest::Approx(0.5f));
        CHECK(parsed->sheet_sequences[0].frames[1].uv_min_max.z == doctest::Approx(1.0f));

        CHECK(parsed->sheet_sequences[1].sequence_id == 3u);
        CHECK(parsed->sheet_sequences[1].clamp == true);
        REQUIRE(parsed->sheet_sequences[1].frames.size() == 1u);
        CHECK(parsed->sheet_sequences[1].frames[0].duration == doctest::Approx(0.25f));
        CHECK(parsed->sheet_sequences[1].frames[0].uv_min_max.y == doctest::Approx(0.5f));
        CHECK(parsed->sheet_sequences[1].frames[0].uv_min_max.w == doctest::Approx(1.0f));
    }

    // 2. Version 1 RSRC_SHEET (4 vec4s per frame -> stores first vec4 in uv_min_max)
    {
        std::vector<std::byte> sheet;
        append_pod(sheet, int32_t{ 1 }); // version 1
        append_pod(sheet, int32_t{ 1 }); // 1 sequence
        append_pod(sheet, uint32_t{ 7 });
        append_pod(sheet, uint32_t{ 1 });
        append_pod(sheet, uint32_t{ 2 });
        append_pod(sheet, 2.0f);

        // Frame 0
        append_pod(sheet, 0.75f);
        append_pod(sheet, 0.1f);
        append_pod(sheet, 0.2f);
        append_pod(sheet, 0.3f);
        append_pod(sheet, 0.4f);
        for (int extra = 0; extra < 12; ++extra) {
            append_pod(sheet, 0.99f);
        }

        // Frame 1
        append_pod(sheet, 1.25f);
        append_pod(sheet, 0.5f);
        append_pod(sheet, 0.6f);
        append_pod(sheet, 0.7f);
        append_pod(sheet, 0.8f);
        for (int extra = 0; extra < 12; ++extra) {
            append_pod(sheet, 0.11f);
        }

        auto vtf = build_vtf_with_sheet(sheet);
        auto parsed = slw::formats::parse_vtf(vtf);
        REQUIRE(parsed.has_value());
        REQUIRE(parsed->sheet_sequences.size() == 1u);
        CHECK(parsed->sheet_sequences[0].sequence_id == 7u);
        CHECK(parsed->sheet_sequences[0].clamp == true);
        REQUIRE(parsed->sheet_sequences[0].frames.size() == 2u);
        CHECK(parsed->sheet_sequences[0].frames[0].duration == doctest::Approx(0.75f));
        CHECK(parsed->sheet_sequences[0].frames[0].uv_min_max.x == doctest::Approx(0.1f));
        CHECK(parsed->sheet_sequences[0].frames[0].uv_min_max.y == doctest::Approx(0.2f));
        CHECK(parsed->sheet_sequences[0].frames[0].uv_min_max.z == doctest::Approx(0.3f));
        CHECK(parsed->sheet_sequences[0].frames[0].uv_min_max.w == doctest::Approx(0.4f));
        CHECK(parsed->sheet_sequences[0].frames[1].duration == doctest::Approx(1.25f));
        CHECK(parsed->sheet_sequences[0].frames[1].uv_min_max.x == doctest::Approx(0.5f));
        CHECK(parsed->sheet_sequences[0].frames[1].uv_min_max.y == doctest::Approx(0.6f));
        CHECK(parsed->sheet_sequences[0].frames[1].uv_min_max.z == doctest::Approx(0.7f));
        CHECK(parsed->sheet_sequences[0].frames[1].uv_min_max.w == doctest::Approx(0.8f));
    }

    // 3. Truncated / malformed RSRC_SHEET chunks are ignored safely without failing VTF decode
    {
        std::vector<std::byte> truncated_sheet;
        append_pod(truncated_sheet, int32_t{ 0 }); // version 0
        append_pod(truncated_sheet, int32_t{ 1 }); // 1 sequence
        append_pod(truncated_sheet, uint32_t{ 0 });
        append_pod(truncated_sheet, uint32_t{ 0 });
        append_pod(truncated_sheet, uint32_t{ 5 }); // claims 5 frames, provides 0
        append_pod(truncated_sheet, 1.0f);

        auto vtf_trunc = build_vtf_with_sheet(truncated_sheet);
        auto parsed_trunc = slw::formats::parse_vtf(vtf_trunc);
        REQUIRE(parsed_trunc.has_value());
        CHECK(parsed_trunc->sheet_sequences.empty());
        CHECK(parsed_trunc->slice_data(0).size() == 16u);

        std::vector<std::byte> bad_ver_sheet;
        append_pod(bad_ver_sheet, int32_t{ 99 }); // unsupported version
        append_pod(bad_ver_sheet, int32_t{ 1 });
        auto vtf_bad_ver = build_vtf_with_sheet(bad_ver_sheet);
        auto parsed_bad_ver = slw::formats::parse_vtf(vtf_bad_ver);
        REQUIRE(parsed_bad_ver.has_value());
        CHECK(parsed_bad_ver->sheet_sequences.empty());

        auto vtf_oob = build_vtf_with_sheet({}, 0xFFFFFFF0u);
        auto parsed_oob = slw::formats::parse_vtf(vtf_oob);
        REQUIRE(parsed_oob.has_value());
        CHECK(parsed_oob->sheet_sequences.empty());
    }
}

TEST_CASE("derive_base_roughness maps surfaceprop, phongexponent, and envmapcontrast") {
    using slw::formats::VmtMaterial;
    using slw::scene::derive_base_roughness;
    using slw::scene::material_needs_roughness_map;
    using slw::scene::RoughnessSynthInputs;

    VmtMaterial glass{};
    glass.surface_prop = "glass";
    CHECK(derive_base_roughness(glass) < 0.15f);

    VmtMaterial metal{};
    metal.surface_prop = "metal";
    const float r_metal = derive_base_roughness(metal);
    CHECK(r_metal >= 0.20f);
    CHECK(r_metal <= 0.42f);

    VmtMaterial combine_metal{};
    combine_metal.surface_prop = "combine_metal";
    const float r_combine = derive_base_roughness(combine_metal);
    CHECK(r_combine >= 0.20f);
    CHECK(r_combine <= 0.42f);

    VmtMaterial concrete{};
    concrete.surface_prop = "concrete";
    CHECK(derive_base_roughness(concrete) > 0.50f);

    VmtMaterial brick{};
    brick.surface_prop = "brick";
    CHECK(derive_base_roughness(brick) > 0.50f);

    // Phong exponent mapping: sqrt(2 / (exp + 2))
    VmtMaterial phong_mat{};
    phong_mat.surface_prop = "concrete";
    phong_mat.phong = true;
    phong_mat.phong_exponent = 100.0f;
    const float expected_phong = std::sqrt(2.0f / 102.0f);
    CHECK(derive_base_roughness(phong_mat) == doctest::Approx(expected_phong).epsilon(0.02));

    // Higher env_map_contrast lowers roughness relative to 0.0f
    VmtMaterial low_contrast{};
    low_contrast.surface_prop = "metal";
    low_contrast.env_map_contrast = 0.0f;

    VmtMaterial high_contrast = low_contrast;
    high_contrast.env_map_contrast = 1.0f;
    CHECK(derive_base_roughness(high_contrast) < derive_base_roughness(low_contrast));

    // material_needs_roughness_map predicate
    RoughnessSynthInputs empty_in{};
    CHECK(!material_needs_roughness_map(empty_in));

    slw::formats::VtfTexture dummy_tex{};
    RoughnessSynthInputs base_only{};
    base_only.base_tex = &dummy_tex;
    base_only.base_alpha_env_map_mask = false;
    CHECK(!material_needs_roughness_map(base_only));

    base_only.base_alpha_env_map_mask = true;
    CHECK(material_needs_roughness_map(base_only));

    RoughnessSynthInputs bump_only{};
    bump_only.bump_tex = &dummy_tex;
    CHECK(material_needs_roughness_map(bump_only));
}

TEST_CASE("synthesize_roughness_map folds Toksvig normal variance monotonically across mips") {
    using namespace slw::formats;
    using namespace slw::scene;

    // 8x8 RGBA8 checkerboard tangent-space normal map: alternating (+0.6, 0, 0.8) and (-0.6, 0, 0.8)
    VtfTexture normal_tex{};
    normal_tex.header.width = 8;
    normal_tex.header.height = 8;
    normal_tex.header.depth = 1;
    normal_tex.header.frames = 1;
    normal_tex.header.faces = 1;
    normal_tex.header.mipmap_count = 1;
    normal_tex.gpu_format = GpuTextureFormat::Rgba8;
    normal_tex.pixel_data.resize(8u * 8u * 4u);

    auto encode_snorm_to_u8 = [](float v) -> std::byte {
        const float u = std::clamp(v * 0.5f + 0.5f, 0.0f, 1.0f);
        return static_cast<std::byte>(static_cast<uint8_t>(std::lround(u * 255.0f)));
    };

    for (uint32_t y = 0; y < 8u; ++y) {
        for (uint32_t x = 0; x < 8u; ++x) {
            const float nx = (((x + y) & 1u) == 0u) ? 0.6f : -0.6f;
            const size_t idx = (static_cast<size_t>(y) * 8u + x) * 4u;
            normal_tex.pixel_data[idx + 0] = encode_snorm_to_u8(nx);
            normal_tex.pixel_data[idx + 1] = encode_snorm_to_u8(0.0f);
            normal_tex.pixel_data[idx + 2] = encode_snorm_to_u8(0.8f);
            normal_tex.pixel_data[idx + 3] = std::byte{ 255 };
        }
    }
    normal_tex.slices.push_back(VtfMipSlice{
        .mip_level = 0,
        .frame = 0,
        .face = 0,
        .width = 8,
        .height = 8,
        .depth = 1,
        .data_offset = 0,
        .data_size = normal_tex.pixel_data.size(),
    });

    RoughnessSynthInputs in{};
    in.base_roughness = 0.08f;
    in.bump_tex = &normal_tex;

    const VtfTexture out = synthesize_roughness_map(in);
    CHECK(out.gpu_format == GpuTextureFormat::R8Unorm);
    CHECK(out.header.width == 8u);
    CHECK(out.header.height == 8u);
    CHECK(out.header.depth == 1u);
    CHECK(out.header.frames == 1u);
    CHECK(out.header.mipmap_count == 4u);
    CHECK(out.slices.size() == 4u);
    CHECK(!out.is_hdr_linear);

    auto avg_roughness = [&](uint32_t mip) -> float {
        const auto data = out.slice_data(mip);
        REQUIRE(!data.empty());
        double sum = 0.0;
        for (std::byte b : data) {
            sum += static_cast<double>(std::to_integer<uint8_t>(b)) / 255.0;
        }
        return static_cast<float>(sum / static_cast<double>(data.size()));
    };

    const float avg_m0 = avg_roughness(0);
    const float avg_m1 = avg_roughness(1);
    const float avg_m2 = avg_roughness(2);
    const float avg_m3 = avg_roughness(3);

    CHECK(avg_m0 == doctest::Approx(0.08f).epsilon(0.02));
    CHECK(avg_m1 > avg_m0 + 0.10f);
    CHECK(avg_m2 >= avg_m1 - 0.01f);
    CHECK(avg_m3 >= avg_m2 - 0.01f);
}

TEST_CASE("synthesize_roughness_map preserves subpixel variance at the 512 cap and across coarser mips") {
    using namespace slw::formats;
    using namespace slw::scene;

    VtfTexture bump{};
    bump.gpu_format = GpuTextureFormat::Bc5;
    bump.header.width = bump.header.height = 1024;
    bump.pixel_data.resize(1024u * 1024u);
    bump.slices.push_back({ 0u, 0u, 0u, 1024u, 1024u, 1u, 0u, bump.pixel_data.size() });
    // BC5 red alternates +/-0.6, green is near zero. The mean normal has length 0.8.
    for (size_t offset = 0; offset < bump.pixel_data.size(); offset += 16u) {
        bump.pixel_data[offset] = std::byte{ 204 };
        bump.pixel_data[offset + 1] = std::byte{ 51 };
        bump.pixel_data[offset + 8] = std::byte{ 128 };
        for (uint32_t i = 0; i < 16; ++i) {
            if (((i + i / 4) & 1) != 0) {
                bump.pixel_data[offset + 2 + i * 3 / 8] |= static_cast<std::byte>(1u << (i * 3 % 8));
            }
        }
    }
    RoughnessSynthInputs inputs{};
    inputs.base_roughness = 0.08f;
    inputs.bump_tex = &bump;
    const auto out = synthesize_roughness_map(inputs);
    REQUIRE(out.header.width == 512u);
    REQUIRE(out.header.height == 512u);
    REQUIRE(out.slices.size() == 10u);
    // sqrt(0.08^2 + 0.2 / 0.8) quantizes to 129 at every mip. Don't compound the variance.
    for (const auto& slice : out.slices) {
        CAPTURE(slice.mip_level);
        const auto pixels = out.slice_data(slice.mip_level);
        CHECK(std::all_of(pixels.begin(), pixels.end(), [](std::byte b) { return b == std::byte{ 129 }; }));
    }
}

TEST_CASE("synthesize_roughness_map leaves unsupported and truncated inputs on the material scalar") {
    using namespace slw::formats;
    VtfTexture bump{};
    bump.gpu_format = GpuTextureFormat::Bc2;
    bump.pixel_data.resize(16u);
    bump.slices.push_back({ 0u, 0u, 0u, 4u, 4u, 1u, 0u, 16u });
    slw::scene::RoughnessSynthInputs inputs{};
    inputs.bump_tex = &bump;
    CHECK(slw::scene::synthesize_roughness_map(inputs).slices.empty());
    bump.gpu_format = GpuTextureFormat::Bc5;
    bump.slices[0].width = bump.slices[0].height = 8192u;
    CHECK(slw::scene::synthesize_roughness_map(inputs).slices.empty());
}

TEST_CASE("synthesize_roughness_map handles BC-compressed masks/normals and mismatched dimensions") {
    using namespace slw::formats;
    using namespace slw::scene;

    // 1. 16x16 BC5 normal map (4x4 blocks = 16 blocks * 16 bytes = 256 bytes, flat normal (0, 0, 1))
    VtfTexture bc5_normal{};
    bc5_normal.header.width = 16;
    bc5_normal.header.height = 16;
    bc5_normal.header.depth = 1;
    bc5_normal.header.frames = 1;
    bc5_normal.header.faces = 1;
    bc5_normal.header.mipmap_count = 1;
    bc5_normal.gpu_format = GpuTextureFormat::Bc5;
    bc5_normal.pixel_data.resize(16u * 16u, std::byte{ 0 });
    for (size_t blk = 0; blk < 16u; ++blk) {
        const size_t off = blk * 16u;
        // Red (X) BC4 block: r0=128, r1=128, indices=0
        bc5_normal.pixel_data[off + 0] = std::byte{ 128 };
        bc5_normal.pixel_data[off + 1] = std::byte{ 128 };
        // Green (Y) BC4 block: g0=128, g1=128, indices=0
        bc5_normal.pixel_data[off + 8] = std::byte{ 128 };
        bc5_normal.pixel_data[off + 9] = std::byte{ 128 };
    }
    bc5_normal.slices.push_back(VtfMipSlice{
        .mip_level = 0,
        .width = 16,
        .height = 16,
        .data_offset = 0,
        .data_size = bc5_normal.pixel_data.size(),
    });

    // 2. 8x8 BC1Rgb $envmapmask (2x2 blocks = 4 blocks * 8 bytes = 32 bytes)
    // Top row of blocks (y in [0, 3]) = bright white (1.0), bottom row (y in [4, 7]) = dark black (0.0)
    VtfTexture bc1_mask{};
    bc1_mask.header.width = 8;
    bc1_mask.header.height = 8;
    bc1_mask.header.depth = 1;
    bc1_mask.header.frames = 1;
    bc1_mask.header.faces = 1;
    bc1_mask.header.mipmap_count = 1;
    bc1_mask.gpu_format = GpuTextureFormat::Bc1Rgb;
    bc1_mask.pixel_data.resize(4u * 8u, std::byte{ 0 });
    for (uint32_t by = 0; by < 2u; ++by) {
        for (uint32_t bx = 0; bx < 2u; ++bx) {
            const size_t off = (static_cast<size_t>(by) * 2u + bx) * 8u;
            const uint16_t c0 = 0xFFFFu;
            const uint16_t c1 = 0x0000u;
            const uint32_t idx_bits = (by == 0u) ? 0x00000000u : 0x55555555u;
            std::memcpy(bc1_mask.pixel_data.data() + off + 0, &c0, 2);
            std::memcpy(bc1_mask.pixel_data.data() + off + 2, &c1, 2);
            std::memcpy(bc1_mask.pixel_data.data() + off + 4, &idx_bits, 4);
        }
    }
    bc1_mask.slices.push_back(VtfMipSlice{
        .mip_level = 0,
        .width = 8,
        .height = 8,
        .data_offset = 0,
        .data_size = bc1_mask.pixel_data.size(),
    });

    // 3. 4x4 BC3 $phongexponenttexture (1 block * 16 bytes)
    VtfTexture bc3_phong{};
    bc3_phong.header.width = 4;
    bc3_phong.header.height = 4;
    bc3_phong.header.depth = 1;
    bc3_phong.header.frames = 1;
    bc3_phong.header.faces = 1;
    bc3_phong.header.mipmap_count = 1;
    bc3_phong.gpu_format = GpuTextureFormat::Bc3;
    bc3_phong.pixel_data.resize(16u, std::byte{ 0 });
    bc3_phong.pixel_data[0] = std::byte{ 255 };
    bc3_phong.pixel_data[1] = std::byte{ 255 };
    const uint16_t p_c0 = 0x8410u; // ~0.5 gray => exp ~75 => base_r ~0.16
    const uint16_t p_c1 = 0x0000u;
    std::memcpy(bc3_phong.pixel_data.data() + 8, &p_c0, 2);
    std::memcpy(bc3_phong.pixel_data.data() + 10, &p_c1, 2);
    bc3_phong.slices.push_back(VtfMipSlice{
        .mip_level = 0,
        .width = 4,
        .height = 4,
        .data_offset = 0,
        .data_size = bc3_phong.pixel_data.size(),
    });

    RoughnessSynthInputs in{};
    in.base_roughness = 0.40f;
    in.phong = true;
    in.bump_tex = &bc5_normal;
    in.env_mask_tex = &bc1_mask;
    in.phong_exp_tex = &bc3_phong;

    const VtfTexture out = synthesize_roughness_map(in);
    CHECK(out.gpu_format == GpuTextureFormat::R8Unorm);
    CHECK(out.header.width == 16u);
    CHECK(out.header.height == 16u);
    CHECK(out.header.mipmap_count == 5u); // 16, 8, 4, 2, 1
    REQUIRE(out.slices.size() == 5u);

    const auto mip0 = out.slice_data(0);
    REQUIRE(mip0.size() == 16u * 16u);

    // Top half (bright env mask) should be smoother (lower roughness) than bottom half (dark env mask)
    double top_sum = 0.0;
    double bot_sum = 0.0;
    for (uint32_t y = 0; y < 16u; ++y) {
        for (uint32_t x = 0; x < 16u; ++x) {
            const uint8_t v = std::to_integer<uint8_t>(mip0[static_cast<size_t>(y) * 16u + x]);
            CHECK(v > 0u);
            const double r = static_cast<double>(v) / 255.0;
            if (y < 6u) top_sum += r;
            if (y >= 10u) bot_sum += r;
        }
    }
    const double top_avg = top_sum / (6.0 * 16.0);
    const double bot_avg = bot_sum / (6.0 * 16.0);
    CHECK(top_avg < bot_avg - 0.15);
}
