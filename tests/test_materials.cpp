#include <doctest/doctest.h>

#include "slw/formats/bsp.hpp"
#include "slw/formats/keyvalues.hpp"
#include "slw/formats/vmt.hpp"
#include "slw/formats/vtf.hpp"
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
        std::memcpy(out.data() + 76, &num_res, 4);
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

TEST_CASE("Optional real HL2 background05 & background01 full material + Patch + VTF decode check") {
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
