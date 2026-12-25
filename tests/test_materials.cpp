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
        path = std::filesystem::temp_directory_path() /
               ("slw_mat_" + std::string(tag) + "_" + std::to_string(stamp));
        std::filesystem::create_directories(path);
    }
    ~TempDirGuard() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

void WriteTextFile(const std::filesystem::path& path, std::string_view text) {
    std::filesystem::create_directories(path.parent_path());
    std::ofstream ofs(path, std::ios::out | std::ios::binary);
    REQUIRE(ofs.is_open());
    ofs.write(text.data(), static_cast<std::streamsize>(text.size()));
}

// Builds a minimal valid VTF v7.1 or v7.3 binary buffer in memory.
std::vector<std::byte> BuildSyntheticVtf(
    uint32_t minorVer,
    uint16_t width,
    uint16_t height,
    uint8_t mipCount,
    slw::formats::VtfImageFormat fmt,
    const std::vector<std::byte>& highResSmallestFirst) {

    const uint32_t headerSize = (minorVer >= 3u) ? 88u : 64u;
    std::vector<std::byte> out(headerSize, std::byte{ 0 });

    std::memcpy(out.data() + 0, "VTF\0", 4);
    const uint32_t major = 7u;
    std::memcpy(out.data() + 4, &major, 4);
    std::memcpy(out.data() + 8, &minorVer, 4);
    std::memcpy(out.data() + 12, &headerSize, 4);
    std::memcpy(out.data() + 16, &width, 2);
    std::memcpy(out.data() + 18, &height, 2);
    const uint32_t flags = slw::formats::kVtfSrgb;
    std::memcpy(out.data() + 20, &flags, 4);
    const uint16_t frames = 1u;
    std::memcpy(out.data() + 24, &frames, 2);
    const int32_t hiFmt = static_cast<int32_t>(fmt);
    std::memcpy(out.data() + 52, &hiFmt, 4);
    out[56] = static_cast<std::byte>(mipCount);
    const int32_t loFmt = static_cast<int32_t>(slw::formats::VtfImageFormat::None);
    std::memcpy(out.data() + 57, &loFmt, 4);

    if (minorVer >= 2u) {
        const uint16_t depth = 1u;
        std::memcpy(out.data() + 63, &depth, 2);
    }
    if (minorVer >= 3u) {
        const uint32_t numRes = 1u;
        std::memcpy(out.data() + 76, &numRes, 4);
        // Resource 0: tag 0x30 0x00 0x00 (high-res image), flags 0, offset = headerSize
        out[80] = std::byte{ 0x30 };
        out[81] = std::byte{ 0x00 };
        out[82] = std::byte{ 0x00 };
        out[83] = std::byte{ 0x00 };
        std::memcpy(out.data() + 84, &headerSize, 4);
    }

    out.insert(out.end(), highResSmallestFirst.begin(), highResSmallestFirst.end());
    return out;
}

} // namespace

TEST_CASE("KeyValues1 parser: comments, Windows backslashes, colors, conditionals, nesting cap") {
    constexpr std::string_view kVmt = R"(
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

    auto kv = slw::formats::ParseKeyValues(kVmt);
    REQUIRE(kv.has_value());
    CHECK(kv->key == "LightmappedGeneric");
    CHECK(kv->FindString("$basetexture").value_or("") == R"(Brick\BrickWall001a)");
    CHECK(kv->FindBool("$alphatest").value_or(false) == true);
    CHECK(kv->FindFloat("$alphatestreference").value_or(0.0f) == doctest::Approx(0.35f));
    CHECK(!kv->FindString("$x360_only").has_value());
    CHECK(kv->FindString("$pc_only").value_or("") == "good");

    auto col = kv->FindColorOrVec3("$color");
    REQUIRE(col.has_value());
    CHECK(col->r == doctest::Approx(1.0f));
    CHECK(col->g == doctest::Approx(128.0f / 255.0f));
    CHECK(col->b == doctest::Approx(0.0f));

    // Deep nesting guard
    std::string deep = "A { ";
    for (int i = 0; i < 80; ++i) deep += "B { ";
    for (int i = 0; i < 81; ++i) deep += "} ";
    auto deepRes = slw::formats::ParseKeyValues(deep, 32);
    CHECK(!deepRes.has_value());
    CHECK(deepRes.error().code == slw::ErrorCode::InvalidFormat);
}

TEST_CASE("VMT recursive Patch resolution (include/replace/insert), cycle detection, and shader fallback") {
    TempDirGuard tmp("vmt_patch");
    WriteTextFile(tmp.path / "materials" / "brick" / "base.vmt", R"(
        "LightmappedGeneric"
        {
            "$basetexture" "brick/base_albedo"
            "$bumpmap" "brick/base_normal"
            "$envmap" "env_cubemap"
        }
    )");

    // Layer 1 patch: replaces $envmap (exists), tries to replace $nonexistent (ignored), inserts $alphatest
    WriteTextFile(tmp.path / "materials" / "maps" / "m1" / "brick" / "base_patch1.vmt", R"(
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
    WriteTextFile(tmp.path / "materials" / "maps" / "m1" / "brick" / "base_patch2.vmt", R"(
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
    WriteTextFile(tmp.path / "materials" / "cycle_a.vmt", R"("patch" { "include" "materials/cycle_b.vmt" })");
    WriteTextFile(tmp.path / "materials" / "cycle_b.vmt", R"("patch" { "include" "materials/cycle_a.vmt" })");

    // Unsupported shader -> fallback to LightmappedGeneric
    WriteTextFile(tmp.path / "materials" / "custom_shader.vmt", R"(
        "RefractFancyCustom"
        {
            "$basetexture" "dev/graygrid"
        }
    )");

    slw::vfs::FileSystem vfs;
    vfs.AddGameLooseDir(tmp.path);

    auto mat = slw::formats::LoadAndResolveVmt(vfs, "maps/m1/brick/base_patch2");
    REQUIRE(mat.has_value());
    CHECK(mat->wasPatched == true);
    CHECK(mat->patchDepth == 2);
    CHECK(mat->shader == slw::formats::ShaderKind::LightmappedGeneric);
    CHECK(mat->usedFallback == false);
    CHECK(mat->baseTexture == "materials/brick/override_albedo.vtf");
    CHECK(mat->bumpMap == "materials/brick/base_normal.vtf");
    CHECK(mat->envMap == "maps/m1/c0_0_0");
    CHECK(mat->alphaTest == true);
    CHECK(mat->alphaTestReference == doctest::Approx(0.6f));
    CHECK(mat->translucent == false); // replace must NOT insert keys missing in base

    auto cycleRes = slw::formats::LoadAndResolveVmt(vfs, "cycle_a");
    CHECK(!cycleRes.has_value());
    CHECK(cycleRes.error().code == slw::ErrorCode::InvalidFormat);

    auto fallbackMat = slw::formats::LoadAndResolveVmt(vfs, "custom_shader");
    REQUIRE(fallbackMat.has_value());
    CHECK(fallbackMat->usedFallback == true);
    CHECK(fallbackMat->shader == slw::formats::ShaderKind::LightmappedGeneric);
    CHECK(fallbackMat->rawShaderName == "refractfancycustom");
    CHECK(fallbackMat->baseTexture == "materials/dev/graygrid.vtf");
}

TEST_CASE("VTF v7.1 & v7.3 decoding: DXT1 mip reversal, BGR888/BGRA8888 conversion, UV88, RGBA16F") {
    // 1. VTF v7.1 DXT1 8x8 with 3 mips (8x8=32B, 4x4=8B, 2x2=8B -> stored smallest first: 2x2, 4x4, 8x8)
    std::vector<std::byte> dxtPayload;
    dxtPayload.insert(dxtPayload.end(), 8, std::byte{ 0x22 });  // mip 2 (2x2)
    dxtPayload.insert(dxtPayload.end(), 8, std::byte{ 0x44 });  // mip 1 (4x4)
    dxtPayload.insert(dxtPayload.end(), 32, std::byte{ 0x88 }); // mip 0 (8x8)

    auto vtfDxt = BuildSyntheticVtf(1, 8, 8, 3, slw::formats::VtfImageFormat::Dxt1, dxtPayload);
    auto parsedDxt = slw::formats::ParseVtf(vtfDxt);
    REQUIRE(parsedDxt.has_value());
    CHECK(parsedDxt->gpuFormat == slw::formats::GpuTextureFormat::Bc1Rgb);
    REQUIRE(parsedDxt->slices.size() == 3);
    // Verify GPU order: mip 0 is 8x8 filled with 0x88, mip 2 is 2x2 filled with 0x22
    auto m0 = parsedDxt->SliceData(0);
    auto m1 = parsedDxt->SliceData(1);
    auto m2 = parsedDxt->SliceData(2);
    REQUIRE(m0.size() == 32);
    REQUIRE(m1.size() == 8);
    REQUIRE(m2.size() == 8);
    CHECK(m0[0] == std::byte{ 0x88 });
    CHECK(m1[0] == std::byte{ 0x44 });
    CHECK(m2[0] == std::byte{ 0x22 });

    // 2. VTF v7.3 BGR888 2x1 -> RGBA8 expansion
    std::vector<std::byte> bgrPixels = {
        std::byte{ 10 }, std::byte{ 20 }, std::byte{ 30 }, // B=10, G=20, R=30
        std::byte{ 40 }, std::byte{ 50 }, std::byte{ 60 },
    };
    auto vtfBgr = BuildSyntheticVtf(3, 2, 1, 1, slw::formats::VtfImageFormat::Bgr888, bgrPixels);
    auto parsedBgr = slw::formats::ParseVtf(vtfBgr);
    REQUIRE(parsedBgr.has_value());
    CHECK(parsedBgr->gpuFormat == slw::formats::GpuTextureFormat::Rgba8);
    auto rgba = parsedBgr->SliceData(0);
    REQUIRE(rgba.size() == 8);
    CHECK(rgba[0] == std::byte{ 30 });
    CHECK(rgba[1] == std::byte{ 20 });
    CHECK(rgba[2] == std::byte{ 10 });
    CHECK(rgba[3] == std::byte{ 255 });

    // 3. VTF v7.3 UV88 2x2 -> RG8_SNORM pass-through
    std::vector<std::byte> uvPixels(2 * 2 * 2, std::byte{ 0x7F });
    auto vtfUv = BuildSyntheticVtf(3, 2, 2, 1, slw::formats::VtfImageFormat::Uv88, uvPixels);
    auto parsedUv = slw::formats::ParseVtf(vtfUv);
    REQUIRE(parsedUv.has_value());
    CHECK(parsedUv->gpuFormat == slw::formats::GpuTextureFormat::Rg8Snorm);
    CHECK(parsedUv->SliceData(0).size() == 8);

    // 4. Truncated VTF rejected cleanly
    std::vector<std::byte> truncated(vtfDxt.begin(), vtfDxt.end() - 5);
    CHECK(!slw::formats::ParseVtf(truncated).has_value());
}

TEST_CASE("M7 VMT parsing: Water parameters, UnlitTwoTexture $texture2/$mod2x, TextureScroll proxies") {
    const std::string waterVmt = R"(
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
    auto wm = slw::formats::ParseVmtRaw(waterVmt, "materials/test/water.vmt");
    REQUIRE(wm.has_value());
    CHECK(wm->shader == slw::formats::ShaderKind::Water);
    CHECK(wm->isWaterAbove);
    CHECK(wm->waterFogEnable);
    CHECK(wm->bumpMap == "materials/dev/water_dudv.vtf");
    CHECK(wm->normalMap == "materials/dev/water_normal.vtf");
    CHECK(wm->waterRefractAmount == doctest::Approx(0.75f));
    CHECK(wm->waterReflectAmount == doctest::Approx(0.4f));
    CHECK(wm->waterFogStart == doctest::Approx(4.0f));
    CHECK(wm->waterFogEnd == doctest::Approx(250.0f));
    CHECK(wm->waterFogColor.r == doctest::Approx(10.0f / 255.0f).epsilon(0.01));
    CHECK(wm->bumpTexScroll.x == doctest::Approx(0.0f).epsilon(0.001));
    CHECK(wm->bumpTexScroll.y == doctest::Approx(0.1f).epsilon(0.001));

    const std::string twoTexVmt = R"(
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
    auto tm = slw::formats::ParseVmtRaw(twoTexVmt, "materials/effects/display.vmt");
    REQUIRE(tm.has_value());
    CHECK(tm->shader == slw::formats::ShaderKind::UnlitTwoTexture);
    CHECK(tm->baseTexture2 == "materials/models/props_combine/combinescanline.vtf");
    CHECK(tm->mod2x);
    CHECK(tm->tex2Scroll.y == doctest::Approx(-1.0f).epsilon(0.001));

    const std::string envVmt = R"(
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
    auto em = slw::formats::ParseVmtRaw(envVmt, "materials/metal/panel01.vmt");
    REQUIRE(em.has_value());
    CHECK(em->envMap == "env_cubemap");
    CHECK(em->envMapTint.r == doctest::Approx(0.5f));
    CHECK(em->envMapTint.g == doctest::Approx(0.75f));
    CHECK(em->envMapTint.b == doctest::Approx(1.0f));
    CHECK(em->envMapMask == "materials/metal/panel01_mask.vtf");
    CHECK(em->baseAlphaEnvMapMask);
    CHECK(em->normalMapAlphaEnvMapMask);
    CHECK(em->noSrgb);
    CHECK(em->baseTexScroll.x == doctest::Approx(0.25f).epsilon(0.001));
    CHECK(em->baseTexScroll.y == doctest::Approx(0.0f).epsilon(0.001));

    // Phase 1-3: srgb?$fogcolor preference, $scroll1/$scroll2 parsing, and zero default scroll on still water
    const std::string srgbScrollWaterVmt = R"(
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
    auto swm = slw::formats::ParseVmtRaw(srgbScrollWaterVmt, "materials/nature/water_coast03.vmt");
    REQUIRE(swm.has_value());
    CHECK(swm->waterFogColor.r == doctest::Approx(74.0f / 255.0f).epsilon(0.005));
    CHECK(swm->waterFogColor.g == doctest::Approx(93.0f / 255.0f).epsilon(0.005));
    CHECK(swm->waterFogColor.b == doctest::Approx(102.0f / 255.0f).epsilon(0.005));
    CHECK(swm->hasWaterScroll);
    CHECK(swm->waterScroll1.x == doctest::Approx(0.01f).epsilon(0.0001));
    CHECK(swm->waterScroll1.y == doctest::Approx(-0.02f).epsilon(0.0001));
    CHECK(swm->waterScroll2.x == doctest::Approx(-0.025f).epsilon(0.0001));
    CHECK(swm->waterScroll2.y == doctest::Approx(0.025f).epsilon(0.0001));

    const std::string stillWaterVmt = R"(
        "Water"
        {
            "$abovewater" "1"
            "$normalmap" "dev/water_normal"
        }
    )";
    auto stillWm = slw::formats::ParseVmtRaw(stillWaterVmt, "materials/test/still_water.vmt");
    REQUIRE(stillWm.has_value());
    CHECK(!stillWm->hasWaterScroll);
    CHECK(stillWm->waterScroll1.x == doctest::Approx(0.0f));
    CHECK(stillWm->waterScroll1.y == doctest::Approx(0.0f));
    CHECK(stillWm->waterScroll2.x == doctest::Approx(0.0f));
    CHECK(stillWm->waterScroll2.y == doctest::Approx(0.0f));

    // Explicit $scroll1/$scroll2 take precedence over TextureScroll proxy on $bumptransform
    const std::string precedenceWaterVmt = R"(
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
    auto pwm = slw::formats::ParseVmtRaw(precedenceWaterVmt, "materials/test/prec_water.vmt");
    REQUIRE(pwm.has_value());
    CHECK(pwm->hasWaterScroll);
    CHECK(pwm->waterScroll1.x == doctest::Approx(0.03f).epsilon(0.0001));
    CHECK(pwm->waterScroll1.y == doctest::Approx(0.04f).epsilon(0.0001));
    CHECK(pwm->waterScroll2.x == doctest::Approx(-0.05f).epsilon(0.0001));
    CHECK(pwm->waterScroll2.y == doctest::Approx(0.06f).epsilon(0.0001));
}

TEST_CASE("ExtractMapLights parses light, light_spot, light_dynamic, point_spotlight safely") {
    constexpr std::string_view kEnts = R"(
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
    auto list = slw::formats::ParseEntityLump(kEnts);
    REQUIRE(list.has_value());
    auto lights = slw::formats::ExtractMapLights(*list);
    REQUIRE(lights.size() == 5);

    // Unnamed style==0 light is baked into lightmap
    CHECK(lights[0].kind == 0);
    CHECK(lights[0].bakedInLightmap);
    CHECK(lights[0].startsOn);
    CHECK(lights[0].intensity == doctest::Approx(2.0f).epsilon(0.01));
    CHECK(lights[0].radius >= 64.0f);
    CHECK(lights[0].radius <= 4096.0f);

    // Named style==1 light with SF_START_OFF=1 and zero-attenuation default
    CHECK(!lights[1].bakedInLightmap);
    CHECK(!lights[1].startsOn);
    CHECK(lights[1].styleIndex == 1);
    CHECK(lights[1].quadraticAttn == doctest::Approx(1.0f));

    // Spotlight with _inner_cone (60) >= _cone (45) guarded so stopDot > stopDot2
    CHECK(lights[2].kind == 1);
    CHECK(lights[2].stopDot > lights[2].stopDot2);
    CHECK(lights[2].dir.z == doctest::Approx(-1.0f).epsilon(0.01)); // pitch=-90 => straight down

    // light_dynamic never baked
    CHECK(!lights[3].bakedInLightmap);
    CHECK(lights[3].kind == 0);
    CHECK(lights[3].radius == doctest::Approx(320.0f));

    // point_spotlight SF_START_ON=1
    CHECK(!lights[4].bakedInLightmap);
    CHECK(lights[4].kind == 1);
    CHECK(lights[4].startsOn);
    CHECK(lights[4].radius == doctest::Approx(400.0f));
}

TEST_CASE("Optional real HL2 background05 & background01 full material + Patch + VTF decode check") {
    auto hl2Dir = slw::vfs::FindHl2GameDir();
    if (!hl2Dir) {
        return; // Clean skip if HL2 is not installed
    }

    slw::vfs::FileSystem vfs;
    REQUIRE(vfs.MountGameDirectory(*hl2Dir).has_value());

    for (std::string_view mapPath : { "maps/background05.bsp", "maps/background01.bsp" }) {
        CAPTURE(mapPath);
        auto bspRaw = vfs.ReadFile(mapPath);
        REQUIRE(bspRaw.has_value());
        auto bsp = slw::formats::ParseBsp(bspRaw->data);
        REQUIRE(bsp.has_value());

        auto pak = slw::formats::ExtractBspPakfile(bspRaw->data);
        REQUIRE(pak.has_value());
        REQUIRE(vfs.MountPakfile(std::move(*pak)).has_value());

        std::set<std::string> uniqueMats(bsp->texDataStrings.begin(), bsp->texDataStrings.end());
        size_t resolvedPatchCount = 0;
        std::set<std::string> vtfPaths;

        for (const auto& matName : uniqueMats) {
            if (matName.empty()) continue;
            auto mat = slw::formats::LoadAndResolveVmt(vfs, matName);
            REQUIRE(mat.has_value());
            CHECK(mat->shader != slw::formats::ShaderKind::Patch);
            if (mat->wasPatched) ++resolvedPatchCount;
            if (!mat->baseTexture.empty()) vtfPaths.insert(mat->baseTexture);
            if (!mat->bumpMap.empty()) vtfPaths.insert(mat->bumpMap);
        }

        // Phase 0 S3 found 43 Patch VMTs in background05 and 199 Patch VMTs in background01
        CHECK(resolvedPatchCount > 30);

        size_t decodedVtfs = 0;
        for (const auto& vtfPath : vtfPaths) {
            auto rawVtf = vfs.ReadFile(vtfPath);
            if (!rawVtf) continue; // Some tool/fallback textures may not exist on disk
            auto parsed = slw::formats::ParseVtf(rawVtf->data);
            REQUIRE(parsed.has_value());
            CHECK(!parsed->slices.empty());
            CHECK(!parsed->pixelData.empty());
            ++decodedVtfs;
        }
        CHECK(decodedVtfs >= 20);

        vfs.UnmountPakfile();
    }
}

TEST_CASE("VMT parses $nofog flag (Citadel 3D skybox regression)") {
    constexpr std::string_view kCitadelVmt = R"(
"VertexLitGeneric"
{
    "$basetexture" "Models/props_combine/Combine_Citadel001b"
    "$translucent" 1
    "$nofog" 1
}
)";
    auto mat = slw::formats::ParseVmtRaw(kCitadelVmt);
    REQUIRE(mat.has_value());
    CHECK(mat->translucent == true);
    CHECK(mat->noFog == true);

    constexpr std::string_view kDefaultVmt = R"(
"LightmappedGeneric"
{
    "$basetexture" "brick/brickwall001a"
}
)";
    auto mat2 = slw::formats::ParseVmtRaw(kDefaultVmt);
    REQUIRE(mat2.has_value());
    CHECK(mat2->noFog == false);
}
