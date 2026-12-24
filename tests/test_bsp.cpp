#include <doctest/doctest.h>

#include "slw/formats/bsp.hpp"
#include "slw/formats/entity.hpp"
#include "slw/vfs/steam.hpp"
#include "slw/vfs/vfs.hpp"

#ifndef LZMA_API_STATIC
#define LZMA_API_STATIC
#endif
#include <lzma.h>

#include <array>
#include <cmath>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

namespace {

template <typename T>
void AppendLE(std::vector<std::byte>& buf, const T& value) {
    const size_t oldSize = buf.size();
    buf.resize(oldSize + sizeof(T));
    std::memcpy(buf.data() + oldSize, &value, sizeof(T));
}

void AppendBytes(std::vector<std::byte>& buf, std::span<const std::byte> data) {
    buf.insert(buf.end(), data.begin(), data.end());
}

void AppendStr(std::vector<std::byte>& buf, std::string_view s) {
    const size_t oldSize = buf.size();
    buf.resize(oldSize + s.size());
    std::memcpy(buf.data() + oldSize, s.data(), s.size());
}

std::vector<std::byte> WrapSourceLzmaLump(std::span<const std::byte> plain) {
    lzma_options_lzma opt{};
    REQUIRE(!lzma_lzma_preset(&opt, LZMA_PRESET_DEFAULT));
    opt.ext_flags = 0;

    lzma_filter filters[2] = {
        { LZMA_FILTER_LZMA1EXT, &opt },
        { LZMA_VLI_UNKNOWN, nullptr }
    };

    std::byte props[5]{};
    REQUIRE(lzma_properties_encode(&filters[0], reinterpret_cast<uint8_t*>(props)) == LZMA_OK);

    lzma_stream enc = LZMA_STREAM_INIT;
    REQUIRE(lzma_raw_encoder(&enc, filters) == LZMA_OK);

    std::vector<std::byte> stream(plain.size() + 1024u);
    enc.next_in = reinterpret_cast<const uint8_t*>(plain.data());
    enc.avail_in = plain.size();
    enc.next_out = reinterpret_cast<uint8_t*>(stream.data());
    enc.avail_out = stream.size();
    REQUIRE(lzma_code(&enc, LZMA_FINISH) == LZMA_STREAM_END);
    stream.resize(enc.total_out);
    lzma_end(&enc);

    std::vector<std::byte> out;
    AppendStr(out, "LZMA");
    AppendLE<uint32_t>(out, static_cast<uint32_t>(plain.size()));
    AppendLE<uint32_t>(out, static_cast<uint32_t>(stream.size()));
    AppendBytes(out, props);
    AppendBytes(out, stream);
    return out;
}

struct SyntheticBspBuilder {
    int32_t version = 20;
    int32_t mapRevision = 7;
    std::array<std::vector<std::byte>, slw::formats::kBspLumpCount> lumps;
    std::array<int32_t, slw::formats::kBspLumpCount> lumpVersions{};

    std::vector<std::byte> Build() const {
        std::vector<std::byte> out;
        AppendStr(out, "VBSP");
        AppendLE<int32_t>(out, version);

        const size_t dirOffset = out.size();
        out.resize(dirOffset + slw::formats::kBspLumpCount * 16 + 4, std::byte{ 0 });
        std::memcpy(out.data() + dirOffset + slw::formats::kBspLumpCount * 16, &mapRevision, sizeof(mapRevision));

        for (size_t i = 0; i < slw::formats::kBspLumpCount; ++i) {
            if (lumps[i].empty()) continue;
            // Align to 4 bytes
            while (out.size() % 4 != 0) out.push_back(std::byte{ 0 });
            const int32_t ofs = static_cast<int32_t>(out.size());
            const int32_t len = static_cast<int32_t>(lumps[i].size());
            const int32_t ver = lumpVersions[i];
            const uint32_t fourCC = 0;

            const size_t entryOfs = dirOffset + i * 16;
            std::memcpy(out.data() + entryOfs + 0, &ofs, 4);
            std::memcpy(out.data() + entryOfs + 4, &len, 4);
            std::memcpy(out.data() + entryOfs + 8, &ver, 4);
            std::memcpy(out.data() + entryOfs + 12, &fourCC, 4);

            AppendBytes(out, lumps[i]);
        }

        return out;
    }
};

std::vector<std::byte> MakeFaceBytes(int32_t lightOffset, int16_t texInfo = 0) {
    std::vector<std::byte> b(56, std::byte{ 0 });
    std::memcpy(b.data() + 10, &texInfo, 2);
    int16_t dispInfo = -1;
    std::memcpy(b.data() + 12, &dispInfo, 2);
    b[16] = std::byte{ 0 };   // style 0 active
    b[17] = std::byte{ 255 };
    b[18] = std::byte{ 255 };
    b[19] = std::byte{ 255 };
    std::memcpy(b.data() + 20, &lightOffset, 4);
    int32_t lmSize[2] = { 3, 3 }; // 4x4 luxels
    std::memcpy(b.data() + 36, lmSize, 8);
    return b;
}

} // namespace

TEST_CASE("Entity lump parsing: ESC & comma I/O outputs, camera + env_zoom, sky_camera, brush entities") {
    // Mix ESC (0x1B) output syntax (HL2 OB/20th) and comma syntax (classic)
    const std::string entText =
        "{\n"
        "\"classname\" \"worldspawn\"\n"
        "\"skyname\" \"sky_day01_01\"\n"
        "}\n"
        "{\n"
        "\"classname\" \"point_viewcontrol\"\n"
        "\"targetname\" \"view_controller\"\n"
        "\"origin\" \"0 0 100\"\n"
        "\"angles\" \"0 0 0\"\n"
        "\"target\" \"view_target\"\n"
        "}\n"
        "{\n"
        "\"classname\" \"info_target\"\n"
        "\"targetname\" \"view_target\"\n"
        "\"origin\" \"100 0 0\"\n"
        "}\n"
        "{\n"
        "\"classname\" \"env_zoom\"\n"
        "\"targetname\" \"cam_zoom\"\n"
        "\"FOV\" \"54\"\n"
        "}\n"
        "{\n"
        "\"classname\" \"logic_auto\"\n"
        "\"OnMapSpawn\" \"cam_zoom\x1b" "Zoom\x1b\x1b" "0\x1b" "-1\"\n"
        "\"OnMapSpawn\" \"relay_a,Trigger,param1,1.5,1\"\n"
        "}\n"
        "{\n"
        "\"classname\" \"sky_camera\"\n"
        "\"origin\" \"-3266 5192 -2048\"\n"
        "\"scale\" \"16\"\n"
        "\"fogenable\" \"1\"\n"
        "\"fogcolor\" \"255 128 0\"\n"
        "}\n"
        "{\n"
        "\"classname\" \"func_brush\"\n"
        "\"model\" \"*1\"\n"
        "\"StartDisabled\" \"1\"\n"
        "\"origin\" \"10 20 30\"\n"
        "}\n"
        "{\n"
        "\"classname\" \"func_brush\"\n"
        "\"model\" \"*2\"\n"
        "\"StartDisabled\" \"0\"\n"
        "\"origin\" \"40 50 60\"\n"
        "}\n"
        "{\n"
        "\"classname\" \"trigger_multiple\"\n"
        "\"model\" \"*3\"\n"
        "}\n";

    auto parsed = slw::formats::ParseEntityLump(entText);
    REQUIRE(parsed.has_value());
    CHECK(parsed->entities.size() == 9);

    auto logicAutos = parsed->FindByClassName("logic_auto");
    REQUIRE(logicAutos.size() == 1);
    REQUIRE(logicAutos[0]->outputs.size() == 2);
    CHECK(logicAutos[0]->outputs[0].target == "cam_zoom");
    CHECK(logicAutos[0]->outputs[0].input == "Zoom");
    CHECK(logicAutos[0]->outputs[0].timesToFire == -1);
    CHECK(logicAutos[0]->outputs[1].target == "relay_a");
    CHECK(logicAutos[0]->outputs[1].input == "Trigger");
    CHECK(logicAutos[0]->outputs[1].parameter == "param1");
    CHECK(logicAutos[0]->outputs[1].delay == doctest::Approx(1.5f));
    CHECK(logicAutos[0]->outputs[1].timesToFire == 1);

    // Camera looks from (0,0,100) to (100,0,0) -> +X, -Z => pitch = +45 deg (down), yaw = 0 deg
    auto cam = slw::formats::ResolveInitialCamera(*parsed);
    REQUIRE(cam.has_value());
    CHECK(cam->hasTarget == true);
    CHECK(cam->angles.x == doctest::Approx(45.0f));
    CHECK(cam->angles.y == doctest::Approx(0.0f));
    CHECK(cam->fovFromEnvZoom == true);
    CHECK(cam->fov43 == doctest::Approx(54.0f));

    auto sky = slw::formats::ExtractSkyCamera(*parsed);
    REQUIRE(sky.has_value());
    CHECK(sky->scale == doctest::Approx(16.0f));
    CHECK(sky->fogEnabled == true);
    CHECK(sky->fogColor.r == doctest::Approx(1.0f));
    CHECK(sky->fogColor.g == doctest::Approx(128.0f / 255.0f));

    // trigger_multiple (*3) must be excluded; func_brush (*1, *2) kept with StartDisabled flag
    auto brushes = slw::formats::CollectRenderableBrushEntities(*parsed);
    REQUIRE(brushes.size() == 2);
    CHECK(brushes[0].modelIndex == 1);
    CHECK(brushes[0].startDisabled == true);
    CHECK(brushes[1].modelIndex == 2);
    CHECK(brushes[1].startDisabled == false);
}

TEST_CASE("Synthetic VBSP v20: HDR/LDR pair selection, LZMA lump, PVS RLE, BSP tree traversal") {
    SyntheticBspBuilder b;

    // Entities lump compressed with Source LZMA header!
    const std::string entStr = "{ \"classname\" \"worldspawn\" }\n";
    std::vector<std::byte> entRaw(entStr.size() + 1, std::byte{ 0 });
    std::memcpy(entRaw.data(), entStr.data(), entStr.size());
    b.lumps[static_cast<size_t>(slw::formats::BspLump::Entities)] = WrapSourceLzmaLump(entRaw);

    // Plane 0: X = 0 (normal = +X, dist = 0)
    auto& planes = b.lumps[static_cast<size_t>(slw::formats::BspLump::Planes)];
    AppendLE<float>(planes, 1.0f);
    AppendLE<float>(planes, 0.0f);
    AppendLE<float>(planes, 0.0f);
    AppendLE<float>(planes, 0.0f);
    AppendLE<int32_t>(planes, 0);

    // Node 0 splits space at X = 0: front (+X) -> leaf 0 (-(0+1)=-1), back (-X) -> leaf 1 (-(1+1)=-2)
    auto& nodes = b.lumps[static_cast<size_t>(slw::formats::BspLump::Nodes)];
    AppendLE<int32_t>(nodes, 0);  // planenum
    AppendLE<int32_t>(nodes, -1); // child 0 -> leaf 0
    AppendLE<int32_t>(nodes, -2); // child 1 -> leaf 1
    nodes.resize(32, std::byte{ 0 });

    // Two v20 leaves (32 bytes each, lump version = 1): leaf 0 = cluster 0, leaf 1 = cluster 10
    b.lumpVersions[static_cast<size_t>(slw::formats::BspLump::Leafs)] = 1;
    auto& leafs = b.lumps[static_cast<size_t>(slw::formats::BspLump::Leafs)];
    leafs.resize(64, std::byte{ 0 });
    int16_t c0 = 0, c10 = 10;
    std::memcpy(leafs.data() + 4, &c0, 2);
    std::memcpy(leafs.data() + 32 + 4, &c10, 2);

    // Visibility: 12 clusters (rowBytes = 2)
    // Cluster 0 sees cluster 10 (byte 0 = 0x00 -> RLE [0x00, 0x01], byte 1 = 0x04 -> bit 2 = cluster 10)
    // Other clusters see nothing (RLE [0x00, 0x02])
    auto& vis = b.lumps[static_cast<size_t>(slw::formats::BspLump::Visibility)];
    const int32_t numClusters = 12;
    AppendLE<int32_t>(vis, numClusters);
    const int32_t dataStart = 4 + numClusters * 8;
    const int32_t c0Ofs = dataStart;
    const int32_t emptyOfs = dataStart + 3;
    for (int32_t c = 0; c < numClusters; ++c) {
        AppendLE<int32_t>(vis, (c == 0) ? c0Ofs : emptyOfs);
        AppendLE<int32_t>(vis, (c == 0) ? c0Ofs : emptyOfs);
    }
    vis.push_back(std::byte{ 0x00 });
    vis.push_back(std::byte{ 0x01 }); // 1 zero byte (clusters 0..7 invisible)
    vis.push_back(std::byte{ 0x04 }); // cluster 10 visible
    vis.push_back(std::byte{ 0x00 });
    vis.push_back(std::byte{ 0x02 }); // 2 zero bytes

    // TexData + String table + TexInfo
    auto& strData = b.lumps[static_cast<size_t>(slw::formats::BspLump::TexDataStringData)];
    AppendStr(strData, "BRICK/WALL01");
    strData.push_back(std::byte{ 0 });
    AppendLE<int32_t>(b.lumps[static_cast<size_t>(slw::formats::BspLump::TexDataStringTable)], 0);

    auto& texData = b.lumps[static_cast<size_t>(slw::formats::BspLump::TexData)];
    texData.resize(32, std::byte{ 0 });
    auto& texInfo = b.lumps[static_cast<size_t>(slw::formats::BspLump::TexInfo)];
    texInfo.resize(72, std::byte{ 0 });

    // LDR face (lightOffset=0) + LDR lighting (r=100, exp=0)
    b.lumps[static_cast<size_t>(slw::formats::BspLump::Faces)] = MakeFaceBytes(0);
    auto& ldrLight = b.lumps[static_cast<size_t>(slw::formats::BspLump::Lighting)];
    ldrLight = { std::byte{ 100 }, std::byte{ 50 }, std::byte{ 25 }, std::byte{ 0 } };

    // HDR face (lightOffset=4) + HDR lighting (2 samples, sample 1 has r=255, exp=2)
    b.lumps[static_cast<size_t>(slw::formats::BspLump::FacesHdr)] = MakeFaceBytes(4);
    auto& hdrLight = b.lumps[static_cast<size_t>(slw::formats::BspLump::LightingHdr)];
    hdrLight = {
        std::byte{ 10 }, std::byte{ 10 }, std::byte{ 10 }, std::byte{ 0 },
        std::byte{ 255 }, std::byte{ 128 }, std::byte{ 0 }, std::byte{ 2 }
    };

    // Model 0 (worldspawn): headNode=0, firstFace=0, numFaces=1
    auto& models = b.lumps[static_cast<size_t>(slw::formats::BspLump::Models)];
    models.resize(48, std::byte{ 0 });
    int32_t numFaces = 1;
    std::memcpy(models.data() + 44, &numFaces, 4);

    const auto bspBytes = b.Build();

    // 1. Default parse selects synchronized HDR pair
    auto hdrRes = slw::formats::ParseBsp(bspBytes);
    REQUIRE(hdrRes.has_value());
    CHECK(hdrRes->version == 20);
    CHECK(hdrRes->usingHdr == true);
    REQUIRE(hdrRes->faces.size() == 1);
    CHECK(hdrRes->faces[0].lightOffset == 4);
    REQUIRE(hdrRes->lighting.size() == 2);
    CHECK(hdrRes->lighting[1].exponent == 2);
    CHECK(slw::formats::ColorRGBExp32ToLinear(hdrRes->lighting[1]).r == doctest::Approx(4.0f));
    CHECK(hdrRes->GetFaceMaterialName(hdrRes->faces[0]) == "BRICK/WALL01");
    CHECK(hdrRes->entities.entities.size() == 1);

    // BSP traversal & PVS
    CHECK(hdrRes->FindLeafForPoint({ 10.0f, 0.0f, 0.0f }) == 0);
    CHECK(hdrRes->FindLeafForPoint({ -10.0f, 0.0f, 0.0f }) == 1);
    CHECK(hdrRes->visibility.IsClusterVisible(0, 10) == true);
    CHECK(hdrRes->visibility.IsClusterVisible(0, 1) == false);
    CHECK(hdrRes->visibility.IsClusterVisible(10, 0) == false);

    // 2. preferHdr = false selects synchronized LDR pair (never mixed)
    slw::formats::BspParseOptions ldrOpt{};
    ldrOpt.preferHdr = false;
    auto ldrRes = slw::formats::ParseBsp(bspBytes, ldrOpt);
    REQUIRE(ldrRes.has_value());
    CHECK(ldrRes->usingHdr == false);
    REQUIRE(ldrRes->faces.size() == 1);
    CHECK(ldrRes->faces[0].lightOffset == 0);
    REQUIRE(ldrRes->lighting.size() == 1);
    CHECK(ldrRes->lighting[0].r == 100);
}

TEST_CASE("Optional real HL2 background05 / background01 / background02 BSP validation against S3 survey") {
    auto hl2Dir = slw::vfs::FindHl2GameDir();
    if (!hl2Dir) {
        return; // Clean skip if HL2 is not installed
    }

    slw::vfs::FileSystem vfs;
    REQUIRE(vfs.MountGameDirectory(*hl2Dir).has_value());

    // background05.bsp: 10 models, 0 displacements, 673 faces, HDR active, 0 sky_camera
    {
        auto raw = vfs.ReadFile("maps/background05.bsp");
        REQUIRE(raw.has_value());
        auto bsp = slw::formats::ParseBsp(raw->data);
        REQUIRE(bsp.has_value());
        CHECK(bsp->version == 20);
        CHECK(bsp->usingHdr == true);
        CHECK(bsp->models.size() == 10);
        CHECK(bsp->dispInfos.empty());
        CHECK(bsp->faces.size() == 673);
        CHECK(!slw::formats::ExtractSkyCamera(bsp->entities).has_value());

        auto cam = slw::formats::ResolveInitialCamera(bsp->entities);
        REQUIRE(cam.has_value());
        CHECK(cam->hasTarget == true);
        CHECK(bsp->FindLeafForPoint(cam->origin) >= 0);

        // Verify BSP pakfile extraction + VFS mount round-trip
        auto pakBytes = slw::formats::ExtractBspPakfile(raw->data);
        REQUIRE(pakBytes.has_value());
        CHECK(!pakBytes->empty());
        REQUIRE(vfs.MountPakfile(std::move(*pakBytes)).has_value());
        vfs.UnmountPakfile();
    }

    // background01.bsp: 32 models, 0 displacements, 1811 faces, 1 sky_camera (scale 16)
    {
        auto raw = vfs.ReadFile("maps/background01.bsp");
        REQUIRE(raw.has_value());
        auto bsp = slw::formats::ParseBsp(raw->data);
        REQUIRE(bsp.has_value());
        CHECK(bsp->version == 20);
        CHECK(bsp->usingHdr == true);
        CHECK(bsp->models.size() == 32);
        CHECK(bsp->dispInfos.empty());
        CHECK(bsp->faces.size() == 1811);

        auto sky = slw::formats::ExtractSkyCamera(bsp->entities);
        REQUIRE(sky.has_value());
        CHECK(sky->scale == doctest::Approx(16.0f));
        CHECK(sky->fogEnabled == true);

        auto brushes = slw::formats::CollectRenderableBrushEntities(bsp->entities);
        CHECK(brushes.size() >= 20);
    }

    // background02.bsp: 19 models, 91 displacements, 1629 faces
    {
        auto raw = vfs.ReadFile("maps/background02.bsp");
        REQUIRE(raw.has_value());
        auto bsp = slw::formats::ParseBsp(raw->data);
        REQUIRE(bsp.has_value());
        CHECK(bsp->version == 20);
        CHECK(bsp->usingHdr == true);
        CHECK(bsp->models.size() == 19);
        CHECK(bsp->dispInfos.size() == 91);
        CHECK(bsp->faces.size() == 1629);
        CHECK(!bsp->dispVerts.empty());
    }
}
