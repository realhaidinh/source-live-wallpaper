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
void append_le(std::vector<std::byte>& buf, const T& value) {
    const size_t old_size = buf.size();
    buf.resize(old_size + sizeof(T));
    std::memcpy(buf.data() + old_size, &value, sizeof(T));
}

void append_bytes(std::vector<std::byte>& buf, std::span<const std::byte> data) {
    buf.insert(buf.end(), data.begin(), data.end());
}

void append_str(std::vector<std::byte>& buf, std::string_view s) {
    const size_t old_size = buf.size();
    buf.resize(old_size + s.size());
    std::memcpy(buf.data() + old_size, s.data(), s.size());
}

std::vector<std::byte> wrap_source_lzma_lump(std::span<const std::byte> plain) {
    lzma_options_lzma opt{};
    REQUIRE(!lzma_lzma_preset(&opt, LZMA_PRESET_DEFAULT));
    opt.ext_flags = 0;

    lzma_filter filters[2] = { { LZMA_FILTER_LZMA1EXT, &opt }, { LZMA_VLI_UNKNOWN, nullptr } };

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
    append_str(out, "LZMA");
    append_le<uint32_t>(out, static_cast<uint32_t>(plain.size()));
    append_le<uint32_t>(out, static_cast<uint32_t>(stream.size()));
    append_bytes(out, props);
    append_bytes(out, stream);
    return out;
}

struct SyntheticBspBuilder {
    int32_t version = 20;
    int32_t map_revision = 7;
    std::array<std::vector<std::byte>, slw::formats::k_bsp_lump_count> lumps;
    std::array<int32_t, slw::formats::k_bsp_lump_count> lump_versions{};

    std::vector<std::byte> build() const {
        std::vector<std::byte> out;
        append_str(out, "VBSP");
        append_le<int32_t>(out, version);

        const size_t dir_offset = out.size();
        out.resize(dir_offset + slw::formats::k_bsp_lump_count * 16 + 4, std::byte{ 0 });
        std::memcpy(out.data() + dir_offset + slw::formats::k_bsp_lump_count * 16, &map_revision, sizeof(map_revision));

        for (size_t i = 0; i < slw::formats::k_bsp_lump_count; ++i) {
            if (lumps[i].empty()) continue;
            // Align to 4 bytes
            while (out.size() % 4 != 0)
                out.push_back(std::byte{ 0 });
            const int32_t ofs = static_cast<int32_t>(out.size());
            const int32_t len = static_cast<int32_t>(lumps[i].size());
            const int32_t ver = lump_versions[i];
            const uint32_t four_cc = 0;

            const size_t entry_ofs = dir_offset + i * 16;
            std::memcpy(out.data() + entry_ofs + 0, &ofs, 4);
            std::memcpy(out.data() + entry_ofs + 4, &len, 4);
            std::memcpy(out.data() + entry_ofs + 8, &ver, 4);
            std::memcpy(out.data() + entry_ofs + 12, &four_cc, 4);

            append_bytes(out, lumps[i]);
        }

        return out;
    }
};

std::vector<std::byte> make_face_bytes(int32_t light_offset, int16_t tex_info = 0) {
    std::vector<std::byte> b(56, std::byte{ 0 });
    std::memcpy(b.data() + 10, &tex_info, 2);
    int16_t disp_info = -1;
    std::memcpy(b.data() + 12, &disp_info, 2);
    b[16] = std::byte{ 0 }; // style 0 active
    b[17] = std::byte{ 255 };
    b[18] = std::byte{ 255 };
    b[19] = std::byte{ 255 };
    std::memcpy(b.data() + 20, &light_offset, 4);
    int32_t lm_size[2] = { 3, 3 }; // 4x4 luxels
    std::memcpy(b.data() + 36, lm_size, 8);
    return b;
}

} // namespace

TEST_CASE("Entity lump parsing: ESC & comma I/O outputs, camera + env_zoom, sky_camera, brush entities") {
    // Mix ESC (0x1B) output syntax (HL2 OB/20th) and comma syntax (classic)
    const std::string ent_text = "{\n"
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
                                 "\"OnMapSpawn\" \"cam_zoom\x1b"
                                 "Zoom\x1b\x1b"
                                 "0\x1b"
                                 "-1\"\n"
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

    auto parsed = slw::formats::parse_entity_lump(ent_text);
    REQUIRE(parsed.has_value());
    CHECK(parsed->entities.size() == 9);

    auto logic_autos = parsed->find_by_class_name("logic_auto");
    REQUIRE(logic_autos.size() == 1);
    REQUIRE(logic_autos[0]->outputs.size() == 2);
    CHECK(logic_autos[0]->outputs[0].target == "cam_zoom");
    CHECK(logic_autos[0]->outputs[0].input == "Zoom");
    CHECK(logic_autos[0]->outputs[0].times_to_fire == -1);
    CHECK(logic_autos[0]->outputs[1].target == "relay_a");
    CHECK(logic_autos[0]->outputs[1].input == "Trigger");
    CHECK(logic_autos[0]->outputs[1].parameter == "param1");
    CHECK(logic_autos[0]->outputs[1].delay == doctest::Approx(1.5f));
    CHECK(logic_autos[0]->outputs[1].times_to_fire == 1);

    // Camera looks from (0,0,100) to (100,0,0) -> +X, -Z => pitch = +45 deg (down), yaw = 0 deg
    auto cam = slw::formats::resolve_initial_camera(*parsed);
    REQUIRE(cam.has_value());
    CHECK(cam->has_target == true);
    CHECK(cam->angles.x == doctest::Approx(45.0f));
    CHECK(cam->angles.y == doctest::Approx(0.0f));
    CHECK(cam->fov_from_env_zoom == true);
    CHECK(cam->fov43 == doctest::Approx(54.0f));

    auto sky = slw::formats::extract_sky_camera(*parsed);
    REQUIRE(sky.has_value());
    CHECK(sky->scale == doctest::Approx(16.0f));
    CHECK(sky->fog_enabled == true);
    CHECK(sky->fog_color.r == doctest::Approx(1.0f));
    CHECK(sky->fog_color.g == doctest::Approx(128.0f / 255.0f));

    // trigger_multiple (*3) must be excluded; func_brush (*1, *2) kept with StartDisabled flag
    auto brushes = slw::formats::collect_renderable_brush_entities(*parsed);
    REQUIRE(brushes.size() == 2);
    CHECK(brushes[0].model_index == 1);
    CHECK(brushes[0].start_disabled == true);
    CHECK(brushes[1].model_index == 2);
    CHECK(brushes[1].start_disabled == false);
}

TEST_CASE("Synthetic VBSP v20: HDR/LDR pair selection, LZMA lump, PVS RLE, BSP tree traversal") {
    SyntheticBspBuilder b;

    // Entities lump compressed with Source LZMA header!
    const std::string ent_str = "{ \"classname\" \"worldspawn\" }\n";
    std::vector<std::byte> ent_raw(ent_str.size() + 1, std::byte{ 0 });
    std::memcpy(ent_raw.data(), ent_str.data(), ent_str.size());
    b.lumps[static_cast<size_t>(slw::formats::BspLump::Entities)] = wrap_source_lzma_lump(ent_raw);

    // Plane 0: X = 0 (normal = +X, dist = 0)
    auto& planes = b.lumps[static_cast<size_t>(slw::formats::BspLump::Planes)];
    append_le<float>(planes, 1.0f);
    append_le<float>(planes, 0.0f);
    append_le<float>(planes, 0.0f);
    append_le<float>(planes, 0.0f);
    append_le<int32_t>(planes, 0);

    // Node 0 splits space at X = 0: front (+X) -> leaf 0 (-(0+1)=-1), back (-X) -> leaf 1 (-(1+1)=-2)
    auto& nodes = b.lumps[static_cast<size_t>(slw::formats::BspLump::Nodes)];
    append_le<int32_t>(nodes, 0);  // plane_num
    append_le<int32_t>(nodes, -1); // child 0 -> leaf 0
    append_le<int32_t>(nodes, -2); // child 1 -> leaf 1
    nodes.resize(32, std::byte{ 0 });

    // Two v20 leaves (32 bytes each, lump version = 1): leaf 0 = cluster 0, leaf 1 = cluster 10
    b.lump_versions[static_cast<size_t>(slw::formats::BspLump::Leafs)] = 1;
    auto& leafs = b.lumps[static_cast<size_t>(slw::formats::BspLump::Leafs)];
    leafs.resize(64, std::byte{ 0 });
    int16_t c0 = 0, c10 = 10;
    std::memcpy(leafs.data() + 4, &c0, 2);
    std::memcpy(leafs.data() + 32 + 4, &c10, 2);

    // Visibility: 12 clusters (row_bytes = 2)
    // Cluster 0 sees cluster 10 (byte 0 = 0x00 -> RLE [0x00, 0x01], byte 1 = 0x04 -> bit 2 = cluster 10)
    // Other clusters see nothing (RLE [0x00, 0x02])
    auto& vis = b.lumps[static_cast<size_t>(slw::formats::BspLump::Visibility)];
    const int32_t num_clusters = 12;
    append_le<int32_t>(vis, num_clusters);
    const int32_t data_start = 4 + num_clusters * 8;
    const int32_t c0_ofs = data_start;
    const int32_t empty_ofs = data_start + 3;
    for (int32_t c = 0; c < num_clusters; ++c) {
        append_le<int32_t>(vis, (c == 0) ? c0_ofs : empty_ofs);
        append_le<int32_t>(vis, (c == 0) ? c0_ofs : empty_ofs);
    }
    vis.push_back(std::byte{ 0x00 });
    vis.push_back(std::byte{ 0x01 }); // 1 zero byte (clusters 0..7 invisible)
    vis.push_back(std::byte{ 0x04 }); // cluster 10 visible
    vis.push_back(std::byte{ 0x00 });
    vis.push_back(std::byte{ 0x02 }); // 2 zero bytes

    // TexData + String table + TexInfo
    auto& str_data = b.lumps[static_cast<size_t>(slw::formats::BspLump::TexDataStringData)];
    append_str(str_data, "BRICK/WALL01");
    str_data.push_back(std::byte{ 0 });
    append_le<int32_t>(b.lumps[static_cast<size_t>(slw::formats::BspLump::TexDataStringTable)], 0);

    auto& tex_data = b.lumps[static_cast<size_t>(slw::formats::BspLump::TexData)];
    tex_data.resize(32, std::byte{ 0 });
    auto& tex_info = b.lumps[static_cast<size_t>(slw::formats::BspLump::TexInfo)];
    tex_info.resize(72, std::byte{ 0 });

    // LDR face (light_offset=0) + LDR lighting (r=100, exp=0)
    b.lumps[static_cast<size_t>(slw::formats::BspLump::Faces)] = make_face_bytes(0);
    auto& ldr_light = b.lumps[static_cast<size_t>(slw::formats::BspLump::Lighting)];
    ldr_light = { std::byte{ 100 }, std::byte{ 50 }, std::byte{ 25 }, std::byte{ 0 } };

    // HDR face (light_offset=4) + HDR lighting (2 samples, sample 1 has r=255, exp=2)
    b.lumps[static_cast<size_t>(slw::formats::BspLump::FacesHdr)] = make_face_bytes(4);
    auto& hdr_light = b.lumps[static_cast<size_t>(slw::formats::BspLump::LightingHdr)];
    hdr_light = { std::byte{ 10 },  std::byte{ 10 },  std::byte{ 10 }, std::byte{ 0 },
                  std::byte{ 255 }, std::byte{ 128 }, std::byte{ 0 },  std::byte{ 2 } };

    // Model 0 (worldspawn): head_node=0, first_face=0, num_faces=1
    auto& models = b.lumps[static_cast<size_t>(slw::formats::BspLump::Models)];
    models.resize(48, std::byte{ 0 });
    int32_t num_faces = 1;
    std::memcpy(models.data() + 44, &num_faces, 4);

    const auto bsp_bytes = b.build();

    // 1. Default parse selects synchronized HDR pair
    auto hdr_res = slw::formats::parse_bsp(bsp_bytes);
    REQUIRE(hdr_res.has_value());
    CHECK(hdr_res->version == 20);
    CHECK(hdr_res->using_hdr == true);
    REQUIRE(hdr_res->faces.size() == 1);
    CHECK(hdr_res->faces[0].light_offset == 4);
    REQUIRE(hdr_res->lighting.size() == 2);
    CHECK(hdr_res->lighting[1].exponent == 2);
    CHECK(slw::formats::color_rgb_exp32_to_linear(hdr_res->lighting[1]).r == doctest::Approx(4.0f));
    CHECK(hdr_res->get_face_material_name(hdr_res->faces[0]) == "BRICK/WALL01");
    CHECK(hdr_res->entities.entities.size() == 1);

    // BSP traversal & PVS
    CHECK(hdr_res->find_leaf_for_point({ 10.0f, 0.0f, 0.0f }) == 0);
    CHECK(hdr_res->find_leaf_for_point({ -10.0f, 0.0f, 0.0f }) == 1);
    CHECK(hdr_res->visibility.is_cluster_visible(0, 10) == true);
    CHECK(hdr_res->visibility.is_cluster_visible(0, 1) == false);
    CHECK(hdr_res->visibility.is_cluster_visible(10, 0) == false);

    // 2. prefer_hdr = false selects synchronized LDR pair (never mixed)
    slw::formats::BspParseOptions ldr_opt{};
    ldr_opt.prefer_hdr = false;
    auto ldr_res = slw::formats::parse_bsp(bsp_bytes, ldr_opt);
    REQUIRE(ldr_res.has_value());
    CHECK(ldr_res->using_hdr == false);
    REQUIRE(ldr_res->faces.size() == 1);
    CHECK(ldr_res->faces[0].light_offset == 0);
    REQUIRE(ldr_res->lighting.size() == 1);
    CHECK(ldr_res->lighting[0].r == 100);
}

TEST_CASE("Optional real HL2 background05 / background01 / background02 BSP validation against S3 survey") {
    auto hl2_dir = slw::vfs::find_hl2_game_dir();
    if (!hl2_dir) {
        return; // Clean skip if HL2 is not installed
    }

    slw::vfs::FileSystem vfs;
    REQUIRE(vfs.mount_game_directory(*hl2_dir).has_value());

    // background05.bsp: 10 models, 0 displacements, 673 faces, HDR active, 0 sky_camera
    {
        auto raw = vfs.read_file("maps/background05.bsp");
        REQUIRE(raw.has_value());
        auto bsp = slw::formats::parse_bsp(raw->data);
        REQUIRE(bsp.has_value());
        CHECK(bsp->version == 20);
        CHECK(bsp->using_hdr == true);
        CHECK(bsp->models.size() == 10);
        CHECK(bsp->disp_infos.empty());
        CHECK(bsp->faces.size() == 673);
        CHECK(!slw::formats::extract_sky_camera(bsp->entities).has_value());

        auto cam = slw::formats::resolve_initial_camera(bsp->entities);
        REQUIRE(cam.has_value());
        CHECK(cam->has_target == true);
        CHECK(bsp->find_leaf_for_point(cam->origin) >= 0);

        // Verify BSP pakfile extraction + VFS mount round-trip
        auto pak_bytes = slw::formats::extract_bsp_pakfile(raw->data);
        REQUIRE(pak_bytes.has_value());
        CHECK(!pak_bytes->empty());
        REQUIRE(vfs.mount_pakfile(std::move(*pak_bytes)).has_value());
        vfs.unmount_pakfile();
    }

    // background01.bsp: 32 models, 0 displacements, 1811 faces, 1 sky_camera (scale 16)
    {
        auto raw = vfs.read_file("maps/background01.bsp");
        REQUIRE(raw.has_value());
        auto bsp = slw::formats::parse_bsp(raw->data);
        REQUIRE(bsp.has_value());
        CHECK(bsp->version == 20);
        CHECK(bsp->using_hdr == true);
        CHECK(bsp->models.size() == 32);
        CHECK(bsp->disp_infos.empty());
        CHECK(bsp->faces.size() == 1811);

        auto sky = slw::formats::extract_sky_camera(bsp->entities);
        REQUIRE(sky.has_value());
        CHECK(sky->scale == doctest::Approx(16.0f));
        CHECK(sky->fog_enabled == true);

        auto brushes = slw::formats::collect_renderable_brush_entities(bsp->entities);
        CHECK(brushes.size() >= 20);
    }

    // background02.bsp: 19 models, 91 displacements, 1629 faces
    {
        auto raw = vfs.read_file("maps/background02.bsp");
        REQUIRE(raw.has_value());
        auto bsp = slw::formats::parse_bsp(raw->data);
        REQUIRE(bsp.has_value());
        CHECK(bsp->version == 20);
        CHECK(bsp->using_hdr == true);
        CHECK(bsp->models.size() == 19);
        CHECK(bsp->disp_infos.size() == 91);
        CHECK(bsp->faces.size() == 1629);
        CHECK(!bsp->disp_verts.empty());
    }
}
