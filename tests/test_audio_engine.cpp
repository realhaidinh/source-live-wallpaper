#include <doctest/doctest.h>

#include "slw/audio/audio_engine.hpp"
#include "slw/audio/steam_audio_acoustics.hpp"
#include "slw/audio/steam_audio_loader.hpp"
#include "slw/core/binary_reader.hpp"
#include "slw/core/string_util.hpp"
#include "slw/formats/ani.hpp"
#include "slw/formats/audio_scripts.hpp"
#include "slw/formats/bsp.hpp"
#include "slw/formats/entity.hpp"
#include "slw/formats/keyvalues.hpp"
#include "slw/formats/surface_properties.hpp"
#include "slw/formats/vcd.hpp"
#include "slw/formats/vmt.hpp"
#include "slw/sim/nav_collision.hpp"
#include "slw/sim/sim_world.hpp"
#include "slw/sim/sim_components.hpp"
#include <entt/entity/registry.hpp>
#include "slw/vfs/steam.hpp"
#include "slw/vfs/vfs.hpp"
#ifdef _WIN32
#include "slw/host/audio_mute_watcher.hpp"
#endif

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

// Helper to synthesize a minimal RIFF/WAVE PCM16 buffer with optional extra chunks (smpl / cue ).
std::vector<std::byte> build_synthetic_wav(uint32_t sample_rate, uint16_t channels,
                                           const std::vector<int16_t>& samples,
                                           const std::vector<std::byte>& extra_chunks = {}) {
    slw::util::BinaryWriter w;
    w.write_bytes("RIFF", 4);
    const uint32_t placeholder_size = 0;
    w.write_pod(placeholder_size);
    w.write_bytes("WAVE", 4);

    // fmt chunk
    w.write_bytes("fmt ", 4);
    const uint32_t fmt_size = 16;
    const uint16_t audio_fmt = 1; // PCM
    const uint16_t bits_per_sample = 16;
    const uint16_t block_align = static_cast<uint16_t>(channels * (bits_per_sample / 8));
    const uint32_t byte_rate = sample_rate * block_align;
    w.write_pod(fmt_size);
    w.write_pod(audio_fmt);
    w.write_pod(channels);
    w.write_pod(sample_rate);
    w.write_pod(byte_rate);
    w.write_pod(block_align);
    w.write_pod(bits_per_sample);

    // data chunk
    w.write_bytes("data", 4);
    const uint32_t data_size = static_cast<uint32_t>(samples.size() * sizeof(int16_t));
    w.write_pod(data_size);
    if (!samples.empty()) {
        w.write_bytes(samples.data(), data_size);
    }
    if ((data_size & 1u) != 0u) {
        const uint8_t pad = 0;
        w.write_pod(pad);
    }

    if (!extra_chunks.empty()) {
        w.write_bytes(extra_chunks.data(), extra_chunks.size());
    }

    std::vector<std::byte> bytes = w.take_bytes();
    const uint32_t riff_size = static_cast<uint32_t>(bytes.size() - 8u);
    std::memcpy(bytes.data() + 4, &riff_size, sizeof(riff_size));
    return bytes;
}

std::pair<float, float> compute_stereo_rms(const std::vector<float>& interleaved) {
    double sum_l = 0.0;
    double sum_r = 0.0;
    const size_t frames = interleaved.size() / 2u;
    for (size_t i = 0; i < frames; ++i) {
        sum_l += static_cast<double>(interleaved[i * 2u]) * interleaved[i * 2u];
        sum_r += static_cast<double>(interleaved[i * 2u + 1u]) * interleaved[i * 2u + 1u];
    }
    const float rms_l = frames > 0 ? static_cast<float>(std::sqrt(sum_l / static_cast<double>(frames))) : 0.0f;
    const float rms_r = frames > 0 ? static_cast<float>(std::sqrt(sum_r / static_cast<double>(frames))) : 0.0f;
    return { rms_l, rms_r };
}

} // namespace

TEST_CASE("Audio Formats: VMT $surfaceprop and $surfaceprop2 parsing") {
    constexpr std::string_view k_vmt = R"(
"WorldVertexTransition"
{
    "$basetexture" "nature/dirtfloor006a"
    "$basetexture2" "nature/grassfloor002a"
    "$surfaceprop" "Concrete"
    "$surfaceprop2" "Grass_Dry"
}
)";
    auto mat = slw::formats::parse_vmt_raw(k_vmt, "materials/nature/blend_test.vmt");
    REQUIRE(mat.has_value());
    CHECK(mat->surface_prop == "concrete");
    CHECK(mat->surface_prop2 == "grass_dry");
}

TEST_CASE("Audio Formats: SurfacePropertyTable parsing, inheritance, cycle guard, and presets") {
    constexpr std::string_view k_surf = R"(
"default"
{
    "stepleft" "Default.StepLeft"
    "stepright" "Default.StepRight"
    "impacthard" "Default.ImpactHard"
    "impactsoft" "Default.ImpactSoft"
}
"concrete"
{
    "base" "default"
    "stepleft" "Concrete.StepLeft"
    "stepright" "Concrete.StepRight"
}
"concrete_wet"
{
    "base" "concrete"
    "runleft" "Concrete.RunLeft"
}
"glass"
{
    "base" "default"
    "stepleft" "Glass.StepLeft"
}
"cycle_a"
{
    "base" "cycle_b"
    "stepleft" "CycleA.StepLeft"
}
"cycle_b"
{
    "base" "cycle_a"
    "stepright" "CycleB.StepRight"
}
)";
    slw::formats::SurfacePropertyTable table;
    auto res = slw::formats::parse_surface_properties_file(k_surf, table);
    REQUIRE(res.has_value());
    table.resolve_inheritance();

    const auto* wet = table.find("CONCRETE_WET");
    REQUIRE(wet != nullptr);
    CHECK(wet->step_left == "Concrete.StepLeft");
    CHECK(wet->step_right == "Concrete.StepRight");
    CHECK(wet->run_left == "Concrete.RunLeft");
    CHECK(wet->impact_hard == "Default.ImpactHard");
    CHECK(wet->acoustic_preset == slw::formats::AcousticMaterialPreset::Concrete);

    const auto* glass = table.find("glass");
    REQUIRE(glass != nullptr);
    CHECK(glass->acoustic_preset == slw::formats::AcousticMaterialPreset::Glass);

    // Cycle guard terminates cleanly without infinite loop
    const auto* cyc = table.find("cycle_a");
    REQUIRE(cyc != nullptr);
    CHECK(cyc->step_left == "CycleA.StepLeft");
    CHECK(cyc->step_right == "CycleB.StepRight");
}

TEST_CASE("Audio Formats: MDL SequenceEvent parsing (legacy, new-style, and bounds checks)") {
    // Build a minimal synthetic MDL v44 header + 1 sequence + 2 mstudioevent_t entries
    std::vector<std::byte> mdl(1024, std::byte{ 0 });
    auto put_i32 = [&](size_t off, int32_t v) { std::memcpy(mdl.data() + off, &v, 4); };
    auto put_f32 = [&](size_t off, float v) { std::memcpy(mdl.data() + off, &v, 4); };
    auto put_str = [&](size_t off, std::string_view s) {
        std::memcpy(mdl.data() + off, s.data(), s.size());
        mdl[off + s.size()] = std::byte{ 0 };
    };

    std::memcpy(mdl.data(), "IDST", 4);
    put_i32(4, 44);  // version
    put_i32(188, 1); // num_local_seq
    put_i32(192, 400); // local_seq_index

    constexpr size_t k_so = 400;
    constexpr size_t k_ev_base = 640; // 240 bytes after k_so (seqdesc is 212 bytes)
    put_i32(k_so + 4, 212);  // label_off -> 612
    put_str(k_so + 212, "walk_all");
    put_i32(k_so + 24, 2);   // numevents
    put_i32(k_so + 28, static_cast<int32_t>(k_ev_base - k_so)); // eventindex

    // Event 0: legacy numeric ID 5004 (AE_CL_PLAYSOUND) with stale nonzero szeventindex (must NOT populate event_name!)
    put_f32(k_ev_base + 0, 0.25f);
    put_i32(k_ev_base + 4, 5004);
    put_i32(k_ev_base + 8, 0);
    put_str(k_ev_base + 12, "NPC_Crow.Flap");
    put_i32(k_ev_base + 76, 160); // stale offset pointing to "AE_NPC_LEFTFOOT"

    // Event 1: new-style string event (1 << 10)
    constexpr size_t k_ev1 = k_ev_base + 80;
    put_f32(k_ev1 + 0, 0.75f);
    put_i32(k_ev1 + 4, 0);
    put_i32(k_ev1 + 8, 1 << 10);
    put_str(k_ev1 + 12, "concrete");
    put_i32(k_ev1 + 76, 80); // szeventindex -> k_ev1 + 80 = 800
    put_str(k_ev1 + 80, "AE_NPC_LEFTFOOT");

    auto skel = slw::formats::parse_model_skeleton("models/test.mdl", mdl);
    REQUIRE(skel.has_value());
    REQUIRE(skel->sequences.size() == 1u);
    REQUIRE(skel->sequences[0].events.size() == 2u);
    CHECK(skel->sequences[0].events[0].cycle == doctest::Approx(0.25f));
    CHECK(skel->sequences[0].events[0].event == 5004);
    CHECK(skel->sequences[0].events[0].options == "NPC_Crow.Flap");
    CHECK(skel->sequences[0].events[0].event_name.empty());
    CHECK(skel->sequences[0].events[1].cycle == doctest::Approx(0.75f));
    CHECK(skel->sequences[0].events[1].event_name == "AE_NPC_LEFTFOOT");
    CHECK(skel->sequences[0].events[1].options == "concrete");

    // Out-of-bounds event count/index is safely ignored (0 events, no crash)
    put_i32(k_so + 24, 99999);
    auto skel_oob = slw::formats::parse_model_skeleton("models/test_oob.mdl", mdl);
    REQUIRE(skel_oob.has_value());
    REQUIRE(skel_oob->sequences.size() == 1u);
    CHECK(skel_oob->sequences[0].events.empty());
}

TEST_CASE("Audio Formats: text .vcd and binary bvcd / scenes.image parsing") {
    // 1. Text .vcd speak extraction
    constexpr std::string_view k_vcd_text = R"(
// Choreo version 1
actor "citizen"
{
  channel "voice"
  {
    event speak "vo/trainyard/cit_hall_01.wav"
    {
      time 0.500000 2.750000
      param "npc/citizen/hi01.wav"
      fixedlength
      cctype "cc_master"
      cctoken ""
    }
    event gesture "g_nod"
    {
      time 1.000000 1.500000
      param "g_nod"
    }
  }
}
)";
    auto parsed_text = slw::formats::parse_vcd_text(k_vcd_text);
    REQUIRE(parsed_text.has_value());
    REQUIRE(parsed_text->speak_events.size() == 1u);
    CHECK(parsed_text->speak_events[0].actor_name == "citizen");
    CHECK(parsed_text->speak_events[0].sound_name == "npc/citizen/hi01.wav");
    CHECK(parsed_text->speak_events[0].start_time == doctest::Approx(0.5f));
    CHECK(parsed_text->speak_events[0].end_time == doctest::Approx(2.75f));
    CHECK(parsed_text->duration >= 2.75f);

    // 2. Synthetic VCCD v2 scenes.image with uncompressed bvcd entry
    const std::vector<std::string> strings = { "gman", "voice", "ev_speak", "vo/gman_misc/gman_riseshine.wav" };
    slw::util::BinaryWriter bvcd;
    bvcd.write_bytes("bvcd", 4);
    bvcd.write_pod<uint8_t>(4u);          // version
    bvcd.write_pod<uint32_t>(0x12345678u); // crc
    bvcd.write_pod<uint8_t>(0u);          // 0 global events
    bvcd.write_pod<uint8_t>(1u);          // 1 actor
    bvcd.write_pod<uint16_t>(0u);         // actor name string idx ("gman")
    bvcd.write_pod<uint8_t>(1u);          // 1 channel
    bvcd.write_pod<uint16_t>(1u);         // channel name string idx ("voice")
    bvcd.write_pod<uint8_t>(1u);          // 1 event
    bvcd.write_pod<uint8_t>(2u);          // event type = SPEAK (2)
    bvcd.write_pod<uint16_t>(2u);         // event name idx
    bvcd.write_pod<float>(1.25f);         // start time
    bvcd.write_pod<float>(4.50f);         // end time
    bvcd.write_pod<uint16_t>(3u);         // param1 (sound name idx)
    bvcd.write_pod<uint16_t>(0xFFFFu);    // param2
    bvcd.write_pod<uint16_t>(0xFFFFu);    // param3
    bvcd.write_pod<uint8_t>(0u);          // ramp count
    bvcd.write_pod<uint8_t>(0u);          // flags
    bvcd.write_pod<float>(0.0f);          // dist_to_target
    bvcd.write_pod<uint8_t>(0u);          // relative tags
    bvcd.write_pod<uint8_t>(0u);          // flex timing tags
    bvcd.write_pod<uint8_t>(0u);          // absolute tags (playback)
    bvcd.write_pod<uint8_t>(0u);          // absolute tags (shifted)
    bvcd.write_pod<uint8_t>(0u);          // using_rel_tag
    bvcd.write_pod<uint8_t>(0u);          // flex animations
    bvcd.write_pod<uint8_t>(0u);          // cc type
    bvcd.write_pod<uint16_t>(0xFFFFu);    // cc token
    bvcd.write_pod<uint8_t>(0u);          // cc flags
    bvcd.write_pod<uint8_t>(1u);          // channel active
    bvcd.write_pod<uint8_t>(1u);          // actor active
    const auto bvcd_bytes = bvcd.take_bytes();

    // Build VCCD v2 image
    slw::util::BinaryWriter img;
    const uint32_t num_scenes = 1u;
    const uint32_t num_strings = static_cast<uint32_t>(strings.size());
    const uint32_t scene_entry_offset = 20u + num_strings * 4u;
    const uint32_t string_pool_offset = scene_entry_offset + num_scenes * 16u;
    std::vector<uint32_t> str_offsets;
    uint32_t cur_str_off = string_pool_offset;
    for (const auto& s : strings) {
        str_offsets.push_back(cur_str_off);
        cur_str_off += static_cast<uint32_t>(s.size() + 1u);
    }
    const uint32_t data_offset = cur_str_off;

    img.write_bytes("VSIF", 4);
    img.write_pod<uint32_t>(2u);
    img.write_pod<uint32_t>(num_scenes);
    img.write_pod<uint32_t>(num_strings);
    img.write_pod<uint32_t>(scene_entry_offset);
    for (uint32_t off : str_offsets) img.write_pod<uint32_t>(off);

    const uint32_t crc = slw::formats::valve_scene_crc32("scenes/test/intro.vcd");
    img.write_pod<uint32_t>(crc);
    img.write_pod<uint32_t>(data_offset);
    img.write_pod<uint32_t>(static_cast<uint32_t>(bvcd_bytes.size()));
    img.write_pod<uint32_t>(0u); // summary offset
    for (const auto& s : strings) {
        img.write_bytes(s.data(), s.size());
        img.write_pod<uint8_t>(0u);
    }
    img.write_bytes(bvcd_bytes.data(), bvcd_bytes.size());

    slw::formats::ScenesImage si;
    auto load_res = si.load_from_bytes(img.take_bytes());
    REQUIRE(load_res.has_value());
    auto scene = si.find_and_parse("SCENES\\test\\intro.vcd");
    REQUIRE(scene.has_value());
    REQUIRE(scene->speak_events.size() == 1u);
    CHECK(scene->speak_events[0].actor_name == "gman");
    CHECK(scene->speak_events[0].sound_name == "vo/gman_misc/gman_riseshine.wav");
    CHECK(scene->speak_events[0].start_time == doctest::Approx(1.25f));
    CHECK(scene->speak_events[0].end_time == doctest::Approx(4.50f));

    // Malformed scenes.image fails safely
    std::vector<std::byte> junk(16, std::byte{ 0xAA });
    slw::formats::ScenesImage bad_si;
    CHECK(!bad_si.load_from_bytes(junk).has_value());

    // String-table aliasing DoS bomb (40000 strings aliasing one 1023-byte string > 16 MiB total) is rejected
    {
        slw::util::BinaryWriter bomb;
        const uint32_t n_str = 40000u;
        const uint32_t entry_off = 20u + n_str * 4u;
        bomb.write_bytes("VSIF", 4);
        bomb.write_pod<uint32_t>(2u);
        bomb.write_pod<uint32_t>(0u);
        bomb.write_pod<uint32_t>(n_str);
        bomb.write_pod<uint32_t>(entry_off);
        for (uint32_t i = 0; i < n_str; ++i) bomb.write_pod<uint32_t>(entry_off);
        std::string big_s(1023u, 'A');
        bomb.write_bytes(big_s.data(), big_s.size());
        bomb.write_pod<uint8_t>(0u);
        slw::formats::ScenesImage bomb_si;
        auto br = bomb_si.load_from_bytes(bomb.take_bytes());
        CHECK(!br.has_value());
        if (!br.has_value()) CHECK(br.error().code == slw::ErrorCode::OutOfBounds);
    }
}

TEST_CASE("Audio Formats: Real HL2 surfaceproperties, MDL sequence events, and scenes.image" * doctest::test_suite("integration")) {
    auto hl2_dir = slw::vfs::find_hl2_game_dir();
    if (!hl2_dir) {
        MESSAGE("Skipping real HL2 audio format integration test (HL2 not installed)");
        return;
    }

    slw::vfs::FileSystem vfs;
    REQUIRE(vfs.mount_game_directory(*hl2_dir).has_value());

    // 1. surfaceproperties.txt
    auto surf_res = slw::formats::load_surface_properties_from_vfs(vfs);
    REQUIRE(surf_res.has_value());
    CHECK(surf_res->size() > 20u);
    CHECK(!surf_res->resolve_footstep_sound("concrete", true).empty());
    CHECK(!surf_res->resolve_footstep_sound("metal", false).empty());
    CHECK(surf_res->resolve_acoustic_preset("concrete") == slw::formats::AcousticMaterialPreset::Concrete);

    // 2. MDL sequence events on crow.mdl and gman.mdl (with $includemodel)
    auto crow_res = slw::formats::load_model_skeleton_from_vfs(vfs, "models/crow.mdl", true);
    if (crow_res.has_value()) {
        size_t total_events = 0;
        for (const auto& seq : crow_res->sequences) total_events += seq.events.size();
        MESSAGE("crow.mdl sequences=" << crow_res->sequences.size() << " total_events=" << total_events);
        CHECK(total_events > 0u);
    }

    auto gman_res = slw::formats::load_model_skeleton_from_vfs(vfs, "models/gman.mdl", true);
    if (gman_res.has_value()) {
        size_t total_events = 0;
        for (const auto& seq : gman_res->sequences) total_events += seq.events.size();
        MESSAGE("gman.mdl sequences=" << gman_res->sequences.size() << " total_events=" << total_events);
        CHECK(total_events > 0u);
    }

    // 3. scenes/scenes.image + real logic_choreographed_scene from background01.bsp
    slw::formats::ScenesImage si;
    auto si_res = si.load_from_vfs(vfs);
    REQUIRE(si_res.has_value());
    MESSAGE("scenes.image loaded: " << si.scene_count() << " scenes");
    CHECK(si.scene_count() > 100u);

    if (auto bsp_file = vfs.read_file("maps/background01.bsp")) {
        if (auto bsp = slw::formats::parse_bsp(bsp_file->data)) {
            size_t found_scenes = 0;
            size_t parsed_scenes = 0;
            size_t total_speaks = 0;
            for (const auto& ent : bsp->entities.entities) {
                if (slw::util::equals_ignore_case(ent.class_name(), "logic_choreographed_scene")) {
                    if (auto sf = ent.find_string("SceneFile"); sf && !sf->empty()) {
                        ++found_scenes;
                        auto sc = si.find_and_parse(*sf);
                        if (sc.has_value()) {
                            ++parsed_scenes;
                            total_speaks += sc->speak_events.size();
                        } else {
                            MESSAGE("Scene '" << *sf << "' failed in scenes.image: " << sc.error().message);
                        }
                    }
                }
            }
            MESSAGE("background01 logic_choreographed_scene: found=" << found_scenes << " parsed=" << parsed_scenes
                                                                     << " total_speaks=" << total_speaks);
            if (found_scenes > 0u) {
                CHECK(parsed_scenes > 0u);
            }
        }
    }
}

TEST_CASE("Audio Sim: HL2 numeric MDL events (6004..6007, 1004), bird events, and npc_cscanner AI audio") {
    slw::formats::EntityList list;
    {
        slw::formats::Entity cit;
        cit.properties.push_back({ "classname", "npc_citizen" });
        cit.properties.push_back({ "targetname", "cit1" });
        cit.properties.push_back({ "origin", "100 0 0" });
        list.entities.push_back(std::move(cit));

        slw::formats::Entity scan;
        scan.properties.push_back({ "classname", "npc_cscanner" });
        scan.properties.push_back({ "targetname", "scan1" });
        scan.properties.push_back({ "origin", "150 0 80" });
        list.entities.push_back(std::move(scan));

        slw::formats::Entity bird;
        bird.properties.push_back({ "classname", "npc_pigeon" });
        bird.properties.push_back({ "targetname", "pigeon1" });
        bird.properties.push_back({ "origin", "120 20 0" });
        list.entities.push_back(std::move(bird));
    }

    slw::sim::SimWorld world;
    world.load(list, {});

    // Attach a skeleton with HL2 numeric events 6004, 6005, 6006, 6007 and 1004
    slw::formats::ParsedSkeleton skel;
    skel.bones.push_back({});
    slw::formats::AnimClip clip;
    clip.name = "walk_clip";
    clip.fps = 30.0f;
    clip.flags = slw::formats::k_studio_looping;
    clip.num_frames = 31u; // 1.0 s
    skel.anims.push_back(clip);
    slw::formats::SequenceDesc seq;
    seq.name = "walk_all";
    seq.flags = slw::formats::k_studio_looping;
    seq.anim_indices = { 0 };
    seq.events.push_back(slw::formats::SequenceEvent{ 0.20f, 6006, 0, "NPC_Citizen", "" });
    seq.events.push_back(slw::formats::SequenceEvent{ 0.40f, 6007, 0, "NPC_Citizen", "" });
    seq.events.push_back(slw::formats::SequenceEvent{ 0.60f, 6004, 0, "NPC_MetroPolice", "" });
    seq.events.push_back(slw::formats::SequenceEvent{ 0.80f, 1004, 0, "npc_citizen.uhoh", "" });
    skel.sequences.push_back(std::move(seq));

    slw::formats::ParsedSkeleton bird_skel;
    bird_skel.bones.push_back({});
    bird_skel.anims.push_back(clip);
    slw::formats::SequenceDesc bseq;
    bseq.name = "hop";
    bseq.flags = slw::formats::k_studio_looping;
    bseq.anim_indices = { 0 };
    bseq.events.push_back(slw::formats::SequenceEvent{ 0.25f, 0, slw::formats::k_ae_type_new_style, "", "AE_CROW_HOP" });
    bseq.events.push_back(
        slw::formats::SequenceEvent{ 0.75f, 0, slw::formats::k_ae_type_new_style, "", "AE_CROW_TAKEOFF" });
    bird_skel.sequences.push_back(std::move(bseq));

    std::vector<slw::formats::ParsedSkeleton> skels = { skel, bird_skel };
    std::vector<slw::sim::EntitySkeletonBinding> bindings = {
        { 0u, 0u, 0, false, false, 1.0f },
        { 2u, 1u, 0, false, false, 1.0f },
    };
    world.set_skeleton_data(skels, bindings);

    uint32_t footstep_count = 0;
    bool saw_1004 = false;
    bool saw_scanner_loop = false;
    bool saw_scanner_chirp = false;
    bool saw_bird_hop = false;
    bool saw_bird_flap = false;
    bool saw_pigeon_idle = false;
    uint64_t last_seq = 0;
    slw::sim::SimSnapshot snap;

    for (int i = 0; i < 200; ++i) { // 10 seconds @ 20 Hz
        world.step(0.05);
        world.write_snapshot(snap);
        for (const auto& ev : snap.sound_events) {
            if (ev.event_seq <= last_seq) continue;
            last_seq = ev.event_seq;
            std::string_view sn(ev.sound_name.data());
            if (ev.is_footstep) ++footstep_count;
            if (slw::util::equals_ignore_case(sn, "npc_citizen.uhoh")) saw_1004 = true;
            if (slw::util::equals_ignore_case(sn, "NPC_CScanner.FlyLoop") && ev.is_looping) saw_scanner_loop = true;
            if (slw::util::equals_ignore_case(sn, "NPC_CScanner.Idle") ||
                slw::util::equals_ignore_case(sn, "NPC_CScanner.TakePhoto")) {
                saw_scanner_chirp = true;
            }
            if (slw::util::equals_ignore_case(sn, "NPC_Crow.Hop")) saw_bird_hop = true;
            if (slw::util::equals_ignore_case(sn, "NPC_Crow.Flap")) saw_bird_flap = true;
            if (slw::util::equals_ignore_case(sn, "NPC_Pigeon.Idle")) saw_pigeon_idle = true;
        }
    }

    CHECK(footstep_count >= 3u);
    CHECK(saw_1004);
    CHECK(saw_scanner_loop);
    CHECK(saw_scanner_chirp);
    CHECK(saw_bird_hop);
    CHECK(saw_bird_flap);
    CHECK(saw_pigeon_idle);
}

TEST_CASE("Audio End-to-End: Real HL2 background01 produces audible NpcSfx audio" * doctest::test_suite("integration")) {
    auto hl2_dir = slw::vfs::find_hl2_game_dir();
    if (!hl2_dir) {
        MESSAGE("Skipping real HL2 background01 NPC audio test (HL2 not installed)");
        return;
    }

    slw::vfs::FileSystem vfs;
    REQUIRE(vfs.mount_game_directory(*hl2_dir).has_value());
    auto bsp_file = vfs.read_file("maps/background01.bsp");
    REQUIRE(bsp_file.has_value());
    auto bsp = slw::formats::parse_bsp(bsp_file->data);
    REQUIRE(bsp.has_value());

    // Load skeletons for citizen, metropolice, pigeon, scanner entities
    std::vector<slw::formats::ParsedSkeleton> skels;
    std::vector<slw::sim::EntitySkeletonBinding> bindings;
    std::vector<std::string> extra_keys;
    for (uint32_t i = 0; i < bsp->entities.entities.size(); ++i) {
        const auto& ent = bsp->entities.entities[i];
        const auto cls = ent.class_name();
        if (!slw::util::starts_with_ignore_case(cls, "npc_")) continue;
        std::string mdl(ent.find_string("model").value_or(""));
        if (mdl.empty()) {
            if (slw::util::equals_ignore_case(cls, "npc_metropolice"))
                mdl = "models/police.mdl";
            else if (slw::util::equals_ignore_case(cls, "npc_cscanner"))
                mdl = "models/combine_scanner.mdl";
            else if (slw::util::equals_ignore_case(cls, "npc_pigeon"))
                mdl = "models/pigeon.mdl";
            else if (slw::util::equals_ignore_case(cls, "npc_crow"))
                mdl = "models/crow.mdl";
        }
        if (mdl.empty()) continue;
        auto sk = slw::formats::load_model_skeleton_from_vfs(vfs, mdl, true);
        if (!sk) continue;
        const uint32_t sidx = static_cast<uint32_t>(skels.size());
        skels.push_back(std::move(*sk));
        bindings.push_back({ i, sidx, 0, false, false, 1.0f });
    }

    slw::sim::SimWorld world;
    world.load(bsp->entities, {});
    world.set_skeleton_data(skels, bindings);

    slw::audio::AudioEngine engine;
    slw::audio::AudioConfig acfg{};
    acfg.open_device = false;
    acfg.enabled = true;
    acfg.volume = 1.0f;
    // Mute Ambience and Music so we strictly verify NpcSfx + Dialogue!
    acfg.ambience_volume = 0.0f;
    acfg.music_volume = 0.0f;
    acfg.sfx_volume = 1.0f;
    acfg.dialogue_volume = 1.0f;
    acfg.acoustics_quality = slw::AcousticsQuality::Off;
    REQUIRE(engine.init(acfg).has_value());
    REQUIRE(engine.load_map_audio(vfs, bsp->entities, &*bsp, "background01", {}, extra_keys).has_value());

    slw::sim::SimSnapshot snap;
    std::vector<float> mix_buf(2400u * 2u, 0.0f); // 50 ms @ 48 kHz
    double max_chunk_rms = 0.0;
    uint32_t npc_events_seen = 0;
    uint32_t dialogue_events_seen = 0;
    bool scanner_spawned_visible = false;
    uint64_t last_seq = 0;

    // Identify template entity ID of pathscanner_1_scanner so we can verify its spawned clone is visible
    uint32_t scanner_tpl_id = UINT32_MAX;
    for (uint32_t i = 0; i < bsp->entities.entities.size(); ++i) {
        if (slw::util::equals_ignore_case(bsp->entities.entities[i].target_name(), "pathscanner_1_scanner")) {
            scanner_tpl_id = i;
            break;
        }
    }
    REQUIRE(scanner_tpl_id != UINT32_MAX);

    for (int tick = 0; tick < 300; ++tick) { // 15 seconds @ 20 Hz
        world.step(0.05);
        world.write_snapshot(snap);
        for (const auto& tr : snap.transforms) {
            if (tr.template_entity_id == scanner_tpl_id && tr.visible) {
                scanner_spawned_visible = true;
            }
        }
        for (const auto& ev : snap.sound_events) {
            if (ev.event_seq > last_seq) {
                last_seq = ev.event_seq;
                if (ev.category == slw::sim::AudioCategory::NpcSfx) {
                    ++npc_events_seen;
                } else if (ev.category == slw::sim::AudioCategory::Dialogue) {
                    ++dialogue_events_seen;
                }
            }
        }
        const auto basis = slw::math::qangle_to_basis(snap.camera.curr_angles);
        slw::audio::ListenerState listener{ snap.camera.curr_origin, basis.forward, -basis.left };
        engine.sync_snapshot(snap, listener);
        engine.mix_frames(mix_buf.data(), 2400u, 48000u);
        double sum_sq = 0.0;
        for (float s : mix_buf) sum_sq += static_cast<double>(s) * static_cast<double>(s);
        const double rms = std::sqrt(sum_sq / static_cast<double>(mix_buf.size()));
        if (rms > max_chunk_rms) max_chunk_rms = rms;
        if (scanner_spawned_visible && npc_events_seen >= 5u && dialogue_events_seen >= 1u && max_chunk_rms > 0.005) {
            break;
        }
    }

    MESSAGE("background01 pure NpcSfx/Dialogue: sfx=" << npc_events_seen << " dialogue=" << dialogue_events_seen
                                                      << " scanner_visible=" << scanner_spawned_visible
                                                      << " max_chunk_rms=" << max_chunk_rms);
    CHECK(scanner_spawned_visible);
    CHECK(npc_events_seen >= 5u);
    CHECK(dialogue_events_seen >= 1u);
    CHECK(max_chunk_rms > 0.005);
}

TEST_CASE("Audio Sim: NavCollisionBvh surface_index and SimWorld MDL event crossings + footsteps") {
    // 1. Build a floor quad with surface_index = 2 ("metal")
    const std::vector<glm::vec3> verts = {
        { -256.0f, -256.0f, 0.0f },
        { 256.0f, -256.0f, 0.0f },
        { 256.0f, 256.0f, 0.0f },
        { -256.0f, 256.0f, 0.0f },
    };
    const std::vector<uint32_t> indices = { 0, 1, 2, 0, 2, 3 };
    const std::vector<uint16_t> tri_surfaces = { 2u, 2u };

    slw::sim::NavCollisionBvh bvh;
    bvh.build(verts, indices, tri_surfaces);
    auto hit = bvh.trace_ground(glm::vec3(0.0f, 0.0f, 10.0f));
    REQUIRE(hit.has_value());
    CHECK(hit->surface_index == 2u);

    // 2. Setup SimWorld with a prop_dynamic running a 1.0s looping sequence with a footstep at 0.25 and playsound at 0.90
    slw::formats::EntityList elist;
    {
        slw::formats::Entity prop;
        prop.properties.push_back({ "classname", "prop_dynamic" });
        prop.properties.push_back({ "targetname", "walker" });
        prop.properties.push_back({ "origin", "0 0 4" });
        elist.entities.push_back(std::move(prop));
    }

    slw::formats::ParsedSkeleton skel;
    skel.model_path = "models/test_walker.mdl";
    slw::formats::AnimClip clip;
    clip.name = "walk_clip";
    clip.fps = 20.0f;
    clip.flags = slw::formats::k_studio_looping;
    clip.num_frames = 21u; // 1.0s duration
    skel.anims.push_back(clip);

    slw::formats::SequenceDesc seq;
    seq.name = "walk";
    seq.flags = slw::formats::k_studio_looping;
    seq.anim_indices = { 0 };
    seq.events.push_back(slw::formats::SequenceEvent{ 0.25f, 0, slw::formats::k_ae_type_new_style, "", "AE_NPC_LEFTFOOT" });
    seq.events.push_back(slw::formats::SequenceEvent{ 0.90f, 5004, 0, "NPC_Crow.Flap", "" });
    skel.sequences.push_back(std::move(seq));

    slw::sim::SimWorld world;
    world.load(elist);
    world.set_navigation_data(slw::formats::AinGraph{}, std::move(bvh));
    world.set_surface_names({ "default", "concrete", "metal" });
    const slw::formats::ParsedSkeleton skels[1] = { skel };
    const slw::sim::EntitySkeletonBinding bindings[1] = { { 0u, 0u, 0, false, false, 1.0f } };
    world.set_skeleton_data(skels, bindings);

    // Step 25 ticks (1.25s) -> should cross 0.25, 0.90, wrap around, and cross 0.25 again
    uint64_t last_seq = 0;
    size_t footstep_count = 0;
    size_t playsound_count = 0;
    for (int i = 0; i < 25; ++i) {
        world.step(0.05);
        slw::sim::SimSnapshot snap{};
        world.write_snapshot(snap);
        for (const auto& ev : snap.sound_events) {
            if (ev.event_seq <= last_seq) continue;
            CHECK(ev.event_seq > last_seq);
            last_seq = ev.event_seq;
            if (ev.is_footstep) {
                ++footstep_count;
                CHECK(ev.is_left_foot == true);
                CHECK(std::string_view(ev.surface_prop.data()) == "metal");
                CHECK(ev.category == slw::sim::AudioCategory::NpcSfx);
            } else if (std::string_view(ev.sound_name.data()) == "NPC_Crow.Flap") {
                ++playsound_count;
                CHECK(ev.category == slw::sim::AudioCategory::NpcSfx);
            }
        }
    }
    CHECK(footstep_count == 2u);
    CHECK(playsound_count == 1u);
}

TEST_CASE("Audio Sim: logic_choreographed_scene Start/Pause/Resume/Cancel and OnCompletion") {
    slw::formats::EntityList elist;
    {
        slw::formats::Entity speaker;
        speaker.properties.push_back({ "classname", "info_target" });
        speaker.properties.push_back({ "targetname", "barney" });
        speaker.properties.push_back({ "origin", "100 200 30" });
        elist.entities.push_back(std::move(speaker));
    }
    {
        slw::formats::Entity scene_ent;
        scene_ent.properties.push_back({ "classname", "logic_choreographed_scene" });
        scene_ent.properties.push_back({ "targetname", "intro_scene" });
        scene_ent.properties.push_back({ "SceneFile", "scenes/test/intro.vcd" });
        scene_ent.properties.push_back({ "target1", "barney" });
        scene_ent.outputs.push_back({ "OnCompletion", "done_counter", "Add", "1", 0.0f, -1 });
        elist.entities.push_back(std::move(scene_ent));
    }
    {
        slw::formats::Entity counter;
        counter.properties.push_back({ "classname", "math_counter" });
        counter.properties.push_back({ "targetname", "done_counter" });
        elist.entities.push_back(std::move(counter));
    }

    slw::formats::ParsedVcdScene vcd;
    vcd.duration = 0.50f;
    vcd.speak_events.push_back({ 0.10f, 0.30f, "barney", "vo/barney/hi.wav", 1.0f, 100 });
    vcd.speak_events.push_back({ 0.35f, 0.50f, "barney", "vo/barney/bye.wav", 1.0f, 100 });

    slw::sim::SimWorld world;
    world.load(elist);
    world.register_choreographed_scene("scenes/test/intro.vcd", vcd);

    world.dispatch_input("intro_scene", "Start");

    uint64_t last_seq = 0;
    std::vector<std::string> spoken;
    // Step 3 ticks (0.15s) -> first speak fires
    for (int i = 0; i < 3; ++i) {
        world.step(0.05);
        slw::sim::SimSnapshot snap{};
        world.write_snapshot(snap);
        for (const auto& ev : snap.sound_events) {
            if (ev.event_seq <= last_seq) continue;
            last_seq = ev.event_seq;
            if (!ev.is_stop_entity && ev.category == slw::sim::AudioCategory::Dialogue) {
                spoken.emplace_back(ev.sound_name.data());
                CHECK(ev.pos.x == doctest::Approx(100.0f));
            }
        }
    }
    REQUIRE(spoken.size() == 1u);
    CHECK(spoken[0] == "vo/barney/hi.wav");

    // Pause for 5 ticks -> second speak must NOT fire
    world.dispatch_input("intro_scene", "Pause");
    for (int i = 0; i < 5; ++i) {
        world.step(0.05);
        slw::sim::SimSnapshot snap{};
        world.write_snapshot(snap);
        for (const auto& ev : snap.sound_events) {
            if (ev.event_seq <= last_seq) continue;
            last_seq = ev.event_seq;
            if (!ev.is_stop_entity && ev.category == slw::sim::AudioCategory::Dialogue) {
                spoken.emplace_back(ev.sound_name.data());
            }
        }
    }
    CHECK(spoken.size() == 1u);

    // Resume and run to completion -> second speak fires and OnCompletion increments counter
    world.dispatch_input("intro_scene", "Resume");
    for (int i = 0; i < 12; ++i) {
        world.step(0.05);
        slw::sim::SimSnapshot snap{};
        world.write_snapshot(snap);
        for (const auto& ev : snap.sound_events) {
            if (ev.event_seq <= last_seq) continue;
            last_seq = ev.event_seq;
            if (!ev.is_stop_entity && ev.category == slw::sim::AudioCategory::Dialogue) {
                spoken.emplace_back(ev.sound_name.data());
            }
        }
    }
    REQUIRE(spoken.size() == 2u);
    CHECK(spoken[1] == "vo/barney/bye.wav");
    const auto cnt_h = world.find_first_handle_by_target("done_counter");
    REQUIRE((cnt_h != entt::null));
    CHECK(world.registry().get<slw::sim::MathCounterComponent>(cnt_h).value == doctest::Approx(1.0f));

    // Start then Cancel emits is_stop_entity
    world.dispatch_input("intro_scene", "Start");
    world.step(0.05);
    world.dispatch_input("intro_scene", "Cancel");
    world.step(0.05);
    slw::sim::SimSnapshot cancel_snap{};
    world.write_snapshot(cancel_snap);
    bool saw_stop = false;
    for (const auto& ev : cancel_snap.sound_events) {
        if (ev.event_seq > last_seq && ev.is_stop_entity && ev.category == slw::sim::AudioCategory::Dialogue) {
            saw_stop = true;
        }
    }
    CHECK(saw_stop);
}

TEST_CASE("Audio Sim: Bird click reaction vocalization cooldown and flock burst cap") {
    slw::formats::EntityList elist;
    for (int i = 0; i < 6; ++i) {
        slw::formats::Entity crow;
        crow.properties.push_back({ "classname", "npc_crow" });
        crow.properties.push_back({ "origin", std::to_string(i * 20) + " 0 0" });
        elist.entities.push_back(std::move(crow));
    }

    slw::sim::SimWorld world;
    world.load(elist);
    world.step(0.05);

    // Click near all 6 crows -> capped at <= 3 simultaneous bird vocals
    world.emit_sound_stimulus(slw::sim::SoundStimulus{ glm::vec3(50.0f, 0.0f, 0.0f), 512.0f, 1.0f });
    slw::sim::SimSnapshot snap{};
    world.write_snapshot(snap);
    CHECK(snap.sound_events.size() >= 1u);
    CHECK(snap.sound_events.size() <= 3u);
    const uint64_t after_first = snap.sound_events.back().event_seq;

    // Immediate second trigger on a bird that just vocalized within 1.5s cooldown emits 0 new vocals
    const entt::entity vocal_crow = world.find_entity(snap.sound_events[0].entity_id);
    world.trigger_bird_fly_away(vocal_crow);
    world.write_snapshot(snap);
    size_t new_vocals = 0;
    for (const auto& ev : snap.sound_events) {
        if (ev.event_seq > after_first) ++new_vocals;
    }
    CHECK(new_vocals == 0u);
}

TEST_CASE("Audio SteamAudio: coordinate conversion, material presets, and missing DLL fallback") {
    // 1. Coordinate conversion: Source (+X fwd, +Y left, +Z up) -> Steam Audio (-Z fwd, -X left, +Y up), det == +1
    const auto fwd = slw::audio::to_ipl_dir(glm::vec3(1.0f, 0.0f, 0.0f));
    const auto left = slw::audio::to_ipl_dir(glm::vec3(0.0f, 1.0f, 0.0f));
    const auto up = slw::audio::to_ipl_dir(glm::vec3(0.0f, 0.0f, 1.0f));
    CHECK(fwd.x == doctest::Approx(0.0f));
    CHECK(fwd.y == doctest::Approx(0.0f));
    CHECK(fwd.z == doctest::Approx(-1.0f));
    CHECK(left.x == doctest::Approx(-1.0f));
    CHECK(up.y == doctest::Approx(1.0f));

    // det([fwd, left, up]) in Steam Audio coords must equal +1 (right-handed preserved)
    const glm::mat3 m(glm::vec3(fwd.x, fwd.y, fwd.z), glm::vec3(left.x, left.y, left.z), glm::vec3(up.x, up.y, up.z));
    CHECK(glm::determinant(m) == doctest::Approx(1.0f));

    const auto p_m = slw::audio::to_ipl_pos(glm::vec3(100.0f, 0.0f, 0.0f));
    CHECK(p_m.z == doctest::Approx(-2.54f));

    // 2. Material presets valid in [0, 1]
    const auto concrete = slw::audio::acoustic_material_for_preset(slw::formats::AcousticMaterialPreset::Concrete);
    const auto glass = slw::audio::acoustic_material_for_preset(slw::formats::AcousticMaterialPreset::Glass);
    const auto carpet = slw::audio::acoustic_material_for_preset(slw::formats::AcousticMaterialPreset::Carpet);
    CHECK(concrete.absorption[0] < carpet.absorption[2]);
    CHECK(glass.transmission[1] > concrete.transmission[1]);

    // 3. Dynamic loader gracefully fails on nonexistent path
    slw::audio::SteamAudioApi bad_api;
    auto bad_res = bad_api.load(std::filesystem::path("nonexistent_dir_xyz/phonon_missing.dll"));
    CHECK(!bad_res.has_value());
    CHECK(!bad_api.is_loaded());
}

TEST_CASE("Audio SteamAudio: Embree backend, wall occlusion, default fallback, and probe cache round-trip") {
    slw::audio::SteamAudioApi api;
    auto load_res = api.load();
    if (!load_res.has_value()) {
        MESSAGE("Skipping Steam Audio runtime test (phonon.dll not present: " << load_res.error().message << ")");
        return;
    }
    REQUIRE(api.is_loaded());

    // Build synthetic 10m x 10m x 4m room in Source units (1m ~ 39.37 units -> +-200 units)
    // with an interior concrete dividing wall at X = 0 blocking (-100, 0, 50) from (+100, 0, 50)
    slw::audio::AcousticMeshData mesh{};
    mesh.materials.push_back(slw::audio::acoustic_material_for_preset(slw::formats::AcousticMaterialPreset::Concrete));
    auto add_quad = [&](glm::vec3 a, glm::vec3 b, glm::vec3 c, glm::vec3 d) {
        const uint32_t base = static_cast<uint32_t>(mesh.vertices_source.size());
        mesh.vertices_source.push_back(a);
        mesh.vertices_source.push_back(b);
        mesh.vertices_source.push_back(c);
        mesh.vertices_source.push_back(d);
        mesh.indices.push_back(base + 0);
        mesh.indices.push_back(base + 1);
        mesh.indices.push_back(base + 2);
        mesh.indices.push_back(base + 0);
        mesh.indices.push_back(base + 2);
        mesh.indices.push_back(base + 3);
        mesh.material_indices.push_back(0);
        mesh.material_indices.push_back(0);
    };
    // Floor & ceiling
    add_quad({ -200, -200, 0 }, { 200, -200, 0 }, { 200, 200, 0 }, { -200, 200, 0 });
    add_quad({ -200, -200, 160 }, { -200, 200, 160 }, { 200, 200, 160 }, { 200, -200, 160 });
    // Dividing wall at X = 0
    add_quad({ 0, -200, 0 }, { 0, 200, 0 }, { 0, 200, 160 }, { 0, -200, 160 });
    mesh.geometry_hash = 0x123456789ABCDEF0ull;

    // 1. Embree backend active + occlusion check + probe bake & disk cache round-trip
    const auto cache_dir = std::filesystem::temp_directory_path() / "slw_test_acoustics_cache";
    std::error_code ec;
    std::filesystem::remove_all(cache_dir, ec);

    {
        slw::audio::SteamAudioAcoustics ac;
        slw::audio::AcousticsInitParams init_p{};
        init_p.sample_rate = 48000u;
        init_p.frame_size = 512u;
        init_p.quality = slw::AcousticsQuality::High;
        init_p.cache_dir = cache_dir;
        init_p.map_stem = "test_box";
        init_p.map_revision = 1;
        REQUIRE(ac.init(&api, init_p).has_value());
        CHECK(ac.embree_active());
        REQUIRE(ac.set_static_mesh(mesh).has_value());

        // Evaluate direct occlusion: blocked across X=0 wall vs clear on same side
        const float occ_blocked = ac.evaluate_direct_occlusion_sync({ -100, 0, 50 }, { 100, 0, 50 });
        const float occ_clear = ac.evaluate_direct_occlusion_sync({ -100, 0, 50 }, { -50, 0, 50 });
        CHECK(occ_clear > 0.9f);
        CHECK(occ_blocked < occ_clear);
        CHECK(occ_blocked < 0.2f);

        // Bake probes + save to cache: MUST use UNIFORMFLOOR probes, NOT the 9-probe fallback grid
        std::atomic<bool> cancel{ false };
        auto bake_res = ac.load_or_bake_probes(mesh, cancel);
        REQUIRE(bake_res.has_value());
        CHECK(ac.probe_count() > 0u);
        CHECK(!ac.used_fallback_probes());

        // Verify simulated room reverb decay times are non-zero / not clamped to 0.05s from reverbScale={0,0,0}
        ac.start_worker();
        slw::audio::AcousticSimInput sim_in{};
        sim_in.listener_pos = { -100, 0, 50 };
        sim_in.listener_forward = { 1, 0, 0 };
        sim_in.listener_up = { 0, 0, 1 };
        sim_in.source_count = 1;
        sim_in.sources[0] = { 1u, { -50, 0, 50 }, 1000.0f };
        ac.submit_sim_input(sim_in);
        slw::audio::AcousticSimOutput sim_out{};
        for (int w = 0; w < 30; ++w) {
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
            if (ac.try_read_sim_output(sim_out) && sim_out.has_reverb) break;
        }
        CHECK(sim_out.has_reverb);
        CHECK(sim_out.reverb_times[0] > 0.06f);

        // Verify live quality switch updates quality()
        ac.set_quality(slw::AcousticsQuality::Low);
        CHECK(ac.quality() == slw::AcousticsQuality::Low);

        ac.shutdown();
    }

    // 2. Second init reloads probes from disk cache + force_default_raytracer fallback works
    {
        slw::audio::SteamAudioAcoustics ac;
        slw::audio::AcousticsInitParams init_p{};
        init_p.sample_rate = 48000u;
        init_p.frame_size = 512u;
        init_p.quality = slw::AcousticsQuality::High;
        init_p.cache_dir = cache_dir;
        init_p.map_stem = "test_box";
        init_p.map_revision = 1;
        init_p.force_default_raytracer = true;
        REQUIRE(ac.init(&api, init_p).has_value());
        CHECK(!ac.embree_active());
        REQUIRE(ac.set_static_mesh(mesh).has_value());
        std::atomic<bool> cancel{ false };
        REQUIRE(ac.load_or_bake_probes(mesh, cancel).has_value());
        CHECK(ac.probe_count() > 0u);
        CHECK(ac.loaded_probes_from_cache());
        ac.shutdown();
    }

    std::filesystem::remove_all(cache_dir, ec);
}

TEST_CASE("Audio Engine: 4-category volume routing, event_seq dedup, footsteps, and dialogue stop") {
    // Create a temp loose VFS with a tone WAV, surfaceproperties.txt, and soundscripts
    const auto tmp_dir = std::filesystem::temp_directory_path() / "slw_test_audio_categories";
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    std::filesystem::create_directories(tmp_dir / "sound" / "music", ec);
    std::filesystem::create_directories(tmp_dir / "sound" / "npc", ec);
    std::filesystem::create_directories(tmp_dir / "sound" / "vo", ec);
    std::filesystem::create_directories(tmp_dir / "scripts", ec);

    // 440 Hz sine wave (0.2s at 48 kHz)
    std::vector<int16_t> tone(9600u);
    for (size_t i = 0; i < tone.size(); ++i) {
        tone[i] = static_cast<int16_t>(16000.0f * std::sin(2.0f * 3.14159265f * 440.0f * static_cast<float>(i) / 48000.0f));
    }
    const auto wav = build_synthetic_wav(48000u, 1u, tone);
    auto write_bin = [&](const std::filesystem::path& p, const std::vector<std::byte>& data) {
        std::ofstream ofs(p, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
    };
    auto write_txt = [&](const std::filesystem::path& p, std::string_view text) {
        std::ofstream ofs(p, std::ios::binary);
        ofs.write(text.data(), static_cast<std::streamsize>(text.size()));
    };

    write_bin(tmp_dir / "sound" / "music" / "theme.wav", wav);
    write_bin(tmp_dir / "sound" / "npc" / "step_metal.wav", wav);
    write_bin(tmp_dir / "sound" / "vo" / "hello.wav", wav);
    write_txt(tmp_dir / "scripts" / "surfaceproperties.txt",
              "\"metal\" { \"stepleft\" \"Metal.StepLeft\" }\n");
    write_txt(tmp_dir / "scripts" / "game_sounds_manifest.txt",
              "\"game_sounds_manifest\" { \"precache_file\" \"scripts/game_sounds_test.txt\" }\n");
    write_txt(tmp_dir / "scripts" / "game_sounds_test.txt",
              "\"Metal.StepLeft\" { \"wave\" \"npc/step_metal.wav\" \"volume\" \"1.0\" }\n"
              "\"Test.Dialogue\" { \"wave\" \"vo/hello.wav\" \"volume\" \"1.0\" }\n");

    slw::vfs::FileSystem vfs;
    vfs.add_user_override_dir(tmp_dir);

    slw::formats::EntityList elist;
    {
        slw::formats::Entity music_ag;
        music_ag.properties.push_back({ "classname", "ambient_generic" });
        music_ag.properties.push_back({ "message", "music/theme.wav" });
        music_ag.properties.push_back({ "spawnflags", "1" }); // play everywhere
        elist.entities.push_back(std::move(music_ag));
    }

    slw::audio::AudioConfig cfg{};
    cfg.enabled = true;
    cfg.volume = 1.0f;
    cfg.open_device = false;
    cfg.acoustics_quality = slw::AcousticsQuality::Off; // Dry stereo fallback
    cfg.output_mode = slw::AudioOutputMode::Speakers;

    slw::audio::AudioEngine engine;
    REQUIRE(engine.init(cfg).has_value());
    const std::string extra_keys[1] = { "Test.Dialogue" };
    REQUIRE(engine.load_map_audio(vfs, elist, nullptr, {}, {}, extra_keys).has_value());

    slw::audio::ListenerState listener{};
    slw::sim::SimSnapshot snap{};
    snap.ambient_generics.push_back(slw::sim::AmbientGenericSnapshot{
        0u, { 0, 0, 0 }, 1.0f, 100.0f, 0.0f, 0.0f, 1250.0f, 1u, true, true, true });
    engine.sync_snapshot(snap, listener);

    // 1. Muting Music category silences the music ambient_generic
    engine.set_category_volumes(1.0f, 0.0f, 1.0f, 1.0f);
    std::vector<float> buf(1024u * 2u, 0.0f);
    engine.mix_frames(buf.data(), 1024u, 48000u);
    auto [ml0, mr0] = compute_stereo_rms(buf);
    CHECK(ml0 == doctest::Approx(0.0f));
    CHECK(mr0 == doctest::Approx(0.0f));

    // Restoring Music category makes it audible
    engine.set_category_volumes(1.0f, 1.0f, 1.0f, 1.0f);
    engine.mix_frames(buf.data(), 1024u, 48000u);
    auto [ml1, mr1] = compute_stereo_rms(buf);
    CHECK(ml1 > 0.05f);

    // 2. Footstep event resolved via SurfacePropertyTable + event_seq dedup
    snap.ambient_generics[0].playing = false;
    slw::sim::SimSoundEvent foot{};
    foot.event_seq = 1u;
    foot.entity_id = 42u;
    foot.category = slw::sim::AudioCategory::NpcSfx;
    foot.pos = { 10.0f, 0.0f, 0.0f };
    foot.volume = 1.0f;
    foot.is_footstep = true;
    foot.is_left_foot = true;
    std::memcpy(foot.surface_prop.data(), "metal", 6);
    snap.sound_events.push_back(foot);

    engine.sync_snapshot(snap, listener);
    const uint32_t voices_after_first = engine.stats().active_voices;
    CHECK(voices_after_first >= 1u);
    // Re-syncing the exact same snapshot MUST NOT spawn a duplicate voice
    engine.sync_snapshot(snap, listener);
    CHECK(engine.stats().active_voices == voices_after_first);

    // 3. Dialogue event + is_stop_entity cancellation
    slw::sim::SimSoundEvent dlg{};
    dlg.event_seq = 2u;
    dlg.entity_id = 77u;
    dlg.category = slw::sim::AudioCategory::Dialogue;
    dlg.pos = { 10.0f, 0.0f, 0.0f };
    dlg.volume = 1.0f;
    std::memcpy(dlg.sound_name.data(), "Test.Dialogue", 14);
    snap.sound_events.push_back(dlg);
    engine.sync_snapshot(snap, listener);

    engine.set_category_volumes(0.0f, 0.0f, 0.0f, 1.0f);
    engine.mix_frames(buf.data(), 1024u, 48000u);
    auto [dl1, dr1] = compute_stereo_rms(buf);
    CHECK(dl1 > 0.05f);

    // Send is_stop_entity for entity 77 -> dialogue stops
    slw::sim::SimSoundEvent stop_dlg{};
    stop_dlg.event_seq = 3u;
    stop_dlg.entity_id = 77u;
    stop_dlg.category = slw::sim::AudioCategory::Dialogue;
    stop_dlg.is_stop_entity = true;
    snap.sound_events.push_back(stop_dlg);
    engine.sync_snapshot(snap, listener);
    // Mix enough frames for the short fade-out to finish
    for (int i = 0; i < 4; ++i) engine.mix_frames(buf.data(), 1024u, 48000u);
    auto [dl2, dr2] = compute_stereo_rms(buf);
    CHECK(dl2 < 1e-4f);

    // 4. DiscreteEvent with soundlevel_db == 0 (SNDLVL_NONE) must play globally even at 5000 units away
    slw::sim::SimSoundEvent global_pa{};
    global_pa.event_seq = 4u;
    global_pa.entity_id = UINT32_MAX;
    global_pa.category = slw::sim::AudioCategory::Dialogue;
    global_pa.pos = { 5000.0f, 5000.0f, 5000.0f };
    global_pa.volume = 0.8f;
    global_pa.soundlevel_db = 0.0f;
    std::memcpy(global_pa.sound_name.data(), "Test.Dialogue", 14);
    snap.sound_events.push_back(global_pa);
    engine.sync_snapshot(snap, listener);
    engine.mix_frames(buf.data(), 1024u, 48000u);
    auto [gl, gr] = compute_stereo_rms(buf);
    CHECK(gl > 0.15f);
    CHECK(gr > 0.15f);
    CHECK(gl == doctest::Approx(gr).epsilon(0.01f));

    engine.shutdown();
    std::filesystem::remove_all(tmp_dir, ec);
}

TEST_CASE("Audio Engine: 480-frame WASAPI chunks with Steam Audio HRTF have no boundary clicks" * doctest::test_suite("integration")) {
    auto hl2_dir = slw::vfs::find_hl2_game_dir();
    if (!hl2_dir) return;

    slw::vfs::FileSystem vfs;
    REQUIRE(vfs.mount_game_directory(*hl2_dir).has_value());
    auto bsp_file = vfs.read_file("maps/background01.bsp");
    REQUIRE(bsp_file.has_value());
    auto bsp = slw::formats::parse_bsp(bsp_file->data);
    REQUIRE(bsp.has_value());

    slw::audio::AudioConfig cfg{};
    cfg.enabled = true;
    cfg.volume = 1.0f;
    cfg.open_device = false;
    cfg.acoustics_quality = slw::AcousticsQuality::Low;
    cfg.output_mode = slw::AudioOutputMode::Headphones;
    cfg.ambience_volume = 0.0f;
    cfg.music_volume = 0.0f;
    cfg.sfx_volume = 1.0f;
    cfg.dialogue_volume = 1.0f;

    slw::audio::AudioEngine engine;
    REQUIRE(engine.init(cfg).has_value());
    REQUIRE(engine.load_map_audio(vfs, bsp->entities, &*bsp, "background01").has_value());
    if (!engine.stats().steam_audio_active) {
        MESSAGE("Skipping Steam Audio HRTF boundary test (phonon.dll not loaded)");
        return;
    }

    // Play 2 simultaneous spatial voices (Metrocop + Scanner loop) in 480-frame WASAPI chunks
    slw::audio::ListenerState listener{ { -2856.0f, -1656.0f, 64.0f }, { 1.0f, 0.0f, 0.0f }, { 0.0f, -1.0f, 0.0f } };
    slw::sim::SimSnapshot snap{};
    slw::sim::SimSoundEvent ev1{};
    ev1.event_seq = 1u;
    ev1.entity_id = 100u;
    ev1.category = slw::sim::AudioCategory::NpcSfx;
    ev1.pos = { -2656.0f, -1556.0f, 120.0f };
    ev1.volume = 0.8f;
    ev1.soundlevel_db = 80.0f;
    ev1.is_looping = true;
    std::memcpy(ev1.sound_name.data(), "NPC_CScanner.FlyLoop", 21);
    snap.sound_events.push_back(ev1);

    slw::sim::SimSoundEvent ev2{};
    ev2.event_seq = 2u;
    ev2.entity_id = 101u;
    ev2.category = slw::sim::AudioCategory::Dialogue;
    ev2.pos = { -2656.0f, -1756.0f, 64.0f };
    ev2.volume = 0.9f;
    ev2.soundlevel_db = 80.0f;
    std::memcpy(ev2.sound_name.data(), "npc_metropolice.warn", 21);
    snap.sound_events.push_back(ev2);

    engine.sync_snapshot(snap, listener);

    // Mix 10 chunks of 480 frames (standard 10ms WASAPI callback size != 512)
    constexpr uint32_t k_chunk = 480u;
    std::vector<float> full_l;
    std::vector<float> tmp(k_chunk * 2u, 0.0f);
    for (int c = 0; c < 10; ++c) {
        engine.mix_frames(tmp.data(), k_chunk, 48000u);
        for (uint32_t f = 0; f < k_chunk; ++f) full_l.push_back(tmp[f * 2u]);
    }

    float max_boundary_jump = 0.0f;
    float max_interior_jump = 0.0f;
    for (size_t i = 520; i + 1 < full_l.size(); ++i) {
        const float jump = std::abs(full_l[i] - full_l[i - 1]);
        if ((i % k_chunk) == 0u) {
            max_boundary_jump = std::max(max_boundary_jump, jump);
        } else {
            max_interior_jump = std::max(max_interior_jump, jump);
        }
    }
    MESSAGE("480-frame HRTF: max_boundary_jump=" << max_boundary_jump << " max_interior_jump=" << max_interior_jump);
    CHECK(max_interior_jump > 0.001f);
    CHECK(max_boundary_jump <= max_interior_jump * 1.15f);
}
