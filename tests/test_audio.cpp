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

std::vector<std::byte> build_smpl_chunk(uint32_t loop_start, uint32_t loop_end) {
    slw::util::BinaryWriter w;
    w.write_bytes("smpl", 4);
    const uint32_t chunk_size = 36u + 24u; // 9 u32 header + 1 loop (6 u32)
    w.write_pod(chunk_size);
    const uint32_t hdr[9] = { 0, 0, 0, 60, 0, 0, 0, 1, 0 }; // cSampleLoops = 1
    w.write_bytes(hdr, sizeof(hdr));
    const uint32_t loop[6] = { 0, 0, loop_start, loop_end, 0, 0 };
    w.write_bytes(loop, sizeof(loop));
    return w.take_bytes();
}

std::vector<std::byte> build_cue_chunk(uint32_t sample_offset) {
    slw::util::BinaryWriter w;
    w.write_bytes("cue ", 4);
    const uint32_t chunk_size = 4u + 24u; // dwCuePoints + 1 cue point (6 u32)
    w.write_pod(chunk_size);
    const uint32_t count = 1u;
    w.write_pod(count);
    const uint32_t pt[6] = { 1u, sample_offset, 0x61746164u, 0u, 0u, sample_offset };
    w.write_bytes(pt, sizeof(pt));
    return w.take_bytes();
}

} // namespace

TEST_CASE("Audio Formats: normalize_sound_path") {
    auto p1 = slw::formats::normalize_sound_path("*#ambient\\Machines\\Combine_Shield_Loop3.WAV");
    REQUIRE(p1.has_value());
    CHECK(*p1 == "sound/ambient/machines/combine_shield_loop3.wav");

    auto p2 = slw::formats::normalize_sound_path("sound/music/HL2_song16.mp3");
    REQUIRE(p2.has_value());
    CHECK(*p2 == "sound/music/hl2_song16.mp3");

    auto p3 = slw::formats::normalize_sound_path("^@()><!~$?&npc/crow/alert2.wav");
    REQUIRE(p3.has_value());
    CHECK(*p3 == "sound/npc/crow/alert2.wav");

    CHECK(!slw::formats::normalize_sound_path("").has_value());
    CHECK(!slw::formats::normalize_sound_path("*#").has_value());
    CHECK(!slw::formats::normalize_sound_path("C:/Windows/win.wav").has_value());
    CHECK(!slw::formats::normalize_sound_path("/etc/passwd").has_value());
    CHECK(!slw::formats::normalize_sound_path("ambient/../../secret.wav").has_value());
}

TEST_CASE("Audio Formats: parse_wav_loop_points smpl, cue, non-looping, and malformed") {
    std::vector<int16_t> samples(1000, 0);

    // Non-looping
    {
        auto wav = build_synthetic_wav(44100, 1, samples);
        auto info = slw::formats::parse_wav_loop_points(wav);
        CHECK(!info.has_loop);
        CHECK(info.loop_start_frame == 0u);
        CHECK(info.loop_end_frame == 0u);
    }

    // smpl chunk
    {
        auto smpl = build_smpl_chunk(100u, 500u);
        auto wav = build_synthetic_wav(44100, 1, samples, smpl);
        auto info = slw::formats::parse_wav_loop_points(wav);
        CHECK(info.has_loop);
        CHECK(info.loop_start_frame == 100u);
        CHECK(info.loop_end_frame == 500u);
    }

    // cue chunk
    {
        auto cue = build_cue_chunk(64u);
        auto wav = build_synthetic_wav(44100, 1, samples, cue);
        auto info = slw::formats::parse_wav_loop_points(wav);
        CHECK(info.has_loop);
        CHECK(info.loop_start_frame == 64u);
        CHECK(info.loop_end_frame == 0u);
    }

    // smpl takes precedence over cue
    {
        auto combined = build_cue_chunk(64u);
        auto smpl = build_smpl_chunk(120u, 800u);
        combined.insert(combined.end(), smpl.begin(), smpl.end());
        auto wav = build_synthetic_wav(44100, 1, samples, combined);
        auto info = slw::formats::parse_wav_loop_points(wav);
        CHECK(info.has_loop);
        CHECK(info.loop_start_frame == 120u);
        CHECK(info.loop_end_frame == 800u);
    }

    // Malformed / truncated / overflow chunk size
    {
        std::vector<std::byte> junk(16, std::byte{ 0xFF });
        auto info = slw::formats::parse_wav_loop_points(junk);
        CHECK(!info.has_loop);

        auto wav = build_synthetic_wav(44100, 1, samples);
        // Append chunk claiming 0xFFFFFFF0 bytes
        slw::util::BinaryWriter w;
        w.write_bytes(wav.data(), wav.size());
        w.write_bytes("smpl", 4);
        const uint32_t huge = 0xFFFFFFF0u;
        w.write_pod(huge);
        auto bad = w.take_bytes();
        auto info2 = slw::formats::parse_wav_loop_points(bad);
        CHECK(!info2.has_loop);
    }
}

TEST_CASE("Audio Formats: parse_key_values_multi sibling roots and duplicate keys") {
    constexpr std::string_view text = R"(
"First.Sound"
{
    "precache_file" "scripts/a.txt"
    "precache_file" "scripts/b.txt"
}
"Second.Sound"
{
    "volume" "VOL_NORM"
}
)";
    auto roots = slw::formats::parse_key_values_multi(text);
    REQUIRE(roots.has_value());
    REQUIRE(roots->size() == 2u);
    CHECK((*roots)[0].key == "First.Sound");
    REQUIRE((*roots)[0].children.size() == 2u);
    CHECK((*roots)[0].children[0].value == "scripts/a.txt");
    CHECK((*roots)[0].children[1].value == "scripts/b.txt");
    CHECK((*roots)[1].key == "Second.Sound");
}

TEST_CASE("Audio Formats: parse_soundscript_file") {
    constexpr std::string_view script = R"(
"d1_trainstation.CourtyardMusic"
{
    "channel"       "CHAN_STATIC"
    "volume"        "VOL_NORM"
    "soundlevel"    "SNDLVL_NONE"
    "pitch"         "PITCH_NORM"
    "wave"          "#music/HL2_song12_long.mp3"
}

"Town.WoodCreak"
{
    "channel"       "CHAN_AUTO"
    "volume"        "0.4, 0.8"
    "soundlevel"    "SNDLVL_85dB"
    "pitch"         "95, 105"
    "rndwave"
    {
        "wave" "ambient/materials/wood_creak1.wav"
        "wave" "ambient/materials/wood_creak2.wav"
    }
}

"PitchNamed"
{
    "pitch" "PITCH_LOW"
    "soundlevel" "SNDLVL_NORM"
    "wave" "ambient/test.wav"
}
)";

    slw::formats::SoundScriptTable table;
    auto res = slw::formats::parse_soundscript_file(script, table);
    REQUIRE(res.has_value());
    REQUIRE(table.size() == 3u);

    auto it1 = table.find(std::string_view("d1_trainstation.courtyardmusic"));
    REQUIRE(it1 != table.end());
    CHECK(it1->second.channel == "CHAN_STATIC");
    CHECK(it1->second.volume_min == doctest::Approx(1.0f));
    CHECK(it1->second.volume_max == doctest::Approx(1.0f));
    CHECK(it1->second.soundlevel_db == doctest::Approx(0.0f));
    CHECK(it1->second.pitch_min == doctest::Approx(100.0f));
    REQUIRE(it1->second.waves.size() == 1u);
    CHECK(it1->second.waves[0] == "sound/music/hl2_song12_long.mp3");

    auto it2 = table.find(std::string_view("town.woodcreak"));
    REQUIRE(it2 != table.end());
    CHECK(it2->second.volume_min == doctest::Approx(0.4f));
    CHECK(it2->second.volume_max == doctest::Approx(0.8f));
    CHECK(it2->second.soundlevel_db == doctest::Approx(85.0f));
    CHECK(it2->second.pitch_min == doctest::Approx(95.0f));
    CHECK(it2->second.pitch_max == doctest::Approx(105.0f));
    REQUIRE(it2->second.waves.size() == 2u);
    CHECK(it2->second.waves[0] == "sound/ambient/materials/wood_creak1.wav");
    CHECK(it2->second.waves[1] == "sound/ambient/materials/wood_creak2.wav");

    auto it3 = table.find(std::string_view("pitchnamed"));
    REQUIRE(it3 != table.end());
    CHECK(it3->second.pitch_min == doctest::Approx(95.0f));
    CHECK(it3->second.soundlevel_db == doctest::Approx(75.0f));

    // Malformed KeyValues returns error
    slw::formats::SoundScriptTable bad_table;
    auto bad_res = slw::formats::parse_soundscript_file("{{{", bad_table);
    CHECK(!bad_res.has_value());
}

TEST_CASE("Audio Formats: parse_soundscape_file") {
    constexpr std::string_view script = R"(
"d1_trainstation.TerminalSquare"
{
    "dsp" "1"

    "playlooping"
    {
        "volume"        "0.5, 0.7"
        "pitch"         "100"
        "soundlevel"    "SNDLVL_75dB"
        "position"      "0"
        "wave"          "ambient/wind/wind_rooftop1.wav"
    }

    "playrandom"
    {
        "time"          "2, 6"
        "volume"        "0.3, 0.6"
        "pitch"         "90, 110"
        "soundlevel"    "SNDLVL_NONE"
        "rndwave"
        {
            "wave" "ambient/levels/citadel/citadel_ambient_scream_loop1.wav"
            "wave" "ambient/levels/streetwar/city_battle1.wav"
        }
    }

    "playsoundscape"
    {
        "name"      "city.base_ambience"
        "volume"    "0.8"
    }
}
)";
    slw::formats::SoundscapeTable table;
    auto res = slw::formats::parse_soundscape_file(script, table);
    REQUIRE(res.has_value());
    REQUIRE(table.size() == 1u);

    auto it = table.find(std::string_view("d1_trainstation.terminalsquare"));
    REQUIRE(it != table.end());
    CHECK(it->second.dsp == 1);
    REQUIRE(it->second.looping.size() == 1u);
    CHECK(it->second.looping[0].wave == "sound/ambient/wind/wind_rooftop1.wav");
    CHECK(it->second.looping[0].volume_min == doctest::Approx(0.5f));
    CHECK(it->second.looping[0].volume_max == doctest::Approx(0.7f));
    CHECK(it->second.looping[0].position_index == 0);
    CHECK(it->second.looping[0].soundlevel_db == doctest::Approx(75.0f));

    REQUIRE(it->second.random.size() == 1u);
    CHECK(it->second.random[0].time_min == doctest::Approx(2.0f));
    CHECK(it->second.random[0].time_max == doctest::Approx(6.0f));
    CHECK(it->second.random[0].soundlevel_db == doctest::Approx(0.0f));
    REQUIRE(it->second.random[0].waves.size() == 2u);

    REQUIRE(it->second.sub_soundscapes.size() == 1u);
    CHECK(it->second.sub_soundscapes[0].name == "city.base_ambience");
    CHECK(it->second.sub_soundscapes[0].volume == doctest::Approx(0.8f));
}

TEST_CASE("Audio Formats: extract_ambient_generics and extract_soundscapes with proxy resolution") {
    constexpr std::string_view lump = R"(
{
"classname" "ambient_generic"
"targetname" "plaza_music"
"message" "d1_trainstation.CourtyardMusic"
"health" "8"
"radius" "1500"
"fadein" "1.5"
"fadeout" "2.0"
"pitch" "110"
"pitchstart" "95"
"spawnflags" "49"
"SourceEntityName" "speaker_prop"
"origin" "10 20 30"
}
{
"classname" "env_soundscape"
"targetname" "main_sc"
"soundscape" "d1_trainstation.TerminalSquare"
"radius" "256"
"position0" "pos_a"
"position1" "pos_b"
"origin" "0 0 0"
}
{
"classname" "env_soundscape_proxy"
"targetname" "proxy_1"
"MainSoundscapeName" "main_sc"
"radius" "300"
"position1" "pos_override"
"origin" "100 0 0"
}
{
"classname" "env_soundscape_proxy"
"targetname" "proxy_2"
"MainSoundscapeName" "proxy_1"
"radius" "320"
"origin" "200 0 0"
}
{
"classname" "env_soundscape_proxy"
"targetname" "cycle_a"
"MainSoundscapeName" "cycle_b"
"radius" "128"
}
{
"classname" "env_soundscape_proxy"
"targetname" "cycle_b"
"MainSoundscapeName" "cycle_a"
"radius" "128"
}
{
"classname" "env_soundscape_proxy"
"targetname" "dangling_proxy"
"MainSoundscapeName" "does_not_exist"
"radius" "128"
}
)";
    auto list = slw::formats::parse_entity_lump(lump);
    REQUIRE(list.has_value());

    auto ambs = slw::formats::extract_ambient_generics(*list);
    REQUIRE(ambs.size() == 1u);
    CHECK(ambs[0].target_name == "plaza_music");
    CHECK(ambs[0].message == "d1_trainstation.CourtyardMusic");
    CHECK(ambs[0].volume == doctest::Approx(0.8f));
    CHECK(ambs[0].radius == doctest::Approx(1500.0f));
    CHECK(ambs[0].fade_in_secs == doctest::Approx(1.5f));
    CHECK(ambs[0].fade_out_secs == doctest::Approx(2.0f));
    CHECK(ambs[0].pitch == doctest::Approx(110.0f));
    CHECK(ambs[0].pitch_start == doctest::Approx(95.0f));
    CHECK(ambs[0].spawnflags == 49u);
    CHECK(ambs[0].source_entity_name == "speaker_prop");
    CHECK(ambs[0].origin.x == doctest::Approx(10.0f));

    auto scs = slw::formats::extract_soundscapes(*list);
    // main_sc + proxy_1 + proxy_2 should resolve; cycle_a, cycle_b, dangling_proxy should be dropped cleanly
    REQUIRE(scs.size() == 3u);
    CHECK(scs[0].target_name == "main_sc");
    CHECK(scs[0].soundscape_name == "d1_trainstation.TerminalSquare");
    CHECK(!scs[0].is_proxy);

    CHECK(scs[1].target_name == "proxy_1");
    CHECK(scs[1].is_proxy);
    CHECK(scs[1].soundscape_name == "d1_trainstation.TerminalSquare");
    CHECK(scs[1].position_targets[0] == "pos_a");
    CHECK(scs[1].position_targets[1] == "pos_override");

    CHECK(scs[2].target_name == "proxy_2");
    CHECK(scs[2].is_proxy);
    CHECK(scs[2].soundscape_name == "d1_trainstation.TerminalSquare");
    CHECK(scs[2].position_targets[0] == "pos_a");
    CHECK(scs[2].position_targets[1] == "pos_override");
}

TEST_CASE("Audio Sim: ambient_generic spawnflags, Entity I/O, and SourceEntityName fallback") {
    constexpr std::string_view lump = R"(
{
"classname" "point_viewcontrol"
"origin" "0 0 64"
"angles" "0 0 0"
}
{
"classname" "info_target"
"targetname" "speaker_target"
"origin" "250 100 50"
}
{
"classname" "ambient_generic"
"targetname" "amb_auto"
"message" "ambient/machines/combine_shield_loop3.wav"
"health" "8"
"radius" "500"
"spawnflags" "0"
"SourceEntityName" "speaker_target"
"origin" "10 20 30"
}
{
"classname" "ambient_generic"
"targetname" "amb_silent"
"message" "d1_trainstation.CourtyardMusic"
"health" "10"
"radius" "1250"
"spawnflags" "49"
"origin" "0 0 0"
}
)";
    auto list = slw::formats::parse_entity_lump(lump);
    REQUIRE(list.has_value());

    slw::sim::SimWorld world;
    world.load(*list);

    slw::sim::SimSnapshot snap{};
    world.write_snapshot(snap);
    REQUIRE(snap.ambient_generics.size() == 2u);

    auto find_amb = [&](uint32_t id) -> const slw::sim::AmbientGenericSnapshot* {
        for (const auto& a : snap.ambient_generics) {
            if (a.entity_id == id) return &a;
        }
        return nullptr;
    };

    const uint32_t id_auto = world.find_first_entity_by_target("amb_auto");
    const uint32_t id_silent = world.find_first_entity_by_target("amb_silent");
    REQUIRE(id_auto != slw::sim::k_invalid_entity_id);
    REQUIRE(id_silent != slw::sim::k_invalid_entity_id);

    const auto* a0 = find_amb(id_auto);
    const auto* a1 = find_amb(id_silent);
    REQUIRE(a0 != nullptr);
    REQUIRE(a1 != nullptr);

    // amb_auto starts playing at SourceEntityName's position
    CHECK(a0->playing == true);
    CHECK(a0->play_seq == 1u);
    CHECK(a0->volume == doctest::Approx(0.8f));
    CHECK(a0->is_looped == true);
    CHECK(a0->is_global == false);
    CHECK(a0->pos.x == doctest::Approx(250.0f));
    CHECK(a0->pos.y == doctest::Approx(100.0f));
    CHECK(a0->pos.z == doctest::Approx(50.0f));

    // amb_silent starts silent, global, non-looped (spawnflags = 1 | 16 | 32 = 49)
    CHECK(a1->playing == false);
    CHECK(a1->play_seq == 0u);
    CHECK(a1->is_global == true);
    CHECK(a1->is_looped == false);

    // Entity I/O: PlaySound, Volume, Pitch, StopSound, ToggleSound, FadeIn, FadeOut
    world.dispatch_input("amb_silent", "PlaySound");
    world.dispatch_input("amb_silent", "Volume", "5");
    world.dispatch_input("amb_silent", "Pitch", "125");
    world.step();
    world.write_snapshot(snap);
    a1 = find_amb(id_silent);
    REQUIRE(a1 != nullptr);
    CHECK(a1->playing == true);
    CHECK(a1->play_seq == 1u);
    CHECK(a1->volume == doctest::Approx(0.5f));
    CHECK(a1->pitch == doctest::Approx(125.0f));

    world.dispatch_input("amb_silent", "StopSound");
    world.step();
    world.write_snapshot(snap);
    a1 = find_amb(id_silent);
    CHECK(a1->playing == false);

    world.dispatch_input("amb_silent", "ToggleSound");
    world.step();
    world.write_snapshot(snap);
    a1 = find_amb(id_silent);
    CHECK(a1->playing == true);
    CHECK(a1->play_seq == 2u);

    world.dispatch_input("amb_silent", "FadeOut", "0.8");
    world.step();
    world.write_snapshot(snap);
    a1 = find_amb(id_silent);
    CHECK(a1->playing == false);
    CHECK(a1->fade_out_secs == doctest::Approx(0.8f));

    world.dispatch_input("amb_silent", "FadeIn", "1.5");
    world.step();
    world.write_snapshot(snap);
    a1 = find_amb(id_silent);
    CHECK(a1->playing == true);
    CHECK(a1->play_seq == 3u);
    CHECK(a1->fade_in_secs == doctest::Approx(1.5f));

    // Kill SourceEntityName target -> amb_auto falls back cleanly to its own origin (Review Focus #4)
    world.dispatch_input("speaker_target", "Kill");
    world.step();
    world.write_snapshot(snap);
    a0 = find_amb(id_auto);
    REQUIRE(a0 != nullptr);
    CHECK(a0->pos.x == doctest::Approx(10.0f));
    CHECK(a0->pos.y == doctest::Approx(20.0f));
    CHECK(a0->pos.z == doctest::Approx(30.0f));
}

TEST_CASE("Audio Sim: env_soundscape radius, Enable/Disable/Toggle, positions, and LOS preference") {
    constexpr std::string_view lump = R"(
{
"classname" "point_viewcontrol"
"origin" "0 0 0"
"angles" "0 0 0"
}
{
"classname" "info_target"
"targetname" "pt0"
"origin" "10 0 0"
}
{
"classname" "env_soundscape"
"targetname" "sc_near"
"soundscape" "near.sc"
"radius" "200"
"position0" "pt0"
"origin" "50 0 0"
}
{
"classname" "env_soundscape"
"targetname" "sc_far"
"soundscape" "far.sc"
"radius" "-1"
"origin" "0 100 0"
}
)";
    auto list = slw::formats::parse_entity_lump(lump);
    REQUIRE(list.has_value());

    slw::sim::SimWorld world;
    world.load(*list);
    const uint32_t id_near = world.find_first_entity_by_target("sc_near");
    const uint32_t id_far = world.find_first_entity_by_target("sc_far");

    slw::sim::SimSnapshot snap{};
    world.write_snapshot(snap);
    CHECK(snap.soundscape.active == true);
    CHECK(snap.soundscape.entity_id == static_cast<int32_t>(id_near));
    CHECK((snap.soundscape.position_valid_mask & 1u) != 0u);
    CHECK(snap.soundscape.positions[0].x == doctest::Approx(10.0f));

    // Disable sc_near -> switches to sc_far (infinite radius)
    world.dispatch_input("sc_near", "Disable");
    world.step();
    world.write_snapshot(snap);
    CHECK(snap.soundscape.active == true);
    CHECK(snap.soundscape.entity_id == static_cast<int32_t>(id_far));

    // Toggle sc_near back on -> selects sc_near again
    world.dispatch_input("sc_near", "Toggle");
    world.step();
    world.write_snapshot(snap);
    CHECK(snap.soundscape.entity_id == static_cast<int32_t>(id_near));

    // Place a solid wall at x=25 blocking LOS from (0,0,0) to sc_near (50,0,0), while sc_far (0,100,0) is visible.
    const std::vector<glm::vec3> wall_verts = {
        { 25.0f, -50.0f, -50.0f }, { 25.0f, 50.0f, -50.0f }, { 25.0f, 50.0f, 50.0f },
        { 25.0f, -50.0f, -50.0f }, { 25.0f, 50.0f, 50.0f },  { 25.0f, -50.0f, 50.0f },
    };
    slw::sim::NavCollisionBvh bvh;
    bvh.build_from_triangles(wall_verts);
    slw::formats::AinGraph empty_ain{};
    world.set_navigation_data(empty_ain, std::move(bvh));
    world.step();
    world.write_snapshot(snap);
    // LOS preference chooses visible sc_far over occluded closer sc_near
    CHECK(snap.soundscape.entity_id == static_cast<int32_t>(id_far));
}

namespace {

struct AudioTempDir {
    std::filesystem::path path;
    explicit AudioTempDir(std::string_view tag) {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        path =
            std::filesystem::temp_directory_path() / ("slw_audio_" + std::string(tag) + "_" + std::to_string(stamp));
        std::filesystem::create_directories(path);
    }
    ~AudioTempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
    void write_bytes(std::string_view rel, std::span<const std::byte> data) const {
        const auto full = path / rel;
        std::filesystem::create_directories(full.parent_path());
        std::ofstream ofs(full, std::ios::out | std::ios::binary);
        REQUIRE(ofs.is_open());
        if (!data.empty()) {
            ofs.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
        }
    }
    void write_text(std::string_view rel, std::string_view text) const {
        write_bytes(rel, std::span<const std::byte>(reinterpret_cast<const std::byte*>(text.data()), text.size()));
    }
};

std::vector<int16_t> make_sine_pcm16(uint32_t sample_rate, uint32_t frames, float freq_hz, float amp = 0.5f) {
    std::vector<int16_t> out(frames);
    constexpr float k_two_pi = 6.28318530718f;
    for (uint32_t i = 0; i < frames; ++i) {
        const float s = std::sin(k_two_pi * freq_hz * (static_cast<float>(i) / static_cast<float>(sample_rate)));
        out[i] = static_cast<int16_t>(std::clamp(s * amp, -1.0f, 1.0f) * 32767.0f);
    }
    return out;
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

TEST_CASE("Audio Engine: hybrid PCM16 + streaming cache, loop points, bogus loop safety, and missing assets") {
    AudioTempDir tmp("hybrid");

    // 1. Short looping WAV with smpl chunk (4800 frames = 0.1s at 48kHz, ~9.6 KB -> PCM16)
    auto tone_short = make_sine_pcm16(48000, 4800, 440.0f, 0.8f);
    auto wav_loop = build_synthetic_wav(48000, 1, tone_short, build_smpl_chunk(1000u, 3000u));
    tmp.write_bytes("sound/test/loop_short.wav", wav_loop);

    // 2. Bogus loop WAV whose smpl loop_start/end exceed frame count (Review Focus #2)
    auto wav_bogus = build_synthetic_wav(48000, 1, tone_short, build_smpl_chunk(999999u, 2000000u));
    tmp.write_bytes("sound/test/bogus_loop.wav", wav_bogus);

    // 3. Larger WAV exceeding a small custom threshold (24000 frames = 48 KB > 16 KB threshold -> streamed)
    auto tone_long = make_sine_pcm16(48000, 24000, 330.0f, 0.7f);
    auto wav_stream = build_synthetic_wav(48000, 1, tone_long);
    tmp.write_bytes("sound/test/long_stream.wav", wav_stream);

    // 4. Zero-byte corrupt file (Review Focus #3)
    tmp.write_bytes("sound/test/empty.wav", {});

    slw::vfs::FileSystem vfs;
    vfs.add_user_override_dir(tmp.path);

    constexpr std::string_view lump = R"(
{ "classname" "point_viewcontrol" "origin" "0 0 0" "angles" "0 0 0" }
{ "classname" "ambient_generic" "targetname" "a_loop" "message" "test/loop_short.wav" "health" "10" "spawnflags" "1" }
{ "classname" "ambient_generic" "targetname" "a_bogus" "message" "test/bogus_loop.wav" "health" "10" "spawnflags" "1" }
{ "classname" "ambient_generic" "targetname" "a_stream" "message" "test/long_stream.wav" "health" "10" "spawnflags" "1" }
{ "classname" "ambient_generic" "targetname" "a_missing" "message" "test/does_not_exist.wav" "health" "10" "spawnflags" "1" }
{ "classname" "ambient_generic" "targetname" "a_empty" "message" "test/empty.wav" "health" "10" "spawnflags" "1" }
)";
    auto entities = slw::formats::parse_entity_lump(lump);
    REQUIRE(entities.has_value());

    slw::sim::SimWorld world;
    world.load(*entities);
    slw::sim::SimSnapshot snap{};
    world.write_snapshot(snap);

    slw::audio::AudioConfig acfg{};
    acfg.open_device = false;
    acfg.volume = 1.0f;
    acfg.pcm_decode_threshold_bytes = 16u * 1024u; // Forces long_stream.wav onto streaming decoder

    slw::audio::AudioEngine engine;
    REQUIRE(engine.init(acfg).has_value());
    REQUIRE(engine.load_map_audio(vfs, *entities).has_value());

    const auto st_after_load = engine.stats();
    CHECK(st_after_load.loaded_clips == 3u);
    CHECK(st_after_load.missing_assets == 2u); // missing + empty skipped cleanly

    slw::audio::ListenerState listener{};
    engine.sync_snapshot(snap, listener);
    CHECK(engine.stats().active_voices == 3u);

    // Mix 0.3 seconds (14400 frames) — well past 4800-frame short clip to prove looping + streaming
    std::vector<float> buf(4800u * 2u, 0.0f);
    engine.mix_frames(buf.data(), 4800u, 48000u);
    engine.mix_frames(buf.data(), 4800u, 48000u);
    engine.mix_frames(buf.data(), 4800u, 48000u);
    auto [rms_l, rms_r] = compute_stereo_rms(buf);
    CHECK(rms_l > 0.05f);
    CHECK(rms_r > 0.05f);
    CHECK(rms_l == doctest::Approx(rms_r).epsilon(0.02f)); // All global -> equal L/R

    // Pause mute ramps smoothly down to silence within ~50 ms (2400 frames)
    engine.set_paused_mute(true);
    std::vector<float> ramp_buf(3000u * 2u, 0.0f);
    engine.mix_frames(ramp_buf.data(), 3000u, 48000u);
    // Tail after 50 ms must be silent
    float tail_peak = 0.0f;
    for (size_t i = 2600u * 2u; i < ramp_buf.size(); ++i) {
        tail_peak = std::max(tail_peak, std::abs(ramp_buf[i]));
    }
    CHECK(tail_peak == doctest::Approx(0.0f));

    engine.unload_map();
    CHECK(engine.stats().active_voices == 0u);
    engine.shutdown();
}

TEST_CASE("Audio Engine: stereo panning, soundscript precedence, soundscape crossfade/cycle, and voice cap") {
    AudioTempDir tmp("spatial");

    auto tone = make_sine_pcm16(48000, 9600, 500.0f, 0.8f);
    tmp.write_bytes("sound/test/tone.wav", build_synthetic_wav(48000, 1, tone));
    tmp.write_text("scripts/game_sounds_manifest.txt", R"(
"game_sounds_manifest"
{
    "precache_file" "scripts/game_sounds_test.txt"
}
)");
    tmp.write_text("scripts/game_sounds_test.txt", R"(
"Test.GlobalHalf"
{
    "volume" "0.5"
    "soundlevel" "SNDLVL_NONE"
    "pitch" "100"
    "wave" "test/tone.wav"
}
)");
    tmp.write_text("scripts/soundscapes_manifest.txt", R"(
"soundscapes_manifest"
{
    "file" "scripts/soundscapes_test.txt"
}
)");
    // Cyclic soundscapes A <-> B must stop at depth 8 without hanging (Review Focus #1)
    tmp.write_text("scripts/soundscapes_test.txt", R"(
"sc.cycle_a"
{
    "playlooping" { "volume" "0.4" "wave" "test/tone.wav" }
    "playsoundscape" { "name" "sc.cycle_b" "volume" "0.9" }
}
"sc.cycle_b"
{
    "playsoundscape" { "name" "sc.cycle_a" "volume" "0.9" }
}
"sc.two"
{
    "playlooping" { "volume" "0.6" "wave" "test/tone.wav" }
}
)");

    slw::vfs::FileSystem vfs;
    vfs.add_user_override_dir(tmp.path);

    // Test 1: Spatial panning to listener's right (Source +X forward, -Y right -> source at (0, -200, 0))
    {
        constexpr std::string_view lump = R"(
{ "classname" "point_viewcontrol" "origin" "0 0 0" "angles" "0 0 0" }
{ "classname" "ambient_generic" "targetname" "right_src" "message" "test/tone.wav" "health" "10" "radius" "1000" "spawnflags" "0" "origin" "0 -200 0" }
)";
        auto entities = slw::formats::parse_entity_lump(lump);
        REQUIRE(entities.has_value());
        slw::sim::SimWorld world;
        world.load(*entities);
        slw::sim::SimSnapshot snap{};
        world.write_snapshot(snap);

        slw::audio::AudioConfig acfg{};
        acfg.open_device = false;
        acfg.volume = 1.0f;
        slw::audio::AudioEngine engine;
        REQUIRE(engine.init(acfg).has_value());
        REQUIRE(engine.load_map_audio(vfs, *entities).has_value());

        slw::audio::ListenerState listener{};
        listener.origin = { 0.0f, 0.0f, 0.0f };
        listener.forward = { 1.0f, 0.0f, 0.0f };
        listener.right = { 0.0f, -1.0f, 0.0f };
        engine.sync_snapshot(snap, listener);

        std::vector<float> buf(4800u * 2u, 0.0f);
        engine.mix_frames(buf.data(), 4800u, 48000u);
        auto [rms_l, rms_r] = compute_stereo_rms(buf);
        CHECK(rms_r > rms_l * 3.0f);
        engine.shutdown();
    }

    // Test 2: Soundscript SNDLVL_NONE overrides spatial ambient_generic even far away (> radius)
    {
        constexpr std::string_view lump = R"(
{ "classname" "point_viewcontrol" "origin" "0 0 0" "angles" "0 0 0" }
{ "classname" "ambient_generic" "targetname" "far_music" "message" "Test.GlobalHalf" "health" "10" "radius" "100" "spawnflags" "0" "origin" "9000 0 0" }
)";
        auto entities = slw::formats::parse_entity_lump(lump);
        REQUIRE(entities.has_value());
        slw::sim::SimWorld world;
        world.load(*entities);
        slw::sim::SimSnapshot snap{};
        world.write_snapshot(snap);

        slw::audio::AudioConfig acfg{};
        acfg.open_device = false;
        acfg.volume = 1.0f;
        slw::audio::AudioEngine engine;
        REQUIRE(engine.init(acfg).has_value());
        REQUIRE(engine.load_map_audio(vfs, *entities).has_value());
        engine.sync_snapshot(snap, slw::audio::ListenerState{});

        std::vector<float> buf(4800u * 2u, 0.0f);
        engine.mix_frames(buf.data(), 4800u, 48000u);
        auto [rms_l, rms_r] = compute_stereo_rms(buf);
        CHECK(rms_l > 0.05f);
        CHECK(rms_l == doctest::Approx(rms_r).epsilon(0.01f));
        engine.shutdown();
    }

    // Test 3: Cyclic soundscape + crossfade + voice cap <= 64
    {
        std::string lump = R"({ "classname" "point_viewcontrol" "origin" "0 0 0" "angles" "0 0 0" }
{ "classname" "env_soundscape" "targetname" "sc1" "soundscape" "sc.cycle_a" "radius" "200" "origin" "10 0 0" }
{ "classname" "env_soundscape" "targetname" "sc2" "soundscape" "sc.two" "radius" "200" "origin" "50 0 0" }
)";
        for (int i = 0; i < 80; ++i) {
            lump += R"({ "classname" "ambient_generic" "message" "test/tone.wav" "health" "10" "spawnflags" "1" })" "\n";
        }
        auto entities = slw::formats::parse_entity_lump(lump);
        REQUIRE(entities.has_value());
        slw::sim::SimWorld world;
        world.load(*entities);
        slw::sim::SimSnapshot snap{};
        world.write_snapshot(snap);

        slw::audio::AudioConfig acfg{};
        acfg.open_device = false;
        acfg.volume = 1.0f;
        slw::audio::AudioEngine engine;
        REQUIRE(engine.init(acfg).has_value());
        REQUIRE(engine.load_map_audio(vfs, *entities).has_value());
        engine.sync_snapshot(snap, slw::audio::ListenerState{});
        CHECK(engine.stats().active_voices <= slw::audio::k_max_voices);

        // Switch soundscape sc1 -> sc2 and verify crossfade progresses cleanly
        world.dispatch_input("sc1", "Disable");
        world.step();
        world.write_snapshot(snap);
        engine.sync_snapshot(snap, slw::audio::ListenerState{});
        std::vector<float> buf(4800u * 2u, 0.0f);
        engine.mix_frames(buf.data(), 4800u, 48000u);
        CHECK(engine.stats().active_voices <= slw::audio::k_max_voices);
        engine.shutdown();
    }
}

TEST_CASE("Audio Engine: review fixes — staged prepare/commit, streaming loop/pitch, 1-frame smpl, and NaN safety") {
    AudioTempDir tmp("review_fixes");

    // Map A tone (48 kHz, short PCM16)
    auto tone_a = make_sine_pcm16(48000, 4800, 440.0f, 0.8f);
    tmp.write_bytes("sound/test/map_a.wav", build_synthetic_wav(48000, 1, tone_a));

    // Streaming WAV at 22050 Hz (10000 frames = 20 KB > 8 KB threshold) with smpl loop [1000, 2000]:
    // Frames [0..2000) have a loud 440 Hz tone; frames [2000..10000) are pure silence (0).
    // If loop_end_frame (2000) is honored at source rate, mixing 0.5 s at 48 kHz stays continuously loud;
    // if loop_end_frame is ignored, it plays into the silent tail [2000..10000) and goes silent!
    std::vector<int16_t> stream_samples(10000, 0);
    auto head_tone = make_sine_pcm16(22050, 2000, 440.0f, 0.9f);
    std::copy(head_tone.begin(), head_tone.end(), stream_samples.begin());
    tmp.write_bytes("sound/test/stream_22k_subloop.wav",
                    build_synthetic_wav(22050, 1, stream_samples, build_smpl_chunk(1000u, 2000u)));

    // 1-frame smpl loop [0, 1] on a 48000-frame WAV (Review Finding #5: O(1) wrap, no unbounded while loop)
    auto tone_big = make_sine_pcm16(48000, 48000, 440.0f, 0.5f);
    tmp.write_bytes("sound/test/one_frame_loop.wav",
                    build_synthetic_wav(48000, 1, tone_big, build_smpl_chunk(0u, 1u)));

    tmp.write_text("scripts/soundscapes_manifest.txt", R"(
"soundscapes_manifest"
{
    "file" "scripts/soundscapes_rf.txt"
}
)");
    tmp.write_text("scripts/soundscapes_rf.txt", R"(
"sc.one_frame"
{
    "playlooping" { "volume" "nan" "pitch" "inf" "wave" "test/one_frame_loop.wav" }
}
)");

    slw::vfs::FileSystem vfs;
    vfs.add_user_override_dir(tmp.path);

    // 1. Staged prepare_map_audio must NOT disturb Map A until commit_prepared_map_audio is called (Findings #1 & #2)
    constexpr std::string_view lump_a = R"(
{ "classname" "point_viewcontrol" "origin" "0 0 0" "angles" "0 0 0" }
{ "classname" "ambient_generic" "targetname" "a" "message" "test/map_a.wav" "health" "10" "spawnflags" "1" }
)";
    constexpr std::string_view lump_b = R"(
{ "classname" "point_viewcontrol" "origin" "0 0 0" "angles" "0 0 0" }
{ "classname" "ambient_generic" "targetname" "b" "message" "test/stream_22k_subloop.wav" "health" "10" "pitch" "200" "spawnflags" "1" }
)";
    auto ents_a = slw::formats::parse_entity_lump(lump_a);
    auto ents_b = slw::formats::parse_entity_lump(lump_b);
    REQUIRE(ents_a.has_value());
    REQUIRE(ents_b.has_value());

    slw::audio::AudioConfig acfg{};
    acfg.open_device = false;
    acfg.volume = 1.0f;
    acfg.pcm_decode_threshold_bytes = 8u * 1024u; // Forces stream_22k_subloop.wav onto streaming path

    slw::audio::AudioEngine engine;
    REQUIRE(engine.init(acfg).has_value());
    REQUIRE(engine.load_map_audio(vfs, *ents_a).has_value());

    slw::sim::SimWorld world_a;
    world_a.load(*ents_a);
    slw::sim::SimSnapshot snap_a{};
    world_a.write_snapshot(snap_a);
    engine.sync_snapshot(snap_a, slw::audio::ListenerState{});
    CHECK(engine.stats().active_voices == 1u);

    // Prepare Map B off-commit; Map A must still have its active voice and keep mixing cleanly!
    auto prepared_b = engine.prepare_map_audio(vfs, *ents_b);
    REQUIRE(prepared_b.has_value());
    CHECK(engine.stats().active_voices == 1u);
    std::vector<float> buf(4800u * 2u, 0.0f);
    engine.mix_frames(buf.data(), 4800u, 48000u);
    auto [rl_a, rr_a] = compute_stereo_rms(buf);
    CHECK(rl_a > 0.05f);

    // Now commit Map B and verify 22.05 kHz streaming voice honors source-rate smpl [1000, 2000] & pitch=200
    engine.commit_prepared_map_audio(std::move(*prepared_b));
    CHECK(engine.stats().active_voices == 0u);

    slw::sim::SimWorld world_b;
    world_b.load(*ents_b);
    slw::sim::SimSnapshot snap_b{};
    world_b.write_snapshot(snap_b);
    engine.sync_snapshot(snap_b, slw::audio::ListenerState{});
    CHECK(engine.stats().active_voices == 1u);

    // Mix 0.4 s at 48 kHz (at 22050 Hz * 2.0 pitch = 44100 src frames/sec -> ~17640 src frames).
    // Because frames [2000..10000) are silent, the last block is ONLY non-silent if [1000, 2000) looped properly!
    for (int i = 0; i < 4; ++i) {
        engine.mix_frames(buf.data(), 4800u, 48000u);
    }
    auto [rl_b, rr_b] = compute_stereo_rms(buf);
    CHECK(rl_b > 0.05f);
    CHECK(rr_b > 0.05f);

    // 2. 1-frame smpl loop + NaN/Inf script tokens must complete fast and emit only finite samples (Findings #5 & #6)
    constexpr std::string_view lump_sc = R"(
{ "classname" "point_viewcontrol" "origin" "0 0 0" "angles" "0 0 0" }
{ "classname" "env_soundscape" "targetname" "sc_one" "soundscape" "sc.one_frame" "radius" "200" "origin" "0 0 0" }
)";
    auto ents_sc = slw::formats::parse_entity_lump(lump_sc);
    REQUIRE(ents_sc.has_value());
    slw::audio::AudioConfig acfg_pcm = acfg;
    acfg_pcm.pcm_decode_threshold_bytes = 2u * 1024u * 1024u;
    slw::audio::AudioEngine engine_sc;
    REQUIRE(engine_sc.init(acfg_pcm).has_value());
    REQUIRE(engine_sc.load_map_audio(vfs, *ents_sc).has_value());

    slw::sim::SimWorld world_sc;
    world_sc.load(*ents_sc);
    slw::sim::SimSnapshot snap_sc{};
    world_sc.write_snapshot(snap_sc);
    engine_sc.sync_snapshot(snap_sc, slw::audio::ListenerState{});
    engine_sc.mix_frames(buf.data(), 4800u, 48000u);
    for (float s : buf) {
        CHECK(std::isfinite(s));
    }

    engine_sc.shutdown();
    engine.shutdown();
}

TEST_CASE("Audio HL2 Integration: soundscripts, soundscapes, and background01..07 audio assets") {
    auto hl2_dir = slw::vfs::find_hl2_game_dir();
    if (!hl2_dir) {
        MESSAGE("Skipping HL2 audio integration test (Half-Life 2 not installed)");
        return;
    }

    slw::vfs::FileSystem vfs;
    REQUIRE(vfs.mount_game_directory(*hl2_dir).has_value());

    slw::audio::AudioConfig acfg{};
    acfg.open_device = false;
    acfg.volume = 0.5f;
    slw::audio::AudioEngine engine;
    REQUIRE(engine.init(acfg).has_value());
    engine.set_game_mount_key(hl2_dir->string());

    for (int i = 1; i <= 7; ++i) {
        const std::string map_path = "maps/background0" + std::to_string(i) + ".bsp";
        auto bsp_bytes = vfs.read_file(map_path);
        REQUIRE(bsp_bytes.has_value());
        auto bsp = slw::formats::parse_bsp(bsp_bytes->data);
        REQUIRE(bsp.has_value());

        REQUIRE(engine.load_map_audio(vfs, bsp->entities).has_value());
        CHECK(!engine.soundscripts().empty());
        CHECK(!engine.soundscapes().empty());

        // Every env_soundscape in background01..07 should exist in soundscapes table
        const auto scs = slw::formats::extract_soundscapes(bsp->entities);
        CHECK(!scs.empty());
        for (const auto& sc : scs) {
            const std::string key = slw::util::to_lower_ascii(sc.soundscape_name);
            CHECK_MESSAGE(engine.soundscapes().contains(key),
                          "Missing soundscape '", sc.soundscape_name, "' in ", map_path);
        }

        // Run a few sim ticks and mix 0.5s headlessly to ensure active soundscape + audible output on real HL2 maps
        slw::sim::SimWorld world;
        world.load(bsp->entities);
        world.step();
        slw::sim::SimSnapshot snap{};
        world.write_snapshot(snap);
        CHECK_MESSAGE(snap.soundscape.active, "Expected active soundscape on ", map_path);
        slw::audio::ListenerState listener{};
        listener.origin = snap.camera.curr_origin;
        engine.sync_snapshot(snap, listener);

        std::vector<float> buf(4800u * 2u, 0.0f);
        float max_rms = 0.0f;
        // Mix up to 8 seconds (0.1s per block) so playrandom-only soundscapes (e.g. background04 coast) fire too.
        for (int b = 0; b < 80; ++b) {
            engine.mix_frames(buf.data(), 4800u, 48000u);
            auto [rl, rr] = compute_stereo_rms(buf);
            max_rms = std::max(max_rms, std::max(rl, rr));
            if (max_rms > 0.0f && b >= 4) break;
        }
        CHECK_MESSAGE(max_rms > 0.0f, "Expected non-silent mixed audio on ", map_path);
    }

    engine.unload_map();
    engine.shutdown();
}

TEST_CASE("Audio EP2 Integration: ep2_background01..03 soundscapes and ep2_background02 audio assets") {
    auto hl2_dir = slw::vfs::find_hl2_game_dir();
    if (!hl2_dir) {
        MESSAGE("Skipping EP2 audio integration test (Half-Life 2 not installed)");
        return;
    }
    const auto ep2_dir = hl2_dir->parent_path() / "ep2";
    if (!std::filesystem::exists(ep2_dir / "maps" / "ep2_background02.bsp")) {
        MESSAGE("Skipping EP2 audio integration test (ep2 not installed)");
        return;
    }

    slw::vfs::FileSystem vfs;
    REQUIRE(vfs.mount_game_directory(ep2_dir).has_value());

    slw::audio::AudioConfig acfg{};
    acfg.open_device = false;
    acfg.volume = 0.5f;
    slw::audio::AudioEngine engine;
    REQUIRE(engine.init(acfg).has_value());
    engine.set_game_mount_key(ep2_dir.string());

    for (const char* map_name : { "ep2_background01", "ep2_background02", "ep2_background02a", "ep2_background03" }) {
        const std::string map_path = std::string("maps/") + map_name + ".bsp";
        auto bsp_bytes = vfs.read_file(map_path);
        REQUIRE(bsp_bytes.has_value());
        auto bsp = slw::formats::parse_bsp(bsp_bytes->data);
        REQUIRE(bsp.has_value());

        REQUIRE(engine.load_map_audio(vfs, bsp->entities).has_value());
        CHECK(engine.stats().missing_assets == 0u);

        const auto scs = slw::formats::extract_soundscapes(bsp->entities);
        CHECK(!scs.empty());
        for (const auto& sc : scs) {
            const std::string key = slw::util::to_lower_ascii(sc.soundscape_name);
            CHECK_MESSAGE(engine.soundscapes().contains(key),
                          "Missing soundscape '", sc.soundscape_name, "' in ", map_path);
        }

        slw::sim::SimWorld world;
        world.load(bsp->entities);
        world.step();
        slw::sim::SimSnapshot snap{};
        world.write_snapshot(snap);
        CHECK_MESSAGE(snap.soundscape.active, "Expected active soundscape on ", map_path);

        slw::audio::ListenerState listener{};
        listener.origin = snap.camera.curr_origin;
        engine.sync_snapshot(snap, listener);

        std::vector<float> buf(4800u * 2u, 0.0f);
        float max_rms = 0.0f;
        for (int b = 0; b < 80; ++b) {
            engine.mix_frames(buf.data(), 4800u, 48000u);
            auto [rl, rr] = compute_stereo_rms(buf);
            max_rms = std::max(max_rms, std::max(rl, rr));
            if (max_rms > 0.0f && b >= 4) break;
        }
        MESSAGE(map_path << ": soundscape_active=" << snap.soundscape.active
                         << " voices=" << engine.stats().active_voices
                         << " missing=" << engine.stats().missing_assets
                         << " max_rms=" << max_rms);
        CHECK_MESSAGE(max_rms > 0.0f, "Expected non-silent mixed audio on ", map_path);
    }

    engine.unload_map();
    engine.shutdown();
}

#ifdef _WIN32
TEST_CASE("Audio Mute: Win32 WASAPI AudioMuteWatcher lifecycle") {
    slw::host::AudioMuteWatcher watcher;
    std::atomic<int> cb_count{ 0 };
    auto r = watcher.start([&](bool /*active*/) { cb_count.fetch_add(1, std::memory_order_relaxed); });
    REQUIRE(r.has_value());
    watcher.set_enabled(false);
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    watcher.set_enabled(true);
    std::this_thread::sleep_for(std::chrono::milliseconds(60));
    (void)watcher.is_external_audio_active();
    watcher.stop();
    // Idempotent second stop
    watcher.stop();
}

TEST_CASE("Audio Mute: zero-hardcode loopback detection via endpoint mix conservation and self-echo breaker") {
    auto one = [](uint32_t pid, float peak) {
        return std::vector<slw::host::ExternalSessionSample>{ { pid, peak } };
    };

    // 1. Endpoint mix conservation: any unknown loopback PID (even with 1-frame-delayed peak) does NOT mute
    //    when endpoint_peak == self_peak (no other stream contributed to the endpoint mix).
    {
        slw::host::ExternalAudioEvaluator eval{};
        constexpr uint32_t k_loopback_pid = 21604u;
        CHECK(eval.evaluate(0.073672f, 0.073672f, one(k_loopback_pid, 0.073672f), 0.0) == false);
        CHECK(eval.evaluate(0.079911f, 0.079911f, one(k_loopback_pid, 0.098659f), 0.5) == false);
        CHECK(eval.evaluate(0.088000f, 0.088000f, one(k_loopback_pid, 0.074643f), 1.0) == false);

        // The moment a real external app mixes into the endpoint (endpoint_peak != self_peak), mute immediately!
        constexpr uint32_t k_real_app_pid = 3656u;
        const std::vector<slw::host::ExternalSessionSample> mixed = {
            { k_loopback_pid, 0.232f },
            { k_real_app_pid, 0.236f },
        };
        CHECK(eval.evaluate(0.020f, 0.236f, mixed, 1.5) == true);
    }

    // 2. Fallback self-echo circuit breaker when endpoint meter is unavailable or APO-altered (endpoint_peak < 0):
    //    Unknown loopback PID mirroring self_peak and dropping to 0 on mute is auto-ignored after 2 cycles.
    {
        slw::host::ExternalAudioEvaluator eval{};
        constexpr uint32_t k_echo_pid = 9999u;
        constexpr uint32_t k_music_pid = 5555u;

        // Cycle 1: triggers mute -> drops to 0 on mute (strike 1) -> unmutes after 1.5s hysteresis
        CHECK(eval.evaluate(0.08f, -1.0f, one(k_echo_pid, 0.08f), 0.0) == true);
        CHECK(eval.evaluate(0.0f, -1.0f, one(k_echo_pid, 0.0f), 0.5) == true);
        CHECK(eval.evaluate(0.0f, -1.0f, one(k_echo_pid, 0.0f), 2.0) == false);

        // Cycle 2: triggers mute again -> drops to 0 on mute (strike 2 -> permanently ignored & unmuted immediately!)
        CHECK(eval.evaluate(0.07f, -1.0f, one(k_echo_pid, 0.07f), 2.5) == true);
        CHECK(eval.evaluate(0.0f, -1.0f, one(k_echo_pid, 0.0f), 3.0) == false);
        CHECK(eval.is_ignored_loopback_pid(k_echo_pid));

        // Subsequent polls: echo_pid NEVER causes another cutout
        CHECK(eval.evaluate(0.09f, -1.0f, one(k_echo_pid, 0.09f), 3.5) == false);
        CHECK(eval.evaluate(0.08f, -1.0f, one(k_echo_pid, 0.08f), 4.0) == false);

        // Real app continues playing while slw-daemon is muted -> stays muted until 1.5s silence
        CHECK(eval.evaluate(0.08f, 0.14f, one(k_music_pid, 0.08f), 5.0) == true);
        CHECK(eval.evaluate(0.0f, 0.09f, one(k_music_pid, 0.09f), 5.5) == true);
        CHECK(eval.evaluate(0.0f, 0.07f, one(k_music_pid, 0.07f), 6.0) == true);
        CHECK(!eval.is_ignored_loopback_pid(k_music_pid));
        CHECK(eval.evaluate(0.0f, 0.0f, one(k_music_pid, 0.0f), 6.5) == true);
        CHECK(eval.evaluate(0.0f, 0.0f, one(k_music_pid, 0.0f), 7.4) == true);
        CHECK(eval.evaluate(0.0f, 0.0f, one(k_music_pid, 0.0f), 7.6) == false);
    }
}
#endif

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

TEST_CASE("Audio Formats: Real HL2 surfaceproperties, MDL sequence events, and scenes.image") {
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

TEST_CASE("Audio End-to-End: Real HL2 background01 produces audible NpcSfx audio") {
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

TEST_CASE("Audio Engine: 480-frame WASAPI chunks with Steam Audio HRTF have no boundary clicks") {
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
