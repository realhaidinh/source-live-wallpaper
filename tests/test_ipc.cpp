#include <doctest/doctest.h>

#include "slw/ipc/protocol.hpp"
#ifdef _WIN32
#include "slw/ipc/pipe_win32.hpp"
#endif

#include <array>
#include <chrono>
#include <cstring>
#include <thread>
#include <vector>

TEST_CASE("IPC frame encoding, decoding, and 1 MiB cap enforcement (M8)") {
    const auto payload = slw::ipc::serialize_load_map(slw::ipc::LoadMapPayload{ "background03", true });
    auto encoded = slw::ipc::encode_frame(slw::ipc::MsgType::LoadMap, payload, slw::ipc::k_flag_none);
    REQUIRE(encoded.has_value());
    CHECK(encoded->size() == slw::ipc::k_frame_header_bytes + payload.size());

    auto decoded = slw::ipc::decode_frame(*encoded);
    REQUIRE(decoded.has_value());
    CHECK(decoded->msg_type == slw::ipc::MsgType::LoadMap);
    CHECK(decoded->flags == slw::ipc::k_flag_none);

    auto lm = slw::ipc::deserialize_load_map(decoded->payload);
    REQUIRE(lm.has_value());
    CHECK(lm->map_name == "background03");
    CHECK(lm->persist == true);

    // Reject oversized payload > 1 MiB
    std::vector<std::byte> too_big(slw::ipc::k_max_payload_bytes + 1u);
    CHECK(!slw::ipc::encode_frame(slw::ipc::MsgType::Ack, too_big).has_value());

    // Reject truncated header
    std::vector<std::byte> tiny(4);
    CHECK(!slw::ipc::decode_frame_header(tiny).has_value());
}

TEST_CASE("IPC payload serialization round-trip (M8)") {
    // Telemetry
    slw::ipc::TelemetryPayload tel{};
    tel.fps = 59.8;
    tel.fps_cap = 60;
    tel.avg_rec_cpu_ms = 0.25;
    tel.avg_wall_ms = 0.80;
    tel.ram_mb = 285.5;
    tel.draw_calls = 612;
    tel.total_frames = 12345;
    tel.recoveries = 1;
    tel.paused = false;
    tel.pause_reasons = "None";
    tel.current_map = "background02";
    tel.active_monitor = "\\\\.\\DISPLAY1";
    tel.desktop_mode = "ClassicWorkerW";
    tel.last_load_ms = 84.2f;
    tel.last_load_cache_hit = true;
    tel.steam_audio_active = true;
    tel.embree_active = true;
    tel.probe_bake_in_progress = false;
    tel.probe_count = 128u;
    tel.audio_active_voices = 7u;

    const auto tel_bytes = slw::ipc::serialize_telemetry(tel);
    auto tel_out = slw::ipc::deserialize_telemetry(tel_bytes);
    REQUIRE(tel_out.has_value());
    CHECK(tel_out->fps == doctest::Approx(59.8));
    CHECK(tel_out->fps_cap == 60u);
    CHECK(tel_out->draw_calls == 612u);
    CHECK(tel_out->total_frames == 12345u);
    CHECK(tel_out->current_map == "background02");
    CHECK(tel_out->last_load_cache_hit == true);
    CHECK(tel_out->steam_audio_active == true);
    CHECK(tel_out->embree_active == true);
    CHECK(tel_out->probe_bake_in_progress == false);
    CHECK(tel_out->probe_count == 128u);
    CHECK(tel_out->audio_active_voices == 7u);

    // Backward-compatible legacy TelemetryPayload without trailing 11-byte audio stats + 8-byte empty game strings
    constexpr size_t k_empty_game_tail = sizeof(uint32_t) * 2u;
    REQUIRE(tel_bytes.size() > 11u + k_empty_game_tail);
    auto legacy_tel = slw::ipc::deserialize_telemetry(
        std::span<const std::byte>(tel_bytes.data(), tel_bytes.size() - (11u + k_empty_game_tail)));
    REQUIRE(legacy_tel.has_value());
    CHECK(legacy_tel->current_map == "background02");
    CHECK(legacy_tel->steam_audio_active == false);
    CHECK(legacy_tel->probe_count == 0u);
    CHECK(legacy_tel->current_game.empty());
    CHECK(legacy_tel->current_game_dir.empty());

    // ConfigData with custom GraphicsConfig
    slw::Config cfg{};
    cfg.game_dir = "E:/hl2";
    cfg.map = "background05";
    cfg.fps_cap = 30;
    cfg.exposure = 1.25f;
    cfg.pause_when_occluded = false;
    cfg.pause_on_battery = true;
    cfg.monitor = "span";
    cfg.enable_disk_cache = true;
    cfg.camera_override = slw::CameraOverride{ glm::vec3(1, 2, 3), glm::vec3(4, 5, 6), 85.0f };
    cfg.graphics = slw::graphics_preset_config(slw::QualityPreset::Low);
    cfg.graphics.resolution = slw::ResolutionTarget::P1440;

    const auto cfg_bytes = slw::ipc::serialize_config_data(cfg);
    auto cfg_out = slw::ipc::deserialize_config_data(cfg_bytes);
    REQUIRE(cfg_out.has_value());
    CHECK(cfg_out->map == "background05");
    CHECK(cfg_out->monitor == "span");
    CHECK(cfg_out->pause_when_occluded == false);
    REQUIRE(cfg_out->camera_override.has_value());
    CHECK(cfg_out->camera_override->fov == doctest::Approx(85.0f));
    CHECK(cfg_out->graphics == cfg.graphics);

    cfg.game = "bms";
    const auto game_bytes = slw::ipc::serialize_config_data(cfg);
    auto game_cfg = slw::ipc::deserialize_config_data(game_bytes);
    REQUIRE(game_cfg.has_value());
    CHECK(game_cfg->game == "bms");
    CHECK_FALSE(slw::ipc::deserialize_config_data(std::span(game_bytes).first(game_bytes.size() - 1)).has_value());

    // Legacy ConfigData without trailing 8 graphics bytes + 7 audio bytes + 1 pause_when_occluded byte + 3 enh bytes + 18 audio-upgrade bytes + 1 rt_mat_refl byte
    constexpr size_t k_audio_upgrade_tail = 18u + 1u;
    constexpr size_t k_post_gfx_tail = 7u + 1u + 3u + k_audio_upgrade_tail;
    REQUIRE(cfg_bytes.size() > 8u + k_post_gfx_tail);
    auto legacy_cfg = slw::ipc::deserialize_config_data(
        std::span<const std::byte>(cfg_bytes.data(), cfg_bytes.size() - (8u + k_post_gfx_tail)));
    REQUIRE(legacy_cfg.has_value());
    CHECK(legacy_cfg->graphics == slw::graphics_preset_config(slw::QualityPreset::High));
    CHECK(legacy_cfg->enable_audio == true);
    CHECK(legacy_cfg->pause_when_occluded == true);

    // Legacy 7-byte GraphicsConfig (no water_reflection_quality, audio, or pause_when_occluded)
    auto legacy7_cfg = slw::ipc::deserialize_config_data(
        std::span<const std::byte>(cfg_bytes.data(), cfg_bytes.size() - (1u + k_post_gfx_tail)));
    REQUIRE(legacy7_cfg.has_value());
    CHECK(legacy7_cfg->graphics.water_detail == cfg.graphics.water_detail);
    CHECK(legacy7_cfg->graphics.water_reflection_quality == slw::WaterReflectionQuality::High);
    CHECK(legacy7_cfg->pause_when_occluded == true);

    // Corrupted graphics enum byte is rejected
    auto bad_cfg_bytes = cfg_bytes;
    bad_cfg_bytes[cfg_bytes.size() - 1u - k_post_gfx_tail] = std::byte{ 99 };
    auto bad_cfg = slw::ipc::deserialize_config_data(bad_cfg_bytes);
    CHECK(!bad_cfg.has_value());
    if (!bad_cfg.has_value()) {
        CHECK(bad_cfg.error().code == slw::ErrorCode::InvalidFormat);
    }

    // SetGraphics round-trip and out-of-range enum rejection
    slw::ipc::SetGraphicsPayload sg{};
    sg.graphics = slw::graphics_preset_config(slw::QualityPreset::Medium);
    sg.graphics.texture_filtering = slw::TextureFilterMode::Aniso16x;
    sg.graphics.water_reflection_quality = slw::WaterReflectionQuality::High;
    sg.graphics.shadow_quality = slw::ShadowQuality::High;
    sg.graphics.volumetric_quality = slw::VolumetricQuality::Froxel;
    sg.graphics.enable_bloom = true;
    sg.persist = true;
    const auto sg_bytes = slw::ipc::serialize_set_graphics(sg);
    REQUIRE(sg_bytes.size() == 13u);
    auto sg_frame = slw::ipc::encode_frame(slw::ipc::MsgType::SetGraphics, sg_bytes, slw::ipc::k_flag_none);
    REQUIRE(sg_frame.has_value());
    auto sg_dec = slw::ipc::decode_frame(*sg_frame);
    REQUIRE(sg_dec.has_value());
    CHECK(sg_dec->msg_type == slw::ipc::MsgType::SetGraphics);
    auto sg_out = slw::ipc::deserialize_set_graphics(sg_dec->payload);
    REQUIRE(sg_out.has_value());
    CHECK(sg_out->graphics == sg.graphics);
    CHECK(sg_out->persist == true);

    slw::ipc::SetGraphicsPayload sg_rt = sg;
    sg_rt.graphics.shadow_quality = slw::ShadowQuality::RtContact;
    sg_rt.graphics.water_detail = slw::WaterDetail::RayTraced;
    sg_rt.graphics.rt_material_reflections = true;
    const auto sg_rt_bytes = slw::ipc::serialize_set_graphics(sg_rt);
    REQUIRE(sg_rt_bytes.size() == 13u);
    auto sg_rt_out = slw::ipc::deserialize_set_graphics(sg_rt_bytes);
    REQUIRE(sg_rt_out.has_value());
    CHECK(sg_rt_out->graphics.shadow_quality == slw::ShadowQuality::RtContact);
    CHECK(sg_rt_out->graphics.water_detail == slw::WaterDetail::RayTraced);
    CHECK(sg_rt_out->graphics.rt_material_reflections == true);

    // Legacy 12-byte SetGraphics payload (no rt_material_reflections byte) defaults rt_material_reflections to false
    std::vector<std::byte> legacy12_sg(sg_rt_bytes.begin(), sg_rt_bytes.begin() + 11);
    legacy12_sg.push_back(sg_rt_bytes.back());
    auto legacy12_sg_out = slw::ipc::deserialize_set_graphics(legacy12_sg);
    REQUIRE(legacy12_sg_out.has_value());
    CHECK(legacy12_sg_out->graphics.rt_material_reflections == false);
    CHECK(legacy12_sg_out->persist == true);

    // Legacy 9-byte SetGraphics payload (no shadows/volumetrics/bloom) defaults those to Off/Off/false
    std::vector<std::byte> legacy9_sg(sg_bytes.begin(), sg_bytes.begin() + 8);
    legacy9_sg.push_back(sg_bytes.back());
    auto legacy9_sg_out = slw::ipc::deserialize_set_graphics(legacy9_sg);
    REQUIRE(legacy9_sg_out.has_value());
    CHECK(legacy9_sg_out->graphics.water_reflection_quality == slw::WaterReflectionQuality::High);
    CHECK(legacy9_sg_out->graphics.shadow_quality == slw::ShadowQuality::Off);
    CHECK(legacy9_sg_out->graphics.volumetric_quality == slw::VolumetricQuality::Off);
    CHECK(legacy9_sg_out->graphics.enable_bloom == false);

    // Legacy 8-byte SetGraphics payload defaults water_reflection_quality to High
    std::vector<std::byte> legacy_sg(sg_bytes.begin(), sg_bytes.begin() + 7);
    legacy_sg.push_back(sg_bytes.back());
    auto legacy_sg_out = slw::ipc::deserialize_set_graphics(legacy_sg);
    REQUIRE(legacy_sg_out.has_value());
    CHECK(legacy_sg_out->graphics.water_reflection_quality == slw::WaterReflectionQuality::High);
    CHECK(legacy_sg_out->persist == true);

    for (size_t i = 0; i < 12u; ++i) {
        auto mutated = sg_bytes;
        mutated[i] = std::byte{ 99 };
        auto res = slw::ipc::deserialize_set_graphics(mutated);
        CHECK(!res.has_value());
        if (!res.has_value()) {
            CHECK(res.error().code == slw::ErrorCode::InvalidFormat);
        }
    }
    CHECK(!slw::ipc::deserialize_set_graphics(std::span<const std::byte>(sg_bytes.data(), 3u)).has_value());

    // MapList & MonitorList
    std::vector<std::string> maps = { "background01", "background02", "d1_trainstation_01" };
    auto maps_out = slw::ipc::deserialize_map_list(slw::ipc::serialize_map_list(maps));
    REQUIRE(maps_out.has_value());
    CHECK(*maps_out == maps);

    std::vector<slw::ipc::MonitorEntry> mons = { { 0, "\\\\.\\DISPLAY1", "DISPLAY1 (1920x1080) [Primary]", 0, 0, 1920,
                                                   1080, true } };
    auto mons_out = slw::ipc::deserialize_monitor_list(slw::ipc::serialize_monitor_list(mons));
    REQUIRE(mons_out.has_value());
    REQUIRE(mons_out->size() == 1);
    CHECK((*mons_out)[0].device_name == "\\\\.\\DISPLAY1");
    CHECK((*mons_out)[0].is_primary == true);
}

#ifdef _WIN32
TEST_CASE("Win32 Named Pipe IPC server/client handshake and command round-trip (M8)") {
    const std::wstring test_pipe = L"\\\\.\\pipe\\slw_ipc_unit_test_pipe";
    slw::ipc::PipeServer server;
    std::string last_loaded_map;
    slw::GraphicsConfig last_graphics{};

    auto start_res = server.start(
        [&](const slw::ipc::Frame& req) -> slw::ipc::Frame {
            if (req.msg_type == slw::ipc::MsgType::LoadMap) {
                auto p = slw::ipc::deserialize_load_map(req.payload);
                if (p) {
                    last_loaded_map = p->map_name;
                    return slw::ipc::Frame{ slw::ipc::MsgType::Ack, slw::ipc::k_flag_response,
                                            slw::ipc::serialize_ack({ "Loaded " + p->map_name }) };
                }
            } else if (req.msg_type == slw::ipc::MsgType::SetGraphics) {
                auto p = slw::ipc::deserialize_set_graphics(req.payload);
                if (p) {
                    last_graphics = p->graphics;
                    return slw::ipc::Frame{ slw::ipc::MsgType::Ack, slw::ipc::k_flag_response,
                                            slw::ipc::serialize_ack({ "Graphics updated" }) };
                }
            }
            return slw::ipc::Frame{ slw::ipc::MsgType::Error, slw::ipc::k_flag_response | slw::ipc::k_flag_error,
                                    slw::ipc::serialize_error({ 1u, "Unhandled" }) };
        },
        test_pipe, "0.2.0-test");
    REQUIRE(start_res.has_value());

    // Give server thread a moment to create the pipe instance.
    std::this_thread::sleep_for(std::chrono::milliseconds(50));

    slw::ipc::PipeClient client;
    REQUIRE(client.connect(test_pipe, 2000u).has_value());
    CHECK(client.is_connected());
    CHECK(client.daemon_version() == "0.2.0-test");

    // Ping -> Pong
    auto pong = client.send_request(slw::ipc::MsgType::Ping);
    REQUIRE(pong.has_value());
    CHECK(pong->msg_type == slw::ipc::MsgType::Pong);

    // LoadMap -> Ack
    auto lm_resp =
        client.send_request(slw::ipc::MsgType::LoadMap, slw::ipc::serialize_load_map({ "background04", false }));
    REQUIRE(lm_resp.has_value());
    CHECK(lm_resp->msg_type == slw::ipc::MsgType::Ack);
    auto ack = slw::ipc::deserialize_ack(lm_resp->payload);
    REQUIRE(ack.has_value());
    CHECK(ack->message == "Loaded background04");
    CHECK(last_loaded_map == "background04");

    // SetGraphics -> Ack
    const slw::GraphicsConfig want_gfx = slw::graphics_preset_config(slw::QualityPreset::Low);
    auto sg_resp = client.send_request(slw::ipc::MsgType::SetGraphics,
                                       slw::ipc::serialize_set_graphics({ want_gfx, false }));
    REQUIRE(sg_resp.has_value());
    CHECK(sg_resp->msg_type == slw::ipc::MsgType::Ack);
    CHECK(last_graphics == want_gfx);

    client.disconnect();
    server.stop();
    CHECK(!server.is_running());
}
#endif

TEST_CASE("IPC list deserializers reject truncated huge counts") {
    // 4-byte count claiming 10000 maps with 0 trailing bytes
    const uint32_t huge_count = 10000u;
    std::array<std::byte, 4> buf{};
    std::memcpy(buf.data(), &huge_count, sizeof(huge_count));
    CHECK(!slw::ipc::deserialize_map_list(buf).has_value());

    const uint32_t huge_mons = 200u;
    std::memcpy(buf.data(), &huge_mons, sizeof(huge_mons));
    CHECK(!slw::ipc::deserialize_monitor_list(buf).has_value());
}

TEST_CASE("IPC SetAudio round-trip, validation, and backward-compatible ConfigData") {
    slw::ipc::SetAudioPayload in{};
    in.enable_audio = false;
    in.audio_volume = 0.35f;
    in.auto_mute_other_audio = false;
    in.mute_when_paused = true;
    in.persist = false;

    auto encoded = slw::ipc::serialize_set_audio(in);
    auto decoded = slw::ipc::deserialize_set_audio(encoded);
    REQUIRE(decoded.has_value());
    CHECK(decoded->enable_audio == false);
    CHECK(decoded->audio_volume == doctest::Approx(0.35f));
    CHECK(decoded->auto_mute_other_audio == false);
    CHECK(decoded->mute_when_paused == true);
    CHECK(decoded->persist == false);

    // Invalid volume rejected
    slw::ipc::SetAudioPayload bad = in;
    bad.audio_volume = 1.5f;
    CHECK(!slw::ipc::deserialize_set_audio(slw::ipc::serialize_set_audio(bad)).has_value());
    bad.audio_volume = -0.01f;
    CHECK(!slw::ipc::deserialize_set_audio(slw::ipc::serialize_set_audio(bad)).has_value());
    bad.audio_volume = std::numeric_limits<float>::quiet_NaN();
    CHECK(!slw::ipc::deserialize_set_audio(slw::ipc::serialize_set_audio(bad)).has_value());

    // Truncated payload rejected
    CHECK(!slw::ipc::deserialize_set_audio(std::span<const std::byte>(encoded.data(), 3)).has_value());

    // Extended SetAudio round-trip with category volumes, output mode, and acoustics quality
    slw::ipc::SetAudioPayload ext{};
    ext.enable_audio = true;
    ext.audio_volume = 0.7f;
    ext.auto_mute_other_audio = true;
    ext.mute_when_paused = false;
    ext.persist = true;
    ext.audio_ambience_volume = 0.55f;
    ext.audio_music_volume = 0.30f;
    ext.audio_sfx_volume = 0.85f;
    ext.audio_dialogue_volume = 0.95f;
    ext.audio_output_mode = slw::AudioOutputMode::Speakers;
    ext.audio_acoustics_quality = slw::AcousticsQuality::Low;

    const auto ext_encoded = slw::ipc::serialize_set_audio(ext);
    REQUIRE(ext_encoded.size() == 8u + 18u);
    auto ext_decoded = slw::ipc::deserialize_set_audio(ext_encoded);
    REQUIRE(ext_decoded.has_value());
    CHECK(ext_decoded->audio_ambience_volume == doctest::Approx(0.55f));
    CHECK(ext_decoded->audio_music_volume == doctest::Approx(0.30f));
    CHECK(ext_decoded->audio_sfx_volume == doctest::Approx(0.85f));
    CHECK(ext_decoded->audio_dialogue_volume == doctest::Approx(0.95f));
    CHECK(ext_decoded->audio_output_mode == slw::AudioOutputMode::Speakers);
    CHECK(ext_decoded->audio_acoustics_quality == slw::AcousticsQuality::Low);

    // Backward-compatible legacy 8-byte SetAudio payload defaults new fields
    auto legacy_sa = slw::ipc::deserialize_set_audio(std::span<const std::byte>(ext_encoded.data(), 8u));
    REQUIRE(legacy_sa.has_value());
    CHECK(legacy_sa->audio_volume == doctest::Approx(0.7f));
    CHECK(legacy_sa->audio_ambience_volume == doctest::Approx(1.0f));
    CHECK(legacy_sa->audio_music_volume == doctest::Approx(0.8f));
    CHECK(legacy_sa->audio_sfx_volume == doctest::Approx(1.0f));
    CHECK(legacy_sa->audio_dialogue_volume == doctest::Approx(1.0f));
    CHECK(legacy_sa->audio_output_mode == slw::AudioOutputMode::Headphones);
    CHECK(legacy_sa->audio_acoustics_quality == slw::AcousticsQuality::High);

    // Out-of-range category float and invalid enum rejected in SetAudio
    {
        auto bad_ext = ext;
        bad_ext.audio_music_volume = 1.25f;
        CHECK(!slw::ipc::deserialize_set_audio(slw::ipc::serialize_set_audio(bad_ext)).has_value());
        bad_ext = ext;
        bad_ext.audio_dialogue_volume = -0.1f;
        CHECK(!slw::ipc::deserialize_set_audio(slw::ipc::serialize_set_audio(bad_ext)).has_value());
        bad_ext = ext;
        bad_ext.audio_output_mode = static_cast<slw::AudioOutputMode>(99);
        CHECK(!slw::ipc::deserialize_set_audio(slw::ipc::serialize_set_audio(bad_ext)).has_value());
        bad_ext = ext;
        bad_ext.audio_acoustics_quality = static_cast<slw::AcousticsQuality>(99);
        CHECK(!slw::ipc::deserialize_set_audio(slw::ipc::serialize_set_audio(bad_ext)).has_value());
    }

    // Full ConfigData round-trip with audio, pause_when_occluded, graphics enhancements, and audio upgrade fields
    slw::Config cfg{};
    cfg.map = "background02";
    cfg.enable_audio = false;
    cfg.audio_volume = 0.8f;
    cfg.auto_mute_other_audio = false;
    cfg.mute_when_paused = false;
    cfg.pause_when_occluded = false;
    cfg.graphics.shadow_quality = slw::ShadowQuality::Dynamic;
    cfg.graphics.volumetric_quality = slw::VolumetricQuality::Froxel;
    cfg.graphics.enable_bloom = true;
    cfg.audio_ambience_volume = 0.45f;
    cfg.audio_music_volume = 0.25f;
    cfg.audio_sfx_volume = 0.90f;
    cfg.audio_dialogue_volume = 0.80f;
    cfg.audio_output_mode = slw::AudioOutputMode::Speakers;
    cfg.audio_acoustics_quality = slw::AcousticsQuality::Off;
    auto cfg_bytes = slw::ipc::serialize_config_data(cfg);
    auto cfg_dec = slw::ipc::deserialize_config_data(cfg_bytes);
    REQUIRE(cfg_dec.has_value());
    CHECK(cfg_dec->enable_audio == false);
    CHECK(cfg_dec->audio_volume == doctest::Approx(0.8f));
    CHECK(cfg_dec->auto_mute_other_audio == false);
    CHECK(cfg_dec->mute_when_paused == false);
    CHECK(cfg_dec->pause_when_occluded == false);
    CHECK(cfg_dec->graphics.shadow_quality == slw::ShadowQuality::Dynamic);
    CHECK(cfg_dec->graphics.volumetric_quality == slw::VolumetricQuality::Froxel);
    CHECK(cfg_dec->graphics.enable_bloom == true);
    CHECK(cfg_dec->audio_ambience_volume == doctest::Approx(0.45f));
    CHECK(cfg_dec->audio_music_volume == doctest::Approx(0.25f));
    CHECK(cfg_dec->audio_sfx_volume == doctest::Approx(0.90f));
    CHECK(cfg_dec->audio_dialogue_volume == doctest::Approx(0.80f));
    CHECK(cfg_dec->audio_output_mode == slw::AudioOutputMode::Speakers);
    CHECK(cfg_dec->audio_acoustics_quality == slw::AcousticsQuality::Off);

    // Backward-compatible ConfigData without trailing 1-byte rt_material_reflections defaults it to false
    REQUIRE(cfg_bytes.size() > 1u);
    auto pre_rt_dec = slw::ipc::deserialize_config_data(
        std::span<const std::byte>(cfg_bytes.data(), cfg_bytes.size() - 1u));
    REQUIRE(pre_rt_dec.has_value());
    CHECK(pre_rt_dec->graphics.rt_material_reflections == false);

    // Backward-compatible ConfigData without trailing 18-byte audio upgrade + 1-byte rt_material_reflections defaults new fields
    constexpr size_t k_upgrade_bytes = 18u + 1u;
    REQUIRE(cfg_bytes.size() > k_upgrade_bytes);
    auto pre_upgrade_dec = slw::ipc::deserialize_config_data(
        std::span<const std::byte>(cfg_bytes.data(), cfg_bytes.size() - k_upgrade_bytes));
    REQUIRE(pre_upgrade_dec.has_value());
    CHECK(pre_upgrade_dec->graphics.enable_bloom == true);
    CHECK(pre_upgrade_dec->audio_ambience_volume == doctest::Approx(1.0f));
    CHECK(pre_upgrade_dec->audio_music_volume == doctest::Approx(0.8f));
    CHECK(pre_upgrade_dec->audio_sfx_volume == doctest::Approx(1.0f));
    CHECK(pre_upgrade_dec->audio_dialogue_volume == doctest::Approx(1.0f));
    CHECK(pre_upgrade_dec->audio_output_mode == slw::AudioOutputMode::Headphones);
    CHECK(pre_upgrade_dec->audio_acoustics_quality == slw::AcousticsQuality::High);

    // Backward-compatible ConfigData without trailing 3-byte graphics enhancement + 18-byte audio upgrade
    REQUIRE(cfg_bytes.size() > 3u + k_upgrade_bytes);
    auto pre_enh_dec = slw::ipc::deserialize_config_data(
        std::span<const std::byte>(cfg_bytes.data(), cfg_bytes.size() - (3u + k_upgrade_bytes)));
    REQUIRE(pre_enh_dec.has_value());
    CHECK(pre_enh_dec->pause_when_occluded == false);
    CHECK(pre_enh_dec->graphics.shadow_quality == slw::ShadowQuality::Off);
    CHECK(pre_enh_dec->graphics.volumetric_quality == slw::VolumetricQuality::Off);
    CHECK(pre_enh_dec->graphics.enable_bloom == false);

    // Backward-compatible ConfigData without trailing 1-byte pause_when_occluded + 3-byte enh + 18-byte audio upgrade
    REQUIRE(cfg_bytes.size() > 4u + k_upgrade_bytes);
    auto pre_pwo_dec = slw::ipc::deserialize_config_data(
        std::span<const std::byte>(cfg_bytes.data(), cfg_bytes.size() - (4u + k_upgrade_bytes)));
    REQUIRE(pre_pwo_dec.has_value());
    CHECK(pre_pwo_dec->enable_audio == false);
    CHECK(pre_pwo_dec->pause_when_occluded == true);

    // Backward-compatible legacy ConfigData without trailing 7-byte audio + 1-byte pwo + 3-byte enh + 18-byte upgrade
    REQUIRE(cfg_bytes.size() > 11u + k_upgrade_bytes);
    auto legacy_span = std::span<const std::byte>(cfg_bytes.data(), cfg_bytes.size() - (11u + k_upgrade_bytes));
    auto legacy_dec = slw::ipc::deserialize_config_data(legacy_span);
    REQUIRE(legacy_dec.has_value());
    CHECK(legacy_dec->map == "background02");
    CHECK(legacy_dec->enable_audio == true);
    CHECK(legacy_dec->audio_volume == doctest::Approx(0.5f));
    CHECK(legacy_dec->auto_mute_other_audio == true);
    CHECK(legacy_dec->mute_when_paused == true);
    CHECK(legacy_dec->pause_when_occluded == true);

    // SetSettings round-trip and backward compatibility for pause_when_occluded
    slw::ipc::SetSettingsPayload ss{};
    ss.exposure = 1.5f;
    ss.pause_on_battery = false;
    ss.monitor = "span";
    ss.enable_disk_cache = false;
    ss.game_dir = "E:/hl2";
    ss.persist = true;
    ss.enable_head_tracking = false;
    ss.enable_desktop_click = false;
    ss.pause_when_occluded = false;
    const auto ss_bytes = slw::ipc::serialize_set_settings(ss);
    auto ss_dec = slw::ipc::deserialize_set_settings(ss_bytes);
    REQUIRE(ss_dec.has_value());
    CHECK(ss_dec->pause_when_occluded == false);
    CHECK(ss_dec->pause_on_battery == false);
    CHECK(ss_dec->enable_head_tracking == false);
    CHECK(ss_dec->enable_desktop_click == false);

    // Legacy SetSettings without trailing 1-byte pause_when_occluded defaults to true
    auto ss_legacy8 = slw::ipc::deserialize_set_settings(
        std::span<const std::byte>(ss_bytes.data(), ss_bytes.size() - 1u));
    REQUIRE(ss_legacy8.has_value());
    CHECK(ss_legacy8->enable_head_tracking == false);
    CHECK(ss_legacy8->enable_desktop_click == false);
    CHECK(ss_legacy8->pause_when_occluded == true);

    // Legacy SetSettings without M11 flags or pause_when_occluded defaults all three to true
    auto ss_legacy6 = slw::ipc::deserialize_set_settings(
        std::span<const std::byte>(ss_bytes.data(), ss_bytes.size() - 3u));
    REQUIRE(ss_legacy6.has_value());
    CHECK(ss_legacy6->enable_head_tracking == true);
    CHECK(ss_legacy6->enable_desktop_click == true);
    CHECK(ss_legacy6->pause_when_occluded == true);
}

TEST_CASE("IPC multi-game protocol round-trip, legacy compatibility, and bounds checks") {
    // MsgType::ListGames / MsgType::GameList frame encoding & GameList round-trip
    const std::vector<slw::ipc::GameEntry> games = {
        { "hl2", "Half-Life 2", "E:/Steam/Half-Life 2/hl2", false },
        { "bms", "Black Mesa", "E:/Steam/Black Mesa/bms", false },
        { "custom", "Custom Game", "D:/Mods/my_mod", true },
    };
    const auto gl_bytes = slw::ipc::serialize_game_list(games);
    auto lg_frame = slw::ipc::encode_frame(slw::ipc::MsgType::ListGames);
    REQUIRE(lg_frame.has_value());
    auto lg_dec = slw::ipc::decode_frame(*lg_frame);
    REQUIRE(lg_dec.has_value());
    CHECK(lg_dec->msg_type == slw::ipc::MsgType::ListGames);

    auto gl_frame = slw::ipc::encode_frame(slw::ipc::MsgType::GameList, gl_bytes, slw::ipc::k_flag_response);
    REQUIRE(gl_frame.has_value());
    auto gl_dec_frame = slw::ipc::decode_frame(*gl_frame);
    REQUIRE(gl_dec_frame.has_value());
    CHECK(gl_dec_frame->msg_type == slw::ipc::MsgType::GameList);

    auto gl_out = slw::ipc::deserialize_game_list(gl_dec_frame->payload);
    REQUIRE(gl_out.has_value());
    REQUIRE(gl_out->size() == 3u);
    CHECK((*gl_out)[0].id == "hl2");
    CHECK((*gl_out)[0].display_name == "Half-Life 2");
    CHECK((*gl_out)[0].game_dir == "E:/Steam/Half-Life 2/hl2");
    CHECK((*gl_out)[0].is_custom == false);
    CHECK((*gl_out)[1].id == "bms");
    CHECK((*gl_out)[1].display_name == "Black Mesa");
    CHECK((*gl_out)[1].game_dir == "E:/Steam/Black Mesa/bms");
    CHECK((*gl_out)[1].is_custom == false);
    CHECK((*gl_out)[2].id == "custom");
    CHECK((*gl_out)[2].display_name == "Custom Game");
    CHECK((*gl_out)[2].game_dir == "D:/Mods/my_mod");
    CHECK((*gl_out)[2].is_custom == true);

    // Empty GameList round-trip
    auto gl_empty = slw::ipc::deserialize_game_list(slw::ipc::serialize_game_list({}));
    REQUIRE(gl_empty.has_value());
    CHECK(gl_empty->empty());

    // ListMapsPayload round-trip & empty span legacy caller support
    slw::ipc::ListMapsPayload lmp{};
    lmp.game = "bms";
    lmp.game_dir = "";
    const auto lmp_bytes = slw::ipc::serialize_list_maps(lmp);
    auto lmp_out = slw::ipc::deserialize_list_maps(lmp_bytes);
    REQUIRE(lmp_out.has_value());
    CHECK(lmp_out->game == "bms");
    CHECK(lmp_out->game_dir.empty());

    auto lmp_legacy = slw::ipc::deserialize_list_maps({});
    REQUIRE(lmp_legacy.has_value());
    CHECK(lmp_legacy->game.empty());
    CHECK(lmp_legacy->game_dir.empty());

    // LoadMapPayload round-trip with game / game_dir and legacy backward compatibility
    slw::ipc::LoadMapPayload lm{};
    lm.map_name = "background16";
    lm.persist = true;
    lm.game = "bms";
    lm.game_dir = "";
    const auto lm_bytes = slw::ipc::serialize_load_map(lm);
    auto lm_out = slw::ipc::deserialize_load_map(lm_bytes);
    REQUIRE(lm_out.has_value());
    CHECK(lm_out->map_name == "background16");
    CHECK(lm_out->persist == true);
    CHECK(lm_out->game == "bms");
    CHECK(lm_out->game_dir.empty());

    // Legacy LoadMapPayload without trailing game/game_dir (4 + 12 + 1 = 17 bytes)
    constexpr size_t k_legacy_lm_size = sizeof(uint32_t) + 12u + 1u;
    REQUIRE(lm_bytes.size() > k_legacy_lm_size);
    auto lm_legacy = slw::ipc::deserialize_load_map(std::span<const std::byte>(lm_bytes.data(), k_legacy_lm_size));
    REQUIRE(lm_legacy.has_value());
    CHECK(lm_legacy->map_name == "background16");
    CHECK(lm_legacy->persist == true);
    CHECK(lm_legacy->game.empty());
    CHECK(lm_legacy->game_dir.empty());

    // TelemetryPayload round-trip with current_game / current_game_dir
    slw::ipc::TelemetryPayload tel{};
    tel.fps = 60.0;
    tel.current_map = "background16";
    tel.current_game = "bms";
    tel.current_game_dir = "E:/Steam/Black Mesa/bms";
    const auto tel_bytes = slw::ipc::serialize_telemetry(tel);
    auto tel_out = slw::ipc::deserialize_telemetry(tel_bytes);
    REQUIRE(tel_out.has_value());
    CHECK(tel_out->current_map == "background16");
    CHECK(tel_out->current_game == "bms");
    CHECK(tel_out->current_game_dir == "E:/Steam/Black Mesa/bms");

    // Legacy TelemetryPayload with audio stats but without trailing current_game / current_game_dir
    const size_t game_tail_bytes = sizeof(uint32_t) + tel.current_game.size() + sizeof(uint32_t) + tel.current_game_dir.size();
    REQUIRE(tel_bytes.size() > game_tail_bytes);
    auto tel_pre_game = slw::ipc::deserialize_telemetry(
        std::span<const std::byte>(tel_bytes.data(), tel_bytes.size() - game_tail_bytes));
    REQUIRE(tel_pre_game.has_value());
    CHECK(tel_pre_game->current_map == "background16");
    CHECK(tel_pre_game->current_game.empty());
    CHECK(tel_pre_game->current_game_dir.empty());

    // Truncated-buffer & huge-count rejection tests
    CHECK(!slw::ipc::deserialize_game_list(std::span<const std::byte>(gl_bytes.data(), gl_bytes.size() - 1u))
               .has_value());
    CHECK(!slw::ipc::deserialize_game_list(std::span<const std::byte>(gl_bytes.data(), 2u)).has_value());
    {
        const uint32_t huge_games = 300u;
        std::array<std::byte, 4> buf{};
        std::memcpy(buf.data(), &huge_games, sizeof(huge_games));
        CHECK(!slw::ipc::deserialize_game_list(buf).has_value());
    }

    CHECK(!slw::ipc::deserialize_list_maps(std::span<const std::byte>(lmp_bytes.data(), lmp_bytes.size() - 1u))
               .has_value());
    CHECK(!slw::ipc::deserialize_list_maps(std::span<const std::byte>(lmp_bytes.data(), 2u)).has_value());

    CHECK(!slw::ipc::deserialize_load_map(std::span<const std::byte>(lm_bytes.data(), lm_bytes.size() - 1u))
               .has_value());
    CHECK(!slw::ipc::deserialize_load_map(std::span<const std::byte>(lm_bytes.data(), 2u)).has_value());

    CHECK(!slw::ipc::deserialize_telemetry(std::span<const std::byte>(tel_bytes.data(), tel_bytes.size() - 1u))
               .has_value());
    CHECK(!slw::ipc::deserialize_telemetry(std::span<const std::byte>(tel_bytes.data(), 8u)).has_value());
}
