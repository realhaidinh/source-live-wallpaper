#include "slw/ipc/protocol.hpp"

#include "slw/core/binary_reader.hpp"

#include <cmath>

namespace slw::ipc {

namespace {

constexpr uint32_t k_max_list_entries = 16384u;
constexpr uint32_t k_max_str_bytes = 65536u;

void write_graphics_config(util::BinaryWriter& w, const GraphicsConfig& g) {
    w.write_pod(static_cast<uint8_t>(g.resolution));
    w.write_pod(static_cast<uint8_t>(g.anti_aliasing));
    w.write_pod(static_cast<uint8_t>(g.texture_filtering));
    w.write_pod(static_cast<uint8_t>(g.model_detail));
    w.write_pod(static_cast<uint8_t>(g.lighting_detail));
    w.write_pod(static_cast<uint8_t>(g.water_detail));
    w.write_pod(static_cast<uint8_t>(g.particle_detail));
    w.write_pod(static_cast<uint8_t>(g.water_reflection_quality));
}

bool read_graphics_config(util::BinaryReader& r, GraphicsConfig& g, bool read_ext = true) {
    uint8_t res = 0;
    uint8_t aa = 0;
    uint8_t tf = 0;
    uint8_t md = 0;
    uint8_t ld = 0;
    uint8_t wd = 0;
    uint8_t pd = 0;
    if (!r.read_pod(res) || !r.read_pod(aa) || !r.read_pod(tf) || !r.read_pod(md) || !r.read_pod(ld) ||
        !r.read_pod(wd) || !r.read_pod(pd)) {
        return false;
    }
    GraphicsConfig out{};
    out.resolution = static_cast<ResolutionTarget>(res);
    out.anti_aliasing = static_cast<AntiAliasingMode>(aa);
    out.texture_filtering = static_cast<TextureFilterMode>(tf);
    out.model_detail = static_cast<QualityLevel>(md);
    out.lighting_detail = static_cast<QualityLevel>(ld);
    out.water_detail = static_cast<WaterDetail>(wd);
    out.particle_detail = static_cast<QualityLevel>(pd);
    if (read_ext && !r.at_end()) {
        uint8_t wrq = 0;
        if (!r.read_pod(wrq)) {
            return false;
        }
        out.water_reflection_quality = static_cast<WaterReflectionQuality>(wrq);
    }
    if (!is_valid_graphics_config(out)) {
        return false;
    }
    g = out;
    return true;
}

} // namespace

Result<std::vector<std::byte>> encode_frame(MsgType type, std::span<const std::byte> payload, uint16_t flags) {
    if (payload.size() > k_max_payload_bytes) {
        return make_error(ErrorCode::OutOfBounds, "IPC payload exceeds 1 MiB limit ({} bytes)", payload.size());
    }
    util::BinaryWriter w(k_frame_header_bytes + payload.size());
    const uint32_t len = static_cast<uint32_t>(payload.size());
    const uint16_t raw_type = static_cast<uint16_t>(type);
    w.write_pod(len);
    w.write_pod(raw_type);
    w.write_pod(flags);
    if (!payload.empty()) {
        w.write_bytes(payload.data(), payload.size());
    }
    return w.take_bytes();
}

Result<FrameHeader> decode_frame_header(std::span<const std::byte> header_bytes) {
    util::BinaryReader r(header_bytes);
    FrameHeader hdr{};
    uint16_t raw_type = 0;
    if (!r.read_pod(hdr.length) || !r.read_pod(raw_type) || !r.read_pod(hdr.flags)) {
        return make_error(ErrorCode::OutOfBounds, "Truncated IPC frame header");
    }
    if (hdr.length > k_max_payload_bytes) {
        return make_error(ErrorCode::OutOfBounds, "IPC frame length {} exceeds 1 MiB cap", hdr.length);
    }
    hdr.msg_type = static_cast<MsgType>(raw_type);
    return hdr;
}

Result<Frame> decode_frame(std::span<const std::byte> frame_bytes) {
    auto hdr_res = decode_frame_header(frame_bytes);
    if (!hdr_res) return std::unexpected(hdr_res.error());

    if (!util::has_range(frame_bytes, k_frame_header_bytes, hdr_res->length)) {
        return make_error(ErrorCode::OutOfBounds, "Truncated IPC frame payload");
    }
    Frame f{};
    f.msg_type = hdr_res->msg_type;
    f.flags = hdr_res->flags;
    f.payload.assign(frame_bytes.begin() + static_cast<std::ptrdiff_t>(k_frame_header_bytes),
                     frame_bytes.begin() + static_cast<std::ptrdiff_t>(k_frame_header_bytes + hdr_res->length));
    return f;
}

std::vector<std::byte> serialize_hello(const HelloPayload& p) {
    util::BinaryWriter w;
    w.write_pod(p.protocol_version);
    return w.take_bytes();
}

Result<HelloPayload> deserialize_hello(std::span<const std::byte> bytes) {
    util::BinaryReader r(bytes);
    HelloPayload p{};
    if (!r.read_pod(p.protocol_version) || !r.at_end()) {
        return make_error(ErrorCode::InvalidFormat, "Invalid Hello payload");
    }
    return p;
}

std::vector<std::byte> serialize_hello_ack(const HelloAckPayload& p) {
    util::BinaryWriter w;
    w.write_pod(p.protocol_version);
    w.write_string(p.daemon_version);
    return w.take_bytes();
}

Result<HelloAckPayload> deserialize_hello_ack(std::span<const std::byte> bytes) {
    util::BinaryReader r(bytes);
    HelloAckPayload p{};
    if (!r.read_pod(p.protocol_version) || !r.read_string(p.daemon_version, k_max_str_bytes) || !r.at_end()) {
        return make_error(ErrorCode::InvalidFormat, "Invalid HelloAck payload");
    }
    return p;
}

std::vector<std::byte> serialize_load_map(const LoadMapPayload& p) {
    util::BinaryWriter w;
    w.write_string(p.map_name);
    w.write_bool(p.persist);
    w.write_string(p.game);
    w.write_string(p.game_dir);
    return w.take_bytes();
}

Result<LoadMapPayload> deserialize_load_map(std::span<const std::byte> bytes) {
    util::BinaryReader r(bytes);
    LoadMapPayload p{};
    if (!r.read_string(p.map_name, k_max_str_bytes) || !r.read_bool(p.persist)) {
        return make_error(ErrorCode::InvalidFormat, "Invalid LoadMap payload");
    }
    if (r.remaining() > 0) {
        if (!r.read_string(p.game, k_max_str_bytes) || !r.read_string(p.game_dir, k_max_str_bytes) || !r.at_end()) {
            return make_error(ErrorCode::InvalidFormat, "Invalid LoadMap game fields");
        }
    }
    return p;
}

std::vector<std::byte> serialize_set_fps_cap(const SetFpsCapPayload& p) {
    util::BinaryWriter w;
    w.write_pod(p.fps_cap);
    w.write_bool(p.persist);
    return w.take_bytes();
}

Result<SetFpsCapPayload> deserialize_set_fps_cap(std::span<const std::byte> bytes) {
    util::BinaryReader r(bytes);
    SetFpsCapPayload p{};
    if (!r.read_pod(p.fps_cap) || !r.read_bool(p.persist) || !r.at_end()) {
        return make_error(ErrorCode::InvalidFormat, "Invalid SetFpsCap payload");
    }
    return p;
}

std::vector<std::byte> serialize_set_camera_mode(const SetCameraModePayload& p) {
    util::BinaryWriter w;
    w.write_bool(p.use_override);
    w.write_pod(p.origin);
    w.write_pod(p.angles);
    w.write_pod(p.fov);
    w.write_bool(p.persist);
    return w.take_bytes();
}

Result<SetCameraModePayload> deserialize_set_camera_mode(std::span<const std::byte> bytes) {
    util::BinaryReader r(bytes);
    SetCameraModePayload p{};
    if (!r.read_bool(p.use_override) || !r.read_pod(p.origin) || !r.read_pod(p.angles) || !r.read_pod(p.fov) ||
        !r.read_bool(p.persist) || !r.at_end()) {
        return make_error(ErrorCode::InvalidFormat, "Invalid SetCameraMode payload");
    }
    return p;
}

std::vector<std::byte> serialize_set_settings(const SetSettingsPayload& p) {
    util::BinaryWriter w;
    w.write_pod(p.exposure);
    w.write_bool(p.pause_on_battery);
    w.write_string(p.monitor);
    w.write_bool(p.enable_disk_cache);
    w.write_string(p.game_dir);
    w.write_bool(p.persist);
    w.write_bool(p.enable_head_tracking);
    w.write_bool(p.enable_desktop_click);
    w.write_bool(p.pause_when_occluded);
    return w.take_bytes();
}

Result<SetSettingsPayload> deserialize_set_settings(std::span<const std::byte> bytes) {
    util::BinaryReader r(bytes);
    SetSettingsPayload p{};
    if (!r.read_pod(p.exposure) || !r.read_bool(p.pause_on_battery) || !r.read_string(p.monitor, k_max_str_bytes) ||
        !r.read_bool(p.enable_disk_cache) || !r.read_string(p.game_dir, k_max_str_bytes) || !r.read_bool(p.persist)) {
        return make_error(ErrorCode::InvalidFormat, "Invalid SetSettings payload");
    }
    if (!r.at_end()) {
        if (!r.read_bool(p.enable_head_tracking) || !r.read_bool(p.enable_desktop_click)) {
            return make_error(ErrorCode::InvalidFormat, "Invalid SetSettings M11 flags");
        }
        if (!r.at_end()) {
            if (!r.read_bool(p.pause_when_occluded) || !r.at_end()) {
                return make_error(ErrorCode::InvalidFormat, "Invalid SetSettings pause_when_occluded flag");
            }
        }
    }
    return p;
}

void write_graphics_enhancements(util::BinaryWriter& w, const GraphicsConfig& g) {
    w.write_pod(static_cast<uint8_t>(g.shadow_quality));
    w.write_pod(static_cast<uint8_t>(g.volumetric_quality));
    w.write_bool(g.enable_bloom);
}

bool read_graphics_enhancements(util::BinaryReader& r, GraphicsConfig& g) {
    uint8_t sq = 0;
    uint8_t vq = 0;
    bool bloom = false;
    if (!r.read_pod(sq) || !r.read_pod(vq) || !r.read_bool(bloom)) {
        return false;
    }
    g.shadow_quality = static_cast<ShadowQuality>(sq);
    g.volumetric_quality = static_cast<VolumetricQuality>(vq);
    g.enable_bloom = bloom;
    return is_valid_graphics_config(g);
}

std::vector<std::byte> serialize_set_graphics(const SetGraphicsPayload& p) {
    util::BinaryWriter w(13u);
    write_graphics_config(w, p.graphics);
    write_graphics_enhancements(w, p.graphics);
    w.write_bool(p.graphics.rt_material_reflections);
    w.write_bool(p.persist);
    return w.take_bytes();
}

Result<SetGraphicsPayload> deserialize_set_graphics(std::span<const std::byte> bytes) {
    util::BinaryReader r(bytes);
    SetGraphicsPayload p{};
    if (bytes.size() != 8u && bytes.size() != 9u && bytes.size() != 12u && bytes.size() != 13u) {
        return make_error(ErrorCode::InvalidFormat, "Invalid SetGraphics payload");
    }
    const bool has_ext = (bytes.size() >= 9u);
    if (!read_graphics_config(r, p.graphics, has_ext)) {
        return make_error(ErrorCode::InvalidFormat, "Invalid SetGraphics payload");
    }
    if (bytes.size() >= 12u && !read_graphics_enhancements(r, p.graphics)) {
        return make_error(ErrorCode::InvalidFormat, "Invalid SetGraphics enhancement payload");
    }
    if (bytes.size() == 13u && !r.read_bool(p.graphics.rt_material_reflections)) {
        return make_error(ErrorCode::InvalidFormat, "Invalid SetGraphics rt_material_reflections payload");
    }
    if (!r.read_bool(p.persist) || !r.at_end()) {
        return make_error(ErrorCode::InvalidFormat, "Invalid SetGraphics payload");
    }
    return p;
}

bool is_valid_unit_float(float v) noexcept {
    return std::isfinite(v) && v >= 0.0f && v <= 1.0f;
}

void write_audio_upgrade_fields(util::BinaryWriter& w, float ambience, float music, float sfx, float dialogue,
                                AudioOutputMode output_mode, AcousticsQuality acoustics_quality) {
    w.write_pod(ambience);
    w.write_pod(music);
    w.write_pod(sfx);
    w.write_pod(dialogue);
    w.write_pod(static_cast<uint8_t>(output_mode));
    w.write_pod(static_cast<uint8_t>(acoustics_quality));
}

bool read_audio_upgrade_fields(util::BinaryReader& r, float& ambience, float& music, float& sfx, float& dialogue,
                               AudioOutputMode& output_mode, AcousticsQuality& acoustics_quality) {
    float a = 1.0f;
    float m = 0.8f;
    float s = 1.0f;
    float d = 1.0f;
    uint8_t om = 0;
    uint8_t aq = 0;
    if (!r.read_pod(a) || !r.read_pod(m) || !r.read_pod(s) || !r.read_pod(d) || !r.read_pod(om) || !r.read_pod(aq)) {
        return false;
    }
    if (!is_valid_unit_float(a) || !is_valid_unit_float(m) || !is_valid_unit_float(s) || !is_valid_unit_float(d)) {
        return false;
    }
    if (om > static_cast<uint8_t>(AudioOutputMode::Speakers) || aq > static_cast<uint8_t>(AcousticsQuality::High)) {
        return false;
    }
    ambience = a;
    music = m;
    sfx = s;
    dialogue = d;
    output_mode = static_cast<AudioOutputMode>(om);
    acoustics_quality = static_cast<AcousticsQuality>(aq);
    return true;
}

std::vector<std::byte> serialize_set_audio(const SetAudioPayload& p) {
    util::BinaryWriter w(26u);
    w.write_bool(p.enable_audio);
    w.write_pod(p.audio_volume);
    w.write_bool(p.auto_mute_other_audio);
    w.write_bool(p.mute_when_paused);
    w.write_bool(p.persist);
    write_audio_upgrade_fields(w, p.audio_ambience_volume, p.audio_music_volume, p.audio_sfx_volume,
                               p.audio_dialogue_volume, p.audio_output_mode, p.audio_acoustics_quality);
    return w.take_bytes();
}

Result<SetAudioPayload> deserialize_set_audio(std::span<const std::byte> bytes) {
    util::BinaryReader r(bytes);
    SetAudioPayload p{};
    if (!r.read_bool(p.enable_audio) || !r.read_pod(p.audio_volume) || !r.read_bool(p.auto_mute_other_audio) ||
        !r.read_bool(p.mute_when_paused) || !r.read_bool(p.persist)) {
        return make_error(ErrorCode::InvalidFormat, "Invalid SetAudio payload");
    }
    if (!is_valid_unit_float(p.audio_volume)) {
        return make_error(ErrorCode::InvalidFormat, "Invalid audio_volume in SetAudio payload");
    }
    if (!r.at_end()) {
        if (!read_audio_upgrade_fields(r, p.audio_ambience_volume, p.audio_music_volume, p.audio_sfx_volume,
                                       p.audio_dialogue_volume, p.audio_output_mode, p.audio_acoustics_quality) ||
            !r.at_end()) {
            return make_error(ErrorCode::InvalidFormat, "Invalid extended audio fields in SetAudio payload");
        }
    }
    return p;
}

std::vector<std::byte> serialize_telemetry(const TelemetryPayload& p) {
    util::BinaryWriter w;
    w.write_pod(p.fps);
    w.write_pod(p.fps_cap);
    w.write_pod(p.avg_rec_cpu_ms);
    w.write_pod(p.avg_wall_ms);
    w.write_pod(p.ram_mb);
    w.write_pod(p.draw_calls);
    w.write_pod(p.total_frames);
    w.write_pod(p.recoveries);
    w.write_bool(p.paused);
    w.write_string(p.pause_reasons);
    w.write_string(p.current_map);
    w.write_string(p.active_monitor);
    w.write_string(p.desktop_mode);
    w.write_pod(p.last_load_ms);
    w.write_bool(p.last_load_cache_hit);
    w.write_bool(p.steam_audio_active);
    w.write_bool(p.embree_active);
    w.write_bool(p.probe_bake_in_progress);
    w.write_pod(p.probe_count);
    w.write_pod(p.audio_active_voices);
    w.write_string(p.current_game);
    w.write_string(p.current_game_dir);
    return w.take_bytes();
}

Result<TelemetryPayload> deserialize_telemetry(std::span<const std::byte> bytes) {
    util::BinaryReader r(bytes);
    TelemetryPayload p{};
    if (!r.read_pod(p.fps) || !r.read_pod(p.fps_cap) || !r.read_pod(p.avg_rec_cpu_ms) || !r.read_pod(p.avg_wall_ms) ||
        !r.read_pod(p.ram_mb) || !r.read_pod(p.draw_calls) || !r.read_pod(p.total_frames) ||
        !r.read_pod(p.recoveries) || !r.read_bool(p.paused) || !r.read_string(p.pause_reasons, k_max_str_bytes) ||
        !r.read_string(p.current_map, k_max_str_bytes) || !r.read_string(p.active_monitor, k_max_str_bytes) ||
        !r.read_string(p.desktop_mode, k_max_str_bytes) || !r.read_pod(p.last_load_ms) ||
        !r.read_bool(p.last_load_cache_hit)) {
        return make_error(ErrorCode::InvalidFormat, "Invalid Telemetry payload");
    }
    if (!r.at_end()) {
        if (!r.read_bool(p.steam_audio_active) || !r.read_bool(p.embree_active) ||
            !r.read_bool(p.probe_bake_in_progress) || !r.read_pod(p.probe_count) ||
            !r.read_pod(p.audio_active_voices)) {
            return make_error(ErrorCode::InvalidFormat, "Invalid Telemetry audio stats tail");
        }
        if (r.remaining() > 0) {
            if (!r.read_string(p.current_game, k_max_str_bytes) ||
                !r.read_string(p.current_game_dir, k_max_str_bytes) || !r.at_end()) {
                return make_error(ErrorCode::InvalidFormat, "Invalid Telemetry game fields tail");
            }
        }
    }
    return p;
}

std::vector<std::byte> serialize_config_data(const Config& cfg) {
    util::BinaryWriter w;
    w.write_string(cfg.game_dir.generic_string());
    w.write_string(cfg.map);
    w.write_pod(cfg.fps_cap);
    w.write_pod(cfg.exposure);
    w.write_bool(cfg.pause_on_battery);
    w.write_string(cfg.monitor);
    w.write_bool(cfg.enable_disk_cache);
    w.write_string(cfg.cache_dir.generic_string());
    w.write_bool(cfg.camera_override.has_value());
    if (cfg.camera_override.has_value()) {
        w.write_pod(cfg.camera_override->origin);
        w.write_pod(cfg.camera_override->angles);
        w.write_pod(cfg.camera_override->fov);
    }
    w.write_bool(cfg.enable_head_tracking);
    w.write_bool(cfg.enable_desktop_click);
    write_graphics_config(w, cfg.graphics);
    w.write_bool(cfg.enable_audio);
    w.write_pod(cfg.audio_volume);
    w.write_bool(cfg.auto_mute_other_audio);
    w.write_bool(cfg.mute_when_paused);
    w.write_bool(cfg.pause_when_occluded);
    write_graphics_enhancements(w, cfg.graphics);
    write_audio_upgrade_fields(w, cfg.audio_ambience_volume, cfg.audio_music_volume, cfg.audio_sfx_volume,
                               cfg.audio_dialogue_volume, cfg.audio_output_mode, cfg.audio_acoustics_quality);
    w.write_bool(cfg.graphics.rt_material_reflections);
    if (!cfg.game.empty()) w.write_string(cfg.game);
    return w.take_bytes();
}

Result<Config> deserialize_config_data(std::span<const std::byte> bytes) {
    util::BinaryReader r(bytes);
    Config cfg{};
    std::string game_dir_str;
    std::string cache_dir_str;
    bool has_cam = false;
    if (!r.read_string(game_dir_str, k_max_str_bytes) || !r.read_string(cfg.map, k_max_str_bytes) ||
        !r.read_pod(cfg.fps_cap) || !r.read_pod(cfg.exposure) || !r.read_bool(cfg.pause_on_battery) ||
        !r.read_string(cfg.monitor, k_max_str_bytes) || !r.read_bool(cfg.enable_disk_cache) ||
        !r.read_string(cache_dir_str, k_max_str_bytes) || !r.read_bool(has_cam)) {
        return make_error(ErrorCode::InvalidFormat, "Invalid ConfigData payload");
    }
    cfg.game_dir = std::filesystem::path(game_dir_str);
    cfg.cache_dir = std::filesystem::path(cache_dir_str);
    if (has_cam) {
        CameraOverride cam{};
        if (!r.read_pod(cam.origin) || !r.read_pod(cam.angles) || !r.read_pod(cam.fov)) {
            return make_error(ErrorCode::InvalidFormat, "Invalid camera override in ConfigData");
        }
        cfg.camera_override = cam;
    }
    if (!r.at_end()) {
        if (!r.read_bool(cfg.enable_head_tracking) || !r.read_bool(cfg.enable_desktop_click)) {
            return make_error(ErrorCode::InvalidFormat, "Trailing bytes in ConfigData");
        }
        if (!r.at_end()) {
            const bool has_gfx_ext = (r.remaining() >= 8u);
            if (!read_graphics_config(r, cfg.graphics, has_gfx_ext)) {
                return make_error(ErrorCode::InvalidFormat, "Invalid graphics config in ConfigData");
            }
            if (!r.at_end()) {
                if (!r.read_bool(cfg.enable_audio) || !r.read_pod(cfg.audio_volume) ||
                    !r.read_bool(cfg.auto_mute_other_audio) || !r.read_bool(cfg.mute_when_paused)) {
                    return make_error(ErrorCode::InvalidFormat, "Invalid audio config in ConfigData");
                }
                if (!std::isfinite(cfg.audio_volume) || cfg.audio_volume < 0.0f || cfg.audio_volume > 1.0f) {
                    return make_error(ErrorCode::InvalidFormat, "Invalid audio_volume in ConfigData");
                }
                if (!r.at_end()) {
                    if (!r.read_bool(cfg.pause_when_occluded)) {
                        return make_error(ErrorCode::InvalidFormat, "Invalid pause_when_occluded in ConfigData");
                    }
                    if (!r.at_end()) {
                        if (!read_graphics_enhancements(r, cfg.graphics)) {
                            return make_error(ErrorCode::InvalidFormat,
                                              "Invalid graphics enhancements in ConfigData");
                        }
                        if (!r.at_end()) {
                            if (!read_audio_upgrade_fields(r, cfg.audio_ambience_volume, cfg.audio_music_volume,
                                                           cfg.audio_sfx_volume, cfg.audio_dialogue_volume,
                                                           cfg.audio_output_mode, cfg.audio_acoustics_quality)) {
                                return make_error(ErrorCode::InvalidFormat,
                                                  "Invalid extended audio config in ConfigData");
                            }
                            if (!r.at_end()) {
                                if (!r.read_bool(cfg.graphics.rt_material_reflections)) {
                                    return make_error(ErrorCode::InvalidFormat,
                                                      "Invalid rt_material_reflections in ConfigData");
                                }
                                if (!r.at_end() && (!r.read_string(cfg.game, k_max_str_bytes) || !r.at_end())) {
                                    return make_error(ErrorCode::InvalidFormat, "Invalid game in ConfigData");
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    return cfg;
}

std::vector<std::byte> serialize_game_list(const std::vector<GameEntry>& games) {
    util::BinaryWriter w;
    const uint32_t count = static_cast<uint32_t>(games.size());
    w.write_pod(count);
    for (const auto& g : games) {
        w.write_string(g.id);
        w.write_string(g.display_name);
        w.write_string(g.game_dir);
        w.write_bool(g.is_custom);
    }
    return w.take_bytes();
}

Result<std::vector<GameEntry>> deserialize_game_list(std::span<const std::byte> bytes) {
    util::BinaryReader r(bytes);
    uint32_t count = 0;
    constexpr uint32_t k_max_game_entries = 256u;
    constexpr size_t k_min_game_entry_bytes = sizeof(uint32_t) * 3u + 1u;
    if (!r.read_pod(count) || count > k_max_game_entries || count > r.remaining() / k_min_game_entry_bytes) {
        return make_error(ErrorCode::InvalidFormat, "Invalid GameList count");
    }
    std::vector<GameEntry> out;
    out.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        GameEntry g{};
        if (!r.read_string(g.id, k_max_str_bytes) || !r.read_string(g.display_name, k_max_str_bytes) ||
            !r.read_string(g.game_dir, k_max_str_bytes) || !r.read_bool(g.is_custom)) {
            return make_error(ErrorCode::InvalidFormat, "Invalid GameList entry");
        }
        out.push_back(std::move(g));
    }
    if (!r.at_end()) {
        return make_error(ErrorCode::InvalidFormat, "Trailing bytes in GameList");
    }
    return out;
}

std::vector<std::byte> serialize_list_maps(const ListMapsPayload& p) {
    util::BinaryWriter w;
    w.write_string(p.game);
    w.write_string(p.game_dir);
    return w.take_bytes();
}

Result<ListMapsPayload> deserialize_list_maps(std::span<const std::byte> bytes) {
    ListMapsPayload p{};
    if (bytes.empty()) {
        return p;
    }
    util::BinaryReader r(bytes);
    if (!r.read_string(p.game, k_max_str_bytes) || !r.read_string(p.game_dir, k_max_str_bytes) || !r.at_end()) {
        return make_error(ErrorCode::InvalidFormat, "Invalid ListMaps payload");
    }
    return p;
}

std::vector<std::byte> serialize_map_list(const std::vector<std::string>& maps) {
    util::BinaryWriter w;
    const uint32_t count = static_cast<uint32_t>(maps.size());
    w.write_pod(count);
    for (const auto& m : maps) {
        w.write_string(m);
    }
    return w.take_bytes();
}

Result<std::vector<std::string>> deserialize_map_list(std::span<const std::byte> bytes) {
    util::BinaryReader r(bytes);
    uint32_t count = 0;
    if (!r.read_pod(count) || count > k_max_list_entries || count > r.remaining() / sizeof(uint32_t)) {
        return make_error(ErrorCode::InvalidFormat, "Invalid MapList count");
    }
    std::vector<std::string> out;
    out.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        std::string m;
        if (!r.read_string(m, k_max_str_bytes)) {
            return make_error(ErrorCode::InvalidFormat, "Invalid MapList entry");
        }
        out.push_back(std::move(m));
    }
    if (!r.at_end()) {
        return make_error(ErrorCode::InvalidFormat, "Trailing bytes in MapList");
    }
    return out;
}

std::vector<std::byte> serialize_monitor_list(const std::vector<MonitorEntry>& monitors) {
    util::BinaryWriter w;
    const uint32_t count = static_cast<uint32_t>(monitors.size());
    w.write_pod(count);
    for (const auto& m : monitors) {
        w.write_pod(m.index);
        w.write_string(m.device_name);
        w.write_string(m.friendly_name);
        w.write_pod(m.x);
        w.write_pod(m.y);
        w.write_pod(m.width);
        w.write_pod(m.height);
        w.write_bool(m.is_primary);
    }
    return w.take_bytes();
}

Result<std::vector<MonitorEntry>> deserialize_monitor_list(std::span<const std::byte> bytes) {
    util::BinaryReader r(bytes);
    uint32_t count = 0;
    constexpr size_t k_min_monitor_entry_bytes = sizeof(uint32_t) * 7u + 1u;
    if (!r.read_pod(count) || count > 256u || count > r.remaining() / k_min_monitor_entry_bytes) {
        return make_error(ErrorCode::InvalidFormat, "Invalid MonitorList count");
    }
    std::vector<MonitorEntry> out;
    out.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        MonitorEntry m{};
        if (!r.read_pod(m.index) || !r.read_string(m.device_name, k_max_str_bytes) ||
            !r.read_string(m.friendly_name, k_max_str_bytes) || !r.read_pod(m.x) || !r.read_pod(m.y) ||
            !r.read_pod(m.width) || !r.read_pod(m.height) || !r.read_bool(m.is_primary)) {
            return make_error(ErrorCode::InvalidFormat, "Invalid MonitorList entry");
        }
        out.push_back(std::move(m));
    }
    if (!r.at_end()) {
        return make_error(ErrorCode::InvalidFormat, "Trailing bytes in MonitorList");
    }
    return out;
}

std::vector<std::byte> serialize_ack(const AckPayload& p) {
    util::BinaryWriter w;
    w.write_string(p.message);
    return w.take_bytes();
}

Result<AckPayload> deserialize_ack(std::span<const std::byte> bytes) {
    util::BinaryReader r(bytes);
    AckPayload p{};
    if (!r.read_string(p.message, k_max_str_bytes) || !r.at_end()) {
        return make_error(ErrorCode::InvalidFormat, "Invalid Ack payload");
    }
    return p;
}

std::vector<std::byte> serialize_error(const ErrorPayload& p) {
    util::BinaryWriter w;
    w.write_pod(p.error_code);
    w.write_string(p.message);
    return w.take_bytes();
}

Result<ErrorPayload> deserialize_error(std::span<const std::byte> bytes) {
    util::BinaryReader r(bytes);
    ErrorPayload p{};
    if (!r.read_pod(p.error_code) || !r.read_string(p.message, k_max_str_bytes) || !r.at_end()) {
        return make_error(ErrorCode::InvalidFormat, "Invalid Error payload");
    }
    return p;
}

} // namespace slw::ipc
