#include "slw/audio/audio_engine.hpp"
#include "slw/core/config.hpp"
#include "slw/core/log.hpp"
#include "slw/core/map_override.hpp"
#include "slw/core/math.hpp"
#include "slw/core/string_util.hpp"
#include "slw/core/thread_pool.hpp"
#include "slw/formats/ani.hpp"
#include "slw/formats/bsp.hpp"
#include "slw/formats/mdl.hpp"
#include "slw/formats/vcd.hpp"
#include "slw/formats/vmt.hpp"
#include "slw/formats/vtf.hpp"
#include "slw/renderer/renderer.hpp"
#include "slw/rhi/vulkan/vk_device.hpp"
#include "slw/scene/scene_builder.hpp"
#include "slw/sim/sim_snapshot.hpp"
#include "slw/sim/sim_world.hpp"
#include "slw/vfs/steam.hpp"
#include "slw/vfs/vfs.hpp"
#include "slw_shader_dir.hpp"

#include <windows.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <optional>
#include <print>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace {

struct CliOptions {
    std::string game_id;
    std::filesystem::path game_dir;
    std::filesystem::path config_path;
    std::string map_name;
    std::string preview_model;
    std::string preview_seq;
    float anim_time = 0.0f;
    std::filesystem::path screenshot_path;
    uint32_t width = 1280;
    uint32_t height = 720;
    uint32_t max_frames = 0;
    bool gpu_counters = false;
    uint32_t bench_frames = 0;
    uint32_t stress_lights = 0;
    uint32_t stress_entities = 0;
    std::optional<float> exposure;
    bool has_map_arg = false;
    bool show_help = false;
    bool no_cull = false;
    bool no_pvs = false;
    bool no_sky3d = false;
    bool no_lm = false;
    bool debug_clusters = false;
    bool use_thread_pool = true;
    bool test_graphics_switch = false;
    bool enable_audio = false;
    std::optional<slw::AcousticsQuality> acoustics_quality;
    std::optional<slw::AudioOutputMode> audio_output_mode;
    std::filesystem::path override_file;
    slw::GraphicsConfig graphics{};
    float sim_time = 0.0f;
    std::optional<glm::vec2> cursor_norm;
    std::optional<glm::vec2> click_norm;
};

void print_usage() {
    std::print("Usage: slw-viewer [options]\n"
               "  --game <id>           Source game ID to auto-detect (e.g. hl2, bms)\n"
               "  --game-dir <path>     Path to Source game/mod directory (auto-detected if omitted)\n"
               "  --hl2-dir <path>      Alias for --game-dir\n"
               "  --map <name>          Map name (default: background05)\n"
               "  --preview-model <mdl> Preview a single animated MDL (M9 GPU skinning test)\n"
               "  --seq <name>          Sequence name for --preview-model\n"
               "  --anim-time <sec>     Animation timestamp in seconds for --screenshot\n"
               "  --sim-time <sec>      Step SimWorld for N seconds before --screenshot/--bench (M10 AI)\n"
               "  --cursor-norm <u,v>   Normalized cursor position [0..1],[0..1] for M11 head tracking\n"
               "  --click-norm <u,v>    Trigger M11 SoundStimulus click at normalized [0..1],[0..1]\n"
               "  --config <path>       TOML config file (camera_override, exposure, game_dir, map)\n"
               "  --exposure <val>      Tonemap exposure multiplier (finite >= 0, default: 1.0)\n"
               "  --width <px>          Viewport width in [1, 16384] (default: 1280)\n"
               "  --height <px>         Viewport height in [1, 16384] (default: 720)\n"
               "  --screenshot <path>   Render offscreen frame to 24-bit BMP and exit\n"
               "  --gpu-counters        Report last benchmark frame pipeline statistics per pass\n"
               "  --bench <n>           Benchmark N offscreen frames with GPU timestamps and exit\n"
               "  --frames <n>          Exit after N frames or capture frame N with --screenshot\n"
               "  --no-cull             Disable backface culling (debug)\n"
               "  --no-pvs              Bypass PVS visibility check (debug)\n"
               "  --no-sky3d            Disable 3D skybox pass (debug)\n"
               "  --no-lm               Disable lightmap sampling (debug)\n"
               "  --debug-clusters      Overlay clustered light count heatmap\n"
               "  --graphics-preset <p> Source graphics preset: low | medium | high\n"
               "  --resolution <r>      Internal target: native | 1440p | 1080p | 900p | 720p\n"
               "  --aa <mode>           Anti-aliasing: none | 2x | 4x\n"
               "  --water <mode>        Water detail: simple | world | all\n"
               "  --water-refl <q>      Water reflection quality: medium (half-res) | high (full-res)\n"
               "  --lighting <lvl>      Lighting detail: low | medium | high\n"
               "  --model <lvl>         Model detail: low | medium | high\n"
               "  --particles <lvl>     Particle/effect detail: low | medium | high\n"
               "  --filter <mode>       Texture filter: bilinear | trilinear | aniso4x | aniso8x | aniso16x\n"
               "  --shadows <mode>      Dynamic shadows: off | contact | dynamic | high\n"
               "  --volumetrics <mode>  Volumetric light: off | screen_space | froxel\n"
               "  --bloom               Enable lightweight HDR bloom\n"
               "  --override-file <p>   Load per-map visual override TOML file\n"
               "  --test-graphics-switch Exercise live in-place 4x->1x->2x->1440p switching offscreen\n"
               "  --stress-lights <n>   Spawn N animated dynamic point/spot lights (0..1024)\n"
               "  --stress-entities <m> Spawn M animated stress ECS entities (0..4096)\n"
               "  --enable-audio        Enable live HL2 map audio during interactive playback\n"
               "  --acoustics <tier>    Steam Audio acoustics quality: off | low | high\n"
               "  --audio-output <mode> Spatial output mode: headphones | speakers\n"
               "  -h, --help            Show this help message and exit\n");
}

bool parse_args(int argc, char** argv, CliOptions& opt) {
    auto require_value = [&](int& i, std::string_view flag) -> const char* {
        if (i + 1 >= argc) {
            std::println(stderr, "Missing value for {}", flag);
            print_usage();
            return nullptr;
        }
        return argv[++i];
    };

    for (int i = 1; i < argc; ++i) {
        std::string_view arg(argv[i]);
        if (arg == "--game") {
            const char* val = require_value(i, arg);
            if (!val) return false;
            opt.game_id = val;
        } else if (arg == "--hl2-dir" || arg == "--game-dir") {
            const char* val = require_value(i, arg);
            if (!val) return false;
            opt.game_dir = val;
        } else if (arg == "--map") {
            const char* val = require_value(i, arg);
            if (!val) return false;
            opt.map_name = val;
            opt.has_map_arg = true;
        } else if (arg == "--preview-model") {
            const char* val = require_value(i, arg);
            if (!val) return false;
            opt.preview_model = val;
        } else if (arg == "--seq") {
            const char* val = require_value(i, arg);
            if (!val) return false;
            opt.preview_seq = val;
        } else if (arg == "--anim-time") {
            const char* val = require_value(i, arg);
            if (!val) return false;
            const auto parsed = slw::util::parse_float(val);
            if (!parsed || *parsed < 0.0f) {
                std::println(stderr, "Invalid --anim-time value: '{}'", val);
                return false;
            }
            opt.anim_time = *parsed;
        } else if (arg == "--sim-time") {
            const char* val = require_value(i, arg);
            if (!val) return false;
            const auto parsed = slw::util::parse_float(val);
            if (!parsed || *parsed < 0.0f) {
                std::println(stderr, "Invalid --sim-time value: '{}'", val);
                return false;
            }
            opt.sim_time = *parsed;
        } else if (arg == "--cursor-norm" || arg == "--click-norm") {
            const char* val = require_value(i, arg);
            if (!val) return false;
            const std::string_view sv(val);
            const size_t comma = sv.find(',');
            if (comma == std::string_view::npos) {
                std::println(stderr, "Invalid {} value: '{}' (expected u,v)", arg, val);
                return false;
            }
            const auto u = slw::util::parse_float(sv.substr(0, comma));
            const auto v = slw::util::parse_float(sv.substr(comma + 1u));
            if (!u || !v) {
                std::println(stderr, "Invalid {} value: '{}'", arg, val);
                return false;
            }
            const glm::vec2 pt(std::clamp(*u, 0.0f, 1.0f), std::clamp(*v, 0.0f, 1.0f));
            if (arg == "--cursor-norm")
                opt.cursor_norm = pt;
            else
                opt.click_norm = pt;
        } else if (arg == "--config") {
            const char* val = require_value(i, arg);
            if (!val) return false;
            opt.config_path = val;
        } else if (arg == "--exposure") {
            const char* val = require_value(i, arg);
            if (!val) return false;
            const auto e = slw::util::parse_float(val);
            if (!e || *e < 0.0f) {
                std::println(stderr, "Invalid --exposure value: '{}' (expected finite >= 0)", val);
                return false;
            }
            opt.exposure = *e;
        } else if (arg == "--width") {
            const char* val = require_value(i, arg);
            if (!val) return false;
            const auto w = slw::util::parse_uint32(val);
            if (!w || *w < 1 || *w > 16384) {
                std::println(stderr, "Invalid --width value: '{}' (expected 1..16384)", val);
                return false;
            }
            opt.width = *w;
        } else if (arg == "--height") {
            const char* val = require_value(i, arg);
            if (!val) return false;
            const auto h = slw::util::parse_uint32(val);
            if (!h || *h < 1 || *h > 16384) {
                std::println(stderr, "Invalid --height value: '{}' (expected 1..16384)", val);
                return false;
            }
            opt.height = *h;
        } else if (arg == "--screenshot") {
            const char* val = require_value(i, arg);
            if (!val) return false;
            opt.screenshot_path = val;
        } else if (arg == "--gpu-counters") {
            opt.gpu_counters = true;
        } else if (arg == "--bench") {
            const char* val = require_value(i, arg);
            if (!val) return false;
            const auto b = slw::util::parse_uint32(val);
            if (!b || *b < 1) {
                std::println(stderr, "Invalid --bench value: '{}' (expected >= 1)", val);
                return false;
            }
            opt.bench_frames = *b;
        } else if (arg == "--frames") {
            const char* val = require_value(i, arg);
            if (!val) return false;
            const auto f = slw::util::parse_uint32(val);
            if (!f) {
                std::println(stderr, "Invalid --frames value: '{}'", val);
                return false;
            }
            opt.max_frames = *f;
        } else if (arg == "--no-cull") {
            opt.no_cull = true;
        } else if (arg == "--no-pvs") {
            opt.no_pvs = true;
        } else if (arg == "--no-sky3d") {
            opt.no_sky3d = true;
        } else if (arg == "--no-lm") {
            opt.no_lm = true;
        } else if (arg == "--debug-clusters") {
            opt.debug_clusters = true;
        } else if (arg == "--test-graphics-switch") {
            opt.test_graphics_switch = true;
        } else if (arg == "--enable-audio") {
            opt.enable_audio = true;
        } else if (arg == "--acoustics") {
            const char* val = require_value(i, arg);
            if (!val) return false;
            if (slw::util::equals_ignore_case(val, "off"))
                opt.acoustics_quality = slw::AcousticsQuality::Off;
            else if (slw::util::equals_ignore_case(val, "low"))
                opt.acoustics_quality = slw::AcousticsQuality::Low;
            else if (slw::util::equals_ignore_case(val, "high"))
                opt.acoustics_quality = slw::AcousticsQuality::High;
            else {
                std::println(stderr, "Invalid --acoustics value: '{}'", val);
                return false;
            }
        } else if (arg == "--audio-output") {
            const char* val = require_value(i, arg);
            if (!val) return false;
            if (slw::util::equals_ignore_case(val, "headphones"))
                opt.audio_output_mode = slw::AudioOutputMode::Headphones;
            else if (slw::util::equals_ignore_case(val, "speakers"))
                opt.audio_output_mode = slw::AudioOutputMode::Speakers;
            else {
                std::println(stderr, "Invalid --audio-output value: '{}'", val);
                return false;
            }
        } else if (arg == "--graphics-preset") {
            const char* val = require_value(i, arg);
            if (!val) return false;
            if (slw::util::equals_ignore_case(val, "low"))
                opt.graphics = slw::graphics_preset_config(slw::QualityPreset::Low);
            else if (slw::util::equals_ignore_case(val, "medium"))
                opt.graphics = slw::graphics_preset_config(slw::QualityPreset::Medium);
            else if (slw::util::equals_ignore_case(val, "high"))
                opt.graphics = slw::graphics_preset_config(slw::QualityPreset::High);
            else {
                std::println(stderr, "Invalid --graphics-preset value: '{}'", val);
                return false;
            }
        } else if (arg == "--resolution") {
            const char* val = require_value(i, arg);
            if (!val) return false;
            if (slw::util::equals_ignore_case(val, "native"))
                opt.graphics.resolution = slw::ResolutionTarget::Native;
            else if (slw::util::equals_ignore_case(val, "1440p"))
                opt.graphics.resolution = slw::ResolutionTarget::P1440;
            else if (slw::util::equals_ignore_case(val, "1080p"))
                opt.graphics.resolution = slw::ResolutionTarget::P1080;
            else if (slw::util::equals_ignore_case(val, "900p"))
                opt.graphics.resolution = slw::ResolutionTarget::P900;
            else if (slw::util::equals_ignore_case(val, "720p"))
                opt.graphics.resolution = slw::ResolutionTarget::P720;
            else {
                std::println(stderr, "Invalid --resolution value: '{}'", val);
                return false;
            }
        } else if (arg == "--aa") {
            const char* val = require_value(i, arg);
            if (!val) return false;
            if (slw::util::equals_ignore_case(val, "none") || slw::util::equals_ignore_case(val, "1x"))
                opt.graphics.anti_aliasing = slw::AntiAliasingMode::None;
            else if (slw::util::equals_ignore_case(val, "2x") || slw::util::equals_ignore_case(val, "msaa2x"))
                opt.graphics.anti_aliasing = slw::AntiAliasingMode::Msaa2x;
            else if (slw::util::equals_ignore_case(val, "4x") || slw::util::equals_ignore_case(val, "msaa4x"))
                opt.graphics.anti_aliasing = slw::AntiAliasingMode::Msaa4x;
            else if (slw::util::equals_ignore_case(val, "edge_aa") || slw::util::equals_ignore_case(val, "edge") ||
                     slw::util::equals_ignore_case(val, "fxaa"))
                opt.graphics.anti_aliasing = slw::AntiAliasingMode::EdgeAa;
            else {
                std::println(stderr, "Invalid --aa value: '{}'", val);
                return false;
            }
        } else if (arg == "--water") {
            const char* val = require_value(i, arg);
            if (!val) return false;
            if (slw::util::equals_ignore_case(val, "simple"))
                opt.graphics.water_detail = slw::WaterDetail::Simple;
            else if (slw::util::equals_ignore_case(val, "world") ||
                     slw::util::equals_ignore_case(val, "reflect_world"))
                opt.graphics.water_detail = slw::WaterDetail::ReflectWorld;
            else if (slw::util::equals_ignore_case(val, "all") || slw::util::equals_ignore_case(val, "reflect_all"))
                opt.graphics.water_detail = slw::WaterDetail::ReflectAll;
            else if (slw::util::equals_ignore_case(val, "ray_traced") || slw::util::equals_ignore_case(val, "rt"))
                opt.graphics.water_detail = slw::WaterDetail::RayTraced;
            else {
                std::println(stderr, "Invalid --water value: '{}'", val);
                return false;
            }
        } else if (arg == "--rt-materials") {
            opt.graphics.rt_material_reflections = true;
        } else if (arg == "--water-refl") {
            const char* val = require_value(i, arg);
            if (!val) return false;
            if (slw::util::equals_ignore_case(val, "medium") || slw::util::equals_ignore_case(val, "half"))
                opt.graphics.water_reflection_quality = slw::WaterReflectionQuality::Medium;
            else if (slw::util::equals_ignore_case(val, "high") || slw::util::equals_ignore_case(val, "full"))
                opt.graphics.water_reflection_quality = slw::WaterReflectionQuality::High;
            else {
                std::println(stderr, "Invalid --water-refl value: '{}'", val);
                return false;
            }
        } else if (arg == "--lighting" || arg == "--model" || arg == "--particles") {
            const char* val = require_value(i, arg);
            if (!val) return false;
            slw::QualityLevel lvl = slw::QualityLevel::High;
            if (slw::util::equals_ignore_case(val, "low"))
                lvl = slw::QualityLevel::Low;
            else if (slw::util::equals_ignore_case(val, "medium"))
                lvl = slw::QualityLevel::Medium;
            else if (slw::util::equals_ignore_case(val, "high"))
                lvl = slw::QualityLevel::High;
            else {
                std::println(stderr, "Invalid {} value: '{}'", arg, val);
                return false;
            }
            if (arg == "--lighting")
                opt.graphics.lighting_detail = lvl;
            else if (arg == "--model")
                opt.graphics.model_detail = lvl;
            else
                opt.graphics.particle_detail = lvl;
        } else if (arg == "--filter") {
            const char* val = require_value(i, arg);
            if (!val) return false;
            if (slw::util::equals_ignore_case(val, "bilinear"))
                opt.graphics.texture_filtering = slw::TextureFilterMode::Bilinear;
            else if (slw::util::equals_ignore_case(val, "trilinear"))
                opt.graphics.texture_filtering = slw::TextureFilterMode::Trilinear;
            else if (slw::util::equals_ignore_case(val, "aniso4x"))
                opt.graphics.texture_filtering = slw::TextureFilterMode::Aniso4x;
            else if (slw::util::equals_ignore_case(val, "aniso8x"))
                opt.graphics.texture_filtering = slw::TextureFilterMode::Aniso8x;
            else if (slw::util::equals_ignore_case(val, "aniso16x"))
                opt.graphics.texture_filtering = slw::TextureFilterMode::Aniso16x;
            else {
                std::println(stderr, "Invalid --filter value: '{}'", val);
                return false;
            }
        } else if (arg == "--stress-lights") {
            const char* val = require_value(i, arg);
            if (!val) return false;
            const auto n = slw::util::parse_uint32(val);
            if (!n || *n > 1024u) {
                std::println(stderr, "Invalid --stress-lights value: '{}' (expected 0..1024)", val);
                return false;
            }
            opt.stress_lights = *n;
        } else if (arg == "--shadows") {
            const char* val = require_value(i, arg);
            if (!val) return false;
            if (slw::util::equals_ignore_case(val, "off"))
                opt.graphics.shadow_quality = slw::ShadowQuality::Off;
            else if (slw::util::equals_ignore_case(val, "contact"))
                opt.graphics.shadow_quality = slw::ShadowQuality::Contact;
            else if (slw::util::equals_ignore_case(val, "dynamic"))
                opt.graphics.shadow_quality = slw::ShadowQuality::Dynamic;
            else if (slw::util::equals_ignore_case(val, "high"))
                opt.graphics.shadow_quality = slw::ShadowQuality::High;
            else if (slw::util::equals_ignore_case(val, "rt_contact") || slw::util::equals_ignore_case(val, "rt"))
                opt.graphics.shadow_quality = slw::ShadowQuality::RtContact;
            else {
                std::println(stderr, "Invalid --shadows value: '{}'", val);
                return false;
            }
        } else if (arg == "--volumetrics") {
            const char* val = require_value(i, arg);
            if (!val) return false;
            if (slw::util::equals_ignore_case(val, "off"))
                opt.graphics.volumetric_quality = slw::VolumetricQuality::Off;
            else if (slw::util::equals_ignore_case(val, "screen_space"))
                opt.graphics.volumetric_quality = slw::VolumetricQuality::ScreenSpace;
            else if (slw::util::equals_ignore_case(val, "froxel"))
                opt.graphics.volumetric_quality = slw::VolumetricQuality::Froxel;
            else {
                std::println(stderr, "Invalid --volumetrics value: '{}'", val);
                return false;
            }
        } else if (arg == "--bloom") {
            opt.graphics.enable_bloom = true;
        } else if (arg == "--override-file") {
            const char* val = require_value(i, arg);
            if (!val) return false;
            opt.override_file = val;
        } else if (arg == "--stress-entities") {
            const char* val = require_value(i, arg);
            if (!val) return false;
            const auto m = slw::util::parse_uint32(val);
            if (!m || *m > 4096u) {
                std::println(stderr, "Invalid --stress-entities value: '{}' (expected 0..4096)", val);
                return false;
            }
            opt.stress_entities = *m;
        } else if (arg == "--no-thread-pool") {
            opt.use_thread_pool = false;
        } else if (arg == "-h" || arg == "--help") {
            opt.show_help = true;
            print_usage();
            return true;
        } else {
            std::println(stderr, "Unknown argument: {}", arg);
            print_usage();
            return false;
        }
    }
    return true;
}

bool write_bmp24(const std::filesystem::path& path, uint32_t width, uint32_t height, const std::vector<uint8_t>& bgra) {
    if (bgra.size() < static_cast<size_t>(width) * height * 4u) return false;
    if (path.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(path.parent_path(), ec);
    }

    const uint32_t row_stride = ((width * 3u) + 3u) & ~3u;
    const uint32_t image_bytes = row_stride * height;
    const uint32_t file_size = 54u + image_bytes;

    uint8_t hdr[54]{};
    hdr[0] = 'B';
    hdr[1] = 'M';
    hdr[2] = static_cast<uint8_t>(file_size & 0xFFu);
    hdr[3] = static_cast<uint8_t>((file_size >> 8u) & 0xFFu);
    hdr[4] = static_cast<uint8_t>((file_size >> 16u) & 0xFFu);
    hdr[5] = static_cast<uint8_t>((file_size >> 24u) & 0xFFu);
    hdr[10] = 54;
    hdr[14] = 40;
    hdr[18] = static_cast<uint8_t>(width & 0xFFu);
    hdr[19] = static_cast<uint8_t>((width >> 8u) & 0xFFu);
    hdr[20] = static_cast<uint8_t>((width >> 16u) & 0xFFu);
    hdr[21] = static_cast<uint8_t>((width >> 24u) & 0xFFu);
    // Negative height = top-down BMP rows matching row 0 = top of screen
    const int32_t neg_h = -static_cast<int32_t>(height);
    hdr[22] = static_cast<uint8_t>(neg_h & 0xFF);
    hdr[23] = static_cast<uint8_t>((neg_h >> 8) & 0xFF);
    hdr[24] = static_cast<uint8_t>((neg_h >> 16) & 0xFF);
    hdr[25] = static_cast<uint8_t>((neg_h >> 24) & 0xFF);
    hdr[26] = 1;
    hdr[28] = 24;
    hdr[34] = static_cast<uint8_t>(image_bytes & 0xFFu);
    hdr[35] = static_cast<uint8_t>((image_bytes >> 8u) & 0xFFu);
    hdr[36] = static_cast<uint8_t>((image_bytes >> 16u) & 0xFFu);
    hdr[37] = static_cast<uint8_t>((image_bytes >> 24u) & 0xFFu);

    std::ofstream ofs(path, std::ios::out | std::ios::binary);
    if (!ofs.is_open()) return false;
    ofs.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));

    std::vector<uint8_t> row(row_stride, 0u);
    for (uint32_t y = 0; y < height; ++y) {
        const size_t src_row = static_cast<size_t>(y) * width * 4u;
        for (uint32_t x = 0; x < width; ++x) {
            row[x * 3u + 0u] = bgra[src_row + x * 4u + 0u]; // B
            row[x * 3u + 1u] = bgra[src_row + x * 4u + 1u]; // G
            row[x * 3u + 2u] = bgra[src_row + x * 4u + 2u]; // R
        }
        ofs.write(reinterpret_cast<const char*>(row.data()), static_cast<std::streamsize>(row_stride));
        if (!ofs) break;
    }

    const bool write_ok = ofs.good();
    ofs.close();
    if (!write_ok || ofs.fail()) {
        std::error_code ec;
        std::filesystem::remove(path, ec);
        return false;
    }
    return true;
}

struct ViewerState {
    bool running = true;
    bool resized = false;
    bool right_mouse_down = false;
    bool has_pending_click = false;
    glm::vec2 pending_click_norm{ 0.5f, 0.5f };
    POINT last_mouse{};
    uint32_t width = 1280;
    uint32_t height = 720;
    slw::renderer::CameraParams* camera = nullptr;
};

LRESULT CALLBACK viewer_wnd_proc(HWND hwnd, UINT msg, WPARAM w_param, LPARAM l_param) {
    auto* st = reinterpret_cast<ViewerState*>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));
    if (msg == WM_NCCREATE) {
        auto* cs = reinterpret_cast<CREATESTRUCTW*>(l_param);
        st = static_cast<ViewerState*>(cs->lpCreateParams);
        SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(st));
        return DefWindowProcW(hwnd, msg, w_param, l_param);
    }

    if (st) {
        switch (msg) {
        case WM_CLOSE:
            st->running = false;
            DestroyWindow(hwnd);
            return 0;
        case WM_DESTROY:
            st->running = false;
            PostQuitMessage(0);
            return 0;
        case WM_SIZE:
            st->width = LOWORD(l_param);
            st->height = HIWORD(l_param);
            st->resized = true;
            return 0;
        case WM_KEYDOWN:
            if (w_param == VK_ESCAPE) {
                st->running = false;
                PostQuitMessage(0);
            }
            return 0;
        case WM_LBUTTONDOWN:
            if (st->width > 0 && st->height > 0) {
                const int x = static_cast<int16_t>(LOWORD(l_param));
                const int y = static_cast<int16_t>(HIWORD(l_param));
                st->pending_click_norm.x =
                    std::clamp(static_cast<float>(x) / static_cast<float>(st->width), 0.0f, 1.0f);
                st->pending_click_norm.y =
                    std::clamp(static_cast<float>(y) / static_cast<float>(st->height), 0.0f, 1.0f);
                st->has_pending_click = true;
            }
            return 0;
        case WM_RBUTTONDOWN:
            st->right_mouse_down = true;
            GetCursorPos(&st->last_mouse);
            SetCapture(hwnd);
            return 0;
        case WM_RBUTTONUP:
            st->right_mouse_down = false;
            ReleaseCapture();
            return 0;
        case WM_KILLFOCUS:
        case WM_CAPTURECHANGED:
            st->right_mouse_down = false;
            return 0;
        case WM_MOUSEMOVE:
            if (st->right_mouse_down && st->camera) {
                POINT cur{};
                GetCursorPos(&cur);
                const float dx = static_cast<float>(cur.x - st->last_mouse.x);
                const float dy = static_cast<float>(cur.y - st->last_mouse.y);
                st->last_mouse = cur;
                st->camera->angles.y -= dx * 0.2f; // yaw left (+)
                st->camera->angles.x = std::clamp(st->camera->angles.x + dy * 0.2f, -89.0f, 89.0f);
            }
            return 0;
        }
    }
    return DefWindowProcW(hwnd, msg, w_param, l_param);
}

} // namespace

int main(int argc, char** argv) {
    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    slw::log::set_level(slw::log::Level::Info);

    CliOptions opt{};
    if (!parse_args(argc, argv, opt)) {
        return 1;
    }
    if (opt.show_help) {
        return 0;
    }

    slw::Config cfg{};
    if (!opt.config_path.empty()) {
        auto cfg_res = slw::load_config_file(opt.config_path);
        if (!cfg_res) {
            slw::log::error("Failed to load config '{}': {}", opt.config_path.string(), cfg_res.error().message);
            return 1;
        }
        cfg = std::move(*cfg_res);
    }

    const std::string map_name = opt.has_map_arg ? opt.map_name : cfg.map;
    const float exposure = opt.exposure.value_or(cfg.exposure);

    std::filesystem::path game_dir = !opt.game_dir.empty() ? opt.game_dir : cfg.game_dir;
    std::string effective_game =
        !opt.game_id.empty() ? slw::util::to_lower_ascii(opt.game_id) : slw::util::to_lower_ascii(cfg.game);
    if (game_dir.empty()) {
        if (!effective_game.empty()) {
            auto found = slw::vfs::find_game_dir(effective_game);
            if (!found) {
                slw::log::error("Unable to locate game '{}': {} (pass --game-dir)", effective_game,
                                found.error().message);
                return 1;
            }
            game_dir = *found;
        } else {
            const auto games = slw::vfs::discover_installed_games();
            for (const auto& g : games) {
                if (slw::util::equals_ignore_case(g.id, "hl2")) {
                    game_dir = g.game_dir;
                    effective_game = g.id;
                    break;
                }
            }
            if (game_dir.empty() && !games.empty()) {
                game_dir = games.front().game_dir;
                effective_game = games.front().id;
            }
            if (game_dir.empty()) {
                auto found = slw::vfs::find_hl2_game_dir();
                if (!found) {
                    slw::log::error("Unable to auto-detect game: {} (pass --game or --game-dir)",
                                    found.error().message);
                    return 1;
                }
                game_dir = *found;
                effective_game = "hl2";
            }
        }
    } else if (effective_game.empty()) {
        effective_game = "custom";
        std::error_code ec;
        const std::filesystem::path norm_target = std::filesystem::weakly_canonical(game_dir, ec);
        const std::string target_key =
            slw::util::to_lower_ascii((ec || norm_target.empty() ? game_dir.lexically_normal() : norm_target).generic_string());
        for (const auto& g : slw::vfs::discover_installed_games()) {
            std::error_code gec;
            const std::filesystem::path norm_g = std::filesystem::weakly_canonical(g.game_dir, gec);
            const std::string g_key =
                slw::util::to_lower_ascii((gec || norm_g.empty() ? g.game_dir.lexically_normal() : norm_g).generic_string());
            if (g_key == target_key) {
                effective_game = g.id;
                break;
            }
        }
    }

    const auto resolved_map = opt.preview_model.empty()
                                  ? slw::vfs::resolve_map_game_dir(game_dir, map_name)
                                  : slw::vfs::ResolvedMapMount{ game_dir, map_name };
    const std::filesystem::path mount_dir = resolved_map.game_dir;
    const std::string& resolved_map_name = resolved_map.map_name;

    slw::log::info("slw-viewer (M3) | game='{}' | map='{}' | {}x{} | exposure={:.2f} | dir='{}'", effective_game,
                   map_name, opt.width, opt.height, exposure, mount_dir.string());

    // Load WorldScene from VFS before opening Vulkan window
    slw::vfs::FileSystem vfs;
    if (auto r = vfs.mount_game_directory(mount_dir); !r) {
        slw::log::error("MountGameDirectory failed: {}", r.error().message);
        return 1;
    }

    const auto load_start = std::chrono::steady_clock::now();
    std::unique_ptr<slw::ThreadPool> thread_pool;
    if (opt.use_thread_pool) {
        thread_pool = std::make_unique<slw::ThreadPool>();
        slw::log::info("ThreadPool enabled ({} workers)", thread_pool->worker_count());
    }
    // Optional local SimWorld for --stress-lights / --stress-entities / --sim-time / M11 interaction / --enable-audio
    const bool enable_viewer_audio =
        opt.enable_audio && opt.screenshot_path.empty() && opt.bench_frames == 0u && !opt.test_graphics_switch;
    const bool use_local_sim = (opt.stress_lights > 0u || opt.stress_entities > 0u || opt.sim_time > 0.0f ||
                                opt.cursor_norm.has_value() || opt.click_norm.has_value() || enable_viewer_audio);
    slw::sim::NavCollisionBvh nav_bvh;
    slw::Result<slw::scene::WorldScene> scene_res = slw::scene::WorldScene{};
    if (!opt.preview_model.empty()) {
        auto mdl_res = slw::formats::load_static_model_from_vfs(vfs, opt.preview_model);
        auto skel_res = slw::formats::load_model_skeleton_from_vfs(vfs, opt.preview_model, true);
        if (!mdl_res || !skel_res) {
            slw::log::error("Failed to load preview model '{}': {}", opt.preview_model,
                            !mdl_res ? mdl_res.error().message : skel_res.error().message);
            return 1;
        }
        slw::scene::WorldScene sc{};
        sc.map_name = opt.preview_model;
        const uint32_t skel_idx = 0u;
        const uint32_t num_bones = static_cast<uint32_t>(skel_res->bones.size());
        int32_t init_seq = 0;
        if (!opt.preview_seq.empty()) {
            const int32_t f = skel_res->find_sequence(opt.preview_seq);
            if (f >= 0)
                init_seq = f;
            else
                slw::log::warn("Sequence '{}' not found in '{}'; using seq 0", opt.preview_seq, opt.preview_model);
        }
        sc.skeletons.push_back(std::move(*skel_res));
        sc.sun_light = slw::scene::SunLightInfo{ glm::normalize(glm::vec3(0.6f, -0.4f, 0.7f)),
                                                 glm::vec3(1.0f, 0.98f, 0.95f), 0.9f };

        std::unordered_map<std::string, uint32_t> tex_cache;
        auto load_tex = [&](const std::string& raw_path, bool want_srgb = true, bool is_cubemap = false) -> uint32_t {
            const std::string norm = slw::formats::normalize_texture_vtf_path(raw_path);
            if (norm.empty()) return slw::scene::k_invalid_index;
            const std::string key = (is_cubemap ? "C:" : (want_srgb ? "S:" : "L:")) + norm;
            if (auto it = tex_cache.find(key); it != tex_cache.end()) return it->second;
            auto vtf_file = vfs.read_file(norm);
            if (!vtf_file) return slw::scene::k_invalid_index;
            auto vtf_res = slw::formats::parse_vtf(vtf_file->data);
            if (!vtf_res) return slw::scene::k_invalid_index;
            if (is_cubemap && (!vtf_res->header.is_cubemap() || vtf_res->slices.empty() ||
                               vtf_res->header.width != vtf_res->header.height)) {
                return slw::scene::k_invalid_index;
            }
            slw::scene::SceneTexture st{};
            st.vtf_path = norm;
            st.is_cubemap = is_cubemap;
            st.is_srgb = want_srgb && !vtf_res->is_hdr_linear &&
                         vtf_res->gpu_format != slw::formats::GpuTextureFormat::Rg8Snorm &&
                         vtf_res->gpu_format != slw::formats::GpuTextureFormat::Bc5;
            st.decoded = true;
            st.texture = std::move(*vtf_res);
            const uint32_t idx = static_cast<uint32_t>(sc.textures.size());
            sc.textures.push_back(std::move(st));
            tex_cache.emplace(key, idx);
            return idx;
        };

        glm::vec3 mins(std::numeric_limits<float>::max());
        glm::vec3 maxs(std::numeric_limits<float>::lowest());
        const std::array<glm::vec3, 6> studio_cube = { glm::vec3(0.55f), glm::vec3(0.35f), glm::vec3(0.45f),
                                                       glm::vec3(0.45f), glm::vec3(0.65f), glm::vec3(0.25f) };

        for (const auto& mesh : mdl_res->meshes) {
            if (mesh.sub_model_index != 0u || mesh.vertices.empty() || mesh.indices.empty()) continue;
            const int32_t tex_idx = mdl_res->resolve_texture_index(0, mesh.skin_ref_index);
            const std::string vmt_path = slw::formats::resolve_model_material_vmt_path(vfs, *mdl_res, tex_idx);
            slw::scene::SceneMaterial sm{};
            sm.vmt_path = vmt_path;
            sm.shader = slw::formats::ShaderKind::VertexLitGeneric;
            if (!vmt_path.empty()) {
                if (auto vmt_res = slw::formats::load_and_resolve_vmt(vfs, vmt_path)) {
                    const bool want_srgb = !vmt_res->no_srgb;
                    sm.shader = vmt_res->shader;
                    sm.base_texture_idx = load_tex(vmt_res->base_texture, want_srgb);
                    sm.bump_texture_idx = load_tex(vmt_res->bump_map, false);
                    sm.iris_texture_idx = load_tex(vmt_res->iris_texture, want_srgb);
                    sm.cornea_texture_idx = load_tex(vmt_res->cornea_texture, false);
                    sm.ambient_occl_texture_idx = load_tex(vmt_res->ambient_occl_texture, false);
                    if (!vmt_res->env_map.empty() && !slw::util::equals_ignore_case(vmt_res->env_map, "env_cubemap")) {
                        sm.env_map_cubemap_idx = load_tex(vmt_res->env_map, false, true);
                    }
                    sm.alpha_test = vmt_res->alpha_test;
                    sm.alpha_test_reference = vmt_res->alpha_test_reference;
                    sm.translucent = vmt_res->translucent;
                    sm.no_cull = vmt_res->no_cull;
                    sm.self_illum = vmt_res->self_illum;
                    sm.half_lambert = vmt_res->half_lambert;
                    sm.phong = vmt_res->phong;
                    sm.phong_exponent = vmt_res->phong_exponent;
                    sm.phong_boost = vmt_res->phong_boost;
                    sm.ambient_occl_color = vmt_res->ambient_occl_color;
                    sm.eyeball_radius = vmt_res->eyeball_radius;
                    sm.dilation = vmt_res->dilation;
                    sm.parallax_strength = vmt_res->parallax_strength;
                    sm.cornea_bump_strength = vmt_res->cornea_bump_strength;
                    sm.raytrace_sphere = vmt_res->raytrace_sphere;
                    sm.sphere_texkill = vmt_res->sphere_texkill;
                    sm.color = vmt_res->color;
                    sm.alpha = vmt_res->alpha;
                    if (sm.translucent)
                        sm.pass_kind = slw::scene::RenderPassKind::Translucent;
                    else if (sm.alpha_test)
                        sm.pass_kind = slw::scene::RenderPassKind::AlphaTest;
                }
            }
            const uint32_t mat_idx = static_cast<uint32_t>(sc.materials.size());
            sc.materials.push_back(std::move(sm));

            const uint32_t v_base = static_cast<uint32_t>(sc.skinned_vertices.size());
            const uint32_t i_base = static_cast<uint32_t>(sc.skinned_indices.size());
            glm::vec3 b_min(std::numeric_limits<float>::max());
            glm::vec3 b_max(std::numeric_limits<float>::lowest());
            for (const auto& mv : mesh.vertices) {
                slw::scene::SkinnedVertex sv{};
                sv.position = mv.position;
                sv.normal = mv.normal;
                sv.uv = mv.uv;
                const uint8_t nb = std::min<uint8_t>(mv.num_bones, 3u);
                glm::vec4 w(0.0f);
                std::array<uint32_t, 4> bi{ 0u, 0u, 0u, 0u };
                float w_sum = 0.0f;
                for (uint8_t k = 0; k < nb; ++k) {
                    const float wk = std::max(0.0f, mv.bone_weights[k]);
                    w[k] = wk;
                    w_sum += wk;
                    bi[k] = (num_bones > 0u) ? std::min<uint32_t>(mv.bone_indices[k], num_bones - 1u) : 0u;
                }
                if (w_sum > 1e-5f)
                    w /= w_sum;
                else {
                    w = glm::vec4(1.0f, 0.0f, 0.0f, 0.0f);
                    bi = { 0u, 0u, 0u, 0u };
                }
                sv.bone_weights = w;
                sv.bone_indices = bi;
                b_min = glm::min(b_min, sv.position);
                b_max = glm::max(b_max, sv.position);
                sc.skinned_vertices.push_back(sv);
            }
            for (uint32_t idx : mesh.indices)
                sc.skinned_indices.push_back(v_base + idx);
            mins = glm::min(mins, b_min);
            maxs = glm::max(maxs, b_max);

            slw::scene::PropBatch pb{};
            pb.first_index = i_base;
            pb.index_count = static_cast<uint32_t>(mesh.indices.size());
            pb.material_index = mat_idx;
            pb.pass_kind = sc.materials[mat_idx].pass_kind;
            pb.cluster = -1;
            pb.is_skinned = true;
            pb.skeleton_index = skel_idx;
            pb.entity_id = 0u;
            pb.bounds_min = b_min;
            pb.bounds_max = b_max;
            pb.sort_center = 0.5f * (b_min + b_max);
            pb.ambient_cube = studio_cube;
            slw::scene::apply_eyeball_or_mouth_meta(pb, sc.materials[mat_idx], *mdl_res, mesh);
            sc.prop_batches.push_back(pb);
        }

        slw::scene::DynamicEntityMeta meta{};
        meta.entity_id = 0u;
        meta.local_mins = mins;
        meta.local_maxs = maxs;
        meta.initial_visible = true;
        meta.cluster = -1;
        meta.skeleton_index = skel_idx;
        meta.initial_sequence = init_seq;
        sc.dynamic_entities.push_back(meta);
        sc.dynamic_prop_count = 1u;
        sc.skinned_prop_count = 1u;

        const glm::vec3 center = 0.5f * (mins + maxs);
        const float radius = std::max(16.0f, glm::length(maxs - mins) * 0.55f);
        slw::formats::ResolvedCamera cam{};
        cam.origin = center + glm::vec3(radius * 2.2f, -radius * 0.5f, radius * 0.2f);
        cam.angles = glm::vec3(5.0f, 167.0f, 0.0f);
        cam.fov43 = 50.0f;
        sc.initial_camera = cam;
        scene_res = std::move(sc);
    } else {
        slw::scene::SceneBuildOptions build_opts{};
        build_opts.thread_pool = thread_pool.get();
        if (use_local_sim) build_opts.solid_world_bvh = &nav_bvh;
        scene_res = slw::scene::load_world_scene_from_vfs(vfs, resolved_map_name, build_opts);
    }
    if (!scene_res) {
        slw::log::error("LoadWorldSceneFromVfs('{}') failed: {}", map_name, scene_res.error().message);
        return 1;
    }
    const float load_ms =
        std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - load_start).count();
    slw::log::info("Scene loaded in {:.1f} ms", load_ms);

    slw::renderer::CameraParams camera{};
    camera.debug_no_cull = opt.no_cull;
    camera.debug_no_pvs = opt.no_pvs;
    camera.debug_no_sky3d = opt.no_sky3d;
    camera.debug_no_lightmap = opt.no_lm;

    if (cfg.camera_override.has_value()) {
        camera.origin = cfg.camera_override->origin;
        camera.angles = cfg.camera_override->angles;
        camera.fov43 = cfg.camera_override->fov;
        slw::log::info(
            "Using TOML camera_override: origin=({:.1f},{:.1f},{:.1f}) angles=({:.1f},{:.1f},{:.1f}) fov43={:.1f}",
            camera.origin.x, camera.origin.y, camera.origin.z, camera.angles.x, camera.angles.y, camera.angles.z,
            camera.fov43);
    } else if (scene_res->initial_camera.has_value()) {
        camera.origin = scene_res->initial_camera->origin;
        camera.angles = scene_res->initial_camera->angles;
        camera.fov43 = scene_res->initial_camera->fov43;
        slw::log::info(
            "Using map initialCamera: origin=({:.1f},{:.1f},{:.1f}) angles=({:.1f},{:.1f},{:.1f}) fov43={:.1f}",
            camera.origin.x, camera.origin.y, camera.origin.z, camera.angles.x, camera.angles.y, camera.angles.z,
            camera.fov43);
    }

    // Create Win32 window (hidden if taking an offscreen screenshot)
    ViewerState state{};
    state.width = opt.width;
    state.height = opt.height;
    state.camera = &camera;

    HINSTANCE h_inst = GetModuleHandleW(nullptr);
    constexpr wchar_t k_class_name[] = L"SlwViewerWindowClass";

    WNDCLASSEXW wc{ sizeof(WNDCLASSEXW) };
    wc.lpfnWndProc = &viewer_wnd_proc;
    wc.hInstance = h_inst;
    wc.hCursor = LoadCursorW(nullptr, IDC_ARROW);
    wc.lpszClassName = k_class_name;
    RegisterClassExW(&wc);

    RECT rc{ 0, 0, static_cast<LONG>(state.width), static_cast<LONG>(state.height) };
    AdjustWindowRect(&rc, WS_OVERLAPPEDWINDOW, FALSE);

    const DWORD win_style = opt.screenshot_path.empty() ? (WS_OVERLAPPEDWINDOW | WS_VISIBLE) : WS_OVERLAPPEDWINDOW;
    HWND hwnd =
        CreateWindowExW(0, k_class_name, L"Source Live Wallpaper — M3 Viewer", win_style, CW_USEDEFAULT, CW_USEDEFAULT,
                        rc.right - rc.left, rc.bottom - rc.top, nullptr, nullptr, h_inst, &state);

    if (!hwnd) {
        slw::log::error("CreateWindowExW failed");
        return 1;
    }

    slw::rhi::vk::VkDeviceContext rhi;
    slw::rhi::vk::DeviceCreateInfo dev_info{};
    dev_info.hwnd = hwnd;
    dev_info.width = state.width;
    dev_info.height = state.height;
#ifndef NDEBUG
    dev_info.enable_validation = true;
#endif

    dev_info.pipeline_statistics = opt.gpu_counters && opt.bench_frames > 0;
    if (auto res = rhi.initialize(dev_info); !res) {
        slw::log::error("RHI init failed: {}", res.error().message);
        return 1;
    }

    slw::renderer::WorldRenderer renderer;
    if (auto res = renderer.initialize(rhi, std::filesystem::path(k_slw_shader_dir)); !res) {
        slw::log::error("WorldRenderer init failed: {}", res.error().message);
        return 1;
    }
    renderer.set_thread_pool(thread_pool.get());

    if (auto res = renderer.upload_scene(*scene_res); !res) {
        slw::log::error("WorldRenderer UploadScene failed: {}", res.error().message);
        return 1;
    }

    slw::audio::AudioEngine audio_engine;
    if (enable_viewer_audio) {
        slw::audio::AudioConfig acfg{};
        acfg.enabled = true;
        acfg.volume = cfg.audio_volume;
        acfg.ambience_volume = cfg.audio_ambience_volume;
        acfg.music_volume = cfg.audio_music_volume;
        acfg.sfx_volume = cfg.audio_sfx_volume;
        acfg.dialogue_volume = cfg.audio_dialogue_volume;
        acfg.output_mode = opt.audio_output_mode.value_or(cfg.audio_output_mode);
        acfg.acoustics_quality = opt.acoustics_quality.value_or(cfg.audio_acoustics_quality);
        acfg.open_device = true;
        if (auto ar = audio_engine.init(acfg); ar) {
            audio_engine.set_game_mount_key(mount_dir.string());
            std::optional<slw::formats::BspFile> audio_bsp;
            const std::string bsp_vpath = slw::util::normalize_map_virtual_path(cfg.map);
            if (auto bf = vfs.read_file(bsp_vpath)) {
                if (auto parsed = slw::formats::parse_bsp(bf->data)) audio_bsp = std::move(*parsed);
            }
            std::vector<std::string> extra_keys;
            for (const auto& skel : scene_res->skeletons) {
                for (const auto& seq : skel.sequences) {
                    for (const auto& ev : seq.events) {
                        if (!ev.options.empty() &&
                            (slw::util::equals_ignore_case(ev.event_name, "AE_CL_PLAYSOUND") ||
                             slw::util::equals_ignore_case(ev.event_name, "AE_SV_PLAYSOUND") ||
                             slw::util::equals_ignore_case(ev.event_name, "AE_CL_PLAYSOUND_LOOPING") ||
                             ev.event == 5004 || ev.event == 1008 || ev.event == 1004)) {
                            extra_keys.push_back(ev.options);
                        } else if (!ev.options.empty() && ev.event >= 6004 && ev.event <= 6007) {
                            extra_keys.push_back(ev.options + ".FootstepLeft");
                            extra_keys.push_back(ev.options + ".FootstepRight");
                            extra_keys.push_back(ev.options + ".RunFootstepLeft");
                            extra_keys.push_back(ev.options + ".RunFootstepRight");
                        }
                    }
                }
            }
            const std::string_view map_stem = slw::util::strip_map_path_to_stem(cfg.map);
            if (auto lr = audio_engine.load_map_audio(vfs, scene_res->entities, audio_bsp ? &*audio_bsp : nullptr,
                                                      map_stem, cfg.cache_dir, extra_keys);
                !lr) {
                slw::log::warn("Viewer audio load warning: {}", lr.error().message);
            }
        }
    }
    slw::sim::SimWorld sim_world;
    slw::sim::SimSnapshot sim_snap{};
    std::vector<slw::renderer::DynamicDrawTransform> dynamic_transforms;
    std::vector<slw::renderer::DynamicSpriteState> dynamic_sprites;
    std::vector<slw::renderer::DynamicParticleState> dynamic_particles;
    std::vector<slw::renderer::DynamicLightState> dynamic_lights;
    std::vector<slw::renderer::DynamicAnimState> dynamic_anims;
    std::vector<slw::physics::RopePose> dynamic_ropes;
    if (use_local_sim) {
        std::vector<slw::sim::EntityBounds> ent_bounds;
        std::vector<slw::sim::EntitySkeletonBinding> skel_bindings;
        ent_bounds.reserve(scene_res->dynamic_entities.size());
        for (const auto& de : scene_res->dynamic_entities) {
            ent_bounds.push_back(slw::sim::EntityBounds{ de.entity_id, de.local_mins, de.local_maxs });
            if (!de.is_rope && de.skeleton_index != slw::scene::k_invalid_index) {
                skel_bindings.push_back(slw::sim::EntitySkeletonBinding{ de.entity_id, de.skeleton_index,
                                                                         de.initial_sequence, de.hold_animation,
                                                                         de.random_animation, de.playback_rate });
            }
        }
        sim_world.load(scene_res->entities, ent_bounds, scene_res->collision);
        if (!scene_res->skeletons.empty() && !skel_bindings.empty()) {
            sim_world.set_skeleton_data(scene_res->skeletons, skel_bindings);
        }
        {
            const slw::sim::EffectDefaults effect_defaults{
                scene_res->effect_defaults.tesla_mat,
                scene_res->effect_defaults.fire_mat,
                scene_res->effect_defaults.steam_mat,
                scene_res->effect_defaults.spark_mat,
            };
            std::vector<slw::sim::EffectAmbientBinding> effect_ambients;
            effect_ambients.reserve(scene_res->effect_ambients.size());
            for (const auto& ea : scene_res->effect_ambients) {
                effect_ambients.push_back(slw::sim::EffectAmbientBinding{ ea.entity_id, ea.ambient_rgb });
            }
            std::vector<slw::sim::EffectMaterialBinding> tesla_mats;
            tesla_mats.reserve(scene_res->tesla_entity_materials.size());
            for (const auto& tm : scene_res->tesla_entity_materials) {
                tesla_mats.push_back(slw::sim::EffectMaterialBinding{ tm.entity_id, tm.material_index });
            }
            sim_world.set_effect_data(effect_defaults, effect_ambients, tesla_mats);
            sim_world.set_particle_detail(static_cast<uint8_t>(opt.graphics.particle_detail));
            if (!scene_res->particle_systems.empty()) {
                std::vector<slw::sim::PcfSystemBinding> pcf_bindings;
                pcf_bindings.reserve(scene_res->particle_systems.size());
                for (const auto& ps : scene_res->particle_systems) {
                    slw::sim::PcfSystemBinding b{};
                    b.def = ps.def;
                    b.material_index = ps.material_index;
                    b.frame_count = std::max<uint32_t>(1u, ps.frame_count);
                    if (ps.material_index < scene_res->materials.size()) {
                        const auto& mat = scene_res->materials[ps.material_index];
                        b.is_additive = mat.additive;
                        if (mat.base_texture_idx < scene_res->textures.size()) {
                            b.sheet_sequences = scene_res->textures[mat.base_texture_idx].sheet_sequences;
                        }
                    }
                    pcf_bindings.push_back(std::move(b));
                }
                sim_world.set_pcf_data(pcf_bindings);
            }
        }
        sim_world.set_navigation_data(scene_res->nav_graph, std::move(nav_bvh));
        {
            std::vector<slw::sim::WaterSurfaceBox> water_boxes;
            for (const auto& wb : scene_res->batches) {
                if (!wb.is_water || wb.is_3d_skybox) continue;
                if (wb.material_index < scene_res->materials.size() &&
                    scene_res->materials[wb.material_index].is_water_above &&
                    (wb.bounds_max.z - wb.bounds_min.z) < 8.0f) {
                    water_boxes.push_back(slw::sim::WaterSurfaceBox{
                        wb.bounds_min, wb.bounds_max, 0.5f * (wb.bounds_min.z + wb.bounds_max.z) });
                }
            }
            if (!water_boxes.empty()) {
                sim_world.set_water_surfaces(std::move(water_boxes));
            }
        }

        const auto basis = slw::math::qangle_to_basis(camera.angles);
        const glm::vec3 stress_center = camera.origin + basis.forward * 280.0f;
        if (opt.stress_lights > 0u) sim_world.spawn_stress_lights(opt.stress_lights, stress_center);
        if (opt.stress_entities > 0u) sim_world.spawn_stress_entities(opt.stress_entities, stress_center);

        const float viewer_aspect = static_cast<float>(std::max<uint32_t>(1u, opt.width)) /
                                    static_cast<float>(std::max<uint32_t>(1u, opt.height));
        sim_world.set_camera_override(true, camera.origin, camera.angles, camera.fov43);
        if (opt.cursor_norm.has_value()) {
            sim_world.set_cursor_look(slw::sim::CursorLookInput{ true, *opt.cursor_norm, viewer_aspect });
        }

        const uint32_t steps =
            std::max<uint32_t>(1u, static_cast<uint32_t>(std::round(opt.sim_time / slw::sim::k_sim_dt)));
        const uint32_t click_step = (steps > 2u) ? (steps / 2u) : 0u;
        for (uint32_t s = 0; s < steps; ++s) {
            if (opt.click_norm.has_value() && s == click_step) {
                sim_world.handle_screen_click(opt.click_norm->x, opt.click_norm->y, viewer_aspect);
            }
            sim_world.step(slw::sim::k_sim_dt);
        }
        sim_world.write_snapshot(sim_snap);
        slw::log::info("SimWorld stepped {:.2f}s ({} ticks): activeNPCs={}, transforms={}, anims={}, lights={}",
                       sim_world.sim_time(), steps, sim_world.active_npc_count(), sim_snap.transforms.size(),
                       sim_snap.anims.size(), sim_snap.lights.size());
    }

    auto fill_from_snapshot = [&](const slw::sim::SimSnapshot& snap) {
        dynamic_transforms.resize(snap.transforms.size());
        for (size_t i = 0; i < snap.transforms.size(); ++i) {
            const auto& t = snap.transforms[i];
            dynamic_transforms[i] =
                slw::renderer::DynamicDrawTransform{ t.entity_id, slw::sim::interpolate_transform_matrix(t, 1.0f),
                                                     t.visible, t.body_group, t.template_entity_id };
        }
        dynamic_sprites.resize(snap.sprites.size());
        for (size_t i = 0; i < snap.sprites.size(); ++i) {
            const auto& sp = snap.sprites[i];
            dynamic_sprites[i] = slw::renderer::DynamicSpriteState{ sp.entity_id, sp.curr_pos, sp.color,      sp.alpha,
                                                                    sp.scale,     sp.visible,  sp.render_mode };
        }
        dynamic_particles.resize(snap.particles.size());
        for (size_t i = 0; i < snap.particles.size(); ++i) {
            const auto& pt = snap.particles[i];
            dynamic_particles[i] = slw::renderer::DynamicParticleState{
                pt.curr_pos,   pt.curr_end,       pt.color,       pt.curr_alpha, pt.curr_size,
                pt.curr_rot,   pt.uv_rect,        pt.material_index, pt.frame_index, pt.flags
            };
        }
        dynamic_lights.resize(snap.lights.size());
        for (size_t i = 0; i < snap.lights.size(); ++i) {
            const auto& lt = snap.lights[i];
            dynamic_lights[i] =
                slw::renderer::DynamicLightState{ lt.curr_pos,    lt.curr_dir,       lt.linear_color, lt.curr_intensity,
                                                  lt.radius,      lt.kind,           lt.flags,        lt.constant_attn,
                                                  lt.linear_attn, lt.quadratic_attn, lt.stop_dot,     lt.stop_dot2 };
        }
        dynamic_anims.resize(snap.anims.size());
        for (size_t i = 0; i < snap.anims.size(); ++i) {
            const auto& an = snap.anims[i];
            slw::renderer::DynamicAnimState dst{};
            dst.entity_id = an.entity_id;
            dst.skeleton_index = an.skeleton_index;
            dst.eval.sequence = an.seq;
            dst.eval.prev_sequence = an.prev_seq;
            dst.eval.cycle = an.curr_cycle;
            dst.eval.prev_cycle = an.prev_seq_curr_cycle;
            dst.eval.blend_weight = an.curr_blend_weight;
            dst.eval.pose_param_count = an.pose_param_count;
            for (uint32_t p = 0; p < dst.eval.pose_param_count && p < slw::scene::k_max_pose_params; ++p) {
                dst.eval.pose_params[p] = an.curr_pose_params[p];
            }
            dynamic_anims[i] = dst;
        }
    };

    auto apply_sim_atmosphere = [&](slw::renderer::AtmosphereParams& atmo, const slw::sim::SimSnapshot& snap,
                                    bool reset_exposure) {
        dynamic_ropes.resize(snap.ropes.size());
        for (size_t i = 0u; i < snap.ropes.size(); ++i) {
            dynamic_ropes[i] = slw::sim::interpolate_rope(snap.ropes[i], 1.0f);
        }
        atmo.ropes = dynamic_ropes;
        if (snap.fog.active) {
            atmo.has_fog_override = true;
            atmo.fog.enabled = snap.fog.enabled;
            atmo.fog.blend = snap.fog.blend;
            atmo.fog.radial = snap.fog.radial;
            atmo.fog.color = snap.fog.color;
            atmo.fog.color2 = snap.fog.color2;
            atmo.fog.dir = snap.fog.dir;
            atmo.fog.start = snap.fog.start;
            atmo.fog.end = snap.fog.end;
            atmo.fog.max_density = snap.fog.max_density;
            atmo.fog.far_z = snap.fog.far_z;
        }
        if (snap.tonemap.active && !opt.exposure.has_value()) {
            atmo.tonemap.auto_exposure = true;
            atmo.tonemap.auto_exposure_min = snap.tonemap.auto_exposure_min;
            atmo.tonemap.auto_exposure_max = snap.tonemap.auto_exposure_max;
            atmo.tonemap.tonemap_rate = snap.tonemap.tonemap_rate;
            atmo.tonemap.bloom_scale = snap.tonemap.bloom_scale;
            atmo.tonemap.reset_exposure = reset_exposure;
        }
        if (snap.rotor_wash.active) {
            atmo.rotor_wash.active = true;
            atmo.rotor_wash.water_pos = snap.rotor_wash.curr_water_pos;
            atmo.rotor_wash.strength = snap.rotor_wash.curr_strength;
            atmo.rotor_wash.radius = snap.rotor_wash.radius;
            atmo.rotor_wash.velocity_xy = snap.rotor_wash.velocity_xy;
        }
    };

    // Release CPU scene buffers once uploaded
    *scene_res = {};
    vfs.unmount_pakfile();

    // Live in-place graphics switch validation mode (--test-graphics-switch)
    if (opt.test_graphics_switch) {
        slw::rhi::TextureDesc td{};
        td.width = opt.width;
        td.height = opt.height;
        td.format = rhi.swapchain_format();
        td.samples = slw::rhi::SampleCount::Count1;
        td.usage = slw::rhi::k_texture_usage_color_attachment;
        td.register_bindless = false;
        auto cap_tex = rhi.create_texture(td);
        if (!cap_tex) {
            slw::log::error("Failed to create switch-test target: {}", cap_tex.error().message);
            return 1;
        }
        const auto cap_info = rhi.get_vk_texture(*cap_tex);

        slw::GraphicsConfig c_1x_refl_low = slw::graphics_preset_config(slw::QualityPreset::Low);
        c_1x_refl_low.water_detail = slw::WaterDetail::ReflectAll;
        slw::GraphicsConfig c_ssaa = slw::graphics_preset_config(slw::QualityPreset::Medium);
        c_ssaa.resolution = slw::ResolutionTarget::P1440;
        c_ssaa.texture_filtering = slw::TextureFilterMode::Aniso16x;

        auto contact = c_1x_refl_low;
        contact.shadow_quality = slw::ShadowQuality::Contact;
        contact.volumetric_quality = slw::VolumetricQuality::ScreenSpace;
        auto cascades = slw::graphics_preset_config(slw::QualityPreset::High);
        cascades.shadow_quality = slw::ShadowQuality::High;
        cascades.volumetric_quality = slw::VolumetricQuality::Froxel;
        auto contact_ssaa = c_ssaa;
        contact_ssaa.shadow_quality = slw::ShadowQuality::Contact;
        contact_ssaa.volumetric_quality = slw::VolumetricQuality::ScreenSpace;
        auto rt_contact = slw::graphics_preset_config(slw::QualityPreset::High);
        rt_contact.shadow_quality = slw::ShadowQuality::RtContact;
        const std::array<std::pair<const char*, slw::GraphicsConfig>, 9> stages = { {
            { "High (4x, Native)", slw::graphics_preset_config(slw::QualityPreset::High) },
            { "Low (1x, 720p, Simple, Bilinear)", slw::graphics_preset_config(slw::QualityPreset::Low) },
            { "Custom (1x, ReflectAll, LowLighting)", c_1x_refl_low },
            { "Medium (2x, 900p, ReflectWorld, Aniso4x)", slw::graphics_preset_config(slw::QualityPreset::Medium) },
            { "Contact and screen-space rays (1x)", contact },
            { "RT Contact (4x, Native)", rt_contact },
            { "High CSM and froxels (4x)", cascades },
            { "Contact and screen-space rays (2x, 1440p)", contact_ssaa },
            { "Supersample (2x, 1440p, Aniso16x)", c_ssaa },
        } };

        for (const auto& [label, stage_cfg] : stages) {
            if (auto gr = renderer.apply_graphics_config(stage_cfg); !gr) {
                slw::log::error("apply_graphics_config({}) failed: {}", label, gr.error().message);
                rhi.destroy_texture(*cap_tex);
                return 1;
            }
            const auto [iw, ih] = slw::resolve_internal_resolution(opt.width, opt.height, stage_cfg.resolution);
            if (auto rr = renderer.resize_targets(iw, ih); !rr) {
                slw::log::error("resize_targets({}x{}) failed: {}", iw, ih, rr.error().message);
                rhi.destroy_texture(*cap_tex);
                return 1;
            }
            if (auto pr = renderer.prepare_output_target(opt.width, opt.height); !pr) {
                slw::log::error("prepare_output_target({}x{}) failed: {}", opt.width, opt.height, pr.error().message);
                rhi.destroy_texture(*cap_tex);
                return 1;
            }
            slw::renderer::AtmosphereParams atmo{};
            slw::VoidResult rec_res{};
            auto draw_res = rhi.submit_one_shot([&](VkCommandBuffer cmd) {
                slw::renderer::RenderTargetView rtv{};
                rtv.image = cap_info.image;
                rtv.view = cap_info.view;
                rtv.width = opt.width;
                rtv.height = opt.height;
                rtv.initial_layout = VK_IMAGE_LAYOUT_UNDEFINED;
                rtv.final_layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                rec_res = renderer.record_frame(cmd, rtv, camera, exposure, {}, nullptr, &atmo);
            });
            if (!draw_res || !rec_res) {
                slw::log::error("Switch test stage '{}' failed: {}", label,
                                !draw_res ? draw_res.error().message : rec_res.error().message);
                rhi.destroy_texture(*cap_tex);
                return 1;
            }
            slw::log::info("Switch test stage '{}' OK | internal={}x{} -> out={}x{} | draws={}", label, iw, ih,
                           opt.width, opt.height, renderer.last_stats().draw_calls);
        }
        rhi.destroy_texture(*cap_tex);
        renderer.shutdown();
        rhi.shutdown();
        return 0;
    }

    if (auto gr = renderer.apply_graphics_config(opt.graphics); !gr) {
        slw::log::error("apply_graphics_config failed: {}", gr.error().message);
        return 1;
    }
    if (!opt.override_file.empty()) {
        auto ov = slw::load_map_override_file(opt.override_file);
        if (!ov) {
            slw::log::error("Failed to load override file '{}': {}", opt.override_file.string(), ov.error().message);
            return 1;
        }
        renderer.set_map_override(*ov);
    } else if (opt.preview_model.empty()) {
        const std::filesystem::path ov_base =
            !opt.config_path.empty() ? opt.config_path.parent_path() : std::filesystem::current_path();
        const std::filesystem::path ov_path =
            slw::resolve_map_override_path(ov_base / "overrides", effective_game, map_name);
        if (!ov_path.empty()) {
            if (auto ov = slw::load_map_override_file(ov_path); ov && ov->has_value()) {
                renderer.set_map_override(*ov);
                slw::log::info("Loaded map visual override '{}'", ov_path.string());
            }
        }
    }

    // Offscreen screenshot verification mode
    if (!opt.screenshot_path.empty()) {
        const auto [iw, ih] = slw::resolve_internal_resolution(opt.width, opt.height, opt.graphics.resolution);
        if (auto rt_res = renderer.resize_targets(iw, ih); !rt_res) {
            slw::log::error("ResizeTargets failed: {}", rt_res.error().message);
            return 1;
        }

        slw::rhi::TextureDesc td{};
        td.width = opt.width;
        td.height = opt.height;
        td.format = rhi.swapchain_format(); // Matches tonemapPipe format
        td.samples = slw::rhi::SampleCount::Count1;
        td.usage = slw::rhi::k_texture_usage_color_attachment | slw::rhi::k_texture_usage_transfer_src;
        td.register_bindless = false;

        auto cap_tex = rhi.create_texture(td);
        if (!cap_tex) {
            slw::log::error("Failed to create offscreen screenshot texture: {}", cap_tex.error().message);
            return 1;
        }
        const auto cap_info = rhi.get_vk_texture(*cap_tex);

        for (uint32_t frame = 0; frame < std::max(1u, opt.max_frames); ++frame) {
            slw::renderer::AtmosphereParams atmo{};
            atmo.time_seconds = opt.anim_time > 0.0f ? opt.anim_time : opt.sim_time;
            atmo.time_seconds += static_cast<float>(frame * slw::sim::k_sim_dt);
            if (frame > 0) atmo.delta_time_seconds = static_cast<float>(slw::sim::k_sim_dt);
            atmo.debug_clusters = opt.debug_clusters;
            if (use_local_sim) {
                if (frame > 0) {
                    sim_world.step(slw::sim::k_sim_dt);
                    sim_world.write_snapshot(sim_snap);
                }
                fill_from_snapshot(sim_snap);
                atmo.sprites = dynamic_sprites;
                atmo.particles = dynamic_particles;
                atmo.has_lights_override = true;
                atmo.lights = dynamic_lights;
                atmo.anims = dynamic_anims;
                apply_sim_atmosphere(atmo, sim_snap, frame == 0);
            }

            if (auto pr = renderer.prepare_output_target(opt.width, opt.height); !pr) {
                slw::log::error("prepare_output_target({}x{}) failed: {}", opt.width, opt.height, pr.error().message);
                rhi.destroy_texture(*cap_tex);
                return 1;
            }
            slw::VoidResult record_status{};
            auto draw_res = rhi.submit_one_shot([&](VkCommandBuffer cmd) {
                slw::renderer::RenderTargetView rtv{};
                rtv.image = cap_info.image;
                rtv.view = cap_info.view;
                rtv.width = opt.width;
                rtv.height = opt.height;
                rtv.initial_layout = VK_IMAGE_LAYOUT_UNDEFINED;
                rtv.final_layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                record_status = renderer.record_frame(
                    cmd, rtv, camera, exposure,
                    use_local_sim ? std::span<const slw::renderer::DynamicDrawTransform>(dynamic_transforms)
                                  : std::span<const slw::renderer::DynamicDrawTransform>{},
                    nullptr, &atmo);
            });
            if (!draw_res || !record_status) {
                slw::log::error("Offscreen render failed: {}",
                                !draw_res ? draw_res.error().message : record_status.error().message);
                rhi.destroy_texture(*cap_tex);
                return 1;
            }
        }

        std::vector<uint8_t> pixels;
        uint32_t w = 0, h = 0;
        if (auto rb = rhi.readback_texture_bgra8(*cap_tex, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, pixels, w, h);
            !rb) {
            slw::log::error("Readback failed: {}", rb.error().message);
            rhi.destroy_texture(*cap_tex);
            return 1;
        }
        rhi.destroy_texture(*cap_tex);

        if (!write_bmp24(opt.screenshot_path, w, h, pixels)) {
            slw::log::error("Failed to write BMP '{}'", opt.screenshot_path.string());
            return 1;
        }

        const auto& st = renderer.last_stats();
        slw::log::info("Saved screenshot '{}' ({}x{}) | drawCalls={} (worldOpq={}, worldA2C={}, worldTrans={}, "
                       "water={}, sprites={}, sky3D={}, cubes={})",
                       opt.screenshot_path.string(), w, h, st.draw_calls, st.visible_world_opaque,
                       st.visible_world_alpha_test, st.visible_world_translucent, st.visible_water, st.visible_sprites,
                       st.visible_sky3d, st.uploaded_cubemaps);

        renderer.shutdown();
        rhi.shutdown();
        return 0;
    }

    // Offscreen GPU/CPU benchmark mode (--bench <n>)
    if (opt.bench_frames > 0) {
        const auto [iw, ih] = slw::resolve_internal_resolution(opt.width, opt.height, opt.graphics.resolution);
        if (auto rt_res = renderer.resize_targets(iw, ih); !rt_res) {
            slw::log::error("ResizeTargets failed: {}", rt_res.error().message);
            return 1;
        }

        slw::rhi::TextureDesc td{};
        td.width = opt.width;
        td.height = opt.height;
        td.format = rhi.swapchain_format();
        td.samples = slw::rhi::SampleCount::Count1;
        td.usage = slw::rhi::k_texture_usage_color_attachment;
        td.register_bindless = false;
        auto cap_tex = rhi.create_texture(td);
        if (!cap_tex) {
            slw::log::error("Failed to create bench target texture: {}", cap_tex.error().message);
            return 1;
        }
        const auto cap_info = rhi.get_vk_texture(*cap_tex);

        VkDevice dev = rhi.raw_device();
        const float period_ns = rhi.timestamp_period_ns();
        const uint32_t valid_bits = rhi.timestamp_valid_bits();
        const uint64_t ts_mask =
            (valid_bits >= 64u) ? ~0ull : ((valid_bits > 0u) ? ((1ull << valid_bits) - 1ull) : 0ull);
        VkQueryPool qp = VK_NULL_HANDLE;
        if (period_ns > 0.0f && valid_bits > 0u) {
            VkQueryPoolCreateInfo qp_info{ VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO };
            qp_info.queryType = VK_QUERY_TYPE_TIMESTAMP;
            qp_info.queryCount = slw::renderer::FrameGpuQuery::k_query_count;
            const VkResult qp_res = vkCreateQueryPool(dev, &qp_info, nullptr, &qp);
            if (qp_res != VK_SUCCESS) {
                slw::log::warn("vkCreateQueryPool failed (VkResult {}); GPU timing unavailable",
                               static_cast<int>(qp_res));
                qp = VK_NULL_HANDLE;
            }
        }

        const uint32_t warmup = 10;
        const uint32_t total = warmup + opt.bench_frames;
        double gpu_cull_l = 0.0, gpu_shadow = 0.0, gpu_refl = 0.0, gpu_p1_opq = 0.0, gpu_p1_sky = 0.0,
               gpu_p1_trans = 0.0, gpu_p1_res = 0.0, gpu_p2 = 0.0, gpu_pre_bloom = 0.0, gpu_bloom = 0.0,
               gpu_p3_tone = 0.0, gpu_tot = 0.0, gpu_max = 0.0;
        double cpu_cull = 0.0, cpu_shadow = 0.0, cpu_p1 = 0.0, cpu_p2 = 0.0, cpu_p3 = 0.0, cpu_tot = 0.0, cpu_max = 0.0;
        double wall_ms_sum = 0.0;
        uint32_t valid_gpu = 0;
        uint32_t completed_frames = 0;
        bool bench_failed = false;
        slw::renderer::FrameGpuQuery fq{ qp, 0 };
        if (opt.gpu_counters) {
            VkQueryPoolCreateInfo info{ VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO };
            info.queryType = VK_QUERY_TYPE_PIPELINE_STATISTICS;
            info.queryCount = fq.k_statistics_count;
            info.pipelineStatistics = VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_PRIMITIVES_BIT |
                                      VK_QUERY_PIPELINE_STATISTIC_VERTEX_SHADER_INVOCATIONS_BIT |
                                      VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT;
            if (vkCreateQueryPool(dev, &info, nullptr, &fq.statistics) != VK_SUCCESS) {
                slw::log::error("Failed to create pipeline statistics pool");
                bench_failed = true;
            }
        }

        for (uint32_t i = 0; !bench_failed && i < total; ++i) {
            slw::renderer::AtmosphereParams atmo{};
            atmo.debug_clusters = opt.debug_clusters;
            atmo.time_seconds = static_cast<float>(i) * (1.0f / 60.0f);
            atmo.delta_time_seconds = 1.0f / 60.0f;
            if (use_local_sim) {
                sim_world.step(slw::sim::k_sim_dt);
                sim_world.write_snapshot(sim_snap);
                fill_from_snapshot(sim_snap);
                atmo.sprites = dynamic_sprites;
                atmo.particles = dynamic_particles;
                atmo.has_lights_override = true;
                atmo.lights = dynamic_lights;
                atmo.anims = dynamic_anims;
                apply_sim_atmosphere(atmo, sim_snap, i == 0u);
            }
            if (auto pr = renderer.prepare_output_target(opt.width, opt.height); !pr) {
                slw::log::error("prepare_output_target({}x{}) failed: {}", opt.width, opt.height, pr.error().message);
                break;
            }
            slw::VoidResult record_status{};
            const auto t0 = std::chrono::steady_clock::now();
            auto draw_res = rhi.submit_one_shot([&](VkCommandBuffer cmd) {
                slw::renderer::RenderTargetView rtv{};
                rtv.image = cap_info.image;
                rtv.view = cap_info.view;
                rtv.width = opt.width;
                rtv.height = opt.height;
                rtv.initial_layout = VK_IMAGE_LAYOUT_UNDEFINED;
                rtv.final_layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                record_status = renderer.record_frame(
                    cmd, rtv, camera, exposure,
                    use_local_sim ? std::span<const slw::renderer::DynamicDrawTransform>(dynamic_transforms)
                                  : std::span<const slw::renderer::DynamicDrawTransform>{},
                    (qp || fq.statistics) ? &fq : nullptr, &atmo);
            });
            const auto t1 = std::chrono::steady_clock::now();
            if (!draw_res || !record_status) {
                slw::log::error("Bench render failed: {}",
                                !draw_res ? draw_res.error().message : record_status.error().message);
                bench_failed = true;
                break;
            }
            if (i < warmup) continue;

            const auto& st = renderer.last_stats();
            cpu_cull += st.cpu_cull_ms;
            cpu_shadow += st.cpu_shadow_ms;
            cpu_p1 += st.cpu_pass1_ms;
            cpu_p2 += st.cpu_pass2_ms;
            cpu_p3 += st.cpu_pass3_ms;
            cpu_tot += st.cpu_total_record_ms;
            cpu_max = std::max(cpu_max, st.cpu_total_record_ms);
            wall_ms_sum += std::chrono::duration<double, std::milli>(t1 - t0).count();
            completed_frames += 1u;

            if (qp != VK_NULL_HANDLE) {
                uint64_t ts[slw::renderer::FrameGpuQuery::k_query_count]{};
                if (vkGetQueryPoolResults(dev, qp, 0, slw::renderer::FrameGpuQuery::k_query_count, sizeof(ts), ts,
                                          sizeof(uint64_t),
                                          VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) {
                    const double to_ms = static_cast<double>(period_ns) * 1e-6;
                    const double cull_l = static_cast<double>((ts[1] - ts[0]) & ts_mask) * to_ms;
                    const double shadow = static_cast<double>((ts[2] - ts[1]) & ts_mask) * to_ms;
                    const double refl = static_cast<double>((ts[3] - ts[2]) & ts_mask) * to_ms;
                    const double p1_opq = static_cast<double>((ts[4] - ts[3]) & ts_mask) * to_ms;
                    const double p1_sky = static_cast<double>((ts[5] - ts[4]) & ts_mask) * to_ms;
                    const double p1_trans = static_cast<double>((ts[6] - ts[5]) & ts_mask) * to_ms;
                    const double p1_res = static_cast<double>((ts[7] - ts[6]) & ts_mask) * to_ms;
                    const double p2 = static_cast<double>((ts[8] - ts[7]) & ts_mask) * to_ms;
                    const double pre_bloom = static_cast<double>((ts[9] - ts[8]) & ts_mask) * to_ms;
                    const double bloom = static_cast<double>((ts[10] - ts[9]) & ts_mask) * to_ms;
                    const double p3_tone = static_cast<double>((ts[11] - ts[10]) & ts_mask) * to_ms;
                    const double tot =
                        cull_l + shadow + refl + p1_opq + p1_sky + p1_trans + p1_res + p2 + pre_bloom + bloom + p3_tone;
                    gpu_cull_l += cull_l;
                    gpu_shadow += shadow;
                    gpu_refl += refl;
                    gpu_p1_opq += p1_opq;
                    gpu_p1_sky += p1_sky;
                    gpu_p1_trans += p1_trans;
                    gpu_p1_res += p1_res;
                    gpu_p2 += p2;
                    gpu_pre_bloom += pre_bloom;
                    gpu_bloom += bloom;
                    gpu_p3_tone += p3_tone;
                    gpu_tot += tot;
                    gpu_max = std::max(gpu_max, tot);
                    valid_gpu += 1u;
                }
            }
        }

        if (!bench_failed && completed_frames > 0u) {
            const double n = static_cast<double>(completed_frames);
            const auto& st = renderer.last_stats();
            if (valid_gpu > 0u) {
                const double gn = static_cast<double>(valid_gpu);
                slw::log::info(
                    "BENCH '{}' ({}x{}, {} frames, stressL={}, stressE={}) | draws={} (pipeBinds={}, push={} B) | "
                    "CPU rec avg={:.3f}ms max={:.3f}ms (cull={:.3f}, p1={:.3f}, shadow_cpu={:.4f}, p2={:.3f}, "
                    "p3={:.3f}) | "
                    "GPU avg={:.3f}ms max={:.3f}ms (cull_l={:.3f}, shadow={:.3f}, refl={:.3f}, p1_opq={:.3f}, "
                    "p1_sky={:.3f}, "
                    "p1_trans={:.3f}, p1_res={:.3f}, p2_water_trans={:.3f}, p2b_exp_vol={:.3f}, p2c_bloom={:.3f}, "
                    "p3_tone={:.3f}) | sync_wall={:.3f}ms",
                    map_name, opt.width, opt.height, completed_frames, opt.stress_lights, opt.stress_entities,
                    st.draw_calls, st.pipeline_binds, st.push_constant_bytes, cpu_tot / n, cpu_max, cpu_cull / n,
                    cpu_p1 / n, cpu_shadow / n, cpu_p2 / n, cpu_p3 / n, gpu_tot / gn, gpu_max, gpu_cull_l / gn,
                    gpu_shadow / gn, gpu_refl / gn, gpu_p1_opq / gn, gpu_p1_sky / gn, gpu_p1_trans / gn,
                    gpu_p1_res / gn, gpu_p2 / gn, gpu_pre_bloom / gn, gpu_bloom / gn, gpu_p3_tone / gn,
                    wall_ms_sum / n);
            } else {
                slw::log::info(
                    "BENCH '{}' ({}x{}, {} frames, stressL={}, stressE={}) | draws={} (pipeBinds={}, push={} B) | "
                    "CPU rec avg={:.3f}ms max={:.3f}ms (cull={:.3f}, p1={:.3f}, shadow_cpu={:.4f}, p2={:.3f}, "
                    "p3={:.3f}) | "
                    "GPU n/a | sync_wall={:.3f}ms",
                    map_name, opt.width, opt.height, completed_frames, opt.stress_lights, opt.stress_entities,
                    st.draw_calls, st.pipeline_binds, st.push_constant_bytes, cpu_tot / n, cpu_max, cpu_cull / n,
                    cpu_p1 / n, cpu_shadow / n, cpu_p2 / n, cpu_p3 / n, wall_ms_sum / n);
            }
        }

        if (fq.statistics) {
            uint64_t counters[fq.k_statistics_count][3]{};
            constexpr const char* names[] = { "reflection", "props_opaque", "world", "props_alpha" };
            if (!bench_failed && completed_frames &&
                vkGetQueryPoolResults(dev, fq.statistics, 0, fq.k_statistics_count, sizeof(counters), counters,
                                      sizeof(counters[0]), VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
                for (uint32_t i = 0; i < fq.k_statistics_count; ++i) {
                    slw::log::info("COUNTERS {} primitives={} vs={} fs={}", names[i], counters[i][0], counters[i][1],
                                   counters[i][2]);
                }
            } else {
                slw::log::error("Pipeline statistics unavailable");
                bench_failed = true;
            }
            vkDestroyQueryPool(dev, fq.statistics, nullptr);
        }
        if (qp != VK_NULL_HANDLE) vkDestroyQueryPool(dev, qp, nullptr);
        rhi.destroy_texture(*cap_tex);
        renderer.shutdown();
        rhi.shutdown();
        return bench_failed ? 1 : 0;
    }

    // Interactive render loop
    const auto anim_start = std::chrono::steady_clock::now();
    auto prev_time = anim_start;
    uint32_t frame_count = 0;

    while (state.running) {
        MSG msg{};
        while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) {
            if (msg.message == WM_QUIT) {
                state.running = false;
                break;
            }
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
        if (!state.running) break;

        const auto now = std::chrono::steady_clock::now();
        const float dt = std::min(std::chrono::duration<float>(now - prev_time).count(), 0.1f);
        prev_time = now;

        // Fly camera controls (WASD + Q/E + Shift)
        if (GetForegroundWindow() == hwnd) {
            const float speed = (GetAsyncKeyState(VK_SHIFT) & 0x8000) ? 900.0f : 300.0f;
            const auto basis = slw::math::qangle_to_basis(camera.angles);
            if (GetAsyncKeyState('W') & 0x8000) camera.origin += basis.forward * (speed * dt);
            if (GetAsyncKeyState('S') & 0x8000) camera.origin -= basis.forward * (speed * dt);
            if (GetAsyncKeyState('A') & 0x8000) camera.origin += basis.left * (speed * dt);
            if (GetAsyncKeyState('D') & 0x8000) camera.origin -= basis.left * (speed * dt);
            if (GetAsyncKeyState('E') & 0x8000) camera.origin.z += speed * dt;
            if (GetAsyncKeyState('Q') & 0x8000) camera.origin.z -= speed * dt;
        }

        if (state.resized) {
            state.resized = false;
            if (auto r = rhi.resize_swapchain(state.width, state.height); !r) {
                slw::log::error("ResizeSwapchain failed: {}", r.error().message);
                break;
            }
            if (rhi.swapchain_width() > 0 && rhi.swapchain_height() > 0) {
                const auto [iw, ih] = slw::resolve_internal_resolution(rhi.swapchain_width(), rhi.swapchain_height(),
                                                                       opt.graphics.resolution);
                if (auto r = renderer.resize_targets(iw, ih); !r) {
                    slw::log::error("ResizeTargets failed: {}", r.error().message);
                    break;
                }
            }
        }

        if (rhi.swapchain_width() == 0 || rhi.swapchain_height() == 0) {
            Sleep(16);
            continue;
        }
        {
            const auto [iw, ih] = slw::resolve_internal_resolution(rhi.swapchain_width(), rhi.swapchain_height(),
                                                                   opt.graphics.resolution);
            if (auto r = renderer.resize_targets(iw, ih); !r) {
                slw::log::error("ResizeTargets failed: {}", r.error().message);
                break;
            }
        }

        slw::rhi::vk::FrameContext frame{};
        auto acq = rhi.begin_frame(frame);
        if (!acq) {
            slw::log::error("BeginFrame failed: {}", acq.error().message);
            break;
        }
        if (!*acq) {
            Sleep(16);
            continue;
        }

        slw::renderer::RenderTargetView rtv{};
        rtv.image = frame.swapchain_image;
        rtv.view = frame.swapchain_view;
        rtv.width = frame.width;
        rtv.height = frame.height;
        rtv.initial_layout = VK_IMAGE_LAYOUT_UNDEFINED;
        rtv.final_layout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;

        slw::renderer::AtmosphereParams atmo{};
        atmo.time_seconds = std::chrono::duration<float>(now - anim_start).count();
        atmo.delta_time_seconds = dt;
        atmo.debug_clusters = opt.debug_clusters;
        if (use_local_sim) {
            const auto [iw, ih] =
                slw::resolve_internal_resolution(frame.width, frame.height, opt.graphics.resolution);
            const float cur_aspect = static_cast<float>(std::max<uint32_t>(1u, iw)) /
                                     static_cast<float>(std::max<uint32_t>(1u, ih));
            sim_world.set_camera_override(true, camera.origin, camera.angles, camera.fov43);
            if (!state.right_mouse_down && GetForegroundWindow() == hwnd) {
                POINT cur{};
                if (GetCursorPos(&cur) && ScreenToClient(hwnd, &cur) && cur.x >= 0 && cur.y >= 0 &&
                    cur.x < static_cast<LONG>(frame.width) && cur.y < static_cast<LONG>(frame.height)) {
                    sim_world.set_cursor_look(slw::sim::CursorLookInput{
                        true,
                        glm::vec2(static_cast<float>(cur.x) / static_cast<float>(frame.width),
                                  static_cast<float>(cur.y) / static_cast<float>(frame.height)),
                        cur_aspect });
                }
            }
            if (state.has_pending_click) {
                state.has_pending_click = false;
                sim_world.handle_screen_click(state.pending_click_norm.x, state.pending_click_norm.y, cur_aspect);
            }
            sim_world.step(dt);
            sim_world.write_snapshot(sim_snap);
            if (enable_viewer_audio) {
                const auto basis = slw::math::qangle_to_basis(camera.angles);
                audio_engine.sync_snapshot(sim_snap,
                                           slw::audio::ListenerState{ camera.origin, basis.forward, -basis.left });
            }
            fill_from_snapshot(sim_snap);
            atmo.sprites = dynamic_sprites;
            atmo.particles = dynamic_particles;
            atmo.has_lights_override = true;
            atmo.lights = dynamic_lights;
            atmo.anims = dynamic_anims;
            apply_sim_atmosphere(atmo, sim_snap, false);
        }
        if (auto rec = renderer.record_frame(
                frame.cmd, rtv, camera, exposure,
                use_local_sim ? std::span<const slw::renderer::DynamicDrawTransform>(dynamic_transforms)
                              : std::span<const slw::renderer::DynamicDrawTransform>{},
                nullptr, &atmo);
            !rec) {
            slw::log::error("RecordFrame failed: {}", rec.error().message);
            break;
        }

        if (auto p = rhi.end_frame_and_present(frame); !p) {
            slw::log::error("EndFrameAndPresent failed: {}", p.error().message);
            break;
        }

        frame_count += 1u;
        if (opt.max_frames > 0 && frame_count >= opt.max_frames) {
            break;
        }
    }

    const auto& st = renderer.last_stats();
    slw::log::info("slw-viewer exiting cleanly after {} frames (last drawCalls={}, opq={}, a2c={}, trans={}, sky3D={})",
                   frame_count, st.draw_calls, st.visible_world_opaque, st.visible_world_alpha_test,
                   st.visible_world_translucent, st.visible_sky3d);

    audio_engine.shutdown();
    renderer.shutdown();
    rhi.shutdown();
    return 0;
}
