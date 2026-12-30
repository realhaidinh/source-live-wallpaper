#include "viewer_helpers.hpp"
#include "slw/core/log.hpp"
#include "slw/core/string_util.hpp"
#include "slw/formats/ani.hpp"
#include "slw/formats/mdl.hpp"
#include "slw/formats/vmt.hpp"
#include "slw/formats/vtf.hpp"
#include "slw/scene/scene_builder.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <print>
#include <unordered_map>

namespace slw::viewer {

void print_usage() {
    std::print("Usage: slw-viewer [options]\n"
               "  --game <id>           Source game ID to auto-detect (e.g. hl2, bms)\n"
               "  --game-dir <path>     Path to Source game/mod directory (auto-detected if omitted)\n"
               "  --hl2-dir <path>      Alias for --game-dir\n"
               "  --map <name>          Map name (default: background05)\n"
               "  --backend <api>       Render backend: vulkan | dx12 (default: vulkan)\n"
               "  --gpu-validation      Enable D3D12 GPU-based validation\n"
               "  --preview-model <mdl> Preview a single animated MDL (M9 GPU skinning test)\n"
               "  --seq <name>          Sequence name for --preview-model\n"
               "  --anim-time <sec>     Animation timestamp in seconds for --screenshot\n"
               "  --sim-time <sec>      Step SimWorld for N seconds before --screenshot/--bench (M10 AI)\n"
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
               "  --ddgi <mode>         Global illumination (DDGI): off | low | high\n"
               "  --rt-reflect          Enable hardware ray-traced opaque material reflections\n"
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
        } else if (arg == "--backend") {
            const char* val = require_value(i, arg);
            if (!val) return false;
            if (slw::util::equals_ignore_case(val, "vulkan") || slw::util::equals_ignore_case(val, "vk")) {
                opt.backend = slw::RenderBackend::Vulkan;
            } else if (slw::util::equals_ignore_case(val, "dx12") || slw::util::equals_ignore_case(val, "d3d12") ||
                       slw::util::equals_ignore_case(val, "directx12")) {
                opt.backend = slw::RenderBackend::DirectX12;
            } else {
                std::println(stderr, "Invalid --backend value: '{}' (expected vulkan | dx12)", val);
                return false;
            }
        } else if (arg == "--gpu-validation") {
            opt.gpu_validation = true;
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
        } else if (arg == "--rt-reflect" || arg == "--rt-materials") {
            opt.graphics.rt_material_reflections = true;
        } else if (arg == "--ddgi") {
            const char* val = require_value(i, arg);
            if (!val) return false;
            if (slw::util::equals_ignore_case(val, "off"))
                opt.graphics.ddgi_quality = slw::DdgiQuality::Off;
            else if (slw::util::equals_ignore_case(val, "low"))
                opt.graphics.ddgi_quality = slw::DdgiQuality::Low;
            else if (slw::util::equals_ignore_case(val, "high"))
                opt.graphics.ddgi_quality = slw::DdgiQuality::High;
            else {
                std::println(stderr, "Invalid --ddgi value: '{}'", val);
                return false;
            }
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



slw::Result<slw::scene::WorldScene> build_preview_model_scene(const slw::vfs::FileSystem& vfs,
                                                              std::string_view preview_model,
                                                              std::string_view preview_seq) {
        auto mdl_res = slw::formats::load_static_model_from_vfs(vfs, preview_model);
        auto skel_res = slw::formats::load_model_skeleton_from_vfs(vfs, preview_model, true);
        if (!mdl_res) return std::unexpected(mdl_res.error());
        if (!skel_res) return std::unexpected(skel_res.error());
        slw::scene::WorldScene sc{};
        sc.map_name = preview_model;
        const uint32_t skel_idx = 0u;
        const uint32_t num_bones = static_cast<uint32_t>(skel_res->bones.size());
        int32_t init_seq = 0;
        if (!preview_seq.empty()) {
            const int32_t f = skel_res->find_sequence(preview_seq);
            if (f >= 0)
                init_seq = f;
            else
                slw::log::warn("Sequence '{}' not found in '{}'; using seq 0", preview_seq, preview_model);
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
        return sc;
}

} // namespace slw::viewer
