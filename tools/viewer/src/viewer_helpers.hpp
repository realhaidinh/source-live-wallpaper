#pragma once

#include "slw/core/config.hpp"
#include "slw/core/error.hpp"
#include "slw/scene/scene_ir.hpp"
#include "slw/vfs/vfs.hpp"

#include <glm/vec2.hpp>

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace slw::viewer {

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



void print_usage();
bool parse_args(int argc, char** argv, CliOptions& opt);
bool write_bmp24(const std::filesystem::path& path, uint32_t width, uint32_t height,
                 const std::vector<uint8_t>& rgba);
slw::Result<slw::scene::WorldScene> build_preview_model_scene(const slw::vfs::FileSystem& vfs,
                                                              std::string_view preview_model,
                                                              std::string_view preview_seq);

} // namespace slw::viewer
