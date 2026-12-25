#include "slw/core/config.hpp"
#include "slw/core/string_util.hpp"

#ifndef TOML_EXCEPTIONS
#define TOML_EXCEPTIONS 0
#endif
#include <toml++/toml.hpp>

#include <fstream>
#include <sstream>

namespace slw {

namespace {

Result<glm::vec3> parse_vec3(const toml::array* arr, std::string_view field_name) {
    if (!arr || arr->size() != 3) {
        return make_error(ErrorCode::ConfigError, "Field '{}' must be an array of 3 numbers", field_name);
    }
    glm::vec3 out{};
    for (size_t i = 0; i < 3; ++i) {
        auto v = (*arr)[i].value<double>();
        if (!v.has_value()) {
            return make_error(ErrorCode::ConfigError, "Field '{}[{}]' must be numeric", field_name, i);
        }
        out[static_cast<glm::length_t>(i)] = static_cast<float>(*v);
    }
    return out;
}

} // namespace

Result<Config> parse_config(std::string_view toml_text) {
    toml::parse_result parsed = toml::parse(toml_text);
    if (!parsed) {
        return make_error(ErrorCode::ConfigError, "TOML parse error: {}", parsed.error().description());
    }

    const toml::table& tbl = parsed.table();
    Config cfg{};

    if (auto game_dir = tbl["game_dir"].value<std::string_view>()) {
        cfg.game_dir = std::filesystem::path(*game_dir);
    }

    if (auto map = tbl["map"].value<std::string_view>()) {
        if (map->empty()) {
            return make_error(ErrorCode::ConfigError, "'map' cannot be empty");
        }
        cfg.map = std::string(*map);
    }

    if (auto fps = tbl["fps_cap"].value<int64_t>()) {
        if (*fps != 30 && *fps != 60) {
            return make_error(ErrorCode::ConfigError, "'fps_cap' must be 30 or 60 (got {})", *fps);
        }
        cfg.fps_cap = static_cast<uint32_t>(*fps);
    }

    if (auto exp = tbl["exposure"].value<double>()) {
        if (*exp <= 0.0 || *exp > 32.0) {
            return make_error(ErrorCode::ConfigError, "'exposure' must be in (0, 32]");
        }
        cfg.exposure = static_cast<float>(*exp);
    }

    if (auto pob = tbl["pause_on_battery"].value<bool>()) {
        cfg.pause_on_battery = *pob;
    }

    if (auto mon = tbl["monitor"].value<std::string_view>()) {
        cfg.monitor = std::string(*mon);
    }

    if (auto cache_enabled = tbl["enable_disk_cache"].value<bool>()) {
        cfg.enable_disk_cache = *cache_enabled;
    }

    if (auto cache_dir = tbl["cache_dir"].value<std::string_view>()) {
        cfg.cache_dir = std::filesystem::path(*cache_dir);
    }

    if (auto head_track = tbl["enable_head_tracking"].value<bool>()) {
        cfg.enable_head_tracking = *head_track;
    }

    if (auto desktop_click = tbl["enable_desktop_click"].value<bool>()) {
        cfg.enable_desktop_click = *desktop_click;
    }

    if (const toml::table* cam_tbl = tbl["camera_override"].as_table()) {
        CameraOverride cam{};
        auto origin = parse_vec3((*cam_tbl)["origin"].as_array(), "camera_override.origin");
        if (!origin) return std::unexpected(origin.error());
        cam.origin = *origin;

        auto angles = parse_vec3((*cam_tbl)["angles"].as_array(), "camera_override.angles");
        if (!angles) return std::unexpected(angles.error());
        cam.angles = *angles;

        if (auto fov = (*cam_tbl)["fov"].value<double>()) {
            if (*fov < 20.0 || *fov > 130.0) {
                return make_error(ErrorCode::ConfigError, "'camera_override.fov' must be in [20, 130]");
            }
            cam.fov = static_cast<float>(*fov);
        }
        cfg.camera_override = cam;
    }

    return cfg;
}

Result<Config> load_config_file(const std::filesystem::path& path) {
    auto text = util::read_text_file(path);
    if (!text) {
        return make_error(ErrorCode::IoError, "Unable to open config file: {}", path.string());
    }
    return parse_config(*text);
}

std::string serialize_config(const Config& cfg) {
    toml::table root;
    root.insert("game_dir", cfg.game_dir.generic_string());
    root.insert("map", cfg.map);
    root.insert("fps_cap", static_cast<int64_t>(cfg.fps_cap == 60 ? 60 : 30));
    root.insert("exposure", static_cast<double>(cfg.exposure));
    root.insert("pause_on_battery", cfg.pause_on_battery);
    root.insert("monitor", cfg.monitor);
    root.insert("enable_disk_cache", cfg.enable_disk_cache);
    root.insert("enable_head_tracking", cfg.enable_head_tracking);
    root.insert("enable_desktop_click", cfg.enable_desktop_click);
    if (!cfg.cache_dir.empty()) {
        root.insert("cache_dir", cfg.cache_dir.generic_string());
    }

    if (cfg.camera_override.has_value()) {
        toml::table cam_tbl;
        toml::array origin_arr;
        origin_arr.push_back(static_cast<double>(cfg.camera_override->origin.x));
        origin_arr.push_back(static_cast<double>(cfg.camera_override->origin.y));
        origin_arr.push_back(static_cast<double>(cfg.camera_override->origin.z));
        cam_tbl.insert("origin", std::move(origin_arr));

        toml::array angles_arr;
        angles_arr.push_back(static_cast<double>(cfg.camera_override->angles.x));
        angles_arr.push_back(static_cast<double>(cfg.camera_override->angles.y));
        angles_arr.push_back(static_cast<double>(cfg.camera_override->angles.z));
        cam_tbl.insert("angles", std::move(angles_arr));

        cam_tbl.insert("fov", static_cast<double>(cfg.camera_override->fov));
        root.insert("camera_override", std::move(cam_tbl));
    }

    std::ostringstream ss;
    ss << "# Source Live Wallpaper Engine configuration\n\n";
    ss << root << "\n";
    return ss.str();
}

VoidResult save_config_file(const std::filesystem::path& path, const Config& cfg) {
    std::error_code ec;
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path(), ec);
        if (ec) {
            return make_error(ErrorCode::IoError, "Unable to create config directory '{}': {}",
                              path.parent_path().string(), ec.message());
        }
    }

    const std::string text = serialize_config(cfg);
    const std::filesystem::path tmp_path = path.string() + ".tmp";
    {
        std::ofstream ofs(tmp_path, std::ios::out | std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            return make_error(ErrorCode::IoError, "Unable to open temp config file for write: {}", tmp_path.string());
        }
        ofs.write(text.data(), static_cast<std::streamsize>(text.size()));
        ofs.flush();
        if (!ofs.good()) {
            ofs.close();
            std::error_code rm_ec;
            std::filesystem::remove(tmp_path, rm_ec);
            return make_error(ErrorCode::IoError, "Failed while writing temp config file: {}", tmp_path.string());
        }
    }

    std::filesystem::rename(tmp_path, path, ec);
    if (ec) {
        // Windows rename may fail if target exists on some filesystems; fall back to copy+remove.
        std::error_code ec2;
        std::filesystem::copy_file(tmp_path, path, std::filesystem::copy_options::overwrite_existing, ec2);
        std::filesystem::remove(tmp_path, ec);
        if (ec2) {
            return make_error(ErrorCode::IoError, "Unable to commit config file '{}': {}", path.string(),
                              ec2.message());
        }
    }
    return {};
}

} // namespace slw
