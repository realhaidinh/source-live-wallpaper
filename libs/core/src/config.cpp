#include "slw/core/config.hpp"

#ifndef TOML_EXCEPTIONS
#define TOML_EXCEPTIONS 0
#endif
#include <toml++/toml.hpp>

#include <fstream>
#include <sstream>

namespace slw {

namespace {

Result<glm::vec3> ParseVec3(const toml::array* arr, std::string_view fieldName) {
    if (!arr || arr->size() != 3) {
        return MakeError(ErrorCode::ConfigError, "Field '{}' must be an array of 3 numbers", fieldName);
    }
    glm::vec3 out{};
    for (size_t i = 0; i < 3; ++i) {
        auto v = (*arr)[i].value<double>();
        if (!v.has_value()) {
            return MakeError(ErrorCode::ConfigError, "Field '{}[{}]' must be numeric", fieldName, i);
        }
        out[static_cast<glm::length_t>(i)] = static_cast<float>(*v);
    }
    return out;
}

} // namespace

Result<Config> ParseConfig(std::string_view tomlText) {
    toml::parse_result parsed = toml::parse(tomlText);
    if (!parsed) {
        return MakeError(ErrorCode::ConfigError, "TOML parse error: {}", parsed.error().description());
    }

    const toml::table& tbl = parsed.table();
    Config cfg{};

    if (auto gameDir = tbl["game_dir"].value<std::string_view>()) {
        cfg.gameDir = std::filesystem::path(*gameDir);
    }

    if (auto map = tbl["map"].value<std::string_view>()) {
        if (map->empty()) {
            return MakeError(ErrorCode::ConfigError, "'map' cannot be empty");
        }
        cfg.map = std::string(*map);
    }

    if (auto fps = tbl["fps_cap"].value<int64_t>()) {
        if (*fps != 30 && *fps != 60) {
            return MakeError(ErrorCode::ConfigError, "'fps_cap' must be 30 or 60 (got {})", *fps);
        }
        cfg.fpsCap = static_cast<uint32_t>(*fps);
    }

    if (auto exp = tbl["exposure"].value<double>()) {
        if (*exp <= 0.0 || *exp > 32.0) {
            return MakeError(ErrorCode::ConfigError, "'exposure' must be in (0, 32]");
        }
        cfg.exposure = static_cast<float>(*exp);
    }

    if (auto pob = tbl["pause_on_battery"].value<bool>()) {
        cfg.pauseOnBattery = *pob;
    }

    if (auto mon = tbl["monitor"].value<std::string_view>()) {
        cfg.monitor = std::string(*mon);
    }

    if (auto cacheEnabled = tbl["enable_disk_cache"].value<bool>()) {
        cfg.enableDiskCache = *cacheEnabled;
    }

    if (auto cacheDir = tbl["cache_dir"].value<std::string_view>()) {
        cfg.cacheDir = std::filesystem::path(*cacheDir);
    }

    if (const toml::table* camTbl = tbl["camera_override"].as_table()) {
        CameraOverride cam{};
        auto origin = ParseVec3((*camTbl)["origin"].as_array(), "camera_override.origin");
        if (!origin) return std::unexpected(origin.error());
        cam.origin = *origin;

        auto angles = ParseVec3((*camTbl)["angles"].as_array(), "camera_override.angles");
        if (!angles) return std::unexpected(angles.error());
        cam.angles = *angles;

        if (auto fov = (*camTbl)["fov"].value<double>()) {
            if (*fov < 20.0 || *fov > 130.0) {
                return MakeError(ErrorCode::ConfigError, "'camera_override.fov' must be in [20, 130]");
            }
            cam.fov = static_cast<float>(*fov);
        }
        cfg.cameraOverride = cam;
    }

    return cfg;
}

Result<Config> LoadConfigFile(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::in | std::ios::binary);
    if (!ifs.is_open()) {
        return MakeError(ErrorCode::IoError, "Unable to open config file: {}", path.string());
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();
    return ParseConfig(ss.str());
}

std::string SerializeConfig(const Config& cfg) {
    toml::table root;
    root.insert("game_dir", cfg.gameDir.generic_string());
    root.insert("map", cfg.map);
    root.insert("fps_cap", static_cast<int64_t>(cfg.fpsCap == 60 ? 60 : 30));
    root.insert("exposure", static_cast<double>(cfg.exposure));
    root.insert("pause_on_battery", cfg.pauseOnBattery);
    root.insert("monitor", cfg.monitor);
    root.insert("enable_disk_cache", cfg.enableDiskCache);
    if (!cfg.cacheDir.empty()) {
        root.insert("cache_dir", cfg.cacheDir.generic_string());
    }

    if (cfg.cameraOverride.has_value()) {
        toml::table camTbl;
        toml::array originArr;
        originArr.push_back(static_cast<double>(cfg.cameraOverride->origin.x));
        originArr.push_back(static_cast<double>(cfg.cameraOverride->origin.y));
        originArr.push_back(static_cast<double>(cfg.cameraOverride->origin.z));
        camTbl.insert("origin", std::move(originArr));

        toml::array anglesArr;
        anglesArr.push_back(static_cast<double>(cfg.cameraOverride->angles.x));
        anglesArr.push_back(static_cast<double>(cfg.cameraOverride->angles.y));
        anglesArr.push_back(static_cast<double>(cfg.cameraOverride->angles.z));
        camTbl.insert("angles", std::move(anglesArr));

        camTbl.insert("fov", static_cast<double>(cfg.cameraOverride->fov));
        root.insert("camera_override", std::move(camTbl));
    }

    std::ostringstream ss;
    ss << "# Source Live Wallpaper Engine configuration\n\n";
    ss << root << "\n";
    return ss.str();
}

VoidResult SaveConfigFile(const std::filesystem::path& path, const Config& cfg) {
    std::error_code ec;
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path(), ec);
        if (ec) {
            return MakeError(ErrorCode::IoError, "Unable to create config directory '{}': {}",
                             path.parent_path().string(), ec.message());
        }
    }

    const std::string text = SerializeConfig(cfg);
    const std::filesystem::path tmpPath = path.string() + ".tmp";
    {
        std::ofstream ofs(tmpPath, std::ios::out | std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            return MakeError(ErrorCode::IoError, "Unable to open temp config file for write: {}", tmpPath.string());
        }
        ofs.write(text.data(), static_cast<std::streamsize>(text.size()));
        ofs.flush();
        if (!ofs.good()) {
            return MakeError(ErrorCode::IoError, "Failed while writing temp config file: {}", tmpPath.string());
        }
    }

    std::filesystem::rename(tmpPath, path, ec);
    if (ec) {
        // Windows rename may fail if target exists on some filesystems; fall back to copy+remove.
        std::error_code ec2;
        std::filesystem::copy_file(tmpPath, path, std::filesystem::copy_options::overwrite_existing, ec2);
        std::filesystem::remove(tmpPath, ec);
        if (ec2) {
            return MakeError(ErrorCode::IoError, "Unable to commit config file '{}': {}", path.string(), ec2.message());
        }
    }
    return {};
}

} // namespace slw
