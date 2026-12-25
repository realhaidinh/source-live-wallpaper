#pragma once

#include "slw/core/error.hpp"

#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

namespace slw::util {

[[nodiscard]] inline bool file_exists_nothrow(const std::filesystem::path& path) noexcept {
    std::error_code ec;
    return std::filesystem::exists(path, ec) && !ec;
}

[[nodiscard]] inline Result<std::string> read_text_file(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::in | std::ios::binary);
    if (!ifs.is_open()) {
        return make_error(ErrorCode::IoError, "Unable to open file: {}", path.string());
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();
    return ss.str();
}

} // namespace slw::util
