#pragma once

#include <expected>
#include <format>
#include <string>
#include <string_view>

namespace slw {

enum class ErrorCode {
    IoError,
    InvalidFormat,
    OutOfBounds,
    UnsupportedFeature,
    ConfigError,
    RhiError,
    DeviceLost,
    SurfaceLost,
    HostError,
    Cancelled,
    Internal,
};

struct Error {
    ErrorCode code = ErrorCode::Internal;
    std::string message;
};

template <typename T>
using Result = std::expected<T, Error>;

using VoidResult = std::expected<void, Error>;

constexpr std::string_view ErrorCodeName(ErrorCode code) noexcept {
    switch (code) {
    case ErrorCode::IoError:            return "IoError";
    case ErrorCode::InvalidFormat:      return "InvalidFormat";
    case ErrorCode::OutOfBounds:        return "OutOfBounds";
    case ErrorCode::UnsupportedFeature: return "UnsupportedFeature";
    case ErrorCode::ConfigError:        return "ConfigError";
    case ErrorCode::RhiError:           return "RhiError";
    case ErrorCode::DeviceLost:         return "DeviceLost";
    case ErrorCode::SurfaceLost:        return "SurfaceLost";
    case ErrorCode::HostError:          return "HostError";
    case ErrorCode::Cancelled:          return "Cancelled";
    case ErrorCode::Internal:           return "Internal";
    }
    return "Unknown";
}

inline std::unexpected<Error> MakeError(ErrorCode code, std::string message) {
    return std::unexpected<Error>(Error{ code, std::move(message) });
}

template <typename... Args>
inline std::unexpected<Error> MakeError(
    ErrorCode code,
    std::format_string<Args...> fmt,
    Args&&... args) {
    return std::unexpected<Error>(
        Error{ code, std::format(fmt, std::forward<Args>(args)...) });
}

} // namespace slw
