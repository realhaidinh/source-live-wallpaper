#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <span>
#include <string>
#include <type_traits>
#include <vector>

namespace slw::util {

[[nodiscard]] constexpr bool has_range(size_t total_size, size_t offset, size_t length) noexcept {
    return offset <= total_size && length <= total_size - offset;
}

[[nodiscard]] constexpr bool has_range(std::span<const std::byte> data, size_t offset, size_t length) noexcept {
    return has_range(data.size(), offset, length);
}

[[nodiscard]] constexpr bool has_array_range(size_t total_size, size_t offset, size_t count, size_t stride) noexcept {
    if (offset > total_size) return false;
    if (count == 0) return true;
    if (stride == 0) return false;
    return count <= (total_size - offset) / stride;
}

[[nodiscard]] constexpr bool has_array_range(std::span<const std::byte> data, size_t offset, size_t count,
                                             size_t stride) noexcept {
    return has_array_range(data.size(), offset, count, stride);
}

// Endian-independent unsigned little-endian readers (caller must validate bounds).
[[nodiscard]] constexpr uint16_t read_u16_le(std::span<const std::byte> data, size_t offset) noexcept {
    return static_cast<uint16_t>(static_cast<uint16_t>(std::to_integer<uint8_t>(data[offset])) |
                                 (static_cast<uint16_t>(std::to_integer<uint8_t>(data[offset + 1])) << 8u));
}

[[nodiscard]] constexpr uint32_t read_u32_le(std::span<const std::byte> data, size_t offset) noexcept {
    return static_cast<uint32_t>(std::to_integer<uint8_t>(data[offset])) |
           (static_cast<uint32_t>(std::to_integer<uint8_t>(data[offset + 1])) << 8u) |
           (static_cast<uint32_t>(std::to_integer<uint8_t>(data[offset + 2])) << 16u) |
           (static_cast<uint32_t>(std::to_integer<uint8_t>(data[offset + 3])) << 24u);
}

// Fast unchecked POD reader for pre-validated little-endian buffers.
template <typename T>
[[nodiscard]] inline T read_le(std::span<const std::byte> data, size_t offset) noexcept {
    static_assert(std::is_trivially_copyable_v<T>);
    T val{};
    std::memcpy(&val, data.data() + offset, sizeof(T));
    return val;
}

// Overflow-safe checked POD reader that advances offset on success.
template <typename T>
[[nodiscard]] inline bool read_le_checked(std::span<const std::byte> data, size_t& offset, T& out) noexcept {
    static_assert(std::is_trivially_copyable_v<T>);
    if (!has_range(data.size(), offset, sizeof(T))) {
        return false;
    }
    std::memcpy(&out, data.data() + offset, sizeof(T));
    offset += sizeof(T);
    return true;
}

// Copies a NUL-terminated (or max_len-bounded) C string starting at offset.
[[nodiscard]] inline std::string read_cstr_bounded(std::span<const std::byte> data, size_t offset,
                                                   size_t max_len = 260) {
    if (offset >= data.size()) {
        return {};
    }
    const size_t avail = std::min(max_len, data.size() - offset);
    const char* ptr = reinterpret_cast<const char*>(data.data() + offset);
    const size_t len = ::strnlen(ptr, avail);
    return std::string(ptr, len);
}

class BinaryWriter {
public:
    explicit BinaryWriter(size_t initial_reserve = 0) {
        if (initial_reserve > 0) {
            m_buf.reserve(initial_reserve);
        }
    }

    void reserve(size_t bytes) { m_buf.reserve(bytes); }

    void write_bytes(const void* src, size_t size) {
        if (size == 0) return;
        const size_t pos = m_buf.size();
        m_buf.resize(pos + size);
        std::memcpy(m_buf.data() + pos, src, size);
    }

    template <typename T>
    void write_pod(const T& value) {
        static_assert(std::is_trivially_copyable_v<T>);
        write_bytes(&value, sizeof(T));
    }

    void write_bool(bool value) {
        const uint8_t b = value ? 1u : 0u;
        write_pod(b);
    }

    void write_string(const std::string& str) {
        const uint32_t len = static_cast<uint32_t>(str.size());
        write_pod(len);
        if (len > 0) {
            write_bytes(str.data(), len);
        }
    }

    template <typename T>
    void write_pod_vector(const std::vector<T>& vec) {
        static_assert(std::is_trivially_copyable_v<T>);
        const uint32_t count = static_cast<uint32_t>(vec.size());
        write_pod(count);
        if (count > 0) {
            write_bytes(vec.data(), static_cast<size_t>(count) * sizeof(T));
        }
    }

    template <typename T>
    void write_optional_pod(const std::optional<T>& opt) {
        static_assert(std::is_trivially_copyable_v<T>);
        write_bool(opt.has_value());
        if (opt.has_value()) {
            write_pod(*opt);
        }
    }

    [[nodiscard]] size_t size() const noexcept { return m_buf.size(); }
    [[nodiscard]] const std::vector<std::byte>& bytes() const noexcept { return m_buf; }
    [[nodiscard]] std::vector<std::byte> take_bytes() noexcept { return std::move(m_buf); }

private:
    std::vector<std::byte> m_buf;
};

class BinaryReader {
public:
    static constexpr uint32_t k_default_max_string_bytes = 1u * 1024u * 1024u;
    static constexpr uint32_t k_default_max_vector_elements = 32u * 1024u * 1024u;

    explicit BinaryReader(std::span<const std::byte> data) noexcept : m_data(data) {}

    [[nodiscard]] size_t position() const noexcept { return m_pos; }
    [[nodiscard]] size_t remaining() const noexcept { return m_data.size() - m_pos; }
    [[nodiscard]] bool at_end() const noexcept { return m_pos == m_data.size(); }

    [[nodiscard]] bool read_bytes(void* dst, size_t size) noexcept {
        if (!has_range(m_data.size(), m_pos, size)) return false;
        if (size > 0) {
            std::memcpy(dst, m_data.data() + m_pos, size);
            m_pos += size;
        }
        return true;
    }

    template <typename T>
    [[nodiscard]] bool read_pod(T& out) noexcept {
        static_assert(std::is_trivially_copyable_v<T>);
        return read_bytes(&out, sizeof(T));
    }

    [[nodiscard]] bool read_bool(bool& out) noexcept {
        uint8_t b = 0;
        if (!read_pod(b)) return false;
        if (b > 1u) return false;
        out = (b != 0u);
        return true;
    }

    [[nodiscard]] bool read_string(std::string& out, uint32_t max_bytes = k_default_max_string_bytes) {
        const size_t saved_pos = m_pos;
        uint32_t len = 0;
        if (!read_pod(len)) return false;
        if (len > max_bytes || !has_range(m_data.size(), m_pos, len)) {
            m_pos = saved_pos;
            return false;
        }
        out.resize(len);
        if (len > 0) {
            std::memcpy(out.data(), m_data.data() + m_pos, len);
            m_pos += len;
        }
        return true;
    }

    template <typename T>
    [[nodiscard]] bool read_pod_vector(std::vector<T>& out, uint32_t max_elements = k_default_max_vector_elements) {
        static_assert(std::is_trivially_copyable_v<T>);
        const size_t saved_pos = m_pos;
        uint32_t count = 0;
        if (!read_pod(count)) return false;
        if (count > max_elements || !has_array_range(m_data.size(), m_pos, count, sizeof(T))) {
            m_pos = saved_pos;
            return false;
        }
        const size_t total_bytes = static_cast<size_t>(count) * sizeof(T);
        out.resize(count);
        if (total_bytes > 0) {
            std::memcpy(out.data(), m_data.data() + m_pos, total_bytes);
            m_pos += total_bytes;
        }
        return true;
    }

    template <typename T>
    [[nodiscard]] bool read_optional_pod(std::optional<T>& out) noexcept {
        static_assert(std::is_trivially_copyable_v<T>);
        const size_t saved_pos = m_pos;
        bool has_val = false;
        if (!read_bool(has_val)) return false;
        if (!has_val) {
            out.reset();
            return true;
        }
        T val{};
        if (!read_pod(val)) {
            m_pos = saved_pos;
            return false;
        }
        out = val;
        return true;
    }

private:
    std::span<const std::byte> m_data;
    size_t m_pos = 0;
};

} // namespace slw::util
