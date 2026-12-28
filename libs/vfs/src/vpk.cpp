#include "slw/vfs/vpk.hpp"
#include "slw/core/binary_reader.hpp"
#include "slw/core/crc32.hpp"
#include "slw/core/string_util.hpp"
#include "slw/vfs/async_io.hpp"
#include "slw/vfs/vfs.hpp"

#include <cstring>
#include <format>
#include <fstream>

namespace slw::vfs {

namespace {

constexpr size_t k_vpk_header_v1_size = 12;
constexpr size_t k_vpk_header_v2_size = 28;
constexpr size_t k_vpk_entry_meta_size = 18; // u32 crc + u16 preload + u16 archIdx + u32 ofs + u32 len + u16 term
constexpr size_t k_max_vpk_tree_size = 128ull * 1024ull * 1024ull;
constexpr size_t k_max_vpk_file_size = 256ull * 1024ull * 1024ull;

Result<std::string_view> read_c_string(std::span<const std::byte> s, size_t& pos) {
    if (pos >= s.size()) {
        return make_error(ErrorCode::OutOfBounds, "Unexpected EOF while reading VPK string at offset {}", pos);
    }
    const size_t start = pos;
    while (pos < s.size() && s[pos] != std::byte{ 0 }) {
        ++pos;
    }
    if (pos >= s.size()) {
        return make_error(ErrorCode::InvalidFormat, "Unterminated VPK string starting at offset {}", start);
    }
    const size_t len = pos - start;
    ++pos; // consume null terminator
    return std::string_view(reinterpret_cast<const char*>(s.data() + start), len);
}

std::filesystem::path compute_chunk_base_path(const std::filesystem::path& dir_vpk_path) {
    if (dir_vpk_path.empty()) {
        return {};
    }
    std::string stem = dir_vpk_path.stem().string();
    const std::string lower_stem = util::to_lower_ascii(stem);
    if (lower_stem.ends_with("_dir") && stem.size() > 4) {
        stem.resize(stem.size() - 4);
    }
    return dir_vpk_path.parent_path() / stem;
}

} // namespace

VoidResult VpkArchive::parse_tree(std::span<const std::byte> tree_bytes) {
    size_t pos = 0;

    while (true) {
        auto ext_res = read_c_string(tree_bytes, pos);
        if (!ext_res) return std::unexpected(ext_res.error());
        const std::string_view ext = *ext_res;
        if (ext.empty()) {
            break; // End of VPK directory tree
        }

        while (true) {
            auto dir_res = read_c_string(tree_bytes, pos);
            if (!dir_res) return std::unexpected(dir_res.error());
            const std::string_view dir = *dir_res;
            if (dir.empty()) {
                break; // End of paths for this extension
            }

            while (true) {
                auto name_res = read_c_string(tree_bytes, pos);
                if (!name_res) return std::unexpected(name_res.error());
                const std::string_view name = *name_res;
                if (name.empty()) {
                    break; // End of files in this directory
                }

                if (k_vpk_entry_meta_size > tree_bytes.size() - pos) {
                    return make_error(ErrorCode::OutOfBounds, "VPK entry metadata truncated at offset {}", pos);
                }

                VpkEntry entry{};
                entry.crc32 = util::read_u32_le(tree_bytes, pos + 0);
                entry.preload_bytes = util::read_u16_le(tree_bytes, pos + 4);
                entry.archive_index = util::read_u16_le(tree_bytes, pos + 6);
                entry.entry_offset = util::read_u32_le(tree_bytes, pos + 8);
                entry.entry_length = util::read_u32_le(tree_bytes, pos + 12);
                const uint16_t terminator = util::read_u16_le(tree_bytes, pos + 16);
                pos += k_vpk_entry_meta_size;

                if (terminator != 0xFFFFu) {
                    return make_error(ErrorCode::InvalidFormat,
                                      "Invalid VPK entry terminator 0x{:04X} (expected 0xFFFF)", terminator);
                }

                if (entry.preload_bytes > tree_bytes.size() - pos) {
                    return make_error(ErrorCode::OutOfBounds, "VPK preload bytes ({}) exceed directory tree bounds",
                                      entry.preload_bytes);
                }
                entry.preload_offset_in_tree = pos;
                pos += entry.preload_bytes;

                // Assemble raw path: VPK uses a single space " " to indicate empty directory or extension.
                std::string raw_path;
                const bool has_dir = (dir != " ");
                const bool has_ext = (ext != " ");
                raw_path.reserve((has_dir ? dir.size() + 1u : 0u) + name.size() + (has_ext ? ext.size() + 1u : 0u));
                if (has_dir) {
                    raw_path.append(dir);
                    raw_path.push_back('/');
                }
                raw_path.append(name);
                if (has_ext) {
                    raw_path.push_back('.');
                    raw_path.append(ext);
                }

                auto norm_path = normalize_virtual_path(raw_path);
                if (!norm_path) {
                    // Rejecting traversal in untrusted VPK is safer; return error.
                    return make_error(ErrorCode::InvalidFormat, "Unsafe virtual path inside VPK: '{}' ({})", raw_path,
                                      norm_path.error().message);
                }

                m_entries.insert_or_assign(std::move(*norm_path), entry);
            }
        }
    }

    return {};
}

Result<std::unique_ptr<VpkArchive>> VpkArchive::open(const std::filesystem::path& dir_vpk_path) {
    std::ifstream ifs(dir_vpk_path, std::ios::in | std::ios::binary);
    if (!ifs.is_open()) {
        return make_error(ErrorCode::IoError, "Unable to open VPK file: {}", dir_vpk_path.string());
    }

    ifs.seekg(0, std::ios::end);
    const std::streamoff file_size_off = ifs.tellg();
    if (file_size_off < static_cast<std::streamoff>(k_vpk_header_v1_size)) {
        return make_error(ErrorCode::OutOfBounds, "VPK file too small: {}", dir_vpk_path.string());
    }
    const uint64_t file_size = static_cast<uint64_t>(file_size_off);
    ifs.seekg(0, std::ios::beg);

    std::byte header_buf[k_vpk_header_v2_size]{};
    ifs.read(reinterpret_cast<char*>(header_buf), k_vpk_header_v1_size);
    if (!ifs) {
        return make_error(ErrorCode::IoError, "Failed to read VPK header: {}", dir_vpk_path.string());
    }

    const std::span<const std::byte> hdr_span(header_buf, k_vpk_header_v1_size);
    const uint32_t signature = util::read_u32_le(hdr_span, 0);
    const uint32_t version = util::read_u32_le(hdr_span, 4);
    const uint32_t tree_size = util::read_u32_le(hdr_span, 8);

    if (signature != k_signature) {
        return make_error(ErrorCode::InvalidFormat, "Invalid VPK signature 0x{:08X}", signature);
    }

    size_t header_size = 0;
    if (version == 1) {
        header_size = k_vpk_header_v1_size;
    } else if (version == 2) {
        header_size = k_vpk_header_v2_size;
        if (file_size < k_vpk_header_v2_size) {
            return make_error(ErrorCode::OutOfBounds, "VPK v2 file smaller than 28-byte header");
        }
        ifs.read(reinterpret_cast<char*>(header_buf + k_vpk_header_v1_size),
                 k_vpk_header_v2_size - k_vpk_header_v1_size);
        if (!ifs) {
            return make_error(ErrorCode::IoError, "Failed to read VPK v2 extended header");
        }
    } else {
        return make_error(ErrorCode::UnsupportedFeature, "Unsupported VPK version {}", version);
    }

    if (tree_size > k_max_vpk_tree_size || static_cast<uint64_t>(tree_size) > file_size - header_size) {
        return make_error(ErrorCode::OutOfBounds, "VPK tree size {} exceeds file bounds", tree_size);
    }

    auto archive = std::make_unique<VpkArchive>();
    archive->m_version = version;
    archive->m_dir_vpk_path = dir_vpk_path;
    archive->m_chunk_base_path = compute_chunk_base_path(dir_vpk_path);
    archive->m_embedded_data_offset = static_cast<uint64_t>(header_size) + static_cast<uint64_t>(tree_size);
    archive->m_tree_buffer.resize(tree_size);

    if (tree_size > 0) {
        ifs.read(reinterpret_cast<char*>(archive->m_tree_buffer.data()), static_cast<std::streamsize>(tree_size));
        if (!ifs) {
            return make_error(ErrorCode::IoError, "Failed to read VPK directory tree");
        }
    }

    if (auto res = archive->parse_tree(archive->m_tree_buffer); !res) {
        return std::unexpected(res.error());
    }

    return archive;
}

Result<std::unique_ptr<VpkArchive>> VpkArchive::parse_from_memory(std::span<const std::byte> bytes,
                                                                  std::filesystem::path dir_vpk_path) {

    if (bytes.size() < k_vpk_header_v1_size) {
        return make_error(ErrorCode::OutOfBounds, "VPK buffer smaller than 12-byte header");
    }

    const uint32_t signature = util::read_u32_le(bytes, 0);
    const uint32_t version = util::read_u32_le(bytes, 4);
    const uint32_t tree_size = util::read_u32_le(bytes, 8);

    if (signature != k_signature) {
        return make_error(ErrorCode::InvalidFormat, "Invalid VPK signature 0x{:08X}", signature);
    }

    size_t header_size = 0;
    if (version == 1) {
        header_size = k_vpk_header_v1_size;
    } else if (version == 2) {
        header_size = k_vpk_header_v2_size;
        if (bytes.size() < k_vpk_header_v2_size) {
            return make_error(ErrorCode::OutOfBounds, "VPK v2 buffer smaller than 28-byte header");
        }
    } else {
        return make_error(ErrorCode::UnsupportedFeature, "Unsupported VPK version {}", version);
    }

    if (tree_size > k_max_vpk_tree_size || static_cast<size_t>(tree_size) > bytes.size() - header_size) {
        return make_error(ErrorCode::OutOfBounds, "VPK tree size {} exceeds buffer bounds", tree_size);
    }

    auto archive = std::make_unique<VpkArchive>();
    archive->m_version = version;
    archive->m_dir_vpk_path = std::move(dir_vpk_path);
    archive->m_chunk_base_path = compute_chunk_base_path(archive->m_dir_vpk_path);
    archive->m_embedded_data_offset = static_cast<uint64_t>(header_size) + static_cast<uint64_t>(tree_size);

    archive->m_tree_buffer.assign(bytes.data() + header_size, bytes.data() + header_size + tree_size);
    archive->m_in_memory_full.assign(bytes.begin(), bytes.end());

    if (auto res = archive->parse_tree(archive->m_tree_buffer); !res) {
        return std::unexpected(res.error());
    }

    return archive;
}

bool VpkArchive::contains(std::string_view normalized_path) const noexcept {
    return m_entries.find(normalized_path) != m_entries.end();
}

std::filesystem::path VpkArchive::resolve_chunk_path(uint16_t archive_index) const {
    return std::filesystem::path(std::format("{}_{:03d}.vpk", m_chunk_base_path.string(), archive_index));
}

Result<std::shared_ptr<IPositionalFile>> VpkArchive::get_or_open_chunk_file(uint16_t archive_index) const {
    constexpr size_t k_max_cached_streams = 32u;
    std::scoped_lock lock(m_streams_mutex);
    auto it = m_streams.find(archive_index);
    if (it != m_streams.end()) {
        return it->second;
    }
    const auto path = archive_index == k_embedded_archive_index ? m_dir_vpk_path : resolve_chunk_path(archive_index);
    auto opened = default_async_io_backend().open_positional(path);
    if (!opened) {
        return std::unexpected(opened.error());
    }
    if (m_streams.size() < k_max_cached_streams) {
        m_streams.emplace(archive_index, *opened);
    }
    return *opened;
}

VoidResult VpkArchive::read_archive_bytes(uint16_t archive_index, uint64_t offset,
                                          std::span<std::byte> destination) const {
    auto stream = get_or_open_chunk_file(archive_index);
    if (!stream) {
        return std::unexpected(stream.error());
    }
    return (*stream)->read_at(offset, destination);
}

Result<VpkReadPlan> VpkArchive::plan_read(std::string_view normalized_path) const {
    auto it = m_entries.find(normalized_path);
    if (it == m_entries.end()) {
        return make_error(ErrorCode::IoError, "File not found in VPK: {}", normalized_path);
    }

    const VpkEntry& entry = it->second;
    const uint64_t total_size = static_cast<uint64_t>(entry.preload_bytes) + static_cast<uint64_t>(entry.entry_length);
    if (total_size > k_max_vpk_file_size) {
        return make_error(ErrorCode::OutOfBounds, "VPK entry '{}' exceeds max file size ({} bytes)", normalized_path,
                          total_size);
    }

    VpkReadPlan plan{};
    plan.expected_crc32 = entry.crc32;
    plan.total_size = total_size;
    if (entry.preload_bytes > 0) {
        plan.preload_slice =
            std::span<const std::byte>(m_tree_buffer.data() + entry.preload_offset_in_tree, entry.preload_bytes);
    }

    if (entry.entry_length > 0) {
        if (entry.archive_index == k_embedded_archive_index) {
            const uint64_t offset = m_embedded_data_offset + static_cast<uint64_t>(entry.entry_offset);
            if (!m_in_memory_full.empty()) {
                if (offset > m_in_memory_full.size() || entry.entry_length > m_in_memory_full.size() - offset) {
                    return make_error(ErrorCode::OutOfBounds, "VPK embedded entry '{}' out of bounds", normalized_path);
                }
                plan.in_memory_body =
                    std::span<const std::byte>(m_in_memory_full.data() + static_cast<size_t>(offset),
                                               entry.entry_length);
            } else {
                auto file_res = get_or_open_chunk_file(entry.archive_index);
                if (!file_res) return std::unexpected(file_res.error());
                plan.disk_file = std::move(*file_res);
                plan.disk_offset = offset;
                plan.disk_length = entry.entry_length;
            }
        } else {
            if (m_chunk_base_path.empty()) {
                return make_error(ErrorCode::IoError,
                                  "VPK entry '{}' references external archive {} but no disk path is set",
                                  normalized_path, entry.archive_index);
            }
            auto file_res = get_or_open_chunk_file(entry.archive_index);
            if (!file_res) return std::unexpected(file_res.error());
            plan.disk_file = std::move(*file_res);
            plan.disk_offset = entry.entry_offset;
            plan.disk_length = entry.entry_length;
        }
    }

    return plan;
}

Result<std::vector<std::byte>> VpkArchive::read_file(std::string_view normalized_path) const {
    auto it = m_entries.find(normalized_path);
    if (it == m_entries.end()) {
        return make_error(ErrorCode::IoError, "File not found in VPK: {}", normalized_path);
    }

    const VpkEntry& entry = it->second;
    const uint64_t total_size = static_cast<uint64_t>(entry.preload_bytes) + static_cast<uint64_t>(entry.entry_length);
    if (total_size > k_max_vpk_file_size) {
        return make_error(ErrorCode::OutOfBounds, "VPK entry '{}' exceeds max file size ({} bytes)", normalized_path,
                          total_size);
    }

    std::vector<std::byte> out(static_cast<size_t>(total_size));

    if (entry.preload_bytes > 0) {
        std::memcpy(out.data(), m_tree_buffer.data() + entry.preload_offset_in_tree, entry.preload_bytes);
    }

    if (entry.entry_length > 0) {
        if (entry.archive_index == k_embedded_archive_index) {
            const uint64_t offset = m_embedded_data_offset + static_cast<uint64_t>(entry.entry_offset);
            if (!m_in_memory_full.empty()) {
                if (offset > m_in_memory_full.size() || entry.entry_length > m_in_memory_full.size() - offset) {
                    return make_error(ErrorCode::OutOfBounds, "VPK embedded entry '{}' out of bounds", normalized_path);
                }
                std::memcpy(out.data() + entry.preload_bytes, m_in_memory_full.data() + static_cast<size_t>(offset),
                            entry.entry_length);
            } else {
                if (auto r = read_archive_bytes(entry.archive_index, offset,
                                                std::span<std::byte>(out).subspan(entry.preload_bytes));
                    !r)
                    return std::unexpected(r.error());
            }
        } else {
            if (m_chunk_base_path.empty()) {
                return make_error(ErrorCode::IoError,
                                  "VPK entry '{}' references external archive {} but no disk path is set",
                                  normalized_path, entry.archive_index);
            }
            if (auto r = read_archive_bytes(entry.archive_index, entry.entry_offset,
                                            std::span<std::byte>(out).subspan(entry.preload_bytes));
                !r)
                return std::unexpected(r.error());
        }
    }

    if (entry.crc32 != 0 && !out.empty()) {
        const uint32_t computed = util::crc32_ieee(out);
        if (computed != entry.crc32) {
            return make_error(ErrorCode::InvalidFormat, "VPK CRC32 mismatch for '{}': got 0x{:08X}, expected 0x{:08X}",
                              normalized_path, computed, entry.crc32);
        }
    }

    return out;
}

void VpkArchive::for_each_file(const std::function<void(std::string_view)>& callback) const {
    for (const auto& [path, _] : m_entries) {
        callback(path);
    }
}

} // namespace slw::vfs
