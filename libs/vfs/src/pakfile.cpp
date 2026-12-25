#include "slw/vfs/pakfile.hpp"
#include "slw/core/binary_reader.hpp"
#include "slw/vfs/lzma.hpp"
#include "slw/vfs/vfs.hpp"

#ifndef MINIZ_NO_ZLIB_COMPATIBLE_NAMES
#define MINIZ_NO_ZLIB_COMPATIBLE_NAMES
#endif
#include <miniz.h>

namespace slw::vfs {

namespace {

constexpr uint16_t k_zip_method_stored = 0;
constexpr uint16_t k_zip_method_deflate = 8;
constexpr uint16_t k_zip_method_lzma = 14;
constexpr size_t k_zip_local_header_fixed_size = 30;
constexpr uint32_t k_zip_local_header_sig = 0x04034B50u;
constexpr size_t k_max_pakfile_entry_bytes = 256ull * 1024ull * 1024ull;

} // namespace

struct PakfileArchive::ZipState {
    mz_zip_archive archive{};
    bool initialized = false;

    ~ZipState() {
        if (initialized) {
            mz_zip_reader_end(&archive);
        }
    }
};

PakfileArchive::PakfileArchive() : m_zip(std::make_unique<ZipState>()) {}
PakfileArchive::~PakfileArchive() = default;

VoidResult PakfileArchive::init_from_span(std::span<const std::byte> view) {
    m_view = view;
    if (m_view.empty()) {
        return make_error(ErrorCode::InvalidFormat, "Empty ZIP pakfile");
    }

    mz_zip_zero_struct(&m_zip->archive);
    if (!mz_zip_reader_init_mem(&m_zip->archive, m_view.data(), m_view.size(), 0)) {
        return make_error(ErrorCode::InvalidFormat, "Invalid ZIP archive in BSP pakfile");
    }
    m_zip->initialized = true;

    const mz_uint num_files = mz_zip_reader_get_num_files(&m_zip->archive);
    m_entries.reserve(num_files);

    for (mz_uint i = 0; i < num_files; ++i) {
        mz_zip_archive_file_stat stat{};
        if (!mz_zip_reader_file_stat(&m_zip->archive, i, &stat)) {
            continue;
        }
        if (stat.m_is_directory || stat.m_is_encrypted) {
            continue;
        }

        auto norm = normalize_virtual_path(stat.m_filename);
        if (!norm) {
            return make_error(ErrorCode::InvalidFormat, "Unsafe path inside ZIP pakfile: '{}'", stat.m_filename);
        }

        EntryMeta meta{};
        meta.zip_index = static_cast<uint32_t>(i);
        meta.method = static_cast<uint16_t>(stat.m_method);
        meta.crc32 = static_cast<uint32_t>(stat.m_crc32);
        meta.comp_size = static_cast<uint64_t>(stat.m_comp_size);
        meta.uncomp_size = static_cast<uint64_t>(stat.m_uncomp_size);
        meta.local_header_offset = static_cast<uint64_t>(stat.m_local_header_ofs);

        m_entries.insert_or_assign(std::move(*norm), meta);
    }

    return {};
}

Result<std::unique_ptr<PakfileArchive>> PakfileArchive::open_from_memory(std::vector<std::byte> zip_bytes) {
    auto pak = std::make_unique<PakfileArchive>();
    pak->m_owned_bytes = std::move(zip_bytes);
    if (auto res = pak->init_from_span(pak->m_owned_bytes); !res) {
        return std::unexpected(res.error());
    }
    return pak;
}

Result<std::unique_ptr<PakfileArchive>> PakfileArchive::open_non_owning(std::span<const std::byte> zip_bytes) {
    auto pak = std::make_unique<PakfileArchive>();
    if (auto res = pak->init_from_span(zip_bytes); !res) {
        return std::unexpected(res.error());
    }
    return pak;
}

bool PakfileArchive::contains(std::string_view normalized_path) const noexcept {
    return m_entries.find(normalized_path) != m_entries.end();
}

Result<std::vector<std::byte>> PakfileArchive::read_method14(std::string_view normalized_path,
                                                             const EntryMeta& meta) const {

    if (meta.uncomp_size > k_max_pakfile_entry_bytes) {
        return make_error(ErrorCode::OutOfBounds, "Pakfile LZMA entry '{}' exceeds max size ({} bytes)",
                          normalized_path, meta.uncomp_size);
    }

    // Parse local file header directly from m_view with strict bounds checks to extract raw Method 14 stream.
    if (meta.local_header_offset > m_view.size() ||
        !util::has_range(m_view, static_cast<size_t>(meta.local_header_offset), k_zip_local_header_fixed_size)) {
        return make_error(ErrorCode::OutOfBounds, "ZIP local header out of bounds for '{}'", normalized_path);
    }

    const size_t lfh_ofs = static_cast<size_t>(meta.local_header_offset);
    if (util::read_u32_le(m_view, lfh_ofs) != k_zip_local_header_sig) {
        return make_error(ErrorCode::InvalidFormat, "Invalid ZIP local header signature for '{}'", normalized_path);
    }

    const uint16_t name_len = util::read_u16_le(m_view, lfh_ofs + 26);
    const uint16_t extra_len = util::read_u16_le(m_view, lfh_ofs + 28);
    const size_t header_total =
        k_zip_local_header_fixed_size + static_cast<size_t>(name_len) + static_cast<size_t>(extra_len);
    if (header_total > m_view.size() - lfh_ofs) {
        return make_error(ErrorCode::OutOfBounds, "ZIP local header name/extra out of bounds for '{}'",
                          normalized_path);
    }

    const size_t data_ofs = lfh_ofs + header_total;
    if (meta.comp_size > m_view.size() - data_ofs) {
        return make_error(ErrorCode::OutOfBounds, "ZIP Method 14 payload out of bounds for '{}'", normalized_path);
    }

    const std::span<const std::byte> raw_payload = m_view.subspan(data_ofs, static_cast<size_t>(meta.comp_size));
    auto decompressed = decompress_zip_method14(raw_payload, meta.uncomp_size, k_max_pakfile_entry_bytes);
    if (!decompressed) {
        return std::unexpected(decompressed.error());
    }

    const mz_ulong computed_crc =
        decompressed->empty() ? MZ_CRC32_INIT
                              : mz_crc32(MZ_CRC32_INIT, reinterpret_cast<const unsigned char*>(decompressed->data()),
                                         decompressed->size());
    if (static_cast<uint32_t>(computed_crc) != meta.crc32) {
        return make_error(ErrorCode::InvalidFormat,
                          "Pakfile LZMA CRC32 mismatch for '{}': got 0x{:08X}, expected 0x{:08X}", normalized_path,
                          static_cast<uint32_t>(computed_crc), meta.crc32);
    }

    return decompressed;
}

Result<std::vector<std::byte>> PakfileArchive::read_file(std::string_view normalized_path) const {
    auto it = m_entries.find(normalized_path);
    if (it == m_entries.end()) {
        return make_error(ErrorCode::IoError, "File not found in pakfile: {}", normalized_path);
    }

    const EntryMeta& meta = it->second;
    if (meta.uncomp_size > k_max_pakfile_entry_bytes) {
        return make_error(ErrorCode::OutOfBounds, "Pakfile entry '{}' exceeds max size ({} bytes)", normalized_path,
                          meta.uncomp_size);
    }

    if (meta.method == k_zip_method_lzma) {
        return read_method14(normalized_path, meta);
    }

    if (meta.method != k_zip_method_stored && meta.method != k_zip_method_deflate) {
        return make_error(ErrorCode::UnsupportedFeature, "Unsupported ZIP compression method {} for '{}'", meta.method,
                          normalized_path);
    }

    std::vector<std::byte> out(static_cast<size_t>(meta.uncomp_size));
    if (meta.uncomp_size == 0) {
        return out;
    }

    std::scoped_lock lock(m_zip_mutex);
    if (!mz_zip_reader_extract_to_mem(&m_zip->archive, meta.zip_index, out.data(), out.size(), 0)) {
        return make_error(ErrorCode::InvalidFormat, "miniz extraction failed for '{}'", normalized_path);
    }

    return out;
}

void PakfileArchive::for_each_file(const std::function<void(std::string_view)>& callback) const {
    for (const auto& [path, _] : m_entries) {
        callback(path);
    }
}

} // namespace slw::vfs
