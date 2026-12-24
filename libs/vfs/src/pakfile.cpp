#include "slw/vfs/pakfile.hpp"
#include "slw/vfs/lzma.hpp"
#include "slw/vfs/vfs.hpp"

#include <miniz.h>

#include <cstring>

namespace slw::vfs {

namespace {

constexpr uint16_t kZipMethodStored  = 0;
constexpr uint16_t kZipMethodDeflate = 8;
constexpr uint16_t kZipMethodLzma    = 14;
constexpr size_t kZipLocalHeaderFixedSize = 30;
constexpr uint32_t kZipLocalHeaderSig = 0x04034B50u;
constexpr size_t kMaxPakfileEntryBytes = 256ull * 1024ull * 1024ull;

uint16_t ReadU16LE(std::span<const std::byte> s, size_t offset) noexcept {
    const auto b0 = std::to_integer<uint16_t>(s[offset]);
    const auto b1 = std::to_integer<uint16_t>(s[offset + 1]);
    return static_cast<uint16_t>(b0 | static_cast<uint16_t>(b1 << 8u));
}

uint32_t ReadU32LE(std::span<const std::byte> s, size_t offset) noexcept {
    const auto b0 = std::to_integer<uint32_t>(s[offset]);
    const auto b1 = std::to_integer<uint32_t>(s[offset + 1]);
    const auto b2 = std::to_integer<uint32_t>(s[offset + 2]);
    const auto b3 = std::to_integer<uint32_t>(s[offset + 3]);
    return b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
}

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

VoidResult PakfileArchive::InitFromSpan(std::span<const std::byte> view) {
    m_view = view;
    if (m_view.empty()) {
        return MakeError(ErrorCode::InvalidFormat, "Empty ZIP pakfile");
    }

    mz_zip_zero_struct(&m_zip->archive);
    if (!mz_zip_reader_init_mem(&m_zip->archive, m_view.data(), m_view.size(), 0)) {
        return MakeError(ErrorCode::InvalidFormat, "Invalid ZIP archive in BSP pakfile");
    }
    m_zip->initialized = true;

    const mz_uint numFiles = mz_zip_reader_get_num_files(&m_zip->archive);
    m_entries.reserve(numFiles);

    for (mz_uint i = 0; i < numFiles; ++i) {
        mz_zip_archive_file_stat stat{};
        if (!mz_zip_reader_file_stat(&m_zip->archive, i, &stat)) {
            continue;
        }
        if (stat.m_is_directory || stat.m_is_encrypted) {
            continue;
        }

        auto norm = NormalizeVirtualPath(stat.m_filename);
        if (!norm) {
            return MakeError(
                ErrorCode::InvalidFormat,
                "Unsafe path inside ZIP pakfile: '{}'",
                stat.m_filename);
        }

        EntryMeta meta{};
        meta.zipIndex = static_cast<uint32_t>(i);
        meta.method = static_cast<uint16_t>(stat.m_method);
        meta.crc32 = static_cast<uint32_t>(stat.m_crc32);
        meta.compSize = static_cast<uint64_t>(stat.m_comp_size);
        meta.uncompSize = static_cast<uint64_t>(stat.m_uncomp_size);
        meta.localHeaderOffset = static_cast<uint64_t>(stat.m_local_header_ofs);

        m_entries.insert_or_assign(std::move(*norm), meta);
    }

    return {};
}

Result<std::unique_ptr<PakfileArchive>> PakfileArchive::OpenFromMemory(std::vector<std::byte> zipBytes) {
    auto pak = std::make_unique<PakfileArchive>();
    pak->m_ownedBytes = std::move(zipBytes);
    if (auto res = pak->InitFromSpan(pak->m_ownedBytes); !res) {
        return std::unexpected(res.error());
    }
    return pak;
}

Result<std::unique_ptr<PakfileArchive>> PakfileArchive::OpenNonOwning(std::span<const std::byte> zipBytes) {
    auto pak = std::make_unique<PakfileArchive>();
    if (auto res = pak->InitFromSpan(zipBytes); !res) {
        return std::unexpected(res.error());
    }
    return pak;
}

bool PakfileArchive::Contains(std::string_view normalizedPath) const noexcept {
    return m_entries.find(normalizedPath) != m_entries.end();
}

Result<std::vector<std::byte>> PakfileArchive::ReadMethod14(
    std::string_view normalizedPath,
    const EntryMeta& meta) const {

    if (meta.uncompSize > kMaxPakfileEntryBytes) {
        return MakeError(
            ErrorCode::OutOfBounds,
            "Pakfile LZMA entry '{}' exceeds max size ({} bytes)",
            normalizedPath,
            meta.uncompSize);
    }

    // Parse local file header directly from m_view with strict bounds checks to extract raw Method 14 stream.
    if (meta.localHeaderOffset > m_view.size() ||
        kZipLocalHeaderFixedSize > m_view.size() - static_cast<size_t>(meta.localHeaderOffset)) {
        return MakeError(ErrorCode::OutOfBounds, "ZIP local header out of bounds for '{}'", normalizedPath);
    }

    const size_t lfhOfs = static_cast<size_t>(meta.localHeaderOffset);
    if (ReadU32LE(m_view, lfhOfs) != kZipLocalHeaderSig) {
        return MakeError(ErrorCode::InvalidFormat, "Invalid ZIP local header signature for '{}'", normalizedPath);
    }

    const uint16_t nameLen = ReadU16LE(m_view, lfhOfs + 26);
    const uint16_t extraLen = ReadU16LE(m_view, lfhOfs + 28);
    const size_t headerTotal = kZipLocalHeaderFixedSize + static_cast<size_t>(nameLen) + static_cast<size_t>(extraLen);
    if (headerTotal > m_view.size() - lfhOfs) {
        return MakeError(ErrorCode::OutOfBounds, "ZIP local header name/extra out of bounds for '{}'", normalizedPath);
    }

    const size_t dataOfs = lfhOfs + headerTotal;
    if (meta.compSize > m_view.size() - dataOfs) {
        return MakeError(ErrorCode::OutOfBounds, "ZIP Method 14 payload out of bounds for '{}'", normalizedPath);
    }

    std::span<const std::byte> rawPayload = m_view.subspan(dataOfs, static_cast<size_t>(meta.compSize));
    auto decompressed = DecompressZipMethod14(rawPayload, meta.uncompSize, kMaxPakfileEntryBytes);
    if (!decompressed) {
        return std::unexpected(decompressed.error());
    }

    const mz_ulong computedCrc = decompressed->empty()
        ? MZ_CRC32_INIT
        : mz_crc32(
              MZ_CRC32_INIT,
              reinterpret_cast<const unsigned char*>(decompressed->data()),
              decompressed->size());
    if (static_cast<uint32_t>(computedCrc) != meta.crc32) {
        return MakeError(
            ErrorCode::InvalidFormat,
            "Pakfile LZMA CRC32 mismatch for '{}': got 0x{:08X}, expected 0x{:08X}",
            normalizedPath,
            static_cast<uint32_t>(computedCrc),
            meta.crc32);
    }

    return decompressed;
}

Result<std::vector<std::byte>> PakfileArchive::ReadFile(std::string_view normalizedPath) const {
    auto it = m_entries.find(normalizedPath);
    if (it == m_entries.end()) {
        return MakeError(ErrorCode::IoError, "File not found in pakfile: {}", normalizedPath);
    }

    const EntryMeta& meta = it->second;
    if (meta.uncompSize > kMaxPakfileEntryBytes) {
        return MakeError(
            ErrorCode::OutOfBounds,
            "Pakfile entry '{}' exceeds max size ({} bytes)",
            normalizedPath,
            meta.uncompSize);
    }

    if (meta.method == kZipMethodLzma) {
        return ReadMethod14(normalizedPath, meta);
    }

    if (meta.method != kZipMethodStored && meta.method != kZipMethodDeflate) {
        return MakeError(
            ErrorCode::UnsupportedFeature,
            "Unsupported ZIP compression method {} for '{}'",
            meta.method,
            normalizedPath);
    }

    std::vector<std::byte> out(static_cast<size_t>(meta.uncompSize));
    if (meta.uncompSize == 0) {
        return out;
    }

    std::scoped_lock lock(m_zipMutex);
    if (!mz_zip_reader_extract_to_mem(&m_zip->archive, meta.zipIndex, out.data(), out.size(), 0)) {
        return MakeError(ErrorCode::InvalidFormat, "miniz extraction failed for '{}'", normalizedPath);
    }

    return out;
}

void PakfileArchive::ForEachFile(const std::function<void(std::string_view)>& callback) const {
    for (const auto& [path, _] : m_entries) {
        callback(path);
    }
}

} // namespace slw::vfs
