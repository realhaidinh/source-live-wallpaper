#include <doctest/doctest.h>

#include "slw/core/crc32.hpp"
#include "slw/core/thread_pool.hpp"
#include "slw/vfs/async_io.hpp"
#include "slw/vfs/gameinfo.hpp"
#include "slw/vfs/lzma.hpp"
#include "slw/vfs/pakfile.hpp"
#include "slw/vfs/steam.hpp"
#include "slw/vfs/vfs.hpp"
#include "slw/vfs/vpk.hpp"

#ifndef LZMA_API_STATIC
#define LZMA_API_STATIC
#endif
#include <lzma.h>
#include <miniz.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace {

void append_u16_le(std::vector<std::byte>& buf, uint16_t v) {
    buf.push_back(static_cast<std::byte>(v & 0xFFu));
    buf.push_back(static_cast<std::byte>((v >> 8u) & 0xFFu));
}

void append_u32_le(std::vector<std::byte>& buf, uint32_t v) {
    buf.push_back(static_cast<std::byte>(v & 0xFFu));
    buf.push_back(static_cast<std::byte>((v >> 8u) & 0xFFu));
    buf.push_back(static_cast<std::byte>((v >> 16u) & 0xFFu));
    buf.push_back(static_cast<std::byte>((v >> 24u) & 0xFFu));
}

void append_c_string(std::vector<std::byte>& buf, std::string_view s) {
    for (char c : s)
        buf.push_back(static_cast<std::byte>(c));
    buf.push_back(std::byte{ 0 });
}

void append_bytes(std::vector<std::byte>& buf, std::span<const std::byte> data) {
    buf.insert(buf.end(), data.begin(), data.end());
}

std::vector<std::byte> str_to_bytes(std::string_view s) {
    std::vector<std::byte> out(s.size());
    std::memcpy(out.data(), s.data(), s.size());
    return out;
}

std::string bytes_to_str(std::span<const std::byte> b) {
    return std::string(reinterpret_cast<const char*>(b.data()), b.size());
}

uint32_t calc_crc32(std::span<const std::byte> data) {
    return static_cast<uint32_t>(
        mz_crc32(MZ_CRC32_INIT, reinterpret_cast<const unsigned char*>(data.data()), data.size()));
}

// Encodes raw LZMA1 stream with or without end-of-payload marker (EOPM) via LZMA_FILTER_LZMA1EXT.
struct EncodedLzma {
    std::byte props[5]{};
    std::vector<std::byte> stream;
};

EncodedLzma encode_lzma1(std::span<const std::byte> plain, bool write_eopm) {
    lzma_options_lzma opt{};
    REQUIRE(!lzma_lzma_preset(&opt, LZMA_PRESET_DEFAULT));
    opt.ext_flags = write_eopm ? LZMA_LZMA1EXT_ALLOW_EOPM : 0u;

    lzma_filter filters[2] = { { LZMA_FILTER_LZMA1EXT, &opt }, { LZMA_VLI_UNKNOWN, nullptr } };

    EncodedLzma res{};
    REQUIRE(lzma_properties_encode(&filters[0], reinterpret_cast<uint8_t*>(res.props)) == LZMA_OK);

    lzma_stream enc = LZMA_STREAM_INIT;
    REQUIRE(lzma_raw_encoder(&enc, filters) == LZMA_OK);

    res.stream.resize(plain.size() + 1024u);
    enc.next_in = reinterpret_cast<const uint8_t*>(plain.data());
    enc.avail_in = plain.size();
    enc.next_out = reinterpret_cast<uint8_t*>(res.stream.data());
    enc.avail_out = res.stream.size();

    lzma_ret r = lzma_code(&enc, LZMA_FINISH);
    const size_t total_out = enc.total_out;
    lzma_end(&enc);

    REQUIRE(r == LZMA_STREAM_END);
    res.stream.resize(total_out);
    return res;
}

// Builds a minimal valid single-file ZIP archive with arbitrary compression method & payload.
std::vector<std::byte> build_single_entry_zip(std::string_view filename, uint16_t method,
                                              std::span<const std::byte> compressed_payload, uint32_t uncompressed_size,
                                              uint32_t crc32) {

    std::vector<std::byte> zip;

    // Local File Header
    const uint32_t lfh_offset = 0;
    append_u32_le(zip, 0x04034B50u);
    append_u16_le(zip, 63u); // version needed (6.3 for LZMA)
    append_u16_le(zip, 0u);  // flags
    append_u16_le(zip, method);
    append_u16_le(zip, 0u);  // mod time
    append_u16_le(zip, 0u);  // mod date
    append_u32_le(zip, crc32);
    append_u32_le(zip, static_cast<uint32_t>(compressed_payload.size()));
    append_u32_le(zip, uncompressed_size);
    append_u16_le(zip, static_cast<uint16_t>(filename.size()));
    append_u16_le(zip, 0u); // extra len
    for (char c : filename)
        zip.push_back(static_cast<std::byte>(c));
    append_bytes(zip, compressed_payload);

    // Central Directory Header
    const uint32_t cd_offset = static_cast<uint32_t>(zip.size());
    append_u32_le(zip, 0x02014B50u);
    append_u16_le(zip, 63u); // version made by
    append_u16_le(zip, 63u); // version needed
    append_u16_le(zip, 0u);  // flags
    append_u16_le(zip, method);
    append_u16_le(zip, 0u);
    append_u16_le(zip, 0u);
    append_u32_le(zip, crc32);
    append_u32_le(zip, static_cast<uint32_t>(compressed_payload.size()));
    append_u32_le(zip, uncompressed_size);
    append_u16_le(zip, static_cast<uint16_t>(filename.size()));
    append_u16_le(zip, 0u); // extra
    append_u16_le(zip, 0u); // comment
    append_u16_le(zip, 0u); // disk start
    append_u16_le(zip, 0u); // internal attr
    append_u32_le(zip, 0u); // external attr
    append_u32_le(zip, lfh_offset);
    for (char c : filename)
        zip.push_back(static_cast<std::byte>(c));
    const uint32_t cd_size = static_cast<uint32_t>(zip.size()) - cd_offset;

    // End of Central Directory
    append_u32_le(zip, 0x06054B50u);
    append_u16_le(zip, 0u);
    append_u16_le(zip, 0u);
    append_u16_le(zip, 1u);
    append_u16_le(zip, 1u);
    append_u32_le(zip, cd_size);
    append_u32_le(zip, cd_offset);
    append_u16_le(zip, 0u);

    return zip;
}

struct TempDirGuard {
    std::filesystem::path path;
    explicit TempDirGuard(std::string_view tag) {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        path = std::filesystem::temp_directory_path() / ("slw_test_" + std::string(tag) + "_" + std::to_string(stamp));
        std::filesystem::create_directories(path);
    }
    ~TempDirGuard() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

void write_binary_file(const std::filesystem::path& path, std::span<const std::byte> data) {
    std::filesystem::create_directories(path.parent_path());
    std::ofstream ofs(path, std::ios::out | std::ios::binary);
    REQUIRE(ofs.is_open());
    ofs.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
}

void write_text_file(const std::filesystem::path& path, std::string_view text) {
    write_binary_file(path, str_to_bytes(text));
}

} // namespace

TEST_CASE("Steam libraryfolders.vdf and appmanifest_220.acf parsing") {
    constexpr std::string_view k_modern_vdf = R"(
        "libraryfolders"
        {
            "0"
            {
                "path"      "C:\\Program Files (x86)\\Steam"
                "label"     ""
                "apps"
                {
                    "228980" "0"
                }
            }
            "1"
            {
                "path"      "E:\\SteamLibrary"
                "apps"
                {
                    "220" "123456"
                }
            }
        }
    )";

    auto libs = slw::vfs::parse_library_folders_vdf(k_modern_vdf);
    REQUIRE(libs.size() == 2);
    CHECK(libs[0].string() == R"(C:\Program Files (x86)\Steam)");
    CHECK(libs[1].string() == R"(E:\SteamLibrary)");

    constexpr std::string_view k_acf = R"(
        "AppState"
        {
            "appid"         "220"
            "name"          "Half-Life 2"
            "installdir"    "Half-Life 2"
        }
    )";

    auto install_dir = slw::vfs::parse_app_manifest_install_dir(k_acf);
    REQUIRE(install_dir.has_value());
    CHECK(*install_dir == "Half-Life 2");
}

TEST_CASE("gameinfo.txt SearchPaths parsing and token resolution") {
    constexpr std::string_view k_game_info = R"(
        "GameInfo"
        {
            game "HALF-LIFE 2"
            FileSystem
            {
                SteamAppId 220
                SearchPaths
                {
                    // Comment line
                    game+mod                hl2/custom/*
                    game+mod                hl2/hl2_pak.vpk
                    game                    |all_source_engine_paths|hl2/hl2_textures.vpk
                    platform                |all_source_engine_paths|platform/platform_misc.vpk
                    mod+default_write_path  |gameinfo_path|.
                    gamebin                 hl2/bin
                    game                    |all_source_engine_paths|hl2
                }
            }
        }
    )";

    const std::filesystem::path game_dir = std::filesystem::path("root_game") / "Half-Life 2" / "hl2";
    auto entries = slw::vfs::parse_game_info_search_paths(k_game_info, game_dir);
    REQUIRE(entries.has_value());
    // gamebin should be filtered out -> 6 entries remain
    REQUIRE(entries->size() == 6);

    CHECK((*entries)[0].is_wildcard == true);
    CHECK((*entries)[0].resolved == (game_dir / "custom").lexically_normal());
    CHECK((*entries)[1].resolved == (game_dir / "hl2_pak.vpk").lexically_normal());
    CHECK((*entries)[2].resolved == (game_dir / "hl2_textures.vpk").lexically_normal());
    CHECK((*entries)[3].resolved == (game_dir.parent_path() / "platform" / "platform_misc.vpk").lexically_normal());
    CHECK((*entries)[4].resolved == game_dir.lexically_normal());
    CHECK((*entries)[5].resolved == game_dir.lexically_normal());
}

TEST_CASE("LZMA decompression (Source lump & ZIP Method 14, with and without EOPM)") {
    const auto plain =
        str_to_bytes("LightmappedGeneric { $basetexture brick/brickwall001a } repeated repeated repeated 1234567890!");

    for (bool with_eopm : { false, true }) {
        CAPTURE(with_eopm);
        const EncodedLzma enc = encode_lzma1(plain, with_eopm);

        // 1. Source BSP LZMA lump format
        std::vector<std::byte> lump;
        lump.push_back(std::byte{ 'L' });
        lump.push_back(std::byte{ 'Z' });
        lump.push_back(std::byte{ 'M' });
        lump.push_back(std::byte{ 'A' });
        append_u32_le(lump, static_cast<uint32_t>(plain.size()));
        append_u32_le(lump, static_cast<uint32_t>(enc.stream.size()));
        append_bytes(lump, enc.props);
        append_bytes(lump, enc.stream);

        auto dec_lump = slw::vfs::decompress_source_lzma_lump(lump);
        REQUIRE(dec_lump.has_value());
        CHECK(*dec_lump == plain);

        // 2. ZIP Method 14 inside PakfileArchive
        std::vector<std::byte> method14_payload;
        append_u16_le(method14_payload, 0x0914u); // SDK version
        append_u16_le(method14_payload, 5u);      // props size
        append_bytes(method14_payload, enc.props);
        append_bytes(method14_payload, enc.stream);

        const auto zip_bytes = build_single_entry_zip("materials/maps/test/cubemap01.vmt", 14u, method14_payload,
                                                      static_cast<uint32_t>(plain.size()), calc_crc32(plain));

        auto pak = slw::vfs::PakfileArchive::open_from_memory(zip_bytes);
        REQUIRE(pak.has_value());
        CHECK((*pak)->contains("materials/maps/test/cubemap01.vmt"));

        auto extracted = (*pak)->read_file("materials/maps/test/cubemap01.vmt");
        REQUIRE(extracted.has_value());
        CHECK(*extracted == plain);
    }
}

TEST_CASE("PakfileArchive Stored(0) and Deflate(8) via miniz") {
    const auto stored_content = str_to_bytes("stored_payload_data");
    const auto deflate_content = str_to_bytes("deflate_payload_data_repeated_repeated_repeated_repeated!");

    mz_zip_archive writer{};
    mz_zip_zero_struct(&writer);
    REQUIRE(mz_zip_writer_init_heap(&writer, 0, 0) == MZ_TRUE);
    REQUIRE(mz_zip_writer_add_mem(&writer, "materials/A.VMT", stored_content.data(), stored_content.size(),
                                  MZ_NO_COMPRESSION) == MZ_TRUE);
    REQUIRE(mz_zip_writer_add_mem(&writer, "materials/B.VMT", deflate_content.data(), deflate_content.size(),
                                  MZ_BEST_COMPRESSION) == MZ_TRUE);

    void* heap_buf = nullptr;
    size_t heap_size = 0;
    REQUIRE(mz_zip_writer_finalize_heap_archive(&writer, &heap_buf, &heap_size) == MZ_TRUE);
    REQUIRE(mz_zip_writer_end(&writer) == MZ_TRUE);

    std::vector<std::byte> zip_bytes(heap_size);
    std::memcpy(zip_bytes.data(), heap_buf, heap_size);
    mz_free(heap_buf);

    auto pak = slw::vfs::PakfileArchive::open_from_memory(std::move(zip_bytes));
    REQUIRE(pak.has_value());
    CHECK((*pak)->file_count() == 2);

    auto a = (*pak)->read_file("materials/a.vmt");
    REQUIRE(a.has_value());
    CHECK(*a == stored_content);

    auto b = (*pak)->read_file("materials/b.vmt");
    REQUIRE(b.has_value());
    CHECK(*b == deflate_content);
}

TEST_CASE("Archive CRC-32 matches IEEE vectors and miniz across alignments and tails") {
    CHECK(slw::util::crc32_ieee({}) == 0u);
    CHECK(slw::util::crc32_ieee(str_to_bytes("123456789")) == 0xCBF43926u);
    std::vector<std::byte> data(65536u + 16u);
    uint32_t rng = 0x12345678u;
    for (auto& value : data) {
        rng = rng * 1664525u + 1013904223u;
        value = static_cast<std::byte>(rng >> 24u);
    }
    for (size_t offset = 0; offset < 16u; ++offset) {
        for (size_t len = 0; len <= 256u; ++len) {
            const auto bytes = std::span<const std::byte>(data).subspan(offset, len);
            CHECK(slw::util::crc32_ieee(bytes) == calc_crc32(bytes));
        }
        for (size_t len : { 1023u, 4096u, 65535u, 65536u }) {
            const auto bytes = std::span<const std::byte>(data).subspan(offset, len);
            CHECK(slw::util::crc32_ieee(bytes) == calc_crc32(bytes));
        }
    }
}

TEST_CASE("VPK v2 archive parsing: preload + embedded + external chunk + bounds checks") {
    const auto preload_part = str_to_bytes("PRELOAD_");
    const auto embedded_tail = str_to_bytes("EMBEDDED_BODY");
    auto full_embedded = preload_part;
    append_bytes(full_embedded, embedded_tail);

    const auto external_content = str_to_bytes("EXTERNAL_CHUNK_000_DATA");

    // Build VPK directory tree:
    //   ext="vmt", dir="materials/brick", name="wall01" -> preload + embedded (0x7FFF)
    //   ext="txt", dir=" ", name="rootfile" -> external archive 0
    std::vector<std::byte> tree;
    append_c_string(tree, "vmt");
    append_c_string(tree, "materials/brick");
    append_c_string(tree, "wall01");
    append_u32_le(tree, calc_crc32(full_embedded));
    append_u16_le(tree, static_cast<uint16_t>(preload_part.size()));
    append_u16_le(tree, slw::vfs::VpkArchive::k_embedded_archive_index);
    append_u32_le(tree, 0u); // entry_offset in embedded section
    append_u32_le(tree, static_cast<uint32_t>(embedded_tail.size()));
    append_u16_le(tree, 0xFFFFu);
    append_bytes(tree, preload_part);
    append_c_string(tree, ""); // end files
    append_c_string(tree, ""); // end dirs for vmt

    append_c_string(tree, "txt");
    append_c_string(tree, " ");
    append_c_string(tree, "rootfile");
    append_u32_le(tree, calc_crc32(external_content));
    append_u16_le(tree, 0u);
    append_u16_le(tree, 0u); // _000.vpk
    append_u32_le(tree, 4u); // non-zero offset in chunk
    append_u32_le(tree, static_cast<uint32_t>(external_content.size()));
    append_u16_le(tree, 0xFFFFu);
    append_c_string(tree, ""); // end files
    append_c_string(tree, ""); // end dirs for txt

    append_c_string(tree, ""); // end extensions

    // Build VPK v2 header (28 bytes)
    std::vector<std::byte> vpk_dir;
    append_u32_le(vpk_dir, slw::vfs::VpkArchive::k_signature);
    append_u32_le(vpk_dir, 2u); // version 2
    append_u32_le(vpk_dir, static_cast<uint32_t>(tree.size()));
    append_u32_le(vpk_dir, static_cast<uint32_t>(embedded_tail.size()));
    append_u32_le(vpk_dir, 0u); // archive_md5_section_size
    append_u32_le(vpk_dir, 0u); // other_md5_section_size
    append_u32_le(vpk_dir, 0u); // signature_section_size
    append_bytes(vpk_dir, tree);
    append_bytes(vpk_dir, embedded_tail);

    TempDirGuard tmp("vpk");
    const auto dir_path = tmp.path / "test_misc_dir.vpk";
    const auto chunk_path = tmp.path / "test_misc_000.vpk";
    write_binary_file(dir_path, vpk_dir);

    std::vector<std::byte> chunk_bytes(4, std::byte{ 0xAA });
    append_bytes(chunk_bytes, external_content);
    write_binary_file(chunk_path, chunk_bytes);

    auto vpk = slw::vfs::VpkArchive::open(dir_path);
    REQUIRE(vpk.has_value());
    CHECK((*vpk)->version() == 2);
    CHECK((*vpk)->file_count() == 2);

    auto r1 = (*vpk)->read_file("materials/brick/wall01.vmt");
    REQUIRE(r1.has_value());
    CHECK(bytes_to_str(*r1) == "PRELOAD_EMBEDDED_BODY");

    auto r2 = (*vpk)->read_file("rootfile.txt");
    REQUIRE(r2.has_value());
    CHECK(bytes_to_str(*r2) == "EXTERNAL_CHUNK_000_DATA");

    // Truncated VPK rejected
    std::vector<std::byte> truncated(vpk_dir.begin(), vpk_dir.begin() + 20);
    CHECK(!slw::vfs::VpkArchive::parse_from_memory(truncated).has_value());
}

TEST_CASE("VPK disk reads preserve offsets and recover after failed concurrent reads") {
    TempDirGuard tmp("vpk_streams");
    const auto dir_path = tmp.path / "stream_dir.vpk";
    const auto chunk_path = tmp.path / "stream_000.vpk";
    const std::vector<std::byte> first(97u, std::byte{ 0x31 });
    const std::vector<std::byte> second(16385u, std::byte{ 0xE7 });
    std::vector<std::byte> payload = first;
    append_bytes(payload, second);
    std::vector<std::byte> tree;
    append_c_string(tree, "txt");
    append_c_string(tree, " ");
    const auto entry = [&](const char* name, uint16_t archive, uint32_t offset, uint32_t length, uint32_t crc) {
        append_c_string(tree, name);
        append_u32_le(tree, crc);
        append_u16_le(tree, 0u);
        append_u16_le(tree, archive);
        append_u32_le(tree, offset);
        append_u32_le(tree, length);
        append_u16_le(tree, 0xFFFFu);
    };
    entry("first", 0u, 0u, static_cast<uint32_t>(first.size()), calc_crc32(first));
    entry("second", 0u, static_cast<uint32_t>(first.size()), static_cast<uint32_t>(second.size()), calc_crc32(second));
    entry("bad_crc", 0u, 0u, static_cast<uint32_t>(first.size()), calc_crc32(first) ^ 1u);
    entry("truncated", 0u, static_cast<uint32_t>(payload.size() - 1u), 8u, 0u);
    entry("missing", 1u, 0u, static_cast<uint32_t>(first.size()), calc_crc32(first));
    entry("embedded", slw::vfs::VpkArchive::k_embedded_archive_index, 0u, static_cast<uint32_t>(second.size()),
          calc_crc32(second));
    append_c_string(tree, "");
    append_c_string(tree, "");
    append_c_string(tree, "");
    std::vector<std::byte> directory;
    append_u32_le(directory, slw::vfs::VpkArchive::k_signature);
    append_u32_le(directory, 1u);
    append_u32_le(directory, static_cast<uint32_t>(tree.size()));
    append_bytes(directory, tree);
    append_bytes(directory, second);
    write_binary_file(dir_path, directory);
    write_binary_file(chunk_path, payload);
    auto archive = slw::vfs::VpkArchive::open(dir_path);
    REQUIRE(archive.has_value());
    CHECK(!(*archive)->read_file("missing.txt"));
    write_binary_file(tmp.path / "stream_001.vpk", first);
    auto recovered = (*archive)->read_file("missing.txt");
    REQUIRE(recovered.has_value());
    CHECK(*recovered == first);
    slw::ThreadPool pool(8u);
    std::atomic<bool> ok{ true };
    pool.parallel_for(256u, 1u, slw::JobPriority::Background, [&](uint32_t begin, uint32_t end) {
        for (uint32_t i = begin; i < end; ++i) {
            if ((*archive)->read_file("truncated.txt") || (*archive)->read_file("bad_crc.txt")) ok = false;
            const auto a = (*archive)->read_file("first.txt");
            const auto b = (*archive)->read_file("second.txt");
            const auto c = (*archive)->read_file("embedded.txt");
            if (!a || !b || !c || *a != first || *b != second || *c != second) ok = false;
        }
    });
    CHECK(ok.load());
}

TEST_CASE("FileSystem::read_files_batch async I/O across VPK, loose, pakfile, and errors") {
#ifdef _WIN32
    CHECK(slw::vfs::default_async_io_backend().backend_name() == "win32-iocp");
#else
    CHECK(!slw::vfs::default_async_io_backend().backend_name().empty());
#endif

    TempDirGuard tmp("vfs_batch_iocp");
    const auto override_dir = tmp.path / "override";
    const auto game_dir = tmp.path / "game";
    const auto dir_path = tmp.path / "pack_dir.vpk";
    const auto chunk_path = tmp.path / "pack_000.vpk";

    write_text_file(override_dir / "override.txt", "OVERRIDE_PAYLOAD");
    write_text_file(game_dir / "loose.txt", "LOOSE_PAYLOAD");

    const auto preload_part = str_to_bytes("PRELOAD_");
    const auto ext_body = str_to_bytes("EXTERNAL_CHUNK_DATA_0123456789");
    std::vector<std::byte> combined = preload_part;
    append_bytes(combined, ext_body);
    const std::vector<std::byte> embedded_body(8192u, std::byte{ 0xA5 });

    std::vector<std::byte> tree;
    append_c_string(tree, "txt");
    append_c_string(tree, " ");
    // Preload + external chunk
    append_c_string(tree, "vpk_ext");
    append_u32_le(tree, calc_crc32(combined));
    append_u16_le(tree, static_cast<uint16_t>(preload_part.size()));
    append_u16_le(tree, 0u);
    append_u32_le(tree, 0u);
    append_u32_le(tree, static_cast<uint32_t>(ext_body.size()));
    append_u16_le(tree, 0xFFFFu);
    append_bytes(tree, preload_part);
    // Embedded in _dir.vpk
    append_c_string(tree, "vpk_emb");
    append_u32_le(tree, calc_crc32(embedded_body));
    append_u16_le(tree, 0u);
    append_u16_le(tree, slw::vfs::VpkArchive::k_embedded_archive_index);
    append_u32_le(tree, 0u);
    append_u32_le(tree, static_cast<uint32_t>(embedded_body.size()));
    append_u16_le(tree, 0xFFFFu);
    // Bad CRC
    append_c_string(tree, "vpk_bad_crc");
    append_u32_le(tree, calc_crc32(ext_body) ^ 0xFFu);
    append_u16_le(tree, 0u);
    append_u16_le(tree, 0u);
    append_u32_le(tree, 0u);
    append_u32_le(tree, static_cast<uint32_t>(ext_body.size()));
    append_u16_le(tree, 0xFFFFu);
    // Truncated past EOF
    append_c_string(tree, "vpk_trunc");
    append_u32_le(tree, 0u);
    append_u16_le(tree, 0u);
    append_u16_le(tree, 0u);
    append_u32_le(tree, static_cast<uint32_t>(ext_body.size() - 2u));
    append_u32_le(tree, 16u);
    append_u16_le(tree, 0xFFFFu);
    append_c_string(tree, "");
    append_c_string(tree, "");
    append_c_string(tree, "");

    std::vector<std::byte> directory;
    append_u32_le(directory, slw::vfs::VpkArchive::k_signature);
    append_u32_le(directory, 1u);
    append_u32_le(directory, static_cast<uint32_t>(tree.size()));
    append_bytes(directory, tree);
    append_bytes(directory, embedded_body);
    write_binary_file(dir_path, directory);
    write_binary_file(chunk_path, ext_body);

    const auto pak_val = str_to_bytes("PAKFILE_VALUE");
    const auto pak_zip = build_single_entry_zip("pak_entry.txt", 0u, pak_val, static_cast<uint32_t>(pak_val.size()),
                                                calc_crc32(pak_val));

    slw::vfs::FileSystem vfs;
    vfs.add_user_override_dir(override_dir);
    REQUIRE(vfs.mount_pakfile(pak_zip).has_value());
    REQUIRE(vfs.add_game_vpk(dir_path).has_value());
    vfs.add_game_loose_dir(game_dir);

    const std::vector<std::string> batch_paths = {
        "override.txt", "loose.txt",       "pak_entry.txt", "vpk_ext.txt",
        "vpk_emb.txt",  "vpk_bad_crc.txt", "vpk_trunc.txt", "does_not_exist.txt",
    };

    auto verify_batch = [&](slw::ThreadPool* pool) {
        std::vector<std::optional<slw::Result<slw::vfs::ReadFileResult>>> results(batch_paths.size());
        vfs.read_files_batch(
            batch_paths, [&](size_t idx, slw::Result<slw::vfs::ReadFileResult> res) { results[idx] = std::move(res); },
            pool);

        for (size_t i = 0; i < batch_paths.size(); ++i) {
            REQUIRE(results[i].has_value());
        }
        REQUIRE(results[0]->has_value());
        CHECK(bytes_to_str((*results[0])->data) == "OVERRIDE_PAYLOAD");
        REQUIRE(results[1]->has_value());
        CHECK(bytes_to_str((*results[1])->data) == "LOOSE_PAYLOAD");
        REQUIRE(results[2]->has_value());
        CHECK(bytes_to_str((*results[2])->data) == "PAKFILE_VALUE");
        REQUIRE(results[3]->has_value());
        CHECK((*results[3])->data == combined);
        REQUIRE(results[4]->has_value());
        CHECK((*results[4])->data == embedded_body);
        CHECK(!results[5]->has_value());
        CHECK(!results[6]->has_value());
        CHECK(!results[7]->has_value());
    };

    verify_batch(nullptr);
    slw::ThreadPool pool(4u);
    verify_batch(&pool);
}

TEST_CASE("Multi-layer FileSystem priority, pakfile unmount isolation, and concurrent reads") {
    TempDirGuard tmp("vfs_layers");
    const auto override_dir = tmp.path / "override";
    const auto game_loose_dir = tmp.path / "game_loose";

    write_text_file(override_dir / "materials" / "shared.vmt", "FROM_OVERRIDE");
    write_text_file(game_loose_dir / "materials" / "shared.vmt", "FROM_GAME");
    write_text_file(game_loose_dir / "materials" / "pak_override.vmt", "FROM_GAME");
    write_text_file(game_loose_dir / "materials" / "game_only.vmt", "GAME_ONLY_VALUE");

    const auto pak_a_val = str_to_bytes("FROM_PAK_A");
    const auto pak_a_zip = build_single_entry_zip("materials/pak_override.vmt", 0u, pak_a_val,
                                                  static_cast<uint32_t>(pak_a_val.size()), calc_crc32(pak_a_val));

    const auto pak_b_val = str_to_bytes("FROM_PAK_B");
    const auto pak_b_zip = build_single_entry_zip("materials/map_b_only.vmt", 0u, pak_b_val,
                                                  static_cast<uint32_t>(pak_b_val.size()), calc_crc32(pak_b_val));

    slw::vfs::FileSystem vfs;
    const auto game_id = vfs.add_game_loose_dir(game_loose_dir);
    const auto override_id = vfs.add_user_override_dir(override_dir);
    auto pak_a_id = vfs.mount_pakfile(pak_a_zip);
    REQUIRE(pak_a_id.has_value());

    // Priority: Override > Pakfile > Game
    auto r_override = vfs.read_file(R"(Materials\SHARED.VMT)");
    REQUIRE(r_override.has_value());
    CHECK(bytes_to_str(r_override->data) == "FROM_OVERRIDE");
    CHECK(r_override->source_id == override_id);
    CHECK(r_override->layer_kind == slw::vfs::MountLayerKind::UserOverride);

    auto r_pak_a = vfs.read_file("materials/pak_override.vmt");
    REQUIRE(r_pak_a.has_value());
    CHECK(bytes_to_str(r_pak_a->data) == "FROM_PAK_A");
    CHECK(r_pak_a->source_id == *pak_a_id);
    CHECK(r_pak_a->layer_kind == slw::vfs::MountLayerKind::BspPakfile);

    // Concurrent multi-threaded read check (TSan target)
    slw::ThreadPool pool(4);
    std::atomic<uint32_t> ok_count{ 0 };
    pool.parallel_for(200, 10, slw::JobPriority::High, [&](uint32_t begin, uint32_t end) {
        for (uint32_t i = begin; i < end; ++i) {
            auto r = vfs.read_file((i % 2 == 0) ? "materials/pak_override.vmt" : "materials/game_only.vmt");
            if (r.has_value()) {
                ok_count.fetch_add(1, std::memory_order_relaxed);
            }
        }
    });
    CHECK(ok_count.load() == 200);

    // Mounting Map B pakfile automatically unmounts Map A pakfile and rotates MountSourceId
    auto pak_b_id = vfs.mount_pakfile(pak_b_zip);
    REQUIRE(pak_b_id.has_value());
    CHECK(*pak_b_id != *pak_a_id);
    CHECK(vfs.exists("materials/map_b_only.vmt"));

    auto r_after_swap = vfs.read_file("materials/pak_override.vmt");
    REQUIRE(r_after_swap.has_value());
    CHECK(bytes_to_str(r_after_swap->data) == "FROM_GAME");
    CHECK(r_after_swap->source_id == game_id);

    // Unmounting pakfile completely removes map B entries
    vfs.unmount_pakfile();
    CHECK(vfs.active_pakfile_source_id() == 0);
    CHECK(!vfs.exists("materials/map_b_only.vmt"));
}

TEST_CASE("Optional real HL2 installation smoke test (skipped if HL2 not installed)" * doctest::test_suite("integration")) {
    auto hl2_dir = slw::vfs::find_hl2_game_dir();
    if (!hl2_dir) {
        return; // Clean skip on CI / machines without Half-Life 2
    }

    slw::vfs::FileSystem vfs;
    auto mount_res = vfs.mount_game_directory(*hl2_dir);
    REQUIRE(mount_res.has_value());
    CHECK(vfs.game_mount_count() > 0);
    CHECK(vfs.exists("maps/background05.bsp"));

    auto bsp_data = vfs.read_file("maps/background05.bsp");
    REQUIRE(bsp_data.has_value());
    CHECK(bsp_data->data.size() > 1024);

    // Verify reading assets packed inside HL2 VPK archives (hl2_misc_dir.vpk & hl2_textures_dir.vpk)
    auto vmt = vfs.read_file("materials/brick/brickwall001a.vmt");
    REQUIRE(vmt.has_value());
    CHECK(vmt->layer_kind == slw::vfs::MountLayerKind::GameVpk);
    CHECK(!vmt->data.empty());

    auto vtf = vfs.read_file("materials/brick/brickwall001a.vtf");
    REQUIRE(vtf.has_value());
    CHECK(vtf->layer_kind == slw::vfs::MountLayerKind::GameVpk);
    CHECK(vtf->data.size() >= 64);

    // M8: Verify list_files discovers HL2 background maps and compute_mount_fingerprint is deterministic
    auto maps = vfs.list_files("maps/", ".bsp");
    CHECK(maps.size() >= 7);
    CHECK(std::find(maps.begin(), maps.end(), "maps/background01.bsp") != maps.end());
    CHECK(std::find(maps.begin(), maps.end(), "maps/background07.bsp") != maps.end());

    const uint64_t fp1 = vfs.compute_mount_fingerprint("maps/background01.bsp");
    const uint64_t fp2 = vfs.compute_mount_fingerprint("maps/background01.bsp");
    const uint64_t fp3 = vfs.compute_mount_fingerprint("maps/background02.bsp");
    CHECK(fp1 == fp2);
    CHECK(fp1 != fp3);

    // 20th Anniversary bundled episodes discovery & map resolution (skipped cleanly if absent).
    const auto ep_dirs = slw::vfs::discover_hl2_episode_dirs(*hl2_dir);
    CHECK(ep_dirs.size() >= 1u);
    const auto all_maps = slw::vfs::list_hl2_available_maps(*hl2_dir);
    CHECK(std::find(all_maps.begin(), all_maps.end(), "background01") != all_maps.end());
    const auto root_parent = hl2_dir->parent_path();
    if (std::filesystem::is_regular_file(root_parent / "episodic" / "gameinfo.txt")) {
        CHECK(std::find(all_maps.begin(), all_maps.end(), "ep1_background01") != all_maps.end());
        const auto ep1_res = slw::vfs::resolve_hl2_map_game_dir(*hl2_dir, "ep1_background01");
        CHECK(ep1_res.game_dir.filename() == "episodic");
        CHECK(ep1_res.map_name == "ep1_background01");
        slw::vfs::FileSystem ep1_vfs;
        REQUIRE(ep1_vfs.mount_game_directory(ep1_res.game_dir).has_value());
        CHECK(ep1_vfs.exists("maps/ep1_background01.bsp"));
    }
    if (std::filesystem::is_regular_file(root_parent / "ep2" / "gameinfo.txt")) {
        CHECK(std::find(all_maps.begin(), all_maps.end(), "ep2_background01") != all_maps.end());
        const auto ep2_res = slw::vfs::resolve_hl2_map_game_dir(*hl2_dir, "ep2_background01");
        CHECK(ep2_res.game_dir.filename() == "ep2");
        CHECK(ep2_res.map_name == "ep2_background01");
        slw::vfs::FileSystem ep2_vfs;
        REQUIRE(ep2_vfs.mount_game_directory(ep2_res.game_dir).has_value());
        CHECK(ep2_vfs.exists("maps/ep2_background01.bsp"));
    }
    if (std::filesystem::is_regular_file(root_parent / "lostcoast" / "gameinfo.txt")) {
        CHECK(std::find(all_maps.begin(), all_maps.end(), "d2_lostcoast") != all_maps.end());
        CHECK(std::find(all_maps.begin(), all_maps.end(), "lostcoast:background01") != all_maps.end());
        const auto lc_res = slw::vfs::resolve_hl2_map_game_dir(*hl2_dir, "lostcoast:background01");
        CHECK(lc_res.game_dir.filename() == "lostcoast");
        CHECK(lc_res.map_name == "background01");
    }
}

TEST_CASE("HL2 20th Anniversary bundled episodes discovery, resolution, and collision disambiguation") {
    TempDirGuard tmp("hl2_episodes");
    const auto make_mod = [&](const char* mod, std::initializer_list<const char*> map_files) {
        const auto mod_dir = tmp.path / mod;
        std::filesystem::create_directories(mod_dir / "maps");
        write_text_file(mod_dir / "gameinfo.txt", "\"GameInfo\" { FileSystem { SearchPaths { } } }");
        for (const char* m : map_files) {
            write_text_file(mod_dir / "maps" / m, "BSP");
        }
    };

    make_mod("hl2", { "background01.bsp", "d1_trainstation_01.bsp", "credits.bsp" });
    make_mod("episodic", { "ep1_background01.bsp", "credits.bsp" });
    make_mod("ep2", { "ep2_background01.bsp", "ep2_outland_01.bsp" });
    make_mod("lostcoast", { "background01.bsp", "d2_lostcoast.bsp" });

    const auto hl2_dir = tmp.path / "hl2";
    const auto ep_dirs = slw::vfs::discover_hl2_episode_dirs(hl2_dir);
    REQUIRE(ep_dirs.size() == 4u);
    CHECK(ep_dirs[0].filename() == "hl2");
    CHECK(ep_dirs[1].filename() == "episodic");
    CHECK(ep_dirs[2].filename() == "ep2");
    CHECK(ep_dirs[3].filename() == "lostcoast");

    // Passing the Half-Life 2 root directory also discovers all 4 sibling mods.
    CHECK(slw::vfs::discover_hl2_episode_dirs(tmp.path).size() == 4u);

    const auto maps = slw::vfs::list_hl2_available_maps(hl2_dir);
    CHECK(std::find(maps.begin(), maps.end(), "background01") != maps.end());
    CHECK(std::find(maps.begin(), maps.end(), "d1_trainstation_01") != maps.end());
    CHECK(std::find(maps.begin(), maps.end(), "credits") != maps.end());
    CHECK(std::find(maps.begin(), maps.end(), "ep1_background01") != maps.end());
    CHECK(std::find(maps.begin(), maps.end(), "episodic:credits") != maps.end());
    CHECK(std::find(maps.begin(), maps.end(), "ep2_background01") != maps.end());
    CHECK(std::find(maps.begin(), maps.end(), "d2_lostcoast") != maps.end());
    CHECK(std::find(maps.begin(), maps.end(), "lostcoast:background01") != maps.end());

    // Unqualified "background01" resolves to HL2; qualified "lostcoast:background01" resolves to lostcoast.
    const auto r_hl2 = slw::vfs::resolve_hl2_map_game_dir(hl2_dir, "background01");
    CHECK(r_hl2.game_dir.filename() == "hl2");
    CHECK(r_hl2.map_name == "background01");

    const auto r_lc = slw::vfs::resolve_hl2_map_game_dir(hl2_dir, "lostcoast:background01");
    CHECK(r_lc.game_dir.filename() == "lostcoast");
    CHECK(r_lc.map_name == "background01");

    const auto r_ep1 = slw::vfs::resolve_hl2_map_game_dir(hl2_dir, "ep1_background01");
    CHECK(r_ep1.game_dir.filename() == "episodic");
    CHECK(r_ep1.map_name == "ep1_background01");

    const auto r_ep2 = slw::vfs::resolve_hl2_map_game_dir(hl2_dir, "ep2_background01");
    CHECK(r_ep2.game_dir.filename() == "ep2");
    CHECK(r_ep2.map_name == "ep2_background01");

    // Standalone custom mod directory does not scan unrelated siblings.
    TempDirGuard solo("solo_mod");
    std::filesystem::create_directories(solo.path / "mymod" / "maps");
    write_text_file(solo.path / "mymod" / "gameinfo.txt", "\"GameInfo\" { FileSystem { SearchPaths { } } }");
    write_text_file(solo.path / "mymod" / "maps" / "custom01.bsp", "BSP");
    const auto solo_dirs = slw::vfs::discover_hl2_episode_dirs(solo.path / "mymod");
    REQUIRE(solo_dirs.size() == 1u);
    CHECK(solo_dirs[0].filename() == "mymod");
}

TEST_CASE("discover_installed_games_in_libraries finds HL2 and Black Mesa") {
    TempDirGuard tmp("steam_multi_game");
    const auto steamapps = tmp.path / "steamapps";

    write_text_file(steamapps / "appmanifest_220.acf", R"(
        "AppState"
        {
            "appid"         "220"
            "name"          "Half-Life 2"
            "installdir"    "Half-Life 2"
        }
    )");
    const auto hl2_dir = steamapps / "common" / "Half-Life 2" / "hl2";
    write_text_file(hl2_dir / "gameinfo.txt", "\"GameInfo\" { FileSystem { SearchPaths { } } }");

    write_text_file(steamapps / "appmanifest_362890.acf", R"(
        "AppState"
        {
            "appid"         "362890"
            "name"          "Black Mesa"
            "installdir"    "Black Mesa"
        }
    )");
    const auto bms_dir = steamapps / "common" / "Black Mesa" / "bms";
    write_text_file(bms_dir / "gameinfo.txt", "\"GameInfo\" { FileSystem { SearchPaths { } } }");

    const std::array<std::filesystem::path, 1> libs = { tmp.path };
    const auto games = slw::vfs::discover_installed_games_in_libraries(libs);

    REQUIRE(games.size() == 2u);
    CHECK(games[0].id == "hl2");
    CHECK(games[0].display_name == "Half-Life 2");
    CHECK(games[0].app_id == slw::vfs::k_half_life2_app_id);
    CHECK(games[0].game_dir == hl2_dir);

    CHECK(games[1].id == "bms");
    CHECK(games[1].display_name == "Black Mesa");
    CHECK(games[1].app_id == slw::vfs::k_black_mesa_app_id);
    CHECK(games[1].game_dir == bms_dir);
}

TEST_CASE("list_available_maps enumerates VPK-packed maps alongside loose BSPs") {
    TempDirGuard tmp("vpk_map_list");
    const auto bms_dir = tmp.path / "bms";
    const auto hl2_dir = tmp.path / "hl2";

    write_text_file(bms_dir / "gameinfo.txt", R"(
        "GameInfo"
        {
            game "Black Mesa"
            FileSystem
            {
                SteamAppId 362890
                SearchPaths
                {
                    game+mod    bms/bms_maps.vpk
                    game        |all_source_engine_paths|hl2/hl2_misc.vpk
                    game        |gameinfo_path|.
                }
            }
        }
    )");

    auto build_minimal_vpk_v2 = [](std::initializer_list<std::pair<const char*, const char*>> dir_and_names) {
        std::vector<std::byte> tree;
        append_c_string(tree, "bsp");
        for (const auto& [dir, name] : dir_and_names) {
            append_c_string(tree, dir);
            append_c_string(tree, name);
            append_u32_le(tree, 0u); // crc32
            append_u16_le(tree, 0u); // preload_bytes
            append_u16_le(tree, slw::vfs::VpkArchive::k_embedded_archive_index);
            append_u32_le(tree, 0u); // entry_offset
            append_u32_le(tree, 0u); // entry_length
            append_u16_le(tree, 0xFFFFu);
            append_c_string(tree, ""); // end files in dir
        }
        append_c_string(tree, ""); // end dirs for bsp
        append_c_string(tree, ""); // end extensions

        std::vector<std::byte> vpk;
        append_u32_le(vpk, slw::vfs::VpkArchive::k_signature);
        append_u32_le(vpk, 2u);
        append_u32_le(vpk, static_cast<uint32_t>(tree.size()));
        append_u32_le(vpk, 0u);
        append_u32_le(vpk, 0u);
        append_u32_le(vpk, 0u);
        append_u32_le(vpk, 0u);
        append_bytes(vpk, tree);
        return vpk;
    };

    // BMS VPK contains maps/background01.bsp, maps/background16.bsp, and a nested subdir map that should be ignored
    const auto bms_vpk = build_minimal_vpk_v2({
        { "maps", "background16" },
        { "maps", "background01" },
        { "maps/nested", "should_ignore" },
    });
    write_binary_file(bms_dir / "bms_maps_dir.vpk", bms_vpk);

    // Inherited HL2 VPK outside bms/ should NOT leak into Black Mesa's map list
    const auto hl2_vpk = build_minimal_vpk_v2({
        { "maps", "hl2_only_map" },
    });
    write_binary_file(hl2_dir / "hl2_misc_dir.vpk", hl2_vpk);

    // Loose BSPs: custom_test.bsp + duplicate background01.bsp to verify deduplication
    write_text_file(bms_dir / "maps" / "custom_test.bsp", "BSP");
    write_text_file(bms_dir / "maps" / "background01.bsp", "BSP");

    const auto maps = slw::vfs::list_available_maps(bms_dir);
    const std::vector<std::string> expected = { "background01", "background16", "custom_test" };
    CHECK(maps == expected);

    const auto ep2_dir = tmp.path / "ep2";
    write_text_file(hl2_dir / "gameinfo.txt", R"("GameInfo" { FileSystem { SearchPaths { game hl2/hl2_misc.vpk } } })");
    write_text_file(ep2_dir / "gameinfo.txt", R"("GameInfo" { FileSystem { SearchPaths { game ep2/bonus.vpk } } })");
    write_binary_file(ep2_dir / "bonus_dir.vpk", build_minimal_vpk_v2({ { "maps", "bonus" } }));
    write_text_file(ep2_dir / "maps" / "hl2_only_map.bsp", "BSP");
    CHECK(slw::vfs::resolve_map_game_dir(hl2_dir, "bonus").game_dir == ep2_dir);
    CHECK(slw::vfs::resolve_map_game_dir(hl2_dir, "hl2_only_map").game_dir == hl2_dir);
}
