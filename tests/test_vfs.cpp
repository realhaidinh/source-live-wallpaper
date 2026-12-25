#include <doctest/doctest.h>

#include "slw/core/thread_pool.hpp"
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

void AppendU16LE(std::vector<std::byte>& buf, uint16_t v) {
    buf.push_back(static_cast<std::byte>(v & 0xFFu));
    buf.push_back(static_cast<std::byte>((v >> 8u) & 0xFFu));
}

void AppendU32LE(std::vector<std::byte>& buf, uint32_t v) {
    buf.push_back(static_cast<std::byte>(v & 0xFFu));
    buf.push_back(static_cast<std::byte>((v >> 8u) & 0xFFu));
    buf.push_back(static_cast<std::byte>((v >> 16u) & 0xFFu));
    buf.push_back(static_cast<std::byte>((v >> 24u) & 0xFFu));
}

void AppendCString(std::vector<std::byte>& buf, std::string_view s) {
    for (char c : s) buf.push_back(static_cast<std::byte>(c));
    buf.push_back(std::byte{ 0 });
}

void AppendBytes(std::vector<std::byte>& buf, std::span<const std::byte> data) {
    buf.insert(buf.end(), data.begin(), data.end());
}

std::vector<std::byte> StrToBytes(std::string_view s) {
    std::vector<std::byte> out(s.size());
    std::memcpy(out.data(), s.data(), s.size());
    return out;
}

std::string BytesToStr(std::span<const std::byte> b) {
    return std::string(reinterpret_cast<const char*>(b.data()), b.size());
}

uint32_t CalcCrc32(std::span<const std::byte> data) {
    return static_cast<uint32_t>(
        mz_crc32(MZ_CRC32_INIT, reinterpret_cast<const unsigned char*>(data.data()), data.size()));
}

// Encodes raw LZMA1 stream with or without end-of-payload marker (EOPM) via LZMA_FILTER_LZMA1EXT.
struct EncodedLzma {
    std::byte props[5]{};
    std::vector<std::byte> stream;
};

EncodedLzma EncodeLzma1(std::span<const std::byte> plain, bool writeEopm) {
    lzma_options_lzma opt{};
    REQUIRE(!lzma_lzma_preset(&opt, LZMA_PRESET_DEFAULT));
    opt.ext_flags = writeEopm ? LZMA_LZMA1EXT_ALLOW_EOPM : 0u;

    lzma_filter filters[2] = {
        { LZMA_FILTER_LZMA1EXT, &opt },
        { LZMA_VLI_UNKNOWN, nullptr }
    };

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
    const size_t totalOut = enc.total_out;
    lzma_end(&enc);

    REQUIRE(r == LZMA_STREAM_END);
    res.stream.resize(totalOut);
    return res;
}

// Builds a minimal valid single-file ZIP archive with arbitrary compression method & payload.
std::vector<std::byte> BuildSingleEntryZip(
    std::string_view filename,
    uint16_t method,
    std::span<const std::byte> compressedPayload,
    uint32_t uncompressedSize,
    uint32_t crc32) {

    std::vector<std::byte> zip;

    // Local File Header
    const uint32_t lfhOffset = 0;
    AppendU32LE(zip, 0x04034B50u);
    AppendU16LE(zip, 63u); // version needed (6.3 for LZMA)
    AppendU16LE(zip, 0u);  // flags
    AppendU16LE(zip, method);
    AppendU16LE(zip, 0u);  // mod time
    AppendU16LE(zip, 0u);  // mod date
    AppendU32LE(zip, crc32);
    AppendU32LE(zip, static_cast<uint32_t>(compressedPayload.size()));
    AppendU32LE(zip, uncompressedSize);
    AppendU16LE(zip, static_cast<uint16_t>(filename.size()));
    AppendU16LE(zip, 0u);  // extra len
    for (char c : filename) zip.push_back(static_cast<std::byte>(c));
    AppendBytes(zip, compressedPayload);

    // Central Directory Header
    const uint32_t cdOffset = static_cast<uint32_t>(zip.size());
    AppendU32LE(zip, 0x02014B50u);
    AppendU16LE(zip, 63u); // version made by
    AppendU16LE(zip, 63u); // version needed
    AppendU16LE(zip, 0u);  // flags
    AppendU16LE(zip, method);
    AppendU16LE(zip, 0u);
    AppendU16LE(zip, 0u);
    AppendU32LE(zip, crc32);
    AppendU32LE(zip, static_cast<uint32_t>(compressedPayload.size()));
    AppendU32LE(zip, uncompressedSize);
    AppendU16LE(zip, static_cast<uint16_t>(filename.size()));
    AppendU16LE(zip, 0u);  // extra
    AppendU16LE(zip, 0u);  // comment
    AppendU16LE(zip, 0u);  // disk start
    AppendU16LE(zip, 0u);  // internal attr
    AppendU32LE(zip, 0u);  // external attr
    AppendU32LE(zip, lfhOffset);
    for (char c : filename) zip.push_back(static_cast<std::byte>(c));
    const uint32_t cdSize = static_cast<uint32_t>(zip.size()) - cdOffset;

    // End of Central Directory
    AppendU32LE(zip, 0x06054B50u);
    AppendU16LE(zip, 0u);
    AppendU16LE(zip, 0u);
    AppendU16LE(zip, 1u);
    AppendU16LE(zip, 1u);
    AppendU32LE(zip, cdSize);
    AppendU32LE(zip, cdOffset);
    AppendU16LE(zip, 0u);

    return zip;
}

struct TempDirGuard {
    std::filesystem::path path;
    explicit TempDirGuard(std::string_view tag) {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        path = std::filesystem::temp_directory_path() /
               ("slw_test_" + std::string(tag) + "_" + std::to_string(stamp));
        std::filesystem::create_directories(path);
    }
    ~TempDirGuard() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

void WriteBinaryFile(const std::filesystem::path& path, std::span<const std::byte> data) {
    std::filesystem::create_directories(path.parent_path());
    std::ofstream ofs(path, std::ios::out | std::ios::binary);
    REQUIRE(ofs.is_open());
    ofs.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
}

void WriteTextFile(const std::filesystem::path& path, std::string_view text) {
    WriteBinaryFile(path, StrToBytes(text));
}

} // namespace

TEST_CASE("Steam libraryfolders.vdf and appmanifest_220.acf parsing") {
    constexpr std::string_view kModernVdf = R"(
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

    auto libs = slw::vfs::ParseLibraryFoldersVdf(kModernVdf);
    REQUIRE(libs.size() == 2);
    CHECK(libs[0].string() == R"(C:\Program Files (x86)\Steam)");
    CHECK(libs[1].string() == R"(E:\SteamLibrary)");

    constexpr std::string_view kAcf = R"(
        "AppState"
        {
            "appid"         "220"
            "name"          "Half-Life 2"
            "installdir"    "Half-Life 2"
        }
    )";

    auto installDir = slw::vfs::ParseAppManifestInstallDir(kAcf);
    REQUIRE(installDir.has_value());
    CHECK(*installDir == "Half-Life 2");
}

TEST_CASE("gameinfo.txt SearchPaths parsing and token resolution") {
    constexpr std::string_view kGameInfo = R"(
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

    const std::filesystem::path gameDir = std::filesystem::path("root_game") / "Half-Life 2" / "hl2";
    auto entries = slw::vfs::ParseGameInfoSearchPaths(kGameInfo, gameDir);
    REQUIRE(entries.has_value());
    // gamebin should be filtered out -> 6 entries remain
    REQUIRE(entries->size() == 6);

    CHECK((*entries)[0].isWildcard == true);
    CHECK((*entries)[0].resolved == (gameDir / "custom").lexically_normal());
    CHECK((*entries)[1].resolved == (gameDir / "hl2_pak.vpk").lexically_normal());
    CHECK((*entries)[2].resolved == (gameDir / "hl2_textures.vpk").lexically_normal());
    CHECK((*entries)[3].resolved == (gameDir.parent_path() / "platform" / "platform_misc.vpk").lexically_normal());
    CHECK((*entries)[4].resolved == gameDir.lexically_normal());
    CHECK((*entries)[5].resolved == gameDir.lexically_normal());
}

TEST_CASE("LZMA decompression (Source lump & ZIP Method 14, with and without EOPM)") {
    const auto plain = StrToBytes(
        "LightmappedGeneric { $basetexture brick/brickwall001a } repeated repeated repeated 1234567890!");

    for (bool withEopm : { false, true }) {
        CAPTURE(withEopm);
        const EncodedLzma enc = EncodeLzma1(plain, withEopm);

        // 1. Source BSP LZMA lump format
        std::vector<std::byte> lump;
        lump.push_back(std::byte{ 'L' });
        lump.push_back(std::byte{ 'Z' });
        lump.push_back(std::byte{ 'M' });
        lump.push_back(std::byte{ 'A' });
        AppendU32LE(lump, static_cast<uint32_t>(plain.size()));
        AppendU32LE(lump, static_cast<uint32_t>(enc.stream.size()));
        AppendBytes(lump, enc.props);
        AppendBytes(lump, enc.stream);

        auto decLump = slw::vfs::DecompressSourceLzmaLump(lump);
        REQUIRE(decLump.has_value());
        CHECK(*decLump == plain);

        // 2. ZIP Method 14 inside PakfileArchive
        std::vector<std::byte> method14Payload;
        AppendU16LE(method14Payload, 0x0914u); // SDK version
        AppendU16LE(method14Payload, 5u);      // props size
        AppendBytes(method14Payload, enc.props);
        AppendBytes(method14Payload, enc.stream);

        const auto zipBytes = BuildSingleEntryZip(
            "materials/maps/test/cubemap01.vmt",
            14u,
            method14Payload,
            static_cast<uint32_t>(plain.size()),
            CalcCrc32(plain));

        auto pak = slw::vfs::PakfileArchive::OpenFromMemory(zipBytes);
        REQUIRE(pak.has_value());
        CHECK((*pak)->Contains("materials/maps/test/cubemap01.vmt"));

        auto extracted = (*pak)->ReadFile("materials/maps/test/cubemap01.vmt");
        REQUIRE(extracted.has_value());
        CHECK(*extracted == plain);
    }
}

TEST_CASE("PakfileArchive Stored(0) and Deflate(8) via miniz") {
    const auto storedContent = StrToBytes("stored_payload_data");
    const auto deflateContent = StrToBytes("deflate_payload_data_repeated_repeated_repeated_repeated!");

    mz_zip_archive writer{};
    mz_zip_zero_struct(&writer);
    REQUIRE(mz_zip_writer_init_heap(&writer, 0, 0) == MZ_TRUE);
    REQUIRE(mz_zip_writer_add_mem(
        &writer, "materials/A.VMT", storedContent.data(), storedContent.size(), MZ_NO_COMPRESSION) == MZ_TRUE);
    REQUIRE(mz_zip_writer_add_mem(
        &writer, "materials/B.VMT", deflateContent.data(), deflateContent.size(), MZ_BEST_COMPRESSION) == MZ_TRUE);

    void* heapBuf = nullptr;
    size_t heapSize = 0;
    REQUIRE(mz_zip_writer_finalize_heap_archive(&writer, &heapBuf, &heapSize) == MZ_TRUE);
    REQUIRE(mz_zip_writer_end(&writer) == MZ_TRUE);

    std::vector<std::byte> zipBytes(heapSize);
    std::memcpy(zipBytes.data(), heapBuf, heapSize);
    mz_free(heapBuf);

    auto pak = slw::vfs::PakfileArchive::OpenFromMemory(std::move(zipBytes));
    REQUIRE(pak.has_value());
    CHECK((*pak)->FileCount() == 2);

    auto a = (*pak)->ReadFile("materials/a.vmt");
    REQUIRE(a.has_value());
    CHECK(*a == storedContent);

    auto b = (*pak)->ReadFile("materials/b.vmt");
    REQUIRE(b.has_value());
    CHECK(*b == deflateContent);
}

TEST_CASE("VPK v2 archive parsing: preload + embedded + external chunk + bounds checks") {
    const auto preloadPart = StrToBytes("PRELOAD_");
    const auto embeddedTail = StrToBytes("EMBEDDED_BODY");
    auto fullEmbedded = preloadPart;
    AppendBytes(fullEmbedded, embeddedTail);

    const auto externalContent = StrToBytes("EXTERNAL_CHUNK_000_DATA");

    // Build VPK directory tree:
    //   ext="vmt", dir="materials/brick", name="wall01" -> preload + embedded (0x7FFF)
    //   ext="txt", dir=" ", name="rootfile" -> external archive 0
    std::vector<std::byte> tree;
    AppendCString(tree, "vmt");
    AppendCString(tree, "materials/brick");
    AppendCString(tree, "wall01");
    AppendU32LE(tree, CalcCrc32(fullEmbedded));
    AppendU16LE(tree, static_cast<uint16_t>(preloadPart.size()));
    AppendU16LE(tree, slw::vfs::VpkArchive::kEmbeddedArchiveIndex);
    AppendU32LE(tree, 0u); // entryOffset in embedded section
    AppendU32LE(tree, static_cast<uint32_t>(embeddedTail.size()));
    AppendU16LE(tree, 0xFFFFu);
    AppendBytes(tree, preloadPart);
    AppendCString(tree, ""); // end files
    AppendCString(tree, ""); // end dirs for vmt

    AppendCString(tree, "txt");
    AppendCString(tree, " ");
    AppendCString(tree, "rootfile");
    AppendU32LE(tree, CalcCrc32(externalContent));
    AppendU16LE(tree, 0u);
    AppendU16LE(tree, 0u); // _000.vpk
    AppendU32LE(tree, 4u); // non-zero offset in chunk
    AppendU32LE(tree, static_cast<uint32_t>(externalContent.size()));
    AppendU16LE(tree, 0xFFFFu);
    AppendCString(tree, ""); // end files
    AppendCString(tree, ""); // end dirs for txt

    AppendCString(tree, ""); // end extensions

    // Build VPK v2 header (28 bytes)
    std::vector<std::byte> vpkDir;
    AppendU32LE(vpkDir, slw::vfs::VpkArchive::kSignature);
    AppendU32LE(vpkDir, 2u); // version 2
    AppendU32LE(vpkDir, static_cast<uint32_t>(tree.size()));
    AppendU32LE(vpkDir, static_cast<uint32_t>(embeddedTail.size()));
    AppendU32LE(vpkDir, 0u); // archiveMd5SectionSize
    AppendU32LE(vpkDir, 0u); // otherMd5SectionSize
    AppendU32LE(vpkDir, 0u); // signatureSectionSize
    AppendBytes(vpkDir, tree);
    AppendBytes(vpkDir, embeddedTail);

    TempDirGuard tmp("vpk");
    const auto dirPath = tmp.path / "test_misc_dir.vpk";
    const auto chunkPath = tmp.path / "test_misc_000.vpk";
    WriteBinaryFile(dirPath, vpkDir);

    std::vector<std::byte> chunkBytes(4, std::byte{ 0xAA });
    AppendBytes(chunkBytes, externalContent);
    WriteBinaryFile(chunkPath, chunkBytes);

    auto vpk = slw::vfs::VpkArchive::Open(dirPath);
    REQUIRE(vpk.has_value());
    CHECK((*vpk)->Version() == 2);
    CHECK((*vpk)->FileCount() == 2);

    auto r1 = (*vpk)->ReadFile("materials/brick/wall01.vmt");
    REQUIRE(r1.has_value());
    CHECK(BytesToStr(*r1) == "PRELOAD_EMBEDDED_BODY");

    auto r2 = (*vpk)->ReadFile("rootfile.txt");
    REQUIRE(r2.has_value());
    CHECK(BytesToStr(*r2) == "EXTERNAL_CHUNK_000_DATA");

    // Truncated VPK rejected
    std::vector<std::byte> truncated(vpkDir.begin(), vpkDir.begin() + 20);
    CHECK(!slw::vfs::VpkArchive::ParseFromMemory(truncated).has_value());
}

TEST_CASE("Multi-layer FileSystem priority, pakfile unmount isolation, and concurrent reads") {
    TempDirGuard tmp("vfs_layers");
    const auto overrideDir = tmp.path / "override";
    const auto gameLooseDir = tmp.path / "game_loose";

    WriteTextFile(overrideDir / "materials" / "shared.vmt", "FROM_OVERRIDE");
    WriteTextFile(gameLooseDir / "materials" / "shared.vmt", "FROM_GAME");
    WriteTextFile(gameLooseDir / "materials" / "pak_override.vmt", "FROM_GAME");
    WriteTextFile(gameLooseDir / "materials" / "game_only.vmt", "GAME_ONLY_VALUE");

    const auto pakAVal = StrToBytes("FROM_PAK_A");
    const auto pakAZip = BuildSingleEntryZip(
        "materials/pak_override.vmt", 0u, pakAVal, static_cast<uint32_t>(pakAVal.size()), CalcCrc32(pakAVal));

    const auto pakBVal = StrToBytes("FROM_PAK_B");
    const auto pakBZip = BuildSingleEntryZip(
        "materials/map_b_only.vmt", 0u, pakBVal, static_cast<uint32_t>(pakBVal.size()), CalcCrc32(pakBVal));

    slw::vfs::FileSystem vfs;
    const auto gameId = vfs.AddGameLooseDir(gameLooseDir);
    const auto overrideId = vfs.AddUserOverrideDir(overrideDir);
    auto pakAId = vfs.MountPakfile(pakAZip);
    REQUIRE(pakAId.has_value());

    // Priority: Override > Pakfile > Game
    auto rOverride = vfs.ReadFile(R"(Materials\SHARED.VMT)");
    REQUIRE(rOverride.has_value());
    CHECK(BytesToStr(rOverride->data) == "FROM_OVERRIDE");
    CHECK(rOverride->sourceId == overrideId);
    CHECK(rOverride->layerKind == slw::vfs::MountLayerKind::UserOverride);

    auto rPakA = vfs.ReadFile("materials/pak_override.vmt");
    REQUIRE(rPakA.has_value());
    CHECK(BytesToStr(rPakA->data) == "FROM_PAK_A");
    CHECK(rPakA->sourceId == *pakAId);
    CHECK(rPakA->layerKind == slw::vfs::MountLayerKind::BspPakfile);

    // Concurrent multi-threaded read check (TSan target)
    slw::ThreadPool pool(4);
    std::atomic<uint32_t> okCount{ 0 };
    pool.ParallelFor(200, 10, slw::JobPriority::High, [&](uint32_t begin, uint32_t end) {
        for (uint32_t i = begin; i < end; ++i) {
            auto r = vfs.ReadFile((i % 2 == 0) ? "materials/pak_override.vmt" : "materials/game_only.vmt");
            if (r.has_value()) {
                okCount.fetch_add(1, std::memory_order_relaxed);
            }
        }
    });
    CHECK(okCount.load() == 200);

    // Mounting Map B pakfile automatically unmounts Map A pakfile and rotates MountSourceId
    auto pakBId = vfs.MountPakfile(pakBZip);
    REQUIRE(pakBId.has_value());
    CHECK(*pakBId != *pakAId);
    CHECK(vfs.Exists("materials/map_b_only.vmt"));

    auto rAfterSwap = vfs.ReadFile("materials/pak_override.vmt");
    REQUIRE(rAfterSwap.has_value());
    CHECK(BytesToStr(rAfterSwap->data) == "FROM_GAME");
    CHECK(rAfterSwap->sourceId == gameId);

    // Unmounting pakfile completely removes map B entries
    vfs.UnmountPakfile();
    CHECK(vfs.ActivePakfileSourceId() == 0);
    CHECK(!vfs.Exists("materials/map_b_only.vmt"));
}

TEST_CASE("Optional real HL2 installation smoke test (skipped if HL2 not installed)") {
    auto hl2Dir = slw::vfs::FindHl2GameDir();
    if (!hl2Dir) {
        return; // Clean skip on CI / machines without Half-Life 2
    }

    slw::vfs::FileSystem vfs;
    auto mountRes = vfs.MountGameDirectory(*hl2Dir);
    REQUIRE(mountRes.has_value());
    CHECK(vfs.GameMountCount() > 0);
    CHECK(vfs.Exists("maps/background05.bsp"));

    auto bspData = vfs.ReadFile("maps/background05.bsp");
    REQUIRE(bspData.has_value());
    CHECK(bspData->data.size() > 1024);

    // Verify reading assets packed inside HL2 VPK archives (hl2_misc_dir.vpk & hl2_textures_dir.vpk)
    auto vmt = vfs.ReadFile("materials/brick/brickwall001a.vmt");
    REQUIRE(vmt.has_value());
    CHECK(vmt->layerKind == slw::vfs::MountLayerKind::GameVpk);
    CHECK(!vmt->data.empty());

    auto vtf = vfs.ReadFile("materials/brick/brickwall001a.vtf");
    REQUIRE(vtf.has_value());
    CHECK(vtf->layerKind == slw::vfs::MountLayerKind::GameVpk);
    CHECK(vtf->data.size() >= 64);

    // M8: Verify ListFiles discovers HL2 background maps and ComputeMountFingerprint is deterministic
    auto maps = vfs.ListFiles("maps/", ".bsp");
    CHECK(maps.size() >= 7);
    CHECK(std::find(maps.begin(), maps.end(), "maps/background01.bsp") != maps.end());
    CHECK(std::find(maps.begin(), maps.end(), "maps/background07.bsp") != maps.end());

    const uint64_t fp1 = vfs.ComputeMountFingerprint("maps/background01.bsp");
    const uint64_t fp2 = vfs.ComputeMountFingerprint("maps/background01.bsp");
    const uint64_t fp3 = vfs.ComputeMountFingerprint("maps/background02.bsp");
    CHECK(fp1 == fp2);
    CHECK(fp1 != fp3);
}
