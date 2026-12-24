#include "slw/vfs/lzma.hpp"
#include "slw/vfs/pakfile.hpp"

#include <cstddef>
#include <cstdint>
#include <span>

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    auto bytes = std::as_bytes(std::span<const uint8_t>(data, size));

    // Fuzz BSP LZMA lump decoder with tight 4 MiB output cap
    (void)slw::vfs::DecompressSourceLzmaLump(bytes, 4ull * 1024ull * 1024ull);

    // Fuzz ZIP pakfile parser (Stored, Deflate, Method 14 LZMA)
    auto pak = slw::vfs::PakfileArchive::OpenNonOwning(bytes);
    if (pak) {
        (*pak)->ForEachFile([&](std::string_view path) {
            (void)(*pak)->ReadFile(path);
        });
    }
    return 0;
}
