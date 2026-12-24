#include "slw/vfs/vpk.hpp"

#include <cstddef>
#include <cstdint>
#include <span>

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    auto bytes = std::as_bytes(std::span<const uint8_t>(data, size));
    auto archive = slw::vfs::VpkArchive::ParseFromMemory(bytes);
    if (archive) {
        (*archive)->ForEachFile([&](std::string_view path) {
            (void)(*archive)->ReadFile(path);
        });
    }
    return 0;
}
