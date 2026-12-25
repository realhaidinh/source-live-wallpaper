#include "slw/vfs/vpk.hpp"

#include <cstddef>
#include <cstdint>
#include <span>

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    auto bytes = std::as_bytes(std::span<const uint8_t>(data, size));
    auto archive = slw::vfs::VpkArchive::parse_from_memory(bytes);
    if (archive) {
        (*archive)->for_each_file([&](std::string_view path) { (void)(*archive)->read_file(path); });
    }
    return 0;
}
