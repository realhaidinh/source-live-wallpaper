#include "slw/formats/vtf.hpp"

#include <cstddef>
#include <cstdint>
#include <span>

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    auto bytes = std::as_bytes(std::span<const uint8_t>(data, size));
    slw::formats::VtfDecodeOptions opt{};
    opt.decodeAllFrames = false;
    opt.maxDecodedBytes = 4ull * 1024ull * 1024ull;
    (void)slw::formats::ParseVtf(bytes, opt);
    return 0;
}
