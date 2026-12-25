#include "slw/formats/keyvalues.hpp"
#include "slw/formats/vmt.hpp"

#include <cstddef>
#include <cstdint>
#include <string_view>

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    std::string_view text(reinterpret_cast<const char*>(data), size);
    (void)slw::formats::parse_key_values(text, 32);
    (void)slw::formats::parse_vmt_raw(text, "materials/fuzz.vmt");
    return 0;
}
