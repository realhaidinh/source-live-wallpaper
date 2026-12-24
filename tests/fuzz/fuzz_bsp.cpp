#include "slw/formats/bsp.hpp"
#include "slw/formats/entity.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    auto bytes = std::as_bytes(std::span<const uint8_t>(data, size));

    // 1. Fuzz full VBSP parser with tight fuzzing memory caps
    slw::formats::BspParseOptions opt{};
    opt.maxLumpBytes = 4ull * 1024ull * 1024ull;
    opt.maxPvsTableBytes = 4ull * 1024ull * 1024ull;

    if (auto bsp = slw::formats::ParseBsp(bytes, opt)) {
        (void)bsp->FindLeafForPoint({ 0.0f, 0.0f, 0.0f });
        (void)bsp->visibility.IsClusterVisible(0, 0);
        (void)slw::formats::ResolveInitialCamera(bsp->entities);
        (void)slw::formats::ExtractSkyCamera(bsp->entities);
        (void)slw::formats::CollectRenderableBrushEntities(bsp->entities);
        if (!bsp->faces.empty()) {
            (void)bsp->GetFaceMaterialName(bsp->faces[0]);
        }
    }

    // 2. Also fuzz entity text parser directly on arbitrary bytes
    std::string_view asText(reinterpret_cast<const char*>(data), size);
    (void)slw::formats::ParseEntityLump(asText);

    return 0;
}
