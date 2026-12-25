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
    opt.max_lump_bytes = 4ull * 1024ull * 1024ull;
    opt.max_pvs_table_bytes = 4ull * 1024ull * 1024ull;

    if (auto bsp = slw::formats::parse_bsp(bytes, opt)) {
        (void)bsp->find_leaf_for_point({ 0.0f, 0.0f, 0.0f });
        (void)bsp->visibility.is_cluster_visible(0, 0);
        (void)slw::formats::resolve_initial_camera(bsp->entities);
        (void)slw::formats::extract_sky_camera(bsp->entities);
        (void)slw::formats::collect_renderable_brush_entities(bsp->entities);
        if (!bsp->faces.empty()) {
            (void)bsp->get_face_material_name(bsp->faces[0]);
        }
    }

    // 2. Also fuzz entity text parser directly on arbitrary bytes
    std::string_view as_text(reinterpret_cast<const char*>(data), size);
    (void)slw::formats::parse_entity_lump(as_text);

    return 0;
}
