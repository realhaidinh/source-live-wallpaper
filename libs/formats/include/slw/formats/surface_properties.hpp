#pragma once

#include "slw/core/error.hpp"
#include "slw/core/hash.hpp"
#include "slw/vfs/vfs.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>

namespace slw::formats {

enum class AcousticMaterialPreset : uint8_t {
    Generic = 0,
    Concrete = 1,
    Brick = 2,
    Metal = 3,
    Wood = 4,
    Glass = 5,
    Plaster = 6,
    Dirt = 7,
    Grass = 8,
    Carpet = 9,
    Gravel = 10,
    Water = 11,
};

struct SurfacePropertyDef {
    std::string name;
    std::string base;
    AcousticMaterialPreset acoustic_preset = AcousticMaterialPreset::Generic;
    std::string step_left;
    std::string step_right;
    std::string run_left;
    std::string run_right;
    std::string impact_soft;
    std::string impact_hard;
};

[[nodiscard]] AcousticMaterialPreset classify_acoustic_preset(std::string_view surface_name) noexcept;

class SurfacePropertyTable {
public:
    void clear() { m_entries.clear(); }
    [[nodiscard]] bool empty() const noexcept { return m_entries.empty(); }
    [[nodiscard]] size_t size() const noexcept { return m_entries.size(); }

    void insert_or_replace(SurfacePropertyDef def);
    void resolve_inheritance(uint32_t max_depth = 8u);

    [[nodiscard]] const SurfacePropertyDef* find(std::string_view name) const noexcept;
    [[nodiscard]] AcousticMaterialPreset resolve_acoustic_preset(std::string_view name) const noexcept;
    [[nodiscard]] std::string_view resolve_footstep_sound(std::string_view surface_name, bool is_left,
                                                          bool is_running = false) const noexcept;

private:
    std::unordered_map<std::string, SurfacePropertyDef, util::TransparentStringHash, std::equal_to<>> m_entries;
};

[[nodiscard]] VoidResult parse_surface_properties_file(std::string_view text, SurfacePropertyTable& out);

[[nodiscard]] Result<SurfacePropertyTable> load_surface_properties_from_vfs(const vfs::FileSystem& vfs);

} // namespace slw::formats
