#include "slw/formats/phy.hpp"
#include "slw/core/binary_reader.hpp"
#include "slw/formats/keyvalues.hpp"
#include <cmath>
#include <glm/common.hpp>
#include <glm/vector_relational.hpp>
#include <unordered_set>

namespace slw::formats {
namespace {
using Bytes = std::span<const std::byte>;
using util::read_le;

// IVP compact surface. Internal nodes have a relative right child and an
// implicit adjacent left child. Only terminal ledges are actual convexes.
bool decode_tree(Bytes surface, CollisionData& out) {
    if (surface.size() < 48) return false;
    std::vector<size_t> pending{ read_le<uint32_t>(surface, 32) };
    std::unordered_set<size_t> visited;
    size_t budget = surface.size() / 2;
    while (!pending.empty()) {
        const size_t node = pending.back();
        pending.pop_back();
        if (!util::has_range(surface, node, 28) || !visited.insert(node).second || visited.size() > 65536) return false;
        const auto right = read_le<uint32_t>(surface, node);
        if (right) {
            if (right < 56 || right > surface.size() - node) return false;
            pending.push_back(node + right);
            pending.push_back(node + 28);
            continue;
        }
        const int64_t offset = static_cast<int64_t>(node) + read_le<int32_t>(surface, node + 4);
        if (offset < 0 || !util::has_range(surface, static_cast<size_t>(offset), 16)) return false;
        const size_t ledge = static_cast<size_t>(offset);
        const size_t vertex_offset = read_le<uint32_t>(surface, ledge);
        const size_t count = read_le<uint16_t>(surface, ledge + 12);
        if (vertex_offset > surface.size() - ledge || count > budget || count > 8192 ||
            !util::has_array_range(surface, ledge + 16, count, 16))
            return false;
        budget -= count;
        const auto vertices = surface.subspan(ledge + vertex_offset);
        const auto first = out.points.size();
        std::unordered_set<uint16_t> seen;
        for (size_t i = 0; i < count; ++i)
            for (size_t edge = 0; edge < 3; ++edge) {
                const auto idx = read_le<uint16_t>(surface, ledge + 16 + i * 16 + 4 + edge * 4);
                if (!seen.insert(idx).second) continue;
                const size_t v = size_t(idx) * 16;
                if (!util::has_range(vertices, v, 12) || out.points.size() >= 4000000) return false;
                // IVP axes are (Source X, -Source Z, Source Y), in metres.
                glm::vec3 p{ read_le<float>(vertices, v), read_le<float>(vertices, v + 8),
                             -read_le<float>(vertices, v + 4) };
                if (!(glm::all(glm::lessThan(glm::abs(p), glm::vec3(4096.f))))) return false;
                out.points.push_back(p / 0.0254f);
            }
        if (seen.size() >= 4)
            out.hulls.push_back({ static_cast<uint32_t>(first), static_cast<uint32_t>(seen.size()) });
        else
            out.points.resize(first);
    }
    return true;
}

Solid append_solid(Bytes bytes, CollisionData& out) {
    if (bytes.size() < 28 || read_le<uint32_t>(bytes, 0) != 0x59485056 || read_le<uint16_t>(bytes, 6) != 0) return {};
    const auto size = read_le<uint32_t>(bytes, 8);
    if (!util::has_range(bytes, 28, size)) return {};
    const auto first = out.hulls.size(), start = out.points.size();
    if (!decode_tree(bytes.subspan(28, size), out)) {
        out.points.resize(start);
        out.hulls.resize(first);
        return {};
    }
    return { static_cast<uint32_t>(first), static_cast<uint32_t>(out.hulls.size() - first) };
}

float mass_from_keys(Bytes keys) {
    auto kv = parse_key_values_multi(util::read_cstr_bounded(keys, 0, 1024 * 1024));
    if (kv && !kv->empty()) return kv->front().find_float("mass").value_or(0.f);
    return 0;
}
} // namespace

Solid append_model_phy(Bytes data, CollisionData& out) {
    if (data.size() < 20 || read_le<uint32_t>(data, 0) != 16 || read_le<uint32_t>(data, 8) != 1) return {};
    const size_t size = read_le<uint32_t>(data, 16);
    if (!util::has_range(data, 20, size)) return {};
    auto solid = append_solid(data.subspan(20, size), out);
    solid.mass = mass_from_keys(data.subspan(20 + size));
    return solid;
}

void append_bsp_phy(Bytes data, CollisionData& out, std::vector<Solid>& models) {
    while (data.size() >= 16) {
        const size_t model = read_le<uint32_t>(data, 0);
        const size_t size = read_le<uint32_t>(data, 4), text = read_le<uint32_t>(data, 8);
        const auto count = read_le<uint32_t>(data, 12);
        if (model >= models.size() || !util::has_range(data, 16, size) || !util::has_range(data, 16 + size, text))
            return;
        auto solids = data.subspan(16, size);
        const auto keys = data.subspan(16 + size, text);
        data = data.subspan(16 + size + text);
        if (count == 0 || count > 4096 || solids.size() < 4) continue;
        // World solids are grouped by contents. Exclude water, triggers and clip-only volumes.
        size_t index = 0;
        if (model == 0) {
            auto kv = parse_key_values_multi(util::read_cstr_bounded(keys, 0, 1024 * 1024));
            if (!kv) continue;
            index = count;
            for (const auto& section : *kv)
                if (section.key == "staticsolid" && (section.find_int("contents").value_or(0) & 1)) {
                    index = static_cast<uint32_t>(section.find_int("index").value_or(-1));
                    break;
                }
        }
        if (index >= count) continue;
        for (size_t i = 0; i <= index; ++i) {
            if (solids.size() < 4) break;
            const size_t n = read_le<uint32_t>(solids, 0);
            if (!util::has_range(solids, 4, n)) break;
            if (i == index) {
                models[model] = append_solid(solids.subspan(4, n), out);
                if (model) models[model].mass = mass_from_keys(keys);
            }
            solids = solids.subspan(4 + n);
        }
    }
}
} // namespace slw::formats
