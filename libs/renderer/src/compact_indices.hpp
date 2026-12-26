#pragma once

#include "slw/scene/scene_ir.hpp"

#include <algorithm>
#include <cstdint>
#include <span>
#include <vector>

namespace slw::renderer::detail {

struct CompactIndices {
    std::vector<uint16_t> indices;
    std::vector<int32_t> vertex_offsets;
};

// An empty result keeps the original 32-bit buffer. The scene and its serialized indices never change.
inline CompactIndices compact_indices(std::span<const uint32_t> src, std::span<const scene::PropBatch> batches = {},
                                      bool skinned = false) {
    CompactIndices result;
    if (std::ranges::all_of(src, [](uint32_t i) { return i <= UINT16_MAX; })) {
        result.indices.reserve(src.size());
        for (const auto i : src)
            result.indices.push_back(static_cast<uint16_t>(i));
        return result;
    }
    if (batches.empty()) return {};

    // Large prop buffers concatenate meshes. Preserve firstIndex and use Vulkan's signed vertexOffset
    // to address each mesh relative to its smallest vertex. Fall back for overlapping or unsorted ranges.
    result.indices.resize(src.size());
    result.vertex_offsets.resize(batches.size());
    size_t end = 0;
    for (size_t i = 0; i < batches.size(); ++i) {
        const auto& batch = batches[i];
        if (batch.is_skinned != skinned || !batch.index_count) continue;
        const size_t first = batch.first_index;
        if (first < end || first > src.size() || batch.index_count > src.size() - first) return {};
        const auto range = src.subspan(first, batch.index_count);
        const auto [lo, hi] = std::ranges::minmax(range);
        if (hi > INT32_MAX || hi - lo > UINT16_MAX) return {};
        result.vertex_offsets[i] = static_cast<int32_t>(lo);
        for (size_t j = 0; j < range.size(); ++j)
            result.indices[first + j] = static_cast<uint16_t>(range[j] - lo);
        end = first + range.size();
    }
    return result;
}

} // namespace slw::renderer::detail
