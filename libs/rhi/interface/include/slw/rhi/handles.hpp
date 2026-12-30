#pragma once

#include <cstdint>

namespace slw::rhi {

inline constexpr uint32_t k_invalid_bindless_index = UINT32_MAX;

template <typename Tag>
struct Handle {
    uint32_t index = 0;
    uint32_t generation = 0;

    [[nodiscard]] constexpr bool is_valid() const noexcept { return generation != 0; }
    constexpr bool operator==(const Handle&) const noexcept = default;
};

struct BufferTag {};
struct TextureTag {};
struct PipelineTag {};
struct AccelerationStructureTag {};
struct QueryPoolTag {};

using BufferHandle = Handle<BufferTag>;
using TextureHandle = Handle<TextureTag>;
using PipelineHandle = Handle<PipelineTag>;
using AccelerationStructureHandle = Handle<AccelerationStructureTag>;
using QueryPoolHandle = Handle<QueryPoolTag>;

} // namespace slw::rhi
