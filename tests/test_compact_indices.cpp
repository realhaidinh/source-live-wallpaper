#include <doctest/doctest.h>

#include "../libs/renderer/src/compact_indices.hpp"
#include "../libs/renderer/src/monitor_light_culling.hpp"
#include "../libs/renderer/src/shadow_cascade.hpp"

#include <array>
#include <limits>

#include <glm/gtc/matrix_transform.hpp>

using slw::renderer::detail::compact_indices;
using slw::scene::PropBatch;

TEST_CASE("Opaque shadow draw merging preserves index gaps and primitive boundaries") {
    using slw::renderer::detail::can_merge_shadow_ranges;
    constexpr auto max = std::numeric_limits<uint32_t>::max();
    CHECK(can_merge_shadow_ranges(7, 6, 13, 9));
    CHECK_FALSE(can_merge_shadow_ranges(7, 6, 16, 9));
    CHECK_FALSE(can_merge_shadow_ranges(7, 6, 10, 9));
    CHECK_FALSE(can_merge_shadow_ranges(7, 5, 12, 9));
    CHECK_FALSE(can_merge_shadow_ranges(max - 2, 3, 0, 3));
    CHECK_FALSE(can_merge_shadow_ranges(0, max, max, 3));
}

TEST_CASE("Sun cascade projection moves in whole shadow texels") {
    const auto basis = slw::math::qangle_to_basis(glm::vec3(0.0f));
    const glm::vec3 sun(1.0f, 2.0f, 3.0f);
    constexpr uint32_t resolution = 1024;
    const auto project = [&](glm::vec3 offset) {
        // Start with the slice midpoint at the world origin, exactly on the light grid.
        return slw::renderer::detail::build_ortho_csm_matrix(offset - basis.forward * 202.0f, basis, 1.5f, 90.0f, 4.0f,
                                                             400.0f, sun, resolution);
    };
    const glm::mat4 start = project(glm::vec3(0.0f));
    const float texel_ndc = 2.0f / resolution;
    for (int axis = 0; axis < 2; ++axis) {
        const glm::vec3 row(start[0][axis], start[1][axis], start[2][axis]);
        const glm::vec3 step = row * (texel_ndc / glm::dot(row, row));
        CHECK(project(step * 0.4f)[3][axis] == start[3][axis]);
        CHECK(project(step * 0.6f)[3][axis] == doctest::Approx(start[3][axis] - texel_ndc));
        CHECK(project(step * -0.6f)[3][axis] == doctest::Approx(start[3][axis] + texel_ndc));
    }
}

TEST_CASE("Monitor light culling retains intersecting and unbounded lights") {
    const auto projection = glm::perspectiveRH_ZO(glm::radians(60.0f), 1.0f, 1.0f, 100.0f);
    const auto frustum = slw::scene::FrustumPlanes::from_view_proj_vulkan_zo(projection);
    using slw::renderer::detail::monitor_light_may_contribute;
    CHECK(monitor_light_may_contribute(frustum, { 0.0f, 0.0f, -10.0f }, 1.0f, false));
    CHECK_FALSE(monitor_light_may_contribute(frustum, { 100.0f, 0.0f, -10.0f }, 1.0f, false));
    CHECK(monitor_light_may_contribute(frustum, { 100.0f, 0.0f, -10.0f }, 1.0f, true));
    CHECK(monitor_light_may_contribute(frustum, { 100.0f, 0.0f, -10.0f }, 0.0f, false));
    CHECK(monitor_light_may_contribute(frustum, { 100.0f, 0.0f, -10.0f }, std::numeric_limits<float>::quiet_NaN(),
                                       false));
    CHECK(monitor_light_may_contribute(frustum, { 6.5f, 0.0f, -10.0f }, 2.0f, false));
}

TEST_CASE("Index packing preserves the full unsigned 16-bit range") {
    const std::array<uint32_t, 3> indices{ 0, 65535, 1 };
    const auto packed = compact_indices(indices);
    REQUIRE(packed.indices.size() == indices.size());
    CHECK(packed.vertex_offsets.empty());
    CHECK(std::ranges::equal(packed.indices, indices));
    CHECK(compact_indices(std::array<uint32_t, 2>{ 0, 65536 }).indices.empty());
}

TEST_CASE("Index packing rebases independent static and skinned prop batches") {
    const std::array<uint32_t, 6> indices{ 10, 12, 11, 160000, 94465, 100000 };
    std::array<PropBatch, 3> batches{};
    for (auto& b : batches)
        b.index_count = 3;
    batches[1].is_skinned = true;
    batches[2].first_index = 3;
    const auto packed = compact_indices(indices, batches);
    REQUIRE(packed.indices.size() == indices.size());
    REQUIRE(packed.vertex_offsets.size() == batches.size());
    for (size_t i : { 0u, 2u }) {
        for (size_t j = batches[i].first_index; j < batches[i].first_index + 3u; ++j)
            CHECK(packed.indices[j] + static_cast<uint32_t>(packed.vertex_offsets[i]) == indices[j]);
    }
    const auto skin = compact_indices(std::span(indices).last(3), batches, true);
    REQUIRE(skin.indices.size() == 3u);
    REQUIRE(skin.vertex_offsets.size() == 3u);
    CHECK(skin.vertex_offsets[1] == 94465);
    CHECK(skin.indices[0] == UINT16_MAX);
}

TEST_CASE("Index packing falls back for wide or invalid prop ranges") {
    std::array<PropBatch, 2> batches{};
    batches[0].index_count = 2;
    const std::array<uint32_t, 2> indices{ 70000, 70001 };
    CHECK(compact_indices(std::array<uint32_t, 2>{ 0, 65536 }, batches).indices.empty());
    CHECK(compact_indices(std::array<uint32_t, 2>{ UINT32_MAX, UINT32_MAX }, batches).indices.empty());
    batches[1].index_count = 1;
    CHECK(compact_indices(indices, batches).indices.empty());
    batches[1].first_index = UINT32_MAX;
    CHECK(compact_indices(indices, batches).indices.empty());
}
