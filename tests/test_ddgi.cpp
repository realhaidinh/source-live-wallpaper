#include <doctest/doctest.h>

#include "ddgi_volume.hpp"

#include <glm/geometric.hpp>
#include <glm/matrix.hpp>

#include <cmath>

TEST_CASE("DDGI tier specifications return exact Low and High parameters") {
    using namespace slw::renderer::ddgi_detail;

    const auto low = get_tier_spec(slw::DdgiQuality::Low);
    CHECK(low.dims == glm::ivec3(16, 16, 8));
    CHECK(low.spacing == doctest::Approx(144.0f));
    CHECK(low.rays_per_probe == 64u);

    const auto high = get_tier_spec(slw::DdgiQuality::High);
    CHECK(high.dims == glm::ivec3(20, 20, 10));
    CHECK(high.spacing == doctest::Approx(128.0f));
    CHECK(high.rays_per_probe == 128u);
}

TEST_CASE("DDGI euclid_mod always wraps into [0, modulus) for negative and positive inputs") {
    using slw::renderer::ddgi_detail::euclid_mod;

    CHECK(euclid_mod(-1, 16) == 15);
    CHECK(euclid_mod(-17, 16) == 15);
    CHECK(euclid_mod(-16, 16) == 0);
    CHECK(euclid_mod(0, 16) == 0);
    CHECK(euclid_mod(16, 16) == 0);
    CHECK(euclid_mod(19, 16) == 3);
}

TEST_CASE("DDGI compute_scroll_update handles toroidal negative scroll and teleport full reset") {
    using namespace slw::renderer::ddgi_detail;

    const glm::ivec3 dims(16, 16, 8);
    const glm::ivec3 prev_origin(-10, -5, -3);
    const glm::ivec3 prev_scroll(1, 15, 0);
    const glm::ivec3 delta(-2, 1, 0);
    const glm::ivec3 new_origin = prev_origin + delta;

    const auto res = compute_scroll_update(prev_origin, prev_scroll, new_origin, dims);
    CHECK(res.full_reset == false);
    CHECK(res.reset_delta == delta);
    CHECK(res.new_scroll_offset.x >= 0);
    CHECK(res.new_scroll_offset.x < dims.x);
    CHECK(res.new_scroll_offset.y >= 0);
    CHECK(res.new_scroll_offset.y < dims.y);
    CHECK(res.new_scroll_offset.z >= 0);
    CHECK(res.new_scroll_offset.z < dims.z);
    CHECK(res.new_scroll_offset == glm::ivec3(15, 0, 0));

    // Teleport (>= dims.x / 2) forces full reset
    const auto teleport = compute_scroll_update(prev_origin, prev_scroll, prev_origin + glm::ivec3(10, 0, 0), dims);
    CHECK(teleport.full_reset == true);
    CHECK(teleport.new_scroll_offset == glm::ivec3(0, 0, 0));
}

TEST_CASE("DDGI compute_snapped_origin centers volume with +0.25 horizontal forward bias") {
    using slw::renderer::ddgi_detail::compute_snapped_origin;

    const glm::ivec3 dims(16, 16, 8);
    const float spacing = 144.0f;
    const glm::ivec3 origin = compute_snapped_origin(glm::vec3(0.0f), glm::vec3(1.0f, 0.0f, 0.0f), dims, spacing);
    // +0.25 * 16 = +4 cells in X, minus half-extent (8, 8, 4) -> (-4, -8, -4)
    CHECK(origin == glm::ivec3(-4, -8, -4));
}

TEST_CASE("DDGI compute_warmup_hysteresis ramps monotonically from 0.0 to 0.96") {
    using slw::renderer::ddgi_detail::compute_warmup_hysteresis;

    CHECK(compute_warmup_hysteresis(0u) == doctest::Approx(0.0f));
    CHECK(compute_warmup_hysteresis(1u) == doctest::Approx(0.25f));
    CHECK(compute_warmup_hysteresis(16u) == doctest::Approx(0.96f));
    CHECK(compute_warmup_hysteresis(32u) == doctest::Approx(0.96f));

    float prev = compute_warmup_hysteresis(0u);
    for (uint32_t f = 1u; f <= 20u; ++f) {
        const float cur = compute_warmup_hysteresis(f);
        CHECK(cur >= prev);
        if (f <= 16u) {
            CHECK(cur > prev);
        }
        prev = cur;
    }
}

TEST_CASE("DDGI build_probe_random_rotation produces orthonormal varying SO(3) matrices") {
    using slw::renderer::ddgi_detail::build_probe_random_rotation;

    const glm::mat3 r0 = build_probe_random_rotation(0u);
    for (uint32_t k = 0u; k < 16u; ++k) {
        const glm::mat3 r = build_probe_random_rotation(k);
        const glm::mat3 rtr = glm::transpose(r) * r;
        for (int c = 0; c < 3; ++c) {
            for (int row = 0; row < 3; ++row) {
                const float expected = (c == row) ? 1.0f : 0.0f;
                CHECK(rtr[c][row] == doctest::Approx(expected).epsilon(1e-4f));
            }
        }
        CHECK(glm::determinant(r) == doctest::Approx(1.0f).epsilon(1e-4f));

        if (k > 0u) {
            // Verify rotation varies across frames
            const glm::mat3 diff = r - r0;
            float max_abs = 0.0f;
            for (int c = 0; c < 3; ++c) {
                for (int row = 0; row < 3; ++row) {
                    max_abs = std::max(max_abs, std::abs(diff[c][row]));
                }
            }
            CHECK(max_abs > 1e-2f);
        }
    }
}

TEST_CASE("DDGI octahedral encode/decode round-trips unit directions across all 8 octants") {
    using namespace slw::renderer::ddgi_detail;

    const glm::vec3 dirs[] = {
        glm::normalize(glm::vec3(1.0f, 2.0f, 3.0f)),
        glm::normalize(glm::vec3(-1.0f, 2.0f, 3.0f)),
        glm::normalize(glm::vec3(1.0f, -2.0f, 3.0f)),
        glm::normalize(glm::vec3(-1.0f, -2.0f, 3.0f)),
        glm::normalize(glm::vec3(1.0f, 2.0f, -3.0f)),
        glm::normalize(glm::vec3(-1.0f, 2.0f, -3.0f)),
        glm::normalize(glm::vec3(1.0f, -2.0f, -3.0f)),
        glm::normalize(glm::vec3(-1.0f, -2.0f, -3.0f)),
        glm::vec3(1.0f, 0.0f, 0.0f),
        glm::vec3(0.0f, 1.0f, 0.0f),
        glm::vec3(0.0f, 0.0f, 1.0f),
        glm::vec3(0.0f, 0.0f, -1.0f),
    };

    for (const glm::vec3& d : dirs) {
        const glm::vec2 enc = oct_encode(d);
        CHECK(enc.x >= -1.0001f);
        CHECK(enc.x <= 1.0001f);
        CHECK(enc.y >= -1.0001f);
        CHECK(enc.y <= 1.0001f);

        const glm::vec3 dec = oct_decode(enc);
        CHECK(dec.x == doctest::Approx(d.x).epsilon(1e-4f));
        CHECK(dec.y == doctest::Approx(d.y).epsilon(1e-4f));
        CHECK(dec.z == doctest::Approx(d.z).epsilon(1e-4f));
    }
}

TEST_CASE("DDGI push constant struct size and RW slot constants match contract") {
    using namespace slw::renderer;

    CHECK(sizeof(DdgiUpdatePushConstantsGpu) == 96u);
    CHECK(ddgi_detail::k_ddgi_rw_slot_ray_hit_a == 8u);
    CHECK(ddgi_detail::k_ddgi_rw_slot_ray_hit_b == 9u);
    CHECK(ddgi_detail::k_ddgi_rw_slot_full_irr == 10u);
    CHECK(ddgi_detail::k_ddgi_rw_slot_dyn_irr == 11u);
    CHECK(ddgi_detail::k_ddgi_rw_slot_visibility == 12u);
    CHECK(ddgi_detail::k_ddgi_rw_slot_probe_data == 13u);
    CHECK(ddgi_detail::k_ddgi_rw_slot_probe_data < slw::rhi::vk::k_rw_tex2d_slots);
}
