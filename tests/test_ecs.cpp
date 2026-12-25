#include <doctest/doctest.h>
#include <entt/entity/registry.hpp>

#include "slw/ecs/components.hpp"
#include "slw/ecs/light_style.hpp"

TEST_CASE("slw_ecs: EnTT registry compiles and operates under ENTT_NOEXCEPTION") {
    entt::registry reg;
    const auto e = reg.create();
    reg.emplace<slw::ecs::EntityId>(e, 42u);
    reg.emplace<slw::ecs::LocalTransform>(e, glm::vec3(1.0f, 2.0f, 3.0f));
    reg.emplace<slw::ecs::LightComponent>(e);

    auto view = reg.view<const slw::ecs::EntityId, slw::ecs::LightComponent>();
    size_t count = 0;
    for (auto [ent, id, light] : view.each()) {
        CHECK(id.value == 42u);
        CHECK(light.on);
        CHECK((light.flags & slw::ecs::k_light_flag_enabled) != 0u);
        ++count;
    }
    CHECK(count == 1u);
}

TEST_CASE("slw_ecs: Source lightstyle pattern evaluation") {
    CHECK(slw::ecs::evaluate_light_style(0, "", 0.0) == doctest::Approx(1.0f));
    CHECK(slw::ecs::evaluate_light_style(0, "", 123.4) == doctest::Approx(1.0f));
    CHECK(slw::ecs::evaluate_light_style(9, "", 0.0) == doctest::Approx(0.0f));          // 'a'
    CHECK(slw::ecs::evaluate_light_style(9, "", 0.8) == doctest::Approx(25.0f / 12.0f)); // 'z'
    CHECK(slw::ecs::evaluate_light_style(9, "", 1.6) == doctest::Approx(0.0f));          // wraps cleanly

    // Custom pattern overrides style_index
    CHECK(slw::ecs::evaluate_light_style(32, "amz", 0.0) == doctest::Approx(0.0f));
    CHECK(slw::ecs::evaluate_light_style(32, "amz", 0.1) == doctest::Approx(1.0f));
    CHECK(slw::ecs::evaluate_light_style(32, "amz", 0.2) == doctest::Approx(25.0f / 12.0f));
    CHECK(slw::ecs::evaluate_light_style(32, "amz", 0.3) == doctest::Approx(0.0f));

    // Invalid / empty fallback
    CHECK(slw::ecs::evaluate_light_style(-1, "", 0.5) == doctest::Approx(1.0f));
    CHECK(slw::ecs::evaluate_light_style(99, "", 0.5) == doctest::Approx(1.0f));
    CHECK(slw::ecs::evaluate_light_style(0, "!", 0.0) == doctest::Approx(1.0f));
    CHECK(slw::ecs::evaluate_light_style(1, "", -5.0) ==
          doctest::Approx(1.0f)); // clamps negative time to frame 0 ('m')
}

TEST_CASE("slw_ecs: light shadow flag and slot bit-packing") {
    const uint32_t base_flags =
        slw::ecs::k_light_flag_enabled | slw::ecs::k_light_flag_dynamic | slw::ecs::k_light_flag_casts_shadow;
    CHECK((slw::ecs::k_light_flag_casts_shadow) == (1u << 3u));
    CHECK(slw::ecs::k_invalid_shadow_slot == 0xFFu);

    const uint32_t packed_0 = slw::ecs::pack_light_shadow_slot(base_flags, 0u);
    CHECK((packed_0 & 0xFu) == base_flags);
    CHECK(slw::ecs::unpack_light_shadow_slot(packed_0) == 0u);

    const uint32_t packed_42 = slw::ecs::pack_light_shadow_slot(base_flags, 42u);
    CHECK((packed_42 & 0xFu) == base_flags);
    CHECK(slw::ecs::unpack_light_shadow_slot(packed_42) == 42u);

    // Repacking overwrites previous slot cleanly while preserving lower flags
    const uint32_t repacked = slw::ecs::pack_light_shadow_slot(packed_42, 254u);
    CHECK((repacked & 0xFu) == base_flags);
    CHECK(slw::ecs::unpack_light_shadow_slot(repacked) == 254u);

    const uint32_t packed_invalid = slw::ecs::pack_light_shadow_slot(packed_42, slw::ecs::k_invalid_shadow_slot);
    CHECK((packed_invalid & 0xFu) == base_flags);
    CHECK(slw::ecs::unpack_light_shadow_slot(packed_invalid) == slw::ecs::k_invalid_shadow_slot);

    // Out-of-range slot clamps to k_invalid_shadow_slot
    const uint32_t packed_oor = slw::ecs::pack_light_shadow_slot(base_flags, 999u);
    CHECK(slw::ecs::unpack_light_shadow_slot(packed_oor) == slw::ecs::k_invalid_shadow_slot);
}
