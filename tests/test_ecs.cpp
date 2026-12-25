#include <doctest/doctest.h>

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
