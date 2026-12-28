#include "slw/scene/scene_builder.hpp"
#include "slw/sim/sim_world.hpp"
#include "slw/vfs/steam.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <doctest/doctest.h>
#include <glm/geometric.hpp>

namespace {
slw::formats::CollisionData cube() {
    slw::formats::CollisionData data;
    for (float x : { -5.f, 5.f })
        for (float y : { -5.f, 5.f })
            for (float z : { -5.f, 5.f })
                data.points.emplace_back(x, y, z);
    data.hulls.push_back({ 0, 8 });
    data.bodies.push_back({ { 0, 1, 2 }, 0, { 0, 0, 40 } });
    return data;
}
} // namespace

TEST_CASE("M13 PHY rejects truncated records, cyclic nodes and out-of-range vertices atomically") {
    std::vector<std::byte> bytes(20 + 28 + 48 + 16 + 16 + 64 + 28);
    auto put = [&](size_t pos, uint32_t v) {
        std::memcpy(bytes.data() + pos, &v, 4);
    };
    put(0, 16);
    put(8, 1);
    put(16, static_cast<uint32_t>(bytes.size() - 20));
    put(20, 0x59485056);
    put(28, static_cast<uint32_t>(bytes.size() - 48));
    put(80, 144);
    put(96, 32);
    put(108, 1);
    put(196, static_cast<uint32_t>(-96));
    slw::formats::CollisionData out;
    for (size_t n = 0; n < bytes.size(); ++n)
        CHECK(slw::formats::append_model_phy(std::span(bytes).first(n), out).count == 0);
    put(120, 65535);
    CHECK(slw::formats::append_model_phy(bytes, out).count == 0);
    CHECK(out.points.empty());
    put(192, 4);
    CHECK(slw::formats::append_model_phy(bytes, out).count == 0);
    CHECK(out.hulls.empty());
}

TEST_CASE("M13 locked body wakes via I/O, falls onto solid geometry and unloads") {
    auto list = slw::formats::parse_entity_lump(R"(
    { "classname" "prop_physics" "targetname" "box" "origin" "0 0 40" "spawnflags" "8"
      "OnMotionEnabled" "marker,Disable,,0,1" }
    { "classname" "func_brush" "targetname" "marker" }
    )");
    REQUIRE(list);
    auto data = cube();
    data.triangles = { { -100, -100, 0 }, { 100, -100, 0 }, { 0, 100, 0 } };
    slw::sim::SimWorld world;
    world.load(*list, {}, data);
    REQUIRE(world.has_physics_body(0));
    const auto& wt = world.registry().get<slw::ecs::WorldTransform>(world.find_entity(0));
    world.step();
    CHECK(wt.pos.z == 40);
    world.dispatch_input("box", "EnableMotion");
    world.step();
    CHECK(wt.pos.z < 40);
    CHECK_FALSE(world.registry().get<slw::ecs::Visibility>(world.find_entity(1)).enabled);
    for (int i = 0; i < 100; ++i)
        world.step();
    CHECK(wt.pos.z == doctest::Approx(5).epsilon(0.05));
    world.dispatch_input("box", "Kill");
    world.step();
    CHECK_FALSE(world.has_physics_body(0));
    world.load(*list);
    CHECK_FALSE(world.has_physics_body(0));
}

TEST_CASE("M13 map spawn inputs reach physics and zero-delay outputs before the first tick") {
    auto list = slw::formats::parse_entity_lump(R"(
    { "classname" "prop_physics" "targetname" "box" "origin" "0 0 40" "spawnflags" "8"
      "OnMotionEnabled" "marker,Disable,,0,1" }
    { "classname" "func_brush" "targetname" "marker" }
    { "classname" "logic_auto" "OnMapSpawn" "box,EnableMotion,,0,1" }
    )");
    REQUIRE(list);
    slw::sim::SimWorld world;
    world.load(*list, {}, cube());
    CHECK_FALSE(world.registry().get<slw::ecs::Visibility>(world.find_entity(1)).enabled);
    world.step();
    CHECK(world.registry().get<slw::ecs::WorldTransform>(world.find_entity(0)).pos.z < 40);
}

TEST_CASE("M13 map spawn kill removes the collision body") {
    auto list = slw::formats::parse_entity_lump(R"(
    { "classname" "prop_physics" "targetname" "box" "origin" "0 0 40" }
    { "classname" "logic_auto" "OnMapSpawn" "box,Kill,,0,1" }
    )");
    REQUIRE(list);
    slw::sim::SimWorld world;
    world.load(*list, {}, cube());
    CHECK_FALSE(world.has_physics_body(0));
}

TEST_CASE("M13 parented prop resumes gravity from its current world pose") {
    auto list = slw::formats::parse_entity_lump(R"(
    { "classname" "prop_physics" "targetname" "box" "origin" "0 0 40" }
    { "classname" "func_brush" "targetname" "parent" }
    )");
    REQUIRE(list);
    slw::sim::SimWorld world;
    world.load(*list, {}, cube());
    world.dispatch_input("box", "SetParent", "parent");
    world.step();
    auto& parent = world.registry().get<slw::ecs::LocalTransform>(world.find_entity(1));
    parent.origin.x = 75;
    const auto& wt = world.registry().get<slw::ecs::WorldTransform>(world.find_entity(0));
    for (int i = 0; i < 20; ++i)
        world.step();
    CHECK(wt.pos.z == 40);
    world.dispatch_input("box", "ClearParent");
    world.step();
    CHECK(wt.pos.x == doctest::Approx(75));
    CHECK(wt.pos.z < 40);
    CHECK(wt.pos.z > 38);
}

TEST_CASE("M13 motor TurnOff keeps its integrated hinge attached") {
    auto list = slw::formats::parse_entity_lump(R"(
    { "classname" "prop_physics" "targetname" "gear" "origin" "0 0 40" }
    { "classname" "phys_motor" "targetname" "drive" "attach1" "gear" "origin" "0 0 40"
      "axis" "0 10 40" "speed" "90" "spawnflags" "5" }
    )");
    REQUIRE(list);
    slw::sim::SimWorld world;
    world.load(*list, {}, cube());
    world.step();
    world.dispatch_input("drive", "TurnOff");
    for (int i = 0; i < 20; ++i)
        world.step();
    CHECK(world.registry().get<slw::ecs::WorldTransform>(world.find_entity(0)).pos.z == doctest::Approx(40));
}

TEST_CASE("M13 impact respects ray direction, distance and motion flags") {
    auto list = slw::formats::parse_entity_lump(R"(
    { "classname" "prop_physics" "origin" "0 0 40" }
    )");
    REQUIRE(list);
    slw::physics::World world;
    world.load(*list, cube());
    CHECK_FALSE(world.impact({ -20, 0, 40 }, { 1, 0, 0 }, 10, 100, 13));
    CHECK(world.impact({ -20, 0, 40 }, { 1, 0, 0 }, 50, 100, 13));
    auto poses = world.step(.05f, {});
    REQUIRE(poses.size() == 1);
    CHECK(poses[0].position.x == doctest::Approx(5).epsilon(0.02));
    world.input(0, "DisableMotion");
    CHECK(world.step(.05f, {}).empty());
    world.input(0, "EnableMotion");
    poses = world.step(.05f, {});
    REQUIRE(poses.size() == 1);
    CHECK(poses[0].position.x == doctest::Approx(5).epsilon(0.02));
}

TEST_CASE("M13 real background04 starts its windmill motor on load") {
    auto dir = slw::vfs::find_hl2_game_dir();
    if (!dir) return;
    slw::vfs::FileSystem vfs;
    REQUIRE(vfs.mount_game_directory(*dir).has_value());
    auto scene = slw::scene::load_world_scene_from_vfs(vfs, "background04");
    REQUIRE(scene.has_value());
    slw::sim::SimWorld world;
    world.load(scene->entities, {}, scene->collision);
    REQUIRE(world.has_physics_body(world.find_first_entity_by_target("windmill")));
    const auto& wt = world.registry().get<slw::ecs::WorldTransform>(world.find_first_handle_by_target("windmill"));
    auto initial = wt.rot;
    for (int i = 0; i < 40; ++i)
        world.step();
    // 30 degrees/s, 0.5 s spin-up. The hinge axis differs slightly from the motor helper.
    const float degrees = glm::degrees(2.f * std::acos(std::clamp(std::abs(glm::dot(initial, wt.rot)), 0.f, 1.f)));
    CHECK(degrees > 45);
    CHECK(degrees < 60);
}

TEST_CASE("M13 hinged motor obeys spin-up, sensor and break I/O") {
    auto list = slw::formats::parse_entity_lump(R"(
    { "classname" "func_physbox" "targetname" "gear" "origin" "0 0 40" "spawnflags" "32768" }
    { "classname" "phys_hinge" "targetname" "joint" "attach1" "gear" "origin" "0 0 40" "hingeaxis" "0 10 40"
      "OnBreak" "motor,TurnOff,,0,1" }
    { "classname" "phys_motor" "targetname" "motor" "attach1" "gear" "origin" "0 0 40" "axis" "0 10 40" "speed" "720" "spinup" "0.1" }
    { "classname" "point_angularvelocitysensor" "target" "gear" "threshold" "400" "OnGreaterThanOrEqualTo" "joint,Break,,0,1" }
    )");
    REQUIRE(list);
    slw::sim::SimWorld world;
    world.load(*list, {}, cube());
    const auto& wt = world.registry().get<slw::ecs::WorldTransform>(world.find_entity(0));
    world.dispatch_input("gear", "EnableMotion");
    for (int i = 0; i < 20; ++i)
        world.step();
    CHECK(wt.pos.z == doctest::Approx(40));
    CHECK(wt.rot.w == doctest::Approx(1));
    world.dispatch_input("motor", "TurnOn");
    world.step();
    CHECK(std::abs(wt.rot.y) > 0.02f);
    CHECK(wt.pos.z == doctest::Approx(40));
    // The angular velocity must remain above threshold for the 0.2 s sensor interval.
    for (int i = 0; i < 3; ++i)
        world.step();
    CHECK(wt.pos.z == doctest::Approx(40));
    for (int i = 0; i < 12; ++i)
        world.step();
    CHECK(wt.pos.z < 10);
}

TEST_CASE("M13 real background02 maintains suspended crate, locked gear and buoyant bottles") {
    auto dir = slw::vfs::find_hl2_game_dir();
    if (!dir) return;
    slw::vfs::FileSystem vfs;
    REQUIRE(vfs.mount_game_directory(*dir).has_value());
    auto scene = slw::scene::load_world_scene_from_vfs(vfs, "background02");
    REQUIRE(scene.has_value());
    slw::sim::SimWorld world;
    world.load(scene->entities, {}, scene->collision);
    std::vector<slw::sim::WaterSurfaceBox> water;
    for (auto& b : scene->batches)
        if (b.is_water && !b.is_3d_skybox && scene->materials[b.material_index].is_water_above &&
            b.bounds_max.z - b.bounds_min.z < 8)
            water.push_back({ b.bounds_min, b.bounds_max, (b.bounds_min.z + b.bounds_max.z) * .5f });
    REQUIRE_FALSE(water.empty());
    world.set_water_surfaces(std::move(water));
    for (auto name : { "gear_assembly", "crate", "lid", "ballast01", "bottle01", "crate01" })
        REQUIRE(world.has_physics_body(world.find_first_entity_by_target(name)));
    auto transform = [&](std::string_view name) {
        return world.registry().get<slw::ecs::WorldTransform>(world.find_first_handle_by_target(name));
    };
    auto gear = transform("gear_assembly");
    for (int i = 0; i < 600; ++i)
        world.step();
    CHECK(glm::distance(gear.pos, transform("gear_assembly").pos) < 0.01f);
    CHECK(glm::dot(gear.rot, transform("gear_assembly").rot) > 0.9999f);
    CHECK(transform("crate").pos.z > 0);
    CHECK(transform("crate").pos.z < 100);
    CHECK(glm::distance(transform("crate").pos, transform("lid").pos) < 50);
    for (auto name : { "bottle01", "bottle02", "bottle03", "bottle04", "bottle05", "bottle06", "bottle07", "bottle08",
                       "bottle09", "crate01" }) {
        CAPTURE(name);
        CHECK(std::abs(transform(name).pos.z + 480) < 24);
    }
    // The blocking barrel fires the relay when released. Bypassing it would jam the gear.
    uint32_t blocker = UINT32_MAX;
    for (uint32_t i = 0; i < scene->entities.entities.size(); ++i)
        for (auto& output : scene->entities.entities[i].outputs)
            if (output.output_name == "OnMotionEnabled" && output.target == "gear_relay") blocker = i;
    REQUIRE(world.has_physics_body(blocker));
    world.dispatch_input("!self", "EnableMotion", {}, 0, blocker, blocker);
    world.step();
    world.dispatch_input("!self", "Kill", {}, 0, blocker, blocker);
    for (int i = 0; i < 5; ++i)
        world.step();
    CHECK(std::abs(glm::dot(gear.rot, transform("gear_assembly").rot)) < 0.99f);
    for (int i = 0; i < 120; ++i)
        world.step();
    CHECK_FALSE(world.registry().get<slw::ecs::Visibility>(world.find_first_handle_by_target("gear_sensor")).alive);
}
