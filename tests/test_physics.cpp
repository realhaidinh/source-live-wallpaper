#include "slw/scene/scene_builder.hpp"
#include "slw/scene/skeleton_pose.hpp"
#include "slw/sim/sim_world.hpp"
#include "slw/sim/sim_components.hpp"
#include <entt/entity/registry.hpp>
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

TEST_CASE("Rope dynamics pin moving endpoints, sag under gravity, and remain bounded") {
    slw::physics::Rope rope;
    rope.reset({ 0, 0, 100 }, { 100, 0, 100 }, 25.0f, 9u);
    for (int i = 0; i < 200; ++i)
        rope.step({ 0, 0, 100 }, { 100, 0, 100 }, 0.05f);
    REQUIRE(rope.positions().size() == 9u);
    CHECK(rope.positions().front() == glm::vec3(0, 0, 100));
    CHECK(rope.positions().back() == glm::vec3(100, 0, 100));
    CHECK(rope.positions()[4].z < 85.0f);
    for (size_t i = 1u; i < rope.positions().size(); ++i) {
        CHECK(glm::distance(rope.positions()[i - 1u], rope.positions()[i]) == doctest::Approx(15.625f).epsilon(0.03));
    }
    rope.step({ 10, 20, 100 }, { 110, 20, 100 }, 0.05f);
    CHECK(rope.previous_positions().front() == glm::vec3(0, 0, 100));
    CHECK(rope.positions().front() == glm::vec3(10, 20, 100));
    CHECK(rope.positions().back() == glm::vec3(110, 20, 100));
    for (int i = 0; i < 200; ++i)
        rope.step({ 10, 20, 100 }, { 10, 20, 100 }, 0.25f);
    for (const auto& point : rope.positions()) {
        CHECK(std::isfinite(point.x));
        CHECK(std::isfinite(point.y));
        CHECK(std::isfinite(point.z));
        CHECK(glm::distance(point, glm::vec3(10, 20, 100)) < 130.0f);
    }
    rope.step({ 2000, 0, 100 }, { 2100, 0, 100 }, 0.05f);
    CHECK(rope.previous_positions().front() == rope.positions().front());
    CHECK(rope.positions().back() == glm::vec3(2100, 0, 100));
}

TEST_CASE("Rope skins rotate each tube ring onto the simulated centerline without changing its radius") {
    slw::formats::ParsedSkeleton skeleton;
    skeleton.bones.resize(3u);
    for (size_t i = 0u; i < 3u; ++i)
        skeleton.bones[i].pos = { 0, 0, static_cast<float>(i) * 10.0f };
    const std::array<glm::vec3, 3> points{ glm::vec3(10, 20, 0), glm::vec3(20, 20, 0), glm::vec3(30, 20, 0) };
    std::array<slw::scene::SkinMatrix3x4, 3> matrices{};
    slw::scene::compute_rope_skin_matrices(skeleton, points, matrices);
    for (size_t i = 0u; i < points.size(); ++i) {
        const glm::vec4 center(skeleton.bones[i].pos, 1.0f);
        const glm::vec4 edge(skeleton.bones[i].pos + glm::vec3(1, 0, 0), 1.0f);
        const auto& rows = matrices[i].rows;
        const glm::vec3 transformed(glm::dot(rows[0], center), glm::dot(rows[1], center), glm::dot(rows[2], center));
        const glm::vec3 rim(glm::dot(rows[0], edge), glm::dot(rows[1], edge), glm::dot(rows[2], edge));
        CHECK(glm::distance(transformed, points[i]) < 1e-4f);
        CHECK(glm::distance(rim, points[i] + glm::vec3(0, 0, -1)) < 1e-4f);
    }
}

TEST_CASE("Slack rope motion stays continuous when the integration substep duration changes") {
    slw::physics::Rope reference;
    reference.reset({ 0, 0, 100 }, { 100, 0, 100 }, 25.0f, 9u);
    for (int i = 0; i < 200; ++i)
        reference.step({ 0, 0, 100 }, { 100, 0, 100 }, 0.05f);
    reference.step({ 0, 0, 100 }, { 110, 0, 100 }, 0.05f);
    auto subdivided = reference;
    reference.step({ 0, 0, 100 }, { 110, 0, 100 }, 0.0083f);
    subdivided.step({ 0, 0, 100 }, { 110, 0, 100 }, 0.00834f);
    for (size_t i = 0; i < reference.positions().size(); ++i) {
        // Allow the first-order integration/constraint error, not a doubled speed
        // (which displaces this 100-unit cable by over 1.6 units in one frame).
        CHECK(glm::distance(reference.positions()[i], subdivided.positions()[i]) < 0.3f);
    }
}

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

TEST_CASE("M13 real background04 starts its windmill motor on load" * doctest::test_suite("integration")) {
    auto dir = slw::vfs::find_hl2_game_dir();
    if (!dir) return;
    slw::vfs::FileSystem vfs;
    REQUIRE(vfs.mount_game_directory(*dir).has_value());
    slw::scene::SceneBuildOptions opts{};
    opts.decode_textures = false;
    auto scene = slw::scene::load_world_scene_from_vfs(vfs, "background04", opts);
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

TEST_CASE("M13 real background02 maintains suspended crate, locked gear and buoyant bottles" * doctest::test_suite("integration")) {
    auto dir = slw::vfs::find_hl2_game_dir();
    if (!dir) return;
    slw::vfs::FileSystem vfs;
    REQUIRE(vfs.mount_game_directory(*dir).has_value());
    slw::scene::SceneBuildOptions opts{};
    opts.decode_textures = false;
    auto scene = slw::scene::load_world_scene_from_vfs(vfs, "background02", opts);
    REQUIRE(scene.has_value());
    slw::sim::SimWorld world;
    world.load(scene->entities, {}, scene->collision);
    slw::sim::SimSnapshot rope_snapshot;
    world.write_snapshot(rope_snapshot);
    REQUIRE_FALSE(rope_snapshot.ropes.empty());
    const auto initial_ropes = rope_snapshot.ropes;
    auto check_rope_anchors = [&] {
        world.write_snapshot(rope_snapshot);
        for (const auto& rope : rope_snapshot.ropes) {
            const auto handle = world.find_entity(rope.entity_id);
            const auto& cable = world.registry().get<slw::sim::RopeComponent>(handle);
            const auto& start = world.registry().get<slw::ecs::WorldTransform>(handle);
            const auto& end = world.registry().get<slw::ecs::WorldTransform>(cable.end);
            REQUIRE(rope.node_count >= 2u);
            CHECK(glm::distance(rope.curr_points[0], start.pos) < 1e-4f);
            CHECK(glm::distance(rope.curr_points[rope.node_count - 1u], end.pos) < 1e-4f);
        }
    };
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
    for (int i = 0; i < 300; ++i) {
        world.step();
        if (i % 20 == 0) check_rope_anchors();
    }
    check_rope_anchors();
    bool rope_moved = false;
    for (size_t i = 0; i < initial_ropes.size(); ++i) {
        const auto& before = initial_ropes[i];
        const auto& after = rope_snapshot.ropes[i];
        rope_moved |=
            glm::distance(before.curr_points[0], after.curr_points[0]) > 0.1f ||
            glm::distance(before.curr_points[before.node_count - 1u], after.curr_points[after.node_count - 1u]) > 0.1f;
    }
    CHECK(rope_moved);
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
