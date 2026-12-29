#include <doctest/doctest.h>

#include "slw/core/pause_state.hpp"
#include "slw/formats/entity.hpp"
#include "slw/formats/mdl.hpp"
#include "slw/scene/scene_builder.hpp"
#include "slw/sim/entity_io.hpp"
#include "slw/sim/sim_snapshot.hpp"
#include "slw/sim/sim_thread.hpp"
#include "slw/sim/sim_world.hpp"
#include "slw/sim/sim_components.hpp"
#include <entt/entity/registry.hpp>
#include "slw/sim/snapshot_interpolation.hpp"
#include "slw/sim/triple_buffer.hpp"
#include "slw/vfs/steam.hpp"
#include "slw/vfs/vfs.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <thread>

TEST_CASE("SimWorld crane rope endpoints follow rotating parents on the same tick and interpolate together") {
    auto entities = slw::formats::parse_entity_lump(R"(
{ "classname" "func_rotating" "targetname" "load" "origin" "0 0 0" "maxspeed" "90" "spawnflags" "1" }
{ "classname" "move_rope" "targetname" "rope" "origin" "100 0 200" "NextKey" "end" }
{ "classname" "keyframe_rope" "targetname" "end" "origin" "100 0 0" "parentname" "load" }
)");
    REQUIRE(entities.has_value());
    slw::sim::SimWorld world;
    world.load(*entities);
    slw::sim::SimSnapshot snapshot;
    world.write_snapshot(snapshot);
    REQUIRE(snapshot.ropes.size() == 1u);
    CHECK(snapshot.ropes[0].curr_points[0] == glm::vec3(100, 0, 200));
    const auto end = world.find_first_handle_by_target("end");
    const auto& anchor = world.registry().get<slw::ecs::WorldTransform>(end);
    for (int i = 0; i < 20; ++i) {
        world.step();
        world.write_snapshot(snapshot);
        const auto& rope = snapshot.ropes[0];
        CHECK(rope.curr_points[rope.node_count - 1u] == anchor.pos);
        CHECK(rope.prev_points[rope.node_count - 1u] == anchor.prev_pos);
    }
    CHECK(glm::distance(anchor.pos, glm::vec3(100, 0, 0)) > 20.0f);
    slw::sim::RopeSnapshot sample{};
    sample.entity_id = 42u;
    sample.node_count = 2u;
    sample.prev_points[0] = { 0, 0, 100 };
    sample.curr_points[0] = { 40, 20, 100 };
    sample.prev_points[1] = { 0, 0, 0 };
    sample.curr_points[1] = { 20, 40, 0 };
    const auto interpolated = slw::sim::interpolate_rope(sample, 0.25f);
    CHECK(interpolated.entity_id == 42u);
    CHECK(interpolated.points[0] == glm::vec3(10, 5, 100));
    CHECK(interpolated.points[1] == glm::vec3(5, 10, 0));
    world.dispatch_input("end", "Kill");
    world.step();
    world.write_snapshot(snapshot);
    CHECK_FALSE(snapshot.ropes[0].visible);
}

TEST_CASE("SimWorld rope NextKey selects rope nodes when another entity shares their targetname") {
    auto entities = slw::formats::parse_entity_lump(R"(
{ "classname" "info_target" "targetname" "load" }
{ "classname" "logic_relay" "targetname" "end" }
{ "classname" "move_rope" "origin" "0 0 200" "NextKey" "end" }
{ "classname" "keyframe_rope" "targetname" "end" "origin" "0 0 20" "parentname" "load" }
)");
    REQUIRE(entities.has_value());
    slw::sim::SimWorld world;
    world.load(*entities);
    slw::sim::SimSnapshot snapshot;
    world.write_snapshot(snapshot);
    REQUIRE(snapshot.ropes.size() == 1u);
    CHECK(snapshot.ropes[0].curr_points[snapshot.ropes[0].node_count - 1u] == glm::vec3(0, 0, 20));
}

TEST_CASE("Rope render anchors follow the same rotation arc as their rendered parent") {
    auto entities = slw::formats::parse_entity_lump(R"(
{ "classname" "func_rotating" "targetname" "load" "maxspeed" "600" "spawnflags" "1" }
{ "classname" "move_rope" "origin" "100 0 200" "NextKey" "end" }
{ "classname" "keyframe_rope" "targetname" "end" "origin" "100 0 0" "parentname" "load" }
)");
    REQUIRE(entities.has_value());
    slw::sim::SimWorld world;
    world.load(*entities);
    world.step();
    slw::sim::SimSnapshot snapshot;
    world.write_snapshot(snapshot);
    REQUIRE(snapshot.ropes.size() == 1u);
    const auto pose = slw::sim::interpolate_rope(snapshot.ropes[0], 0.5f);
    const auto& end = pose.points[pose.node_count - 1u];
    // 600 degrees/s at 20 Hz: halfway through this tick is 15 degrees.
    CHECK(end.x == doctest::Approx(96.59258f).epsilon(1e-5));
    CHECK(end.y == doctest::Approx(25.88190f).epsilon(1e-5));
    CHECK(pose.points[0] == glm::vec3(100, 0, 200));
}

TEST_CASE("SimWorld exports helicopter rotor-wash state over water surfaces") {
    constexpr std::string_view k_ent =
        "{\n"
        "\"classname\" \"npc_helicopter\"\n"
        "\"targetname\" \"heli_low\"\n"
        "\"origin\" \"200 200 -320\"\n"
        "}\n"
        "{\n"
        "\"classname\" \"npc_helicopter\"\n"
        "\"targetname\" \"heli_high\"\n"
        "\"origin\" \"200 200 600\"\n"
        "}\n";
    const auto list_res = slw::formats::parse_entity_lump(k_ent);
    REQUIRE(list_res.has_value());

    slw::sim::SimWorld world;
    world.load(*list_res);

    // Without water surfaces, rotor wash must remain inactive.
    slw::sim::SimSnapshot snap{};
    world.write_snapshot(snap);
    CHECK(!snap.rotor_wash.active);

    const std::vector<slw::sim::WaterSurfaceBox> water{
        slw::sim::WaterSurfaceBox{ glm::vec3(0.0f, 0.0f, -480.0f), glm::vec3(500.0f, 500.0f, -480.0f), -480.0f },
    };
    world.set_water_surfaces(water);
    world.write_snapshot(snap);

    REQUIRE(snap.rotor_wash.active);
    CHECK(snap.rotor_wash.curr_water_pos.x == doctest::Approx(200.0f));
    CHECK(snap.rotor_wash.curr_water_pos.y == doctest::Approx(200.0f));
    CHECK(snap.rotor_wash.curr_water_pos.z == doctest::Approx(-480.0f));
    CHECK(snap.rotor_wash.curr_strength > 0.5f);
    CHECK(snap.rotor_wash.curr_strength <= 1.0f);
    CHECK(snap.rotor_wash.radius > 150.0f);

    // Stepping once emits looping rotor & wash sound events for visible npc_helicopter entities.
    world.step(0.05);
    world.write_snapshot(snap);
    bool saw_heli_rotor = false;
    bool saw_heli_wash = false;
    for (const auto& ev : snap.sound_events) {
        if (!ev.is_looping) continue;
        const std::string_view sn(ev.sound_name.data());
        if (sn.find("aheli_rotor_loop1") != std::string_view::npos) saw_heli_rotor = true;
        if (sn.find("aheli_wash_loop3") != std::string_view::npos) saw_heli_wash = true;
    }
    CHECK(saw_heli_rotor);
    CHECK(saw_heli_wash);

    // Killing the low helicopter leaves only heli_high (altitude 1080 > 1050) -> inactive.
    world.dispatch_input("heli_low", "Kill");
    world.step(0.05);
    world.write_snapshot(snap);
    CHECK(!snap.rotor_wash.active);
}

TEST_CASE("SimWorld helicopter rotor wash pushes and rocks nearby buoyant props") {
    constexpr std::string_view k_ent =
        "{\n"
        "\"classname\" \"npc_helicopter\"\n"
        "\"targetname\" \"heli\"\n"
        "\"origin\" \"200 200 -280\"\n"
        "}\n"
        "{\n"
        "\"classname\" \"prop_physics\"\n"
        "\"targetname\" \"crate\"\n"
        "\"origin\" \"320 200 -480\"\n"
        "}\n";
    const auto list_res = slw::formats::parse_entity_lump(k_ent);
    REQUIRE(list_res.has_value());

    slw::sim::SimWorld world;
    world.load(*list_res);
    const std::vector<slw::sim::WaterSurfaceBox> water{
        slw::sim::WaterSurfaceBox{ glm::vec3(0.0f, 0.0f, -480.0f), glm::vec3(600.0f, 600.0f, -480.0f), -480.0f },
    };
    world.set_water_surfaces(water);

    const entt::entity crate_h = world.find_first_handle_by_target("crate");
    REQUIRE((crate_h != entt::null));
    REQUIRE(world.registry().any_of<slw::sim::BuoyancyComponent>(crate_h));

    for (int i = 0; i < 6; ++i) {
        world.step(0.05);
    }
    const auto& bc = world.registry().get<slw::sim::BuoyancyComponent>(crate_h);
    // Helicopter at (200, 200) must push crate at (320, 200) outward in +X and induce tilt/bob.
    CHECK(bc.offset_xy.x > 0.5f);
    CHECK(std::abs(bc.cur_pitch) > 0.1f);
}

TEST_CASE("SimWorld LightStyle pattern interning, override, fallback, and clear reset") {
    constexpr std::string_view k_ent =
        "{\n"
        "\"classname\" \"light\"\n"
        "\"targetname\" \"lamp\"\n"
        "\"origin\" \"0 0 0\"\n"
        "\"_light\" \"255 255 255 200\"\n"
        "\"style\" \"9\"\n"
        "}\n";
    const auto list_res = slw::formats::parse_entity_lump(k_ent);
    REQUIRE(list_res.has_value());

    slw::sim::SimWorld world;
    world.load(*list_res);

    const entt::entity lamp = world.find_first_handle_by_target("lamp");
    REQUIRE((lamp != entt::null));
    REQUIRE(world.registry().any_of<slw::ecs::LightStyle>(lamp));

    // Built-in style 9: 'a' at t=0.0..0.7 (0.0), 'z' at t=0.8 (25/12)
    world.step(0.05);
    CHECK(world.registry().get<slw::ecs::LightStyle>(lamp).current_multiplier == doctest::Approx(0.0f));

    // Custom pattern overrides style_index via interned pattern table
    world.dispatch_input("lamp", "SetPattern", "zma");
    world.step(0.05); // t = 0.10 -> index 1 ('m') = 1.0
    CHECK(world.registry().get<slw::ecs::LightStyle>(lamp).current_multiplier == doctest::Approx(1.0f));
    const uint32_t pat_id = world.registry().get<slw::ecs::LightStyle>(lamp).custom_pattern_id;
    CHECK(pat_id != slw::ecs::k_invalid_light_style_pattern);

    // Same pattern string reuses the existing interned ID
    world.dispatch_input("lamp", "SetPattern", "zma");
    world.step(0.05);
    CHECK(world.registry().get<slw::ecs::LightStyle>(lamp).custom_pattern_id == pat_id);

    // SetLightStyle clears custom_pattern_id and falls back to 1.0 for out-of-range style
    world.dispatch_input("lamp", "SetLightStyle", "99");
    world.step(0.05);
    const auto& ls_after = world.registry().get<slw::ecs::LightStyle>(lamp);
    CHECK(ls_after.custom_pattern_id == slw::ecs::k_invalid_light_style_pattern);
    CHECK(ls_after.current_multiplier == doctest::Approx(1.0f));

    // clear() resets interned pattern table cleanly
    world.clear();
    world.load(*list_res);
    const entt::entity lamp2 = world.find_first_handle_by_target("lamp");
    REQUIRE((lamp2 != entt::null));
    world.dispatch_input("lamp", "SetPattern", "zzz");
    world.step(0.05);
    CHECK(world.registry().get<slw::ecs::LightStyle>(lamp2).custom_pattern_id == 0u);
    CHECK(world.registry().get<slw::ecs::LightStyle>(lamp2).current_multiplier == doctest::Approx(25.0f / 12.0f));
}

TEST_CASE("SimWorld stress motion analytical quaternion matches direction_to_qangle") {
    slw::sim::SimWorld world;
    world.spawn_stress_entities(8u, glm::vec3(0.0f));
    for (int i = 0; i < 5; ++i) {
        world.step(0.05);
    }

    const float t = static_cast<float>(world.sim_time());
    auto view = world.registry().view<const slw::ecs::WorldTransform, const slw::ecs::StressOrbitComponent>();
    size_t checked = 0u;
    for (auto [h, wt, orbit] : view.each()) {
        const float angle = orbit.phase + t * orbit.angular_speed;
        const glm::vec3 tangent(-std::sin(angle), std::cos(angle), -0.25f);
        const glm::quat expected = slw::sim::qangle_to_quat(slw::math::direction_to_qangle(tangent));
        const float abs_dot = std::abs(glm::dot(wt.rot, expected));
        CHECK(abs_dot > 0.99999f);
        ++checked;
    }
    CHECK(checked == 8u);
}

TEST_CASE("SimWorld Black Mesa NPCs and creature skeletons without head pose params spawn and tick cleanly") {
    const std::string ent_text = R"(
{
"classname" "npc_human_scientist"
"targetname" "sci_1"
"origin" "0 0 0"
"angles" "0 0 0"
}
{
"classname" "npc_xort"
"targetname" "vort_1"
"origin" "100 0 0"
"angles" "0 180 0"
}
{
"classname" "npc_headcrab"
"targetname" "crab_1"
"origin" "200 0 0"
"angles" "0 90 0"
}
{
"classname" "npc_apache"
"targetname" "heli_1"
"origin" "0 0 500"
"angles" "0 0 0"
}
{
"classname" "npc_furniture"
"targetname" "phone_1"
"origin" "50 50 0"
"model" "models/props_office/office_phone.mdl"
}
{
"classname" "newLight_Point"
"targetname" "bms_pt"
"origin" "0 0 120"
"LightColor" "200 220 255 1"
"Intensity" "200"
"Range" "400"
"Enabled" "1"
}
)";
    auto list_res = slw::formats::parse_entity_lump(ent_text);
    REQUIRE(list_res.has_value());

    // Minimal creature skeleton with 1 bone, 1 idle sequence, and NO pose parameters at all.
    slw::formats::ParsedSkeleton minimal_skel{};
    minimal_skel.model_path = "models/xenians/headcrab.mdl";
    slw::formats::BoneDesc root_bone{};
    root_bone.name = "root";
    root_bone.parent = -1;
    minimal_skel.bones.push_back(root_bone);
    slw::formats::SequenceDesc idle_seq{};
    idle_seq.name = "Idle01";
    minimal_skel.sequences.push_back(idle_seq);
    // pose_params intentionally empty!

    std::vector<slw::formats::ParsedSkeleton> skels;
    skels.push_back(minimal_skel);

    std::vector<slw::sim::EntitySkeletonBinding> bindings;
    for (uint32_t i = 0; i < 5u; ++i) {
        slw::sim::EntitySkeletonBinding b{};
        b.entity_id = i;
        b.skeleton_index = 0u;
        b.initial_sequence = 0;
        bindings.push_back(b);
    }

    slw::sim::SimWorld world;
    world.load(*list_res);
    world.set_skeleton_data(skels, bindings);

    const entt::entity sci = world.find_first_handle_by_target("sci_1");
    const entt::entity vort = world.find_first_handle_by_target("vort_1");
    const entt::entity crab = world.find_first_handle_by_target("crab_1");
    const entt::entity heli = world.find_first_handle_by_target("heli_1");
    const entt::entity phone = world.find_first_handle_by_target("phone_1");
    const entt::entity bms_pt = world.find_first_handle_by_target("bms_pt");
    REQUIRE((sci != entt::null));
    REQUIRE((vort != entt::null));
    REQUIRE((crab != entt::null));
    REQUIRE((heli != entt::null));
    REQUIRE((phone != entt::null));
    REQUIRE((bms_pt != entt::null));

    CHECK(world.registry().any_of<slw::sim::NpcComponent>(sci));
    CHECK(world.registry().any_of<slw::sim::NpcComponent>(vort));
    CHECK(world.registry().any_of<slw::sim::NpcComponent>(crab));
    CHECK(world.registry().get<slw::sim::NpcComponent>(heli).hull == slw::sim::NpcHullKind::Air);
    CHECK(world.registry().get<slw::sim::NpcComponent>(heli).is_helicopter);
    CHECK(world.registry().get<slw::sim::NpcComponent>(phone).is_stationary);
    REQUIRE(world.registry().any_of<slw::ecs::LightComponent>(bms_pt));
    CHECK((world.registry().get<slw::ecs::LightComponent>(bms_pt).flags & slw::ecs::k_light_flag_dynamic) != 0u);
    CHECK((world.registry().get<slw::ecs::LightComponent>(bms_pt).flags & slw::ecs::k_light_flag_baked_in_lightmap) ==
          0u);

    for (int step = 0; step < 10; ++step) {
        world.step(0.05);
    }
    CHECK(world.active_npc_count() == 5u);
}

TEST_CASE("Scripted seated idle starts on spawn and waits for BeginSequence") {
    const auto entities = slw::formats::parse_entity_lump(R"(
 {"classname" "npc_human_security" "targetname" "guard"}
 {"classname" "scripted_sequence" "targetname" "seated" "m_iszEntity" "guard" "origin" "500 500 0"
  "spawnflags" "16" "m_fMoveTo" "0" "m_iszIdle" "Sit_Typing" "m_iszPlay" "Sit_Office_Chair" "m_bLoopActionSequence" "1"}
 )");
    REQUIRE(entities.has_value());
    slw::sim::SimWorld world;
    world.load(*entities);
    slw::formats::ParsedSkeleton skel;
    for (const auto* name : { "idle", "Sit_Typing", "Sit_Office_Chair" }) {
        slw::formats::AnimClip clip;
        clip.num_frames = 31;
        clip.fps = 30;
        skel.anims.push_back(clip);
        slw::formats::SequenceDesc seq;
        seq.name = name;
        seq.anim_indices = { static_cast<int32_t>(skel.anims.size() - 1) };
        skel.sequences.push_back(seq);
    }
    const std::array skeletons{ skel };
    const std::array bindings{ slw::sim::EntitySkeletonBinding{ 0, 0, 0, false, false, 1 } };
    world.set_skeleton_data(skeletons, bindings);
    const auto actor = world.find_first_handle_by_target("guard");
    for (int i = 0; i < 100; ++i) {
        world.step();
        CHECK(world.registry().get<slw::sim::AnimComponent>(actor).seq == 1);
    }
    CHECK(world.registry().get<slw::ecs::WorldTransform>(actor).pos.x == doctest::Approx(0.0f));
    CHECK(world.registry().get<slw::ecs::WorldTransform>(actor).pos.y == doctest::Approx(0.0f));
    world.dispatch_input("seated", "BeginSequence");
    for (int i = 0; i < 100; ++i)
        world.step();
    CHECK(world.registry().get<slw::sim::AnimComponent>(actor).seq == 2);
    CHECK(world.registry().get<slw::sim::NpcComponent>(actor).goal_kind == slw::sim::NpcGoalKind::ScriptedSequence);
    world.dispatch_input("seated", "CancelSequence");
    world.step();
    CHECK(world.registry().get<slw::sim::NpcComponent>(actor).goal_kind != slw::sim::NpcGoalKind::ScriptedSequence);
}

TEST_CASE("func_tracktrain binds parented children before initial path_track snap") {
    const auto entities = slw::formats::parse_entity_lump(R"(
{"classname" "path_track" "targetname" "up_node" "target" "down_node" "origin" "100 0 360"}
{"classname" "path_track" "targetname" "down_node" "target" "up_node" "origin" "100 0 232"}
{"classname" "func_tracktrain" "targetname" "pump_01" "target" "up_node"
 "origin" "100 0 232" "speed" "0" "startspeed" "32" "height" "4" "spawnflags" "3"}
{"classname" "prop_dynamic_override" "targetname" "piston_top" "parentname" "pump_01"
 "origin" "100 0 469" "angles" "0 180 -180"}
)");
    REQUIRE(entities.has_value());
    slw::sim::SimWorld world;
    world.load(*entities);
    const auto pump = world.find_first_handle_by_target("pump_01");
    const auto piston = world.find_first_handle_by_target("piston_top");
    REQUIRE((pump != entt::null));
    REQUIRE((piston != entt::null));
    // Train snapped from Hammer z=232 to up_node z=360+4=364 (+132), carrying child from 469 to 601.
    CHECK(world.registry().get<slw::ecs::WorldTransform>(pump).pos.z == doctest::Approx(364.0f));
    CHECK(world.registry().get<slw::ecs::WorldTransform>(piston).pos.z == doctest::Approx(601.0f));
    // With speed=0, train stays parked until StartForward.
    for (int i = 0; i < 20; ++i)
        world.step();
    CHECK(world.registry().get<slw::ecs::WorldTransform>(pump).pos.z == doctest::Approx(364.0f));
    world.dispatch_input("pump_01", "StartForward");
    for (int i = 0; i < 40; ++i)
        world.step();
    CHECK(world.registry().get<slw::ecs::WorldTransform>(pump).pos.z < 310.0f);
    CHECK(world.registry().get<slw::ecs::WorldTransform>(piston).pos.z ==
          doctest::Approx(world.registry().get<slw::ecs::WorldTransform>(pump).pos.z + 237.0f));
}

TEST_CASE("Headcrab NPC resolves Run1/ACT_RUN as walking locomotion when ACT_WALK is absent") {
    const auto entities = slw::formats::parse_entity_lump(R"(
{"classname" "npc_headcrab" "targetname" "crab" "origin" "0 0 0"}
)");
    REQUIRE(entities.has_value());
    slw::sim::SimWorld world;
    world.load(*entities);

    slw::formats::ParsedSkeleton skel{};
    auto add_seq = [&](const char* name, const char* act) {
        slw::formats::AnimClip clip{};
        clip.num_frames = 30;
        clip.fps = 30.0f;
        skel.anims.push_back(clip);
        slw::formats::SequenceDesc seq{};
        seq.name = name;
        seq.activity_name = act;
        seq.anim_indices = { static_cast<int32_t>(skel.anims.size() - 1) };
        skel.sequences.push_back(std::move(seq));
    };
    add_seq("Idle01", "ACT_IDLE");
    add_seq("IdleB", "ACT_IDLE");
    add_seq("Run1", "ACT_RUN");

    const std::array skeletons{ skel };
    const std::array bindings{ slw::sim::EntitySkeletonBinding{ 0u, 0u, 0, true, false, 1u } };
    world.set_skeleton_data(skeletons, bindings);

    const auto crab = world.find_first_handle_by_target("crab");
    REQUIRE((crab != entt::null));
    const auto& npc = world.registry().get<slw::sim::NpcComponent>(crab);
    CHECK(npc.idle_seq == 0);
    CHECK(npc.walk_seq == 2);
    CHECK(npc.run_seq == 2);
}

TEST_CASE("Ground NPC sidesteps a wall blocking an axis-aligned approach") {
    const auto entities = slw::formats::parse_entity_lump(R"(
{"classname" "npc_human_security" "targetname" "guard" "origin" "0 0 0" "target" "destination"}
{"classname" "path_corner" "targetname" "destination" "origin" "100 0 0"}
)");
    REQUIRE(entities.has_value());
    slw::sim::SimWorld world;
    world.load(*entities);
    const std::vector<glm::vec3> vertices{ { 16.5f, -20, 0 }, { 16.5f, -20, 80 }, { 16.5f, 20, 80 }, { 16.5f, 20, 0 } };
    const std::vector<uint32_t> indices{ 0, 1, 2, 0, 2, 3 };
    slw::sim::NavCollisionBvh wall;
    wall.build(vertices, indices);
    world.set_navigation_data({}, std::move(wall));
    const auto actor = world.find_first_handle_by_target("guard");
    REQUIRE((actor != entt::null));
    world.step();
    const auto& pos = world.registry().get<slw::ecs::WorldTransform>(actor).pos;
    CHECK(pos.x == doctest::Approx(0.0f));
    CHECK(std::abs(pos.y) > 0.0f);
}

TEST_CASE("Scripted final approach and yaw use the simulation step duration") {
    const auto entities = slw::formats::parse_entity_lump(R"(
{"classname" "npc_human_security" "targetname" "guard" "origin" "0 0 0"}
{"classname" "scripted_sequence" "targetname" "seat" "m_iszEntity" "guard"
 "origin" "12 0 0" "angles" "0 90 0" "m_fMoveTo" "1"}
)");
    REQUIRE(entities.has_value());
    slw::sim::SimWorld world;
    world.load(*entities);
    const auto actor = world.find_first_handle_by_target("guard");
    REQUIRE((actor != entt::null));
    world.dispatch_input("seat", "MoveToPosition");
    world.step(); // Already within the navigation arrival radius.
    world.step(0.01);
    const auto& transform = world.registry().get<slw::ecs::WorldTransform>(actor);
    CHECK(transform.pos.x == doctest::Approx(0.68f));
    CHECK(transform.angles.y == doctest::Approx(3.6f));
}

TEST_CASE("Scripted sequence MoveToPosition without pre-action idle moves and releases actor") {
    const auto entities = slw::formats::parse_entity_lump(R"(
{"classname" "npc_human_security" "targetname" "guard" "origin" "0 0 0"}
{"classname" "scripted_sequence" "targetname" "move_seq" "m_iszEntity" "guard" "origin" "40 0 0"
 "m_fMoveTo" "0"}
)");
    REQUIRE(entities.has_value());
    slw::sim::SimWorld world;
    world.load(*entities);

    const auto actor = world.find_first_handle_by_target("guard");
    REQUIRE((actor != entt::null));

    world.dispatch_input("move_seq", "MoveToPosition");
    world.step();
    CHECK(world.registry().get<slw::sim::NpcComponent>(actor).goal_kind == slw::sim::NpcGoalKind::ScriptedSequence);

    for (int i = 0; i < 80; ++i)
        world.step();

    CHECK(world.registry().get<slw::ecs::WorldTransform>(actor).pos.x == doctest::Approx(40.0f));
    CHECK(world.registry().get<slw::sim::NpcComponent>(actor).goal_kind == slw::sim::NpcGoalKind::None);
}

TEST_CASE("point_tesla parented to func_rotating emits jagged ribbon bolts at live world origin and sound event") {
    const auto entities = slw::formats::parse_entity_lump(R"(
{"classname" "func_rotating" "targetname" "rotor" "origin" "0 0 0" "maxspeed" "90" "spawnflags" "1"}
{"classname" "point_tesla" "targetname" "ams_tesla" "parentname" "rotor" "origin" "100 0 0"
 "m_flRadius" "180" "m_Color" "128 200 255" "beamcount_min" "6" "beamcount_max" "6"
 "thick_min" "4" "thick_max" "4" "lifetime_min" "0.3" "lifetime_max" "0.3"
 "m_SoundName" "DoSpark"}
)");
    REQUIRE(entities.has_value());
    slw::sim::SimWorld world;
    world.load(*entities);

    slw::sim::EffectDefaults defaults{ 10u, 11u, 12u, 13u };
    const std::array tesla_mats{ slw::sim::EffectMaterialBinding{ 1u, 42u } };
    world.set_effect_data(defaults, {}, tesla_mats);

    // Rotate 1 second (90 deg around Z): (100, 0, 0) -> ~(0, 100, 0)
    for (int i = 0; i < 20; ++i)
        world.step();

    const auto tesla = world.find_first_handle_by_target("ams_tesla");
    REQUIRE((tesla != entt::null));
    const glm::vec3 rotated_origin = world.registry().get<slw::ecs::WorldTransform>(tesla).pos;
    CHECK(std::abs(rotated_origin.x) < 15.0f);
    CHECK(rotated_origin.y > 85.0f);

    world.dispatch_input("ams_tesla", "DoSpark");
    world.step();

    slw::sim::SimSnapshot snap{};
    world.write_snapshot(snap);

    // 6 bolts * (6..8 segments) => >= 36 additive ribbon particles
    CHECK(snap.particles.size() >= 36u);
    bool found_attached_segment = false;
    for (const auto& p : snap.particles) {
        CHECK((p.flags & slw::sim::k_particle_flag_additive) != 0u);
        CHECK((p.flags & slw::sim::k_particle_flag_ribbon) != 0u);
        CHECK(p.material_index == 42u);
        if (glm::distance(p.curr_pos, world.registry().get<slw::ecs::WorldTransform>(tesla).pos) < 1.0f) {
            found_attached_segment = true;
        }
    }
    CHECK(found_attached_segment);

    bool found_sound = false;
    for (const auto& ev : snap.sound_events) {
        if (std::string_view(ev.sound_name.data()) == "DoSpark") {
            found_sound = true;
            break;
        }
    }
    CHECK(found_sound);
}

TEST_CASE("env_fire emits flames and flickering dynamic light and responds to Extinguish/StartFire") {
    const auto entities = slw::formats::parse_entity_lump(R"(
{"classname" "env_fire" "targetname" "burn" "origin" "10 20 30"
 "firesize" "64" "fireattack" "0" "health" "30" "spawnflags" "13"}
)");
    // spawnflags 13 = Infinite(1) | StartOn(4) | StartFull(8)
    REQUIRE(entities.has_value());
    slw::sim::SimWorld world;
    world.load(*entities);
    world.set_effect_data(slw::sim::EffectDefaults{ 1u, 2u, 3u, 4u });

    for (int i = 0; i < 6; ++i)
        world.step();

    slw::sim::SimSnapshot snap{};
    world.write_snapshot(snap);
    CHECK(!snap.particles.empty());

    bool found_fire_light = false;
    for (const auto& l : snap.lights) {
        if (l.entity_id == 0u && l.curr_intensity > 0.0f) {
            found_fire_light = true;
            CHECK(l.radius == doctest::Approx(64.0f * 3.5f));
        }
    }
    CHECK(found_fire_light);

    // Extinguish and let existing particles expire
    world.dispatch_input("burn", "Extinguish");
    for (int i = 0; i < 60; ++i)
        world.step();

    world.write_snapshot(snap);
    CHECK(snap.particles.empty());
    bool any_active_fire_light = false;
    for (const auto& l : snap.lights) {
        if (l.entity_id == 0u && l.curr_intensity > 0.0f) {
            any_active_fire_light = true;
        }
    }
    CHECK(!any_active_fire_light);

    // StartFire resumes emission and light
    world.dispatch_input("burn", "StartFire");
    for (int i = 0; i < 6; ++i)
        world.step();

    world.write_snapshot(snap);
    CHECK(!snap.particles.empty());
    bool resumed_light = false;
    for (const auto& l : snap.lights) {
        if (l.entity_id == 0u && l.curr_intensity > 0.0f) {
            resumed_light = true;
        }
    }
    CHECK(resumed_light);
}

TEST_CASE("env_steam emits directional growing puffs and responds to TurnOff/TurnOn") {
    const auto entities = slw::formats::parse_entity_lump(R"(
{"classname" "env_steam" "targetname" "jet" "origin" "0 0 0" "angles" "0 0 0"
 "InitialState" "1" "SpreadSpeed" "5" "Speed" "120" "StartSize" "10" "EndSize" "30"
 "Rate" "30" "JetLength" "120" "RollSpeed" "12" "rendercolor" "255 255 255" "renderamt" "200"}
)");
    REQUIRE(entities.has_value());
    slw::sim::SimWorld world;
    world.load(*entities);
    const std::array ambients{ slw::sim::EffectAmbientBinding{ 0u, glm::vec3(0.5f, 0.5f, 0.5f) } };
    world.set_effect_data(slw::sim::EffectDefaults{ 1u, 2u, 33u, 4u }, ambients);

    for (int i = 0; i < 12; ++i)
        world.step();

    slw::sim::SimSnapshot snap{};
    world.write_snapshot(snap);
    REQUIRE(!snap.particles.empty());

    bool found_moved_and_grown = false;
    for (const auto& p : snap.particles) {
        CHECK((p.flags & slw::sim::k_particle_flag_additive) == 0u);
        CHECK(p.material_index == 33u);
        CHECK(p.color.x <= 0.55f);
        if (p.curr_pos.x > 10.0f && p.curr_size > 10.5f) {
            found_moved_and_grown = true;
        }
    }
    CHECK(found_moved_and_grown);

    world.dispatch_input("jet", "TurnOff");
    for (int i = 0; i < 40; ++i)
        world.step();
    world.write_snapshot(snap);
    CHECK(snap.particles.empty());

    world.dispatch_input("jet", "TurnOn");
    for (int i = 0; i < 6; ++i)
        world.step();
    world.write_snapshot(snap);
    CHECK(!snap.particles.empty());
}

TEST_CASE("env_spark emits gravity-affected ribbons, honors Silent flag, and handles StopSpark/SparkOnce") {
    const auto entities = slw::formats::parse_entity_lump(R"(
{"classname" "env_spark" "targetname" "sp" "origin" "0 0 100"
 "Magnitude" "5" "TrailLength" "2" "MaxDelay" "0.1" "spawnflags" "320"}
)");
    // spawnflags 320 = StartOn(64) | Silent(256)
    REQUIRE(entities.has_value());
    slw::sim::SimWorld world;
    world.load(*entities);
    world.set_effect_data(slw::sim::EffectDefaults{ 1u, 2u, 3u, 44u });

    for (int i = 0; i < 4; ++i)
        world.step();

    slw::sim::SimSnapshot snap{};
    world.write_snapshot(snap);
    REQUIRE(!snap.particles.empty());
    CHECK(snap.sound_events.empty()); // Silent suppresses sound events

    bool found_ribbon = false;
    for (const auto& p : snap.particles) {
        if ((p.flags & slw::sim::k_particle_flag_ribbon) != 0u) {
            found_ribbon = true;
            CHECK((p.flags & slw::sim::k_particle_flag_additive) != 0u);
            CHECK(p.material_index == 44u);
        }
    }
    CHECK(found_ribbon);

    world.dispatch_input("sp", "StopSpark");
    for (int i = 0; i < 40; ++i)
        world.step();
    world.write_snapshot(snap);
    CHECK(snap.particles.empty());

    world.dispatch_input("sp", "SparkOnce");
    world.step();
    world.write_snapshot(snap);
    CHECK(!snap.particles.empty());
    CHECK(snap.sound_events.empty());
}

TEST_CASE("Effect particle snapshot clamps cleanly at k_max_snapshot_particles and detail cap") {
    std::string lump;
    for (int i = 0; i < 200; ++i) {
        lump += "{\"classname\" \"point_tesla\" \"targetname\" \"t\" \"origin\" \"0 0 0\" "
                "\"beamcount_min\" \"12\" \"beamcount_max\" \"12\" \"lifetime_min\" \"1.0\" \"lifetime_max\" \"1.0\" "
                "\"m_SoundName\" \"hev_vox/_comma.wav\"}\n";
    }
    const auto entities = slw::formats::parse_entity_lump(lump);
    REQUIRE(entities.has_value());
    slw::sim::SimWorld world;
    world.load(*entities);

    world.dispatch_input("t", "DoSpark");
    world.step();

    slw::sim::SimSnapshot snap{};
    world.write_snapshot(snap);
    CHECK(snap.particles.size() == slw::sim::k_max_snapshot_particles);
    CHECK(snap.sound_events.empty()); // hev_vox/_comma.wav suppressed

    world.set_particle_detail(0u); // Low = 2048 cap
    world.step();
    world.write_snapshot(snap);
    CHECK(snap.particles.size() <= 2048u);
}

TEST_CASE("Xen PCF keeps moving bursts alive and respects continuous rates and the shared budget") {
    const auto entities = slw::formats::parse_entity_lump(R"(
{"classname" "info_particle_system" "targetname" "swarm" "effect_name" "flies" "start_active" "1"}
{"classname" "info_particle_system" "targetname" "flame" "effect_name" "fire" "start_active" "1"}
)");
    REQUIRE(entities.has_value());
    slw::sim::SimWorld world;
    world.load(*entities);
    slw::sim::PcfSystemBinding flies{}, fire{};
    flies.def.name = "flies";
    flies.material_index = 1;
    flies.def.emitters.push_back({ slw::formats::PcfEmitterKind::Instantaneously, 0, 24 });
    flies.def.operators.push_back({ slw::formats::PcfOpKind::MovementBasic, { 0, 0, 1 } });
    fire.def.name = "fire";
    fire.material_index = 2;
    fire.def.emitters.push_back({ slw::formats::PcfEmitterKind::Continuously, 200 });
    slw::sim::SimSnapshot snap;
    SUBCASE("full rate and no implicit one-second death for a persistent swarm") {
        world.set_particle_detail(2);
        world.set_pcf_data(std::array{ flies, fire });
        world.step();
        world.write_snapshot(snap);
        CHECK(snap.particles.size() == 34u);
        for (int i = 0; i < 99; ++i)
            world.step();
        world.write_snapshot(snap);
        CHECK(std::count_if(snap.particles.begin(), snap.particles.end(),
                            [](const auto& p) { return p.material_index == 1 && p.curr_pos.z > 0; }) == 24);
        world.dispatch_input("swarm", "Stop");
        world.step();
        world.write_snapshot(snap);
        CHECK(std::none_of(snap.particles.begin(), snap.particles.end(),
                           [](const auto& p) { return p.material_index == 1; }));
    }
    SUBCASE("a reduced rope stays connected under particle pressure") {
        world.set_particle_detail(0);
        for (auto* binding : { &flies, &fire }) {
            binding->def.emitters.clear();
            binding->def.initial_particles = binding->def.max_particles = 4096;
        }
        flies.def.renderers.push_back({ slw::formats::PcfRendererKind::Rope });
        flies.def.initializers.push_back({ slw::formats::PcfInitKind::PositionWithinSphere, 1, 10 });
        world.set_pcf_data(std::array{ flies, fire });
        world.step();
        world.write_snapshot(snap);
        const slw::sim::ParticleInstanceSnapshot* prev = nullptr;
        for (const auto& p : snap.particles) {
            if (p.material_index != 1) continue;
            if (prev) REQUIRE(prev->curr_end == p.curr_pos);
            prev = &p;
        }
        REQUIRE(prev != nullptr);
    }
    SUBCASE("one dense system cannot starve the next one") {
        world.set_particle_detail(0);
        for (auto* binding : { &flies, &fire }) {
            binding->def.emitters.clear();
            binding->def.initial_particles = binding->def.max_particles = 4096;
        }
        world.set_pcf_data(std::array{ flies, fire });
        world.step();
        world.write_snapshot(snap);
        CHECK(snap.particles.size() == 2048u);
        CHECK(std::count_if(snap.particles.begin(), snap.particles.end(),
                            [](const auto& p) { return p.material_index == 1; }) == 1024);
    }
}

TEST_CASE("info_particle_system .pcf runtime emits, moves, fades, triggers delayed child, and obeys Stop/Start/Kill") {
    const auto entities = slw::formats::parse_entity_lump(R"(
{"classname" "info_particle_system" "targetname" "ps_main" "origin" "10 20 30"
 "effect_name" "test_root_fx" "start_active" "1"}
)");
    REQUIRE(entities.has_value());

    slw::sim::PcfSystemBinding root{};
    root.def.name = "test_root_fx";
    root.def.max_particles = 128;
    root.def.base_radius = 10.0f;
    root.def.base_color = glm::vec4(1.0f, 1.0f, 1.0f, 1.0f);
    root.material_index = 101u;
    root.is_additive = true;

    slw::formats::PcfEmitter em{};
    em.kind = slw::formats::PcfEmitterKind::Continuously;
    em.emit_rate = 40.0f;
    em.start_time = 0.0f;
    root.def.emitters.push_back(em);

    slw::formats::PcfInitializer init_life{};
    init_life.kind = slw::formats::PcfInitKind::LifetimeRandom;
    init_life.min_f = 0.4f;
    init_life.max_f = 0.4f;
    root.def.initializers.push_back(init_life);

    slw::formats::PcfInitializer init_sphere{};
    init_sphere.kind = slw::formats::PcfInitKind::PositionWithinSphere;
    init_sphere.min_f = 0.0f;
    init_sphere.max_f = 4.0f;
    init_sphere.cp_index = 0;
    root.def.initializers.push_back(init_sphere);

    slw::formats::PcfInitializer init_vel{};
    init_vel.kind = slw::formats::PcfInitKind::VelocityRandom;
    init_vel.min_v = glm::vec3(0.0f, 0.0f, 100.0f);
    init_vel.max_v = glm::vec3(0.0f, 0.0f, 100.0f);
    root.def.initializers.push_back(init_vel);

    slw::formats::PcfOperator op_move{};
    op_move.kind = slw::formats::PcfOpKind::MovementBasic;
    op_move.gravity = glm::vec3(0.0f, 0.0f, -20.0f);
    op_move.drag = 0.0f;
    root.def.operators.push_back(op_move);

    slw::formats::PcfOperator op_fade{};
    op_fade.kind = slw::formats::PcfOpKind::AlphaFadeAndDecay;
    op_fade.start_time = 0.0f;
    op_fade.end_time = 0.5f;
    op_fade.start_scale = 1.0f;
    op_fade.end_scale = 0.0f;
    root.def.operators.push_back(op_fade);

    slw::formats::PcfOperator op_radius{};
    op_radius.kind = slw::formats::PcfOpKind::RadiusScale;
    op_radius.start_time = 0.0f;
    op_radius.end_time = 1.0f;
    op_radius.start_scale = 1.0f;
    op_radius.end_scale = 2.0f;
    root.def.operators.push_back(op_radius);

    slw::formats::PcfOperator op_color{};
    op_color.kind = slw::formats::PcfOpKind::ColorFade;
    op_color.start_time = 0.0f;
    op_color.end_time = 1.0f;
    op_color.color_fade = glm::vec4(0.0f, 0.0f, 1.0f, 1.0f);
    root.def.operators.push_back(op_color);

    slw::formats::PcfRenderer ren{};
    ren.kind = slw::formats::PcfRendererKind::AnimatedSprites;
    ren.orientation_type = 0;
    root.def.renderers.push_back(ren);

    // Delayed child + self-cycle guard test
    root.def.children.push_back(slw::formats::PcfChildRef{ "test_child_fx", 0.20f, false });
    root.def.children.push_back(slw::formats::PcfChildRef{ "test_root_fx", 0.0f, false });

    slw::sim::PcfSystemBinding child{};
    child.def.name = "test_child_fx";
    child.def.max_particles = 32;
    child.def.base_radius = 6.0f;
    child.material_index = 202u;
    child.is_additive = false;

    slw::formats::PcfEmitter child_em{};
    child_em.kind = slw::formats::PcfEmitterKind::Instantaneously;
    child_em.num_to_emit = 5;
    child_em.start_time = 0.0f;
    child.def.emitters.push_back(child_em);

    slw::formats::PcfInitializer child_life{};
    child_life.kind = slw::formats::PcfInitKind::LifetimeRandom;
    child_life.min_f = 0.5f;
    child_life.max_f = 0.5f;
    child.def.initializers.push_back(child_life);

    slw::formats::PcfOperator child_decay{};
    child_decay.kind = slw::formats::PcfOpKind::LifespanDecay;
    child.def.operators.push_back(child_decay);

    slw::sim::SimWorld world;
    world.load(*entities);
    const std::array bindings{ root, child };
    world.set_pcf_data(bindings);

    // Step 3 ticks (0.15s): root particles emitted and rising, child (delay 0.20s) not yet spawned
    for (int i = 0; i < 3; ++i)
        world.step();

    slw::sim::SimSnapshot snap{};
    world.write_snapshot(snap);
    REQUIRE(!snap.particles.empty());

    bool saw_root = false;
    bool saw_child = false;
    bool saw_moved_scaled_faded = false;
    for (const auto& p : snap.particles) {
        if (p.material_index == 101u) {
            saw_root = true;
            CHECK((p.flags & slw::sim::k_particle_flag_additive) != 0u);
            if (p.curr_pos.z > 35.0f && p.curr_size > 11.0f && p.color.x < 0.95f) {
                saw_moved_scaled_faded = true;
            }
        }
        if (p.material_index == 202u) saw_child = true;
    }
    CHECK(saw_root);
    CHECK(saw_moved_scaled_faded);
    CHECK_FALSE(saw_child);

    // Step 3 more ticks (total 0.30s): child must have triggered and older root particles must fade
    for (int i = 0; i < 3; ++i)
        world.step();

    world.write_snapshot(snap);
    bool saw_fading_root = false;
    saw_child = false;
    for (const auto& p : snap.particles) {
        if (p.material_index == 101u && p.curr_alpha < 0.95f) saw_fading_root = true;
        if (p.material_index == 202u) saw_child = true;
    }
    CHECK(saw_fading_root);
    CHECK(saw_child);

    // Stop: existing particles decay naturally, no new particles spawned
    world.dispatch_input("ps_main", "Stop");
    for (int i = 0; i < 20; ++i)
        world.step();
    world.write_snapshot(snap);
    CHECK(snap.particles.empty());

    // Start: resumes emission
    world.dispatch_input("ps_main", "Start");
    world.step();
    world.step();
    world.write_snapshot(snap);
    CHECK(!snap.particles.empty());

    // Kill: clears active particles immediately and marks dead
    world.dispatch_input("ps_main", "Kill");
    world.step();
    world.write_snapshot(snap);
    CHECK(snap.particles.empty());
    const auto h = world.find_first_handle_by_target("ps_main");
    REQUIRE((h != entt::null));
    CHECK_FALSE(world.registry().get<slw::ecs::Visibility>(h).alive);
}

TEST_CASE("info_particle_system renderers emit Trail ribbons, Rope segments, and world-aligned quads") {
    const auto entities = slw::formats::parse_entity_lump(R"(
{"classname" "info_particle_system" "targetname" "ps_trail" "origin" "0 0 0"
 "effect_name" "fx_trail" "start_active" "1"}
{"classname" "info_particle_system" "targetname" "ps_rope" "origin" "100 0 0"
 "effect_name" "fx_rope" "start_active" "1"}
{"classname" "info_particle_system" "targetname" "ps_ground" "origin" "200 0 0"
 "effect_name" "fx_world_aligned" "start_active" "1"}
)");
    REQUIRE(entities.has_value());

    // 1. Trail
    slw::sim::PcfSystemBinding b_trail{};
    b_trail.def.name = "fx_trail";
    b_trail.def.initial_particles = 2;
    b_trail.material_index = 301u;
    b_trail.is_additive = true;
    {
        slw::formats::PcfInitializer vel{};
        vel.kind = slw::formats::PcfInitKind::VelocityRandom;
        vel.min_v = glm::vec3(100.0f, 0.0f, 0.0f);
        vel.max_v = glm::vec3(100.0f, 0.0f, 0.0f);
        b_trail.def.initializers.push_back(vel);
        slw::formats::PcfOperator mv{};
        mv.kind = slw::formats::PcfOpKind::MovementBasic;
        b_trail.def.operators.push_back(mv);
        slw::formats::PcfRenderer r{};
        r.kind = slw::formats::PcfRendererKind::Trail;
        r.min_length = 2.0f;
        r.max_length = 20.0f;
        b_trail.def.renderers.push_back(r);
    }

    // 2. Rope (3 particles -> 2 connecting ribbon segments)
    slw::sim::PcfSystemBinding b_rope{};
    b_rope.def.name = "fx_rope";
    b_rope.def.initial_particles = 3;
    b_rope.material_index = 302u;
    {
        slw::formats::PcfRenderer r{};
        r.kind = slw::formats::PcfRendererKind::Rope;
        b_rope.def.renderers.push_back(r);
    }

    // 3. World-aligned sprite (orientation_type = 2)
    slw::sim::PcfSystemBinding b_wa{};
    b_wa.def.name = "fx_world_aligned";
    b_wa.def.initial_particles = 1;
    b_wa.material_index = 303u;
    {
        slw::formats::PcfRenderer r{};
        r.kind = slw::formats::PcfRendererKind::AnimatedSprites;
        r.orientation_type = 2;
        b_wa.def.renderers.push_back(r);
    }

    slw::sim::SimWorld world;
    world.load(*entities);
    const std::array bindings{ b_trail, b_rope, b_wa };
    world.set_pcf_data(bindings);
    world.step();

    slw::sim::SimSnapshot snap{};
    world.write_snapshot(snap);

    uint32_t trail_count = 0u;
    uint32_t rope_count = 0u;
    uint32_t wa_count = 0u;
    for (const auto& p : snap.particles) {
        if (p.material_index == 301u) {
            ++trail_count;
            CHECK((p.flags & slw::sim::k_particle_flag_ribbon) != 0u);
            CHECK(glm::distance(p.curr_pos, p.curr_end) >= 1.9f);
        } else if (p.material_index == 302u) {
            ++rope_count;
            CHECK((p.flags & slw::sim::k_particle_flag_ribbon) != 0u);
        } else if (p.material_index == 303u) {
            ++wa_count;
            CHECK((p.flags & slw::sim::k_particle_flag_world_aligned) != 0u);
            CHECK(p.curr_end.x == doctest::Approx(0.0f));
            CHECK(p.curr_end.y == doctest::Approx(0.0f));
            CHECK(p.curr_end.z == doctest::Approx(1.0f));
        }
    }
    CHECK(trail_count == 2u);
    CHECK(rope_count == 2u);
    CHECK(wa_count == 1u);
}

TEST_CASE("info_particle_system SequenceLifetime advances frame_index and RSRC_SHEET uv_rect over lifetime") {
    const auto entities = slw::formats::parse_entity_lump(R"(
{"classname" "info_particle_system" "targetname" "ps_sheet" "origin" "0 0 0"
 "effect_name" "fx_sheet" "start_active" "1"}
)");
    REQUIRE(entities.has_value());

    slw::sim::PcfSystemBinding b{};
    b.def.name = "fx_sheet";
    b.def.initial_particles = 1;
    b.material_index = 401u;
    b.frame_count = 4u;

    slw::formats::VtfSheetSequence seq{};
    seq.sequence_id = 0u;
    seq.clamp = true;
    seq.frames.push_back(slw::formats::VtfSheetFrame{ glm::vec4(0.0f, 0.0f, 0.5f, 0.5f), 0.25f });
    seq.frames.push_back(slw::formats::VtfSheetFrame{ glm::vec4(0.5f, 0.0f, 1.0f, 0.5f), 0.25f });
    seq.frames.push_back(slw::formats::VtfSheetFrame{ glm::vec4(0.0f, 0.5f, 0.5f, 1.0f), 0.25f });
    seq.frames.push_back(slw::formats::VtfSheetFrame{ glm::vec4(0.5f, 0.5f, 1.0f, 1.0f), 0.25f });
    b.sheet_sequences.push_back(seq);

    slw::formats::PcfInitializer life{};
    life.kind = slw::formats::PcfInitKind::LifetimeRandom;
    life.min_f = 0.4f;
    life.max_f = 0.4f;
    b.def.initializers.push_back(life);

    slw::formats::PcfOperator seq_op{};
    seq_op.kind = slw::formats::PcfOpKind::SequenceLifetime;
    b.def.operators.push_back(seq_op);

    slw::sim::SimWorld world;
    world.load(*entities);
    const std::array bindings{ b };
    world.set_pcf_data(bindings);

    // Tick 1: age = 0.05 / 0.40 = 0.125 -> frame 0
    world.step();
    slw::sim::SimSnapshot snap{};
    world.write_snapshot(snap);
    REQUIRE(snap.particles.size() == 1u);
    CHECK(snap.particles[0].frame_index == 0u);
    CHECK(snap.particles[0].uv_rect.x == doctest::Approx(0.0f));
    CHECK(snap.particles[0].uv_rect.y == doctest::Approx(0.0f));

    // Tick 6: age = 0.30 / 0.40 = 0.75 -> frame 3
    for (int i = 0; i < 5; ++i)
        world.step();
    world.write_snapshot(snap);
    REQUIRE(snap.particles.size() == 1u);
    CHECK(snap.particles[0].frame_index == 3u);
    CHECK(snap.particles[0].uv_rect.x == doctest::Approx(0.5f));
    CHECK(snap.particles[0].uv_rect.y == doctest::Approx(0.5f));
}

TEST_CASE("Xen PCF distributes spillway particles along the control points before offsetting them") {
    const auto entities = slw::formats::parse_entity_lump(R"(
{"classname" "info_target" "targetname" "end" "origin" "100 0 0"}
{"classname" "info_particle_system" "effect_name" "stream" "start_active" "1" "cpoint1" "end"}
)");
    REQUIRE(entities.has_value());
    slw::sim::PcfSystemBinding stream{};
    stream.def.name = "stream";
    stream.def.initial_particles = 32;
    stream.def.initializers.push_back({ slw::formats::PcfInitKind::PositionAlongPath });
    auto& offset = stream.def.initializers.emplace_back();
    offset.kind = slw::formats::PcfInitKind::PositionOffset;
    offset.min_v = offset.max_v = { 0, 0, 4 };
    slw::sim::SimWorld world;
    world.load(*entities);
    world.set_pcf_data({ &stream, 1 });
    world.step();
    slw::sim::SimSnapshot snap;
    world.write_snapshot(snap);
    REQUIRE(snap.particles.size() == 32u);
    float lo = 100, hi = 0;
    for (const auto& p : snap.particles) {
        lo = std::min(lo, p.curr_pos.x);
        hi = std::max(hi, p.curr_pos.x);
        CHECK(p.curr_pos.z == doctest::Approx(4));
    }
    CHECK(lo < 25);
    CHECK(hi > 75);
}

TEST_CASE("info_particle_system tracks cpoint1 and parent entity transforms dynamically") {
    const auto entities = slw::formats::parse_entity_lump(R"(
{"classname" "func_rotating" "targetname" "cp_rotor" "origin" "0 0 0" "maxspeed" "90" "spawnflags" "1"}
{"classname" "info_target" "targetname" "cp_target" "parentname" "cp_rotor" "origin" "100 0 0"}
{"classname" "info_particle_system" "targetname" "ps_cp" "parentname" "cp_rotor" "origin" "0 50 0"
 "effect_name" "fx_cp1" "start_active" "1" "cpoint1" "cp_target"}
)");
    REQUIRE(entities.has_value());

    slw::sim::PcfSystemBinding b{};
    b.def.name = "fx_cp1";
    b.def.max_particles = 32;
    b.material_index = 501u;

    slw::formats::PcfEmitter em{};
    em.kind = slw::formats::PcfEmitterKind::Continuously;
    em.emit_rate = 20.0f;
    b.def.emitters.push_back(em);

    slw::formats::PcfInitializer life{};
    life.kind = slw::formats::PcfInitKind::LifetimeRandom;
    life.min_f = 0.10f;
    life.max_f = 0.10f;
    b.def.initializers.push_back(life);

    slw::formats::PcfInitializer sphere{};
    sphere.kind = slw::formats::PcfInitKind::PositionWithinSphere;
    sphere.min_f = 0.0f;
    sphere.max_f = 0.0f;
    sphere.cp_index = 1;
    b.def.initializers.push_back(sphere);

    slw::formats::PcfOperator decay{};
    decay.kind = slw::formats::PcfOpKind::LifespanDecay;
    b.def.operators.push_back(decay);

    slw::sim::SimWorld world;
    world.load(*entities);
    const std::array bindings{ b };
    world.set_pcf_data(bindings);

    // Rotate 1 second (90 deg around Z): cp_target moves from (100,0,0) -> ~(0,100,0)
    // and ps_cp moves from (0,50,0) -> ~(-50,0,0).
    for (int i = 0; i < 20; ++i)
        world.step();

    const auto cp_h = world.find_first_handle_by_target("cp_target");
    const auto ps_h = world.find_first_handle_by_target("ps_cp");
    REQUIRE((cp_h != entt::null));
    REQUIRE((ps_h != entt::null));
    const glm::vec3 cp_pos = world.registry().get<slw::ecs::WorldTransform>(cp_h).pos;
    const glm::vec3 ps_pos = world.registry().get<slw::ecs::WorldTransform>(ps_h).pos;
    CHECK(cp_pos.y > 85.0f);
    CHECK(ps_pos.x < -40.0f);

    slw::sim::SimSnapshot snap{};
    world.write_snapshot(snap);
    REQUIRE(!snap.particles.empty());

    // Newly emitted particles at CP 1 should be near cp_pos (~(0,100,0)), not initial (100,0,0).
    bool found_near_cp1 = false;
    for (const auto& p : snap.particles) {
        if (glm::distance(p.curr_pos, cp_pos) < 15.0f) {
            found_near_cp1 = true;
            break;
        }
    }
    CHECK(found_near_cp1);
}
