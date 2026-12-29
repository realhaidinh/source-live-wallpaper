#include <doctest/doctest.h>

#include "slw/core/pause_state.hpp"
#include "slw/formats/entity.hpp"
#include "slw/formats/mdl.hpp"
#include "slw/scene/scene_builder.hpp"
#include "slw/sim/entity_io.hpp"
#include "slw/sim/sim_snapshot.hpp"
#include "slw/sim/sim_thread.hpp"
#include "slw/sim/sim_world.hpp"
#include "slw/sim/snapshot_interpolation.hpp"
#include "slw/sim/triple_buffer.hpp"
#include "slw/vfs/steam.hpp"
#include "slw/vfs/vfs.hpp"

#include <chrono>
#include <cmath>
#include <thread>

TEST_CASE("Vertical tracktrains preserve piston orientation with no-pitch spawn flag") {
    const auto entities = slw::formats::parse_entity_lump(R"(
{"classname" "path_track" "targetname" "bottom" "target" "top" "origin" "0 0 0"}
{"classname" "path_track" "targetname" "top" "origin" "0 0 100"}
{"classname" "func_tracktrain" "targetname" "pump" "target" "bottom"
 "startspeed" "32" "spawnflags" "3" "angles" "0 45 0"}
{"classname" "prop_dynamic" "targetname" "piston" "parentname" "pump"
 "origin" "0 0 20" "angles" "0 90 180"}
)");
    REQUIRE(entities.has_value());
    slw::sim::SimWorld world;
    world.load(*entities);
    const auto pump = world.find_first_handle_by_target("pump");
    const auto piston = world.find_first_handle_by_target("piston");
    // speed defaults to 0 so the train waits until StartForward (startspeed=32 is max speed).
    world.step();
    CHECK(world.registry().get<slw::ecs::WorldTransform>(pump).pos.z == doctest::Approx(0.0f));
    world.dispatch_input("pump", "StartForward");
    for (int i = 0; i < 70; ++i) {
        world.step();
        const auto& transform = world.registry().get<slw::ecs::WorldTransform>(pump);
        CHECK(transform.angles.x == doctest::Approx(0.0f));
        CHECK(transform.angles.y == doctest::Approx(45.0f));
        const auto& child = world.registry().get<slw::ecs::WorldTransform>(piston);
        CHECK(child.pos.x == doctest::Approx(0.0f).epsilon(0.001));
        CHECK(child.pos.y == doctest::Approx(0.0f).epsilon(0.001));
    }
    CHECK(world.registry().get<slw::ecs::WorldTransform>(pump).pos.z == doctest::Approx(100.0f));
    CHECK(world.registry().get<slw::ecs::WorldTransform>(piston).pos.z == doctest::Approx(120.0f));
}

TEST_CASE("TripleBuffer SPSC publish, overwrite, and acquire semantics") {
    slw::sim::TripleBuffer<int> tb;
    CHECK(!tb.acquire());

    tb.write_buffer() = 10;
    tb.publish();
    CHECK(tb.acquire());
    CHECK(tb.read_buffer() == 10);
    CHECK(!tb.acquire());

    // Multiple publishes before acquire: reader sees newest snapshot only
    tb.write_buffer() = 20;
    tb.publish();
    tb.write_buffer() = 30;
    tb.publish();
    CHECK(tb.acquire());
    CHECK(tb.read_buffer() == 30);
    CHECK(!tb.acquire());
}

TEST_CASE("EntityIoQueue orders by fireTime then FIFO seq and respects timesToFire") {
    slw::sim::EntityIoQueue q;
    q.schedule(1.0, 0, 0, "a", "In1", "");
    q.schedule(0.5, 0, 0, "b", "First", "");
    q.schedule(0.5, 0, 0, "c", "Second", "");

    CHECK(!q.has_ready(0.49));
    CHECK(q.has_ready(0.50));
    CHECK(q.pop_ready().target == "b");
    CHECK(q.pop_ready().target == "c");
    CHECK(!q.has_ready(0.99));
    CHECK(q.pop_ready().target == "a");

    std::vector<slw::formats::EntityOutput> outs;
    outs.push_back(slw::formats::EntityOutput{ "OnTest", "t", "Do", "", 0.0f, 1 });
    q.fire_output_list(2.0, 0, 0, outs, "OnTest");
    q.fire_output_list(2.1, 0, 0, outs, "OnTest"); // Exhausted
    CHECK(q.size() == 1);
    CHECK(slw::sim::target_name_matches("maker_*", "maker_random_1"));
    CHECK(!slw::sim::target_name_matches("maker_*", "other_1"));
}

TEST_CASE("SimWorld logic entities: auto, relay, counter, case, timer, template") {
    const std::string ent_text = R"(
{
"classname" "logic_auto"
"OnMapSpawn" "r1,Trigger,,0,-1"
"OnMapSpawn" "tmpl,ForceSpawn,,0.1,-1"
}
{
"classname" "logic_relay"
"targetname" "r1"
"OnTrigger" "cnt,Add,5,0,-1"
"OnTrigger" "cs,InValue,alpha,0,-1"
}
{
"classname" "math_counter"
"targetname" "cnt"
"startvalue" "0"
"min" "0"
"max" "5"
"OnHitMax" "dyn,SetBodyGroup,2,0,-1"
}
{
"classname" "logic_case"
"targetname" "cs"
"Case01" "alpha"
"Case02" "beta"
"OnCase01" "dyn,Enable,,0,-1"
}
{
"classname" "point_template"
"targetname" "tmpl"
"Template01" "spawned_prop"
}
{
"classname" "prop_dynamic"
"targetname" "dyn"
"StartDisabled" "1"
"origin" "10 20 30"
}
{
"classname" "prop_dynamic"
"targetname" "spawned_prop"
"StartDisabled" "1"
"origin" "0 0 0"
}
{
"classname" "logic_timer"
"targetname" "tmr"
"RefireTime" "0.2"
"OnTimer" "cnt,Subtract,1,0,-1"
}
)";
    auto list_res = slw::formats::parse_entity_lump(ent_text);
    REQUIRE(list_res.has_value());

    slw::sim::SimWorld world;
    world.load(*list_res);

    const entt::entity dyn = world.find_first_handle_by_target("dyn");
    const entt::entity sp = world.find_first_handle_by_target("spawned_prop");
    const entt::entity cnt = world.find_first_handle_by_target("cnt");
    REQUIRE((dyn != entt::null));
    // load() drains t=0 OnMapSpawn events immediately: r1 -> cnt(+5 -> bodygroup=2) & cs(alpha -> dyn Enable)
    CHECK(world.registry().get<slw::ecs::Visibility>(dyn).visible);
    CHECK(world.registry().get<slw::ecs::Visibility>(dyn).body_group == 2u);
    CHECK(!world.registry().get<slw::ecs::Visibility>(sp).visible);

    // Ticks 1..2 advance to t=0.10 (ForceSpawn)
    world.step();
    world.step();
    CHECK(world.registry().get<slw::ecs::Visibility>(sp).visible);

    // Ticks 3..4 advance to t=0.20 (logic_timer fires OnTimer -> drains Subtract 1 on same tick)
    world.step();
    world.step();
    CHECK(world.registry().get<slw::sim::MathCounterComponent>(cnt).value == doctest::Approx(4.0f));
}

TEST_CASE("SimWorld rigid motion: func_door, func_rotating, func_tracktrain, parenting, camera") {
    const std::string ent_text = R"(
{
"classname" "func_door"
"targetname" "door1"
"origin" "0 0 0"
"movedir" "0 0 0"
"speed" "200"
"lip" "10"
"model" "*1"
}
{
"classname" "func_rotating"
"targetname" "rot1"
"origin" "100 0 0"
"maxspeed" "90"
"spawnflags" "1"
"model" "*2"
}
{
"classname" "prop_dynamic"
"targetname" "child_prop"
"parentname" "rot1"
"origin" "110 0 0"
}
{
"classname" "path_track"
"targetname" "pt1"
"target" "pt2"
"origin" "0 100 0"
}
{
"classname" "path_track"
"targetname" "pt2"
"origin" "100 100 0"
"OnPass" "door1,Open,,0,-1"
}
{
"classname" "func_tracktrain"
"targetname" "train1"
"target" "pt1"
"origin" "0 100 0"
"speed" "200"
"startspeed" "200"
"model" "*3"
}
{
"classname" "point_viewcontrol"
"targetname" "cam1"
"target" "train1"
"origin" "0 0 0"
"fov" "75"
}
{
"classname" "env_zoom"
"targetname" "zm1"
"FOV" "60"
}
)";
    auto list_res = slw::formats::parse_entity_lump(ent_text);
    REQUIRE(list_res.has_value());

    std::vector<slw::sim::EntityBounds> bounds;
    bounds.push_back(slw::sim::EntityBounds{ 0u, glm::vec3(0.0f), glm::vec3(110.0f, 16.0f, 64.0f) });

    slw::sim::SimWorld world;
    world.load(*list_res, bounds);

    const entt::entity door = world.find_first_handle_by_target("door1");
    const entt::entity rot = world.find_first_handle_by_target("rot1");
    const entt::entity child = world.find_first_handle_by_target("child_prop");
    const entt::entity train = world.find_first_handle_by_target("train1");

    // Step 1.0 second (20 ticks at 20 Hz):
    // - train1 moves from (0,100,0) -> (100,100,0) in 0.5s, fires pt2 OnPass -> opens door1 (travel = 110-10 = 100 in 0.5s)
    // - rot1 rotates 90 deg CCW around Z -> child_prop swings from (110,0,0) to ~(100,10,0)
    world.dispatch_input("zm1", "Zoom");
    for (int i = 0; i < 22; ++i) {
        world.step();
    }

    CHECK(world.registry().get<slw::ecs::WorldTransform>(train).pos.x == doctest::Approx(100.0f).epsilon(0.5));
    CHECK(world.registry().get<slw::ecs::WorldTransform>(door).pos.x == doctest::Approx(100.0f).epsilon(0.5));
    CHECK(world.registry().get<slw::ecs::WorldTransform>(rot).angles.y == doctest::Approx(99.0f).epsilon(1.0));
    // Child rotated 99 deg around (100,0,0) from offset (10,0,0)
    CHECK(world.registry().get<slw::ecs::WorldTransform>(child).pos.y > 9.0f);

    slw::sim::SimSnapshot snap{};
    world.write_snapshot(snap);
    CHECK(snap.camera.active);
    CHECK(snap.camera.curr_fov43 == doctest::Approx(60.0f));
    CHECK(snap.camera.curr_angles.y == doctest::Approx(45.0f).epsilon(0.5));
    CHECK(!snap.transforms.empty());
}

TEST_CASE("SimThread parks cleanly on PauseState and wakes on unpause") {
    auto list_res = slw::formats::parse_entity_lump(R"(
{
"classname" "func_rotating"
"targetname" "spinner"
"maxspeed" "90"
"spawnflags" "1"
}
)");
    REQUIRE(list_res.has_value());

    slw::sim::SimWorld world;
    world.load(*list_res);
    slw::sim::TripleBuffer<slw::sim::SimSnapshot> tb;
    slw::PauseState pause_state;
    pause_state.set_reason(slw::PauseReason::Manual, true);

    slw::sim::SimThread thread;
    thread.start(world, tb, pause_state);
    std::this_thread::sleep_for(std::chrono::milliseconds(120));
    CHECK(tb.acquire());
    const uint64_t paused_ticks = tb.read_buffer().tick_index;
    CHECK(paused_ticks == 0u);

    pause_state.set_reason(slw::PauseReason::Manual, false);
    thread.notify_state_changed();
    std::this_thread::sleep_for(std::chrono::milliseconds(180));
    CHECK(tb.acquire());
    CHECK(tb.read_buffer().tick_index >= 2u);

    thread.stop();
    CHECK(!thread.is_running());
}

TEST_CASE("SimThread snapshot interpolation timeline advances uniformly across ticks") {
    slw::sim::SimWorld world;
    world.load(slw::formats::EntityList{});
    slw::sim::TripleBuffer<slw::sim::SimSnapshot> tb;
    slw::PauseState pause_state;
    slw::sim::SimThread thread;
    thread.start(world, tb, pause_state);
    REQUIRE(tb.acquire());
    const double first_time = tb.read_buffer().tick_time;
    const uint64_t first_tick = tb.read_buffer().tick_index;

    uint64_t observed_ticks = 0u;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (observed_ticks < 6u && std::chrono::steady_clock::now() < deadline) {
        if (tb.acquire()) {
            const auto& snap = tb.read_buffer();
            observed_ticks = snap.tick_index - first_tick;
            // Delivery jitter must not shift the render timeline or modulate animation speed.
            const double elapsed = snap.tick_time - first_time;
            CHECK(std::abs(elapsed - static_cast<double>(observed_ticks) * slw::sim::k_sim_dt) < 1e-5);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    thread.stop();
    CHECK(observed_ticks >= 6u);
}

TEST_CASE("Snapshot interpolation keeps moving uniformly despite delayed tick delivery") {
    slw::sim::SnapshotInterpolationBuffer buffer;
    slw::sim::SimSnapshot snapshot;
    snapshot.transforms.resize(1u);
    // A prop moves at 100 units/s. The second tick arrives 20 ms late.
    snapshot.tick_index = 1u;
    snapshot.prev_sim_time = 0.0;
    snapshot.sim_time = 0.05;
    snapshot.tick_time = 10.05;
    snapshot.transforms[0].prev_pos.x = 0.0f;
    snapshot.transforms[0].curr_pos.x = 5.0f;
    buffer.push(snapshot);

    auto position_at = [&](double now) {
        const auto sample = buffer.sample(now);
        return slw::sim::interpolate_transform_matrix(sample.snapshot.transforms[0], sample.alpha)[3].x;
    };
    CHECK(position_at(10.100) == doctest::Approx(2.5f));
    CHECK(position_at(10.115) == doctest::Approx(4.0f));

    snapshot.tick_index = 2u;
    snapshot.prev_sim_time = 0.05;
    snapshot.sim_time = 0.10;
    snapshot.tick_time = 10.10;
    snapshot.transforms[0].prev_pos.x = 5.0f;
    snapshot.transforms[0].curr_pos.x = 10.0f;
    buffer.push(snapshot); // delivered at 10.120
    CHECK(position_at(10.120) == doctest::Approx(4.5f));
    CHECK(position_at(10.125) == doctest::Approx(5.0f));
    CHECK(position_at(10.140) == doctest::Approx(6.5f));
}

TEST_CASE("Snapshot interpolation resets history after pause or map replacement and clamps stalls") {
    slw::sim::SnapshotInterpolationBuffer buffer;
    CHECK(buffer.sample(10.0).snapshot.transforms.empty());
    slw::sim::SimSnapshot snapshot;
    snapshot.transforms.resize(1u);
    snapshot.tick_index = 1u;
    snapshot.prev_sim_time = 0.0;
    snapshot.sim_time = 0.05;
    snapshot.tick_time = 10.05;
    buffer.push(snapshot);
    CHECK(buffer.sample(9.0).alpha == 0.0f);
    CHECK(buffer.sample(11.0).alpha == 1.0f);

    // Resume after a pause: old wall-clock history must not be selected.
    snapshot.tick_index = 2u;
    snapshot.prev_sim_time = 0.05;
    snapshot.sim_time = 0.10;
    snapshot.tick_time = 20.10;
    buffer.push(snapshot);
    CHECK(buffer.sample(20.10).snapshot.tick_index == 2u);
    CHECK(buffer.sample(20.10).alpha == 0.0f);
    CHECK(buffer.sample(20.15).alpha == doctest::Approx(0.5f));

    // A catch-up publication can skip intermediate tick pairs.
    snapshot.tick_index = 5u;
    snapshot.prev_sim_time = 0.20;
    snapshot.sim_time = 0.25;
    snapshot.tick_time = 20.25;
    buffer.push(snapshot);
    CHECK(buffer.sample(20.30).snapshot.tick_index == 5u);
    CHECK(buffer.sample(20.30).alpha == doctest::Approx(0.5f));

    // clear() must hide the previous map even before its first new snapshot arrives.
    buffer.clear();
    CHECK(buffer.sample(20.30).snapshot.transforms.empty());
    snapshot.tick_index = 0u;
    snapshot.sim_time = 0.0;
    snapshot.prev_sim_time = 0.0;
    snapshot.tick_time = 21.0;
    buffer.push(snapshot);
    CHECK(buffer.sample(21.0).snapshot.tick_index == 0u);
    CHECK(buffer.sample(21.0).alpha == 1.0f);
}

TEST_CASE("Optional real HL2 M6 entity & prop_dynamic loading: background01, background03, background06") {
    auto hl2_dir = slw::vfs::find_hl2_game_dir();
    if (!hl2_dir) return;

    slw::vfs::FileSystem vfs;
    REQUIRE(vfs.mount_game_directory(*hl2_dir).has_value());

    for (const char* map_name : { "background01", "background03", "background06" }) {
        auto scene_res = slw::scene::load_world_scene_from_vfs(vfs, map_name);
        REQUIRE(scene_res.has_value());
        std::vector<slw::sim::EntityBounds> bounds;
        for (const auto& de : scene_res->dynamic_entities) {
            bounds.push_back(slw::sim::EntityBounds{ de.entity_id, de.local_mins, de.local_maxs });
        }
        slw::sim::SimWorld world;
        world.load(scene_res->entities, bounds);
        for (int i = 0; i < 40; ++i) {
            world.step();
        }
        slw::sim::SimSnapshot snap{};
        world.write_snapshot(snap);
        CHECK(snap.tick_index == 40u);
        if (std::string_view(map_name) == "background03" || std::string_view(map_name) == "background06") {
            CHECK(scene_res->dynamic_prop_count > 0u);
        }
    }

    vfs.unmount_pakfile();
}

TEST_CASE("M6 regressions: door Toggle, start-open parent, tracktrain reverse/teleport, roll, OutValue, bodygroup") {
    // 1. Door Toggle must open/close (not flip visibility); start-open door + parented child stays attached.
    {
        auto list_res = slw::formats::parse_entity_lump(R"(
{
"classname" "func_door"
"targetname" "d_tog"
"origin" "0 0 0"
"movedir" "0 0 0"
"speed" "200"
"lip" "0"
"model" "*1"
}
{
"classname" "func_door"
"targetname" "d_open"
"origin" "0 0 0"
"movedir" "0 0 0"
"speed" "200"
"lip" "0"
"spawnflags" "1"
"model" "*2"
}
{
"classname" "prop_dynamic"
"targetname" "d_child"
"parentname" "d_open"
"origin" "50 0 0"
}
)");
        REQUIRE(list_res.has_value());
        std::vector<slw::sim::EntityBounds> bounds = {
            { 0u, glm::vec3(0.0f), glm::vec3(100.0f, 10.0f, 10.0f) },
            { 1u, glm::vec3(0.0f), glm::vec3(100.0f, 10.0f, 10.0f) },
        };
        slw::sim::SimWorld w;
        w.load(*list_res, bounds);
        const entt::entity d_tog = w.find_first_handle_by_target("d_tog");
        const entt::entity d_open = w.find_first_handle_by_target("d_open");
        const entt::entity d_child = w.find_first_handle_by_target("d_child");

        // Start-open door starts at x=100; child stays at world x=50 (offset -50)
        CHECK(w.registry().get<slw::ecs::WorldTransform>(d_open).pos.x == doctest::Approx(100.0f));
        CHECK(w.registry().get<slw::ecs::WorldTransform>(d_child).pos.x == doctest::Approx(50.0f));

        // Toggle d_tog opens it while keeping it visible
        w.dispatch_input("d_tog", "Toggle");
        for (int i = 0; i < 12; ++i)
            w.step();
        CHECK(w.registry().get<slw::ecs::Visibility>(d_tog).visible);
        CHECK(w.registry().get<slw::ecs::WorldTransform>(d_tog).pos.x == doctest::Approx(100.0f).epsilon(0.5));
        w.dispatch_input("d_tog", "Toggle");
        for (int i = 0; i < 12; ++i)
            w.step();
        CHECK(w.registry().get<slw::ecs::Visibility>(d_tog).visible);
        CHECK(w.registry().get<slw::ecs::WorldTransform>(d_tog).pos.x == doctest::Approx(0.0f).epsilon(0.5));
    }

    // 2. func_tracktrain initial snap, reverse travel, and TeleportToPathTrack without lerp smear
    {
        auto list_res = slw::formats::parse_entity_lump(R"(
{
"classname" "path_track"
"targetname" "p1"
"target" "p2"
"origin" "10 0 0"
}
{
"classname" "path_track"
"targetname" "p2"
"origin" "110 0 0"
}
{
"classname" "func_tracktrain"
"targetname" "tr"
"target" "p1"
"origin" "0 0 0"
"speed" "200"
"startspeed" "200"
}
)");
        REQUIRE(list_res.has_value());
        slw::sim::SimWorld w;
        w.load(*list_res);
        const entt::entity tr = w.find_first_handle_by_target("tr");
        // Snapped to p1 at spawn
        CHECK(w.registry().get<slw::ecs::WorldTransform>(tr).pos.x == doctest::Approx(10.0f));
        for (int i = 0; i < 11; ++i)
            w.step();
        CHECK(w.registry().get<slw::ecs::WorldTransform>(tr).pos.x == doctest::Approx(110.0f).epsilon(0.5));

        // Reverse back to p1
        w.dispatch_input("tr", "StartBackward");
        for (int i = 0; i < 11; ++i)
            w.step();
        CHECK(w.registry().get<slw::ecs::WorldTransform>(tr).pos.x == doctest::Approx(10.0f).epsilon(0.5));

        // Teleport snaps both prev_pos and pos
        w.dispatch_input("tr", "TeleportToPathTrack", "p2");
        w.step();
        CHECK(w.registry().get<slw::ecs::WorldTransform>(tr).pos.x == doctest::Approx(110.0f));
        CHECK(w.registry().get<slw::ecs::WorldTransform>(tr).prev_pos.x == doctest::Approx(110.0f));
    }

    // 3. Multi-level parenting + roll preservation on ClearParent + Kill active camera/zoom
    {
        auto list_res = slw::formats::parse_entity_lump(R"(
{
"classname" "func_rotating"
"targetname" "a"
"origin" "0 0 0"
"angles" "0 0 0"
"maxspeed" "60"
"spawnflags" "5"
}
{
"classname" "prop_dynamic"
"targetname" "b"
"parentname" "a"
"origin" "0 10 0"
}
{
"classname" "prop_dynamic"
"targetname" "c"
"parentname" "b"
"origin" "0 20 0"
}
{
"classname" "point_viewcontrol"
"targetname" "cam"
"origin" "0 0 0"
}
{
"classname" "env_zoom"
"targetname" "zm"
"FOV" "50"
}
{
"classname" "logic_auto"
"OnMapSpawn" "zm,Zoom,,0,-1"
}
)");
        REQUIRE(list_res.has_value());
        slw::sim::SimWorld w;
        w.load(*list_res);
        // t=0 OnMapSpawn Zoom flushed during load()!
        slw::sim::SimSnapshot snap0{};
        w.write_snapshot(snap0);
        CHECK(snap0.camera.curr_fov43 == doctest::Approx(50.0f));

        // Step 0.5 s (10 ticks) so parent 'a' rolls 30 deg around X -> propagates through 'b' to 'c'
        for (int i = 0; i < 10; ++i)
            w.step();
        const entt::entity c = w.find_first_handle_by_target("c");
        CHECK(w.registry().get<slw::ecs::WorldTransform>(c).angles.z == doctest::Approx(30.0f).epsilon(0.5));
        w.dispatch_input("c", "ClearParent");
        w.dispatch_input("cam", "Kill");
        w.dispatch_input("zm", "Kill");
        w.step();
        CHECK(w.registry().get<slw::ecs::LocalTransform>(c).angles.z == doctest::Approx(30.0f).epsilon(0.5));
        slw::sim::SimSnapshot snap1{};
        w.write_snapshot(snap1);
        CHECK(!snap1.camera.active);
    }

    // 4. logic_case OnDefault/PickRandomShuffle + math_counter OutValue default param + SetValueNoFire + OnHitMin
    {
        auto list_res = slw::formats::parse_entity_lump(R"(
{
"classname" "math_counter"
"targetname" "mc"
"startvalue" "2"
"min" "0"
"max" "10"
"OutValue" "lc,InValue,,0,-1"
"OnHitMin" "target_min,Enable,,0,-1"
}
{
"classname" "logic_case"
"targetname" "lc"
"Case01" "5.000000"
"OnCase01" "target_hit,Enable,,0,-1"
"OnDefault" "target_def,Enable,,0,-1"
}
{
"classname" "prop_dynamic"
"targetname" "target_hit"
"StartDisabled" "1"
}
{
"classname" "prop_dynamic"
"targetname" "target_def"
"StartDisabled" "1"
}
{
"classname" "prop_dynamic"
"targetname" "target_min"
"StartDisabled" "1"
}
)");
        REQUIRE(list_res.has_value());
        slw::sim::SimWorld w;
        w.load(*list_res);
        w.dispatch_input("mc", "SetValueNoFire", "5");
        w.step();
        CHECK(!w.registry().get<slw::ecs::Visibility>(w.find_first_handle_by_target("target_hit")).visible);
        w.dispatch_input("mc", "GetValue");
        w.step();
        CHECK(w.registry().get<slw::ecs::Visibility>(w.find_first_handle_by_target("target_hit")).visible);
        w.dispatch_input("mc", "Subtract", "10");
        w.step();
        CHECK(w.registry().get<slw::ecs::Visibility>(w.find_first_handle_by_target("target_min")).visible);
        CHECK(w.registry().get<slw::ecs::Visibility>(w.find_first_handle_by_target("target_def")).visible);
    }

    // 5. lerp_qangle wraparound & active_sub_model_for_body_group
    const glm::vec3 wrapped =
        slw::sim::lerp_qangle(glm::vec3(0.0f, 175.0f, 0.0f), glm::vec3(0.0f, -175.0f, 0.0f), 0.5f);
    CHECK(std::abs(wrapped.y) == doctest::Approx(180.0f).epsilon(0.1));

    slw::formats::ParsedStaticModel mdl{};
    mdl.body_part_base_values = { 1u, 0u };
    mdl.body_part_model_counts = { 3u, 2u };
    CHECK(mdl.active_sub_model_for_body_group(2u, 0u) == 2u);
    CHECK(mdl.active_sub_model_for_body_group(5u, 0u) == 2u);
    CHECK(mdl.active_sub_model_for_body_group(1u, 1u) == 0u);
}

TEST_CASE("SimThread rapid pause/unpause stress test (no lost wakeup)") {
    auto list_res = slw::formats::parse_entity_lump(R"(
{
"classname" "func_rotating"
"targetname" "s"
"maxspeed" "90"
"spawnflags" "1"
}
)");
    REQUIRE(list_res.has_value());
    slw::sim::SimWorld world;
    world.load(*list_res);
    slw::sim::TripleBuffer<slw::sim::SimSnapshot> tb;
    slw::PauseState pause_state;
    slw::sim::SimThread thread;
    thread.start(world, tb, pause_state);

    for (int i = 0; i < 20; ++i) {
        pause_state.set_reason(slw::PauseReason::Manual, true);
        thread.notify_state_changed();
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        pause_state.set_reason(slw::PauseReason::Manual, false);
        thread.notify_state_changed();
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }

    (void)tb.acquire();
    const uint64_t before = tb.read_buffer().tick_index;
    std::this_thread::sleep_for(std::chrono::milliseconds(180));
    CHECK(tb.acquire());
    CHECK(tb.read_buffer().tick_index > before);
    thread.stop();
}

TEST_CASE("M7 SimWorld: env_fog_controller, env_tonemap_controller, and env_sprite I/O") {
    const std::string ent_text = R"(
{
"classname" "logic_auto"
"OnMapSpawn" "tm,SetAutoExposureMin,0.4,0,-1"
"OnMapSpawn" "tm,SetAutoExposureMax,2.5,0,-1"
"OnMapSpawn" "tm,SetTonemapRate,0.5,0,-1"
"OnMapSpawn" "tm,SetBloomScale,1.2,0,-1"
}
{
"classname" "env_fog_controller"
"targetname" "fog1"
"fogenable" "1"
"fogstart" "256"
"fogend" "4096"
"fogcolor" "100 150 200"
"foglerptime" "0.2"
}
{
"classname" "env_tonemap_controller"
"targetname" "tm"
}
{
"classname" "env_sprite"
"targetname" "spr1"
"spawnflags" "1"
"scale" "0.5"
"renderamt" "200"
"rendercolor" "255 128 0"
"rendermode" "9"
"origin" "1 2 3"
}
{
"classname" "env_sprite"
"spawnflags" "0"
"scale" "1.0"
"renderamt" "128"
"rendercolor" "255 255 255"
"rendermode" "5"
"origin" "4 5 6"
}
)";
    auto list_res = slw::formats::parse_entity_lump(ent_text);
    REQUIRE(list_res.has_value());

    slw::sim::SimWorld world;
    world.load(*list_res);

    slw::sim::SimSnapshot snap{};
    world.write_snapshot(snap);
    CHECK(snap.tonemap.active);
    CHECK(snap.tonemap.auto_exposure_min == doctest::Approx(0.4f));
    CHECK(snap.tonemap.auto_exposure_max == doctest::Approx(2.5f));
    CHECK(snap.tonemap.tonemap_rate == doctest::Approx(0.5f));
    CHECK(snap.tonemap.bloom_scale == doctest::Approx(1.2f));
    CHECK(snap.fog.active);
    CHECK(snap.fog.enabled);
    CHECK(snap.fog.start == doctest::Approx(256.0f));
    CHECK(snap.fog.end == doctest::Approx(4096.0f));
    REQUIRE(snap.sprites.size() == 2);
    CHECK(snap.sprites[0].visible);
    CHECK(snap.sprites[1].visible); // Unnamed sprite starts visible even with spawnflags=0

    // Fog lerp intermediate linearity check (duration = 0.2s = 4 ticks -> tick 2 must be exact midpoint)
    world.dispatch_input("fog1", "SetEndDistLerpTo", "1024");
    world.dispatch_input("fog1", "StartFogTransition");
    world.dispatch_input("spr1", "HideSprite");
    world.dispatch_input("spr1", "SetScale", "0.25");
    world.dispatch_input("spr1", "Color", "0 255 128");
    world.step(); // drains inputs & t=0.05 (wait: StartFogTransition captures from_end_dist=4096, start_time=0.05)
    world.step(); // t=0.10 -> elapsed=0.05 -> t=0.25
    world.step(); // t=0.15 -> elapsed=0.10 -> t=0.50
    const uint32_t spr1_id = world.find_first_entity_by_target("spr1");
    auto find_sprite = [&](uint32_t eid) -> const slw::sim::SpriteSnapshot* {
        for (const auto& s : snap.sprites) {
            if (s.entity_id == eid) return &s;
        }
        return nullptr;
    };
    world.write_snapshot(snap);
    CHECK(snap.fog.end == doctest::Approx(2560.0f).epsilon(1.0)); // exact linear midpoint (4096 + 1024) / 2
    const auto* spr1_mid = find_sprite(spr1_id);
    REQUIRE(spr1_mid != nullptr);
    CHECK(!spr1_mid->visible);
    CHECK(spr1_mid->scale == doctest::Approx(0.25f));
    CHECK(spr1_mid->color.g == doctest::Approx(1.0f));

    for (int i = 0; i < 4; ++i)
        world.step();
    world.write_snapshot(snap);
    CHECK(snap.fog.end == doctest::Approx(1024.0f).epsilon(1.0));

    // Immediate Set* and TurnOff preserve active=true even when fogend <= fogstart
    world.dispatch_input("fog1", "SetStartDist", "500");
    world.dispatch_input("fog1", "SetEndDist", "400");
    world.dispatch_input("fog1", "SetColor", "300 -10 128");
    world.dispatch_input("fog1", "TurnOff");
    world.dispatch_input("spr1", "ShowSprite");
    world.step();
    world.write_snapshot(snap);
    CHECK(snap.fog.active);
    CHECK(!snap.fog.enabled);
    CHECK(snap.fog.start == doctest::Approx(500.0f));
    CHECK(snap.fog.end == doctest::Approx(400.0f));
    CHECK(snap.fog.color.r == doctest::Approx(1.0f));
    CHECK(snap.fog.color.g == doctest::Approx(0.0f));
    CHECK(snap.sprites[0].visible);
}

TEST_CASE("M7 SimWorld: SF_FOG_MASTER selects master env_fog_controller and zero-duration lerp") {
    const std::string ent_text = R"(
{
"classname" "env_fog_controller"
"targetname" "secondary"
"fogenable" "1"
"fogstart" "100"
"fogend" "200"
"spawnflags" "0"
}
{
"classname" "env_fog_controller"
"targetname" "master"
"fogenable" "1"
"fogstart" "300"
"fogend" "900"
"foglerptime" "0"
"spawnflags" "1"
}
)";
    auto list_res = slw::formats::parse_entity_lump(ent_text);
    REQUIRE(list_res.has_value());
    slw::sim::SimWorld world;
    world.load(*list_res);
    slw::sim::SimSnapshot snap{};
    world.write_snapshot(snap);
    CHECK(snap.fog.active);
    CHECK(snap.fog.start == doctest::Approx(300.0f));
    CHECK(snap.fog.end == doctest::Approx(900.0f));

    world.dispatch_input("master", "SetEndDistLerpTo", "1200");
    world.dispatch_input("master", "StartFogTransition");
    world.step();
    world.write_snapshot(snap);
    CHECK(snap.fog.end == doctest::Approx(1200.0f));
}

TEST_CASE("Clustered ECS SimWorld: dynamic light I/O, flicker styles, and stress spawners") {
    const std::string ent_text = R"(
{
"classname" "light"
"targetname" "lamp1"
"origin" "10 20 30"
"_light" "255 255 255 255"
"style" "9"
}
{
"classname" "light_dynamic"
"targetname" "dlamp"
"origin" "0 0 50"
"rendercolor" "255 0 0"
"brightness" "2"
"distance" "300"
}
)";
    auto list_res = slw::formats::parse_entity_lump(ent_text);
    REQUIRE(list_res.has_value());

    slw::sim::SimWorld world;
    world.load(*list_res);

    slw::sim::SimSnapshot snap{};
    world.write_snapshot(snap);
    REQUIRE(snap.lights.size() == 2);

    // TurnOff / TurnOn / Toggle / Color / SetPattern
    world.dispatch_input("lamp1", "TurnOff");
    world.step();
    world.write_snapshot(snap);
    bool saw_lamp_off = false;
    for (const auto& l : snap.lights) {
        if (l.entity_id == 0)
            saw_lamp_off = (l.curr_intensity == 0.0f && (l.flags & slw::ecs::k_light_flag_enabled) == 0u);
    }
    CHECK(saw_lamp_off);

    world.dispatch_input("lamp1", "TurnOn");
    world.dispatch_input("lamp1", "SetPattern", "z"); // 25/12
    world.dispatch_input("lamp1", "Color", "0 255 0");
    world.step();
    world.write_snapshot(snap);
    for (const auto& l : snap.lights) {
        if (l.entity_id == 0) {
            CHECK((l.flags & slw::ecs::k_light_flag_enabled) != 0u);
            CHECK(l.prev_intensity == doctest::Approx(0.0f));
            CHECK(l.curr_intensity == doctest::Approx(25.0f / 12.0f).epsilon(0.01));
            CHECK(l.linear_color.g == doctest::Approx(1.0f));
            CHECK(l.linear_color.r == doctest::Approx(0.0f));
        }
    }

    // Stress spawners (1024 lights + 1000 entities) advance deterministically with finite positions
    world.spawn_stress_lights(1024, glm::vec3(100.0f, 200.0f, 0.0f));
    world.spawn_stress_entities(1000, glm::vec3(100.0f, 200.0f, 0.0f));
    world.step();
    world.step();
    world.write_snapshot(snap);
    CHECK(snap.lights.size() == 1026);
    CHECK(snap.transforms.size() >= 1000);
    size_t moved_count = 0;
    for (const auto& l : snap.lights) {
        CHECK(std::isfinite(l.curr_pos.x));
        CHECK(std::isfinite(l.curr_pos.y));
        CHECK(std::isfinite(l.curr_pos.z));
        if (glm::length(l.curr_pos - l.prev_pos) > 1e-4f) ++moved_count;
    }
    CHECK(moved_count >= 1000);
}

TEST_CASE("Memory hardening: EntityIoQueue cap and Kill/KillHierarchy cleanup") {
    // 1. EntityIoQueue enforces k_max_pending_events cap.
    {
        slw::sim::EntityIoQueue q;
        for (size_t i = 0; i < slw::sim::k_max_pending_events + 64u; ++i) {
            q.schedule(1.0 + static_cast<double>(i), 0u, 0u, "t", "in", "");
        }
        CHECK(q.size() == slw::sim::k_max_pending_events);
        q.clear();
        CHECK(q.size() == 0u);
    }

    // 2. KillHierarchy kills descendants, and Kill clears active fog/tonemap controllers.
    const std::string ent_text = R"(
{
"classname" "func_door"
"targetname" "root_parent"
"origin" "0 0 0"
}
{
"classname" "func_brush"
"targetname" "child_a"
"parentname" "root_parent"
"origin" "10 0 0"
}
{
"classname" "func_brush"
"targetname" "grandchild_b"
"parentname" "child_a"
"origin" "20 0 0"
}
{
"classname" "env_fog_controller"
"targetname" "fog_ctrl"
"fogenable" "1"
"fogstart" "100"
"fogend" "800"
"spawnflags" "1"
}
{
"classname" "env_tonemap_controller"
"targetname" "tm_ctrl"
"SetAutoExposureMin" "0.5"
"SetAutoExposureMax" "2.0"
}
)";
    auto list_res = slw::formats::parse_entity_lump(ent_text);
    REQUIRE(list_res.has_value());

    slw::sim::SimWorld world;
    world.load(*list_res);

    const entt::entity h_root = world.find_first_handle_by_target("root_parent");
    const entt::entity h_child = world.find_first_handle_by_target("child_a");
    const entt::entity h_grand = world.find_first_handle_by_target("grandchild_b");
    REQUIRE((h_root != entt::null));
    REQUIRE((h_child != entt::null));
    REQUIRE((h_grand != entt::null));

    world.dispatch_input("root_parent", "KillHierarchy");
    world.dispatch_input("fog_ctrl", "Kill");
    world.dispatch_input("tm_ctrl", "Kill");
    world.step();

    CHECK(!world.registry().get<slw::ecs::Visibility>(h_root).alive);
    CHECK(!world.registry().get<slw::ecs::Visibility>(h_child).alive);
    CHECK(!world.registry().get<slw::ecs::Visibility>(h_grand).alive);

    // After Kill, fog/tonemap entities must not be re-read on subsequent steps.
    const entt::entity h_fog = world.find_first_handle_by_target("fog_ctrl");
    const entt::entity h_tm = world.find_first_handle_by_target("tm_ctrl");
    REQUIRE((h_fog != entt::null));
    REQUIRE((h_tm != entt::null));
    CHECK(!world.registry().get<slw::ecs::Visibility>(h_fog).alive);
    CHECK(!world.registry().get<slw::ecs::Visibility>(h_tm).alive);
}

TEST_CASE("SimWorld emits warm dynamic point lights for live npc_antlion_grub entities") {
    const std::string ent_text = R"(
{
"classname" "npc_antlion_grub"
"targetname" "grub_live"
"origin" "100 200 50"
"angles" "0 0 0"
"spawnflags" "4"
}
{
"classname" "npc_antlion_grub"
"targetname" "grub_template"
"origin" "300 400 50"
"angles" "0 0 0"
"spawnflags" "2048"
}
)";
    auto list_res = slw::formats::parse_entity_lump(ent_text);
    REQUIRE(list_res.has_value());

    slw::sim::SimWorld world;
    world.load(*list_res);
    world.step();

    slw::sim::SimSnapshot snap{};
    world.write_snapshot(snap);

    // Only the live grub emits a bioluminescent dynamic point light (template grub skipped)
    REQUIRE(snap.lights.size() == 1u);
    CHECK(snap.lights[0].kind == static_cast<uint8_t>(slw::ecs::LightKind::Point));
    CHECK((snap.lights[0].flags & slw::ecs::k_light_flag_enabled) != 0u);
    CHECK((snap.lights[0].flags & slw::ecs::k_light_flag_dynamic) != 0u);
    // Tail-anchored slightly behind (+X forward -> -X tail) and above (+Z) the grub origin
    CHECK(snap.lights[0].curr_pos.x == doctest::Approx(90.0f));
    CHECK(snap.lights[0].curr_pos.z == doctest::Approx(60.0f));
    CHECK(snap.lights[0].curr_intensity > 100.0f);
    CHECK(snap.lights[0].radius > 64.0f);
}

TEST_CASE("SimWorld tracks prop_physics variants and drives Visibility + body_group") {
    const std::string ent_text = R"(
{
"classname" "prop_physics"
"targetname" "phys_a"
"model" "models/props_docks/channelmarker01b.mdl"
"origin" "10 20 30"
"SetBodyGroup" "2"
}
{
"classname" "prop_physics_multiplayer"
"targetname" "phys_b"
"model" "models/props_junk/wood_crate001a.mdl"
"origin" "40 50 60"
}
{
"classname" "prop_physics_override"
"targetname" "phys_c"
"model" "models/props_canal/boat001a.mdl"
"origin" "70 80 90"
}
{
"classname" "prop_physics_respawnable"
"targetname" "phys_d"
"model" "models/props_junk/garbage_plasticbottle001a.mdl"
"origin" "100 110 120"
}
)";
    auto list_res = slw::formats::parse_entity_lump(ent_text);
    REQUIRE(list_res.has_value());

    slw::sim::SimWorld world;
    world.load(*list_res);
    world.step();

    slw::sim::SimSnapshot snap{};
    world.write_snapshot(snap);
    REQUIRE(snap.transforms.size() == 4u);

    const uint32_t id_a = world.find_first_entity_by_target("phys_a");
    auto find_tr = [&](uint32_t eid) -> const slw::sim::EntityRenderTransform* {
        for (const auto& t : snap.transforms) {
            if (t.entity_id == eid) return &t;
        }
        return nullptr;
    };
    const auto* tr_a = find_tr(id_a);
    REQUIRE(tr_a != nullptr);
    CHECK(tr_a->visible);
    CHECK(tr_a->body_group == 2u);

    world.dispatch_input("phys_a", "Disable");
    world.dispatch_input("phys_a", "SetBodyGroup", "5");
    world.step();
    world.write_snapshot(snap);
    tr_a = find_tr(id_a);
    REQUIRE(tr_a != nullptr);
    CHECK(!tr_a->visible);
    CHECK(tr_a->body_group == 5u);

    world.dispatch_input("phys_a", "Enable");
    world.step();
    world.write_snapshot(snap);
    tr_a = find_tr(id_a);
    REQUIRE(tr_a != nullptr);
    CHECK(tr_a->visible);
}

TEST_CASE("SimWorld npc_helicopter path_track continuity, stop/resume, SetTrack, banking decay, and self-loop guard") {
    const std::string ent_text = R"(
{
"classname" "path_track"
"targetname" "pt_1"
"target" "pt_2"
"origin" "0 0 200"
"OnPass" "counter,Add,1,0,-1"
}
{
"classname" "path_track"
"targetname" "pt_2"
"target" "pt_3"
"origin" "1000 0 200"
"OnPass" "counter,Add,1,0,-1"
}
{
"classname" "path_track"
"targetname" "pt_3"
"target" "pt_4"
"origin" "1000 1000 200"
"OnPass" "counter,Add,1,0,-1"
}
{
"classname" "path_track"
"targetname" "pt_4"
"target" "pt_4"
"origin" "1000 2000 200"
"OnPass" "counter,Add,1,0,-1"
}
{
"classname" "math_counter"
"targetname" "counter"
"startvalue" "0"
"min" "0"
"max" "100"
}
{
"classname" "npc_helicopter"
"targetname" "heli"
"target" "pt_1"
"origin" "-500 0 200"
"angles" "0 0 0"
}
)";
    auto list_res = slw::formats::parse_entity_lump(ent_text);
    REQUIRE(list_res.has_value());

    slw::sim::SimWorld world;
    world.load(*list_res);

    const entt::entity h_heli = world.find_first_handle_by_target("heli");
    const entt::entity h_cnt = world.find_first_handle_by_target("counter");
    REQUIRE((h_heli != entt::null));
    REQUIRE((h_cnt != entt::null));

    // Move at top speed and stop at pt_2.
    world.dispatch_input("heli", "FlyToSpecificTrackViaPath", "pt_2");
    world.dispatch_input("heli", "MoveTopSpeed");

    bool saw_nonzero_vel_at_pt1 = false;
    bool saw_bank_or_pitch = false;
    for (int i = 0; i < 120; ++i) {
        const auto& npc_before = world.registry().get<slw::sim::NpcComponent>(h_heli);
        const bool was_going_to_pt1 = (npc_before.goal_entity == world.find_first_handle_by_target("pt_1"));
        world.step();
        const auto& npc_after = world.registry().get<slw::sim::NpcComponent>(h_heli);
        if (was_going_to_pt1 && npc_after.goal_entity == world.find_first_handle_by_target("pt_2")) {
            saw_nonzero_vel_at_pt1 = glm::length(npc_after.velocity) > 100.0f;
        }
        if (std::abs(npc_after.heli_pitch) > 1.0f || std::abs(npc_after.heli_bank_roll) > 1.0f) {
            saw_bank_or_pitch = true;
        }
    }
    CHECK(saw_nonzero_vel_at_pt1);
    CHECK(saw_bank_or_pitch);

    // Stopped at pt_2: pitch and roll must decay back to 0.
    const auto& npc_stopped = world.registry().get<slw::sim::NpcComponent>(h_heli);
    CHECK(npc_stopped.goal_kind == slw::sim::NpcGoalKind::None);
    CHECK(npc_stopped.heli_stop_track.empty());
    CHECK(std::abs(npc_stopped.heli_pitch) < 0.5f);
    CHECK(std::abs(npc_stopped.heli_bank_roll) < 0.5f);
    CHECK(world.registry().get<slw::sim::MathCounterComponent>(h_cnt).value == doctest::Approx(2.0f));

    // Resume via FlyToSpecificTrackViaPath to pt_3 (now continues past stopped pt_2).
    world.dispatch_input("heli", "FlyToSpecificTrackViaPath", "pt_3");
    for (int i = 0; i < 60; ++i) {
        world.step();
    }
    CHECK(world.registry().get<slw::sim::MathCounterComponent>(h_cnt).value == doctest::Approx(3.0f));
    CHECK(world.registry().get<slw::sim::NpcComponent>(h_heli).heli_stop_track.empty());

    // SetTrack to self-referencing pt_4 must fire OnPass once and stop (no 20 Hz spam).
    world.dispatch_input("heli", "SetTrack", "pt_4");
    for (int i = 0; i < 60; ++i) {
        world.step();
    }
    CHECK(world.registry().get<slw::sim::MathCounterComponent>(h_cnt).value == doctest::Approx(4.0f));
    CHECK(world.registry().get<slw::sim::NpcComponent>(h_heli).goal_kind == slw::sim::NpcGoalKind::None);
}

TEST_CASE("SimWorld buoyancy and env_physimpact bob floating prop_physics while skipping anchored props") {
    const std::string ent_text = R"(
{
"classname" "prop_physics"
"targetname" "floating_bottle"
"model" "models/props_junk/garbage_plasticbottle001a.mdl"
"origin" "100 100 -480"
"spawnflags" "256"
}
{
"classname" "prop_physics"
"targetname" "anchored_post"
"model" "models/props_docks/channelmarker01b.mdl"
"origin" "120 100 -475"
"spawnflags" "137"
}
{
"classname" "env_physimpact"
"targetname" "impact_test"
"origin" "100 100 -423"
"magnitude" "10"
"distance" "256"
"directionentityname" "floating_bottle"
}
)";
    auto list_res = slw::formats::parse_entity_lump(ent_text);
    REQUIRE(list_res.has_value());

    slw::sim::SimWorld world;
    world.load(*list_res);
    world.set_water_surfaces({
        slw::sim::WaterSurfaceBox{ glm::vec3(0.0f, 0.0f, -480.0f), glm::vec3(500.0f, 500.0f, -480.0f), -480.0f },
    });

    const entt::entity h_bottle = world.find_first_handle_by_target("floating_bottle");
    const entt::entity h_post = world.find_first_handle_by_target("anchored_post");
    REQUIRE((h_bottle != entt::null));
    REQUIRE((h_post != entt::null));

    CHECK(world.registry().any_of<slw::sim::BuoyancyComponent>(h_bottle));
    CHECK(!world.registry().any_of<slw::sim::BuoyancyComponent>(h_post));

    // Trigger periodic env_physimpact and advance simulation.
    world.dispatch_input("impact_test", "Impact");
    world.step();
    const auto& bc_after_imp = world.registry().get<slw::sim::BuoyancyComponent>(h_bottle);
    CHECK((std::abs(bc_after_imp.vel_z) > 0.1f || std::abs(bc_after_imp.offset_z) > 0.01f));

    bool moved_z = false;
    bool tilted = false;
    for (int i = 0; i < 40; ++i) {
        world.step();
        const auto& lt_b = world.registry().get<slw::ecs::LocalTransform>(h_bottle);
        if (std::abs(lt_b.origin.z - (-480.0f)) > 0.25f) moved_z = true;
        if (std::abs(lt_b.angles.x) > 0.5f || std::abs(lt_b.angles.z) > 0.5f) tilted = true;
    }
    CHECK(moved_z);
    CHECK(tilted);

    // Anchored channel marker must stay completely stationary.
    const auto& lt_p = world.registry().get<slw::ecs::LocalTransform>(h_post);
    CHECK(lt_p.origin.z == doctest::Approx(-475.0f));
    CHECK(lt_p.angles.x == doctest::Approx(0.0f));
    CHECK(lt_p.angles.z == doctest::Approx(0.0f));
}

TEST_CASE("SimWorld buoyancy and env_physimpact edge cases: dead, wrong target, parented, NaN, large dt, re-set") {
    const std::string ent_text = R"(
{
"classname" "func_physbox"
"targetname" "anchor_box"
"origin" "100 100 -470"
}
{
"classname" "prop_physics"
"targetname" "b_live"
"model" "models/props_junk/garbage_plasticbottle001a.mdl"
"origin" "100 100 -480"
"spawnflags" "256"
}
{
"classname" "prop_physics"
"targetname" "b_dead"
"model" "models/props_junk/garbage_plasticbottle002a.mdl"
"origin" "150 100 -480"
"spawnflags" "256"
}
{
"classname" "prop_physics"
"targetname" "b_parented"
"parentname" "anchor_box"
"model" "models/props_junk/garbage_plasticbottle003a.mdl"
"origin" "110 100 -480"
"spawnflags" "256"
}
{
"classname" "env_physimpact"
"targetname" "imp_non_buoyant"
"origin" "100 100 -423"
"magnitude" "20"
"distance" "512"
"directionentityname" "anchor_box"
}
{
"classname" "env_physimpact"
"targetname" "imp_dead"
"origin" "150 100 -423"
"magnitude" "20"
"distance" "512"
"directionentityname" "b_dead"
}
{
"classname" "env_physimpact"
"targetname" "imp_nan"
"origin" "100 100 -423"
"magnitude" "nan"
"distance" "nan"
"directionentityname" "b_live"
}
)";
    auto list_res = slw::formats::parse_entity_lump(ent_text);
    REQUIRE(list_res.has_value());

    slw::sim::SimWorld world;
    world.load(*list_res);
    const std::vector<slw::sim::WaterSurfaceBox> water{
        slw::sim::WaterSurfaceBox{ glm::vec3(0.0f, 0.0f, -480.0f), glm::vec3(500.0f, 500.0f, -480.0f), -480.0f },
    };
    world.set_water_surfaces(water);

    const entt::entity h_live = world.find_first_handle_by_target("b_live");
    const entt::entity h_dead = world.find_first_handle_by_target("b_dead");
    const entt::entity h_parented = world.find_first_handle_by_target("b_parented");
    REQUIRE((h_live != entt::null));
    REQUIRE((h_dead != entt::null));
    REQUIRE((h_parented != entt::null));

    // Parented prop must never attach BuoyancyComponent.
    CHECK(!world.registry().any_of<slw::sim::BuoyancyComponent>(h_parented));

    // Explicit target_name pointing to non-buoyant anchor_box must NOT fall back to nearby b_live.
    const float live_vz_before = world.registry().get<slw::sim::BuoyancyComponent>(h_live).vel_z;
    world.dispatch_input("imp_non_buoyant", "Impact");
    world.step(0.0);
    CHECK(world.registry().get<slw::sim::BuoyancyComponent>(h_live).vel_z == doctest::Approx(live_vz_before));

    // Killed buoyant prop must be ignored by EnvPhysImpact.
    world.dispatch_input("b_dead", "Kill");
    world.step(0.0);
    const float dead_vz_before = world.registry().get<slw::sim::BuoyancyComponent>(h_dead).vel_z;
    world.dispatch_input("imp_dead", "Impact");
    world.step(0.0);
    CHECK(world.registry().get<slw::sim::BuoyancyComponent>(h_dead).vel_z == doctest::Approx(dead_vz_before));

    // NaN magnitude/distance must be sanitized and never poison BuoyancyComponent.
    world.dispatch_input("imp_nan", "Impact");
    world.step(0.05);
    const auto& bc_after_nan = world.registry().get<slw::sim::BuoyancyComponent>(h_live);
    CHECK(std::isfinite(bc_after_nan.vel_z));
    CHECK(std::isfinite(bc_after_nan.offset_z));
    CHECK(std::isfinite(bc_after_nan.cur_pitch));
    CHECK(std::isfinite(bc_after_nan.cur_roll));

    // Large dt (0.25s and 0.50s) must stay finite and bounded.
    for (int i = 0; i < 10; ++i) {
        world.step(i % 2 == 0 ? 0.25 : 0.50);
    }
    const auto& bc_after_big_dt = world.registry().get<slw::sim::BuoyancyComponent>(h_live);
    CHECK(std::isfinite(bc_after_big_dt.offset_z));
    CHECK(std::abs(bc_after_big_dt.offset_z) <= 10.0f);
    CHECK(std::abs(bc_after_big_dt.cur_pitch) <= 28.0f);
    CHECK(std::abs(bc_after_big_dt.cur_roll) <= 28.0f);

    // Repeated set_water_surfaces() must preserve original spawn home_pos (zero drift).
    const glm::vec3 orig_home = bc_after_big_dt.home_pos;
    world.set_water_surfaces(water);
    CHECK(world.registry().get<slw::sim::BuoyancyComponent>(h_live).home_pos == orig_home);
}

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

    // Enable head tracking cursor stimulus and tick 10 steps cleanly without crashing
    slw::sim::CursorLookInput cursor{};
    cursor.active = true;
    cursor.norm_pos = glm::vec2(0.6f, 0.4f);
    cursor.viewport_aspect = 16.0f / 9.0f;
    world.set_cursor_look(cursor);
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
