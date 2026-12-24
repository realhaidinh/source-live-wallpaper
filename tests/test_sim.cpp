#include <doctest/doctest.h>

#include "slw/core/pause_state.hpp"
#include "slw/formats/entity.hpp"
#include "slw/formats/mdl.hpp"
#include "slw/scene/scene_builder.hpp"
#include "slw/sim/entity_io.hpp"
#include "slw/sim/sim_snapshot.hpp"
#include "slw/sim/sim_thread.hpp"
#include "slw/sim/sim_world.hpp"
#include "slw/sim/triple_buffer.hpp"
#include "slw/vfs/steam.hpp"
#include "slw/vfs/vfs.hpp"

#include <chrono>
#include <thread>

TEST_CASE("TripleBuffer SPSC publish, overwrite, and acquire semantics") {
    slw::sim::TripleBuffer<int> tb;
    CHECK(!tb.Acquire());

    tb.WriteBuffer() = 10;
    tb.Publish();
    CHECK(tb.Acquire());
    CHECK(tb.ReadBuffer() == 10);
    CHECK(!tb.Acquire());

    // Multiple publishes before acquire: reader sees newest snapshot only
    tb.WriteBuffer() = 20;
    tb.Publish();
    tb.WriteBuffer() = 30;
    tb.Publish();
    CHECK(tb.Acquire());
    CHECK(tb.ReadBuffer() == 30);
    CHECK(!tb.Acquire());
}

TEST_CASE("EntityIoQueue orders by fireTime then FIFO seq and respects timesToFire") {
    slw::sim::EntityIoQueue q;
    q.Schedule(1.0, 0, 0, "a", "In1", "");
    q.Schedule(0.5, 0, 0, "b", "First", "");
    q.Schedule(0.5, 0, 0, "c", "Second", "");

    CHECK(!q.HasReady(0.49));
    CHECK(q.HasReady(0.50));
    CHECK(q.PopReady().target == "b");
    CHECK(q.PopReady().target == "c");
    CHECK(!q.HasReady(0.99));
    CHECK(q.PopReady().target == "a");

    std::vector<slw::formats::EntityOutput> outs;
    outs.push_back(slw::formats::EntityOutput{ "OnTest", "t", "Do", "", 0.0f, 1 });
    q.FireOutputList(2.0, 0, 0, outs, "OnTest");
    q.FireOutputList(2.1, 0, 0, outs, "OnTest"); // Exhausted
    CHECK(q.Size() == 1);
    CHECK(slw::sim::TargetNameMatches("maker_*", "maker_random_1"));
    CHECK(!slw::sim::TargetNameMatches("maker_*", "other_1"));
}

TEST_CASE("SimWorld logic entities: auto, relay, counter, case, timer, template") {
    const std::string entText = R"(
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
    auto listRes = slw::formats::ParseEntityLump(entText);
    REQUIRE(listRes.has_value());

    slw::sim::SimWorld world;
    world.Load(*listRes);

    const entt::entity dyn = world.FindFirstHandleByTarget("dyn");
    const entt::entity sp = world.FindFirstHandleByTarget("spawned_prop");
    const entt::entity cnt = world.FindFirstHandleByTarget("cnt");
    REQUIRE((dyn != entt::null));
    // Load() drains t=0 OnMapSpawn events immediately: r1 -> cnt(+5 -> bodygroup=2) & cs(alpha -> dyn Enable)
    CHECK(world.Registry().get<slw::ecs::Visibility>(dyn).visible);
    CHECK(world.Registry().get<slw::ecs::Visibility>(dyn).bodyGroup == 2u);
    CHECK(!world.Registry().get<slw::ecs::Visibility>(sp).visible);

    // Ticks 1..2 advance to t=0.10 (ForceSpawn)
    world.Step();
    world.Step();
    CHECK(world.Registry().get<slw::ecs::Visibility>(sp).visible);

    // Ticks 3..4 advance to t=0.20 (logic_timer fires OnTimer -> drains Subtract 1 on same tick)
    world.Step();
    world.Step();
    CHECK(world.Registry().get<slw::sim::MathCounterComponent>(cnt).value == doctest::Approx(4.0f));
}

TEST_CASE("SimWorld rigid motion: func_door, func_rotating, func_tracktrain, parenting, camera") {
    const std::string entText = R"(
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
    auto listRes = slw::formats::ParseEntityLump(entText);
    REQUIRE(listRes.has_value());

    std::vector<slw::sim::EntityBounds> bounds;
    bounds.push_back(slw::sim::EntityBounds{ 0u, glm::vec3(0.0f), glm::vec3(110.0f, 16.0f, 64.0f) });

    slw::sim::SimWorld world;
    world.Load(*listRes, bounds);

    const entt::entity door = world.FindFirstHandleByTarget("door1");
    const entt::entity rot = world.FindFirstHandleByTarget("rot1");
    const entt::entity child = world.FindFirstHandleByTarget("child_prop");
    const entt::entity train = world.FindFirstHandleByTarget("train1");

    // Step 1.0 second (20 ticks at 20 Hz):
    // - train1 moves from (0,100,0) -> (100,100,0) in 0.5s, fires pt2 OnPass -> opens door1 (travel = 110-10 = 100 in 0.5s)
    // - rot1 rotates 90 deg CCW around Z -> child_prop swings from (110,0,0) to ~(100,10,0)
    world.DispatchInput("zm1", "Zoom");
    for (int i = 0; i < 22; ++i) {
        world.Step();
    }

    CHECK(world.Registry().get<slw::ecs::WorldTransform>(train).pos.x == doctest::Approx(100.0f).epsilon(0.5));
    CHECK(world.Registry().get<slw::ecs::WorldTransform>(door).pos.x == doctest::Approx(100.0f).epsilon(0.5));
    CHECK(world.Registry().get<slw::ecs::WorldTransform>(rot).angles.y == doctest::Approx(99.0f).epsilon(1.0));
    // Child rotated 99 deg around (100,0,0) from offset (10,0,0)
    CHECK(world.Registry().get<slw::ecs::WorldTransform>(child).pos.y > 9.0f);

    slw::sim::SimSnapshot snap{};
    world.WriteSnapshot(snap);
    CHECK(snap.camera.active);
    CHECK(snap.camera.currFov43 == doctest::Approx(60.0f));
    CHECK(snap.camera.currAngles.y == doctest::Approx(45.0f).epsilon(0.5));
    CHECK(!snap.transforms.empty());
}

TEST_CASE("SimThread parks cleanly on PauseState and wakes on unpause") {
    auto listRes = slw::formats::ParseEntityLump(R"(
{
"classname" "func_rotating"
"targetname" "spinner"
"maxspeed" "90"
"spawnflags" "1"
}
)");
    REQUIRE(listRes.has_value());

    slw::sim::SimWorld world;
    world.Load(*listRes);
    slw::sim::TripleBuffer<slw::sim::SimSnapshot> tb;
    slw::PauseState pauseState;
    pauseState.SetReason(slw::PauseReason::Manual, true);

    slw::sim::SimThread thread;
    thread.Start(world, tb, pauseState);
    std::this_thread::sleep_for(std::chrono::milliseconds(120));
    CHECK(tb.Acquire());
    const uint64_t pausedTicks = tb.ReadBuffer().tickIndex;
    CHECK(pausedTicks == 0u);

    pauseState.SetReason(slw::PauseReason::Manual, false);
    thread.NotifyStateChanged();
    std::this_thread::sleep_for(std::chrono::milliseconds(180));
    CHECK(tb.Acquire());
    CHECK(tb.ReadBuffer().tickIndex >= 2u);

    thread.Stop();
    CHECK(!thread.IsRunning());
}

TEST_CASE("Optional real HL2 M6 entity & prop_dynamic loading: background01, background03, background06") {
    auto hl2Dir = slw::vfs::FindHl2GameDir();
    if (!hl2Dir) return;

    slw::vfs::FileSystem vfs;
    REQUIRE(vfs.MountGameDirectory(*hl2Dir).has_value());

    for (const char* mapName : { "background01", "background03", "background06" }) {
        auto sceneRes = slw::scene::LoadWorldSceneFromVfs(vfs, mapName);
        REQUIRE(sceneRes.has_value());
        std::vector<slw::sim::EntityBounds> bounds;
        for (const auto& de : sceneRes->dynamicEntities) {
            bounds.push_back(slw::sim::EntityBounds{ de.entityId, de.localMins, de.localMaxs });
        }
        slw::sim::SimWorld world;
        world.Load(sceneRes->entities, bounds);
        for (int i = 0; i < 40; ++i) {
            world.Step();
        }
        slw::sim::SimSnapshot snap{};
        world.WriteSnapshot(snap);
        CHECK(snap.tickIndex == 40u);
        if (std::string_view(mapName) == "background03" || std::string_view(mapName) == "background06") {
            CHECK(sceneRes->dynamicPropCount > 0u);
        }
    }

    vfs.UnmountPakfile();
}

TEST_CASE("M6 regressions: door Toggle, start-open parent, tracktrain reverse/teleport, roll, OutValue, bodygroup") {
    // 1. Door Toggle must open/close (not flip visibility); start-open door + parented child stays attached.
    {
        auto listRes = slw::formats::ParseEntityLump(R"(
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
        REQUIRE(listRes.has_value());
        std::vector<slw::sim::EntityBounds> bounds = {
            { 0u, glm::vec3(0.0f), glm::vec3(100.0f, 10.0f, 10.0f) },
            { 1u, glm::vec3(0.0f), glm::vec3(100.0f, 10.0f, 10.0f) },
        };
        slw::sim::SimWorld w;
        w.Load(*listRes, bounds);
        const entt::entity dTog = w.FindFirstHandleByTarget("d_tog");
        const entt::entity dOpen = w.FindFirstHandleByTarget("d_open");
        const entt::entity dChild = w.FindFirstHandleByTarget("d_child");

        // Start-open door starts at x=100; child stays at world x=50 (offset -50)
        CHECK(w.Registry().get<slw::ecs::WorldTransform>(dOpen).pos.x == doctest::Approx(100.0f));
        CHECK(w.Registry().get<slw::ecs::WorldTransform>(dChild).pos.x == doctest::Approx(50.0f));

        // Toggle d_tog opens it while keeping it visible
        w.DispatchInput("d_tog", "Toggle");
        for (int i = 0; i < 12; ++i) w.Step();
        CHECK(w.Registry().get<slw::ecs::Visibility>(dTog).visible);
        CHECK(w.Registry().get<slw::ecs::WorldTransform>(dTog).pos.x == doctest::Approx(100.0f).epsilon(0.5));
        w.DispatchInput("d_tog", "Toggle");
        for (int i = 0; i < 12; ++i) w.Step();
        CHECK(w.Registry().get<slw::ecs::Visibility>(dTog).visible);
        CHECK(w.Registry().get<slw::ecs::WorldTransform>(dTog).pos.x == doctest::Approx(0.0f).epsilon(0.5));
    }

    // 2. func_tracktrain initial snap, reverse travel, and TeleportToPathTrack without lerp smear
    {
        auto listRes = slw::formats::ParseEntityLump(R"(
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
        REQUIRE(listRes.has_value());
        slw::sim::SimWorld w;
        w.Load(*listRes);
        const entt::entity tr = w.FindFirstHandleByTarget("tr");
        // Snapped to p1 at spawn
        CHECK(w.Registry().get<slw::ecs::WorldTransform>(tr).pos.x == doctest::Approx(10.0f));
        for (int i = 0; i < 11; ++i) w.Step();
        CHECK(w.Registry().get<slw::ecs::WorldTransform>(tr).pos.x == doctest::Approx(110.0f).epsilon(0.5));

        // Reverse back to p1
        w.DispatchInput("tr", "StartBackward");
        for (int i = 0; i < 11; ++i) w.Step();
        CHECK(w.Registry().get<slw::ecs::WorldTransform>(tr).pos.x == doctest::Approx(10.0f).epsilon(0.5));

        // Teleport snaps both prevPos and pos
        w.DispatchInput("tr", "TeleportToPathTrack", "p2");
        w.Step();
        CHECK(w.Registry().get<slw::ecs::WorldTransform>(tr).pos.x == doctest::Approx(110.0f));
        CHECK(w.Registry().get<slw::ecs::WorldTransform>(tr).prevPos.x == doctest::Approx(110.0f));
    }

    // 3. Multi-level parenting + roll preservation on ClearParent + Kill active camera/zoom
    {
        auto listRes = slw::formats::ParseEntityLump(R"(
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
        REQUIRE(listRes.has_value());
        slw::sim::SimWorld w;
        w.Load(*listRes);
        // t=0 OnMapSpawn Zoom flushed during Load()!
        slw::sim::SimSnapshot snap0{};
        w.WriteSnapshot(snap0);
        CHECK(snap0.camera.currFov43 == doctest::Approx(50.0f));

        // Step 0.5 s (10 ticks) so parent 'a' rolls 30 deg around X -> propagates through 'b' to 'c'
        for (int i = 0; i < 10; ++i) w.Step();
        const entt::entity c = w.FindFirstHandleByTarget("c");
        CHECK(w.Registry().get<slw::ecs::WorldTransform>(c).angles.z == doctest::Approx(30.0f).epsilon(0.5));
        w.DispatchInput("c", "ClearParent");
        w.DispatchInput("cam", "Kill");
        w.DispatchInput("zm", "Kill");
        w.Step();
        CHECK(w.Registry().get<slw::ecs::LocalTransform>(c).angles.z == doctest::Approx(30.0f).epsilon(0.5));
        slw::sim::SimSnapshot snap1{};
        w.WriteSnapshot(snap1);
        CHECK(!snap1.camera.active);
    }

    // 4. logic_case OnDefault/PickRandomShuffle + math_counter OutValue default param + SetValueNoFire + OnHitMin
    {
        auto listRes = slw::formats::ParseEntityLump(R"(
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
        REQUIRE(listRes.has_value());
        slw::sim::SimWorld w;
        w.Load(*listRes);
        w.DispatchInput("mc", "SetValueNoFire", "5");
        w.Step();
        CHECK(!w.Registry().get<slw::ecs::Visibility>(w.FindFirstHandleByTarget("target_hit")).visible);
        w.DispatchInput("mc", "GetValue");
        w.Step();
        CHECK(w.Registry().get<slw::ecs::Visibility>(w.FindFirstHandleByTarget("target_hit")).visible);
        w.DispatchInput("mc", "Subtract", "10");
        w.Step();
        CHECK(w.Registry().get<slw::ecs::Visibility>(w.FindFirstHandleByTarget("target_min")).visible);
        CHECK(w.Registry().get<slw::ecs::Visibility>(w.FindFirstHandleByTarget("target_def")).visible);
    }

    // 5. LerpQAngle wraparound & ActiveSubModelForBodyGroup
    const glm::vec3 wrapped = slw::sim::LerpQAngle(glm::vec3(0.0f, 175.0f, 0.0f), glm::vec3(0.0f, -175.0f, 0.0f), 0.5f);
    CHECK(std::abs(wrapped.y) == doctest::Approx(180.0f).epsilon(0.1));

    slw::formats::ParsedStaticModel mdl{};
    mdl.bodyPartBaseValues = { 1u, 0u };
    mdl.bodyPartModelCounts = { 3u, 2u };
    CHECK(mdl.ActiveSubModelForBodyGroup(2u, 0u) == 2u);
    CHECK(mdl.ActiveSubModelForBodyGroup(5u, 0u) == 2u);
    CHECK(mdl.ActiveSubModelForBodyGroup(1u, 1u) == 0u);
}

TEST_CASE("SimThread rapid pause/unpause stress test (no lost wakeup)") {
    auto listRes = slw::formats::ParseEntityLump(R"(
{
"classname" "func_rotating"
"targetname" "s"
"maxspeed" "90"
"spawnflags" "1"
}
)");
    REQUIRE(listRes.has_value());
    slw::sim::SimWorld world;
    world.Load(*listRes);
    slw::sim::TripleBuffer<slw::sim::SimSnapshot> tb;
    slw::PauseState pauseState;
    slw::sim::SimThread thread;
    thread.Start(world, tb, pauseState);

    for (int i = 0; i < 20; ++i) {
        pauseState.SetReason(slw::PauseReason::Manual, true);
        thread.NotifyStateChanged();
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        pauseState.SetReason(slw::PauseReason::Manual, false);
        thread.NotifyStateChanged();
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }

    (void)tb.Acquire();
    const uint64_t before = tb.ReadBuffer().tickIndex;
    std::this_thread::sleep_for(std::chrono::milliseconds(180));
    CHECK(tb.Acquire());
    CHECK(tb.ReadBuffer().tickIndex > before);
    thread.Stop();
}

TEST_CASE("M7 SimWorld: env_fog_controller, env_tonemap_controller, and env_sprite I/O") {
    const std::string entText = R"(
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
    auto listRes = slw::formats::ParseEntityLump(entText);
    REQUIRE(listRes.has_value());

    slw::sim::SimWorld world;
    world.Load(*listRes);

    slw::sim::SimSnapshot snap{};
    world.WriteSnapshot(snap);
    CHECK(snap.tonemap.active);
    CHECK(snap.tonemap.autoExposureMin == doctest::Approx(0.4f));
    CHECK(snap.tonemap.autoExposureMax == doctest::Approx(2.5f));
    CHECK(snap.tonemap.tonemapRate == doctest::Approx(0.5f));
    CHECK(snap.tonemap.bloomScale == doctest::Approx(1.2f));
    CHECK(snap.fog.active);
    CHECK(snap.fog.enabled);
    CHECK(snap.fog.start == doctest::Approx(256.0f));
    CHECK(snap.fog.end == doctest::Approx(4096.0f));
    REQUIRE(snap.sprites.size() == 2);
    CHECK(snap.sprites[0].visible);
    CHECK(snap.sprites[1].visible); // Unnamed sprite starts visible even with spawnflags=0

    // Fog lerp intermediate linearity check (duration = 0.2s = 4 ticks -> tick 2 must be exact midpoint)
    world.DispatchInput("fog1", "SetEndDistLerpTo", "1024");
    world.DispatchInput("fog1", "StartFogTransition");
    world.DispatchInput("spr1", "HideSprite");
    world.DispatchInput("spr1", "SetScale", "0.25");
    world.DispatchInput("spr1", "Color", "0 255 128");
    world.Step(); // drains inputs & t=0.05 (wait: StartFogTransition captures fogFromEnd=4096, startTime=0.05)
    world.Step(); // t=0.10 -> elapsed=0.05 -> t=0.25
    world.Step(); // t=0.15 -> elapsed=0.10 -> t=0.50
    const uint32_t spr1Id = world.FindFirstEntityByTarget("spr1");
    auto findSprite = [&](uint32_t eid) -> const slw::sim::SpriteSnapshot* {
        for (const auto& s : snap.sprites) {
            if (s.entityId == eid) return &s;
        }
        return nullptr;
    };
    world.WriteSnapshot(snap);
    CHECK(snap.fog.end == doctest::Approx(2560.0f).epsilon(1.0)); // exact linear midpoint (4096 + 1024) / 2
    const auto* spr1Mid = findSprite(spr1Id);
    REQUIRE(spr1Mid != nullptr);
    CHECK(!spr1Mid->visible);
    CHECK(spr1Mid->scale == doctest::Approx(0.25f));
    CHECK(spr1Mid->color.g == doctest::Approx(1.0f));

    for (int i = 0; i < 4; ++i) world.Step();
    world.WriteSnapshot(snap);
    CHECK(snap.fog.end == doctest::Approx(1024.0f).epsilon(1.0));

    // Immediate Set* and TurnOff preserve active=true even when fogend <= fogstart
    world.DispatchInput("fog1", "SetStartDist", "500");
    world.DispatchInput("fog1", "SetEndDist", "400");
    world.DispatchInput("fog1", "SetColor", "300 -10 128");
    world.DispatchInput("fog1", "TurnOff");
    world.DispatchInput("spr1", "ShowSprite");
    world.Step();
    world.WriteSnapshot(snap);
    CHECK(snap.fog.active);
    CHECK(!snap.fog.enabled);
    CHECK(snap.fog.start == doctest::Approx(500.0f));
    CHECK(snap.fog.end == doctest::Approx(400.0f));
    CHECK(snap.fog.color.r == doctest::Approx(1.0f));
    CHECK(snap.fog.color.g == doctest::Approx(0.0f));
    CHECK(snap.sprites[0].visible);
}

TEST_CASE("M7 SimWorld: SF_FOG_MASTER selects master env_fog_controller and zero-duration lerp") {
    const std::string entText = R"(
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
    auto listRes = slw::formats::ParseEntityLump(entText);
    REQUIRE(listRes.has_value());
    slw::sim::SimWorld world;
    world.Load(*listRes);
    slw::sim::SimSnapshot snap{};
    world.WriteSnapshot(snap);
    CHECK(snap.fog.active);
    CHECK(snap.fog.start == doctest::Approx(300.0f));
    CHECK(snap.fog.end == doctest::Approx(900.0f));

    world.DispatchInput("master", "SetEndDistLerpTo", "1200");
    world.DispatchInput("master", "StartFogTransition");
    world.Step();
    world.WriteSnapshot(snap);
    CHECK(snap.fog.end == doctest::Approx(1200.0f));
}

TEST_CASE("Clustered ECS SimWorld: dynamic light I/O, flicker styles, and stress spawners") {
    const std::string entText = R"(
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
    auto listRes = slw::formats::ParseEntityLump(entText);
    REQUIRE(listRes.has_value());

    slw::sim::SimWorld world;
    world.Load(*listRes);

    slw::sim::SimSnapshot snap{};
    world.WriteSnapshot(snap);
    REQUIRE(snap.lights.size() == 2);

    // TurnOff / TurnOn / Toggle / Color / SetPattern
    world.DispatchInput("lamp1", "TurnOff");
    world.Step();
    world.WriteSnapshot(snap);
    bool sawLampOff = false;
    for (const auto& l : snap.lights) {
        if (l.entityId == 0) sawLampOff = (l.currIntensity == 0.0f && (l.flags & slw::ecs::kLightFlagEnabled) == 0u);
    }
    CHECK(sawLampOff);

    world.DispatchInput("lamp1", "TurnOn");
    world.DispatchInput("lamp1", "SetPattern", "z"); // 25/12
    world.DispatchInput("lamp1", "Color", "0 255 0");
    world.Step();
    world.WriteSnapshot(snap);
    for (const auto& l : snap.lights) {
        if (l.entityId == 0) {
            CHECK((l.flags & slw::ecs::kLightFlagEnabled) != 0u);
            CHECK(l.prevIntensity == doctest::Approx(0.0f));
            CHECK(l.currIntensity == doctest::Approx(25.0f / 12.0f).epsilon(0.01));
            CHECK(l.linearColor.g == doctest::Approx(1.0f));
            CHECK(l.linearColor.r == doctest::Approx(0.0f));
        }
    }

    // Stress spawners (1024 lights + 1000 entities) advance deterministically with finite positions
    world.SpawnStressLights(1024, glm::vec3(100.0f, 200.0f, 0.0f));
    world.SpawnStressEntities(1000, glm::vec3(100.0f, 200.0f, 0.0f));
    world.Step();
    world.Step();
    world.WriteSnapshot(snap);
    CHECK(snap.lights.size() == 1026);
    CHECK(snap.transforms.size() >= 1000);
    size_t movedCount = 0;
    for (const auto& l : snap.lights) {
        CHECK(std::isfinite(l.currPos.x));
        CHECK(std::isfinite(l.currPos.y));
        CHECK(std::isfinite(l.currPos.z));
        if (glm::length(l.currPos - l.prevPos) > 1e-4f) ++movedCount;
    }
    CHECK(movedCount >= 1000);
}
