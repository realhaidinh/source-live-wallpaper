#include "slw/formats/ain.hpp"
#include "slw/scene/scene_builder.hpp"
#include "slw/scene/scene_cache.hpp"
#include "slw/sim/nav_collision.hpp"
#include "slw/sim/nav_graph.hpp"
#include "slw/sim/sim_world.hpp"
#include "slw/vfs/steam.hpp"
#include "slw/vfs/vfs.hpp"

#include <doctest/doctest.h>

#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <vector>

namespace {

template <typename T>
void AppendLE(std::vector<std::byte>& buf, const T& v) {
    const size_t off = buf.size();
    buf.resize(off + sizeof(T));
    std::memcpy(buf.data() + off, &v, sizeof(T));
}

std::vector<std::byte> BuildSyntheticAin(
    int32_t version,
    int32_t mapVersion,
    const std::vector<slw::formats::AinNode>& nodes,
    const std::vector<slw::formats::AinLink>& links,
    bool includeWcTable = true) {
    std::vector<std::byte> out;
    AppendLE(out, version);
    AppendLE(out, mapVersion);
    AppendLE(out, static_cast<int32_t>(nodes.size()));
    for (const auto& n : nodes) {
        AppendLE(out, n.origin.x);
        AppendLE(out, n.origin.y);
        AppendLE(out, n.origin.z);
        AppendLE(out, n.yaw);
        for (float f : n.offsets) AppendLE(out, f);
        AppendLE(out, static_cast<uint8_t>(n.type));
        AppendLE(out, n.info);
        AppendLE(out, n.zone);
    }
    AppendLE(out, static_cast<int32_t>(links.size()));
    for (const auto& l : links) {
        AppendLE(out, l.srcId);
        AppendLE(out, l.destId);
        for (uint8_t m : l.moves) AppendLE(out, m);
    }
    if (includeWcTable) {
        for (const auto& n : nodes) {
            AppendLE(out, n.wcId);
        }
    }
    return out;
}

slw::formats::Entity MakeEntity(
    std::string className,
    std::string targetName,
    glm::vec3 origin,
    std::vector<std::pair<std::string, std::string>> props = {},
    std::vector<slw::formats::EntityOutput> outputs = {}) {
    slw::formats::Entity e{};
    e.properties.push_back({ "classname", std::move(className) });
    if (!targetName.empty()) {
        e.properties.push_back({ "targetname", std::move(targetName) });
    }
    e.properties.push_back({
        "origin",
        std::to_string(origin.x) + " " + std::to_string(origin.y) + " " + std::to_string(origin.z)
    });
    for (auto& [k, v] : props) {
        e.properties.push_back({ std::move(k), std::move(v) });
    }
    e.outputs = std::move(outputs);
    return e;
}

slw::sim::NavCollisionBvh MakeFlatFloorBvh(float z = 0.0f, float halfExtent = 2000.0f) {
    std::vector<glm::vec3> verts = {
        { -halfExtent, -halfExtent, z },
        {  halfExtent, -halfExtent, z },
        {  halfExtent,  halfExtent, z },
        { -halfExtent,  halfExtent, z },
    };
    std::vector<uint32_t> idx = { 0, 1, 2, 0, 2, 3 };
    slw::sim::NavCollisionBvh bvh;
    bvh.Build(verts, idx);
    return bvh;
}

} // namespace

TEST_CASE("M10: ParseAin synthetic v37 round-trip and malformed rejection") {
    using namespace slw::formats;

    std::vector<AinNode> nodes(3);
    nodes[0].origin = { 0.0f, 0.0f, 0.0f };
    nodes[0].yaw = 90.0f;
    nodes[0].type = AinNodeType::Ground;
    nodes[0].zone = 4;
    nodes[0].wcId = 101;

    nodes[1].origin = { 128.0f, 0.0f, 0.0f };
    nodes[1].yaw = 180.0f;
    nodes[1].offsets[0] = 4.0f;
    nodes[1].type = AinNodeType::Ground;
    nodes[1].zone = 4;
    nodes[1].wcId = 102;

    nodes[2].origin = { 256.0f, 0.0f, 120.0f };
    nodes[2].type = AinNodeType::Air;
    nodes[2].zone = 4;
    nodes[2].wcId = 103;

    std::vector<AinLink> links(1);
    links[0].srcId = 0;
    links[0].destId = 1;
    links[0].moves.fill(kAinMoveGround);

    const auto bytes = BuildSyntheticAin(kAinVersion, 4048, nodes, links, true);
    auto res = ParseAin(bytes);
    REQUIRE(res.has_value());
    CHECK(res->version == 37);
    CHECK(res->mapVersion == 4048);
    REQUIRE(res->nodes.size() == 3u);
    REQUIRE(res->links.size() == 1u);
    CHECK(res->nodes[0].wcId == 101);
    CHECK(res->nodes[1].offsets[0] == doctest::Approx(4.0f));
    CHECK(res->nodes[2].type == AinNodeType::Air);
    CHECK(res->FindNodeByWcId(102) == 1);
    CHECK(res->FindNodeByWcId(999) == -1);

    // Reject wrong version
    const auto badVer = BuildSyntheticAin(36, 1, nodes, links);
    CHECK_FALSE(ParseAin(badVer).has_value());

    // Reject truncated header / body
    CHECK_FALSE(ParseAin(std::span<const std::byte>(bytes.data(), 8)).has_value());
    CHECK_FALSE(ParseAin(std::span<const std::byte>(bytes.data(), 30)).has_value());

    // Reject non-finite (NaN) node origin
    auto nanNodes = nodes;
    nanNodes[0].origin.x = std::numeric_limits<float>::quiet_NaN();
    const auto nanAin = BuildSyntheticAin(kAinVersion, 4048, nanNodes, links);
    CHECK_FALSE(ParseAin(nanAin).has_value());
}

TEST_CASE("M10: NavCollisionBvh grounding raycast and 3D segment trace") {
    // Two stacked floors (z=0 and z=100) plus a vertical wall at x=50 and a sloped ramp
    std::vector<glm::vec3> verts = {
        // Ground floor z=0
        { -200, -200, 0 }, { 200, -200, 0 }, { 200, 200, 0 }, { -200, 200, 0 },
        // Upper bridge z=100 (over x in [0, 100], y in [-50, 50])
        { 0, -50, 100 }, { 100, -50, 100 }, { 100, 50, 100 }, { 0, 50, 100 },
        // Vertical wall at x=50 (normal along -X -> normal.z = 0, must be ignored by TraceGround)
        { 50, -50, 0 }, { 50, 50, 0 }, { 50, 50, 120 }, { 50, -50, 120 },
        // Sloped ramp x in [-100, 0], z rises from 0 to 50
        { -100, -50, 0 }, { 0, -50, 50 }, { 0, 50, 50 }, { -100, 50, 0 },
    };
    std::vector<uint32_t> indices = {
        0, 1, 2, 0, 2, 3,
        4, 5, 6, 4, 6, 7,
        8, 9, 10, 8, 10, 11,
        12, 13, 14, 12, 14, 15,
    };

    slw::sim::NavCollisionBvh bvh;
    bvh.Build(verts, indices);
    REQUIRE_FALSE(bvh.Empty());
    CHECK(bvh.TriangleCount() == 8u);

    // Standing on upper bridge picks z=100 (not z=0 underneath)
    auto hitBridge = bvh.TraceGround({ 25.0f, 0.0f, 105.0f }, 28.0f, 128.0f);
    REQUIRE(hitBridge.has_value());
    CHECK(hitBridge->z == doctest::Approx(100.0f));

    // Standing underneath bridge picks z=0 (z=100 is above pos.z + stepUp)
    auto hitUnder = bvh.TraceGround({ 25.0f, 0.0f, 10.0f }, 28.0f, 128.0f);
    REQUIRE(hitUnder.has_value());
    CHECK(hitUnder->z == doctest::Approx(0.0f));

    // Standing on sloped ramp at x=-50 picks z=25
    auto hitRamp = bvh.TraceGround({ -50.0f, 0.0f, 30.0f }, 28.0f, 128.0f);
    REQUIRE(hitRamp.has_value());
    CHECK(hitRamp->z == doctest::Approx(25.0f).epsilon(0.1f));

    // Outside geometry returns nullopt
    CHECK_FALSE(bvh.TraceGround({ 500.0f, 500.0f, 10.0f }).has_value());

    // 3D segment trace hits vertical wall at x=50
    auto segHit = bvh.TraceSegment({ 10.0f, 0.0f, 50.0f }, { 90.0f, 0.0f, 50.0f });
    REQUIRE(segHit.has_value());
    CHECK(segHit->point.x == doctest::Approx(50.0f).epsilon(0.1f));
}

TEST_CASE("M10: NavGraph A* shortest path and hull capability filtering") {
    using namespace slw::formats;

    AinGraph ain{};
    ain.nodes.resize(4);
    ain.nodes[0].origin = { 0.0f, 0.0f, 0.0f };
    ain.nodes[1].origin = { 100.0f, 0.0f, 0.0f };
    ain.nodes[2].origin = { 200.0f, 0.0f, 0.0f };
    ain.nodes[3].origin = { 100.0f, 500.0f, 0.0f };

    // 0->1->2 (total cost 200) vs 0->3->2 (total cost ~1020)
    AinLink l01{ 0, 1, {} }; l01.moves.fill(kAinMoveGround);
    AinLink l12{ 1, 2, {} }; l12.moves.fill(kAinMoveGround);
    AinLink l03{ 0, 3, {} }; l03.moves.fill(kAinMoveGround);
    AinLink l32{ 3, 2, {} }; l32.moves.fill(kAinMoveGround);
    ain.links = { l01, l12, l03, l32 };

    slw::sim::NavGraph nav;
    nav.Load(ain);

    std::vector<glm::vec3> path;
    REQUIRE(nav.FindPathNodes(0, 2, AinHull::Human, kAinMoveGround, path));
    REQUIRE(path.size() == 3u);
    CHECK(path[0].x == doctest::Approx(0.0f));
    CHECK(path[1].x == doctest::Approx(100.0f));
    CHECK(path[1].y == doctest::Approx(0.0f));
    CHECK(path[2].x == doctest::Approx(200.0f));

    // Flying move mask cannot traverse ground-only links
    CHECK_FALSE(nav.FindPathNodes(0, 2, AinHull::TinyCentered, kAinMoveFly, path));
}

TEST_CASE("M10: npc_template_maker, info_npc_spawn_destination, ai_goal_actbusy, and local separation") {
    slw::formats::EntityList list{};

    // Template citizen
    list.entities.push_back(MakeEntity("npc_citizen", "cit_tpl", { -500, -500, 0 }, {
        { "spawnflags", "2048" },
    }));

    // Spawn destination with ReuseDelay = 0.5s
    list.entities.push_back(MakeEntity("info_npc_spawn_destination", "spawn_pt", { 0, 0, 0 }, {
        { "ReuseDelay", "0.5" },
    }));

    // ActBusy hint node (hinttype = 12) + Exit node (hinttype = 903)
    list.entities.push_back(MakeEntity("info_node_hint", "hint_bench", { 120, 0, 0 }, {
        { "hinttype", "12" },
        { "hintactivity", "ACT_BUSY_SIT_GROUND" },
        { "angles", "0 180 0" },
    }));
    list.entities.push_back(MakeEntity("info_node_hint", "hint_exit", { -120, 0, 0 }, {
        { "hinttype", "903" },
    }));

    // Counter to verify OnNPCFinishedBusy -> ForceThisNPCToLeave -> OnNPCLeft
    list.entities.push_back(MakeEntity("math_counter", "left_counter", { 0, 0, 0 }, {
        { "startvalue", "0" },
    }));

    // ai_goal_actbusy
    list.entities.push_back(MakeEntity("ai_goal_actbusy", "goal_busy", { 0, 0, 0 }, {
        { "actor", "cit_tpl" },
        { "busysearchrange", "2048" },
        { "StartActive", "0" },
    }, {
        { "OnNPCFinishedBusy", "goal_busy", "ForceThisNPCToLeave", "", 0.0f, -1 },
        { "OnNPCLeft", "left_counter", "Add", "1", 0.0f, -1 },
    }));

    // npc_template_maker
    list.entities.push_back(MakeEntity("npc_template_maker", "maker_1", { 0, 0, 0 }, {
        { "TemplateName", "cit_tpl" },
        { "DestinationGroup", "spawn_pt" },
        { "MaxNPCCount", "1" },
        { "MaxLiveChildren", "1" },
        { "SpawnFrequency", "0.2" },
        { "StartDisabled", "0" },
    }, {
        { "OnSpawnNPC", "goal_busy", "ForceThisNPCToActBusy", "", 0.0f, -1 },
    }));

    slw::sim::SimWorld world;
    world.Load(list);
    world.SetNavigationData(slw::formats::BuildFallbackAinFromEntities(list), MakeFlatFloorBvh(0.0f));

    // Step 25 seconds (500 ticks): citizen spawns, walks to bench, sits, finishes busy, walks to exit, despawns & increments counter
    bool sawSpawnedTemplateClone = false;
    for (int i = 0; i < 500; ++i) {
        world.Step(slw::sim::kSimDt);
        if (world.ActiveNpcCount() == 1u) {
            slw::sim::SimSnapshot snap;
            world.WriteSnapshot(snap);
            for (const auto& t : snap.transforms) {
                if (t.templateEntityId != UINT32_MAX && t.visible) {
                    sawSpawnedTemplateClone = true;
                }
            }
        }
    }

    CHECK(sawSpawnedTemplateClone);
    const entt::entity ctrH = world.FindFirstHandleByTarget("left_counter");
    REQUIRE((ctrH != entt::null));
    CHECK(world.Registry().get<slw::sim::MathCounterComponent>(ctrH).value == doctest::Approx(1.0f));
    CHECK(world.ActiveNpcCount() == 0u); // Despawned cleanly upon reaching exit

    // Verify zero entity leak across repeated spawn/despawn cycles (24h soak safety)
    const size_t baseNpcPoolSize = world.Registry().storage<slw::sim::NpcComponent>().size();
    for (int cycle = 0; cycle < 15; ++cycle) {
        world.DispatchInput("maker_1", "ForceSpawn");
        world.Step(slw::sim::kSimDt);
        REQUIRE(world.ActiveNpcCount() == 1u);
        world.DispatchInput("cit_tpl", "Kill");
        world.Step(slw::sim::kSimDt);
        REQUIRE(world.ActiveNpcCount() == 0u);
    }
    CHECK(world.Registry().storage<slw::sim::NpcComponent>().size() == baseNpcPoolSize);
}

TEST_CASE("M10: Local separation prevents two head-on ground NPCs from overlapping") {
    slw::formats::EntityList list{};
    list.entities.push_back(MakeEntity("npc_citizen", "npc_a", { -120, 0, 0 }, { { "target", "goal_b" } }));
    list.entities.push_back(MakeEntity("npc_citizen", "npc_b", {  120, 2, 0 }, { { "target", "goal_a" } }));
    list.entities.push_back(MakeEntity("path_corner", "goal_a", { -120, 0, 0 }));
    list.entities.push_back(MakeEntity("path_corner", "goal_b", {  120, 0, 0 }));

    slw::sim::SimWorld world;
    world.Load(list);
    world.SetNavigationData({}, MakeFlatFloorBvh(0.0f));

    const entt::entity aH = world.FindFirstHandleByTarget("npc_a");
    const entt::entity bH = world.FindFirstHandleByTarget("npc_b");
    REQUIRE((aH != entt::null));
    REQUIRE((bH != entt::null));

    float maxLateralOffset = 0.0f;
    for (int i = 0; i < 100; ++i) {
        world.Step(slw::sim::kSimDt);
        const glm::vec3 pa = world.Registry().get<slw::ecs::LocalTransform>(aH).origin;
        const glm::vec3 pb = world.Registry().get<slw::ecs::LocalTransform>(bH).origin;
        maxLateralOffset = std::max(maxLateralOffset, std::abs(pa.y - pb.y));
    }
    // Local separation pushes the two NPCs laterally apart as they pass each other
    CHECK(maxLateralOffset > 8.0f);
    CHECK(world.Registry().get<slw::ecs::LocalTransform>(aH).origin.x > 80.0f);
    CHECK(world.Registry().get<slw::ecs::LocalTransform>(bH).origin.x < -80.0f);
}

TEST_CASE("M10: scripted_sequence, aiscripted_schedule, and path_corner") {
    slw::formats::EntityList list{};

    list.entities.push_back(MakeEntity("npc_citizen", "bob", { 0, 0, 0 }));
    list.entities.push_back(MakeEntity("path_corner", "pc_1", { 80, 0, 0 }, {
        { "target", "pc_2" },
        { "wait", "0.1" },
    }, {
        { "OnPass", "pass_ctr", "Add", "1", 0.0f, -1 },
    }));
    list.entities.push_back(MakeEntity("path_corner", "pc_2", { 80, 80, 0 }));
    list.entities.push_back(MakeEntity("math_counter", "pass_ctr", { 0, 0, 0 }));
    list.entities.push_back(MakeEntity("math_counter", "seq_ctr", { 0, 0, 0 }));

    list.entities.push_back(MakeEntity("aiscripted_schedule", "sched_1", { 0, 0, 0 }, {
        { "m_iszEntity", "bob" },
        { "goalent", "pc_1" },
        { "schedule", "2" },
    }));

    list.entities.push_back(MakeEntity("scripted_sequence", "ss_1", { 0, 80, 0 }, {
        { "m_iszEntity", "bob" },
        { "m_fMoveTo", "2" }, // Run to sequence origin
        { "angles", "0 90 0" },
    }, {
        { "OnBeginSequence", "seq_ctr", "Add", "1", 0.0f, -1 },
        { "OnEndSequence", "seq_ctr", "Add", "10", 0.0f, -1 },
    }));

    slw::sim::SimWorld world;
    world.Load(list);
    world.SetNavigationData({}, MakeFlatFloorBvh(0.0f));

    // Trigger aiscripted_schedule -> bob walks to pc_1 (fires OnPass) -> walks to pc_2
    world.DispatchInput("sched_1", "StartSchedule");
    for (int i = 0; i < 80; ++i) world.Step(slw::sim::kSimDt); // 4 s

    const entt::entity passCtr = world.FindFirstHandleByTarget("pass_ctr");
    REQUIRE((passCtr != entt::null));
    CHECK(world.Registry().get<slw::sim::MathCounterComponent>(passCtr).value >= 1.0f);

    // MoveToPosition should move bob without firing OnBeginSequence or blocking BeginSequence
    world.DispatchInput("ss_1", "MoveToPosition");
    for (int i = 0; i < 60; ++i) world.Step(slw::sim::kSimDt);
    const entt::entity seqCtr = world.FindFirstHandleByTarget("seq_ctr");
    REQUIRE((seqCtr != entt::null));
    CHECK(world.Registry().get<slw::sim::MathCounterComponent>(seqCtr).value == doctest::Approx(0.0f));

    // Trigger scripted_sequence -> bob is already at (0,80,0) and fires OnBeginSequence + OnEndSequence
    world.DispatchInput("ss_1", "BeginSequence");
    for (int i = 0; i < 40; ++i) world.Step(slw::sim::kSimDt); // 2 s

    CHECK(world.Registry().get<slw::sim::MathCounterComponent>(seqCtr).value == doctest::Approx(11.0f));
}

TEST_CASE("M10: Review regressions - ForceThisNPCToActBusy hint param, maker cooldown deferral, looping scripted_sequence") {
    // 1. ForceThisNPCToActBusy with explicit hint name directs !activator to that exact hint
    {
        slw::formats::EntityList list{};
        list.entities.push_back(MakeEntity("npc_citizen", "cit_tpl", { -900, -900, 0 }, { { "spawnflags", "2048" } }));
        list.entities.push_back(MakeEntity("info_npc_spawn_destination", "dest_a", { 0, 0, 0 }, { { "ReuseDelay", "10.0" } }));
        list.entities.push_back(MakeEntity("info_node_hint", "hint_wrong", { 0, 200, 0 }, { { "hinttype", "12" } }));
        list.entities.push_back(MakeEntity("info_node_hint", "hint_exact", { 120, 0, 0 }, { { "hinttype", "12" } }));
        list.entities.push_back(MakeEntity("ai_goal_actbusy", "goal_b", { 0, 0, 0 }, {
            { "actor", "cit_tpl" }, { "busysearchrange", "2048" }, { "StartActive", "0" },
        }));
        list.entities.push_back(MakeEntity("npc_template_maker", "mk_cd", { -800, -800, 0 }, {
            { "TemplateName", "cit_tpl" },
            { "DestinationGroup", "dest_a" },
            { "MaxNPCCount", "2" },
            { "MaxLiveChildren", "2" },
            { "SpawnFrequency", "0.2" },
            { "StartDisabled", "0" },
        }, {
            { "OnSpawnNPC", "goal_b", "ForceThisNPCToActBusy", "hint_exact", 0.0f, -1 },
        }));

        slw::sim::SimWorld world;
        world.Load(list);
        world.SetNavigationData({}, MakeFlatFloorBvh(0.0f));

        // Step 1.0s: first NPC spawns at dest_a (0,0,0) and targets hint_exact (120,0,0);
        // second periodic spawn is deferred because dest_a ReuseDelay=10.0s (must NOT spawn at mk_cd (-800,-800,0)!)
        for (int i = 0; i < 20; ++i) world.Step(slw::sim::kSimDt);
        CHECK(world.ActiveNpcCount() == 1u);

        const entt::entity exactHint = world.FindFirstHandleByTarget("hint_exact");
        REQUIRE((exactHint != entt::null));
        CHECK((world.Registry().get<slw::sim::HintNodeComponent>(exactHint).reservedBy != entt::null));
    }

    // 2. Looping entry/play/postIdle scripted_sequence completes cleanly and resets holdAnimation
    {
        slw::formats::EntityList list{};
        list.entities.push_back(MakeEntity("npc_citizen", "actor_loop", { 0, 0, 0 }));
        list.entities.push_back(MakeEntity("math_counter", "loop_ctr", { 0, 0, 0 }));
        list.entities.push_back(MakeEntity("scripted_sequence", "ss_loop", { 0, 0, 0 }, {
            { "m_iszEntity", "actor_loop" },
            { "m_iszEntry", "loop_anim" },
            { "m_iszPlay", "loop_anim" },
            { "m_iszPostIdle", "loop_anim" },
            { "m_fMoveTo", "0" },
            { "spawnflags", "0" }, // loopInPostIdle = false
        }, {
            { "OnBeginSequence", "loop_ctr", "Add", "1", 0.0f, -1 },
            { "OnEndSequence", "loop_ctr", "Add", "10", 0.0f, -1 },
            { "OnPostIdleEndSequence", "loop_ctr", "Add", "100", 0.0f, -1 },
        }));

        slw::formats::ParsedSkeleton skel{};
        slw::formats::AnimClip clip{};
        clip.name = "loop_anim";
        clip.fps = 30.0f;
        clip.numFrames = 30;
        clip.flags = slw::formats::kStudioLooping;
        skel.anims.push_back(clip);
        slw::formats::SequenceDesc seq{};
        seq.name = "loop_anim";
        seq.flags = slw::formats::kStudioLooping;
        seq.animIndices = { 0 };
        skel.sequences.push_back(seq);

        slw::sim::SimWorld world;
        world.Load(list);
        std::vector<slw::formats::ParsedSkeleton> skels{ skel };
        std::vector<slw::sim::EntitySkeletonBinding> binds{ { 0u, 0u, 0, false, false, 1.0f } };
        world.SetSkeletonData(skels, binds);

        world.DispatchInput("ss_loop", "BeginSequence");
        // 3 looping phases * 2.0s each = 6.0s; step 8.0s (160 ticks) -> must finish all phases without hanging
        for (int i = 0; i < 160; ++i) world.Step(slw::sim::kSimDt);

        const entt::entity ctr = world.FindFirstHandleByTarget("loop_ctr");
        REQUIRE((ctr != entt::null));
        CHECK(world.Registry().get<slw::sim::MathCounterComponent>(ctr).value == doctest::Approx(111.0f));
        const entt::entity actH = world.FindFirstHandleByTarget("actor_loop");
        REQUIRE((actH != entt::null));
        CHECK_FALSE(world.Registry().get<slw::sim::AnimComponent>(actH).holdAnimation);
    }
}

TEST_CASE("M10: Real HL2 background01.bsp AIN, grounding, 15-20 NPC soak, and < 1ms tick SLO") {
    auto hl2Dir = slw::vfs::FindHl2GameDir();
    if (!hl2Dir) {
        MESSAGE("Skipping real HL2 M10 test (HL2 not installed)");
        return;
    }

    slw::vfs::FileSystem vfs;
    REQUIRE(vfs.MountGameDirectory(*hl2Dir).has_value());

    // 1. Verify real background01.ain parsing directly from VFS
    auto ainRes = slw::formats::LoadAinFromVfs(vfs, "background01");
    REQUIRE(ainRes.has_value());
    CHECK(ainRes->version == 37);
    CHECK(ainRes->nodes.size() == 142u);
    CHECK(ainRes->links.size() == 420u);

    // 2. Load WorldScene (decodeTextures=false for speed) and verify SceneCache v4 round-trip
    slw::scene::SceneBuildOptions opt{};
    opt.decodeTextures = false;
    auto sceneRes = slw::scene::LoadWorldSceneFromVfs(vfs, "background01", opt);
    REQUIRE(sceneRes.has_value());
    CHECK(sceneRes->npcCount >= 8u);
    CHECK(sceneRes->navGraph.nodes.size() == 142u);

    const std::filesystem::path tmpCache = std::filesystem::temp_directory_path() / "slw_m10_bg01_test.slwcache";
    REQUIRE(slw::scene::SaveSceneCache(tmpCache, *sceneRes, 0x12345678ull, opt).has_value());
    auto cachedRes = slw::scene::LoadSceneCache(tmpCache, 0x12345678ull, opt);
    std::error_code ec;
    std::filesystem::remove(tmpCache, ec);
    REQUIRE(cachedRes.has_value());
    CHECK(cachedRes->navGraph.nodes.size() == 142u);
    CHECK(cachedRes->navGraph.links.size() == 420u);
    CHECK(cachedRes->npcCount == sceneRes->npcCount);

    // 3. Build NavCollisionBvh + SimWorld
    slw::sim::NavCollisionBvh navBvh;
    std::vector<glm::vec3> colPos;
    std::vector<uint32_t> colIdx;
    slw::scene::ExtractSolidWorldTriangles(*sceneRes, colPos, colIdx);
    navBvh.Build(colPos, colIdx);
    REQUIRE_FALSE(navBvh.Empty());

    slw::sim::SimWorld sim;
    std::vector<slw::sim::EntityBounds> entBounds;
    std::vector<slw::sim::EntitySkeletonBinding> skelBindings;
    for (const auto& de : sceneRes->dynamicEntities) {
        entBounds.push_back({ de.entityId, de.localMins, de.localMaxs });
        if (de.skeletonIndex != slw::scene::kInvalidIndex) {
            skelBindings.push_back({ de.entityId, de.skeletonIndex, de.initialSequence, de.holdAnimation, de.randomAnimation, de.playbackRate });
        }
    }
    sim.Load(sceneRes->entities, entBounds);
    sim.SetSkeletonData(sceneRes->skeletons, skelBindings);
    sim.SetNavigationData(sceneRes->navGraph, std::move(navBvh));

    // Spawn 12 additional plaza citizens via ForceSpawn to reach 15-20 active NPCs
    for (int k = 0; k < 12; ++k) {
        sim.DispatchInput("maker_random_individuals_1", "ForceSpawn");
    }
    sim.Step(slw::sim::kSimDt);
    const uint32_t activeCount = sim.ActiveNpcCount();
    MESSAGE("background01 active NPCs during M10 benchmark: " << activeCount);
    CHECK(activeCount >= 15u);

    // Step 400 ticks (20 simulated seconds) and measure tick time + grounding + stuck timer
    double totalMs = 0.0;
    float maxStuck = 0.0f;
    float maxFloorDelta = 0.0f;
    const int kTicks = 400;
    for (int t = 0; t < kTicks; ++t) {
        const auto t0 = std::chrono::steady_clock::now();
        sim.Step(slw::sim::kSimDt);
        const auto t1 = std::chrono::steady_clock::now();
        totalMs += std::chrono::duration<double, std::milli>(t1 - t0).count();

        auto npcView = sim.Registry().view<const slw::ecs::LocalTransform, const slw::ecs::Visibility, const slw::sim::NpcComponent>();
        for (auto [h, lt, vis, npc] : npcView.each()) {
            if (!vis.alive || npc.isTemplate) continue;
            maxStuck = std::max(maxStuck, npc.stuckTimer);
            if (npc.hull == slw::sim::NpcHullKind::Ground) {
                if (auto hit = sim.CollisionBvh().TraceGround(lt.origin, 28.0f, 128.0f)) {
                    maxFloorDelta = std::max(maxFloorDelta, std::abs(lt.origin.z - hit->z));
                }
            }
        }
    }

    const double avgMs = totalMs / static_cast<double>(kTicks);
    MESSAGE("background01 M10 SimWorld avg tick (" << activeCount << " NPCs): " << avgMs
            << " ms | maxStuck=" << maxStuck << "s | maxFloorDelta=" << maxFloorDelta << " units");

    CHECK(maxStuck < 10.0f);
    CHECK(maxFloorDelta <= 2.0f);
#ifdef NDEBUG
    CHECK(avgMs < 1.0);
#else
    CHECK(avgMs < 5.0);
#endif
}
