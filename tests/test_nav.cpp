#include "slw/formats/ain.hpp"
#include "slw/scene/scene_builder.hpp"
#include "slw/scene/scene_cache.hpp"
#include "slw/sim/nav_collision.hpp"
#include "slw/sim/nav_graph.hpp"
#include "slw/sim/sim_world.hpp"
#include "slw/sim/sim_components.hpp"
#include <entt/entity/registry.hpp>
#include "slw/vfs/steam.hpp"
#include "slw/vfs/vfs.hpp"

#include <doctest/doctest.h>

#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <limits>
#include <vector>

namespace {

template <typename T>
void append_le(std::vector<std::byte>& buf, const T& v) {
    const size_t off = buf.size();
    buf.resize(off + sizeof(T));
    std::memcpy(buf.data() + off, &v, sizeof(T));
}

std::vector<std::byte> build_synthetic_ain(int32_t version, int32_t map_version,
                                           const std::vector<slw::formats::AinNode>& nodes,
                                           const std::vector<slw::formats::AinLink>& links,
                                           bool include_wc_table = true) {
    std::vector<std::byte> out;
    append_le(out, version);
    append_le(out, map_version);
    append_le(out, static_cast<int32_t>(nodes.size()));
    for (const auto& n : nodes) {
        append_le(out, n.origin.x);
        append_le(out, n.origin.y);
        append_le(out, n.origin.z);
        append_le(out, n.yaw);
        for (float f : n.offsets)
            append_le(out, f);
        append_le(out, static_cast<uint8_t>(n.type));
        append_le(out, n.info);
        append_le(out, n.zone);
    }
    append_le(out, static_cast<int32_t>(links.size()));
    for (const auto& l : links) {
        append_le(out, l.src_id);
        append_le(out, l.dest_id);
        for (uint8_t m : l.moves)
            append_le(out, m);
    }
    if (include_wc_table) {
        for (const auto& n : nodes) {
            append_le(out, n.wc_id);
        }
    }
    return out;
}

slw::formats::Entity make_entity(std::string class_name, std::string target_name, glm::vec3 origin,
                                 std::vector<std::pair<std::string, std::string>> props = {},
                                 std::vector<slw::formats::EntityOutput> outputs = {}) {
    slw::formats::Entity e{};
    e.properties.push_back({ "classname", std::move(class_name) });
    if (!target_name.empty()) {
        e.properties.push_back({ "targetname", std::move(target_name) });
    }
    e.properties.push_back(
        { "origin", std::to_string(origin.x) + " " + std::to_string(origin.y) + " " + std::to_string(origin.z) });
    for (auto& [k, v] : props) {
        e.properties.push_back({ std::move(k), std::move(v) });
    }
    e.outputs = std::move(outputs);
    return e;
}

slw::sim::NavCollisionBvh make_flat_floor_bvh(float z = 0.0f, float half_extent = 2000.0f) {
    std::vector<glm::vec3> verts = {
        { -half_extent, -half_extent, z },
        { half_extent, -half_extent, z },
        { half_extent, half_extent, z },
        { -half_extent, half_extent, z },
    };
    std::vector<uint32_t> idx = { 0, 1, 2, 0, 2, 3 };
    slw::sim::NavCollisionBvh bvh;
    bvh.build(verts, idx);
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
    nodes[0].wc_id = 101;

    nodes[1].origin = { 128.0f, 0.0f, 0.0f };
    nodes[1].yaw = 180.0f;
    nodes[1].offsets[0] = 4.0f;
    nodes[1].type = AinNodeType::Ground;
    nodes[1].zone = 4;
    nodes[1].wc_id = 102;

    nodes[2].origin = { 256.0f, 0.0f, 120.0f };
    nodes[2].type = AinNodeType::Air;
    nodes[2].zone = 4;
    nodes[2].wc_id = 103;

    std::vector<AinLink> links(1);
    links[0].src_id = 0;
    links[0].dest_id = 1;
    links[0].moves.fill(k_ain_move_ground);

    const auto bytes = build_synthetic_ain(k_ain_version, 4048, nodes, links, true);
    auto res = parse_ain(bytes);
    REQUIRE(res.has_value());
    CHECK(res->version == 37);
    CHECK(res->map_version == 4048);
    REQUIRE(res->nodes.size() == 3u);
    REQUIRE(res->links.size() == 1u);
    CHECK(res->nodes[0].wc_id == 101);
    CHECK(res->nodes[1].offsets[0] == doctest::Approx(4.0f));
    CHECK(res->nodes[2].type == AinNodeType::Air);
    CHECK(res->find_node_by_wc_id(102) == 1);
    CHECK(res->find_node_by_wc_id(999) == -1);

    // Reject wrong version
    const auto bad_ver = build_synthetic_ain(36, 1, nodes, links);
    CHECK_FALSE(parse_ain(bad_ver).has_value());

    // Reject truncated header / body
    CHECK_FALSE(parse_ain(std::span<const std::byte>(bytes.data(), 8)).has_value());
    CHECK_FALSE(parse_ain(std::span<const std::byte>(bytes.data(), 30)).has_value());

    // Reject non-finite (NaN) node origin
    auto nan_nodes = nodes;
    nan_nodes[0].origin.x = std::numeric_limits<float>::quiet_NaN();
    const auto nan_ain = build_synthetic_ain(k_ain_version, 4048, nan_nodes, links);
    CHECK_FALSE(parse_ain(nan_ain).has_value());
}

TEST_CASE("M10: NavCollisionBvh grounding raycast and 3D segment trace") {
    // Two stacked floors (z=0 and z=100) plus a vertical wall at x=50 and a sloped ramp
    std::vector<glm::vec3> verts = {
        // Ground floor z=0
        { -200, -200, 0 },
        { 200, -200, 0 },
        { 200, 200, 0 },
        { -200, 200, 0 },
        // Upper bridge z=100 (over x in [0, 100], y in [-50, 50])
        { 0, -50, 100 },
        { 100, -50, 100 },
        { 100, 50, 100 },
        { 0, 50, 100 },
        // Vertical wall at x=50 (normal along -X -> normal.z = 0, must be ignored by trace_ground)
        { 50, -50, 0 },
        { 50, 50, 0 },
        { 50, 50, 120 },
        { 50, -50, 120 },
        // Sloped ramp x in [-100, 0], z rises from 0 to 50
        { -100, -50, 0 },
        { 0, -50, 50 },
        { 0, 50, 50 },
        { -100, 50, 0 },
    };
    std::vector<uint32_t> indices = {
        0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7, 8, 9, 10, 8, 10, 11, 12, 13, 14, 12, 14, 15,
    };

    slw::sim::NavCollisionBvh bvh;
    bvh.build(verts, indices);
    REQUIRE_FALSE(bvh.empty());
    CHECK(bvh.triangle_count() == 8u);

    // Standing on upper bridge picks z=100 (not z=0 underneath)
    auto hit_bridge = bvh.trace_ground({ 25.0f, 0.0f, 105.0f }, 28.0f, 128.0f);
    REQUIRE(hit_bridge.has_value());
    CHECK(hit_bridge->z == doctest::Approx(100.0f));

    // Standing underneath bridge picks z=0 (z=100 is above pos.z + step_up)
    auto hit_under = bvh.trace_ground({ 25.0f, 0.0f, 10.0f }, 28.0f, 128.0f);
    REQUIRE(hit_under.has_value());
    CHECK(hit_under->z == doctest::Approx(0.0f));

    // Standing on sloped ramp at x=-50 picks z=25
    auto hit_ramp = bvh.trace_ground({ -50.0f, 0.0f, 30.0f }, 28.0f, 128.0f);
    REQUIRE(hit_ramp.has_value());
    CHECK(hit_ramp->z == doctest::Approx(25.0f).epsilon(0.1f));

    // Outside geometry returns nullopt
    CHECK_FALSE(bvh.trace_ground({ 500.0f, 500.0f, 10.0f }).has_value());

    // 3D segment trace hits vertical wall at x=50
    auto seg_hit = bvh.trace_segment({ 10.0f, 0.0f, 50.0f }, { 90.0f, 0.0f, 50.0f });
    REQUIRE(seg_hit.has_value());
    CHECK(seg_hit->point.x == doctest::Approx(50.0f).epsilon(0.1f));
}

TEST_CASE("Triangle BVH preserves shared edges, endpoint hits and surface IDs across rebuilds") {
    slw::geometry::TriangleBvh bvh;
    const glm::vec3 top{ 0, 0, 60 };
    const glm::vec3 bottom{ 0, 0, -10 };
    CHECK_FALSE(bvh.intersects_segment(top, bottom));
    std::vector<glm::vec3> vertices;
    std::vector<uint32_t> indices;
    std::vector<uint16_t> surfaces;
    for (int layer : { 3, 0, 5, 2, 4, 1 }) {
        const float z = static_cast<float>(layer * 10);
        const auto base = static_cast<uint32_t>(vertices.size());
        vertices.insert(vertices.end(), { { -8, -8, z }, { 8, -8, z }, { 8, 8, z }, { -8, 8, z } });
        for (uint32_t i : { 0u, 1u, 2u, 0u, 2u, 3u })
            indices.push_back(base + i);
        surfaces.insert(surfaces.end(), 2, static_cast<uint16_t>(100 + layer));
    }
    bvh.build(vertices, indices, surfaces);
    REQUIRE(bvh.node_count() > 1);
    auto check = [&](glm::vec3 start, glm::vec3 end, bool expected) {
        CHECK(bvh.intersects_segment(start, end) == expected);
        CHECK(bvh.trace_segment(start, end).has_value() == expected);
    };
    check(top, bottom, true);
    check(top, { 0, 0, 50 }, true);
    check({ 8, 8, 50 }, { 8, 8, 60 }, true);
    check({ 8.0001f, 8, 60 }, { 8.0001f, 8, 0 }, false);
    check({ -30, 0, 50 }, { 30, 0, 50 }, false);
    check(top, top, false);
    check({ std::numeric_limits<float>::quiet_NaN(), 0, 0 }, top, false);
    const auto first = bvh.trace_segment(top, bottom);
    const auto reverse = bvh.trace_segment(bottom, top);
    REQUIRE(first.has_value());
    REQUIRE(reverse.has_value());
    CHECK(first->point.z == doctest::Approx(50));
    CHECK(first->normal.z == 1.0f);
    CHECK(std::abs(reverse->point.z) < 1e-5f);
    CHECK(reverse->normal.z == -1.0f);
    for (int layer = 0; layer < 6; ++layer) {
        const auto ground = bvh.trace_ground({ 0, 0, static_cast<float>(layer * 10) }, 0, 0);
        REQUIRE(ground.has_value());
        CHECK(ground->surface_index == 100 + layer);
    }
    bvh.build(vertices, indices);
    const auto ground = bvh.trace_ground(top);
    REQUIRE(ground.has_value());
    CHECK(ground->surface_index == 0);
    bvh.clear();
    CHECK_FALSE(bvh.intersects_segment(top, bottom));
}

TEST_CASE("Triangle BVH visits equal-distance siblings at a shared ridge") {
    // The sloped left face and flat right face share an edge at x=z=0.
    // Both child boxes have the same entry distance. Segment ties visit
    // the right child first and retain the last hit, while grounding keeps
    // the first hit in descending height order.
    const std::vector<glm::vec3> vertices{ { 0, -1, 0 },  { 0, 1, 0 },  { -2, 0, -2 }, { 2, 0, 0 },
                                           { -8, -1, 0 }, { -8, 1, 0 }, { 8, -1, 0 },  { 8, 1, 0 } };
    const std::vector<uint32_t> indices{ 0, 1, 2, 0, 3, 1, 4, 2, 5, 3, 6, 7, 4, 2, 2, 1, 5, 2, 1, 3, 7 };
    // Include a degenerate triangle before the last two surface IDs.
    const std::vector<uint16_t> surfaces{ 11, 22, 33, 44, 55, 66, 77 };
    slw::geometry::TriangleBvh bvh;
    bvh.build(vertices, indices, surfaces);
    REQUIRE(bvh.triangle_count() == 6);
    REQUIRE(bvh.node_count() == 3);
    const glm::vec3 top{ 1, 0, 2 };
    const glm::vec3 bottom{ -1, 0, -2 };
    const auto hit = bvh.trace_segment(top, bottom);
    REQUIRE(hit.has_value());
    CHECK(hit->t == 0.5f);
    CHECK(hit->normal.x == doctest::Approx(-std::sqrt(0.5f)));
    CHECK(bvh.intersects_segment(top, bottom));
    // A vertical segment exactly on the split plane historically picks
    // the flat face. Grounding has a separate inclusive XY bounds test.
    const auto vertical = bvh.trace_segment({ 0, 0, 1 }, { 0, 0, -1 });
    REQUIRE(vertical.has_value());
    CHECK(vertical->normal.z == 1.0f);
    const auto ground = bvh.trace_ground({ 0, 0, 1 });
    REQUIRE(ground.has_value());
    CHECK(ground->surface_index == 11);
    const auto right = bvh.trace_ground({ 4, 0.75f, 1 });
    REQUIRE(right.has_value());
    CHECK(right->surface_index == 77);
}

TEST_CASE("Ordered BVH4 ground traversal preserves binary hits on overlapping tagged surfaces") {
    std::vector<glm::vec3> vertices;
    std::vector<uint32_t> indices;
    std::vector<uint16_t> surfaces;
    for (int i = 0; i < 256; ++i) {
        const float x = static_cast<float>((i * 13) % 32);
        const float z = static_cast<float>((i / 32) % 4);
        const auto base = static_cast<uint32_t>(vertices.size());
        vertices.insert(vertices.end(), { { x, -1, z }, { x + 2, -1, z }, { x, 1, z } });
        indices.insert(indices.end(), { base, base + 1, base + 2 });
        surfaces.push_back(static_cast<uint16_t>(i + 1));
    }
    slw::geometry::TriangleBvh reference;
    reference.build(vertices, indices, surfaces);
    REQUIRE(reference.node_count() > 32);
    auto wide = reference;
    wide.prepare_ground_queries();
    wide.prepare_ground_queries();
    for (int i = -2; i < 70; ++i) {
        for (float z : { 0.0f, 1.5f, 3.0f }) {
            for (float slope : { -1.0f, 0.55f, 1.0f }) {
                const glm::vec3 pos{ static_cast<float>(i) * 0.5f, 0, z };
                const auto expected = reference.trace_ground(pos, 0, 4, slope);
                const auto actual = wide.trace_ground(pos, 0, 4, slope);
                REQUIRE(actual.has_value() == expected.has_value());
                if (expected) {
                    CHECK(actual->z == expected->z);
                    CHECK(actual->normal == expected->normal);
                    CHECK(actual->surface_index == expected->surface_index);
                }
            }
        }
    }
    wide.build_from_triangles(std::span<const glm::vec3>(vertices).first(3));
    CHECK_FALSE(wide.trace_ground({ 20, 0, 3 }));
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
    AinLink l01{ 0, 1, {} };
    l01.moves.fill(k_ain_move_ground);
    AinLink l12{ 1, 2, {} };
    l12.moves.fill(k_ain_move_ground);
    AinLink l03{ 0, 3, {} };
    l03.moves.fill(k_ain_move_ground);
    AinLink l32{ 3, 2, {} };
    l32.moves.fill(k_ain_move_ground);
    ain.links = { l01, l12, l03, l32 };

    slw::sim::NavGraph nav;
    nav.load(ain);

    std::vector<glm::vec3> path;
    REQUIRE(nav.find_path_nodes(0, 2, AinHull::Human, k_ain_move_ground, path));
    REQUIRE(path.size() == 3u);
    CHECK(path[0].x == doctest::Approx(0.0f));
    CHECK(path[1].x == doctest::Approx(100.0f));
    CHECK(path[1].y == doctest::Approx(0.0f));
    CHECK(path[2].x == doctest::Approx(200.0f));

    // Flying move mask cannot traverse ground-only links
    CHECK_FALSE(nav.find_path_nodes(0, 2, AinHull::TinyCentered, k_ain_move_fly, path));
}

TEST_CASE("M10: npc_template_maker, info_npc_spawn_destination, ai_goal_actbusy, and local separation") {
    slw::formats::EntityList list{};

    // Template citizen
    list.entities.push_back(make_entity("npc_citizen", "cit_tpl", { -500, -500, 0 },
                                        {
                                            { "spawnflags", "2048" },
                                        }));

    // Spawn destination with ReuseDelay = 0.5s
    list.entities.push_back(make_entity("info_npc_spawn_destination", "spawn_pt", { 0, 0, 0 },
                                        {
                                            { "ReuseDelay", "0.5" },
                                        }));

    // ActBusy hint node (hinttype = 12) + Exit node (hinttype = 903)
    list.entities.push_back(make_entity("info_node_hint", "hint_bench", { 120, 0, 0 },
                                        {
                                            { "hinttype", "12" },
                                            { "hintactivity", "ACT_BUSY_SIT_GROUND" },
                                            { "angles", "0 180 0" },
                                        }));
    list.entities.push_back(make_entity("info_node_hint", "hint_exit", { -120, 0, 0 },
                                        {
                                            { "hinttype", "903" },
                                        }));

    // Counter to verify OnNPCFinishedBusy -> ForceThisNPCToLeave -> OnNPCLeft
    list.entities.push_back(make_entity("math_counter", "left_counter", { 0, 0, 0 },
                                        {
                                            { "startvalue", "0" },
                                        }));

    // ai_goal_actbusy
    list.entities.push_back(make_entity("ai_goal_actbusy", "goal_busy", { 0, 0, 0 },
                                        {
                                            { "actor", "cit_tpl" },
                                            { "busysearchrange", "2048" },
                                            { "StartActive", "0" },
                                        },
                                        {
                                            { "OnNPCFinishedBusy", "goal_busy", "ForceThisNPCToLeave", "", 0.0f, -1 },
                                            { "OnNPCLeft", "left_counter", "Add", "1", 0.0f, -1 },
                                        }));

    // npc_template_maker
    list.entities.push_back(make_entity("npc_template_maker", "maker_1", { 0, 0, 0 },
                                        {
                                            { "TemplateName", "cit_tpl" },
                                            { "DestinationGroup", "spawn_pt" },
                                            { "MaxNPCCount", "1" },
                                            { "MaxLiveChildren", "1" },
                                            { "SpawnFrequency", "0.2" },
                                            { "StartDisabled", "0" },
                                        },
                                        {
                                            { "OnSpawnNPC", "goal_busy", "ForceThisNPCToActBusy", "", 0.0f, -1 },
                                        }));

    slw::sim::SimWorld world;
    world.load(list);
    world.set_navigation_data(slw::formats::build_fallback_ain_from_entities(list), make_flat_floor_bvh(0.0f));

    // Step 25 seconds (500 ticks): citizen spawns, walks to bench, sits, finishes busy, walks to exit, despawns & increments counter
    bool saw_spawned_template_clone = false;
    for (int i = 0; i < 500; ++i) {
        world.step(slw::sim::k_sim_dt);
        if (world.active_npc_count() == 1u) {
            slw::sim::SimSnapshot snap;
            world.write_snapshot(snap);
            for (const auto& t : snap.transforms) {
                if (t.template_entity_id != UINT32_MAX && t.visible) {
                    saw_spawned_template_clone = true;
                }
            }
        }
    }

    CHECK(saw_spawned_template_clone);
    const entt::entity ctr_h = world.find_first_handle_by_target("left_counter");
    REQUIRE((ctr_h != entt::null));
    CHECK(world.registry().get<slw::sim::MathCounterComponent>(ctr_h).value == doctest::Approx(1.0f));
    CHECK(world.active_npc_count() == 0u); // Despawned cleanly upon reaching exit

    // Verify zero entity leak across repeated spawn/despawn cycles (24h soak safety)
    const size_t base_npc_pool_size = world.registry().storage<slw::sim::NpcComponent>().size();
    for (int cycle = 0; cycle < 15; ++cycle) {
        world.dispatch_input("maker_1", "ForceSpawn");
        world.step(slw::sim::k_sim_dt);
        REQUIRE(world.active_npc_count() == 1u);
        world.dispatch_input("cit_tpl", "Kill");
        world.step(slw::sim::k_sim_dt);
        REQUIRE(world.active_npc_count() == 0u);
    }
    CHECK(world.registry().storage<slw::sim::NpcComponent>().size() == base_npc_pool_size);
}

TEST_CASE("M10: Local separation prevents two head-on ground NPCs from overlapping") {
    slw::formats::EntityList list{};
    list.entities.push_back(make_entity("npc_citizen", "npc_a", { -120, 0, 0 }, { { "target", "goal_b" } }));
    list.entities.push_back(make_entity("npc_citizen", "npc_b", { 120, 2, 0 }, { { "target", "goal_a" } }));
    list.entities.push_back(make_entity("path_corner", "goal_a", { -120, 0, 0 }));
    list.entities.push_back(make_entity("path_corner", "goal_b", { 120, 0, 0 }));

    slw::sim::SimWorld world;
    world.load(list);
    world.set_navigation_data({}, make_flat_floor_bvh(0.0f));

    const entt::entity a_h = world.find_first_handle_by_target("npc_a");
    const entt::entity b_h = world.find_first_handle_by_target("npc_b");
    REQUIRE((a_h != entt::null));
    REQUIRE((b_h != entt::null));

    float max_lateral_offset = 0.0f;
    float min_xy_dist = 1e9f;
    for (int i = 0; i < 100; ++i) {
        world.step(slw::sim::k_sim_dt);
        const glm::vec3 pa = world.registry().get<slw::ecs::LocalTransform>(a_h).origin;
        const glm::vec3 pb = world.registry().get<slw::ecs::LocalTransform>(b_h).origin;
        max_lateral_offset = std::max(max_lateral_offset, std::abs(pa.y - pb.y));
        min_xy_dist = std::min(min_xy_dist, std::hypot(pa.x - pb.x, pa.y - pb.y));
    }
    // Local separation + hard collision depenetration keep passing NPCs from clipping
    CHECK(max_lateral_offset > 24.0f);
    CHECK(min_xy_dist >= 31.0f);
    CHECK(world.registry().get<slw::ecs::LocalTransform>(a_h).origin.x > 80.0f);
    CHECK(world.registry().get<slw::ecs::LocalTransform>(b_h).origin.x < -80.0f);
}

TEST_CASE("M10: Ground NPC hard collision prevents HECU shared-target and immovable clipping") {
    // 1. Two HECU marines walking to the exact same path_corner never clip inside each other
    {
        slw::formats::EntityList list{};
        list.entities.push_back(make_entity("npc_human_grunt", "hecu_1", { -80, 0, 0 }, { { "target", "rally_pt" } }));
        list.entities.push_back(make_entity("npc_human_medic", "hecu_2", { 80, 0, 0 }, { { "target", "rally_pt" } }));
        list.entities.push_back(make_entity("path_corner", "rally_pt", { 0, 0, 0 }));

        slw::sim::SimWorld world;
        world.load(list);
        world.set_navigation_data({}, make_flat_floor_bvh(0.0f));

        const entt::entity h1 = world.find_first_handle_by_target("hecu_1");
        const entt::entity h2 = world.find_first_handle_by_target("hecu_2");
        REQUIRE((h1 != entt::null));
        REQUIRE((h2 != entt::null));

        float min_dist = 1e9f;
        for (int i = 0; i < 80; ++i) {
            world.step(slw::sim::k_sim_dt);
            const glm::vec3 p1 = world.registry().get<slw::ecs::WorldTransform>(h1).pos;
            const glm::vec3 p2 = world.registry().get<slw::ecs::WorldTransform>(h2).pos;
            min_dist = std::min(min_dist, std::hypot(p1.x - p2.x, p1.y - p2.y));
        }
        CHECK(min_dist >= 31.0f);
    }

    // 2. Moving NPC avoids stationary/sleeping NPC without displacing it or clipping through it
    {
        slw::formats::EntityList list{};
        list.entities.push_back(make_entity("npc_human_grunt", "walker", { -100, 0, 0 }, { { "target", "dest" } }));
        list.entities.push_back(make_entity("npc_human_commander", "blocker", { 0, 0, 0 }, { { "sleepstate", "3" } }));
        list.entities.push_back(make_entity("path_corner", "dest", { 100, 0, 0 }));

        slw::sim::SimWorld world;
        world.load(list);
        world.set_navigation_data({}, make_flat_floor_bvh(0.0f));

        const entt::entity w_h = world.find_first_handle_by_target("walker");
        const entt::entity b_h = world.find_first_handle_by_target("blocker");
        REQUIRE((w_h != entt::null));
        REQUIRE((b_h != entt::null));

        float min_dist = 1e9f;
        for (int i = 0; i < 120; ++i) {
            world.step(slw::sim::k_sim_dt);
            const glm::vec3 pw = world.registry().get<slw::ecs::WorldTransform>(w_h).pos;
            const glm::vec3 pb = world.registry().get<slw::ecs::WorldTransform>(b_h).pos;
            min_dist = std::min(min_dist, std::hypot(pw.x - pb.x, pw.y - pb.y));
            // Blocker stays immovable at (0, 0)
            CHECK(pb.x == doctest::Approx(0.0f).epsilon(1e-3));
            CHECK(pb.y == doctest::Approx(0.0f).epsilon(1e-3));
        }
        CHECK(min_dist >= 31.0f);
        CHECK(world.registry().get<slw::ecs::WorldTransform>(w_h).pos.x > 60.0f);
    }

    // 3. Antlion worker is not steered off-path by non-blocking npc_antlion_grubs, and radial maker retries onto ground
    {
        slw::formats::EntityList list{};
        list.entities.push_back(make_entity("npc_antlion_grub", "grub_near", { 0, 12, 0 }));
        list.entities.push_back(make_entity("npc_antlion", "worker_walk", { -80, 0, 0 },
                                            { { "spawnflags", "262144" }, { "target", "worker_goal" } }));
        list.entities.push_back(make_entity("path_corner", "worker_goal", { 80, 0, 0 }));

        // Narrow floor strip only covering x in [-100, 100], y in [-20, 20] (chasm outside)
        slw::sim::NavCollisionBvh strip_bvh;
        const std::vector<glm::vec3> strip_verts = {
            { -100, -20, 0 }, { 100, -20, 0 }, { 100, 20, 0 },
            { -100, -20, 0 }, { 100, 20, 0 },  { -100, 20, 0 },
        };
        strip_bvh.build_from_triangles(strip_verts);

        list.entities.push_back(make_entity("npc_antlion", "ant_tpl", { 0, 0, 0 }, { { "spawnflags", "264192" } }));
        list.entities.push_back(make_entity("npc_template_maker", "ant_mk", { 0, 0, 80 },
                                            {
                                                { "TemplateName", "ant_tpl" },
                                                { "Radius", "128" },
                                                { "MaxNPCCount", "4" },
                                                { "MaxLiveChildren", "4" },
                                                { "StartDisabled", "1" },
                                            }));

        slw::sim::SimWorld world;
        world.load(list);
        world.set_navigation_data({}, std::move(strip_bvh));

        const entt::entity w_h = world.find_first_handle_by_target("worker_walk");
        REQUIRE((w_h != entt::null));
        for (int i = 0; i < 60; ++i)
            world.step(slw::sim::k_sim_dt);
        // Worker walked straight along y = 0 past grub_near without lateral deflection
        const glm::vec3 wp = world.registry().get<slw::ecs::WorldTransform>(w_h).pos;
        CHECK(wp.x > 55.0f);
        CHECK(std::abs(wp.y) < 4.0f);

        // Radial maker spawns must land grounded at z = 0 on the narrow strip (never floating at z = 80)
        for (int s = 0; s < 3; ++s) {
            world.dispatch_input("ant_mk", "Spawn");
            world.step(slw::sim::k_sim_dt);
        }
        int spawned_ant_count = 0;
        auto view = world.registry().view<const slw::ecs::WorldTransform, const slw::ecs::Visibility,
                                          const slw::sim::NpcComponent>();
        for (auto [h, wt, vis, npc] : view.each()) {
            if (!vis.alive || npc.is_template || h == w_h) continue;
            if (world.registry().any_of<slw::sim::AntlionGrubComponent>(h)) continue;
            ++spawned_ant_count;
            CHECK(wt.pos.z == doctest::Approx(0.0f).epsilon(1e-2));
        }
        CHECK(spawned_ant_count == 3);
    }
}

TEST_CASE("M10: scripted_sequence, aiscripted_schedule, and path_corner") {
    slw::formats::EntityList list{};

    list.entities.push_back(make_entity("npc_citizen", "bob", { 0, 0, 0 }));
    list.entities.push_back(make_entity("path_corner", "pc_1", { 80, 0, 0 },
                                        {
                                            { "target", "pc_2" },
                                            { "wait", "0.1" },
                                        },
                                        {
                                            { "OnPass", "pass_ctr", "Add", "1", 0.0f, -1 },
                                        }));
    list.entities.push_back(make_entity("path_corner", "pc_2", { 80, 80, 0 }));
    list.entities.push_back(make_entity("math_counter", "pass_ctr", { 0, 0, 0 }));
    list.entities.push_back(make_entity("math_counter", "seq_ctr", { 0, 0, 0 }));

    list.entities.push_back(make_entity("aiscripted_schedule", "sched_1", { 0, 0, 0 },
                                        {
                                            { "m_iszEntity", "bob" },
                                            { "goalent", "pc_1" },
                                            { "schedule", "2" },
                                        }));

    list.entities.push_back(make_entity("scripted_sequence", "ss_1", { 0, 80, 0 },
                                        {
                                            { "m_iszEntity", "bob" },
                                            { "m_fMoveTo", "2" }, // Run to sequence origin
                                            { "angles", "0 90 0" },
                                        },
                                        {
                                            { "OnBeginSequence", "seq_ctr", "Add", "1", 0.0f, -1 },
                                            { "OnEndSequence", "seq_ctr", "Add", "10", 0.0f, -1 },
                                        }));

    slw::sim::SimWorld world;
    world.load(list);
    world.set_navigation_data({}, make_flat_floor_bvh(0.0f));

    // Trigger aiscripted_schedule -> bob walks to pc_1 (fires OnPass) -> walks to pc_2
    world.dispatch_input("sched_1", "StartSchedule");
    for (int i = 0; i < 80; ++i)
        world.step(slw::sim::k_sim_dt); // 4 s

    const entt::entity pass_ctr = world.find_first_handle_by_target("pass_ctr");
    REQUIRE((pass_ctr != entt::null));
    CHECK(world.registry().get<slw::sim::MathCounterComponent>(pass_ctr).value >= 1.0f);

    // MoveToPosition should move bob without firing OnBeginSequence or blocking BeginSequence
    world.dispatch_input("ss_1", "MoveToPosition");
    for (int i = 0; i < 60; ++i)
        world.step(slw::sim::k_sim_dt);
    const entt::entity seq_ctr = world.find_first_handle_by_target("seq_ctr");
    REQUIRE((seq_ctr != entt::null));
    CHECK(world.registry().get<slw::sim::MathCounterComponent>(seq_ctr).value == doctest::Approx(0.0f));

    // Trigger scripted_sequence -> bob is already at (0,80,0) and fires OnBeginSequence + OnEndSequence
    world.dispatch_input("ss_1", "BeginSequence");
    for (int i = 0; i < 40; ++i)
        world.step(slw::sim::k_sim_dt); // 2 s

    CHECK(world.registry().get<slw::sim::MathCounterComponent>(seq_ctr).value == doctest::Approx(11.0f));
}

TEST_CASE(
    "M10: Review regressions - ForceThisNPCToActBusy hint param, maker cooldown deferral, looping scripted_sequence") {
    // 1. ForceThisNPCToActBusy with explicit hint name directs !activator to that exact hint
    {
        slw::formats::EntityList list{};
        list.entities.push_back(make_entity("npc_citizen", "cit_tpl", { -900, -900, 0 }, { { "spawnflags", "2048" } }));
        list.entities.push_back(
            make_entity("info_npc_spawn_destination", "dest_a", { 0, 0, 0 }, { { "ReuseDelay", "10.0" } }));
        list.entities.push_back(make_entity("info_node_hint", "hint_wrong", { 0, 200, 0 }, { { "hinttype", "12" } }));
        list.entities.push_back(make_entity("info_node_hint", "hint_exact", { 120, 0, 0 }, { { "hinttype", "12" } }));
        list.entities.push_back(make_entity("ai_goal_actbusy", "goal_b", { 0, 0, 0 },
                                            {
                                                { "actor", "cit_tpl" },
                                                { "busysearchrange", "2048" },
                                                { "StartActive", "0" },
                                            }));
        list.entities.push_back(
            make_entity("npc_template_maker", "mk_cd", { -800, -800, 0 },
                        {
                            { "TemplateName", "cit_tpl" },
                            { "DestinationGroup", "dest_a" },
                            { "MaxNPCCount", "2" },
                            { "MaxLiveChildren", "2" },
                            { "SpawnFrequency", "0.2" },
                            { "StartDisabled", "0" },
                        },
                        {
                            { "OnSpawnNPC", "goal_b", "ForceThisNPCToActBusy", "hint_exact", 0.0f, -1 },
                        }));

        slw::sim::SimWorld world;
        world.load(list);
        world.set_navigation_data({}, make_flat_floor_bvh(0.0f));

        // Step 1.0s: first NPC spawns at dest_a (0,0,0) and targets hint_exact (120,0,0);
        // second periodic spawn is deferred because dest_a ReuseDelay=10.0s (must NOT spawn at mk_cd (-800,-800,0)!)
        for (int i = 0; i < 20; ++i)
            world.step(slw::sim::k_sim_dt);
        CHECK(world.active_npc_count() == 1u);

        const entt::entity exact_hint = world.find_first_handle_by_target("hint_exact");
        REQUIRE((exact_hint != entt::null));
        CHECK((world.registry().get<slw::sim::HintNodeComponent>(exact_hint).reserved_by != entt::null));
    }

    // 2. Looping entry/play/post_idle scripted_sequence completes cleanly and resets hold_animation
    {
        slw::formats::EntityList list{};
        list.entities.push_back(make_entity("npc_citizen", "actor_loop", { 0, 0, 0 }));
        list.entities.push_back(make_entity("math_counter", "loop_ctr", { 0, 0, 0 }));
        list.entities.push_back(make_entity("scripted_sequence", "ss_loop", { 0, 0, 0 },
                                            {
                                                { "m_iszEntity", "actor_loop" },
                                                { "m_iszEntry", "loop_anim" },
                                                { "m_iszPlay", "loop_anim" },
                                                { "m_iszPostIdle", "loop_anim" },
                                                { "m_fMoveTo", "0" },
                                                { "spawnflags", "0" }, // loop_in_post_idle = false
                                            },
                                            {
                                                { "OnBeginSequence", "loop_ctr", "Add", "1", 0.0f, -1 },
                                                { "OnEndSequence", "loop_ctr", "Add", "10", 0.0f, -1 },
                                                { "OnPostIdleEndSequence", "loop_ctr", "Add", "100", 0.0f, -1 },
                                            }));

        slw::formats::ParsedSkeleton skel{};
        slw::formats::AnimClip clip{};
        clip.name = "loop_anim";
        clip.fps = 30.0f;
        clip.num_frames = 30;
        clip.flags = slw::formats::k_studio_looping;
        skel.anims.push_back(clip);
        slw::formats::SequenceDesc seq{};
        seq.name = "loop_anim";
        seq.flags = slw::formats::k_studio_looping;
        seq.anim_indices = { 0 };
        skel.sequences.push_back(seq);

        slw::sim::SimWorld world;
        world.load(list);
        std::vector<slw::formats::ParsedSkeleton> skels{ skel };
        std::vector<slw::sim::EntitySkeletonBinding> binds{ { 0u, 0u, 0, false, false, 1.0f } };
        world.set_skeleton_data(skels, binds);

        world.dispatch_input("ss_loop", "BeginSequence");
        // 3 looping phases * 2.0s each = 6.0s; step 8.0s (160 ticks) -> must finish all phases without hanging
        for (int i = 0; i < 160; ++i)
            world.step(slw::sim::k_sim_dt);

        const entt::entity ctr = world.find_first_handle_by_target("loop_ctr");
        REQUIRE((ctr != entt::null));
        CHECK(world.registry().get<slw::sim::MathCounterComponent>(ctr).value == doctest::Approx(111.0f));
        const entt::entity act_h = world.find_first_handle_by_target("actor_loop");
        REQUIRE((act_h != entt::null));
        CHECK_FALSE(world.registry().get<slw::sim::AnimComponent>(act_h).hold_animation);
    }

    // 3. generic_actor is classified as NPC, respects sleepstate=3 until Wake, and rides parented scripted_sequence
    {
        slw::formats::EntityList list{};
        // Moving parent platform (func_door moving +X by 200 units)
        list.entities.push_back(make_entity("func_door", "tram_body", { 0, 0, 0 },
                                            {
                                                { "movedir", "0 0 0" },
                                                { "speed", "200" },
                                                { "lip", "-200" },
                                                { "wait", "-1" },
                                            }));
        list.entities.push_back(make_entity("generic_actor", "sci_passenger", { 0, 0, 0 },
                                            {
                                                { "model", "models/humans/scientist.mdl" },
                                            }));
        list.entities.push_back(make_entity("scripted_sequence", "ss_ride", { 10, 0, 0 },
                                            {
                                                { "parentname", "tram_body" },
                                                { "m_iszEntity", "sci_passenger" },
                                                { "m_iszPlay", "silo_sit" },
                                                { "m_fMoveTo", "4" },
                                                { "m_bLoopActionSequence", "1" },
                                                { "m_bIgnoreGravity", "1" },
                                                { "spawnflags", "16" },
                                            }));
        list.entities.push_back(make_entity("generic_actor", "sci_sleeper", { 0, 100, 0 },
                                            {
                                                { "model", "models/humans/scientist.mdl" },
                                                { "sleepstate", "3" },
                                            }));

        slw::sim::SimWorld world;
        world.load(list);
        CHECK(world.active_npc_count() == 2u);

        const entt::entity pass_h = world.find_first_handle_by_target("sci_passenger");
        const entt::entity sleep_h = world.find_first_handle_by_target("sci_sleeper");
        REQUIRE((pass_h != entt::null));
        REQUIRE((sleep_h != entt::null));
        CHECK(world.registry().get<slw::sim::NpcComponent>(sleep_h).sleeping);

        world.dispatch_input("tram_body", "Open");
        for (int i = 0; i < 20; ++i)
            world.step(slw::sim::k_sim_dt);

        // Passenger followed parented scripted_sequence as tram_body moved in +X
        const auto& tram_wt =
            world.registry().get<slw::ecs::WorldTransform>(world.find_first_handle_by_target("tram_body"));
        const auto& pass_wt = world.registry().get<slw::ecs::WorldTransform>(pass_h);
        CHECK(tram_wt.pos.x > 50.0f);
        CHECK(pass_wt.pos.x == doctest::Approx(tram_wt.pos.x + 10.0f).epsilon(1e-2));
        CHECK(world.registry().any_of<slw::ecs::ParentLink>(pass_h));

        // Cancelling the scripted_sequence detaches the passenger cleanly at its current world position
        const float detached_x = pass_wt.pos.x;
        world.dispatch_input("ss_ride", "CancelSequence");
        world.step(slw::sim::k_sim_dt);
        CHECK_FALSE(world.registry().any_of<slw::ecs::ParentLink>(pass_h));
        CHECK(world.registry().get<slw::ecs::LocalTransform>(pass_h).origin.x ==
              doctest::Approx(detached_x).epsilon(1e-2));

        // Sleeper wakes on Wake input
        world.dispatch_input("sci_sleeper", "Wake");
        world.step(slw::sim::k_sim_dt);
        CHECK_FALSE(world.registry().get<slw::sim::NpcComponent>(sleep_h).sleeping);
    }
}

TEST_CASE("M10: Real HL2 background01.bsp AIN, grounding, 15-20 NPC soak, and < 1ms tick SLO" * doctest::test_suite("integration")) {
    auto hl2_dir = slw::vfs::find_hl2_game_dir();
    if (!hl2_dir) {
        MESSAGE("Skipping real HL2 M10 test (HL2 not installed)");
        return;
    }

    slw::vfs::FileSystem vfs;
    REQUIRE(vfs.mount_game_directory(*hl2_dir).has_value());

    // 1. Verify real background01.ain parsing directly from VFS
    auto ain_res = slw::formats::load_ain_from_vfs(vfs, "background01");
    REQUIRE(ain_res.has_value());
    CHECK(ain_res->version == 37);
    CHECK(ain_res->nodes.size() == 142u);
    CHECK(ain_res->links.size() == 420u);

    // 2. Load WorldScene (decode_textures=false for speed) and verify SceneCache v4 round-trip
    slw::scene::SceneBuildOptions opt{};
    opt.decode_textures = false;
    auto scene_res = slw::scene::load_world_scene_from_vfs(vfs, "background01", opt);
    REQUIRE(scene_res.has_value());
    CHECK(scene_res->npc_count >= 8u);
    CHECK(scene_res->nav_graph.nodes.size() == 142u);

    const std::filesystem::path tmp_cache = std::filesystem::temp_directory_path() / "slw_m10_bg01_test.slwcache";
    REQUIRE(slw::scene::save_scene_cache(tmp_cache, *scene_res, 0x12345678ull, opt).has_value());
    auto cached_res = slw::scene::load_scene_cache(tmp_cache, 0x12345678ull, opt);
    std::error_code ec;
    std::filesystem::remove(tmp_cache, ec);
    REQUIRE(cached_res.has_value());
    CHECK(cached_res->nav_graph.nodes.size() == 142u);
    CHECK(cached_res->nav_graph.links.size() == 420u);
    CHECK(cached_res->npc_count == scene_res->npc_count);

    // 3. Build NavCollisionBvh + SimWorld
    slw::sim::NavCollisionBvh nav_bvh;
    std::vector<glm::vec3> col_pos;
    std::vector<uint32_t> col_idx;
    slw::scene::extract_solid_world_triangles(*scene_res, col_pos, col_idx);
    nav_bvh.build(col_pos, col_idx);
    REQUIRE_FALSE(nav_bvh.empty());

    slw::sim::SimWorld sim;
    std::vector<slw::sim::EntityBounds> ent_bounds;
    std::vector<slw::sim::EntitySkeletonBinding> skel_bindings;
    for (const auto& de : scene_res->dynamic_entities) {
        ent_bounds.push_back({ de.entity_id, de.local_mins, de.local_maxs });
        if (de.skeleton_index != slw::scene::k_invalid_index) {
            skel_bindings.push_back({ de.entity_id, de.skeleton_index, de.initial_sequence, de.hold_animation,
                                      de.random_animation, de.playback_rate });
        }
    }
    sim.load(scene_res->entities, ent_bounds);
    sim.set_skeleton_data(scene_res->skeletons, skel_bindings);
    sim.set_navigation_data(scene_res->nav_graph, std::move(nav_bvh));

    // Spawn plaza_pigeon via its point_template plus 12 additional plaza citizens to reach 15-20 active NPCs
    sim.dispatch_input("plaza_pigeon_template", "ForceSpawn");
    for (int k = 0; k < 12; ++k) {
        sim.dispatch_input("maker_random_individuals_1", "ForceSpawn");
    }
    sim.step(slw::sim::k_sim_dt);
    const uint32_t active_count = sim.active_npc_count();
    MESSAGE("background01 active NPCs during M10 benchmark: " << active_count);
    CHECK(active_count >= 15u);

    // Step 400 ticks (20 simulated seconds) and measure tick time + grounding + stuck timer
    double total_ms = 0.0;
    float max_stuck = 0.0f;
    float max_floor_delta = 0.0f;
    const int k_ticks = 400;
    for (int t = 0; t < k_ticks; ++t) {
        const auto t0 = std::chrono::steady_clock::now();
        sim.step(slw::sim::k_sim_dt);
        const auto t1 = std::chrono::steady_clock::now();
        total_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();

        auto npc_view =
            sim.registry()
                .view<const slw::ecs::LocalTransform, const slw::ecs::Visibility, const slw::sim::NpcComponent>();
        for (auto [h, lt, vis, npc] : npc_view.each()) {
            if (!vis.alive || npc.is_template) continue;
            max_stuck = std::max(max_stuck, npc.stuck_timer);
            if (npc.hull == slw::sim::NpcHullKind::Ground) {
                if (auto hit = sim.collision_bvh().trace_ground(lt.origin, 28.0f, 128.0f)) {
                    max_floor_delta = std::max(max_floor_delta, std::abs(lt.origin.z - hit->z));
                }
            }
        }
    }

    const double avg_ms = total_ms / static_cast<double>(k_ticks);
    MESSAGE("background01 M10 SimWorld avg tick (" << active_count << " NPCs): " << avg_ms
                                                   << " ms | max_stuck=" << max_stuck
                                                   << "s | max_floor_delta=" << max_floor_delta << " units");

    CHECK(max_stuck < 10.0f);
    CHECK(max_floor_delta <= 2.0f);
#ifdef NDEBUG
    CHECK(avg_ms < 1.0);
#else
    CHECK(avg_ms < 5.0);
#endif
}

TEST_CASE("Antlion worker: point_template lifecycle, JumpAtTarget arc, schedule=4 run, and cliff guard") {
    // Build two platforms separated by a chasm: x in [-200..100] at z=0, x in [400..800] at z=0.
    std::vector<glm::vec3> verts;
    std::vector<uint32_t> idx;
    auto add_quad = [&](float x0, float x1, float y0, float y1, float z) {
        const uint32_t base = static_cast<uint32_t>(verts.size());
        verts.push_back({ x0, y0, z });
        verts.push_back({ x1, y0, z });
        verts.push_back({ x1, y1, z });
        verts.push_back({ x0, y1, z });
        idx.push_back(base + 0u);
        idx.push_back(base + 1u);
        idx.push_back(base + 2u);
        idx.push_back(base + 0u);
        idx.push_back(base + 2u);
        idx.push_back(base + 3u);
    };
    add_quad(-200.0f, 100.0f, -200.0f, 200.0f, 0.0f);
    add_quad(400.0f, 800.0f, -200.0f, 200.0f, 0.0f);
    slw::sim::NavCollisionBvh chasm_bvh;
    chasm_bvh.build(verts, idx);

    // 1. point_template hides NPC at load (spawnflags=2, no SF_TEMPLATE_DONTREMOVE=1), ForceSpawn revives,
    //    schedule=4 runs quickly, and JumpAtTarget launches along a parabolic arc and lands across the chasm.
    {
        slw::formats::EntityList list{};
        list.entities.push_back(
            make_entity("npc_antlion", "jumping_worker", { -150, 0, 0 }, { { "spawnflags", "262660" } }));
        list.entities.push_back(make_entity("point_template", "jw_tpl", { -150, 0, 0 },
                                            { { "Template01", "jumping_worker" }, { "spawnflags", "2" } },
                                            {
                                                { "OnEntitySpawned", "jw_aiss", "StartSchedule", "", 0.0f, -1 },
                                            }));
        list.entities.push_back(make_entity("path_corner", "jw_p1", { 50, 0, 0 }));
        list.entities.push_back(
            make_entity("aiscripted_schedule", "jw_aiss", { 0, 0, 0 },
                        { { "m_iszEntity", "jumping_worker" }, { "goalent", "jw_p1" }, { "schedule", "4" } }));
        list.entities.push_back(make_entity("info_target", "jump_dest", { 550, 0, 0 }));

        slw::sim::SimWorld world;
        world.load(list);
        world.set_navigation_data({}, chasm_bvh);

        const entt::entity jw = world.find_first_handle_by_target("jumping_worker");
        REQUIRE((jw != entt::null));
        CHECK(!world.registry().get<slw::ecs::Visibility>(jw).alive);
        CHECK(!world.registry().get<slw::ecs::Visibility>(jw).visible);

        // ForceSpawn activates it at spawn origin and starts schedule=4 (run speed ~260 u/s).
        world.dispatch_input("jw_tpl", "ForceSpawn");
        for (int i = 0; i < 20; ++i)
            world.step(slw::sim::k_sim_dt); // 1.0s
        REQUIRE(world.registry().get<slw::ecs::Visibility>(jw).alive);
        CHECK(world.registry().get<slw::ecs::Visibility>(jw).visible);
        CHECK(world.registry().get<slw::ecs::LocalTransform>(jw).origin.x > 0.0f);

        // JumpAtTarget leaps across the chasm and lands cleanly on the far platform.
        world.dispatch_input("jumping_worker", "jumpattarget", "jump_dest");
        float max_z = 0.0f;
        for (int i = 0; i < 60; ++i) {
            world.step(slw::sim::k_sim_dt);
            max_z = std::max(max_z, world.registry().get<slw::ecs::LocalTransform>(jw).origin.z);
        }
        CHECK(max_z > 50.0f);
        const glm::vec3 landed = world.registry().get<slw::ecs::LocalTransform>(jw).origin;
        CHECK(landed.x == doctest::Approx(550.0f).epsilon(0.0001f));
        CHECK(landed.z == doctest::Approx(0.0f).epsilon(2.0f));
    }

    // 2. JumpAtTarget over an open chasm continues falling under gravity and cleanly despawns.
    {
        slw::formats::EntityList list{};
        list.entities.push_back(make_entity("npc_antlion", "chasm_ant", { 50, 0, 0 }, { { "spawnflags", "262660" } }));
        list.entities.push_back(make_entity("info_target", "abyss_tgt", { 250, 0, -200 }));

        slw::sim::SimWorld world;
        world.load(list);
        world.set_navigation_data({}, chasm_bvh);

        const entt::entity ant = world.find_first_handle_by_target("chasm_ant");
        REQUIRE((ant != entt::null));
        world.dispatch_input("chasm_ant", "jumpattarget", "abyss_tgt");
        for (int i = 0; i < 120; ++i)
            world.step(slw::sim::k_sim_dt); // 6.0s
        CHECK(!world.registry().get<slw::ecs::Visibility>(ant).alive);
    }

    // 3. Ground NPC walking toward a goal off the cliff stops at the ledge instead of floating in midair.
    {
        slw::formats::EntityList list{};
        list.entities.push_back(make_entity("npc_antlion", "walker", { 50, 0, 0 },
                                            { { "spawnflags", "262660" }, { "target", "off_cliff_pc" } }));
        list.entities.push_back(make_entity("path_corner", "off_cliff_pc", { 300, 0, 0 }));

        slw::sim::SimWorld world;
        world.load(list);
        world.set_navigation_data({}, chasm_bvh);

        const entt::entity w = world.find_first_handle_by_target("walker");
        REQUIRE((w != entt::null));
        for (int i = 0; i < 60; ++i)
            world.step(slw::sim::k_sim_dt); // 3.0s
        const glm::vec3 pos = world.registry().get<slw::ecs::LocalTransform>(w).origin;
        CHECK(pos.x <= 102.0f);
    }
}

TEST_CASE("EP2 ep2_background02 antlion reactions and worker animation" * doctest::test_suite("integration")) {
    auto hl2 = slw::vfs::find_hl2_game_dir();
    if (!hl2) return;
    const auto ep2 = hl2->parent_path() / "ep2";
    if (!std::filesystem::exists(ep2 / "maps/ep2_background02.bsp")) return;
    slw::vfs::FileSystem vfs;
    REQUIRE(vfs.mount_game_directory(ep2).has_value());
    slw::scene::SceneBuildOptions opts{};
    opts.decode_textures = false;
    auto scene_res = slw::scene::load_world_scene_from_vfs(vfs, "ep2_background02", opts);
    REQUIRE(scene_res.has_value());
    slw::sim::NavCollisionBvh nav_bvh;
    std::vector<glm::vec3> col_pos;
    std::vector<uint32_t> col_idx;
    slw::scene::extract_solid_world_triangles(*scene_res, col_pos, col_idx);
    nav_bvh.build(col_pos, col_idx);
    REQUIRE_FALSE(nav_bvh.empty());

    slw::sim::SimWorld sim;
    std::vector<slw::sim::EntityBounds> ent_bounds;
    std::vector<slw::sim::EntitySkeletonBinding> skel_bindings;
    for (const auto& de : scene_res->dynamic_entities) {
        ent_bounds.push_back({ de.entity_id, de.local_mins, de.local_maxs });
        if (de.skeleton_index != slw::scene::k_invalid_index) {
            skel_bindings.push_back({ de.entity_id, de.skeleton_index, de.initial_sequence, de.hold_animation,
                                      de.random_animation, de.playback_rate });
        }
    }
    sim.load(scene_res->entities, ent_bounds);
    sim.set_skeleton_data(scene_res->skeletons, skel_bindings);
    sim.set_navigation_data(scene_res->nav_graph, std::move(nav_bvh));

    auto handle = [&](const char* name) {
        const auto h = sim.find_first_handle_by_target(name);
        REQUIRE((h != entt::null));
        return h;
    };
    const auto first = handle("bug_1");
    const auto second = handle("bug_2");
    const auto lower = handle("jumping_worker");
    const auto upper = handle("jumping_worker_2");
    const auto distant = handle("ant02");
    auto clip = [&](entt::entity h) -> std::string_view {
        const auto& a = sim.registry().get<slw::sim::AnimComponent>(h);
        return scene_res->skeletons.at(a.skeleton_index).sequences.at(static_cast<size_t>(a.seq)).name;
    };
    sim.step(slw::sim::k_sim_dt);
    CHECK(clip(first) == "awake");
    for (int i = 1; i < 70; ++i)
        sim.step(slw::sim::k_sim_dt);
    CHECK(clip(first).starts_with("idle"));
    CHECK(sim.registry().get<slw::sim::AnimComponent>(second).cycle < 1.0f);

    // Force the upper and distant templates before their random timers fire.
    sim.dispatch_input("jumping_worker_2_template", "ForceSpawn");
    sim.dispatch_input("template_ant02", "ForceSpawn");
    bool passed = false;
    bool glided = false;
    int landing_ticks = 0;
    for (int i = 70; i < 330; ++i) {
        sim.step(slw::sim::k_sim_dt);
        if (clip(second) == "awake") passed = true;
        if (clip(lower) == "jump_glide") glided = true;
        if (clip(distant) == "jump_stop") ++landing_ticks;
        // Check the last grounded frame before each scheduled jump.
        if (i == 87 || i == 267) {
            const auto worker = i == 87 ? upper : lower;
            const auto corner = handle(i == 87 ? "jumping_worker_2_path_1" : "jumping_worker_path_2");
            const auto delta = sim.registry().get<slw::ecs::LocalTransform>(worker).origin -
                               sim.registry().get<slw::ecs::LocalTransform>(corner).origin;
            CHECK(std::hypot(delta.x, delta.y) < 24.0f);
        }
    }
    CHECK(passed);
    CHECK(glided);
    CHECK(landing_ticks >= 12);
}
