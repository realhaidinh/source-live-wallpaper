#include <doctest/doctest.h>

#include "slw/core/config.hpp"
#include "slw/core/math.hpp"
#include "slw/core/pause_state.hpp"
#include "slw/formats/ani.hpp"
#include "slw/ipc/protocol.hpp"
#include "slw/scene/scene_builder.hpp"
#include "slw/scene/skeleton_pose.hpp"
#include "slw/sim/sim_thread.hpp"
#include "slw/sim/sim_world.hpp"
#include "slw/sim/sim_components.hpp"
#include <entt/entity/registry.hpp>
#include "slw/sim/triple_buffer.hpp"
#include "slw/vfs/steam.hpp"
#include "slw/vfs/vfs.hpp"

#ifdef _WIN32
#include "slw/host/desktop_host.hpp"

#include <windows.h>

#include <objbase.h>
#include <uiautomation.h>
#endif

#include <chrono>
#include <cmath>
#include <thread>
#include <vector>

namespace {

slw::formats::Entity make_ent(std::string class_name, std::string target_name, glm::vec3 origin,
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

slw::sim::NavCollisionBvh make_floor_bvh(float z = 0.0f, float half_extent = 4000.0f) {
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

// Synthetic humanoid skeleton with STUDIO_AUTOPLAY head_rot_z (head_yaw) and head_rot_y (head_pitch).
slw::formats::ParsedSkeleton make_head_tracking_skeleton() {
    slw::formats::ParsedSkeleton skel{};
    skel.model_path = "models/test/head_track.mdl";
    skel.version = 48;

    slw::formats::BoneDesc root{};
    root.name = "pelvis";
    root.parent = -1;
    root.pos = glm::vec3(0.0f, 0.0f, 36.0f);
    root.quat = glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
    root.pose_to_bone = {
        glm::vec4(1.0f, 0.0f, 0.0f, 0.0f),
        glm::vec4(0.0f, 1.0f, 0.0f, 0.0f),
        glm::vec4(0.0f, 0.0f, 1.0f, -36.0f),
    };

    slw::formats::BoneDesc head{};
    head.name = "ValveBiped.Bip01_Head1";
    head.parent = 0;
    head.pos = glm::vec3(0.0f, 0.0f, 28.0f);
    head.quat = glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
    head.pose_to_bone = {
        glm::vec4(1.0f, 0.0f, 0.0f, 0.0f),
        glm::vec4(0.0f, 1.0f, 0.0f, 0.0f),
        glm::vec4(0.0f, 0.0f, 1.0f, -64.0f),
    };
    skel.bones = { root, head };

    slw::formats::PoseParamDesc pp_yaw{ "head_yaw", 0u, -65.0f, 65.0f, 0.0f };
    slw::formats::PoseParamDesc pp_pitch{ "head_pitch", 0u, -35.0f, 25.0f, 0.0f };
    skel.pose_params = { pp_yaw, pp_pitch };

    // Anim 0: idle
    skel.add_local_clip("idle_subtle", 30.0f, slw::formats::k_studio_looping, 31u, {});

    // Anims 1..6: head_yaw / head_pitch delta clips
    auto add_rot_delta = [&](const char* name, float deg, glm::vec3 axis) {
        slw::formats::BoneAnimTrack tr{};
        tr.bone_index = 1;
        tr.is_delta = true;
        tr.rotations.push_back(glm::angleAxis(glm::radians(deg), axis));
        skel.add_local_clip(name, 30.0f, slw::formats::k_studio_delta, 1u,
                            std::span<const slw::formats::BoneAnimTrack>(&tr, 1));
    };

    add_rot_delta("head_yaw_r", -65.0f, glm::vec3(0, 0, 1));
    add_rot_delta("head_yaw_c", 0.0f, glm::vec3(0, 0, 1));
    add_rot_delta("head_yaw_l", 65.0f, glm::vec3(0, 0, 1));
    add_rot_delta("head_pitch_u", -35.0f, glm::vec3(0, 1, 0));
    add_rot_delta("head_pitch_c", 0.0f, glm::vec3(0, 1, 0));
    add_rot_delta("head_pitch_d", 25.0f, glm::vec3(0, 1, 0));

    slw::formats::SequenceDesc seq_idle{};
    seq_idle.name = "idle_subtle";
    seq_idle.flags = slw::formats::k_studio_looping;
    seq_idle.anim_indices = { 0 };

    slw::formats::SequenceDesc seq_yaw{};
    seq_yaw.name = "head_rot_z";
    seq_yaw.flags = slw::formats::k_studio_delta | slw::formats::k_studio_autoplay;
    seq_yaw.group_size = { 3, 1 };
    seq_yaw.param_index = { 0, -1 };
    seq_yaw.param_start = { -65.0f, 0.0f };
    seq_yaw.param_end = { 65.0f, 0.0f };
    seq_yaw.pose_keys = { -65.0f, 0.0f, 65.0f, 0.0f };
    seq_yaw.anim_indices = { 1, 2, 3 };
    seq_yaw.bone_weights = { 0.0f, 1.0f };

    slw::formats::SequenceDesc seq_pitch{};
    seq_pitch.name = "head_rot_y";
    seq_pitch.flags = slw::formats::k_studio_delta | slw::formats::k_studio_autoplay;
    seq_pitch.group_size = { 3, 1 };
    seq_pitch.param_index = { 1, -1 };
    seq_pitch.param_start = { -35.0f, 0.0f };
    seq_pitch.param_end = { 25.0f, 0.0f };
    seq_pitch.pose_keys = { -35.0f, 0.0f, 25.0f, 0.0f };
    seq_pitch.anim_indices = { 4, 5, 6 };
    seq_pitch.bone_weights = { 0.0f, 1.0f };

    skel.sequences = { seq_idle, seq_yaw, seq_pitch };
    return skel;
}

} // namespace

TEST_CASE("M11: STUDIO_AUTOPLAY delta layer evaluation in skeleton_pose") {
    const auto skel = make_head_tracking_skeleton();
    std::vector<slw::scene::BonePose> pose;
    slw::scene::SkeletonPoseScratch scratch;

    // 1. Neutral (0, 0) keeps head identity
    slw::scene::AnimEvalParams neutral{};
    neutral.sequence = 0;
    neutral.pose_param_count = 2;
    neutral.pose_params[0] = 0.0f;
    neutral.pose_params[1] = 0.0f;
    slw::scene::evaluate_skeleton_pose(skel, neutral, pose, &scratch);
    REQUIRE(pose.size() == 2u);
    CHECK(std::abs(glm::dot(pose[1].rot, glm::quat(1.0f, 0.0f, 0.0f, 0.0f))) == doctest::Approx(1.0f).epsilon(1e-4f));

    // 2. head_yaw = +32.5 deg rotates head +32.5 deg CCW around +Z (left)
    slw::scene::AnimEvalParams turned = neutral;
    turned.pose_params[0] = 32.5f;
    slw::scene::evaluate_skeleton_pose(skel, turned, pose, &scratch);
    const glm::vec3 fwd_left = pose[1].rot * glm::vec3(1.0f, 0.0f, 0.0f);
    CHECK(fwd_left.y > 0.45f);
    CHECK(std::abs(fwd_left.z) < 1e-3f);

    // 3. head_pitch = +25 deg rotates head down (-Z)
    slw::scene::AnimEvalParams pitched = neutral;
    pitched.pose_params[1] = 25.0f;
    slw::scene::evaluate_skeleton_pose(skel, pitched, pose, &scratch);
    const glm::vec3 fwd_down = pose[1].rot * glm::vec3(1.0f, 0.0f, 0.0f);
    CHECK(fwd_down.z < -0.35f);
}

TEST_CASE("M11: Ambient FSM lifecycle, exclusive hint reservation, and scripted override preemption") {
    slw::formats::EntityList list{};
    list.entities.push_back(make_ent("npc_citizen", "cit_1", { 0, 0, 0 }));
    list.entities.push_back(make_ent("npc_citizen", "cit_2", { 0, 48, 0 }));
    list.entities.push_back(
        make_ent("info_node_hint", "hint_a", { 120, 0, 0 },
                 { { "hinttype", "12" }, { "hintactivity", "ACT_BUSY_STAND" }, { "angles", "0 90 0" } },
                 {
                     { "OnNPCStartedUsing", "used_ctr", "Add", "1", 0.0f, -1 },
                     { "OnNPCStoppedUsing", "done_ctr", "Add", "1", 0.0f, -1 },
                 }));
    list.entities.push_back(make_ent("info_node_hint", "hint_b", { 120, 80, 0 },
                                     { { "hinttype", "12" }, { "hintactivity", "ACT_BUSY_SIT_GROUND" } },
                                     {
                                         { "OnNPCStartedUsing", "used_ctr", "Add", "1", 0.0f, -1 },
                                         { "OnNPCStoppedUsing", "done_ctr", "Add", "1", 0.0f, -1 },
                                     }));
    list.entities.push_back(make_ent("math_counter", "used_ctr", { 0, 0, 0 }));
    list.entities.push_back(make_ent("math_counter", "done_ctr", { 0, 0, 0 }));
    list.entities.push_back(make_ent("scripted_sequence", "ss_preempt", { -80, 0, 0 },
                                     { { "m_iszEntity", "cit_1" }, { "m_fMoveTo", "2" } }));

    slw::sim::SimWorld world;
    world.load(list);
    world.set_navigation_data(slw::formats::build_fallback_ain_from_entities(list), make_floor_bvh(0.0f));

    const entt::entity c1 = world.find_first_handle_by_target("cit_1");
    const entt::entity c2 = world.find_first_handle_by_target("cit_2");
    const entt::entity used_ctr = world.find_first_handle_by_target("used_ctr");
    const entt::entity done_ctr = world.find_first_handle_by_target("done_ctr");
    REQUIRE((c1 != entt::null && c2 != entt::null));

    bool saw_both_distinct_hints = false;
    bool saw_perform_hint = false;
    for (int i = 0; i < 400; ++i) {
        world.step(slw::sim::k_sim_dt);
        const auto& n1 = world.registry().get<slw::sim::NpcComponent>(c1);
        const auto& n2 = world.registry().get<slw::sim::NpcComponent>(c2);
        if (n1.reserved_hint != entt::null && n2.reserved_hint != entt::null) {
            CHECK(n1.reserved_hint != n2.reserved_hint); // Exclusive hint reservation
            saw_both_distinct_hints = true;
        }
        if (n1.ambient_state == slw::sim::AmbientFsmState::PerformHint ||
            n2.ambient_state == slw::sim::AmbientFsmState::PerformHint) {
            saw_perform_hint = true;
        }
    }
    CHECK(saw_both_distinct_hints);
    CHECK(saw_perform_hint);
    CHECK(world.registry().get<slw::sim::MathCounterComponent>(used_ctr).value >= 2.0f);
    CHECK(world.registry().get<slw::sim::MathCounterComponent>(done_ctr).value >= 1.0f);

    // Scripted override must preempt cit_1 immediately and release any ambient hint & busy flag
    world.dispatch_input("ss_preempt", "BeginSequence");
    world.step(slw::sim::k_sim_dt);
    const auto& n1_after = world.registry().get<slw::sim::NpcComponent>(c1);
    CHECK(n1_after.goal_kind == slw::sim::NpcGoalKind::ScriptedSequence);
    CHECK((n1_after.reserved_hint == entt::null));
    CHECK_FALSE(n1_after.busy_active);
}

TEST_CASE("M11: FlyAway birds (path_corner chain and unscripted escape flight)") {
    slw::formats::EntityList list{};
    list.entities.push_back(make_ent("npc_crow", "crow_scripted", { 0, 0, 0 }));
    list.entities.push_back(make_ent("npc_seagull", "gull_free", { 200, 0, 0 }));
    list.entities.push_back(make_ent("path_corner", "fp_1", { 120, 0, 120 }, { { "target", "fp_2" } },
                                     { { "OnPass", "fp_ctr", "Add", "1", 0.0f, -1 } }));
    list.entities.push_back(
        make_ent("path_corner", "fp_2", { 240, 120, 180 }, {}, { { "OnPass", "fp_ctr", "Add", "1", 0.0f, -1 } }));
    list.entities.push_back(make_ent("math_counter", "fp_ctr", { 0, 0, 0 }));

    slw::sim::SimWorld world;
    world.load(list);
    world.set_navigation_data({}, make_floor_bvh(0.0f));

    const entt::entity crow_h = world.find_first_handle_by_target("crow_scripted");
    const entt::entity gull_h = world.find_first_handle_by_target("gull_free");
    const entt::entity ctr_h = world.find_first_handle_by_target("fp_ctr");
    REQUIRE((crow_h != entt::null && gull_h != entt::null));

    // Trigger scripted FlyAway onto path_corner chain + empty-param FlyAway on gull
    world.dispatch_input("crow_scripted", "FlyAway", "fp_1");
    world.dispatch_input("gull_free", "FlyAway", "");

    bool crow_flew = false;
    bool gull_climbed = false;
    bool gull_landed_back = false;
    for (int i = 0; i < 360; ++i) {
        world.step(slw::sim::k_sim_dt);
        const auto& cb = world.registry().get<slw::sim::BirdComponent>(crow_h);
        const auto& gb = world.registry().get<slw::sim::BirdComponent>(gull_h);
        const auto& gwt = world.registry().get<slw::ecs::WorldTransform>(gull_h);
        if (cb.state == slw::sim::BirdState::Flying) crow_flew = true;
        if (gb.state == slw::sim::BirdState::Flying && gwt.pos.z > 80.0f) gull_climbed = true;
        if (gull_climbed && gb.state == slw::sim::BirdState::IdleOnGround) gull_landed_back = true;
    }

    CHECK(crow_flew);
    CHECK(gull_climbed);
    CHECK(gull_landed_back);
    CHECK(world.registry().get<slw::sim::MathCounterComponent>(ctr_h).value >= 2.0f);

    // Cyclic path_corner loop must keep bird waypoints O(1) bounded (24h soak safety),
    // and aerial seabird with no floor below home_pos must keep soaring instead of hovering in place.
    {
        slw::formats::EntityList loop_list{};
        loop_list.entities.push_back(make_ent("npc_seagull", "gull_loop", { 0, 0, 500 }));
        loop_list.entities.push_back(make_ent("path_corner", "lp_1", { 80, 0, 500 }, { { "target", "lp_2" } }));
        loop_list.entities.push_back(make_ent("path_corner", "lp_2", { 0, 80, 500 }, { { "target", "lp_1" } }));
        loop_list.entities.push_back(make_ent("npc_seagull", "gull_aerial", { 0, 0, 1000 }));

        slw::sim::SimWorld loop_world;
        loop_world.load(loop_list);
        loop_world.set_navigation_data({}, make_floor_bvh(0.0f)); // Ground is 1000 units below gull_aerial
        loop_world.dispatch_input("gull_loop", "FlyAway", "lp_1");
        loop_world.dispatch_input("gull_aerial", "FlyAway", "");

        const entt::entity gl = loop_world.find_first_handle_by_target("gull_loop");
        const entt::entity ga = loop_world.find_first_handle_by_target("gull_aerial");
        glm::vec3 ga_min(1e9f), ga_max(-1e9f);
        for (int i = 0; i < 300; ++i) {
            loop_world.step(slw::sim::k_sim_dt);
            CHECK(loop_world.registry().get<slw::sim::NpcComponent>(gl).waypoints.size() <= 4u);
            if (i >= 180) {
                const glm::vec3 p = loop_world.registry().get<slw::ecs::WorldTransform>(ga).pos;
                ga_min = glm::min(ga_min, p);
                ga_max = glm::max(ga_max, p);
            }
        }
        // Aerial gull without ground continues soaring across a wide loop rather than hovering at one spot
        CHECK(glm::length(ga_max - ga_min) > 100.0f);
    }
}

TEST_CASE("M11: Mouse head tracking and empty-desktop click SoundStimulus") {
    slw::formats::EntityList list{};
    // Camera at (0, 0, 64) looking along +X (yaw=0)
    list.entities.push_back(make_ent("point_viewcontrol", "cam", { 0, 0, 64 }, { { "angles", "0 0 0" } }));
    // Citizen at (200, 0, 0) facing camera (yaw=180, so +X local points toward -X world, +Y local points toward -Y world)
    list.entities.push_back(make_ent("npc_citizen", "watcher", { 200, 0, 0 }, { { "angles", "0 180 0" } }));
    // Perched crow near click point
    list.entities.push_back(make_ent("npc_crow", "crow_near", { 240, 20, 0 }));
    // Distant citizen outside stimulus radius
    list.entities.push_back(make_ent("npc_citizen", "far_guy", { 2500, 0, 0 }, { { "angles", "0 180 0" } }));
    // Stationary security camera
    list.entities.push_back(make_ent("npc_combine_camera", "sec_cam", { 220, -40, 100 }));

    slw::sim::SimWorld world;
    world.load(list);
    std::vector<slw::formats::ParsedSkeleton> skels = { make_head_tracking_skeleton() };
    const entt::entity watcher_h = world.find_first_handle_by_target("watcher");
    const uint32_t watcher_id = world.registry().get<slw::ecs::EntityId>(watcher_h).value;
    std::vector<slw::sim::EntitySkeletonBinding> bindings = { { watcher_id, 0u, 0, false, false, 1.0f } };
    world.set_skeleton_data(skels, bindings);
    world.set_navigation_data({}, make_floor_bvh(0.0f));

    // 1. Move cursor to right side of screen (u=0.85, v=0.5) -> ray goes toward -Y world = NPC's +Y local (left -> +head_yaw)
    world.set_cursor_look(slw::sim::CursorLookInput{ true, { 0.85f, 0.5f }, 16.0f / 9.0f });
    for (int i = 0; i < 15; ++i) {
        world.step(slw::sim::k_sim_dt);
    }
    const auto& ac_right = world.registry().get<slw::sim::AnimComponent>(watcher_h);
    const float yaw_when_cursor_right = ac_right.pose_params[0];
    CHECK(yaw_when_cursor_right > 10.0f);

    // Move cursor to left side of screen (u=0.15, v=0.5) -> negative head_yaw
    world.set_cursor_look(slw::sim::CursorLookInput{ true, { 0.15f, 0.5f }, 16.0f / 9.0f });
    for (int i = 0; i < 20; ++i) {
        world.step(slw::sim::k_sim_dt);
    }
    const float yaw_when_cursor_left = world.registry().get<slw::sim::AnimComponent>(watcher_h).pose_params[0];
    CHECK(yaw_when_cursor_left < -10.0f);

    // 2. Click on floor in front of camera -> SoundStimulus startles crow & makes citizen investigate & camera look
    const entt::entity crow_h = world.find_first_handle_by_target("crow_near");
    const entt::entity far_h = world.find_first_handle_by_target("far_guy");
    const entt::entity sec_h = world.find_first_handle_by_target("sec_cam");
    const glm::vec3 sec_orig_pos = world.registry().get<slw::ecs::WorldTransform>(sec_h).pos;

    REQUIRE(world.handle_screen_click(0.5f, 0.65f, 16.0f / 9.0f));
    CHECK(world.sound_stimulus_count() == 1u);

    const auto& crow_bc = world.registry().get<slw::sim::BirdComponent>(crow_h);
    CHECK((crow_bc.state == slw::sim::BirdState::Takeoff || crow_bc.state == slw::sim::BirdState::Flying));

    // 2b. Direct ray-vs-bird hit testing: distant sky bird, occluded bird, and flying loop bird evade burst.
    {
        slw::formats::EntityList bird_list;
        bird_list.entities.push_back(make_ent("point_viewcontrol", "cam", { 0, 0, 0 }, { { "angles", "0 0 0" } }));
        bird_list.entities.push_back(make_ent("npc_crow", "far_sky_crow", { 2000, 0, 0 }));
        bird_list.entities.push_back(make_ent("npc_pigeon", "loop_pigeon", { 600, 0, 0 }));
        bird_list.entities.push_back(make_ent("path_corner", "pc_1", { 1200, 0, 0 }));
        bird_list.entities.push_back(make_ent("npc_seagull", "off_ray_gull", { 800, 500, 0 }));

        slw::sim::SimWorld far_world;
        far_world.load(bird_list);
        far_world.set_navigation_data({}, {}); // Empty BVH = open sky (640 u fallback is 1360 u short of far_sky_crow)

        const entt::entity sky_h = far_world.find_first_handle_by_target("far_sky_crow");
        const entt::entity pig_h = far_world.find_first_handle_by_target("loop_pigeon");
        const entt::entity gull_h = far_world.find_first_handle_by_target("off_ray_gull");
        REQUIRE((sky_h != entt::null && pig_h != entt::null && gull_h != entt::null));

        // Put loop_pigeon into scripted Flying state on the ray along pc_1, and off_ray_gull into Flying off-center.
        far_world.dispatch_input("loop_pigeon", "FlyAway", "pc_1");
        far_world.dispatch_input("off_ray_gull", "FlyAway", "");
        for (int i = 0; i < 20; ++i) {
            far_world.step(slw::sim::k_sim_dt);
        }
        auto& pig_wt = far_world.registry().get<slw::ecs::WorldTransform>(pig_h);
        pig_wt.pos = glm::vec3(600.0f, 0.0f, 0.0f);
        auto& pig_bc_before = far_world.registry().get<slw::sim::BirdComponent>(pig_h);
        pig_bc_before.state = slw::sim::BirdState::Flying;
        pig_bc_before.fly_velocity = glm::vec3(0.0f, 100.0f, 0.0f);
        const glm::vec3 pig_vel_before = pig_bc_before.fly_velocity;
        const entt::entity pig_pc_before = pig_bc_before.flight_path_corner;

        auto& gull_bc_before = far_world.registry().get<slw::sim::BirdComponent>(gull_h);
        gull_bc_before.state = slw::sim::BirdState::Flying;
        const glm::vec3 gull_vel_before = gull_bc_before.fly_velocity;

        // Click dead center (0.5, 0.5): hits far_sky_crow (2000 u) and loop_pigeon (flying on ray),
        // but misses off_ray_gull.
        REQUIRE(far_world.handle_screen_click(0.5f, 0.5f, 16.0f / 9.0f));
        CHECK(far_world.registry().get<slw::sim::BirdComponent>(sky_h).state == slw::sim::BirdState::Takeoff);
        const auto& pig_bc_after = far_world.registry().get<slw::sim::BirdComponent>(pig_h);
        CHECK(pig_bc_after.state == slw::sim::BirdState::Flying);
        CHECK(pig_bc_after.flight_path_corner == pig_pc_before);
        CHECK(glm::length(pig_bc_after.fly_velocity - pig_vel_before) > 50.0f);
        CHECK(glm::length(far_world.registry().get<slw::sim::BirdComponent>(gull_h).fly_velocity - gull_vel_before) <
              1e-3f);

        // Occluded bird behind a solid wall at x = 600 must NOT startle when clicking the wall.
        slw::formats::EntityList wall_list;
        wall_list.entities.push_back(make_ent("point_viewcontrol", "cam", { 0, 0, 0 }, { { "angles", "0 0 0" } }));
        wall_list.entities.push_back(make_ent("npc_crow", "behind_wall", { 1600, 0, 0 }));
        const std::vector<glm::vec3> wall_tris = {
            { 600, -500, -500 }, { 600, 500, -500 }, { 600, 500, 500 },
            { 600, -500, -500 }, { 600, 500, 500 },  { 600, -500, 500 },
        };
        slw::sim::NavCollisionBvh wall_bvh;
        wall_bvh.build_from_triangles(wall_tris);
        slw::sim::SimWorld wall_world;
        wall_world.load(wall_list);
        wall_world.set_navigation_data({}, std::move(wall_bvh));
        const entt::entity bw_h = wall_world.find_first_handle_by_target("behind_wall");
        REQUIRE((bw_h != entt::null));
        REQUIRE(wall_world.handle_screen_click(0.5f, 0.5f, 16.0f / 9.0f));
        CHECK(wall_world.registry().get<slw::sim::BirdComponent>(bw_h).state == slw::sim::BirdState::IdleOnGround);
    }

    const auto& watcher_npc = world.registry().get<slw::sim::NpcComponent>(watcher_h);
    CHECK(watcher_npc.has_look_override);
    CHECK(watcher_npc.ambient_state == slw::sim::AmbientFsmState::InvestigateSound);

    const auto& far_npc = world.registry().get<slw::sim::NpcComponent>(far_h);
    CHECK_FALSE(far_npc.has_look_override);

    const auto& sec_npc = world.registry().get<slw::sim::NpcComponent>(sec_h);
    CHECK(sec_npc.has_look_override);
    world.step(slw::sim::k_sim_dt);
    CHECK(glm::distance(world.registry().get<slw::ecs::WorldTransform>(sec_h).pos, sec_orig_pos) < 1e-3f);

    // 3. Disabling interaction stops click stimulus, relaxes head tracking back to neutral,
    //    and preserves subsequent manual SetPoseParameter I/O without clobbering.
    world.set_interaction_options(false, false);
    CHECK_FALSE(world.handle_screen_click(0.5f, 0.5f, 16.0f / 9.0f));
    for (int i = 0; i < 120; ++i) {
        world.step(slw::sim::k_sim_dt);
    }
    CHECK(std::abs(world.registry().get<slw::sim::AnimComponent>(watcher_h).pose_params[0]) < 0.05f);
    world.dispatch_input("watcher", "SetPoseParameter", "head_yaw 25");
    world.step(slw::sim::k_sim_dt);
    world.step(slw::sim::k_sim_dt);
    CHECK(world.registry().get<slw::sim::AnimComponent>(watcher_h).pose_params[0] ==
          doctest::Approx(25.0f).epsilon(0.1f));

    // 4. Verify thread-safe SimThread interaction bridge (set_interaction_state + push_screen_click)
    {
        slw::sim::TripleBuffer<slw::sim::SimSnapshot> tb;
        slw::PauseState pause_state;
        slw::sim::SimThread sim_thread;
        sim_thread.start(world, tb, pause_state);
        slw::sim::SimInteractionState st{};
        st.enable_head_tracking = true;
        st.enable_click_stimulus = true;
        st.cursor = slw::sim::CursorLookInput{ true, { 0.8f, 0.4f }, 16.0f / 9.0f };
        sim_thread.set_interaction_state(st);
        sim_thread.push_screen_click(0.5f, 0.65f, 16.0f / 9.0f);
        std::this_thread::sleep_for(std::chrono::milliseconds(160));
        sim_thread.stop();
        CHECK(world.sound_stimulus_count() == 2u);
    }
}

TEST_CASE("M11: Config & IPC serialization round-trip for head_tracking and desktop_click") {
    slw::Config cfg{};
    cfg.map = "background01";
    cfg.enable_head_tracking = false;
    cfg.enable_desktop_click = true;
    const std::string toml = slw::serialize_config(cfg);
    auto parsed = slw::parse_config(toml);
    REQUIRE(parsed.has_value());
    CHECK(parsed->enable_head_tracking == false);
    CHECK(parsed->enable_desktop_click == true);

    const auto cfg_bytes = slw::ipc::serialize_config_data(cfg);
    auto cfg_dec = slw::ipc::deserialize_config_data(cfg_bytes);
    REQUIRE(cfg_dec.has_value());
    CHECK(cfg_dec->enable_head_tracking == false);
    CHECK(cfg_dec->enable_desktop_click == true);

    slw::ipc::SetSettingsPayload sp{};
    sp.exposure = 1.25f;
    sp.enable_head_tracking = false;
    sp.enable_desktop_click = false;
    const auto sp_bytes = slw::ipc::serialize_set_settings(sp);
    auto sp_dec = slw::ipc::deserialize_set_settings(sp_bytes);
    REQUIRE(sp_dec.has_value());
    CHECK(sp_dec->enable_head_tracking == false);
    CHECK(sp_dec->enable_desktop_click == false);
}

#ifdef _WIN32
TEST_CASE("M11: Win32 UI Automation empty-desktop hit classification and watcher lifecycle") {
    // Reject desktop icons and normal application controls
    CHECK_FALSE(slw::host::is_empty_desktop_uia_hit(UIA_ListItemControlTypeId, L"SysListView32"));
    CHECK_FALSE(slw::host::is_empty_desktop_uia_hit(UIA_ButtonControlTypeId, L"Button"));
    CHECK_FALSE(slw::host::is_empty_desktop_uia_hit(UIA_WindowControlTypeId, L"Chrome_WidgetWin_1"));
    CHECK_FALSE(slw::host::is_empty_desktop_uia_hit(UIA_EditControlTypeId, L"Edit"));
    CHECK_FALSE(slw::host::is_empty_desktop_uia_hit(UIA_PaneControlTypeId, L"Shell_TrayWnd"));

    // Accept empty desktop SysListView32 List container & desktop host Panes
    CHECK(slw::host::is_empty_desktop_uia_hit(UIA_ListControlTypeId, L"SysListView32"));
    CHECK(slw::host::is_empty_desktop_uia_hit(UIA_PaneControlTypeId, L"SHELLDLL_DefView"));
    CHECK(slw::host::is_empty_desktop_uia_hit(UIA_PaneControlTypeId, L"WorkerW"));
    CHECK(slw::host::is_empty_desktop_uia_hit(UIA_PaneControlTypeId, L"Progman"));
    CHECK(slw::host::is_empty_desktop_uia_hit(UIA_PaneControlTypeId, L"SlwWallpaperSurfaceClass"));

    // Clean start -> submit -> stop lifecycle on dedicated MTA UIA worker thread (no raw input HWND needed)
    slw::host::DesktopInteractionWatcher watcher;
    auto res = watcher.start(nullptr, slw::host::MonitorRect{ 0, 0, 1920, 1080 }, [](float, float) {});
    REQUIRE(res.has_value());
    watcher.set_enabled(true);
    watcher.set_target_monitor(slw::host::MonitorRect{ 0, 0, 1920, 1080 });
    watcher.stop();
}
#endif

TEST_CASE("M11: Real HL2 head_yaw/head_pitch sign verification and background01/03/04 ambient + birds" * doctest::test_suite("integration")) {
    auto hl2_dir = slw::vfs::find_hl2_game_dir();
    if (!hl2_dir) return;

    slw::vfs::FileSystem vfs;
    REQUIRE(vfs.mount_game_directory(*hl2_dir).has_value());

    // 1. Verify STUDIO_AUTOPLAY head_yaw / head_pitch rotation directions on real HL2 male_07.mdl & police.mdl
    for (const char* mdl_path : { "models/humans/group01/male_07.mdl", "models/police.mdl" }) {
        auto skel_res = slw::formats::load_model_skeleton_from_vfs(vfs, mdl_path, true);
        REQUIRE(skel_res.has_value());
        const auto& skel = *skel_res;
        const int32_t head_bone = skel.find_bone("ValveBiped.Bip01_Head1");
        const int32_t pp_yaw = skel.find_pose_param("head_yaw");
        const int32_t pp_pitch = skel.find_pose_param("head_pitch");
        const int32_t idle_seq = skel.find_sequence("idle_subtle") >= 0 ? skel.find_sequence("idle_subtle")
                                                                        : skel.find_sequence("batonidle1");
        REQUIRE(head_bone >= 0);
        REQUIRE(pp_yaw >= 0);
        REQUIRE(pp_pitch >= 0);
        REQUIRE(idle_seq >= 0);

        auto eval_head_rot = [&](float yaw_deg, float pitch_deg) -> glm::mat3 {
            slw::scene::AnimEvalParams p{};
            p.sequence = idle_seq;
            p.pose_param_count =
                static_cast<uint32_t>(std::min<size_t>(skel.pose_params.size(), slw::scene::k_max_pose_params));
            p.pose_params[static_cast<size_t>(pp_yaw)] = yaw_deg;
            p.pose_params[static_cast<size_t>(pp_pitch)] = pitch_deg;
            std::vector<slw::scene::SkinMatrix3x4> mats;
            slw::scene::evaluate_skeleton_skin_matrices(skel, p, mats);
            const auto& r = mats[static_cast<size_t>(head_bone)].rows;
            // Column-major glm::mat3 from row-major 3x4 upper-left 3x3
            return glm::mat3(glm::vec3(r[0].x, r[1].x, r[2].x), glm::vec3(r[0].y, r[1].y, r[2].y),
                             glm::vec3(r[0].z, r[1].z, r[2].z));
        };

        auto rot_angle_deg = [](const glm::mat3& a, const glm::mat3& b) -> float {
            const glm::mat3 rel = glm::transpose(a) * b;
            const float tr = rel[0][0] + rel[1][1] + rel[2][2];
            return glm::degrees(std::acos(std::clamp((tr - 1.0f) * 0.5f, -1.0f, 1.0f)));
        };

        const glm::mat3 r_center = eval_head_rot(0.0f, 0.0f);
        const glm::mat3 r_pos_yaw = eval_head_rot(45.0f, 0.0f);
        const glm::mat3 r_neg_yaw = eval_head_rot(-45.0f, 0.0f);
        const glm::mat3 r_pos_pitch = eval_head_rot(0.0f, 20.0f);
        const glm::mat3 r_neg_pitch = eval_head_rot(0.0f, -25.0f);

        // Ensure head_yaw and head_pitch rotate the real HL2 head bone by expected angles
        CHECK(rot_angle_deg(r_center, r_pos_yaw) > 25.0f);
        CHECK(rot_angle_deg(r_center, r_neg_yaw) > 25.0f);
        CHECK(rot_angle_deg(r_center, r_pos_pitch) > 10.0f);
        CHECK(rot_angle_deg(r_center, r_neg_pitch) > 12.0f);

        // Model-space forward in HL2 humanoid skeletons is +X: +head_pitch tilts crown forward (+X, looking DOWN),
        // -head_pitch tilts crown backward (-X, looking UP).
        const glm::vec3 up_c = r_center * glm::vec3(0.0f, 0.0f, 1.0f);
        const glm::vec3 up_p = r_pos_pitch * glm::vec3(0.0f, 0.0f, 1.0f);
        const glm::vec3 up_n = r_neg_pitch * glm::vec3(0.0f, 0.0f, 1.0f);
        CHECK(up_p.x > up_c.x + 0.25f);
        CHECK(up_n.x < up_c.x - 0.25f);
        MESSAGE(std::string(mdl_path), " yawDeg=", rot_angle_deg(r_center, r_pos_yaw),
                " pitchPosDeg=", rot_angle_deg(r_center, r_pos_pitch), " up_c=(", up_c.x, ",", up_c.y, ",", up_c.z,
                ") up_posPitch=(", up_p.x, ",", up_p.y, ",", up_p.z, ") up_negPitch=(", up_n.x, ",", up_n.y, ",",
                up_n.z, ")");
    }

    // 2. Verify real HL2 background03 scripted FlyAway birds launch cleanly
    slw::scene::SceneBuildOptions no_tex_opts{};
    no_tex_opts.decode_textures = false;
    for (const char* bird_map : { "background03" }) {
        auto sc_res = slw::scene::load_world_scene_from_vfs(vfs, bird_map, no_tex_opts);
        REQUIRE(sc_res.has_value());

        slw::sim::NavCollisionBvh bvh;
        std::vector<glm::vec3> col_p;
        std::vector<uint32_t> col_i;
        slw::scene::extract_solid_world_triangles(*sc_res, col_p, col_i);
        bvh.build(col_p, col_i);

        slw::sim::SimWorld world;
        std::vector<slw::sim::EntitySkeletonBinding> bindings;
        for (const auto& de : sc_res->dynamic_entities) {
            if (de.skeleton_index != slw::scene::k_invalid_index) {
                bindings.push_back({ de.entity_id, de.skeleton_index, de.initial_sequence, de.hold_animation,
                                     de.random_animation, de.playback_rate });
            }
        }
        world.load(sc_res->entities);
        world.set_skeleton_data(sc_res->skeletons, bindings);
        world.set_navigation_data(sc_res->nav_graph, std::move(bvh));

        uint32_t flying_birds_seen = 0u;
        for (int t = 0; t < 160; ++t) {
            world.step(slw::sim::k_sim_dt);
            auto bv = world.registry().view<const slw::sim::BirdComponent>();
            for (auto [h, bc] : bv.each()) {
                if (bc.state == slw::sim::BirdState::Flying) {
                    flying_birds_seen += 1u;
                }
            }
        }
        CHECK(flying_birds_seen > 0u);
        vfs.unmount_pakfile();
    }

    // 3. Real HL2 background01: Ambient + Head Tracking + Click Stimulus + < 1 ms tick SLO
    {
        auto sc_res = slw::scene::load_world_scene_from_vfs(vfs, "background01", no_tex_opts);
        REQUIRE(sc_res.has_value());

        slw::sim::NavCollisionBvh bvh;
        std::vector<glm::vec3> col_p;
        std::vector<uint32_t> col_i;
        slw::scene::extract_solid_world_triangles(*sc_res, col_p, col_i);
        bvh.build(col_p, col_i);

        slw::sim::SimWorld world;
        std::vector<slw::sim::EntitySkeletonBinding> bindings;
        for (const auto& de : sc_res->dynamic_entities) {
            if (de.skeleton_index != slw::scene::k_invalid_index) {
                bindings.push_back({ de.entity_id, de.skeleton_index, de.initial_sequence, de.hold_animation,
                                     de.random_animation, de.playback_rate });
            }
        }
        world.load(sc_res->entities);
        world.set_skeleton_data(sc_res->skeletons, bindings);
        world.set_navigation_data(sc_res->nav_graph, std::move(bvh));

        world.set_cursor_look(slw::sim::CursorLookInput{ true, { 0.7f, 0.45f }, 16.0f / 9.0f });

        const auto t0 = std::chrono::steady_clock::now();
        for (int t = 0; t < 300; ++t) {
            if (t == 150) {
                world.handle_screen_click(0.5f, 0.6f, 16.0f / 9.0f);
            }
            world.step(slw::sim::k_sim_dt);
        }
        const double avg_tick_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 300.0;
        CHECK(world.active_npc_count() > 0u);
        CHECK(world.sound_stimulus_count() == 1u);
        MESSAGE("background01 M11 300-tick avg=", avg_tick_ms, " ms, activeNPCs=", world.active_npc_count());
#ifdef NDEBUG
        CHECK(avg_tick_ms < 1.0);
#endif
        vfs.unmount_pakfile();
    }
}
