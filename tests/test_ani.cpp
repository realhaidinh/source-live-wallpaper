#include <doctest/doctest.h>

#include "slw/formats/ani.hpp"
#include "slw/formats/mdl.hpp"
#include "slw/scene/scene_cache.hpp"
#include "slw/scene/skeleton_pose.hpp"
#include "slw/sim/sim_world.hpp"
#include "slw/sim/sim_components.hpp"
#include <entt/entity/registry.hpp>
#include "slw/vfs/steam.hpp"
#include "slw/vfs/vfs.hpp"

#include <glm/gtc/constants.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include <cmath>
#include <cstring>
#include <filesystem>

using namespace slw;

namespace {

// Builds a synthetic 2-bone skeleton (root at origin, child at +10 X) for deterministic pose/sim tests.
formats::ParsedSkeleton make_synthetic_skeleton() {
    formats::ParsedSkeleton skel{};
    skel.model_path = "models/test/synthetic.mdl";
    skel.version = 48;

    formats::BoneDesc root{};
    root.name = "root";
    root.parent = -1;
    root.pos = glm::vec3(0.0f);
    root.quat = glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
    root.pose_to_bone = {
        glm::vec4(1.0f, 0.0f, 0.0f, 0.0f),
        glm::vec4(0.0f, 1.0f, 0.0f, 0.0f),
        glm::vec4(0.0f, 0.0f, 1.0f, 0.0f),
    };

    formats::BoneDesc child{};
    child.name = "arm";
    child.parent = 0;
    child.pos = glm::vec3(10.0f, 0.0f, 0.0f);
    child.quat = glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
    // Inverse of translation(+10, 0, 0) is translation(-10, 0, 0)
    child.pose_to_bone = {
        glm::vec4(1.0f, 0.0f, 0.0f, -10.0f),
        glm::vec4(0.0f, 1.0f, 0.0f, 0.0f),
        glm::vec4(0.0f, 0.0f, 1.0f, 0.0f),
    };

    skel.bones = { root, child };

    formats::PoseParamDesc pp{};
    pp.name = "aim_yaw";
    pp.start = -90.0f;
    pp.end = 90.0f;
    skel.pose_params = { pp };

    // Clip 0: "idle" (looping, 1.0s, moves root Z from 0 -> 10)
    {
        formats::BoneAnimTrack tr{};
        tr.bone_index = 0;
        for (uint32_t f = 0; f < 11u; ++f) {
            tr.positions.push_back(glm::vec3(0.0f, 0.0f, static_cast<float>(f)));
        }
        skel.add_local_clip("idle", 10.0f, formats::k_studio_looping, 11u,
                            std::span<const formats::BoneAnimTrack>(&tr, 1));
    }

    // Clip 1: "wave" (non-looping, 0.5s, rotates child +90 deg around Z)
    {
        formats::BoneAnimTrack tr{};
        tr.bone_index = 1;
        for (uint32_t f = 0; f < 6u; ++f) {
            const float angle = glm::half_pi<float>() * (static_cast<float>(f) / 5.0f);
            tr.rotations.push_back(glm::angleAxis(angle, glm::vec3(0.0f, 0.0f, 1.0f)));
        }
        skel.add_local_clip("wave", 10.0f, 0u, 6u, std::span<const formats::BoneAnimTrack>(&tr, 1));
    }

    // Clip 2 & 3: left/right pose-parameter blend endpoints for "aim_blend"
    {
        formats::BoneAnimTrack tr{};
        tr.bone_index = 1;
        tr.positions.push_back(glm::vec3(10.0f, -5.0f, 0.0f));
        skel.add_local_clip("aim_left", 30.0f, 0u, 1u, std::span<const formats::BoneAnimTrack>(&tr, 1));
    }
    {
        formats::BoneAnimTrack tr{};
        tr.bone_index = 1;
        tr.positions.push_back(glm::vec3(10.0f, 5.0f, 0.0f));
        skel.add_local_clip("aim_right", 30.0f, 0u, 1u, std::span<const formats::BoneAnimTrack>(&tr, 1));
    }

    // Clip 4: additive delta clip shifting child +4 Z
    {
        formats::BoneAnimTrack tr{};
        tr.bone_index = 1;
        tr.is_delta = true;
        tr.positions.push_back(glm::vec3(0.0f, 0.0f, 4.0f));
        skel.add_local_clip("delta_lift", 30.0f, formats::k_studio_delta, 1u,
                            std::span<const formats::BoneAnimTrack>(&tr, 1));
    }

    // Seq 0: idle
    formats::SequenceDesc s_idle{};
    s_idle.name = "idle";
    s_idle.flags = formats::k_studio_looping;
    s_idle.fade_in_time = 0.2f;
    s_idle.anim_indices = { 0 };

    // Seq 1: wave
    formats::SequenceDesc s_wave{};
    s_wave.name = "wave";
    s_wave.flags = 0u;
    s_wave.fade_in_time = 0.2f;
    s_wave.anim_indices = { 1 };

    // Seq 2: aim_blend (2x1 grid driven by pose_param 0 "aim_yaw")
    formats::SequenceDesc s_aim{};
    s_aim.name = "aim_blend";
    s_aim.group_size = { 2, 1 };
    s_aim.param_index = { 0, -1 };
    s_aim.param_start = { -90.0f, 0.0f };
    s_aim.param_end = { 90.0f, 1.0f };
    s_aim.anim_indices = { 2, 3 };

    // Seq 3: delta_lift
    formats::SequenceDesc s_delta{};
    s_delta.name = "delta_lift";
    s_delta.flags = formats::k_studio_delta;
    s_delta.anim_indices = { 4 };
    s_delta.bone_weights = { 0.0f, 1.0f };

    // Seq 4: idle_with_delta (idle + autolayer seq 3)
    formats::SequenceDesc s_idle_delta = s_idle;
    s_idle_delta.name = "idle_with_delta";
    formats::AutoLayerDesc al{};
    al.sequence_index = 3;
    al.start = 0.0f;
    al.peak = 0.0f;
    al.tail = 1.0f;
    al.end = 1.0f;
    s_idle_delta.auto_layers = { al };

    skel.sequences = { s_idle, s_wave, s_aim, s_delta, s_idle_delta };
    return skel;
}

} // namespace

TEST_CASE("M9: Compressed math decoders (Float16, Quat48, Quat64, RadianEuler)") {
    CHECK(formats::decode_float16(0x0000u) == doctest::Approx(0.0f));
    CHECK(formats::decode_float16(0x3C00u) == doctest::Approx(1.0f));
    CHECK(formats::decode_float16(0xBC00u) == doctest::Approx(-1.0f));
    CHECK(formats::decode_float16(0x4000u) == doctest::Approx(2.0f));
    CHECK(formats::decode_float16(0x3800u) == doctest::Approx(0.5f));

    // Identity Quat48: x=32768, y=32768, z=16384, wneg=0 -> (0,0,0,1)
    const glm::quat q48_id = formats::decode_quaternion48(32768u, 32768u, 16384u);
    CHECK(std::abs(q48_id.w) == doctest::Approx(1.0f).epsilon(1e-3f));
    CHECK(std::abs(q48_id.x) < 1e-3f);
    CHECK(std::abs(q48_id.y) < 1e-3f);
    CHECK(std::abs(q48_id.z) < 1e-3f);

    // Identity Quat64: x=y=z=1048576, wneg=0 -> (0,0,0,1)
    const uint64_t q64_bits = (1048576ull) | (1048576ull << 21u) | (1048576ull << 42u);
    const glm::quat q64_id = formats::decode_quaternion64(q64_bits);
    CHECK(std::abs(q64_id.w) == doctest::Approx(1.0f).epsilon(1e-5f));
    CHECK(glm::length(q64_id) == doctest::Approx(1.0f).epsilon(1e-5f));

    // radian_euler_to_quat matches Rz(z) * Ry(y) * Rx(x)
    const glm::vec3 euler(0.3f, -0.5f, 1.1f);
    const glm::quat q = formats::radian_euler_to_quat(euler);
    const glm::quat expected = glm::angleAxis(euler.z, glm::vec3(0.0f, 0.0f, 1.0f)) *
                               glm::angleAxis(euler.y, glm::vec3(0.0f, 1.0f, 0.0f)) *
                               glm::angleAxis(euler.x, glm::vec3(1.0f, 0.0f, 0.0f));
    CHECK(std::abs(glm::dot(q, expected)) == doctest::Approx(1.0f).epsilon(1e-5f));
}

TEST_CASE("M9: ParseModelSkeleton rejects truncated/malformed MDL") {
    std::vector<std::byte> tiny(32, std::byte{ 0 });
    auto r1 = formats::parse_model_skeleton("bad.mdl", tiny);
    CHECK(!r1.has_value());

    std::vector<std::byte> bad_magic(512, std::byte{ 0 });
    auto r2 = formats::parse_model_skeleton("bad2.mdl", bad_magic);
    CHECK(!r2.has_value());
}

TEST_CASE("M9: TRS pose evaluation, blend grid, crossfade, and additive autolayers") {
    const auto skel = make_synthetic_skeleton();
    std::vector<scene::BonePose> pose;
    std::vector<scene::SkinMatrix3x4> mats;

    // 1. Bind pose (invalid seq -> rest pose) produces exact Identity skinning matrices
    scene::evaluate_skeleton_pose(skel, scene::AnimEvalParams{ -1, 0.0f, -1, 0.0f, 1.0f }, pose);
    scene::compute_skin_matrices(skel, pose, mats);
    REQUIRE(mats.size() == 2u);
    for (size_t b = 0; b < 2u; ++b) {
        CHECK(mats[b].rows[0].x == doctest::Approx(1.0f));
        CHECK(mats[b].rows[1].y == doctest::Approx(1.0f));
        CHECK(mats[b].rows[2].z == doctest::Approx(1.0f));
        CHECK(mats[b].rows[0].w == doctest::Approx(0.0f));
        CHECK(mats[b].rows[1].w == doctest::Approx(0.0f));
        CHECK(mats[b].rows[2].w == doctest::Approx(0.0f));
    }

    // 2. Idle cycle=0.5 moves root Z to 5.0 (and child inherits +5.0 Z via hierarchy)
    scene::evaluate_skeleton_skin_matrices(skel, scene::AnimEvalParams{ 0, 0.5f, -1, 0.0f, 1.0f }, mats);
    CHECK(mats[0].rows[2].w == doctest::Approx(5.0f).epsilon(1e-4f));
    CHECK(mats[1].rows[2].w == doctest::Approx(5.0f).epsilon(1e-4f));

    // 3. 1D Pose Parameter blend grid: aim_yaw = -90 -> y=-5, aim_yaw = 0 -> y=0, aim_yaw = +90 -> y=+5
    scene::AnimEvalParams aim_p{};
    aim_p.sequence = 2;
    aim_p.pose_param_count = 1;
    aim_p.pose_params[0] = -90.0f;
    scene::evaluate_skeleton_pose(skel, aim_p, pose);
    CHECK(pose[1].pos.y == doctest::Approx(-5.0f).epsilon(1e-4f));

    aim_p.pose_params[0] = 0.0f;
    scene::evaluate_skeleton_pose(skel, aim_p, pose);
    CHECK(pose[1].pos.y == doctest::Approx(0.0f).epsilon(1e-4f));

    aim_p.pose_params[0] = 90.0f;
    scene::evaluate_skeleton_pose(skel, aim_p, pose);
    CHECK(pose[1].pos.y == doctest::Approx(5.0f).epsilon(1e-4f));

    // 4. Crossfade between idle (cycle=1.0 -> Z=10) and wave (cycle=1.0 -> Z=0, rot=+90 deg) at weight=0.5
    scene::AnimEvalParams xfade{};
    xfade.sequence = 1;
    xfade.cycle = 1.0f;
    xfade.prev_sequence = 0;
    xfade.prev_cycle = 0.5f; // root Z = 5.0
    xfade.blend_weight = 0.5f;
    scene::evaluate_skeleton_pose(skel, xfade, pose);
    CHECK(pose[0].pos.z == doctest::Approx(2.5f).epsilon(1e-3f));
    const float half_angle = glm::angle(pose[1].rot);
    CHECK(half_angle == doctest::Approx(glm::quarter_pi<float>()).epsilon(1e-3f));

    // 5. Additive delta autolayer (seq 4 = idle + delta_lift +4 Z on bone 1 only)
    scene::evaluate_skeleton_pose(skel, scene::AnimEvalParams{ 4, 0.5f, -1, 0.0f, 1.0f }, pose);
    CHECK(pose[0].pos.z == doctest::Approx(5.0f).epsilon(1e-4f));
    CHECK(pose[1].pos.z == doctest::Approx(4.0f).epsilon(1e-4f));

    // 6. Descending pose_keys (e.g. HL2 gesture_height [1.0..-1.0]) + zero-span param_start==param_end fallback
    {
        auto desc_skel = make_synthetic_skeleton();
        desc_skel.sequences[2].pose_keys = { 1.0f, -1.0f, 0.0f };
        scene::AnimEvalParams dp{};
        dp.sequence = 2;
        dp.pose_param_count = 1;
        dp.pose_params[0] = 1.0f;
        scene::evaluate_skeleton_pose(desc_skel, dp, pose);
        CHECK(pose[1].pos.y == doctest::Approx(-5.0f).epsilon(1e-4f));
        dp.pose_params[0] = 0.0f;
        scene::evaluate_skeleton_pose(desc_skel, dp, pose);
        CHECK(pose[1].pos.y == doctest::Approx(0.0f).epsilon(1e-4f));
        dp.pose_params[0] = -1.0f;
        scene::evaluate_skeleton_pose(desc_skel, dp, pose);
        CHECK(pose[1].pos.y == doctest::Approx(5.0f).epsilon(1e-4f));
    }

    // 7. Out-of-order parent bones (child index 0 -> parent index 1) in compute_skin_matrices
    {
        auto ooo_skel = make_synthetic_skeleton();
        std::swap(ooo_skel.bones[0], ooo_skel.bones[1]);
        ooo_skel.bones[0].parent = 1;  // child now at index 0, parent at index 1
        ooo_skel.bones[1].parent = -1; // root now at index 1
        std::vector<scene::BonePose> ooo_pose = {
            { glm::vec3(10.0f, 0.0f, 0.0f), glm::quat(1.0f, 0.0f, 0.0f, 0.0f) }, // child
            { glm::vec3(0.0f, 0.0f, 7.0f), glm::quat(1.0f, 0.0f, 0.0f, 0.0f) },  // root shifted +7 Z
        };
        scene::compute_skin_matrices(ooo_skel, ooo_pose, mats);
        REQUIRE(mats.size() == 2u);
        CHECK(mats[1].rows[2].w == doctest::Approx(7.0f).epsilon(1e-4f));
        CHECK(mats[0].rows[2].w == doctest::Approx(7.0f).epsilon(1e-4f)); // child inherits root's +7 Z
    }
}

TEST_CASE("M9: SimWorld prop_dynamic SetAnimation, crossfade, OnAnimationDone, and PoseParam") {
    const auto skel = make_synthetic_skeleton();

    formats::EntityList list{};
    formats::Entity prop{};
    prop.properties = {
        { "classname", "prop_dynamic" },
        { "targetname", "anim_prop" },
        { "origin", "0 0 0" },
        { "DefaultAnim", "idle" },
    };
    prop.outputs = {
        { "OnAnimationDone", "done_counter", "Add", "1", 0.0f, -1 },
    };
    formats::Entity counter{};
    counter.properties = {
        { "classname", "math_counter" },
        { "targetname", "done_counter" },
        { "startvalue", "0" },
    };
    list.entities = { prop, counter };

    sim::SimWorld world;
    world.load(list);
    const std::array<formats::ParsedSkeleton, 1> skels = { skel };
    const std::array<sim::EntitySkeletonBinding, 1> bindings = { sim::EntitySkeletonBinding{ 0u, 0u, 0, false, false,
                                                                                             1.0f } };
    world.set_skeleton_data(skels, bindings);

    // Step 5 ticks (0.25s) on 1.0s looping idle -> cycle = 0.25
    for (int i = 0; i < 5; ++i)
        world.step();
    sim::SimSnapshot snap{};
    world.write_snapshot(snap);
    REQUIRE(snap.anims.size() == 1u);
    CHECK(snap.anims[0].seq == 0);
    CHECK(snap.anims[0].curr_cycle == doctest::Approx(0.25f).epsilon(1e-3f));

    // Trigger SetAnimation "wave" (0.5s non-looping, fade_in = 0.2s)
    world.dispatch_input("anim_prop", "SetAnimation", "wave");
    world.dispatch_input("anim_prop", "SetPoseParameter", "aim_yaw 45");
    world.step(); // t+0.05s: blend_weight = 0.25, prev_seq = 0, seq = 1
    world.write_snapshot(snap);
    CHECK(snap.anims[0].seq == 1);
    CHECK(snap.anims[0].prev_seq == 0);
    CHECK(snap.anims[0].curr_blend_weight == doctest::Approx(0.25f).epsilon(1e-3f));
    CHECK(snap.anims[0].curr_pose_params[0] == doctest::Approx(45.0f).epsilon(1e-3f));

    // Step 10 more ticks (0.50s more) -> wave finishes, fires OnAnimationDone, returns to default_seq 0
    for (int i = 0; i < 10; ++i)
        world.step();
    world.write_snapshot(snap);
    CHECK(snap.anims[0].seq == 0);

    const entt::entity counter_ent = world.find_entity(1u);
    REQUIRE((counter_ent != entt::null));
    const auto& mc = world.registry().get<sim::MathCounterComponent>(counter_ent);
    CHECK(mc.value == doctest::Approx(1.0f));
}

TEST_CASE("MDL attachments preserve world alignment and remap included bones by name") {
    constexpr int32_t k_bone = 408;
    constexpr int32_t k_attachment = k_bone + 216;
    std::vector<std::byte> mdl(k_attachment + 92 + 9);
    std::memcpy(mdl.data(), "IDST", 4);
    auto put = [&](size_t offset, int32_t value) {
        std::memcpy(mdl.data() + offset, &value, sizeof(value));
    };
    put(4, 48);
    put(156, 1);
    put(160, k_bone);
    put(k_bone, k_attachment + 92 - k_bone);
    put(k_bone + 4, -1);
    put(240, 1);
    put(244, k_attachment);
    put(k_attachment, 96);
    put(k_attachment + 4, 0x10000);
    const float matrix[12] = { 0, -1, 0, 3, 1, 0, 0, 4, 0, 0, 1, 5 };
    std::memcpy(mdl.data() + k_attachment + 12, matrix, sizeof(matrix));
    std::memcpy(mdl.data() + k_attachment + 92, "ARM\0grip", 9);
    auto parsed = formats::parse_model_skeleton("models/child.mdl", mdl);
    REQUIRE(parsed.has_value());
    REQUIRE(parsed->attachments.size() == 1u);
    CHECK(parsed->attachments[0].world_align);
    CHECK(parsed->attachments[0].bone == 0);
    CHECK(parsed->attachments[0].local_pos == glm::vec3(3, 4, 5));
    CHECK((parsed->attachments[0].local_rot * glm::vec3(1, 0, 0)).y == doctest::Approx(1.0f));

    auto root = make_synthetic_skeleton();
    root.attachments.push_back({ "local", 0 });
    root.include_models.push_back({ "", "models/child.mdl" });
    parsed->attachments.push_back({ "LOCAL", 0 });
    parsed->bones.emplace_back().name = "missing";
    parsed->attachments.push_back({ "unmapped", 1 });
    formats::SkeletonIncludeCache cache;
    cache.parsed_includes.emplace("models/child.mdl", std::make_shared<formats::ParsedSkeleton>(std::move(*parsed)));
    vfs::FileSystem fs;
    formats::merge_model_skeleton_includes(fs, root, &cache);
    REQUIRE(root.attachments.size() == 2u);
    CHECK(root.attachments[0].bone == 0);
    CHECK(root.find_attachment("GRIP") == 1);
    CHECK(root.attachments[1].bone == 1);
    CHECK(root.attachments[1].world_align);
}

TEST_CASE("M9: SceneCache round-trip preserves skeletons, attachments and skinned geometry") {
    scene::WorldScene src{};
    src.map_name = "test_skinned_cache";
    src.skeletons.push_back(make_synthetic_skeleton());
    src.skeletons[0].attachments.push_back({ "grip", 1, { 1, 2, 3 }, { 0, 0, 1, 0 }, true });
    scene::SkinnedVertex sv{};
    sv.position = glm::vec3(1.0f, 2.0f, 3.0f);
    sv.normal = glm::vec3(0.0f, 0.0f, 1.0f);
    sv.uv = glm::vec2(0.5f, 0.25f);
    sv.bone_weights = glm::vec4(0.75f, 0.25f, 0.0f, 0.0f);
    sv.bone_indices = { 0u, 1u, 0u, 0u };
    src.skinned_vertices = { sv, sv, sv };
    src.skinned_indices = { 0u, 1u, 2u };
    src.skinned_prop_count = 1u;

    const auto tmp_file = std::filesystem::temp_directory_path() / "slw_test_m9_cache.slwcache";
    std::error_code ec;
    std::filesystem::remove(tmp_file, ec);

    auto save_res = scene::save_scene_cache(tmp_file, src, 0x123456789ABCDEF0ull);
    REQUIRE(save_res.has_value());

    auto load_res = scene::load_scene_cache(tmp_file, 0x123456789ABCDEF0ull);
    std::filesystem::remove(tmp_file, ec);
    REQUIRE(load_res.has_value());
    REQUIRE(load_res->skeletons.size() == 1u);
    CHECK(load_res->skeletons[0].bones.size() == 2u);
    REQUIRE(load_res->skeletons[0].attachments.size() == 1u);
    const auto& grip = load_res->skeletons[0].attachments.front();
    CHECK(grip.name == "grip");
    CHECK(grip.bone == 1);
    CHECK(grip.local_pos == glm::vec3(1, 2, 3));
    CHECK(grip.local_rot == glm::quat(0, 0, 1, 0));
    CHECK(grip.world_align);
    CHECK(load_res->skeletons[0].sequences.size() == 5u);
    CHECK(load_res->skeletons[0].pose_params.size() == 1u);
    REQUIRE(load_res->skinned_vertices.size() == 3u);
    CHECK(load_res->skinned_vertices[0].bone_weights.x == doctest::Approx(0.75f));
    CHECK(load_res->skinned_vertices[0].bone_indices[1] == 1u);
    CHECK(load_res->skinned_indices.size() == 3u);
    CHECK(load_res->skinned_prop_count == 1u);
}

TEST_CASE("M9: Real HL2 models (.ani, $includemodel, pose params, skinning matrices)" * doctest::test_suite("integration")) {
    auto hl2_dir = vfs::find_hl2_game_dir();
    if (!hl2_dir) return;

    vfs::FileSystem vfs;
    REQUIRE(vfs.mount_game_directory(*hl2_dir).has_value());

    // 1. models/crow.mdl (external .ani + sectioned anim)
    {
        auto crow = formats::load_model_skeleton_from_vfs(vfs, "models/crow.mdl", true);
        REQUIRE(crow.has_value());
        CHECK(crow->bones.size() == 22u);
        CHECK(!crow->anim_block_file_name.empty());
        CHECK(crow->anim_block_count > 1u);
        const int32_t fly_seq = crow->find_sequence("Fly01");
        REQUIRE(fly_seq >= 0);

        std::vector<scene::SkinMatrix3x4> mats;
        scene::evaluate_skeleton_skin_matrices(*crow, scene::AnimEvalParams{ fly_seq, 0.35f, -1, 0.0f, 1.0f }, mats);
        REQUIRE(mats.size() == crow->bones.size());
        float max_disp = 0.0f;
        for (const auto& m : mats) {
            for (size_t r = 0; r < 3; ++r) {
                CHECK(std::isfinite(m.rows[r].x));
                CHECK(std::isfinite(m.rows[r].y));
                CHECK(std::isfinite(m.rows[r].z));
                CHECK(std::isfinite(m.rows[r].w));
                max_disp = std::max(max_disp, std::abs(m.rows[r].w));
            }
        }
        CHECK(max_disp > 0.1f); // Animated wings/bones actually move away from bind pose
    }

    // 2. models/humans/group01/male_07.mdl ($includemodel + 1400+ sequences + pose params)
    {
        auto male = formats::load_model_skeleton_from_vfs(vfs, "models/humans/group01/male_07.mdl", true);
        REQUIRE(male.has_value());
        CHECK(male->bones.size() == 56u);
        CHECK(male->included_model_count >= 3u);
        CHECK(male->sequences.size() > 1000u);
        const int32_t idle_seq = male->find_sequence("idle_subtle");
        REQUIRE(idle_seq >= 0);

        std::vector<scene::SkinMatrix3x4> mats;
        scene::evaluate_skeleton_skin_matrices(*male, scene::AnimEvalParams{ idle_seq, 0.5f, -1, 0.0f, 1.0f }, mats);
        REQUIRE(mats.size() == male->bones.size());
        for (const auto& m : mats) {
            CHECK(std::isfinite(m.rows[0].x));
            CHECK(std::isfinite(m.rows[1].y));
            CHECK(std::isfinite(m.rows[2].z));
        }
    }

    // 3. models/gman.mdl (9x1 walk_all_Moderate blend grid driven by move_yaw)
    {
        auto gman = formats::load_model_skeleton_from_vfs(vfs, "models/gman.mdl", true);
        REQUIRE(gman.has_value());
        const int32_t walk_seq = gman->find_sequence("walk_all_Moderate");
        const int32_t move_yaw = gman->find_pose_param("move_yaw");
        REQUIRE(walk_seq >= 0);
        REQUIRE(move_yaw >= 0);

        scene::AnimEvalParams p0{};
        p0.sequence = walk_seq;
        p0.cycle = 0.25f;
        p0.pose_param_count =
            static_cast<uint32_t>(std::min<size_t>(gman->pose_params.size(), scene::k_max_pose_params));
        p0.pose_params[static_cast<size_t>(move_yaw)] = 0.0f;

        scene::AnimEvalParams p1 = p0;
        p1.pose_params[static_cast<size_t>(move_yaw)] = 90.0f;

        std::vector<scene::BonePose> pose0, pose1;
        scene::evaluate_skeleton_pose(*gman, p0, pose0);
        scene::evaluate_skeleton_pose(*gman, p1, pose1);
        float max_diff = 0.0f;
        for (size_t b = 0; b < pose0.size(); ++b) {
            max_diff = std::max(max_diff, glm::length(pose0[b].pos - pose1[b].pos));
        }
        CHECK(max_diff > 0.05f); // move_yaw pose parameter visibly changes walk pose
    }
}

TEST_CASE("SkeletonPoseScratch matches un-scratched evaluation and retains capacity") {
    formats::ParsedSkeleton skel;
    skel.bones.resize(3u);
    skel.bones[0].name = "root";
    skel.bones[0].parent = -1;
    skel.bones[1].name = "spine";
    skel.bones[1].parent = 0;
    skel.bones[1].pos = glm::vec3(0.0f, 0.0f, 10.0f);
    skel.bones[2].name = "head";
    skel.bones[2].parent = 1;
    skel.bones[2].pos = glm::vec3(0.0f, 0.0f, 8.0f);

    formats::PoseParamDesc pp_x{};
    pp_x.name = "yaw";
    pp_x.start = -1.0f;
    pp_x.end = 1.0f;
    skel.pose_params.push_back(pp_x);

    formats::PoseParamDesc pp_y{};
    pp_y.name = "pitch";
    pp_y.start = -1.0f;
    pp_y.end = 1.0f;
    skel.pose_params.push_back(pp_y);

    auto make_clip = [&](const glm::vec3& p0, const glm::vec3& p1, float rz0, float rz1, bool is_delta = false) {
        formats::BoneAnimTrack t;
        t.bone_index = 1u;
        t.positions = { p0, p1 };
        t.rotations = { glm::angleAxis(rz0, glm::vec3(0.0f, 0.0f, 1.0f)),
                        glm::angleAxis(rz1, glm::vec3(0.0f, 0.0f, 1.0f)) };
        return skel.add_local_clip("", 30.0f, is_delta ? formats::k_studio_delta : 0u, 2u,
                                   std::span<const formats::BoneAnimTrack>(&t, 1));
    };

    const int32_t a00 = make_clip(glm::vec3(0.0f, 0.0f, 10.0f), glm::vec3(2.0f, 0.0f, 10.0f), 0.0f, 0.3f);
    const int32_t a10 = make_clip(glm::vec3(0.0f, 4.0f, 10.0f), glm::vec3(2.0f, 4.0f, 10.0f), -0.2f, 0.4f);
    const int32_t a01 = make_clip(glm::vec3(-2.0f, 2.0f, 10.0f), glm::vec3(0.0f, 2.0f, 10.0f), 0.1f, -0.1f);
    const int32_t a11 = make_clip(glm::vec3(1.0f, 5.0f, 10.0f), glm::vec3(3.0f, 5.0f, 10.0f), 0.2f, 0.6f);
    const int32_t a_prev = make_clip(glm::vec3(-1.0f, 0.0f, 10.0f), glm::vec3(1.0f, 0.0f, 10.0f), 0.1f, 0.5f);
    const int32_t a_delta1 = make_clip(glm::vec3(0.0f, 0.0f, 2.0f), glm::vec3(0.0f, 0.0f, 4.0f), 0.0f, 0.2f, true);
    const int32_t a_delta2 = make_clip(glm::vec3(0.5f, 0.0f, 0.0f), glm::vec3(1.5f, 0.0f, 0.0f), -0.1f, 0.1f, true);

    auto make_full_layer = [](int32_t seq_idx) {
        formats::AutoLayerDesc al{};
        al.sequence_index = seq_idx;
        al.flags = formats::k_studio_al_no_blend;
        al.start = 0.0f;
        al.peak = 0.0f;
        al.tail = 1.0f;
        al.end = 1.0f;
        return al;
    };

    // seq 0: depth-2 delta layer (leaf)
    formats::SequenceDesc layer2_seq;
    layer2_seq.name = "layer2";
    layer2_seq.flags = formats::k_studio_delta;
    layer2_seq.group_size = { 1, 1 };
    layer2_seq.anim_indices = { a_delta2 };
    skel.sequences.push_back(layer2_seq);

    // seq 1: depth-1 delta layer that chains to seq 0 (depth 2)
    formats::SequenceDesc layer1_seq;
    layer1_seq.name = "layer1";
    layer1_seq.flags = formats::k_studio_delta;
    layer1_seq.group_size = { 1, 1 };
    layer1_seq.anim_indices = { a_delta1 };
    layer1_seq.auto_layers.push_back(make_full_layer(0));
    skel.sequences.push_back(layer1_seq);

    // seq 2: 2x2 blend grid + nested autolayer (exercises row0_right, row1, row1_right, levels[0..1].layer_pose)
    formats::SequenceDesc main_seq;
    main_seq.name = "main";
    main_seq.group_size = { 2, 2 };
    main_seq.param_index = { 0, 1 };
    main_seq.param_start = { -1.0f, -1.0f };
    main_seq.param_end = { 1.0f, 1.0f };
    main_seq.anim_indices = { a00, a10, a01, a11 };
    main_seq.auto_layers.push_back(make_full_layer(1));
    skel.sequences.push_back(main_seq);

    // seq 3: crossfade source
    formats::SequenceDesc prev_seq;
    prev_seq.name = "prev";
    prev_seq.group_size = { 1, 1 };
    prev_seq.anim_indices = { a_prev };
    skel.sequences.push_back(prev_seq);

    scene::AnimEvalParams params{};
    params.sequence = 2;
    params.cycle = 0.4f;
    params.prev_sequence = 3;
    params.prev_cycle = 0.7f;
    params.blend_weight = 0.6f;
    params.pose_param_count = 2u;
    params.pose_params[0] = 0.25f;
    params.pose_params[1] = -0.35f;

    std::vector<scene::SkinMatrix3x4> ref_mats;
    scene::evaluate_skeleton_skin_matrices(skel, params, ref_mats);

    scene::SkeletonPoseScratch scratch;
    std::vector<scene::SkinMatrix3x4> scratch_mats;
    scene::evaluate_skeleton_skin_matrices(skel, params, scratch_mats, &scratch);

    REQUIRE(scratch_mats.size() == ref_mats.size());
    for (size_t i = 0; i < ref_mats.size(); ++i) {
        for (size_t r = 0; r < 3u; ++r) {
            CHECK(glm::length(scratch_mats[i].rows[r] - ref_mats[i].rows[r]) < 1e-5f);
        }
    }

    // Verify all scratch buffers retained capacity across the 2x2 grid, nested autolayers, and crossfade.
    const size_t pose_cap = scratch.pose.capacity();
    const size_t prev_cap = scratch.prev_pose.capacity();
    const size_t world_cap = scratch.world_mats.capacity();
    const size_t state_cap = scratch.visit_state.capacity();
    CHECK(pose_cap >= skel.bones.size());
    CHECK(prev_cap >= skel.bones.size());
    CHECK(world_cap >= skel.bones.size());
    CHECK(state_cap == 0u); // Topological skeleton uses iterative FK fast path (no visit_state alloc)
    CHECK(scratch.levels[0].row0_right.capacity() >= skel.bones.size());
    CHECK(scratch.levels[0].row1.capacity() >= skel.bones.size());
    CHECK(scratch.levels[0].row1_right.capacity() >= skel.bones.size());
    CHECK(scratch.levels[0].layer_pose.capacity() >= skel.bones.size());
    CHECK(scratch.levels[1].layer_pose.capacity() >= skel.bones.size());

    // Second evaluation reuses exact same allocations with stable buffer pointers (no swap).
    const auto* pose_ptr = scratch.pose.data();
    const auto* prev_ptr = scratch.prev_pose.data();
    const auto* world_ptr = scratch.world_mats.data();
    scene::evaluate_skeleton_skin_matrices(skel, params, scratch_mats, &scratch);
    CHECK(scratch.pose.data() == pose_ptr);
    CHECK(scratch.prev_pose.data() == prev_ptr);
    CHECK(scratch.world_mats.data() == world_ptr);
    CHECK(scratch.pose.capacity() == pose_cap);
    CHECK(scratch.prev_pose.capacity() == prev_cap);

    // Caller-owned out_pose retains its own buffer when passed alongside &scratch.
    std::vector<scene::BonePose> ext_pose;
    ext_pose.reserve(8u);
    const auto* ext_ptr = ext_pose.data();
    scene::evaluate_skeleton_pose(skel, params, ext_pose, &scratch);
    CHECK(ext_pose.data() == ext_ptr);
    CHECK(scratch.prev_pose.data() == prev_ptr);

    // Aliasing guard: passing scratch.prev_pose as out_pose still produces correct output.
    std::vector<scene::BonePose> ref_pose;
    scene::evaluate_skeleton_pose(skel, params, ref_pose);
    scene::evaluate_skeleton_pose(skel, params, scratch.prev_pose, &scratch);
    REQUIRE(scratch.prev_pose.size() == ref_pose.size());
    for (size_t i = 0; i < ref_pose.size(); ++i) {
        CHECK(glm::length(scratch.prev_pose[i].pos - ref_pose[i].pos) < 1e-5f);
        CHECK(std::abs(glm::dot(scratch.prev_pose[i].rot, ref_pose[i].rot)) > 0.99999f);
    }
}

TEST_CASE("compute_skin_matrices safely handles malformed out-of-bounds parent index") {
    auto skel = make_synthetic_skeleton();
    skel.bones[1].parent = 999; // OOB positive parent (>= bones.size())
    std::vector<scene::BonePose> poses;
    for (const auto& b : skel.bones) {
        poses.push_back(scene::BonePose{ b.pos, b.quat });
    }
    scene::SkeletonPoseScratch scratch;
    std::vector<scene::SkinMatrix3x4> mats;
    scene::compute_skin_matrices(skel, poses, mats, &scratch);
    REQUIRE(mats.size() == skel.bones.size());
    // Must fall back to bounds-checked path (visit_state allocated) instead of OOB fast-path read.
    CHECK(scratch.visit_state.capacity() >= skel.bones.size());
}

TEST_CASE("SIMD: LightmapAtlasPacker F16C parity on odd/even sizes and extreme exponents") {
    scene::LightmapAtlasPacker packer(64u, 256u);
    std::vector<formats::ColorRGBExp32> samples(19u); // Odd count (19 = 9*2 + 1) to exercise SIMD + tail
    for (size_t i = 0; i < samples.size(); ++i) {
        samples[i].r = static_cast<uint8_t>((i * 37u) & 0xFFu);
        samples[i].g = static_cast<uint8_t>((i * 73u + 11u) & 0xFFu);
        samples[i].b = static_cast<uint8_t>((i * 19u + 200u) & 0xFFu);
        samples[i].exponent = static_cast<int8_t>(static_cast<int>(i) - 9);
    }
    samples[18].r = 255u;
    samples[18].g = 255u;
    samples[18].b = 255u;
    samples[18].exponent = 30; // Overflow clamp check (must stay finite <= 65504, not Inf)

    auto res = packer.add_lightmap(19u, 1u, samples);
    REQUIRE(res.has_value());
    const auto atlas = packer.finalize();
    const auto rect = packer.final_rect(*res);
    REQUIRE(atlas.width >= 21u);

    for (size_t i = 0; i < samples.size(); ++i) {
        const size_t idx = (static_cast<size_t>(rect.y) * atlas.width + static_cast<size_t>(rect.x + i)) * 4u;
        const float r = formats::decode_float16(atlas.rgba16f_data[idx + 0u]);
        const float g = formats::decode_float16(atlas.rgba16f_data[idx + 1u]);
        const float b = formats::decode_float16(atlas.rgba16f_data[idx + 2u]);
        const float a = formats::decode_float16(atlas.rgba16f_data[idx + 3u]);
        CHECK(std::isfinite(r));
        CHECK(std::isfinite(g));
        CHECK(std::isfinite(b));
        CHECK(a == doctest::Approx(1.0f));
        if (i < 18u) {
            const glm::vec3 ref = formats::color_rgb_exp32_to_linear(samples[i]);
            CHECK(r == doctest::Approx(ref.r).epsilon(2e-3f));
            CHECK(g == doctest::Approx(ref.g).epsilon(2e-3f));
            CHECK(b == doctest::Approx(ref.b).epsilon(2e-3f));
        } else {
            CHECK(r <= 65504.0f);
            CHECK(r >= 65000.0f);
        }
    }
}

TEST_CASE("SIMD: VTF BGRA8888 and BGR888 swizzle parity on non-aligned sizes") {
    auto make_minimal_vtf = [](uint16_t w, uint16_t h, formats::VtfImageFormat fmt, const std::vector<uint8_t>& raw) {
        std::vector<std::byte> buf(64u + raw.size(), std::byte{ 0 });
        std::memcpy(buf.data(), "VTF\0", 4);
        auto write_u32 = [&](size_t off, uint32_t v) {
            std::memcpy(buf.data() + off, &v, 4);
        };
        auto write_u16 = [&](size_t off, uint16_t v) {
            std::memcpy(buf.data() + off, &v, 2);
        };
        write_u32(4, 7u);  // major
        write_u32(8, 1u);  // minor (v7.1 = 64-byte header)
        write_u32(12, 64u); // header_size
        write_u16(16, w);
        write_u16(18, h);
        write_u32(20, 0u); // flags
        write_u16(24, 1u); // frames
        write_u32(52, static_cast<uint32_t>(fmt));
        buf[56] = std::byte{ 1 }; // mipmap_count = 1
        write_u32(57, static_cast<uint32_t>(formats::VtfImageFormat::None));
        std::memcpy(buf.data() + 64u, raw.data(), raw.size());
        return buf;
    };

    // 19x1 BGRA8888 (exercises AVX2 8-wide x 2 + 3-pixel scalar tail)
    {
        std::vector<uint8_t> raw(19u * 4u);
        for (uint32_t i = 0; i < 19u; ++i) {
            raw[i * 4u + 0u] = static_cast<uint8_t>(i * 3u + 1u); // B
            raw[i * 4u + 1u] = static_cast<uint8_t>(i * 5u + 2u); // G
            raw[i * 4u + 2u] = static_cast<uint8_t>(i * 7u + 3u); // R
            raw[i * 4u + 3u] = static_cast<uint8_t>(i * 9u + 4u); // A
        }
        auto vtf_bytes = make_minimal_vtf(19u, 1u, formats::VtfImageFormat::Bgra8888, raw);
        auto res = formats::parse_vtf(vtf_bytes);
        REQUIRE(res.has_value());
        REQUIRE(res->pixel_data.size() == 19u * 4u);
        for (uint32_t i = 0; i < 19u; ++i) {
            CHECK(std::to_integer<uint8_t>(res->pixel_data[i * 4u + 0u]) == raw[i * 4u + 2u]);
            CHECK(std::to_integer<uint8_t>(res->pixel_data[i * 4u + 1u]) == raw[i * 4u + 1u]);
            CHECK(std::to_integer<uint8_t>(res->pixel_data[i * 4u + 2u]) == raw[i * 4u + 0u]);
            CHECK(std::to_integer<uint8_t>(res->pixel_data[i * 4u + 3u]) == raw[i * 4u + 3u]);
        }
    }

    // 19x1 BGR888 (exercises SSSE3 4-pixel expand + 3-pixel safe tail)
    {
        std::vector<uint8_t> raw(19u * 3u);
        for (uint32_t i = 0; i < 19u; ++i) {
            raw[i * 3u + 0u] = static_cast<uint8_t>(i * 3u + 10u); // B
            raw[i * 3u + 1u] = static_cast<uint8_t>(i * 5u + 20u); // G
            raw[i * 3u + 2u] = static_cast<uint8_t>(i * 7u + 30u); // R
        }
        auto vtf_bytes = make_minimal_vtf(19u, 1u, formats::VtfImageFormat::Bgr888, raw);
        auto res = formats::parse_vtf(vtf_bytes);
        REQUIRE(res.has_value());
        REQUIRE(res->pixel_data.size() == 19u * 4u);
        for (uint32_t i = 0; i < 19u; ++i) {
            CHECK(std::to_integer<uint8_t>(res->pixel_data[i * 4u + 0u]) == raw[i * 3u + 2u]);
            CHECK(std::to_integer<uint8_t>(res->pixel_data[i * 4u + 1u]) == raw[i * 3u + 1u]);
            CHECK(std::to_integer<uint8_t>(res->pixel_data[i * 4u + 2u]) == raw[i * 3u + 0u]);
            CHECK(std::to_integer<uint8_t>(res->pixel_data[i * 4u + 3u]) == 255u);
        }
    }
}

TEST_CASE("M12: PackedQuat precision, constant-track collapse, and shared AnimTrackBank cache round-trip" * doctest::test_suite("integration")) {
    // 1. Smallest-3 PackedQuat round-trip across all 4 dominant components
    const std::array<glm::quat, 6> samples = {
        glm::quat(1.0f, 0.0f, 0.0f, 0.0f),
        glm::normalize(glm::quat(0.05f, 0.98f, -0.12f, 0.15f)),
        glm::normalize(glm::quat(-0.10f, 0.14f, -0.97f, 0.16f)),
        glm::normalize(glm::quat(0.20f, -0.18f, 0.11f, -0.95f)),
        glm::angleAxis(glm::radians(137.5f), glm::normalize(glm::vec3(1.0f, -2.0f, 3.0f))),
        glm::angleAxis(glm::radians(-89.3f), glm::normalize(glm::vec3(-0.4f, 0.7f, -0.6f))),
    };
    for (const glm::quat& q : samples) {
        const formats::PackedQuat pq = formats::encode_packed_quat(q);
        const glm::quat dec = formats::decode_packed_quat(pq);
        const float dot_abs = std::abs(glm::dot(q, dec));
        CHECK(dot_abs > 0.999999f);
    }

    // 2. Multi-frame constant track collapses to 1 key
    formats::ParsedSkeleton skel{};
    skel.bones.resize(1u);
    skel.bones[0].name = "root";
    formats::BoneAnimTrack flat_tr{};
    flat_tr.bone_index = 0u;
    const glm::vec3 const_p(3.0f, -4.0f, 5.0f);
    const glm::quat const_q = glm::angleAxis(glm::radians(42.0f), glm::vec3(0.0f, 0.0f, 1.0f));
    flat_tr.positions.assign(16u, const_p);
    flat_tr.rotations.assign(16u, const_q);
    skel.add_local_clip("const_clip", 30.0f, 0u, 16u, std::span<const formats::BoneAnimTrack>(&flat_tr, 1));
    REQUIRE(skel.track_banks.size() == 1u);
    REQUIRE(skel.track_banks[0].bank != nullptr);
    CHECK(skel.track_banks[0].bank->tracks.size() == 1u);
    CHECK(skel.track_banks[0].bank->tracks[0].has_const_pos());
    CHECK(skel.track_banks[0].bank->tracks[0].has_const_rot());
    CHECK(skel.track_banks[0].bank->positions.size() == 1u);
    CHECK(skel.track_banks[0].bank->rotations.size() == 1u);

    // 3. Shared AnimTrackBank deduplication across real HL2 male_01 & male_02 + SLWC v5 round-trip
    auto hl2_dir = vfs::find_hl2_game_dir();
    if (!hl2_dir) return;
    vfs::FileSystem vfs;
    REQUIRE(vfs.mount_game_directory(*hl2_dir).has_value());

    formats::SkeletonIncludeCache include_cache;
    auto m1 = formats::load_model_skeleton_from_vfs(vfs, "models/humans/group01/male_01.mdl", true, &include_cache);
    auto m2 = formats::load_model_skeleton_from_vfs(vfs, "models/humans/group01/male_02.mdl", true, &include_cache);
    REQUIRE(m1.has_value());
    REQUIRE(m2.has_value());

    size_t shared_count = 0u;
    for (const auto& b1 : m1->track_banks) {
        for (const auto& b2 : m2->track_banks) {
            if (b1.bank && b1.bank == b2.bank) ++shared_count;
        }
    }
    CHECK(shared_count >= 4u); // male_shared, male_ss, male_gestures, male_postures

    // Verify SLWC v5 preserves shared bank pointer identity across save/load
    scene::WorldScene src{};
    src.map_name = "test_shared_banks";
    src.skeletons.push_back(std::move(*m1));
    src.skeletons.push_back(std::move(*m2));

    const auto tmp_file = std::filesystem::temp_directory_path() / "slw_test_shared_banks_v5.slwcache";
    std::error_code ec;
    std::filesystem::remove(tmp_file, ec);
    REQUIRE(scene::save_scene_cache(tmp_file, src, 0xCAFEBABE12345678ull).has_value());
    auto loaded = scene::load_scene_cache(tmp_file, 0xCAFEBABE12345678ull);
    std::filesystem::remove(tmp_file, ec);
    REQUIRE(loaded.has_value());
    REQUIRE(loaded->skeletons.size() == 2u);

    size_t loaded_shared_count = 0u;
    for (const auto& b1 : loaded->skeletons[0].track_banks) {
        for (const auto& b2 : loaded->skeletons[1].track_banks) {
            if (b1.bank && b1.bank == b2.bank) ++loaded_shared_count;
        }
    }
    CHECK(loaded_shared_count == shared_count);
}
