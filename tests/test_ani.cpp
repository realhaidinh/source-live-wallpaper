#include <doctest/doctest.h>

#include "slw/formats/ani.hpp"
#include "slw/formats/mdl.hpp"
#include "slw/scene/scene_cache.hpp"
#include "slw/scene/skeleton_pose.hpp"
#include "slw/sim/sim_world.hpp"
#include "slw/vfs/steam.hpp"
#include "slw/vfs/vfs.hpp"

#include <glm/gtc/constants.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include <cmath>
#include <filesystem>

using namespace slw;

namespace {

// Builds a synthetic 2-bone skeleton (root at origin, child at +10 X) for deterministic pose/sim tests.
formats::ParsedSkeleton MakeSyntheticSkeleton() {
    formats::ParsedSkeleton skel{};
    skel.modelPath = "models/test/synthetic.mdl";
    skel.version = 48;

    formats::BoneDesc root{};
    root.name = "root";
    root.parent = -1;
    root.pos = glm::vec3(0.0f);
    root.quat = glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
    root.poseToBone = {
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
    child.poseToBone = {
        glm::vec4(1.0f, 0.0f, 0.0f, -10.0f),
        glm::vec4(0.0f, 1.0f, 0.0f, 0.0f),
        glm::vec4(0.0f, 0.0f, 1.0f, 0.0f),
    };

    skel.bones = { root, child };

    formats::PoseParamDesc pp{};
    pp.name = "aim_yaw";
    pp.start = -90.0f;
    pp.end = 90.0f;
    skel.poseParams = { pp };

    // Clip 0: "idle" (looping, 1.0s, moves root Z from 0 -> 10)
    formats::AnimClip idleClip{};
    idleClip.name = "idle";
    idleClip.fps = 10.0f;
    idleClip.numFrames = 11u;
    idleClip.flags = formats::kStudioLooping;
    {
        formats::BoneAnimTrack tr{};
        tr.boneIndex = 0;
        for (uint32_t f = 0; f < 11u; ++f) {
            tr.positions.push_back(glm::vec3(0.0f, 0.0f, static_cast<float>(f)));
        }
        idleClip.tracks.push_back(std::move(tr));
    }

    // Clip 1: "wave" (non-looping, 0.5s, rotates child +90 deg around Z)
    formats::AnimClip waveClip{};
    waveClip.name = "wave";
    waveClip.fps = 10.0f;
    waveClip.numFrames = 6u;
    waveClip.flags = 0u;
    {
        formats::BoneAnimTrack tr{};
        tr.boneIndex = 1;
        for (uint32_t f = 0; f < 6u; ++f) {
            const float angle = glm::half_pi<float>() * (static_cast<float>(f) / 5.0f);
            tr.rotations.push_back(glm::angleAxis(angle, glm::vec3(0.0f, 0.0f, 1.0f)));
        }
        waveClip.tracks.push_back(std::move(tr));
    }

    // Clip 2 & 3: left/right pose-parameter blend endpoints for "aim_blend"
    formats::AnimClip aimLeft{};
    aimLeft.name = "aim_left";
    aimLeft.fps = 30.0f;
    aimLeft.numFrames = 1u;
    {
        formats::BoneAnimTrack tr{};
        tr.boneIndex = 1;
        tr.positions.push_back(glm::vec3(10.0f, -5.0f, 0.0f));
        aimLeft.tracks.push_back(std::move(tr));
    }

    formats::AnimClip aimRight{};
    aimRight.name = "aim_right";
    aimRight.fps = 30.0f;
    aimRight.numFrames = 1u;
    {
        formats::BoneAnimTrack tr{};
        tr.boneIndex = 1;
        tr.positions.push_back(glm::vec3(10.0f, 5.0f, 0.0f));
        aimRight.tracks.push_back(std::move(tr));
    }

    // Clip 4: additive delta clip shifting child +4 Z
    formats::AnimClip deltaClip{};
    deltaClip.name = "delta_lift";
    deltaClip.fps = 30.0f;
    deltaClip.numFrames = 1u;
    deltaClip.flags = formats::kStudioDelta;
    {
        formats::BoneAnimTrack tr{};
        tr.boneIndex = 1;
        tr.isDelta = true;
        tr.positions.push_back(glm::vec3(0.0f, 0.0f, 4.0f));
        deltaClip.tracks.push_back(std::move(tr));
    }

    skel.anims = { idleClip, waveClip, aimLeft, aimRight, deltaClip };

    // Seq 0: idle
    formats::SequenceDesc sIdle{};
    sIdle.name = "idle";
    sIdle.flags = formats::kStudioLooping;
    sIdle.fadeInTime = 0.2f;
    sIdle.animIndices = { 0 };

    // Seq 1: wave
    formats::SequenceDesc sWave{};
    sWave.name = "wave";
    sWave.flags = 0u;
    sWave.fadeInTime = 0.2f;
    sWave.animIndices = { 1 };

    // Seq 2: aim_blend (2x1 grid driven by poseParam 0 "aim_yaw")
    formats::SequenceDesc sAim{};
    sAim.name = "aim_blend";
    sAim.groupSize = { 2, 1 };
    sAim.paramIndex = { 0, -1 };
    sAim.paramStart = { -90.0f, 0.0f };
    sAim.paramEnd = { 90.0f, 1.0f };
    sAim.animIndices = { 2, 3 };

    // Seq 3: delta_lift
    formats::SequenceDesc sDelta{};
    sDelta.name = "delta_lift";
    sDelta.flags = formats::kStudioDelta;
    sDelta.animIndices = { 4 };
    sDelta.boneWeights = { 0.0f, 1.0f };

    // Seq 4: idle_with_delta (idle + autolayer seq 3)
    formats::SequenceDesc sIdleDelta = sIdle;
    sIdleDelta.name = "idle_with_delta";
    formats::AutoLayerDesc al{};
    al.sequenceIndex = 3;
    al.start = 0.0f;
    al.peak = 0.0f;
    al.tail = 1.0f;
    al.end = 1.0f;
    sIdleDelta.autoLayers = { al };

    skel.sequences = { sIdle, sWave, sAim, sDelta, sIdleDelta };
    return skel;
}

} // namespace

TEST_CASE("M9: Compressed math decoders (Float16, Quat48, Quat64, RadianEuler)") {
    CHECK(formats::DecodeFloat16(0x0000u) == doctest::Approx(0.0f));
    CHECK(formats::DecodeFloat16(0x3C00u) == doctest::Approx(1.0f));
    CHECK(formats::DecodeFloat16(0xBC00u) == doctest::Approx(-1.0f));
    CHECK(formats::DecodeFloat16(0x4000u) == doctest::Approx(2.0f));
    CHECK(formats::DecodeFloat16(0x3800u) == doctest::Approx(0.5f));

    // Identity Quat48: x=32768, y=32768, z=16384, wneg=0 -> (0,0,0,1)
    const glm::quat q48Id = formats::DecodeQuaternion48(32768u, 32768u, 16384u);
    CHECK(std::abs(q48Id.w) == doctest::Approx(1.0f).epsilon(1e-3f));
    CHECK(std::abs(q48Id.x) < 1e-3f);
    CHECK(std::abs(q48Id.y) < 1e-3f);
    CHECK(std::abs(q48Id.z) < 1e-3f);

    // Identity Quat64: x=y=z=1048576, wneg=0 -> (0,0,0,1)
    const uint64_t q64Bits = (1048576ull) | (1048576ull << 21u) | (1048576ull << 42u);
    const glm::quat q64Id = formats::DecodeQuaternion64(q64Bits);
    CHECK(std::abs(q64Id.w) == doctest::Approx(1.0f).epsilon(1e-5f));
    CHECK(glm::length(q64Id) == doctest::Approx(1.0f).epsilon(1e-5f));

    // RadianEulerToQuat matches Rz(z) * Ry(y) * Rx(x)
    const glm::vec3 euler(0.3f, -0.5f, 1.1f);
    const glm::quat q = formats::RadianEulerToQuat(euler);
    const glm::quat expected =
        glm::angleAxis(euler.z, glm::vec3(0.0f, 0.0f, 1.0f)) *
        glm::angleAxis(euler.y, glm::vec3(0.0f, 1.0f, 0.0f)) *
        glm::angleAxis(euler.x, glm::vec3(1.0f, 0.0f, 0.0f));
    CHECK(std::abs(glm::dot(q, expected)) == doctest::Approx(1.0f).epsilon(1e-5f));
}

TEST_CASE("M9: ParseModelSkeleton rejects truncated/malformed MDL") {
    std::vector<std::byte> tiny(32, std::byte{ 0 });
    auto r1 = formats::ParseModelSkeleton("bad.mdl", tiny);
    CHECK(!r1.has_value());

    std::vector<std::byte> badMagic(512, std::byte{ 0 });
    auto r2 = formats::ParseModelSkeleton("bad2.mdl", badMagic);
    CHECK(!r2.has_value());
}

TEST_CASE("M9: TRS pose evaluation, blend grid, crossfade, and additive autolayers") {
    const auto skel = MakeSyntheticSkeleton();
    std::vector<scene::BonePose> pose;
    std::vector<scene::SkinMatrix3x4> mats;

    // 1. Bind pose (invalid seq -> rest pose) produces exact Identity skinning matrices
    scene::EvaluateSkeletonPose(skel, scene::AnimEvalParams{ -1, 0.0f, -1, 0.0f, 1.0f }, pose);
    scene::ComputeSkinMatrices(skel, pose, mats);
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
    scene::EvaluateSkeletonSkinMatrices(skel, scene::AnimEvalParams{ 0, 0.5f, -1, 0.0f, 1.0f }, mats);
    CHECK(mats[0].rows[2].w == doctest::Approx(5.0f).epsilon(1e-4f));
    CHECK(mats[1].rows[2].w == doctest::Approx(5.0f).epsilon(1e-4f));

    // 3. 1D Pose Parameter blend grid: aim_yaw = -90 -> y=-5, aim_yaw = 0 -> y=0, aim_yaw = +90 -> y=+5
    scene::AnimEvalParams aimP{};
    aimP.sequence = 2;
    aimP.poseParamCount = 1;
    aimP.poseParams[0] = -90.0f;
    scene::EvaluateSkeletonPose(skel, aimP, pose);
    CHECK(pose[1].pos.y == doctest::Approx(-5.0f).epsilon(1e-4f));

    aimP.poseParams[0] = 0.0f;
    scene::EvaluateSkeletonPose(skel, aimP, pose);
    CHECK(pose[1].pos.y == doctest::Approx(0.0f).epsilon(1e-4f));

    aimP.poseParams[0] = 90.0f;
    scene::EvaluateSkeletonPose(skel, aimP, pose);
    CHECK(pose[1].pos.y == doctest::Approx(5.0f).epsilon(1e-4f));

    // 4. Crossfade between idle (cycle=1.0 -> Z=10) and wave (cycle=1.0 -> Z=0, rot=+90 deg) at weight=0.5
    scene::AnimEvalParams xfade{};
    xfade.sequence = 1;
    xfade.cycle = 1.0f;
    xfade.prevSequence = 0;
    xfade.prevCycle = 0.5f; // root Z = 5.0
    xfade.blendWeight = 0.5f;
    scene::EvaluateSkeletonPose(skel, xfade, pose);
    CHECK(pose[0].pos.z == doctest::Approx(2.5f).epsilon(1e-3f));
    const float halfAngle = glm::angle(pose[1].rot);
    CHECK(halfAngle == doctest::Approx(glm::quarter_pi<float>()).epsilon(1e-3f));

    // 5. Additive delta autolayer (seq 4 = idle + delta_lift +4 Z on bone 1 only)
    scene::EvaluateSkeletonPose(skel, scene::AnimEvalParams{ 4, 0.5f, -1, 0.0f, 1.0f }, pose);
    CHECK(pose[0].pos.z == doctest::Approx(5.0f).epsilon(1e-4f));
    CHECK(pose[1].pos.z == doctest::Approx(4.0f).epsilon(1e-4f));

    // 6. Descending poseKeys (e.g. HL2 gesture_height [1.0..-1.0]) + zero-span paramStart==paramEnd fallback
    {
        auto descSkel = MakeSyntheticSkeleton();
        descSkel.sequences[2].poseKeys = { 1.0f, -1.0f, 0.0f };
        scene::AnimEvalParams dp{};
        dp.sequence = 2;
        dp.poseParamCount = 1;
        dp.poseParams[0] = 1.0f;
        scene::EvaluateSkeletonPose(descSkel, dp, pose);
        CHECK(pose[1].pos.y == doctest::Approx(-5.0f).epsilon(1e-4f));
        dp.poseParams[0] = 0.0f;
        scene::EvaluateSkeletonPose(descSkel, dp, pose);
        CHECK(pose[1].pos.y == doctest::Approx(0.0f).epsilon(1e-4f));
        dp.poseParams[0] = -1.0f;
        scene::EvaluateSkeletonPose(descSkel, dp, pose);
        CHECK(pose[1].pos.y == doctest::Approx(5.0f).epsilon(1e-4f));
    }

    // 7. Out-of-order parent bones (child index 0 -> parent index 1) in ComputeSkinMatrices
    {
        auto oooSkel = MakeSyntheticSkeleton();
        std::swap(oooSkel.bones[0], oooSkel.bones[1]);
        oooSkel.bones[0].parent = 1;  // child now at index 0, parent at index 1
        oooSkel.bones[1].parent = -1; // root now at index 1
        std::vector<scene::BonePose> oooPose = {
            { glm::vec3(10.0f, 0.0f, 0.0f), glm::quat(1.0f, 0.0f, 0.0f, 0.0f) }, // child
            { glm::vec3(0.0f, 0.0f, 7.0f), glm::quat(1.0f, 0.0f, 0.0f, 0.0f) },  // root shifted +7 Z
        };
        scene::ComputeSkinMatrices(oooSkel, oooPose, mats);
        REQUIRE(mats.size() == 2u);
        CHECK(mats[1].rows[2].w == doctest::Approx(7.0f).epsilon(1e-4f));
        CHECK(mats[0].rows[2].w == doctest::Approx(7.0f).epsilon(1e-4f)); // child inherits root's +7 Z
    }
}

TEST_CASE("M9: SimWorld prop_dynamic SetAnimation, crossfade, OnAnimationDone, and PoseParam") {
    const auto skel = MakeSyntheticSkeleton();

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
    world.Load(list);
    const std::array<formats::ParsedSkeleton, 1> skels = { skel };
    const std::array<sim::EntitySkeletonBinding, 1> bindings = {
        sim::EntitySkeletonBinding{ 0u, 0u, 0, false, false, 1.0f }
    };
    world.SetSkeletonData(skels, bindings);

    // Step 5 ticks (0.25s) on 1.0s looping idle -> cycle = 0.25
    for (int i = 0; i < 5; ++i) world.Step();
    sim::SimSnapshot snap{};
    world.WriteSnapshot(snap);
    REQUIRE(snap.anims.size() == 1u);
    CHECK(snap.anims[0].seq == 0);
    CHECK(snap.anims[0].currCycle == doctest::Approx(0.25f).epsilon(1e-3f));

    // Trigger SetAnimation "wave" (0.5s non-looping, fadeIn = 0.2s)
    world.DispatchInput("anim_prop", "SetAnimation", "wave");
    world.DispatchInput("anim_prop", "SetPoseParameter", "aim_yaw 45");
    world.Step(); // t+0.05s: blendWeight = 0.25, prevSeq = 0, seq = 1
    world.WriteSnapshot(snap);
    CHECK(snap.anims[0].seq == 1);
    CHECK(snap.anims[0].prevSeq == 0);
    CHECK(snap.anims[0].currBlendWeight == doctest::Approx(0.25f).epsilon(1e-3f));
    CHECK(snap.anims[0].currPoseParams[0] == doctest::Approx(45.0f).epsilon(1e-3f));

    // Step 10 more ticks (0.50s more) -> wave finishes, fires OnAnimationDone, returns to defaultSeq 0
    for (int i = 0; i < 10; ++i) world.Step();
    world.WriteSnapshot(snap);
    CHECK(snap.anims[0].seq == 0);

    const entt::entity counterEnt = world.FindEntity(1u);
    REQUIRE((counterEnt != entt::null));
    const auto& mc = world.Registry().get<sim::MathCounterComponent>(counterEnt);
    CHECK(mc.value == doctest::Approx(1.0f));
}

TEST_CASE("M9: SceneCache v3 round-trip preserves skeletons and skinned geometry") {
    scene::WorldScene src{};
    src.mapName = "test_skinned_cache";
    src.skeletons.push_back(MakeSyntheticSkeleton());
    scene::SkinnedVertex sv{};
    sv.position = glm::vec3(1.0f, 2.0f, 3.0f);
    sv.normal = glm::vec3(0.0f, 0.0f, 1.0f);
    sv.uv = glm::vec2(0.5f, 0.25f);
    sv.boneWeights = glm::vec4(0.75f, 0.25f, 0.0f, 0.0f);
    sv.boneIndices = { 0u, 1u, 0u, 0u };
    src.skinnedVertices = { sv, sv, sv };
    src.skinnedIndices = { 0u, 1u, 2u };
    src.skinnedPropCount = 1u;

    const auto tmpFile = std::filesystem::temp_directory_path() / "slw_test_m9_cache.slwcache";
    std::error_code ec;
    std::filesystem::remove(tmpFile, ec);

    auto saveRes = scene::SaveSceneCache(tmpFile, src, 0x123456789ABCDEF0ull);
    REQUIRE(saveRes.has_value());

    auto loadRes = scene::LoadSceneCache(tmpFile, 0x123456789ABCDEF0ull);
    std::filesystem::remove(tmpFile, ec);
    REQUIRE(loadRes.has_value());
    REQUIRE(loadRes->skeletons.size() == 1u);
    CHECK(loadRes->skeletons[0].bones.size() == 2u);
    CHECK(loadRes->skeletons[0].sequences.size() == 5u);
    CHECK(loadRes->skeletons[0].poseParams.size() == 1u);
    REQUIRE(loadRes->skinnedVertices.size() == 3u);
    CHECK(loadRes->skinnedVertices[0].boneWeights.x == doctest::Approx(0.75f));
    CHECK(loadRes->skinnedVertices[0].boneIndices[1] == 1u);
    CHECK(loadRes->skinnedIndices.size() == 3u);
    CHECK(loadRes->skinnedPropCount == 1u);
}

TEST_CASE("M9: Real HL2 models (.ani, $includemodel, pose params, skinning matrices)") {
    auto hl2Dir = vfs::FindHl2GameDir();
    if (!hl2Dir) return;

    vfs::FileSystem vfs;
    REQUIRE(vfs.MountGameDirectory(*hl2Dir).has_value());

    // 1. models/crow.mdl (external .ani + sectioned anim)
    {
        auto crow = formats::LoadModelSkeletonFromVfs(vfs, "models/crow.mdl", true);
        REQUIRE(crow.has_value());
        CHECK(crow->bones.size() == 22u);
        CHECK(!crow->animBlockFileName.empty());
        CHECK(crow->animBlockCount > 1u);
        const int32_t flySeq = crow->FindSequence("Fly01");
        REQUIRE(flySeq >= 0);

        std::vector<scene::SkinMatrix3x4> mats;
        scene::EvaluateSkeletonSkinMatrices(*crow, scene::AnimEvalParams{ flySeq, 0.35f, -1, 0.0f, 1.0f }, mats);
        REQUIRE(mats.size() == crow->bones.size());
        float maxDisp = 0.0f;
        for (const auto& m : mats) {
            for (int r = 0; r < 3; ++r) {
                CHECK(std::isfinite(m.rows[r].x));
                CHECK(std::isfinite(m.rows[r].y));
                CHECK(std::isfinite(m.rows[r].z));
                CHECK(std::isfinite(m.rows[r].w));
                maxDisp = std::max(maxDisp, std::abs(m.rows[r].w));
            }
        }
        CHECK(maxDisp > 0.1f); // Animated wings/bones actually move away from bind pose
    }

    // 2. models/humans/group01/male_07.mdl ($includemodel + 1400+ sequences + pose params)
    {
        auto male = formats::LoadModelSkeletonFromVfs(vfs, "models/humans/group01/male_07.mdl", true);
        REQUIRE(male.has_value());
        CHECK(male->bones.size() == 56u);
        CHECK(male->includedModelCount >= 3u);
        CHECK(male->sequences.size() > 1000u);
        const int32_t idleSeq = male->FindSequence("idle_subtle");
        REQUIRE(idleSeq >= 0);

        std::vector<scene::SkinMatrix3x4> mats;
        scene::EvaluateSkeletonSkinMatrices(*male, scene::AnimEvalParams{ idleSeq, 0.5f, -1, 0.0f, 1.0f }, mats);
        REQUIRE(mats.size() == male->bones.size());
        for (const auto& m : mats) {
            CHECK(std::isfinite(m.rows[0].x));
            CHECK(std::isfinite(m.rows[1].y));
            CHECK(std::isfinite(m.rows[2].z));
        }
    }

    // 3. models/gman.mdl (9x1 walk_all_Moderate blend grid driven by move_yaw)
    {
        auto gman = formats::LoadModelSkeletonFromVfs(vfs, "models/gman.mdl", true);
        REQUIRE(gman.has_value());
        const int32_t walkSeq = gman->FindSequence("walk_all_Moderate");
        const int32_t moveYaw = gman->FindPoseParam("move_yaw");
        REQUIRE(walkSeq >= 0);
        REQUIRE(moveYaw >= 0);

        scene::AnimEvalParams p0{};
        p0.sequence = walkSeq;
        p0.cycle = 0.25f;
        p0.poseParamCount = static_cast<uint32_t>(std::min<size_t>(gman->poseParams.size(), scene::kMaxPoseParams));
        p0.poseParams[static_cast<size_t>(moveYaw)] = 0.0f;

        scene::AnimEvalParams p1 = p0;
        p1.poseParams[static_cast<size_t>(moveYaw)] = 90.0f;

        std::vector<scene::BonePose> pose0, pose1;
        scene::EvaluateSkeletonPose(*gman, p0, pose0);
        scene::EvaluateSkeletonPose(*gman, p1, pose1);
        float maxDiff = 0.0f;
        for (size_t b = 0; b < pose0.size(); ++b) {
            maxDiff = std::max(maxDiff, glm::length(pose0[b].pos - pose1[b].pos));
        }
        CHECK(maxDiff > 0.05f); // move_yaw pose parameter visibly changes walk pose
    }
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

    auto res = packer.AddLightmap(19u, 1u, samples);
    REQUIRE(res.has_value());
    const auto atlas = packer.Finalize();
    const auto rect = packer.FinalRect(*res);
    REQUIRE(atlas.width >= 21u);

    for (size_t i = 0; i < samples.size(); ++i) {
        const size_t idx = (static_cast<size_t>(rect.y) * atlas.width + static_cast<size_t>(rect.x + i)) * 4u;
        const float r = formats::DecodeFloat16(atlas.rgba16fData[idx + 0u]);
        const float g = formats::DecodeFloat16(atlas.rgba16fData[idx + 1u]);
        const float b = formats::DecodeFloat16(atlas.rgba16fData[idx + 2u]);
        const float a = formats::DecodeFloat16(atlas.rgba16fData[idx + 3u]);
        CHECK(std::isfinite(r));
        CHECK(std::isfinite(g));
        CHECK(std::isfinite(b));
        CHECK(a == doctest::Approx(1.0f));
        if (i < 18u) {
            const glm::vec3 ref = formats::ColorRGBExp32ToLinear(samples[i]);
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
    auto makeMinimalVtf = [](uint16_t w, uint16_t h, formats::VtfImageFormat fmt, const std::vector<uint8_t>& raw) {
        std::vector<std::byte> buf(64u + raw.size(), std::byte{ 0 });
        std::memcpy(buf.data(), "VTF\0", 4);
        auto writeU32 = [&](size_t off, uint32_t v) { std::memcpy(buf.data() + off, &v, 4); };
        auto writeU16 = [&](size_t off, uint16_t v) { std::memcpy(buf.data() + off, &v, 2); };
        writeU32(4, 7u);  // major
        writeU32(8, 1u);  // minor (v7.1 = 64-byte header)
        writeU32(12, 64u); // headerSize
        writeU16(16, w);
        writeU16(18, h);
        writeU32(20, 0u); // flags
        writeU16(24, 1u); // frames
        writeU32(52, static_cast<uint32_t>(fmt));
        buf[56] = std::byte{ 1 }; // mipmapCount = 1
        writeU32(57, static_cast<uint32_t>(formats::VtfImageFormat::None));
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
        auto vtfBytes = makeMinimalVtf(19u, 1u, formats::VtfImageFormat::Bgra8888, raw);
        auto res = formats::ParseVtf(vtfBytes);
        REQUIRE(res.has_value());
        REQUIRE(res->pixelData.size() == 19u * 4u);
        for (uint32_t i = 0; i < 19u; ++i) {
            CHECK(std::to_integer<uint8_t>(res->pixelData[i * 4u + 0u]) == raw[i * 4u + 2u]);
            CHECK(std::to_integer<uint8_t>(res->pixelData[i * 4u + 1u]) == raw[i * 4u + 1u]);
            CHECK(std::to_integer<uint8_t>(res->pixelData[i * 4u + 2u]) == raw[i * 4u + 0u]);
            CHECK(std::to_integer<uint8_t>(res->pixelData[i * 4u + 3u]) == raw[i * 4u + 3u]);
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
        auto vtfBytes = makeMinimalVtf(19u, 1u, formats::VtfImageFormat::Bgr888, raw);
        auto res = formats::ParseVtf(vtfBytes);
        REQUIRE(res.has_value());
        REQUIRE(res->pixelData.size() == 19u * 4u);
        for (uint32_t i = 0; i < 19u; ++i) {
            CHECK(std::to_integer<uint8_t>(res->pixelData[i * 4u + 0u]) == raw[i * 3u + 2u]);
            CHECK(std::to_integer<uint8_t>(res->pixelData[i * 4u + 1u]) == raw[i * 3u + 1u]);
            CHECK(std::to_integer<uint8_t>(res->pixelData[i * 4u + 2u]) == raw[i * 3u + 0u]);
            CHECK(std::to_integer<uint8_t>(res->pixelData[i * 4u + 3u]) == 255u);
        }
    }
}
