#pragma once

#include "slw/formats/ani.hpp"

#include <glm/gtc/quaternion.hpp>
#include <glm/vec3.hpp>
#include <glm/vec4.hpp>

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace slw::scene {

inline constexpr uint32_t kMaxPoseParams = 8u;

// Local-space bone transform in TRS (position + unit rotation quaternion).
struct BonePose {
    glm::vec3 pos{ 0.0f };
    glm::quat rot{ 1.0f, 0.0f, 0.0f, 0.0f };
};

// Compact row-major 3x4 GPU skinning matrix (48 bytes = 3 x float4).
// Matches HLSL StructuredBuffer<float4> g_boneMatrices (3 consecutive float4s per bone).
struct SkinMatrix3x4 {
    std::array<glm::vec4, 3> rows{
        glm::vec4(1.0f, 0.0f, 0.0f, 0.0f),
        glm::vec4(0.0f, 1.0f, 0.0f, 0.0f),
        glm::vec4(0.0f, 0.0f, 1.0f, 0.0f),
    };
};
static_assert(sizeof(SkinMatrix3x4) == 48u);

// Parameters for evaluating an animated skeleton on the Render thread (from interpolated AnimState).
struct AnimEvalParams {
    int32_t sequence = 0;
    float cycle = 0.0f;        // Normalized [0, 1]
    int32_t prevSequence = -1; // Previous sequence for crossfade (<0 = disabled)
    float prevCycle = 0.0f;    // Normalized [0, 1] for prevSequence
    float blendWeight = 1.0f;  // 0 = 100% prevSequence, 1 = 100% sequence
    std::array<float, kMaxPoseParams> poseParams{};
    uint32_t poseParamCount = 0;
};

// Evaluates a single AnimClip at normalized cycle [0, 1] into outPose (resized to skel.bones.size()).
void SampleAnimClip(
    const formats::ParsedSkeleton& skel,
    int32_t animIdx,
    float cycle,
    std::vector<BonePose>& outPose);

// Evaluates a SequenceDesc (1D/2D pose-parameter blend grid + autolayers) into outPose.
void EvaluateSequencePose(
    const formats::ParsedSkeleton& skel,
    int32_t seqIdx,
    float cycle,
    std::span<const float> poseParams,
    std::vector<BonePose>& outPose,
    uint32_t depth = 0u);

// Evaluates full AnimEvalParams (with TRS slerp/nlerp crossfade between prevSequence and sequence).
void EvaluateSkeletonPose(
    const formats::ParsedSkeleton& skel,
    const AnimEvalParams& params,
    std::vector<BonePose>& outPose);

// Converts local BonePose[] into GPU-ready model-space skinning matrices (worldBone * poseToBone).
void ComputeSkinMatrices(
    const formats::ParsedSkeleton& skel,
    std::span<const BonePose> localPoses,
    std::vector<SkinMatrix3x4>& outMatrices);

// Convenience: evaluates pose and produces GPU skinning matrices in one call.
void EvaluateSkeletonSkinMatrices(
    const formats::ParsedSkeleton& skel,
    const AnimEvalParams& params,
    std::vector<SkinMatrix3x4>& outMatrices,
    std::vector<BonePose>* scratchPose = nullptr);

} // namespace slw::scene
