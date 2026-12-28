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

inline constexpr uint32_t k_max_pose_params = 16u;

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
    float cycle = 0.0f;         // Normalized [0, 1]
    int32_t prev_sequence = -1; // Previous sequence for crossfade (<0 = disabled)
    float prev_cycle = 0.0f;    // Normalized [0, 1] for prev_sequence
    float blend_weight = 1.0f;  // 0 = 100% prev_sequence, 1 = 100% sequence
    std::array<float, k_max_pose_params> pose_params{};
    uint32_t pose_param_count = 0;
};

// Reusable scratch buffers for allocation-free skeletal pose evaluation.
// Do not pass internal scratch buffers as out_pose or out_matrices.
struct SkeletonPoseScratch {
    static constexpr uint32_t k_max_autolayer_depth = 2u;
    static constexpr uint32_t k_max_depth = k_max_autolayer_depth + 1u; // depth 0 (base) + autolayer levels

    struct Level {
        std::vector<BonePose> row0_right;
        std::vector<BonePose> row1;
        std::vector<BonePose> row1_right;
        std::vector<BonePose> layer_pose;
    };

    std::vector<BonePose> pose;
    std::vector<BonePose> prev_pose;
    std::vector<BonePose> autoplay_pose;
    std::array<Level, k_max_depth> levels{};
    std::vector<SkinMatrix3x4> world_mats;
    std::vector<uint8_t> visit_state;

    void clear() noexcept {
        pose.clear();
        prev_pose.clear();
        autoplay_pose.clear();
        for (auto& lvl : levels) {
            lvl.row0_right.clear();
            lvl.row1.clear();
            lvl.row1_right.clear();
            lvl.layer_pose.clear();
        }
        world_mats.clear();
        visit_state.clear();
    }
};

// Evaluates a single AnimClip at normalized cycle [0, 1] into out_pose (resized to skel.bones.size()).
void sample_anim_clip(const formats::ParsedSkeleton& skel, int32_t anim_idx, float cycle,
                      std::vector<BonePose>& out_pose);

// Evaluates a SequenceDesc (1D/2D pose-parameter blend grid + autolayers) into out_pose.
void evaluate_sequence_pose(const formats::ParsedSkeleton& skel, int32_t seq_idx, float cycle,
                            std::span<const float> pose_params, std::vector<BonePose>& out_pose, uint32_t depth = 0u,
                            SkeletonPoseScratch* scratch = nullptr);

// Evaluates full AnimEvalParams (with TRS slerp/nlerp crossfade between prev_sequence and sequence).
void evaluate_skeleton_pose(const formats::ParsedSkeleton& skel, const AnimEvalParams& params,
                            std::vector<BonePose>& out_pose, SkeletonPoseScratch* scratch = nullptr);

// Converts local BonePose[] into GPU-ready model-space skinning matrices (world_bone * pose_to_bone).
void compute_skin_matrices(const formats::ParsedSkeleton& skel, std::span<const BonePose> local_poses,
                           std::vector<SkinMatrix3x4>& out_matrices, SkeletonPoseScratch* scratch = nullptr);

// Convenience: evaluates pose and produces GPU skinning matrices in one call.
void evaluate_skeleton_skin_matrices(const formats::ParsedSkeleton& skel, const AnimEvalParams& params,
                                     std::vector<SkinMatrix3x4>& out_matrices, SkeletonPoseScratch* scratch = nullptr);

// Deform cable rings around their bind centers; input and output remain in world space.
void compute_rope_skin_matrices(const formats::ParsedSkeleton& skel, std::span<const glm::vec3> points,
                                std::span<SkinMatrix3x4> matrices) noexcept;

} // namespace slw::scene
