#pragma once

#include "slw/core/error.hpp"
#include "slw/vfs/vfs.hpp"

#include <glm/gtc/quaternion.hpp>
#include <glm/vec3.hpp>
#include <glm/vec4.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace slw::formats {

// Source Engine StudioMDL animation / sequence flags (studio.h)
inline constexpr uint32_t k_studio_looping = 0x0001u;
inline constexpr uint32_t k_studio_snap = 0x0002u;
inline constexpr uint32_t k_studio_delta = 0x0004u;
inline constexpr uint32_t k_studio_autoplay = 0x0008u;
inline constexpr uint32_t k_studio_post = 0x0010u;
inline constexpr uint32_t k_studio_all_zeros = 0x0020u;
inline constexpr uint32_t k_studio_frame_anim = 0x0040u;
inline constexpr uint32_t k_studio_cycle_pose = 0x0080u;
inline constexpr uint32_t k_studio_realtime = 0x0100u;
inline constexpr uint32_t k_studio_local = 0x0200u;
inline constexpr uint32_t k_studio_hidden = 0x0400u;
inline constexpr uint32_t k_studio_override = 0x0800u;
inline constexpr uint32_t k_studio_activity = 0x1000u;
inline constexpr uint32_t k_studio_event = 0x2000u;
inline constexpr uint32_t k_studio_world = 0x4000u;

// Auto-layer flags (mstudioautolayer_t::flags)
inline constexpr uint32_t k_studio_al_post = 0x0010u;
inline constexpr uint32_t k_studio_al_spline = 0x0040u;
inline constexpr uint32_t k_studio_al_x_fade = 0x0080u;
inline constexpr uint32_t k_studio_al_no_blend = 0x0200u;
inline constexpr uint32_t k_studio_al_local = 0x1000u;
inline constexpr uint32_t k_studio_al_pose = 0x4000u;

struct BoneDesc {
    std::string name;
    int32_t parent = -1;
    glm::vec3 pos{ 0.0f };
    glm::quat quat{ 1.0f, 0.0f, 0.0f, 0.0f };
    glm::vec3 rot{ 0.0f }; // RadianEuler (x, y, z) in radians
    glm::vec3 pos_scale{ 1.0f };
    glm::vec3 rot_scale{ 1.0f };
    // Row-major 3x4 inverse bind-pose matrix (poseToBone from mstudiobone_t).
    // Row 0 = (m00, m01, m02, m03), Row 1 = (m10..m13), Row 2 = (m20..m23).
    std::array<glm::vec4, 3> pose_to_bone{
        glm::vec4(1.0f, 0.0f, 0.0f, 0.0f),
        glm::vec4(0.0f, 1.0f, 0.0f, 0.0f),
        glm::vec4(0.0f, 0.0f, 1.0f, 0.0f),
    };
    uint32_t flags = 0;
};

struct PoseParamDesc {
    std::string name;
    uint32_t flags = 0;
    float start = 0.0f;
    float end = 1.0f;
    float loop = 0.0f;
};

struct BoneAnimTrack {
    uint16_t bone_index = 0;
    bool is_delta = false;
    // Size 0 = absent (use bone rest pos, or (0,0,0) if delta)
    // Size 1 = constant across all frames
    // Size num_frames = per-frame sampled positions
    std::vector<glm::vec3> positions;
    // Size 0 = absent (use bone rest quat, or identity if delta)
    // Size 1 = constant across all frames
    // Size num_frames = per-frame sampled unit quaternions
    std::vector<glm::quat> rotations;
};

struct AnimClip {
    std::string name;
    float fps = 30.0f;
    uint32_t flags = 0;
    uint32_t num_frames = 1;
    std::vector<BoneAnimTrack> tracks;

    [[nodiscard]] bool is_looping() const noexcept { return (flags & k_studio_looping) != 0u; }
    [[nodiscard]] bool is_delta() const noexcept { return (flags & k_studio_delta) != 0u; }
    [[nodiscard]] float duration_seconds() const noexcept {
        if (fps <= 1e-4f || num_frames <= 1u) return 0.0f;
        return static_cast<float>(num_frames - 1u) / fps;
    }
};

struct AutoLayerDesc {
    int32_t sequence_index = -1;
    int32_t pose_index = -1;
    uint32_t flags = 0;
    float start = 0.0f;
    float peak = 0.0f;
    float tail = 1.0f;
    float end = 1.0f;
};

struct SequenceDesc {
    std::string name;
    std::string activity_name;
    uint32_t flags = 0;
    int32_t activity = -1;
    int32_t act_weight = 0;
    glm::vec3 bb_min{ 0.0f };
    glm::vec3 bb_max{ 0.0f };
    std::array<int32_t, 2> group_size{ 1, 1 };
    std::array<int32_t, 2> param_index{ -1, -1 };
    std::array<float, 2> param_start{ 0.0f, 0.0f };
    std::array<float, 2> param_end{ 1.0f, 1.0f };
    float fade_in_time = 0.2f;
    float fade_out_time = 0.2f;
    int32_t cycle_pose_index = -1;
    std::vector<int32_t> anim_indices; // [y * group_size[0] + x] -> index in ParsedSkeleton::anims
    std::vector<float> bone_weights;   // Empty = all 1.0f; else size == bones.size()
    std::vector<float> pose_keys;      // Optional non-uniform keys [group_size[0] + group_size[1]]
    std::vector<AutoLayerDesc> auto_layers;
    std::string source_model; // Owning or $includemodel path

    [[nodiscard]] bool is_looping() const noexcept { return (flags & k_studio_looping) != 0u; }
    [[nodiscard]] bool is_delta() const noexcept { return (flags & k_studio_delta) != 0u; }
};

struct IncludeModelRef {
    std::string label;
    std::string path;
};

struct ParsedSkeleton {
    std::string model_path;
    int32_t version = 0;
    int32_t checksum = 0;
    std::string anim_block_file_name;

    std::vector<BoneDesc> bones;
    std::vector<PoseParamDesc> pose_params;
    std::vector<AnimClip> anims;
    std::vector<SequenceDesc> sequences;
    std::vector<IncludeModelRef> include_models;

    uint32_t local_anim_count = 0;
    uint32_t local_seq_count = 0;
    uint32_t included_model_count = 0;
    uint32_t anim_block_count = 0;
    uint32_t section_anim_count = 0;
    uint32_t frame_anim_count = 0;

    [[nodiscard]] int32_t find_bone(std::string_view name) const noexcept;
    [[nodiscard]] int32_t find_sequence(std::string_view name) const noexcept;
    [[nodiscard]] int32_t find_pose_param(std::string_view name) const noexcept;
    [[nodiscard]] float sequence_duration(int32_t seq_idx) const noexcept;
    [[nodiscard]] bool sequence_is_looping(int32_t seq_idx) const noexcept;
};

// Low-level Source 1 compressed math decoders (exposed for unit testing).
[[nodiscard]] float decode_float16(uint16_t h) noexcept;
[[nodiscard]] glm::quat decode_quaternion48(uint16_t x_bits, uint16_t y_bits, uint16_t zw_bits) noexcept;
[[nodiscard]] glm::quat decode_quaternion64(uint64_t bits) noexcept;
[[nodiscard]] glm::quat radian_euler_to_quat(const glm::vec3& rad) noexcept;

// Parses a single .mdl (and optional external .ani) into a ParsedSkeleton without loading $includemodel.
[[nodiscard]] Result<ParsedSkeleton> parse_model_skeleton(std::string_view model_path,
                                                          std::span<const std::byte> mdl_bytes,
                                                          std::span<const std::byte> ani_bytes = {});

// Loads .mdl, optional .ani, and recursively merges $includemodel sequences/anims with bone remapping.
[[nodiscard]] Result<ParsedSkeleton>
load_model_skeleton_from_vfs(const vfs::FileSystem& vfs, std::string_view model_path, bool load_include_models = true);

} // namespace slw::formats
