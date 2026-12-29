#pragma once

#include "slw/core/error.hpp"
#include "slw/core/hash.hpp"
#include "slw/vfs/vfs.hpp"

#include <glm/gtc/quaternion.hpp>
#include <glm/vec3.hpp>
#include <glm/vec4.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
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

// MDL animation event flags (mstudioevent_t::type)
inline constexpr int32_t k_ae_type_new_style = (1 << 10);

// FlatBoneTrack channel flags
inline constexpr uint8_t k_track_flag_delta = 1u << 0u;
inline constexpr uint8_t k_track_flag_const_pos = 1u << 1u;
inline constexpr uint8_t k_track_flag_anim_pos = 1u << 2u;
inline constexpr uint8_t k_track_flag_const_rot = 1u << 3u;
inline constexpr uint8_t k_track_flag_anim_rot = 1u << 4u;

// Smallest-3 quantized unit quaternion (8 bytes vs 16-byte glm::quat; 20-bit per component, < 1e-6 error).
// Layout: bits [61:60] = dropped largest-magnitude component index (0=x, 1=y, 2=z, 3=w),
//         bits [59:40], [39:20], [19:0] = remaining 3 components in [-1/sqrt(2), +1/sqrt(2)].
struct PackedQuat {
    uint64_t bits = 0u;
};
static_assert(sizeof(PackedQuat) == 8u);

[[nodiscard]] PackedQuat encode_packed_quat(const glm::quat& q) noexcept;
[[nodiscard]] glm::quat decode_packed_quat(PackedQuat pq) noexcept;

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

// Builder/temporary representation for constructing synthetic or intermediate bone tracks.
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

// Compact 12-byte POD track referencing flat contiguous arrays inside an AnimTrackBank.
struct FlatBoneTrack {
    uint16_t bone_index = 0; // Bone index in the owning AnimTrackBank (remapped via TrackBankBinding::bone_remap)
    uint8_t flags = 0;
    uint8_t _pad = 0;
    uint32_t pos_offset = 0; // Offset into AnimTrackBank::positions (1 key if const_pos, num_frames if anim_pos)
    uint32_t rot_offset = 0; // Offset into AnimTrackBank::rotations (1 key if const_rot, num_frames if anim_rot)

    [[nodiscard]] bool is_delta() const noexcept { return (flags & k_track_flag_delta) != 0u; }
    [[nodiscard]] bool has_const_pos() const noexcept { return (flags & k_track_flag_const_pos) != 0u; }
    [[nodiscard]] bool has_anim_pos() const noexcept { return (flags & k_track_flag_anim_pos) != 0u; }
    [[nodiscard]] bool has_const_rot() const noexcept { return (flags & k_track_flag_const_rot) != 0u; }
    [[nodiscard]] bool has_anim_rot() const noexcept { return (flags & k_track_flag_anim_rot) != 0u; }
};
static_assert(sizeof(FlatBoneTrack) == 12u);

// Immutable, shareable flat animation keyframe storage for a single .mdl/.ani source.
// Multiple skeletons including the same $includemodel share one AnimTrackBank via shared_ptr.
struct AnimTrackBank {
    std::string source_path;
    std::vector<FlatBoneTrack> tracks;
    std::vector<glm::vec3> positions;
    std::vector<PackedQuat> rotations;
};

struct TrackBankBinding {
    std::shared_ptr<const AnimTrackBank> bank;
    // Empty -> identity mapping (bank bone index == skeleton bone index).
    // Non-empty -> maps bank bone index -> skeleton bone index (-1 if unmapped).
    std::vector<int16_t> bone_remap;

    [[nodiscard]] int32_t map_bone(uint16_t bank_bone) const noexcept {
        if (bone_remap.empty()) return static_cast<int32_t>(bank_bone);
        return (bank_bone < bone_remap.size()) ? static_cast<int32_t>(bone_remap[bank_bone]) : -1;
    }
};

struct AnimClip {
    std::string name;
    float fps = 30.0f;
    uint32_t flags = 0;
    uint32_t num_frames = 1;
    uint32_t bank_index = 0;  // Index into ParsedSkeleton::track_banks
    uint32_t first_track = 0; // Offset into track_banks[bank_index].bank->tracks
    uint32_t track_count = 0; // Number of FlatBoneTrack entries for this clip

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

struct SequenceEvent {
    float cycle = 0.0f;
    int32_t event = 0;
    int32_t type = 0;
    std::string options;
    std::string event_name;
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
    std::vector<SequenceEvent> events;
    std::string source_model; // Owning or $includemodel path

    [[nodiscard]] bool is_looping() const noexcept { return (flags & k_studio_looping) != 0u; }
    [[nodiscard]] bool is_delta() const noexcept { return (flags & k_studio_delta) != 0u; }
};

inline constexpr size_t k_max_model_attachments = 256u;

struct AttachmentDesc {
    std::string name;
    int32_t bone = -1;
    glm::vec3 local_pos{ 0.0f };
    glm::quat local_rot{ 1.0f, 0.0f, 0.0f, 0.0f };
    bool world_align = false;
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
    std::vector<AttachmentDesc> attachments;
    std::vector<PoseParamDesc> pose_params;
    std::vector<TrackBankBinding> track_banks;
    std::vector<AnimClip> anims;
    std::vector<SequenceDesc> sequences;
    std::vector<IncludeModelRef> include_models;
    // Derived indices into sequences[] where (flags & k_studio_autoplay) != 0 && is_delta().
    // Populated by rebuild_autoplay_delta_cache() on load/merge/cache-read (not serialized in SLWC).
    std::vector<int32_t> autoplay_delta_sequences;
    bool autoplay_delta_cache_built = false;

    uint32_t local_anim_count = 0;
    uint32_t local_seq_count = 0;
    uint32_t included_model_count = 0;
    uint32_t anim_block_count = 0;
    uint32_t section_anim_count = 0;
    uint32_t frame_anim_count = 0;

    void rebuild_autoplay_delta_cache();

    [[nodiscard]] int32_t find_bone(std::string_view name) const noexcept;
    [[nodiscard]] int32_t find_attachment(std::string_view name) const noexcept;
    [[nodiscard]] int32_t find_sequence(std::string_view name) const noexcept;
    [[nodiscard]] int32_t find_pose_param(std::string_view name) const noexcept;
    [[nodiscard]] float sequence_duration(int32_t seq_idx) const noexcept;
    [[nodiscard]] bool sequence_is_looping(int32_t seq_idx) const noexcept;

    // Convenience helper to append a clip and its BoneAnimTracks into a dedicated local AnimTrackBank.
    int32_t add_local_clip(std::string name, float fps, uint32_t flags, uint32_t num_frames,
                           std::span<const BoneAnimTrack> tracks);
};

// Optional shared cache across multiple load_model_skeleton_from_vfs() calls during scene build
// so repeated $includemodel libraries (e.g. male_shared/male_ss/male_gestures/male_postures)
// are parsed once and share immutable AnimTrackBank storage.
struct SkeletonIncludeCache {
    std::unordered_map<std::string, std::shared_ptr<const ParsedSkeleton>, util::TransparentStringHash, std::equal_to<>>
        parsed_includes;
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
// Pass include_cache when loading multiple skeletons in a scene to deduplicate shared $includemodel banks.
[[nodiscard]] Result<ParsedSkeleton> load_model_skeleton_from_vfs(const vfs::FileSystem& vfs,
                                                                  std::string_view model_path,
                                                                  bool load_include_models = true,
                                                                  SkeletonIncludeCache* include_cache = nullptr);

// Normalizes and resolves a $includemodel path against the VFS using the same rules as load_model_skeleton_from_vfs.
[[nodiscard]] std::string resolve_include_model_path(const vfs::FileSystem& vfs, std::string_view include_path);

// Recursively merges root.include_models into root using include_cache (read-only when all referenced includes
// are already populated in include_cache, including nullptr entries for failed includes).
void merge_model_skeleton_includes(const vfs::FileSystem& vfs, ParsedSkeleton& root,
                                   SkeletonIncludeCache* include_cache = nullptr);

} // namespace slw::formats
