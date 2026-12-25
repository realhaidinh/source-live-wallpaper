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
inline constexpr uint32_t kStudioLooping   = 0x0001u;
inline constexpr uint32_t kStudioSnap      = 0x0002u;
inline constexpr uint32_t kStudioDelta     = 0x0004u;
inline constexpr uint32_t kStudioAutoplay  = 0x0008u;
inline constexpr uint32_t kStudioPost      = 0x0010u;
inline constexpr uint32_t kStudioAllZeros  = 0x0020u;
inline constexpr uint32_t kStudioFrameAnim = 0x0040u;
inline constexpr uint32_t kStudioCyclePose = 0x0080u;
inline constexpr uint32_t kStudioRealtime  = 0x0100u;
inline constexpr uint32_t kStudioLocal     = 0x0200u;
inline constexpr uint32_t kStudioHidden    = 0x0400u;
inline constexpr uint32_t kStudioOverride  = 0x0800u;
inline constexpr uint32_t kStudioActivity  = 0x1000u;
inline constexpr uint32_t kStudioEvent     = 0x2000u;
inline constexpr uint32_t kStudioWorld     = 0x4000u;

// Auto-layer flags (mstudioautolayer_t::flags)
inline constexpr uint32_t kStudioAlPost   = 0x0010u;
inline constexpr uint32_t kStudioAlSpline = 0x0040u;
inline constexpr uint32_t kStudioAlXFade  = 0x0080u;
inline constexpr uint32_t kStudioAlNoBlend = 0x0200u;
inline constexpr uint32_t kStudioAlLocal  = 0x1000u;
inline constexpr uint32_t kStudioAlPose   = 0x4000u;

struct BoneDesc {
    std::string name;
    int32_t parent = -1;
    glm::vec3 pos{ 0.0f };
    glm::quat quat{ 1.0f, 0.0f, 0.0f, 0.0f };
    glm::vec3 rot{ 0.0f };      // RadianEuler (x, y, z) in radians
    glm::vec3 posScale{ 1.0f };
    glm::vec3 rotScale{ 1.0f };
    // Row-major 3x4 inverse bind-pose matrix (poseToBone from mstudiobone_t).
    // Row 0 = (m00, m01, m02, m03), Row 1 = (m10..m13), Row 2 = (m20..m23).
    std::array<glm::vec4, 3> poseToBone{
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
    uint16_t boneIndex = 0;
    bool isDelta = false;
    // Size 0 = absent (use bone rest pos, or (0,0,0) if delta)
    // Size 1 = constant across all frames
    // Size numFrames = per-frame sampled positions
    std::vector<glm::vec3> positions;
    // Size 0 = absent (use bone rest quat, or identity if delta)
    // Size 1 = constant across all frames
    // Size numFrames = per-frame sampled unit quaternions
    std::vector<glm::quat> rotations;
};

struct AnimClip {
    std::string name;
    float fps = 30.0f;
    uint32_t flags = 0;
    uint32_t numFrames = 1;
    std::vector<BoneAnimTrack> tracks;

    [[nodiscard]] bool IsLooping() const noexcept { return (flags & kStudioLooping) != 0u; }
    [[nodiscard]] bool IsDelta() const noexcept { return (flags & kStudioDelta) != 0u; }
    [[nodiscard]] float DurationSeconds() const noexcept {
        if (fps <= 1e-4f || numFrames <= 1u) return 0.0f;
        return static_cast<float>(numFrames - 1u) / fps;
    }
};

struct AutoLayerDesc {
    int32_t sequenceIndex = -1;
    int32_t poseIndex = -1;
    uint32_t flags = 0;
    float start = 0.0f;
    float peak = 0.0f;
    float tail = 1.0f;
    float end = 1.0f;
};

struct SequenceDesc {
    std::string name;
    std::string activityName;
    uint32_t flags = 0;
    int32_t activity = -1;
    int32_t actWeight = 0;
    glm::vec3 bbMin{ 0.0f };
    glm::vec3 bbMax{ 0.0f };
    std::array<int32_t, 2> groupSize{ 1, 1 };
    std::array<int32_t, 2> paramIndex{ -1, -1 };
    std::array<float, 2> paramStart{ 0.0f, 0.0f };
    std::array<float, 2> paramEnd{ 1.0f, 1.0f };
    float fadeInTime = 0.2f;
    float fadeOutTime = 0.2f;
    int32_t cyclePoseIndex = -1;
    std::vector<int32_t> animIndices;   // [y * groupSize[0] + x] -> index in ParsedSkeleton::anims
    std::vector<float> boneWeights;     // Empty = all 1.0f; else size == bones.size()
    std::vector<float> poseKeys;        // Optional non-uniform keys [groupSize[0] + groupSize[1]]
    std::vector<AutoLayerDesc> autoLayers;
    std::string sourceModel;            // Owning or $includemodel path

    [[nodiscard]] bool IsLooping() const noexcept { return (flags & kStudioLooping) != 0u; }
    [[nodiscard]] bool IsDelta() const noexcept { return (flags & kStudioDelta) != 0u; }
};

struct IncludeModelRef {
    std::string label;
    std::string path;
};

struct ParsedSkeleton {
    std::string modelPath;
    int32_t version = 0;
    int32_t checksum = 0;
    std::string animBlockFileName;

    std::vector<BoneDesc> bones;
    std::vector<PoseParamDesc> poseParams;
    std::vector<AnimClip> anims;
    std::vector<SequenceDesc> sequences;
    std::vector<IncludeModelRef> includeModels;

    uint32_t localAnimCount = 0;
    uint32_t localSeqCount = 0;
    uint32_t includedModelCount = 0;
    uint32_t animBlockCount = 0;
    uint32_t sectionAnimCount = 0;
    uint32_t frameAnimCount = 0;

    [[nodiscard]] int32_t FindBone(std::string_view name) const noexcept;
    [[nodiscard]] int32_t FindSequence(std::string_view name) const noexcept;
    [[nodiscard]] int32_t FindPoseParam(std::string_view name) const noexcept;
    [[nodiscard]] float SequenceDuration(int32_t seqIdx) const noexcept;
    [[nodiscard]] bool SequenceIsLooping(int32_t seqIdx) const noexcept;
};

// Low-level Source 1 compressed math decoders (exposed for unit testing).
[[nodiscard]] float DecodeFloat16(uint16_t h) noexcept;
[[nodiscard]] glm::quat DecodeQuaternion48(uint16_t xBits, uint16_t yBits, uint16_t zwBits) noexcept;
[[nodiscard]] glm::quat DecodeQuaternion64(uint64_t bits) noexcept;
[[nodiscard]] glm::quat RadianEulerToQuat(const glm::vec3& rad) noexcept;

// Parses a single .mdl (and optional external .ani) into a ParsedSkeleton without loading $includemodel.
[[nodiscard]] Result<ParsedSkeleton> ParseModelSkeleton(
    std::string_view modelPath,
    std::span<const std::byte> mdlBytes,
    std::span<const std::byte> aniBytes = {});

// Loads .mdl, optional .ani, and recursively merges $includemodel sequences/anims with bone remapping.
[[nodiscard]] Result<ParsedSkeleton> LoadModelSkeletonFromVfs(
    const vfs::FileSystem& vfs,
    std::string_view modelPath,
    bool loadIncludeModels = true);

} // namespace slw::formats
