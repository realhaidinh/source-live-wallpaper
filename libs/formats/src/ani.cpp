#include "slw/formats/ani.hpp"

#include "slw/core/log.hpp"

#include <glm/geometric.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <unordered_map>
#include <unordered_set>

namespace slw::formats {

namespace {

template <typename T>
T ReadLE(std::span<const std::byte> data, size_t offset) noexcept {
    T val{};
    std::memcpy(&val, data.data() + offset, sizeof(T));
    return val;
}

bool HasRange(std::span<const std::byte> data, size_t offset, size_t length) noexcept {
    return offset <= data.size() && length <= data.size() - offset;
}

bool HasArrayRange(std::span<const std::byte> data, size_t offset, size_t count, size_t stride) noexcept {
    if (offset > data.size() || stride == 0) return false;
    return count <= (data.size() - offset) / stride;
}

std::string ReadCStrBounded(std::span<const std::byte> data, size_t offset, size_t maxLen = 260) {
    if (offset >= data.size()) return {};
    const size_t avail = std::min(maxLen, data.size() - offset);
    const char* p = reinterpret_cast<const char*>(data.data() + offset);
    const size_t n = strnlen(p, avail);
    return std::string(p, n);
}

bool EqualsCI(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        unsigned char ca = static_cast<unsigned char>(a[i]);
        unsigned char cb = static_cast<unsigned char>(b[i]);
        if (ca >= 'A' && ca <= 'Z') ca = static_cast<unsigned char>(ca + 32);
        if (cb >= 'A' && cb <= 'Z') cb = static_cast<unsigned char>(cb + 32);
        if (ca != cb) return false;
    }
    return true;
}

std::string NormalizeModelPath(std::string_view path) {
    std::string out(path);
    std::replace(out.begin(), out.end(), '\\', '/');
    while (!out.empty() && out.front() == '/') out.erase(out.begin());
    for (char& c : out) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c + 32);
    }
    return out;
}

glm::vec3 DecodeVector48(std::span<const std::byte> data, size_t offset) noexcept {
    const uint16_t hx = ReadLE<uint16_t>(data, offset + 0);
    const uint16_t hy = ReadLE<uint16_t>(data, offset + 2);
    const uint16_t hz = ReadLE<uint16_t>(data, offset + 4);
    return glm::vec3(DecodeFloat16(hx), DecodeFloat16(hy), DecodeFloat16(hz));
}

// Evaluates a Source Engine RLE mstudioanimvalue_t stream at a given frame index.
int16_t EvalAnimValueRle(
    std::span<const std::byte> data,
    size_t startOffset,
    int32_t frame) noexcept {

    if (frame < 0 || !HasRange(data, startOffset, 2u)) return 0;

    size_t pos = startOffset;
    int32_t k = frame;
    constexpr uint32_t kMaxSteps = 16384u;

    for (uint32_t step = 0; step < kMaxSteps; ++step) {
        if (!HasRange(data, pos, 2u)) return 0;
        const uint8_t valid = std::to_integer<uint8_t>(data[pos + 0]);
        const uint8_t total = std::to_integer<uint8_t>(data[pos + 1]);
        if (total == 0u) return 0;

        if (k < static_cast<int32_t>(total)) {
            if (valid == 0u) return 0;
            const uint32_t sampleIdx = (k < static_cast<int32_t>(valid))
                ? static_cast<uint32_t>(k)
                : static_cast<uint32_t>(valid - 1u);
            const size_t valOff = pos + static_cast<size_t>(sampleIdx + 1u) * 2u;
            if (!HasRange(data, valOff, 2u)) return 0;
            return ReadLE<int16_t>(data, valOff);
        }

        k -= static_cast<int32_t>(total);
        const size_t advance = static_cast<size_t>(valid + 1u) * 2u;
        if (advance > data.size() - pos) return 0;
        pos += advance;
    }
    return 0;
}

// Legacy mstudioanim_t flags (studio.h)
constexpr uint8_t kAnimRawPos  = 0x01u;
constexpr uint8_t kAnimRawRot  = 0x02u;
constexpr uint8_t kAnimAnimPos = 0x04u;
constexpr uint8_t kAnimAnimRot = 0x08u;
constexpr uint8_t kAnimDelta   = 0x10u;
constexpr uint8_t kAnimRawRot2 = 0x20u;

// Decodes a legacy mstudioanim_t linked list for a frame range [frameOffset, frameOffset + localFrames).
// Appends/merges into perBoneTracks indexed by boneIndex.
void DecodeLegacyAnimSection(
    std::span<const std::byte> animData,
    size_t sectionOffset,
    const std::vector<BoneDesc>& bones,
    uint32_t totalFrames,
    uint32_t frameOffset,
    uint32_t localFrames,
    bool animIsDelta,
    std::vector<BoneAnimTrack>& perBoneTracks,
    std::vector<uint8_t>& boneTouched) {

    if (bones.empty() || localFrames == 0u || !HasRange(animData, sectionOffset, 4u)) {
        return;
    }

    size_t cursor = sectionOffset;
    const size_t maxNodes = bones.size() + 4u;

    for (size_t iter = 0; iter < maxNodes; ++iter) {
        if (!HasRange(animData, cursor, 4u)) break;
        const uint8_t boneIdx = std::to_integer<uint8_t>(animData[cursor + 0]);
        const uint8_t flags = std::to_integer<uint8_t>(animData[cursor + 1]);
        const int16_t nextOffset = ReadLE<int16_t>(animData, cursor + 2);

        if (boneIdx == 255u) break;

        if (boneIdx < bones.size()) {
            const BoneDesc& bone = bones[boneIdx];
            const bool isDelta = animIsDelta || ((flags & kAnimDelta) != 0u);
            BoneAnimTrack& track = perBoneTracks[boneIdx];
            track.boneIndex = boneIdx;
            track.isDelta = isDelta;
            boneTouched[boneIdx] = 1u;

            size_t payload = cursor + 4u;

            // 1. Rotation comes first in Source mstudioanim_t
            if ((flags & kAnimRawRot2) != 0u) {
                if (HasRange(animData, payload, 8u)) {
                    const glm::quat q = DecodeQuaternion64(ReadLE<uint64_t>(animData, payload));
                    if (totalFrames == localFrames && frameOffset == 0u && track.rotations.empty()) {
                        track.rotations.push_back(q);
                    } else {
                        if (track.rotations.size() < totalFrames) {
                            const glm::quat fill = isDelta ? glm::quat(1.0f, 0.0f, 0.0f, 0.0f) : bone.quat;
                            track.rotations.resize(totalFrames, fill);
                        }
                        for (uint32_t f = 0; f < localFrames && (frameOffset + f) < totalFrames; ++f) {
                            track.rotations[frameOffset + f] = q;
                        }
                    }
                    payload += 8u;
                }
            } else if ((flags & kAnimRawRot) != 0u) {
                if (HasRange(animData, payload, 6u)) {
                    const uint16_t x = ReadLE<uint16_t>(animData, payload + 0);
                    const uint16_t y = ReadLE<uint16_t>(animData, payload + 2);
                    const uint16_t zw = ReadLE<uint16_t>(animData, payload + 4);
                    const glm::quat q = DecodeQuaternion48(x, y, zw);
                    if (totalFrames == localFrames && frameOffset == 0u && track.rotations.empty()) {
                        track.rotations.push_back(q);
                    } else {
                        if (track.rotations.size() < totalFrames) {
                            const glm::quat fill = isDelta ? glm::quat(1.0f, 0.0f, 0.0f, 0.0f) : bone.quat;
                            track.rotations.resize(totalFrames, fill);
                        }
                        for (uint32_t f = 0; f < localFrames && (frameOffset + f) < totalFrames; ++f) {
                            track.rotations[frameOffset + f] = q;
                        }
                    }
                    payload += 6u;
                }
            } else if ((flags & kAnimAnimRot) != 0u) {
                if (HasRange(animData, payload, 6u)) {
                    const int16_t offX = ReadLE<int16_t>(animData, payload + 0);
                    const int16_t offY = ReadLE<int16_t>(animData, payload + 2);
                    const int16_t offZ = ReadLE<int16_t>(animData, payload + 4);
                    if (track.rotations.size() < totalFrames) {
                        const glm::quat fill = isDelta ? glm::quat(1.0f, 0.0f, 0.0f, 0.0f) : bone.quat;
                        track.rotations.resize(totalFrames, fill);
                    }
                    for (uint32_t f = 0; f < localFrames && (frameOffset + f) < totalFrames; ++f) {
                        glm::vec3 euler = isDelta ? glm::vec3(0.0f) : bone.rot;
                        if (offX > 0) {
                            euler.x += static_cast<float>(EvalAnimValueRle(animData, payload + static_cast<size_t>(offX), static_cast<int32_t>(f))) * bone.rotScale.x;
                        }
                        if (offY > 0) {
                            euler.y += static_cast<float>(EvalAnimValueRle(animData, payload + static_cast<size_t>(offY), static_cast<int32_t>(f))) * bone.rotScale.y;
                        }
                        if (offZ > 0) {
                            euler.z += static_cast<float>(EvalAnimValueRle(animData, payload + static_cast<size_t>(offZ), static_cast<int32_t>(f))) * bone.rotScale.z;
                        }
                        track.rotations[frameOffset + f] = RadianEulerToQuat(euler);
                    }
                    payload += 6u;
                }
            }

            // 2. Position comes second in Source mstudioanim_t
            if ((flags & kAnimRawPos) != 0u) {
                if (HasRange(animData, payload, 6u)) {
                    const glm::vec3 p = DecodeVector48(animData, payload);
                    if (totalFrames == localFrames && frameOffset == 0u && track.positions.empty()) {
                        track.positions.push_back(p);
                    } else {
                        if (track.positions.size() < totalFrames) {
                            const glm::vec3 fill = isDelta ? glm::vec3(0.0f) : bone.pos;
                            track.positions.resize(totalFrames, fill);
                        }
                        for (uint32_t f = 0; f < localFrames && (frameOffset + f) < totalFrames; ++f) {
                            track.positions[frameOffset + f] = p;
                        }
                    }
                    payload += 6u;
                }
            } else if ((flags & kAnimAnimPos) != 0u) {
                if (HasRange(animData, payload, 6u)) {
                    const int16_t offX = ReadLE<int16_t>(animData, payload + 0);
                    const int16_t offY = ReadLE<int16_t>(animData, payload + 2);
                    const int16_t offZ = ReadLE<int16_t>(animData, payload + 4);
                    if (track.positions.size() < totalFrames) {
                        const glm::vec3 fill = isDelta ? glm::vec3(0.0f) : bone.pos;
                        track.positions.resize(totalFrames, fill);
                    }
                    for (uint32_t f = 0; f < localFrames && (frameOffset + f) < totalFrames; ++f) {
                        glm::vec3 p = isDelta ? glm::vec3(0.0f) : bone.pos;
                        if (offX > 0) {
                            p.x += static_cast<float>(EvalAnimValueRle(animData, payload + static_cast<size_t>(offX), static_cast<int32_t>(f))) * bone.posScale.x;
                        }
                        if (offY > 0) {
                            p.y += static_cast<float>(EvalAnimValueRle(animData, payload + static_cast<size_t>(offY), static_cast<int32_t>(f))) * bone.posScale.y;
                        }
                        if (offZ > 0) {
                            p.z += static_cast<float>(EvalAnimValueRle(animData, payload + static_cast<size_t>(offZ), static_cast<int32_t>(f))) * bone.posScale.z;
                        }
                        track.positions[frameOffset + f] = p;
                    }
                    payload += 6u;
                }
            }
        }

        if (nextOffset <= 0) break;
        const size_t nextPos = cursor + static_cast<size_t>(nextOffset);
        if (nextPos <= cursor || nextPos >= animData.size()) break;
        cursor = nextPos;
    }
}

// Decodes STUDIO_FRAMEANIM (mstudio_frame_anim_t) used in some Source v48+ models.
void DecodeFrameAnimSection(
    std::span<const std::byte> animData,
    size_t sectionOffset,
    const std::vector<BoneDesc>& bones,
    uint32_t totalFrames,
    uint32_t frameOffset,
    uint32_t localFrames,
    bool animIsDelta,
    std::vector<BoneAnimTrack>& perBoneTracks,
    std::vector<uint8_t>& boneTouched) {

    constexpr size_t kFrameAnimHeaderSize = 20;
    if (bones.empty() || localFrames == 0u ||
        !HasRange(animData, sectionOffset, kFrameAnimHeaderSize + bones.size())) {
        return;
    }

    const int32_t constantsOff = ReadLE<int32_t>(animData, sectionOffset + 0);
    const int32_t frameOff = ReadLE<int32_t>(animData, sectionOffset + 4);
    const int32_t frameLen = ReadLE<int32_t>(animData, sectionOffset + 8);
    if (frameLen < 0) return;

    const size_t flagsBase = sectionOffset + kFrameAnimHeaderSize;

    constexpr uint8_t kFrameAnimPos     = 0x01u; // STUDIO_FRAME_RAWPOS: per-frame Vector48
    constexpr uint8_t kFrameAnimRot     = 0x02u; // STUDIO_FRAME_RAWROT: per-frame Quaternion48
    constexpr uint8_t kFrameConstPos    = 0x04u; // STUDIO_FRAME_CONST_POS: constant Vector48
    constexpr uint8_t kFrameConstRot    = 0x08u; // STUDIO_FRAME_CONST_ROT: constant Quaternion48
    constexpr uint8_t kFrameFullAnimPos = 0x10u; // STUDIO_FRAME_FULLANIMPOS: per-frame Vector (12 bytes)
    constexpr uint8_t kFrameConstPos2   = 0x20u; // STUDIO_FRAME_CONST_POS2: constant Vector (12 bytes)
    constexpr uint8_t kFrameConstRot2   = 0x40u; // STUDIO_FRAME_CONST_ROT2: constant Quaternion64 (8 bytes)
    constexpr uint8_t kFrameAnimRot2    = 0x80u; // STUDIO_FRAME_ANIM_ROT2: per-frame Quaternion64 (8 bytes)

    // 1. Constants block
    if (constantsOff > 0) {
        size_t cPos = sectionOffset + static_cast<size_t>(constantsOff);
        for (size_t b = 0; b < bones.size(); ++b) {
            const uint8_t bf = std::to_integer<uint8_t>(animData[flagsBase + b]);
            BoneAnimTrack& track = perBoneTracks[b];
            if ((bf & (kFrameConstRot | kFrameConstRot2)) != 0u) {
                glm::quat q(1.0f, 0.0f, 0.0f, 0.0f);
                if ((bf & kFrameConstRot2) != 0u && HasRange(animData, cPos, 8u)) {
                    q = DecodeQuaternion64(ReadLE<uint64_t>(animData, cPos));
                    cPos += 8u;
                } else if ((bf & kFrameConstRot) != 0u && HasRange(animData, cPos, 6u)) {
                    q = DecodeQuaternion48(
                        ReadLE<uint16_t>(animData, cPos + 0),
                        ReadLE<uint16_t>(animData, cPos + 2),
                        ReadLE<uint16_t>(animData, cPos + 4));
                    cPos += 6u;
                }
                track.boneIndex = static_cast<uint16_t>(b);
                track.isDelta = animIsDelta;
                boneTouched[b] = 1u;
                if (totalFrames == localFrames && frameOffset == 0u && track.rotations.empty()) {
                    track.rotations.push_back(q);
                } else {
                    if (track.rotations.size() < totalFrames) {
                        track.rotations.resize(totalFrames, animIsDelta ? glm::quat(1.0f, 0.0f, 0.0f, 0.0f) : bones[b].quat);
                    }
                    for (uint32_t f = 0; f < localFrames && (frameOffset + f) < totalFrames; ++f) {
                        track.rotations[frameOffset + f] = q;
                    }
                }
            }
            if ((bf & (kFrameConstPos | kFrameConstPos2)) != 0u) {
                glm::vec3 p(0.0f);
                if ((bf & kFrameConstPos2) != 0u && HasRange(animData, cPos, 12u)) {
                    p = glm::vec3(
                        ReadLE<float>(animData, cPos + 0),
                        ReadLE<float>(animData, cPos + 4),
                        ReadLE<float>(animData, cPos + 8));
                    cPos += 12u;
                } else if ((bf & kFrameConstPos) != 0u && HasRange(animData, cPos, 6u)) {
                    p = DecodeVector48(animData, cPos);
                    cPos += 6u;
                }
                track.boneIndex = static_cast<uint16_t>(b);
                track.isDelta = animIsDelta;
                boneTouched[b] = 1u;
                if (totalFrames == localFrames && frameOffset == 0u && track.positions.empty()) {
                    track.positions.push_back(p);
                } else {
                    if (track.positions.size() < totalFrames) {
                        track.positions.resize(totalFrames, animIsDelta ? glm::vec3(0.0f) : bones[b].pos);
                    }
                    for (uint32_t f = 0; f < localFrames && (frameOffset + f) < totalFrames; ++f) {
                        track.positions[frameOffset + f] = p;
                    }
                }
            }
        }
    }

    // 2. Per-frame block
    if (frameOff > 0 && frameLen > 0) {
        for (uint32_t f = 0; f < localFrames && (frameOffset + f) < totalFrames; ++f) {
            size_t fPos = sectionOffset + static_cast<size_t>(frameOff) + static_cast<size_t>(f) * static_cast<size_t>(frameLen);
            if (!HasRange(animData, fPos, static_cast<size_t>(frameLen))) break;
            for (size_t b = 0; b < bones.size(); ++b) {
                const uint8_t bf = std::to_integer<uint8_t>(animData[flagsBase + b]);
                BoneAnimTrack& track = perBoneTracks[b];
                if ((bf & (kFrameAnimRot | kFrameAnimRot2)) != 0u) {
                    glm::quat q(1.0f, 0.0f, 0.0f, 0.0f);
                    if ((bf & kFrameAnimRot2) != 0u && HasRange(animData, fPos, 8u)) {
                        q = DecodeQuaternion64(ReadLE<uint64_t>(animData, fPos));
                        fPos += 8u;
                    } else if ((bf & kFrameAnimRot) != 0u && HasRange(animData, fPos, 6u)) {
                        q = DecodeQuaternion48(
                            ReadLE<uint16_t>(animData, fPos + 0),
                            ReadLE<uint16_t>(animData, fPos + 2),
                            ReadLE<uint16_t>(animData, fPos + 4));
                        fPos += 6u;
                    }
                    track.boneIndex = static_cast<uint16_t>(b);
                    track.isDelta = animIsDelta;
                    boneTouched[b] = 1u;
                    if (track.rotations.size() < totalFrames) {
                        track.rotations.resize(totalFrames, animIsDelta ? glm::quat(1.0f, 0.0f, 0.0f, 0.0f) : bones[b].quat);
                    }
                    track.rotations[frameOffset + f] = q;
                }
                if ((bf & (kFrameAnimPos | kFrameFullAnimPos)) != 0u) {
                    glm::vec3 p(0.0f);
                    if ((bf & kFrameFullAnimPos) != 0u && HasRange(animData, fPos, 12u)) {
                        p = glm::vec3(
                            ReadLE<float>(animData, fPos + 0),
                            ReadLE<float>(animData, fPos + 4),
                            ReadLE<float>(animData, fPos + 8));
                        fPos += 12u;
                    } else if ((bf & kFrameAnimPos) != 0u && HasRange(animData, fPos, 6u)) {
                        p = DecodeVector48(animData, fPos);
                        fPos += 6u;
                    }
                    track.boneIndex = static_cast<uint16_t>(b);
                    track.isDelta = animIsDelta;
                    boneTouched[b] = 1u;
                    if (track.positions.size() < totalFrames) {
                        track.positions.resize(totalFrames, animIsDelta ? glm::vec3(0.0f) : bones[b].pos);
                    }
                    track.positions[frameOffset + f] = p;
                }
            }
        }
    }
}

// Merges an included model's poseParams, anims, and sequences into dst, remapping bone indices by name.
void MergeIncludedSkeleton(ParsedSkeleton& dst, const ParsedSkeleton& src) {
    // 1. Build src bone -> dst bone map by case-insensitive bone name.
    std::vector<int32_t> boneMap(src.bones.size(), -1);
    for (size_t sb = 0; sb < src.bones.size(); ++sb) {
        boneMap[sb] = dst.FindBone(src.bones[sb].name);
    }

    // 2. Merge pose parameters (deduplicate by name).
    std::vector<int32_t> poseMap(src.poseParams.size(), -1);
    for (size_t sp = 0; sp < src.poseParams.size(); ++sp) {
        const int32_t existing = dst.FindPoseParam(src.poseParams[sp].name);
        if (existing >= 0) {
            poseMap[sp] = existing;
        } else {
            poseMap[sp] = static_cast<int32_t>(dst.poseParams.size());
            dst.poseParams.push_back(src.poseParams[sp]);
        }
    }

    // 3. Append remapped AnimClips.
    const int32_t animBase = static_cast<int32_t>(dst.anims.size());
    dst.anims.reserve(dst.anims.size() + src.anims.size());
    for (const AnimClip& sc : src.anims) {
        AnimClip dc{};
        dc.name = sc.name;
        dc.fps = sc.fps;
        dc.flags = sc.flags;
        dc.numFrames = sc.numFrames;
        dc.tracks.reserve(sc.tracks.size());
        for (const BoneAnimTrack& st : sc.tracks) {
            if (st.boneIndex >= boneMap.size()) continue;
            const int32_t dstBone = boneMap[st.boneIndex];
            if (dstBone < 0) continue;
            BoneAnimTrack dt = st;
            dt.boneIndex = static_cast<uint16_t>(dstBone);
            dc.tracks.push_back(std::move(dt));
        }
        dst.anims.push_back(std::move(dc));
    }

    // 4. Append remapped SequenceDescs (skip duplicates already defined locally or earlier).
    const int32_t seqBase = static_cast<int32_t>(dst.sequences.size());
    std::vector<int32_t> seqMap(src.sequences.size(), -1);

    for (size_t ss = 0; ss < src.sequences.size(); ++ss) {
        const SequenceDesc& sSeq = src.sequences[ss];
        const int32_t existing = dst.FindSequence(sSeq.name);
        if (existing >= 0) {
            seqMap[ss] = existing;
            continue;
        }

        SequenceDesc dSeq = sSeq;
        dSeq.sourceModel = sSeq.sourceModel.empty() ? src.modelPath : sSeq.sourceModel;
        for (int32_t& aIdx : dSeq.animIndices) {
            if (aIdx >= 0 && static_cast<size_t>(aIdx) < src.anims.size()) {
                aIdx = animBase + aIdx;
            } else {
                aIdx = -1;
            }
        }
        for (int32_t& pIdx : dSeq.paramIndex) {
            if (pIdx >= 0 && static_cast<size_t>(pIdx) < poseMap.size()) {
                pIdx = poseMap[static_cast<size_t>(pIdx)];
            } else {
                pIdx = -1;
            }
        }
        if (dSeq.cyclePoseIndex >= 0 && static_cast<size_t>(dSeq.cyclePoseIndex) < poseMap.size()) {
            dSeq.cyclePoseIndex = poseMap[static_cast<size_t>(dSeq.cyclePoseIndex)];
        } else {
            dSeq.cyclePoseIndex = -1;
        }

        if (!sSeq.boneWeights.empty()) {
            dSeq.boneWeights.assign(dst.bones.size(), 0.0f);
            for (size_t sb = 0; sb < sSeq.boneWeights.size() && sb < boneMap.size(); ++sb) {
                const int32_t db = boneMap[sb];
                if (db >= 0 && static_cast<size_t>(db) < dSeq.boneWeights.size()) {
                    dSeq.boneWeights[static_cast<size_t>(db)] = sSeq.boneWeights[sb];
                }
            }
        }

        seqMap[ss] = static_cast<int32_t>(dst.sequences.size());
        dst.sequences.push_back(std::move(dSeq));
    }

    // 5. Patch autolayer sequence/pose indices on the newly appended sequences.
    for (size_t ds = static_cast<size_t>(seqBase); ds < dst.sequences.size(); ++ds) {
        for (AutoLayerDesc& al : dst.sequences[ds].autoLayers) {
            if (al.sequenceIndex >= 0 && static_cast<size_t>(al.sequenceIndex) < seqMap.size()) {
                al.sequenceIndex = seqMap[static_cast<size_t>(al.sequenceIndex)];
            } else {
                al.sequenceIndex = -1;
            }
            if (al.poseIndex >= 0 && static_cast<size_t>(al.poseIndex) < poseMap.size()) {
                al.poseIndex = poseMap[static_cast<size_t>(al.poseIndex)];
            } else {
                al.poseIndex = -1;
            }
        }
    }

    dst.includedModelCount += 1u;
}

} // namespace

float DecodeFloat16(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16u;
    const uint32_t exp = (h >> 10u) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;

    uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            // Subnormal IEEE-754 binary16 -> binary32
            uint32_t m = mant;
            uint32_t e = 127u - 14u;
            while ((m & 0x0400u) == 0u) {
                m <<= 1u;
                --e;
            }
            m &= 0x03FFu;
            bits = sign | (e << 23u) | (m << 13u);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13u);
    } else {
        bits = sign | ((exp + (127u - 15u)) << 23u) | (mant << 13u);
    }

    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
}

glm::quat DecodeQuaternion48(uint16_t xBits, uint16_t yBits, uint16_t zwBits) noexcept {
    const float x = (static_cast<float>(xBits) - 32768.0f) * (1.0f / 32768.5f);
    const float y = (static_cast<float>(yBits) - 32768.0f) * (1.0f / 32768.5f);
    const uint16_t zBits = zwBits & 0x7FFFu;
    const bool wNeg = (zwBits & 0x8000u) != 0u;
    const float z = (static_cast<float>(zBits) - 16384.0f) * (1.0f / 16384.5f);
    const float wSq = std::max(0.0f, 1.0f - x * x - y * y - z * z);
    const float w = wNeg ? -std::sqrt(wSq) : std::sqrt(wSq);
    glm::quat q(w, x, y, z);
    const float len = glm::length(q);
    return (len > 1e-6f) ? (q / len) : glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
}

glm::quat DecodeQuaternion64(uint64_t bits) noexcept {
    const uint32_t xBits = static_cast<uint32_t>(bits & 0x1FFFFFu);
    const uint32_t yBits = static_cast<uint32_t>((bits >> 21u) & 0x1FFFFFu);
    const uint32_t zBits = static_cast<uint32_t>((bits >> 42u) & 0x1FFFFFu);
    const bool wNeg = ((bits >> 63u) & 1u) != 0u;

    constexpr float kInvScale = 1.0f / 1048576.5f;
    const float x = (static_cast<float>(xBits) - 1048576.0f) * kInvScale;
    const float y = (static_cast<float>(yBits) - 1048576.0f) * kInvScale;
    const float z = (static_cast<float>(zBits) - 1048576.0f) * kInvScale;
    const float wSq = std::max(0.0f, 1.0f - x * x - y * y - z * z);
    const float w = wNeg ? -std::sqrt(wSq) : std::sqrt(wSq);
    glm::quat q(w, x, y, z);
    const float len = glm::length(q);
    return (len > 1e-6f) ? (q / len) : glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
}

glm::quat RadianEulerToQuat(const glm::vec3& rad) noexcept {
    // Source Engine AngleQuaternion(RadianEuler): q = Rz(z) * Ry(y) * Rx(x)
    const float sr = std::sin(rad.x * 0.5f);
    const float cr = std::cos(rad.x * 0.5f);
    const float sp = std::sin(rad.y * 0.5f);
    const float cp = std::cos(rad.y * 0.5f);
    const float sy = std::sin(rad.z * 0.5f);
    const float cy = std::cos(rad.z * 0.5f);

    const float x = sr * cp * cy - cr * sp * sy;
    const float y = cr * sp * cy + sr * cp * sy;
    const float z = cr * cp * sy - sr * sp * cy;
    const float w = cr * cp * cy + sr * sp * sy;
    glm::quat q(w, x, y, z);
    const float len = glm::length(q);
    return (len > 1e-6f) ? (q / len) : glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
}

int32_t ParsedSkeleton::FindBone(std::string_view name) const noexcept {
    for (size_t i = 0; i < bones.size(); ++i) {
        if (EqualsCI(bones[i].name, name)) return static_cast<int32_t>(i);
    }
    return -1;
}

int32_t ParsedSkeleton::FindSequence(std::string_view name) const noexcept {
    for (size_t i = 0; i < sequences.size(); ++i) {
        if (EqualsCI(sequences[i].name, name)) return static_cast<int32_t>(i);
    }
    return -1;
}

int32_t ParsedSkeleton::FindPoseParam(std::string_view name) const noexcept {
    for (size_t i = 0; i < poseParams.size(); ++i) {
        if (EqualsCI(poseParams[i].name, name)) return static_cast<int32_t>(i);
    }
    return -1;
}

float ParsedSkeleton::SequenceDuration(int32_t seqIdx) const noexcept {
    if (seqIdx < 0 || static_cast<size_t>(seqIdx) >= sequences.size()) return 0.0f;
    const auto& seq = sequences[static_cast<size_t>(seqIdx)];
    for (int32_t aIdx : seq.animIndices) {
        if (aIdx >= 0 && static_cast<size_t>(aIdx) < anims.size()) {
            const float d = anims[static_cast<size_t>(aIdx)].DurationSeconds();
            if (d > 0.0f) return d;
        }
    }
    return 0.0f;
}

bool ParsedSkeleton::SequenceIsLooping(int32_t seqIdx) const noexcept {
    if (seqIdx < 0 || static_cast<size_t>(seqIdx) >= sequences.size()) return false;
    const auto& seq = sequences[static_cast<size_t>(seqIdx)];
    if (seq.IsLooping()) return true;
    for (int32_t aIdx : seq.animIndices) {
        if (aIdx >= 0 && static_cast<size_t>(aIdx) < anims.size()) {
            if (anims[static_cast<size_t>(aIdx)].IsLooping()) return true;
        }
    }
    return false;
}

Result<ParsedSkeleton> ParseModelSkeleton(
    std::string_view modelPath,
    std::span<const std::byte> mdlBytes,
    std::span<const std::byte> aniBytes) {

    constexpr size_t kMdlHeaderSize = 368;
    constexpr size_t kMdlBoneSize = 216;
    constexpr size_t kMdlPoseParamSize = 20;
    constexpr size_t kMdlAnimDescSize = 100;
    constexpr size_t kMdlSeqDescSize = 212;
    constexpr size_t kMdlAutoLayerSize = 24;
    constexpr size_t kMdlIncludeModelSize = 8;
    constexpr size_t kMdlAnimBlockSize = 8;
    constexpr size_t kMdlAnimSectionSize = 8;

    if (!HasRange(mdlBytes, 0, kMdlHeaderSize)) {
        return MakeError(ErrorCode::OutOfBounds, "MDL buffer smaller than studiohdr_t ({} bytes)", mdlBytes.size());
    }
    if (std::memcmp(mdlBytes.data(), "IDST", 4) != 0) {
        return MakeError(ErrorCode::InvalidFormat, "Invalid MDL magic (expected IDST)");
    }

    ParsedSkeleton out{};
    out.modelPath = std::string(modelPath);
    out.version = ReadLE<int32_t>(mdlBytes, 4);
    if (out.version < 44 || out.version > 49) {
        return MakeError(ErrorCode::UnsupportedFeature, "Unsupported MDL version {}", out.version);
    }
    out.checksum = ReadLE<int32_t>(mdlBytes, 8);

    // 1. Bones
    const int32_t numBones = ReadLE<int32_t>(mdlBytes, 156);
    const int32_t boneIndex = ReadLE<int32_t>(mdlBytes, 160);
    if (numBones < 0 || numBones > 512 || boneIndex < 0 ||
        (numBones > 0 && !HasArrayRange(mdlBytes, static_cast<size_t>(boneIndex), static_cast<size_t>(numBones), kMdlBoneSize))) {
        return MakeError(ErrorCode::OutOfBounds, "MDL bone table out of bounds (numBones={})", numBones);
    }
    out.bones.reserve(static_cast<size_t>(numBones));
    for (int32_t b = 0; b < numBones; ++b) {
        const size_t bo = static_cast<size_t>(boneIndex) + static_cast<size_t>(b) * kMdlBoneSize;
        BoneDesc bd{};
        const int32_t nameOff = ReadLE<int32_t>(mdlBytes, bo + 0);
        const int64_t absName = static_cast<int64_t>(bo) + nameOff;
        if (absName >= 0 && static_cast<size_t>(absName) < mdlBytes.size()) {
            bd.name = ReadCStrBounded(mdlBytes, static_cast<size_t>(absName));
        }
        bd.parent = ReadLE<int32_t>(mdlBytes, bo + 4);
        if (bd.parent >= numBones) bd.parent = -1;

        bd.pos = glm::vec3(
            ReadLE<float>(mdlBytes, bo + 32),
            ReadLE<float>(mdlBytes, bo + 36),
            ReadLE<float>(mdlBytes, bo + 40));
        // Source Quaternion is (x, y, z, w); glm::quat ctor is (w, x, y, z)
        const float qx = ReadLE<float>(mdlBytes, bo + 44);
        const float qy = ReadLE<float>(mdlBytes, bo + 48);
        const float qz = ReadLE<float>(mdlBytes, bo + 52);
        const float qw = ReadLE<float>(mdlBytes, bo + 56);
        glm::quat q(qw, qx, qy, qz);
        const float qLen = glm::length(q);
        bd.quat = (qLen > 1e-6f) ? (q / qLen) : glm::quat(1.0f, 0.0f, 0.0f, 0.0f);

        bd.rot = glm::vec3(
            ReadLE<float>(mdlBytes, bo + 60),
            ReadLE<float>(mdlBytes, bo + 64),
            ReadLE<float>(mdlBytes, bo + 68));
        bd.posScale = glm::vec3(
            ReadLE<float>(mdlBytes, bo + 72),
            ReadLE<float>(mdlBytes, bo + 76),
            ReadLE<float>(mdlBytes, bo + 80));
        bd.rotScale = glm::vec3(
            ReadLE<float>(mdlBytes, bo + 84),
            ReadLE<float>(mdlBytes, bo + 88),
            ReadLE<float>(mdlBytes, bo + 92));

        for (int row = 0; row < 3; ++row) {
            const size_t ro = bo + 96u + static_cast<size_t>(row) * 16u;
            bd.poseToBone[static_cast<size_t>(row)] = glm::vec4(
                ReadLE<float>(mdlBytes, ro + 0),
                ReadLE<float>(mdlBytes, ro + 4),
                ReadLE<float>(mdlBytes, ro + 8),
                ReadLE<float>(mdlBytes, ro + 12));
        }
        bd.flags = ReadLE<uint32_t>(mdlBytes, bo + 160);
        out.bones.push_back(std::move(bd));
    }

    // 2. Pose Parameters
    const int32_t numPoseParams = ReadLE<int32_t>(mdlBytes, 300);
    const int32_t poseParamIndex = ReadLE<int32_t>(mdlBytes, 304);
    if (numPoseParams > 0 && poseParamIndex >= 0 &&
        HasArrayRange(mdlBytes, static_cast<size_t>(poseParamIndex), static_cast<size_t>(numPoseParams), kMdlPoseParamSize)) {
        out.poseParams.reserve(static_cast<size_t>(numPoseParams));
        for (int32_t p = 0; p < numPoseParams; ++p) {
            const size_t po = static_cast<size_t>(poseParamIndex) + static_cast<size_t>(p) * kMdlPoseParamSize;
            PoseParamDesc pp{};
            const int32_t nameOff = ReadLE<int32_t>(mdlBytes, po + 0);
            const int64_t absName = static_cast<int64_t>(po) + nameOff;
            if (absName >= 0 && static_cast<size_t>(absName) < mdlBytes.size()) {
                pp.name = ReadCStrBounded(mdlBytes, static_cast<size_t>(absName));
            }
            pp.flags = ReadLE<uint32_t>(mdlBytes, po + 4);
            pp.start = ReadLE<float>(mdlBytes, po + 8);
            pp.end = ReadLE<float>(mdlBytes, po + 12);
            pp.loop = ReadLE<float>(mdlBytes, po + 16);
            out.poseParams.push_back(std::move(pp));
        }
    }

    // 3. $includemodel references
    const int32_t numIncludeModels = ReadLE<int32_t>(mdlBytes, 336);
    const int32_t includeModelIndex = ReadLE<int32_t>(mdlBytes, 340);
    if (numIncludeModels > 0 && includeModelIndex >= 0 &&
        HasArrayRange(mdlBytes, static_cast<size_t>(includeModelIndex), static_cast<size_t>(numIncludeModels), kMdlIncludeModelSize)) {
        out.includeModels.reserve(static_cast<size_t>(numIncludeModels));
        for (int32_t i = 0; i < numIncludeModels; ++i) {
            const size_t io = static_cast<size_t>(includeModelIndex) + static_cast<size_t>(i) * kMdlIncludeModelSize;
            IncludeModelRef ref{};
            const int32_t lblOff = ReadLE<int32_t>(mdlBytes, io + 0);
            const int32_t nameOff = ReadLE<int32_t>(mdlBytes, io + 4);
            if (lblOff > 0 && static_cast<size_t>(io + static_cast<size_t>(lblOff)) < mdlBytes.size()) {
                ref.label = ReadCStrBounded(mdlBytes, io + static_cast<size_t>(lblOff));
            }
            if (nameOff > 0 && static_cast<size_t>(io + static_cast<size_t>(nameOff)) < mdlBytes.size()) {
                ref.path = ReadCStrBounded(mdlBytes, io + static_cast<size_t>(nameOff));
            }
            if (!ref.path.empty()) {
                out.includeModels.push_back(std::move(ref));
            }
        }
    }

    // 4. Anim blocks (.ani demand-loaded external file)
    const int32_t animBlockNameOff = ReadLE<int32_t>(mdlBytes, 348);
    if (animBlockNameOff > 0 && static_cast<size_t>(animBlockNameOff) < mdlBytes.size()) {
        out.animBlockFileName = ReadCStrBounded(mdlBytes, static_cast<size_t>(animBlockNameOff));
    }
    const int32_t numAnimBlocks = ReadLE<int32_t>(mdlBytes, 352);
    const int32_t animBlockIndex = ReadLE<int32_t>(mdlBytes, 356);
    struct AnimBlockRange {
        int32_t dataStart = 0;
        int32_t dataEnd = 0;
    };
    std::vector<AnimBlockRange> animBlocks;
    if (numAnimBlocks > 0 && animBlockIndex >= 0 &&
        HasArrayRange(mdlBytes, static_cast<size_t>(animBlockIndex), static_cast<size_t>(numAnimBlocks), kMdlAnimBlockSize)) {
        animBlocks.resize(static_cast<size_t>(numAnimBlocks));
        for (int32_t ab = 0; ab < numAnimBlocks; ++ab) {
            const size_t abo = static_cast<size_t>(animBlockIndex) + static_cast<size_t>(ab) * kMdlAnimBlockSize;
            animBlocks[static_cast<size_t>(ab)].dataStart = ReadLE<int32_t>(mdlBytes, abo + 0);
            animBlocks[static_cast<size_t>(ab)].dataEnd = ReadLE<int32_t>(mdlBytes, abo + 4);
        }
        out.animBlockCount = static_cast<uint32_t>(numAnimBlocks);
    }

    // 5. Local Animations (mstudioanimdesc_t)
    const int32_t numLocalAnim = ReadLE<int32_t>(mdlBytes, 180);
    const int32_t localAnimIndex = ReadLE<int32_t>(mdlBytes, 184);
    if (numLocalAnim < 0 || localAnimIndex < 0 ||
        (numLocalAnim > 0 && !HasArrayRange(mdlBytes, static_cast<size_t>(localAnimIndex), static_cast<size_t>(numLocalAnim), kMdlAnimDescSize))) {
        return MakeError(ErrorCode::OutOfBounds, "MDL local anim table out of bounds");
    }

    out.localAnimCount = static_cast<uint32_t>(numLocalAnim);
    out.anims.reserve(static_cast<size_t>(numLocalAnim));

    auto resolveAnimSpan = [&](size_t animDescOff, int32_t blockIdx, int32_t relAnimIdx,
                               std::span<const std::byte>& outSpan, size_t& outOffset) -> bool {
        if (blockIdx == 0) {
            const int64_t absOff = static_cast<int64_t>(animDescOff) + relAnimIdx;
            if (absOff < 0 || static_cast<size_t>(absOff) >= mdlBytes.size()) return false;
            outSpan = mdlBytes;
            outOffset = static_cast<size_t>(absOff);
            return true;
        }
        if (blockIdx > 0 && static_cast<size_t>(blockIdx) < animBlocks.size() && !aniBytes.empty()) {
            const auto& blk = animBlocks[static_cast<size_t>(blockIdx)];
            const int64_t absOff = static_cast<int64_t>(blk.dataStart) + relAnimIdx;
            if (blk.dataStart < 0 || absOff < 0 || static_cast<size_t>(absOff) >= aniBytes.size()) return false;
            outSpan = aniBytes;
            outOffset = static_cast<size_t>(absOff);
            return true;
        }
        return false;
    };

    for (int32_t a = 0; a < numLocalAnim; ++a) {
        const size_t ao = static_cast<size_t>(localAnimIndex) + static_cast<size_t>(a) * kMdlAnimDescSize;
        AnimClip clip{};
        const int32_t nameOff = ReadLE<int32_t>(mdlBytes, ao + 4);
        const int64_t absName = static_cast<int64_t>(ao) + nameOff;
        if (absName >= 0 && static_cast<size_t>(absName) < mdlBytes.size()) {
            clip.name = ReadCStrBounded(mdlBytes, static_cast<size_t>(absName));
        }
        clip.fps = ReadLE<float>(mdlBytes, ao + 8);
        if (!std::isfinite(clip.fps) || clip.fps <= 0.0f) clip.fps = 30.0f;
        clip.flags = ReadLE<uint32_t>(mdlBytes, ao + 12);
        const int32_t rawFrames = ReadLE<int32_t>(mdlBytes, ao + 16);
        clip.numFrames = (rawFrames > 0) ? static_cast<uint32_t>(rawFrames) : 1u;

        const int32_t animBlock = ReadLE<int32_t>(mdlBytes, ao + 52);
        const int32_t animIndex = ReadLE<int32_t>(mdlBytes, ao + 56);
        const int32_t sectionIndex = ReadLE<int32_t>(mdlBytes, ao + 80);
        const int32_t sectionFrames = ReadLE<int32_t>(mdlBytes, ao + 84);

        const bool isAllZeros = (clip.flags & kStudioAllZeros) != 0u;
        const bool isDelta = (clip.flags & kStudioDelta) != 0u;
        const bool isFrameAnim = (clip.flags & kStudioFrameAnim) != 0u;
        if (isFrameAnim) out.frameAnimCount += 1u;

        if (!isAllZeros && !out.bones.empty()) {
            std::vector<BoneAnimTrack> perBone(out.bones.size());
            std::vector<uint8_t> touched(out.bones.size(), 0u);

            if (sectionFrames > 0 && sectionIndex != 0) {
                out.sectionAnimCount += 1u;
                const uint32_t sf = static_cast<uint32_t>(sectionFrames);
                const uint32_t numSections = (clip.numFrames + sf - 1u) / sf;
                const int64_t secBase = static_cast<int64_t>(ao) + sectionIndex;
                if (secBase >= 0 && HasArrayRange(mdlBytes, static_cast<size_t>(secBase), numSections, kMdlAnimSectionSize)) {
                    for (uint32_t s = 0; s < numSections; ++s) {
                        const uint32_t startFrame = s * sf;
                        if (startFrame >= clip.numFrames) break;
                        const uint32_t countFrames = std::min(sf, clip.numFrames - startFrame);
                        const size_t so = static_cast<size_t>(secBase) + static_cast<size_t>(s) * kMdlAnimSectionSize;
                        const int32_t sBlock = ReadLE<int32_t>(mdlBytes, so + 0);
                        const int32_t sIndex = ReadLE<int32_t>(mdlBytes, so + 4);

                        std::span<const std::byte> dataSpan{};
                        size_t dataOff = 0;
                        if (resolveAnimSpan(ao, sBlock, sIndex, dataSpan, dataOff)) {
                            if (isFrameAnim) {
                                DecodeFrameAnimSection(dataSpan, dataOff, out.bones, clip.numFrames, startFrame, countFrames, isDelta, perBone, touched);
                            } else {
                                DecodeLegacyAnimSection(dataSpan, dataOff, out.bones, clip.numFrames, startFrame, countFrames, isDelta, perBone, touched);
                            }
                        }
                    }
                }
            } else if (animIndex != 0 || animBlock > 0) {
                std::span<const std::byte> dataSpan{};
                size_t dataOff = 0;
                if (resolveAnimSpan(ao, animBlock, animIndex, dataSpan, dataOff)) {
                    if (isFrameAnim) {
                        DecodeFrameAnimSection(dataSpan, dataOff, out.bones, clip.numFrames, 0u, clip.numFrames, isDelta, perBone, touched);
                    } else {
                        DecodeLegacyAnimSection(dataSpan, dataOff, out.bones, clip.numFrames, 0u, clip.numFrames, isDelta, perBone, touched);
                    }
                }
            }

            for (size_t b = 0; b < out.bones.size(); ++b) {
                if (touched[b] && (!perBone[b].positions.empty() || !perBone[b].rotations.empty())) {
                    clip.tracks.push_back(std::move(perBone[b]));
                }
            }
        }

        out.anims.push_back(std::move(clip));
    }

    // 6. Local Sequences (mstudioseqdesc_t)
    const int32_t numLocalSeq = ReadLE<int32_t>(mdlBytes, 188);
    const int32_t localSeqIndex = ReadLE<int32_t>(mdlBytes, 192);
    if (numLocalSeq < 0 || localSeqIndex < 0 ||
        (numLocalSeq > 0 && !HasArrayRange(mdlBytes, static_cast<size_t>(localSeqIndex), static_cast<size_t>(numLocalSeq), kMdlSeqDescSize))) {
        return MakeError(ErrorCode::OutOfBounds, "MDL local sequence table out of bounds");
    }

    out.localSeqCount = static_cast<uint32_t>(numLocalSeq);
    out.sequences.reserve(static_cast<size_t>(numLocalSeq));

    for (int32_t s = 0; s < numLocalSeq; ++s) {
        const size_t so = static_cast<size_t>(localSeqIndex) + static_cast<size_t>(s) * kMdlSeqDescSize;
        SequenceDesc seq{};
        seq.sourceModel = out.modelPath;

        const int32_t labelOff = ReadLE<int32_t>(mdlBytes, so + 4);
        if (labelOff > 0 && static_cast<size_t>(so + static_cast<size_t>(labelOff)) < mdlBytes.size()) {
            seq.name = ReadCStrBounded(mdlBytes, so + static_cast<size_t>(labelOff));
        }
        const int32_t actNameOff = ReadLE<int32_t>(mdlBytes, so + 8);
        if (actNameOff > 0 && static_cast<size_t>(so + static_cast<size_t>(actNameOff)) < mdlBytes.size()) {
            seq.activityName = ReadCStrBounded(mdlBytes, so + static_cast<size_t>(actNameOff));
        }

        seq.flags = ReadLE<uint32_t>(mdlBytes, so + 12);
        seq.activity = ReadLE<int32_t>(mdlBytes, so + 16);
        seq.actWeight = ReadLE<int32_t>(mdlBytes, so + 20);
        seq.bbMin = glm::vec3(
            ReadLE<float>(mdlBytes, so + 32),
            ReadLE<float>(mdlBytes, so + 36),
            ReadLE<float>(mdlBytes, so + 40));
        seq.bbMax = glm::vec3(
            ReadLE<float>(mdlBytes, so + 44),
            ReadLE<float>(mdlBytes, so + 48),
            ReadLE<float>(mdlBytes, so + 52));

        const int32_t animIdxOff = ReadLE<int32_t>(mdlBytes, so + 60);
        seq.groupSize[0] = std::max(1, ReadLE<int32_t>(mdlBytes, so + 68));
        seq.groupSize[1] = std::max(1, ReadLE<int32_t>(mdlBytes, so + 72));
        seq.paramIndex[0] = ReadLE<int32_t>(mdlBytes, so + 76);
        seq.paramIndex[1] = ReadLE<int32_t>(mdlBytes, so + 80);
        seq.paramStart[0] = ReadLE<float>(mdlBytes, so + 84);
        seq.paramStart[1] = ReadLE<float>(mdlBytes, so + 88);
        seq.paramEnd[0] = ReadLE<float>(mdlBytes, so + 92);
        seq.paramEnd[1] = ReadLE<float>(mdlBytes, so + 96);
        seq.fadeInTime = ReadLE<float>(mdlBytes, so + 104);
        seq.fadeOutTime = ReadLE<float>(mdlBytes, so + 108);
        if (!std::isfinite(seq.fadeInTime) || seq.fadeInTime < 0.0f) seq.fadeInTime = 0.2f;
        if (!std::isfinite(seq.fadeOutTime) || seq.fadeOutTime < 0.0f) seq.fadeOutTime = 0.2f;

        // Blend grid anim indices (int16[groupSize[0] * groupSize[1]])
        const uint64_t blendCount = static_cast<uint64_t>(seq.groupSize[0]) * static_cast<uint64_t>(seq.groupSize[1]);
        if (blendCount > 0u && blendCount <= 1024u && animIdxOff > 0) {
            const size_t aiBase = so + static_cast<size_t>(animIdxOff);
            if (HasArrayRange(mdlBytes, aiBase, static_cast<size_t>(blendCount), 2u)) {
                seq.animIndices.resize(static_cast<size_t>(blendCount));
                for (size_t k = 0; k < static_cast<size_t>(blendCount); ++k) {
                    const int16_t raw = ReadLE<int16_t>(mdlBytes, aiBase + k * 2u);
                    seq.animIndices[k] = (raw >= 0 && static_cast<size_t>(raw) < out.anims.size()) ? static_cast<int32_t>(raw) : -1;
                }
            }
        }

        // Autolayers
        const int32_t numAutoLayers = ReadLE<int32_t>(mdlBytes, so + 148);
        const int32_t autoLayerOff = ReadLE<int32_t>(mdlBytes, so + 152);
        if (numAutoLayers > 0 && numAutoLayers <= 64 && autoLayerOff > 0) {
            const size_t alBase = so + static_cast<size_t>(autoLayerOff);
            if (HasArrayRange(mdlBytes, alBase, static_cast<size_t>(numAutoLayers), kMdlAutoLayerSize)) {
                seq.autoLayers.reserve(static_cast<size_t>(numAutoLayers));
                for (int32_t l = 0; l < numAutoLayers; ++l) {
                    const size_t lo = alBase + static_cast<size_t>(l) * kMdlAutoLayerSize;
                    AutoLayerDesc al{};
                    al.sequenceIndex = ReadLE<int16_t>(mdlBytes, lo + 0);
                    al.poseIndex = ReadLE<int16_t>(mdlBytes, lo + 2);
                    al.flags = ReadLE<uint32_t>(mdlBytes, lo + 4);
                    al.start = ReadLE<float>(mdlBytes, lo + 8);
                    al.peak = ReadLE<float>(mdlBytes, lo + 12);
                    al.tail = ReadLE<float>(mdlBytes, lo + 16);
                    al.end = ReadLE<float>(mdlBytes, lo + 20);
                    seq.autoLayers.push_back(al);
                }
            }
        }

        // Per-bone weightlist (float[numBones])
        const int32_t weightListOff = ReadLE<int32_t>(mdlBytes, so + 156);
        if (!out.bones.empty() && weightListOff > 0) {
            const size_t wlBase = so + static_cast<size_t>(weightListOff);
            if (HasArrayRange(mdlBytes, wlBase, out.bones.size(), 4u)) {
                bool allOnes = true;
                std::vector<float> weights(out.bones.size());
                for (size_t b = 0; b < out.bones.size(); ++b) {
                    const float w = ReadLE<float>(mdlBytes, wlBase + b * 4u);
                    weights[b] = std::isfinite(w) ? std::clamp(w, 0.0f, 1.0f) : 0.0f;
                    if (std::abs(weights[b] - 1.0f) > 1e-4f) allOnes = false;
                }
                if (!allOnes) {
                    seq.boneWeights = std::move(weights);
                }
            }
        }

        // Optional non-uniform pose keys (float[groupSize[0] + groupSize[1]])
        const int32_t poseKeyOff = ReadLE<int32_t>(mdlBytes, so + 160);
        const size_t pkCount = static_cast<size_t>(seq.groupSize[0] + seq.groupSize[1]);
        if (poseKeyOff > 0 && pkCount <= 128u) {
            const size_t pkBase = so + static_cast<size_t>(poseKeyOff);
            if (HasArrayRange(mdlBytes, pkBase, pkCount, 4u)) {
                seq.poseKeys.resize(pkCount);
                for (size_t k = 0; k < pkCount; ++k) {
                    seq.poseKeys[k] = ReadLE<float>(mdlBytes, pkBase + k * 4u);
                }
            }
        }

        seq.cyclePoseIndex = ReadLE<int32_t>(mdlBytes, so + 180);
        out.sequences.push_back(std::move(seq));
    }

    return out;
}

namespace {

Result<ParsedSkeleton> LoadSingleSkeletonFromVfs(
    const vfs::FileSystem& vfs,
    std::string_view modelPath) {

    std::string normPath = NormalizeModelPath(modelPath);
    if (normPath.size() < 4 || normPath.substr(normPath.size() - 4) != ".mdl") {
        normPath += ".mdl";
    }

    auto mdlFile = vfs.ReadFile(normPath);
    if (!mdlFile) return std::unexpected(mdlFile.error());

    // Peek animblocknameindex from studiohdr_t (offset 348) to load external .ani if referenced.
    std::vector<std::byte> aniStorage;
    if (mdlFile->data.size() >= 360u) {
        const int32_t animBlockNameOff = ReadLE<int32_t>(mdlFile->data, 348);
        const int32_t numAnimBlocks = ReadLE<int32_t>(mdlFile->data, 352);
        if (numAnimBlocks > 1 && animBlockNameOff > 0 &&
            static_cast<size_t>(animBlockNameOff) < mdlFile->data.size()) {
            std::string aniPath = NormalizeModelPath(
                ReadCStrBounded(mdlFile->data, static_cast<size_t>(animBlockNameOff)));
            if (!aniPath.empty()) {
                auto aniFile = vfs.ReadFile(aniPath);
                if (!aniFile && aniPath.rfind("models/", 0) != 0) {
                    aniFile = vfs.ReadFile("models/" + aniPath);
                }
                if (aniFile) {
                    aniStorage = std::move(aniFile->data);
                } else {
                    log::Warn("MDL '{}' references external .ani '{}' which was not found in VFS",
                              normPath, aniPath);
                }
            }
        }
    }

    return ParseModelSkeleton(normPath, mdlFile->data, aniStorage);
}

void LoadIncludesRecursive(
    const vfs::FileSystem& vfs,
    ParsedSkeleton& root,
    const std::vector<IncludeModelRef>& includes,
    std::unordered_set<std::string>& visited,
    uint32_t depth) {

    if (depth > 8u) return;

    for (const auto& inc : includes) {
        std::string incPath = NormalizeModelPath(inc.path);
        if (incPath.empty()) continue;
        if (incPath.rfind("models/", 0) != 0) {
            if (!vfs.Exists(incPath) && vfs.Exists("models/" + incPath)) {
                incPath = "models/" + incPath;
            }
        }
        if (!visited.insert(incPath).second) continue;

        auto childRes = LoadSingleSkeletonFromVfs(vfs, incPath);
        if (!childRes) {
            log::Warn("MDL '{}' failed to load $includemodel '{}': {}",
                      root.modelPath, incPath, childRes.error().message);
            continue;
        }

        // First recurse on child's own includes, then merge child into root.
        if (!childRes->includeModels.empty()) {
            LoadIncludesRecursive(vfs, *childRes, childRes->includeModels, visited, depth + 1u);
        }
        MergeIncludedSkeleton(root, *childRes);
    }
}

} // namespace

Result<ParsedSkeleton> LoadModelSkeletonFromVfs(
    const vfs::FileSystem& vfs,
    std::string_view modelPath,
    bool loadIncludeModels) {

    auto rootRes = LoadSingleSkeletonFromVfs(vfs, modelPath);
    if (!rootRes) return std::unexpected(rootRes.error());

    if (loadIncludeModels && !rootRes->includeModels.empty()) {
        std::unordered_set<std::string> visited;
        visited.insert(NormalizeModelPath(rootRes->modelPath));
        LoadIncludesRecursive(vfs, *rootRes, rootRes->includeModels, visited, 0u);
    }

    return rootRes;
}

} // namespace slw::formats
