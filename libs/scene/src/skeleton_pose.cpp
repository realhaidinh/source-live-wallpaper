#include "slw/scene/skeleton_pose.hpp"

#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <cmath>

namespace slw::scene {

namespace {

glm::quat SafeNormalize(const glm::quat& q) noexcept {
    const float len = glm::length(q);
    return (len > 1e-6f) ? (q / len) : glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
}

// Hemisphere-aligned shortest-arc spherical linear interpolation.
glm::quat SlerpShortest(const glm::quat& a, const glm::quat& b, float t) noexcept {
    glm::quat bAdj = b;
    float cosTheta = glm::dot(a, bAdj);
    if (cosTheta < 0.0f) {
        bAdj = -bAdj;
        cosTheta = -cosTheta;
    }
    if (cosTheta > 0.9995f) {
        return SafeNormalize(glm::mix(a, bAdj, t));
    }
    return SafeNormalize(glm::slerp(a, bAdj, t));
}

// Fast hemisphere-aligned nlerp for small per-frame steps.
glm::quat NlerpShortest(const glm::quat& a, const glm::quat& b, float t) noexcept {
    glm::quat bAdj = (glm::dot(a, b) < 0.0f) ? -b : b;
    return SafeNormalize(glm::mix(a, bAdj, t));
}

float WrapCycle(float cycle, bool looping) noexcept {
    if (!std::isfinite(cycle)) return 0.0f;
    if (looping) {
        float c = std::fmod(cycle, 1.0f);
        if (c < 0.0f) c += 1.0f;
        return c;
    }
    return std::clamp(cycle, 0.0f, 1.0f);
}

void FillRestPose(const formats::ParsedSkeleton& skel, bool isDelta, std::vector<BonePose>& outPose) {
    outPose.resize(skel.bones.size());
    if (isDelta) {
        for (auto& bp : outPose) {
            bp.pos = glm::vec3(0.0f);
            bp.rot = glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
        }
    } else {
        for (size_t i = 0; i < skel.bones.size(); ++i) {
            outPose[i].pos = skel.bones[i].pos;
            outPose[i].rot = skel.bones[i].quat;
        }
    }
}

void BlendPosesTrs(
    std::vector<BonePose>& dst,
    std::span<const BonePose> src,
    float weight,
    std::span<const float> boneWeights = {}) {

    const size_t n = std::min(dst.size(), src.size());
    for (size_t i = 0; i < n; ++i) {
        const float bw = (i < boneWeights.size()) ? boneWeights[i] : 1.0f;
        const float w = std::clamp(weight * bw, 0.0f, 1.0f);
        if (w <= 1e-5f) continue;
        if (w >= 0.9999f) {
            dst[i] = src[i];
        } else {
            dst[i].pos = glm::mix(dst[i].pos, src[i].pos, w);
            dst[i].rot = SlerpShortest(dst[i].rot, src[i].rot, w);
        }
    }
}

void AccumulateDeltaPose(
    std::vector<BonePose>& dst,
    std::span<const BonePose> delta,
    float weight,
    std::span<const float> boneWeights = {}) {

    const size_t n = std::min(dst.size(), delta.size());
    constexpr glm::quat kIdentity(1.0f, 0.0f, 0.0f, 0.0f);
    for (size_t i = 0; i < n; ++i) {
        const float bw = (i < boneWeights.size()) ? boneWeights[i] : 1.0f;
        const float w = std::clamp(weight * bw, 0.0f, 1.0f);
        if (w <= 1e-5f) continue;
        dst[i].pos += delta[i].pos * w;
        const glm::quat scaledDelta = SlerpShortest(kIdentity, delta[i].rot, w);
        dst[i].rot = SafeNormalize(dst[i].rot * scaledDelta);
    }
}

void ResolvePoseAxis(
    const formats::ParsedSkeleton& skel,
    const formats::SequenceDesc& seq,
    int axis,
    std::span<const float> poseParams,
    int32_t& outIdx0,
    int32_t& outIdx1,
    float& outFrac) noexcept {

    const int32_t count = seq.groupSize[static_cast<size_t>(axis)];
    if (count <= 1) {
        outIdx0 = 0;
        outIdx1 = 0;
        outFrac = 0.0f;
        return;
    }

    const int32_t pIdx = seq.paramIndex[static_cast<size_t>(axis)];
    float paramVal = 0.0f;
    if (pIdx >= 0 && static_cast<size_t>(pIdx) < poseParams.size()) {
        paramVal = poseParams[static_cast<size_t>(pIdx)];
    } else if (pIdx >= 0 && static_cast<size_t>(pIdx) < skel.poseParams.size()) {
        // Default neutral pose parameter = 0 clamped to [min, max]
        const auto& pp = skel.poseParams[static_cast<size_t>(pIdx)];
        const float lo = std::min(pp.start, pp.end);
        const float hi = std::max(pp.start, pp.end);
        paramVal = std::clamp(0.0f, lo, hi);
    }

    // Wrap looping pose parameters (e.g. move_yaw [-180..180] with loop=360)
    if (pIdx >= 0 && static_cast<size_t>(pIdx) < skel.poseParams.size()) {
        const auto& pp = skel.poseParams[static_cast<size_t>(pIdx)];
        if (pp.loop > 1e-4f) {
            const float lo = std::min(pp.start, pp.end);
            float shifted = std::fmod(paramVal - lo, pp.loop);
            if (shifted < 0.0f) shifted += pp.loop;
            paramVal = lo + shifted;
        }
    }

    // Check optional non-uniform poseKeys (handles both ascending and descending key tables)
    const size_t keyOffset = (axis == 0) ? 0u : static_cast<size_t>(seq.groupSize[0]);
    if (seq.poseKeys.size() >= keyOffset + static_cast<size_t>(count)) {
        const float* keys = seq.poseKeys.data() + keyOffset;
        const bool descending = (keys[0] > keys[count - 1]);
        if ((!descending && paramVal <= keys[0]) || (descending && paramVal >= keys[0])) {
            outIdx0 = 0;
            outIdx1 = 0;
            outFrac = 0.0f;
            return;
        }
        if ((!descending && paramVal >= keys[count - 1]) || (descending && paramVal <= keys[count - 1])) {
            outIdx0 = count - 1;
            outIdx1 = count - 1;
            outFrac = 0.0f;
            return;
        }
        for (int32_t i = 0; i + 1 < count; ++i) {
            const bool inInterval = descending
                ? (paramVal <= keys[i] && paramVal >= keys[i + 1])
                : (paramVal >= keys[i] && paramVal <= keys[i + 1]);
            if (inInterval) {
                outIdx0 = i;
                outIdx1 = i + 1;
                const float span = keys[i + 1] - keys[i];
                outFrac = (std::abs(span) > 1e-5f) ? std::clamp((paramVal - keys[i]) / span, 0.0f, 1.0f) : 0.0f;
                return;
            }
        }
    }

    // Uniform grid mapping [paramStart, paramEnd] -> [0, count - 1]
    float start = seq.paramStart[static_cast<size_t>(axis)];
    float end = seq.paramEnd[static_cast<size_t>(axis)];
    if (std::abs(end - start) <= 1e-5f && pIdx >= 0 && static_cast<size_t>(pIdx) < skel.poseParams.size()) {
        start = skel.poseParams[static_cast<size_t>(pIdx)].start;
        end = skel.poseParams[static_cast<size_t>(pIdx)].end;
    }
    const float span = end - start;
    const float norm = (std::abs(span) > 1e-5f) ? std::clamp((paramVal - start) / span, 0.0f, 1.0f) : 0.0f;
    const float scaled = norm * static_cast<float>(count - 1);
    outIdx0 = std::clamp(static_cast<int32_t>(std::floor(scaled)), 0, count - 1);
    outIdx1 = std::min(outIdx0 + 1, count - 1);
    outFrac = scaled - static_cast<float>(outIdx0);
}

float EvalAutoLayerWeight(const formats::AutoLayerDesc& al, float cycle) noexcept {
    if ((al.flags & formats::kStudioAlNoBlend) != 0u) return 1.0f;
    if (cycle < al.start || cycle > al.end) return 0.0f;

    float w = 1.0f;
    if (cycle < al.peak && (al.peak - al.start) > 1e-5f) {
        w = (cycle - al.start) / (al.peak - al.start);
    } else if (cycle > al.tail && (al.end - al.tail) > 1e-5f) {
        w = (al.end - cycle) / (al.end - al.tail);
    }
    w = std::clamp(w, 0.0f, 1.0f);
    if ((al.flags & formats::kStudioAlSpline) != 0u) {
        w = 3.0f * w * w - 2.0f * w * w * w;
    }
    return w;
}

glm::mat4 TrsToMat4(const glm::vec3& pos, const glm::quat& rot) noexcept {
    glm::mat4 m = glm::mat4_cast(rot);
    m[3] = glm::vec4(pos, 1.0f);
    return m;
}

glm::mat4 PoseToBoneToMat4(const std::array<glm::vec4, 3>& rows) noexcept {
    glm::mat4 m(1.0f);
    for (int col = 0; col < 4; ++col) {
        m[col][0] = rows[0][col];
        m[col][1] = rows[1][col];
        m[col][2] = rows[2][col];
        m[col][3] = (col == 3) ? 1.0f : 0.0f;
    }
    return m;
}

} // namespace

void SampleAnimClip(
    const formats::ParsedSkeleton& skel,
    int32_t animIdx,
    float cycle,
    std::vector<BonePose>& outPose) {

    if (animIdx < 0 || static_cast<size_t>(animIdx) >= skel.anims.size()) {
        FillRestPose(skel, false, outPose);
        return;
    }

    const formats::AnimClip& clip = skel.anims[static_cast<size_t>(animIdx)];
    FillRestPose(skel, clip.IsDelta(), outPose);

    if (clip.tracks.empty() || skel.bones.empty()) return;

    const bool looping = clip.IsLooping();
    const float c = WrapCycle(cycle, looping);

    uint32_t f0 = 0u;
    uint32_t f1 = 0u;
    float frac = 0.0f;
    if (clip.numFrames > 1u) {
        const float f = c * static_cast<float>(clip.numFrames - 1u);
        f0 = std::min(static_cast<uint32_t>(std::floor(f)), clip.numFrames - 1u);
        f1 = (f0 + 1u < clip.numFrames) ? (f0 + 1u) : (looping ? 0u : (clip.numFrames - 1u));
        frac = f - static_cast<float>(f0);
    }

    for (const auto& track : clip.tracks) {
        if (track.boneIndex >= outPose.size()) continue;
        BonePose& bp = outPose[track.boneIndex];
        const bool applyAsDeltaOnRest = track.isDelta && !clip.IsDelta();

        if (track.positions.size() == 1u) {
            bp.pos = applyAsDeltaOnRest ? (bp.pos + track.positions[0]) : track.positions[0];
        } else if (track.positions.size() >= clip.numFrames && clip.numFrames > 0u) {
            const glm::vec3 p = (frac <= 1e-5f || f0 == f1)
                ? track.positions[f0]
                : glm::mix(track.positions[f0], track.positions[f1], frac);
            bp.pos = applyAsDeltaOnRest ? (bp.pos + p) : p;
        }

        if (track.rotations.size() == 1u) {
            bp.rot = applyAsDeltaOnRest ? SafeNormalize(bp.rot * track.rotations[0]) : track.rotations[0];
        } else if (track.rotations.size() >= clip.numFrames && clip.numFrames > 0u) {
            const glm::quat q = (frac <= 1e-5f || f0 == f1)
                ? track.rotations[f0]
                : NlerpShortest(track.rotations[f0], track.rotations[f1], frac);
            bp.rot = applyAsDeltaOnRest ? SafeNormalize(bp.rot * q) : q;
        }
    }
}

void EvaluateSequencePose(
    const formats::ParsedSkeleton& skel,
    int32_t seqIdx,
    float cycle,
    std::span<const float> poseParams,
    std::vector<BonePose>& outPose,
    uint32_t depth) {

    if (seqIdx < 0 || static_cast<size_t>(seqIdx) >= skel.sequences.size()) {
        FillRestPose(skel, false, outPose);
        return;
    }

    const formats::SequenceDesc& seq = skel.sequences[static_cast<size_t>(seqIdx)];
    const int32_t gx = std::max(1, seq.groupSize[0]);
    const float c = WrapCycle(cycle, seq.IsLooping());

    int32_t x0 = 0, x1 = 0, y0 = 0, y1 = 0;
    float fx = 0.0f, fy = 0.0f;
    ResolvePoseAxis(skel, seq, 0, poseParams, x0, x1, fx);
    ResolvePoseAxis(skel, seq, 1, poseParams, y0, y1, fy);

    auto getAnim = [&](int32_t x, int32_t y) -> int32_t {
        const size_t idx = static_cast<size_t>(y) * static_cast<size_t>(gx) + static_cast<size_t>(x);
        return (idx < seq.animIndices.size()) ? seq.animIndices[idx] : -1;
    };

    const int32_t a00 = getAnim(x0, y0);
    SampleAnimClip(skel, a00, c, outPose);

    if (x1 != x0 && fx > 1e-5f) {
        std::vector<BonePose> row0Right;
        SampleAnimClip(skel, getAnim(x1, y0), c, row0Right);
        BlendPosesTrs(outPose, row0Right, fx);
    }

    if (y1 != y0 && fy > 1e-5f) {
        std::vector<BonePose> row1;
        SampleAnimClip(skel, getAnim(x0, y1), c, row1);
        if (x1 != x0 && fx > 1e-5f) {
            std::vector<BonePose> row1Right;
            SampleAnimClip(skel, getAnim(x1, y1), c, row1Right);
            BlendPosesTrs(row1, row1Right, fx);
        }
        BlendPosesTrs(outPose, row1, fy);
    }

    // Apply autolayers (non-recursive guard depth < 2)
    if (depth < 2u && !seq.autoLayers.empty()) {
        std::vector<BonePose> layerPose;
        for (const auto& al : seq.autoLayers) {
            if (al.sequenceIndex < 0 ||
                static_cast<size_t>(al.sequenceIndex) >= skel.sequences.size() ||
                al.sequenceIndex == seqIdx) {
                continue;
            }
            const float w = EvalAutoLayerWeight(al, c);
            if (w <= 1e-4f) continue;

            float layerCycle = c;
            if ((al.flags & formats::kStudioAlPose) != 0u &&
                al.poseIndex >= 0 &&
                static_cast<size_t>(al.poseIndex) < skel.poseParams.size()) {
                const auto& pp = skel.poseParams[static_cast<size_t>(al.poseIndex)];
                const float pv = (static_cast<size_t>(al.poseIndex) < poseParams.size())
                    ? poseParams[static_cast<size_t>(al.poseIndex)]
                    : 0.0f;
                const float span = pp.end - pp.start;
                layerCycle = (std::abs(span) > 1e-5f) ? std::clamp((pv - pp.start) / span, 0.0f, 1.0f) : 0.0f;
            }

            const auto& alSeq = skel.sequences[static_cast<size_t>(al.sequenceIndex)];
            EvaluateSequencePose(skel, al.sequenceIndex, layerCycle, poseParams, layerPose, depth + 1u);
            if (alSeq.IsDelta()) {
                AccumulateDeltaPose(outPose, layerPose, w, alSeq.boneWeights);
            } else {
                BlendPosesTrs(outPose, layerPose, w, alSeq.boneWeights);
            }
        }
    }
}

void EvaluateSkeletonPose(
    const formats::ParsedSkeleton& skel,
    const AnimEvalParams& params,
    std::vector<BonePose>& outPose) {

    const std::span<const float> poseSpan(
        params.poseParams.data(),
        std::min<size_t>(params.poseParamCount, params.poseParams.size()));

    EvaluateSequencePose(skel, params.sequence, params.cycle, poseSpan, outPose, 0u);

    const float w = std::clamp(params.blendWeight, 0.0f, 1.0f);
    if (params.prevSequence >= 0 &&
        params.prevSequence != params.sequence &&
        static_cast<size_t>(params.prevSequence) < skel.sequences.size() &&
        w < 0.9999f) {
        std::vector<BonePose> prevPose;
        EvaluateSequencePose(skel, params.prevSequence, params.prevCycle, poseSpan, prevPose, 0u);
        BlendPosesTrs(prevPose, outPose, w);
        outPose = std::move(prevPose);
    }
}

void ComputeSkinMatrices(
    const formats::ParsedSkeleton& skel,
    std::span<const BonePose> localPoses,
    std::vector<SkinMatrix3x4>& outMatrices) {

    const size_t n = skel.bones.size();
    outMatrices.resize(n);
    if (n == 0u) return;

    std::vector<glm::mat4> worldMats(n, glm::mat4(1.0f));
    // 0 = unvisited, 1 = visiting (cycle guard), 2 = computed
    std::vector<uint8_t> state(n, 0u);

    auto computeWorld = [&](auto& self, size_t b) -> const glm::mat4& {
        if (state[b] == 2u) return worldMats[b];
        if (state[b] == 1u) return worldMats[b]; // Cycle guard
        state[b] = 1u;
        const BonePose& lp = (b < localPoses.size())
            ? localPoses[b]
            : BonePose{ skel.bones[b].pos, skel.bones[b].quat };
        const glm::mat4 localM = TrsToMat4(lp.pos, lp.rot);
        const int32_t parent = skel.bones[b].parent;
        if (parent >= 0 && static_cast<size_t>(parent) < n && static_cast<size_t>(parent) != b) {
            worldMats[b] = self(self, static_cast<size_t>(parent)) * localM;
        } else {
            worldMats[b] = localM;
        }
        state[b] = 2u;
        return worldMats[b];
    };

    for (size_t b = 0; b < n; ++b) {
        if (state[b] == 0u) computeWorld(computeWorld, b);
    }

    for (size_t b = 0; b < n; ++b) {
        const glm::mat4 skin = worldMats[b] * PoseToBoneToMat4(skel.bones[b].poseToBone);
        // Extract top 3 rows (glm::mat4 is column-major: skin[col][row])
        SkinMatrix3x4& dst = outMatrices[b];
        dst.rows[0] = glm::vec4(skin[0][0], skin[1][0], skin[2][0], skin[3][0]);
        dst.rows[1] = glm::vec4(skin[0][1], skin[1][1], skin[2][1], skin[3][1]);
        dst.rows[2] = glm::vec4(skin[0][2], skin[1][2], skin[2][2], skin[3][2]);
    }
}

void EvaluateSkeletonSkinMatrices(
    const formats::ParsedSkeleton& skel,
    const AnimEvalParams& params,
    std::vector<SkinMatrix3x4>& outMatrices,
    std::vector<BonePose>* scratchPose) {

    std::vector<BonePose> localBuf;
    std::vector<BonePose>& pose = scratchPose ? *scratchPose : localBuf;
    EvaluateSkeletonPose(skel, params, pose);
    ComputeSkinMatrices(skel, pose, outMatrices);
}

} // namespace slw::scene
