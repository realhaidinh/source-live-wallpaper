#include "slw/scene/skeleton_pose.hpp"
#include "slw/core/simd.hpp"

#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <cmath>

namespace slw::scene {

namespace {

glm::quat safe_normalize(const glm::quat& q) noexcept {
    const float len = glm::length(q);
    return (len > 1e-6f) ? (q / len) : glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
}

// Hemisphere-aligned shortest-arc spherical linear interpolation.
glm::quat slerp_shortest(const glm::quat& a, const glm::quat& b, float t) noexcept {
    glm::quat b_adj = b;
    float cos_theta = glm::dot(a, b_adj);
    if (cos_theta < 0.0f) {
        b_adj = -b_adj;
        cos_theta = -cos_theta;
    }
    if (cos_theta > 0.9995f) {
        return safe_normalize(glm::mix(a, b_adj, t));
    }
    return safe_normalize(glm::slerp(a, b_adj, t));
}

// Fast hemisphere-aligned nlerp for small per-frame steps (SSE2 accelerated on x86-64).
glm::quat nlerp_shortest(const glm::quat& a, const glm::quat& b, float t) noexcept {
#if SLW_ARCH_X86_64
    static_assert(sizeof(glm::quat) == 16u && offsetof(glm::quat, x) == 0u && offsetof(glm::quat, y) == 4u &&
                      offsetof(glm::quat, z) == 8u && offsetof(glm::quat, w) == 12u,
                  "SSE2 nlerp_shortest expects glm::quat {x,y,z,w} layout");
    const __m128 qa = _mm_loadu_ps(&a.x);
    __m128 qb = _mm_loadu_ps(&b.x);
    const __m128 prod = _mm_mul_ps(qa, qb);
    const __m128 shuf1 = _mm_shuffle_ps(prod, prod, _MM_SHUFFLE(2, 3, 0, 1));
    const __m128 sum1 = _mm_add_ps(prod, shuf1);
    const __m128 shuf2 = _mm_shuffle_ps(sum1, sum1, _MM_SHUFFLE(1, 0, 3, 2));
    const float dot_val = _mm_cvtss_f32(_mm_add_ss(sum1, shuf2));
    if (dot_val < 0.0f) {
        qb = _mm_xor_ps(qb, _mm_set1_ps(-0.0f));
    }
    const __m128 vt = _mm_set1_ps(t);
    const __m128 res = _mm_add_ps(qa, _mm_mul_ps(_mm_sub_ps(qb, qa), vt));
    const __m128 sq = _mm_mul_ps(res, res);
    const __m128 sq1 = _mm_add_ps(sq, _mm_shuffle_ps(sq, sq, _MM_SHUFFLE(2, 3, 0, 1)));
    const float len_sq = _mm_cvtss_f32(_mm_add_ss(sq1, _mm_shuffle_ps(sq1, sq1, _MM_SHUFFLE(1, 0, 3, 2))));
    if (len_sq <= 1e-12f) {
        return glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
    }
    const __m128 inv_len = _mm_set1_ps(1.0f / std::sqrt(len_sq));
    glm::quat out{};
    _mm_storeu_ps(&out.x, _mm_mul_ps(res, inv_len));
    return out;
#else
    glm::quat b_adj = (glm::dot(a, b) < 0.0f) ? -b : b;
    return safe_normalize(glm::mix(a, b_adj, t));
#endif
}

float wrap_cycle(float cycle, bool looping) noexcept {
    if (!std::isfinite(cycle)) return 0.0f;
    if (looping) {
        float c = std::fmod(cycle, 1.0f);
        if (c < 0.0f) c += 1.0f;
        return c;
    }
    return std::clamp(cycle, 0.0f, 1.0f);
}

void fill_rest_pose(const formats::ParsedSkeleton& skel, bool is_delta, std::vector<BonePose>& out_pose) {
    out_pose.resize(skel.bones.size());
    if (is_delta) {
        for (auto& bp : out_pose) {
            bp.pos = glm::vec3(0.0f);
            bp.rot = glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
        }
    } else {
        for (size_t i = 0; i < skel.bones.size(); ++i) {
            out_pose[i].pos = skel.bones[i].pos;
            out_pose[i].rot = skel.bones[i].quat;
        }
    }
}

void blend_poses_trs(std::vector<BonePose>& dst, std::span<const BonePose> src, float weight,
                     std::span<const float> bone_weights = {}) {

    const size_t n = std::min(dst.size(), src.size());
    const bool uniform_weights = bone_weights.empty();
    if (uniform_weights) {
        const float w = std::clamp(weight, 0.0f, 1.0f);
        if (w <= 1e-5f) return;
        if (w >= 0.9999f) {
            std::copy_n(src.data(), n, dst.data());
            return;
        }
        for (size_t i = 0; i < n; ++i) {
            dst[i].pos = glm::mix(dst[i].pos, src[i].pos, w);
            const float abs_cos = std::abs(glm::dot(dst[i].rot, src[i].rot));
            dst[i].rot = (abs_cos >= 0.90f) ? nlerp_shortest(dst[i].rot, src[i].rot, w)
                                            : slerp_shortest(dst[i].rot, src[i].rot, w);
        }
        return;
    }
    for (size_t i = 0; i < n; ++i) {
        const float bw = (i < bone_weights.size()) ? bone_weights[i] : 1.0f;
        const float w = std::clamp(weight * bw, 0.0f, 1.0f);
        if (w <= 1e-5f) continue;
        if (w >= 0.9999f) {
            dst[i] = src[i];
        } else {
            dst[i].pos = glm::mix(dst[i].pos, src[i].pos, w);
            const float abs_cos = std::abs(glm::dot(dst[i].rot, src[i].rot));
            dst[i].rot = (abs_cos >= 0.90f) ? nlerp_shortest(dst[i].rot, src[i].rot, w)
                                            : slerp_shortest(dst[i].rot, src[i].rot, w);
        }
    }
}

void accumulate_delta_pose(std::vector<BonePose>& dst, std::span<const BonePose> delta, float weight,
                           std::span<const float> bone_weights = {}) {

    const size_t n = std::min(dst.size(), delta.size());
    constexpr glm::quat k_identity(1.0f, 0.0f, 0.0f, 0.0f);
    for (size_t i = 0; i < n; ++i) {
        const float bw = (i < bone_weights.size()) ? bone_weights[i] : 1.0f;
        const float w = std::clamp(weight * bw, 0.0f, 1.0f);
        if (w <= 1e-5f) continue;
        dst[i].pos += delta[i].pos * w;
        const glm::quat scaled_delta = slerp_shortest(k_identity, delta[i].rot, w);
        dst[i].rot = safe_normalize(dst[i].rot * scaled_delta);
    }
}

void resolve_pose_axis(const formats::ParsedSkeleton& skel, const formats::SequenceDesc& seq, int axis,
                       std::span<const float> pose_params, int32_t& out_idx0, int32_t& out_idx1,
                       float& out_frac) noexcept {

    const int32_t count = seq.group_size[static_cast<size_t>(axis)];
    if (count <= 1) {
        out_idx0 = 0;
        out_idx1 = 0;
        out_frac = 0.0f;
        return;
    }

    const int32_t p_idx = seq.param_index[static_cast<size_t>(axis)];
    float param_val = 0.0f;
    if (p_idx >= 0 && static_cast<size_t>(p_idx) < pose_params.size()) {
        param_val = pose_params[static_cast<size_t>(p_idx)];
    } else if (p_idx >= 0 && static_cast<size_t>(p_idx) < skel.pose_params.size()) {
        // Default neutral pose parameter = 0 clamped to [min, max]
        const auto& pp = skel.pose_params[static_cast<size_t>(p_idx)];
        const float lo = std::min(pp.start, pp.end);
        const float hi = std::max(pp.start, pp.end);
        param_val = std::clamp(0.0f, lo, hi);
    }

    // Wrap looping pose parameters (e.g. move_yaw [-180..180] with loop=360)
    if (p_idx >= 0 && static_cast<size_t>(p_idx) < skel.pose_params.size()) {
        const auto& pp = skel.pose_params[static_cast<size_t>(p_idx)];
        if (pp.loop > 1e-4f) {
            const float lo = std::min(pp.start, pp.end);
            float shifted = std::fmod(param_val - lo, pp.loop);
            if (shifted < 0.0f) shifted += pp.loop;
            param_val = lo + shifted;
        }
    }

    // Check optional non-uniform pose_keys (handles both ascending and descending key tables)
    const size_t key_offset = (axis == 0) ? 0u : static_cast<size_t>(seq.group_size[0]);
    if (seq.pose_keys.size() >= key_offset + static_cast<size_t>(count)) {
        const float* keys = seq.pose_keys.data() + key_offset;
        const bool descending = (keys[0] > keys[count - 1]);
        if ((!descending && param_val <= keys[0]) || (descending && param_val >= keys[0])) {
            out_idx0 = 0;
            out_idx1 = 0;
            out_frac = 0.0f;
            return;
        }
        if ((!descending && param_val >= keys[count - 1]) || (descending && param_val <= keys[count - 1])) {
            out_idx0 = count - 1;
            out_idx1 = count - 1;
            out_frac = 0.0f;
            return;
        }
        for (int32_t i = 0; i + 1 < count; ++i) {
            const bool in_interval = descending ? (param_val <= keys[i] && param_val >= keys[i + 1])
                                                : (param_val >= keys[i] && param_val <= keys[i + 1]);
            if (in_interval) {
                out_idx0 = i;
                out_idx1 = i + 1;
                const float span = keys[i + 1] - keys[i];
                out_frac = (std::abs(span) > 1e-5f) ? std::clamp((param_val - keys[i]) / span, 0.0f, 1.0f) : 0.0f;
                return;
            }
        }
    }

    // Uniform grid mapping [param_start, param_end] -> [0, count - 1]
    float start = seq.param_start[static_cast<size_t>(axis)];
    float end = seq.param_end[static_cast<size_t>(axis)];
    if (std::abs(end - start) <= 1e-5f && p_idx >= 0 && static_cast<size_t>(p_idx) < skel.pose_params.size()) {
        start = skel.pose_params[static_cast<size_t>(p_idx)].start;
        end = skel.pose_params[static_cast<size_t>(p_idx)].end;
    }
    const float span = end - start;
    const float norm = (std::abs(span) > 1e-5f) ? std::clamp((param_val - start) / span, 0.0f, 1.0f) : 0.0f;
    const float scaled = norm * static_cast<float>(count - 1);
    out_idx0 = std::clamp(static_cast<int32_t>(std::floor(scaled)), 0, count - 1);
    out_idx1 = std::min(out_idx0 + 1, count - 1);
    out_frac = scaled - static_cast<float>(out_idx0);
}

float eval_auto_layer_weight(const formats::AutoLayerDesc& al, float cycle) noexcept {
    if ((al.flags & formats::k_studio_al_no_blend) != 0u) return 1.0f;
    if (cycle < al.start || cycle > al.end) return 0.0f;

    float w = 1.0f;
    if (cycle < al.peak && (al.peak - al.start) > 1e-5f) {
        w = (cycle - al.start) / (al.peak - al.start);
    } else if (cycle > al.tail && (al.end - al.tail) > 1e-5f) {
        w = (al.end - cycle) / (al.end - al.tail);
    }
    w = std::clamp(w, 0.0f, 1.0f);
    if ((al.flags & formats::k_studio_al_spline) != 0u) {
        w = 3.0f * w * w - 2.0f * w * w * w;
    }
    return w;
}

// Builds a row-major 3x4 affine matrix directly from TRS (no 4x4 intermediate).
SkinMatrix3x4 trs_to_mat3x4(const glm::vec3& pos, const glm::quat& q) noexcept {
    const float xx = q.x * q.x, yy = q.y * q.y, zz = q.z * q.z;
    const float xy = q.x * q.y, xz = q.x * q.z, yz = q.y * q.z;
    const float wx = q.w * q.x, wy = q.w * q.y, wz = q.w * q.z;

    SkinMatrix3x4 m{};
    m.rows[0] = glm::vec4(1.0f - 2.0f * (yy + zz), 2.0f * (xy - wz), 2.0f * (xz + wy), pos.x);
    m.rows[1] = glm::vec4(2.0f * (xy + wz), 1.0f - 2.0f * (xx + zz), 2.0f * (yz - wx), pos.y);
    m.rows[2] = glm::vec4(2.0f * (xz - wy), 2.0f * (yz + wx), 1.0f - 2.0f * (xx + yy), pos.z);
    return m;
}

// Multiplies two row-major 3x4 affine matrices (implicit 4th row [0, 0, 0, 1]) using SSE2 on x86-64.
SkinMatrix3x4 mul_3x4(const SkinMatrix3x4& a, const std::array<glm::vec4, 3>& b) noexcept {
    SkinMatrix3x4 out{};
#if SLW_ARCH_X86_64
    const __m128 b0 = _mm_loadu_ps(&b[0].x);
    const __m128 b1 = _mm_loadu_ps(&b[1].x);
    const __m128 b2 = _mm_loadu_ps(&b[2].x);
    const __m128 w_mask_bits = _mm_castsi128_ps(_mm_setr_epi32(0, 0, 0, -1));

    for (size_t r = 0; r < 3u; ++r) {
        const __m128 ar = _mm_loadu_ps(&a.rows[r].x);
        const __m128 ax = _mm_shuffle_ps(ar, ar, _MM_SHUFFLE(0, 0, 0, 0));
        const __m128 ay = _mm_shuffle_ps(ar, ar, _MM_SHUFFLE(1, 1, 1, 1));
        const __m128 az = _mm_shuffle_ps(ar, ar, _MM_SHUFFLE(2, 2, 2, 2));
        const __m128 aw = _mm_and_ps(ar, w_mask_bits);
        __m128 res = _mm_mul_ps(ax, b0);
        res = _mm_add_ps(res, _mm_mul_ps(ay, b1));
        res = _mm_add_ps(res, _mm_mul_ps(az, b2));
        res = _mm_add_ps(res, aw);
        _mm_storeu_ps(&out.rows[r].x, res);
    }
#else
    for (size_t r = 0; r < 3u; ++r) {
        const glm::vec4& ar = a.rows[r];
        out.rows[r] = ar.x * b[0] + ar.y * b[1] + ar.z * b[2] + glm::vec4(0.0f, 0.0f, 0.0f, ar.w);
    }
#endif
    return out;
}

} // namespace

void sample_anim_clip(const formats::ParsedSkeleton& skel, int32_t anim_idx, float cycle,
                      std::vector<BonePose>& out_pose) {

    if (anim_idx < 0 || static_cast<size_t>(anim_idx) >= skel.anims.size()) {
        fill_rest_pose(skel, false, out_pose);
        return;
    }

    const formats::AnimClip& clip = skel.anims[static_cast<size_t>(anim_idx)];
    fill_rest_pose(skel, clip.is_delta(), out_pose);

    if (clip.track_count == 0u || skel.bones.empty() || clip.bank_index >= skel.track_banks.size()) return;
    const formats::TrackBankBinding& binding = skel.track_banks[clip.bank_index];
    if (!binding.bank) return;
    const formats::AnimTrackBank& bank = *binding.bank;
    if (clip.first_track > bank.tracks.size() || clip.track_count > bank.tracks.size() - clip.first_track) return;

    const bool looping = clip.is_looping();
    const float c = wrap_cycle(cycle, looping);

    uint32_t f0 = 0u;
    uint32_t f1 = 0u;
    float frac = 0.0f;
    if (clip.num_frames > 1u) {
        const float f = c * static_cast<float>(clip.num_frames - 1u);
        f0 = std::min(static_cast<uint32_t>(std::floor(f)), clip.num_frames - 1u);
        f1 = (f0 + 1u < clip.num_frames) ? (f0 + 1u) : (looping ? 0u : (clip.num_frames - 1u));
        frac = f - static_cast<float>(f0);
    }

    const uint32_t end_track = clip.first_track + clip.track_count;
    for (uint32_t ti = clip.first_track; ti < end_track; ++ti) {
        const formats::FlatBoneTrack& track = bank.tracks[ti];
        const int32_t dst_bone = binding.map_bone(track.bone_index);
        if (dst_bone < 0 || static_cast<size_t>(dst_bone) >= out_pose.size()) continue;
        BonePose& bp = out_pose[static_cast<size_t>(dst_bone)];
        const bool apply_as_delta_on_rest = track.is_delta() && !clip.is_delta();

        if (track.has_const_pos()) {
            if (track.pos_offset < bank.positions.size()) {
                const glm::vec3& p = bank.positions[track.pos_offset];
                bp.pos = apply_as_delta_on_rest ? (bp.pos + p) : p;
            }
        } else if (track.has_anim_pos() && clip.num_frames > 0u) {
            if (track.pos_offset <= bank.positions.size() &&
                clip.num_frames <= bank.positions.size() - track.pos_offset) {
                const glm::vec3* pos_ptr = bank.positions.data() + track.pos_offset;
                const glm::vec3 p =
                    (frac <= 1e-5f || f0 == f1) ? pos_ptr[f0] : glm::mix(pos_ptr[f0], pos_ptr[f1], frac);
                bp.pos = apply_as_delta_on_rest ? (bp.pos + p) : p;
            }
        }

        if (track.has_const_rot()) {
            if (track.rot_offset < bank.rotations.size()) {
                const glm::quat q = formats::decode_packed_quat(bank.rotations[track.rot_offset]);
                bp.rot = apply_as_delta_on_rest ? safe_normalize(bp.rot * q) : q;
            }
        } else if (track.has_anim_rot() && clip.num_frames > 0u) {
            if (track.rot_offset <= bank.rotations.size() &&
                clip.num_frames <= bank.rotations.size() - track.rot_offset) {
                const formats::PackedQuat* rot_ptr = bank.rotations.data() + track.rot_offset;
                const glm::quat q0 = formats::decode_packed_quat(rot_ptr[f0]);
                const glm::quat q = (frac <= 1e-5f || f0 == f1)
                                        ? q0
                                        : nlerp_shortest(q0, formats::decode_packed_quat(rot_ptr[f1]), frac);
                bp.rot = apply_as_delta_on_rest ? safe_normalize(bp.rot * q) : q;
            }
        }
    }
}

void evaluate_sequence_pose(const formats::ParsedSkeleton& skel, int32_t seq_idx, float cycle,
                            std::span<const float> pose_params, std::vector<BonePose>& out_pose, uint32_t depth,
                            SkeletonPoseScratch* scratch) {

    if (seq_idx < 0 || static_cast<size_t>(seq_idx) >= skel.sequences.size()) {
        fill_rest_pose(skel, false, out_pose);
        return;
    }

    SkeletonPoseScratch::Level* lvl =
        (scratch && depth < SkeletonPoseScratch::k_max_depth) ? &scratch->levels[depth] : nullptr;

    const formats::SequenceDesc& seq = skel.sequences[static_cast<size_t>(seq_idx)];
    const int32_t gx = std::max(1, seq.group_size[0]);
    const float c = wrap_cycle(cycle, seq.is_looping());

    int32_t x0 = 0, x1 = 0, y0 = 0, y1 = 0;
    float fx = 0.0f, fy = 0.0f;
    resolve_pose_axis(skel, seq, 0, pose_params, x0, x1, fx);
    resolve_pose_axis(skel, seq, 1, pose_params, y0, y1, fy);

    auto get_anim = [&](int32_t x, int32_t y) -> int32_t {
        const size_t idx = static_cast<size_t>(y) * static_cast<size_t>(gx) + static_cast<size_t>(x);
        return (idx < seq.anim_indices.size()) ? seq.anim_indices[idx] : -1;
    };

    const int32_t a00 = get_anim(x0, y0);
    sample_anim_clip(skel, a00, c, out_pose);

    if (x1 != x0 && fx > 1e-5f) {
        std::vector<BonePose> local_row0_right;
        std::vector<BonePose>& row0_right = lvl ? lvl->row0_right : local_row0_right;
        sample_anim_clip(skel, get_anim(x1, y0), c, row0_right);
        blend_poses_trs(out_pose, row0_right, fx);
    }

    if (y1 != y0 && fy > 1e-5f) {
        std::vector<BonePose> local_row1;
        std::vector<BonePose>& row1 = lvl ? lvl->row1 : local_row1;
        sample_anim_clip(skel, get_anim(x0, y1), c, row1);
        if (x1 != x0 && fx > 1e-5f) {
            std::vector<BonePose> local_row1_right;
            std::vector<BonePose>& row1_right = lvl ? lvl->row1_right : local_row1_right;
            sample_anim_clip(skel, get_anim(x1, y1), c, row1_right);
            blend_poses_trs(row1, row1_right, fx);
        }
        blend_poses_trs(out_pose, row1, fy);
    }

    // Apply autolayers (non-recursive guard depth < k_max_autolayer_depth)
    if (depth < SkeletonPoseScratch::k_max_autolayer_depth && !seq.auto_layers.empty()) {
        std::vector<BonePose> local_layer_pose;
        std::vector<BonePose>& layer_pose = lvl ? lvl->layer_pose : local_layer_pose;
        for (const auto& al : seq.auto_layers) {
            if (al.sequence_index < 0 || static_cast<size_t>(al.sequence_index) >= skel.sequences.size() ||
                al.sequence_index == seq_idx) {
                continue;
            }
            const float w = eval_auto_layer_weight(al, c);
            if (w <= 1e-4f) continue;

            float layer_cycle = c;
            if ((al.flags & formats::k_studio_al_pose) != 0u && al.pose_index >= 0 &&
                static_cast<size_t>(al.pose_index) < skel.pose_params.size()) {
                const auto& pp = skel.pose_params[static_cast<size_t>(al.pose_index)];
                const float pv = (static_cast<size_t>(al.pose_index) < pose_params.size())
                                     ? pose_params[static_cast<size_t>(al.pose_index)]
                                     : 0.0f;
                const float span = pp.end - pp.start;
                layer_cycle = (std::abs(span) > 1e-5f) ? std::clamp((pv - pp.start) / span, 0.0f, 1.0f) : 0.0f;
            }

            const auto& al_seq = skel.sequences[static_cast<size_t>(al.sequence_index)];
            evaluate_sequence_pose(skel, al.sequence_index, layer_cycle, pose_params, layer_pose, depth + 1u, scratch);
            if (al_seq.is_delta()) {
                accumulate_delta_pose(out_pose, layer_pose, w, al_seq.bone_weights);
            } else {
                blend_poses_trs(out_pose, layer_pose, w, al_seq.bone_weights);
            }
        }
    }
}

void evaluate_skeleton_pose(const formats::ParsedSkeleton& skel, const AnimEvalParams& params,
                            std::vector<BonePose>& out_pose, SkeletonPoseScratch* scratch) {

    const std::span<const float> pose_span(params.pose_params.data(),
                                           std::min<size_t>(params.pose_param_count, params.pose_params.size()));

    evaluate_sequence_pose(skel, params.sequence, params.cycle, pose_span, out_pose, 0u, scratch);

    const float w = std::clamp(params.blend_weight, 0.0f, 1.0f);
    if (params.prev_sequence >= 0 && params.prev_sequence != params.sequence &&
        static_cast<size_t>(params.prev_sequence) < skel.sequences.size() && w < 0.9999f) {
        std::vector<BonePose> local_prev_pose;
        std::vector<BonePose>& prev_pose =
            (scratch && &out_pose != &scratch->prev_pose) ? scratch->prev_pose : local_prev_pose;
        evaluate_sequence_pose(skel, params.prev_sequence, params.prev_cycle, pose_span, prev_pose, 0u, scratch);
        blend_poses_trs(out_pose, prev_pose, 1.0f - w);
    }

    // Apply Source STUDIO_AUTOPLAY delta layers (e.g. head_rot_z/y/x, spine_rot_z, body_rot_z driven by
    // head_yaw/head_pitch/spine_yaw/body_yaw pose parameters). Skipped for bind-pose evaluation (sequence < 0).
    if (params.sequence >= 0 && static_cast<size_t>(params.sequence) < skel.sequences.size() && !pose_span.empty()) {
        std::vector<BonePose> local_auto_pose;
        std::vector<BonePose>& auto_pose =
            (scratch && &out_pose != &scratch->autoplay_pose) ? scratch->autoplay_pose : local_auto_pose;

        auto apply_autoplay_seq = [&](size_t s) {
            if (static_cast<int32_t>(s) == params.sequence || s >= skel.sequences.size()) return;
            const auto& auto_seq = skel.sequences[s];
            if ((auto_seq.flags & formats::k_studio_autoplay) == 0u || !auto_seq.is_delta()) return;

            // Fast-skip 1D pose-parameter autoplay deltas when their controlling parameter is at neutral 0.
            const int32_t p0 = auto_seq.param_index[0];
            if (p0 >= 0 && auto_seq.param_index[1] < 0 && auto_seq.group_size[1] <= 1) {
                const float pv =
                    (static_cast<size_t>(p0) < pose_span.size()) ? pose_span[static_cast<size_t>(p0)] : 0.0f;
                float p_start = auto_seq.param_start[0];
                float p_end = auto_seq.param_end[0];
                if (std::abs(p_end - p_start) <= 1e-5f && static_cast<size_t>(p0) < skel.pose_params.size()) {
                    p_start = skel.pose_params[static_cast<size_t>(p0)].start;
                    p_end = skel.pose_params[static_cast<size_t>(p0)].end;
                }
                const float lo = std::min(p_start, p_end);
                const float hi = std::max(p_start, p_end);
                if (lo < 0.0f && hi > 0.0f && std::abs(pv) <= 1e-4f) {
                    return;
                }
            }

            evaluate_sequence_pose(skel, static_cast<int32_t>(s), 0.0f, pose_span, auto_pose, 1u, scratch);
            accumulate_delta_pose(out_pose, auto_pose, 1.0f, auto_seq.bone_weights);
        };

        if (skel.autoplay_delta_cache_built) {
            for (const int32_t s : skel.autoplay_delta_sequences) {
                if (s >= 0) apply_autoplay_seq(static_cast<size_t>(s));
            }
        } else {
            for (size_t s = 0; s < skel.sequences.size(); ++s) {
                apply_autoplay_seq(s);
            }
        }
    }
}

void compute_skin_matrices(const formats::ParsedSkeleton& skel, std::span<const BonePose> local_poses,
                           std::vector<SkinMatrix3x4>& out_matrices, SkeletonPoseScratch* scratch) {

    const size_t n = skel.bones.size();
    out_matrices.resize(n);
    if (n == 0u) return;

    std::vector<SkinMatrix3x4> local_world_mats;
    std::vector<SkinMatrix3x4>& world_mats = scratch ? scratch->world_mats : local_world_mats;
    world_mats.resize(n);

    // Fast iterative path when bones are topologically ordered (parent < b, true for HL2 MDLs).
    bool is_topo = true;
    for (size_t b = 0; b < n; ++b) {
        const int32_t parent = skel.bones[b].parent;
        if (parent >= 0 && static_cast<size_t>(parent) >= b) {
            is_topo = false;
            break;
        }
    }

    if (is_topo) {
        const size_t pose_n = local_poses.size();
        for (size_t b = 0; b < n; ++b) {
            const BonePose lp = (b < pose_n) ? local_poses[b] : BonePose{ skel.bones[b].pos, skel.bones[b].quat };
            const SkinMatrix3x4 local_m = trs_to_mat3x4(lp.pos, lp.rot);
            const int32_t parent = skel.bones[b].parent;
            if (parent >= 0) {
                world_mats[b] = mul_3x4(world_mats[static_cast<size_t>(parent)], local_m.rows);
            } else {
                world_mats[b] = local_m;
            }
            out_matrices[b] = mul_3x4(world_mats[b], skel.bones[b].pose_to_bone);
        }
        return;
    }

    // Fallback for non-topological/cyclic skeletons: 0 = unvisited, 1 = visiting, 2 = computed
    std::vector<uint8_t> local_state;
    std::vector<uint8_t>& state = scratch ? scratch->visit_state : local_state;
    state.assign(n, 0u);

    auto compute_world = [&](auto& self, size_t b) -> const SkinMatrix3x4& {
        if (state[b] != 0u) return world_mats[b];
        state[b] = 1u;
        const BonePose& lp =
            (b < local_poses.size()) ? local_poses[b] : BonePose{ skel.bones[b].pos, skel.bones[b].quat };
        const SkinMatrix3x4 local_m = trs_to_mat3x4(lp.pos, lp.rot);
        const int32_t parent = skel.bones[b].parent;
        if (parent >= 0 && static_cast<size_t>(parent) < n && static_cast<size_t>(parent) != b) {
            world_mats[b] = mul_3x4(self(self, static_cast<size_t>(parent)), local_m.rows);
        } else {
            world_mats[b] = local_m;
        }
        state[b] = 2u;
        return world_mats[b];
    };

    for (size_t b = 0; b < n; ++b) {
        if (state[b] == 0u) compute_world(compute_world, b);
    }

    for (size_t b = 0; b < n; ++b) {
        out_matrices[b] = mul_3x4(world_mats[b], skel.bones[b].pose_to_bone);
    }
}

void evaluate_skeleton_skin_matrices(const formats::ParsedSkeleton& skel, const AnimEvalParams& params,
                                     std::vector<SkinMatrix3x4>& out_matrices, SkeletonPoseScratch* scratch) {

    std::vector<BonePose> local_buf;
    std::vector<BonePose>& pose = scratch ? scratch->pose : local_buf;
    evaluate_skeleton_pose(skel, params, pose, scratch);
    compute_skin_matrices(skel, pose, out_matrices, scratch);
}

void compute_rope_skin_matrices(const formats::ParsedSkeleton& skel, std::span<const glm::vec3> points,
                                std::span<SkinMatrix3x4> matrices) noexcept {
    const size_t count = skel.bones.size();
    if (count < 2u || points.size() != count || matrices.size() < count) return;
    for (size_t i = 0u; i < count; ++i) {
        const size_t before = i == 0u ? 0u : i - 1u;
        const size_t after = std::min(i + 1u, count - 1u);
        glm::vec3 from = skel.bones[after].pos - skel.bones[before].pos;
        glm::vec3 to = points[after] - points[before];
        glm::quat rotation(1.0f, 0.0f, 0.0f, 0.0f);
        if (glm::length(from) > 1e-5f && glm::length(to) > 1e-5f) {
            from = glm::normalize(from);
            to = glm::normalize(to);
            const float d = glm::clamp(glm::dot(from, to), -1.0f, 1.0f);
            if (d < -0.9999f) {
                const glm::vec3 axis = glm::normalize(glm::cross(
                    from, std::abs(from.z) < 0.9f ? glm::vec3(0.0f, 0.0f, 1.0f) : glm::vec3(1.0f, 0.0f, 0.0f)));
                rotation = glm::quat(0.0f, axis.x, axis.y, axis.z);
            } else {
                const glm::vec3 axis = glm::cross(from, to);
                rotation = glm::normalize(glm::quat(1.0f + d, axis.x, axis.y, axis.z));
            }
        }
        glm::mat4 matrix = glm::mat4_cast(rotation);
        matrix[3] = glm::vec4(points[i] - rotation * skel.bones[i].pos, 1.0f);
        for (int row = 0; row < 3; ++row) {
            matrices[i].rows[static_cast<size_t>(row)] =
                glm::vec4(matrix[0][row], matrix[1][row], matrix[2][row], matrix[3][row]);
        }
    }
}

} // namespace slw::scene
