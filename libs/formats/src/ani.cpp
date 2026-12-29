#include "slw/formats/ani.hpp"

#include "slw/core/binary_reader.hpp"
#include "slw/core/log.hpp"
#include "slw/core/string_util.hpp"

#include <glm/geometric.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <unordered_set>

namespace slw::formats {

namespace {

std::string normalize_model_path(std::string_view path) {
    std::string out = util::to_lower_ascii(path);
    util::normalize_slashes_in_place(out);
    while (!out.empty() && out.front() == '/')
        out.erase(out.begin());
    return out;
}

glm::vec3 decode_vector48(std::span<const std::byte> data, size_t offset) noexcept {
    const uint16_t hx = util::read_le<uint16_t>(data, offset + 0);
    const uint16_t hy = util::read_le<uint16_t>(data, offset + 2);
    const uint16_t hz = util::read_le<uint16_t>(data, offset + 4);
    return glm::vec3(decode_float16(hx), decode_float16(hy), decode_float16(hz));
}

// Linear-time cursor over a Source Engine RLE mstudioanimvalue_t stream for sequential frames 0..N-1.
struct RleAnimCursor {
    std::span<const std::byte> data;
    size_t pos = 0;
    uint8_t valid = 0;
    uint8_t total = 0;
    uint32_t span_frame = 0;
    uint32_t steps = 0;
    bool active = false;

    void init(std::span<const std::byte> anim_data, size_t start_offset) noexcept {
        data = anim_data;
        pos = start_offset;
        valid = 0;
        total = 0;
        span_frame = 0;
        steps = 0;
        active = util::has_range(data, pos, 2u);
        if (active) {
            valid = std::to_integer<uint8_t>(data[pos + 0]);
            total = std::to_integer<uint8_t>(data[pos + 1]);
            if (total == 0u) active = false;
        }
    }

    int16_t next() noexcept {
        if (!active) return 0;
        constexpr uint32_t k_max_steps = 16384u;
        while (span_frame >= static_cast<uint32_t>(total)) {
            span_frame -= static_cast<uint32_t>(total);
            const size_t advance = static_cast<size_t>(valid + 1u) * 2u;
            if (++steps >= k_max_steps || advance > data.size() - pos) {
                active = false;
                return 0;
            }
            pos += advance;
            if (!util::has_range(data, pos, 2u)) {
                active = false;
                return 0;
            }
            valid = std::to_integer<uint8_t>(data[pos + 0]);
            total = std::to_integer<uint8_t>(data[pos + 1]);
            if (total == 0u) {
                active = false;
                return 0;
            }
        }
        int16_t value = 0;
        if (valid != 0u) {
            const uint32_t sample_idx =
                (span_frame < static_cast<uint32_t>(valid)) ? span_frame : static_cast<uint32_t>(valid - 1u);
            const size_t val_off = pos + static_cast<size_t>(sample_idx + 1u) * 2u;
            if (util::has_range(data, val_off, 2u)) {
                value = util::read_le<int16_t>(data, val_off);
            } else {
                active = false;
            }
        }
        ++span_frame;
        return value;
    }
};

// Legacy mstudioanim_t flags (studio.h)
constexpr uint8_t k_anim_raw_pos = 0x01u;
constexpr uint8_t k_anim_raw_rot = 0x02u;
constexpr uint8_t k_anim_anim_pos = 0x04u;
constexpr uint8_t k_anim_anim_rot = 0x08u;
constexpr uint8_t k_anim_delta = 0x10u;
constexpr uint8_t k_anim_raw_rot2 = 0x20u;

// Decodes a legacy mstudioanim_t linked list for a frame range [frame_offset, frame_offset + local_frames).
// Appends/merges into per_bone_tracks indexed by bone_index.
void decode_legacy_anim_section(std::span<const std::byte> anim_data, size_t section_offset,
                                const std::vector<BoneDesc>& bones, uint32_t total_frames, uint32_t frame_offset,
                                uint32_t local_frames, bool anim_is_delta, std::vector<BoneAnimTrack>& per_bone_tracks,
                                std::vector<uint8_t>& bone_touched) {

    if (bones.empty() || local_frames == 0u || !util::has_range(anim_data, section_offset, 4u)) {
        return;
    }

    size_t cursor = section_offset;
    const size_t max_nodes = bones.size() + 4u;

    for (size_t iter = 0; iter < max_nodes; ++iter) {
        if (!util::has_range(anim_data, cursor, 4u)) break;
        const uint8_t bone_idx = std::to_integer<uint8_t>(anim_data[cursor + 0]);
        const uint8_t flags = std::to_integer<uint8_t>(anim_data[cursor + 1]);
        const int16_t next_offset = util::read_le<int16_t>(anim_data, cursor + 2);

        if (bone_idx == 255u) break;

        if (bone_idx < bones.size()) {
            const BoneDesc& bone = bones[bone_idx];
            const bool is_delta = anim_is_delta || ((flags & k_anim_delta) != 0u);
            BoneAnimTrack& track = per_bone_tracks[bone_idx];
            track.bone_index = bone_idx;
            track.is_delta = is_delta;
            bone_touched[bone_idx] = 1u;

            size_t payload = cursor + 4u;

            // 1. Rotation comes first in Source mstudioanim_t
            if ((flags & k_anim_raw_rot2) != 0u) {
                if (util::has_range(anim_data, payload, 8u)) {
                    const glm::quat q = decode_quaternion64(util::read_le<uint64_t>(anim_data, payload));
                    if (total_frames == local_frames && frame_offset == 0u && track.rotations.empty()) {
                        track.rotations.push_back(q);
                    } else {
                        if (track.rotations.size() < total_frames) {
                            const glm::quat fill = is_delta ? glm::quat(1.0f, 0.0f, 0.0f, 0.0f) : bone.quat;
                            track.rotations.resize(total_frames, fill);
                        }
                        for (uint32_t f = 0; f < local_frames && (frame_offset + f) < total_frames; ++f) {
                            track.rotations[frame_offset + f] = q;
                        }
                    }
                    payload += 8u;
                }
            } else if ((flags & k_anim_raw_rot) != 0u) {
                if (util::has_range(anim_data, payload, 6u)) {
                    const uint16_t x = util::read_le<uint16_t>(anim_data, payload + 0);
                    const uint16_t y = util::read_le<uint16_t>(anim_data, payload + 2);
                    const uint16_t zw = util::read_le<uint16_t>(anim_data, payload + 4);
                    const glm::quat q = decode_quaternion48(x, y, zw);
                    if (total_frames == local_frames && frame_offset == 0u && track.rotations.empty()) {
                        track.rotations.push_back(q);
                    } else {
                        if (track.rotations.size() < total_frames) {
                            const glm::quat fill = is_delta ? glm::quat(1.0f, 0.0f, 0.0f, 0.0f) : bone.quat;
                            track.rotations.resize(total_frames, fill);
                        }
                        for (uint32_t f = 0; f < local_frames && (frame_offset + f) < total_frames; ++f) {
                            track.rotations[frame_offset + f] = q;
                        }
                    }
                    payload += 6u;
                }
            } else if ((flags & k_anim_anim_rot) != 0u) {
                if (util::has_range(anim_data, payload, 6u)) {
                    const int16_t off_x = util::read_le<int16_t>(anim_data, payload + 0);
                    const int16_t off_y = util::read_le<int16_t>(anim_data, payload + 2);
                    const int16_t off_z = util::read_le<int16_t>(anim_data, payload + 4);
                    if (track.rotations.size() < total_frames) {
                        const glm::quat fill = is_delta ? glm::quat(1.0f, 0.0f, 0.0f, 0.0f) : bone.quat;
                        track.rotations.resize(total_frames, fill);
                    }
                    RleAnimCursor cur_x;
                    RleAnimCursor cur_y;
                    RleAnimCursor cur_z;
                    if (off_x > 0) cur_x.init(anim_data, payload + static_cast<size_t>(off_x));
                    if (off_y > 0) cur_y.init(anim_data, payload + static_cast<size_t>(off_y));
                    if (off_z > 0) cur_z.init(anim_data, payload + static_cast<size_t>(off_z));
                    const glm::vec3 base_euler = is_delta ? glm::vec3(0.0f) : bone.rot;
                    for (uint32_t f = 0; f < local_frames && (frame_offset + f) < total_frames; ++f) {
                        glm::vec3 euler = base_euler;
                        if (off_x > 0) euler.x += static_cast<float>(cur_x.next()) * bone.rot_scale.x;
                        if (off_y > 0) euler.y += static_cast<float>(cur_y.next()) * bone.rot_scale.y;
                        if (off_z > 0) euler.z += static_cast<float>(cur_z.next()) * bone.rot_scale.z;
                        track.rotations[frame_offset + f] = radian_euler_to_quat(euler);
                    }
                    payload += 6u;
                }
            }

            // 2. Position comes second in Source mstudioanim_t
            if ((flags & k_anim_raw_pos) != 0u) {
                if (util::has_range(anim_data, payload, 6u)) {
                    const glm::vec3 p = decode_vector48(anim_data, payload);
                    if (total_frames == local_frames && frame_offset == 0u && track.positions.empty()) {
                        track.positions.push_back(p);
                    } else {
                        if (track.positions.size() < total_frames) {
                            const glm::vec3 fill = is_delta ? glm::vec3(0.0f) : bone.pos;
                            track.positions.resize(total_frames, fill);
                        }
                        for (uint32_t f = 0; f < local_frames && (frame_offset + f) < total_frames; ++f) {
                            track.positions[frame_offset + f] = p;
                        }
                    }
                    payload += 6u;
                }
            } else if ((flags & k_anim_anim_pos) != 0u) {
                if (util::has_range(anim_data, payload, 6u)) {
                    const int16_t off_x = util::read_le<int16_t>(anim_data, payload + 0);
                    const int16_t off_y = util::read_le<int16_t>(anim_data, payload + 2);
                    const int16_t off_z = util::read_le<int16_t>(anim_data, payload + 4);
                    if (track.positions.size() < total_frames) {
                        const glm::vec3 fill = is_delta ? glm::vec3(0.0f) : bone.pos;
                        track.positions.resize(total_frames, fill);
                    }
                    RleAnimCursor cur_x;
                    RleAnimCursor cur_y;
                    RleAnimCursor cur_z;
                    if (off_x > 0) cur_x.init(anim_data, payload + static_cast<size_t>(off_x));
                    if (off_y > 0) cur_y.init(anim_data, payload + static_cast<size_t>(off_y));
                    if (off_z > 0) cur_z.init(anim_data, payload + static_cast<size_t>(off_z));
                    const glm::vec3 base_pos = is_delta ? glm::vec3(0.0f) : bone.pos;
                    for (uint32_t f = 0; f < local_frames && (frame_offset + f) < total_frames; ++f) {
                        glm::vec3 p = base_pos;
                        if (off_x > 0) p.x += static_cast<float>(cur_x.next()) * bone.pos_scale.x;
                        if (off_y > 0) p.y += static_cast<float>(cur_y.next()) * bone.pos_scale.y;
                        if (off_z > 0) p.z += static_cast<float>(cur_z.next()) * bone.pos_scale.z;
                        track.positions[frame_offset + f] = p;
                    }
                    payload += 6u;
                }
            }
        }

        if (next_offset <= 0) break;
        const size_t next_pos = cursor + static_cast<size_t>(next_offset);
        if (next_pos <= cursor || next_pos >= anim_data.size()) break;
        cursor = next_pos;
    }
}

// Decodes STUDIO_FRAMEANIM (mstudio_frame_anim_t) used in some Source v48+ models.
void decode_frame_anim_section(std::span<const std::byte> anim_data, size_t section_offset,
                               const std::vector<BoneDesc>& bones, uint32_t total_frames, uint32_t frame_offset,
                               uint32_t local_frames, bool anim_is_delta, std::vector<BoneAnimTrack>& per_bone_tracks,
                               std::vector<uint8_t>& bone_touched) {

    constexpr size_t k_frame_anim_header_size = 20;
    if (bones.empty() || local_frames == 0u ||
        !util::has_range(anim_data, section_offset, k_frame_anim_header_size + bones.size())) {
        return;
    }

    const int32_t constants_off = util::read_le<int32_t>(anim_data, section_offset + 0);
    const int32_t frame_off = util::read_le<int32_t>(anim_data, section_offset + 4);
    const int32_t frame_len = util::read_le<int32_t>(anim_data, section_offset + 8);
    if (frame_len < 0) return;

    const size_t flags_base = section_offset + k_frame_anim_header_size;

    constexpr uint8_t k_frame_anim_pos = 0x01u;     // STUDIO_FRAME_RAWPOS: per-frame Vector48
    constexpr uint8_t k_frame_anim_rot = 0x02u;     // STUDIO_FRAME_RAWROT: per-frame Quaternion48
    constexpr uint8_t k_frame_const_pos = 0x04u;    // STUDIO_FRAME_CONST_POS: constant Vector48
    constexpr uint8_t k_frame_const_rot = 0x08u;    // STUDIO_FRAME_CONST_ROT: constant Quaternion48
    constexpr uint8_t k_frame_full_anim_pos = 0x10u; // STUDIO_FRAME_FULLANIMPOS: per-frame Vector (12 bytes)
    constexpr uint8_t k_frame_const_pos2 = 0x20u;   // STUDIO_FRAME_CONST_POS2: constant Vector (12 bytes)
    constexpr uint8_t k_frame_const_rot2 = 0x40u;   // STUDIO_FRAME_CONST_ROT2: constant Quaternion64 (8 bytes)
    constexpr uint8_t k_frame_anim_rot2 = 0x80u;    // STUDIO_FRAME_ANIM_ROT2: per-frame Quaternion64 (8 bytes)

    // 1. Constants block
    if (constants_off > 0) {
        size_t c_pos = section_offset + static_cast<size_t>(constants_off);
        for (size_t b = 0; b < bones.size(); ++b) {
            const uint8_t bf = std::to_integer<uint8_t>(anim_data[flags_base + b]);
            BoneAnimTrack& track = per_bone_tracks[b];
            if ((bf & (k_frame_const_rot | k_frame_const_rot2)) != 0u) {
                glm::quat q(1.0f, 0.0f, 0.0f, 0.0f);
                if ((bf & k_frame_const_rot2) != 0u && util::has_range(anim_data, c_pos, 8u)) {
                    q = decode_quaternion64(util::read_le<uint64_t>(anim_data, c_pos));
                    c_pos += 8u;
                } else if ((bf & k_frame_const_rot) != 0u && util::has_range(anim_data, c_pos, 6u)) {
                    q = decode_quaternion48(util::read_le<uint16_t>(anim_data, c_pos + 0),
                                            util::read_le<uint16_t>(anim_data, c_pos + 2),
                                            util::read_le<uint16_t>(anim_data, c_pos + 4));
                    c_pos += 6u;
                }
                track.bone_index = static_cast<uint16_t>(b);
                track.is_delta = anim_is_delta;
                bone_touched[b] = 1u;
                if (total_frames == local_frames && frame_offset == 0u && track.rotations.empty()) {
                    track.rotations.push_back(q);
                } else {
                    if (track.rotations.size() < total_frames) {
                        track.rotations.resize(total_frames,
                                               anim_is_delta ? glm::quat(1.0f, 0.0f, 0.0f, 0.0f) : bones[b].quat);
                    }
                    for (uint32_t f = 0; f < local_frames && (frame_offset + f) < total_frames; ++f) {
                        track.rotations[frame_offset + f] = q;
                    }
                }
            }
            if ((bf & (k_frame_const_pos | k_frame_const_pos2)) != 0u) {
                glm::vec3 p(0.0f);
                if ((bf & k_frame_const_pos2) != 0u && util::has_range(anim_data, c_pos, 12u)) {
                    p = glm::vec3(util::read_le<float>(anim_data, c_pos + 0),
                                  util::read_le<float>(anim_data, c_pos + 4),
                                  util::read_le<float>(anim_data, c_pos + 8));
                    c_pos += 12u;
                } else if ((bf & k_frame_const_pos) != 0u && util::has_range(anim_data, c_pos, 6u)) {
                    p = decode_vector48(anim_data, c_pos);
                    c_pos += 6u;
                }
                track.bone_index = static_cast<uint16_t>(b);
                track.is_delta = anim_is_delta;
                bone_touched[b] = 1u;
                if (total_frames == local_frames && frame_offset == 0u && track.positions.empty()) {
                    track.positions.push_back(p);
                } else {
                    if (track.positions.size() < total_frames) {
                        track.positions.resize(total_frames, anim_is_delta ? glm::vec3(0.0f) : bones[b].pos);
                    }
                    for (uint32_t f = 0; f < local_frames && (frame_offset + f) < total_frames; ++f) {
                        track.positions[frame_offset + f] = p;
                    }
                }
            }
        }
    }

    // 2. Per-frame block
    if (frame_off > 0 && frame_len > 0) {
        for (uint32_t f = 0; f < local_frames && (frame_offset + f) < total_frames; ++f) {
            size_t f_pos = section_offset + static_cast<size_t>(frame_off) +
                           static_cast<size_t>(f) * static_cast<size_t>(frame_len);
            if (!util::has_range(anim_data, f_pos, static_cast<size_t>(frame_len))) break;
            for (size_t b = 0; b < bones.size(); ++b) {
                const uint8_t bf = std::to_integer<uint8_t>(anim_data[flags_base + b]);
                BoneAnimTrack& track = per_bone_tracks[b];
                if ((bf & (k_frame_anim_rot | k_frame_anim_rot2)) != 0u) {
                    glm::quat q(1.0f, 0.0f, 0.0f, 0.0f);
                    if ((bf & k_frame_anim_rot2) != 0u && util::has_range(anim_data, f_pos, 8u)) {
                        q = decode_quaternion64(util::read_le<uint64_t>(anim_data, f_pos));
                        f_pos += 8u;
                    } else if ((bf & k_frame_anim_rot) != 0u && util::has_range(anim_data, f_pos, 6u)) {
                        q = decode_quaternion48(util::read_le<uint16_t>(anim_data, f_pos + 0),
                                                util::read_le<uint16_t>(anim_data, f_pos + 2),
                                                util::read_le<uint16_t>(anim_data, f_pos + 4));
                        f_pos += 6u;
                    }
                    track.bone_index = static_cast<uint16_t>(b);
                    track.is_delta = anim_is_delta;
                    bone_touched[b] = 1u;
                    if (track.rotations.size() < total_frames) {
                        track.rotations.resize(total_frames,
                                               anim_is_delta ? glm::quat(1.0f, 0.0f, 0.0f, 0.0f) : bones[b].quat);
                    }
                    track.rotations[frame_offset + f] = q;
                }
                if ((bf & (k_frame_anim_pos | k_frame_full_anim_pos)) != 0u) {
                    glm::vec3 p(0.0f);
                    if ((bf & k_frame_full_anim_pos) != 0u && util::has_range(anim_data, f_pos, 12u)) {
                        p = glm::vec3(util::read_le<float>(anim_data, f_pos + 0),
                                      util::read_le<float>(anim_data, f_pos + 4),
                                      util::read_le<float>(anim_data, f_pos + 8));
                        f_pos += 12u;
                    } else if ((bf & k_frame_anim_pos) != 0u && util::has_range(anim_data, f_pos, 6u)) {
                        p = decode_vector48(anim_data, f_pos);
                        f_pos += 6u;
                    }
                    track.bone_index = static_cast<uint16_t>(b);
                    track.is_delta = anim_is_delta;
                    bone_touched[b] = 1u;
                    if (track.positions.size() < total_frames) {
                        track.positions.resize(total_frames, anim_is_delta ? glm::vec3(0.0f) : bones[b].pos);
                    }
                    track.positions[frame_offset + f] = p;
                }
            }
        }
    }
}

// Appends a decoded BoneAnimTrack into a flat AnimTrackBank, collapsing constant multi-frame channels
// and quantizing rotations to 8-byte smallest-3 PackedQuat.
bool append_track_to_bank(AnimTrackBank& bank, const BoneAnimTrack& src, uint32_t num_frames) {
    FlatBoneTrack ft{};
    ft.bone_index = src.bone_index;
    if (src.is_delta) ft.flags |= k_track_flag_delta;

    // Position channel (collapse constant multi-frame tracks to 1 key; reject NaN as non-constant)
    if (src.positions.size() == 1u) {
        if (bank.positions.size() < UINT32_MAX) {
            ft.flags |= k_track_flag_const_pos;
            ft.pos_offset = static_cast<uint32_t>(bank.positions.size());
            bank.positions.push_back(src.positions[0]);
        }
    } else if (src.positions.size() >= num_frames && num_frames > 0u) {
        bool all_equal = true;
        const glm::vec3& p0 = src.positions[0];
        for (uint32_t f = 1u; f < num_frames; ++f) {
            const glm::vec3 d = src.positions[f] - p0;
            if (!(glm::dot(d, d) <= 1e-8f)) {
                all_equal = false;
                break;
            }
        }
        const uint32_t need = all_equal ? 1u : num_frames;
        if (need <= UINT32_MAX - bank.positions.size()) {
            ft.pos_offset = static_cast<uint32_t>(bank.positions.size());
            if (all_equal) {
                ft.flags |= k_track_flag_const_pos;
                bank.positions.push_back(p0);
            } else {
                ft.flags |= k_track_flag_anim_pos;
                bank.positions.insert(bank.positions.end(), src.positions.begin(),
                                      src.positions.begin() + static_cast<ptrdiff_t>(num_frames));
            }
        }
    }

    // Rotation channel (collapse constant multi-frame tracks to 1 key, quantize to PackedQuat)
    if (src.rotations.size() == 1u) {
        if (bank.rotations.size() < UINT32_MAX) {
            ft.flags |= k_track_flag_const_rot;
            ft.rot_offset = static_cast<uint32_t>(bank.rotations.size());
            bank.rotations.push_back(encode_packed_quat(src.rotations[0]));
        }
    } else if (src.rotations.size() >= num_frames && num_frames > 0u) {
        bool all_equal = true;
        const glm::quat& q0 = src.rotations[0];
        for (uint32_t f = 1u; f < num_frames; ++f) {
            if (!(std::abs(glm::dot(q0, src.rotations[f])) >= 0.9999995f)) {
                all_equal = false;
                break;
            }
        }
        const uint32_t need = all_equal ? 1u : num_frames;
        if (need <= UINT32_MAX - bank.rotations.size()) {
            ft.rot_offset = static_cast<uint32_t>(bank.rotations.size());
            if (all_equal) {
                ft.flags |= k_track_flag_const_rot;
                bank.rotations.push_back(encode_packed_quat(q0));
            } else {
                ft.flags |= k_track_flag_anim_rot;
                for (uint32_t f = 0u; f < num_frames; ++f) {
                    bank.rotations.push_back(encode_packed_quat(src.rotations[f]));
                }
            }
        }
    }

    if ((ft.flags &
         (k_track_flag_const_pos | k_track_flag_anim_pos | k_track_flag_const_rot | k_track_flag_anim_rot)) == 0u) {
        return false;
    }
    bank.tracks.push_back(ft);
    return true;
}

// Merges an included model's pose_params, anims, and sequences into dst, sharing AnimTrackBanks
// via shared_ptr with composed per-bank bone_remap tables (zero keyframe copies).
void merge_included_skeleton(ParsedSkeleton& dst, const ParsedSkeleton& src) {
    // 1. Build src bone -> dst bone map by case-insensitive bone name.
    std::vector<int32_t> bone_map(src.bones.size(), -1);
    for (size_t sb = 0; sb < src.bones.size(); ++sb) {
        bone_map[sb] = dst.find_bone(src.bones[sb].name);
    }

    // Source keeps the first definition and drops attachments without a matching root bone.
    for (const auto& attachment : src.attachments) {
        if (dst.attachments.size() >= k_max_model_attachments) break;
        if (attachment.bone < 0 || static_cast<size_t>(attachment.bone) >= bone_map.size()) continue;
        const int32_t bone = bone_map[static_cast<size_t>(attachment.bone)];
        if (bone < 0 || dst.find_attachment(attachment.name) >= 0) continue;
        dst.attachments.push_back(attachment);
        dst.attachments.back().bone = bone;
    }

    // 2. Merge pose parameters (deduplicate by name).
    std::vector<int32_t> pose_map(src.pose_params.size(), -1);
    for (size_t sp = 0; sp < src.pose_params.size(); ++sp) {
        const int32_t existing = dst.find_pose_param(src.pose_params[sp].name);
        if (existing >= 0) {
            pose_map[sp] = existing;
        } else {
            pose_map[sp] = static_cast<int32_t>(dst.pose_params.size());
            dst.pose_params.push_back(src.pose_params[sp]);
        }
    }

    // 3. Share src's track_banks by composing each bank's bone_remap through src->dst bone_map.
    const uint32_t bank_base = static_cast<uint32_t>(dst.track_banks.size());
    dst.track_banks.reserve(dst.track_banks.size() + src.track_banks.size());
    for (const TrackBankBinding& sb : src.track_banks) {
        TrackBankBinding binding{};
        binding.bank = sb.bank;
        if (sb.bone_remap.empty()) {
            binding.bone_remap.resize(bone_map.size(), -1);
            for (size_t i = 0; i < bone_map.size(); ++i) {
                binding.bone_remap[i] = static_cast<int16_t>(bone_map[i]);
            }
        } else {
            binding.bone_remap.resize(sb.bone_remap.size(), -1);
            for (size_t i = 0; i < sb.bone_remap.size(); ++i) {
                const int16_t mid = sb.bone_remap[i];
                if (mid >= 0 && static_cast<size_t>(mid) < bone_map.size()) {
                    binding.bone_remap[i] = static_cast<int16_t>(bone_map[static_cast<size_t>(mid)]);
                }
            }
        }
        dst.track_banks.push_back(std::move(binding));
    }

    // 4. Append remapped AnimClip headers (O(1) per clip, zero track data copied).
    const int32_t anim_base = static_cast<int32_t>(dst.anims.size());
    dst.anims.reserve(dst.anims.size() + src.anims.size());
    for (const AnimClip& sc : src.anims) {
        AnimClip dc = sc;
        if (dc.track_count > 0u) {
            dc.bank_index = bank_base + sc.bank_index;
        } else {
            dc.bank_index = 0u;
            dc.first_track = 0u;
        }
        dst.anims.push_back(std::move(dc));
    }

    // 4. Append remapped SequenceDescs (skip duplicates already defined locally or earlier).
    const int32_t seq_base = static_cast<int32_t>(dst.sequences.size());
    std::vector<int32_t> seq_map(src.sequences.size(), -1);

    for (size_t ss = 0; ss < src.sequences.size(); ++ss) {
        const SequenceDesc& s_seq = src.sequences[ss];
        const int32_t existing = dst.find_sequence(s_seq.name);
        if (existing >= 0) {
            seq_map[ss] = existing;
            continue;
        }

        SequenceDesc d_seq = s_seq;
        d_seq.source_model = s_seq.source_model.empty() ? src.model_path : s_seq.source_model;
        for (int32_t& a_idx : d_seq.anim_indices) {
            if (a_idx >= 0 && static_cast<size_t>(a_idx) < src.anims.size()) {
                a_idx = anim_base + a_idx;
            } else {
                a_idx = -1;
            }
        }
        for (int32_t& p_idx : d_seq.param_index) {
            if (p_idx >= 0 && static_cast<size_t>(p_idx) < pose_map.size()) {
                p_idx = pose_map[static_cast<size_t>(p_idx)];
            } else {
                p_idx = -1;
            }
        }
        if (d_seq.cycle_pose_index >= 0 && static_cast<size_t>(d_seq.cycle_pose_index) < pose_map.size()) {
            d_seq.cycle_pose_index = pose_map[static_cast<size_t>(d_seq.cycle_pose_index)];
        } else {
            d_seq.cycle_pose_index = -1;
        }

        if (!s_seq.bone_weights.empty()) {
            d_seq.bone_weights.assign(dst.bones.size(), 0.0f);
            for (size_t sb = 0; sb < s_seq.bone_weights.size() && sb < bone_map.size(); ++sb) {
                const int32_t db = bone_map[sb];
                if (db >= 0 && static_cast<size_t>(db) < d_seq.bone_weights.size()) {
                    d_seq.bone_weights[static_cast<size_t>(db)] = s_seq.bone_weights[sb];
                }
            }
        }

        seq_map[ss] = static_cast<int32_t>(dst.sequences.size());
        dst.sequences.push_back(std::move(d_seq));
    }

    // 5. Patch autolayer sequence/pose indices on the newly appended sequences.
    for (size_t ds = static_cast<size_t>(seq_base); ds < dst.sequences.size(); ++ds) {
        for (AutoLayerDesc& al : dst.sequences[ds].auto_layers) {
            if (al.sequence_index >= 0 && static_cast<size_t>(al.sequence_index) < seq_map.size()) {
                al.sequence_index = seq_map[static_cast<size_t>(al.sequence_index)];
            } else {
                al.sequence_index = -1;
            }
            if (al.pose_index >= 0 && static_cast<size_t>(al.pose_index) < pose_map.size()) {
                al.pose_index = pose_map[static_cast<size_t>(al.pose_index)];
            } else {
                al.pose_index = -1;
            }
        }
    }

    dst.included_model_count += 1u;
}

} // namespace

PackedQuat encode_packed_quat(const glm::quat& q_in) noexcept {
    constexpr float k_sqrt2 = 1.4142135623730950488f;
    constexpr uint32_t k_q20_max = (1u << 20u) - 1u;

    const float len = glm::length(q_in);
    const glm::quat q = (len > 1e-6f) ? (q_in / len) : glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
    float c[4] = { q.x, q.y, q.z, q.w };

    uint32_t max_idx = 0u;
    float max_abs = std::abs(c[0]);
    for (uint32_t i = 1u; i < 4u; ++i) {
        const float a = std::abs(c[i]);
        if (a > max_abs) {
            max_abs = a;
            max_idx = i;
        }
    }
    if (c[max_idx] < 0.0f) {
        for (float& v : c)
            v = -v;
    }

    uint32_t u[3]{};
    uint32_t k = 0u;
    for (uint32_t i = 0u; i < 4u; ++i) {
        if (i == max_idx) continue;
        const float scaled = std::clamp(c[i] * k_sqrt2, -1.0f, 1.0f);
        const long rounded = std::lround((scaled * 0.5f + 0.5f) * static_cast<float>(k_q20_max));
        u[k++] = static_cast<uint32_t>(std::clamp<long>(rounded, 0L, static_cast<long>(k_q20_max)));
    }

    const uint64_t bits = (static_cast<uint64_t>(max_idx) << 60u) | (static_cast<uint64_t>(u[2]) << 40u) |
                          (static_cast<uint64_t>(u[1]) << 20u) | static_cast<uint64_t>(u[0]);
    return PackedQuat{ bits };
}

glm::quat decode_packed_quat(PackedQuat pq) noexcept {
    constexpr float k_inv_sqrt2 = 0.7071067811865475244f;
    constexpr uint32_t k_q20_max = (1u << 20u) - 1u;
    constexpr float k_scale = (2.0f / static_cast<float>(k_q20_max)) * k_inv_sqrt2;

    const uint32_t max_idx = static_cast<uint32_t>((pq.bits >> 60u) & 3u);
    const float v[3] = {
        static_cast<float>(static_cast<uint32_t>(pq.bits & k_q20_max)) * k_scale - k_inv_sqrt2,
        static_cast<float>(static_cast<uint32_t>((pq.bits >> 20u) & k_q20_max)) * k_scale - k_inv_sqrt2,
        static_cast<float>(static_cast<uint32_t>((pq.bits >> 40u) & k_q20_max)) * k_scale - k_inv_sqrt2,
    };
    const float dropped = std::sqrt(std::max(0.0f, 1.0f - v[0] * v[0] - v[1] * v[1] - v[2] * v[2]));

    float c[4]{};
    uint32_t k = 0u;
    for (uint32_t i = 0u; i < 4u; ++i) {
        c[i] = (i == max_idx) ? dropped : v[k++];
    }
    return glm::quat(c[3], c[0], c[1], c[2]);
}

float decode_float16(uint16_t h) noexcept {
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

glm::quat decode_quaternion48(uint16_t x_bits, uint16_t y_bits, uint16_t zw_bits) noexcept {
    const float x = (static_cast<float>(x_bits) - 32768.0f) * (1.0f / 32768.5f);
    const float y = (static_cast<float>(y_bits) - 32768.0f) * (1.0f / 32768.5f);
    const uint16_t z_bits = zw_bits & 0x7FFFu;
    const bool w_neg = (zw_bits & 0x8000u) != 0u;
    const float z = (static_cast<float>(z_bits) - 16384.0f) * (1.0f / 16384.5f);
    const float w_sq = std::max(0.0f, 1.0f - x * x - y * y - z * z);
    const float w = w_neg ? -std::sqrt(w_sq) : std::sqrt(w_sq);
    glm::quat q(w, x, y, z);
    const float len = glm::length(q);
    return (len > 1e-6f) ? (q / len) : glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
}

glm::quat decode_quaternion64(uint64_t bits) noexcept {
    const uint32_t x_bits = static_cast<uint32_t>(bits & 0x1FFFFFu);
    const uint32_t y_bits = static_cast<uint32_t>((bits >> 21u) & 0x1FFFFFu);
    const uint32_t z_bits = static_cast<uint32_t>((bits >> 42u) & 0x1FFFFFu);
    const bool w_neg = ((bits >> 63u) & 1u) != 0u;

    constexpr float k_inv_scale = 1.0f / 1048576.5f;
    const float x = (static_cast<float>(x_bits) - 1048576.0f) * k_inv_scale;
    const float y = (static_cast<float>(y_bits) - 1048576.0f) * k_inv_scale;
    const float z = (static_cast<float>(z_bits) - 1048576.0f) * k_inv_scale;
    const float w_sq = std::max(0.0f, 1.0f - x * x - y * y - z * z);
    const float w = w_neg ? -std::sqrt(w_sq) : std::sqrt(w_sq);
    glm::quat q(w, x, y, z);
    const float len = glm::length(q);
    return (len > 1e-6f) ? (q / len) : glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
}

glm::quat radian_euler_to_quat(const glm::vec3& rad) noexcept {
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

int32_t ParsedSkeleton::find_bone(std::string_view name) const noexcept {
    for (size_t i = 0; i < bones.size(); ++i) {
        if (util::equals_ignore_case(bones[i].name, name)) return static_cast<int32_t>(i);
    }
    return -1;
}

int32_t ParsedSkeleton::find_attachment(std::string_view name) const noexcept {
    for (size_t i = 0; i < attachments.size(); ++i) {
        if (util::equals_ignore_case(attachments[i].name, name)) return static_cast<int32_t>(i);
    }
    return -1;
}

int32_t ParsedSkeleton::find_sequence(std::string_view name) const noexcept {
    for (size_t i = 0; i < sequences.size(); ++i) {
        if (util::equals_ignore_case(sequences[i].name, name)) return static_cast<int32_t>(i);
    }
    return -1;
}

int32_t ParsedSkeleton::find_pose_param(std::string_view name) const noexcept {
    for (size_t i = 0; i < pose_params.size(); ++i) {
        if (util::equals_ignore_case(pose_params[i].name, name)) return static_cast<int32_t>(i);
    }
    return -1;
}

float ParsedSkeleton::sequence_duration(int32_t seq_idx) const noexcept {
    if (seq_idx < 0 || static_cast<size_t>(seq_idx) >= sequences.size()) return 0.0f;
    const auto& seq = sequences[static_cast<size_t>(seq_idx)];
    for (int32_t a_idx : seq.anim_indices) {
        if (a_idx >= 0 && static_cast<size_t>(a_idx) < anims.size()) {
            const float d = anims[static_cast<size_t>(a_idx)].duration_seconds();
            if (d > 0.0f) return d;
        }
    }
    return 0.0f;
}

bool ParsedSkeleton::sequence_is_looping(int32_t seq_idx) const noexcept {
    if (seq_idx < 0 || static_cast<size_t>(seq_idx) >= sequences.size()) return false;
    const auto& seq = sequences[static_cast<size_t>(seq_idx)];
    if (seq.is_looping()) return true;
    for (int32_t a_idx : seq.anim_indices) {
        if (a_idx >= 0 && static_cast<size_t>(a_idx) < anims.size()) {
            if (anims[static_cast<size_t>(a_idx)].is_looping()) return true;
        }
    }
    return false;
}

int32_t ParsedSkeleton::add_local_clip(std::string name, float fps, uint32_t flags, uint32_t num_frames,
                                       std::span<const BoneAnimTrack> tracks) {
    AnimClip clip{};
    clip.name = std::move(name);
    clip.fps = fps;
    clip.flags = flags;
    clip.num_frames = std::max(1u, num_frames);

    if (!tracks.empty()) {
        auto bank = std::make_shared<AnimTrackBank>();
        bank->source_path = model_path;
        bank->tracks.reserve(tracks.size());
        for (const auto& tr : tracks) {
            append_track_to_bank(*bank, tr, clip.num_frames);
        }
        if (!bank->tracks.empty()) {
            clip.bank_index = static_cast<uint32_t>(track_banks.size());
            clip.first_track = 0u;
            clip.track_count = static_cast<uint32_t>(bank->tracks.size());
            track_banks.push_back(TrackBankBinding{ std::move(bank), {} });
        }
    }

    const int32_t idx = static_cast<int32_t>(anims.size());
    anims.push_back(std::move(clip));
    return idx;
}

Result<ParsedSkeleton> parse_model_skeleton(std::string_view model_path, std::span<const std::byte> mdl_bytes,
                                            std::span<const std::byte> ani_bytes) {

    constexpr size_t k_mdl_header_size = 368;
    constexpr size_t k_mdl_bone_size = 216;
    constexpr size_t k_mdl_attachment_size = 92;
    constexpr size_t k_mdl_pose_param_size = 20;
    constexpr size_t k_mdl_anim_desc_size = 100;
    constexpr size_t k_mdl_seq_desc_size = 212;
    constexpr size_t k_mdl_event_size = 80;
    constexpr int32_t k_max_seq_events = 256;
    constexpr size_t k_mdl_auto_layer_size = 24;
    constexpr size_t k_mdl_include_model_size = 8;
    constexpr size_t k_mdl_anim_block_size = 8;
    constexpr size_t k_mdl_anim_section_size = 8;

    if (!util::has_range(mdl_bytes, 0, k_mdl_header_size)) {
        return make_error(ErrorCode::OutOfBounds, "MDL buffer smaller than studiohdr_t ({} bytes)", mdl_bytes.size());
    }
    if (std::memcmp(mdl_bytes.data(), "IDST", 4) != 0) {
        return make_error(ErrorCode::InvalidFormat, "Invalid MDL magic (expected IDST)");
    }

    ParsedSkeleton out{};
    out.model_path = std::string(model_path);
    out.version = util::read_le<int32_t>(mdl_bytes, 4);
    if (out.version < 44 || out.version > 49) {
        return make_error(ErrorCode::UnsupportedFeature, "Unsupported MDL version {}", out.version);
    }
    out.checksum = util::read_le<int32_t>(mdl_bytes, 8);

    // 1. Bones
    const int32_t num_bones = util::read_le<int32_t>(mdl_bytes, 156);
    const int32_t bone_index = util::read_le<int32_t>(mdl_bytes, 160);
    if (num_bones < 0 || num_bones > 512 || bone_index < 0 ||
        (num_bones > 0 && !util::has_array_range(mdl_bytes, static_cast<size_t>(bone_index),
                                                 static_cast<size_t>(num_bones), k_mdl_bone_size))) {
        return make_error(ErrorCode::OutOfBounds, "MDL bone table out of bounds (numBones={})", num_bones);
    }
    out.bones.reserve(static_cast<size_t>(num_bones));
    for (int32_t b = 0; b < num_bones; ++b) {
        const size_t bo = static_cast<size_t>(bone_index) + static_cast<size_t>(b) * k_mdl_bone_size;
        BoneDesc bd{};
        const int32_t name_off = util::read_le<int32_t>(mdl_bytes, bo + 0);
        const int64_t abs_name = static_cast<int64_t>(bo) + name_off;
        if (abs_name >= 0 && static_cast<size_t>(abs_name) < mdl_bytes.size()) {
            bd.name = util::read_cstr_bounded(mdl_bytes, static_cast<size_t>(abs_name));
        }
        bd.parent = util::read_le<int32_t>(mdl_bytes, bo + 4);
        if (bd.parent >= num_bones) bd.parent = -1;

        bd.pos = glm::vec3(util::read_le<float>(mdl_bytes, bo + 32), util::read_le<float>(mdl_bytes, bo + 36),
                           util::read_le<float>(mdl_bytes, bo + 40));
        // Source Quaternion is (x, y, z, w); glm::quat ctor is (w, x, y, z)
        const float qx = util::read_le<float>(mdl_bytes, bo + 44);
        const float qy = util::read_le<float>(mdl_bytes, bo + 48);
        const float qz = util::read_le<float>(mdl_bytes, bo + 52);
        const float qw = util::read_le<float>(mdl_bytes, bo + 56);
        glm::quat q(qw, qx, qy, qz);
        const float q_len = glm::length(q);
        bd.quat = (q_len > 1e-6f) ? (q / q_len) : glm::quat(1.0f, 0.0f, 0.0f, 0.0f);

        bd.rot = glm::vec3(util::read_le<float>(mdl_bytes, bo + 60), util::read_le<float>(mdl_bytes, bo + 64),
                           util::read_le<float>(mdl_bytes, bo + 68));
        bd.pos_scale = glm::vec3(util::read_le<float>(mdl_bytes, bo + 72), util::read_le<float>(mdl_bytes, bo + 76),
                                 util::read_le<float>(mdl_bytes, bo + 80));
        bd.rot_scale = glm::vec3(util::read_le<float>(mdl_bytes, bo + 84), util::read_le<float>(mdl_bytes, bo + 88),
                                 util::read_le<float>(mdl_bytes, bo + 92));

        for (int row = 0; row < 3; ++row) {
            const size_t ro = bo + 96u + static_cast<size_t>(row) * 16u;
            bd.pose_to_bone[static_cast<size_t>(row)] =
                glm::vec4(util::read_le<float>(mdl_bytes, ro + 0), util::read_le<float>(mdl_bytes, ro + 4),
                          util::read_le<float>(mdl_bytes, ro + 8), util::read_le<float>(mdl_bytes, ro + 12));
        }
        bd.flags = util::read_le<uint32_t>(mdl_bytes, bo + 160);
        out.bones.push_back(std::move(bd));
    }

    // 1b. Local Attachments (mstudioattachment_t: 92 bytes, numlocalattachments @ 240, localattachmentindex @ 244)
    const int32_t num_attachments = util::read_le<int32_t>(mdl_bytes, 240);
    const int32_t attachment_index = util::read_le<int32_t>(mdl_bytes, 244);
    if (num_attachments > 0 && static_cast<size_t>(num_attachments) <= k_max_model_attachments &&
        attachment_index >= 0 &&
        util::has_array_range(mdl_bytes, static_cast<size_t>(attachment_index), static_cast<size_t>(num_attachments),
                              k_mdl_attachment_size)) {
        out.attachments.reserve(static_cast<size_t>(num_attachments));
        for (int32_t a = 0; a < num_attachments; ++a) {
            const size_t ao = static_cast<size_t>(attachment_index) + static_cast<size_t>(a) * k_mdl_attachment_size;
            AttachmentDesc ad{};
            const int32_t name_off = util::read_le<int32_t>(mdl_bytes, ao + 0);
            const int64_t abs_name = static_cast<int64_t>(ao) + name_off;
            if (abs_name >= 0 && static_cast<size_t>(abs_name) < mdl_bytes.size()) {
                ad.name = util::read_cstr_bounded(mdl_bytes, static_cast<size_t>(abs_name));
            }
            constexpr uint32_t k_attachment_flag_world_align = 0x10000u;
            ad.world_align = (util::read_le<uint32_t>(mdl_bytes, ao + 4) & k_attachment_flag_world_align) != 0u;
            const int32_t local_bone = util::read_le<int32_t>(mdl_bytes, ao + 8);
            ad.bone = (local_bone >= 0 && local_bone < num_bones) ? local_bone : -1;
            // Source matrix3x4_t is row-major (3 rows x 4 floats) starting at ao + 12.
            const float m00 = util::read_le<float>(mdl_bytes, ao + 12);
            const float m01 = util::read_le<float>(mdl_bytes, ao + 16);
            const float m02 = util::read_le<float>(mdl_bytes, ao + 20);
            const float m03 = util::read_le<float>(mdl_bytes, ao + 24);
            const float m10 = util::read_le<float>(mdl_bytes, ao + 28);
            const float m11 = util::read_le<float>(mdl_bytes, ao + 32);
            const float m12 = util::read_le<float>(mdl_bytes, ao + 36);
            const float m13 = util::read_le<float>(mdl_bytes, ao + 40);
            const float m20 = util::read_le<float>(mdl_bytes, ao + 44);
            const float m21 = util::read_le<float>(mdl_bytes, ao + 48);
            const float m22 = util::read_le<float>(mdl_bytes, ao + 52);
            const float m23 = util::read_le<float>(mdl_bytes, ao + 56);
            ad.local_pos = glm::vec3(m03, m13, m23);
            // glm::mat3 is column-major: col0=(m00,m10,m20), col1=(m01,m11,m21), col2=(m02,m12,m22)
            glm::mat3 rot_m(glm::vec3(m00, m10, m20), glm::vec3(m01, m11, m21), glm::vec3(m02, m12, m22));
            const glm::quat q = glm::quat_cast(rot_m);
            const float qlen = glm::length(q);
            ad.local_rot = (std::isfinite(qlen) && qlen > 1e-5f) ? (q / qlen) : glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
            out.attachments.push_back(std::move(ad));
        }
    }

    // 2. Pose Parameters
    const int32_t num_pose_params = util::read_le<int32_t>(mdl_bytes, 300);
    const int32_t pose_param_index = util::read_le<int32_t>(mdl_bytes, 304);
    if (num_pose_params > 0 && pose_param_index >= 0 &&
        util::has_array_range(mdl_bytes, static_cast<size_t>(pose_param_index), static_cast<size_t>(num_pose_params),
                              k_mdl_pose_param_size)) {
        out.pose_params.reserve(static_cast<size_t>(num_pose_params));
        for (int32_t p = 0; p < num_pose_params; ++p) {
            const size_t po = static_cast<size_t>(pose_param_index) + static_cast<size_t>(p) * k_mdl_pose_param_size;
            PoseParamDesc pp{};
            const int32_t name_off = util::read_le<int32_t>(mdl_bytes, po + 0);
            const int64_t abs_name = static_cast<int64_t>(po) + name_off;
            if (abs_name >= 0 && static_cast<size_t>(abs_name) < mdl_bytes.size()) {
                pp.name = util::read_cstr_bounded(mdl_bytes, static_cast<size_t>(abs_name));
            }
            pp.flags = util::read_le<uint32_t>(mdl_bytes, po + 4);
            pp.start = util::read_le<float>(mdl_bytes, po + 8);
            pp.end = util::read_le<float>(mdl_bytes, po + 12);
            pp.loop = util::read_le<float>(mdl_bytes, po + 16);
            out.pose_params.push_back(std::move(pp));
        }
    }

    // 3. $includemodel references
    const int32_t num_include_models = util::read_le<int32_t>(mdl_bytes, 336);
    const int32_t include_model_index = util::read_le<int32_t>(mdl_bytes, 340);
    if (num_include_models > 0 && include_model_index >= 0 &&
        util::has_array_range(mdl_bytes, static_cast<size_t>(include_model_index),
                              static_cast<size_t>(num_include_models), k_mdl_include_model_size)) {
        out.include_models.reserve(static_cast<size_t>(num_include_models));
        for (int32_t i = 0; i < num_include_models; ++i) {
            const size_t io =
                static_cast<size_t>(include_model_index) + static_cast<size_t>(i) * k_mdl_include_model_size;
            IncludeModelRef ref{};
            const int32_t lbl_off = util::read_le<int32_t>(mdl_bytes, io + 0);
            const int32_t name_off = util::read_le<int32_t>(mdl_bytes, io + 4);
            if (lbl_off > 0 && static_cast<size_t>(io + static_cast<size_t>(lbl_off)) < mdl_bytes.size()) {
                ref.label = util::read_cstr_bounded(mdl_bytes, io + static_cast<size_t>(lbl_off));
            }
            if (name_off > 0 && static_cast<size_t>(io + static_cast<size_t>(name_off)) < mdl_bytes.size()) {
                ref.path = util::read_cstr_bounded(mdl_bytes, io + static_cast<size_t>(name_off));
            }
            if (!ref.path.empty()) {
                out.include_models.push_back(std::move(ref));
            }
        }
    }

    // 4. Anim blocks (.ani demand-loaded external file)
    const int32_t anim_block_name_off = util::read_le<int32_t>(mdl_bytes, 348);
    if (anim_block_name_off > 0 && static_cast<size_t>(anim_block_name_off) < mdl_bytes.size()) {
        out.anim_block_file_name = util::read_cstr_bounded(mdl_bytes, static_cast<size_t>(anim_block_name_off));
    }
    const int32_t num_anim_blocks = util::read_le<int32_t>(mdl_bytes, 352);
    const int32_t anim_block_index = util::read_le<int32_t>(mdl_bytes, 356);
    struct AnimBlockRange {
        int32_t data_start = 0;
        int32_t data_end = 0;
    };
    std::vector<AnimBlockRange> anim_blocks;
    if (num_anim_blocks > 0 && anim_block_index >= 0 &&
        util::has_array_range(mdl_bytes, static_cast<size_t>(anim_block_index), static_cast<size_t>(num_anim_blocks),
                              k_mdl_anim_block_size)) {
        anim_blocks.resize(static_cast<size_t>(num_anim_blocks));
        for (int32_t ab = 0; ab < num_anim_blocks; ++ab) {
            const size_t abo = static_cast<size_t>(anim_block_index) + static_cast<size_t>(ab) * k_mdl_anim_block_size;
            anim_blocks[static_cast<size_t>(ab)].data_start = util::read_le<int32_t>(mdl_bytes, abo + 0);
            anim_blocks[static_cast<size_t>(ab)].data_end = util::read_le<int32_t>(mdl_bytes, abo + 4);
        }
        out.anim_block_count = static_cast<uint32_t>(num_anim_blocks);
    }

    // 5. Local Animations (mstudioanimdesc_t)
    const int32_t num_local_anim = util::read_le<int32_t>(mdl_bytes, 180);
    const int32_t local_anim_index = util::read_le<int32_t>(mdl_bytes, 184);
    if (num_local_anim < 0 || local_anim_index < 0 ||
        (num_local_anim > 0 && !util::has_array_range(mdl_bytes, static_cast<size_t>(local_anim_index),
                                                      static_cast<size_t>(num_local_anim), k_mdl_anim_desc_size))) {
        return make_error(ErrorCode::OutOfBounds, "MDL local anim table out of bounds");
    }

    out.local_anim_count = static_cast<uint32_t>(num_local_anim);
    out.anims.reserve(static_cast<size_t>(num_local_anim));

    auto local_bank = std::make_shared<AnimTrackBank>();
    local_bank->source_path = out.model_path;
    std::vector<BoneAnimTrack> per_bone(out.bones.size());
    std::vector<uint8_t> touched(out.bones.size(), 0u);

    auto resolve_anim_span = [&](size_t anim_desc_off, int32_t block_idx, int32_t rel_anim_idx,
                                 std::span<const std::byte>& out_span, size_t& out_offset) -> bool {
        if (block_idx == 0) {
            const int64_t abs_off = static_cast<int64_t>(anim_desc_off) + rel_anim_idx;
            if (abs_off < 0 || static_cast<size_t>(abs_off) >= mdl_bytes.size()) return false;
            out_span = mdl_bytes;
            out_offset = static_cast<size_t>(abs_off);
            return true;
        }
        if (block_idx > 0 && static_cast<size_t>(block_idx) < anim_blocks.size() && !ani_bytes.empty()) {
            const auto& blk = anim_blocks[static_cast<size_t>(block_idx)];
            const int64_t abs_off = static_cast<int64_t>(blk.data_start) + rel_anim_idx;
            if (blk.data_start < 0 || abs_off < 0 || static_cast<size_t>(abs_off) >= ani_bytes.size()) return false;
            out_span = ani_bytes;
            out_offset = static_cast<size_t>(abs_off);
            return true;
        }
        return false;
    };

    for (int32_t a = 0; a < num_local_anim; ++a) {
        const size_t ao = static_cast<size_t>(local_anim_index) + static_cast<size_t>(a) * k_mdl_anim_desc_size;
        AnimClip clip{};
        const int32_t name_off = util::read_le<int32_t>(mdl_bytes, ao + 4);
        const int64_t abs_name = static_cast<int64_t>(ao) + name_off;
        if (abs_name >= 0 && static_cast<size_t>(abs_name) < mdl_bytes.size()) {
            clip.name = util::read_cstr_bounded(mdl_bytes, static_cast<size_t>(abs_name));
        }
        clip.fps = util::read_le<float>(mdl_bytes, ao + 8);
        if (!std::isfinite(clip.fps) || clip.fps <= 0.0f) clip.fps = 30.0f;
        clip.flags = util::read_le<uint32_t>(mdl_bytes, ao + 12);
        const int32_t raw_frames = util::read_le<int32_t>(mdl_bytes, ao + 16);
        clip.num_frames = (raw_frames > 0) ? static_cast<uint32_t>(raw_frames) : 1u;

        const int32_t anim_block = util::read_le<int32_t>(mdl_bytes, ao + 52);
        const int32_t anim_index = util::read_le<int32_t>(mdl_bytes, ao + 56);
        const int32_t section_index = util::read_le<int32_t>(mdl_bytes, ao + 80);
        const int32_t section_frames = util::read_le<int32_t>(mdl_bytes, ao + 84);

        const bool is_all_zeros = (clip.flags & k_studio_all_zeros) != 0u;
        const bool is_delta = (clip.flags & k_studio_delta) != 0u;
        const bool is_frame_anim = (clip.flags & k_studio_frame_anim) != 0u;
        if (is_frame_anim) out.frame_anim_count += 1u;

        if (!is_all_zeros && !out.bones.empty()) {
            for (size_t b = 0; b < out.bones.size(); ++b) {
                if (touched[b]) {
                    per_bone[b].positions.clear();
                    per_bone[b].rotations.clear();
                    per_bone[b].is_delta = false;
                    touched[b] = 0u;
                }
            }

            if (section_frames > 0 && section_index != 0) {
                out.section_anim_count += 1u;
                const uint32_t sf = static_cast<uint32_t>(section_frames);
                const uint32_t num_sections = (clip.num_frames + sf - 1u) / sf;
                const int64_t sec_base = static_cast<int64_t>(ao) + section_index;
                if (sec_base >= 0 && util::has_array_range(mdl_bytes, static_cast<size_t>(sec_base), num_sections,
                                                           k_mdl_anim_section_size)) {
                    for (uint32_t s = 0; s < num_sections; ++s) {
                        const uint32_t start_frame = s * sf;
                        if (start_frame >= clip.num_frames) break;
                        const uint32_t count_frames = std::min(sf, clip.num_frames - start_frame);
                        const size_t so =
                            static_cast<size_t>(sec_base) + static_cast<size_t>(s) * k_mdl_anim_section_size;
                        const int32_t s_block = util::read_le<int32_t>(mdl_bytes, so + 0);
                        const int32_t s_index = util::read_le<int32_t>(mdl_bytes, so + 4);

                        std::span<const std::byte> data_span{};
                        size_t data_off = 0;
                        if (resolve_anim_span(ao, s_block, s_index, data_span, data_off)) {
                            if (is_frame_anim) {
                                decode_frame_anim_section(data_span, data_off, out.bones, clip.num_frames, start_frame,
                                                          count_frames, is_delta, per_bone, touched);
                            } else {
                                decode_legacy_anim_section(data_span, data_off, out.bones, clip.num_frames, start_frame,
                                                           count_frames, is_delta, per_bone, touched);
                            }
                        }
                    }
                }
            } else if (anim_index != 0 || anim_block > 0) {
                std::span<const std::byte> data_span{};
                size_t data_off = 0;
                if (resolve_anim_span(ao, anim_block, anim_index, data_span, data_off)) {
                    if (is_frame_anim) {
                        decode_frame_anim_section(data_span, data_off, out.bones, clip.num_frames, 0u, clip.num_frames,
                                                  is_delta, per_bone, touched);
                    } else {
                        decode_legacy_anim_section(data_span, data_off, out.bones, clip.num_frames, 0u, clip.num_frames,
                                                   is_delta, per_bone, touched);
                    }
                }
            }

            const uint32_t first_tr = static_cast<uint32_t>(local_bank->tracks.size());
            for (size_t b = 0; b < out.bones.size(); ++b) {
                if (touched[b] && (!per_bone[b].positions.empty() || !per_bone[b].rotations.empty())) {
                    append_track_to_bank(*local_bank, per_bone[b], clip.num_frames);
                }
            }
            const uint32_t tr_count = static_cast<uint32_t>(local_bank->tracks.size()) - first_tr;
            if (tr_count > 0u) {
                clip.bank_index = 0u;
                clip.first_track = first_tr;
                clip.track_count = tr_count;
            }
        }

        out.anims.push_back(std::move(clip));
    }

    if (!local_bank->tracks.empty()) {
        local_bank->tracks.shrink_to_fit();
        local_bank->positions.shrink_to_fit();
        local_bank->rotations.shrink_to_fit();
        out.track_banks.push_back(TrackBankBinding{ std::move(local_bank), {} });
    }

    // 6. Local Sequences (mstudioseqdesc_t)
    const int32_t num_local_seq = util::read_le<int32_t>(mdl_bytes, 188);
    const int32_t local_seq_index = util::read_le<int32_t>(mdl_bytes, 192);
    if (num_local_seq < 0 || local_seq_index < 0 ||
        (num_local_seq > 0 && !util::has_array_range(mdl_bytes, static_cast<size_t>(local_seq_index),
                                                     static_cast<size_t>(num_local_seq), k_mdl_seq_desc_size))) {
        return make_error(ErrorCode::OutOfBounds, "MDL local sequence table out of bounds");
    }

    out.local_seq_count = static_cast<uint32_t>(num_local_seq);
    out.sequences.reserve(static_cast<size_t>(num_local_seq));

    for (int32_t s = 0; s < num_local_seq; ++s) {
        const size_t so = static_cast<size_t>(local_seq_index) + static_cast<size_t>(s) * k_mdl_seq_desc_size;
        SequenceDesc seq{};
        seq.source_model = out.model_path;

        const int32_t label_off = util::read_le<int32_t>(mdl_bytes, so + 4);
        if (label_off > 0 && static_cast<size_t>(so + static_cast<size_t>(label_off)) < mdl_bytes.size()) {
            seq.name = util::read_cstr_bounded(mdl_bytes, so + static_cast<size_t>(label_off));
        }
        const int32_t act_name_off = util::read_le<int32_t>(mdl_bytes, so + 8);
        if (act_name_off > 0 && static_cast<size_t>(so + static_cast<size_t>(act_name_off)) < mdl_bytes.size()) {
            seq.activity_name = util::read_cstr_bounded(mdl_bytes, so + static_cast<size_t>(act_name_off));
        }

        seq.flags = util::read_le<uint32_t>(mdl_bytes, so + 12);
        seq.activity = util::read_le<int32_t>(mdl_bytes, so + 16);
        seq.act_weight = util::read_le<int32_t>(mdl_bytes, so + 20);

        // Sequence animation events (mstudioevent_t, 80 bytes each)
        const int32_t num_events = util::read_le<int32_t>(mdl_bytes, so + 24);
        const int32_t event_index = util::read_le<int32_t>(mdl_bytes, so + 28);
        if (num_events > 0 && num_events <= k_max_seq_events && event_index > 0) {
            const size_t ev_base = so + static_cast<size_t>(event_index);
            if (util::has_array_range(mdl_bytes, ev_base, static_cast<size_t>(num_events), k_mdl_event_size)) {
                seq.events.reserve(static_cast<size_t>(num_events));
                for (int32_t e = 0; e < num_events; ++e) {
                    const size_t eo = ev_base + static_cast<size_t>(e) * k_mdl_event_size;
                    SequenceEvent ev{};
                    const float raw_cycle = util::read_le<float>(mdl_bytes, eo + 0);
                    ev.cycle = std::isfinite(raw_cycle) ? std::clamp(raw_cycle, 0.0f, 1.0f) : 0.0f;
                    ev.event = util::read_le<int32_t>(mdl_bytes, eo + 4);
                    ev.type = util::read_le<int32_t>(mdl_bytes, eo + 8);
                    ev.options = util::read_cstr_bounded(mdl_bytes, eo + 12u, 64u);
                    const int32_t ev_name_off = util::read_le<int32_t>(mdl_bytes, eo + 76);
                    if ((ev.type & k_ae_type_new_style) != 0 && ev_name_off > 0) {
                        const int64_t abs_ev_name = static_cast<int64_t>(eo) + ev_name_off;
                        if (abs_ev_name >= 0 && static_cast<size_t>(abs_ev_name) < mdl_bytes.size()) {
                            ev.event_name = util::read_cstr_bounded(mdl_bytes, static_cast<size_t>(abs_ev_name));
                        }
                    }
                    seq.events.push_back(std::move(ev));
                }
            }
        }

        seq.bb_min = glm::vec3(util::read_le<float>(mdl_bytes, so + 32), util::read_le<float>(mdl_bytes, so + 36),
                               util::read_le<float>(mdl_bytes, so + 40));
        seq.bb_max = glm::vec3(util::read_le<float>(mdl_bytes, so + 44), util::read_le<float>(mdl_bytes, so + 48),
                               util::read_le<float>(mdl_bytes, so + 52));

        const int32_t anim_idx_off = util::read_le<int32_t>(mdl_bytes, so + 60);
        seq.group_size[0] = std::max(1, util::read_le<int32_t>(mdl_bytes, so + 68));
        seq.group_size[1] = std::max(1, util::read_le<int32_t>(mdl_bytes, so + 72));
        seq.param_index[0] = util::read_le<int32_t>(mdl_bytes, so + 76);
        seq.param_index[1] = util::read_le<int32_t>(mdl_bytes, so + 80);
        seq.param_start[0] = util::read_le<float>(mdl_bytes, so + 84);
        seq.param_start[1] = util::read_le<float>(mdl_bytes, so + 88);
        seq.param_end[0] = util::read_le<float>(mdl_bytes, so + 92);
        seq.param_end[1] = util::read_le<float>(mdl_bytes, so + 96);
        seq.fade_in_time = util::read_le<float>(mdl_bytes, so + 104);
        seq.fade_out_time = util::read_le<float>(mdl_bytes, so + 108);
        if (!std::isfinite(seq.fade_in_time) || seq.fade_in_time < 0.0f) seq.fade_in_time = 0.2f;
        if (!std::isfinite(seq.fade_out_time) || seq.fade_out_time < 0.0f) seq.fade_out_time = 0.2f;

        // Blend grid anim indices (int16[group_size[0] * group_size[1]])
        const uint64_t blend_count =
            static_cast<uint64_t>(seq.group_size[0]) * static_cast<uint64_t>(seq.group_size[1]);
        if (blend_count > 0u && blend_count <= 1024u && anim_idx_off > 0) {
            const size_t ai_base = so + static_cast<size_t>(anim_idx_off);
            if (util::has_array_range(mdl_bytes, ai_base, static_cast<size_t>(blend_count), 2u)) {
                seq.anim_indices.resize(static_cast<size_t>(blend_count));
                for (size_t k = 0; k < static_cast<size_t>(blend_count); ++k) {
                    const int16_t raw = util::read_le<int16_t>(mdl_bytes, ai_base + k * 2u);
                    seq.anim_indices[k] =
                        (raw >= 0 && static_cast<size_t>(raw) < out.anims.size()) ? static_cast<int32_t>(raw) : -1;
                }
            }
        }

        // Autolayers
        const int32_t num_auto_layers = util::read_le<int32_t>(mdl_bytes, so + 148);
        const int32_t auto_layer_off = util::read_le<int32_t>(mdl_bytes, so + 152);
        if (num_auto_layers > 0 && num_auto_layers <= 64 && auto_layer_off > 0) {
            const size_t al_base = so + static_cast<size_t>(auto_layer_off);
            if (util::has_array_range(mdl_bytes, al_base, static_cast<size_t>(num_auto_layers),
                                      k_mdl_auto_layer_size)) {
                seq.auto_layers.reserve(static_cast<size_t>(num_auto_layers));
                for (int32_t l = 0; l < num_auto_layers; ++l) {
                    const size_t lo = al_base + static_cast<size_t>(l) * k_mdl_auto_layer_size;
                    AutoLayerDesc al{};
                    al.sequence_index = util::read_le<int16_t>(mdl_bytes, lo + 0);
                    al.pose_index = util::read_le<int16_t>(mdl_bytes, lo + 2);
                    al.flags = util::read_le<uint32_t>(mdl_bytes, lo + 4);
                    al.start = util::read_le<float>(mdl_bytes, lo + 8);
                    al.peak = util::read_le<float>(mdl_bytes, lo + 12);
                    al.tail = util::read_le<float>(mdl_bytes, lo + 16);
                    al.end = util::read_le<float>(mdl_bytes, lo + 20);
                    seq.auto_layers.push_back(al);
                }
            }
        }

        // Per-bone weightlist (float[num_bones])
        const int32_t weight_list_off = util::read_le<int32_t>(mdl_bytes, so + 156);
        if (!out.bones.empty() && weight_list_off > 0) {
            const size_t wl_base = so + static_cast<size_t>(weight_list_off);
            if (util::has_array_range(mdl_bytes, wl_base, out.bones.size(), 4u)) {
                bool all_ones = true;
                std::vector<float> weights(out.bones.size());
                for (size_t b = 0; b < out.bones.size(); ++b) {
                    const float w = util::read_le<float>(mdl_bytes, wl_base + b * 4u);
                    weights[b] = std::isfinite(w) ? std::clamp(w, 0.0f, 1.0f) : 0.0f;
                    if (std::abs(weights[b] - 1.0f) > 1e-4f) all_ones = false;
                }
                if (!all_ones) {
                    seq.bone_weights = std::move(weights);
                }
            }
        }

        // Optional non-uniform pose keys (float[group_size[0] + group_size[1]])
        const int32_t pose_key_off = util::read_le<int32_t>(mdl_bytes, so + 160);
        const size_t pk_count = static_cast<size_t>(seq.group_size[0] + seq.group_size[1]);
        if (pose_key_off > 0 && pk_count <= 128u) {
            const size_t pk_base = so + static_cast<size_t>(pose_key_off);
            if (util::has_array_range(mdl_bytes, pk_base, pk_count, 4u)) {
                seq.pose_keys.resize(pk_count);
                for (size_t k = 0; k < pk_count; ++k) {
                    seq.pose_keys[k] = util::read_le<float>(mdl_bytes, pk_base + k * 4u);
                }
            }
        }

        seq.cycle_pose_index = util::read_le<int32_t>(mdl_bytes, so + 180);
        out.sequences.push_back(std::move(seq));
    }

    out.rebuild_autoplay_delta_cache();
    return out;
}

namespace {

Result<ParsedSkeleton> load_single_skeleton_from_vfs(const vfs::FileSystem& vfs, std::string_view model_path) {

    std::string norm_path = normalize_model_path(model_path);
    if (!util::ends_with_ignore_case(norm_path, ".mdl")) {
        norm_path += ".mdl";
    }

    auto mdl_file = vfs.read_file(norm_path);
    if (!mdl_file) return std::unexpected(mdl_file.error());

    // Peek animblocknameindex from studiohdr_t (offset 348) to load external .ani if referenced.
    std::vector<std::byte> ani_storage;
    if (mdl_file->data.size() >= 360u) {
        const int32_t anim_block_name_off = util::read_le<int32_t>(mdl_file->data, 348);
        const int32_t num_anim_blocks = util::read_le<int32_t>(mdl_file->data, 352);
        if (num_anim_blocks > 1 && anim_block_name_off > 0 &&
            static_cast<size_t>(anim_block_name_off) < mdl_file->data.size()) {
            std::string ani_path =
                normalize_model_path(util::read_cstr_bounded(mdl_file->data, static_cast<size_t>(anim_block_name_off)));
            if (!ani_path.empty()) {
                auto ani_file = vfs.read_file(ani_path);
                if (!ani_file && ani_path.rfind("models/", 0) != 0) {
                    ani_file = vfs.read_file("models/" + ani_path);
                }
                if (ani_file) {
                    ani_storage = std::move(ani_file->data);
                } else {
                    log::warn("MDL '{}' references external .ani '{}' which was not found in VFS", norm_path, ani_path);
                }
            }
        }
    }

    return parse_model_skeleton(norm_path, mdl_file->data, ani_storage);
}

void load_includes_recursive(const vfs::FileSystem& vfs, ParsedSkeleton& root,
                             const std::vector<IncludeModelRef>& includes, std::unordered_set<std::string>& visited,
                             SkeletonIncludeCache* include_cache, uint32_t depth) {

    if (depth > 8u) return;

    for (const auto& inc : includes) {
        const std::string inc_path = resolve_include_model_path(vfs, inc.path);
        if (inc_path.empty()) continue;
        if (!visited.insert(inc_path).second) continue;

        std::shared_ptr<const ParsedSkeleton> cached_child;
        bool cache_hit = false;
        if (include_cache) {
            if (auto it = include_cache->parsed_includes.find(inc_path); it != include_cache->parsed_includes.end()) {
                cached_child = it->second;
                cache_hit = true;
            }
        }
        if (cache_hit && !cached_child) {
            continue;
        }

        if (!cached_child) {
            auto child_res = load_single_skeleton_from_vfs(vfs, inc_path);
            if (!child_res) {
                log::warn("MDL '{}' failed to load $includemodel '{}': {}", root.model_path, inc_path,
                          child_res.error().message);
                if (include_cache) {
                    include_cache->parsed_includes.emplace(inc_path, nullptr);
                }
                continue;
            }
            // Recurse on child's own includes using a fresh visited set so the cached included skeleton is self-contained.
            if (!child_res->include_models.empty()) {
                std::unordered_set<std::string> child_visited;
                child_visited.insert(normalize_model_path(child_res->model_path));
                load_includes_recursive(vfs, *child_res, child_res->include_models, child_visited, include_cache,
                                        depth + 1u);
            }
            cached_child = std::make_shared<ParsedSkeleton>(std::move(*child_res));
            if (include_cache) {
                include_cache->parsed_includes.emplace(inc_path, cached_child);
            }
        }

        merge_included_skeleton(root, *cached_child);
        // Mark any transitive includes already bundled into cached_child as visited to avoid diamond duplication.
        for (const auto& tb : cached_child->track_banks) {
            if (tb.bank && !tb.bank->source_path.empty()) {
                visited.insert(normalize_model_path(tb.bank->source_path));
            }
        }
    }
}

} // namespace

std::string resolve_include_model_path(const vfs::FileSystem& vfs, std::string_view include_path) {
    std::string inc_path = normalize_model_path(include_path);
    if (inc_path.empty()) return inc_path;
    if (inc_path.rfind("models/", 0) != 0) {
        if (!vfs.exists(inc_path) && vfs.exists("models/" + inc_path)) {
            inc_path = "models/" + inc_path;
        }
    }
    return inc_path;
}

void merge_model_skeleton_includes(const vfs::FileSystem& vfs, ParsedSkeleton& root,
                                   SkeletonIncludeCache* include_cache) {
    if (root.include_models.empty()) return;
    std::unordered_set<std::string> visited;
    visited.insert(normalize_model_path(root.model_path));
    load_includes_recursive(vfs, root, root.include_models, visited, include_cache, 0u);
    root.rebuild_autoplay_delta_cache();
}

Result<ParsedSkeleton> load_model_skeleton_from_vfs(const vfs::FileSystem& vfs, std::string_view model_path,
                                                    bool load_include_models, SkeletonIncludeCache* include_cache) {

    auto root_res = load_single_skeleton_from_vfs(vfs, model_path);
    if (!root_res) return std::unexpected(root_res.error());

    if (load_include_models && !root_res->include_models.empty()) {
        merge_model_skeleton_includes(vfs, *root_res, include_cache);
    }

    return root_res;
}

void ParsedSkeleton::rebuild_autoplay_delta_cache() {
    autoplay_delta_sequences.clear();
    for (size_t s = 0; s < sequences.size(); ++s) {
        const auto& seq = sequences[s];
        if ((seq.flags & k_studio_autoplay) != 0u && seq.is_delta()) {
            autoplay_delta_sequences.push_back(static_cast<int32_t>(s));
        }
    }
    autoplay_delta_cache_built = true;
}

} // namespace slw::formats
