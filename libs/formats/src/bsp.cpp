#include "slw/formats/bsp.hpp"

#include "slw/core/binary_reader.hpp"
#include "slw/core/log.hpp"
#include "slw/vfs/lzma.hpp"

#include <glm/geometric.hpp>

#include <algorithm>
#include <cstring>

namespace slw::formats {

namespace {

constexpr size_t k_bsp_header_size = 4 + 4 + k_bsp_lump_count * 16 + 4; // 1036 bytes
constexpr int32_t k_min_supported_bsp_version = 19;
constexpr int32_t k_max_supported_bsp_version = 21;

constexpr size_t k_disk_plane_size = 20;
constexpr size_t k_disk_tex_data_size = 32;
constexpr size_t k_disk_vertex_size = 12;
constexpr size_t k_disk_node_size = 32;
constexpr size_t k_disk_tex_info_size = 72;
constexpr size_t k_disk_face_size = 56;
constexpr size_t k_disk_lighting_size = 4;
constexpr size_t k_disk_leaf_v19_size = 56;
constexpr size_t k_disk_leaf_v20_size = 32;
constexpr size_t k_disk_edge_size = 4;
constexpr size_t k_disk_surf_edge_size = 4;
constexpr size_t k_disk_model_size = 48;
constexpr size_t k_disk_leaf_face_size = 2;
constexpr size_t k_disk_disp_info_size = 176;
constexpr size_t k_disk_disp_vert_size = 20;

struct LumpDataView {
    std::span<const std::byte> bytes;
    std::vector<std::byte> owned_decompressed;
    int32_t version = 0;
};

Result<LumpDataView> extract_lump_data(std::span<const std::byte> bsp_bytes, const BspHeaderInfo& header,
                                       BspLump lump_id, size_t max_lump_bytes) {

    const auto idx = static_cast<size_t>(lump_id);
    const BspLumpEntry& entry = header.lumps[idx];
    LumpDataView out{};
    out.version = entry.version;

    if (entry.file_length == 0) {
        return out;
    }
    if (entry.file_offset < 0 || entry.file_length < 0) {
        return make_error(ErrorCode::OutOfBounds, "BSP lump {} has negative offset ({}) or length ({})", idx,
                          entry.file_offset, entry.file_length);
    }

    const size_t ofs = static_cast<size_t>(entry.file_offset);
    const size_t len = static_cast<size_t>(entry.file_length);
    if (ofs > bsp_bytes.size() || len > bsp_bytes.size() - ofs) {
        return make_error(ErrorCode::OutOfBounds, "BSP lump {} (offset {}, length {}) exceeds file size {}", idx, ofs,
                          len, bsp_bytes.size());
    }

    std::span<const std::byte> raw = bsp_bytes.subspan(ofs, len);

    // Check for Source Engine LZMA-compressed lump header ("LZMA" magic, 17-byte header).
    // Pakfile (lump 40) is a ZIP archive and never LZMA-lump-wrapped.
    if (lump_id != BspLump::Pakfile && raw.size() >= 17 && std::memcmp(raw.data(), "LZMA", 4) == 0) {
        auto decompressed = slw::vfs::decompress_source_lzma_lump(raw, max_lump_bytes);
        if (!decompressed) {
            return make_error(ErrorCode::InvalidFormat, "Failed to decompress LZMA BSP lump {}: {}", idx,
                              decompressed.error().message);
        }
        out.owned_decompressed = std::move(*decompressed);
        out.bytes = out.owned_decompressed;
        return out;
    }

    if (raw.size() > max_lump_bytes) {
        return make_error(ErrorCode::OutOfBounds, "BSP lump {} size ({} bytes) exceeds limit ({} bytes)", idx,
                          raw.size(), max_lump_bytes);
    }

    out.bytes = raw;
    return out;
}

VoidResult check_divisible(std::span<const std::byte> bytes, size_t stride, std::string_view name) {
    if (bytes.size() % stride != 0) {
        return make_error(ErrorCode::InvalidFormat, "BSP lump '{}' byte length {} is not a multiple of record size {}",
                          name, bytes.size(), stride);
    }
    return {};
}

Result<BspVisibility> parse_visibility_lump(std::span<const std::byte> bytes, size_t max_pvs_table_bytes) {
    BspVisibility vis{};
    if (bytes.empty()) {
        return vis;
    }
    if (bytes.size() < 4) {
        return make_error(ErrorCode::OutOfBounds, "Visibility lump truncated before numclusters");
    }

    const int32_t raw_clusters = util::read_le<int32_t>(bytes, 0);
    if (raw_clusters < 0) {
        return make_error(ErrorCode::InvalidFormat, "Negative cluster count ({}) in visibility lump", raw_clusters);
    }
    if (raw_clusters == 0) {
        return vis;
    }

    const uint32_t num_clusters = static_cast<uint32_t>(raw_clusters);
    const uint32_t row_bytes = (num_clusters + 7u) / 8u;

    const uint64_t offset_table_bytes = 4ull + static_cast<uint64_t>(num_clusters) * 8ull;
    if (offset_table_bytes > bytes.size()) {
        return make_error(ErrorCode::OutOfBounds,
                          "Visibility offset table ({} bytes for {} clusters) exceeds lump size {}", offset_table_bytes,
                          num_clusters, bytes.size());
    }

    const uint64_t total_pvs_bytes = static_cast<uint64_t>(num_clusters) * static_cast<uint64_t>(row_bytes);
    if (total_pvs_bytes > max_pvs_table_bytes) {
        return make_error(ErrorCode::OutOfBounds,
                          "Expanded PVS table ({} bytes for {} clusters) exceeds safety cap ({} bytes)",
                          total_pvs_bytes, num_clusters, max_pvs_table_bytes);
    }

    vis.num_clusters = num_clusters;
    vis.row_bytes = row_bytes;
    vis.pvs_bits.assign(static_cast<size_t>(total_pvs_bytes), 0u);

    for (uint32_t c = 0; c < num_clusters; ++c) {
        const int32_t pvs_ofs = util::read_le<int32_t>(bytes, 4u + static_cast<size_t>(c) * 8u);
        if (pvs_ofs < 0 || static_cast<size_t>(pvs_ofs) >= bytes.size()) {
            return make_error(ErrorCode::OutOfBounds,
                              "Visibility PVS offset {} for cluster {} out of bounds (lump size {})", pvs_ofs, c,
                              bytes.size());
        }

        size_t in_pos = static_cast<size_t>(pvs_ofs);
        size_t out_col = 0;
        uint8_t* dst_row = vis.pvs_bits.data() + static_cast<size_t>(c) * row_bytes;

        while (out_col < row_bytes) {
            if (in_pos >= bytes.size()) {
                return make_error(ErrorCode::OutOfBounds, "Truncated RLE PVS stream for cluster {}", c);
            }

            const uint8_t v = std::to_integer<uint8_t>(bytes[in_pos++]);
            if (v != 0u) {
                dst_row[out_col++] = v;
            } else {
                if (in_pos >= bytes.size()) {
                    return make_error(ErrorCode::OutOfBounds, "Truncated RLE zero-run count in PVS for cluster {}", c);
                }
                const uint8_t run_len = std::to_integer<uint8_t>(bytes[in_pos++]);
                // Output buffer is already zero-initialized; advance cursor safely.
                const size_t step = std::min<size_t>(run_len, row_bytes - out_col);
                out_col += step;
            }
        }
    }

    return vis;
}

} // namespace

bool BspVisibility::is_cluster_visible(int32_t viewer_cluster, int32_t target_cluster) const noexcept {
    if (is_empty()) return true;
    if (viewer_cluster < 0 || target_cluster < 0) return true;
    const auto vc = static_cast<uint32_t>(viewer_cluster);
    const auto tc = static_cast<uint32_t>(target_cluster);
    if (vc >= num_clusters || tc >= num_clusters) return true;

    const size_t byte_idx = static_cast<size_t>(vc) * row_bytes + (tc >> 3u);
    const uint8_t mask = static_cast<uint8_t>(1u << (tc & 7u));
    return (pvs_bits[byte_idx] & mask) != 0u;
}

int32_t BspFile::find_leaf_for_point(const glm::vec3& point) const noexcept {
    if (leafs.empty()) return -1;
    if (models.empty()) return 0;

    int32_t node_idx = models[0].head_node;
    const size_t max_steps = nodes.size() + 1u;
    size_t steps = 0;

    while (node_idx >= 0) {
        if (steps++ >= max_steps) {
            return -1; // Guard against cyclic malformed BSP trees
        }
        if (static_cast<size_t>(node_idx) >= nodes.size()) {
            return -1;
        }
        const BspNode& node = nodes[static_cast<size_t>(node_idx)];
        if (node.plane_num < 0 || static_cast<size_t>(node.plane_num) >= planes.size()) {
            return -1;
        }
        const BspPlane& plane = planes[static_cast<size_t>(node.plane_num)];
        const float dist = glm::dot(point, plane.normal) - plane.dist;
        node_idx = (dist >= 0.0f) ? node.children[0] : node.children[1];
    }

    const int32_t leaf_idx = -(node_idx + 1);
    if (leaf_idx < 0 || static_cast<size_t>(leaf_idx) >= leafs.size()) {
        return -1;
    }
    return leaf_idx;
}

std::array<glm::vec3, 6> BspFile::sample_ambient_cube(const glm::vec3& point) const noexcept {
    static constexpr float k_fallback = 0.06f;
    std::array<glm::vec3, 6> out{};
    out.fill(glm::vec3(k_fallback));

    const int32_t leaf_idx = find_leaf_for_point(point);
    if (leaf_idx < 0 || static_cast<size_t>(leaf_idx) >= leafs.size()) {
        return out;
    }

    const BspLeaf& leaf = leafs[static_cast<size_t>(leaf_idx)];
    if (static_cast<size_t>(leaf_idx) < leaf_ambient_index.size() && !leaf_ambient_samples.empty()) {
        const BspLeafAmbientIndex idx = leaf_ambient_index[static_cast<size_t>(leaf_idx)];
        if (idx.sample_count > 0 &&
            static_cast<size_t>(idx.first_sample) + idx.sample_count <= leaf_ambient_samples.size()) {
            const glm::vec3 span = glm::max(leaf.maxs - leaf.mins, glm::vec3(1.0f));
            const glm::vec3 local_norm = glm::clamp((point - leaf.mins) / span, glm::vec3(0.0f), glm::vec3(1.0f));

            uint32_t best_idx = idx.first_sample;
            float best_dist_sq = 1e30f;
            for (uint32_t s = 0; s < idx.sample_count; ++s) {
                const BspAmbientSample& smp = leaf_ambient_samples[static_cast<size_t>(idx.first_sample) + s];
                const glm::vec3 sp(static_cast<float>(smp.x) / 255.0f, static_cast<float>(smp.y) / 255.0f,
                                   static_cast<float>(smp.z) / 255.0f);
                const glm::vec3 d = sp - local_norm;
                const float d_sq = glm::dot(d, d);
                if (d_sq < best_dist_sq) {
                    best_dist_sq = d_sq;
                    best_idx = static_cast<uint32_t>(idx.first_sample) + s;
                }
            }

            const BspAmbientSample& chosen = leaf_ambient_samples[best_idx];
            for (size_t face = 0; face < 6; ++face) {
                // Source CompressedLightCube stores ColorRGBExp32 without the /255 lightmap scale
                // (raw mantissa * 2^exponent yields linear HDR irradiance).
                const ColorRGBExp32& c = chosen.cube[face];
                const float scale = std::ldexp(1.0f, static_cast<int>(c.exponent));
                out[face] = glm::max(glm::vec3(c.r, c.g, c.b) * scale, glm::vec3(0.0f));
            }
            return out;
        }
    }

    if (leaf.has_embedded_ambient) {
        for (size_t face = 0; face < 6; ++face) {
            const ColorRGBExp32& c = leaf.embedded_ambient_cube[face];
            const float scale = std::ldexp(1.0f, static_cast<int>(c.exponent));
            out[face] = glm::max(glm::vec3(c.r, c.g, c.b) * scale, glm::vec3(0.0f));
        }
    }
    return out;
}

std::string_view BspFile::get_face_material_name(const BspFace& face) const noexcept {
    if (face.tex_info < 0 || static_cast<size_t>(face.tex_info) >= tex_info.size()) {
        return {};
    }
    const int32_t td_idx = tex_info[static_cast<size_t>(face.tex_info)].tex_data;
    if (td_idx < 0 || static_cast<size_t>(td_idx) >= tex_data.size()) {
        return {};
    }
    const int32_t str_idx = tex_data[static_cast<size_t>(td_idx)].name_string_table_id;
    if (str_idx < 0 || static_cast<size_t>(str_idx) >= tex_data_strings.size()) {
        return {};
    }
    return tex_data_strings[static_cast<size_t>(str_idx)];
}

Result<BspHeaderInfo> inspect_bsp_header(std::span<const std::byte> data) {
    if (data.size() < k_bsp_header_size) {
        return make_error(ErrorCode::OutOfBounds, "BSP buffer smaller than header ({} bytes)", data.size());
    }

    if (std::memcmp(data.data(), "VBSP", 4) != 0) {
        return make_error(ErrorCode::InvalidFormat, "Invalid BSP magic (expected VBSP)");
    }

    BspHeaderInfo info{};
    info.version = util::read_le<int32_t>(data, 4);

    for (uint32_t i = 0; i < k_bsp_lump_count; ++i) {
        const size_t base = 8u + static_cast<size_t>(i) * 16u;
        info.lumps[i].file_offset = util::read_le<int32_t>(data, base + 0);
        info.lumps[i].file_length = util::read_le<int32_t>(data, base + 4);
        info.lumps[i].version = util::read_le<int32_t>(data, base + 8);
        info.lumps[i].four_cc = util::read_le<uint32_t>(data, base + 12);
    }

    info.map_revision = util::read_le<int32_t>(data, 8u + k_bsp_lump_count * 16u);
    return info;
}

Result<std::vector<std::byte>> extract_bsp_pakfile(std::span<const std::byte> bsp_bytes) {
    auto hdr_res = inspect_bsp_header(bsp_bytes);
    if (!hdr_res) return std::unexpected(hdr_res.error());

    const BspLumpEntry& pak = hdr_res->lumps[static_cast<size_t>(BspLump::Pakfile)];
    if (pak.file_length == 0) {
        return std::vector<std::byte>{};
    }
    if (pak.file_offset < 0 || pak.file_length < 0) {
        return make_error(ErrorCode::OutOfBounds, "Invalid BSP pakfile lump offset/length");
    }

    const size_t ofs = static_cast<size_t>(pak.file_offset);
    const size_t len = static_cast<size_t>(pak.file_length);
    if (ofs > bsp_bytes.size() || len > bsp_bytes.size() - ofs) {
        return make_error(ErrorCode::OutOfBounds, "BSP pakfile lump out of bounds");
    }

    return std::vector<std::byte>(bsp_bytes.data() + ofs, bsp_bytes.data() + ofs + len);
}

Result<BspFile> parse_bsp(std::span<const std::byte> bsp_bytes, const BspParseOptions& options) {
    auto hdr_res = inspect_bsp_header(bsp_bytes);
    if (!hdr_res) return std::unexpected(hdr_res.error());
    const BspHeaderInfo& hdr = *hdr_res;

    if (hdr.version < k_min_supported_bsp_version || hdr.version > k_max_supported_bsp_version) {
        return make_error(ErrorCode::UnsupportedFeature, "Unsupported VBSP version {} (supported: {}-{})", hdr.version,
                          k_min_supported_bsp_version, k_max_supported_bsp_version);
    }

    BspFile bsp{};
    bsp.version = hdr.version;
    bsp.map_revision = hdr.map_revision;

    // Record pakfile slice metadata (validated against file bounds)
    {
        const BspLumpEntry& pak = hdr.lumps[static_cast<size_t>(BspLump::Pakfile)];
        if (pak.file_length > 0) {
            if (pak.file_offset < 0 || static_cast<size_t>(pak.file_offset) > bsp_bytes.size() ||
                static_cast<size_t>(pak.file_length) > bsp_bytes.size() - static_cast<size_t>(pak.file_offset)) {
                return make_error(ErrorCode::OutOfBounds, "BSP pakfile lump exceeds file bounds");
            }
            bsp.pakfile_offset = static_cast<uint32_t>(pak.file_offset);
            bsp.pakfile_length = static_cast<uint32_t>(pak.file_length);
        }
    }

    // 1. Entities (Lump 0)
    {
        auto lump = extract_lump_data(bsp_bytes, hdr, BspLump::Entities, options.max_lump_bytes);
        if (!lump) return std::unexpected(lump.error());
        if (!lump->bytes.empty()) {
            std::string_view txt(reinterpret_cast<const char*>(lump->bytes.data()), lump->bytes.size());
            auto ents = parse_entity_lump(txt);
            if (!ents) return std::unexpected(ents.error());
            bsp.entities = std::move(*ents);
        }
    }

    // 2. Planes (Lump 1)
    {
        auto lump = extract_lump_data(bsp_bytes, hdr, BspLump::Planes, options.max_lump_bytes);
        if (!lump) return std::unexpected(lump.error());
        if (auto ok = check_divisible(lump->bytes, k_disk_plane_size, "PLANES"); !ok)
            return std::unexpected(ok.error());
        const size_t count = lump->bytes.size() / k_disk_plane_size;
        bsp.planes.resize(count);
        for (size_t i = 0; i < count; ++i) {
            const size_t base = i * k_disk_plane_size;
            bsp.planes[i].normal =
                glm::vec3(util::read_le<float>(lump->bytes, base + 0), util::read_le<float>(lump->bytes, base + 4),
                          util::read_le<float>(lump->bytes, base + 8));
            bsp.planes[i].dist = util::read_le<float>(lump->bytes, base + 12);
            bsp.planes[i].type = util::read_le<int32_t>(lump->bytes, base + 16);
        }
    }

    // 3. TexData (Lump 2) + String Table (44) + String Data (43)
    {
        auto td_lump = extract_lump_data(bsp_bytes, hdr, BspLump::TexData, options.max_lump_bytes);
        if (!td_lump) return std::unexpected(td_lump.error());
        if (auto ok = check_divisible(td_lump->bytes, k_disk_tex_data_size, "TEXDATA"); !ok)
            return std::unexpected(ok.error());
        const size_t count = td_lump->bytes.size() / k_disk_tex_data_size;
        bsp.tex_data.resize(count);
        for (size_t i = 0; i < count; ++i) {
            const size_t base = i * k_disk_tex_data_size;
            bsp.tex_data[i].reflectivity = glm::vec3(util::read_le<float>(td_lump->bytes, base + 0),
                                                     util::read_le<float>(td_lump->bytes, base + 4),
                                                     util::read_le<float>(td_lump->bytes, base + 8));
            bsp.tex_data[i].name_string_table_id = util::read_le<int32_t>(td_lump->bytes, base + 12);
            bsp.tex_data[i].width = util::read_le<int32_t>(td_lump->bytes, base + 16);
            bsp.tex_data[i].height = util::read_le<int32_t>(td_lump->bytes, base + 20);
            bsp.tex_data[i].view_width = util::read_le<int32_t>(td_lump->bytes, base + 24);
            bsp.tex_data[i].view_height = util::read_le<int32_t>(td_lump->bytes, base + 28);
        }

        auto str_data = extract_lump_data(bsp_bytes, hdr, BspLump::TexDataStringData, options.max_lump_bytes);
        if (!str_data) return std::unexpected(str_data.error());
        auto str_table = extract_lump_data(bsp_bytes, hdr, BspLump::TexDataStringTable, options.max_lump_bytes);
        if (!str_table) return std::unexpected(str_table.error());
        if (auto ok = check_divisible(str_table->bytes, 4, "TEXDATA_STRING_TABLE"); !ok)
            return std::unexpected(ok.error());

        const size_t num_strings = str_table->bytes.size() / 4;
        bsp.tex_data_strings.resize(num_strings);
        const auto* raw_chars = reinterpret_cast<const char*>(str_data->bytes.data());
        const size_t raw_len = str_data->bytes.size();

        for (size_t i = 0; i < num_strings; ++i) {
            const int32_t str_ofs = util::read_le<int32_t>(str_table->bytes, i * 4);
            if (str_ofs < 0 || static_cast<size_t>(str_ofs) >= raw_len) {
                return make_error(ErrorCode::OutOfBounds,
                                  "TexData string offset {} out of bounds (string data size {})", str_ofs, raw_len);
            }
            const size_t start = static_cast<size_t>(str_ofs);
            size_t end = start;
            while (end < raw_len && raw_chars[end] != '\0') {
                ++end;
            }
            bsp.tex_data_strings[i].assign(raw_chars + start, end - start);
        }
    }

    // 4. Vertexes (Lump 3)
    {
        auto lump = extract_lump_data(bsp_bytes, hdr, BspLump::Vertexes, options.max_lump_bytes);
        if (!lump) return std::unexpected(lump.error());
        if (auto ok = check_divisible(lump->bytes, k_disk_vertex_size, "VERTEXES"); !ok)
            return std::unexpected(ok.error());
        const size_t count = lump->bytes.size() / k_disk_vertex_size;
        bsp.vertices.resize(count);
        for (size_t i = 0; i < count; ++i) {
            const size_t base = i * k_disk_vertex_size;
            bsp.vertices[i] =
                glm::vec3(util::read_le<float>(lump->bytes, base + 0), util::read_le<float>(lump->bytes, base + 4),
                          util::read_le<float>(lump->bytes, base + 8));
        }
    }

    // 4b. Smooth vertex normals (Lump 30 + Lump 31, optional)
    {
        auto vn_lump = extract_lump_data(bsp_bytes, hdr, BspLump::VertNormals, options.max_lump_bytes);
        auto vni_lump = extract_lump_data(bsp_bytes, hdr, BspLump::VertNormalIndices, options.max_lump_bytes);
        if (vn_lump && vni_lump && !vn_lump->bytes.empty() && !vni_lump->bytes.empty() &&
            (vn_lump->bytes.size() % 12u) == 0u && (vni_lump->bytes.size() % 2u) == 0u) {
            const size_t vn_count = vn_lump->bytes.size() / 12u;
            bsp.vert_normals.resize(vn_count);
            for (size_t i = 0; i < vn_count; ++i) {
                const size_t base = i * 12u;
                bsp.vert_normals[i] = glm::vec3(util::read_le<float>(vn_lump->bytes, base + 0),
                                                util::read_le<float>(vn_lump->bytes, base + 4),
                                                util::read_le<float>(vn_lump->bytes, base + 8));
            }
            const size_t vni_count = vni_lump->bytes.size() / 2u;
            bsp.vert_normal_indices.resize(vni_count);
            for (size_t i = 0; i < vni_count; ++i) {
                bsp.vert_normal_indices[i] = util::read_le<uint16_t>(vni_lump->bytes, i * 2u);
            }
        }
    }

    // 5. Visibility (Lump 4)
    {
        auto lump = extract_lump_data(bsp_bytes, hdr, BspLump::Visibility, options.max_lump_bytes);
        if (!lump) return std::unexpected(lump.error());
        auto vis_res = parse_visibility_lump(lump->bytes, options.max_pvs_table_bytes);
        if (!vis_res) return std::unexpected(vis_res.error());
        bsp.visibility = std::move(*vis_res);
    }

    // 6. Nodes (Lump 5)
    {
        auto lump = extract_lump_data(bsp_bytes, hdr, BspLump::Nodes, options.max_lump_bytes);
        if (!lump) return std::unexpected(lump.error());
        if (auto ok = check_divisible(lump->bytes, k_disk_node_size, "NODES"); !ok) return std::unexpected(ok.error());
        const size_t count = lump->bytes.size() / k_disk_node_size;
        bsp.nodes.resize(count);
        for (size_t i = 0; i < count; ++i) {
            const size_t base = i * k_disk_node_size;
            bsp.nodes[i].plane_num = util::read_le<int32_t>(lump->bytes, base + 0);
            bsp.nodes[i].children[0] = util::read_le<int32_t>(lump->bytes, base + 4);
            bsp.nodes[i].children[1] = util::read_le<int32_t>(lump->bytes, base + 8);
            bsp.nodes[i].mins = glm::vec3(static_cast<float>(util::read_le<int16_t>(lump->bytes, base + 12)),
                                          static_cast<float>(util::read_le<int16_t>(lump->bytes, base + 14)),
                                          static_cast<float>(util::read_le<int16_t>(lump->bytes, base + 16)));
            bsp.nodes[i].maxs = glm::vec3(static_cast<float>(util::read_le<int16_t>(lump->bytes, base + 18)),
                                          static_cast<float>(util::read_le<int16_t>(lump->bytes, base + 20)),
                                          static_cast<float>(util::read_le<int16_t>(lump->bytes, base + 22)));
            bsp.nodes[i].first_face = util::read_le<uint16_t>(lump->bytes, base + 24);
            bsp.nodes[i].num_faces = util::read_le<uint16_t>(lump->bytes, base + 26);
            bsp.nodes[i].area = util::read_le<int16_t>(lump->bytes, base + 28);
        }
    }

    // 7. TexInfo (Lump 6)
    {
        auto lump = extract_lump_data(bsp_bytes, hdr, BspLump::TexInfo, options.max_lump_bytes);
        if (!lump) return std::unexpected(lump.error());
        if (auto ok = check_divisible(lump->bytes, k_disk_tex_info_size, "TEXINFO"); !ok)
            return std::unexpected(ok.error());
        const size_t count = lump->bytes.size() / k_disk_tex_info_size;
        bsp.tex_info.resize(count);
        for (size_t i = 0; i < count; ++i) {
            const size_t base = i * k_disk_tex_info_size;
            for (size_t row = 0; row < 2; ++row) {
                bsp.tex_info[i].texture_vecs[row] = glm::vec4(util::read_le<float>(lump->bytes, base + row * 16 + 0),
                                                              util::read_le<float>(lump->bytes, base + row * 16 + 4),
                                                              util::read_le<float>(lump->bytes, base + row * 16 + 8),
                                                              util::read_le<float>(lump->bytes, base + row * 16 + 12));
                bsp.tex_info[i].lightmap_vecs[row] =
                    glm::vec4(util::read_le<float>(lump->bytes, base + 32 + row * 16 + 0),
                              util::read_le<float>(lump->bytes, base + 32 + row * 16 + 4),
                              util::read_le<float>(lump->bytes, base + 32 + row * 16 + 8),
                              util::read_le<float>(lump->bytes, base + 32 + row * 16 + 12));
            }
            bsp.tex_info[i].flags = util::read_le<uint32_t>(lump->bytes, base + 64);
            bsp.tex_info[i].tex_data = util::read_le<int32_t>(lump->bytes, base + 68);
        }
    }

    // 8. Synchronized HDR / LDR Face + Lighting Pair (Spec v3.1 Section 6.3)
    // NEVER mix LUMP_FACES_HDR with LUMP_LIGHTING or LUMP_FACES with LUMP_LIGHTING_HDR!
    {
        const bool has_hdr_pair = hdr.lumps[static_cast<size_t>(BspLump::FacesHdr)].file_length > 0 &&
                                  hdr.lumps[static_cast<size_t>(BspLump::LightingHdr)].file_length > 0;
        const bool has_ldr_faces = hdr.lumps[static_cast<size_t>(BspLump::Faces)].file_length > 0;

        bsp.using_hdr = (options.prefer_hdr && has_hdr_pair) || (!has_ldr_faces && has_hdr_pair);
        const BspLump face_lump_id = bsp.using_hdr ? BspLump::FacesHdr : BspLump::Faces;
        const BspLump light_lump_id = bsp.using_hdr ? BspLump::LightingHdr : BspLump::Lighting;

        auto face_lump = extract_lump_data(bsp_bytes, hdr, face_lump_id, options.max_lump_bytes);
        if (!face_lump) return std::unexpected(face_lump.error());
        if (auto ok = check_divisible(face_lump->bytes, k_disk_face_size, bsp.using_hdr ? "FACES_HDR" : "FACES"); !ok) {
            return std::unexpected(ok.error());
        }

        const size_t face_count = face_lump->bytes.size() / k_disk_face_size;
        bsp.faces.resize(face_count);
        for (size_t i = 0; i < face_count; ++i) {
            const size_t base = i * k_disk_face_size;
            BspFace& f = bsp.faces[i];
            f.plane_num = util::read_le<uint16_t>(face_lump->bytes, base + 0);
            f.side = std::to_integer<uint8_t>(face_lump->bytes[base + 2]);
            f.on_node = std::to_integer<uint8_t>(face_lump->bytes[base + 3]);
            f.first_edge = util::read_le<int32_t>(face_lump->bytes, base + 4);
            f.num_edges = util::read_le<int16_t>(face_lump->bytes, base + 8);
            f.tex_info = util::read_le<int16_t>(face_lump->bytes, base + 10);
            f.disp_info = util::read_le<int16_t>(face_lump->bytes, base + 12);
            f.surface_fog_volume_id = util::read_le<int16_t>(face_lump->bytes, base + 14);
            for (size_t s = 0; s < 4; ++s) {
                f.styles[s] = std::to_integer<uint8_t>(face_lump->bytes[base + 16 + s]);
            }
            f.light_offset = util::read_le<int32_t>(face_lump->bytes, base + 20);
            f.area = util::read_le<float>(face_lump->bytes, base + 24);
            f.lightmap_mins_in_luxels.x = util::read_le<int32_t>(face_lump->bytes, base + 28);
            f.lightmap_mins_in_luxels.y = util::read_le<int32_t>(face_lump->bytes, base + 32);
            f.lightmap_size_in_luxels.x = util::read_le<int32_t>(face_lump->bytes, base + 36);
            f.lightmap_size_in_luxels.y = util::read_le<int32_t>(face_lump->bytes, base + 40);
            f.orig_face = util::read_le<int32_t>(face_lump->bytes, base + 44);
            f.num_prims = util::read_le<uint16_t>(face_lump->bytes, base + 48);
            f.first_prim_id = util::read_le<uint16_t>(face_lump->bytes, base + 50);
            f.smoothing_groups = util::read_le<uint32_t>(face_lump->bytes, base + 52);
        }

        auto light_lump = extract_lump_data(bsp_bytes, hdr, light_lump_id, options.max_lump_bytes);
        if (!light_lump) return std::unexpected(light_lump.error());
        if (auto ok =
                check_divisible(light_lump->bytes, k_disk_lighting_size, bsp.using_hdr ? "LIGHTING_HDR" : "LIGHTING");
            !ok) {
            return std::unexpected(ok.error());
        }

        const size_t sample_count = light_lump->bytes.size() / k_disk_lighting_size;
        bsp.lighting.resize(sample_count);
        for (size_t i = 0; i < sample_count; ++i) {
            const size_t base = i * k_disk_lighting_size;
            bsp.lighting[i].r = std::to_integer<uint8_t>(light_lump->bytes[base + 0]);
            bsp.lighting[i].g = std::to_integer<uint8_t>(light_lump->bytes[base + 1]);
            bsp.lighting[i].b = std::to_integer<uint8_t>(light_lump->bytes[base + 2]);
            bsp.lighting[i].exponent = static_cast<int8_t>(std::to_integer<uint8_t>(light_lump->bytes[base + 3]));
        }
    }

    // 9. Leafs (Lump 10) - handles both v19 (lump version 0, 56 bytes with embedded ambient cube)
    //    and v20+ (lump version >= 1, 32 bytes).
    {
        auto lump = extract_lump_data(bsp_bytes, hdr, BspLump::Leafs, options.max_lump_bytes);
        if (!lump) return std::unexpected(lump.error());
        if (!lump->bytes.empty()) {
            const int32_t amb_idx_len =
                std::max(hdr.lumps[static_cast<size_t>(BspLump::LeafAmbientIndexHdr)].file_length,
                         hdr.lumps[static_cast<size_t>(BspLump::LeafAmbientIndex)].file_length);
            const bool matches_v20_ambient_index =
                (amb_idx_len > 0 &&
                 (static_cast<size_t>(amb_idx_len) / 4u) * k_disk_leaf_v20_size == lump->bytes.size());
            const bool is_v19_leaf =
                (lump->version == 0) && !matches_v20_ambient_index && (lump->bytes.size() % k_disk_leaf_v19_size == 0);
            const size_t stride = is_v19_leaf ? k_disk_leaf_v19_size : k_disk_leaf_v20_size;
            if (auto ok = check_divisible(lump->bytes, stride, "LEAFS"); !ok) return std::unexpected(ok.error());

            const size_t count = lump->bytes.size() / stride;
            bsp.leafs.resize(count);
            for (size_t i = 0; i < count; ++i) {
                const size_t base = i * stride;
                BspLeaf& lf = bsp.leafs[i];
                lf.contents = util::read_le<int32_t>(lump->bytes, base + 0);
                lf.cluster = util::read_le<int16_t>(lump->bytes, base + 4);
                const uint16_t area_flags = util::read_le<uint16_t>(lump->bytes, base + 6);
                lf.area = static_cast<uint16_t>(area_flags & 0x01FFu);
                lf.flags = static_cast<uint16_t>((area_flags >> 9u) & 0x007Fu);
                lf.mins = glm::vec3(static_cast<float>(util::read_le<int16_t>(lump->bytes, base + 8)),
                                    static_cast<float>(util::read_le<int16_t>(lump->bytes, base + 10)),
                                    static_cast<float>(util::read_le<int16_t>(lump->bytes, base + 12)));
                lf.maxs = glm::vec3(static_cast<float>(util::read_le<int16_t>(lump->bytes, base + 14)),
                                    static_cast<float>(util::read_le<int16_t>(lump->bytes, base + 16)),
                                    static_cast<float>(util::read_le<int16_t>(lump->bytes, base + 18)));
                lf.first_leaf_face = util::read_le<uint16_t>(lump->bytes, base + 20);
                lf.num_leaf_faces = util::read_le<uint16_t>(lump->bytes, base + 22);
                lf.first_leaf_brush = util::read_le<uint16_t>(lump->bytes, base + 24);
                lf.num_leaf_brushes = util::read_le<uint16_t>(lump->bytes, base + 26);
                lf.leaf_water_data_id = util::read_le<int16_t>(lump->bytes, base + 28);

                if (is_v19_leaf) {
                    lf.has_embedded_ambient = true;
                    for (size_t side = 0; side < 6; ++side) {
                        const size_t ofs = base + 30 + side * 4;
                        lf.embedded_ambient_cube[side].r = std::to_integer<uint8_t>(lump->bytes[ofs + 0]);
                        lf.embedded_ambient_cube[side].g = std::to_integer<uint8_t>(lump->bytes[ofs + 1]);
                        lf.embedded_ambient_cube[side].b = std::to_integer<uint8_t>(lump->bytes[ofs + 2]);
                        lf.embedded_ambient_cube[side].exponent =
                            static_cast<int8_t>(std::to_integer<uint8_t>(lump->bytes[ofs + 3]));
                    }
                }
            }
        }
    }

    // 10. Edges (Lump 12)
    {
        auto lump = extract_lump_data(bsp_bytes, hdr, BspLump::Edges, options.max_lump_bytes);
        if (!lump) return std::unexpected(lump.error());
        if (auto ok = check_divisible(lump->bytes, k_disk_edge_size, "EDGES"); !ok) return std::unexpected(ok.error());
        const size_t count = lump->bytes.size() / k_disk_edge_size;
        bsp.edges.resize(count);
        for (size_t i = 0; i < count; ++i) {
            const size_t base = i * k_disk_edge_size;
            bsp.edges[i].v0 = util::read_le<uint16_t>(lump->bytes, base + 0);
            bsp.edges[i].v1 = util::read_le<uint16_t>(lump->bytes, base + 2);
        }
    }

    // 11. SurfEdges (Lump 13)
    {
        auto lump = extract_lump_data(bsp_bytes, hdr, BspLump::SurfEdges, options.max_lump_bytes);
        if (!lump) return std::unexpected(lump.error());
        if (auto ok = check_divisible(lump->bytes, k_disk_surf_edge_size, "SURFEDGES"); !ok)
            return std::unexpected(ok.error());
        const size_t count = lump->bytes.size() / k_disk_surf_edge_size;
        bsp.surf_edges.resize(count);
        for (size_t i = 0; i < count; ++i) {
            bsp.surf_edges[i] = util::read_le<int32_t>(lump->bytes, i * k_disk_surf_edge_size);
        }
    }

    // 12. Models (Lump 14)
    {
        auto lump = extract_lump_data(bsp_bytes, hdr, BspLump::Models, options.max_lump_bytes);
        if (!lump) return std::unexpected(lump.error());
        if (auto ok = check_divisible(lump->bytes, k_disk_model_size, "MODELS"); !ok)
            return std::unexpected(ok.error());
        const size_t count = lump->bytes.size() / k_disk_model_size;
        bsp.models.resize(count);
        for (size_t i = 0; i < count; ++i) {
            const size_t base = i * k_disk_model_size;
            bsp.models[i].mins =
                glm::vec3(util::read_le<float>(lump->bytes, base + 0), util::read_le<float>(lump->bytes, base + 4),
                          util::read_le<float>(lump->bytes, base + 8));
            bsp.models[i].maxs =
                glm::vec3(util::read_le<float>(lump->bytes, base + 12), util::read_le<float>(lump->bytes, base + 16),
                          util::read_le<float>(lump->bytes, base + 20));
            bsp.models[i].origin =
                glm::vec3(util::read_le<float>(lump->bytes, base + 24), util::read_le<float>(lump->bytes, base + 28),
                          util::read_le<float>(lump->bytes, base + 32));
            bsp.models[i].head_node = util::read_le<int32_t>(lump->bytes, base + 36);
            bsp.models[i].first_face = util::read_le<int32_t>(lump->bytes, base + 40);
            bsp.models[i].num_faces = util::read_le<int32_t>(lump->bytes, base + 44);
        }
    }

    // 13. LeafFaces (Lump 16)
    {
        auto lump = extract_lump_data(bsp_bytes, hdr, BspLump::LeafFaces, options.max_lump_bytes);
        if (!lump) return std::unexpected(lump.error());
        if (auto ok = check_divisible(lump->bytes, k_disk_leaf_face_size, "LEAFFACES"); !ok)
            return std::unexpected(ok.error());
        const size_t count = lump->bytes.size() / k_disk_leaf_face_size;
        bsp.leaf_faces.resize(count);
        for (size_t i = 0; i < count; ++i) {
            bsp.leaf_faces[i] = util::read_le<uint16_t>(lump->bytes, i * k_disk_leaf_face_size);
        }
    }

    // 14. DispInfo (Lump 26)
    {
        auto lump = extract_lump_data(bsp_bytes, hdr, BspLump::DispInfo, options.max_lump_bytes);
        if (!lump) return std::unexpected(lump.error());
        if (auto ok = check_divisible(lump->bytes, k_disk_disp_info_size, "DISPINFO"); !ok)
            return std::unexpected(ok.error());
        const size_t count = lump->bytes.size() / k_disk_disp_info_size;
        bsp.disp_infos.resize(count);
        for (size_t i = 0; i < count; ++i) {
            const size_t base = i * k_disk_disp_info_size;
            BspDispInfo& d = bsp.disp_infos[i];
            d.start_position =
                glm::vec3(util::read_le<float>(lump->bytes, base + 0), util::read_le<float>(lump->bytes, base + 4),
                          util::read_le<float>(lump->bytes, base + 8));
            d.disp_vert_start = util::read_le<int32_t>(lump->bytes, base + 12);
            d.disp_tri_start = util::read_le<int32_t>(lump->bytes, base + 16);
            d.power = util::read_le<int32_t>(lump->bytes, base + 20);
            d.min_tess = util::read_le<int32_t>(lump->bytes, base + 24);
            d.has_multiblend = (static_cast<uint32_t>(d.min_tess) & 0x40000000u) != 0u;
            d.smoothing_angle = util::read_le<float>(lump->bytes, base + 28);
            d.contents = util::read_le<int32_t>(lump->bytes, base + 32);
            d.map_face = util::read_le<uint16_t>(lump->bytes, base + 36);
            // 2 bytes alignment padding at base + 38
            d.lightmap_alpha_start = util::read_le<int32_t>(lump->bytes, base + 40);
            d.lightmap_sample_position_start = util::read_le<int32_t>(lump->bytes, base + 44);
        }
    }

    // 15. DispVerts (Lump 33)
    {
        auto lump = extract_lump_data(bsp_bytes, hdr, BspLump::DispVerts, options.max_lump_bytes);
        if (!lump) return std::unexpected(lump.error());
        if (auto ok = check_divisible(lump->bytes, k_disk_disp_vert_size, "DISP_VERTS"); !ok)
            return std::unexpected(ok.error());
        const size_t count = lump->bytes.size() / k_disk_disp_vert_size;
        bsp.disp_verts.resize(count);
        for (size_t i = 0; i < count; ++i) {
            const size_t base = i * k_disk_disp_vert_size;
            bsp.disp_verts[i].vec =
                glm::vec3(util::read_le<float>(lump->bytes, base + 0), util::read_le<float>(lump->bytes, base + 4),
                          util::read_le<float>(lump->bytes, base + 8));
            bsp.disp_verts[i].dist = util::read_le<float>(lump->bytes, base + 12);
            bsp.disp_verts[i].alpha = util::read_le<float>(lump->bytes, base + 16);
        }
    }

    // 15b. DispMultiBlend (Lump 61, 80 bytes per vertex)
    {
        constexpr size_t k_disk_disp_multiblend_size = 80;
        if (hdr.lumps[static_cast<size_t>(BspLump::DispMultiBlend)].file_length > 0) {
            auto lump = extract_lump_data(bsp_bytes, hdr, BspLump::DispMultiBlend, options.max_lump_bytes);
            if (!lump) {
                log::warn("Failed to extract DispMultiBlend lump 61: {}", lump.error().message);
            } else if ((lump->bytes.size() % k_disk_disp_multiblend_size) != 0) {
                log::warn("DispMultiBlend lump 61 byte length {} is not a multiple of {}", lump->bytes.size(),
                          k_disk_disp_multiblend_size);
            } else {
                const size_t count = lump->bytes.size() / k_disk_disp_multiblend_size;
                if (util::has_array_range(lump->bytes, 0, count, k_disk_disp_multiblend_size)) {
                    bsp.disp_multiblends.resize(count);
                    size_t pos = 0;
                    bool ok = true;
                    for (size_t i = 0; i < count && ok; ++i) {
                        BspDispMultiBlend& mb = bsp.disp_multiblends[i];
                        ok = util::read_le_checked(lump->bytes, pos, mb.multiblend.x) &&
                             util::read_le_checked(lump->bytes, pos, mb.multiblend.y) &&
                             util::read_le_checked(lump->bytes, pos, mb.multiblend.z) &&
                             util::read_le_checked(lump->bytes, pos, mb.multiblend.w) &&
                             util::read_le_checked(lump->bytes, pos, mb.alphablend.x) &&
                             util::read_le_checked(lump->bytes, pos, mb.alphablend.y) &&
                             util::read_le_checked(lump->bytes, pos, mb.alphablend.z) &&
                             util::read_le_checked(lump->bytes, pos, mb.alphablend.w);
                        for (size_t c = 0; c < 4 && ok; ++c) {
                            ok = util::read_le_checked(lump->bytes, pos, mb.multiblend_colors[c].x) &&
                                 util::read_le_checked(lump->bytes, pos, mb.multiblend_colors[c].y) &&
                                 util::read_le_checked(lump->bytes, pos, mb.multiblend_colors[c].z);
                        }
                    }
                    if (!ok) {
                        bsp.disp_multiblends.clear();
                    }
                }
            }
        }
    }

    // 16. WorldLights (Lump 54 HDR / Lump 15 LDR; v0 = 88 bytes, v1 = 100 bytes with shadow_cast_offset)
    {
        constexpr size_t k_disk_world_light_v0_size = 88;
        constexpr size_t k_disk_world_light_v1_size = 100;
        const bool use_hdr_wl =
            bsp.using_hdr && hdr.lumps[static_cast<size_t>(BspLump::WorldLightsHdr)].file_length > 0;
        const BspLump wl_lump_id = use_hdr_wl ? BspLump::WorldLightsHdr : BspLump::WorldLights;
        if (hdr.lumps[static_cast<size_t>(wl_lump_id)].file_length > 0) {
            auto lump = extract_lump_data(bsp_bytes, hdr, wl_lump_id, options.max_lump_bytes);
            if (!lump) {
                log::warn("Failed to extract WorldLights lump {}: {}", static_cast<uint32_t>(wl_lump_id),
                          lump.error().message);
            } else {
                const bool is_v1 = lump->version >= 1;
                const size_t stride = is_v1 ? k_disk_world_light_v1_size : k_disk_world_light_v0_size;
                if ((lump->bytes.size() % stride) != 0) {
                    log::warn("WorldLights lump {} (v{}) byte length {} is not a multiple of {}",
                              static_cast<uint32_t>(wl_lump_id), lump->version, lump->bytes.size(), stride);
                } else {
                    const size_t count = lump->bytes.size() / stride;
                    if (util::has_array_range(lump->bytes, 0, count, stride)) {
                        bsp.world_lights.resize(count);
                        size_t pos = 0;
                        bool ok = true;
                        for (size_t i = 0; i < count && ok; ++i) {
                            BspWorldLight& wl = bsp.world_lights[i];
                            int32_t raw_type = 0;
                            ok = util::read_le_checked(lump->bytes, pos, wl.origin.x) &&
                                 util::read_le_checked(lump->bytes, pos, wl.origin.y) &&
                                 util::read_le_checked(lump->bytes, pos, wl.origin.z) &&
                                 util::read_le_checked(lump->bytes, pos, wl.intensity.x) &&
                                 util::read_le_checked(lump->bytes, pos, wl.intensity.y) &&
                                 util::read_le_checked(lump->bytes, pos, wl.intensity.z) &&
                                 util::read_le_checked(lump->bytes, pos, wl.normal.x) &&
                                 util::read_le_checked(lump->bytes, pos, wl.normal.y) &&
                                 util::read_le_checked(lump->bytes, pos, wl.normal.z);
                            if (ok && is_v1) {
                                ok = util::read_le_checked(lump->bytes, pos, wl.shadow_cast_offset.x) &&
                                     util::read_le_checked(lump->bytes, pos, wl.shadow_cast_offset.y) &&
                                     util::read_le_checked(lump->bytes, pos, wl.shadow_cast_offset.z);
                            }
                            if (ok) {
                                ok = util::read_le_checked(lump->bytes, pos, wl.cluster) &&
                                     util::read_le_checked(lump->bytes, pos, raw_type) &&
                                     util::read_le_checked(lump->bytes, pos, wl.style) &&
                                     util::read_le_checked(lump->bytes, pos, wl.stop_dot) &&
                                     util::read_le_checked(lump->bytes, pos, wl.stop_dot2) &&
                                     util::read_le_checked(lump->bytes, pos, wl.exponent) &&
                                     util::read_le_checked(lump->bytes, pos, wl.radius) &&
                                     util::read_le_checked(lump->bytes, pos, wl.constant_attn) &&
                                     util::read_le_checked(lump->bytes, pos, wl.linear_attn) &&
                                     util::read_le_checked(lump->bytes, pos, wl.quadratic_attn) &&
                                     util::read_le_checked(lump->bytes, pos, wl.flags) &&
                                     util::read_le_checked(lump->bytes, pos, wl.texinfo) &&
                                     util::read_le_checked(lump->bytes, pos, wl.owner);
                                wl.type = static_cast<WorldLightType>(raw_type);
                            }
                        }
                        if (!ok) {
                            bsp.world_lights.clear();
                        }
                    }
                }
            }
        }
    }

    // 17. LeafAmbientIndex + LeafAmbientLighting (Lumps 51+55 HDR / 52+56 LDR)
    {
        constexpr size_t k_disk_ambient_index_size = 4;
        constexpr size_t k_disk_ambient_sample_size = 28;
        const bool use_hdr_amb = bsp.using_hdr &&
                                 hdr.lumps[static_cast<size_t>(BspLump::LeafAmbientIndexHdr)].file_length > 0 &&
                                 hdr.lumps[static_cast<size_t>(BspLump::LeafAmbientLightingHdr)].file_length > 0;
        const BspLump idx_id = use_hdr_amb ? BspLump::LeafAmbientIndexHdr : BspLump::LeafAmbientIndex;
        const BspLump lit_id = use_hdr_amb ? BspLump::LeafAmbientLightingHdr : BspLump::LeafAmbientLighting;

        if (hdr.lumps[static_cast<size_t>(idx_id)].file_length > 0 &&
            hdr.lumps[static_cast<size_t>(lit_id)].file_length > 0) {
            auto idx_lump = extract_lump_data(bsp_bytes, hdr, idx_id, options.max_lump_bytes);
            auto lit_lump = extract_lump_data(bsp_bytes, hdr, lit_id, options.max_lump_bytes);
            if (!idx_lump || !lit_lump) {
                log::warn("Failed to extract LeafAmbient lumps ({}/{})", static_cast<uint32_t>(idx_id),
                          static_cast<uint32_t>(lit_id));
            } else if ((idx_lump->bytes.size() % k_disk_ambient_index_size) != 0 ||
                       (lit_lump->bytes.size() % k_disk_ambient_sample_size) != 0) {
                log::warn("LeafAmbient lump size mismatch (idx={}, lit={})", idx_lump->bytes.size(),
                          lit_lump->bytes.size());
            } else {
                const size_t idx_count = idx_lump->bytes.size() / k_disk_ambient_index_size;
                bsp.leaf_ambient_index.resize(idx_count);
                for (size_t i = 0; i < idx_count; ++i) {
                    const size_t base = i * k_disk_ambient_index_size;
                    bsp.leaf_ambient_index[i].sample_count = util::read_le<uint16_t>(idx_lump->bytes, base + 0);
                    bsp.leaf_ambient_index[i].first_sample = util::read_le<uint16_t>(idx_lump->bytes, base + 2);
                }
                const size_t smp_count = lit_lump->bytes.size() / k_disk_ambient_sample_size;
                bsp.leaf_ambient_samples.resize(smp_count);
                for (size_t i = 0; i < smp_count; ++i) {
                    const size_t base = i * k_disk_ambient_sample_size;
                    BspAmbientSample& smp = bsp.leaf_ambient_samples[i];
                    for (size_t f = 0; f < 6; ++f) {
                        const size_t fb = base + f * 4u;
                        smp.cube[f].r = std::to_integer<uint8_t>(lit_lump->bytes[fb + 0]);
                        smp.cube[f].g = std::to_integer<uint8_t>(lit_lump->bytes[fb + 1]);
                        smp.cube[f].b = std::to_integer<uint8_t>(lit_lump->bytes[fb + 2]);
                        smp.cube[f].exponent = static_cast<int8_t>(std::to_integer<uint8_t>(lit_lump->bytes[fb + 3]));
                    }
                    smp.x = std::to_integer<uint8_t>(lit_lump->bytes[base + 24]);
                    smp.y = std::to_integer<uint8_t>(lit_lump->bytes[base + 25]);
                    smp.z = std::to_integer<uint8_t>(lit_lump->bytes[base + 26]);
                }
            }
        }
    }

    // 18. GameLump 'sprp' static props (Lump 35; supports v4/v5/v6/v7-v10)
    {
        const BspLumpEntry& gl_entry = hdr.lumps[static_cast<size_t>(BspLump::GameLump)];
        if (gl_entry.file_offset >= 0 && gl_entry.file_length >= 4 &&
            static_cast<size_t>(gl_entry.file_offset) <= bsp_bytes.size() &&
            static_cast<size_t>(gl_entry.file_length) <= bsp_bytes.size() - static_cast<size_t>(gl_entry.file_offset)) {
            const std::span<const std::byte> gl_span =
                bsp_bytes.subspan(static_cast<size_t>(gl_entry.file_offset), static_cast<size_t>(gl_entry.file_length));
            const int32_t gl_count = util::read_le<int32_t>(gl_span, 0);
            if (gl_count >= 0 && 4ull + static_cast<uint64_t>(gl_count) * 16ull <= gl_span.size()) {
                for (int32_t g = 0; g < gl_count; ++g) {
                    const size_t go = 4u + static_cast<size_t>(g) * 16u;
                    const uint32_t id = util::read_le<uint32_t>(gl_span, go + 0); // 'sprp' LE = 0x73707270
                    const uint16_t flags = util::read_le<uint16_t>(gl_span, go + 4);
                    const uint16_t ver = util::read_le<uint16_t>(gl_span, go + 6);
                    const int32_t file_off = util::read_le<int32_t>(gl_span, go + 8);
                    const int32_t file_len = util::read_le<int32_t>(gl_span, go + 12);
                    if (id != 0x73707270u) continue;
                    if (file_off < 0 || file_len <= 0 || static_cast<size_t>(file_off) > bsp_bytes.size() ||
                        static_cast<size_t>(file_len) > bsp_bytes.size() - static_cast<size_t>(file_off)) {
                        break;
                    }

                    std::vector<std::byte> decomp;
                    std::span<const std::byte> sprp{};
                    if ((flags & 0x01u) != 0u) {
                        // Some VBSP compilers store uncompressed length in file_len for LZMA GameLumps.
                        size_t max_span = bsp_bytes.size() - static_cast<size_t>(file_off);
                        for (int32_t g2 = 0; g2 < gl_count; ++g2) {
                            const int32_t other_off =
                                util::read_le<int32_t>(gl_span, 4u + static_cast<size_t>(g2) * 16u + 8u);
                            if (other_off > file_off && static_cast<size_t>(other_off - file_off) < max_span) {
                                max_span = static_cast<size_t>(other_off - file_off);
                            }
                        }
                        auto raw_lz = bsp_bytes.subspan(static_cast<size_t>(file_off), max_span);
                        auto lz = vfs::decompress_source_lzma_lump(raw_lz, options.max_lump_bytes);
                        if (!lz) {
                            log::warn("Failed to decompress LZMA 'sprp' GameLump: {}", lz.error().message);
                            break;
                        }
                        decomp = std::move(*lz);
                        sprp = decomp;
                    } else {
                        sprp = bsp_bytes.subspan(static_cast<size_t>(file_off), static_cast<size_t>(file_len));
                    }

                    if (sprp.size() < 4) break;
                    size_t cur = 0;
                    const int32_t dict_count = util::read_le<int32_t>(sprp, cur);
                    cur += 4;
                    if (dict_count < 0 || cur + 4ull > sprp.size() ||
                        static_cast<size_t>(dict_count) > (sprp.size() - cur - 4u) / 128u) {
                        break;
                    }
                    bsp.static_prop_dict.reserve(static_cast<size_t>(dict_count));
                    for (int32_t d = 0; d < dict_count; ++d) {
                        bsp.static_prop_dict.push_back(util::read_cstr_bounded(sprp, cur, 128));
                        cur += 128;
                    }

                    const int32_t leaf_count = util::read_le<int32_t>(sprp, cur);
                    cur += 4;
                    if (leaf_count < 0 || cur + 4ull > sprp.size() ||
                        static_cast<size_t>(leaf_count) > (sprp.size() - cur - 4u) / 2u) {
                        break;
                    }
                    cur += static_cast<size_t>(leaf_count) * 2u;

                    const int32_t prop_count = util::read_le<int32_t>(sprp, cur);
                    cur += 4;
                    if (prop_count <= 0) break;

                    const size_t rem = sprp.size() - cur;
                    size_t stride = 0;
                    switch (ver) {
                    case 4:
                        stride = 56u;
                        break;
                    case 5:
                        stride = 60u;
                        break;
                    case 6:
                        stride = 64u;
                        break;
                    case 7:
                    case 8:
                        stride = 68u;
                        break;
                    case 9:
                        stride = 72u;
                        break;
                    case 10:
                        stride = 76u;
                        break;
                    default:
                        if ((rem % static_cast<size_t>(prop_count)) == 0) {
                            stride = rem / static_cast<size_t>(prop_count);
                        }
                        break;
                    }
                    if (stride < 56u || static_cast<size_t>(prop_count) > rem / stride) {
                        log::warn("Unsupported/truncated 'sprp' v{} prop array (count={}, rem={})", ver, prop_count,
                                  rem);
                        break;
                    }

                    bsp.static_props.reserve(static_cast<size_t>(prop_count));
                    for (int32_t p = 0; p < prop_count; ++p) {
                        const size_t po = cur + static_cast<size_t>(p) * stride;
                        BspStaticProp sp{};
                        sp.sprp_index = static_cast<uint32_t>(p);
                        sp.origin = glm::vec3(util::read_le<float>(sprp, po + 0), util::read_le<float>(sprp, po + 4),
                                              util::read_le<float>(sprp, po + 8));
                        sp.angles = glm::vec3(util::read_le<float>(sprp, po + 12), util::read_le<float>(sprp, po + 16),
                                              util::read_le<float>(sprp, po + 20));
                        sp.prop_type = util::read_le<uint16_t>(sprp, po + 24);
                        sp.first_leaf = util::read_le<uint16_t>(sprp, po + 26);
                        sp.leaf_count = util::read_le<uint16_t>(sprp, po + 28);
                        sp.solid = std::to_integer<uint8_t>(sprp[po + 30]);
                        sp.flags = std::to_integer<uint8_t>(sprp[po + 31]);
                        sp.skin = util::read_le<int32_t>(sprp, po + 32);
                        sp.fade_min_dist = util::read_le<float>(sprp, po + 36);
                        sp.fade_max_dist = util::read_le<float>(sprp, po + 40);
                        sp.lighting_origin =
                            glm::vec3(util::read_le<float>(sprp, po + 44), util::read_le<float>(sprp, po + 48),
                                      util::read_le<float>(sprp, po + 52));
                        sp.has_lighting_origin = (sp.flags & k_static_prop_flag_use_lighting_origin) != 0u;
                        if (ver >= 5 && stride >= 60u) {
                            sp.forced_fade_scale = util::read_le<float>(sprp, po + 56);
                        }
                        if (sp.prop_type < bsp.static_prop_dict.size()) {
                            bsp.static_props.push_back(sp);
                        }
                    }
                    break;
                }
            }
        }
    }

    // Structural cross-index sanity validation so downstream renderers never hit OOB indices.
    for (size_t i = 0; i < bsp.models.size(); ++i) {
        const BspModel& m = bsp.models[i];
        if (m.first_face < 0 || m.num_faces < 0 ||
            static_cast<uint64_t>(m.first_face) + static_cast<uint64_t>(m.num_faces) > bsp.faces.size()) {
            return make_error(ErrorCode::OutOfBounds, "BSP model {} face range [{}, +{}) exceeds face count {}", i,
                              m.first_face, m.num_faces, bsp.faces.size());
        }
    }

    for (size_t i = 0; i < bsp.disp_infos.size(); ++i) {
        const BspDispInfo& d = bsp.disp_infos[i];
        if (d.power < 2 || d.power > 4) {
            return make_error(ErrorCode::InvalidFormat, "BSP dispInfo {} has invalid power {}", i, d.power);
        }
        const uint32_t v_count = d.vertex_count();
        if (d.disp_vert_start < 0 || static_cast<uint64_t>(d.disp_vert_start) + v_count > bsp.disp_verts.size()) {
            return make_error(ErrorCode::OutOfBounds, "BSP dispInfo {} vert range [{}, +{}) exceeds dispVerts count {}",
                              i, d.disp_vert_start, v_count, bsp.disp_verts.size());
        }
    }

    if (hdr.lumps[static_cast<size_t>(BspLump::PhysCollide)].file_length > 0) {
        if (auto lump = extract_lump_data(bsp_bytes, hdr, BspLump::PhysCollide, options.max_lump_bytes))
            bsp.phys_collide.assign(lump->bytes.begin(), lump->bytes.end());
    }
    return bsp;
}

} // namespace slw::formats
