#include "slw/formats/vmt.hpp"

#include "slw/core/log.hpp"
#include "slw/core/string_util.hpp"

#include <glm/trigonometric.hpp>

#include <algorithm>
#include <cmath>
#include <unordered_set>

namespace slw::formats {

namespace {

bool is_special_engine_texture(std::string_view lower_val) noexcept {
    return lower_val.empty() || lower_val == "env_cubemap" || lower_val.starts_with("_rt_");
}

glm::vec2 parse_uv_scale(const KvNode& root, std::string_view key) noexcept {
    auto s_opt = root.find_string(key);
    if (!s_opt) return glm::vec2(1.0f);

    std::string_view s = util::trim_ascii(*s_opt);
    if (s.empty()) return glm::vec2(1.0f);

    if (s.size() >= 2 && s.front() == '[' && s.back() == ']') {
        s = util::trim_ascii(s.substr(1, s.size() - 2));
    }

    float vals[2] = { 1.0f, 1.0f };
    int count = 0;
    size_t pos = 0;
    while (count < 2 && pos < s.size()) {
        while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == ','))
            ++pos;
        if (pos >= s.size()) break;
        const size_t start = pos;
        while (pos < s.size() && s[pos] != ' ' && s[pos] != '\t' && s[pos] != ',')
            ++pos;
        auto f = util::parse_float(s.substr(start, pos - start));
        if (!f || !std::isfinite(*f)) return glm::vec2(1.0f);
        vals[count++] = *f;
    }
    if (count == 1) return glm::vec2(vals[0], vals[0]);
    if (count == 2) return glm::vec2(vals[0], vals[1]);
    return glm::vec2(1.0f);
}

// Applies DX9/HDR shader override subblocks if present (e.g. "LightmappedGeneric_HDR_dx9", ">=dx90").
void apply_dx9_hdr_subblocks(KvNode& root) {
    const std::string shader_lower = util::to_lower_ascii(root.key);
    const std::string dx9_key = shader_lower + "_dx9";
    const std::string hdr_dx9_key = shader_lower + "_hdr_dx9";

    const std::string_view override_names[] = {
        ">=dx90", ">=dx90_20b", dx9_key, hdr_dx9_key, "hdr",
    };

    // Snapshot copies first so merging doesn't invalidate child iteration.
    std::vector<KvNode> blocks_to_merge;
    for (std::string_view name : override_names) {
        if (const KvNode* sub = root.find_child(name); sub && sub->is_section) {
            blocks_to_merge.push_back(*sub);
        }
    }
    for (const auto& blk : blocks_to_merge) {
        root.merge_insert(blk);
    }
}

VmtMaterial build_material_from_kv(KvNode root, std::string material_path, bool was_patched, uint32_t patch_depth,
                                   std::vector<vfs::MountSourceId> source_ids) {

    apply_dx9_hdr_subblocks(root);

    VmtMaterial mat{};
    mat.material_path = std::move(material_path);
    mat.raw_shader_name = util::to_lower_ascii(util::trim_ascii(root.key));
    mat.was_patched = was_patched;
    mat.patch_depth = patch_depth;
    mat.source_ids = std::move(source_ids);

    const ShaderKind classified = classify_shader_name(mat.raw_shader_name);
    if (classified == ShaderKind::Unknown) {
        mat.shader = ShaderKind::LightmappedGeneric;
        mat.used_fallback = true;
    } else {
        mat.shader = classified;
        mat.used_fallback = false;
    }

    if (auto s = root.find_string("$basetexture")) {
        mat.base_texture = normalize_texture_vtf_path(*s);
    }
    if (auto s = root.find_string("$texture2")) {
        mat.base_texture2 = normalize_texture_vtf_path(*s);
    } else if (auto s2 = root.find_string("$basetexture2")) {
        mat.base_texture2 = normalize_texture_vtf_path(*s2);
    }
    if (auto s = root.find_string("$basetexture3")) {
        mat.base_texture3 = normalize_texture_vtf_path(*s);
    }
    if (auto s = root.find_string("$basetexture4")) {
        mat.base_texture4 = normalize_texture_vtf_path(*s);
    }
    if (auto s = root.find_string("$hdrcompressedtexture")) {
        mat.hdr_compressed_texture = normalize_texture_vtf_path(*s);
    } else if (auto s2 = root.find_string("$hdrbasetexture")) {
        mat.hdr_compressed_texture = normalize_texture_vtf_path(*s2);
    }

    if (auto s = root.find_string("$normalmap")) {
        mat.normal_map = normalize_texture_vtf_path(*s);
    }
    if (auto s = root.find_string("$bumpmap")) {
        mat.bump_map = normalize_texture_vtf_path(*s);
    } else if (auto s2 = root.find_string("$basenormalmap")) {
        mat.bump_map = normalize_texture_vtf_path(*s2);
    } else if (!mat.normal_map.empty()) {
        mat.bump_map = mat.normal_map;
    }
    if (auto s = root.find_string("$bumpmap2")) {
        mat.bump_map2 = normalize_texture_vtf_path(*s);
    } else if (auto s2 = root.find_string("$basenormalmap2")) {
        mat.bump_map2 = normalize_texture_vtf_path(*s2);
    }
    if (auto s = root.find_string("$bumpmap3")) {
        mat.bump_map3 = normalize_texture_vtf_path(*s);
    } else if (auto s2 = root.find_string("$basenormalmap3")) {
        mat.bump_map3 = normalize_texture_vtf_path(*s2);
    }
    if (auto s = root.find_string("$bumpmap4")) {
        mat.bump_map4 = normalize_texture_vtf_path(*s);
    } else if (auto s2 = root.find_string("$basenormalmap4")) {
        mat.bump_map4 = normalize_texture_vtf_path(*s2);
    }
    if (auto s = root.find_string("$envmap")) {
        mat.env_map = std::string(util::trim_ascii(*s));
    }
    if (auto s = root.find_string("$envmapmask")) {
        mat.env_map_mask = normalize_texture_vtf_path(*s);
    }
    if (auto s = root.find_string("$detail")) {
        mat.detail_texture = normalize_texture_vtf_path(*s);
    }
    if (auto s = root.find_string("$refracttexture")) {
        mat.refract_texture = normalize_texture_vtf_path(*s);
    }
    if (auto s = root.find_string("$blendmodulatetexture")) {
        mat.blend_modulate_texture = normalize_texture_vtf_path(*s);
    }
    if (auto s = root.find_string("$phongexponenttexture")) {
        mat.phong_exponent_texture = normalize_texture_vtf_path(*s);
    }
    if (auto s = root.find_string("$iris")) {
        mat.iris_texture = normalize_texture_vtf_path(*s);
    }
    if (auto s = root.find_string("$corneatexture")) {
        mat.cornea_texture = normalize_texture_vtf_path(*s);
    }
    if (auto s = root.find_string("$ambientoccltexture")) {
        mat.ambient_occl_texture = normalize_texture_vtf_path(*s);
    }
    if (auto s = root.find_string("$flowmap")) {
        mat.flow_map = normalize_texture_vtf_path(*s);
    }
    if (auto s = root.find_string("$surfaceprop")) {
        mat.surface_prop = util::to_lower_ascii(util::trim_ascii(*s));
    }
    if (auto s = root.find_string("$surfaceprop2")) {
        mat.surface_prop2 = util::to_lower_ascii(util::trim_ascii(*s));
    }

    mat.alpha_test = root.find_bool("$alphatest").value_or(false);
    mat.alpha_test_reference = std::clamp(root.find_float("$alphatestreference").value_or(0.5f), 0.0f, 1.0f);
    mat.translucent = root.find_bool("$translucent").value_or(false);
    mat.additive = root.find_bool("$additive").value_or(false);
    mat.no_cull = root.find_bool("$nocull").value_or(false);
    mat.self_illum = root.find_bool("$selfillum").value_or(false);
    mat.self_illum_fresnel = root.find_bool("$selfillumfresnel").value_or(false);
    mat.no_draw =
        root.find_bool("%compilenodraw").value_or(false) || root.find_bool("%compiletrigger").value_or(false) ||
        root.find_bool("%compileskip").value_or(false) || root.find_bool("%compilefog").value_or(false) ||
        root.find_bool("%compileclip").value_or(false) || root.find_bool("%compilenpcclip").value_or(false) ||
        root.find_bool("%compileplayerclip").value_or(false) || root.find_bool("%compilehint").value_or(false) ||
        root.find_bool("%compileorigin").value_or(false) || root.find_bool("%compileinvisible").value_or(false);
    mat.mod2x = root.find_bool("$mod2x").value_or(mat.shader == ShaderKind::DecalModulate);
    mat.no_srgb = root.find_bool("$nosrgb").value_or(false);
    mat.no_fog = root.find_bool("$nofog").value_or(false);
    mat.base_alpha_env_map_mask = root.find_bool("$basealphaenvmapmask").value_or(false);
    mat.normal_map_alpha_env_map_mask = root.find_bool("$normalmapalphaenvmapmask").value_or(false);
    mat.ss_bump = root.find_bool("$ssbump").value_or(false);
    mat.phong = root.find_bool("$phong").value_or(false);
    mat.phong_albedo_tint = root.find_bool("$phongalbedotint").value_or(false);
    mat.rim_light = root.find_bool("$rimlight").value_or(false);
    mat.half_lambert = root.find_bool("$halflambert").value_or(false);
    mat.env_map_fresnel = root.find_bool("$envmapfresnel").value_or(false);
    mat.alpha = std::clamp(root.find_float("$alpha").value_or(1.0f), 0.0f, 1.0f);
    mat.seamless_scale = std::max(0.0f, root.find_float("$seamless_scale").value_or(0.0f));
    mat.env_map_contrast = std::clamp(root.find_float("$envmapcontrast").value_or(0.0f), 0.0f, 1.0f);
    mat.env_map_saturation = std::clamp(root.find_float("$envmapsaturation").value_or(1.0f), 0.0f, 2.0f);
    mat.detail_scale = std::max(0.01f, root.find_float("$detailscale").value_or(4.0f));
    mat.detail_blend_factor = std::clamp(root.find_float("$detailblendfactor").value_or(1.0f), 0.0f, 4.0f);
    mat.detail_blend_mode = root.find_int("$detailblendmode").value_or(0);
    mat.phong_exponent = std::clamp(root.find_float("$phongexponent").value_or(5.0f), 0.1f, 256.0f);
    mat.phong_boost = std::max(0.0f, root.find_float("$phongboost").value_or(1.0f));
    mat.rim_light_exponent = std::clamp(root.find_float("$rimlightexponent").value_or(4.0f), 0.1f, 64.0f);
    mat.rim_light_boost = std::max(0.0f, root.find_float("$rimlightboost").value_or(1.0f));

    if (auto c = root.find_color_or_vec3("$color")) {
        mat.color = *c;
    } else if (auto c2 = root.find_color_or_vec3("$color2")) {
        mat.color = *c2;
    }
    if (auto et = root.find_color_or_vec3("$envmaptint")) {
        mat.env_map_tint = *et;
    }
    if (auto ef = root.find_color_or_vec3("$envmapfresnelminmaxexp")) {
        mat.env_map_fresnel_minmax_exp = *ef;
    }
    if (auto st = root.find_color_or_vec3("$selfillumtint")) {
        mat.self_illum_tint = *st;
    }
    if (auto sf = root.find_color_or_vec3("$selfillumfresnelminmaxexp")) {
        mat.self_illum_fresnel_minmax_exp = *sf;
    }
    if (auto pf = root.find_color_or_vec3("$phongfresnelranges")) {
        mat.phong_fresnel_ranges = *pf;
    }
    if (auto pt = root.find_color_or_vec3("$phongtint")) {
        mat.phong_tint = *pt;
    }

    // Eyes / EyeRefract parameters
    auto finite_or = [](float v, float fallback) noexcept {
        return std::isfinite(v) ? v : fallback;
    };
    if (auto aoc = root.find_color_or_vec3("$ambientocclcolor")) {
        mat.ambient_occl_color = glm::vec3(std::clamp(finite_or(aoc->r, 0.33f), 0.0f, 1.0f),
                                           std::clamp(finite_or(aoc->g, 0.33f), 0.0f, 1.0f),
                                           std::clamp(finite_or(aoc->b, 0.33f), 0.0f, 1.0f));
    }
    mat.eyeball_radius = std::max(0.05f, finite_or(root.find_float("$eyeballradius").value_or(0.5f), 0.5f));
    mat.dilation = std::clamp(finite_or(root.find_float("$dilation").value_or(0.5f), 0.5f), 0.0f, 1.0f);
    mat.parallax_strength =
        std::clamp(finite_or(root.find_float("$parallaxstrength").value_or(0.25f), 0.25f), 0.0f, 2.0f);
    mat.cornea_bump_strength =
        std::clamp(finite_or(root.find_float("$corneabumpstrength").value_or(1.0f), 1.0f), 0.0f, 4.0f);
    mat.raytrace_sphere = root.find_bool("$raytracesphere").value_or(true);
    mat.sphere_texkill = root.find_bool("$spheretexkillcombo").value_or(true);

    // Water parameters (M7)
    mat.is_water_above = root.find_int("$abovewater").value_or(1) != 0;
    mat.water_fog_enable = root.find_bool("$fogenable").value_or(true);
    mat.water_refract_amount = std::clamp(root.find_float("$refractamount").value_or(0.5f), 0.0f, 4.0f);
    mat.water_reflect_amount = std::clamp(root.find_float("$reflectamount").value_or(0.5f), 0.0f, 4.0f);
    mat.water_fog_start = root.find_float("$fogstart").value_or(0.0f);
    mat.water_fog_end = std::max(mat.water_fog_start + 1.0f, root.find_float("$fogend").value_or(256.0f));
    if (auto sfc = root.find_color_or_vec3("srgb?$fogcolor")) {
        mat.water_fog_color = *sfc;
    } else if (auto fc = root.find_color_or_vec3("$fogcolor")) {
        mat.water_fog_color = *fc;
    }
    if (auto rt = root.find_color_or_vec3("$refracttint")) {
        mat.water_refract_tint = *rt;
    }
    if (auto rft = root.find_color_or_vec3("$reflecttint")) {
        mat.water_reflect_tint = *rft;
    }
    if (auto s1 = root.find_color_or_vec3("$scroll1")) {
        mat.water_scroll1 = glm::vec2(s1->x, s1->y);
        mat.has_water_scroll = true;
    }
    if (auto s2 = root.find_color_or_vec3("$scroll2")) {
        mat.water_scroll2 = glm::vec2(s2->x, s2->y);
        mat.has_water_scroll = true;
    }

    // Black Mesa shader parameters (Lightmapped_4WayBlend / LightmappedReflective / SolidEnergy)
    mat.layer_uv_scale[0] = parse_uv_scale(root, "$texture1_uvscale");
    mat.layer_uv_scale[1] = parse_uv_scale(root, "$texture2_uvscale");
    mat.layer_uv_scale[2] = parse_uv_scale(root, "$texture3_uvscale");
    mat.layer_uv_scale[3] = parse_uv_scale(root, "$texture4_uvscale");
    mat.fresnel_power = std::clamp(finite_or(root.find_float("$fresnelpower").value_or(2.0f), 2.0f), 0.01f, 64.0f);
    mat.min_reflectivity =
        std::clamp(finite_or(root.find_float("$minreflectivity").value_or(0.01f), 0.01f), 0.0f, 1.0f);
    mat.max_reflectivity = std::clamp(finite_or(root.find_float("$maxreflectivity").value_or(0.1f), 0.1f), 0.0f, 1.0f);
    if (auto fc = root.find_color_or_vec3("$flow_color")) {
        mat.flow_color = glm::vec3(std::max(0.0f, finite_or(fc->r, 1.0f)), std::max(0.0f, finite_or(fc->g, 1.0f)),
                                   std::max(0.0f, finite_or(fc->b, 1.0f)));
    }

    // SpriteCard parameters
    mat.overbright_factor =
        std::clamp(finite_or(root.find_float("$overbrightfactor").value_or(1.0f), 1.0f), 0.0f, 16.0f);
    mat.add_self = std::clamp(finite_or(root.find_float("$addself").value_or(0.0f), 0.0f), 0.0f, 1.0f);

    // Parse TextureScroll, AnimatedTexture, and LinearRamp+TextureTransform proxies
    if (const KvNode* proxies = root.find_child("Proxies"); proxies && proxies->is_section) {
        bool has_base_scroll = false;
        bool has_tex2_scroll = false;
        std::unordered_map<std::string, glm::vec2> ramp_vel;

        for (const auto& p : proxies->children) {
            if (!p.is_section) continue;
            if (util::equals_ignore_case(p.key, "AnimatedTexture")) {
                const auto var_opt = p.find_string("animatedtexturevar");
                if (!var_opt) continue;
                const std::string var_lower = util::to_lower_ascii(util::trim_ascii(*var_opt));
                const float fps = p.find_float("animatedtextureframerate").value_or(0.0f);
                if (std::isfinite(fps) && fps > 0.0f) {
                    const float clamped_fps = std::clamp(fps, 0.5f, 120.0f);
                    if (var_lower == "$normalmap" || var_lower == "$bumpmap") {
                        mat.water_normal_fps = clamped_fps;
                    } else if (var_lower == "$basetexture") {
                        mat.base_tex_fps = clamped_fps;
                    }
                }
                continue;
            }
            if (util::equals_ignore_case(p.key, "LinearRamp")) {
                const auto var_opt = p.find_string("resultvar");
                const auto rate_opt = p.find_float("rate");
                if (!var_opt || !rate_opt || !std::isfinite(*rate_opt)) continue;
                const std::string var_lower = util::to_lower_ascii(util::trim_ascii(*var_opt));
                if (var_lower.size() > 3u && var_lower.ends_with("[0]")) {
                    ramp_vel[var_lower.substr(0u, var_lower.size() - 3u)].x = *rate_opt;
                } else if (var_lower.size() > 3u && var_lower.ends_with("[1]")) {
                    ramp_vel[var_lower.substr(0u, var_lower.size() - 3u)].y = *rate_opt;
                }
                continue;
            }
            if (!util::equals_ignore_case(p.key, "TextureScroll")) continue;
            const auto var_opt = p.find_string("texturescrollvar");
            if (!var_opt) continue;
            const float rate = p.find_float("texturescrollrate").value_or(0.0f);
            const float angle_deg = p.find_float("texturescrollangle").value_or(0.0f);
            if (!std::isfinite(rate) || !std::isfinite(angle_deg)) continue;
            const float rad = glm::radians(angle_deg);
            const glm::vec2 vel(std::cos(rad) * rate, std::sin(rad) * rate);
            const std::string var_lower = util::to_lower_ascii(util::trim_ascii(*var_opt));
            if (var_lower == "$basetexturetransform") {
                mat.base_tex_scroll = vel;
                has_base_scroll = true;
            } else if (var_lower == "$texture2transform") {
                mat.tex2_scroll = vel;
                has_tex2_scroll = true;
            } else if (var_lower == "$bumptransform") {
                mat.bump_tex_scroll = vel;
                if (!mat.has_water_scroll) {
                    mat.water_scroll1 = vel;
                    mat.water_scroll2 = glm::vec2(-vel.y * 0.7f, vel.x * 0.55f);
                    mat.has_water_scroll = true;
                }
            }
        }

        if (!ramp_vel.empty()) {
            for (const auto& p : proxies->children) {
                if (!p.is_section || !util::equals_ignore_case(p.key, "TextureTransform")) continue;
                const auto trans_opt = p.find_string("translatevar");
                const auto res_opt = p.find_string("resultvar");
                if (!trans_opt || !res_opt) continue;
                const std::string trans_lower = util::to_lower_ascii(util::trim_ascii(*trans_opt));
                const auto it = ramp_vel.find(trans_lower);
                if (it == ramp_vel.end()) continue;
                const std::string res_lower = util::to_lower_ascii(util::trim_ascii(*res_opt));
                if (res_lower == "$basetexturetransform" && !has_base_scroll) {
                    mat.base_tex_scroll = it->second;
                } else if (res_lower == "$texture2transform" && !has_tex2_scroll) {
                    mat.tex2_scroll = it->second;
                }
            }
        }
    }

    mat.resolved_kv = std::move(root);
    return mat;
}

Result<KvNode> resolve_kv_recursive(const vfs::FileSystem& vfs, const std::string& vmt_path, uint32_t depth,
                                    uint32_t max_patch_depth, std::unordered_set<std::string>& visited,
                                    std::vector<vfs::MountSourceId>& source_ids, bool& out_was_patched,
                                    uint32_t& out_max_depth_reached) {

    if (depth > max_patch_depth) {
        return make_error(ErrorCode::InvalidFormat, "VMT Patch include depth exceeded {} at '{}'", max_patch_depth,
                          vmt_path);
    }
    if (!visited.insert(vmt_path).second) {
        return make_error(ErrorCode::InvalidFormat, "Circular VMT Patch include detected at '{}'", vmt_path);
    }
    out_max_depth_reached = std::max(out_max_depth_reached, depth);

    auto read_res = vfs.read_file(vmt_path);
    if (!read_res) {
        return make_error(ErrorCode::IoError, "VMT '{}' not found in VFS: {}", vmt_path, read_res.error().message);
    }
    if (std::find(source_ids.begin(), source_ids.end(), read_res->source_id) == source_ids.end()) {
        source_ids.push_back(read_res->source_id);
    }

    std::string_view text(reinterpret_cast<const char*>(read_res->data.data()), read_res->data.size());
    auto kv_res = parse_key_values(text);
    if (!kv_res) {
        return make_error(ErrorCode::InvalidFormat, "Failed to parse VMT '{}': {}", vmt_path, kv_res.error().message);
    }

    KvNode root = std::move(*kv_res);
    if (!util::equals_ignore_case(util::trim_ascii(root.key), "patch")) {
        visited.erase(vmt_path);
        return root;
    }

    out_was_patched = true;
    auto include_opt = root.find_string("include");
    if (!include_opt || util::trim_ascii(*include_opt).empty()) {
        return make_error(ErrorCode::InvalidFormat, "VMT Patch '{}' missing 'include' key", vmt_path);
    }

    auto inc_path_res = normalize_material_vmt_path(*include_opt);
    if (!inc_path_res) {
        return make_error(ErrorCode::InvalidFormat, "Invalid 'include' path '{}' in VMT Patch '{}'", *include_opt,
                          vmt_path);
    }

    auto base_res = resolve_kv_recursive(vfs, *inc_path_res, depth + 1, max_patch_depth, visited, source_ids,
                                         out_was_patched, out_max_depth_reached);
    visited.erase(vmt_path);
    if (!base_res) {
        return std::unexpected(base_res.error());
    }

    KvNode merged = std::move(*base_res);

    // Apply "replace" then "insert" in declaration order (Source VMTs may contain multiple blocks).
    for (const auto& child : root.children) {
        if (!child.is_section) continue;
        if (util::equals_ignore_case(child.key, "replace")) {
            merged.merge_replace(child);
        } else if (util::equals_ignore_case(child.key, "insert")) {
            merged.merge_insert(child);
        }
    }

    return merged;
}

} // namespace

std::string_view shader_kind_name(ShaderKind kind) noexcept {
    switch (kind) {
    case ShaderKind::LightmappedGeneric:
        return "LightmappedGeneric";
    case ShaderKind::WorldVertexTransition:
        return "WorldVertexTransition";
    case ShaderKind::UnlitGeneric:
        return "UnlitGeneric";
    case ShaderKind::UnlitTwoTexture:
        return "UnlitTwoTexture";
    case ShaderKind::VertexLitGeneric:
        return "VertexLitGeneric";
    case ShaderKind::Water:
        return "Water";
    case ShaderKind::Sky:
        return "Sky";
    case ShaderKind::Sprite:
        return "Sprite";
    case ShaderKind::Refract:
        return "Refract";
    case ShaderKind::Eyes:
        return "Eyes";
    case ShaderKind::EyeRefract:
        return "EyeRefract";
    case ShaderKind::Teeth:
        return "Teeth";
    case ShaderKind::Lightmapped4WayBlend:
        return "Lightmapped4WayBlend";
    case ShaderKind::DecalModulate:
        return "DecalModulate";
    case ShaderKind::LightmappedReflective:
        return "LightmappedReflective";
    case ShaderKind::SolidEnergy:
        return "SolidEnergy";
    case ShaderKind::SpriteCard:
        return "SpriteCard";
    case ShaderKind::Patch:
        return "Patch";
    case ShaderKind::Unknown:
        return "Unknown";
    }
    return "Unknown";
}

ShaderKind classify_shader_name(std::string_view shader_name) noexcept {
    const std::string lower = util::to_lower_ascii(util::trim_ascii(shader_name));
    if (lower == "lightmappedgeneric" || lower == "lightmappedgeneric_dx9" || lower == "lightmappedgeneric_hdr_dx9") {
        return ShaderKind::LightmappedGeneric;
    }
    if (lower == "worldvertextransition") return ShaderKind::WorldVertexTransition;
    if (lower == "unlitgeneric") return ShaderKind::UnlitGeneric;
    if (lower == "unlittwotexture") return ShaderKind::UnlitTwoTexture;
    if (lower == "vertexlitgeneric") return ShaderKind::VertexLitGeneric;
    if (lower == "water") return ShaderKind::Water;
    if (lower == "sky") return ShaderKind::Sky;
    if (lower == "cable") return ShaderKind::UnlitGeneric;
    if (lower == "sprite") return ShaderKind::Sprite;
    if (lower == "refract" || lower == "refract_dx90" || lower == "refract_dx80") return ShaderKind::Refract;
    if (lower == "eyes" || lower == "eyes_dx9" || lower == "eyes_hdr_dx9") return ShaderKind::Eyes;
    if (lower == "eyerefract" || lower == "eyerefract_dx9" || lower == "eyerefract_hdr_dx9") {
        return ShaderKind::EyeRefract;
    }
    if (lower == "teeth" || lower == "teeth_dx9" || lower == "teeth_hdr_dx9") return ShaderKind::Teeth;
    if (lower == "lightmapped_4wayblend") return ShaderKind::Lightmapped4WayBlend;
    if (lower == "decalmodulate" || lower == "modulate" || lower == "modulate_dx9" || lower == "modulate_dx8") {
        return ShaderKind::DecalModulate;
    }
    if (lower == "lightmappedreflective") return ShaderKind::LightmappedReflective;
    if (lower == "solidenergy") return ShaderKind::SolidEnergy;
    if (lower == "spritecard") return ShaderKind::SpriteCard;
    if (lower == "patch") return ShaderKind::Patch;
    return ShaderKind::Unknown;
}

Result<std::string> normalize_material_vmt_path(std::string_view material_or_path) {
    std::string_view trimmed = util::trim_ascii(material_or_path);
    while (!trimmed.empty() && (trimmed.front() == '/' || trimmed.front() == '\\')) {
        trimmed.remove_prefix(1);
    }
    auto norm_res = vfs::normalize_virtual_path(trimmed);
    if (!norm_res) return std::unexpected(norm_res.error());

    std::string path = std::move(*norm_res);
    if (!path.starts_with("materials/")) {
        path.insert(0, "materials/");
    }
    if (!path.ends_with(".vmt")) {
        path.append(".vmt");
    }
    return path;
}

std::string normalize_texture_vtf_path(std::string_view tex_param) {
    std::string_view trimmed = util::trim_ascii(tex_param);
    while (!trimmed.empty() && (trimmed.front() == '/' || trimmed.front() == '\\')) {
        trimmed.remove_prefix(1);
    }
    if (trimmed.empty()) return {};

    auto norm_res = vfs::normalize_virtual_path(trimmed);
    if (!norm_res) return {};

    std::string path = std::move(*norm_res);
    if (is_special_engine_texture(path)) {
        return {};
    }
    if (!path.starts_with("materials/")) {
        path.insert(0, "materials/");
    }
    if (!path.ends_with(".vtf")) {
        path.append(".vtf");
    }
    return path;
}

Result<VmtMaterial> parse_vmt_raw(std::string_view vmt_text, std::string_view material_path) {
    auto kv_res = parse_key_values(vmt_text);
    if (!kv_res) return std::unexpected(kv_res.error());

    return build_material_from_kv(std::move(*kv_res), std::string(material_path), false, 0, {});
}

Result<VmtMaterial> load_and_resolve_vmt(const vfs::FileSystem& vfs, std::string_view material_name_or_path,
                                         uint32_t max_patch_depth) {

    auto path_res = normalize_material_vmt_path(material_name_or_path);
    if (!path_res) return std::unexpected(path_res.error());

    std::unordered_set<std::string> visited;
    std::vector<vfs::MountSourceId> source_ids;
    bool was_patched = false;
    uint32_t max_depth_reached = 0;

    auto kv_res =
        resolve_kv_recursive(vfs, *path_res, 0, max_patch_depth, visited, source_ids, was_patched, max_depth_reached);
    if (!kv_res) return std::unexpected(kv_res.error());

    VmtMaterial mat =
        build_material_from_kv(std::move(*kv_res), *path_res, was_patched, max_depth_reached, std::move(source_ids));

    // Black Mesa's two powered socket skins omit the xen_ prefix on the exponent map.
    // Prefer the authored path so a mod or a corrected game install takes precedence.
    constexpr std::string_view k_socket_texture = "materials/models/props_xen/xen_power_socket_emissive.vtf";
    if (mat.phong_exponent_texture == "materials/models/props_xen/power_socket_emissive.vtf" &&
        (mat.material_path == "materials/models/props_xen/xen_power_socket_on.vmt" ||
         mat.material_path == "materials/models/props_xen/xen_power_socket_error.vmt") &&
        !vfs.exists(mat.phong_exponent_texture) && vfs.exists(k_socket_texture)) {
        mat.phong_exponent_texture = k_socket_texture;
    }

    if (mat.used_fallback) {
        log::warn("VMT '{}' uses unsupported shader '{}'; falling back to LightmappedGeneric", mat.material_path,
                  mat.raw_shader_name);
    }

    return mat;
}

} // namespace slw::formats
