#include "slw/formats/vmt.hpp"
#include "slw/core/log.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <unordered_set>

namespace slw::formats {

namespace {

std::string ToLowerAscii(std::string_view s) {
    std::string out(s);
    std::transform(out.begin(), out.end(), out.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return out;
}

std::string_view TrimAscii(std::string_view s) noexcept {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r' || s.front() == '\n')) {
        s.remove_prefix(1);
    }
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n')) {
        s.remove_suffix(1);
    }
    return s;
}

bool EqualsIgnoreCase(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(a[i])) !=
            std::tolower(static_cast<unsigned char>(b[i]))) {
            return false;
        }
    }
    return true;
}

bool IsSpecialEngineTexture(std::string_view lowerVal) noexcept {
    return lowerVal.empty() ||
           lowerVal == "env_cubemap" ||
           lowerVal.starts_with("_rt_");
}

// Applies DX9/HDR shader override subblocks if present (e.g. "LightmappedGeneric_HDR_dx9", ">=dx90").
void ApplyDx9HdrSubblocks(KvNode& root) {
    const std::string shaderLower = ToLowerAscii(root.key);
    const std::string dx9Key = shaderLower + "_dx9";
    const std::string hdrDx9Key = shaderLower + "_hdr_dx9";

    const std::string_view overrideNames[] = {
        ">=dx90",
        ">=dx90_20b",
        dx9Key,
        hdrDx9Key,
        "hdr",
    };

    // Snapshot copies first so merging doesn't invalidate child iteration.
    std::vector<KvNode> blocksToMerge;
    for (std::string_view name : overrideNames) {
        if (const KvNode* sub = root.FindChild(name); sub && sub->isSection) {
            blocksToMerge.push_back(*sub);
        }
    }
    for (const auto& blk : blocksToMerge) {
        root.MergeInsert(blk);
    }
}

VmtMaterial BuildMaterialFromKv(
    KvNode root,
    std::string materialPath,
    bool wasPatched,
    uint32_t patchDepth,
    std::vector<vfs::MountSourceId> sourceIds) {

    ApplyDx9HdrSubblocks(root);

    VmtMaterial mat{};
    mat.materialPath = std::move(materialPath);
    mat.rawShaderName = ToLowerAscii(TrimAscii(root.key));
    mat.wasPatched = wasPatched;
    mat.patchDepth = patchDepth;
    mat.sourceIds = std::move(sourceIds);

    const ShaderKind classified = ClassifyShaderName(mat.rawShaderName);
    if (classified == ShaderKind::Unknown) {
        mat.shader = ShaderKind::LightmappedGeneric;
        mat.usedFallback = true;
    } else {
        mat.shader = classified;
        mat.usedFallback = false;
    }

    if (auto s = root.FindString("$basetexture")) {
        mat.baseTexture = NormalizeTextureVtfPath(*s);
    }
    if (auto s = root.FindString("$texture2")) {
        mat.baseTexture2 = NormalizeTextureVtfPath(*s);
    } else if (auto s2 = root.FindString("$basetexture2")) {
        mat.baseTexture2 = NormalizeTextureVtfPath(*s2);
    }
    if (auto s = root.FindString("$hdrcompressedtexture")) {
        mat.hdrCompressedTexture = NormalizeTextureVtfPath(*s);
    } else if (auto s2 = root.FindString("$hdrbasetexture")) {
        mat.hdrCompressedTexture = NormalizeTextureVtfPath(*s2);
    }

    if (auto s = root.FindString("$normalmap")) {
        mat.normalMap = NormalizeTextureVtfPath(*s);
    }
    if (auto s = root.FindString("$bumpmap")) {
        mat.bumpMap = NormalizeTextureVtfPath(*s);
    } else if (!mat.normalMap.empty()) {
        mat.bumpMap = mat.normalMap;
    }
    if (auto s = root.FindString("$bumpmap2")) {
        mat.bumpMap2 = NormalizeTextureVtfPath(*s);
    }
    if (auto s = root.FindString("$envmap")) {
        mat.envMap = std::string(TrimAscii(*s));
    }
    if (auto s = root.FindString("$envmapmask")) {
        mat.envMapMask = NormalizeTextureVtfPath(*s);
    }
    if (auto s = root.FindString("$detail")) {
        mat.detailTexture = NormalizeTextureVtfPath(*s);
    }
    if (auto s = root.FindString("$refracttexture")) {
        mat.refractTexture = NormalizeTextureVtfPath(*s);
    }

    mat.alphaTest = root.FindBool("$alphatest").value_or(false);
    mat.alphaTestReference = std::clamp(root.FindFloat("$alphatestreference").value_or(0.5f), 0.0f, 1.0f);
    mat.translucent = root.FindBool("$translucent").value_or(false);
    mat.additive = root.FindBool("$additive").value_or(false);
    mat.noCull = root.FindBool("$nocull").value_or(false);
    mat.selfIllum = root.FindBool("$selfillum").value_or(false);
    mat.noDraw = root.FindBool("%compilenodraw").value_or(false) ||
                 root.FindBool("%compiletrigger").value_or(false) ||
                 root.FindBool("%compileskip").value_or(false);
    mat.mod2x = root.FindBool("$mod2x").value_or(false);
    mat.noSrgb = root.FindBool("$nosrgb").value_or(false);
    mat.noFog = root.FindBool("$nofog").value_or(false);
    mat.baseAlphaEnvMapMask = root.FindBool("$basealphaenvmapmask").value_or(false);
    mat.normalMapAlphaEnvMapMask = root.FindBool("$normalmapalphaenvmapmask").value_or(false);
    mat.alpha = std::clamp(root.FindFloat("$alpha").value_or(1.0f), 0.0f, 1.0f);

    if (auto c = root.FindColorOrVec3("$color")) {
        mat.color = *c;
    } else if (auto c2 = root.FindColorOrVec3("$color2")) {
        mat.color = *c2;
    }
    if (auto et = root.FindColorOrVec3("$envmaptint")) {
        mat.envMapTint = *et;
    }

    // Water parameters (M7)
    mat.isWaterAbove = root.FindInt("$abovewater").value_or(1) != 0;
    mat.waterFogEnable = root.FindBool("$fogenable").value_or(true);
    mat.waterRefractAmount = std::clamp(root.FindFloat("$refractamount").value_or(0.5f), 0.0f, 4.0f);
    mat.waterReflectAmount = std::clamp(root.FindFloat("$reflectamount").value_or(0.5f), 0.0f, 4.0f);
    mat.waterFogStart = root.FindFloat("$fogstart").value_or(0.0f);
    mat.waterFogEnd = std::max(mat.waterFogStart + 1.0f, root.FindFloat("$fogend").value_or(256.0f));
    if (auto sfc = root.FindColorOrVec3("srgb?$fogcolor")) {
        mat.waterFogColor = *sfc;
    } else if (auto fc = root.FindColorOrVec3("$fogcolor")) {
        mat.waterFogColor = *fc;
    }
    if (auto rt = root.FindColorOrVec3("$refracttint")) {
        mat.waterRefractTint = *rt;
    }
    if (auto rft = root.FindColorOrVec3("$reflecttint")) {
        mat.waterReflectTint = *rft;
    }
    if (auto s1 = root.FindColorOrVec3("$scroll1")) {
        mat.waterScroll1 = glm::vec2(s1->x, s1->y);
        mat.hasWaterScroll = true;
    }
    if (auto s2 = root.FindColorOrVec3("$scroll2")) {
        mat.waterScroll2 = glm::vec2(s2->x, s2->y);
        mat.hasWaterScroll = true;
    }

    // Parse TextureScroll proxies for animated UV scrolling (UnlitTwoTexture, Water)
    if (const KvNode* proxies = root.FindChild("Proxies"); proxies && proxies->isSection) {
        for (const auto& p : proxies->children) {
            if (!p.isSection || !EqualsIgnoreCase(p.key, "TextureScroll")) continue;
            const auto varOpt = p.FindString("texturescrollvar");
            if (!varOpt) continue;
            const float rate = p.FindFloat("texturescrollrate").value_or(0.0f);
            const float angleDeg = p.FindFloat("texturescrollangle").value_or(0.0f);
            const float rad = angleDeg * (3.14159265358979323846f / 180.0f);
            const glm::vec2 vel(std::cos(rad) * rate, std::sin(rad) * rate);
            const std::string varLower = ToLowerAscii(TrimAscii(*varOpt));
            if (varLower == "$basetexturetransform") {
                mat.baseTexScroll = vel;
            } else if (varLower == "$texture2transform") {
                mat.tex2Scroll = vel;
            } else if (varLower == "$bumptransform") {
                mat.bumpTexScroll = vel;
                if (!mat.hasWaterScroll) {
                    mat.waterScroll1 = vel;
                    mat.waterScroll2 = glm::vec2(-vel.y * 0.7f, vel.x * 0.55f);
                    mat.hasWaterScroll = true;
                }
            }
        }
    }

    mat.resolvedKv = std::move(root);
    return mat;
}

Result<KvNode> ResolveKvRecursive(
    const vfs::FileSystem& vfs,
    const std::string& vmtPath,
    uint32_t depth,
    uint32_t maxPatchDepth,
    std::unordered_set<std::string>& visited,
    std::vector<vfs::MountSourceId>& sourceIds,
    bool& outWasPatched,
    uint32_t& outMaxDepthReached) {

    if (depth > maxPatchDepth) {
        return MakeError(ErrorCode::InvalidFormat, "VMT Patch include depth exceeded {} at '{}'", maxPatchDepth, vmtPath);
    }
    if (!visited.insert(vmtPath).second) {
        return MakeError(ErrorCode::InvalidFormat, "Circular VMT Patch include detected at '{}'", vmtPath);
    }
    outMaxDepthReached = std::max(outMaxDepthReached, depth);

    auto readRes = vfs.ReadFile(vmtPath);
    if (!readRes) {
        return MakeError(ErrorCode::IoError, "VMT '{}' not found in VFS: {}", vmtPath, readRes.error().message);
    }
    if (std::find(sourceIds.begin(), sourceIds.end(), readRes->sourceId) == sourceIds.end()) {
        sourceIds.push_back(readRes->sourceId);
    }

    std::string_view text(reinterpret_cast<const char*>(readRes->data.data()), readRes->data.size());
    auto kvRes = ParseKeyValues(text);
    if (!kvRes) {
        return MakeError(ErrorCode::InvalidFormat, "Failed to parse VMT '{}': {}", vmtPath, kvRes.error().message);
    }

    KvNode root = std::move(*kvRes);
    if (!EqualsIgnoreCase(TrimAscii(root.key), "patch")) {
        visited.erase(vmtPath);
        return root;
    }

    outWasPatched = true;
    auto includeOpt = root.FindString("include");
    if (!includeOpt || TrimAscii(*includeOpt).empty()) {
        return MakeError(ErrorCode::InvalidFormat, "VMT Patch '{}' missing 'include' key", vmtPath);
    }

    auto incPathRes = NormalizeMaterialVmtPath(*includeOpt);
    if (!incPathRes) {
        return MakeError(
            ErrorCode::InvalidFormat,
            "Invalid 'include' path '{}' in VMT Patch '{}'",
            *includeOpt,
            vmtPath);
    }

    auto baseRes = ResolveKvRecursive(
        vfs, *incPathRes, depth + 1, maxPatchDepth, visited, sourceIds, outWasPatched, outMaxDepthReached);
    visited.erase(vmtPath);
    if (!baseRes) {
        return std::unexpected(baseRes.error());
    }

    KvNode merged = std::move(*baseRes);

    // Apply "replace" then "insert" in declaration order (Source VMTs may contain multiple blocks).
    for (const auto& child : root.children) {
        if (!child.isSection) continue;
        if (EqualsIgnoreCase(child.key, "replace")) {
            merged.MergeReplace(child);
        } else if (EqualsIgnoreCase(child.key, "insert")) {
            merged.MergeInsert(child);
        }
    }

    return merged;
}

} // namespace

std::string_view ShaderKindName(ShaderKind kind) noexcept {
    switch (kind) {
    case ShaderKind::LightmappedGeneric:    return "LightmappedGeneric";
    case ShaderKind::WorldVertexTransition: return "WorldVertexTransition";
    case ShaderKind::UnlitGeneric:          return "UnlitGeneric";
    case ShaderKind::UnlitTwoTexture:       return "UnlitTwoTexture";
    case ShaderKind::VertexLitGeneric:      return "VertexLitGeneric";
    case ShaderKind::Water:                 return "Water";
    case ShaderKind::Sky:                   return "Sky";
    case ShaderKind::Sprite:                return "Sprite";
    case ShaderKind::Patch:                 return "Patch";
    case ShaderKind::Unknown:               return "Unknown";
    }
    return "Unknown";
}

ShaderKind ClassifyShaderName(std::string_view shaderName) noexcept {
    const std::string lower = ToLowerAscii(TrimAscii(shaderName));
    if (lower == "lightmappedgeneric" || lower == "lightmappedgeneric_dx9" || lower == "lightmappedgeneric_hdr_dx9") {
        return ShaderKind::LightmappedGeneric;
    }
    if (lower == "worldvertextransition") return ShaderKind::WorldVertexTransition;
    if (lower == "unlitgeneric")          return ShaderKind::UnlitGeneric;
    if (lower == "unlittwotexture")       return ShaderKind::UnlitTwoTexture;
    if (lower == "vertexlitgeneric")      return ShaderKind::VertexLitGeneric;
    if (lower == "water")                 return ShaderKind::Water;
    if (lower == "sky")                   return ShaderKind::Sky;
    if (lower == "sprite")                return ShaderKind::Sprite;
    if (lower == "patch")                 return ShaderKind::Patch;
    return ShaderKind::Unknown;
}

Result<std::string> NormalizeMaterialVmtPath(std::string_view materialOrPath) {
    std::string_view trimmed = TrimAscii(materialOrPath);
    while (!trimmed.empty() && (trimmed.front() == '/' || trimmed.front() == '\\')) {
        trimmed.remove_prefix(1);
    }
    auto normRes = vfs::NormalizeVirtualPath(trimmed);
    if (!normRes) return std::unexpected(normRes.error());

    std::string path = std::move(*normRes);
    if (!path.starts_with("materials/")) {
        path.insert(0, "materials/");
    }
    if (!path.ends_with(".vmt")) {
        path.append(".vmt");
    }
    return path;
}

std::string NormalizeTextureVtfPath(std::string_view texParam) {
    std::string_view trimmed = TrimAscii(texParam);
    while (!trimmed.empty() && (trimmed.front() == '/' || trimmed.front() == '\\')) {
        trimmed.remove_prefix(1);
    }
    if (trimmed.empty()) return {};

    auto normRes = vfs::NormalizeVirtualPath(trimmed);
    if (!normRes) return {};

    std::string path = std::move(*normRes);
    if (IsSpecialEngineTexture(path)) {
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

Result<VmtMaterial> ParseVmtRaw(std::string_view vmtText, std::string_view materialPath) {
    auto kvRes = ParseKeyValues(vmtText);
    if (!kvRes) return std::unexpected(kvRes.error());

    return BuildMaterialFromKv(std::move(*kvRes), std::string(materialPath), false, 0, {});
}

Result<VmtMaterial> LoadAndResolveVmt(
    const vfs::FileSystem& vfs,
    std::string_view materialNameOrPath,
    uint32_t maxPatchDepth) {

    auto pathRes = NormalizeMaterialVmtPath(materialNameOrPath);
    if (!pathRes) return std::unexpected(pathRes.error());

    std::unordered_set<std::string> visited;
    std::vector<vfs::MountSourceId> sourceIds;
    bool wasPatched = false;
    uint32_t maxDepthReached = 0;

    auto kvRes = ResolveKvRecursive(
        vfs, *pathRes, 0, maxPatchDepth, visited, sourceIds, wasPatched, maxDepthReached);
    if (!kvRes) return std::unexpected(kvRes.error());

    VmtMaterial mat = BuildMaterialFromKv(
        std::move(*kvRes), *pathRes, wasPatched, maxDepthReached, std::move(sourceIds));

    if (mat.usedFallback) {
        log::Warn("VMT '{}' uses unsupported shader '{}'; falling back to LightmappedGeneric",
                  mat.materialPath, mat.rawShaderName);
    }

    return mat;
}

} // namespace slw::formats
