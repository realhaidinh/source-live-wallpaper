#include "slw/scene/scene_cache.hpp"
#include "slw/core/log.hpp"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstring>
#include <fstream>
#include <limits>
#include <span>
#include <type_traits>
#include <vector>

namespace slw::scene {

namespace {

constexpr uint64_t kMaxCacheFileBytes = 512ull * 1024ull * 1024ull; // 512 MiB sanity cap
constexpr uint32_t kMaxVectorElements = 32u * 1024u * 1024u;
constexpr uint32_t kMaxStringBytes    = 1u * 1024u * 1024u;

struct CacheFileHeader {
    uint32_t magic = kSceneCacheMagic;
    uint32_t version = kSceneCacheVersion;
    uint64_t sourceFingerprint = 0;
    uint32_t optionsHash = 0;
    uint32_t reserved = 0;
    uint64_t payloadSize = 0;
    uint64_t payloadChecksum = 0;
};
static_assert(sizeof(CacheFileHeader) == 40);

uint64_t Fnv1a64(std::span<const std::byte> bytes) noexcept {
    uint64_t h = 14695981039346656037ull;
    for (std::byte b : bytes) {
        h ^= static_cast<uint64_t>(b);
        h *= 1099511628211ull;
    }
    return h;
}

std::string NormalizeMapVirtualPath(std::string_view mapNameOrPath) {
    std::string lower(mapNameOrPath);
    std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    std::replace(lower.begin(), lower.end(), '\\', '/');
    if (!lower.ends_with(".bsp")) {
        lower += ".bsp";
    }
    if (!lower.starts_with("maps/")) {
        lower = "maps/" + lower;
    }
    return lower;
}

std::string SanitizeMapCacheKey(std::string_view mapName) {
    std::string s(mapName);
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    std::replace(s.begin(), s.end(), '\\', '/');
    if (s.starts_with("maps/")) s.erase(0, 5);
    if (s.ends_with(".bsp")) s.erase(s.size() - 4);
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' || c == '-') {
            out.push_back(c);
        } else {
            out.push_back('_');
        }
    }
    if (out.empty()) out = "unnamed";
    return out;
}

class BinaryWriter {
public:
    explicit BinaryWriter(size_t reserveBytes = 1024 * 1024) {
        m_buf.reserve(reserveBytes);
    }

    template <typename T>
    void WritePod(const T& v) {
        static_assert(std::is_trivially_copyable_v<T>);
        const auto* p = reinterpret_cast<const std::byte*>(&v);
        m_buf.insert(m_buf.end(), p, p + sizeof(T));
    }

    void WriteBool(bool b) {
        const uint8_t v = b ? 1u : 0u;
        WritePod(v);
    }

    void WriteString(std::string_view s) {
        const uint32_t len = static_cast<uint32_t>(s.size());
        WritePod(len);
        if (len > 0) {
            const auto* p = reinterpret_cast<const std::byte*>(s.data());
            m_buf.insert(m_buf.end(), p, p + len);
        }
    }

    template <typename T>
    void WritePodVector(const std::vector<T>& vec) {
        static_assert(std::is_trivially_copyable_v<T>);
        const uint32_t count = static_cast<uint32_t>(vec.size());
        WritePod(count);
        if (count > 0) {
            const auto* p = reinterpret_cast<const std::byte*>(vec.data());
            m_buf.insert(m_buf.end(), p, p + static_cast<size_t>(count) * sizeof(T));
        }
    }

    template <typename T>
    void WriteOptionalPod(const std::optional<T>& opt) {
        static_assert(std::is_trivially_copyable_v<T>);
        WriteBool(opt.has_value());
        if (opt.has_value()) {
            WritePod(*opt);
        }
    }

    [[nodiscard]] std::span<const std::byte> Bytes() const noexcept {
        return m_buf;
    }

private:
    std::vector<std::byte> m_buf;
};

class BinaryReader {
public:
    explicit BinaryReader(std::span<const std::byte> data) noexcept : m_data(data) {}

    [[nodiscard]] size_t Remaining() const noexcept { return m_data.size() - m_pos; }
    [[nodiscard]] bool AtEnd() const noexcept { return m_pos == m_data.size(); }

    template <typename T>
    [[nodiscard]] bool ReadPod(T& out) noexcept {
        static_assert(std::is_trivially_copyable_v<T>);
        if (Remaining() < sizeof(T)) return false;
        std::memcpy(&out, m_data.data() + m_pos, sizeof(T));
        m_pos += sizeof(T);
        return true;
    }

    [[nodiscard]] bool ReadBool(bool& out) noexcept {
        uint8_t v = 0;
        if (!ReadPod(v)) return false;
        out = (v != 0u);
        return true;
    }

    [[nodiscard]] bool ReadString(std::string& out) {
        uint32_t len = 0;
        if (!ReadPod(len) || len > kMaxStringBytes || Remaining() < len) return false;
        out.resize(len);
        if (len > 0) {
            std::memcpy(out.data(), m_data.data() + m_pos, len);
            m_pos += len;
        }
        return true;
    }

    template <typename T>
    [[nodiscard]] bool ReadPodVector(std::vector<T>& out, uint32_t maxCount = kMaxVectorElements) {
        static_assert(std::is_trivially_copyable_v<T>);
        uint32_t count = 0;
        if (!ReadPod(count) || count > maxCount) return false;
        const uint64_t byteCount = static_cast<uint64_t>(count) * sizeof(T);
        if (byteCount > Remaining()) return false;
        out.resize(count);
        if (byteCount > 0) {
            std::memcpy(out.data(), m_data.data() + m_pos, static_cast<size_t>(byteCount));
            m_pos += static_cast<size_t>(byteCount);
        }
        return true;
    }

    template <typename T>
    [[nodiscard]] bool ReadOptionalPod(std::optional<T>& out) noexcept {
        static_assert(std::is_trivially_copyable_v<T>);
        bool present = false;
        if (!ReadBool(present)) return false;
        if (!present) {
            out.reset();
            return true;
        }
        T val{};
        if (!ReadPod(val)) return false;
        out = val;
        return true;
    }

private:
    std::span<const std::byte> m_data;
    size_t m_pos = 0;
};

void WriteMaterial(BinaryWriter& w, const SceneMaterial& m) {
    w.WriteString(m.vmtPath);
    w.WritePod(m.shader);
    w.WritePod(m.passKind);
    w.WriteBool(m.usedFallback);
    w.WritePod(m.baseTextureIdx);
    w.WritePod(m.baseTexture2Idx);
    w.WritePod(m.bumpTextureIdx);
    w.WritePod(m.normalTextureIdx);
    w.WritePod(m.envMapCubemapIdx);
    w.WritePod(m.envMapMaskIdx);
    w.WriteBool(m.alphaTest);
    w.WritePod(m.alphaTestReference);
    w.WriteBool(m.translucent);
    w.WriteBool(m.additive);
    w.WriteBool(m.noCull);
    w.WriteBool(m.selfIllum);
    w.WriteBool(m.mod2x);
    w.WriteBool(m.noSrgb);
    w.WriteBool(m.noFog);
    w.WriteBool(m.baseAlphaEnvMapMask);
    w.WriteBool(m.normalMapAlphaEnvMapMask);
    w.WriteBool(m.wantsNearestCubemap);
    w.WritePod(m.alpha);
    w.WritePod(m.color);
    w.WritePod(m.envMapTint);
    w.WriteBool(m.isWaterAbove);
    w.WriteBool(m.waterFogEnable);
    w.WritePod(m.waterRefractAmount);
    w.WritePod(m.waterReflectAmount);
    w.WritePod(m.waterFogStart);
    w.WritePod(m.waterFogEnd);
    w.WritePod(m.waterFogColor);
    w.WritePod(m.waterRefractTint);
    w.WritePod(m.waterReflectTint);
    w.WritePod(m.waterScroll1);
    w.WritePod(m.waterScroll2);
    w.WritePod(m.baseTexScroll);
    w.WritePod(m.tex2Scroll);
    w.WritePod(m.bumpTexScroll);
    w.WritePodVector(m.sourceIds);
}

bool ReadMaterial(BinaryReader& r, SceneMaterial& m) {
    return r.ReadString(m.vmtPath) &&
           r.ReadPod(m.shader) &&
           r.ReadPod(m.passKind) &&
           r.ReadBool(m.usedFallback) &&
           r.ReadPod(m.baseTextureIdx) &&
           r.ReadPod(m.baseTexture2Idx) &&
           r.ReadPod(m.bumpTextureIdx) &&
           r.ReadPod(m.normalTextureIdx) &&
           r.ReadPod(m.envMapCubemapIdx) &&
           r.ReadPod(m.envMapMaskIdx) &&
           r.ReadBool(m.alphaTest) &&
           r.ReadPod(m.alphaTestReference) &&
           r.ReadBool(m.translucent) &&
           r.ReadBool(m.additive) &&
           r.ReadBool(m.noCull) &&
           r.ReadBool(m.selfIllum) &&
           r.ReadBool(m.mod2x) &&
           r.ReadBool(m.noSrgb) &&
           r.ReadBool(m.noFog) &&
           r.ReadBool(m.baseAlphaEnvMapMask) &&
           r.ReadBool(m.normalMapAlphaEnvMapMask) &&
           r.ReadBool(m.wantsNearestCubemap) &&
           r.ReadPod(m.alpha) &&
           r.ReadPod(m.color) &&
           r.ReadPod(m.envMapTint) &&
           r.ReadBool(m.isWaterAbove) &&
           r.ReadBool(m.waterFogEnable) &&
           r.ReadPod(m.waterRefractAmount) &&
           r.ReadPod(m.waterReflectAmount) &&
           r.ReadPod(m.waterFogStart) &&
           r.ReadPod(m.waterFogEnd) &&
           r.ReadPod(m.waterFogColor) &&
           r.ReadPod(m.waterRefractTint) &&
           r.ReadPod(m.waterReflectTint) &&
           r.ReadPod(m.waterScroll1) &&
           r.ReadPod(m.waterScroll2) &&
           r.ReadPod(m.baseTexScroll) &&
           r.ReadPod(m.tex2Scroll) &&
           r.ReadPod(m.bumpTexScroll) &&
           r.ReadPodVector(m.sourceIds);
}

void WriteTexture(BinaryWriter& w, const SceneTexture& t) {
    w.WriteString(t.vtfPath);
    w.WriteBool(t.isSrgb);
    w.WriteBool(t.isCubemap);
    w.WriteBool(t.decoded);
    w.WritePod(t.sourceId);
    w.WritePod(t.texture.header);
    w.WritePod(t.texture.gpuFormat);
    w.WriteBool(t.texture.isHdrLinear);
    w.WritePodVector(t.texture.slices);
    w.WritePodVector(t.texture.pixelData);
}

bool ReadTexture(BinaryReader& r, SceneTexture& t) {
    if (!r.ReadString(t.vtfPath) ||
        !r.ReadBool(t.isSrgb) ||
        !r.ReadBool(t.isCubemap) ||
        !r.ReadBool(t.decoded) ||
        !r.ReadPod(t.sourceId) ||
        !r.ReadPod(t.texture.header) ||
        !r.ReadPod(t.texture.gpuFormat) ||
        !r.ReadBool(t.texture.isHdrLinear) ||
        !r.ReadPodVector(t.texture.slices) ||
        !r.ReadPodVector(t.texture.pixelData, 128u * 1024u * 1024u)) {
        return false;
    }
    // Validate slice offsets against pixelData size to defend against malformed cache files.
    for (const auto& s : t.texture.slices) {
        if (s.dataOffset > t.texture.pixelData.size() ||
            s.dataSize > t.texture.pixelData.size() - s.dataOffset) {
            return false;
        }
    }
    return true;
}

void WriteSceneLight(BinaryWriter& w, const SceneLight& l) {
    w.WritePod(l.entityId);
    w.WritePod(l.kind);
    w.WritePod(l.origin);
    w.WritePod(l.dir);
    w.WritePod(l.linearColor);
    w.WritePod(l.intensity);
    w.WritePod(l.radius);
    w.WritePod(l.constantAttn);
    w.WritePod(l.linearAttn);
    w.WritePod(l.quadraticAttn);
    w.WritePod(l.stopDot);
    w.WritePod(l.stopDot2);
    w.WritePod(l.spotExponent);
    w.WritePod(l.styleIndex);
    w.WriteString(l.customPattern);
    w.WritePod(l.flags);
    w.WriteBool(l.startsOn);
}

bool ReadSceneLight(BinaryReader& r, SceneLight& l) {
    return r.ReadPod(l.entityId) &&
           r.ReadPod(l.kind) &&
           r.ReadPod(l.origin) &&
           r.ReadPod(l.dir) &&
           r.ReadPod(l.linearColor) &&
           r.ReadPod(l.intensity) &&
           r.ReadPod(l.radius) &&
           r.ReadPod(l.constantAttn) &&
           r.ReadPod(l.linearAttn) &&
           r.ReadPod(l.quadraticAttn) &&
           r.ReadPod(l.stopDot) &&
           r.ReadPod(l.stopDot2) &&
           r.ReadPod(l.spotExponent) &&
           r.ReadPod(l.styleIndex) &&
           r.ReadString(l.customPattern) &&
           r.ReadPod(l.flags) &&
           r.ReadBool(l.startsOn);
}

void WriteEntityList(BinaryWriter& w, const formats::EntityList& list) {
    const uint32_t count = static_cast<uint32_t>(list.entities.size());
    w.WritePod(count);
    for (const auto& ent : list.entities) {
        const uint32_t propCount = static_cast<uint32_t>(ent.properties.size());
        w.WritePod(propCount);
        for (const auto& p : ent.properties) {
            w.WriteString(p.key);
            w.WriteString(p.value);
        }
        const uint32_t outCount = static_cast<uint32_t>(ent.outputs.size());
        w.WritePod(outCount);
        for (const auto& o : ent.outputs) {
            w.WriteString(o.outputName);
            w.WriteString(o.target);
            w.WriteString(o.input);
            w.WriteString(o.parameter);
            w.WritePod(o.delay);
            w.WritePod(o.timesToFire);
        }
    }
}

bool ReadEntityList(BinaryReader& r, formats::EntityList& list) {
    uint32_t count = 0;
    if (!r.ReadPod(count) || count > 262144u) return false;
    list.entities.resize(count);
    for (auto& ent : list.entities) {
        uint32_t propCount = 0;
        if (!r.ReadPod(propCount) || propCount > 4096u) return false;
        ent.properties.resize(propCount);
        for (auto& p : ent.properties) {
            if (!r.ReadString(p.key) || !r.ReadString(p.value)) return false;
        }
        uint32_t outCount = 0;
        if (!r.ReadPod(outCount) || outCount > 4096u) return false;
        ent.outputs.resize(outCount);
        for (auto& o : ent.outputs) {
            if (!r.ReadString(o.outputName) ||
                !r.ReadString(o.target) ||
                !r.ReadString(o.input) ||
                !r.ReadString(o.parameter) ||
                !r.ReadPod(o.delay) ||
                !r.ReadPod(o.timesToFire)) {
                return false;
            }
        }
    }
    return true;
}

void WriteSkeleton(BinaryWriter& w, const formats::ParsedSkeleton& s) {
    w.WriteString(s.modelPath);
    w.WritePod(s.version);
    w.WritePod(s.checksum);
    w.WriteString(s.animBlockFileName);

    const uint32_t boneCount = static_cast<uint32_t>(s.bones.size());
    w.WritePod(boneCount);
    for (const auto& b : s.bones) {
        w.WriteString(b.name);
        w.WritePod(b.parent);
        w.WritePod(b.pos);
        w.WritePod(b.quat);
        w.WritePod(b.rot);
        w.WritePod(b.posScale);
        w.WritePod(b.rotScale);
        w.WritePod(b.poseToBone);
        w.WritePod(b.flags);
    }

    const uint32_t ppCount = static_cast<uint32_t>(s.poseParams.size());
    w.WritePod(ppCount);
    for (const auto& p : s.poseParams) {
        w.WriteString(p.name);
        w.WritePod(p.flags);
        w.WritePod(p.start);
        w.WritePod(p.end);
        w.WritePod(p.loop);
    }

    const uint32_t animCount = static_cast<uint32_t>(s.anims.size());
    w.WritePod(animCount);
    for (const auto& a : s.anims) {
        w.WriteString(a.name);
        w.WritePod(a.fps);
        w.WritePod(a.flags);
        w.WritePod(a.numFrames);
        const uint32_t trackCount = static_cast<uint32_t>(a.tracks.size());
        w.WritePod(trackCount);
        for (const auto& t : a.tracks) {
            w.WritePod(t.boneIndex);
            w.WriteBool(t.isDelta);
            w.WritePodVector(t.positions);
            w.WritePodVector(t.rotations);
        }
    }

    const uint32_t seqCount = static_cast<uint32_t>(s.sequences.size());
    w.WritePod(seqCount);
    for (const auto& seq : s.sequences) {
        w.WriteString(seq.name);
        w.WriteString(seq.activityName);
        w.WritePod(seq.flags);
        w.WritePod(seq.activity);
        w.WritePod(seq.actWeight);
        w.WritePod(seq.bbMin);
        w.WritePod(seq.bbMax);
        w.WritePod(seq.groupSize);
        w.WritePod(seq.paramIndex);
        w.WritePod(seq.paramStart);
        w.WritePod(seq.paramEnd);
        w.WritePod(seq.fadeInTime);
        w.WritePod(seq.fadeOutTime);
        w.WritePod(seq.cyclePoseIndex);
        w.WritePodVector(seq.animIndices);
        w.WritePodVector(seq.boneWeights);
        w.WritePodVector(seq.poseKeys);
        w.WritePodVector(seq.autoLayers);
        w.WriteString(seq.sourceModel);
    }

    w.WritePod(s.localAnimCount);
    w.WritePod(s.localSeqCount);
    w.WritePod(s.includedModelCount);
    w.WritePod(s.animBlockCount);
    w.WritePod(s.sectionAnimCount);
    w.WritePod(s.frameAnimCount);
}

bool ReadSkeleton(BinaryReader& r, formats::ParsedSkeleton& s) {
    if (!r.ReadString(s.modelPath) ||
        !r.ReadPod(s.version) ||
        !r.ReadPod(s.checksum) ||
        !r.ReadString(s.animBlockFileName)) {
        return false;
    }

    uint32_t boneCount = 0;
    if (!r.ReadPod(boneCount) || boneCount > 1024u) return false;
    s.bones.resize(boneCount);
    for (auto& b : s.bones) {
        if (!r.ReadString(b.name) ||
            !r.ReadPod(b.parent) ||
            !r.ReadPod(b.pos) ||
            !r.ReadPod(b.quat) ||
            !r.ReadPod(b.rot) ||
            !r.ReadPod(b.posScale) ||
            !r.ReadPod(b.rotScale) ||
            !r.ReadPod(b.poseToBone) ||
            !r.ReadPod(b.flags)) {
            return false;
        }
    }

    uint32_t ppCount = 0;
    if (!r.ReadPod(ppCount) || ppCount > 256u) return false;
    s.poseParams.resize(ppCount);
    for (auto& p : s.poseParams) {
        if (!r.ReadString(p.name) ||
            !r.ReadPod(p.flags) ||
            !r.ReadPod(p.start) ||
            !r.ReadPod(p.end) ||
            !r.ReadPod(p.loop)) {
            return false;
        }
    }

    uint32_t animCount = 0;
    if (!r.ReadPod(animCount) || animCount > 16384u) return false;
    s.anims.resize(animCount);
    for (auto& a : s.anims) {
        if (!r.ReadString(a.name) ||
            !r.ReadPod(a.fps) ||
            !r.ReadPod(a.flags) ||
            !r.ReadPod(a.numFrames)) {
            return false;
        }
        uint32_t trackCount = 0;
        if (!r.ReadPod(trackCount) || trackCount > 1024u) return false;
        a.tracks.resize(trackCount);
        for (auto& t : a.tracks) {
            if (!r.ReadPod(t.boneIndex) ||
                !r.ReadBool(t.isDelta) ||
                !r.ReadPodVector(t.positions, 65536u) ||
                !r.ReadPodVector(t.rotations, 65536u)) {
                return false;
            }
        }
    }

    uint32_t seqCount = 0;
    if (!r.ReadPod(seqCount) || seqCount > 16384u) return false;
    s.sequences.resize(seqCount);
    for (auto& seq : s.sequences) {
        if (!r.ReadString(seq.name) ||
            !r.ReadString(seq.activityName) ||
            !r.ReadPod(seq.flags) ||
            !r.ReadPod(seq.activity) ||
            !r.ReadPod(seq.actWeight) ||
            !r.ReadPod(seq.bbMin) ||
            !r.ReadPod(seq.bbMax) ||
            !r.ReadPod(seq.groupSize) ||
            !r.ReadPod(seq.paramIndex) ||
            !r.ReadPod(seq.paramStart) ||
            !r.ReadPod(seq.paramEnd) ||
            !r.ReadPod(seq.fadeInTime) ||
            !r.ReadPod(seq.fadeOutTime) ||
            !r.ReadPod(seq.cyclePoseIndex) ||
            !r.ReadPodVector(seq.animIndices, 4096u) ||
            !r.ReadPodVector(seq.boneWeights, 1024u) ||
            !r.ReadPodVector(seq.poseKeys, 512u) ||
            !r.ReadPodVector(seq.autoLayers, 256u) ||
            !r.ReadString(seq.sourceModel)) {
            return false;
        }
    }

    return r.ReadPod(s.localAnimCount) &&
           r.ReadPod(s.localSeqCount) &&
           r.ReadPod(s.includedModelCount) &&
           r.ReadPod(s.animBlockCount) &&
           r.ReadPod(s.sectionAnimCount) &&
           r.ReadPod(s.frameAnimCount);
}

} // namespace

uint32_t HashBuildOptions(const SceneBuildOptions& options) noexcept {
    uint32_t h = 2166136261u;
    auto mix = [&](uint32_t v) {
        h ^= v;
        h *= 16777619u;
    };
    mix(options.decodeTextures ? 1u : 0u);
    mix(options.initialLightmapAtlasSize);
    mix(options.maxLightmapAtlasSize);
    mix(options.hideWindowImposter ? 1u : 0u);
    return h;
}

std::filesystem::path SceneCachePathForMap(
    const std::filesystem::path& cacheDir,
    std::string_view mapName) {
    return cacheDir / (SanitizeMapCacheKey(mapName) + ".slwcache");
}

VoidResult SaveSceneCache(
    const std::filesystem::path& cachePath,
    const WorldScene& scene,
    uint64_t sourceFingerprint,
    const SceneBuildOptions& options) {
    BinaryWriter w(4 * 1024 * 1024);

    w.WriteString(scene.mapName);
    w.WriteBool(scene.usingHdr);

    w.WritePodVector(scene.vertices);
    w.WritePodVector(scene.indices);
    w.WritePodVector(scene.batches);
    w.WritePodVector(scene.propVertices);
    w.WritePodVector(scene.propIndices);
    w.WritePodVector(scene.skinnedVertices);
    w.WritePodVector(scene.skinnedIndices);
    w.WritePodVector(scene.propBatches);

    const uint32_t skelCount = static_cast<uint32_t>(scene.skeletons.size());
    w.WritePod(skelCount);
    for (const auto& sk : scene.skeletons) {
        WriteSkeleton(w, sk);
    }

    const uint32_t matCount = static_cast<uint32_t>(scene.materials.size());
    w.WritePod(matCount);
    for (const auto& m : scene.materials) {
        WriteMaterial(w, m);
    }

    const uint32_t texCount = static_cast<uint32_t>(scene.textures.size());
    w.WritePod(texCount);
    for (const auto& t : scene.textures) {
        WriteTexture(w, t);
    }

    w.WritePod(scene.lightmapAtlas.width);
    w.WritePod(scene.lightmapAtlas.height);
    w.WritePod(scene.lightmapAtlas.defaultU);
    w.WritePod(scene.lightmapAtlas.defaultV);
    w.WritePod(scene.lightmapAtlas.packedFaceCount);
    w.WritePodVector(scene.lightmapAtlas.rgba16fData);

    w.WriteString(scene.skybox2D.skyName);
    w.WritePod(scene.skybox2D.faceTextureIndices);
    w.WriteBool(scene.skybox2D.isHdr);

    w.WriteOptionalPod(scene.skybox3D);
    w.WriteOptionalPod(scene.fogController);
    w.WriteOptionalPod(scene.initialCamera);
    w.WritePodVector(scene.cubemapOrigins);
    w.WritePodVector(scene.sprites);
    w.WriteOptionalPod(scene.sunLight);

    const uint32_t staticLightCount = static_cast<uint32_t>(scene.staticLights.size());
    w.WritePod(staticLightCount);
    for (const auto& l : scene.staticLights) WriteSceneLight(w, l);

    const uint32_t dynLightCount = static_cast<uint32_t>(scene.dynamicLights.size());
    w.WritePod(dynLightCount);
    for (const auto& l : scene.dynamicLights) WriteSceneLight(w, l);

    w.WriteBool(scene.hasWater);

    WriteEntityList(w, scene.entities);
    w.WritePodVector(scene.dynamicEntities);

    w.WritePod(scene.navGraph.version);
    w.WritePod(scene.navGraph.mapVersion);
    w.WritePodVector(scene.navGraph.nodes);
    w.WritePodVector(scene.navGraph.links);

    w.WritePodVector(scene.bspPlanes);
    w.WritePodVector(scene.bspNodes);
    w.WritePodVector(scene.leafClusters);
    w.WritePod(scene.worldHeadNode);
    w.WritePod(scene.visibility.numClusters);
    w.WritePod(scene.visibility.rowBytes);
    w.WritePodVector(scene.visibility.pvsBits);

    w.WritePod(scene.worldFaceCount);
    w.WritePod(scene.displacementCount);
    w.WritePod(scene.staticBrushEntityCount);
    w.WritePod(scene.dynamicBrushEntityCount);
    w.WritePod(scene.skippedDisabledBrushCount);
    w.WritePod(scene.skippedToolFaceCount);
    w.WritePod(scene.staticPropCount);
    w.WritePod(scene.staticPropVhvCount);
    w.WritePod(scene.dynamicPropCount);
    w.WritePod(scene.skinnedPropCount);
    w.WritePod(scene.npcCount);
    w.WritePod(scene.bumpedLightmapFaceCount);
    w.WritePod(scene.cubemapCount);
    w.WritePod(scene.waterBatchCount);
    w.WritePod(scene.spriteCount);

    const auto payload = w.Bytes();
    CacheFileHeader hdr{};
    hdr.magic = kSceneCacheMagic;
    hdr.version = kSceneCacheVersion;
    hdr.sourceFingerprint = sourceFingerprint;
    hdr.optionsHash = HashBuildOptions(options);
    hdr.reserved = 0;
    hdr.payloadSize = payload.size();
    hdr.payloadChecksum = Fnv1a64(payload);

    std::error_code ec;
    if (cachePath.has_parent_path()) {
        std::filesystem::create_directories(cachePath.parent_path(), ec);
        if (ec) {
            return MakeError(ErrorCode::IoError, "Unable to create cache dir '{}': {}",
                             cachePath.parent_path().string(), ec.message());
        }
    }

    const std::filesystem::path tmpPath = cachePath.string() + ".tmp";
    {
        std::ofstream ofs(tmpPath, std::ios::out | std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            return MakeError(ErrorCode::IoError, "Unable to open temp cache file: {}", tmpPath.string());
        }
        ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        if (!payload.empty()) {
            ofs.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
        }
        ofs.flush();
        if (!ofs.good()) {
            return MakeError(ErrorCode::IoError, "Failed while writing cache file: {}", tmpPath.string());
        }
    }

    std::filesystem::rename(tmpPath, cachePath, ec);
    if (ec) {
        std::error_code ec2;
        std::filesystem::copy_file(tmpPath, cachePath, std::filesystem::copy_options::overwrite_existing, ec2);
        std::filesystem::remove(tmpPath, ec);
        if (ec2) {
            return MakeError(ErrorCode::IoError, "Failed to commit cache file '{}': {}", cachePath.string(), ec2.message());
        }
    }
    return {};
}

Result<WorldScene> LoadSceneCache(
    const std::filesystem::path& cachePath,
    uint64_t expectedFingerprint,
    const SceneBuildOptions& expectedOptions) {
    std::ifstream ifs(cachePath, std::ios::in | std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        return MakeError(ErrorCode::IoError, "Cache file not found: {}", cachePath.string());
    }
    const std::streamoff totalSize = ifs.tellg();
    if (totalSize < static_cast<std::streamoff>(sizeof(CacheFileHeader)) ||
        static_cast<uint64_t>(totalSize) > kMaxCacheFileBytes) {
        return MakeError(ErrorCode::OutOfBounds, "Invalid cache file size ({})", totalSize);
    }

    ifs.seekg(0, std::ios::beg);
    CacheFileHeader hdr{};
    ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (!ifs) {
        return MakeError(ErrorCode::IoError, "Failed reading cache header");
    }

    if (hdr.magic != kSceneCacheMagic) {
        return MakeError(ErrorCode::InvalidFormat, "Invalid cache magic");
    }
    if (hdr.version != kSceneCacheVersion) {
        return MakeError(ErrorCode::InvalidFormat, "Cache version mismatch (got {}, expected {})",
                         hdr.version, kSceneCacheVersion);
    }
    if (hdr.sourceFingerprint != expectedFingerprint) {
        return MakeError(ErrorCode::InvalidFormat, "Cache source fingerprint mismatch");
    }
    if (hdr.optionsHash != HashBuildOptions(expectedOptions)) {
        return MakeError(ErrorCode::InvalidFormat, "Cache build options mismatch");
    }
    if (hdr.payloadSize != static_cast<uint64_t>(totalSize) - sizeof(CacheFileHeader)) {
        return MakeError(ErrorCode::OutOfBounds, "Cache payload size mismatch");
    }

    std::vector<std::byte> payload(static_cast<size_t>(hdr.payloadSize));
    if (!payload.empty()) {
        ifs.read(reinterpret_cast<char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
        if (!ifs) {
            return MakeError(ErrorCode::IoError, "Failed reading cache payload");
        }
    }

    if (Fnv1a64(payload) != hdr.payloadChecksum) {
        return MakeError(ErrorCode::InvalidFormat, "Cache checksum mismatch (corrupted file)");
    }

    BinaryReader r(payload);
    WorldScene scene{};

    if (!r.ReadString(scene.mapName) ||
        !r.ReadBool(scene.usingHdr) ||
        !r.ReadPodVector(scene.vertices) ||
        !r.ReadPodVector(scene.indices) ||
        !r.ReadPodVector(scene.batches) ||
        !r.ReadPodVector(scene.propVertices) ||
        !r.ReadPodVector(scene.propIndices) ||
        !r.ReadPodVector(scene.skinnedVertices) ||
        !r.ReadPodVector(scene.skinnedIndices) ||
        !r.ReadPodVector(scene.propBatches)) {
        return MakeError(ErrorCode::InvalidFormat, "Corrupt geometry section in cache");
    }

    uint32_t skelCount = 0;
    if (!r.ReadPod(skelCount) || skelCount > 4096u) {
        return MakeError(ErrorCode::InvalidFormat, "Invalid skeleton count in cache");
    }
    scene.skeletons.resize(skelCount);
    for (auto& sk : scene.skeletons) {
        if (!ReadSkeleton(r, sk)) {
            return MakeError(ErrorCode::InvalidFormat, "Corrupt skeleton entry in cache");
        }
    }

    uint32_t matCount = 0;
    if (!r.ReadPod(matCount) || matCount > 65536u) {
        return MakeError(ErrorCode::InvalidFormat, "Invalid material count in cache");
    }
    scene.materials.resize(matCount);
    for (auto& m : scene.materials) {
        if (!ReadMaterial(r, m)) {
            return MakeError(ErrorCode::InvalidFormat, "Corrupt material entry in cache");
        }
    }

    uint32_t texCount = 0;
    if (!r.ReadPod(texCount) || texCount > 65536u) {
        return MakeError(ErrorCode::InvalidFormat, "Invalid texture count in cache");
    }
    scene.textures.resize(texCount);
    for (auto& t : scene.textures) {
        if (!ReadTexture(r, t)) {
            return MakeError(ErrorCode::InvalidFormat, "Corrupt texture entry in cache");
        }
    }

    if (!r.ReadPod(scene.lightmapAtlas.width) ||
        !r.ReadPod(scene.lightmapAtlas.height) ||
        !r.ReadPod(scene.lightmapAtlas.defaultU) ||
        !r.ReadPod(scene.lightmapAtlas.defaultV) ||
        !r.ReadPod(scene.lightmapAtlas.packedFaceCount) ||
        !r.ReadPodVector(scene.lightmapAtlas.rgba16fData, 64u * 1024u * 1024u)) {
        return MakeError(ErrorCode::InvalidFormat, "Corrupt lightmap atlas in cache");
    }

    if (!r.ReadString(scene.skybox2D.skyName) ||
        !r.ReadPod(scene.skybox2D.faceTextureIndices) ||
        !r.ReadBool(scene.skybox2D.isHdr) ||
        !r.ReadOptionalPod(scene.skybox3D) ||
        !r.ReadOptionalPod(scene.fogController) ||
        !r.ReadOptionalPod(scene.initialCamera) ||
        !r.ReadPodVector(scene.cubemapOrigins) ||
        !r.ReadPodVector(scene.sprites) ||
        !r.ReadOptionalPod(scene.sunLight)) {
        return MakeError(ErrorCode::InvalidFormat, "Corrupt atmosphere/skybox section in cache");
    }

    uint32_t staticLightCount = 0;
    if (!r.ReadPod(staticLightCount) || staticLightCount > 65536u) {
        return MakeError(ErrorCode::InvalidFormat, "Invalid static light count in cache");
    }
    scene.staticLights.resize(staticLightCount);
    for (auto& l : scene.staticLights) {
        if (!ReadSceneLight(r, l)) {
            return MakeError(ErrorCode::InvalidFormat, "Corrupt static light in cache");
        }
    }

    uint32_t dynLightCount = 0;
    if (!r.ReadPod(dynLightCount) || dynLightCount > 65536u) {
        return MakeError(ErrorCode::InvalidFormat, "Invalid dynamic light count in cache");
    }
    scene.dynamicLights.resize(dynLightCount);
    for (auto& l : scene.dynamicLights) {
        if (!ReadSceneLight(r, l)) {
            return MakeError(ErrorCode::InvalidFormat, "Corrupt dynamic light in cache");
        }
    }

    if (!r.ReadBool(scene.hasWater) ||
        !ReadEntityList(r, scene.entities) ||
        !r.ReadPodVector(scene.dynamicEntities) ||
        !r.ReadPod(scene.navGraph.version) ||
        !r.ReadPod(scene.navGraph.mapVersion) ||
        !r.ReadPodVector(scene.navGraph.nodes, formats::kMaxAinNodes) ||
        !r.ReadPodVector(scene.navGraph.links, formats::kMaxAinLinks) ||
        !r.ReadPodVector(scene.bspPlanes) ||
        !r.ReadPodVector(scene.bspNodes) ||
        !r.ReadPodVector(scene.leafClusters) ||
        !r.ReadPod(scene.worldHeadNode) ||
        !r.ReadPod(scene.visibility.numClusters) ||
        !r.ReadPod(scene.visibility.rowBytes) ||
        !r.ReadPodVector(scene.visibility.pvsBits, 64u * 1024u * 1024u)) {
        return MakeError(ErrorCode::InvalidFormat, "Corrupt entity/visibility section in cache");
    }

    if (!r.ReadPod(scene.worldFaceCount) ||
        !r.ReadPod(scene.displacementCount) ||
        !r.ReadPod(scene.staticBrushEntityCount) ||
        !r.ReadPod(scene.dynamicBrushEntityCount) ||
        !r.ReadPod(scene.skippedDisabledBrushCount) ||
        !r.ReadPod(scene.skippedToolFaceCount) ||
        !r.ReadPod(scene.staticPropCount) ||
        !r.ReadPod(scene.staticPropVhvCount) ||
        !r.ReadPod(scene.dynamicPropCount) ||
        !r.ReadPod(scene.skinnedPropCount) ||
        !r.ReadPod(scene.npcCount) ||
        !r.ReadPod(scene.bumpedLightmapFaceCount) ||
        !r.ReadPod(scene.cubemapCount) ||
        !r.ReadPod(scene.waterBatchCount) ||
        !r.ReadPod(scene.spriteCount)) {
        return MakeError(ErrorCode::InvalidFormat, "Corrupt stats section in cache");
    }

    if (!r.AtEnd()) {
        return MakeError(ErrorCode::InvalidFormat, "Unexpected trailing bytes in cache");
    }

    return scene;
}

Result<WorldScene> LoadWorldSceneCached(
    vfs::FileSystem& vfs,
    std::string_view mapNameOrPath,
    const std::filesystem::path& cacheDir,
    const SceneBuildOptions& options,
    SceneCacheStats* outStats) {
    if (outStats) *outStats = SceneCacheStats{};

    const std::string virtualPath = NormalizeMapVirtualPath(mapNameOrPath);
    const uint64_t fingerprint = vfs.ComputeMountFingerprint(virtualPath);
    if (outStats) outStats->sourceFingerprint = fingerprint;

    const std::filesystem::path cachePath = SceneCachePathForMap(cacheDir, mapNameOrPath);

    if (!cacheDir.empty()) {
        auto cached = LoadSceneCache(cachePath, fingerprint, options);
        if (cached) {
            std::error_code ec;
            const auto sz = std::filesystem::file_size(cachePath, ec);
            if (outStats) {
                outStats->cacheHit = true;
                outStats->cacheBytes = ec ? 0u : static_cast<uint64_t>(sz);
            }
            log::Info("Scene cache HIT for '{}' ({:.1f} MB)",
                      cached->mapName, static_cast<double>(ec ? 0u : sz) / (1024.0 * 1024.0));
            return cached;
        }
        log::Info("Scene cache MISS for '{}' ({}); building from BSP", mapNameOrPath, cached.error().message);
    }

    auto built = LoadWorldSceneFromVfs(vfs, mapNameOrPath, options);
    if (!built) {
        return built;
    }

    if (!cacheDir.empty()) {
        if (auto saveRes = SaveSceneCache(cachePath, *built, fingerprint, options); !saveRes) {
            log::Warn("Failed to save scene cache '{}': {}", cachePath.string(), saveRes.error().message);
        } else {
            std::error_code ec;
            const auto sz = std::filesystem::file_size(cachePath, ec);
            if (outStats) outStats->cacheBytes = ec ? 0u : static_cast<uint64_t>(sz);
            log::Info("Saved scene cache '{}' ({:.1f} MB)",
                      cachePath.string(), static_cast<double>(ec ? 0u : sz) / (1024.0 * 1024.0));
        }
    }

    return built;
}

Result<uint32_t> ClearDiskCache(const std::filesystem::path& cacheDir) {
    if (cacheDir.empty()) return 0u;
    std::error_code ec;
    if (!std::filesystem::is_directory(cacheDir, ec)) {
        return 0u;
    }
    uint32_t removed = 0;
    for (std::filesystem::directory_iterator it(cacheDir, ec), end; it != end && !ec; it.increment(ec)) {
        if (!it->is_regular_file(ec)) continue;
        const std::string ext = it->path().extension().string();
        const std::string name = it->path().filename().string();
        if (ext == ".slwcache" || ext == ".tmp" || name == "vk_pipeline_cache.bin") {
            std::error_code rmEc;
            if (std::filesystem::remove(it->path(), rmEc) && !rmEc) {
                ++removed;
            }
        }
    }
    return removed;
}

} // namespace slw::scene
