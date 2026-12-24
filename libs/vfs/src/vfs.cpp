#include "slw/vfs/vfs.hpp"
#include "slw/core/log.hpp"
#include "slw/vfs/gameinfo.hpp"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <mutex>
#include <unordered_set>

namespace slw::vfs {

namespace {

constexpr size_t kMaxLooseFileBytes = 256ull * 1024ull * 1024ull;

std::string ToLowerAscii(std::string_view sv) {
    std::string out(sv);
    std::transform(out.begin(), out.end(), out.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return out;
}

bool IsVpkChunkFile(const std::filesystem::path& path) {
    const std::string stem = ToLowerAscii(path.stem().string());
    if (stem.size() < 5 || stem[stem.size() - 4] != '_') {
        return false;
    }
    for (size_t i = stem.size() - 3; i < stem.size(); ++i) {
        if (stem[i] < '0' || stem[i] > '9') {
            return false;
        }
    }
    return true;
}

bool LooseFileExists(const std::filesystem::path& root, std::string_view normalizedPath) {
    std::error_code ec;
    const auto full = root / std::filesystem::path(normalizedPath);
    return std::filesystem::is_regular_file(full, ec);
}

Result<std::vector<std::byte>> ReadLooseFile(const std::filesystem::path& root, std::string_view normalizedPath) {
    const auto full = root / std::filesystem::path(normalizedPath);
    std::ifstream ifs(full, std::ios::in | std::ios::binary);
    if (!ifs.is_open()) {
        return MakeError(ErrorCode::IoError, "Unable to open loose file: {}", full.string());
    }

    ifs.seekg(0, std::ios::end);
    const std::streamoff sizeOff = ifs.tellg();
    if (sizeOff < 0 || static_cast<uint64_t>(sizeOff) > kMaxLooseFileBytes) {
        return MakeError(ErrorCode::OutOfBounds, "Loose file size invalid or exceeds cap: {}", full.string());
    }

    std::vector<std::byte> out(static_cast<size_t>(sizeOff));
    if (!out.empty()) {
        ifs.seekg(0, std::ios::beg);
        ifs.read(reinterpret_cast<char*>(out.data()), sizeOff);
        if (!ifs) {
            return MakeError(ErrorCode::IoError, "Failed to read loose file: {}", full.string());
        }
    }
    return out;
}

// Resolves a gameinfo .vpk path like "hl2_textures.vpk" -> "hl2_textures_dir.vpk" if present.
std::filesystem::path ResolveVpkDiskPath(const std::filesystem::path& declaredPath) {
    std::error_code ec;
    const std::string extLower = ToLowerAscii(declaredPath.extension().string());
    if (extLower != ".vpk") {
        return {};
    }

    const std::string stemLower = ToLowerAscii(declaredPath.stem().string());
    if (!stemLower.ends_with("_dir")) {
        auto dirCandidate = declaredPath.parent_path() / (declaredPath.stem().string() + "_dir.vpk");
        if (std::filesystem::is_regular_file(dirCandidate, ec)) {
            return dirCandidate;
        }
    }

    if (std::filesystem::is_regular_file(declaredPath, ec)) {
        return declaredPath;
    }
    return {};
}

} // namespace

Result<std::string> NormalizeVirtualPath(std::string_view rawPath) {
    if (rawPath.empty()) {
        return MakeError(ErrorCode::InvalidFormat, "Empty virtual path");
    }
    if (rawPath.front() == '/' || rawPath.front() == '\\') {
        return MakeError(ErrorCode::InvalidFormat, "Absolute virtual path rejected: {}", rawPath);
    }
    if (rawPath.size() >= 2 && rawPath[1] == ':') {
        return MakeError(ErrorCode::InvalidFormat, "Drive-qualified path rejected: {}", rawPath);
    }

    std::string out;
    out.reserve(rawPath.size());

    size_t i = 0;
    while (i < rawPath.size()) {
        while (i < rawPath.size() && (rawPath[i] == '/' || rawPath[i] == '\\')) {
            ++i;
        }
        if (i >= rawPath.size()) {
            break;
        }
        const size_t start = i;
        while (i < rawPath.size() && rawPath[i] != '/' && rawPath[i] != '\\') {
            ++i;
        }
        const std::string_view seg = rawPath.substr(start, i - start);
        if (seg == ".") {
            continue;
        }
        if (seg == "..") {
            return MakeError(ErrorCode::InvalidFormat, "Path traversal '..' rejected: {}", rawPath);
        }
        if (!out.empty()) {
            out.push_back('/');
        }
        for (char c : seg) {
            out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
        }
    }

    if (out.empty()) {
        return MakeError(ErrorCode::InvalidFormat, "Normalized virtual path is empty");
    }
    return out;
}

MountSourceId FileSystem::AddUserOverrideDir(std::filesystem::path dir) {
    const MountSourceId id = NextSourceId();
    std::unique_lock lock(m_mutex);
    m_overrideDirs.push_back(DirMount{ id, std::move(dir) });
    return id;
}

void FileSystem::ClearUserOverrideDirs() {
    std::unique_lock lock(m_mutex);
    m_overrideDirs.clear();
}

Result<MountSourceId> FileSystem::MountPakfile(std::vector<std::byte> zipBytes) {
    auto pakRes = PakfileArchive::OpenFromMemory(std::move(zipBytes));
    if (!pakRes) {
        return std::unexpected(pakRes.error());
    }

    const MountSourceId id = NextSourceId();
    std::shared_ptr<PakfileArchive> sharedPak(std::move(*pakRes));

    std::unique_lock lock(m_mutex);
    m_activePak = PakMount{ id, std::move(sharedPak) };
    return id;
}

void FileSystem::UnmountPakfile() {
    std::unique_lock lock(m_mutex);
    m_activePak = PakMount{};
}

MountSourceId FileSystem::ActivePakfileSourceId() const noexcept {
    std::shared_lock lock(m_mutex);
    return m_activePak.sourceId;
}

Result<MountSourceId> FileSystem::AddGameVpk(const std::filesystem::path& dirVpkPath) {
    auto vpkRes = VpkArchive::Open(dirVpkPath);
    if (!vpkRes) {
        return std::unexpected(vpkRes.error());
    }
    return AddGameVpkArchive(std::shared_ptr<VpkArchive>(std::move(*vpkRes)));
}

MountSourceId FileSystem::AddGameVpkArchive(std::shared_ptr<VpkArchive> archive) {
    const MountSourceId id = NextSourceId();
    std::unique_lock lock(m_mutex);
    m_gameMounts.push_back(GameMount{ id, MountLayerKind::GameVpk, {}, std::move(archive) });
    return id;
}

MountSourceId FileSystem::AddGameLooseDir(std::filesystem::path dir) {
    const MountSourceId id = NextSourceId();
    std::unique_lock lock(m_mutex);
    m_gameMounts.push_back(GameMount{ id, MountLayerKind::GameLooseDir, std::move(dir), {} });
    return id;
}

void FileSystem::ClearGameMounts() {
    std::unique_lock lock(m_mutex);
    m_gameMounts.clear();
}

size_t FileSystem::GameMountCount() const noexcept {
    std::shared_lock lock(m_mutex);
    return m_gameMounts.size();
}

VoidResult FileSystem::MountGameDirectory(const std::filesystem::path& gameDir) {
    auto entriesRes = LoadGameInfoSearchPaths(gameDir);
    if (!entriesRes) {
        return std::unexpected(entriesRes.error());
    }

    std::vector<GameMount> newMounts;
    std::unordered_set<std::string> seenKeys;
    std::error_code ec;

    auto tryAddDir = [&](const std::filesystem::path& dir) {
        if (!std::filesystem::is_directory(dir, ec)) return;
        const std::string key = "D:" + ToLowerAscii(dir.lexically_normal().string());
        if (!seenKeys.insert(key).second) return;
        newMounts.push_back(GameMount{ NextSourceId(), MountLayerKind::GameLooseDir, dir, {} });
    };

    auto tryAddVpk = [&](const std::filesystem::path& vpkPath) {
        if (vpkPath.empty() || !std::filesystem::is_regular_file(vpkPath, ec)) return;
        const std::string key = "V:" + ToLowerAscii(vpkPath.lexically_normal().string());
        if (!seenKeys.insert(key).second) return;
        auto vpkRes = VpkArchive::Open(vpkPath);
        if (!vpkRes) {
            log::Warn("Skipping unreadable VPK '{}': {}", vpkPath.string(), vpkRes.error().message);
            return;
        }
        newMounts.push_back(GameMount{
            NextSourceId(),
            MountLayerKind::GameVpk,
            {},
            std::shared_ptr<VpkArchive>(std::move(*vpkRes))
        });
    };

    for (const auto& entry : *entriesRes) {
        if (entry.isWildcard) {
            if (!std::filesystem::is_directory(entry.resolved, ec)) {
                continue;
            }
            std::vector<std::filesystem::path> children;
            for (const auto& item : std::filesystem::directory_iterator(entry.resolved, ec)) {
                children.push_back(item.path());
            }
            std::sort(children.begin(), children.end());
            for (const auto& child : children) {
                if (std::filesystem::is_directory(child, ec)) {
                    tryAddDir(child);
                } else if (std::filesystem::is_regular_file(child, ec) &&
                           ToLowerAscii(child.extension().string()) == ".vpk" &&
                           !IsVpkChunkFile(child)) {
                    tryAddVpk(child);
                }
            }
            continue;
        }

        if (ToLowerAscii(entry.resolved.extension().string()) == ".vpk") {
            tryAddVpk(ResolveVpkDiskPath(entry.resolved));
        } else {
            tryAddDir(entry.resolved);
        }
    }

    {
        std::unique_lock lock(m_mutex);
        m_gameMounts = std::move(newMounts);
    }

    log::Info("Mounted game directory '{}' ({} active search mounts)", gameDir.string(), GameMountCount());
    return {};
}

bool FileSystem::Exists(std::string_view virtualPath) const {
    auto normRes = NormalizeVirtualPath(virtualPath);
    if (!normRes) {
        return false;
    }
    const std::string& norm = *normRes;

    std::shared_lock lock(m_mutex);

    for (const auto& ov : m_overrideDirs) {
        if (LooseFileExists(ov.root, norm)) return true;
    }
    if (m_activePak.archive && m_activePak.archive->Contains(norm)) {
        return true;
    }
    for (const auto& gm : m_gameMounts) {
        if (gm.kind == MountLayerKind::GameVpk) {
            if (gm.vpk && gm.vpk->Contains(norm)) return true;
        } else {
            if (LooseFileExists(gm.dirRoot, norm)) return true;
        }
    }
    return false;
}

Result<ReadFileResult> FileSystem::ReadFile(std::string_view virtualPath) const {
    auto normRes = NormalizeVirtualPath(virtualPath);
    if (!normRes) {
        return std::unexpected(normRes.error());
    }
    const std::string& norm = *normRes;

    // Locate the highest-priority source under a shared lock, then perform I/O without holding the lock.
    enum class TargetKind { None, Loose, Pak, Vpk };
    TargetKind targetKind = TargetKind::None;
    MountSourceId sourceId = 0;
    MountLayerKind layerKind = MountLayerKind::GameLooseDir;
    std::filesystem::path looseRoot;
    std::shared_ptr<PakfileArchive> pakArchive;
    std::shared_ptr<VpkArchive> vpkArchive;

    {
        std::shared_lock lock(m_mutex);

        for (const auto& ov : m_overrideDirs) {
            if (LooseFileExists(ov.root, norm)) {
                targetKind = TargetKind::Loose;
                sourceId = ov.sourceId;
                layerKind = MountLayerKind::UserOverride;
                looseRoot = ov.root;
                break;
            }
        }

        if (targetKind == TargetKind::None && m_activePak.archive && m_activePak.archive->Contains(norm)) {
            targetKind = TargetKind::Pak;
            sourceId = m_activePak.sourceId;
            layerKind = MountLayerKind::BspPakfile;
            pakArchive = m_activePak.archive;
        }

        if (targetKind == TargetKind::None) {
            for (const auto& gm : m_gameMounts) {
                if (gm.kind == MountLayerKind::GameVpk) {
                    if (gm.vpk && gm.vpk->Contains(norm)) {
                        targetKind = TargetKind::Vpk;
                        sourceId = gm.sourceId;
                        layerKind = MountLayerKind::GameVpk;
                        vpkArchive = gm.vpk;
                        break;
                    }
                } else {
                    if (LooseFileExists(gm.dirRoot, norm)) {
                        targetKind = TargetKind::Loose;
                        sourceId = gm.sourceId;
                        layerKind = MountLayerKind::GameLooseDir;
                        looseRoot = gm.dirRoot;
                        break;
                    }
                }
            }
        }
    }

    switch (targetKind) {
    case TargetKind::Loose: {
        auto data = ReadLooseFile(looseRoot, norm);
        if (!data) return std::unexpected(data.error());
        return ReadFileResult{ std::move(*data), sourceId, layerKind };
    }
    case TargetKind::Pak: {
        auto data = pakArchive->ReadFile(norm);
        if (!data) return std::unexpected(data.error());
        return ReadFileResult{ std::move(*data), sourceId, layerKind };
    }
    case TargetKind::Vpk: {
        auto data = vpkArchive->ReadFile(norm);
        if (!data) return std::unexpected(data.error());
        return ReadFileResult{ std::move(*data), sourceId, layerKind };
    }
    case TargetKind::None:
        break;
    }

    return MakeError(ErrorCode::IoError, "File not found in VFS: {}", norm);
}

} // namespace slw::vfs
