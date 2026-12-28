#include "slw/vfs/vfs.hpp"
#include "slw/core/crc32.hpp"
#include "slw/core/hash.hpp"
#include "slw/core/log.hpp"
#include "slw/core/string_util.hpp"
#include "slw/core/thread_pool.hpp"
#include "slw/vfs/async_io.hpp"
#include "slw/vfs/gameinfo.hpp"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <mutex>
#include <span>
#include <unordered_map>
#include <unordered_set>

namespace slw::vfs {

namespace {

constexpr size_t k_max_loose_file_bytes = 256ull * 1024ull * 1024ull;

bool is_vpk_chunk_file(const std::filesystem::path& path) {
    const std::string stem = util::to_lower_ascii(path.stem().string());
    if (stem.size() < 5 || stem[stem.size() - 4] != '_') {
        return false;
    }
    return util::is_all_digits(std::string_view(stem).substr(stem.size() - 3));
}

bool loose_file_exists(const std::filesystem::path& root, std::string_view normalized_path) {
    std::error_code ec;
    const auto full = root / std::filesystem::path(normalized_path);
    return std::filesystem::is_regular_file(full, ec);
}

Result<std::vector<std::byte>> read_loose_file(const std::filesystem::path& root, std::string_view normalized_path) {
    const auto full = root / std::filesystem::path(normalized_path);
    std::ifstream ifs(full, std::ios::in | std::ios::binary);
    if (!ifs.is_open()) {
        return make_error(ErrorCode::IoError, "Unable to open loose file: {}", full.string());
    }

    ifs.seekg(0, std::ios::end);
    const std::streamoff size_off = ifs.tellg();
    if (size_off < 0 || static_cast<uint64_t>(size_off) > k_max_loose_file_bytes) {
        return make_error(ErrorCode::OutOfBounds, "Loose file size invalid or exceeds cap: {}", full.string());
    }

    std::vector<std::byte> out(static_cast<size_t>(size_off));
    if (!out.empty()) {
        ifs.seekg(0, std::ios::beg);
        ifs.read(reinterpret_cast<char*>(out.data()), size_off);
        if (!ifs) {
            return make_error(ErrorCode::IoError, "Failed to read loose file: {}", full.string());
        }
    }
    return out;
}

// Resolves a gameinfo .vpk path like "hl2_textures.vpk" -> "hl2_textures_dir.vpk" if present.
std::filesystem::path resolve_vpk_disk_path(const std::filesystem::path& declared_path) {
    std::error_code ec;
    const std::string ext_lower = util::to_lower_ascii(declared_path.extension().string());
    if (ext_lower != ".vpk") {
        return {};
    }

    const std::string stem_lower = util::to_lower_ascii(declared_path.stem().string());
    if (!stem_lower.ends_with("_dir")) {
        auto dir_candidate = declared_path.parent_path() / (declared_path.stem().string() + "_dir.vpk");
        if (std::filesystem::is_regular_file(dir_candidate, ec)) {
            return dir_candidate;
        }
    }

    if (std::filesystem::is_regular_file(declared_path, ec)) {
        return declared_path;
    }
    return {};
}

} // namespace

Result<std::string> normalize_virtual_path(std::string_view raw_path) {
    if (raw_path.empty()) {
        return make_error(ErrorCode::InvalidFormat, "Empty virtual path");
    }
    if (raw_path.front() == '/' || raw_path.front() == '\\') {
        return make_error(ErrorCode::InvalidFormat, "Absolute virtual path rejected: {}", raw_path);
    }
    if (raw_path.size() >= 2 && raw_path[1] == ':') {
        return make_error(ErrorCode::InvalidFormat, "Drive-qualified path rejected: {}", raw_path);
    }

    std::string out;
    out.reserve(raw_path.size());

    size_t i = 0;
    while (i < raw_path.size()) {
        while (i < raw_path.size() && (raw_path[i] == '/' || raw_path[i] == '\\')) {
            ++i;
        }
        if (i >= raw_path.size()) {
            break;
        }
        const size_t start = i;
        while (i < raw_path.size() && raw_path[i] != '/' && raw_path[i] != '\\') {
            ++i;
        }
        const std::string_view seg = raw_path.substr(start, i - start);
        if (seg == ".") {
            continue;
        }
        if (seg == "..") {
            return make_error(ErrorCode::InvalidFormat, "Path traversal '..' rejected: {}", raw_path);
        }
        if (!out.empty()) {
            out.push_back('/');
        }
        for (char c : seg) {
            out.push_back(util::to_lower_ascii_char(c));
        }
    }

    if (out.empty()) {
        return make_error(ErrorCode::InvalidFormat, "Normalized virtual path is empty");
    }
    return out;
}

struct FileSystem::LooseDirIndex {
    struct DirEntry {
        std::unordered_set<std::string, util::TransparentStringHash, std::equal_to<>> files;
        std::unordered_set<std::string, util::TransparentStringHash, std::equal_to<>> subdirs;
    };

    std::filesystem::path root;
    mutable std::shared_mutex mutex;
    mutable std::unordered_map<std::string, DirEntry, util::TransparentStringHash, std::equal_to<>> dirs;

    explicit LooseDirIndex(std::filesystem::path r) : root(std::move(r)) {}

    DirEntry scan_directory(std::string_view dir_key) const {
        DirEntry out;
        std::error_code ec;
        const std::filesystem::path full_dir = dir_key.empty() ? root : (root / std::filesystem::path(dir_key));
        if (!std::filesystem::is_directory(full_dir, ec)) {
            return out;
        }
        for (std::filesystem::directory_iterator it(full_dir, ec), end; it != end && !ec; it.increment(ec)) {
            std::error_code entry_ec;
            const bool is_dir = it->is_directory(entry_ec);
            if (entry_ec) continue;
            const bool is_file = !is_dir && it->is_regular_file(entry_ec);
            if (entry_ec) continue;
            std::string name = util::to_lower_ascii(it->path().filename().string());
            if (is_dir) {
                out.subdirs.insert(std::move(name));
            } else if (is_file) {
                out.files.insert(std::move(name));
            }
        }
        return out;
    }

    bool contains(std::string_view norm_path) const {
        if (norm_path.empty()) return false;

        size_t pos = 0;
        std::string_view dir_key;
        while (true) {
            const size_t slash = norm_path.find('/', pos);
            const bool is_last = (slash == std::string_view::npos);
            const std::string_view seg = is_last ? norm_path.substr(pos) : norm_path.substr(pos, slash - pos);

            bool found_dir = false;
            bool match = false;
            {
                std::shared_lock lock(mutex);
                if (auto it = dirs.find(dir_key); it != dirs.end()) {
                    found_dir = true;
                    match = is_last ? it->second.files.contains(seg) : it->second.subdirs.contains(seg);
                }
            }

            if (!found_dir) {
                DirEntry scanned = scan_directory(dir_key);
                std::unique_lock lock(mutex);
                auto [it, inserted] = dirs.emplace(std::string(dir_key), std::move(scanned));
                match = is_last ? it->second.files.contains(seg) : it->second.subdirs.contains(seg);
            }

            if (!match) return false;
            if (is_last) return true;

            dir_key = norm_path.substr(0, slash);
            pos = slash + 1u;
        }
    }
};

MountSourceId FileSystem::add_user_override_dir(std::filesystem::path dir) {
    const MountSourceId id = next_source_id();
    std::unique_lock lock(m_mutex);
    m_override_dirs.push_back(DirMount{ id, std::move(dir) });
    return id;
}

void FileSystem::clear_user_override_dirs() {
    std::unique_lock lock(m_mutex);
    m_override_dirs.clear();
}

Result<MountSourceId> FileSystem::mount_pakfile(std::vector<std::byte> zip_bytes) {
    auto pak_res = PakfileArchive::open_from_memory(std::move(zip_bytes));
    if (!pak_res) {
        return std::unexpected(pak_res.error());
    }

    const MountSourceId id = next_source_id();
    std::shared_ptr<PakfileArchive> shared_pak(std::move(*pak_res));

    std::unique_lock lock(m_mutex);
    m_active_pak = PakMount{ id, std::move(shared_pak) };
    return id;
}

void FileSystem::unmount_pakfile() {
    std::unique_lock lock(m_mutex);
    m_active_pak = PakMount{};
}

MountSourceId FileSystem::active_pakfile_source_id() const noexcept {
    std::shared_lock lock(m_mutex);
    return m_active_pak.source_id;
}

Result<MountSourceId> FileSystem::add_game_vpk(const std::filesystem::path& dir_vpk_path) {
    auto vpk_res = VpkArchive::open(dir_vpk_path);
    if (!vpk_res) {
        return std::unexpected(vpk_res.error());
    }
    return add_game_vpk_archive(std::shared_ptr<VpkArchive>(std::move(*vpk_res)));
}

MountSourceId FileSystem::add_game_vpk_archive(std::shared_ptr<VpkArchive> archive) {
    const MountSourceId id = next_source_id();
    std::unique_lock lock(m_mutex);
    m_game_mounts.push_back(GameMount{ id, MountLayerKind::GameVpk, {}, std::move(archive), {} });
    return id;
}

MountSourceId FileSystem::add_game_loose_dir(std::filesystem::path dir) {
    const MountSourceId id = next_source_id();
    auto idx = std::make_shared<LooseDirIndex>(dir);
    std::unique_lock lock(m_mutex);
    m_game_mounts.push_back(GameMount{ id, MountLayerKind::GameLooseDir, std::move(dir), {}, std::move(idx) });
    return id;
}

void FileSystem::clear_game_mounts() {
    std::unique_lock lock(m_mutex);
    m_game_mounts.clear();
}

size_t FileSystem::game_mount_count() const noexcept {
    std::shared_lock lock(m_mutex);
    return m_game_mounts.size();
}

VoidResult FileSystem::mount_game_directory(const std::filesystem::path& game_dir) {
    auto entries_res = load_game_info_search_paths(game_dir);
    if (!entries_res) {
        return std::unexpected(entries_res.error());
    }

    std::vector<GameMount> new_mounts;
    std::unordered_set<std::string> seen_keys;
    std::error_code ec;

    auto try_add_dir = [&](const std::filesystem::path& dir) {
        if (!std::filesystem::is_directory(dir, ec)) return;
        const std::string key = "D:" + util::to_lower_ascii(dir.lexically_normal().string());
        if (!seen_keys.insert(key).second) return;
        new_mounts.push_back(GameMount{
            next_source_id(), MountLayerKind::GameLooseDir, dir, {}, std::make_shared<LooseDirIndex>(dir) });
    };

    auto try_add_vpk = [&](const std::filesystem::path& vpk_path) {
        if (vpk_path.empty() || !std::filesystem::is_regular_file(vpk_path, ec)) return;
        const std::string key = "V:" + util::to_lower_ascii(vpk_path.lexically_normal().string());
        if (!seen_keys.insert(key).second) return;
        auto vpk_res = VpkArchive::open(vpk_path);
        if (!vpk_res) {
            log::warn("Skipping unreadable VPK '{}': {}", vpk_path.string(), vpk_res.error().message);
            return;
        }
        new_mounts.push_back(GameMount{ next_source_id(), MountLayerKind::GameVpk, {},
                                        std::shared_ptr<VpkArchive>(std::move(*vpk_res)), {} });
    };

    for (const auto& entry : *entries_res) {
        if (entry.is_wildcard) {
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
                    try_add_dir(child);
                } else if (std::filesystem::is_regular_file(child, ec) &&
                           util::to_lower_ascii(child.extension().string()) == ".vpk" && !is_vpk_chunk_file(child)) {
                    try_add_vpk(child);
                }
            }
            continue;
        }

        if (util::to_lower_ascii(entry.resolved.extension().string()) == ".vpk") {
            try_add_vpk(resolve_vpk_disk_path(entry.resolved));
        } else {
            try_add_dir(entry.resolved);
        }
    }

    {
        std::unique_lock lock(m_mutex);
        m_game_mounts = std::move(new_mounts);
    }

    log::info("Mounted game directory '{}' ({} active search mounts)", game_dir.string(), game_mount_count());
    return {};
}

bool FileSystem::exists(std::string_view virtual_path) const {
    auto norm_res = normalize_virtual_path(virtual_path);
    if (!norm_res) {
        return false;
    }
    const std::string& norm = *norm_res;

    std::shared_lock lock(m_mutex);

    for (const auto& ov : m_override_dirs) {
        if (loose_file_exists(ov.root, norm)) return true;
    }
    if (m_active_pak.archive && m_active_pak.archive->contains(norm)) {
        return true;
    }
    for (const auto& gm : m_game_mounts) {
        if (gm.kind == MountLayerKind::GameVpk) {
            if (gm.vpk && gm.vpk->contains(norm)) return true;
        } else {
            if (gm.dir_index ? gm.dir_index->contains(norm) : loose_file_exists(gm.dir_root, norm)) return true;
        }
    }
    return false;
}

Result<ReadFileResult> FileSystem::read_file(std::string_view virtual_path) const {
    auto norm_res = normalize_virtual_path(virtual_path);
    if (!norm_res) {
        return std::unexpected(norm_res.error());
    }
    const std::string& norm = *norm_res;

    // Locate the highest-priority source under a shared lock, then perform I/O without holding the lock.
    enum class TargetKind { None, Loose, Pak, Vpk };
    TargetKind target_kind = TargetKind::None;
    MountSourceId source_id = 0;
    MountLayerKind layer_kind = MountLayerKind::GameLooseDir;
    std::filesystem::path loose_root;
    std::shared_ptr<PakfileArchive> pak_archive;
    std::shared_ptr<VpkArchive> vpk_archive;

    {
        std::shared_lock lock(m_mutex);

        for (const auto& ov : m_override_dirs) {
            if (loose_file_exists(ov.root, norm)) {
                target_kind = TargetKind::Loose;
                source_id = ov.source_id;
                layer_kind = MountLayerKind::UserOverride;
                loose_root = ov.root;
                break;
            }
        }

        if (target_kind == TargetKind::None && m_active_pak.archive && m_active_pak.archive->contains(norm)) {
            target_kind = TargetKind::Pak;
            source_id = m_active_pak.source_id;
            layer_kind = MountLayerKind::BspPakfile;
            pak_archive = m_active_pak.archive;
        }

        if (target_kind == TargetKind::None) {
            for (const auto& gm : m_game_mounts) {
                if (gm.kind == MountLayerKind::GameVpk) {
                    if (gm.vpk && gm.vpk->contains(norm)) {
                        target_kind = TargetKind::Vpk;
                        source_id = gm.source_id;
                        layer_kind = MountLayerKind::GameVpk;
                        vpk_archive = gm.vpk;
                        break;
                    }
                } else {
                    if (gm.dir_index ? gm.dir_index->contains(norm) : loose_file_exists(gm.dir_root, norm)) {
                        target_kind = TargetKind::Loose;
                        source_id = gm.source_id;
                        layer_kind = MountLayerKind::GameLooseDir;
                        loose_root = gm.dir_root;
                        break;
                    }
                }
            }
        }
    }

    switch (target_kind) {
    case TargetKind::Loose: {
        auto data = read_loose_file(loose_root, norm);
        if (!data) return std::unexpected(data.error());
        return ReadFileResult{ std::move(*data), source_id, layer_kind };
    }
    case TargetKind::Pak: {
        auto data = pak_archive->read_file(norm);
        if (!data) return std::unexpected(data.error());
        return ReadFileResult{ std::move(*data), source_id, layer_kind };
    }
    case TargetKind::Vpk: {
        auto data = vpk_archive->read_file(norm);
        if (!data) return std::unexpected(data.error());
        return ReadFileResult{ std::move(*data), source_id, layer_kind };
    }
    case TargetKind::None:
        break;
    }

    return make_error(ErrorCode::IoError, "File not found in VFS: {}", norm);
}

void FileSystem::read_files_batch(std::span<const std::string> virtual_paths,
                                  const std::function<void(size_t index, Result<ReadFileResult>)>& on_complete,
                                  ThreadPool* pool) const {
    if (virtual_paths.empty()) return;

    struct BatchItem {
        size_t index = 0;
        std::string norm_path;
        MountSourceId source_id = 0;
        MountLayerKind layer_kind = MountLayerKind::GameLooseDir;
        uint32_t expected_crc32 = 0;
        size_t total_size = 0;
        std::span<const std::byte> preload_slice;
        std::span<const std::byte> in_memory_body;
        size_t disk_length = 0;
        size_t disk_op_index = SIZE_MAX;
        std::vector<std::byte> data;
        std::shared_ptr<PakfileArchive> pak_archive;
        std::shared_ptr<VpkArchive> vpk_archive;
        std::optional<Error> immediate_error;
        bool is_pak = false;
        const std::function<void(size_t, Result<ReadFileResult>)>* callback = nullptr;
    };

    std::vector<BatchItem> items(virtual_paths.size());
    std::vector<std::shared_ptr<IPositionalFile>> unique_files;
    std::unordered_map<const IPositionalFile*, uint32_t> file_index_map;
    std::vector<BatchDiskReadOp> disk_ops;
    std::vector<size_t> disk_op_item_indices;
    disk_ops.reserve(virtual_paths.size());
    disk_op_item_indices.reserve(virtual_paths.size());

    auto intern_handle = [&](std::shared_ptr<IPositionalFile> handle) -> uint32_t {
        const IPositionalFile* raw = handle.get();
        auto it = file_index_map.find(raw);
        if (it != file_index_map.end()) return it->second;
        const uint32_t idx = static_cast<uint32_t>(unique_files.size());
        unique_files.push_back(std::move(handle));
        file_index_map.emplace(raw, idx);
        return idx;
    };

    // Resolve all virtual paths under one shared lock acquisition (without allocating payload buffers).
    {
        std::shared_lock lock(m_mutex);
        for (size_t i = 0; i < virtual_paths.size(); ++i) {
            BatchItem& item = items[i];
            item.index = i;
            item.callback = &on_complete;

            auto norm_res = normalize_virtual_path(virtual_paths[i]);
            if (!norm_res) {
                item.immediate_error = std::move(norm_res.error());
                continue;
            }
            item.norm_path = std::move(*norm_res);

            bool found = false;
            for (const auto& ov : m_override_dirs) {
                if (loose_file_exists(ov.root, item.norm_path)) {
                    const auto full = ov.root / std::filesystem::path(item.norm_path);
                    std::error_code ec;
                    const auto fsize = std::filesystem::file_size(full, ec);
                    if (ec || fsize > k_max_loose_file_bytes) {
                        item.immediate_error =
                            Error{ ErrorCode::OutOfBounds, "Loose file size invalid or exceeds cap: " + full.string() };
                    } else {
                        item.source_id = ov.source_id;
                        item.layer_kind = MountLayerKind::UserOverride;
                        item.total_size = static_cast<size_t>(fsize);
                        if (item.total_size > 0u) {
                            auto opened = default_async_io_backend().open_positional(full);
                            if (!opened) {
                                item.immediate_error = std::move(opened.error());
                            } else {
                                item.disk_length = item.total_size;
                                item.disk_op_index = disk_ops.size();
                                disk_ops.push_back(BatchDiskReadOp{ intern_handle(std::move(*opened)), 0u, {} });
                                disk_op_item_indices.push_back(i);
                            }
                        }
                    }
                    found = true;
                    break;
                }
            }
            if (found) continue;

            if (m_active_pak.archive && m_active_pak.archive->contains(item.norm_path)) {
                item.source_id = m_active_pak.source_id;
                item.layer_kind = MountLayerKind::BspPakfile;
                item.pak_archive = m_active_pak.archive;
                item.is_pak = true;
                continue;
            }

            for (const auto& gm : m_game_mounts) {
                if (gm.kind == MountLayerKind::GameVpk) {
                    if (gm.vpk && gm.vpk->contains(item.norm_path)) {
                        item.source_id = gm.source_id;
                        item.layer_kind = MountLayerKind::GameVpk;
                        item.vpk_archive = gm.vpk;
                        auto plan_res = gm.vpk->plan_read(item.norm_path);
                        if (!plan_res) {
                            item.immediate_error = std::move(plan_res.error());
                        } else {
                            VpkReadPlan& plan = *plan_res;
                            item.expected_crc32 = plan.expected_crc32;
                            item.total_size = static_cast<size_t>(plan.total_size);
                            item.preload_slice = plan.preload_slice;
                            item.in_memory_body = plan.in_memory_body;
                            if (plan.in_memory_body.empty() && plan.disk_length > 0u) {
                                item.disk_length = plan.disk_length;
                                item.disk_op_index = disk_ops.size();
                                disk_ops.push_back(
                                    BatchDiskReadOp{ intern_handle(std::move(plan.disk_file)), plan.disk_offset, {} });
                                disk_op_item_indices.push_back(i);
                            }
                        }
                        found = true;
                        break;
                    }
                } else if (gm.dir_index ? gm.dir_index->contains(item.norm_path)
                                        : loose_file_exists(gm.dir_root, item.norm_path)) {
                    const auto full = gm.dir_root / std::filesystem::path(item.norm_path);
                    std::error_code ec;
                    const auto fsize = std::filesystem::file_size(full, ec);
                    if (ec || fsize > k_max_loose_file_bytes) {
                        item.immediate_error =
                            Error{ ErrorCode::OutOfBounds, "Loose file size invalid or exceeds cap: " + full.string() };
                    } else {
                        item.source_id = gm.source_id;
                        item.layer_kind = MountLayerKind::GameLooseDir;
                        item.total_size = static_cast<size_t>(fsize);
                        if (item.total_size > 0u) {
                            auto opened = default_async_io_backend().open_positional(full);
                            if (!opened) {
                                item.immediate_error = std::move(opened.error());
                            } else {
                                item.disk_length = item.total_size;
                                item.disk_op_index = disk_ops.size();
                                disk_ops.push_back(BatchDiskReadOp{ intern_handle(std::move(*opened)), 0u, {} });
                                disk_op_item_indices.push_back(i);
                            }
                        }
                    }
                    found = true;
                    break;
                }
            }

            if (!found) {
                item.immediate_error = Error{ ErrorCode::IoError, "File not found in VFS: " + item.norm_path };
            }
        }
    }

    auto finish_item = [](BatchItem& item) {
        if (item.immediate_error.has_value()) {
            (*item.callback)(item.index, std::unexpected(std::move(*item.immediate_error)));
            return;
        }
        if (item.is_pak) {
            auto data = item.pak_archive->read_file(item.norm_path);
            if (!data) {
                (*item.callback)(item.index, std::unexpected(data.error()));
            } else {
                (*item.callback)(item.index, ReadFileResult{ std::move(*data), item.source_id, item.layer_kind });
            }
            return;
        }
        if (item.expected_crc32 != 0u && !item.data.empty()) {
            const uint32_t computed = util::crc32_ieee(item.data);
            if (computed != item.expected_crc32) {
                (*item.callback)(
                    item.index,
                    make_error(ErrorCode::InvalidFormat, "VPK CRC32 mismatch for '{}': got 0x{:08X}, expected 0x{:08X}",
                               item.norm_path, computed, item.expected_crc32));
                return;
            }
        }
        (*item.callback)(item.index, ReadFileResult{ std::move(item.data), item.source_id, item.layer_kind });
    };

    // When a ThreadPool is supplied, execute lock-free positional reads (FILE_FLAG_OVERLAPPED on
    // Windows, pread on POSIX), CRC-32, and callbacks directly on workers so warm OS page-cache
    // copies scale across all cores while cold disk reads keep multiple overlapped ops in flight.
    if (pool != nullptr) {
        pool->parallel_for(static_cast<uint32_t>(items.size()), 1u, JobPriority::Background,
                           [&](uint32_t begin, uint32_t end) {
                               for (uint32_t i = begin; i < end; ++i) {
                                   BatchItem& item = items[i];
                                   if (!item.immediate_error.has_value() && !item.is_pak && item.total_size > 0u) {
                                       item.data.resize(item.total_size);
                                       if (!item.preload_slice.empty()) {
                                           std::memcpy(item.data.data(), item.preload_slice.data(),
                                                       item.preload_slice.size());
                                       }
                                       if (!item.in_memory_body.empty()) {
                                           std::memcpy(item.data.data() + item.preload_slice.size(),
                                                       item.in_memory_body.data(), item.in_memory_body.size());
                                       } else if (item.disk_op_index != SIZE_MAX) {
                                           const BatchDiskReadOp& op = disk_ops[item.disk_op_index];
                                           auto dst = std::span<std::byte>(item.data)
                                                          .subspan(item.preload_slice.size(), item.disk_length);
                                           if (auto io_res = unique_files[op.file_index]->read_at(op.offset, dst);
                                               !io_res) {
                                               item.immediate_error = std::move(io_res.error());
                                               item.data.clear();
                                           }
                                       }
                                   }
                                   finish_item(item);
                               }
                           });
        return;
    }

    // Single-threaded caller (pool == nullptr): use the platform async batch backend (Win32 IOCP)
    // to keep multiple disk reads in flight concurrently from one thread.
    for (BatchItem& item : items) {
        if (item.immediate_error.has_value() || item.is_pak || item.total_size == 0u) continue;
        item.data.resize(item.total_size);
        if (!item.preload_slice.empty()) {
            std::memcpy(item.data.data(), item.preload_slice.data(), item.preload_slice.size());
        }
        if (!item.in_memory_body.empty()) {
            std::memcpy(item.data.data() + item.preload_slice.size(), item.in_memory_body.data(),
                        item.in_memory_body.size());
        } else if (item.disk_op_index != SIZE_MAX) {
            disk_ops[item.disk_op_index].dst =
                std::span<std::byte>(item.data).subspan(item.preload_slice.size(), item.disk_length);
        }
    }

    for (BatchItem& item : items) {
        if (item.disk_op_index == SIZE_MAX) {
            finish_item(item);
        }
    }

    if (!disk_ops.empty()) {
        default_async_io_backend().execute_batch_reads(
            unique_files, disk_ops, 64u, [&](size_t op_idx, VoidResult io_res) {
                BatchItem& item = items[disk_op_item_indices[op_idx]];
                if (!io_res) {
                    item.immediate_error = std::move(io_res.error());
                    item.data.clear();
                }
                finish_item(item);
            });
    }
}

namespace {

void hash_string_fnv64(uint64_t& hash, std::string_view s) noexcept {
    hash = util::fnv1a_64_update_u64(hash, static_cast<uint64_t>(s.size()));
    hash = util::fnv1a_64_update(hash, s);
}

void hash_file_stat_fnv64(uint64_t& hash, const std::filesystem::path& full_path) noexcept {
    std::error_code ec;
    const auto size = std::filesystem::file_size(full_path, ec);
    const uint64_t size_val = ec ? UINT64_MAX : static_cast<uint64_t>(size);
    hash = util::fnv1a_64_update_u64(hash, size_val);

    ec.clear();
    const auto ftime = std::filesystem::last_write_time(full_path, ec);
    const int64_t mtime_val = ec ? INT64_MIN : ftime.time_since_epoch().count();
    hash = util::fnv1a_64_update_u64(hash, static_cast<uint64_t>(mtime_val));
}

void collect_loose_files(const std::filesystem::path& root, std::string_view norm_prefix, std::string_view lower_ext,
                         std::unordered_set<std::string>& out_set) {
    std::error_code ec;
    std::filesystem::path scan_root = root;
    if (!norm_prefix.empty()) {
        std::string prefix_dir(norm_prefix);
        while (!prefix_dir.empty() && prefix_dir.back() == '/') {
            prefix_dir.pop_back();
        }
        if (!prefix_dir.empty()) {
            scan_root = root / std::filesystem::path(prefix_dir);
        }
    }
    if (!std::filesystem::is_directory(scan_root, ec)) {
        return;
    }

    for (std::filesystem::recursive_directory_iterator it(scan_root, ec), end; it != end && !ec; it.increment(ec)) {
        if (!it->is_regular_file(ec)) continue;
        const auto rel = std::filesystem::relative(it->path(), root, ec);
        if (ec) {
            ec.clear();
            continue;
        }
        auto norm_res = normalize_virtual_path(rel.generic_string());
        if (!norm_res) continue;
        const std::string& norm = *norm_res;
        if (!norm_prefix.empty() && !norm.starts_with(norm_prefix)) continue;
        if (!lower_ext.empty() && !norm.ends_with(lower_ext)) continue;
        out_set.insert(norm);
    }
}

} // namespace

std::vector<std::string> FileSystem::list_files(std::string_view prefix, std::string_view extension,
                                                bool include_pakfile) const {
    std::string norm_prefix = util::to_lower_ascii(prefix);
    util::normalize_slashes_in_place(norm_prefix);
    const std::string lower_ext = util::to_lower_ascii(extension);

    std::unordered_set<std::string> found;
    auto consider = [&](std::string_view path) {
        if (!norm_prefix.empty() && !path.starts_with(norm_prefix)) return;
        if (!lower_ext.empty() && !path.ends_with(lower_ext)) return;
        found.emplace(path);
    };

    std::vector<std::filesystem::path> loose_roots;
    std::vector<std::shared_ptr<VpkArchive>> vpks;
    std::shared_ptr<PakfileArchive> pak;
    {
        std::shared_lock lock(m_mutex);
        for (const auto& ov : m_override_dirs) {
            loose_roots.push_back(ov.root);
        }
        if (include_pakfile && m_active_pak.archive) {
            pak = m_active_pak.archive;
        }
        for (const auto& gm : m_game_mounts) {
            if (gm.kind == MountLayerKind::GameVpk && gm.vpk) {
                vpks.push_back(gm.vpk);
            } else if (gm.kind == MountLayerKind::GameLooseDir) {
                loose_roots.push_back(gm.dir_root);
            }
        }
    }

    for (const auto& root : loose_roots) {
        collect_loose_files(root, norm_prefix, lower_ext, found);
    }
    if (pak) {
        pak->for_each_file(consider);
    }
    for (const auto& vpk : vpks) {
        vpk->for_each_file(consider);
    }

    std::vector<std::string> sorted(found.begin(), found.end());
    std::sort(sorted.begin(), sorted.end());
    return sorted;
}

uint64_t FileSystem::compute_mount_fingerprint(std::string_view target_virtual_path) const {
    uint64_t hash = util::k_fnv1a_64_basis;

    std::string norm_target;
    if (auto norm_res = normalize_virtual_path(target_virtual_path)) {
        norm_target = std::move(*norm_res);
    } else {
        norm_target = util::to_lower_ascii(target_virtual_path);
    }
    hash_string_fnv64(hash, norm_target);

    std::vector<std::filesystem::path> override_roots;
    std::vector<std::pair<MountLayerKind, std::filesystem::path>> game_paths;
    {
        std::shared_lock lock(m_mutex);
        for (const auto& ov : m_override_dirs) {
            override_roots.push_back(ov.root);
        }
        for (const auto& gm : m_game_mounts) {
            if (gm.kind == MountLayerKind::GameVpk && gm.vpk) {
                game_paths.emplace_back(MountLayerKind::GameVpk, gm.vpk->path());
            } else if (gm.kind == MountLayerKind::GameLooseDir) {
                game_paths.emplace_back(MountLayerKind::GameLooseDir, gm.dir_root);
            }
        }
    }

    hash = util::fnv1a_64_update_u64(hash, static_cast<uint64_t>(override_roots.size()));
    for (const auto& root : override_roots) {
        hash_string_fnv64(hash, util::to_lower_ascii(root.lexically_normal().generic_string()));
        if (!norm_target.empty() && loose_file_exists(root, norm_target)) {
            hash_file_stat_fnv64(hash, root / std::filesystem::path(norm_target));
        }
    }

    hash = util::fnv1a_64_update_u64(hash, static_cast<uint64_t>(game_paths.size()));
    for (const auto& [kind, path] : game_paths) {
        const std::byte k{ static_cast<uint8_t>(kind) };
        hash = util::fnv1a_64_update(hash, std::span<const std::byte>(&k, 1));
        hash_string_fnv64(hash, util::to_lower_ascii(path.lexically_normal().generic_string()));
        if (kind == MountLayerKind::GameVpk) {
            hash_file_stat_fnv64(hash, path);
        } else if (!norm_target.empty() && loose_file_exists(path, norm_target)) {
            hash_file_stat_fnv64(hash, path / std::filesystem::path(norm_target));
        }
    }

    return hash;
}

} // namespace slw::vfs
