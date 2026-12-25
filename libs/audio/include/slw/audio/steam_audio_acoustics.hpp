#pragma once

#include "slw/audio/steam_audio_loader.hpp"
#include "slw/core/config.hpp"
#include "slw/core/error.hpp"
#include "slw/formats/bsp.hpp"
#include "slw/formats/surface_properties.hpp"
#include "slw/vfs/vfs.hpp"

#include <glm/vec3.hpp>

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace slw::audio {

inline constexpr float k_source_to_meters = 0.0254f; // 1 Source unit = 1 inch
inline constexpr uint32_t k_max_acoustic_sources = 32u;
inline constexpr uint32_t k_max_probes = 512u;

struct IplVec3 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
};

// Source right-handed Z-up (+X fwd, +Y left, +Z up) -> Steam Audio right-handed Y-up (+X right, +Y up, -Z fwd).
// Preserves right-handedness (det == +1).
[[nodiscard]] constexpr IplVec3 to_ipl_dir(const glm::vec3& source_dir) noexcept {
    return IplVec3{ -source_dir.y, source_dir.z, -source_dir.x };
}

[[nodiscard]] constexpr IplVec3 to_ipl_pos(const glm::vec3& source_pos) noexcept {
    return IplVec3{ -source_pos.y * k_source_to_meters, source_pos.z * k_source_to_meters,
                    -source_pos.x * k_source_to_meters };
}

struct AcousticMaterialCoeffs {
    std::array<float, 3> absorption{ 0.10f, 0.20f, 0.30f };
    float scattering = 0.05f;
    std::array<float, 3> transmission{ 0.10f, 0.05f, 0.03f };
};

[[nodiscard]] AcousticMaterialCoeffs acoustic_material_for_preset(formats::AcousticMaterialPreset preset) noexcept;

struct AcousticMeshData {
    std::vector<glm::vec3> vertices_source;
    std::vector<uint32_t> indices;
    std::vector<int32_t> material_indices;
    std::vector<AcousticMaterialCoeffs> materials;
    uint64_t geometry_hash = 0;
};

// Builds static acoustic triangle mesh from BSP worldspawn (models[0]) + displacements.
[[nodiscard]] AcousticMeshData build_bsp_acoustic_mesh(const formats::BspFile& bsp, const vfs::FileSystem& vfs,
                                                       const formats::SurfacePropertyTable& surface_props);

struct AcousticsInitParams {
    uint32_t sample_rate = 48000u;
    uint32_t frame_size = 512u;
    AcousticsQuality quality = AcousticsQuality::High;
    std::filesystem::path cache_dir;
    std::string map_stem;
    int32_t map_revision = 0;
    bool force_default_raytracer = false;
};

struct AcousticSourceInput {
    uint64_t voice_id = 0;
    glm::vec3 pos_source{ 0.0f };
    float radius_source = 1250.0f;
};

struct AcousticSimInput {
    glm::vec3 listener_pos{ 0.0f };
    glm::vec3 listener_forward{ 1.0f, 0.0f, 0.0f };
    glm::vec3 listener_up{ 0.0f, 0.0f, 1.0f };
    uint32_t source_count = 0;
    std::array<AcousticSourceInput, k_max_acoustic_sources> sources{};
};

struct AcousticVoiceOutput {
    uint64_t voice_id = 0;
    float occlusion = 1.0f;
    std::array<float, 3> transmission{ 1.0f, 1.0f, 1.0f };
    std::array<float, 3> air_absorption{ 1.0f, 1.0f, 1.0f };
    bool has_path = false;
    std::array<float, 3> path_eq{ 1.0f, 1.0f, 1.0f };
    std::array<float, 4> path_sh_coeffs{}; // Order 1 Ambisonics (4 coeffs)
};

struct AcousticSimOutput {
    uint32_t voice_count = 0;
    std::array<AcousticVoiceOutput, k_max_acoustic_sources> voices{};
    bool has_reverb = false;
    std::array<float, 3> reverb_times{ 0.3f, 0.25f, 0.18f };
    std::array<float, 3> reverb_eq{ 1.0f, 1.0f, 1.0f };
};

class SteamAudioAcoustics {
public:
    SteamAudioAcoustics() = default;
    ~SteamAudioAcoustics();

    SteamAudioAcoustics(const SteamAudioAcoustics&) = delete;
    SteamAudioAcoustics& operator=(const SteamAudioAcoustics&) = delete;

    [[nodiscard]] VoidResult init(const SteamAudioApi* api, const AcousticsInitParams& params);
    [[nodiscard]] VoidResult set_static_mesh(const AcousticMeshData& mesh);
    [[nodiscard]] VoidResult load_or_bake_probes(const AcousticMeshData& mesh, std::atomic<bool>& cancel_flag);

    void start_worker();
    void stop_worker();
    void shutdown();

    void submit_sim_input(const AcousticSimInput& input);
    // Non-blocking read for the real-time audio callback (uses try_to_lock).
    [[nodiscard]] bool try_read_sim_output(AcousticSimOutput& out) const noexcept;

    // Deterministic synchronous direct occlusion query (primarily for unit/integration tests).
    [[nodiscard]] float evaluate_direct_occlusion_sync(const glm::vec3& listener_source,
                                                       const glm::vec3& source_pos_source);

    [[nodiscard]] bool is_initialized() const noexcept { return m_initialized; }
    [[nodiscard]] bool embree_active() const noexcept { return m_embree_active; }
    [[nodiscard]] bool loaded_probes_from_cache() const noexcept { return m_loaded_probes_from_cache; }
    [[nodiscard]] bool used_fallback_probes() const noexcept { return m_used_fallback_probes; }
    [[nodiscard]] uint32_t probe_count() const noexcept { return m_probe_count.load(std::memory_order_relaxed); }
    [[nodiscard]] bool probe_bake_in_progress() const noexcept {
        return m_probe_bake_in_progress.load(std::memory_order_relaxed);
    }
    void set_quality(AcousticsQuality q) noexcept { m_quality.store(q, std::memory_order_release); }
    [[nodiscard]] AcousticsQuality quality() const noexcept { return m_quality.load(std::memory_order_acquire); }
    [[nodiscard]] const SteamAudioApi* api() const noexcept { return m_api; }

#ifdef SLW_HAS_STEAM_AUDIO_HEADERS
    [[nodiscard]] IPLContext context() const noexcept { return m_context; }
    [[nodiscard]] IPLHRTF hrtf() const noexcept { return m_hrtf; }
#endif

private:
    void worker_loop(std::stop_token st);

    const SteamAudioApi* m_api = nullptr;
    AcousticsInitParams m_params{};
    bool m_initialized = false;
    bool m_embree_active = false;
    bool m_loaded_probes_from_cache = false;
    bool m_used_fallback_probes = false;
    std::atomic<AcousticsQuality> m_quality{ AcousticsQuality::High };
    std::atomic<uint32_t> m_probe_count{ 0u };
    std::atomic<bool> m_probe_bake_in_progress{ false };

#ifdef SLW_HAS_STEAM_AUDIO_HEADERS
    IPLContext m_context = nullptr;
    IPLEmbreeDevice m_embree = nullptr;
    IPLScene m_scene = nullptr;
    IPLStaticMesh m_static_mesh = nullptr;
    IPLProbeBatch m_probe_batch = nullptr;
    IPLHRTF m_hrtf = nullptr;
    IPLSimulator m_simulator = nullptr;
    std::array<IPLSource, k_max_acoustic_sources> m_sim_sources{};
    uint32_t m_active_sim_source_count = 0u;
    IPLSource m_reverb_source = nullptr;
    IPLint32 m_max_num_rays = 1024;
    IPLint32 m_max_occlusion_samples = 16;
    IPLint32 m_max_order = 1;
    float m_max_duration = 1.0f;
    bool m_pathing_enabled = false;
#endif

    mutable std::mutex m_input_mutex;
    std::condition_variable m_input_cv;
    AcousticSimInput m_latest_input{};
    bool m_has_new_input = false;

    mutable std::mutex m_output_mutex;
    AcousticSimOutput m_latest_output{};

    std::jthread m_worker;
};

} // namespace slw::audio
