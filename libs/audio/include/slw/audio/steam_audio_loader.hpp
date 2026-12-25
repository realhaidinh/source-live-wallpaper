#pragma once

#include "slw/core/error.hpp"

#include <filesystem>
#include <optional>

#ifdef SLW_HAS_STEAM_AUDIO_HEADERS
#include <phonon.h>
#endif

namespace slw::audio {

// Dynamically loaded Steam Audio C SDK (phonon.dll v4.8.1) function table.
// Never hard-links phonon.lib so binaries run cleanly even when phonon.dll is absent.
class SteamAudioApi {
public:
    SteamAudioApi() = default;
    ~SteamAudioApi();

    SteamAudioApi(const SteamAudioApi&) = delete;
    SteamAudioApi& operator=(const SteamAudioApi&) = delete;

    // Loads phonon.dll (from explicit_path if given, else <exe_dir>/phonon.dll, else OS search path).
    [[nodiscard]] VoidResult load(std::optional<std::filesystem::path> explicit_path = std::nullopt);
    void unload() noexcept;

    [[nodiscard]] bool is_loaded() const noexcept { return m_loaded; }

#ifdef SLW_HAS_STEAM_AUDIO_HEADERS
    decltype(&iplContextCreate) context_create = nullptr;
    decltype(&iplContextRelease) context_release = nullptr;

    decltype(&iplSerializedObjectCreate) serialized_object_create = nullptr;
    decltype(&iplSerializedObjectRelease) serialized_object_release = nullptr;
    decltype(&iplSerializedObjectGetSize) serialized_object_get_size = nullptr;
    decltype(&iplSerializedObjectGetData) serialized_object_get_data = nullptr;

    decltype(&iplEmbreeDeviceCreate) embree_device_create = nullptr;
    decltype(&iplEmbreeDeviceRelease) embree_device_release = nullptr;

    decltype(&iplSceneCreate) scene_create = nullptr;
    decltype(&iplSceneRelease) scene_release = nullptr;
    decltype(&iplSceneCommit) scene_commit = nullptr;

    decltype(&iplStaticMeshCreate) static_mesh_create = nullptr;
    decltype(&iplStaticMeshRelease) static_mesh_release = nullptr;
    decltype(&iplStaticMeshAdd) static_mesh_add = nullptr;
    decltype(&iplStaticMeshRemove) static_mesh_remove = nullptr;

    decltype(&iplAudioBufferAllocate) audio_buffer_allocate = nullptr;
    decltype(&iplAudioBufferFree) audio_buffer_free = nullptr;
    decltype(&iplAudioBufferInterleave) audio_buffer_interleave = nullptr;
    decltype(&iplAudioBufferDeinterleave) audio_buffer_deinterleave = nullptr;
    decltype(&iplAudioBufferMix) audio_buffer_mix = nullptr;

    decltype(&iplHRTFCreate) hrtf_create = nullptr;
    decltype(&iplHRTFRelease) hrtf_release = nullptr;

    decltype(&iplBinauralEffectCreate) binaural_effect_create = nullptr;
    decltype(&iplBinauralEffectRelease) binaural_effect_release = nullptr;
    decltype(&iplBinauralEffectReset) binaural_effect_reset = nullptr;
    decltype(&iplBinauralEffectApply) binaural_effect_apply = nullptr;

    decltype(&iplDirectEffectCreate) direct_effect_create = nullptr;
    decltype(&iplDirectEffectRelease) direct_effect_release = nullptr;
    decltype(&iplDirectEffectReset) direct_effect_reset = nullptr;
    decltype(&iplDirectEffectApply) direct_effect_apply = nullptr;

    decltype(&iplReflectionEffectCreate) reflection_effect_create = nullptr;
    decltype(&iplReflectionEffectRelease) reflection_effect_release = nullptr;
    decltype(&iplReflectionEffectReset) reflection_effect_reset = nullptr;
    decltype(&iplReflectionEffectApply) reflection_effect_apply = nullptr;

    decltype(&iplPathEffectCreate) path_effect_create = nullptr;
    decltype(&iplPathEffectRelease) path_effect_release = nullptr;
    decltype(&iplPathEffectReset) path_effect_reset = nullptr;
    decltype(&iplPathEffectApply) path_effect_apply = nullptr;

    decltype(&iplAmbisonicsDecodeEffectCreate) ambisonics_decode_effect_create = nullptr;
    decltype(&iplAmbisonicsDecodeEffectRelease) ambisonics_decode_effect_release = nullptr;
    decltype(&iplAmbisonicsDecodeEffectReset) ambisonics_decode_effect_reset = nullptr;
    decltype(&iplAmbisonicsDecodeEffectApply) ambisonics_decode_effect_apply = nullptr;

    decltype(&iplProbeArrayCreate) probe_array_create = nullptr;
    decltype(&iplProbeArrayRelease) probe_array_release = nullptr;
    decltype(&iplProbeArrayGenerateProbes) probe_array_generate_probes = nullptr;
    decltype(&iplProbeArrayGetNumProbes) probe_array_get_num_probes = nullptr;
    decltype(&iplProbeArrayGetProbe) probe_array_get_probe = nullptr;

    decltype(&iplProbeBatchCreate) probe_batch_create = nullptr;
    decltype(&iplProbeBatchRelease) probe_batch_release = nullptr;
    decltype(&iplProbeBatchLoad) probe_batch_load = nullptr;
    decltype(&iplProbeBatchSave) probe_batch_save = nullptr;
    decltype(&iplProbeBatchGetNumProbes) probe_batch_get_num_probes = nullptr;
    decltype(&iplProbeBatchAddProbe) probe_batch_add_probe = nullptr;
    decltype(&iplProbeBatchAddProbeArray) probe_batch_add_probe_array = nullptr;
    decltype(&iplProbeBatchCommit) probe_batch_commit = nullptr;

    decltype(&iplPathBakerBake) path_baker_bake = nullptr;
    decltype(&iplPathBakerCancelBake) path_baker_cancel_bake = nullptr;

    decltype(&iplSimulatorCreate) simulator_create = nullptr;
    decltype(&iplSimulatorRelease) simulator_release = nullptr;
    decltype(&iplSimulatorSetScene) simulator_set_scene = nullptr;
    decltype(&iplSimulatorAddProbeBatch) simulator_add_probe_batch = nullptr;
    decltype(&iplSimulatorRemoveProbeBatch) simulator_remove_probe_batch = nullptr;
    decltype(&iplSimulatorSetSharedInputs) simulator_set_shared_inputs = nullptr;
    decltype(&iplSimulatorCommit) simulator_commit = nullptr;
    decltype(&iplSimulatorRunDirect) simulator_run_direct = nullptr;
    decltype(&iplSimulatorRunReflections) simulator_run_reflections = nullptr;
    decltype(&iplSimulatorRunPathing) simulator_run_pathing = nullptr;

    decltype(&iplSourceCreate) source_create = nullptr;
    decltype(&iplSourceRelease) source_release = nullptr;
    decltype(&iplSourceAdd) source_add = nullptr;
    decltype(&iplSourceRemove) source_remove = nullptr;
    decltype(&iplSourceSetInputs) source_set_inputs = nullptr;
    decltype(&iplSourceGetOutputs) source_get_outputs = nullptr;
#endif

private:
    void* m_module = nullptr;
    bool m_loaded = false;
};

} // namespace slw::audio
