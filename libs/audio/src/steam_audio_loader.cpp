#include "slw/audio/steam_audio_loader.hpp"

#include "slw/core/log.hpp"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include <string>

namespace slw::audio {

namespace {

void* open_shared_lib(const std::filesystem::path& path) noexcept {
#ifdef _WIN32
    return reinterpret_cast<void*>(::LoadLibraryW(path.c_str()));
#else
    return ::dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
#endif
}

void close_shared_lib(void* mod) noexcept {
    if (!mod) return;
#ifdef _WIN32
    ::FreeLibrary(reinterpret_cast<HMODULE>(mod));
#else
    ::dlclose(mod);
#endif
}

void* resolve_symbol(void* mod, const char* name) noexcept {
    if (!mod) return nullptr;
#ifdef _WIN32
    return reinterpret_cast<void*>(::GetProcAddress(reinterpret_cast<HMODULE>(mod), name));
#else
    return ::dlsym(mod, name);
#endif
}

#ifdef _WIN32
std::filesystem::path get_executable_dir() {
    wchar_t buf[MAX_PATH]{};
    const DWORD n = ::GetModuleFileNameW(nullptr, buf, MAX_PATH);
    if (n == 0 || n >= MAX_PATH) return {};
    return std::filesystem::path(buf).parent_path();
}
#endif

} // namespace

SteamAudioApi::~SteamAudioApi() {
    unload();
}

void SteamAudioApi::unload() noexcept {
    if (m_module) {
        close_shared_lib(m_module);
        m_module = nullptr;
    }
    m_loaded = false;
}

VoidResult SteamAudioApi::load(std::optional<std::filesystem::path> explicit_path) {
    unload();

#ifndef SLW_HAS_STEAM_AUDIO_HEADERS
    (void)explicit_path;
    return make_error(ErrorCode::UnsupportedFeature, "Steam Audio headers were disabled at build time");
#else
    void* mod = nullptr;
    if (explicit_path.has_value()) {
        mod = open_shared_lib(*explicit_path);
        if (!mod) {
            return make_error(ErrorCode::IoError, "Unable to load Steam Audio library '{}'",
                              explicit_path->string());
        }
    } else {
#ifdef _WIN32
        const auto exe_dir = get_executable_dir();
        if (!exe_dir.empty()) {
            const auto local_dll = exe_dir / L"phonon.dll";
            if (std::filesystem::exists(local_dll)) {
                mod = open_shared_lib(local_dll);
            }
        }
        if (!mod) {
            mod = open_shared_lib(L"phonon.dll");
        }
#elif defined(__APPLE__)
        mod = open_shared_lib("libphonon.dylib");
#else
        mod = open_shared_lib("libphonon.so");
#endif
        if (!mod) {
            return make_error(ErrorCode::IoError, "Steam Audio library (phonon.dll) not found");
        }
    }

    auto bind = [&]<typename Fn>(Fn& out, const char* name) -> bool {
        void* sym = resolve_symbol(mod, name);
        if (!sym) {
            log::warn("Steam Audio library missing required symbol '{}'", name);
            return false;
        }
        out = reinterpret_cast<Fn>(sym);
        return true;
    };

    bool ok = true;
    ok &= bind(context_create, "iplContextCreate");
    ok &= bind(context_release, "iplContextRelease");
    ok &= bind(serialized_object_create, "iplSerializedObjectCreate");
    ok &= bind(serialized_object_release, "iplSerializedObjectRelease");
    ok &= bind(serialized_object_get_size, "iplSerializedObjectGetSize");
    ok &= bind(serialized_object_get_data, "iplSerializedObjectGetData");
    ok &= bind(embree_device_create, "iplEmbreeDeviceCreate");
    ok &= bind(embree_device_release, "iplEmbreeDeviceRelease");
    ok &= bind(scene_create, "iplSceneCreate");
    ok &= bind(scene_release, "iplSceneRelease");
    ok &= bind(scene_commit, "iplSceneCommit");
    ok &= bind(static_mesh_create, "iplStaticMeshCreate");
    ok &= bind(static_mesh_release, "iplStaticMeshRelease");
    ok &= bind(static_mesh_add, "iplStaticMeshAdd");
    ok &= bind(static_mesh_remove, "iplStaticMeshRemove");
    ok &= bind(audio_buffer_allocate, "iplAudioBufferAllocate");
    ok &= bind(audio_buffer_free, "iplAudioBufferFree");
    ok &= bind(audio_buffer_interleave, "iplAudioBufferInterleave");
    ok &= bind(audio_buffer_deinterleave, "iplAudioBufferDeinterleave");
    ok &= bind(audio_buffer_mix, "iplAudioBufferMix");
    ok &= bind(hrtf_create, "iplHRTFCreate");
    ok &= bind(hrtf_release, "iplHRTFRelease");
    ok &= bind(binaural_effect_create, "iplBinauralEffectCreate");
    ok &= bind(binaural_effect_release, "iplBinauralEffectRelease");
    ok &= bind(binaural_effect_reset, "iplBinauralEffectReset");
    ok &= bind(binaural_effect_apply, "iplBinauralEffectApply");
    ok &= bind(direct_effect_create, "iplDirectEffectCreate");
    ok &= bind(direct_effect_release, "iplDirectEffectRelease");
    ok &= bind(direct_effect_reset, "iplDirectEffectReset");
    ok &= bind(direct_effect_apply, "iplDirectEffectApply");
    ok &= bind(reflection_effect_create, "iplReflectionEffectCreate");
    ok &= bind(reflection_effect_release, "iplReflectionEffectRelease");
    ok &= bind(reflection_effect_reset, "iplReflectionEffectReset");
    ok &= bind(reflection_effect_apply, "iplReflectionEffectApply");
    ok &= bind(path_effect_create, "iplPathEffectCreate");
    ok &= bind(path_effect_release, "iplPathEffectRelease");
    ok &= bind(path_effect_reset, "iplPathEffectReset");
    ok &= bind(path_effect_apply, "iplPathEffectApply");
    ok &= bind(ambisonics_decode_effect_create, "iplAmbisonicsDecodeEffectCreate");
    ok &= bind(ambisonics_decode_effect_release, "iplAmbisonicsDecodeEffectRelease");
    ok &= bind(ambisonics_decode_effect_reset, "iplAmbisonicsDecodeEffectReset");
    ok &= bind(ambisonics_decode_effect_apply, "iplAmbisonicsDecodeEffectApply");
    ok &= bind(probe_array_create, "iplProbeArrayCreate");
    ok &= bind(probe_array_release, "iplProbeArrayRelease");
    ok &= bind(probe_array_generate_probes, "iplProbeArrayGenerateProbes");
    ok &= bind(probe_array_get_num_probes, "iplProbeArrayGetNumProbes");
    ok &= bind(probe_array_get_probe, "iplProbeArrayGetProbe");
    ok &= bind(probe_batch_create, "iplProbeBatchCreate");
    ok &= bind(probe_batch_release, "iplProbeBatchRelease");
    ok &= bind(probe_batch_load, "iplProbeBatchLoad");
    ok &= bind(probe_batch_save, "iplProbeBatchSave");
    ok &= bind(probe_batch_get_num_probes, "iplProbeBatchGetNumProbes");
    ok &= bind(probe_batch_add_probe, "iplProbeBatchAddProbe");
    ok &= bind(probe_batch_add_probe_array, "iplProbeBatchAddProbeArray");
    ok &= bind(probe_batch_commit, "iplProbeBatchCommit");
    ok &= bind(path_baker_bake, "iplPathBakerBake");
    ok &= bind(path_baker_cancel_bake, "iplPathBakerCancelBake");
    ok &= bind(simulator_create, "iplSimulatorCreate");
    ok &= bind(simulator_release, "iplSimulatorRelease");
    ok &= bind(simulator_set_scene, "iplSimulatorSetScene");
    ok &= bind(simulator_add_probe_batch, "iplSimulatorAddProbeBatch");
    ok &= bind(simulator_remove_probe_batch, "iplSimulatorRemoveProbeBatch");
    ok &= bind(simulator_set_shared_inputs, "iplSimulatorSetSharedInputs");
    ok &= bind(simulator_commit, "iplSimulatorCommit");
    ok &= bind(simulator_run_direct, "iplSimulatorRunDirect");
    ok &= bind(simulator_run_reflections, "iplSimulatorRunReflections");
    ok &= bind(simulator_run_pathing, "iplSimulatorRunPathing");
    ok &= bind(source_create, "iplSourceCreate");
    ok &= bind(source_release, "iplSourceRelease");
    ok &= bind(source_add, "iplSourceAdd");
    ok &= bind(source_remove, "iplSourceRemove");
    ok &= bind(source_set_inputs, "iplSourceSetInputs");
    ok &= bind(source_get_outputs, "iplSourceGetOutputs");

    if (!ok) {
        close_shared_lib(mod);
        return make_error(ErrorCode::InvalidFormat, "Steam Audio library ABI mismatch (missing symbols)");
    }

    m_module = mod;
    m_loaded = true;
    return {};
#endif
}

} // namespace slw::audio
