add_executable(slw-daemon WIN32
    src/main.cpp
    src/daemon_loader.cpp
    src/daemon_render.cpp
)

add_dependencies(slw-daemon slw_shaders)

target_include_directories(slw-daemon
    PRIVATE
        "${SLW_SHADER_OUTPUT_DIR}"
)

target_link_libraries(slw-daemon
    PRIVATE
        slw_compiler_options
        slw_no_exceptions
        slw_core
        slw_vfs
        slw_formats
        slw_scene
        slw_sim
        slw_audio
        slw_ipc
        slw_rhi_vulkan
        slw_rhi_d3d12
        slw_renderer
        slw_host_win32
        user32
        shell32
        psapi
)
slw_reuse_pch(slw-daemon slw_rhi_vulkan)
slw_stage_steam_audio_dll(slw-daemon)
