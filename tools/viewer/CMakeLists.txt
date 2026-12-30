add_executable(slw-viewer
    src/main.cpp
    src/viewer_helpers.cpp
)

add_dependencies(slw-viewer slw_shaders)

target_include_directories(slw-viewer
    PRIVATE
        "${SLW_SHADER_OUTPUT_DIR}"
)

target_link_libraries(slw-viewer
    PRIVATE
        slw_compiler_options
        slw_no_exceptions
        slw_core
        slw_vfs
        slw_scene
        slw_rhi_vulkan
        slw_rhi_d3d12
        slw_renderer
        slw_sim
        slw_audio
        user32
)
slw_reuse_pch(slw-viewer slw_rhi_vulkan)
slw_stage_steam_audio_dll(slw-viewer)
