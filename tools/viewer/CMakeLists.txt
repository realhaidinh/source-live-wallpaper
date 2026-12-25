add_executable(slw-viewer
    src/main.cpp
)

add_dependencies(slw-viewer slw_shaders)

target_compile_definitions(slw-viewer
    PRIVATE
        SLW_SHADER_DIR="${SLW_SHADER_OUTPUT_DIR}"
)

target_link_libraries(slw-viewer
    PRIVATE
        slw_compiler_options
        slw_no_exceptions
        slw_core
        slw_vfs
        slw_scene
        slw_rhi_vulkan
        slw_renderer
        slw_sim
        slw_audio
        user32
)
