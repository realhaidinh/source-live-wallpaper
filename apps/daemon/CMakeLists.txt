add_executable(slw-daemon WIN32
    src/main.cpp
)

add_dependencies(slw-daemon slw_shaders)

target_link_libraries(slw-daemon
    PRIVATE
        slw_compiler_options
        slw_no_exceptions
        slw_core
        slw_vfs
        slw_formats
        slw_scene
        slw_rhi_vulkan
        slw_renderer
        slw_host_win32
        user32
)
