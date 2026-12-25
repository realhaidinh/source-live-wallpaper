add_executable(slw-ui WIN32
    src/main.cpp
)

target_link_libraries(slw-ui
    PRIVATE
        slw_compiler_options
        slw_no_exceptions
        slw_core
        slw_ipc
        imgui::win32_dx11
        user32
        shell32
        d3d11
        dxgi
)
slw_reuse_pch(slw-ui slw_core)
