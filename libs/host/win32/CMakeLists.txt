add_library(slw_host_win32 STATIC
    src/audio_mute_watcher.cpp
    src/desktop_host_win32.cpp
    src/desktop_interaction_win32.cpp
    src/tray_watcher.cpp
    src/auto_pause_win32.cpp
)
target_include_directories(slw_host_win32 PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(slw_host_win32
    PUBLIC
        slw_core
    PRIVATE
        slw_no_exceptions
        user32
        shell32
        dwmapi
        wtsapi32
        advapi32
        ole32
        oleaut32
        uuid
)
slw_reuse_pch(slw_host_win32 slw_core)
