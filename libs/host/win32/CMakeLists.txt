add_library(slw_host_win32 STATIC
    src/tray_watcher.cpp
)
target_include_directories(slw_host_win32 PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(slw_host_win32
    PUBLIC
        slw_core
    PRIVATE
        slw_no_exceptions
        user32
        shell32
)
