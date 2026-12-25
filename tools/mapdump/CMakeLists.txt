add_executable(slw-mapdump
    src/main.cpp
)

target_link_libraries(slw-mapdump
    PRIVATE
        slw_compiler_options
        slw_no_exceptions
        slw_core
        slw_vfs
        slw_formats
)
slw_reuse_pch(slw-mapdump slw_core)
