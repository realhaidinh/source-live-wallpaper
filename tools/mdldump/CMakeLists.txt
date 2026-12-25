add_executable(slw-mdldump
    src/main.cpp
)

target_link_libraries(slw-mdldump
    PRIVATE
        slw_compiler_options
        slw_no_exceptions
        slw_core
        slw_vfs
        slw_formats
)
slw_reuse_pch(slw-mdldump slw_core)
