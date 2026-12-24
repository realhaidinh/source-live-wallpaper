add_library(slw_vfs STATIC
    src/lzma.cpp
    src/vpk.cpp
    src/pakfile.cpp
    src/gameinfo.cpp
    src/steam.cpp
    src/vfs.cpp
)

target_include_directories(slw_vfs PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

target_link_libraries(slw_vfs
    PUBLIC
        slw_core
    PRIVATE
        slw_no_exceptions
        miniz::miniz
        LibLZMA::LibLZMA
        $<$<BOOL:${WIN32}>:advapi32>
)
target_compile_definitions(slw_vfs PRIVATE MINIZ_NO_ZLIB_COMPATIBLE_NAMES)