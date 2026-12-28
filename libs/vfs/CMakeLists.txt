add_library(slw_vfs STATIC
    src/lzma.cpp
    src/vpk.cpp
    src/pakfile.cpp
    src/gameinfo.cpp
    src/steam.cpp
    src/vfs.cpp
)

if(WIN32)
    target_sources(slw_vfs PRIVATE src/async_io_win32.cpp)
elseif(UNIX)
    target_sources(slw_vfs PRIVATE src/async_io_posix.cpp)
else()
    target_sources(slw_vfs PRIVATE src/async_io_portable.cpp)
endif()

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
slw_reuse_pch(slw_vfs slw_core)