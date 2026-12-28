add_library(slw_formats STATIC
    src/ain.cpp
    src/ani.cpp
    src/audio_scripts.cpp
    src/entity.cpp
    src/bsp.cpp
    src/mdl.cpp
    src/pcf.cpp
    src/phy.cpp
    src/keyvalues.cpp
    src/surface_properties.cpp
    src/vcd.cpp
    src/vmt.cpp
    src/vtf.cpp
)

target_include_directories(slw_formats PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

target_link_libraries(slw_formats
    PUBLIC
        slw_core
        slw_vfs
    PRIVATE
        slw_no_exceptions
)
slw_reuse_pch(slw_formats slw_core)
