add_executable(slw_tests
    test_core.cpp
    test_vfs.cpp
    test_bsp.cpp
    test_materials.cpp
    test_scene.cpp
    test_sim.cpp
    test_ecs.cpp
    test_ipc.cpp
    test_ani.cpp
    test_nav.cpp
    test_ambient.cpp
    test_audio.cpp
    test_map_override.cpp
)

target_compile_options(slw_tests
    PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/EHsc>
)

target_compile_definitions(slw_tests
    PRIVATE
        MINIZ_NO_ZLIB_COMPATIBLE_NAMES
)

target_link_libraries(slw_tests
    PRIVATE
        slw_compiler_options
        slw_core
        slw_ecs
        slw_vfs
        slw_formats
        slw_scene
        slw_sim
        slw_audio
        slw_ipc
        $<$<BOOL:${WIN32}>:slw_host_win32>
        doctest::doctest
        miniz::miniz
        LibLZMA::LibLZMA
)

add_test(NAME slw_tests COMMAND slw_tests)
