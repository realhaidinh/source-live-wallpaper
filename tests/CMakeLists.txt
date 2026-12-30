add_executable(slw_tests
    test_main.cpp
    test_core.cpp
    test_vfs.cpp
    test_bsp.cpp
    test_materials.cpp
    test_scene.cpp
    test_scene_effects.cpp
    test_compact_indices.cpp
    test_sim.cpp
    test_sim_npcs.cpp
    test_physics.cpp
    test_ecs.cpp
    test_ipc.cpp
    test_ani.cpp
    test_nav.cpp
    test_ambient.cpp
    test_audio.cpp
    test_audio_engine.cpp
    test_map_override.cpp
    test_pcf.cpp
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

if(SLW_USE_PCH)
    set_source_files_properties(test_main.cpp PROPERTIES SKIP_PRECOMPILE_HEADERS ON)
    target_precompile_headers(slw_tests PRIVATE ${SLW_PCH_HEADERS} <doctest/doctest.h>)
endif()

add_test(NAME slw_unit_tests COMMAND slw_tests --test-suite-exclude=integration)
set_tests_properties(slw_unit_tests PROPERTIES LABELS "unit")
add_test(NAME slw_integration_tests COMMAND slw_tests --test-suite=integration)
set_tests_properties(slw_integration_tests PROPERTIES LABELS "integration")
slw_stage_steam_audio_dll(slw_tests)

if(WIN32)
    add_executable(slw_rhi_tests
        test_main.cpp
        test_rhi.cpp
        test_rt_scene.cpp
        test_ddgi.cpp
    )
    target_include_directories(slw_rhi_tests
        PRIVATE
            "${CMAKE_SOURCE_DIR}/libs/renderer/src"
    )
    target_compile_options(slw_rhi_tests
        PRIVATE
            $<$<CXX_COMPILER_ID:MSVC>:/EHsc>
    )
    target_link_libraries(slw_rhi_tests
        PRIVATE
            slw_compiler_options
            slw_core
            slw_rhi_interface
            slw_rhi_vulkan
            slw_rhi_d3d12
            slw_renderer
            doctest::doctest
    )
    slw_reuse_pch(slw_rhi_tests slw_tests)
    add_test(NAME slw_rhi_tests COMMAND slw_rhi_tests)
endif()
