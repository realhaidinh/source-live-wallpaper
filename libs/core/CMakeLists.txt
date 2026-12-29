add_library(slw_core STATIC
    src/log.cpp
    src/crc32.cpp
    src/triangle_bvh.cpp
    src/thread_pool.cpp
    src/toml_impl.cpp
    src/config.cpp
    src/map_override.cpp
)

target_include_directories(slw_core PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

target_link_libraries(slw_core
    PUBLIC
        slw_compiler_options
        glm::glm
    PRIVATE
        slw_no_exceptions
        tomlplusplus::tomlplusplus
)

if(SLW_USE_PCH)
    target_precompile_headers(slw_core PRIVATE ${SLW_PCH_HEADERS})
endif()
