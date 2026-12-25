add_library(slw_ecs STATIC
    src/light_style.cpp
)

target_include_directories(slw_ecs PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

target_compile_definitions(slw_ecs PUBLIC
    ENTT_NOEXCEPTION
)

target_link_libraries(slw_ecs
    PUBLIC
        slw_core
        glm::glm
        EnTT::EnTT
    PRIVATE
        slw_compiler_options
        slw_no_exceptions
)
slw_reuse_pch(slw_ecs slw_core)
