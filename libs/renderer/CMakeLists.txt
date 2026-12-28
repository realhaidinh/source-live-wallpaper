add_library(slw_renderer STATIC
    src/rt_pipeline.cpp
    src/rt_scene.cpp
    src/world_renderer.cpp
)
target_include_directories(slw_renderer PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(slw_renderer
    PUBLIC
        slw_core
        slw_ecs
        slw_rhi_vulkan
        slw_scene
    PRIVATE
        slw_no_exceptions
)
slw_reuse_pch(slw_renderer slw_rhi_vulkan)
