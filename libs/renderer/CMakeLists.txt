add_library(slw_renderer STATIC
    src/ddgi_volume.cpp
    src/rt_pipeline.cpp
    src/rt_scene.cpp
    src/world_renderer.cpp
    src/world_renderer_draws.cpp
    src/world_renderer_frame.cpp
    src/world_renderer_particles.cpp
    src/world_renderer_passes.cpp
    src/world_renderer_post.cpp
    src/world_renderer_resources.cpp
    src/world_renderer_scene.cpp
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
