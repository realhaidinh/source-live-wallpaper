add_library(slw_scene STATIC
    src/lightmap_atlas.cpp
    src/roughness_synth.cpp
    src/scene_ir.cpp
    src/scene_builder.cpp
    src/scene_builder_materials.cpp
    src/scene_builder_geometry.cpp
    src/scene_builder_props.cpp
    src/scene_builder_effects.cpp
    src/scene_cache.cpp
    src/skeleton_pose.cpp
)

target_include_directories(slw_scene PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

target_link_libraries(slw_scene
    PUBLIC
        slw_core
        slw_ecs
        slw_formats
        slw_physics
    PRIVATE
        LZ4::lz4
        slw_no_exceptions
)
slw_reuse_pch(slw_scene slw_core)
