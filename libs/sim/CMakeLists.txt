add_library(slw_sim STATIC
    src/entity_io.cpp
    src/nav_graph.cpp
    src/sim_ai.cpp
    src/sim_effects.cpp
    src/sim_pcf.cpp
    src/sim_rope.cpp
    src/sim_world.cpp
    src/sim_world_load.cpp
    src/sim_world_io.cpp
    src/sim_world_systems.cpp
    src/sim_thread.cpp
)

target_include_directories(slw_sim PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

target_link_libraries(slw_sim
    PUBLIC
        slw_core
        slw_ecs
        slw_formats
        slw_physics
    PRIVATE
        slw_no_exceptions
)
slw_reuse_pch(slw_sim slw_core)
