# Keep Jolt's compiler and ISA options local to this directory.
include(FetchContent)
foreach(option_name IN ITEMS OVERRIDE_CXX_FLAGS ENABLE_ALL_WARNINGS INTERPROCEDURAL_OPTIMIZATION
        USE_STATIC_MSVC_RUNTIME_LIBRARY FLOATING_POINT_EXCEPTIONS_ENABLED ENABLE_INSTALL
        DEBUG_RENDERER_IN_DEBUG_AND_RELEASE PROFILER_IN_DEBUG_AND_RELEASE ENABLE_OBJECT_STREAM
        USE_SSE4_1 USE_SSE4_2 USE_AVX USE_AVX2 USE_LZCNT USE_TZCNT USE_F16C USE_FMADD)
    set(${option_name} OFF)
endforeach()
FetchContent_Declare(jolt
    GIT_REPOSITORY https://github.com/jrouwe/JoltPhysics.git
    GIT_TAG v5.3.0
    GIT_SHALLOW TRUE
    SOURCE_SUBDIR Build
    SYSTEM
)
FetchContent_MakeAvailable(jolt)
set(SLW_JOLT_LICENSE "${jolt_SOURCE_DIR}/LICENSE" PARENT_SCOPE)

add_library(slw_physics STATIC src/world.cpp src/rope.cpp)
target_include_directories(slw_physics PUBLIC include)
target_link_libraries(slw_physics PUBLIC slw_formats PRIVATE slw_no_exceptions Jolt)
