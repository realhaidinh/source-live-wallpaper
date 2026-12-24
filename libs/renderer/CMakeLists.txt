add_library(slw_renderer STATIC
    src/renderer_stub.cpp
)
target_include_directories(slw_renderer PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(slw_renderer
    PUBLIC
        slw_rhi_interface
        slw_scene
    PRIVATE
        slw_no_exceptions
)
