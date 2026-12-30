add_library(slw_rhi_d3d12 STATIC
    src/d3d12_command_list.cpp
    src/d3d12_device.cpp
    src/d3d12_pipelines.cpp
    src/d3d12_resources.cpp
)

target_include_directories(slw_rhi_d3d12 PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

target_link_libraries(slw_rhi_d3d12
    PUBLIC
        slw_rhi_interface
    PRIVATE
        slw_no_exceptions
        d3d12
        dxgi
        dxguid
)

if(SLW_USE_PCH)
    target_precompile_headers(slw_rhi_d3d12 PRIVATE ${SLW_PCH_HEADERS})
endif()
