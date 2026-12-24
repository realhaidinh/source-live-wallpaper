add_library(slw_rhi_interface INTERFACE)
target_include_directories(slw_rhi_interface INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(slw_rhi_interface INTERFACE slw_core)
