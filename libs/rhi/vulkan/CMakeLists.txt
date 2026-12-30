add_library(slw_rhi_vulkan STATIC
    src/vma_impl.cpp
    src/vk_command_list.cpp
    src/vk_device.cpp
    src/vk_pipelines.cpp
    src/vk_resources.cpp
)

target_include_directories(slw_rhi_vulkan PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

target_link_libraries(slw_rhi_vulkan
    PUBLIC
        slw_rhi_interface
        volk::volk
        Vulkan::Headers
    PRIVATE
        slw_no_exceptions
        GPUOpen::VulkanMemoryAllocator
)

if(SLW_USE_PCH)
    set_source_files_properties(src/vma_impl.cpp PROPERTIES SKIP_PRECOMPILE_HEADERS ON)
    target_precompile_headers(slw_rhi_vulkan PRIVATE ${SLW_PCH_HEADERS})
endif()
