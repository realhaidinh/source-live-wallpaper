add_library(slw_rhi_vulkan STATIC
    src/vma_impl.cpp
    src/vk_device.cpp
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
