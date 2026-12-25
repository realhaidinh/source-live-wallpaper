#include "slw/rhi/vulkan/vk_device.hpp"

#include <volk.h>

namespace slw::rhi::vk {

VoidResult probe_vulkan_loader() {
    const VkResult res = volkInitialize();
    if (res != VK_SUCCESS) {
        return make_error(ErrorCode::RhiError, "volkInitialize failed with VkResult {}", static_cast<int>(res));
    }
    return {};
}

} // namespace slw::rhi::vk
