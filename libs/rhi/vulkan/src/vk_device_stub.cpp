#include "slw/rhi/vulkan/vk_device.hpp"

#include <volk.h>

namespace slw::rhi::vk {

VoidResult ProbeVulkanLoader() {
    const VkResult res = volkInitialize();
    if (res != VK_SUCCESS) {
        return MakeError(ErrorCode::RhiError, "volkInitialize failed with VkResult {}", static_cast<int>(res));
    }
    return {};
}

} // namespace slw::rhi::vk
