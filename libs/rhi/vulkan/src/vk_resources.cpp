#include "vk_device_internal.hpp"

namespace slw::rhi::vk {

void VkDeviceContext::Impl::release_staging() noexcept {
    if (allocator != VK_NULL_HANDLE && staging_buf != VK_NULL_HANDLE) {
        vmaDestroyBuffer(allocator, staging_buf, staging_alloc);
    }
    staging_buf = VK_NULL_HANDLE;
    staging_alloc = VK_NULL_HANDLE;
    staging_mapped = nullptr;
    staging_size_bytes = 0;
}

bool VkDeviceContext::Impl::ensure_staging_capacity(uint64_t min_bytes) {
    if (staging_buf != VK_NULL_HANDLE && staging_size_bytes >= min_bytes && staging_mapped != nullptr) {
        return true;
    }
    release_staging();
    const uint64_t alloc_bytes = std::max<uint64_t>(min_bytes, 4ull * 1024ull * 1024ull);
    VkBufferCreateInfo stg_info{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
    stg_info.size = alloc_bytes;
    stg_info.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;

    VmaAllocationCreateInfo stg_alloc_info{};
    stg_alloc_info.usage = VMA_MEMORY_USAGE_AUTO;
    stg_alloc_info.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;

    VmaAllocationInfo stg_out{};
    if (vmaCreateBuffer(allocator, &stg_info, &stg_alloc_info, &staging_buf, &staging_alloc, &stg_out) != VK_SUCCESS ||
        stg_out.pMappedData == nullptr) {
        release_staging();
        return false;
    }
    staging_mapped = stg_out.pMappedData;
    staging_size_bytes = alloc_bytes;
    return true;
}

VoidResult VkDeviceContext::Impl::flush_upload_batch() {
    if (upload_batch_cmd == VK_NULL_HANDLE) {
        upload_batch_offset = 0;
        upload_batch_ops = 0;
        return {};
    }

    VkCommandBuffer cmd = upload_batch_cmd;
    const uint64_t flush_bytes = upload_batch_offset;
    upload_batch_cmd = VK_NULL_HANDLE;
    upload_batch_offset = 0;
    upload_batch_ops = 0;

    vkEndCommandBuffer(cmd);

    if (flush_bytes > 0 && staging_alloc != VK_NULL_HANDLE) {
        vmaFlushAllocation(allocator, staging_alloc, 0, flush_bytes);
    }

    vkResetFences(device, 1, &upload_fence);

    VkCommandBufferSubmitInfo cmd_submit{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO };
    cmd_submit.commandBuffer = cmd;

    VkSubmitInfo2 submit_info{ VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
    submit_info.commandBufferInfoCount = 1;
    submit_info.pCommandBufferInfos = &cmd_submit;

    const VkResult res = vkQueueSubmit2(graphics_queue, 1, &submit_info, upload_fence);
    if (res != VK_SUCCESS) {
        vkFreeCommandBuffers(device, upload_cmd_pool, 1, &cmd);
        return make_error(res == VK_ERROR_DEVICE_LOST ? ErrorCode::DeviceLost : ErrorCode::RhiError,
                          "vkQueueSubmit2 (upload batch) failed (VkResult {})", static_cast<int>(res));
    }

    const VkResult wait_res = vkWaitForFences(device, 1, &upload_fence, VK_TRUE, UINT64_MAX);
    vkFreeCommandBuffers(device, upload_cmd_pool, 1, &cmd);
    if (wait_res == VK_ERROR_DEVICE_LOST) {
        return make_error(ErrorCode::DeviceLost, "vkWaitForFences (upload batch) returned VK_ERROR_DEVICE_LOST");
    }
    if (wait_res != VK_SUCCESS) {
        return make_error(ErrorCode::RhiError, "vkWaitForFences (upload batch) failed (VkResult {})",
                          static_cast<int>(wait_res));
    }
    return {};
}

Result<uint64_t> VkDeviceContext::Impl::reserve_upload_batch_space(uint64_t needed_bytes, uint64_t alignment) {
    constexpr uint64_t k_batch_staging_budget = 64ull * 1024ull * 1024ull;
    const uint64_t align_mask = alignment - 1ull;
    uint64_t aligned_off = (upload_batch_offset + align_mask) & ~align_mask;

    if (upload_batch_ops > 0u &&
        (aligned_off + needed_bytes > staging_size_bytes || aligned_off + needed_bytes > k_batch_staging_budget)) {
        if (auto flush_res = flush_upload_batch(); !flush_res) {
            return std::unexpected(flush_res.error());
        }
        aligned_off = 0;
    }

    if (staging_size_bytes < aligned_off + needed_bytes) {
        if (upload_batch_ops > 0u) {
            if (auto flush_res = flush_upload_batch(); !flush_res) {
                return std::unexpected(flush_res.error());
            }
            aligned_off = 0;
        }
        const uint64_t target_cap = std::max(needed_bytes, std::min(k_batch_staging_budget, 32ull * 1024ull * 1024ull));
        if (!ensure_staging_capacity(target_cap)) {
            return make_error(ErrorCode::RhiError, "Failed to allocate batched upload staging buffer ({} bytes)",
                              target_cap);
        }
    }

    if (upload_batch_cmd == VK_NULL_HANDLE) {
        VkCommandBufferAllocateInfo alloc_info{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
        alloc_info.commandPool = upload_cmd_pool;
        alloc_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        alloc_info.commandBufferCount = 1;
        if (vkAllocateCommandBuffers(device, &alloc_info, &upload_batch_cmd) != VK_SUCCESS) {
            upload_batch_cmd = VK_NULL_HANDLE;
            return make_error(ErrorCode::RhiError, "Failed to allocate upload batch command buffer");
        }
        VkCommandBufferBeginInfo begin_info{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(upload_batch_cmd, &begin_info);
    }

    return aligned_off;
}

uint32_t VkDeviceContext::Impl::allocate_bindless_index() {
    if (!free_bindless_indices.empty()) {
        uint32_t idx = free_bindless_indices.back();
        free_bindless_indices.pop_back();
        return idx;
    }
    if (next_bindless_index >= k_max_bindless_textures) {
        return k_invalid_bindless_index;
    }
    return next_bindless_index++;
}

uint32_t VkDeviceContext::Impl::allocate_cubemap_index() {
    if (!free_cubemap_indices.empty()) {
        uint32_t idx = free_cubemap_indices.back();
        free_cubemap_indices.pop_back();
        return idx;
    }
    if (next_cubemap_index >= cubemap_capacity) {
        return k_invalid_bindless_index;
    }
    return next_cubemap_index++;
}

VoidResult VkDeviceContext::readback_texture_bgra8(TextureHandle handle, ImageLayout current_layout_rhi,
                                                   std::vector<uint8_t>& out_bgra8, uint32_t& out_width,
                                                   uint32_t& out_height) {
    const VkImageLayout current_layout = to_vk_image_layout(current_layout_rhi);

    if (!handle.is_valid() || handle.index >= m_impl->textures.size()) {
        return make_error(ErrorCode::InvalidFormat, "readback_texture_bgra8 received invalid texture handle");
    }
    const TextureSlot& slot = m_impl->textures[handle.index];
    if (!slot.alive || slot.generation != handle.generation || slot.image == VK_NULL_HANDLE || slot.width == 0 ||
        slot.height == 0) {
        return make_error(ErrorCode::InvalidFormat, "readback_texture_bgra8 received stale/empty texture handle");
    }
    if (slot.samples != VK_SAMPLE_COUNT_1_BIT) {
        return make_error(ErrorCode::InvalidFormat, "readback_texture_bgra8 requires a 1x sampled texture");
    }
    if ((slot.usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) == 0) {
        return make_error(ErrorCode::InvalidFormat, "readback_texture_bgra8 requires k_texture_usage_transfer_src");
    }

    bool needs_rgba_swizzle = false;
    switch (slot.format) {
    case VK_FORMAT_B8G8R8A8_UNORM:
    case VK_FORMAT_B8G8R8A8_SRGB:
        needs_rgba_swizzle = false;
        break;
    case VK_FORMAT_R8G8B8A8_UNORM:
    case VK_FORMAT_R8G8B8A8_SRGB:
        needs_rgba_swizzle = true;
        break;
    default:
        return make_error(ErrorCode::InvalidFormat,
                          "readback_texture_bgra8 only supports 8-bit BGRA8/RGBA8 formats (got VkFormat {})",
                          static_cast<int>(slot.format));
    }

    VkPipelineStageFlags2 src_stage = VK_PIPELINE_STAGE_2_NONE;
    VkAccessFlags2 src_access = 0;
    switch (current_layout) {
    case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:
        src_stage = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
        src_access = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
        break;
    case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL:
        src_stage = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT;
        src_access = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
        break;
    case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL:
        src_stage = VK_PIPELINE_STAGE_2_COPY_BIT;
        src_access = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        break;
    case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL:
        src_stage = VK_PIPELINE_STAGE_2_COPY_BIT;
        src_access = VK_ACCESS_2_TRANSFER_READ_BIT;
        break;
    case VK_IMAGE_LAYOUT_GENERAL:
        src_stage = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        src_access = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
        break;
    case VK_IMAGE_LAYOUT_PRESENT_SRC_KHR:
        src_stage = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        src_access = 0;
        break;
    default:
        return make_error(ErrorCode::InvalidFormat, "readback_texture_bgra8 does not support layout {}",
                          static_cast<int>(current_layout));
    }

    const uint64_t byte_size = static_cast<uint64_t>(slot.width) * static_cast<uint64_t>(slot.height) * 4ull;

    VkBufferCreateInfo stg_info{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
    stg_info.size = byte_size;
    stg_info.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;

    VmaAllocationCreateInfo stg_alloc_info{};
    stg_alloc_info.usage = VMA_MEMORY_USAGE_AUTO;
    stg_alloc_info.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;

    VkBuffer stg_buf = VK_NULL_HANDLE;
    VmaAllocation stg_alloc = VK_NULL_HANDLE;
    VmaAllocationInfo stg_out{};
    if (vmaCreateBuffer(m_impl->allocator, &stg_info, &stg_alloc_info, &stg_buf, &stg_alloc, &stg_out) != VK_SUCCESS ||
        stg_out.pMappedData == nullptr) {
        if (stg_buf != VK_NULL_HANDLE) vmaDestroyBuffer(m_impl->allocator, stg_buf, stg_alloc);
        return make_error(ErrorCode::RhiError, "Failed to allocate/map readback staging buffer");
    }

    auto copy_res = m_impl->submit_immediate([&](VkCommandBuffer cmd) {
        if (current_layout != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
            cmd_transition_image(cmd, slot.image, VK_IMAGE_ASPECT_COLOR_BIT, current_layout,
                                 VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, src_stage, src_access,
                                 VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
        }

        VkBufferImageCopy region{};
        region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        region.imageSubresource.mipLevel = 0;
        region.imageSubresource.baseArrayLayer = 0;
        region.imageSubresource.layerCount = 1;
        region.imageExtent = { slot.width, slot.height, 1u };

        vkCmdCopyImageToBuffer(cmd, slot.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, stg_buf, 1, &region);

        if (current_layout != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
            cmd_transition_image(cmd, slot.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                 current_layout, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT, src_stage,
                                 src_access);
        }
    });

    if (!copy_res) {
        vmaDestroyBuffer(m_impl->allocator, stg_buf, stg_alloc);
        return copy_res;
    }

    if (vmaInvalidateAllocation(m_impl->allocator, stg_alloc, 0, byte_size) != VK_SUCCESS) {
        vmaDestroyBuffer(m_impl->allocator, stg_buf, stg_alloc);
        return make_error(ErrorCode::RhiError, "vmaInvalidateAllocation failed during texture readback");
    }

    out_bgra8.resize(static_cast<size_t>(byte_size));
    std::memcpy(out_bgra8.data(), stg_out.pMappedData, static_cast<size_t>(byte_size));
    vmaDestroyBuffer(m_impl->allocator, stg_buf, stg_alloc);

    if (needs_rgba_swizzle) {
        for (size_t i = 0; i < out_bgra8.size(); i += 4u) {
            std::swap(out_bgra8[i + 0u], out_bgra8[i + 2u]);
        }
    }

    out_width = slot.width;
    out_height = slot.height;
    return {};
}

Result<BufferHandle> VkDeviceContext::create_buffer(const BufferDesc& desc, std::span<const std::byte> initial_data) {

    if (desc.size_bytes == 0) {
        return make_error(ErrorCode::InvalidFormat, "create_buffer size_bytes cannot be 0");
    }

    VkBufferCreateInfo buf_info{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
    buf_info.size = desc.size_bytes;
    buf_info.usage = to_vk_buffer_usage(desc.usage);
    if (!initial_data.empty() && !desc.host_visible) {
        buf_info.usage |= VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    }

    VmaAllocationCreateInfo alloc_info{};
    alloc_info.usage = VMA_MEMORY_USAGE_AUTO;
    if (desc.host_visible) {
        alloc_info.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
        alloc_info.requiredFlags = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    }

    VkBuffer vk_buf = VK_NULL_HANDLE;
    VmaAllocation vma_alloc = VK_NULL_HANDLE;
    VmaAllocationInfo vma_out{};
    VkResult res = vmaCreateBuffer(m_impl->allocator, &buf_info, &alloc_info, &vk_buf, &vma_alloc, &vma_out);
    if (res != VK_SUCCESS) {
        return make_error(ErrorCode::RhiError, "vmaCreateBuffer failed (VkResult {})", static_cast<int>(res));
    }

    if (!initial_data.empty()) {
        const size_t copy_bytes = std::min<size_t>(initial_data.size(), static_cast<size_t>(desc.size_bytes));
        if (desc.host_visible && vma_out.pMappedData != nullptr) {
            std::memcpy(vma_out.pMappedData, initial_data.data(), copy_bytes);
            vmaFlushAllocation(m_impl->allocator, vma_alloc, 0, copy_bytes);
        } else if (m_impl->upload_batch_active) {
            auto off_res = m_impl->reserve_upload_batch_space(copy_bytes, 16ull);
            if (!off_res) {
                vmaDestroyBuffer(m_impl->allocator, vk_buf, vma_alloc);
                return std::unexpected(off_res.error());
            }
            const uint64_t stg_off = *off_res;
            std::memcpy(static_cast<std::byte*>(m_impl->staging_mapped) + stg_off, initial_data.data(), copy_bytes);

            VkBufferCopy region{};
            region.srcOffset = stg_off;
            region.dstOffset = 0;
            region.size = copy_bytes;
            vkCmdCopyBuffer(m_impl->upload_batch_cmd, m_impl->staging_buf, vk_buf, 1, &region);

            m_impl->upload_batch_offset = stg_off + copy_bytes;
            m_impl->upload_batch_ops += 1u;
        } else {
            // Reuse scratch staging buffer across uploads (trimmed after scene load)
            if (!m_impl->ensure_staging_capacity(copy_bytes)) {
                vmaDestroyBuffer(m_impl->allocator, vk_buf, vma_alloc);
                return make_error(ErrorCode::RhiError, "Failed to allocate staging buffer");
            }
            std::memcpy(m_impl->staging_mapped, initial_data.data(), copy_bytes);
            vmaFlushAllocation(m_impl->allocator, m_impl->staging_alloc, 0, copy_bytes);

            auto up_res = m_impl->submit_immediate([&](VkCommandBuffer cmd) {
                VkBufferCopy region{};
                region.size = copy_bytes;
                vkCmdCopyBuffer(cmd, m_impl->staging_buf, vk_buf, 1, &region);
            });
            if (!up_res) {
                vmaDestroyBuffer(m_impl->allocator, vk_buf, vma_alloc);
                return std::unexpected(up_res.error());
            }
        }
    }

    uint32_t idx = 0;
    for (; idx < m_impl->buffers.size(); ++idx) {
        if (!m_impl->buffers[idx].alive) break;
    }
    if (idx == m_impl->buffers.size()) {
        m_impl->buffers.push_back(BufferSlot{});
    }
    BufferSlot& slot = m_impl->buffers[idx];
    slot.generation += 1u;
    slot.alive = true;
    slot.buffer = vk_buf;
    slot.allocation = vma_alloc;
    slot.size_bytes = desc.size_bytes;
    slot.mapped_ptr = desc.host_visible ? vma_out.pMappedData : nullptr;
    return BufferHandle{ idx, slot.generation };
}

void VkDeviceContext::destroy_buffer(BufferHandle handle) {
    if (!handle.is_valid() || handle.index >= m_impl->buffers.size()) return;
    BufferSlot& slot = m_impl->buffers[handle.index];
    if (!slot.alive || slot.generation != handle.generation) return;
    vmaDestroyBuffer(m_impl->allocator, slot.buffer, slot.allocation);
    slot.buffer = VK_NULL_HANDLE;
    slot.allocation = VK_NULL_HANDLE;
    slot.mapped_ptr = nullptr;
    slot.alive = false;
}

Result<TextureHandle> VkDeviceContext::create_texture(const TextureDesc& desc,
                                                      std::span<const TextureSubresourceUpload> uploads) {

    const VkFormat vk_fmt = to_vk_format(desc.format);
    if (vk_fmt == VK_FORMAT_UNDEFINED) {
        return make_error(ErrorCode::InvalidFormat, "Unsupported TextureFormat in create_texture");
    }

    VkImageCreateInfo img_info{ VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
    if (desc.is_cubemap) {
        if (desc.array_layers != 6u) {
            return make_error(ErrorCode::InvalidFormat, "Cubemap create_texture requires array_layers == 6");
        }
        if (desc.width == 0u || desc.width != desc.height) {
            return make_error(ErrorCode::InvalidFormat,
                              "Cubemap create_texture requires non-zero square dimensions ({}x{})", desc.width,
                              desc.height);
        }
        img_info.flags |= VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
    }
    img_info.format = vk_fmt;
    img_info.mipLevels = std::max(1u, desc.mip_levels);
    if (desc.is_3d) {
        if (desc.is_cubemap) {
            return make_error(ErrorCode::InvalidFormat, "3D texture cannot also be a cubemap");
        }
        img_info.imageType = VK_IMAGE_TYPE_3D;
        img_info.extent = { std::max(1u, desc.width), std::max(1u, desc.height), std::max(1u, desc.depth) };
        img_info.arrayLayers = 1u;
    } else {
        img_info.imageType = VK_IMAGE_TYPE_2D;
        img_info.extent = { std::max(1u, desc.width), std::max(1u, desc.height), 1u };
        img_info.arrayLayers = std::max(1u, desc.array_layers);
    }
    img_info.samples = to_vk_samples(desc.samples);
    img_info.tiling = VK_IMAGE_TILING_OPTIMAL;
    img_info.usage = to_vk_image_usage(desc.usage);
    if (!uploads.empty()) {
        img_info.usage |= VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    }
    img_info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VmaAllocationCreateInfo alloc_info{};
    alloc_info.usage = VMA_MEMORY_USAGE_AUTO;

    VkImage vk_img = VK_NULL_HANDLE;
    VmaAllocation vma_alloc = VK_NULL_HANDLE;
    VkResult res = vmaCreateImage(m_impl->allocator, &img_info, &alloc_info, &vk_img, &vma_alloc, nullptr);
    if (res != VK_SUCCESS) {
        return make_error(ErrorCode::RhiError, "vmaCreateImage failed (VkResult {})", static_cast<int>(res));
    }

    const VkImageAspectFlags aspect =
        is_depth_format(desc.format) ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;

    VkImageViewCreateInfo view_info{ VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
    view_info.image = vk_img;
    if (desc.is_cubemap) {
        view_info.viewType = VK_IMAGE_VIEW_TYPE_CUBE;
    } else if (desc.is_3d) {
        view_info.viewType = VK_IMAGE_VIEW_TYPE_3D;
    } else {
        view_info.viewType = (desc.array_layers > 1) ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
    }
    view_info.format = vk_fmt;
    view_info.subresourceRange = { aspect, 0, img_info.mipLevels, 0, img_info.arrayLayers };

    VkImageView vk_view = VK_NULL_HANDLE;
    if (vkCreateImageView(m_impl->device, &view_info, nullptr, &vk_view) != VK_SUCCESS) {
        vmaDestroyImage(m_impl->allocator, vk_img, vma_alloc);
        return make_error(ErrorCode::RhiError, "vkCreateImageView failed");
    }

    uint32_t bindless_idx = k_invalid_bindless_index;
    if (desc.register_bindless && (desc.usage & k_texture_usage_sampled) != 0u && desc.samples == SampleCount::Count1) {
        if (desc.is_cubemap) {
            bindless_idx = m_impl->allocate_cubemap_index();
            if (bindless_idx == k_invalid_bindless_index) {
                vkDestroyImageView(m_impl->device, vk_view, nullptr);
                vmaDestroyImage(m_impl->allocator, vk_img, vma_alloc);
                return make_error(ErrorCode::RhiError, "Bindless cubemap descriptor array exhausted (max={})",
                                  m_impl->cubemap_capacity);
            }
        } else {
            bindless_idx = m_impl->allocate_bindless_index();
            if (bindless_idx == k_invalid_bindless_index) {
                vkDestroyImageView(m_impl->device, vk_view, nullptr);
                vmaDestroyImage(m_impl->allocator, vk_img, vma_alloc);
                return make_error(ErrorCode::RhiError, "Bindless texture descriptor array exhausted (max={})",
                                  k_max_bindless_textures);
            }
        }
    }

    auto release_bindless_on_fail = [&]() {
        if (bindless_idx != k_invalid_bindless_index) {
            if (desc.is_cubemap) {
                m_impl->free_cubemap_indices.push_back(bindless_idx);
            } else {
                m_impl->free_bindless_indices.push_back(bindless_idx);
            }
        }
    };

    if (!uploads.empty()) {
        uint64_t total_bytes = 0;
        for (const auto& u : uploads) {
            total_bytes = (total_bytes + 15ull) & ~15ull; // 16-byte align each subresource for BC blocks
            total_bytes += u.data.size();
        }

        if (total_bytes > 0) {
            if (m_impl->upload_batch_active) {
                auto off_res = m_impl->reserve_upload_batch_space(total_bytes, 16ull);
                if (!off_res) {
                    release_bindless_on_fail();
                    vkDestroyImageView(m_impl->device, vk_view, nullptr);
                    vmaDestroyImage(m_impl->allocator, vk_img, vma_alloc);
                    return std::unexpected(off_res.error());
                }
                const uint64_t base_off = *off_res;
                std::vector<VkBufferImageCopy> copies;
                copies.reserve(uploads.size());
                uint64_t sub_offset = 0;
                auto* dst_ptr = static_cast<std::byte*>(m_impl->staging_mapped) + base_off;

                for (const auto& u : uploads) {
                    sub_offset = (sub_offset + 15ull) & ~15ull;
                    std::memcpy(dst_ptr + sub_offset, u.data.data(), u.data.size());

                    VkBufferImageCopy c{};
                    c.bufferOffset = base_off + sub_offset;
                    c.imageSubresource.aspectMask = aspect;
                    c.imageSubresource.mipLevel = u.mip_level;
                    c.imageSubresource.baseArrayLayer = u.array_layer;
                    c.imageSubresource.layerCount = 1;
                    c.imageExtent = { std::max(1u, u.width), std::max(1u, u.height), 1u };
                    copies.push_back(c);

                    sub_offset += u.data.size();
                }

                VkCommandBuffer cmd = m_impl->upload_batch_cmd;
                cmd_transition_image(cmd, vk_img, aspect, VK_IMAGE_LAYOUT_UNDEFINED,
                                     VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_NONE, 0,
                                     VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, 0,
                                     img_info.mipLevels, 0, img_info.arrayLayers);

                vkCmdCopyBufferToImage(cmd, m_impl->staging_buf, vk_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                       static_cast<uint32_t>(copies.size()), copies.data());

                cmd_transition_image(cmd, vk_img, aspect, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                     VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COPY_BIT,
                                     VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                                     VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, 0, img_info.mipLevels, 0,
                                     img_info.arrayLayers);

                m_impl->upload_batch_offset = base_off + total_bytes;
                m_impl->upload_batch_ops += 1u;
            } else {
                if (!m_impl->ensure_staging_capacity(total_bytes)) {
                    release_bindless_on_fail();
                    vkDestroyImageView(m_impl->device, vk_view, nullptr);
                    vmaDestroyImage(m_impl->allocator, vk_img, vma_alloc);
                    return make_error(ErrorCode::RhiError, "Failed to allocate texture staging buffer");
                }

                std::vector<VkBufferImageCopy> copies;
                copies.reserve(uploads.size());
                uint64_t offset = 0;
                auto* dst_ptr = static_cast<std::byte*>(m_impl->staging_mapped);

                for (const auto& u : uploads) {
                    offset = (offset + 15ull) & ~15ull;
                    std::memcpy(dst_ptr + offset, u.data.data(), u.data.size());

                    VkBufferImageCopy c{};
                    c.bufferOffset = offset;
                    c.imageSubresource.aspectMask = aspect;
                    c.imageSubresource.mipLevel = u.mip_level;
                    c.imageSubresource.baseArrayLayer = u.array_layer;
                    c.imageSubresource.layerCount = 1;
                    c.imageExtent = { std::max(1u, u.width), std::max(1u, u.height), 1u };
                    copies.push_back(c);

                    offset += u.data.size();
                }
                vmaFlushAllocation(m_impl->allocator, m_impl->staging_alloc, 0, total_bytes);

                auto up_res = m_impl->submit_immediate([&](VkCommandBuffer cmd) {
                    cmd_transition_image(cmd, vk_img, aspect, VK_IMAGE_LAYOUT_UNDEFINED,
                                         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_NONE, 0,
                                         VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, 0,
                                         img_info.mipLevels, 0, img_info.arrayLayers);

                    vkCmdCopyBufferToImage(cmd, m_impl->staging_buf, vk_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                           static_cast<uint32_t>(copies.size()), copies.data());

                    cmd_transition_image(cmd, vk_img, aspect, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COPY_BIT,
                                         VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                                         VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, 0, img_info.mipLevels, 0,
                                         img_info.arrayLayers);
                });
                if (!up_res) {
                    release_bindless_on_fail();
                    vkDestroyImageView(m_impl->device, vk_view, nullptr);
                    vmaDestroyImage(m_impl->allocator, vk_img, vma_alloc);
                    return std::unexpected(up_res.error());
                }
            }
        }
    }

    if (bindless_idx != k_invalid_bindless_index) {
        VkDescriptorImageInfo img_desc{};
        img_desc.imageView = vk_view;
        img_desc.imageLayout = is_depth_format(desc.format) ? VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL
                                                            : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

        VkWriteDescriptorSet write{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
        write.dstSet = m_impl->bindless_set;
        write.dstBinding = desc.is_cubemap ? 3u : 1u;
        write.dstArrayElement = bindless_idx;
        write.descriptorCount = 1;
        write.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        write.pImageInfo = &img_desc;
        vkUpdateDescriptorSets(m_impl->device, 1, &write, 0, nullptr);
    }

    uint32_t idx = 0;
    for (; idx < m_impl->textures.size(); ++idx) {
        if (!m_impl->textures[idx].alive) break;
    }
    if (idx == m_impl->textures.size()) {
        m_impl->textures.push_back(TextureSlot{});
    }
    TextureSlot& slot = m_impl->textures[idx];
    slot.generation += 1u;
    slot.alive = true;
    slot.is_cubemap = desc.is_cubemap;
    slot.is_swapchain = false;
    slot.image = vk_img;
    slot.view = vk_view;
    slot.allocation = vma_alloc;
    slot.format = vk_fmt;
    slot.rhi_format = desc.format;
    slot.usage = img_info.usage;
    slot.samples = img_info.samples;
    slot.width = img_info.extent.width;
    slot.height = img_info.extent.height;
    slot.mip_levels = img_info.mipLevels;
    slot.bindless_index = bindless_idx;
    return TextureHandle{ idx, slot.generation };
}

void VkDeviceContext::destroy_texture(TextureHandle handle) {
    if (!handle.is_valid() || handle.index >= m_impl->textures.size()) return;
    TextureSlot& slot = m_impl->textures[handle.index];
    if (!slot.alive || slot.generation != handle.generation || slot.is_swapchain) return;
    if (slot.bindless_index != k_invalid_bindless_index) {
        if (slot.is_cubemap) {
            m_impl->free_cubemap_indices.push_back(slot.bindless_index);
        } else {
            m_impl->free_bindless_indices.push_back(slot.bindless_index);
        }
        slot.bindless_index = k_invalid_bindless_index;
    }
    slot.is_cubemap = false;
    vkDestroyImageView(m_impl->device, slot.view, nullptr);
    vmaDestroyImage(m_impl->allocator, slot.image, slot.allocation);
    slot.view = VK_NULL_HANDLE;
    slot.image = VK_NULL_HANDLE;
    slot.allocation = VK_NULL_HANDLE;
    slot.alive = false;
}

VkBuffer VkDeviceContext::get_vk_buffer(BufferHandle handle) const noexcept {
    if (!handle.is_valid() || handle.index >= m_impl->buffers.size()) return VK_NULL_HANDLE;
    const auto& s = m_impl->buffers[handle.index];
    return (s.alive && s.generation == handle.generation) ? s.buffer : VK_NULL_HANDLE;
}

void* VkDeviceContext::get_buffer_mapped_ptr(BufferHandle handle) const noexcept {
    if (!handle.is_valid() || handle.index >= m_impl->buffers.size()) return nullptr;
    const auto& s = m_impl->buffers[handle.index];
    return (s.alive && s.generation == handle.generation) ? s.mapped_ptr : nullptr;
}

TextureInfo VkDeviceContext::get_texture_info(TextureHandle handle) const noexcept {
    if (!handle.is_valid() || handle.index >= m_impl->textures.size()) return {};
    const auto& s = m_impl->textures[handle.index];
    if (!s.alive || s.generation != handle.generation) return {};
    return TextureInfo{ s.width, s.height, s.mip_levels, s.rhi_format, s.bindless_index };
}

VkTextureInfo VkDeviceContext::get_vk_texture(TextureHandle handle) const noexcept {
    if (!handle.is_valid() || handle.index >= m_impl->textures.size()) return {};
    const auto& s = m_impl->textures[handle.index];
    if (!s.alive || s.generation != handle.generation) return {};
    return VkTextureInfo{ s.image, s.view, s.format, s.width, s.height, s.mip_levels, s.bindless_index };
}

VkImageView VkDeviceContext::get_vk_texture_view(TextureHandle handle) const noexcept {
    return get_vk_texture(handle).view;
}

uint32_t VkDeviceContext::get_bindless_index(TextureHandle handle) const noexcept {
    return get_vk_texture(handle).bindless_index;
}

VkPipeline VkDeviceContext::get_vk_pipeline(PipelineHandle handle) const noexcept {
    if (!handle.is_valid() || handle.index >= m_impl->pipelines.size()) return VK_NULL_HANDLE;
    const auto& s = m_impl->pipelines[handle.index];
    return (s.alive && s.generation == handle.generation) ? s.pipeline : VK_NULL_HANDLE;
}

VkPipelineLayout VkDeviceContext::shared_pipeline_layout() const noexcept {
    return m_impl->shared_pipeline_layout;
}
VkPipelineLayout VkDeviceContext::rt_pipeline_layout() const noexcept {
    return m_impl->rt_pipeline_layout;
}
VkDescriptorSet VkDeviceContext::bindless_descriptor_set() const noexcept {
    return m_impl->bindless_set;
}

void VkDeviceContext::bind_global_buffer(uint32_t binding, VkDescriptorType type, BufferHandle handle) {
    if (!m_impl || m_impl->device == VK_NULL_HANDLE || m_impl->bindless_set == VK_NULL_HANDLE) return;
    const VkBuffer buf = get_vk_buffer(handle);
    if (buf == VK_NULL_HANDLE) return;

    VkDescriptorBufferInfo buf_info{};
    buf_info.buffer = buf;
    buf_info.offset = 0;
    buf_info.range = VK_WHOLE_SIZE;

    VkWriteDescriptorSet write{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
    write.dstSet = m_impl->bindless_set;
    write.dstBinding = binding;
    write.descriptorCount = 1;
    write.descriptorType = type;
    write.pBufferInfo = &buf_info;
    vkUpdateDescriptorSets(m_impl->device, 1, &write, 0, nullptr);
}

void VkDeviceContext::bind_global_storage_buffer(BufferHandle handle) {
    bind_global_buffer(2u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, handle);
}

void VkDeviceContext::bind_global_uniform_buffer(BufferHandle handle) {
    bind_global_buffer(4u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, handle);
}

void VkDeviceContext::bind_global_exposure_buffer(BufferHandle handle) {
    bind_global_buffer(5u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, handle);
}

void VkDeviceContext::bind_global_water_materials_buffer(BufferHandle handle) {
    bind_global_buffer(6u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, handle);
}

void VkDeviceContext::bind_global_depth_msaa(TextureHandle handle) {
    if (!m_impl || m_impl->device == VK_NULL_HANDLE || m_impl->bindless_set == VK_NULL_HANDLE) return;
    const VkTextureInfo info = get_vk_texture(handle);
    if (info.view == VK_NULL_HANDLE) return;

    VkDescriptorImageInfo img_info{};
    img_info.imageView = info.view;
    img_info.imageLayout = VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL;

    VkWriteDescriptorSet write{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
    write.dstSet = m_impl->bindless_set;
    write.dstBinding = 7;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    write.pImageInfo = &img_info;
    vkUpdateDescriptorSets(m_impl->device, 1, &write, 0, nullptr);
}

VoidResult VkDeviceContext::set_texture_filter(TextureFilter filter) {
    if (!m_impl || m_impl->device == VK_NULL_HANDLE || m_impl->bindless_set == VK_NULL_HANDLE) {
        return make_error(ErrorCode::RhiError, "VkDeviceContext not initialized for set_texture_filter");
    }

    VkSamplerCreateInfo s0{ VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO };
    s0.magFilter = VK_FILTER_LINEAR;
    s0.minFilter = VK_FILTER_LINEAR;
    s0.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    s0.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    s0.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    s0.maxLod = VK_LOD_CLAMP_NONE;

    switch (filter) {
    case TextureFilter::Bilinear:
        s0.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        s0.anisotropyEnable = VK_FALSE;
        s0.maxAnisotropy = 1.0f;
        break;
    case TextureFilter::Trilinear:
        s0.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
        s0.anisotropyEnable = VK_FALSE;
        s0.maxAnisotropy = 1.0f;
        break;
    case TextureFilter::Aniso4x:
        s0.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
        s0.anisotropyEnable = VK_TRUE;
        s0.maxAnisotropy = std::min(4.0f, m_impl->max_sampler_anisotropy);
        break;
    case TextureFilter::Aniso8x:
        s0.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
        s0.anisotropyEnable = VK_TRUE;
        s0.maxAnisotropy = std::min(8.0f, m_impl->max_sampler_anisotropy);
        break;
    case TextureFilter::Aniso16x:
        s0.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
        s0.anisotropyEnable = VK_TRUE;
        s0.maxAnisotropy = std::min(16.0f, m_impl->max_sampler_anisotropy);
        break;
    }

    VkSampler new_sampler = VK_NULL_HANDLE;
    const VkResult res = vkCreateSampler(m_impl->device, &s0, nullptr, &new_sampler);
    if (res != VK_SUCCESS) {
        return make_error(ErrorCode::RhiError, "vkCreateSampler failed in set_texture_filter (VkResult {})",
                          static_cast<int>(res));
    }

    VkDescriptorImageInfo samp_info{};
    samp_info.sampler = new_sampler;
    VkWriteDescriptorSet write{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
    write.dstSet = m_impl->bindless_set;
    write.dstBinding = 0;
    write.dstArrayElement = 0;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
    write.pImageInfo = &samp_info;
    vkUpdateDescriptorSets(m_impl->device, 1, &write, 0, nullptr);

    if (m_impl->samplers[0] != VK_NULL_HANDLE) {
        vkDestroySampler(m_impl->device, m_impl->samplers[0], nullptr);
    }
    m_impl->samplers[0] = new_sampler;
    return {};
}

void VkDeviceContext::bind_global_lights_buffer(BufferHandle handle) {
    bind_global_buffer(8u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, handle);
}

void VkDeviceContext::bind_global_cluster_buffers(BufferHandle aabbs, BufferHandle grid, BufferHandle indices) {
    if (!m_impl || m_impl->device == VK_NULL_HANDLE || m_impl->bindless_set == VK_NULL_HANDLE) return;
    const VkBuffer b_aabbs = get_vk_buffer(aabbs);
    const VkBuffer b_grid = get_vk_buffer(grid);
    const VkBuffer b_indices = get_vk_buffer(indices);
    if (b_aabbs == VK_NULL_HANDLE || b_grid == VK_NULL_HANDLE || b_indices == VK_NULL_HANDLE) return;

    VkDescriptorBufferInfo infos[3]{
        { b_aabbs, 0, VK_WHOLE_SIZE },
        { b_grid, 0, VK_WHOLE_SIZE },
        { b_indices, 0, VK_WHOLE_SIZE },
    };
    VkWriteDescriptorSet writes[3]{};
    for (uint32_t i = 0; i < 3; ++i) {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = m_impl->bindless_set;
        writes[i].dstBinding = 9u + i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &infos[i];
    }
    vkUpdateDescriptorSets(m_impl->device, 3, writes, 0, nullptr);
}

void VkDeviceContext::bind_global_bone_matrices_buffer(BufferHandle handle) {
    bind_global_buffer(12u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, handle);
}

void VkDeviceContext::bind_global_cubemap_probes_buffer(BufferHandle handle) {
    bind_global_buffer(22u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, handle);
}

void VkDeviceContext::bind_global_draw_data_buffers(BufferHandle world_draws, BufferHandle prop_draws) {
    bind_global_buffer(13u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, world_draws);
    bind_global_buffer(14u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, prop_draws);
}

void VkDeviceContext::bind_global_shadow_resources(BufferHandle slots_buf, TextureHandle atlas_tex) {
    if (!m_impl || m_impl->device == VK_NULL_HANDLE || m_impl->bindless_set == VK_NULL_HANDLE) return;
    if (slots_buf.is_valid()) {
        bind_global_buffer(15u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, slots_buf);
    }
    if (atlas_tex.is_valid()) {
        const VkTextureInfo info = get_vk_texture(atlas_tex);
        if (info.view != VK_NULL_HANDLE) {
            VkDescriptorImageInfo img_info{};
            img_info.imageView = info.view;
            img_info.imageLayout = VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL;

            VkWriteDescriptorSet write{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
            write.dstSet = m_impl->bindless_set;
            write.dstBinding = 16u;
            write.descriptorCount = 1;
            write.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
            write.pImageInfo = &img_info;
            vkUpdateDescriptorSets(m_impl->device, 1, &write, 0, nullptr);
        }
    }
}

void VkDeviceContext::bind_global_froxel_textures(TextureHandle scatter_a, TextureHandle scatter_b,
                                                  TextureHandle integrated) {
    if (!m_impl || m_impl->device == VK_NULL_HANDLE || m_impl->bindless_set == VK_NULL_HANDLE) return;

    const VkImageView view_a = scatter_a.is_valid() ? get_vk_texture_view(scatter_a) : VK_NULL_HANDLE;
    const VkImageView view_b = scatter_b.is_valid() ? get_vk_texture_view(scatter_b) : VK_NULL_HANDLE;
    const VkImageView view_int = integrated.is_valid() ? get_vk_texture_view(integrated) : VK_NULL_HANDLE;

    VkDescriptorImageInfo rw_scatter_infos[2]{};
    VkDescriptorImageInfo sampled_scatter_infos[2]{};
    VkDescriptorImageInfo int_rw_info{};
    VkDescriptorImageInfo int_sampled_info{};
    VkWriteDescriptorSet writes[4]{};
    uint32_t write_count = 0;

    if (view_a != VK_NULL_HANDLE && view_b != VK_NULL_HANDLE) {
        rw_scatter_infos[0] = { VK_NULL_HANDLE, view_a, VK_IMAGE_LAYOUT_GENERAL };
        rw_scatter_infos[1] = { VK_NULL_HANDLE, view_b, VK_IMAGE_LAYOUT_GENERAL };
        writes[write_count].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[write_count].dstSet = m_impl->bindless_set;
        writes[write_count].dstBinding = 17u;
        writes[write_count].dstArrayElement = 0u;
        writes[write_count].descriptorCount = 2u;
        writes[write_count].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        writes[write_count].pImageInfo = rw_scatter_infos;
        ++write_count;

        sampled_scatter_infos[0] = { VK_NULL_HANDLE, view_a, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
        sampled_scatter_infos[1] = { VK_NULL_HANDLE, view_b, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
        writes[write_count].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[write_count].dstSet = m_impl->bindless_set;
        writes[write_count].dstBinding = 20u;
        writes[write_count].dstArrayElement = 0u;
        writes[write_count].descriptorCount = 2u;
        writes[write_count].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        writes[write_count].pImageInfo = sampled_scatter_infos;
        ++write_count;
    }

    if (view_int != VK_NULL_HANDLE) {
        int_rw_info = { VK_NULL_HANDLE, view_int, VK_IMAGE_LAYOUT_GENERAL };
        writes[write_count].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[write_count].dstSet = m_impl->bindless_set;
        writes[write_count].dstBinding = 18u;
        writes[write_count].descriptorCount = 1u;
        writes[write_count].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        writes[write_count].pImageInfo = &int_rw_info;
        ++write_count;

        int_sampled_info = { VK_NULL_HANDLE, view_int, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
        writes[write_count].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[write_count].dstSet = m_impl->bindless_set;
        writes[write_count].dstBinding = 19u;
        writes[write_count].descriptorCount = 1u;
        writes[write_count].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        writes[write_count].pImageInfo = &int_sampled_info;
        ++write_count;
    }

    if (write_count > 0) {
        vkUpdateDescriptorSets(m_impl->device, write_count, writes, 0, nullptr);
    }
}

void VkDeviceContext::bind_global_rw_texture_2d(uint32_t slot, TextureHandle handle) {
    if (!m_impl || m_impl->device == VK_NULL_HANDLE || m_impl->bindless_set == VK_NULL_HANDLE) return;
    if (slot >= k_rw_tex2d_slots || !handle.is_valid()) return;
    const VkImageView view = get_vk_texture_view(handle);
    if (view == VK_NULL_HANDLE) return;

    VkDescriptorImageInfo info{};
    info.imageView = view;
    info.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
    VkWriteDescriptorSet write{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
    write.dstSet = m_impl->bindless_set;
    write.dstBinding = 21u;
    write.dstArrayElement = slot;
    write.descriptorCount = 1u;
    write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    write.pImageInfo = &info;
    vkUpdateDescriptorSets(m_impl->device, 1u, &write, 0, nullptr);
}

void VkDeviceContext::bind_global_rw_texture_2d_float(uint32_t slot, TextureHandle handle) {
    if (!m_impl || m_impl->device == VK_NULL_HANDLE || m_impl->bindless_set == VK_NULL_HANDLE) return;
    if (slot >= k_rw_tex2d_float_slots || !handle.is_valid()) return;
    const VkImageView view = get_vk_texture_view(handle);
    if (view == VK_NULL_HANDLE) return;

    VkDescriptorImageInfo info{};
    info.imageView = view;
    info.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
    VkWriteDescriptorSet write{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
    write.dstSet = m_impl->bindless_set;
    write.dstBinding = 23u;
    write.dstArrayElement = slot;
    write.descriptorCount = 1u;
    write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    write.pImageInfo = &info;
    vkUpdateDescriptorSets(m_impl->device, 1u, &write, 0, nullptr);
}

Result<AccelerationStructureHandle> VkDeviceContext::create_acceleration_structure(AccelerationStructureType type,
                                                                                   uint64_t size_bytes,
                                                                                   std::string_view /*debug_name*/) {
    if (!m_impl || (!m_impl->supports_ray_query && !m_impl->supports_ray_tracing) ||
        !vkCreateAccelerationStructureKHR || !vkGetAccelerationStructureDeviceAddressKHR) {
        return make_error(ErrorCode::RhiError, "Ray query / acceleration structures not supported on this device");
    }
    if (size_bytes == 0u) {
        return make_error(ErrorCode::InvalidFormat, "Acceleration structure size_bytes cannot be 0");
    }

    VkBufferCreateInfo buf_info{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
    buf_info.size = size_bytes;
    buf_info.usage = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;

    VmaAllocationCreateInfo alloc_info{};
    alloc_info.usage = VMA_MEMORY_USAGE_AUTO;

    VkBuffer vk_buf = VK_NULL_HANDLE;
    VmaAllocation vma_alloc = VK_NULL_HANDLE;
    VkResult res = vmaCreateBuffer(m_impl->allocator, &buf_info, &alloc_info, &vk_buf, &vma_alloc, nullptr);
    if (res != VK_SUCCESS) {
        return make_error(ErrorCode::RhiError, "vmaCreateBuffer for AS failed (VkResult {})", static_cast<int>(res));
    }

    VkAccelerationStructureCreateInfoKHR as_info{ VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR };
    as_info.buffer = vk_buf;
    as_info.offset = 0;
    as_info.size = size_bytes;
    as_info.type = to_vk_as_type(type);

    VkAccelerationStructureKHR vk_as = VK_NULL_HANDLE;
    res = vkCreateAccelerationStructureKHR(m_impl->device, &as_info, nullptr, &vk_as);
    if (res != VK_SUCCESS) {
        vmaDestroyBuffer(m_impl->allocator, vk_buf, vma_alloc);
        return make_error(ErrorCode::RhiError, "vkCreateAccelerationStructureKHR failed (VkResult {})",
                          static_cast<int>(res));
    }

    VkAccelerationStructureDeviceAddressInfoKHR addr_info{
        VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR
    };
    addr_info.accelerationStructure = vk_as;
    const VkDeviceAddress addr = vkGetAccelerationStructureDeviceAddressKHR(m_impl->device, &addr_info);

    uint32_t idx = 0;
    for (; idx < m_impl->accel_structs.size(); ++idx) {
        if (!m_impl->accel_structs[idx].alive) break;
    }
    if (idx == m_impl->accel_structs.size()) {
        m_impl->accel_structs.push_back(AccelerationStructureSlot{});
    }
    AccelerationStructureSlot& slot = m_impl->accel_structs[idx];
    slot.generation += 1u;
    slot.alive = true;
    slot.accel = vk_as;
    slot.buffer = vk_buf;
    slot.allocation = vma_alloc;
    slot.device_address = addr;
    slot.size_bytes = size_bytes;
    return AccelerationStructureHandle{ idx, slot.generation };
}

void VkDeviceContext::destroy_acceleration_structure(AccelerationStructureHandle handle) {
    if (!m_impl || !handle.is_valid() || handle.index >= m_impl->accel_structs.size()) return;
    AccelerationStructureSlot& slot = m_impl->accel_structs[handle.index];
    if (!slot.alive || slot.generation != handle.generation) return;
    if (slot.accel != VK_NULL_HANDLE && vkDestroyAccelerationStructureKHR) {
        vkDestroyAccelerationStructureKHR(m_impl->device, slot.accel, nullptr);
    }
    if (slot.buffer != VK_NULL_HANDLE) {
        vmaDestroyBuffer(m_impl->allocator, slot.buffer, slot.allocation);
    }
    slot.accel = VK_NULL_HANDLE;
    slot.buffer = VK_NULL_HANDLE;
    slot.allocation = VK_NULL_HANDLE;
    slot.device_address = 0;
    slot.size_bytes = 0;
    slot.alive = false;
}

AccelerationStructureBuildSizes
VkDeviceContext::get_acceleration_structure_build_sizes(const AccelerationStructureBuildDesc& desc,
                                                        std::span<const uint32_t> max_primitive_counts) const noexcept {
    if (!m_impl || m_impl->device == VK_NULL_HANDLE || !vkGetAccelerationStructureBuildSizesKHR ||
        desc.geometries.empty() || desc.geometries.size() != max_primitive_counts.size()) {
        return {};
    }

    constexpr size_t k_stack_cap = 32u;
    std::array<VkAccelerationStructureGeometryKHR, k_stack_cap> geom_stack{};
    std::vector<VkAccelerationStructureGeometryKHR> geom_heap;
    VkAccelerationStructureGeometryKHR* geom_ptr = geom_stack.data();
    if (desc.geometries.size() > k_stack_cap) {
        geom_heap.resize(desc.geometries.size());
        geom_ptr = geom_heap.data();
    }
    for (size_t i = 0; i < desc.geometries.size(); ++i) {
        geom_ptr[i] = to_vk_as_geometry(desc.geometries[i]);
    }

    VkAccelerationStructureBuildGeometryInfoKHR binfo{
        VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR
    };
    binfo.type = to_vk_as_type(desc.type);
    binfo.flags = to_vk_as_build_flags(desc.flags);
    binfo.mode = to_vk_as_build_mode(desc.mode);
    binfo.geometryCount = static_cast<uint32_t>(desc.geometries.size());
    binfo.pGeometries = geom_ptr;

    VkAccelerationStructureBuildSizesInfoKHR sizes{ VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR };
    vkGetAccelerationStructureBuildSizesKHR(m_impl->device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &binfo,
                                            max_primitive_counts.data(), &sizes);

    return AccelerationStructureBuildSizes{
        sizes.accelerationStructureSize,
        sizes.updateScratchSize,
        sizes.buildScratchSize,
    };
}

VkDeviceAddress VkDeviceContext::get_buffer_device_address(BufferHandle handle) const noexcept {
    if (!m_impl || (!m_impl->supports_ray_query && !m_impl->supports_ray_tracing) || m_impl->device == VK_NULL_HANDLE)
        return 0;
    const VkBuffer buf = get_vk_buffer(handle);
    if (buf == VK_NULL_HANDLE) return 0;
    VkBufferDeviceAddressInfo info{ VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO };
    info.buffer = buf;
    return vkGetBufferDeviceAddress(m_impl->device, &info);
}

VkAccelerationStructureKHR
VkDeviceContext::get_vk_acceleration_structure(AccelerationStructureHandle handle) const noexcept {
    if (!m_impl || !handle.is_valid() || handle.index >= m_impl->accel_structs.size()) return VK_NULL_HANDLE;
    const AccelerationStructureSlot& slot = m_impl->accel_structs[handle.index];
    if (!slot.alive || slot.generation != handle.generation) return VK_NULL_HANDLE;
    return slot.accel;
}

VkDeviceAddress VkDeviceContext::get_as_device_address(AccelerationStructureHandle handle) const noexcept {
    if (!m_impl || !handle.is_valid() || handle.index >= m_impl->accel_structs.size()) return 0;
    const AccelerationStructureSlot& slot = m_impl->accel_structs[handle.index];
    if (!slot.alive || slot.generation != handle.generation) return 0;
    return slot.device_address;
}

void VkDeviceContext::bind_global_tlas(uint32_t slot, AccelerationStructureHandle handle) {
    if (!m_impl || (!m_impl->supports_ray_query && !m_impl->supports_ray_tracing) || m_impl->device == VK_NULL_HANDLE ||
        m_impl->bindless_set == VK_NULL_HANDLE) {
        return;
    }
    if (slot >= k_rt_tlas_slots) return;
    const VkAccelerationStructureKHR vk_as = get_vk_acceleration_structure(handle);
    if (vk_as == VK_NULL_HANDLE) return;

    VkWriteDescriptorSetAccelerationStructureKHR as_write{
        VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR
    };
    as_write.accelerationStructureCount = 1;
    as_write.pAccelerationStructures = &vk_as;

    VkWriteDescriptorSet write{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
    write.pNext = &as_write;
    write.dstSet = m_impl->bindless_set;
    write.dstBinding = 24u;
    write.dstArrayElement = slot;
    write.descriptorCount = 1u;
    write.descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
    vkUpdateDescriptorSets(m_impl->device, 1u, &write, 0, nullptr);
}

void VkDeviceContext::bind_global_rt_skin_buffers(BufferHandle src_skinned_vb,
                                                  std::span<const BufferHandle, k_rt_ring_slots> dst_pos_buffers) {
    if (!m_impl || (!m_impl->supports_ray_query && !m_impl->supports_ray_tracing) || m_impl->device == VK_NULL_HANDLE ||
        m_impl->bindless_set == VK_NULL_HANDLE) {
        return;
    }
    VkDescriptorBufferInfo src_info{};
    std::array<VkDescriptorBufferInfo, k_rt_ring_slots> dst_infos{};
    VkWriteDescriptorSet writes[2]{};
    uint32_t write_count = 0;

    if (const VkBuffer src_buf = get_vk_buffer(src_skinned_vb); src_buf != VK_NULL_HANDLE) {
        src_info.buffer = src_buf;
        src_info.offset = 0;
        src_info.range = VK_WHOLE_SIZE;
        writes[write_count].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[write_count].dstSet = m_impl->bindless_set;
        writes[write_count].dstBinding = 25u;
        writes[write_count].descriptorCount = 1u;
        writes[write_count].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[write_count].pBufferInfo = &src_info;
        ++write_count;
    }

    bool all_dst_valid = true;
    for (uint32_t i = 0; i < k_rt_ring_slots; ++i) {
        const VkBuffer b = get_vk_buffer(dst_pos_buffers[i]);
        if (b == VK_NULL_HANDLE) {
            all_dst_valid = false;
            break;
        }
        dst_infos[i] = { b, 0, VK_WHOLE_SIZE };
    }
    if (all_dst_valid) {
        writes[write_count].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[write_count].dstSet = m_impl->bindless_set;
        writes[write_count].dstBinding = 26u;
        writes[write_count].dstArrayElement = 0u;
        writes[write_count].descriptorCount = k_rt_ring_slots;
        writes[write_count].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[write_count].pBufferInfo = dst_infos.data();
        ++write_count;
    }

    if (write_count > 0) {
        vkUpdateDescriptorSets(m_impl->device, write_count, writes, 0, nullptr);
    }
}

void VkDeviceContext::bind_global_rt_scene_buffers(BufferHandle instances_buf, BufferHandle geoms_buf,
                                                   std::span<const BufferHandle, k_rt_geo_buffer_count> geo_buffers) {
    if (!m_impl || (!m_impl->supports_ray_query && !m_impl->supports_ray_tracing) || m_impl->device == VK_NULL_HANDLE ||
        m_impl->bindless_set == VK_NULL_HANDLE) {
        return;
    }

    VkDescriptorBufferInfo inst_info{};
    VkDescriptorBufferInfo geom_info{};
    std::array<VkDescriptorBufferInfo, k_rt_geo_buffer_count> geo_infos{};
    VkWriteDescriptorSet writes[3]{};
    uint32_t write_count = 0;

    VkBuffer fallback_buf = get_vk_buffer(instances_buf);
    if (fallback_buf == VK_NULL_HANDLE) fallback_buf = get_vk_buffer(geoms_buf);
    for (uint32_t i = 0; i < k_rt_geo_buffer_count && fallback_buf == VK_NULL_HANDLE; ++i) {
        fallback_buf = get_vk_buffer(geo_buffers[i]);
    }

    if (const VkBuffer b = get_vk_buffer(instances_buf); b != VK_NULL_HANDLE) {
        inst_info = { b, 0, VK_WHOLE_SIZE };
        writes[write_count].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[write_count].dstSet = m_impl->bindless_set;
        writes[write_count].dstBinding = 27u;
        writes[write_count].descriptorCount = 1u;
        writes[write_count].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[write_count].pBufferInfo = &inst_info;
        ++write_count;
    }
    if (const VkBuffer b = get_vk_buffer(geoms_buf); b != VK_NULL_HANDLE) {
        geom_info = { b, 0, VK_WHOLE_SIZE };
        writes[write_count].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[write_count].dstSet = m_impl->bindless_set;
        writes[write_count].dstBinding = 28u;
        writes[write_count].descriptorCount = 1u;
        writes[write_count].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[write_count].pBufferInfo = &geom_info;
        ++write_count;
    }
    if (fallback_buf != VK_NULL_HANDLE) {
        for (uint32_t i = 0; i < k_rt_geo_buffer_count; ++i) {
            const VkBuffer b = get_vk_buffer(geo_buffers[i]);
            geo_infos[i] = { (b != VK_NULL_HANDLE) ? b : fallback_buf, 0, VK_WHOLE_SIZE };
        }
        writes[write_count].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[write_count].dstSet = m_impl->bindless_set;
        writes[write_count].dstBinding = 29u;
        writes[write_count].dstArrayElement = 0u;
        writes[write_count].descriptorCount = k_rt_geo_buffer_count;
        writes[write_count].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[write_count].pBufferInfo = geo_infos.data();
        ++write_count;
    }

    if (write_count > 0) {
        vkUpdateDescriptorSets(m_impl->device, write_count, writes, 0, nullptr);
    }
}

SampleCount VkDeviceContext::clamp_supported_msaa(SampleCount requested, TextureFormat color_fmt) const noexcept {
    if (!m_impl || m_impl->physical_device == VK_NULL_HANDLE || requested == SampleCount::Count1) {
        return SampleCount::Count1;
    }
    const VkFormat vk_color = to_vk_format(color_fmt);
    if (vk_color == VK_FORMAT_UNDEFINED) return SampleCount::Count1;

    VkImageFormatProperties color_props{};
    VkImageFormatProperties depth_props{};
    if (vkGetPhysicalDeviceImageFormatProperties(m_impl->physical_device, vk_color, VK_IMAGE_TYPE_2D,
                                                 VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, 0,
                                                 &color_props) != VK_SUCCESS) {
        return SampleCount::Count1;
    }
    if (vkGetPhysicalDeviceImageFormatProperties(m_impl->physical_device, VK_FORMAT_D32_SFLOAT, VK_IMAGE_TYPE_2D,
                                                 VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                                                 0, &depth_props) != VK_SUCCESS) {
        return SampleCount::Count1;
    }
    const VkSampleCountFlags supported =
        m_impl->framebuffer_sample_counts & color_props.sampleCounts & depth_props.sampleCounts;

    if (requested == SampleCount::Count4) {
        if ((supported & VK_SAMPLE_COUNT_4_BIT) != 0u) return SampleCount::Count4;
        if ((supported & VK_SAMPLE_COUNT_2_BIT) != 0u) return SampleCount::Count2;
        return SampleCount::Count1;
    }
    if (requested == SampleCount::Count2) {
        if ((supported & VK_SAMPLE_COUNT_2_BIT) != 0u) return SampleCount::Count2;
        return SampleCount::Count1;
    }
    return SampleCount::Count1;
}

void VkDeviceContext::begin_upload_batch() {
    if (!m_impl) return;
    m_impl->upload_batch_active = true;
}

VoidResult VkDeviceContext::end_upload_batch() {
    if (!m_impl) return {};
    m_impl->upload_batch_active = false;
    return m_impl->flush_upload_batch();
}

void VkDeviceContext::trim_upload_staging() {
    if (m_impl) {
        if (m_impl->upload_batch_active || m_impl->upload_batch_cmd != VK_NULL_HANDLE) {
            m_impl->upload_batch_active = false;
            (void)m_impl->flush_upload_batch();
        }
        m_impl->release_staging();
    }
}

} // namespace slw::rhi::vk
