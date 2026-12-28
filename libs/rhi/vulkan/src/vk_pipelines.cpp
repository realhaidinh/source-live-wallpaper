#include "vk_device_internal.hpp"

namespace slw::rhi::vk {

Result<PipelineHandle> VkDeviceContext::create_graphics_pipeline(const GraphicsPipelineDesc& desc) {
    const bool has_color = (desc.color_format != TextureFormat::Unknown);
    if (desc.vertex_spirv.empty() || (has_color && desc.fragment_spirv.empty())) {
        return make_error(ErrorCode::InvalidFormat,
                          "create_graphics_pipeline requires non-empty VS (and FS when color target is set)");
    }

    auto make_shader_module = [&](std::span<const std::byte> spv) -> VkShaderModule {
        VkShaderModuleCreateInfo info{ VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
        info.codeSize = spv.size();
        info.pCode = reinterpret_cast<const uint32_t*>(spv.data());
        VkShaderModule mod = VK_NULL_HANDLE;
        vkCreateShaderModule(m_impl->device, &info, nullptr, &mod);
        return mod;
    };

    VkShaderModule vs_mod = make_shader_module(desc.vertex_spirv);
    VkShaderModule fs_mod = desc.fragment_spirv.empty() ? VK_NULL_HANDLE : make_shader_module(desc.fragment_spirv);
    if (vs_mod == VK_NULL_HANDLE || (!desc.fragment_spirv.empty() && fs_mod == VK_NULL_HANDLE)) {
        if (vs_mod != VK_NULL_HANDLE) vkDestroyShaderModule(m_impl->device, vs_mod, nullptr);
        if (fs_mod != VK_NULL_HANDLE) vkDestroyShaderModule(m_impl->device, fs_mod, nullptr);
        return make_error(ErrorCode::RhiError, "vkCreateShaderModule failed");
    }

    VkPipelineShaderStageCreateInfo stages[2]{};
    uint32_t stage_count = 1u;
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vs_mod;
    stages[0].pName = "VSMain";
    if (fs_mod != VK_NULL_HANDLE) {
        stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        stages[1].module = fs_mod;
        stages[1].pName = "PSMain";
        stage_count = 2u;
    }

    std::vector<VkVertexInputBindingDescription> vk_bindings;
    vk_bindings.reserve(desc.vertex_bindings.size());
    for (const auto& b : desc.vertex_bindings) {
        vk_bindings.push_back(
            { b.binding, b.stride, b.per_instance ? VK_VERTEX_INPUT_RATE_INSTANCE : VK_VERTEX_INPUT_RATE_VERTEX });
    }

    std::vector<VkVertexInputAttributeDescription> vk_attrs;
    vk_attrs.reserve(desc.vertex_attributes.size());
    for (const auto& a : desc.vertex_attributes) {
        vk_attrs.push_back({ a.location, a.binding, to_vk_vertex_format(a.format), a.offset });
    }

    VkPipelineVertexInputStateCreateInfo vi{ VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO };
    vi.vertexBindingDescriptionCount = static_cast<uint32_t>(vk_bindings.size());
    vi.pVertexBindingDescriptions = vk_bindings.data();
    vi.vertexAttributeDescriptionCount = static_cast<uint32_t>(vk_attrs.size());
    vi.pVertexAttributeDescriptions = vk_attrs.data();

    VkPipelineInputAssemblyStateCreateInfo ia{ VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO };
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    VkPipelineViewportStateCreateInfo vp{ VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO };
    vp.viewportCount = 1;
    vp.scissorCount = 1;

    VkPipelineRasterizationStateCreateInfo rs{ VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO };
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = to_vk_cull_mode(desc.cull_mode);
    rs.frontFace = desc.front_face_ccw ? VK_FRONT_FACE_COUNTER_CLOCKWISE : VK_FRONT_FACE_CLOCKWISE;
    rs.depthBiasEnable = desc.depth_bias_enable ? VK_TRUE : VK_FALSE;
    rs.depthBiasConstantFactor = desc.depth_bias_constant;
    rs.depthBiasSlopeFactor = desc.depth_bias_slope;
    rs.lineWidth = 1.0f;

    VkPipelineMultisampleStateCreateInfo ms{ VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO };
    ms.rasterizationSamples = to_vk_samples(desc.samples);
    ms.alphaToCoverageEnable = desc.alpha_to_coverage ? VK_TRUE : VK_FALSE;

    VkPipelineDepthStencilStateCreateInfo ds{ VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO };
    ds.depthTestEnable = desc.depth_test_enable ? VK_TRUE : VK_FALSE;
    ds.depthWriteEnable = desc.depth_write_enable ? VK_TRUE : VK_FALSE;
    ds.depthCompareOp = to_vk_compare_op(desc.depth_compare);

    VkPipelineColorBlendAttachmentState cb_att{};
    cb_att.colorWriteMask =
        VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    if (desc.blend_mode == BlendMode::AlphaBlend) {
        cb_att.blendEnable = VK_TRUE;
        cb_att.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
        cb_att.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        cb_att.colorBlendOp = VK_BLEND_OP_ADD;
        cb_att.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        cb_att.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        cb_att.alphaBlendOp = VK_BLEND_OP_ADD;
    } else if (desc.blend_mode == BlendMode::Additive) {
        cb_att.blendEnable = VK_TRUE;
        cb_att.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
        cb_att.dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
        cb_att.colorBlendOp = VK_BLEND_OP_ADD;
        cb_att.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        cb_att.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        cb_att.alphaBlendOp = VK_BLEND_OP_ADD;
    } else if (desc.blend_mode == BlendMode::PremultVolumetric) {
        cb_att.blendEnable = VK_TRUE;
        cb_att.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
        cb_att.dstColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
        cb_att.colorBlendOp = VK_BLEND_OP_ADD;
        cb_att.srcAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
        cb_att.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        cb_att.alphaBlendOp = VK_BLEND_OP_ADD;
    } else if (desc.blend_mode == BlendMode::Modulate2x) {
        cb_att.blendEnable = VK_TRUE;
        cb_att.srcColorBlendFactor = VK_BLEND_FACTOR_DST_COLOR;
        cb_att.dstColorBlendFactor = VK_BLEND_FACTOR_SRC_COLOR;
        cb_att.colorBlendOp = VK_BLEND_OP_ADD;
        cb_att.srcAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
        cb_att.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        cb_att.alphaBlendOp = VK_BLEND_OP_ADD;
    } else if (desc.blend_mode == BlendMode::PremultAlpha) {
        cb_att.blendEnable = VK_TRUE;
        cb_att.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
        cb_att.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        cb_att.colorBlendOp = VK_BLEND_OP_ADD;
        cb_att.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        cb_att.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        cb_att.alphaBlendOp = VK_BLEND_OP_ADD;
    }

    VkPipelineColorBlendStateCreateInfo cb{ VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO };
    cb.attachmentCount = has_color ? 1u : 0u;
    cb.pAttachments = has_color ? &cb_att : nullptr;

    VkDynamicState dyn_states[2] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
    VkPipelineDynamicStateCreateInfo dyn{ VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO };
    dyn.dynamicStateCount = 2;
    dyn.pDynamicStates = dyn_states;

    VkFormat color_vk_fmt = to_vk_format(desc.color_format);
    VkFormat depth_vk_fmt = to_vk_format(desc.depth_format);

    VkPipelineRenderingCreateInfo rend_info{ VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO };
    rend_info.colorAttachmentCount = (color_vk_fmt != VK_FORMAT_UNDEFINED) ? 1u : 0u;
    rend_info.pColorAttachmentFormats = (color_vk_fmt != VK_FORMAT_UNDEFINED) ? &color_vk_fmt : nullptr;
    rend_info.depthAttachmentFormat = depth_vk_fmt;

    VkGraphicsPipelineCreateInfo gp_info{ VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO };
    gp_info.pNext = &rend_info;
    gp_info.stageCount = stage_count;
    gp_info.pStages = stages;
    gp_info.pVertexInputState = &vi;
    gp_info.pInputAssemblyState = &ia;
    gp_info.pViewportState = &vp;
    gp_info.pRasterizationState = &rs;
    gp_info.pMultisampleState = &ms;
    gp_info.pDepthStencilState = &ds;
    gp_info.pColorBlendState = &cb;
    gp_info.pDynamicState = &dyn;
    gp_info.layout = m_impl->shared_pipeline_layout;

    VkPipeline pipeline = VK_NULL_HANDLE;
    VkResult res = vkCreateGraphicsPipelines(m_impl->device, m_impl->pipeline_cache, 1, &gp_info, nullptr, &pipeline);

    vkDestroyShaderModule(m_impl->device, vs_mod, nullptr);
    if (fs_mod != VK_NULL_HANDLE) vkDestroyShaderModule(m_impl->device, fs_mod, nullptr);

    if (res != VK_SUCCESS) {
        return make_error(ErrorCode::RhiError, "vkCreateGraphicsPipelines failed (VkResult {})", static_cast<int>(res));
    }

    uint32_t idx = 0;
    for (; idx < m_impl->pipelines.size(); ++idx) {
        if (!m_impl->pipelines[idx].alive) break;
    }
    if (idx == m_impl->pipelines.size()) {
        m_impl->pipelines.push_back(PipelineSlot{});
    }
    PipelineSlot& slot = m_impl->pipelines[idx];
    slot.generation += 1u;
    slot.alive = true;
    slot.pipeline = pipeline;
    return PipelineHandle{ idx, slot.generation };
}

Result<PipelineHandle> VkDeviceContext::create_compute_pipeline(const ComputePipelineDesc& desc) {
    if (desc.compute_spirv.empty()) {
        return make_error(ErrorCode::InvalidFormat, "create_compute_pipeline requires non-empty SPIR-V");
    }

    VkShaderModuleCreateInfo info{ VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
    info.codeSize = desc.compute_spirv.size();
    info.pCode = reinterpret_cast<const uint32_t*>(desc.compute_spirv.data());
    VkShaderModule cs_mod = VK_NULL_HANDLE;
    if (vkCreateShaderModule(m_impl->device, &info, nullptr, &cs_mod) != VK_SUCCESS || cs_mod == VK_NULL_HANDLE) {
        return make_error(ErrorCode::RhiError, "vkCreateShaderModule (compute) failed");
    }

    VkComputePipelineCreateInfo cp_info{ VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
    cp_info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cp_info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cp_info.stage.module = cs_mod;
    cp_info.stage.pName = "CSMain";
    cp_info.layout = m_impl->shared_pipeline_layout;

    VkPipeline pipeline = VK_NULL_HANDLE;
    const VkResult res =
        vkCreateComputePipelines(m_impl->device, m_impl->pipeline_cache, 1, &cp_info, nullptr, &pipeline);
    vkDestroyShaderModule(m_impl->device, cs_mod, nullptr);
    if (res != VK_SUCCESS) {
        return make_error(ErrorCode::RhiError, "vkCreateComputePipelines failed (VkResult {})", static_cast<int>(res));
    }

    uint32_t idx = 0;
    for (; idx < m_impl->pipelines.size(); ++idx) {
        if (!m_impl->pipelines[idx].alive) break;
    }
    if (idx == m_impl->pipelines.size()) {
        m_impl->pipelines.push_back(PipelineSlot{});
    }
    PipelineSlot& slot = m_impl->pipelines[idx];
    slot.generation += 1u;
    slot.alive = true;
    slot.pipeline = pipeline;
    return PipelineHandle{ idx, slot.generation };
}

Result<PipelineHandle> VkDeviceContext::create_ray_tracing_pipeline(const RayTracingPipelineDesc& desc) {
    if (!m_impl || !m_impl->supports_ray_tracing || !vkCreateRayTracingPipelinesKHR) {
        return make_error(ErrorCode::RhiError, "VK_KHR_ray_tracing_pipeline not supported on this device");
    }
    if (desc.library_spirv.empty() || desc.stages.empty() || desc.groups.empty()) {
        return make_error(ErrorCode::InvalidFormat,
                          "create_ray_tracing_pipeline requires non-empty SPIR-V, stages, and groups");
    }

    VkShaderModuleCreateInfo mod_info{ VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
    mod_info.codeSize = desc.library_spirv.size();
    mod_info.pCode = reinterpret_cast<const uint32_t*>(desc.library_spirv.data());
    VkShaderModule mod = VK_NULL_HANDLE;
    if (vkCreateShaderModule(m_impl->device, &mod_info, nullptr, &mod) != VK_SUCCESS || mod == VK_NULL_HANDLE) {
        return make_error(ErrorCode::RhiError, "vkCreateShaderModule (ray tracing library) failed");
    }

    std::vector<std::string> entry_names;
    entry_names.reserve(desc.stages.size());
    std::vector<VkPipelineShaderStageCreateInfo> vk_stages;
    vk_stages.reserve(desc.stages.size());
    for (const auto& st : desc.stages) {
        entry_names.emplace_back(st.entry_name);
        VkPipelineShaderStageCreateInfo s{ VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO };
        switch (st.kind) {
        case RtShaderStageKind::RayGen:
            s.stage = VK_SHADER_STAGE_RAYGEN_BIT_KHR;
            break;
        case RtShaderStageKind::Miss:
            s.stage = VK_SHADER_STAGE_MISS_BIT_KHR;
            break;
        case RtShaderStageKind::ClosestHit:
            s.stage = VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR;
            break;
        case RtShaderStageKind::AnyHit:
            s.stage = VK_SHADER_STAGE_ANY_HIT_BIT_KHR;
            break;
        }
        s.module = mod;
        s.pName = entry_names.back().c_str();
        vk_stages.push_back(s);
    }

    std::vector<VkRayTracingShaderGroupCreateInfoKHR> vk_groups;
    vk_groups.reserve(desc.groups.size());
    for (const auto& g : desc.groups) {
        VkRayTracingShaderGroupCreateInfoKHR vg{ VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR };
        vg.type = (g.kind == RtShaderGroupKind::General) ? VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR
                                                         : VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR;
        vg.generalShader = (g.general_shader == UINT32_MAX) ? VK_SHADER_UNUSED_KHR : g.general_shader;
        vg.closestHitShader = (g.closest_hit_shader == UINT32_MAX) ? VK_SHADER_UNUSED_KHR : g.closest_hit_shader;
        vg.anyHitShader = (g.any_hit_shader == UINT32_MAX) ? VK_SHADER_UNUSED_KHR : g.any_hit_shader;
        vg.intersectionShader = VK_SHADER_UNUSED_KHR;
        vk_groups.push_back(vg);
    }

    VkRayTracingPipelineCreateInfoKHR rtp_info{ VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR };
    rtp_info.stageCount = static_cast<uint32_t>(vk_stages.size());
    rtp_info.pStages = vk_stages.data();
    rtp_info.groupCount = static_cast<uint32_t>(vk_groups.size());
    rtp_info.pGroups = vk_groups.data();
    rtp_info.maxPipelineRayRecursionDepth =
        std::min(desc.max_pipeline_ray_recursion_depth, m_impl->rt_pipeline_props.max_ray_recursion_depth);
    rtp_info.layout = m_impl->rt_pipeline_layout;

    VkPipeline pipeline = VK_NULL_HANDLE;
    const VkResult res = vkCreateRayTracingPipelinesKHR(m_impl->device, VK_NULL_HANDLE, m_impl->pipeline_cache, 1,
                                                        &rtp_info, nullptr, &pipeline);
    vkDestroyShaderModule(m_impl->device, mod, nullptr);
    if (res != VK_SUCCESS) {
        return make_error(ErrorCode::RhiError, "vkCreateRayTracingPipelinesKHR failed (VkResult {})",
                          static_cast<int>(res));
    }

    uint32_t idx = 0;
    for (; idx < m_impl->pipelines.size(); ++idx) {
        if (!m_impl->pipelines[idx].alive) break;
    }
    if (idx == m_impl->pipelines.size()) {
        m_impl->pipelines.push_back(PipelineSlot{});
    }
    PipelineSlot& slot = m_impl->pipelines[idx];
    slot.generation += 1u;
    slot.alive = true;
    slot.pipeline = pipeline;
    return PipelineHandle{ idx, slot.generation };
}

VoidResult VkDeviceContext::get_ray_tracing_shader_group_handles(PipelineHandle pipeline, uint32_t first_group,
                                                                 uint32_t group_count,
                                                                 std::span<std::byte> out_handles) const {
    if (!m_impl || !m_impl->supports_ray_tracing || !vkGetRayTracingShaderGroupHandlesKHR) {
        return make_error(ErrorCode::RhiError, "VK_KHR_ray_tracing_pipeline not supported on this device");
    }
    const VkPipeline vk_pipe = get_vk_pipeline(pipeline);
    if (vk_pipe == VK_NULL_HANDLE) {
        return make_error(ErrorCode::InvalidFormat, "Invalid ray tracing pipeline handle");
    }
    const VkResult res = vkGetRayTracingShaderGroupHandlesKHR(m_impl->device, vk_pipe, first_group, group_count,
                                                              out_handles.size(), out_handles.data());
    if (res != VK_SUCCESS) {
        return make_error(ErrorCode::RhiError, "vkGetRayTracingShaderGroupHandlesKHR failed (VkResult {})",
                          static_cast<int>(res));
    }
    return {};
}

void VkDeviceContext::destroy_pipeline(PipelineHandle handle) {
    if (!handle.is_valid() || handle.index >= m_impl->pipelines.size()) return;
    PipelineSlot& slot = m_impl->pipelines[handle.index];
    if (!slot.alive || slot.generation != handle.generation) return;
    vkDestroyPipeline(m_impl->device, slot.pipeline, nullptr);
    slot.pipeline = VK_NULL_HANDLE;
    slot.alive = false;
}

} // namespace slw::rhi::vk
