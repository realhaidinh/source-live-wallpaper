#include "vk_device_internal.hpp"

#include <unordered_map>

namespace slw::rhi::vk {

namespace {

void fill_blend_attachment(BlendMode mode, VkPipelineColorBlendAttachmentState& cb_att) noexcept {
    cb_att = {};
    cb_att.colorWriteMask =
        VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    if (mode == BlendMode::AlphaBlend) {
        cb_att.blendEnable = VK_TRUE;
        cb_att.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
        cb_att.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        cb_att.colorBlendOp = VK_BLEND_OP_ADD;
        cb_att.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        cb_att.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        cb_att.alphaBlendOp = VK_BLEND_OP_ADD;
    } else if (mode == BlendMode::Additive) {
        cb_att.blendEnable = VK_TRUE;
        cb_att.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
        cb_att.dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
        cb_att.colorBlendOp = VK_BLEND_OP_ADD;
        cb_att.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        cb_att.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        cb_att.alphaBlendOp = VK_BLEND_OP_ADD;
    } else if (mode == BlendMode::PremultVolumetric) {
        cb_att.blendEnable = VK_TRUE;
        cb_att.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
        cb_att.dstColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
        cb_att.colorBlendOp = VK_BLEND_OP_ADD;
        cb_att.srcAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
        cb_att.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        cb_att.alphaBlendOp = VK_BLEND_OP_ADD;
    } else if (mode == BlendMode::Modulate2x) {
        cb_att.blendEnable = VK_TRUE;
        cb_att.srcColorBlendFactor = VK_BLEND_FACTOR_DST_COLOR;
        cb_att.dstColorBlendFactor = VK_BLEND_FACTOR_SRC_COLOR;
        cb_att.colorBlendOp = VK_BLEND_OP_ADD;
        cb_att.srcAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
        cb_att.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        cb_att.alphaBlendOp = VK_BLEND_OP_ADD;
    } else if (mode == BlendMode::PremultAlpha) {
        cb_att.blendEnable = VK_TRUE;
        cb_att.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
        cb_att.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        cb_att.colorBlendOp = VK_BLEND_OP_ADD;
        cb_att.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        cb_att.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        cb_att.alphaBlendOp = VK_BLEND_OP_ADD;
    }
}

struct ShaderSpanKey {
    const std::byte* data = nullptr;
    size_t size = 0u;
    bool operator==(const ShaderSpanKey&) const noexcept = default;
};

struct ShaderSpanKeyHash {
    size_t operator()(const ShaderSpanKey& k) const noexcept {
        const size_t h1 = std::hash<const void*>{}(k.data);
        const size_t h2 = std::hash<size_t>{}(k.size);
        return h1 ^ (h2 + 0x9e3779b97f4a7c15ull + (h1 << 6u) + (h1 >> 2u));
    }
};

struct PreparedGraphicsPipelineItem {
    VkPipelineShaderStageCreateInfo stages[2]{};
    uint32_t stage_count = 1u;
    std::vector<VkVertexInputBindingDescription> vk_bindings;
    std::vector<VkVertexInputAttributeDescription> vk_attrs;
    VkPipelineVertexInputStateCreateInfo vi{ VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO };
    VkPipelineInputAssemblyStateCreateInfo ia{ VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO };
    VkPipelineViewportStateCreateInfo vp{ VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO };
    VkPipelineRasterizationStateCreateInfo rs{ VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO };
    VkPipelineMultisampleStateCreateInfo ms{ VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO };
    VkPipelineDepthStencilStateCreateInfo ds{ VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO };
    VkPipelineColorBlendAttachmentState cb_att{};
    VkPipelineColorBlendStateCreateInfo cb{ VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO };
    VkDynamicState dyn_states[2] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
    VkPipelineDynamicStateCreateInfo dyn{ VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO };
    VkFormat color_vk_fmt = VK_FORMAT_UNDEFINED;
    VkPipelineRenderingCreateInfo rend_info{ VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO };
    VkGraphicsPipelineCreateInfo gp_info{ VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO };

    void populate(const GraphicsPipelineDesc& desc, VkShaderModule vs_mod, VkShaderModule fs_mod,
                  VkPipelineLayout layout) {
        const bool has_color = (desc.color_format != TextureFormat::Unknown);
        stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        stages[0].module = vs_mod;
        stages[0].pName = "VSMain";
        stage_count = 1u;
        if (fs_mod != VK_NULL_HANDLE) {
            stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
            stages[1].module = fs_mod;
            stages[1].pName = "PSMain";
            stage_count = 2u;
        }

        vk_bindings.reserve(desc.vertex_bindings.size());
        for (const auto& b : desc.vertex_bindings) {
            vk_bindings.push_back(
                { b.binding, b.stride, b.per_instance ? VK_VERTEX_INPUT_RATE_INSTANCE : VK_VERTEX_INPUT_RATE_VERTEX });
        }
        vk_attrs.reserve(desc.vertex_attributes.size());
        for (const auto& a : desc.vertex_attributes) {
            vk_attrs.push_back({ a.location, a.binding, to_vk_vertex_format(a.format), a.offset });
        }

        ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        vp.viewportCount = 1;
        vp.scissorCount = 1;

        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode = to_vk_cull_mode(desc.cull_mode);
        rs.frontFace = desc.front_face_ccw ? VK_FRONT_FACE_COUNTER_CLOCKWISE : VK_FRONT_FACE_CLOCKWISE;
        rs.depthBiasEnable = desc.depth_bias_enable ? VK_TRUE : VK_FALSE;
        rs.depthBiasConstantFactor = desc.depth_bias_constant;
        rs.depthBiasSlopeFactor = desc.depth_bias_slope;
        rs.lineWidth = 1.0f;

        ms.rasterizationSamples = to_vk_samples(desc.samples);
        ms.alphaToCoverageEnable = desc.alpha_to_coverage ? VK_TRUE : VK_FALSE;

        ds.depthTestEnable = desc.depth_test_enable ? VK_TRUE : VK_FALSE;
        ds.depthWriteEnable = desc.depth_write_enable ? VK_TRUE : VK_FALSE;
        ds.depthCompareOp = to_vk_compare_op(desc.depth_compare);

        fill_blend_attachment(desc.blend_mode, cb_att);
        cb.attachmentCount = has_color ? 1u : 0u;

        dyn.dynamicStateCount = 2;

        color_vk_fmt = to_vk_format(desc.color_format);
        rend_info.colorAttachmentCount = (color_vk_fmt != VK_FORMAT_UNDEFINED) ? 1u : 0u;
        rend_info.depthAttachmentFormat = to_vk_format(desc.depth_format);

        gp_info.stageCount = stage_count;
        gp_info.layout = layout;
    }

    // Must be called after the containing vector has finished resizing so self-pointers are stable.
    void wire_pointers() noexcept {
        vi.vertexBindingDescriptionCount = static_cast<uint32_t>(vk_bindings.size());
        vi.pVertexBindingDescriptions = vk_bindings.data();
        vi.vertexAttributeDescriptionCount = static_cast<uint32_t>(vk_attrs.size());
        vi.pVertexAttributeDescriptions = vk_attrs.data();

        cb.pAttachments = (cb.attachmentCount > 0u) ? &cb_att : nullptr;
        dyn.pDynamicStates = dyn_states;
        rend_info.pColorAttachmentFormats = (color_vk_fmt != VK_FORMAT_UNDEFINED) ? &color_vk_fmt : nullptr;

        gp_info.pNext = &rend_info;
        gp_info.pStages = stages;
        gp_info.pVertexInputState = &vi;
        gp_info.pInputAssemblyState = &ia;
        gp_info.pViewportState = &vp;
        gp_info.pRasterizationState = &rs;
        gp_info.pMultisampleState = &ms;
        gp_info.pDepthStencilState = &ds;
        gp_info.pColorBlendState = &cb;
        gp_info.pDynamicState = &dyn;
    }
};

class VkGraphicsPipelineBatch final : public IPipelineBatch {
public:
    struct WorkerTask {
        VkGraphicsPipelineBatch* batch = nullptr;
        size_t index = 0u;
    };

    VkDeviceContext::Impl* impl = nullptr;
    ThreadPool* pool = nullptr;
    JobPriority priority = JobPriority::Background;
    JobCounter counter{};

    std::vector<VkShaderModule> shader_modules;
    std::vector<PreparedGraphicsPipelineItem> items;
    std::vector<VkPipeline> raw_pipelines;
    std::vector<VkResult> results;
    std::vector<WorkerTask> tasks;

    ~VkGraphicsPipelineBatch() override {
        wait_if_needed();
        cleanup_uncommitted();
    }

    void wait_if_needed() noexcept {
        if (pool != nullptr && !counter.is_complete()) {
            pool->wait(counter, priority);
        }
    }

    void cleanup_shader_modules() noexcept {
        if (!impl || impl->device == VK_NULL_HANDLE) {
            shader_modules.clear();
            return;
        }
        for (VkShaderModule mod : shader_modules) {
            if (mod != VK_NULL_HANDLE) {
                vkDestroyShaderModule(impl->device, mod, nullptr);
            }
        }
        shader_modules.clear();
    }

    void cleanup_uncommitted() noexcept {
        if (impl && impl->device != VK_NULL_HANDLE) {
            for (VkPipeline p : raw_pipelines) {
                if (p != VK_NULL_HANDLE) {
                    vkDestroyPipeline(impl->device, p, nullptr);
                }
            }
        }
        raw_pipelines.clear();
        cleanup_shader_modules();
    }

    [[nodiscard]] bool is_ready() const noexcept override { return counter.is_complete(); }

    [[nodiscard]] Result<std::vector<PipelineHandle>> finalize() override {
        wait_if_needed();
        cleanup_shader_modules();

        for (size_t i = 0; i < results.size(); ++i) {
            if (results[i] != VK_SUCCESS || raw_pipelines[i] == VK_NULL_HANDLE) {
                const VkResult err = results[i];
                cleanup_uncommitted();
                return make_error(ErrorCode::RhiError, "vkCreateGraphicsPipelines batch[{}] failed (VkResult {})", i,
                                  static_cast<int>(err));
            }
        }

        std::vector<PipelineHandle> out;
        out.reserve(raw_pipelines.size());
        for (VkPipeline p : raw_pipelines) {
            uint32_t idx = 0;
            for (; idx < impl->pipelines.size(); ++idx) {
                if (!impl->pipelines[idx].alive) break;
            }
            if (idx == impl->pipelines.size()) {
                impl->pipelines.push_back(PipelineSlot{});
            }
            PipelineSlot& slot = impl->pipelines[idx];
            slot.generation += 1u;
            slot.alive = true;
            slot.pipeline = p;
            out.push_back(PipelineHandle{ idx, slot.generation });
        }
        raw_pipelines.clear();
        return out;
    }
};

} // namespace

Result<std::unique_ptr<IPipelineBatch>>
VkDeviceContext::begin_graphics_pipeline_batch(std::span<const GraphicsPipelineDesc> descs, ThreadPool* pool,
                                               JobPriority priority) {
    if (!m_impl || m_impl->device == VK_NULL_HANDLE) {
        return make_error(ErrorCode::RhiError, "Vulkan device not initialized");
    }
    auto batch = std::make_unique<VkGraphicsPipelineBatch>();
    batch->impl = m_impl.get();
    batch->pool = pool;
    batch->priority = priority;

    if (descs.empty()) {
        return std::unique_ptr<IPipelineBatch>(std::move(batch));
    }

    // Deduplicate VkShaderModules across all pipelines in this batch.
    std::unordered_map<ShaderSpanKey, VkShaderModule, ShaderSpanKeyHash> mod_cache;
    mod_cache.reserve(descs.size() * 2u);

    auto get_or_create_module = [&](std::span<const std::byte> spv) -> Result<VkShaderModule> {
        if (spv.empty()) return VK_NULL_HANDLE;
        const ShaderSpanKey key{ spv.data(), spv.size() };
        if (auto it = mod_cache.find(key); it != mod_cache.end()) {
            return it->second;
        }
        VkShaderModuleCreateInfo info{ VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
        info.codeSize = spv.size();
        info.pCode = reinterpret_cast<const uint32_t*>(spv.data());
        VkShaderModule mod = VK_NULL_HANDLE;
        if (vkCreateShaderModule(m_impl->device, &info, nullptr, &mod) != VK_SUCCESS || mod == VK_NULL_HANDLE) {
            return make_error(ErrorCode::RhiError, "vkCreateShaderModule failed");
        }
        mod_cache.emplace(key, mod);
        batch->shader_modules.push_back(mod);
        return mod;
    };

    batch->items.resize(descs.size());
    batch->raw_pipelines.assign(descs.size(), VK_NULL_HANDLE);
    batch->results.assign(descs.size(), VK_SUCCESS);

    for (size_t i = 0; i < descs.size(); ++i) {
        const auto& desc = descs[i];
        const bool has_color = (desc.color_format != TextureFormat::Unknown);
        if (desc.vertex_spirv.empty() || (has_color && desc.fragment_spirv.empty())) {
            return make_error(ErrorCode::InvalidFormat,
                              "create_graphics_pipeline requires non-empty VS (and FS when color target is set)");
        }
        auto vs_res = get_or_create_module(desc.vertex_spirv);
        if (!vs_res) return std::unexpected(vs_res.error());
        auto fs_res = get_or_create_module(desc.fragment_spirv);
        if (!fs_res) return std::unexpected(fs_res.error());

        batch->items[i].populate(desc, *vs_res, *fs_res, m_impl->shared_pipeline_layout);
    }

    for (auto& item : batch->items) {
        item.wire_pointers();
    }

    if (pool != nullptr && descs.size() > 1u) {
        batch->tasks.resize(descs.size());
        batch->counter.increment(static_cast<uint32_t>(descs.size()));
        for (size_t i = 0; i < descs.size(); ++i) {
            batch->tasks[i] = VkGraphicsPipelineBatch::WorkerTask{ batch.get(), i };
            Job job{};
            job.fn = [](void* raw) {
                auto* t = static_cast<VkGraphicsPipelineBatch::WorkerTask*>(raw);
                auto* b = t->batch;
                const size_t idx = t->index;
                b->results[idx] = vkCreateGraphicsPipelines(b->impl->device, b->impl->pipeline_cache, 1u,
                                                            &b->items[idx].gp_info, nullptr, &b->raw_pipelines[idx]);
            };
            job.data = &batch->tasks[i];
            job.counter = &batch->counter;
            pool->submit(job, priority);
        }
    } else {
        std::vector<VkGraphicsPipelineCreateInfo> infos;
        infos.reserve(descs.size());
        for (const auto& item : batch->items) {
            infos.push_back(item.gp_info);
        }
        const VkResult res =
            vkCreateGraphicsPipelines(m_impl->device, m_impl->pipeline_cache, static_cast<uint32_t>(infos.size()),
                                      infos.data(), nullptr, batch->raw_pipelines.data());
        for (auto& r : batch->results) {
            r = res;
        }
    }

    return std::unique_ptr<IPipelineBatch>(std::move(batch));
}

Result<std::vector<PipelineHandle>>
VkDeviceContext::create_graphics_pipelines(std::span<const GraphicsPipelineDesc> descs, ThreadPool* pool) {
    auto batch_res = begin_graphics_pipeline_batch(descs, pool, JobPriority::High);
    if (!batch_res) return std::unexpected(batch_res.error());
    return (*batch_res)->finalize();
}

Result<PipelineHandle> VkDeviceContext::create_graphics_pipeline(const GraphicsPipelineDesc& desc) {
    auto res = create_graphics_pipelines(std::span<const GraphicsPipelineDesc>(&desc, 1u), nullptr);
    if (!res) return std::unexpected(res.error());
    return (*res)[0];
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
