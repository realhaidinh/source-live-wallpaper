#include "d3d12_device_internal.hpp"

#include <cmath>
#include <format>

namespace slw::rhi::d3d12 {

namespace {

std::string hr_hex(HRESULT hr) {
    return std::format("0x{:08X}", static_cast<uint32_t>(hr));
}

std::wstring ascii_to_wide(std::string_view s) {
    std::wstring w;
    w.reserve(s.size());
    for (char c : s) {
        w.push_back(static_cast<wchar_t>(static_cast<unsigned char>(c)));
    }
    return w;
}

void fill_blend_desc(BlendMode mode, D3D12_RENDER_TARGET_BLEND_DESC& rt) noexcept {
    rt = {};
    rt.RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
    switch (mode) {
    case BlendMode::Opaque:
        rt.BlendEnable = FALSE;
        break;
    case BlendMode::AlphaBlend:
        rt.BlendEnable = TRUE;
        rt.SrcBlend = D3D12_BLEND_SRC_ALPHA;
        rt.DestBlend = D3D12_BLEND_INV_SRC_ALPHA;
        rt.BlendOp = D3D12_BLEND_OP_ADD;
        rt.SrcBlendAlpha = D3D12_BLEND_ONE;
        rt.DestBlendAlpha = D3D12_BLEND_INV_SRC_ALPHA;
        rt.BlendOpAlpha = D3D12_BLEND_OP_ADD;
        break;
    case BlendMode::Additive:
        rt.BlendEnable = TRUE;
        rt.SrcBlend = D3D12_BLEND_SRC_ALPHA;
        rt.DestBlend = D3D12_BLEND_ONE;
        rt.BlendOp = D3D12_BLEND_OP_ADD;
        rt.SrcBlendAlpha = D3D12_BLEND_ONE;
        rt.DestBlendAlpha = D3D12_BLEND_ONE;
        rt.BlendOpAlpha = D3D12_BLEND_OP_ADD;
        break;
    case BlendMode::PremultVolumetric:
        rt.BlendEnable = TRUE;
        rt.SrcBlend = D3D12_BLEND_ONE;
        rt.DestBlend = D3D12_BLEND_SRC_ALPHA;
        rt.BlendOp = D3D12_BLEND_OP_ADD;
        rt.SrcBlendAlpha = D3D12_BLEND_ZERO;
        rt.DestBlendAlpha = D3D12_BLEND_ONE;
        rt.BlendOpAlpha = D3D12_BLEND_OP_ADD;
        break;
    case BlendMode::Modulate2x:
        rt.BlendEnable = TRUE;
        rt.SrcBlend = D3D12_BLEND_DEST_COLOR;
        rt.DestBlend = D3D12_BLEND_SRC_COLOR;
        rt.BlendOp = D3D12_BLEND_OP_ADD;
        rt.SrcBlendAlpha = D3D12_BLEND_ZERO;
        rt.DestBlendAlpha = D3D12_BLEND_ONE;
        rt.BlendOpAlpha = D3D12_BLEND_OP_ADD;
        break;
    case BlendMode::PremultAlpha:
        rt.BlendEnable = TRUE;
        rt.SrcBlend = D3D12_BLEND_ONE;
        rt.DestBlend = D3D12_BLEND_INV_SRC_ALPHA;
        rt.BlendOp = D3D12_BLEND_OP_ADD;
        rt.SrcBlendAlpha = D3D12_BLEND_ONE;
        rt.DestBlendAlpha = D3D12_BLEND_INV_SRC_ALPHA;
        rt.BlendOpAlpha = D3D12_BLEND_OP_ADD;
        break;
    }
}

struct PreparedGraphicsPsoItem {
    std::vector<D3D12_INPUT_ELEMENT_DESC> input_elements;
    std::array<uint32_t, 16u> vertex_strides{};
    uint32_t vertex_binding_mask = 0u;
    D3D12_GRAPHICS_PIPELINE_STATE_DESC pso_desc{};

    void populate(const GraphicsPipelineDesc& desc, ID3D12RootSignature* root_sig) {
        for (const auto& b : desc.vertex_bindings) {
            if (b.binding < 15u) {
                vertex_strides[b.binding] = b.stride;
                vertex_binding_mask |= (1u << b.binding);
            }
        }

        input_elements.reserve(desc.vertex_attributes.size() + 1u);
        for (const auto& a : desc.vertex_attributes) {
            bool per_instance = false;
            for (const auto& b : desc.vertex_bindings) {
                if (b.binding == a.binding) {
                    per_instance = b.per_instance;
                    break;
                }
            }
            D3D12_INPUT_ELEMENT_DESC el{};
            el.SemanticName = a.semantic_name ? a.semantic_name : "TEXCOORD";
            el.SemanticIndex = a.semantic_index;
            el.Format = to_dxgi_vertex_format(a.format);
            el.InputSlot = a.binding;
            el.AlignedByteOffset = a.offset;
            el.InputSlotClass = per_instance ? D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA
                                             : D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA;
            el.InstanceDataStepRate = per_instance ? 1u : 0u;
            input_elements.push_back(el);
        }

        if (!desc.vertex_attributes.empty()) {
            D3D12_INPUT_ELEMENT_DESC bi{};
            bi.SemanticName = "BASEINSTANCE";
            bi.SemanticIndex = 0u;
            bi.Format = DXGI_FORMAT_R32_UINT;
            bi.InputSlot = k_base_instance_vb_slot;
            bi.AlignedByteOffset = 0u;
            bi.InputSlotClass = D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA;
            bi.InstanceDataStepRate = 1u;
            input_elements.push_back(bi);
        }

        pso_desc = {};
        pso_desc.pRootSignature = root_sig;
        pso_desc.VS = { desc.vertex_spirv.data(), desc.vertex_spirv.size() };
        if (!desc.fragment_spirv.empty()) {
            pso_desc.PS = { desc.fragment_spirv.data(), desc.fragment_spirv.size() };
        }

        pso_desc.BlendState.AlphaToCoverageEnable = desc.alpha_to_coverage ? TRUE : FALSE;
        pso_desc.BlendState.IndependentBlendEnable = FALSE;
        fill_blend_desc(desc.blend_mode, pso_desc.BlendState.RenderTarget[0]);
        pso_desc.SampleMask = UINT_MAX;

        pso_desc.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
        pso_desc.RasterizerState.CullMode = to_d3d12_cull_mode(desc.cull_mode);
        pso_desc.RasterizerState.FrontCounterClockwise = desc.front_face_ccw ? TRUE : FALSE;
        pso_desc.RasterizerState.DepthBias =
            desc.depth_bias_enable ? static_cast<INT>(std::lround(desc.depth_bias_constant)) : 0;
        pso_desc.RasterizerState.DepthBiasClamp = 0.0f;
        pso_desc.RasterizerState.SlopeScaledDepthBias = desc.depth_bias_enable ? desc.depth_bias_slope : 0.0f;
        pso_desc.RasterizerState.DepthClipEnable = TRUE;
        pso_desc.RasterizerState.MultisampleEnable = (desc.samples != SampleCount::Count1) ? TRUE : FALSE;
        pso_desc.RasterizerState.AntialiasedLineEnable = FALSE;
        pso_desc.RasterizerState.ForcedSampleCount = 0u;
        pso_desc.RasterizerState.ConservativeRaster = D3D12_CONSERVATIVE_RASTERIZATION_MODE_OFF;

        pso_desc.DepthStencilState.DepthEnable = desc.depth_test_enable ? TRUE : FALSE;
        pso_desc.DepthStencilState.DepthWriteMask =
            desc.depth_write_enable ? D3D12_DEPTH_WRITE_MASK_ALL : D3D12_DEPTH_WRITE_MASK_ZERO;
        pso_desc.DepthStencilState.DepthFunc = to_d3d12_compare_func(desc.depth_compare);
        pso_desc.DepthStencilState.StencilEnable = FALSE;

        pso_desc.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        if (desc.color_format != TextureFormat::Unknown) {
            pso_desc.NumRenderTargets = 1u;
            pso_desc.RTVFormats[0] = to_dxgi_format(desc.color_format);
        } else {
            pso_desc.NumRenderTargets = 0u;
        }
        pso_desc.DSVFormat = to_dxgi_format(desc.depth_format);
        pso_desc.SampleDesc.Count = static_cast<UINT>(desc.samples);
        pso_desc.SampleDesc.Quality = 0u;
    }

    void wire_pointers() noexcept {
        pso_desc.InputLayout.NumElements = static_cast<UINT>(input_elements.size());
        pso_desc.InputLayout.pInputElementDescs = input_elements.empty() ? nullptr : input_elements.data();
    }
};

class D3D12GraphicsPipelineBatch final : public IPipelineBatch {
public:
    struct WorkerTask {
        D3D12GraphicsPipelineBatch* batch = nullptr;
        size_t index = 0u;
    };

    D3D12DeviceContext::Impl* impl = nullptr;
    ThreadPool* pool = nullptr;
    JobPriority priority = JobPriority::Background;
    JobCounter counter{};

    std::vector<PreparedGraphicsPsoItem> items;
    std::vector<ComPtr<ID3D12PipelineState>> raw_psos;
    std::vector<HRESULT> results;
    std::vector<WorkerTask> tasks;

    ~D3D12GraphicsPipelineBatch() override { wait_if_needed(); }

    void wait_if_needed() noexcept {
        if (pool != nullptr && !counter.is_complete()) {
            pool->wait(counter, priority);
        }
    }

    [[nodiscard]] bool is_ready() const noexcept override { return counter.is_complete(); }

    [[nodiscard]] Result<std::vector<PipelineHandle>> finalize() override {
        wait_if_needed();
        for (size_t i = 0; i < results.size(); ++i) {
            if (FAILED(results[i]) || !raw_psos[i]) {
                const HRESULT err = results[i];
                raw_psos.clear();
                return make_error(ErrorCode::RhiError, "CreateGraphicsPipelineState batch[{}] failed ({})", i,
                                  hr_hex(err));
            }
        }

        std::vector<PipelineHandle> out;
        out.reserve(raw_psos.size());
        for (size_t i = 0; i < raw_psos.size(); ++i) {
            uint32_t idx = 0;
            for (; idx < impl->pipelines.size(); ++idx) {
                if (!impl->pipelines[idx].alive) break;
            }
            if (idx == impl->pipelines.size()) impl->pipelines.push_back(PipelineSlot{});
            PipelineSlot& slot = impl->pipelines[idx];
            slot.generation += 1u;
            slot.alive = true;
            slot.bind_point = PipelineBindPoint::Graphics;
            slot.pso = std::move(raw_psos[i]);
            slot.rt_state_object.reset();
            slot.vertex_strides = items[i].vertex_strides;
            slot.vertex_binding_mask = items[i].vertex_binding_mask;
            slot.rt_group_names.clear();
            out.push_back(PipelineHandle{ idx, slot.generation });
        }
        raw_psos.clear();
        return out;
    }
};

} // namespace

Result<std::unique_ptr<IPipelineBatch>>
D3D12DeviceContext::begin_graphics_pipeline_batch(std::span<const GraphicsPipelineDesc> descs, ThreadPool* pool,
                                                  JobPriority priority) {
    if (!m_impl || !m_impl->device) {
        return make_error(ErrorCode::RhiError, "D3D12 device not initialized");
    }

    auto batch = std::make_unique<D3D12GraphicsPipelineBatch>();
    batch->impl = m_impl.get();
    batch->pool = pool;
    batch->priority = priority;
    if (descs.empty()) {
        return std::unique_ptr<IPipelineBatch>(std::move(batch));
    }

    batch->items.resize(descs.size());
    batch->raw_psos.resize(descs.size());
    batch->results.assign(descs.size(), S_OK);

    for (size_t i = 0; i < descs.size(); ++i) {
        const auto& desc = descs[i];
        const bool has_color = (desc.color_format != TextureFormat::Unknown);
        if (desc.vertex_spirv.empty() || (has_color && desc.fragment_spirv.empty())) {
            return make_error(ErrorCode::InvalidFormat,
                              "create_graphics_pipeline requires non-empty VS (and PS when color target is set)");
        }
        batch->items[i].populate(desc, m_impl->shared_root_sig.get());
    }
    for (auto& item : batch->items) {
        item.wire_pointers();
    }

    if (pool != nullptr && descs.size() > 1u) {
        batch->tasks.resize(descs.size());
        batch->counter.increment(static_cast<uint32_t>(descs.size()));
        for (size_t i = 0; i < descs.size(); ++i) {
            batch->tasks[i] = D3D12GraphicsPipelineBatch::WorkerTask{ batch.get(), i };
            Job job{};
            job.fn = [](void* raw) {
                auto* t = static_cast<D3D12GraphicsPipelineBatch::WorkerTask*>(raw);
                auto* b = t->batch;
                const size_t idx = t->index;
                b->results[idx] = b->impl->device->CreateGraphicsPipelineState(&b->items[idx].pso_desc,
                                                                               IID_PPV_ARGS(b->raw_psos[idx].put()));
            };
            job.data = &batch->tasks[i];
            job.counter = &batch->counter;
            pool->submit(job, priority);
        }
    } else {
        for (size_t i = 0; i < descs.size(); ++i) {
            batch->results[i] = m_impl->device->CreateGraphicsPipelineState(&batch->items[i].pso_desc,
                                                                            IID_PPV_ARGS(batch->raw_psos[i].put()));
        }
    }

    return std::unique_ptr<IPipelineBatch>(std::move(batch));
}

Result<std::vector<PipelineHandle>>
D3D12DeviceContext::create_graphics_pipelines(std::span<const GraphicsPipelineDesc> descs, ThreadPool* pool) {
    auto batch_res = begin_graphics_pipeline_batch(descs, pool, JobPriority::High);
    if (!batch_res) return std::unexpected(batch_res.error());
    return (*batch_res)->finalize();
}

Result<PipelineHandle> D3D12DeviceContext::create_graphics_pipeline(const GraphicsPipelineDesc& desc) {
    auto res = create_graphics_pipelines(std::span<const GraphicsPipelineDesc>(&desc, 1u), nullptr);
    if (!res) return std::unexpected(res.error());
    return (*res)[0];
}

Result<PipelineHandle> D3D12DeviceContext::create_compute_pipeline(const ComputePipelineDesc& desc) {
    if (!m_impl || !m_impl->device) {
        return make_error(ErrorCode::RhiError, "D3D12 device not initialized");
    }
    if (desc.compute_spirv.empty()) {
        return make_error(ErrorCode::InvalidFormat, "create_compute_pipeline requires non-empty DXIL");
    }

    D3D12_COMPUTE_PIPELINE_STATE_DESC cd{};
    cd.pRootSignature = m_impl->shared_root_sig.get();
    cd.CS = { desc.compute_spirv.data(), desc.compute_spirv.size() };

    ComPtr<ID3D12PipelineState> pso;
    const HRESULT hr = m_impl->device->CreateComputePipelineState(&cd, IID_PPV_ARGS(pso.put()));
    if (FAILED(hr)) {
        return make_error(ErrorCode::RhiError, "CreateComputePipelineState failed ({})", hr_hex(hr));
    }

    uint32_t idx = 0;
    for (; idx < m_impl->pipelines.size(); ++idx) {
        if (!m_impl->pipelines[idx].alive) break;
    }
    if (idx == m_impl->pipelines.size()) m_impl->pipelines.push_back(PipelineSlot{});
    PipelineSlot& slot = m_impl->pipelines[idx];
    slot.generation += 1u;
    slot.alive = true;
    slot.bind_point = PipelineBindPoint::Compute;
    slot.pso = std::move(pso);
    slot.rt_state_object.reset();
    slot.rt_group_names.clear();
    return PipelineHandle{ idx, slot.generation };
}

Result<PipelineHandle> D3D12DeviceContext::create_ray_tracing_pipeline(const RayTracingPipelineDesc& desc) {
    if (!m_impl || !m_impl->device || !m_impl->supports_ray_tracing) {
        return make_error(ErrorCode::RhiError, "DXR ray tracing pipelines not supported on this device");
    }
    if (desc.library_spirv.empty() || desc.stages.empty() || desc.groups.empty()) {
        return make_error(ErrorCode::InvalidFormat,
                          "create_ray_tracing_pipeline requires non-empty DXIL, stages, and groups");
    }

    std::vector<std::wstring> stage_names;
    stage_names.reserve(desc.stages.size());
    std::vector<D3D12_EXPORT_DESC> exports;
    exports.reserve(desc.stages.size());
    for (const auto& st : desc.stages) {
        stage_names.push_back(ascii_to_wide(st.entry_name));
        D3D12_EXPORT_DESC ex{};
        ex.Name = stage_names.back().c_str();
        ex.ExportToRename = nullptr;
        ex.Flags = D3D12_EXPORT_FLAG_NONE;
        exports.push_back(ex);
    }

    D3D12_DXIL_LIBRARY_DESC lib_desc{};
    lib_desc.DXILLibrary = { desc.library_spirv.data(), desc.library_spirv.size() };
    lib_desc.NumExports = static_cast<UINT>(exports.size());
    lib_desc.pExports = exports.data();

    std::vector<std::wstring> group_names;
    group_names.reserve(desc.groups.size());
    std::vector<D3D12_HIT_GROUP_DESC> hit_groups;
    hit_groups.reserve(desc.groups.size());

    for (size_t i = 0; i < desc.groups.size(); ++i) {
        const auto& g = desc.groups[i];
        if (g.kind == RtShaderGroupKind::General) {
            if (g.general_shader >= stage_names.size()) {
                return make_error(ErrorCode::InvalidFormat, "Invalid general_shader index in RT group {}", i);
            }
            group_names.push_back(stage_names[g.general_shader]);
        } else {
            group_names.push_back(L"HitGroup_" + std::to_wstring(i));
            D3D12_HIT_GROUP_DESC hg{};
            hg.HitGroupExport = group_names.back().c_str();
            hg.Type = D3D12_HIT_GROUP_TYPE_TRIANGLES;
            if (g.closest_hit_shader < stage_names.size()) {
                hg.ClosestHitShaderImport = stage_names[g.closest_hit_shader].c_str();
            }
            if (g.any_hit_shader < stage_names.size()) {
                hg.AnyHitShaderImport = stage_names[g.any_hit_shader].c_str();
            }
            hit_groups.push_back(hg);
        }
    }

    D3D12_RAYTRACING_SHADER_CONFIG shader_cfg{};
    shader_cfg.MaxPayloadSizeInBytes = 64u;
    shader_cfg.MaxAttributeSizeInBytes = 8u; // BuiltInTriangleIntersectionAttributes (float2 barycentrics)

    D3D12_GLOBAL_ROOT_SIGNATURE global_rs{ m_impl->rt_root_sig.get() };

    D3D12_RAYTRACING_PIPELINE_CONFIG pipe_cfg{};
    pipe_cfg.MaxTraceRecursionDepth = std::min(desc.max_pipeline_ray_recursion_depth,
                                               static_cast<uint32_t>(D3D12_RAYTRACING_MAX_DECLARABLE_TRACE_RECURSION_DEPTH));

    std::vector<D3D12_STATE_SUBOBJECT> subobjects;
    subobjects.reserve(4u + hit_groups.size());
    subobjects.push_back({ D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY, &lib_desc });
    for (const auto& hg : hit_groups) {
        subobjects.push_back({ D3D12_STATE_SUBOBJECT_TYPE_HIT_GROUP, &hg });
    }
    subobjects.push_back({ D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_SHADER_CONFIG, &shader_cfg });
    subobjects.push_back({ D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE, &global_rs });
    subobjects.push_back({ D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_PIPELINE_CONFIG, &pipe_cfg });

    D3D12_STATE_OBJECT_DESC so_desc{};
    so_desc.Type = D3D12_STATE_OBJECT_TYPE_RAYTRACING_PIPELINE;
    so_desc.NumSubobjects = static_cast<UINT>(subobjects.size());
    so_desc.pSubobjects = subobjects.data();

    ComPtr<ID3D12StateObject> state_obj;
    const HRESULT hr = m_impl->device->CreateStateObject(&so_desc, IID_PPV_ARGS(state_obj.put()));
    if (FAILED(hr)) {
        return make_error(ErrorCode::RhiError, "CreateStateObject(RayTracing) failed ({})", hr_hex(hr));
    }

    uint32_t idx = 0;
    for (; idx < m_impl->pipelines.size(); ++idx) {
        if (!m_impl->pipelines[idx].alive) break;
    }
    if (idx == m_impl->pipelines.size()) m_impl->pipelines.push_back(PipelineSlot{});
    PipelineSlot& slot = m_impl->pipelines[idx];
    slot.generation += 1u;
    slot.alive = true;
    slot.bind_point = PipelineBindPoint::RayTracing;
    slot.pso.reset();
    slot.rt_state_object = std::move(state_obj);
    slot.rt_group_names = std::move(group_names);
    return PipelineHandle{ idx, slot.generation };
}

VoidResult D3D12DeviceContext::get_ray_tracing_shader_group_handles(PipelineHandle pipeline, uint32_t first_group,
                                                                    uint32_t group_count,
                                                                    std::span<std::byte> out_handles) const {
    if (!m_impl || !m_impl->supports_ray_tracing) {
        return make_error(ErrorCode::RhiError, "DXR ray tracing not supported");
    }
    const PipelineSlot* slot = m_impl->lookup_pipeline(pipeline);
    if (!slot || !slot->rt_state_object || first_group + group_count > slot->rt_group_names.size()) {
        return make_error(ErrorCode::InvalidFormat, "Invalid ray tracing pipeline handle or group range");
    }
    if (out_handles.size() < static_cast<size_t>(group_count) * D3D12_SHADER_IDENTIFIER_SIZE_IN_BYTES) {
        return make_error(ErrorCode::InvalidFormat, "out_handles buffer too small for shader identifiers");
    }

    ComPtr<ID3D12StateObjectProperties> props;
    const HRESULT hr = slot->rt_state_object->QueryInterface(IID_PPV_ARGS(props.put()));
    if (FAILED(hr) || !props) {
        return make_error(ErrorCode::RhiError, "QueryInterface(ID3D12StateObjectProperties) failed ({})", hr_hex(hr));
    }

    for (uint32_t i = 0; i < group_count; ++i) {
        const void* id = props->GetShaderIdentifier(slot->rt_group_names[first_group + i].c_str());
        if (!id) {
            return make_error(ErrorCode::RhiError, "GetShaderIdentifier returned null for group {}", first_group + i);
        }
        std::memcpy(out_handles.data() + static_cast<size_t>(i) * D3D12_SHADER_IDENTIFIER_SIZE_IN_BYTES, id,
                    D3D12_SHADER_IDENTIFIER_SIZE_IN_BYTES);
    }
    return {};
}

void D3D12DeviceContext::destroy_pipeline(PipelineHandle handle) {
    if (!m_impl) return;
    PipelineSlot* slot = m_impl->lookup_pipeline(handle);
    if (!slot) return;
    slot->pso.reset();
    slot->rt_state_object.reset();
    slot->rt_group_names.clear();
    slot->alive = false;
}

} // namespace slw::rhi::d3d12
