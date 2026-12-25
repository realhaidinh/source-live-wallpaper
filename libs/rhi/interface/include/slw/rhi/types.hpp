#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

namespace slw::rhi {

enum class TextureFormat : uint8_t {
    Unknown = 0,
    Rgba8Unorm,
    Rgba8Srgb,
    Bgra8Unorm,
    Bgra8Srgb,
    Rg8Snorm,
    B10G11R11Float,
    Rgba16Float,
    Bc1RgbUnorm,
    Bc1RgbSrgb,
    Bc1RgbaUnorm,
    Bc1RgbaSrgb,
    Bc2Unorm,
    Bc2Srgb,
    Bc3Unorm,
    Bc3Srgb,
    Bc4Unorm,
    Bc5Unorm,
    D32Float,
};

enum BufferUsageFlags : uint32_t {
    kBufferUsageVertex      = 1u << 0u,
    kBufferUsageIndex       = 1u << 1u,
    kBufferUsageUniform     = 1u << 2u,
    kBufferUsageStorage     = 1u << 3u,
    kBufferUsageTransferSrc = 1u << 4u,
    kBufferUsageTransferDst = 1u << 5u,
};

enum TextureUsageFlags : uint32_t {
    kTextureUsageSampled         = 1u << 0u,
    kTextureUsageColorAttachment = 1u << 1u,
    kTextureUsageDepthAttachment = 1u << 2u,
    kTextureUsageTransferDst     = 1u << 3u,
    kTextureUsageTransferSrc     = 1u << 4u,
};

enum class SampleCount : uint8_t {
    Count1 = 1,
    Count4 = 4,
};

enum class CullMode : uint8_t {
    None = 0,
    Back,
    Front,
};

enum class BlendMode : uint8_t {
    Opaque = 0,
    AlphaBlend,
    Additive,
};

enum class DepthCompare : uint8_t {
    Always = 0,
    Less,
    LessEqual,
};

enum class VertexFormat : uint8_t {
    Float1 = 0,
    Float2,
    Float3,
    Float4,
    Uint4,
};

enum class SamplerSlot : uint32_t {
    LinearWrapAniso = 0,
    LinearClamp     = 1,
    PointClamp      = 2,
};

struct BufferDesc {
    uint64_t sizeBytes = 0;
    uint32_t usage = kBufferUsageVertex;
    bool hostVisible = false; // True for dynamic/staging buffers; false for GPU-local
    std::string_view debugName;
};

struct TextureDesc {
    uint32_t width = 1;
    uint32_t height = 1;
    uint32_t mipLevels = 1;
    uint32_t arrayLayers = 1;
    TextureFormat format = TextureFormat::Rgba8Unorm;
    SampleCount samples = SampleCount::Count1;
    uint32_t usage = kTextureUsageSampled | kTextureUsageTransferDst;
    bool registerBindless = true;
    bool isCubemap = false; // When true, arrayLayers must be 6
    std::string_view debugName;
};

struct TextureSubresourceUpload {
    uint32_t mipLevel = 0;
    uint32_t arrayLayer = 0;
    uint32_t width = 1;
    uint32_t height = 1;
    std::span<const std::byte> data;
};

struct VertexAttributeDesc {
    uint32_t location = 0;
    uint32_t binding = 0;
    uint32_t offset = 0;
    VertexFormat format = VertexFormat::Float3;
};

struct VertexBindingDesc {
    uint32_t binding = 0;
    uint32_t stride = 0;
};

struct GraphicsPipelineDesc {
    std::span<const std::byte> vertexSpirv;
    std::span<const std::byte> fragmentSpirv;
    std::vector<VertexBindingDesc> vertexBindings;
    std::vector<VertexAttributeDesc> vertexAttributes;

    TextureFormat colorFormat = TextureFormat::Bgra8Srgb;
    TextureFormat depthFormat = TextureFormat::Unknown; // Unknown = no depth attachment
    SampleCount samples = SampleCount::Count1;

    CullMode cullMode = CullMode::Back;
    bool frontFaceCCW = true;
    bool depthTestEnable = false;
    bool depthWriteEnable = false;
    DepthCompare depthCompare = DepthCompare::LessEqual;
    BlendMode blendMode = BlendMode::Opaque;
    bool alphaToCoverage = false;
    std::string_view debugName;
};

struct ComputePipelineDesc {
    std::span<const std::byte> computeSpirv;
    std::string_view debugName;
};

} // namespace slw::rhi
