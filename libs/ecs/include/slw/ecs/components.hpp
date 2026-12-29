#pragma once

#include <entt/entity/entity.hpp>
#include <glm/gtc/quaternion.hpp>
#include <glm/mat4x4.hpp>
#include <glm/vec3.hpp>

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace slw::ecs {

inline constexpr uint32_t k_invalid_external_id = UINT32_MAX;
inline constexpr uint32_t k_invalid_light_style_pattern = UINT32_MAX;

// Light flags shared between CPU ECS, Scene IR, and HLSL shaders (types.hlsli).
inline constexpr uint32_t k_light_flag_enabled = 1u << 0u;
inline constexpr uint32_t k_light_flag_baked_in_lightmap = 1u << 1u; // Skip in world.hlsl (baked into BSP lightmap)
inline constexpr uint32_t k_light_flag_dynamic = 1u << 2u; // Eligible for dynamic specular glints in water.hlsl
inline constexpr uint32_t k_light_flag_casts_shadow = 1u << 3u;
inline constexpr uint32_t k_light_flag_projected_tex = 1u << 4u;
// Bits 8..15 carry Black Mesa angularFallOff in sixteenths. Zero keeps the standard cone.
[[nodiscard]] constexpr uint32_t spot_falloff_flags(float exponent) noexcept {
    if (!(exponent > 0.0f) || exponent == 1.0f) return 0u;
    const uint32_t scaled = exponent >= 15.9375f ? 255u : static_cast<uint32_t>(exponent * 16.0f + 0.5f);
    return (scaled == 0u ? 1u : scaled) << 8u;
}

inline constexpr uint32_t k_light_shadow_slot_shift = 16u;
inline constexpr uint32_t k_light_shadow_slot_mask = 0xFFu << k_light_shadow_slot_shift;
inline constexpr uint32_t k_invalid_shadow_slot = 0xFFu;

[[nodiscard]] constexpr uint32_t pack_light_shadow_slot(uint32_t flags, uint32_t slot) noexcept {
    const uint32_t clamped = (slot < k_invalid_shadow_slot) ? slot : k_invalid_shadow_slot;
    return (flags & ~k_light_shadow_slot_mask) | (clamped << k_light_shadow_slot_shift);
}

[[nodiscard]] constexpr uint32_t unpack_light_shadow_slot(uint32_t flags) noexcept {
    return (flags & k_light_shadow_slot_mask) >> k_light_shadow_slot_shift;
}

enum class LightKind : uint8_t {
    Point = 0,
    Spot = 1,
    Directional = 2,
};

// Stable external entity ID matching BSP EntityList::entities index / SimSnapshot keys.
struct EntityId {
    uint32_t value = k_invalid_external_id;
};

struct NameTag {
    std::string class_name;
    std::string target_name;
    std::string parent_name;
};

struct LocalTransform {
    glm::vec3 origin{ 0.0f };
    glm::vec3 angles{ 0.0f }; // Source QAngle: (pitch, yaw, roll) degrees
    glm::quat local_quat{ 1.0f, 0.0f, 0.0f, 0.0f };
    bool use_local_quat = false;
};

struct WorldTransform {
    glm::vec3 pos{ 0.0f };
    glm::vec3 angles{ 0.0f };
    glm::vec3 prev_pos{ 0.0f };
    glm::quat rot{ 1.0f, 0.0f, 0.0f, 0.0f };
    glm::quat prev_rot{ 1.0f, 0.0f, 0.0f, 0.0f };
};

struct ParentLink {
    entt::entity parent = entt::null;
    uint32_t parent_external_id = k_invalid_external_id;
    int32_t parent_attachment = -1; // Index into parent's ParsedSkeleton::attachments (-1 = root origin)
    std::string pending_attachment; // Deferred attachment name if SetParentAttachment fires before set_skeleton_data()
    bool pending_attachment_maintain_offset = false;
    glm::vec3 local_pos_offset{ 0.0f };
    glm::quat local_rot_offset{ 1.0f, 0.0f, 0.0f, 0.0f };
};

struct Visibility {
    bool alive = true;
    bool enabled = true;
    bool visible = true;
    bool render_tracked = false;
    uint32_t body_group = 0;
};

struct LocalBounds {
    glm::vec3 mins{ 0.0f };
    glm::vec3 maxs{ 0.0f };
};

struct LightComponent {
    glm::vec3 linear_color{ 1.0f }; // Normalized or pre-scaled linear HDR RGB
    float intensity = 1.0f;         // Linear HDR brightness scalar
    float radius = 256.0f;          // Finite culling sphere radius (0 for directional)
    float constant_attn = 0.0f;
    float linear_attn = 0.0f;
    float quadratic_attn = 1.0f;
    float stop_dot = 0.0f;          // Inner cone cosine (Spot)
    float stop_dot2 = 0.0f;         // Outer cone cosine (Spot)
    float spot_exponent = 1.0f;
    uint32_t flags = k_light_flag_enabled;
    LightKind kind = LightKind::Point;
    bool on = true;
};
static_assert(sizeof(LightComponent) == 52u);

// Cache-friendly external entity ID -> entt::entity lookup table.
// Uses a flat direct-indexed vector for dense BSP entity IDs (< k_dense_limit)
// and a small sparse map only for high dynamic/stress IDs.
class EntityHandleTable {
public:
    static constexpr uint32_t k_dense_limit = 65536u;

    void clear() noexcept {
        m_dense.clear();
        m_sparse.clear();
    }

    void reserve_dense(size_t count) {
        if (count > k_dense_limit) count = k_dense_limit;
        if (m_dense.capacity() < count) m_dense.reserve(count);
    }

    [[nodiscard]] entt::entity find(uint32_t external_id) const noexcept {
        if (external_id < m_dense.size()) {
            return m_dense[external_id];
        }
        if (m_sparse.empty()) return entt::null;
        const auto it = m_sparse.find(external_id);
        return (it != m_sparse.end()) ? it->second : entt::null;
    }

    void set(uint32_t external_id, entt::entity handle) {
        if (external_id < k_dense_limit) {
            if (external_id >= m_dense.size()) {
                m_dense.resize(static_cast<size_t>(external_id) + 1u, entt::null);
            }
            m_dense[external_id] = handle;
            return;
        }
        m_sparse[external_id] = handle;
    }

    void erase(uint32_t external_id) noexcept {
        if (external_id < m_dense.size()) {
            m_dense[external_id] = entt::null;
            return;
        }
        if (!m_sparse.empty()) {
            m_sparse.erase(external_id);
        }
    }

private:
    std::vector<entt::entity> m_dense;
    std::unordered_map<uint32_t, entt::entity> m_sparse;
};

struct LightStyle {
    int32_t style_index = 0;
    uint32_t custom_pattern_id = k_invalid_light_style_pattern;
    float current_multiplier = 1.0f;
    float prev_effective_intensity = 0.0f;
};
static_assert(sizeof(LightStyle) == 16u);

// Optional motion/flicker component for --stress-lights / --stress-entities benchmarking.
struct StressOrbitComponent {
    glm::vec3 center{ 0.0f };
    float orbit_radius = 128.0f;
    float angular_speed = 0.8f; // rad/sec
    float vertical_amp = 24.0f;
    float phase = 0.0f;
    float base_intensity = 1.0f;
    bool flicker = false;
};

} // namespace slw::ecs
