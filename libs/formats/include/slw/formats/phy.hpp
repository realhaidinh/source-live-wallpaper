#pragma once
#include <cstddef>
#include <cstdint>
#include <glm/vec3.hpp>
#include <span>
#include <vector>
namespace slw::formats {
// All positions are in Source inches. Instances share ranges of convex hulls.
struct Hull {
    uint32_t first, count;
};
struct Solid {
    uint32_t first = 0, count = 0;
    float mass = 0;
};
struct CollisionBody {
    Solid solid;
    uint32_t entity_id = UINT32_MAX;
    glm::vec3 origin{}, angles{};
};
struct CollisionData {
    std::vector<glm::vec3> points;
    std::vector<Hull> hulls;
    std::vector<CollisionBody> bodies;
    std::vector<glm::vec3> triangles;
};
[[nodiscard]] Solid append_model_phy(std::span<const std::byte> data, CollisionData& out);
void append_bsp_phy(std::span<const std::byte> data, CollisionData& out, std::vector<Solid>& models);
} // namespace slw::formats
