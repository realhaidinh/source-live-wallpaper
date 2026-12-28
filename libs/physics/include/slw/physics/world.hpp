#pragma once
#include "slw/formats/entity.hpp"
#include "slw/formats/phy.hpp"
#include <glm/gtc/quaternion.hpp>
#include <memory>

namespace slw::physics {
struct WaterSurface {
    glm::vec3 mins{}, maxs{};
    float water_z = 0;
};
struct Pose {
    uint32_t entity;
    glm::vec3 position;
    glm::quat rotation;
};
struct Output {
    uint32_t entity;
    std::string_view name;
};
// Owned by the simulation thread. No Jolt headers, handles or pointers cross into rendering.
class World {
public:
    World();
    ~World();
    void clear();
    void load(const formats::EntityList& list, const formats::CollisionData& data);
    bool owns(uint32_t entity) const;
    void input(uint32_t entity, std::string_view input, std::string_view parameter = {});
    void sync_parent(const Pose& pose, bool attached);
    bool impact(glm::vec3 origin, glm::vec3 direction, float distance, float magnitude, int flags);
    void rotor_wash(glm::vec3 center, float radius, float strength, float dt);
    std::span<const Pose> step(float dt, std::span<const WaterSurface> water);
    std::vector<Output> take_outputs();

private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
};
} // namespace slw::physics
