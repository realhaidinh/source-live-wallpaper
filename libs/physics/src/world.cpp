#include <Jolt/Jolt.h>

#include <Jolt/Core/Factory.h>
#include <Jolt/Core/JobSystemSingleThreaded.h>
#include <Jolt/Core/TempAllocator.h>
#include <Jolt/Physics/Body/BodyCreationSettings.h>
#include <Jolt/Physics/Collision/CastResult.h>
#include <Jolt/Physics/Collision/RayCast.h>
#include <Jolt/Physics/Collision/Shape/ConvexHullShape.h>
#include <Jolt/Physics/Collision/Shape/MeshShape.h>
#include <Jolt/Physics/Collision/Shape/StaticCompoundShape.h>
#include <Jolt/Physics/Constraints/FixedConstraint.h>
#include <Jolt/Physics/Constraints/HingeConstraint.h>
#include <Jolt/Physics/Constraints/PointConstraint.h>
#include <Jolt/Physics/Constraints/PulleyConstraint.h>
#include <Jolt/Physics/Constraints/SixDOFConstraint.h>
#include <Jolt/Physics/Constraints/SliderConstraint.h>
#include <Jolt/Physics/PhysicsSystem.h>
#include <Jolt/RegisterTypes.h>

#include "slw/core/binary_reader.hpp"
#include "slw/core/log.hpp"
#include "slw/core/math.hpp"
#include "slw/core/string_util.hpp"
#include "slw/physics/world.hpp"
#include <algorithm>
#include <unordered_map>
#include <utility>

namespace slw::physics {
namespace {
constexpr float k_metre = 0.0254f;
constexpr uint32_t k_world = UINT32_MAX;
using namespace JPH;
using Entity = formats::Entity;
Vec3 vec(glm::vec3 p) {
    return { p.x, p.y, p.z };
}
Vec3 point(glm::vec3 p) {
    return vec(p) * k_metre;
}
bool valid(glm::vec3 p) {
    return glm::all(glm::lessThan(glm::abs(p), glm::vec3(200000.f)));
}
float number(const Entity& e, std::string_view key, float fallback = 0) {
    float v = e.find_float(key).value_or(fallback);
    return std::isfinite(v) ? std::clamp(v, -1.e6f, 1.e6f) : fallback;
}
Vec3 axis(const Entity& e, std::string_view key) {
    const auto d = e.find_vec3(key).value_or(e.origin()) - e.origin();
    return valid(d) ? vec(d).NormalizedOr(Vec3::sZero()) : Vec3::sZero();
}
struct Runtime {
    Runtime() {
        RegisterDefaultAllocator();
        Factory::sInstance = new Factory;
        RegisterTypes();
    }
    ~Runtime() {
        UnregisterTypes();
        delete Factory::sInstance;
        Factory::sInstance = nullptr;
    }
};

struct Layers final : BroadPhaseLayerInterface, ObjectVsBroadPhaseLayerFilter, ObjectLayerPairFilter {
    uint32_t GetNumBroadPhaseLayers() const override { return 2; }
    BroadPhaseLayer GetBroadPhaseLayer(ObjectLayer l) const override { return BroadPhaseLayer(l == 0 ? 0 : 1); }
#if defined(JPH_EXTERNAL_PROFILE) || defined(JPH_PROFILE_ENABLED)
    const char* GetBroadPhaseLayerName(BroadPhaseLayer l) const override {
        return l == BroadPhaseLayer(0) ? "Static" : "Moving";
    }
#endif
    bool ShouldCollide(ObjectLayer a, BroadPhaseLayer b) const override { return a != 0 || b != BroadPhaseLayer(0); }
    bool ShouldCollide(ObjectLayer a, ObjectLayer b) const override { return (a || b) && !(a == 2 && b == 2); }
};

struct Rigid {
    Body* body = nullptr;
    float mass = 0;
    bool ignore_wash = false;
    bool parented = false;
    bool motion_enabled = false;
};
struct Joint {
    uint32_t id, a, b;
    Ref<TwoBodyConstraint> constraint;
    bool no_collision;
    bool motor_hinge;
};
struct Controller {
    enum class Kind { Motor, Thruster, Sensor };
    Kind kind;
    uint32_t id, target;
    int flags;
    Vec3 direction, offset;
    float value, interval;
    bool enabled;
    float scale = 1;
    float elapsed = 0;
    int comparison = 2;
    int last_fired = 2;
    bool pending = false;
};

RefConst<Shape> make_shape(const formats::CollisionData& data, formats::Solid s) {
    if (!s.count || !util::has_range(data.hulls.size(), s.first, s.count) || s.count > 16384) return {};
    StaticCompoundShapeSettings compound;
    Array<Vec3> points;
    for (uint32_t i = 0; i < s.count; ++i) {
        auto h = data.hulls[s.first + i];
        if (h.count < 4 || h.count > 16384 || !util::has_range(data.points.size(), h.first, h.count)) return {};
        points.clear();
        for (auto p : std::span(data.points).subspan(h.first, h.count)) {
            if (!valid(p)) return {};
            points.push_back(point(p));
        }
        auto hull = ConvexHullShapeSettings(points, 0.002f).Create();
        if (!hull.IsValid()) continue;
        if (s.count == 1) return hull.Get();
        compound.AddShape(Vec3::sZero(), Quat::sIdentity(), hull.Get());
    }
    if (compound.mSubShapes.empty()) return {};
    auto shape = compound.Create();
    if (!shape.IsValid()) return {};
    return shape.Get();
}
} // namespace

struct World::Impl final : ContactListener {
    Layers layers;
    TempAllocatorImplWithMallocFallback temp{ 4 * 1024 * 1024 };
    JobSystemSingleThreaded jobs{ cMaxPhysicsJobs };
    PhysicsSystem system;
    std::vector<Rigid> bodies;
    std::vector<Joint> joints;
    std::vector<Controller> controllers;
    std::vector<Pose> poses;
    std::vector<Output> events;
    std::vector<BodyID> ids;
    explicit Impl(size_t count, size_t capacity) : bodies(count) {
        system.Init(static_cast<uint32_t>(std::clamp<size_t>(capacity, 128, 65536)), 0, 16384, 8192, layers, layers,
                    layers);
        system.SetGravity(Vec3(0, 0, -600 * k_metre));
        system.SetContactListener(this);
    }
    ~Impl() override {
        for (auto& j : joints)
            system.RemoveConstraint(j.constraint);
        joints.clear();
        auto& api = system.GetBodyInterface();
        for (auto id : ids) {
            if (api.IsAdded(id)) api.RemoveBody(id);
            api.DestroyBody(id);
        }
    }
    ValidateResult OnContactValidate(const Body& a, const Body& b, RVec3Arg, const CollideShapeResult&) override {
        const auto x = a.GetUserData(), y = b.GetUserData();
        for (const auto& j : joints)
            if (j.no_collision && j.constraint->GetEnabled() && ((j.a == x && j.b == y) || (j.b == x && j.a == y)))
                return ValidateResult::RejectAllContactsForThisBodyPair;
        return ValidateResult::AcceptAllContactsForThisBodyPair;
    }
    void add_bodies(const formats::EntityList& list, const formats::CollisionData& data) {
        auto& api = system.GetBodyInterface();
        std::unordered_map<uint64_t, RefConst<Shape>> cache;
        for (auto& desc : data.bodies) {
            const auto id = desc.entity_id;
            if ((id != k_world && (id >= bodies.size() || bodies[id].body)) || !valid(desc.origin) ||
                !valid(desc.angles))
                continue;
            auto& shape = cache[(uint64_t(desc.solid.first) << 32) | desc.solid.count];
            if (!shape) shape = make_shape(data, desc.solid);
            if (!shape) continue;
            const auto q = math::qangle_to_quat(desc.angles);
            BodyCreationSettings settings(shape, point(desc.origin), Quat(q.x, q.y, q.z, q.w), EMotionType::Static, 0);
            settings.mUserData = id;
            bool awake = false, ignore_wash = false;
            float mass = 0;
            if (id != k_world) {
                auto& e = list.entities[id];
                const bool brush = util::equals_ignore_case(e.class_name(), "func_physbox");
                const int flags = e.find_int("spawnflags").value_or(0);
                const bool locked = (flags & (brush ? 0x8000 : 8)) != 0;
                ignore_wash = (flags & (brush ? 0x40000 : 128)) != 0;
                awake = !locked && !(flags & (brush ? 0x1000 : 1));
                settings.mMotionType = locked ? EMotionType::Kinematic : EMotionType::Dynamic;
                settings.mObjectLayer = (flags & (brush ? 0x4000 : 4)) ? 2 : 1;
                const float scale = number(e, "massScale");
                mass = desc.solid.mass;
                if (!(mass > 0 && std::isfinite(mass))) mass = shape->GetVolume() * 1000;
                mass = std::clamp(mass * (scale > 0 ? scale : 1), 0.05f, 50000.f);
                settings.mOverrideMassProperties = EOverrideMassProperties::CalculateInertia;
                settings.mMassPropertiesOverride.mMass = mass;
            }
            auto* body = api.CreateBody(settings);
            if (!body) break;
            ids.push_back(body->GetID());
            api.AddBody(body->GetID(), awake ? EActivation::Activate : EActivation::DontActivate);
            if (id != k_world) bodies[id] = { body, mass, ignore_wash, false, body->IsDynamic() };
        }
        TriangleList tris;
        for (size_t i = 0; i + 2 < data.triangles.size(); i += 3) {
            const auto a = data.triangles[i], b = data.triangles[i + 1], c = data.triangles[i + 2];
            if (valid(a) && valid(b) && valid(c)) tris.emplace_back(point(a), point(b), point(c));
        }
        if (!tris.empty()) {
            auto mesh = MeshShapeSettings(tris).Create();
            if (mesh.IsValid()) {
                BodyCreationSettings settings(mesh.Get(), Vec3::sZero(), Quat::sIdentity(), EMotionType::Static, 0);
                settings.mUserData = k_world;
                auto id = api.CreateAndAddBody(settings, EActivation::DontActivate);
                if (!id.IsInvalid()) ids.push_back(id);
            }
        }
        system.OptimizeBroadPhase();
    }
    void bind(const formats::EntityList& list) {
        std::unordered_map<std::string, uint32_t> names;
        const auto& entities = list.entities;
        for (uint32_t i = 0; i < entities.size(); ++i)
            if (!entities[i].target_name().empty())
                names.try_emplace(util::to_lower_ascii(entities[i].target_name()), i);
        constexpr auto missing = UINT32_MAX - 1;
        auto lookup = [&](std::string_view name) {
            if (name.empty()) return k_world;
            auto it = names.find(util::to_lower_ascii(name));
            return it == names.end() ? missing : it->second;
        };
        auto resolve = [&](uint32_t& id, Vec3& anchor) -> Body* {
            if (id == k_world) return &Body::sFixedToWorld;
            if (id >= bodies.size()) return nullptr;
            const auto& e = entities[id];
            if (!valid(e.origin())) return nullptr;
            anchor = point(e.origin());
            if (util::equals_ignore_case(e.class_name(), "info_constraint_anchor"))
                id = lookup(e.find_string("parentname").value_or(""));
            return id < bodies.size() ? bodies[id].body : nullptr;
        };
        for (uint32_t i = 0; i < entities.size(); ++i) {
            const auto& e = entities[i];
            const auto cls = util::to_lower_ascii(e.class_name());
            const bool sensor = cls == "point_angularvelocitysensor";
            if ((!sensor && !cls.starts_with("phys_")) || !valid(e.origin()) || !valid(e.angles())) continue;
            const int flags = e.find_int("spawnflags").value_or(0);
            auto a = lookup(e.find_string(sensor ? "target" : "attach1").value_or(""));
            auto b = lookup(e.find_string("attach2").value_or(""));
            Vec3 p1 = Vec3::sZero(), p2 = Vec3::sZero();
            auto* first = resolve(a, p1);
            auto* second = resolve(b, p2);
            if (!first || !second || first == second) continue;
            const auto origin = point(e.origin());
            if (sensor || cls == "phys_motor" || cls == "phys_thruster") {
                if (a == k_world) continue;
                const bool thrust = cls == "phys_thruster";
                auto dir = thrust ? vec(math::qangle_to_basis(e.angles()).forward) : axis(e, "axis");
                if (sensor && !e.find_int("usehelper").value_or(0)) dir = Vec3::sZero();
                if (!thrust && !sensor && dir.IsNearZero()) continue;
                if (!sensor && (flags & 8)) dir = first->GetRotation().Conjugated() * dir;
                const auto offset = first->GetRotation().Conjugated() * (origin - first->GetCenterOfMassPosition());
                controllers.push_back({ sensor   ? Controller::Kind::Sensor
                                        : thrust ? Controller::Kind::Thruster
                                                 : Controller::Kind::Motor,
                                        i, a, flags, dir, offset,
                                        number(e, sensor   ? "threshold"
                                                  : thrust ? "force"
                                                           : "speed"),
                                        number(e,
                                               sensor   ? "fireinterval"
                                               : thrust ? "forcetime"
                                                        : "spinup",
                                               sensor ? 0.2f : 0.f),
                                        sensor || bool(flags & 1) });
                if (cls != "phys_motor" || !(flags & 4)) continue;
            }
            Ref<TwoBodyConstraint> joint;
            if (cls == "phys_hinge" || cls == "phys_motor") {
                const auto dir = axis(e, cls == "phys_motor" ? "axis" : "hingeaxis");
                if (dir.IsNearZero()) continue;
                HingeConstraintSettings h;
                h.mPoint1 = h.mPoint2 = origin;
                h.mHingeAxis1 = h.mHingeAxis2 = dir;
                h.mNormalAxis1 = h.mNormalAxis2 = dir.GetNormalizedPerpendicular();
                h.mMaxFrictionTorque = std::max(0.f, number(e, "hingefriction")) * k_metre * k_metre;
                joint = h.Create(*first, *second);
            } else if (cls == "phys_constraint") {
                FixedConstraintSettings fixed;
                fixed.mAutoDetectPoint = true;
                joint = fixed.Create(*first, *second);
            } else if (cls == "phys_ballsocket") {
                PointConstraintSettings ball;
                ball.mPoint1 = ball.mPoint2 = origin;
                joint = ball.Create(*first, *second);
            } else if (cls == "phys_slideconstraint") {
                const auto dir = axis(e, "slideaxis");
                if (dir.IsNearZero()) continue;
                SliderConstraintSettings slide;
                slide.SetSliderAxis(dir);
                slide.mAutoDetectPoint = true;
                slide.mMaxFrictionForce = std::max(0.f, number(e, "slidefriction")) * k_metre;
                if (flags & 2) {
                    if (b == k_world) {
                        std::swap(first, second);
                        std::swap(a, b);
                        std::swap(p1, p2);
                    }
                    slide.mLimitsMin = std::min(0.f, (origin - p2).Dot(dir));
                    slide.mLimitsMax = std::max(0.f, (point(*e.find_vec3("slideaxis")) - p2).Dot(dir));
                }
                joint = slide.Create(*first, *second);
            } else if (cls == "phys_pulleyconstraint") {
                const auto end = e.find_vec3("position2");
                if (!end || !valid(*end) || a == k_world || b == k_world) continue;
                PulleyConstraintSettings pulley;
                pulley.mBodyPoint1 = p1;
                pulley.mBodyPoint2 = p2;
                pulley.mFixedPoint1 = origin;
                pulley.mFixedPoint2 = point(*end);
                pulley.mRatio = number(e, "gearratio", 1);
                if (pulley.mRatio <= 0) pulley.mRatio = 1;
                pulley.mMaxLength = std::max(0.f, (p1 - origin).Length() + pulley.mRatio * (p2 - point(*end)).Length() +
                                                      k_metre * number(e, "addlength"));
                if (flags & 2) pulley.mMinLength = pulley.mMaxLength;
                joint = pulley.Create(*first, *second);
            } else if (cls == "phys_keepupright") {
                SixDOFConstraintSettings up;
                const float angle = DegreesToRadians(std::clamp(number(e, "angularlimit"), 0.f, 179.f));
                up.mAxisX1 = up.mAxisX2 = Vec3::sAxisZ();
                up.mAxisY1 = up.mAxisY2 = Vec3::sAxisX();
                up.SetLimitedAxis(SixDOFConstraintSettings::RotationY, -angle, angle);
                up.SetLimitedAxis(SixDOFConstraintSettings::RotationZ, -angle, angle);
                joint = up.Create(*first, *second);
            }
            if (joint) {
                const bool motor = cls == "phys_motor";
                joint->SetEnabled(motor || !(flags & 4));
                system.AddConstraint(joint);
                joints.push_back({ i, a, b, joint, bool(flags & (motor ? 2 : 1)), motor });
            }
        }
    }
    void control(float dt) {
        auto& api = system.GetBodyInterface();
        for (auto& c : controllers) {
            auto& rigid = bodies[c.target];
            auto* body = rigid.body;
            if (!body || !body->IsDynamic() || !c.enabled || c.kind == Controller::Kind::Sensor) continue;
            const auto id = body->GetID();
            if (c.kind == Controller::Kind::Motor) {
                const auto w = body->GetAngularVelocity();
                const float desired = DegreesToRadians(c.value);
                const auto direction = (c.flags & 8) ? body->GetRotation() * c.direction : c.direction;
                const float current = w.Dot(direction);
                const float limit = std::max(std::abs(desired), std::abs(current)) * dt / std::max(dt, c.interval);
                api.SetAngularVelocity(id, w + direction * std::clamp(desired - current, -limit, limit));
            } else {
                const auto rot = body->GetRotation();
                const auto force = ((c.flags & 8) ? rot * c.direction : c.direction) *
                                   (c.value * c.scale * k_metre * ((c.flags & 16) ? rigid.mass : 1.f));
                if (c.flags & 2) api.AddForce(id, force);
                if ((c.flags & 4) && !(c.flags & 32)) api.AddTorque(id, (rot * c.offset).Cross(force));
                c.elapsed += dt;
                if (c.interval > 0 && c.elapsed >= c.interval) c.enabled = false;
            }
        }
    }
    void sense(float dt) {
        for (auto& c : controllers) {
            if (!c.enabled || c.kind != Controller::Kind::Sensor) continue;
            auto* body = bodies[c.target].body;
            if (!body) continue;
            const auto w = body->GetAngularVelocity();
            const float speed = RadiansToDegrees(c.direction.IsNearZero() ? w.Length() : w.Dot(c.direction));
            const int result = (speed > c.value) - (speed < c.value);
            // Source waits for a stable change and suppresses oscillations back to the last output.
            if (result != c.comparison) {
                c.pending = c.comparison != 2 && result != c.last_fired;
                c.comparison = result;
                c.elapsed = 0;
            } else if (c.pending && (c.elapsed += dt) >= c.interval) {
                events.push_back({ c.id, result > 0 ? "OnGreaterThan" : result < 0 ? "OnLessThan" : "OnEqualTo" });
                if (result >= 0) events.push_back({ c.id, "OnGreaterThanOrEqualTo" });
                if (result <= 0) events.push_back({ c.id, "OnLessThanOrEqualTo" });
                c.pending = false;
                c.last_fired = result;
            }
        }
    }
    void buoyancy(float dt, std::span<const WaterSurface> water) {
        if (water.empty()) return;
        for (auto& r : bodies) {
            if (!r.body || !r.body->IsDynamic() || !r.body->IsActive()) continue;
            const auto p = r.body->GetCenterOfMassPosition() / k_metre;
            for (auto& w : water) {
                if (p.GetX() < w.mins.x || p.GetX() > w.maxs.x || p.GetY() < w.mins.y || p.GetY() > w.maxs.y ||
                    p.GetZ() < w.water_z - 128 || r.body->GetWorldSpaceBounds().mMin.GetZ() > w.water_z * k_metre)
                    continue;
                const float lift = std::clamp(1000.f * r.body->GetShape()->GetVolume() / r.mass, 0.f, 8.f);
                system.GetBodyInterface().ApplyBuoyancyImpulse(r.body->GetID(), Vec3(0, 0, w.water_z * k_metre),
                                                               Vec3::sAxisZ(), lift, 0.8f, 0.4f, Vec3::sZero(),
                                                               system.GetGravity(), dt);
                break;
            }
        }
    }
};
World::World() = default;
World::~World() = default;
void World::clear() {
    m_impl.reset();
}
void World::load(const formats::EntityList& list, const formats::CollisionData& data) {
    clear();
    if (std::none_of(data.bodies.begin(), data.bodies.end(), [](const auto& b) { return b.entity_id != k_world; }))
        return;
    static Runtime runtime;
    m_impl = std::make_unique<Impl>(list.entities.size(), data.bodies.size() + 1);
    m_impl->add_bodies(list, data);
    m_impl->bind(list);
    const auto count =
        std::count_if(m_impl->bodies.begin(), m_impl->bodies.end(), [](auto& b) { return b.body != nullptr; });
    log::info("Jolt: {} entity bodies, {} static bodies, {} constraints, {} controllers", count,
              m_impl->ids.size() - static_cast<size_t>(count), m_impl->joints.size(), m_impl->controllers.size());
}
bool World::owns(uint32_t id) const {
    return m_impl && id < m_impl->bodies.size() && m_impl->bodies[id].body;
}
void World::sync_parent(const Pose& pose, bool attached) {
    if (!owns(pose.entity) || !valid(pose.position)) return;
    auto& rigid = m_impl->bodies[pose.entity];
    if (!attached && !rigid.parented) return;
    const auto id = rigid.body->GetID();
    auto& api = m_impl->system.GetBodyInterface();
    if (attached && !rigid.parented && rigid.body->IsDynamic()) {
        api.SetLinearAndAngularVelocity(id, Vec3::sZero(), Vec3::sZero());
        api.SetMotionType(id, EMotionType::Kinematic, EActivation::DontActivate);
    }
    rigid.parented = attached;
    const auto& q = pose.rotation;
    api.SetPositionAndRotationWhenChanged(id, point(pose.position), Quat(q.x, q.y, q.z, q.w), EActivation::Activate);
    if (!attached && rigid.motion_enabled) api.SetMotionType(id, EMotionType::Dynamic, EActivation::Activate);
}

bool World::impact(glm::vec3 origin, glm::vec3 direction, float distance, float magnitude, int flags) {
    if (!m_impl || !valid(origin) || !valid(direction) || glm::length(direction) < 0.001f) return false;
    auto& system = m_impl->system;
    auto& api = system.GetBodyInterface();
    Vec3 dir = vec(glm::normalize(direction));
    RRayCast ray(point(origin), dir * ((flags & 2 ? 56756.f : distance) * k_metre));
    RayCastResult hit;
    if (!system.GetNarrowPhaseQuery().CastRay(ray, hit)) return false;
    auto id = static_cast<uint32_t>(api.GetUserData(hit.mBodyID));
    if (!owns(id)) return true;
    auto& r = m_impl->bodies[id];
    if (!r.body->IsDynamic()) return true;
    auto pos = ray.GetPointOnRay(hit.mFraction);
    if (!(flags & 8) && hit.mFraction > 0) dir = -r.body->GetWorldSpaceSurfaceNormal(hit.mSubShapeID2, pos);
    if (!(flags & 3)) magnitude *= 1 - hit.mFraction;
    if (flags & 4) magnitude *= r.mass;
    api.AddImpulse(hit.mBodyID, dir * (magnitude * k_metre), pos);
    return true;
}
void World::rotor_wash(glm::vec3 center, float radius, float strength, float dt) {
    if (!m_impl || radius <= 0) return;
    for (auto& r : m_impl->bodies) {
        if (!r.body || !r.body->IsDynamic() || r.ignore_wash) continue;
        auto delta = r.body->GetCenterOfMassPosition() / k_metre - vec(center);
        if (std::abs(delta.GetZ()) > 96) continue;
        delta.SetZ(0);
        const float f = 1 - delta.Length() / (2.1f * radius);
        if (f <= 0) continue;
        const auto dv = delta.NormalizedOr(Vec3::sZero()) * 115.f - Vec3::sAxisZ() * 10.f;
        m_impl->system.GetBodyInterface().AddImpulse(r.body->GetID(), dv * (f * f * strength * r.mass * k_metre * dt));
    }
}
void World::input(uint32_t id, std::string_view input, std::string_view param) {
    if (!m_impl || id >= m_impl->bodies.size()) return;
    auto& api = m_impl->system.GetBodyInterface();
    const auto action = util::to_lower_ascii(input);
    const bool kill = action == "kill";
    if (owns(id)) {
        auto& r = m_impl->bodies[id];
        auto body = r.body->GetID();
        if (kill) {
            api.RemoveBody(body);
            r.body = nullptr;
        } else if (action == "enablemotion" && !r.motion_enabled) {
            r.motion_enabled = true;
            if (!r.parented) api.SetMotionType(body, EMotionType::Dynamic, EActivation::Activate);
            m_impl->events.push_back({ id, "OnMotionEnabled" });
        } else if (action == "disablemotion" && r.motion_enabled) {
            r.motion_enabled = false;
            api.SetLinearAndAngularVelocity(body, Vec3::sZero(), Vec3::sZero());
            api.SetMotionType(body, EMotionType::Kinematic, EActivation::DontActivate);
        } else if (action == "wake")
            api.ActivateBody(body);
        else if (action == "sleep")
            api.DeactivateBody(body);
    }
    for (auto& j : m_impl->joints) {
        if (kill && (j.a == id || j.b == id)) {
            j.constraint->SetEnabled(false);
            j.id = k_world;
        }
        if (j.id != id || (j.motor_hinge && !kill)) continue;
        if (action == "break" || kill || action == "turnoff") {
            if (action == "break" && j.constraint->GetEnabled()) m_impl->events.push_back({ id, "OnBreak" });
            j.constraint->SetEnabled(false);
            if (action == "break" || kill) j.id = k_world;
        } else if (action == "turnon")
            j.constraint->SetEnabled(true);
        for (auto target : { j.a, j.b })
            if (owns(target)) api.ActivateBody(m_impl->bodies[target].body->GetID());
    }
    for (auto& c : m_impl->controllers)
        if (c.id == id) {
            if (action == "turnon" || action == "activate" || action == "enable") {
                c.enabled = true;
                c.elapsed = 0;
            } else if (action == "turnoff" || action == "deactivate" || action == "disable" || kill)
                c.enabled = false;
            else if (action == "toggle")
                c.enabled = !c.enabled;
            else if (action == "setspeed" || action == "scale") {
                auto value = util::parse_float(param);
                if (!value || !std::isfinite(*value)) continue;
                if (action == "scale" && c.kind == Controller::Kind::Thruster)
                    c.scale = std::clamp(*value, -1000.f, 1000.f);
                if (action == "setspeed" && c.kind == Controller::Kind::Motor)
                    c.value = std::clamp(*value, -1.e6f, 1.e6f);
            }
        }
}
std::span<const Pose> World::step(float dt, std::span<const WaterSurface> water) {
    if (!m_impl || !(dt > 0) || !std::isfinite(dt)) return {};
    auto& s = *m_impl;
    s.poses.clear();
    // Three 60 Hz updates per fixed 20 Hz simulation tick.
    const int steps = std::clamp(static_cast<int>(std::ceil(std::min(dt, 1.f) * 60.f)), 1, 60);
    const float h = dt / static_cast<float>(steps);
    for (int i = 0; i < steps; ++i) {
        s.control(h);
        s.buoyancy(h, water);
        const auto result = s.system.Update(h, 1, &s.temp, &s.jobs);
        if (result != EPhysicsUpdateError::None) log::warn("Jolt update error {}", static_cast<uint32_t>(result));
        s.sense(h);
    }
    for (uint32_t id = 0; id < s.bodies.size(); ++id) {
        auto* body = s.bodies[id].body;
        if (!body || !body->IsDynamic()) continue;
        auto p = body->GetPosition() / k_metre;
        auto q = body->GetRotation();
        s.poses.push_back({ id, { p.GetX(), p.GetY(), p.GetZ() }, { q.GetW(), q.GetX(), q.GetY(), q.GetZ() } });
    }
    return s.poses;
}
std::vector<Output> World::take_outputs() {
    return m_impl ? std::exchange(m_impl->events, {}) : std::vector<Output>{};
}
} // namespace slw::physics
