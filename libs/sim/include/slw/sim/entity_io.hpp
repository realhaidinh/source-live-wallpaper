#pragma once

#include "slw/formats/entity.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace slw::sim {

inline constexpr uint32_t kInvalidEntityId = UINT32_MAX;

struct SimIoEvent {
    double fireTime = 0.0;
    uint64_t seq = 0; // Monotonic tie-breaker for FIFO ordering at equal fireTime
    uint32_t activatorId = kInvalidEntityId;
    uint32_t callerId = kInvalidEntityId;
    std::string target;
    std::string input;
    std::string parameter;

    // Min-heap comparator (earliest fireTime, then smallest seq first).
    struct Greater {
        [[nodiscard]] bool operator()(const SimIoEvent& a, const SimIoEvent& b) const noexcept {
            if (a.fireTime != b.fireTime) return a.fireTime > b.fireTime;
            return a.seq > b.seq;
        }
    };
};

// Entity I/O min-heap ordered by (fireTime, seq) per Spec v3.1 Section 9.
class EntityIoQueue {
public:
    void Clear() noexcept;

    void Schedule(
        double fireTime,
        uint32_t activatorId,
        uint32_t callerId,
        std::string target,
        std::string input,
        std::string parameter);

    void FireOutputList(
        double now,
        uint32_t activatorId,
        uint32_t callerId,
        std::vector<formats::EntityOutput>& outputs,
        std::string_view outputName,
        std::string_view defaultParam = {});

    [[nodiscard]] bool HasReady(double now) const noexcept;
    [[nodiscard]] SimIoEvent PopReady();
    [[nodiscard]] size_t Size() const noexcept { return m_heap.size(); }

private:
    std::vector<SimIoEvent> m_heap;
    uint64_t m_nextSeq = 1;
};

// Case-insensitive Source targetname match supporting trailing '*' wildcard.
[[nodiscard]] bool TargetNameMatches(std::string_view pattern, std::string_view name) noexcept;

} // namespace slw::sim
