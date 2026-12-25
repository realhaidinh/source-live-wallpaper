#pragma once

#include "slw/formats/entity.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace slw::sim {

inline constexpr uint32_t k_invalid_entity_id = UINT32_MAX;
inline constexpr size_t k_max_pending_events = 16384u;

struct SimIoEvent {
    double fire_time = 0.0;
    uint64_t seq = 0; // Monotonic tie-breaker for FIFO ordering at equal fire_time
    uint32_t activator_id = k_invalid_entity_id;
    uint32_t caller_id = k_invalid_entity_id;
    std::string target;
    std::string input;
    std::string parameter;

    // Min-heap comparator (earliest fire_time, then smallest seq first).
    struct Greater {
        [[nodiscard]] bool operator()(const SimIoEvent& a, const SimIoEvent& b) const noexcept {
            if (a.fire_time != b.fire_time) return a.fire_time > b.fire_time;
            return a.seq > b.seq;
        }
    };
};

// Entity I/O min-heap ordered by (fire_time, seq) per Spec v3.1 Section 9.
class EntityIoQueue {
public:
    void clear() noexcept;

    void schedule(double fire_time, uint32_t activator_id, uint32_t caller_id, std::string target, std::string input,
                  std::string parameter);

    void fire_output_list(double now, uint32_t activator_id, uint32_t caller_id,
                          std::vector<formats::EntityOutput>& outputs, std::string_view output_name,
                          std::string_view default_param = {});

    [[nodiscard]] bool has_ready(double now) const noexcept;
    [[nodiscard]] SimIoEvent pop_ready();
    [[nodiscard]] size_t size() const noexcept { return m_heap.size(); }

private:
    std::vector<SimIoEvent> m_heap;
    uint64_t m_next_seq = 1;
};

// Case-insensitive Source targetname match supporting trailing '*' wildcard.
[[nodiscard]] bool target_name_matches(std::string_view pattern, std::string_view name) noexcept;

} // namespace slw::sim
