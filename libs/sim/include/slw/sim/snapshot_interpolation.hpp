#pragma once

#include "slw/sim/sim_snapshot.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

namespace slw::sim {

struct SnapshotInterpolationSample {
    const SimSnapshot& snapshot;
    float alpha = 0.0f;
};

// Render-thread-owned snapshot history; retains vector capacity between updates.
// An extra half tick (25 ms) absorbs ordinary scheduler/delivery jitter without
// freezing at the end of a pair. All visual state uses the same delayed sample.
class SnapshotInterpolationBuffer {
public:
    void clear() noexcept { m_count = 0u; }

    void push(const SimSnapshot& snapshot) {
        if (m_count > 0u) {
            const auto& latest = m_snapshots[m_latest];
            // Pause/resume, a dropped-time rebase, or map replacement starts a new timeline.
            if (snapshot.tick_index < latest.tick_index ||
                std::abs((snapshot.tick_time - latest.tick_time) - (snapshot.sim_time - latest.sim_time)) > 1e-4) {
                clear();
            } else if (snapshot.tick_index == latest.tick_index) {
                return;
            }
        }
        m_latest = (m_latest + 1u) % m_snapshots.size();
        m_snapshots[m_latest] = snapshot;
        m_count = std::min(m_count + 1u, m_snapshots.size());
    }

    [[nodiscard]] SnapshotInterpolationSample sample(double now) const noexcept {
        if (m_count == 0u) return { m_empty, 0.0f };
        const double target_time = now - k_sim_dt * 1.5;
        // Choose the oldest retained pair whose endpoint still covers the target.
        // A newly arrived pair can be ahead of the delayed render clock.
        for (size_t age = m_count; age > 0u; --age) {
            const auto& snapshot = m_snapshots[(m_latest + m_snapshots.size() - (age - 1u)) % m_snapshots.size()];
            if (target_time <= snapshot.tick_time || age == 1u) {
                const double dt = snapshot.sim_time - snapshot.prev_sim_time;
                if (dt <= 0.0) return { snapshot, 1.0f };
                const float alpha =
                    std::clamp(static_cast<float>((target_time - (snapshot.tick_time - dt)) / dt), 0.0f, 1.0f);
                return { snapshot, alpha };
            }
        }
        return { m_empty, 0.0f };
    }

private:
    std::array<SimSnapshot, 2> m_snapshots{};
    SimSnapshot m_empty{};
    size_t m_latest = 0u;
    size_t m_count = 0u;
};

} // namespace slw::sim
