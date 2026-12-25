#pragma once

#include "slw/core/pause_state.hpp"
#include "slw/sim/sim_world.hpp"
#include "slw/sim/triple_buffer.hpp"

#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>

namespace slw::sim {

// Dedicated 20 Hz simulation thread (Spec v3.1 Sections 2 & 8.2).
// Parks completely on a condition variable when PauseState is paused (0% CPU).
class SimThread {
public:
    SimThread() = default;
    ~SimThread();

    SimThread(const SimThread&) = delete;
    SimThread& operator=(const SimThread&) = delete;

    // Starts the background thread driving world and publishing snapshots into triple_buffer.
    // The caller must keep world, triple_buffer, and pause_state alive until stop() completes.
    void start(SimWorld& world, TripleBuffer<SimSnapshot>& triple_buffer, const PauseState& pause_state);

    // Wakes the thread if paused and joins cleanly.
    void stop();

    // Call whenever PauseState transitions so the thread wakes immediately on unpause.
    void notify_state_changed() noexcept;

    [[nodiscard]] bool is_running() const noexcept { return m_running.load(std::memory_order_acquire); }

private:
    void run(std::stop_token st);

    SimWorld* m_world = nullptr;
    TripleBuffer<SimSnapshot>* m_triple_buffer = nullptr;
    const PauseState* m_pause_state = nullptr;

    std::atomic<bool> m_running{ false };
    std::mutex m_wake_mutex;
    std::condition_variable m_wake_cv;
    std::jthread m_thread;
};

} // namespace slw::sim
