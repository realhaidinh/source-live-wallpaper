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

    // Starts the background thread driving world and publishing snapshots into tripleBuffer.
    // The caller must keep world, tripleBuffer, and pauseState alive until Stop() completes.
    void Start(SimWorld& world, TripleBuffer<SimSnapshot>& tripleBuffer, const PauseState& pauseState);

    // Wakes the thread if paused and joins cleanly.
    void Stop();

    // Call whenever PauseState transitions so the thread wakes immediately on unpause.
    void NotifyStateChanged() noexcept;

    [[nodiscard]] bool IsRunning() const noexcept { return m_running.load(std::memory_order_acquire); }

private:
    void Run(std::stop_token st);

    SimWorld* m_world = nullptr;
    TripleBuffer<SimSnapshot>* m_tripleBuffer = nullptr;
    const PauseState* m_pauseState = nullptr;

    std::atomic<bool> m_running{ false };
    std::mutex m_wakeMutex;
    std::condition_variable m_wakeCv;
    std::jthread m_thread;
};

} // namespace slw::sim
