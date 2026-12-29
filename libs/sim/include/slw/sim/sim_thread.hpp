#pragma once

#include "slw/core/pause_state.hpp"
#include "slw/sim/sim_world.hpp"
#include "slw/sim/triple_buffer.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>

namespace slw::sim {

struct SimInteractionState {
    CursorLookInput cursor{};
    bool has_camera_override = false;
    glm::vec3 camera_origin{ 0.0f };
    glm::vec3 camera_angles{ 0.0f };
    float camera_fov43 = 75.0f;
    bool enable_head_tracking = true;
    bool enable_click_stimulus = true;
};

struct PendingScreenClick {
    float norm_x = 0.5f;
    float norm_y = 0.5f;
    float aspect = 16.0f / 9.0f;
};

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

    // Thread-safe M11 desktop interaction bridge (applied on SimThread before each 20 Hz tick).
    void set_interaction_state(const SimInteractionState& state);
    void push_screen_click(float norm_x, float norm_y, float aspect);

    void set_particle_detail(uint8_t level) noexcept {
        m_particle_detail.store(level, std::memory_order_relaxed);
        m_particle_detail_dirty.store(true, std::memory_order_release);
    }

    [[nodiscard]] bool is_running() const noexcept { return m_running.load(std::memory_order_acquire); }

private:
    void run(std::stop_token st, std::chrono::steady_clock::time_point initial_tick_time);
    void apply_pending_interactions();

    SimWorld* m_world = nullptr;
    TripleBuffer<SimSnapshot>* m_triple_buffer = nullptr;
    const PauseState* m_pause_state = nullptr;

    std::atomic<bool> m_running{ false };
    std::atomic<uint8_t> m_particle_detail{ 2u };
    std::atomic<bool> m_particle_detail_dirty{ false };
    std::mutex m_wake_mutex;
    std::condition_variable m_wake_cv;
    std::mutex m_interaction_mutex;
    SimInteractionState m_interaction_state{};
    bool m_interaction_dirty = false;
    std::vector<PendingScreenClick> m_pending_clicks;
    std::jthread m_thread;
};

} // namespace slw::sim
