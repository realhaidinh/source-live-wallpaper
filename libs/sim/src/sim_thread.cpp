#include "slw/sim/sim_thread.hpp"

#include <chrono>

namespace slw::sim {

SimThread::~SimThread() {
    stop();
}

void SimThread::start(SimWorld& world, TripleBuffer<SimSnapshot>& triple_buffer, const PauseState& pause_state) {
    stop();
    m_world = &world;
    m_triple_buffer = &triple_buffer;
    m_pause_state = &pause_state;
    m_running.store(true, std::memory_order_release);

    // Publish initial snapshot immediately so Render has valid state before first tick.
    const auto initial_tick_time = std::chrono::steady_clock::now();
    auto& init_snap = m_triple_buffer->write_buffer();
    m_world->write_snapshot(init_snap);
    init_snap.tick_time = std::chrono::duration<double>(initial_tick_time.time_since_epoch()).count();
    m_triple_buffer->publish();

    m_thread = std::jthread([this, initial_tick_time](std::stop_token st) { run(st, initial_tick_time); });
}

void SimThread::stop() {
    if (!m_thread.joinable()) {
        m_running.store(false, std::memory_order_release);
        return;
    }
    m_thread.request_stop();
    {
        std::lock_guard<std::mutex> lock(m_wake_mutex);
        m_running.store(false, std::memory_order_release);
    }
    m_wake_cv.notify_all();
    m_thread.join();
    {
        std::lock_guard<std::mutex> lock(m_interaction_mutex);
        m_pending_clicks.clear();
        m_interaction_dirty = false;
    }
    m_world = nullptr;
    m_triple_buffer = nullptr;
    m_pause_state = nullptr;
}

void SimThread::set_interaction_state(const SimInteractionState& state) {
    std::lock_guard<std::mutex> lock(m_interaction_mutex);
    m_interaction_state = state;
    m_interaction_dirty = true;
}

void SimThread::push_screen_click(float norm_x, float norm_y, float aspect) {
    std::lock_guard<std::mutex> lock(m_interaction_mutex);
    if (m_pending_clicks.size() >= 8u) {
        m_pending_clicks.erase(m_pending_clicks.begin());
    }
    m_pending_clicks.push_back(PendingScreenClick{ norm_x, norm_y, aspect });
}

void SimThread::apply_pending_interactions() {
    SimInteractionState state_copy{};
    bool has_state = false;
    std::vector<PendingScreenClick> clicks;
    {
        std::lock_guard<std::mutex> lock(m_interaction_mutex);
        if (m_interaction_dirty) {
            state_copy = m_interaction_state;
            m_interaction_dirty = false;
            has_state = true;
        }
        if (!m_pending_clicks.empty()) {
            clicks.swap(m_pending_clicks);
        }
    }
    if (has_state) {
        m_world->set_interaction_options(state_copy.enable_head_tracking, state_copy.enable_click_stimulus);
        m_world->set_camera_override(state_copy.has_camera_override, state_copy.camera_origin, state_copy.camera_angles,
                                     state_copy.camera_fov43);
        m_world->set_cursor_look(state_copy.cursor);
    }
    if (m_particle_detail_dirty.exchange(false, std::memory_order_acq_rel)) {
        m_world->set_particle_detail(m_particle_detail.load(std::memory_order_relaxed));
    }
    for (const auto& c : clicks) {
        m_world->handle_screen_click(c.norm_x, c.norm_y, c.aspect);
    }
}

void SimThread::notify_state_changed() noexcept {
    {
        // Lock/unlock m_wake_mutex so notification cannot slip between predicate check and wait().
        std::lock_guard<std::mutex> lock(m_wake_mutex);
    }
    m_wake_cv.notify_all();
}

void SimThread::run(std::stop_token st, std::chrono::steady_clock::time_point initial_tick_time) {
    using Clock = std::chrono::steady_clock;
    const auto tick_duration = std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(k_sim_dt));
    auto last_time = initial_tick_time;
    auto tick_time = initial_tick_time;
    Clock::duration accumulator{ 0 };

    while (!st.stop_requested()) {
        if (m_pause_state && m_pause_state->is_paused()) {
            std::unique_lock<std::mutex> lock(m_wake_mutex);
            m_wake_cv.wait(lock, [&]() {
                return st.stop_requested() || !m_running.load(std::memory_order_acquire) || !m_pause_state->is_paused();
            });
            last_time = Clock::now();
            tick_time = last_time;
            accumulator = Clock::duration{ 0 };
            continue;
        }

        const auto now = Clock::now();
        accumulator += now - last_time;
        last_time = now;

        // Cap catch-up to 4 ticks (0.2 s) to prevent spiral of death after resume/hiccup.
        const auto max_accum = tick_duration * 4;
        if (accumulator > max_accum) {
            // Rebase only when dropping simulation time after a long stall.
            tick_time += accumulator - max_accum;
            accumulator = max_accum;
        }

        bool stepped = false;
        if (accumulator >= tick_duration && !st.stop_requested()) {
            apply_pending_interactions();
        }
        while (accumulator >= tick_duration && !st.stop_requested()) {
            m_world->step(k_sim_dt);
            accumulator -= tick_duration;
            tick_time += tick_duration;
            stepped = true;
        }

        if (stepped) {
            auto& out_snap = m_triple_buffer->write_buffer();
            m_world->write_snapshot(out_snap);
            // The pair belongs to fixed tick boundaries, regardless of work time or scheduler jitter.
            out_snap.tick_time = std::chrono::duration<double>(tick_time.time_since_epoch()).count();
            m_triple_buffer->publish();
        }

        const auto sleep_for = tick_duration - accumulator;
        if (sleep_for > Clock::duration::zero()) {
            std::unique_lock<std::mutex> lock(m_wake_mutex);
            m_wake_cv.wait_until(lock, last_time + sleep_for, [&]() {
                return st.stop_requested() || !m_running.load(std::memory_order_acquire) ||
                       (m_pause_state && m_pause_state->is_paused());
            });
        }
    }
}

} // namespace slw::sim
