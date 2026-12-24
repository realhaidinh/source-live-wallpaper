#include "slw/sim/sim_thread.hpp"

#include <chrono>

namespace slw::sim {

SimThread::~SimThread() {
    Stop();
}

void SimThread::Start(SimWorld& world, TripleBuffer<SimSnapshot>& tripleBuffer, const PauseState& pauseState) {
    Stop();
    m_world = &world;
    m_tripleBuffer = &tripleBuffer;
    m_pauseState = &pauseState;
    m_running.store(true, std::memory_order_release);

    // Publish initial snapshot immediately so Render has valid state before first tick.
    auto& initSnap = m_tripleBuffer->WriteBuffer();
    m_world->WriteSnapshot(initSnap);
    initSnap.publishTime = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    m_tripleBuffer->Publish();

    m_thread = std::jthread([this](std::stop_token st) { Run(st); });
}

void SimThread::Stop() {
    if (!m_thread.joinable()) {
        m_running.store(false, std::memory_order_release);
        return;
    }
    m_thread.request_stop();
    {
        std::lock_guard<std::mutex> lock(m_wakeMutex);
        m_running.store(false, std::memory_order_release);
    }
    m_wakeCv.notify_all();
    m_thread.join();
    m_world = nullptr;
    m_tripleBuffer = nullptr;
    m_pauseState = nullptr;
}

void SimThread::NotifyStateChanged() noexcept {
    {
        // Lock/unlock m_wakeMutex so notification cannot slip between predicate check and wait().
        std::lock_guard<std::mutex> lock(m_wakeMutex);
    }
    m_wakeCv.notify_all();
}

void SimThread::Run(std::stop_token st) {
    using Clock = std::chrono::steady_clock;
    const auto tickDuration = std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(kSimDt));
    auto lastTime = Clock::now();
    Clock::duration accumulator{ 0 };

    while (!st.stop_requested()) {
        if (m_pauseState && m_pauseState->IsPaused()) {
            std::unique_lock<std::mutex> lock(m_wakeMutex);
            m_wakeCv.wait(lock, [&]() {
                return st.stop_requested() || !m_running.load(std::memory_order_acquire) ||
                       !m_pauseState->IsPaused();
            });
            lastTime = Clock::now();
            accumulator = Clock::duration{ 0 };
            continue;
        }

        const auto now = Clock::now();
        accumulator += now - lastTime;
        lastTime = now;

        // Cap catch-up to 4 ticks (0.2 s) to prevent spiral of death after resume/hiccup.
        const auto maxAccum = tickDuration * 4;
        if (accumulator > maxAccum) {
            accumulator = maxAccum;
        }

        bool stepped = false;
        while (accumulator >= tickDuration && !st.stop_requested()) {
            m_world->Step(kSimDt);
            accumulator -= tickDuration;
            stepped = true;
        }

        if (stepped) {
            auto& outSnap = m_tripleBuffer->WriteBuffer();
            m_world->WriteSnapshot(outSnap);
            outSnap.publishTime = std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
            m_tripleBuffer->Publish();
        }

        const auto sleepFor = tickDuration - accumulator;
        if (sleepFor > Clock::duration::zero()) {
            std::unique_lock<std::mutex> lock(m_wakeMutex);
            m_wakeCv.wait_for(lock, sleepFor, [&]() {
                return st.stop_requested() || !m_running.load(std::memory_order_acquire) ||
                       (m_pauseState && m_pauseState->IsPaused());
            });
        }
    }
}

} // namespace slw::sim
