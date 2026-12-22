#pragma once
#include "plugins/wave_payload.h"
#include <chrono>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>

namespace robo_lab {
// TCP status requests can take hundreds of milliseconds. Only this worker
// calls them; the UDP holding loop reads a bounded-age result without waiting.
class WaveControlCheck {
 public:
  ~WaveControlCheck() { stop(); }
  void start(std::function<void()> query) {
    stop();
    query(); // Establish control ownership before advertising any readiness.
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stop_=false; failure_.clear(); success_ns_=monotonic_ns();
    }
    worker_=std::thread([this,query=std::move(query)] {
      while (true) {
        const auto started=std::chrono::steady_clock::now();
        {
          std::lock_guard<std::mutex> lock(mutex_);
          if (stop_) return;
        }
        try {
          query(); // Never hold mutex_ while the SDK performs blocking I/O.
          std::lock_guard<std::mutex> lock(mutex_);
          success_ns_=monotonic_ns();
        } catch (const std::exception& e) {
          std::lock_guard<std::mutex> lock(mutex_);
          failure_=e.what(); return;
        } catch (...) {
          std::lock_guard<std::mutex> lock(mutex_);
          failure_="unknown SDK status query failure"; return;
        }
        std::unique_lock<std::mutex> lock(mutex_);
        // Schedule from the query start, not its completion: slow successful
        // queries must not add another 100 ms before the next verification.
        if (changed_.wait_until(lock,started+std::chrono::milliseconds(100),[this] {return stop_;})) return;
      }
    });
  }
  void require_healthy(uint64_t now=0) const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!now) now=monotonic_ns();
    if (!failure_.empty()) throw std::runtime_error("Wave control status: "+failure_);
    // Three synchronous TCP management requests take ~210 ms normally and
    // occasionally >350 ms. Their result lease is separate from the unchanged
    // 300 ms UDP joint-feedback deadline used by WaveInterlock and the FCI loop.
    if (stop_ || !fresh_sample(success_ns_,now,500000000))
      throw std::runtime_error("Wave control status verification expired (500 ms)");
  }
  void stop() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stop_=true;
    }
    changed_.notify_all();
    if (worker_.joinable()) worker_.join();
  }
 private:
  mutable std::mutex mutex_;
  std::condition_variable changed_;
  std::thread worker_;
  bool stop_=true;
  uint64_t success_ns_=0;
  std::string failure_;
};
} // namespace robo_lab
