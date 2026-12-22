#pragma once
#include <cstdint>

namespace robo_lab {
// Owned only by the FCI thread. No allocation, locks, I/O, or hardware calls.
class ArmControlSession {
 public:
  enum class Phase { kInit, kGoHome, kStandby, kInference };
  void reset(bool hold_current, uint64_t epoch) {
    phase_ = hold_current ? Phase::kStandby : Phase::kInit;
    epoch_ = epoch;
  }
  bool advance(bool healthy, bool trigger, bool home_reached = false) {
    const auto before = phase_;
    if (!healthy) {
      if (phase_ == Phase::kInference || phase_ == Phase::kGoHome) phase_ = Phase::kStandby;
    } else if (phase_ == Phase::kGoHome && home_reached) {
      phase_ = Phase::kStandby;
    } else if (trigger) {
      switch (phase_) {
        case Phase::kInit: phase_ = Phase::kGoHome; break;
        case Phase::kStandby: phase_ = Phase::kInference; break;
        case Phase::kInference: phase_ = Phase::kStandby; break;
        case Phase::kGoHome: break;
      }
    }
    if (before == phase_) return false;
    ++epoch_;
    return true;
  }
  Phase phase() const { return phase_; }
  uint64_t epoch() const { return epoch_; }
  static const char* name(Phase p) {
    switch (p) {
      case Phase::kInit: return "init";
      case Phase::kGoHome: return "gohome";
      case Phase::kStandby: return "standby";
      case Phase::kInference: return "inference";
    }
    return "init";
  }
 private:
  Phase phase_{Phase::kInit};
  uint64_t epoch_{0};
};
}  // namespace robo_lab
