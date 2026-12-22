#pragma once
#include <array>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <sstream>
#include <stdexcept>
#include <thread>

namespace robo_lab {
struct LoadReadback {
  double mass=0, total_mass=0;
  std::array<double,3> com{};
  std::array<double,9> inertia{};
};
inline bool load_readback_matches(const LoadReadback& actual,const LoadReadback& expected) {
  const auto near=[](double a,double b,double tolerance) {
    return std::isfinite(a) && std::isfinite(b) && std::abs(a-b)<=tolerance;
  };
  if (!near(actual.mass,expected.mass,1e-6) || !near(actual.total_mass,expected.total_mass,1e-6)) return false;
  for(size_t i=0;i<3;++i) if(!near(actual.com[i],expected.com[i],1e-6)) return false;
  for(size_t i=0;i<9;++i) if(!near(actual.inertia[i],expected.inertia[i],1e-8)) return false;
  return true;
}
// setLoad() acknowledges the TCP command before the UDP state necessarily
// reflects it. Read fresh states without reissuing setLoad or starting control.
// The caller supplies robot I/O, so delayed/wrong readbacks are testable offline.
template<class Read,class Stopped>
bool wait_for_load_readback(const LoadReadback& expected,Read read,Stopped stopped,
                           std::chrono::milliseconds timeout=std::chrono::milliseconds(1000)) {
  const auto deadline=std::chrono::steady_clock::now()+timeout;
  while (!stopped()) {
    const auto actual=read();
    if (stopped()) return false;
    const auto now=std::chrono::steady_clock::now();
    if (now<=deadline && load_readback_matches(actual,expected)) return true;
    if (now>=deadline) {
      std::ostringstream message;
      message << "Wave setLoad readback mismatch after " << timeout.count() << " ms: expected mass="
              << expected.mass << ", actual m_load=" << actual.mass << ", m_total=" << actual.total_mass
              << "; COM expected/actual=[";
      for(size_t i=0;i<3;++i) message << expected.com[i] << '/' << actual.com[i] << ' ';
      message << "]; inertia expected/actual=[";
      for(size_t i=0;i<9;++i) message << expected.inertia[i] << '/' << actual.inertia[i] << ' ';
      message << "]";
      throw std::runtime_error(message.str());
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  return false;
}
} // namespace robo_lab
