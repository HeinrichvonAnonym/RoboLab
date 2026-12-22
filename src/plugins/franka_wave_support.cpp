#include "plugins/franka_plugin.h"
#include "plugins/franka_load_readback.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace robo_lab {
void FrankaPlugin::validate_empty_end_effector(const franka::RobotState& s) {
  const bool inertia_nonzero=std::any_of(s.I_ee.begin(),s.I_ee.end(),[](double x) {return !std::isfinite(x) || std::abs(x)>1e-9;});
  if (!std::isfinite(s.m_ee) || std::abs(s.m_ee)>1e-9 || inertia_nonzero) {
    std::ostringstream error;
    error << "Desk end effector is not empty: m_ee=" << s.m_ee << " kg, I_ee=[";
    for (double x:s.I_ee) error<<x<<' ';
    error << "]. Select/configure an empty end effector in Desk before applying the Wave payload. No load was applied.";
    throw std::runtime_error(error.str());
  }
}

void FrankaPlugin::capture_telemetry(const franka::RobotState& s) {
  std::unique_lock<std::mutex> lock(telemetry_mutex_,std::try_to_lock);
  if (!lock.owns_lock()) return;
  telemetry_.robot=s;
  telemetry_.phase=session_.phase();
  telemetry_.epoch=session_.epoch();
  telemetry_.stamp=monotonic_ns();
  telemetry_.tool_session=applied_tool_session_;
  telemetry_valid_=true;
}

void FrankaPlugin::telemetry_loop() {
  ControlState previous=ControlState::kInit;
  bool first=true;
  while (!telemetry_stop_) {
    if (require_wave_) {
      std::lock_guard<std::mutex> lock(wave_mutex_);
      const bool ready=wave_interlock_->ready(monotonic_ns());
      const uint64_t candidate=wave_interlock_->payload().hold_session();
      const uint64_t applied=applied_tool_session_.load();
      tool_valid_until_=ready ? wave_interlock_->valid_until_ns() : 0;
      tool_ready_=ready && applied!=0 && candidate==applied;
      reload_tool_=ready && applied!=0 && candidate!=applied;
    }
    Telemetry copy;
    bool valid;
    {
      std::lock_guard<std::mutex> lock(telemetry_mutex_);
      copy=telemetry_; valid=telemetry_valid_;
    }
    // A stopped control session must never advertise an active state.
    if (!control_active_) copy.phase=ControlState::kInit;
    if (gripper_worker_) gripper_worker_->set_enabled(control_active_ && copy.phase==ControlState::kInference);
    if (valid) {
      if (!publish_state(copy.robot,copy.phase,copy.epoch,copy.stamp,copy.tool_session) || !publish_control_state(copy.phase)) {
        publish_failed_=true;
      }
      if (first || copy.phase!=previous) {
        std::cout << "franka: state=" << control_state_name(copy.phase) << " epoch=" << copy.epoch << '\n';
        previous=copy.phase; first=false;
      }
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
}

void FrankaPlugin::stop_telemetry() {
  telemetry_stop_=true;
  if (telemetry_thread_.joinable()) telemetry_thread_.join();
}

bool FrankaPlugin::prepare_wave_load(franka::RobotState* initial) {
  control_active_=false;
  tool_ready_=false;
  reload_tool_=false;
  applied_tool_session_=0;
  session_.reset(false,monotonic_ns());
  control_state_=ControlState::kInit;
  validate_empty_end_effector(*initial);
  std::cout << "franka: waiting for fresh, verified Wave holding feedback and payload\n";
  while (!stop_ && !publish_failed_) {
    wave::ToolPayload payload;
    bool ready;
    {
      std::lock_guard<std::mutex> lock(wave_mutex_);
      ready=wave_interlock_->ready(monotonic_ns());
      if (ready) payload=wave_interlock_->payload();
    }
    if (ready) {
      std::array<double,3> com;
      std::array<double,9> inertia;
      std::copy(payload.flange_com_m().begin(),payload.flange_com_m().end(),com.begin());
      std::copy(payload.inertia_kg_m2().begin(),payload.inertia_kg_m2().end(),inertia.begin());
      // This method is called only after robot.control() has returned.
      std::cout << "franka: applying Wave load; waiting up to 1000 ms for readback\n";
      robot_->setLoad(payload.mass_kg(),com,inertia);
      const LoadReadback expected{payload.mass_kg(),payload.mass_kg(),com,inertia};
      if (!wait_for_load_readback(expected,[&] {
          *initial=robot_->readOnce();
          validate_empty_end_effector(*initial);
          capture_telemetry(*initial);
          return LoadReadback{initial->m_load,initial->m_total,initial->F_x_Cload,initial->I_load};
        },[&] {return stop_.load() || publish_failed_.load();})) return false;
      {
        std::lock_guard<std::mutex> lock(wave_mutex_);
        if (!wave_interlock_->ready(monotonic_ns()) || wave_interlock_->payload().hold_session()!=payload.hold_session()) continue;
        applied_tool_session_=payload.hold_session();
        tool_valid_until_=wave_interlock_->valid_until_ns();
        tool_ready_=true;
        reload_tool_=false;
      }
      std::cout << "franka: verified Wave load mass=" << initial->m_load << " kg, flange COM=["
                << com[0] << ',' << com[1] << ',' << com[2] << "] m, session=" << payload.hold_session() << '\n';
      return true;
    }
    *initial=robot_->readOnce();
    capture_telemetry(*initial);
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  return false;
}
}  // namespace robo_lab
