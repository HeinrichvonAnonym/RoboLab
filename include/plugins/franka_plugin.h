#pragma once

#include "plugin_interface.h"
#include "message_system.h"
#include "plugins/gripper_worker.h"
#include "plugins/robotiq_gripper.h"
#include "plugins/arm_control_session.h"
#include "plugins/wave_payload.h"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include <franka/robot.h>
#include <franka/model.h>
#include <franka/gripper.h>
#include <Eigen/Dense>


namespace robo_lab {

/// Franka robot plugin: receives joint commands, executes PD control, publishes state.
class FrankaPlugin : public Plugin {
 public:
  FrankaPlugin() = default;
  ~FrankaPlugin() override;

  bool initialize(const std::string& config_path) override;
  void run() override;
  void stop() override;

  /// Velocity-based go-home: moves joints toward arm_home_ at go_home_vel_q_ rad/s.
  /// Returns true when all joints reach home position (within threshold).
  bool go_home_cmd(const franka::RobotState& robot_state, std::array<double, 7>& q_cmd);

 private:
  using ControlState = ArmControlSession::Phase;

  std::string config_path_;
  std::string robot_ip_;
  std::string cmd_topic_;
  std::string state_topic_;
  std::string trigger_topic_{"trigger"};
  std::string state_machine_topic_{"franka/state_machine"};
  std::string control_mode_;
  std::vector<double> kp_gains_;
  std::vector<double> kd_gains_;
  std::atomic<bool> stop_{false};
  std::atomic<ControlState> control_state_{ControlState::kInit};
  ArmControlSession session_;
  std::atomic<uint64_t> control_epoch_{0};
  std::atomic<bool> trigger_requested_{false}, control_active_{false};
  bool hold_current_start_ = false, guarded_commands_ = false, automatic_recovery_ = true;
  std::array<double, 7> torque_limits_{{60,60,60,60,60,60,60}};
  std::array<double, 7> arm_home_;

  std::unique_ptr<MessageSystem> message_system_;
  std::mutex publish_mutex_;

  void cmd_subscriber_callback(const std::string& key, const std::string& payload);
  void trigger_subscriber_callback(const std::string& key, const std::string& payload);

  std::unique_ptr<franka::Robot> robot_;
  std::unique_ptr<franka::Model> model_;
  std::unique_ptr<franka::Gripper> gripper_;
  std::shared_ptr<RobotiqGripper> robotiq_gripper_;

  bool publish_state(const franka::RobotState& robot_state, ControlState state, uint64_t epoch, uint64_t stamp, uint64_t tool_session);
  bool publish_control_state(ControlState state);
  void reset_control_session(const franka::RobotState& robot_state);
  static const char* control_state_name(ControlState state);
  void gripper_state_loop();
  void stop_gripper_worker();
  uint32_t state_sequence_{0};

  struct Telemetry {
    franka::RobotState robot;
    ControlState phase = ControlState::kInit;
    uint64_t epoch = 0, stamp = 0, tool_session = 0;
  };
  std::mutex telemetry_mutex_;
  Telemetry telemetry_;
  bool telemetry_valid_ = false;
  std::thread telemetry_thread_;
  std::atomic<bool> telemetry_stop_{false}, publish_failed_{false};
  void telemetry_loop();
  void capture_telemetry(const franka::RobotState&); // nonblocking on the FCI thread
  void stop_telemetry();

  bool require_wave_ = false;
  ToolProfile tool_profile_;
  std::unique_ptr<WaveInterlock> wave_interlock_;
  std::unique_ptr<WavePayloadModel> wave_model_;
  std::mutex wave_mutex_;
  std::atomic<uint64_t> applied_tool_session_{0};
  std::atomic<uint64_t> tool_valid_until_{0};
  std::atomic<bool> tool_ready_{false}, reload_tool_{false};
  void validate_empty_end_effector(const franka::RobotState&);
  bool prepare_wave_load(franka::RobotState*);

  // Thread-safe target joint positions (from cartesian controller commands)
  mutable std::mutex target_mutex_;
  std::array<double, 7> q_target_{};
  std::atomic<bool> has_target_{false};
  uint64_t target_epoch_ = 0;
  uint64_t target_stamp_ = 0;

  // First-order IIR low-pass on the incoming command stream. Updated each
  // control cycle as: q_target_filtered = alpha * q_target + (1-alpha) *
  // q_target_filtered. alpha=1.0 disables the filter (raw command is used).
  double cmd_filter_alpha_{1.0};
  std::array<double, 7> q_target_filtered_{};
  bool cmd_filter_primed_{false};

  bool enable_gripper_{true};
  double gripper_max_width_{0.08};
  double gripper_closed_width_{0.0};
  double gripper_speed_{0.1};
  double gripper_close_threshold_{0.5};
  GripperWorker::Options gripper_options_;
  std::unique_ptr<GripperWorker> gripper_worker_;
  std::thread gripper_state_thread_;
  std::mutex gripper_lifecycle_mutex_;
  std::atomic<bool> gripper_reader_stop_{true};
  std::mutex gripper_reader_mutex_;
  std::condition_variable gripper_reader_cv_;

  // Safety limits for joint position change per step
  static constexpr double kMaxJointStep = 0.0005;  // rad per control cycle (~1ms) = 0.5 rad/s
};
}  // namespace robo_lab
