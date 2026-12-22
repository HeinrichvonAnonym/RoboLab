#include "plugins/franka_plugin.h"

#include <array>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <exception>
#include <functional>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sys/resource.h>
#include <thread>

#include <yaml-cpp/yaml.h>

#include "franka.pb.h"

namespace robo_lab {

namespace {

class FrankaGripperDevice : public GripperDevice {
 public:
  explicit FrankaGripperDevice(franka::Gripper& gripper) : gripper_(gripper) {}
  bool move(double width, double speed) override { return gripper_.move(width, speed); }
  bool stop() override { return gripper_.stop(); }
 private:
  franka::Gripper& gripper_;
};

bool read_double_sequence(const YAML::Node& node, const char* key, std::vector<double>* out) {
  if (!node || !node[key] || !node[key].IsSequence()) {
    return false;
  }
  out->clear();
  for (const auto& item : node[key]) {
    if (!item.IsScalar()) {
      return false;
    }
    out->push_back(item.as<double>());
  }
  return true;
}

double clamp_double(double value, double low, double high) {
  if (value < low) {
    return low;
  }
  if (value > high) {
    return high;
  }
  return value;
}

void set_pose_from_transform(const std::array<double, 16>& transform, franka::Pose* pose) {
  if (!pose) {
    return;
  }

  pose->mutable_pos()->set_x(transform[12]);
  pose->mutable_pos()->set_y(transform[13]);
  pose->mutable_pos()->set_z(transform[14]);

  const double r00 = transform[0];
  const double r01 = transform[4];
  const double r02 = transform[8];
  const double r10 = transform[1];
  const double r11 = transform[5];
  const double r12 = transform[9];
  const double r20 = transform[2];
  const double r21 = transform[6];
  const double r22 = transform[10];

  double qw = 1.0;
  double qx = 0.0;
  double qy = 0.0;
  double qz = 0.0;
  const double trace = r00 + r11 + r22;
  if (trace > 0.0) {
    const double s = std::sqrt(trace + 1.0) * 2.0;
    qw = 0.25 * s;
    qx = (r21 - r12) / s;
    qy = (r02 - r20) / s;
    qz = (r10 - r01) / s;
  } else if (r00 > r11 && r00 > r22) {
    const double s = std::sqrt(1.0 + r00 - r11 - r22) * 2.0;
    qw = (r21 - r12) / s;
    qx = 0.25 * s;
    qy = (r01 + r10) / s;
    qz = (r02 + r20) / s;
  } else if (r11 > r22) {
    const double s = std::sqrt(1.0 + r11 - r00 - r22) * 2.0;
    qw = (r02 - r20) / s;
    qx = (r01 + r10) / s;
    qy = 0.25 * s;
    qz = (r12 + r21) / s;
  } else {
    const double s = std::sqrt(1.0 + r22 - r00 - r11) * 2.0;
    qw = (r10 - r01) / s;
    qx = (r02 + r20) / s;
    qy = (r12 + r21) / s;
    qz = 0.25 * s;
  }

  pose->mutable_rot()->set_w(qw);
  pose->mutable_rot()->set_x(qx);
  pose->mutable_rot()->set_y(qy);
  pose->mutable_rot()->set_z(qz);
}

}  // namespace

FrankaPlugin::~FrankaPlugin() {
  stop();
  stop_telemetry();
  if (message_system_) message_system_->close();
}

bool FrankaPlugin::initialize(const std::string& config_path) {
  config_path_ = config_path;

  YAML::Node root;
  std::string initialization_stage = "plugin configuration";
  try {
    
    root = YAML::LoadFile(config_path);

    message_system_ = std::make_unique<MessageSystem>();
    message_system_->initialize();
    if (!message_system_->is_open()) throw std::runtime_error("Cannot open Franka Zenoh session");

    if (root["dynamic"]) {
        const YAML::Node dyn = root["dynamic"];
        const bool has_kp = dyn["kp"] && dyn["kp"].IsSequence();
        const bool has_kd = dyn["kd"] && dyn["kd"].IsSequence();
        if (has_kp != has_kd) {
          std::cerr << "franka_plugin: provide both dynamic.kp and dynamic.kd or omit dynamic in "
                    << config_path << '\n';
          return false;
        }
        if (has_kp) {
          if (!read_double_sequence(dyn, "kp", &kp_gains_) ||
              !read_double_sequence(dyn, "kd", &kd_gains_)) {
            std::cerr << "franka_plugin: dynamic.kp / dynamic.kd must be numeric sequences in " << config_path
                      << '\n';
            return false;
          }
          if (kp_gains_.size() != kd_gains_.size()) {
            std::cerr << "franka_plugin: dynamic.kp and dynamic.kd length mismatch in " << config_path << '\n';
            return false;
          }
        }
    }

    if (!root["robot_ip"]) {
      std::cerr << "franka_plugin: robot_ip missing in " << config_path << '\n';
      return false;
    }
    robot_ip_ = root["robot_ip"].as<std::string>();
    initialization_stage = "arm interface (TCP 1337) at " + robot_ip_;
    robot_ = std::make_unique<franka::Robot>(robot_ip_);
    initialization_stage = "plugin configuration";

    if (root["cmd_topic"]) {
      cmd_topic_ = root["cmd_topic"].as<std::string>();
    }
    if (cmd_topic_.empty()) {
      cmd_topic_ = "robot/command";
    }
    if(root["state_topic"]) {
      state_topic_ = root["state_topic"].as<std::string>();
    }
    if(state_topic_.empty()) {
      state_topic_ = "robot/state";
    }
    if (root["trigger_topic"]) {
      trigger_topic_ = root["trigger_topic"].as<std::string>();
    }
    if (trigger_topic_.empty()) {
      trigger_topic_ = "trigger";
    }
    if (root["state_machine_topic"]) {
      state_machine_topic_ = root["state_machine_topic"].as<std::string>();
    }
    if (state_machine_topic_.empty()) {
      state_machine_topic_ = "franka/state_machine";
    }

    if (root["control_mode"]) {
      control_mode_ = root["control_mode"].as<std::string>();
    }

    if (root["arm_home"]) {
      for (int i = 0; i < 7; ++i) {
        arm_home_[i] = root["arm_home"][i].as<double>();
      }
    } else {
      arm_home_ = {-0.32, -0.9, 0.13, -2.75, 0.18, 1.95, 0.49};
    }

    if (root["cmd_filter_alpha"]) {
      cmd_filter_alpha_ = root["cmd_filter_alpha"].as<double>();
      if (!std::isfinite(cmd_filter_alpha_) || cmd_filter_alpha_ <= 0.0 || cmd_filter_alpha_ > 1.0) {
        std::cerr << "franka_plugin: cmd_filter_alpha must be in (0, 1] (got "
                  << cmd_filter_alpha_ << ")\n";
        return false;
      }
    }

    if (root["enable_gripper"]) {
      enable_gripper_ = root["enable_gripper"].as<bool>();
    }
    if (root["gripper_max_width"]) {
      gripper_max_width_ = root["gripper_max_width"].as<double>();
      if (gripper_max_width_ <= 0.0) {
        std::cerr << "franka_plugin: gripper_max_width must be positive (got "
                  << gripper_max_width_ << ")\n";
        return false;
      }
    }
    if (root["gripper_closed_width"]) {
      gripper_closed_width_ = root["gripper_closed_width"].as<double>();
      if (gripper_closed_width_ < 0.0 || gripper_closed_width_ > gripper_max_width_) {
        std::cerr << "franka_plugin: gripper_closed_width must be in [0, gripper_max_width] (got "
                  << gripper_closed_width_ << ")\n";
        return false;
      }
    }
    if (root["gripper_speed"]) {
      gripper_speed_ = root["gripper_speed"].as<double>();
      if (gripper_speed_ <= 0.0) {
        std::cerr << "franka_plugin: gripper_speed must be positive (got "
                  << gripper_speed_ << ")\n";
        return false;
      }
    }
    if (root["gripper_close_threshold"]) {
      gripper_close_threshold_ = root["gripper_close_threshold"].as<double>();
      if (gripper_close_threshold_ < 0.0 || gripper_close_threshold_ > 1.0) {
        std::cerr << "franka_plugin: gripper_close_threshold must be in [0, 1] (got "
                  << gripper_close_threshold_ << ")\n";
        return false;
      }
    }
    const auto startup = root["startup_behavior"].as<std::string>("home");
    if (startup != "home" && startup != "hold_current") throw std::runtime_error("Invalid startup_behavior");
    hold_current_start_ = startup == "hold_current";
    guarded_commands_ = root["guarded_commands"].as<bool>(false);
    automatic_recovery_ = root["automatic_error_recovery"].as<bool>(true);
    if (root["torque_limits"]) {
      if (root["torque_limits"].size()!=7) throw std::runtime_error("Expected seven torque limits");
      for (size_t i=0;i<7;++i) {
        torque_limits_[i]=root["torque_limits"][i].as<double>();
        if (!std::isfinite(torque_limits_[i]) || torque_limits_[i]<=0 || torque_limits_[i]>(i<4 ? 87 : 12))
          throw std::runtime_error("Torque limit exceeds Panda joint rating");
      }
    }
    for (double gain : kp_gains_) if (!std::isfinite(gain) || gain<0) throw std::runtime_error("Invalid stiffness");
    for (double gain : kd_gains_) if (!std::isfinite(gain) || gain<0) throw std::runtime_error("Invalid damping");
    require_wave_ = root["wave_payload"].IsDefined();
    if (require_wave_) {
      if (enable_gripper_ || !hold_current_start_ || !guarded_commands_ || automatic_recovery_)
        throw std::runtime_error("Wave bringup requires hold_current, guarded commands, disabled gripper and manual error recovery");
      const auto wave_cfg=root["wave_payload"];
      const auto path=(std::filesystem::path(config_path).parent_path()/wave_cfg["profile"].as<std::string>()).lexically_normal();
      tool_profile_=ToolProfile::load(path.string());
      wave_model_=std::make_unique<WavePayloadModel>(tool_profile_.model_path);
      const int timeout=wave_cfg["timeout_ms"].as<int>(300);
      if (timeout<=0 || timeout>5000) throw std::runtime_error("Invalid Wave feedback timeout");
      wave_interlock_=std::make_unique<WaveInterlock>(tool_profile_,uint64_t(timeout)*1000000);
      if (!message_system_->subscribe(wave_cfg["state_topic"].as<std::string>(),[this](const auto&,const auto& bytes) {
        wave::HandState msg;
        if (!msg.ParseFromString(bytes)) msg.set_holding(false);
        std::lock_guard<std::mutex> lock(wave_mutex_);
        wave_interlock_->state(msg);
      })) throw std::runtime_error("Cannot subscribe to Wave feedback");
      if (!message_system_->subscribe(wave_cfg["payload_topic"].as<std::string>(),[this](const auto&,const auto& bytes) {
        wave::ToolPayload msg;
        if (!msg.ParseFromString(bytes)) msg.set_ready(false);
        try {
          if (!valid_tool_payload(msg,tool_profile_)) throw std::runtime_error("Invalid tool payload");
          const std::vector<double> q(msg.held_position_rad().begin(),msg.held_position_rad().end());
          const auto expected=wave_model_->calculate(q,tool_profile_.flange_T_model);
          if (std::abs(expected.mass-msg.mass_kg())>1e-8 ||
              (expected.com-Eigen::Map<const Eigen::Vector3d>(msg.flange_com_m().data())).norm()>1e-8 ||
              (expected.inertia-Eigen::Map<const Eigen::Matrix3d>(msg.inertia_kg_m2().data())).norm()>1e-8)
            throw std::runtime_error("Tool payload disagrees with pinned model");
        } catch (...) { msg.set_ready(false); }
        std::lock_guard<std::mutex> lock(wave_mutex_);
        wave_interlock_->payload(msg);
      })) throw std::runtime_error("Cannot subscribe to Wave payload");
      validate_empty_end_effector(robot_->readOnce());
      int realtime=0;
      std::ifstream("/sys/kernel/realtime") >> realtime;
      struct rlimit limit{};
      if (realtime!=1 || getrlimit(RLIMIT_RTPRIO,&limit)!=0 || limit.rlim_cur<99)
        throw std::runtime_error("Wave hardware bringup requires a realtime kernel and rtprio>=99; run the system preparation and log in again after boot");
    }

    if (enable_gripper_) {
      gripper_options_.open_width = gripper_max_width_;
      gripper_options_.closed_width = gripper_closed_width_;
      gripper_options_.speed = gripper_speed_;
      gripper_options_.close_threshold = gripper_close_threshold_;
      if (root["gripper_retry_count"]) {
        gripper_options_.retry_count = root["gripper_retry_count"].as<int>();
      }
      if (root["gripper_retry_interval_ms"]) {
        gripper_options_.retry_interval = std::chrono::milliseconds(root["gripper_retry_interval_ms"].as<int>());
      }
      if (root["gripper_width_tolerance"]) {
        gripper_options_.width_tolerance = root["gripper_width_tolerance"].as<double>();
      }
      if (root["gripper_state_max_age_ms"]) {
        gripper_options_.state_max_age = std::chrono::milliseconds(root["gripper_state_max_age_ms"].as<int>());
      }
      if (root["gripper_confirmation_wait_ms"]) {
        gripper_options_.confirmation_wait = std::chrono::milliseconds(root["gripper_confirmation_wait_ms"].as<int>());
      }
      std::shared_ptr<GripperDevice> gripper_device;
      const std::string gripper_type = root["gripper_type"] ? root["gripper_type"].as<std::string>() : "franka";
      if (gripper_type == "robotiq_2f85") {
        initialization_stage = "Robotiq 2F-85 RS485 interface";
        const auto cfg = root["robotiq"];
        if (!cfg || !cfg["port"]) throw std::runtime_error("robotiq.port is required");
        RobotiqGripper::Options options;
        options.port = cfg["port"].as<std::string>();
        initialization_stage = "Robotiq 2F-85 RS485 interface on " + options.port;
        if (cfg["baudrate"]) options.baudrate = cfg["baudrate"].as<int>();
        if (cfg["slave_id"]) options.slave_id = cfg["slave_id"].as<int>();
        if (cfg["force"]) options.force = cfg["force"].as<int>();
        if (cfg["timeout_ms"]) options.timeout_ms = cfg["timeout_ms"].as<int>();
        if (cfg["motion_timeout_ms"]) options.motion_timeout_ms = cfg["motion_timeout_ms"].as<int>();
        if (cfg["open_position"]) options.open_position = cfg["open_position"].as<int>();
        if (cfg["closed_position"]) options.closed_position = cfg["closed_position"].as<int>();
        options.max_width = gripper_max_width_;
        robotiq_gripper_ = std::make_shared<RobotiqGripper>(options);
        const auto state = robotiq_gripper_->read_state();
        std::cout << "franka_plugin: Robotiq connected on " << options.port
                  << " ready=" << state.ready() << " fault=" << state.fault
                  << " width=" << state.width << " (read-only initialization)\n";
        if (!state.ready())
          throw std::runtime_error("Robotiq needs on-site activation: use robotiq_connection_check <port> --activate");
        if (state.fault != 0 && state.fault != 9)
          throw std::runtime_error("Robotiq reports fault " + std::to_string(state.fault));
        gripper_device = robotiq_gripper_;
      } else if (gripper_type == "franka") {
        initialization_stage = "Franka Hand interface (TCP 1338) at " + robot_ip_;
        gripper_ = std::make_unique<franka::Gripper>(robot_ip_);
        gripper_device = std::make_shared<FrankaGripperDevice>(*gripper_);
      } else {
        throw std::runtime_error("Unsupported gripper_type: " + gripper_type);
      }
      gripper_worker_ = std::make_unique<GripperWorker>(
          gripper_device, gripper_options_,
          [](const std::string& message) { std::cout << "[FrankaPlugin] gripper " << message << '\n'; });
    }

    // Callbacks can run as soon as subscribe() returns. All configuration and
    // devices must be initialized before exposing these subscribers.
    if (!message_system_->subscribe(cmd_topic_,
        std::bind(&FrankaPlugin::cmd_subscriber_callback,this,std::placeholders::_1,std::placeholders::_2)) ||
        !message_system_->subscribe(trigger_topic_,
        std::bind(&FrankaPlugin::trigger_subscriber_callback,this,std::placeholders::_1,std::placeholders::_2)))
      throw std::runtime_error("Cannot subscribe to Franka command/trigger topics");

  } catch (const YAML::Exception& e) {
    std::cerr << "franka_plugin: YAML error in " << config_path << ": " << e.what() << '\n';
    return false;
  } catch (const std::exception& e) {
    std::cerr << "franka_plugin: failed to initialize " << initialization_stage
              << ": " << e.what() << '\n';
    return false;
  }

  std::cout << "franka_plugin: initialized (robot_ip=" << robot_ip_ << ", cmd_topic=" << cmd_topic_ << ", state_topic=" << state_topic_
            << ", trigger_topic=" << trigger_topic_
            << ", state_machine_topic=" << state_machine_topic_
            << ", control_mode=" << control_mode_
            << ", cmd_filter_alpha=" << cmd_filter_alpha_
            << ", enable_gripper=" << (enable_gripper_ ? "true" : "false");
  if (enable_gripper_) {
    std::cout << ", gripper_type=" << (robotiq_gripper_ ? "robotiq_2f85" : "franka")
              << ", gripper_max_width=" << gripper_max_width_
              << ", gripper_closed_width=" << gripper_closed_width_
              << ", gripper_speed=" << gripper_speed_
              << ", gripper_close_threshold=" << gripper_close_threshold_
              << ", gripper_retry_count=" << gripper_options_.retry_count
              << ", gripper_retry_interval_ms=" << gripper_options_.retry_interval.count()
              << ", gripper_width_tolerance=" << gripper_options_.width_tolerance
              << ", gripper_state_max_age_ms=" << gripper_options_.state_max_age.count()
              << ", gripper_confirmation_wait_ms=" << gripper_options_.confirmation_wait.count();
  }
  if (!kp_gains_.empty()) {
    std::cout << ", gains n=" << kp_gains_.size();
  }
  std::cout << ")\n";
  return true;
}

const char* FrankaPlugin::control_state_name(ControlState state) {
  return ArmControlSession::name(state);
}

bool FrankaPlugin::publish_control_state(ControlState state) {
  std::lock_guard<std::mutex> lock(publish_mutex_);
  return message_system_ && message_system_->publish(state_machine_topic_,control_state_name(state));
}

void FrankaPlugin::reset_control_session(const franka::RobotState& state) {
  session_.reset(hold_current_start_,monotonic_ns());
  control_epoch_=session_.epoch();
  control_state_=session_.phase();
  trigger_requested_=false;
  {
    std::lock_guard<std::mutex> lock(target_mutex_);
    q_target_=state.q;
    target_epoch_=session_.epoch();
    target_stamp_=0;
    has_target_=false;
  }
  q_target_filtered_=state.q;
  if (gripper_worker_) gripper_worker_->set_enabled(false);
  capture_telemetry(state);
  std::cout << "franka: session ready, state=" << control_state_name(session_.phase())
            << "; F2 to enable/pause\n";
}

void FrankaPlugin::trigger_subscriber_callback(const std::string&, const std::string& payload) {
  if (payload=="trigger") trigger_requested_=true;
}

void FrankaPlugin::cmd_subscriber_callback(const std::string&, const std::string& payload) {
  franka::RobotCommand cmd;
  if (!cmd.ParseFromString(payload) || (cmd.joints_size()!=7 && cmd.joints_size()!=8)) return;
  if (guarded_commands_ && (!fresh_sample(cmd.monotonic_ns(),monotonic_ns(),300000000) || !cmd.control_epoch())) return;
  constexpr std::array<double,7> lower{{-2.8973,-1.7628,-2.8973,-3.0718,-2.8973,-0.0175,-2.8973}};
  constexpr std::array<double,7> upper{{ 2.8973, 1.7628, 2.8973,-0.0698, 2.8973, 3.7525, 2.8973}};
  for (int i=0;i<cmd.joints_size();++i) {
    const auto& joint=cmd.joints(i);
    if (!std::isfinite(joint.position()) || !std::isfinite(joint.velocity()) || !std::isfinite(joint.effort())) return;
    if (i<7 && (joint.position()<lower[i] || joint.position()>upper[i])) return;
  }
  const auto epoch=control_epoch_.load();
  if (!control_active_ || control_state_!=ControlState::kInference ||
      (require_wave_ && (!tool_ready_ || monotonic_ns()>=tool_valid_until_)) ||
      (guarded_commands_ && cmd.control_epoch()!=epoch)) return;
  const auto gripper_session=gripper_worker_ ? gripper_worker_->session() : 0;
  {
    std::lock_guard<std::mutex> lock(target_mutex_);
    if (control_epoch_!=epoch || control_state_!=ControlState::kInference) return;
    if (guarded_commands_ && target_epoch_==epoch && cmd.monotonic_ns()<=target_stamp_) return;
    for (size_t i=0;i<7;++i) q_target_[i]=cmd.joints(i).position();
    target_epoch_=epoch;
    target_stamp_=cmd.monotonic_ns();
    has_target_=true;
  }
  if (cmd.joints_size()==8 && enable_gripper_ && gripper_worker_)
    gripper_worker_->submit(cmd.joints(7).position(),gripper_session);
}

void FrankaPlugin::gripper_state_loop() {
  while (!gripper_reader_stop_) {
    try {
      if (robotiq_gripper_) {
        const auto state = robotiq_gripper_->read_state();
        if (!state.ready() || (state.fault != 0 && state.fault != 9))
          throw std::runtime_error("Robotiq not ready or fault=" + std::to_string(state.fault));
        gripper_worker_->update_state(state.width);
      } else {
        const franka::GripperState state = gripper_->readOnce();
        gripper_worker_->update_state(state.width);
      }
      std::unique_lock<std::mutex> lock(gripper_reader_mutex_);
      gripper_reader_cv_.wait_for(lock, std::chrono::milliseconds(20), [&] {
        return gripper_reader_stop_.load();
      });
    } catch (const std::exception& e) {
      if (gripper_reader_stop_) break;
      const auto feedback = gripper_worker_->feedback();
      std::cerr << "franka_plugin: gripper state read failed: " << e.what();
      if (feedback.valid) {
        std::cerr << " cached_width=" << feedback.width << " feedback_age_ms="
                  << std::chrono::duration_cast<std::chrono::milliseconds>(
                         GripperWorker::Clock::now() - feedback.collected).count();
      }
      std::cerr << '\n';
      std::unique_lock<std::mutex> lock(gripper_reader_mutex_);
      gripper_reader_cv_.wait_for(lock, std::chrono::milliseconds(500), [&] {
        return gripper_reader_stop_.load();
      });
    }
  }
}

void FrankaPlugin::stop_gripper_worker() {
  std::lock_guard<std::mutex> lifecycle(gripper_lifecycle_mutex_);
  gripper_reader_stop_ = true;
  gripper_reader_cv_.notify_all();
  // Only the worker's interrupt thread calls the SDK stop operation. Its stop()
  // drains the current move and all claimed stops before joining either thread.
  if (gripper_worker_) gripper_worker_->stop();
  if (gripper_state_thread_.joinable()) gripper_state_thread_.join();
}

bool FrankaPlugin::go_home_cmd(const franka::RobotState& state, std::array<double,7>& command) {
  command=arm_home_;
  for (size_t i=0;i<7;++i) if (std::abs(state.q[i]-arm_home_[i])>0.05) return false;
  return true;
}

void FrankaPlugin::run() {
  if (!robot_ || kp_gains_.size()!=7 || kd_gains_.size()!=7) {
    std::cerr << "franka: robot and seven finite PD gains are required\n";
    return;
  }
  if (enable_gripper_ && gripper_worker_) {
    std::lock_guard<std::mutex> lock(gripper_lifecycle_mutex_);
    if (!stop_) {
      gripper_worker_->start();
      gripper_reader_stop_=false;
      gripper_state_thread_=std::thread(&FrankaPlugin::gripper_state_loop,this);
    }
  }
  telemetry_stop_=false;
  telemetry_thread_=std::thread(&FrankaPlugin::telemetry_loop,this);
  while (!stop_) {
    try {
      auto initial=robot_->readOnce();
      if (require_wave_ && !prepare_wave_load(&initial)) break;
      reset_control_session(initial);
      std::array<double,7> desired=initial.q, target=initial.q;
      control_active_=true;
      robot_->control([&](const franka::RobotState& state,franka::Duration period)->franka::Torques {
        // Expiry is checked in the FCI thread even if the non-RT publisher stalls.
        const bool healthy=!require_wave_ || (tool_ready_.load() && monotonic_ns()<tool_valid_until_.load());
        std::array<double,7> home;
        const bool home_reached=session_.phase()==ControlState::kGoHome && go_home_cmd(state,home);
        if (session_.advance(healthy,trigger_requested_.exchange(false),home_reached)) {
          // Freeze at measurement on pause, and discard every previous target on enable.
          desired=state.q; target=state.q; q_target_filtered_=state.q;
          control_epoch_=session_.epoch();
          control_state_=session_.phase();
        }
        std::array<double,7> command=desired;
        if (session_.phase()==ControlState::kGoHome) {
          command=arm_home_;
        } else if (session_.phase()==ControlState::kInference) {
          // Never block the FCI thread on a Zenoh callback.
          std::unique_lock<std::mutex> lock(target_mutex_,std::try_to_lock);
          if (lock.owns_lock() && has_target_ && target_epoch_==session_.epoch()) target=q_target_;
          for (size_t i=0;i<7;++i) {
            q_target_filtered_[i]=cmd_filter_alpha_*target[i]+(1-cmd_filter_alpha_)*q_target_filtered_[i];
          }
          command=q_target_filtered_;
        }
        const double step=0.5*std::clamp(period.toSec(),0.0,0.002);
        // libfranka compensates gravity using the verified setLoad parameters.
        // These are only PD torques; adding model.gravity() would double count it.
        std::array<double,7> torque{};
        for (size_t i=0;i<7;++i) {
          desired[i]+=std::clamp(command[i]-desired[i],-step,step);
          torque[i]=std::clamp(kp_gains_[i]*(desired[i]-state.q[i])-kd_gains_[i]*state.dq[i],
                               -torque_limits_[i],torque_limits_[i]);
        }
        capture_telemetry(state);
        franka::Torques output(torque);
        if (stop_ || publish_failed_ || (require_wave_ && reload_tool_)) return franka::MotionFinished(output);
        return output;
      },true,1000.0);
      control_active_=false;
      tool_ready_=false;
      if (gripper_worker_) gripper_worker_->set_enabled(false);
      if (publish_failed_) {
        std::cerr << "franka: telemetry publishing failed; ending control\n";
        break;
      }
      // A new Wave hold session requires setLoad while no FCI control is running.
      // prepare_wave_load() checks the current heartbeat and resets to standby.
    } catch (const std::exception& e) {
      control_active_=false; tool_ready_=false;
      control_state_=ControlState::kInit;
      if (gripper_worker_) gripper_worker_->set_enabled(false);
      std::cerr << "franka: control stopped: " << e.what() << '\n';
      if (stop_) break;
      trigger_requested_=false;
      if (!automatic_recovery_) {
        std::cerr << "franka: resolve the fault/user stop, then F2 to retry; a separate F2 is required to enable motion\n";
        while (!stop_ && !trigger_requested_.exchange(false)) std::this_thread::sleep_for(std::chrono::milliseconds(20));
      }
      if (stop_) break;
      try { robot_->automaticErrorRecovery(); }
      catch (const std::exception& recovery) {
        std::cerr << "franka: recovery failed: " << recovery.what() << '\n';
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
      }
    }
  }
  control_active_=false;
  stop_telemetry();
  stop_gripper_worker();
  if (message_system_) message_system_->close();
  std::cout << "franka: control loop exited\n";
}

bool FrankaPlugin::publish_state(const franka::RobotState& robot_state, ControlState phase,
                                uint64_t epoch, uint64_t stamp, uint64_t tool_session) {
  try
  {
    // std::cout << "franka_plugin: publish_state started\n"<<std::endl;
    franka::RobotObservation obs;
    obs.set_type(franka::RobotObservation::TYPE_JOINT_TARGET);
    obs.set_mode(control_mode_);
    obs.set_control_state(control_state_name(phase));
    obs.set_control_epoch(epoch);
    obs.set_monotonic_ns(stamp);
    obs.set_load_mass_kg(robot_state.m_load);
    obs.set_end_effector_mass_kg(robot_state.m_ee);
    for (double x:robot_state.F_x_Cload) obs.add_load_com_m(x);
    for (double x:robot_state.I_load) obs.add_load_inertia_kg_m2(x);
    obs.set_wave_hold_session(tool_session);
    obs.set_wave_load_verified(require_wave_ && tool_session!=0);
    obs.set_sequence(state_sequence_++);
    for(int i = 0; i < 7; ++i) {
      auto* joint = obs.add_joints();
      joint->set_position(robot_state.q[i]);
      joint->set_velocity(robot_state.dq[i]);
      joint->set_effort(robot_state.tau_J[i]);
    }
    auto* force = obs.mutable_force();
    force->set_fx(robot_state.O_F_ext_hat_K[0]);
    force->set_fy(robot_state.O_F_ext_hat_K[1]);
    force->set_fz(robot_state.O_F_ext_hat_K[2]);
    force->set_tx(robot_state.O_F_ext_hat_K[3]);
    force->set_ty(robot_state.O_F_ext_hat_K[4]);
    force->set_tz(robot_state.O_F_ext_hat_K[5]);
    set_pose_from_transform(robot_state.O_T_EE, obs.mutable_pose_ee());
    set_pose_from_transform(robot_state.O_T_EE_d, obs.mutable_pose_ee_d());
    Eigen::Map<const Eigen::Matrix4d> O_T_EE(robot_state.O_T_EE.data());
    Eigen::Map<const Eigen::Matrix4d> F_T_EE(robot_state.F_T_EE.data());
    Eigen::Matrix4d flange=O_T_EE*F_T_EE.inverse();
    std::array<double,16> flange_array;
    std::copy(flange.data(),flange.data()+16,flange_array.begin());
    set_pose_from_transform(flange_array,obs.mutable_pose_flange());
    if (enable_gripper_ && gripper_worker_) {
      const auto feedback = gripper_worker_->feedback();
      if (feedback.valid) {
        const double gripper_width = feedback.width;
        const double width_range = gripper_max_width_ - gripper_closed_width_;
        const double gripper_close_norm =
            width_range > 1e-9
                ? clamp_double((gripper_max_width_ - gripper_width) / width_range, 0.0, 1.0)
                : 0.0;
        auto* joint = obs.add_joints();
        joint->set_position(gripper_close_norm);
        joint->set_velocity(0.0);
        joint->set_effort(0.0);
      }
    }
    obs.set_sys_time(robot_state.time.toSec());
    // obs.set_sequence(state_sequence_++);

    std::string payload;
    if (!obs.SerializeToString(&payload)) {
      std::cout << "franka_plugin: publish_state SerializeToString failed\n"<<std::endl;
      return false;
    }
    // std::cout << "franka_plugin: publish_state payload size: " << payload.size() << std::endl;
    {
      std::lock_guard<std::mutex> lock(publish_mutex_);
      if (!message_system_->publish(state_topic_, payload)){
        std::cout << "franka_plugin: publish_state publish failed\n"<<std::endl;
        return false;
      }
    }
    return true;
  }
 catch (...) {
  std::cout << "franka_plugin: publish_state exception\n"<<std::endl;
  return false;
}
}

void FrankaPlugin::stop() {
  if (stop_.exchange(true)) {
    return;
  }
  std::cout << "franka_plugin: stopping\n";
  stop_gripper_worker();
}

}  // namespace robo_lab

extern "C" {

ROBO_LAB_PLUGIN_EXPORT robo_lab::Plugin* robo_lab_plugin_create() {
  return new robo_lab::FrankaPlugin();
}

ROBO_LAB_PLUGIN_EXPORT void robo_lab_plugin_destroy(robo_lab::Plugin* plugin) {
  delete plugin;
}

}
