#include "message_system.h"
#include "plugin_interface.h"
#include "wave.pb.h"
#include "plugins/wave_payload.h"
#include "plugins/wave_control_check.h"
#include <yaml-cpp/yaml.h>
#ifdef ROBOLAB_WAVE_HARDWARE
#include <SharpaWaveSDK.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <iostream>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
constexpr float rad = 0.01745329252f;

uint64_t nanos(Clock::time_point time) {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(time.time_since_epoch()).count();
}

std::string setting(const char* env, const YAML::Node& cfg, const char* key) {
  const char* value = std::getenv(env);
  return value ? value : cfg[key].as<std::string>();
}

struct Joint {
  std::string name;
  float low, high, neutral;
};

std::vector<Joint> layout(const YAML::Node& rows, const std::string& model) {
  if (model != "W01" && model != "W02") throw std::runtime_error("Unknown Wave model: " + model);
  std::vector<std::string> names = {"Thumb CMC Flexion/Extension", "Thumb CMC Abduction/Adduction",
    "Thumb MCP Flexion/Extension", "Thumb MCP Abduction/Adduction", "Thumb DIP Flexion/Extension"};
  for (std::string finger : {"Index", "Middle", "Ring", "Pinky"}) {
    if (finger == "Pinky") names.push_back("Pinky CMC Flexion/Extension");
    for (const char* axis : {" MCP Flexion/Extension", " MCP Abduction/Adduction",
                             " PIP Flexion/Extension", " DIP Flexion/Extension"})
      names.push_back(finger + axis);
  }
  if (rows.size() != names.size()) throw std::runtime_error("Expected 22 joint calibration rows");
  std::vector<Joint> joints;
  for (size_t i = 0; i < names.size(); ++i) {
    auto row = rows[i];
    if (row.size() != 5 || row[0].as<std::string>() != names[i])
      throw std::runtime_error("Expected joint " + names[i]);
    Joint joint{names[i], row[1].as<float>() * rad, row[2].as<float>() * rad,
                row[3].as<float>() * rad};
    if (!std::isfinite(joint.low) || !std::isfinite(joint.high) ||
        !(joint.low <= joint.neutral && joint.neutral <= joint.high))
      throw std::runtime_error("Invalid bounds for " + joint.name);
    if (model == "W01" || i != 17) joints.push_back(joint);
  }
  return joints;
}

#ifdef ROBOLAB_WAVE_HARDWARE
void check(const sharpa::Error& error) {
  if (error.code != 0) throw std::runtime_error("Wave SDK code="+std::to_string(error.code)+": "+error.message);
}

class Device {
 public:
  std::string open(const std::string& side, const std::string& serial) {
    auto& manager = sharpa::SharpaWaveManager::get_instance();
    auto desired = side == "right" ? sharpa::HandSide::RIGHT : sharpa::HandSide::LEFT;
    const auto deadline = Clock::now() + std::chrono::seconds(4);
    do {
      std::vector<std::string> matches;
      for (const auto& info : manager.get_all_devices())
        if (info.device_type == sharpa::DeviceType::HAND && info.hand_side == desired &&
            (serial.empty() || serial == info.sn)) matches.push_back(info.sn);
      if (matches.size() > 1) throw std::runtime_error("Multiple matching Wave devices; specify --serial");
      if (matches.size() == 1) {
        sharpa::SharpaWaveConfig config;
        config.disable_tactile = true;
        config.disable_sync_time = true;
        auto& hand = manager.connect(matches.front(), config);
        hand_ = &hand;
        serial_ = matches.front();
        auto info = hand.get_device_info();
        if (info.sn != serial_ || info.hand_side != desired)
          throw std::runtime_error("Connected Wave identity mismatch");
        if (serial_.rfind("WAVE01", 0) == 0 || serial_.rfind("W01", 0) == 0) return "W01";
        if (serial_.rfind("WAVE02", 0) == 0 || serial_.rfind("W02", 0) == 0) return "W02";
        throw std::runtime_error("Unknown Wave model for serial " + serial_);
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
    } while (Clock::now() < deadline);
    throw std::runtime_error("No matching Wave discovered");
  }
  void configure(size_t joint_count, const std::vector<float>* initial = nullptr) {
    zero_feedforward_.assign(joint_count, 0.0f);
    check(hand_->set_control_mode(sharpa::ControlMode::MIT));
    const auto [error, mode] = hand_->get_control_mode();
    check(error);
    if (mode != sharpa::ControlMode::MIT) throw std::runtime_error("Wave did not enter MIT mode");
    check(hand_->set_speed_coeff(0.3f));
    check(hand_->set_current_coeff(0.6f));
    // Prime the SDK command before it becomes the device's control source.
    if (initial) write(*initial);
    claimed_ = true; // Also release if the source change succeeds but its reply is lost.
    check(hand_->set_control_source(sharpa::ControlSource::SDK));
    if (initial) {
      write(*initial);
      control_check_.start([this] { verify_holding_control(); });
    }
  }
  std::vector<float> position() {
    auto [error, angles] = hand_->get_joint_position_rad();
    check(error);
    return angles;
  }
  std::pair<std::vector<double>, uint64_t> feedback() {
    if (claimed_) control_check_.require_healthy();
    const auto s = hand_->get_states();
    // The SDK State angles are radians. Use one packet for angles + timestamp.
    const auto& angles = s.angles;
    const auto info = hand_->get_device_info();
    const int fault = static_cast<int>(info.status.error_code);
    // 0x0902 is the documented link-speed warning. Actual sample freshness is
    // still enforced; other faults revoke holding and propagate to the arm.
    if (fault != 0 && fault != 0x0902)
      throw std::runtime_error("Wave device fault=" + std::to_string(fault));
    const uint64_t stamp = s.time.host_recv_mono_us * 1000;
    if (!robo_lab::fresh_sample(stamp, nanos(Clock::now()), 300000000))
      throw std::runtime_error("Wave SDK feedback is stale or lacks a host monotonic timestamp");
    return {{angles.begin(), angles.end()}, stamp};
  }
  void write(const std::vector<float>& angles) {
    // Omit kp/kd so the firmware applies its per-joint MIT gains.
    check(hand_->set_mit_control(angles, zero_feedforward_, zero_feedforward_));
  }
  ~Device() { close(); }
  void close() {
    control_check_.stop(); // Join TCP queries before releasing/disconnecting hand_.
    if (!hand_) return;
    try {
      if (claimed_) check(hand_->set_control_source(sharpa::ControlSource::IDLE));
    } catch (const std::exception& e) { std::cerr << "wave release: " << e.what() << '\n'; }
    try { sharpa::SharpaWaveManager::get_instance().disconnect(serial_); }
    catch (const std::exception& e) { std::cerr << "wave disconnect: " << e.what() << '\n'; }
    hand_ = nullptr;
    claimed_ = false;
  }
 private:
  void verify_holding_control() {
    const auto [source_error,source]=hand_->get_control_source();
    check(source_error);
    if (source!=sharpa::ControlSource::SDK)
      throw std::runtime_error("Wave lost SDK control source");
    const auto [mode_error,mode]=hand_->get_control_mode();
    check(mode_error);
    if (mode!=sharpa::ControlMode::MIT)
      throw std::runtime_error("Wave lost MIT control mode");
    const auto [enable_error,enabled]=hand_->get_enable_state();
    check(enable_error);
    if (!enabled) throw std::runtime_error("Wave motors are not enabled");
  }
  sharpa::SharpaWave* hand_ = nullptr;
  robo_lab::WaveControlCheck control_check_;
  std::vector<float> zero_feedforward_;
  std::string serial_;
  bool claimed_ = false;
};
#endif

class WavePlugin final : public robo_lab::Plugin {
 public:
  bool initialize(const std::string& path) override {
    try {
      auto cfg = YAML::LoadFile(path);
      hold_current_ = cfg["mode"].as<std::string>("teleop") == "hold_current";
      if (cfg["mode"] && !hold_current_ && cfg["mode"].as<std::string>() != "teleop")
        throw std::runtime_error("Unknown Wave mode");
      if (hold_current_) return initialize_hold(cfg, path);
      side_ = setting("ROBOLAB_WAVE_SIDE", cfg, "side");
      if (side_ != "left" && side_ != "right") throw std::runtime_error("Expected side left or right");
      auto mode = setting("ROBOLAB_WAVE_DRY_RUN", cfg, "dry_run");
      if (mode != "true" && mode != "false") throw std::runtime_error("Invalid dry_run");
      dry_ = mode == "true";
      auto model = setting("ROBOLAB_WAVE_MODEL", cfg, "dry_run_model");
      timeout_ = std::chrono::milliseconds(cfg["timeout_ms"].as<int>());
      resume_ = cfg["resume_frames"].as<int>();
      speed_ = cfg["max_speed_deg_s"].as<float>() * rad;
      if (timeout_.count() <= 0 || resume_ <= 0 || !std::isfinite(speed_) || speed_ <= 0)
        throw std::runtime_error("Invalid Wave timing or speed");
      if (!dry_) {
#ifdef ROBOLAB_WAVE_HARDWARE
        model = device_.open(side_, setting("ROBOLAB_WAVE_SERIAL", cfg, "serial"));
#else
        throw std::runtime_error("Build with -DROBOLAB_BUILD_WAVE_HARDWARE=ON for live operation");
#endif
      }
      joints_ = layout(cfg["joints"], model);
      for (const auto& joint : joints_) position_.push_back(joint.neutral);
      bus_.initialize();
      auto topic = cfg["topic_prefix"].as<std::string>("wave") + "/" + side_ + "/joint_target";
      if (!bus_.subscribe(topic, [this](const auto&, const auto& payload) {
            std::lock_guard<std::mutex> lock(mutex_);
            replaced_ |= pending_.has_value();
            pending_ = payload;
            ready_.notify_one();
          })) throw std::runtime_error("Cannot subscribe to " + topic);
#ifdef ROBOLAB_WAVE_HARDWARE
      if (!dry_) device_.configure(joints_.size());
#endif
      std::cout << "wave: " << topic << " model=" << model << " control=MIT dry_run=" << dry_ << std::endl;
      return true;
    } catch (const std::exception& e) {
      std::cerr << "wave initialization: " << e.what() << std::endl;
      bus_.close();
      return false;
    }
  }

  void run() override {
    if (hold_current_) { run_hold(); return; }
    try {
      std::unique_lock<std::mutex> lock(mutex_);
      while (!stopping_) {
        if (!ready_.wait_for(lock, timeout_, [&] { return pending_ || stopping_; })) {
          reset();
          continue;
        }
        if (stopping_) break;
        auto payload = std::move(*pending_);
        pending_.reset();
        if (replaced_) reset();
        replaced_ = false;
        lock.unlock();
        process(payload);
        lock.lock();
      }
    } catch (const std::exception& e) {
      std::cerr << "wave: stopped after SDK error: " << e.what() << std::endl;
    }
    bus_.close();
#ifdef ROBOLAB_WAVE_HARDWARE
    device_.close();
#endif
  }

  void stop() override {
    std::lock_guard<std::mutex> lock(mutex_);
    stopping_ = true;
    ready_.notify_one();
  }

 private:
  bool initialize_hold(const YAML::Node& cfg, const std::string& path) {
    const auto profile_path = (std::filesystem::path(path).parent_path() /
                              cfg["payload_config"].as<std::string>()).lexically_normal();
    profile_ = robo_lab::ToolProfile::load(profile_path.string());
    side_ = profile_.side;
    // The guarded bringup deliberately does not inherit teleop environment
    // overrides (side/serial/dry-run) from another launch script.
    dry_ = cfg["dry_run"].as<bool>(false);
#ifndef ROBOLAB_WAVE_HARDWARE
    if (!dry_) throw std::runtime_error("Wave hardware support was not built");
#endif
    payload_model_ = std::make_unique<robo_lab::WavePayloadModel>(profile_.model_path);
    if (payload_model_->revision() != profile_.model_revision) throw std::runtime_error("Wave model revision mismatch");
    hold_error_rad_ = cfg["hold_error_rad"].as<double>(0.0872664626);
    timeout_ = std::chrono::milliseconds(cfg["timeout_ms"].as<int>(300));
    resume_ = cfg["resume_frames"].as<int>(3);
    if (!std::isfinite(hold_error_rad_) || hold_error_rad_ <= 0 || timeout_.count() <= 0 || resume_ <= 0)
      throw std::runtime_error("Invalid hold_current timing or tolerance");
    const auto prefix = cfg["topic_prefix"].as<std::string>("wave") + "/" + side_;
    state_topic_ = cfg["state_topic"].as<std::string>(prefix + "/state");
    payload_topic_ = cfg["payload_topic"].as<std::string>(prefix + "/tool_payload");
    if (dry_) {
      dry_initial_ = cfg["dry_run_initial_position_rad"].as<std::vector<double>>();
      if (!payload_model_->valid_posture(dry_initial_)) throw std::runtime_error("Invalid dry-run posture");
    }
    bus_.initialize();
    if (!bus_.is_open()) throw std::runtime_error("Cannot open Wave Zenoh session");
    // A test-only feedback source is impossible in live mode.
    if (cfg["test_feedback_topic"]) {
      if (!dry_) throw std::runtime_error("test_feedback_topic requires dry_run");
      test_feedback_ = true;
      if (!bus_.subscribe(cfg["test_feedback_topic"].as<std::string>(), [this](const auto&, const auto& bytes) {
        wave::HandState sample;
        if (!sample.ParseFromString(bytes)) return;
        std::lock_guard<std::mutex> lock(mutex_);
        test_sample_ = std::move(sample);
      })) throw std::runtime_error("Cannot subscribe to test feedback");
    }
    std::cout << "wave: mode=hold_current serial=" << profile_.serial << " dry_run=" << dry_ << '\n';
    return true;
  }

  std::pair<std::vector<double>, uint64_t> hold_feedback() {
    if (dry_) {
      if (!test_feedback_) return {dry_initial_, nanos(Clock::now())};
      std::lock_guard<std::mutex> lock(mutex_);
      if (!test_sample_ || !test_sample_->holding()) throw std::runtime_error("Test feedback unavailable");
      return {{test_sample_->position_rad().begin(), test_sample_->position_rad().end()}, test_sample_->monotonic_ns()};
    }
#ifdef ROBOLAB_WAVE_HARDWARE
    return device_.feedback();
#else
    throw std::runtime_error("No Wave hardware support");
#endif
  }

  void publish_hold(const std::vector<double>& measured, uint64_t stamp, bool holding, const std::string& detail) {
    wave::HandState msg;
    msg.set_side(profile_.side); msg.set_serial(profile_.serial); msg.set_model(profile_.model);
    msg.set_hold_session(hold_session_); msg.set_monotonic_ns(stamp);
    msg.set_holding(holding); msg.set_dry_run(dry_); msg.set_detail(detail);
    for (double q: measured) msg.add_position_rad(q);
    for (double q: held_) msg.add_held_position_rad(q);
    payload_.set_monotonic_ns(stamp); payload_.set_ready(holding);
    if (!bus_.publish(state_topic_,msg.SerializeAsString()) ||
        !bus_.publish(payload_topic_,payload_.SerializeAsString()))
      throw std::runtime_error("Cannot publish Wave holding state");
  }

  void run_hold() {
    while (!stopping_) {
      try {
#ifdef ROBOLAB_WAVE_HARDWARE
        if (!dry_ && device_.open(profile_.side,profile_.serial) != "W01")
          throw std::runtime_error("hold_current payload model requires W01");
#endif
        auto feedback = hold_feedback();
        if (!robo_lab::fresh_sample(feedback.second,nanos(Clock::now()),timeout_.count()*1000000ULL) ||
            !payload_model_->valid_posture(feedback.first)) throw std::runtime_error("Invalid initial Wave feedback");
        held_ = feedback.first;
        hold_session_ = nanos(Clock::now());
        payload_ = robo_lab::make_tool_payload(profile_,*payload_model_,held_,hold_session_,dry_);
        std::vector<float> target(held_.begin(),held_.end());
#ifdef ROBOLAB_WAVE_HARDWARE
        if (!dry_) device_.configure(target.size(),&target);
#endif
        int good=0, bad=0;
        uint64_t previous_stamp=0;
        while (!stopping_) {
          feedback = hold_feedback();
          if (!robo_lab::fresh_sample(feedback.second,nanos(Clock::now()),timeout_.count()*1000000ULL) ||
              !payload_model_->valid_posture(feedback.first)) throw std::runtime_error("Wave feedback lost or invalid");
          double error=0;
          for (size_t i=0;i<held_.size();++i) error=std::max(error,std::abs(held_[i]-feedback.first[i]));
          if (feedback.second!=previous_stamp) {
            previous_stamp=feedback.second;
            if (error>hold_error_rad_) { good=0; ++bad; } else { bad=0; good=std::min(good+1,resume_); }
          }
          if (bad>=resume_) throw std::runtime_error("Wave cannot maintain held posture");
#ifdef ROBOLAB_WAVE_HARDWARE
          if (!dry_) device_.write(target);
#endif
          publish_hold(feedback.first,feedback.second,good>=resume_,good>=resume_ ? "holding" : "settling");
          std::unique_lock<std::mutex> lock(mutex_);
          ready_.wait_for(lock,std::chrono::milliseconds(20),[&] {return stopping_.load();});
        }
      } catch (const std::exception& e) {
        try { publish_hold({},nanos(Clock::now()),false,e.what()); } catch (...) {}
        std::cerr << "wave hold_current: " << e.what() << '\n';
      }
#ifdef ROBOLAB_WAVE_HARDWARE
      device_.close();
#endif
      if (!stopping_) {
        std::unique_lock<std::mutex> lock(mutex_);
        ready_.wait_for(lock,std::chrono::seconds(1),[&] {return stopping_.load();});
      }
    }
    try { publish_hold({},nanos(Clock::now()),false,"stopped"); } catch (...) {}
    bus_.close();
  }

  void reset() {
    if (streak_ >= resume_) std::cout << "wave: tracking lost" << std::endl;
    streak_ = 0;
  }

  void process(const std::string& payload) {
    wave::JointTarget target;
    auto now = Clock::now();
    const auto limit = std::chrono::duration_cast<std::chrono::nanoseconds>(timeout_).count();
    if (!target.ParseFromString(payload) || target.side() != side_) { reset(); return; }
    auto stamp = target.frame_received_monotonic_ns();
    if (stamp <= last_stamp_ || stamp > nanos(now) || nanos(now) - stamp >= uint64_t(limit)) {
      reset(); return;
    }
    if (stamp - last_stamp_ >= uint64_t(limit)) reset();
    last_stamp_ = stamp;
    if (!target.tracking_valid()) { reset(); return; }
    const auto& angles = target.position_rad();
    if (std::any_of(angles.begin(), angles.end(), [](const auto& axis) { return !std::isfinite(axis.second); })) {
      reset(); return;
    }
    if (angles.size() != joints_.size() &&
        !(joints_.size() == 21 && angles.size() == 22 && angles.count("Pinky CMC Flexion/Extension"))) {
      reset(); return;
    }
    std::vector<float> desired;
    for (const auto& joint : joints_) {
      auto it = angles.find(joint.name);
      if (it == angles.end()) { reset(); return; }
      desired.push_back(std::clamp(it->second, joint.low, joint.high));
    }
    if (streak_ < resume_) {
      if (++streak_ < resume_) return;
#ifdef ROBOLAB_WAVE_HARDWARE
      if (!dry_) position_ = device_.position();
#endif
      if (position_.size() != joints_.size() ||
          !std::all_of(position_.begin(), position_.end(), [](float f) { return std::isfinite(f); }))
        throw std::runtime_error("Invalid Wave joint feedback");
      last_write_ = Clock::now();
      std::cout << "wave: tracking acquired" << std::endl;
    }
    now = Clock::now();
    if (nanos(now) - stamp >= uint64_t(limit)) { reset(); return; }
    const float step = speed_ * std::min(0.1f, std::chrono::duration<float>(now - last_write_).count());
    std::lock_guard<std::mutex> lock(mutex_);
    if (stopping_ || pending_) { reset(); return; }
    for (size_t i = 0; i < desired.size(); ++i)
      position_[i] += std::clamp(desired[i] - position_[i], -step, step);
    last_write_ = now;
#ifdef ROBOLAB_WAVE_HARDWARE
    if (!dry_) {
      device_.write(position_);
      if (!reported_live_write_) {
        reported_live_write_ = true;
        std::cout << "wave: SDK accepted first live MIT target (" << position_.size()
                  << " joints)" << std::endl;
      }
    }
#endif
    if (dry_) {
      std::ostringstream log;
      log << "wave: dry_run rad=[";
      for (size_t i = 0; i < position_.size(); ++i) log << (i ? "," : "") << position_[i];
      std::cout << log.str() << "]" << std::endl;
    }
  }
  std::mutex mutex_;
  std::condition_variable ready_;
  std::atomic<bool> stopping_{false};
  bool replaced_ = false, dry_ = true;
  bool hold_current_ = false, test_feedback_ = false;
  double hold_error_rad_ = 0.0872664626;
  robo_lab::ToolProfile profile_;
  std::unique_ptr<robo_lab::WavePayloadModel> payload_model_;
  std::vector<double> held_, dry_initial_;
  std::optional<wave::HandState> test_sample_;
  wave::ToolPayload payload_;
  uint64_t hold_session_ = 0;
  std::string state_topic_, payload_topic_;
  std::optional<std::string> pending_;
  std::string side_;
  std::vector<Joint> joints_;
  std::vector<float> position_;
  std::chrono::milliseconds timeout_{300};
  Clock::time_point last_write_;
  uint64_t last_stamp_ = 0;
  int resume_ = 3, streak_ = 0;
  float speed_ = 0;
#ifdef ROBOLAB_WAVE_HARDWARE
  Device device_;
  bool reported_live_write_ = false;
#endif
  robo_lab::MessageSystem bus_;
};
}  // namespace

extern "C" {
ROBO_LAB_PLUGIN_EXPORT robo_lab::Plugin* robo_lab_plugin_create() { return new WavePlugin(); }
ROBO_LAB_PLUGIN_EXPORT void robo_lab_plugin_destroy(robo_lab::Plugin* plugin) { delete plugin; }
}
