#pragma once
#include <Eigen/Dense>
#include <array>
#include <string>
#include <vector>
#include "wave.pb.h"

namespace robo_lab {
uint64_t monotonic_ns();
bool fresh_sample(uint64_t stamp, uint64_t now, uint64_t timeout_ns);

struct ToolProfile {
  std::string serial, side, model, model_revision, model_path;
  bool mount_confirmed = false;
  Eigen::Matrix4d flange_T_model = Eigen::Matrix4d::Identity();
  static ToolProfile load(const std::string& path);
};

struct RigidPayload {
  double mass = 0;
  Eigen::Vector3d com = Eigen::Vector3d::Zero();
  Eigen::Matrix3d inertia = Eigen::Matrix3d::Zero();
};

class WavePayloadModel {
 public:
  explicit WavePayloadModel(const std::string& path);
  RigidPayload calculate(const std::vector<double>& q, const Eigen::Matrix4d& flange_T_model) const;
  bool valid_posture(const std::vector<double>& q) const;
  const std::string& revision() const { return revision_; }
 private:
  struct Link {
    int parent = -1, joint_index = -1;
    Eigen::Matrix4d parent_T_joint = Eigen::Matrix4d::Identity();
    Eigen::Vector3d axis = Eigen::Vector3d::UnitZ();
    RigidPayload body;
  };
  std::vector<Link> links_;
  std::array<double, 22> lower_{}, upper_{};
  std::string revision_;
};

wave::ToolPayload make_tool_payload(const ToolProfile&, const WavePayloadModel&,
                                   const std::vector<double>& q, uint64_t session, bool dry);
bool valid_tool_payload(const wave::ToolPayload&, const ToolProfile&, std::string* reason = nullptr);

// Used under the owner's non-real-time mutex. Invalid/fault messages revoke readiness.
class WaveInterlock {
 public:
  explicit WaveInterlock(ToolProfile profile, uint64_t timeout_ns = 300000000);
  void state(const wave::HandState&);
  void payload(const wave::ToolPayload&);
  bool ready(uint64_t now) const;
  uint64_t valid_until_ns() const;
  const wave::ToolPayload& payload() const { return payload_; }
 private:
  ToolProfile profile_;
  uint64_t timeout_ns_;
  wave::HandState state_;
  wave::ToolPayload payload_;
  uint64_t poisoned_session_ = 0;
  bool valid_state_ = false, valid_payload_ = false;
};
}  // namespace robo_lab
