#include "plugins/wave_payload.h"
#include <yaml-cpp/yaml.h>
#include <Eigen/Geometry>
#include <chrono>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <set>
#include <stdexcept>

namespace robo_lab {
namespace {
Eigen::Vector3d vec3(const YAML::Node& n) {
  if (!n.IsSequence() || n.size() != 3) throw std::runtime_error("Expected three finite numbers");
  Eigen::Vector3d v(n[0].as<double>(), n[1].as<double>(), n[2].as<double>());
  if (!v.allFinite()) throw std::runtime_error("Non-finite vector");
  return v;
}
Eigen::Matrix3d rotation(const Eigen::Vector3d& rpy) {
  return (Eigen::AngleAxisd(rpy.z(), Eigen::Vector3d::UnitZ()) *
          Eigen::AngleAxisd(rpy.y(), Eigen::Vector3d::UnitY()) *
          Eigen::AngleAxisd(rpy.x(), Eigen::Vector3d::UnitX())).toRotationMatrix();
}
bool valid_transform(const Eigen::Matrix4d& t) {
  const Eigen::Matrix3d r = t.block<3,3>(0,0);
  return t.allFinite() && (t.row(3) - Eigen::RowVector4d(0,0,0,1)).norm() < 1e-9 &&
         (r.transpose()*r - Eigen::Matrix3d::Identity()).norm() < 1e-8 &&
         std::abs(r.determinant() - 1) < 1e-8;
}
bool valid_inertia(const Eigen::Matrix3d& i) {
  if (!i.allFinite() || (i-i.transpose()).norm() > 1e-9) return false;
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(i);
  const auto e = solver.eigenvalues();
  return solver.info() == Eigen::Success && e.minCoeff() >= -1e-10 && e[2] <= e[0]+e[1]+1e-9;
}
Eigen::Matrix3d shift(const Eigen::Vector3d& d) {
  return d.squaredNorm() * Eigen::Matrix3d::Identity() - d*d.transpose();
}
template <typename V> bool finite_values(const V& v) {
  for (double x : v) if (!std::isfinite(x)) return false;
  return true;
}
}  // namespace

uint64_t monotonic_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::steady_clock::now().time_since_epoch()).count();
}
bool fresh_sample(uint64_t stamp, uint64_t now, uint64_t timeout_ns) {
  return stamp != 0 && stamp <= now && now-stamp < timeout_ns;
}

ToolProfile ToolProfile::load(const std::string& path) {
  const auto cfg = YAML::LoadFile(path);
  ToolProfile p;
  p.serial = cfg["device"]["serial"].as<std::string>();
  p.side = cfg["device"]["side"].as<std::string>();
  p.model = cfg["device"]["model"].as<std::string>();
  p.model_revision = cfg["model_revision"].as<std::string>();
  p.model_path = (std::filesystem::path(path).parent_path() /
                  cfg["dynamics_file"].as<std::string>()).lexically_normal().string();
  p.mount_confirmed = cfg["mount"]["confirmed"].as<bool>(false);
  if (p.serial.empty() || p.side != "right" || p.model != "W01")
    throw std::runtime_error("Wave payload profile requires a specific W01 right-hand serial");
  const auto mount = cfg["mount"]["flange_T_model"];
  if (!p.mount_confirmed || !mount.IsSequence() || mount.size() != 16 ||
      cfg["mount"]["evidence"].as<std::string>("").empty())
    throw std::runtime_error("Wave mounting transform is unconfirmed: verify Panda flange -> model flange and fill mount.flange_T_model (16 column-major values), then set mount.confirmed=true");
  for (int i=0; i<16; ++i) p.flange_T_model.data()[i] = mount[i].as<double>();
  if (!valid_transform(p.flange_T_model)) throw std::runtime_error("Invalid Wave mounting transform");
  return p;
}

WavePayloadModel::WavePayloadModel(const std::string& path) {
  const auto cfg = YAML::LoadFile(path);
  revision_ = cfg["revision"].as<std::string>();
  if (cfg["limits"].size()!=22) throw std::runtime_error("Wave model requires 22 joint limits");
  for (size_t i=0;i<22;++i) {
    lower_[i]=cfg["limits"][i][0].as<double>(); upper_[i]=cfg["limits"][i][1].as<double>();
    if (!std::isfinite(lower_[i]) || !std::isfinite(upper_[i]) || lower_[i]>upper_[i])
      throw std::runtime_error("Invalid Wave joint limit");
  }
  std::set<int> joints;
  for (const auto& row : cfg["links"]) {
    Link link;
    link.parent=row["parent"].as<int>(); link.joint_index=row["joint_index"].as<int>();
    if ((links_.empty() ? link.parent!=-1 : link.parent<0 || link.parent>=int(links_.size())) ||
        link.joint_index < -1 || link.joint_index>=22)
      throw std::runtime_error("Invalid ordered Wave kinematic tree");
    if (link.joint_index>=0 && !joints.insert(link.joint_index).second)
      throw std::runtime_error("Duplicate Wave joint");
    link.parent_T_joint.block<3,3>(0,0)=rotation(vec3(row["rpy"]));
    link.parent_T_joint.block<3,1>(0,3)=vec3(row["xyz"]);
    link.axis=vec3(row["axis"]);
    if (std::abs(link.axis.norm()-1)>1e-8) throw std::runtime_error("Invalid joint axis");
    link.body.mass=row["mass"].as<double>(); link.body.com=vec3(row["com"]);
    const auto v=row["inertia"];
    if (v.size()!=6 || !std::isfinite(link.body.mass) || link.body.mass<0)
      throw std::runtime_error("Invalid link inertial data");
    link.body.inertia << v[0].as<double>(),v[1].as<double>(),v[2].as<double>(),
                         v[1].as<double>(),v[3].as<double>(),v[4].as<double>(),
                         v[2].as<double>(),v[4].as<double>(),v[5].as<double>();
    if (!valid_inertia(link.body.inertia)) throw std::runtime_error("Non-physical link inertia");
    const auto r=rotation(vec3(row["inertial_rpy"]));
    link.body.inertia=r*link.body.inertia*r.transpose();
    links_.push_back(link);
  }
  if (joints.size()!=22) throw std::runtime_error("Missing Wave joints");
}

bool WavePayloadModel::valid_posture(const std::vector<double>& q) const {
  if (q.size()!=22) return false;
  for (size_t i=0;i<22;++i)
    if (!std::isfinite(q[i]) || q[i]<lower_[i]-1e-4 || q[i]>upper_[i]+1e-4) return false;
  return true;
}

RigidPayload WavePayloadModel::calculate(const std::vector<double>& q, const Eigen::Matrix4d& mount) const {
  if (!valid_posture(q) || !valid_transform(mount)) throw std::runtime_error("Invalid Wave posture or mounting transform");
  std::vector<Eigen::Matrix4d> transforms;
  std::vector<Eigen::Vector3d> centers;
  RigidPayload total;
  for (const auto& link : links_) {
    Eigen::Matrix4d t=(link.parent<0 ? mount : transforms[link.parent])*link.parent_T_joint;
    if (link.joint_index>=0) {
      Eigen::Matrix4d joint=Eigen::Matrix4d::Identity();
      joint.block<3,3>(0,0)=Eigen::AngleAxisd(q[link.joint_index],link.axis).toRotationMatrix();
      t*=joint;
    }
    transforms.push_back(t);
    centers.push_back(t.block<3,3>(0,0)*link.body.com+t.block<3,1>(0,3));
    total.mass+=link.body.mass; total.com+=link.body.mass*centers.back();
  }
  if (total.mass<=0) throw std::runtime_error("Empty Wave payload");
  total.com/=total.mass;
  for (size_t i=0;i<links_.size();++i) {
    const Eigen::Matrix3d r=transforms[i].block<3,3>(0,0);
    total.inertia+=r*links_[i].body.inertia*r.transpose()+links_[i].body.mass*shift(centers[i]-total.com);
  }
  if (!valid_inertia(total.inertia)) throw std::runtime_error("Invalid aggregate inertia");
  return total;
}

wave::ToolPayload make_tool_payload(const ToolProfile& p, const WavePayloadModel& model,
                                   const std::vector<double>& q, uint64_t session, bool dry) {
  if (model.revision()!=p.model_revision) throw std::runtime_error("Wave model revision mismatch");
  const auto body=model.calculate(q,p.flange_T_model);
  wave::ToolPayload msg;
  msg.set_side(p.side); msg.set_serial(p.serial); msg.set_model(p.model);
  msg.set_hold_session(session); msg.set_monotonic_ns(monotonic_ns());
  msg.set_ready(true); msg.set_dry_run(dry); msg.set_mass_kg(body.mass);
  for (int i=0;i<3;++i) msg.add_flange_com_m(body.com[i]);
  for (int i=0;i<9;++i) msg.add_inertia_kg_m2(body.inertia.data()[i]);
  for (int i=0;i<16;++i) msg.add_flange_t_model(p.flange_T_model.data()[i]);
  for (double v:q) msg.add_held_position_rad(v);
  msg.set_model_revision(model.revision()); msg.set_mount_confirmed(p.mount_confirmed);
  return msg;
}

bool valid_tool_payload(const wave::ToolPayload& p, const ToolProfile& expected, std::string* reason) {
  const auto reject=[&](const char* s) { if(reason) *reason=s; return false; };
  if (!p.ready() || p.dry_run() || !p.mount_confirmed() || !p.hold_session() ||
      p.serial()!=expected.serial || p.side()!=expected.side || p.model()!=expected.model ||
      p.model_revision()!=expected.model_revision) return reject("identity, readiness or model mismatch");
  if (p.flange_com_m_size()!=3 || p.inertia_kg_m2_size()!=9 || p.flange_t_model_size()!=16 ||
      p.held_position_rad_size()!=22 || !finite_values(p.flange_com_m()) ||
      !finite_values(p.held_position_rad()) || !std::isfinite(p.mass_kg()) || p.mass_kg()<=0 || p.mass_kg()>3)
    return reject("invalid payload dimensions or mass");
  Eigen::Map<const Eigen::Matrix3d> inertia(p.inertia_kg_m2().data());
  Eigen::Map<const Eigen::Matrix4d> mount(p.flange_t_model().data());
  if (!valid_inertia(inertia) || !valid_transform(mount) ||
      (mount-expected.flange_T_model).norm()>1e-9) return reject("invalid inertia or installation transform");
  return true;
}

WaveInterlock::WaveInterlock(ToolProfile profile,uint64_t timeout)
    : profile_(std::move(profile)),timeout_ns_(timeout) {}
void WaveInterlock::state(const wave::HandState& s) {
  if (s.hold_session()<state_.hold_session()) return;
  if (s.hold_session()==state_.hold_session() && s.monotonic_ns()<state_.monotonic_ns()) return;
  state_=s;
  valid_state_=s.holding() && !s.dry_run() && s.hold_session()!=0 && s.serial()==profile_.serial &&
    s.side()==profile_.side && s.model()==profile_.model && s.position_rad_size()==22 &&
    s.held_position_rad_size()==22 && finite_values(s.position_rad()) && finite_values(s.held_position_rad());
}
void WaveInterlock::payload(const wave::ToolPayload& p) {
  if (p.hold_session()<payload_.hold_session()) return;
  if (p.hold_session()==payload_.hold_session() && p.monotonic_ns()<payload_.monotonic_ns()) return;
  // A session's rigid payload is immutable, except for readiness and timestamps.
  if (payload_.hold_session()==p.hold_session() && payload_.held_position_rad_size()==22) {
    auto old=payload_, next=p;
    old.clear_monotonic_ns(); next.clear_monotonic_ns(); old.clear_ready(); next.clear_ready();
    if (old.SerializeAsString()!=next.SerializeAsString()) {
      poisoned_session_=p.hold_session(); valid_payload_=false; return;
    }
  }
  payload_=p;
  valid_payload_=p.hold_session()!=poisoned_session_ && valid_tool_payload(p,profile_);
}
bool WaveInterlock::ready(uint64_t now) const {
  if (!valid_state_ || !valid_payload_ || !fresh_sample(state_.monotonic_ns(),now,timeout_ns_) ||
      !fresh_sample(payload_.monotonic_ns(),now,timeout_ns_) || state_.hold_session()!=payload_.hold_session()) return false;
  for (int i=0;i<22;++i)
    if (std::abs(state_.held_position_rad(i)-payload_.held_position_rad(i))>1e-6) return false;
  return true;
}
uint64_t WaveInterlock::valid_until_ns() const {
  return std::min(state_.monotonic_ns(),payload_.monotonic_ns())+timeout_ns_;
}
}  // namespace robo_lab
