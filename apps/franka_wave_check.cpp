// Read-only: no control(), setLoad(), recovery, stop(), gripper or hand writes.
#include <franka/robot.h>
#include <franka/model.h>
#include <yaml-cpp/yaml.h>
#include "cartesian_control/jacobian_calculator.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

template <typename Values> void sequence(YAML::Emitter& out,const Values& values) {
  out << YAML::Flow << YAML::BeginSeq;
  for (double v:values) out << v;
  out << YAML::EndSeq;
}
int main(int argc,char** argv) {
  if (argc!=2 && argc!=3) {
    std::cerr << "Usage: franka_wave_check ROBOT_IP [panda_flange.yaml]\n"; return 2;
  }
  try {
    franka::Robot robot(argv[1]);
    const auto state=robot.readOnce();
    const bool empty=std::abs(state.m_ee)<1e-9 && std::all_of(state.I_ee.begin(),state.I_ee.end(),[](double x){return std::isfinite(x) && std::abs(x)<1e-9;});
    YAML::Emitter out;
    out.SetDoublePrecision(17);
    out << YAML::BeginMap << YAML::Key << "robot_ip" << YAML::Value << argv[1]
        << YAML::Key << "server_version" << YAML::Value << robot.serverVersion()
        << YAML::Key << "robot_mode" << YAML::Value << int(state.robot_mode)
        << YAML::Key << "empty_end_effector" << YAML::Value << empty
        << YAML::Key << "m_ee" << YAML::Value << state.m_ee
        << YAML::Key << "m_load" << YAML::Value << state.m_load
        << YAML::Key << "m_total" << YAML::Value << state.m_total;
    out << YAML::Key << "q" << YAML::Value; sequence(out,state.q);
    out << YAML::Key << "F_x_Cee" << YAML::Value; sequence(out,state.F_x_Cee);
    out << YAML::Key << "I_ee" << YAML::Value; sequence(out,state.I_ee);
    out << YAML::Key << "F_x_Cload" << YAML::Value; sequence(out,state.F_x_Cload);
    out << YAML::Key << "I_load" << YAML::Value; sequence(out,state.I_load);
    out << YAML::Key << "F_T_EE" << YAML::Value; sequence(out,state.F_T_EE);
    out << YAML::Key << "current_errors" << YAML::Value << static_cast<std::string>(state.current_errors);
    if (argc==3) {
      const auto cfg=YAML::LoadFile(argv[2]);
      robo_lab::JacobianCalculator kinematics;
      std::vector<std::array<double,4>> dh;
      for (const auto& row:cfg["dh_params"]) {
        if (row.size()!=4) throw std::runtime_error("Invalid DH configuration");
        dh.push_back({row[0].as<double>(),row[1].as<double>(),row[2].as<double>(),row[3].as<double>()});
      }
      kinematics.set_dh_params(dh);
      const auto offset=cfg["tool_offset"].as<std::vector<double>>();
      if (offset.size()!=7) throw std::runtime_error("Invalid tool offset");
      Eigen::Matrix4d tool=Eigen::Matrix4d::Identity();
      tool.block<3,1>(0,3)=Eigen::Vector3d(offset[0],offset[1],offset[2]);
      tool.block<3,3>(0,0)=Eigen::Quaterniond(offset[6],offset[3],offset[4],offset[5]).normalized().toRotationMatrix();
      const auto model=robot.loadModel();
      const auto expected=model.pose(franka::Frame::kFlange,state);
      const auto jacobian=model.zeroJacobian(franka::Frame::kFlange,state);
      const std::vector<double> q(state.q.begin(),state.q.end());
      const double fk_error=(kinematics.compute_ee_transform(q,tool)-Eigen::Map<const Eigen::Matrix4d>(expected.data())).cwiseAbs().maxCoeff();
      const double j_error=(kinematics.compute_jacobian(q,tool)-Eigen::Map<const Eigen::Matrix<double,6,7>>(jacobian.data())).cwiseAbs().maxCoeff();
      out << YAML::Key << "flange_fk_max_error" << YAML::Value << fk_error
          << YAML::Key << "flange_jacobian_max_error" << YAML::Value << j_error;
      out << YAML::Key << "O_T_flange" << YAML::Value; sequence(out,expected);
    }
    out << YAML::EndMap;
    std::cout << out.c_str() << '\n';
    return 0;
  } catch (const std::exception& e) {std::cerr << "Read-only Franka check failed: " << e.what() << '\n'; return 1;}
}
