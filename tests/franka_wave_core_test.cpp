#include "plugins/wave_payload.h"
#include "plugins/arm_control_session.h"
#include "plugins/franka_load_readback.h"
#include "plugins/wave_control_check.h"
#include "cartesian_control/cartesian_controller.h"
#include <yaml-cpp/yaml.h>
#include <Eigen/Geometry>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <unistd.h>
#include <atomic>

using namespace robo_lab;
namespace fs=std::filesystem;
void require(bool ok,const std::string& message) { if (!ok) throw std::runtime_error(message); }
template<class F> void rejects(F f,const std::string& message) {
  bool rejected=false;
  try { f(); } catch (const std::exception&) { rejected=true; }
  require(rejected,message);
}
void save(const fs::path& path,const YAML::Node& data) { std::ofstream(path)<<data; }

int main(int argc,char** argv) {
  fs::path temporary=fs::temp_directory_path()/std::string("franka-wave-core-"+std::to_string(getpid()));
  fs::create_directories(temporary);
  try {
    require(argc==2,"repository root argument required");
    const fs::path root=argv[1];
    const auto model_path=root/"assets/wave_w01_right/dynamics.yaml";
    WavePayloadModel model(model_path.string());
    std::vector<double> zero(22,0);
    const Eigen::Matrix4d identity=Eigen::Matrix4d::Identity();
    const auto body=model.calculate(zero,identity);
    require(std::abs(body.mass-1.309765)<1e-9,"official mass sum");
    Eigen::Matrix4d mount=identity;
    const Eigen::Matrix3d r=Eigen::AngleAxisd(.73,Eigen::Vector3d(1,2,3).normalized()).toRotationMatrix();
    mount.block<3,3>(0,0)=r; mount.block<3,1>(0,3)=Eigen::Vector3d(.1,.2,.3);
    const auto moved=model.calculate(zero,mount);
    require((moved.com-r*body.com-mount.block<3,1>(0,3)).norm()<1e-12,"COM frame transformation");
    require((moved.inertia-r*body.inertia*r.transpose()).norm()<1e-12,"inertia rotates about COM without translation shift");
    auto flexed=zero; flexed[7]=.7;
    require((model.calculate(flexed,identity).com-body.com).norm()>1e-5,"posture changes aggregate COM");
    auto invalid=zero; invalid[0]=std::numeric_limits<double>::quiet_NaN();
    rejects([&]{model.calculate(invalid,identity);},"nonfinite posture rejected");
    invalid[0]=-.213;
    rejects([&]{model.calculate(invalid,identity);},"out-of-model posture rejected without clamping");
    auto reflected=identity; reflected(0,0)=-1;
    rejects([&]{model.calculate(zero,reflected);},"reflected frame rejected");

    auto fixture=YAML::LoadFile(model_path.string());
    for (auto row:fixture["links"]) {
      row["mass"]=0; row["com"]=std::vector<double>{0,0,0};
      row["inertia"]=std::vector<double>{0,0,0,0,0,0};
      row["inertial_rpy"]=std::vector<double>{0,0,0};
    }
    for (int i=0;i<2;++i) {
      auto row=fixture["links"][i]; row["mass"]=1;
      row["xyz"]=std::vector<double>{2.0*i,0,0}; row["rpy"]=std::vector<double>{0,0,0};
      row["inertia"]=std::vector<double>{.1,0,0,.2,0,.3};
    }
    save(temporary/"two-bodies.yaml",fixture);
    const auto pair=WavePayloadModel((temporary/"two-bodies.yaml").string()).calculate(zero,identity);
    require(std::abs(pair.mass-2)<1e-12 && (pair.com-Eigen::Vector3d(1,0,0)).norm()<1e-12,"two-body center of mass");
    require((pair.inertia-Eigen::Vector3d(.2,2.4,2.6).asDiagonal().toDenseMatrix()).norm()<1e-12,"parallel-axis theorem");

    const auto production_path=root/"config/tools/wave_w01_right.yaml";
    const auto production=ToolProfile::load(production_path.string());
    require((production.flange_T_model*Eigen::Vector4d(-.025,0,0,1)-
             Eigen::Vector4d(0,.025,0,1)).norm()<1e-12,"aligned locating holes map model -X to Panda +Y");
    require((production.flange_T_model*Eigen::Vector4d(0,0,1,0)-
             Eigen::Vector4d(0,0,1,0)).norm()<1e-12,"installed hand normal points along Panda +Z");
    require(production.flange_T_model.block<3,1>(0,3).norm()<1e-12,"direct mount does not duplicate modeled wrist offset");
    auto unconfirmed=YAML::LoadFile(production_path.string());
    unconfirmed["mount"]["confirmed"]=false;
    save(temporary/"unconfirmed.yaml",unconfirmed);
    rejects([&]{ToolProfile::load((temporary/"unconfirmed.yaml").string());},"unconfirmed mount must block");
    unconfirmed["mount"]["confirmed"]=true;
    unconfirmed["mount"]["evidence"]="";
    save(temporary/"unconfirmed.yaml",unconfirmed);
    rejects([&]{ToolProfile::load((temporary/"unconfirmed.yaml").string());},"missing installation evidence must block");

    LoadReadback expected_load{body.mass,body.mass,{body.com[0],body.com[1],body.com[2]}, {}};
    std::copy(body.inertia.data(),body.inertia.data()+9,expected_load.inertia.begin());
    int readbacks=0;
    require(wait_for_load_readback(expected_load,[&] {
      return ++readbacks<3 ? LoadReadback{} : expected_load;
    },[] {return false;}),"delayed UDP load update eventually verifies without another setLoad");
    require(readbacks==3,"old load packets do not cause an immediate mismatch failure");
    auto wrong_load=expected_load; wrong_load.com[0]+=.001;
    rejects([&] {wait_for_load_readback(expected_load,[&] {return wrong_load;},[] {return false;},
                                       std::chrono::milliseconds(15));},"persistent wrong COM still times out");
    wrong_load=expected_load; wrong_load.inertia[1]+=1e-5;
    require(!load_readback_matches(wrong_load,expected_load),"wrong inertia still rejected");
    wrong_load=expected_load; wrong_load.mass=std::numeric_limits<double>::quiet_NaN();
    require(!load_readback_matches(wrong_load,expected_load),"nonfinite readback never verifies");
    readbacks=0;
    require(!wait_for_load_readback(expected_load,[&] {++readbacks; return expected_load;},[] {return true;}),
            "stop cancels load readback wait");
    require(readbacks==0,"cancelled load check does not perform I/O");
    std::cout<<"PASS delayed load readback, wrong values, deadline and cancellation\n";

    {
      std::atomic<int> queries{0};
      std::atomic<bool> entered{false},release{false};
      WaveControlCheck control_check;
      struct ReleaseOnExit {std::atomic<bool>& flag; ~ReleaseOnExit(){flag=true;}} release_on_exit{release};
      control_check.start([&] {
        if (++queries==1) return; // synchronous initial verification
        entered=true;
        while (!release) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        throw std::runtime_error("simulated control source lost");
      });
      const auto wait_deadline=std::chrono::steady_clock::now()+std::chrono::seconds(1);
      while (!entered && std::chrono::steady_clock::now()<wait_deadline) std::this_thread::yield();
      require(entered,"background status request started");
      // This call must finish while the simulated TCP request is still blocked.
      control_check.require_healthy();
      rejects([&] {control_check.require_healthy(monotonic_ns()+500000000);},
              "blocked TCP verifier cannot keep control healthy beyond 500 ms");
      release=true;
      bool reported=false;
      while (std::chrono::steady_clock::now()<wait_deadline && !reported) {
        try {control_check.require_healthy();}
        catch(const std::exception& e) {reported=std::string(e.what()).find("simulated control source lost")!=std::string::npos;}
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
      require(reported,"background verification failure reaches holding loop");
      control_check.stop();
      rejects([&] {control_check.require_healthy();},"stopped control verification is unhealthy");
    }
    std::cout<<"PASS nonblocking Wave status verification, expiry, faults and shutdown\n";
    ToolProfile profile;
    profile.serial="TEST-W01"; profile.side="right"; profile.model="W01";
    profile.mount_confirmed=true; profile.model_revision=model.revision(); profile.flange_T_model=identity;
    auto payload=make_tool_payload(profile,model,zero,10,false);
    const uint64_t now=monotonic_ns(); payload.set_monotonic_ns(now);
    require(valid_tool_payload(payload,profile),"valid payload");
    auto dry=payload; dry.set_dry_run(true);
    require(!valid_tool_payload(dry,profile),"live interlock rejects simulation payload");
    auto bad=payload; bad.set_inertia_kg_m2(0,-1);
    require(!valid_tool_payload(bad,profile),"nonphysical inertia rejected");
    wave::HandState state;
    state.set_serial(profile.serial); state.set_side("right"); state.set_model("W01");
    state.set_holding(true); state.set_hold_session(10); state.set_monotonic_ns(now);
    for (double q:zero) {state.add_position_rad(q); state.add_held_position_rad(q);}
    WaveInterlock gate(profile);
    gate.state(state); gate.payload(payload);
    require(gate.ready(now),"matching fresh state and payload ready");
    require(gate.valid_until_ns()==now+300000000,"RT watchdog expires from actual samples, not publisher time");
    require(!gate.ready(now+300000000),"timeout boundary revokes readiness");
    require(!gate.ready(now-1),"future samples rejected");
    auto fault=state; fault.set_holding(false); fault.set_monotonic_ns(now+1);
    gate.state(fault); require(!gate.ready(now+1),"holding failure revokes readiness");
    gate.state(state); require(!gate.ready(now+1),"old healthy sample cannot undo fault");
    state.set_monotonic_ns(now+2); gate.state(state);
    require(gate.ready(now+2),"fresh same-posture feedback can recover");
    auto changed=payload; changed.set_mass_kg(1.5); changed.set_monotonic_ns(now+3);
    gate.payload(changed); gate.payload(changed);
    require(!gate.ready(now+3),"mutated payload poisons entire hold session");
    payload.set_monotonic_ns(now+4); gate.payload(payload);
    require(!gate.ready(now+4),"old payload cannot resurrect poisoned session");
    payload.set_hold_session(11); state.set_hold_session(11); state.set_monotonic_ns(now+4);
    gate.payload(payload); require(!gate.ready(now+4),"new session requires matching state");
    gate.state(state); require(gate.ready(now+4),"new verified session recovers");
    state.set_held_position_rad(0,.01); state.set_monotonic_ns(now+5); gate.state(state);
    require(!gate.ready(now+5),"held posture mismatch blocks");
    require(!fresh_sample(0,now,300000000),"zero timestamp rejected");
    std::cout<<"PASS payload aggregation, frames, limits, identity, freshness and immutable sessions\n";

    ArmControlSession session;
    using P=ArmControlSession::Phase;
    session.reset(true,100);
    require(session.phase()==P::kStandby,"current-position startup does not go home");
    require(!session.advance(true,false),"no automatic motion enable");
    require(session.advance(true,true) && session.phase()==P::kInference && session.epoch()==101,"F2 enables new epoch");
    require(session.advance(false,false) && session.phase()==P::kStandby,"Wave loss pauses arm");
    require(!session.advance(false,true),"F2 while unhealthy discarded");
    require(!session.advance(true,false),"recovery never resumes motion automatically");
    require(session.advance(true,true),"explicit F2 after recovery");
    require(session.advance(true,true) && session.phase()==P::kStandby,"F2 pause");
    // Drive the actual session FSM with the actual Wave gate; stale feedback
    // must pause even when its publisher has stopped executing altogether.
    WaveInterlock watchdog(profile);
    state.set_hold_session(11); state.set_held_position_rad(0,0); state.set_monotonic_ns(now);
    payload.set_hold_session(11); payload.set_monotonic_ns(now);
    watchdog.state(state); watchdog.payload(payload);
    require(session.advance(watchdog.ready(now),true),"verified Wave enables arm");
    require(session.advance(now+300000000<watchdog.valid_until_ns(),false) && session.phase()==P::kStandby,
            "RT watchdog pauses arm without another publisher update");
    state.set_monotonic_ns(now+400000000); payload.set_monotonic_ns(now+400000000);
    watchdog.state(state); watchdog.payload(payload);
    require(!session.advance(watchdog.ready(now+400000000),false),"freshness recovery still requires F2");
    session.reset(true,200); require(session.phase()==P::kStandby,"rebuilt control session starts paused");
    session.reset(false,300);
    require(session.advance(true,true) && session.phase()==P::kGoHome,"legacy homing retained");
    require(session.advance(true,false,true) && session.phase()==P::kStandby,"legacy homing completes");
    std::cout<<"PASS arm startup, fault, manual resume and epoch transitions\n";

    const auto kinematics=YAML::LoadFile((root/"config/cartesian_control/panda_flange.yaml").string());
    std::vector<std::array<double,4>> dh;
    for (auto row:kinematics["dh_params"]) dh.push_back(row.as<std::array<double,4>>());
    JacobianCalculator fk; fk.set_dh_params(dh);
    auto tool=identity; tool(2,3)=.107;
    const auto home=fk.compute_ee_transform(std::vector<double>(7,0),tool);
    require((home.block<3,1>(0,3)-Eigen::Vector3d(.088,0,.926)).norm()<1e-10,"Panda flange q=0 reference");
    require((home.block<3,3>(0,0)-Eigen::Vector3d(1,-1,-1).asDiagonal().toDenseMatrix()).norm()<1e-10,"Panda flange reference orientation");
    std::vector<double> q={-.24,-.38,.28,-2.2,.073,2.0,.73};
    auto analytic=fk.compute_jacobian(q,tool);
    const auto pose=fk.compute_ee_transform(q,tool);
    for (size_t i=0;i<7;++i) {
      auto plus=q,minus=q; plus[i]+=1e-6; minus[i]-=1e-6;
      const auto a=fk.compute_ee_transform(plus,tool),b=fk.compute_ee_transform(minus,tool);
      Eigen::Matrix<double,6,1> numeric;
      numeric.head<3>()=(a.block<3,1>(0,3)-b.block<3,1>(0,3))/2e-6;
      const Eigen::Matrix3d skew=(a.block<3,3>(0,0)-b.block<3,3>(0,0))/2e-6*pose.block<3,3>(0,0).transpose();
      numeric.tail<3>()=Eigen::Vector3d(skew(2,1),skew(0,2),skew(1,0));
      require((numeric-analytic.col(i)).norm()<1e-8,"finite difference flange Jacobian");
    }
    CartesianController controller; controller.set_dh_params(dh); controller.set_tool_offset(tool);
    controller.set_joint_limits(kinematics["joint_lower"].as<std::vector<double>>(),kinematics["joint_upper"].as<std::vector<double>>());
    std::vector<double> out;
    for (int axis=0;axis<6;++axis) for (int sign:{-1,1}) {
      controller.seed_target(q);
      std::array<double,6> step{}; step[axis]=sign*(axis<3 ? .001 : .02);
      require(controller.apply_dpose(step,&out),"DLS step succeeds");
      Eigen::VectorXd delta(7); for (int i=0;i<7;++i) delta[i]=out[i]-q[i];
      require(sign*(analytic*delta)[axis]>0,"DLS positive/negative direction response");
      require(delta.cwiseAbs().maxCoeff()<=.05+1e-12,"DLS joint step cap");
    }
    controller.seed_target(q);
    std::array<double,6> nan{}; nan[0]=std::numeric_limits<double>::quiet_NaN();
    require(!controller.apply_dpose(nan,&out) && controller.q_target()==q,"nonfinite input leaves target unchanged");
    auto shifted=q; shifted[0]+=.2; controller.seed_target(shifted);
    require(controller.q_target()==shifted,"resume seed discards prior target");
    std::cout<<"PASS Panda flange FK, numeric Jacobian, DLS directions, limits and rebasing\n";
    fs::remove_all(temporary);
    return 0;
  } catch (const std::exception& error) {
    std::cerr<<"FAIL: "<<error.what()<<'\n'; fs::remove_all(temporary); return 1;
  }
}
