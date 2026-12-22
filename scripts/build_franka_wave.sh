#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
test_enabled=OFF
[[ ${1:-} != --test ]] || test_enabled=ON
prefix_args=()
if [[ -d build/wave-deps/zenoh-c ]]; then
  prefix_args+=("-DCMAKE_PREFIX_PATH=$PWD/build/wave-deps/zenoh-c")
fi
/usr/bin/cmake -S . -B build "${prefix_args[@]}" \
  -DROBOLAB_BUILD_FRANKA=ON -DROBOLAB_BUILD_WAVE_HARDWARE=ON \
  -DROBOLAB_BUILD_KINECT=OFF -DROBOLAB_BUILD_ROS_BRIDGE=OFF -DROBOLAB_BUILD_TENSORRT=OFF \
  -DROBOLAB_BUILD_FRANKA_WAVE_TESTS="$test_enabled"
targets=(robo_lab_main franka_plugin wave_plugin keyboard_plugin cartesian_control_plugin franka_wave_check)
if [[ $test_enabled == ON ]]; then targets+=(franka_wave_core_test franka_wave_plugin_load_test); fi
/usr/bin/cmake --build build --target "${targets[@]}" -j "${ROBOLAB_BUILD_JOBS:-4}"
/usr/bin/protoc -I proto --python_out=python/robo_lab/proto_gen proto/franka.proto proto/wave.proto
/usr/bin/protoc -I proto --python_out=python/robo_lab/inference/proto proto/franka.proto
if [[ $test_enabled == ON ]]; then /usr/bin/ctest --test-dir build -R '^franka_wave_' --output-on-failure; fi
