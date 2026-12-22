# yaml-cpp is resolved in parent src/CMakeLists.txt

if(ROBOLAB_BUILD_FRANKA OR ROBOLAB_BUILD_GRIPPER_TESTS)
  add_library(robotiq_gripper STATIC robotiq_gripper.cpp)
  target_include_directories(robotiq_gripper PUBLIC "${CMAKE_SOURCE_DIR}/include")
  target_compile_features(robotiq_gripper PUBLIC cxx_std_17)
  target_link_libraries(robotiq_gripper PUBLIC Threads::Threads)
  set_target_properties(robotiq_gripper PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()

# Hardware-free tests exercise the same worker compiled into the plugin.
if(ROBOLAB_BUILD_GRIPPER_TESTS)
  find_package(GTest REQUIRED)
  add_executable(gripper_worker_test ../../tests/gripper_worker_test.cpp gripper_worker.cpp)
  target_include_directories(gripper_worker_test PRIVATE "${CMAKE_SOURCE_DIR}/include")
  target_link_libraries(gripper_worker_test PRIVATE GTest::GTest Threads::Threads)
  target_compile_features(gripper_worker_test PRIVATE cxx_std_17)
  add_test(NAME gripper_worker COMMAND gripper_worker_test)
  add_executable(robotiq_gripper_test ../../tests/robotiq_gripper_test.cpp gripper_worker.cpp)
  target_link_libraries(robotiq_gripper_test PRIVATE robotiq_gripper GTest::GTest util)
  add_test(NAME robotiq_gripper COMMAND robotiq_gripper_test)
  set_tests_properties(robotiq_gripper PROPERTIES TIMEOUT 30)
endif()

find_package(Eigen3 REQUIRED)

add_library(robo_lab_wave_support STATIC wave_payload.cpp)
target_include_directories(robo_lab_wave_support PUBLIC "${CMAKE_SOURCE_DIR}/include")
target_link_libraries(robo_lab_wave_support PUBLIC robo_lab_proto Eigen3::Eigen yaml-cpp::yaml-cpp Threads::Threads)
set_target_properties(robo_lab_wave_support PROPERTIES POSITION_INDEPENDENT_CODE ON)

# Franka plugin
if(ROBOLAB_BUILD_FRANKA)
  add_library(franka_plugin MODULE franka_plugin.cpp franka_wave_support.cpp gripper_worker.cpp)


  target_include_directories(franka_plugin PRIVATE
  "${CMAKE_SOURCE_DIR}/include"
  "${EIGEN3_INCLUDE_DIRS}")

  target_link_libraries(franka_plugin PRIVATE
          robo_lab
          robo_lab_proto
          yaml-cpp::yaml-cpp
          Franka::Franka
          robotiq_gripper
          Eigen3::Eigen
          robo_lab_wave_support
          )

  # Plugin is dlopen'd; it must resolve MessageSystem etc. from the same librobo_lab.so as the executable.
  set_target_properties(
    franka_plugin
    PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/plugins"
               OUTPUT_NAME "franka_plugin"
               POSITION_INDEPENDENT_CODE ON
               BUILD_RPATH "${CMAKE_BINARY_DIR}/src;$<TARGET_FILE_DIR:franka>")

  target_compile_features(franka_plugin PRIVATE cxx_std_17)
endif()

# Kinect plugin
if(ROBOLAB_BUILD_KINECT)
  add_library(
    kinect_plugin
    MODULE
    kinect_plugin.cpp
    ${CMAKE_SOURCE_DIR}/third_party/libfreenect2/examples/viewer.cpp
    ${CMAKE_SOURCE_DIR}/third_party/libfreenect2/src/flextGL.cpp
  )
  # libfreenect2 uses directory-scoped include_directories(); that often does not populate
  # INTERFACE_INCLUDE_DIRECTORIES, so linking freenect2 alone may not add its headers for consumers.
  # what a piece of shit
  # lucky dudes who are using realsense
  set(_robo_freenect2_src "${CMAKE_SOURCE_DIR}/third_party/libfreenect2")
  set(_robo_freenect2_bin "${CMAKE_BINARY_DIR}/third_party/libfreenect2")
  target_include_directories(
    kinect_plugin
    PRIVATE "${CMAKE_SOURCE_DIR}/include"
            "${_robo_freenect2_src}/include"
            "${_robo_freenect2_src}/src"
            "${_robo_freenect2_bin}")

  target_link_libraries(kinect_plugin PRIVATE robo_lab robo_lab_proto yaml-cpp::yaml-cpp freenect2)

  set_target_properties(
    kinect_plugin
    PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/plugins"
               OUTPUT_NAME "kinect_plugin"
               POSITION_INDEPENDENT_CODE ON
               BUILD_RPATH "${CMAKE_BINARY_DIR}/src;$<TARGET_FILE_DIR:freenect2>")

  target_compile_features(kinect_plugin PRIVATE cxx_std_17)
endif()

if(ROBOLAB_BUILD_KINECT_TESTS)
  find_package(GTest REQUIRED)
  add_executable(kinect_sampling_test ../../tests/kinect_sampling_test.cpp)
  target_include_directories(kinect_sampling_test PRIVATE "${CMAKE_SOURCE_DIR}/include")
  target_link_libraries(kinect_sampling_test PRIVATE robo_lab_proto GTest::GTest Threads::Threads)
  target_compile_features(kinect_sampling_test PRIVATE cxx_std_17)
  add_test(NAME kinect_sampling COMMAND kinect_sampling_test)
endif()

# Realsense plugin
if(TARGET realsense2)
  add_library(realsense_plugin MODULE realsense_plugin.cpp)

  target_include_directories(realsense_plugin PRIVATE "${CMAKE_SOURCE_DIR}/include")
  target_link_libraries(realsense_plugin PRIVATE robo_lab robo_rgbd)

  set_target_properties(
    realsense_plugin
    PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/plugins"
               OUTPUT_NAME "realsense_plugin"
               POSITION_INDEPENDENT_CODE ON
               BUILD_RPATH "${CMAKE_BINARY_DIR}/src;$<TARGET_FILE_DIR:realsense2>")

  target_compile_features(realsense_plugin PRIVATE cxx_std_17)
endif()

# Demo: TensorRT inference bridge (Zenoh float32 payloads)
if(ROBOLAB_BUILD_TENSORRT)
  add_library(demo_inference_plugin MODULE demo_inference_plugin.cpp)

  target_include_directories(demo_inference_plugin PRIVATE "${CMAKE_SOURCE_DIR}/include")

  target_link_libraries(
    demo_inference_plugin
    PRIVATE robo_lab
            robo_lab_proto
            yaml-cpp::yaml-cpp
            robo_lab_inference)

  get_filename_component(_robo_trt_lib "${ROBOLAB_NVINFER}" DIRECTORY)
  set_target_properties(
    demo_inference_plugin
    PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/plugins"
               OUTPUT_NAME "demo_inference_plugin"
               POSITION_INDEPENDENT_CODE ON
               BUILD_RPATH "${CMAKE_BINARY_DIR}/src;${_robo_trt_lib}")

  target_compile_features(demo_inference_plugin PRIVATE cxx_std_17)
endif()

# Cartesian control plugin
add_library(cartesian_control_plugin MODULE cartesian_control_plugin.cpp)

target_include_directories(
  cartesian_control_plugin
  PRIVATE "${CMAKE_SOURCE_DIR}/include"
          "${EIGEN3_INCLUDE_DIRS}"
)

target_link_libraries(
  cartesian_control_plugin
  PRIVATE robo_lab
          robo_lab_proto
          robo_lab_cartesian_control
          yaml-cpp::yaml-cpp
          Eigen3::Eigen
)

set_target_properties(
  cartesian_control_plugin
  PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/plugins"
             OUTPUT_NAME "cartesian_control_plugin"
             POSITION_INDEPENDENT_CODE ON
             BUILD_RPATH "${CMAKE_BINARY_DIR}/src"
)

target_compile_features(cartesian_control_plugin PRIVATE cxx_std_17)
target_link_libraries(cartesian_control_plugin PRIVATE robo_lab_wave_support)

# Recorder plugin (Zenoh -> HDF5 on stop)
find_package(PkgConfig QUIET)
if(PkgConfig_FOUND)
  pkg_check_modules(HDF5_IMPORT IMPORTED_TARGET hdf5)
endif()
add_library(recorder_plugin MODULE recorder_plugin.cpp)
if(TARGET PkgConfig::HDF5_IMPORT)
  target_link_libraries(recorder_plugin PRIVATE robo_lab robo_lab_proto yaml-cpp::yaml-cpp PkgConfig::HDF5_IMPORT)
else()
  find_package(HDF5 REQUIRED COMPONENTS C)
  target_include_directories(recorder_plugin PRIVATE ${HDF5_INCLUDE_DIRS})
  target_link_libraries(recorder_plugin PRIVATE robo_lab robo_lab_proto yaml-cpp::yaml-cpp ${HDF5_LIBRARIES})
endif()

target_include_directories(recorder_plugin PRIVATE "${CMAKE_SOURCE_DIR}/include")
target_compile_definitions(
  recorder_plugin
  PRIVATE "ROBOLAB_RECORDER_DEFAULT_DATA_DIR=\"${CMAKE_SOURCE_DIR}/data\""
)

set_target_properties(
  recorder_plugin
  PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/plugins"
             OUTPUT_NAME "recorder_plugin"
             POSITION_INDEPENDENT_CODE ON
             BUILD_RPATH "${CMAKE_BINARY_DIR}/src")

target_compile_features(recorder_plugin PRIVATE cxx_std_17)

# Franka trajectory replayer plugin (HDF5 -> Zenoh franka.RobotCommand).
add_library(franka_replayer_plugin MODULE
  franka_replayer_plugin.cpp
  franka_replayer.cpp)
if(TARGET PkgConfig::HDF5_IMPORT)
  target_link_libraries(franka_replayer_plugin PRIVATE robo_lab robo_lab_proto yaml-cpp::yaml-cpp PkgConfig::HDF5_IMPORT)
else()
  if(NOT HDF5_FOUND)
    find_package(HDF5 REQUIRED COMPONENTS C)
  endif()
  target_include_directories(franka_replayer_plugin PRIVATE ${HDF5_INCLUDE_DIRS})
  target_link_libraries(franka_replayer_plugin PRIVATE robo_lab robo_lab_proto yaml-cpp::yaml-cpp ${HDF5_LIBRARIES})
endif()
target_include_directories(franka_replayer_plugin PRIVATE "${CMAKE_SOURCE_DIR}/include")
set_target_properties(
  franka_replayer_plugin
  PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/plugins"
             OUTPUT_NAME "franka_replayer_plugin"
             POSITION_INDEPENDENT_CODE ON
             BUILD_RPATH "${CMAKE_BINARY_DIR}/src")
target_compile_features(franka_replayer_plugin PRIVATE cxx_std_17)

# Keyboard teleop publisher (CartesianDPoseCmd on each key press).
add_library(keyboard_plugin MODULE keyboard_plugin.cpp)
target_include_directories(keyboard_plugin PRIVATE "${CMAKE_SOURCE_DIR}/include")
target_link_libraries(
  keyboard_plugin
  PRIVATE robo_lab
          robo_lab_proto
          yaml-cpp::yaml-cpp)
set_target_properties(
  keyboard_plugin
  PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/plugins"
             OUTPUT_NAME "keyboard_plugin"
             POSITION_INDEPENDENT_CODE ON
             BUILD_RPATH "${CMAKE_BINARY_DIR}/src")
target_compile_features(keyboard_plugin PRIVATE cxx_std_17)

# IMU 6DOF teleop plugin (imu/data -> franka/cartesian_dpose).
add_library(imu_teleop_plugin MODULE imu_teleop_plugin.cpp)
target_include_directories(imu_teleop_plugin PRIVATE "${CMAKE_SOURCE_DIR}/include")
target_link_libraries(
  imu_teleop_plugin
  PRIVATE robo_lab
          robo_lab_proto
          yaml-cpp::yaml-cpp)
set_target_properties(
  imu_teleop_plugin
  PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/plugins"
             OUTPUT_NAME "imu_teleop_plugin"
             POSITION_INDEPENDENT_CODE ON
             BUILD_RPATH "${CMAKE_BINARY_DIR}/src")
target_compile_features(imu_teleop_plugin PRIVATE cxx_std_17)

# Wheeltech N100 IMU plugin (serial -> Zenoh imu.ImuStamped).
if(TARGET robo_serial)
  add_library(n100_imu_plugin MODULE n100_imu_plugin.cpp)
  target_include_directories(n100_imu_plugin PRIVATE "${CMAKE_SOURCE_DIR}/include")
  target_link_libraries(
    n100_imu_plugin
    PRIVATE robo_lab
            robo_lab_proto
            yaml-cpp::yaml-cpp
            robo_serial)
  set_target_properties(
    n100_imu_plugin
    PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/plugins"
               OUTPUT_NAME "n100_imu_plugin"
               POSITION_INDEPENDENT_CODE ON
               BUILD_RPATH "${CMAKE_BINARY_DIR}/src")
  target_compile_features(n100_imu_plugin PRIVATE cxx_std_17)
endif()

# ROS 2 <-> Zenoh bridge; the root project remains a plain CMake project.
if(ROBOLAB_BUILD_ROS_BRIDGE)
  find_package(ament_cmake REQUIRED)
  find_package(rclcpp REQUIRED)
  find_package(std_msgs REQUIRED)
  find_package(sensor_msgs REQUIRED)
  find_package(geometry_msgs REQUIRED)
  find_package(nav_msgs REQUIRED)
  add_library(ros_bridge_plugin MODULE ros_bridge_plugin.cpp)
  target_include_directories(ros_bridge_plugin PRIVATE "${CMAKE_SOURCE_DIR}/include")
  # ament_target_dependencies uses the plain target_link_libraries signature.
  target_link_libraries(ros_bridge_plugin robo_lab robo_lab_proto yaml-cpp::yaml-cpp)
  ament_target_dependencies(ros_bridge_plugin rclcpp std_msgs sensor_msgs geometry_msgs nav_msgs)
  set_target_properties(ros_bridge_plugin PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/plugins"
    BUILD_RPATH "${CMAKE_BINARY_DIR}/src")
  target_compile_features(ros_bridge_plugin PRIVATE cxx_std_17)
endif()

# The dry-run Wave receiver has no vendor SDK dependency.
option(ROBOLAB_BUILD_WAVE_HARDWARE "Link the Sharpa Wave SDK for live hand control" OFF)
add_library(wave_plugin MODULE wave_plugin.cpp)
target_link_libraries(wave_plugin PRIVATE robo_lab robo_lab_proto yaml-cpp::yaml-cpp robo_lab_wave_support)
set_target_properties(wave_plugin PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/plugins")
if(ROBOLAB_BUILD_WAVE_HARDWARE)
  set(_wave_sdk "${CMAKE_SOURCE_DIR}/third_party/sharpa-wave-sdk")
  if(NOT EXISTS "${_wave_sdk}/lib/libsharpa-wave-sdk.so")
    message(FATAL_ERROR "Initialize third_party/sharpa-wave-sdk, then run scripts/prepare_wave_sdk.sh with the installed SDK 5.2.0 directory; see scripts/README_franka_wave.md")
  endif()
  target_include_directories(wave_plugin PRIVATE "${_wave_sdk}/include")
  target_link_libraries(wave_plugin PRIVATE "${_wave_sdk}/lib/libsharpa-wave-sdk.so")
  target_compile_definitions(wave_plugin PRIVATE ROBOLAB_WAVE_HARDWARE=1)
endif()
