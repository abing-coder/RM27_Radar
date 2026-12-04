cmake_minimum_required(VERSION 3.16)
project(rm27_radar_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(RADAR_ENABLE_ROS2 "Enable ROS 2 telemetry publisher (rclcpp + std_msgs)" OFF)

# Locate OpenVINO 2026+ runtime (or installed OpenVINO 2024/2025 toolkits)
list(APPEND CMAKE_PREFIX_PATH
  "/opt/intel/openvino_2026/runtime/cmake"
  "/opt/intel/openvino/runtime/cmake"
)
file(GLOB _RADAR_OV_CMAKE_DIRS "/opt/intel/openvino*/runtime/cmake")
if(_RADAR_OV_CMAKE_DIRS)
  list(SORT _RADAR_OV_CMAKE_DIRS ORDER DESCENDING)
  list(APPEND CMAKE_PREFIX_PATH ${_RADAR_OV_CMAKE_DIRS})
endif()

find_package(OpenVINO REQUIRED COMPONENTS Runtime)
find_package(OpenCV REQUIRED)
find_package(Eigen3 REQUIRED NO_MODULE)
find_package(yaml-cpp REQUIRED)
find_package(nlohmann_json QUIET)

set(RADAR_OV_LIBDIR "/opt/intel/openvino_2026/runtime/lib/intel64")
if(NOT EXISTS "${RADAR_OV_LIBDIR}")
  set(RADAR_OV_LIBDIR "/opt/intel/openvino/runtime/lib/intel64")
endif()
if(NOT EXISTS "${RADAR_OV_LIBDIR}" AND DEFINED OpenVINO_DIR)
  get_filename_component(_RADAR_OV_RUNTIME_DIR "${OpenVINO_DIR}" DIRECTORY)
  set(RADAR_OV_LIBDIR "${_RADAR_OV_RUNTIME_DIR}/lib/intel64")
  if(EXISTS "${_RADAR_OV_RUNTIME_DIR}/3rdparty/tbb/lib")
    list(APPEND RADAR_RPATHS "${_RADAR_OV_RUNTIME_DIR}/3rdparty/tbb/lib")
  endif()
endif()

set(RADAR_SOURCES
  src/config.cpp
  src/npy_loader.cpp
  src/openvino_detector.cpp
  src/vehicle_color.cpp
  src/kalman.cpp
  src/tracker.cpp
  src/projector.cpp
  src/pipeline.cpp
  src/frame_source.cpp
  src/telemetry.cpp
  src/main.cpp
)

add_executable(radar_vision_cpp ${RADAR_SOURCES})

target_include_directories(radar_vision_cpp PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(radar_vision_cpp PRIVATE
  openvino::runtime
  ${OpenCV_LIBS}
  Eigen3::Eigen
  yaml-cpp
  pthread
)

if(TARGET nlohmann_json::nlohmann_json)
  target_link_libraries(radar_vision_cpp PRIVATE nlohmann_json::nlohmann_json)
endif()

target_compile_options(radar_vision_cpp PRIVATE
  -Wall -Wextra -Wno-unused-parameter
  $<$<CONFIG:Release>:-O3>
)

# Optional Hikvision MVS SDK
if(EXISTS "/opt/MVS/include/MvCameraControl.h" AND EXISTS "/opt/MVS/lib/64/libMvCameraControl.so")
  message(STATUS "Hikvision MVS SDK detected: enabling hik camera input")
  target_include_directories(radar_vision_cpp PRIVATE "/opt/MVS/include")
  target_link_libraries(radar_vision_cpp PRIVATE "/opt/MVS/lib/64/libMvCameraControl.so")
  target_compile_definitions(radar_vision_cpp PRIVATE RADAR_HAS_HIK_MVS=1)
  list(APPEND RADAR_RPATHS "/opt/MVS/lib/64")
else()
  message(STATUS "Hikvision MVS SDK not found: building without hik camera input")
endif()

# Optional ROS 2 Humble publisher & image subscriber
if(RADAR_ENABLE_ROS2)
  find_package(ament_cmake QUIET)
  find_package(rclcpp REQUIRED)
  find_package(std_msgs REQUIRED)
  find_package(sensor_msgs REQUIRED)
  target_link_libraries(radar_vision_cpp PRIVATE
    rclcpp::rclcpp
    ${std_msgs_TARGETS}
    ${sensor_msgs_TARGETS}
  )
  target_compile_definitions(radar_vision_cpp PRIVATE RADAR_HAS_ROS2=1)
endif()

if(EXISTS "${RADAR_OV_LIBDIR}")
  list(APPEND RADAR_RPATHS "${RADAR_OV_LIBDIR}")
endif()
if(RADAR_RPATHS)
  set_target_properties(radar_vision_cpp PROPERTIES
    BUILD_RPATH "${RADAR_RPATHS}"
    INSTALL_RPATH "${RADAR_RPATHS}"
  )
endif()
