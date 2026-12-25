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
  src/projection_anchor.cpp
  src/npy_loader.cpp
  src/ov_runtime.cpp
  src/roi_scheduler.cpp
  src/async_pipeline.cpp
  src/session_writer.cpp
  src/runtime_control.cpp
  src/openvino_detector.cpp
  src/digit_verifier.cpp
  src/vehicle_color.cpp
  src/kalman.cpp
  src/tracker.cpp
  src/blind_zone.cpp
  src/projector.cpp
  src/plate_association.cpp
  src/pipeline.cpp
  src/frame_clock.cpp
  src/media_clock.cpp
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
  find_package(rosgraph_msgs REQUIRED)
  target_link_libraries(radar_vision_cpp PRIVATE
    rclcpp::rclcpp
    ${std_msgs_TARGETS}
    ${sensor_msgs_TARGETS}
    ${rosgraph_msgs_TARGETS}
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

# Unit tests (always enabled for both RADAR_ENABLE_ROS2=ON and OFF)
enable_testing()
get_filename_component(_RADAR_REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}" DIRECTORY)
add_executable(test_sim_eval_cpp
  tests/test_sim_eval_cpp.cpp
  src/frame_clock.cpp
  src/telemetry.cpp
  src/config.cpp
  src/projection_anchor.cpp
)
target_include_directories(test_sim_eval_cpp PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(test_sim_eval_cpp PRIVATE
  ${OpenCV_LIBS}
  yaml-cpp
  pthread
)
if(TARGET nlohmann_json::nlohmann_json)
  target_link_libraries(test_sim_eval_cpp PRIVATE nlohmann_json::nlohmann_json)
endif()
target_compile_definitions(test_sim_eval_cpp PRIVATE
  RADAR_REPO_ROOT="${_RADAR_REPO_ROOT}"
)
target_compile_options(test_sim_eval_cpp PRIVATE
  -Wall -Wextra -Wno-unused-parameter
)
if(RADAR_ENABLE_ROS2)
  target_link_libraries(test_sim_eval_cpp PRIVATE
    rclcpp::rclcpp
    ${std_msgs_TARGETS}
  )
  target_compile_definitions(test_sim_eval_cpp PRIVATE RADAR_HAS_ROS2=1)
endif()

add_test(NAME ros_stamp_to_ns_precision COMMAND test_sim_eval_cpp ros_stamp_to_ns_precision)
add_test(NAME frame_clock_monotonic_dup_ooo_rollback COMMAND test_sim_eval_cpp frame_clock_monotonic_dup_ooo_rollback)
add_test(NAME telemetry_v1_schema_compat COMMAND test_sim_eval_cpp telemetry_v1_schema_compat)
add_test(NAME sim_eval_v1_json_schema COMMAND test_sim_eval_cpp sim_eval_v1_json_schema)
add_test(NAME sim_eval_default_off_in_config COMMAND test_sim_eval_cpp sim_eval_default_off_in_config)
add_test(NAME frame_clock_sync_missed_reset_via_clock COMMAND test_sim_eval_cpp frame_clock_sync_missed_reset_via_clock)
add_test(NAME frame_clock_late_old_frame_without_clock_rollback COMMAND test_sim_eval_cpp frame_clock_late_old_frame_without_clock_rollback)
add_test(NAME frame_clock_reset_to_zero_and_missing_midstream COMMAND test_sim_eval_cpp frame_clock_reset_to_zero_and_missing_midstream)
add_test(NAME frame_clock_late_old_frame_after_first_new_frame COMMAND test_sim_eval_cpp frame_clock_late_old_frame_after_first_new_frame)
add_test(NAME frame_clock_zero_stamp_convention COMMAND test_sim_eval_cpp frame_clock_zero_stamp_convention)

add_executable(test_projector_geometry_cpp
  tests/test_projector_geometry_cpp.cpp
  src/projector.cpp
  src/npy_loader.cpp
  src/config.cpp
  src/projection_anchor.cpp
)
target_include_directories(test_projector_geometry_cpp PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(test_projector_geometry_cpp PRIVATE
  ${OpenCV_LIBS}
  yaml-cpp
  pthread
)
target_compile_definitions(test_projector_geometry_cpp PRIVATE
  RADAR_REPO_ROOT="${_RADAR_REPO_ROOT}"
)
target_compile_options(test_projector_geometry_cpp PRIVATE
  -Wall -Wextra -Wno-unused-parameter
)
add_test(NAME projector_sim_crown COMMAND test_projector_geometry_cpp projector_sim_crown)
add_test(NAME projector_principal_point_convention COMMAND test_projector_geometry_cpp projector_principal_point_convention)
add_test(NAME projector_ideal_flat_and_elevated_control COMMAND test_projector_geometry_cpp projector_ideal_flat_and_elevated_control)
add_test(NAME projector_edge_mask_invalid_oob_slope_invisible COMMAND test_projector_geometry_cpp projector_edge_mask_invalid_oob_slope_invisible)
add_test(NAME projector_r3_diagnostic_point COMMAND test_projector_geometry_cpp projector_r3_diagnostic_point)

add_executable(test_e1a_diagnostics_cpp
  tests/test_e1a_diagnostics_cpp.cpp
  src/config.cpp
  src/projection_anchor.cpp
  src/npy_loader.cpp
  src/ov_runtime.cpp
  src/roi_scheduler.cpp
  src/openvino_detector.cpp
  src/digit_verifier.cpp
  src/vehicle_color.cpp
  src/kalman.cpp
  src/tracker.cpp
  src/blind_zone.cpp
  src/projector.cpp
  src/plate_association.cpp
  src/pipeline.cpp
  src/telemetry.cpp
)
target_include_directories(test_e1a_diagnostics_cpp PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(test_e1a_diagnostics_cpp PRIVATE
  openvino::runtime
  ${OpenCV_LIBS}
  Eigen3::Eigen
  yaml-cpp
  pthread
)
if(TARGET nlohmann_json::nlohmann_json)
  target_link_libraries(test_e1a_diagnostics_cpp PRIVATE nlohmann_json::nlohmann_json)
endif()
target_compile_definitions(test_e1a_diagnostics_cpp PRIVATE
  RADAR_REPO_ROOT="${_RADAR_REPO_ROOT}"
)
target_compile_options(test_e1a_diagnostics_cpp PRIVATE
  -Wall -Wextra -Wno-unused-parameter
)
if(RADAR_RPATHS)
  set_target_properties(test_e1a_diagnostics_cpp PROPERTIES
    BUILD_RPATH "${RADAR_RPATHS}"
    INSTALL_RPATH "${RADAR_RPATHS}"
  )
endif()
add_test(NAME e1a_projector_detail_and_y_ratio COMMAND test_e1a_diagnostics_cpp e1a_projector_detail_and_y_ratio)
add_test(NAME e1a_openvino_meta_topk_and_roi_backfill COMMAND test_e1a_diagnostics_cpp e1a_openvino_meta_topk_and_roi_backfill)
add_test(NAME e1a_out_of_roster_r5_and_trace_diag COMMAND test_e1a_diagnostics_cpp e1a_out_of_roster_r5_and_trace_diag)

add_executable(test_e1b_identity_cpp
  tests/test_e1b_identity_cpp.cpp
  src/config.cpp
  src/projection_anchor.cpp
  src/kalman.cpp
  src/tracker.cpp
  src/blind_zone.cpp
  src/vehicle_color.cpp
)
target_include_directories(test_e1b_identity_cpp PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(test_e1b_identity_cpp PRIVATE
  ${OpenCV_LIBS}
  Eigen3::Eigen
  yaml-cpp
  pthread
)
if(TARGET nlohmann_json::nlohmann_json)
  target_link_libraries(test_e1b_identity_cpp PRIVATE nlohmann_json::nlohmann_json)
endif()
target_compile_definitions(test_e1b_identity_cpp PRIVATE
  RADAR_REPO_ROOT="${_RADAR_REPO_ROOT}"
)
target_compile_options(test_e1b_identity_cpp PRIVATE
  -Wall -Wextra -Wno-unused-parameter
)
if(RADAR_RPATHS)
  set_target_properties(test_e1b_identity_cpp PROPERTIES
    BUILD_RPATH "${RADAR_RPATHS}"
    INSTALL_RPATH "${RADAR_RPATHS}"
  )
endif()
add_test(NAME e1b_01_single_evidence_plus_20_empty COMMAND test_e1b_identity_cpp e1b_01_single_evidence_plus_20_empty)
add_test(NAME e1b_02_multiple_armors_same_frame COMMAND test_e1b_identity_cpp e1b_02_multiple_armors_same_frame)
add_test(NAME e1b_03_same_color_crossing COMMAND test_e1b_identity_cpp e1b_03_same_color_crossing)
add_test(NAME e1b_04_opposite_color_crossing_color_gate COMMAND test_e1b_identity_cpp e1b_04_opposite_color_crossing_color_gate)
add_test(NAME e1b_05_short_occlusion_hold COMMAND test_e1b_identity_cpp e1b_05_short_occlusion_hold)
add_test(NAME e1b_06_long_loss_and_stale_evidence COMMAND test_e1b_identity_cpp e1b_06_long_loss_and_stale_evidence)
add_test(NAME e1b_07_scheduled_refresh_skip COMMAND test_e1b_identity_cpp e1b_07_scheduled_refresh_skip)
add_test(NAME e1b_08_car_box_empty_armors COMMAND test_e1b_identity_cpp e1b_08_car_box_empty_armors)
add_test(NAME e1b_09_duplicate_zero_dt_frame COMMAND test_e1b_identity_cpp e1b_09_duplicate_zero_dt_frame)
add_test(NAME e1b_10_track_recreation_and_motion_gate COMMAND test_e1b_identity_cpp e1b_10_track_recreation_and_motion_gate)
add_test(NAME e1b_11_identity_switch_and_filter_reset COMMAND test_e1b_identity_cpp e1b_11_identity_switch_and_filter_reset)
add_test(NAME e1b_12_camera_drop_and_recovery COMMAND test_e1b_identity_cpp e1b_12_camera_drop_and_recovery)
add_test(NAME e1b_13_sim_clock_reset COMMAND test_e1b_identity_cpp e1b_13_sim_clock_reset)
add_test(NAME e1b_14_identity_eval_metrics_contract COMMAND test_e1b_identity_cpp e1b_14_identity_eval_metrics_contract)

add_executable(test_e3_digit_verifier_cpp
  tests/test_e3_digit_verifier_cpp.cpp
  src/config.cpp
  src/projection_anchor.cpp
  src/digit_verifier.cpp
)
target_include_directories(test_e3_digit_verifier_cpp PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(test_e3_digit_verifier_cpp PRIVATE
  openvino::runtime
  ${OpenCV_LIBS}
  yaml-cpp
  pthread
)
if(TARGET nlohmann_json::nlohmann_json)
  target_link_libraries(test_e3_digit_verifier_cpp PRIVATE nlohmann_json::nlohmann_json)
endif()
target_compile_definitions(test_e3_digit_verifier_cpp PRIVATE
  RADAR_REPO_ROOT="${_RADAR_REPO_ROOT}"
)
target_compile_options(test_e3_digit_verifier_cpp PRIVATE
  -Wall -Wextra -Wno-unused-parameter
)
if(RADAR_RPATHS)
  set_target_properties(test_e3_digit_verifier_cpp PROPERTIES
    BUILD_RPATH "${RADAR_RPATHS}"
    INSTALL_RPATH "${RADAR_RPATHS}"
  )
endif()
add_test(NAME e3_01_mode_and_d1_triggers COMMAND test_e3_digit_verifier_cpp e3_01_mode_and_d1_triggers)
add_test(NAME e3_02_preprocess_square_pad_normalize COMMAND test_e3_digit_verifier_cpp e3_02_preprocess_square_pad_normalize)
add_test(NAME e3_03_mock_override_and_reject_suppression COMMAND test_e3_digit_verifier_cpp e3_03_mock_override_and_reject_suppression)
add_test(NAME e3_04_bypass_mode_zero_override COMMAND test_e3_digit_verifier_cpp e3_04_bypass_mode_zero_override)

add_executable(test_role_contract_cpp
  tests/test_role_contract_cpp.cpp
  src/config.cpp
  src/projection_anchor.cpp
  src/npy_loader.cpp
  src/ov_runtime.cpp
  src/roi_scheduler.cpp
  src/openvino_detector.cpp
  src/digit_verifier.cpp
  src/vehicle_color.cpp
  src/kalman.cpp
  src/tracker.cpp
  src/blind_zone.cpp
  src/projector.cpp
  src/plate_association.cpp
  src/pipeline.cpp
  src/telemetry.cpp
)
target_include_directories(test_role_contract_cpp PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(test_role_contract_cpp PRIVATE
  openvino::runtime
  ${OpenCV_LIBS}
  Eigen3::Eigen
  yaml-cpp
  pthread
)
if(TARGET nlohmann_json::nlohmann_json)
  target_link_libraries(test_role_contract_cpp PRIVATE nlohmann_json::nlohmann_json)
endif()
target_compile_definitions(test_role_contract_cpp PRIVATE
  RADAR_REPO_ROOT="${_RADAR_REPO_ROOT}"
)
target_compile_options(test_role_contract_cpp PRIVATE
  -Wall -Wextra -Wno-unused-parameter
)
if(RADAR_RPATHS)
  set_target_properties(test_role_contract_cpp PROPERTIES
    BUILD_RPATH "${RADAR_RPATHS}"
    INSTALL_RPATH "${RADAR_RPATHS}"
  )
endif()
add_test(NAME role_01_telemetry_blocks_reserved_and_illegal_roles COMMAND test_role_contract_cpp role_01_telemetry_blocks_reserved_and_illegal_roles)
add_test(NAME role_02_digit_verifier_rejects_reserved_2_and_nonfinite COMMAND test_role_contract_cpp role_02_digit_verifier_rejects_reserved_2_and_nonfinite)
add_test(NAME role_03_pipeline_never_binds_r5_slot_and_preserves_raw_diag COMMAND test_role_contract_cpp role_03_pipeline_never_binds_r5_slot_and_preserves_raw_diag)

add_executable(test_stage5_identity_competition_cpp
  tests/test_stage5_identity_competition_cpp.cpp
  src/config.cpp
  src/projection_anchor.cpp
  src/kalman.cpp
  src/tracker.cpp
  src/blind_zone.cpp
  src/vehicle_color.cpp
)
target_include_directories(test_stage5_identity_competition_cpp PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(test_stage5_identity_competition_cpp PRIVATE
  ${OpenCV_LIBS}
  Eigen3::Eigen
  yaml-cpp
  pthread
)
if(TARGET nlohmann_json::nlohmann_json)
  target_link_libraries(test_stage5_identity_competition_cpp PRIVATE nlohmann_json::nlohmann_json)
endif()
target_compile_options(test_stage5_identity_competition_cpp PRIVATE
  -Wall -Wextra -Wno-unused-parameter
)
add_test(NAME depth_crossing COMMAND test_stage5_identity_competition_cpp depth_crossing)
add_test(NAME plate_team_crossing COMMAND test_stage5_identity_competition_cpp plate_team_crossing)
add_test(NAME s51_01_red_freeze_repro_and_fix COMMAND test_stage5_identity_competition_cpp s51_01_red_freeze_repro_and_fix)
add_test(NAME s51_02_swapped_track_order COMMAND test_stage5_identity_competition_cpp s51_02_swapped_track_order)
add_test(NAME s51_03_same_class_different_strength COMMAND test_stage5_identity_competition_cpp s51_03_same_class_different_strength)
add_test(NAME s51_04_two_simultaneously_weak COMMAND test_stage5_identity_competition_cpp s51_04_two_simultaneously_weak)
add_test(NAME s51_05_single_weak_target COMMAND test_stage5_identity_competition_cpp s51_05_single_weak_target)
add_test(NAME s51_06_multi_box_same_frame_counts_once COMMAND test_stage5_identity_competition_cpp s51_06_multi_box_same_frame_counts_once)
add_test(NAME s51_07_confirmed_disappear_and_reappear COMMAND test_stage5_identity_competition_cpp s51_07_confirmed_disappear_and_reappear)

if(TARGET nlohmann_json::nlohmann_json)
  add_executable(replay_identity_offline_cpp
    tests/replay_identity_offline_cpp.cpp
    src/config.cpp
    src/projection_anchor.cpp
    src/kalman.cpp
    src/tracker.cpp
  src/blind_zone.cpp
    src/vehicle_color.cpp
  )
  target_include_directories(replay_identity_offline_cpp PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${OpenCV_INCLUDE_DIRS}
  )
  target_link_libraries(replay_identity_offline_cpp PRIVATE
    ${OpenCV_LIBS}
    Eigen3::Eigen
    yaml-cpp
    nlohmann_json::nlohmann_json
    pthread
  )
  target_compile_options(replay_identity_offline_cpp PRIVATE
    -Wall -Wextra -Wno-unused-parameter
  )

  add_executable(monocular_replay_cpp
    tests/monocular_replay_cpp.cpp
    src/config.cpp
    src/projection_anchor.cpp
    src/npy_loader.cpp
    src/projector.cpp
    src/kalman.cpp
    src/tracker.cpp
  src/blind_zone.cpp
  )
  target_include_directories(monocular_replay_cpp PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${OpenCV_INCLUDE_DIRS}
  )
  target_link_libraries(monocular_replay_cpp PRIVATE
    ${OpenCV_LIBS}
    Eigen3::Eigen
    yaml-cpp
    nlohmann_json::nlohmann_json
    pthread
  )
  target_compile_options(monocular_replay_cpp PRIVATE
    -Wall -Wextra -Wno-unused-parameter
    $<$<CONFIG:Release>:-O3>
  )

  add_executable(test_m1_calibration_projector_cpp
    tests/test_m1_calibration_projector_cpp.cpp
    src/npy_loader.cpp
    src/projector.cpp
  )
  target_include_directories(test_m1_calibration_projector_cpp PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${OpenCV_INCLUDE_DIRS}
  )
  target_link_libraries(test_m1_calibration_projector_cpp PRIVATE
    ${OpenCV_LIBS}
    nlohmann_json::nlohmann_json
    pthread
  )
  target_compile_options(test_m1_calibration_projector_cpp PRIVATE
    -Wall -Wextra -Wno-unused-parameter
    $<$<CONFIG:Release>:-O3>
  )
  add_test(NAME m1_calibration_projector COMMAND test_m1_calibration_projector_cpp)

  add_executable(test_m2_anchor_selection_cpp
    tests/test_m2_anchor_selection_cpp.cpp
    src/projection_anchor.cpp
  )
  target_include_directories(test_m2_anchor_selection_cpp PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${OpenCV_INCLUDE_DIRS}
  )
  target_compile_options(test_m2_anchor_selection_cpp PRIVATE
    -Wall -Wextra -Wno-unused-parameter
    $<$<CONFIG:Release>:-O3>
  )
  add_test(NAME m2_anchor_selection COMMAND test_m2_anchor_selection_cpp)

  add_executable(test_m3_filter_and_blindzone_cpp
    tests/test_m3_filter_and_blindzone_cpp.cpp
    src/kalman.cpp
    src/tracker.cpp
    src/blind_zone.cpp
  )
  target_include_directories(test_m3_filter_and_blindzone_cpp PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${OpenCV_INCLUDE_DIRS}
  )
  target_link_libraries(test_m3_filter_and_blindzone_cpp PRIVATE
    ${OpenCV_LIBS}
    Eigen3::Eigen
    pthread
  )
  target_compile_options(test_m3_filter_and_blindzone_cpp PRIVATE
    -Wall -Wextra -Wno-unused-parameter
    $<$<CONFIG:Release>:-O3>
  )
  add_test(NAME m3_filter_and_blindzone COMMAND test_m3_filter_and_blindzone_cpp)
endif()

add_executable(test_r1_media_time_and_funnel_cpp
  tests/test_r1_media_time_and_funnel_cpp.cpp
  src/media_clock.cpp
)
target_include_directories(test_r1_media_time_and_funnel_cpp PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_compile_options(test_r1_media_time_and_funnel_cpp PRIVATE
  -Wall -Wextra -Wno-unused-parameter
  $<$<CONFIG:Release>:-O3>
)
add_test(NAME r1_media_time_and_sha256 COMMAND test_r1_media_time_and_funnel_cpp)

add_executable(test_t0_identity_reacquisition_cpp
  tests/test_t0_identity_reacquisition_cpp.cpp
  src/tracker.cpp
  src/kalman.cpp
  src/blind_zone.cpp
)
target_include_directories(test_t0_identity_reacquisition_cpp PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(test_t0_identity_reacquisition_cpp PRIVATE
  ${OpenCV_LIBS}
  Eigen3::Eigen
)
target_compile_options(test_t0_identity_reacquisition_cpp PRIVATE
  -Wall -Wextra -Wno-unused-parameter
  $<$<CONFIG:Release>:-O3>
)
add_test(NAME t0_identity_reacquisition_enabled COMMAND test_t0_identity_reacquisition_cpp --mode enabled)

add_executable(test_u0_identity_recovery_cpp
  tests/test_u0_identity_recovery_cpp.cpp
  src/tracker.cpp
  src/kalman.cpp
  src/blind_zone.cpp
)
target_include_directories(test_u0_identity_recovery_cpp PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(test_u0_identity_recovery_cpp PRIVATE
  ${OpenCV_LIBS}
  Eigen3::Eigen
)
target_compile_options(test_u0_identity_recovery_cpp PRIVATE
  -Wall -Wextra -Wno-unused-parameter
  $<$<CONFIG:Release>:-O3>
)
add_test(NAME u0_identity_recovery COMMAND test_u0_identity_recovery_cpp --mode enabled)

add_executable(test_u3_color_and_reacq_cpp
  tests/test_u3_color_and_reacq_cpp.cpp
  src/tracker.cpp
  src/kalman.cpp
  src/blind_zone.cpp
  src/vehicle_color.cpp
)
target_include_directories(test_u3_color_and_reacq_cpp PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(test_u3_color_and_reacq_cpp PRIVATE
  ${OpenCV_LIBS}
  Eigen3::Eigen
)
target_compile_options(test_u3_color_and_reacq_cpp PRIVATE
  -Wall -Wextra -Wno-unused-parameter
  $<$<CONFIG:Release>:-O3>
)
add_test(NAME u3_color_and_reacq COMMAND test_u3_color_and_reacq_cpp)

add_executable(test_h0_identity_handoff_cpp
  tests/test_h0_identity_handoff_cpp.cpp
  src/tracker.cpp
  src/kalman.cpp
  src/blind_zone.cpp
)
target_include_directories(test_h0_identity_handoff_cpp PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(test_h0_identity_handoff_cpp PRIVATE
  ${OpenCV_LIBS}
  Eigen3::Eigen
)
target_compile_options(test_h0_identity_handoff_cpp PRIVATE
  -Wall -Wextra -Wno-unused-parameter
  $<$<CONFIG:Release>:-O3>
)
add_test(NAME h0_identity_handoff_enabled COMMAND test_h0_identity_handoff_cpp --mode enabled)
add_test(NAME h0_identity_handoff_default_off COMMAND test_h0_identity_handoff_cpp --mode default_off)

add_executable(test_reacq_conflict_guard_cpp
  tests/test_reacq_conflict_guard_cpp.cpp
  src/tracker.cpp
  src/kalman.cpp
  src/blind_zone.cpp
)
target_include_directories(test_reacq_conflict_guard_cpp PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(test_reacq_conflict_guard_cpp PRIVATE
  ${OpenCV_LIBS}
  Eigen3::Eigen
)
target_compile_options(test_reacq_conflict_guard_cpp PRIVATE
  -Wall -Wextra -Wno-unused-parameter
  $<$<CONFIG:Release>:-O3>
)
add_test(NAME reacq_conflict_guard COMMAND test_reacq_conflict_guard_cpp --mode guard)

if(TARGET nlohmann_json::nlohmann_json)
  add_executable(test_v1_runtime_and_pipeline_cpp
    tests/test_v1_runtime_and_pipeline_cpp.cpp
    src/ov_runtime.cpp
    src/roi_scheduler.cpp
    src/async_pipeline.cpp
    src/session_writer.cpp
    src/runtime_control.cpp
    src/tracker.cpp
    src/kalman.cpp
    src/blind_zone.cpp
    src/config.cpp
    src/projection_anchor.cpp
  )
  target_include_directories(test_v1_runtime_and_pipeline_cpp PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${OpenCV_INCLUDE_DIRS}
  )
  target_link_libraries(test_v1_runtime_and_pipeline_cpp PRIVATE
    openvino::runtime
    ${OpenCV_LIBS}
    Eigen3::Eigen
    yaml-cpp
    nlohmann_json::nlohmann_json
    pthread
  )
  target_compile_definitions(test_v1_runtime_and_pipeline_cpp PRIVATE
    RADAR_REPO_ROOT="${_RADAR_REPO_ROOT}"
  )
  target_compile_options(test_v1_runtime_and_pipeline_cpp PRIVATE
    -Wall -Wextra -Wno-unused-parameter
    $<$<CONFIG:Release>:-O3>
  )
  if(RADAR_RPATHS)
    set_target_properties(test_v1_runtime_and_pipeline_cpp PROPERTIES
      BUILD_RPATH "${RADAR_RPATHS}"
      INSTALL_RPATH "${RADAR_RPATHS}"
    )
  endif()
  add_test(NAME v1_runtime_and_pipeline COMMAND test_v1_runtime_and_pipeline_cpp)
endif()

if(TARGET nlohmann_json::nlohmann_json)
  add_executable(replay_sim_projection tests/replay_sim_projection.cpp
    src/config.cpp src/projection_anchor.cpp src/projector.cpp src/npy_loader.cpp)
  target_include_directories(replay_sim_projection PRIVATE include ${OpenCV_INCLUDE_DIRS})
  target_link_libraries(replay_sim_projection PRIVATE ${OpenCV_LIBS} yaml-cpp nlohmann_json::nlohmann_json)

  add_executable(test_monocular_occlusion_cpp
    tests/test_monocular_occlusion_cpp.cpp
    src/config.cpp
    src/projection_anchor.cpp
    src/projector.cpp
    src/plate_association.cpp
    src/npy_loader.cpp
  )
  target_include_directories(test_monocular_occlusion_cpp PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${OpenCV_INCLUDE_DIRS}
  )
  target_link_libraries(test_monocular_occlusion_cpp PRIVATE
    ${OpenCV_LIBS}
    yaml-cpp
    nlohmann_json::nlohmann_json
  )
  target_compile_definitions(test_monocular_occlusion_cpp PRIVATE
    RADAR_REPO_ROOT="${_RADAR_REPO_ROOT}"
    RADAR_SIM_OCCLUSION_TESTS=1
  )
  target_compile_options(test_monocular_occlusion_cpp PRIVATE
    -Wall -Wextra -Wno-unused-parameter
    $<$<CONFIG:Release>:-O3>
  )
  add_test(NAME monocular_occlusion_legacy COMMAND test_monocular_occlusion_cpp --mode legacy)
  add_test(NAME monocular_occlusion_candidate COMMAND test_monocular_occlusion_cpp --mode candidate)
endif()
