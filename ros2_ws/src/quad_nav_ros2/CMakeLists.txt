cmake_minimum_required(VERSION 3.16)
project(quad_nav_ros2 VERSION 0.1.0 LANGUAGES CXX)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(nlohmann_json REQUIRED)
find_package(yaml-cpp REQUIRED)
find_package(ament_index_cpp REQUIRED)

# Directly reuse the single-source-of-truth pure C++17 core library (zero code duplication)
get_filename_component(QUAD_NAV_CORE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../cpp/quad_nav_core" ABSOLUTE)
if(NOT EXISTS "${QUAD_NAV_CORE_DIR}/CMakeLists.txt")
  message(FATAL_ERROR "quad_nav_core not found at ${QUAD_NAV_CORE_DIR}")
endif()

set(QUAD_NAV_CORE_BUILD_C_API OFF CACHE BOOL "" FORCE)
set(QUAD_NAV_CORE_BUILD_TESTS OFF CACHE BOOL "" FORCE)
add_subdirectory("${QUAD_NAV_CORE_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/quad_nav_core_build" EXCLUDE_FROM_ALL)

add_executable(depth_pointcloud_node
  src/depth_pointcloud_node.cpp
  src/depth_pointcloud_main.cpp
)

target_include_directories(depth_pointcloud_node PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)

target_link_libraries(depth_pointcloud_node
  quad_nav_core
)

ament_target_dependencies(depth_pointcloud_node
  rclcpp
  sensor_msgs
  geometry_msgs
  tf2_ros
)

add_executable(leg_odom_node
  src/leg_odom_node.cpp
  src/leg_odom_main.cpp
)

target_include_directories(leg_odom_node PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)

target_link_libraries(leg_odom_node
  quad_nav_core
)

ament_target_dependencies(leg_odom_node
  rclcpp
  sensor_msgs
  geometry_msgs
  nav_msgs
  tf2_ros
)

add_executable(path_tracker_node
  src/path_tracker_node.cpp
  src/path_tracker_main.cpp
)

target_include_directories(path_tracker_node PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)

target_link_libraries(path_tracker_node
  quad_nav_core
)

ament_target_dependencies(path_tracker_node
  rclcpp
  geometry_msgs
  nav_msgs
)

add_executable(bridge_detector_node
  src/bridge_detector_node.cpp
  src/bridge_detector_main.cpp
)

target_include_directories(bridge_detector_node PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)

target_link_libraries(bridge_detector_node
  quad_nav_core
)

ament_target_dependencies(bridge_detector_node
  rclcpp
  sensor_msgs
  geometry_msgs
  nav_msgs
  std_msgs
  visualization_msgs
)

add_executable(bridge_fsm_node
  src/bridge_fsm_node.cpp
  src/bridge_fsm_main.cpp
)

target_include_directories(bridge_fsm_node PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)

target_link_libraries(bridge_fsm_node
  nlohmann_json::nlohmann_json quad_nav_core
)

ament_target_dependencies(bridge_fsm_node
  rclcpp
  sensor_msgs
  geometry_msgs
  nav_msgs
  std_msgs
  visualization_msgs
)

add_executable(mission_manager_node
  src/mission_manager_node.cpp
  src/mission_manager_main.cpp
)

target_include_directories(mission_manager_node PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)

target_link_libraries(mission_manager_node
  nlohmann_json::nlohmann_json yaml-cpp quad_nav_core
)

ament_target_dependencies(mission_manager_node
  ament_index_cpp rclcpp tf2_ros
  sensor_msgs
  geometry_msgs
  nav_msgs
  std_msgs
  visualization_msgs
)

install(TARGETS depth_pointcloud_node leg_odom_node path_tracker_node bridge_detector_node bridge_fsm_node mission_manager_node
  DESTINATION lib/${PROJECT_NAME}
)

install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/../../../configs/course.yaml"
  "${CMAKE_CURRENT_SOURCE_DIR}/../../../configs/relay_2027.json"
  DESTINATION share/${PROJECT_NAME}/configs
)

install(DIRECTORY launch rviz
  DESTINATION share/${PROJECT_NAME}
)

install(PROGRAMS scripts/sim_to_ros2_bridge.py
  DESTINATION lib/${PROJECT_NAME}
)

ament_package()
