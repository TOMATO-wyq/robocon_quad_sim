cmake_minimum_required(VERSION 3.16)
project(quad_nav_core VERSION 0.1.0 LANGUAGES CXX)

option(QUAD_NAV_CORE_BUILD_C_API "Build shared C ABI library for Python ctypes binding" ON)
option(QUAD_NAV_CORE_BUILD_TESTS "Build native C++ unit tests" ON)

find_package(Eigen3 3.3 REQUIRED NO_MODULE)
find_package(nlohmann_json REQUIRED)

add_library(quad_nav_core STATIC
    src/types.cpp
    src/depth_projection.cpp
    src/kinematics.cpp
    src/leg_odom.cpp
    src/path_generator.cpp
    src/path_tracker.cpp
    src/geometry_verifier.cpp
    src/bridge_detector.cpp
    src/obstacle_track.cpp
    src/bridge_fsm.cpp
    src/pole_slalom_detector.cpp
    src/pole_slalom_fsm.cpp
    src/ramp_stairs_detector.cpp
    src/ramp_stairs_fsm.cpp
    src/rough_pit_detector.cpp
    src/rough_pit_fsm.cpp
    src/obstacle_detectors_ext.cpp
    src/mission_fsm.cpp
    src/obstacle_reloc.cpp
    src/relay_geometry.cpp
    src/relay.cpp
)

target_link_libraries(quad_nav_core
    PUBLIC
        Eigen3::Eigen
    PRIVATE
        nlohmann_json::nlohmann_json
)

target_include_directories(quad_nav_core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)

target_compile_features(quad_nav_core PUBLIC cxx_std_17)
set_target_properties(quad_nav_core PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(quad_nav_core PRIVATE -Wall -Wextra -Wpedantic)
endif()

if(QUAD_NAV_CORE_BUILD_C_API)
    # Standalone evaluator. Neither the controller nor ROS links this library.
    add_library(quad_nav_pole_disk SHARED tests/pole_disk.cpp)
    target_compile_features(quad_nav_pole_disk PRIVATE cxx_std_17)
    add_library(quad_nav_core_c SHARED
        src/c_api.cpp
    )
    target_link_libraries(quad_nav_core_c PRIVATE quad_nav_core)
    target_include_directories(quad_nav_core_c
        PUBLIC
            $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    )
    target_compile_features(quad_nav_core_c PRIVATE cxx_std_17)
    set_target_properties(quad_nav_core_c PROPERTIES
        CXX_STANDARD 17
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(quad_nav_core_c PRIVATE -Wall -Wextra -Wpedantic)
    endif()
endif()

if(QUAD_NAV_CORE_BUILD_TESTS)
    enable_testing()
    add_executable(test_quad_nav_core tests/test_quad_nav_core.cpp)
    target_link_libraries(test_quad_nav_core PRIVATE quad_nav_core)
    if(QUAD_NAV_CORE_BUILD_C_API)
        target_link_libraries(test_quad_nav_core PRIVATE quad_nav_core_c)
        target_compile_definitions(test_quad_nav_core PRIVATE QUAD_NAV_CORE_HAS_C_API=1)
    endif()
    target_compile_features(test_quad_nav_core PRIVATE cxx_std_17)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(test_quad_nav_core PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    add_test(NAME test_quad_nav_core COMMAND test_quad_nav_core)
endif()
