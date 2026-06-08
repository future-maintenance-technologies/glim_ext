cmake_minimum_required(VERSION 3.5.2)
project(dense_color)

set(CMAKE_CXX_STANDARD 17)

find_package(glim REQUIRED)
find_package(spdlog REQUIRED)

if($ENV{ROS_VERSION} EQUAL 2)
  find_package(rclcpp REQUIRED)
  find_package(sensor_msgs REQUIRED)
  find_package(cv_bridge REQUIRED)

  add_library(dense_color SHARED
    src/glim_ext/dense_color_module.cpp
  )
  target_include_directories(dense_color PUBLIC
    include
    ${glim_INCLUDE_DIRS}
  )
  target_link_libraries(dense_color
    glim_ext
    ${glim_LIBRARIES}
    spdlog::spdlog
    ${rclcpp_LIBRARIES}
    ${sensor_msgs_LIBRARIES}
    ${cv_bridge_LIBRARIES}
  )
  ament_target_dependencies(dense_color rclcpp sensor_msgs cv_bridge)
endif()
