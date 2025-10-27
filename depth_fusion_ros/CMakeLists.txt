cmake_minimum_required(VERSION 3.10)
project(depth_fusion_ros)

# --- Find ROS Dependencies ---
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(image_transport REQUIRED)
find_package(message_filters REQUIRED)

# --- Find External Dependencies ---
find_package(OpenCV 4 REQUIRED COMPONENTS core imgproc imgcodecs highgui video ximgproc)
set(GFLAGS_gflags_DIR /usr/lib/x86_64-linux-gnu/cmake/gflags) # Adjust path if needed
set(GLOG_INCLUDE_DIR /usr/include) # Adjust path if needed
set(GLOG_LIBRARY /usr/lib/x86_64-linux-gnu/libglog.so) # Adjust path if needed
find_package(Ceres REQUIRED)
find_package(Eigen3 3.3 REQUIRED NO_MODULE)


# --- Build the Executable ---
add_executable(depth_fusion_node
  src/depth_fusion_node.cpp
  src/fusion_solver.cpp
  src/fusion_worker.cpp  
  src/utilities.cpp     
)

# --- Use ament_target_dependencies for ROS packages ---
ament_target_dependencies(depth_fusion_node
  rclcpp
  sensor_msgs
  nav_msgs
  cv_bridge
  image_transport
  message_filters
)

# --- Manually add include directories and libraries for EXTERNAL dependencies ---
target_include_directories(depth_fusion_node PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  include
  ${OpenCV_INCLUDE_DIRS}
  ${CERES_INCLUDE_DIRS}
  ${EIGEN3_INCLUDE_DIR}
)

target_link_libraries(depth_fusion_node
  # External libraries
  ${OpenCV_LIBS}
  ${CERES_LIBRARIES}
  # Eigen is header-only, no linking needed
)

# --- Install Rules ---
install(TARGETS
  depth_fusion_node
  DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY
  include/
  DESTINATION include
)

install(DIRECTORY
  launch
  DESTINATION share/${PROJECT_NAME}
)

install(DIRECTORY
  config
  DESTINATION share/${PROJECT_NAME}
)

# --- Linters ---
if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  ament_lint_auto_find_test_dependencies()
endif()

ament_package()