#pragma once

#include <opencv2/opencv.hpp>
#include <Eigen/Dense>
#include <sensor_msgs/msg/camera_info.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/time.hpp>
#include <std_msgs/msg/header.hpp>

typedef sensor_msgs::msg::CameraInfo CameraInfo;
typedef nav_msgs::msg::Odometry Odometry;

namespace depth_fusion_ros {

struct FramePacket {
    cv::Mat rgb_image;        // CV_8UC3 (rgb8)
    cv::Mat dense_depth_m;    // CV_32F meters
    cv::Mat sparse_depth_m;   // CV_32F meters (snapshot)
    cv::Mat K;                // 3x3 double (Camera Intrinsics)
    std_msgs::msg::Header header; // Header from synced messages
    CameraInfo cam_info;      // Full CameraInfo message
    Odometry odom;            // Full Odometry message
    rclcpp::Time receive_time; // Timestamp when packet was created
};

} // namespace depth_fusion_ros