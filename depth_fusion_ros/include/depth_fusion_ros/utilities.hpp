#pragma once

#include <rclcpp/rclcpp.hpp>
#include <opencv2/opencv.hpp>
#include <Eigen/Dense>
#include <sensor_msgs/msg/image.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <cv_bridge/cv_bridge.h> 

namespace depth_fusion_ros {

void mat_stats_f32(const cv::Mat& m, const char* name, rclcpp::Logger logger);

cv::Mat convert_depth_msg(const sensor_msgs::msg::Image::ConstSharedPtr& msg, double scale_factor, rclcpp::Logger logger);

Eigen::Matrix4d odom_to_eigen(const nav_msgs::msg::Odometry& odom_msg);
Eigen::Matrix4d odom_to_eigen(const nav_msgs::msg::Odometry::ConstSharedPtr& odom_msg);

cv::Mat scale_intrinsics(const cv::Mat& K, double s);

} // namespace depth_fusion_ros