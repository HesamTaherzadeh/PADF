#pragma once

#include "depth_fusion_ros/types.hpp"
#include <rclcpp/rclcpp.hpp> 
#include <opencv2/opencv.hpp>
#include <atomic>

namespace depth_fusion_ros {

class FusionWorker {
public:
    FusionWorker(
        double opt_scale,
        double weight_sparse, double weight_dense, double weight_temporal, double weight_smoothness,
        double smoothness_rgb_gamma,
        int guided_filter_radius, double guided_filter_eps,
        rclcpp::Logger logger);

    cv::Mat process_packet(
        const FramePacket& pkt,
        const Eigen::Matrix4d& prev_odom_world, 
        const cv::Mat& prev_fused_depth_lo_raw,
        const cv::Mat& prev_fused_depth_lo_refined,
        bool is_initialized,
        cv::Mat& out_fused_lo_raw,
        cv::Mat& out_fused_lo_refined);

private:
    double opt_scale_;
    double weight_sparse_;
    double weight_dense_;
    double weight_temporal_;
    double weight_smoothness_;
    double smoothness_rgb_gamma_;
    int guided_filter_radius_;
    double guided_filter_eps_;

    rclcpp::Logger logger_; 
};

} // namespace depth_fusion_ros