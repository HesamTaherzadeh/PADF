#pragma once

#include <opencv2/opencv.hpp>
#include <Eigen/Dense>

namespace Fusion {
    
    /**
     * @brief Re-projects a previous depth map into the current camera frame.
     * @param prev_fused_depth The depth map (CV_32F, meters) from the previous time step.
     * @param K Camera intrinsic matrix (3x3, CV_64F).
     * @param T_current_previous The 4x4 rigid body transform (Eigen::Matrix4d) that moves points
     * from the *previous* frame to the *current* frame.
     * @param warped_depth (Output) The new depth map (CV_32F).
     * @param confidence_map (Output) A map (CV_32F) of 0-1, where 1 means a valid
     * point was projected, 0 means it was occluded or went out of bounds.
     */
    void warp_frame_3d(
        const cv::Mat& prev_fused_depth,
        const cv::Mat& K,
        const Eigen::Matrix4d& T_current_previous,
        cv::Mat& warped_depth,
        cv::Mat& confidence_map);

    void solve_mrf_fusion(
        const cv::Mat& sparse_depth,
        const cv::Mat& dense_depth,
        const cv::Mat& rgb_image,
        const cv::Mat& warped_depth,
        const cv::Mat& confidence_map,
        cv::Mat& fused_depth,
        double weight_sparse,
        double weight_dense,
        double weight_temporal,
        double weight_smoothness,
        double smoothness_rgb_gamma);

    void refine_depth_map(
        const cv::Mat& raw_fused_depth,
        const cv::Mat& rgb_guide,
        cv::Mat& final_depth,
        int guided_filter_radius,
        double guided_filter_eps);
}