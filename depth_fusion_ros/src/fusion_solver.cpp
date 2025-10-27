#include "depth_fusion_ros/fusion_solver.h"
#include "depth_fusion_ros/cost_functors.h"
#include <opencv2/ximgproc.hpp>
#include <ceres/ceres.h>
#include <iostream>
#include <vector>
#include <thread>
#include <Eigen/Dense>

namespace Fusion {

inline Eigen::Vector3d unproject(int u, int v, float d, const cv::Mat& K) {
    const double fx = K.at<double>(0, 0);
    const double fy = K.at<double>(1, 1);
    const double cx = K.at<double>(0, 2);
    const double cy = K.at<double>(1, 2);

    return Eigen::Vector3d(
        (u - cx) * d / fx,
        (v - cy) * d / fy,
        d
    );
}

inline Eigen::Vector2i project(const Eigen::Vector3d& P, const cv::Mat& K) {
    const double fx = K.at<double>(0, 0);
    const double fy = K.at<double>(1, 1);
    const double cx = K.at<double>(0, 2);
    const double cy = K.at<double>(1, 2);

    if (P.z() <= 1e-6) {
        return Eigen::Vector2i(-1, -1);
    }

    return Eigen::Vector2i(
        static_cast<int>(std::round((P.x() * fx / P.z()) + cx)),
        static_cast<int>(std::round((P.y() * fy / P.z()) + cy))
    );
}

void warp_frame_3d(
    const cv::Mat& prev_fused_depth,
    const cv::Mat& K,
    const Eigen::Matrix4d& T_current_previous,
    cv::Mat& warped_depth,
    cv::Mat& confidence_map) {

    const int width = prev_fused_depth.cols;
    const int height = prev_fused_depth.rows;

    warped_depth = cv::Mat::zeros(height, width, CV_32F);
    confidence_map = cv::Mat::zeros(height, width, CV_32F);
    cv::Mat z_buffer = cv::Mat(height, width, CV_32F, std::numeric_limits<float>::max());

    const Eigen::Matrix3d R = T_current_previous.block<3, 3>(0, 0);
    const Eigen::Vector3d t = T_current_previous.block<3, 1>(0, 3);

    for (int v = 0; v < height; ++v) {
        for (int u = 0; u < width; ++u) {
            float d_prev = prev_fused_depth.at<float>(v, u);
            if (d_prev <= 1e-3) {
                continue;
            }

            Eigen::Vector3d P_prev = unproject(u, v, d_prev, K);
            Eigen::Vector3d P_curr = R * P_prev + t;
            float d_curr = P_curr.z();

            if (d_curr <= 1e-3) {
                continue;
            }

            Eigen::Vector2i px_curr = project(P_curr, K);
            const int u_curr = px_curr.x();
            const int v_curr = px_curr.y();

            if (u_curr >= 0 && u_curr < width && v_curr >= 0 && v_curr < height) {
                if (d_curr < z_buffer.at<float>(v_curr, u_curr)) {
                    warped_depth.at<float>(v_curr, u_curr) = d_curr;
                    confidence_map.at<float>(v_curr, u_curr) = 1.0f;
                    z_buffer.at<float>(v_curr, u_curr) = d_curr;
                }
            }
        }
    }
}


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
    double smoothness_rgb_gamma)
{
    ceres::Problem problem;
    const int height = dense_depth.rows;
    const int width = dense_depth.cols;
    std::vector<double> depth_data(height * width);

    for (int r = 0; r < height; ++r) {
        for (int c = 0; c < width; ++c) {
            depth_data[r * width + c] = (double)dense_depth.at<float>(r, c);
        }
    }

    for (int r = 0; r < height; ++r) {
        for (int c = 0; c < width; ++c) {
            int idx = r * width + c;

            float s_depth = sparse_depth.at<float>(r, c);
            if (s_depth > 1e-3) {
                ceres::CostFunction* cost_function =
                    new ceres::AutoDiffCostFunction<SparseDataTerm, 1, 1>(
                        new SparseDataTerm(s_depth, sqrt(weight_sparse)));
                problem.AddResidualBlock(cost_function, nullptr, &depth_data[idx]);
           }

            float d_depth = dense_depth.at<float>(r, c);
            if (d_depth > 1e-3) {
                 ceres::CostFunction* cost_function =
                    new ceres::AutoDiffCostFunction<DenseDataTerm, 1, 1>(
                        new DenseDataTerm(d_depth, sqrt(weight_dense)));
                problem.AddResidualBlock(cost_function, nullptr, &depth_data[idx]);
            }

            if (!warped_depth.empty()) {
                float w_depth = warped_depth.at<float>(r, c);
                float conf = confidence_map.at<float>(r, c);
                if (w_depth > 1e-3 && conf > 0.5) {
                    ceres::CostFunction* cost_function =
                        new ceres::AutoDiffCostFunction<TemporalTerm, 1, 1>(
                            new TemporalTerm(w_depth, conf, sqrt(weight_temporal)));
                    problem.AddResidualBlock(cost_function, nullptr, &depth_data[idx]);
                }
            }

            if (c < width - 1) {
                cv::Vec3b color1 = rgb_image.at<cv::Vec3b>(r, c);
                cv::Vec3b color2 = rgb_image.at<cv::Vec3b>(r, c + 1);
                double color_dist = cv::norm(color1, color2, cv::NORM_L2);
                double gamma_squared = smoothness_rgb_gamma * smoothness_rgb_gamma;
                double rgb_weight = exp(- (color_dist * color_dist) / gamma_squared);

                ceres::CostFunction* cost_function =
                    new ceres::AutoDiffCostFunction<SmoothnessTerm, 1, 1, 1>(
                        new SmoothnessTerm(rgb_weight, sqrt(weight_smoothness)));
                problem.AddResidualBlock(cost_function, nullptr, &depth_data[idx], &depth_data[idx + 1]);
            }
            if (r < height - 1) {
                cv::Vec3b color1 = rgb_image.at<cv::Vec3b>(r, c);
                cv::Vec3b color2 = rgb_image.at<cv::Vec3b>(r + 1, c);
                double color_dist = cv::norm(color1, color2, cv::NORM_L2);
                double gamma_squared = smoothness_rgb_gamma * smoothness_rgb_gamma;
                double rgb_weight = exp(- (color_dist * color_dist) / gamma_squared);

                ceres::CostFunction* cost_function =
                    new ceres::AutoDiffCostFunction<SmoothnessTerm, 1, 1, 1>(
                        new SmoothnessTerm(rgb_weight, sqrt(weight_smoothness)));
                problem.AddResidualBlock(cost_function, nullptr, &depth_data[idx], &depth_data[idx + width]);
            }
        }
    }

    ceres::Solver::Options options;
    options.linear_solver_type = ceres::CGNR;
    options.preconditioner_type = ceres::JACOBI;
    options.max_num_iterations = 10;
    options.max_linear_solver_iterations = 100;
    options.function_tolerance = 1e-4;
    options.gradient_tolerance = 1e-6;
    options.num_threads = std::thread::hardware_concurrency();

    options.minimizer_progress_to_stdout = true;

    ceres::Solver::Summary summary;
    ceres::Solve(options, &problem, &summary);

    fused_depth = cv::Mat(height, width, CV_32F);
    for (int r = 0; r < height; ++r) {
        for (int c = 0; c < width; ++c) {
            fused_depth.at<float>(r, c) = static_cast<float>(depth_data[r * width + c]);
        }
    }

    const int N = problem.NumResidualBlocks();
    const double cost = summary.final_cost;
    const double mse_weighted = (2.0 * cost) / std::max(1, N);
    const double rmse_weighted = std::sqrt(mse_weighted);
    std::cout << "[PADF] residuals=" << N
            << "  final_cost=" << cost
            << "  weighted_MSE=" << mse_weighted
            << "  weighted_RMSE=" << rmse_weighted << " (meters)\n";
    }


void refine_depth_map(
    const cv::Mat& raw_fused_depth,
    const cv::Mat& rgb_guide,
    cv::Mat& final_depth,
    int guided_filter_radius,
    double guided_filter_eps)
{
    if (raw_fused_depth.empty() || rgb_guide.empty()) {
        if (raw_fused_depth.empty()) {
             std::cerr << "Error in refine_depth_map: raw_fused_depth is empty." << std::endl;
             final_depth = cv::Mat();
        } else {
             std::cerr << "Warning in refine_depth_map: rgb_guide is empty. Skipping filter." << std::endl;
             final_depth = raw_fused_depth.clone();
        }
        return;
    }

     if (raw_fused_depth.size() != rgb_guide.size()) {
         std::cerr << "Error in refine_depth_map: Input dimensions mismatch. Depth: "
                   << raw_fused_depth.size() << ", Guide: " << rgb_guide.size() << std::endl;
         final_depth = raw_fused_depth.clone();
         return;
     }

    cv::Mat guide_uchar;
    if (rgb_guide.type() == CV_8UC3) {
        guide_uchar = rgb_guide;
    } else {
        if (rgb_guide.channels() == 1) {
            cv::cvtColor(rgb_guide, guide_uchar, cv::COLOR_GRAY2BGR);
        } else if (rgb_guide.channels() == 3) {
            rgb_guide.convertTo(guide_uchar, CV_8U);
        } else {
             std::cerr << "Error in refine_depth_map: Unsupported guide image type: " << rgb_guide.type() << std::endl;
             final_depth = raw_fused_depth.clone();
             return;
        }
    }


    cv::Mat src_float;
    if (raw_fused_depth.type() == CV_32F) {
        src_float = raw_fused_depth;
    } else {
         raw_fused_depth.convertTo(src_float, CV_32F);
    }


    cv::ximgproc::guidedFilter(guide_uchar, src_float, final_depth, guided_filter_radius, guided_filter_eps);
}

}