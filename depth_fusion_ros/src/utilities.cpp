#include "depth_fusion_ros/utilities.hpp"
#include <limits> // Required for numeric_limits

namespace depth_fusion_ros {

void mat_stats_f32(const cv::Mat& m, const char* name, rclcpp::Logger logger) {
    if (m.empty()) {
        RCLCPP_WARN(logger, "[%s] EMPTY", name);
        return;
    }
    if (m.type() != CV_32F) {
        RCLCPP_WARN(logger, "[%s] type=%d (expected CV_32F=5), size=%dx%d", name, m.type(), m.cols, m.rows);
        return;
    }
    double minv = std::numeric_limits<double>::quiet_NaN();
    double maxv = std::numeric_limits<double>::quiet_NaN();
    int nan_count = 0;

    cv::Mat finite_mask = (m == m); 
    if (cv::countNonZero(finite_mask) > 0) {
        cv::minMaxLoc(m, &minv, &maxv, nullptr, nullptr, finite_mask);
        cv::Mat isnan_mat = (m != m); 
        nan_count = cv::countNonZero(isnan_mat);
    } else {
        nan_count = m.total(); 
    }

    RCLCPP_DEBUG(logger, "[%s] size=%dx%d min=%.4f max=%.4f NaNs=%d", name, m.cols, m.rows, minv, maxv, nan_count);
}

cv::Mat convert_depth_msg(const sensor_msgs::msg::Image::ConstSharedPtr& msg, double scale_factor, rclcpp::Logger logger)
{
    try {
        cv_bridge::CvImagePtr cv_ptr;
        cv::Mat depth_float;

        if (msg->encoding == "16UC1") {
            cv_ptr = cv_bridge::toCvCopy(msg, "16UC1");
            if (cv_ptr->image.empty()) {
                 RCLCPP_ERROR(logger, "cv_bridge returned empty image for 16UC1 encoding."); return cv::Mat();
            }
            if (cv_ptr->image.cols <=0 || cv_ptr->image.rows <=0) {
                 RCLCPP_ERROR(logger, "cv_bridge returned invalid dimensions (%dx%d) for 16UC1.", cv_ptr->image.cols, cv_ptr->image.rows); return cv::Mat();
            }
            cv_ptr->image.convertTo(depth_float, CV_32F, 1.0 / scale_factor);
        } else if (msg->encoding == "32FC1") {
            cv_ptr = cv_bridge::toCvCopy(msg, "32FC1");
             if (cv_ptr->image.empty()) {
                 RCLCPP_ERROR(logger, "cv_bridge returned empty image for 32FC1 encoding."); return cv::Mat();
             }
             if (cv_ptr->image.cols <=0 || cv_ptr->image.rows <=0) {
                 RCLCPP_ERROR(logger, "cv_bridge returned invalid dimensions (%dx%d) for 32FC1.", cv_ptr->image.cols, cv_ptr->image.rows); return cv::Mat();
             }
            if (std::abs(scale_factor - 1.0) > 1e-6) {
                 cv_ptr->image.convertTo(depth_float, CV_32F, 1.0 / scale_factor);
            } else {
                depth_float = cv_ptr->image; // Already float meters
            }
        } else {
            RCLCPP_ERROR(logger, "Unsupported depth encoding: %s", msg->encoding.c_str());
            return cv::Mat();
        }

        cv::patchNaNs(depth_float, 0.0f);
        return depth_float;
    } catch (const cv_bridge::Exception& e) {
        RCLCPP_ERROR(logger, "cv_bridge exception during depth conversion for encoding '%s': %s", msg->encoding.c_str(), e.what());
        return cv::Mat();
    } catch (const cv::Exception& e) { // Catch potential OpenCV errors
        RCLCPP_ERROR(logger, "OpenCV exception during depth conversion for encoding '%s': %s", msg->encoding.c_str(), e.what());
        return cv::Mat();
    } catch (const std::exception& e) {
        RCLCPP_ERROR(logger, "Depth convert std exception: %s", e.what());
        return cv::Mat();
    }
}


Eigen::Matrix4d odom_to_eigen(const nav_msgs::msg::Odometry& odom_msg)
{
    const auto& p = odom_msg.pose.pose.position;
    const auto& q = odom_msg.pose.pose.orientation;
    Eigen::Quaterniond rotation(q.w, q.x, q.y, q.z);
    Eigen::Vector3d translation(p.x, p.y, p.z);
    Eigen::Matrix4d T = Eigen::Matrix4d::Identity();
    T.block<3, 3>(0, 0) = rotation.toRotationMatrix();
    T.block<3, 1>(0, 3) = translation;
    return T;
}

Eigen::Matrix4d odom_to_eigen(const nav_msgs::msg::Odometry::ConstSharedPtr& odom_msg)
{
    if (!odom_msg) {
        return Eigen::Matrix4d::Identity();
    }
    return odom_to_eigen(*odom_msg);
}

cv::Mat scale_intrinsics(const cv::Mat& K, double s) {
    cv::Mat K_lo = K.clone();
    if (K_lo.type() != CV_64F || K_lo.cols != 3 || K_lo.rows != 3) {
         return cv::Mat(); 
    }
    K_lo.at<double>(0,0) *= s; K_lo.at<double>(1,1) *= s; // fx, fy
    K_lo.at<double>(0,2) *= s; K_lo.at<double>(1,2) *= s; // cx, cy
    return K_lo;
}

} // namespace depth_fusion_ros