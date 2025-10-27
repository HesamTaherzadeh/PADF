#pragma once

#include <rclcpp/rclcpp.hpp>
#include <message_filters/subscriber.h>
#include <message_filters/synchronizer.h>
#include <message_filters/sync_policies/approximate_time.h>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <Eigen/Dense>
#include <mutex>
#include <atomic>
#include <thread>
#include <condition_variable>
#include <deque>
#include <memory> 

#include "depth_fusion_ros/types.hpp"
#include "depth_fusion_ros/fusion_worker.hpp"

using namespace std::chrono_literals;

typedef sensor_msgs::msg::Image Image;
typedef sensor_msgs::msg::CameraInfo CameraInfo;
typedef nav_msgs::msg::Odometry Odometry;
typedef message_filters::sync_policies::ApproximateTime<Image, Image, CameraInfo, Odometry> HighFreqSyncPolicy;

namespace depth_fusion_ros {

class DepthFusionNode : public rclcpp::Node
{
public:
    DepthFusionNode();
    ~DepthFusionNode() override;

private:
    // Callbacks
    void sparse_callback(const Image::ConstSharedPtr& sparse_msg);
    void high_freq_callback(
        const Image::ConstSharedPtr& rgb_msg,
        const Image::ConstSharedPtr& dense_msg,
        const CameraInfo::ConstSharedPtr& info_msg,
        const Odometry::ConstSharedPtr& odom_msg);

    void worker_loop();
    size_t queue_size() const;
    void enqueue(FramePacket&& pkt);
    bool dequeue(FramePacket& out);

    rclcpp::Publisher<Image>::SharedPtr fused_depth_pub_;
    rclcpp::Publisher<CameraInfo>::SharedPtr fused_info_pub_;
    message_filters::Subscriber<Image> rgb_sub_;
    message_filters::Subscriber<Image> dense_sub_;
    message_filters::Subscriber<CameraInfo> info_sub_;
    message_filters::Subscriber<Odometry> odom_sub_;
    std::shared_ptr<message_filters::Synchronizer<HighFreqSyncPolicy>> hf_sync_;
    rclcpp::Subscription<Image>::SharedPtr sparse_sub_;
    rclcpp::TimerBase::SharedPtr diag_timer_;

    double sparse_scale_;
    double dense_scale_;
    double opt_scale_;
    int worker_queue_max_;

    // Worker object
    std::unique_ptr<FusionWorker> worker_;

    // State for sparse depth
    std::mutex sparse_mutex_;
    cv::Mat latest_sparse_depth_;
    std::atomic<bool> has_sparse_depth_{false};

    std::atomic<bool> running_{false};
    std::thread worker_thread_;
    mutable std::mutex queue_mtx_;
    std::condition_variable queue_cv_;
    std::deque<FramePacket> queue_;

    std::atomic<size_t> dropped_count_{0};
    std::atomic<size_t> publish_count_{0};

    std::mutex worker_state_mutex_; 
    cv::Mat prev_fused_depth_;          
    cv::Mat prev_fused_depth_lo_raw_;   
    cv::Mat prev_fused_depth_lo_refined_; 
    Eigen::Matrix4d prev_odom_world_;
    std::atomic<bool> is_initialized_{false};

    // Counters for diagnostics
    std::atomic<size_t> sparse_count_{0};
    std::atomic<size_t> sync_count_{0};
};

} // namespace depth_fusion_ros