#include "depth_fusion_ros/depth_fusion_node.hpp"
#include "depth_fusion_ros/utilities.hpp"
#include <cv_bridge/cv_bridge.h>
#include <exception>
#include <limits>

namespace depth_fusion_ros {

DepthFusionNode::DepthFusionNode() : Node("depth_fusion_node")
{
    RCLCPP_INFO(this->get_logger(), "Starting Pose-Anchored Depth Fusion (PADF) Node [Async Sparse + Worker]...");

    this->declare_parameter<double>("sparse_scale", 1000.0);
    this->declare_parameter<double>("dense_scale", 1.0);
    double weight_sparse = this->declare_parameter<double>("weight_sparse", 1000.0);
    double weight_dense = this->declare_parameter<double>("weight_dense", 0.1);
    double weight_temporal = this->declare_parameter<double>("weight_temporal", 2.0);
    double weight_smoothness = this->declare_parameter<double>("weight_smoothness", 0.5);
    double smoothness_rgb_gamma = this->declare_parameter<double>("smoothness_rgb_gamma", 15.0);
    int guided_filter_radius = this->declare_parameter<int>("guided_filter_radius", 5);
    double guided_filter_eps = this->declare_parameter<double>("guided_filter_eps", 0.01 * 0.01);
    std::string rgb_topic = this->declare_parameter<std::string>("rgb_topic", "/camera/rgb/image_raw");
    std::string dense_depth_topic = this->declare_parameter<std::string>("dense_depth_topic", "/dl_depth/image_raw");
    std::string sparse_depth_topic = this->declare_parameter<std::string>("sparse_depth_topic", "/camera/depth/image_raw");
    std::string camera_info_topic = this->declare_parameter<std::string>("camera_info_topic", "/camera/rgb/camera_info");
    std::string odom_topic = this->declare_parameter<std::string>("odom_topic", "/rtabmap/odom");
    this->declare_parameter<double>("opt_scale", 0.25);
    this->declare_parameter<int>("worker_queue_max", 2);

    this->get_parameter("sparse_scale", sparse_scale_);
    this->get_parameter("dense_scale", dense_scale_);
    this->get_parameter("opt_scale", opt_scale_);
    this->get_parameter("worker_queue_max", worker_queue_max_);
    opt_scale_ = std::clamp(opt_scale_, 0.1, 1.0);
    worker_queue_max_ = std::max(1, worker_queue_max_);


    worker_ = std::make_unique<FusionWorker>(
        opt_scale_,
        weight_sparse, weight_dense, weight_temporal, weight_smoothness,
        smoothness_rgb_gamma,
        guided_filter_radius, guided_filter_eps,
        this->get_logger());

    RCLCPP_INFO(this->get_logger(),
        "Params:\n"
        "  sparse_scale=%.1f dense_scale=%.1f opt_scale=%.2f queue_max=%d\n"
        "  w_sparse=%.3f w_dense=%.3f w_temp=%.3f w_smooth=%.3f rgb_gamma=%.3f\n"
        "  guided_r=%d guided_eps=%.6f\n"
        "Topics:\n"
        "  rgb: %s\n  dense: %s\n  sparse: %s\n  cam_info: %s\n  odom: %s",
        sparse_scale_, dense_scale_, opt_scale_, worker_queue_max_,
        weight_sparse, weight_dense, weight_temporal, weight_smoothness, smoothness_rgb_gamma,
        guided_filter_radius, guided_filter_eps,
        rgb_topic.c_str(), dense_depth_topic.c_str(), sparse_depth_topic.c_str(),
        camera_info_topic.c_str(), odom_topic.c_str());

    fused_depth_pub_ = this->create_publisher<Image>("/fused_depth/image_raw", 10);
    fused_info_pub_  = this->create_publisher<CameraInfo>("/fused_depth/camera_info", 10);

    diag_timer_ = this->create_wall_timer(5s, [this]() {
        RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 5000,
            "[Diag] recv: sparse=%zu rgb_sync=%zu publishes=%zu subs=%zu info_subs=%zu has_sparse=%s init=%s queue=%zu drops=%zu",
            sparse_count_.load(), sync_count_.load(), publish_count_.load(),
            fused_depth_pub_->get_subscription_count(),
            fused_info_pub_->get_subscription_count(),
            has_sparse_depth_ ? "true" : "false",
            is_initialized_ ? "true" : "false",
            queue_size(), dropped_count_.load());
    });

    rgb_sub_.subscribe(this, rgb_topic);
    dense_sub_.subscribe(this, dense_depth_topic);
    info_sub_.subscribe(this, camera_info_topic);
    odom_sub_.subscribe(this, odom_topic);

    hf_sync_ = std::make_shared<message_filters::Synchronizer<HighFreqSyncPolicy>>(
        HighFreqSyncPolicy(20), rgb_sub_, dense_sub_, info_sub_, odom_sub_);
    hf_sync_->registerCallback(&DepthFusionNode::high_freq_callback, this);

    sparse_sub_ = this->create_subscription<Image>(
        sparse_depth_topic, 1,
        std::bind(&DepthFusionNode::sparse_callback, this, std::placeholders::_1));

    running_.store(true);
    worker_thread_ = std::thread(&DepthFusionNode::worker_loop, this);

    RCLCPP_INFO(this->get_logger(), "Node initialized. Waiting for topics...");
}

DepthFusionNode::~DepthFusionNode()
{
    RCLCPP_INFO(this->get_logger(), "Shutting down DepthFusionNode...");
    running_.store(false);
    queue_cv_.notify_all();
    if (worker_thread_.joinable()) {
        RCLCPP_INFO(this->get_logger(), "Joining worker thread...");
        worker_thread_.join();
        RCLCPP_INFO(this->get_logger(), "Worker thread joined.");
    }
     RCLCPP_INFO(this->get_logger(), "Shutdown complete.");
}

size_t DepthFusionNode::queue_size() const {
    std::lock_guard<std::mutex> lk(queue_mtx_);
    return queue_.size();
}

void DepthFusionNode::enqueue(FramePacket&& pkt) {
    std::unique_lock<std::mutex> lk(queue_mtx_);
    if (queue_.size() >= static_cast<size_t>(worker_queue_max_)) {
        queue_.pop_front();
        dropped_count_++;
        RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 1000, "Worker queue full (size %d). Dropping oldest frame. Total drops: %zu", worker_queue_max_, dropped_count_.load());
    }
    queue_.push_back(std::move(pkt));
    lk.unlock();
    queue_cv_.notify_one();
}

bool DepthFusionNode::dequeue(FramePacket& out) {
    std::unique_lock<std::mutex> lk(queue_mtx_);
    if (!queue_cv_.wait_for(lk, 100ms, [&]{ return !running_.load() || !queue_.empty(); })) {
         return false;
    }
    if (!running_.load() && queue_.empty()) {
        return false;
    }
    if (!queue_.empty()) {
        out = std::move(queue_.front());
        queue_.pop_front();
        return true;
    }
    return false;
}

void DepthFusionNode::sparse_callback(const Image::ConstSharedPtr& sparse_msg)
{
    sparse_count_++;
    RCLCPP_DEBUG(this->get_logger(), "Sparse depth msg #%zu enc=%s stamp=%.3f",
                 sparse_count_.load(), sparse_msg->encoding.c_str(),
                 rclcpp::Time(sparse_msg->header.stamp).seconds());

    try {
        cv::Mat new_sparse = convert_depth_msg(sparse_msg, sparse_scale_, this->get_logger());

        if (!new_sparse.empty()) {
            std::lock_guard<std::mutex> lock(sparse_mutex_);
            latest_sparse_depth_ = new_sparse;
            has_sparse_depth_.store(true);
        } else {
            RCLCPP_WARN(this->get_logger(), "Conversion failed for sparse depth (empty).");
        }
    } catch (const std::exception& e) {
        RCLCPP_ERROR(this->get_logger(), "Exception in sparse_callback: %s", e.what());
    }
}

void DepthFusionNode::high_freq_callback(
    const Image::ConstSharedPtr& rgb_msg,
    const Image::ConstSharedPtr& dense_msg,
    const CameraInfo::ConstSharedPtr& info_msg,
    const Odometry::ConstSharedPtr& odom_msg)
{
    sync_count_++;
    RCLCPP_DEBUG(this->get_logger(), "Sync #%zu: rgb stamp=%.3f dense=%.3f info=%.3f odom=%.3f");
    RCLCPP_INFO_ONCE(this->get_logger(), "Receiving high-frequency data!");

    if (!has_sparse_depth_.load()) {
        RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 2000,
                             "No sparse depth received yet. Skipping enqueue.");
        return;
    }

    try {
        FramePacket pkt;
        pkt.receive_time = this->now();

        cv_bridge::CvImagePtr rgb_ptr;
        try {
            rgb_ptr = cv_bridge::toCvCopy(rgb_msg, "rgb8");
            pkt.rgb_image = rgb_ptr->image;
        } catch (const std::exception& e) {
            RCLCPP_ERROR(this->get_logger(), "RGB convert error: %s", e.what()); return;
        }

        pkt.dense_depth_m = convert_depth_msg(dense_msg, dense_scale_, this->get_logger());

        {
            std::lock_guard<std::mutex> lock(sparse_mutex_);
            if (!latest_sparse_depth_.empty()) {
                pkt.sparse_depth_m = latest_sparse_depth_.clone();
            } else {
                RCLCPP_ERROR(this->get_logger(), "has_sparse_depth_=true but latest_sparse_depth_ empty. Skipping."); return;
            }
        }

        if (pkt.rgb_image.empty() || pkt.dense_depth_m.empty() || pkt.sparse_depth_m.empty()) {
            RCLCPP_ERROR(this->get_logger(), "Empty input(s) after conversion. Skipping."); return;
        }

        if (info_msg->k.size() < 9) {
            RCLCPP_ERROR(this->get_logger(), "CameraInfo K size invalid. Skipping."); return;
        }
        pkt.K = (cv::Mat_<double>(3, 3) <<
                info_msg->k[0], info_msg->k[1], info_msg->k[2],
                info_msg->k[3], info_msg->k[4], info_msg->k[5],
                info_msg->k[6], info_msg->k[7], info_msg->k[8]);

        pkt.header = rgb_ptr->header;
        pkt.cam_info = *info_msg;
        pkt.cam_info.header = pkt.header;
        pkt.odom = *odom_msg;

        enqueue(std::move(pkt));
    } catch (const std::exception& e) {
        RCLCPP_ERROR(this->get_logger(), "Exception in high_freq_callback: %s", e.what());
    }
}

void DepthFusionNode::worker_loop()
{
    RCLCPP_INFO(this->get_logger(), "Worker thread started.");
    Eigen::Matrix4d local_prev_odom_world; 
    cv::Mat local_prev_fused_lo_raw;
    cv::Mat local_prev_fused_lo_refined;
    bool local_is_initialized = false;

    while (running_.load()) {
        FramePacket pkt;
        if (!dequeue(pkt)) {
            if (running_.load()) continue; 
            else break; 
        }

        cv::Mat fused_final_full;
        cv::Mat current_fused_lo_raw;
        cv::Mat current_fused_lo_refined;

        fused_final_full = worker_->process_packet(
            pkt,
            local_prev_odom_world, 
            local_prev_fused_lo_raw,
            local_prev_fused_lo_refined,
            local_is_initialized,
            current_fused_lo_raw,
            current_fused_lo_refined);

        if (fused_final_full.empty()) {
            RCLCPP_WARN(this->get_logger(), "Worker process_packet returned empty. Skipping publish/state update.");
            continue;
        }

        try {
            cv::Mat fused_depth_16u;
            fused_final_full.convertTo(fused_depth_16u, CV_16U, 1000.0);
            if (fused_depth_16u.empty()) {
                RCLCPP_ERROR(this->get_logger(), "fused_depth_16u is empty after convertTo(). Skipping publish.");
                continue;
            }

            cv_bridge::CvImage fused_bridge(pkt.header, "16UC1", fused_depth_16u);
            fused_depth_pub_->publish(*fused_bridge.toImageMsg());

            auto fused_info_msg = std::make_shared<CameraInfo>(pkt.cam_info);
            fused_info_msg->header = pkt.header; 
            fused_info_pub_->publish(*fused_info_msg);

            publish_count_++;
        } catch (const std::exception& e) {
            RCLCPP_ERROR(this->get_logger(), "Exception during publish: %s", e.what());
        }

        local_prev_odom_world = odom_to_eigen(pkt.odom);
        local_prev_fused_lo_raw = std::move(current_fused_lo_raw);
        local_prev_fused_lo_refined = std::move(current_fused_lo_refined);
        local_is_initialized = true;

        {
             std::lock_guard<std::mutex> lock(worker_state_mutex_);
             prev_fused_depth_ = fused_final_full.clone(); 
             prev_odom_world_ = local_prev_odom_world;
             prev_fused_depth_lo_raw_ = local_prev_fused_lo_raw.clone();
             prev_fused_depth_lo_refined_ = local_prev_fused_lo_refined.clone();
             is_initialized_.store(true);
        }

        auto dt_ms = (this->now() - pkt.receive_time).seconds() * 1000.0;
        RCLCPP_DEBUG(this->get_logger(), "End-to-end Latency: %.2f ms | Pub Count: %zu | Dropped: %zu",
                     dt_ms, publish_count_.load(), dropped_count_.load());
    }
    RCLCPP_INFO(this->get_logger(), "Worker thread exiting.");
}


}


int main(int argc, char** argv)
{
    rclcpp::init(argc, argv);
    auto node = std::make_shared<depth_fusion_ros::DepthFusionNode>();

    rclcpp::executors::MultiThreadedExecutor exec(rclcpp::ExecutorOptions(), 4);
    exec.add_node(node);
    exec.spin();

    rclcpp::shutdown();
    return 0;
}