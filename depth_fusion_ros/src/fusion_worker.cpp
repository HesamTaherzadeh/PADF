#include "depth_fusion_ros/fusion_worker.hpp"
#include "depth_fusion_ros/fusion_solver.h"
#include "depth_fusion_ros/utilities.hpp"
#include <chrono>

struct AffineAB { float a, b; bool ok; };

AffineAB fit_affine_huber(const cv::Mat& x_dense_m,
                          const cv::Mat& y_sparse_m,
                          float huber_delta = 0.05f,
                          int max_iters = 10,
                          int sample_cap = 20000)
{
    CV_Assert(x_dense_m.type()==CV_32F && y_sparse_m.type()==CV_32F);
    std::vector<float> xs; xs.reserve(1<<15);
    std::vector<float> ys; ys.reserve(1<<15);

    for (int y=0; y<x_dense_m.rows; ++y) {
        const float* xd = x_dense_m.ptr<float>(y);
        const float* ys_ = y_sparse_m.ptr<float>(y);
        for (int x=0; x<x_dense_m.cols; ++x) {
            float d = xd[x], s = ys_[x];
            if (d>0.f && s>0.f && std::isfinite(d) && std::isfinite(s)) {
                xs.push_back(d); ys.push_back(s);
            }
        }
    }
    if ((int)xs.size() < 500) return {1.f, 0.f, false};

    if ((int)xs.size() > sample_cap) {
        float step = (float)xs.size() / sample_cap;
        std::vector<float> xs2; xs2.reserve(sample_cap);
        std::vector<float> ys2; ys2.reserve(sample_cap);
        for (float i=0.f; (int)xs2.size()<sample_cap && i<xs.size(); i+=step) {
            size_t k = (size_t)i;
            xs2.push_back(xs[k]); ys2.push_back(ys[k]);
        }
        xs.swap(xs2); ys.swap(ys2);
    }

    auto ols = [&](){
        double sx=0, sy=0, sxx=0, sxy=0; int n=(int)xs.size();
        for (int i=0;i<n;++i){ double x=xs[i], y=ys[i]; sx+=x; sy+=y; sxx+=x*x; sxy+=x*y; }
        double denom = n*sxx - sx*sx;
        if (std::abs(denom) < 1e-12) return std::make_pair(1.0, 0.0);
        double a = (n*sxy - sx*sy)/denom;
        double b = (sy - a*sx)/n;
        return std::make_pair(a,b);
    };
    auto ab0 = ols();
    double a = ab0.first, b = ab0.second;

    for (int it=0; it<max_iters; ++it) {
        double sw=0, swx=0, swy=0, swxx=0, swxy=0;
        const int n=(int)xs.size();
        for (int i=0;i<n;++i){
            double x=xs[i], y=ys[i];
            double r = y - (a*x + b);
            double ar = std::abs(r);
            double w = (ar <= huber_delta) ? 1.0 : (huber_delta / (ar + 1e-12));
            sw += w; swx += w*x; swy += w*y; swxx += w*x*x; swxy += w*x*y;
        }
        double denom = sw*swxx - swx*swx;
        if (std::abs(denom) < 1e-12) break;
        double a_new = (sw*swxy - swx*swy)/denom;
        double b_new = (swy - a_new*swx)/sw;
        if (std::abs(a_new-a) < 1e-6 && std::abs(b_new-b) < 1e-5) { a=a_new; b=b_new; break; }
        a=a_new; b=b_new;
    }

    double mx=0,my=0; for (size_t i=0;i<xs.size();++i){ mx+=xs[i]; my+=ys[i]; }
    mx/=xs.size(); my/=ys.size();
    double num=0, denx=0, deny=0;
    for (size_t i=0;i<xs.size();++i){
        double dx=xs[i]-mx, dy=ys[i]-my; num+=dx*dy; denx+=dx*dx; deny+=dy*dy;
    }
    double rho = num / std::sqrt((denx+1e-12)*(deny+1e-12));
    bool ok = std::isfinite(a) && std::isfinite(b) && rho>0.6;
    return {(float)a,(float)b,ok};
}

void apply_affine(const cv::Mat& dense_in, cv::Mat& dense_out,
                  float a, float b, float dmin=0.05f, float dmax=10.0f)
{
    dense_out.create(dense_in.size(), CV_32F);
    for (int y=0; y<dense_in.rows; ++y) {
        const float* src = dense_in.ptr<float>(y);
        float* dst = dense_out.ptr<float>(y);
        for (int x=0; x<dense_in.cols; ++x) {
            float v = src[x];
            if (!(v>0.f) || !std::isfinite(v)) { dst[x]=0.f; continue; }
            float u = a*v + b;
            if (u < dmin) u = dmin;
            if (u > dmax) u = dmax;
            dst[x] = u;
        }
    }
}

namespace depth_fusion_ros {

FusionWorker::FusionWorker(
    double opt_scale,
    double weight_sparse, double weight_dense, double weight_temporal, double weight_smoothness,
    double smoothness_rgb_gamma,
    int guided_filter_radius, double guided_filter_eps,
    rclcpp::Logger logger)
    : opt_scale_(opt_scale),
      weight_sparse_(weight_sparse), weight_dense_(weight_dense), weight_temporal_(weight_temporal), weight_smoothness_(weight_smoothness),
      smoothness_rgb_gamma_(smoothness_rgb_gamma),
      guided_filter_radius_(guided_filter_radius), guided_filter_eps_(guided_filter_eps),
      logger_(logger)
{}

cv::Mat FusionWorker::process_packet(
    const FramePacket& pkt,
    const Eigen::Matrix4d& prev_odom_world,
    const cv::Mat& prev_fused_depth_lo_raw,
    const cv::Mat& prev_fused_depth_lo_refined,
    bool is_initialized,
    cv::Mat& out_fused_lo_raw,
    cv::Mat& out_fused_lo_refined)
{
    auto t_start = std::chrono::high_resolution_clock::now();
    auto t1 = t_start, t2 = t_start, t2b = t_start, t3 = t_start, t4 = t_start, t5 = t_start, t6 = t_start;

    try {
        t1 = std::chrono::high_resolution_clock::now();

        const cv::Size full_size = pkt.rgb_image.size();
        if (full_size.width <= 0 || full_size.height <= 0) {
            RCLCPP_ERROR(logger_, "Worker received packet with invalid RGB size: %dx%d.", full_size.width, full_size.height);
            return cv::Mat();
        }

        const cv::Size lo_size(
            std::max(1, static_cast<int>(std::round(full_size.width  * opt_scale_))),
            std::max(1, static_cast<int>(std::round(full_size.height * opt_scale_))));

        if (lo_size.width < 8 || lo_size.height < 8) {
            RCLCPP_ERROR(logger_, "Worker opt_scale %.2f too small; resulting size %dx%d invalid.", opt_scale_, lo_size.width, lo_size.height);
            return cv::Mat();
        }

        cv::Mat K_lo = scale_intrinsics(pkt.K, opt_scale_);
        if (K_lo.empty()) {
            RCLCPP_ERROR(logger_, "Worker failed to scale intrinsics.");
            return cv::Mat();
        }

        cv::Mat rgb_lo, dense_lo, sparse_lo;
        cv::resize(pkt.rgb_image,      rgb_lo,    lo_size, 0, 0, cv::INTER_AREA);
        cv::resize(pkt.dense_depth_m,  dense_lo,  lo_size, 0, 0, cv::INTER_NEAREST);
        cv::resize(pkt.sparse_depth_m, sparse_lo, lo_size, 0, 0, cv::INTER_NEAREST);

        static float a_ema = 1.0f, b_ema = 0.0f;
        static bool  ab_init = false;

        {
            AffineAB ab = fit_affine_huber(dense_lo, sparse_lo, 0.05f, 8);
            if (ab.ok) {
                if (!ab_init) { a_ema = ab.a; b_ema = ab.b; ab_init = true; }
                const float alpha = 0.1f;
                a_ema = (1.0f - alpha) * a_ema + alpha * ab.a;
                b_ema = (1.0f - alpha) * b_ema + alpha * ab.b;
                RCLCPP_INFO(logger_, "Affine dense calibration: a=%.5f, b=%.5f (rho OK)", a_ema, b_ema);
            } else {
                RCLCPP_WARN(logger_, "Affine dense calibration skipped (insufficient correlation or data). Using previous a=%.5f, b=%.5f", a_ema, b_ema);
            }
        }

        cv::Mat dense_lo_cal;
        apply_affine(dense_lo, dense_lo_cal, a_ema, b_ema, 0.05f, 10.0f);

        t2 = std::chrono::high_resolution_clock::now();

        cv::Mat warped_lo, conf_lo;
        if (is_initialized) {
            Eigen::Matrix4d T_world_current = odom_to_eigen(pkt.odom);
            Eigen::Matrix4d T_current_previous = T_world_current.inverse() * prev_odom_world;

            cv::Mat prev_for_warp_lo;
            if (!prev_fused_depth_lo_refined.empty()) {
                prev_for_warp_lo = prev_fused_depth_lo_refined;
            } else if (!prev_fused_depth_lo_raw.empty()) {
                prev_for_warp_lo = prev_fused_depth_lo_raw;
            } else {
                RCLCPP_WARN(logger_, "Worker: No valid low-res previous depth for warping.");
            }

            if (!prev_for_warp_lo.empty()) {
                Fusion::warp_frame_3d(prev_for_warp_lo, K_lo, T_current_previous, warped_lo, conf_lo);
            }
        }

        t3 = std::chrono::high_resolution_clock::now();

        cv::Mat fused_lo_raw;
        Fusion::solve_mrf_fusion(
            sparse_lo, dense_lo_cal, rgb_lo,
            warped_lo, conf_lo, fused_lo_raw,
            weight_sparse_, weight_dense_, weight_temporal_,
            weight_smoothness_, smoothness_rgb_gamma_);

        t4 = std::chrono::high_resolution_clock::now();

        cv::Mat fused_lo_refined;
        Fusion::refine_depth_map(fused_lo_raw, rgb_lo, fused_lo_refined,
                                 guided_filter_radius_, guided_filter_eps_);

        {
            cv::Mat valid = (sparse_lo > 1e-3);
            cv::Mat diff; cv::absdiff(fused_lo_refined, sparse_lo, diff);
            diff.setTo(0, ~valid);
            double rmse_sparse = std::sqrt(cv::mean(diff.mul(diff), valid)[0]);
            RCLCPP_INFO(logger_, "RMSE to sparse (lo-res, m) = %.4f", rmse_sparse);
        }

        t5 = std::chrono::high_resolution_clock::now();

        cv::Mat fused_final_full;
        cv::resize(fused_lo_refined, fused_final_full, full_size, 0, 0, cv::INTER_LINEAR);

        t6 = std::chrono::high_resolution_clock::now();

        out_fused_lo_raw = fused_lo_raw.clone();
        out_fused_lo_refined = fused_lo_refined.clone();

        auto dt_resize_down = std::chrono::duration<double, std::milli>(t2 - t1).count();
        auto dt_warp        = std::chrono::duration<double, std::milli>(t3 - t2).count();
        auto dt_solve       = std::chrono::duration<double, std::milli>(t4 - t3).count();
        auto dt_refine_lo   = std::chrono::duration<double, std::milli>(t5 - t4).count();
        auto dt_resize_up   = std::chrono::duration<double, std::milli>(t6 - t5).count();
        auto dt_total_loop  = std::chrono::duration<double, std::milli>(t6 - t_start).count();

        RCLCPP_INFO(logger_,
                    "Worker Timing (ms): Total=%.1f | ResizeDn=%.1f Warp=%.1f Solve=%.1f RefineLo=%.1f ResizeUp=%.1f",
                    dt_total_loop, dt_resize_down, dt_warp, dt_solve, dt_refine_lo, dt_resize_up);

        return fused_final_full;
    }
    catch (const cv::Exception& e) {
        RCLCPP_ERROR(logger_, "Worker OpenCV exception: %s", e.what());
        return cv::Mat();
    }
    catch (const std::exception& e) {
        RCLCPP_ERROR(logger_, "Worker std exception: %s", e.what());
        return cv::Mat();
    }
}
}
