#pragma once

#include <ceres/ceres.h>
#include <ceres/autodiff_cost_function.h> 

namespace Fusion {

// Cost functor for the sparse data term.
struct SparseDataTerm {
    SparseDataTerm(double sparse_depth, double weight)
        : sparse_depth_(sparse_depth), weight_(weight) {}

    template <typename T>
    bool operator()(const T* const depth, T* residual) const {
        *residual = T(weight_) * (*depth - T(sparse_depth_));
        return true;
    }

private:
    const double sparse_depth_;
    const double weight_;
};

// Cost functor for the dense data term.
struct DenseDataTerm {
    DenseDataTerm(double dense_depth, double weight)
        : dense_depth_(dense_depth), weight_(weight) {}

    template <typename T>
    bool operator()(const T* const depth, T* residual) const {
        *residual = T(weight_) * (*depth - T(dense_depth_));
        return true;
    }

private:
    const double dense_depth_;
    const double weight_;
};

// Cost functor for the temporal consistency term.
struct TemporalTerm {
    TemporalTerm(double warped_depth, double confidence, double weight)
        : warped_depth_(warped_depth), confidence_(confidence), weight_(weight) {}

    template <typename T>
    bool operator()(const T* const depth, T* residual) const {
        *residual = T(weight_ * confidence_) * (*depth - T(warped_depth_));
        return true;
    }

private:
    const double warped_depth_;
    const double confidence_;
    const double weight_;
};

// Cost functor for the RGB-guided smoothness term.
struct SmoothnessTerm {
    SmoothnessTerm(double rgb_weight, double weight)
        : rgb_weight_(rgb_weight), weight_(weight) {}

    template <typename T>
    bool operator()(const T* const depth1, const T* const depth2, T* residual) const {
        *residual = T(weight_ * rgb_weight_) * (*depth1 - *depth2);
        return true;
    }

private:
    const double rgb_weight_;
    const double weight_;
};

} // namespace Fusion