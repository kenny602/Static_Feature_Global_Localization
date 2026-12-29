// NDTCudaCore를 감싼 정합기. 최적화 반복은 fast_gicp의 LsqRegistration(step_lm)과 같다.
#include "../../../include/online_static_feature/ndt_cuda_matcher.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Cholesky>
#include <Eigen/Geometry>
#include <thrust/device_vector.h>

#include <fast_gicp/cuda/gaussian_voxelmap.cuh>
#include <fast_gicp/cuda/ndt_cuda.cuh>
#include <fast_gicp/so3/so3.hpp>

namespace online_static_feature
{
namespace
{
using Matrix6d = Eigen::Matrix<double, 6, 6>;
using Vector6d = Eigen::Matrix<double, 6, 1>;
using PointVector = std::vector<Eigen::Vector3f, Eigen::aligned_allocator<Eigen::Vector3f>>;

constexpr double kRotationEps = 2e-3;       // LsqRegistration 기본값
constexpr double kInitLambdaFactor = 1e-9;  // 〃
constexpr int kLmMaxIterations = 10;        // 〃

PointVector toPoints(const float *xyz, std::size_t n, std::size_t stride)
{
    PointVector out(n);
    for (std::size_t i = 0; i < n; ++i)
        out[i] = Eigen::Vector3f(xyz[i * stride], xyz[i * stride + 1], xyz[i * stride + 2]);
    return out;
}
}  // namespace

struct NdtCudaMatcher::Impl
{
    fast_gicp::cuda::NDTCudaCore core;
    double trans_eps;
    int max_iterations;

    double linearize(const Eigen::Isometry3d &T, Matrix6d &H, Vector6d &b)
    {
        core.update_correspondences(T);
        const double e = core.compute_error(T, &H, &b);
        // GPU는 센서 위치를 중심으로 미분한다(float32에서 지도 좌표 수백 m가 섞이지 않게).
        // 갱신은 지도 원점 기준(delta * T)이라 여기서 double로 옮긴다.
        const Eigen::Vector3d t = T.translation();
        Eigen::Matrix3d K;
        K << 0, -t.z(), t.y(), t.z(), 0, -t.x(), -t.y(), t.x(), 0;
        Matrix6d A = Matrix6d::Identity();
        A.block<3, 3>(3, 0) = -K;
        H = (A.transpose() * H * A).eval();
        b = (A.transpose() * b).eval();
        return e;
    }

    bool isConverged(const Eigen::Isometry3d &delta) const
    {
        const double r = (delta.linear() - Eigen::Matrix3d::Identity()).cwiseAbs().maxCoeff();
        const double t = delta.translation().cwiseAbs().maxCoeff();
        return std::max(r / kRotationEps, t / trans_eps) < 1.0;
    }

    // 한 번의 LM 갱신. 더 줄일 수 없으면 false.
    bool step(Eigen::Isometry3d &x, Eigen::Isometry3d &delta, double &lambda, double &cost)
    {
        Matrix6d H;
        Vector6d b;
        const double y0 = linearize(x, H, b);
        cost = y0;
        if (lambda < 0.0)
            lambda = kInitLambdaFactor * H.diagonal().cwiseAbs().maxCoeff();

        double nu = 2.0;
        for (int i = 0; i < kLmMaxIterations; ++i)
        {
            const Eigen::LDLT<Matrix6d> solver(H + lambda * Matrix6d::Identity());
            const Vector6d d = solver.solve(-b);
            if (!d.allFinite())
                return false;  // 겹치는 칸이 없음

            delta = fast_gicp::se3_exp(d);
            const Eigen::Isometry3d xi = delta * x;
            const double yi = core.compute_error(xi, nullptr, nullptr);
            const double rho = (y0 - yi) / d.dot(lambda * d - b);
            if (rho < 0)
            {
                if (isConverged(delta))
                    return true;
                lambda *= nu;
                nu *= 2;
                continue;
            }
            x = xi;
            cost = yi;
            lambda *= std::max(1.0 / 3.0, 1 - std::pow(2 * rho - 1, 3));
            return true;
        }
        return false;
    }
};

NdtCudaMatcher::NdtCudaMatcher(bool d2d, double resolution, double trans_eps, int max_iterations)
    : impl_(new Impl)
{
    impl_->trans_eps = trans_eps;
    impl_->max_iterations = max_iterations;
    impl_->core.set_resolution(resolution);
    impl_->core.set_distance_mode(d2d ? fast_gicp::NDTDistanceMode::D2D
                                      : fast_gicp::NDTDistanceMode::P2D);
    impl_->core.set_neighbor_search_method(fast_gicp::NeighborSearchMethod::DIRECT7, 0.0);
}

NdtCudaMatcher::~NdtCudaMatcher() = default;

void NdtCudaMatcher::setTarget(const float *xyz, std::size_t n, std::size_t stride)
{
    impl_->core.set_target_cloud(toPoints(xyz, n, stride));
    impl_->core.create_target_voxelmap();
}

NdtCudaResult NdtCudaMatcher::align(const float *xyz, std::size_t n, std::size_t stride,
                                    const double *T_guess)
{
    impl_->core.set_source_cloud(toPoints(xyz, n, stride));
    impl_->core.create_source_voxelmap();

    Eigen::Isometry3d x;
    x.matrix() = Eigen::Map<const Eigen::Matrix4d>(T_guess);

    NdtCudaResult result{};
    double lambda = -1.0, cost = 0.0;
    for (; result.iterations < impl_->max_iterations && !result.converged; ++result.iterations)
    {
        Eigen::Isometry3d delta = Eigen::Isometry3d::Identity();
        if (!impl_->step(x, delta, lambda, cost))
            break;
        result.converged = impl_->isConverged(delta);
    }
    Eigen::Map<Eigen::Matrix4d>(result.T) = x.matrix();
    const auto &cells = impl_->core.source_voxelmap;  // P2D에서는 만들지 않는다
    result.cost = cost / std::max(1, cells ? cells->voxelmap_info.num_voxels : static_cast<int>(n));
    return result;
}
}  // namespace online_static_feature
