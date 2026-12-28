#pragma once
// [저널 2번] 수직/수평 역비율 정합 가중치 (작업 지시서 3-0-4).
// small_gicp GICPFactor를 감싸 점별 가중치를 H, b, e에 똑같이 곱한다.
// third_party/small_gicp는 수정하지 않는다.

#include <vector>

#include <small_gicp/factors/gicp_factor.hpp>
#include <small_gicp/registration/reduction_omp.hpp>
#include <small_gicp/registration/registration.hpp>
#include <small_gicp/registration/registration_helper.hpp>

namespace online_static_feature
{

// scan_static_features 의 intensity 필드에 싣는 클래스 라벨
constexpr int kClassHorizontal = 1; // 수평 조건(α)으로 살아남은 지면/천장
constexpr int kClassVertical = 2;   // 끝까지 통과한 벽/기둥 pillar

struct ClassWeights
{
    double vertical = 1.0;
    double horizontal = 1.0;
};

// w_v = N_h / N, w_h = N_v / N  (N = N_v + N_h, w_v + w_h = 1).
// 점이 적은 클래스가 큰 가중치를 받고, 클래스별 총합이 같아진다: N_v w_v = N_h w_h.
// 지시서 3-0-4의 N/(2 N_v), N/(2 N_h)와 두 가중치의 비가 같다(공통 배율만 다름).
// 한 클래스가 비면 균형을 잡을 대상이 없으므로 둘 다 1.
inline ClassWeights inverseRatioWeights(size_t n_vertical, size_t n_horizontal)
{
    ClassWeights w;
    if (n_vertical == 0 || n_horizontal == 0)
        return w;
    const double n = static_cast<double>(n_vertical + n_horizontal);
    w.vertical = static_cast<double>(n_horizontal) / n;
    w.horizontal = static_cast<double>(n_vertical) / n;
    return w;
}

struct ClassWeightedGICPFactor
{
    struct Setting
    {
        const std::vector<double> *weights = nullptr; // source 점 인덱스 순서
    };

    explicit ClassWeightedGICPFactor(const Setting &setting)
        : weights(setting.weights) {}

    template <typename Target, typename Source, typename Tree, typename Rejector>
    bool linearize(const Target &target, const Source &source, const Tree &tree,
                   const Eigen::Isometry3d &T, size_t source_index,
                   const Rejector &rejector,
                   Eigen::Matrix<double, 6, 6> *H,
                   Eigen::Matrix<double, 6, 1> *b, double *e)
    {
        weight = weights ? (*weights)[source_index] : 1.0;
        if (!base.linearize(target, source, tree, T, source_index, rejector, H, b, e))
            return false;
        *H *= weight;
        *b *= weight;
        *e *= weight;
        return true;
    }

    template <typename Target, typename Source>
    double error(const Target &target, const Source &source,
                 const Eigen::Isometry3d &T) const
    {
        return weight * base.error(target, source, T);
    }

    bool inlier() const { return base.inlier(); }

    const std::vector<double> *weights;
    double weight = 1.0;
    small_gicp::GICPFactor base;
};

// small_gicp::align()의 VGICP / GICP 경로와 같은 설정에 점별 가중치만 추가한 것.
// max_dist_sq < 0 이면 rejector 기본값을 쓴다(원본 VGICP 경로와 동일).
template <typename Target, typename Tree>
small_gicp::RegistrationResult alignClassWeighted(
    const Target &target, const small_gicp::PointCloud &source, const Tree &tree,
    const std::vector<double> &weights, const Eigen::Isometry3d &guess,
    const small_gicp::RegistrationSetting &setting, double max_dist_sq)
{
    small_gicp::Registration<ClassWeightedGICPFactor,
                             small_gicp::ParallelReductionOMP> reg;
    reg.point_factor.weights = &weights;
    reg.reduction.num_threads = setting.num_threads;
    if (max_dist_sq >= 0.0)
        reg.rejector.max_dist_sq = max_dist_sq;
    reg.criteria.rotation_eps = setting.rotation_eps;
    reg.criteria.translation_eps = setting.translation_eps;
    reg.optimizer.max_iterations = setting.max_iterations;
    reg.optimizer.verbose = setting.verbose;
    return reg.align(target, source, tree, guess);
}

} // namespace online_static_feature
