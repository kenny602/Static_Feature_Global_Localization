#pragma once
// [저널 2번] 수직/수평 역비율 정합 가중치 (작업 지시서 3-0-4). 가중치 계산은 CPU NDT도 같이 쓴다.
// small_gicp GICPFactor를 감싸 점별 가중치를 H, b, e에 똑같이 곱한다.
// third_party/small_gicp는 수정하지 않는다.

#include <algorithm>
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

// 라벨별 점 비율의 역수를 가중치로 준다. 점이 적은 라벨일수록 오차가 정합에 크게 반영된다.
//   비율의 역수:     r_v = N / N_v,            r_h = N / N_h      (N = N_v + N_h)
//   합이 1로 정규화: w_v = r_v / (r_v + r_h),  w_h = r_h / (r_v + r_h)
// N_v, N_h는 축약한 뒤 정합에 실제로 들어가는 수직/수평 점 수다.
// 라벨별 가중치 총합이 같아진다: N_v w_v = N_h w_h.
// max_ratio: 두 가중치의 비(r_v / r_h)를 1/max_ratio ~ max_ratio 로 제한한다. 한 라벨의 점이 몇 개뿐일 때
// 그 점들에 정합이 끌려가는 것을 막는다. 제한에 걸리면 총합은 같지 않다. 0 이하 = 제한 없음.
// 한 라벨의 점이 없으면 균형을 잡을 대상이 없으므로 둘 다 1.
inline ClassWeights inverseRatioWeights(size_t n_vertical, size_t n_horizontal,
                                        double max_ratio)
{
    ClassWeights w;
    if (n_vertical == 0 || n_horizontal == 0)
        return w;
    const double n_total = static_cast<double>(n_vertical + n_horizontal);
    double inv_ratio_vertical = n_total / static_cast<double>(n_vertical);
    double inv_ratio_horizontal = n_total / static_cast<double>(n_horizontal);
    if (max_ratio > 0.0)
    {
        // 큰 쪽을 작은 쪽의 max_ratio 배까지만 허용
        const double limit = std::max(max_ratio, 1.0) *
                             std::min(inv_ratio_vertical, inv_ratio_horizontal);
        inv_ratio_vertical = std::min(inv_ratio_vertical, limit);
        inv_ratio_horizontal = std::min(inv_ratio_horizontal, limit);
    }
    const double sum = inv_ratio_vertical + inv_ratio_horizontal;
    w.vertical = inv_ratio_vertical / sum;
    w.horizontal = inv_ratio_horizontal / sum;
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
