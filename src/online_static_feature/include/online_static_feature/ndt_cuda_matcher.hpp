#pragma once
// GPU NDT 지도 정합. param matcher_type=ndt_cuda_d2d | ndt_cuda_p2d 로 켠다.
//
// GPU 코드는 시스템 것과 다른 버전의 Eigen으로 빌드된다. 두 버전이 섞이지 않도록
// 이 헤더에는 Eigen 타입을 쓰지 않는다. 행렬은 열 우선(column-major) 4x4 배열이다.

#include <cstddef>
#include <memory>

namespace online_static_feature
{
    struct NdtCudaResult
    {
        double T[16];      // T_target_source
        double cost;       // 마지막 정합 비용 / source 칸 수(P2D는 점 수) (CPU NDT의 fitness와 비교 불가)
        int iterations;
        bool converged;
    };

    class __attribute__((visibility("default"))) NdtCudaMatcher
    {
    public:
        // d2d: true면 스캔도 칸별 분포로 바꿔 맞추고(D2D), false면 점 그대로 맞춘다(P2D).
        NdtCudaMatcher(bool d2d, double resolution, double trans_eps, int max_iterations);
        ~NdtCudaMatcher();

        // xyz: 점마다 float 3개, stride는 점 하나의 float 개수(pcl::PointXYZ는 4)
        void setTarget(const float *xyz, std::size_t n, std::size_t stride);

        // source는 센서 근처를 원점으로 하는 좌표여야 한다(float32 정밀도).
        // GPU 오류가 나면 std::runtime_error를 던진다.
        NdtCudaResult align(const float *xyz, std::size_t n, std::size_t stride,
                            const double *T_guess);

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };
}
