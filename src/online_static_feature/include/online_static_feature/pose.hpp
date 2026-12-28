#pragma once
#include <Eigen/Geometry>

namespace online_static_feature
{

// 다음 프레임으로 이어지는 자세의 저장 형식: 단위 쿼터니언(double) + 위치.
// 회전행렬로 이어 가면 반올림 오차로 직교성이 깨지고 등속 예측이 그 오차를 키운다.
// 쿼터니언도 길이 오차는 커지므로, 만들 때마다 정규화한다. 행렬은 계산할 때만 만들어 쓴다.
struct Pose
{
    Eigen::Quaterniond q = Eigen::Quaterniond::Identity();
    Eigen::Vector3d t = Eigen::Vector3d::Zero();

    Pose() = default;
    Pose(const Eigen::Quaterniond &q_in, const Eigen::Vector3d &t_in)
        : q(q_in.normalized()), t(t_in) {}
    explicit Pose(const Eigen::Isometry3d &T)
        : Pose(Eigen::Quaterniond(T.linear()), T.translation()) {}

    Pose operator*(const Pose &o) const { return Pose(q * o.q, q * o.t + t); }
    Pose inverse() const
    {
        const Eigen::Quaterniond qi = q.conjugate();
        return Pose(qi, -(qi * t));
    }
    Eigen::Isometry3d isometry() const
    {
        Eigen::Isometry3d T = Eigen::Isometry3d::Identity();
        T.linear() = q.toRotationMatrix();
        T.translation() = t;
        return T;
    }
    Eigen::Matrix4f matrix4f() const { return isometry().matrix().cast<float>(); }
};

} // namespace online_static_feature
