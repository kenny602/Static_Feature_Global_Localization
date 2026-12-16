// deskew 오프라인 평가 (scan-to-map).
//
// 같은 원본 스캔을 4가지로 만든 뒤, 각각을 같은 초기 pose에서 LAS 맵에 정합하고
// 정합 후 맵과의 잔차를 비교한다. 스캔·맵·초기값·정합 설정이 모두 같고 점 보정만
// 다르므로, 차이는 deskew 효과만 반영한다. 실행마다 결과가 흔들리지 않는다.
//
//   V0 none     : 보정 없음 (현재 baseline)
//   V1 causal+  : 노드 구현과 같은 보정. ξ̇ = Log(T_{k-2}^{-1} T_{k-1}) / Δt (과거 두 프레임)
//   V2 causal-  : V1의 부호 반대 (대조군. 열 시간 순서를 뒤집은 것과 같다)
//   V3 central+ : ξ̇ = Log(T_{k-1}^{-1} T_{k+1}) / Δt (앞뒤 프레임, 미래 정보를 쓰므로 온라인 불가. 상한 참고용)
//   V4 twopass+ : ξ̇ = Log(T_{k-1}^{-1} T_k) / Δt (현재 프레임의 1차 정합 결과로 속도 → 보정 후 재정합.
//                 온라인에서 정합 2회로 구현 가능. 여기서 T_k는 보정 없는 스캔의 정합 결과(CSV))
//   V5 iter1+   : LOAM(V-C, D) 방식 반복형의 1회차. 보정 없이 정합 → T로 ξ̇ = Log(T_{k-1,end}^{-1} T)/Δt
//                 → 보정 → 재정합. T_{k-1,end}는 직전 프레임을 같은 반복형으로 처리한 스캔 끝 pose
//                 (노드에서 frames_.back()과 같은 값. 직전 프레임이 없으면 CSV pose로 대체)
//   V6 iterN+   : V5를 pose 변화가 1 mm·0.01° 미만이 될 때까지 반복 (최대 kMaxDeskewIter회)
//                 → V5·V6은 직전 프레임의 보정 후 pose가 속도에 다시 들어가는 피드백 때문에 발산했다.
//   V7 twopass_mid: V4와 같은 속도, 보정 기준만 스캔 중간 시각. p' = Exp((c/W - 0.5) * T_scan * ξ̇) p
//
// 실행할 변형은 환경변수 DME_VARIANTS(예: "0,4,7")로 고른다. 기본은 전부. 안 돌린 변형은 conv=-1.
// 끝/중간 기준 비교용으로 V4·V7 정합 결과의 V0 대비 상대 변환(body frame)과 T_scan·ξ̇(twopass)를 같이 쓴다.
// 원본 정합 pose의 실효 시각이 σ면, 끝 기준 결과는 V0에서 (1-σ)·T_scan·ξ̇, 중간 기준은 (0.5-σ)·T_scan·ξ̇만큼 움직인다.
//
// 보정식 (스캔 끝 기준): p' = Exp((c/W - 1) * T_scan * ξ̇) p,  c = 열 번호
//
// T_k는 이전 localizer 실행 CSV(map_localizer.csv)의 프레임별 맵 좌표 pose(T_map_lidar).
// ξ̇는 body-frame twist라 맵/odom 좌표계 선택과 무관하다.
//
// 사용:
//   deskew_map_eval <bag> <localizer_csv> <map_pcd> <out_csv> [start_sec] [dur_sec]
//   start/dur는 bag 시작 기준 초. 생략하면 전체.

#include <rosbag/bag.h>
#include <rosbag/view.h>
#include <sensor_msgs/PointCloud2.h>
#include <sensor_msgs/point_cloud2_iterator.h>

#include <small_gicp/ann/kdtree.hpp>
#include <small_gicp/ann/gaussian_voxelmap.hpp>
#include <small_gicp/points/point_cloud.hpp>
#include <small_gicp/registration/registration_helper.hpp>
#include <small_gicp/util/lie.hpp>

#include <Eigen/Geometry>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace
{
// localizer(map_localizer.yaml)와 같은 값
constexpr double kMapLeaf = 0.5;        // map_voxel_leaf
constexpr double kSrcLeaf = 0.5;        // sg_downsample_resolution
constexpr int kNumNeighbors = 20;       // sg_num_neighbors
constexpr double kVoxelRes = 1.0;       // sg_voxel_resolution
constexpr double kMaxCorr = 1.0;        // sg_max_corr_dist
// accumulator crop
constexpr double kMinRange = 1.0, kMaxRange = 120.0, kZMin = -3.0, kZMax = 8.0;
constexpr double kScanPeriod = 0.1;
constexpr int kThreads = 6;
constexpr int kNumVariants = 8;
constexpr int kMaxDeskewIter = 5;
const char *kVariantName[kNumVariants] = {"none", "causal_p", "causal_m", "central_p", "twopass_p", "iter1_p", "iterN_p", "twopass_mid"};

struct Pose
{
    double stamp;
    Eigen::Isometry3d T = Eigen::Isometry3d::Identity();
};

Eigen::Matrix<double, 6, 1> se3Log(const Eigen::Isometry3d &T)
{
    const Eigen::AngleAxisd aa(T.linear());
    const double th = aa.angle();
    const Eigen::Vector3d w = th * aa.axis();
    const Eigen::Matrix3d W = small_gicp::skew(w);
    Eigen::Matrix3d Vi;
    if (th < 1e-6)
        Vi = Eigen::Matrix3d::Identity() - 0.5 * W + (1.0 / 12.0) * W * W;
    else
        Vi = Eigen::Matrix3d::Identity() - 0.5 * W +
             (1.0 - th * std::sin(th) / (2.0 * (1.0 - std::cos(th)))) / (th * th) * W * W;
    Eigen::Matrix<double, 6, 1> xi;
    xi.head<3>() = w;
    xi.tail<3>() = Vi * T.translation();
    return xi;
}

std::vector<Pose> loadCsv(const std::string &path)
{
    std::ifstream f(path);
    std::string line;
    std::getline(f, line);
    std::vector<std::string> cols;
    {
        std::stringstream ss(line);
        std::string c;
        while (std::getline(ss, c, ','))
            cols.push_back(c);
    }
    auto idx = [&](const std::string &n) {
        return int(std::find(cols.begin(), cols.end(), n) - cols.begin());
    };
    const int is = idx("stamp"), ix = idx("x"), iy = idx("y"), iz = idx("z"),
              ir = idx("roll"), ip = idx("pitch"), iw = idx("yaw");
    std::vector<Pose> out;
    while (std::getline(f, line))
    {
        std::vector<std::string> v;
        std::stringstream ss(line);
        std::string c;
        while (std::getline(ss, c, ','))
            v.push_back(c);
        if ((int)v.size() < (int)cols.size())
            continue;
        Pose p;
        p.stamp = std::stod(v[is]);
        // map_localizer_node: R = Rz(yaw) Ry(pitch) Rx(roll)
        p.T = Eigen::Isometry3d::Identity();
        p.T.linear() = (Eigen::AngleAxisd(std::stod(v[iw]), Eigen::Vector3d::UnitZ()) *
                        Eigen::AngleAxisd(std::stod(v[ip]), Eigen::Vector3d::UnitY()) *
                        Eigen::AngleAxisd(std::stod(v[ir]), Eigen::Vector3d::UnitX()))
                           .toRotationMatrix();
        p.T.translation() << std::stod(v[ix]), std::stod(v[iy]), std::stod(v[iz]);
        out.push_back(p);
    }
    std::sort(out.begin(), out.end(), [](const Pose &a, const Pose &b) { return a.stamp < b.stamp; });
    return out;
}

// 바이너리 PCD(x y z intensity float32)를 bbox로 자르면서 kMapLeaf 복셀 중심으로 축약
std::vector<Eigen::Vector4d> loadMapCropped(const std::string &path, const Eigen::Vector3d &lo,
                                            const Eigen::Vector3d &hi)
{
    std::ifstream f(path, std::ios::binary);
    std::string line;
    size_t npts = 0, step = 0;
    int nfields = 0;
    while (std::getline(f, line))
    {
        std::stringstream ss(line);
        std::string key;
        ss >> key;
        if (key == "POINTS")
            ss >> npts;
        else if (key == "SIZE")
        {
            int s;
            while (ss >> s)
            {
                step += s;
                ++nfields;
            }
        }
        else if (key == "DATA")
        {
            std::string kind;
            ss >> kind;
            if (kind != "binary")
                throw std::runtime_error("map PCD must be DATA binary");
            break;
        }
    }
    if (step < 12)
        throw std::runtime_error("bad PCD header");
    struct Acc
    {
        double x = 0, y = 0, z = 0;
        int n = 0;
    };
    std::unordered_map<uint64_t, Acc> vox;
    vox.reserve(8'000'000);
    const size_t chunk = 1'000'000;
    std::vector<char> buf(chunk * step);
    size_t done = 0;
    while (done < npts)
    {
        const size_t n = std::min(chunk, npts - done);
        f.read(buf.data(), n * step);
        for (size_t i = 0; i < n; ++i)
        {
            const float *p = reinterpret_cast<const float *>(buf.data() + i * step);
            const double x = p[0], y = p[1], z = p[2];
            if (!(x >= lo.x() && x <= hi.x() && y >= lo.y() && y <= hi.y() && z >= lo.z() && z <= hi.z()))
                continue;
            const int64_t ix = (int64_t)std::floor(x / kMapLeaf) + (1 << 20);
            const int64_t iy = (int64_t)std::floor(y / kMapLeaf) + (1 << 20);
            const int64_t iz = (int64_t)std::floor(z / kMapLeaf) + (1 << 20);
            Acc &a = vox[(uint64_t(ix) << 42) | (uint64_t(iy) << 21) | uint64_t(iz)];
            a.x += x;
            a.y += y;
            a.z += z;
            ++a.n;
        }
        done += n;
    }
    std::vector<Eigen::Vector4d> out;
    out.reserve(vox.size());
    for (const auto &kv : vox)
        out.emplace_back(kv.second.x / kv.second.n, kv.second.y / kv.second.n, kv.second.z / kv.second.n, 1.0);
    return out;
}

struct Metrics
{
    bool converged = false;
    size_t iters = 0, inliers = 0, n_src = 0;
    double err_per_inlier = 0, p2pl_med = 0, p2pl_mean = 0, inlier_frac = 0;
    double dtrans = 0, drot_deg = 0;  // 정합 결과가 초기값에서 움직인 양
    Eigen::Isometry3d T = Eigen::Isometry3d::Identity();
};

}  // namespace

int main(int argc, char **argv)
{
    if (argc < 5)
    {
        std::cerr << "usage: deskew_map_eval <bag> <localizer_csv> <map_pcd> <out_csv> [start_sec] [dur_sec]\n";
        return 1;
    }
    const std::string bag_path = argv[1], csv_path = argv[2], map_path = argv[3], out_path = argv[4];
    const double start_off = argc > 5 ? std::stod(argv[5]) : 0.0;
    const double dur = argc > 6 ? std::stod(argv[6]) : 1e9;

    bool run_variant[kNumVariants];
    {
        const char *env = std::getenv("DME_VARIANTS");
        for (int v = 0; v < kNumVariants; ++v)
            run_variant[v] = (env == nullptr);
        if (env)
        {
            std::stringstream ss(env);
            std::string tok;
            while (std::getline(ss, tok, ','))
                if (!tok.empty() && std::stoi(tok) >= 0 && std::stoi(tok) < kNumVariants)
                    run_variant[std::stoi(tok)] = true;
        }
        run_variant[0] = true;  // 기준선은 항상
    }
    const auto poses = loadCsv(csv_path);
    std::map<long long, size_t> by_stamp;  // stamp(µs) -> pose index
    for (size_t i = 0; i < poses.size(); ++i)
        by_stamp[std::llround(poses[i].stamp * 1e6)] = i;
    std::cerr << "csv poses: " << poses.size() << "\n";

    rosbag::Bag bag(bag_path, rosbag::bagmode::Read);
    rosbag::View full(bag, rosbag::TopicQuery("/ouster/points"));
    const ros::Time t0 = full.getBeginTime();
    const ros::Time ts = t0 + ros::Duration(start_off);
    const ros::Time te = (start_off + dur > 1e8) ? full.getEndTime() : ts + ros::Duration(dur);
    rosbag::View view(bag, rosbag::TopicQuery("/ouster/points"), ts, te);

    // 맵 crop 범위: 구간에 해당하는 pose들의 bbox ± (max_range + 여유)
    // bag 기록 시각과 CSV stamp(센서 시각)는 기준이 달라, 첫 스캔 하나로 오프셋을 구한다.
    double seg_s0 = 0, seg_s1 = 0;
    for (const auto &m : view)
    {
        auto pc = m.instantiate<sensor_msgs::PointCloud2>();
        if (!pc)
            continue;
        const double offset = pc->header.stamp.toSec() - m.getTime().toSec();
        seg_s0 = ts.toSec() + offset;
        seg_s1 = te.toSec() + offset;
        break;
    }
    Eigen::Vector3d lo = Eigen::Vector3d::Constant(1e18), hi = Eigen::Vector3d::Constant(-1e18);
    for (const auto &p : poses)
        if (p.stamp >= seg_s0 - 1 && p.stamp <= seg_s1 + 1)
        {
            lo = lo.cwiseMin(p.T.translation());
            hi = hi.cwiseMax(p.T.translation());
        }
    if (lo.x() > hi.x())
    {
        std::cerr << "no csv poses in segment\n";
        return 1;
    }
    lo -= Eigen::Vector3d(kMaxRange + 10, kMaxRange + 10, 30);
    hi += Eigen::Vector3d(kMaxRange + 10, kMaxRange + 10, 30);

    auto tic = std::chrono::steady_clock::now();
    const auto map_pts = loadMapCropped(map_path, lo, hi);
    auto [target, target_tree] = small_gicp::preprocess_points(map_pts, kMapLeaf, kNumNeighbors, kThreads);
    auto target_vox = small_gicp::create_gaussian_voxelmap(*target, kVoxelRes);
    std::cerr << "map points (cropped, " << kMapLeaf << " m): " << target->size() << " in "
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - tic).count() << " s\n";

    small_gicp::RegistrationSetting setting;
    setting.type = small_gicp::RegistrationSetting::VGICP;
    setting.voxel_resolution = kVoxelRes;
    setting.max_correspondence_distance = kMaxCorr;
    setting.num_threads = kThreads;

    std::ofstream out(out_path);
    out << "stamp,dt_prev,yaw_rate_dps,speed_mps,ang_rate_dps";
    for (int v = 0; v < kNumVariants; ++v)
    {
        const std::string n = kVariantName[v];
        out << "," << n << "_conv," << n << "_iters," << n << "_inliers," << n << "_nsrc," << n
            << "_err_per_inlier," << n << "_p2pl_med," << n << "_p2pl_mean," << n << "_inlier_frac,"
            << n << "_dtrans," << n << "_drot_deg";
    }
    out << ",dT_causal_vs_none_trans,dT_causal_vs_none_rot_deg,iterN_count,iter_prev_fallback"
        << ",d_end_tx,d_end_ty,d_end_tz,d_end_rz,d_mid_tx,d_mid_ty,d_mid_tz,d_mid_rz"
        << ",m_tx,m_ty,m_tz,m_rz\n";
    out.precision(9);

    size_t n_done = 0, n_skip = 0, n_prev_fallback = 0;
    std::map<size_t, Eigen::Isometry3d> iter_end_pose;  // CSV 인덱스 -> 반복형 스캔 끝 pose
    for (const auto &m : view)
    {
        auto pc = m.instantiate<sensor_msgs::PointCloud2>();
        if (!pc || pc->height < 2 || pc->width < 2)
            continue;
        const double stamp = pc->header.stamp.toSec();
        auto it = by_stamp.find(std::llround(stamp * 1e6));
        if (it == by_stamp.end())
        {
            ++n_skip;
            continue;
        }
        const size_t k = it->second;
        // 과거 두 프레임(k-2, k-1)과 다음 프레임(k+1)이 필요. 프레임 누락은 0.35 s까지 허용
        if (k < 2 || k + 1 >= poses.size())
        {
            ++n_skip;
            continue;
        }
        const double dt_c = poses[k - 1].stamp - poses[k - 2].stamp;
        const double dt_prev = poses[k].stamp - poses[k - 1].stamp;
        const double dt_n = poses[k + 1].stamp - poses[k - 1].stamp;
        if (dt_c < 0.05 || dt_c > 0.35 || dt_prev < 0.05 || dt_prev > 0.35 || dt_n < 0.1 || dt_n > 0.5)
        {
            ++n_skip;
            continue;
        }
        const Eigen::Matrix<double, 6, 1> xi_causal =
            se3Log(poses[k - 2].T.inverse() * poses[k - 1].T) / dt_c;
        const Eigen::Matrix<double, 6, 1> xi_central =
            se3Log(poses[k - 1].T.inverse() * poses[k + 1].T) / dt_n;
        const Eigen::Matrix<double, 6, 1> xi_twopass =
            se3Log(poses[k - 1].T.inverse() * poses[k].T) / dt_prev;

        // 원본 점 + 열 번호
        const uint32_t W = pc->width;
        std::vector<Eigen::Vector3d> raw;
        std::vector<uint32_t> col;
        raw.reserve(pc->width * pc->height);
        col.reserve(pc->width * pc->height);
        sensor_msgs::PointCloud2ConstIterator<float> ix(*pc, "x"), iy(*pc, "y"), iz(*pc, "z");
        for (size_t i = 0; ix != ix.end(); ++ix, ++iy, ++iz, ++i)
        {
            const double x = *ix, y = *iy, z = *iz;
            if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z))
                continue;
            const double r2 = x * x + y * y + z * z;  // 거리 crop은 보정 전 좌표
            if (r2 < kMinRange * kMinRange || r2 > kMaxRange * kMaxRange)
                continue;
            raw.emplace_back(x, y, z);
            col.push_back(uint32_t(i % W));
        }

        const Eigen::Isometry3d &init = poses[k].T;

        // 속도 xi로 스캔 끝 기준 보정(nullptr면 보정 없음) → z crop → 축약·공분산
        auto makeCloud = [&](const Eigen::Matrix<double, 6, 1> *xi, double ref = 1.0) {
            std::vector<Eigen::Isometry3d> colT;
            if (xi)
            {
                colT.resize(W);
                for (uint32_t c = 0; c < W; ++c)
                    colT[c] = small_gicp::se3_exp(((double(c) / W) - ref) * kScanPeriod * (*xi));
            }
            std::vector<Eigen::Vector4d> pts;
            pts.reserve(raw.size());
            for (size_t i = 0; i < raw.size(); ++i)
            {
                const Eigen::Vector3d q = xi ? Eigen::Vector3d(colT[col[i]] * raw[i]) : raw[i];
                if (q.z() < kZMin || q.z() > kZMax)  // z crop은 보정 후 좌표 (노드와 동일)
                    continue;
                pts.emplace_back(q.x(), q.y(), q.z(), 1.0);
            }
            return small_gicp::preprocess_points(pts, kSrcLeaf, kNumNeighbors, 1).first;
        };

        // 맵에 정합하고 잔차 지표 계산
        auto evalCloud = [&](const small_gicp::PointCloud &src, const Eigen::Isometry3d &guess) {
            Metrics mm;
            const auto res = small_gicp::align(*target_vox, src, guess, setting);
            mm.converged = res.converged;
            mm.iters = res.iterations;
            mm.inliers = res.num_inliers;
            mm.n_src = src.size();
            mm.err_per_inlier = res.num_inliers ? res.error / res.num_inliers : -1;
            mm.T = res.T_target_source;
            const Eigen::Isometry3d d = init.inverse() * res.T_target_source;
            mm.dtrans = d.translation().norm();
            mm.drot_deg = Eigen::AngleAxisd(d.linear()).angle() * 180.0 / M_PI;

            // 정합 후 맵 잔차: 최근접 맵 점의 법선 방향 거리 (대응 거리 < kMaxCorr만)
            std::vector<double> r;
            r.reserve(src.size());
            for (size_t i = 0; i < src.size(); ++i)
            {
                const Eigen::Vector4d p = res.T_target_source * src.point(i);
                size_t ki;
                double kd;
                if (target_tree->nearest_neighbor_search(p, &ki, &kd) == 0 || kd > kMaxCorr * kMaxCorr)
                    continue;
                r.push_back(std::abs(target->normal(ki).head<3>().dot((p - target->point(ki)).head<3>())));
            }
            mm.inlier_frac = src.size() ? double(r.size()) / src.size() : 0;
            if (!r.empty())
            {
                double sum = 0;
                for (double x : r)
                    sum += x;
                mm.p2pl_mean = sum / r.size();
                std::nth_element(r.begin(), r.begin() + r.size() / 2, r.end());
                mm.p2pl_med = r[r.size() / 2];
            }
            return mm;
        };

        Metrics met[kNumVariants];
        for (int v = 0; v <= 4; ++v)
        {
            if (!run_variant[v])
                continue;
            const Eigen::Matrix<double, 6, 1> xi =
                (v == 1)   ? xi_causal
                : (v == 2) ? Eigen::Matrix<double, 6, 1>(-xi_causal)
                : (v == 3) ? xi_central
                           : xi_twopass;
            met[v] = evalCloud(*makeCloud(v == 0 ? nullptr : &xi), init);
        }

        if (run_variant[7])
            met[7] = evalCloud(*makeCloud(&xi_twopass, 0.5), init);

        // LOAM 방식 반복형: 1차 정합(보정 없음 = V0 결과)에서 시작
        int n_iter = 0;
        bool prev_fallback = false;
        if (run_variant[5] || run_variant[6])
        {
        const auto prev_it = iter_end_pose.find(k - 1);
        prev_fallback = (prev_it == iter_end_pose.end());
        if (prev_fallback)
            ++n_prev_fallback;
        const Eigen::Isometry3d T_prev_end = prev_fallback ? poses[k - 1].T : prev_it->second;
        Eigen::Isometry3d T_it = met[0].T;
        for (int it = 1; it <= kMaxDeskewIter; ++it)
        {
            const Eigen::Matrix<double, 6, 1> xi = se3Log(T_prev_end.inverse() * T_it) / dt_prev;
            const Metrics mm = evalCloud(*makeCloud(&xi), T_it);
            const Eigen::Isometry3d d = T_it.inverse() * mm.T;
            T_it = mm.T;
            n_iter = it;
            if (it == 1)
                met[5] = mm;
            met[6] = mm;
            if (d.translation().norm() < 1e-3 && Eigen::AngleAxisd(d.linear()).angle() < 0.01 * M_PI / 180.0)
                break;
        }
        iter_end_pose[k] = T_it;
        }

        const double yaw_rate = std::abs(xi_central(2)) * 180.0 / M_PI;
        const double ang_rate = xi_central.head<3>().norm() * 180.0 / M_PI;
        const double speed = xi_central.tail<3>().norm();
        out << stamp << "," << dt_prev << "," << yaw_rate << "," << speed << "," << ang_rate;
        for (int v = 0; v < kNumVariants; ++v)
        {
            const Metrics &mm = met[v];
            out << "," << (run_variant[v] ? int(mm.converged) : -1) << "," << mm.iters << "," << mm.inliers << "," << mm.n_src << ","
                << mm.err_per_inlier << "," << mm.p2pl_med << "," << mm.p2pl_mean << "," << mm.inlier_frac
                << "," << mm.dtrans << "," << mm.drot_deg;
        }
        const Eigen::Isometry3d dd = met[0].T.inverse() * met[1].T;
        out << "," << dd.translation().norm() << ","
            << Eigen::AngleAxisd(dd.linear()).angle() * 180.0 / M_PI << "," << n_iter << ","
            << int(prev_fallback);
        // V0 대비 상대 변환 (body frame): 끝 기준(V4), 중간 기준(V7), 그리고 이번 스캔 운동 T_scan·ξ̇
        auto rel = [&](int v) {
            const Eigen::Isometry3d d = met[0].T.inverse() * met[v].T;
            const Eigen::AngleAxisd aa(d.linear());
            return std::make_pair(Eigen::Vector3d(d.translation()), (aa.angle() * aa.axis()).z());
        };
        for (int v : {4, 7})
        {
            const auto r = rel(v);
            out << "," << r.first.x() << "," << r.first.y() << "," << r.first.z() << "," << r.second;
        }
        const Eigen::Matrix<double, 6, 1> mscan = kScanPeriod * xi_twopass;
        out << "," << mscan(3) << "," << mscan(4) << "," << mscan(5) << "," << mscan(2) << "\n";
        if (++n_done % 200 == 0)
        {
            out.flush();
            std::cerr << "frames " << n_done << " (skipped " << n_skip << ")\n";
        }
    }
    std::cerr << "done: frames " << n_done << ", skipped " << n_skip
              << ", iter prev-pose fallback " << n_prev_fallback << "\n";
    return 0;
}
