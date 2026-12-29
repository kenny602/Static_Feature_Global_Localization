# ndt_cuda (필요한 파일만 동봉)

- 출처: https://github.com/SMRT-AIST/fast_gicp, 커밋 0e7ec1441c99f7be453db2ea216d5de029387417, BSD 3-Clause (`LICENSE`)
- `eigen/`: fast_gicp가 지정한 Eigen 커밋 1fd5ce1002a6f30e1169b529b291216a18be2f7e의 헤더 (MPL2 등, `eigen/COPYING.*`)
- NDT에 필요한 GPU 파일만 가져왔고, `src/ndt_cuda_matcher.cu`는 새로 쓴 연결 코드다.

원본에서 수정한 곳
- `gaussian_voxelmap.cu`
  - 점이 등록되지 않은 칸(번호 -1)에 값을 쓰던 것을 막는 검사 추가
  - 칸의 평균/공분산을 지도 원점이 아니라 칸 모서리 기준으로 누적 (float32에서 지도 좌표가 수백 m면 공분산 오차가 벽 두께만큼 커질 수 있음)
- `ndt_compute_derivatives.cu`: 회전 미분을 지도 원점이 아니라 센서 위치 기준으로 계산하고, `ndt_cuda_matcher.cu`에서 double로 되돌림
