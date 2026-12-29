# ndt_omp (필요한 파일만 동봉)

- 출처: https://github.com/koide3/ndt_omp, 커밋 5495fd9 (HDL-Loc 비교 실험에 쓴 것과 같은 버전)
- 라이선스: BSD 2-Clause (`LICENSE`)
- NDT 부분만 가져왔다. GICP는 쓰지 않아 뺐다.
- 수정한 곳: `voxel_grid_covariance_omp.h`의 `Map`을 `std::map`에서 `std::unordered_map`으로 바꿨다(칸 조회를 해시로). 24개 스캔에서 정합 결과는 원본과 같았다.
