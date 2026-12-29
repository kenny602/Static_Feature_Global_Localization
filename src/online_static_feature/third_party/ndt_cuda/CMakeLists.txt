# GPU NDT. 시스템 Eigen(3.3.7)로 빌드하면 실행 중 GPU 메모리 오류로 죽으므로,
# fast_gicp가 지정한 버전(eigen/)만 쓰고 바깥의 include/옵션은 물려받지 않는다.
set_property(DIRECTORY PROPERTY INCLUDE_DIRECTORIES "")
set_property(DIRECTORY PROPERTY COMPILE_OPTIONS "")
set_property(DIRECTORY PROPERTY COMPILE_DEFINITIONS "")

add_library(ndt_cuda_matcher SHARED
  src/ndt_cuda_matcher.cu
  src/ndt_cuda.cu
  src/gaussian_voxelmap.cu
  src/find_voxel_correspondences.cu
  src/covariance_regularization.cu
  src/ndt_compute_derivatives.cu
)
target_include_directories(ndt_cuda_matcher PRIVATE include eigen)
target_compile_options(ndt_cuda_matcher PRIVATE
  -O3 -std=c++14 -w --expt-relaxed-constexpr --expt-extended-lambda -Xcompiler=-fvisibility=hidden)
# 두 Eigen 버전의 같은 이름 함수가 실행 중에 섞이지 않게 한다.
target_link_options(ndt_cuda_matcher PRIVATE -Wl,-Bsymbolic -Wl,--exclude-libs,ALL)
