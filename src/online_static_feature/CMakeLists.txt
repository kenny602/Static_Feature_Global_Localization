cmake_minimum_required(VERSION 3.0.2)
project(online_static_feature)

add_compile_options(-std=c++17 -O3)

find_package(catkin REQUIRED COMPONENTS
  geometry_msgs
  message_filters
  pcl_conversions
  pcl_ros
  roscpp
  rosbag
  nav_msgs
  sensor_msgs
  std_msgs
  tf2_ros
  visualization_msgs
)

find_package(Eigen3 REQUIRED)
find_package(PCL REQUIRED COMPONENTS common filters io registration)
find_package(OpenMP)

# 워크스페이스 안에 최소 세트를 동봉했다(third_party/small_gicp, MIT).
# clone 한 번으로 빌드가 되도록 기본값을 in-tree 경로로 둔다.
# 외부 체크아웃을 쓰려면 -DSMALL_GICP_ROOT=... 로 덮어쓴다.
set(SMALL_GICP_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/third_party/small_gicp" CACHE PATH
  "Path to the small_gicp source tree")
set(SMALL_GICP_INCLUDE_DIR "${SMALL_GICP_ROOT}/include")
# 지도 정합 NDT(matcher_type=ndt)용 멀티스레드 NDT. third_party/ndt_omp, BSD-2.
set(NDT_OMP_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ndt_omp")
# GPU NDT(matcher_type=ndt_cuda). CUDA가 없는 PC에서는 자동으로 빠지고 나머지는 그대로 빌드된다.
if(NOT CMAKE_CUDA_COMPILER AND EXISTS /usr/local/cuda/bin/nvcc)
  set(CMAKE_CUDA_COMPILER /usr/local/cuda/bin/nvcc CACHE FILEPATH "CUDA compiler")
endif()
include(CheckLanguage)
check_language(CUDA)
if(CMAKE_CUDA_COMPILER)
  set(NDT_CUDA_DEFAULT ON)
else()
  set(NDT_CUDA_DEFAULT OFF)
endif()
option(BUILD_NDT_CUDA "Build the GPU NDT matcher" ${NDT_CUDA_DEFAULT})
if(BUILD_NDT_CUDA)
  enable_language(CUDA)
  add_subdirectory(third_party/ndt_cuda)
endif()

catkin_package(
  INCLUDE_DIRS include
  CATKIN_DEPENDS geometry_msgs message_filters nav_msgs pcl_conversions pcl_ros roscpp sensor_msgs std_msgs tf2_ros visualization_msgs
)

include_directories(
  include/online_static_feature
  ${SMALL_GICP_INCLUDE_DIR}
  ${NDT_OMP_ROOT}/include
  ${catkin_INCLUDE_DIRS}
  ${EIGEN3_INCLUDE_DIRS}
  ${PCL_INCLUDE_DIRS}
)

add_definitions(${PCL_DEFINITIONS})

add_executable(online_static_feature_node
  src/online_static_feature_node.cpp
  src/voxel_map.cpp
  src/pillar_pca.cpp
)

target_link_libraries(online_static_feature_node
  ${catkin_LIBRARIES}
  ${PCL_LIBRARIES}
  # classifyAllPillars의 pillar 루프 병렬화에 필요.
  # 이게 없으면 #pragma omp가 조용히 무시되어 직렬로 빌드된다.
  $<$<BOOL:${OpenMP_CXX_FOUND}>:OpenMP::OpenMP_CXX>
)

add_executable(scan_matching_accumulator_node
  src/scan_matching_accumulator_node.cpp
  ${SMALL_GICP_ROOT}/src/small_gicp/registration/registration.cpp
  ${SMALL_GICP_ROOT}/src/small_gicp/registration/registration_helper.cpp
)

target_link_libraries(scan_matching_accumulator_node
  ${catkin_LIBRARIES}
  ${PCL_LIBRARIES}
  $<$<BOOL:${OpenMP_CXX_FOUND}>:OpenMP::OpenMP_CXX>
)

add_executable(map_localizer_node
  src/map_localizer_node.cpp
  ${NDT_OMP_ROOT}/src/pclomp/ndt_omp.cpp
  ${NDT_OMP_ROOT}/src/pclomp/voxel_grid_covariance_omp.cpp
  ${SMALL_GICP_ROOT}/src/small_gicp/registration/registration.cpp
  ${SMALL_GICP_ROOT}/src/small_gicp/registration/registration_helper.cpp
)

target_link_libraries(map_localizer_node
  ${catkin_LIBRARIES}
  ${PCL_LIBRARIES}
  $<$<BOOL:${OpenMP_CXX_FOUND}>:OpenMP::OpenMP_CXX>
)
if(BUILD_NDT_CUDA)
  target_link_libraries(map_localizer_node ndt_cuda_matcher)
  target_compile_definitions(map_localizer_node PRIVATE USE_NDT_CUDA)
  install(TARGETS ndt_cuda_matcher LIBRARY DESTINATION ${CATKIN_PACKAGE_LIB_DESTINATION})
endif()

add_executable(pcd_window_feature_batch_node
  src/pcd_window_feature_batch_node.cpp
  src/voxel_map.cpp
  src/pillar_pca.cpp
)

target_link_libraries(pcd_window_feature_batch_node
  ${catkin_LIBRARIES}
  ${PCL_LIBRARIES}
  # pillar_pca.cpp를 공유하므로 동일하게 필요하다.
  $<$<BOOL:${OpenMP_CXX_FOUND}>:OpenMP::OpenMP_CXX>
)

# 오프라인 deskew 평가 도구 (scan-to-map, 노드 아님)
add_executable(deskew_map_eval
  tools/deskew_map_eval.cpp
  ${SMALL_GICP_ROOT}/src/small_gicp/registration/registration.cpp
  ${SMALL_GICP_ROOT}/src/small_gicp/registration/registration_helper.cpp
)
target_link_libraries(deskew_map_eval
  ${catkin_LIBRARIES}
  $<$<BOOL:${OpenMP_CXX_FOUND}>:OpenMP::OpenMP_CXX>
)

install(TARGETS
  online_static_feature_node
  scan_matching_accumulator_node
  map_localizer_node
  pcd_window_feature_batch_node
  RUNTIME DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(DIRECTORY launch config
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)
