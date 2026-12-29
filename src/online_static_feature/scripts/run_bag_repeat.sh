#!/usr/bin/env bash
# ICRA 반복 실험: 한 bag 으로 static N회 + accumulated N회.
#
#   run_bag_repeat.sh [반복횟수] [static|accumulated|both] [bag경로]
#
#   예: run_bag_repeat.sh 5 both ~/data/ETRI_노은역/bag/my_camera_bag_20250919_ros1.bag
#
# 설정은 전부 map_localizer.launch / localization.yaml 기본값을 따른다. yaml 은 건드리지 않는다.
#   - 맵      : source_mode 로 자동 선택 (localization.yaml 의 raw_map_* / feature_map_*)
#   - 결과폴더: map_localizer.launch 의 output_root (+ raw_point | static_point)
#               다른 곳에 쓰려면 OUT_ROOT=/경로 를 앞에 붙인다.
#   - 그 밖의 launch 인자는 EXTRA_ARGS="deskew:=true deskew_mode:=cv" 처럼 넘긴다.
#   - 초기 pose: bag 파일 이름으로 localization.yaml 의 init_poses 에서 자동 선택
#
# 각 회차 결과 파일에는 _Nattempt 접미사를 붙여 보존한다.
set -u

N=${1:-5}
PHASES=${2:-both}
BAG=${3:-/home/rain/data/ETRI_노은역/bag/my_camera_bag_20250919_ros1.bag}
OUT_ROOT=${OUT_ROOT:-}          # 비우면 launch 의 output_root 기본값
DRAIN=${DRAIN:-40}              # bag 종료 후 남은 프레임 처리 대기 [s]
WS=/home/rain/MAV_journal_ws

source /opt/ros/noetic/setup.bash
source "$WS/devel/setup.bash"

[ -f "$BAG" ] || { echo "bag 이 없다: $BAG"; exit 1; }
case "$PHASES" in both|static|accumulated) ;; *) echo "모드는 static|accumulated|both"; exit 1;; esac

LAUNCH_ARGS=(bag:="$BAG")
[ -n "$OUT_ROOT" ] && LAUNCH_ARGS+=(output_root:="$OUT_ROOT")
# shellcheck disable=SC2206
[ -n "${EXTRA_ARGS:-}" ] && LAUNCH_ARGS+=($EXTRA_ARGS)

cleanup() {
    [ -n "${BAG_PID:-}" ] && kill -INT "$BAG_PID" 2>/dev/null
    [ -n "${LOC_PID:-}" ] && kill -INT "$LOC_PID" 2>/dev/null
    wait 2>/dev/null; exit 130
}
trap cleanup INT TERM

# launch 가 실제로 쓸 결과 폴더 (= log_csv_path 의 디렉터리)
out_dir_of() {
    roslaunch --dump-params online_static_feature map_localizer.launch \
        source_mode:="$1" "${LAUNCH_ARGS[@]}" 2>/dev/null |
    python3 -c "import sys,yaml,os; print(os.path.dirname(yaml.safe_load(sys.stdin)['/map_localizer/log_csv_path']))"
}

run_one() {           # $1=source_mode  $2=회차
    local MODE=$1 I=$2 OUT
    OUT=$(out_dir_of "$MODE") || { echo "  !! launch 파라미터 해석 실패"; return 1; }
    [ -n "$OUT" ] || { echo "  !! 결과 폴더를 알 수 없다"; return 1; }
    mkdir -p "$OUT"
    local LOG="$OUT/roslaunch_${I}attempt.log"; : > "$LOG"
    local CSV="$OUT/map_localizer.csv"
    rm -f "$CSV"
    echo "  [${MODE} ${I}/${N}] 시작 $(date +%H:%M:%S)  -> $OUT"

    PYTHONUNBUFFERED=1 ROSCONSOLE_STDOUT_LINE_BUFFERED=1 stdbuf -oL -eL \
    roslaunch online_static_feature map_localizer.launch \
        source_mode:="$MODE" "${LAUNCH_ARGS[@]}" > "$LOG" 2>&1 &
    LOC_PID=$!

    # 맵 로드 완료까지 대기 (이 전에 bag 을 틀면 앞부분을 놓친다)
    local READY=0
    for _ in $(seq 1 900); do
        # initLog() 가 만드는 CSV 존재 = loadMap+initMatcher 완료.
        [ -e "$CSV" ] && { READY=1; break; }
        grep -qE "map cloud is empty|failed to load|FATAL|process has died" "$LOG" 2>/dev/null && {
            echo "  !! 기동 실패"; tail -15 "$LOG"; kill -INT "$LOC_PID" 2>/dev/null; wait "$LOC_PID" 2>/dev/null; LOC_PID=; return 1; }
        kill -0 "$LOC_PID" 2>/dev/null || { echo "  !! 노드 사망"; tail -15 "$LOG"; LOC_PID=; return 1; }
        sleep 2
    done
    [ "$READY" = 1 ] || { echo "  !! 맵 로딩 시간초과"; kill -INT "$LOC_PID" 2>/dev/null; wait "$LOC_PID" 2>/dev/null; LOC_PID=; return 1; }
    sleep 2; grep -oE "(map|bag)=.*" "$LOG" 2>/dev/null | head -2 | sed 's/^/     /'

    # bag 의 /tf(odom->base->map)는 localizer 의 map->odom 과 루프를 만들어 RViz 에서 깨진다 → 리맵
    rosbag play "$BAG" /tf:=/tf_bag > "$OUT/rosbag_${I}attempt.log" 2>&1 &
    BAG_PID=$!
    wait "$BAG_PID"; BAG_PID=
    echo "     bag 재생 완료, 잔여 프레임 ${DRAIN}s 대기"
    sleep "$DRAIN"

    kill -INT "$LOC_PID" 2>/dev/null      # SIGINT 여야 destructor 가 PCD/summary 를 저장한다
    wait "$LOC_PID" 2>/dev/null; LOC_PID=
    sleep 3

    # 회차별 이름으로 보존
    local f
    for f in map_localizer.csv map_localizer.pcd map_localizer_summary.txt \
             accumulator_latency.csv feature_latency.csv; do
        [ -f "$OUT/$f" ] && mv "$OUT/$f" "$OUT/${f%.*}_${I}attempt.${f##*.}"
    done

    local rows=0
    [ -f "$OUT/map_localizer_${I}attempt.csv" ] && rows=$(( $(wc -l < "$OUT/map_localizer_${I}attempt.csv") - 1 ))
    echo "  [${MODE} ${I}/${N}] 완료 $(date +%H:%M:%S)  프레임 ${rows}"
}

echo "bag: $BAG"
echo "launch 인자: ${LAUNCH_ARGS[*]}"
if [ "$PHASES" = "both" ] || [ "$PHASES" = "static" ]; then
    echo "=== PHASE 1: static (feature map) ==="
    for i in $(seq 1 "$N"); do run_one static "$i" || echo "  회차 $i 실패, 계속"; done
fi
if [ "$PHASES" = "both" ] || [ "$PHASES" = "accumulated" ]; then
    echo "=== PHASE 2: accumulated (raw map) ==="
    for i in $(seq 1 "$N"); do run_one accumulated "$i" || echo "  회차 $i 실패, 계속"; done
fi
echo "=== 전체 완료 $(date +%H:%M:%S) ==="
