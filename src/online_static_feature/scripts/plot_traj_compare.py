#!/usr/bin/env python3
"""TUM 궤적 2개를 논문용 그림으로 그린다.

    plot_traj_compare.py <raw.tum> <static.tum> <출력.png> [눈금간격] [--flloc <fast_lio_loc.tum>] [--hdl <hdl_loc.tum>]

x/y 범위를 같은 크기로 맞추고(1:1 축척) 지정 간격으로 눈금을 놓는다.
raw = 빨강, 제안(static) = 초록, 비교 방법(선택): FAST-LIO-LOC = 파랑, HDL-Loc = 노랑. 범례 없음.
겹치는 순서(아래→위): 빨강, 노랑, 파랑, 초록.
환경변수 STYLE=solid(기본)|widths|dashes 로 겹친 선 구분 방식을 고른다(코드 주석 참고).
"""
import sys, os
import numpy as np

# 인자를 안 주면 쓰는 기본값. 여기만 고치면 터미널에서 인자 없이 실행할 수 있다.
OUT_ROOT = "/home/rain/MAV_journal_ws/output/map_localizer/ETRI_노은역/forICRA/250919_bag/Deskew_No"
DEFAULT_RAW    = f"{OUT_ROOT}/raw_point/map_localizer_1attempt.tum"
DEFAULT_STATIC = f"{OUT_ROOT}/static_point/map_localizer_1attempt.tum"
DEFAULT_OUT    = f"{OUT_ROOT}/traj_compare.png"
DEFAULT_STEP   = 50.0                      # 눈금 간격 [m]
# 배경 지도(BEV). 지면을 빼고 벽면만 남긴 XY 투영 격자를 미리 만들어 둔 npy.
# 없으면 배경 없이 궤적만 그린다.  make_map_bev.py 로 생성한다.
# DEFAULT_BEV    = f"{OUT_ROOT}/trajectory_plot/map_bev.npy"
DEFAULT_BEV    = "/home/rain/online_static_feature_ws/output/map_localizer/ETRI_LAS_ICRA/trajectory_plot_250813Bag/map_bev.npy"
BEV_RES        = 0.4                       # 배경 격자 해상도 [m]
# 그림 범위 고정 (맵 좌표 중심 x, 중심 y, 반폭 [m]). None 이면 궤적 범위에 맞춰 자동.
# 고정하면 경로가 달라도 배경 지도의 범위·축척이 모든 그림에서 같다.
# (350, 250, 132.5) = online_static_feature_ws ETRI_LAS_ICRA/trajectory_plot/traj_compare.png 와 같은 범위.
# 환경변수 VIEW="cx,cy,half" 로 덮어쓸 수 있다(VIEW=auto 면 자동).
DEFAULT_VIEW   = (350.0, 250.0, 132.5)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

def load(p):
    a = np.loadtxt(p)
    return a[:, 1], a[:, 2]          # tx, ty

def main():
    a = sys.argv[1:]
    # 선택 인자: --flloc <tum>, --hdl <tum>  (위치 인자 앞뒤 어디에 와도 된다)
    extra = {}
    for flag in ("--flloc", "--hdl"):
        if flag in a:
            i = a.index(flag)
            extra[flag] = a[i + 1]
            del a[i:i + 2]
    raw_p = a[0] if len(a) > 0 else DEFAULT_RAW
    sta_p = a[1] if len(a) > 1 else DEFAULT_STATIC
    out   = a[2] if len(a) > 2 else DEFAULT_OUT
    step  = float(a[3]) if len(a) > 3 else DEFAULT_STEP
    for f in (raw_p, sta_p, *extra.values()):
        if not os.path.exists(f):
            sys.exit(f"입력 tum 이 없다: {f}")

    rx, ry = load(raw_p)
    sx, sy = load(sta_p)
    # 비교 방법 궤적: (x, y, 색, zorder)   빨강(2) < 노랑(2.3) < 파랑(2.6) < 초록(3)
    styles = {"--flloc": ("#0000ff", 2.6), "--hdl": ("#f2c100", 2.3)}
    others = [(*load(f), *styles[k]) for k, f in extra.items()]
    allx = np.concatenate([rx, sx] + [o[0] for o in others])
    ally = np.concatenate([ry, sy] + [o[1] for o in others])

    view = os.environ.get("VIEW")
    view = (None if view == "auto" else tuple(float(v) for v in view.split(","))) if view else DEFAULT_VIEW
    if view:
        cx, cy, half = view
    else:
        # x/y 를 같은 크기 범위로. 데이터 중심에서 step 배수로 확장한다.
        x0, x1 = allx.min(), allx.max()
        y0, y1 = ally.min(), ally.max()
        span = max(x1 - x0, y1 - y0)
        span = np.ceil(span / step) * step            # step 배수로 올림
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        # 눈금이 step 배수 위치에 오도록 중심도 정렬
        cx = np.round(cx / step) * step
        cy = np.round(cy / step) * step
        half = span / 2 + step * 0.15                 # 궤적이 테두리에 닿지 않게 여유
    out_of_view = max(np.abs(allx - cx).max(), np.abs(ally - cy).max())
    if out_of_view > half:
        print(f"  경고: 궤적이 고정 범위(±{half:.1f} m) 밖으로 {out_of_view - half:.1f} m 나간다")

    # 맵 좌표(UTM 기반 절대값) 대신 궤적 중심을 원점으로 옮긴다.
    # 눈금이 -50 / 0 / 50 ... 으로 읽혀 그림에서 거리 파악이 쉽다.
    rx, ry = rx - cx, ry - cy
    sx, sy = sx - cx, sy - cy
    others = [(ox - cx, oy - cy, c, z) for ox, oy, c, z in others]

    fig, ax = plt.subplots(figsize=(6.2, 6.2))

    # ── 배경: 지도 BEV ─────────────────────────────────────────────
    # 지면을 z 로 걸러낸 벽면 점들을 XY 로 투영해 2D 히스토그램으로 깐다.
    # 점을 그대로 scatter 하면 7천만 개라 렌더링이 불가능하다.
    bev = os.environ.get("BEV", DEFAULT_BEV)
    if os.path.exists(bev):
        P = np.load(bev)
        P = P[(np.abs(P[:, 0] - cx) < half) & (np.abs(P[:, 1] - cy) < half)]
        nb = int(2 * half / BEV_RES)
        H, xe, ye = np.histogram2d(P[:, 0] - cx, P[:, 1] - cy, bins=nb,
                                   range=[[-half, half], [-half, half]])
        # 점 밀도가 수십~수천으로 편차가 커서 로그 후 상위분위로 정규화한다.
        H = np.log1p(H.T)
        vmax = np.percentile(H[H > 0], 99) if (H > 0).any() else 1.0
        ax.imshow(H, origin="lower", extent=[-half, half, -half, half],
                  cmap="Greys", vmin=0, vmax=vmax, alpha=0.60,
                  interpolation="nearest", zorder=1)
        print(f"  배경 지도 {len(P):,}점 -> {nb}x{nb} 격자 @{BEV_RES} m")
    # 궤적 층: 빨강 raw(2) < 노랑 HDL-Loc(2.3) < 파랑 FAST-LIO-LOC(2.6) < 초록 제안(3), 아래→위
    layers = sorted([(rx, ry, "#ff0000", 2.0)] + others + [(sx, sy, "#00ff00", 3.0)], key=lambda l: l[3])
    # 겹친 선 구분 방식 (환경변수 STYLE)
    #   solid  : 모두 같은 굵기 실선(기본, 예전 그림과 같음)
    #   widths : 아래일수록 굵게 → 겹친 곳에서 아래 선이 위 선의 테두리처럼 보인다
    #   dashes : 방법마다 고정 무늬 → 빈틈으로 아래 선이 보인다
    #            빨강 실선, 노랑 실선, 파랑 배경 grid(":" lw 0.6 → 0.6 pt 점, 1.0 pt 간격)와 같은 길이의 촘촘한 점선,
    #            초록 듬성한 점선.  무늬 수치는 선 굵기(1.4)를 곱한 길이가 된다(matplotlib lines.scale_dashes).
    style = os.environ.get("STYLE", "solid")
    n = len(layers)
    dash = {2.0: "-", 2.3: "-", 2.6: (0, (2.3, 0.7)), 3.0: (0, (3.0, 2.0))}   # zorder → 무늬
    for k, (x, y, c, z) in enumerate(layers):            # k = 0 이 맨 아래
        lw, ls = 1.2, "-"
        if style == "widths":
            lw = 0.8 + 1.0 * (n - 1 - k)
        elif style == "dashes":
            lw = 1.4
            ls = dash[z]
        ax.plot(x, y, color=c, lw=lw, ls=ls, zorder=z, solid_capstyle="butt", dash_capstyle="butt")

    ax.set_xlim(-half, half)
    ax.set_ylim(-half, half)
    ax.set_aspect("equal", adjustable="box")
    ax.xaxis.set_major_locator(MultipleLocator(step))
    ax.yaxis.set_major_locator(MultipleLocator(step))
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
    ax.grid(True, ls=":", lw=0.6, color="0.75")
    ax.tick_params(direction="in", top=True, right=True)
    for s in ax.spines.values():
        s.set_linewidth(0.9)

    fig.tight_layout()
    for ext in ("png", "pdf"):                    # pdf 는 논문 삽입용 벡터
        f = os.path.splitext(out)[0] + "." + ext
        fig.savefig(f, dpi=300, bbox_inches="tight")
        print("저장:", f)
    print(f"  중심 (맵좌표) = ({cx:.0f}, {cy:.0f}) -> 그림에서는 (0, 0)")
    print(f"  범위 ±{half:.0f} m (동일 span {2*half:.0f} m, 눈금 {step:.0f} m)")

main()
