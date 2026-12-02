#!/usr/bin/env python3
"""近似解の鳥瞰図(3 次元の曲面)を描く。

使い方:
    python3 plot_solution.py <points.dat> <cells.dat> <出力の PDF> [<方位角>]

方位角(度)を省略すると -60 になる。仰角は 30 である。

入力は test_advection_FEM.cpp が書く図のデータである(measure_tables.sh が
<出力先>/<設定の名前>_points.dat と …_cells.dat の名前で残す)。

    points : 1 行が 1 つの標本点で、x, y, u^ の順(空白区切り)
    cells  : 1 行が 1 つの三角形で、points の 0 始まりの行番号 3 つ

(vcp/bfem/graphics.hpp の graphics_output。vcp の行列の出力は 1 行に 1 行ぶんの
成分を空白で区切って書く。)

曲面だけを 300 dpi の画像として PDF に埋め込む(小さな三角形の境目の縞が出ないように
するため)。軸と文字はベクトルのまま残る。

PDF に切り出す範囲は、図(3.2 × 2.8 インチ)の中の固定の矩形(インチ)である。
bbox_inches="tight" は 3 次元の縦軸のラベルを数えず、ラベルが右端で切れるので使わない。

同じ入力からは同じ PDF ができる(作成日時を埋め込まない)。
"""

import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.transforms import Bbox  # noqa: E402


def read_points(path):
    p = np.loadtxt(path, dtype=float, ndmin=2)
    if p.shape[1] != 3:
        raise ValueError(
            "%s: 1 行は x, y, u の 3 列でなければならない(%d 列ある)" % (path, p.shape[1])
        )
    return p


def read_cells(path, npoint):
    c = np.loadtxt(path, dtype=float, ndmin=2)
    if c.shape[1] != 3:
        raise ValueError(
            "%s: 1 行は行番号 3 つでなければならない(%d 列ある)" % (path, c.shape[1])
        )
    t = c.astype(int)
    if not np.array_equal(t, c):
        raise ValueError("%s: 行番号が整数でない" % path)
    if t.min() < 0 or t.max() >= npoint:
        raise ValueError(
            "%s: 行番号が points の範囲 0..%d の外にある" % (path, npoint - 1)
        )
    return t


def main(argv):
    if len(argv) not in (4, 5):
        sys.stderr.write(
            "usage: python3 plot_solution.py <points.dat> <cells.dat> <output.pdf> [<azimuth>]\n"
        )
        return 2
    azim = -60.0
    if len(argv) == 5:
        try:
            azim = float(argv[4])
        except ValueError:
            sys.stderr.write("方位角が数でない: %s\n" % argv[4])
            return 2
    points = read_points(argv[1])
    cells = read_cells(argv[2], points.shape[0])
    x, y, u = points[:, 0], points[:, 1], points[:, 2]

    fig = plt.figure(figsize=(3.2, 2.8))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_trisurf(
        x,
        y,
        cells,
        u,
        cmap="viridis",
        linewidth=0,
        antialiased=False,
        rasterized=True,
    )
    ax.view_init(elev=30, azim=azim)
    ax.set_xticks([0, 0.5, 1])
    ax.set_yticks([0, 0.5, 1])
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$y$")
    ax.set_zlabel(r"$\hat{u}$")
    ax.set_box_aspect(None, zoom=0.85)
    fig.savefig(
        argv[3],
        bbox_inches=Bbox.from_extents(0.25, 0.2, 3.2, 2.6),
        dpi=300,
        metadata={"CreationDate": None},
    )
    plt.close(fig)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
