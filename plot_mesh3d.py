#!/usr/bin/env python3
"""3 次元の数値実験で使った四面体分割の境界面を描く(付録 B の十角柱)。

使い方:
    python3 plot_mesh3d.py <points.dat> <cells.dat> <出力の PDF> [<方位角>]

入力は test_advection_FEM.cpp が 3 次元の計算で書く図のデータである。

    points : 1 行が 1 つの標本点で、x, y, z, u^ の順(空白区切り)
    cells  : 1 行が 1 つの四面体で、points の 0 始まりの行番号 4 つ

points は四面体ごとに頂点を書くので、同じ頂点が何度も出る。座標で同じ頂点をまとめ、
1 つの四面体にしか属さない面(境界面)だけを、薄い灰色の面と細い黒線で描く。

方位角(度)を省略すると -60 になる。仰角は 25 である。
同じ入力からは同じ PDF ができる(作成日時を埋め込まない)。
"""

import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.transforms import Bbox  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402


def read_data(ppath, cpath):
    p = np.loadtxt(ppath, dtype=float, ndmin=2)
    if p.shape[1] != 4:
        raise ValueError("%s: 1 行は x, y, z, u の 4 列でなければならない(%d 列ある)" % (ppath, p.shape[1]))
    c = np.loadtxt(cpath, dtype=float, ndmin=2)
    if c.shape[1] != 4:
        raise ValueError("%s: 1 行は行番号 4 つでなければならない(%d 列ある)" % (cpath, c.shape[1]))
    t = c.astype(int)
    if not np.array_equal(t, c) or t.min() < 0 or t.max() >= p.shape[0]:
        raise ValueError("%s: 行番号が不正" % cpath)
    return p, t


def merge_vertices(xyz):
    """座標が同じ点を同じ番号にまとめる(座標は有理数の分割なので 1e-12 で丸めて比べる)。"""
    key = np.round(xyz / 1e-12).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    return inv.reshape(-1)


def boundary_faces(tet):
    faces = np.concatenate([tet[:, [0, 1, 2]], tet[:, [0, 1, 3]], tet[:, [0, 2, 3]], tet[:, [1, 2, 3]]])
    key = np.sort(faces, axis=1)
    _, idx, cnt = np.unique(key, axis=0, return_index=True, return_counts=True)
    return faces[idx[cnt == 1]]


def main(argv):
    if len(argv) not in (4, 5):
        sys.stderr.write("usage: python3 plot_mesh3d.py <points.dat> <cells.dat> <output.pdf> [<azimuth>]\n")
        return 2
    azim = float(argv[4]) if len(argv) == 5 else -60.0
    p, t = read_data(argv[1], argv[2])
    vid = merge_vertices(p[:, :3])
    tet = vid[t]
    bf = boundary_faces(tet)
    xyz = np.zeros((vid.max() + 1, 3))
    xyz[vid] = p[:, :3]

    fig = plt.figure(figsize=(3.2, 2.8))
    ax = fig.add_subplot(111, projection="3d")
    poly = Poly3DCollection(xyz[bf], facecolor=(0.9, 0.9, 0.9), edgecolor="k", linewidth=0.2)
    ax.add_collection3d(poly)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_zlim(0, 1)
    ax.set_xticks([0, 0.5, 1])
    ax.set_yticks([0, 0.5, 1])
    ax.set_zticks([0, 0.5, 1])
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$y$")
    ax.set_zlabel(r"$z$")
    ax.view_init(elev=25, azim=azim)
    ax.set_box_aspect((1, 1, 1), zoom=0.8)
    fig.savefig(argv[3], bbox_inches=Bbox.from_extents(0.2, 0.15, 3.15, 2.7), metadata={"CreationDate": None})
    plt.close(fig)
    print("vertices = %d, tetrahedra = %d, boundary faces = %d" % (vid.max() + 1, t.shape[0], bf.shape[0]))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
