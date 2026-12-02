#!/usr/bin/env python3
"""数値実験で使った三角形分割を描く(要素の辺を細い黒線で、塗りなし)。

使い方:
    python3 plot_mesh.py <points.dat> <cells.dat> <出力の PDF>

入力は plot_solution.py と同じ図のデータである。

    points : 1 行が 1 つの標本点で、x, y, u^ の順(空白区切り)
    cells  : 1 行が 1 つの三角形で、points の 0 始まりの行番号 3 つ

図のデータは要素を分け方の数 d で細かく分けて出力されていることがある
(ADV_GRAPHICS_DIV)。vcp/bfem/graphics.hpp の graphics_output では、1 つの要素は
(d+1)(d+2)/2 個の点と d^2 個の三角形の連続した塊である。塊の中の点は
index_map<2>(d) の並び(alpha_0 の降順、同じなら alpha_1 の降順)なので、
塊の先頭を s として、s、s + d(d+1)/2、s + (d+1)(d+2)/2 - 1 の点が要素の
3 頂点(重心座標 (d,0,0)、(0,d,0)、(0,0,d))になる。スクリプトはこれで元の
要素に戻して描く。

d は 1..32 のうち、点の数が (d+1)(d+2)/2 の倍数、三角形の数が d^2 の倍数で、
両者の商(要素の数)が等しい最小のものとする。見つからないとき、または三角形が
自分の塊の外の点を指すときは終了コード 2 で止まる。

標準出力に "d = <d>, elements = <要素の数>" を 1 行書く。

同じ入力からは同じ PDF ができる(作成日時を埋め込まない)。
"""

import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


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


def find_div(npoint, ncell):
    for d in range(1, 33):
        npt = (d + 1) * (d + 2) // 2
        nc1 = d * d
        if npoint % npt == 0 and ncell % nc1 == 0 and npoint // npt == ncell // nc1:
            return d
    return None


def main(argv):
    if len(argv) != 4:
        sys.stderr.write(
            "usage: python3 plot_mesh.py <points.dat> <cells.dat> <output.pdf>\n"
        )
        return 2
    points = read_points(argv[1])
    cells = read_cells(argv[2], points.shape[0])

    npoint, ncell = points.shape[0], cells.shape[0]
    d = find_div(npoint, ncell)
    if d is None:
        sys.stderr.write(
            "分け方の数 d (1..32) が決まらない(点 %d 個、三角形 %d 個)\n" % (npoint, ncell)
        )
        return 2
    npt = (d + 1) * (d + 2) // 2
    nc1 = d * d
    nelem = npoint // npt

    # 三角形の行 e d^2 .. (e+1) d^2 - 1 は、点の行 e npt .. (e+1) npt - 1 だけを指す
    owner = cells.reshape(nelem, nc1 * 3) // npt
    bad = np.nonzero(np.any(owner != np.arange(nelem)[:, None], axis=1))[0]
    if bad.size > 0:
        sys.stderr.write(
            "要素 %d の三角形が自分の塊の外の点を指す(該当 %d 要素)\n"
            % (int(bad[0]), int(bad.size))
        )
        return 2

    s = np.arange(nelem) * npt
    tri = np.stack([s, s + d * (d + 1) // 2, s + npt - 1], axis=1)
    x, y = points[:, 0], points[:, 1]

    fig = plt.figure(figsize=(2.6, 2.6))
    ax = fig.add_subplot(111)
    ax.triplot(x, y, tri, color="k", linewidth=0.3)
    ax.set_aspect("equal")
    ax.set_xticks([0, 0.5, 1])
    ax.set_yticks([0, 0.5, 1])
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$y$")
    fig.savefig(argv[3], bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)

    print("d = %d, elements = %d" % (d, nelem))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
