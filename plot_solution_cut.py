#!/usr/bin/env python3
"""3 次元の近似解を、十角柱を平面 y = c で切った半分の柱(かまぼこ形)の表面に色で描く(付録 B)。

使い方:
    python3 plot_solution_cut.py <points.dat> <cells.dat> <c> <出力の PDF> [<方位角>]

入力は plot_mesh3d.py と同じ図のデータである。c は分割の節点が並ぶ面(十角柱では y = 1/2)とし、
元の境界面(u^ = 0)を y >= c の側に切り取って描き、切り口 y = c には各四面体と平面の交わりを
頂点の値の 1 次補間で色を付けて描く(交わりの多角形を細かい三角形に分けて塗る)。
塗りは 300 dpi の画像として埋め込み、隣り合う三角形の境目に筋が出ないようアンチエイリアスを切る。色の目盛りを右に付ける。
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
    key = np.round(xyz / 1e-12).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    return inv.reshape(-1)


def slice_polygons(xyz, u, tet, yc):
    """各四面体と平面 y = yc の交わり(三角形か四角形)を、頂点の値を 1 次補間して返す。"""
    edges = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    polys, vals = [], []
    for T in tet:
        P = xyz[T]
        U = u[T]
        d = P[:, 1] - yc
        if d.min() > 1e-12 or d.max() < -1e-12:
            continue
        pts, us = [], []
        for a, b in edges:
            da, db = d[a], d[b]
            if abs(da) <= 1e-12 and abs(db) <= 1e-12:
                continue
            if abs(da) <= 1e-12:
                pts.append(P[a]); us.append(U[a])
            elif abs(db) <= 1e-12:
                pts.append(P[b]); us.append(U[b])
            elif da * db < 0:
                s_ = da / (da - db)
                pts.append(P[a] + s_ * (P[b] - P[a])); us.append(U[a] + s_ * (U[b] - U[a]))
        if len(pts) < 3:
            continue
        pts = np.array(pts); us = np.array(us)
        key = np.round(pts / 1e-12).astype(np.int64)
        _, first = np.unique(key, axis=0, return_index=True)
        pts = pts[np.sort(first)]; us = us[np.sort(first)]
        if len(pts) < 3:
            continue
        cx, cz = pts[:, 0].mean(), pts[:, 2].mean()
        order = np.argsort(np.arctan2(pts[:, 2] - cz, pts[:, 0] - cx))
        polys.append(pts[order]); vals.append(us[order])
    return polys, vals


def refine(tri, val, n):
    """三角形を n 分割し、各小三角形と頂点の値の平均(1 次補間)を返す。"""
    out, outv = [], []
    A, B, C = tri
    ua, ub, uc = val
    def pt(i, j):
        k = n - i - j
        return (k * A + i * B + j * C) / n, (k * ua + i * ub + j * uc) / n
    for i in range(n):
        for j in range(n - i):
            p0, v0 = pt(i, j); p1, v1 = pt(i + 1, j); p2, v2 = pt(i, j + 1)
            out.append([p0, p1, p2]); outv.append((v0 + v1 + v2) / 3)
            if i + j < n - 1:
                p3, v3 = pt(i + 1, j + 1)
                out.append([p1, p3, p2]); outv.append((v1 + v3 + v2) / 3)
    return out, outv


def clip_halfspace(poly, yc):
    """多角形を y >= yc の側に切り取る(Sutherland--Hodgman)。"""
    res = []
    n = len(poly)
    for i in range(n):
        P, Q = poly[i], poly[(i + 1) % n]
        dp, dq = P[1] - yc, Q[1] - yc
        if dp >= -1e-12:
            res.append(P)
        if (dp >= -1e-12) != (dq >= -1e-12):
            s_ = dp / (dp - dq)
            res.append(P + s_ * (Q - P))
    return res


def main(argv):
    if len(argv) not in (5, 6):
        sys.stderr.write("usage: python3 plot_solution_cut.py <points.dat> <cells.dat> <c> <output.pdf> [<azimuth>]\n")
        return 2
    yc = float(argv[3])
    azim = float(argv[5]) if len(argv) == 6 else -60.0
    p, t = read_data(argv[1], argv[2])
    vid = merge_vertices(p[:, :3])
    nv = vid.max() + 1
    xyz = np.zeros((nv, 3))
    u = np.zeros(nv)
    xyz[vid] = p[:, :3]
    u[vid] = p[:, 3]
    tet = vid[t]
    cmap = plt.get_cmap("viridis")
    norm = matplotlib.colors.Normalize(vmin=0.0, vmax=float(u.max()))

    # 外側の境界面(u^ = 0)を y >= yc の側に切り取る
    faces = np.concatenate([tet[:, [0, 1, 2]], tet[:, [0, 1, 3]], tet[:, [0, 2, 3]], tet[:, [1, 2, 3]]])
    key = np.sort(faces, axis=1)
    _, idx, cnt = np.unique(key, axis=0, return_index=True, return_counts=True)
    outer = []
    for f in faces[idx[cnt == 1]]:
        q = clip_halfspace(list(xyz[f]), yc)
        if len(q) >= 3:
            outer.append(np.array(q))
    # 切り口 y = yc
    polys, vals = slice_polygons(xyz, u, tet, yc)
    cut, cutv = [], []
    for P, U in zip(polys, vals):
        for k in range(1, len(P) - 1):
            tri = np.array([P[0], P[k], P[k + 1]])
            tv = np.array([U[0], U[k], U[k + 1]])
            a, b = refine(tri, tv, 6)
            cut += a; cutv += b

    fig = plt.figure(figsize=(3.6, 2.8))
    ax = fig.add_subplot(111, projection="3d")
    ax.add_collection3d(Poly3DCollection(outer, facecolors=cmap(norm(0.0)), edgecolor="none", linewidth=0, antialiased=False, rasterized=True))
    ax.add_collection3d(Poly3DCollection(cut, facecolors=cmap(norm(np.array(cutv))), edgecolor="none", linewidth=0, antialiased=False, rasterized=True))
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
    sm = matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, ax=ax, shrink=0.6, pad=0.12)
    cb.set_label(r"$\hat{u}$")
    fig.savefig(argv[4], bbox_inches=Bbox.from_extents(0.2, 0.15, 3.55, 2.7), dpi=300, metadata={"CreationDate": None})
    plt.close(fig)
    print("y = %g: cut polygons = %d, outer pieces = %d, max u on cut = %.6g" % (yc, len(polys), len(outer), max(max(v) for v in vals)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
