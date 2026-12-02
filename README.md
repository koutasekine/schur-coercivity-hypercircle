# schur-coercivity-hypercircle

Programs and computational results for the paper

> Kouta Sekine,
> *Verifying the bijectivity of linearized elliptic operators using Schur complement coercivity and the hypercircle method*
> (in Japanese).

The program `test_advection_FEM.cpp` verifies, with interval arithmetic, the bijectivity of the linearized operator
of the semilinear elliptic problem with an advection term

    -Δu = b·∇u + g(u) in Ω,   u = 0 on ∂Ω,

and the existence of a weak solution near a finite element approximation û,
for the domains used in the paper (square, L-shaped domain, and decagonal prism).

## Contents

| Path | Description |
|---|---|
| `test_advection_FEM.cpp` | The verification program (the exact source that produced the logs in `results/`; its md5 is recorded in each log). |
| `measure_tables.sh` | Builds the program once and runs the settings one by one; writes the logs, the figure data and `tables.txt`. |
| `extract_tables.py` | Extracts the table values (4 significant digits, rounded outward) from the logs. |
| `plot_mesh.py`, `plot_solution.py` | Figures of the 2D meshes and the bird's-eye views of û. |
| `plot_mesh3d.py`, `plot_solution_cut.py` | Figures of the 3D mesh (boundary faces) and of û on the half prism cut by the plane y = 1/2. |
| `results/SekineMainCorei7-11700/` | Logs of the square domain (Section 4.2). |
| `results/kemeko/` | Logs of the L-shaped domain (Section 4.3) and of the decagonal prism (Appendix B), with the figure data of the prism. |
| `results/figure_data/` | Figure data of the square domain and of the L-shaped domain (see "Figures"). |

The comments and messages of the scripts are written in Japanese.

## Requirements

- A C++11 compiler (g++).
- [VCP library](https://github.com/koutasekine/vcp), tag **`v-beta0.3.0`**.
- [kv library](https://github.com/mskashi/kv), tag **`v0.4.63`** (also available at <https://verifiedby.me/kv/>).
- BLAS/LAPACK (Intel oneAPI MKL by default; OpenBLAS was used on `kemeko`), MPFR, SuiteSparse (UMFPACK, CHOLMOD), ARPACK.

The results were computed with a snapshot of VCP. Among the VCP headers included by the program,
the snapshot is identical to `v-beta0.3.0` except for `vcp/mats.hpp`, where `v-beta0.3.0` fixes the
initialization in `mats::normtwo`. The program does not call `normtwo`, so the results are not affected.
The kv headers included by the program are identical to `v0.4.63`.

## Build and run

```sh
git clone --branch v-beta0.3.0 https://github.com/koutasekine/vcp ../vcp-src
git clone --branch v0.4.63     https://github.com/mskashi/kv     ../kv-src
export VCP_ROOT=$(cd ../vcp-src && pwd)   # parent of vcp/
export KV_ROOT=$(cd ../kv-src && pwd)     # parent of kv/
```

`measure_tables.sh` builds `build/test_advection_FEM` and runs the settings given as arguments.
By default it links Intel oneAPI MKL (it sources `/opt/intel/oneapi/setvars.sh` if `MKLROOT` is not set);
set `LDLIBS` (and `CXXFLAGS`) to use another BLAS. See the comments at the top of `measure_tables.sh`
for all options. The output goes to `results/$(hostname)` unless `RESULTS_DIR` is set.

| Paper | Setting (`measure_tables.sh` argument) | Paper's mesh |
|---|---|---|
| Section 4.2, k = 2, h = √2/4 | `2:1:2` | 32 right triangles |
| Section 4.2, k = 2, h = √2/8 | `2:1:3` | 128 right triangles |
| Section 4.2, k = 3, h = √2/4 | `3:1:2` | 32 right triangles |
| Section 4.3 (L-shaped domain) | `lshape:3:1:4:27:1:2:8` | h = √5/16, graded toward the re-entrant corner (ratio 1/2, 8 layers), 2900 triangles |
| Appendix B (decagonal prism) | `decaprism:2:1:2:30:27:4:1:1000` | h = 5√5/32, 1536 tetrahedra |

Here h in the paper is the maximum edge length; the numbers in the settings are the mesh parameters of the program.

```sh
./measure_tables.sh 2:1:2 2:1:3 3:1:2
./measure_tables.sh lshape:3:1:4:27:1:2:8
ADV_C0H_CACHE=$PWD/results/kemeko/c0h_cache_decaprism.txt ./measure_tables.sh decaprism:2:1:2:30:27:4:1:1000
python3 extract_tables.py results/<hostname>
```

The builds used for `results/` are written at the top of each log
(`SekineMainCorei7-11700`: Intel Core i7-11700 with MKL; `kemeko`: AMD EPYC 9965 with OpenBLAS and `-DKV_USE_AVX512`).
The runs of the L-shaped domain and of the prism each took about 18 hours on `kemeko`.

## Figures

The figure data are written by the program right after the Newton iteration; `ADV_GRAPHICS_DIV=d`
subdivides each element d times in the output (it changes the figure data only).

| Figure | Data | Command |
|---|---|---|
| Square, meshes (Section 4.2) | `results/figure_data/k2_h1-2_*`, `k2_h1-3_*` | `python3 plot_mesh.py <points> <cells> <out.pdf>` |
| Square, û for k = 2, h = √2/8 | `results/figure_data/k2_h1-3_*` (`ADV_GRAPHICS_DIV=8`) | `python3 plot_solution.py <points> <cells> <out.pdf>` |
| L-shaped domain, mesh and û (Section 4.3) | `results/figure_data/lshape_k3_h1-4_init27_s1-2_L8_*` (`ADV_GRAPHICS_DIV=8`) | `plot_mesh.py`, `plot_solution.py` |
| Decagonal prism, mesh and û (Appendix B) | `results/kemeko/decaprism_*_points.dat`, `*_cells.dat` (vertices only) | `python3 plot_mesh3d.py <points> <cells> <out.pdf>`, `python3 plot_solution_cut.py <points> <cells> 0.5 <out.pdf>` |

The data in `results/figure_data/` were written by an earlier version of the program that differs only in the
verification part; the approximate solutions û are the same (for the L-shaped domain, the values at the vertices
agree with `results/kemeko/` up to 1.5e-13).

## License

MIT License (see `LICENSE`). VCP and kv are distributed under their own licenses.
