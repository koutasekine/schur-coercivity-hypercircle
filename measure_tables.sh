#!/usr/bin/env bash
# 4 章の表の数値を test_advection_FEM.cpp から取り直すスクリプト。
#
# 使い方(このファイルのあるフォルダから):
#   ./measure_tables.sh                       既定の 3 設定 (k,h) = (2,1/2), (2,1/3), (3,1/2)(正方形)
#   ./measure_tables.sh 2:1:2 3:1:2           設定を絞る(正方形。k:分子:分母、Newton 法の初期値は 40)
#   ./measure_tables.sh lshape:2:1:4:27       L 字領域(lshape:k:分子:分母:Newton 法の初期値)
#   ./measure_tables.sh lshape:2:1:2:27:1:2:4 L 字領域で入隅 (1/2,1/2) へ細分する
#                                             (lshape:k:分子:分母:初期値:σ の分子:σ の分母:層数 L)
#   ./measure_tables.sh cube:1:1:1:10:27:4:1:1000  立方体 (0,1)^3、g(u) = 1 + u + u^2 - a u^3
#                                             (cube:k:分子:分母:初期値:R の分子:R の分母:a の分子:a の分母)
#   ./measure_tables.sh decaprism:1:1:2:30:27:4:1:1000
#                                             十角柱(円 |x-(1/2,1/2)| = 1/2 に内接する十角形 × (0,1))。
#                                             書き方と方程式は立方体と同じ
#                                             (decaprism:k:分子:分母:初期値:R の分子:R の分母:a の分子:a の分母)
# 設定は書いた順に 1 つずつ実行する(並列にしない)。
#
# test_advection_FEM.cpp を 1 回だけビルドし、設定ごとに実行時引数を渡して動かす
# (ソースは書き換えない)。出力は 17 桁にする(既定の 6 桁は最近点丸めなので、
# 4 桁への外向き丸めの元にできない)。
#
# 環境変数(どれも省略できる。省略したときの動作は括弧の中):
#   ADV_SOURCE         ビルドするソース(このフォルダからの相対のファイル名。test_advection_FEM.cpp)。
#                      実行ファイルは build/<ソースの拡張子を除いた名前> になる。
#   VCP_ROOT, KV_ROOT  vcp/ と kv/ の親フォルダ(このフォルダ)
#   MKLROOT            MKL の場所。未設定で、LDLIBS も与えられていなければ、ビルドの前に oneAPI の環境
#                      (source /opt/intel/oneapi/setvars.sh)を読み込む。MKLROOT、LIBRARY_PATH、
#                      LD_LIBRARY_PATH はそこで設定される。setvars.sh が無ければ終了コード 2 で止まる。
#                      MKLROOT が設定済みなら、環境は読み込み済みとして何もしない
#                      (このスクリプトは libiomp5.so や MKL のフォルダを自分では探さない)。
#                      LDLIBS を与えたときは setvars.sh を読まず、MKLROOT も要らない
#                      (MKL を使わないビルド。例: OpenBLAS の -lopenblas)。
#   CXX, CXXFLAGS      コンパイラとオプション(g++、-std=c++11 -DNDEBUG -DKV_FASTROUND -O3 -m64)。
#                      CXXFLAGS を与えると、既定の全体がその値に置き換わる。
#   LDLIBS             ソースの後ろに置くリンクのオプション(-L${MKLROOT}/lib/intel64
#                      -Wl,--no-as-needed -lmkl_intel_lp64 -lmkl_intel_thread -lmkl_core -liomp5
#                      -lpthread -lm -ldl -lmpfr -fopenmp -lumfpack -lcholmod -larpack)。
#                      LDLIBS を与えると、既定の全体がその値に置き換わり、setvars.sh は読まない。
# 既定のビルドは、オーナー指定のコマンド
#   g++ -I<vcp と kv の親> -std=c++11 -DNDEBUG -DKV_FASTROUND -O3 -m64 <ソース> -o <実行ファイル>
#       -L${MKLROOT}/lib/intel64 -Wl,--no-as-needed -lmkl_intel_lp64 -lmkl_intel_thread -lmkl_core
#       -liomp5 -lpthread -lm -ldl -lmpfr -fopenmp
# に、実験プログラムが使う -lumfpack -lcholmod -larpack を足したものである。
# 区間の行列積の丸めの向きが多スレッドでも効くのは、MKL をこの形(intel_thread と iomp5)で
# リンクした場合である。apt の OpenBLAS(-lblas)と -lmkl_gnu_thread では、スレッド数が 1 でないと
# 効かない。
#   RESULTS_DIR        出力先(results/$(hostname))
#   RUN_TIMEOUT        1 設定の実行を打ち切る秒数(付けない)
#   ULIMIT_V_KIB       実行時の仮想メモリの上限 [KiB](付けない)
#   MEM_GIB, TIME_H    実験プログラムに渡すメモリと時間の予算(8 と 3)
#   ADV_PRECISION      出力の桁数(17)
#   ADV_GRAPHICS_DIV   図のデータの要素あたりの分割数、1〜32(設定しない。頂点だけを出す)
#   ADV_C0H_CACHE      立方体と十角柱の C_{0,h} を要素の形ごとに残すファイル(設定しない。毎回求める)。
#                      実験プログラムは build/ で動くので、絶対パスで与える。
#   ADV_DIAG_Y         1 のときだけ、Y と Y~ の診断の行([diag])を出す(設定しない。出さない)。
#                      そのまま実験プログラムに渡る。主張に使う値の計算は変わらない。
#   OMP_NUM_THREADS    OpenMP のスレッド数(設定しない。OpenMP は論理コア数を使う)
#   MKL_NUM_THREADS    MKL のスレッド数(設定しない。MKL が決める)
#
# ログの先頭に、MKLROOT、LD_LIBRARY_PATH、OMP_NUM_THREADS、MKL_NUM_THREADS の値と、ldd で確かめた
# BLAS・LAPACK・OpenMP のライブラリの行を書く。
#
# 出力:
#   <出力先>/k<k>_h<num>-<den>.log                      正方形の各設定の実行ログ
#   <出力先>/lshape_k<k>_h<num>-<den>_init<初期値>.log  L 字領域の各設定の実行ログ
#   <出力先>/lshape_k<k>_h<num>-<den>_init<初期値>_s<snum>-<sden>_L<L>.log
#                                                       入隅の細分つきの各設定の実行ログ
#   <出力先>/cube_k<k>_h<num>-<den>_init<初期値>_R<Rnum>-<Rden>_a<anum>-<aden>.log
#                                                       立方体の各設定の実行ログ
#   <出力先>/decaprism_k<k>_h<num>-<den>_init<初期値>_R<Rnum>-<Rden>_a<anum>-<aden>.log
#                                                       十角柱の各設定の実行ログ
#   <出力先>/<ログの名前から .log を除いたもの>_points.dat, …_cells.dat
#                         近似解の図のデータ(plot_solution.py で描く)
#   <出力先>/status.txt   1 設定 1 行で「開始時刻 終了時刻 終了コード 設定」を追記する。
#                         終了コード 0 が記録されている設定は飛ばすので、途中から再開できる。
#   <出力先>/tables.txt   extract_tables.py による表の値(4 桁、外向き丸め)

set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
VCP_ROOT="${VCP_ROOT:-$HERE}"
KV_ROOT="${KV_ROOT:-$HERE}"
# oneAPI の環境(MKLROOT が未設定で、LDLIBS も与えられていないときだけ読み込む)
load_oneapi() {
    if [ ! -f /opt/intel/oneapi/setvars.sh ]; then
        echo "/opt/intel/oneapi/setvars.sh がありません(MKLROOT を設定するか、oneAPI の環境を読み込んでください)" >&2
        exit 2
    fi
    set +eu
    # shellcheck disable=SC1091
    source /opt/intel/oneapi/setvars.sh >&2
    set -eu
    if [ -z "${MKLROOT:-}" ]; then
        echo "setvars.sh を読み込んでも MKLROOT が設定されません" >&2
        exit 2
    fi
}
if [ -z "${MKLROOT:-}" ] && [ -z "${LDLIBS:-}" ]; then load_oneapi; fi
CXX="${CXX:-g++}"
CXXFLAGS="${CXXFLAGS:--std=c++11 -DNDEBUG -DKV_FASTROUND -O3 -m64}"
LDLIBS="${LDLIBS:--L${MKLROOT}/lib/intel64 -Wl,--no-as-needed -lmkl_intel_lp64 -lmkl_intel_thread -lmkl_core -liomp5 -lpthread -lm -ldl -lmpfr -fopenmp -lumfpack -lcholmod -larpack}"
MEM_GIB="${MEM_GIB:-8}"
TIME_H="${TIME_H:-3}"
export ADV_PRECISION="${ADV_PRECISION:-17}"

ADV_SOURCE="${ADV_SOURCE:-test_advection_FEM.cpp}"
SRC="$HERE/$ADV_SOURCE"
BUILD="$HERE/build"
BIN="$BUILD/${ADV_SOURCE%.cpp}"
if [ ! -f "$SRC" ]; then echo "ソースがありません: $SRC" >&2; exit 2; fi
OUT="${RESULTS_DIR:-$HERE/results/$(hostname)}"
mkdir -p "$BUILD" "$OUT"
OUT="$(cd "$OUT" && pwd)"
STATUS="$OUT/status.txt"

if [ "$#" -eq 0 ]; then set -- 2:1:2 2:1:3 3:1:2; fi

# 設定の書き方を先に確かめる(ビルドや実行の後で気付くことがないように)
isnum() { [[ "$1" =~ ^[1-9][0-9]*$ ]]; }
for cfg in "$@"; do
    IFS=: read -r -a f <<<"$cfg"
    if [ "${#f[@]}" -eq 3 ] && isnum "${f[0]}" && isnum "${f[1]}" && isnum "${f[2]}"; then continue; fi
    if [ "${#f[@]}" -eq 5 ] && [ "${f[0]}" = lshape ] && isnum "${f[1]}" && isnum "${f[2]}" \
       && isnum "${f[3]}" && [[ "${f[4]}" =~ ^[-+0-9.eE]+$ ]]; then continue; fi
    if [ "${#f[@]}" -eq 8 ] && [ "${f[0]}" = lshape ] && isnum "${f[1]}" && isnum "${f[2]}" \
       && isnum "${f[3]}" && [[ "${f[4]}" =~ ^[-+0-9.eE]+$ ]] && isnum "${f[5]}" && isnum "${f[6]}" \
       && [[ "${f[7]}" =~ ^(0|[1-9][0-9]*)$ ]] && [ "${f[5]}" -lt "${f[6]}" ]; then continue; fi
    if [ "${#f[@]}" -eq 9 ] && { [ "${f[0]}" = cube ] || [ "${f[0]}" = decaprism ]; } && isnum "${f[1]}" && isnum "${f[2]}" \
       && isnum "${f[3]}" && [[ "${f[4]}" =~ ^[-+0-9.eE]+$ ]] && isnum "${f[5]}" && isnum "${f[6]}" \
       && [[ "${f[7]}" =~ ^(0|[1-9][0-9]*)$ ]] && isnum "${f[8]}"; then continue; fi
    echo "設定の書き方が違います: $cfg (正方形は k:分子:分母、L 字領域は lshape:k:分子:分母:初期値、入隅の細分つきは lshape:k:分子:分母:初期値:σ の分子:σ の分母:層数、立方体は cube:k:分子:分母:初期値:R の分子:R の分母:a の分子:a の分母、十角柱は decaprism:k:分子:分母:初期値:R の分子:R の分母:a の分子:a の分母)" >&2
    exit 2
done

INCS=(-I"$VCP_ROOT")
if [ "$KV_ROOT" != "$VCP_ROOT" ]; then INCS+=(-I"$KV_ROOT"); fi
BUILD_CMD=("$CXX" "${INCS[@]}" $CXXFLAGS "$SRC" -o "$BIN" $LDLIBS)
echo "== compile: ${BUILD_CMD[*]}"
"${BUILD_CMD[@]}"
# BLAS・LAPACK・OpenMP のライブラリ(ログの先頭に書く)
LDD_LINES="$(ldd "$BIN" 2>&1 | grep -E 'libmkl_|libiomp5|libgomp|libblas|liblapack|libopenblas' || true)"

# 実行の前に付けるコマンド: /usr/bin/time -v(あれば)と timeout(RUN_TIMEOUT を与えたときだけ)
PREFIX=()
if [ -x /usr/bin/time ]; then PREFIX+=(/usr/bin/time -v); fi
if [ -n "${RUN_TIMEOUT:-}" ]; then PREFIX+=(timeout "$RUN_TIMEOUT"); fi

now() { date '+%Y-%m-%dT%H:%M:%S%z'; }

failed=0
for cfg in "$@"; do
    IFS=: read -r -a f <<<"$cfg"
    if [ "${#f[@]}" -eq 3 ]; then
        domain=square; k="${f[0]}"; num="${f[1]}"; den="${f[2]}"; init=40
        tag="k${k}_h${num}-${den}"
    elif [ "${f[0]}" = cube ] || [ "${f[0]}" = decaprism ]; then
        domain="${f[0]}"; k="${f[1]}"; num="${f[2]}"; den="${f[3]}"; init="${f[4]}"
        tag="${domain}_k${k}_h${num}-${den}_init${init}_R${f[5]}-${f[6]}_a${f[7]}-${f[8]}"
    else
        domain=lshape; k="${f[1]}"; num="${f[2]}"; den="${f[3]}"; init="${f[4]}"
        tag="lshape_k${k}_h${num}-${den}_init${init}"
        if [ "${#f[@]}" -eq 8 ]; then tag="${tag}_s${f[5]}-${f[6]}_L${f[7]}"; fi
    fi
    if [ -f "$STATUS" ] && awk -v c="$cfg" '$3 == "0" && $4 == c { found = 1 } END { exit !found }' "$STATUS"; then
        echo "== $tag: status.txt に終了コード 0 の記録があるので飛ばす"
        continue
    fi
    log="$OUT/$tag.log"
    ARGS=("$domain" "$k" "$num" "$den" "$init" "$MEM_GIB" "$TIME_H")
    if [ "${#f[@]}" -eq 8 ]; then ARGS+=("${f[5]}" "${f[6]}" "${f[7]}"); fi
    if [ "${#f[@]}" -eq 9 ]; then ARGS+=("${f[5]}" "${f[6]}" "${f[7]}" "${f[8]}"); fi
    {
        echo "hostname: $(hostname)"
        echo "nproc: $(nproc)"
        echo "date: $(now)"
        echo "source: $ADV_SOURCE $(md5sum < "$SRC" | cut -d' ' -f1)"
        echo "build: ${BUILD_CMD[*]}"
        echo "MKLROOT: ${MKLROOT:-(unset)}"
        echo "LD_LIBRARY_PATH: ${LD_LIBRARY_PATH:-(unset)}"
        echo "ldd (BLAS, LAPACK, OpenMP):"
        echo "${LDD_LINES:-  (none)}"
        echo "OMP_NUM_THREADS: ${OMP_NUM_THREADS:-(unset)}"
        echo "OPENBLAS_NUM_THREADS: ${OPENBLAS_NUM_THREADS:-(unset)}"
        echo "MKL_NUM_THREADS: ${MKL_NUM_THREADS:-(unset)}"
        echo "ADV_GRAPHICS_DIV: ${ADV_GRAPHICS_DIV:-(unset)}"
        echo "ADV_C0H_CACHE: ${ADV_C0H_CACHE:-(unset)}"
        echo "ADV_DIAG_Y: ${ADV_DIAG_Y:-(unset)}"
        echo "run: ${PREFIX[*]+${PREFIX[*]} }$BIN ${ARGS[*]}  (ADV_PRECISION=$ADV_PRECISION, ulimit -v ${ULIMIT_V_KIB:-(unset)})"
    } > "$log"
    echo "== $tag: run"
    start="$(now)"
    rc=0
    (
        cd "$BUILD"
        if [ -n "${ULIMIT_V_KIB:-}" ]; then ulimit -v "$ULIMIT_V_KIB"; fi
        exec ${PREFIX[@]+"${PREFIX[@]}"} "$BIN" "${ARGS[@]}"
    ) >> "$log" 2>&1 || rc=$?
    # 図のデータを設定ごとに残す(build/ の同じ名前のファイルは次の実行で上書きされる)
    for g in points cells; do
        if [ -f "$BUILD/advection_2dfem_$g.dat" ]; then
            mv -f "$BUILD/advection_2dfem_$g.dat" "$OUT/${tag}_$g.dat"
        fi
    done
    echo "$start $(now) $rc $cfg" >> "$STATUS"
    echo "   -> $log (終了コード $rc)"
    if [ "$rc" -ne 0 ]; then failed=1; fi
done

python3 "$HERE/extract_tables.py" "$OUT" | tee "$OUT/tables.txt"
echo "表の値: $OUT/tables.txt"
exit "$failed"
