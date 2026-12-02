#!/usr/bin/env python3
"""measure_tables.sh の実行ログから 4 章の表の値を取り出す。

上界は上向き、下界は下向きに有効数字 4 桁で丸める。ログの値は double を 17 桁で
最近点丸めした 10 進表示なので、最後の桁の半単位だけ外側へずらしてから丸める。
二つの上界の和や積は、外側へずらした 10 進値で(60 桁で)計算してから上向きに丸める。

出力の順:
  1. 正方形のログ (k<k>_h<num>-<den>.log) の表 A〜D
  2. 正方形の存在検証の表と、各設定の記録(定数、Newton 法、時間、例外など)
  3. L 字領域のログ (lshape_k<k>_h<num>-<den>_init<初期値>.log) について同じもの
  4. 入隅の細分つきのログ (lshape_k<k>_h<num>-<den>_init<初期値>_s<snum>-<sden>_L<L>.log)
     があれば、入隅の細分の表。同じ k、基礎の h、初期値の細分しないログが同じフォルダに
     あれば、L = 「なし」の行として先頭に置く。
  5. 立方体のログ (cube_k<k>_h<num>-<den>_init<初期値>_R<Rnum>-<Rden>_a<anum>-<aden>.log)
     があれば、立方体の表。

最後まで終わらなかった実行のログでも、終わった段階の値は [value] の行から読む。

存在の判定は NOLTA 12(1) 2021 の Theorem 1(m = 0)の形(`K (Lipschitz)`、`2 K eta`、
`(2 K eta < 1)` / `(2 K eta >= 1)` の行)で読む。前の形式のログ(`2K` の行と `(2K <= 1)` /
`(2K > 1)`)は、`2K > 1` のとき、`2K` の 10 進の値の半分を `2Keta` の列に入れ、判定を
「示せていない」とし、表の下に注記の行を足す。前の形式で `2K <= 1` のログは、値の列を
`--`、判定を「前の形式」とする。

使い方: python3 extract_tables.py results/<hostname>
"""
import re
import sys
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, getcontext
from pathlib import Path

getcontext().prec = 60


def half_unit(x):
    # ログは有効数字 17 桁(末尾の 0 は省略)で最近点丸めした表示なので、
    # 誤差の上限は 17 桁目の半単位である。
    if x == 0:
        return Decimal(0)
    return Decimal(5).scaleb(x.adjusted() - 17)


def up(x):
    return x + half_unit(x)


def dn(x):
    return x - half_unit(x)


def r4(x, mode):
    if x == 0:
        return "0"
    e = x.adjusted() - 3
    q = Decimal(1).scaleb(e)
    v = x.quantize(q, rounding=mode)
    if v.adjusted() - 3 != e:          # 9.9995 -> 10.00 の桁上がり
        q = Decimal(1).scaleb(v.adjusted() - 3)
        v = x.quantize(q, rounding=mode)
    return format(v, "f")


def U(x):
    return "--" if x is None else r4(up(x), ROUND_CEILING)


def L(x):
    return "--" if x is None else r4(dn(x), ROUND_FLOOR)


def Us(x):
    # U と同じ丸め。ごく小さい値(残差 delta_T など)は指数表示にする。
    if x is None:
        return "--"
    t = U(x)
    return t if x == 0 or x.adjusted() >= -4 else format(Decimal(t), ".3E")


NUM = r"([-+0-9.eE]+)"
PATTERNS = {
    "N": r"Number of unknowns\s*:\s*(\d+)",
    "ch": r"C_h\s*:\s*\[" + NUM + r",\s*" + NUM + r"\]",
    "c1_c2": r"C1bar / C2bar\s*:\s*" + NUM + r"\s*/\s*" + NUM,
    "c1s_kbar": r"C1\*bar / Kbar\s*:\s*" + NUM + r"\s*/\s*" + NUM,
    "first": r"upper = C_h C2bar\s*:\s*" + NUM,
    "gamma": r"gamma \(one-sided\)\s*:\s*" + NUM,
    "ch2gamma": r"C_h\^2 gamma\s*:\s*" + NUM,
    "nu": r"nu = min\(C_h\^2 gamma, C_h C2bar\)\s*:\s*" + NUM,
    "one_minus_mu": r"1 - mu \(upper\)\s*:\s*" + NUM,
    "beta": r"upper \(matrix\+flux\)\s*:\s*" + NUM,
    "lower": r"^(?:\[value\])?\s*lower\s*:\s*" + NUM,
    "rho_cert": r"sqrt\(rho rho~\) <=\s*:\s*" + NUM,
    "lmin_form": r"lambda_min form\s*:\s*" + NUM,
    "A": r"\(A\) C_h route\s*:\s*" + NUM,
    "rho": r"rho_L / rho_D\s*:\s*" + NUM + r"\s*/\s*" + NUM,
    "neumann": r"<= 1st \+ 2nd\s*:\s*" + NUM,
    "kappa_L": r"kappa_L\s*:\s*" + NUM,
    "kappa_D": r"kappa_D\^min\s*:\s*" + NUM,
    # 存在検証(論文の Table 4 に当たる量)
    "delta": r"delta \(flux\)\s*:\s*" + NUM,
    "res_N": r"\|\|T\^-1 g_N\|\|\s*:\s*" + NUM,
    "sinv": r"\|\|S\^-1\|\| <=\s*:\s*" + NUM,
    "tau_T": r"\|\|T\^-1\|\|\s*:\s*" + NUM,
    "tau_TB": r"\|\|T\^-1 B\|\|\s*:\s*" + NUM,
    "tau_CT": r"\|\|C T\^-1\|\|\s*:\s*" + NUM,
    "linv": r"\|\|L\^-1\|\|\s*:\s*" + NUM,
    "eta": r"(?<![\w~])eta\s+:\s*" + NUM,
    # 存在の判定(NOLTA 2021 Theorem 1, m = 0)。K_lip は K_L、two_k_eta は 2 K_L eta
    "K_lip": r"K \(Lipschitz\)\s*:\s*" + NUM,
    "two_k_eta": r"2 K eta\s+:\s*" + NUM,
    "rho_err": r"a solution exists with \|\|u\* - u\^\|\|_H10 <=\s*" + NUM,
    # 第 2 項と tau_TB の Y-hat の t(常に Y-hat を使う形式のログ)
    "yhat_t": r"(?<!tau_TB )Y-hat shift t\s*:\s*" + NUM,
    "yhat_t_tb": r"tau_TB Y-hat shift t\s*:\s*" + NUM,
    # 前の形式(book Cor. 5.4.2)の 2K の行
    "two_K_old": r"\[value\]\s+2K\s+:\s*" + NUM,
    "two_K_old_summary": r"^\s*2K = " + NUM + r" > 1: existence NOT proved",
    # 定数
    "lambda_lb": r"lambda_1 lower bound\s*:\s*" + NUM,
    "cs2_raw": r"C_s2 upper \(raw\)\s*:\s*" + NUM,
    "cs4_raw": r"C_s4 upper \(raw\)\s*:\s*" + NUM,
    # 立方体のログだけにある行(q_form は Newton 法が収束したすべてのログにある)
    "q_form": r"\(F'u\^,u\^\) upper\s*:\s*" + NUM,
    "c0h": r"C_0h \(upper\)\s*:\s*" + NUM,
    "u_l4": r"\|\|u\^\|\|_L4\s*:\s*" + NUM,
}
TEXT_PATTERNS = {
    "cs2_rounded": r"C_s2 \(rounded up\)\s*:\s*(\S+)",
    "cs4_rounded": r"C_s4 \(rounded up\)\s*:\s*(\S+)",
    "newton_iter": r"^Convergence : i = (\d+),",
    "newton_ok": r"^Convergence\s+:\s*(true|false)",
    "max_uh": r"max \| uh \|\s*:\s*" + NUM,
    "wall": r"Elapsed \(wall clock\) time \(h:mm:ss or m:ss\):\s*(\S+)",
    "max_rss": r"Maximum resident set size \(kbytes\):\s*(\d+)",
    # 入隅の細分つきのログだけにある行
    "n_elements": r"Number of elements\s*:\s*(\d+)",
    "edge_min": r"edge length \(min\)\s*:\s*(\S+)",
    "edge_max": r"edge length \(max\)\s*:\s*(\S+)",
    "newton_start": r"newton start\s*:\s*(.+)",
    "exit_status": r"Exit status:\s*(\d+)",
    # 立方体のログだけにある行
    "hyper_q": r"hypercircle degree q\s*:\s*(\d+)",
}
# 例外や打ち切りを示す行
TROUBLE = re.compile(
    r"verification failed|aborted|NOT CERTIFIED|not computed|not available|existence not computed"
    r"|terminate called|what\(\)|bad_alloc|Killed|Segmentation|Command terminated|Command exited"
    r"|exceeds the budget|over INT_MAX|Newton did not converge|^usage:")


def parse(path):
    text = path.read_text(encoding="utf-8", errors="replace")
    d = {}
    for key, pat in PATTERNS.items():
        m = re.search(pat, text, re.M)
        if not m:
            d[key] = None
            continue
        g = m.groups()
        d[key] = g[0] if key == "N" else tuple(Decimal(x) for x in g)
    for key, pat in TEXT_PATTERNS.items():
        m = re.search(pat, text, re.M)
        d[key] = m.group(1) if m else None
    lines = text.splitlines()
    stages = [x for x in lines if x.startswith("[stage]")]
    d["last_stage"] = stages[-1] if stages else None
    d["trouble"] = [x.strip() for x in lines if TROUBLE.search(x)]
    # 第 2 項を Y-hat の退路で求めた設定(実験プログラムが second term route の行を出す)
    d["yhat"] = any("second term route" in x and "Y-hat" in x for x in lines)
    # 存在の判定。新しい形式(2 K eta < 1)を先に見る。
    d["old_2k"] = False          # 前の形式の 2K/2 を 2Keta の列に入れた
    if ("2 K eta < 1: a solution exists" in text
            or re.search(r"\[value\]\s+2 K eta\s+:.*\(2 K eta < 1\)", text)):
        d["verdict"] = "成立"
    elif (re.search(r"2 K eta = .* >= 1: existence NOT proved", text)
            or re.search(r"\[value\]\s+2 K eta\s+:.*\(2 K eta >= 1\)", text)):
        d["verdict"] = "不成立"
    elif "2K <= 1: a solution exists" in text or re.search(r"\[value\]\s+2K\s+:.*\(2K <= 1\)", text):
        d["verdict"] = "前の形式"
    elif "existence NOT proved" in text or re.search(r"\[value\]\s+2K\s+:.*\(2K > 1\)", text):
        d["verdict"] = "示せていない"
        d["old_2k"] = True
    else:
        d["verdict"] = "--"
    return d


def one(d, key, i=0):
    v = d.get(key)
    return None if v is None else v[i]


def derive(d):
    ch, c2 = one(d, "ch", 1), one(d, "c1_c2", 1)
    c1s, kbar = one(d, "c1s_kbar", 0), one(d, "c1s_kbar", 1)
    rho_D = one(d, "rho", 1)
    # 既存の第 2 項(kappa_D 側)。プログラムは Kbar = min(C_p C2bar, C_h C1*bar) を使う。
    d["B_prog"] = None if None in (ch, rho_D, kbar) else up(up(ch) * up(rho_D) * up(kbar))
    # 論文の式 kappa_D = C_h (rho_D C_h C1* + C2bar) の第 2 項 C_h^2 C1* rho_D
    d["B_paper"] = None if None in (ch, rho_D, c1s) else up(up(ch) * up(ch) * up(c1s) * up(rho_D))
    d["kappa_D_paper"] = (None if None in (d["B_paper"], ch, c2)
                          else up(d["B_paper"] + up(up(ch) * up(c2))))
    A, c2g = one(d, "A"), one(d, "ch2gamma")
    d["only1_A"] = None if None in (A, c2g) else up(up(c2g) + up(A))
    d["only1_B"] = None if None in (d["B_prog"], c2g) else up(up(c2g) + d["B_prog"])
    # 2Keta の列。新しい形式は 2 K eta の行の値。前の形式で 2K > 1 のログは、2K の行の
    # 10 進の値(外側へ半単位ずらしたもの)の厳密な半分。前の形式で 2K <= 1 のログは空。
    tke = one(d, "two_k_eta")
    if tke is not None:
        d["two_k_eta_up"] = up(tke)
    elif d["old_2k"]:
        old = one(d, "two_K_old")
        if old is None:
            old = one(d, "two_K_old_summary")
        d["two_k_eta_up"] = None if old is None else up(old) / 2
        if old is None:
            d["old_2k"] = False
    else:
        d["two_k_eta_up"] = None
        d["old_2k"] = False


def load(folder, pattern, regex):
    rows = []
    for p in sorted(folder.glob(pattern)):
        m = re.match(regex, p.name)
        if not m:
            continue
        d = parse(p)
        d["file"] = p.name
        d["k"], d["h"] = m.group(1), f"{m.group(2)}/{m.group(3)}"
        d["init"] = m.group(4) if m.lastindex >= 4 else "40"
        derive(d)
        rows.append(d)
    return rows


def table(rows, title, header, fn):
    print(f"\n# {title}")
    print(" | ".join(header))
    for d in rows:
        print(" | ".join(fn(d)))
    # 表の行と列は変えず、Y-hat の退路を使った設定があるときだけ注記の行を足す
    yhat = [d["file"] for d in rows if d.get("yhat")]
    if yhat:
        print("注 [Y-hat]: 第 2 項を Y-hat の退路で求めた設定: " + ", ".join(yhat))
    # 前の形式のログの 2K/2 を 2Keta の列に入れた表には、注記の行を足す
    if "2Keta" in header:
        old = [d["file"] for d in rows if d.get("old_2k")]
        if old:
            print("注 [旧形式]: 2K/2 を 2 K eta として示した設定: " + ", ".join(old))


def tables_abcd(rows, suffix=""):
    table(rows, "表A 第 1 項(新規性 1)" + suffix,
          ["k", "h", "N", "C_h", "C2bar", "C_h C2bar", "gamma", "C_h^2 gamma"],
          lambda d: [d["k"], d["h"], d["N"] or "--", U(one(d, "ch", 1)), U(one(d, "c1_c2", 1)),
                     U(one(d, "first")), U(one(d, "gamma")), U(one(d, "ch2gamma"))])
    table(rows, "表B 第 2 項(新規性 2)" + suffix,
          ["k", "h", "(A) C_h C2bar rho_L", "(B) C_h rho_D Kbar [prog]", "(B) C_h^2 C1* rho_D [paper]",
           "rho_L", "rho_D", "C1*bar", "Kbar", "beta_flux"],
          lambda d: [d["k"], d["h"], U(one(d, "A")), U(d["B_prog"]), U(d["B_paper"]),
                     U(one(d, "rho", 0)), U(one(d, "rho", 1)), U(one(d, "c1s_kbar", 0)),
                     U(one(d, "c1s_kbar", 1)), U(one(d, "beta"))])
    table(rows, "表C 第 2 項の鋭さ" + suffix,
          ["k", "h", "下界", "beta_flux", "sqrt(rho rho~) 上界", "lambda_min 形"],
          lambda d: [d["k"], d["h"], L(one(d, "lower")), U(one(d, "beta")),
                     U(one(d, "rho_cert")), U(one(d, "lmin_form"))])
    table(rows, "表D 判定の比較" + suffix,
          ["k", "h", "nu", "beta_flux", "新規性2のみ C_hC2bar+beta", "新規性1のみ C_h^2gamma+(A)",
           "新規性1のみ C_h^2gamma+(B)[prog]", "1-mu", "kappa_L", "kappa_D [prog]", "kappa_D [paper式]"],
          lambda d: [d["k"], d["h"], U(one(d, "nu")), U(one(d, "beta")), U(one(d, "neumann")),
                     U(d["only1_A"]), U(d["only1_B"]), U(one(d, "one_minus_mu")),
                     U(one(d, "kappa_L")), U(one(d, "kappa_D")), U(d["kappa_D_paper"])])


def table_existence(rows, suffix=""):
    table(rows, "存在検証の表(論文の Table 4 に当たる)" + suffix,
          ["k", "h", "delta_bot", "delta_T", "1/(1-kappa_LM)", "tau_T", "tau_TB", "tau_CT",
           "ell", "eta", "2Keta", "2Keta<1"],
          lambda d: [d["k"], d["h"], U(one(d, "delta")), Us(one(d, "res_N")), U(one(d, "sinv")),
                     U(one(d, "tau_T")), U(one(d, "tau_TB")), U(one(d, "tau_CT")),
                     U(one(d, "linv")), U(one(d, "eta")),
                     "--" if d["two_k_eta_up"] is None else r4(d["two_k_eta_up"], ROUND_CEILING),
                     d["verdict"]])


def records(rows, suffix=""):
    print(f"\n# 各設定の記録{suffix}")
    for d in rows:
        print(f"## {d['file']}  (k = {d['k']}, h = {d['h']}, Newton 法の初期値 {d['init']})")
        print(f"定数: lambda_1 の下界 {L(one(d, 'lambda_lb'))} | C_s2 の上界 {U(one(d, 'cs2_raw'))}"
              f" -> {d['cs2_rounded'] or '--'} | C_s4 の上界 {U(one(d, 'cs4_raw'))}"
              f" -> {d['cs4_rounded'] or '--'}")
        print(f"Newton 法: 反復 {d['newton_iter'] or '--'} 回 | 収束 {d['newton_ok'] or '--'}"
              f" | max|u^| {d['max_uh'] or '--'}")
        print(f"経過時間 (wall clock): {d['wall'] or '--'} | 最大 RSS [kB]: {d['max_rss'] or '--'}"
              f" | 終了コード (time -v): {d['exit_status'] or '--'}")
        # 新しい形式のログだけにある値(Y-hat の t、K (Lipschitz)、誤差の上界)
        if one(d, "yhat_t") is not None or one(d, "yhat_t_tb") is not None:
            print(f"Y-hat の t(||rad(Y)||_inf の上界): 第 2 項 {Us(one(d, 'yhat_t'))}"
                  f" | tau_TB {Us(one(d, 'yhat_t_tb'))}")
        if one(d, "K_lip") is not None:
            print(f"存在(NOLTA 2021 Theorem 1, m = 0): K (Lipschitz) の上界 {U(one(d, 'K_lip'))}"
                  f" | 2 K eta の上界 {U(one(d, 'two_k_eta'))} | 判定 {d['verdict']}"
                  f" | 誤差の上界 rho {U(one(d, 'rho_err'))}")
        print("例外などの行: " + ("なし" if not d["trouble"] else ""))
        for x in d["trouble"]:
            print(f"  {x}")
        print(f"最後の [stage] の行: {d['last_stage'] or '--'}")


GRADED = r"lshape_k(\d+)_h(\d+)-(\d+)_init(.+)_s(\d+)-(\d+)_L(\d+)\.log$"


def load_graded(folder, uniform):
    """入隅の細分つきのログ。同じ (k, h, 初期値) ごとに、細分しないログ(あれば)を
    L = 「なし」の行として先頭に置き、あとは sigma、L の順に並べる。"""
    groups = {}
    for p in folder.glob("lshape_k*_h*_init*_s*_L*.log"):
        m = re.match(GRADED, p.name)
        if not m:
            continue
        d = parse(p)
        d["file"] = p.name
        d["k"], d["h"], d["init"] = m.group(1), f"{m.group(2)}/{m.group(3)}", m.group(4)
        d["sigma"], d["L"] = f"{m.group(5)}/{m.group(6)}", m.group(7)
        d["sort"] = (int(m.group(5)) / int(m.group(6)), int(m.group(7)))
        derive(d)
        key = (int(m.group(1)), int(m.group(2)) / int(m.group(3)), m.group(4), d["k"], d["h"])
        groups.setdefault(key, []).append(d)
    rows = []
    for key in sorted(groups, key=lambda t: (t[0], -t[1], t[2])):
        for u in uniform:
            if (u["k"], u["h"], u["init"]) == (key[3], key[4], key[2]):
                u = dict(u)
                u["sigma"], u["L"] = "--", "なし"
                rows.append(u)
        rows.extend(sorted(groups[key], key=lambda d: d["sort"]))
    return rows


def newton_start(d):
    s = d.get("newton_start")
    if s is None:
        return "constant" if d.get("L") == "なし" else "--"
    for word in ("constant", "interpolated"):
        if s.startswith(word):
            return word
    return "impossible" if s.startswith("interpolation impossible") else s


def table_graded(rows):
    def ell_eta(d):
        ell, eta = one(d, "linv"), one(d, "eta")
        return "--" if None in (ell, eta) else r4(up(ell) * up(eta), ROUND_CEILING)

    def gate(d):
        return "拒否" if any("exceeds the budget" in x for x in d["trouble"]) else "なし"

    table(rows, "入隅の細分の表(L 字領域、入隅 (1/2,1/2) への細分)",
          ["k", "基礎の h", "sigma", "L", "要素数", "N", "辺の最小", "辺の最大",
           "Newton の始め方", "max|u^|", "C_h", "1-mu",
           "delta_bot", "delta_T", "tau_T", "tau_TB", "tau_CT", "ell", "eta", "ell*eta", "2Keta", "2Keta<1",
           "経過時間", "最大 RSS [kB]", "TIME gate", "例外などの行", "最後の [stage] の行"],
          lambda d: [d["k"], d["h"], d["sigma"], d["L"], d["n_elements"] or "--", d["N"] or "--",
                     d["edge_min"] or "--", d["edge_max"] or "--",
                     newton_start(d), d["max_uh"] or "--",
                     U(one(d, "ch", 1)), U(one(d, "one_minus_mu")),
                     U(one(d, "delta")), Us(one(d, "res_N")), U(one(d, "tau_T")),
                     U(one(d, "tau_TB")), U(one(d, "tau_CT")), U(one(d, "linv")), U(one(d, "eta")),
                     ell_eta(d),
                     "--" if d["two_k_eta_up"] is None else r4(d["two_k_eta_up"], ROUND_CEILING), d["verdict"],
                     d["wall"] or "--", d["max_rss"] or "--", gate(d),
                     " / ".join(d["trouble"]) if d["trouble"] else "なし",
                     d["last_stage"] or "--"])


CUBE = r"cube_k(\d+)_h(\d+)-(\d+)_init(.+)_R(\d+)-(\d+)_a(\d+)-(\d+)\.log$"


def load_cube(folder):
    """立方体のログ。k、h(粗い順)、R、a、初期値の順に並べる。"""
    rows = []
    for p in folder.glob("cube_k*_h*_init*_R*_a*.log"):
        m = re.match(CUBE, p.name)
        if not m:
            continue
        d = parse(p)
        d["file"] = p.name
        d["k"], d["h"], d["init"] = m.group(1), f"{m.group(2)}/{m.group(3)}", m.group(4)
        d["R"], d["a"] = f"{m.group(5)}/{m.group(6)}", f"{m.group(7)}/{m.group(8)}"
        try:
            init = float(m.group(4))
        except ValueError:
            init = 0.0
        d["sort"] = (int(m.group(1)), -int(m.group(2)) / int(m.group(3)),
                     -int(m.group(5)) / int(m.group(6)), int(m.group(7)) / int(m.group(8)), init)
        derive(d)
        rows.append(d)
    return sorted(rows, key=lambda d: d["sort"])


def table_cube(rows):
    def ell_eta(d):
        ell, eta = one(d, "linv"), one(d, "eta")
        return "--" if None in (ell, eta) else r4(up(ell) * up(eta), ROUND_CEILING)

    def gate(d):
        return "拒否" if any("exceeds the budget" in x for x in d["trouble"]) else "なし"

    table(rows, "立方体の表((0,1)^3、g(u) = 1 + u + u^2 - a u^3)",
          ["k", "h", "R", "a", "初期値", "要素数", "N", "q",
           "Newton の収束", "反復", "max|u^|", "(F'u^,u^) の上界",
           "C_0h", "C_h", "1-mu",
           "delta_bot", "delta_T", "tau_T", "tau_TB", "tau_CT", "ell", "||u^||_L4", "eta", "ell*eta",
           "2Keta", "2Keta<1",
           "経過時間", "最大 RSS [kB]", "TIME gate", "例外などの行", "最後の [stage] の行"],
          lambda d: [d["k"], d["h"], d["R"], d["a"], d["init"], d["n_elements"] or "--", d["N"] or "--",
                     d["hyper_q"] or "--",
                     d["newton_ok"] or "--", d["newton_iter"] or "--", d["max_uh"] or "--",
                     U(one(d, "q_form")),
                     U(one(d, "c0h")), U(one(d, "ch", 1)), U(one(d, "one_minus_mu")),
                     U(one(d, "delta")), Us(one(d, "res_N")), U(one(d, "tau_T")),
                     U(one(d, "tau_TB")), U(one(d, "tau_CT")), U(one(d, "linv")), U(one(d, "u_l4")),
                     U(one(d, "eta")), ell_eta(d),
                     "--" if d["two_k_eta_up"] is None else r4(d["two_k_eta_up"], ROUND_CEILING), d["verdict"],
                     d["wall"] or "--", d["max_rss"] or "--", gate(d),
                     " / ".join(d["trouble"]) if d["trouble"] else "なし",
                     d["last_stage"] or "--"])


def main():
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    square = load(folder, "k*_h*.log", r"k(\d+)_h(\d+)-(\d+)\.log$")
    # 細分つきのログ (..._s<snum>-<sden>_L<L>.log) は入隅の細分の表だけに出す
    lshape = [d for d in load(folder, "lshape_k*_h*_init*.log",
                              r"lshape_k(\d+)_h(\d+)-(\d+)_init(.+)\.log$")
              if not re.match(GRADED, d["file"])]
    graded = load_graded(folder, lshape)
    cube = load_cube(folder)
    if not square and not lshape and not graded and not cube:
        sys.exit(f"ログがありません: {folder}")
    if square:
        tables_abcd(square)
        table_existence(square, "(正方形)")
        records(square, "(正方形)")
    if lshape:
        tables_abcd(lshape, "(L 字領域)")
        table_existence(lshape, "(L 字領域)")
        records(lshape, "(L 字領域)")
    if graded:
        table_graded(graded)
    if cube:
        table_cube(cube)


if __name__ == "__main__":
    main()
