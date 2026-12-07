# -*- coding: utf-8 -*-
"""
ε-KISIT YÖNTEMİ (v4) — AUGMECON2 mantığıyla, sözlükbilimsel (lexicographic) tamamlama

Ana amaç   : toplam mesafe (min)
ε-kısıtları: SD  ≤ k         (k tam sayı; 0..|T|-1 aralığı TAMAMEN taranır)
             ψ   ≥ e_g       (payoff tablosundan elde edilen [ψ_lo, ψ_hi] aralığında G eşit adım)

Her alt problem sözlükbilimsel çözülür: (1) mesafe min, (2) mesafe sabitken ψ max,
(3) mesafe ve ψ sabitken SD min. Böylece bulunan her çözüm Pareto-etkindir (zayıf etkin değil)
ve raporlanan ψ ile SD gerçek değerlerdir.

AUGMECON2 atlama kuralı: bir alt problemde bulunan ψ*, sonraki e_g seviyelerinden büyükse o
seviyeler aynı çözümü vereceği için atlanır. Bir ψ seviyesi uygulanamazsa, daha büyük seviyeler de
uygulanamaz olacağından o k dilimi sonlandırılır (erken çıkış).

ψ tanımı (v4): ψ = min_{i∈I+} φ_i / n_i  (günlük ortalama uyum), I+ = en az bir gün gelenler.
"""
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

import os, csv, time, argparse
import numpy as np
import pandas as pd
import gurobipy as gp
from gurobipy import GRB

_ap = argparse.ArgumentParser(description="ε-kısıt (AUGMECON2 + sözlükbilimsel), v4")
_ap.add_argument("--uyum_dir",   default="ANP")
_ap.add_argument("--tests",      default="1-8", help="ör. 1-8 veya 4,8 (bilgisayarlara test bazında dağıtın)")
_ap.add_argument("--grid",       type=int,   default=10, help="ψ aralığındaki adım sayısı G")
_ap.add_argument("--time_limit", type=float, default=86400, help="her aşama için Gurobi süre sınırı (s)")
_ap.add_argument("--resume", type=int, default=1,
                 help="1: sonuç dosyası varsa çözülmüş payoff ve alt problemleri atlayıp kaldığı yerden devam et")
_ap.add_argument("--payoff_time_limit", type=float, default=None,
                 help="Yalnızca payoff (ideal/nadir) çözümlerinin her aşaması için süre sınırı (s). "
                      "Verilmezse --time_limit kullanılır. Alt problemlerin süre sınırını etkilemez.")
_ap.add_argument("--threads",    type=int,   default=0)
_ap.add_argument("--only", default=None,
                 help='v4.2: yalnızca belirtilen ε alt problemlerini çöz, ör. "6:1:7;6:4:6" (Test:k:g). '
                      'ε seviyeleri payoff tablosundan aynı biçimde hesaplanır; AUGMECON2 atlaması uygulanmaz.')
_ap.add_argument("--out_suffix", default="_v4")
_ap.add_argument("--k_slices", default=None,
                 help="Yalnızca bu SD dilimlerini çöz (ör. 0,1 veya 2-4). Dilimler birbirinden bağımsız "
                      "olduğundan bir testi bilgisayarlara bölmek için kullanılır. Verilmezse tümü.")
_ap.add_argument("--psi_star_file", default=None,
                 help="ψ'nin bireysel optimumunu (ψ*) bu dosyadan al (ör. Solutions_Cheby10_v4/ideal_nokta_ozet.csv, "
                      "sütun ideal_Z2_minpuan). ψ-önce payoff'ta 1. aşama (ψ max) çözülmez; ψ ≥ ψ* sabitlenip "
                      "mesafe ve SD sözlükbilimsel tamamlanır.")
_ap.add_argument("--payoff_file", default=None,
                 help="Sözlükbilimsel payoff tablosunu yeniden çözmek yerine bu dosyadan oku "
                      "(ör. Solutions_Benson_v4/benson_payoff.csv; aynı üç sıralama: dist-psi-sd, "
                      "psi-dist-sd, sd-dist-psi). Dosyada test yoksa payoff çözülür.")
ARGS, _ = _ap.parse_known_args()

PROJECT_DIR   = os.path.dirname(os.path.abspath(__file__))
DIR_CAR_OWNER = os.path.join(PROJECT_DIR, "Car_Owner")
DIR_SCHEDULE  = os.path.join(PROJECT_DIR, "Schedule")
DIR_DIST      = os.path.join(PROJECT_DIR, "Distance_Matrix")
_S = ARGS.out_suffix
DIR_OUT = {k: os.path.join(PROJECT_DIR, f"{k}_Epsilon{_S}")
           for k in ["Solutions", "Rotalar", "Atamalar", "Fvt", "Puanlar"]}
for _d in DIR_OUT.values():
    os.makedirs(_d, exist_ok=True)

TOL = 1e-6


# ============================================================
# VERİ
# ============================================================
def load_case(CASE_ID):
    tag = f"test{CASE_ID}"
    dij = pd.read_csv(os.path.join(DIR_DIST, f"distance_matrix_{tag}.csv"), index_col=0)
    dij.columns = dij.columns.astype(int); dij.index = dij.index.astype(int); dij = dij.astype(float)
    n = max(dij.index) - 1
    d = {(i, j): float(dij.loc[i, j]) for i in dij.index for j in dij.columns}

    car_raw = pd.read_csv(os.path.join(DIR_CAR_OWNER, f"car_owner_{tag}.csv"), header=None)
    if car_raw.shape[1] == 1:
        Ov = car_raw.copy(); Ov.columns = ["O"]; Ov.index = range(0, len(Ov))
    else:
        Ov = car_raw.copy(); Ov.columns = ["i", "O"]; Ov["i"] = Ov["i"].astype(int); Ov = Ov.set_index("i")
    Ov["O"] = Ov["O"].astype(int)

    Sit = pd.read_csv(os.path.join(DIR_SCHEDULE, f"schedule_{tag}.csv"), index_col=0)
    Sit.columns = Sit.columns.astype(int); Sit.index = Sit.index.astype(int); Sit = Sit.astype(int)

    uf = os.path.join(PROJECT_DIR, ARGS.uyum_dir, f"uyum_matrisi_{n}x{n}.csv")
    C = pd.read_csv(uf, index_col=0)
    C.index = [int(float(x)) for x in C.index]; C.columns = [int(float(x)) for x in C.columns]
    if C.shape != (n, n) or sorted(C.index) != list(range(1, n + 1)):
        raise ValueError(f"{uf}: boyut/etiket hatası {C.shape}")
    c = {(i, p): float(C.at[i, p]) for i in range(1, n + 1) for p in range(1, n + 1) if i != p}
    return n, d, Ov, Sit, c, uf


# ============================================================
# MODEL (Weighted_yeni_v3/v4 ile aynı kısıt yapısı)
# ============================================================
def build_model(CASE_ID):
    n, d, Ov, Sit, c, uf = load_case(CASE_ID)
    m = gp.Model(f"eps_test{CASE_ID}")
    m.setParam("OutputFlag", 0); m.setParam("MIPGap", 0.0); m.setParam("MIPGapAbs", 0.0)
    m.setParam("TimeLimit", ARGS.time_limit)
    if ARGS.threads > 0:
        m.setParam("Threads", ARGS.threads)

    I = list(range(1, n + 1)); V = list(range(1, n + 1))
    I0 = [0] + I; I1 = I + [n + 1]; T = sorted(Sit.columns.tolist())

    Wvt = m.addVars(V, T, vtype=GRB.BINARY, name="W_vt")
    Y = m.addVars(((i, j, v, t) for i in I0 for j in I1 for v in V for t in T if i != j),
                  vtype=GRB.BINARY, name="Y")
    u = m.addVars(I, V, T, lb=0.0, name="U")
    fvt = m.addVars(V, T, vtype=GRB.BINARY, name="f")
    SD = m.addVar(lb=0.0, name="SD")
    dist = m.addVar(lb=0.0, name="dist")
    a = m.addVars(I, V, T, vtype=GRB.BINARY, name="a")
    x = m.addVars([(i, p, v, t) for i in I for p in I for v in V for t in T if i != p],
                  vtype=GRB.BINARY, name="x")
    puan = m.addVars(I, lb=-GRB.INFINITY, name="puan")
    psi = m.addVar(lb=-GRB.INFINITY, name="psi")

    for i in I:
        for t in T:
            m.addConstr(gp.quicksum(Y[i, j, v, t] for j in I1 for v in V if i != j) == Sit.loc[i, t])
    for v in V:
        for t in T:
            m.addConstr(Wvt[v, t] <= Ov.loc[v, "O"])
            m.addConstr(gp.quicksum(Y[i, n + 1, v, t] for i in I) == Wvt[v, t])
            m.addConstr(Y[0, v, v, t] == Wvt[v, t])
            fs = gp.quicksum(Y[i, j, v, t] for i in I0 for j in I1 if i != j)
            m.addConstr(Wvt[v, t] <= fs); m.addConstr(fs <= 6 * Wvt[v, t])
    for v in V:
        for t in T[:-1]:
            m.addConstr(2 - 2 * (1 - fvt[v, t]) <= Wvt[v, t] + Wvt[v, t + 1])
            m.addConstr(Wvt[v, t] + Wvt[v, t + 1] <= 1 + fvt[v, t])
        m.addConstr(gp.quicksum(fvt[v, t] for t in T[:-1]) <= SD)
    for p in I:
        for v in V:
            for t in T:
                m.addConstr(gp.quicksum(Y[i, p, v, t] for i in I0 if i != p)
                            == gp.quicksum(Y[p, j, v, t] for j in I1 if j != p))
    for v in V:
        for t in T:
            for i in I:
                for j in I:
                    if i != j:
                        m.addConstr(u[i, v, t] - u[j, v, t] + len(I1) * Y[i, j, v, t] <= len(I1) - 1)
    for i in I:
        for v in V:
            for t in T:
                m.addConstr(a[i, v, t] == gp.quicksum(Y[i, j, v, t] for j in I1 if i != j))
    for (i, p, v, t) in x.keys():
        m.addConstr(x[i, p, v, t] <= a[i, v, t]); m.addConstr(x[i, p, v, t] <= a[p, v, t])
        m.addConstr(x[i, p, v, t] >= a[i, v, t] + a[p, v, t] - 1)
    m.addConstr(dist == gp.quicksum(d[i, j] * Y[i, j, v, t]
                                    for i in I0 for j in I1 for v in V for t in T if i != j))
    for i in I:
        m.addConstr(puan[i] == gp.quicksum(c.get((i, p), 0.0) * x[i, p, v, t]
                                           for p in I for v in V for t in T if i != p))
    n_off = {i: int(sum(Sit.loc[i, t] for t in T)) for i in I}
    I_plus = [i for i in I if n_off[i] >= 1]
    for i in I_plus:                                   # ψ ≤ φ_i / n_i  (doğrusal)
        m.addConstr(n_off[i] * psi <= puan[i])

    cSD  = m.addConstr(SD <= len(T) - 1, name="eps_SD")      # ε-kısıtı: SD ≤ k
    cPSI = m.addConstr(psi >= -1e9, name="eps_psi")           # ε-kısıtı: ψ ≥ e  (-1e9 = kısıt yok)
    m.update()
    return dict(m=m, n=n, I=I, V=V, T=T, Y=Y, Wvt=Wvt, fvt=fvt, SD=SD, dist=dist, puan=puan,
                psi=psi, cSD=cSD, cPSI=cPSI, n_off=n_off, I_plus=I_plus, uf=uf)


def gercek_degerler(M):
    """Çözümden amaçların GERÇEK değerleri (yardımcı değişkenlerden değil)."""
    sd = max(sum(round(M["fvt"][v, t].X) for t in M["T"][:-1]) for v in M["V"])
    ps = min(M["puan"][i].X / M["n_off"][i] for i in M["I_plus"])
    return float(M["dist"].X), float(ps), float(sd)


def lex_solve(M, order):
    """Sözlükbilimsel çözüm. order: ['dist','psi','sd'] gibi. Geçici sabitleme kısıtları sonra silinir."""
    m = M["m"]; tmp = []; info = {"status": None, "gap": None, "bound": None, "rt1": 0.0,
                                  "rt": 0.0, "nodes": None, "lex_tam": True}
    expr = {"dist": (M["dist"], GRB.MINIMIZE), "psi": (M["psi"], GRB.MAXIMIZE), "sd": (M["SD"], GRB.MINIMIZE)}
    try:
        for s, key in enumerate(order):
            var, sense = expr[key]
            m.setObjective(var, sense); m.optimize()
            info["rt"] += m.Runtime
            if s == 0:
                info.update(status=m.Status, rt1=m.Runtime, nodes=m.NodeCount)
                if m.SolCount > 0:
                    info.update(gap=m.MIPGap, bound=m.ObjBound)
            if m.SolCount == 0:
                if s > 0:
                    info["lex_tam"] = False
                break
            if m.Status != GRB.OPTIMAL:
                info["lex_tam"] = False
            val = m.ObjVal
            if s < len(order) - 1:
                if sense == GRB.MINIMIZE:
                    tmp.append(m.addConstr(var <= val + TOL * max(1.0, abs(val))))
                else:
                    tmp.append(m.addConstr(var >= val - TOL * max(1.0, abs(val))))
        ok = m.SolCount > 0
        sol = gercek_degerler(M) if ok else None
        detay = cozum_kaydi(M) if ok else None
    finally:
        for cst in tmp:
            m.remove(cst)
        m.update()
    return sol, detay, info


def cozum_kaydi(M):
    rot = [(v, t, i, j) for (i, j, v, t) in M["Y"].keys() if M["Y"][i, j, v, t].X > 0.5]
    wvt = [(v, t) for v in M["V"] for t in M["T"] if M["Wvt"][v, t].X > 0.5]
    fvt = [(v, t) for v in M["V"] for t in M["T"] if M["fvt"][v, t].X > 0.5]
    pu = [(i, M["puan"][i].X, M["n_off"][i]) for i in M["I"]]
    return rot, wvt, fvt, pu


def yaz_detay(CASE_ID, tag, detay):
    rot, wvt, fvt, pu = detay
    def w(dirk, name, header, rows):
        with open(os.path.join(DIR_OUT[dirk], f"{name}{CASE_ID}{tag}.csv"), "w", newline="", encoding="utf-8") as f:
            wr = csv.writer(f); wr.writerow(header); wr.writerows(rows)
    w("Rotalar", "rotalar", ["v", "t", "i", "j"], rot)
    w("Atamalar", "wvt", ["v", "t", "Wvt"], [(v, t, 1) for v, t in wvt])
    w("Fvt", "fvt", ["v", "t", "fvt"], [(v, t, 1) for v, t in fvt])
    w("Puanlar", "puanlar", ["Kisi", "UyumPuani", "OfisGunu", "OrtalamaUyum"],
      [(i, round(p, 6), no, round(p / no, 6) if no else "") for i, p, no in pu])


_STAT = {GRB.OPTIMAL: "OPTIMAL", GRB.TIME_LIMIT: "TIME_LIMIT", GRB.INFEASIBLE: "INFEASIBLE",
         GRB.INF_OR_UNBD: "INFEASIBLE", GRB.SUBOPTIMAL: "SUBOPTIMAL", GRB.INTERRUPTED: "INTERRUPTED"}


def kayit(CASE_ID, tip, k, g, e, sol, info, uf):
    return {"TestNo": CASE_ID, "Tip": tip, "k_SD": k, "g": g,
            "eps_psi": (None if e is None else round(e, 6)),
            "Status": _STAT.get(info["status"], str(info["status"])),
            "Dist": None if sol is None else round(sol[0], 6),
            "Psi": None if sol is None else round(sol[1], 6),
            "SD": None if sol is None else int(sol[2]),
            "ObjBound_dist": info["bound"], "MIPGap_dist": info["gap"], "NodeCount": info["nodes"],
            "Runtime_dist": round(info["rt1"], 3), "Runtime_toplam": round(info["rt"], 3),
            "Sozlukbilimsel_tam": info["lex_tam"], "UyumDosyasi": os.path.relpath(uf, PROJECT_DIR)}


def baskin_olmayan(df):
    P = df.dropna(subset=["Dist"])[["Dist", "Psi", "SD"]].drop_duplicates().to_numpy()
    keep = []
    for i, a in enumerate(P):
        if not any((b[0] <= a[0] + 1e-6 and b[1] >= a[1] - 1e-6 and b[2] <= a[2]) and
                   (b[0] < a[0] - 1e-6 or b[1] > a[1] + 1e-6 or b[2] < a[2]) for j, b in enumerate(P) if j != i):
            keep.append(a)
    return pd.DataFrame(keep, columns=["Dist", "Psi", "SD"]).sort_values("Dist")


def psi_star_oku(case_id):
    """ψ* değerini (çözücünün bulduğu en iyi değer, sınır değil) dosyadan oku; yoksa None."""
    if not ARGS.psi_star_file:
        return None
    _p = ARGS.psi_star_file if os.path.isabs(ARGS.psi_star_file) else os.path.join(PROJECT_DIR, ARGS.psi_star_file)
    if not os.path.exists(_p):
        return None
    _d = pd.read_csv(_p, encoding="utf-8-sig")
    _d = _d[pd.to_numeric(_d["TestNo"], errors="coerce") == case_id]
    return float(_d["ideal_Z2_minpuan"].iloc[0]) if len(_d) else None


# ============================================================
# ANA AKIŞ
# ============================================================
def run_test(CASE_ID):
    t_test = time.perf_counter()
    M = build_model(CASE_ID); rows = []
    print(f"\n══ TEST {CASE_ID}  (n={M['n']}, I+={len(M['I_plus'])}, G={ARGS.grid}) ══", flush=True)
    # v4.1: her alt problemden sonra ara kayıt; --resume ile kaldığı yerden devam
    _tag = "" if not ARGS.k_slices else "_k" + ARGS.k_slices.replace(",", "_")
    _only = []
    if ARGS.only:
        _only = [tuple(int(x) for x in p.strip().split(":")) for p in ARGS.only.split(";")]
        _only = [(k, g) for (t, k, g) in _only if t == CASE_ID]
        if not _only:
            return None
        _tag = "_secili"
    res_path = os.path.join(DIR_OUT["Solutions"], f"epsilon_results_test{CASE_ID}{_tag}.csv")
    eski = pd.DataFrame()
    if ARGS.resume and os.path.exists(res_path):
        eski = pd.read_csv(res_path, encoding="utf-8-sig")
        print(f"  ↺ Önceki sonuçlar bulundu: {len(eski)} kayıt ({os.path.basename(res_path)})", flush=True)
    def ara_kayit():
        pd.DataFrame(rows).to_csv(res_path, index=False, encoding="utf-8-sig")

    # 1) Sözlükbilimsel payoff tablosu
    if ARGS.payoff_time_limit:
        M["m"].setParam("TimeLimit", ARGS.payoff_time_limit)
    pay = {}
    _pf = None
    if ARGS.payoff_file:
        _pp = ARGS.payoff_file if os.path.isabs(ARGS.payoff_file) else os.path.join(PROJECT_DIR, ARGS.payoff_file)
        if os.path.exists(_pp):
            _pf = pd.read_csv(_pp, encoding="utf-8-sig")
            _pf = _pf[pd.to_numeric(_pf["TestNo"], errors="coerce") == CASE_ID]
    for name, order in [("payoff_dist", ["dist", "psi", "sd"]),
                        ("payoff_psi",  ["psi", "dist", "sd"]),
                        ("payoff_sd",   ["sd", "dist", "psi"])]:
        _e = eski[eski.Tip == name] if len(eski) else eski
        if len(_e) and pd.notna(_e.iloc[0].Dist):
            r0 = _e.iloc[0]; sol = (float(r0.Dist), float(r0.Psi), float(r0.SD))
            rows.append(r0.to_dict()); pay[name] = sol
            print(f"  {name:<12} Dist={sol[0]:9.2f}  ψ={sol[1]:8.4f}  SD={sol[2]:.0f}  [önceki koşudan]", flush=True)
            continue
        _r = None if _pf is None else _pf[_pf["order"] == "-".join(order)]
        if _r is not None and len(_r) == 1:
            r0 = _r.iloc[0]; sol = (float(r0.Dist), float(r0.Psi), float(r0.SD))
            info = {"status": "REUSED", "gap": None, "bound": None, "rt1": 0.0, "rt": 0.0,
                    "nodes": None, "lex_tam": True}
            rows.append(kayit(CASE_ID, name, None, None, None, sol, info, M["uf"]))
            rows[-1]["Status"] = "REUSED (payoff dosyası)"
            pay[name] = sol
            print(f"  {name:<12} Dist={sol[0]:9.2f}  ψ={sol[1]:8.4f}  SD={sol[2]:.0f}  [payoff dosyasından]", flush=True)
            continue
        _ps = psi_star_oku(CASE_ID) if name == "payoff_psi" else None
        if _ps is not None:
            # ψ max aşaması atlanır: ψ ≥ ψ* sabitlenir, mesafe ve SD sözlükbilimsel tamamlanır
            M["cPSI"].RHS = _ps - TOL * max(1.0, abs(_ps))
            sol, det, info = lex_solve(M, ["dist", "sd"])
            M["cPSI"].RHS = -1e9
            print(f"  (ψ* = {_ps:.6f} dosyadan alındı; ψ max aşaması atlandı)", flush=True)
        else:
            sol, det, info = lex_solve(M, order)
        rows.append(kayit(CASE_ID, name, None, None, None, sol, info, M["uf"]))
        if _ps is not None:
            rows[-1]["Status"] = rows[-1]["Status"] + " (ψ* dosyadan)"
        if sol is None:
            raise RuntimeError(f"Test {CASE_ID}: {name} çözülemedi ({info['status']})")
        pay[name] = sol; yaz_detay(CASE_ID, f"_{name}", det)
        print(f"  {name:<12} Dist={sol[0]:9.2f}  ψ={sol[1]:8.4f}  SD={sol[2]:.0f}  t={info['rt']:.1f}s", flush=True)

    psi_hi = pay["payoff_psi"][1]
    psi_lo = min(p[1] for p in pay.values())
    sd_lo  = int(pay["payoff_sd"][2]); sd_hi = len(M["T"]) - 1
    G = ARGS.grid
    step = (psi_hi - psi_lo) / G if psi_hi - psi_lo > 1e-9 else 0.0
    levels = [None] + ([psi_lo + g * step for g in range(1, G + 1)] if step > 0 else [])
    M["m"].setParam("TimeLimit", ARGS.time_limit)   # alt problemler için asıl süre sınırı
    print(f"  ψ aralığı [{psi_lo:.4f}, {psi_hi:.4f}], adım {step:.4f} | SD dilimleri k={sd_lo}..{sd_hi}", flush=True)

    # 2a) v4.2: yalnızca seçili (k, g) alt problemleri
    if _only:
        ara_kayit()
        for k, g in _only:
            assert 0 <= g < len(levels), f"g={g} ızgara dışında (G={G})"
            _e0 = eski[(eski.Tip == "eps") & (pd.to_numeric(eski.k_SD, errors="coerce") == k)
                       & (pd.to_numeric(eski.g, errors="coerce") == g) & eski.Dist.notna()] if len(eski) else eski
            if len(_e0):
                rows.append(_e0.iloc[-1].to_dict()); ara_kayit()
                print(f"  k={k} g={g:>2}  önceki koşuda çözülmüş, atlandı", flush=True)
                continue
            e = levels[g]
            M["cSD"].RHS = k
            M["cPSI"].RHS = -1e9 if e is None else e
            sol, det, info = lex_solve(M, ["dist", "psi", "sd"])
            rows.append(kayit(CASE_ID, "eps", k, g, e, sol, info, M["uf"]))
            ara_kayit()
            if sol is not None:
                yaz_detay(CASE_ID, f"_k{k}_g{g}", det)
                print(f"  k={k} g={g:>2} e={'—' if e is None else f'{e:.6f}'}  Dist={sol[0]:9.2f}  ψ={sol[1]:8.5f}  "
                      f"SD={sol[2]:.0f}  ilk aşama={info['rt1']:.1f}s  toplam={info['rt']:.1f}s  [{rows[-1]['Status']}]",
                      flush=True)
            else:
                print(f"  k={k} g={g:>2} → {rows[-1]['Status']}  toplam={info['rt']:.1f}s", flush=True)
        M["cPSI"].RHS = -1e9; M["cSD"].RHS = len(M["T"]) - 1
        df = pd.DataFrame(rows); df.to_csv(res_path, index=False, encoding="utf-8-sig")
        print(f"  Seçili alt problemler tamamlandı: {len(_only)} | süre: {time.perf_counter()-t_test:.1f}s", flush=True)
        return df

    # 2) ε dilimleri
    n_cozulen = n_atlanan = 0
    k_all = list(range(sd_lo, sd_hi + 1))
    if ARGS.k_slices:
        k_sel = set(_aralik(ARGS.k_slices)); k_all = [k for k in k_all if k in k_sel]
        print(f"  Bu koşuda çözülecek SD dilimleri: {k_all}", flush=True)
    ara_kayit()
    for k in k_all:
        M["cSD"].RHS = k
        g = 0
        _ek = eski[(eski.Tip == "eps") & (pd.to_numeric(eski.k_SD, errors="coerce") == k)] if len(eski) else eski
        if len(_ek):
            # Çözümsüz kalan ama UYGUNSUZ olmayan kayıtlar (kesilen/süre sınırında çözüm bulamayan)
            # dilim sonu sayılmaz; atılır ve yeniden çözülür.
            _ek = _ek[~(_ek.Dist.isna() & ~_ek.Status.astype(str).str.startswith("INFEASIBLE"))]
        if len(_ek):
            _ek = _ek.sort_values("g")
            for _, r0 in _ek.iterrows():
                rows.append(r0.to_dict())
            if _ek.Dist.isna().any():
                print(f"  k={k}: önceki koşuda tamamlanmış (uygunsuz seviyeye ulaşılmış), atlandı", flush=True)
                continue
            _last = _ek.iloc[-1]; _g0 = int(_last.g)
            g = next((j for j in range(_g0 + 1, len(levels)) if levels[j] > float(_last.Psi) + 1e-7), len(levels))
            print(f"  k={k}: önceki koşudan {len(_ek)} alt problem alındı, g={g}'den devam", flush=True)
            n_cozulen += 0
        while g < len(levels):
            e = levels[g]
            M["cPSI"].RHS = -1e9 if e is None else e
            sol, det, info = lex_solve(M, ["dist", "psi", "sd"]); n_cozulen += 1
            rows.append(kayit(CASE_ID, "eps", k, g, e, sol, info, M["uf"]))
            ara_kayit()
            if sol is None:
                print(f"  k={k} g={g:>2} e={e if e is None else round(e,4)}  → {rows[-1]['Status']} (dilim sonu)", flush=True)
                n_atlanan += len(levels) - g - 1
                break
            yaz_detay(CASE_ID, f"_k{k}_g{g}", det)
            nxt = next((j for j in range(g + 1, len(levels)) if levels[j] > sol[1] + 1e-7), len(levels))
            n_atlanan += nxt - g - 1
            print(f"  k={k} g={g:>2} e={'—' if e is None else f'{e:.4f}'}  Dist={sol[0]:9.2f}  ψ={sol[1]:8.4f}  "
                  f"SD={sol[2]:.0f}  t={info['rt']:.1f}s  [{rows[-1]['Status']}]  → sonraki g={nxt}", flush=True)
            g = nxt
        M["cPSI"].RHS = -1e9

    df = pd.DataFrame(rows)
    df.to_csv(res_path, index=False, encoding="utf-8-sig")
    front = baskin_olmayan(df); front.insert(0, "TestNo", CASE_ID)
    front.to_csv(os.path.join(DIR_OUT["Solutions"], f"epsilon_front_test{CASE_ID}{_tag}.csv"),
                 index=False, encoding="utf-8-sig")
    print(f"  Çözülen ε alt problemi: {n_cozulen} | atlanan (AUGMECON2): {n_atlanan} | "
          f"cephe: {len(front)} | süre: {time.perf_counter()-t_test:.1f}s", flush=True)
    return df


def _aralik(s):
    out = []
    for part in s.split(","):
        a_, _, b_ = part.partition("-"); out += list(range(int(a_), int(b_ or a_) + 1))
    return out


if __name__ == "__main__":
    t0 = time.perf_counter()
    for cid in _aralik(ARGS.tests):
        try:
            run_test(cid)
        except Exception as ex:
            import traceback; traceback.print_exc()
            print(f"  ✗ Test {cid} HATA: {ex}")
    print(f"\nToplam süre: {time.perf_counter()-t0:.1f}s  |  Çıktılar: {DIR_OUT['Solutions']}")
