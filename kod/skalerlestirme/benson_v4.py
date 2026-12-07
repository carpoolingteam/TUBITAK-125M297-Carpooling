# -*- coding: utf-8 -*-
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

import os
import csv
import time
import itertools
import pandas as pd
import gurobipy as gp
from gurobipy import GRB
import numpy as np
import argparse

_ap = argparse.ArgumentParser(description="Benson (v4) — yeni uyum verisi")
_ap.add_argument("--tests",      default="1-8")
_ap.add_argument("--part",       default="1/1", help="k/M: alt problemleri M bilgisayara sırayla dağıtır")
_ap.add_argument("--uyum_dir",   default="ANP", help="uyum_matrisi_{n}x{n}.csv klasörü; '.' = proje klasörü")
_ap.add_argument("--grid_mode",  default="payoff", choices=["payoff", "sabit"],
                 help="payoff: referans noktaları her test için ideal–nadir aralığında (önerilen); "
                      "sabit: v3'teki {0.10,0.40,0.70} normalize seviyeleri")
_ap.add_argument("--psi_star_file", default=None,
                 help="ψ'nin bireysel optimumunu (ψ*) bu dosyadan al (ör. Solutions_Cheby10_v4/ideal_nokta_ozet.csv, "
                      "sütun ideal_Z2_minpuan). ψ-önce payoff'ta 1. aşama (ψ max) çözülmez; ψ ≥ ψ* sabitlenip "
                      "mesafe ve SD sözlükbilimsel tamamlanır.")
_ap.add_argument("--payoff_time_limit", type=float, default=None,
                 help="Yalnızca payoff (ideal/nadir) çözümlerinin her aşaması için süre sınırı (s). "
                      "Verilmezse --time_limit kullanılır. Alt problemlerin süre sınırını etkilemez.")
_ap.add_argument("--time_limit", type=float, default=86400)
_ap.add_argument("--threads",    type=int,   default=0)
_ap.add_argument("--skip_done",  type=int,   default=1)
_ap.add_argument("--out_suffix", default="_v4")
ARGS, _ = _ap.parse_known_args()

# ============================================================
# 0) GENEL AYARLAR
# ============================================================
USE_V2 = False
V2_TAG = "_v2" if USE_V2 else ""

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

DIR_CAR_OWNER = os.path.join(PROJECT_DIR, "Car_Owner")
DIR_SCHEDULE  = os.path.join(PROJECT_DIR, "Schedule")
DIR_DIST      = os.path.join(PROJECT_DIR, "Distance_Matrix")

_S = "_Benson" + ARGS.out_suffix
DIR_RUNTIME   = os.path.join(PROJECT_DIR, "Runtime"   + _S)
DIR_ROTALAR   = os.path.join(PROJECT_DIR, "Rotalar"   + _S)
DIR_ATAMALAR  = os.path.join(PROJECT_DIR, "Atamalar"  + _S)
DIR_FVT       = os.path.join(PROJECT_DIR, "Fvt"       + _S)
DIR_PUANLAR   = os.path.join(PROJECT_DIR, "Puanlar"   + _S)
DIR_SOLUTIONS = os.path.join(PROJECT_DIR, "Solutions" + _S)

for _d in [DIR_RUNTIME, DIR_ROTALAR, DIR_ATAMALAR, DIR_FVT, DIR_PUANLAR, DIR_SOLUTIONS]:
    os.makedirs(_d, exist_ok=True)

# ============================================================
# 1) NORMALİZASYON KATSAYILARI
#
#   f1_norm = W_DIST(case) * dist
#   f2_norm = W_PUAN * min_puan + SABIT
#   f3_norm = W_SD   * SD
#
#   Benson formülasyonu:
#     max  l1 + l2 + l3
#     s.t. f_i_norm(x) + l_i = f_i^0,   i = 1,2,3
#          l_i >= 0,  x ∈ X
# ============================================================
WEIGHT_FILE = os.path.join(PROJECT_DIR, "normalize_obj_weight.csv")
weight_df   = pd.read_csv(WEIGHT_FILE, index_col=0)

def get_w_dist(case_id: int) -> float:
    # NOT (depo): Raporlanan sonuçlar bu satırla üretilmiştir. normalize_obj_weight.csv dosyasında
    # satır etiketleri 0'dan başladığından (0 → Test 1), bu satır Test t için t+1. testin paylaşımsız
    # mesafesini döndürür. Bu yalnızca mesafe amacının ölçeğini etkiler; Pareto etkinliği ve
    # performans göstergeleri etkilenmez (Rapor, Bölüm 3.4.1 dipnotu). Kendi testin değeri için:
    # return float(weight_df.loc[case_id - 1, "weight_distance"])
    return float(weight_df.loc[case_id, "weight_distance"])

# v4: ψ = min_{i∈I+} φ_i / n_i (günlük ortalama uyum) ∈ [-4, 4] → f2 = -ψ/8 + 0.5 ∈ [0, 1]
W_PUAN = -1.0 / 8.0
W_SD   =  0.25
SABIT  =  0.5

# ============================================================
# 2) REFERANS NOKTA KOMBİNASYONLARI
#    Her amaç için {0.10, 0.40, 0.70} → 3×3×3 = 27 kombinasyon
# ============================================================
REF_LEVELS = [0.10, 0.40, 0.70]                    # grid_mode = sabit
# v4 (grid_mode = payoff): f_i^0 = z*_i + λ_g (z^N_i − z*_i),  λ ∈ {1/3, 2/3, 1}
#   z* = ideal, z^N = nadir tahmini (sözlükbilimsel payoff tablosu), normalize ölçekte.
#   Referans noktası gerçekleşebilir amaç aralığında seçildiği için Benson alt problemleri
#   büyük ölçüde uygulanabilir olur (v3'te 216 alt problemin yalnızca 36'sı uygulanabilirdi).
LAMBDAS    = [1/3, 2/3, 1.0]
G_GRID     = list(itertools.product(range(3), range(3), range(3)))   # (g1,g2,g3) indeksleri


# ============================================================
# ÖZET CSV UPSERT
# ============================================================
def upsert_solution_summary(res: dict, out_csv: str) -> None:
    cols = ["TestNo", "g1", "g2", "g3", "f1_0", "f2_0", "f3_0", "Status",
            "Dist", "MinPuan", "SD",
            "f1_norm", "f2_norm", "f3_norm",
            "l1", "l2", "l3",
            "ObjVal", "ObjBound", "Runtime", "MIPGap", "NodeCount", "UyumDosyasi"]

    new_row = pd.DataFrame([{c: res.get(c) for c in cols}], columns=cols)

    if os.path.exists(out_csv):
        df_old = pd.read_csv(out_csv)
        for c in cols:
            if c not in df_old.columns:
                df_old[c] = np.nan

        for col in ["TestNo", "g1", "g2", "g3"]:
            df_old[col]  = pd.to_numeric(df_old[col],  errors="coerce")
            new_row[col] = pd.to_numeric(new_row[col], errors="coerce")

        mask = ((df_old["TestNo"] == float(new_row.loc[0, "TestNo"])) &
                (df_old["g1"] == float(new_row.loc[0, "g1"])) &
                (df_old["g2"] == float(new_row.loc[0, "g2"])) &
                (df_old["g3"] == float(new_row.loc[0, "g3"])))
        if mask.any():
            df_old = df_old.loc[~mask].copy()

        df_new = pd.concat([df_old[cols], new_row], ignore_index=True)
    else:
        df_new = new_row.copy()

    df_new = df_new[cols].copy()
    df_new["TestNo"] = pd.to_numeric(df_new["TestNo"], errors="coerce")
    df_new = df_new.sort_values(["TestNo", "g1", "g2", "g3"],
                                kind="mergesort").reset_index(drop=True)

    for c in ["Dist", "MinPuan", "SD", "f1_norm", "f2_norm", "f3_norm",
              "l1", "l2", "l3", "ObjVal", "ObjBound", "Runtime", "MIPGap"]:
        df_new[c] = pd.to_numeric(df_new[c], errors="coerce").round(8)

    df_new.to_csv(out_csv, index=False, encoding="utf-8-sig")


# ============================================================
# TEK BİR (CASE_ID, f1^0, f2^0, f3^0) ÇÖZÜMÜ
# ============================================================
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


def solve_one_case(CASE_ID: int, f1_0: float, f2_0: float, f3_0: float,
                   write_outputs: bool = True, gidx=(None, None, None), payoff_order=None) -> dict:

    BASE_TAG = f"test{CASE_ID}"
    REF_TAG  = (f"_g{gidx[0]}{gidx[1]}{gidx[2]}" if gidx[0] is not None
                else f"_r{f1_0}_{f2_0}_{f3_0}".replace(".", "p"))

    CAR_OWNER_FILE = os.path.join(DIR_CAR_OWNER, f"car_owner_{BASE_TAG}{V2_TAG}.csv")
    SCHEDULE_FILE  = os.path.join(DIR_SCHEDULE,  f"schedule_{BASE_TAG}{V2_TAG}.csv")
    DIST_FILE      = os.path.join(DIR_DIST,       f"distance_matrix_{BASE_TAG}{V2_TAG}.csv")

    W_DIST = get_w_dist(CASE_ID)

    # ── Veri Oku ─────────────────────────────────────────────
    dij_df = pd.read_csv(DIST_FILE, index_col=0)
    dij_df.columns = dij_df.columns.astype(int)
    dij_df.index   = dij_df.index.astype(int)
    dij_df = dij_df.astype(float)

    n = max(sorted(dij_df.index.tolist())) - 1
    d = {(i, j): float(dij_df.loc[i, j])
         for i in dij_df.index for j in dij_df.columns}

    car_raw = pd.read_csv(CAR_OWNER_FILE, header=None)
    if car_raw.shape[1] == 1:
        Ov = car_raw.copy(); Ov.columns = ["O"]; Ov.index = range(0, len(Ov))
    else:
        Ov = car_raw.copy(); Ov.columns = ["i", "O"]
        Ov["i"] = Ov["i"].astype(int); Ov = Ov.set_index("i")
    Ov["O"] = Ov["O"].astype(int)

    Sit = pd.read_csv(SCHEDULE_FILE, index_col=0)
    Sit.columns = Sit.columns.astype(int)
    Sit.index   = Sit.index.astype(int)
    Sit = Sit.astype(int)

    # ── Uyum matrisi (v4) ────────────────────────────────────
    UYUM_FILE = os.path.join(PROJECT_DIR, ARGS.uyum_dir, f"uyum_matrisi_{n}x{n}.csv")
    C = pd.read_csv(UYUM_FILE, index_col=0)
    C.index = [int(float(x)) for x in C.index]; C.columns = [int(float(x)) for x in C.columns]
    if C.shape != (n, n) or sorted(C.index) != list(range(1, n + 1)):
        raise ValueError(f"{UYUM_FILE}: boyut/etiket hatası {C.shape}")
    c = {(i, p): float(C.at[i, p]) for i in range(1, n + 1) for p in range(1, n + 1) if i != p}
    if any(not np.isfinite(x) or abs(x) > 1 + 1e-9 for x in c.values()):
        raise ValueError(f"{UYUM_FILE}: geçersiz c değeri")

    # ── Model ────────────────────────────────────────────────
    model = gp.Model(f"benson_{BASE_TAG}{REF_TAG}")
    model.setParam("OutputFlag", 0)
    model.setParam("MIPGap",     0.0)
    model.setParam("MIPGapAbs",  0.0)
    model.setParam("TimeLimit",  ARGS.payoff_time_limit
                   if (payoff_order is not None and ARGS.payoff_time_limit) else ARGS.time_limit)
    if ARGS.threads > 0:
        model.setParam("Threads", ARGS.threads)

    I  = list(range(1, n + 1))
    V  = list(range(1, n + 1))
    I0 = [0] + I
    I1 = I + [n + 1]
    T  = sorted(Sit.columns.tolist())

    # ── Değişkenler ──────────────────────────────────────────
    Wvt   = model.addVars(V, T, vtype=GRB.BINARY, name="W_vt")
    Yijvt = model.addVars(
        ((i, j, v, t) for i in I0 for j in I1 for v in V for t in T if i != j),
        vtype=GRB.BINARY, name="Y_i_j_v_t")

    # DÜZELTME: uivt — t indeksi eklendi (MTZ her gün bağımsız)
    uivt  = model.addVars(I, V, T, lb=0.0, vtype=GRB.CONTINUOUS, name="U_ivt")

    fvt      = model.addVars(V, T, vtype=GRB.BINARY,     name="f")
    SD       = model.addVar(lb=0.0, ub=GRB.INFINITY, vtype=GRB.CONTINUOUS, name="SD")
    dist     = model.addVar(lb=0.0, vtype=GRB.CONTINUOUS, name="dist")
    a_ivt    = model.addVars(I, V, T, vtype=GRB.BINARY,  name="a_ivt")

    x_ipvt_keys = [(i, p, v, t)
                   for i in I for p in I for v in V for t in T if i != p]
    x_ipvt   = model.addVars(x_ipvt_keys, vtype=GRB.BINARY, name="x_ipvt")

    # DÜZELTME: lb=-GRB.INFINITY — negatif puanlara izin ver
    puan_i   = model.addVars(I, lb=-GRB.INFINITY, vtype=GRB.CONTINUOUS, name="puan_i")
    min_puan = model.addVar(lb=-GRB.INFINITY,      vtype=GRB.CONTINUOUS, name="min_puan")

    # Benson iyileşme değişkenleri (lb=0 doğru — iyileşme negatif olamaz)
    l1 = model.addVar(lb=0.0, vtype=GRB.CONTINUOUS, name="l1")
    l2 = model.addVar(lb=0.0, vtype=GRB.CONTINUOUS, name="l2")
    l3 = model.addVar(lb=0.0, vtype=GRB.CONTINUOUS, name="l3")

    # ── Yapısal Kısıtlar ─────────────────────────────────────

    # cons2: Her yolcu çalışma gününde tam bir araca binmeli
    for i in I:
        for t in T:
            model.addConstr(
                gp.quicksum(Yijvt[i, j, v, t] for j in I1 for v in V if i != j)
                == Sit.loc[i, t], name=f"cons2_i{i}_t{t}")

    # cons8/4/3/1: Araç kısıtları
    for v in V:
        for t in T:
            model.addConstr(Wvt[v, t] <= Ov.loc[v, "O"],             name=f"cons8_v{v}_t{t}")
            model.addConstr(
                gp.quicksum(Yijvt[i, n+1, v, t] for i in I) == Wvt[v, t],
                name=f"cons4_v{v}_t{t}")
            model.addConstr(Yijvt[0, v, v, t] == Wvt[v, t],          name=f"cons3_v{v}_t{t}")
            flow_sum = gp.quicksum(Yijvt[i, j, v, t]
                                   for i in I0 for j in I1 if i != j)
            model.addConstr(Wvt[v, t] <= flow_sum,                    name=f"cons1left_v{v}_t{t}")
            model.addConstr(flow_sum  <= 6 * Wvt[v, t],               name=f"cons1right_v{v}_t{t}")

    # cons7: Ardışık gün geçişi — SD her araç için ayrı üst sınır
    for v in V:
        for t in T[:-1]:
            model.addConstr(
                2 - 2*(1 - fvt[v, t]) <= Wvt[v, t] + Wvt[v, t+1],
                name=f"cons7left_v{v}_t{t}")
            model.addConstr(
                Wvt[v, t] + Wvt[v, t+1] <= 1 + fvt[v, t],
                name=f"cons7right_v{v}_t{t}")
        model.addConstr(
            gp.quicksum(fvt[v, t] for t in T[:-1]) <= SD,
            name=f"cons7_SD_v{v}")

    # cons5: Akış dengesi
    for p in I:
        for v in V:
            for t in T:
                in_flow  = gp.quicksum(Yijvt[i, p, v, t] for i in I0 if i != p)
                out_flow = gp.quicksum(Yijvt[p, j, v, t] for j in I1 if j != p)
                model.addConstr(in_flow == out_flow, name=f"cons5_p{p}_v{v}_t{t}")

    # cons6: MTZ alt tur engelleme — DÜZELTME: uivt[i,v,t] kullanıldı
    for v in V:
        for t in T:
            for i in I:
                for j in I:
                    if i != j:
                        model.addConstr(
                            uivt[i, v, t] - uivt[j, v, t]
                            + len(I1) * Yijvt[i, j, v, t] <= len(I1) - 1,
                            name=f"cons6_i{i}_j{j}_v{v}_t{t}")

    # a_ivt bağlantısı
    for i in I:
        for v in V:
            for t in T:
                model.addConstr(
                    a_ivt[i, v, t] == gp.quicksum(
                        Yijvt[i, j, v, t] for j in I1 if i != j),
                    name=f"link_a_i{i}_v{v}_t{t}")

    # x_ipvt linearizasyon
    for i in I:
        for p in I:
            if i != p:
                for v in V:
                    for t in T:
                        model.addConstr(x_ipvt[i,p,v,t] <= a_ivt[i,v,t],
                                        name=f"xip_ub1_i{i}_p{p}_v{v}_t{t}")
                        model.addConstr(x_ipvt[i,p,v,t] <= a_ivt[p,v,t],
                                        name=f"xip_ub2_i{i}_p{p}_v{v}_t{t}")
                        model.addConstr(x_ipvt[i,p,v,t] >= a_ivt[i,v,t] + a_ivt[p,v,t] - 1,
                                        name=f"xip_lb_i{i}_p{p}_v{v}_t{t}")

    # Mesafe
    model.addConstr(
        dist == gp.quicksum(d[i, j] * Yijvt[i, j, v, t]
                            for i in I0 for j in I1 for v in V for t in T if i != j),
        name="calc_distance")

    # Kişi bazlı uyum puanı
    for i in I:
        model.addConstr(
            puan_i[i] == gp.quicksum(
                c.get((i, p), 0.0) * x_ipvt[i, p, v, t]
                for p in I for v in V for t in T if i != p),
            name=f"puan_i{i}")

    # Maximin — v4: ψ = min_{i∈I+} φ_i / n_i  →  n_i · ψ ≤ φ_i
    n_off  = {i: int(sum(Sit.loc[i, t] for t in T)) for i in I}
    I_plus = [i for i in I if n_off[i] >= 1]
    for i in I_plus:
        model.addConstr(n_off[i] * min_puan <= puan_i[i], name=f"minpuan_i{i}")

    def _gercek():
        ps = float(min(puan_i[i].X / n_off[i] for i in I_plus))
        sd = float(max(sum(round(fvt[vv, tt].X) for tt in T[:-1]) for vv in V))
        return float(dist.X), ps, sd

    # ── v4: sözlükbilimsel payoff çözümü (ideal / nadir tahmini) ──
    if payoff_order is not None:
        ex = {"dist": (dist, GRB.MINIMIZE), "psi": (min_puan, GRB.MAXIMIZE), "sd": (SD, GRB.MINIMIZE)}
        rt = 0.0; st0 = None; bnd = None
        _ps = psi_star_oku(CASE_ID) if payoff_order[0] == "psi" else None
        if _ps is not None:
            # ψ max aşaması atlanır: ψ ≥ ψ* sabitlenir
            model.addConstr(min_puan >= _ps - 1e-6 * max(1.0, abs(_ps)))
            payoff_order = payoff_order[1:]
            print(f"  (ψ* = {_ps:.6f} dosyadan alındı; ψ max aşaması atlandı)", flush=True)
        for s_, key in enumerate(payoff_order):
            var, sense = ex[key]
            model.setObjective(var, sense); model.optimize(); rt += model.Runtime
            if s_ == 0:
                st0 = model.Status; bnd = model.ObjBound if model.SolCount else None
            if model.SolCount == 0:
                raise RuntimeError(f"payoff {payoff_order} çözülemedi (status {model.Status})")
            v_ = model.ObjVal
            if s_ < len(payoff_order) - 1:
                tol = 1e-6 * max(1.0, abs(v_))
                model.addConstr(var <= v_ + tol if sense == GRB.MINIMIZE else var >= v_ - tol)
        dv, pv, sv = _gercek()
        _ord = "-".join((["psi"] if _ps is not None else []) + list(payoff_order))
        return {"order": _ord, "Dist": dv, "Psi": pv, "SD": sv,
                "Status1": st0, "Bound1": bnd, "Runtime": rt}

    # ── Benson Kısıtları ─────────────────────────────────────
    # f_i_norm(x) + l_i = f_i^0
    model.addConstr(W_DIST * dist                   + l1 == f1_0, name="benson_f1")
    model.addConstr(W_PUAN * min_puan + SABIT        + l2 == f2_0, name="benson_f2")
    model.addConstr(W_SD   * SD                     + l3 == f3_0, name="benson_f3")

    # ── Amaç: maximize l1 + l2 + l3 ─────────────────────────
    model.setObjective(l1 + l2 + l3, GRB.MAXIMIZE)

    # ── Çöz ──────────────────────────────────────────────────
    t0 = time.perf_counter()
    model.optimize()
    t1 = time.perf_counter()

    runtime_solver = float(getattr(model, "Runtime", t1 - t0))

    status_map = {
        GRB.OPTIMAL:     "OPTIMAL",
        GRB.SUBOPTIMAL:  "SUBOPTIMAL",
        GRB.TIME_LIMIT:  "TIME_LIMIT",
        GRB.INTERRUPTED: "INTERRUPTED",
        GRB.INFEASIBLE:  "INFEASIBLE",
        GRB.INF_OR_UNBD: "INFEASIBLE",   # v4: l_i ≥ 0 ve amaçlar sınırlı → sınırsız olamaz
        GRB.UNBOUNDED:   "UNBOUNDED",
    }
    status_txt = status_map.get(model.Status, str(model.Status))

    dist_val = min_puan_val = sd_val = obj_val = mip_gap = obj_bound = None
    f1_norm_val = f2_norm_val = f3_norm_val = None
    l1_val = l2_val = l3_val = None

    if model.SolCount > 0:
        dist_val, min_puan_val, sd_val = _gercek()   # v4: çözümden gerçek değerler
        obj_val      = float(model.ObjVal)
        mip_gap      = float(model.MIPGap)
        obj_bound    = float(model.ObjBound)
        f1_norm_val  = W_DIST * dist_val
        f2_norm_val  = W_PUAN * min_puan_val + SABIT
        f3_norm_val  = W_SD   * sd_val
        l1_val       = float(l1.X)
        l2_val       = float(l2.X)
        l3_val       = float(l3.X)

    # IIS dosyası oluşturulmaz

    # ── Çıktı Dosyaları ──────────────────────────────────────
    if write_outputs and model.SolCount > 0:
        runtime_path = os.path.join(DIR_RUNTIME,  f"runtime{CASE_ID}{REF_TAG}_benson.csv")
        rotalar_path = os.path.join(DIR_ROTALAR,  f"rotalar{CASE_ID}{REF_TAG}_benson.csv")
        fvt_path     = os.path.join(DIR_FVT,      f"fvt{CASE_ID}{REF_TAG}_benson.csv")
        wvt_path     = os.path.join(DIR_ATAMALAR, f"wvt{CASE_ID}{REF_TAG}_benson.csv")
        puanlar_path = os.path.join(DIR_PUANLAR,  f"puanlar{CASE_ID}{REF_TAG}_benson.csv")

        with open(runtime_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["Runtime (seconds)"])
            w.writerow([f"{runtime_solver:.4f}"])

        with open(rotalar_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["v", "t", "i", "j"])
            for (i, j, v, t) in Yijvt.keys():
                if Yijvt[i, j, v, t].X > 0.5:
                    w.writerow([v, t, i, j])

        with open(fvt_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["v", "t", "fvt"])
            for v in V:
                for t in T:
                    if fvt[v, t].X > 0.5:
                        w.writerow([v, t, int(round(fvt[v, t].X))])

        with open(wvt_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["v", "t", "Wvt"])
            for v in V:
                for t in T:
                    if Wvt[v, t].X > 0.5:
                        w.writerow([v, t, int(round(Wvt[v, t].X))])

        with open(puanlar_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["Kisi", "UyumPuani", "OfisGunu", "OrtalamaUyum"])
            for i in I:
                w.writerow([i, round(puan_i[i].X, 6), n_off[i],
                            round(puan_i[i].X / n_off[i], 6) if n_off[i] else ""])

    return {
        "TestNo":  CASE_ID,
        "g1": gidx[0], "g2": gidx[1], "g3": gidx[2],
        "f1_0": f1_0, "f2_0": f2_0, "f3_0": f3_0,
        "Status":   status_txt,
        "Dist":     dist_val,
        "MinPuan":  min_puan_val,
        "SD":       sd_val,
        "f1_norm":  f1_norm_val,
        "f2_norm":  f2_norm_val,
        "f3_norm":  f3_norm_val,
        "l1": l1_val, "l2": l2_val, "l3": l3_val,
        "ObjVal":   obj_val,
        "ObjBound": obj_bound,
        "Runtime":  runtime_solver,
        "MIPGap":   mip_gap,
        "NodeCount": float(getattr(model, "NodeCount", float("nan"))),
        "UyumDosyasi": os.path.relpath(UYUM_FILE, PROJECT_DIR),
    }


# ============================================================
# BATCH RUNNER — test 1–8 × 27 referans nokta = 216 çözüm
# ============================================================
def fmt_elapsed(seconds: float) -> str:
    seconds = int(seconds)
    h, rem  = divmod(seconds, 3600)
    m, s    = divmod(rem, 60)
    if h:   return f"{h}sa {m:02d}dak {s:02d}s"
    elif m: return f"{m}dak {s:02d}s"
    else:   return f"{s}s"


if __name__ == "__main__":
    def _aralik(s):
        out = []
        for part in s.split(","):
            a_, _, b_ = part.partition("-"); out += list(range(int(a_), int(b_ or a_) + 1))
        return out
    TESTS = _aralik(ARGS.tests)
    _k, _M = (int(x) for x in ARGS.part.split("/"))
    _part_tag = "" if _M == 1 else f"_part{_k}of{_M}"
    out_csv     = os.path.join(DIR_SOLUTIONS, f"cozum_ozetleri_benson{_part_tag}.csv")
    PAYOFF_CSV  = os.path.join(DIR_SOLUTIONS, "benson_payoff.csv")

    MY_JOBS = [(cid, g) for cid in TESTS for g in G_GRID]
    MY_JOBS = {job for j, job in enumerate(MY_JOBS) if j % _M == _k - 1}
    if ARGS.skip_done and os.path.exists(out_csv):
        _d = pd.read_csv(out_csv)
        _done = {(int(r.TestNo), (int(r.g1), int(r.g2), int(r.g3)))
                 for r in _d.itertuples() if str(r.Status) in ("OPTIMAL", "INFEASIBLE")
                 and pd.notna(r.g1)}
        MY_JOBS -= _done
    total       = len(MY_JOBS)

    def referans_noktalari(case_id):
        """(g1,g2,g3) → (f1^0,f2^0,f3^0) normalize ölçekte."""
        W_DIST_ = get_w_dist(case_id)
        if ARGS.grid_mode == "sabit":
            return {g: tuple(REF_LEVELS[x] for x in g) for g in G_GRID}, None
        pay = pd.read_csv(PAYOFF_CSV) if os.path.exists(PAYOFF_CSV) else pd.DataFrame()
        pay_t = pay[pay.TestNo == case_id] if len(pay) else pay
        if len(pay_t) < 3:      # payoff yoksa çöz ve kaydet (her test için bir kez)
            rows = []
            for order in (["dist", "psi", "sd"], ["psi", "dist", "sd"], ["sd", "dist", "psi"]):
                r = solve_one_case(case_id, 0, 0, 0, write_outputs=False, payoff_order=order)
                r["TestNo"] = case_id; rows.append(r)
                print(f"  payoff {r['order']:<12} Dist={r['Dist']:.2f}  ψ={r['Psi']:.4f}  SD={r['SD']:.0f}  "
                      f"t={r['Runtime']:.1f}s", flush=True)
            pay_t = pd.DataFrame(rows)
            pd.concat([pay[pay.TestNo != case_id] if len(pay) else pay, pay_t]).to_csv(
                PAYOFF_CSV, index=False, encoding="utf-8-sig")
        F = np.column_stack([W_DIST_ * pay_t.Dist, W_PUAN * pay_t.Psi + SABIT, W_SD * pay_t.SD])
        z_id, z_nd = F.min(axis=0), F.max(axis=0)
        ref = {g: tuple(float(z_id[i] + LAMBDAS[g[i]] * (z_nd[i] - z_id[i])) for i in range(3))
               for g in G_GRID}
        return ref, (z_id, z_nd)
    run_no      = 0
    all_results = []
    solve_times = []
    batch_start = time.perf_counter()

    print(f"\n{'#'*65}")
    print(f"  BENSON METODU BATCH BAŞLATILDI")
    print(f"  max Σl_i  s.t.  f_i_norm(x) + l_i = f_i^0,  l_i >= 0")
    print(f"  f1=W_DIST*dist  f2=W_PUAN*min_puan+0.5  f3=W_SD*SD")
    print(f"  Referans: {ARGS.grid_mode}  (payoff: λ ∈ {{1/3, 2/3, 1}}^3)  = 27 kombinasyon/test")
    print(f"  Testler : {ARGS.tests}  |  Pay: {ARGS.part}  |  Bu bilgisayarda: {total} | uyum: {ARGS.uyum_dir}")
    print(f"{'#'*65}\n")

    for case_id in TESTS:
        if not any(j[0] == case_id for j in MY_JOBS):
            continue
        w_dist       = get_w_dist(case_id)
        REF, _rng    = referans_noktalari(case_id)
        if _rng is not None:
            print(f"  ideal (norm) = {np.round(_rng[0], 4)}  nadir (norm) = {np.round(_rng[1], 4)}", flush=True)
        test_start   = time.perf_counter()
        test_results = []

        print(f"\n{'='*65}")
        print(f"  TEST {case_id}/8   W_DIST={w_dist:.10f}")
        print(f"{'='*65}")

        for g in G_GRID:
            if (case_id, g) not in MY_JOBS:
                continue
            f1_0, f2_0, f3_0 = REF[g]
            run_no      += 1
            solve_start  = time.perf_counter()

            try:
                res = solve_one_case(case_id, f1_0, f2_0, f3_0, write_outputs=True, gidx=g)
            except Exception as e:
                import traceback; traceback.print_exc()
                res = {
                    "TestNo": case_id, "g1": g[0], "g2": g[1], "g3": g[2],
                    "f1_0": f1_0, "f2_0": f2_0, "f3_0": f3_0,
                    "Status": f"ERROR:{e}",
                    "Dist": None, "MinPuan": None, "SD": None,
                    "f1_norm": None, "f2_norm": None, "f3_norm": None,
                    "l1": None, "l2": None, "l3": None,
                    "ObjVal": None, "Runtime": None, "MIPGap": None,
                }

            solve_end     = time.perf_counter()
            elapsed_this  = solve_end - solve_start
            elapsed_total = solve_end - batch_start

            solve_times.append(elapsed_this)
            if len(solve_times) > 10:
                solve_times.pop(0)
            avg = sum(solve_times) / len(solve_times)
            eta = avg * (total - run_no) if run_no < total else 0.0

            all_results.append(res)
            test_results.append(res)
            upsert_solution_summary(res, out_csv)

            icon = "✓" if res["Status"] == "OPTIMAL"   else \
                   "⏱" if res["Status"] == "TIME_LIMIT" else "✗"
            pct  = run_no / total * 100
            bar_w = 15
            bar  = "█" * int(bar_w * run_no / total) + \
                   "░" * (bar_w - int(bar_w * run_no / total))

            if res["ObjVal"] is not None:
                detail = (f"Σl={res['ObjVal']:.4f}  "
                          f"l=({res['l1']:.3f},{res['l2']:.3f},{res['l3']:.3f})  "
                          f"f=({res['f1_norm']:.3f},{res['f2_norm']:.3f},{res['f3_norm']:.3f})")
            else:
                detail = res["Status"]

            print(f"  {icon} [{run_no:>3}/{total}] ({pct:5.1f}%) [{bar}]  "
                  f"x^0=({f1_0:.2f},{f2_0:.2f},{f3_0:.2f})  {detail}  "
                  f"Bu={fmt_elapsed(elapsed_this)}  "
                  f"Toplam={fmt_elapsed(elapsed_total)}  "
                  f"ETA={fmt_elapsed(eta)}",
                  flush=True)

        # Test grubu özet
        test_elapsed = time.perf_counter() - test_start
        solved  = [r for r in test_results if r["ObjVal"] is not None]
        infeas  = [r for r in test_results if r["Status"] == "INFEASIBLE"]
        unbound = [r for r in test_results if r["Status"] == "UNBOUNDED"]
        tl      = [r for r in test_results if r["Status"] == "TIME_LIMIT"]

        print(f"\n  ┌─ TEST {case_id} ÖZET {'─'*48}┐")
        print(f"  │  Süre: {fmt_elapsed(test_elapsed):<10}  "
              f"Çözüldü: {len(solved):>2}  Uygunsuz: {len(infeas):>2}  "
              f"Sınırsız: {len(unbound):>2}  Süre aşımı: {len(tl):>2}  │")
        if solved:
            ov  = [r["ObjVal"]  for r in solved]
            rtv = [r["Runtime"] for r in solved]
            print(f"  │  Σl   min={min(ov):.4f}  max={max(ov):.4f}  "
                  f"ort={sum(ov)/len(ov):.4f}  "
                  f"Solver min={min(rtv):.1f}s  max={max(rtv):.1f}s  │")
        print(f"  └{'─'*56}┘\n")

    # ── Final Özet ───────────────────────────────────────────
    total_elapsed = time.perf_counter() - batch_start
    solved_all    = [r for r in all_results if r["ObjVal"] is not None]

    print(f"\n{'═'*95}")
    print(f"  BATCH TAMAMLANDI")
    print(f"  Toplam süre : {fmt_elapsed(total_elapsed)}")
    print(f"  Çözülen     : {len(solved_all)} / {total}")
    print(f"  Uygunsuz    : {sum(1 for r in all_results if r['Status']=='INFEASIBLE')}")
    print(f"  Sınırsız    : {sum(1 for r in all_results if r['Status']=='UNBOUNDED')}")
    print(f"  Süre aşımı  : {sum(1 for r in all_results if r['Status']=='TIME_LIMIT')}")
    print(f"{'═'*95}")
    print(f"\n  {'Test':>4}  {'f1^0':>5} {'f2^0':>5} {'f3^0':>5}  {'Status':<10}  "
          f"{'Σl':>8}  {'l1':>7}  {'l2':>7}  {'l3':>7}  "
          f"{'f1':>6}  {'f2':>6}  {'f3':>6}  {'sn':>5}")
    print(f"  {'-'*93}")

    for r in all_results:
        sl_s = f"{r['ObjVal']:.4f}"   if r['ObjVal']  is not None else "—"
        l1_s = f"{r['l1']:.4f}"      if r['l1']      is not None else "—"
        l2_s = f"{r['l2']:.4f}"      if r['l2']      is not None else "—"
        l3_s = f"{r['l3']:.4f}"      if r['l3']      is not None else "—"
        f1_s = f"{r['f1_norm']:.3f}" if r['f1_norm'] is not None else "—"
        f2_s = f"{r['f2_norm']:.3f}" if r['f2_norm'] is not None else "—"
        f3_s = f"{r['f3_norm']:.3f}" if r['f3_norm'] is not None else "—"
        rt_s = f"{r['Runtime']:.1f}" if r['Runtime'] is not None else "—"
        icon = "✓" if r["Status"] == "OPTIMAL"   else \
               "⏱" if r["Status"] == "TIME_LIMIT" else "✗"
        print(f"  {icon} {r['TestNo']:>4}  {r['f1_0']:>5} {r['f2_0']:>5} {r['f3_0']:>5}  "
              f"{r['Status']:<10}  {sl_s:>8}  {l1_s:>7}  {l2_s:>7}  {l3_s:>7}  "
              f"{f1_s:>6}  {f2_s:>6}  {f3_s:>6}  {rt_s:>5}")

    print(f"\n  Özet CSV: {out_csv}")
    print(f"{'═'*95}")
