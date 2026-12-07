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

# ============================================================
# 0) GENEL AYARLAR  (v4: komut satırından)
# ============================================================
_ap = argparse.ArgumentParser(description="Augmented Weighted Chebyshev (v4) — 10 kişi (Test 1–8)")
_ap.add_argument("--tests",       default="1-8", help="ör. 1-8 veya 4,8 (bilgisayarlara test bazında dağıtın)")
_ap.add_argument("--uyum_dir",    default="ANP", help="uyum_matrisi_{n}x{n}.csv klasörü (proje klasörüne göre); '.' = proje klasörü")
_ap.add_argument("--ideal_time",  type=float, default=86400, help="her tekil ideal nokta çözümü için süre sınırı (s)")
_ap.add_argument("--grid_time",   type=float, default=86400, help="her (w1,w2,w3) alt problemi için süre sınırı (s)")
_ap.add_argument("--rho",         type=float, default=1e-3,
                 help="artırılmış Chebyshev katsayısı ρ (zayıf etkin çözümleri önler); 0 = klasik WCS")
_ap.add_argument("--reuse_ideal", type=int,   default=1,
                 help="1: mesafe (Z1) ve SD (Z3) ideal değerleri uyum verisine bağlı olmadığından "
                      "ideal_nokta_ozet.csv'de varsa yeniden çözülmez; yalnızca ψ (Z2) çözülür")
_ap.add_argument("--threads",     type=int,   default=0)
_ap.add_argument("--out_suffix",  default="_v4")
_ap.add_argument("--only", default=None,
                 help='v4.2: yalnızca belirtilen ağırlık bileşimlerini çöz, ör. "1,3,1;1,3,5"')
_ap.add_argument("--ideal_file", default=None,
                 help="v4.2: ideal nokta özet dosyası (ideal_nokta_ozet.csv); verilirse ideal nokta yeniden çözülmez")
ARGS, _ = _ap.parse_known_args()

IDEAL_TIME_LIMIT = ARGS.ideal_time
GRID_TIME_LIMIT  = ARGS.grid_time

USE_V2 = False
V2_TAG = "_v2" if USE_V2 else ""

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

DIR_CAR_OWNER = os.path.join(PROJECT_DIR, "Car_Owner")
DIR_SCHEDULE  = os.path.join(PROJECT_DIR, "Schedule")
DIR_DIST      = os.path.join(PROJECT_DIR, "Distance_Matrix")

_S = "_Cheby10" + ARGS.out_suffix
DIR_RUNTIME   = os.path.join(PROJECT_DIR, "Runtime"   + _S)
DIR_ROTALAR   = os.path.join(PROJECT_DIR, "Rotalar"   + _S)
DIR_ATAMALAR  = os.path.join(PROJECT_DIR, "Atamalar"  + _S)
DIR_FVT       = os.path.join(PROJECT_DIR, "Fvt"       + _S)
DIR_PUANLAR   = os.path.join(PROJECT_DIR, "Puanlar"   + _S)
DIR_SOLUTIONS = os.path.join(PROJECT_DIR, "Solutions" + _S)

for _d in [DIR_RUNTIME, DIR_ROTALAR, DIR_ATAMALAR, DIR_FVT, DIR_PUANLAR, DIR_SOLUTIONS]:
    os.makedirs(_d, exist_ok=True)

# v4: uyum verisi uyum_matrisi_{n}x{n}.csv dosyasından okunur (eski xlsx + kriterler.csv kullanılmaz)

# ============================================================
# 1) NORMALİZASYON KATSAYILARI
#
#   f1_norm = W_DIST(case) * dist
#   f2_norm = W_PUAN * min_puan + SABIT
#   f3_norm = W_SD   * SD
#
#   WCS formülasyonu (Wierzbicki 1980):
#     min  t
#     s.t. w_i * (f_i_norm(x) - z*_i) <= t,   i = 1,2,3
#          x ∈ X
# ============================================================
WEIGHT_FILE = os.path.join(PROJECT_DIR, "normalize_obj_weight.csv")
weight_df   = pd.read_csv(WEIGHT_FILE, index_col=0)

def get_w_dist(case_id: int) -> float:
    return float(weight_df.loc[case_id, "weight_distance"])

# v4: ψ = min_{i∈I+} φ_i / n_i (günlük ortalama uyum) ∈ [-4, 4] → f2 = -ψ/8 + 0.5 ∈ [0, 1]
W_PUAN = -1.0 / 8.0
W_SD   =  0.25
SABIT  =  0.5

IDEAL_FILE     = os.path.join(DIR_SOLUTIONS, "ideal_nokta_ozet.csv")
if ARGS.ideal_file:
    IDEAL_FILE = ARGS.ideal_file if os.path.isabs(ARGS.ideal_file) else os.path.join(PROJECT_DIR, ARGS.ideal_file)
    assert os.path.exists(IDEAL_FILE), f"ideal nokta dosyası bulunamadı: {IDEAL_FILE}"
OLD_IDEAL_FILE = os.path.join(PROJECT_DIR, "ideal_nokta_ozet.csv")   # Z1/Z3 için yeniden kullanılabilir

STATUS_MAP = {
    GRB.OPTIMAL:     "OPTIMAL",
    GRB.SUBOPTIMAL:  "SUBOPTIMAL",
    GRB.TIME_LIMIT:  "TIME_LIMIT",
    GRB.INTERRUPTED: "INTERRUPTED",
    GRB.INFEASIBLE:  "INFEASIBLE",
}

# ============================================================
# 2) AĞIRLIK KOMBİNASYONLARI
# ============================================================
W_LEVELS = [1, 3, 5]
W_GRID = [
    (w1, w2, w3)
    for (w1, w2, w3) in itertools.product(W_LEVELS, W_LEVELS, W_LEVELS)
    if not (w1 == w2 == w3 and (w1, w2, w3) != (1, 1, 1))
]


# ============================================================
# VERİ YÜKLEME YARDIMCISI
# ============================================================
def load_case_data(case_id: int) -> dict:
    base_tag = f"test{case_id}"
    car_owner_file = os.path.join(DIR_CAR_OWNER, f"car_owner_{base_tag}{V2_TAG}.csv")
    schedule_file  = os.path.join(DIR_SCHEDULE,  f"schedule_{base_tag}{V2_TAG}.csv")
    dist_file      = os.path.join(DIR_DIST,       f"distance_matrix_{base_tag}{V2_TAG}.csv")

    dij_df = pd.read_csv(dist_file, index_col=0)
    dij_df.columns = dij_df.columns.astype(int)
    dij_df.index   = dij_df.index.astype(int)
    dij_df = dij_df.astype(float)

    n = max(sorted(dij_df.index.tolist())) - 1
    d = {(i, j): float(dij_df.loc[i, j])
         for i in dij_df.index for j in dij_df.columns}

    car_raw = pd.read_csv(car_owner_file, header=None)
    if car_raw.shape[1] == 1:
        Ov = car_raw.copy()
        Ov.columns = ["O"]
        Ov.index = range(0, len(Ov))
    else:
        Ov = car_raw.copy()
        Ov.columns = ["i", "O"]
        Ov["i"] = Ov["i"].astype(int)
        Ov = Ov.set_index("i")
    Ov["O"] = Ov["O"].astype(int)

    Sit = pd.read_csv(schedule_file, index_col=0)
    Sit.columns = Sit.columns.astype(int)
    Sit.index   = Sit.index.astype(int)
    Sit = Sit.astype(int)

    uyum_file = os.path.join(PROJECT_DIR, ARGS.uyum_dir, f"uyum_matrisi_{n}x{n}.csv")
    C = pd.read_csv(uyum_file, index_col=0)
    C.index = [int(float(x)) for x in C.index]; C.columns = [int(float(x)) for x in C.columns]
    if C.shape != (n, n) or sorted(C.index) != list(range(1, n + 1)):
        raise ValueError(f"{uyum_file}: boyut/etiket hatası {C.shape}")
    c = {(i, p): float(C.at[i, p]) for i in range(1, n + 1) for p in range(1, n + 1) if i != p}
    if any(not np.isfinite(x) or abs(x) > 1 + 1e-9 for x in c.values()):
        raise ValueError(f"{uyum_file}: geçersiz c değeri")

    return {
        "n": n,
        "d": d,
        "Ov": Ov,
        "Sit": Sit,
        "c": c,
        "uyum_file": uyum_file,
    }


# ============================================================
# ORTAK TEMEL MODEL KURUCU (İdeal Nokta & WCS için ortak)
# ============================================================
def build_base_model(model_name: str, data: dict, time_limit: int = 3600):
    n   = data["n"]
    d   = data["d"]
    Ov  = data["Ov"]
    Sit = data["Sit"]
    c   = data["c"]

    model = gp.Model(model_name)
    model.setParam("OutputFlag", 0)
    model.setParam("MIPGap",     0.0)
    model.setParam("MIPGapAbs",  0.0)
    model.setParam("TimeLimit",  time_limit)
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

    uivt  = model.addVars(I, V, T, lb=0.0, vtype=GRB.CONTINUOUS, name="U_ivt")

    fvt      = model.addVars(V, T, vtype=GRB.BINARY, name="f")
    SD       = model.addVar(lb=0.0, ub=GRB.INFINITY, vtype=GRB.CONTINUOUS, name="SD")
    dist     = model.addVar(lb=0.0, vtype=GRB.CONTINUOUS, name="dist")
    a_ivt    = model.addVars(I, V, T, vtype=GRB.BINARY, name="a_ivt")

    x_ipvt_keys = [(i, p, v, t)
                   for i in I for p in I for v in V for t in T if i != p]
    x_ipvt   = model.addVars(x_ipvt_keys, vtype=GRB.BINARY, name="x_ipvt")

    puan_i   = model.addVars(I, lb=-GRB.INFINITY, vtype=GRB.CONTINUOUS, name="puan_i")
    min_puan = model.addVar(lb=-GRB.INFINITY,      vtype=GRB.CONTINUOUS, name="min_puan")

    # ── Yapısal Kısıtlar ─────────────────────────────────────
    for i in I:
        for t in T:
            model.addConstr(
                gp.quicksum(Yijvt[i, j, v, t] for j in I1 for v in V if i != j)
                == Sit.loc[i, t], name=f"cons2_i{i}_t{t}")

    for v in V:
        for t in T:
            model.addConstr(Wvt[v, t] <= Ov.loc[v, "O"], name=f"cons8_v{v}_t{t}")
            model.addConstr(
                gp.quicksum(Yijvt[i, n+1, v, t] for i in I) == Wvt[v, t],
                name=f"cons4_v{v}_t{t}")
            model.addConstr(Yijvt[0, v, v, t] == Wvt[v, t], name=f"cons3_v{v}_t{t}")
            flow_sum = gp.quicksum(Yijvt[i, j, v, t]
                                   for i in I0 for j in I1 if i != j)
            model.addConstr(Wvt[v, t] <= flow_sum,      name=f"cons1left_v{v}_t{t}")
            model.addConstr(flow_sum  <= 6 * Wvt[v, t], name=f"cons1right_v{v}_t{t}")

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

    for p in I:
        for v in V:
            for t in T:
                in_flow  = gp.quicksum(Yijvt[i, p, v, t] for i in I0 if i != p)
                out_flow = gp.quicksum(Yijvt[p, j, v, t] for j in I1 if j != p)
                model.addConstr(in_flow == out_flow, name=f"cons5_p{p}_v{v}_t{t}")

    for v in V:
        for t in T:
            for i in I:
                for j in I:
                    if i != j:
                        model.addConstr(
                            uivt[i, v, t] - uivt[j, v, t]
                            + len(I1) * Yijvt[i, j, v, t] <= len(I1) - 1,
                            name=f"cons6_i{i}_j{j}_v{v}_t{t}")

    for i in I:
        for v in V:
            for t in T:
                model.addConstr(
                    a_ivt[i, v, t] == gp.quicksum(
                        Yijvt[i, j, v, t] for j in I1 if i != j),
                    name=f"link_a_i{i}_v{v}_t{t}")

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

    model.addConstr(
        dist == gp.quicksum(d[i, j] * Yijvt[i, j, v, t]
                            for i in I0 for j in I1 for v in V for t in T if i != j),
        name="calc_distance")

    for i in I:
        model.addConstr(
            puan_i[i] == gp.quicksum(
                c.get((i, p), 0.0) * x_ipvt[i, p, v, t]
                for p in I for v in V for t in T if i != p),
            name=f"puan_i{i}")

    # v4: ψ = min_{i∈I+} φ_i / n_i  →  n_i · ψ ≤ φ_i  (n_i parametre; doğrusal)
    n_off  = {i: int(sum(Sit.loc[i, t] for t in T)) for i in I}
    I_plus = [i for i in I if n_off[i] >= 1]
    for i in I_plus:
        model.addConstr(n_off[i] * min_puan <= puan_i[i], name=f"minpuan_i{i}")

    vars_dict = {
        "n_off": n_off, "I_plus": I_plus,
        "I": I, "V": V, "T": T,
        "Wvt": Wvt, "Yijvt": Yijvt, "fvt": fvt,
        "SD": SD, "dist": dist, "puan_i": puan_i, "min_puan": min_puan,
    }
    return model, vars_dict


# ============================================================
# ADIM 1: HER BİR AMAÇ İÇİN TEKİL ÇÖZÜM VE İDEAL NOKTA HESABI
# ============================================================
def upsert_ideal_summary(case_id: int, raw_ideal: dict, meta: dict, out_csv: str) -> None:
    cols = [
        "TestNo",
        "ideal_Z1_dist", "Z1_Status", "Z1_Runtime", "Z1_MIPGap",
        "ideal_Z2_minpuan", "Z2_Status", "Z2_Runtime", "Z2_MIPGap",
        "ideal_Z3_SD", "Z3_Status", "Z3_Runtime", "Z3_MIPGap",
        "Z1_bound", "Z2_bound", "Z3_bound",
    ]
    new_row = pd.DataFrame([{
        "TestNo":           case_id,
        "ideal_Z1_dist":    round(raw_ideal["ideal_Z1_dist"], 8),
        "Z1_Status":        meta["ideal_Z1_dist"]["status"],
        "Z1_Runtime":       round(meta["ideal_Z1_dist"]["runtime"], 4),
        "Z1_MIPGap":        round(meta["ideal_Z1_dist"]["mip_gap"], 8),
        "ideal_Z2_minpuan": round(raw_ideal["ideal_Z2_minpuan"], 8),
        "Z2_Status":        meta["ideal_Z2_minpuan"]["status"],
        "Z2_Runtime":       round(meta["ideal_Z2_minpuan"]["runtime"], 4),
        "Z2_MIPGap":        round(meta["ideal_Z2_minpuan"]["mip_gap"], 8),
        "ideal_Z3_SD":      round(raw_ideal["ideal_Z3_SD"], 8),
        "Z3_Status":        meta["ideal_Z3_SD"]["status"],
        "Z3_Runtime":       round(meta["ideal_Z3_SD"]["runtime"], 4),
        "Z3_MIPGap":        round(meta["ideal_Z3_SD"]["mip_gap"], 8),
        "Z1_bound":         round(meta["ideal_Z1_dist"]["bound"], 8),
        "Z2_bound":         round(meta["ideal_Z2_minpuan"]["bound"], 8),
        "Z3_bound":         round(meta["ideal_Z3_SD"]["bound"], 8),
    }], columns=cols)

    if os.path.exists(out_csv):
        df_old = pd.read_csv(out_csv)
        for c in cols:
            if c not in df_old.columns:
                df_old[c] = np.nan
        df_old["TestNo"] = pd.to_numeric(df_old["TestNo"], errors="coerce")
        df_old = df_old.loc[df_old["TestNo"] != case_id].copy()
        df_new = pd.concat([df_old[cols], new_row], ignore_index=True)
    else:
        df_new = new_row.copy()

    df_new["TestNo"] = pd.to_numeric(df_new["TestNo"], errors="coerce")
    df_new = df_new.sort_values("TestNo", kind="mergesort").reset_index(drop=True)
    df_new.to_csv(out_csv, index=False, encoding="utf-8-sig")


def compute_ideal_point(case_id: int, data: dict, time_limit: int) -> dict:
    # v4.1: bu test için ideal nokta daha önce hesaplanıp kaydedildiyse yeniden çözme
    if os.path.exists(IDEAL_FILE):
        _d = pd.read_csv(IDEAL_FILE)
        _d = _d[pd.to_numeric(_d["TestNo"], errors="coerce") == case_id]
        if len(_d) and all(c in _d.columns and pd.notna(_d.iloc[0][c]) for c in ("Z1_bound", "Z2_bound", "Z3_bound")):
            r0 = _d.iloc[0]; W_DIST = get_w_dist(case_id)
            z_star = {"f1": W_DIST * float(r0.Z1_bound),
                      "f2": W_PUAN * float(r0.Z2_bound) + SABIT,
                      "f3": W_SD * float(r0.Z3_bound)}
            print(f"\n  ↺ Test {case_id} ideal noktası kayıtlı dosyadan alındı: "
                  f"f1={z_star['f1']:.6f}, f2={z_star['f2']:.6f}, f3={z_star['f3']:.6f}", flush=True)
            return z_star
    print(f"\n{'='*72}")
    print(f"  ADIM 1: TEST {case_id} İÇİN İDEAL NOKTA (z*) HESAPLANIYOR "
          f"(Limit: {fmt_elapsed(time_limit)} / amaç)")
    print(f"{'='*72}")

    objectives = [
        ("Z1 (Mesafe)",    "dist",     GRB.MINIMIZE, "ideal_Z1_dist"),
        ("Z2 (Min Uyum)",  "min_puan", GRB.MAXIMIZE, "ideal_Z2_minpuan"),
        ("Z3 (Sürücü SD)", "SD",       GRB.MINIMIZE, "ideal_Z3_SD"),
    ]

    raw_ideal = {}
    meta      = {}

    # v4: Z1 (mesafe) ve Z3 (SD) uyum verisinden bağımsız → eski ideal dosyasında varsa yeniden kullan
    old = None
    if ARGS.reuse_ideal and os.path.exists(OLD_IDEAL_FILE):
        _o = pd.read_csv(OLD_IDEAL_FILE)
        _o = _o[pd.to_numeric(_o["TestNo"], errors="coerce") == case_id]
        old = _o.iloc[0] if len(_o) else None

    for label, var_key, sense, out_key in objectives:
        zk = {"ideal_Z1_dist": "Z1", "ideal_Z2_minpuan": "Z2", "ideal_Z3_SD": "Z3"}[out_key]
        if old is not None and zk in ("Z1", "Z3") and pd.notna(old.get(out_key)):
            val = float(old[out_key]); gap = float(old.get(f"{zk}_MIPGap", 0.0) or 0.0)
            # minimizasyon: alt sınır = değer − gap·|değer| (Gurobi göreli gap tanımı)
            bound = val - gap * abs(val)
            raw_ideal[out_key] = val
            meta[out_key] = {"status": str(old.get(f"{zk}_Status")) + " (önceki)", "runtime": 0.0,
                             "mip_gap": gap, "bound": bound}
            print(f"  ↺ {label:<16} -> {val:12.6f}  [önceki çözümden, sınır={bound:.6f}]", flush=True)
            continue

        t0 = time.perf_counter()
        model, v = build_base_model(
            f"ideal_{out_key}_test{case_id}", data, time_limit=time_limit
        )
        model.setObjective(v[var_key], sense)
        model.optimize()
        elapsed = float(getattr(model, "Runtime", time.perf_counter() - t0))

        status_txt = STATUS_MAP.get(model.Status, str(model.Status))
        if model.SolCount == 0:
            raise RuntimeError(
                f"Test {case_id} - {label} süre içinde uygulanabilir çözüm bulamadı! "
                f"Status: {status_txt}"
            )

        val     = float(model.ObjVal)
        mip_gap = float(model.MIPGap)
        bound   = float(model.ObjBound)

        raw_ideal[out_key] = val
        meta[out_key] = {
            "status":  status_txt,
            "runtime": elapsed,
            "mip_gap": mip_gap,
            "bound":   bound,
        }

        icon = "✓" if status_txt == "OPTIMAL" else "⏱"
        print(f"  {icon} {label:<16} -> {val:12.6f}  sınır={bound:12.6f} "
              f"[{status_txt:<10} | Süre: {fmt_elapsed(elapsed):<10} | MIPGap: %{mip_gap*100:.2f}]",
              flush=True)

    # Özet CSV'ye kaydet
    upsert_ideal_summary(case_id, raw_ideal, meta, IDEAL_FILE)

    # v4: süre sınırında optimal bulunamayan amaçlarda en iyi çözüm değeri ideal noktayı aşabilir;
    # bu yüzden referans olarak ÇÖZÜCÜ SINIRI kullanılır (ütopya noktası: tüm etkin çözümlerden iyi).
    # Optimal çözülen amaçlarda sınır = değer olduğundan fark yoktur.
    W_DIST = get_w_dist(case_id)
    z_star = {
        "f1": W_DIST * meta["ideal_Z1_dist"]["bound"],
        "f2": W_PUAN * meta["ideal_Z2_minpuan"]["bound"] + SABIT,
        "f3": W_SD   * meta["ideal_Z3_SD"]["bound"],
    }

    print(f"\n  Ham İdeal Değerler : Z1={raw_ideal['ideal_Z1_dist']:.4f}, "
          f"Z2={raw_ideal['ideal_Z2_minpuan']:.4f}, Z3={raw_ideal['ideal_Z3_SD']:.4f}")
    print(f"  Normalize z*       : f1={z_star['f1']:.6f}, "
          f"f2={z_star['f2']:.6f}, f3={z_star['f3']:.6f}")
    print(f"  Kaydedildi         : {IDEAL_FILE}")
    print(f"{'='*72}\n", flush=True)

    return z_star


# ============================================================
# ÖZET CSV UPSERT
# ============================================================
def upsert_solution_summary(res: dict, out_csv: str) -> None:
    cols = ["TestNo", "w1", "w2", "w3", "Status",
            "Dist", "MinPuan", "SD",
            "f1_norm", "f2_norm", "f3_norm",
            "ObjVal", "t", "ObjBound", "Runtime", "MIPGap", "NodeCount", "rho", "UyumDosyasi"]

    new_row = pd.DataFrame([{c: res.get(c) for c in cols}], columns=cols)

    if os.path.exists(out_csv):
        df_old = pd.read_csv(out_csv)
        for c in cols:
            if c not in df_old.columns:
                df_old[c] = np.nan

        for col in ["TestNo", "w1", "w2", "w3"]:
            df_old[col]  = pd.to_numeric(df_old[col],  errors="coerce")
            new_row[col] = pd.to_numeric(new_row[col], errors="coerce")

        tn   = float(new_row.loc[0, "TestNo"])
        w1_v = float(new_row.loc[0, "w1"])
        w2_v = float(new_row.loc[0, "w2"])
        w3_v = float(new_row.loc[0, "w3"])
        mask = ((df_old["TestNo"] == tn) & (df_old["w1"] == w1_v) &
                (df_old["w2"]    == w2_v) & (df_old["w3"] == w3_v))
        if mask.any():
            df_old = df_old.loc[~mask].copy()

        df_new = pd.concat([df_old[cols], new_row], ignore_index=True)
    else:
        df_new = new_row.copy()

    df_new = df_new[cols].copy()
    df_new["TestNo"] = pd.to_numeric(df_new["TestNo"], errors="coerce")
    df_new = df_new.sort_values(["TestNo", "w1", "w2", "w3"],
                                kind="mergesort").reset_index(drop=True)

    for c in ["Dist", "MinPuan", "SD", "f1_norm", "f2_norm", "f3_norm",
              "ObjVal", "t", "ObjBound", "Runtime", "MIPGap"]:
        df_new[c] = pd.to_numeric(df_new[c], errors="coerce").round(8)

    df_new.to_csv(out_csv, index=False, encoding="utf-8-sig")


# ============================================================
# ADIM 2: TEK BİR (CASE_ID, w1, w2, w3) CHEBYSHEV ÇÖZÜMÜ
# ============================================================
def solve_one_case(CASE_ID: int, w1: int, w2: int, w3: int,
                   data: dict, z_star: dict, time_limit: int,
                   write_outputs: bool = True) -> dict:

    BASE_TAG = f"test{CASE_ID}"
    W_TAG    = f"_w{w1}{w2}{w3}"
    W_DIST   = get_w_dist(CASE_ID)

    model, v = build_base_model(
        f"cheby_{BASE_TAG}{W_TAG}", data, time_limit=time_limit
    )

    I        = v["I"]
    V        = v["V"]
    T        = v["T"]
    Wvt      = v["Wvt"]
    Yijvt    = v["Yijvt"]
    fvt      = v["fvt"]
    SD       = v["SD"]
    dist     = v["dist"]
    puan_i   = v["puan_i"]
    min_puan = v["min_puan"]

    # t_var: Chebyshev mesafesi
    t_var = model.addVar(lb=-GRB.INFINITY, vtype=GRB.CONTINUOUS, name="t")

    # ── WCS Kısıtları ────────────────────────────────────────
    model.addConstr(
        w1 * (W_DIST * dist - z_star["f1"]) <= t_var,
        name="cheby_f1")
    model.addConstr(
        w2 * (W_PUAN * min_puan + SABIT - z_star["f2"]) <= t_var,
        name="cheby_f2")
    model.addConstr(
        w3 * (W_SD * SD - z_star["f3"]) <= t_var,
        name="cheby_f3")

    # ── Amaç: artırılmış (augmented) Chebyshev ───────────────
    # min t + ρ Σ_i (f_i_norm − z*_i). ρ küçük pozitif → zayıf etkin çözümler elenir ve
    # ψ ile SD yardımcı değişkenleri gerçek değerlerine itilir. ρ = 0 → klasik WCS.
    aug = ((W_DIST * dist - z_star["f1"]) + (W_PUAN * min_puan + SABIT - z_star["f2"])
           + (W_SD * SD - z_star["f3"]))
    model.setObjective(t_var + ARGS.rho * aug, GRB.MINIMIZE)

    # ── Çöz ──────────────────────────────────────────────────
    t0 = time.perf_counter()
    model.optimize()
    t1 = time.perf_counter()

    runtime_solver = float(getattr(model, "Runtime", t1 - t0))
    status_txt     = STATUS_MAP.get(model.Status, str(model.Status))

    dist_val = min_puan_val = sd_val = obj_val = mip_gap = obj_bound = t_val = None
    f1_norm_val = f2_norm_val = f3_norm_val = None

    if model.SolCount > 0:
        dist_val     = float(dist.X)
        # v4: raporlanan ψ ve SD, yardımcı değişkenlerden değil çözümün kendisinden hesaplanır
        min_puan_val = float(min(puan_i[i].X / v["n_off"][i] for i in v["I_plus"]))
        sd_val       = float(max(sum(round(fvt[vv, tt].X) for tt in T[:-1]) for vv in V))
        obj_val      = float(model.ObjVal)
        t_val        = float(t_var.X)
        mip_gap      = float(model.MIPGap)
        obj_bound    = float(model.ObjBound)
        f1_norm_val  = W_DIST * dist_val
        f2_norm_val  = W_PUAN * min_puan_val + SABIT
        f3_norm_val  = W_SD   * sd_val

    # ── Çıktı Dosyaları ──────────────────────────────────────
    if write_outputs and model.SolCount > 0:
        runtime_path = os.path.join(DIR_RUNTIME,  f"runtime{CASE_ID}{W_TAG}_cheby.csv")
        rotalar_path = os.path.join(DIR_ROTALAR,  f"rotalar{CASE_ID}{W_TAG}_cheby.csv")
        fvt_path     = os.path.join(DIR_FVT,      f"fvt{CASE_ID}{W_TAG}_cheby.csv")
        wvt_path     = os.path.join(DIR_ATAMALAR, f"wvt{CASE_ID}{W_TAG}_cheby.csv")
        puanlar_path = os.path.join(DIR_PUANLAR,  f"puanlar{CASE_ID}{W_TAG}_cheby.csv")

        with open(runtime_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["Runtime (seconds)"])
            w.writerow([f"{runtime_solver:.4f}"])

        with open(rotalar_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["v", "t", "i", "j"])
            for (i, j, v_idx, t) in Yijvt.keys():
                if Yijvt[i, j, v_idx, t].X > 0.5:
                    w.writerow([v_idx, t, i, j])

        with open(fvt_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["v", "t", "fvt"])
            for v_idx in V:
                for t in T:
                    if fvt[v_idx, t].X > 0.5:
                        w.writerow([v_idx, t, int(round(fvt[v_idx, t].X))])

        with open(wvt_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["v", "t", "Wvt"])
            for v_idx in V:
                for t in T:
                    if Wvt[v_idx, t].X > 0.5:
                        w.writerow([v_idx, t, int(round(Wvt[v_idx, t].X))])

        with open(puanlar_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["Kisi", "UyumPuani", "OfisGunu", "OrtalamaUyum"])
            for i in I:
                no = v["n_off"][i]
                w.writerow([i, round(puan_i[i].X, 6), no, round(puan_i[i].X / no, 6) if no else ""])

    return {
        "TestNo":  CASE_ID, "w1": w1, "w2": w2, "w3": w3,
        "Status":  status_txt,
        "Dist":    dist_val, "MinPuan": min_puan_val, "SD": sd_val,
        "f1_norm": f1_norm_val, "f2_norm": f2_norm_val, "f3_norm": f3_norm_val,
        "ObjVal":  obj_val, "t": t_val, "ObjBound": obj_bound,
        "Runtime": runtime_solver, "MIPGap": mip_gap,
        "NodeCount": float(getattr(model, "NodeCount", float("nan"))),
        "rho": ARGS.rho, "UyumDosyasi": os.path.relpath(data["uyum_file"], PROJECT_DIR),
    }


# ============================================================
# ANA ÇALIŞTIRICI — (İDEAL NOKTA + W_GRID), --tests ile seçilen testler
# ============================================================
def fmt_elapsed(seconds: float) -> str:
    seconds = int(seconds)
    h, rem  = divmod(seconds, 3600)
    m, s    = divmod(rem, 60)
    if h:   return f"{h}sa {m:02d}dak {s:02d}s"
    elif m: return f"{m}dak {s:02d}s"
    else:   return f"{s}s"


def run_case(case_id):
    out_csv     = os.path.join(DIR_SOLUTIONS, "cozum_ozetleri_chebyshev.csv")
    GRID = W_GRID
    if ARGS.only:
        _sec = {tuple(int(x) for x in p.split(",")) for p in ARGS.only.split(";")}
        GRID = [w for w in W_GRID if w in _sec]
        assert len(GRID) == len(_sec), f"--only içinde W_GRID'de olmayan bileşim var: {ARGS.only}"
        out_csv = os.path.join(DIR_SOLUTIONS, "cozum_ozetleri_chebyshev_secili.csv")
    total       = len(GRID)
    run_no      = 0
    all_results = []
    solve_times = []
    batch_start = time.perf_counter()

    print(f"\n{'#'*72}")
    print(f"  ARTIRILMIŞ WEIGHTED CHEBYSHEV (ρ={ARGS.rho:g}) — TEST {case_id}  | uyum: {ARGS.uyum_dir}")
    print(f"  İdeal Nokta Limiti: {fmt_elapsed(IDEAL_TIME_LIMIT)} | "
          f"Grid Çözüm Limiti: {fmt_elapsed(GRID_TIME_LIMIT)}")
    print(f"  Ağırlık: {{1,3,5}}^3 = {total} kombinasyon")
    print(f"{'#'*72}")

    # 0) Test verilerini bir kez belleğe yükle
    case_data = load_case_data(case_id)
    print(f"\n  Veri yüklendi -> Kişi sayısı (n) = {case_data['n']}, "
          f"Gün sayısı = {len(case_data['Sit'].columns)}")

    # 1) Önce 3 amacı ayrı ayrı çözdürüp ideal noktayı bul (her biri max 1 saat)
    z_star = compute_ideal_point(case_id, case_data, time_limit=IDEAL_TIME_LIMIT)

    # 2) Bulunan ideal nokta ile Grid Aramaya geç
    print(f"{'='*72}")
    print(f"  ADIM 2: TEST {case_id} İÇİN GRID ARAMA BAŞLIYOR ({total} kombinasyon)")
    print(f"  z* (norm): f1={z_star['f1']:.6f}  "
          f"f2={z_star['f2']:.6f}  f3={z_star['f3']:.6f}")
    print(f"{'='*72}")

    # v4.1: özet dosyasında OPTIMAL olarak kayıtlı ağırlık bileşimlerini atla (kaldığı yerden devam)
    _done = set()
    if os.path.exists(out_csv):
        _o = pd.read_csv(out_csv)
        _ok = ("OPTIMAL", "TIME_LIMIT") if ARGS.only else ("OPTIMAL",)
        _done = {(int(r.w1), int(r.w2), int(r.w3)) for r in _o.itertuples()
                 if int(r.TestNo) == case_id and str(r.Status) in _ok}
        if _done:
            print(f"  ↺ {len(_done)} ağırlık bileşimi önceki koşuda optimal çözülmüş, atlanıyor", flush=True)
    for (w1, w2, w3) in GRID:
        if (w1, w2, w3) in _done:
            run_no += 1
            continue
        run_no      += 1
        solve_start  = time.perf_counter()

        try:
            res = solve_one_case(case_id, w1, w2, w3,
                                 data=case_data, z_star=z_star,
                                 time_limit=GRID_TIME_LIMIT,
                                 write_outputs=True)
        except Exception as e:
            import traceback; traceback.print_exc()
            res = {
                "TestNo": case_id, "w1": w1, "w2": w2, "w3": w3,
                "Status": f"ERROR:{e}",
                "Dist": None, "MinPuan": None, "SD": None,
                "f1_norm": None, "f2_norm": None, "f3_norm": None,
                "ObjVal": None, "t": None, "ObjBound": None, "Runtime": None, "MIPGap": None,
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
        upsert_solution_summary(res, out_csv)

        icon  = "✓" if res["Status"] == "OPTIMAL"    else \
                "⏱" if res["Status"] == "TIME_LIMIT" else "✗"
        pct   = run_no / total * 100
        bar_w = 15
        bar   = "█" * int(bar_w * run_no / total) + \
                "░" * (bar_w - int(bar_w * run_no / total))

        if res["ObjVal"] is not None:
            detail = (f"t={res['ObjVal']:.6f}  "
                      f"f=({res['f1_norm']:.4f},{res['f2_norm']:.4f},{res['f3_norm']:.4f})")
        else:
            detail = res["Status"]

        print(f"  {icon} [{run_no:>2}/{total}] ({pct:5.1f}%) [{bar}]  "
              f"w=({w1},{w2},{w3})  {detail}  "
              f"Bu={fmt_elapsed(elapsed_this)}  "
              f"Toplam={fmt_elapsed(elapsed_total)}  "
              f"ETA={fmt_elapsed(eta)}",
              flush=True)

    # ── Final Özet ───────────────────────────────────────────
    total_elapsed = time.perf_counter() - batch_start
    solved_all    = [r for r in all_results if r["ObjVal"] is not None]

    print(f"\n{'═'*90}")
    print(f"  TEST {case_id} TAMAMLANDI")
    print(f"  Toplam süre (İdeal + Grid) : {fmt_elapsed(total_elapsed)}")
    print(f"  Çözülen                    : {len(solved_all)} / {total}")
    print(f"  Uygunsuz                   : {sum(1 for r in all_results if r['Status']=='INFEASIBLE')}")
    print(f"  Süre aşımı                 : {sum(1 for r in all_results if r['Status']=='TIME_LIMIT')}")
    print(f"{'═'*90}")
    print(f"\n  {'Test':>4}  {'w1':>2} {'w2':>2} {'w3':>2}  {'Status':<10}  "
          f"{'t':>9}  {'f1':>8}  {'f2':>8}  {'f3':>8}  {'sn':>6}")
    print(f"  {'-'*88}")

    for r in all_results:
        t_s  = f"{r['ObjVal']:.6f}"  if r['ObjVal']  is not None else "—"
        f1_s = f"{r['f1_norm']:.4f}" if r['f1_norm'] is not None else "—"
        f2_s = f"{r['f2_norm']:.4f}" if r['f2_norm'] is not None else "—"
        f3_s = f"{r['f3_norm']:.4f}" if r['f3_norm'] is not None else "—"
        rt_s = f"{r['Runtime']:.1f}" if r['Runtime'] is not None else "—"
        icon = "✓" if r["Status"] == "OPTIMAL"    else \
               "⏱" if r["Status"] == "TIME_LIMIT" else "✗"
        print(f"  {icon} {r['TestNo']:>4}  {r['w1']:>2} {r['w2']:>2} {r['w3']:>2}  "
              f"{r['Status']:<10}  {t_s:>9}  {f1_s:>8}  {f2_s:>8}  {f3_s:>8}  {rt_s:>6}")

    print(f"\n  Özet CSV: {out_csv}")
    print(f"{'═'*90}")

def _aralik(s):
    out = []
    for part in s.split(","):
        a_, _, b_ = part.partition("-"); out += list(range(int(a_), int(b_ or a_) + 1))
    return out


if __name__ == "__main__":
    for _cid in _aralik(ARGS.tests):
        try:
            run_case(_cid)
        except Exception as _e:
            import traceback; traceback.print_exc()
            print(f"  ✗ Test {_cid} HATA: {_e}")
