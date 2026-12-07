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

_ap = argparse.ArgumentParser(description="Pascoletti–Serafini (v4) — yeni uyum verisi")
_ap.add_argument("--tests",      default="1-8")
_ap.add_argument("--part",       default="1/1",
                 help="k/M: alt problemleri M bilgisayara sırayla dağıtır, bu bilgisayar k. payı çözer")
_ap.add_argument("--uyum_dir",   default="ANP", help="uyum_matrisi_{n}x{n}.csv klasörü; '.' = proje klasörü")
_ap.add_argument("--time_limit", type=float, default=86400)
_ap.add_argument("--threads",    type=int,   default=0)
_ap.add_argument("--rho",        type=float, default=1e-3,
                 help="artırma katsayısı ρ: min t + ρ Σ f_i (zayıf etkin çözümleri önler); 0 = klasik PS")
_ap.add_argument("--skip_done",  type=int,   default=1, help="1: özet dosyasında OPTIMAL olanları atla")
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

_S = "_PS" + ARGS.out_suffix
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
#   Pascoletti-Serafini formülasyonu:
#     min  t
#     s.t. f_i_norm(x) <= a_i + t * r_i,   i = 1,2,3
#          x ∈ X,  t ∈ R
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
# 2) (a, r) SEVİYE ÇİFTLERİ VE KOMBİNASYONLAR
#
#   k=1: (a=0.10, r=0.1)
#   k=2: (a=0.40, r=0.5)
#   k=3: (a=0.70, r=1.0)
#
#   Her amaç için k ∈ {1,2,3} → 3^3 = 27 kombinasyon
# ============================================================
AR_PAIRS = {
    1: (0.10, 0.1),
    2: (0.40, 0.5),
    3: (0.70, 1.0),
}
K_LEVELS = [1, 2, 3]
K_GRID   = list(itertools.product(K_LEVELS, K_LEVELS, K_LEVELS))

def get_ar(k1: int, k2: int, k3: int):
    a1, r1 = AR_PAIRS[k1]
    a2, r2 = AR_PAIRS[k2]
    a3, r3 = AR_PAIRS[k3]
    return (a1, a2, a3), (r1, r2, r3)


# ============================================================
# ÖZET CSV UPSERT
# ============================================================
def upsert_solution_summary(res: dict, out_csv: str) -> None:
    cols = ["TestNo", "k1", "k2", "k3",
            "a1", "a2", "a3", "r1", "r2", "r3",
            "Status", "Dist", "MinPuan", "SD",
            "f1_norm", "f2_norm", "f3_norm",
            "ObjVal", "t", "ObjBound", "Runtime", "MIPGap", "NodeCount", "rho", "UyumDosyasi"]

    new_row = pd.DataFrame([{c: res.get(c) for c in cols}], columns=cols)

    if os.path.exists(out_csv):
        df_old = pd.read_csv(out_csv)
        for c in cols:
            if c not in df_old.columns:
                df_old[c] = np.nan

        for col in ["TestNo", "k1", "k2", "k3"]:
            df_old[col]  = pd.to_numeric(df_old[col],  errors="coerce")
            new_row[col] = pd.to_numeric(new_row[col], errors="coerce")

        tn  = float(new_row.loc[0, "TestNo"])
        k1v = float(new_row.loc[0, "k1"])
        k2v = float(new_row.loc[0, "k2"])
        k3v = float(new_row.loc[0, "k3"])
        mask = ((df_old["TestNo"] == tn) & (df_old["k1"] == k1v) &
                (df_old["k2"] == k2v)    & (df_old["k3"] == k3v))
        if mask.any():
            df_old = df_old.loc[~mask].copy()

        df_new = pd.concat([df_old[cols], new_row], ignore_index=True)
    else:
        df_new = new_row.copy()

    df_new = df_new[cols].copy()
    df_new["TestNo"] = pd.to_numeric(df_new["TestNo"], errors="coerce")
    df_new = df_new.sort_values(["TestNo", "k1", "k2", "k3"],
                                kind="mergesort").reset_index(drop=True)

    for c in ["a1","a2","a3","r1","r2","r3",
              "Dist","MinPuan","SD","f1_norm","f2_norm","f3_norm",
              "ObjVal","t","ObjBound","Runtime","MIPGap"]:
        df_new[c] = pd.to_numeric(df_new[c], errors="coerce").round(8)

    df_new.to_csv(out_csv, index=False, encoding="utf-8-sig")


# ============================================================
# TEK BİR (CASE_ID, k1, k2, k3) ÇÖZÜMÜ
# ============================================================
def solve_one_case(CASE_ID: int, k1: int, k2: int, k3: int,
                   write_outputs: bool = True) -> dict:

    (a1, a2, a3), (r1, r2, r3) = get_ar(k1, k2, k3)

    BASE_TAG = f"test{CASE_ID}"
    PS_TAG   = f"_k{k1}{k2}{k3}"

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
    model = gp.Model(f"ps_{BASE_TAG}{PS_TAG}")
    model.setParam("OutputFlag", 0)
    model.setParam("MIPGap",     0.0)
    model.setParam("MIPGapAbs",  0.0)
    model.setParam("TimeLimit",  ARGS.time_limit)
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

    # t ∈ R (serbest — negatif t mümkün, ideal noktanın ötesine geçilebilir)
    t_var = model.addVar(lb=-GRB.INFINITY, vtype=GRB.CONTINUOUS, name="t")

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

    # ── Pascoletti-Serafini Kısıtları ────────────────────────
    # f_i_norm(x) <= a_i + t * r_i
    # ↔  f_i_norm(x) - r_i * t <= a_i

    # f1: W_DIST * dist - r1 * t <= a1
    model.addConstr(
        W_DIST * dist - r1 * t_var <= a1,
        name="ps_f1")

    # f2: W_PUAN * min_puan + SABIT - r2 * t <= a2
    model.addConstr(
        W_PUAN * min_puan + SABIT - r2 * t_var <= a2,
        name="ps_f2")

    # f3: W_SD * SD - r3 * t <= a3
    model.addConstr(
        W_SD * SD - r3 * t_var <= a3,
        name="ps_f3")

    # ── Amaç: artırılmış PS — min t + ρ Σ f_i_norm ────────────
    # ρ küçük pozitif: zayıf etkin çözümler elenir; ψ ve SD yardımcı değişkenleri gerçek değerlerine itilir.
    aug = W_DIST * dist + (W_PUAN * min_puan + SABIT) + W_SD * SD
    model.setObjective(t_var + ARGS.rho * aug, GRB.MINIMIZE)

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
        GRB.UNBOUNDED:   "UNBOUNDED",
    }
    status_txt = status_map.get(model.Status, str(model.Status))

    dist_val = min_puan_val = sd_val = obj_val = mip_gap = obj_bound = t_val = None
    f1_norm_val = f2_norm_val = f3_norm_val = None

    if model.SolCount > 0:
        dist_val     = float(dist.X)
        # v4: ψ ve SD çözümün kendisinden (yardımcı değişkenlerden değil)
        min_puan_val = float(min(puan_i[i].X / n_off[i] for i in I_plus))
        sd_val       = float(max(sum(round(fvt[vv, tt].X) for tt in T[:-1]) for vv in V))
        obj_val      = float(model.ObjVal)
        t_val        = float(t_var.X)
        mip_gap      = float(model.MIPGap)
        obj_bound    = float(model.ObjBound)
        f1_norm_val  = W_DIST * dist_val
        f2_norm_val  = W_PUAN * min_puan_val + SABIT
        f3_norm_val  = W_SD   * sd_val

    # IIS dosyası oluşturulmaz

    # ── Çıktı Dosyaları ──────────────────────────────────────
    if write_outputs and model.SolCount > 0:
        runtime_path = os.path.join(DIR_RUNTIME,  f"runtime{CASE_ID}{PS_TAG}_ps.csv")
        rotalar_path = os.path.join(DIR_ROTALAR,  f"rotalar{CASE_ID}{PS_TAG}_ps.csv")
        fvt_path     = os.path.join(DIR_FVT,      f"fvt{CASE_ID}{PS_TAG}_ps.csv")
        wvt_path     = os.path.join(DIR_ATAMALAR, f"wvt{CASE_ID}{PS_TAG}_ps.csv")
        puanlar_path = os.path.join(DIR_PUANLAR,  f"puanlar{CASE_ID}{PS_TAG}_ps.csv")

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
        "TestNo": CASE_ID,
        "k1": k1, "k2": k2, "k3": k3,
        "a1": a1, "a2": a2, "a3": a3,
        "r1": r1, "r2": r2, "r3": r3,
        "Status":  status_txt,
        "Dist":    dist_val, "MinPuan": min_puan_val, "SD": sd_val,
        "f1_norm": f1_norm_val, "f2_norm": f2_norm_val, "f3_norm": f3_norm_val,
        "ObjVal":  obj_val, "t": t_val, "ObjBound": obj_bound,
        "Runtime": runtime_solver, "MIPGap": mip_gap,
        "NodeCount": float(getattr(model, "NodeCount", float("nan"))),
        "rho": ARGS.rho, "UyumDosyasi": os.path.relpath(UYUM_FILE, PROJECT_DIR),
    }


# ============================================================
# BATCH RUNNER — test 1–8 × 27 kombinasyon = 216 çözüm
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
    out_csv     = os.path.join(DIR_SOLUTIONS, f"cozum_ozetleri_pascoletti_serafini{_part_tag}.csv")
    # Alt problemler bilgisayarlara SIRAYLA dağıtılır (j. alt problem → (j mod M)+1. bilgisayar)
    MY_JOBS = [(cid, kk) for cid in TESTS for kk in K_GRID]
    MY_JOBS = {job for j, job in enumerate(MY_JOBS) if j % _M == _k - 1}
    if ARGS.skip_done:
        # v4.1: bu klasördeki TÜM özet dosyalarına (ana dosya ve _partXofY parçaları) bakılır;
        # böylece parça sayısı değiştirildiğinde başka koşuda çözülmüş alt problemler tekrar çözülmez.
        import glob as _glob
        _done = set()
        for _f in _glob.glob(os.path.join(DIR_SOLUTIONS, "cozum_ozetleri_pascoletti_serafini*.csv")):
            _d = pd.read_csv(_f)
            _done |= {(int(r.TestNo), (int(r.k1), int(r.k2), int(r.k3)))
                      for r in _d.itertuples() if str(r.Status) in ("OPTIMAL", "TIME_LIMIT")}
        MY_JOBS -= _done
    total       = len(MY_JOBS)
    run_no      = 0
    all_results = []
    solve_times = []
    batch_start = time.perf_counter()

    print(f"\n{'#'*65}")
    print(f"  PASCOLETTI-SERAFİNİ BATCH BAŞLATILDI")
    print(f"  min t  s.t.  f_i_norm(x) <= a_i + t*r_i")
    print(f"  f1=W_DIST*dist  f2=W_PUAN*min_puan+0.5  f3=W_SD*SD")
    print(f"  (a,r) seviyeleri: k1:(0.10,0.1)  k2:(0.40,0.5)  k3:(0.70,1.0)")
    print(f"  Grid: 3^3=27 | Testler: {ARGS.tests} | Pay: {ARGS.part} | Bu bilgisayarda: {total} | "
          f"ρ={ARGS.rho:g} | uyum: {ARGS.uyum_dir}")
    print(f"{'#'*65}\n")

    for case_id in TESTS:
        if not any(j[0] == case_id for j in MY_JOBS):
            continue
        w_dist       = get_w_dist(case_id)
        test_start   = time.perf_counter()
        test_results = []

        print(f"\n{'='*65}")
        print(f"  TEST {case_id}/8   W_DIST={w_dist:.10f}")
        print(f"{'='*65}")

        for (k1, k2, k3) in K_GRID:
            if (case_id, (k1, k2, k3)) not in MY_JOBS:
                continue
            run_no      += 1
            solve_start  = time.perf_counter()
            (a1, a2, a3), (r1, r2, r3) = get_ar(k1, k2, k3)

            try:
                res = solve_one_case(case_id, k1, k2, k3, write_outputs=True)
            except Exception as e:
                import traceback; traceback.print_exc()
                res = {
                    "TestNo": case_id, "k1": k1, "k2": k2, "k3": k3,
                    "a1": a1, "a2": a2, "a3": a3,
                    "r1": r1, "r2": r2, "r3": r3,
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
            test_results.append(res)
            upsert_solution_summary(res, out_csv)

            icon  = "✓" if res["Status"] == "OPTIMAL"   else \
                    "⏱" if res["Status"] == "TIME_LIMIT" else "✗"
            pct   = run_no / total * 100
            bar_w = 15
            bar   = "█" * int(bar_w * run_no / total) + \
                    "░" * (bar_w - int(bar_w * run_no / total))

            if res["ObjVal"] is not None:
                detail = (f"t={res['t']:.4f}  "
                          f"f=({res['f1_norm']:.3f},{res['f2_norm']:.3f},{res['f3_norm']:.3f})")
            else:
                detail = res["Status"]

            print(f"  {icon} [{run_no:>3}/{total}] ({pct:5.1f}%) [{bar}]  "
                  f"k=({k1},{k2},{k3}) a=({a1:.2f},{a2:.2f},{a3:.2f}) "
                  f"r=({r1:.1f},{r2:.1f},{r3:.1f})  {detail}  "
                  f"Bu={fmt_elapsed(elapsed_this)}  "
                  f"Toplam={fmt_elapsed(elapsed_total)}  "
                  f"ETA={fmt_elapsed(eta)}",
                  flush=True)

        # Test grubu özet
        test_elapsed = time.perf_counter() - test_start
        solved  = [r for r in test_results if r["ObjVal"]  is not None]
        infeas  = [r for r in test_results if r["Status"]  == "INFEASIBLE"]
        unbound = [r for r in test_results if r["Status"]  == "UNBOUNDED"]
        tl      = [r for r in test_results if r["Status"]  == "TIME_LIMIT"]

        print(f"\n  ┌─ TEST {case_id} ÖZET {'─'*48}┐")
        print(f"  │  Süre: {fmt_elapsed(test_elapsed):<10}  "
              f"Çözüldü: {len(solved):>2}  Uygunsuz: {len(infeas):>2}  "
              f"Sınırsız: {len(unbound):>2}  Süre aşımı: {len(tl):>2}  │")
        if solved:
            tv  = [r["ObjVal"]  for r in solved]
            rtv = [r["Runtime"] for r in solved]
            print(f"  │  t    min={min(tv):.4f}  max={max(tv):.4f}  "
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
    print(f"\n  {'Test':>4}  {'k':>7}  {'a':>14}  {'r':>11}  "
          f"{'Status':<10}  {'t':>8}  {'f1':>6}  {'f2':>6}  {'f3':>6}  {'sn':>5}")
    print(f"  {'-'*93}")

    for r in all_results:
        t_s  = f"{r['ObjVal']:.4f}"   if r['ObjVal']  is not None else "—"
        f1_s = f"{r['f1_norm']:.3f}"  if r['f1_norm'] is not None else "—"
        f2_s = f"{r['f2_norm']:.3f}"  if r['f2_norm'] is not None else "—"
        f3_s = f"{r['f3_norm']:.3f}"  if r['f3_norm'] is not None else "—"
        rt_s = f"{r['Runtime']:.1f}"  if r['Runtime'] is not None else "—"
        icon = "✓" if r["Status"] == "OPTIMAL"   else \
               "⏱" if r["Status"] == "TIME_LIMIT" else "✗"
        k_s  = f"({r['k1']},{r['k2']},{r['k3']})"
        a_s  = f"({r['a1']:.2f},{r['a2']:.2f},{r['a3']:.2f})"
        rr_s = f"({r['r1']:.1f},{r['r2']:.1f},{r['r3']:.1f})"
        print(f"  {icon} {r['TestNo']:>4}  {k_s:>7}  {a_s:>14}  {rr_s:>11}  "
              f"{r['Status']:<10}  {t_s:>8}  {f1_s:>6}  {f2_s:>6}  {f3_s:>6}  {rt_s:>5}")

    print(f"\n  Özet CSV: {out_csv}")
    print(f"{'═'*95}")
