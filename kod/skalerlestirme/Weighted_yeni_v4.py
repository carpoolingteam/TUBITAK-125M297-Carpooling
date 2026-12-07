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
# v4 KOMUT SATIRI
# ============================================================
_ap = argparse.ArgumentParser(description="Weighted Sum (v4) — yeni uyum verisi")
_ap.add_argument("--uyum_dir",   default="ANP",
                 help="uyum_matrisi_10x10.csv dosyasının klasörü (proje klasörüne göre). "
                      "ANP (varsayılan) veya AHP sürümünün klasörü.")
_ap.add_argument("--tests",      default="1-8", help="ör. 1-8 veya 4,8")
_ap.add_argument("--part",       default="1/1",
                 help="k/M: alt problemleri M bilgisayara sırayla dağıtır, bu bilgisayar k. payı çözer")
_ap.add_argument("--time_limit", type=float, default=86400)
_ap.add_argument("--threads",    type=int,   default=0, help="Gurobi Threads (0 = otomatik)")
_ap.add_argument("--out_suffix", default="_v4",
                 help="çıktı klasörlerine eklenir; eski (v3) sonuçların üzerine yazılmaz")
_ap.add_argument("--skip_done",  type=int, default=1,
                 help="1: özet dosyasında zaten çözülmüş (OPTIMAL) alt problemleri atla")
_ap.add_argument("--only", default=None,
                 help='v4.2: yalnızca belirtilen alt problemleri çöz, ör. "8:1,3,1;8:1,5,1" (Test:w1,w2,w3)')
ARGS, _ = _ap.parse_known_args()

# ============================================================
# 0) GENEL AYARLAR & KLASÖRLER
# ============================================================
PROJECT_DIR   = os.path.dirname(os.path.abspath(__file__))
DIR_CAR_OWNER = os.path.join(PROJECT_DIR, "Car_Owner")
DIR_SCHEDULE  = os.path.join(PROJECT_DIR, "Schedule")
DIR_DIST      = os.path.join(PROJECT_DIR, "Distance_Matrix")
_S = ARGS.out_suffix
DIR_SOLUTIONS = os.path.join(PROJECT_DIR, "Solutions_Weighted" + _S)
DIR_RUNTIME   = os.path.join(PROJECT_DIR, "Runtime_Weighted"   + _S)
DIR_ROTALAR   = os.path.join(PROJECT_DIR, "Rotalar_Weighted"   + _S)
DIR_ATAMALAR  = os.path.join(PROJECT_DIR, "Atamalar_Weighted"  + _S)
DIR_FVT       = os.path.join(PROJECT_DIR, "Fvt_Weighted"       + _S)
DIR_PUANLAR   = os.path.join(PROJECT_DIR, "Puanlar_Weighted"   + _S)

for _d in [DIR_SOLUTIONS, DIR_RUNTIME, DIR_ROTALAR, DIR_ATAMALAR, DIR_FVT, DIR_PUANLAR]:
    os.makedirs(_d, exist_ok=True)

# ============================================================
# 1) NORMALIZE AĞIRLIK TABLOSU
# ============================================================
WEIGHT_FILE = os.path.join(PROJECT_DIR, "normalize_obj_weight.csv")
weight_df   = pd.read_csv(WEIGHT_FILE, index_col=0)

def get_w_dist(case_id: int) -> float:
    return float(weight_df.loc[case_id, "weight_distance"])


# ============================================================
# 2) AĞIRLIK KOMBİNASYONLARI
#
#   Eşit ağırlık seti + asimetrik kombinasyonlar
#   w1 = mesafe ağırlığı
#   w2 = min_puan ağırlığı  (maximize → negatif katsayıyla minimize)
#   w3 = SD ağırlığı
#
#   Eşit ağırlık: (1,1,1)
#   Diğerleri: biri baskın, diğerleri düşük → trade-off yüzeyi
# ============================================================
W_GRID = [
    # Eşit ağırlık
    (1, 1, 1),
    # Mesafe baskın
    (5, 1, 1),
    (3, 1, 1),
    # MinPuan baskın
    (1, 5, 1),
    (1, 3, 1),
    # SD baskın
    (1, 1, 5),
    (1, 1, 3),
    # İkili baskınlık
    (3, 3, 1),
    (3, 1, 3),
    (1, 3, 3),
]


# ============================================================
# ÖZET CSV UPSERT
# ============================================================
def upsert_solution_summary(res: dict, out_csv: str) -> None:
    cols = ["TestNo", "w1", "w2", "w3", "Status",
            "Dist", "MinPuan", "SD", "ObjVal", "ObjBound", "Runtime", "MIPGap",
            "NodeCount", "UyumDosyasi"]

    new_row = pd.DataFrame([{c: res.get(c) for c in cols}], columns=cols)

    if os.path.exists(out_csv):
        df_old = pd.read_csv(out_csv)
        for c in cols:
            if c not in df_old.columns:
                df_old[c] = np.nan

        mask = ((df_old["TestNo"] == res["TestNo"]) &
                (df_old["w1"]     == res["w1"])     &
                (df_old["w2"]     == res["w2"])     &
                (df_old["w3"]     == res["w3"]))
        if mask.any():
            df_old = df_old.loc[~mask].copy()

        df_new = pd.concat([df_old[cols], new_row], ignore_index=True)
    else:
        df_new = new_row.copy()

    df_new = df_new[cols].copy()
    df_new = df_new.sort_values(["TestNo", "w1", "w2", "w3"],
                                kind="mergesort").reset_index(drop=True)

    for c in ["Dist", "MinPuan", "SD", "ObjVal", "ObjBound", "Runtime", "MIPGap"]:
        df_new[c] = pd.to_numeric(df_new[c], errors="coerce").round(6)

    df_new.to_csv(out_csv, index=False, encoding="utf-8-sig")


# ============================================================
# ÇÖZÜM FONKSİYONU
# ============================================================
def solve_one_case_weighted(CASE_ID: int, w1: int, w2: int, w3: int,
                            write_outputs: bool = True) -> dict:

    BASE_TAG = f"test{CASE_ID}"
    W_TAG    = f"_w{w1}_{w2}_{w3}"
    CAR_OWNER_FILE = os.path.join(DIR_CAR_OWNER, f"car_owner_{BASE_TAG}.csv")
    SCHEDULE_FILE  = os.path.join(DIR_SCHEDULE,  f"schedule_{BASE_TAG}.csv")
    DIST_FILE      = os.path.join(DIR_DIST,       f"distance_matrix_{BASE_TAG}.csv")

    # ── Mesafe Matrisi ───────────────────────────────────────
    dij_df = pd.read_csv(DIST_FILE, index_col=0)
    dij_df.columns = dij_df.columns.astype(int)
    dij_df.index   = dij_df.index.astype(int)
    dij_df = dij_df.astype(float)

    all_nodes = sorted(dij_df.index.tolist())
    n = max(all_nodes) - 1

    d = {(i, j): float(dij_df.loc[i, j])
         for i in dij_df.index for j in dij_df.columns}

    # ── Araç Sahipleri ───────────────────────────────────────
    car_raw = pd.read_csv(CAR_OWNER_FILE, header=None)
    if car_raw.shape[1] == 1:
        Ov = car_raw.copy(); Ov.columns = ["O"]; Ov.index = range(0, len(Ov))
    else:
        Ov = car_raw.copy(); Ov.columns = ["i", "O"]
        Ov["i"] = Ov["i"].astype(int); Ov = Ov.set_index("i")
    Ov["O"] = Ov["O"].astype(int)

    # ── Çalışma Takvimi ──────────────────────────────────────
    Sit = pd.read_csv(SCHEDULE_FILE, index_col=0)
    Sit.columns = Sit.columns.astype(int)
    Sit.index   = Sit.index.astype(int)
    Sit = Sit.astype(int)

    # ── Uyum matrisi (v4) ────────────────────────────────────
    # Satır = kaynak kişi i, sütun = hedef kişi p, köşegen boş; c_ip = Σ_k w_k(i) M_k(i→p).
    # Kişi numaraları test problemindeki çalışan numaralarıyla (1..n) aynıdır.
    # v3'teki yonlu_kriter_bazli_puanlar_10_test_problemleri.csv + kriterler.csv (eski veri) kullanılmaz.
    UYUM_FILE = os.path.join(PROJECT_DIR, ARGS.uyum_dir, f"uyum_matrisi_{n}x{n}.csv")
    C = pd.read_csv(UYUM_FILE, index_col=0)
    C.index   = [int(float(x)) for x in C.index]
    C.columns = [int(float(x)) for x in C.columns]
    if C.shape != (n, n) or sorted(C.index) != list(range(1, n + 1)):
        raise ValueError(f"{UYUM_FILE}: boyut/etiket hatası {C.shape}")
    c = {(i, p): float(C.at[i, p]) for i in range(1, n + 1) for p in range(1, n + 1) if i != p}
    if any(not np.isfinite(v) or abs(v) > 1 + 1e-9 for v in c.values()):
        raise ValueError(f"{UYUM_FILE}: geçersiz c değeri")

    # ── Normalize katsayılar ─────────────────────────────────
    norm_dist  = get_w_dist(CASE_ID)
    # v4: ψ = min_{i∈I+} φ_i / n_i (günlük ortalama uyum) ∈ [-4, 4] → f2 = -ψ/8 + 0.5 ∈ [0, 1]
    norm_puan  = -1.0 / 8.0    # maximize → negatif  (v3: -1/72, toplam uyum için)
    norm_sd    =  0.25         # v4: v3'te bu satır yorumun içinde kalmıştı → NameError
    sabit      =  0.5

    # ── Model ────────────────────────────────────────────────
    model = gp.Model(f"WS_{BASE_TAG}{W_TAG}")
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
    x_ipvt = model.addVars(x_ipvt_keys, vtype=GRB.BINARY, name="x_ipvt")

    # DÜZELTME: lb=-GRB.INFINITY — negatif puanlara izin ver
    puan_i   = model.addVars(I, lb=-GRB.INFINITY, vtype=GRB.CONTINUOUS, name="puan_i")
    min_puan = model.addVar(lb=-GRB.INFINITY,      vtype=GRB.CONTINUOUS, name="min_puan")

    # ── Kısıtlar ─────────────────────────────────────────────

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

    # Maximin — v4: yalnızca en az bir gün ofise gelen çalışanlar (I+).
    # Hiç gelmeyen çalışanın puanı 0 olduğundan ψ ≤ 0'a kilitleniyordu (ör. Test 3, kişi 8).
    # v4: ψ, günlük ORTALAMA uyumun en küçüğüdür: ψ ≤ φ_i / n_i  (n_i: ofis günü sayısı, parametre
    # olduğu için kısıt doğrusal kalır). 5 gün gelen ile 3 gün gelen çalışan karşılaştırılabilir olur.
    n_off  = {i: sum(int(Sit.loc[i, t]) for t in T) for i in I}
    I_plus = [i for i in I if n_off[i] >= 1]
    for i in I_plus:
        model.addConstr(n_off[i] * min_puan <= puan_i[i], name=f"minpuan_i{i}")

    # ── Amaç: Weighted Sum ───────────────────────────────────
    # min  w1*(norm_dist*dist) + w2*(norm_puan*min_puan) + w3*(norm_sd*SD) + sabit
    objective = (w1 * norm_dist * dist +
                 w2 * norm_puan * min_puan +
                 w3 * norm_sd   * SD +
                 sabit)
    model.setObjective(objective, GRB.MINIMIZE)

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
    }
    status_txt = status_map.get(model.Status, str(model.Status))

    dist_val = min_puan_val = sd_val = obj_val = mip_gap = obj_bound = None

    if model.SolCount > 0:
        dist_val     = float(dist.X)
        # v4: min_puan değişkeni yalnızca üstten sınırlı; w2=0 olmasa da güvenli olması için
        # raporlanan ψ, I+ üzerindeki gerçek en küçük puandan hesaplanır.
        min_puan_val = float(min(puan_i[i].X / n_off[i] for i in I_plus))
        sd_val       = float(SD.X)
        obj_val      = float(model.ObjVal)
        mip_gap      = float(model.MIPGap)
        obj_bound    = float(model.ObjBound)

    # ── Çıktı Dosyaları ──────────────────────────────────────
    if write_outputs and model.SolCount > 0:

        runtime_path = os.path.join(DIR_RUNTIME,  f"runtime{CASE_ID}{W_TAG}.csv")
        rotalar_path = os.path.join(DIR_ROTALAR,  f"rotalar{CASE_ID}{W_TAG}.csv")
        fvt_path     = os.path.join(DIR_FVT,      f"fvt{CASE_ID}{W_TAG}.csv")
        wvt_path     = os.path.join(DIR_ATAMALAR, f"wvt{CASE_ID}{W_TAG}.csv")
        puanlar_path = os.path.join(DIR_PUANLAR,  f"puanlar{CASE_ID}{W_TAG}.csv")

        with open(runtime_path, "w", newline="", encoding="utf-8") as f:
            wr = csv.writer(f)
            wr.writerow(["Runtime (seconds)"])
            wr.writerow([f"{runtime_solver:.4f}"])

        with open(rotalar_path, "w", newline="", encoding="utf-8") as f:
            wr = csv.writer(f)
            wr.writerow(["v", "t", "i", "j"])
            for (i, j, v, t) in Yijvt.keys():
                if Yijvt[i, j, v, t].X > 0.5:
                    wr.writerow([v, t, i, j])

        with open(fvt_path, "w", newline="", encoding="utf-8") as f:
            wr = csv.writer(f)
            wr.writerow(["v", "t", "fvt"])
            for v in V:
                for t in T:
                    if fvt[v, t].X > 0.5:
                        wr.writerow([v, t, int(round(fvt[v, t].X))])

        with open(wvt_path, "w", newline="", encoding="utf-8") as f:
            wr = csv.writer(f)
            wr.writerow(["v", "t", "Wvt"])
            for v in V:
                for t in T:
                    if Wvt[v, t].X > 0.5:
                        wr.writerow([v, t, int(round(Wvt[v, t].X))])

        with open(puanlar_path, "w", newline="", encoding="utf-8") as f:
            wr = csv.writer(f)
            wr.writerow(["Kisi", "UyumPuani", "OfisGunu", "OrtalamaUyum"])
            for i in I:
                wr.writerow([i, round(puan_i[i].X, 6), n_off[i],
                             round(puan_i[i].X / n_off[i], 6) if n_off[i] else ""])

    return {
        "TestNo":  CASE_ID,
        "w1":      w1,
        "w2":      w2,
        "w3":      w3,
        "Status":  status_txt,
        "Dist":    dist_val,
        "MinPuan": min_puan_val,
        "SD":      sd_val,
        "ObjVal":  obj_val,
        "ObjBound": obj_bound,
        "Runtime": runtime_solver,
        "MIPGap":  mip_gap,
        "NodeCount": float(getattr(model, "NodeCount", float("nan"))),
        "UyumDosyasi": os.path.relpath(UYUM_FILE, PROJECT_DIR),
    }


# ============================================================
# BATCH RUNNER — Test 1–8 × 10 ağırlık kombinasyonu = 80 çözüm
# ============================================================
if __name__ == "__main__":
    def _aralik(s):
        out = []
        for part in s.split(","):
            a, _, b = part.partition("-"); out += list(range(int(a), int(b or a) + 1))
        return out
    TESTS = _aralik(ARGS.tests)
    _k, _M = (int(x) for x in ARGS.part.split("/"))
    # Alt problemler sırayla dağıtılır: j. alt problem (j mod M)+1. bilgisayara.
    JOBS = [(cid, w) for cid in TESTS for w in W_GRID]
    JOBS = [job for j, job in enumerate(JOBS) if j % _M == _k - 1]
    _part_tag = "" if _M == 1 else f"_part{_k}of{_M}"
    OUT_CSV     = os.path.join(DIR_SOLUTIONS, f"weighted_sum_results{_part_tag}.csv")
    if ARGS.only:
        _sec = set()
        for _p in ARGS.only.split(";"):
            _t, _, _w = _p.strip().partition(":")
            _sec.add((int(_t), *(int(x) for x in _w.split(","))))
        JOBS = [(cid, w) for cid in sorted({s[0] for s in _sec}) for w in W_GRID if (cid, *w) in _sec]
        assert len(JOBS) == len(_sec), f"--only içinde W_GRID'de olmayan bileşim var: {ARGS.only}"
        OUT_CSV = os.path.join(DIR_SOLUTIONS, "weighted_sum_results_secili.csv")
        if ARGS.skip_done and os.path.exists(OUT_CSV):
            _d = pd.read_csv(OUT_CSV, encoding="utf-8-sig")
            _d = {(int(r.TestNo), int(r.w1), int(r.w2), int(r.w3)) for r in _d.itertuples()
                  if str(r.Status) in ("OPTIMAL", "TIME_LIMIT")}
            JOBS = [(cid, w) for cid, w in JOBS if (cid, *w) not in _d]
    elif ARGS.skip_done and os.path.exists(OUT_CSV):
        _done = pd.read_csv(OUT_CSV)
        _done = set(zip(_done.TestNo, _done.w1, _done.w2, _done.w3,
                        _done.Status.astype(str)))
        JOBS = [(cid, w) for cid, w in JOBS if (cid, *w, "OPTIMAL") not in _done]
    total       = len(JOBS)
    run_no      = 0
    all_results = []
    batch_start = time.perf_counter()

    print(f"\n{'#'*65}")
    print(f"  WEIGHTED SUM BATCH BAŞLATILDI")
    print(f"  Testler: {ARGS.tests}  |  Pay: {ARGS.part}  |  Bu bilgisayardaki alt problem: {total}")
    print(f"  Uyum klasörü: {ARGS.uyum_dir}  |  TimeLimit: {ARGS.time_limit:g}s  |  Çıktı: {DIR_SOLUTIONS}")
    print(f"  Ağırlık kombinasyonları:")
    for (a, b, cc) in W_GRID:
        print(f"    w=({a},{b},{cc})  →  dist×{a}  minpuan×{b}  SD×{cc}")
    print(f"{'#'*65}\n")

    _prev_case = None
    for case_id, (w1, w2, w3) in JOBS:
        if case_id != _prev_case:
            _prev_case = case_id
            w_dist = get_w_dist(case_id)
            print(f"\n{'='*55}")
            print(f"  TEST {case_id}   W_DIST={w_dist:.10f}")
            print(f"{'='*55}")
        if True:
            run_no += 1
            try:
                res = solve_one_case_weighted(case_id, w1, w2, w3, write_outputs=True)
                all_results.append(res)
                upsert_solution_summary(res, OUT_CSV)

                icon = "✓" if res["Status"] == "OPTIMAL"   else \
                       "⏱" if res["Status"] == "TIME_LIMIT" else "✗"
                d_s  = f"{res['Dist']:.1f}"    if res['Dist']    is not None else "—"
                mp_s = f"{res['MinPuan']:.3f}" if res['MinPuan'] is not None else "—"
                sd_s = f"{res['SD']:.2f}"      if res['SD']      is not None else "—"
                rt_s = f"{res['Runtime']:.1f}s"
                elapsed = time.perf_counter() - batch_start
                pct = run_no / total * 100

                print(f"  {icon} [{run_no:>3}/{total}] ({pct:5.1f}%)  "
                      f"w=({w1},{w2},{w3})  "
                      f"Dist={d_s}  MP={mp_s}  SD={sd_s}  "
                      f"t={rt_s}  [{res['Status']}]")

            except Exception as e:
                import traceback; traceback.print_exc()
                print(f"  ✗ [{run_no:>3}/{total}] w=({w1},{w2},{w3}) HATA: {e}")
                all_results.append({
                    "TestNo": case_id, "w1": w1, "w2": w2, "w3": w3,
                    "Status": f"ERROR:{e}",
                    "Dist": None, "MinPuan": None, "SD": None,
                    "ObjVal": None, "Runtime": None, "MIPGap": None,
                })

    # ── Final Özet ───────────────────────────────────────────
    total_elapsed = time.perf_counter() - batch_start
    h, rem = divmod(int(total_elapsed), 3600)
    m, s   = divmod(rem, 60)
    sure_s = f"{h}sa {m:02d}dak {s:02d}s" if h else \
             (f"{m}dak {s:02d}s" if m else f"{s}s")

    print(f"\n\n{'='*75}")
    print(f"  BATCH TAMAMLANDI — {total} çözüm  |  Toplam süre: {sure_s}")
    print(f"{'='*75}")
    print(f"  {'Test':>4}  {'w1':>3}  {'w2':>3}  {'w3':>3}  {'Status':<12}"
          f"  {'Dist':>8}  {'MinPuan':>8}  {'SD':>5}  {'t(s)':>6}  {'Gap':>7}")
    print(f"  {'-'*73}")

    for r in all_results:
        d_s  = f"{r['Dist']:.1f}"    if r['Dist']    is not None else "—"
        mp_s = f"{r['MinPuan']:.3f}" if r['MinPuan'] is not None else "—"
        sd_s = f"{r['SD']:.2f}"      if r['SD']      is not None else "—"
        rt_s = f"{r['Runtime']:.1f}" if r['Runtime'] is not None else "—"
        gp_s = f"{r['MIPGap']:.4f}"  if r['MIPGap']  is not None else "—"
        icon = "✓" if r["Status"] == "OPTIMAL"   else \
               "⏱" if r["Status"] == "TIME_LIMIT" else "✗"
        print(f"  {icon} {r['TestNo']:>4}  {r['w1']:>3}  {r['w2']:>3}  {r['w3']:>3}  "
              f"{r['Status']:<12}  {d_s:>8}  {mp_s:>8}  {sd_s:>5}  {rt_s:>6}  {gp_s:>7}")

    print(f"\n  Sonuçlar: {OUT_CSV}")
    print(f"{'='*75}")
