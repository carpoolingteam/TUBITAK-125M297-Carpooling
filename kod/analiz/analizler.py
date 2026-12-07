# -*- coding: utf-8 -*-
"""
125M297 sonuç raporundaki Bölüm 4 tablolarını ve Ek C'yi depodaki sonuç dosyalarından yeniden üretir.

Kullanım (depo kök klasöründen):
    python kod/analiz/analizler.py
    python kod/analiz/analizler.py --kok . --cikti sonuclar/tablolar

Üretilen dosyalar (sonuclar/tablolar/):
    T4_1_skalerlestirme_ozeti.csv        Tablo 4.1–4.3 (yöntem × test özeti, katkı, süre sınırı, Gap)
    T4_4_igd_plus.csv                    Tablo 4.4 (Test 1–8, skalerleştirme referans cephesine göre IGD+)
    T4_5_genisletilmis_cephe.csv         Tablo 4.5
    T4_6_10_metasezgisel.csv             Tablo 4.6–4.10 (ortak referanslı 1−HV, Wilcoxon, A12, katkı, süre)
    T4_6_10_kosu_bazinda_1HV.csv         Her koşunun 1−HV değeri
    T4_11_13_duyarlilik.csv              Tablo 4.11–4.13 (paylaşımsız senaryolar ve ödünleşim)
    T4_14_gurobi_30.csv                  Tablo 4.14 (30 çalışanlı ağırlıklandırılmış toplam ve metasezgisel karşılaştırması)
    EkC_temsilci_cozumler.csv            Tablo C.1
    EkC_tam_pareto_cepheleri.csv         Tüm testlerin genişletilmiş Pareto cepheleri

Amaç vektörü en küçükleme yönünde (toplam mesafe, −ψ, δ) olarak işlenir.
"""
import argparse, glob, os
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

ap = argparse.ArgumentParser()
ap.add_argument("--kok", default=".", help="depo kök klasörü")
ap.add_argument("--cikti", default=None, help="çıktı klasörü (varsayılan: sonuclar/tablolar)")
A = ap.parse_args()
K = os.path.abspath(A.kok)
OUT = A.cikti or os.path.join(K, "sonuclar", "tablolar")
os.makedirs(OUT, exist_ok=True)
SK = os.path.join(K, "sonuclar", "skalerlestirme")
META = {a: os.path.join(K, "sonuclar", "metasezgisel", a) for a in ["CBPS", "NSGA-II", "NSGA-II+"]}
rd = lambda p: pd.read_csv(p, encoding="utf-8-sig")


# ------------------------------------------------------------------ yardımcılar
def nd(X):
    """Baskın olmayan noktalar (en küçükleme), tekrarlar elenmiş."""
    X = np.unique(np.round(np.asarray(X, float), 6), axis=0)
    return X[[i for i in range(len(X)) if not np.any(np.all(X <= X[i], 1) & np.any(X < X[i], 1))]]


def hv2(P, rx, ry):
    P = P[np.argsort(P[:, 0])]; a = 0.0; by = ry
    for x, y in P:
        if y < by:
            a += (rx - x) * (by - y); by = y
    return a


def hv3(P, r=1.1):
    """Üç boyutlu hiperhacim (dilimleme), referans noktası (r, r, r)."""
    P = P[np.all(P < r, 1)]
    if not len(P):
        return 0.0
    zs = np.unique(P[:, 2]); v = 0.0
    for k, z in enumerate(zs):
        zn = zs[k + 1] if k + 1 < len(zs) else r
        v += hv2(P[P[:, 2] <= z][:, :2], r, r) * (zn - z)
    return v


def igd_plus(R, A_, lo, rng):
    Rn = (R - lo) / rng; An = (A_ - lo) / rng
    return float(np.mean([np.min(np.sqrt((np.maximum(An - r, 0) ** 2).sum(1))) for r in Rn]))


def a12(x, y):
    return float(((x[:, None] < y[None, :]).sum() + 0.5 * (x[:, None] == y[None, :]).sum()) / (len(x) * len(y)))


def mwu(x, y):
    if np.allclose(x, x[0]) and np.allclose(y, y[0]) and np.isclose(x[0], y[0]):
        return 1.0
    return mannwhitneyu(x, y, alternative="two-sided").pvalue


def kosular(alg, t):
    """{seed_dosyası: amaç dizisi}, özet tablosu"""
    runs = {}
    for f in sorted(glob.glob(os.path.join(META[alg], f"test{t}", "seed*", "archive.csv"))):
        d = pd.read_csv(f)
        runs[f] = np.column_stack([d.f1_distance, -d.min_puan, d.f3_SD]).astype(float)
    ozet = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(META[alg], f"test{t}", "seed*", "archive_summary.csv"))])
    return runs, ozet


# ------------------------------------------------------------------ skalerleştirme (Test 1–8)
def skalerlestirme_yukle():
    M = {}
    w = rd(os.path.join(SK, "agirlikli_toplam.csv")); w = w[w.TestNo <= 8].copy()
    w["Psi"], w["Rt"], w["Gap"] = w.MinPuan, w.Runtime, w.MIPGap; M["Ağırlıklandırılmış toplam"] = w
    e = rd(os.path.join(SK, "epsilon_kisit.csv")); e = e[e.Tip == "eps"].copy()
    e["Rt"], e["Gap"] = e.Runtime_toplam, e.MIPGap_dist; M["ε-kısıt"] = e
    b = rd(os.path.join(SK, "benson.csv")); b["Psi"], b["Rt"], b["Gap"] = b.MinPuan, b.Runtime, b.MIPGap; M["Benson"] = b
    c = rd(os.path.join(SK, "chebyshev.csv")); c["Psi"], c["Rt"], c["Gap"] = c.MinPuan, c.Runtime, c.MIPGap; M["Ağırlıklı Chebyshev"] = c
    s = rd(os.path.join(SK, "pascoletti_serafini.csv")); s["Psi"], s["Rt"], s["Gap"] = s.MinPuan, s.Runtime, s.MIPGap; M["Pascoletti–Serafini"] = s
    return M


amac = lambda df: np.column_stack([df.Dist, -df.Psi, df.SD]).astype(float)
M = skalerlestirme_yukle()
REF, rows = {}, []
for t in range(1, 9):
    pts = {m: amac(df[(df.TestNo == t) & df.Dist.notna()]) for m, df in M.items()}
    U = nd(np.vstack([p for p in pts.values() if len(p)])); REF[t] = U
    for m, df in M.items():
        d = df[df.TestNo == t]; st = d.Status.astype(str)
        own = nd(pts[m]) if len(pts[m]) else np.zeros((0, 3))
        rows.append(dict(Test=t, Yontem=m, AltProblem=len(d), UygunCozum=int(d.Dist.notna().sum()),
                         Optimal=int((st == "OPTIMAL").sum()), SureSiniri=int(st.str.startswith("TIME_LIMIT").sum()),
                         Durduruldu=int(st.str.startswith("INTERRUPTED").sum()), Uygunsuz=int(st.str.startswith("INFEASIBLE").sum()),
                         RefKatki=sum(any(np.allclose(u, q, atol=1e-4) for q in own) for u in U), RefBoyut=len(U),
                         EnBuyukGap=d.Gap.max(), ToplamSure_s=d.Rt.sum()))
pd.DataFrame(rows).to_csv(os.path.join(OUT, "T4_1_skalerlestirme_ozeti.csv"), index=False, encoding="utf-8-sig")

igd, gen = [], []
for t in range(1, 9):
    R = REF[t]; lo, hi = R.min(0), R.max(0); rng = np.where(hi - lo > 1e-12, hi - lo, 1.0); toplu = {}
    for a in META:
        rs, _ = kosular(a, t); v = np.array([igd_plus(R, P, lo, rng) for P in rs.values()])
        P = nd(np.vstack(list(rs.values()))); toplu[a] = P
        igd.append(dict(Test=t, Algoritma=a, IGD_ort=v.mean(), IGD_std=v.std(ddof=1), IGD_eniyi=v.min(),
                        IGD_birlesik=igd_plus(R, P, lo, rng), BirlesikCephe=len(P), RefCephe=len(R)))
    X = nd(np.vstack([R] + list(toplu.values())))
    r = dict(Test=t, GenisletilmisCephe=len(X), Skalerlestirme=sum(any(np.allclose(x, q, atol=1e-4) for q in R) for x in X))
    for a, P in toplu.items():
        r[a] = sum(any(np.allclose(x, q, atol=1e-4) for q in P) for x in X)
    gen.append(r)
pd.DataFrame(igd).to_csv(os.path.join(OUT, "T4_4_igd_plus.csv"), index=False, encoding="utf-8-sig")
pd.DataFrame(gen).to_csv(os.path.join(OUT, "T4_5_genisletilmis_cephe.csv"), index=False, encoding="utf-8-sig")

# ------------------------------------------------------------------ metasezgisel karşılaştırma (Test 1–24)
rows, kos = [], []
for t in range(1, 25):
    Rr = {a: kosular(a, t) for a in META}
    U = nd(np.vstack([P for v in Rr.values() for P in v[0].values()])); lo, hi = U.min(0), U.max(0)
    rng = np.where(hi - lo > 1e-12, hi - lo, 1.0); href = hv3((U - lo) / rng)
    ihv = lambda P: 1 - hv3((nd(P) - lo) / rng) / href
    H = {a: np.array([ihv(P) for P in v[0].values()]) for a, v in Rr.items()}
    r = dict(Test=t, n=int(Rr["CBPS"][1].n_participant.iloc[0]), BirlesikCephe=len(U))
    for a, v in Rr.items():
        allP = np.vstack(list(v[0].values())); pool = nd(allP)
        for f, h in zip(v[0], H[a]):
            kos.append(dict(Test=t, Algoritma=a, Kosu=os.path.basename(os.path.dirname(f)), OneMinusHV=h))
        r.update({f"{a}_1HV_ort": H[a].mean(), f"{a}_1HV_std": H[a].std(ddof=1), f"{a}_1HV_eniyi": H[a].min(),
                  f"{a}_1HV_birlesik": ihv(pool), f"{a}_birlesik_cephe": len(pool),
                  f"{a}_katki": sum(any(np.allclose(u, q, atol=1e-6) for q in pool) for u in U),
                  f"{a}_sure_ort": v[1].wall_time_s.mean(), f"{a}_en_kisa_mesafe": allP[:, 0].min(),
                  f"{a}_en_yuksek_psi": -allP[:, 1].min()})
    for b in ["NSGA-II", "NSGA-II+"]:
        p = mwu(H["CBPS"], H[b])
        r[f"p_CBPS_{b}"] = p; r[f"A12_CBPS_{b}"] = a12(H["CBPS"], H[b])
        r[f"sonuc_CBPS_{b}"] = ("CBPS" if H["CBPS"].mean() < H[b].mean() else b) if p < 0.05 else "fark yok"
    rows.append(r)
pd.DataFrame(rows).to_csv(os.path.join(OUT, "T4_6_10_metasezgisel.csv"), index=False, encoding="utf-8-sig")
pd.DataFrame(kos).to_csv(os.path.join(OUT, "T4_6_10_kosu_bazinda_1HV.csv"), index=False, encoding="utf-8-sig")

# ------------------------------------------------------------------ duyarlılık analizi (Tablo 4.11–4.13)
TP = os.path.join(K, "veri", "test_problemleri")
rows = []
for t in range(1, 25):
    D = pd.read_csv(f"{TP}/Distance_Matrix/distance_matrix_test{t}.csv", index_col=0); D.columns = D.columns.astype(int); n = max(D.index) - 1
    co = pd.read_csv(f"{TP}/Car_Owner/car_owner_test{t}.csv", header=None, index_col=0)[1]
    Sc = pd.read_csv(f"{TP}/Schedule/schedule_test{t}.csv", index_col=0); Sc.columns = Sc.columns.astype(int)
    own = {i: int(co.loc[i]) == 1 for i in range(1, n + 1)}
    att = {(i, d): int(Sc.loc[i, d]) == 1 for i in range(1, n + 1) for d in Sc.columns}
    b1 = sum(D.at[i, n + 1] for (i, d), a in att.items() if a and own[i]); b1c = sum(1 for (i, d), a in att.items() if a and own[i])
    b2 = sum(D.at[i, n + 1] for (i, d), a in att.items() if a); b2c = sum(att.values())
    Aall = pd.concat([pd.read_csv(f) for a in META for f in glob.glob(os.path.join(META[a], f"test{t}", "seed*", "archive.csv"))])
    X = np.column_stack([Aall.f1_distance, -Aall.min_puan, Aall.f3_SD])
    F = Aall.iloc[[i for i in range(len(X)) if not np.any(np.all(X <= X[i], 1) & np.any(X < X[i], 1))]]
    F = F.drop_duplicates(subset=["f1_distance", "min_puan", "f3_SD"]).sort_values("f1_distance")
    md = F.iloc[0]; mp = F.sort_values(["min_puan", "f1_distance"], ascending=[False, True]).iloc[0]
    Z = np.column_stack([F.f1_distance, -F.min_puan, F.f3_SD]).astype(float); lo, hi = Z.min(0), Z.max(0)
    cp = F.iloc[int(np.argmin(np.linalg.norm((Z - lo) / np.where(hi - lo > 1e-12, hi - lo, 1), axis=1)))]
    rows.append(dict(Test=t, n=n, AracSahipligi=round(100 * sum(own.values()) / n), OfisKatilimi=round(100 * b2c / (n * len(Sc.columns))),
                     B1_km=b1, B2_km=b2, B1_arac=b1c, B2_arac=b2c, Cephe=len(F), EnKisa_km=md.f1_distance, EnKisa_arac=int(md.total_cars),
                     Tasarruf_B1=100 * (1 - md.f1_distance / b1), Tasarruf_B2=100 * (1 - md.f1_distance / b2),
                     AracTasarrufu_B2=100 * (1 - md.total_cars / b2c), AracBasinaKisi=b2c / md.total_cars,
                     delta_min=int(F.f3_SD.min()), delta_max=int(F.f3_SD.max()), psi_min=F.min_puan.min(), psi_max=F.min_puan.max(),
                     arac_min=int(F.total_cars.min()), arac_max=int(F.total_cars.max()),
                     EnYuksekUyum_EkMesafe=100 * (mp.f1_distance / md.f1_distance - 1),
                     Uzlasik_km=cp.f1_distance, Uzlasik_psi=cp.min_puan, Uzlasik_delta=int(cp.f3_SD),
                     Uzlasik_Tasarruf_B2=100 * (1 - cp.f1_distance / b2)))
pd.DataFrame(rows).to_csv(os.path.join(OUT, "T4_11_13_duyarlilik.csv"), index=False, encoding="utf-8-sig")

# ------------------------------------------------------------------ 30 çalışanlı Gurobi (Tablo 4.14)
g30 = os.path.join(K, "sonuclar", "gurobi_30", "agirlikli_toplam_30.csv")
if os.path.exists(g30):
    W = rd(g30); N = pd.read_csv(os.path.join(SK, "normalize_obj_weight_gurobi.csv"), index_col=0)
    rows = []
    for t, g in W.groupby("TestNo"):
        Wd = 1 / N.loc[t, "Max_Distance"]  # Gurobi kodlarının kullandığı (kaydırılmış) katsayı
        Aa = {a: pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(META[a], f"test{t}", "seed*", "archive.csv"))]) for a in META}
        for _, x in g.iterrows():
            r = dict(Test=t, w=f"({x.w1},{x.w2},{x.w3})", Durum=x.Status, Gurobi_amac=x.ObjVal, EnIyiSinir=x.ObjBound, Gap=x.MIPGap, Sure=x.Runtime)
            for a, d in Aa.items():
                v = (x.w1 * Wd * d.f1_distance - x.w2 * d.min_puan / 8 + x.w3 * d.f3_SD / 4 + 0.5).min()
                r[f"{a}_amac"] = v; r[f"{a}_sinira_uzaklik"] = (v - x.ObjBound) / v
            rows.append(r)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "T4_14_gurobi_30.csv"), index=False, encoding="utf-8-sig")

# ------------------------------------------------------------------ Ek C
AB = {"Ağırlıklandırılmış toplam": "AT", "ε-kısıt": "ε", "Benson": "B", "Ağırlıklı Chebyshev": "Ch", "Pascoletti–Serafini": "PS"}
SIRA = ["AT", "ε", "B", "Ch", "PS", "CBPS", "NSGA-II", "NSGA-II+"]
tam, tem = [], []
for t in range(1, 25):
    P = []
    if t <= 8:
        for m, df in M.items():
            d = df[(df.TestNo == t) & df.Dist.notna()]
            P += [(round(x.Dist, 6), round(x.Psi, 6), int(round(x.SD)), AB[m]) for x in d.itertuples()]
    for a in META:
        for f in glob.glob(os.path.join(META[a], f"test{t}", "seed*", "archive.csv")):
            d = pd.read_csv(f); P += [(round(x.f1_distance, 6), round(x.min_puan, 6), int(x.f3_SD), a) for x in d.itertuples()]
    G = pd.DataFrame(P, columns=["Mesafe", "Psi", "Delta", "Y"]).groupby(["Mesafe", "Psi", "Delta"]).Y \
          .agg(lambda s: ", ".join(sorted(set(s), key=SIRA.index))).reset_index().rename(columns={"Y": "BulanYontemler"})
    X = np.column_stack([G.Mesafe, -G.Psi, G.Delta]).astype(float)
    F = G.iloc[[i for i in range(len(X)) if not np.any(np.all(X <= X[i] + 1e-9, 1) & np.any(X < X[i] - 1e-9, 1))]].copy()
    # Bulan yöntemler: kayıtlardaki yuvarlama farkları nedeniyle aynı çözüm yöntemlere göre
    # 5.–6. ondalıkta farklı yazılabildiğinden, rapordaki gösterim duyarlılığında (mesafe 0,01 km,
    # ψ 0,0001) aynı olan tüm kayıtlar o çözümü bulmuş sayılır.
    PP = pd.DataFrame(P, columns=["Mesafe", "Psi", "Delta", "Y"])
    F["BulanYontemler"] = [", ".join(sorted(set(PP.Y[(abs(PP.Mesafe - r.Mesafe) < 0.005) & (abs(PP.Psi - r.Psi) < 5e-5)
                                                      & (PP.Delta == r.Delta)]), key=SIRA.index)) for r in F.itertuples()]
    F.insert(0, "Test", t); tam.append(F)
    Z = np.column_stack([F.Mesafe, -F.Psi, F.Delta]).astype(float); lo, hi = Z.min(0), Z.max(0)
    sec = [("En kısa mesafe", F.sort_values(["Mesafe", "Psi", "Delta"], ascending=[True, False, True]).iloc[0]),
           ("En yüksek uyum", F.sort_values(["Psi", "Mesafe", "Delta"], ascending=[False, True, True]).iloc[0]),
           ("En düşük δ", F.sort_values(["Delta", "Mesafe", "Psi"], ascending=[True, True, False]).iloc[0]),
           ("Uzlaşık", F.iloc[int(np.argmin(np.linalg.norm((Z - lo) / np.where(hi - lo > 1e-12, hi - lo, 1), axis=1)))])]
    for k, x in sec:
        tem.append(dict(Test=t, CepheBoyutu=len(F), Cozum=k, Mesafe=x.Mesafe, Psi=x.Psi, Delta=int(x.Delta), BulanYontemler=x.BulanYontemler))
pd.concat(tam).to_csv(os.path.join(OUT, "EkC_tam_pareto_cepheleri.csv"), index=False, encoding="utf-8-sig")
pd.DataFrame(tem).to_csv(os.path.join(OUT, "EkC_temsilci_cozumler.csv"), index=False, encoding="utf-8-sig")
print("Tablolar üretildi:", OUT)
