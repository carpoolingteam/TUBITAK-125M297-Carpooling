"""ver1_cevaplar.xlsx -> tutarlilik filtresi + AHP agirliklari + DEMATEL ic bagimlilik (ANP) donusumu + rapordaki ikili yonlu uyum puanlari (Bolum 3.2, esitlik 20-28).
Adimlar: (1) birebir tekrarlanan gonderimler ve tum karsilastirmalari 'Esit' olan yanit atilir
(2) CR<=0,10 aynen; 0,10<CR<=0,30 duzeltilir; CR>0,30 dislanir (3) AHP ozvektor agirliklari
(4) B_k, r_k, M_k=r_k(2B_k-1), c_ip=sum_k w_k(i)M_k(i->p) (5) 10/30/50 kisilik veri setleri."""
import pandas as pd, numpy as np, json
SEED, RI, CR_OK, CR_MAX, ALPHA = 2026, 1.45, 0.10, 0.30, 0.5
import sys
# Ham anket yanıtları kişisel veri içerdiğinden depoda paylaşılmamaktadır; çıktılar veri/uyum/ klasöründedir.
# Kullanım: python uyum_puanlari_anp.py <anket_yanitlari.xlsx>
SRC = sys.argv[1]
# Kriter sirasi eski dosyalarla ayni (kriterler.csv / Yonlu_Kriter_Puanlari)
K   = ["cinsiyet","yas","medeni_hal","egitim","pozisyon","sigara","muzik","dakiklik","sessizlik"]
AHP = {"Cinsiyet":"cinsiyet","Yaş / nesil":"yas","Medeni hâl":"medeni_hal","Eğitim seviyesi":"egitim",
       "Çalışan pozisyonu / meslek düzeyi":"pozisyon","Sigara kullanımı":"sigara","Müzik tercihleri":"muzik",
       "Dakiklik":"dakiklik","Sessizlik tercihi":"sessizlik"}
Q   = {"cinsiyet":"Q1","yas":"Q2","medeni_hal":"Q3","egitim":"Q4","pozisyon":"Q5","sigara":"Q6","muzik":"Q7","dakiklik":"Q8","sessizlik":"Q9"}
YAS = {"18–29":1,"30–44":2,"45–59":3,"60+":4}

def matris(js):
    A = np.ones((9, 9))
    for e in json.loads(js):
        l, r = K.index(AHP[e["left"]]), K.index(AHP[e["right"]]); v = float(e["ratio"])
        a = 1.0 if e["preferred"] == "Eşit" else (v if e["preferred"] == e["left"] else 1/v)
        A[l, r], A[r, l] = a, 1/a
    return A
def ahp(A):
    val, vec = np.linalg.eig(A); k = np.argmax(val.real); lam = val[k].real
    w = np.abs(vec[:, k].real); w /= w.sum()
    return w, lam, (lam-9)/8/RI
def duzelt(A):
    """En tutarsiz yargiyi (en buyuk a_ij*w_j/w_i sapmasi) ozvektor oranina dogru geometrik adimla ceker, CR<0,10 olana dek."""
    A = A.copy(); degisen = set()
    for _ in range(500):
        w, lam, cr = ahp(A)
        if cr < CR_OK: break
        E = A * np.outer(1/w, w); E = np.maximum(E, 1/E); np.fill_diagonal(E, 0)
        i, j = np.unravel_index(np.argmax(E), E.shape)
        A[i, j] = A[i, j]**ALPHA * (w[i]/w[j])**(1-ALPHA); A[j, i] = 1/A[i, j]
        degisen.add((min(i, j), max(i, j)))
    return A, len(degisen)

d = pd.read_excel(SRC); d["Excel_satir"] = np.arange(len(d)) + 2
cols = [c for c in d.columns if c not in ("timestamp", "Excel_satir")]
d["tekrar"] = d.duplicated(subset=cols)
d["hep_esit"] = [all(e["preferred"] == "Eşit" for e in json.loads(j)) for j in d.ahp_pairwise_json]
u = d[~d.tekrar & ~d.hep_esit].copy()

kayit, W = [], []
for _, r in u.iterrows():
    A0 = matris(r.ahp_pairwise_json); w0, _, cr0 = ahp(A0)
    if cr0 > CR_MAX: continue
    A1, n = (A0, 0) if cr0 <= CR_OK else duzelt(A0)
    w1, _, cr1 = ahp(A1)
    rho = pd.Series(w0).rank().corr(pd.Series(w1).rank(), method="spearman")
    kayit.append(dict(Excel_satir=r.Excel_satir, CR_ilk=round(cr0, 4), CR_son=round(cr1, 4),
                      Duzeltildi=cr0 > CR_OK, Degisen_yargi=n, Spearman_agirlik=round(rho, 3)))
    W.append(w1)
kat = pd.DataFrame(kayit); W = np.array(W)

# --- DEMATEL tabanli ic bagimlilik (ANP) donusumu ---------------------------------
# Tablo 3.5: esik (0,18) ustu iliskiler, (etkileyen, etkilenen, t)
DEM = [("yas","cinsiyet",0.309), ("pozisyon","dakiklik",0.264), ("yas","muzik",0.260),
       ("sigara","sessizlik",0.259), ("egitim","pozisyon",0.259), ("sessizlik","muzik",0.255),
       ("yas","dakiklik",0.247), ("yas","medeni_hal",0.241), ("muzik","sessizlik",0.237),
       ("pozisyon","sessizlik",0.231), ("medeni_hal","cinsiyet",0.207)]
# Bagimlilik matrisi (DANP yonu): sutun j = kriter j'nin kendisi (1) + etkiledigi kriterler (t_ji);
# sutunlar 1'e normalize -> sutun-stokastik. w_ANP = Wdep · w_AHP (tek adim ic bagimlilik).
Wdep = np.eye(len(K))
for a_, b_, tv in DEM:
    Wdep[K.index(b_), K.index(a_)] = tv
Wdep = Wdep / Wdep.sum(axis=0, keepdims=True)
W_AHP = W.copy()
W = W_AHP @ Wdep.T
assert np.allclose(W.sum(1), 1)
sec = u.set_index("Excel_satir").loc[kat.Excel_satir].reset_index()   # veri toplama sirasi
N = len(sec); print("Secilen katilimci:", N)

# --- Ozellikler, benzerlik (B), tercih yonu (r), yonlu puan (M) ---
muz = [set(m.strip() for m in str(x).split(";")) if pd.notna(x) and str(x).strip() else None for x in sec.music]
def B(k, i, p):
    a, b = sec.iloc[i], sec.iloc[p]
    if k == "cinsiyet":   return int(a.gender == b.gender)
    if k == "medeni_hal": return int(a.marital == b.marital)
    if k == "yas":        return int(abs(YAS[a.age_range] - YAS[b.age_range]) <= 1)
    if k == "pozisyon":   return int(a.position == b.position)
    if k == "egitim":     return int(a.education == b.education)
    if k == "sigara":     return int(a.smoking == b.smoking)
    if k == "sessizlik":  return int(abs(a.silence - b.silence) <= 1)
    if k == "dakiklik":   return int(abs(a.punctuality_score - b.punctuality_score) <= 1)
    if k == "muzik":
        if muz[i] is None or muz[p] is None: return None        # eksik yanit: farklilik sayilmaz -> M=0
        return int(len(muz[i] & muz[p]) / len(muz[i] | muz[p]) >= 0.5)
R = np.array([[1 if sec.iloc[i][Q[k]] >= 4 else (0 if sec.iloc[i][Q[k]] == 3 else -1) for k in K] for i in range(N)])
Bm = np.full((N, N, 9), np.nan); M = np.zeros((N, N, 9))
for i in range(N):
    for p in range(N):
        if i == p: continue
        for k, kk in enumerate(K):
            b = B(kk, i, p); Bm[i, p, k] = np.nan if b is None else b
            M[i, p, k] = 0 if b is None else R[i, k] * (2*b - 1)
C = np.einsum("ik,ipk->ip", W, M); np.fill_diagonal(C, np.nan)

# --- 50 kisilik: profil duzeyinde yeniden ornekleme (30 + 20 yerine koymadan), kopya cifti = profilin ortalama puani ---
rng = np.random.default_rng(SEED)
atama = np.concatenate([np.arange(N), rng.choice(N, 50 - N, replace=False)]); rng.shuffle(atama)
Mself = np.array([M[i, [p for p in range(N) if p != i]].mean(0) for i in range(N)])
def M_of(a, b): return Mself[a] if a == b else M[a, b]
# --- 10 kisilik: 30 kisinin rastgele siralamasinda ilk 10 (raporla ayni kurgu) ---
on = np.sort(rng.permutation(N)[:10])

def uzun(idx):
    rows = []
    for x, a in enumerate(idx):
        for y, b in enumerate(idx):
            if x == y: continue
            m = M_of(a, b); rows.append([x+1, y+1, *m, round(float(W[a] @ m), 4)])
    return pd.DataFrame(rows, columns=["Kisi_Kaynak","Kisi_Hedef", *["M_"+k for k in K], "c_ip"])
def agirlik(idx): 
    df = pd.DataFrame(W[idx].round(5), columns=["S_"+k for k in K]); df.insert(0, "Kisi", np.arange(1, len(idx)+1)); return df
def matrisC(idx):
    c = np.array([[np.nan if x == y else W[a] @ M_of(a, b) for y, b in enumerate(idx)] for x, a in enumerate(idx)])
    return pd.DataFrame(c.round(4), index=range(1, len(idx)+1), columns=range(1, len(idx)+1))

kat.insert(0, "Kisi_30", np.arange(1, N+1))
for k in K: kat["wAHP_"+k] = W_AHP[:, K.index(k)].round(5)
for k in K: kat["w_"+k] = W[:, K.index(k)].round(5)
for k in K: kat["r_"+k] = R[:, K.index(k)]
def oz(v): v = v[~np.isnan(v)]; return [len(v), v.mean(), v.std(), v.min(), np.median(v), v.max(), (v < 0).mean()]
c50 = matrisC(atama).to_numpy()
tani = pd.DataFrame([oz(C.ravel()), oz(c50.ravel())], index=["30x30", "50x50"],
                    columns=["Cift","Ortalama","Std","Min","Medyan","Maks","Negatif_orani"]).round(4)
ozet = pd.DataFrame({"Adim": ["Toplam satir", "Birebir tekrar gonderim", "Tum yargilar 'Esit'", "Bilgi tasiyan benzersiz yanit",
    "CR<=0,10 (aynen)", "0,10<CR<=0,30 (duzeltildi)", "CR>0,30 (dislandi)", "Analize giren katilimci"],
    "Sayi": [len(d), int(d.tekrar.sum()), int((~d.tekrar & d.hep_esit).sum()), len(u),
             int((~kat.Duzeltildi).sum()), int(kat.Duzeltildi.sum()), len(u) - N, N]})

import os
os.makedirs("ANP", exist_ok=True); os.chdir("ANP")
with pd.ExcelWriter("uyum_verisi_ANP.xlsx") as xw:
    pd.DataFrame(Wdep.round(4), index=K, columns=K).to_excel(xw, sheet_name="Bagimlilik_Matrisi")
    ozet.to_excel(xw, sheet_name="Ozet", index=False)
    kat.to_excel(xw, sheet_name="Katilimcilar_30", index=False)
    uzun(np.arange(N)).to_excel(xw, sheet_name="Yonlu_Kriter_Puanlari_30", index=False)
    pd.DataFrame({"Kisi_50": np.arange(1, 51), "Kisi_30": atama+1}).to_excel(xw, sheet_name="Atama_50", index=False)
    pd.DataFrame({"Kisi_10": np.arange(1, 11), "Kisi_30": on+1}).to_excel(xw, sheet_name="Atama_10", index=False)
    tani.to_excel(xw, sheet_name="Tanisal")
for n, idx in [(10, on), (30, np.arange(N)), (50, atama)]:
    agirlik(idx).to_csv(f"kriterler_{n}.csv", index=False, encoding="utf-8-sig")
    matrisC(idx).to_csv(f"uyum_matrisi_{n}x{n}.csv")
uzun(atama).to_csv("yonlu_kriter_puanlari_50.csv", index=False)
print(ozet.to_string(index=False)); print(tani.to_string())
print(kat[["Kisi_30","Excel_satir","CR_ilk","CR_son","Degisen_yargi","Spearman_agirlik"]].to_string(index=False))
print("Ortalama agirliklar:", dict(zip(K, W.mean(0).round(3))))
print("Sifir agirlik:", int((W < 1e-6).sum()), " r dagilimi:", {k: dict(zip(*np.unique(R[:, K.index(k)], return_counts=True))) for k in K})
