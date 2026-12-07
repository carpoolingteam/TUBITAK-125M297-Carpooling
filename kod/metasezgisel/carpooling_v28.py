#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import sys as _sys
# Windows'ta çıktı dosyaya yönlendirilince cp1254 kullanılır ve ψ, α, ═ gibi karakterlerde
# UnicodeEncodeError oluşur → çıktıyı UTF-8'e çevir.
for _st in (_sys.stdout, _sys.stderr):
    try:
        _st.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
import os
import argparse

import pandas as pd
import time
import random
import math
import numpy as np
import itertools
import copy
from openpyxl import load_workbook, Workbook
import openpyxl

# ============================================================
# PARAMETRE AYARLARI  (v27 — komut satırından tune edilebilir)
# ============================================================
# Argüman verilmezse TÜM varsayılanlar v26 ile birebir aynıdır; yani
# `python carpooling_v27.py` çalıştırınca davranış v26 ile özdeştir.
# irace/tuning için her parametre --arg olarak override edilir.
_parser = argparse.ArgumentParser(description="Carpooling metasezgisel (v28: 10/30/50 kişi, yeni uyum verisi)")
# — Problem —
_parser.add_argument("--test",              type=int,   default=8)
# — Bütçe / yoğunluk —
_parser.add_argument("--outer",             type=int,   default=100)
_parser.add_argument("--inner",             type=int,   default=100)
_parser.add_argument("--no_improve",        type=int,   default=40)
_parser.add_argument("--inner_no_improve",  type=int,   default=40)
_parser.add_argument("--run_count",         type=int,   default=1)
_parser.add_argument("--time_cap",          type=float, default=300.0,
                     help="saniye; instance başına duvar-saati sınırı (5 dk = 300)")
# — Çeşitlilik / arşiv —
_parser.add_argument("--top_n",             type=int,   default=35)
_parser.add_argument("--archive_limit",     type=int,   default=50)
_parser.add_argument("--beam_width",        type=int,   default=20)
# — Arama davranışı —
_parser.add_argument("--force_rand",        type=float, default=0.60,
                     help="rastgele başlangıç olasılığı (keşif/sömürü dengesi)")
_parser.add_argument("--perturb_min",       type=int,   default=3)
_parser.add_argument("--perturb_max",       type=int,   default=6)
_parser.add_argument("--max_extra_cars",    type=int,   default=2,
                     help="min araç sayısına eklenebilecek ekstra araç (mCenter<4)")
_parser.add_argument("--max_extra_cars_big", type=int,  default=1,
                     help="mCenter>=4 iken üst sınır (30-kişi combo patlamasını önler)")
_parser.add_argument("--max_combos",        type=int,   default=0,
                     help="Deterministik modda taranacak max sürücü kombinasyonu "
                          "(0=sınırsız). Büyük problemlerde şart: aşılırsa rastgele "
                          "örneklenir, böylece tek gün dakikalarca sürmez.")
_parser.add_argument("--exact_max_non",     type=int,   default=9,
                     help="Brute-force partisyon (ncar=2/3) yalnızca yolcu sayısı "
                          "bu değerden küçük/eşitken kullanılır. Maliyet 3^n olduğu "
                          "için 30-kişilik problemlerde kritik (9 → 3^9≈20bin). "
                          "Aşılırsa hızlı savings sezgiseline düşülür.")
_parser.add_argument("--move_probs",        type=str,   default="0.20,0.30,0.10,0.20,0.10,0.10",
                     help="6 operatör olasılığı: swap,drvswap,relocate,drv_relocate,add,remove")
# — Skalarizasyon / weight-sweep —
_parser.add_argument("--consec_w",          type=float, default=1.0,
                     help="ardışık penaltı ölçek katsayısı (skalar arama içinde)")
_parser.add_argument("--weight_sweep",      type=int,   default=0,
                     help="1: Dirichlet ağırlık süpürme aktif (Pareto cephesini yay)")
_parser.add_argument("--dirichlet_alpha",   type=float, default=1.0,
                     help="Dirichlet konsantrasyonu (1=düzgün simpleks, >1 merkeze toplar)")
# — Uyum verisi (v28) —
_parser.add_argument("--uyum_file",         type=str,   default=None,
                     help="Uyum matrisi CSV yolu. Verilmezse Test_Problems/uyum_matrisi_{n}x{n}.csv "
                          "(n = test problemindeki çalışan sayısı) kullanılır.")
_parser.add_argument("--psi_mode",          type=str,   default="avg", choices=["avg", "sum"],
                     help="avg: ψ = min_i (haftalık uyum / ofis günü sayısı) [varsayılan]; "
                          "sum: ψ = min_i haftalık toplam uyum (v27 tanımı)")
_parser.add_argument("--psi_max",           type=float, default=0.0,
                     help="Uyum amacının normalizasyon sınırı ψ^Max (ψ^U = -ψ^Max). 0 = otomatik: "
                          "avg modunda 4 (W_PUAN = -1/8), sum modunda 4 × en fazla ofis günü.")
# — Çalıştırma —
_parser.add_argument("--seed",              type=int,   default=None,
                     help="tekrarlanabilirlik için tohum (irace her deneme için farklı verir)")
_parser.add_argument("--archive_out",       type=str,   default=None,
                     help="Pareto arşivi CSV yolu (evaluate.py/irace okur)")
_parser.add_argument("--out_dir",           type=str,   default=".",
                     help="v28: tüm çıktı dosyalarının klasörü. Paralel koşularda her koşuya "
                          "ayrı klasör verin; aksi halde Excel dosyaları birbirinin üzerine yazar.")
_parser.add_argument("--quiet",             type=int,   default=0,
                     help="1: ayrıntılı dökümleri sustur (irace hızı için)")
# Jupyter/interaktif ortamda bilinmeyen argümanları yok say
_args, _unknown = _parser.parse_known_args()

test_problem           = _args.test
CAR_CAPACITY           = 5
NO_IMPROVE_LIMIT       = _args.no_improve
INNER_NO_IMPROVE_LIMIT = _args.inner_no_improve
TOP_N_LIMIT            = _args.top_n
ARCHIVE_LIMIT          = _args.archive_limit
outerIteration         = _args.outer
innerIteration_base    = _args.inner
run_count              = _args.run_count

# — v27 yeni parametreler (global config) —
BEAM_WIDTH_CFG      = _args.beam_width
FORCE_RAND_P        = _args.force_rand
PERTURB_MIN         = max(1, _args.perturb_min)
PERTURB_MAX         = max(PERTURB_MIN, _args.perturb_max)   # min>max ise düzelt
MAX_EXTRA_CARS      = _args.max_extra_cars
MAX_EXTRA_CARS_BIG  = _args.max_extra_cars_big
MAX_COMBOS          = max(0, _args.max_combos)
EXACT_MAX_NON       = max(0, _args.exact_max_non)
COMBO_HARD_LIMIT    = 200_000   # v28: max_combos=0 iken izin verilen en fazla kombinasyon
CONSEC_W            = _args.consec_w
WEIGHT_SWEEP        = bool(_args.weight_sweep)
DIRICHLET_ALPHA     = _args.dirichlet_alpha
TIME_CAP            = _args.time_cap
QUIET               = bool(_args.quiet)
ARCHIVE_OUT         = _args.archive_out
OUT_DIR             = _args.out_dir
os.makedirs(OUT_DIR, exist_ok=True)
_RUN_T0             = time.time()   # v28: çözüm bulunma zamanı ve toplam süre için

# MOVE_PROBS → normalize + kümülatif eşikler (iç döngü operatör seçimi)
try:
    _mp = [float(x) for x in _args.move_probs.split(",")]
    assert len(_mp) == 6 and sum(_mp) > 0 and all(p >= 0 for p in _mp)
except Exception:
    _mp = [0.20, 0.30, 0.10, 0.20, 0.10, 0.10]
_mp_sum    = sum(_mp)
MOVE_PROBS = [p / _mp_sum for p in _mp]        # normalize (toplam=1)
MOVE_CUM   = []                                # kümülatif eşikler
_acc = 0.0
for _p in MOVE_PROBS:
    _acc += _p
    MOVE_CUM.append(_acc)
MOVE_CUM[-1] = 1.0                             # yuvarlama güvencesi

# — Tekrarlanabilirlik —
if _args.seed is not None:
    random.seed(_args.seed)
    np.random.seed(_args.seed)

def _log(*a, **k):
    """QUIET modda ayrıntılı çıktıyı sustur (irace toplu koşuları için)."""
    if not QUIET:
        print(*a, **k)

# ============================================================
# DOSYA YÜKLEME
# ============================================================
try:
    # ── Klasör yolu (Test_Problems'ı otomatik bul) ──────────
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    PARENT_DIR = os.path.dirname(SCRIPT_DIR)

    # Test_Problems'ı sırayla dene: (1) script ile aynı klasör,
    # (2) bir üst klasör (eski düzen), (3) çalışma dizini.
    # İlk mevcut olanı seç → elle yol yazmaya gerek kalmaz.
    _candidates = [
        os.path.join(SCRIPT_DIR, "Test_Problems"),
        os.path.join(PARENT_DIR, "Test_Problems"),
        os.path.join(os.getcwd(), "Test_Problems"),
    ]
    _DATA_DIR = next((c for c in _candidates if os.path.isdir(c)), _candidates[0])

    # (Gerekirse yukarıyı silip elle sabitleyebilirsiniz: _DATA_DIR = "<yol>/Test_Problems")

    # ── Dosya Okuma İşlemleri ───────────────────────────────
    excel_filename = os.path.join(OUT_DIR, f'Test{test_problem}.xlsx')
    wb = Workbook()
    wb.save(filename=excel_filename)
    wb = load_workbook(excel_filename)
    work_sheet = wb.active

    car_owner_path = os.path.join(_DATA_DIR, f"car_owner_test{test_problem}.csv")
    schedule_path = os.path.join(_DATA_DIR, f"schedule_test{test_problem}.csv")
    distance_path = os.path.join(_DATA_DIR, f"distance_matrix_test{test_problem}.csv")
    weights_path = os.path.join(_DATA_DIR, "normalize_obj_weight.csv")

    # Önce dosyalar var mı diye kontrol edelim ki nokta atışı hata versin
    for path in [car_owner_path, schedule_path, distance_path, weights_path]:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Dosya bulunamadı: {path}")

    # v28: başlık satırları yüzünden sütunlar metin (object) okunabilir → sayıya çevir
    _num = lambda df: df.apply(pd.to_numeric, errors="raise").to_numpy()
    carOwner = _num(pd.read_csv(car_owner_path, header=None).iloc[1:, 1:])
    schedule = _num(pd.read_csv(schedule_path, header=None).iloc[2:, 1:])
    distance = _num(pd.read_csv(distance_path, header=None).iloc[2:, 2:]).astype(float)
    weights  = pd.read_csv(weights_path, header=None).iloc[1:, 1:].to_numpy()

    if test_problem - 1 >= len(weights):
        raise ValueError(f"normalize_obj_weight.csv içinde Test {test_problem} satırı yok "
                         f"(dosyada {len(weights)} test var). 50 kişilik testler için "
                         f"normalizasyon katsayılarını bu dosyaya ekleyin.")
    norm_distance = float(weights[test_problem - 1][2])
    norm_consecutive = float(weights[test_problem - 1][5])
    if not (np.isfinite(norm_distance) and np.isfinite(norm_consecutive)):
        raise ValueError(f"normalize_obj_weight.csv Test {test_problem} satırında eksik değer var.")

except Exception as e:
    raise SystemExit(f"\nHATA: İşlem durduruldu: {e}\n")

# ============================================================
# 3. AMAÇ: ARAÇ İÇİ UYUM PUANI
# ============================================================
# f2_norm  = W_PUAN * min_puan + 0.5,  W_PUAN = -1 / (2 ψ^Max)  (ψ^Max aşağıda hesaplanır)
# min_puan = min_i(Σ_t Σ_{p ∈ aynı araç} c(i,p))

# Uyum verisi (v28): Test_Problems/uyum_matrisi_{n}x{n}.csv dosyasından okunur;
# yükleme, çalışan sayısı (nParticipant) belli olduktan sonra aşağıda yapılır.
_c_puan   = {}     # (i, p) → c_ip  (kişi i'nin kişi p'ye verdiği yönlü uyum skoru)
_has_puan = False


def compute_f2(sol, starters):
    """
    Tek bir günün çözümü için araç içi uyum puanlarını döner.
    (Gün bazında birikim için compute_f2_weekly kullanın.)
    """
    if not _has_puan:
        return {}
    puan_kisi = {}
    for r in range(len(starters)):
        drv  = int(starters[r])
        grup = [drv] + [int(p) for p in sol[r]]
        for i in grup:
            puan_kisi[i] = sum(_c_puan.get((i, p), 0.0) for p in grup if p != i)
    return puan_kisi


def weekly_min_puan(week_sol, week_starters):
    """v28: haftalık uyum amacı ψ.
    φ_i = Σ_t Σ_{p ∈ aynı araç, gün t} c(i,p);  ψ = min_{i ∈ I+} φ_i / n_i
    I+ = en az bir gün ofise gelen çalışanlar, n_i = ofis günü sayısı.
    --psi_mode sum ise bölme yapılmaz (v27 tanımı, yalnız I+ üzerinden)."""
    cumul = {i: 0.0 for i in _I_PLUS}
    for d in range(len(week_sol)):
        for i, p in compute_f2(week_sol[d], week_starters[d]).items():
            if i in cumul:
                cumul[i] += p
    if not cumul:
        return 0.0
    if PSI_MODE == "avg":
        return min(cumul[i] / _office_days[i - 1] for i in cumul)
    return min(cumul.values())


def compute_f2_weekly(week_sol, week_starters):
    """Normalize uyum amacı: f2 = W_PUAN · ψ + 0.5  (ψ ∈ [-ψ^Max, ψ^Max] → [1, 0])."""
    if not _has_puan:
        return W_PUAN_SABIT
    return W_PUAN * weekly_min_puan(week_sol, week_starters) + W_PUAN_SABIT

nParticipant = len(schedule) - 1
nDay         = len(schedule[1])

# ============================================================
# UYUM MATRİSİ YÜKLEME (v28)
# ============================================================
# Dosya: satır = kaynak kişi i, sütun = hedef kişi p, köşegen boş.
# Kişi numaraları test problemindeki çalışan numaralarıyla (1..n) aynıdır.
# Dosya bulunamazsa program DURUR: 3. amaç sessizce kapanırsa sonuçlar
# geçersiz olur (v27'de bu durumda yalnızca uyarı veriliyordu).
_uyum_path = _args.uyum_file or os.path.join(
    _DATA_DIR, f"uyum_matrisi_{nParticipant}x{nParticipant}.csv")
try:
    _C = pd.read_csv(_uyum_path, index_col=0)
    _C.index   = [int(float(x)) for x in _C.index]
    _C.columns = [int(float(x)) for x in _C.columns]
    if _C.shape != (nParticipant, nParticipant):
        raise ValueError(f"boyut {_C.shape}, beklenen {(nParticipant, nParticipant)}")
    if sorted(_C.index) != list(range(1, nParticipant + 1)) or \
       sorted(_C.columns) != list(range(1, nParticipant + 1)):
        raise ValueError("satır/sütun etiketleri 1..n olmalı")
    for _i in range(1, nParticipant + 1):
        for _p in range(1, nParticipant + 1):
            if _i == _p:
                continue
            _v = float(_C.at[_i, _p])
            if not np.isfinite(_v) or abs(_v) > 1 + 1e-9:
                raise ValueError(f"c({_i},{_p})={_v} geçersiz (|c|≤1 olmalı)")
            _c_puan[(_i, _p)] = _v
    _has_puan = True
    print(f"Uyum matrisi yüklendi: {_uyum_path}  ({len(_c_puan)} yönlü çift, "
          f"ortalama {np.mean(list(_c_puan.values())):.4f})")
except Exception as _e:
    raise SystemExit(f"\nHATA: uyum matrisi okunamadı ({_uyum_path}): {_e}\n")

# Uyum amacı normalizasyonu: f2 = -ψ/(2ψ^Max) + 0.5  →  ψ ∈ [-ψ^Max, ψ^Max] ↦ [1, 0]
_office_days = [int(sum(1 for d in range(nDay) if schedule[i][d] == 1))
                for i in range(nParticipant)]
_I_PLUS = [i + 1 for i in range(nParticipant) if _office_days[i] >= 1]
PSI_MODE = _args.psi_mode
if _args.psi_max > 0:
    PSI_MAX = _args.psi_max
elif PSI_MODE == "avg":
    PSI_MAX = float(CAR_CAPACITY - 1)            # günlük ortalama ∈ [-4, 4] → W_PUAN = -1/8
else:
    PSI_MAX = (CAR_CAPACITY - 1) * max(_office_days)
W_PUAN       = -1.0 / (2.0 * PSI_MAX)
W_PUAN_SABIT = 0.5

# ============================================================
# KATILIMCI LİSTESİ
# ============================================================
class Participant:
    def __init__(self, id, pSchedule, car):
        self.id        = id
        self.pSchedule = pSchedule
        self.car       = car

participant = [Participant(i + 1, schedule[i], carOwner[i]) for i in range(nParticipant)]

# ============================================================
# YARDIMCI FONKSİYONLAR
# ============================================================
def defineCarNumber(nP):
    return math.ceil(nP / CAR_CAPACITY)

_DIST_LIST = distance.tolist()   # v28: numpy skaler indekslemeden ~5x hızlı, değerler aynı

def distanceCalculator(pointA, pointB):
    return _DIST_LIST[int(pointA) - 1][int(pointB) - 1]

def distancetoStart(centerPoint, controlN, day_id):
    allDistances = np.zeros((nParticipant, 3))
    for i in range(nParticipant):
        allDistances[i, 0] = i + 1
        if participant[i].pSchedule[day_id] == 1:
            allDistances[i, 1] = distance[centerPoint - 1][i]
            allDistances[i, 2] = controlN[i]
        else:
            allDistances[i, 1] = 1000
            allDistances[i, 2] = 1
    return allDistances

# ============================================================
# ARAÇ SAHİBİ OLASILIK HESABI
# Önceki gün sürücü olanlar düşük olasılıkla tekrar seçilir
# ============================================================
def calculate_car_probability(k, carUserStatistic):
    probs    = np.ones(nParticipant) * 1.1
    eligible = [i for i in range(nParticipant)
                if participant[i].car and participant[i].pSchedule[k] == 1]
    if not eligible:
        return probs

    n = len(eligible)
    if k == 0:
        for e in eligible:
            probs[e] = 1.0 / n
    else:
        drove_yesterday = [e for e in eligible if carUserStatistic[e][k - 1] == 1]
        fresh           = [e for e in eligible if carUserStatistic[e][k - 1] == 0]
        n_drove         = len(drove_yesterday)
        n_fresh         = len(fresh)

        if n_drove == 0 or n_fresh == 0:
            # Hepsi aynı kategorideyse eşit dağıt
            for e in eligible:
                probs[e] = 1.0 / n
        else:
            # Dünkü sürücülere düşük, taze olanlara yüksek olasılık
            p_low  = 1.0 / (2 * n)
            p_high = (1.0 - n_drove * p_low) / n_fresh
            for e in drove_yesterday:
                probs[e] = p_low
            for e in fresh:
                probs[e] = p_high

    return probs

# ============================================================
# MERKEZ SEÇİM  — sonsuz döngü korumalı + forced_drivers desteği
# ============================================================
def clusterCenter(minCenter, day, centerProbability, forced_drivers=None):
    """
    forced_drivers: None → olasılık bazlı seçim (normal mod)
                    list  → bu sürücüler zorla seçilir, gerisi olasılıkla
    """
    carOwners      = [p.id for p in participant if p.car and p.pSchedule[day] == 1]
    car_prob_value = [centerProbability[p.id - 1] for p in participant
                      if p.car and p.pSchedule[day] == 1]
    centers = []
    if not carOwners:
        return centers

    max_probability = max(car_prob_value)

    while minCenter <= len(carOwners):
        if minCenter == len(carOwners):
            centers.append([carOwners.copy()])
        else:
            # Forced mod: belirli sürücüleri başlangıca koy
            if forced_drivers is not None and len(forced_drivers) == minCenter:
                # Tüm forced sürücüler bu günde katılıyor mu?
                valid = all(
                    any(p.id == fd and p.pSchedule[day] == 1 and p.car
                        for p in participant)
                    for fd in forced_drivers
                )
                if valid:
                    centers.append([list(forced_drivers)])
                    minCenter += 1
                    continue

            carO           = carOwners.copy()
            prob0          = car_prob_value.copy()
            c_index        = []
            center_counter = 0
            max_attempts   = 10000
            attempt        = 0

            while center_counter < minCenter:
                attempt += 1
                if attempt > max_attempts:
                    while center_counter < minCenter and carO:
                        idx = random.randint(0, len(carO) - 1)
                        c_index.append(carO.pop(idx))
                        prob0.pop(idx)
                        center_counter += 1
                    break
                idx = random.randint(0, len(carO) - 1)
                if prob0[idx] > random.uniform(0, max_probability):
                    c_index.append(carO.pop(idx))
                    prob0.pop(idx)
                    center_counter += 1

            centers.append([c_index])
        minCenter += 1

    return centers


def get_driver_combinations(day, carUserStatistic, k, count_only=False):
    """
    O gün katılan araç sahiplerinin tüm geçerli sürücü kombinasyonlarını döndür.
    mCenter'dan len(car_owners)'a kadar tüm boyutlarda kombinasyon üretir.

    Neden? GAMS bazen minimum araçtan fazla araç kullanarak ardışık
    sürücülük dengesini sağlıyor. Örn: 5 kişi → min 1 araç, ama
    2 veya 3 araçlı çözüm ardışık penaltıyı sıfırlayabilir.

    Kombinasyon patlamasını önlemek için MAX_EXTRA_CARS ile sınırla.
    """
    car_owners_today = [p.id for p in participant
                        if p.car and p.pSchedule[day] == 1]
    nP       = int(sum(participant[i].pSchedule[day] for i in range(nParticipant)))
    mCenter  = defineCarNumber(nP)
    n_owners = len(car_owners_today)

    extra_cars = MAX_EXTRA_CARS
    if mCenter >= 4:
        extra_cars = min(extra_cars, MAX_EXTRA_CARS_BIG)   # combo patlamasını sınırla

    max_cars = min(n_owners, mCenter + extra_cars, nP)
    sizes = list(range(mCenter, max_cars + 1))

    # ── Toplam kombinasyon sayısını ÜRETMEDEN hesapla ────────────────
    # Kritik: C(n,k) yüz binlere çıkabilir. Listeyi kurup sonra örneklemek
    # belleği ve zamanı yer (asıl darboğaz buydu). Önce sayıyı bul.
    total = 0
    for n_cars in sizes:
        total += 1 if n_cars >= n_owners else math.comb(n_owners, n_cars)

    if count_only:
        return total

    # v28: --max_combos=0 (sınırsız) iken 50 kişilik problemlerde C(n,k) milyonlara
    # çıkar ve tek gün saatler sürer → açık uyarı ile dur.
    if not MAX_COMBOS and total > COMBO_HARD_LIMIT:
        raise SystemExit(f"\nHATA: gün {day+1} için {total:,} sürücü kombinasyonu var; "
                         f"--max_combos verilmeli (ör. 30 kişilik koşulardaki değer).\n")

    # ── Sınır aşılıyorsa: tam listeyi HİÇ kurmadan rastgele örnekle ──
    if MAX_COMBOS and total > MAX_COMBOS:
        combos, seen = [], set()
        # Boyutları, kendi kombinasyon sayılarıyla orantılı seç
        weights = [1 if n >= n_owners else math.comb(n_owners, n) for n in sizes]
        guard = 0
        while len(combos) < MAX_COMBOS and guard < MAX_COMBOS * 20:
            guard += 1
            n_cars = random.choices(sizes, weights=weights, k=1)[0]
            if n_cars >= n_owners:
                pick = tuple(car_owners_today)
            else:
                pick = tuple(sorted(random.sample(car_owners_today, n_cars)))
            if pick in seen:
                continue
            seen.add(pick)
            combos.append(list(pick))
        return combos

    # Sınır aşılmıyor → tam listeyi kur (küçük problemlerde aynı davranış)
    combos = []
    for n_cars in sizes:
        if n_cars >= n_owners:
            combos.append(car_owners_today)
        else:
            combos.extend([list(c) for c in
                           itertools.combinations(car_owners_today, n_cars)])

    return combos

# ============================================================
# ÇÖZÜM OLUŞTURMA
# ============================================================
_route_cache = {}   # v28: (sürücü, sıralı yolcular) → en iyi rota mesafesi

def _route_dist_fast(driver, passengers):
    """Bir araç için en iyi rota mesafesi (önbellekli).
    Sonuç yolcu sırasından bağımsız olduğundan (tüm permütasyonlar denenir)
    önbellek sonucu değiştirmez; yalnızca tekrar hesaplamayı önler.
    v27'de savings takas döngüsü her denemede tüm araçları baştan hesaplıyordu;
    50 kişilik problemlerde tek gün dakikalar sürüyordu."""
    key = (int(driver), tuple(sorted(int(p) for p in passengers)))
    r = _route_cache.get(key)
    if r is None:
        r = _route_dist_fast_raw(driver, passengers)
        _route_cache[key] = r
    return r


def _route_dist_fast_raw(driver, passengers):
    """Bir araç için en iyi rota mesafesini permütasyonla bul.
    4'ten fazla yolcu varsa 2-opt ile yaklaşık hesapla."""
    if not passengers:
        return distanceCalculator(driver, nParticipant + 1)
    if len(passengers) <= 4:
        # Tam permütasyon — 4! = 24 işlem
        best = float('inf')
        for perm in itertools.permutations(passengers):
            d = distanceCalculator(driver, perm[0])
            for i in range(len(perm) - 1):
                d += distanceCalculator(perm[i], perm[i + 1])
            d += distanceCalculator(perm[-1], nParticipant + 1)
            if d < best:
                best = d
        return best
    else:
        # 2-opt yaklaşık çözüm — büyük gruplar için
        route = list(passengers)
        d_cur = (distanceCalculator(driver, route[0]) +
                 sum(distanceCalculator(route[i], route[i+1]) for i in range(len(route)-1)) +
                 distanceCalculator(route[-1], nParticipant + 1))
        improved = True
        while improved:
            improved = False
            for i in range(len(route) - 1):
                for j in range(i + 1, len(route)):
                    new_route = route[:i] + route[i:j+1][::-1] + route[j+1:]
                    d_new = (distanceCalculator(driver, new_route[0]) +
                             sum(distanceCalculator(new_route[k], new_route[k+1]) for k in range(len(new_route)-1)) +
                             distanceCalculator(new_route[-1], nParticipant + 1))
                    if d_new < d_cur:
                        route, d_cur = new_route, d_new
                        improved = True
        return d_cur


def _savings_partition(drivers, non_drivers, cap_each):
    """
    Nearest-neighbor atama + tek 2-opt geçişi.
    Hızlı ve test 6 gibi problemlerde iyi sonuç verir.
    """
    # Adım 1: Her yolcuyu en yakın sürücüye ata (kapasite kısıtıyla)
    asgn = {drv: [] for drv in drivers}
    caps = {drv: cap_each for drv in drivers}

    # Yolcuları en yakın sürücüye olan mesafeye göre sırala (uzaktan yakına)
    # Uzak yolcuları önce at — böylece yakınlar tercihli sürücüye düşer
    def nearest_driver_dist(p):
        return min(distanceCalculator(p, drv) for drv in drivers if caps[drv] > 0)

    pax_sorted = sorted(non_drivers,
                        key=lambda p: nearest_driver_dist(p),
                        reverse=True)  # uzaktan başla

    for p in pax_sorted:
        # En yakın boş sürücüye ata
        best_d   = float('inf')
        best_drv = None
        for drv in drivers:
            if caps[drv] > 0:
                dist_val = distanceCalculator(p, drv)
                if dist_val < best_d:
                    best_d   = dist_val
                    best_drv = drv
        if best_drv is not None:
            asgn[best_drv].append(p)
            caps[best_drv] -= 1

    # Atanamamış varsa zorla ata
    assigned = set(p for pax in asgn.values() for p in pax)
    for p in non_drivers:
        if p not in assigned:
            drv = min(drivers, key=lambda d: len(asgn[d]))
            if caps[drv] > 0:
                asgn[drv].append(p)
                caps[drv] -= 1

    # v28: takas yalnızca iki aracı değiştirdiği için sadece o iki rotanın
    # mesafesi yeniden hesaplanır (v27 her denemede tüm araçları topluyordu).
    rd  = {drv: _route_dist_fast(drv, asgn[drv]) for drv in drivers}
    cur = sum(rd.values())

    # Adım 2: Tek 2-opt geçişi — tüm (p1,p2) çiftlerini bir kez dene
    drv_list = list(drivers)
    for i in range(len(drv_list)):
        for j in range(i + 1, len(drv_list)):
            d1, d2 = drv_list[i], drv_list[j]
            s1, s2 = list(asgn[d1]), list(asgn[d2])
            for p1 in s1:
                for p2 in s2:
                    if p1 not in asgn[d1] or p2 not in asgn[d2]:
                        continue
                    asgn[d1].remove(p1); asgn[d1].append(p2)
                    asgn[d2].remove(p2); asgn[d2].append(p1)
                    n1 = _route_dist_fast(d1, asgn[d1])
                    n2 = _route_dist_fast(d2, asgn[d2])
                    if (n1 + n2) < (rd[d1] + rd[d2]):
                        cur += (n1 + n2) - (rd[d1] + rd[d2])
                        rd[d1], rd[d2] = n1, n2
                    else:
                        asgn[d1].remove(p2); asgn[d1].append(p1)
                        asgn[d2].remove(p1); asgn[d2].append(p2)

    return [(drv, asgn[drv],
             _route_dist_fast(drv, asgn[drv])) for drv in drivers]


def findBestPartition(drivers, day, exact_3=False):
    """
    Verilen sürücüler için o günün katılımcılarını optimal böl.

    ncar=2 → brute-force (optimal, hızlı)
    ncar=3 ve exact_3=True → brute-force (3^7=2187, optimal)
    ncar=3 ve exact_3=False → savings (hızlı, yaklaşık)
    ncar≥4 → savings + 2-opt inter-route swap (hızlı, yaklaşık)
    """
    attendees   = [p.id for p in participant if p.pSchedule[day] == 1]
    non_drivers = [p for p in attendees if p not in drivers]
    ncar        = len(drivers)
    n_non       = len(non_drivers)
    cap_each    = CAR_CAPACITY - 1

    if ncar == 1:
        if n_non <= cap_each:
            return [(drivers[0], non_drivers,
                     _route_dist_fast(drivers[0], non_drivers))]
        return None

    if ncar == 2 and n_non <= EXACT_MAX_NON:
        # Brute-force — optimal. Maliyet ~2^n_non olduğu için yalnızca
        # küçük n_non'da kullanılır; büyükse aşağıdaki savings'e düşülür.
        drv0, drv1  = drivers[0], drivers[1]
        min_k       = max(0, n_non - cap_each)
        max_k       = min(cap_each, n_non)
        best_dist   = float('inf')
        best_pax    = None

        for k in range(min_k, max_k + 1):
            for pax0 in itertools.combinations(non_drivers, k):
                pax1 = [p for p in non_drivers if p not in pax0]
                if len(pax1) > cap_each:
                    continue
                d0    = _route_dist_fast(drv0, list(pax0))
                d1    = _route_dist_fast(drv1, pax1)
                total = d0 + d1
                if total < best_dist:
                    best_dist = total
                    best_pax  = (list(pax0), pax1, d0, d1)

        if best_pax is None:
            return None
        p0, p1, d0, d1 = best_pax
        return [(drv0, p0, d0), (drv1, p1, d1)]

    if ncar == 3 and exact_3 and n_non <= EXACT_MAX_NON:
        # Brute-force optimal partition (3^n_non kombinasyon)
        # KRİTİK: maliyet 3^n_non. 10-kişilik problemlerde n_non≈7 → 2187 (hızlı),
        # ama 30-kişilikte n_non≈12 → 531.441 (kombinasyon başına ~8s!).
        # Bu yüzden EXACT_MAX_NON sınırı zorunlu; aşılırsa savings'e düşülür.
        # Cache: aynı sürücü kümesi + aynı non_drivers → aynı sonuç
        # (gün değil non_drivers bazlı — farklı günlerde aynı katılım → tek hesap)
        cache_key = (tuple(sorted(drivers)), tuple(sorted(non_drivers)))
        if cache_key in _exact3_cache:
            return _exact3_cache[cache_key]

        best_dist = float('inf')
        best_pax  = None
        for split in itertools.product(range(3), repeat=n_non):
            pax = [[], [], []]
            for i, s in enumerate(split):
                pax[s].append(non_drivers[i])
            if any(len(p) > cap_each for p in pax):
                continue
            d = sum(_route_dist_fast(drivers[i], pax[i]) for i in range(3))
            if d < best_dist:
                best_dist = d
                best_pax  = [list(p) for p in pax]
        if best_pax is None:
            _exact3_cache[cache_key] = None
            return None
        result = [(drivers[i], best_pax[i],
                   _route_dist_fast(drivers[i], best_pax[i])) for i in range(3)]
        _exact3_cache[cache_key] = result
        return result

    # ncar≥4 ya da ncar=3 hızlı mod → savings + 2-opt swap
    return _savings_partition(drivers, non_drivers, cap_each)


_exact3_cache = {}   # (day, tuple(sorted(drivers))) → result


_build_cache = {}   # (day, prev_frozen, consec_w_rounded) → (sol, starters, dist)

def buildSolution(day, carUserStatistic, force_random=False, pool_day=None,
                  perturb_sol=None, perturb_st=None, weights=(1.0, 1.0, 1.0)):
    """
    O günün sürücü kombinasyonlarını dene, score bazlı en iyi seç.
    pool_day verilirse tüm kombinasyonların çözümlerini havuza ekler.

    force_random=True  → rastgele kombinasyon (keşif)
    force_random=False → deterministik, cache'li
    perturb_sol/st     → mevcut çözümün yolcularını karıştır (ILS pertürbasyon)
    """
    all_combos = get_driver_combinations(day, carUserStatistic, day)
    if not all_combos:
        return [], [], float('inf')

    # NOT: MAX_COMBOS sınırı artık get_driver_combinations içinde, kombinasyonlar
    # HİÇ üretilmeden uygulanıyor (asıl darboğaz oradaydı). Burada yalnızca
    # örnekleme yapılıp yapılmadığını cache kararı için tespit ediyoruz.
    # v28: örnekleme, toplam kombinasyon sayısı sınırı aştığında yapılır. v27'de
    # len(all_combos) >= MAX_COMBOS ile tespit ediliyordu; örnekleme sınırdan az
    # kombinasyon döndürdüğünde kısmi sonuç cache'leniyor ve arama donuyordu.
    _combos_sampled = bool(MAX_COMBOS and
                           get_driver_combinations(day, carUserStatistic, day, count_only=True) > MAX_COMBOS)

    prev_set = set()
    if day > 0:
        for i in range(nParticipant):
            if carUserStatistic[i][day - 1] == 1:
                prev_set.add(i + 1)

    consec_w = CONSEC_W
    _w1, _w2, _w3 = weights   # w1: mesafe, w2: uyum(f2), w3: ardışık

    def combo_score(dist_val, drivers):
        overlap = sum(1 for s in drivers if s in prev_set)
        # f2 haftalık olduğu için combo skorunda yer almaz (w2 burada kullanılmaz)
        return (_w1 * dist_val * norm_distance
                + _w3 * overlap * norm_consecutive * consec_w)

    # ── Pertürbasyon modu (ILS) ──────────────────────────────────────
    # Tek kombinasyonlu problemlerde (sürücüler sabit) mevcut en iyi
    # çözümün yolcularını 3-6 kişilik rastgele taşımalarla karıştır.
    if force_random and perturb_sol is not None and perturb_st is not None:
        drivers_p = list(perturb_st)
        pax_p     = [list(s) for s in perturb_sol]
        cap_each  = CAR_CAPACITY - 1
        _pmax     = max(PERTURB_MIN, min(PERTURB_MAX, sum(len(p) for p in pax_p) // 3))
        n_perturb = random.randint(PERTURB_MIN, _pmax)

        all_pax = [p for pax_list in pax_p for p in pax_list]
        if len(all_pax) >= n_perturb:
            chosen = random.sample(all_pax, n_perturb)
            for i in range(len(pax_p)):
                pax_p[i] = [p for p in pax_p[i] if p not in chosen]
            random.shuffle(chosen)
            for p in chosen:
                candidates = [i for i in range(len(drivers_p))
                              if len(pax_p[i]) < cap_each]
                if candidates:
                    pax_p[random.choice(candidates)].append(p)

        alt_s, alt_d, alt_st = AlternatingFixed(pax_p, drivers_p)
        total_alt = sum(alt_d)
        if pool_day is not None:
            add_to_pool(pool_day, total_alt, alt_st, alt_s, prev_set)
        return alt_s, alt_st, total_alt

    if force_random:
        non_conflict = [c for c in all_combos
                        if not any(d in prev_set for d in c)]
        pool    = non_conflict if non_conflict else all_combos
        drivers = random.choice(pool)
        result = findBestPartition(drivers, day, exact_3=True)
        if result is None:
            return [], [], float('inf')

        # AlternatingFixed: sürücüyü sabit tut, sadece yolcu sırasını optimize et
        alt_s, alt_d, alt_st = AlternatingFixed([r[1] for r in result], [r[0] for r in result])
        total_alt = sum(alt_d)

        # Rastgele seçimi de havuza ekle
        if pool_day is not None:
            add_to_pool(pool_day, total_alt, alt_st, alt_s, prev_set)

        return alt_s, alt_st, total_alt

    # Deterministik mod — cache kontrolü
    # Ağırlıklar cache anahtarına dahil: weight-sweep'te farklı ağırlık
    # rejimlerinin sonuçları karışmaz. Sweep kapalıyken ağırlık hep
    # (1,1,1) olduğu için anahtar sabit kalır → v26 ile aynı önbellekleme.
    # NOT: kombinasyon örneklemesi yapıldıysa cache BAYPAS edilir; aksi halde
    # ilk rastgele örnek dondurulur ve sonraki iterasyonlar uzayı taramaz.
    cache_key = (day, frozenset(prev_set), round(consec_w, 4),
                 round(_w1, 3), round(_w3, 3))
    if not _combos_sampled and cache_key in _build_cache:
        return _build_cache[cache_key]

    # Tüm kombinasyonları hesapla ve sonuçları sakla
    best_score     = float('inf')
    best_sol       = None
    best_dist      = float('inf')
    seen           = set()
    _combo_results = {}   # key → result (havuza eklemek için)

    for drivers in all_combos:
        key = tuple(sorted(drivers))
        if key in seen:
            continue
        seen.add(key)

        # 3 araçlı kombinasyonlar için brute-force (exact_3=True), diğerleri savings
        # exact_3=True → 3^n_non optimal partition — [2,3,10] gibi durumları yakalar
        use_exact = (len(drivers) == 3)
        result = findBestPartition(drivers, day, exact_3=use_exact)
        if result is None:
            continue

        _combo_results[key] = result
        total = sum(r[2] for r in result)
        score = combo_score(total, drivers)

        if score < best_score:
            best_score = score
            best_dist  = total
            best_sol   = result

    if best_sol is None:
        return [], [], float('inf')

    # Alternating ile en iyi çözümü gerçek optimal sıraya sok
    alt_s, alt_d, alt_st = Alternating([r[1] for r in best_sol], [r[0] for r in best_sol])
    out = (alt_s, alt_st, sum(alt_d))
    if not _combos_sampled:
        _build_cache[cache_key] = out   # örneklenmiş kısmi sonuç cache'lenmez

    # Tüm kombinasyonların çözümlerini havuza ekle
    # AlternatingFixed ile rota sırasını optimize et — sürücü SABİT kalır
    if pool_day is not None:
        for drivers_k in all_combos:
            key2 = tuple(sorted(drivers_k))
            if key2 in seen:
                result2 = _combo_results.get(key2)
                if result2 is not None:
                    listings2 = [list(r[1]) for r in result2]
                    starters2 = [r[0]      for r in result2]
                    try:
                        # AlternatingFixed: sürücüyü değiştirmez, yolcu sırasını optimize eder
                        alt_s, alt_d, alt_st = AlternatingFixed(listings2, starters2)
                        total2    = sum(alt_d)
                        sol2      = alt_s
                    except Exception:
                        total2    = sum(r[2] for r in result2)
                        alt_st    = starters2
                        sol2      = [list(r[1]) for r in result2]
                    add_to_pool(pool_day, total2, alt_st, sol2, prev_set)

    return out


def add_driver(SwLists, SwStart, max_cars):
    """
    Mevcut bir aracın yolcusunu sürücü yap → araç sayısını 1 artırır.
    max_cars: bu gün için izin verilen maksimum araç sayısı.
    """
    # Üst sınırı aşarsa hiçbir şey yapma
    if len(SwStart) >= max_cars:
        return SwLists, SwStart

    for i in range(len(SwLists)):
        SwLists[i] = list(SwLists[i])

    for _ in range(100):
        src = random.randint(0, len(SwStart) - 1)
        if len(SwLists[src]) <= 1:
            continue
        owners_in_car = [i for i, p in enumerate(SwLists[src])
                         if carOwner[int(p) - 1] == 1]
        if not owners_in_car:
            continue
        idx = random.choice(owners_in_car)
        new_driver = SwLists[src].pop(idx)
        old_pax = SwLists[src]
        if old_pax:
            n_move = random.randint(0, len(old_pax))
            random.shuffle(old_pax)
            new_pax = old_pax[:n_move]
            SwLists[src] = old_pax[n_move:]
        else:
            new_pax = []
        SwStart.append(int(new_driver))
        SwLists.append(new_pax)
        return SwLists, SwStart

    return SwLists, SwStart


def remove_driver(SwLists, SwStart, min_cars ):
    """
    Bir aracın sürücüsünü kaldır → araç sayısını 1 azaltır.
    Yolcuları + eski sürücüyü kalan araçlara dağıt.
    """
    if len(SwStart) <= min_cars:
        return SwLists, SwStart
    for i in range(len(SwLists)):
        SwLists[i] = list(SwLists[i])

    for _ in range(100):
        rm = random.randint(0, len(SwStart) - 1)
        # Eski sürücü + yolcuları kalan araçlara dağıtılacak
        to_distribute = [int(SwStart[rm])] + list(SwLists[rm])
        remaining_caps = [CAR_CAPACITY - 1 - len(SwLists[i])
                          for i in range(len(SwStart)) if i != rm]
        if sum(remaining_caps) < len(to_distribute):
            continue  # Kapasite yetmez
        # Kaldır
        SwStart.pop(rm)
        SwLists.pop(rm)
        # Rastgele dağıt
        random.shuffle(to_distribute)
        for p in to_distribute:
            candidates = [i for i in range(len(SwStart))
                          if len(SwLists[i]) < CAR_CAPACITY - 1]
            if not candidates:
                break  # ulaşılmaz olmalı
            tgt = random.choice(candidates)
            SwLists[tgt].append(p)
        return SwLists, SwStart

    return SwLists, SwStart



def createCandidates(solution):
    FinalSolution = []
    for day_sol in solution:
        candidates = []
        for route in day_sol:
            best_d = float('inf')
            best_p = tuple(route.users)
            perms  = list(itertools.permutations(route.users))
            for p in perms:
                if p:
                    d  = distanceCalculator(route.starter, p[0])
                    for i in range(len(p) - 1):
                        d += distanceCalculator(p[i], p[i + 1])
                    d += distanceCalculator(p[-1], nParticipant + 1)
                else:
                    d = distanceCalculator(route.starter, nParticipant + 1)
                if d < best_d:
                    best_d = d
                    best_p = p
            candidates.append(
                type('FS', (), {
                    "canSol":     list(best_p),
                    "objValue":   best_d,
                    "startPoint": route.starter
                })()
            )
        FinalSolution.append(candidates)

    if not FinalSolution:
        return []
    return [min(FinalSolution, key=lambda x: sum(r.objValue for r in x))]

# ============================================================
# KOMŞULUK OPERATÖRLERİ
# ============================================================
def swapping(SwLists, SwStart):
    for i in range(len(SwLists)):
        SwLists[i] = list(SwLists[i])

    if random.random() > 0.5:
        # İki araç arasında yolcu takası
        if len(SwStart) > 1:
            s1, s2 = random.sample(range(len(SwStart)), 2)
            if SwLists[s1] and SwLists[s2]:
                i1 = random.randint(0, len(SwLists[s1]) - 1)
                i2 = random.randint(0, len(SwLists[s2]) - 1)
                SwLists[s1][i1], SwLists[s2][i2] = SwLists[s2][i2], SwLists[s1][i1]
    else:
        # Araç içinde sürücü değişimi
        idx    = random.randint(0, len(SwLists) - 1)
        owners = [i for i, p in enumerate(SwLists[idx]) if carOwner[int(p) - 1] == 1]
        if owners:
            p_idx                    = random.choice(owners)
            SwLists[idx][p_idx], SwStart[idx] = SwStart[idx], int(SwLists[idx][p_idx])

    return SwLists, SwStart


def inter_route_driver_swap(SwLists, SwStart):
    # DÜZELTME: sürücü listelerini de güncelle (orijinalde eksikti)
    if len(SwStart) < 2:
        return SwLists, SwStart
    for i in range(len(SwLists)):
        SwLists[i] = list(SwLists[i])

    for _ in range(1000):
        i, j = random.sample(range(len(SwStart)), 2)
        di, dj = int(SwStart[i]), int(SwStart[j])
        if carOwner[di - 1] == 1 and carOwner[dj - 1] == 1:
            # Eski sürücüleri karşılıklı yolcu listesine ekle
            SwLists[i].append(dj)
            SwLists[j].append(di)
            SwStart[i] = dj
            SwStart[j] = di
            # Yeni sürücüleri listeden çıkar
            if dj in SwLists[i]:
                SwLists[i].remove(dj)
            if di in SwLists[j]:
                SwLists[j].remove(di)
            return SwLists, SwStart

    return SwLists, SwStart


def relocate(SwLists, SwStart):
    for i in range(len(SwLists)):
        SwLists[i] = list(SwLists[i])
    n = len(SwStart)
    if n < 2:
        return SwLists, SwStart

    for _ in range(200):
        src, dst = random.randint(0, n - 1), random.randint(0, n - 1)
        # DÜZELTME: > 0 yerine > 1 — boş araç listesi (tek kişi) de geçerli,
        # ama sürücüsüz araç kalmaması için src listesi 0'dan büyük olmalı
        if src != dst and len(SwLists[src]) > 0 and 1 + len(SwLists[dst]) < CAR_CAPACITY:
            SwLists[dst].append(SwLists[src].pop(random.randint(0, len(SwLists[src]) - 1)))
            return SwLists, SwStart

    return SwLists, SwStart


def driver_and_relocate(SwLists, SwStart):
    if len(SwStart) < 2:
        return SwLists, SwStart
    for i in range(len(SwLists)):
        SwLists[i] = list(SwLists[i])

    for _ in range(1000):
        src, dst = random.sample(range(len(SwStart)), 2)
        owners = [i for i, p in enumerate(SwLists[src]) if carOwner[int(p) - 1] == 1]
        if owners and 1 + len(SwLists[dst]) < CAR_CAPACITY:
            p_idx       = random.choice(owners)
            new_drv     = SwLists[src].pop(p_idx)
            old_drv     = SwStart[src]
            SwStart[src] = int(new_drv)
            SwLists[dst].append(old_drv)
            return SwLists, SwStart

    return SwLists, SwStart


# ============================================================
# ROTA İYİLEŞTİRİCİ — cache'li
# ============================================================
_alt_cache = {}

_alt_fixed_cache = {}   # (drv, pax_sorted) → (best_pax_order, best_dist)

def AlternatingFixed(listings, starters):
    """
    Sürücüyü SABİT tutar, sadece yolcu sırasını optimize eder.
    Havuza eklerken kullan — sürücü değişmemeli.
    """
    new_s, new_d, new_st = [], [], []
    for i in range(len(starters)):
        drv = int(starters[i])
        pax = list(listings[i])
        if not pax:
            new_st.append(drv)
            new_s.append([])
            new_d.append(distanceCalculator(drv, nParticipant + 1))
            continue

        cache_key = (drv, tuple(sorted(int(p) for p in pax)))
        if cache_key in _alt_fixed_cache:
            best_p, best_d = _alt_fixed_cache[cache_key]
        else:
            best_d = float('inf')
            best_p = tuple(pax)
            for perm in itertools.permutations(pax):
                d = distanceCalculator(drv, perm[0])
                for k in range(len(perm) - 1):
                    d += distanceCalculator(perm[k], perm[k + 1])
                d += distanceCalculator(perm[-1], nParticipant + 1)
                if d < best_d:
                    best_d = d
                    best_p = perm
            _alt_fixed_cache[cache_key] = (best_p, best_d)

        new_st.append(drv)
        new_s.append(list(best_p))
        new_d.append(best_d)
    return new_s, new_d, new_st


def Alternating(listings, starters):
    new_s, new_d, new_st = [], [], []

    for i in range(len(starters)):
        nodes     = [starters[i]] + list(listings[i])
        # tuple(sorted(...)) — duplicate'leri korur, sıradan bağımsız
        cache_key = tuple(sorted(int(x) for x in nodes))

        # Duplicate kontrolü — bug yakalayıcı
        if len(set(cache_key)) != len(cache_key):
            print(f"  ⚠ DUPLICATE düğüm: nodes={list(nodes)}")

        if cache_key in _alt_cache:
            best_p, best_d = _alt_cache[cache_key]
        else:
            best_d = float('inf')
            best_p = tuple(nodes)
            for perm in itertools.permutations(nodes):
                if carOwner[int(perm[0]) - 1] != 1:
                    continue
                d = sum(distanceCalculator(perm[k], perm[k + 1])
                        for k in range(len(perm) - 1))
                d += distanceCalculator(perm[-1], nParticipant + 1)
                if d < best_d:
                    best_d = d
                    best_p = perm
            _alt_cache[cache_key] = (best_p, best_d)

        # SANITY CHECK: gerçek mesafe ile karşılaştır
        actual = sum(distanceCalculator(best_p[k], best_p[k+1])
                     for k in range(len(best_p)-1))
        actual += distanceCalculator(best_p[-1], nParticipant + 1)
        if abs(actual - best_d) > 0.01:
            print(f"  ⚠ ALT BUG: nodes={list(nodes)} cache_key={cache_key} "
                  f"best_p={best_p} best_d={best_d:.2f} actual={actual:.2f}")

        new_st.append(best_p[0])
        new_s.append(list(best_p[1:]))
        new_d.append(best_d)

    return new_s, new_d, new_st

# ============================================================
# HAVUZ SİSTEMİ
# ============================================================
day_candidate_pool = [[] for _ in range(nDay)]

# ============================================================
# PARETO ARŞİVİ
# Haftalık çözümler (f1, f2_neg, f3) vektörü olarak saklanır.
# f1      = toplam mesafe          → minimize
# f2_neg  = -min_puan_kümülatif    → minimize  (orijinal f2 maksimize)
# f3      = max ardışık sürücülük  → minimize
# ============================================================
pareto_archive = []   # Her eleman: dict (obj, sol, starters, distance_list, run, iter)


def dominates(a, b):
    """
    a ve b: (f1, f2_neg, f3) tuple — hepsi küçük=iyi.
    a, b'yi domine ediyorsa True döner.
    """
    return (all(ai <= bi for ai, bi in zip(a, b)) and
            any(ai <  bi for ai, bi in zip(a, b)))


def update_archive(new_entry):
    """
    Yeni haftalık çözümü Pareto arşivine ekle.

    Kurallar:
      1. Mevcut bir çözüm tarafından domine ediliyorsa → ekleme.
      2. Ekleniyorsa → onun domine ettiği mevcut çözümleri çıkar.
      3. Arşiv ARCHIVE_LIMIT'i aşarsa → f1 ekseninde en sıkışık
         (komşularına en yakın) çözümü çıkar (çeşitliliği koru).

    new_entry anahtarları:
      'obj'          : (f1, f2_neg, f3)
      'sol'          : haftalık rota listesi (deepcopy)
      'starters'     : haftalık sürücü listesi (deepcopy)
      'distance_list': gün bazında mesafe listesi
      'run'          : run numarası
      'iter'         : outer iterasyon numarası
    """
    new_obj = new_entry['obj']

    # Kural 1: domine ediliyor mu? (v28: aynı amaç vektörü zaten varsa da ekleme)
    for existing in pareto_archive:
        if dominates(existing['obj'], new_obj) or \
           all(abs(a - b) < 1e-9 for a, b in zip(existing['obj'], new_obj)):
            return  # Ekleme

    # Kural 2: yeni çözümün domine ettiklerini çıkar
    pareto_archive[:] = [e for e in pareto_archive
                         if not dominates(new_obj, e['obj'])]

    pareto_archive.append(new_entry)

    # Kural 3: arşiv boyutu kontrolü
    if len(pareto_archive) > ARCHIVE_LIMIT:
        # f1'e göre sırala, en küçük komşular arası boşluğu olan çözümü çıkar
        pareto_archive.sort(key=lambda x: x['obj'][0])
        min_gap = float('inf')
        rm_idx  = 1   # uç noktaları koru
        for i in range(1, len(pareto_archive) - 1):
            gap = (pareto_archive[i + 1]['obj'][0]
                   - pareto_archive[i - 1]['obj'][0])
            if gap < min_gap:
                min_gap = gap
                rm_idx  = i
        pareto_archive.pop(rm_idx)


def pool_fitness(dist, starters, prev_starters_set):
    """
    DÜZELTME: Look-back için havuzdaki ilk adaya değil,
    gerçek önceki gün sürücülerine bakıyoruz.
    """
    overlap         = sum(1 for s in starters if s in prev_starters_set)
    overlap_penalty = overlap * norm_consecutive
    return dist * norm_distance + overlap_penalty


def add_to_pool(day_idx, dist, starters, sol, prev_starters_set):
    """
    Havuza aday ekle.
    Duplicate: aynı sürücü seti varsa daha iyi dist ile güncelle.
    Sıralama: dist bazlı — en kısa mesafeli başa.
    """
    # MISMATCH KONTROLÜ — girişte
    actual = 0.0
    for r in range(len(starters)):
        drv = int(starters[r])
        pax = [int(p) for p in sol[r]]
        nodes = [drv] + pax
        d = sum(distanceCalculator(nodes[i], nodes[i+1])
                for i in range(len(nodes)-1))
        d += distanceCalculator(nodes[-1], nParticipant + 1)
        actual += d
    if abs(actual - dist) > 0.01:
        import traceback
        print(f"  ⚠ ADD_POOL MISMATCH day={day_idx} dist={dist:.2f} actual={actual:.2f}")
        print(f"     starters={list(starters)} sol={[list(s) for s in sol]}")
        print(f"     Caller stack:")
        for line in traceback.format_stack()[-3:-1]:
            print(f"     {line.strip()}")

    starters_set = set(int(s) for s in starters)
    # Yolcu dağılımı parmak izi: her araç için (sürücü, sorted_yolcular) çifti
    pax_signature = frozenset(
        (int(starters[r]), frozenset(int(p) for p in sol[r]))
        for r in range(len(starters))
    )

    # Aynı sürücü seti + aynı yolcu dağılımı var mı? Varsa daha iyi olanı tut
    for i, item in enumerate(day_candidate_pool[day_idx]):
        if item.get('pax_sig') == pax_signature:
            if dist < item['dist']:
                day_candidate_pool[day_idx][i] = {
                    'dist':     dist,
                    'starters': list(starters),
                    'sol':      copy.deepcopy(sol),
                    'pax_sig':  pax_signature,   # v28: v27'de düşüyordu → tekrar eden adaylar
                }
                day_candidate_pool[day_idx].sort(key=lambda x: x['dist'])
            return

    day_candidate_pool[day_idx].append({
        'dist':     dist,
        'starters': list(starters),
        'sol':      copy.deepcopy(sol),
        'pax_sig':  pax_signature,
    })
    day_candidate_pool[day_idx].sort(key=lambda x: x['dist'])
    if len(day_candidate_pool[day_idx]) > TOP_N_LIMIT:
        day_candidate_pool[day_idx].pop()  # en uzun mesafeliyi at


def sync_pools():
    """
    Katılımcı listesi aynı olan günlerin havuzlarını birbirine kopyala.
    Böylece iyi çözümler aynı kişi grubunu içeren diğer günlere de aktarılır.
    """
    for d_src in range(nDay):
        attendees_src = sorted(
            i for i in range(nParticipant) if participant[i].pSchedule[d_src] == 1
        )
        for d_dst in range(nDay):
            if d_src == d_dst:
                continue
            attendees_dst = sorted(
                i for i in range(nParticipant) if participant[i].pSchedule[d_dst] == 1
            )
            if attendees_src == attendees_dst:
                for cand in day_candidate_pool[d_src]:
                    add_to_pool(d_dst, cand['dist'], cand['starters'],
                                cand['sol'], set())


def greedy_pool_combination():
    """
    Beam search ile havuzdan en iyi haftalık kombinasyonu bul.
    Kümülatif skor (tüm günlerin mesafe + ardışık penaltısı) ile sıralar.
    """
    BEAM_WIDTH = BEAM_WIDTH_CFG

    if any(not day_candidate_pool[d] for d in range(nDay)):
        return None

    # Her beam: (selected_list, prev_starters_set, cum_dist, cum_score)
    beams = [([], set(), 0.0, 0.0)]

    for d in range(nDay):
        new_beams = []
        consec_w  = CONSEC_W   # nihai seçim sabit referans ağırlıkla (sweep'ten bağımsız)

        for selected, prev_st, cum_dist, cum_score in beams:
            for cand in day_candidate_pool[d]:
                overlap    = sum(1 for s in cand['starters'] if s in prev_st)
                # Beam search adım skoru: mesafe + ardışık tahmini
                # (f2 haftalık kümülatif — beam son seçimde hesaplanır)
                step_score = (cand['dist'] * norm_distance
                              + overlap * norm_consecutive * consec_w)
                new_beams.append((
                    selected + [cand],
                    set(cand['starters']),
                    cum_dist  + cand['dist'],
                    cum_score + step_score   # KÜMÜLATİF skor
                ))

        # Kümülatif skora göre sırala, en iyi BEAM_WIDTH tut
        new_beams.sort(key=lambda x: x[3])
        beams = [(b[0], b[1], b[2], b[3]) for b in new_beams[:BEAM_WIDTH]]

    # En iyi yolu bul — tam haftalık obj ile değerlendir
    best_score    = float('inf')
    best_selected = None
    best_dist     = 0.0
    best_consec   = 0.0

    for selected, _, total_dist, _ in beams:
        usage = np.zeros(nParticipant)
        for d in range(nDay - 1):
            for s in selected[d]['starters']:
                if s in selected[d + 1]['starters']:
                    usage[int(s) - 1] += 1
        consec = max(usage)
        # f2: 5 günlük kümülatif puan — modelle aynı mantık
        f2_total = compute_f2_weekly(
            [selected[d]['sol']      for d in range(nDay)],
            [selected[d]['starters'] for d in range(nDay)]
        )
        score  = total_dist * norm_distance + consec * norm_consecutive + f2_total

        if score < best_score:
            best_score    = score
            best_selected = selected
            best_dist     = total_dist
            best_consec   = consec

    return best_selected, best_dist, best_consec, best_score

# ============================================================
# PARAMETRELER YAZDIR
# ============================================================
print("=" * 65)
print(f"  Test: {test_problem} | nKatılımcı: {nParticipant} | nGün: {nDay}")
print(f"  Outer: {outerIteration} | Inner: {innerIteration_base} | Run: {run_count} | Zaman sınırı: {TIME_CAP:.0f}s")
print(f"  Erken dur (outer): {NO_IMPROVE_LIMIT} | Erken dur (inner): {INNER_NO_IMPROVE_LIMIT}")
print(f"  Havuz: {TOP_N_LIMIT} | Arşiv: {ARCHIVE_LIMIT} | Beam: {BEAM_WIDTH_CFG}")
print(f"  force_rand: {FORCE_RAND_P:.2f} | perturb: [{PERTURB_MIN},{PERTURB_MAX}] | "
      f"extra_cars: {MAX_EXTRA_CARS}/{MAX_EXTRA_CARS_BIG} | consec_w: {CONSEC_W:.2f}")
print(f"  max_combos: {MAX_COMBOS if MAX_COMBOS else 'sınırsız'} | exact_max_non: {EXACT_MAX_NON}")
print(f"  move_probs: {[round(p,3) for p in MOVE_PROBS]}")
print(f"  weight_sweep: {'AÇIK (Dirichlet α=' + format(DIRICHLET_ALPHA, '.2f') + ')' if WEIGHT_SWEEP else 'KAPALI (sabit 1,1,1 → v26)'}"
      + (f" | seed: {_args.seed}" if _args.seed is not None else ""))
print(f"  norm_distance: {norm_distance:.6f} | norm_consecutive: {norm_consecutive:.6f} | "
      f"ψ: {PSI_MODE} | ψ^Max: {PSI_MAX:g} | W_PUAN: {W_PUAN:.6f}")
print("=" * 65)

son          = 0
results_data = []

# Havuz tüm run'lar boyunca birikir — run başında sıfırlanmaz
# Beam search tüm run'lar bittikten sonra bir kez çalışır
global_best_obj      = float('inf')
global_best_sol      = None
global_best_starters = None
global_best_dist     = None
global_best_consec   = None
total_start          = time.time()

# ============================================================
# ARŞİV CSV YAZICI (erken/periyodik kayıt için fonksiyon)
# ============================================================
# Süreç dışarıdan öldürülse (timeout) bile en son kaydedilen arşiv
# diskte kalır → toplu koşularda emek boşa gitmez.
_ARCHIVE_PATH = ARCHIVE_OUT if ARCHIVE_OUT else os.path.join(OUT_DIR, f"archive_test{test_problem}.csv")

def _route_str(sol_day, st_day):
    """Bir günün rotaları: 'sürücü>yolcu>yolcu/sürücü>...' (ofis sonda, yazılmaz)."""
    return "/".join(">".join(str(int(x)) for x in [st_day[r]] + list(sol_day[r]))
                    for r in range(len(st_day)))


def write_archive_csv(path=None):
    """Pareto arşivini gerçek amaç değerleri ve çözüm ayrıntılarıyla CSV'ye yaz.
    v28 sütunları: amaçlar, bulunma zamanı, gün bazında mesafe / araç sayısı /
    yolcu sayısı / rotalar. Rotalardan araç sayısı, doluluk ve sürücüler türetilebilir."""
    _p = path or _ARCHIVE_PATH
    _rows = []
    for _e in pareto_archive:
        _f1, _f2_neg, _f3 = _e['obj']
        _r = {
            "f1_distance": round(_f1, 6),
            "min_puan":    round(-_f2_neg, 6),
            "f3_SD":       int(_f3),
            "run":         _e['run'],
            "iter":        _e['iter'],
            "t_found_s":   round(_e.get('t_found', float('nan')), 2),
        }
        _st, _sl, _dl = _e['starters'], _e['sol'], _e['distance_list']
        for _d in range(nDay):
            _r[f"dist_d{_d+1}"] = round(float(_dl[_d]), 4) if _d < len(_dl) else 0.0
        for _d in range(nDay):
            _r[f"cars_d{_d+1}"] = len(_st[_d]) if _d < len(_st) else 0
        _r["total_cars"] = sum(len(_st[_d]) for _d in range(min(nDay, len(_st))))
        for _d in range(nDay):
            _r[f"pax_d{_d+1}"] = (sum(len(x) for x in _sl[_d]) if _d < len(_sl) else 0)
        for _d in range(nDay):
            _r[f"routes_d{_d+1}"] = _route_str(_sl[_d], _st[_d]) if _d < len(_st) else ""
        _rows.append(_r)
    try:
        pd.DataFrame(_rows).to_csv(_p, index=False)
    except Exception:
        pass   # kayıt hatası ana akışı durdurmasın
    return len(_rows)


def write_run_summary(status):
    """v28: koşu özeti (seed, süre, parametreler) — archive dosyasının yanına *_summary.csv."""
    _p = os.path.splitext(_ARCHIVE_PATH)[0] + "_summary.csv"
    _row = {"test": test_problem, "n_participant": nParticipant, "seed": _args.seed,
            "status": status, "wall_time_s": round(time.time() - _RUN_T0, 2),
            "time_cap_s": TIME_CAP, "archive_size": len(pareto_archive),
            "psi_mode": PSI_MODE, "psi_max": PSI_MAX, "uyum_file": _uyum_path}
    _row.update({f"arg_{k}": v for k, v in vars(_args).items()
                 if k not in ("seed", "archive_out", "out_dir", "uyum_file")})
    try:
        pd.DataFrame([_row]).to_csv(_p, index=False)
    except Exception:
        pass


# ============================================================
# ANA DÖNGÜ
# ============================================================
# ============================================================
# CACHE ÖN DOLDURMA — outer döngüden ÖNCE, bir kez
# exact_3=True (3'lü combolar) ve _alt_fixed_cache önceden hesaplanır
# Böylece ii=0 iterasyonu da hızlı olur
# ============================================================
print("Cache ön doldurma başlıyor...", flush=True)
_t_warmup = time.time()

# exact_3=True sadece ncar==3 kombinasyonları için geçerli.
# mCenter > 3 ise 3'lü combo hiç kullanılmaz → warmup atla.
# mCenter <= 3 ise gün 0 üzerinden tüm 3'lü combolar hesaplanır.
_day0_attendees = [p.id for p in participant if p.pSchedule[0] == 1]
_mCenter0       = defineCarNumber(len(_day0_attendees))
# exact_3 yalnızca n_non <= EXACT_MAX_NON iken çalışır; aksi halde warmup
# boşuna zaman yakar (30-kişilik problemlerde combo başına saniyeler).
_n_non0 = max(0, len(_day0_attendees) - 3)

if _mCenter0 <= 3 and _n_non0 <= EXACT_MAX_NON:
    car_owners_day0 = [p.id for p in participant
                       if p.car and p.pSchedule[0] == 1]
    _n_warm = 0
    for combo in itertools.combinations(car_owners_day0, 3):
        # Zaman kontrolü: büyük problemlerde warmup tek başına bütçeyi yiyebilir
        if time.time() - total_start > TIME_CAP * 0.25:
            print(f"Cache ön doldurma zaman sınırında kesildi ({_n_warm} combo).", flush=True)
            break
        findBestPartition(list(combo), 0, exact_3=True)
        _n_warm += 1
    print(f"Cache ön doldurma tamamlandı: {time.time()-_t_warmup:.1f}s "
          f"({_n_warm} combo)\n", flush=True)
else:
    print(f"Cache ön doldurma atlandı: mCenter={_mCenter0}, n_non={_n_non0} "
          f"(exact_3 sınırı={EXACT_MAX_NON}) → exact_3 kullanılmayacak.\n", flush=True)

for run in range(run_count):
    # Zaman sınırı: bir sonraki run'a başlamadan önce kontrol
    if time.time() - total_start > TIME_CAP:
        print(f"  [Zaman sınırı] {TIME_CAP:.0f}s aşıldı → kalan run'lar atlandı (run={run})")
        break
    # _alt_cache sıfırlanır: her run farklı rastgele yollar dener,
    # cache tutmak yanlış sonuca yol açmaz ama esnekliği artırır
    _alt_cache.clear()
    _build_cache.clear()   # deterministik başlangıç cache'i sıfırla
    # _exact3_cache SIFIRLANMIYOR — run'lar arası paylaşılır (sabit sonuç)
    # _alt_fixed_cache SIFIRLANMIYOR — sabit (drv, pax) → sabit rota
    # day_candidate_pool SIFIRLANMIYOR — run'lar arası birikir

    start_t          = time.time()
    max_objTotal     = float('inf')
    no_improve_count = 0

    # Güvenli varsayılanlar: zaman sınırı nedeniyle HİÇ tam hafta
    # tamamlanamazsa bu değişkenler tanımsız kalmasın (NameError önlenir).
    final_consecutive = 0
    final_distance    = []
    final_sol         = None
    final_starters    = None

    # Zamanlama sayaçları
    t_cluster  = 0.0
    t_inner    = 0.0
    t_pool_add = 0.0

    print(f"\n{'─'*65}")
    print(f"  RUN {run} başladı  (havuz birikimi devam ediyor)")
    print(f"{'─'*65}")

    for ii in range(outerIteration):
        if no_improve_count >= NO_IMPROVE_LIMIT:
            print(f"  [Erken dur] {NO_IMPROVE_LIMIT} iter iyileşme yok → outer durdu (ii={ii})")
            break
        # ── Zaman sınırı (instance başına duvar-saati) ──────────────
        if time.time() - total_start > TIME_CAP:
            print(f"  [Zaman sınırı] {TIME_CAP:.0f}s aşıldı → outer durdu (ii={ii})")
            break

        # ── Weight-sweep: bu outer iterasyon için skalarizasyon ağırlıkları ──
        # w1: mesafe, w2: araç-içi uyum (f2), w3: ardışık (SD).
        # Sweep açıkken Dirichlet ile simpleks üzerinde örneklenir → yerel
        # arama her iterasyonda cephenin farklı bir bölgesine çekilir, arşiv
        # yayılır. Kapalıyken (1,1,1) → v26 ile birebir aynı davranış.
        # NOT: arşiv ve erken-durdurma takibi HER ZAMAN sabit referans
        # ağırlıkla (aşağıdaki total_score) yapılır; sweep yalnızca aramayı yönlendirir.
        if WEIGHT_SWEEP:
            _w1, _w2, _w3 = (float(x) for x in np.random.dirichlet([DIRICHLET_ALPHA] * 3))
        else:
            _w1, _w2, _w3 = 1.0, 1.0, 1.0

        carUserStatistic          = np.zeros((nParticipant, nDay))
        week_obj, week_sol, week_starters = [], [], []
        iter_start                = time.time()

        _time_up = False   # gün/iç döngüde zaman doldu bayrağı

        for k in range(nDay):
            # ── Zaman kontrolü (gün bazında) ────────────────────────
            # Büyük problemlerde TEK bir dış iterasyon bütçeyi aşabildiği için
            # kontrolün gün seviyesinde de yapılması şart; aksi halde time_cap
            # fiilen işlemez ve süreç dışarıdan öldürülür (arşiv kaybolur).
            if time.time() - total_start > TIME_CAP:
                _time_up = True
                break

            # ── Başlangıç çözümü ────────────────────────────────────
            # %40 deterministik (score bazlı en iyi)
            # %60 rastgele kombinasyon (keşif — havuzu çeşitlendir)
            force_rand = (random.random() < FORCE_RAND_P) and (ii > 0)
            t0 = time.perf_counter()
            # Tek kombinasyonlu problemlerde (sürücüler sabit) pertürbasyon uygula
            # Birden fazla kombinasyon varsa normal force_random davranışı
            _n_combos = get_driver_combinations(k, carUserStatistic, k, count_only=True)
            pool_arg  = k if (ii == 0 or _n_combos <= 1) else None

            # Pertürbasyon: tek kombinasyon + ii>0 + force_rand + önceki iyi çözüm var
            _use_perturb = (force_rand and _n_combos <= 1 and ii > 0
                            and final_sol is not None and k < len(final_sol))
            cur_s, cur_st, cur_d = buildSolution(
                k, carUserStatistic,
                force_random=force_rand,
                pool_day=pool_arg,
                weights=(_w1, _w2, _w3),
                perturb_sol=final_sol[k]       if _use_perturb else None,
                perturb_st =final_starters[k]  if _use_perturb else None,
            )
            t_cluster += time.perf_counter() - t0

            if not cur_st:
                week_obj.append(0)
                week_sol.append([])
                week_starters.append([])
                continue

             # ── Bu gün için maksimum araç sayısı hesabı ─────────────
            nP_day = int(sum(participant[i].pSchedule[k] for i in range(nParticipant)))
            mCenter_day = defineCarNumber(nP_day)
            # v28: get_driver_combinations ile aynı kural (mCenter≥4 → BIG sınırı);
            # v27'de burada her zaman MAX_EXTRA_CARS kullanılıyordu.
            _extra_day   = MAX_EXTRA_CARS if mCenter_day < 4 else min(MAX_EXTRA_CARS, MAX_EXTRA_CARS_BIG)
            _owners_day  = sum(1 for p in participant if p.car and p.pSchedule[k] == 1)
            max_cars_day = min(_owners_day, mCenter_day + _extra_day, nP_day)

            # ── Başlangıç çözümünü havuza ekle (iç döngü öncesi) ────
            prev_set = set(int(s) for s in week_starters[k-1]) if k > 0 else set()
            t0 = time.perf_counter()
            add_to_pool(k, cur_d, cur_st, cur_s, prev_set)
            t_pool_add += time.perf_counter() - t0

            # ── İç döngü ────────────────────────────────────────────
            # Kabul kriteri: mesafe + ardışık penaltı + günlük uyum tahmini.
            # Weight-sweep ağırlıkları (_w1,_w2,_w3) bu outer iterasyon boyunca
            # sabittir → iç döngü karşılaştırmaları tutarlı kalır.
            consec_w = CONSEC_W

            def day_score(dist_val, starters_list, sol_list=None):
                """Gün skoru = w1·mesafe + w3·ardışık + w2·günlük araç-içi puan tahmini.
                Not: haftalık gerçek f2 compute_f2_weekly ile hesaplanır."""
                overlap = sum(1 for s in starters_list if int(s) in prev_set)
                if sol_list is not None and _has_puan:
                    day_puan = compute_f2(sol_list, starters_list)
                    min_p    = min(day_puan.values()) if day_puan else 0.0
                    f2_day   = W_PUAN * min_p + W_PUAN_SABIT
                else:
                    f2_day   = W_PUAN_SABIT
                return (_w1 * dist_val * norm_distance
                        + _w3 * overlap * norm_consecutive * consec_w
                        + _w2 * f2_day)

            cur_score    = day_score(cur_d, cur_st, cur_s)
            # ── İç döngü her zaman tam limit kullansın ──────────────
            # (Sürücü sayısını değiştiren operatörlere şans verilsin)
            eff_inner_limit = INNER_NO_IMPROVE_LIMIT

            inner_no_imp = 0
            t0           = time.perf_counter()

            for _inner_i in range(innerIteration_base):
                if inner_no_imp >= eff_inner_limit:
                    break
                # Zaman kontrolü (her 10 iç iterasyonda bir; ucuz ama etkili)
                if (_inner_i & 7) == 0 and time.time() - total_start > TIME_CAP:
                    _time_up = True
                    break

                s1  = copy.deepcopy(cur_s)
                st1 = copy.deepcopy(cur_st)

                # MOVE_PROBS'tan türetilen kümülatif eşikler (MOVE_CUM):
                # [swap, drvswap, relocate, drv_relocate, add, remove]
                move = random.random()
                if move < MOVE_CUM[0]:
                    s1, st1 = swapping(s1, st1)
                elif move < MOVE_CUM[1]:
                    s1, st1 = inter_route_driver_swap(s1, st1)
                elif move < MOVE_CUM[2]:
                    s1, st1 = relocate(s1, st1)
                elif move < MOVE_CUM[3]:
                    s1, st1 = driver_and_relocate(s1, st1)
                elif move < MOVE_CUM[4]:
                    s1, st1 = add_driver(s1, st1, max_cars_day)
                else:
                    s1, st1 = remove_driver(s1, st1, mCenter_day)

                alt_s, alt_d, alt_st = Alternating(s1, st1)
                new_d     = sum(alt_d)
                new_score = day_score(new_d, alt_st, alt_s)

                if new_score < cur_score:
                    cur_d, cur_s, cur_st = new_d, alt_s, alt_st
                    cur_score            = new_score
                    inner_no_imp         = 0
                    # İyileşen çözümü havuza ekle
                    add_to_pool(k, cur_d, cur_st, cur_s, prev_set)
                else:
                    inner_no_imp += 1

            t_inner += time.perf_counter() - t0

            week_obj.append(cur_d)
            week_sol.append(cur_s)
            week_starters.append(cur_st)

            for s in cur_st:
                carUserStatistic[int(s) - 1][k] = 1

            # ── Son çözümü de havuza ekle ────────────────────────────
            t0 = time.perf_counter()
            add_to_pool(k, cur_d, cur_st, cur_s, prev_set)
            t_pool_add += time.perf_counter() - t0

        # ── Zaman doldu ve hafta YARIM kaldıysa değerlendirme yapma ──
        # (eksik week_starters ile haftalık hesap yanlış sonuç üretir).
        # Hafta tamsa değerlendirilir, arşive eklenir, sonra durulur.
        if len(week_starters) < nDay:
            print(f"  [Zaman sınırı] {TIME_CAP:.0f}s aşıldı → outer durdu "
                  f"(ii={ii}, yarım hafta atlandı)", flush=True)
            break

        # ── Haftalık değerlendirme ───────────────────────────────────
        usage = np.zeros(nParticipant)
        for d in range(nDay - 1):
            for s in week_starters[d]:
                if s in week_starters[d + 1]:
                    usage[int(s) - 1] += 1
        m_consec    = max(usage)
        # 3 amaçlı obj: mesafe + ardışık + araç içi puan (5 günlük kümülatif min)
        f2_week     = compute_f2_weekly(week_sol, week_starters)
        total_score = sum(week_obj) * norm_distance + m_consec * norm_consecutive + f2_week

        # ── Ham min_puan hesabı (Pareto arşivi için) ────────────────
        # f2_neg = -min_puan  →  küçük = iyi  (f2 maksimize edilmek istendiği için işaret çevrildi)
        if _has_puan:
            _min_puan_iter = weekly_min_puan(week_sol, week_starters)
        else:
            _min_puan_iter = 0.0

        # ── Pareto arşivine ekle ─────────────────────────────────────
        update_archive({
            't_found'      : time.time() - _RUN_T0,
            'obj'          : (sum(week_obj), -_min_puan_iter, m_consec),
            'sol'          : copy.deepcopy(week_sol),
            'starters'     : copy.deepcopy(week_starters),
            'distance_list': list(week_obj),
            'run'          : run,
            'iter'         : ii,
        })

        # Erken kayıt: her iterasyonda arşivi diske yaz. Süreç zaman aşımıyla
        # öldürülse bile o ana kadarki Pareto arşivi korunur.
        write_archive_csv()

        # Tam hafta değerlendirilip arşivlendi; zaman dolduysa şimdi dur.
        if _time_up:
            print(f"  [Zaman sınırı] {TIME_CAP:.0f}s aşıldı → outer durdu (ii={ii})",
                  flush=True)
            break

        if total_score < max_objTotal:
            max_objTotal      = total_score
            final_consecutive = m_consec
            final_distance    = week_obj
            final_sol         = week_sol
            final_starters    = week_starters
            no_improve_count  = 0
            _log(f"  [İyileşme] ii={ii:3d} | Obj={max_objTotal:.4f} | "
                 f"Dist={sum(final_distance):.2f} | Consec={int(final_consecutive)} | "
                 f"Iter={time.time()-iter_start:.2f}s")
        else:
            no_improve_count += 1

    outer_time = time.time() - start_t
    print(f"\n  Outer döngü tamamlandı: {outer_time:.2f}s")
    if final_sol is None:
        # Zaman sınırı içinde hiçbir tam hafta tamamlanamadı.
        print("  ⚠ UYARI: zaman sınırı içinde hiç tam hafta tamamlanamadı.")
        print("     Öneri: --max_combos değerini düşür (ör. 200-500) ve/veya")
        print("     --time_cap değerini artır. Bu problem bu ayarlarla çok ağır.")
    else:
        print(f"  Bu run en iyi obj: {max_objTotal:.4f} | "
              f"Dist: {sum(final_distance):.2f} | Consec: {int(final_consecutive)}")

    # Global en iyiyi güncelle
    if max_objTotal < global_best_obj:
        global_best_obj      = max_objTotal
        global_best_sol      = final_sol
        global_best_starters = final_starters
        global_best_dist     = final_distance
        global_best_consec   = final_consecutive

    # Zamanlama özeti (kısa)
    print(f"\n  Zamanlama: iç_döngü={t_inner:.1f}s | cluster={t_cluster:.2f}s | toplam={outer_time:.1f}s")

    # ── Her run sonunda beam search ─────────────────────────────────
    t0_beam = time.perf_counter()
    sync_pools()
    run_pool_result = greedy_pool_combination()
    t_run_beam = time.perf_counter() - t0_beam

    run_beam_obj      = max_objTotal
    run_beam_dist     = sum(final_distance) if final_distance else float('inf')
    run_beam_consec   = final_consecutive
    run_beam_sol      = final_sol
    run_beam_starters = final_starters
    run_beam_distance = list(final_distance)

    if run_pool_result is not None:
        rb_selected, rb_dist, rb_consec, rb_score = run_pool_result
        if rb_score < run_beam_obj:
            run_beam_obj      = rb_score
            run_beam_consec   = rb_consec
            run_beam_dist     = sum(c['dist'] for c in rb_selected)
            run_beam_distance = [c['dist']     for c in rb_selected]
            run_beam_sol      = [c['sol']      for c in rb_selected]
            run_beam_starters = [c['starters'] for c in rb_selected]

    print(f"  Run {run} beam: Obj={run_beam_obj:.4f} | "
          f"Dist={run_beam_dist:.2f} | Consec={int(run_beam_consec)} | "
          f"({t_run_beam:.3f}s)")

    # Global en iyiyi beam sonrası ile güncelle
    if run_beam_obj < global_best_obj:
        global_best_obj      = run_beam_obj
        global_best_sol      = run_beam_sol
        global_best_starters = run_beam_starters
        global_best_dist     = run_beam_distance
        global_best_consec   = run_beam_consec

    # Run bazında Excel kaydı (beam sonrası)
    running_time = outer_time + t_run_beam
    work_sheet.cell(row=1 + son, column=1).value = f"Run: {run} (beam)"
    work_sheet.cell(row=2 + son, column=1).value = "Running time is:"
    work_sheet.cell(row=2 + son, column=2).value = running_time
    work_sheet.cell(row=3 + son, column=1).value = "Total Objective"
    work_sheet.cell(row=3 + son, column=2).value = run_beam_obj
    work_sheet.cell(row=4 + son, column=1).value = "objective-1 (distance)"
    work_sheet.cell(row=4 + son, column=8).value = run_beam_dist
    work_sheet.cell(row=5 + son, column=1).value = "objective-2 (consecutive)"
    work_sheet.cell(row=5 + son, column=2).value = run_beam_consec
    for i in range(len(run_beam_distance)):
        work_sheet.cell(row=4 + son, column=3 + i).value = run_beam_distance[i]
    son += 6
    results_data.append([run, run_beam_obj, run_beam_dist,
                          run_beam_consec, running_time])

    # Havuz boyutunu göster
    pool_sizes = [len(day_candidate_pool[d]) for d in range(nDay)]
    print(f"  Havuz boyutları: {pool_sizes}  (run'lar arası birikir)")

# ============================================================
# TÜM RUN'LAR BİTTİ — GLOBAL BEAM SEARCH (tüm havuz birleşik)
# ============================================================
total_time = time.time() - total_start
print(f"\n{'='*65}")
print(f"  Tüm run'lar tamamlandı: {total_time:.1f}s")
print(f"  Global en iyi (run bazında beam): {global_best_obj:.4f}")
print(f"{'='*65}")

# Havuz senkronizasyonu
print("\n--- Havuz senkronizasyonu ---")
t0 = time.perf_counter()
sync_pools()
t_sync = time.perf_counter() - t0
print(f"  Tamamlandı: {t_sync:.3f}s")
for d in range(nDay):
    print(f"  Gün {d+1} havuz boyutu: {len(day_candidate_pool[d])}")

# Tüm günlerin havuz içeriği (mesafe doğrulaması — pahalı; QUIET'te atlanır)
if not QUIET:
    for d in range(nDay):
        print(f"\nGün {d+1} havuz içeriği ({len(day_candidate_pool[d])} aday):")
        for i, cand in enumerate(day_candidate_pool[d]):
            # Gerçek mesafe doğrulaması
            actual_d = 0.0
            for r in range(len(cand['starters'])):
                driver = int(cand['starters'][r])
                pax    = [int(p) for p in cand['sol'][r]]
                nodes  = [driver] + pax
                rd     = sum(distanceCalculator(nodes[j], nodes[j+1])
                             for j in range(len(nodes)-1))
                rd    += distanceCalculator(nodes[-1], nParticipant + 1)
                actual_d += rd
            mismatch = " ⚠MISMATCH" if abs(actual_d - cand['dist']) > 0.01 else ""
            print(f"  [{i:2d}] dist={cand['dist']:7.2f} (gerçek={actual_d:7.2f}) "
                  f"sürücüler={sorted(int(s) for s in cand['starters'])}{mismatch}")

# Beam search
print("\n--- Beam search havuz kombinasyon seçimi ---")
t0 = time.perf_counter()
pool_result = greedy_pool_combination()
t_combo     = time.perf_counter() - t0
print(f"  Tamamlandı: {t_combo:.3f}s")

# ── Hiç geçerli çözüm yoksa: arşivi yaz ve temiz çık ────────────
# (Aşağıdaki raporlama global_best_* None iken çöker.)
if global_best_sol is None and pool_result is None:
    _n = write_archive_csv()
    print("\n" + "=" * 65)
    print("UYARI: Zaman sınırı içinde hiç tam çözüm bulunamadı.")
    print(f"Pareto arşivi: {_ARCHIVE_PATH} ({_n} çözüm)")
    print("Öneri: --max_combos düşür (200-500) ve/veya --time_cap artır.")
    print("=" * 65)
    write_run_summary("no_solution")
    raise SystemExit(0)

old_obj    = global_best_obj
old_dist   = sum(global_best_dist) if global_best_dist else float('inf')
old_consec = global_best_consec

final_obj      = global_best_obj
final_distance = global_best_dist
final_sol      = global_best_sol
final_starters = global_best_starters
final_consec   = global_best_consec

if pool_result is not None:
    selected, p_dist, p_consec, p_score = pool_result
    if p_score < final_obj:
        final_obj      = p_score
        final_consec   = p_consec
        final_distance = [c['dist']     for c in selected]
        final_sol      = [c['sol']      for c in selected]
        final_starters = [c['starters'] for c in selected]

# ── Hiç geçerli çözüm yoksa: arşivi yaz ve temiz çık ────────────
# (Excel raporlama bölümü final_sol=None ile çöker.)
if final_sol is None:
    _n = write_archive_csv()
    print("\n" + "=" * 65)
    print("UYARI: Zaman sınırı içinde hiç tam çözüm bulunamadı.")
    print(f"Pareto arşivi: {_ARCHIVE_PATH} ({_n} çözüm)")
    print("Öneri: --max_combos düşür (200-500) ve/veya --time_cap artır.")
    print("=" * 65)
    write_run_summary("no_solution")
    raise SystemExit(0)

# Özet karşılaştırma
print("\n" + "=" * 65)
print("ÇÖZÜM DEĞİŞİM ÖZETİ:")
print(f"  {'Metrik':<20} | {'Outer en iyisi':>14} | {'Beam sonrası':>13}")
print("  " + "-" * 52)
print(f"  {'Toplam Mesafe':<20} | {old_dist:>14.2f} | {sum(final_distance):>13.2f}")
print(f"  {'Max Ardışık':<20} | {old_consec:>14.0f} | {final_consec:>13.0f}")
print(f"  {'Obj (Norm)':<20} | {old_obj:>14.4f} | {final_obj:>13.4f}")

print("\nZAMANLAMA ÖZETİ:")
print(f"  Toplam süre (tüm run'lar) : {total_time:.1f}s")
print(f"  Havuz senkronizasyonu     : {t_sync:.3f}s")
print(f"  Beam search               : {t_combo:.3f}s")

# Final çözüm
_f1_final = sum(final_distance) * norm_distance
_f3_final = final_consec * norm_consecutive
_f2_final = compute_f2_weekly(final_sol, final_starters)
# Gün bazında min_puan için kümülatif hesap
_min_puan_weekly = weekly_min_puan(final_sol, final_starters)

print("\n" + "=" * 65)
print(f"  EN İYİ ÇÖZÜM  (Test {test_problem})")
print("=" * 65)
print(f"  Toplam Amaç (normalize): {final_obj:.4f}")
print(f"  ├─ f1 Mesafe            : {_f1_final:.4f}  ({sum(final_distance):.2f} × {norm_distance:.6f})")
print(f"  ├─ f2 Araç içi puan    : {_f2_final:.4f}  (W_PUAN × ψ + 0.5,  ψ={_min_puan_weekly:.4f}, mod={PSI_MODE})")
print(f"  └─ f3 Ardışık           : {_f3_final:.4f}  ({int(final_consec)} × {norm_consecutive:.4f})")
print(f"  Toplam Mesafe          : {sum(final_distance):.2f}")
print(f"  Max Ardışık Kullanım   : {int(final_consec)}")
print("=" * 65)

for k in range(nDay):
    # Gerçek günlük mesafeyi yazdırılan rotalardan tekrar hesapla — doğrulama
    actual_day_dist = 0.0
    for r in range(len(final_starters[k])):
        driver = int(final_starters[k][r])
        pax    = [int(p) for p in final_sol[k][r]]
        nodes  = [driver] + pax
        d      = sum(distanceCalculator(nodes[i], nodes[i+1])
                     for i in range(len(nodes)-1))
        d     += distanceCalculator(nodes[-1], nParticipant + 1)
        actual_day_dist += d

    mismatch = ""
    if abs(actual_day_dist - final_distance[k]) > 0.01:
        mismatch = f"  ⚠ KAYITLI={final_distance[k]:.2f} ile EŞLEŞMİYOR!"

    # Günün araç içi puan bilgisi (günlük birikim)
    _day_puan_dict = compute_f2(final_sol[k], final_starters[k])
    _min_puan_day  = min(_day_puan_dict.values()) if _day_puan_dict else 0.0

    print(f"\n  --- Gün {k+1} ---  (mesafe: {actual_day_dist:.2f} | "
          f"min_puan_gün: {_min_puan_day:.4f}){mismatch}")
    for r in range(len(final_starters[k])):
        driver = int(final_starters[k][r])
        pax    = [int(p) for p in final_sol[k][r]]
        nodes  = [driver] + pax
        route_d = sum(distanceCalculator(nodes[i], nodes[i+1])
                      for i in range(len(nodes)-1))
        route_d += distanceCalculator(nodes[-1], nParticipant + 1)
        if pax:
            rstr = f"{driver} → " + " → ".join(str(p) for p in pax) + f" → OFİS  ({route_d:.2f})"
        else:
            rstr = f"{driver} → OFİS  (tek kişi) ({route_d:.2f})"
        print(f"    Araç {r+1}: {rstr}")

print("\n" + "-" * 65)
print("  Kişi Bazında Sürücülük Özeti:")
driver_count = {i + 1: 0 for i in range(nParticipant)}
for k in range(nDay):
    for s in final_starters[k]:
        driver_count[int(s)] += 1
for pid, cnt in driver_count.items():
    if cnt > 0:
        print(f"    Kişi {pid:>3}: {'█' * cnt} ({cnt} gün)")
print("=" * 65 + "\n")

# ============================================================
# PARETO ARŞİVİ RAPORU
# ============================================================
print(f"\n{'='*65}")
print(f"  PARETO ARŞİVİ  —  {len(pareto_archive)} çözüm")
print(f"{'='*65}")
print(f"  {'#':>3}  {'Mesafe':>10}  {'MinPuan':>10}  {'Ardışık':>8}  {'Run/İter'}")
print(f"  {'-'*58}")

pareto_archive.sort(key=lambda x: x['obj'][0])   # f1 mesafeye göre sırala

for idx, entry in enumerate(pareto_archive):
    f1, f2_neg, f3 = entry['obj']
    print(f"  {idx+1:>3}  {f1:>10.2f}  {-f2_neg:>10.4f}  {int(f3):>8}  "
          f"run={entry['run']} iter={entry['iter']}")

print(f"{'='*65}\n")

# Final Excel kaydı (beam sonrası)
work_sheet.cell(row=1 + son, column=1).value = "FINAL (beam sonrası)"
work_sheet.cell(row=2 + son, column=1).value = "Running time is:"
work_sheet.cell(row=2 + son, column=2).value = total_time
work_sheet.cell(row=3 + son, column=1).value = "Total Objective"
work_sheet.cell(row=3 + son, column=2).value = final_obj
work_sheet.cell(row=4 + son, column=1).value = "objective-1 (distance)"
work_sheet.cell(row=4 + son, column=8).value = sum(final_distance)
work_sheet.cell(row=5 + son, column=1).value = "objective-2 (consecutive)"
work_sheet.cell(row=5 + son, column=2).value = final_consec
for i in range(len(final_distance)):
    work_sheet.cell(row=4 + son, column=3 + i).value = final_distance[i]

# ============================================================
# KAYDET
# ============================================================
print("\nDosyalar kaydediliyor...")

# Pareto arşivini ayrı sheet'e yaz
ws_pareto = wb.create_sheet("Pareto_Archive")
ws_pareto.append(["#", "Mesafe (f1)", "MinPuan (f2)", "Ardisik (f3)", "Run", "Iter"])
for idx, entry in enumerate(pareto_archive):
    f1, f2_neg, f3 = entry['obj']
    ws_pareto.append([idx + 1, round(f1, 4), round(-f2_neg, 4),
                      int(f3), entry['run'], entry['iter']])
wb.save(os.path.join(OUT_DIR, 'Detailed_Test' + str(test_problem) + '.xlsx'))
pd.DataFrame(results_data,
             columns=["Run", "Obj", "Dist", "Consec", "Time"]).to_excel(
    os.path.join(OUT_DIR, 'Summary_Test' + str(test_problem) + '.xlsx'), index=False)

# ============================================================
# PARETO ARŞİVİ — CSV  (evaluate.py / tuner okur)
# ============================================================
# Gerçek amaç değerleri yazılır (arama ağırlıklarından bağımsız):
#   f1_distance : toplam mesafe              (minimize)
#   min_puan    : haftalık min araç-içi puan (maksimize — gerçek işaret)
#   f3_SD       : max ardışık sürücülük      (minimize)
# NOT: arşiv her iterasyonda da yazılıyor; bu son yazım nihai halidir.
_n_arch = write_archive_csv()
write_run_summary("ok")
print(f"Pareto arşivi CSV yazıldı: {_ARCHIVE_PATH}  ({_n_arch} çözüm)")
print("Tamamlandı.")