#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
basic_nsgaii_tunable.py

Sade NSGA-II baseline'ın parametre ayarlanabilir sürümü.

Amaçlar CBPS ile aynı ham değerlerdir:
    f1_distance : minimize
    min_puan    : maximize
    f3_SD       : minimize

Bu sürüm Optuna tuner tarafından komut satırından çağrılmak üzere hazırlanmıştır.

Önemli metodolojik tercih:
- POP_SIZE tune edilir.
- Toplam fitness değerlendirme bütçesi (eval_budget) SABİT tutulur.
- N_GEN = floor(eval_budget / pop_size) olarak türetilir.
Böylece Optuna'nın yalnızca "daha fazla değerlendirme yapan" ayarı seçmesi engellenir.
"""

import sys as _sys
# Windows'ta çıktı dosyaya yönlendirilince cp1254 kullanılır ve ψ, α, ═ gibi karakterlerde
# UnicodeEncodeError oluşur → çıktıyı UTF-8'e çevir.
for _st in (_sys.stdout, _sys.stderr):
    try:
        _st.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
import argparse
import os
import math
import random
import time
import copy
from pathlib import Path

import numpy as np
import pandas as pd
from deap import base, creator, tools


# ============================================================
# KOMUT SATIRI
# ============================================================
def parse_args():
    ap = argparse.ArgumentParser(description="Tunable basic NSGA-II baseline")
    ap.add_argument("--test", type=int, default=1)
    ap.add_argument("--seed", type=int, default=1)

    ap.add_argument("--pop_size", type=int, default=500)
    ap.add_argument("--eval_budget", type=int, default=50000)

    ap.add_argument("--cxpb", type=float, default=0.80)
    ap.add_argument("--mutpb", type=float, default=0.20)
    ap.add_argument("--day_swap_prob", type=float, default=0.50)

    ap.add_argument("--time_cap", type=float, default=0.0,
                    help="Saniye. 0 = kapalı. Süre dolarsa mevcut popülasyon raporlanır.")
    ap.add_argument("--archive_out", default=None)
    ap.add_argument("--out_dir", default=".", help="v2: run_cbps.py ile uyum için (çıktılar archive_out yanına yazılır)")
    ap.add_argument("--quiet", type=int, default=0)

    # — v2: uyum verisi —
    ap.add_argument("--uyum_file", default=None,
                    help="Uyum matrisi CSV. Verilmezse Test_Problems/uyum_matrisi_{n}x{n}.csv")

    # — v2: güçlendirilmiş NSGA-II bileşenleri (hakem 4. madde) —
    ap.add_argument("--enhanced", type=int, default=0,
                    help="1: route_opt=1, ext_archive=1, ls_prob=0.2, ls_iters=10 (aşağıdakiler verilmediyse)")
    ap.add_argument("--route_opt", type=int, default=None,
                    help="1: her araçta yolcu sırası değerlendirmede en iyi sıraya getirilir (≤4 yolcu, tam sayım)")
    ap.add_argument("--ext_archive", type=int, default=None,
                    help="1: koşu boyunca bulunan tüm baskın olmayan çözümleri tutan dış arşiv")
    ap.add_argument("--ls_prob", type=float, default=None,
                    help="yavruya Pareto-baskınlık tabanlı yerel arama uygulama olasılığı")
    ap.add_argument("--ls_iters", type=int, default=None, help="yerel aramada denenen komşu sayısı")

    # Operatör karışımı baseline'da eşit tutulur; tuner bunu değiştirmez.
    ap.add_argument("--p_swap", type=float, default=0.25)
    ap.add_argument("--p_relocate", type=float, default=0.25)
    ap.add_argument("--p_order", type=float, default=0.25)
    ap.add_argument("--p_driver", type=float, default=0.25)

    return ap.parse_args()


ARGS = parse_args()

_E = bool(ARGS.enhanced)
ROUTE_OPT   = bool(ARGS.route_opt) if ARGS.route_opt is not None else _E
EXT_ARCHIVE = bool(ARGS.ext_archive) if ARGS.ext_archive is not None else _E
LS_PROB     = ARGS.ls_prob if ARGS.ls_prob is not None else (0.2 if _E else 0.0)
LS_ITERS    = ARGS.ls_iters if ARGS.ls_iters is not None else 10
VARIANT     = "enhanced" if (ROUTE_OPT or EXT_ARCHIVE or LS_PROB > 0) else "basic"
_T0         = time.time()

TEST_PROBLEM = ARGS.test
POP_SIZE = ARGS.pop_size
EVAL_BUDGET = ARGS.eval_budget
CXPB = ARGS.cxpb
MUTPB = ARGS.mutpb
DAY_SWAP_PROB = ARGS.day_swap_prob
TIME_CAP = ARGS.time_cap
QUIET = bool(ARGS.quiet)

CAR_CAPACITY = 5

MUTATION_PROBS = {
    "passenger_swap": ARGS.p_swap,
    "passenger_relocate": ARGS.p_relocate,
    "route_order": ARGS.p_order,
    "driver_role": ARGS.p_driver,
}

if POP_SIZE < 4 or POP_SIZE % 4 != 0:
    raise ValueError("pop_size selTournamentDCD için 4'ün katı ve >=4 olmalıdır.")

if EVAL_BUDGET < POP_SIZE:
    raise ValueError("eval_budget en az pop_size kadar olmalıdır.")

if not (0.0 <= CXPB <= 1.0 and 0.0 <= MUTPB <= 1.0 and 0.0 <= DAY_SWAP_PROB <= 1.0):
    raise ValueError("cxpb, mutpb ve day_swap_prob [0,1] aralığında olmalıdır.")

if sum(MUTATION_PROBS.values()) <= 0:
    raise ValueError("Mutasyon operatörü olasılıklarının toplamı > 0 olmalıdır.")

# İlk popülasyon da değerlendirme bütçesine dahildir.
# Yaklaşık toplam değerlendirme = POP_SIZE * (1 + N_GEN)
N_GEN = max(1, EVAL_BUDGET // POP_SIZE - 1)


# ============================================================
# VERİ OKUMA
# ============================================================
def find_data_dir():
    script_dir = Path(__file__).resolve().parent
    candidates = [
        script_dir / "Test_Problems",
        script_dir.parent / "Test_Problems",
        Path.cwd() / "Test_Problems",
        script_dir,
        Path.cwd(),
    ]
    required = [
        f"car_owner_test{TEST_PROBLEM}.csv",
        f"schedule_test{TEST_PROBLEM}.csv",
        f"distance_matrix_test{TEST_PROBLEM}.csv",
    ]
    for d in candidates:
        if all((d / f).exists() for f in required):
            return d
    raise FileNotFoundError("Test_Problems klasörü veya gerekli dosyalar bulunamadı.")


def load_data():
    data_dir = find_data_dir()

    car_owner = (
        pd.read_csv(data_dir / f"car_owner_test{TEST_PROBLEM}.csv", header=None)
        .iloc[1:, 1:]
        .to_numpy()
    )

    schedule = (
        pd.read_csv(data_dir / f"schedule_test{TEST_PROBLEM}.csv", header=None)
        .iloc[2:, 1:]
        .to_numpy()
    )

    distance = (
        pd.read_csv(data_dir / f"distance_matrix_test{TEST_PROBLEM}.csv", header=None)
        .iloc[2:, 2:]
        .astype(float)
        .to_numpy()
    )

    n_workers = len(schedule) - 1
    n_days = len(schedule[1])
    office_id = n_workers + 1

    car_owners = {
        i + 1
        for i in range(n_workers)
        if float(car_owner[i][0]) == 1.0
    }

    # v2: uyum matrisi (satır = kaynak i, sütun = hedef p, köşegen boş), kişi no = çalışan no
    uyum_path = Path(ARGS.uyum_file) if ARGS.uyum_file else data_dir / f"uyum_matrisi_{n_workers}x{n_workers}.csv"
    C = pd.read_csv(uyum_path, index_col=0)
    C.index = [int(float(x)) for x in C.index]
    C.columns = [int(float(x)) for x in C.columns]
    if C.shape != (n_workers, n_workers) or sorted(C.index) != list(range(1, n_workers + 1)):
        raise ValueError(f"{uyum_path}: boyut/etiket hatası {C.shape}, beklenen {n_workers}x{n_workers}")
    compatibility = {}
    for i in range(1, n_workers + 1):
        for p in range(1, n_workers + 1):
            if i != p:
                v = float(C.at[i, p])
                if not np.isfinite(v) or abs(v) > 1 + 1e-9:
                    raise ValueError(f"{uyum_path}: c({i},{p})={v} geçersiz")
                compatibility[(i, p)] = v
    global UYUM_PATH
    UYUM_PATH = str(uyum_path)

    return data_dir, car_owners, schedule, distance, compatibility, n_workers, n_days, office_id


UYUM_PATH = None
(
    DATA_DIR,
    CAR_OWNERS,
    SCHEDULE,
    DISTANCE,
    COMPATIBILITY,
    N_WORKERS,
    N_DAYS,
    OFFICE_ID,
) = load_data()

# v2: ψ = min_{i∈I+} φ_i / n_i  (günlük ortalama uyum; CBPS v28 ve Gurobi v4 ile aynı)
OFFICE_DAYS = {i + 1: int(sum(1 for d in range(N_DAYS) if float(SCHEDULE[i][d]) == 1.0))
               for i in range(N_WORKERS)}
I_PLUS = [i for i, n in OFFICE_DAYS.items() if n >= 1]


# ============================================================
# YARDIMCILAR
# ============================================================
def workers_on_day(day):
    return [
        i + 1
        for i in range(N_WORKERS)
        if float(SCHEDULE[i][day]) == 1.0
    ]


_ORDER_CACHE = {}

def best_order(route):
    """v2: sürücü sabit, yolcu sırası tüm permütasyonlar denenerek en kısa rota (≤4 yolcu)."""
    if len(route) <= 2:
        return list(route)
    key = (route[0], tuple(sorted(route[1:])))
    r = _ORDER_CACHE.get(key)
    if r is None:
        import itertools
        best, best_d = None, float("inf")
        for perm in itertools.permutations(route[1:]):
            cand = [route[0], *perm]
            dd = route_distance(cand)
            if dd < best_d:
                best, best_d = cand, dd
        r = best
        _ORDER_CACHE[key] = r
    return list(r)


def route_distance(route):
    if not route:
        return 0.0

    d = 0.0
    for a, b in zip(route[:-1], route[1:]):
        d += DISTANCE[a - 1][b - 1]

    d += DISTANCE[route[-1] - 1][OFFICE_ID - 1]
    return float(d)


# ============================================================
# RASTGELE UYGUN BAŞLANGIÇ
# ============================================================
def random_day_solution(day):
    workers = workers_on_day(day)

    if not workers:
        return []

    available_drivers = [w for w in workers if w in CAR_OWNERS]

    min_cars = math.ceil(len(workers) / CAR_CAPACITY)
    max_cars = min(len(available_drivers), len(workers))

    if len(available_drivers) < min_cars:
        raise ValueError(
            f"Gün {day+1}: fizibilite yok. "
            f"workers={len(workers)}, min_cars={min_cars}, available_drivers={len(available_drivers)}"
        )

    n_cars = random.randint(min_cars, max_cars)
    drivers = random.sample(available_drivers, n_cars)

    passengers = [w for w in workers if w not in drivers]
    random.shuffle(passengers)

    routes = [[d] for d in drivers]

    for p in passengers:
        feasible = [r for r in routes if len(r) < CAR_CAPACITY]
        random.choice(feasible).append(p)

    for route in routes:
        if len(route) > 2:
            tail = route[1:]
            random.shuffle(tail)
            route[1:] = tail

    return routes


def random_individual():
    return [random_day_solution(day) for day in range(N_DAYS)]


# ============================================================
# AMAÇLAR — CBPS İLE AYNI
# ============================================================
def objective_f1_distance(individual):
    return float(sum(
        route_distance(route)
        for day_routes in individual
        for route in day_routes
    ))


def objective_f3_SD(individual):
    usage = np.zeros(N_WORKERS)

    starters_by_day = [
        [route[0] for route in day_routes if route]
        for day_routes in individual
    ]

    for d in range(N_DAYS - 1):
        next_set = set(starters_by_day[d + 1])
        for s in starters_by_day[d]:
            if s in next_set:
                usage[int(s) - 1] += 1

    return int(max(usage)) if len(usage) else 0


def day_compatibility(day_routes):
    puan_kisi = {}

    for route in day_routes:
        if not route:
            continue

        group = [int(x) for x in route]

        for i in group:
            puan_kisi[i] = sum(
                COMPATIBILITY.get((i, p), 0.0)
                for p in group
                if p != i
            )

    return puan_kisi


def objective_min_puan(individual):
    """v2: ψ = min_{i∈I+} (haftalık uyum / ofis günü sayısı)."""
    cumul = {i: 0.0 for i in I_PLUS}

    for day_routes in individual:
        day_puan = day_compatibility(day_routes)
        for i, p in day_puan.items():
            if i in cumul:
                cumul[i] += p

    return float(min(cumul[i] / OFFICE_DAYS[i] for i in cumul)) if cumul else 0.0


EVAL_COUNT = [0]
ARCHIVE = []   # v2 dış arşiv: [(obj, birey kopyası, bulunma zamanı)]


def _dominates(a, b):
    # a, b: (f1 min, ψ max, SD min)
    return (a[0] <= b[0] and a[1] >= b[1] and a[2] <= b[2]) and (a[0] < b[0] or a[1] > b[1] or a[2] < b[2])


def archive_update(obj, individual):
    key = (round(obj[0], 9), round(obj[1], 9), int(obj[2]))
    for o, _, _ in ARCHIVE:
        if _dominates(o, obj) or (round(o[0], 9), round(o[1], 9), int(o[2])) == key:
            return
    ARCHIVE[:] = [e for e in ARCHIVE if not _dominates(obj, e[0])]
    ARCHIVE.append((obj, copy.deepcopy([[list(r) for r in day] for day in individual]), time.time() - _T0))


def evaluate(individual):
    EVAL_COUNT[0] += 1
    if ROUTE_OPT:
        for day_routes in individual:
            for k, route in enumerate(day_routes):
                if len(route) > 2:
                    day_routes[k] = best_order(route)
    obj = _evaluate_raw(individual)
    if EXT_ARCHIVE:
        archive_update(obj, individual)
    return obj


def _evaluate_raw(individual):
    return (
        objective_f1_distance(individual),
        objective_min_puan(individual),
        objective_f3_SD(individual),
    )


# ============================================================
# CROSSOVER
# ============================================================
def crossover_by_day(ind1, ind2):
    for day in range(N_DAYS):
        if random.random() < DAY_SWAP_PROB:
            tmp = copy.deepcopy(ind1[day])
            ind1[day] = copy.deepcopy(ind2[day])
            ind2[day] = tmp
    return ind1, ind2


# ============================================================
# MUTASYONLAR
# ============================================================
def mut_passenger_swap(individual):
    candidate_days = []
    for d, routes in enumerate(individual):
        positions = [
            (r_idx, p_idx)
            for r_idx, route in enumerate(routes)
            for p_idx in range(1, len(route))
        ]
        if len(positions) >= 2:
            candidate_days.append((d, positions))

    if not candidate_days:
        return individual

    d, positions = random.choice(candidate_days)
    (r1, p1), (r2, p2) = random.sample(positions, 2)

    individual[d][r1][p1], individual[d][r2][p2] = (
        individual[d][r2][p2],
        individual[d][r1][p1],
    )
    return individual


def mut_passenger_relocate(individual):
    candidate_days = []

    for d, routes in enumerate(individual):
        source_routes = [r_idx for r_idx, route in enumerate(routes) if len(route) >= 2]
        target_routes = [r_idx for r_idx, route in enumerate(routes) if len(route) < CAR_CAPACITY]

        feasible_pairs = [
            (s, t)
            for s in source_routes
            for t in target_routes
            if s != t
        ]

        if feasible_pairs:
            candidate_days.append((d, feasible_pairs))

    if not candidate_days:
        return individual

    d, pairs = random.choice(candidate_days)
    source_idx, target_idx = random.choice(pairs)

    source = individual[d][source_idx]
    target = individual[d][target_idx]

    passenger_pos = random.randrange(1, len(source))
    passenger = source.pop(passenger_pos)

    insert_pos = random.randint(1, len(target))
    target.insert(insert_pos, passenger)

    return individual


def mut_route_order(individual):
    candidates = []

    for d, routes in enumerate(individual):
        for r_idx, route in enumerate(routes):
            if len(route) >= 3:
                candidates.append((d, r_idx))

    if not candidates:
        return individual

    d, r_idx = random.choice(candidates)
    route = individual[d][r_idx]

    p1, p2 = random.sample(range(1, len(route)), 2)
    route[p1], route[p2] = route[p2], route[p1]

    return individual


def mut_driver_role(individual):
    candidates = []

    for d, routes in enumerate(individual):
        for r_idx, route in enumerate(routes):
            possible_positions = [
                pos
                for pos in range(1, len(route))
                if route[pos] in CAR_OWNERS
            ]
            if possible_positions:
                candidates.append((d, r_idx, possible_positions))

    if not candidates:
        return individual

    d, r_idx, positions = random.choice(candidates)
    route = individual[d][r_idx]
    new_driver_pos = random.choice(positions)

    route[0], route[new_driver_pos] = route[new_driver_pos], route[0]
    return individual


def local_search(individual, budget_left):
    """v2: Pareto-baskınlık tabanlı yerel arama. Aynı günde iki araç arasında yolcu taşıma/takas
    komşuları denenir; komşu mevcut çözümü domine ederse kabul edilir. Değerlendirmeler bütçeden düşer."""
    cur = individual.fitness.values
    used = 0
    for _ in range(LS_ITERS):
        if used >= budget_left:
            break
        cand = copy.deepcopy(list(individual))
        (mut_passenger_relocate if random.random() < 0.5 else mut_passenger_swap)(cand)
        obj = evaluate(cand); used += 1
        if _dominates(obj, cur):
            individual[:] = cand
            individual.fitness.values = obj
            cur = obj
    return used


def mutate(individual):
    names = list(MUTATION_PROBS.keys())
    probs = np.array([MUTATION_PROBS[n] for n in names], dtype=float)
    probs = probs / probs.sum()

    name = random.choices(names, weights=probs, k=1)[0]

    if name == "passenger_swap":
        mut_passenger_swap(individual)
    elif name == "passenger_relocate":
        mut_passenger_relocate(individual)
    elif name == "route_order":
        mut_route_order(individual)
    elif name == "driver_role":
        mut_driver_role(individual)

    return (individual,)


# ============================================================
# DEAP
# ============================================================
if not hasattr(creator, "FitnessCarpool3ObjTunable"):
    creator.create(
        "FitnessCarpool3ObjTunable",
        base.Fitness,
        weights=(-1.0, 1.0, -1.0)
    )

if not hasattr(creator, "CarpoolIndividualTunable"):
    creator.create(
        "CarpoolIndividualTunable",
        list,
        fitness=creator.FitnessCarpool3ObjTunable
    )


def build_toolbox():
    toolbox = base.Toolbox()
    toolbox.register(
        "individual",
        lambda: creator.CarpoolIndividualTunable(random_individual())
    )
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    toolbox.register("evaluate", evaluate)
    toolbox.register("mate", crossover_by_day)
    toolbox.register("mutate", mutate)
    toolbox.register("select", tools.selNSGA2)
    return toolbox


def run_nsga2(seed):
    random.seed(seed)
    np.random.seed(seed)

    toolbox = build_toolbox()
    start = time.time()

    pop = toolbox.population(n=POP_SIZE)
    eval_count = 0

    for ind in pop:
        ind.fitness.values = toolbox.evaluate(ind)
        eval_count += 1

    pop = toolbox.select(pop, len(pop))

    completed_gen = 0

    for gen in range(1, N_GEN + 1):
        if TIME_CAP > 0 and (time.time() - start) >= TIME_CAP:
            break

        offspring = tools.selTournamentDCD(pop, len(pop))
        offspring = [toolbox.clone(ind) for ind in offspring]

        for i in range(0, len(offspring), 2):
            if random.random() < CXPB:
                toolbox.mate(offspring[i], offspring[i + 1])
                del offspring[i].fitness.values
                del offspring[i + 1].fitness.values

        for ind in offspring:
            if random.random() < MUTPB:
                toolbox.mutate(ind)
                if ind.fitness.valid:
                    del ind.fitness.values

        invalid = [ind for ind in offspring if not ind.fitness.valid]

        # Sabit eval budget'ı aşma.
        remaining = EVAL_BUDGET - eval_count
        if remaining <= 0:
            break

        if len(invalid) > remaining:
            invalid = invalid[:remaining]

        for ind in invalid:
            ind.fitness.values = toolbox.evaluate(ind)
            eval_count += 1

        # v2: yerel arama (yalnızca enhanced)
        if LS_PROB > 0:
            for ind in invalid:
                if eval_count >= EVAL_BUDGET or (TIME_CAP > 0 and time.time() - start >= TIME_CAP):
                    break
                if random.random() < LS_PROB:
                    eval_count += local_search(ind, EVAL_BUDGET - eval_count)

        # Bütçe nedeniyle fitness'sız kalan offspring varsa environmental
        # selection'a sokma.
        valid_offspring = [ind for ind in offspring if ind.fitness.valid]
        pop = toolbox.select(pop + valid_offspring, POP_SIZE)

        completed_gen = gen

        if not QUIET and (gen == 1 or gen % 10 == 0 or gen == N_GEN):
            front = tools.sortNondominated(pop, len(pop), first_front_only=True)[0]
            print(
                f"Gen {gen:3d}/{N_GEN} | eval={eval_count}/{EVAL_BUDGET} | "
                f"Pareto={len(front)}"
            )

        if eval_count >= EVAL_BUDGET:
            break

    pareto = tools.sortNondominated(pop, len(pop), first_front_only=True)[0]
    runtime = time.time() - start

    return pareto, completed_gen, eval_count, runtime


# ============================================================
# ÇIKTI
# ============================================================
def _route_str(day_routes):
    return "/".join(">".join(str(int(x)) for x in route) for route in day_routes if route)


def _row(obj, individual, completed_gen, t_found):
    f1, min_puan, f3 = obj
    r = {"f1_distance": round(float(f1), 6), "min_puan": round(float(min_puan), 6),
         "f3_SD": int(round(f3)), "run": 1, "iter": completed_gen, "t_found_s": round(t_found, 2)}
    for d in range(N_DAYS):
        r[f"dist_d{d+1}"] = round(sum(route_distance(rt) for rt in individual[d] if rt), 4)
    for d in range(N_DAYS):
        r[f"cars_d{d+1}"] = sum(1 for rt in individual[d] if rt)
    r["total_cars"] = sum(r[f"cars_d{d+1}"] for d in range(N_DAYS))
    for d in range(N_DAYS):
        r[f"pax_d{d+1}"] = sum(len(rt) - 1 for rt in individual[d] if rt)
    for d in range(N_DAYS):
        r[f"routes_d{d+1}"] = _route_str(individual[d])
    return r


def main():
    pareto, completed_gen, eval_count, runtime = run_nsga2(ARGS.seed)

    if EXT_ARCHIVE:
        entries = [(o, ind, tf) for o, ind, tf in ARCHIVE]
    else:
        unique = {}
        for ind in pareto:
            o = tuple(ind.fitness.values)
            key = (round(float(o[0]), 10), round(float(o[1]), 10), int(round(o[2])))
            if key not in unique:
                unique[key] = (o, ind, runtime)
        entries = list(unique.values())
    entries.sort(key=lambda e: e[0][0])
    rows = [_row(o, ind, completed_gen, tf) for o, ind, tf in entries]
    df = pd.DataFrame(rows)

    if ARGS.archive_out:
        out = Path(ARGS.archive_out)
    else:
        out = Path(ARGS.out_dir) / f"archive_nsgaii_test{TEST_PROBLEM}.csv"

    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    summ = {"test": TEST_PROBLEM, "n_participant": N_WORKERS, "seed": ARGS.seed, "status": "ok",
            "variant": VARIANT, "wall_time_s": round(time.time() - _T0, 2), "time_cap_s": TIME_CAP,
            "archive_size": len(df), "eval_count": eval_count, "completed_gen": completed_gen,
            "psi_mode": "avg", "uyum_file": UYUM_PATH,
            "route_opt": int(ROUTE_OPT), "ext_archive": int(EXT_ARCHIVE),
            "ls_prob": LS_PROB, "ls_iters": LS_ITERS}
    summ.update({f"arg_{k}": v for k, v in vars(ARGS).items()
                 if k not in ("seed", "archive_out", "out_dir", "uyum_file")})
    pd.DataFrame([summ]).to_csv(out.with_name(out.stem + "_summary.csv"), index=False)

    if not QUIET:
        print("=" * 70)
        print(f"Test={TEST_PROBLEM} | seed={ARGS.seed} | variant={VARIANT}")
        print(f"pop_size={POP_SIZE} | eval_budget={EVAL_BUDGET} | derived_n_gen={N_GEN}")
        print(f"cxpb={CXPB:.4f} | mutpb={MUTPB:.4f} | day_swap_prob={DAY_SWAP_PROB:.4f}")
        print(f"completed_gen={completed_gen} | eval_count={eval_count} | runtime={runtime:.2f}s")
        print(f"Pareto size={len(df)}")
        print(f"Archive: {out}")


if __name__ == "__main__":
    main()
