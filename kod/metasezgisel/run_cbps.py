#!/usr/bin/env python3
"""CBPS (carpooling_v28.py) toplu koşu başlatıcı.
Her (test, seed) çifti ayrı bir işlem ve ayrı klasörde koşar:
    <out>/test{T}/seed{S}/archive.csv          Pareto arşivi (ayrıntılı)
    <out>/test{T}/seed{S}/archive_summary.csv  süre, seed, parametreler
    <out>/test{T}/seed{S}/log.txt              konsol çıktısı
Tamamlanmış koşular (summary status=ok) atlanır → kesilen toplu koşu kaldığı yerden devam eder.
Sonunda tüm özetler <out>/all_summaries.csv dosyasında birleştirilir.

Örnek:
  python run_cbps.py --tests 1-8 --seeds 1-10 --jobs 4 --time_cap 300 -- --max_combos 300
  ('--' sonrası her şey carpooling_v28.py'ye aynen geçer)
"""
import argparse, os, subprocess, sys, time, glob
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd

def aralik(s):
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out

ap = argparse.ArgumentParser()
ap.add_argument("--tests", required=True, help="ör. 1-8 veya 9-16,17-24")
ap.add_argument("--seeds", default="1-10")
ap.add_argument("--jobs", type=int, default=1,
                help="aynı anda koşacak işlem sayısı. Süre karşılaştırması yapılacağı için "
                     "fiziksel çekirdek sayısını AŞMAYIN; NSGA-II'de de aynı değeri kullanın.")
ap.add_argument("--time_cap", type=float, default=300)
ap.add_argument("--out", default="results_cbps")
ap.add_argument("--script", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "carpooling_v28.py"))
args, extra = ap.parse_known_args()
extra = [x for x in extra if x != "--"]

def tamam(d):
    p = os.path.join(d, "archive_summary.csv")
    try:
        return pd.read_csv(p).status.iloc[0] == "ok"
    except Exception:
        return False

def kos(t, s):
    d = os.path.join(args.out, f"test{t}", f"seed{s}")
    if tamam(d):
        return t, s, "atlandı (zaten tamam)", 0.0
    os.makedirs(d, exist_ok=True)
    cmd = [sys.executable, args.script, "--test", str(t), "--seed", str(s),
           "--time_cap", str(args.time_cap), "--quiet", "1",
           "--out_dir", d, "--archive_out", os.path.join(d, "archive.csv"), *extra]
    t0 = time.time()
    # Windows'ta çıktı dosyaya yönlendirilince Python cp1254 kullanır ve ψ, ═ gibi
    # karakterlerde UnicodeEncodeError ile çöker → alt işlemi UTF-8 moduna zorla.
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
    with open(os.path.join(d, "log.txt"), "w", encoding="utf-8") as log:
        rc = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
    return t, s, ("ok" if rc == 0 and tamam(d) else f"HATA (rc={rc}, bkz. {d}/log.txt)"), time.time() - t0

isler = [(t, s) for t in aralik(args.tests) for s in aralik(args.seeds)]
print(f"{len(isler)} koşu | jobs={args.jobs} | time_cap={args.time_cap}s | ek argümanlar: {extra}", flush=True)
with ThreadPoolExecutor(max_workers=args.jobs) as ex:
    for f in as_completed([ex.submit(kos, t, s) for t, s in isler]):
        t, s, durum, sure = f.result()
        print(f"  test{t:>2} seed{s:>2}: {durum}  ({sure:.0f}s)", flush=True)

ozet = [pd.read_csv(p) for p in glob.glob(os.path.join(args.out, "test*", "seed*", "archive_summary.csv"))]
if ozet:
    pd.concat(ozet).sort_values(["test", "seed"]).to_csv(os.path.join(args.out, "all_summaries.csv"), index=False)
    print(f"Özet: {os.path.join(args.out, 'all_summaries.csv')}")
