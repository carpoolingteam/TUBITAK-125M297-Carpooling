# Hibrit Çalışma Düzeninde Sosyal Uyum Odaklı Araç Paylaşımı (TÜBİTAK 1002, Proje No: 125M297)

Bu depo, 125M297 numaralı TÜBİTAK projesinin sonuç raporunda kullanılan test problemlerini, kişisel uyum verilerini, çözüm kodlarını, ham deney sonuçlarını ve raporun Bölüm 4 tablolarını yeniden üreten analiz kodunu içerir.

Problem: Hibrit çalışma düzeninde, çalışanların ofise geldiği günlere göre haftalık araç paylaşımı planlaması. Üç amaç birlikte ele alınır:

1. Toplam yolculuk mesafesinin en küçüklenmesi,
2. Bir aracın ardışık günlerde kullanım sayısının (δ) en küçüklenmesi,
3. Ofise gelen çalışanlar arasındaki en düşük günlük ortalama uyum puanının (ψ) en büyüklenmesi.

> **English summary.** Data, code and raw results for TÜBİTAK project 125M297 (three-objective carpooling under hybrid work with personal compatibility). `kod/analiz/analizler.py` regenerates all Chapter 4 tables of the final report from the raw results in `sonuclar/`. Raw survey responses are not shared for privacy reasons; derived, anonymised compatibility matrices and weights are provided.

---

## Klasör yapısı

```
carpooling-125M297/
├── README.md
├── requirements.txt
├── veri/
│   ├── test_problemleri/              24 test problemi (Gurobi kodlarının okuduğu biçim)
│   │   ├── Car_Owner/                 car_owner_testN.csv   (çalışan, araç sahibi mi: 1/0)
│   │   ├── Schedule/                  schedule_testN.csv    (çalışan × gün, ofiste mi: 1/0)
│   │   ├── Distance_Matrix/           distance_matrix_testN.csv (0 = sanal düğüm, 1..n = çalışanlar, n+1 = ofis)
│   │   └── normalize_obj_weight.csv   paylaşımsız senaryo mesafeleri (satır etiketi 0 → Test 1)
│   ├── test_problemleri_metasezgisel/ aynı 24 problem, CBPS ve NSGA-II'nin okuduğu biçim
│   └── uyum/
│       ├── uyum_matrisi_{10x10,30x30,50x50}.csv   yönlü uyum skorları c_ip (satır i → sütun p)
│       ├── kriterler_{10,30,50}.csv               kişiye özgü kriter ağırlıkları (AHP + iç bağımlılık)
│       ├── yonlu_kriter_puanlari_50.csv           50 çalışanlı set için kriter bazlı yönlü puanlar
│       └── uyum_verisi_anonim.xlsx                tutarlılık sonuçları, bağımlılık matrisi, 10/50 kişilik atamalar
├── kod/
│   ├── uyum/                     AHP tutarlılık denetimi ve uyum puanlarının hesaplanması
│   ├── metasezgisel/             CBPS (carpooling_v28.py), NSGA-II (nsgaii_v2.py), toplu koşu (run_cbps.py)
│   ├── skalerlestirme/           Gurobi modelleri: ağırlıklandırılmış toplam, ε-kısıt (AUGMECON2),
│   │                             Benson, ağırlıklı Chebyshev (10 ve 30 kişi), Pascoletti–Serafini
│   └── analiz/analizler.py       Bölüm 4 tablolarını ve Ek C'yi üretir
├── konfigurasyonlar/             parametre ayarı sonucunda seçilen CBPS ve NSGA-II parametreleri
└── sonuclar/
    ├── metasezgisel/{CBPS,NSGA-II,NSGA-II+}/testN/seedK/
    │       archive.csv           koşunun Pareto arşivi (amaçlar, günlük mesafe/araç/yolcu, rotalar)
    │       archive_summary.csv   seed, gerçek çalışma süresi, parametreler
    ├── skalerlestirme/           Test 1–8 için beş yöntemin alt problem kayıtları (durum, amaçlar, Gap, sınır, süre)
    ├── skalerlestirme/yeniden_cozum_4sa/  4 saatlik sınırla yeniden çözülen 15 alt problem
    ├── gurobi_30/                Test 9–16 ağırlıklandırılmış toplam sonuçları (1 saat süre sınırı)
    └── tablolar/                 analizler.py çıktıları (Tablo 4.1–4.14, Ek C)
```

## Kurulum

Python 3.10 ile test edilmiştir.

```
pip install -r requirements.txt
```

Skalerleştirme kodları Gurobi gerektirir (akademik lisans ile `gurobipy`). Metasezgisel kodlar ve analiz kodu Gurobi olmadan çalışır.

## Sonuçların yeniden üretilmesi

### Rapordaki tablolar (yalnızca analiz, birkaç dakika)

Depo kök klasöründen:

```
python kod/analiz/analizler.py
```

Çıktılar `sonuclar/tablolar/` klasörüne yazılır ve rapordaki tablolarla birebir aynıdır:

| Dosya | Rapordaki karşılığı |
| --- | --- |
| `T4_1_skalerlestirme_ozeti.csv` | Tablo 4.1–4.3 |
| `T4_4_igd_plus.csv` | Tablo 4.4 |
| `T4_5_genisletilmis_cephe.csv` | Tablo 4.5 |
| `T4_6_10_metasezgisel.csv`, `T4_6_10_kosu_bazinda_1HV.csv` | Tablo 4.6–4.10 |
| `T4_11_13_duyarlilik.csv` | Tablo 4.11–4.13 |
| `T4_14_gurobi_30.csv` | Tablo 4.14 |
| `EkC_temsilci_cozumler.csv` | Ek C, Tablo C.1 |
| `EkC_tam_pareto_cepheleri.csv` | Tüm testlerin genişletilmiş Pareto cepheleri (her çözümü bulan yöntemlerle) |

Performans göstergeleri: Test 1–8'de skalerleştirme yöntemlerinin birleşik cephesine göre IGD+; Test 1–24'te üç metasezgiselin tüm koşularının birleşik cephesine göre 1−HV (ideal–nadir normalizasyonu, referans noktası 1,1). İstatistiksel karşılaştırma: Wilcoxon sıra toplamı testi (Mann–Whitney U, iki yönlü, α = 0,05) ve Vargha–Delaney A12.

### Metasezgisel deneyler

`veri/test_problemleri_metasezgisel/` klasörünün içeriğini `kod/metasezgisel/Test_Problems/` klasörüne kopyalayın (kodlar `Test_Problems` klasörünü kendi klasörlerinde, bir üst klasörde veya çalışma dizininde arar) ve `kod/metasezgisel/` klasöründen çalıştırın. Her test için 30 bağımsız koşu (seed 1–30), koşu başına 300 saniye, aynı anda en fazla 4 koşu.

```
# CBPS, 10 çalışan (Test 1–8) — parametreler: konfigurasyonlar/cbps_10.json
python run_cbps.py --tests 1-8 --seeds 1-30 --jobs 4 --time_cap 300 -- --outer 72 --inner 127 --no_improve 70 --inner_no_improve 74 --top_n 55 --archive_limit 62 --beam_width 50 --force_rand 0.6920267045035801 --perturb_min 3 --perturb_max 8 --max_extra_cars 2 --consec_w 0.6077105455601086 --weight_sweep 1 --dirichlet_alpha 0.4639416038889088

# CBPS, 30 ve 50 çalışan (Test 9–24) — parametreler: konfigurasyonlar/cbps_30_50.json
python run_cbps.py --tests 9-24 --seeds 1-30 --jobs 4 --time_cap 300 -- --outer 360 --inner 200 --no_improve 70 --inner_no_improve 88 --top_n 70 --archive_limit 125 --beam_width 30 --force_rand 0.3220895382889187 --perturb_min 5 --perturb_max 10 --max_extra_cars_big 2 --consec_w 1.1743362762714407 --weight_sweep 1 --max_combos 100 --dirichlet_alpha 0.5722337598415055

# Temel NSGA-II (10 çalışan; 30/50 çalışan için konfigurasyonlar/nsga2_30_50.json)
python run_cbps.py --script nsgaii_v2.py --out results_nsga_basic --tests 1-8 --seeds 1-30 --jobs 4 --time_cap 300 -- --eval_budget 50000 --pop_size 400 --cxpb 0.6205486619239222 --mutpb 0.41054951980531196 --day_swap_prob 0.33300157907785266

# Güçlendirilmiş NSGA-II (NSGA-II+): aynı parametreler + rota optimizasyonu, yerel arama, dış arşiv; yalnızca süre sınırı
python run_cbps.py --script nsgaii_v2.py --out results_nsga_enh --tests 1-8 --seeds 1-30 --jobs 4 --time_cap 300 -- --eval_budget 1000000000 --pop_size 400 --cxpb 0.6205486619239222 --mutpb 0.41054951980531196 --day_swap_prob 0.33300157907785266 --enhanced 1
```

Deneyler, aynı özellikteki bilgisayarlarda ([işlemci, bellek]) Windows ve Python 3.10 ile yürütülmüştür. Çalışma süreleri donanıma bağlı olduğundan farklı bilgisayarlarda değişebilir; stokastik sonuçlar aynı seed ile aynı donanım ve kütüphane sürümlerinde tekrarlanır.

### Skalerleştirme deneyleri (Gurobi)

`kod/skalerlestirme/` klasöründeki kodlar, aynı klasörde `Car_Owner/`, `Schedule/`, `Distance_Matrix/`, `normalize_obj_weight.csv` ve `ANP/uyum_matrisi_10x10.csv` (30 çalışan için `uyum_matrisi_30x30.csv`) bekler; bunları `veri/` klasöründen kopyalayın.

```
python Weighted_yeni_v4.py --tests 1-8                       # ağırlıklandırılmış toplam, 10 ağırlık bileşimi
python epsilon_augmecon_v4.py --tests 1-8 --grid 10          # ε-kısıt (AUGMECON2, sözlükbilimsel)
python benson_v4.py --tests 1-8                              # Benson (payoff tabanlı referans noktaları)
python WChebyshev_10_v4.py --tests 1-8                       # artırılmış ağırlıklı Chebyshev, ρ = 0,001
python pascoletti_serafini_v4.py --tests 1-8                 # artırılmış Pascoletti–Serafini, ρ = 0,001
python Weighted_yeni_v4.py --tests 9-16 --time_limit 3600    # 30 çalışan, alt problem başına 1 saat
```

Alt problem başına süre sınırı 14.400 s'dir (4 saat; ε-kısıtta sözlükbilimsel aşama başına, `--time_limit 14400`). Başlangıçta 24 saatlik sınırla çözülüp 4 saati aşan alt problemlerden referans cepheye katkı veren 15'i 4 saatlik sınırla yeniden çözülmüş ve `sonuclar/skalerlestirme/` altındaki özet dosyalarına işlenmiştir; yeniden çözüm çıktıları `sonuclar/skalerlestirme/yeniden_cozum_4sa/` klasöründedir. Seçili alt problemler `--only` argümanıyla çözülebilir. Referans cepheye girmeyen 10 alt problem (Pascoletti–Serafini Test 6'da 5, Chebyshev Test 8'de 5) 24 saatlik çözümleriyle yer almaktadır. Payoff tablosu ve Chebyshev ideal noktası gibi hazırlık problemlerinde süre sınırı 24 saattir. ε-kısıt ve Pascoletti–Serafini kodları `--k_slices` ve `--part` ile bilgisayarlara bölünebilir ve kaldığı yerden devam eder. ε-kısıt ve Benson aynı sözlükbilimsel payoff tablosunu kullandığından tablo bir kez hesaplanıp paylaşılmıştır (`--payoff_file`).

## Uyum verisi

Uyum verisi, 112 anket gönderiminden tekrar eden gönderimler ve bilgi taşımayan yanıt ayıklandıktan sonra AHP tutarlılık denetiminden geçen 30 katılımcıdan elde edilmiştir (CR ≤ 0,10 aynen; 0,10 < CR ≤ 0,30 düzeltilerek; CR > 0,30 dışlanarak). Kişiye özgü AHP öncelikleri, uzman tabanlı DEMATEL ağındaki bağımlılıklar tek adımlı iç bağımlılık dönüşümüyle yansıtılarak güncellenmiştir (rapor Bölüm 3.2.5). 50 çalışanlı set, 30 profilin profil düzeyinde yeniden örneklenmesiyle (sabit tohum) oluşturulmuştur (rapor Bölüm 3.3.2).

**Kişisel verilerin korunması:** Ham anket yanıtları (demografik bilgiler ve zaman damgaları) paylaşılmamaktadır. Depoda yalnızca türetilmiş ve kimliksizleştirilmiş veriler bulunur: uyum matrisleri, kriter ağırlıkları, tutarlılık sonuçları ve kriter bazlı yönlü puanlar. `kod/uyum/` klasöründeki kodlar, ham yanıt dosyası yolunu argüman olarak alır.

## Atıf

> [Proje yürütücüsü ve araştırmacılar]. 2026. *[Proje başlığı]*. TÜBİTAK 1002 Proje Sonuç Raporu, Proje No: 125M297.

## Lisans

[Lisans türü belirtilecek: örneğin kod için MIT, veri için CC BY 4.0.]
