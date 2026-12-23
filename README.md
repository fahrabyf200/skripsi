# Analytica — Automated Tabular Analytical Engine (Progres Skripsi)

Sistem otomatisasi pengolahan data tabular multi-sumber dan *Analytical Engine* deterministik berbasis Python (studi kasus: **Harga Sembako Indonesia + Faktor Eksternal Cuaca Harian**).

Seluruh perhitungan statistik, korelasi, analisis tren, deteksi anomali, dan *forecasting* dilakukan secara deterministik menggunakan Python (`pandas`, `numpy`, `scipy`, `statsmodels`) untuk menghasilkan bukti analitik terstruktur (`analytical_evidence.json`) sebelum nantinya disusun menjadi narasi laporan oleh LLM.

---

## Progres Saat Ini

- [x] **Masalah 1 — Pengelolaan & Integrasi Data (`src/data/cleaning_process/`)**
  1. `ingestion.py` — Validasi file masuk (`.csv`/`.xlsx`, ukuran maks 50 MB, tidak kosong) & pembacaan `DataFrame`.
  2. `profiler.py` — Deteksi peran kolom otomatis (*datetime, numeric, categorical, identifier, free_text*) tanpa *hardcode*.
  3. `quality.py` — Pemeriksaan *missing values*, duplikat, *date gaps*, kewajaran angka, dan spasi kategori.
  4. `preprocessor.py` — Standarisasi tanggal (`YYYY-MM-DD`), pembersihan teks/duplikat, dan pemisahan kolom non-analitik (`commodity_record_id`, `cot_food_inflation_rationale`).
  5. `integrator.py` — Deteksi kunci konteks otomatis (`tanggal` + `provinsi`), agregasi data cuaca dari level kota ke `provinsi × tanggal`, dan `LEFT JOIN` ke data sembako.
  6. `verifier.py` — 4 pemeriksaan verifikasi akhir (`PASS/FAIL`) dan penyimpanan output resmi ke `outputs/dataset_ready.csv` & `outputs/data_verification_report.json`.

- [x] **Masalah 2 — Analytical Engine Deterministik (`src/analytics/`)**
  1. `method_selector.py` — Pemilihan metode analisis secara otomatis berdasarkan karakteristik dataset (FR-10).
  2. `descriptive.py` — Statistik deskriptif numerik, ringkasan harga & volatilitas (`CV%`) per komoditas, serta frekuensi kategori.
  3. `correlation.py` — Uji korelasi Pearson & Spearman (`p-value < 0.05`) antara harga sembako dengan faktor internal maupun faktor eksternal cuaca (`weather_*`).
  4. `trend_anomaly.py` — Analisis tren linear (`scipy.stats.linregress`) dan deteksi anomali per komoditas (IQR + Z-Score, lengkap dengan *fallback* otomatis Z-Score untuk komoditas ber-HET dengan `IQR = 0`).
  5. `forecasting.py` — *Forecasting* harga mingguan 4 minggu ke depan per komoditas (*Holt Damped Exponential Smoothing*, `statsmodels`) lengkap dengan evaluasi *backtesting* (MAE & MAPE).
  6. `evidence_builder.py` — Pengemasan seluruh bukti analitik ke `outputs/analytical_evidence.json` (FR-12).

- [ ] **Tahap Berikutnya** — Visualisasi data, *Orchestration Pipeline*, dan *LLM Narrative Generation + Validation* (HTML/PDF Report).

---

## Struktur Proyek

```text
sistem/
├── run_step1_data.py              # Menjalankan seluruh Masalah 1 (Step 1–6)
├── run_step2_analytics.py         # Menjalankan seluruh Masalah 2 (Step 1–5)
├── requirements.txt               # Daftar library Python
├── outputs/                       # Output otomatis (dataset_ready.csv, JSON laporan)
└── src/
    ├── data/
    │   ├── source/                # Tempat menaruh dataset mentah (.csv, di-ignore Git)
    │   └── cleaning_process/      # Modul Masalah 1 (Step 1–6)
    └── analytics/                 # Modul Masalah 2 (Step 1–5)
```

---

## Cara Menjalankan

### 1. Persiapan Environment (`.venv`)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Siapkan Dataset Uji
Letakkan 2 file dataset CSV berikut ke dalam folder `src/data/source/` *(tidak ikut di-push ke GitHub karena ukuran file besar)*:
- `src/data/source/indonesia_harga_sembako_inflasi_enriched.csv`
- `src/data/source/idn_weather_daily.csv`

### 3. Jalankan Pipeline Masalah 1 (Data Processing)
```bash
python run_step1_data.py
```
Output yang dihasilkan:
- `outputs/dataset_ready.csv` (`10.000` baris × `34` kolom)
- `outputs/data_verification_report.json` (status **`PASS`**, *match rate* cuaca **`93,06%`** pada 29 provinsi)

### 4. Jalankan Pipeline Masalah 2 (Analytical Engine)
```bash
python run_step2_analytics.py
```
Output yang dihasilkan:
- `outputs/analytical_evidence.json` (ringkasan 12 komoditas, korelasi internal & cuaca, tren, `158` anomali terdeteksi, serta *forecasting* 4 minggu ke depan dengan rata-rata *backtest* MAPE **`3,51%`**).
