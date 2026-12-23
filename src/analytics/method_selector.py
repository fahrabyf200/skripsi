"""
Step 1 Masalah 2 — Automatic Analysis Selection (FR-10).

Modul ini bertugas memeriksa struktur dataset bersih (outputs/dataset_ready.csv)
dan menentukan secara otomatis:
1. Kolom tanggal utama (date_col).
2. Kolom metrik/target numerik utama (primary_metric, mis. harga eceran).
3. Kolom pengelompokan entitas (group_col, mis. nama komoditas).
4. Daftar metode analisis yang layak dijalankan beserta alasannya:
   - descriptive_statistics (statistik deskriptif)
   - categorical_frequency  (frekuensi kategori)
   - correlation_analysis   (korelasi antar variabel, termasuk faktor cuaca)
   - trend_analysis         (analisis tren berbasis waktu per komoditas)
   - anomaly_detection      (deteksi anomali harga)
   - forecasting            (prediksi harga beberapa periode ke depan)
"""

# Ambil alat 'Any' dari modul bawaan Python 'typing' (petunjuk tipe data beragam)
from typing import Any

# pandas (dari .venv): library untuk memeriksa isi kolom & jumlah titik waktu
import pandas as pd

# Menggunakan ulang fungsi profile_dataset dari Masalah 1 agar tidak duplikasi logika
from src.data.cleaning_process.profiler import profile_dataset

# Kata kunci prioritas untuk mendeteksi kolom metrik utama secara otomatis
PRIMARY_METRIC_KEYWORDS: tuple[str, ...] = (
    "retail_price",
    "price",
    "harga",
    "sales",
    "revenue",
    "amount",
    "value",
)

# Kata kunci yang dihindari saat memilih metrik utama (karena sifatnya turunan/pembanding)
AVOID_METRIC_KEYWORDS: tuple[str, ...] = (
    "previous",
    "baseline",
    "spread",
    "pct",
    "share",
    "cost",
    "weather_",
)

# Kata kunci prioritas untuk mendeteksi kolom pengelompokan (mis. komoditas/produk)
GROUP_COL_KEYWORDS: tuple[str, ...] = (
    "commodity_name",
    "commodity",
    "komoditas",
    "product",
    "produk",
    "item",
)


def _select_primary_metric(numeric_cols: list[str]) -> str | None:
    """Memilih 1 kolom numerik utama sebagai target analisis (mis. harga eceran)."""
    if not numeric_cols:
        return None

    # Prioritas 1: cocok dengan kata kunci utama dan bukan kolom turunan/pembanding
    for keyword in PRIMARY_METRIC_KEYWORDS:
        for col in numeric_cols:
            lower = col.lower()
            if keyword in lower and not any(bad in lower for bad in AVOID_METRIC_KEYWORDS):
                return col

    # Fallback: ambil kolom numerik pertama jika tidak ada kata kunci yang cocok
    return numeric_cols[0]


def _select_group_column(df: pd.DataFrame, categorical_cols: list[str]) -> str | None:
    """Memilih kolom kategori untuk pengelompokan tren & forecasting (mis. komoditas)."""
    if not categorical_cols:
        return None

    # Prioritas 1: cocok dengan kata kunci komoditas/produk dan jumlah unik wajar (2..50)
    for keyword in GROUP_COL_KEYWORDS:
        for col in categorical_cols:
            if keyword in col.lower():
                nunique = int(df[col].nunique(dropna=True))
                if 2 <= nunique <= 50:
                    return col

    # Fallback: ambil kolom kategori pertama dengan jumlah kategori wajar (2..20)
    for col in categorical_cols:
        nunique = int(df[col].nunique(dropna=True))
        if 2 <= nunique <= 20:
            return col

    return None


def select_analysis_methods(
    df: pd.DataFrame,
    min_trend_points: int = 14,
    min_forecast_points: int = 30,
) -> dict[str, Any]:
    """
    Menganalisis karakteristik dataset bersih dan menyusun rencana metode analisis
    yang layak dijalankan secara otomatis (FR-10).

    Parameter:
        df                  : DataFrame bersih hasil Masalah 1 (dataset_ready.csv).
        min_trend_points    : Jumlah minimal titik tanggal unik untuk Trend Analysis.
        min_forecast_points : Jumlah minimal titik tanggal unik untuk Forecasting.

    Mengembalikan:
        Dictionary rencana analisis (kolom kunci, daftar metode aktif, dan alasannya).
    """
    # Jalankan profiling pada tabel terintegrasi (34 kolom)
    profile = profile_dataset(df)
    roles = profile["role_summary"]

    date_cols: list[str] = roles.get("datetime", [])
    numeric_cols: list[str] = roles.get("numeric", [])
    categorical_cols: list[str] = roles.get("categorical", [])

    # Pilih kolom-kolom kunci secara otomatis
    date_col = date_cols[0] if date_cols else None
    primary_metric = _select_primary_metric(numeric_cols)
    group_col = _select_group_column(df, categorical_cols)

    # Hitung jumlah titik tanggal unik jika ada kolom datetime
    unique_dates = 0
    if date_col is not None and date_col in profile["date_ranges"]:
        unique_dates = int(profile["date_ranges"][date_col]["unique_dates"])

    # Pisahkan daftar kolom cuaca eksternal (berawalan 'weather_') jika ada
    external_weather_cols = [c for c in numeric_cols if c.startswith("weather_")]

    # ------------------------------------------------------------------
    # Evaluasi kelayakan setiap metode analisis secara deterministik
    # ------------------------------------------------------------------
    methods: dict[str, dict[str, Any]] = {}

    # 1. Statistik Deskriptif
    has_numeric = len(numeric_cols) >= 1
    methods["descriptive_statistics"] = {
        "enabled": has_numeric,
        "reason": (
            f"Tersedia {len(numeric_cols)} kolom numerik untuk perhitungan statistik deskriptif."
            if has_numeric
            else "Tidak ditemukan kolom numerik."
        ),
    }

    # 2. Frekuensi Kategori
    has_categorical = len(categorical_cols) >= 1
    methods["categorical_frequency"] = {
        "enabled": has_categorical,
        "reason": (
            f"Tersedia {len(categorical_cols)} kolom kategorikal untuk analisis frekuensi."
            if has_categorical
            else "Tidak ditemukan kolom kategorikal."
        ),
    }

    # 3. Analisis Korelasi
    can_correlate = len(numeric_cols) >= 2
    methods["correlation_analysis"] = {
        "enabled": can_correlate,
        "reason": (
            f"Tersedia {len(numeric_cols)} kolom numerik "
            f"(termasuk {len(external_weather_cols)} kolom cuaca eksternal) untuk uji korelasi."
            if can_correlate
            else "Dibutuhkan minimal 2 kolom numerik untuk menghitung korelasi."
        ),
    }

    # 4. Trend Analysis
    can_trend = (
        date_col is not None
        and primary_metric is not None
        and unique_dates >= min_trend_points
    )
    methods["trend_analysis"] = {
        "enabled": can_trend,
        "reason": (
            f"Kolom tanggal '{date_col}' memiliki {unique_dates} titik waktu (>= {min_trend_points}) "
            f"untuk analisis tren '{primary_metric}'"
            + (f" per '{group_col}'." if group_col else ".")
            if can_trend
            else f"Belum memenuhi syarat minimal {min_trend_points} titik tanggal unik."
        ),
    }

    # 5. Anomaly Detection
    can_anomaly = primary_metric is not None and len(df) >= 20
    methods["anomaly_detection"] = {
        "enabled": can_anomaly,
        "reason": (
            f"Kolom '{primary_metric}' memiliki {len(df)} baris (>= 20) untuk deteksi anomali IQR & Z-Score"
            + (f" per '{group_col}'." if group_col else ".")
            if can_anomaly
            else "Data numerik kurang dari 20 baris untuk deteksi anomali."
        ),
    }

    # 6. Forecasting
    can_forecast = (
        date_col is not None
        and primary_metric is not None
        and unique_dates >= min_forecast_points
    )
    methods["forecasting"] = {
        "enabled": can_forecast,
        "reason": (
            f"Kolom tanggal '{date_col}' memiliki {unique_dates} titik waktu (>= {min_forecast_points}) "
            f"untuk forecasting '{primary_metric}'"
            + (f" per '{group_col}'." if group_col else ".")
            if can_forecast
            else f"Belum memenuhi syarat minimal {min_forecast_points} titik tanggal unik untuk forecasting."
        ),
    }

    enabled_methods = [name for name, cfg in methods.items() if cfg["enabled"]]

    return {
        "dataset_shape": {
            "rows": int(len(df)),
            "columns": int(len(df.columns)),
        },
        "selected_keys": {
            "date_col": date_col,
            "primary_metric": primary_metric,
            "group_col": group_col,
            "unique_dates": unique_dates,
            "numeric_columns_count": len(numeric_cols),
            "categorical_columns_count": len(categorical_cols),
            "external_weather_columns_count": len(external_weather_cols),
        },
        "enabled_methods": enabled_methods,
        "methods": methods,
        "profile": profile,
    }
