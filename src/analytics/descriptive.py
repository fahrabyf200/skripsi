
"""
Step 2 Masalah 2 — Statistik Deskriptif & Frekuensi Kategori (FR-11).

Modul ini bertugas menghitung ringkasan statistik deterministik (murni Python/Pandas):
1. Statistik deskriptif seluruh kolom numerik (count, mean, median, std, min, Q1, Q3, max, IQR).
2. Ringkasan statistik metrik utama (harga) per komoditas, lengkap dengan
   Coefficient of Variation (cv_pct) untuk mengukur tingkat fluktuasi harga.
3. Distribusi frekuensi seluruh kolom kategorikal (jumlah kategori unik & Top N terbanyak).
"""

# Ambil alat 'Any' dari modul bawaan Python 'typing' (petunjuk tipe data beragam)
from typing import Any

# pandas (dari .venv): library untuk perhitungan statistik deskriptif & frekuensi kategori
import pandas as pd


def compute_descriptive_stats(
    df: pd.DataFrame,
    plan: dict[str, Any],
) -> dict[str, Any]:
    """
    Menghitung statistik deskriptif untuk seluruh kolom numerik serta ringkasan
    metrik utama yang dikelompokkan per kategori utama (mis. per komoditas).

    Parameter:
        df   : DataFrame bersih hasil Masalah 1 (dataset_ready.csv).
        plan : Dictionary rencana analisis hasil Step 1 (method_selector).

    Mengembalikan:
        Dictionary berisi statistik keseluruhan ('overall_numeric') dan
        ringkasan per kelompok ('by_group').
    """
    numeric_cols: list[str] = plan["profile"]["role_summary"].get("numeric", [])
    primary_metric: str | None = plan["selected_keys"].get("primary_metric")
    group_col: str | None = plan["selected_keys"].get("group_col")

    # ------------------------------------------------------------------
    # 1. Statistik deskriptif untuk setiap kolom numerik (23 kolom)
    # ------------------------------------------------------------------
    overall_numeric: dict[str, dict[str, float | int]] = {}
    for col in numeric_cols:
        if col not in df.columns:
            continue
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        if series.empty:
            continue

        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        overall_numeric[col] = {
            "count": int(series.count()),
            "mean": round(float(series.mean()), 4),
            "median": round(float(series.median()), 4),
            "std": round(float(series.std(ddof=1)), 4) if len(series) > 1 else 0.0,
            "min": round(float(series.min()), 4),
            "q1": round(q1, 4),
            "q3": round(q3, 4),
            "max": round(float(series.max()), 4),
            "iqr": round(q3 - q1, 4),
        }

    # ------------------------------------------------------------------
    # 2. Statistik metrik utama per komoditas (mis. harga per commodity_name)
    # ------------------------------------------------------------------
    by_group: dict[str, Any] = {
        "group_col": group_col,
        "metric_col": primary_metric,
        "groups": {},
    }

    if (
        primary_metric is not None
        and group_col is not None
        and primary_metric in df.columns
        and group_col in df.columns
    ):
        grouped = df.groupby(group_col, dropna=True)[primary_metric]
        group_results: dict[str, dict[str, float | int]] = {}

        for group_name, series in grouped:
            clean_series = pd.to_numeric(series, errors="coerce").dropna()
            if clean_series.empty:
                continue

            mean_val = float(clean_series.mean())
            std_val = float(clean_series.std(ddof=1)) if len(clean_series) > 1 else 0.0
            # Coefficient of Variation (CV%): mengukur seberapa bergejolak harga dibanding rata-ratanya
            cv_pct = round((std_val / mean_val) * 100, 2) if mean_val != 0 else 0.0

            group_results[str(group_name)] = {
                "count": int(clean_series.count()),
                "mean": round(mean_val, 2),
                "median": round(float(clean_series.median()), 2),
                "std": round(std_val, 2),
                "min": round(float(clean_series.min()), 2),
                "max": round(float(clean_series.max()), 2),
                "cv_pct": cv_pct,
            }

        # Urutkan dari rata-rata tertinggi ke terendah agar mudah dibaca di laporan
        sorted_groups = dict(
            sorted(group_results.items(), key=lambda item: item[1]["mean"], reverse=True)
        )
        by_group["groups"] = sorted_groups

    return {
        "overall_numeric": overall_numeric,
        "by_group": by_group,
    }


def compute_categorical_frequency(
    df: pd.DataFrame,
    plan: dict[str, Any],
    top_n: int = 10,
) -> dict[str, Any]:
    """
    Menghitung distribusi frekuensi untuk seluruh kolom kategorikal (Top N terbanyak).

    Parameter:
        df    : DataFrame bersih hasil Masalah 1 (dataset_ready.csv).
        plan  : Dictionary rencana analisis hasil Step 1 (method_selector).
        top_n : Jumlah nilai terbanyak yang ditampilkan per kolom (default 10).

    Mengembalikan:
        Dictionary distribusi frekuensi per kolom kategorikal.
    """
    categorical_cols: list[str] = plan["profile"]["role_summary"].get("categorical", [])
    total_rows = max(int(len(df)), 1)
    frequencies: dict[str, Any] = {}

    for col in categorical_cols:
        if col not in df.columns:
            continue

        value_counts = df[col].dropna().astype(str).value_counts()
        top_items = [
            {
                "value": str(label),
                "count": int(cnt),
                "pct": round((int(cnt) / total_rows) * 100, 2),
            }
            for label, cnt in value_counts.head(top_n).items()
        ]

        frequencies[col] = {
            "unique_count": int(len(value_counts)),
            "top_values": top_items,
        }

    return frequencies
