"""
Step 3a Masalah 2 — Analisis Korelasi Antar Variabel (FR-11 & Arahan Pak Yoga).

Modul ini bertugas mengukur hubungan statistik antara metrik utama (harga)
dengan faktor internal sembako maupun faktor eksternal cuaca (weather_*):
1. Menghitung koefisien korelasi Pearson (hubungan linear) dan Spearman
   (hubungan monotonik/ranking) lengkap dengan p-value menggunakan scipy.stats.
2. Mengklasifikasikan kekuatan korelasi secara deterministik:
   strong (|r| >= 0.7), moderate (0.4..0.7), weak (0.2..0.4), negligible (< 0.2).
3. Memisahkan hasil korelasi terhadap faktor internal vs faktor eksternal cuaca.
4. Menemukan Top N pasangan variabel dengan korelasi terkuat di seluruh dataset.
"""

# Ambil alat 'Any' dari modul bawaan Python 'typing' (petunjuk tipe data beragam)
from typing import Any

# pandas (dari .venv): library untuk menyeleksi pasangan kolom numerik bebas NaN
import pandas as pd

# Ambil 'pearsonr' dan 'spearmanr' dari library 'scipy.stats' (dari .venv)
from scipy.stats import pearsonr, spearmanr


def _classify_strength(r_value: float) -> str:
    """Mengklasifikasikan kekuatan korelasi berdasarkan nilai absolut |r|."""
    abs_r = abs(r_value)
    if abs_r >= 0.7:
        return "strong"
    if abs_r >= 0.4:
        return "moderate"
    if abs_r >= 0.2:
        return "weak"
    return "negligible"


def _compute_pair_correlation(
    df: pd.DataFrame,
    col_x: str,
    col_y: str,
    min_samples: int = 30,
) -> dict[str, Any] | None:
    """Menghitung korelasi Pearson & Spearman untuk satu pasangan kolom numerik."""
    pair_df = df[[col_x, col_y]].apply(pd.to_numeric, errors="coerce").dropna()
    sample_size = int(len(pair_df))
    if sample_size < min_samples:
        return None

    x_vals = pair_df[col_x]
    y_vals = pair_df[col_y]

    # Hindari error jika salah satu kolom bernilai konstan (standar deviasi = 0)
    if x_vals.nunique() < 2 or y_vals.nunique() < 2:
        return None

    p_r, p_pval = pearsonr(x_vals, y_vals)
    s_r, s_pval = spearmanr(x_vals, y_vals)

    pearson_r = round(float(p_r), 4)
    pearson_p = round(float(p_pval), 6)
    spearman_r = round(float(s_r), 4)
    spearman_p = round(float(s_pval), 6)

    return {
        "feature": col_y,
        "sample_size": sample_size,
        "pearson_r": pearson_r,
        "pearson_p_value": pearson_p,
        "spearman_r": spearman_r,
        "spearman_p_value": spearman_p,
        "direction": "positive" if pearson_r >= 0 else "negative",
        "strength": _classify_strength(pearson_r),
        "is_statistically_significant": bool(pearson_p < 0.05),
    }


def compute_correlations(
    df: pd.DataFrame,
    plan: dict[str, Any],
    top_pairs: int = 5,
) -> dict[str, Any]:
    """
    Menghitung korelasi antara metrik utama dengan faktor internal & faktor cuaca,
    serta mencari pasangan korelasi terkuat di seluruh dataset.

    Parameter:
        df        : DataFrame bersih terintegrasi (dataset_ready.csv).
        plan      : Dictionary rencana analisis hasil Step 1 (method_selector).
        top_pairs : Jumlah pasangan variabel terkuat keseluruhan yang disimpan.

    Mengembalikan:
        Dictionary hasil korelasi terstruktur siap masuk ke Analytical Evidence.
    """
    numeric_cols: list[str] = [
        c
        for c in plan["profile"]["role_summary"].get("numeric", [])
        if c in df.columns
    ]
    primary_metric: str | None = plan["selected_keys"].get("primary_metric")

    internal_vs_target: list[dict[str, Any]] = []
    external_weather_vs_target: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # 1. Korelasi setiap variabel numerik terhadap Metrik Utama (harga)
    # ------------------------------------------------------------------
    if primary_metric is not None and primary_metric in numeric_cols:
        for col in numeric_cols:
            if col == primary_metric:
                continue

            result = _compute_pair_correlation(df, primary_metric, col)
            if result is None:
                continue

            if col.startswith("weather_"):
                external_weather_vs_target.append(result)
            else:
                internal_vs_target.append(result)

    # Urutkan dari korelasi terkuat (|pearson_r| terbesar) ke terlemah
    internal_vs_target.sort(key=lambda item: abs(item["pearson_r"]), reverse=True)
    external_weather_vs_target.sort(
        key=lambda item: abs(item["pearson_r"]), reverse=True
    )

    # ------------------------------------------------------------------
    # 2. Cari Top N pasangan korelasi terkuat di seluruh kolom numerik
    #    (mengecualikan pasangan sesama weather_* agar fokus ke variabel bisnis)
    # ------------------------------------------------------------------
    all_pairs: list[dict[str, Any]] = []
    for i in range(len(numeric_cols)):
        for j in range(i + 1, len(numeric_cols)):
            col_a = numeric_cols[i]
            col_b = numeric_cols[j]
            if col_a.startswith("weather_") and col_b.startswith("weather_"):
                continue

            pair_res = _compute_pair_correlation(df, col_a, col_b)
            if pair_res is None:
                continue

            all_pairs.append(
                {
                    "var_1": col_a,
                    "var_2": col_b,
                    "pearson_r": pair_res["pearson_r"],
                    "pearson_p_value": pair_res["pearson_p_value"],
                    "strength": pair_res["strength"],
                    "direction": pair_res["direction"],
                }
            )

    all_pairs.sort(key=lambda item: abs(item["pearson_r"]), reverse=True)

    return {
        "target_metric": primary_metric,
        "internal_factors_vs_target": internal_vs_target,
        "external_weather_vs_target": external_weather_vs_target,
        "top_overall_pairs": all_pairs[:top_pairs],
    }
