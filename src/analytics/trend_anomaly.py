"""
Step 3b Masalah 2 — Trend Analysis & Anomaly Detection per Komoditas (FR-11).

Modul ini berisi 2 analisis deret waktu & sebaran deterministik (Python + SciPy):
1. Trend Analysis (compute_trend_analysis):
   - Mengelompokkan rata-rata harga harian per komoditas.
   - Menghitung garis tren linear (slope per hari, R-squared, p-value) dengan
     scipy.stats.linregress untuk menentukan arah tren: upward / downward / stable.
   - Membandingkan rata-rata 30 hari awal vs 30 hari akhir (% perubahan),
     serta mencatat tanggal harga tertinggi (peak) dan terendah (lowest).

2. Anomaly Detection (detect_anomalies):
   - Mendeteksi harga tidak wajar per komoditas menggunakan 2 metode statistik:
     a. IQR (Interquartile Range): nilai di luar [Q1 - 1.5*IQR, Q3 + 1.5*IQR].
     b. Z-Score: nilai dengan jarak |z| > 2.5 standar deviasi dari rata-rata.
   - Menyimpan contoh kejadian lonjakan/penurunan paling ekstrem (tanggal, provinsi, harga).
"""

# Ambil alat 'Any' dari modul bawaan Python 'typing' (petunjuk tipe data beragam)
from typing import Any

# numpy (dari .venv): library untuk perhitungan angka (Z-score & array numerik)
import numpy as np

# pandas (dari .venv): library untuk agregasi harian per komoditas & kuartil (IQR)
import pandas as pd

# Ambil 'linregress' dari library 'scipy.stats' (dari .venv) untuk garis tren linear
from scipy.stats import linregress


def compute_trend_analysis(
    df: pd.DataFrame,
    plan: dict[str, Any],
    min_points: int = 14,
) -> dict[str, Any]:
    """
    Menghitung tren pergerakan harga harian dari waktu ke waktu untuk setiap komoditas.

    Parameter:
        df         : DataFrame bersih terintegrasi (dataset_ready.csv).
        plan       : Dictionary rencana analisis hasil Step 1 (method_selector).
        min_points : Minimal jumlah titik tanggal unik per komoditas agar tren dihitung.

    Mengembalikan:
        Dictionary hasil tren per komoditas + ringkasan arah tren keseluruhan.
    """
    date_col: str | None = plan["selected_keys"].get("date_col")
    metric_col: str | None = plan["selected_keys"].get("primary_metric")
    group_col: str | None = plan["selected_keys"].get("group_col")

    if not date_col or not metric_col:
        return {"error": "Kolom tanggal atau metrik utama tidak tersedia."}

    work_df = df.copy()
    work_df[date_col] = pd.to_datetime(work_df[date_col], errors="coerce")
    work_df[metric_col] = pd.to_numeric(work_df[metric_col], errors="coerce")
    work_df = work_df.dropna(subset=[date_col, metric_col])

    # Jika ada group_col (commodity_name), hitung per komoditas; jika tidak, 1 grup 'overall'
    if group_col and group_col in work_df.columns:
        groups = work_df.groupby(group_col, dropna=True)
    else:
        groups = [("overall", work_df)]

    trends_by_group: dict[str, dict[str, Any]] = {}
    direction_counts = {"upward": 0, "downward": 0, "stable": 0}

    for group_name, sub_df in groups:
        # Hitung rata-rata harga harian untuk komoditas ini lalu urutkan berdasarkan tanggal
        daily = (
            sub_df.groupby(date_col)[metric_col]
            .mean()
            .sort_index()
        )
        if len(daily) < min_points:
            continue

        # Ubah tanggal menjadi jumlah hari sejak tanggal pertama (0, 1, 2, ...)
        day_offsets = (daily.index - daily.index.min()).days.to_numpy(dtype=float)
        values = daily.to_numpy(dtype=float)

        # Hitung regresi linear sederhana (y = slope * x + intercept)
        reg = linregress(day_offsets, values)
        slope_per_day = round(float(reg.slope), 4)
        p_value = round(float(reg.pvalue), 6)
        r_squared = round(float(reg.rvalue ** 2), 4)

        # Bandingkan rata-rata 30 hari awal vs 30 hari akhir periode
        window = min(30, max(len(daily) // 4, 1))
        early_avg = float(daily.iloc[:window].mean())
        late_avg = float(daily.iloc[-window:].mean())
        change_pct = (
            round(((late_avg - early_avg) / early_avg) * 100, 2)
            if early_avg != 0
            else 0.0
        )

        # Tentukan label arah tren secara deterministik berdasarkan signifikansi (p < 0.05)
        if p_value < 0.05 and slope_per_day > 0:
            direction = "upward"
        elif p_value < 0.05 and slope_per_day < 0:
            direction = "downward"
        else:
            direction = "stable"

        direction_counts[direction] += 1

        # Catat tanggal harga harian tertinggi (peak) dan terendah (lowest)
        peak_date = daily.idxmax()
        lowest_date = daily.idxmin()

        trends_by_group[str(group_name)] = {
            "days_observed": int(len(daily)),
            "start_date": daily.index.min().strftime("%Y-%m-%d"),
            "end_date": daily.index.max().strftime("%Y-%m-%d"),
            "early_period_avg": round(early_avg, 2),
            "late_period_avg": round(late_avg, 2),
            "period_change_pct": change_pct,
            "slope_per_day": slope_per_day,
            "r_squared": r_squared,
            "p_value": p_value,
            "direction": direction,
            "peak": {
                "date": peak_date.strftime("%Y-%m-%d"),
                "daily_avg_price": round(float(daily.max()), 2),
            },
            "lowest": {
                "date": lowest_date.strftime("%Y-%m-%d"),
                "daily_avg_price": round(float(daily.min()), 2),
            },
        }

    return {
        "date_col": date_col,
        "metric_col": metric_col,
        "group_col": group_col,
        "summary_direction_counts": direction_counts,
        "trends_by_group": trends_by_group,
    }


def detect_anomalies(
    df: pd.DataFrame,
    plan: dict[str, Any],
    iqr_multiplier: float = 1.5,
    z_threshold: float = 2.5,
) -> dict[str, Any]:
    """
    Mendeteksi observasi harga anomali per komoditas menggunakan metode IQR & Z-Score.

    Parameter:
        df             : DataFrame bersih terintegrasi (dataset_ready.csv).
        plan           : Dictionary rencana analisis hasil Step 1 (method_selector).
        iqr_multiplier : Pengali IQR standar (default 1.5 sesuai metode Tukey).
        z_threshold    : Batas absolut Z-Score (default 2.5 standar deviasi).

    Mengembalikan:
        Dictionary hasil deteksi anomali per komoditas + ringkasan keseluruhan.
    """
    date_col: str | None = plan["selected_keys"].get("date_col")
    metric_col: str | None = plan["selected_keys"].get("primary_metric")
    group_col: str | None = plan["selected_keys"].get("group_col")

    if not metric_col or metric_col not in df.columns:
        return {"error": "Kolom metrik utama tidak tersedia."}

    work_df = df.copy()
    work_df[metric_col] = pd.to_numeric(work_df[metric_col], errors="coerce")
    work_df = work_df.dropna(subset=[metric_col])

    # Cek apakah ada kolom lokasi (mis. province) untuk memperkaya contoh anomali
    loc_col = "province" if "province" in work_df.columns else None

    if group_col and group_col in work_df.columns:
        groups = work_df.groupby(group_col, dropna=True)
    else:
        groups = [("overall", work_df)]

    anomalies_by_group: dict[str, dict[str, Any]] = {}
    total_iqr_anomalies = 0
    total_zscore_anomalies = 0

    for group_name, sub_df in groups:
        vals = sub_df[metric_col]
        if len(vals) < 10:
            continue

        # --------------------------------------------------------------
        # Metode 1: Z-Score (|z| > z_threshold)
        # --------------------------------------------------------------
        mean_val = float(vals.mean())
        std_val = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        if std_val > 0:
            z_scores = (vals - mean_val) / std_val
            z_mask = np.abs(z_scores) > z_threshold
        else:
            z_scores = pd.Series(0.0, index=vals.index)
            z_mask = pd.Series(False, index=vals.index)

        # --------------------------------------------------------------
        # Metode 2: IQR (Interquartile Range) dengan penanganan khusus jika IQR == 0
        # (Misalnya pada komoditas ber-HET seperti Beras Medium / Minyakita di mana Q1 == Q3)
        # --------------------------------------------------------------
        q1 = float(vals.quantile(0.25))
        q3 = float(vals.quantile(0.75))
        iqr = q3 - q1

        if iqr > 0:
            method_used = "iqr"
            lower_bound = q1 - iqr_multiplier * iqr
            upper_bound = q3 + iqr_multiplier * iqr
            high_mask = vals > upper_bound
            low_mask = vals < lower_bound
            primary_mask = high_mask | low_mask
        else:
            # Jika IQR = 0, batas IQR tidak valid sehingga otomatis fallback ke Z-Score
            method_used = "zscore_fallback_zero_iqr"
            lower_bound = mean_val - z_threshold * std_val
            upper_bound = mean_val + z_threshold * std_val
            high_mask = vals > upper_bound
            low_mask = vals < lower_bound
            primary_mask = z_mask

        primary_count = int(primary_mask.sum())
        z_count = int(z_mask.sum())
        total_iqr_anomalies += primary_count
        total_zscore_anomalies += z_count

        # Ambil Top 3 contoh anomali paling ekstrem (berdasarkan |z_score| terbesar)
        combined_df = sub_df.loc[primary_mask | z_mask].copy()
        top_examples: list[dict[str, Any]] = []
        if not combined_df.empty:
            combined_df["_z_score"] = z_scores.loc[combined_df.index]
            combined_df["_abs_z"] = combined_df["_z_score"].abs()
            combined_df = combined_df.sort_values("_abs_z", ascending=False).head(3)

            for _, row in combined_df.iterrows():
                price_val = float(row[metric_col])
                example: dict[str, Any] = {
                    "price": round(price_val, 2),
                    "z_score": round(float(row["_z_score"]), 2),
                    "anomaly_type": "high_spike" if price_val > mean_val else "low_drop",
                }
                if date_col and date_col in row:
                    example["date"] = str(row[date_col])[:10]
                if loc_col and loc_col in row:
                    example["province"] = str(row[loc_col])
                top_examples.append(example)

        anomalies_by_group[str(group_name)] = {
            "total_records": int(len(vals)),
            "method_used": method_used,
            "normal_bounds": {
                "lower": round(lower_bound, 2),
                "upper": round(upper_bound, 2),
            },
            "anomaly_count": primary_count,
            "high_spike_count": int(high_mask.sum()),
            "low_drop_count": int(low_mask.sum()),
            "anomaly_pct": round((primary_count / len(vals)) * 100, 2),
            "zscore_anomaly_count": z_count,
            "top_extreme_examples": top_examples,
        }

    # Urutkan dari komoditas dengan jumlah anomali terbanyak
    sorted_anomalies = dict(
        sorted(
            anomalies_by_group.items(),
            key=lambda item: item[1]["anomaly_count"],
            reverse=True,
        )
    )
    most_anomalous = next(iter(sorted_anomalies.keys()), None)

    return {
        "metric_col": metric_col,
        "group_col": group_col,
        "parameters": {
            "iqr_multiplier": iqr_multiplier,
            "z_threshold": z_threshold,
        },
        "total_anomalies": total_iqr_anomalies,
        "total_zscore_anomalies": total_zscore_anomalies,
        "most_anomalous_group": most_anomalous,
        "anomalies_by_group": sorted_anomalies,
    }
