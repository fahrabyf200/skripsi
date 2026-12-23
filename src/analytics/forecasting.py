"""
Step 4 Masalah 2 — Forecasting Harga per Komoditas (Arahan Pak Yoga & FR-11).

Modul ini bertugas memperkirakan pergerakan harga beberapa minggu ke depan
untuk setiap komoditas menggunakan model statistik deret waktu (statsmodels):
1. Meresample harga harian tiap komoditas menjadi rata-rata mingguan agar deret
   waktu mulus dan tidak terganggu tanggal yang bolong.
2. Melakukan evaluasi akurasi (backtesting) dengan menyisihkan 4 minggu terakhir
   sebagai data uji untuk menghitung MAE (rupiah) dan MAPE (%).
3. Melatih ulang model Holt's Damped Exponential Smoothing pada seluruh data
   historis untuk memprediksi 4 minggu ke depan beserta arah pergerakannya.
"""

# Modul bawaan Python 'warnings' untuk meredam warning konvergensi internal statsmodels
import warnings

# Ambil alat 'Any' dari modul bawaan Python 'typing' (petunjuk tipe data beragam)
from typing import Any

# numpy (dari .venv): library untuk perhitungan error prediksi (MAE & MAPE)
import numpy as np

# pandas (dari .venv): library untuk resampling deret waktu mingguan (resample)
import pandas as pd

# Ambil model ExponentialSmoothing dari library 'statsmodels' (dari .venv)
from statsmodels.tsa.holtwinters import ExponentialSmoothing


def _fit_and_predict(series: pd.Series, steps: int) -> np.ndarray:
    """
    Melatih model Holt's Damped Trend Exponential Smoothing pada deret waktu
    lalu memprediksi sejumlah 'steps' periode ke depan.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            # Damped trend mencegah prediksi melesat terlalu ekstrem pada jangka panjang
            model = ExponentialSmoothing(
                series.astype(float),
                trend="add",
                damped_trend=True,
                seasonal=None,
                initialization_method="estimated",
            )
            fitted = model.fit(optimized=True)
            preds = fitted.forecast(steps)
            return np.asarray(preds, dtype=float)
        except Exception:
            # Fallback aman (Simple Exponential Smoothing) jika tren gagal konvergen
            model = ExponentialSmoothing(
                series.astype(float),
                trend=None,
                seasonal=None,
                initialization_method="estimated",
            )
            fitted = model.fit(optimized=True)
            preds = fitted.forecast(steps)
            return np.asarray(preds, dtype=float)


def compute_forecasts(
    df: pd.DataFrame,
    plan: dict[str, Any],
    horizon_weeks: int = 4,
    min_weeks: int = 12,
) -> dict[str, Any]:
    """
    Menghitung evaluasi akurasi (MAE/MAPE) dan prediksi harga mingguan
    untuk setiap komoditas selama 'horizon_weeks' minggu ke depan.

    Parameter:
        df            : DataFrame bersih terintegrasi (dataset_ready.csv).
        plan          : Dictionary rencana analisis hasil Step 1 (method_selector).
        horizon_weeks : Jumlah minggu ke depan yang diprediksi (default 4 minggu).
        min_weeks     : Minimal jumlah minggu historis per komoditas agar layak diprediksi.

    Mengembalikan:
        Dictionary hasil forecasting per komoditas + ringkasan rata-rata MAPE.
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

    if group_col and group_col in work_df.columns:
        groups = work_df.groupby(group_col, dropna=True)
    else:
        groups = [("overall", work_df)]

    forecasts_by_group: dict[str, dict[str, Any]] = {}
    all_mapes: list[float] = []

    for group_name, sub_df in groups:
        # 1. Resample ke rata-rata mingguan (akhir pekan Minggu = 'W') dan interpolasi jika ada minggu kosong
        weekly = (
            sub_df.set_index(date_col)[metric_col]
            .resample("W")
            .mean()
            .interpolate(method="linear")
            .dropna()
        )
        if len(weekly) < min_weeks:
            continue

        # --------------------------------------------------------------
        # 2. Evaluasi Akurasi (Backtesting pada 4 minggu terakhir)
        # --------------------------------------------------------------
        test_size = min(horizon_weeks, max(len(weekly) // 5, 2))
        train_series = weekly.iloc[:-test_size]
        test_series = weekly.iloc[-test_size:]

        test_preds = _fit_and_predict(train_series, steps=test_size)
        actual_vals = test_series.to_numpy(dtype=float)

        mae = float(np.mean(np.abs(actual_vals - test_preds)))
        # Hindari pembagian dengan 0 saat menghitung MAPE
        nonzero_mask = actual_vals != 0
        mape = (
            float(
                np.mean(
                    np.abs((actual_vals[nonzero_mask] - test_preds[nonzero_mask]) / actual_vals[nonzero_mask])
                )
                * 100
            )
            if nonzero_mask.any()
            else 0.0
        )
        all_mapes.append(mape)

        # --------------------------------------------------------------
        # 3. Latih ulang pada 100% data historis & prediksi masa depan
        # --------------------------------------------------------------
        future_preds = _fit_and_predict(weekly, steps=horizon_weeks)
        last_date = weekly.index[-1]
        future_dates = pd.date_range(
            start=last_date + pd.Timedelta(weeks=1),
            periods=horizon_weeks,
            freq="W",
        )

        last_actual_price = float(weekly.iloc[-1])
        final_forecast_price = float(future_preds[-1])
        forecast_change_pct = (
            round(((final_forecast_price - last_actual_price) / last_actual_price) * 100, 2)
            if last_actual_price != 0
            else 0.0
        )

        if forecast_change_pct > 1.0:
            forecast_direction = "upward"
        elif forecast_change_pct < -1.0:
            forecast_direction = "downward"
        else:
            forecast_direction = "stable"

        predictions_list = [
            {
                "week_ending": dt.strftime("%Y-%m-%d"),
                "predicted_price": round(float(val), 2),
            }
            for dt, val in zip(future_dates, future_preds)
        ]

        forecasts_by_group[str(group_name)] = {
            "weeks_observed": int(len(weekly)),
            "last_observed_week": last_date.strftime("%Y-%m-%d"),
            "last_observed_weekly_avg": round(last_actual_price, 2),
            "backtest_metrics": {
                "test_weeks": int(test_size),
                "mae_idr": round(mae, 2),
                "mape_pct": round(mape, 2),
            },
            "forecast_direction": forecast_direction,
            "forecast_change_pct": forecast_change_pct,
            "predictions": predictions_list,
        }

    avg_mape = round(float(np.mean(all_mapes)), 2) if all_mapes else None

    return {
        "model": "Holt Damped Exponential Smoothing (statsmodels)",
        "frequency": "weekly_mean",
        "horizon_weeks": horizon_weeks,
        "groups_forecasted": len(forecasts_by_group),
        "average_backtest_mape_pct": avg_mape,
        "forecasts_by_group": forecasts_by_group,
    }
