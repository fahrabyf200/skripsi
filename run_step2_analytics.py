"""
Script utama untuk menjalankan seluruh Masalah 2 (Analytical Engine)
secara berurutan dari Step 1 sampai Step 5 menggunakan output Masalah 1:
- Step 1  : Automatic Analysis Selection (method_selector.py)
- Step 2  : Statistik Deskriptif & Frekuensi Kategori (descriptive.py)
- Step 3a : Analisis Korelasi Internal & Faktor Cuaca Eksternal (correlation.py)
- Step 3b : Trend Analysis & Anomaly Detection per Komoditas (trend_anomaly.py)
- Step 4  : Forecasting Harga Mingguan per Komoditas (forecasting.py)
- Step 5  : Analytical Evidence Packaging -> outputs/analytical_evidence.json
"""

import json
from pathlib import Path

import pandas as pd

from src.analytics.correlation import compute_correlations
from src.analytics.descriptive import (
    compute_categorical_frequency,
    compute_descriptive_stats,
)
from src.analytics.evidence_builder import (
    build_analytical_evidence,
    save_analytical_evidence,
)
from src.analytics.forecasting import compute_forecasts
from src.analytics.method_selector import select_analysis_methods
from src.analytics.trend_anomaly import compute_trend_analysis, detect_anomalies

# Lokasi folder output dan file hasil Masalah 1
BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
DATASET_READY_PATH = OUTPUT_DIR / "dataset_ready.csv"
DATA_REPORT_PATH = OUTPUT_DIR / "data_verification_report.json"


def main() -> None:
    """Menjalankan seluruh pipeline Masalah 2 (Step 1 s.d. Step 5)."""
    if not DATASET_READY_PATH.exists():
        print(
            f"[ERROR] File belum ditemukan: {DATASET_READY_PATH}\n"
            "Jalankan 'python run_step1_data.py' terlebih dahulu."
        )
        return

    print("=== MEMUAT DATASET SIAP ANALISIS (HASIL MASALAH 1) ===")
    df = pd.read_csv(DATASET_READY_PATH)
    print(f"[OK] Dimuat: {len(df)} baris x {len(df.columns)} kolom\n")

    # ==============================================================
    # STEP 1: AUTOMATIC ANALYSIS SELECTION (FR-10)
    # ==============================================================
    print("=== STEP 1: AUTOMATIC ANALYSIS SELECTION ===")
    plan = select_analysis_methods(df)
    print(f"[OK] Metode aktif: {plan['enabled_methods']}\n")

    # ==============================================================
    # STEP 2: STATISTIK DESKRIPTIF & FREKUENSI KATEGORI
    # ==============================================================
    print("=== STEP 2: STATISTIK DESKRIPTIF & FREKUENSI ===")
    desc_stats = (
        compute_descriptive_stats(df, plan)
        if plan["methods"]["descriptive_statistics"]["enabled"]
        else {}
    )
    cat_freq = (
        compute_categorical_frequency(df, plan, top_n=10)
        if plan["methods"]["categorical_frequency"]["enabled"]
        else {}
    )
    print(
        f"[OK] {len(desc_stats.get('overall_numeric', {}))} kolom numerik, "
        f"{len(desc_stats.get('by_group', {}).get('groups', {}))} komoditas, "
        f"{len(cat_freq)} kolom kategori.\n"
    )

    # ==============================================================
    # STEP 3a: ANALISIS KORELASI
    # ==============================================================
    print("=== STEP 3a: ANALISIS KORELASI ===")
    corr_results = (
        compute_correlations(df, plan, top_pairs=5)
        if plan["methods"]["correlation_analysis"]["enabled"]
        else {}
    )
    print(
        f"[OK] {len(corr_results.get('internal_factors_vs_target', []))} faktor internal & "
        f"{len(corr_results.get('external_weather_vs_target', []))} faktor cuaca dihitung.\n"
    )

    # ==============================================================
    # STEP 3b: TREND ANALYSIS & ANOMALY DETECTION
    # ==============================================================
    print("=== STEP 3b: TREND & ANOMALY DETECTION ===")
    trend_results = (
        compute_trend_analysis(df, plan)
        if plan["methods"]["trend_analysis"]["enabled"]
        else {}
    )
    anomaly_results = (
        detect_anomalies(df, plan)
        if plan["methods"]["anomaly_detection"]["enabled"]
        else {}
    )
    print(
        f"[OK] Tren: {trend_results.get('summary_direction_counts')} | "
        f"Total anomali: {anomaly_results.get('total_anomalies')}\n"
    )

    # ==============================================================
    # STEP 4: FORECASTING HARGA PER KOMODITAS
    # ==============================================================
    print("=== STEP 4: FORECASTING HARGA PER KOMODITAS ===")
    forecast_results = (
        compute_forecasts(df, plan, horizon_weeks=4)
        if plan["methods"]["forecasting"]["enabled"]
        else {}
    )
    print(
        f"[OK] {forecast_results.get('groups_forecasted')} komoditas diprediksi "
        f"(Rata-rata Backtest MAPE: {forecast_results.get('average_backtest_mape_pct')}%)\n"
    )

    # ==============================================================
    # STEP 5: ANALYTICAL EVIDENCE PACKAGING (FR-12)
    # ==============================================================
    print("=== STEP 5: ANALYTICAL EVIDENCE PACKAGING ===\n")
    evidence = build_analytical_evidence(
        plan=plan,
        descriptive=desc_stats,
        categorical_frequency=cat_freq,
        correlation=corr_results,
        trend=trend_results,
        anomaly=anomaly_results,
        forecast=forecast_results,
        data_verification_report_path=DATA_REPORT_PATH,
    )
    saved_path = save_analytical_evidence(evidence, OUTPUT_DIR)

    print("[RINGKASAN FAKTA KUNCI (key_highlights)]:")
    print(json.dumps(evidence["key_highlights"], indent=2, ensure_ascii=False))
    print(f"\n=== OUTPUT RESMI MASALAH 2 TERSIMPAN ===\n- Analytical Evidence: {saved_path}")


if __name__ == "__main__":
    main()
