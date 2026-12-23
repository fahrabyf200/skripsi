"""
Step 5 Masalah 2 — Analytical Evidence Builder (FR-12).

Modul ini bertugas mengemas seluruh hasil perhitungan deterministik dari
Step 1 s.d. Step 4 Masalah 2 ke dalam 1 dokumen JSON terstruktur:
    outputs/analytical_evidence.json

Dokumen inilah yang nantinya menjadi SATU-SATUNYA sumber kebenaran angka
bagi LLM untuk menyusun narasi laporan (Masalah 3) serta bagi Statistical
Validator untuk memeriksa apakah narasi LLM sesuai dengan bukti analitik.
"""

# Modul bawaan Python 'json' untuk membaca laporan Masalah 1 & menyimpan evidence JSON
import json

# Ambil alat 'Path' dari modul bawaan Python 'pathlib' untuk mengelola file/folder output
from pathlib import Path

# Ambil alat 'Any' dari modul bawaan Python 'typing' (petunjuk tipe data beragam)
from typing import Any


def _extract_key_highlights(
    descriptive: dict[str, Any],
    correlation: dict[str, Any],
    trend: dict[str, Any],
    anomaly: dict[str, Any],
    forecast: dict[str, Any],
) -> dict[str, Any]:
    """
    Menyusun ringkasan fakta-fakta kunci secara deterministik (murni Python)
    agar mudah dibaca manusia, LLM, maupun validator statistik.
    """
    highlights: dict[str, Any] = {}

    # 1. Sorotan komoditas termahal, termurah, paling fluktuatif, dan paling stabil
    groups: dict[str, dict[str, Any]] = descriptive.get("by_group", {}).get("groups", {})
    if groups:
        highest_mean = max(groups.items(), key=lambda item: item[1]["mean"])
        lowest_mean = min(groups.items(), key=lambda item: item[1]["mean"])
        most_volatile = max(groups.items(), key=lambda item: item[1]["cv_pct"])
        most_stable = min(groups.items(), key=lambda item: item[1]["cv_pct"])

        highlights["commodity_price_summary"] = {
            "total_commodities": len(groups),
            "highest_avg_price": {
                "commodity": highest_mean[0],
                "mean_idr": highest_mean[1]["mean"],
            },
            "lowest_avg_price": {
                "commodity": lowest_mean[0],
                "mean_idr": lowest_mean[1]["mean"],
            },
            "most_volatile": {
                "commodity": most_volatile[0],
                "cv_pct": most_volatile[1]["cv_pct"],
            },
            "most_stable": {
                "commodity": most_stable[0],
                "cv_pct": most_stable[1]["cv_pct"],
            },
        }

    # 2. Sorotan korelasi terkuat (internal & eksternal cuaca)
    internal_corr = correlation.get("internal_factors_vs_target", [])
    weather_corr = correlation.get("external_weather_vs_target", [])
    highlights["correlation_summary"] = {
        "strongest_internal_factor": internal_corr[0] if internal_corr else None,
        "strongest_external_weather_factor": weather_corr[0] if weather_corr else None,
    }

    # 3. Sorotan tren & anomali
    highlights["trend_summary"] = trend.get("summary_direction_counts", {})
    highlights["anomaly_summary"] = {
        "total_anomalies": anomaly.get("total_anomalies", 0),
        "most_anomalous_group": anomaly.get("most_anomalous_group"),
    }

    # 4. Sorotan forecasting
    highlights["forecasting_summary"] = {
        "model": forecast.get("model"),
        "horizon_weeks": forecast.get("horizon_weeks"),
        "groups_forecasted": forecast.get("groups_forecasted", 0),
        "average_backtest_mape_pct": forecast.get("average_backtest_mape_pct"),
    }

    return highlights


def build_analytical_evidence(
    plan: dict[str, Any],
    descriptive: dict[str, Any],
    categorical_frequency: dict[str, Any],
    correlation: dict[str, Any],
    trend: dict[str, Any],
    anomaly: dict[str, Any],
    forecast: dict[str, Any],
    data_verification_report_path: str | Path | None = None,
) -> dict[str, Any]:
    """
    Menggabungkan seluruh hasil Analytical Engine menjadi satu paket bukti analitik
    terstruktur (Analytical Evidence) sesuai FR-12.
    """
    # Muat ringkasan verifikasi Masalah 1 jika file laporannya tersedia
    data_stage_summary: dict[str, Any] | None = None
    if data_verification_report_path is not None:
        report_path = Path(data_verification_report_path)
        if report_path.exists():
            with report_path.open("r", encoding="utf-8") as fh:
                raw_report = json.load(fh)
            data_stage_summary = {
                "verification_status": raw_report.get("verification", {}).get("status"),
                "final_shape": raw_report.get("verification", {}).get("final_shape"),
                "integration_match_rate_pct": raw_report.get("integration", {}).get(
                    "row_match_rate_pct"
                ),
            }

    date_col = plan["selected_keys"].get("date_col")
    date_range = (
        plan["profile"].get("date_ranges", {}).get(date_col) if date_col else None
    )

    key_highlights = _extract_key_highlights(
        descriptive=descriptive,
        correlation=correlation,
        trend=trend,
        anomaly=anomaly,
        forecast=forecast,
    )

    return {
        "schema_version": "1.0",
        "dataset_overview": {
            "shape": plan["dataset_shape"],
            "selected_keys": plan["selected_keys"],
            "date_range": date_range,
            "data_stage_verification": data_stage_summary,
        },
        "selected_methods": {
            "enabled_methods": plan["enabled_methods"],
            "details": plan["methods"],
        },
        "key_highlights": key_highlights,
        "descriptive_statistics": descriptive,
        "categorical_frequency": categorical_frequency,
        "correlation_analysis": correlation,
        "trend_analysis": trend,
        "anomaly_detection": anomaly,
        "forecasting": forecast,
    }


def save_analytical_evidence(
    evidence: dict[str, Any],
    output_dir: str | Path,
) -> str:
    """
    Menyimpan Analytical Evidence ke outputs/analytical_evidence.json.

    Mengembalikan:
        String path absolut dari file JSON yang tersimpan.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    evidence_file = out_path / "analytical_evidence.json"
    with evidence_file.open("w", encoding="utf-8") as fh:
        json.dump(evidence, fh, indent=2, ensure_ascii=False)

    return str(evidence_file.resolve())
