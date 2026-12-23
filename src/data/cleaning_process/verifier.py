"""
Step 6 — Verifikasi Akhir Data & Simpan Output (NFR-03 & NFR-05).

Modul ini bertugas memastikan seluruh proses Step 1 s.d. Step 5 berjalan benar
tanpa merusak data asli, lalu menyimpan output resmi Masalah 1 ke folder outputs/:
1. Cek keutuhan jumlah baris (sebelum vs sesudah integrasi harus sama persis).
2. Cek kolom non-analitik (ID & teks panjang) benar-benar sudah terpisah.
3. Cek konsistensi nilai dasar (min, max, mean) seluruh kolom numerik utama
   antara data bersih sebelum join vs data final (harus identik 100%).
4. Cek tingkat kecocokan (match rate) jika dilakukan penggabungan multi-sumber.
5. Simpan 'dataset_ready.csv' dan 'data_verification_report.json'.
"""

# Modul bawaan Python 'json' untuk menyimpan laporan verifikasi dalam format JSON
import json

# Ambil alat 'Path' dari modul bawaan Python 'pathlib' untuk mengelola folder/file output
from pathlib import Path

# Ambil alat 'Any' dari modul bawaan Python 'typing' (petunjuk tipe data beragam)
from typing import Any

# numpy (dari .venv): dipakai untuk membandingkan angka pecahan secara akurat (np.isclose)
import numpy as np

# pandas (dari .venv): library untuk membaca kolom & menghitung min/max/mean pembanding
import pandas as pd


def verify_data(
    clean_main_df: pd.DataFrame,
    final_df: pd.DataFrame,
    main_profile: dict[str, Any],
    preprocessing_log: dict[str, Any],
    integration_log: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Menjalankan 4 pemeriksaan verifikasi akhir (PASS / FAIL) pada dataset final.

    Parameter:
        clean_main_df     : DataFrame utama bersih hasil Step 4 (sebelum join).
        final_df          : DataFrame final hasil Step 5 (sesudah join) atau Step 4.
        main_profile      : Dictionary profil dataset utama dari Step 2.
        preprocessing_log : Log hasil Step 4 (preprocessor).
        integration_log   : Log hasil Step 5 (integrator), opsional jika hanya 1 file.

    Mengembalikan:
        Dictionary hasil verifikasi lengkap beserta status akhir ('PASS' / 'FAIL').
    """
    checks: dict[str, dict[str, Any]] = {}

    # ------------------------------------------------------------------
    # Cek 1: Keutuhan Jumlah Baris (mencegah duplikasi atau kehilangan baris)
    # ------------------------------------------------------------------
    expected_rows = int(len(clean_main_df))
    actual_rows = int(len(final_df))
    row_count_ok = expected_rows == actual_rows
    checks["row_count_integrity"] = {
        "passed": row_count_ok,
        "expected_rows": expected_rows,
        "actual_rows": actual_rows,
    }

    # ------------------------------------------------------------------
    # Cek 2: Kolom Non-Analitik (ID & teks panjang) benar-benar sudah dibuang
    # ------------------------------------------------------------------
    dropped_cols = preprocessing_log.get("dropped_non_analytic_columns", [])
    remaining_forbidden = [col for col in dropped_cols if col in final_df.columns]
    non_analytic_ok = len(remaining_forbidden) == 0
    checks["non_analytic_columns_excluded"] = {
        "passed": non_analytic_ok,
        "expected_excluded": dropped_cols,
        "still_present": remaining_forbidden,
    }

    # ------------------------------------------------------------------
    # Cek 3: Konsistensi Nilai Numerik Dasar (min, max, mean harus identik)
    # ------------------------------------------------------------------
    numeric_cols = [
        col
        for col in main_profile.get("role_summary", {}).get("numeric", [])
        if col in clean_main_df.columns and col in final_df.columns
    ]

    mismatched_numeric_cols: list[str] = []
    spot_check_samples: dict[str, dict[str, float]] = {}

    for col in numeric_cols:
        before_stats = (
            float(clean_main_df[col].min()),
            float(clean_main_df[col].max()),
            float(clean_main_df[col].mean()),
        )
        after_stats = (
            float(final_df[col].min()),
            float(final_df[col].max()),
            float(final_df[col].mean()),
        )

        # Bandingkan dengan toleransi floating-point sangat ketat (1e-9)
        is_identical = all(
            bool(np.isclose(b, a, rtol=1e-9, atol=1e-9, equal_nan=True))
            for b, a in zip(before_stats, after_stats)
        )
        if not is_identical:
            mismatched_numeric_cols.append(col)

        # Simpan contoh angka 3 kolom numerik pertama untuk ditampilkan di laporan
        if len(spot_check_samples) < 3:
            spot_check_samples[col] = {
                "min": round(after_stats[0], 4),
                "max": round(after_stats[1], 4),
                "mean": round(after_stats[2], 4),
            }

    numeric_consistency_ok = len(mismatched_numeric_cols) == 0
    checks["numeric_value_consistency"] = {
        "passed": numeric_consistency_ok,
        "checked_numeric_columns": len(numeric_cols),
        "mismatched_columns": mismatched_numeric_cols,
        "spot_check_samples": spot_check_samples,
    }

    # ------------------------------------------------------------------
    # Cek 4: Tingkat Kecocokan Penggabungan (jika ada dataset pendukung)
    # ------------------------------------------------------------------
    if integration_log is not None:
        matched_rows = int(integration_log.get("matched_rows", 0))
        match_rate_pct = float(integration_log.get("row_match_rate_pct", 0.0))
        integration_ok = matched_rows > 0
        checks["integration_match_check"] = {
            "passed": integration_ok,
            "matched_rows": matched_rows,
            "unmatched_rows": int(integration_log.get("unmatched_rows", 0)),
            "row_match_rate_pct": match_rate_pct,
        }

    # Status keseluruhan PASS hanya jika seluruh pemeriksaan bernilai True
    all_passed = all(item["passed"] for item in checks.values())

    return {
        "status": "PASS" if all_passed else "FAIL",
        "final_shape": {
            "rows": actual_rows,
            "columns": int(len(final_df.columns)),
        },
        "checks": checks,
    }


def save_outputs(
    final_df: pd.DataFrame,
    full_report: dict[str, Any],
    output_dir: str | Path,
) -> dict[str, str]:
    """
    Menyimpan dataset bersih siap analisis (CSV) dan laporan verifikasi (JSON)
    ke folder outputs/.

    Parameter:
        final_df    : DataFrame final yang telah lolos verifikasi.
        full_report : Dictionary gabungan laporan Step 1 s.d. Step 6.
        output_dir  : Folder tujuan penyimpanan (mis. outputs/).

    Mengembalikan:
        Dictionary berisi path file yang berhasil disimpan.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    dataset_file = out_path / "dataset_ready.csv"
    report_file = out_path / "data_verification_report.json"

    # Simpan tabel final tanpa kolom indeks tambahan dari Pandas
    final_df.to_csv(dataset_file, index=False, encoding="utf-8")

    # Simpan laporan lengkap dalam format JSON yang rapi dan mudah dibaca
    with report_file.open("w", encoding="utf-8") as fh:
        json.dump(full_report, fh, indent=2, ensure_ascii=False)

    return {
        "dataset_ready_path": str(dataset_file.resolve()),
        "verification_report_path": str(report_file.resolve()),
    }
