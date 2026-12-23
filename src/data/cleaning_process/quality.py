"""
Step 3 — Data Quality Check (FR-08).

Modul ini bertugas memeriksa "kesehatan" data mentah sebelum dibersihkan:
1. Missing values (nilai kosong) per kolom.
2. Baris duplikat (baris yang 100% identik).
3. Tanggal bolong (date gaps) pada kolom datetime.
4. Kewajaran angka (nilai tak terhingga / inf, dan nilai negatif pada kolom
   yang seharusnya non-negatif seperti harga, volume, jarak, curah hujan).
5. Masalah spasi berlebih pada kolom kategorikal.
"""

# Ambil alat 'Any' dari modul bawaan Python 'typing' (petunjuk tipe data beragam)
from typing import Any

# numpy (dari .venv): library untuk cek nilai tak terhingga (inf) pada kolom numerik
import numpy as np

# pandas (dari .venv): library untuk analisis missing values, duplikat, dan tanggal
import pandas as pd

# Kata kunci nama kolom yang secara logika tidak boleh bernilai negatif
NON_NEGATIVE_KEYWORDS: tuple[str, ...] = (
    "price",
    "harga",
    "volume",
    "cost",
    "distance",
    "days",
    "precipitation",
    "wind",
    "radiation",
    "stock",
)

# Kata kunci pengecualian: kolom yang memang wajar bernilai negatif (mis. selisih/perubahan)
ALLOW_NEGATIVE_KEYWORDS: tuple[str, ...] = (
    "spread",
    "diff",
    "change",
    "pct",
    "volatility",
    "delta",
)


def _should_be_non_negative(col_name: str) -> bool:
    """Menentukan apakah sebuah kolom numerik seharusnya tidak bernilai negatif."""
    lower = col_name.lower()
    if any(word in lower for word in ALLOW_NEGATIVE_KEYWORDS):
        return False
    return any(word in lower for word in NON_NEGATIVE_KEYWORDS)


def check_quality(df: pd.DataFrame, profile: dict[str, Any]) -> dict[str, Any]:
    """
    Memeriksa kualitas data mentah berdasarkan DataFrame dan hasil Step 2 (profile).

    Parameter:
        df      : DataFrame mentah hasil Step 1 (ingestion).
        profile : Dictionary hasil Step 2 (profiler).

    Mengembalikan:
        Dictionary laporan kualitas data lengkap + ringkasan temuan (issues_found).
    """
    total_rows = int(len(df))
    role_summary = profile.get("role_summary", {})
    issues_found: list[str] = []

    # ------------------------------------------------------------------
    # 1. Cek Missing Values (nilai kosong) di setiap kolom
    # ------------------------------------------------------------------
    missing_counts = df.isna().sum()
    columns_with_missing: dict[str, dict[str, Any]] = {}
    for col, count in missing_counts.items():
        count_int = int(count)
        if count_int > 0:
            pct = round((count_int / max(total_rows, 1)) * 100, 2)
            columns_with_missing[str(col)] = {
                "missing_count": count_int,
                "missing_pct": pct,
            }

    total_missing_cells = int(missing_counts.sum())
    if total_missing_cells > 0:
        issues_found.append(
            f"Ditemukan {total_missing_cells} sel kosong pada "
            f"{len(columns_with_missing)} kolom."
        )

    # ------------------------------------------------------------------
    # 2. Cek Baris Duplikat (100% identik di seluruh kolom)
    # ------------------------------------------------------------------
    duplicate_row_count = int(df.duplicated().sum())
    duplicate_row_pct = round((duplicate_row_count / max(total_rows, 1)) * 100, 2)
    if duplicate_row_count > 0:
        issues_found.append(
            f"Ditemukan {duplicate_row_count} baris duplikat ({duplicate_row_pct}%)."
        )

    # ------------------------------------------------------------------
    # 3. Cek Tanggal Bolong (Date Gaps) pada setiap kolom datetime
    # ------------------------------------------------------------------
    date_gaps: dict[str, dict[str, Any]] = {}
    for col in role_summary.get("datetime", []):
        parsed = pd.to_datetime(df[col], errors="coerce", format="mixed").dropna()
        if parsed.empty:
            continue

        unique_days = parsed.dt.normalize().drop_duplicates().sort_values()
        min_date = unique_days.iloc[0]
        max_date = unique_days.iloc[-1]

        # Buat kalender harian penuh dari min_date s.d. max_date lalu cari selisihnya
        full_calendar = pd.date_range(start=min_date, end=max_date, freq="D")
        missing_dates = full_calendar.difference(unique_days)

        missing_date_count = int(len(missing_dates))
        date_gaps[col] = {
            "min_date": min_date.strftime("%Y-%m-%d"),
            "max_date": max_date.strftime("%Y-%m-%d"),
            "expected_days": int(len(full_calendar)),
            "actual_unique_dates": int(len(unique_days)),
            "missing_date_count": missing_date_count,
            "sample_missing_dates": [
                d.strftime("%Y-%m-%d") for d in missing_dates[:5]
            ],
        }

        if missing_date_count > 0:
            issues_found.append(
                f"Kolom tanggal '{col}' memiliki {missing_date_count} hari bolong."
            )

    # ------------------------------------------------------------------
    # 4. Cek Kewajaran Angka (inf dan nilai negatif pada kolom non-negatif)
    # ------------------------------------------------------------------
    numeric_issues: dict[str, dict[str, int]] = {}
    for col in role_summary.get("numeric", []):
        numeric_series = pd.to_numeric(df[col], errors="coerce")
        inf_count = int(np.isinf(numeric_series.dropna()).sum())
        neg_count = 0

        if _should_be_non_negative(col):
            neg_count = int((numeric_series < 0).sum())

        if inf_count > 0 or neg_count > 0:
            numeric_issues[col] = {
                "infinite_count": inf_count,
                "unexpected_negative_count": neg_count,
            }
            issues_found.append(
                f"Kolom numerik '{col}' memiliki nilai tidak wajar "
                f"(inf={inf_count}, negatif={neg_count})."
            )

    # ------------------------------------------------------------------
    # 5. Cek Spasi Berlebih di awal/akhir teks pada kolom kategorikal
    # ------------------------------------------------------------------
    whitespace_issue_cols: dict[str, int] = {}
    for col in role_summary.get("categorical", []):
        non_null_str = df[col].dropna().astype(str)
        dirty_count = int((non_null_str != non_null_str.str.strip()).sum())
        if dirty_count > 0:
            whitespace_issue_cols[col] = dirty_count
            issues_found.append(
                f"Kolom kategori '{col}' memiliki {dirty_count} nilai dengan spasi berlebih."
            )

    # Catat juga jika ada kolom non-analitik (ID / teks panjang) yang perlu dipisahkan di Step 4
    non_analytic_cols = (
        role_summary.get("identifier", []) + role_summary.get("free_text", [])
    )
    if non_analytic_cols:
        issues_found.append(
            f"Terdapat {len(non_analytic_cols)} kolom non-analitik yang perlu "
            f"dipisahkan di Step 4: {non_analytic_cols}"
        )

    return {
        "total_rows": total_rows,
        "total_missing_cells": total_missing_cells,
        "columns_with_missing": columns_with_missing,
        "duplicate_row_count": duplicate_row_count,
        "duplicate_row_pct": duplicate_row_pct,
        "date_gaps": date_gaps,
        "numeric_issues": numeric_issues,
        "whitespace_issue_cols": whitespace_issue_cols,
        "needs_preprocessing": len(issues_found) > 0,
        "issues_found": issues_found,
    }
