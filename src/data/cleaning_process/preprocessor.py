"""
Step 4 — Data Preprocessing (FR-09).

Modul ini bertugas membersihkan dataset berdasarkan hasil Step 2 (Profiling)
dan Step 3 (Quality Check) sebelum masuk ke tahap integrasi (Step 5):
1. Standarisasi kolom datetime ke format tanggal seragam (YYYY-MM-DD).
2. Merapikan spasi berlebih pada kolom kategorikal.
3. Mengubah nilai tak terhingga (inf / -inf) pada kolom numerik menjadi NaN.
4. Menghapus baris duplikat persis (jika ada).
5. Memisahkan kolom non-analitik (identifier & free_text) agar tidak ikut
   dihitung oleh Analytical Engine maupun dibocorkan ke LLM.
"""

# Ambil alat 'Any' dari modul bawaan Python 'typing' (petunjuk tipe data beragam)
from typing import Any

# numpy (dari .venv): library untuk menangani nilai tak terhingga (np.inf / np.nan)
import numpy as np

# pandas (dari .venv): library untuk membersihkan DataFrame (tanggal, teks, duplikat)
import pandas as pd


def preprocess_dataset(
    df: pd.DataFrame,
    profile: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Membersihkan DataFrame tanpa mengubah DataFrame mentah aslinya.

    Parameter:
        df      : DataFrame mentah hasil Step 1 (ingestion).
        profile : Dictionary hasil Step 2 (profiler).

    Mengembalikan:
        tuple berisi (clean_df, preprocessing_log):
        - clean_df          : DataFrame yang sudah bersih dan siap diproses lanjut.
        - preprocessing_log : Catatan setiap tindakan pembersihan yang dilakukan.
    """
    # Buat salinan DataFrame agar data mentah asli tetap utuh (penting untuk verifikasi Step 6)
    clean_df = df.copy()
    role_summary = profile.get("role_summary", {})
    rows_before = int(len(clean_df))
    cols_before = int(len(clean_df.columns))
    actions_taken: list[str] = []

    # ------------------------------------------------------------------
    # 1. Standarisasi semua kolom datetime ke tipe datetime64 (YYYY-MM-DD)
    # ------------------------------------------------------------------
    standardized_date_cols: list[str] = []
    for col in role_summary.get("datetime", []):
        if col in clean_df.columns:
            clean_df[col] = pd.to_datetime(
                clean_df[col], errors="coerce", format="mixed"
            ).dt.normalize()
            standardized_date_cols.append(col)

    if standardized_date_cols:
        actions_taken.append(
            f"Menstandarisasi format tanggal (YYYY-MM-DD) pada kolom: {standardized_date_cols}"
        )

    # ------------------------------------------------------------------
    # 2. Hapus spasi berlebih di awal/akhir teks pada kolom kategorikal
    # ------------------------------------------------------------------
    trimmed_cat_cols: list[str] = []
    for col in role_summary.get("categorical", []):
        if col in clean_df.columns:
            mask = clean_df[col].notna()
            before_vals = clean_df.loc[mask, col].astype(str)
            after_vals = before_vals.str.strip()
            if not before_vals.equals(after_vals):
                clean_df.loc[mask, col] = after_vals
                trimmed_cat_cols.append(col)

    if trimmed_cat_cols:
        actions_taken.append(
            f"Merapikan spasi berlebih pada kolom kategori: {trimmed_cat_cols}"
        )

    # ------------------------------------------------------------------
    # 3. Pastikan kolom numerik bertipe angka & ubah inf/-inf menjadi NaN
    # ------------------------------------------------------------------
    inf_replaced_cols: list[str] = []
    for col in role_summary.get("numeric", []):
        if col in clean_df.columns:
            clean_df[col] = pd.to_numeric(clean_df[col], errors="coerce")
            has_inf = bool(np.isinf(clean_df[col].dropna()).any())
            if has_inf:
                clean_df[col] = clean_df[col].replace([np.inf, -np.inf], np.nan)
                inf_replaced_cols.append(col)

    if inf_replaced_cols:
        actions_taken.append(
            f"Mengubah nilai inf/-inf menjadi NaN pada kolom: {inf_replaced_cols}"
        )

    # ------------------------------------------------------------------
    # 4. Hapus baris yang 100% duplikat
    # ------------------------------------------------------------------
    clean_df = clean_df.drop_duplicates().reset_index(drop=True)
    rows_after = int(len(clean_df))
    duplicates_removed = rows_before - rows_after
    if duplicates_removed > 0:
        actions_taken.append(f"Menghapus {duplicates_removed} baris duplikat.")

    # ------------------------------------------------------------------
    # 5. Pisahkan kolom non-analitik (identifier & free_text) dari tabel utama
    # ------------------------------------------------------------------
    non_analytic_cols = [
        col
        for col in (
            role_summary.get("identifier", []) + role_summary.get("free_text", [])
        )
        if col in clean_df.columns
    ]
    if non_analytic_cols:
        clean_df = clean_df.drop(columns=non_analytic_cols)
        actions_taken.append(
            f"Memisahkan kolom non-analitik (ID/teks panjang): {non_analytic_cols}"
        )

    cols_after = int(len(clean_df.columns))

    # Susun log ringkas seluruh tindakan pembersihan
    preprocessing_log: dict[str, Any] = {
        "rows_before": rows_before,
        "rows_after": rows_after,
        "duplicates_removed": duplicates_removed,
        "columns_before": cols_before,
        "columns_after": cols_after,
        "standardized_date_columns": standardized_date_cols,
        "dropped_non_analytic_columns": non_analytic_cols,
        "actions_taken": actions_taken,
    }

    return clean_df, preprocessing_log
