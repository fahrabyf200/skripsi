"""
Step 5 — Data Alignment & Integration (Arahan Pak Yoga: Korelasi Berbasis Konteks).

Modul ini bertugas menyelaraskan dan menggabungkan dataset utama (Sembako)
dengan dataset pendukung (Cuaca) secara otomatis tanpa hardcode nama kolom:
1. Mendeteksi kunci konteks (kolom tanggal & kolom wilayah/provinsi) di kedua tabel.
2. Menyaring rentang tanggal data pendukung agar sesuai dengan dataset utama.
3. Mengagregasi data pendukung (level kota -> level provinsi x tanggal) agar
   tidak terjadi duplikasi baris saat digabungkan.
4. Menggabungkan kedua tabel menggunakan LEFT JOIN sehingga seluruh baris
   dataset utama tetap utuh, lalu mencatat match rate-nya.
"""

# Ambil alat 'Any' dari modul bawaan Python 'typing' (petunjuk tipe data beragam)
from typing import Any

# pandas (dari .venv): library untuk filtering, agregasi (groupby), dan penggabungan (merge)
import pandas as pd


class DataIntegrationError(ValueError):
    """Error khusus jika kedua dataset tidak memiliki kunci konteks yang cocok."""


def _detect_date_key(profile: dict[str, Any], label: str) -> str:
    """Mengambil kolom tanggal pertama dari hasil Step 2 (profile)."""
    date_cols = profile.get("role_summary", {}).get("datetime", [])
    if not date_cols:
        raise DataIntegrationError(
            f"Dataset '{label}' tidak memiliki kolom tanggal (datetime) untuk alignment."
        )
    return str(date_cols[0])


def _detect_location_key(
    main_df: pd.DataFrame,
    support_df: pd.DataFrame,
    main_profile: dict[str, Any],
    support_profile: dict[str, Any],
) -> tuple[str, str]:
    """
    Mencari pasangan kolom wilayah/konteks kategorikal yang saling beririsan
    antara dataset utama dan dataset pendukung (mis. 'province' <-> 'province').
    """
    main_cats = [
        c for c in main_profile.get("role_summary", {}).get("categorical", [])
        if c in main_df.columns
    ]
    support_cats = [
        c for c in support_profile.get("role_summary", {}).get("categorical", [])
        if c in support_df.columns
    ]

    # Ambil nilai unik tiap kolom dulu (jauh lebih cepat & hemat RAM daripada scan semua baris)
    main_val_sets: dict[str, set[str]] = {}
    for m_col in main_cats:
        vals = {
            str(v).strip().lower()
            for v in main_df[m_col].dropna().unique()
        }
        if vals:
            main_val_sets[m_col] = vals

    support_val_sets: dict[str, set[str]] = {}
    for s_col in support_cats:
        vals = {
            str(v).strip().lower()
            for v in support_df[s_col].dropna().unique()
        }
        if vals:
            support_val_sets[s_col] = vals

    best_pair: tuple[str, str] | None = None
    best_overlap = 0

    for m_col, m_vals in main_val_sets.items():
        for s_col, s_vals in support_val_sets.items():
            overlap = len(m_vals & s_vals)

            # Prioritaskan pasangan dengan jumlah nilai irisan terbanyak
            if overlap > best_overlap:
                best_overlap = overlap
                best_pair = (m_col, s_col)

    if best_pair is None or best_overlap == 0:
        raise DataIntegrationError(
            "Tidak ditemukan kolom wilayah/kategori yang beririsan antara kedua dataset."
        )

    return best_pair


def integrate_datasets(
    main_df: pd.DataFrame,
    support_df: pd.DataFrame,
    main_profile: dict[str, Any],
    support_profile: dict[str, Any],
    support_prefix: str = "weather_",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Menyelaraskan dan menggabungkan dataset utama (Sembako) dengan dataset
    pendukung (Cuaca) menggunakan LEFT JOIN berdasarkan (lokasi, tanggal).

    Parameter:
        main_df         : DataFrame utama bersih hasil Step 4 (Sembako).
        support_df      : DataFrame pendukung bersih hasil Step 4 (Cuaca).
        main_profile    : Dictionary profil dataset utama dari Step 2.
        support_profile : Dictionary profil dataset pendukung dari Step 2.
        support_prefix  : Awalan nama kolom untuk fitur dari dataset pendukung.

    Mengembalikan:
        tuple berisi (integrated_df, integration_log).
    """
    # ------------------------------------------------------------------
    # 1. Deteksi otomatis kunci konteks (Tanggal & Lokasi)
    # ------------------------------------------------------------------
    main_date_col = _detect_date_key(main_profile, "utama")
    support_date_col = _detect_date_key(support_profile, "pendukung")
    main_loc_col, support_loc_col = _detect_location_key(
        main_df, support_df, main_profile, support_profile
    )

    # ------------------------------------------------------------------
    # 2. Filter rentang tanggal data pendukung agar sesuai dataset utama
    # ------------------------------------------------------------------
    min_date = main_df[main_date_col].min()
    max_date = main_df[main_date_col].max()

    support_rows_before_filter = int(len(support_df))
    support_filtered = support_df[
        (support_df[support_date_col] >= min_date)
        & (support_df[support_date_col] <= max_date)
    ].copy()
    support_rows_after_filter = int(len(support_filtered))

    # ------------------------------------------------------------------
    # 3. Agregasi data pendukung ke level (Lokasi x Tanggal)
    #    (Mencegah duplikasi baris jika 1 provinsi punya lebih dari 1 kota)
    # ------------------------------------------------------------------
    numeric_support_cols = [
        col
        for col in support_profile.get("role_summary", {}).get("numeric", [])
        if col in support_filtered.columns
    ]

    # Buat kunci lokasi huruf kecil sementara agar pencocokan tidak sensitif huruf besar/kecil
    support_filtered["_loc_key"] = (
        support_filtered[support_loc_col].astype(str).str.strip().str.lower()
    )
    support_agg = (
        support_filtered.groupby(["_loc_key", support_date_col], as_index=False)[
            numeric_support_cols
        ]
        .mean()
    )
    support_rows_after_agg = int(len(support_agg))

    # Beri awalan (mis. 'weather_') jika nama kolom belum diawali prefix tersebut
    rename_map = {
        col: (col if col.startswith(support_prefix) else f"{support_prefix}{col}")
        for col in numeric_support_cols
    }
    support_agg = support_agg.rename(columns=rename_map)
    added_columns = list(rename_map.values())

    # ------------------------------------------------------------------
    # 4. Gabungkan dengan LEFT JOIN (seluruh baris dataset utama tetap utuh)
    # ------------------------------------------------------------------
    main_work = main_df.copy()
    main_work["_loc_key"] = (
        main_work[main_loc_col].astype(str).str.strip().str.lower()
    )

    merged_df = pd.merge(
        main_work,
        support_agg,
        left_on=["_loc_key", main_date_col],
        right_on=["_loc_key", support_date_col],
        how="left",
    )

    # Hapus kolom bantu sementara (_loc_key dan kolom tanggal ganda dari tabel pendukung)
    cols_to_drop = ["_loc_key"]
    if support_date_col != main_date_col and support_date_col in merged_df.columns:
        cols_to_drop.append(support_date_col)
    merged_df = merged_df.drop(columns=cols_to_drop)

    # ------------------------------------------------------------------
    # 5. Hitung statistik kecocokan (Match Rate) untuk laporan & verifikasi
    # ------------------------------------------------------------------
    rows_before_join = int(len(main_df))
    rows_after_join = int(len(merged_df))

    # Sebuah baris dianggap cocok jika minimal 1 kolom pendukung tidak null
    match_mask = merged_df[added_columns].notna().any(axis=1)
    matched_rows = int(match_mask.sum())
    unmatched_rows = rows_after_join - matched_rows
    row_match_rate_pct = round((matched_rows / max(rows_after_join, 1)) * 100, 2)

    matched_locations = sorted(
        merged_df.loc[match_mask, main_loc_col].dropna().unique().tolist()
    )
    unmatched_locations = sorted(
        merged_df.loc[~match_mask, main_loc_col].dropna().unique().tolist()
    )

    integration_log: dict[str, Any] = {
        "alignment_keys": {
            "main_date_col": main_date_col,
            "support_date_col": support_date_col,
            "main_location_col": main_loc_col,
            "support_location_col": support_loc_col,
        },
        "filtered_date_range": {
            "min_date": min_date.strftime("%Y-%m-%d"),
            "max_date": max_date.strftime("%Y-%m-%d"),
        },
        "support_rows_before_filter": support_rows_before_filter,
        "support_rows_after_filter": support_rows_after_filter,
        "support_rows_after_aggregation": support_rows_after_agg,
        "rows_before_join": rows_before_join,
        "rows_after_join": rows_after_join,
        "matched_rows": matched_rows,
        "unmatched_rows": unmatched_rows,
        "row_match_rate_pct": row_match_rate_pct,
        "matched_locations_count": len(matched_locations),
        "unmatched_locations_count": len(unmatched_locations),
        "unmatched_locations": unmatched_locations,
        "added_columns": added_columns,
    }

    return merged_df, integration_log
