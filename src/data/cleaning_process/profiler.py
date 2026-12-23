"""
Step 2 — Data Profiling (FR-07).

Modul ini bertugas "mengenali" struktur tabel secara otomatis tanpa hardcode
nama kolom. Setiap kolom akan diklasifikasikan ke dalam salah satu dari 5 peran:
1. datetime    : Kolom tanggal / periode waktu (mis. observation_date, date).
2. identifier  : Kolom ID unik per baris (mis. commodity_record_id).
3. free_text   : Kolom teks narasi panjang (mis. cot_food_inflation_rationale).
4. numeric     : Kolom angka untuk perhitungan statistik (mis. harga, suhu).
5. categorical : Kolom kategori/label berulang (mis. province, commodity_name).
"""

# Ambil alat 'Any' dari modul bawaan Python 'typing' (petunjuk tipe data beragam)
from typing import Any

# pandas (dari .venv): library untuk memeriksa tipe data & isi setiap kolom DataFrame
import pandas as pd


def _is_datetime_column(series: pd.Series, threshold: float = 0.8) -> bool:
    """
    Mengecek apakah sebuah kolom teks berisi tanggal yang valid.

    Mengambil maksimal 500 sampel data tidak kosong agar cepat, lalu mencoba
    mengonversinya ke tanggal. Jika >= 80% berhasil, dianggap kolom datetime.
    """
    non_null = series.dropna()
    if non_null.empty:
        return False

    # Ambil sampel maksimal 500 baris agar tetap ringan pada dataset besar (NFR-09)
    sample = non_null.head(500).astype(str).str.strip()

    # format="mixed" mencegah peringatan jika ada variasi format tanggal
    parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
    valid_ratio = parsed.notna().mean()

    return bool(valid_ratio >= threshold)


def _detect_column_role(series: pd.Series, total_rows: int) -> str:
    """Menentukan peran 1 kolom: datetime, numeric, free_text, identifier, atau categorical."""
    # 1. Jika tipe kolom memang sudah datetime bawaan Pandas
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"

    # 2. Jika tipe boolean (True/False), perlakukan sebagai kategori
    if pd.api.types.is_bool_dtype(series):
        return "categorical"

    # 3. Jika tipe angka (int / float), tandai sebagai numeric
    if pd.api.types.is_numeric_dtype(series):
        return "numeric"

    # 4. Untuk kolom teks/string, cek apakah isinya berupa tanggal
    if _is_datetime_column(series):
        return "datetime"

    non_null_str = series.dropna().astype(str).str.strip()
    if non_null_str.empty:
        return "categorical"

    # 5. Jika rata-rata panjang teks > 80 karakter, tandai sebagai teks panjang (free_text)
    avg_length = float(non_null_str.str.len().mean())
    if avg_length > 80:
        return "free_text"

    # 6. Jika nilai uniknya >= 95% dari total baris (pada tabel >= 20 baris), tandai sebagai ID
    unique_ratio = non_null_str.nunique() / max(total_rows, 1)
    if total_rows >= 20 and unique_ratio >= 0.95:
        return "identifier"

    # 7. Sisanya adalah kolom kategorikal (label berulang seperti provinsi/komoditas)
    return "categorical"


def profile_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """
    Melakukan profiling otomatis terhadap seluruh kolom di dalam DataFrame.

    Parameter:
        df : DataFrame mentah hasil Step 1 (ingestion).

    Mengembalikan:
        Dictionary berisi ringkasan jumlah baris/kolom, pengelompokan peran kolom,
        rentang tanggal (jika ada), serta detail tiap kolom.
    """
    total_rows = int(len(df))
    total_cols = int(len(df.columns))

    # Wadah untuk mengelompokkan nama kolom berdasarkan perannya
    role_summary: dict[str, list[str]] = {
        "datetime": [],
        "numeric": [],
        "categorical": [],
        "identifier": [],
        "free_text": [],
    }

    date_ranges: dict[str, dict[str, Any]] = {}
    column_details: dict[str, dict[str, Any]] = {}

    for col in df.columns:
        col_name = str(col)
        series = df[col]

        # Deteksi peran kolom secara otomatis
        role = _detect_column_role(series, total_rows)
        role_summary[role].append(col_name)

        # Ambil hingga 3 contoh nilai unik (tidak kosong) untuk inspeksi cepat
        sample_values = [
            str(val)[:60] for val in series.dropna().unique()[:3]
        ]

        column_details[col_name] = {
            "dtype": str(series.dtype),
            "role": role,
            "unique_count": int(series.nunique(dropna=True)),
            "sample_values": sample_values,
        }

        # Jika kolom ini adalah datetime, catat rentang tanggalnya (min -> max)
        if role == "datetime":
            parsed_dates = pd.to_datetime(series, errors="coerce", format="mixed").dropna()
            if not parsed_dates.empty:
                date_ranges[col_name] = {
                    "min_date": parsed_dates.min().strftime("%Y-%m-%d"),
                    "max_date": parsed_dates.max().strftime("%Y-%m-%d"),
                    "unique_dates": int(parsed_dates.dt.normalize().nunique()),
                }

    return {
        "row_count": total_rows,
        "column_count": total_cols,
        "role_summary": role_summary,
        "date_ranges": date_ranges,
        "columns": column_details,
    }
