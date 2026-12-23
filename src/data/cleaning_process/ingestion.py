"""
Step 1 — Data Ingestion & Validasi File Masuk (FR-06 & NFR-05).

Modul ini bertugas sebagai "pintu gerbang" pertama saat dataset masuk ke sistem:
1. Memastikan file benar-benar ada.
2. Memastikan ekstensi file sesuai batasan penelitian (.csv, .xlsx, .xls).
3. Memastikan ukuran file tidak 0 byte dan tidak melebihi batas (NFR-09).
4. Membaca file menjadi DataFrame Pandas.
5. Memastikan isi tabel tidak kosong dan memiliki struktur kolom yang valid.
"""

# Ambil alat 'Path' dari modul bawaan Python 'pathlib' (untuk cek file ada, ekstensi, dan ukuran)
from pathlib import Path

# Ambil alat 'Any' dari modul bawaan Python 'typing' (petunjuk tipe data yang isinya beragam)
from typing import Any

# pandas (dari .venv): library untuk membaca & mengolah tabel CSV/Excel menjadi DataFrame
import pandas as pd

# Daftar ekstensi file yang diperbolehkan sesuai Batasan Penelitian poin 1
ALLOWED_EXTENSIONS: set[str] = {".csv", ".xlsx", ".xls"}


class DatasetValidationError(ValueError):
    """Error khusus yang dilempar jika file dataset gagal validasi."""


def load_dataset(
    file_path: str | Path,
    max_size_mb: float = 50.0,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Memvalidasi dan membaca file dataset CSV atau Excel menjadi DataFrame.

    Parameter:
        file_path   : Lokasi file dataset (bisa berupa string atau objek Path).
        max_size_mb : Batas maksimal ukuran file dalam MB (default 50 MB).

    Mengembalikan:
        tuple berisi (df, metadata):
        - df       : DataFrame Pandas berisi data mentah.
        - metadata : Dictionary berisi informasi ringkas tentang file.
    """
    path = Path(file_path)

    # Validasi 1: Pastikan file ada dan memang berupa file (bukan folder)

    if not path.exists() or not path.is_file():
        raise DatasetValidationError(f"File tidak ditemukan: {path}")


    # Validasi 2: Pastikan ekstensi file adalah .csv, .xlsx, atau .xls

    extension = path.suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise DatasetValidationError(
            f"Format file '{extension}' tidak didukung. "
            f"Gunakan salah satu dari: {sorted(ALLOWED_EXTENSIONS)}"
        )


    # Validasi 3: Cek ukuran file (tidak 0 byte dan tidak melebihi batas)

    file_size_bytes = path.stat().st_size
    if file_size_bytes == 0:
        raise DatasetValidationError(f"File kosong (0 byte): {path.name}")

    file_size_mb = round(file_size_bytes / (1024 * 1024), 2)
    if file_size_mb > max_size_mb:
        raise DatasetValidationError(
            f"Ukuran file terlalu besar ({file_size_mb} MB). "
            f"Batas maksimal adalah {max_size_mb} MB."
        )


    # Validasi 4: Baca file menggunakan Pandas sesuai ekstensinya

    try:
        if extension == ".csv":
            # encoding="utf-8-sig" agar aman jika CSV punya karakter BOM di awal
            df = pd.read_csv(path, encoding="utf-8-sig")
        else:
            # Untuk .xlsx / .xls (memakai library openpyxl di belakang layar)
            df = pd.read_excel(path)
    except Exception as exc:
        raise DatasetValidationError(
            f"Gagal membaca file '{path.name}': {exc}"
        ) from exc


    # Validasi 5: Pastikan tabel tidak kosong dan punya minimal 2 kolom

    if df.empty or len(df) == 0:
        raise DatasetValidationError(
            f"Dataset '{path.name}' tidak memiliki baris data."
        )

    if len(df.columns) < 2:
        raise DatasetValidationError(
            f"Dataset '{path.name}' hanya memiliki {len(df.columns)} kolom. "
            "Minimal dibutuhkan 2 kolom untuk dianalisis."
        )

    # Susun metadata ringkas file untuk dipakai di laporan & tahap berikutnya
    metadata: dict[str, Any] = {
        "file_name": path.name,
        "file_path": str(path.resolve()),
        "extension": extension,
        "file_size_mb": file_size_mb,
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "columns": [str(col) for col in df.columns],
    }

    return df, metadata
