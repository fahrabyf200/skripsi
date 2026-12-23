"""
Script utama untuk menjalankan seluruh Masalah 1 (Pengelolaan Data)
secara berurutan dari Step 1 sampai Step 6:
- Step 1: Data Ingestion & Validasi File
- Step 2: Data Profiling (Deteksi Peran Kolom & Rentang Tanggal)
- Step 3: Data Quality Check (Cek Kesehatan Data Mentah)
- Step 4: Data Preprocessing (Pembersihan & Pemisahan Kolom Non-Analitik)
- Step 5: Data Alignment & Integration (Agregasi Cuaca + LEFT JOIN Sembako)
- Step 6: Verifikasi Akhir Data & Simpan Output ke folder outputs/
"""

import json
from pathlib import Path

from src.data.cleaning_process.ingestion import DatasetValidationError, load_dataset
from src.data.cleaning_process.integrator import (
    DataIntegrationError,
    integrate_datasets,
)
from src.data.cleaning_process.preprocessor import preprocess_dataset
from src.data.cleaning_process.profiler import profile_dataset
from src.data.cleaning_process.quality import check_quality
from src.data.cleaning_process.verifier import save_outputs, verify_data

# Tentukan lokasi folder proyek, data sumber, dan folder output secara dinamis
BASE_DIR = Path(__file__).resolve().parent
SOURCE_DIR = BASE_DIR / "src" / "data" / "source"
OUTPUT_DIR = BASE_DIR / "outputs"

# Lokasi 2 file dataset yang akan diproses
SEMBAKO_PATH = SOURCE_DIR / "indonesia_harga_sembako_inflasi_enriched.csv"
CUACA_PATH = SOURCE_DIR / "idn_weather_daily.csv"


def main() -> None:
    """Menjalankan seluruh pipeline Masalah 1 (Step 1 s.d. Step 6)."""
    try:
        # ==============================================================
        # STEP 1: DATA INGESTION & VALIDASI FILE
        # ==============================================================
        print("=== STEP 1: DATA INGESTION & VALIDASI FILE ===")
        sembako_raw, sembako_meta = load_dataset(SEMBAKO_PATH)
        cuaca_raw, cuaca_meta = load_dataset(CUACA_PATH)
        print(
            f"[OK] Sembako : {sembako_meta['row_count']} baris, "
            f"{sembako_meta['column_count']} kolom"
        )
        print(
            f"[OK] Cuaca   : {cuaca_meta['row_count']} baris, "
            f"{cuaca_meta['column_count']} kolom"
        )

        # ==============================================================
        # STEP 2: DATA PROFILING
        # ==============================================================
        print("\n=== STEP 2: DATA PROFILING ===")
        sembako_profile = profile_dataset(sembako_raw)
        cuaca_profile = profile_dataset(cuaca_raw)
        print(
            f"[OK] Sembako -> datetime={sembako_profile['role_summary']['datetime']}"
        )
        print(f"[OK] Cuaca   -> datetime={cuaca_profile['role_summary']['datetime']}")

        # ==============================================================
        # STEP 3: DATA QUALITY CHECK
        # ==============================================================
        print("\n=== STEP 3: DATA QUALITY CHECK ===")
        sembako_quality = check_quality(sembako_raw, sembako_profile)
        cuaca_quality = check_quality(cuaca_raw, cuaca_profile)
        print(
            f"[OK] Sembako -> missing={sembako_quality['total_missing_cells']}, "
            f"duplikat={sembako_quality['duplicate_row_count']}"
        )
        print(
            f"[OK] Cuaca   -> missing={cuaca_quality['total_missing_cells']}, "
            f"duplikat={cuaca_quality['duplicate_row_count']}"
        )

        # ==============================================================
        # STEP 4: DATA PREPROCESSING
        # ==============================================================
        print("\n=== STEP 4: DATA PREPROCESSING ===")
        sembako_clean, sembako_prep_log = preprocess_dataset(
            sembako_raw, sembako_profile
        )
        cuaca_clean, cuaca_prep_log = preprocess_dataset(cuaca_raw, cuaca_profile)
        print(
            f"[OK] Sembako bersih : {sembako_prep_log['rows_after']} baris, "
            f"{sembako_prep_log['columns_after']} kolom"
        )
        print(
            f"[OK] Cuaca bersih   : {cuaca_prep_log['rows_after']} baris, "
            f"{cuaca_prep_log['columns_after']} kolom"
        )

        # ==============================================================
        # STEP 5: DATA ALIGNMENT & INTEGRATION (SEMBAKO + CUACA)
        # ==============================================================
        print("\n=== STEP 5: DATA ALIGNMENT & INTEGRATION ===")
        integrated_df, integration_log = integrate_datasets(
            main_df=sembako_clean,
            support_df=cuaca_clean,
            main_profile=sembako_profile,
            support_profile=cuaca_profile,
            support_prefix="weather_",
        )
        print(
            f"[OK] Terintegrasi : {integration_log['rows_after_join']} baris x "
            f"{len(integrated_df.columns)} kolom "
            f"(match rate: {integration_log['row_match_rate_pct']}%)"
        )

        # ==============================================================
        # STEP 6: VERIFIKASI AKHIR DATA & SIMPAN OUTPUT
        # ==============================================================
        print("\n=== STEP 6: VERIFIKASI AKHIR DATA ===\n")
        verification_result = verify_data(
            clean_main_df=sembako_clean,
            final_df=integrated_df,
            main_profile=sembako_profile,
            preprocessing_log=sembako_prep_log,
            integration_log=integration_log,
        )
        print(json.dumps(verification_result, indent=2, ensure_ascii=False))

        # Gabungkan seluruh laporan Step 1 s.d. Step 6 menjadi satu dokumen JSON utuh
        full_report = {
            "ingestion": {
                "sembako": sembako_meta,
                "cuaca": cuaca_meta,
            },
            "profiling": {
                "sembako": sembako_profile,
                "cuaca": cuaca_profile,
            },
            "quality_check": {
                "sembako": sembako_quality,
                "cuaca": cuaca_quality,
            },
            "preprocessing": {
                "sembako": sembako_prep_log,
                "cuaca": cuaca_prep_log,
            },
            "integration": integration_log,
            "verification": verification_result,
        }

        saved_paths = save_outputs(
            final_df=integrated_df,
            full_report=full_report,
            output_dir=OUTPUT_DIR,
        )
        print("\n=== OUTPUT RESMI MASALAH 1 TERSIMPAN ===")
        print(f"- Dataset bersih : {saved_paths['dataset_ready_path']}")
        print(f"- Laporan JSON   : {saved_paths['verification_report_path']}")

    except (DatasetValidationError, DataIntegrationError) as err:
        print(f"[GAGAL] {err}")


if __name__ == "__main__":
    main()
