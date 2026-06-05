"""Plan B — PFAS-MolFormer package."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]  # d:/PFas
PLAN_B_ROOT = PROJECT_ROOT / "plan_b"
DATA_ROOT = PROJECT_ROOT / "datasets" / "pfas"

PFASSTRUCT_CSV = DATA_ROOT / "comptox_pfasstruct" / "PFASSTRUCT_v6_2026-05-09.csv"
INVITRODB_SQLGZ = DATA_ROOT / "tox21_toxcast" / "invitrodb_v4_3.sql.gz"
TOX21_SDF_ZIP = DATA_ROOT / "tox21_toxcast" / "tox21_10k_data_all.sdf.zip"
GAMA_RESULTS_TXT = DATA_ROOT / "gama_california" / "Table_03_FinalResults.txt"

__all__ = [
    "PROJECT_ROOT",
    "PLAN_B_ROOT",
    "DATA_ROOT",
    "PFASSTRUCT_CSV",
    "INVITRODB_SQLGZ",
    "TOX21_SDF_ZIP",
    "GAMA_RESULTS_TXT",
]
