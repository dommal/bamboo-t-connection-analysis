from pathlib import Path

BASE_DIR = Path("/home/dommal/T-connection bamboo")
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"

SUMMARY_WORKBOOK = DATA_DIR / "DM Summary.xlsx"
SUMMARY_SHEET = "all"
SUMMARY_NROWS = 107

BATCH_FILES = [
    DATA_DIR / "Batch 1-3.csv",
    DATA_DIR / "Batch 4.csv",
    DATA_DIR / "Batch 5.csv",
    DATA_DIR / "Batch 6.csv",
    DATA_DIR / "Batch 7.csv",
]

DROP_SLICE_1 = slice(13, 24)
DROP_SLICE_2 = slice(31, None)

FM90_NS = 11.52
FM90_EW = 5.14
G_ACCEL = 9.81
CHARACTERISTIC_DENSITY = 539.9

PLOT_DPI = 300
FIGSIZE_SCATTER = (5, 4)
FIGSIZE_WIDE = (8, 5)

REQUIRED_SUMMARY_COLUMNS = [
    "Max Load [N]",
    "t [mm]",
    "Density [kg/m^3]",
    "D [mm]",
    "h",
    "Ri",
    "Ro",
    "R (centreline)",
    "bolt dia rounded",
    "specimen",
]


def ensure_directories() -> None:
    for path in (BASE_DIR, DATA_DIR, RESULTS_DIR, FIGURES_DIR, TABLES_DIR):
        path.mkdir(parents=True, exist_ok=True)
