from pathlib import Path

TASK_NAMES = [
    "NR-AR",
    "NR-AR-LBD",
    "NR-AhR",
    "NR-Aromatase",
    "NR-ER",
    "NR-ER-LBD",
    "NR-PPAR-gamma",
    "SR-ARE",
    "SR-ATAD5",
    "SR-HSE",
    "SR-MMP",
    "SR-p53",
]

DATA_URL = "http://deepchem.io.s3-website-us-west-1.amazonaws.com/datasets/tox21.csv.gz"
DATA_FILENAME = "tox21.csv.gz"
DATA_DIR = Path("data")
OUTPUT_DIR = Path("outputs")
FIGURE_DIR = Path("figures")
REPORT_DIR = Path("reports")

DEFAULT_SPLIT_FRACTIONS = (0.8, 0.1, 0.1)
DEFAULT_SEEDS = [13, 37, 91]
