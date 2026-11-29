"""Central path config — every path is resolved relative to the repo root,
so the project runs identically on any machine, in Docker, and in CI."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
DASHBOARD_DIR = ROOT / "dashboard"

RAW_PATH = DATA_DIR / "machine_temperature_system_failure.csv"
LABELS_PATH = DATA_DIR / "combined_windows.json"
RESULTS_PATH = DATA_DIR / "scored_results.csv"

MLFLOW_URI = f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
