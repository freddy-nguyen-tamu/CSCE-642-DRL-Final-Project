from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
CONFIG_DIR = PROJECT_ROOT / "configs"


def ensure_project_directories():
    """Create runtime directories and preserve a stable layout."""
    for path in [
        DATA_DIR,
        MODELS_DIR,
        RESULTS_DIR,
    ]:
        path.mkdir(parents=True, exist_ok=True)
