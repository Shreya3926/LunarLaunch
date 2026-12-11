import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT_DIR / "models"
SRC_DIR = ROOT_DIR / "src"


def model_path(name):
    return MODEL_DIR / name


def add_src_to_path():
    src_path = str(SRC_DIR)
    if src_path not in sys.path:
        sys.path.insert(0, src_path)
