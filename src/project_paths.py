from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "results"


def resolve_model_path(value):
    path = Path(value)
    if path.is_absolute():
        return path
    if path.parts and path.parts[0].lower() == "models":
        return ROOT_DIR / path
    return MODEL_DIR / path


def resolve_output_path(value):
    path = Path(value)
    if path.is_absolute():
        return path
    if path.parent == Path("."):
        return RESULTS_DIR / path
    return ROOT_DIR / path


def ensure_new_checkpoint(value):
    path = resolve_model_path(value)
    checkpoint = path if path.suffix.lower() == ".zip" else path.with_suffix(".zip")
    if checkpoint.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing model checkpoint: {checkpoint}"
        )
