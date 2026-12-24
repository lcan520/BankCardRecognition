from dataclasses import dataclass
from pathlib import Path
import os


BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_CANDIDATES = [
    BASE_DIR / "models" / "best_model_v2.keras",
    BASE_DIR / "models" / "final_model_v2.keras",
    BASE_DIR / "models" / "best_model.keras",
    BASE_DIR / "models" / "saved_model_v2",
]


@dataclass(frozen=True)
class Settings:
    model_path: Path | None
    max_upload_bytes: int = 10 * 1024 * 1024  # 10 MB
    input_size: int = 24
    cors_origins: tuple[str, ...] = (
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://localhost:8080",
    )


def resolve_model_path() -> Path | None:
    env_path = os.getenv("BANKCARD_MODEL_PATH")
    if env_path:
        p = Path(env_path).expanduser().resolve()
        if p.exists():
            return p
    for candidate in DEFAULT_MODEL_CANDIDATES:
        if candidate.exists():
            return candidate
    return None


def get_settings() -> Settings:
    return Settings(model_path=resolve_model_path())
