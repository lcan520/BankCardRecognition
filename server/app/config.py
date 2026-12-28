from dataclasses import dataclass
from pathlib import Path
import os


BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_CANDIDATES = [
    BASE_DIR / "models" / "best_model_v3_ensemble.onnx",
    BASE_DIR / "models" / "best_model_v3.onnx",
    BASE_DIR / "models" / "best_model_v3_ensemble.keras",
    BASE_DIR / "models" / "best_model_v3.keras",
    BASE_DIR / "models" / "best_model_v2.keras",
    BASE_DIR / "models" / "final_model_v2.keras",
    BASE_DIR / "models" / "best_model.keras",
    BASE_DIR / "models" / "saved_model_v3",
    BASE_DIR / "models" / "saved_model_v2",
]


DEFAULT_DETECTOR_CANDIDATES = [
    BASE_DIR / "models" / "card_number_detector_v1.onnx",
    BASE_DIR / "models" / "card_number_detector.onnx",
    BASE_DIR / "models" / "card_number_detector_v1.keras",
    BASE_DIR / "models" / "card_number_detector.keras",
]

DEFAULT_STRIP_DETECTOR_CANDIDATES = [
    BASE_DIR / "models" / "pan_strip_detector_v1.onnx",
    BASE_DIR / "models" / "pan_strip_detector.onnx",
    BASE_DIR / "models" / "pan_strip_detector_v1.keras",
    BASE_DIR / "models" / "pan_strip_detector.keras",
]


@dataclass(frozen=True)
class Settings:
    model_path: Path | None
    detector_path: Path | None = None
    strip_detector_path: Path | None = None
    detector_mode: str = "auto"  # "auto" (DL with OpenCV fallback) | "dl" | "opencv"
    use_tta: bool = True
    use_luhn_autocorrect: bool = True
    max_upload_bytes: int = 10 * 1024 * 1024  # 10 MB
    input_size: int = 24
    cors_origins: tuple[str, ...] = (
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://localhost:8080",
    )


def _env_flag(name: str, default: bool = True) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off"}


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


def resolve_detector_path() -> Path | None:
    env_path = os.getenv("BANKCARD_DETECTOR_PATH")
    if env_path:
        p = Path(env_path).expanduser().resolve()
        if p.exists():
            return p
    for candidate in DEFAULT_DETECTOR_CANDIDATES:
        if candidate.exists():
            return candidate
    return None


def resolve_strip_detector_path() -> Path | None:
    env_path = os.getenv("BANKCARD_STRIP_DETECTOR_PATH")
    if env_path:
        p = Path(env_path).expanduser().resolve()
        if p.exists():
            return p
    for candidate in DEFAULT_STRIP_DETECTOR_CANDIDATES:
        if candidate.exists():
            return candidate
    return None


def get_settings() -> Settings:
    mode = os.getenv("BANKCARD_DETECTOR_MODE", "auto").strip().lower()
    if mode not in {"auto", "dl", "opencv"}:
        mode = "auto"
    return Settings(
        model_path=resolve_model_path(),
        detector_path=resolve_detector_path(),
        strip_detector_path=resolve_strip_detector_path(),
        detector_mode=mode,
        use_tta=_env_flag("BANKCARD_USE_TTA", default=True),
        use_luhn_autocorrect=_env_flag("BANKCARD_LUHN_AUTOCORRECT", default=True),
    )
