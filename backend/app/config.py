import os
from pathlib import Path

from dotenv import load_dotenv


load_dotenv(Path(__file__).resolve().parents[1] / ".env")


def _env_bool(name: str, default: str = "true") -> bool:
    return os.getenv(name, default).strip().lower() in {"1", "true", "yes", "on"}


class Config:
    SECRET_KEY = os.getenv("SECRET_KEY", "dev-change-me")
    SQLALCHEMY_DATABASE_URI = os.getenv(
        "DATABASE_URL",
        "postgresql+psycopg://postgres:postgres@localhost:5432/blockblast_auth",
    )
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    ADMIN_API_SECRET = os.getenv("ADMIN_API_SECRET", "change-me")
    HWID_PEPPER = os.getenv("HWID_PEPPER", "hwid-pepper-change-me")
    ACTIVATION_KEY_PEPPER = os.getenv("ACTIVATION_KEY_PEPPER", "activation-pepper-change-me")
    SESSION_TOKEN_PEPPER = os.getenv("SESSION_TOKEN_PEPPER", "session-pepper-change-me")
    SESSION_TTL_HOURS = int(os.getenv("SESSION_TTL_HOURS", "24"))
    SESSION_LEASE_MINUTES = int(os.getenv("SESSION_LEASE_MINUTES", "20"))
    WEB_SESSION_TTL_HOURS = int(os.getenv("WEB_SESSION_TTL_HOURS", "72"))
    TRIAL_DURATION_MINUTES = int(os.getenv("TRIAL_DURATION_MINUTES", "30"))
    LICENSE_PRICE_CENTS = int(os.getenv("LICENSE_PRICE_CENTS", "2000"))
    LICENSE_CURRENCY = os.getenv("LICENSE_CURRENCY", "USD").strip().upper() or "USD"
    PUBLIC_FRONTEND_URL = os.getenv("PUBLIC_FRONTEND_URL", "http://127.0.0.1:5173").rstrip("/")
    STRIPE_SECRET_KEY = os.getenv("STRIPE_SECRET_KEY", "").strip()
    STRIPE_WEBHOOK_SECRET = os.getenv("STRIPE_WEBHOOK_SECRET", "").strip()
    STRIPE_SUCCESS_URL = os.getenv(
        "STRIPE_SUCCESS_URL",
        f"{PUBLIC_FRONTEND_URL}/dashboard/licenses?checkout=success&session_id={{CHECKOUT_SESSION_ID}}",
    ).strip()
    STRIPE_CANCEL_URL = os.getenv(
        "STRIPE_CANCEL_URL",
        f"{PUBLIC_FRONTEND_URL}/dashboard/purchase?checkout=cancelled",
    ).strip()
    STRIPE_PRODUCT_NAME = os.getenv("STRIPE_PRODUCT_NAME", "Block Blast Solver License").strip()
    DOWNLOAD_URL_MACOS = os.getenv("DOWNLOAD_URL_MACOS", "").strip()
    CORS_ALLOWED_ORIGINS = os.getenv(
        "CORS_ALLOWED_ORIGINS",
        "http://127.0.0.1:5173,http://localhost:5173",
    )
    API_LOG_FILE = os.getenv("API_LOG_FILE", "logs/api_requests.jsonl")
    API_LOG_TO_DB = _env_bool("API_LOG_TO_DB", "true")
