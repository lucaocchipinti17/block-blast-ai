import os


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
    TRIAL_DURATION_MINUTES = int(os.getenv("TRIAL_DURATION_MINUTES", "30"))
    LICENSE_PRICE_CENTS = int(os.getenv("LICENSE_PRICE_CENTS", "2000"))
    LICENSE_CURRENCY = os.getenv("LICENSE_CURRENCY", "USD").strip().upper() or "USD"
    DOWNLOAD_URL_MACOS = os.getenv("DOWNLOAD_URL_MACOS", "").strip()
    CORS_ALLOWED_ORIGINS = os.getenv(
        "CORS_ALLOWED_ORIGINS",
        "http://127.0.0.1:5173,http://localhost:5173",
    )
    API_LOG_FILE = os.getenv("API_LOG_FILE", "logs/api_requests.jsonl")
    API_LOG_TO_DB = _env_bool("API_LOG_TO_DB", "true")
