import click
from flask import Flask, request
from werkzeug.security import generate_password_hash

from .config import Config
from .extensions import db
from .request_logging import init_request_logging
from .routes import api_bp


def create_app() -> Flask:
    """Flask application factory."""
    app = Flask(__name__)
    app.config.from_object(Config)

    db.init_app(app)
    init_request_logging(app)
    # Ensure all models are imported before create_all/init-db.
    from . import models as _models  # noqa: F401
    app.register_blueprint(api_bp)

    @app.after_request
    def add_cors_headers(response):  # type: ignore[no-untyped-def]
        allowed_origins = {
            origin.strip()
            for origin in str(app.config.get("CORS_ALLOWED_ORIGINS", "")).split(",")
            if origin.strip()
        }
        origin = request.headers.get("Origin", "")
        if "*" in allowed_origins:
            response.headers["Access-Control-Allow-Origin"] = "*"
        elif origin in allowed_origins:
            response.headers["Access-Control-Allow-Origin"] = origin
            response.headers["Vary"] = "Origin"
        response.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization, X-Admin-Secret"
        response.headers["Access-Control-Allow-Methods"] = "GET, POST, PATCH, DELETE, OPTIONS"
        return response

    @app.cli.command("init-db")
    def init_db_command() -> None:
        """Create all database tables from SQLAlchemy models."""
        db.create_all()
        print("Database tables created.")

    @app.cli.command("bootstrap-admin")
    @click.option("--login", default="admin", show_default=True, help="Admin login identifier.")
    @click.option("--password", default="admin", show_default=True, help="Admin password.")
    def bootstrap_admin_command(login: str, password: str) -> None:
        """Create or update the built-in local admin account."""
        from .models import User

        db.create_all()
        clean_login = login.strip().lower()
        if not clean_login or not password:
            raise click.ClickException("login and password are required.")

        user = User.query.filter_by(email=clean_login).first()
        if user is None:
            user = User(
                email=clean_login,
                password_hash=generate_password_hash(password),
                role="admin",
                is_active=True,
                email_confirmed=True,
            )
            db.session.add(user)
            action = "created"
        else:
            user.password_hash = generate_password_hash(password)
            user.role = "admin"
            user.is_active = True
            user.email_confirmed = True
            action = "updated"

        db.session.commit()
        print(f"Admin account {action}: {clean_login}")

    return app
