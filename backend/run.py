import os

from app import create_app

app = create_app()


if __name__ == "__main__":
    debug = os.getenv("FLASK_DEBUG", "").strip().lower() in {"1", "true", "yes", "on"}
    use_reloader = os.getenv("FLASK_USE_RELOADER", "").strip().lower() in {"1", "true", "yes", "on"}
    app.run(debug=debug, use_reloader=use_reloader)
