"""FastAPI app. Run with: uv run uvicorn papertrail.api.main:app --reload"""

import logging

from fastapi import FastAPI

from papertrail.api.routes import documents

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def create_app() -> FastAPI:
    app = FastAPI(title="PaperTrail", version="0.1.0")
    app.include_router(documents.router)

    @app.get("/health", tags=["health"])
    def health() -> dict[str, str]:
        return {"status": "ok"}

    return app


app = create_app()
