"""Application settings.

This is the only module that reads environment variables. Everything else
receives a `Settings` instance.
"""

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    return int(value) if value else default


@dataclass(frozen=True)
class Settings:
    upload_dir: Path
    max_upload_mb: int
    parser: str
    chunker: str
    chunk_size: int
    chunk_overlap: int


@lru_cache
def get_settings() -> Settings:
    return Settings(
        upload_dir=Path(os.getenv("PAPERTRAIL_UPLOAD_DIR", "data/uploads")),
        max_upload_mb=_env_int("PAPERTRAIL_MAX_UPLOAD_MB", 50),
        parser=os.getenv("PAPERTRAIL_PARSER", "pymupdf"),
        chunker=os.getenv("PAPERTRAIL_CHUNKER", "fixed_size"),
        chunk_size=_env_int("PAPERTRAIL_CHUNK_SIZE", 2000),
        chunk_overlap=_env_int("PAPERTRAIL_CHUNK_OVERLAP", 200),
    )
