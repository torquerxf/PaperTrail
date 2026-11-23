"""FastAPI dependencies. Routes get their collaborators from here, so tests can override them."""

from functools import lru_cache

from papertrail.core.config import get_settings
from papertrail.ingestion.pipeline import IngestionPipeline
from papertrail.ingestion.storage import LocalDocumentStorage


@lru_cache
def get_storage() -> LocalDocumentStorage:
    return LocalDocumentStorage(get_settings().upload_dir)


@lru_cache
def get_pipeline() -> IngestionPipeline:
    return IngestionPipeline.from_settings(get_settings())
