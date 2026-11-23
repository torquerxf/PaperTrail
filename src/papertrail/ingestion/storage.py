"""Local file storage for uploaded PDFs.

Layout: <root>/<tenant_id>/<document_id>.pdf with a <document_id>.json sidecar.
Tenants never share a directory, and lookups always need the tenant id, so one
tenant cannot read another tenant's file by guessing a document id.
This stands in for the database and object storage until those are wired up.
"""

import json
import logging
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel

from papertrail.ingestion.metadata import sha256_bytes

logger = logging.getLogger(__name__)


class DocumentNotFound(Exception):
    pass


class StoredDocument(BaseModel):
    document_id: uuid.UUID
    tenant_id: uuid.UUID
    filename: str
    sha256: str
    size_bytes: int
    uploaded_at: datetime


class LocalDocumentStorage:
    def __init__(self, root: Path):
        self.root = Path(root)

    def save(self, tenant_id: uuid.UUID, filename: str, content: bytes) -> tuple[StoredDocument, bool]:
        """Store a file. Returns (record, created); identical content for the same tenant is not stored twice."""
        digest = sha256_bytes(content)
        existing = self._find_by_hash(tenant_id, digest)
        if existing:
            return existing, False

        record = StoredDocument(
            document_id=uuid.uuid4(),
            tenant_id=tenant_id,
            filename=Path(filename).name,  # drop any client-supplied directories
            sha256=digest,
            size_bytes=len(content),
            uploaded_at=datetime.now(timezone.utc),
        )
        tenant_dir = self._tenant_dir(tenant_id)
        tenant_dir.mkdir(parents=True, exist_ok=True)
        self._atomic_write(self.pdf_path(record), content)
        self._atomic_write(self._sidecar_path(tenant_id, record.document_id), record.model_dump_json(indent=2).encode())
        logger.info("Stored document %s for tenant %s", record.document_id, tenant_id)
        return record, True

    def get(self, tenant_id: uuid.UUID, document_id: uuid.UUID) -> StoredDocument:
        sidecar = self._sidecar_path(tenant_id, document_id)
        if not sidecar.exists():
            raise DocumentNotFound(str(document_id))
        return StoredDocument.model_validate_json(sidecar.read_text())

    def pdf_path(self, record: StoredDocument) -> Path:
        return self._tenant_dir(record.tenant_id) / f"{record.document_id}.pdf"

    def _tenant_dir(self, tenant_id: uuid.UUID) -> Path:
        return self.root / str(tenant_id)

    def _sidecar_path(self, tenant_id: uuid.UUID, document_id: uuid.UUID) -> Path:
        return self._tenant_dir(tenant_id) / f"{document_id}.json"

    def _find_by_hash(self, tenant_id: uuid.UUID, digest: str) -> StoredDocument | None:
        tenant_dir = self._tenant_dir(tenant_id)
        if not tenant_dir.exists():
            return None
        for sidecar in tenant_dir.glob("*.json"):
            if json.loads(sidecar.read_text()).get("sha256") == digest:
                return StoredDocument.model_validate_json(sidecar.read_text())
        return None

    @staticmethod
    def _atomic_write(path: Path, data: bytes) -> None:
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_bytes(data)
        os.replace(tmp, path)
