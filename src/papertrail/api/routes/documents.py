import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, File, Header, HTTPException, UploadFile, status

from papertrail.api.deps import get_pipeline, get_storage
from papertrail.api.schemas.document import UploadResponse
from papertrail.core.config import get_settings
from papertrail.ingestion.models import ProcessedDocument
from papertrail.ingestion.parsers import ParserError
from papertrail.ingestion.pipeline import IngestionPipeline
from papertrail.ingestion.storage import DocumentNotFound, LocalDocumentStorage

router = APIRouter(prefix="/documents", tags=["documents"])

TenantId = Annotated[uuid.UUID, Header(alias="X-Tenant-ID", description="Tenant UUID (temporary, until auth exists)")]
PDF_MAGIC = b"%PDF-"


@router.post("/upload", response_model=UploadResponse, status_code=status.HTTP_201_CREATED)
async def upload_document(
    tenant_id: TenantId,
    file: Annotated[UploadFile, File(description="PDF file")],
    storage: Annotated[LocalDocumentStorage, Depends(get_storage)],
) -> UploadResponse:
    max_bytes = get_settings().max_upload_mb * 1024 * 1024
    content = await file.read(max_bytes + 1)
    if len(content) > max_bytes:
        raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, f"File exceeds {max_bytes // (1024 * 1024)} MB")
    if not content.startswith(PDF_MAGIC):
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "File is not a PDF")

    record, created = storage.save(tenant_id, file.filename or "document.pdf", content)
    return UploadResponse(**record.model_dump(exclude={"tenant_id"}), duplicate=not created)


@router.post("/{document_id}/process", response_model=ProcessedDocument)
def process_document(  # sync def: parsing is CPU-bound, so FastAPI runs it in a worker thread
    document_id: uuid.UUID,
    tenant_id: TenantId,
    storage: Annotated[LocalDocumentStorage, Depends(get_storage)],
    pipeline: Annotated[IngestionPipeline, Depends(get_pipeline)],
) -> ProcessedDocument:
    try:
        record = storage.get(tenant_id, document_id)
    except DocumentNotFound:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Document not found") from None
    try:
        return pipeline.run(
            storage.pdf_path(record),
            tenant_id=tenant_id,
            document_id=record.document_id,
            filename=record.filename,
        )
    except ParserError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
