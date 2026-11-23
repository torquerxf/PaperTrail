import uuid
from datetime import datetime

from pydantic import BaseModel


class UploadResponse(BaseModel):
    document_id: uuid.UUID
    filename: str
    sha256: str
    size_bytes: int
    uploaded_at: datetime
    duplicate: bool
