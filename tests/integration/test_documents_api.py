import uuid

import pytest
from fastapi.testclient import TestClient

from papertrail.api.deps import get_storage
from papertrail.api.main import app
from papertrail.ingestion.storage import LocalDocumentStorage

TENANT = str(uuid.uuid4())
OTHER_TENANT = str(uuid.uuid4())


@pytest.fixture
def client(tmp_path):
    app.dependency_overrides[get_storage] = lambda: LocalDocumentStorage(tmp_path / "uploads")
    yield TestClient(app)
    app.dependency_overrides.clear()


def upload(client, path, tenant=TENANT):
    with path.open("rb") as f:
        return client.post("/documents/upload", headers={"X-Tenant-ID": tenant},
                           files={"file": (path.name, f, "application/pdf")})


def test_upload_then_process(client, paper_pdf):
    resp = upload(client, paper_pdf)
    assert resp.status_code == 201
    doc_id = resp.json()["document_id"]

    resp = client.post(f"/documents/{doc_id}/process", headers={"X-Tenant-ID": TENANT})
    assert resp.status_code == 200
    body = resp.json()
    assert body["metadata"]["document_id"] == doc_id
    assert body["metadata"]["filename"] == paper_pdf.name
    assert body["metadata"]["chunk_count"] == len(body["chunks"]) > 0
    assert all(c["tenant_id"] == TENANT for c in body["chunks"])


def test_duplicate_upload_returns_same_id(client, paper_pdf):
    first = upload(client, paper_pdf).json()
    second = upload(client, paper_pdf).json()
    assert second["document_id"] == first["document_id"] and second["duplicate"] is True


def test_other_tenant_cannot_process(client, paper_pdf):
    doc_id = upload(client, paper_pdf).json()["document_id"]
    resp = client.post(f"/documents/{doc_id}/process", headers={"X-Tenant-ID": OTHER_TENANT})
    assert resp.status_code == 404


def test_rejects_non_pdf_and_missing_tenant(client, tmp_path):
    txt = tmp_path / "notes.pdf"
    txt.write_text("hello")
    assert upload(client, txt).status_code == 400
    resp = client.post("/documents/upload", files={"file": ("a.pdf", b"%PDF-1.4", "application/pdf")})
    assert resp.status_code == 422


def test_unreadable_pdf_gives_422_without_paths(client, tmp_path):
    bad = tmp_path / "broken.pdf"
    bad.write_bytes(b"%PDF-1.4 broken")
    doc_id = upload(client, bad).json()["document_id"]
    resp = client.post(f"/documents/{doc_id}/process", headers={"X-Tenant-ID": TENANT})
    assert resp.status_code == 422
    assert str(tmp_path) not in resp.text
