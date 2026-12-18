from io import BytesIO
import uuid

from fastapi.testclient import TestClient
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from app.main import app


client = TestClient(app)


def _pdf_with_text(text: str = "Allergy: Peanuts. Medication: Metformin.") -> bytes:
    writer = PdfWriter()
    page = writer.add_blank_page(width=200, height=200)
    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })
    font_ref = writer._add_object(font)
    page[NameObject("/Resources")] = DictionaryObject({
        NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref}),
    })
    stream = DecodedStreamObject()
    escaped_text = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream.set_data(f"BT /F1 12 Tf 10 100 Td ({escaped_text}) Tj ET".encode())
    page[NameObject("/Contents")] = writer._add_object(stream)
    output = BytesIO()
    writer.write(output)
    return output.getvalue()


def _token_for(email: str) -> str:
    response = client.post("/api/auth/register", json={
        "email": email,
        "password": "initial-secret",
        "full_name": "Report Test User",
    })
    assert response.status_code == 200, response.text
    return response.json()["access_token"]


def test_report_review_requires_explicit_confirmation_and_is_user_scoped():
    user_a = _token_for(f"report-a-{uuid.uuid4().hex}@example.com")
    user_b = _token_for(f"report-b-{uuid.uuid4().hex}@example.com")
    headers_a = {"Authorization": f"Bearer {user_a}"}
    headers_b = {"Authorization": f"Bearer {user_b}"}
    pdf = _pdf_with_text()

    unauthorized = client.post(
        "/api/reports",
        files={"file": ("report.pdf", pdf, "application/pdf")},
    )
    assert unauthorized.status_code == 401

    upload = client.post(
        "/api/reports",
        headers=headers_a,
        files={"file": ("report.pdf", pdf, "application/pdf")},
    )
    assert upload.status_code == 201, upload.text
    report = upload.json()
    assert report["status"] == "pending_review"
    assert all(not candidate["confirmed"] for candidate in report["candidates"])

    other_user_list = client.get("/api/reports", headers=headers_b)
    assert other_user_list.status_code == 200
    assert other_user_list.json() == []
    cross_user_confirm = client.post(
        f"/api/reports/{report['id']}/confirm",
        headers=headers_b,
        json={"candidate_index": 0},
    )
    assert cross_user_confirm.status_code == 404

    confirmed = client.post(
        f"/api/reports/{report['id']}/confirm",
        headers=headers_a,
        json={"candidate_index": 0},
    )
    assert confirmed.status_code == 200, confirmed.text
    repeated = client.post(
        f"/api/reports/{report['id']}/confirm",
        headers=headers_a,
        json={"candidate_index": 0},
    )
    assert repeated.json()["status"] == "already_confirmed"
    reject_confirmed = client.post(
        f"/api/reports/{report['id']}/reject",
        headers=headers_a,
        json={"candidate_index": 0},
    )
    assert reject_confirmed.status_code == 409
    confirmed_memories = client.get("/api/memory", headers=headers_a).json()
    assert len(confirmed_memories) == 1
    assert confirmed_memories[0]["content"] == "Allergy: Peanuts."

    rejected = client.post(
        f"/api/reports/{report['id']}/reject",
        headers=headers_a,
        json={"candidate_index": 1},
    )
    assert rejected.status_code == 200, rejected.text
    repeated_rejection = client.post(
        f"/api/reports/{report['id']}/reject",
        headers=headers_a,
        json={"candidate_index": 1},
    )
    assert repeated_rejection.json()["status"] == "already_rejected"
    confirm_rejected = client.post(
        f"/api/reports/{report['id']}/confirm",
        headers=headers_a,
        json={"candidate_index": 1},
    )
    assert confirm_rejected.status_code == 409
    cross_user_delete = client.delete(f"/api/reports/{report['id']}", headers=headers_b)
    assert cross_user_delete.status_code == 404
    review = client.get("/api/reports", headers=headers_a).json()[0]
    assert review["status"] == "reviewed"
    assert review["candidates"][0]["confirmed"] is True
    assert review["candidates"][1]["rejected"] is True
    assert len(client.get("/api/memory", headers=headers_a).json()) == 1


def test_report_upload_rejects_non_pdf_and_oversized_content():
    token = _token_for(f"report-invalid-{uuid.uuid4().hex}@example.com")
    headers = {"Authorization": f"Bearer {token}"}

    invalid = client.post(
        "/api/reports",
        headers=headers,
        files={"file": ("report.pdf", b"not a pdf", "application/pdf")},
    )
    assert invalid.status_code == 415

    oversized = client.post(
        "/api/reports",
        headers=headers,
        files={"file": ("report.pdf", b"%PDF-" + b"x" * (5 * 1024 * 1024), "application/pdf")},
    )
    assert oversized.status_code == 413
