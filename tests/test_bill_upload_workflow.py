"""Tests for Bill vs. Random Image Validation, Silent Employee Upload, and HR Admin Per-Employee Spaces."""
from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from hrassist import auth, bill_validator, cloud_app, neon_persistence, workspace_store

# Minimal valid 1x1 PNG header + payload (>= 64 bytes)
FAKE_PNG_BYTES = (
    b"\x89PNG\r\n\x1a\n"
    b"\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde"
    b"\x00\x00\x00\x0cIDATx\x9cc`\x00\x00\x00\x02\x00\x01H\xaf\xa4q"
    b"\x00\x00\x00\x00IEND\xaeB`\x82"
    + b"\x00" * 32
)


def _valid_mh_gstin() -> str:
    prefix = "27AAACT3957G1Z"
    return prefix + bill_validator._gstin_checksum_char(prefix)


def _setup_isolated_app(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("AUTH_SECRET", "bill-workflow-test-secret")
    monkeypatch.setenv("ADMIN_SIGNUP_CODE", "BILL-ADM-99")
    auth_store = auth.AuthStore(sqlite_path=tmp_path / "auth.db", force_sqlite=True)
    ws_store = workspace_store.WorkspaceStore(sqlite_path=tmp_path / "ws.db", force_sqlite=True)
    db_store = neon_persistence.NeonPersistenceStore(sqlite_path=tmp_path / "persist.db", force_sqlite=True)
    monkeypatch.setattr(auth, "_default_auth_store", auth_store)
    monkeypatch.setattr(workspace_store, "_default_workspace_store", ws_store)
    bill_validator.clear_validated_bills()
    bill_validator._SEEN_BILLS.clear()
    orig_rt = cloud_app.rt
    cloud_app.rt = cloud_app.CloudRuntime(db_store=db_store)
    return orig_rt, auth_store, ws_store


def _signup_client(email: str, name: str, role: str = "employee", dept: str = "Engineering") -> tuple[TestClient, dict]:
    c = TestClient(cloud_app.app, raise_server_exceptions=False)
    payload = {
        "email": email,
        "password": "StrongPassword#2026",
        "full_name": name,
        "role": role,
        "department": dept,
    }
    if role == "admin":
        payload["admin_code"] = "BILL-ADM-99"
    r = c.post("/auth/signup", json=payload)
    assert r.status_code == 200, r.text
    return c, r.json()["user"]


def test_bill_upload_returns_only_submission_ack_and_blocks_unsafe_files(tmp_path: Path, monkeypatch):
    orig_rt, _, _ = _setup_isolated_app(tmp_path, monkeypatch)
    try:
        adm, _ = _signup_client("hr@billtest.co", "HR Admin", role="admin", dept="HR")
        emp, _ = _signup_client("ananya@billtest.co", "Ananya Rao", role="employee", dept="Sales")

        # 1. Automated sample validator is disabled (410 Gone)
        r_sample = adm.post("/reimbursements/validate-sample", json={"sample_id": "genuine_hotel"})
        assert r_sample.status_code == 410

        # 2. Unsafe file types (.svg, .html) and empty files are rejected and never saved
        r_svg = emp.post(
            "/reimbursements/validate",
            files={"file": ("evil.svg", b"<svg onload=alert(1)></svg>", "image/svg+xml")},
            data={"city": "Mumbai"},
        )
        assert r_svg.status_code == 400

        r_html = emp.post(
            "/reimbursements/validate",
            files={"file": ("page.html", b"<html><body>bad</body></html>", "text/html")},
            data={"city": "Mumbai"},
        )
        assert r_html.status_code == 400

        r_empty = emp.post(
            "/reimbursements/validate",
            files={"file": ("empty.png", b"", "image/png")},
            data={"city": "Mumbai"},
        )
        assert r_empty.status_code == 400

        assert emp.get("/me/workspace").json()["claims"] == []
        assert adm.get("/admin/reimbursements/validations").json()["validations"] == []

        # 3. Uploading an image returns ONLY a submission acknowledgement (validator disabled — no forensic output)
        r_ok = emp.post(
            "/reimbursements/validate",
            files={"file": ("hotel_receipt.png", FAKE_PNG_BYTES, "image/png")},
            data={"city": "Mumbai", "note": "Client trip hotel bill"},
        )
        assert r_ok.status_code == 200, r_ok.text
        ack = r_ok.json()
        assert ack["bill_uploaded"] is True
        assert ack["status"] == "PENDING"
        assert ack["filename"] == "hotel_receipt.png"
        assert ack["employee_message"] == "Submitted bill."
        assert ack["message"] == "Submitted bill."
        assert "forensic_checks" not in ack
        assert "authenticity_score" not in ack
        assert "calculation" not in ack
        assert "verdict" not in ack
    finally:
        cloud_app.rt = orig_rt


def test_uploaded_bill_image_visible_to_hr_admin_with_approve_reject_workflow(tmp_path: Path, monkeypatch):
    orig_rt, _, _ = _setup_isolated_app(tmp_path, monkeypatch)
    try:
        anon = TestClient(cloud_app.app, raise_server_exceptions=False)
        adm, _ = _signup_client("hr2@billtest.co", "HR Admin", role="admin", dept="HR")
        emp1, u1 = _signup_client("rohan@billtest.co", "Rohan Mehta", role="employee", dept="Engineering")
        emp2, u2 = _signup_client("meera@billtest.co", "Meera Nair", role="employee", dept="Product")

        assert adm.patch(f"/admin/users/{u1['uid']}/grade", json={"employee_grade": "L3"}).status_code == 200
        assert adm.patch(f"/admin/users/{u2['uid']}/grade", json={"employee_grade": "L4"}).status_code == 200

        # 1. Rohan uploads a PNG bill image
        r1 = emp1.post(
            "/reimbursements/validate",
            files={"file": ("taj_receipt.png", FAKE_PNG_BYTES, "image/png")},
            data={"city": "Mumbai", "note": "2 nights client stay"},
        )
        assert r1.status_code == 200, r1.text
        d1 = r1.json()
        vid1 = d1["validation_id"]
        assert d1["employee_message"] == "Submitted bill."
        assert d1["status"] == "PENDING"

        # 2. Meera uploads a text receipt
        bill2 = b"OBEROI MUMBAI\nBusiness Lunch : Rs 1,200.00\nGrand Total : Rs 1,260.00\n"
        r2 = emp2.post(
            "/reimbursements/validate",
            files={"file": ("oberoi_lunch.txt", bill2, "text/plain")},
            data={"city": "Mumbai"},
        )
        assert r2.status_code == 200, r2.text
        vid2 = r2.json()["validation_id"]

        # 3. Admin uploads a second bill on behalf of Rohan -> lands in Rohan's space
        bill3 = b"UBER INDIA\nAirport Transfer Cab : Rs 850.00\n"
        r3 = adm.post(
            "/reimbursements/validate",
            files={"file": ("uber_airport.txt", bill3, "text/plain")},
            data={"city": "Mumbai", "employee_id": u1["uid"]},
        )
        assert r3.status_code == 200, r3.text

        # 4. HR Admin sees both employee spaces, counts, and image file URLs
        adm_res = adm.get("/admin/reimbursements/validations")
        assert adm_res.status_code == 200
        body = adm_res.json()
        assert body["validator_disabled"] is True
        assert body["counts"] == {"total": 3, "pending": 3, "approved": 0, "rejected": 0}
        spaces = {s["user_email"]: s for s in body["employee_spaces"]}
        assert set(spaces.keys()) == {"rohan@billtest.co", "meera@billtest.co"}

        rohan_sp = spaces["rohan@billtest.co"]
        assert rohan_sp["user_name"] == "Rohan Mehta"
        assert rohan_sp["employee_grade"] == "L3"
        assert rohan_sp["bill_count"] == 2
        assert rohan_sp["pending_count"] == 2
        assert {b["filename"] for b in rohan_sp["bills"]} == {"taj_receipt.png", "uber_airport.txt"}

        rohan_png_bill = next(b for b in rohan_sp["bills"] if b["validation_id"] == vid1)
        assert rohan_png_bill["has_file"] is True
        assert rohan_png_bill["is_image"] is True
        assert rohan_png_bill["file_url"] == f"/admin/reimbursements/validations/{vid1}/file"
        assert rohan_png_bill["note"] == "2 nights client stay"

        # 5. Uploaded image bytes are served to HR Admin and blocked for employees/anonymous
        f_adm = adm.get(f"/admin/reimbursements/validations/{vid1}/file")
        assert f_adm.status_code == 200
        assert f_adm.content == FAKE_PNG_BYTES
        assert f_adm.headers["content-type"].startswith("image/png")
        assert f_adm.headers.get("x-content-type-options") == "nosniff"
        assert emp1.get(f"/admin/reimbursements/validations/{vid1}/file").status_code == 403
        assert anon.get(f"/admin/reimbursements/validations/{vid1}/file").status_code == 401

        # 6. HR Admin approves Rohan's bill and rejects Meera's bill; employees cannot decide (403)
        assert emp1.post(f"/admin/reimbursements/validations/{vid1}/decision", json={"decision": "APPROVED"}).status_code == 403
        assert adm.post(f"/admin/reimbursements/validations/{vid1}/decision", json={"decision": "MAYBE"}).status_code == 400
        assert adm.post("/admin/reimbursements/validations/VAL-NOPE99/decision", json={"decision": "APPROVED"}).status_code == 404

        dec1 = adm.post(
            f"/admin/reimbursements/validations/{vid1}/decision",
            json={"decision": "APPROVED", "reviewer_remark": "Receipt verified for payout"},
        )
        assert dec1.status_code == 200, dec1.text
        assert dec1.json()["bill"]["status"] == "APPROVED"
        assert dec1.json()["bill"]["reviewer_remark"] == "Receipt verified for payout"

        dec2 = adm.post(
            f"/admin/reimbursements/validations/{vid2}/decision",
            json={"decision": "REJECTED", "reviewer_remark": "Missing itemized details"},
        )
        assert dec2.status_code == 200, dec2.text
        assert dec2.json()["bill"]["status"] == "REJECTED"

        # 7. Counts & status filters reflect HR decisions
        all_after = adm.get("/admin/reimbursements/validations").json()
        assert all_after["counts"] == {"total": 3, "pending": 1, "approved": 1, "rejected": 1}
        only_app = adm.get("/admin/reimbursements/validations?status=APPROVED").json()
        assert [b["validation_id"] for b in only_app["validations"]] == [vid1]
        only_rej = adm.get("/admin/reimbursements/validations?status=REJECTED").json()
        assert [b["validation_id"] for b in only_rej["validations"]] == [vid2]

        # 8. Employees see only their own bills + updated HR status/remarks in /me/workspace
        rohan_claims = {c["validation_id"]: c for c in emp1.get("/me/workspace").json()["claims"]}
        assert len(rohan_claims) == 2
        assert rohan_claims[vid1]["status"] == "APPROVED"
        assert rohan_claims[vid1]["reviewer_remark"] == "Receipt verified for payout"

        meera_claims = emp2.get("/me/workspace").json()["claims"]
        assert len(meera_claims) == 1
        assert meera_claims[0]["status"] == "REJECTED"
        assert meera_claims[0]["reviewer_remark"] == "Missing itemized details"
    finally:
        cloud_app.rt = orig_rt
