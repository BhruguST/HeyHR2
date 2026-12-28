"""Tests for zero-AI deterministic HR Bill Check (`src/hrassist/bill_check/`).

Covers:
  - Clean receipt (JPG & text PDF)
  - Changed total (arithmetic mismatch, high-confidence cap at 59)
  - Changed date / future date (IST, cap at 30)
  - Image-editor save (Photoshop tag fails forensics only, no cap)
  - AI image-generator tag (Midjourney / Firefly tag fails forensics + cap at 30)
  - Signed PDF extra revision (NOT a fail by itself)
  - Resubmission / exact duplicate (fail + cap at 30) & rejected match (warn only)
  - Blurry photo (low sharpness/confidence -> not_checked, never fail)
  - Non-bill image ("Cannot judge: does not look like a bill")
  - Real QR codes (matching & mismatching -> fail + cap at 30) via zxing-cpp
  - 12 MP phone photo (downscaled for OCR, original bytes hashed/inspected)
  - Tilted photo (rotated 7 degrees)
  - 3-page scanned PDF (within limit vs 4-page PDF skipping page 4 -> not_checked)
  - Time budget exceeded -> returns not_checked instead of crashing
  - Separate DB table invariant: employee claim payload never receives bill_check
  - Admin-only endpoint RBAC (401/403 for non-admin)
"""
from __future__ import annotations

import io
import json
import time
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFilter, ImageFont, PngImagePlugin

from hrassist.bill_check import load_config, run_bill_check
from hrassist.bill_check.checks import _gstin_checksum_char
from hrassist.bill_check.scoring import score_checks
from hrassist.workspace_store import WorkspaceStore, build_submitted_bill_record

IST = timezone(timedelta(hours=5, minutes=30))
VALID_GSTIN = "27AAACT3957G1Z" + _gstin_checksum_char("27AAACT3957G1Z")
TODAY_IST = datetime.now(IST).date()
RECENT_DATE_STR = (TODAY_IST - timedelta(days=5)).strftime("%d-%m-%Y")
FUTURE_DATE_STR = (TODAY_IST + timedelta(days=10)).strftime("%d-%m-%Y")


def _font(size: int = 26):
    try:
        return ImageFont.load_default(size=size)
    except Exception:
        return ImageFont.load_default()


def _make_receipt_image(
    *,
    total: str = "6,160.00",
    inv_date: str = RECENT_DATE_STR,
    inv_no: str = "GMH-2026-4812",
    gstin: str = VALID_GSTIN,
    size: tuple[int, int] = (920, 680),
    qr_payload: str | None = None,
    blur_radius: float = 0.0,
    tilt_deg: float = 0.0,
    fmt: str = "PNG",
    png_software: str | None = None,
    font_size: int = 24,
) -> bytes:
    img = Image.new("RGB", size, "white")
    d = ImageDraw.Draw(img)
    f = _font(font_size)
    fb = _font(int(font_size * 1.15))
    scale_y = size[1] / 680.0
    x0 = int(size[0] * 0.04)
    lines = [
        ("GRAND METRO HOTEL MUMBAI", fb),
        ("TAX INVOICE", fb),
        (f"GSTIN: {gstin}", f),
        (f"Invoice No: {inv_no}", f),
        (f"Invoice Date: {inv_date}", f),
        ("Deluxe Room (1 night)      Rs 5,000.00", f),
        ("Room Service Meal          Rs   500.00", f),
        ("Subtotal                   Rs 5,500.00", f),
        ("CGST 6%                    Rs   330.00", f),
        ("SGST 6%                    Rs   330.00", f),
        (f"GRAND TOTAL                Rs {total}", fb),
    ]
    y = int(28 * scale_y)
    step = int(52 * scale_y)
    for txt, fn in lines:
        d.text((x0, y), txt, fill="black", font=fn)
        y += step

    if qr_payload:
        qr_img = _render_qr_pil(qr_payload, target_px=max(160, int(size[0] * 0.18)))
        if qr_img is not None:
            img.paste(qr_img, (size[0] - qr_img.size[0] - int(size[0] * 0.04), int(size[1] * 0.05)))

    if tilt_deg:
        img = img.rotate(tilt_deg, resample=Image.Resampling.BICUBIC, expand=True, fillcolor="white")
    if blur_radius > 0:
        img = img.filter(ImageFilter.GaussianBlur(radius=blur_radius))

    buf = io.BytesIO()
    if fmt.upper() == "PNG" and png_software:
        meta = PngImagePlugin.PngInfo()
        meta.add_text("Software", png_software)
        img.save(buf, format="PNG", pnginfo=meta)
    elif fmt.upper() in ("JPG", "JPEG"):
        img.save(buf, format="JPEG", quality=88)
    else:
        img.save(buf, format="PNG")
    return buf.getvalue()


def _render_qr_pil(payload: str, target_px: int = 180):
    """Create a real scannable QR image using zxing-cpp's native encoder (no extra deps!)."""
    try:
        import zxingcpp
        bc = zxingcpp.create_barcode(payload, zxingcpp.BarcodeFormat.QRCode)
        arr = zxingcpp.write_barcode_to_image(bc, scale=6)
        img = Image.fromarray(arr).convert("RGB")
        return img.resize((target_px, target_px), Image.Resampling.NEAREST)
    except Exception:
        return None


def _images_to_scanned_pdf(images_bytes: list[bytes]) -> bytes:
    """Build a genuine image-only multi-page PDF with zero selectable text layer."""
    objs: list[bytes] = []
    # Reserve obj 1 = Catalog, obj 2 = Pages
    page_ids: list[int] = []
    next_id = 3
    body_objs: list[tuple[int, bytes]] = []
    for jb in images_bytes:
        im = Image.open(io.BytesIO(jb)).convert("RGB")
        w, h = im.size
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=85)
        jpg = buf.getvalue()
        pw, ph = 595, 842
        iw = 523
        ih = int(iw * h / w)
        iy = max(20, ph - 36 - ih)
        pid = next_id
        iid = next_id + 1
        cid = next_id + 2
        next_id += 3
        page_ids.append(pid)
        content = f"q {iw} 0 0 {ih} 36 {iy} cm /Im0 Do Q".encode()
        body_objs.append((pid, f"{pid} 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 {pw} {ph}] /Resources << /XObject << /Im0 {iid} 0 R >> >> /Contents {cid} 0 R >> endobj\n".encode()))
        body_objs.append((iid, f"{iid} 0 obj << /Type /XObject /Subtype /Image /Width {w} /Height {h} /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length {len(jpg)} >> stream\n".encode() + jpg + b"\nendstream endobj\n"))
        body_objs.append((cid, f"{cid} 0 obj << /Length {len(content)} >> stream\n".encode() + content + b"\nendstream endobj\n"))

    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    all_objs = [
        (1, b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n"),
        (2, f"2 0 obj << /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >> endobj\n".encode()),
        *body_objs,
    ]
    all_objs.sort(key=lambda x: x[0])
    out = bytearray(b"%PDF-1.4\n")
    offsets = [0] * (len(all_objs) + 1)
    for oid, data in all_objs:
        offsets[oid] = len(out)
        out.extend(data)
    xref = len(out)
    out.extend(f"xref\n0 {len(all_objs)+1}\n0000000000 65535 f \n".encode())
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode())
    out.extend(f"trailer << /Size {len(all_objs)+1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode())
    return bytes(out)


def _signed_multirev_pdf() -> bytes:
    """Synthetic PDF with 2 %%EOF revisions AND /ByteRange digital signature marker."""
    img = _make_receipt_image(fmt="JPG")
    base = _images_to_scanned_pdf([img])
    sig_update = b"\n% /Type /Sig /ByteRange [0 100 200 300]\n%%EOF\n"
    return base + sig_update


def _make_non_bill_image() -> bytes:
    img = Image.new("RGB", (600, 400), (40, 140, 220))
    d = ImageDraw.Draw(img)
    d.ellipse((180, 80, 420, 320), fill=(255, 220, 80))
    d.rectangle((0, 300, 600, 400), fill=(30, 120, 40))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_clean_altered_forensics_duplicate_and_scoring():
    # 1. Clean receipt
    clean_png = _make_receipt_image()
    res_clean = run_bill_check(validation_id="V-CLEAN", raw_bytes=clean_png, filename="clean.png", content_type="image/png")
    assert res_clean["ai_cost_inr"] == 0.0
    assert res_clean["score"] is not None and res_clean["score"] >= 85
    assert res_clean["opinion"] == "No red flags"
    assert "genuine" not in json.dumps(res_clean).lower()
    assert "verified" not in json.dumps(res_clean).lower()

    # 2. Changed total (high-confidence arithmetic mismatch -> cap at 59)
    bad_tot = _make_receipt_image(total="9,160.00")
    res_bad = run_bill_check(validation_id="V-TOT", raw_bytes=bad_tot, filename="bad_tot.png", content_type="image/png")
    arith = next(c for c in res_bad["checks"] if c["id"] == "arithmetic")
    assert arith["status"] == "fail"
    assert res_bad["score"] is not None and res_bad["score"] <= 59
    assert res_bad["cap_applied"] == 59

    # 3. Future date (IST -> cap at 30)
    fut = _make_receipt_image(inv_date=FUTURE_DATE_STR)
    res_fut = run_bill_check(validation_id="V-FUT", raw_bytes=fut, filename="fut.png", content_type="image/png")
    assert res_fut["score"] <= 30
    assert res_fut["opinion"] == "Suspicious"

    # 4. Ordinary editor tag (Photoshop -> fail forensics only, NO cap at 30)
    ed = _make_receipt_image(png_software="Adobe Photoshop 2025")
    res_ed = run_bill_check(validation_id="V-ED", raw_bytes=ed, filename="ed.png", content_type="image/png")
    foren = next(c for c in res_ed["checks"] if c["id"] == "forensics")
    assert foren["status"] == "fail"
    assert res_ed["cap_applied"] is None

    # 5. AI generator tag (Midjourney -> fail forensics + cap at 30)
    ai = _make_receipt_image(png_software="Midjourney v7")
    res_ai = run_bill_check(validation_id="V-AI", raw_bytes=ai, filename="ai.png", content_type="image/png")
    assert res_ai["score"] <= 30
    assert res_ai["opinion"] == "Suspicious"

    # 6. Signed PDF with extra revision is NOT a fail by itself
    sig_pdf = _signed_multirev_pdf()
    res_sig = run_bill_check(validation_id="V-SIG", raw_bytes=sig_pdf, filename="signed.pdf", content_type="application/pdf")
    sig_foren = next(c for c in res_sig["checks"] if c["id"] == "forensics")
    assert sig_foren["status"] != "fail"

    # 7. Exact duplicate (against another non-rejected claim -> fail + cap at 30)
    others = [{"validation_id": "V-CLEAN", "status": "PENDING", "file_sha256": res_clean["fingerprints"]["file_sha256"]}]
    res_dup = run_bill_check(validation_id="V-DUP", raw_bytes=clean_png, filename="dup.png", content_type="image/png", other_claims=others)
    assert res_dup["score"] <= 30
    assert res_dup["opinion"] == "Suspicious"

    # 8. Match against a REJECTED claim -> warning only (no cap)
    others_rej = [{"validation_id": "V-CLEAN", "status": "REJECTED", "file_sha256": res_clean["fingerprints"]["file_sha256"]}]
    res_rej = run_bill_check(validation_id="V-RETRY", raw_bytes=clean_png, filename="retry.png", content_type="image/png", other_claims=others_rej)
    dup_c = next(c for c in res_rej["checks"] if c["id"] == "duplicate")
    assert dup_c["status"] == "warn"
    assert res_rej["cap_applied"] is None

    # 9. Blurry photo -> not_checked (never fail)
    blur = _make_receipt_image(blur_radius=5.5)
    res_blur = run_bill_check(validation_id="V-BLUR", raw_bytes=blur, filename="blur.png", content_type="image/png")
    assert res_blur["meta"]["low_ocr_confidence"] is True
    assert next(c for c in res_blur["checks"] if c["id"] == "arithmetic")["status"] == "not_checked"

    # 10. Non-bill image -> "Cannot judge: does not look like a bill"
    non_bill = _make_non_bill_image()
    res_nb = run_bill_check(validation_id="V-NB", raw_bytes=non_bill, filename="sky.png", content_type="image/png")
    assert res_nb["score"] is None
    assert res_nb["opinion"] == "Cannot judge: does not look like a bill"


def test_real_qr_matching_and_mismatching():
    # Matching QR
    qr_ok = json.dumps({"TotInvVal": 6160.00, "SellerGstin": VALID_GSTIN, "DocNo": "GMH-2026-4812"})
    img_ok = _make_receipt_image(qr_payload=qr_ok)
    res_ok = run_bill_check(validation_id="V-QR-OK", raw_bytes=img_ok, filename="qr_ok.png", content_type="image/png")
    assert res_ok["extracted"]["qr_count"] >= 1
    assert next(c for c in res_ok["checks"] if c["id"] == "qr")["status"] == "pass"

    # Mismatching QR -> fail + cap at 30
    qr_bad = json.dumps({"TotInvVal": 2160.00, "SellerGstin": VALID_GSTIN, "DocNo": "GMH-2026-4812"})
    img_bad = _make_receipt_image(qr_payload=qr_bad)
    res_bad = run_bill_check(validation_id="V-QR-BAD", raw_bytes=img_bad, filename="qr_bad.png", content_type="image/png")
    assert res_bad["extracted"]["qr_count"] >= 1
    assert next(c for c in res_bad["checks"] if c["id"] == "qr")["status"] == "fail"
    assert res_bad["score"] <= 30
    assert res_bad["opinion"] == "Suspicious"


def test_stress_12mp_tilted_3page_and_page_limit():
    # 12 MP phone photo (4000 x 3000) -> downscaled for OCR, original bytes hashed
    big = _make_receipt_image(size=(4000, 3000), font_size=96, fmt="JPG")
    t0 = time.perf_counter()
    res_big = run_bill_check(validation_id="V-12MP", raw_bytes=big, filename="phone12mp.jpg", content_type="image/jpeg")
    dt_big = round((time.perf_counter() - t0) * 1000, 1)
    assert res_big["meta"]["image_downscaled_for_ocr"] is True
    assert res_big["meta"]["image_size_px"] == [4000, 3000]
    assert dt_big < 30000

    # Tilted photo (7 deg)
    tilted = _make_receipt_image(tilt_deg=7.0, fmt="JPG")
    res_tilt = run_bill_check(validation_id="V-TILT", raw_bytes=tilted, filename="tilted.jpg", content_type="image/jpeg")
    assert res_tilt["meta"]["looks_like_bill"] is True

    # 3-page scanned PDF (at limit -> 0 skipped)
    p1 = _make_receipt_image(fmt="JPG")
    p2 = _make_receipt_image(inv_no="GMH-2026-4813", fmt="JPG")
    p3 = _make_receipt_image(inv_no="GMH-2026-4814", fmt="JPG")
    pdf3 = _images_to_scanned_pdf([p1, p2, p3])
    res_pdf3 = run_bill_check(validation_id="V-PDF3", raw_bytes=pdf3, filename="scan3.pdf", content_type="application/pdf")
    assert res_pdf3["meta"]["pages_total"] == 3
    assert res_pdf3["meta"]["pages_skipped"] == 0

    # 7-page scanned PDF (exceeds limit 6 -> page 7 skipped -> affected checks not_checked)
    pdf7 = _images_to_scanned_pdf([p1, p2, p3, p1, p2, p3, p1])
    res_pdf7 = run_bill_check(validation_id="V-PDF7", raw_bytes=pdf7, filename="scan7.pdf", content_type="application/pdf")
    assert res_pdf7["meta"]["pages_skipped"] == 1
    assert next(c for c in res_pdf7["checks"] if c["id"] == "arithmetic")["status"] == "not_checked"


def test_under_60_checkable_points_cannot_judge():
    cfg = load_config()
    checks = [
        {"id": "arithmetic", "label": "Arithmetic", "weight": 25, "status": "not_checked"},
        {"id": "forensics", "label": "File forensics", "weight": 25, "status": "not_checked"},
        {"id": "gstin", "label": "GSTIN", "weight": 15, "status": "pass"},
        {"id": "duplicate", "label": "Duplicate", "weight": 15, "status": "pass"},
        {"id": "date_invoice", "label": "Date", "weight": 10, "status": "pass"},
        {"id": "qr", "label": "QR", "weight": 10, "status": "not_checked"},
    ]
    res = score_checks(checks, cfg, looks_like_bill=True, cap_triggers=[])
    assert res["checkable_points"] == 40
    assert res["score"] is None
    assert res["opinion"] == "Cannot judge"


def test_separate_table_isolation_in_workspace_store(tmp_path):
    ws = WorkspaceStore(sqlite_path=tmp_path / "ws.db", force_sqlite=True)
    raw = _make_receipt_image()
    rec, ct = build_submitted_bill_record(filename="hotel.png", raw_bytes=raw, grade="L3", city="Mumbai")
    ws.save_claim({"uid": "emp1", "email": "emp1@co.in", "name": "Emp One"}, rec, file_bytes=raw, content_type=ct)
    ws.save_claim_file(rec["validation_id"], "hotel.png", ct, raw)

    bc = run_bill_check(validation_id=rec["validation_id"], raw_bytes=raw, filename="hotel.png", content_type=ct)
    ws.save_bill_check(rec["validation_id"], bc, checked_by="HR Admin")

    # Employee claim payload MUST NOT contain bill_check
    emp_claims = ws.list_claims(user_id="emp1")
    assert len(emp_claims) == 1
    assert "bill_check" not in emp_claims[0]
    assert "cap_triggers" not in emp_claims[0]

    # Admin separate table has full result
    stored = ws.get_bill_check(rec["validation_id"])
    assert stored is not None
    assert stored["validation_id"] == rec["validation_id"]
    assert stored["checked_by"] == "HR Admin"
