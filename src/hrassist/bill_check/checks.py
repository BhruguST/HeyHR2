"""The 6 deterministic, zero-AI HR bill checks."""
from __future__ import annotations

import base64
import json
import re
from datetime import date, datetime, timedelta, timezone
from typing import Any

from .extraction import ExtractedBill

IST = timezone(timedelta(hours=5, minutes=30))
GSTIN_ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
GSTIN_RE = re.compile(r"\b([0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z])\b", re.I)

_MONTHS = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6,
    "jul": 7, "july": 7, "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}

_CURRENCY_AMT_RE = re.compile(r"(?:Rs\.?|RS\.?|INR|₹)\s*(\d{1,3}(?:,\d{2,3})*(?:\.\d{1,2})?|\d+(?:\.\d{1,2})?)")
_PLAIN_AMT_RE = re.compile(r"\b(\d{1,3}(?:,\d{2,3})*(?:\.\d{2})|\d+(?:\.\d{2}))\b")
_TRAILING_AMT_RE = re.compile(r"(-?\d{1,3}(?:,\d{2,3})*(?:\.\d{1,2})?|-?\d+(?:\.\d{1,2})?)\s*$")
_INV_NO_RE = re.compile(
    r"\b(?:invoice\s*(?:no|number|#)|inv\s*(?:no|#)|bill\s*(?:no|number|#)|receipt\s*(?:no|number|#)|booking\s*(?:id|no|ref))\s*[:\-]?\s*([A-Z0-9][A-Z0-9/\-]{2,24})",
    re.I,
)
_VENDOR_SKIP_RE = re.compile(
    r"\b(?:tax\s*invoice|invoice|receipt|bill|gstin|date|subtotal|total|cgst|sgst|igst|cash\s*memo)\b",
    re.I,
)


def _today_ist() -> date:
    return datetime.now(IST).date()


def _gstin_checksum_char(first14: str) -> str:
    factor = 2
    total = 0
    for ch in reversed(first14.upper()):
        val = GSTIN_ALPHABET.index(ch)
        addend = factor * val
        factor = 1 if factor == 2 else 2
        total += (addend // 36) + (addend % 36)
    rem = total % 36
    return GSTIN_ALPHABET[(36 - rem) % 36]


def _parse_num(raw: str | None) -> float | None:
    if not raw:
        return None
    cleaned = str(raw).replace(",", "").strip()
    try:
        return float(cleaned)
    except ValueError:
        return None


def _row_amount(line: str) -> float | None:
    """Extract the rightmost monetary amount on a row, handling Rs/RS/₹ and trailing decimals."""
    m_cur = list(_CURRENCY_AMT_RE.finditer(line))
    if m_cur:
        return _parse_num(m_cur[-1].group(1))
    m_dec = list(_PLAIN_AMT_RE.finditer(line))
    if m_dec:
        return _parse_num(m_dec[-1].group(1))
    m_tr = _TRAILING_AMT_RE.search(line)
    if m_tr:
        # Avoid grabbing percentages like "6%" or dates like "2026"
        before = line[: m_tr.start()].rstrip()
        if line[m_tr.start():].strip().endswith("%"):
            return None
        v = _parse_num(m_tr.group(1))
        if v is not None and not (1990 <= v <= 2100 and "." not in m_tr.group(1) and ("date" in before.lower() or "-" in before[-2:])):
            return v
    return None


def _row_confidence(eb: ExtractedBill, row_index: int) -> float:
    if not eb.used_ocr:
        return 1.0
    if 0 <= row_index < len(eb.ocr_rows):
        return eb.ocr_rows[row_index].min_conf
    return float(eb.avg_ocr_conf or 0.0)


def _get_lines(eb: ExtractedBill) -> list[str]:
    if eb.used_ocr and eb.ocr_rows:
        return [r.text for r in eb.ocr_rows]
    return [ln.strip() for ln in (eb.full_text or "").splitlines() if ln.strip()]


def _parse_invoice_date(text: str) -> date | None:
    # Prefer date on a line mentioning "Date" / "Dated"
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    ordered = sorted(lines, key=lambda l: 0 if re.search(r"\b(?:invoice\s*date|bill\s*date|booked\s*on|dated|date)\b", l, re.I) else 1)
    for ln in ordered:
        m = re.search(r"\b(20\d{2})[-/](\d{1,2})[-/](\d{1,2})\b", ln)
        if m:
            try:
                return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
            except ValueError:
                pass
        m = re.search(r"\b(\d{1,2})[-/](\d{1,2})[-/](20\d{2}|\d{2})\b", ln)
        if m:
            d, mo, y_raw = int(m.group(1)), int(m.group(2)), m.group(3)
            y = int(y_raw) if len(y_raw) == 4 else (2000 + int(y_raw))
            if 2000 <= y <= 2040:
                try:
                    return date(y, mo, d)
                except ValueError:
                    try:
                        return date(y, d, mo)
                    except ValueError:
                        pass
        m = re.search(r"\b(\d{1,2})[\s\-]+([A-Za-z]{3,9})[\s\-,]+(20\d{2})\b", ln)
        if m:
            mon = _MONTHS.get(m.group(2).lower())
            if mon:
                try:
                    return date(int(m.group(3)), mon, int(m.group(1)))
                except ValueError:
                    pass
    return None


def _parse_invoice_number(text: str) -> str | None:
    m = _INV_NO_RE.search(text or "")
    if not m:
        return None
    val = m.group(1).strip(" .,:;#")
    return val if len(val) >= 3 else None


def _parse_vendor_name(lines: list[str]) -> str | None:
    for ln in lines[:5]:
        clean = re.sub(r"[^A-Za-z0-9 &.,'-]", "", ln).strip()
        if len(clean) >= 3 and not _VENDOR_SKIP_RE.search(clean) and not GSTIN_RE.search(clean):
            return clean[:120]
    return None


def _norm_vendor(name: str | None) -> str:
    return re.sub(r"[^a-z0-9]+", "", (name or "").lower())


def _norm_inv(inv: str | None) -> str:
    return re.sub(r"[^a-z0-9]+", "", (inv or "").lower())


def _hamming_hex64(a: str | None, b: str | None) -> int | None:
    if not a or not b or len(a) != 16 or len(b) != 16:
        return None
    try:
        return (int(a, 16) ^ int(b, 16)).bit_count()
    except ValueError:
        return None


def extract_structured_fields(eb: ExtractedBill) -> dict[str, Any]:
    """Parse structured invoice fields from row-grouped text (zero AI)."""
    lines = _get_lines(eb)
    text = "\n".join(lines)
    gstin_m = GSTIN_RE.search(text)
    gstin = gstin_m.group(1).upper() if gstin_m else None
    inv_no = _parse_invoice_number(text)
    inv_date = _parse_invoice_date(text)
    vendor = _parse_vendor_name(lines)

    subtotal = None
    grand_total = None
    discount = 0.0
    round_off = 0.0
    cgst = None
    sgst = None
    igst = None
    generic_tax = None
    items: list[float] = []
    amount_confs: list[float] = []

    for idx, ln in enumerate(lines):
        low = ln.lower()
        amt = _row_amount(ln)
        if amt is None:
            continue
        conf = _row_confidence(eb, idx)
        if re.search(r"\b(?:grand\s*total|net\s*payable|total\s*payable|amount\s*due|total\s*amount)", low):
            grand_total = amt
            amount_confs.append(conf)
        elif re.search(r"\b(?:sub\s*[- ]?total|taxable\s*(?:value|amount))", low):
            subtotal = amt
            amount_confs.append(conf)
        elif re.search(r"\bcgst", low):
            cgst = (cgst or 0.0) + amt
            amount_confs.append(conf)
        elif re.search(r"\bsgst", low):
            sgst = (sgst or 0.0) + amt
            amount_confs.append(conf)
        elif re.search(r"\bigst", low):
            igst = (igst or 0.0) + amt
            amount_confs.append(conf)
        elif re.search(r"\b(?:total\s*gst|gst\s*amount|tax\s*amount|vat)", low) and "invoice" not in low:
            generic_tax = (generic_tax or 0.0) + amt
            amount_confs.append(conf)
        elif re.search(r"\bdiscount", low):
            discount = abs(amt)
            amount_confs.append(conf)
        elif re.search(r"\bround(?:ing)?\s*[- ]?off", low):
            round_off = amt
            amount_confs.append(conf)
        elif re.search(r"^total\b", low):
            if grand_total is None:
                grand_total = amt
                amount_confs.append(conf)
        elif not re.search(r"\b(?:invoice|bill|date|gstin|phone|mobile|tel|pin|room\s*no|table\s*no|sac|hsn)\b", low):
            # Only treat as a line item if the row has a descriptive label besides currency tokens
            label_only = re.sub(r"\b(?:rs\.?|inr)\b|₹|[\d,.\-%:/]+", " ", ln, flags=re.I)
            if amt > 0 and re.search(r"[A-Za-z]{2,}", label_only):
                items.append(amt)
                amount_confs.append(conf)

    # Fallback: if no explicit subtotal/items and no explicit grand total, pick nothing (avoid guessing!)
    tax_total = None
    if cgst is not None or sgst is not None or igst is not None:
        tax_total = round((cgst or 0.0) + (sgst or 0.0) + (igst or 0.0), 2)
    elif generic_tax is not None:
        tax_total = round(generic_tax, 2)

    charges_gst = bool(
        (cgst is not None and cgst > 0)
        or (sgst is not None and sgst > 0)
        or (igst is not None and igst > 0)
        or (generic_tax is not None and generic_tax > 0)
        or re.search(r"\b(?:cgst|sgst|igst|gst\s*\d+%)\b", text, re.I)
    )

    return {
        "vendor_name": vendor,
        "invoice_number": inv_no,
        "invoice_date": inv_date.isoformat() if inv_date else None,
        "gstin": gstin,
        "items": items,
        "items_sum": round(sum(items), 2) if items else None,
        "subtotal": subtotal,
        "discount": round(discount, 2),
        "cgst": round(cgst, 2) if cgst is not None else None,
        "sgst": round(sgst, 2) if sgst is not None else None,
        "igst": round(igst, 2) if igst is not None else None,
        "tax_total": tax_total,
        "round_off": round(round_off, 2),
        "grand_total": grand_total,
        "charges_gst": charges_gst,
        "min_amount_conf": round(min(amount_confs), 3) if amount_confs else None,
    }


def check_arithmetic(
    eb: ExtractedBill,
    fields: dict[str, Any],
    cfg: dict[str, Any],
    cap_triggers: list[dict[str, Any]],
) -> dict[str, Any]:
    w = int(cfg["weights"]["arithmetic"])
    tol = float(cfg["tolerances"]["arithmetic_abs_inr"])
    min_amt_conf = float(cfg["ocr"]["min_amount_confidence"])
    cap_59 = int(cfg["caps"]["arithmetic_mismatch_high_conf"])

    if eb.pages_skipped > 0:
        return {
            "id": "arithmetic",
            "label": "Arithmetic",
            "weight": w,
            "status": "not_checked",
            "reason": f"Not checked because {eb.pages_skipped} PDF page(s) were skipped (page or time limit).",
        }
    if eb.low_ocr_confidence:
        return {
            "id": "arithmetic",
            "label": "Arithmetic",
            "weight": w,
            "status": "not_checked",
            "reason": "Low OCR confidence; amounts could not be read reliably enough to fail arithmetic.",
        }

    gt = fields.get("grand_total")
    sub = fields.get("subtotal")
    items = fields.get("items") or []
    tax = float(fields.get("tax_total") or 0.0)
    disc = float(fields.get("discount") or 0.0)
    roff = float(fields.get("round_off") or 0.0)

    if gt is None or (sub is None and not items):
        return {
            "id": "arithmetic",
            "label": "Arithmetic",
            "weight": w,
            "status": "not_checked",
            "reason": "Could not find both total and subtotal/line items to cross-check.",
        }

    issues: list[str] = []
    # Check 1: items sum vs subtotal (when both present)
    if items and sub is not None:
        isum = sum(items)
        if abs(isum - sub) > tol:
            issues.append(f"Line items sum to Rs {isum:,.2f}, but subtotal says Rs {sub:,.2f}.")

    # Check 2: base - discount + tax + round_off vs grand_total
    base = sub if sub is not None else sum(items)
    expected_gt = base - disc + tax + roff
    if abs(expected_gt - gt) > tol:
        issues.append(
            f"Expected total Rs {expected_gt:,.2f} (base {base:,.2f} - disc {disc:,.2f} + tax {tax:,.2f} + round-off {roff:,.2f}), "
            f"but bill shows Rs {gt:,.2f}."
        )

    if not issues:
        return {
            "id": "arithmetic",
            "label": "Arithmetic",
            "weight": w,
            "status": "pass",
            "reason": f"Amounts reconcile within Rs {tol:.0f} (total Rs {gt:,.2f}).",
        }

    amt_conf = fields.get("min_amount_conf")
    high_conf = (not eb.used_ocr) or (amt_conf is not None and amt_conf >= min_amt_conf)
    if high_conf:
        cap_triggers.append({
            "cap": cap_59,
            "code": "arithmetic_mismatch_high_conf",
            "reason": "Arithmetic mismatch on high-confidence amounts (capped at 59).",
        })
        return {
            "id": "arithmetic",
            "label": "Arithmetic",
            "weight": w,
            "status": "fail",
            "reason": " ".join(issues),
        }

    return {
        "id": "arithmetic",
        "label": "Arithmetic",
        "weight": w,
        "status": "not_checked",
        "reason": "Possible arithmetic mismatch, but OCR confidence on amounts was too low to fail.",
    }


def check_forensics(
    eb: ExtractedBill,
    cfg: dict[str, Any],
    cap_triggers: list[dict[str, Any]],
) -> dict[str, Any]:
    w = int(cfg["weights"]["forensics"])
    f_cfg = cfg.get("forensics", {})
    ai_tags = [t.lower() for t in f_cfg.get("ai_generator_tags", [])]
    editor_tags = [t.lower() for t in f_cfg.get("editor_tags", [])]
    mod_warn_sec = int(cfg["tolerances"]["pdf_mod_date_warn_seconds"])
    ela_std_thr = float(cfg["tolerances"]["ela_warn_std_threshold"])
    ela_ratio_thr = float(cfg["tolerances"]["ela_warn_ratio_threshold"])
    cap_30 = int(cfg["caps"]["ai_generator_tag"])

    # Combine metadata text from original bytes only
    meta_blob = " ".join([
        " ".join(f"{k}:{v}" for k, v in (eb.metadata or {}).items()),
        eb.pdf_raw_xmp or "",
        eb.image_raw_meta or "",
    ]).lower()

    has_structure = bool(eb.has_inspectable_metadata or eb.ela_stats or (eb.file_kind == "pdf" and eb.pdf_eof_count > 0))
    if not has_structure:
        return {
            "id": "forensics",
            "label": "File forensics",
            "weight": w,
            "status": "not_checked",
            "reason": "No metadata or file structure was present to inspect.",
        }

    # 1. AI image-generator tag -> FAIL + CAP AT 30
    hit_ai = next((t for t in ai_tags if t in meta_blob), None)
    if hit_ai:
        cap_triggers.append({
            "cap": cap_30,
            "code": "ai_generator_tag",
            "reason": f"Metadata contains AI image-generator tag '{hit_ai}' (capped at 30).",
        })
        return {
            "id": "forensics",
            "label": "File forensics",
            "weight": w,
            "status": "fail",
            "reason": f"File metadata contains AI generator tag '{hit_ai}'.",
        }

    # 2. Ordinary editor tags -> FAIL forensics only (NO cap)
    hit_editor = next((t for t in editor_tags if t in meta_blob), None)
    if hit_editor:
        return {
            "id": "forensics",
            "label": "File forensics",
            "weight": w,
            "status": "fail",
            "reason": f"File metadata indicates editing software '{hit_editor}'.",
        }

    warnings: list[str] = []

    # 3. PDF incremental revisions (signed PDF's extra revision is NOT a fail by itself!)
    if eb.file_kind == "pdf":
        if eb.pdf_eof_count > 1:
            if eb.pdf_has_signature:
                warnings.append(f"PDF has {eb.pdf_eof_count} revisions, consistent with a digital signature (not treated as a fail).")
            else:
                warnings.append(f"PDF has {eb.pdf_eof_count} incremental save revisions (%%EOF > 1) without a digital signature.")
        # Check CreationDate vs ModDate delta if present
        c_raw = eb.metadata.get("CreationDate", "")
        m_raw = eb.metadata.get("ModDate", "")
        if c_raw and m_raw and c_raw != m_raw:
            cm = re.search(r"D:(\d{14})", c_raw)
            mm = re.search(r"D:(\d{14})", m_raw)
            if cm and mm:
                try:
                    dt_c = datetime.strptime(cm.group(1), "%Y%m%d%H%M%S")
                    dt_m = datetime.strptime(mm.group(1), "%Y%m%d%H%M%S")
                    delta = abs((dt_m - dt_c).total_seconds())
                    if delta > mod_warn_sec:
                        warnings.append(f"PDF ModDate differs from CreationDate by {int(delta)}s.")
                except ValueError:
                    pass

    # 4. Pixel ELA (strictly WARN only, never FAIL!)
    ela = eb.ela_stats or {}
    if ela:
        if float(ela.get("std", 0.0)) > ela_std_thr and float(ela.get("block_p99_median_ratio", 1.0)) > ela_ratio_thr:
            warnings.append(
                f"Pixel compression varies unevenly (ELA std {ela['std']}, block ratio {ela['block_p99_median_ratio']}); may indicate pasted areas."
            )

    if warnings:
        return {
            "id": "forensics",
            "label": "File forensics",
            "weight": w,
            "status": "warn",
            "reason": " ".join(warnings),
        }

    if not eb.has_inspectable_metadata and eb.file_kind == "image":
        return {
            "id": "forensics",
            "label": "File forensics",
            "weight": w,
            "status": "not_checked",
            "reason": "Image had no metadata tags to inspect; pixel ELA found no anomalies.",
        }

    return {
        "id": "forensics",
        "label": "File forensics",
        "weight": w,
        "status": "pass",
        "reason": "No editor/AI tags or suspicious structural revisions found.",
    }


def check_gstin(
    eb: ExtractedBill,
    fields: dict[str, Any],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    w = int(cfg["weights"]["gstin"])
    valid_states = set(cfg["gst"]["valid_state_codes"])
    dummy_tokens = [t.upper() for t in cfg["gst"]["dummy_pan_tokens"]]
    cgst_tol = float(cfg["tolerances"]["cgst_sgst_diff_inr"])

    if eb.pages_skipped > 0:
        return {
            "id": "gstin",
            "label": "GSTIN & tax split",
            "weight": w,
            "status": "not_checked",
            "reason": f"Not checked because {eb.pages_skipped} PDF page(s) were skipped.",
        }
    if not fields.get("charges_gst") and not fields.get("gstin"):
        return {
            "id": "gstin",
            "label": "GSTIN & tax split",
            "weight": w,
            "status": "not_checked",
            "reason": "Bill does not appear to charge GST; GSTIN check not required.",
        }
    if eb.low_ocr_confidence and not fields.get("gstin"):
        return {
            "id": "gstin",
            "label": "GSTIN & tax split",
            "weight": w,
            "status": "not_checked",
            "reason": "Low OCR confidence; GSTIN could not be read reliably.",
        }

    gstin = fields.get("gstin")
    if not gstin:
        if eb.used_ocr:
            return {
                "id": "gstin",
                "label": "GSTIN & tax split",
                "weight": w,
                "status": "not_checked",
                "reason": "Bill appears to charge GST, but GSTIN could not be read reliably from the image.",
            }
        return {
            "id": "gstin",
            "label": "GSTIN & tax split",
            "weight": w,
            "status": "fail",
            "reason": "Bill charges GST, but no valid 15-character GSTIN was found.",
        }

    state_code = gstin[:2]
    pan_part = gstin[2:12]
    if any(tok in pan_part for tok in dummy_tokens):
        return {
            "id": "gstin",
            "label": "GSTIN & tax split",
            "weight": w,
            "status": "fail",
            "reason": f"GSTIN '{gstin}' appears to contain a placeholder/dummy PAN segment.",
        }
    if state_code not in valid_states:
        return {
            "id": "gstin",
            "label": "GSTIN & tax split",
            "weight": w,
            "status": "fail",
            "reason": f"GSTIN '{gstin}' has an invalid Indian state code '{state_code}'.",
        }
    expected_chk = _gstin_checksum_char(gstin[:14])
    if gstin[14] != expected_chk:
        return {
            "id": "gstin",
            "label": "GSTIN & tax split",
            "weight": w,
            "status": "fail",
            "reason": f"GSTIN '{gstin}' failed check-digit validation (expected last char '{expected_chk}').",
        }

    # Check CGST/SGST vs IGST split (NEVER uses employee's typed city as place of supply!)
    cgst = fields.get("cgst")
    sgst = fields.get("sgst")
    igst = fields.get("igst")
    if (cgst is not None or sgst is not None) and igst is not None and igst > 0 and ((cgst or 0) > 0 or (sgst or 0) > 0):
        return {
            "id": "gstin",
            "label": "GSTIN & tax split",
            "weight": w,
            "status": "fail",
            "reason": f"GSTIN '{gstin}' is valid, but bill charges both CGST/SGST and IGST together.",
        }
    if cgst is not None and sgst is not None and abs(cgst - sgst) > cgst_tol:
        return {
            "id": "gstin",
            "label": "GSTIN & tax split",
            "weight": w,
            "status": "fail",
            "reason": f"CGST (Rs {cgst:,.2f}) and SGST (Rs {sgst:,.2f}) do not match within Rs {cgst_tol:.0f}.",
        }
    if (cgst is not None) != (sgst is not None) and not igst:
        return {
            "id": "gstin",
            "label": "GSTIN & tax split",
            "weight": w,
            "status": "warn",
            "reason": f"GSTIN '{gstin}' is valid, but only one of CGST/SGST was detected.",
        }

    return {
        "id": "gstin",
        "label": "GSTIN & tax split",
        "weight": w,
        "status": "pass",
        "reason": f"GSTIN '{gstin}' (state {state_code}) passes format, check digit, and tax split.",
    }


def check_duplicate(
    eb: ExtractedBill,
    fields: dict[str, Any],
    this_validation_id: str,
    other_claims: list[dict[str, Any]],
    cfg: dict[str, Any],
    cap_triggers: list[dict[str, Any]],
) -> dict[str, Any]:
    w = int(cfg["weights"]["duplicate"])
    cap_30 = int(cfg["caps"]["exact_duplicate"])
    dhash_thr = int(cfg["tolerances"]["dhash_hamming_warn_max"])

    cur_sha = eb.sha256
    cur_dhash = eb.dhash_hex
    cur_vendor_key = (fields.get("gstin") or _norm_vendor(fields.get("vendor_name"))).upper()
    cur_inv = _norm_inv(fields.get("invoice_number"))

    matched_rejected: list[str] = []
    matched_similar: list[str] = []

    for other in other_claims or []:
        oid = str(other.get("validation_id") or "")
        if not oid or oid == this_validation_id:
            continue
        ostatus = str(other.get("status") or other.get("review_status") or other.get("verdict") or "PENDING").upper()
        is_rejected = ostatus == "REJECTED"

        osha = str(other.get("file_sha256") or "")
        if osha and osha == cur_sha:
            if is_rejected:
                matched_rejected.append(f"Matches file of rejected claim {oid}.")
                continue
            cap_triggers.append({
                "cap": cap_30,
                "code": "exact_duplicate",
                "reason": f"Exact duplicate file matches claim {oid} (capped at 30).",
            })
            return {
                "id": "duplicate",
                "label": "Duplicate check",
                "weight": w,
                "status": "fail",
                "reason": f"Exact same file (SHA-256) was already submitted in claim {oid}.",
            }

        ov_key = str(other.get("vendor_gstin") or _norm_vendor(other.get("vendor_name"))).upper()
        oinv = _norm_inv(other.get("invoice_number"))
        if cur_inv and cur_vendor_key and oinv == cur_inv and ov_key == cur_vendor_key:
            if is_rejected:
                matched_rejected.append(f"Same vendor & invoice number as rejected claim {oid}.")
                continue
            cap_triggers.append({
                "cap": cap_30,
                "code": "exact_duplicate",
                "reason": f"Same vendor & invoice number as claim {oid} (capped at 30).",
            })
            return {
                "id": "duplicate",
                "label": "Duplicate check",
                "weight": w,
                "status": "fail",
                "reason": f"Same vendor and invoice number ({fields.get('invoice_number')}) already submitted in claim {oid}.",
            }

        odhash = other.get("image_dhash")
        dist = _hamming_hex64(cur_dhash, odhash)
        if dist is not None and dist <= dhash_thr:
            matched_similar.append(f"Visually similar to claim {oid} (hash distance {dist}).")

    if matched_rejected or matched_similar:
        notes = matched_rejected + matched_similar
        return {
            "id": "duplicate",
            "label": "Duplicate check",
            "weight": w,
            "status": "warn",
            "reason": " ".join(notes[:2]),
        }

    return {
        "id": "duplicate",
        "label": "Duplicate check",
        "weight": w,
        "status": "pass",
        "reason": f"No duplicate found across {len([o for o in other_claims if str(o.get('validation_id') or '') != this_validation_id])} other stored claim(s).",
    }


def check_date_and_invoice(
    eb: ExtractedBill,
    fields: dict[str, Any],
    cfg: dict[str, Any],
    cap_triggers: list[dict[str, Any]],
) -> dict[str, Any]:
    w = int(cfg["weights"]["date_invoice"])
    max_age = int(cfg["tolerances"]["invoice_max_age_days"])
    cap_30 = int(cfg["caps"]["future_date"])

    if eb.pages_skipped > 0:
        return {
            "id": "date_invoice",
            "label": "Date & invoice number",
            "weight": w,
            "status": "not_checked",
            "reason": f"Not checked because {eb.pages_skipped} PDF page(s) were skipped.",
        }
    if eb.low_ocr_confidence and not fields.get("invoice_date") and not fields.get("invoice_number"):
        return {
            "id": "date_invoice",
            "label": "Date & invoice number",
            "weight": w,
            "status": "not_checked",
            "reason": "Low OCR confidence; date and invoice number could not be read reliably.",
        }

    inv_date_s = fields.get("invoice_date")
    inv_no = fields.get("invoice_number")
    today = _today_ist()

    if inv_date_s:
        d = date.fromisoformat(inv_date_s)
        if d > today:
            cap_triggers.append({
                "cap": cap_30,
                "code": "future_date",
                "reason": f"Invoice date {d.isoformat()} is in the future (IST today is {today.isoformat()}; capped at 30).",
            })
            return {
                "id": "date_invoice",
                "label": "Date & invoice number",
                "weight": w,
                "status": "fail",
                "reason": f"Invoice date {d.isoformat()} is in the future (India time today is {today.isoformat()}).",
            }
        age = (today - d).days
        if age > max_age:
            return {
                "id": "date_invoice",
                "label": "Date & invoice number",
                "weight": w,
                "status": "warn",
                "reason": f"Invoice date {d.isoformat()} is {age} days old (older than {max_age} days).",
            }

    if not inv_date_s and not inv_no:
        return {
            "id": "date_invoice",
            "label": "Date & invoice number",
            "weight": w,
            "status": "not_checked",
            "reason": "Neither invoice date nor invoice number could be detected.",
        }
    if not inv_date_s:
        return {
            "id": "date_invoice",
            "label": "Date & invoice number",
            "weight": w,
            "status": "warn",
            "reason": f"Invoice number '{inv_no}' found, but invoice date is missing.",
        }
    if not inv_no:
        return {
            "id": "date_invoice",
            "label": "Date & invoice number",
            "weight": w,
            "status": "warn",
            "reason": f"Invoice date {inv_date_s} is valid, but invoice number is missing.",
        }

    return {
        "id": "date_invoice",
        "label": "Date & invoice number",
        "weight": w,
        "status": "pass",
        "reason": f"Invoice '{inv_no}' dated {inv_date_s} is present and plausible (IST today {today.isoformat()}).",
    }


def _parse_qr_comparable(payload: str) -> dict[str, Any]:
    """Extract comparable fields from GST e-invoice JWT/JSON, UPI URI, or key=value QR strings."""
    out: dict[str, Any] = {}
    s = (payload or "").strip()
    if not s:
        return out

    # 1. JSON directly
    if s.startswith("{"):
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                _extract_qr_dict(obj, out)
                return out
        except Exception:
            pass

    # 2. JWT payload (NO signature verification yet per spec!)
    parts = s.split(".")
    if len(parts) == 3 and len(parts[1]) > 10:
        try:
            b64 = parts[1] + "=" * ((4 - len(parts[1]) % 4) % 4)
            decoded = base64.urlsafe_b64decode(b64).decode("utf-8", "ignore")
            obj = json.loads(decoded)
            if isinstance(obj, dict):
                data = obj.get("data")
                if isinstance(data, str) and data.startswith("{"):
                    try:
                        obj = {**obj, **json.loads(data)}
                    except Exception:
                        pass
                elif isinstance(data, dict):
                    obj = {**obj, **data}
                _extract_qr_dict(obj, out)
                return out
        except Exception:
            pass

    # 3. UPI URI (upi://pay?...&am=6160.00&...)
    if s.lower().startswith("upi://"):
        m = re.search(r"[?&]am=([\d.]+)", s, re.I)
        if m:
            out["total"] = _parse_num(m.group(1))
        return out

    # 4. Generic key=value / GSTIN / amount hints
    mg = GSTIN_RE.search(s)
    if mg:
        out["gstin"] = mg.group(1).upper()
    ma = re.search(r"\b(?:total|totinvval|amount|amt|am)\s*[:=]\s*([\d,]+(?:\.\d{1,2})?)", s, re.I)
    if ma:
        out["total"] = _parse_num(ma.group(1))
    mi = re.search(r"\b(?:docno|inv|invoice(?:_?no)?)\s*[:=]\s*([A-Z0-9/\-]{3,24})", s, re.I)
    if mi:
        out["invoice_number"] = mi.group(1).strip()
    return out


def _extract_qr_dict(obj: dict[str, Any], out: dict[str, Any]) -> None:
    low_map = {str(k).lower(): v for k, v in obj.items()}
    for k in ("totinvval", "total", "grand_total", "amount", "amt"):
        if k in low_map and low_map[k] is not None:
            v = _parse_num(str(low_map[k]))
            if v is not None:
                out["total"] = v
                break
    for k in ("sellergstin", "gstin", "vendor_gstin"):
        if k in low_map and low_map[k]:
            out["gstin"] = str(low_map[k]).strip().upper()
            break
    for k in ("docno", "invoice_number", "inv_no", "invoiceno"):
        if k in low_map and low_map[k]:
            out["invoice_number"] = str(low_map[k]).strip()
            break
    for k in ("docdt", "invoice_date", "date"):
        if k in low_map and low_map[k]:
            d = _parse_invoice_date(str(low_map[k]))
            if d:
                out["invoice_date"] = d.isoformat()
                break


def check_qr(
    eb: ExtractedBill,
    fields: dict[str, Any],
    cfg: dict[str, Any],
    cap_triggers: list[dict[str, Any]],
) -> dict[str, Any]:
    w = int(cfg["weights"]["qr"])
    amt_tol = float(cfg["tolerances"]["qr_amount_abs_inr"])
    cap_30 = int(cfg["caps"]["qr_mismatch"])

    if eb.pages_skipped > 0 and not eb.qr_payloads:
        return {
            "id": "qr",
            "label": "QR cross-check",
            "weight": w,
            "status": "not_checked",
            "reason": f"No QR found on checked pages and {eb.pages_skipped} PDF page(s) were skipped.",
        }
    if not eb.qr_payloads:
        return {
            "id": "qr",
            "label": "QR cross-check",
            "weight": w,
            "status": "not_checked",
            "reason": "No QR code detected on this bill.",
        }

    comparable: dict[str, Any] = {}
    for p in eb.qr_payloads:
        comparable.update(_parse_qr_comparable(p))

    if not comparable:
        return {
            "id": "qr",
            "label": "QR cross-check",
            "weight": w,
            "status": "not_checked",
            "reason": "QR code decoded, but it contains no comparable invoice fields (signature verification not enabled).",
        }

    mismatches: list[str] = []
    matched: list[str] = []

    if comparable.get("total") is not None and fields.get("grand_total") is not None:
        if abs(float(comparable["total"]) - float(fields["grand_total"])) > amt_tol:
            mismatches.append(f"QR total Rs {float(comparable['total']):,.2f} != printed total Rs {float(fields['grand_total']):,.2f}")
        else:
            matched.append(f"total Rs {float(comparable['total']):,.2f}")

    if comparable.get("gstin") and fields.get("gstin"):
        if comparable["gstin"] != fields["gstin"]:
            mismatches.append(f"QR GSTIN '{comparable['gstin']}' != printed GSTIN '{fields['gstin']}'")
        else:
            matched.append("GSTIN")

    if comparable.get("invoice_number") and fields.get("invoice_number"):
        if _norm_inv(comparable["invoice_number"]) != _norm_inv(fields["invoice_number"]):
            mismatches.append(f"QR invoice '{comparable['invoice_number']}' != printed '{fields['invoice_number']}'")
        else:
            matched.append("invoice number")

    if comparable.get("invoice_date") and fields.get("invoice_date"):
        if comparable["invoice_date"] != fields["invoice_date"]:
            mismatches.append(f"QR date {comparable['invoice_date']} != printed {fields['invoice_date']}")
        else:
            matched.append("date")

    if mismatches:
        cap_triggers.append({
            "cap": cap_30,
            "code": "qr_mismatch",
            "reason": f"QR code contradicts printed bill ({'; '.join(mismatches)}; capped at 30).",
        })
        return {
            "id": "qr",
            "label": "QR cross-check",
            "weight": w,
            "status": "fail",
            "reason": "QR contradicts printed bill: " + "; ".join(mismatches) + ".",
        }

    if not matched:
        return {
            "id": "qr",
            "label": "QR cross-check",
            "weight": w,
            "status": "not_checked",
            "reason": "QR decoded fields could not be compared because matching printed fields were not read.",
        }

    return {
        "id": "qr",
        "label": "QR cross-check",
        "weight": w,
        "status": "pass",
        "reason": f"QR matches printed bill ({', '.join(matched)}). Signature not verified.",
    }
