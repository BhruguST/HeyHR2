"""Orchestrator for deterministic, zero-AI HR Bill Check."""
from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any

from .checks import (
    check_arithmetic,
    check_date_and_invoice,
    check_duplicate,
    check_forensics,
    check_gstin,
    check_qr,
    extract_structured_fields,
)
from .config import load_config
from .extraction import extract_bill_content
from .scoring import score_checks


def run_bill_check(
    *,
    validation_id: str,
    raw_bytes: bytes,
    filename: str,
    content_type: str = "",
    other_claims: list[dict[str, Any]] | None = None,
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run all 6 deterministic checks on a submitted bill (NO AI, zero LLM calls)."""
    t0 = time.perf_counter()
    conf = cfg if cfg is not None else load_config()
    budget = float(conf.get("ocr", {}).get("time_budget_seconds", 40.0))
    deadline = time.monotonic() + budget

    eb = extract_bill_content(
        raw_bytes,
        filename,
        content_type,
        conf,
        deadline_monotonic=deadline,
    )
    fields = extract_structured_fields(eb)

    cap_triggers: list[dict[str, Any]] = []
    checks = [
        check_arithmetic(eb, fields, conf, cap_triggers),
        check_forensics(eb, conf, cap_triggers),
        check_gstin(eb, fields, conf),
        check_duplicate(eb, fields, validation_id, other_claims or [], conf, cap_triggers),
        check_date_and_invoice(eb, fields, conf, cap_triggers),
        check_qr(eb, fields, conf, cap_triggers),
    ]

    scored = score_checks(
        checks,
        conf,
        looks_like_bill=eb.looks_like_bill,
        cap_triggers=cap_triggers,
    )

    total_ms = round((time.perf_counter() - t0) * 1000, 1)
    return {
        "validation_id": validation_id,
        "checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config_version": str(conf.get("version", "1.0")),
        "mode": "no_ai_deterministic",
        "ai_cost_inr": 0.0,
        **scored,
        "extracted": {
            "vendor_name": fields.get("vendor_name"),
            "invoice_number": fields.get("invoice_number"),
            "invoice_date": fields.get("invoice_date"),
            "gstin": fields.get("gstin"),
            "subtotal": fields.get("subtotal"),
            "discount": fields.get("discount"),
            "cgst": fields.get("cgst"),
            "sgst": fields.get("sgst"),
            "igst": fields.get("igst"),
            "tax_total": fields.get("tax_total"),
            "round_off": fields.get("round_off"),
            "grand_total": fields.get("grand_total"),
            "qr_count": len(eb.qr_payloads),
        },
        "fingerprints": {
            "file_sha256": eb.sha256,
            "image_dhash": eb.dhash_hex,
            "vendor_gstin": fields.get("gstin"),
            "vendor_name": fields.get("vendor_name"),
            "invoice_number": fields.get("invoice_number"),
        },
        "meta": {
            "file_kind": eb.file_kind,
            "image_size_px": eb.image_size_px,
            "image_downscaled_for_ocr": eb.image_downscaled_for_ocr,
            "image_sharpness": eb.image_sharpness,
            "pages_total": eb.pages_total,
            "pages_checked": eb.pages_checked,
            "pages_skipped": eb.pages_skipped,
            "used_ocr": eb.used_ocr,
            "avg_ocr_conf": eb.avg_ocr_conf,
            "low_ocr_confidence": eb.low_ocr_confidence,
            "looks_like_bill": eb.looks_like_bill,
            "timed_out": eb.timed_out,
            "notes": eb.extraction_notes,
            "timings_ms": {**eb.timings_ms, "total": total_ms},
        },
    }
