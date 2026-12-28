"""Optional opt-in Vision AI field extractor for HR Bill Check.

Design invariant:
  - NEVER called by default (`Check bill` stays 100% NO AI, ₹0.00).
  - Called ONLY when HR explicitly triggers `ai_assist=1`.
  - AI ONLY extracts structured JSON fields (never scores, never approves/rejects).
  - The exact same 6 deterministic checks (arithmetic, forensics, GSTIN, duplicate,
    IST date, QR) still judge the bill.
  - Exact token usage and INR cost are metered from `config/price_table.yaml`.
"""
from __future__ import annotations

import base64
import io
import json
import os
import re
import time
from typing import Any

import httpx

from .. import config
from ..meter import llm_cost

_VISION_PROMPT = (
    "Extract invoice/receipt fields from this image as STRICT JSON only (no prose). "
    "Schema: {\"vendor_name\": str|null, \"gstin\": str|null, \"invoice_number\": str|null, "
    "\"invoice_date\": str|null, \"items\": [{\"name\": str, \"qty\": number|null, \"amount\": number}], "
    "\"subtotal\": number|null, \"discount\": number|null, \"cgst\": number|null, \"sgst\": number|null, "
    "\"igst\": number|null, \"round_off\": number|null, \"grand_total\": number|null}. "
    "Use null for any unreadable or absent field. Never invent or guess numbers."
)


def _to_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).replace(",", "").strip()
    try:
        return float(s)
    except ValueError:
        return None


def _prepare_image_bytes(raw_bytes: bytes, file_kind: str, max_dim: int = 1800) -> tuple[bytes, str] | tuple[None, None]:
    from PIL import Image
    if file_kind == "image":
        pil_img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    elif file_kind == "pdf":
        import pypdfium2 as pdfium
        pdf = pdfium.PdfDocument(raw_bytes)
        if len(pdf) == 0:
            pdf.close()
            return None, None
        pil_img = pdf[0].render(scale=2.0).to_pil().convert("RGB")
        pdf.close()
    else:
        return None, None

    if max(pil_img.size) > max_dim:
        scale = max_dim / float(max(pil_img.size))
        pil_img = pil_img.resize(
            (max(1, int(round(pil_img.size[0] * scale))), max(1, int(round(pil_img.size[1] * scale)))),
            Image.Resampling.LANCZOS,
        )
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=88)
    return buf.getvalue(), "image/jpeg"


def extract_fields_with_vision(
    raw_bytes: bytes,
    file_kind: str,
    *,
    max_dim: int = 1800,
    timeout: float = 28.0,
) -> dict[str, Any]:
    """Call Gemini Vision (`LARGE_MODEL`) to extract invoice fields and meter exact cost."""
    api_key = (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
    if not api_key:
        return {"ok": False, "error": "GEMINI_API_KEY is not configured.", "cost_inr": 0.0}

    model = config.resolve_model("large")
    gem_model = model.split("/", 1)[1] if model.startswith("gemini/") else model
    if not gem_model.lower().startswith("gemini-"):
        gem_model = "gemini-3-flash-preview"
        model = f"gemini/{gem_model}"

    try:
        img_bytes, mime = _prepare_image_bytes(raw_bytes, file_kind, max_dim=max_dim)
        if not img_bytes or not mime:
            return {"ok": False, "error": "Unsupported file for Vision AI extraction.", "cost_inr": 0.0}
    except Exception as exc:
        return {"ok": False, "error": f"Could not render image for AI Assist: {exc}", "cost_inr": 0.0}

    b64 = base64.b64encode(img_bytes).decode("ascii")
    body: dict[str, Any] = {
        "contents": [
            {
                "parts": [
                    {"text": _VISION_PROMPT},
                    {"inline_data": {"mime_type": mime, "data": b64}},
                ]
            }
        ],
        "generationConfig": {
            "temperature": 0.0,
            "maxOutputTokens": 2048,
        },
    }
    if gem_model.lower().startswith("gemini-3"):
        body["generationConfig"]["thinkingConfig"] = {"thinkingLevel": "LOW"}

    t0 = time.perf_counter()
    try:
        resp = httpx.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{gem_model}:generateContent",
            params={"key": api_key},
            json=body,
            timeout=timeout,
        )
        dt_ms = round((time.perf_counter() - t0) * 1000, 1)
        if resp.status_code != 200:
            return {
                "ok": False,
                "error": f"Vision AI returned HTTP {resp.status_code}.",
                "model": model,
                "latency_ms": dt_ms,
                "cost_inr": 0.0,
            }
        data = resp.json()
        cands = data.get("candidates") or []
        parts = ((cands[0].get("content") or {}).get("parts") or []) if cands else []
        txt = "".join(str(p.get("text") or "") for p in parts if not p.get("thought")).strip()
        meta = data.get("usageMetadata") or {}
        in_tok = int(meta.get("promptTokenCount") or 0)
        out_tok = int(meta.get("candidatesTokenCount") or 0)
        thought_tok = int(meta.get("thoughtsTokenCount") or 0)
        try:
            cost_inr = llm_cost(model, in_tok, out_tok + thought_tok)
        except Exception:
            cost_inr = 0.0

        m = re.search(r"\{.*\}", txt, re.S)
        if not m:
            return {
                "ok": False,
                "error": "Vision AI did not return JSON.",
                "model": model,
                "in_tokens": in_tok,
                "out_tokens": out_tok + thought_tok,
                "cost_inr": round(cost_inr, 6),
                "latency_ms": dt_ms,
            }
        parsed = json.loads(m.group(0))
        items_raw = parsed.get("items") or []
        items = [v for it in items_raw if isinstance(it, dict) and (v := _to_float(it.get("amount"))) is not None and v > 0]
        cgst = _to_float(parsed.get("cgst"))
        sgst = _to_float(parsed.get("sgst"))
        igst = _to_float(parsed.get("igst"))
        tax_total = None
        if cgst is not None or sgst is not None or igst is not None:
            tax_total = round((cgst or 0.0) + (sgst or 0.0) + (igst or 0.0), 2)
        gstin = str(parsed.get("gstin") or "").strip().upper() or None
        inv_no = str(parsed.get("invoice_number") or "").strip() or None
        inv_date_raw = str(parsed.get("invoice_date") or "").strip() or None

        from .checks import _parse_invoice_date
        inv_date = _parse_invoice_date(inv_date_raw) if inv_date_raw else None

        fields = {
            "vendor_name": str(parsed.get("vendor_name") or "").strip() or None,
            "invoice_number": inv_no,
            "invoice_date": inv_date.isoformat() if inv_date else None,
            "gstin": gstin,
            "items": items,
            "items_sum": round(sum(items), 2) if items else None,
            "subtotal": _to_float(parsed.get("subtotal")),
            "discount": round(abs(_to_float(parsed.get("discount")) or 0.0), 2),
            "cgst": round(cgst, 2) if cgst is not None else None,
            "sgst": round(sgst, 2) if sgst is not None else None,
            "igst": round(igst, 2) if igst is not None else None,
            "tax_total": tax_total,
            "round_off": round(_to_float(parsed.get("round_off")) or 0.0, 2),
            "grand_total": _to_float(parsed.get("grand_total")),
            "charges_gst": bool((tax_total or 0.0) > 0),
            "min_amount_conf": 0.95,
        }
        return {
            "ok": True,
            "fields": fields,
            "model": model,
            "in_tokens": in_tok,
            "out_tokens": out_tok + thought_tok,
            "cost_inr": round(cost_inr, 6),
            "latency_ms": dt_ms,
        }
    except Exception as exc:
        return {
            "ok": False,
            "error": f"Vision AI failed: {exc}",
            "model": model,
            "cost_inr": 0.0,
        }
