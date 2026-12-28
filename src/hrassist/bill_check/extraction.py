"""Lazy-loaded local extraction for PDFs and images (pypdf, pypdfium2, RapidOCR, zxing-cpp).

Privacy & safety invariants:
  - Zero LLM, VLM, or external API calls.
  - All heavy libraries are lazily imported inside functions.
  - `raw_bytes` is NEVER mutated or downscaled; downscaling applies ONLY to the copy passed to OCR.
  - Time budget is checked before every render/OCR/QR step so the function never times out at 60 s.
"""
from __future__ import annotations

import hashlib
import io
import re
import time
from dataclasses import dataclass, field
from typing import Any

_OCR_SINGLETON = None


def _get_ocr_engine():
    global _OCR_SINGLETON
    if _OCR_SINGLETON is None:
        from rapidocr_onnxruntime import RapidOCR
        _OCR_SINGLETON = RapidOCR()
    return _OCR_SINGLETON


@dataclass
class OcrToken:
    text: str
    conf: float
    x_min: float
    y_min: float
    x_max: float
    y_max: float
    page: int = 1

    @property
    def y_mid(self) -> float:
        return (self.y_min + self.y_max) / 2.0

    @property
    def height(self) -> float:
        return max(1.0, self.y_max - self.y_min)


@dataclass
class OcrRow:
    text: str
    tokens: list[OcrToken]
    page: int
    y_mid: float

    @property
    def min_conf(self) -> float:
        return min((t.conf for t in self.tokens), default=1.0)

    @property
    def avg_conf(self) -> float:
        return sum(t.conf for t in self.tokens) / len(self.tokens) if self.tokens else 1.0


@dataclass
class ExtractedBill:
    file_kind: str  # "pdf" | "image" | "text" | "unknown"
    sha256: str
    dhash_hex: str | None = None
    metadata: dict[str, str] = field(default_factory=dict)
    has_inspectable_metadata: bool = False
    pdf_eof_count: int = 0
    pdf_has_signature: bool = False
    pdf_raw_xmp: str = ""
    image_raw_meta: str = ""
    image_format: str | None = None
    image_size_px: list[int] | None = None
    image_downscaled_for_ocr: bool = False
    image_sharpness: float | None = None
    ela_stats: dict[str, Any] = field(default_factory=dict)
    pages_total: int = 1
    pages_checked: int = 1
    pages_skipped: int = 0
    native_text: str = ""
    ocr_rows: list[OcrRow] = field(default_factory=list)
    full_text: str = ""
    avg_ocr_conf: float | None = None
    used_ocr: bool = False
    low_ocr_confidence: bool = False
    qr_payloads: list[str] = field(default_factory=list)
    looks_like_bill: bool = True
    timed_out: bool = False
    extraction_notes: list[str] = field(default_factory=list)
    timings_ms: dict[str, float] = field(default_factory=dict)


def compute_sha256(raw_bytes: bytes) -> str:
    return hashlib.sha256(raw_bytes).hexdigest()


def _compute_dhash_hex(pil_img) -> str | None:
    try:
        import numpy as np
        gray = pil_img.convert("L").resize((9, 8))
        arr = np.asarray(gray, dtype=np.int16)
        diff = arr[:, 1:] > arr[:, :-1]
        bits = 0
        for b in diff.flatten():
            bits = (bits << 1) | int(bool(b))
        return f"{bits:016x}"
    except Exception:
        return None


def _compute_sharpness(pil_img) -> float | None:
    """Laplacian variance on a small grayscale copy (numpy only, zero extra deps)."""
    try:
        import numpy as np
        g = pil_img.convert("L")
        if max(g.size) > 1000:
            ratio = 1000.0 / float(max(g.size))
            g = g.resize((max(1, int(g.size[0] * ratio)), max(1, int(g.size[1] * ratio))))
        arr = np.asarray(g, dtype=np.float32)
        if arr.shape[0] < 3 or arr.shape[1] < 3:
            return None
        lap = (
            arr[:-2, 1:-1]
            + arr[2:, 1:-1]
            + arr[1:-1, :-2]
            + arr[1:-1, 2:]
            - 4.0 * arr[1:-1, 1:-1]
        )
        return round(float(lap.var()), 2)
    except Exception:
        return None


def _compute_ela_stats(raw_bytes: bytes, pil_img) -> dict[str, Any]:
    """Error Level Analysis (ELA) variance stats on JPEG/re-saved images.
    STRICTLY advisory (can only produce WARN, never FAIL).
    """
    try:
        import numpy as np
        rgb = pil_img.convert("RGB")
        # Downscale for speed if huge
        if max(rgb.size) > 1200:
            ratio = 1200.0 / float(max(rgb.size))
            rgb = rgb.resize((max(1, int(rgb.size[0] * ratio)), max(1, int(rgb.size[1] * ratio))))
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=90)
        buf.seek(0)
        from PIL import Image
        resaved = Image.open(buf).convert("RGB")
        diff = np.abs(np.asarray(rgb, dtype=np.float32) - np.asarray(resaved, dtype=np.float32))
        mean_val = float(diff.mean())
        std_val = float(diff.std())
        # Block-level (16x16) max/median ratio detects pasted areas with different compression
        h, w, _ = diff.shape
        bh, bw = h // 16, w // 16
        block_ratio = 1.0
        if bh >= 2 and bw >= 2:
            cropped = diff[: bh * 16, : bw * 16].mean(axis=2)
            blocks = cropped.reshape(bh, 16, bw, 16).mean(axis=(1, 3))
            med = float(np.median(blocks))
            mx = float(np.percentile(blocks, 99))
            block_ratio = (mx / med) if med > 0.5 else 1.0
        return {
            "mean": round(mean_val, 2),
            "std": round(std_val, 2),
            "block_p99_median_ratio": round(block_ratio, 2),
        }
    except Exception:
        return {}


def _downscale_for_ocr(pil_img, max_dim: int) -> tuple[Any, bool]:
    w, h = pil_img.size
    longest = max(w, h)
    if longest <= max_dim:
        return pil_img, False
    scale = max_dim / float(longest)
    new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
    from PIL import Image
    return pil_img.resize(new_size, Image.Resampling.LANCZOS), True


def _extract_image_metadata_raw(raw_bytes: bytes, pil_img) -> tuple[dict[str, str], str]:
    """Read EXIF, PNG text chunks, JPEG comments, and raw XMP from original image bytes."""
    meta: dict[str, str] = {}
    chunks: list[str] = []
    # PIL info dict (PNG tEXt/iTXt/zTXt, JPEG comment, etc.)
    for k, v in (getattr(pil_img, "info", None) or {}).items():
        ks = str(k)
        if ks.lower() in ("exif", "icc_profile", "photoshop"):
            continue
        vs = v.decode("utf-8", "ignore") if isinstance(v, (bytes, bytearray)) else str(v)
        vs = vs.strip()[:500]
        if vs:
            meta[ks] = vs
            chunks.append(f"{ks}:{vs}")
    # EXIF tags (Software, Make, Model, ImageDescription, Artist, etc.)
    try:
        exif = pil_img.getexif()
        if exif:
            from PIL.ExifTags import TAGS
            for tag_id, val in exif.items():
                name = str(TAGS.get(tag_id, tag_id))
                if name in ("Software", "Make", "Model", "Artist", "ImageDescription", "ProcessingSoftware", "HostComputer"):
                    vs = str(val).strip()[:400]
                    if vs:
                        meta[f"EXIF:{name}"] = vs
                        chunks.append(f"{name}:{vs}")
    except Exception:
        pass
    # Scan original bytes for XMP packet / C2PA / JUMBF markers (first 256 KB + last 64 KB)
    sample = raw_bytes[:262144] + (raw_bytes[-65536:] if len(raw_bytes) > 262144 else b"")
    text_sample = sample.decode("latin-1", "ignore")
    for m in re.finditer(r"<x:xmpmeta[^>]*>.*?</x:xmpmeta>", text_sample, re.S | re.I):
        xmp_txt = m.group(0)[:4000]
        chunks.append(xmp_txt)
        meta["XMP"] = xmp_txt[:400]
    if "c2pa" in text_sample.lower() or "jumbf" in text_sample.lower():
        chunks.append("c2pa_marker_present")
        meta["C2PA"] = "present"
    return meta, "\n".join(chunks)


def _group_ocr_into_rows(raw_ocr: list | None, page: int, y_tol_ratio: float = 0.6) -> list[OcrRow]:
    """Group OCR boxes into horizontal rows sorted top-to-bottom, left-to-right."""
    if not raw_ocr:
        return []
    tokens: list[OcrToken] = []
    for item in raw_ocr:
        if not item or len(item) < 3:
            continue
        box, txt, conf = item[0], str(item[1] or "").strip(), float(item[2] or 0.0)
        if not txt:
            continue
        xs = [float(p[0]) for p in box]
        ys = [float(p[1]) for p in box]
        tokens.append(
            OcrToken(
                text=txt,
                conf=conf,
                x_min=min(xs),
                y_min=min(ys),
                x_max=max(xs),
                y_max=max(ys),
                page=page,
            )
        )
    if not tokens:
        return []
    tokens.sort(key=lambda t: (t.y_mid, t.x_min))

    row_groups: list[list[OcrToken]] = []
    for tok in tokens:
        placed = False
        for grp in reversed(row_groups):
            avg_y = sum(g.y_mid for g in grp) / len(grp)
            avg_h = sum(g.height for g in grp) / len(grp)
            if abs(tok.y_mid - avg_y) <= max(avg_h, tok.height) * y_tol_ratio:
                grp.append(tok)
                placed = True
                break
        if not placed:
            row_groups.append([tok])

    rows: list[OcrRow] = []
    for grp in row_groups:
        grp.sort(key=lambda t: t.x_min)
        joined = _normalize_row_spacing(" ".join(t.text for t in grp))
        avg_y = sum(t.y_mid for t in grp) / len(grp)
        rows.append(OcrRow(text=joined, tokens=grp, page=page, y_mid=avg_y))
    rows.sort(key=lambda r: r.y_mid)
    return rows


def _normalize_row_spacing(text: str) -> str:
    """Fix common OCR spacing artifacts: missing spaces around Rs/₹/labels, split currency/number."""
    s = (text or "").strip()
    s = re.sub(r"\s+", " ", s)
    # Insert space before currency when stuck to label ("TotalRs5000", "RoomRs.500")
    s = re.sub(r"([A-Za-z])(Rs\.?|RS\.?|INR|₹)\s*(\d)", r"\1 \2 \3", s)
    # Insert space between currency and digits ("Rs5000.00" -> "Rs 5000.00")
    s = re.sub(r"\b(Rs\.?|RS\.?|INR|₹)(\d)", r"\1 \2", s)
    # Common joined invoice labels from RapidOCR
    s = re.sub(r"\bGRAND\s*TOTAL\b|\bGRANDTOTAL\b", "GRAND TOTAL", s, flags=re.I)
    s = re.sub(r"\bSUB\s*TOTAL\b|\bSUBTOTAL\b", "SUBTOTAL", s, flags=re.I)
    s = re.sub(r"\bTAX\s*INVOICE\b|\bTAXINVOICE\b", "TAX INVOICE", s, flags=re.I)
    s = re.sub(r"\bInvoice\s*No\b|\bInvoiceNo\b", "Invoice No", s, flags=re.I)
    s = re.sub(r"\bInvoice\s*Date\b|\bInvoiceDate\b", "Invoice Date", s, flags=re.I)
    s = re.sub(r"\bBill\s*No\b|\bBillNo\b", "Bill No", s, flags=re.I)
    s = re.sub(r"\bCGST(\d)", r"CGST \1", s, flags=re.I)
    s = re.sub(r"\bSGST(\d)", r"SGST \1", s, flags=re.I)
    s = re.sub(r"\bIGST(\d)", r"IGST \1", s, flags=re.I)
    s = re.sub(r"\bGST(\d)", r"GST \1", s, flags=re.I)
    s = re.sub(r"(GSTIN)\s*:\s*", r"\1: ", s, flags=re.I)
    # Rejoin isolated currency symbol separated by space from amount ("Rs   330.00" -> "Rs 330.00")
    s = re.sub(r"\b(Rs\.?|RS\.?|INR|₹)\s+(\d[\d,]*(?:\.\d{1,2})?)", r"Rs \2", s)
    return re.sub(r"\s+", " ", s).strip()


def _decode_qr_barcodes(pil_img) -> list[str]:
    """Decode QR/barcodes using zxing-cpp (with a grayscale retry on dense/low-contrast images)."""
    try:
        import numpy as np
        import zxingcpp
    except Exception:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for variant in (pil_img.convert("RGB"), pil_img.convert("L")):
        try:
            arr = np.asarray(variant)
            codes = zxingcpp.read_barcodes(arr)
            for c in codes:
                val = str(getattr(c, "text", "") or "").strip()
                if val and val not in seen:
                    seen.add(val)
                    out.append(val)
        except Exception:
            continue
        if out:
            break
    return out


_BILL_INDICATOR_RE = re.compile(
    r"\b(?:invoice|tax\s*invoice|receipt|bill|gstin|gst|cgst|sgst|igst|sub\s*total|grand\s*total|"
    r"total\s*amount|amount\s*due|room\s*tariff|folio|merchant|cash\s*memo|payment\s*summary|"
    r"hsn|sac|order\s*id|table\s*no|fare|boarding|ticket|qty|rate|amount|rs\.?|inr|₹)\b",
    re.I,
)
_AMOUNT_RE = re.compile(r"\b\d{1,3}(?:,\d{2,3})*\.\d{2}\b|(?:Rs\.?|INR|₹)\s*\d", re.I)


def _detect_looks_like_bill(text: str) -> bool:
    t = text or ""
    if len(t.strip()) < 10:
        return False
    hits = len(_BILL_INDICATOR_RE.findall(t))
    amt_hits = len(_AMOUNT_RE.findall(t))
    if hits >= 2 and amt_hits >= 1:
        return True
    if hits >= 3:
        return True
    return False


def _detect_file_kind(raw_bytes: bytes, filename: str, content_type: str) -> str:
    ct = (content_type or "").lower()
    fn = (filename or "").lower()
    if raw_bytes.startswith(b"%PDF-") or ct == "application/pdf" or fn.endswith(".pdf"):
        return "pdf"
    if (
        raw_bytes.startswith(b"\xff\xd8\xff")
        or raw_bytes.startswith(b"\x89PNG\r\n\x1a\n")
        or (raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WEBP")
        or ct.startswith("image/")
        or fn.endswith((".jpg", ".jpeg", ".png", ".webp"))
    ):
        return "image"
    if ct.startswith("text/") or fn.endswith(".txt"):
        return "text"
    return "unknown"


def extract_bill_content(
    raw_bytes: bytes,
    filename: str,
    content_type: str,
    cfg: dict[str, Any],
    *,
    deadline_monotonic: float | None = None,
) -> ExtractedBill:
    """Extract text, OCR rows, QR payloads, metadata, and hashes deterministically (zero AI)."""
    t_start = time.perf_counter()
    ocr_cfg = cfg.get("ocr", {})
    max_dim = int(ocr_cfg.get("max_image_dim_px", 1800))
    pdf_scale = float(ocr_cfg.get("pdf_render_scale", 2.0))
    max_pages = int(ocr_cfg.get("max_pdf_pages", 3))
    y_tol = float(ocr_cfg.get("row_y_tolerance_ratio", 0.6))
    min_avg_conf = float(ocr_cfg.get("min_avg_confidence", 0.55))
    blur_low = float(ocr_cfg.get("blur_laplacian_low_conf", 18.0))
    budget = float(ocr_cfg.get("time_budget_seconds", 40.0))
    deadline = deadline_monotonic if deadline_monotonic is not None else (time.monotonic() + budget)

    kind = _detect_file_kind(raw_bytes, filename, content_type)
    eb = ExtractedBill(file_kind=kind, sha256=compute_sha256(raw_bytes))

    if kind == "text":
        txt = raw_bytes.decode("utf-8", "replace")
        eb.native_text = txt
        eb.full_text = txt
        eb.looks_like_bill = _detect_looks_like_bill(txt)
        eb.timings_ms["total_extract"] = round((time.perf_counter() - t_start) * 1000, 1)
        return eb

    if kind == "image":
        from PIL import Image
        try:
            pil_orig = Image.open(io.BytesIO(raw_bytes))
            pil_orig.load()
        except Exception as exc:
            eb.extraction_notes.append(f"Image could not be decoded: {exc}")
            eb.looks_like_bill = False
            eb.timings_ms["total_extract"] = round((time.perf_counter() - t_start) * 1000, 1)
            return eb

        eb.image_format = (pil_orig.format or "").upper() or None
        eb.image_size_px = [int(pil_orig.size[0]), int(pil_orig.size[1])]
        meta, raw_meta_text = _extract_image_metadata_raw(raw_bytes, pil_orig)
        eb.metadata = meta
        eb.image_raw_meta = raw_meta_text
        eb.has_inspectable_metadata = bool(meta or raw_meta_text.strip())
        eb.dhash_hex = _compute_dhash_hex(pil_orig)
        eb.image_sharpness = _compute_sharpness(pil_orig)
        eb.ela_stats = _compute_ela_stats(raw_bytes, pil_orig)

        ocr_img, downscaled = _downscale_for_ocr(pil_orig.convert("RGB"), max_dim)
        eb.image_downscaled_for_ocr = downscaled

        # QR check (on downscaled image first, fast)
        if time.monotonic() < deadline:
            t0 = time.perf_counter()
            eb.qr_payloads = _decode_qr_barcodes(ocr_img)
            eb.timings_ms["qr"] = round((time.perf_counter() - t0) * 1000, 1)
        else:
            eb.timed_out = True
            eb.extraction_notes.append("Time budget reached before QR scan.")

        # OCR check
        if time.monotonic() < deadline:
            try:
                import numpy as np
                t0 = time.perf_counter()
                engine = _get_ocr_engine()
                arr = np.asarray(ocr_img)
                raw_ocr, _elapse = engine(arr)
                eb.timings_ms["ocr"] = round((time.perf_counter() - t0) * 1000, 1)
                eb.used_ocr = True
                eb.ocr_rows = _group_ocr_into_rows(raw_ocr, page=1, y_tol_ratio=y_tol)
                confs = [float(item[2]) for item in (raw_ocr or []) if len(item) >= 3]
                eb.avg_ocr_conf = round(sum(confs) / len(confs), 3) if confs else 0.0
                eb.full_text = "\n".join(r.text for r in eb.ocr_rows)
                if not confs or eb.avg_ocr_conf < min_avg_conf:
                    eb.low_ocr_confidence = True
                    eb.extraction_notes.append(f"Low OCR confidence ({eb.avg_ocr_conf:.2f} < {min_avg_conf:.2f}).")
                if eb.image_sharpness is not None and eb.image_sharpness < blur_low and (eb.avg_ocr_conf or 0.0) < 0.78:
                    eb.low_ocr_confidence = True
                    eb.extraction_notes.append(f"Image appears blurry (sharpness {eb.image_sharpness:.1f}).")
            except Exception as exc:
                eb.low_ocr_confidence = True
                eb.extraction_notes.append(f"Local OCR unavailable: {exc}")
        else:
            eb.timed_out = True
            eb.extraction_notes.append("Time budget reached before OCR.")

        eb.looks_like_bill = _detect_looks_like_bill(eb.full_text)
        eb.timings_ms["total_extract"] = round((time.perf_counter() - t_start) * 1000, 1)
        return eb

    if kind == "pdf":
        # Raw PDF structural inspection on original bytes
        eb.pdf_eof_count = raw_bytes.count(b"%%EOF")
        tail_sample = raw_bytes.decode("latin-1", "ignore")
        eb.pdf_has_signature = bool(
            re.search(r"/ByteRange\s*\[", tail_sample) or re.search(r"/Type\s*/Sig\b", tail_sample)
        )
        xmp_hits = re.findall(r"<x:xmpmeta[^>]*>.*?</x:xmpmeta>", tail_sample, re.S | re.I)
        eb.pdf_raw_xmp = "\n".join(h[:3000] for h in xmp_hits[:2])

        # Native text & metadata via pypdf
        try:
            from pypdf import PdfReader
            reader = PdfReader(io.BytesIO(raw_bytes))
            eb.pages_total = len(reader.pages)
            info = reader.metadata or {}
            for k, v in info.items():
                ks = str(k).lstrip("/")
                vs = str(v).strip()[:400] if v is not None else ""
                if vs:
                    eb.metadata[ks] = vs
            eb.has_inspectable_metadata = bool(eb.metadata or eb.pdf_raw_xmp or eb.pdf_eof_count > 0)
            pages_to_read = min(eb.pages_total, max_pages)
            native_parts: list[str] = []
            for idx in range(pages_to_read):
                txt = (reader.pages[idx].extract_text() or "").strip()
                if txt:
                    native_parts.append(txt)
            eb.native_text = "\n".join(native_parts)
            eb.pages_checked = pages_to_read
            eb.pages_skipped = max(0, eb.pages_total - pages_to_read)
            if eb.pages_skipped > 0:
                eb.extraction_notes.append(
                    f"PDF has {eb.pages_total} pages; only first {pages_to_read} checked ({eb.pages_skipped} skipped)."
                )
        except Exception as exc:
            eb.extraction_notes.append(f"PDF text extraction note: {exc}")

        # Render pages via pypdfium2 for QR scan and (if native text is sparse) OCR
        need_ocr = len(eb.native_text.strip()) < 40
        all_rows: list[OcrRow] = []
        all_confs: list[float] = []
        qr_seen: set[str] = set()
        t_rend = 0.0
        t_qr = 0.0
        t_ocr = 0.0
        try:
            import numpy as np
            import pypdfium2 as pdfium
            pdf = pdfium.PdfDocument(raw_bytes)
            eb.pages_total = max(eb.pages_total, len(pdf))
            limit = min(len(pdf), max_pages)
            checked = 0
            for idx in range(limit):
                if time.monotonic() >= deadline:
                    eb.timed_out = True
                    eb.extraction_notes.append(f"Time budget reached after {checked}/{eb.pages_total} PDF pages.")
                    break
                r0 = time.perf_counter()
                pil_page = pdf[idx].render(scale=pdf_scale).to_pil().convert("RGB")
                t_rend += (time.perf_counter() - r0) * 1000
                if idx == 0:
                    eb.dhash_hex = _compute_dhash_hex(pil_page)
                    eb.image_size_px = [int(pil_page.size[0]), int(pil_page.size[1])]
                    eb.image_sharpness = _compute_sharpness(pil_page)
                proc_img, ds = _downscale_for_ocr(pil_page, max_dim)
                if ds:
                    eb.image_downscaled_for_ocr = True

                # QR scan on rendered page
                q0 = time.perf_counter()
                for code in _decode_qr_barcodes(proc_img):
                    if code not in qr_seen:
                        qr_seen.add(code)
                        eb.qr_payloads.append(code)
                t_qr += (time.perf_counter() - q0) * 1000

                # OCR only if native text layer was sparse/absent
                if need_ocr and time.monotonic() < deadline:
                    o0 = time.perf_counter()
                    engine = _get_ocr_engine()
                    raw_ocr, _elapse = engine(np.asarray(proc_img))
                    t_ocr += (time.perf_counter() - o0) * 1000
                    eb.used_ocr = True
                    page_rows = _group_ocr_into_rows(raw_ocr, page=idx + 1, y_tol_ratio=y_tol)
                    all_rows.extend(page_rows)
                    for item in (raw_ocr or []):
                        if len(item) >= 3:
                            all_confs.append(float(item[2]))
                elif need_ocr:
                    eb.timed_out = True
                    eb.extraction_notes.append(f"Time budget reached before OCR on page {idx + 1}.")
                    break
                checked += 1
            pdf.close()
            eb.pages_checked = checked
            eb.pages_skipped = max(0, eb.pages_total - checked)
            if eb.pages_skipped > 0 and not any("skipped" in n for n in eb.extraction_notes):
                eb.extraction_notes.append(
                    f"PDF has {eb.pages_total} pages; only first {checked} checked ({eb.pages_skipped} skipped)."
                )
        except Exception as exc:
            eb.extraction_notes.append(f"PDF render/OCR note: {exc}")

        eb.timings_ms["pdf_render"] = round(t_rend, 1)
        eb.timings_ms["qr"] = round(t_qr, 1)
        if t_ocr > 0:
            eb.timings_ms["ocr"] = round(t_ocr, 1)

        if eb.used_ocr:
            eb.ocr_rows = all_rows
            eb.avg_ocr_conf = round(sum(all_confs) / len(all_confs), 3) if all_confs else 0.0
            if not all_confs or eb.avg_ocr_conf < min_avg_conf:
                eb.low_ocr_confidence = True
                eb.extraction_notes.append(f"Low OCR confidence ({eb.avg_ocr_conf:.2f} < {min_avg_conf:.2f}).")
            ocr_text = "\n".join(r.text for r in all_rows)
            eb.full_text = f"{eb.native_text}\n{ocr_text}".strip() if eb.native_text else ocr_text
        else:
            eb.full_text = eb.native_text

        eb.looks_like_bill = _detect_looks_like_bill(eb.full_text)
        eb.timings_ms["total_extract"] = round((time.perf_counter() - t_start) * 1000, 1)
        return eb

    eb.looks_like_bill = False
    eb.extraction_notes.append("Unsupported file type.")
    eb.timings_ms["total_extract"] = round((time.perf_counter() - t_start) * 1000, 1)
    return eb
