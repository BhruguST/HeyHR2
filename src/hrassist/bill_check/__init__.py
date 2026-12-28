"""Deterministic, zero-AI HR Bill Check package.

No LLM, vision-language model, or external AI API is ever imported or called here.
OCR (rapidocr-onnxruntime), QR decoding (zxing-cpp), PDF rendering (pypdfium2),
and image processing (Pillow / numpy / cv2-headless) are ALL lazily imported inside
extraction functions so chat routes pay zero import or memory overhead.
"""
from .config import load_config
from .runner import run_bill_check

__all__ = ["load_config", "run_bill_check"]
