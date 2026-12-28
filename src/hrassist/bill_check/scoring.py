"""Deterministic scoring engine for HR Bill Check."""
from __future__ import annotations

from typing import Any


def score_checks(
    checks: list[dict[str, Any]],
    cfg: dict[str, Any],
    *,
    looks_like_bill: bool = True,
    cap_triggers: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute percentage score, opinion, caps, and plain-language summary.

    Rules:
      - pass = full weight, warn = half weight, fail = 0, not_checked = excluded.
      - score = round(earned / checkable * 100).
      - Bands: 85-100 "No red flags", 60-84 "Needs review", <60 "Suspicious".
      - Under 60 checkable points (with NO cap trigger): "Cannot judge", score=None.
      - Non-bill image (with NO cap trigger): "Cannot judge: does not look like a bill", score=None.
      - Cap triggers STILL force "Suspicious" even if checkable < 60 or non-bill.
    """
    bands = cfg.get("bands", {})
    no_red_min = int(bands.get("no_red_flags_min", 85))
    review_min = int(bands.get("needs_review_min", 60))
    min_checkable = int(cfg.get("min_checkable_points", 60))
    disclaimer = str(
        cfg.get(
            "disclaimer",
            "This score shows the share of automated checks passed, not the probability that the bill is real.",
        )
    )

    earned = 0.0
    checkable = 0.0
    for c in checks:
        w = float(c.get("weight", 0.0))
        st = str(c.get("status", "not_checked")).lower()
        if st == "not_checked":
            c["points"] = None
            continue
        checkable += w
        if st == "pass":
            pts = w
        elif st == "warn":
            pts = w * 0.5
        else:
            pts = 0.0
        c["points"] = round(pts, 1)
        earned += pts

    triggers = list(cap_triggers or [])
    active_cap = min((int(t["cap"]) for t in triggers), default=None)
    cap_reasons = [str(t["reason"]) for t in triggers if t.get("reason")]

    # Non-bill override (unless a cap trigger applies)
    if not looks_like_bill and not triggers:
        return {
            "score": None,
            "opinion": "Cannot judge: does not look like a bill",
            "earned_points": round(earned, 1),
            "checkable_points": round(checkable, 1),
            "cap_applied": None,
            "cap_triggers": [],
            "disclaimer": disclaimer,
            "checks": checks,
        }

    # Insufficient checkable points override (unless a cap trigger applies)
    if checkable < min_checkable and not triggers:
        return {
            "score": None,
            "opinion": "Cannot judge",
            "earned_points": round(earned, 1),
            "checkable_points": round(checkable, 1),
            "cap_applied": None,
            "cap_triggers": [],
            "disclaimer": disclaimer,
            "checks": checks,
        }

    raw_score = int(round((earned / checkable) * 100.0)) if checkable > 0 else 0
    final_score = min(raw_score, active_cap) if active_cap is not None else raw_score

    if final_score >= no_red_min:
        opinion = "No red flags"
    elif final_score >= review_min:
        opinion = "Needs review"
    else:
        opinion = "Suspicious"

    # Cap triggers with cap <= 30 or under-checkable cap always show Suspicious
    if active_cap is not None and active_cap < review_min:
        opinion = "Suspicious"

    return {
        "score": final_score,
        "raw_score": raw_score,
        "opinion": opinion,
        "earned_points": round(earned, 1),
        "checkable_points": round(checkable, 1),
        "cap_applied": active_cap,
        "cap_triggers": cap_reasons,
        "disclaimer": disclaimer,
        "checks": checks,
    }
