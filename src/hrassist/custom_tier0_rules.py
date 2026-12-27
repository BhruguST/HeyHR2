"""Dynamic Tier 0 Rule Compiler & Strict Evaluator for Newly Uploaded HR Policies.

Whenever an HR Admin uploads a new policy handbook (.pdf or .md) containing brand-new
policy domains outside the 7 built-in engines (e.g., Sabbatical, Education/Certification,
Referral Bonus, Equipment/Laptop, Bereavement, CSR, Social Media, Pet Policy, etc.),
this module breaks every clause into structured, clause-grounded Tier 0 rules:

  1. Live One-Shot LLM Compiler (optional, metered once at upload time when GROQ_API_KEY is set):
     - Extracts atomic single-intent Tier 0 rules per clause.
     - Strictly verifies EVERY compiled rule against the live source clause:
         * `source_clause` must exist in the uploaded domain's active chunks.
         * Every numeric figure (Rs / days / weeks / months / years / %) in the compiled
           answer must appear verbatim in the source clause text (zero hallucinated figures).
         * Clause SHA-256 fingerprint is stored so stale rules auto-refuse if a clause changes.
  2. Deterministic Zero-LLM Compiler (always available offline or as fallback, <2 ms, ₹0.00):
     - Breaks every clause into a verified single-intent Tier 0 rule, extracting:
         * Grade-specific caps (L1–L5 -> exact grade answer) when present in the clause.
         * Numeric limits, timelines, and percentages.
         * Explicit yes/no allow/prohibit leads.
         * Positive token vocabulary for strict hybrid-router coverage verification.

At query time under `opt-hybrid-tier0`, compiled custom rules STILL go through all 6 gates:
  - Unified safety screen runs first (never skipped).
  - Positive token coverage + zero unconsumed numbers + no back-references + no earlier user facts.
  - Active clause + SHA match + ask-type answerability verification.
Any nuanced, multi-condition, numeric-math, or exception query falls through cleanly to RAG + LLM.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from typing import Any

from pydantic import BaseModel, Field

from . import config, llm
from .meter import llm_cost
from .rules import RuleMatch

_ALPHA_RE = re.compile(r"[A-Za-z]+")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_GRADE_RE = re.compile(r"\b(L[1-5])\b", re.I)
_AMOUNT_TOKEN_RE = re.compile(
    r"(?:rs\.?|inr|₹)\s*([\d,]+(?:\.\d+)?)"
    r"|\b(\d+(?:\.\d+)?)\s*(?:%|percent\b|calendar\s+days?|working\s+days?|consecutive\s+days?|days?|weeks?|months?|years?|hours?|hrs?)\b",
    re.I,
)
_NUMERIC_TEXT_RE = re.compile(r"\b(\d{1,3}(?:,\d{2,3})+|\d+(?:\.\d+)?)\b")
_EXCEPTION_RE = re.compile(
    r"\b(?:exceptions?|waivers?|waiv(?:e|ing|ed)|overrid(?:e|ing)|exempt(?:ion|s)?|special\s+case|special\s+approval)\b",
    re.I,
)
_GENERIC_STOPWORDS: frozenset[str] = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "can", "could",
    "did", "do", "does", "for", "from", "get", "has", "have", "he", "her", "here", "his",
    "how", "i", "if", "in", "into", "is", "it", "its", "may", "me", "might", "must", "my",
    "no", "not", "of", "on", "only", "or", "our", "per", "please", "policy", "policies",
    "rule", "rules", "shall", "she", "should", "staff", "that", "the", "their", "them",
    "there", "these", "they", "this", "those", "to", "under", "up", "us", "was", "we",
    "were", "what", "when", "where", "which", "who", "will", "with", "would", "yes", "you",
    "your", "employee", "employees", "company", "organization", "general", "section", "clause",
})

_CUSTOM_COMPILE_SYSTEM = """You are an HR policy rule compiler. Convert the provided policy clauses into strict JSON Tier 0 single-intent lookup rules.
Rules:
1. Return ONLY valid JSON matching this schema:
{
  "rules": [
    {
      "source_clause": "exact clause ID from input (e.g. S1.1)",
      "title": "short 3-6 word topic title",
      "ask_types": ["amount" | "yes_no" | "deadline" | "who" | "general"],
      "required_any": [["primary_keyword", "synonym"], ["second_concept", "synonym"]],
      "positive_vocab": ["word1", "word2", "..."],
      "requires_grade": false,
      "grade_answers": {},
      "yes_no_lead": null,
      "answer": "Concise 1-2 sentence direct policy answer strictly grounded in the clause text, citing (Clause <id>)."
    }
  ]
}
2. NEVER invent numbers, caps, timelines, emails, or conditions not verbatim in the source clause.
3. Keep `required_any` to 1-2 tight concept groups that uniquely identify that clause's topic.
4. Put ONLY domain-specific words from the clause in `positive_vocab` (lowercase single alpha words).
5. If a clause defines different amounts/entitlements per grade L1-L5, set `requires_grade: true` and populate `grade_answers` with keys "L1".."L5", each citing (Clause <id>).
6. If the clause clearly permits or prohibits an action, set `yes_no_lead` to "Yes" or "No"; otherwise null.
7. Output valid JSON only — no markdown fences, no commentary."""


def _clause_sha(text: str) -> str:
    norm = re.sub(r"\s+", " ", (text or "").strip())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:12]


def _stem_light(tok: str) -> str:
    t = (tok or "").lower()
    if len(t) > 4 and t.endswith("ies"):
        return t[:-3] + "y"
    if len(t) > 4 and t.endswith("es") and not t.endswith(("ses", "xes", "zes")):
        return t[:-1]
    if len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
        return t[:-1]
    return t


def _alpha_words(text: str) -> list[str]:
    return [w.lower() for w in _ALPHA_RE.findall(text or "") if len(w) >= 2]


def _extract_numbers_set(text: str) -> set[str]:
    cleaned = re.sub(r"\b[A-Za-z]?\d+(?:\.\d+)+\b", " ", text or "")  # strip clause IDs like S1.1
    cleaned = re.sub(r"\bl[1-5]\b", " ", cleaned, flags=re.I)
    out: set[str] = set()
    for m in _NUMERIC_TEXT_RE.finditer(cleaned):
        raw = m.group(1).replace(",", "")
        try:
            v = float(raw)
            out.add(str(int(v)) if v.is_integer() else f"{v:g}")
        except ValueError:
            pass
    return out


def _numbers_grounded_in_clause(answer_text: str, clause_text: str) -> bool:
    """Every numeric value in the compiled answer must exist verbatim in the source clause text."""
    ans_nums = _extract_numbers_set(answer_text)
    if not ans_nums:
        return True
    clause_nums = _extract_numbers_set(clause_text)
    return ans_nums.issubset(clause_nums)


def _ensure_clause_citation(text: str, clause_id: str) -> str:
    s = (text or "").strip()
    if not s:
        return s
    if re.search(rf"\bclause\s+{re.escape(clause_id)}\b", s, re.I):
        return s
    if s.endswith("."):
        return f"{s[:-1]} (Clause {clause_id})."
    return f"{s} (Clause {clause_id})."


class CompiledTier0Rule(BaseModel):
    rule_id: str
    domain: str
    source_clause: str
    title: str
    ask_types: list[str] = Field(default_factory=lambda: ["general"])
    required_any: list[list[str]] = Field(default_factory=list)
    positive_vocab: list[str] = Field(default_factory=list)
    requires_grade: bool = False
    grade_answers: dict[str, str] = Field(default_factory=dict)
    yes_no_lead: str | None = None
    has_amount: bool = False
    answer: str
    clause_text_sha: str = ""
    compiler_mode: str = "deterministic"


class CustomDomainRuleSet(BaseModel):
    domain: str
    policy_version: str = "1.0"
    compiler_mode: str = "deterministic"
    rules: list[CompiledTier0Rule] = Field(default_factory=list)


def _extract_grade_answers_from_clause(clause_id: str, title: str, text: str) -> dict[str, str]:
    """Deterministically extract per-grade caps/rules (L1–L5) when explicitly listed in a clause."""
    # Look for patterns like "L1: Rs 25,000", "L1 and L2: Rs 20,000", "L3 Rs 50,000", "L4/L5: Rs 1,00,000"
    found: dict[str, str] = {}
    grade_val_pat = re.compile(
        r"\b(L[1-5](?:\s*(?:,|/|and|to|-)\s*L[1-5])*)\s*[:\-–—]?\s*"
        r"((?:up\s+to\s+)?(?:rs\.?|inr|₹)\s*[\d,]+(?:\.\d+)?(?:\s*(?:per\s+\w+|/\w+|annually|per\s+year|per\s+month))?"
        r"|\d+(?:\.\d+)?\s*(?:working\s+|calendar\s+)?(?:days?|weeks?|months?|years?|%))",
        re.I,
    )
    for m in grade_val_pat.finditer(text or ""):
        g_spec = m.group(1)
        val_str = re.sub(r"\s+", " ", m.group(2).strip())
        grades = re.findall(r"L[1-5]", g_spec, re.I)
        if re.search(r"\bto\b|-", g_spec, re.I) and len(grades) == 2:
            lo = int(grades[0][1])
            hi = int(grades[1][1])
            if lo <= hi:
                grades = [f"L{k}" for k in range(lo, hi + 1)]
        for g in grades:
            gu = g.upper()
            if gu not in found:
                found[gu] = _ensure_clause_citation(
                    f"For {gu} ({title}), the policy allowance is {val_str}.",
                    clause_id,
                )
    return found


def _infer_yes_no_lead(text: str) -> str | None:
    low = (text or "").lower()
    if re.search(r"\b(?:not\s+permitted|not\s+allowed|strictly\s+prohibited|prohibited|forbidden|not\s+eligible|ineligible|cannot\s+be\s+claimed)\b", low):
        return "No"
    if re.search(r"\b(?:may\s+avail|are\s+eligible|is\s+permitted|is\s+allowed|can\s+apply|can\s+claim|entitled\s+to|reimbursable\s+up\s+to|provided\s+up\s+to)\b", low):
        return "Yes"
    return None


def _summarize_clause_answer(clause_id: str, text: str) -> str:
    clean = re.sub(r"\s+", " ", (text or "").strip())
    sents = [s.strip() for s in _SENT_SPLIT_RE.split(clean) if s.strip()]
    if not sents:
        return f"(Clause {clause_id})"
    ans = sents[0]
    if len(sents) > 1 and len(ans) + len(sents[1]) + 1 <= 290:
        ans = f"{ans} {sents[1]}"
    if len(ans) > 320:
        ans = ans[:317].rstrip(" ,;:") + "..."
    return _ensure_clause_citation(ans, clause_id)


def compile_deterministic_custom_rules(
    domain: str,
    chunks: list[dict[str, Any]],
    version: str = "1.0",
) -> CustomDomainRuleSet:
    """Zero-LLM deterministic Tier 0 rule compiler for ANY uploaded custom policy domain."""
    dom = (domain or "").strip().lower()
    dom_words = [w for w in _alpha_words(dom.replace("_", " ")) if w not in _GENERIC_STOPWORDS]
    rules: list[CompiledTier0Rule] = []
    prefix = re.sub(r"[^A-Z0-9]+", "_", dom.upper()).strip("_")[:14] or "CUSTOM"

    for idx, ch in enumerate(chunks or [], 1):
        clause = str(ch.get("clause") or f"C{idx}").strip()
        title = str(ch.get("title") or f"Clause {clause}").strip()
        text = str(ch.get("text") or "").strip()
        if not text:
            continue

        title_words = [w for w in _alpha_words(title) if w not in _GENERIC_STOPWORDS and len(w) >= 3]
        text_words = [w for w in _alpha_words(text) if w not in _GENERIC_STOPWORDS and len(w) >= 3]
        # Build required concept groups: title keywords + domain anchor (if multiple chunks exist)
        req_groups: list[list[str]] = []
        if len(chunks) == 1:
            primary = sorted(set(dom_words + title_words[:4]))
            if primary:
                req_groups.append(primary)
        else:
            if title_words:
                # Primary topic group from clause title
                req_groups.append(sorted(set(title_words[:5])))
            elif dom_words:
                req_groups.append(sorted(set(dom_words)))
            if dom_words and not any(dw in title_words for dw in dom_words):
                # Optional secondary tie-in ONLY if clause title doesn't already mention domain
                pass

        grade_answers = _extract_grade_answers_from_clause(clause, title, text)
        requires_grade = bool(grade_answers)
        ans = _summarize_clause_answer(clause, text)
        has_amt = bool(_AMOUNT_TOKEN_RE.search(ans)) or any(bool(_AMOUNT_TOKEN_RE.search(v)) for v in grade_answers.values())
        yes_no_lead = _infer_yes_no_lead(text)

        ask_types = ["general"]
        if has_amt:
            ask_types.append("amount")
        if re.search(r"\b(?:within\s+\d+|deadline|days?\s+(?:before|after|of)|months?\s+(?:of|prior)|notice|window|timeline)\b", text, re.I):
            ask_types.append("deadline")
        if re.search(r"\b(?:manager|department\s+head|hr\b|finance|committee|approv(?:al|er|ed\s+by)|sign-?off)\b", text, re.I):
            ask_types.append("who")
        if yes_no_lead is not None:
            ask_types.append("yes_no")

        # Positive vocabulary: strictly domain words + title words + clause words (never open-ended wildcard!)
        vocab_set = set(dom_words) | set(title_words) | set(text_words)
        # Add simple stems for plural/singular flexibility
        vocab_set |= {_stem_light(w) for w in list(vocab_set)}

        rules.append(
            CompiledTier0Rule(
                rule_id=f"CUST-{prefix}-{idx:02d}",
                domain=dom,
                source_clause=clause,
                title=title,
                ask_types=sorted(set(ask_types)),
                required_any=req_groups,
                positive_vocab=sorted(vocab_set),
                requires_grade=requires_grade,
                grade_answers=grade_answers,
                yes_no_lead=yes_no_lead,
                has_amount=has_amt,
                answer=ans,
                clause_text_sha=_clause_sha(text),
                compiler_mode="deterministic",
            )
        )

    return CustomDomainRuleSet(
        domain=dom,
        policy_version=str(version),
        compiler_mode="deterministic",
        rules=rules,
    )


def compile_custom_domain_rules(
    domain: str,
    chunks: list[dict[str, Any]],
    version: str = "1.0",
    *,
    use_llm: bool = True,
) -> tuple[CustomDomainRuleSet, dict[str, Any]]:
    """Compile Tier 0 rules for ANY uploaded custom policy domain.

    Uses a single metered LLM call when `use_llm=True` and `GROQ_API_KEY` is available,
    verifying every rule strictly against the source clauses (clause existence + zero hallucinated
    numbers). Automatically falls back to deterministic clause compilation when offline or if
    LLM extraction produces no verified rules.
    """
    dom = (domain or "").strip().lower()
    det_rs = compile_deterministic_custom_rules(dom, chunks, version=version)
    chunk_by_clause = {str(c.get("clause") or "").strip(): c for c in (chunks or []) if c.get("clause")}

    if not use_llm or not chunks or not config.has_provider_api_key(config.resolve_model("small")):
        return det_rs, {
            "compiled": bool(det_rs.rules),
            "mode": "deterministic_compiled",
            "rules_count": len(det_rs.rules),
            "rule_ids": [r.rule_id for r in det_rs.rules],
            "cost_inr": 0.0,
        }

    model = config.resolve_model("small")
    doc_text = "\n\n".join(
        f"Clause {c.get('clause')} — {c.get('title')}\n{c.get('text')}" for c in chunks[:20]
    )
    user_prompt = f"Policy domain: {dom}\nVersion: {version}\n\n{doc_text}\n\nReturn JSON only."
    t0 = time.perf_counter()
    try:
        raw, in_tok, out_tok, used_model = llm.complete_with_model(
            model,
            _CUSTOM_COMPILE_SYSTEM,
            user_prompt,
            max_tokens=1600,
            temperature=0.0,
            timeout=35.0,
        )
        cost_inr = llm_cost(used_model, in_tok, out_tok)
        m_json = re.search(r"\{.*\}", raw or "", re.S)
        if not m_json:
            raise ValueError("No JSON object returned by LLM rule compiler")
        parsed = json.loads(m_json.group(0))
        raw_rules = parsed.get("rules") or []
        if not isinstance(raw_rules, list):
            raise ValueError("LLM rules payload is not a list")

        prefix = re.sub(r"[^A-Z0-9]+", "_", dom.upper()).strip("_")[:14] or "CUSTOM"
        dom_words = [w for w in _alpha_words(dom.replace("_", " ")) if w not in _GENERIC_STOPWORDS]
        verified: list[CompiledTier0Rule] = []
        covered_clauses: set[str] = set()

        for idx, rr in enumerate(raw_rules, 1):
            if not isinstance(rr, dict):
                continue
            cid = str(rr.get("source_clause") or "").strip()
            src_chunk = chunk_by_clause.get(cid)
            if not src_chunk:
                continue
            src_text = str(src_chunk.get("text") or "")
            src_title = str(src_chunk.get("title") or rr.get("title") or f"Clause {cid}").strip()
            ans = _ensure_clause_citation(str(rr.get("answer") or "").strip(), cid)
            if not ans or not _numbers_grounded_in_clause(ans, src_text):
                continue

            req_grade = bool(rr.get("requires_grade"))
            g_ans_clean: dict[str, str] = {}
            if isinstance(rr.get("grade_answers"), dict):
                for gk, gv in rr["grade_answers"].items():
                    gku = str(gk or "").strip().upper()
                    if gku in ("L1", "L2", "L3", "L4", "L5") and str(gv or "").strip():
                        cand_ga = _ensure_clause_citation(str(gv).strip(), cid)
                        if _numbers_grounded_in_clause(cand_ga, src_text):
                            g_ans_clean[gku] = cand_ga
            if req_grade and not g_ans_clean:
                req_grade = False

            raw_req = rr.get("required_any") or []
            req_groups: list[list[str]] = []
            for grp in raw_req:
                if isinstance(grp, list):
                    toks = sorted({w.lower() for g in grp for w in _alpha_words(str(g)) if w not in _GENERIC_STOPWORDS})
                    if toks:
                        req_groups.append(toks)
                elif isinstance(grp, str):
                    toks = sorted({w.lower() for w in _alpha_words(grp) if w not in _GENERIC_STOPWORDS})
                    if toks:
                        req_groups.append(toks)
            if not req_groups:
                tw = [w for w in _alpha_words(src_title) if w not in _GENERIC_STOPWORDS and len(w) >= 3]
                req_groups = [sorted(set(tw[:4] or dom_words))] if (tw or dom_words) else []
            if not req_groups:
                continue

            # Build strictly bounded positive vocabulary (clause words + title + domain + LLM vocab)
            pv = set(dom_words) | set(_alpha_words(src_title)) | set(_alpha_words(src_text))
            for w in (rr.get("positive_vocab") or []):
                pv.update(_alpha_words(str(w)))
            pv = {w for w in pv if len(w) >= 2}
            pv |= {_stem_light(w) for w in list(pv)}

            ask_types = [
                str(a).strip().lower()
                for a in (rr.get("ask_types") or ["general"])
                if str(a).strip().lower() in ("amount", "yes_no", "deadline", "who", "general")
            ] or ["general"]
            yn_lead = rr.get("yes_no_lead")
            if yn_lead is not None:
                yn_s = str(yn_lead).strip().capitalize()
                yn_lead = yn_s if yn_s in ("Yes", "No", "Depends") else None
            has_amt = bool(_AMOUNT_TOKEN_RE.search(ans)) or any(bool(_AMOUNT_TOKEN_RE.search(v)) for v in g_ans_clean.values())

            verified.append(
                CompiledTier0Rule(
                    rule_id=f"CUST-{prefix}-{idx:02d}",
                    domain=dom,
                    source_clause=cid,
                    title=str(rr.get("title") or src_title).strip()[:80],
                    ask_types=sorted(set(ask_types)),
                    required_any=req_groups[:3],
                    positive_vocab=sorted(pv),
                    requires_grade=req_grade,
                    grade_answers=g_ans_clean,
                    yes_no_lead=yn_lead,
                    has_amount=has_amt,
                    answer=ans,
                    clause_text_sha=_clause_sha(src_text),
                    compiler_mode="llm_verified",
                )
            )
            covered_clauses.add(cid)

        # Backfill any clause the LLM skipped with its deterministic verified rule so 100% of clauses are covered
        for dr in det_rs.rules:
            if dr.source_clause not in covered_clauses:
                verified.append(dr)

        if verified:
            rs = CustomDomainRuleSet(
                domain=dom,
                policy_version=str(version),
                compiler_mode="llm_verified",
                rules=verified,
            )
            return rs, {
                "compiled": True,
                "mode": "llm_verified_tier0",
                "rules_count": len(verified),
                "rule_ids": [r.rule_id for r in verified],
                "model": used_model,
                "in_tokens": in_tok,
                "out_tokens": out_tok,
                "cost_inr": round(cost_inr, 6),
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            }
        # Fallback if LLM emitted 0 grounded rules
        return det_rs, {
            "compiled": bool(det_rs.rules),
            "mode": "deterministic_fallback",
            "rules_count": len(det_rs.rules),
            "rule_ids": [r.rule_id for r in det_rs.rules],
            "cost_inr": round(cost_inr, 6),
        }
    except Exception as exc:
        return det_rs, {
            "compiled": bool(det_rs.rules),
            "mode": f"deterministic_fallback:{type(exc).__name__}",
            "rules_count": len(det_rs.rules),
            "rule_ids": [r.rule_id for r in det_rs.rules],
            "cost_inr": 0.0,
        }


class CustomTier0Engine:
    """Strict single-intent evaluator for a compiled `CustomDomainRuleSet`."""

    def __init__(self, rule_set: CustomDomainRuleSet) -> None:
        self.rule_set = rule_set
        self.domain = rule_set.domain
        self.rules_by_id: dict[str, CompiledTier0Rule] = {r.rule_id: r for r in rule_set.rules}

    def match_standalone_rule(
        self,
        norm_message: str,
        *,
        ask_type: str = "general",
        eff_grade: str | None = None,
        frame_words: frozenset[str] = frozenset(),
    ) -> tuple[CompiledTier0Rule | None, str]:
        """Match a clean standalone single-intent query to ONE compiled custom rule.

        Enforces:
          - No exception/waiver/override queries (always LLM)
          - No `steps` queries (multi-step instructions stay LLM)
          - Positive token coverage against `frame_words | rule.positive_vocab`
          - Zero unconsumed numbers (math / comparisons stay LLM)
          - Required grade check when `rule.requires_grade` is True
          - Unambiguous single top-matching rule
        """
        low = (norm_message or "").strip().lower()
        ask = (ask_type or "general").lower()
        if not low or not self.rule_set.rules:
            return None, "contextual:no_custom_rules"
        if _EXCEPTION_RE.search(low):
            return None, "contextual:exception_or_waiver"
        if ask == "steps":
            return None, "contextual:custom_steps_ask"

        # Any numeric quantity (other than grade L1..L5 or clause ID) stays LLM so arithmetic isn't missed
        if _extract_numbers_set(low):
            return None, "contextual:custom_unconsumed_number"

        msg_toks = _alpha_words(low)
        msg_stems = {t for t in msg_toks} | {_stem_light(t) for t in msg_toks}
        scored: list[tuple[float, CompiledTier0Rule]] = []

        for rule in self.rule_set.rules:
            if not rule.required_any:
                continue
            # All required concept groups must match at least one word/stem
            matched_hits = 0
            all_groups_ok = True
            for grp in rule.required_any:
                grp_stems = {g.lower() for g in grp} | {_stem_light(g) for g in grp}
                overlap = msg_stems & grp_stems
                if not overlap:
                    all_groups_ok = False
                    break
                matched_hits += len(overlap)
            if not all_groups_ok:
                continue

            # Ask-type compatibility check
            if ask == "amount" and not rule.has_amount:
                continue
            if ask == "yes_no" and not (
                rule.yes_no_lead
                or re.match(r"^\s*(?:yes|no|depends)\b", rule.answer, re.I)
            ):
                continue

            # Positive token coverage check: EVERY substantive word in the message must be covered
            allowed = set(frame_words) | set(rule.positive_vocab)
            unconsumed = [
                t for t in msg_toks
                if not re.fullmatch(r"l[1-5]", t)
                and t not in allowed
                and _stem_light(t) not in allowed
            ]
            if unconsumed:
                continue

            # Grade requirement check (never guess missing grade!)
            if rule.requires_grade:
                if not eff_grade or eff_grade.upper() not in rule.grade_answers:
                    return None, "contextual:custom_missing_required_grade"

            # Tie-breaker score: distinctive title overlap + required hits
            title_stems = {_stem_light(w) for w in _alpha_words(rule.title) if w not in _GENERIC_STOPWORDS}
            title_overlap = len(msg_stems & title_stems)
            scored.append((matched_hits * 2.0 + title_overlap * 1.5, rule))

        if not scored:
            return None, "contextual:no_custom_rule_match"
        scored.sort(key=lambda pair: pair[0], reverse=True)
        if len(scored) >= 2 and abs(scored[0][0] - scored[1][0]) < 1.0:
            # Two different clauses tied equally -> ambiguous, send safely to RAG + LLM
            return None, "contextual:ambiguous_custom_rules"
        return scored[0][1], ""

    def evaluate(
        self,
        norm_message: str,
        *,
        chunks: list[dict[str, Any]],
        ask_type: str = "general",
        grade: str | None = None,
        matched_shape: str | None = None,
        frame_words: frozenset[str] = frozenset(),
    ) -> RuleMatch | None:
        rule: CompiledTier0Rule | None = None
        if matched_shape and matched_shape.startswith(f"custom:{self.domain}:"):
            rid = matched_shape.split(":", 2)[2]
            rule = self.rules_by_id.get(rid)
        if rule is None:
            rule, _ = self.match_standalone_rule(
                norm_message,
                ask_type=ask_type,
                eff_grade=grade,
                frame_words=frame_words,
            )
        if rule is None:
            return None

        # Active clause existence + SHA freshness verification (zero stale answers!)
        active_clause = next(
            (c for c in (chunks or []) if str(c.get("clause") or "").strip() == rule.source_clause),
            None,
        )
        if active_clause is None:
            return None
        if rule.clause_text_sha and _clause_sha(str(active_clause.get("text") or "")) != rule.clause_text_sha:
            return None

        if rule.requires_grade:
            g = (grade or "").strip().upper()
            if g not in rule.grade_answers:
                return None
            ans = rule.grade_answers[g]
        else:
            ans = rule.answer

        ask = (ask_type or "general").lower()
        if ask == "yes_no" and not re.match(r"^\s*(?:yes|no|depends|partially|not\s+(?:permitted|allowed|eligible))\b", ans, re.I):
            if rule.yes_no_lead in ("Yes", "No", "Depends"):
                ans = f"{rule.yes_no_lead}. {ans}"
            else:
                return None

        return RuleMatch(
            rule_id=rule.rule_id,
            source_clause=rule.source_clause,
            answer=ans,
        )
