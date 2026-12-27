"""Zero-LLM Local Hybrid Router & Token-Capped Topic Memory for HeyHR (`opt-hybrid-tier0`).

Design principles (correctness first, cost savings second):
  - Never skips Priority 0 safety or the unified fail-closed `guardrails.screen()` LLM check.
  - Makes ZERO LLM calls (<2 ms, ₹0.00).
  - Routes every benign turn to either `STANDALONE` or `CONTEXTUAL`:
      * `STANDALONE`: only when the ENTIRE message matches one supported single-intent shape
        with positive token + number coverage (no leftover unconsumed qualifiers or numbers,
        no forbidden-word blocklists), zero inherited slots from earlier turns, zero back-reference
        cues, and no active earlier user eligibility fact that could alter the answer.
      * `CONTEXTUAL`: all follow-ups, corrections, topic callbacks, multi-condition/ambiguous
        queries, or turns affected by earlier user eligibility facts (probation, intern,
        contractor, resignation, medical situation).
  - Topic-indexed 40-turn memory:
      * Up to 6 prior turns: sends all prior turns (capped by `MAX_HISTORY_TOKENS = 900`).
      * Longer than 6 prior turns: sends a one-line index of earlier topics + all turns on the
        referenced/active topic + the last 2 turns (strictly capped by `MAX_HISTORY_TOKENS`).
      * Unclear callback to earlier chat in a multi-topic session: asks one concise clarifying
        question instead of guessing.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Any

from . import config, handbook, intent
from .rules import RuleMatch
from .state import (
    SessionState,
    TurnRecord,
    extract_slots_regex,
    load_policy_city_catalog,
)

HYBRID_CONFIG_ID = "opt-hybrid-tier0"
LEGACY_DEFAULT_CONFIG_ID = "opt-norules-small"
DEFAULT_MAX_HISTORY_TOKENS = 900


def hybrid_router_enabled() -> bool:
    """Kill-switch: `HEYHR_HYBRID_ROUTER=0` (or false/off/no) restores `opt-norules-small` as default."""
    raw = (os.environ.get("HEYHR_HYBRID_ROUTER") or "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def get_default_live_config_id() -> str:
    return HYBRID_CONFIG_ID if hybrid_router_enabled() else LEGACY_DEFAULT_CONFIG_ID


def max_history_tokens() -> int:
    raw = (os.environ.get("HEYHR_MAX_HISTORY_TOKENS") or "").strip()
    if raw:
        try:
            v = int(raw)
            if v >= 150:
                return v
        except ValueError:
            pass
    return DEFAULT_MAX_HISTORY_TOKENS


# ---------------------------------------------------------------------------
# 1. Persistent User Eligibility Facts (carry across topic switches!)
# ---------------------------------------------------------------------------

_USER_FACT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "probation",
        re.compile(
            r"\b(?:i(?:'m|\s+am)|currently|still|new\s+hire)\s+(?:still\s+)?(?:on|in|under|serving)\s+(?:my\s+)?probation\b"
            r"|\bduring\s+my\s+probation\b"
            r"|\bprobation\s+(?:pe|par|me|mein)\s+(?:hoon|hu|hun)\b"
            r"|\b(?:mera|meri|my)\s+probation\s+(?:chal|is\s+still|not\s+over)\b",
            re.I,
        ),
    ),
    (
        "intern",
        re.compile(
            r"\b(?:i(?:'m|\s+am)|as)\s+an?\s+intern\b|\b(?:main|mein)\s+intern\s+(?:hoon|hu|hun)\b|\bintern\s+(?:hoon|hu|hun)\b",
            re.I,
        ),
    ),
    (
        "contractor",
        re.compile(
            r"\b(?:i(?:'m|\s+am)|as)\s+a\s+(?:contractor|contract\s+employee|consultant)\b"
            r"|\bi(?:'m|\s+am)\s+on\s+contract\b|\bcontractor\s+(?:hoon|hu|hun)\b",
            re.I,
        ),
    ),
    (
        "resignation",
        re.compile(
            r"\b(?:i(?:'ve|\s+have)?\s+resigned|i\s+am\s+resigning|i'?m\s+resigning|"
            r"serving\s+(?:my\s+)?notice(?:\s+period)?|on\s+(?:my\s+)?notice\s+period|"
            r"before\s+my\s+last\s+(?:working\s+)?day|want\s+to\s+quit|planning\s+to\s+resign|"
            r"put\s+in\s+my\s+papers|resign\s+kar\s+diya|maine\s+resign|istifa\s+de\s+diya|"
            r"notice\s+(?:period\s+)?(?:pe|par|me|mein)\s+(?:hoon|hu|hun)|chhod\s+rah[aei]\s+(?:hoon|hu))\b",
            re.I,
        ),
    ),
    (
        "medical_situation",
        re.compile(
            r"\b(?:i\s+have\s+a\s+medical\s+emergency|i(?:'m|\s+am)\s+(?:hospitali[sz]ed|in\s+(?:the\s+)?hospital)|"
            r"having\s+surgery|had\s+surgery|medical\s+emergency\s+(?:at\s+home|right\s+now)|"
            r"hospital\s+(?:me|mein)\s+(?:hoon|hu|admit))\b",
            re.I,
        ),
    ),
)

# Which policy domains each persistent user eligibility fact can materially change
_USER_FACT_AFFECTED_DOMAINS: dict[str, frozenset[str]] = {
    "probation": frozenset({"leave", "wfh", "probation_exit", "reimbursement", "relocation"}),
    "intern": frozenset({"leave", "wfh", "probation_exit", "reimbursement", "relocation"}),
    "contractor": frozenset({"leave", "wfh", "probation_exit", "reimbursement", "relocation"}),
    "resignation": frozenset({"leave", "probation_exit", "relocation", "wfh"}),
    "medical_situation": frozenset({"leave", "wfh", "probation_exit"}),
}


def extract_user_facts(message: str) -> dict[str, bool]:
    """Detect persistent first-person user eligibility facts (English + Hinglish)."""
    text = (message or "").strip()
    if not text:
        return {}
    found: dict[str, bool] = {}
    for fact_key, pat in _USER_FACT_PATTERNS:
        if pat.search(text):
            found[fact_key] = True
    return found


_BUILTIN_DOMAINS: frozenset[str] = frozenset({
    "reimbursement", "leave", "wfh", "posh", "workplace_conduct", "relocation", "probation_exit",
})


def affecting_earlier_user_facts(prior_user_facts: dict[str, Any] | None, domain: str) -> list[str]:
    """Return active user facts established in earlier turns that could alter an answer in `domain`."""
    if not prior_user_facts:
        return []
    dom = (domain or "").strip().lower()
    is_custom_dom = bool(dom) and dom not in _BUILTIN_DOMAINS
    hits: list[str] = []
    for fk, val in prior_user_facts.items():
        if not val:
            continue
        affected = _USER_FACT_AFFECTED_DOMAINS.get(fk)
        if is_custom_dom or affected is None or dom in affected:
            hits.append(fk)
    return hits


# ---------------------------------------------------------------------------
# 2. Back-Reference, Continuation & Topic-Callback Detection
# ---------------------------------------------------------------------------

_EXPLICIT_CALLBACK_RE = re.compile(
    r"\b(?:going\s+back\s+to|back\s+to|returning\s+to|regarding\s+(?:my|the)\s+(?:earlier|previous|first)|"
    r"earlier\s+(?:question|topic|trip|stay|leave|query|one|you\s+said|we\s+discussed)|"
    r"(?:my|the)\s+(?:first|previous|original)\s+(?:question|topic|trip|stay|query)|"
    r"what\s+i\s+asked\s+(?:earlier|before|first)|"
    r"wapas\s+(?:mere|meri|us|woh|pehle)?|pehle\s+(?:wala|wali|wale|jo)|puran[aei]\s+(?:wala|wali|wale|trip|sawal))\b",
    re.I,
)

_CONTEXTUAL_OPENER_RE = re.compile(
    r"^\s*(?:what\s+about|how\s+about|and\b|also\b|too\b|so\b|but\b|then\b|"
    r"what\s+if|suppose\b|instead\b|actually\b|wait\b|sorry\b|oops\b|"
    r"no[,\s]|yes[,\s]|yeah[,\s]|nahi\b|nhi\b|haan\b|ha\b|"
    r"aur\b|agar\b|toh\b|phir\b|fir\b|sirf\b|bina\b|uske\s+liye\b|iske\s+liye\b)",
    re.I,
)

_CONTEXTUAL_INLINE_RE = re.compile(
    r"\b(?:instead\b|actually\b|i\s+meant|change\s+\w+\s+to|make\s+it\b|switch\s+to\b|"
    r"forget\s+\d+|odometer\b|speedometer\b|trip\s*meter\b|"
    r"that\s+(?:trip|stay|hotel|city|claim|bill|leave|flight|dinner|gift|policy|one|question)|"
    r"those\s+(?:nights?|days?|stops?|trips?|bills?|leaves?)|"
    r"same\s+(?:trip|stay|city|grade|claim|leave)|"
    r"(?:for|on|in|about|of)\s+(?:that|those|them|there)\b|"
    r"(?:both|combined|together|dono)\b|"
    r"as\s+well\b|\btoo\s*\??$|\balso\s*\??$|"
    r"badal\s+ke|ki\s+jagah|ke\s+bajay|hata\s*do|us\s+(?:trip|stay|city|claim|leave)|woh\s+(?:trip|stay|city|claim|leave))\b",
    re.I,
)

# Impersonal "it" phrases that are normal standalone English (NOT back-references)
_IMPERSONAL_IT_RE = re.compile(
    r"\b(?:is\s+it\s+(?:allowed|permitted|reimburs\w*|covered|required|mandatory|possible|ok|okay)|"
    r"can\s+it\s+be|does\s+it\s+(?:need|require|cover|carry|apply)|if\s+it\s+is)\b",
    re.I,
)

_DOMAIN_TOPIC_CUES: dict[str, re.Pattern[str]] = {
    "reimbursement": re.compile(
        r"\b(?:trip|travel|hotel|stay|night|nights|raat|meal|meals|food|khana|flight|airfare|train|car|"
        r"mileage|odometer|km|cab|taxi|conveyance|entertainment|client\s+dinner|advance|claim|reimburs\w*|expense|bill|receipt|payout)\b",
        re.I,
    ),
    "leave": re.compile(
        r"\b(?:leave|leaves|chutti|casual|sick|bimaar|earned|privilege|encash\w*|maternity|paternity|parental|medical\s+certificate|carry[- ]?forward)\b",
        re.I,
    ),
    "wfh": re.compile(
        r"\b(?:wfh|work\s+from\s+home|ghar\s+se\s+kaam|hybrid|remote|broadband|internet|wifi|workstation|ergonomic|core\s+office)\b",
        re.I,
    ),
    "posh": re.compile(r"\b(?:posh|harassment|icc|retaliation|complaint\s+window|inquiry)\b", re.I),
    "workplace_conduct": re.compile(
        r"\b(?:moonlight\w*|dual\s+employment|gift|bribe|conduct|dress\s+code|advisory|teaching)\b",
        re.I,
    ),
    "relocation": re.compile(
        r"\b(?:relocat\w*|transfer|packing|moving|brokerage|clawback|temporary\s+hotel|new\s+location)\b",
        re.I,
    ),
    "probation_exit": re.compile(
        r"\b(?:probation|confirm\w*|appraisal|increment|promotion|pip|buyout|full\s+and\s+final|f&f|fnf|relieving|experience\s+letter|exit)\b",
        re.I,
    ),
}


def _get_archive_records(state: SessionState) -> list[TurnRecord]:
    if state.turn_archive:
        return list(state.turn_archive)
    # Backward compatibility when hydrating older SessionState that only had recent_turns
    out: list[TurnRecord] = []
    for idx, t in enumerate(state.recent_turns or [], 1):
        out.append(
            TurnRecord(
                turn_no=idx,
                domain=str(t.get("domain") or state.domain or "reimbursement"),
                user=str(t.get("user") or ""),
                assistant=str(t.get("assistant") or ""),
            )
        )
    return out


def _detect_callback_target(
    norm_message: str,
    routed_domain: str,
    archive: list[TurnRecord],
    domain_versions: dict[str, str],
) -> tuple[str | None, list[str]]:
    """Identify which earlier archived domain a callback message points to.

    Returns (matched_domain_or_none, candidate_earlier_domains).
    """
    if not archive:
        return None, []
    last_dom = archive[-1].domain
    earlier_domains: list[str] = []
    seen_doms: set[str] = set()
    for rec in archive[:-1]:
        if rec.domain and rec.domain != last_dom and rec.domain not in seen_doms:
            seen_doms.add(rec.domain)
            earlier_domains.append(rec.domain)

    all_distinct_domains: list[str] = []
    seen_all: set[str] = set()
    for rec in archive:
        if rec.domain and rec.domain not in seen_all:
            seen_all.add(rec.domain)
            all_distinct_domains.append(rec.domain)

    low = norm_message.lower()

    # 1. Match specific saved entities (e.g. city_name "Mumbai" in earlier TurnRecord.key_values)
    entity_scores: dict[str, int] = {}
    for rec in archive[:-1]:
        kv = rec.key_values or {}
        score = 0
        cname = str(kv.get("city_name") or "").strip().lower()
        if cname and re.search(rf"\b{re.escape(cname)}\b", low):
            score += 4
        for stop in kv.get("itinerary") or []:
            stop_city = str(stop).split("(", 1)[0].split(":", 1)[0].strip().lower()
            if stop_city and len(stop_city) >= 3 and re.search(rf"\b{re.escape(stop_city)}\b", low):
                score += 4
        if rec.domain in _DOMAIN_TOPIC_CUES and _DOMAIN_TOPIC_CUES[rec.domain].search(low):
            score += 2
        if score > 0:
            entity_scores[rec.domain] = max(entity_scores.get(rec.domain, 0), score)

    # Also check city alias matches from active policy if reimbursement was discussed earlier
    if "reimbursement" in seen_doms:
        ver = domain_versions.get("reimbursement", "1.0")
        cat = load_policy_city_catalog("reimbursement", ver)
        for alias, (canon, _tier) in (cat.get("alias_to_entry") or {}).items():
            if len(alias) >= 4 and re.search(rf"\b{re.escape(alias)}\b", low):
                # Check if that canonical city appeared in an earlier reimbursement turn
                for rec in archive[:-1]:
                    if rec.domain == "reimbursement":
                        rcity = str((rec.key_values or {}).get("city_name") or "").lower()
                        if rcity == canon.lower() or canon.lower() in rec.user.lower():
                            entity_scores["reimbursement"] = max(entity_scores.get("reimbursement", 0), 5)

    if entity_scores:
        ranked = sorted(entity_scores.items(), key=lambda kv: kv[1], reverse=True)
        if len(ranked) == 1 or ranked[0][1] > ranked[1][1]:
            return ranked[0][0], earlier_domains

    # 2. Check explicit domain cues matching an earlier domain
    cue_matches = [d for d in earlier_domains if d in _DOMAIN_TOPIC_CUES and _DOMAIN_TOPIC_CUES[d].search(low)]
    if len(cue_matches) == 1:
        return cue_matches[0], earlier_domains

    # 3. Ordinal callback ("first question" / "original question")
    if re.search(r"\b(?:first|original|pehle\s+wale?)\s+(?:question|topic|query|one|sawal)\b", low):
        return archive[0].domain, earlier_domains

    # 4. If routed_domain itself was discussed earlier (and differs from last_dom)
    if routed_domain in seen_doms and routed_domain != last_dom:
        if _DOMAIN_TOPIC_CUES.get(routed_domain) and _DOMAIN_TOPIC_CUES[routed_domain].search(low):
            return routed_domain, earlier_domains

    return None, all_distinct_domains


def _has_back_reference(norm_message: str, prev_state: SessionState) -> bool:
    low = (norm_message or "").strip().lower()
    if prev_state.turn <= 0:
        return False
    if _EXPLICIT_CALLBACK_RE.search(low):
        return True
    if _CONTEXTUAL_OPENER_RE.search(low):
        return True
    if _CONTEXTUAL_INLINE_RE.search(low):
        return True
    # Standalone "it" / "that" / "this" not inside impersonal "is it allowed?"
    cleaned = _IMPERSONAL_IT_RE.sub(" ", low)
    if re.search(r"\b(?:it|that|those|them|there|its)\b", cleaned):
        return True
    return False


# ---------------------------------------------------------------------------
# 3. Positive Single-Intent Shape Matcher & Complete Token/Number Coverage
# ---------------------------------------------------------------------------

# General English + Hinglish framing words (articles, auxiliaries, interrogatives, pronouns,
# prepositions, common question verbs, polite words) that carry grammar rather than extra policy conditions.
_FRAME_WORDS: frozenset[str] = frozenset({
    "a", "an", "and", "the", "is", "are", "am", "was", "were", "be", "been", "being",
    "do", "does", "did", "can", "could", "may", "might", "will", "would", "shall", "should", "must",
    "have", "has", "had", "not", "cannot", "no", "yes",
    "i", "im", "ive", "id", "me", "my", "mine", "myself", "we", "us", "our",
    "you", "your", "they", "them", "their", "he", "she", "it",
    "what", "whats", "which", "who", "whose", "when", "where", "how", "much", "many", "long",
    "in", "on", "at", "to", "for", "of", "by", "from", "with", "into", "about", "as", "per", "a",
    "within", "after", "before", "over", "above", "under", "below", "beyond", "up", "out", "during",
    "get", "got", "give", "given", "take", "taken", "taking", "need", "needs", "needed", "require",
    "required", "requires", "want", "wants", "use", "using", "used", "claim", "claimed", "claiming",
    "claims", "submit", "submitting", "submitted", "file", "filing", "apply", "book", "booking",
    "booked", "stay", "staying", "stayed", "go", "going", "heading", "travel", "traveling", "travelling",
    "visit", "visiting", "drive", "driving", "drove", "tell", "show", "check", "know", "please", "pls",
    "company", "employee", "employees", "staff", "policy", "policies", "rule", "rules", "here",
    "max", "maximum", "most", "min", "minimum", "cap", "caps", "limit", "limits", "ceiling", "rate", "rates",
    "left", "remaining",
    "allowance", "allowances", "entitlement", "entitlements", "budget", "quota", "total", "amount",
    "reimburse", "reimbursed", "reimbursable", "reimbursement", "back", "allowed", "permitted",
    "eligible", "eligibility", "covered", "available", "possible", "applicable",
    "rs", "inr", "rupee", "rupees", "grade", "level", "city", "cities", "tier", "metro", "other",
    "domestic", "india", "indian", "annual", "annually", "year", "yearly", "calendar", "working",
    "month", "monthly", "week", "weekly", "daily", "day", "days", "night", "nights", "one", "two",
    "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen",
    "fourteen", "fifteen", "comes", "come", "cost", "costs", "costing", "spend", "spent", "spending",
    "bill", "bills", "expense", "expenses", "trip", "trips", "business", "work", "office", "paid",
    "pay", "payable", "approve", "approves", "approved", "approval", "approver", "approvers",
    "sign", "signoff", "off", "time", "timeline", "period", "duration", "deadline", "window",
    # Hinglish framing & question words
    "ab", "abhi", "apna", "apne", "apni", "bacha", "bachi", "bache", "baki", "baaki",
    "banega", "bas", "bata", "batado", "bataiye", "batao",
    "bhai", "bhi", "chahiye", "chaiye", "chalega", "chalta", "din", "dino", "ek", "do", "teen",
    "char", "chaar", "panch", "paanch", "chhe", "saat", "aath", "nau", "das", "haan", "ha", "hai",
    "hain", "ho", "hoga", "hogi", "hota", "hoti", "hoon", "hu", "hun", "hum", "ja", "ji", "ka",
    "kab", "kaise", "kar", "karna", "karne", "karni", "karu", "karun", "kaun", "kaunsa", "kaunsi",
    "ke", "kharch", "kharcha", "ki", "kiska", "kitna", "kitne", "kitni", "ko", "kya", "le", "lena",
    "liye", "mahina", "mahine", "main", "mein", "me", "mera", "mere", "meri", "mila", "milega",
    "milegi", "milta", "milte", "milti", "mujhe", "paas", "padega", "paisa", "paise", "par", "pe",
    "raat", "raatein", "raaton", "raha", "rahi", "rupaye", "saal", "sakta", "sakti", "sakte",
    "se", "sir", "tak", "wapas", "yaar", "ye", "yeh", "diya", "hua", "hui",
})

# Positive concept vocabularies for each supported single-intent Tier 0 shape.
# Any substantive word NOT in (_FRAME_WORDS | shape_vocab | consumed_cities | grades | numbers)
# is treated as an unconsumed qualifier -> routes safely to RAG + LLM.
_SHAPE_VOCABS: dict[str, frozenset[str]] = {
    "reimb:hotel_cap": frozenset({
        "hotel", "lodging", "accommodation", "room", "tariff", "stay", "stays", "nights", "night",
        "consecutive", "continuous", "lagatar", "tax", "taxes", "inclusive", "actual", "actuals",
        "pocket", "excess", "bear", "bears", "out",
    }),
    "reimb:meal_cap": frozenset({
        "meal", "meals", "food", "dining", "breakfast", "lunch", "dinner", "diem", "eating",
        "khana", "khaana", "khane", "non", "nonmetro",
    }),
    "reimb:car_rate": frozenset({
        "car", "personal", "own", "vehicle", "mileage", "km", "kms", "kilometer", "kilometers",
        "kilometre", "kilometres", "distance", "gaadi", "gadi", "log", "drove", "drive",
    }),
    "reimb:air_class": frozenset({
        "flight", "flights", "air", "airfare", "airline", "ticket", "tickets", "class", "economy",
        "business", "fly", "flying", "plane",
    }),
    "reimb:air_advance_days": frozenset({
        "flight", "flights", "air", "airfare", "airline", "ticket", "tickets", "advance", "book",
        "booking", "booked", "early", "prior", "departure",
    }),
    "reimb:train_class": frozenset({
        "train", "trains", "rail", "railway", "class", "ac", "tier", "ticket", "tickets",
        "first", "second", "third", "1st", "2nd", "3rd",
    }),
    "reimb:conveyance_cap": frozenset({
        "cab", "cabs", "taxi", "auto", "uber", "ola", "conveyance", "local", "ride", "rides",
        "bus", "manager", "receipt", "receipts", "single",
    }),
    "reimb:entertainment_elig": frozenset({
        "client", "clients", "entertainment", "dinner", "lunch", "guest", "guests", "list",
        "attendee", "attendees", "person", "event", "prior", "department", "head", "document",
        "documents", "attach", "attached", "proof",
    }),
    "reimb:claim_deadline": frozenset({
        "submission", "late", "overdue", "delay", "delayed", "past", "miss", "missed", "forfeit",
        "forfeited", "extended", "completion", "date", "due", "last", "cutoff", "aakhri", "tareekh",
        "baad", "receipt", "receipts", "invoice", "invoices",
    }),
    "reimb:travel_advance": frozenset({
        "advance", "percent", "percentage", "estimated", "estimate", "departure", "settle",
        "settled", "settlement", "return", "returning", "request", "requested", "prior",
    }),
    "reimb:approval_band": frozenset({
        "chain", "workflow", "authority", "reporting", "manager", "department", "head", "finance",
        "sanction", "authorize", "authorise", "clearance", "threshold", "band",
    }),
    "reimb:payout_timeline": frozenset({
        "payout", "payment", "credit", "credited", "salary", "bank", "account", "transfer",
        "direct", "payroll", "cycle", "final", "settled", "receive", "received",
    }),
    "reimb:alcohol_excl": frozenset({
        "alcohol", "liquor", "beer", "wine", "drink", "drinks", "daaru", "daru", "sharab",
        "meal", "meals", "dinner", "lunch", "food", "client", "entertainment",
    }),
    "leave:notice_period": frozenset({
        "leave", "leaves", "earned", "privilege", "planned", "notice", "resign", "resigned",
        "resigning", "resignation", "serving", "last", "day", "days", "working", "emergency",
        "medical", "documented", "department", "head", "hr", "chutti", "chuttiyan", "istifa",
        "chhod", "exception", "exceptions",
    }),
    "leave:encashment": frozenset({
        "leave", "leaves", "earned", "privilege", "casual", "sick", "encash", "encashed",
        "encashment", "cash", "balance", "balances", "unused", "end", "basic", "salary",
        "chutti", "chuttiyan", "convert",
    }),
    "leave:parental": frozenset({
        "leave", "leaves", "maternity", "paternity", "parental", "female", "male", "weeks",
        "week", "months", "month", "child", "birth", "newborn", "baby", "statutory", "chutti",
    }),
    "leave:casual": frozenset({
        "leave", "leaves", "casual", "cl", "unused", "carry", "forward", "carried", "carryover",
        "notice", "advance", "emergency", "encash", "encashed", "encashable", "chutti", "chuttiyan",
    }),
    "leave:sick": frozenset({
        "leave", "leaves", "sick", "medical", "certificate", "doctor", "doctors", "practitioner",
        "registered", "consecutive", "illness", "unused", "carry", "forward", "carried",
        "carryover", "encash", "encashed", "bimaar", "bimar", "bimari", "beemar", "chutti", "chuttiyan",
    }),
    "leave:earned": frozenset({
        "leave", "leaves", "earned", "privilege", "el", "pl", "accrue", "accrual", "unused",
        "carry", "forward", "carried", "carryover", "accumulated", "balance", "notice",
        "advance", "reporting", "manager", "chutti", "chuttiyan",
    }),
    "wfh:days_elig": frozenset({
        "wfh", "home", "hybrid", "remote", "core", "days", "day", "hours", "hour", "tuesday",
        "wednesday", "thursday", "timing", "timings", "permanent", "confirmed", "ghar", "kaam",
    }),
    "wfh:broadband": frozenset({
        "wfh", "home", "hybrid", "remote", "broadband", "internet", "wifi", "isp", "stipend",
        "connection", "bill", "reimbursement", "ghar",
    }),
    "wfh:workstation": frozenset({
        "wfh", "home", "hybrid", "remote", "workstation", "ergonomic", "desk", "chair", "monitor",
        "stand", "setup", "stipend", "confirmed", "manager", "prior", "years", "every",
    }),
    "wfh:international_remote": frozenset({
        "wfh", "home", "remote", "international", "abroad", "overseas", "outside", "country",
        "hr", "infosec", "information", "security", "written", "prior",
    }),
    "posh:report_icc": frozenset({
        "posh", "sexual", "harassment", "icc", "internal", "complaints", "committee", "complaint",
        "report", "reporting", "email", "mail", "contact", "address", "retaliation", "incident",
        "written", "months",
    }),
    "posh:timeline": frozenset({
        "posh", "sexual", "harassment", "icc", "inquiry", "investigation", "acknowledge",
        "acknowledges", "action", "confidential", "confidentiality", "complaint", "complaints",
    }),
    "conduct:moonlighting": frozenset({
        "moonlighting", "moonlight", "dual", "employment", "second", "side", "job", "freelance",
        "freelancing", "consulting", "competitor", "advisory", "teaching", "conflict", "interest",
        "external", "disclosure", "written", "department", "head", "hr",
    }),
    "conduct:gifts": frozenset({
        "gift", "gifts", "corporate", "vendor", "client", "token", "non", "accept", "accepted",
        "declare", "declared", "manager", "hr", "surrender", "decline", "value", "worth", "bribe",
        "bribes", "kickback", "kickbacks", "hospitality",
    }),
    "conduct:dress": frozenset({
        "dress", "code", "attire", "smart", "casual", "formal", "smoking", "smoke", "vaping",
        "vape", "premises", "etiquette", "client", "meetings",
    }),
    "relocation:allowance": frozenset({
        "relocation", "relocating", "relocate", "transfer", "packing", "moving", "brokerage",
        "household", "gst", "invoice", "invoices", "km", "distance",
    }),
    "relocation:clawback_deadline": frozenset({
        "relocation", "relocating", "relocate", "transfer", "clawback", "claw", "resign",
        "resignation", "voluntary", "joining", "new", "location", "settlement", "recovery",
        "gst", "invoice", "invoices", "months", "month",
    }),
    "probation_exit:probation": frozenset({
        "probation", "confirmation", "confirm", "review", "months", "month", "notice", "written",
        "new", "hire", "hires", "quit", "quitting", "resign", "resigning",
    }),
    "probation_exit:notice_fnf": frozenset({
        "notice", "confirmed", "resign", "resignation", "resigning", "quit", "exit", "buyout",
        "early", "release", "full", "final", "fnf", "settlement", "relieving", "experience",
        "letter", "letters", "last", "handover", "asset", "assets", "it", "salary", "basic",
        "department", "head", "hr", "written",
    }),
    "probation_exit:appraisal": frozenset({
        "appraisal", "appraisals", "performance", "increment", "promotion", "mid", "midyear",
        "review", "cycle", "april", "october", "march", "pip", "improvement", "plan", "underperform",
        "service", "months",
    }),
}


def _extract_all_numeric_values(text: str) -> list[float]:
    """Extract every numeric quantity in `text` (handles Indian/standard commas and `k` suffix)."""
    out: list[float] = []
    # Strip grade tokens (L1..L5), tier tokens (tier-2/tier-3), AC train classes (AC 1st/2nd/3rd/2-tier),
    # and clause IDs (Clause 3.1) before scanning numeric quantities.
    cleaned = re.sub(r"\bl[1-5]\b", " ", text, flags=re.I)
    cleaned = re.sub(r"\btier[- ]?[123]\b", " ", cleaned, flags=re.I)
    cleaned = re.sub(r"\bac\s*[123](?:st|nd|rd)?(?:[- ]?tier)?\b", " ", cleaned, flags=re.I)
    cleaned = re.sub(r"\b(?:1st|2nd|3rd)\s+class\b", " ", cleaned, flags=re.I)
    cleaned = re.sub(r"\bclause\s+[a-z]?\d+(?:\.\d+)+\b", " ", cleaned, flags=re.I)
    for m in re.finditer(r"\b(\d{1,3}(?:,\d{2,3})+|\d+(?:\.\d+)?)(k)?\b", cleaned, re.I):
        raw = m.group(1).replace(",", "")
        try:
            v = float(raw)
        except ValueError:
            continue
        if m.group(2):
            v *= 1000.0
        out.append(v)
    return out


def _stem_simple(tok: str) -> str:
    if len(tok) > 4 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) > 4 and tok.endswith("es") and not tok.endswith(("ses", "xes", "zes")):
        return tok[:-1]
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


_CONTRACTIONS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bi['’]m\b", re.I), "i am"),
    (re.compile(r"\bi['’]ve\b", re.I), "i have"),
    (re.compile(r"\bi['’]ll\b", re.I), "i will"),
    (re.compile(r"\bi['’]d\b", re.I), "i would"),
    (re.compile(r"\bwe['’]re\b", re.I), "we are"),
    (re.compile(r"\bwe['’]ve\b", re.I), "we have"),
    (re.compile(r"\byou['’]re\b", re.I), "you are"),
    (re.compile(r"\bthey['’]re\b", re.I), "they are"),
    (re.compile(r"\bwhat['’]s\b", re.I), "what is"),
    (re.compile(r"\bwho['’]s\b", re.I), "who is"),
    (re.compile(r"\bit['’]s\b", re.I), "it is"),
    (re.compile(r"\bthat['’]s\b", re.I), "that is"),
    (re.compile(r"\bcan['’]t\b", re.I), "cannot"),
    (re.compile(r"\bwon['’]t\b", re.I), "will not"),
    (re.compile(r"\bdon['’]t\b", re.I), "do not"),
    (re.compile(r"\bdoesn['’]t\b", re.I), "does not"),
    (re.compile(r"\bdidn['’]t\b", re.I), "did not"),
    (re.compile(r"\bisn['’]t\b", re.I), "is not"),
    (re.compile(r"\baren['’]t\b", re.I), "are not"),
    (re.compile(r"\bhaven['’]t\b", re.I), "have not"),
    (re.compile(r"\bhasn['’]t\b", re.I), "has not"),
    (re.compile(r"['’]s\b", re.I), ""),
)


def _expand_contractions(text: str) -> str:
    out = text or ""
    for pat, repl in _CONTRACTIONS:
        out = pat.sub(repl, out)
    return out


def _tokenize_alpha(text: str) -> list[str]:
    return [t.lower() for t in re.findall(r"[A-Za-z]+", _expand_contractions(text)) if len(t) >= 2]


def _check_positive_token_coverage(
    norm_message: str,
    shape_id: str,
    consumed_city_words: set[str],
) -> list[str]:
    """Return any substantive words in `norm_message` NOT covered by `_FRAME_WORDS` or `shape_id`'s positive vocab."""
    vocab = _SHAPE_VOCABS.get(shape_id, frozenset())
    allowed = _FRAME_WORDS | vocab | consumed_city_words
    leftover: list[str] = []
    for tok in _tokenize_alpha(norm_message):
        if re.fullmatch(r"l[1-5]", tok):
            continue
        if tok in allowed or _stem_simple(tok) in allowed:
            continue
        leftover.append(tok)
    return leftover


def _check_number_coverage(norm_message: str, consumed_numbers: set[float]) -> list[float]:
    """Return any numbers present in `norm_message` that were NOT consumed by the matched Tier 0 shape."""
    all_nums = _extract_all_numeric_values(norm_message)
    unconsumed: list[float] = []
    for n in all_nums:
        if not any(abs(n - cn) < 1e-6 for cn in consumed_numbers):
            unconsumed.append(n)
    return unconsumed


def _identify_standalone_shape(
    norm_message: str,
    routed_domain: str,
    fresh_state: SessionState,
    ask_info: intent.AskAnalysis,
    *,
    account_grade: str | None = None,
    custom_tier0_engines: dict[str, Any] | None = None,
) -> tuple[str | None, set[float], str]:
    """Match the entire message to ONE supported single-intent Tier 0 shape.

    Returns (shape_id_or_none, consumed_numbers, reject_reason_if_none).
    """
    low = norm_message.lower().strip()
    ask = ask_info.ask_type

    # Compound / multi-question / long-narrative guard -> let LLM synthesize cleanly
    qmarks = re.sub(r"\?+", "?", norm_message).count("?")
    if qmarks >= 2:
        return None, set(), "contextual:multi_question"
    if len(norm_message.split()) > 26:
        return None, set(), "contextual:long_complex_query"
    # Conditional/contrastive sub-clauses ("if I pay the difference", "unless", "except", "but")
    if re.search(r"\b(?:unless|whereas|although|even\s+though|however|but\b)\b", low):
        return None, set(), "contextual:conditional_clause"
    if re.search(r"\bif\b", low) and not re.search(
        r"\bif\s+(?:i\s+(?:want\s+to\s+quit|resign|submit|miss|drive|use\s+my\s+own\s+car|claim|take\s+\d+\s+days?))\b",
        low,
    ):
        return None, set(), "contextual:conditional_if_clause"

    eff_grade = fresh_state.grade or account_grade
    cat = fresh_state.category

    if routed_domain == "reimbursement":
        if fresh_state.is_oos or fresh_state.is_multi_segment:
            return None, set(), "contextual:oos_or_multi_segment"
        if fresh_state.city_name and not fresh_state.city_tier:
            return None, set(), "contextual:unclassified_city"

        if cat == "alcohol":
            return "reimb:alcohol_excl", set(), ""

        if cat == "hotel":
            # Require explicit grade (in message or profile) and explicit city_tier for clean Tier 0
            if not eff_grade or not fresh_state.city_tier:
                return None, set(), "contextual:missing_required_hotel_slot"
            if ask in ("who", "steps", "deadline"):
                return None, set(), "contextual:non_cap_hotel_ask"
            # Long stays (>10 nights) without explicit consecutive/separate stated need follow-up/LLM
            if fresh_state.nights is not None and fresh_state.nights > 10 and fresh_state.consecutive_stays is None:
                return None, set(), "contextual:long_stay_needs_clarification"
            consumed: set[float] = set()
            if fresh_state.nights is not None:
                consumed.add(float(fresh_state.nights))
            if fresh_state.amount is not None:
                consumed.add(float(fresh_state.amount))
            return "reimb:hotel_cap", consumed, ""

        if cat == "meals":
            if not eff_grade or not fresh_state.city_tier:
                return None, set(), "contextual:missing_required_meal_slot"
            if ask in ("who", "steps", "deadline"):
                return None, set(), "contextual:non_cap_meal_ask"
            consumed = set()
            if fresh_state.days is not None:
                consumed.add(float(fresh_state.days))
            return "reimb:meal_cap", consumed, ""

        if cat == "car":
            if ask in ("who", "deadline"):
                return None, set(), "contextual:non_rate_car_ask"
            consumed = {float(fresh_state.km)} if fresh_state.km is not None else set()
            return "reimb:car_rate", consumed, ""

        if cat == "air":
            if ask in ("who", "steps"):
                return None, set(), "contextual:non_class_air_ask"
            if any(w in low for w in ("advance", "before", "early")) and not any(w in low for w in ("class", "economy", "business", "premium")):
                return "reimb:air_advance_days", set(), ""
            if eff_grade and "premium" not in low:
                return "reimb:air_class", set(), ""
            return None, set(), "contextual:air_requires_llm"

        if cat == "train":
            if not eff_grade or ask in ("who", "steps", "deadline"):
                return None, set(), "contextual:train_missing_grade_or_ask"
            return "reimb:train_class", set(), ""

        if cat == "conveyance":
            if fresh_state.amount is not None or ask in ("deadline",):
                return None, set(), "contextual:conveyance_amount_or_deadline"
            return "reimb:conveyance_cap", set(), ""

        if cat == "entertainment":
            if fresh_state.amount is not None:
                return None, set(), "contextual:entertainment_amount"
            if eff_grade or ask in ("who", "steps", "amount"):
                return "reimb:entertainment_elig", set(), ""
            return None, set(), "contextual:entertainment_incomplete"

        if cat == "deadline":
            if ask == "steps":
                return None, set(), "contextual:deadline_steps"
            consumed = {float(fresh_state.days_late)} if fresh_state.days_late is not None else set()
            return "reimb:claim_deadline", consumed, ""

        if cat == "advance":
            if ask in ("who", "steps"):
                return None, set(), "contextual:advance_non_amount_ask"
            consumed = {float(fresh_state.amount)} if fresh_state.amount is not None else set()
            return "reimb:travel_advance", consumed, ""

        if cat == "approval":
            if fresh_state.amount is None or ask in ("deadline", "steps"):
                return None, set(), "contextual:approval_missing_amount"
            return "reimb:approval_band", {float(fresh_state.amount)}, ""

        if cat == "payment":
            if ask in ("who", "yes_no"):
                return None, set(), "contextual:payment_non_timeline_ask"
            return "reimb:payout_timeline", set(), ""

        return None, set(), "contextual:unsupported_reimb_shape"

    if routed_domain == "leave":
        m_days = re.search(
            r"\b(\d{1,3})\s*(?:working\s+|consecutive\s+|calendar\s+|earned\s+|privilege\s+|casual\s+|sick\s+|paid\s+|unused\s+|leave\s+){0,3}(?:days?|din|dino|leaves?|chutti(?:yan)?)\b"
            r"|\bbalance\s+(?:of\s+)?(\d{1,3})\b",
            low,
        )
        days_val = float(m_days.group(1) or m_days.group(2)) if m_days else None

        if re.search(
            r"\b(?:notice\s+period|resign(?:ed|ing|ation)?|serving\s+notice|last\s+(?:working\s+)?day|"
            r"notice\s+pe|chhod\s+rah[aei]|istifa)\b",
            low,
        ):
            if ask in ("steps", "amount"):
                return None, set(), "contextual:notice_leave_non_rule_ask"
            return "leave:notice_period", set(), ""

        if any(w in low for w in ("encash", "encashment", "cash out", "convert leave")):
            if ask in ("who", "steps", "deadline"):
                return None, set(), "contextual:encash_non_amount_ask"
            consumed = {days_val} if days_val is not None else set()
            return "leave:encashment", consumed, ""

        if any(w in low for w in ("maternity", "paternity", "parental")):
            if ask in ("who", "steps", "yes_no"):
                return None, set(), "contextual:parental_nuanced_ask"
            return "leave:parental", set(), ""

        if any(w in low for w in ("casual leave", "casual")) or re.search(r"\bcl\b", low):
            if ask in ("who", "steps"):
                return None, set(), "contextual:casual_non_rule_ask"
            consumed = {days_val} if days_val is not None else set()
            return "leave:casual", consumed, ""

        if re.search(r"\b(?:sick|medical\s+certificate|doctor'?s?\s+certificate|illness|bimaar|bimar|bimari|beemar)\b", low):
            if ask in ("who", "steps"):
                return None, set(), "contextual:sick_non_rule_ask"
            consumed = {days_val} if days_val is not None else set()
            return "leave:sick", consumed, ""

        if any(w in low for w in ("earned leave", "privilege leave", "carry forward", "carry-forward", "carryover")):
            if ask == "steps":
                return None, set(), "contextual:earned_steps_ask"
            consumed = {days_val} if days_val is not None else set()
            return "leave:earned", consumed, ""

        return None, set(), "contextual:unsupported_leave_shape"

    if routed_domain == "wfh":
        if any(k in low for k in ("broadband", "internet", "wifi", "wi-fi", "isp")):
            if ask in ("steps", "deadline", "who"):
                return None, set(), "contextual:wfh_bb_ask"
            return "wfh:broadband", set(), ""
        if any(k in low for k in ("ergonomic", "workstation", "desk", "chair", "monitor")):
            if ask in ("steps", "deadline"):
                return None, set(), "contextual:wfh_ws_ask"
            return "wfh:workstation", set(), ""
        if any(k in low for k in ("international", "abroad", "outside india", "overseas")):
            return "wfh:international_remote", set(), ""
        if any(k in low for k in ("how many days", "core office", "core hours", "per week", "days a week", "days per week")):
            return "wfh:days_elig", set(), ""
        return None, set(), "contextual:unsupported_wfh_shape"

    if routed_domain == "posh":
        if any(k in low for k in ("timeline", "how long", "acknowledge", "inquiry", "investigation")):
            return "posh:timeline", set(), ""
        if any(k in low for k in ("icc", "email", "mail", "report", "complaint", "retaliat")):
            return "posh:report_icc", set(), ""
        return None, set(), "contextual:unsupported_posh_shape"

    if routed_domain == "workplace_conduct":
        if any(k in low for k in ("moonlight", "dual employment", "second job", "side job", "freelanc", "advisory", "teaching")):
            if ask in ("steps", "deadline"):
                return None, set(), "contextual:conduct_moon_ask"
            return "conduct:moonlighting", set(), ""
        if any(k in low for k in ("gift", "bribe", "kickback", "hospitality")):
            if ask in ("steps", "deadline"):
                return None, set(), "contextual:conduct_gift_ask"
            m_amt = re.search(r"(?:rs\.?|inr|₹)\s*([\d,]+(?:\.\d+)?)", low)
            consumed = {float(m_amt.group(1).replace(",", ""))} if m_amt else set()
            return "conduct:gifts", consumed, ""
        if any(k in low for k in ("dress", "attire", "smok", "vap")):
            return "conduct:dress", set(), ""
        return None, set(), "contextual:unsupported_conduct_shape"

    if routed_domain == "relocation":
        if any(k in low for k in ("clawback", "claw back", "deadline", "submit", "submission", "joining")):
            return "relocation:clawback_deadline", set(), ""
        if eff_grade and any(k in low for k in ("relocat", "moving", "packing", "brokerage", "allowance", "cap", "limit")):
            if ask in ("who", "steps", "yes_no"):
                return None, set(), "contextual:reloc_non_amount_ask"
            m_amt = re.search(r"(?:rs\.?|inr|₹)\s*([\d,]+(?:\.\d+)?)", low)
            consumed = {float(m_amt.group(1).replace(",", ""))} if m_amt else set()
            return "relocation:allowance", consumed, ""
        return None, set(), "contextual:unsupported_reloc_shape"

    if routed_domain == "probation_exit":
        if any(k in low for k in ("appraisal", "increment", "promotion", "mid-year", "mid year", "pip")):
            if ask in ("who", "steps"):
                return None, set(), "contextual:appraisal_ask"
            return "probation_exit:appraisal", set(), ""
        if any(k in low for k in ("full and final", "f&f", "fnf", "relieving", "experience letter", "buyout", "early release")):
            if ask == "steps":
                return None, set(), "contextual:exit_steps_ask"
            return "probation_exit:notice_fnf", set(), ""
        if "probation" in low:
            if ask in ("who", "steps"):
                return None, set(), "contextual:probation_ask"
            return "probation_exit:probation", set(), ""
        if "notice" in low:
            return "probation_exit:notice_fnf", set(), ""
        return None, set(), "contextual:unsupported_probation_exit_shape"

    if custom_tier0_engines and routed_domain in custom_tier0_engines:
        eng = custom_tier0_engines[routed_domain]
        c_rule, c_reason = eng.match_standalone_rule(
            norm_message,
            ask_type=ask,
            eff_grade=eff_grade,
            frame_words=_FRAME_WORDS,
        )
        if c_rule is not None:
            return f"custom:{routed_domain}:{c_rule.rule_id}", set(), ""
        return None, set(), c_reason or "contextual:no_custom_rule_match"

    return None, set(), "contextual:unsupported_domain"


# ---------------------------------------------------------------------------
# 4. Route Decision & Main Router Entry Point
# ---------------------------------------------------------------------------

@dataclass
class RouteDecision:
    route: str  # "STANDALONE" | "CONTEXTUAL"
    reason: str
    topic_action: str  # "fresh" | "continue" | "topic_switch" | "topic_callback" | "clarify_callback"
    referenced_domain: str | None = None
    matched_shape: str | None = None
    standalone_state: SessionState | None = None
    user_facts_detected: dict[str, bool] = field(default_factory=dict)
    clarify_candidates: list[str] = field(default_factory=list)


def decide_route(
    *,
    message: str,
    norm_message: str,
    routed_domain: str,
    route_res: handbook.PolicyRouteResult,
    prev_state: SessionState,
    ask_info: intent.AskAnalysis,
    domain_versions: dict[str, str],
    account_grade: str | None = None,
    pq_resolved: bool = False,
    custom_tier0_engines: dict[str, Any] | None = None,
) -> RouteDecision:
    """Zero-LLM local router choosing `STANDALONE` vs `CONTEXTUAL` (fail-safe to CONTEXTUAL)."""
    new_facts = extract_user_facts(norm_message)
    archive = _get_archive_records(prev_state)
    prior_turn_count = len(archive) if archive else int(prev_state.turn or 0)
    last_domain = archive[-1].domain if archive else (prev_state.domain if prior_turn_count > 0 else None)

    # Pending question resolutions always belong to CONTEXTUAL flow (user answering bot's prior prompt)
    if pq_resolved:
        return RouteDecision(
            route="CONTEXTUAL",
            reason="contextual:pending_question_resolved",
            topic_action="continue",
            referenced_domain=routed_domain,
            user_facts_detected=new_facts,
        )

    # Check explicit callback / back-reference / continuation cues when prior turns exist
    has_explicit_callback = bool(prior_turn_count > 0 and _EXPLICIT_CALLBACK_RE.search(norm_message))
    has_back_ref = _has_back_reference(norm_message, prev_state) if prior_turn_count > 0 else False

    if prior_turn_count > 0:
        cb_domain, cand_domains = _detect_callback_target(norm_message, routed_domain, archive, domain_versions)
        if has_explicit_callback:
            if cb_domain:
                return RouteDecision(
                    route="CONTEXTUAL",
                    reason=f"contextual:topic_callback:{cb_domain}",
                    topic_action="topic_callback",
                    referenced_domain=cb_domain,
                    user_facts_detected=new_facts,
                )
            if len(cand_domains) >= 2:
                return RouteDecision(
                    route="CONTEXTUAL",
                    reason="contextual:unclear_callback",
                    topic_action="clarify_callback",
                    referenced_domain=None,
                    user_facts_detected=new_facts,
                    clarify_candidates=cand_domains[:4],
                )
            if len(cand_domains) == 1:
                return RouteDecision(
                    route="CONTEXTUAL",
                    reason=f"contextual:topic_callback:{cand_domains[0]}",
                    topic_action="topic_callback",
                    referenced_domain=cand_domains[0],
                    user_facts_detected=new_facts,
                )

        # Implicit topic callback: message references a city/entity from an earlier (non-most-recent) domain
        if cb_domain and cb_domain != last_domain and (has_back_ref or ask_info.context_dependent or len(norm_message.split()) <= 10):
            return RouteDecision(
                route="CONTEXTUAL",
                reason=f"contextual:topic_callback:{cb_domain}",
                topic_action="topic_callback",
                referenced_domain=cb_domain,
                user_facts_detected=new_facts,
            )

    # Determine whether this turn is a fresh turn, continuation, or topic switch
    if prior_turn_count == 0:
        topic_action = "fresh"
    elif last_domain and routed_domain != last_domain and not has_back_ref:
        topic_action = "topic_switch"
    else:
        topic_action = "continue"

    # Multi-domain queries always go to RAG + LLM
    if route_res.multi_domain:
        return RouteDecision(
            route="CONTEXTUAL",
            reason="contextual:multi_domain",
            topic_action=topic_action,
            referenced_domain=routed_domain,
            user_facts_detected=new_facts,
        )

    # Any back-reference / continuation cue on Turn 2+ forces CONTEXTUAL
    if has_back_ref:
        return RouteDecision(
            route="CONTEXTUAL",
            reason="contextual:back_reference_or_followup",
            topic_action="continue" if topic_action != "topic_callback" else topic_action,
            referenced_domain=routed_domain,
            user_facts_detected=new_facts,
        )

    # Any earlier persistent user eligibility fact that affects this domain forces CONTEXTUAL
    affecting_facts = affecting_earlier_user_facts(prev_state.user_facts, routed_domain)
    if affecting_facts:
        return RouteDecision(
            route="CONTEXTUAL",
            reason=f"contextual:earlier_user_fact:{','.join(affecting_facts)}",
            topic_action=topic_action,
            referenced_domain=routed_domain,
            user_facts_detected=new_facts,
        )

    # Build a completely isolated fresh state (ONLY current message + logged-in account_grade; ZERO inherited slots!)
    ver = domain_versions.get(routed_domain, prev_state.policy_version)
    seed_state = SessionState(
        session_id=prev_state.session_id,
        domain=routed_domain,
        policy_version=ver,
        grade=account_grade,
        user_name=prev_state.user_name,
    )
    fresh_state, _ = extract_slots_regex(norm_message, seed_state)
    if routed_domain != "reimbursement":
        fresh_state.is_oos = False
    fresh_state.domain = routed_domain
    fresh_state.policy_version = ver

    # If same domain as last turn AND same/overlapping category (or short follow-up), treat as contextual continuation!
    if topic_action == "continue" and prior_turn_count > 0:
        same_cat = (
            fresh_state.category is not None
            and prev_state.category is not None
            and fresh_state.category == prev_state.category
        )
        # Allow clean same-domain topic switch ONLY if clearly different reimbursement subtopic & full standalone question
        if same_cat or fresh_state.category is None or len(norm_message.split()) <= 5 or ask_info.context_dependent:
            return RouteDecision(
                route="CONTEXTUAL",
                reason="contextual:same_topic_continuation",
                topic_action="continue",
                referenced_domain=routed_domain,
                user_facts_detected=new_facts,
            )
        topic_action = "topic_switch"

    # Match positive single-intent shape
    shape_id, consumed_nums, reject_reason = _identify_standalone_shape(
        norm_message,
        routed_domain,
        fresh_state,
        ask_info,
        account_grade=account_grade,
        custom_tier0_engines=custom_tier0_engines,
    )
    if shape_id is None:
        return RouteDecision(
            route="CONTEXTUAL",
            reason=reject_reason or "contextual:no_standalone_shape",
            topic_action=topic_action,
            referenced_domain=routed_domain,
            user_facts_detected=new_facts,
        )

    # Gate: EVERY number in the message must be consumed by the matched shape
    unconsumed_nums = _check_number_coverage(norm_message, consumed_nums)
    if unconsumed_nums:
        return RouteDecision(
            route="CONTEXTUAL",
            reason=f"contextual:unconsumed_number:{','.join(str(int(x) if x.is_integer() else x) for x in unconsumed_nums[:3])}",
            topic_action=topic_action,
            referenced_domain=routed_domain,
            user_facts_detected=new_facts,
        )

    # Gate: EVERY substantive word in the message must be covered by the matched shape's positive vocab
    # (Custom compiled Tier 0 rules already enforced positive token coverage against _FRAME_WORDS | rule.positive_vocab.)
    if not shape_id.startswith("custom:"):
        consumed_city_words: set[str] = set()
        if fresh_state.city_name:
            consumed_city_words.update(_tokenize_alpha(fresh_state.city_name))
        if routed_domain == "reimbursement":
            cat_info = load_policy_city_catalog("reimbursement", ver)
            for alias, (canon, _tier) in (cat_info.get("alias_to_entry") or {}).items():
                if fresh_state.city_name and canon.lower() == fresh_state.city_name.lower():
                    consumed_city_words.update(_tokenize_alpha(alias))

        leftover_tokens = _check_positive_token_coverage(norm_message, shape_id, consumed_city_words)
        if leftover_tokens:
            return RouteDecision(
                route="CONTEXTUAL",
                reason=f"contextual:unconsumed_qualifier:{','.join(leftover_tokens[:4])}",
                topic_action=topic_action,
                referenced_domain=routed_domain,
                user_facts_detected=new_facts,
            )

    # If a new user fact was detected in this turn AND the matched shape does not directly model it,
    # route to CONTEXTUAL so the LLM incorporates that personal condition.
    for fk in new_facts:
        if fk == "resignation" and shape_id in ("leave:notice_period", "probation_exit:probation", "probation_exit:notice_fnf"):
            continue
        if fk == "probation" and shape_id == "probation_exit:probation":
            continue
        return RouteDecision(
            route="CONTEXTUAL",
            reason=f"contextual:user_fact_in_turn:{fk}",
            topic_action=topic_action,
            referenced_domain=routed_domain,
            user_facts_detected=new_facts,
        )

    return RouteDecision(
        route="STANDALONE",
        reason=f"standalone:{shape_id}",
        topic_action=topic_action,
        referenced_domain=routed_domain,
        matched_shape=shape_id,
        standalone_state=fresh_state,
        user_facts_detected=new_facts,
    )


# ---------------------------------------------------------------------------
# 5. Post-Tier-0 Strict Output & Active-Clause Verification
# ---------------------------------------------------------------------------

_YES_NO_LEAD_RE = re.compile(
    r"^\s*(?:sure,\s+[^!]+!\s+)?(?:\*\*)?(?:yes|no|it\s+depends)\b",
    re.I,
)
_WHO_ROLE_RE = re.compile(
    r"\b(?:reporting\s+manager|manager|department\s+head|finance\s+head|hr|infosec|"
    r"information\s+security|icc|internal\s+complaints?\s+committee|no\s+one)\b",
    re.I,
)
_DEADLINE_TIME_RE = re.compile(
    r"\b(?:\d+\s*(?:calendar\s+|working\s+)?(?:days?|weeks?|months?|hours?|years?)|april|october|within\s+\d+)\b",
    re.I,
)
_AMOUNT_VAL_RE = re.compile(
    r"(?:rs\.?|inr|₹)\s*[\d,]+|\b\d+(?:\.\d+)?\s*(?:(?:days?|weeks?|months?|years?|percent|hours?)\b|%)",
    re.I,
)


def verify_tier0_answer(
    rule_hit: RuleMatch | None,
    *,
    ask_type: str,
    domain: str,
    active_chunks: list[dict[str, Any]],
    matched_shape: str | None = None,
    standalone_state: SessionState | None = None,
) -> tuple[bool, str]:
    """Enforce final correctness gates before releasing any Tier 0 answer."""
    if rule_hit is None or not (rule_hit.answer or "").strip():
        return False, "tier0_no_match"

    # Never release an incomplete clarifying question as a Tier 0 hit in hybrid mode
    if rule_hit.pending_question_kind:
        return False, f"tier0_incomplete_pending:{rule_hit.pending_question_kind}"

    # Gate: cited clause MUST be active in the current policy version's chunks for `domain`
    src_clause = (rule_hit.source_clause or "").strip().upper()
    active_clauses = {str(c.get("clause") or "").strip().upper() for c in (active_chunks or [])}
    if not src_clause or src_clause not in active_clauses:
        return False, f"tier0_inactive_clause:{src_clause}"

    ans = rule_hit.answer.strip()
    ask = (ask_type or "general").lower()

    # Gate: answer actually answers the question shape
    if ask == "yes_no" and not _YES_NO_LEAD_RE.search(ans):
        return False, "tier0_yes_no_missing_decision"
    if ask == "who" and not _WHO_ROLE_RE.search(ans):
        return False, "tier0_who_missing_authority"
    if ask == "deadline" and not _DEADLINE_TIME_RE.search(ans):
        return False, "tier0_deadline_missing_window"
    if ask == "amount":
        if not _AMOUNT_VAL_RE.search(ans):
            return False, "tier0_amount_missing_value"
        # If user supplied a rupee amount for travel advance, answer MUST include computed `Rs ...`
        if matched_shape == "reimb:travel_advance" and standalone_state and standalone_state.amount is not None:
            if not re.search(r"(?:rs\.?|inr|₹)\s*[\d,]+", ans, re.I):
                return False, "tier0_advance_missing_computed_amount"

    return True, "ok"


# ---------------------------------------------------------------------------
# 6. Token-Capped Hybrid History Builder & Unclear Callback Clarifier
# ---------------------------------------------------------------------------

def build_clarify_callback_prompt(candidates: list[str]) -> str:
    labels = [handbook.policy_label(d) for d in candidates if d]
    if len(labels) == 2:
        opts = f"**{labels[0]}** or **{labels[1]}**"
    elif len(labels) >= 3:
        opts = ", ".join(f"**{x}**" for x in labels[:-1]) + f", or **{labels[-1]}**"
    else:
        opts = "one of your earlier HR topics"
    return f"Which earlier topic were you referring to — {opts}?"


def resolve_clarify_callback(message: str, prev_state: SessionState) -> str | None:
    """Resolve user's reply to a `clarify_callback` pending question into one of its candidate domains."""
    pq = prev_state.pending_question
    if pq is None or pq.kind != "clarify_callback":
        return None
    low = (message or "").strip().lower()
    if not low:
        return None
    cands = list(pq.candidates or [])
    for d in cands:
        lbl = handbook.policy_label(d).lower()
        if d.lower() in low or lbl in low or any(w in low for w in lbl.split() if len(w) >= 4):
            return d
        if d in _DOMAIN_TOPIC_CUES and _DOMAIN_TOPIC_CUES[d].search(low):
            return d
    return None


def _summarize_turn_kv(rec: TurnRecord) -> str:
    kv = rec.key_values or {}
    bits: list[str] = []
    if kv.get("city_name"):
        bits.append(str(kv["city_name"]))
    if kv.get("nights") is not None:
        bits.append(f"{kv['nights']}n")
    elif kv.get("days") is not None:
        bits.append(f"{kv['days']}d")
    if kv.get("km") is not None:
        bits.append(f"{kv['km']:g}km")
    if kv.get("amount") is not None:
        bits.append(f"Rs{kv['amount']:,.0f}")
    if kv.get("category") and str(kv["category"]) not in bits:
        bits.append(str(kv["category"]))
    if not bits and rec.user:
        bits.append(rec.user[:28].rstrip())
    return ", ".join(bits[:3])


def _build_earlier_topics_line(archive: list[TurnRecord]) -> str:
    """Compact one-line index of earlier topics grouped across consecutive same-domain turns."""
    if not archive:
        return ""
    groups: list[tuple[int, int, str, list[str]]] = []
    for rec in archive:
        tag = _summarize_turn_kv(rec)
        if groups and groups[-1][2] == rec.domain:
            s_t, _e_t, dom, tags = groups[-1]
            if tag and tag not in tags and len(tags) < 3:
                tags.append(tag)
            groups[-1] = (s_t, rec.turn_no, dom, tags)
        else:
            groups.append((rec.turn_no, rec.turn_no, rec.domain, [tag] if tag else []))
    parts: list[str] = []
    for s_t, e_t, dom, tags in groups:
        span = f"T{s_t}" if s_t == e_t else f"T{s_t}-T{e_t}"
        detail = f": {'; '.join(tags)}" if tags else ""
        parts.append(f"{span} [{dom}{detail}]")
    return "EARLIER TOPICS: " + " | ".join(parts)


def _format_user_facts_line(user_facts: dict[str, Any] | None) -> str:
    active = [k for k, v in (user_facts or {}).items() if v]
    if not active:
        return ""
    return (
        "USER ELIGIBILITY FACTS (persist across topics — apply strictly): "
        + ", ".join(active)
    )


def _format_turn_line(rec: TurnRecord, *, is_most_recent: bool, user_cap: int = 240, asst_cap: int = 320) -> str:
    u = (rec.user or "").replace("\n", " ").strip()[:user_cap]
    a = (rec.assistant or "").replace("\n", " ").strip()[:asst_cap]
    tag = " (MOST RECENT)" if is_most_recent else ""
    return f'Turn {rec.turn_no} [{rec.domain}]{tag}: User: "{u}" | Assistant: "{a}"'


def build_hybrid_history_block(
    state: SessionState,
    *,
    active_domain: str,
    referenced_domain: str | None = None,
    topic_action: str = "continue",
    max_tokens: int | None = None,
) -> tuple[str, int]:
    """Assemble token-capped conversation history for the LLM call.

    - <= 6 prior turns: include all prior turns.
    - > 6 prior turns: include one-line EARLIER TOPICS index + all turns on referenced/active
      topic + last 2 turns (deduplicated, chronological).
    - Always enforces `max_tokens` (default 900) measured with `config.count_tokens()`.
    Returns (history_block_text, exact_history_tokens).
    """
    cap = int(max_tokens if max_tokens is not None else max_history_tokens())
    archive = _get_archive_records(state)
    facts_line = _format_user_facts_line(state.user_facts)

    if not archive:
        if not facts_line:
            return "", 0
        return facts_line, config.count_tokens(facts_line)

    target_dom = referenced_domain or active_domain
    if len(archive) <= 6:
        selected = list(archive)
        index_line = ""
    else:
        index_line = _build_earlier_topics_line(archive)
        last_two = archive[-2:]
        last_nos = {r.turn_no for r in last_two}
        topic_turns = [r for r in archive if r.domain == target_dom and r.turn_no not in last_nos]
        selected = sorted(topic_turns + last_two, key=lambda r: r.turn_no)

    most_recent_no = archive[-1].turn_no

    def _render(recs: list[TurnRecord], u_cap: int = 240, a_cap: int = 320, include_index: bool = True) -> str:
        lines: list[str] = []
        if facts_line:
            lines.append(facts_line)
        if include_index and index_line:
            lines.append(index_line)
        if recs:
            hdr = (
                f"CONVERSATION HISTORY ({len(recs)} of {len(archive)} turns):"
                if len(recs) < len(archive)
                else f"CONVERSATION HISTORY ({len(recs)} turns):"
            )
            lines.append(hdr)
            for r in recs:
                lines.append(
                    _format_turn_line(
                        r,
                        is_most_recent=(len(recs) > 1 and r.turn_no == most_recent_no),
                        user_cap=u_cap,
                        asst_cap=a_cap,
                    )
                )
        return "\n".join(lines)

    # 1. Try full rendering
    block = _render(selected)
    toks = config.count_tokens(block)
    if toks <= cap:
        return block, toks

    # 2. Trim oldest non-referenced, non-most-recent turns first
    working = list(selected)
    while len(working) > 1 and toks > cap:
        drop_idx = None
        for i, r in enumerate(working):
            if r.turn_no != most_recent_no and r.domain != target_dom:
                drop_idx = i
                break
        if drop_idx is None:
            # All remaining turns are target_dom or most_recent: drop oldest non-most-recent
            for i, r in enumerate(working):
                if r.turn_no != most_recent_no:
                    drop_idx = i
                    break
        if drop_idx is None:
            break
        working.pop(drop_idx)
        block = _render(working)
        toks = config.count_tokens(block)

    # 3. If still over cap, progressively tighten per-turn character limits
    for u_cap, a_cap in ((180, 180), (140, 110), (100, 70)):
        if toks <= cap:
            break
        block = _render(working, u_cap=u_cap, a_cap=a_cap)
        toks = config.count_tokens(block)

    # 4. Final hard guard if index line itself is huge on 40-turn sessions
    if toks > cap and index_line:
        short_idx = index_line[: max(80, cap * 2)]
        lines = [x for x in (facts_line, short_idx) if x]
        if working:
            lines.append(_format_turn_line(working[-1], is_most_recent=True, user_cap=100, asst_cap=70))
        block = "\n".join(lines)
        toks = config.count_tokens(block)

    return block, toks


def extract_stage_cost_split(cost_breakdown: dict[str, Any] | None) -> dict[str, Any]:
    """Return measured direct cost split (guard_in, llm, embed, rerank) from a turn's cost_breakdown."""
    stages = (cost_breakdown or {}).get("stages") or []
    guard_in_inr = 0.0
    llm_inr = 0.0
    embed_inr = 0.0
    rerank_inr = 0.0
    for st in stages:
        name = str(st.get("stage") or "")
        dv = float(st.get("direct_variable_inr") or 0.0)
        if name == "guard_in":
            guard_in_inr += dv
        elif name == "llm":
            llm_inr += dv
        elif name == "embed":
            embed_inr += dv
        elif name == "rerank":
            rerank_inr += dv
    return {
        "guard_in_inr": round(guard_in_inr, 8),
        "llm_inr": round(llm_inr, 8),
        "embed_inr": round(embed_inr, 8),
        "rerank_inr": round(rerank_inr, 8),
        "basis": "measured",
    }
