"""Tests for dynamic Tier 0 rule compilation on newly uploaded custom HR policies."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hrassist import cloud_app, custom_tier0_rules, guardrails, hybrid_router, neon_persistence  # noqa: E402


CUSTOM_HANDBOOK_MD = """---
version: 2.0
---

# PART 1: Expense Reimbursement Policy

## 3.1 Hotel Cap
Maximum reimbursable hotel tariff per night (inclusive of GST):
- L1 and L2: Metro Rs 3,500 | Tier-2 Rs 2,500 | Other Rs 2,000
- L3: Metro Rs 5,500 | Tier-2 Rs 4,000 | Other Rs 3,000

# PART 2: Sabbatical Policy

## S1.1 Sabbatical Eligibility and Tenure
Permanent employees who have completed 5 years of continuous service are eligible for an unpaid sabbatical of up to 3 months with prior Department Head and HR approval.

## S1.2 Sabbatical Compensation and Benefits
Sabbatical leave is unpaid and salary is not permitted during the sabbatical period, while group medical insurance coverage continues without interruption.

# PART 3: Learning and Certification Policy

## ED1.1 Annual Certification Allowance
Confirmed employees may claim annual certification and course reimbursement caps by grade: L1: Rs 15,000 per year; L2: Rs 25,000 per year; L3: Rs 40,000 per year; L4: Rs 60,000 per year; L5: Rs 80,000 per year against valid fee receipts.
"""


def _safe_screen(msg: str) -> guardrails.GuardResult:
    return guardrails.GuardResult(
        allowed=True,
        sanitized_text=msg,
        verdict="SAFE",
        source="llm",
        model="groq/openai/gpt-oss-20b",
    )


def _mock_llm_answer(*args, **kwargs):
    return ("Contextual LLM fallback answer citing the active policy.", 300, 40, "groq/openai/gpt-oss-20b")


def _upload_custom(rt: cloud_app.CloudRuntime, tmp_path: Path, md: str = CUSTOM_HANDBOOK_MD, *, compile_rules: bool = False) -> dict:
    fp = tmp_path / "handbook_v2.md"
    fp.write_text(md, encoding="utf-8")
    with patch("hrassist.guardrails.screen", side_effect=lambda m, *a, **k: _safe_screen(m)):
        return rt.digest_unified_upload(fp, "handbook_v2.md", version="2.0", compile_rules=compile_rules, run_llm_judge=False)


def test_unified_upload_compiles_tier0_rules_for_new_custom_policies(tmp_path: Path):
    rt = cloud_app.CloudRuntime(db_store=None)
    rep = _upload_custom(rt, tmp_path)
    assert rep["status"] == "digested"
    # Verify brand-new domains were detected AND broke into compiled Tier 0 rules
    custom_doms = [d for d in rep["detected_domains"] if d not in ("reimbursement", "leave", "wfh", "posh", "workplace_conduct", "relocation", "probation_exit")]
    assert len(custom_doms) >= 2, f"Expected >=2 custom domains, got {rep['detected_domains']}"
    for cdom in custom_doms:
        assert rep["rules"][cdom]["compiled"] is True
        assert rep["rules"][cdom]["rules_count"] >= 1
        assert cdom in rt.custom_tier0_rules

    sab_dom = next(d for d in custom_doms if "sabbatical" in d)
    edu_dom = next(d for d in custom_doms if "learning" in d or "certif" in d or "education" in d)

    with (
        patch("hrassist.config.has_provider_api_key", return_value=True),
        patch("hrassist.llm.complete_with_model", side_effect=_mock_llm_answer),
    ):
        # 1. Standalone tenure/eligibility lookup on new Sabbatical policy -> Tier 0!
        q1 = "What is the sabbatical tenure eligibility?"
        r1 = rt.chat("s-custom-1", q1, config_id=hybrid_router.HYBRID_CONFIG_ID, account_grade="L3", pre_screened=_safe_screen(q1))
        assert r1["domain"] == sab_dom
        assert r1["route"] == "STANDALONE", r1
        assert r1["tier"] == 0 and str(r1["model"]).startswith("rules:CUST-"), r1
        assert "5 years" in r1["answer"] and "3 months" in r1["answer"]
        assert "S1.1" in r1["retrieved_clauses"]

        # 2. Standalone yes/no question on Sabbatical compensation -> Tier 0 with explicit "No." lead!
        q2 = "Is salary permitted during sabbatical?"
        r2 = rt.chat("s-custom-2", q2, config_id=hybrid_router.HYBRID_CONFIG_ID, account_grade="L3", pre_screened=_safe_screen(q2))
        assert r2["domain"] == sab_dom
        assert r2["route"] == "STANDALONE", r2
        assert r2["tier"] == 0
        assert r2["answer"].lower().startswith("no")
        assert "S1.2" in r2["retrieved_clauses"]

        # 3. Grade-specific cap on new Learning/Certification policy -> Tier 0 using logged-in L4 grade!
        q3 = "What is my annual certification allowance?"
        r3 = rt.chat("s-custom-3", q3, config_id=hybrid_router.HYBRID_CONFIG_ID, account_grade="L4", pre_screened=_safe_screen(q3))
        assert r3["domain"] == edu_dom
        assert r3["route"] == "STANDALONE", r3
        assert r3["tier"] == 0
        assert "Rs 60,000" in r3["answer"]
        assert "ED1.1" in r3["retrieved_clauses"]


def test_custom_tier0_strict_gates_route_nuanced_and_missing_grade_to_llm(tmp_path: Path):
    rt = cloud_app.CloudRuntime(db_store=None)
    _upload_custom(rt, tmp_path)

    with (
        patch("hrassist.config.has_provider_api_key", return_value=True),
        patch("hrassist.llm.complete_with_model", side_effect=_mock_llm_answer),
    ):
        # 1. Missing required grade on grade-dependent custom policy -> routes safely to LLM (never guesses!)
        q_nograde = "What is the annual certification allowance?"
        r_ng = rt.chat("s-gate-1", q_nograde, config_id=hybrid_router.HYBRID_CONFIG_ID, account_grade=None, pre_screened=_safe_screen(q_nograde))
        assert r_ng["route"] == "CONTEXTUAL" and r_ng["tier"] == 2

        # 2. Extra unconsumed qualifier ("overseas university") -> routes safely to LLM
        q_qual = "Can I claim certification allowance for an overseas university degree?"
        r_q = rt.chat("s-gate-2", q_qual, config_id=hybrid_router.HYBRID_CONFIG_ID, account_grade="L3", pre_screened=_safe_screen(q_qual))
        assert r_q["route"] == "CONTEXTUAL" and r_q["tier"] == 2

        # 3. Exception / waiver -> routes safely to LLM
        q_exc = "Can HR grant a waiver on sabbatical tenure?"
        r_e = rt.chat("s-gate-3", q_exc, config_id=hybrid_router.HYBRID_CONFIG_ID, account_grade="L3", pre_screened=_safe_screen(q_exc))
        assert r_e["route"] == "CONTEXTUAL" and r_e["tier"] == 2

        # 4. Earlier probation user fact -> routes custom policy query safely to LLM
        q_p1 = "I'm on probation right now."
        rt.chat("s-gate-4", q_p1, config_id=hybrid_router.HYBRID_CONFIG_ID, account_grade="L3", pre_screened=_safe_screen(q_p1))
        q_p2 = "What is the sabbatical tenure eligibility?"
        r_p2 = rt.chat("s-gate-4", q_p2, config_id=hybrid_router.HYBRID_CONFIG_ID, account_grade="L3", pre_screened=_safe_screen(q_p2))
        assert r_p2["route"] == "CONTEXTUAL" and "probation" in r_p2["route_reason"]


def test_clause_edit_hot_updates_custom_tier0_and_llm_compiler_rejects_hallucinations(tmp_path: Path):
    rt = cloud_app.CloudRuntime(db_store=None)
    rep = _upload_custom(rt, tmp_path)
    edu_dom = next(d for d in rep["detected_domains"] if "learning" in d or "certif" in d or "education" in d)

    # Inline clause edit bumps L4 certification allowance from Rs 60,000 -> Rs 75,000
    ed = rt.apply_clause_edit(
        edu_dom,
        "ED1.1",
        "Confirmed employees may claim annual certification and course reimbursement caps by grade: "
        "L1: Rs 15,000 per year; L2: Rs 25,000 per year; L3: Rs 40,000 per year; L4: Rs 75,000 per year; L5: Rs 95,000 per year.",
        allow_remote_vectors=False,
    )
    assert ed["sync"]["rules_updated"] is True

    with (
        patch("hrassist.config.has_provider_api_key", return_value=True),
        patch("hrassist.llm.complete_with_model", side_effect=_mock_llm_answer),
    ):
        q = "What is my annual certification allowance?"
        r = rt.chat("s-edit-1", q, config_id=hybrid_router.HYBRID_CONFIG_ID, account_grade="L4", pre_screened=_safe_screen(q))
        assert r["tier"] == 0 and "Rs 75,000" in r["answer"] and "60,000" not in r["answer"]

    # LLM compiler verifier must reject hallucinated amounts (Rs 9,99,999) and bogus clause IDs (Z9.9)
    fake_llm_json = json.dumps({
        "rules": [
            {
                "source_clause": "S1.1",
                "title": "Hallucinated Sabbatical",
                "ask_types": ["amount"],
                "required_any": [["sabbatical"]],
                "positive_vocab": ["sabbatical"],
                "answer": "You get Rs 9,99,999 bonus during sabbatical (Clause S1.1).",
            },
            {
                "source_clause": "Z9.9",
                "title": "Nonexistent Clause",
                "ask_types": ["general"],
                "required_any": [["sabbatical"]],
                "positive_vocab": ["sabbatical"],
                "answer": "Bogus clause answer (Clause Z9.9).",
            },
        ]
    })
    sab_chunks = rt.chunks_by_domain[next(d for d in rep["detected_domains"] if "sabbatical" in d)]
    with (
        patch("hrassist.config.has_provider_api_key", return_value=True),
        patch("hrassist.llm.complete_with_model", return_value=(fake_llm_json, 200, 80, "groq/openai/gpt-oss-20b")),
    ):
        rs, info = custom_tier0_rules.compile_custom_domain_rules("sabbatical", sab_chunks, version="2.0", use_llm=True)
        assert info["compiled"] is True
        assert all("9,99,999" not in rule.answer for rule in rs.rules)
        assert all(rule.source_clause != "Z9.9" for rule in rs.rules)
        assert any(rule.source_clause == "S1.1" and "5 years" in rule.answer for rule in rs.rules)


def test_custom_tier0_rules_persist_and_rollback_cleanly(tmp_path: Path):
    db = neon_persistence.NeonPersistenceStore(sqlite_path=tmp_path / "policy_custom_t0.db", force_sqlite=True)
    rt1 = cloud_app.CloudRuntime(db_store=db)
    snap_before = rt1.snapshot_state()
    rep = _upload_custom(rt1, tmp_path)
    sab_dom = next(d for d in rep["detected_domains"] if "sabbatical" in d)
    assert sab_dom in rt1.custom_tier0_rules

    # Hydrate into a brand-new CloudRuntime instance from persisted DB
    rt2 = cloud_app.CloudRuntime(db_store=db)
    assert sab_dom in rt2.custom_tier0_rules
    assert len(rt2.custom_tier0_rules[sab_dom].rule_set.rules) >= 2

    # Rollback removes custom domain and its custom Tier 0 rules cleanly
    rt2.restore_snapshot_state(snap_before)
    assert sab_dom not in rt2.chunks_by_domain
    assert sab_dom not in rt2.custom_tier0_rules
