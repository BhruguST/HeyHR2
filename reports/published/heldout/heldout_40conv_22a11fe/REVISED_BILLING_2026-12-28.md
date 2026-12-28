# Revised API Billing Breakdown (`price_date: 2026-12-28`)

**Source workload:** Frozen 40-conversation / 70-turn blind held-out run (`reports/published/heldout/heldout_40conv_22a11fe/`, commit `22a11fe`)  
**FX rate:** `usd_inr: 85.0`  
**Billing basis:** Standard **paid API list prices only** — **no** Google AI Studio free tier, **no** AI Pro discounts, and **no** promo credits deducted.  
**Price table:** `config/price_table.yaml` (`price_date: "2026-12-28"`)

---

## 1. Configured Model Roles & Standard Paid Rates

| Env Variable | Model | Old Rate (`2026-12-07`, INR / 1M) | Revised Paid Rate (`2026-12-28`, INR / 1M) | USD List Basis (In / Out per 1M) | Change |
|---|---|---|---|---|---|
| `GUARDRAIL_MODEL` | `gemini/gemma-4-26b-a4b-it` | ₹0.00 / ₹0.00 | **₹12.75 / ₹51.00** | `$0.15 / $0.60` (Vertex AI MaaS) | Paid rate applied (removed free-tier ₹0) |
| `SMALL_MODEL` | `groq/openai/gpt-oss-20b` | ₹6.38 / ₹25.50 | **₹14.45 / ₹30.60** | `$0.17 / $0.36` | Groq price update (**2.27× in**, **1.20× out**) |
| `LARGE_MODEL` | `gemini/gemini-3-flash-preview` | ₹25.50 / ₹212.50 | **₹42.50 / ₹255.00** | `$0.50 / $3.00` | Corrected from Gemini 2.5 Flash ref (**1.67× in**, **1.20× out**) |
| `JUDGE_MODEL` | `gemini/gemini-3.1-flash-lite` | ₹21.25 / ₹127.50 | **₹21.25 / ₹127.50** | `$0.25 / $1.50` | Unchanged |
| `EMBEDDER` | `bge` (`local-bge-small`) | ₹0.00 / 1M | **₹0.00 / 1M** | Local CPU | Unchanged (inside fixed infra allocation) |

> `GUARDRAIL_TIMEOUT_SECONDS=15.0` is a latency/failover timeout only (no per-token cost).

---

## 2. Per-Purpose Call & Billing Map

| Purpose | Role / Model | Frequency | Rate (In / Out per 1M) | Code Location |
|---|---|---|---|---|
| Input safety & security screen (`guard_in`) | `GUARDRAIL_MODEL` (`gemini/gemma-4-26b-a4b-it`) | Every non-regex-blocked turn (`max_tokens=200`, `thinkingLevel=MINIMAL`) | ₹12.75 / ₹51.00 | `src/hrassist/guardrails.py` |
| Safety-report classifier (self-harm / harassment) | `GUARDRAIL_MODEL` (`gemini/gemma-4-26b-a4b-it`) | Flagged safety turns only (`max_tokens=120`, redacted trace) | ₹12.75 / ₹51.00 | `src/hrassist/safety_reports.py` |
| Tier 2 answer generation (`opt-hybrid-tier0`) | `SMALL_MODEL` (`groq/openai/gpt-oss-20b`) | Contextual / multi-turn / uncached queries only | ₹14.45 / ₹30.60 | `src/hrassist/assistant.py`, `src/hrassist/cloud_app.py` |
| Query normalizer / slot fallback | `SMALL_MODEL` (`groq/openai/gpt-oss-20b`) | Only when regex fails | ₹14.45 / ₹30.60 | `src/hrassist/guardrails.py`, `src/hrassist/state.py` |
| Ambiguity-triggered listwise reranker | `SMALL_MODEL` (`groq/openai/gpt-oss-20b`) | Only when retrieval confidence is ambiguous (`max_tokens=48`) | ₹14.45 / ₹30.60 | `src/hrassist/cloud_rag.py` |
| Custom policy Tier-0 compiler | `SMALL_MODEL` (`groq/openai/gpt-oss-20b`) | One-time per custom policy upload | ₹14.45 / ₹30.60 | `src/hrassist/custom_tier0_rules.py` |
| Uploaded handbook health judge | `SMALL_MODEL` (`groq/openai/gpt-oss-20b`) | One-time per handbook upload | ₹14.45 / ₹30.60 | `src/hrassist/handbook.py` |
| Baseline & Tier 3 escalation generation | `LARGE_MODEL` (`gemini/gemini-3-flash-preview`) | Every non-blocked turn in `baseline-v1`; rare escalation in optimized pipeline | ₹42.50 / ₹255.00 | `src/hrassist/baseline.py`, `src/hrassist/assistant.py` |
| Policy rule compiler & FAQ prewarm | `LARGE_MODEL` (`gemini/gemini-3-flash-preview`) | One-time per policy version ingest (amortized over 50k queries) | ₹42.50 / ₹255.00 | `src/hrassist/rules.py`, `src/hrassist/cache.py` |
| Offline eval grading / cross-family judge | `JUDGE_MODEL` (`gemini/gemini-3.1-flash-lite`) | Offline evals only (**₹0.00 in production chat**) | ₹21.25 / ₹127.50 | `src/hrassist/eval_harness.py`, `src/hrassist/qa_sim.py` |
| Embeddings & domain routing | `EMBEDDER=bge` (`local-bge-small`) | Every RAG turn & policy ingest | ₹0.00 / 1M | `src/hrassist/domain_router.py` |
| Voice spoken script | Deterministic normalizer | On demand; cached by reply hash | ₹0.00 (default) | `src/hrassist/voice.py` |
| Approvals workflow | Deterministic rules + DB state | On approval action | ₹0.00 | `src/hrassist/approvals.py` |
| Bill upload OCR / tampering scan | `pypdf` for PDFs; image vision (`meta-llama/llama-4-scout-17b-16e-instruct` → `gemini-2.5-flash` / `gemini-2.0-flash`) | Only on uploaded image receipts (separate vision API cost) | ₹0.00 (text PDF) | `src/hrassist/bill_validator.py` |

---

## 3. Reconciled Cost Comparison — 40 Conversations / 70 Turns

### Measured Token Totals (from `turns.jsonl`)
- **Shared guardrail screen (`guard_in`):** 69 LLM-screened turns (+1 regex block at ₹0.00) ≈ **78,852 input / 614 output tokens**
- **`baseline-v1` generation (`gemini/gemini-3-flash-preview`):** 62 calls ≈ **54,434 input / 10,936 output tokens**
- **`opt-hybrid-tier0` generation (`groq/openai/gpt-oss-20b`):** 50 calls (+12 Tier 0 deterministic rules, 4 blocked, 4 safety reports) ≈ **65,823 input / 3,276 output tokens**

### Side-by-Side Direct Variable API Cost (Excl. Fixed Infra)

| Metric | Old Logged Run (`2026-12-07`)* | Revised Paid API (`2026-12-28`, Zero Discounts) |
|---|---:|---:|
| **`baseline-v1` guardrail** | ₹0.4757 | **₹1.0367** |
| **`baseline-v1` generation** | ₹3.7166 | **₹5.1021** |
| **`baseline-v1` embeddings** | ₹0.0087 (`gemini-embedding-001`) | **₹0.0000** (`local-bge-small`) |
| **`baseline-v1` total (40 convs)** | **₹4.2010** (₹0.1050 / conv) | **₹6.1388** (₹0.1535 / conv) |
| **`opt-hybrid-tier0` guardrail** | ₹0.4757 | **₹1.0367** |
| **`opt-hybrid-tier0` generation** | ₹0.5015 | **₹1.0514** |
| **`opt-hybrid-tier0` embeddings** | ₹0.0059 (`gemini-embedding-001`) | **₹0.0000** (`local-bge-small`) |
| **`opt-hybrid-tier0` total (40 convs)** | **₹0.9831** (₹0.0246 / conv) | **₹2.0881** (₹0.0522 / conv) |
| **Net direct API savings** | **76.6%** (₹3.22 saved) | **66.0%** (**₹4.05 saved**) |

*\*Old logged run included 48× `groq/qwen/qwen3.8-27b` guardrail failovers + hosted `gemini/gemini-embedding-001`.*

---

## 4. Key Judge Takeaways

1. **Savings are 66.0% even under the strictest paid billing** (zero free-tier / AI Pro credits, higher `gpt-oss-20b` and `gemini-3-flash-preview` list prices, and full Vertex AI MaaS pricing on `gemma-4-26b-a4b-it`).
2. **Why savings aren't 90%+:** Both pipelines pay the same **₹1.04 fixed safety tax** for the unified fail-closed `guard_in` LLM screen (`gemma-4-26b-a4b-it`), which represents **49.6%** of `opt-hybrid-tier0`'s entire API bill.
3. **Accuracy improved at the same time:** Conversation accuracy rose from **72.5% → 82.5%** and turn accuracy rose from **80.0% → 88.6%** while cutting API spend by **₹4.05 per 40 conversations**.
4. **Offline judge isolation:** `JUDGE_MODEL` (`gemini/gemini-3.1-flash-lite`) is used strictly for offline evals/benchmarks (**₹0.00** in live employee chats).
