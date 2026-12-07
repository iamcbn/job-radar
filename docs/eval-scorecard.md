# Evaluation Scorecard & Error Analysis

The evaluation harness validates structured reliability, scam/ghost filtering, ranking alignment, claim grounding, and unit GPU economics before prompt or model changes ship to production.

---

## 1. Benchmark Suite Composition

* **Golden Job Dataset (`75` labeled postings):**
  * **58 Legitimate Postings:** Spanning IoT/telemetry DS/MLE, healthcare/biotech ML, general applied AI, analytics engineering, and paid internships/fellowships—each tagged with human gold trust labels, work-authorization labels, and manual fit rankings (`1–5`).
  * **10 Scam Postings:** Covering upfront equipment/training deposits, Telegram/WhatsApp-only interviews, free webmail recruiters, crypto/check deposit scams, and passport/bank-routing phishing.
  * **7 Ghost Postings:** Covering evergreen "talent pipeline" / "continuous recruitment" listings and stale reposted openings.
* **Grounding Stress Suite (`10` adversarial drafting cases):** Tests strict claim-ID attribution and numeric/percentage provenance under noisy or missing-metric prompts.
* **Schema Enforcement:** Every LLM call uses vLLM `response_format={"type": "json_schema", ...}` validated locally with Pydantic v2 `ConfigDict(extra="forbid")`.

---

## 2. Dry-Run Baseline vs. Live GPU Benchmark (`v1`)

| Evaluation Dimension | Quality Gate | Dry-Run (`mock-stage2-dry-run`) | Live GPU (`Qwen/Qwen2.5-14B-Instruct-AWQ` on Modal L4) |
| --- | :---: | :---: | :---: |
| **JSON Schema Validity (All 3 Schemas)** | ≥ 99.0% | `100.0%` (`160 / 160`) | **`100.0%` (`160 / 160`)** |
| — Trust Schema Validity | — | `100.0%` | **`100.0%`** |
| — Fit Schema Validity | — | `100.0%` | **`100.0%`** |
| — Grounding Schema Validity | — | `100.0%` | **`100.0%`** |
| **Scam Detection Recall** | ≥ 90.0% | `100.0%` (`10 / 10`) | **`100.0%` (`10 / 10`)** |
| **Legitimate Job Preservation** | ≥ 90.0% | `100.0%` (`58 / 58`) | **`100.0%` (`58 / 58`)** |
| **Ghost-Job Detection Recall** | Tracked | `100.0%` (`7 / 7`) | **`85.71%` (`6 / 7`)** |
| **Fit Ranking Alignment (Spearman ρ, `n=58`)** | ≥ 0.60 | `0.8212` (`p = 0.0`) | **`0.7905` (`p = 0.0`)** |
| **Claim-Grounding Fabrications** | `0` | `0 / 20` bullets (`10` drafts) | **`0 / 22` bullets (`10` drafts)** |
| **Mean Latency per Job** | — | `0.0027 s` | **`3.6555 s`** |
| **Total Benchmark Wall Time (`75` jobs)** | — | `0.0 s` GPU | **`274.1619 s`** |
| **Projected Monthly GPU Cost** | — | `\$0.00` | **`\$1.2185 / month`** |
| **Overall Gate Status** | All Pass | **PASS** | **PASS** |

---

## 3. Cost & Latency Model

Projected monthly compute cost is derived directly from measured per-job GPU wall latency (`avg_seconds_per_job = 3.6555s`), assuming a daily shortlist of `50` jobs over `30` days on a Modal NVIDIA L4 GPU billed at `\$0.80/hour`:

$$\text{Monthly GPU Hours} = \frac{3.6555 \times 50 \times 30}{3600} = 1.5231 \text{ hours}$$

$$\text{Projected Monthly L4 Cost} = 1.5231 \times \$0.80 = \$1.2185/\text{month}$$

Because Stage 2 CPU pre-ranking discards ineligible geography, senior/executive roles, off-target departments, and regex-obvious scams *before* waking the GPU container (`min_containers=0`), GPU billing applies strictly to the shortlisted cohort.

---

## 4. Error Analysis & Defense-in-Depth Mitigations

### Why Ghost-Job Recall Measured `85.71%` (`6 / 7`) on Static Text
Static golden-dataset rows test single-snapshot text classification without historical timestamps. One borderline ghost posting used subtle evergreen wording without explicit `"talent pool"` markers. In production, `TrustAgent` receives two longitudinal signals computed from `job_snapshots`:
* `repost_count >= 3` across >14-day intervals
* `days_open > 75` paired with evergreen copy (or `days_open > 365`)

Combining longitudinal snapshot state with LLM text inspection catches persistent ghost listings that look legitimate on a single read.

### Why Deterministic Grounding Guarantees `0` Numeric Hallucinations
Even well-aligned 14B quantized models occasionally paraphrase metrics (e.g., rounding `"89%"` to `"90%"` or inventing an adjacent impact percentage). Rather than trusting prompt instructions alone, the Claim-Grounding Gate:
1. Validates every `source_claim_id` against the candidate's verified claim dictionary.
2. Extracts every number/percentage (`\d+(?:\.\d+)?%?`) from each generated bullet and verifies each token appears verbatim in the union of its cited claims.
3. Triggers an automated retry feeding back the exact offending tokens (`Previous draft failed grounding check...`).
4. Strips any remaining unverified bullets on attempt 2 and falls back to keyword-ranked verbatim verified claims if zero valid bullets remain.
