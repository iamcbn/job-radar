# Sample Pipeline Run (Zero-PII Synthetic Demo)

This document shows actual captured output from the offline zero-PII demo harness (`demo` branch of the private repository). All candidate details, compensation baselines, company names, and job URLs are **100% synthetic** (`Alex Mercer (Synthetic Demo)`), exercising the production Stage 1, 2, 5, and 6 Python modules offline.

---

## 1. Stage 1 & Stage 2 Execution

* **Candidate Fixture:** Generic synthetic claims profile (`Remote (UTC+0)`, synthetic USD compensation baseline held strictly in memory)
* **Stage 1 (Ingestion & Idempotent Dedup):**
  * Initial upsert: `fetched=7, new=7, updated=0, reposts=0`
  * Repeat upsert: `fetched=7, new=0, updated=7, reposts=0`
* **Stage 2 (Deterministic Rules + CPU Pre-Ranker):**
  * `scanned=7, eligible=6, discarded=1, shortlisted=6`
  * **Pre-LLM Discard:** `Stealth Staff Systems — Principal Staff ML Architect` (`US Only`, flags: `["auth:excluded", "seniority:too_senior"]`) — filtered out in Stage 2 before any LLM call.

---

## 2. Stage 5 Routing Outcomes (Synthetic Cohort)

16 total structured LLM calls (`6` Trust, `5` Fit, `5` Tailor including `1` automated grounding retry):

| ID | Company | Role | Trust | Fit | Auth Tag | Assigned Route | Safe Comp Label | Tailored |
| :---: | --- | --- | :---: | :---: | --- | --- | --- | :---: |
| 1 | Helios Grid Telemetry | Associate IoT Data Scientist | `93` (`legit`) | `91` | `keep_remote` | `Apply (Path A)` | `Meets Path A target ($110,000 - $130,000/yr)` | Yes (`3` bullets) |
| 2 | MedLoom BioAI | Clinical NLP & ML Engineer | `90` (`legit`) | `87` | `keep_remote` | `Apply (Comp Undisclosed — Check)` | `Comp undisclosed — verify range` | Yes (`2` bullets) |
| 3 | NovaScale Labs | Paid Machine Learning Intern (Conversion Track) | `86` (`legit`) | `75` | `keep_remote` | `Path B — Your Call` | `Below Path A target ($2,400/month)` | Yes (`2` bullets) |
| 4 | Aether AI Institute | AI for Science Research Fellow | `94` (`legit`) | `83` | `keep_visa` | `Path C — Research & Fellowships` | `Path C research/fellowship ($3,500/month)` | Yes (`2` bullets) |
| 5 | QuickCash Remote Ops | Instant Approval AI Data Specialist | `12` (`scam`) | `—` | `—` | `auto_discard` | `Auto-discarded (low trust)` | No |
| 6 | Apex Retail Analytics | Junior Reporting Analyst | `82` (`legit`) | `62` | `keep_remote` | `Skip` | `Below Path A target ($36,000/yr)` | No |

---

## 3. Claim-Grounding Gate Retry Trace

To verify hallucination prevention live during the demo, Attempt 1 for **Helios Grid Telemetry** intentionally injects an unverified metric (`94%`):

1. **Attempt 1 (Rejected):**
   > *"Monitored distributed remote monitoring system (RMS) IoT telemetry across 120 field sites and cut unplanned downtime by **94%**."* (`source_claim_ids=["work_telemetry_01"]`)
2. **Deterministic Gate Violation:** `Number '94%' not found in cited claims ['work_telemetry_01']` -> triggers automated retry (`grounding_retries = 1`).
3. **Attempt 2 (Verified & Persisted):**
   > *"Monitored distributed remote monitoring system (RMS) IoT telemetry across 120 field sites over 2.5 years and reduced alarm triage overhead by 30%."* (`source_claim_ids=["work_telemetry_01"]`)
4. **Final Grounding Audit:** `total_drafts=4, total_bullets=9, fabrication_count=0, passed=True`

---

## 4. Alerts Telemetry & Sample Discord Digest Embed

### `#alerts` Telemetry Summary
```text
[job-agent] daily scoring complete
shortlisted 6 | dropped (<40) 1 | Apply 2 (Path A 1, Undisclosed 1) | Path B 1 | Path C 1 | Stretch 0 | GPU 0.03s | grounding failures 0
```

### Rendered Discord Embed Card (`Job ID #1`)
```json
{
  "title": "[Apply (Path A)] Associate IoT Data Scientist — Helios Grid Telemetry",
  "url": "https://careers.example.invalid/helios-grid/associate-iot-ds",
  "color": 3066993,
  "fields": [
    { "name": "Trust & Reposts", "value": "`93/100` | reposts `0`", "inline": true },
    { "name": "Fit & Auth", "value": "`91/100` | `keep_remote`", "inline": true },
    { "name": "Comp & Upside", "value": "Meets Path A target ($110,000 - $130,000/yr)", "inline": false },
    { "name": "Missing Skills", "value": "None flagged", "inline": false },
    {
      "name": "Links",
      "value": "[Apply here](https://careers.example.invalid/helios-grid/associate-iot-ds)\nLinkedIn query: `\"Head of Data\" OR \"Telemetry Lead\" \"Helios Grid Telemetry\"`",
      "inline": false
    },
    {
      "name": "Tailored Preview",
      "value": "• Monitored distributed remote monitoring system (RMS) IoT telemetry across 120 field sites over 2.5 years and reduced alarm triage overhead by 30%.\n• Built automated Python and SQL anomaly reporting pipelines covering 3.7 years of cumulative operational and technical work history.\n• Deployed a two-stage semantic recommender (MiniLM bi-encoder + cross-encoder reranking) with FastAPI achieving 89% hit rate@10 across 239 queries.\n\n**Outreach:** Hi Helios Grid Telemetry team, I applied for the Associate IoT Data Scientist role given my experience in remote sensor monitoring. I monitored RMS IoT telemetry across 120 field sites over 2.5 years and reduced alarm triage overhead by 30%. Would welcome a brief chat if my background fits.",
      "inline": false
    }
  ],
  "footer": { "text": "Job ID #1 | greenhouse" }
}
```

---

## 5. Privacy & Artifact Verification

* **Baseline Leak Audit:** `embed_leaks=0`, `db_leaks=0`, `passed=True` (none of the synthetic compensation baseline figures appear in Discord embeds or SQLite `evaluations` rows).
* **Tailored CV PDF Artifact:** `tailored_cv_demo.pdf` (`4,140 bytes`, `%PDF-1.4` single-column ATS format verified readable via `pypdf.PdfReader`).
