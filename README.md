# Autonomous Job Agent — System Architecture & Eval Scorecard

![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![Modal Serverless L4](https://img.shields.io/badge/GPU-Modal%20Serverless%20L4-00C853)
![vLLM Qwen2.5-14B-AWQ](https://img.shields.io/badge/LLM-vLLM%20%C2%B7%20Qwen2.5--14B--AWQ-6C5CE7)
![Cloudflare Workers](https://img.shields.io/badge/Edge-Cloudflare%20Workers%20Ed25519-F38020?logo=cloudflare&logoColor=white)
![Pydantic v2](https://img.shields.io/badge/Schemas-Pydantic%20v2%20Strict-E92063)
![Automated Tests](https://img.shields.io/badge/Tests-58%20Automated%20Checks-2ECC71)

A privacy-first, multi-agent career discovery, verification, and human-in-the-loop (HITL) outreach system running on scale-to-zero serverless GPUs and edge compute for **\$1.22/month** in measured GPU inference cost.

> **Why the source repository is private:** The live codebase contains personal career targeting rules, compensation thresholds, curated company watchlists, and candidate telemetry. This repository publishes the full **system architecture**, **engineering trade-offs (ADRs)**, **sanitized evaluation scorecard**, **interactive web workbench**, and **30-second walkthrough demo** as verifiable engineering proof. Live screen-share walkthroughs of the private codebase and test suite are available on request.

---

## 30-Second Walkthrough & Interactive Web Demo

![Autonomous Job Agent 30-Second Walkthrough](assets/demo.gif)

* **Interactive Web Workbench:** Open [index.html](index.html) locally in any browser—or enable **GitHub Pages** (`Settings -> Pages -> Deploy from branch: main / (root)`) for a live portfolio link—to triage the synthetic Discord `#daily-digest` cards, simulate the Claim-Grounding Gate (`94%` rejection + custom bullet tester), inspect the in-memory compensation boundary, and adjust the Modal L4 GPU cost model.
* **Full HD Walkthrough Video:** [assets/demo.mp4](assets/demo.mp4) (`1280×720`, 30s) · **Poster:** [assets/demo-poster.png](assets/demo-poster.png) · **CLI Transcript:** [docs/sample-run.md](docs/sample-run.md)

---

## The Engineering Problem

Naive LLM job-search automations fail on four production failure modes:
1. **PII & Telemetry Leakage:** Sending resumes, salary baselines, and career history to third-party hosted LLM APIs leaks sensitive personal data, and naive prompt wrappers frequently echo compensation thresholds into logs or notifications.
2. **Hallucinated Resume Claims:** Off-the-shelf models routinely invent percentages, team sizes, or years of experience when tailoring bullets to a job description.
3. **Scam & Ghost-Job Noise:** Public boards and RSS feeds contain fraudulent listings (identity/banking phishing, upfront fees) and evergreen "talent pool" postings that waste human review time.
4. **Serverless Cold-Start Timeouts:** Discord requires HTTP interaction acknowledgments within **3 seconds**, whereas scale-to-zero Python/GPU containers can take longer on cold start.

---

## System Architecture

```mermaid
flowchart TB
    subgraph S1["Stage 1 · Ingestion & Longitudinal Tracking (CPU Cron)"]
        SRC["Global ATS APIs (Greenhouse, Lever, Ashby)<br/>Remote Boards, Regional RSS, Research Fellowships"]
        DEDUP["Content-Hash Dedup &<br/>14-Day Repost Tracker"]
        DB[(SQLite on Persistent Volume<br/>PRAGMA journal_mode=DELETE)]
        SRC --> DEDUP --> DB
    end

    subgraph S2["Stage 2 · Deterministic Filter & Pre-Ranker (CPU Cron)"]
        RULES["Deterministic Rules<br/>Work Auth · Seniority · Scam Regex"]
        MINILM["all-MiniLM-L6-v2 Bi-Encoder<br/>Multi-Tier Anchor Cosine Similarity"]
        QUOTA["Quota-Reserved Top-K Shortlist<br/>(Local + Fellowship + Company Cap)"]
        DB --> RULES --> MINILM --> QUOTA --> DB
    end

    subgraph S34["Stage 3–4 · Private Scale-to-Zero Inference"]
        VLLM["Self-Hosted vLLM Server<br/>Qwen2.5-14B-Instruct-AWQ on NVIDIA L4<br/>min_containers=0 · Bearer Auth"]
    end

    subgraph S5["Stage 5 · Multi-Agent Verification & Routing"]
        TRUST["TrustAgent<br/>Scam / Ghost / Legit"]
        FIT["FitAgent<br/>Fit Score · Auth · Upside · Salary"]
        FX["In-Memory FX Comp Router<br/>5-Currency Pivot · Zero Serialization"]
        TAILOR["TailorAgent + Claim-Grounding Gate<br/>Numeric Provenance · Retry · Fallback"]
        QUOTA --> TRUST --> FIT --> FX --> TAILOR
        TRUST <--> VLLM
        FIT <--> VLLM
        TAILOR <--> VLLM
    end

    subgraph S6["Stage 6 · Edge Proxy, HITL Discord UI & CRM"]
        EDGE["Cloudflare Worker<br/>Ed25519 Verify & <3s ACK"]
        MODAL_WH["Modal FastAPI Webhook<br/>10s Scaledown -> Async Worker"]
        DISCORD["Discord Digest & Slash Commands<br/>/ask · /jobs · /stats · /profile"]
        PDF["Pure-Python PDF 1.4 Generator<br/>Tailored ATS CV & Job List Exports"]
        CRM["Outreach CRM (Day 5 / Day 12)<br/>& Weekly Skill-Gap Growth Sprint"]
        TAILOR --> DISCORD
        DISCORD <--> EDGE --> MODAL_WH
        MODAL_WH --> PDF
        MODAL_WH --> DB
        DB --> CRM --> DISCORD
    end
```

---

## Live Evaluation Scorecard (`Qwen/Qwen2.5-14B-Instruct-AWQ` on Modal L4)

All quality gates are measured against a **75-job golden benchmark** (58 legitimate, 10 scam, 7 ghost postings) plus **10 claim-grounding stress cases** using strict `ConfigDict(extra="forbid")` Pydantic v2 schemas:

| Metric | Quality Gate | Measured Live GPU Result | Notes |
| --- | :---: | :---: | --- |
| **Structured JSON Validity** | ≥ 99.0% | **100.0%** (`160 / 160`) | Trust, Fit, and Grounding schemas |
| **Scam Detection Recall** | ≥ 90.0% | **100.0%** (`10 / 10`) | Zero missed scam postings |
| **Legitimate Job Preservation** | ≥ 90.0% | **100.0%** (`58 / 58`) | Zero false-positive drops on legit roles |
| **Ghost-Job Detection Recall** | Tracked | **85.7%** (`6 / 7`) | Supplemented by 14-day `repost_count` tracking |
| **Fit Ranking Alignment (Spearman ρ)** | ≥ 0.60 | **0.7905** (`n = 58`, `p < 1e-6`) | Ranked against human gold labels (1–5) |
| **Claim-Grounding Fabrications** | `0` | **0 / 22 bullets** (`0.0%`) | 10 tailored drafts, deterministic numeric verifier |
| **Mean GPU Wall Latency** | — | **3.66 s / job** | `274.16 s` total across 75 benchmark jobs |
| **Projected Monthly GPU Cost** | — | **\$1.22 / month** | `50 jobs/day × 30 days` @ `\$0.80/hr` NVIDIA L4 |

Full dry-run vs. live GPU comparison and error analysis: [docs/eval-scorecard.md](docs/eval-scorecard.md).

---

## Security & Privacy Architecture

* **Zero-Data-Retention Inference:** All LLM scoring and drafting run on a private OpenAI-compatible vLLM endpoint on Modal L4 GPUs (`min_containers=0`) behind Bearer authentication. Candidate data never leaves self-hosted infrastructure.
* **In-Memory Compensation Boundary:** Private salary baselines exist solely inside transient Python dataclasses during routing. Automated privacy assertions verify zero baseline figures appear in SQLite evaluations, logs, or Discord JSON payloads.
* **Deterministic Claim-Grounding Gate:** Every tailored CV bullet and outreach message must cite verified claim IDs; regex provenance checks verify every digit and percentage verbatim before rendering, triggering an automated retry or deterministic fallback on violation.
* **Cryptographic Webhook Verification:** Every Discord interaction is verified with Ed25519 signatures at the Cloudflare Worker edge and re-verified on the Modal webhook backend.
* **SSRF-Guarded Profile Sync:** External portfolio/GitHub links parsed from chat updates are validated against private IP/hostname allowlists before fetching.

---

## Verification & Offline Demo Harness

* **Automated Test Coverage:** **58 automated tests** across the private codebase (`57` Python `pytest` unit/integration tests covering sourcing, deduplication, rule filters, MiniLM pre-ranking, FX routing, grounding retries, PDF generation, and Ed25519 webhook flows + `1` Node.js `node:test` suite for the Cloudflare Worker edge proxy).
* **Zero-PII Interview Demo Branch:** A dedicated offline `demo` branch runs Stages 1, 2, 5, and 6 end-to-end against a fictional candidate persona and 7 synthetic postings—including an intentional hallucination injection (`94%`) that proves the grounding gate catches, retries, and passes with `0` fabrications. See [docs/sample-run.md](docs/sample-run.md).

---

## Documentation Index

| Document | Contents |
| --- | --- |
| [index.html](index.html) | Self-contained, zero-PII interactive web demo (Discord HITL triage, Grounding simulator, Funnel & GPU cost calculator) |
| [assets/demo.mp4](assets/demo.mp4) | 30-second HD walkthrough (`1280×720`) covering tests, CLI routing table, grounding retry, Discord ACK, and tailored PDF CV |
| [assets/demo.gif](assets/demo.gif) | Inline animated preview embedded at the top of this README |
| [docs/architecture.md](docs/architecture.md) | 6-stage pipeline deep dive, edge-to-GPU sequence diagram, routing state machine, SQLite schema, UTC cron schedule |
| [docs/eval-scorecard.md](docs/eval-scorecard.md) | Dry-run vs. live GPU benchmark comparison, cost/latency formula, ghost-job & grounding error analysis |
| [docs/design-decisions.md](docs/design-decisions.md) | 6 Architecture Decision Records (ADRs) covering vLLM vs. APIs, CPU pre-ranking, grounding gates, edge proxies, and SQLite locking |
| [docs/sample-run.md](docs/sample-run.md) | Captured output from the zero-PII offline demo runner (routing table, grounding retry trace, Discord embed JSON, PDF output) |
| [benchmarks/eval_summary.json](benchmarks/eval_summary.json) | Machine-readable JSON summary of dry-run and live GPU evaluation runs |
