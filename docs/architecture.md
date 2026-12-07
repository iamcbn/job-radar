# System Architecture

The Autonomous Job Agent separates **high-volume CPU ingestion and deterministic filtering** from **scale-to-zero private GPU inference** and **sub-3-second edge interaction handling**.

---

## 1. Six-Stage Pipeline Overview

1. **Stage 1 — Ingestion & Longitudinal Tracking (CPU Cron)**
   - Polls global ATS APIs (Greenhouse, Lever, Ashby), remote job boards, regional RSS feeds, and curated research fellowship feeds.
   - Normalizes every posting into a unified `NormalizedJob` schema and computes SHA-256 content hashes.
   - Tracks `first_seen_at`, `last_seen_at`, `times_seen`, and `repost_count` (>14-day reappearance increments `repost_count`) in `job_snapshots` so downstream trust scoring detects stale/reposted roles without relying solely on text heuristics.

2. **Stage 2 — Deterministic Rules & Semantic Pre-Ranker (CPU Cron)**
   - **Rule Gate (`apply_rules`):** Classifies work authorization (`keep_remote`, `keep_visa`, `review_unclear`, `discard`), rejects senior/executive titles or 5+ year experience floors, filters off-target departments, and catches obvious scam markers (`upfront fee`, `Telegram/WhatsApp-only interview`, free webmail contacts, crypto/check deposit prompts) before spending GPU cycles.
   - **CPU Bi-Encoder Pre-Ranker:** Encodes job titles + HTML-stripped snippets against multi-tier positioning anchor queries using baked `sentence-transformers/all-MiniLM-L6-v2` weights (`prerank_image`), adding priority-sector and freshness boosts.
   - **Quota-Reserved Shortlist:** Reserves slots within `top_k` for local-market roles and research fellowships while capping per-company dominance (`max_per_company`), keeping GPU batch inputs focused and diverse.

3. **Stages 3–4 — Private Scale-to-Zero LLM Serving (`vLLM` on Modal L4)**
   - Serves `Qwen/Qwen2.5-14B-Instruct-AWQ` via vLLM behind an OpenAI-compatible `/v1/chat/completions` endpoint protected by `PRIVATE_LLM_API_KEY`.
   - Configured with `min_containers=0`, `max_containers=1`, `scaledown_window=60`, and `@modal.concurrent(max_inputs=16)`.
   - The async client enforces `asyncio.Semaphore(max_concurrency=8)` with cold-start-aware read timeouts (`180s` first read, `60s` warm reads) and `response_format={"type": "json_schema", ...}` constrained decoding.

4. **Stage 5 — Multi-Agent Evaluation, FX Routing & Claim-Grounded Tailoring**
   - **`TrustAgent`:** Assigns `trust_score (0–100)` and classifies `legit | ghost | scam`, incorporating Stage 2 `rule_flags`, `repost_count`, and `days_open`, plus an anti-false-positive rule for standard corporate anti-scam legal footers.
   - **`FitAgent`:** Evaluates fit across 5 positioning tiers, extracts work-authorization tags, optional disclosed salary spans, `is_junior_or_intern`, upside signals, and up to 5 canonical missing skill tags.
   - **Deterministic FX Comp Router:** Loads the private compensation baseline strictly into transient Python memory from secret environment variables, fetches live USD pivot FX rates (falling back cleanly to static rates offline), converts disclosed compensation across 5 currencies (USD, EUR, GBP, CAD, and local baseline currency), and assigns safe human-readable route labels with zero baseline figures leaked.
   - **`TailorAgent` + Claim-Grounding Gate:** Drafts 3–5 tailored CV bullets, a 3-sentence hiring-manager outreach note, and a LinkedIn boolean search query for top winners. Every output passes through deterministic claim-ID and regex numeric provenance checks before persistence.

5. **Stage 6 — Edge Proxy, Interactive Discord UI & Pure-Python PDF Engine**
   - Posts color-coded Discord digest cards with interactive buttons (`Approve & Draft`, `Path B — Keep`, `Path C — Keep`, `Skip`, `Flag Fake`) and supports slash commands (`/ask`, `/jobs`, `/stats`, `/profile`) plus chat-driven profile syncing (`!profile`).
   - On `Approve & Draft`, renders a single-column ATS-friendly **PDF 1.4** tailored resume (`cv_pdf.py`, pure Python with zero native PDF dependencies) using verified profile data and the job's grounded bullets, attaching it directly to the `#outreach` card.

6. **Continuous Loops — Outreach CRM & Weekly Skill-Gap Sprint**
   - **Daily Outreach CRM:** Posts Day 5 follow-up and Day 12 final check-in reminders for approved applications and automatically halts reminders once marked replied.
   - **Weekly Growth Agent:** Aggregates 14-day `missing_skills` frequencies and 7-day funnel conversion metrics from SQLite, calling the private LLM once per week to publish a focused weekend skill-sprint brief.

---

## 2. Edge-to-GPU Interaction Sequence (Sub-3s Discord SLA)

Discord drops any interaction webhook that fails to respond within **3,000 ms**. Because a cold-starting Python FastAPI container on Modal can exceed 3 seconds, an edge proxy absorbs the synchronous HTTP boundary:

```mermaid
sequenceDiagram
    autonumber
    actor User as Candidate (Discord)
    participant Edge as Cloudflare Worker Proxy
    participant ModalWH as Modal ASGI Webhook (scaledown=10s)
    participant Worker as Async Modal Worker
    participant Vol as Persistent Volume (SQLite)

    User->>Edge: Click "Approve & Draft" or run /ask
    Edge->>Edge: Verify X-Signature-Ed25519 (WebCrypto)
    Edge-->>User: 200 OK {"type": 5 or 6} (<50ms Deferred ACK)
    Edge->>ModalWH: ctx.waitUntil(POST forwarded payload + Ed25519 headers)
    ModalWH->>ModalWH: Re-verify Ed25519 signature (PyNaCl)
    ModalWH->>Worker: spawn.aio(action / command, interaction_token)
    ModalWH-->>Edge: 202 Accepted
    Worker->>Vol: job_volume.reload()
    Worker->>Vol: Update applications/outreach_contacts & commit()
    Note over Worker: Generate tailored PDF 1.4 CV or query private LLM
    Worker->>User: PATCH /webhooks/{app_id}/{token}/messages/@original + #outreach card
```

---

## 3. Deterministic Routing & Claim-Grounding State Machine

```mermaid
stateDiagram-v2
    [*] --> TrustCheck: Shortlisted Job
    TrustCheck --> AutoDiscard: trust_score < 40 (scam)
    TrustCheck --> FitCheck: trust_score >= 40

    FitCheck --> Skip: auth_tag == discard or unclear non-remote
    FitCheck --> PathC: Research Fellowship / Residency (fit >= 45)
    FitCheck --> CompCompare: Eligible Role + Disclosed Salary
    FitCheck --> UndisclosedCheck: Eligible Role + Comp Undisclosed

    CompCompare --> PathA: Converted >= Baseline * (1 + uplift%) & fit >= 70
    CompCompare --> Stretch: Meets target with 2-4 missing skills (45 <= fit < 70)
    CompCompare --> PathB: Below target with mentorship/conversion/visa upside
    CompCompare --> Skip: Below target without upside

    UndisclosedCheck --> CompUndisclosed: fit >= 70
    UndisclosedCheck --> PathB: Intern/grad with upside (fit >= 45)
    UndisclosedCheck --> Stretch: 2-4 missing skills (fit >= 45)
    UndisclosedCheck --> Skip: Otherwise

    state "Tailor & Grounding Gate (Top Winners)" as TailorGate {
        [*] --> DraftAttempt1: TailorAgent JSON Schema
        DraftAttempt1 --> VerifyClaims: Check claim_ids + regex numbers
        VerifyClaims --> GroundedPass: 0 violations
        VerifyClaims --> DraftAttempt2: Violation found -> Retry with exact error
        DraftAttempt2 --> ReVerify: Re-run deterministic check
        ReVerify --> GroundedPass: 0 violations
        ReVerify --> SafeFallback: Drop ungrounded bullets / deterministic claim fallback
    }

    PathA --> TailorGate
    CompUndisclosed --> TailorGate
    PathB --> TailorGate
    PathC --> TailorGate
```

---

## 4. SQLite Persistence Schema (Modal Volume Safe)

SQLite runs with `PRAGMA journal_mode=DELETE;` and `PRAGMA foreign_keys=ON;` to prevent `.db-wal` sidecar desynchronization across ephemeral serverless containers sharing a network-mounted volume.

| Table | Purpose | Key Privacy / Integrity Invariant |
| --- | --- | --- |
| `jobs` | Normalized postings, `content_hash`, Stage 2 `auth_tag`, `rule_flags`, `prerank_score`, `shortlisted` | Unique `external_key` (`source:external_id`) |
| `job_snapshots` | Longitudinal `first_seen_at`, `last_seen_at`, `times_seen`, `repost_count` | Detects >14-day repost cycles |
| `companies` | Polled ATS slugs, sectors, and `last_polled_at` timestamps | Tracks ingestion health per company |
| `evaluations` | `trust_score`, `fit_score`, `route`, `safe_comp_label`, `missing_skills`, `human_flag` | Stores **zero** private baseline figures |
| `drafts` | Grounded CV bullets JSON, outreach draft, LinkedIn query, `grounding_retries`, `dropped_bullets` | Every bullet verified before commit |
| `applications` | Human triage decisions (`approved`, `skipped`, `pathb_keep`, `pathc_keep`) | Drives CRM & analytics |
| `outreach_contacts` | Minimal contact-free tracking (`company`, `target_role`, `status`, Day 5/12 reminder timestamps) | Stores **no** recruiter PII (names/emails omitted) |
| `chat_history` | Per-channel `/ask` and `!profile` sync state & profile version history | Enables context-aware Discord Q&A |

---

## 5. Serverless Execution Cadence (UTC)

| Schedule (UTC) | Modal Function | Compute Tier | Responsibility |
| --- | --- | --- | --- |
| `0 */6 * * *` | `run_sourcing` | CPU-only | Poll ATS APIs, remote boards, RSS & fellowships; update `job_snapshots`; post ingestion summary |
| `30 4 * * *` | `run_prerank` | CPU-only (`all-MiniLM-L6-v2`) | Apply Stage 2 rules, compute semantic pre-rank scores, reserve quotas, post Top-10 preview |
| `0 5 * * *` | `run_daily_batch` | CPU orchestrator -> L4 vLLM | Sync `!profile` updates, run Stage 5 Trust/Fit/FX/Tailor pipeline, post Discord digest cards |
| `0 17 * * *` | `run_outreach_crm_cron` | CPU-only | Send Day 5 and Day 12 follow-up nudges for open outreach records |
| `0 17 * * 0` | `run_sunday_growth` | CPU orchestrator -> L4 vLLM | Aggregate 14-day skill gaps & 7-day funnel metrics; publish weekly growth sprint |
| On-demand | `discord_webhook` -> workers | CPU ASGI (`scaledown=10s`) | Verify Ed25519 interactions, process buttons & slash commands, render tailored CV PDFs |
