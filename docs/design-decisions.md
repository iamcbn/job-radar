# Architecture Decision Records (ADRs)

Key engineering trade-offs made to balance privacy, hallucination safety, responsiveness, and serverless cost.

---

## ADR-01: Self-Hosted Scale-to-Zero vLLM (`Qwen2.5-14B-Instruct-AWQ`) vs. Third-Party LLM APIs

* **Context:** Tailoring resumes and scoring career fit requires sending structured work history, project metrics, and positioning strategy into every prompt. Relying on commercial third-party APIs creates data-retention exposure and recurring token costs.
* **Decision:** Deploy `Qwen/Qwen2.5-14B-Instruct-AWQ` via vLLM on Modal serverless NVIDIA L4 GPUs with `min_containers=0`, `scaledown_window=60`, Hugging Face weights cached on a persistent volume, and Bearer token authentication.
* **Consequences:**
  * **Pros:** Zero external data retention; predictable **\$1.22/month** compute cost at 50 shortlisted jobs/day; native OpenAI `json_schema` guided decoding yields **100% JSON validity** (`160/160`).
  * **Cons:** Requires cold-start tolerance (`first_read_timeout=180s`) and client-side concurrency throttling (`Semaphore(8)`).

---

## ADR-02: Two-Stage Funnel (CPU `all-MiniLM-L6-v2` Pre-Ranker Before GPU LLM)

* **Context:** Daily ingestion pulls hundreds of postings across ATS APIs and remote boards. Running 3 LLM calls per raw posting would multiply GPU runtime and cost.
* **Decision:** Run deterministic Stage 2 rule filters (`apply_rules`) + a CPU-only `all-MiniLM-L6-v2` bi-encoder pre-ranker baked into a lightweight CPU container image (`prerank_image`), reserving the GPU purely for the quota-balanced `top_k` shortlist.
* **Consequences:**
  * **Pros:** Eliminates obvious geo-ineligible, over-senior, off-target, and regex-flagged scam listings at near-zero CPU cost while ensuring balanced coverage across local roles, fellowships, and remote targets.
  * **Cons:** Relies on high-recall deterministic rules so viable postings are not prematurely dropped before semantic ranking (verified by automated filter & quota tests).

---

## ADR-03: Deterministic Claim-Grounding Gate Over Prompt-Only Guardrails

* **Context:** Tailoring CV bullets and hiring-manager outreach notes carries high reputational risk if an LLM exaggerates metrics or invents percentages.
* **Decision:** Enforce a strict two-step verification gate (`grounding.py` + `tailor_agent.py`):
  1. Every generated bullet must cite explicit `source_claim_ids` from the candidate's verified claims list.
  2. A deterministic regex verifier ensures every numeric token/percentage in generated bullets and outreach drafts traces verbatim to cited claims (or the job's company/title context for outreach), retrying once on violation and deterministically dropping ungrounded bullets or falling back to verified claims if needed.
* **Consequences:**
  * **Pros:** **0 fabrications** across `22/22` live eval bullets and guaranteed safe degradation even under adversarial prompts.
  * **Cons:** Minor latency overhead (`1` extra LLM call) when a retry is triggered.

---

## ADR-04: In-Memory Compensation Boundary (Zero Baseline Serialization)

* **Context:** Routing roles by compensation requires comparing multi-currency job salaries against the candidate's current baseline plus a target uplift percentage—without ever storing or leaking personal salary figures into SQLite, logs, or Discord cards.
* **Decision:** Load compensation environment variables exclusively into an in-memory `CompBaseline` dataclass during routing (`comp_router.py`), perform USD-pivot FX conversion inside Python, and emit only sanitized route labels (`Apply (Path A)`, `Path B — Your Call`, etc.) and the job's own disclosed range.
* **Consequences:**
  * **Pros:** Complete separation between private financial thresholds and persisted application state; verified by automated leak tests across serialized Discord embeds and SQLite rows.
  * **Cons:** Threshold audits require inspecting runtime environment secrets rather than historical DB columns.

---

## ADR-05: Cloudflare Worker Ed25519 Edge Proxy for Sub-3s Discord ACKs

* **Context:** Discord invalidates any interaction webhook that does not return an HTTP ACK within **3 seconds**. Cold-starting a Modal FastAPI ASGI container routinely approaches or exceeds that window.
* **Decision:** Place a lightweight Cloudflare Worker in front of Modal's webhook endpoint. The Worker verifies Discord's `X-Signature-Ed25519` header using WebCrypto, immediately returns a deferred ACK (`type: 5` for slash commands, `type: 6` for button clicks) in `<50 ms`, and asynchronously forwards the signed raw body to Modal inside `ctx.waitUntil(...)`. Modal re-verifies the signature, spawns a background worker, and scales down after `10s`.
* **Consequences:**
  * **Pros:** Zero Discord interaction timeouts even when Modal is scaled to zero; near-\$0 idle webhook CPU cost (`scaledown_window=10`).
  * **Cons:** Requires keeping `DISCORD_PUBLIC_KEY` synchronized across Cloudflare Worker and Modal secrets; `ctx.waitUntil` is bounded (~30s), mitigated by keeping Modal's ASGI receiver ultra-thin with lazy imports.

---

## ADR-06: SQLite `DELETE` Journal Mode on Network-Mounted Serverless Volumes

* **Context:** Serverless functions on Modal mount a shared network volume (`job-radar-vol`) across short-lived containers (`run_sourcing`, `run_prerank`, `run_daily_batch`, `handle_button_action`, `handle_slash_command`).
* **Decision:** Configure every SQLite connection with `PRAGMA journal_mode=DELETE;` and explicitly call `job_volume.reload()` before reads and `job_volume.commit()` after transaction commits, rather than using `WAL` mode.
* **Consequences:**
  * **Pros:** Avoids `.db-wal` / `.db-shm` sidecar desynchronization across container boundaries on network-mounted filesystems.
  * **Cons:** Sequential writer discipline is required across scheduled crons (enforced via staggered UTC cron windows).
