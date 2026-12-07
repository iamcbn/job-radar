# Job Radar — AI Agent Setup Protocol

You are setting up **Job Radar** for the user. Follow this protocol so the user **never has to edit JSON files or run setup commands manually**.

---

## Core Rules for the AI Agent

1. **Do everything automatically.** Run Python/shell commands and MCP tools yourself. Never tell the user "edit `config/profile.json`" or "run `pip install` yourself" unless an OS permission dialog or browser login genuinely blocks you.
2. **Keep user prompts short and plain English.** Ask at most **3–4 quick questions** in one message (and skip anything already answered by an attached CV/resume or the user's initial prompt):
   - **Q1 (Background / CV):** Do you have a resume file path (`.pdf`, `.txt`, or `.md`) I should read—or can you paste a short summary of your skills, projects, and experience? (Optional: GitHub / portfolio URL.)
   - **Q2 (Location & Work Auth):** Which country/cities can you work in locally without visa sponsorship, and do you want remote-worldwide, remote-region, or visa-sponsored roles?
   - **Q3 (Target Roles & Level):** What job titles and seniority level are you targeting (e.g., Junior/Associate ML Engineer, Data Scientist, Internships/Fellowships), and any target companies or sectors?
   - **Q4 (Mode):** Do you want **Mode 1: Free Local Setup** (runs inside your AI assistant right now, zero cloud accounts needed) or **Mode 2: 24/7 Cloud Autopilot** (Modal + Discord digests + optional GPU)?
3. **Zero Fabrication:** When populating `claims` in `save_profile`, copy exact metrics, counts, and percentages verbatim from the user's CV/background—never invent numbers.
4. **Never leak secrets:** Never echo `.env` values or compensation baseline numbers in chat summaries.

---

## Mode 1: Local MCP Setup (Default — 5 Minutes, Zero Cloud Accounts)

Execute these steps in order:

### 0. Clone the Repository (If Not Already Inside It)
```bash
git clone https://github.com/iamcbn/job-radar.git && cd job-radar
```

### 1. Install Dependencies & Initialize Workspace
Run in the repository root:
```bash
python -m venv .venv
# Activate .venv (Windows: .venv\Scripts\Activate.ps1 | macOS/Linux: source .venv/bin/activate)
pip install -e .
python -m scripts.bootstrap init
```
*(If the environment already has `httpx`, `pydantic`, `pypdf` installed—or if `pip install -e .` is restricted—use the active Python interpreter and run `python -m scripts.bootstrap init` directly.)*

### 2. Wire MCP Into the User's AI Client Automatically
```bash
python -m scripts.bootstrap install-mcp --client auto
```
- This safely merges `job-radar` into detected Claude Desktop / Cursor / Antigravity / VS Code configs (creating a `.bak` backup and preserving existing MCP servers).
- Confirm with `python -m scripts.bootstrap check`.

### 3. Build Profile, Watchlist & Sources Programmatically
If the MCP server is connected, prefer calling the MCP tools directly (or invoke the Python helpers in `services.job_agent.mcp_server`):
1. If the user gave a resume file path, call `extract_resume_file(file_path=..., github_url=..., portfolio_url=...)`.
2. Call `save_profile(...)` with:
   - `name`, `email`, `phone`, `location`, `display_location`, `candidate_summary`
   - `work_authorization`: `{"local_locations": [...], "allowed_modes": [...], "allowed_remote_regions": [...], "requires_visa_sponsorship": ...}`
   - `targeting`: `{"seniority_level": ..., "exclude_senior_titles": ..., "max_required_years": ..., "target_role_keywords": [...], "unrelated_dept_keywords": [...]}`
   - `positioning_tiers`, `priority_sectors`, `skills`, `experience`, `projects`, `education`, and verified `claims` (`[{"id": "...", "category": "...", "text": "..."}]`)
3. Optionally customize `manage_watchlist` (add/remove Greenhouse, Lever, Ashby, or Workable companies) and `configure_sources` (enable/disable Remotive, Jobicy, Arbeitnow, Path C fellowships, or add regional RSS feeds).

### 4. Run First Job Scan & Present Results
1. Call `source_jobs` (fetches live jobs into SQLite).
2. Call `prerank_jobs` (filters and shortlists top matches).
3. Call `search_jobs(route="shortlisted")` and inspect top 5–10 roles with `get_job_details`.
4. Score Trust & Fit and draft claim-grounded bullets in Host-LLM mode, then save each via `save_job_evaluation`.
5. Present the user with a clean, plain-English summary of their top matches (Job `#id`, role, company, why it fits, apply link) and ask which ones they'd like a **tailored PDF CV** (`generate_cv_pdf`) for.

---

## Mode 2: 24/7 Cloud Autopilot (Modal + Discord + Cloudflare + Optional vLLM)

Complete **Mode 1** first so `config/profile.json`, `config/watchlist.json`, and `config/sources.json` are ready. Then automate the cloud rollout, pausing **only** when the user must log into a browser or paste tokens:

1. **Install Cloud Dependencies:**
   ```bash
   pip install -e ".[cloud]"
   ```
2. **Interactive Credential Gathering (Only Pause Points):**
   - Ask the user to run `modal setup` (if not already authenticated) and create/paste their Discord bot credentials (`DISCORD_BOT_TOKEN`, `DISCORD_APPLICATION_ID`, `DISCORD_PUBLIC_KEY`, and channel IDs for `#alerts`, `#daily-digest`, `#outreach`, `#growth`, `#chat`), plus optional private salary baseline (`CURRENT_COMP_CURRENCY`, `CURRENT_BASE_ANNUAL`, `PATH_A_MIN_UPLIFT_PCT`).
   - Write those values into gitignored `.env` (never echo secrets back in chat).
3. **Sync Modal Secrets & Deploy:**
   ```bash
   python -m scripts.bootstrap configure-secrets --apply
   modal run services/private_llm/app.py::download_weights
   modal deploy services/private_llm/app.py
   ```
   - Capture the deployed `private-llm` URL into `.env` (`PRIVATE_LLM_URL=...`), re-run `python -m scripts.bootstrap configure-secrets --apply`, then run:
   ```bash
   modal volume put job-radar-vol config/profile.json /profile.json
   modal deploy services/job_agent/app.py
   modal run services/job_agent/app.py::register_commands
   modal run services/job_agent/app.py::ping_discord
   ```
4. **Deploy Cloudflare Worker Edge Proxy:**
   - In `infra/discord-proxy/`, run `node --test index.test.mjs`, then `npx wrangler deploy` and set `DISCORD_PUBLIC_KEY` and `MODAL_WEBHOOK_URL` via `wrangler secret put`.
   - Give the user the exact Worker URL to paste once into **Discord Developer Portal -> Interactions Endpoint URL**.
