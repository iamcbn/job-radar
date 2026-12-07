# MCP Server Setup Guide (1-Prompt & Reference)

Run Job Radar directly inside **Antigravity**, **Claude Code**, **Claude Desktop**, **Cursor**, or **Codex**—**100% locally over `stdio`** (no GPU, no Modal, no Discord required) or **remotely over Streamable HTTP**.

---

## 1. Easiest Setup: 1 Prompt (No Manual Config)

Open **Antigravity**, **Claude Code**, **Cursor**, or **Codex**, click the copy icon below, and paste:

```text
Clone https://github.com/iamcbn/job-radar (or use the current folder if already cloned), read SETUP_AGENT.md, and set up Job Radar in Mode 1 (Local) for me automatically. Here is my resume file: <path/to/your_resume.pdf> (or ask me 3 quick questions about my background). Handle the installation, MCP wiring, profile setup, and first job scan automatically, then show me my best matches.
```

Behind the scenes, the AI runs:
1. `pip install -e .` and `python -m scripts.bootstrap init`
2. `python -m scripts.bootstrap install-mcp --client auto` (safely merges `job-radar` into Claude Desktop / Cursor / Antigravity / VS Code without touching existing MCP servers, creating a `.bak` backup)
3. `extract_resume_file` + `save_profile` + `manage_watchlist` + `configure_sources` (zero JSON hand-editing)
4. `source_jobs` -> `prerank_jobs` -> `save_job_evaluation` -> shows top matches and generates tailored PDF CVs on demand.

---

## 2. Built-in MCP Slash Prompts (4)

Once `job-radar` is connected to your MCP client, these 4 prompts are advertised natively via `prompts/list`:

| Prompt | Arguments | What It Runs |
| --- | --- | --- |
| `onboard_me` | `resume_path` (optional) | Guides onboarding, extracts CV, saves profile, runs first scan |
| `daily_job_hunt` | `max_jobs` (optional, default `15`) | Polls boards, pre-ranks, evaluates shortlisted roles, shows best matches |
| `tailor_and_apply` | `job_id` (required) | Verifies claim grounding, renders tailored ATS PDF CV, marks approved, prints outreach draft |
| `setup_cloud_autopilot` | — | Walks through 24/7 Modal + Discord + Cloudflare deployment |

---

## 3. Two Evaluation Modes

### A. Host-LLM Mode (Default — Zero Extra GPU/API Cost)
Your MCP client (Claude, Cursor, Antigravity) acts as the reasoning model while Python enforces deterministic rules, FX compensation routing, and the Claim-Grounding Gate:
- `source_jobs` -> `prerank_jobs` -> `search_jobs(route="shortlisted")` -> `get_job_details` -> `save_job_evaluation` -> `generate_cv_pdf`.

### B. External / Self-Hosted LLM Mode
If you configure `PRIVATE_LLM_URL` (e.g., local Ollama `http://localhost:11434/v1`, OpenRouter, OpenAI, or Modal vLLM) in `.env`, call `evaluate_shortlist(max_jobs=20, max_tailor=8)` to batch-score and tailor automatically.

---

## 4. MCP Tools & Resources Reference

### Tools (17)

| Tool | Purpose |
| --- | --- |
| `init_workspace` | Create working config files from templates, init SQLite DB, and create `cv_exports/` |
| `extract_resume_file` | Read local `.pdf`/`.txt`/`.md` resume and optional public GitHub/portfolio URLs |
| `save_profile` | Save/update structured `profile.json` with immutable `profile_versions/` backup |
| `manage_watchlist` | `list`, `add`, `remove`, or `replace` Greenhouse/Lever/Ashby/Workable watchlist companies |
| `configure_sources` | Toggle Remotive/Jobicy/Arbeitnow/Path C or add/remove custom RSS feeds |
| `source_jobs` | Poll watchlist ATS APIs, remote boards, RSS feeds, and Path C fellowships |
| `prerank_jobs` | Run Stage 2 deterministic rules and MiniLM / TF-IDF pre-ranking |
| `search_jobs` | Search SQLite by keyword and/or route (`shortlisted`, `unscored`, `eligible`, `unapplied`, `applied`, `Apply (Path A)`, etc.) |
| `get_job_details` | Fetch full job description, snapshot repost history, evaluation, draft, and triage status |
| `get_stats` | Return SQLite funnel counts, route breakdown, local counts, and top missing skills |
| `evaluate_shortlist` | Batch-run Stage 5 Trust/Fit/FX/Tailor pipeline via `PRIVATE_LLM_URL` / `OPENAI_BASE_URL` |
| `save_job_evaluation` | Save Host-LLM Trust/Fit/draft while enforcing deterministic FX routing & Claim-Grounding Gate |
| `verify_grounding` | Run deterministic Claim-Grounding Gate check on bullets & outreach text |
| `generate_cv_pdf` | Render tailored single-column PDF 1.4 resume to `data/cv_exports/` |
| `export_jobs_pdf` | Export filtered job list into a multi-page PDF |
| `update_application_status` | Triage or update CRM (`approve`, `skip`, `flag_fake`, `outreach_sent`, `outreach_replied`) |
| `check_outreach_reminders` | Check (and optionally mark) Day 5 follow-up and Day 12 closing reminders |

### Resources (4)

| URI | Description |
| --- | --- |
| `job-radar://stats` | Live JSON overview of pipeline counts & missing skills |
| `job-radar://profile` | Active candidate `profile.json` |
| `job-radar://watchlist` | Active company ATS watchlist |
| `job-radar://sources` | Active board, RSS, and Path C source configuration |

---

## 5. Manual / Advanced Reference

<details>
<summary><strong>Manual CLI & Remote Streamable HTTP Setup</strong></summary>

```bash
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1 | macOS/Linux: source .venv/bin/activate
pip install -e ".[http]"
python -m scripts.bootstrap init
python -m scripts.bootstrap install-mcp --client auto
python -m scripts.bootstrap check
```

For remote Streamable HTTP MCP:
```bash
python -m services.job_agent.mcp_server --transport http --host 127.0.0.1 --port 8765
```
Set `MCP_API_KEY` in `.env` to enforce `Authorization: Bearer <MCP_API_KEY>` on `POST /mcp`. On Modal, `services/job_agent/app.py` exports `mcp_endpoint()`. See [config/mcp-client-examples/](../config/mcp-client-examples/remote_http_mcp.json).

</details>
