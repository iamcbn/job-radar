# Autonomous Cloud Stack Deployment Guide

Duplicate the full 24/7 serverless setup: **Modal scheduled crons**, **scale-to-zero vLLM on NVIDIA L4**, **Discord digest cards & slash commands (`/ask`, `/jobs`, `/stats`, `/profile`)**, **Cloudflare Worker Ed25519 edge proxy**, **Outreach CRM reminders**, and **Sunday Growth sprints**—plus an optional remote **Streamable HTTP MCP endpoint**.

---

## 1. Easiest Setup: 1 Prompt (AI-Automated)

Open **Antigravity**, **Claude Code**, **Cursor**, or **Codex**, click the copy icon below, and paste:

```text
Clone https://github.com/iamcbn/job-radar (or use the current folder if already cloned), read SETUP_AGENT.md, and set up Job Radar on 24/7 Cloud Autopilot (Mode 2) for me. Set up my local profile first, then deploy Modal + Discord + Cloudflare and only pause when I need to log in or paste a token.
```

The AI will configure your profile, guide you through creating the Discord bot, write tokens into gitignored `.env`, sync Modal secrets via `python -m scripts.bootstrap configure-secrets --apply` (never echoing secret values), deploy vLLM + Modal crons, and deploy the Cloudflare Worker edge proxy.

---

## 2. Manual / Advanced Reference

<details>
<summary><strong>Step-by-step manual Modal + Discord + Cloudflare commands</strong></summary>

### Prerequisites
1. **Modal CLI:** `pip install -e ".[cloud]"` and `modal setup`.
2. **Discord Application & Bot** ([Discord Developer Portal](https://discord.com/developers/applications)):
   - Copy **Application ID**, **Public Key** (Ed25519), and **Bot Token**.
   - Enable **Message Content Intent** under **Bot** if using `!profile` chat uploads.
   - Create 5 private channels (`#alerts`, `#daily-digest`, `#outreach`, `#growth`, `#chat`) and copy their IDs.
3. **Cloudflare account & Node.js (>= 20)** for `infra/discord-proxy/`.

### Configure `.env` & Push Secrets to Modal
```bash
python -m scripts.bootstrap init
# Populate Section B variables in .env, then sync securely to Modal:
python -m scripts.bootstrap configure-secrets --dry-run
python -m scripts.bootstrap configure-secrets --apply
```

### Deploy Private vLLM Server (`services/private_llm/app.py`)
```bash
modal run services/private_llm/app.py::download_weights
modal deploy services/private_llm/app.py
# Add PRIVATE_LLM_URL=<deployed-url> to .env, then re-run:
python -m scripts.bootstrap configure-secrets --apply
```

### Upload Profile & Deploy Job Radar (`services/job_agent/app.py`)
```bash
modal volume put job-radar-vol config/profile.json /profile.json
modal deploy services/job_agent/app.py
modal run services/job_agent/app.py::register_commands
modal run services/job_agent/app.py::ping_discord
```

### Deploy Cloudflare Worker Proxy (`infra/discord-proxy/`)
```bash
cd infra/discord-proxy
node --test index.test.mjs
npx wrangler deploy
npx wrangler secret put DISCORD_PUBLIC_KEY
npx wrangler secret put MODAL_WEBHOOK_URL
```

Paste the deployed Worker URL into **Discord Developer Portal -> General Information -> Interactions Endpoint URL**.

</details>
