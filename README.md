# Job Radar

![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![MCP Server](https://img.shields.io/badge/MCP-Stdio%20%26%20Streamable%20HTTP-0EA5E9)
![Modal Serverless L4](https://img.shields.io/badge/GPU-Modal%20Serverless%20L4-00C853)
![vLLM Qwen2.5-14B-AWQ](https://img.shields.io/badge/LLM-vLLM%20%C2%B7%20Qwen2.5--14B--AWQ-6C5CE7)
![Cloudflare Workers](https://img.shields.io/badge/Edge-Cloudflare%20Workers%20Ed25519-F38020?logo=cloudflare&logoColor=white)
![Pydantic v2](https://img.shields.io/badge/Schemas-Pydantic%20v2%20Strict-E92063)

An AI job-hunting assistant that finds real roles for you, filters out scams and fake/reposted listings, writes honest tailored CV PDFs (without ever making up numbers), and reminds you when to follow up.

Works **free inside Antigravity, Claude, Cursor, or Codex**, or as a **24/7 Discord autopilot** running on scale-to-zero serverless GPUs.

![30-Second Walkthrough](assets/demo.gif)

---

## What It Does For You

- **Finds real openings:** across company career pages, remote boards, fellowships, custom job feeds and flags stale/reposted "ghost" listings.
- **Blocks scams automatically:** (upfront fees, WhatsApp/Telegram-only interviews, free-webmail recruiters).
- **Never invents resume metrics:** every tailored CV bullet is checked against your real experience before a clean PDF is generated.
- **Keeps your data private:** your resume stays local (or on your own private cloud) and your salary floor and other sensitive data never saved to logs or messages.
- **Tracks outreach follow-ups:** so you get a gentle nudge on Day 5 and Day 12 if you haven't heard back.

---

## Get Started in 1 Prompt (No Coding Required)

Open **Antigravity**, **Claude Code**, **Cursor**, **Windsurf**, or **Codex**, click the copy icon on one prompt below, and paste it in (no manual cloning or setup needed). The AI clones this repo, reads [SETUP_AGENT.md](SETUP_AGENT.md), installs everything, connects MCP, parses your resume, and shows your first matches.

### Free Local Mode (Recommended)
```text
Clone https://github.com/iamcbn/job-radar (or use the current folder if already cloned), read SETUP_AGENT.md, and set up Job Radar in Mode 1 (Local) for me automatically. Here is my resume file: <path/to/your_resume.pdf> (or ask me 3 quick questions about my background). Handle the installation, MCP wiring, profile setup, and first job scan automatically, then show me my best matches.
```

### 24/7 Autopilot with Daily Discord Digests
```text
Clone https://github.com/iamcbn/job-radar (or use the current folder if already cloned), read SETUP_AGENT.md, and set up Job Radar on 24/7 Cloud Autopilot (Mode 2) for me. Set up my local profile first, then deploy Modal + Discord + Cloudflare and only pause when I need to log in or paste a token.
```

### Everyday Prompts
- *"Find my best new jobs today and tell me which ones are worth applying to."* *(MCP prompt: `daily_job_hunt`)*
- *"Generate a tailored CV PDF and outreach message for Job #12."* *(MCP prompt: `tailor_and_apply`)*
- *"Who do I need to follow up with today?"*

---

## Try the Interactive Demo (No Install)

Open [index.html](index.html) in your browser to test the job cards, try breaking the anti-hallucination CV checker, and play with the GPU cost calculator. *(Full HD video: [assets/demo.mp4](assets/demo.mp4) · Poster: [assets/demo-poster.png](assets/demo-poster.png) · CLI transcript: [docs/sample-run.md](docs/sample-run.md))*

---

## For Engineers & Technical Reviewers

All system architecture, benchmarks, and security details live in `docs/`:

- **AI Setup Protocol:** [SETUP_AGENT.md](SETUP_AGENT.md)
- **System Architecture & Pipeline:** [docs/architecture.md](docs/architecture.md)
- **Live Benchmark Scorecard (100% scam recall, 0% CV fabrications):** [docs/eval-scorecard.md](docs/eval-scorecard.md) · [benchmarks/eval_summary.json](benchmarks/eval_summary.json)
- **Architecture Decision Records (ADRs):** [docs/design-decisions.md](docs/design-decisions.md)
- **MCP Tool & Prompt Reference (17 tools, 4 resources, 4 prompts):** [docs/mcp-setup.md](docs/mcp-setup.md)
- **Manual Cloud Deployment Reference:** [docs/cloud-deploy.md](docs/cloud-deploy.md)
