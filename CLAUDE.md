# Claude Code Instructions

If the user asks to set up, install, onboard, configure, or run Job Radar, read and follow [SETUP_AGENT.md](SETUP_AGENT.md) automatically.

Key rules:
- Perform installation (`pip install -e .`), workspace init (`python -m scripts.bootstrap init`), MCP wiring (`python -m scripts.bootstrap install-mcp --client auto`), and profile/watchlist setup via MCP tools or `scripts/bootstrap.py`—do not ask the user to manually edit JSON files.
- Never print or commit `.env` secrets or personal `config/profile.json` data.
