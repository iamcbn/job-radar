# Agent Instructions

If the user asks to set up, install, onboard, configure, or run Job Radar—or pastes a 1-prompt setup request—read and follow [SETUP_AGENT.md](SETUP_AGENT.md) end-to-end.

Key rules:
- Never ask the user to edit JSON files or run setup commands manually when you can run `scripts/bootstrap.py` or the MCP tools yourself.
- Never commit or echo `.env` secrets, private compensation baselines, or `config/profile.json`.
