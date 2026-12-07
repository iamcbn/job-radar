from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.bootstrap import (
    cmd_check,
    cmd_configure_secrets,
    cmd_deploy_cloud,
    cmd_init,
    cmd_install_mcp,
)


def test_bootstrap_init_check_and_dry_run_deploy(tmp_path: Path):
    res_init = cmd_init(tmp_path)
    assert res_init["ok"] is True
    assert (tmp_path / "config" / "profile.json").is_file()
    assert (tmp_path / "config" / "watchlist.json").is_file()
    assert (tmp_path / "config" / "sources.json").is_file()
    assert (tmp_path / "config" / "path_c_programs.json").is_file()
    assert (tmp_path / ".env").is_file()
    assert (tmp_path / "data" / "job_agent.db").is_file()
    assert (tmp_path / "data" / "cv_exports").is_dir()
    assert "mcpServers" in res_init["mcp_client_config"]

    # Second init without overwrite skips existing files cleanly
    (tmp_path / "config" / "profile.json").write_text(
        '{"custom": true, "claims": [{"id": "c1", "category": "exp", "text": "x"}], "positioning_tiers": [{"tier": 1, "name": "T", "target_roles": ["DS"]}]}',
        encoding="utf-8",
    )
    res_again = cmd_init(tmp_path, overwrite=False)
    assert "config/profile.json" in res_again["skipped_existing"]
    assert json.loads((tmp_path / "config" / "profile.json").read_text(encoding="utf-8"))["custom"] is True

    check = cmd_check(tmp_path)
    assert check["ok"] is True
    assert check["local_mcp_ready"] is True
    assert check["cloud_stack_ready"] is False  # .env cloud secrets are blank in template

    dry = cmd_deploy_cloud(tmp_path, apply=False)
    assert dry["ok"] is True
    assert dry["mode"] == "dry_run"
    assert len(dry["steps"]) == 5


def test_bootstrap_install_mcp_merges_and_backs_up(tmp_path: Path):
    cfg_file = tmp_path / "client_mcp.json"
    cfg_file.write_text(
        json.dumps({"mcpServers": {"existing-server": {"command": "node", "args": ["srv.js"]}}}, indent=2),
        encoding="utf-8",
    )

    dry = cmd_install_mcp(tmp_path, config_path=cfg_file, dry_run=True)
    assert dry["ok"] is True
    assert dry["dry_run"] is True
    assert not (tmp_path / "client_mcp.json.bak").exists()
    assert "job-radar" not in json.loads(cfg_file.read_text(encoding="utf-8"))["mcpServers"]

    res = cmd_install_mcp(tmp_path, config_path=cfg_file, dry_run=False)
    assert res["ok"] is True
    assert (tmp_path / "client_mcp.json.bak").is_file()
    updated = json.loads(cfg_file.read_text(encoding="utf-8"))
    assert "existing-server" in updated["mcpServers"]
    assert "job-radar" in updated["mcpServers"]
    assert updated["mcpServers"]["job-radar"]["args"] == [
        "-m",
        "services.job_agent.mcp_server",
        "--transport",
        "stdio",
    ]


def test_bootstrap_configure_secrets_never_leaks_values(tmp_path: Path):
    env_file = tmp_path / ".env"
    secret_bot_tok = "SUPER_SECRET_BOT_TOKEN_XYZ"
    secret_llm_key = "SUPER_SECRET_LLM_KEY_ABC"
    secret_salary = "987654"
    env_file.write_text(
        "\n".join(
            [
                f"PRIVATE_LLM_API_KEY={secret_llm_key}",
                f"DISCORD_BOT_TOKEN={secret_bot_tok}",
                "DISCORD_APPLICATION_ID=123456",
                f"CURRENT_BASE_ANNUAL={secret_salary}",
                "CURRENT_COMP_CURRENCY=USD",
            ]
        ),
        encoding="utf-8",
    )

    res = cmd_configure_secrets(tmp_path, env_file=env_file, apply=False)
    serialized = json.dumps(res)
    assert res["ok"] is True
    assert res["mode"] == "dry_run"
    bundle_map = {b["secret"]: b["keys"] for b in res["bundles"]}
    assert bundle_map["private-llm-secret"] == ["PRIVATE_LLM_API_KEY"]
    assert set(bundle_map["discord-secrets"]) == {"DISCORD_BOT_TOKEN", "DISCORD_APPLICATION_ID"}
    assert set(bundle_map["comp-baseline-secrets"]) == {"CURRENT_COMP_CURRENCY", "CURRENT_BASE_ANNUAL"}

    for forbidden in (secret_bot_tok, secret_llm_key, secret_salary, "123456"):
        assert forbidden not in serialized
