from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from services.job_agent.db import init_db

_TEMPLATE_ROOT = Path(__file__).resolve().parents[1]

_CONFIG_COPIES = (
    ("config/profile.example.json", "config/profile.json"),
    ("config/watchlist.example.json", "config/watchlist.json"),
    ("config/sources.example.json", "config/sources.json"),
    ("config/path_c_programs.example.json", "config/path_c_programs.json"),
    (".env.example", ".env"),
)

_CLOUD_REQUIRED_ENV = (
    "DISCORD_BOT_TOKEN",
    "DISCORD_APPLICATION_ID",
    "DISCORD_PUBLIC_KEY",
    "DISCORD_ALERTS_CHANNEL_ID",
    "DISCORD_DIGEST_CHANNEL_ID",
    "DISCORD_OUTREACH_CHANNEL_ID",
    "DISCORD_GROWTH_CHANNEL_ID",
    "PRIVATE_LLM_API_KEY",
)


def _parse_env_file(env_path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not env_path.is_file():
        return values
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        values[key.strip()] = val.strip().strip('"').strip("'")
    return values


def build_mcp_client_snippet(target_dir: Path, python_exe: str | None = None) -> dict[str, Any]:
    """Generate ready-to-paste mcpServers JSON using resolved workspace paths."""
    resolved = target_dir.resolve()
    py = python_exe or sys.executable
    return {
        "mcpServers": {
            "job-radar": {
                "command": py,
                "args": ["-m", "services.job_agent.mcp_server", "--transport", "stdio"],
                "cwd": str(resolved),
                "env": {
                    "PYTHONPATH": str(resolved),
                    "JOB_AGENT_DB_PATH": str(resolved / "data" / "job_agent.db"),
                    "JOB_AGENT_PROFILE_PATH": str(resolved / "config" / "profile.json"),
                    "JOB_AGENT_WATCHLIST_PATH": str(resolved / "config" / "watchlist.json"),
                    "JOB_AGENT_SOURCES_PATH": str(resolved / "config" / "sources.json"),
                    "JOB_AGENT_PATH_C_PATH": str(resolved / "config" / "path_c_programs.json"),
                    "JOB_AGENT_CV_DIR": str(resolved / "data" / "cv_exports"),
                },
            }
        }
    }


def cmd_init(target_dir: Path, *, overwrite: bool = False) -> dict[str, Any]:
    """Initialize config templates, .env, SQLite DB, CV directory, and MCP snippet."""
    root = target_dir.resolve()
    created: list[str] = []
    skipped: list[str] = []

    for src_rel, dst_rel in _CONFIG_COPIES:
        src = root / src_rel
        if not src.is_file():
            src = _TEMPLATE_ROOT / src_rel
        dst = root / dst_rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists() and not overwrite:
            skipped.append(dst_rel)
            continue
        if src.is_file():
            shutil.copy2(src, dst)
            created.append(dst_rel)

    data_dir = root / "data"
    cv_dir = data_dir / "cv_exports"
    data_dir.mkdir(parents=True, exist_ok=True)
    cv_dir.mkdir(parents=True, exist_ok=True)
    db_path = data_dir / "job_agent.db"
    init_db(str(db_path))

    snippet = build_mcp_client_snippet(root)
    return {
        "ok": True,
        "workspace": str(root),
        "db_path": str(db_path),
        "cv_dir": str(cv_dir),
        "created": created,
        "skipped_existing": skipped,
        "mcp_client_config": snippet,
    }


def _validate_json_file(path: Path, expected_type: type) -> list[str]:
    errors: list[str] = []
    if not path.is_file():
        return [f"Missing {path.name}"]
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(parsed, expected_type):
            errors.append(f"{path.name} must be a JSON {expected_type.__name__}")
    except Exception as exc:
        errors.append(f"Invalid JSON in {path.name}: {exc}")
    return errors


def cmd_check(target_dir: Path) -> dict[str, Any]:
    """Validate config files, .env readiness, and local/cloud CLI dependencies."""
    root = target_dir.resolve()
    errors: list[str] = []

    for rel, expected_t in (
        ("config/profile.json", dict),
        ("config/watchlist.json", list),
        ("config/sources.json", dict),
        ("config/path_c_programs.json", list),
    ):
        target = root / rel
        if not target.is_file():
            ex = root / rel.replace(".json", ".example.json")
            if ex.is_file():
                errors.append(f"Working file {rel} not created yet (template {ex.name} present; run `init`)")
            else:
                errors.append(f"Missing {rel}")
            continue
        errors.extend(_validate_json_file(target, expected_t))

    profile_path = root / "config" / "profile.json"
    if profile_path.is_file():
        try:
            prof = json.loads(profile_path.read_text(encoding="utf-8"))
            if not prof.get("claims"):
                errors.append("config/profile.json has no 'claims' entries for Claim-Grounding Gate")
            if not prof.get("positioning_tiers"):
                errors.append("config/profile.json has no 'positioning_tiers'")
        except Exception:
            pass

    env_vals = _parse_env_file(root / ".env")
    missing_cloud = [k for k in _CLOUD_REQUIRED_ENV if not env_vals.get(k)]
    tools = {
        "python": shutil.which("python") or sys.executable,
        "modal": shutil.which("modal"),
        "node": shutil.which("node"),
        "wrangler": shutil.which("wrangler"),
    }

    local_ready = len([e for e in errors if not e.startswith("Working file")]) == 0 and profile_path.is_file()
    cloud_ready = local_ready and len(missing_cloud) == 0 and bool(tools["modal"])

    return {
        "ok": len(errors) == 0,
        "local_mcp_ready": local_ready,
        "cloud_stack_ready": cloud_ready,
        "errors": errors,
        "missing_cloud_env": missing_cloud,
        "tools": tools,
    }


def _cloud_deploy_plan(root: Path) -> list[dict[str, Any]]:
    """Return ordered Modal + Cloudflare deploy steps without reading or printing secret values."""
    return [
        {
            "step": 1,
            "name": "Create Modal Secrets (populate values from your .env)",
            "commands": [
                ["modal", "secret", "create", "private-llm-secret", "PRIVATE_LLM_API_KEY=<value>"],
                ["modal", "secret", "create", "discord-secrets", "DISCORD_BOT_TOKEN=<value>", "DISCORD_APPLICATION_ID=<value>", "DISCORD_PUBLIC_KEY=<value>", "DISCORD_ALERTS_CHANNEL_ID=<value>", "DISCORD_DIGEST_CHANNEL_ID=<value>", "DISCORD_OUTREACH_CHANNEL_ID=<value>", "DISCORD_GROWTH_CHANNEL_ID=<value>", "DISCORD_CHAT_CHANNEL_ID=<value>"],
                ["modal", "secret", "create", "comp-baseline-secrets", "CURRENT_COMP_CURRENCY=USD", "CURRENT_BASE_ANNUAL=<value>", "CURRENT_BONUS_ANNUAL=0", "CURRENT_BENEFITS_ANNUAL=0", "PATH_A_MIN_UPLIFT_PCT=20"],
                ["modal", "secret", "create", "mcp-secrets", "MCP_API_KEY=<value>"],
            ],
            "note": "Create secrets once via Modal CLI or dashboard; never commit secret values.",
        },
        {
            "step": 2,
            "name": "Download vLLM weights & deploy private-llm on Modal L4",
            "commands": [
                ["modal", "run", "services/private_llm/app.py::download_weights"],
                ["modal", "deploy", "services/private_llm/app.py"],
            ],
            "note": "Copy the deployed serve URL into Modal secret `private-llm-url` as PRIVATE_LLM_URL=<url>.",
        },
        {
            "step": 3,
            "name": "Create private-llm-url secret & upload profile.json to job-radar-vol",
            "commands": [
                ["modal", "secret", "create", "private-llm-url", "PRIVATE_LLM_URL=<deployed-serve-url>"],
                ["modal", "volume", "put", "job-radar-vol", str(root / "config" / "profile.json"), "/profile.json"],
            ],
        },
        {
            "step": 4,
            "name": "Deploy job-radar crons, webhook & remote MCP endpoint, then register Discord commands",
            "commands": [
                ["modal", "deploy", "services/job_agent/app.py"],
                ["modal", "run", "services/job_agent/app.py::register_commands"],
                ["modal", "run", "services/job_agent/app.py::ping_discord"],
            ],
        },
        {
            "step": 5,
            "name": "Deploy Cloudflare Worker Ed25519 Discord proxy",
            "commands": [
                ["npx", "wrangler", "deploy"],
                ["npx", "wrangler", "secret", "put", "DISCORD_PUBLIC_KEY"],
                ["npx", "wrangler", "secret", "put", "MODAL_WEBHOOK_URL"],
            ],
            "cwd": str(root / "infra" / "discord-proxy"),
            "note": "Set the Worker URL as Discord Interactions Endpoint URL in the Discord Developer Portal.",
        },
    ]


def cmd_deploy_cloud(target_dir: Path, *, apply: bool = False) -> dict[str, Any]:
    """Print (dry-run) or execute the Modal + Cloudflare deployment sequence."""
    root = target_dir.resolve()
    check = cmd_check(root)
    plan = _cloud_deploy_plan(root)

    if not apply:
        return {
            "ok": True,
            "mode": "dry_run",
            "preflight": check,
            "steps": plan,
        }

    if not check["cloud_stack_ready"]:
        return {
            "ok": False,
            "mode": "apply",
            "error": "Preflight failed; fix missing config/env/CLIs before --apply.",
            "preflight": check,
        }

    executed: list[str] = []
    # Execute safe, secret-free deploy commands (secrets must already exist in Modal/Wrangler).
    apply_cmds = [
        (["modal", "run", "services/private_llm/app.py::download_weights"], root),
        (["modal", "deploy", "services/private_llm/app.py"], root),
        (["modal", "volume", "put", "job-radar-vol", str(root / "config" / "profile.json"), "/profile.json"], root),
        (["modal", "deploy", "services/job_agent/app.py"], root),
        (["modal", "run", "services/job_agent/app.py::register_commands"], root),
    ]
    for cmd, cwd in apply_cmds:
        subprocess.run(cmd, cwd=str(cwd), check=True)
        executed.append(" ".join(cmd))

    return {
        "ok": True,
        "mode": "apply",
        "executed": executed,
        "remaining_manual": "Ensure Modal secrets & Cloudflare Worker secrets (DISCORD_PUBLIC_KEY, MODAL_WEBHOOK_URL) are set and run `npx wrangler deploy` in infra/discord-proxy/.",
    }


def _detect_client_config_paths(target_dir: Path) -> dict[str, Path]:
    """Return standard per-OS MCP client config paths."""
    home = Path.home()
    if sys.platform == "win32":
        appdata = Path(os.environ.get("APPDATA") or (home / "AppData" / "Roaming"))
        claude_path = appdata / "Claude" / "claude_desktop_config.json"
    elif sys.platform == "darwin":
        claude_path = home / "Library" / "Application Support" / "Claude" / "claude_desktop_config.json"
    else:
        claude_path = home / ".config" / "Claude" / "claude_desktop_config.json"

    return {
        "claude": claude_path,
        "cursor": home / ".cursor" / "mcp.json",
        "antigravity": home / ".gemini" / "antigravity" / "mcp_config.json",
        "vscode": target_dir.resolve() / ".vscode" / "mcp.json",
    }


def cmd_install_mcp(
    target_dir: Path,
    *,
    client: str = "auto",
    config_path: Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Safely merge job-radar into Claude/Cursor/Antigravity/VS Code MCP config without overwriting other servers."""
    root = target_dir.resolve()
    snippet = build_mcp_client_snippet(root)
    server_entry = snippet["mcpServers"]["job-radar"]
    detected = _detect_client_config_paths(root)

    targets: list[tuple[str, Path]] = []
    if config_path is not None:
        targets.append(("custom", config_path.expanduser().resolve()))
    elif client == "auto":
        existing = [(name, p) for name, p in detected.items() if p.is_file() or p.parent.is_dir()]
        if existing:
            targets.extend(existing)
        else:
            targets.extend([("cursor", detected["cursor"]), ("antigravity", detected["antigravity"])])
    else:
        if client not in detected:
            raise ValueError(f"Unsupported client '{client}'. Choose auto, claude, cursor, antigravity, or vscode.")
        targets.append((client, detected[client]))

    results: list[dict[str, Any]] = []
    for name, path in targets:
        existing_data: dict[str, Any] = {}
        backup_path: str | None = None
        if path.is_file():
            raw = path.read_text(encoding="utf-8").strip()
            existing_data = json.loads(raw) if raw else {}
            if not isinstance(existing_data, dict):
                raise ValueError(f"Expected JSON object in {path}")
        merged = dict(existing_data)
        servers = dict(merged.get("mcpServers") or {})
        servers["job-radar"] = server_entry
        merged["mcpServers"] = servers

        if not dry_run:
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.is_file():
                bak = path.with_suffix(path.suffix + ".bak")
                shutil.copy2(path, bak)
                backup_path = str(bak)
            path.write_text(json.dumps(merged, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        results.append(
            {
                "client": name,
                "config_path": str(path),
                "backup_path": backup_path,
                "written": not dry_run,
                "preserved_servers": [k for k in servers if k != "job-radar"],
            }
        )

    return {
        "ok": True,
        "dry_run": dry_run,
        "targets": results,
        "server_entry": server_entry,
    }


_MODAL_SECRET_BUNDLES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("private-llm-secret", ("PRIVATE_LLM_API_KEY",)),
    ("private-llm-url", ("PRIVATE_LLM_URL",)),
    (
        "discord-secrets",
        (
            "DISCORD_BOT_TOKEN",
            "DISCORD_APPLICATION_ID",
            "DISCORD_PUBLIC_KEY",
            "DISCORD_GUILD_ID",
            "DISCORD_ALERTS_CHANNEL_ID",
            "DISCORD_DIGEST_CHANNEL_ID",
            "DISCORD_OUTREACH_CHANNEL_ID",
            "DISCORD_GROWTH_CHANNEL_ID",
            "DISCORD_CHAT_CHANNEL_ID",
        ),
    ),
    (
        "comp-baseline-secrets",
        (
            "CURRENT_COMP_CURRENCY",
            "CURRENT_BASE_ANNUAL",
            "CURRENT_BONUS_ANNUAL",
            "CURRENT_BENEFITS_ANNUAL",
            "PATH_A_MIN_UPLIFT_PCT",
        ),
    ),
    ("mcp-secrets", ("MCP_API_KEY",)),
)


def cmd_configure_secrets(
    target_dir: Path,
    *,
    env_file: Path | None = None,
    apply: bool = False,
) -> dict[str, Any]:
    """Group non-empty .env keys into Modal secret bundles and optionally push via `modal secret create --force`."""
    root = target_dir.resolve()
    resolved_env = (env_file or (root / ".env")).expanduser().resolve()
    env_vals = _parse_env_file(resolved_env)

    bundles: list[dict[str, Any]] = []
    for bundle_name, key_names in _MODAL_SECRET_BUNDLES:
        present_keys = [k for k in key_names if env_vals.get(k, "").strip()]
        if not present_keys:
            continue
        bundles.append(
            {
                "secret": bundle_name,
                "keys": present_keys,
                "applied": False,
            }
        )

    if apply:
        for bundle in bundles:
            bundle_name = bundle["secret"]
            kv_args = [f"{k}={env_vals[k]}" for k in bundle["keys"]]
            subprocess.run(
                ["modal", "secret", "create", "--force", bundle_name, *kv_args],
                cwd=str(root),
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            bundle["applied"] = True

    return {
        "ok": True,
        "mode": "apply" if apply else "dry_run",
        "env_file": str(resolved_env),
        "bundles": bundles,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Job Radar setup & deployment CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="Copy config templates, init SQLite DB, and print MCP client config.")
    p_init.add_argument("--dir", default=".", help="Workspace directory (default: current directory).")
    p_init.add_argument("--overwrite", action="store_true", help="Overwrite existing working config files.")

    p_check = sub.add_parser("check", help="Validate config files, .env variables, and CLI prerequisites.")
    p_check.add_argument("--dir", default=".", help="Workspace directory (default: current directory).")

    p_install = sub.add_parser("install-mcp", help="Auto-wire job-radar into Claude/Cursor/Antigravity/VS Code MCP config.")
    p_install.add_argument("--dir", default=".", help="Workspace directory (default: current directory).")
    p_install.add_argument("--client", choices=("auto", "claude", "cursor", "antigravity", "vscode"), default="auto")
    p_install.add_argument("--config-path", default=None, help="Explicit MCP JSON config path override.")
    p_install.add_argument("--dry-run", action="store_true", help="Preview merged targets without writing files.")

    p_secrets = sub.add_parser("configure-secrets", help="Sync non-empty .env keys into Modal secret bundles (never echoes values).")
    p_secrets.add_argument("--dir", default=".", help="Workspace directory (default: current directory).")
    p_secrets.add_argument("--env-file", default=None, help="Path to .env file (default: <dir>/.env).")
    sec_group = p_secrets.add_mutually_exclusive_group()
    sec_group.add_argument("--dry-run", action="store_true", help="Report secret bundles and key names only (default).")
    sec_group.add_argument("--apply", action="store_true", help="Run `modal secret create --force` for populated bundles.")

    p_deploy = sub.add_parser("deploy-cloud", help="Show or run Modal + Cloudflare deployment steps.")
    p_deploy.add_argument("--dir", default=".", help="Workspace directory (default: current directory).")
    mode_group = p_deploy.add_mutually_exclusive_group()
    mode_group.add_argument("--dry-run", action="store_true", help="Print deployment plan without running commands (default).")
    mode_group.add_argument("--apply", action="store_true", help="Execute non-secret Modal deploy steps after preflight.")

    args = parser.parse_args(argv)
    target = Path(args.dir)

    if args.command == "init":
        res = cmd_init(target, overwrite=bool(args.overwrite))
    elif args.command == "check":
        res = cmd_check(target)
    elif args.command == "install-mcp":
        res = cmd_install_mcp(
            target,
            client=args.client,
            config_path=Path(args.config_path) if args.config_path else None,
            dry_run=bool(args.dry_run),
        )
    elif args.command == "configure-secrets":
        res = cmd_configure_secrets(
            target,
            env_file=Path(args.env_file) if args.env_file else None,
            apply=bool(args.apply),
        )
    else:
        res = cmd_deploy_cloud(target, apply=bool(args.apply))

    print(json.dumps(res, indent=2, ensure_ascii=False))
    if not res.get("ok", True):
        sys.exit(1)


if __name__ == "__main__":
    main()
