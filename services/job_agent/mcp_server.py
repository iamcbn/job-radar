from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import logging
import os
import shutil
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable, Mapping

from pydantic import ValidationError

try:
    from fastapi import FastAPI, HTTPException, Request
    from fastapi.responses import JSONResponse, Response
except ImportError:  # pragma: no cover - optional [http] extra
    FastAPI = Any  # type: ignore[misc,assignment]
    HTTPException = Exception  # type: ignore[misc,assignment]
    Request = Any  # type: ignore[misc,assignment]
    JSONResponse = Any  # type: ignore[misc,assignment]
    Response = Any  # type: ignore[misc,assignment]

from services.job_agent.agents.comp_router import (
    fetch_fx_rates,
    load_comp_baseline,
    route_job,
)
from services.job_agent.agents.outreach_crm import (
    get_due_outreach_reminders,
    mark_outreach_replied,
    mark_outreach_sent,
    upsert_outreach_draft,
)
from services.job_agent.agents.tailor_agent import (
    _default_linkedin_query,
    fallback_grounded_bullets,
    fallback_outreach_message,
    generate_cover_letter_with_grounding,
    validate_tailor_output,
)
from services.job_agent.cv_pdf import (
    build_cover_letter_filename,
    build_tailored_cv_filename,
    generate_cover_letter_pdf,
    generate_jobs_list_pdf,
    generate_tailored_cv_pdf,
)
from services.job_agent.db import (
    default_db_path,
    flag_evaluation_human,
    get_db_overview_stats,
    get_job_full,
    init_db,
    query_jobs_for_chat,
    save_evaluations_and_drafts,
    set_application_status,
)
from services.job_agent.discord_bot.webhook import append_feedback_eval
from services.job_agent.filters.prerank import filter_and_prerank
from services.job_agent.grounding import check_grounding, check_outreach_grounding
from services.job_agent.pipeline import run_daily_pipeline
from services.job_agent.profile_sync import (
    extract_pdf_bundle,
    fetch_github_summary,
    fetch_portfolio_text,
    parse_resume_structure,
    save_versioned_profile,
)
from services.job_agent.schemas import (
    FitExtraction,
    GroundedBullet,
    GroundedDraft,
    TailoredApplication,
    TrustAssessment,
)

logger = logging.getLogger("job_agent.mcp")

SUPPORTED_PROTOCOL_VERSIONS = ("2025-03-26", "2024-11-05")
MUTATING_TOOLS = frozenset(
    {
        "init_workspace",
        "save_profile",
        "manage_watchlist",
        "configure_sources",
        "source_jobs",
        "prerank_jobs",
        "evaluate_shortlist",
        "save_job_evaluation",
        "generate_cv_pdf",
        "export_jobs_pdf",
        "update_application_status",
        "check_outreach_reminders",
    }
)


def _repo_root() -> Path:
    return next(
        (p for p in Path(__file__).resolve().parents if (p / "config").is_dir()),
        Path.cwd(),
    )


def _resolve_with_example(primary: Path, example_name: str) -> Path:
    if primary.is_file():
        return primary
    sibling_example = primary.parent / example_name
    if sibling_example.is_file():
        return sibling_example
    root_example = _repo_root() / "config" / example_name
    if root_example.is_file():
        return root_example
    return primary


@dataclass
class MCPConfig:
    """Resolved workspace paths for the Job Radar MCP server."""

    db_path: str
    profile_path: Path
    watchlist_path: Path
    sources_path: Path
    path_c_path: Path
    cv_dir: Path
    feedback_path: Path

    @classmethod
    def from_env_and_args(
        cls,
        *,
        db: str | None = None,
        profile: str | None = None,
        watchlist: str | None = None,
        sources: str | None = None,
        path_c: str | None = None,
        cv_dir: str | None = None,
        feedback: str | None = None,
    ) -> MCPConfig:
        env = os.environ
        resolved_db = (db or env.get("JOB_AGENT_DB_PATH") or default_db_path()).strip()
        resolved_profile = Path(
            (profile or env.get("JOB_AGENT_PROFILE_PATH") or "./config/profile.json").strip()
        )
        resolved_watchlist = Path(
            (watchlist or env.get("JOB_AGENT_WATCHLIST_PATH") or "./config/watchlist.json").strip()
        )
        resolved_sources = Path(
            (sources or env.get("JOB_AGENT_SOURCES_PATH") or "./config/sources.json").strip()
        )
        resolved_path_c = Path(
            (path_c or env.get("JOB_AGENT_PATH_C_PATH") or "./config/path_c_programs.json").strip()
        )
        resolved_cv_dir = Path(
            (cv_dir or env.get("JOB_AGENT_CV_DIR") or "./data/cv_exports").strip()
        )
        resolved_feedback = Path(
            (feedback or env.get("JOB_AGENT_FEEDBACK_PATH") or "./data/feedback_evals.jsonl").strip()
        )
        return cls(
            db_path=resolved_db,
            profile_path=resolved_profile,
            watchlist_path=resolved_watchlist,
            sources_path=resolved_sources,
            path_c_path=resolved_path_c,
            cv_dir=resolved_cv_dir,
            feedback_path=resolved_feedback,
        )

    def effective_profile_path(self) -> Path:
        return _resolve_with_example(self.profile_path, "profile.example.json")

    def effective_watchlist_path(self) -> Path:
        return _resolve_with_example(self.watchlist_path, "watchlist.example.json")

    def effective_sources_path(self) -> Path:
        return _resolve_with_example(self.sources_path, "sources.example.json")

    def effective_path_c_path(self) -> Path:
        return _resolve_with_example(self.path_c_path, "path_c_programs.example.json")

    def load_profile(self) -> dict[str, Any]:
        p = self.effective_profile_path()
        if not p.is_file():
            raise FileNotFoundError(
                f"Profile file not found at {self.profile_path}. Run `init_workspace` first."
            )
        return json.loads(p.read_text(encoding="utf-8"))

    def local_locations(self) -> list[str]:
        p = self.effective_profile_path()
        if not p.is_file():
            return []
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return []
        return [
            str(x)
            for x in ((data.get("work_authorization") or {}).get("local_locations") or [])
            if str(x).strip()
        ]


TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "init_workspace",
        "description": "Initialize local config templates (profile, watchlist, sources, path_c_programs), SQLite database, and CV export directory.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "overwrite": {"type": "boolean", "default": False, "description": "Overwrite existing config files if present."}
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "source_jobs",
        "description": "Poll configured ATS boards (Greenhouse, Lever, Ashby, Workable, SmartRecruiters, Personio, Teamtailor), remote/search boards (Remotive, Jobicy, Arbeitnow, Himalayas, RemoteOK, WorkingNomads, WeWorkRemotely, HN Hiring, and keyed JSearch/Jooble), custom RSS feeds, and Path C fellowships, then deduplicate and store in SQLite.",
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
    {
        "name": "prerank_jobs",
        "description": "Run Stage 2 deterministic work-auth/seniority/scam filters and semantic (MiniLM or pure-Python TF-IDF fallback) pre-ranking on unseen jobs.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "top_k": {"type": "integer", "minimum": 1, "maximum": 200, "default": 40},
                "local_quota": {"type": "integer", "minimum": 0, "maximum": 100, "default": 10},
                "path_c_quota": {"type": "integer", "minimum": 0, "maximum": 50, "default": 5},
                "max_per_company": {"type": "integer", "minimum": 0, "maximum": 50, "default": 5},
                "use_embeddings": {"type": "boolean", "default": True},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "search_jobs",
        "description": "Search jobs in SQLite by keyword and/or route/triage filter.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "search": {"type": "string", "default": "", "description": "Space-separated search terms matched across title, company, location, description."},
                "route": {
                    "type": "string",
                    "default": "",
                    "description": "Filter: 'shortlisted', 'unscored', 'eligible', 'unapplied', 'applied', 'Apply (Path A)', 'Apply (Comp Undisclosed — Check)', 'Path B — Your Call', 'Path C — Research & Fellowships', 'Stretch', 'Skip', or 'auto_discard'.",
                },
                "limit": {"type": "integer", "minimum": 1, "maximum": 200, "default": 20},
                "match_any": {"type": "boolean", "default": False},
                "recent_first": {"type": "boolean", "default": False},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "get_job_details",
        "description": "Retrieve full job description, longitudinal snapshot history, evaluation scores, grounded draft, and application status by job_id.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "job_id": {"type": "integer", "minimum": 1},
            },
            "required": ["job_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_stats",
        "description": "Return live SQLite pipeline counts, route breakdown, application funnel, local market counts, and top missing skills.",
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
    {
        "name": "evaluate_shortlist",
        "description": "Run Stage 5 TrustAgent, FitAgent, FX comp routing, and Claim-Grounded TailorAgent against an external OpenAI-compatible LLM (PRIVATE_LLM_URL / OPENAI_BASE_URL).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "max_jobs": {"type": "integer", "minimum": 1, "maximum": 100, "default": 20},
                "max_tailor": {"type": "integer", "minimum": 1, "maximum": 25, "default": 8},
                "model_id": {"type": "string", "description": "Optional model override."},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "save_job_evaluation",
        "description": "Host-LLM evaluation mode: accept Trust & Fit assessments and optional tailored draft from the MCP client LLM, enforce deterministic FX comp routing and Claim-Grounding Gate, and save to SQLite.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "job_id": {"type": "integer", "minimum": 1},
                "trust_score": {"type": "integer", "minimum": 0, "maximum": 100},
                "trust_category": {"type": "string", "enum": ["legit", "ghost", "scam"]},
                "red_flags": {"type": "array", "items": {"type": "string"}, "default": []},
                "trust_reasoning": {"type": "string"},
                "fit_score": {"type": "integer", "minimum": 0, "maximum": 100},
                "auth_tag": {"type": "string", "enum": ["keep_remote", "keep_visa", "review_unclear", "discard"]},
                "decision": {"type": "string", "enum": ["apply_path_a", "path_b_your_call", "stretch", "skip"]},
                "rationale": {"type": "string"},
                "missing_skills": {"type": "array", "items": {"type": "string"}, "default": []},
                "path_b_signals": {"type": "array", "items": {"type": "string"}, "default": []},
                "disclosed_salary_min": {"type": ["number", "null"], "default": None},
                "disclosed_salary_max": {"type": ["number", "null"], "default": None},
                "disclosed_salary_currency": {"type": ["string", "null"], "default": None},
                "disclosed_salary_period": {"type": ["string", "null"], "default": None},
                "is_junior_or_intern": {"type": "boolean", "default": False},
                "bullets": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "text": {"type": "string"},
                            "source_claim_ids": {"type": "array", "items": {"type": "string"}},
                        },
                        "required": ["text", "source_claim_ids"],
                    },
                },
                "outreach_message": {"type": "string"},
                "outreach_claim_ids": {"type": "array", "items": {"type": "string"}, "default": []},
                "linkedin_search_query": {"type": "string"},
                "tailored_summary": {"type": "string"},
            },
            "required": ["job_id", "trust_score", "trust_category", "trust_reasoning"],
            "additionalProperties": False,
        },
    },
    {
        "name": "verify_grounding",
        "description": "Run the deterministic Claim-Grounding Gate on tailored CV bullets and/or outreach message against verified profile claims.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "bullets": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "text": {"type": "string"},
                            "source_claim_ids": {"type": "array", "items": {"type": "string"}},
                        },
                        "required": ["text", "source_claim_ids"],
                    },
                },
                "outreach_message": {"type": "string"},
                "outreach_claim_ids": {"type": "array", "items": {"type": "string"}, "default": []},
                "job_id": {"type": "integer", "minimum": 1, "description": "Optional job_id to include company/title context numbers for outreach checks."},
            },
            "required": ["bullets"],
            "additionalProperties": False,
        },
    },
    {
        "name": "generate_cv_pdf",
        "description": "Render an ATS-clean single-column PDF 1.4 tailored CV for a job_id using verified profile data and grounded bullets.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "job_id": {"type": "integer", "minimum": 1},
                "output_path": {"type": "string", "description": "Optional custom output .pdf path."},
            },
            "required": ["job_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "generate_cover_letter_pdf",
        "description": "Generate and render a claim-grounded PDF 1.4 tailored Cover Letter for a job_id using verified CV/profile experience and the job description.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "job_id": {"type": "integer", "minimum": 1},
                "output_path": {"type": "string", "description": "Optional custom output .pdf path."},
                "greeting": {"type": "string", "description": "Optional custom greeting line."},
                "paragraphs": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional host-LLM drafted cover letter paragraphs (validated against source_claim_ids).",
                },
                "closing": {"type": "string", "description": "Optional custom closing line."},
                "source_claim_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Verified profile claim IDs cited by paragraphs.",
                },
            },
            "required": ["job_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "export_jobs_pdf",
        "description": "Export matching jobs from SQLite into a multi-page ATS-clean PDF list.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "search": {"type": "string", "default": ""},
                "route": {"type": "string", "default": "eligible"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 500, "default": 100},
                "output_path": {"type": "string"},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "update_application_status",
        "description": "Update human-in-the-loop triage or outreach CRM status for a job ('approve', 'skip', 'flag_fake', 'outreach_sent', 'outreach_replied').",
        "inputSchema": {
            "type": "object",
            "properties": {
                "job_id": {"type": "integer", "minimum": 1},
                "action": {
                    "type": "string",
                    "enum": ["approve", "skip", "flag_fake", "outreach_sent", "outreach_replied"],
                },
            },
            "required": ["job_id", "action"],
            "additionalProperties": False,
        },
    },
    {
        "name": "check_outreach_reminders",
        "description": "Check Day 5 follow-up and Day 12 final check-in reminders due for active sent outreach.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "mark_reminded": {"type": "boolean", "default": False, "description": "Set true to mark returned reminders as sent and close Day 12 threads."},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "extract_resume_file",
        "description": "Read a local CV/resume file (.pdf, .txt, or .md) and optionally fetch public GitHub & portfolio summaries so the AI can populate save_profile automatically.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "description": "Path to a local .pdf, .txt, or .md resume/CV file."},
                "github_url": {"type": "string", "description": "Optional public HTTPS GitHub profile URL."},
                "portfolio_url": {"type": "string", "description": "Optional public HTTPS portfolio URL."},
            },
            "required": ["file_path"],
            "additionalProperties": False,
        },
    },
    {
        "name": "save_profile",
        "description": "Save or update the candidate's structured profile.json (with immutable version backup in profile_versions/) without requiring the user to edit JSON files.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "email": {"type": "string"},
                "phone": {"type": "string"},
                "location": {"type": "string"},
                "display_location": {"type": "string"},
                "candidate_summary": {"type": "string"},
                "work_authorization": {"type": "object"},
                "targeting": {"type": "object"},
                "positioning_tiers": {"type": "array", "items": {"type": "object"}},
                "priority_sectors": {"type": "array", "items": {"type": "string"}},
                "skills": {"type": "array", "items": {"type": "string"}},
                "skill_groups": {"type": "object"},
                "experience": {"type": "array", "items": {"type": "object"}},
                "projects": {"type": "array", "items": {"type": "object"}},
                "leadership": {"type": "array", "items": {"type": "object"}},
                "education": {"type": "array", "items": {"type": "object"}},
                "certifications": {"type": "array", "items": {"type": "string"}},
                "claims": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "id": {"type": "string"},
                            "category": {"type": "string"},
                            "text": {"type": "string"},
                        },
                        "required": ["id", "category", "text"],
                    },
                },
                "links": {"type": "object"},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "manage_watchlist",
        "description": "List, add, remove, or replace companies on the ATS watchlist (Greenhouse, Lever, Ashby, Workable, SmartRecruiters, Personio, Teamtailor) without editing JSON manually.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["list", "add", "remove", "replace"]},
                "company": {
                    "type": "object",
                    "properties": {
                        "slug": {"type": "string"},
                        "name": {"type": "string"},
                        "ats_type": {
                            "type": "string",
                            "enum": [
                                "greenhouse",
                                "lever",
                                "ashby",
                                "workable",
                                "smartrecruiters",
                                "personio",
                                "teamtailor",
                            ],
                        },
                        "sector": {"type": "string", "default": "general"},
                    },
                    "required": ["slug", "name", "ats_type"],
                },
                "slug": {"type": "string", "description": "Company ATS slug for 'remove' action."},
                "companies": {"type": "array", "items": {"type": "object"}, "description": "Full list for 'replace' action."},
            },
            "required": ["action"],
            "additionalProperties": False,
        },
    },
    {
        "name": "configure_sources",
        "description": "Enable/disable remote and search job boards (Remotive, Jobicy, Arbeitnow, Himalayas, RemoteOK, WorkingNomads, WeWorkRemotely, HN Hiring, JSearch, Jooble), Path C fellowships, or add/remove custom RSS feeds in sources.json.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "remotive": {"type": "object"},
                "jobicy": {"type": "object"},
                "arbeitnow": {"type": "object"},
                "himalayas": {"type": "object"},
                "remoteok": {"type": "object"},
                "workingnomads": {"type": "object"},
                "weworkremotely": {"type": "object"},
                "hn_hiring": {"type": "object"},
                "jsearch": {"type": "object"},
                "jooble": {"type": "object"},
                "path_c_programs": {"type": "object"},
                "add_rss_feed": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "url": {"type": "string"},
                        "default_location": {"type": "string", "default": ""},
                    },
                    "required": ["name", "url"],
                },
                "remove_rss_feed": {"type": "string", "description": "Name of an RSS feed to remove."},
            },
            "additionalProperties": False,
        },
    },
]

PROMPT_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "onboard_me",
        "description": "Set up my job-radar profile, target roles, watchlist, and run my first job scan automatically.",
        "arguments": [
            {
                "name": "resume_path",
                "description": "Optional path to a local PDF/TXT/MD resume file.",
                "required": False,
            }
        ],
    },
    {
        "name": "daily_job_hunt",
        "description": "Fetch new jobs, pre-rank matches, score shortlisted roles, and show today's top recommendations.",
        "arguments": [
            {
                "name": "max_jobs",
                "description": "Maximum shortlisted jobs to evaluate (default 15).",
                "required": False,
            }
        ],
    },
    {
        "name": "tailor_and_apply",
        "description": "Verify claim grounding, generate a tailored ATS PDF CV, approve the job, and prepare my outreach message.",
        "arguments": [
            {
                "name": "job_id",
                "description": "The numeric Job ID to tailor and approve.",
                "required": True,
            }
        ],
    },
    {
        "name": "setup_cloud_autopilot",
        "description": "Walk me through deploying 24/7 Modal crons, Discord digests, and Cloudflare proxy automatically.",
        "arguments": [],
    },
]

RESOURCE_DEFINITIONS: list[dict[str, Any]] = [
    {
        "uri": "job-radar://stats",
        "name": "Database Overview Stats",
        "description": "Live SQLite job funnel counts, route breakdown, and missing skills.",
        "mimeType": "application/json",
    },
    {
        "uri": "job-radar://profile",
        "name": "Candidate Profile",
        "description": "Active candidate profile JSON (or profile.example.json if uninitialized).",
        "mimeType": "application/json",
    },
    {
        "uri": "job-radar://watchlist",
        "name": "Company Watchlist",
        "description": "Configured ATS boards (Greenhouse, Lever, Ashby, Workable).",
        "mimeType": "application/json",
    },
    {
        "uri": "job-radar://sources",
        "name": "Board & RSS Sources",
        "description": "Configured remote boards, custom RSS feeds, and Path C fellowship toggle.",
        "mimeType": "application/json",
    },
]


def _json_text(data: Any) -> str:
    return json.dumps(data, indent=2, ensure_ascii=False, default=str)


class JobAgentMCPServer:
    """Spec-compliant JSON-RPC 2.0 MCP server exposing the Job Radar engine."""

    def __init__(self, config: MCPConfig | None = None) -> None:
        self.config = config or MCPConfig.from_env_and_args()

    async def handle_message(self, payload: dict[str, Any]) -> dict[str, Any] | None:
        if not isinstance(payload, dict) or payload.get("jsonrpc") != "2.0":
            return {
                "jsonrpc": "2.0",
                "id": payload.get("id") if isinstance(payload, dict) else None,
                "error": {"code": -32600, "message": "Invalid JSON-RPC 2.0 request"},
            }

        method = str(payload.get("method") or "")
        req_id = payload.get("id")
        params = payload.get("params") or {}

        if method.startswith("notifications/") or req_id is None:
            return None

        try:
            if method == "initialize":
                client_proto = str(params.get("protocolVersion") or SUPPORTED_PROTOCOL_VERSIONS[0])
                proto = (
                    client_proto
                    if client_proto in SUPPORTED_PROTOCOL_VERSIONS
                    else SUPPORTED_PROTOCOL_VERSIONS[0]
                )
                result = {
                    "protocolVersion": proto,
                    "capabilities": {"tools": {}, "resources": {}, "prompts": {}},
                    "serverInfo": {"name": "job-radar-mcp", "version": "1.0.0"},
                    "instructions": (
                        "Act as a zero-manual-config assistant: never ask the user to edit JSON files or run manual setup commands. "
                        "Use init_workspace, extract_resume_file, save_profile, manage_watchlist, and configure_sources to configure everything, "
                        "then run source_jobs -> prerank_jobs -> search_jobs. In Host-LLM mode, inspect shortlisted jobs with get_job_details, "
                        "score Trust & Fit and draft claim-grounded bullets, save via save_job_evaluation, and render PDFs with generate_cv_pdf."
                    ),
                }
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": TOOL_DEFINITIONS}
            elif method == "tools/call":
                tool_name = str(params.get("name") or "")
                arguments = params.get("arguments") or {}
                result = await self._call_tool(tool_name, arguments)
            elif method == "resources/list":
                result = {"resources": RESOURCE_DEFINITIONS}
            elif method == "resources/read":
                uri = str(params.get("uri") or "")
                result = self._read_resource(uri)
            elif method == "prompts/list":
                result = {"prompts": PROMPT_DEFINITIONS}
            elif method == "prompts/get":
                prompt_name = str(params.get("name") or "")
                prompt_args = params.get("arguments") or {}
                result = self._get_prompt(prompt_name, prompt_args)
            else:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Method not found: {method}"},
                }
        except KeyError as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": str(exc)},
            }
        except Exception as exc:
            logger.exception("Unhandled error for method %s", method)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32603, "message": f"{type(exc).__name__}: {exc}"},
            }

        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    def _read_resource(self, uri: str) -> dict[str, Any]:
        if uri == "job-radar://stats":
            init_db(self.config.db_path)
            stats = get_db_overview_stats(
                self.config.db_path, local_locations=self.config.local_locations()
            )
            text = _json_text(stats)
        elif uri == "job-radar://profile":
            path = self.config.effective_profile_path()
            text = path.read_text(encoding="utf-8") if path.is_file() else "{}"
        elif uri == "job-radar://watchlist":
            path = self.config.effective_watchlist_path()
            text = path.read_text(encoding="utf-8") if path.is_file() else "[]"
        elif uri == "job-radar://sources":
            path = self.config.effective_sources_path()
            text = path.read_text(encoding="utf-8") if path.is_file() else "{}"
        else:
            raise KeyError(f"Unknown resource URI: {uri}")
        return {"contents": [{"uri": uri, "mimeType": "application/json", "text": text}]}

    def _get_prompt(self, name: str, args: Mapping[str, Any]) -> dict[str, Any]:
        if name == "onboard_me":
            resume_path = str(args.get("resume_path") or "").strip()
            resume_note = (
                f"Start by calling `extract_resume_file` on `{resume_path}`."
                if resume_path
                else "Ask the user for their resume file path (or a short summary of their background), home cities/country + remote/visa preferences, and target roles/seniority in 3-4 plain-English questions."
            )
            text = (
                "Onboard the user to Job Radar with ZERO manual JSON editing:\n"
                f"1. Call `init_workspace`.\n"
                f"2. {resume_note}\n"
                "3. Build verified `claims` (exact numbers/metrics only from what they shared), `work_authorization`, `targeting`, and `positioning_tiers`, and save via `save_profile`.\n"
                "4. Optionally tailor `manage_watchlist` and `configure_sources` for their target companies/regions.\n"
                "5. Run `source_jobs` then `prerank_jobs`, evaluate the top 5-10 shortlisted roles via `get_job_details` + `save_job_evaluation`, and show a plain-English summary of their best matches."
            )
            return {
                "description": "Zero-config onboarding & first job scan",
                "messages": [{"role": "user", "content": {"type": "text", "text": text}}],
            }

        if name == "daily_job_hunt":
            max_jobs = str(args.get("max_jobs") or 15)
            text = (
                f"Run today's job hunt automatically (up to {max_jobs} shortlisted roles):\n"
                "1. Call `source_jobs` to pull fresh listings and update 14-day repost tracking.\n"
                "2. Call `prerank_jobs` to filter and shortlist top unseen roles.\n"
                "3. Call `search_jobs(route='shortlisted')`.\n"
                "4. For each shortlisted job, call `get_job_details`, evaluate Trust & Fit + draft claim-grounded bullets citing verified profile claim IDs, and persist with `save_job_evaluation`.\n"
                "5. Present the top Apply / Path B / Path C / Stretch matches in plain English and ask which Job #IDs the user wants tailored PDF CVs for."
            )
            return {
                "description": "Automated daily sourcing, ranking, and Host-LLM evaluation",
                "messages": [{"role": "user", "content": {"type": "text", "text": text}}],
            }

        if name == "tailor_and_apply":
            job_id = str(args.get("job_id") or "").strip()
            if not job_id:
                raise KeyError("Missing required argument: job_id")
            text = (
                f"Prepare application materials for Job #{job_id}:\n"
                f"1. Call `get_job_details(job_id={job_id})` and read `job-radar://profile`.\n"
                "2. Verify or create grounded bullets + outreach message via `verify_grounding` (and `save_job_evaluation` if not yet scored).\n"
                f"3. Call `generate_cv_pdf(job_id={job_id})` and `update_application_status(job_id={job_id}, action='approve')`.\n"
                "4. Share the generated PDF path, apply URL, LinkedIn hiring-manager query, and outreach message."
            )
            return {
                "description": f"Tailor CV PDF and approve Job #{job_id}",
                "messages": [{"role": "user", "content": {"type": "text", "text": text}}],
            }

        if name == "setup_cloud_autopilot":
            text = (
                "Follow `SETUP_AGENT.md` (Mode 2: 24/7 Autonomous Cloud Stack) to deploy Modal vLLM, scheduled crons, Discord digest & slash commands, and Cloudflare Worker proxy. "
                "Automate all CLI commands yourself and only pause when the user must log into Modal/Cloudflare or provide Discord credentials."
            )
            return {
                "description": "Automated 24/7 Modal + Discord + Cloudflare deployment walkthrough",
                "messages": [{"role": "user", "content": {"type": "text", "text": text}}],
            }

        raise KeyError(f"Unknown prompt: {name}")

    async def _call_tool(self, name: str, args: Mapping[str, Any]) -> dict[str, Any]:
        try:
            payload = await self._dispatch_tool(name, args)
            return {
                "content": [{"type": "text", "text": _json_text(payload)}],
                "structuredContent": payload,
                "isError": False,
            }
        except Exception as exc:
            err_payload = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            return {
                "content": [{"type": "text", "text": _json_text(err_payload)}],
                "structuredContent": err_payload,
                "isError": True,
            }

    async def _dispatch_tool(self, name: str, args: Mapping[str, Any]) -> dict[str, Any]:
        if name == "init_workspace":
            return self._tool_init_workspace(overwrite=bool(args.get("overwrite", False)))

        if name == "source_jobs":
            from services.job_agent.app import collect_and_store

            stats = await asyncio.to_thread(
                collect_and_store,
                db_path=self.config.db_path,
                watchlist_path=self.config.effective_watchlist_path(),
                sources_path=self.config.effective_sources_path(),
                path_c_path=self.config.effective_path_c_path(),
            )
            return {"ok": True, "db_path": self.config.db_path, **stats}

        if name == "prerank_jobs":
            profile_path = self.config.effective_profile_path()
            res = await asyncio.to_thread(
                filter_and_prerank,
                db_path=self.config.db_path,
                profile_path=str(profile_path),
                top_k=int(args.get("top_k", 40)),
                local_quota=int(args.get("local_quota", 10)),
                path_c_quota=int(args.get("path_c_quota", 5)),
                max_per_company=int(args.get("max_per_company", 5)),
                use_embeddings=bool(args.get("use_embeddings", True)),
            )
            return {"ok": True, **res}

        if name == "search_jobs":
            init_db(self.config.db_path)
            rows = query_jobs_for_chat(
                self.config.db_path,
                search=str(args.get("search") or ""),
                route=str(args.get("route") or ""),
                limit=int(args.get("limit", 20)),
                match_any=bool(args.get("match_any", False)),
                recent_first=bool(args.get("recent_first", False)),
            )
            return {"ok": True, "count": len(rows), "jobs": rows}

        if name == "get_job_details":
            init_db(self.config.db_path)
            job_id = int(args["job_id"])
            rec = get_job_full(self.config.db_path, job_id)
            if rec is None:
                return {"ok": False, "error": f"Job #{job_id} not found"}
            return {"ok": True, "job": rec}

        if name == "get_stats":
            init_db(self.config.db_path)
            stats = get_db_overview_stats(
                self.config.db_path, local_locations=self.config.local_locations()
            )
            return {"ok": True, **stats}

        if name == "evaluate_shortlist":
            telemetry = await run_daily_pipeline(
                db_path=self.config.db_path,
                profile_path=str(self.config.effective_profile_path()),
                model_id=args.get("model_id"),
                max_jobs=int(args.get("max_jobs", 20)),
                max_tailor=int(args.get("max_tailor", 8)),
                post_to_discord=False,
            )
            return {"ok": True, **telemetry}

        if name == "save_job_evaluation":
            return await self._tool_save_job_evaluation(args)

        if name == "verify_grounding":
            return self._tool_verify_grounding(args)

        if name == "generate_cv_pdf":
            return self._tool_generate_cv_pdf(args)

        if name == "generate_cover_letter_pdf":
            return await self._tool_generate_cover_letter_pdf(args)

        if name == "export_jobs_pdf":
            return self._tool_export_jobs_pdf(args)

        if name == "update_application_status":
            return self._tool_update_application_status(args)

        if name == "check_outreach_reminders":
            res = get_due_outreach_reminders(
                self.config.db_path,
                mark_reminded=bool(args.get("mark_reminded", False)),
            )
            return {"ok": True, **res}

        if name == "extract_resume_file":
            return await self._tool_extract_resume_file(args)

        if name == "save_profile":
            return self._tool_save_profile(args)

        if name == "manage_watchlist":
            return self._tool_manage_watchlist(args)

        if name == "configure_sources":
            return self._tool_configure_sources(args)

        raise ValueError(f"Unknown tool: {name}")

    def _tool_init_workspace(self, *, overwrite: bool = False) -> dict[str, Any]:
        root = _repo_root()
        template_pairs = [
            (root / "config" / "profile.example.json", self.config.profile_path),
            (root / "config" / "watchlist.example.json", self.config.watchlist_path),
            (root / "config" / "sources.example.json", self.config.sources_path),
            (root / "config" / "path_c_programs.example.json", self.config.path_c_path),
        ]
        created: list[str] = []
        skipped: list[str] = []
        for src, dst in template_pairs:
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists() and not overwrite:
                skipped.append(str(dst))
                continue
            if src.is_file() and src.resolve() != dst.resolve():
                shutil.copy2(src, dst)
                created.append(str(dst))

        self.config.cv_dir.mkdir(parents=True, exist_ok=True)
        init_db(self.config.db_path)
        return {
            "ok": True,
            "db_path": self.config.db_path,
            "cv_dir": str(self.config.cv_dir),
            "created": created,
            "skipped_existing": skipped,
        }

    async def _tool_save_job_evaluation(self, args: Mapping[str, Any]) -> dict[str, Any]:
        init_db(self.config.db_path)
        job_id = int(args["job_id"])
        rec = get_job_full(self.config.db_path, job_id)
        if rec is None:
            return {"ok": False, "error": f"Job #{job_id} not found"}

        profile = self.config.load_profile()
        trust = TrustAssessment(
            trust_score=int(args["trust_score"]),
            category=args["trust_category"],
            red_flags=[str(x) for x in (args.get("red_flags") or [])],
            reasoning=str(args["trust_reasoning"]),
        )

        fit: FitExtraction | None = None
        if trust.trust_score >= 40 and args.get("fit_score") is not None:
            fit = FitExtraction(
                fit_score=int(args["fit_score"]),
                auth_tag=str(args.get("auth_tag") or rec.get("auth_tag") or "review_unclear"),
                path_b_signals=[str(x) for x in (args.get("path_b_signals") or [])],
                decision=str(args.get("decision") or "apply_path_a"),
                missing_skills=[str(x) for x in (args.get("missing_skills") or [])],
                rationale=str(args.get("rationale") or trust.reasoning),
                disclosed_salary_min=args.get("disclosed_salary_min"),
                disclosed_salary_max=args.get("disclosed_salary_max"),
                disclosed_salary_currency=args.get("disclosed_salary_currency"),
                disclosed_salary_period=args.get("disclosed_salary_period"),
                is_junior_or_intern=bool(args.get("is_junior_or_intern", False)),
            )

        baseline = load_comp_baseline(optional=True)
        fx_rates = await fetch_fx_rates()
        routing = route_job(
            rec,
            trust,
            fit,
            baseline,
            fx_rates,
            local_locations=self.config.local_locations(),
        )

        draft_dict: dict[str, Any] | None = None
        grounding_violations: list[dict[str, Any]] = []
        raw_bullets = args.get("bullets")
        raw_outreach = args.get("outreach_message")
        if raw_bullets is not None or raw_outreach is not None:
            parsed_bullets = [
                GroundedBullet(
                    text=str(b["text"]),
                    source_claim_ids=[str(c) for c in b["source_claim_ids"]],
                )
                for b in (raw_bullets or [])
            ]
            if not parsed_bullets:
                parsed_bullets = fallback_grounded_bullets(rec, profile, limit=4)
            outreach_text = str(raw_outreach or "").strip() or fallback_outreach_message(
                rec, profile, parsed_bullets
            )
            linkedin_q = str(args.get("linkedin_search_query") or "").strip() or _default_linkedin_query(
                str(rec.get("company") or "")
            )
            app_draft = TailoredApplication(
                bullets=parsed_bullets,
                outreach_message=outreach_text,
                outreach_claim_ids=[str(c) for c in (args.get("outreach_claim_ids") or [])],
                linkedin_search_query=linkedin_q,
                tailored_summary=str(args.get("tailored_summary") or "").strip(),
            )
            valid_bullets, cleaned_outreach, cleaned_summary, bullet_v, outreach_v, summary_v = validate_tailor_output(
                app_draft, profile, rec
            )
            grounding_violations = bullet_v + outreach_v + summary_v
            final_bullets = valid_bullets or fallback_grounded_bullets(rec, profile, limit=4)
            final_outreach = (
                fallback_outreach_message(rec, profile, final_bullets)
                if outreach_v
                else cleaned_outreach
            )
            draft_dict = {
                "bullets": [b.model_dump() for b in final_bullets],
                "outreach_message": final_outreach,
                "linkedin_search_query": linkedin_q,
                "tailored_summary": "" if summary_v else cleaned_summary,
                "grounding_retries": 0,
                "dropped_bullets": max(0, len(parsed_bullets) - len(valid_bullets)),
                "grounding_failed": bool(grounding_violations),
            }

        save_rec = {
            "job_id": job_id,
            "trust_score": trust.trust_score,
            "trust_category": trust.category,
            "caution_trust": routing.caution_trust,
            "red_flags": trust.red_flags,
            "fit_score": fit.fit_score if fit else None,
            "auth_tag": routing.auth_tag or (fit.auth_tag if fit else None),
            "route": routing.route,
            "safe_comp_label": routing.safe_comp_label,
            "path_b_signals": routing.path_b_signals,
            "missing_skills": fit.missing_skills if fit else [],
            "rationale": fit.rationale if fit else trust.reasoning,
            "disclosed_salary_text": routing.disclosed_salary_text,
            "profile_version": int(profile.get("profile_version") or 1),
            "draft": draft_dict,
        }
        save_evaluations_and_drafts(self.config.db_path, [save_rec])
        return {
            "ok": True,
            "job_id": job_id,
            "route": routing.route,
            "safe_comp_label": routing.safe_comp_label,
            "caution_trust": routing.caution_trust,
            "grounding_passed": len(grounding_violations) == 0,
            "grounding_violations": grounding_violations,
        }

    def _tool_verify_grounding(self, args: Mapping[str, Any]) -> dict[str, Any]:
        profile = self.config.load_profile()
        raw_bullets = args.get("bullets") or []
        try:
            draft = GroundedDraft(
                bullets=[
                    GroundedBullet(
                        text=str(b["text"]),
                        source_claim_ids=[str(c) for c in b["source_claim_ids"]],
                    )
                    for b in raw_bullets
                ]
            )
            bullet_res = check_grounding([draft], profile)
        except ValidationError as exc:
            return {"ok": False, "passed": False, "error": str(exc)}

        outreach_violations: list[dict[str, Any]] = []
        outreach_msg = args.get("outreach_message")
        if outreach_msg:
            allowed_ctx = ""
            if args.get("job_id") is not None:
                rec = get_job_full(self.config.db_path, int(args["job_id"]))
                if rec is not None:
                    allowed_ctx = f"{rec.get('company', '')} {rec.get('title', '')}"
            outreach_violations = check_outreach_grounding(
                str(outreach_msg),
                [str(c) for c in (args.get("outreach_claim_ids") or [])],
                profile,
                allowed_context_text=allowed_ctx,
            )

        passed = bool(bullet_res["passed"]) and len(outreach_violations) == 0
        return {
            "ok": True,
            "passed": passed,
            "total_bullets": bullet_res["total_bullets"],
            "bullet_violations": bullet_res["violations"],
            "outreach_violations": outreach_violations,
        }

    def _tool_generate_cv_pdf(self, args: Mapping[str, Any]) -> dict[str, Any]:
        init_db(self.config.db_path)
        job_id = int(args["job_id"])
        rec = get_job_full(self.config.db_path, job_id)
        if rec is None:
            return {"ok": False, "error": f"Job #{job_id} not found"}

        profile = self.config.load_profile()
        draft = dict(rec.get("draft") or {})
        if not draft.get("bullets"):
            draft["bullets"] = [
                b.model_dump() for b in fallback_grounded_bullets(rec, profile, limit=4)
            ]
        rec["draft"] = draft

        pdf_bytes = generate_tailored_cv_pdf(rec, profile)
        filename = build_tailored_cv_filename(
            str(rec.get("company") or ""),
            str(rec.get("title") or ""),
            job_id,
            candidate_name=str(profile.get("name") or ""),
        )
        out_path = Path(str(args["output_path"])) if args.get("output_path") else (self.config.cv_dir / filename)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(pdf_bytes)
        return {
            "ok": True,
            "job_id": job_id,
            "filename": out_path.name,
            "output_path": str(out_path),
            "bytes": len(pdf_bytes),
            "bullets_used": [
                b.get("text", b) if isinstance(b, dict) else str(b)
                for b in draft.get("bullets", [])
            ],
        }

    async def _tool_generate_cover_letter_pdf(self, args: Mapping[str, Any]) -> dict[str, Any]:
        init_db(self.config.db_path)
        job_id = int(args["job_id"])
        rec = get_job_full(self.config.db_path, job_id)
        if rec is None:
            return {"ok": False, "error": f"Job #{job_id} not found"}

        profile = self.config.load_profile()
        raw_paragraphs = args.get("paragraphs")
        if raw_paragraphs:
            paragraphs = [str(p).strip() for p in raw_paragraphs if str(p).strip()]
            claim_ids = [str(c).strip() for c in (args.get("source_claim_ids") or []) if str(c).strip()]
            allowed_ctx = f"{rec.get('company', '')} {rec.get('title', '')} {str(rec.get('description') or '')[:1000]}"
            violations = check_outreach_grounding(
                "\n\n".join(paragraphs),
                claim_ids,
                profile,
                allowed_context_text=allowed_ctx,
            )
            if violations:
                return {"ok": False, "passed": False, "violations": violations}
            letter: dict[str, Any] = {
                "greeting": str(args.get("greeting") or f"Dear {rec.get('company') or 'Hiring'} Team,").strip(),
                "paragraphs": paragraphs,
                "closing": str(args.get("closing") or "Sincerely,").strip(),
                "source_claim_ids": claim_ids,
                "grounding_failed": False,
            }
        else:
            letter = await generate_cover_letter_with_grounding(rec, profile)

        pdf_bytes = generate_cover_letter_pdf(rec, profile, letter)
        filename = build_cover_letter_filename(
            str(rec.get("company") or ""),
            str(rec.get("title") or ""),
            job_id,
            candidate_name=str(profile.get("name") or ""),
        )
        out_path = Path(str(args["output_path"])) if args.get("output_path") else (self.config.cv_dir / filename)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(pdf_bytes)
        return {
            "ok": True,
            "job_id": job_id,
            "filename": out_path.name,
            "output_path": str(out_path),
            "bytes": len(pdf_bytes),
            "greeting": letter["greeting"],
            "paragraphs": letter["paragraphs"],
            "source_claim_ids": letter.get("source_claim_ids") or [],
            "grounding_failed": bool(letter.get("grounding_failed")),
        }

    def _tool_export_jobs_pdf(self, args: Mapping[str, Any]) -> dict[str, Any]:
        init_db(self.config.db_path)
        search = str(args.get("search") or "")
        route = str(args.get("route") or "eligible")
        limit = int(args.get("limit", 100))
        rows = query_jobs_for_chat(self.config.db_path, search=search, route=route, limit=limit)
        now = datetime.now(timezone.utc)
        pdf_bytes = generate_jobs_list_pdf(
            rows,
            title=f"Job Radar - Jobs Export ({route or search or 'all'})",
            subtitle=f"Generated {now.strftime('%Y-%m-%d %H:%M UTC')} | {len(rows)} job(s)",
        )
        slug = "".join(ch if ch.isalnum() else "_" for ch in (route or search or "jobs").lower()).strip("_") or "jobs"
        fname = f"jobs_{slug[:28]}_{now.strftime('%Y%m%d_%H%M%S')}.pdf"
        out_path = Path(str(args["output_path"])) if args.get("output_path") else (self.config.cv_dir / fname)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(pdf_bytes)
        return {
            "ok": True,
            "count": len(rows),
            "output_path": str(out_path),
            "bytes": len(pdf_bytes),
        }

    def _tool_update_application_status(self, args: Mapping[str, Any]) -> dict[str, Any]:
        init_db(self.config.db_path)
        job_id = int(args["job_id"])
        action = str(args["action"])
        rec = get_job_full(self.config.db_path, job_id)
        if rec is None:
            return {"ok": False, "error": f"Job #{job_id} not found"}

        if action == "approve":
            set_application_status(self.config.db_path, job_id, "approved")
            upsert_outreach_draft(
                self.config.db_path, job_id, str(rec["company"]), str(rec["title"])
            )
            return {"ok": True, "job_id": job_id, "status": "approved"}

        if action == "skip":
            set_application_status(self.config.db_path, job_id, "skipped")
            return {"ok": True, "job_id": job_id, "status": "skipped"}

        if action == "flag_fake":
            flagged = flag_evaluation_human(self.config.db_path, job_id, "fake")
            set_application_status(self.config.db_path, job_id, "skipped")
            if flagged is not None:
                append_feedback_eval(flagged, feedback_path=self.config.feedback_path)
            return {"ok": True, "job_id": job_id, "status": "skipped", "human_flag": "fake"}

        if action == "outreach_sent":
            updated = mark_outreach_sent(self.config.db_path, job_id)
            return {"ok": updated, "job_id": job_id, "outreach_status": "sent" if updated else rec.get("outreach_status")}

        if action == "outreach_replied":
            updated = mark_outreach_replied(self.config.db_path, job_id)
            return {"ok": updated, "job_id": job_id, "outreach_status": "replied" if updated else rec.get("outreach_status")}

        raise ValueError(f"Unsupported action: {action}")

    async def _tool_extract_resume_file(self, args: Mapping[str, Any]) -> dict[str, Any]:
        import httpx

        path = Path(str(args["file_path"])).expanduser()
        if not path.is_file():
            return {"ok": False, "error": f"Resume file not found: {path}"}
        data = path.read_bytes()
        if len(data) > 5 * 1024 * 1024:
            return {"ok": False, "error": "Resume file exceeds 5 MB limit."}

        suffix = path.suffix.lower()
        pdf_author = ""
        pdf_links: list[str] = []
        if suffix == ".pdf":
            bundle = extract_pdf_bundle(data)
            resume_text = str(bundle.get("text") or "")
            pdf_author = str(bundle.get("author") or "")
            pdf_links = list(bundle.get("links") or [])
        elif suffix in {".txt", ".md", ".markdown"}:
            resume_text = data.decode("utf-8", errors="replace")[:16000]
        else:
            return {"ok": False, "error": f"Unsupported file extension '{suffix}'. Use .pdf, .txt, or .md."}

        parsed_cv = parse_resume_structure(
            resume_text,
            pdf_links=pdf_links,
            pdf_author=pdf_author,
            filename=path.name,
        )

        github_url = str(args.get("github_url") or "").strip() or str((parsed_cv.get("links") or {}).get("github") or "")
        portfolio_url = str(args.get("portfolio_url") or "").strip() or str((parsed_cv.get("links") or {}).get("portfolio") or "")
        github_summary = ""
        portfolio_text = ""

        if github_url or portfolio_url:
            async with httpx.AsyncClient() as client:
                if github_url:
                    try:
                        github_summary = await fetch_github_summary(github_url, client)
                    except Exception as exc:
                        logger.warning("GitHub fetch failed (%s): %s", github_url, exc)
                if portfolio_url:
                    try:
                        portfolio_text = await fetch_portfolio_text(portfolio_url, client)
                    except Exception as exc:
                        logger.warning("Portfolio fetch failed (%s): %s", portfolio_url, exc)

        return {
            "ok": True,
            "file_path": str(path),
            "resume_text": resume_text,
            "parsed_cv": parsed_cv,
            "github_summary": github_summary,
            "portfolio_text": portfolio_text,
            "current_profile_exists": self.config.profile_path.is_file(),
        }

    def _tool_save_profile(self, args: Mapping[str, Any]) -> dict[str, Any]:
        old_profile: dict[str, Any] = {}
        if self.config.profile_path.is_file():
            old_profile = json.loads(self.config.profile_path.read_text(encoding="utf-8"))
        elif self.config.effective_profile_path().is_file():
            old_profile = json.loads(self.config.effective_profile_path().read_text(encoding="utf-8"))

        new_profile = dict(old_profile)
        new_profile.pop("phone", None)
        scalar_fields = (
            "name",
            "email",
            "location",
            "display_location",
            "candidate_summary",
            "work_authorization",
            "targeting",
            "positioning_tiers",
            "priority_sectors",
            "skills",
            "skill_groups",
            "experience",
            "projects",
            "leadership",
            "education",
            "certifications",
            "links",
        )
        for key in scalar_fields:
            if key in args and args[key] is not None:
                if isinstance(args[key], dict) and isinstance(new_profile.get(key), dict):
                    merged = dict(new_profile[key])
                    merged.update(args[key])
                    new_profile[key] = merged
                else:
                    new_profile[key] = args[key]

        if "claims" in args and args["claims"] is not None:
            validated_claims: list[dict[str, str]] = []
            for entry in args["claims"]:
                cid = str(entry.get("id") or "").strip()
                cat = str(entry.get("category") or "").strip()
                txt = str(entry.get("text") or "").strip()
                if not (cid and cat and txt):
                    raise ValueError("Each claim must include non-empty id, category, and text.")
                validated_claims.append({"id": cid, "category": cat, "text": txt})
            new_profile["claims"] = validated_claims

        new_ver = save_versioned_profile(self.config.profile_path, old_profile, new_profile)
        return {
            "ok": True,
            "profile_path": str(self.config.profile_path),
            "profile_version": new_ver,
            "claims_count": len(new_profile.get("claims") or []),
            "skills_count": len(new_profile.get("skills") or []),
        }

    def _tool_manage_watchlist(self, args: Mapping[str, Any]) -> dict[str, Any]:
        action = str(args["action"]).strip().lower()
        src_path = self.config.effective_watchlist_path()
        watchlist: list[dict[str, Any]] = (
            json.loads(src_path.read_text(encoding="utf-8")) if src_path.is_file() else []
        )

        if action == "list":
            return {"ok": True, "count": len(watchlist), "companies": watchlist}

        valid_ats = {
            "greenhouse",
            "lever",
            "ashby",
            "workable",
            "smartrecruiters",
            "personio",
            "teamtailor",
        }
        if action == "add":
            comp = dict(args.get("company") or {})
            slug = str(comp.get("slug") or "").strip()
            name = str(comp.get("name") or "").strip()
            ats_type = str(comp.get("ats_type") or "").strip().lower()
            if not slug or not name or ats_type not in valid_ats:
                raise ValueError(
                    "company requires slug, name, and ats_type in "
                    "{greenhouse, lever, ashby, workable, smartrecruiters, personio, teamtailor}."
                )
            entry = {
                "slug": slug,
                "name": name,
                "ats_type": ats_type,
                "sector": str(comp.get("sector") or "general").strip() or "general",
            }
            watchlist = [
                c for c in watchlist if not (c.get("slug") == slug and c.get("ats_type") == ats_type)
            ]
            watchlist.append(entry)
        elif action == "remove":
            slug = str(args.get("slug") or "").strip()
            if not slug:
                raise ValueError("slug is required for 'remove'.")
            watchlist = [c for c in watchlist if c.get("slug") != slug]
        elif action == "replace":
            raw_list = args.get("companies")
            if not isinstance(raw_list, list):
                raise ValueError("companies list is required for 'replace'.")
            cleaned: list[dict[str, Any]] = []
            for comp in raw_list:
                slug = str(comp.get("slug") or "").strip()
                name = str(comp.get("name") or "").strip()
                ats_type = str(comp.get("ats_type") or "").strip().lower()
                if not slug or not name or ats_type not in valid_ats:
                    raise ValueError(f"Invalid company entry: {comp}")
                cleaned.append(
                    {
                        "slug": slug,
                        "name": name,
                        "ats_type": ats_type,
                        "sector": str(comp.get("sector") or "general").strip() or "general",
                    }
                )
            watchlist = cleaned
        else:
            raise ValueError(f"Unsupported watchlist action: {action}")

        self.config.watchlist_path.parent.mkdir(parents=True, exist_ok=True)
        self.config.watchlist_path.write_text(
            json.dumps(watchlist, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return {
            "ok": True,
            "watchlist_path": str(self.config.watchlist_path),
            "count": len(watchlist),
            "companies": watchlist,
        }

    def _tool_configure_sources(self, args: Mapping[str, Any]) -> dict[str, Any]:
        src_path = self.config.effective_sources_path()
        sources_cfg: dict[str, Any] = (
            json.loads(src_path.read_text(encoding="utf-8")) if src_path.is_file() else {}
        )

        for key in (
            "remotive",
            "jobicy",
            "arbeitnow",
            "himalayas",
            "remoteok",
            "workingnomads",
            "weworkremotely",
            "hn_hiring",
            "jsearch",
            "jooble",
            "path_c_programs",
        ):
            if key in args and isinstance(args[key], dict):
                merged = dict(sources_cfg.get(key) or {})
                merged.update(args[key])
                sources_cfg[key] = merged

        feeds: list[dict[str, Any]] = list(sources_cfg.get("rss_feeds") or [])
        if isinstance(args.get("add_rss_feed"), dict):
            feed = args["add_rss_feed"]
            fname = str(feed.get("name") or "").strip()
            furl = str(feed.get("url") or "").strip()
            if not fname or not furl:
                raise ValueError("add_rss_feed requires non-empty name and url.")
            feeds = [f for f in feeds if f.get("name") != fname]
            feeds.append(
                {
                    "name": fname,
                    "url": furl,
                    "default_location": str(feed.get("default_location") or "").strip(),
                    "enabled": True,
                }
            )
        if args.get("remove_rss_feed"):
            rem_name = str(args["remove_rss_feed"]).strip()
            feeds = [f for f in feeds if f.get("name") != rem_name]
        sources_cfg["rss_feeds"] = feeds

        self.config.sources_path.parent.mkdir(parents=True, exist_ok=True)
        self.config.sources_path.write_text(
            json.dumps(sources_cfg, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return {
            "ok": True,
            "sources_path": str(self.config.sources_path),
            "sources": sources_cfg,
        }


async def _stdio_loop(server: JobAgentMCPServer) -> None:
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            err_resp = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": f"Parse error: {exc}"},
            }
            sys.stdout.write(json.dumps(err_resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()
            continue

        response = await server.handle_message(payload)
        if response is not None:
            sys.stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
            sys.stdout.flush()


def run_stdio(server: JobAgentMCPServer | None = None) -> None:
    """Run newline-delimited JSON-RPC 2.0 MCP server over stdin/stdout (logs strictly to stderr)."""
    logging.basicConfig(stream=sys.stderr, level=logging.INFO)
    srv = server or JobAgentMCPServer()
    asyncio.run(_stdio_loop(srv))


def create_mcp_http_app(
    server: JobAgentMCPServer | None = None,
    *,
    api_key: str | None = None,
    on_before_call: Callable[[], Awaitable[None] | None] | None = None,
    on_after_mutate: Callable[[], Awaitable[None] | None] | None = None,
) -> Any:
    """Create a FastAPI ASGI app exposing Streamable HTTP MCP (POST /mcp) and GET /health."""
    if FastAPI is Any:  # pragma: no cover
        raise ImportError("Install optional [http] dependencies (`pip install -e '.[http]'`) for HTTP transport.")

    srv = server or JobAgentMCPServer()
    resolved_key = (
        api_key if api_key is not None else os.environ.get("MCP_API_KEY", "")
    ).strip()

    app = FastAPI(title="job-radar-mcp")

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "server": "job-radar-mcp"}

    @app.post("/mcp")
    async def mcp_endpoint(request: Request) -> Response:
        if resolved_key:
            auth = request.headers.get("Authorization", "")
            if auth != f"Bearer {resolved_key}":
                raise HTTPException(status_code=401, detail="Unauthorized")

        try:
            payload = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Invalid JSON") from exc

        if on_before_call is not None:
            res = on_before_call()
            if inspect.isawaitable(res):
                await res

        response = await srv.handle_message(payload)

        if (
            on_after_mutate is not None
            and isinstance(payload, dict)
            and payload.get("method") == "tools/call"
            and str((payload.get("params") or {}).get("name") or "") in MUTATING_TOOLS
        ):
            res = on_after_mutate()
            if inspect.isawaitable(res):
                await res

        if response is None:
            return Response(status_code=202)
        return JSONResponse(content=response)

    return app


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Job Radar MCP Server (stdio or HTTP)")
    parser.add_argument("--transport", choices=("stdio", "http"), default="stdio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--db", default=None)
    parser.add_argument("--profile", default=None)
    parser.add_argument("--watchlist", default=None)
    parser.add_argument("--sources", default=None)
    parser.add_argument("--path-c", default=None)
    parser.add_argument("--cv-dir", default=None)
    args = parser.parse_args(argv)

    config = MCPConfig.from_env_and_args(
        db=args.db,
        profile=args.profile,
        watchlist=args.watchlist,
        sources=args.sources,
        path_c=args.path_c,
        cv_dir=args.cv_dir,
    )
    server = JobAgentMCPServer(config)

    if args.transport == "stdio":
        run_stdio(server)
        return

    import uvicorn

    logging.basicConfig(stream=sys.stderr, level=logging.INFO)
    app = create_mcp_http_app(server)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
