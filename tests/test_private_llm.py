from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from services.job_agent.grounding import check_grounding
from services.job_agent.schemas import (
    GroundedBullet,
    GroundedDraft,
    TrustAssessment,
)
from services.private_llm import app as private_llm_app
from services.private_llm.client import PrivateLLMClient


def test_client_requires_url_and_key_for_remote(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PRIVATE_LLM_URL", raising=False)
    monkeypatch.delenv("PRIVATE_LLM_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    with pytest.raises(ValueError):
        PrivateLLMClient(base_url="", api_key="secret")

    with pytest.raises(ValueError):
        PrivateLLMClient(base_url="https://example.modal.run", api_key="")

    # Localhost (e.g. Ollama) permits empty API key.
    local_client = PrivateLLMClient(base_url="http://localhost:11434/v1", api_key="")
    assert local_client.base_url == "http://localhost:11434/v1"
    asyncio.run(local_client.aclose())


def test_client_auth_schema_and_401() -> None:
    captured: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.headers.get("Authorization") != "Bearer good-token":
            return httpx.Response(401, json={"detail": "Unauthorized"})
        body = json.loads(request.content.decode("utf-8"))
        captured.append(body)
        content = TrustAssessment(
            trust_score=90,
            category="legit",
            red_flags=[],
            reasoning="Clean ATS listing.",
        ).model_dump_json()
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    transport = httpx.MockTransport(handler)

    async def _run() -> None:
        async with PrivateLLMClient(
            base_url="https://private-llm.modal.run",
            api_key="good-token",
            transport=transport,
        ) as ok_client:
            raw = await ok_client.complete_json(
                model="Qwen/Qwen3-14B",
                messages=[{"role": "user", "content": "hi"}],
                schema=TrustAssessment,
                temperature=0.0,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
            assert TrustAssessment.model_validate_json(raw).category == "legit"

        async with PrivateLLMClient(
            base_url="https://private-llm.modal.run",
            api_key="wrong-token",
            transport=transport,
        ) as bad_client:
            with pytest.raises(httpx.HTTPStatusError) as exc_info:
                await bad_client.complete_json(
                    model="Qwen/Qwen2.5-14B-Instruct-AWQ",
                    messages=[{"role": "user", "content": "hi"}],
                    schema=TrustAssessment,
                )
            assert exc_info.value.response.status_code == 401

    asyncio.run(_run())
    assert len(captured) == 1
    assert captured[0]["temperature"] == 0.0
    assert captured[0]["response_format"]["type"] == "json_schema"
    assert captured[0]["response_format"]["json_schema"]["name"] == "TrustAssessment"
    assert captured[0]["chat_template_kwargs"] == {"enable_thinking": False}


def test_client_respects_concurrency_semaphore() -> None:
    in_flight = 0
    max_seen = 0

    async def handler(_: httpx.Request) -> httpx.Response:
        nonlocal in_flight, max_seen
        in_flight += 1
        max_seen = max(max_seen, in_flight)
        await asyncio.sleep(0.02)
        in_flight -= 1
        content = TrustAssessment(
            trust_score=80,
            category="legit",
            red_flags=[],
            reasoning="ok",
        ).model_dump_json()
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    transport = httpx.MockTransport(handler)

    async def _run() -> None:
        async with PrivateLLMClient(
            base_url="https://private-llm.modal.run",
            api_key="tok",
            max_concurrency=2,
            transport=transport,
        ) as client:
            await asyncio.gather(
                *[
                    client.complete_json(
                        model="Qwen/Qwen2.5-14B-Instruct-AWQ",
                        messages=[{"role": "user", "content": str(i)}],
                        schema=TrustAssessment,
                    )
                    for i in range(6)
                ]
            )

    asyncio.run(_run())
    assert max_seen <= 2


def test_grounding_checker_detects_invented_numbers() -> None:
    profile = json.loads((ROOT / "config" / "profile.example.json").read_text(encoding="utf-8"))
    ok_draft = GroundedDraft(
        bullets=[
            GroundedBullet(
                text="Built a two-stage semantic recommender achieving 89% hit rate@10 across 239 queries.",
                source_claim_ids=["proj_recommender_01"],
            )
        ]
    )
    ok_res = check_grounding([ok_draft], profile)
    assert ok_res["passed"] is True
    assert ok_res["fabrication_count"] == 0

    bad_draft = GroundedDraft(
        bullets=[
            GroundedBullet(
                text="Achieved 94% hit rate across 500 queries.",
                source_claim_ids=["proj_recommender_01"],
            )
        ]
    )
    bad_res = check_grounding([bad_draft], profile)
    assert bad_res["passed"] is False
    assert bad_res["fabrication_count"] == 2


def test_private_llm_app_exports() -> None:
    assert private_llm_app.app.name == "private-llm"
    assert hasattr(private_llm_app, "download_weights")
    assert hasattr(private_llm_app, "serve")


def test_client_follows_modal_303_redirect() -> None:
    methods: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        methods.append(request.method)
        if len(methods) == 1:
            return httpx.Response(
                303,
                headers={"Location": "/v1/chat/completions?__modal_attempt_token=abc"},
            )
        content = TrustAssessment(
            trust_score=91,
            category="legit",
            red_flags=[],
            reasoning="Woke from cold start.",
        ).model_dump_json()
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    async def _run() -> str:
        async with PrivateLLMClient(
            base_url="https://private-llm.modal.run",
            api_key="tok",
            transport=httpx.MockTransport(handler),
        ) as client:
            return await client.complete_json(
                model="Qwen/Qwen2.5-14B-Instruct-AWQ",
                messages=[{"role": "user", "content": "hi"}],
                schema=TrustAssessment,
            )

    raw = asyncio.run(_run())
    assert methods == ["POST", "GET"]
    assert TrustAssessment.model_validate_json(raw).trust_score == 91


def test_two_model_routing_vllm_cmd_and_enforce_auth_rules() -> None:
    from services.job_agent.agents.fit_agent import enforce_auth_rules
    from services.job_agent.schemas import FitExtraction
    from services.private_llm.client import extra_body_for, resolve_llm_target

    assert private_llm_app.DEFAULT_MODEL_ID == "Qwen/Qwen3-14B-AWQ"
    assert private_llm_app.BATCH_MODEL_ID == "google/gemma-4-26B-A4B-it"
    assert hasattr(private_llm_app, "serve_batch")
    assert extra_body_for("Qwen/Qwen3-14B-AWQ") == {"chat_template_kwargs": {"enable_thinking": False}}
    cmd = private_llm_app.build_vllm_cmd("Qwen/Qwen3-14B-AWQ", "k")
    assert cmd[cmd.index("--dtype") + 1] == "half"

    assert resolve_llm_target(
        {
            "PRIVATE_LLM_URL": "https://l4.modal.run",
            "BATCH_LLM_URL": "https://l40s.modal.run",
        },
        prefer_batch=True,
    ) == ("https://l40s.modal.run", "google/gemma-4-26B-A4B-it")
    assert resolve_llm_target(
        {"PRIVATE_LLM_URL": "https://l4.modal.run"},
        prefer_batch=True,
    ) == ("https://l4.modal.run", "Qwen/Qwen3-14B-AWQ")
    assert resolve_llm_target(
        {
            "PRIVATE_LLM_URL": "https://l4.modal.run",
            "BATCH_LLM_URL": "https://l40s.modal.run",
        },
        prefer_batch=False,
    ) == ("https://l4.modal.run", "Qwen/Qwen3-14B-AWQ")

    profile = {"work_authorization": {"local_locations": ["Toronto", "Canada"], "allowed_modes": ["remote_worldwide", "local"]}}
    dummy_discard = FitExtraction(
        fit_score=80,
        auth_tag="discard",
        path_b_signals=[],
        decision="apply_path_a",
        missing_skills=[],
        rationale="test",
    )
    assert enforce_auth_rules(
        {"title": "Data Analyst", "location": "Toronto, Canada", "is_remote": False, "description": "Onsite role."},
        dummy_discard,
        profile=profile,
    ).auth_tag == "keep_remote"
    assert enforce_auth_rules(
        {"title": "ML Engineer", "location": "Berlin, Germany", "is_remote": False, "description": "Onsite."},
        dummy_discard.model_copy(update={"auth_tag": "keep_remote"}),
        profile=profile,
    ).auth_tag == "discard"
